import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { MODEL13 } from './model13.js';
import { predictRound8Probs } from './round8.js';
import { eloFeatures13 } from './features13.js';
import {
  ROUND12_LIVE,
  predictRound12LiveStandard,
  refineRound12LiveGreat,
  calibrateLiveRound12,
  scoreLiveDecisionsRound12,
  estimateRound12LiveAdjustment
} from './round12.js';

const STD_TAGS = MODEL_DATA.tags;

/**
 * Parámetros reproducibles de la ronda 13 para partidas contra bots y en vivo:
 * - Bots: ensamble GBDT autónomo de 179 características puras (`blendWithR8 = 0`,
 *   combinado con el 40 % del modelo base R6 `pred.probs`), acotación física de Astuta
 *   en pérdida (0, 8], precisión recalibrada con penalización por jugadas no óptimas
 *   en mate forzado (`botAccuracy13`: scale 0,92, decay 0,040, mateDelay/mateHasten
 *   exacto o respaldo 84 %), y modelo Huber-IRLS de Elo unificado (ancla 0,65/0,35,
 *   17 variables, entrenado exclusivamente en partidas de desarrollo de bots).
 * - En vivo: conserva la calibración ordinal/táctica R12 y añade física exacta de distancia
 *   al mate (`mateDelay` y `mateHasten`) cuando el motor provee `mate` explícito.
 */
export const ROUND13_BOT = {
  stalemateMinBeforeWin: 90,
  blendWithR8: MODEL13.blendWithR8 ?? 0,
  mateNonBestAcc: 84,
  mateDelayDecay: 0.15,
  mateHastenDecay: 0.12
};

export const ROUND13_LIVE = {
  ...ROUND12_LIVE,
  mateDelayDecay: 0.12,
  mateHastenDecay: 0.10
};

function evalTree(node, x) {
  while (Array.isArray(node)) {
    node = x[node[0]] <= node[1] ? node[2] : node[3];
  }
  return node;
}

function predictPerClassGbdt(model, x) {
  const K = model.init.length;
  const scores = new Array(K);
  let mx = -Infinity;
  for (let k = 0; k < K; k++) {
    let v = model.init[k];
    const trs = model.trees[k];
    for (let t = 0; t < trs.length; t++) v += evalTree(trs[t], x);
    scores[k] = v;
    if (v > mx) mx = v;
  }
  let sum = 0;
  for (let k = 0; k < K; k++) {
    scores[k] = Math.exp(scores[k] - mx);
    sum += scores[k];
  }
  for (let k = 0; k < K; k++) scores[k] /= sum;
  return scores;
}

/**
 * Extrae metadatos verificables de tipo de evaluación (`cp`/`mate`) y distancia al mate
 * desde la perspectiva del jugador que mueve, sin inferir mate a partir de porcentajes redondeados.
 */
export function computeMateDistanceInfo(evalBefore, evalAfter, color, isCheckmate, isDraw) {
  const cpBefore = Number.isFinite(evalBefore?.cp) ? evalBefore.cp : null;
  const mateBefore = Number.isFinite(evalBefore?.mate) ? evalBefore.mate : null;
  const evalBeforeType = mateBefore !== null ? 'mate' : (cpBefore !== null ? 'cp' : null);

  const cpAfter = isCheckmate ? null : (isDraw ? 0 : (Number.isFinite(evalAfter?.cp) ? evalAfter.cp : null));
  const mateAfter = isCheckmate ? 0 : (isDraw ? null : (Number.isFinite(evalAfter?.mate) ? evalAfter.mate : null));
  const evalAfterType = isCheckmate ? 'mate' : (isDraw ? 'cp' : (mateAfter !== null ? 'mate' : (cpAfter !== null ? 'cp' : null)));

  const moverMateB = mateBefore !== null ? (color === 'w' ? mateBefore : -mateBefore) : null;
  const moverMateA = isCheckmate ? 0 : (mateAfter !== null ? (color === 'w' ? mateAfter : -mateAfter) : null);

  let mateDelay = null;
  let mateHasten = null;
  if (moverMateB !== null && moverMateB > 0 && moverMateA !== null && moverMateA > 0) {
    mateDelay = Math.max(0, moverMateA - (moverMateB - 1));
  } else if (moverMateB !== null && moverMateB < 0 && moverMateA !== null && moverMateA < 0) {
    mateHasten = Math.max(0, Math.abs(moverMateB) - Math.abs(moverMateA));
  }

  return {
    evalBeforeType,
    evalAfterType,
    cpBefore,
    mateBefore,
    cpAfter,
    mateAfter,
    depthBefore: Number.isFinite(evalBefore?.depth) ? evalBefore.depth : null,
    secondCp: Number.isFinite(evalBefore?.secondCp) ? evalBefore.secondCp : null,
    secondMate: Number.isFinite(evalBefore?.secondMate) ? evalBefore.secondMate : null,
    mateDelay,
    mateHasten
  };
}

/**
 * Física universal de distancia al mate para precisión y clasificación (ronda 13):
 * - Si una jugada no es la mejor del motor y retrasa un mate ganador (`mateDelay >= 1`)
 *   o acorta la resistencia ante mate rival (`mateHasten >= 1`), reduce la precisión
 *   individual según la magnitud del retraso/acortamiento y evita marcarla como `Mejor`.
 * - En cachés legadas de bots sin entero `mate`, aplica la precisión media calibrada (84 %)
 *   para jugadas no óptimas dentro de saturación mate-a-mate ganadora (`wB >= 99,99 -> wA >= 99,99`).
 */
export function applyRound13MatePhysics(moves, { isBot = false } = {}) {
  const cfg = isBot ? ROUND13_BOT : ROUND13_LIVE;
  for (const m of moves) {
    if (m.forced || m.san?.endsWith('#') || m.tag === 'Libro') continue;
    const engineBest = Boolean(m.best) && m.uci === m.best;
    if (engineBest) continue;

    const wb = m.color === 'w' ? m.winBefore : 100 - m.winBefore;
    const wa = m.color === 'w' ? m.winAfter : 100 - m.winAfter;

    if (Number.isFinite(m.mateDelay) && m.mateDelay >= 1) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, 100 * Math.exp(-cfg.mateDelayDecay * Math.min(8, m.mateDelay)));
      }
      if (m.tag === 'Mejor') m.tag = 'Excelente';
    } else if (isBot && m.mateDelay === null && wb >= 99.99 && wa >= 99.99) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, ROUND13_BOT.mateNonBestAcc);
      }
    }

    if (Number.isFinite(m.mateHasten) && m.mateHasten >= 1) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, 100 * Math.exp(-cfg.mateHastenDecay * Math.min(8, m.mateHasten)));
      }
      if (m.tag === 'Mejor') m.tag = 'Excelente';
    }
  }
}

/**
 * Probabilidades del ensamble GBDT autónomo de la ronda 13 para bots (179 características
 * puras, con `blendWithR8 = 0` en producción).
 */
export function predictRound13BotProbs(pred, extra13) {
  const x13 = pred.tree.concat(extra13);
  const p3 = predictPerClassGbdt(MODEL13.gb3, x13);
  const p4 = predictPerClassGbdt(MODEL13.gb4, x13);
  const [w3, w4, w6] = MODEL13.blend;
  const probs13 = new Array(STD_TAGS.length);
  for (let k = 0; k < probs13.length; k++) {
    probs13[k] = w3 * p3[k] + w4 * p4[k] + w6 * pred.probs[k];
  }
  const wR8 = ROUND13_BOT.blendWithR8;
  if (!wR8) return probs13;
  const probs8 = predictRound8Probs(pred, extra13.slice(0, 55));
  const mixed = new Array(STD_TAGS.length);
  for (let k = 0; k < mixed.length; k++) {
    mixed[k] = (1 - wR8) * probs13[k] + wR8 * probs8[k];
  }
  return mixed;
}

/**
 * Clasificador estándar de la ronda 13 para partidas contra bots.
 */
export function predictRound13BotStandard(pred, extra13) {
  const probs = predictRound13BotProbs(pred, extra13);
  const mult = MODEL13.multBot;
  let bestIdx = 0;
  let bestVal = -1;
  for (let k = 0; k < STD_TAGS.length; k++) {
    const v = probs[k] * mult[k];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = k;
    }
  }
  return STD_TAGS[bestIdx];
}

/**
 * Estimación de Elo de rendimiento de la ronda 13 para bots:
 * regresión Huber-IRLS anclada (0,65 * avgElo + 0,35 * tableElo) sobre 17 variables
 * universales entrenada con exactamente el mismo pipeline R13 usado en validación y servicio.
 */
export function estimateRound13BotRating(
  accuracy, knownElo, opponentElo, resultScore,
  { opponentAccuracy = null, moves = null } = {},
  interpolateFn, computeAccFn
) {
  if (!Array.isArray(moves) || !moves.length) return null;
  const hasKnown = typeof knownElo === 'number' && Number.isFinite(knownElo) && knownElo > 0;
  const hasOpp = typeof opponentElo === 'number' && Number.isFinite(opponentElo) && opponentElo > 0;
  const hasRes = [0, 0.5, 1].includes(resultScore);
  const hasOppAcc = Number.isFinite(opponentAccuracy) && opponentAccuracy >= 0 && opponentAccuracy <= 100;
  if (!hasKnown || !hasOpp || !hasRes || !hasOppAcc) return null;

  const { effAcc, avgElo, x } = eloFeatures13(
    accuracy, knownElo, opponentElo, resultScore, opponentAccuracy, moves, true, computeAccFn
  );
  const tableElo = interpolateFn(effAcc);
  if (!Number.isFinite(tableElo)) return null;
  const { w, mu, sd, anchorAvgW = 0.65, anchorTableW = 0.35 } = MODEL13.elo;
  const anchor = anchorAvgW * avgElo + anchorTableW * tableElo;
  let residual = w[0];
  for (let j = 0; j < mu.length; j++) {
    residual += w[j + 1] * (x[j] - mu[j]) / sd[j];
  }
  const { roundStep, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  return Math.max(minElo, Math.min(maxElo, Math.round((anchor + residual) / roundStep) * roundStep));
}

export function predictRound13LiveStandard(pred, extra, move, loss) {
  return predictRound12LiveStandard(pred, extra, move, loss);
}

export function refineRound13LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover = null) {
  return refineRound12LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover);
}

export function calibrateLiveRound13(moves) {
  calibrateLiveRound12(moves);
  for (const m of moves) m.live13 = true;
}

export function scoreLiveDecisionsRound13(moves, accuracyForMoveFn, computeAccuracyFn) {
  scoreLiveDecisionsRound12(moves, accuracyForMoveFn, computeAccuracyFn);
  applyRound13MatePhysics(moves, { isBot: false });
}

export function estimateRound13LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  return estimateRound12LiveAdjustment(
    anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
  );
}
