import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { MODEL12 } from './model12.js';
import { predictRound8Probs } from './round8.js';
import { eloFeatures12 } from './features12.js';
import {
  ROUND11_LIVE,
  epContinuousNoCliff,
  predictRound11LiveStandard,
  refineRound11LiveGreat,
  scoreLiveDecisionsRound11,
  estimateRound11LiveAdjustment
} from './round11.js';

const STD_TAGS = MODEL_DATA.tags;
const SPECIAL_TAGS = new Set(['Forzada', 'Libro', 'Brillante', 'Astuta', 'Genial']);

/**
 * Parámetros reproducibles de la ronda 12 para partidas contra bots y en vivo.
 * - Bots: ensamble GBDT de 156 características puras (sin fugas de pred.probs),
 *   regla física de tablas por ahogado desde posición ganada (Omisión),
 *   repertorio ECO R12 (+22 Libro / 0 FP bots, +5 / 0 FP entrenadores),
 *   precisión recalibrada (accuracyScale = 0,89) y Elo anclado 0,60/0,40 (17 variables).
 * - En vivo: repertorio ECO R12 (+2 Libro / 0 FP en control) y ajuste de fronteras
 *   Imprecisión → Bueno (5,8) y entrega de mate desde posición perdida (5,0).
 */
export const ROUND12_BOT = {
  stalemateMinBeforeWin: 90,
  blendWithR8: MODEL12.blendWithR8 ?? 0.50
};

export const ROUND12_LIVE = {
  ...ROUND11_LIVE,
  boundaries: {
    ...ROUND11_LIVE.boundaries,
    impToBuenoMaxLoss: 5.8,
    loseMateMinBefore: 5.0
  }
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
 * Probabilidades del ensamble GBDT de la ronda 12 para bots (156 características puras
 * promediadas con el ensamble R8 de 136 características conservando el 40 % del modelo base).
 */
export function predictRound12BotProbs(pred, extra12) {
  const x12 = pred.tree.concat(extra12);
  const p3 = predictPerClassGbdt(MODEL12.gb3, x12);
  const p4 = predictPerClassGbdt(MODEL12.gb4, x12);
  const [w3, w4, w6] = MODEL12.blend;
  const probs12 = new Array(STD_TAGS.length);
  for (let k = 0; k < probs12.length; k++) {
    probs12[k] = w3 * p3[k] + w4 * p4[k] + w6 * pred.probs[k];
  }
  const wR8 = ROUND12_BOT.blendWithR8;
  if (!wR8) return probs12;
  const probs8 = predictRound8Probs(pred, extra12.slice(0, 55));
  const mixed = new Array(STD_TAGS.length);
  for (let k = 0; k < mixed.length; k++) {
    mixed[k] = (1 - wR8) * probs12[k] + wR8 * probs8[k];
  }
  return mixed;
}

/**
 * Clasificador estándar de la ronda 12 para partidas contra bots.
 */
export function predictRound12BotStandard(pred, extra12) {
  const probs = predictRound12BotProbs(pred, extra12);
  const mult = MODEL12.multBot;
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
 * Estimación de Elo de rendimiento de la ronda 12 para bots:
 * regresión Huber-IRLS anclada (0,60 * avgElo + 0,40 * tableElo) sobre 17 variables
 * universales (sin excepciones por jugador, bot ni ID de partida).
 */
export function estimateRound12BotRating(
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

  const { effAcc, avgElo, x } = eloFeatures12(
    accuracy, knownElo, opponentElo, resultScore, opponentAccuracy, moves, true, computeAccFn
  );
  const tableElo = interpolateFn(effAcc);
  if (!Number.isFinite(tableElo)) return null;
  const { w, mu, sd, anchorAvgW = 0.60, anchorTableW = 0.40 } = MODEL12.elo;
  const anchor = anchorAvgW * avgElo + anchorTableW * tableElo;
  let residual = w[0];
  for (let j = 0; j < mu.length; j++) {
    residual += w[j + 1] * (x[j] - mu[j]) / sd[j];
  }
  const { roundStep, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  return Math.max(minElo, Math.min(maxElo, Math.round((anchor + residual) / roundStep) * roundStep));
}

export function predictRound12LiveStandard(pred, extra, move, loss) {
  return predictRound11LiveStandard(pred, extra, move, loss);
}

export function refineRound12LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover = null) {
  return refineRound11LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover);
}

/**
 * Fronteras físicas limpias de la ronda 12 para partidas en vivo:
 * - Ajusta el tope superior de Imprecisión → Bueno en jugadas tranquilas equilibradas
 *   de 6,6 a 5,8 (recuperando Imprecisión en 300k, 1M y 1,5M y elevando el Macro-F1 de control).
 * - Eleva el piso de entrega de mate desde posición perdida de 3,5 a 5,0 para evitar
 *   convertir defensas desesperadas (~4 % → 0 %) en falsos Errores a 1,5 M nodos.
 */
export function calibrateLiveRound12(moves) {
  const {
    excToBuenoLoss, buenoToExcLoss,
    impToBuenoMinLoss, impToBuenoMaxLoss,
    loseMateMinBefore, loseMateMaxBefore
  } = ROUND12_LIVE.boundaries;
  for (const [i, m] of moves.entries()) {
    m.live9 = true;
    m.live10 = true;
    m.live11 = true;
    m.live12 = true;
    if (m.forced || SPECIAL_TAGS.has(m.tag)) continue;
    const before = m.color === 'w' ? m.winBefore : 100 - m.winBefore;
    const after = m.color === 'w' ? m.winAfter : 100 - m.winAfter;
    const prev = moves[i - 1];
    const prevLoss = prev?.loss ?? 0;
    const quiet = !m.captured && !m.san.includes('+') && !m.promotion;
    const recap = m.captured && prev?.captured && prev.to === m.to;
    const loss = m.loss;

    if (m.tag === 'Excelente' && quiet && loss >= excToBuenoLoss && after >= 10 && after <= 90 && before <= 95) {
      m.tag = 'Bueno';
    } else if (m.tag === 'Bueno' && quiet && m.piece !== 'p' && loss <= buenoToExcLoss && Math.abs(before - 50) < 20) {
      m.tag = 'Excelente';
    } else if (m.tag === 'Imprecisión' && quiet && Math.abs(before - 50) <= 20 &&
        Math.abs(after - 50) <= 15 && loss >= impToBuenoMinLoss && loss <= impToBuenoMaxLoss) {
      m.tag = 'Bueno';
    } else if (m.tag === 'Omisión' && loss < 12 && after > 35 && before < 80 &&
        !(recap && prevLoss >= 10)) {
      m.tag = 'Imprecisión';
    } else if (m.tag === 'Imprecisión' && before >= 80 && after >= 65 && prevLoss >= 12 && loss >= 8) {
      m.tag = 'Omisión';
    } else if (m.tag === 'Error' && before < 40 && prevLoss >= 15 && loss >= 12 &&
        loss <= prevLoss && after >= 10) {
      m.tag = 'Omisión';
    }
    if (m.tag === 'Bueno' && before >= loseMateMinBefore && before < loseMateMaxBefore && after === 0) {
      m.tag = 'Error';
    }
  }
}

export function scoreLiveDecisionsRound12(moves, accuracyForMoveFn, computeAccuracyFn) {
  return scoreLiveDecisionsRound11(moves, accuracyForMoveFn, computeAccuracyFn);
}

export function estimateRound12LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  return estimateRound11LiveAdjustment(
    anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
  );
}

export { epContinuousNoCliff };
