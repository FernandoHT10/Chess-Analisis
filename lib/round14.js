import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { MODEL14 } from './model14.js';
import {
  greatPhysicsVeto14,
  greatPhysicsRecover14,
  greatFeatures14,
  eloFeatures14
} from './features14.js';
import { scoreLiveDecisionsRound12 } from './round12.js';
import {
  ROUND13_LIVE,
  computeMateDistanceInfo,
  predictRound13LiveStandard,
  refineRound13LiveGreat,
  calibrateLiveRound13,
  estimateRound13LiveAdjustment
} from './round13.js';

const STD_TAGS = MODEL_DATA.tags;

/**
 * Parámetros reproducibles de la ronda 14 para partidas contra bots y en vivo:
 * - Bots: ensamble 100 % sin fugas de P6 (`p6Weight = 0`) combinando Core45
 *   (`lrCore` 174f + `gb3Core` 81f + `gb4Core` 81f) y Rich55 (`gb3Rich` 187f + `gb4Rich` 187f),
 *   repertorio Libro de dos niveles (Lichess Masters ply 1–6 + ECO CC0), calibrador
 *   reproducible `greatLr` (44f) + filtros físicos R14 (`freeQCheckEq`, `hugeRevQuietCheck`),
 *   física exacta de mate R14 (sin activar respaldo 84 % sobre centipeones explícitos y con
 *   guarda de horizonte del defensor) y Elo Huber-IRLS de 17 variables con precisión
 *   competitiva de perdedores (`accC20` / `accBeforeLost` / `accW2`).
 * - En vivo: repertorio Libro de dos niveles (0 FP), veto `freeQCheckEq` y física exacta
 *   de mate R14 conservando la calibración ordinal, precisión y Elo estables de R13.
 */
export const ROUND14_BOT = {
  stalemateMinBeforeWin: 90,
  p6Weight: MODEL14.p6Weight ?? 0,
  mateNonBestAcc: 84,
  mateDelayDecay: 0.15,
  mateHastenDecay: 0.12,
  deepMateHorizonGuard: 5
};

export const ROUND14_LIVE = {
  ...ROUND13_LIVE,
  deepMateHorizonGuard: 5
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

function predictMultinomialLr(model, x) {
  const K = model.b.length;
  const scores = new Array(K);
  let mx = -Infinity;
  for (let k = 0; k < K; k++) {
    let v = model.b[k];
    const wk = model.W[k];
    for (let j = 0; j < wk.length; j++) {
      v += wk[j] * (x[j] - model.mu[j]) / model.sd[j];
    }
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

function evalBinLr(lr, x) {
  let z = lr.b;
  for (let j = 0; j < lr.w.length; j++) {
    z += lr.w[j] * (x[j] - lr.mu[j]) / lr.sd[j];
  }
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

/**
 * Extiende computeMateDistanceInfo añadiendo depthAfter para distinguir acortamientos
 * reales de mate del defensor frente a saltos de 1 jugada por distinta profundidad de búsqueda.
 */
export function computeMateDistanceInfo14(evalBefore, evalAfter, color, isCheckmate, isDraw) {
  const base = computeMateDistanceInfo(evalBefore, evalAfter, color, isCheckmate, isDraw);
  const depthAfter = isCheckmate || isDraw ? null : (Number.isFinite(evalAfter?.depth) ? evalAfter.depth : null);
  return { ...base, depthAfter };
}

/**
 * Física exacta de distancia al mate de la ronda 14:
 * 1. NUNCA aplica el respaldo heredado de 84 % si existen dos evaluaciones explícitas en
 *    centipeones (`evalBeforeType === 'cp' && evalAfterType === 'cp'`). Solo se usa como
 *    respaldo cuando faltan metadatos crudos (`evalBeforeType === null || evalAfterType === null`)
 *    en cachés legadas sin campo `mate`.
 * 2. En mates de ataque (`mateDelay >= 1`), reduce precisión y evita marcar `Mejor`.
 * 3. En mates de defensa (`mateHasten`), si se dispone de `secondMate` en el mismo nodo para
 *    la jugada realizada se compara directamente a igual profundidad; en caso contrario, en
 *    mates profundos (`|mateBefore| >= 5`) un salto de 1 jugada con `depthAfter > depthBefore`
 *    se trata como desplazamiento de horizonte entre búsquedas (evitando falsos degradados como
 *    `36.Nxe2` `-M6@d50 → -M5@d57`), mientras que acortamientos reales (`mateHasten >= 2`,
 *    mates cortos `|mateBefore| <= 4` o misma/menor profundidad) sí se penalizan.
 */
export function applyRound14MatePhysics(moves, { isBot = false } = {}) {
  const cfg = isBot ? ROUND14_BOT : ROUND14_LIVE;
  for (const m of moves) {
    if (m.forced || m.san?.endsWith('#') || m.tag === 'Libro') continue;
    const engineBest = Boolean(m.best) && m.uci === m.best;
    if (engineBest) continue;

    const wb = m.color === 'w' ? m.winBefore : 100 - m.winBefore;
    const wa = m.color === 'w' ? m.winAfter : 100 - m.winAfter;
    const missingRawType = m.evalBeforeType === null || m.evalAfterType === null;

    if (Number.isFinite(m.mateDelay) && m.mateDelay >= 1) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, 100 * Math.exp(-cfg.mateDelayDecay * Math.min(8, m.mateDelay)));
      }
      if (m.tag === 'Mejor') m.tag = 'Excelente';
    } else if (isBot && missingRawType && m.mateDelay === null && wb >= 99.99 && wa >= 99.99) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, ROUND14_BOT.mateNonBestAcc);
      }
    }

    // Defensa ante mate rival: contrastar primero alternativas del mismo nodo si existen
    let effectiveHasten = m.mateHasten;
    const moverMateB = m.mateBefore !== null ? (m.color === 'w' ? m.mateBefore : -m.mateBefore) : null;
    if (Number.isFinite(m.secondMate) && m.secondBest && m.uci === m.secondBest && moverMateB !== null && moverMateB < 0) {
      const moverSecMate = m.color === 'w' ? m.secondMate : -m.secondMate;
      if (moverSecMate < 0) {
        effectiveHasten = Math.max(0, Math.abs(moverMateB) - Math.abs(moverSecMate));
      }
    } else if (Number.isFinite(effectiveHasten) && effectiveHasten === 1 && moverMateB !== null) {
      const deepMate = Math.abs(moverMateB) >= cfg.deepMateHorizonGuard;
      const deeperAfter = Number.isFinite(m.depthBefore) && Number.isFinite(m.depthAfter) && m.depthAfter > m.depthBefore;
      if (deepMate && deeperAfter) {
        effectiveHasten = 0;
      }
    }

    if (Number.isFinite(effectiveHasten) && effectiveHasten >= 1) {
      if (Number.isFinite(m.acc)) {
        m.acc = Math.min(m.acc, 100 * Math.exp(-cfg.mateHastenDecay * Math.min(8, effectiveHasten)));
      }
      if (m.tag === 'Mejor') m.tag = 'Excelente';
    }
  }
}

/**
 * Probabilidades del ensamble autónomo Core45 + Rich55 de la ronda 14 para bots
 * (0 % dependencia de P6 / pred.probs).
 */
export function predictRound14BotProbs(pred, extra14) {
  const x14 = pred.tree.concat(extra14);
  const pL = predictMultinomialLr(MODEL14.lrCore, pred.lin);
  const p3C = predictPerClassGbdt(MODEL14.gb3Core, pred.tree);
  const p4C = predictPerClassGbdt(MODEL14.gb4Core, pred.tree);
  const p3R = predictPerClassGbdt(MODEL14.gb3Rich, x14);
  const p4R = predictPerClassGbdt(MODEL14.gb4Rich, x14);
  const [wL, w3C, w4C, w3R, w4R] = MODEL14.blend;
  const probs = new Array(STD_TAGS.length);
  for (let k = 0; k < probs.length; k++) {
    probs[k] = wL * pL[k] + w3C * p3C[k] + w4C * p4C[k] + w3R * p3R[k] + w4R * p4R[k];
  }
  return probs;
}

/**
 * Clasificador estándar de la ronda 14 para partidas contra bots.
 */
export function predictRound14BotStandard(pred, extra14) {
  const probs = predictRound14BotProbs(pred, extra14);
  const mult = MODEL14.multBot;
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
 * Refinamiento de Genial de la ronda 14 para bots:
 * filtros físicos R14 (`freeQCheckEq` + `hugeRevQuietCheck`) + calibrador logístico
 * reproducible `MODEL14.greatLr` entrenado sin dependencias de R8.
 */
export function refineRound14BotGreat(result, move, pred, tactics = {}) {
  if (!pred?.meta) return result;
  if (greatPhysicsVeto14(move, pred.meta, tactics)) {
    return result.tag === 'Genial' ? { tag: 'Mejor' } : result;
  }
  const m = pred.meta;
  const gap = pred.tree[28];
  const feats = greatFeatures14(m, gap, pred.gapCC38, tactics);
  const prob = evalBinLr(MODEL14.greatLr, feats);
  if (result.tag === 'Genial') {
    return prob < MODEL14.greatLr.thVeto ? { tag: 'Mejor' } : result;
  }
  if (greatPhysicsRecover14(m, tactics, gap, pred.gapCC38)) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  if (m.isBest && m.hasSec && !m.isRecap && !m.isPromo &&
      pred.gapCC38 >= 5 && m.wb >= 35 && m.wb < 90 && prob >= MODEL14.greatLr.thAdd) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  return result;
}

/**
 * Estimación de Elo de rendimiento de la ronda 14 para bots:
 * regresión Huber-IRLS anclada (0,65 * avgElo + 0,35 * tableElo, λ = 10, δ = 120)
 * sobre 17 variables universales con precisión competitiva de perdedores (`accC20` / `accBeforeLost`).
 */
export function estimateRound14BotRating(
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

  const { effAcc, avgElo, x } = eloFeatures14(
    accuracy, knownElo, opponentElo, resultScore, opponentAccuracy, moves, true, computeAccFn
  );
  const tableElo = interpolateFn(effAcc);
  if (!Number.isFinite(tableElo)) return null;
  const { w, mu, sd, anchorAvgW = 0.65, anchorTableW = 0.35 } = MODEL14.elo;
  const anchor = anchorAvgW * avgElo + anchorTableW * tableElo;
  let residual = w[0];
  for (let j = 0; j < mu.length; j++) {
    residual += w[j + 1] * (x[j] - mu[j]) / sd[j];
  }
  const { roundStep, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  return Math.max(minElo, Math.min(maxElo, Math.round((anchor + residual) / roundStep) * roundStep));
}

export function predictRound14LiveStandard(pred, extra, move, loss) {
  return predictRound13LiveStandard(pred, extra, move, loss);
}

export function refineRound14LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover = null) {
  const res = refineRound13LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover);
  if (res.tag === 'Genial' && pred?.meta && greatPhysicsVeto14(move, pred.meta)) {
    return { tag: 'Mejor', reason: undefined };
  }
  return res;
}

export function calibrateLiveRound14(moves) {
  calibrateLiveRound13(moves);
  for (const m of moves) m.live14 = true;
}

export function scoreLiveDecisionsRound14(moves, accuracyForMoveFn, computeAccuracyFn) {
  scoreLiveDecisionsRound12(moves, accuracyForMoveFn, computeAccuracyFn);
  applyRound14MatePhysics(moves, { isBot: false });
}

export function estimateRound14LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  return estimateRound13LiveAdjustment(
    anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
  );
}
