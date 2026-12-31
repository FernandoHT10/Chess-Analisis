import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { MODEL15 } from './model15.js';
import {
  greatPhysicsVeto15,
  greatPhysicsRecover15,
  greatFeatures15,
  eloFeatures15
} from './features15.js';
import {
  ROUND14_BOT,
  ROUND14_LIVE,
  applyRound14MatePhysics,
  predictRound14LiveStandard,
  refineRound14LiveGreat,
  calibrateLiveRound14,
  scoreLiveDecisionsRound14,
  estimateRound14LiveAdjustment
} from './round14.js';

const STD_TAGS = MODEL_DATA.tags;

/**
 * Parámetros reproducibles de la ronda 15 para partidas contra bots y en vivo:
 * - Bots:
 *   * Ensamble autónomo Core45 + Rich55 regularizado (0 % P6, 187 características puras,
 *     185/150 árboles con baseL2=24/32 y minChildN=20/26) y multiplicadores calibrados
 *     fuera de muestra (`[1.04, 0.97, 1.33, 1.14, 1.05, 0.98, 1.05]`), reduciendo los FP de
 *     Bueno mientras recupera Excelente e Imprecisión y mejora las 10 externas disjuntas.
 *   * Calibrador reproducible `MODEL15.greatLr` (51 características con señal de segunda
 *     variante `secWin`, `thVeto = 0,15`, `thAdd = 0,78`) + filtros físicos R15
 *     (`quietAlreadyWinning` y `matDownDrawSave`).
 *   * Física exacta de mate R14/R15 y repertorio Libro en dos niveles (Lichess Masters + ECO CC0).
 *   * Modelo Huber-IRLS conjunto de Elo + distancia (`spreadAlpha = 0,30`, `anchorAvgW = 0,60`,
 *     18 variables con última caída sostenida, sincronización exacta de `effAcc`, peor fase
 *     simétrica y tasa de blunders).
 * - En vivo:
 *   * Conserva el clasificador, precisión y Elo de R14 e incorpora `quietAlreadyWinning`
 *     (`greatPhysicsVeto15`) manteniendo 0 FP en Libro y 0 FP en Genial.
 */
export const ROUND15_BOT = {
  ...ROUND14_BOT,
  p6Weight: MODEL15.p6Weight ?? 0
};

export const ROUND15_LIVE = {
  ...ROUND14_LIVE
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

export function applyRound15MatePhysics(moves, opts = {}) {
  return applyRound14MatePhysics(moves, opts);
}

/**
 * Probabilidades del ensamble autónomo Core45 + Rich55Reg de la ronda 15 para bots
 * (0 % dependencia de P6 / pred.probs).
 */
export function predictRound15BotProbs(pred, extra15) {
  const x15 = pred.tree.concat(extra15);
  const pL = predictMultinomialLr(MODEL15.lrCore, pred.lin);
  const p3C = predictPerClassGbdt(MODEL15.gb3Core, pred.tree);
  const p4C = predictPerClassGbdt(MODEL15.gb4Core, pred.tree);
  const p3R = predictPerClassGbdt(MODEL15.gb3Rich, x15);
  const p4R = predictPerClassGbdt(MODEL15.gb4Rich, x15);
  const [wL, w3C, w4C, w3R, w4R] = MODEL15.blend;
  const probs = new Array(STD_TAGS.length);
  for (let k = 0; k < probs.length; k++) {
    probs[k] = wL * pL[k] + w3C * p3C[k] + w4C * p4C[k] + w3R * p3R[k] + w4R * p4R[k];
  }
  return probs;
}

/**
 * Clasificador estándar de la ronda 15 para partidas contra bots.
 */
export function predictRound15BotStandard(pred, extra15) {
  const probs = predictRound15BotProbs(pred, extra15);
  const mult = MODEL15.multBot;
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
 * Refinamiento de Genial de la ronda 15 para bots:
 * filtros físicos R15 (`quietAlreadyWinning` + `matDownDrawSave`) + calibrador logístico
 * reproducible `MODEL15.greatLr` (51 características con señal de segunda variante).
 */
export function refineRound15BotGreat(result, move, pred, tactics = {}) {
  if (!pred?.meta) return result;
  const m = pred.meta;
  const gap = pred.tree[28];
  if (greatPhysicsVeto15(move, m, tactics, gap)) {
    return result.tag === 'Genial' ? { tag: 'Mejor' } : result;
  }
  const wasBaseGreat = result.tag === 'Genial' ? 1 : 0;
  const feats = greatFeatures15(m, gap, pred.gapCC38, tactics, wasBaseGreat);
  const prob = evalBinLr(MODEL15.greatLr, feats);
  if (wasBaseGreat) {
    return prob < MODEL15.greatLr.thVeto ? { tag: 'Mejor' } : result;
  }
  if (greatPhysicsRecover15(m, tactics, gap, pred.gapCC38)) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  if (m.isBest && m.hasSec && !m.isRecap && !m.isPromo &&
      pred.gapCC38 >= 5 && m.wb >= 35 && m.wb < 90 && prob >= MODEL15.greatLr.thAdd) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  return result;
}

/**
 * Estimación de Elo de rendimiento de la ronda 15 para bots:
 * Huber-IRLS conjunto de jugador + distancia entre puntuaciones (`anchorAvgW = 0,60`,
 * `spreadAlpha = 0,30`, λ = 10, δ = 120) sobre 18 variables universales con última caída
 * sostenida, sincronización exacta de `effAcc`, peor fase simétrica y tasa de blunders.
 */
export function estimateRound15BotRating(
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

  const { effAcc, avgElo, x } = eloFeatures15(
    accuracy, knownElo, opponentElo, resultScore, opponentAccuracy, moves, true, computeAccFn
  );
  const tableElo = interpolateFn(effAcc);
  if (!Number.isFinite(tableElo)) return null;
  const { w, mu, sd, anchorAvgW = 0.60, anchorTableW = 0.40 } = MODEL15.elo;
  const anchor = anchorAvgW * avgElo + anchorTableW * tableElo;
  let residual = w[0];
  for (let j = 0; j < mu.length; j++) {
    residual += w[j + 1] * (x[j] - mu[j]) / sd[j];
  }
  const { roundStep, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  return Math.max(minElo, Math.min(maxElo, Math.round((anchor + residual) / roundStep) * roundStep));
}

export function predictRound15LiveStandard(pred, extra, move, loss) {
  return predictRound14LiveStandard(pred, extra, move, loss);
}

export function refineRound15LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover = null) {
  const res = refineRound14LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover);
  if (res.tag === 'Genial' && pred?.meta && greatPhysicsVeto15(move, pred.meta, {}, pred.tree[28])) {
    return { tag: 'Mejor', reason: undefined };
  }
  return res;
}

export function calibrateLiveRound15(moves) {
  calibrateLiveRound14(moves);
  for (const m of moves) m.live15 = true;
}

export function scoreLiveDecisionsRound15(moves, accuracyForMoveFn, computeAccuracyFn) {
  scoreLiveDecisionsRound14(moves, accuracyForMoveFn, computeAccuracyFn);
}

export function estimateRound15LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  return estimateRound14LiveAdjustment(
    anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
  );
}
