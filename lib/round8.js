import { MODEL8 } from './model8.js';
import { MODEL_DATA } from './model-data.js';
import { ANALYSIS_CONFIG } from '../config.js';
import { greatPhysicsVeto, greatPhysicsRecover, greatFeatures, eloFeatures } from './features8.js';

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

function evalBinLr(lr, x) {
  let z = lr.b;
  for (let j = 0; j < lr.w.length; j++) {
    z += lr.w[j] * (x[j] - lr.mu[j]) / lr.sd[j];
  }
  return 1 / (1 + Math.exp(-z));
}

/**
 * Probabilidades del ensamble GBDT de 136 características de la ronda 8.
 */
export function predictRound8Probs(pred, extra) {
  const x = pred.tree.concat(extra);
  const p3 = predictPerClassGbdt(MODEL8.gb3, x);
  const p4 = predictPerClassGbdt(MODEL8.gb4, x);
  const [w3, w4, w6] = MODEL8.blend;
  const probs = new Array(MODEL_DATA.tags.length);
  for (let k = 0; k < probs.length; k++) {
    probs[k] = w3 * p3[k] + w4 * p4[k] + w6 * pred.probs[k];
  }
  return probs;
}

/**
 * Clasificador estándar de la ronda 8 para bots:
 * combina un ensamble GBDT por clase escalado por varianza (profundidad 3 y 4)
 * sobre 136 características invariantes a cortes con la distribución base.
 */
export function predictRound8Standard(pred, extra) {
  const probs = predictRound8Probs(pred, extra);
  const mult = MODEL8.multBot;
  const tags = MODEL_DATA.tags;
  let bestIdx = 0;
  let bestVal = -1;
  for (let k = 0; k < tags.length; k++) {
    const v = probs[k] * mult[k];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = k;
    }
  }
  return tags[bestIdx];
}

/**
 * Refinamiento de Genial para la ronda 8: filtros físicos generales +
 * calibrador logístico L2 entrenado sobre las 153 partidas históricas.
 */
export function refineRound8Great(result, pred, tactics = {}) {
  if (!pred?.meta) return result;
  if (greatPhysicsVeto(pred.meta, tactics)) {
    return result.tag === 'Genial' ? { tag: 'Mejor' } : result;
  }
  const m = pred.meta;
  const feats = greatFeatures(m, pred.tree[28], pred.gapCC38, tactics);
  const prob = evalBinLr(MODEL8.greatLr, feats);
  if (result.tag === 'Genial') {
    return prob < MODEL8.greatLr.thVeto ? { tag: 'Mejor' } : result;
  }
  if (greatPhysicsRecover(m, tactics, pred.gapCC38)) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  if (m.isBest && m.hasSec && !m.isRecap && !m.isPromo &&
      pred.gapCC38 >= 5 && m.wb >= 35 && m.wb < 90 && prob >= MODEL8.greatLr.thAdd) {
    return {
      tag: 'Genial',
      reason: 'Encuentra la única continuación precisa que supera claramente a las alternativas del motor.'
    };
  }
  return result;
}

/**
 * Estimación de Elo de rendimiento de la ronda 8 (regresión Huber-IRLS anclada
 * sobre precisión competitiva y promedio de Elo de ambos jugadores).
 * Solo se aplica cuando se dispone de las jugadas analizadas de la partida.
 */
export function estimateRound8Rating(accuracy, knownElo, opponentElo, resultScore,
  { isBot = false, opponentAccuracy = null, moves = null } = {}, interpolateFn, liveAdjustFn = null, botAdjustFn = null) {
  if (!Array.isArray(moves) || !moves.length) return null;
  const hasKnown = typeof knownElo === 'number' && Number.isFinite(knownElo) && knownElo > 0;
  const hasOpp = typeof opponentElo === 'number' && Number.isFinite(opponentElo) && opponentElo > 0;
  const hasRes = [0, 0.5, 1].includes(resultScore);
  const hasOppAcc = Number.isFinite(opponentAccuracy) && opponentAccuracy >= 0 && opponentAccuracy <= 100;
  if (!hasKnown || !hasOpp || !hasRes || !hasOppAcc) return null;

  const { effAcc, avgElo, x } = eloFeatures(
    accuracy, knownElo, opponentElo, resultScore, opponentAccuracy, moves, isBot
  );
  const tableElo = interpolateFn(effAcc);
  if (!Number.isFinite(tableElo)) return null;
  const { w, mu, sd, anchorAvgW = 0.45, anchorTableW = 0.55 } = MODEL8.elo;
  const anchor = anchorAvgW * avgElo + anchorTableW * tableElo;
  let residual = w[0];
  for (let j = 0; j < mu.length; j++) {
    residual += w[j + 1] * (x[j] - mu[j]) / sd[j];
  }
  const bv = moves[0]?.botVersion ?? 8;
  const lv = moves[0]?.liveVersion ?? (moves[0]?.live10 ? 10 : moves[0]?.live9 ? 9 : 8);
  if (isBot && bv >= 12 && botAdjustFn) {
    residual = botAdjustFn(anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, bv);
  } else if (!isBot && lv >= 10 && liveAdjustFn) {
    residual = liveAdjustFn(anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, lv);
  } else if (!isBot && lv === 9) {
    const support = Math.min(1, moves.filter(m => !m.forced).length / 25) *
      Math.max(0, Math.min(1, (900 - Math.max(knownElo, opponentElo)) / 250));
    const deficit = Math.max(0, Math.min(1, (opponentAccuracy - accuracy) / 6));
    // Evitar otra penalización por perder ante un rival de nivel superior.
    const parity = Math.max(0, Math.min(1, 1 + (knownElo - opponentElo) / 150));
    if (resultScore === 0) residual -= support * 125 * deficit * parity;
    // En victorias poco precisas reducir solo el exceso sobre el mínimo.
    if (resultScore === 1) residual -= support * Math.min(50, Math.max(0, (65 - accuracy) * 5),
      Math.max(0, (anchor + residual - 100) / 4));
  }
  const { roundStep, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  return Math.max(minElo, Math.min(maxElo, Math.round((anchor + residual) / roundStep) * roundStep));
}
