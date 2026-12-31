import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { epFromWin } from './classifier.js';
import { tacticalContext } from './special.js';
import { predictRound8Probs } from './round8.js';

const STD_TAGS = MODEL_DATA.tags;
const SPECIAL_TAGS = new Set(['Forzada', 'Libro', 'Brillante', 'Astuta', 'Genial']);
const PIECE_VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

/**
 * Parámetros reproducibles de la ronda 10 para partidas en vivo (isBot: false).
 * Combinan el ensamble GBDT de 136 características entrenado sobre 12.885 jugadas
 * con una densidad ordinal suave en puntos esperados calibrados (k = 0,0025),
 * reglas físicas generales para Genial, ponderación de precisión y ajuste de Elo
 * por colapso de fase en derrotas de bajo Elo.
 */
export const ROUND10_LIVE = {
  // Canal ordinal físico sobre dEP(k) combinado con el ensamble GBDT de 136 características
  ordinal: {
    k: 0.0025,
    beta: 0.25,
    t1: 2.0,
    t2: 4.8,
    t3: 9.5,
    t4: 24.0,
    biasBueno: 0.55,
    biasImprecision: 0.25,
    bestExcRatio: 1.8,
    zeroBestRatio: 1.0
  },
  // Fronteras físicas limpias en vivo
  boundaries: {
    excToBuenoLoss: 4.0,
    buenoToExcLoss: 3.0
  },
  // Precisión en vivo (curva CAPS2 activada suavemente con ponderación en posiciones decididas)
  accuracy: {
    errStart: 0.12,
    errSpan: 0.08,
    winDecidedStart: 88,
    winDecidedFloor: 0.60
  },
  // Ajuste de Elo en vivo por colapso de fase en derrotas
  elo: {
    phaseRef: 74,
    collapseWeight: 270,
    maxCollapse: 1.15,
    winLowCap: 75,
    underdogStart: 120,
    underdogSpan: 90,
    minParity: 0.10
  }
};

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
}

/**
 * Clasificador estándar de la ronda 10 para partidas en vivo:
 * reutiliza las probabilidades del ensamble GBDT de 136 características (ronda 8)
 * y las calibra en log-odds con una densidad ordinal logística suave sobre dEP(0,0025).
 */
export function predictRound10LiveStandard(pred, extra, move, loss) {
  const probs = predictRound8Probs(pred, extra);
  const cfg = ROUND10_LIVE.ordinal;
  const wb = pred.meta.wb;
  const wa = pred.meta.wa;
  const isBest = pred.meta.isBest === 1;

  if (isBest || loss === 0) {
    if (isBest) return probs[1] > probs[0] * cfg.bestExcRatio ? 'Excelente' : 'Mejor';
    return probs[0] >= probs[1] * cfg.zeroBestRatio ? 'Mejor' : 'Excelente';
  }

  const d = Math.max(0, epFromWin(wb, cfg.k) - epFromWin(wa, cfg.k));
  const F1 = sigmoid((cfg.t1 - d) / Math.max(0.6, cfg.t1 * 0.35));
  const F2 = sigmoid((cfg.t2 - d) / Math.max(0.8, (cfg.t2 - cfg.t1) * 0.35));
  const F3 = sigmoid((cfg.t3 - d) / Math.max(1.2, (cfg.t3 - cfg.t2) * 0.35));
  const F4 = sigmoid((cfg.t4 - d) / Math.max(2.0, (cfg.t4 - cfg.t3) * 0.35));

  const qExc = Math.max(1e-4, F1);
  const qBue = Math.max(1e-4, Math.max(0, F2 - F1));
  const qImp = Math.max(1e-4, Math.max(0, F3 - F2));
  const qErr = Math.max(1e-4, Math.max(0, F4 - F3));
  const qGrv = Math.max(1e-4, 1 - F4);
  const qOmi = Math.max(1e-4, 0.25 * qImp + 0.65 * qErr + 0.45 * qGrv);
  const q = [1e-5, qExc, qBue, qImp, qErr, qOmi, qGrv];
  const bias = [0, 0, cfg.biasBueno, cfg.biasImprecision, 0, 0, 0];

  let bestIdx = 1;
  let bestScore = -Infinity;
  for (let k = 1; k < STD_TAGS.length; k++) {
    const s = (1 - cfg.beta) * Math.log(Math.max(1e-4, probs[k]))
      + cfg.beta * Math.log(q[k]) + bias[k];
    if (s > bestScore) {
      bestScore = s;
      bestIdx = k;
    }
  }
  return STD_TAGS[bestIdx];
}

/**
 * Refinamiento físico de Genial en vivo (ronda 10):
 * filtra falsos positivos rutinarios (avances de peón menores con tempo, capturas
 * gratuitas en igualdad sin error previo y bloqueos de jaque estando ya ganado) y
 * recupera continuaciones únicas legítimas (recapturas asimétricas ganadoras tras
 * error grave, capturas tácticas y jaques tras error rival, y finales precisos).
 */
export function refineRound10LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred) {
  if (!pred?.meta || move.forced || move.draw || move.san.endsWith('#')) return reviewed;
  if (reviewed.tag === 'Libro' || reviewed.tag === 'Brillante' || reviewed.tag === 'Astuta') {
    return reviewed;
  }

  const meta = pred.meta;
  const wb = meta.wb;
  const prior = wb - prevLoss;
  const gapCC = pred.gapCC38 ?? 0;
  const capVal = move.captured ? (PIECE_VAL[move.captured] || 0) : 0;
  const prevCapVal = prevMove?.captured ? (PIECE_VAL[prevMove.captured] || 0) : 0;

  // Evaluar contexto táctico solo cuando la jugada ya es Genial o es candidata potencial.
  const maybeCandidate = reviewed.tag === 'Genial' || (meta.isBest && !meta.isPromo && (
    (meta.isRecap && capVal >= 3 && capVal > prevCapVal && prevLoss >= 30 && wb >= 45 && wb < 92) ||
    (meta.hasSec && (
      (meta.isCap && prevLoss >= 10 && gap >= 10) ||
      (meta.givesCheck && prevLoss >= 20 && gap >= 5.5) ||
      (wb >= 80 && wb < 90 && gap >= 18) ||
      (wb >= 90 && wb < 97 && meta.mat <= 26 && gap >= 30)
    ))
  ));
  if (!maybeCandidate) return reviewed;

  const t = tacticalContext(move, prevMove);

  if (reviewed.tag === 'Genial') {
    // 1. Avance tranquilo de peón con amenaza de tiempo menor fuera del final.
    if (!meta.isCap && move.piece === 'p' && meta.mat > 26 && gap < 10 && !t.check && !t.attacksQueen) {
      return { tag: 'Mejor', reason: undefined };
    }
    // 2. Captura de pieza o peón totalmente desprotegido en posición equilibrada sin error rival previo.
    if (meta.isCap && meta.targetFree && !t.check && prevLoss < 3 && Math.abs(wb - 50) <= 5 && capVal <= 3) {
      return { tag: 'Mejor', reason: undefined };
    }
    // 3. Bloqueo rutinario de jaque sin captura cuando ya se tenía una ventaja clara previa.
    if (meta.inCheck && !meta.isCap && !meta.isKing && wb >= 80 && prior >= 75) {
      return { tag: 'Mejor', reason: undefined };
    }
    return reviewed;
  }

  if (!meta.isBest || meta.isPromo || t.tradingAhead) return reviewed;

  // 1. Recaptura asimétrica ganadora tras blúnder grave (el rival capturó peón/pieza menor con una pieza mayor colgada).
  if (meta.isRecap && capVal >= 3 && capVal > prevCapVal && prevLoss >= 30 && wb >= 45 && wb < 92 && prior <= 60) {
    if (!meta.hasSec || gap >= 20) {
      return { tag: 'Genial', reason: 'Castiga el error del rival capturando la pieza mal colocada.' };
    }
  }

  if (!meta.hasSec) return reviewed;

  // 2. Captura táctica que aprovecha un error del rival con margen calibrado claro.
  if (meta.isCap && !meta.isRecap && prevLoss >= 10 && wb >= 50 && wb < 88 && prior <= 65 && gap >= 10 && gapCC >= 11.5) {
    return { tag: 'Genial', reason: 'Aprovecha el error del rival con una captura claramente superior.' };
  }

  // 3. Jaque que aprovecha un error importante del rival.
  if (t.check && prevLoss >= 20 && wb >= 60 && wb < 90 && prior <= 65 && gap >= 5.5) {
    return { tag: 'Genial', reason: 'El jaque aprovecha el error del rival y supera a las alternativas.' };
  }

  // 4. Única jugada que conserva una ventaja clara frente a una caída fuerte de la segunda variante.
  if (wb >= 80 && wb < 90 && !meta.inCheck && !t.simpleEscape && !t.safeEscape && gap >= 18 && gapCC >= 25) {
    return { tag: 'Genial', reason: 'Encuentra la única continuación que conserva la ventaja decisiva.' };
  }

  // 5. Final preciso entre 90 % y 97 % donde solo una jugada mantiene la victoria.
  if (wb >= 90 && wb < 97 && meta.mat <= 26 && gap >= 30 && !meta.isRecap) {
    return { tag: 'Genial', reason: 'Encuentra la jugada precisa en el final frente a alternativas inferiores.' };
  }

  return reviewed;
}

/**
 * Fronteras físicas limpias de la ronda 10 para partidas en vivo:
 * preserva la distinción Excelente ↔ Bueno en posiciones equilibradas vs desequilibradas
 * y Omisión ↔ Imprecisión/Error, sin desplazar Imprecisiones hacia Bueno.
 */
export function calibrateLiveRound10(moves) {
  const { excToBuenoLoss, buenoToExcLoss } = ROUND10_LIVE.boundaries;
  for (const [i, m] of moves.entries()) {
    m.live9 = true;
    m.live10 = true;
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
    } else if (m.tag === 'Omisión' && loss < 12 && after > 35 && before < 80 &&
        !(recap && prevLoss >= 10)) {
      m.tag = 'Imprecisión';
    } else if (m.tag === 'Imprecisión' && before >= 80 && after >= 65 && prevLoss >= 12 && loss >= 8) {
      m.tag = 'Omisión';
    } else if (m.tag === 'Error' && before < 40 && prevLoss >= 15 && loss >= 12 &&
        loss <= prevLoss && after >= 10) {
      m.tag = 'Omisión';
    }
  }
}

/**
 * Ponderación de precisión de la ronda 10 para partidas en vivo:
 * - Activa gradualmente la curva CAPS2 (`liveAccuracy10`) desde una tasa de errores del 12 % (errStart = 0,12).
 * - Atenúa suavemente el peso de las jugadas en posiciones ya decididas (> 88 % de victoria)
 *   para evitar que un final trivial infle artificialmente la precisión global.
 * - Conserva la reducción gradual del peso de Libro en partidas con múltiples pérdidas tácticas.
 */
export function scoreLiveDecisionsRound10(moves, accuracyForMoveFn, computeAccuracyFn) {
  const cfg = ROUND10_LIVE.accuracy;
  const tactical = ANALYSIS_CONFIG.liveAccuracy10;
  for (const color of ['w', 'b']) {
    const side = moves.filter(m => m.color === color && !m.forced);
    const play = side.filter(m => m.tag !== 'Libro');
    if (play.length < 8) continue;
    const errors = play.filter(m => m.loss >= 10).length;
    const intensity = Math.max(0, Math.min(1, (errors - 1) / 4, errors * 4 / play.length));
    const opening = Math.max(0, Math.min(1, ((side.length - play.length) / side.length - 0.10) / 0.05));
    const factor = intensity * opening;
    const mix = Math.max(0, Math.min(1, (errors / play.length - cfg.errStart) / cfg.errSpan));

    const params = { ...ANALYSIS_CONFIG.winProbability };
    if (factor) {
      const scaleWeight = Math.max(0, Math.min(1, (computeAccuracyFn(play) - 45) / 10));
      params.accuracyScale += (1 - params.accuracyScale) * factor * scaleWeight / 2;
    }

    const power = params.meanPower + mix * (tactical.meanPower - params.meanPower);
    for (const m of side) {
      if (mix) m.accuracyPower = power;
      const before = color === 'w' ? m.winBefore : 100 - m.winBefore;
      const after = color === 'w' ? m.winAfter : 100 - m.winAfter;
      let w = 1;
      const bookReduced = m.tag === 'Libro' && factor > 0;
      const decidedReduced = before > cfg.winDecidedStart;
      if (bookReduced) w *= (1 - factor);
      if (decidedReduced) {
        const t = Math.min(1, (before - cfg.winDecidedStart) / (100 - cfg.winDecidedStart));
        w *= 1 - t * (1 - cfg.winDecidedFloor);
      }
      if (w !== 1) {
        m.accuracyWeight = w;
        m.accuracyWeightReason = bookReduced && decidedReduced ? 'both' : bookReduced ? 'book' : 'decided';
      }
      if ((factor || mix) && m.loss > 0) {
        m.acc = (1 - mix) * accuracyForMoveFn(before, after, params)
          + mix * accuracyForMoveFn(before, after, tactical);
      }
    }
  }
}

/**
 * Ajuste físico de Elo estimado para partidas en vivo (ronda 10):
 * penaliza el colapso de la peor fase (apertura/medio juego/final) en derrotas
 * con caídas severas de evaluación, donde las jugadas en posición ya perdida
 * inflan la precisión global sin reflejar la fuerza real jugada.
 */
export function estimateRound10LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  const cfg = ROUND10_LIVE.elo;
  const nonF = moves.filter(m => !m.forced);
  const support = Math.min(1, nonF.length / 25) *
    Math.max(0, Math.min(1, (900 - Math.max(knownElo, opponentElo)) / 250));
  if (support <= 0) return residual;

  if (resultScore === 0) {
    const open = nonF.filter(m => m.ply < ANALYSIS_CONFIG.phases.openingMaxPlies);
    const mid = nonF.filter(
      m => m.ply >= ANALYSIS_CONFIG.phases.openingMaxPlies &&
        m.nonPawnMaterial > ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial
    );
    const end = nonF.filter(m => m.nonPawnMaterial <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial);
    const phaseAccs = [open, mid, end].filter(a => a.length >= 3).map(a => computeAccFn(a)).filter(Number.isFinite);
    const minPhaseAcc = phaseAccs.length ? Math.min(...phaseAccs) : accuracy;
    const maxDrop = Math.max(0, ...nonF.map(m => m.loss ?? 0));
    const underdog = Math.max(0, (opponentElo - knownElo) - cfg.underdogStart);
    const parity = Math.max(cfg.minParity, Math.min(1, 1 - underdog / cfg.underdogSpan));
    const collapse = Math.min(cfg.maxCollapse, Math.max(0, cfg.phaseRef - minPhaseAcc) / 20);
    const severe = maxDrop >= 25 ? 1 : 0;
    return residual - support * cfg.collapseWeight * collapse * (0.35 + 0.65 * severe) * parity;
  }

  if (resultScore === 1) {
    return residual - support * Math.min(
      cfg.winLowCap,
      Math.max(0, (68 - accuracy) * 5),
      Math.max(0, (anchor + residual - 100) / 4)
    );
  }
  return residual;
}
