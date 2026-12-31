import { Chess } from 'chess.js';
import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';
import { winToCp, sfToCc, epFromWin } from './classifier.js';
import { tacticalContext } from './special.js';
import { predictRound8Probs } from './round8.js';

const STD_TAGS = MODEL_DATA.tags;
const SPECIAL_TAGS = new Set(['Forzada', 'Libro', 'Brillante', 'Astuta', 'Genial']);
const PIECE_VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

/**
 * Parámetros reproducibles de la ronda 11 para partidas en vivo (isBot: false).
 * Corrigen el salto discontinuo en transiciones de mate, las pérdidas nulas por
 * redondeo flotante, los falsos positivos de Genial en escapes rutinarios, la
 * ponderación de jugadas especiales en posiciones decididas y la discontinuidad
 * del ajuste de Elo por fase.
 */
export const ROUND11_LIVE = {
  ordinal: {
    k: 0.0025,
    beta: 0.25,
    t1: 2.0,
    t2: 4.8,
    t3: 9.2,
    t4: 24.5,
    biasBueno: 0.48,
    biasImprecision: 0.28,
    biasError: 0.10,
    bestExcRatio: 1.8,
    zeroBestRatio: 1.0,
    zeroLossEps: 0.05,
    mateWinKeepFloor: 90,
    mateWinExcMaxLoss: 6.0,
    mateWinExcProb: 0.65
  },
  boundaries: {
    excToBuenoLoss: 4.0,
    buenoToExcLoss: 3.0,
    impToBuenoMinLoss: 5.0,
    impToBuenoMaxLoss: 6.6,
    loseMateMinBefore: 3.5,
    loseMateMaxBefore: 10.0
  },
  accuracy: {
    errStart: 0.12,
    errSpan: 0.08,
    winDecidedStart: 88,
    winDecidedFloor: 0.60
  },
  elo: {
    phaseRef: 74,
    collapseWeight: 260,
    maxCollapse: 1.15,
    dropStart: 18,
    dropSpan: 12,
    underdogStart: 120,
    underdogSpan: 60,
    minParity: 0,
    headroomFloor: 200,
    headroomSpan: 250,
    winLowCap: 75
  }
};

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
}

/**
 * Puntos esperados continuos sin discontinuidad en w = 0 ni w = 100:
 * en (0, 100) coincide exactamente con epFromWin(w, k), y en los extremos de mate
 * usa el tope continuo winToCp(100) = 2000 / winToCp(0) = -2000 para evitar el
 * salto artificial de ~5,3 puntos al perder un mate forzado conservando victoria clara.
 */
export function epContinuousNoCliff(w, k = ROUND11_LIVE.ordinal.k) {
  return 100 / (1 + Math.exp(-k * sfToCc(winToCp(w))));
}

/**
 * Clasificador estándar de la ronda 11 para partidas en vivo:
 * - Trata pérdidas por ruido flotante (< 0,05) como pérdida nula.
 * - Protege las transiciones de mate forzado a ventaja decisiva (>= 90 %) frente
 *   a falsos Errores u Omisiones (sobre todo a 1 M y 1,5 M nodos).
 * - Usa epContinuousNoCliff en la densidad ordinal logística mezclada con el
 *   ensamble GBDT de 136 características de la ronda 8.
 */
export function predictRound11LiveStandard(pred, extra, move, loss) {
  const probs = predictRound8Probs(pred, extra);
  const cfg = ROUND11_LIVE.ordinal;
  const wb = pred.meta.wb;
  const wa = pred.meta.wa;
  const isBest = pred.meta.isBest === 1;

  if (isBest || loss < cfg.zeroLossEps) {
    if (isBest) return probs[1] > probs[0] * cfg.bestExcRatio ? 'Excelente' : 'Mejor';
    return probs[0] >= probs[1] * cfg.zeroBestRatio ? 'Mejor' : 'Excelente';
  }

  // Perder un mate forzado conservando una ventaja decisiva (>= 90 %) es Excelente o Bueno,
  // nunca una Omisión ni un Error grave.
  if (wb >= 99.99 && wa >= cfg.mateWinKeepFloor) {
    return (loss <= cfg.mateWinExcMaxLoss || probs[1] >= cfg.mateWinExcProb) ? 'Excelente' : 'Bueno';
  }

  const d = Math.max(0, epContinuousNoCliff(wb, cfg.k) - epContinuousNoCliff(wa, cfg.k));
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
  const bias = [0, 0, cfg.biasBueno, cfg.biasImprecision, cfg.biasError, 0, 0];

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
 * Refinamiento físico de Genial en vivo (ronda 11):
 * - Amplía los vetos generales a escapes rutinarios de peón recién atacado en igualdad,
 *   escapes simples cuando la segunda opción ya es claramente ganadora y bloqueos tranquilos
 *   de jaque estando ya claramente ganado (incluso con pequeñas fluctuaciones de búsqueda).
 * - Suaviza las recuperaciones físicas en capturas tácticas tras error rival y jugadas
 *   únicas de rey o torre en ventaja clara (80–90 %) para mantener coherencia entre 300k, 1M y 1,5M.
 */
export function refineRound11LiveGreat(reviewed, move, prevMove, prevLoss, gap, pred, secondBestWinMover = null) {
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

  const maybeCandidate = reviewed.tag === 'Genial' || (meta.isBest && !meta.isPromo && (
    (meta.isRecap && capVal >= 3 && capVal > prevCapVal && prevLoss >= 30 && wb >= 45 && wb < 92) ||
    (meta.hasSec && (
      (meta.isCap && prevLoss >= 10 && gap >= 8.5) ||
      (meta.givesCheck && prevLoss >= 20 && gap >= 5.5) ||
      (wb >= 80 && wb < 90 && gap >= 17) ||
      (wb >= 90 && wb < 97 && meta.mat <= 26 && gap >= 30)
    ))
  ));
  if (!maybeCandidate) return reviewed;

  const t = tacticalContext(move, prevMove);

  if (reviewed.tag === 'Genial') {
    // 1. Avance tranquilo de peón con amenaza menor fuera del final.
    if (!meta.isCap && move.piece === 'p' && meta.mat > 26 && gap < 10 && !t.check && !t.attacksQueen) {
      return { tag: 'Mejor', reason: undefined };
    }
    // 2. Escape rutinario de un peón directamente atacado por la última jugada rival en igualdad.
    if (!meta.isCap && move.piece === 'p' && prevMove?.to && !t.check && prevLoss < 3 && wb < 55) {
      const board = new Chess(move.before);
      const them = move.color === 'w' ? 'b' : 'w';
      if (board.attackers(move.uci.slice(0, 2), them).includes(prevMove.to)) {
        return { tag: 'Mejor', reason: undefined };
      }
    }
    // 3. Captura de pieza o peón totalmente desprotegido en igualdad sin error rival previo.
    if (meta.isCap && meta.targetFree && !t.check && prevLoss < 3 && Math.abs(wb - 50) <= 5 && capVal <= 3) {
      return { tag: 'Mejor', reason: undefined };
    }
    // 4. Bloqueo rutinario de jaque sin captura ni movimiento de rey estando ya claramente ganado.
    if (meta.inCheck && !meta.isCap && !meta.isKing && wb >= 74 && prior >= 72) {
      return { tag: 'Mejor', reason: undefined };
    }
    // 5. Escape simple de pieza atacada cuando la segunda opción ya es claramente ganadora sin error previo.
    if (t.simpleEscape && !t.check && !t.pin && !t.doubleAttack && prevLoss < 10 &&
        secondBestWinMover !== null && secondBestWinMover >= 68) {
      return { tag: 'Mejor', reason: undefined };
    }
    return reviewed;
  }

  if (!meta.isBest || meta.isPromo || t.tradingAhead) return reviewed;

  // 1. Recaptura asimétrica ganadora tras blúnder grave del rival.
  if (meta.isRecap && capVal >= 3 && capVal > prevCapVal && prevLoss >= 30 && wb >= 45 && wb < 92 && prior <= 60) {
    if (!meta.hasSec || gap >= 20) {
      return { tag: 'Genial', reason: 'Castiga el error del rival capturando la pieza mal colocada.' };
    }
  }

  if (!meta.hasSec) return reviewed;

  // 2. Captura táctica que aprovecha un error del rival con margen calibrado claro.
  if (meta.isCap && !meta.isRecap && wb >= 50 && wb < 88 && prior <= 65 && (
    (prevLoss >= 10 && gap >= 10 && gapCC >= 11.5) ||
    (prevLoss >= 12 && gap >= 8.5 && gapCC >= 9.0)
  )) {
    return { tag: 'Genial', reason: 'Aprovecha el error del rival con una captura claramente superior.' };
  }

  // 3. Jaque que aprovecha un error importante del rival.
  if (t.check && prevLoss >= 20 && wb >= 60 && wb < 90 && prior <= 65 && gap >= 5.5) {
    return { tag: 'Genial', reason: 'El jaque aprovecha el error del rival y supera a las alternativas.' };
  }

  // 4. Única jugada que conserva una ventaja clara (80–90 %), incluida la salida única de rey en finales.
  if (wb >= 80 && wb < 90 && !t.simpleEscape && !t.safeEscape) {
    if (!meta.inCheck && gap >= 17 && gapCC >= 22) {
      return { tag: 'Genial', reason: 'Encuentra la única continuación que conserva la ventaja decisiva.' };
    }
    if (meta.inCheck && meta.isKing && meta.mat <= 26 && gap >= 25 &&
        secondBestWinMover !== null && secondBestWinMover < 60) {
      return { tag: 'Genial', reason: 'Encuentra la única casilla de rey que conserva la ventaja en el final.' };
    }
  }

  // 5. Final preciso entre 90 % y 97 % donde solo una jugada mantiene la victoria.
  if (wb >= 90 && wb < 97 && meta.mat <= 26 && gap >= 30 && !meta.isRecap) {
    return { tag: 'Genial', reason: 'Encuentra la jugada precisa en el final frente a alternativas inferiores.' };
  }

  return reviewed;
}

/**
 * Fronteras físicas limpias de la ronda 11 para partidas en vivo:
 * - Restaura la frontera equilibrada Imprecisión → Bueno (5,0–6,6 puntos en jugadas tranquilas)
 *   para reducir falsos positivos de Imprecisión en 300k, 1M y 1,5M.
 * - Corrige las entregas de mate forzado desde posiciones perdidas pero aún jugables (3,5–10 % → 0 %)
 *   para que no queden suavizadas en Bueno.
 */
export function calibrateLiveRound11(moves) {
  const {
    excToBuenoLoss, buenoToExcLoss,
    impToBuenoMinLoss, impToBuenoMaxLoss,
    loseMateMinBefore, loseMateMaxBefore
  } = ROUND11_LIVE.boundaries;
  for (const [i, m] of moves.entries()) {
    m.live9 = true;
    m.live10 = true;
    m.live11 = true;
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

/**
 * Ponderación de precisión de la ronda 11 para partidas en vivo:
 * - Activa gradualmente la curva CAPS2 (`liveAccuracy10`) desde una tasa de errores del 12 % (errStart = 0,12).
 * - Atenúa suavemente el peso de jugadas rutinarias en posiciones ya decididas (> 88 % de victoria),
 *   conservando el peso completo (1,0) en jugadas Geniales, Brillantes y mates (#).
 * - Registra explícitamente el motivo real (`accuracyWeightReason`: 'book', 'decided' o 'both')
 *   para mostrarlo con exactitud en la interfaz.
 */
export function scoreLiveDecisionsRound11(moves, accuracyForMoveFn, computeAccuracyFn) {
  const cfg = ROUND11_LIVE.accuracy;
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
      const keepFullWeight = m.tag === 'Genial' || m.tag === 'Brillante' || Boolean(m.san?.endsWith('#'));
      const decidedReduced = before > cfg.winDecidedStart && !keepFullWeight;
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
 * Ajuste físico continuo de Elo estimado para partidas en vivo (ronda 11):
 * - Usa fases mutuamente excluyentes (final <= 26 de material sin peones, apertura < 20 medias
 *   jugadas con material > 26 y medio juego >= 20 con material > 26) evitando doble conteo en
 *   finales tempranos.
 * - Sustituye el escalón en maxDrop = 25 por una rampa lineal suave desde 0 (maxDrop <= 18)
 *   hasta 1 (maxDrop >= 30), sin penalización residual por debajo de 18 puntos.
 * - Desvanece suavemente la penalización tanto en derrotas contra rivales muy superiores
 *   (parity → 0) como cuando la estimación base ya está cerca del piso (headroom → 0).
 */
export function estimateRound11LiveAdjustment(
  anchor, residual, accuracy, knownElo, opponentElo, resultScore, moves, computeAccFn
) {
  const cfg = ROUND11_LIVE.elo;
  const nonF = moves.filter(m => !m.forced);
  const support = Math.min(1, nonF.length / 25) *
    Math.max(0, Math.min(1, (900 - Math.max(knownElo, opponentElo)) / 250));
  if (support <= 0) return residual;

  if (resultScore === 0) {
    const endMat = ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
    const openPlies = ANALYSIS_CONFIG.phases.openingMaxPlies;
    const end = nonF.filter(m => m.nonPawnMaterial <= endMat);
    const open = nonF.filter(m => m.ply < openPlies && m.nonPawnMaterial > endMat);
    const mid = nonF.filter(m => m.ply >= openPlies && m.nonPawnMaterial > endMat);
    const phaseAccs = [open, mid, end]
      .filter(a => a.length >= 3)
      .map(a => computeAccFn(a))
      .filter(Number.isFinite);
    const minPhaseAcc = phaseAccs.length ? Math.min(...phaseAccs) : accuracy;
    const maxDrop = Math.max(0, ...nonF.map(m => m.loss ?? 0));
    const dropRamp = Math.max(0, Math.min(1, (maxDrop - cfg.dropStart) / cfg.dropSpan));
    const underdog = Math.max(0, (opponentElo - knownElo) - cfg.underdogStart);
    const parity = Math.max(cfg.minParity, Math.min(1, 1 - underdog / cfg.underdogSpan));
    const collapse = Math.min(cfg.maxCollapse, Math.max(0, cfg.phaseRef - minPhaseAcc) / 20);
    const headroom = Math.max(0, Math.min(1, (anchor + residual - cfg.headroomFloor) / cfg.headroomSpan));
    return residual - support * cfg.collapseWeight * collapse * dropRamp * parity * headroom;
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
