import { ANALYSIS_CONFIG } from '../config.js';
import { winToCp, sfToCc, epFromWin } from './classifier.js';

const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

/**
 * 55 características adicionales invariantes a cortes de partida (usan solo
 * moves[i-1..i], evals[i-1..i+1] y el vector base de pred).
 */
export function extraFeatures(moves, evals, i, pred) {
  const m = moves[i];
  const prev = i > 0 ? moves[i - 1] : null;
  const side = m.before.split(' ')[1];
  const toM = (w) => (side === 'w' ? w : 100 - w);
  const wb = toM(evals[i].win);
  const wa = toM(evals[i + 1].win);
  const best = evals[i].best;
  const isBest = best && m.uci === best ? 1 : 0;
  const cpB = winToCp(wb);
  const cpA = winToCp(wa);
  const ccB = sfToCc(cpB);
  const ccA = sfToCc(cpA);
  const rawCpDiff = cpB - cpA;
  const rawCcDiff = ccB - ccA;
  const cpLoss = isBest ? 0 : Math.max(0, rawCpDiff);
  const cpRel = cpLoss / (100 + Math.abs(cpB));
  const ccRel = (isBest ? 0 : Math.max(0, rawCcDiff)) / (100 + Math.abs(ccB));

  // Pendientes de puntos esperados más planas (conservan señal en posiciones perdidas/ganadas)
  const dEP18 = isBest ? 0 : Math.max(0, epFromWin(wb, 0.0018) - epFromWin(wa, 0.0018));
  const dEP25 = isBest ? 0 : Math.max(0, epFromWin(wb, 0.0025) - epFromWin(wa, 0.0025));
  const dEP60 = isBest ? 0 : Math.max(0, epFromWin(wb, 0.006) - epFromWin(wa, 0.006));
  const rawEP18 = epFromWin(wb, 0.0018) - epFromWin(wa, 0.0018);

  const lostWinning = wb >= 75 && wa < 68 ? 1 : 0;
  const lostAdv = wb >= 60 && wa < 53 ? 1 : 0;
  const crossed50 = wb >= 52 && wa <= 48 ? 1 : 0;
  const becameLost = wb >= 28 && wa < 18 ? 1 : 0;
  const becameHopeless = wb >= 12 && wa < 4 ? 1 : 0;
  const stillLost = wb < 18 && wa < 18 ? 1 : 0;
  const stillWin = wb > 82 && wa > 82 ? 1 : 0;

  // Estructura de material y reyes directamente del FEN (sin instanciar Chess adicional)
  const fenParts = m.before.split(' ');
  const boardPart = fenParts[0];
  const castleStr = fenParts[2] || '-';
  let usMat = 0, oppMat = 0, usPawns = 0, oppPawns = 0, usQ = 0, oppQ = 0, usR = 0, oppR = 0;
  let usKingR = 0, usKingC = 0, oppKingR = 0, oppKingC = 0;
  let r = 0, c = 0;
  for (const ch of boardPart) {
    if (ch === '/') { r++; c = 0; continue; }
    if (ch >= '1' && ch <= '8') { c += Number(ch); continue; }
    const isW = ch === ch.toUpperCase();
    const isUs = (side === 'w') === isW;
    const t = ch.toLowerCase();
    if (t === 'k') {
      if (isUs) { usKingR = r; usKingC = c; }
      else { oppKingR = r; oppKingC = c; }
    } else if (t === 'p') {
      if (isUs) usPawns++;
      else oppPawns++;
    } else {
      const v = VAL[t] || 0;
      if (isUs) { usMat += v; if (t === 'q') usQ++; if (t === 'r') usR++; }
      else { oppMat += v; if (t === 'q') oppQ++; if (t === 'r') oppR++; }
    }
    c++;
  }
  const hasCastleUs = side === 'w' ? (/[KQ]/.test(castleStr) ? 1 : 0) : (/[kq]/.test(castleStr) ? 1 : 0);
  const from = m.uci.slice(0, 2);
  const to = m.uci.slice(2, 4);
  const fRank = Number(from[1]);
  const tFile = to.charCodeAt(0) - 97;
  const tRank = Number(to[1]);
  const relRank = side === 'w' ? tRank : 9 - tRank;
  const fromRelRank = side === 'w' ? fRank : 9 - fRank;
  const advance = relRank - fromRelRank;
  const isRetreat = advance < 0 ? 1 : 0;
  const isBackRankStart = fromRelRank === 1 ? 1 : 0;
  const isEdgeDest = tFile === 0 || tFile === 7 ? 1 : 0;
  const isDeepPawn = pred.meta.isCap === 0 && pred.tree[44] === 1 && relRank >= 6 ? 1 : 0;
  const prevTo = prev ? (prev.to || prev.uci.slice(2, 4)) : null;
  const takesLast = prevTo && to === prevTo ? 1 : 0;
  const sameFilePrev = prevTo && to[0] === prevTo[0] ? 1 : 0;

  let bDistToPlayed = 0, bAdvance = 0, bIsCenter = 0, bSameFile = 0, bSameRank = 0;
  if (best && best.length >= 4) {
    const bfR = Number(best[1]);
    const btF = best.charCodeAt(2) - 97;
    const btR = Number(best[3]);
    bDistToPlayed = Math.abs(btF - tFile) + Math.abs(btR - tRank);
    bAdvance = (btR - bfR) * (side === 'w' ? 1 : -1);
    bIsCenter = btF >= 2 && btF <= 5 && btR >= 3 && btR <= 6 ? 1 : 0;
    bSameFile = btF === tFile ? 1 : 0;
    bSameRank = btR === tRank ? 1 : 0;
  }

  const destToOppKing = Math.max(Math.abs(tFile - oppKingC), Math.abs(8 - tRank - oppKingR));
  const destToUsKing = Math.max(Math.abs(tFile - usKingC), Math.abs(8 - tRank - usKingR));
  const prevWinMover = i > 0 ? toM(evals[i - 1].win) : 50;
  const absSwing = Math.abs(wb - prevWinMover);
  const missedFree = pred.tree[54] === 1 && pred.tree[53] >= 3 && pred.meta.isCap === 0 ? 1 : 0;
  const missedMate1 = pred.tree[51] === 1 && !m.san.endsWith('#') ? 1 : 0;
  const replyFreeTake = pred.tree[75] === 1 && pred.tree[79] >= 2 ? 1 : 0;
  const losingCp = (wb < 20 ? 1 : 0) * Math.log1p(cpLoss);
  const vLosingCp = (wb < 10 ? 1 : 0) * Math.log1p(cpLoss);
  const bestDrop = isBest ? Math.max(0, rawCpDiff) : 0;
  const bestGain = isBest ? Math.max(0, -rawCpDiff) : 0;

  return [
    cpB, cpA, Math.abs(cpB), Math.abs(cpA), rawCpDiff, rawCcDiff, cpRel, ccRel,
    dEP18, dEP25, dEP60, rawEP18,
    lostWinning, lostAdv, crossed50, becameLost, becameHopeless, stillLost, stillWin,
    usMat, oppMat, usPawns, oppPawns, usPawns - oppPawns, usQ, oppQ, usR, oppR,
    hasCastleUs, relRank, fromRelRank, advance, isRetreat, isBackRankStart, isEdgeDest, isDeepPawn,
    takesLast, sameFilePrev, bDistToPlayed, bAdvance, bIsCenter, bSameFile, bSameRank,
    destToOppKing, destToUsKing, absSwing, missedFree, missedMate1, replyFreeTake,
    losingCp, vLosingCp, bestDrop, bestGain, Math.log1p(cpLoss), Math.log1p(pred.dCC38)
  ];
}

/**
 * Filtros físicos generales para falsos positivos evidentes de Genial.
 */
export function greatPhysicsVeto(meta, tactics = {}) {
  if (!meta) return false;
  // Capturar una dama colgada sin jaque en una posición ya ganadora no es una jugada difícil.
  if (meta.isCap && meta.capVal === 9 && meta.playedSeeNet >= 5 && !meta.givesCheck && meta.wb >= 85) {
    return true;
  }
  // Captura de un peón indefenso con jaque sin contraataque a la última pieza en ventaja ya clara.
  if (meta.isCap && meta.capVal === 1 && meta.targetFree && meta.givesCheck && !tactics.takesLast &&
      meta.wb >= 72 && meta.prevLoss >= 12 && meta.matLead === 0) {
    return true;
  }
  // Reglas heredadas sin respaldo de segunda variante en finales con piezas (sin tocar finales puros de peones).
  if (!meta.isBest && !meta.hasSec && meta.mat > 0 && meta.mat <= 20 &&
      ((tactics.pin && meta.wb >= 84) ||
       (meta.isKing && Math.abs(meta.wb - 50) < 2 && meta.prevLoss >= 15))) {
    return true;
  }
  return false;
}

/**
 * Recuperación física general de jugadas Geniales con margen calibrado alto.
 */
export function greatPhysicsRecover(meta, tactics = {}, gapCC38 = 0) {
  if (!meta || !meta.isBest || !meta.hasSec || meta.isRecap || meta.isPromo || tactics.tradingAhead) {
    return false;
  }
  if (meta.wb < 40 || meta.wa < 38 || meta.wb >= 90) return false;
  // 1. Defensa activa bajo amenaza con contraataque a la dama en desventaja material.
  if (!meta.isCap && !meta.inCheck && tactics.attacksQueen && tactics.underAttack && tactics.safeEscape &&
      gapCC38 >= 9 && meta.wb >= 48 && meta.wb <= 56 && meta.matLead < 0) {
    return true;
  }
  // 2. Única jugada precisa de rey que sostiene un final equilibrado.
  if (meta.isKing && !meta.inCheck && !meta.isCap && meta.mat <= 20 &&
      gapCC38 >= 8 && meta.wb >= 46 && meta.wb <= 54 && meta.prevLoss < 5) {
    return true;
  }
  // 3. Captura de peón bajo amenaza (sin escape rutinario ni recaptura de la última jugada) con margen claro.
  if (meta.isCap && meta.capVal === 1 && meta.playedSeeNet === 1 && tactics.underAttack &&
      !tactics.simpleEscape && !tactics.takesLast && gapCC38 >= 12.5 && meta.wb >= 55 && meta.wb < 75 &&
      meta.prevLoss >= 5 && meta.prevLoss < 15) {
    return true;
  }
  // 4. Maniobra a casilla avanzada protegida bajo amenaza con margen >= 11 puntos esperados.
  if (!meta.isCap && !meta.inCheck && tactics.outpost && tactics.underAttack &&
      gapCC38 >= 11 && meta.wb >= 62 && meta.wb < 85 && meta.prevLoss < 10) {
    return true;
  }
  return false;
}

/**
 * Vector de 44 características físicas puras (sin sesgo de etiqueta previa)
 * para el calibrador logístico L2 de Genial.
 */
export function greatFeatures(meta, gap, gapCC38, tactics = {}) {
  const m = meta || {};
  const t = tactics || {};
  const wb = m.wb ?? 50;
  const wa = m.wa ?? 50;
  const prev = m.prevLoss ?? 0;
  const prior = wb - prev;
  return [
    m.isBest ? 1 : 0, m.hasSec ? 1 : 0,
    Math.log1p(Math.max(0, gap || 0)), Math.log1p(Math.max(0, gapCC38 || 0)),
    Math.min(40, gapCC38 || 0) / 40,
    wb / 100, wa / 100, Math.abs(wb - 50) / 50,
    wb >= 88 ? 1 : 0, wb >= 90 ? 1 : 0, wb < 40 ? 1 : 0,
    Math.log1p(Math.max(0, prev)), prior / 100, prior > 78 ? 1 : 0,
    (m.mat ?? 30) / 62, (m.mat ?? 30) <= 26 ? 1 : 0, (m.mat ?? 30) <= 10 ? 1 : 0,
    Math.max(-10, Math.min(10, m.matLead ?? 0)) / 10, Math.log1p(m.legal ?? 20),
    m.isCap ? 1 : 0, (m.capVal ?? 0) / 9, m.capVal === 1 ? 1 : 0, m.capVal === 9 ? 1 : 0,
    Math.max(-5, Math.min(5, m.playedSeeNet ?? 0)) / 5,
    m.targetFree ? 1 : 0, m.isRecap ? 1 : 0, m.isKing ? 1 : 0, m.isCastle ? 1 : 0,
    m.inCheck ? 1 : 0, m.givesCheck ? 1 : 0,
    t.underAttack ? 1 : 0, t.exposed ? 1 : 0, t.safeEscape ? 1 : 0, t.simpleEscape ? 1 : 0,
    t.takesAttacker ? 1 : 0, t.takesLast ? 1 : 0, t.gainsPiece ? 1 : 0, t.tradingAhead ? 1 : 0,
    t.attacksQueen ? 1 : 0, t.outpost ? 1 : 0, t.doubleAttack ? 1 : 0, t.checkingFork ? 1 : 0,
    t.pin ? 1 : 0, t.limited ? 1 : 0
  ];
}

const decisionWeight = m => m.accuracyWeight ?? 1;
const weightSum = list => list.reduce((sum, m) => sum + decisionWeight(m), 0);

function powerMeanAcc(list, p) {
  if (!list.length) return null;
  const s = list.reduce((sum, m) => sum + decisionWeight(m) * (Math.max(0, m.acc) / 100) ** p, 0);
  return 100 * (s / weightSum(list)) ** (1 / p);
}

/**
 * Extrae precisión competitiva (accC10, accW2) y las 13 variables físicas
 * para el modelo anclado de Elo de rendimiento de la ronda 8.
 */
export function eloFeatures(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot) {
  const scored = moves.filter((m) => !m.forced && Number.isFinite(m.acc) && decisionWeight(m) > 0);
  const n = Math.max(1, weightSum(scored));
  const p = scored[0]?.accuracyPower ??
    (isBot ? ANALYSIS_CONFIG.botAccuracy : ANALYSIS_CONFIG.winProbability).meanPower;
  const moverWin = (m) => (m.color === 'w' ? m.winBefore : 100 - m.winBefore);
  const comp10 = scored.filter((m) => {
    const w = moverWin(m);
    return w > 10 && w < 90;
  });
  const accC10 = comp10.length >= 2 ? powerMeanAcc(comp10, p) : accuracy;
  let num = 0, den = 0;
  for (const m of scored) {
    const q = Math.max(0, Math.min(1, moverWin(m) / 100));
    const w = decisionWeight(m) * (0.02 + (4 * q * (1 - q)) ** 2);
    num += w * Math.max(1e-6, m.acc / 100) ** 0.5;
    den += w;
  }
  const accW2 = den > 0 ? 100 * (num / den) ** 2 : accuracy;
  const isErr = (m) => m.tag === 'Error' || m.tag === 'Omisión' || m.tag === 'Error grave';
  const rateErr = weightSum(scored.filter(isErr)) / n;
  const fracLost = weightSum(scored.filter((m) => moverWin(m) <= 10)) / n;
  const compErrRate = comp10.length ? weightSum(comp10.filter(isErr)) / weightSum(comp10) : 0;

  const effAcc = res === 1
    ? 0.6 * accuracy + 0.4 * accW2
    : res === 0
      ? 0.1 * accuracy + 0.5 * accC10 + 0.4 * accW2
      : 0.5 * accuracy + 0.5 * accC10;
  const avgElo = (ownElo + oppElo) / 2;
  const logErr = -Math.log(Math.max(1.5, 100 - effAcc));

  return {
    effAcc,
    avgElo,
    x: [
      effAcc, logErr, Math.max(0, effAcc - 72), Math.max(0, effAcc - 86),
      accC10, accW2, oppAccuracy,
      avgElo, ownElo - oppElo, res,
      (1 - res) * fracLost, compErrRate, rateErr
    ]
  };
}
