import { Chess } from 'chess.js';
import { ANALYSIS_CONFIG } from '../config.js';
import { MODEL_DATA } from './model-data.js';

const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };
const CP_K = ANALYSIS_CONFIG.winProbability.cpScale;

// Mapeo monótono simétrico de centipeones de Stockfish 19 a escala equivalente de Chess.com.
const KX = [0, 120, 250, 450, 650, 1000, 2000];
const KY = [0, 122.1, 337.7, 756.6, 966.8, 1075.9, 1155.1];

export function winToCp(w) {
  if (w >= 99.9999) return 2000;
  if (w <= 0.0001) return -2000;
  return Math.max(-2000, Math.min(2000, -Math.log(100 / w - 1) / CP_K));
}

export function sfToCc(cp) {
  const s = cp < 0 ? -1 : 1;
  const a = Math.abs(cp);
  if (a >= KX[KX.length - 1]) return s * KY[KY.length - 1];
  for (let i = 0; i < KX.length - 1; i++) {
    if (a <= KX[i + 1]) {
      const t = (a - KX[i]) / (KX[i + 1] - KX[i]);
      return s * (KY[i] + t * (KY[i + 1] - KY[i]));
    }
  }
  return s * KY[KY.length - 1];
}

export function epFromWin(w, k = 0.0038) {
  if (w >= 100) return 100;
  if (w <= 0) return 0;
  return 100 / (1 + Math.exp(-k * sfToCc(winToCp(w))));
}

function exchange(board, square, depth = 4) {
  const target = board.get(square);
  if (!depth || !target || target.type === 'k') return 0;
  const attackers = board.attackers(square, board.turn())
    .sort((a, b) => VAL[board.get(a).type] - VAL[board.get(b).type]);
  for (const from of attackers) {
    let capture;
    try { capture = board.move({ from, to: square, promotion: 'q' }); }
    catch { continue; }
    const result = VAL[target.type] + (capture.promotion ? 8 : 0) - exchange(board, square, depth - 1);
    board.undo();
    return Math.max(0, result);
  }
  return 0;
}

function changeTurn(board) {
  const fen = board.fen().split(' ');
  fen[1] = fen[1] === 'w' ? 'b' : 'w';
  fen[3] = '-';
  return new Chess(fen.join(' '));
}

function maxHanging(board, targetColor) {
  const b = board.turn() === targetColor ? changeTurn(board) : board;
  const attColor = b.turn();
  let maxH = 0;
  let cnt = 0;
  const grid = b.board();
  for (let r = 0; r < 8; r++) {
    const row = grid[r];
    for (let c = 0; c < 8; c++) {
      const p = row[c];
      if (!p || p.color !== targetColor || p.type === 'k') continue;
      if (!b.isAttacked(p.square, attColor)) continue;
      const see = exchange(b, p.square);
      if (see > 0) {
        cnt++;
        if (see > maxH) maxH = see;
      }
    }
  }
  return [maxH, cnt];
}

function moveInfo(boardBefore, uci, { needUsHang = true, needOppHang = true, needLegalAfter = true, flippedBefore = null } = {}) {
  if (!uci || uci.length < 4) return null;
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promo = uci[4] || undefined;
  const us = boardBefore.turn();
  const them = us === 'w' ? 'b' : 'w';
  const piece = boardBefore.get(from);
  if (!piece || piece.color !== us) return null;
  const target = boardBefore.get(to);
  const capType = target?.type ?? (piece.type === 'p' && from[0] !== to[0] ? 'p' : null);
  const capVal = capType ? VAL[capType] : 0;
  const targetDefs = target ? boardBefore.attackers(to, them).length : 0;
  const targetFree = target && targetDefs === 0 ? 1 : 0;
  const fromAtt = boardBefore.isAttacked(from, them) ? 1 : 0;
  const fromEnd = fromAtt && !boardBefore.isCheck() && exchange(flippedBefore ?? changeTurn(boardBefore), from) > 0 ? 1 : 0;

  let mv;
  try { mv = boardBefore.move({ from, to, promotion: promo }); } catch { return null; }
  const landedSee = exchange(boardBefore, to);
  const seeNet = capVal - landedSee;
  const givesCheck = boardBefore.isCheck() ? 1 : 0;
  const isMate = givesCheck && boardBefore.isCheckmate() ? 1 : 0;
  const isCastle = /^O-O/.test(mv.san) ? 1 : 0;
  const isPromo = mv.promotion ? 1 : 0;
  const [hungAfterUs, hungAfterUsCnt] = needUsHang ? maxHanging(boardBefore, us) : [0, 0];
  const [hungAfterOpp, hungAfterOppCnt] = needOppHang ? maxHanging(boardBefore, them) : [0, 0];
  const legalAfter = needLegalAfter ? boardBefore.moves().length : 0;
  boardBefore.undo();
  return {
    pieceType: piece.type,
    pieceVal: VAL[piece.type],
    capType,
    capVal,
    targetFree,
    fromAtt,
    fromEnd,
    landedSee,
    seeNet,
    givesCheck,
    isMate,
    isCastle,
    isPromo,
    hungAfterUs,
    hungAfterUsCnt,
    hungAfterOpp,
    hungAfterOppCnt,
    legalAfter
  };
}

function clip(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function softmax(logits) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const out = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - mx);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

function evalTree(node, x) {
  while (Array.isArray(node)) {
    node = x[node[0]] <= node[1] ? node[2] : node[3];
  }
  return node;
}

function predictGbdt(gb, x) {
  const K = gb.init.length;
  const F = gb.init.slice();
  for (let k = 0; k < K; k++) {
    const trees = gb.trees[k];
    let s = F[k];
    for (let t = 0; t < trees.length; t++) s += evalTree(trees[t], x);
    F[k] = s;
  }
  return softmax(F);
}

function predictLogReg(lr, x) {
  const K = lr.b.length;
  const F = new Array(K);
  for (let k = 0; k < K; k++) {
    const w = lr.W[k];
    let s = lr.b[k];
    for (let j = 0; j < w.length; j++) s += w[j] * x[j];
    F[k] = s;
  }
  return softmax(F);
}

function buildFeatures(ctx) {
  const {
    move: m, best, wb, wa, cwb, secW, hasSec, mate,
    prevLoss, prevDCC38, prevMoverW, prevMoverEp38,
    isRecap, nonPawnMaterial: mat, replyBest
  } = ctx;

  const isBest = Boolean(best) && m.uci === best ? 1 : 0;
  const cpB = winToCp(wb), cpA = winToCp(wa);
  const ccB = sfToCc(cpB), ccA = sfToCc(cpA);
  const epB32 = epFromWin(wb, 0.0032), epA32 = epFromWin(wa, 0.0032);
  const epB38 = epFromWin(wb, 0.0038), epA38 = epFromWin(wa, 0.0038);
  const epB44 = epFromWin(wb, 0.0044), epA44 = epFromWin(wa, 0.0044);
  const epB52 = epFromWin(wb, 0.0052), epA52 = epFromWin(wa, 0.0052);

  const rawDiff = wb - wa;
  const rawCC38 = epB38 - epA38;
  const loss = isBest ? 0 : Math.max(0, rawDiff);
  const dCC32 = isBest ? 0 : Math.max(0, epB32 - epA32);
  const dCC38 = isBest ? 0 : Math.max(0, rawCC38);
  const dCC44 = isBest ? 0 : Math.max(0, epB44 - epA44);
  const dCC52 = isBest ? 0 : Math.max(0, epB52 - epA52);
  const cpLoss = isBest ? 0 : Math.max(0, cpB - cpA);
  const ccCpLoss = isBest ? 0 : Math.max(0, ccB - ccA);

  const gap = hasSec ? Math.max(0, cwb - secW) : 0;
  const gapCC38 = hasSec ? Math.max(0, epFromWin(cwb, 0.0038) - epFromWin(secW, 0.0038)) : 0;
  const evalDrift = hasSec ? Math.abs(wb - cwb) : 0;

  const fenParts = m.before.split(' ');
  const color = fenParts[1];
  const fullmove = Number(fenParts[5]) || 1;
  const fenPly = (fullmove - 1) * 2 + (color === 'b' ? 1 : 0);

  let bBefore;
  try { bBefore = new Chess(m.before); } catch { return null; }
  const us = bBefore.turn();
  const them = us === 'w' ? 'b' : 'w';
  const allMoves = bBefore.moves({ verbose: true });
  const legal = allMoves.length;
  let numCaptures = 0, numChecks = 0;
  for (const mv of allMoves) {
    if (mv.captured) numCaptures++;
    if (mv.san.includes('+') || mv.san.includes('#')) numChecks++;
  }
  const boardPieces = bBefore.board().flat().filter(Boolean);
  const totalPieces = boardPieces.length;
  let pawnCount = 0, matLead = 0;
  for (const p of boardPieces) {
    if (p.type === 'p') pawnCount++;
    matLead += p.color === us ? VAL[p.type] : -VAL[p.type];
  }

  const flippedBefore = changeTurn(bBefore);
  const [hungBeforeUs] = maxHanging(flippedBefore, us);
  const pInfo = moveInfo(bBefore, m.uci, { needUsHang: true, needOppHang: !isBest, needLegalAfter: true, flippedBefore });
  const bInfo = isBest ? pInfo : moveInfo(bBefore, best, { needUsHang: true, needOppHang: true, needLegalAfter: false, flippedBefore });

  const hungDelta = pInfo && bInfo ? Math.max(0, pInfo.hungAfterUs - bInfo.hungAfterUs) : 0;
  const bestSavesHung = bInfo ? Math.max(0, hungBeforeUs - bInfo.hungAfterUs) : 0;
  const playedSavesHung = pInfo ? Math.max(0, hungBeforeUs - pInfo.hungAfterUs) : 0;
  const seeGap = pInfo && bInfo ? bInfo.seeNet - pInfo.seeNet : 0;
  const oppThreatDelta = pInfo && bInfo ? bInfo.hungAfterOpp - pInfo.hungAfterOpp : 0;

  let replyIsCap = 0, replyCapVal = 0, replyIsCheck = 0, replyIsMate1 = 0, replySee = 0, replyTakesMoved = 0;
  let replyValid = false;
  if (replyBest && m.after && !mate && !m.draw) {
    try {
      const bAfter = new Chess(m.after);
      const rInfo = moveInfo(bAfter, replyBest, { needUsHang: false, needOppHang: false, needLegalAfter: false });
      if (rInfo) {
        replyValid = true;
        replyIsCap = rInfo.capVal > 0 ? 1 : 0;
        replyCapVal = rInfo.capVal;
        replyIsCheck = rInfo.givesCheck;
        replyIsMate1 = rInfo.isMate;
        replySee = rInfo.seeNet;
        replyTakesMoved = replyBest.slice(2, 4) === m.to ? 1 : 0;
      }
    } catch { /* posición sintética */ }
  }

  const from = m.uci.slice(0, 2);
  const to = m.to ?? m.uci.slice(2, 4);
  const advance = (Number(to[1]) - Number(from[1])) * (color === 'w' ? 1 : -1);
  const moveDist = Math.max(Math.abs(to.charCodeAt(0) - from.charCodeAt(0)), Math.abs(Number(to[1]) - Number(from[1])));
  const isCenter = 'cdef'.includes(to[0]) && '3456'.includes(to[1]) ? 1 : 0;

  const wb100 = wb >= 100 ? 1 : 0, wb0 = wb <= 0 ? 1 : 0;
  const wa100 = wa >= 100 ? 1 : 0, wa0 = wa <= 0 ? 1 : 0;
  const relLose = wb > 0 && wb < 20 ? (wb - wa) / wb : 0;
  const relCCLose = epB38 > 0 && epB38 < 20 ? (epB38 - epA38) / epB38 : 0;
  const relWin = wb > 80 && wb < 100 ? (wb - wa) / (100 - wb) : 0;

  const swingToUs = wb - (100 - prevMoverW);
  const dCCOverPrev = prevDCC38 > 0.5 ? Math.min(5, dCC38 / prevDCC38) : 0;
  const lossOverPrev = prevLoss > 0.5 ? Math.min(5, loss / prevLoss) : 0;

  const inCheck = bBefore.isCheck() ? 1 : 0;
  const givesCheck = pInfo?.givesCheck ?? 0;
  const isCap = pInfo && pInfo.capVal > 0 ? 1 : 0;
  const capVal = pInfo?.capVal ?? 0;
  const pieceVal = pInfo?.pieceVal ?? 1;
  const isPawn = pInfo?.pieceType === 'p' ? 1 : 0;
  const isKing = pInfo?.pieceType === 'k' ? 1 : 0;
  const isQueen = pInfo?.pieceType === 'q' ? 1 : 0;
  const isCastle = pInfo?.isCastle ?? 0;
  const isPromo = pInfo?.isPromo ?? 0;
  const fromAttacked = pInfo?.fromAtt ?? 0;
  const fromEndangered = pInfo?.fromEnd ?? 0;
  const targetFree = pInfo?.targetFree ?? 0;
  const landedSee = pInfo?.landedSee ?? 0;
  const playedSeeNet = pInfo?.seeNet ?? 0;
  const bestCapVal = bInfo?.capVal ?? 0;
  const bestTargetFree = bInfo?.targetFree ?? 0;
  const bestFromEnd = bInfo?.fromEnd ?? 0;
  const bestSeeNet = bInfo?.seeNet ?? 0;
  const bestIsCheck = bInfo?.givesCheck ?? 0;
  const bestIsMate1 = bInfo?.isMate ?? 0;
  const bestIsCastle = bInfo?.isCastle ?? 0;
  const bestIsKing = bInfo?.pieceType === 'k' ? 1 : 0;
  const samePieceBest = best && best.slice(0, 2) === from ? 1 : 0;
  const sameDestBest = best && best.slice(2, 4) === to ? 1 : 0;
  const samePieceTypeBest = pInfo && bInfo && pInfo.pieceType === bInfo.pieceType ? 1 : 0;
  const onlyBestCap = bInfo && bInfo.capVal > 0 && (!pInfo || pInfo.capVal === 0) ? 1 : 0;
  const onlyPlayedCap = pInfo && pInfo.capVal > 0 && (!bInfo || bInfo.capVal === 0) ? 1 : 0;
  const onlyBestCheck = bInfo?.givesCheck && !pInfo?.givesCheck ? 1 : 0;
  const bothCap = pInfo && bInfo && pInfo.capVal > 0 && bInfo.capVal > 0 ? 1 : 0;
  const bothQuiet = pInfo && bInfo && pInfo.capVal === 0 && bInfo.capVal === 0 ? 1 : 0;
  const hungAfterUs = pInfo?.hungAfterUs ?? 0;
  const hungAfterBestUs = bInfo?.hungAfterUs ?? 0;
  const legalAfter = pInfo?.legalAfter ?? 0;
  const recapInt = isRecap ? 1 : 0;
  const hasSecInt = hasSec ? 1 : 0;
  const secVal = secW ?? 0;

  // Vector de características para regresión logística
  const wbN = wb / 100, waN = wa / 100, ebN = epB38 / 100, eaN = epA38 / 100;
  const h_d38 = [0.4, 1.0, 1.8, 2.8, 4.2, 6.0, 8.5, 11.5, 16.0, 22.0, 30.0].map(k => Math.max(0, dCC38 - k) / 10);
  const h_l = [0.5, 1.5, 3.0, 5.5, 9.0, 15.0, 25.0].map(k => Math.max(0, loss - k) / 10);
  const h_eb = [0.10, 0.25, 0.45, 0.55, 0.75, 0.90].map(k => Math.max(0, ebN - k));
  const h_ea = [0.10, 0.25, 0.45, 0.65, 0.85].map(k => Math.max(0, eaN - k));
  const zero_l = loss === 0 ? 1 : 0;
  const neg_raw = rawDiff < -0.2 ? 1 : 0;
  const pos_raw_best = isBest * (rawCC38 > 1.2 ? 1 : 0);
  const losing = wb > 0 && wb < 20 ? 1 : 0;
  const losing_cc = epB38 > 0 && epB38 < 20 ? 1 : 0;
  const winning = wb > 80 && wb < 100 ? 1 : 0;
  const balanced = wb >= 35 && wb <= 65 ? 1 : 0;
  const endg = mat <= 26 ? 1 : 0;
  const simp = mat <= 10 ? 1 : 0;
  const open_ph = mat >= 56 && fenPly < 20 ? 1 : 0;
  const keepsMate = wb100 && wa100 ? 1 : 0;
  const losesMate = wb100 && !wa100 ? 1 : 0;
  const allowsMate = !wb0 && wa0 ? 1 : 0;
  const stillMated = wb0 && wa0 ? 1 : 0;
  const log_d38 = Math.log1p(dCC38), log_l = Math.log1p(loss), log_ccL = Math.log1p(ccCpLoss / 50);
  const log_p38 = Math.log1p(prevDCC38), log_pl = Math.log1p(prevLoss);
  const hungD = Math.min(9, hungDelta) / 9;
  const seeG = clip(seeGap, -9, 9) / 9;
  const oppTD = clip(oppThreatDelta, -9, 9) / 9;
  const replyCapP = replyCapVal >= 3 ? 1 : 0;
  const miss_sig = prevDCC38 >= 9 && epB38 >= 42 && epA38 <= 74 && dCC38 >= 6 ? 1 : 0;
  const ext_best = isBest * ((wb < 12 || wb > 88) && !wb100 && !wb0 ? 1 : 0);
  const vext_best = isBest * ((wb < 5 || wb > 95) && !wb100 && !wb0 ? 1 : 0);
  const quiet = 1 - isCap;
  const in_exc = !isBest && dCC38 < 2 ? 1 : 0;
  const in_bue = !isBest && dCC38 >= 2 && dCC38 < 5 ? 1 : 0;
  const in_imp = !isBest && dCC38 >= 5 && dCC38 < 10 ? 1 : 0;
  const in_err = !isBest && dCC38 >= 10 && dCC38 < 22 ? 1 : 0;
  const in_grv = !isBest && dCC38 >= 22 ? 1 : 0;

  const xLin = [
    isBest, zero_l, neg_raw, pos_raw_best, Math.log1p(Math.max(0, rawCC38)), Math.log1p(Math.max(0, -rawCC38)),
    in_exc, in_bue, in_imp, in_err, in_grv,
    wbN, waN, ebN, eaN, Math.abs(ebN - 0.5),
    dCC32 / 20, dCC38 / 20, dCC44 / 20, dCC52 / 20, loss / 20,
    log_d38, log_l, log_ccL, Math.log1p(cpLoss / 50),
    wb100, wb0, wa100, wa0,
    keepsMate, losesMate, allowsMate, stillMated,
    relLose, relWin, relCCLose,
    losing, losing_cc, winning, balanced,
    hasSecInt, Math.min(40, gap) / 40, Math.min(40, gapCC38) / 40, Math.min(10, evalDrift) / 10,
    samePieceBest, sameDestBest, samePieceTypeBest,
    bestIsMate1, bestIsCheck, bestCapVal / 9, bestTargetFree, bestFromEnd,
    bestIsCastle, bestIsKing,
    onlyBestCap, onlyPlayedCap, onlyBestCheck, bothCap, bothQuiet,
    seeG, clip(playedSeeNet, -9, 9) / 9, clip(bestSeeNet, -9, 9) / 9, oppTD,
    prevDCC38 / 20, prevLoss / 20, log_p38, log_pl, swingToUs / 20, prevMoverEp38 / 100,
    dCCOverPrev, lossOverPrev, miss_sig,
    mat / 62, clip(matLead, -15, 15) / 15, totalPieces / 32, pawnCount / 16,
    Math.min(100, fenPly) / 100, endg, simp, open_ph,
    Math.log1p(legal) / 4, Math.log1p(legalAfter) / 4, Math.log1p(numCaptures) / 3, Math.log1p(numChecks) / 2.5,
    inCheck, givesCheck, isCap, capVal / 9, pieceVal / 9,
    isPawn, isKing, isQueen, isCastle, isPromo,
    moveDist / 7, advance / 7, isCenter,
    recapInt, fromAttacked, fromEndangered, targetFree,
    Math.min(9, landedSee) / 9, hungD, Math.min(9, hungAfterUs) / 9,
    Math.min(9, hungBeforeUs) / 9, Math.min(9, bestSavesHung) / 9, Math.min(9, playedSavesHung) / 9,
    replyIsCap, replyCapVal / 9, replyCapP,
    replyIsCheck, replyIsMate1, clip(replySee, -9, 9) / 9, replyTakesMoved,
    losing * log_ccL, losing * hungD, losing * seeG, losing * replyCapP, losing * relCCLose, losing * (1 - endg),
    winning * log_d38, winning * (1 - eaN),
    ext_best, vext_best, ext_best * quiet, vext_best * quiet, isBest * Math.log1p(legal) / 4,
    (1 - isBest) * zero_l, (1 - isBest) * zero_l * balanced, (1 - isBest) * zero_l * losing, (1 - isBest) * zero_l * winning,
    isBest * keepsMate, (1 - isBest) * keepsMate, isBest * stillMated, (1 - isBest) * stillMated,
    (1 - isBest) * allowsMate, (1 - isBest) * losesMate, (1 - isBest) * bestIsMate1,
    (1 - isBest) * onlyBestCap * log_d38, (1 - isBest) * onlyBestCheck * log_d38,
    log_d38 * log_p38, log_d38 * (1 - eaN), log_d38 * endg, log_d38 * losing, log_d38 * winning,
    ...h_d38, ...h_l, ...h_eb, ...h_ea
  ];

  // Vector de características para los árboles GBDT (exacto a TREE_KEYS)
  const xTree = [
    isBest, dCC38, dCC32, dCC44, dCC52, loss, rawCC38, rawDiff,
    ccCpLoss, cpLoss, epB38, epA38, wb, wa, wb100, wb0, wa100, wa0,
    relLose, relWin, relCCLose, prevDCC38, prevLoss, prevMoverEp38, swingToUs, dCCOverPrev, lossOverPrev,
    hasSecInt, gap, gapCC38, evalDrift, mat, matLead, totalPieces, fenPly, legal, legalAfter, numCaptures, numChecks,
    inCheck, givesCheck, isCap, capVal, pieceVal, isPawn, isKing, isQueen, recapInt,
    samePieceBest, sameDestBest, samePieceTypeBest, bestIsMate1, bestIsCheck, bestCapVal, bestTargetFree, bestFromEnd,
    onlyBestCap, onlyPlayedCap, onlyBestCheck, bothCap, bothQuiet,
    fromAttacked, fromEndangered, targetFree, landedSee, playedSeeNet, bestSeeNet, seeGap, oppThreatDelta,
    hungBeforeUs, hungAfterUs, hungAfterBestUs, hungDelta, bestSavesHung, playedSavesHung,
    replyIsCap, replyCapVal, replyIsCheck, replyIsMate1, replySee, replyTakesMoved
  ];

  return {
    xLin, xTree, dCC38, epB38, gapCC38,
    meta: {
      isBest, hasSec: hasSecInt, wb, wa, prevLoss, mat, matLead, legal,
      inCheck, givesCheck, isCap, capVal, isKing, isCastle, isPromo,
      targetFree, playedSeeNet, isRecap: recapInt,
      replyQuiet: replyValid && replyIsCap === 0
    }
  };
}

export function predictStandardProbs(ctx) {
  const feats = buildFeatures(ctx);
  if (!feats) return null;
  const pLr = predictLogReg(MODEL_DATA.lr, feats.xLin);
  const pG3 = predictGbdt(MODEL_DATA.gb3, feats.xTree);
  const pG4 = predictGbdt(MODEL_DATA.gb4, feats.xTree);
  const [w0, w1, w2] = MODEL_DATA.weights;
  const probs = new Array(pLr.length);
  for (let k = 0; k < probs.length; k++) {
    probs[k] = w0 * pLr[k] + w1 * pG3[k] + w2 * pG4[k];
  }
  return { probs, lin: feats.xLin, tree: feats.xTree, dCC38: feats.dCC38, epB38: feats.epB38, gapCC38: feats.gapCC38, meta: feats.meta };
}

export function classifyStandardEnsemble(pred, isBot) {
  const mult = isBot ? MODEL_DATA.multBot : MODEL_DATA.multLive;
  let bestIdx = 0;
  let bestVal = -1;
  for (let k = 0; k < pred.probs.length; k++) {
    const v = pred.probs[k] * mult[k];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = k;
    }
  }
  return MODEL_DATA.tags[bestIdx];
}

// Reglas físicas calibradas en puntos esperados (escala Chess.com) para filtrar
// falsos positivos evidentes y recuperar jugadas Geniales de margen calibrado alto.
export function refineGreatPhysics(tag, reason, meta, tactics, gapCC38) {
  const {
    isBest, hasSec, wb, wa, prevLoss, mat, matLead, legal,
    inCheck, givesCheck, isCap, capVal, isKing, isCastle, isPromo,
    targetFree, playedSeeNet, isRecap
  } = meta;

  // 1. Filtros físicos contra falsos positivos evidentes:
  const veto =
    // Escapar de jaque con el rey teniendo solo 2 jugadas legales.
    (inCheck && isKing && legal <= 2) ||
    // Jugada tranquila sin jaque en posición claramente perdida.
    (wb < 35 && !isCap && !givesCheck) ||
    // Captura sin jaque en posición claramente perdida sin gran vuelco previo.
    (wb < 35 && isCap && !givesCheck && prevLoss < 30) ||
    // Captura obvia de una pieza completamente desprotegida sin jaque ni contraataque a la última pieza.
    (targetFree && isCap && capVal >= 3 && !givesCheck && !tactics?.takesLast && capVal < 9 && wb < 82 && prevLoss >= 15);

  if (tag === 'Genial') {
    return veto ? { tag: 'Mejor', reason: undefined } : { tag, reason };
  }

  // 2. Recuperación de Geniales mediante margen calibrado en puntos esperados:
  if (veto || !isBest || !hasSec || isRecap || isPromo || tactics?.tradingAhead) return { tag, reason };
  if (wb < 40 || wa < 38) return { tag, reason };
  if (targetFree || tactics?.takesLast || tactics?.safeEscape || tactics?.simpleEscape) return { tag, reason };
  if (inCheck && isKing) return { tag, reason };
  if (isCap && playedSeeNet >= 2) return { tag, reason };

  const prior = wb - prevLoss;
  // Intercambio táctico equilibrado (sin ganar material directo gratis ni jaque rutinario)
  if (isCap && capVal >= 3 && playedSeeNet <= 0 && !givesCheck && wb < 92 && gapCC38 >= 12 && !inCheck && prior <= 76) {
    return { tag: 'Genial', reason: 'El intercambio táctico supera claramente a la segunda opción del motor.' };
  }
  // Captura de peón no trivial con margen calibrado claro
  if (isCap && capVal === 1 && wb < 89 && !inCheck && prior <= 76 &&
      ((prevLoss >= 10 && gapCC38 >= 13.5) || (gapCC38 >= 18 && matLead >= 0))) {
    return { tag: 'Genial', reason: 'La captura supera claramente a las alternativas del motor.' };
  }
  // Jugada tranquila no rutinaria (enroque oportuno, bloqueo de jaque, maniobra clave o final)
  if (!isCap) {
    if (wb < 89) {
      if (isCastle && gapCC38 >= 14 && prevLoss >= 10) {
        return { tag: 'Genial', reason: 'Enroca en el momento oportuno y supera claramente a las demás continuaciones.' };
      }
      if (inCheck && !isKing && gapCC38 >= 18 && prior < 80) {
        return { tag: 'Genial', reason: 'Bloquea el jaque con la única defensa que conserva la posición.' };
      }
      if (!inCheck && gapCC38 >= 17.5 && wb >= 50 && prior <= 76 && matLead >= 0) {
        return { tag: 'Genial', reason: 'Encuentra la única continuación que supera claramente a las alternativas.' };
      }
    }
    if (!inCheck && mat <= 26 && gapCC38 >= 22 && wb < 94) {
      return { tag: 'Genial', reason: 'Encuentra la jugada precisa en el final frente a alternativas inferiores.' };
    }
  }
  return { tag, reason };
}
