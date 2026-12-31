import { extraFeatures12, eloFeatures12 } from './features12.js';
import { epContinuousNoCliff } from './round11.js';
import { winToCp, sfToCc } from './classifier.js';

const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

/**
 * 98 características puras de ajedrez/motor invariantes a cortes de partida para la ronda 13
 * (179 en total junto con las 81 de pred.tree, sin fugas de pred.probs):
 * - Las 75 características puras de la ronda 12 (extraFeatures12).
 * - 23 nuevas señales físicas generales: saturación mate-a-mate no óptima,
 *   caída respecto a la posición previa al error rival, múltiples pendientes de
 *   puntos esperados continuos (incluyendo escala Elo de Chess.com k = 0,005756),
 *   contexto de apertura/final simple y afinidad geométrica con la mejor jugada.
 */
export function extraFeatures13(moves, evals, i, pred) {
  const f75 = extraFeatures12(moves, evals, i, pred);
  const m = moves[i];
  const side = m.before.split(' ')[1];
  const toM = (w) => (side === 'w' ? w : 100 - w);
  const wb = toM(evals[i].win);
  const wa = toM(evals[i + 1].win);
  const best = evals[i].best;
  const isBest = best && m.uci === best ? 1 : 0;
  const loss = isBest ? 0 : Math.max(0, wb - wa);
  const prevLoss = pred.meta.prevLoss ?? 0;
  const priorW = wb - prevLoss;

  // 1. Señales de mate-a-mate y extremos (4)
  const isMate100NonBest = wb >= 99.99 && wa >= 99.99 && !isBest ? 1 : 0;
  const isMate0NonBest = wb <= 0.01 && wa <= 0.01 && !isBest ? 1 : 0;
  const mateDropped = wb >= 99.99 && wa < 99.99 ? 1 : 0;
  const allowedMate = wb > 0.01 && wa <= 0.01 ? 1 : 0;

  // 2. Física de Omisión vs Error vs Error grave respecto a la evaluación previa (7)
  const droppedBelowPrior = Math.max(0, priorW - wa);
  const priorWasWorse = priorW < 42 ? 1 : 0;
  const missedWinToEqual = wb >= 72 && wa >= 42 && wa <= 62 && prevLoss >= 10 ? 1 : 0;
  const blunderFromEqualToLost = wb >= 40 && wb <= 65 && wa <= 25 ? 1 : 0;
  const blunderHangBig = pred.tree[48] >= 5 && loss >= 12 ? 1 : 0;
  const prevWasBigBlunder = prevLoss >= 20 ? 1 : 0;
  const ratioLossToMargin = wb > 50
    ? Math.min(3, loss / Math.max(5, wb - 50))
    : Math.min(3, loss / Math.max(5, wb));

  // 3. Múltiples pendientes de EP continuo, apertura/final y geometría respecto a best (12)
  const dEP30nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.0030) - epContinuousNoCliff(wa, 0.0030));
  const dEP45nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.0045) - epContinuousNoCliff(wa, 0.0045));
  const dEP58nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.005756) - epContinuousNoCliff(wa, 0.005756));
  const cpB = winToCp(wb);
  const cpA = winToCp(wa);
  const ccLoss = isBest ? 0 : Math.max(0, sfToCc(cpB) - sfToCc(cpA));
  const ccLossLog = Math.log1p(ccLoss);
  const isOpeningEarly = i < 18 ? 1 : 0;
  const earlySmallLoss = i < 18 && !isBest && loss > 0 && loss < 4.5 ? 1 : 0;
  const isEndgameSimple = (pred.meta.mat ?? 30) <= 12 ? 1 : 0;
  const piece = m.piece ?? (/^O-O/.test(m.san) ? 'k' : m.san.match(/^[KQRBN]/)?.[0].toLowerCase() ?? 'p');
  const pVal = VAL[piece] || 1;
  const capVal = m.captured ? (VAL[m.captured] || 0) : 0;
  const capDiff = m.captured ? (capVal - pVal) : 0;
  const sameFromAsBest = best && m.uci.slice(0, 2) === best.slice(0, 2) ? 1 : 0;
  const sameToAsBest = best && m.uci.slice(2, 4) === best.slice(2, 4) ? 1 : 0;
  const signedWbDist = wb - 50;

  return f75.concat([
    isMate100NonBest, isMate0NonBest, mateDropped, allowedMate,
    droppedBelowPrior, priorWasWorse, missedWinToEqual, blunderFromEqualToLost, blunderHangBig, prevWasBigBlunder, ratioLossToMargin,
    dEP30nc, dEP45nc, dEP58nc, ccLossLog, isOpeningEarly, earlySmallLoss, isEndgameSimple, pVal, capDiff, sameFromAsBest, sameToAsBest, signedWbDist
  ]);
}

/**
 * 17 variables universales de Elo de la ronda 13 (idénticas en entrenamiento, CV y servicio).
 */
export function eloFeatures13(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn) {
  return eloFeatures12(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn);
}
