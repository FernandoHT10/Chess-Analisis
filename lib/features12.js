import { ANALYSIS_CONFIG } from '../config.js';
import { extraFeatures, eloFeatures } from './features8.js';
import { epContinuousNoCliff } from './round11.js';

/**
 * 75 características puras de ajedrez/motor invariantes a cortes de partida para la ronda 12:
 * - Las 55 características base de la ronda 8 (extraFeatures).
 * - 20 características físicas adicionales sin fugas del modelo base R6:
 *   EP continuo sin discontinuidad de mate, física de oportunidad/Omisión,
 *   segunda variante del motor y perfil de pieza/quietud.
 */
export function extraFeatures12(moves, evals, i, pred) {
  const base55 = extraFeatures(moves, evals, i, pred);
  const m = moves[i];
  const prev = i > 0 ? moves[i - 1] : null;
  const side = m.before.split(' ')[1];
  const toM = (w) => (side === 'w' ? w : 100 - w);
  const wb = toM(evals[i].win);
  const wa = toM(evals[i + 1].win);
  const best = evals[i].best;
  const isBest = best && m.uci === best ? 1 : 0;
  const loss = isBest ? 0 : Math.max(0, wb - wa);
  const prevLoss = pred.meta.prevLoss ?? 0;

  // 1. Puntos esperados continuos sin discontinuidad en los extremos de mate (6)
  const dEP25nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.0025) - epContinuousNoCliff(wa, 0.0025));
  const dEP38nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.0038) - epContinuousNoCliff(wa, 0.0038));
  const dEP52nc = isBest ? 0 : Math.max(0, epContinuousNoCliff(wb, 0.0052) - epContinuousNoCliff(wa, 0.0052));
  const rawEP38nc = epContinuousNoCliff(wb, 0.0038) - epContinuousNoCliff(wa, 0.0038);
  const mateToWin = wb >= 99.99 && wa >= 90 ? 1 : 0;
  const mateToDraw = wb >= 99.9 && Math.abs(wa - 50) <= 0.5 ? 1 : 0;

  // 2. Física de oportunidad y Omisión frente al error previo del rival (6)
  const priorW = wb - prevLoss;
  const keptGift = wa - priorW;
  const gaveBackRatio = prevLoss > 1 ? Math.min(3, loss / prevLoss) : 0;
  const lossMinusPrev = loss - prevLoss;
  const evalSignFlip = (wb - 50) * (wa - 50) < 0 ? 1 : 0;
  const isZeroNoise = loss > 0 && loss < 0.05 ? 1 : 0;

  // 3. Segunda variante, pérdida relativa, tipo de pieza y quietud (8)
  const isSecondBest = evals[i].secondBest && m.uci === evals[i].secondBest ? 1 : 0;
  const gapToSecondPlayed = evals[i].secondWin != null ? (wa - toM(evals[i].secondWin)) : 0;
  const lossOverWb = wb > 1 ? Math.min(1, loss / wb) : 0;
  const lossOver100mWb = wb < 99 ? Math.min(1, loss / (100 - wb)) : 0;
  const piece = m.piece ?? (/^O-O/.test(m.san) ? 'k' : m.san.match(/^[KQRBN]/)?.[0].toLowerCase() ?? 'p');
  const isMinor = piece === 'n' || piece === 'b' ? 1 : 0;
  const isRook = piece === 'r' ? 1 : 0;
  const quietMove = !m.captured && !m.san.includes('+') && !m.promotion ? 1 : 0;
  const prevWasCapture = prev?.captured ? 1 : 0;

  return base55.concat([
    dEP25nc, dEP38nc, dEP52nc, rawEP38nc, mateToWin, mateToDraw,
    priorW, keptGift, gaveBackRatio, lossMinusPrev, evalSignFlip, isZeroNoise,
    isSecondBest, gapToSecondPlayed, lossOverWb, lossOver100mWb,
    isMinor, isRook, quietMove, prevWasCapture
  ]);
}

/**
 * 17 variables universales de rendimiento para el modelo Huber-IRLS anclado de Elo (ronda 12):
 * añade diferencia de precisión con el rival, colapso por fase mutuamente excluyente,
 * interacción asimétrica de diferencia de Elo con resultado y duración efectiva de la partida.
 */
export function eloFeatures12(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn) {
  const ef = eloFeatures(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot);
  const nonF = moves.filter((m) => !m.forced);
  const endMat = ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
  const openPlies = ANALYSIS_CONFIG.phases.openingMaxPlies;
  const end = nonF.filter((m) => m.nonPawnMaterial <= endMat);
  const open = nonF.filter((m) => m.ply < openPlies && m.nonPawnMaterial > endMat);
  const mid = nonF.filter((m) => m.ply >= openPlies && m.nonPawnMaterial > endMat);
  const phaseAccs = [open, mid, end]
    .filter((a) => a.length >= 3)
    .map((a) => computeAccFn(a))
    .filter(Number.isFinite);
  const minPhaseAcc = phaseAccs.length ? Math.min(...phaseAccs) : accuracy;

  return {
    effAcc: ef.effAcc,
    avgElo: ef.avgElo,
    x: ef.x.concat([
      accuracy - oppAccuracy,
      Math.max(0, 75 - minPhaseAcc) * (1 - res),
      (ownElo - oppElo) * (2 * res - 1),
      Math.log1p(nonF.length)
    ])
  };
}
