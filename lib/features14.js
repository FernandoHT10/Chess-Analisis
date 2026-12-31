import { extraFeatures13, eloFeatures13 } from './features13.js';
import { greatPhysicsVeto, greatPhysicsRecover, greatFeatures } from './features8.js';
import { winToCp } from './classifier.js';

function epKe(cp) {
  return 100 / (1 + Math.exp(-cp / 420));
}

/**
 * 106 características puras de ajedrez/motor invariantes a cortes de partida para la ronda 14
 * (187 en total junto con las 81 de pred.tree, 0 % dependencia de pred.probs / P6):
 * - Las 98 características puras de la ronda 13 (extraFeatures13).
 * - 8 señales físicas compactas de alta señal: propagación de error rival a través de una
 *   jugada forzada (prevForced, oppErrChain, oppErrChainRatio), escala EP continua de
 *   pendiente 1/420 (inspirada en el análisis comparativo de Knight's Eye), ganancia material
 *   limpia por SEE de la mejor opción y trayectoria de dos turnos (ownTrajectory).
 */
export function extraFeatures14(moves, evals, i, pred) {
  const f98 = extraFeatures13(moves, evals, i, pred);
  const m = moves[i];
  const side = m.before.split(' ')[1];
  const toM = (w) => (side === 'w' ? w : 100 - w);
  const wb = toM(evals[i].win);
  const wa = toM(evals[i + 1].win);
  const best = evals[i].best;
  const isBest = best && m.uci === best ? 1 : 0;
  const loss = isBest ? 0 : Math.max(0, wb - wa);

  // 1. Propagación de error rival a través de jugada forzada (3)
  const prevForced = i > 0 && moves[i - 1].forced ? 1 : 0;
  let oppErrChain = pred.meta.prevLoss ?? 0;
  if (prevForced && i >= 3) {
    const oSide = moves[i - 3].before.split(' ')[1];
    const oToM = (w) => (oSide === 'w' ? w : 100 - w);
    const owb = oToM(evals[i - 3].win);
    const owa = oToM(evals[i - 2].win);
    const obest = evals[i - 3].best;
    const oLoss = obest && moves[i - 3].uci === obest ? 0 : Math.max(0, owb - owa);
    if (oLoss > oppErrChain) oppErrChain = oLoss;
  }
  const oppErrChainRatio = oppErrChain > 1 ? Math.min(3, loss / oppErrChain) : 0;

  // 2. Escala continua de puntos esperados (cp/420), ganancia material SEE y trayectoria local (5)
  const keEpB = epKe(winToCp(wb));
  const keEpA = epKe(winToCp(wa));
  const dKeEp = isBest ? 0 : Math.max(0, keEpB - keEpA);
  const cleanMatWinBest = !isBest && pred.tree[66] >= 1 && pred.tree[67] >= 1 && !pred.meta.isRecap ? 1 : 0;
  const wPrev2 = i >= 2 ? toM(evals[i - 2].win) : wb;
  const ownTrajectory = wb - wPrev2;

  return f98.concat([
    prevForced, oppErrChain, oppErrChainRatio,
    keEpB, keEpA, dKeEp, cleanMatWinBest, ownTrajectory
  ]);
}

/**
 * Filtros físicos generales de Genial para la ronda 14:
 * - Conserva los vetos físicos de la ronda 8 (greatPhysicsVeto).
 * - Añade el veto de captura de peón totalmente indefenso con jaque de dama en igualdad
 *   sin error grave previo (elimina falsos positivos rutinarios como Qxe5+ o Qxf7+ sin
 *   perder ningún verdadero positivo en los 175 partidos verificados).
 */
export function greatPhysicsVeto14(move, meta, tactics = {}) {
  if (greatPhysicsVeto(meta, tactics)) return true;
  if (!meta) return false;
  const piece = move?.piece ?? (/^O-O/.test(move?.san || '') ? 'k'
    : move?.san?.match(/^[KQRBN]/)?.[0].toLowerCase() ?? 'p');
  if (piece === 'q' && meta.isCap && meta.capVal === 1 && meta.targetFree &&
      meta.givesCheck && Math.abs(meta.wb - 50) <= 5 && meta.prevLoss < 10) {
    return true;
  }
  return false;
}

/**
 * Recuperación física general de Genial para la ronda 14:
 * - Conserva greatPhysicsRecover de la ronda 8.
 * - Añade jaques tranquilos que castigan un vuelco masivo (>= 40 pp) estando por debajo en
 *   material y con brecha clara (>= 5,5 pp) frente a la segunda variante (0 FP en 173 partidas).
 */
export function greatPhysicsRecover14(meta, tactics = {}, gap = 0, gapCC38 = 0) {
  if (greatPhysicsRecover(meta, tactics, gapCC38)) return true;
  if (!meta || !meta.isBest || !meta.hasSec || meta.isCap || meta.isPromo) return false;
  if (meta.givesCheck && meta.prevLoss >= 40 && meta.wb >= 90 && gap >= 5.5 && meta.matLead < 0) {
    return true;
  }
  return false;
}

/**
 * 44 características físicas puras para el calibrador logístico L2 de Genial de la ronda 14
 * (reentrenado de forma reproducible en train14.mjs y dentro de cada pliegue en validate14.mjs).
 */
export function greatFeatures14(meta, gap, gapCC38, tactics = {}) {
  return greatFeatures(meta, gap, gapCC38, tactics);
}

/**
 * 17 variables universales de Elo de rendimiento para bots en la ronda 14:
 * - Conserva el vector compacto de 17 variables de la ronda 13 (sin aumentar dimensionalidad),
 *   y sustituye la precisión efectiva del perdedor (`effAcc`) por una combinación centrada en
 *   la fase competitiva antes de quedar perdido (`0,05 acc + 0,35 accC20 + 0,35 accBeforeLost + 0,25 accW2`).
 * - Reduce significativamente el MAE y sesgo de perdedores y el error máximo en CV10, All, Holdout 29 y Overlap 19.
 */
export function eloFeatures14(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn) {
  const base = eloFeatures13(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn);
  const nonF = moves.filter((m) => !m.forced);
  const moverWin = (m) => (m.color === 'w' ? m.winBefore : 100 - m.winBefore);

  const c20 = nonF.filter((m) => {
    const wb = moverWin(m);
    return wb >= 20 && wb <= 80;
  });
  const accC20 = c20.length >= 3 ? computeAccFn(c20) : accuracy;

  let firstLost = nonF.findIndex((m) => moverWin(m) < 15);
  if (firstLost < 0) firstLost = nonF.length;
  const beforeLost = nonF.slice(0, Math.max(3, firstLost));
  const accBeforeLost = beforeLost.length >= 3 ? computeAccFn(beforeLost) : accuracy;

  const w2 = nonF.filter((m) => {
    const wb = moverWin(m);
    return wb > 10 && wb < 90;
  });
  const accW2 = w2.length >= 3 ? computeAccFn(w2) : accuracy;

  const effAcc = res === 0
    ? 0.05 * accuracy + 0.35 * accC20 + 0.35 * accBeforeLost + 0.25 * accW2
    : base.effAcc;

  return {
    effAcc,
    avgElo: base.avgElo,
    x: base.x
  };
}
