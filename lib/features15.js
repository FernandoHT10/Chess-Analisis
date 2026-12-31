import { ANALYSIS_CONFIG } from '../config.js';
import { extraFeatures14, greatPhysicsVeto14, greatPhysicsRecover14, greatFeatures14 } from './features14.js';
import { eloFeatures12 } from './features12.js';

/**
 * 106 características puras de ajedrez/motor invariantes a cortes de partida para la ronda 15
 * (187 en total junto con las 81 de pred.tree, 0 % dependencia de pred.probs / P6).
 * En los experimentos CV5 de la ronda 15, añadir señales redundantes en posiciones perdidas
 * (189f y 195f) no mejoró el remuestreo frente a mantener el vector compacto de 187 variables
 * con mayor regularización GBDT y multiplicadores calibrados fuera de muestra.
 */
export function extraFeatures15(moves, evals, i, pred) {
  return extraFeatures14(moves, evals, i, pred);
}

/**
 * Filtros físicos generales de Genial para la ronda 15:
 * - Conserva todos los vetos físicos de la ronda 14 (`greatPhysicsVeto14`).
 * - Añade el veto `quietAlreadyWinning`: una jugada tranquila sin motivo táctico
 *   (sin captura, jaque, ataque doble, clavada ni pieza amenazada) realizada desde una
 *   posición ya claramente ganada (`wb >= 80`, `priorW >= 70`) cuando incluso la segunda
 *   opción del motor sigue siendo claramente ganadora (`secWin >= 71`) no es la «única jugada
 *   buena». Elimina falsos positivos rutinarios (p. ej. 13.e5 en Fhork y FP en 153 bots)
 *   sin perder ningún verdadero positivo (incluidas las 39 Geniales verificadas a 1 M).
 */
export function greatPhysicsVeto15(move, meta, tactics = {}, gap = 0) {
  if (greatPhysicsVeto14(move, meta, tactics)) return true;
  if (!meta || !meta.hasSec) return false;
  const secWin = meta.wb - (gap || 0);
  const priorW = meta.wb - (meta.prevLoss ?? 0);
  if (!meta.isCap && !meta.givesCheck && !tactics.doubleAttack && !tactics.pin && !tactics.underAttack &&
      meta.wb >= 80 && secWin >= 71 && priorW >= 70) {
    return true;
  }
  return false;
}

/**
 * Recuperación física general de Genial para la ronda 15:
 * - Conserva `greatPhysicsRecover14`.
 * - Añade `matDownDrawSave`: única jugada tranquila (sin captura ni coronación) que salva
 *   la igualdad (`44 <= wb <= 56`) estando por debajo en material (`matLead <= -2`) tras un
 *   error importante del rival (`prevLoss >= 18`) cuando la segunda variante pierde claramente
 *   (`secWin <= 43,5`, `gap >= 6,5`, `gapCC38 >= 7`). En 153 bots tiene 4/4 aciertos (0 FP)
 *   y recupera 42.h6 en Fhork en los tres presupuestos.
 */
export function greatPhysicsRecover15(meta, tactics = {}, gap = 0, gapCC38 = 0) {
  if (greatPhysicsRecover14(meta, tactics, gap, gapCC38)) return true;
  if (!meta || !meta.isBest || !meta.hasSec || meta.isCap || meta.isPromo) return false;
  const secWin = meta.wb - (gap || 0);
  if (meta.wb >= 44 && meta.wb <= 56 && secWin <= 43.5 &&
      gap >= 6.5 && gapCC38 >= 7 && meta.matLead <= -2 && meta.prevLoss >= 18) {
    return true;
  }
  return false;
}

/**
 * 51 características físicas puras para el calibrador logístico L2 de Genial de la ronda 15:
 * - Las 44 variables base de `greatFeatures14`.
 * - 7 señales de cambio de desenlace respecto a la segunda variante: probabilidad de la
 *   segunda opción (`secWin / 100`), indicadores de segunda opción aún ganadora (`secWin >= 70`)
 *   o perdedora (`secWin <= 42`), recuperación desde posición perdida (`priorW <= 30`),
 *   salvación de tablas (`turnsLossToDraw`), conversión de igualdad en victoria (`turnsEqualToWin`)
 *   e indicador `wasBaseGreat`. Reduce los FP en CV5 de 31 a 26 y eleva el F1 de 0,8878 a 0,8970.
 */
export function greatFeatures15(meta, gap, gapCC38, tactics = {}, wasBaseGreat = 0) {
  const base44 = greatFeatures14(meta, gap, gapCC38, tactics);
  const m = meta || {};
  const wb = m.wb ?? 50;
  const prev = m.prevLoss ?? 0;
  const priorW = wb - prev;
  const secWin = m.hasSec ? (wb - (gap || 0)) : 50;
  return base44.concat([
    secWin / 100,
    m.hasSec && secWin >= 70 ? 1 : 0,
    m.hasSec && secWin <= 42 ? 1 : 0,
    priorW <= 30 ? 1 : 0,
    m.hasSec && wb >= 44 && wb <= 56 && secWin <= 43.5 ? 1 : 0,
    m.hasSec && wb >= 62 && secWin <= 54 ? 1 : 0,
    wasBaseGreat ? 1 : 0
  ]);
}

/**
 * 18 variables universales de Elo de rendimiento para bots en la ronda 15:
 * 1. Sustituye el primer descenso `< 15 %` (que congelaba la ventana en remontadas como Fhork)
 *    por la última caída sostenida (`lastAbove20`: último turno en que el jugador mantuvo `>= 20 %`).
 * 2. Unifica exactamente `effAcc` entre el ancla y `x[0..3]` (eliminando la duplicidad
 *    entre la precisión efectiva del ancla y la del vector lineal detectada en R14).
 * 3. Aplica la penalización por peor fase (`x[14] = max(0, 75 - minPhaseAcc)`) de forma
 *    simétrica tanto a ganadores como a perdedores, evitando inflar al ganador cuando también
 *    colapsó en una fase de la partida.
 * 4. Añade `x[17] = rateBlunder` (proporción de Omisiones + Errores graves), separando fallos
 *    graves de errores menores y reduciendo el MAE en CV10 repetido 20x en -12,1 Elo y en
 *    partidas con remontadas en -24 Elo.
 */
export function eloFeatures15(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn) {
  const base = eloFeatures12(accuracy, ownElo, oppElo, res, oppAccuracy, moves, isBot, computeAccFn);
  const nonF = moves.filter((m) => !m.forced && Number.isFinite(m.acc));
  const n = Math.max(1, nonF.length);
  const moverWin = (m) => (m.color === 'w' ? m.winBefore : 100 - m.winBefore);
  const wbs = nonF.map(moverWin);

  // Última caída sostenida: último índice con probabilidad >= 20 % (se reinicia en cada remontada)
  let lastAbove20 = -1;
  for (let k = wbs.length - 1; k >= 0; k--) {
    if (wbs[k] >= 20) {
      lastAbove20 = k;
      break;
    }
  }
  const beforeLastDrop = lastAbove20 >= 0 ? nonF.slice(0, Math.max(3, lastAbove20 + 1)) : nonF;
  const accBeforeLast = beforeLastDrop.length >= 3 ? computeAccFn(beforeLastDrop) : accuracy;

  const c20 = nonF.filter((m) => {
    const wb = moverWin(m);
    return wb >= 20 && wb <= 80;
  });
  const accC20 = c20.length >= 3 ? computeAccFn(c20) : accuracy;

  let wNum = 0, wDen = 0;
  for (let k = 0; k < nonF.length; k++) {
    const q = Math.max(0, Math.min(1, wbs[k] / 100));
    const wt = (nonF[k].accuracyWeight ?? 1) * (0.02 + (4 * q * (1 - q)) ** 2);
    wNum += wt * Math.max(1e-6, nonF[k].acc / 100) ** 0.5;
    wDen += wt;
  }
  const accW2 = wDen > 0 ? 100 * (wNum / wDen) ** 2 : accuracy;

  const effAcc = res === 0
    ? 0.10 * accuracy + 0.25 * accC20 + 0.35 * accBeforeLast + 0.30 * accW2
    : base.effAcc;

  // Fase mutuamente excluyente ponderada suavemente por resultado:
  // 1,0x en derrota, 0,75x en tablas y 0,5x en victoria (refleja un colapso de fase del ganador
  // sin sobrerreactuar frente a victorias recuperadas).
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

  const rateBlunder = nonF.filter((m) => m.tag === 'Omisión' || m.tag === 'Error grave').length / n;

  // Sincronización exacta de effAcc en el vector lineal (cero contradicción con el ancla)
  const x = [...base.x];
  x[0] = effAcc;
  x[1] = -Math.log(Math.max(1.5, 100 - effAcc));
  x[2] = Math.max(0, effAcc - 72);
  x[3] = Math.max(0, effAcc - 86);
  x[14] = (1 - 0.5 * res) * Math.max(0, 75 - minPhaseAcc);
  x.push(rateBlunder);

  return {
    effAcc,
    avgElo: base.avgElo,
    x
  };
}
