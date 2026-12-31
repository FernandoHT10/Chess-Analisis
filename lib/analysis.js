import { MODEL_DATA } from './model-data.js';
import { checkGreat, refineStandard } from './round7.js';
import { predictRound8Standard, refineRound8Great, estimateRound8Rating } from './round8.js';
import {
  predictRound10LiveStandard,
  refineRound10LiveGreat,
  calibrateLiveRound10,
  scoreLiveDecisionsRound10,
  estimateRound10LiveAdjustment
} from './round10.js';
import {
  predictRound11LiveStandard,
  refineRound11LiveGreat,
  calibrateLiveRound11,
  scoreLiveDecisionsRound11,
  estimateRound11LiveAdjustment
} from './round11.js';
import {
  ROUND12_BOT,
  predictRound12BotStandard,
  estimateRound12BotRating,
  predictRound12LiveStandard,
  refineRound12LiveGreat,
  calibrateLiveRound12,
  scoreLiveDecisionsRound12,
  estimateRound12LiveAdjustment
} from './round12.js';
import {
  ROUND13_BOT,
  computeMateDistanceInfo,
  applyRound13MatePhysics,
  predictRound13BotStandard,
  estimateRound13BotRating,
  predictRound13LiveStandard,
  refineRound13LiveGreat,
  calibrateLiveRound13,
  scoreLiveDecisionsRound13,
  estimateRound13LiveAdjustment
} from './round13.js';
import {
  ROUND14_BOT,
  computeMateDistanceInfo14,
  applyRound14MatePhysics,
  predictRound14BotStandard,
  refineRound14BotGreat,
  estimateRound14BotRating,
  predictRound14LiveStandard,
  refineRound14LiveGreat,
  calibrateLiveRound14,
  scoreLiveDecisionsRound14,
  estimateRound14LiveAdjustment
} from './round14.js';
import {
  ROUND15_BOT,
  applyRound15MatePhysics,
  predictRound15BotStandard,
  refineRound15BotGreat,
  estimateRound15BotRating,
  predictRound15LiveStandard,
  refineRound15LiveGreat,
  calibrateLiveRound15,
  scoreLiveDecisionsRound15,
  estimateRound15LiveAdjustment
} from './round15.js';
import { extraFeatures } from './features8.js';
import { extraFeatures12 } from './features12.js';
import { extraFeatures13 } from './features13.js';
import { extraFeatures14 } from './features14.js';
import { extraFeatures15 } from './features15.js';
import { bookLength, isMasterBookPosition, specialMove, tempoThreat, tacticalContext, reviewGreat } from './special.js';
import { predictStandardProbs, classifyStandardEnsemble, refineGreatPhysics, epFromWin } from './classifier.js';
import { ANALYSIS_CONFIG } from '../config.js';
import { Chess } from 'chess.js';

export const LATEST_LIVE_VERSION = 15;
export const LATEST_BOT_VERSION = 15;

export function resolveBotVersion({ useRound8 = true, botVersion } = {}) {
  if (Number.isInteger(botVersion)) return botVersion;
  if (!useRound8) return 7;
  return LATEST_BOT_VERSION;
}

export function resolveLiveVersion({
  useRound8 = true,
  useRound9,
  useRound10,
  useRound11,
  useRound12,
  useRound13,
  useRound14,
  useRound15,
  liveVersion
} = {}) {
  if (Number.isInteger(liveVersion)) return liveVersion;
  if (!useRound8) return 7;
  if (useRound9 === false) return 8;
  if (useRound10 === false) return 9;
  if (useRound11 === false) return 10;
  if (useRound12 === false) return 11;
  if (useRound13 === false) return 12;
  if (useRound14 === false) return 13;
  if (useRound15 === false) return 14;
  return LATEST_LIVE_VERSION;
}

/**
 * Convierte una evaluación de Stockfish (cp o mate desde el bando que mueve)
 * a probabilidad de ganar para las Blancas (0 a 100), usando la fórmula de Lichess.
 */
export function scoreToWhiteWin(score, turn) {
  if (!score) return 50;
  let win;
  if (score.type === 'mate') {
    if (score.value === 0) win = 0;
    else win = score.value > 0 ? 100 : 0;
  } else {
    win = 100 / (1 + Math.exp(-ANALYSIS_CONFIG.winProbability.cpScale * score.value));
  }
  return turn === 'b' ? 100 - win : win;
}

// Cambiar la pendiente de la logística sin perder la simetría de los bandos.
// Las puntuaciones de mate se conservan exactamente en ambos extremos.
function rescaleProbability(win, scale) {
  if (win <= 0 || win >= 100) return win;
  return 100 / (1 + ((100 - win) / win) ** scale);
}

export function moveAccuracyFromLoss(loss, params = ANALYSIS_CONFIG.winProbability) {
  // Atenúa el ruido entre búsquedas sin redondear pérdidas pequeñas a cero.
  const effective = Math.max(0, loss * (params.smallLossWeight ?? 1), loss - (params.accuracyMargin ?? 0));
  return 100 * Math.exp(-params.accuracyDecay * effective ** (params.lossPower ?? 1));
}

export function accuracyForMove(before, after, params = ANALYSIS_CONFIG.winProbability) {
  const loss = rescaleProbability(before, params.accuracyScale)
    - rescaleProbability(after, params.accuracyScale);
  return moveAccuracyFromLoss(loss, params);
}

/**
 * Cuenta el material sin peones en el tablero a partir de un FEN.
 */
export function nonPawnMaterialFromFen(fen) {
  const boardPart = fen.split(' ')[0] || '';
  const values = { q: 9, r: 5, b: 3, n: 3 };
  let total = 0;
  for (const ch of boardPart) {
    const v = values[ch.toLowerCase()];
    if (v) total += v;
  }
  return total;
}

function newOpportunity(win, previousLoss) {
  const cfg = ANALYSIS_CONFIG.classification;
  return previousLoss >= cfg.genialOpponentLoss && win >= cfg.genialMinAdvantage &&
    win - previousLoss <= cfg.genialPriorLimit;
}

/** Clasifica una jugada en una de las categorías configuradas. */
export function classifyMove({
  playedUci,
  bestUci,
  winBeforeMover,
  winAfterMover,
  secondBestWinMover,
  hasSecondMove,
  prevMoveLoss = 0,
  comparisonWinMover = winBeforeMover,
  forced = false,
  isBot = false,
  endgame = false,
  quietMove = false,
  tempo = null,
  tactics = {},
  isObviousRecapture = false,
  botVersion = LATEST_BOT_VERSION
}) {
  const cfg = ANALYSIS_CONFIG.classification;
  if (forced) return { tag: 'Forzada', loss: 0, acc: null };
  // Dos búsquedas consecutivas pueden discrepar aun siguiendo la línea principal.
  const engineBest = Boolean(bestUci) && playedUci === bestUci;
  const loss = engineBest ? 0 : Math.max(0, winBeforeMover - winAfterMover);
  const acc = loss === 0 ? 100 : accuracyForMove(winBeforeMover, winAfterMover, accuracyParams(isBot, botVersion));
  const alreadyDecided =
    winBeforeMover >= cfg.genialAlreadyDecidedHigh ||
    winBeforeMover <= cfg.genialAlreadyDecidedLow;
  const keepsMate = winBeforeMover === 100 && winAfterMover === 100;
  const isBest = engineBest || keepsMate || (!alreadyDecided && loss === 0);

  // Una clavada al rey o un jaque doblemente útil puede mantener una
  // victoria clara aunque el motor prefiera otra continuación.
  if (isBot && !engineBest && !isObviousRecapture && winAfterMover >= 80 &&
      prevMoveLoss >= 15 && ((tactics.pin && loss <= 6) || (tactics.checkingFork && loss <= 3))) {
    return { tag: 'Genial', loss, acc, reason: tactics.pin || 'Da jaque y ataca otra pieza a la vez.' };
  }

  // La ventaja puede ser decisiva precisamente por el último error rival.
  // Comparar siempre las dos variantes de la misma búsqueda MultiPV.
  if (engineBest && hasSecondMove && Number.isFinite(secondBestWinMover) && !isObviousRecapture) {
    const gap = comparisonWinMover - secondBestWinMover;
    const fresh = newOpportunity(winBeforeMover, prevMoveLoss);
    const ordinary = !alreadyDecided && winBeforeMover - prevMoveLoss < cfg.genialPriorWinning;
    const tactical = fresh && quietMove && comparisonWinMover >= cfg.genialMinAdvantage;
    const minGap = tactical ? (tempo ? cfg.genialTempoGap : cfg.genialQuietGap) : cfg.genialMinGap;
    const prior = winBeforeMover - prevMoveLoss;
    const balanced = winBeforeMover >= 44 && winBeforeMover <= 56;
    const defense = balanced && prevMoveLoss >= 2 && prior < 50 &&
      (tactics.safeEscape || (tactics.takesAttacker && prevMoveLoss >= 5));
    const centralDefense = defense && tactics.safeEscape && tactics.outpost && gap >= 1;
    const counter = fresh && tactics.takesAttacker && !tactics.coveredTrade && secondBestWinMover < 80 &&
      ((prior <= 55 && gap >= 8) || (prevMoveLoss >= 25 && gap >= 1));
    const decisive = (tactics.castle && gap >= 25 && secondBestWinMover < 60) ||
      (prevMoveLoss >= 15 && tactics.gainsPiece && tactics.takesLast && gap >= 4) ||
      (fresh && tactics.check && gap >= cfg.genialQuietGap);
    const critical = winBeforeMover >= 45 || (prior <= 10 && secondBestWinMover <= 10);
    const routineCapture = !quietMove && !tactics.check && prevMoveLoss < cfg.genialMinGap &&
      !defense && !endgame;
    const routine = tactics.tradingAhead || tactics.coveredTrade ||
      (tactics.simpleEscape && !tempo && (prevMoveLoss >= 5 || !quietMove));
    const qualifies = (ordinary || fresh) && gap >= minGap &&
      (!isBot || (critical && !routineCapture && !routine));
    const exceptional = decisive || counter || (defense && !routine && gap >= 8) || centralDefense;
    if (!tactics.limited && (qualifies || (isBot && exceptional))) {
      if (defense) return { tag: 'Genial', loss, acc, reason: 'Responde a la amenaza y mantiene el equilibrio.' };
      return { tag: 'Genial', loss, acc, reason: tempo || (fresh
        ? 'Aprovecha el error del rival y consigue una ventaja clara.'
        : 'Supera claramente a la segunda opción del motor.') };
    }
  }

  if (isBest) return { tag: 'Mejor', loss, acc };

  const severity = rescaleProbability(winBeforeMover, cfg.severityScale)
    - rescaleProbability(winAfterMover, cfg.severityScale);
  let tag;
  const bot = isBot && cfg.bots;
  const balancedPosition = bot && !endgame && winBeforeMover >= 40 && winBeforeMover <= 60;
  const missed = prevMoveLoss >= cfg.omissionOpponentMinLoss &&
    loss <= prevMoveLoss * (bot ? bot.omissionMaxRatio : cfg.omissionMaxRatio) &&
    winBeforeMover > cfg.omissionMinBefore &&
    winAfterMover <= (bot ? bot.omissionMaxAfter : cfg.omissionMaxAfter);
  // Cerca de los extremos, una diferencia pequeña en probabilidad puede
  // eliminar buena parte de la resistencia o dejar intacta la ventaja.
  if (bot && winBeforeMover < bot.losing && !endgame &&
      (winAfterMover === 0 || winAfterMover > 2) &&
      loss >= bot.losingErrorLoss && (prevMoveLoss < 2 || loss >= 7)) {
    tag = 'Error';
  } else if (loss < (balancedPosition ? bot.equalExcellentLoss : cfg.excelenteMaxLoss) ||
      (bot && loss < bot.clearExcellentLoss &&
      (winBeforeMover < bot.losing || winAfterMover >= bot.clearAdvantage))) {
    tag = 'Excelente';
  } else if (severity < (balancedPosition && prevMoveLoss < 5 ? bot.equalGoodLoss : cfg.buenoMaxLoss)) {
    tag = 'Bueno';
  } else if (bot && missed && loss >= bot.omissionMinLoss && prevMoveLoss >= 15 && winAfterMover > 35) {
    tag = 'Omisión';
  } else if (severity < (bot && !endgame && winBeforeMover < bot.clearAdvantage
      ? bot.imprecisionMaxLoss : cfg.imprecisionMaxLoss)) {
    tag = 'Imprecisión';
  } else if (bot && loss >= bot.majorSwing && winAfterMover <= 35) {
    tag = 'Error grave';
  } else if (missed) {
    tag = 'Omisión';
  } else if (severity < cfg.errorMaxLoss ||
      (bot && prevMoveLoss >= bot.volatileLoss && loss <= 3 * prevMoveLoss && winAfterMover > 0)) {
    tag = 'Error';
  } else {
    tag = 'Error grave';
  }

  return { tag, loss, acc };
}

function accuracyParams(isBot, botVersion = LATEST_BOT_VERSION) {
  if (!isBot) return ANALYSIS_CONFIG.winProbability;
  if (botVersion >= 13) return ANALYSIS_CONFIG.botAccuracy13;
  return botVersion >= 12 ? ANALYSIS_CONFIG.botAccuracy12 : ANALYSIS_CONFIG.botAccuracy;
}

// Media generalizada. Una jugada muy mala tiene influencia limitada incluso
// si su precisión se acerca a cero. Para una sola jugada devuelve su precisión.
export function computeAccuracy(moves, params) {
  const decisions = moves.filter(m => !m.forced);
  if (!decisions.length) return null;
  const p = params?.meanPower ?? decisions[0].accuracyPower ?? accuracyParams(decisions[0].isBot).meanPower;
  let sum = 0, weight = 0;
  for (const m of decisions) {
    const w = m.accuracyWeight ?? 1;
    sum += w * (m.acc / 100) ** p;
    weight += w;
  }
  // Si la fase consultada solo contiene teoría, mostrar su media propia.
  if (!weight) {
    sum = decisions.reduce((s, m) => s + (m.acc / 100) ** p, 0);
    weight = decisions.length;
  }
  return 100 * (sum / weight) ** (1 / p);
}

// En partidas muy tácticas, las jugadas teóricas pueden ocultar varias
// pérdidas importantes. Se gradúa el ajuste por bando y se conserva la
// fórmula original si hay pocas decisiones propias tras la apertura.
function scoreLiveDecisions(moves) {
  for (const color of ['w','b']) {
    const side = moves.filter(m => m.color === color && !m.forced);
    const play = side.filter(m => m.tag !== 'Libro');
    if (play.length < 8) continue;
    const errors = play.filter(m => m.loss >= 10).length;
    // Exigir varias pérdidas y una proporción apreciable de teoría.
    // La ponderación crece gradualmente entre un 10 y un 15 % de libro.
    const intensity = Math.max(0, Math.min(1, (errors - 1) / 4, errors * 4 / play.length));
    const opening = Math.max(0, Math.min(1, ((side.length - play.length) / side.length - 0.10) / 0.05));
    const factor = intensity * opening;
    // La nueva curva corrige sobre todo las pérdidas repetidas de ventaja.
    // Interpolar con la anterior para no penalizar las partidas tranquilas.
    const tactical = ANALYSIS_CONFIG.liveAccuracy;
    // Activar gradualmente entre una pérdida importante de cada cinco
    // decisiones y una de cada cuatro.
    const mix = side[0].live9 ? Math.max(0, Math.min(intensity, (errors / play.length - 0.20) / 0.05)) : 0;
    if (!factor && !mix) continue;
    const params = { ...ANALYSIS_CONFIG.winProbability };
    // Si la precisión sin teoría ya es baja, retirar el peso de la apertura
    // basta. Evitar que la curva de pérdidas amplifique la misma caída.
    const scaleWeight = Math.max(0, Math.min(1, (computeAccuracy(play) - 45) / 10));
    params.accuracyScale += (1 - params.accuracyScale) * factor * scaleWeight / 2;
    for (const m of side) {
      if (mix) m.accuracyPower = params.meanPower + mix * (tactical.meanPower - params.meanPower);
      if (m.tag === 'Libro') {
        if (factor) {
          m.accuracyWeight = 1 - factor;
          m.accuracyWeightReason = 'book';
        }
      } else if (m.loss > 0) {
        const before = color === 'w' ? m.winBefore : 100 - m.winBefore;
        const after = color === 'w' ? m.winAfter : 100 - m.winAfter;
        m.acc = (1 - mix) * accuracyForMove(before, after, params) + mix * accuracyForMove(before, after, tactical);
      }
    }
  }
}

/**
 * Interpola la precisión (0-100) a un Elo usando la tabla configurada.
 */
export function interpolateEloFromAccuracy(accuracy) {
  const { table, minElo, maxElo } = ANALYSIS_CONFIG.eloEstimation;
  if (!Number.isFinite(accuracy) || accuracy < 0 || accuracy > 100) return null;

  if (accuracy <= table[0][0]) {
    const [x0, y0] = table[0];
    const [x1, y1] = table[1];
    const slope = (y1 - y0) / (x1 - x0);
    return Math.max(minElo, y0 + slope * (accuracy - x0));
  }

  for (let i = 0; i < table.length - 1; i++) {
    const [x0, y0] = table[i];
    const [x1, y1] = table[i + 1];
    if (accuracy <= x1) {
      const t = (accuracy - x0) / (x1 - x0);
      return y0 + t * (y1 - y0);
    }
  }

  const [xPrev, yPrev] = table[table.length - 2];
  const [xLast, yLast] = table[table.length - 1];
  const slope = (yLast - yPrev) / (xLast - xPrev);
  return Math.min(maxElo, yLast + slope * (accuracy - xLast));
}

/**
 * Calcula la puntuación estimada de la partida para un jugador, redondeada al paso configurado.
 * El perfil de bots requiere datos completos y las dos precisiones locales.
 */
export function estimatePlayerRating(accuracy, knownElo = null, opponentElo = null, resultScore = null,
  { isBot = false, opponentAccuracy = null, moves = null } = {}) {
  const tableElo = interpolateEloFromAccuracy(accuracy);
  if (tableElo === null) return null;
  if (Array.isArray(moves) && moves.length) {
    const bv = moves[0]?.botVersion ?? 8;
    if (isBot && bv >= 15) {
      const r15 = estimateRound15BotRating(
        accuracy, knownElo, opponentElo, resultScore,
        { opponentAccuracy, moves }, interpolateEloFromAccuracy, computeAccuracy
      );
      if (r15 !== null) return r15;
    }
    if (isBot && bv === 14) {
      const r14 = estimateRound14BotRating(
        accuracy, knownElo, opponentElo, resultScore,
        { opponentAccuracy, moves }, interpolateEloFromAccuracy, computeAccuracy
      );
      if (r14 !== null) return r14;
    }
    if (isBot && bv === 13) {
      const r13 = estimateRound13BotRating(
        accuracy, knownElo, opponentElo, resultScore,
        { opponentAccuracy, moves }, interpolateEloFromAccuracy, computeAccuracy
      );
      if (r13 !== null) return r13;
    }
    if (isBot && bv === 12) {
      const r12 = estimateRound12BotRating(
        accuracy, knownElo, opponentElo, resultScore,
        { opponentAccuracy, moves }, interpolateEloFromAccuracy, computeAccuracy
      );
      if (r12 !== null) return r12;
    }
    const liveAdjust = (anchor, residual, acc, own, opp, res, sideMoves, lv) => {
      if (lv >= 15) return estimateRound15LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      if (lv === 14) return estimateRound14LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      if (lv === 13) return estimateRound13LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      if (lv === 12) return estimateRound12LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      if (lv === 11) return estimateRound11LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      if (lv === 10) return estimateRound10LiveAdjustment(anchor, residual, acc, own, opp, res, sideMoves, computeAccuracy);
      return residual;
    };
    const r8 = estimateRound8Rating(
      accuracy, knownElo, opponentElo, resultScore,
      { isBot, opponentAccuracy, moves }, interpolateEloFromAccuracy, liveAdjust
    );
    if (r8 !== null) return r8;
  }
  const { knownEloWeight, tableEloWeight, roundStep, minElo, maxElo, experimental } =
    ANALYSIS_CONFIG.eloEstimation;
  const hasKnown = typeof knownElo === 'number' && Number.isFinite(knownElo) && knownElo > 0;
  const hasOpp = typeof opponentElo === 'number' && Number.isFinite(opponentElo) && opponentElo > 0;
  const hasResult = [0, 0.5, 1].includes(resultScore);

  let combined;
  if (experimental?.enabled && hasResult) {
    let base = tableElo;
    if (hasKnown && hasOpp) {
      base =
        experimental.tableWeight * tableElo +
        experimental.opponentEloWeight * opponentElo +
        experimental.knownEloWeight * knownElo;
    } else if (hasKnown) {
      base = 0.7 * tableElo + 0.3 * knownElo;
    } else if (hasOpp) {
      base = 0.7 * tableElo + 0.3 * opponentElo;
    }
    const resAdj =
      resultScore === 1
        ? (experimental.winBonus ?? experimental.resultBonus ?? 0)
        : resultScore === 0
          ? (experimental.lossPenalty ?? -(experimental.resultBonus ?? 0))
          : (experimental.drawBonus ?? 0);
    combined = base + resAdj;
    const profile = ANALYSIS_CONFIG.eloEstimation.bots;
    if (isBot && hasKnown && hasOpp && Number.isFinite(opponentAccuracy) &&
        opponentAccuracy >= 0 && opponentAccuracy <= 100) {
      // Reducir gradualmente la corrección fuera del intervalo de Elo observado.
      const weight = Math.max(0, Math.min(1, (2200 - Math.max(knownElo, opponentElo)) / 400));
      let adjusted = combined;
      if (resultScore === 1 && accuracy > profile.winStart) {
        // Conservar la base asimétrica y suavizar el extremo superior de la tabla.
        adjusted += (interpolateEloFromAccuracy(profile.winStart) - tableElo) * experimental.tableWeight
          + (Math.min(accuracy, profile.winKnee) - profile.winStart) * profile.winSlope
          + Math.max(0, accuracy - profile.winKnee) * profile.highSlope;
      } else if (resultScore === 0) {
        // En derrotas importa cuánto se acercó el jugador a la precisión del ganador.
        const gap = Math.max(-20, Math.min(20, accuracy - opponentAccuracy));
        adjusted = profile.lossAt80 + profile.lossSlope * (accuracy - 80)
          + profile.ownWeight * (knownElo - 800) + profile.rivalWeight * (opponentElo - 1000)
          + profile.accuracyGap * gap;
      }
      combined += weight * (adjusted - combined);
    }
  } else {
    combined = hasKnown ? knownEloWeight * knownElo + tableEloWeight * tableElo : tableElo;
  }
  return Math.max(minElo, Math.min(maxElo, Math.round(combined / roundStep) * roundStep));
}

/**
 * Analiza todas las jugadas de una partida a partir de las evaluaciones por posición.
 * evals[i] corresponde a la posición antes de moves[i], y evals[moves.length] a la posición final.
 */
export function analyzeGameMoves(moves, evals, {
  isBot = false, inspect: observe, useRound8 = true, useRound9, useRound10, useRound11, useRound12, useRound13, useRound14, useRound15,
  liveVersion, botVersion
} = {}) {
  const lv = resolveLiveVersion({ useRound8, useRound9, useRound10, useRound11, useRound12, useRound13, useRound14, useRound15, liveVersion });
  const bv = resolveBotVersion({ useRound8, botVersion });
  const r8Active = useRound8 && (isBot ? bv >= 8 : lv >= 8);
  const r9Active = lv >= 9;
  const r10Active = lv === 10;
  const r11Active = lv === 11;
  const r12LiveActive = lv === 12;
  const r13LiveActive = lv === 13;
  const r14LiveActive = lv === 14;
  const r15LiveActive = lv >= 15;
  const r12BotActive = bv === 12;
  const r13BotActive = bv === 13;
  const r14BotActive = bv === 14;
  const r15BotActive = bv >= 15;
  if (evals.length !== moves.length + 1 || !Array.from(evals).every(e =>
    Number.isFinite(e?.win) && e.win >= 0 && e.win <= 100)) {
    throw new Error('Faltan evaluaciones válidas de Stockfish.');
  }
  let prevLoss = 0;
  let prevDCC38 = 0;
  let prevMoverW = 50;
  let prevMoverEp38 = 50;
  let book = bookLength(moves, isBot ? bv : lv);
  const analyzed = moves.map((input, i) => {
    const color = input.before.split(' ')[1];
    // La API y las partidas ya guardadas pueden omitir los campos de
    // chess.js. El enroque también es un movimiento del rey.
    const piece = input.piece ?? (/^O-O/.test(input.san) ? 'k' :
      input.san.match(/^[KQRBN]/)?.[0].toLowerCase() ?? 'p');
    const m = { ...input, color, piece };
    const evalBefore = evals[i];
    const mate = m.san.endsWith('#');
    const best = mate ? m.uci : evalBefore.best;
    const evalAfter = mate ? { win: color === 'w' ? 100 : 0 }
      : m.draw ? { win: 50 } : evals[i + 1];

    const winBeforeMover = color === 'w' ? evalBefore.win : 100 - evalBefore.win;
    const comparisonWin = evalBefore.comparisonWin ?? evalBefore.win;
    const comparisonWinMover = color === 'w' ? comparisonWin : 100 - comparisonWin;
    const winAfterMover = color === 'w' ? evalAfter.win : 100 - evalAfter.win;
    const secondBestWinMover =
      evalBefore.secondWin !== null && evalBefore.secondWin !== undefined
        ? color === 'w'
          ? evalBefore.secondWin
          : 100 - evalBefore.secondWin
        : null;

    const prevMove = i > 0 ? moves[i - 1] : null;
    const isObviousRecapture = Boolean(
      prevMove && prevMove.captured && m.captured && m.to === prevMove.to
    );
    const hasSecondMove = Boolean(evalBefore.secondBest) && m.uci === evalBefore.best;
    const quietMove = !m.captured && !m.promotion && !mate;
    const nonPawnMaterial = nonPawnMaterialFromFen(m.before);
    const inspect = isBot && !m.forced && !mate && !m.draw && !m.promotion && i >= book &&
      (hasSecondMove || (winBeforeMover >= 40 && winAfterMover >= 35 &&
       (prevLoss >= 15 || isObviousRecapture || nonPawnMaterial <= 10 ||
        (m.piece === 'q' && m.captured && winBeforeMover >= 90 && m.uci === best))));
    const tactics = inspect ? tacticalContext(m, prevMove) : undefined;
    const base = classifyMove({
      playedUci: m.uci,
      forced: m.forced,
      isBot,
      endgame: nonPawnMaterial <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial,
      bestUci: best,
      winBeforeMover,
      winAfterMover,
      secondBestWinMover,
      comparisonWinMover,
      hasSecondMove,
      quietMove,
      tactics,
      tempo: hasSecondMove && quietMove && newOpportunity(winBeforeMover, prevLoss)
        ? tempoThreat(m, prevMove) : null,
      prevMoveLoss: prevLoss,
      isObviousRecapture,
      botVersion: bv
    });

    const activeVer = isBot ? bv : lv;
    const special = specialMove(m, base, {
      beforeWin: winBeforeMover, afterWin: winAfterMover, secondWin: secondBestWinMover,
      best, recap: isObviousRecapture, inBook: i < book,
      inMasterBook: activeVer >= 14 && i < book ? isMasterBookPosition(m.after, i) : false,
      continuedBook: !isBot && r8Active && i + 2 < book,
      ply: i,
      version: activeVer
    });
    const { loss, acc } = base;
    const gap =
      secondBestWinMover !== null ? Math.max(0, comparisonWinMover - secondBestWinMover) : 0;
    const decision = { ...base, ...special };
    // En una coronación que solo alcanza la igualdad, la distancia a
    // subpromociones perdedoras por sí sola no acredita una jugada especial.
    if (isBot && m.promotion && decision.tag === 'Genial' && Math.abs(winAfterMover - 50) < 2) {
      decision.tag = 'Mejor';
      decision.reason = undefined;
    }

    const canModel = !m.forced && !mate && !m.draw && Boolean(best) &&
      typeof m.before === 'string' && m.before.split(' ').length >= 4;
    const pred = canModel ? predictStandardProbs({
      move: m,
      best,
      wb: winBeforeMover,
      wa: winAfterMover,
      cwb: comparisonWinMover,
      secW: secondBestWinMover,
      hasSec: hasSecondMove && Number.isFinite(secondBestWinMover),
      mate,
      prevLoss,
      prevDCC38,
      prevMoverW,
      prevMoverEp38,
      isRecap: isObviousRecapture,
      nonPawnMaterial,
      replyBest: evalAfter.best
    }) : null;

    const context = {
      before: winBeforeMover, after: winAfterMover, prevLoss, gap, second: secondBestWinMover,
      best: best === m.uci, recap: isObviousRecapture, material: nonPawnMaterial, previous: prevMove
    };
    let reviewed = tactics && Number.isFinite(tactics.lead) ? reviewGreat(m, decision, tactics, context) : decision;
    if (!special && !m.forced && !mate && !m.draw) {
      if (isBot && pred) {
        reviewed = refineGreatPhysics(reviewed.tag, reviewed.reason, pred.meta, tactics, pred.gapCC38);
        reviewed = checkGreat(reviewed, pred, tactics);
        if (useRound8) {
          const gTactics = tactics ?? (reviewed.tag === 'Genial' ||
            (pred.meta.isBest && pred.meta.hasSec && (pred.gapCC38 >= 5 || ((r14BotActive || r15BotActive) && pred.meta.givesCheck)))
            ? tacticalContext(m, prevMove) : undefined);
          reviewed = r15BotActive
            ? refineRound15BotGreat(reviewed, m, pred, gTactics)
            : r14BotActive
              ? refineRound14BotGreat(reviewed, m, pred, gTactics)
              : refineRound8Great(reviewed, pred, gTactics);
        }
      } else if (!isBot && reviewed.tag === 'Genial' && winBeforeMover < 32) {
        reviewed = { tag: 'Mejor', reason: undefined };
      }
      if (!isBot && r15LiveActive && pred) {
        reviewed = refineRound15LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred, secondBestWinMover);
      } else if (!isBot && r14LiveActive && pred) {
        reviewed = refineRound14LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred, secondBestWinMover);
      } else if (!isBot && r13LiveActive && pred) {
        reviewed = refineRound13LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred, secondBestWinMover);
      } else if (!isBot && r12LiveActive && pred) {
        reviewed = refineRound12LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred, secondBestWinMover);
      } else if (!isBot && r11Active && pred) {
        reviewed = refineRound11LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred, secondBestWinMover);
      } else if (!isBot && r10Active && pred) {
        reviewed = refineRound10LiveGreat(reviewed, m, prevMove, prevLoss, gap, pred);
      }
    }

    let tag = reviewed.tag;
    const reason = reviewed.reason;
    const isSpecialTag = tag === 'Forzada' || tag === 'Libro' || tag === 'Brillante' ||
      tag === 'Astuta' || tag === 'Genial';
    if (!isSpecialTag && pred) {
      if (isBot && r15BotActive) {
        tag = predictRound15BotStandard(pred, extraFeatures15(moves, evals, i, pred));
      } else if (isBot && r14BotActive) {
        tag = predictRound14BotStandard(pred, extraFeatures14(moves, evals, i, pred));
      } else if (isBot && r13BotActive) {
        tag = predictRound13BotStandard(pred, extraFeatures13(moves, evals, i, pred));
      } else if (isBot && r12BotActive) {
        tag = predictRound12BotStandard(pred, extraFeatures12(moves, evals, i, pred));
      } else if (isBot && useRound8) {
        tag = predictRound8Standard(pred, extraFeatures(moves, evals, i, pred));
      } else if (!isBot && r15LiveActive) {
        tag = predictRound15LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else if (!isBot && r14LiveActive) {
        tag = predictRound14LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else if (!isBot && r13LiveActive) {
        tag = predictRound13LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else if (!isBot && r12LiveActive) {
        tag = predictRound12LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else if (!isBot && r11Active) {
        tag = predictRound11LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else if (!isBot && r10Active) {
        tag = predictRound10LiveStandard(pred, extraFeatures(moves, evals, i, pred), m, loss);
      } else {
        tag = classifyStandardEnsemble(pred, isBot);
      }
      const endgame = nonPawnMaterial <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
      if (isBot && tag === 'Error' && !endgame && !m.san.includes('+') &&
          winBeforeMover >= 40 && winBeforeMover <= 60 &&
          loss <= ANALYSIS_CONFIG.classification.bots.balancedErrorLoss &&
          pred.meta.replyQuiet &&
          (!useRound8 || (pred.tree[72] === 0 && prevLoss < 3 && Math.abs(winBeforeMover - 50) <= 5))) {
        tag = 'Imprecisión';
      }
    }
    if (isBot && (r12BotActive || r13BotActive || r14BotActive || r15BotActive) && m.draw && !m.forced &&
        winBeforeMover >= (r15BotActive ? ROUND15_BOT.stalemateMinBeforeWin : r14BotActive ? ROUND14_BOT.stalemateMinBeforeWin : r13BotActive ? ROUND13_BOT.stalemateMinBeforeWin : ROUND12_BOT.stalemateMinBeforeWin)) {
      tag = 'Omisión';
    }

    if (isBot && !useRound8 && pred && !isSpecialTag) tag = refineStandard(tag, pred, MODEL_DATA.tags, MODEL_DATA.multBot);
    observe?.({ i, pred });
    if (i < book && tag !== 'Libro') book = i;

    const epB38 = pred ? pred.epB38 : epFromWin(winBeforeMover, 0.0038);
    const dCC38 = pred ? pred.dCC38 : (best && m.uci === best ? 0 : Math.max(0, epB38 - epFromWin(winAfterMover, 0.0038)));
    prevLoss = loss;
    prevDCC38 = dCC38;
    prevMoverW = winBeforeMover;
    prevMoverEp38 = epB38;

    const mateInfo = computeMateDistanceInfo14(evalBefore, evalAfter, color, mate, Boolean(m.draw));

    return {
      ...m,
      ply: i,
      isBot,
      color,
      best,
      secondBest: evalBefore.secondBest || null,
      winBefore: evalBefore.win,
      winAfter: evalAfter.win,
      ...mateInfo,
      loss,
      acc,
      tag,
      reason,
      gap,
      nonPawnMaterial,
      isTactical:
        tag === 'Brillante' || tag === 'Astuta' || tag === 'Genial' ||
        gap >= ANALYSIS_CONFIG.phases.tacticalMinGap ||
        loss >= ANALYSIS_CONFIG.phases.tacticalMinGap ||
        Boolean(m.captured) ||
        mate || m.san.includes('+')
    };
  });

  if (isBot) {
    for (const m of analyzed) m.botVersion = bv;
    if (r15BotActive) applyRound15MatePhysics(analyzed, { isBot: true });
    else if (r14BotActive) applyRound14MatePhysics(analyzed, { isBot: true });
    else if (r13BotActive) applyRound13MatePhysics(analyzed, { isBot: true });
  } else {
    for (const m of analyzed) m.liveVersion = lv;
  }
  if (!isBot && r8Active) {
    if (r15LiveActive) {
      calibrateLiveRound15(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound15(analyzed, accuracyForMove, computeAccuracy);
    } else if (r14LiveActive) {
      calibrateLiveRound14(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound14(analyzed, accuracyForMove, computeAccuracy);
    } else if (r13LiveActive) {
      calibrateLiveRound13(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound13(analyzed, accuracyForMove, computeAccuracy);
    } else if (r12LiveActive) {
      calibrateLiveRound12(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound12(analyzed, accuracyForMove, computeAccuracy);
    } else if (r11Active) {
      calibrateLiveRound11(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound11(analyzed, accuracyForMove, computeAccuracy);
    } else if (r10Active) {
      calibrateLiveRound10(analyzed);
      refineLiveTactics(analyzed, evals);
      scoreLiveDecisionsRound10(analyzed, accuracyForMove, computeAccuracy);
    } else {
      refineLiveTactics(analyzed, evals);
      if (r9Active) calibrateLive(analyzed);
      scoreLiveDecisions(analyzed);
    }
  }
  return analyzed;
}

// Solo se revisan las fronteras entre clases normales. Ambas probabilidades
// se expresan desde el punto de vista del bando que acaba de jugar.
function calibrateLive(moves) {
  for (const [i, m] of moves.entries()) {
    m.live9 = true;
    if (m.forced) continue;
    const before = m.color === 'w' ? m.winBefore : 100 - m.winBefore;
    const after = m.color === 'w' ? m.winAfter : 100 - m.winAfter;
    const prev = moves[i - 1];
    const prevLoss = prev?.loss ?? 0;
    const quiet = !m.captured && !m.san.includes('+') && !m.promotion;
    const recap = m.captured && prev?.captured && prev.to === m.to;
    const loss = m.loss;
    if (m.tag === 'Mejor' && m.uci !== m.best && loss > 0) {
      m.tag = 'Excelente';
    } else if (m.tag === 'Excelente' && quiet && loss >= 5 && after >= 10 && after <= 90 && before <= 95) {
      m.tag = 'Bueno';
    } else if (m.tag === 'Bueno' && quiet && m.piece !== 'p' && loss <= 3 && Math.abs(before - 50) < 20) {
      m.tag = 'Excelente';
    } else if (m.tag === 'Imprecisión' && quiet && Math.abs(before - 50) <= 20 &&
        Math.abs(after - 50) <= 15 && loss >= 5 && loss <= 7) {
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
  }
}

function refineLiveTactics(moves, evals) {
  const cfg = ANALYSIS_CONFIG.classification;
  for (const [i, m] of moves.entries()) {
    const prior = moves[i - 1], check = moves[i - 2], opportunity = moves[i - 3];
    const before = m.color === 'w' ? m.winBefore : 100 - m.winBefore;
    const after = m.color === 'w' ? m.winAfter : 100 - m.winAfter;
    // Salvar una pieza atacada tiene menos mérito si hay otra defensa
    // comparable y la jugada no crea una amenaza adicional.
    if (m.tag === 'Genial' && !m.captured && m.gap < cfg.genialMinGap && prior) {
      const t = tacticalContext(m, prior);
      if (t.safeEscape && !t.check && !t.pin && !t.doubleAttack && !t.attacksQueen && !t.gainsPiece) {
        m.tag = 'Mejor';
        m.reason = undefined;
      }
    }
    // Tras un vuelco grave, capturar material puede desaprovechar una
    // continuación decisiva aunque aún quede ventaja.
    if (m.tag === 'Imprecisión' && prior?.tag === 'Error grave' && m.captured &&
        before >= 80 && after <= cfg.omissionMaxAfter && m.loss >= cfg.imprecisionMaxLoss) {
      m.tag = 'Omisión';
    }
    // Una recaptura automática puede devolver al rival la ventaja
    // que acababa de perder, incluso con dos omisiones consecutivas.
    if (['Imprecisión', 'Error'].includes(m.tag) && prior?.tag === 'Omisión' &&
        m.captured && prior.captured && m.to === prior.to &&
        m.loss >= cfg.omissionOpponentMinLoss && m.loss <= prior.loss * cfg.omissionMaxRatio &&
        after <= 100 - cfg.omissionMaxAfter) {
      m.tag = 'Omisión';
    }
    // Una pérdida que supera ampliamente la oportunidad recién recibida
    // y deja el bando perdido merece una categoría más severa.
    if (m.tag === 'Omisión' && prior && m.loss >= cfg.errorMaxLoss && after < 30 &&
        m.loss >= 1.5 * prior.loss && (before < 50 || before >= 75)) {
      m.tag = 'Error grave';
    }
    if (m.tag !== 'Error') continue;
    // Conservar el umbral de imprecisión si la maniobra deja la posición
    // equilibrada o si el jaque conserva una ventaja clara.
    const checkMove = m.san.endsWith('+');
    const balanced = !checkMove && Math.abs(before - 50) <= 5 && Math.abs(after - 50) <= 10;
    if (!m.captured && !m.promotion && (balanced || (checkMove && after >= 70)) &&
        m.loss * cfg.severityScale < cfg.imprecisionMaxLoss) {
      m.tag = 'Imprecisión';
      continue;
    }
    const reply = evals[i+1]?.best;
    if (before >= 70 && after <= 50 && m.loss >= 20 && reply && m.after) {
      const board = new Chess(m.after);
      const target = board.get(reply.slice(2,4));
      if (target && ['q','r'].includes(target.type) &&
          board.moves({ verbose: true }).some(r => r.lan === reply && r.san.endsWith('+'))) {
        m.tag = 'Error grave';
        continue;
      }
    }
    // El jaque intermedio y la recaptura no borran la oportunidad anterior.
    if (opportunity?.loss >= 15 && check.captured && check.san.endsWith('+') &&
        prior.captured && prior.to === check.to && m.to === opportunity.to &&
        m.captured && m.loss >= 10 && m.uci !== m.best && !check.loss && !prior.loss) {
      m.tag = 'Omisión';
    }
  }
}

/**
 * Selecciona los índices de posiciones donde se jugó la mejor jugada
 * y conviene ejecutar una segunda pasada con MultiPV 2 para detectar "Genial".
 */
export function selectMultiPV2Candidates(moves, evals) {
  const cfg = ANALYSIS_CONFIG.classification;
  const pieceVal = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };
  const candidates = [];
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const ev = evals[i];
    if (!ev || m.forced || m.uci !== ev.best) continue;

    const color = m.before.split(' ')[1];
    const winBeforeMover = color === 'w' ? ev.win : 100 - ev.win;
    const prevMove = i > 0 ? moves[i - 1] : null;
    const prev = i > 0 ? evals[i - 1] : null;
    const priorWin = prev ? (color === 'w' ? prev.win : 100 - prev.win) : winBeforeMover;
    const prevLoss = winBeforeMover - priorWin;
    if (winBeforeMover <= cfg.genialAlreadyDecidedLow) continue;
    if (winBeforeMover >= cfg.genialAlreadyDecidedHigh && !m.san?.startsWith('O-O')) {
      const endgame = nonPawnMaterialFromFen(m.before) <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
      if (endgame && winBeforeMover < 97 && !m.san?.endsWith('#')) {
        // En finales precisos las jugadas únicas todavía aparecen entre 90 % y 97 %.
      } else {
        if (!prev || prevMove.forced || prevMove.uci === prev.best || m.san?.endsWith('#')) continue;
        const takesPiece = prevMove.to === m.to && m.captured && m.captured !== 'p';
        if (!newOpportunity(winBeforeMover, prevLoss) &&
            !(takesPiece && prevLoss >= 15) &&
            !(winBeforeMover < 96 && prevLoss >= 15)) continue;
      }
    }
    const isObviousRecapture = Boolean(
      prevMove && prevMove.captured && m.captured && m.to === prevMove.to
    );
    const isAsymmetricBlunderRecap = isObviousRecapture &&
      (pieceVal[m.captured] || 0) > (pieceVal[prevMove.captured] || 0) &&
      prev && prevMove.uci !== prev.best && prevLoss >= 25;
    if (isObviousRecapture && !isAsymmetricBlunderRecap) continue;

    candidates.push(i);
  }
  return candidates;
}

/**
 * Evalúa el rendimiento por fases (apertura, tácticas, estrategia y final) para un bando.
 */
export function evaluatePhases(analyzedMoves, color) {
  const cfg = ANALYSIS_CONFIG.phases;
  const sideMoves = analyzedMoves.filter((m) => m.color === color && !m.forced);

  const opening = sideMoves.filter((m) => m.ply < cfg.openingMaxPlies);
  const endgame = sideMoves.filter((m) => m.nonPawnMaterial <= cfg.endgameMaxNonPawnMaterial);
  const middlegame = sideMoves.filter(
    (m) => m.ply >= cfg.openingMaxPlies && m.nonPawnMaterial > cfg.endgameMaxNonPawnMaterial
  );
  const tactics = sideMoves.filter((m) => m.isTactical);
  const strategy = middlegame.filter((m) => !m.isTactical);

  const summarize = (list) => {
    if (!list.length) return { count: 0, accuracy: null, label: 'sin datos' };
    const acc = computeAccuracy(list);
    let label = 'Error grave';
    if (acc >= 92) label = 'Mejor';
    else if (acc >= 83) label = 'Excelente';
    else if (acc >= 72) label = 'Bueno';
    else if (acc >= 64) label = 'Imprecisión';
    else if (acc >= 54) label = 'Error';
    return { count: list.length, accuracy: acc, label };
  };

  return {
    apertura: summarize(opening),
    tacticas: summarize(tactics),
    estrategia: summarize(strategy.length ? strategy : middlegame),
    final: summarize(endgame)
  };
}
