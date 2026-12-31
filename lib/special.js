import { Chess, DEFAULT_POSITION } from 'chess.js';
import { positions, extraPositions12, masterPositions14 } from './openings.js';
import { ANALYSIS_CONFIG } from '../config.js';

const openings = positions.map(row => new Set(row));
const openings12 = Array.from(
  { length: Math.max(positions.length, extraPositions12.length) },
  (_, i) => new Set([...(positions[i] ?? []), ...(extraPositions12[i] ?? [])])
);
const masters14 = masterPositions14.map(row => new Set(row));
const openings14 = Array.from(
  { length: Math.max(positions.length, extraPositions12.length, masterPositions14.length) },
  (_, i) => new Set([...(positions[i] ?? []), ...(extraPositions12[i] ?? []), ...(masterPositions14[i] ?? [])])
);

export function isMasterBookPosition(fen, ply) {
  if (!fen || !masters14[ply]) return false;
  return masters14[ply].has(new Chess(fen).hash());
}

export function bookLength(moves, version = 14) {
  if (moves[0]?.before !== DEFAULT_POSITION) return 0;
  if (version >= 14) {
    for (let i = 0; i < moves.length; i++) {
      if (!openings14[i] || !moves[i].after) return i;
      const h = new Chess(moves[i].after).hash();
      if (i === 0 && !masters14[0]?.has(h)) return 0;
      if (!openings14[i].has(h)) return i;
    }
    return moves.length;
  }
  const table = version >= 12 ? openings12 : openings;
  for (let i = 0; i < moves.length; i++) {
    if (!table[i] || !moves[i].after || !table[i].has(new Chess(moves[i].after).hash())) return i;
  }
  return moves.length;
}

const value = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };
const names = { n: 'el caballo', b: 'el alfil', r: 'la torre', q: 'la dama' };
const pieces = board => board.board().flat().filter(Boolean);
export const materialLead = board => pieces(board).reduce((sum, p) =>
  sum + (p.color === board.turn() ? value[p.type] : -value[p.type]), 0);

// Intercambio estático en una casilla. Solo se admiten capturas legales,
// incluida la recaptura del rey y las defensas que aparecen al abrir líneas.
function exchange(board, square, depth = 4) {
  const target = board.get(square);
  if (!depth || !target || target.type === 'k') return 0;
  const attackers = board.attackers(square, board.turn())
    .sort((a, b) => value[board.get(a).type] - value[board.get(b).type]);
  for (const from of attackers) {
    let capture;
    try { capture = board.move({ from, to: square, promotion: 'q' }); }
    catch { continue; } // Una pieza clavada puede atacar, pero no capturar.
    const result = value[target.type] + (capture.promotion ? 8 : 0) - exchange(board, square, depth - 1);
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

// Ganar un tiempo contra la pieza que acaba de moverse requiere una
// amenaza nueva y legal. Una pieza clavada puede atacar sin poder capturar.
export function tempoThreat(m, previous) {
  if (!previous?.to || !m.after || m.captured || m.promotion) return null;
  const after = new Chess(m.after);
  const target = after.get(previous.to);
  const attacker = after.get(m.to);
  if (!target || !attacker || target.color === attacker.color || target.type === 'k' ||
      value[target.type] <= value[attacker.type] || after.isCheck()) return null;
  const from = m.uci.slice(0, 2);
  if (new Chess(m.before).attackers(previous.to, attacker.color).includes(from)) return null;
  const legal = changeTurn(after).moves({ square: m.to, verbose: true });
  if (!legal.some(capture => capture.to === previous.to)) return null;
  return 'Gana un tiempo al atacar ' + names[target.type] + ' en ' + previous.to + '.';
}

// Motivos que no dependen de la recomendación del motor. El resultado se
// combina después con el margen entre variantes y la evaluación del rival.
export function tacticalContext(m, previous) {
  if (!previous || !m.after || m.forced || m.promotion || m.draw || m.san.endsWith('#')) return {};
  const before = new Chess(m.before), after = new Chess(m.after);
  const us = before.turn(), them = after.turn(), from = m.uci.slice(0, 2);
  const piece = before.get(from);
  const attacked = before.attackers(from, them).includes(previous.to);
  const takesAttacker = attacked && m.to === previous.to;
  const safe = exchange(after, m.to) === 0;
  const lead = materialLead(before);
  const endangered = attacked && !before.isCheck() && exchange(changeTurn(before), from) > 0;
  const defenders = after.attackers(m.to, us);
  const targets = pieces(after).filter(p => p.color === them && names[p.type] &&
    after.attackers(p.square, us).includes(m.to));
  // Quitar el objetivo revela si el ataque llega hasta el rey.
  const pin = !after.isCheck() && safe && targets.find(p => {
    const board = new Chess(m.after);
    board.remove(p.square);
    return board.attackers(board.findPiece({ type: 'k', color: them })[0], us).includes(m.to);
  });
  return {
    lead, inCheck: before.isCheck(),
    underAttack: before.isAttacked(from, them),
    attacksQueen: targets.some(p => p.type === 'q'),
    exposed: !safe && !defenders.length,
    limited: before.isCheck() && (piece.type === 'k' || before.moves().length <= 2),
    // Evitar premiar retiradas evidentes y cambios de piezas cuando ya
    // hay material de sobra. Los jaques y amenazas se evalúan por separado.
    simpleEscape: endangered && !after.isCheck() && (!m.captured || takesAttacker || m.captured === 'p') &&
      (!defenders.length || (takesAttacker && defenders.length < after.attackers(m.to, them).length)),
    tradingAhead: lead >= 3 && m.captured && value[m.captured] === value[piece.type] &&
      after.isAttacked(m.to, them),
    coveredTrade: takesAttacker && m.captured === 'p' && piece.type === 'p' &&
      defenders.length >= 2 && defenders.length >= after.attackers(m.to, them).length,
    takesAttacker,
    takesLast: m.to === previous.to && !!m.captured,
    safeEscape: attacked && safe && !m.captured && !!names[piece.type],
    outpost: safe && defenders.some(s => after.get(s).type === 'p') &&
      !after.attackers(m.to, them).some(s => after.get(s).type === 'p'),
    pin: pin && 'Clava ' + names[pin.type] + ' en ' + pin.square + ' contra el rey.',
    checkingFork: after.isCheck() && safe && targets.length > 0,
    doubleAttack: safe && targets.length >= 2,
    gainsPiece: safe && value[m.captured] >= 3,
    check: after.isCheck(),
    castle: /^O-O/.test(m.san)
  };
}

// Solo interviene en la revisión de bots. Para las jugadas sin segunda
// variante se exige un motivo visible en el tablero o una transición de final.
export function reviewGreat(move, result, t, context) {
  const candidate = greatCandidate(move, result, t, context);
  if (candidate.tag !== 'Genial') return candidate;
  const { before, prevLoss, gap, material, best, previous } = context;
  const { piece, captured } = move;
  const pawn = piece === 'p';
  const endgame = material <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
  const retreat = (Number(move.to[1]) - Number(move.uci[1])) * (move.color === 'w' ? 1 : -1) < 0;
  const development = material === 62 && prevLoss < 15 && !t.check && !captured &&
    (pawn ? t.outpost && !t.attacksQueen && prevLoss < 12 : gap < 5) && tempoThreat(move, previous);
  const routineDefense = (t.inCheck && piece === 'k' && before < 55 && !endgame && !captured) ||
    (t.safeEscape && piece === 'r' && t.simpleEscape && !t.check && prevLoss < 5) ||
    (t.safeEscape && t.outpost && material >= 56 && !t.check &&
      ((!prevLoss && gap > 12) || (prevLoss < 1 && t.lead > 0))) ||
    (t.inCheck && !captured && ((piece === 'k' && gap < 10 && t.lead === 0 && before >= 60) ||
      (value[piece] === 3 && t.lead > 1 && gap < 8 && !prevLoss))) ||
    (piece === 'k' && !best && t.lead < 0 && material > 0 && material <= 10 && before === 50 && !t.inCheck);
  const routineTrade = (t.exposed && t.check && !t.takesLast && value[piece] === 3 && value[captured] === 3 &&
      before >= 60 && prevLoss < 10 && !t.attacksQueen && piece === 'b') ||
    (t.exposed && value[piece] === 3 && t.attacksQueen && prevLoss < 10 && before < 55 && !t.check) ||
    (t.exposed && endgame && t.simpleEscape && t.takesAttacker && prevLoss < 8 && !t.check && !t.inCheck) ||
    (endgame && t.exposed && value[piece] === 3 && captured === 'r' && Math.abs(before - 50) < 2 && prevLoss < 1) ||
    (t.gainsPiece && t.takesLast && !t.takesAttacker && before >= 80 && prevLoss < 35 && gap >= 25 && !t.check);
  const routinePawn = pawn && ((t.simpleEscape && captured === 'p' && prevLoss >= 20 && material === 62) ||
    (t.takesAttacker && captured === 'p' && material < 56 && gap < 10 && !t.coveredTrade) ||
    (t.exposed && captured && t.lead < 0 && gap > 25 && !t.inCheck) ||
    (material <= 10 && before > 90 && gap > 0 && context.after < 90 && t.underAttack) ||
    (t.takesAttacker && before >= 75 && !t.exposed && !t.coveredTrade) ||
    (t.gainsPiece && !t.takesLast && before < 75));
  if (development || routineDefense || routineTrade || routinePawn ||
      (!best && t.check && before >= 90 && t.lead > 0 && !captured)) return { tag: 'Mejor' };
  // Un margen grande también aparece al recoger material regalado o
  // retirar una pieza. Aplicar el mismo filtro a ambos caminos de detección.
  const obvious = (t.inCheck && t.takesAttacker && (piece === 'k' || before < 30)) ||
    (t.gainsPiece && prevLoss >= 25 && !t.takesLast && before >= 45 && gap >= 12 &&
      !(t.checkingFork && captured === 'r')) ||
    (t.simpleEscape && t.takesAttacker && prevLoss < 20 && !t.check &&
      piece === 'b' && material > ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial && !t.attacksQueen) ||
    (retreat && t.safeEscape && t.outpost && prevLoss < 6 && !t.check &&
      (gap < 6 || (!prevLoss && !'cdef'.includes(move.to[0])))) ||
    (piece === 'k' && before > 90 && material > 0 && material <= 10 && !t.inCheck && t.lead > 0) ||
    (pawn && captured && t.exposed && prevLoss >= 25 && !t.takesLast &&
      !(before >= 90 && value[captured] >= 3 && gap >= 10));
  return obvious ? { tag: 'Mejor' } : candidate;
}

function greatCandidate(move, result, t, context) {
  const { before, after, prevLoss, gap, second, best, recap, material } = context;
  const { tag, loss } = result;
  const { captured, piece } = move;
  const great = reason => ({ tag: 'Genial', reason });
  const king = piece === 'k';
  const seventh = piece === 'p' && move.to[1] === (move.color === 'w' ? '7' : '2');
  const endgame = material <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
  const simple = material <= 10;
  const takesPiece = captured && captured !== 'p';

  if (tag === 'Genial') {
    // Una captura obvia tras un vuelco muy grande suele bastar por sí sola.
    const freeCapture = captured && captured !== 'q' && !t.check && !t.takesLast && prevLoss >= 40;
    const tradingDown = t.takesLast && t.check && before < 45 && after < 45 && prevLoss < 10;
    return freeCapture || tradingDown ? { tag: 'Mejor' } : result;
  }
  if (tag === 'Brillante' && best && t.check && t.exposed && prevLoss >= 45 && t.lead >= 0 && before >= 80) {
    return great('El jaque aprovecha el error del rival aunque la pieza quede expuesta.');
  }
  if (tag === 'Brillante' && best && before >= 90 && prevLoss >= 15 && t.attacksQueen &&
      (t.exposed || (prevLoss >= 30 && t.lead >= 0 && gap >= 5))) {
    return great('Aprovecha la oportunidad y gana un tiempo contra la dama.');
  }
  if (!['Mejor', 'Excelente', 'Bueno'].includes(tag) || Math.max(before, after) < 40 || after < 35) return result;
  if (recap) {
    // Una recaptura que expone una pieza de mayor valor exige cálculo.
    return best && t.exposed && takesPiece && value[piece] > value[captured] &&
      before <= 60 && after >= 45 && t.lead < 0
      ? great('Recupera material y mantiene la posición aunque la pieza queda expuesta.') : result;
  }
  if (prevLoss >= 15 && loss <= 4 && before - prevLoss < 80) {
    if (!best && value[piece] === 3 && !captured && t.underAttack &&
        before < 80 && after >= 80 && after - before > 5) {
      return great('Reposiciona la pieza atacada y obtiene una ventaja clara.');
    }
    if (t.check && captured === 'q' && t.exposed && t.lead < 0 && after >= 80) {
      return great('El cambio de damas con jaque permite conservar una ventaja clara.');
    }
    if (after >= 80 && before < 100 && prevLoss >= 20) {
      if (t.attacksQueen && t.outpost) return great('Ataca la dama desde una casilla protegida por un peón.');
      if (t.simpleEscape && t.safeEscape && t.lead <= 2 && prevLoss >= 40) {
        return great('Pone la pieza a salvo y conserva la ventaja que acaba de conceder el rival.');
      }
    }
    if (simple && king && (Math.abs(after - 50) < 3 ||
        (t.outpost && (t.inCheck || (t.lead < 0 && prevLoss >= 30 && after >= 75))))) {
      return great('Encuentra una casilla clave para el rey en el final.');
    }
    if (simple && best && seventh && after >= 80) return great('Deja el peón a un paso de coronar.');
    if (!best && t.safeEscape && t.outpost && prevLoss >= 30 && after >= 80) {
      return great('Salva la pieza en una casilla protegida y conserva la ventaja.');
    }
    if (!best && loss <= 2 && t.takesLast && t.gainsPiece && t.lead <= 0 && after >= 80) {
      return great('Aprovecha la pieza desprotegida y obtiene una ventaja clara.');
    }
  }
  if (!best || tag !== 'Mejor' || t.tradingAhead) return result;
  if (material > 0 && material <= 5 && t.lead <= 0 && before >= 90 && before < 100 &&
      after < 100 && after - before >= 2 && !captured) {
    return great('Refuerza la ventaja en el final sin tener material de más.');
  }
  if (piece === 'q' && captured && t.doubleAttack && before >= 90 && t.lead < 0) {
    return great('Gana material con la dama y ataca dos piezas a la vez.');
  }
  if (material === 0 && before >= 90 && before < 100 && after >= 88 && t.lead === 1 &&
      new Chess(move.before).moves().length === 2) {
    return great('Con solo dos opciones en el final de peones, mantiene una ventaja decisiva.');
  }
  if (t.outpost && t.lead <= 0 && before >= 75 &&
      ((t.gainsPiece && prevLoss >= 45) || (piece === 'q' && t.lead < 0 && prevLoss >= 30 && gap >= 2))) {
    return great('Aprovecha el error y coloca la pieza en una casilla protegida por un peón.');
  }
  // Un único peón apoyado por el rey entra en una secuencia de mate.
  if (material === 0 && piece === 'p' && !captured && before > 90 && after === 100 &&
      move.to[1] === (move.color === 'w' ? '5' : '4') && t.lead === 1) {
    const board = new Chess(move.after);
    if (pieces(board).length === 3 && board.isAttacked(move.to[0] + (move.color === 'w' ? '6' : '3'), move.color)) {
      return great('Avanza el último peón con apoyo del rey y asegura el mate.');
    }
  }
  if (endgame && piece === 'q' && !captured && t.check && !t.checkingFork &&
      before >= 90 && prevLoss >= 30 && t.lead <= 2) {
    return great('Aprovecha el error con un jaque de dama decisivo en el final.');
  }
  if (simple && t.check && t.safeEscape && before >= 80 && before < 100 && prevLoss >= 7) {
    return great('Salva la pieza con jaque en un final favorable.');
  }
  if (before >= 88 && t.takesAttacker && takesPiece && (before < 95 || gap >= 2) && prevLoss >= 25) {
    return great('Elimina al atacante y mantiene una ventaja decisiva.');
  }
  if (before >= 90) {
    if (piece === 'p' && takesPiece && t.exposed && prevLoss >= 25 && gap >= 10) {
      return great('Gana material con el peón aunque el rival pueda recapturarlo.');
    }
    if (prevLoss >= 25 && gap >= 4 && t.gainsPiece && t.lead < 3) {
      return great('Aprovecha la última jugada para ganar el intercambio.');
    }
    return result;
  }

  // Comparar variantes de la misma búsqueda. Un rey en jaque puede tener
  // varias respuestas legales y solo una que conserve la posición.
  if (!Number.isFinite(second)) return result;
  const minor = value[piece] === 3;
  if (minor && captured === 'p' && gap >= 15 && Math.abs(before - 50) < 3 &&
      prevLoss >= 5 && !t.takesLast) {
    return great('La captura del peón mantiene el equilibrio frente a una alternativa inferior.');
  }
  if (minor && !captured && !t.simpleEscape &&
      ((t.safeEscape && prevLoss >= 5 && gap >= 4 && before >= 60 && before < 70) ||
       (t.outpost && !t.underAttack && before < 45 && gap >= 5))) {
    return great('Encuentra una casilla segura que mejora la posición frente a la segunda línea.');
  }
  if (minor && t.inCheck && t.takesLast && gap >= 25 && prevLoss >= 5) {
    return great('Elimina la pieza que da jaque y evita una pérdida importante.');
  }
  if (simple && piece === 'r' && t.check && prevLoss >= 8 && gap >= 4 && before >= 55 && before < 80) {
    return great('El jaque de torre aprovecha la oportunidad en el final.');
  }
  if (minor && !captured && !t.underAttack && material === 62 && prevLoss >= 10 &&
      gap >= 5 && before >= 50 && before < 60) {
    return great('Activa una pieza menor y conserva la iniciativa en la apertura.');
  }
  if (minor && t.simpleEscape && !captured && before >= 75 && before < 90 &&
      prevLoss >= 10 && gap >= 15 && t.lead <= 1) {
    return great('Encuentra una retirada que mantiene la ventaja sobre las otras variantes.');
  }
  if (t.castle && prevLoss >= 10 && gap >= 3 && before >= 50 && before < 75) {
    return great('Enroca en el momento oportuno y supera las demás continuaciones.');
  }
  if (minor && t.inCheck && t.outpost && !captured && gap >= 3 && before >= 50 && before < 65) {
    return great('Interpone una pieza protegida por un peón y conserva la ventaja.');
  }
  if (minor && t.safeEscape && 'cdef'.includes(move.to[0]) && !t.check && before < 60 && t.lead <= 0 &&
      ((t.simpleEscape && gap >= 3 && prevLoss >= 3) || (before < 50 && gap >= 6))) {
    return great('Retira la pieza hacia el centro y evita una pérdida de evaluación.');
  }
  if (t.exposed && !t.takesLast && captured === 'q' && gap >= 7 && prevLoss >= 5) {
    return great('Elige el cambio de damas que conserva la ventaja.');
  }
  if (minor && value[captured] === 3 && !t.gainsPiece) {
    const counter = t.attacksQueen && gap >= 8 && prevLoss >= 4;
    const defense = before < 50 && ((gap >= 2 && prevLoss >= 10 && t.lead < 0) ||
      (gap >= 9 && t.check && !t.takesLast));
    const critical = t.takesLast && !t.takesAttacker && gap >= 20;
    const converts = gap >= 6 && prevLoss >= 20 && before >= 60 && before <= 75;
    const central = !t.takesAttacker && !t.attacksQueen && 'cdef'.includes(move.to[0]) &&
      gap >= 5 && before >= 45 && before < 70 && (prevLoss >= 10 || (piece === 'n' && t.check && prevLoss >= 7));
    if ((t.exposed && (counter || defense || critical || central)) || converts) {
      return great('El cambio de piezas menores es más fuerte que la segunda variante.');
    }
  }
  if (piece === 'p' && t.underAttack && !captured && t.outpost && before < 60 &&
      ((t.lead < 0 && gap >= 7) || (before >= 55 && prevLoss >= 5 && gap >= 5))) {
    return great('Avanza a una casilla protegida y evita que aumente la desventaja.');
  }
  if (piece === 'p' && t.underAttack && captured === 'p' && material === 62 && prevLoss >= 8 &&
      gap >= 6 && before < 70 && t.lead === 0 && (t.exposed || (!t.takesAttacker && before < 50))) {
    return great('Encuentra el cambio de peones más fuerte de la apertura.');
  }
  if (piece === 'p' && !t.simpleEscape && t.takesAttacker && captured === 'p' && before >= 45 &&
      before < 55 && ((prevLoss >= 2 && gap >= 12) || (prevLoss >= 7 && gap >= 6 && t.exposed))) {
    return great('Elimina el peón atacante y mantiene el equilibrio.');
  }
  const kingDefense = king && t.lead > 0 && prevLoss >= 3 && before >= 70 && before < 80;
  if (t.inCheck && !captured && piece !== 'p' && gap >= (kingDefense ? 2 : king ? 8 : 6) &&
      after >= 60 && prevLoss < 10) {
    return great(king ? 'El rey evita el jaque y conserva una ventaja clara.' :
      'Bloquea el jaque y conserva más ventaja que las otras defensas.');
  }
  if (t.exposed && captured && gap >= 10 && (
      (t.lead < 0 && piece !== 'p' && prevLoss < 10) ||
      (t.takesAttacker && before < 45 && prevLoss >= 15) || (endgame && prevLoss < 5) ||
      (piece === 'p' && material < 56 && !t.takesAttacker && prevLoss >= 10 && before >= 75 && t.lead === 0))) {
    return great('La captura deja la pieza expuesta, pero supera claramente a la segunda opción.');
  }
  if (t.safeEscape && simple && gap >= 20 && before >= 60) {
    return great('Salva la pieza sin ceder la ventaja en el final.');
  }
  if (!captured && t.outpost && prevLoss >= 8 && gap >= 8 && before >= 55 && before < 75) {
    return great('Aprovecha la oportunidad para ocupar una casilla protegida por un peón.');
  }
  if (piece === 'p' && after >= 55 && before < 75) {
    const threat = gap >= 2 && t.attacksQueen && tempoThreat(move, context.previous);
    if (threat) return great(threat);
    const center = !captured && !t.underAttack && 'de'.includes(move.to[0]) &&
      Math.abs(Number(move.to[1]) - Number(move.uci[1])) === 2 && t.lead === 0 &&
      gap >= 2 && prevLoss >= 2 && prevLoss < 7 && before >= 60;
    if (center || (gap >= 5 && prevLoss >= 7 && !t.underAttack && !captured) ||
        (gap >= 10 && captured && t.underAttack && !t.takesLast)) {
      return great('El peón mantiene una ventaja que las otras variantes reducen.');
    }
  }
  if (material === 0 && king && Math.abs(before - 50) < 1 && second < 43 && gap >= 2) {
    return great('La alternativa del motor deja al rey en desventaja en el final de peones.');
  }
  if (t.inCheck && gap >= 12 && after >= 40 &&
      (t.takesAttacker || (t.limited && t.lead >= 0 && (!captured || t.takesLast)))) {
    return great('Responde al jaque y evita una pérdida importante.');
  }
  if (t.check && ((t.takesAttacker && gap >= 6 && before >= 60 && before < 75 && after >= 60) ||
      (t.lead < 3 && gap >= 3 && (t.checkingFork || t.safeEscape) && prevLoss >= 4) ||
      (t.checkingFork && t.lead <= 1 && gap >= 1 && prevLoss >= 10) ||
      (simple && before <= 55 && gap >= 8))) {
    return great('El jaque es más fuerte que las demás continuaciones.');
  }
  if (takesPiece && t.takesAttacker && prevLoss >= 9 && gap >= (prevLoss >= 20 ? 2 : 4) &&
      (t.lead < 0 || endgame) && (!t.check || t.inCheck)) {
    return great('Elimina al atacante y aprovecha la oportunidad de contraatacar.');
  }
  const exchange = takesPiece && value[piece] === value[captured] && prevLoss >= 8 && before >= 45 && before < 80 &&
    !t.simpleEscape && !t.gainsPiece && !t.takesLast && t.lead >= 0 && t.lead <= 1;
  const pawnBreak = (t.coveredTrade && prevLoss >= 35 && before >= 70) || (seventh && captured);
  if ((exchange && gap >= 8) || (pawnBreak && gap >= 12)) {
    return great('La captura supera claramente a la segunda variante del motor.');
  }
  if (!captured && !t.inCheck && !move.promotion) {
    const strategic = endgame && before >= 55 && before < 75 && gap >= 8;
    const attack = !king && before >= 78 && gap >= 12 && (!t.underAttack || t.pin);
    const pawnPush = piece === 'p' && t.lead < 0 && before >= 80 && prevLoss >= 15 && gap >= 4;
    const defense = t.outpost && prevLoss >= 8 && gap >= 8 && before >= 44 && before < 55;
    if ((t.lead <= 1 && (strategic || attack)) || pawnPush || defense) {
      return great(t.pin || 'Encuentra una continuación que supera a las alternativas del motor.');
    }
    if (before >= 55 && before <= 80 && (gap >= 8 || (endgame && gap >= 3 && prevLoss >= 5))) {
      const threat = tempoThreat(move, context.previous);
      if (threat) return great(threat);
    }
  }
  return result;
}

function sacrifice(m, before, after, winning = false) {
  const paid = value[m.captured] ?? 0;
  const color = before.turn();
  let previous;
  for (const piece of pieces(after)) {
    if (piece.color !== color || !names[piece.type] || value[piece.type] < paid + 2) continue;
    if (!after.isAttacked(piece.square, after.turn())) continue;
    const balance = exchange(after, piece.square) - paid;
    if (balance < 2) continue;
    const lead = pieces(before).reduce((sum, p) =>
      sum + (p.color === color ? value[p.type] : -value[p.type]), 0);
    // En posición ganada, devolver material sobrante o salvar una pieza más
    // valiosa a cambio de igualar el material no basta para ser Brillante.
    if (winning) {
      // Comparar también el valor íntegro ofrecido antes de recapturar.
      if (lead > value[piece.type] - paid) continue;
      if (lead >= balance) {
        previous ??= changeTurn(before);
        if (exchange(previous, m.uci.slice(0, 2)) >= balance) continue;
      }
    }
    const from = piece.square === m.to ? m.uci.slice(0, 2) : piece.square;
    if (before.isAttacked(from, after.turn())) {
      previous ??= changeTurn(before);
      if (exchange(previous, from) >= balance) continue;
    }
    // Si la jugada simplemente rescata una pieza atacada de mayor valor
    // dejando atrás una pieza menor, no constituye un sacrificio real.
    const movedFrom = m.uci.slice(0, 2);
    if (piece.square !== m.to && before.isAttacked(movedFrom, after.turn())) {
      previous ??= changeTurn(before);
      if (exchange(previous, movedFrom) > balance) continue;
    }
    return { type: 'sacrifice', behind: lead < balance, direct: piece.square === m.to,
      reason: 'Ofrece ' + names[piece.type] + ' en ' + piece.square + ' a cambio de compensación táctica.' };
  }
  return null;
}

function threat(board, to) {
  const side = board.turn() === 'w' ? 'b' : 'w';
  const targets = pieces(board).filter(p => p.color !== side && value[p.type] >= 3);
  const hits = (pos, sq) => targets.filter(p =>
    pos.get(p.square)?.color === board.turn() && pos.attackers(p.square, side).includes(sq) &&
    (value[p.type] > value[pos.get(sq).type] || !pos.isAttacked(p.square, board.turn())));
  if (hits(board, to).length >= 2) return { type: 'fork', reason: 'Ataca dos objetivos a la vez.' };
  if (board.isCheck()) return null;
  // ¿Qué podría hacer si el rival no responde a la amenaza?
  const next = changeTurn(board);
  for (const move of next.moves({ verbose: true })) {
    if (move.san.endsWith('#')) return { type: 'mate', reason: 'Amenaza mate en ' + move.to + '.' };
    if (!move.san.endsWith('+') || move.piece === 'k') continue;
    next.move(move);
    const fork = hits(next, move.to).length >= 2 && exchange(next, move.to) === 0;
    next.undo();
    if (fork) return { type: 'fork', square: move.to, reason: 'Prepara un ataque doble con jaque en ' + move.to + '.' };
  }
  return null;
}

export function specialMove(m, base, {
  beforeWin, afterWin, secondWin, best, recap, inBook,
  inMasterBook = false, continuedBook = false, ply = 0, version = 13
}) {
  const cfg = ANALYSIS_CONFIG.special;
  if (m.forced || m.draw || m.san.endsWith('#')) return null;
  // En la ronda 14 el repertorio de dos niveles combina la frecuencia real de maestros
  // (Lichess Masters, ply 1-6) con el catálogo ECO CC0: las líneas principales de maestros
  // toleran gambitos teóricos hasta 10,5 pp, mientras que líneas no magistrales tempranas
  // (ply < 3) requieren <= 3,5 pp para evitar etiquetar salidas irregulares como Libro.
  let bookLimit;
  if (version >= 14) {
    if (inMasterBook) bookLimit = cfg.bookMasterMaxLoss ?? 10.5;
    else if (ply < 3) bookLimit = cfg.bookEarlyNonMasterMaxLoss ?? 3.5;
    else bookLimit = continuedBook ? cfg.bookMaxLoss + 1.5 : cfg.bookMaxLoss;
  } else {
    // Dos posiciones teóricas posteriores confirman la línea cuando la
    // evaluación oscila ligeramente alrededor del límite de la apertura.
    bookLimit = continuedBook ? cfg.bookMaxLoss + 1.5 : cfg.bookMaxLoss;
  }
  if (inBook && base.loss <= bookLimit) {
    return { tag: 'Libro', reason: 'Sigue una variante conocida del repertorio de aperturas.' };
  }
  if (recap || !m.after || m.promotion || /^O-O/.test(m.san)) return null;
  const queenOffer = m.san.startsWith('Q') && !m.captured && afterWin >= cfg.materialWin &&
    base.loss <= 15 && beforeWin < 100;
  const brilliant = base.loss <= cfg.compensatedMaxLoss && afterWin >= cfg.brilliantMinWin &&
    (secondWin ?? beforeWin) < cfg.alreadyWinning;
  const tricky = (['Bueno', 'Imprecisión', 'Error'].includes(base.tag) ||
    (base.tag === 'Mejor' && afterWin < cfg.materialWin)) &&
    beforeWin >= cfg.trickyMinWin && beforeWin <= (cfg.trickyMaxWin ?? cfg.alreadyWinning) &&
    afterWin >= cfg.trickyMinWin && afterWin <= (cfg.trickyMaxWin ?? cfg.alreadyWinning) &&
    m.uci !== best;
  if (!brilliant && !tricky && !queenOffer) return null;
  const before = new Chess(m.before), after = new Chess(m.after);
  const winning = Math.min(beforeWin, afterWin, secondWin ?? beforeWin) >= cfg.materialWin;
  const offer = sacrifice(m, before, after, winning);
  // Un sacrificio que deja déficit real pero mantiene una clara ventaja
  // admite algo más de variación entre dos búsquedas del motor.
  const limit = offer?.behind && afterWin >= cfg.materialWin ? cfg.compensatedMaxLoss : cfg.brilliantMaxLoss;
  // Una entrega directa sin captura necesita respaldo del motor. Para la
  // dama se comprueba también la compensación de atacar varias piezas.
  const multiAttack = queenOffer && offer?.direct &&
    pieces(after).filter(p => p.color === after.turn() && names[p.type] &&
      after.attackers(p.square, before.turn()).includes(m.to)).length >= 2;
  if (offer && (multiAttack || (brilliant && base.loss <= limit &&
      (!offer.direct || m.captured || m.uci === best)))) return { tag: 'Brillante', reason: offer.reason };
  if (!tricky || !best || base.loss > 10 || m.captured) return null;
  // En la ronda 13 se descartan dos falsos positivos físicos invariantes al presupuesto:
  // posiciones de tablas exactas sin pérdida (50,0 → 50,0) y amenazas elementales de mate
  // en los tres primeros lances de la apertura (p. ej. mate pastor temprano).
  if (version >= 13 && base.loss === 0 && Math.abs(beforeWin - 50) < 0.5 && Math.abs(afterWin - 50) < 0.5) return null;
  const advance = (Number(m.to[1]) - Number(m.uci[1])) * (before.turn() === 'w' ? 1 : -1);
  const idea = offer || threat(after, m.to);
  if (!idea || ((advance < 0 || base.loss > 8 || base.tag === 'Mejor') && !idea.square)) return null;
  if (version >= 13 && idea.type === 'mate' && Number(m.before.split(' ')[5] || 99) <= 3) return null;
  const alternative = new Chess(m.before);
  let move;
  try { move = alternative.move(best); } catch { return null; }
  const similar = idea.type === 'sacrifice'
    ? sacrifice({ ...move, uci: best }, before, alternative, winning)
    : threat(alternative, move.to);
  if (similar?.type === idea.type && similar.square === idea.square) return null;
  if (!offer && !before.isCheck() && threat(changeTurn(before), m.uci.slice(0, 2))?.type === idea.type) return null;
  return { tag: 'Astuta', reason: idea.reason };
}
