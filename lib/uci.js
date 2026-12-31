import { scoreToWhiteWin } from './analysis.js';

// Preserva las repeticiones posibles sin arrastrar la historia anterior
// al último avance de peón o captura. El comando identifica también la caché.
export function positionCommands(moves) {
  let base = 'position fen ' + moves[0].before;
  const commands = [base];
  let history = [];
  for (const m of moves) {
    if (m.after.split(' ')[4] === '0') {
      base = 'position fen ' + m.after;
      history = [];
    } else {
      history.push(m.uci);
    }
    commands.push(base + (history.length ? ' moves ' + history.join(' ') : ''));
  }
  return commands;
}

export function terminalEval(last) {
  const mate = last.san.endsWith('#');
  if (!mate && !last.draw) return null;
  const win = mate ? (last.before.split(' ')[1] === 'w' ? 100 : 0) : 50;
  return { win, cp: mate ? null : 0, mate: mate ? 0 : null, best: null, secondBest: null, secondWin: null };
}

// Las cotas parciales de Stockfish no son evaluaciones definitivas.
// MultiPV puede interrumpirse entre la primera y la segunda variante.
export function createSearch(turn, multiPV) {
  let primary, pair, terminal, terminalScore;
  const lines = new Map();
  return (line) => {
    if (typeof line !== 'string') return;
    if (line.startsWith('info ') && !/\b(lowerbound|upperbound)\b/.test(line)) {
      const match = line.match(/\bscore (cp|mate) (-?\d+)/);
      if (!match) return;
      const score = { type: match[1], value: Number(match[2]) };
      const depth = Number(line.match(/\bdepth (\d+)/)?.[1] ?? 0);
      const move = line.match(/\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/)?.[1];
      const win = scoreToWhiteWin(score, turn);
      const whiteSign = turn === 'b' ? -1 : 1;
      const cp = score.type === 'cp' ? whiteSign * score.value : null;
      const mate = score.type === 'mate' ? whiteSign * score.value : null;
      if (!move) {
        if (depth === 0 && score.value === 0) {
          terminal = win;
          terminalScore = { cp, mate, depth };
        }
        return;
      }
      const index = Number(line.match(/\bmultipv (\d+)/)?.[1] ?? 1);
      if (index > 2) return;
      const variants = lines.get(depth) ?? [];
      variants[index] = { move, win, cp, mate, depth };
      lines.set(depth, variants);
      if (index === 1) primary = variants[1];
      if (multiPV === 2 && variants[1] && variants[2] && variants[1].move !== variants[2].move) {
        pair = [variants[1], variants[2]];
      }
      return;
    }
    if (!line.startsWith('bestmove ')) return;
    const [first, second] = pair ?? [primary];
    if (!first && terminal === undefined) throw new Error('Stockfish no devolvió una evaluación completa.');
    return {
      win: first?.win ?? terminal,
      cp: first ? first.cp : (terminalScore?.cp ?? null),
      mate: first ? first.mate : (terminalScore?.mate ?? null),
      depth: first?.depth ?? terminalScore?.depth ?? null,
      best: first?.move ?? null,
      secondWin: second?.win ?? null,
      secondCp: second?.cp ?? null,
      secondMate: second?.mate ?? null,
      secondBest: second?.move ?? null
    };
  };
}

// La segunda búsqueda sirve únicamente para medir la diferencia entre opciones.
// No debe cambiar la puntuación de la jugada anterior ni la primera elección.
export function withAlternative(primary, verification) {
  if (!verification.secondBest || verification.best !== primary.best) return primary;
  return {
    ...primary,
    secondBest: verification.secondBest,
    secondWin: verification.secondWin,
    secondCp: verification.secondCp ?? null,
    secondMate: verification.secondMate ?? null,
    comparisonWin: verification.win
  };
}
