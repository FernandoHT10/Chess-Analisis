// Chess.com numera medias jugadas desde cero. El visor reserva el cero
// para la posición inicial y cuenta movimientos completos según el FEN.
export function reviewPosition(link, length) {
  let url;
  try { url = new URL(link); } catch { return 0; }
  if (!/^(www\.)?chess\.com$/i.test(url.hostname)) return 0;
  const raw = url.searchParams.get('move');
  if (!raw || !/^\d+$/.test(raw)) return 0;
  const index = Number(raw);
  return index < length ? index + 1 : 0;
}

export function moveNumber(move) {
  return Number(move.before.split(' ')[5]);
}

export function numberedMove(move) {
  const color = move.before.split(' ')[1];
  return moveNumber(move) + (color === 'b' ? '... ' : '. ') + move.san;
}

function parseTime(value) {
  if (!value || !/^(?:\d+:)?[0-5]?\d:[0-5]\d(?:\.\d+)?$/.test(value)) return null;
  const seconds = value.split(':').reduce((sum, field) => sum * 60 + Number(field), 0);
  return Number.isFinite(seconds) ? seconds : null;
}

// Los relojes pertenecen a cada bando. Una marca ausente corta la cadena
// hasta disponer de otra marca del mismo color. Nunca interpolar tiempos.
export function attachTimes(moves, { game, board }) {
  const timeControl = game?.pgnHeaders?.TimeControl ?? board.getHeaders().TimeControl;
  const control = timeControl?.match(/^(\d+)(?:\+(\d+))?$/);
  const base = game?.timeControl?.baseMs / 1000 || Number(control?.[1]) || null;
  const increment = Number(control?.[2] ?? 0);
  const comments = new Map(board.getComments().map(({ fen, comment }) => [fen, comment]));
  const clocks = game?.isLiveGame && typeof game.moveTimestamps === 'string'
    ? game.moveTimestamps.split(',') : [];
  const start = moves[0]?.before.split(' ')[5] === '1' ? base : null;
  const previous = { w: start, b: start };
  for (const [i, m] of moves.entries()) {
    const side = m.before.split(' ')[1];
    const comment = comments.get(m.after) ?? '';
    const clock = /^\d+$/.test(clocks[i]) ? Number(clocks[i]) / 10
      : parseTime(comment.match(/\[%clk\s+([^\]]+)\]/i)?.[1]);
    const elapsed = parseTime(comment.match(/\[%emt\s+([^\]]+)\]/i)?.[1]);
    if (clock !== null) m.clock = clock;
    if (elapsed !== null) m.elapsed = elapsed;
    else if (control && clock !== null && previous[side] !== null) {
      const spent = previous[side] + increment - clock;
      if (spent >= 0) m.elapsed = Math.round(spent * 1000) / 1000;
    }
    previous[side] = clock;
  }
  return moves;
}

export function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const tenths = Math.round(seconds * 10);
  const fraction = tenths % 10;
  return Math.floor(tenths / 600) + ':' + String(Math.floor(tenths / 10) % 60).padStart(2, '0')
    + (fraction ? ',' + fraction : '');
}
