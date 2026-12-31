// Consulta opcional para enlaces de partidas públicas. Nunca se envían PGN.
export async function lookupAccuracy(game, kind, fetchFn = fetch) {
  if (!['live', 'daily'].includes(kind)) return null;
  const h = game.pgnHeaders ?? {};
  const player = h.White;
  const date = new Date(Number(game.endTime) * 1000);
  if (!/^[\w-]+$/.test(player ?? '') || !Number.isFinite(date.valueOf())) return null;
  const month = date.toISOString().slice(0, 7).replace('-', '/');
  const url = 'https://api.chess.com/pub/player/' + player.toLowerCase() + '/games/' + month;
  try {
    const response = await fetchFn(url, {
      headers: { 'User-Agent': 'analiza-por-link/1.0', Accept: 'application/json' },
      signal: AbortSignal.timeout(3500)
    });
    if (!response.ok) return null;
    const { games } = await response.json();
    const match = games.find(g => g.url === 'https://www.chess.com/game/' + kind + '/' + game.id &&
      g.white?.username?.toLowerCase() === player.toLowerCase() &&
      g.black?.username?.toLowerCase() === h.Black?.toLowerCase());
    const acc = match?.accuracies;
    if (!acc || ![acc.white, acc.black].every(n => Number.isFinite(n) && n >= 0 && n <= 100)) return null;
    return { white: acc.white, black: acc.black };
  } catch {
    return null;
  }
}
