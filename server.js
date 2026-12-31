import { lookupAccuracy } from './lib/official.js';
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { Chess } from 'chess.js';
import { decodeTCN } from './lib/tcn.js';
import { attachTimes } from './lib/moves.js';

const PORT = Number(process.env.PORT) || 3000;
const CACHE_TTL_MS = 15 * 60 * 1000;
const CACHE_MAX_ENTRIES = 200;
const RATE_WINDOW_MS = 60 * 1000;
const RATE_MAX_REQUESTS = 25;

const gameCache = new Map();
const rateLimits = new Map();

function getClientIp(req) {
  const fwd = req.headers['x-forwarded-for'];
  if (typeof fwd === 'string' && fwd.trim()) {
    return fwd.split(',')[0].trim();
  }
  return req.socket?.remoteAddress || 'unknown';
}

function checkRateLimit(ip) {
  const now = Date.now();
  const entry = rateLimits.get(ip);
  if (!entry || now - entry.windowStart >= RATE_WINDOW_MS) {
    rateLimits.set(ip, { windowStart: now, count: 1 });
    return true;
  }
  if (entry.count >= RATE_MAX_REQUESTS) {
    return false;
  }
  entry.count += 1;
  return true;
}

function getCachedGame(key) {
  const entry = gameCache.get(key);
  if (!entry) return null;
  if (Date.now() - entry.ts > CACHE_TTL_MS) {
    gameCache.delete(key);
    return null;
  }
  return entry.data;
}

function setCachedGame(key, data) {
  if (gameCache.size >= CACHE_MAX_ENTRIES) {
    const oldestKey = gameCache.keys().next().value;
    if (oldestKey !== undefined) gameCache.delete(oldestKey);
  }
  gameCache.set(key, { ts: Date.now(), data });
}

function parseElo(val) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : null;
}

function formatMoves(board, game) {
  const moves = board.history({ verbose: true }).map((m) => ({
    san: m.san,
    forced: new Chess(m.before).moves().length === 1,
    uci: m.from + m.to + (m.promotion || ''),
    to: m.to,
    promotion: m.promotion || null,
    captured: m.captured || null,
    before: m.before,
    after: m.after
  }));
  if (moves.length && board.isDraw()) moves.at(-1).draw = true;
  return attachTimes(moves, { board, game });
}

async function fetchUpstream(url, accept = 'application/json') {
  const res = await fetch(url, {
    headers: {
      Accept: accept,
      'User-Agent': 'analiza-por-link/1.0'
    }
  });
  if (!res.ok) {
    throw new Error(`El sitio respondió HTTP ${res.status}. Verifica que el enlace corresponda a una partida pública.`);
  }
  return accept === 'application/json' ? res.json() : res.text();
}

async function loadChessCom(pathname) {
  const id = pathname.match(/\d{6,}/)?.[0];
  if (!id) throw new Error('No se encontró el ID numérico de la partida en el enlace de chess.com.');

  const endpoints = pathname.includes('/computer/')
    ? [`computer/callback/game/${id}`]
    : pathname.includes('/coach/')
      ? [`coach/callback/game/${id}`]
      : pathname.includes('/daily/')
        ? [`callback/daily/game/${id}`]
        : pathname.includes('/live/')
          ? [`callback/live/game/${id}`]
          : [`callback/live/game/${id}`, `callback/daily/game/${id}`];

  let data;
  let lastError, kind;
  for (const ep of endpoints) {
    try {
      data = await fetchUpstream(`https://www.chess.com/${ep}`);
      kind = ep.startsWith('callback/') ? ep.split('/')[1] : null;
      break;
    } catch (err) {
      lastError = err;
    }
  }
  if (!data) throw lastError || new Error('No se pudo obtener la partida desde chess.com.');

  const g = data.game;
  if (!g) throw new Error('La respuesta de chess.com no contiene datos de partida.');
  if (!g.isFinished) {
    throw new Error('La partida aún no ha terminado. Solo se analizan partidas finalizadas.');
  }

  const h = g.pgnHeaders || {};
  const initialSetup = typeof g.initialSetup === 'string' ? g.initialSetup.trim() : '';
  const board = initialSetup && initialSetup.includes('/') ? new Chess(initialSetup) : new Chess();

  const decoded = decodeTCN(g.moveList || '');
  decoded.forEach((m) => {
    try {
      return board.move(m);
    } catch (err) {
      const pieceFrom = board.get(m.from);
      const pieceTo = board.get(m.to);
      if (pieceFrom?.type === 'k' && pieceTo?.type === 'r' && pieceFrom.color === pieceTo.color) {
        const san = m.to[0] === 'h' ? 'O-O' : m.to[0] === 'a' ? 'O-O-O' : null;
        if (san) return board.move(san);
      }
      throw err;
    }
  });

  // Extraer Elo de cabeceras PGN o de la información de jugadores
  let whiteElo = parseElo(h.WhiteElo);
  let blackElo = parseElo(h.BlackElo);
  if (data.players) {
    const pTop = data.players.top;
    const pBot = data.players.bottom;
    if (pTop?.color === 'white' && !whiteElo) whiteElo = parseElo(pTop.rating);
    if (pTop?.color === 'black' && !blackElo) blackElo = parseElo(pTop.rating);
    if (pBot?.color === 'white' && !whiteElo) whiteElo = parseElo(pBot.rating);
    if (pBot?.color === 'black' && !blackElo) blackElo = parseElo(pBot.rating);
  }

  return {
    source: 'chess.com',
    isBot: pathname.includes('/computer/') || pathname.includes('/coach/'),
    officialAccuracy: await lookupAccuracy(g, kind),
    white: h.White || 'Blancas',
    black: h.Black || 'Negras',
    whiteElo,
    blackElo,
    result: h.Result || '',
    duration: g.startTime > 0 && g.endTime > g.startTime ? g.endTime - g.startTime : null,
    moves: formatMoves(board, g)
  };
}

async function loadLichess(pathname) {
  const seg = pathname.split('/').filter(Boolean)[0] || '';
  const id = seg.slice(0, 8);
  if (!/^[a-zA-Z0-9]{8}$/.test(id)) {
    throw new Error('El enlace de Lichess no parece corresponder a una partida válida.');
  }

  const pgn = await fetchUpstream(
    `https://lichess.org/game/export/${id}?clocks=true&evals=false`,
    'application/x-chess-pgn'
  );
  const board = new Chess();
  board.loadPgn(pgn);
  const h = board.getHeaders();
  if (!h.Result || h.Result === '*') {
    throw new Error('La partida aún no ha terminado. Solo se analizan partidas finalizadas.');
  }

  return {
    source: 'lichess.org',
    white: h.White || 'Blancas',
    black: h.Black || 'Negras',
    whiteElo: parseElo(h.WhiteElo),
    blackElo: parseElo(h.BlackElo),
    result: h.Result,
    moves: formatMoves(board)
  };
}

async function loadGameFromUrl(rawLink) {
  if (!rawLink) throw new Error('Debes ingresar un enlace de partida.');
  let parsed;
  try {
    parsed = new URL(rawLink);
  } catch {
    throw new Error('El enlace ingresado no es una URL válida.');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Solo se permiten enlaces HTTP o HTTPS.');
  }

  const host = parsed.hostname.replace(/^www\./, '').toLowerCase();
  if (host !== 'chess.com' && host !== 'lichess.org') {
    throw new Error('Dominio no permitido. Solo se aceptan enlaces de chess.com y lichess.org.');
  }

  const cacheKey = `${host}:${parsed.pathname}`;
  const cached = getCachedGame(cacheKey);
  if (cached) return cached;

  const game = host === 'chess.com'
    ? await loadChessCom(parsed.pathname)
    : await loadLichess(parsed.pathname);

  if (!game.moves.length) {
    throw new Error('La partida no contiene jugadas para analizar.');
  }

  setCachedGame(cacheKey, game);
  return game;
}

function loadGameFromPgn(pgnText) {
  if (typeof pgnText !== 'string' || !pgnText.trim()) {
    throw new Error('Pega un PGN válido para analizar.');
  }
  const board = new Chess();
  try {
    board.loadPgn(pgnText.trim());
  } catch {
    throw new Error('No se pudo leer el PGN. Verifica el formato.');
  }
  const h = board.getHeaders();
  const moves = formatMoves(board);
  if (!moves.length) {
    throw new Error('El PGN no contiene jugadas.');
  }
  return {
    source: 'pgn',
    isBot: [h.WhiteTitle, h.BlackTitle].includes('BOT') || [h.WhiteType, h.BlackType].includes('program'),
    white: h.White || 'Blancas',
    black: h.Black || 'Negras',
    whiteElo: parseElo(h.WhiteElo),
    blackElo: parseElo(h.BlackElo),
    result: h.Result || '',
    moves
  };
}

function readJsonBody(req, maxBytes = 512 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error('El cuerpo de la petición es demasiado grande.'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch {
        reject(new Error('JSON inválido.'));
      }
    });
    req.on('error', reject);
  });
}

const engineDir = ['bin', 'src']
  .map((d) => `node_modules/stockfish/${d}/`)
  .find((d) => existsSync(d + 'stockfish-19.js') && existsSync(d + 'stockfish-19-lite-single.js'));

if (!engineDir) {
  throw new Error('No se encontró Stockfish 19 en node_modules/stockfish. Ejecuta: npm install');
}

const SECURITY_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin'
};

function send(res, status, contentType, body, extraHeaders = {}) {
  res.writeHead(status, {
    'Content-Type': contentType,
    ...SECURITY_HEADERS,
    ...extraHeaders
  });
  res.end(body);
}

const server = http.createServer(async (req, res) => {
  const u = new URL(req.url, 'http://localhost');

  try {
    if (req.method === 'GET' && u.pathname === '/') {
      return send(res, 200, 'text/html; charset=utf-8', await readFile('index.html'));
    }

    if (req.method === 'GET' && u.pathname === '/config.js') {
      return send(res, 200, 'text/javascript; charset=utf-8', await readFile('config.js'));
    }

    if (req.method === 'GET' && ['/lib/analysis.js', '/lib/classifier.js', '/lib/round7.js', '/lib/round8.js', '/lib/round10.js', '/lib/round11.js', '/lib/round12.js', '/lib/round13.js', '/lib/round14.js', '/lib/round15.js', '/lib/features8.js', '/lib/features12.js', '/lib/features13.js', '/lib/features14.js', '/lib/features15.js', '/lib/model8.js', '/lib/model12.js', '/lib/model13.js', '/lib/model14.js', '/lib/model15.js', '/lib/residual.js', '/lib/model-data.js', '/lib/uci.js', '/lib/special.js', '/lib/openings.js', '/lib/moves.js'].includes(u.pathname)) {
      return send(res, 200, 'text/javascript; charset=utf-8', await readFile(u.pathname.slice(1)));
    }

    if (req.method === 'GET' && u.pathname === '/lib/eval-cache.js') {
      return send(res, 200, 'text/javascript; charset=utf-8', await readFile('lib/eval-cache.js'));
    }

    if (req.method === 'GET' && u.pathname === '/chess.js') {
      return send(res, 200, 'text/javascript; charset=utf-8', await readFile('node_modules/chess.js/dist/esm/chess.js'));
    }
    if (req.method === 'GET' && /^\/assets\/pieces\/[wb][PNBRQK]\.svg$/.test(u.pathname)) {
      return send(res, 200, 'image/svg+xml', await readFile(u.pathname.slice(1)), {
        'Cache-Control': 'public, max-age=86400'
      });
    }
    if (req.method === 'GET' && u.pathname === '/style.css') {
      return send(res, 200, 'text/css; charset=utf-8', await readFile('style.css'));
    }

    const engineMatch = u.pathname.match(
      /^\/engine\/(stockfish-19(?:-lite)?(?:-single)?\.(js|wasm))$/
    );
    if (req.method === 'GET' && engineMatch) {
      const fileName = engineMatch[1];
      const ext = engineMatch[2];
      const contentType = ext === 'js' ? 'text/javascript; charset=utf-8' : 'application/wasm';
      const body = await readFile(engineDir + fileName);
      return send(res, 200, contentType, body, {
        'Cache-Control': 'public, max-age=86400'
      });
    }

    if (req.method === 'GET' && u.pathname === '/api/game') {
      const ip = getClientIp(req);
      if (!checkRateLimit(ip)) {
        return send(
          res,
          429,
          'application/json; charset=utf-8',
          JSON.stringify({ error: 'Demasiadas peticiones. Espera un minuto antes de volver a intentarlo.' })
        );
      }
      const game = await loadGameFromUrl(u.searchParams.get('url'));
      return send(res, 200, 'application/json; charset=utf-8', JSON.stringify(game));
    }

    if (req.method === 'POST' && u.pathname === '/api/pgn') {
      const ip = getClientIp(req);
      if (!checkRateLimit(ip)) {
        return send(
          res,
          429,
          'application/json; charset=utf-8',
          JSON.stringify({ error: 'Demasiadas peticiones. Espera un minuto antes de volver a intentarlo.' })
        );
      }
      const body = await readJsonBody(req);
      const game = loadGameFromPgn(body?.pgn);
      return send(res, 200, 'application/json; charset=utf-8', JSON.stringify(game));
    }

    send(res, 404, 'text/plain; charset=utf-8', 'No encontrado');
  } catch (err) {
    send(
      res,
      400,
      'application/json; charset=utf-8',
      JSON.stringify({ error: err.message || 'Error al procesar la solicitud.' })
    );
  }
});

server.listen(PORT, () => {
  console.log(`Servidor listo en http://localhost:${PORT}`);
});
