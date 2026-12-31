const DB_NAME = 'chess-eval-cache';
const STORE_NAME = 'evals';
const DB_VERSION = 1;

export const EVAL_CACHE_VERSION = 3;

let dbPromise = null;

function openDb() {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'key' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

export function normalizeEvalCacheMeta(engineName, nodes, multiPV, meta = {}) {
  const engine = String(meta.engine ?? engineName ?? '');
  const network = String(meta.network ?? (engine.includes('lite') ? 'lite' : 'full'));
  const threadsPerWorker = Math.max(1, Number(meta.threadsPerWorker) || 1);
  const hashMB = Math.max(1, Number(meta.hashMB) || (network === 'lite' ? 32 : 256));
  const engineVersion = String(meta.engineVersion ?? 'stockfish-19');
  return {
    cacheVersion: EVAL_CACHE_VERSION,
    engineVersion,
    engine,
    network,
    threadsPerWorker,
    hashMB,
    nodes: Number(nodes),
    multiPV: Number(multiPV)
  };
}

/**
 * Clave de caché versionada (v3): incluye posición UCI, motor efectivo, red,
 * hilos reales de búsqueda por motor (distintos del número de workers), hash,
 * nodos y MultiPV, impidiendo reutilizar búsquedas de otra configuración.
 */
export function makeEvalCacheKey(position, engineName, nodes, multiPV, meta = {}) {
  const m = normalizeEvalCacheMeta(engineName, nodes, multiPV, meta);
  return `v${m.cacheVersion}|${position}|${m.engine}|ev=${m.engineVersion}|net=${m.network}|t=${m.threadsPerWorker}|h=${m.hashMB}|nodes=${m.nodes}|mpv=${m.multiPV}`;
}

export function isCacheRecordCompatible(record, expectedMeta) {
  if (!record || record.value == null) return false;
  if (!expectedMeta) return true;
  const m = record.meta;
  if (!m) return false;
  return (
    m.cacheVersion === EVAL_CACHE_VERSION &&
    m.engineVersion === expectedMeta.engineVersion &&
    m.engine === expectedMeta.engine &&
    m.network === expectedMeta.network &&
    m.threadsPerWorker === expectedMeta.threadsPerWorker &&
    m.hashMB === expectedMeta.hashMB &&
    m.nodes === expectedMeta.nodes &&
    m.multiPV === expectedMeta.multiPV
  );
}

export async function getCachedEval(key, expectedMeta = null) {
  const db = await openDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        const rec = req.result;
        resolve(isCacheRecordCompatible(rec, expectedMeta) ? rec.value : null);
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function putCachedEval(key, value, meta = null) {
  const db = await openDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put({ key, value, meta: meta || null, ts: Date.now() });
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}
