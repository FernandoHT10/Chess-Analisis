const TCN_CHARS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?{~}(^)[_]@#$,./&-*++=';

/**
 * Decodifica una cadena TCN (Two-Character Notation) de chess.com a jugadas { from, to, promotion }.
 * @param {string} encoded
 * @returns {Array<{from: string, to: string, promotion?: string}>}
 */
export function decodeTCN(encoded) {
  if (typeof encoded !== 'string' || encoded.length % 2 !== 0) {
    throw new Error('La lista de jugadas TCN es inválida.');
  }
  const sq = (n) => 'abcdefgh'[n % 8] + (Math.floor(n / 8) + 1);
  const moves = [];
  for (let i = 0; i < encoded.length; i += 2) {
    const from = TCN_CHARS.indexOf(encoded[i]);
    let to = TCN_CHARS.indexOf(encoded[i + 1]);
    if (from < 0 || from > 63 || to < 0) {
      throw new Error(`Carácter TCN inválido en la posición ${i}.`);
    }
    let promotion;
    if (to > 63) {
      promotion = 'qnrbkp'[Math.floor((to - 64) / 3)];
      if (!promotion) {
        throw new Error(`Coronación TCN inválida en la posición ${i}.`);
      }
      to = from + (from < 16 ? -8 : 8) + ((to - 1) % 3) - 1;
    }
    if (to < 0 || to > 63) {
      throw new Error(`Casilla destino TCN inválida en la posición ${i}.`);
    }
    moves.push(promotion ? { from: sq(from), to: sq(to), promotion } : { from: sq(from), to: sq(to) });
  }
  return moves;
}
