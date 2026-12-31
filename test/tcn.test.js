import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Chess } from 'chess.js';
import { decodeTCN } from '../lib/tcn.js';

describe('decodeTCN', () => {
  it('decodifica jugadas estándar (e2e4, e7e5, Nf3)', () => {
    // e2=12('m'), e4=28('C'), e7=52('0'), e5=36('K'), g1=6('g'), f3=21('v')
    const decoded = decodeTCN('mC0Kgv');
    assert.deepEqual(decoded, [
      { from: 'e2', to: 'e4' },
      { from: 'e7', to: 'e5' },
      { from: 'g1', to: 'f3' }
    ]);

    const chess = new Chess();
    for (const m of decoded) {
      assert.ok(chess.move(m));
    }
    assert.deepEqual(chess.history(), ['e4', 'e5', 'Nf3']);
  });

  it('decodifica coronaciones blancas (recta y captura)', () => {
    // a7=48('W'), a8=56, coronar dama recto: index 65('~')
    // b7=49('X'), a8=56, coronar caballo captura izquierda: index 67('(')
    const decoded = decodeTCN('W~X(');
    assert.deepEqual(decoded, [
      { from: 'a7', to: 'a8', promotion: 'q' },
      { from: 'b7', to: 'a8', promotion: 'n' }
    ]);

    const fen = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1';
    const chess = new Chess(fen);
    const move = chess.move(decoded[0]);
    assert.equal(move.san, 'a8=Q+');
  });

  it('decodifica coronaciones negras en fila 1', () => {
    // h2=15('p'), g1=6, coronar torre captura izquierda: index 70('[')
    // h2=15('p'), h1=7, coronar alfil recto: index 74('#')
    const decoded = decodeTCN('p[p#');
    assert.deepEqual(decoded, [
      { from: 'h2', to: 'g1', promotion: 'r' },
      { from: 'h2', to: 'h1', promotion: 'b' }
    ]);

    const chess = new Chess('4k3/8/8/8/8/8/7p/4K1R1 b - - 0 1');
    const move = chess.move(decoded[0]);
    assert.equal(move.san, 'hxg1=R+');
  });

  it('respeta initialSetup con enroque y captura', () => {
    const setup = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1';
    const chess = new Chess(setup);
    // e1=4('e'), g1=6('g'), e8=60('8'), c8=58('6')
    const decoded = decodeTCN('eg86');
    assert.deepEqual(decoded, [
      { from: 'e1', to: 'g1' },
      { from: 'e8', to: 'c8' }
    ]);
    assert.equal(chess.move(decoded[0]).san, 'O-O');
    assert.equal(chess.move(decoded[1]).san, 'O-O-O');
  });

  it('rechaza cadenas TCN inválidas', () => {
    assert.throws(() => decodeTCN('abc'), /inválida/i);
    assert.throws(() => decodeTCN(null), /inválida/i);
  });
});
