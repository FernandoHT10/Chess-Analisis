import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  scoreToWhiteWin,
  classifyMove,
  interpolateEloFromAccuracy,
  estimatePlayerRating,
  analyzeGameMoves,
  selectMultiPV2Candidates
} from '../lib/analysis.js';

describe('scoreToWhiteWin', () => {
  it('devuelve 50% para cp = 0', () => {
    assert.equal(Math.round(scoreToWhiteWin({ type: 'cp', value: 0 }, 'w')), 50);
    assert.equal(Math.round(scoreToWhiteWin({ type: 'cp', value: 0 }, 'b')), 50);
  });

  it('invierte la probabilidad cuando juegan las negras', () => {
    const wWin = scoreToWhiteWin({ type: 'cp', value: 200 }, 'w');
    const bTurnWhiteWin = scoreToWhiteWin({ type: 'cp', value: 200 }, 'b');
    assert.ok(wWin > 65);
    assert.ok(Math.abs(wWin + bTurnWhiteWin - 100) < 1e-9);
  });

  it('maneja evaluaciones de mate correctamente', () => {
    assert.equal(scoreToWhiteWin({ type: 'mate', value: 3 }, 'w'), 100);
    assert.equal(scoreToWhiteWin({ type: 'mate', value: 3 }, 'b'), 0);
    assert.equal(scoreToWhiteWin({ type: 'mate', value: -2 }, 'b'), 100);
  });
});

describe('classifyMove', () => {
  it('clasifica Genial (!) cuando es la mejor y la 2.ª pierde al menos 12 puntos', () => {
    const res = classifyMove({
      playedUci: 'e2e4',
      bestUci: 'e2e4',
      winBeforeMover: 65,
      winAfterMover: 65,
      secondBestWinMover: 48,
      hasSecondMove: true,
      prevMoveLoss: 0,
      isObviousRecapture: false
    });
    assert.equal(res.tag, 'Genial');
  });

  it('exige una oportunidad nueva y una diferencia real para premiar un ataque con tiempo', () => {
    const reply = {
      playedUci: 'c1g5', bestUci: 'c1g5', winBeforeMover: 74, winAfterMover: 74,
      comparisonWinMover: 73, secondBestWinMover: 69, hasSecondMove: true,
      prevMoveLoss: 18, quietMove: true, tempo: 'Amenaza la dama.'
    };
    assert.equal(classifyMove(reply).tag, 'Genial');
    for (const change of [
      { tempo: null }, { prevMoveLoss: 3 }, { secondBestWinMover: 72 },
      { isObviousRecapture: true }, { hasSecondMove: false },
      { winBeforeMover: 89, winAfterMover: 89, prevMoveLoss: 4, secondBestWinMover: 45 }
    ]) assert.equal(classifyMove({ ...reply, ...change }).tag, 'Mejor');
    assert.equal(classifyMove({ ...reply, forced: true }).tag, 'Forzada');
  });

  it('excluye Genial en jugadas forzadas, recapturas obvias y posiciones decididas', () => {
    const forced = classifyMove({
      playedUci: 'e2e4',
      bestUci: 'e2e4',
      winBeforeMover: 65,
      winAfterMover: 65,
      secondBestWinMover: null,
      hasSecondMove: false
    });
    assert.equal(forced.tag, 'Mejor');

    const recapture = classifyMove({
      playedUci: 'd4c5',
      bestUci: 'd4c5',
      winBeforeMover: 65,
      winAfterMover: 65,
      secondBestWinMover: 40,
      hasSecondMove: true,
      isObviousRecapture: true
    });
    assert.equal(recapture.tag, 'Mejor');

    const decided = classifyMove({
      playedUci: 'd4c5',
      bestUci: 'd4c5',
      winBeforeMover: 94,
      winAfterMover: 94,
      secondBestWinMover: 70,
      hasSecondMove: true
    });
    assert.equal(decided.tag, 'Mejor');
  });

  it('clasifica Excelente, Bueno, Imprecisión, Error, Omisión y Error grave', () => {
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 59 }).tag,
      'Excelente'
    );
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 56.5 }).tag,
      'Bueno'
    );
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 53 }).tag,
      'Imprecisión'
    );
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 46, prevMoveLoss: 0 }).tag,
      'Error'
    );
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 46, prevMoveLoss: 12 }).tag,
      'Omisión'
    );
    assert.equal(
      classifyMove({ playedUci: 'a', bestUci: 'b', winBeforeMover: 60, winAfterMover: 35, prevMoveLoss: 0 }).tag,
      'Error grave'
    );
  });
});

describe('estimatePlayerRating', () => {
  it('en tablas pondera la precisión y los dos Elo sin bonificación y aplica ajuste asimétrico en victoria/derrota', () => {
    assert.equal(estimatePlayerRating(80, 800, 1250, 0.5), 1300);
    assert.equal(estimatePlayerRating(80, 1250, 800, 0.5), 1300);
    assert.equal(estimatePlayerRating(80, 800, 1250, 1), 1400);
    assert.equal(estimatePlayerRating(80, 800, 1250, 0), 650);
  });

  it('omite estimaciones sin precisión válida y respeta los límites sin resultado', () => {
    for (const invalid of [null, undefined, NaN, Infinity, -1, 101]) {
      assert.equal(estimatePlayerRating(invalid, 800, 1250, 0.5), null);
    }
    assert.equal(estimatePlayerRating(90, 5000), 3200);
    assert.equal(estimatePlayerRating(80, 1200, 1500, 2), estimatePlayerRating(80, 1200));
  });

  it('interpola la tabla inicial y redondea a 50', () => {
    assert.equal(interpolateEloFromAccuracy(50), 400);
    assert.equal(interpolateEloFromAccuracy(80), 1500);
    assert.equal(interpolateEloFromAccuracy(85), 1800);
    assert.equal(estimatePlayerRating(80, null), 1500);
  });

  it('pondera 0.6 * Elo conocido + 0.4 * tabla y redondea a 50', () => {
    // knownElo = 1200, table(80) = 1500 -> 0.6*1200 + 0.4*1500 = 720 + 600 = 1320 -> redondeo a 50 = 1300
    assert.equal(estimatePlayerRating(80, 1200), 1300);
  });
});

describe('analyzeGameMoves', () => {
  it('detecta Omisión tras error previo del rival', () => {
    const moves = [
      {
        san: 'Qh5',
        uci: 'd1h5',
        to: 'h5',
        captured: null,
        before: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1',
        after: 'rnbqkbnr/pppppppp/8/7Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 1'
      },
      {
        san: 'a6',
        uci: 'a7a6',
        to: 'a6',
        captured: null,
        before: 'rnbqkbnr/pppppppp/8/7Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 1',
        after: 'rnbqkbnr/1ppppppp/p7/7Q/4P3/8/PPPP1PPP/RNB1KBNR w KQkq - 0 2'
      }
    ];
    const evals = [
      { win: 65, best: 'g1f3', secondWin: 60, secondBest: 'd2d4' },
      { win: 50, best: 'g8f6', secondWin: 48, secondBest: 'b8c6' },
      { win: 65, best: 'h5e5', secondWin: 60, secondBest: 'd2d4' }
    ];
    const analyzed = analyzeGameMoves(moves, evals);
    assert.equal(analyzed[0].tag, 'Error'); // Blancas pierden 15 puntos (65 -> 50)
    assert.equal(analyzed[1].tag, 'Omisión'); // Negras tenían 50 y bajan a 35 tras error previo de blancas
  });
});

describe('selectMultiPV2Candidates', () => {
  it('selecciona solo mejores jugadas que no sean recapturas obvias ni posiciones decididas', () => {
    const moves = [
      {
        uci: 'e2e4',
        to: 'e4',
        captured: null,
        before: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
      },
      {
        uci: 'd7d5',
        to: 'd5',
        captured: null,
        before: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
      },
      {
        uci: 'e4d5',
        to: 'd5',
        captured: 'p',
        before: 'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2'
      },
      {
        uci: 'd8d5',
        to: 'd5',
        captured: 'p',
        before: 'rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2'
      },
      {
        uci: 'b1c3',
        to: 'c3',
        captured: null,
        before: 'rnb1kbnr/ppp1pppp/8/3q4/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3'
      }
    ];
    const evals = [
      { win: 54, best: 'e2e4' }, // Candidata: mejor jugada, no decidida
      { win: 55, best: 'c7c5' }, // No fue la mejor jugada
      { win: 55, best: 'e4d5' }, // Candidata: mejor jugada, captura no recaptura
      { win: 55, best: 'd8d5' }, // Excluida: recaptura obvia en d5
      { win: 95, best: 'b1c3' }  // Excluida: posición ya decidida (>= 90%)
    ];
    assert.deepEqual(selectMultiPV2Candidates(moves, evals), [0, 2]);
  });
});
