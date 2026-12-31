import { TREES } from './residual.js';
import { ANALYSIS_CONFIG } from '../config.js';

// El modelo de la ronda 6 es una base fija. Ajustamos sus probabilidades en
// escala logarítmica para conservar la normalización y el orden de las clases.
function correctScores(pred, forest) {
  const scores = pred.probs.map(p => Math.log(Math.max(1e-6, p)));
  for (let tree of forest) {
    while (tree.length === 4) tree = tree[pred.tree[tree[0]] <= tree[1] ? 2 : 3];
    for (let i = 0; i < scores.length; i++) scores[i] += tree[i];
  }
  return scores.map(Math.exp);
}

export function checkGreat(result, pred, tactics = {}) {
  const { isBest, hasSec, wb, wa, mat, matLead, inCheck, isKing, isCap, capVal,
    givesCheck, prevLoss, isRecap, playedSeeNet, isPromo } = pred.meta;
  const gap = pred.gapCC38;
  if (result.tag === 'Genial') {
    const routine = !givesCheck && (
      tactics.tradingAhead ||
      (tactics.gainsPiece && tactics.takesLast && wb < 80 && prevLoss >= 30) ||
      (isKing && inCheck && mat >= 20 && wb < 60 && prevLoss < 5) ||
      (mat >= 55 && prevLoss < 3 && isCap && capVal === 1 && !tactics.takesLast && matLead === 0) ||
      (tactics.safeEscape && mat === 62 && wb >= 50 && wb < 60 && prevLoss < 5)
    );
    if (routine || (wb < 30 && wa < 30)) return { tag: 'Mejor' };
    return result;
  }
  if (!isBest || !hasSec || isRecap || isPromo || wb < 40 || wb >= 85 || wa < 38) return result;
  let reason;
  if (tactics.underAttack && tactics.attacksQueen && matLead >= 0 && !inCheck && gap >= 20 && prevLoss >= 8 &&
      playedSeeNet <= 1 && !tactics.takesLast) {
    reason = 'El ataque a la dama aprovecha la oportunidad y supera claramente las alternativas.';
  } else if (capVal === 9 && givesCheck && playedSeeNet === 0 && gap >= 6 &&
             wb >= 55 && wb < 70 && !tactics.takesLast) {
    reason = 'El cambio de damas con jaque conserva una ventaja que otras líneas dejan escapar.';
  } else if (isCap && playedSeeNet === 0 && matLead < 0 && wb < 50 && prevLoss >= 10 && gap >= 6) {
    reason = 'Con material de menos, este intercambio recupera opciones de defender la posición.';
  } else if (tactics.outpost && !isCap && !inCheck && matLead >= 0 && wb >= 60 &&
             wb < 80 && gap >= 7 && ((prevLoss >= 5 && !tactics.underAttack) || (mat < 60 && !tactics.safeEscape))) {
    reason = 'La maniobra ocupa una casilla fuerte y conserva la iniciativa.';
  } else if (tactics.doubleAttack && tactics.attacksQueen && isCap && playedSeeNet === 1 &&
             gap >= 9 && matLead >= 0) {
    reason = 'Captura con doble ataque sobre la dama y otro objetivo.';
  }
  return reason ? { tag: 'Genial', reason } : result;
}

// Correcciones limitadas a fronteras vecinas. En finales, la preferencia
// del motor por una línea ganadora concreta es especialmente inestable.
export function refineStandard(tag, pred, tags, weights, forest = TREES) {
  const { mat, wb, replyQuiet, isCap, isBest } = pred.meta;
  const d = pred.dCC38;
  const rawLoss = pred.tree[5];
  const endgame = mat <= ANALYSIS_CONFIG.phases.endgameMaxNonPawnMaterial;
  const base = pred.probs.map((p, i) => p * weights[i]);
  const logMargin = (i,j) => Math.log(base[i] / base[j]);
  if (base.indexOf(Math.max(...base)) !== tags.indexOf(tag)) return tag;
  if (tag === 'Bueno' && logMargin(2,3) < 0.42 && wb >= 35 && wb <= 65 &&
      mat >= 55 && d >= 3 && d < 4) return 'Imprecisión';
  if (tag === 'Imprecisión' && logMargin(3,2) < 0.42 && rawLoss >= 6 && d >= 5 &&
      d < 10 && replyQuiet && !isBest) return 'Bueno';
  if (tag === 'Excelente' && isCap && d >= 2 && wb > 20 && logMargin(1,2) < 0.4) return 'Bueno';
  if (tag === 'Bueno' && endgame && logMargin(2,1) < 0.6 && d < 4) {
    const v = correctScores(pred, forest);
    if (v[1] > v[2] * weights[2] * 1.3) return 'Excelente';
  }
  if (!endgame && (tag === 'Mejor' || tag === 'Excelente') && Math.abs(logMargin(0,1)) < 0.6) {
    const v = correctScores(pred, forest);
    return v[0] >= v[1] ? 'Mejor' : 'Excelente';
  }
  return tag;
}
