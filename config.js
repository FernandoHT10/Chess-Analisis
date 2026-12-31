// Archivo único de configuración para análisis, clasificación y estimación de Elo.

export const ANALYSIS_CONFIG = {
  engine: {
    defaultMode: 'fast',
    modes: {
      fast: {
        label: 'Rápido · 1 M nodos',
        flavor: 'stockfish-19-lite-single',
        nodes: 1000000,
        hashMB: 32,
        maxWorkers: 8
      },
      precise: {
        label: 'Preciso · 1,5 M nodos',
        flavor: 'stockfish-19',
        nodes: 1500000,
        hashMB: 256
      }
    },
    defaultDepth: 18,
    hashMB: 256,
    multiPV: 2
  },

  // Fórmula de probabilidad de ganar de Lichess: 100 / (1 + exp(-k * cp))
  winProbability: {
    cpScale: 0.00368208,
    // Para precisión se suavizan las evaluaciones extremas antes de restar.
    accuracyScale: 0.7,
    accuracyDecay: 0.105,
    meanPower: 1 / 3.5
  },

  // Calibrado con las revisiones detalladas en vivo, por jugador.
  liveAccuracy: {
    accuracyScale: 0.8, accuracyDecay: 0.055, accuracyMargin: 1,
    smallLossWeight: 0.15, lossPower: 1.6, meanPower: 0.5
  },

  // Calibración de la ronda 10 para partidas en vivo (activación suave tipo CAPS2).
  liveAccuracy10: {
    accuracyScale: 0.8, accuracyDecay: 0.048, accuracyMargin: 0.9,
    smallLossWeight: 0.15, lossPower: 1.65, meanPower: 0.5
  },

  botAccuracy: {
    accuracyScale: 0.85,
    accuracyMargin: 0.8,
    smallLossWeight: 0.15,
    lossPower: 1.65,
    accuracyDecay: 0.042,
    meanPower: 0.5
  },

  // Calibración de la ronda 12 para precisión contra bots (reduce sesgo positivo global
  // y mejora MAE en reservas, entrenadores y conjunto completo sin alterar rondas 7–11).
  botAccuracy12: {
    accuracyScale: 0.89,
    accuracyMargin: 0.8,
    smallLossWeight: 0.15,
    lossPower: 1.65,
    accuracyDecay: 0.042,
    meanPower: 0.5
  },

  // Calibración de la ronda 13 para precisión contra bots (junto con penalización física
  // por retraso/acortamiento de mate forzado en jugadas no óptimas).
  botAccuracy13: {
    accuracyScale: 0.92,
    accuracyMargin: 0.8,
    smallLossWeight: 0.15,
    lossPower: 1.65,
    accuracyDecay: 0.040,
    meanPower: 0.5
  },

  special: {
    bookMaxLoss: 5.5,
    bookMasterMaxLoss: 10.5,
    bookEarlyNonMasterMaxLoss: 3.5,
    brilliantMaxLoss: 3,
    compensatedMaxLoss: 4,
    brilliantMinWin: 45,
    materialWin: 80,
    trickyMinWin: 38,
    trickyMaxWin: 72,
    alreadyWinning: 95
  },

  // Umbrales de pérdida de probabilidad de ganar (en puntos porcentuales, 0-100)
  classification: {
    categories: [
      'Brillante',
      'Genial',
      'Astuta',
      'Libro',
      'Mejor',
      'Excelente',
      'Bueno',
      'Imprecisión',
      'Error',
      'Omisión',
      'Error grave',
      'Forzada'
    ],
    // Curva calibrada para estimar la gravedad a partir de las evaluaciones.
    severityScale: 1.2,
    excelenteMaxLoss: 2,
    buenoMaxLoss: 6,
    imprecisionMaxLoss: 11,
    errorMaxLoss: 28,
    // Ajustes de clasificación para el archivo de bots. No afectan al Elo.
    bots: {
      losing: 15,
      losingErrorLoss: 2.5,
      equalGoodLoss: 4,
      equalExcellentLoss: 1,
      clearAdvantage: 80,
      clearExcellentLoss: 5,
      equivalentLoss: 0.5,
      clearDisadvantage: 20,
      retainedAdvantage: 70,
      balancedErrorLoss: 9.5,
      defendingErrorLoss: 6,
      imprecisionMaxLoss: 10.5,
      omissionMinLoss: 7,
      volatileLoss: 12,
      majorSwing: 45,
      omissionMaxAfter: 70,
      omissionMaxRatio: 1.75
    },
    // Genial (!): mejor jugada y la 2.ª opción pierde al menos estos puntos
    genialMinGap: 12,
    // Respuestas que aprovechan una oportunidad recién creada por el rival.
    genialOpponentLoss: 10,
    genialMinAdvantage: 60,
    genialPriorLimit: 65,
    genialQuietGap: 7,
    genialTempoGap: 2,
    genialPriorWinning: 80,
    // Excluir "Genial" si la posición ya estaba decidida antes de jugar
    genialAlreadyDecidedHigh: 90,
    genialAlreadyDecidedLow: 10,
    // Omisión: el rival perdió >= opponentMinLoss en la jugada anterior y no se aprovechó
    omissionOpponentMinLoss: 7,
    omissionMaxRatio: 1.6,
    omissionMinBefore: 40,
    omissionMaxAfter: 75
  },

  // Evaluación por fases de la partida
  phases: {
    openingMaxPlies: 20, // Primeras 10 jugadas completas (20 medias jugadas)
    endgameMaxNonPawnMaterial: 26, // Suma de material sin peones (Q=9, R=5, B=3, N=3)
    tacticalMinGap: 8 // Diferencia mínima para considerar momento táctico
  },

  // Tabla inicial de precisión (%) -> Elo estimado (interpolación lineal por tramos)
  eloEstimation: {
    table: [
      [50, 400],
      [60, 700],
      [70, 1100],
      [80, 1500],
      [90, 2100],
      [95, 2500],
      [99, 2900]
    ],
    knownEloWeight: 0.6,
    tableEloWeight: 0.4,
    roundStep: 50,
    minElo: 100,
    maxElo: 3200,
    // Rendimiento orientativo de esta partida, independiente del Elo del perfil.
    showInUi: true,
    // Perfil complementario para partidas de bots con datos de ambos bandos.
    bots: {
      winStart: 80, winKnee: 85, winSlope: 45, highSlope: 10,
      lossAt80: 990, lossSlope: 30, accuracyGap: 13,
      ownWeight: 0.2, rivalWeight: 0.65
    },
    // Fórmula calibrada con precisión, resultado (asimétrico) y Elo de ambos jugadores
    experimental: {
      enabled: true,
      tableWeight: 0.55,
      opponentEloWeight: 0.25,
      knownEloWeight: 0.2,
      winBonus: 100,
      drawBonus: 0,
      lossPenalty: -650
    }
  }
};
