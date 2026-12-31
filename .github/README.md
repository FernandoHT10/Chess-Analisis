# Chess Analisis

Aplicación local en español para revisar partidas terminadas. Acepta PGN y enlaces de Chess.com y Lichess. Stockfish 19 evalúa las posiciones en el navegador. Los modelos incluidos estiman la categoría de cada jugada, la precisión y el rendimiento de ambos jugadores.

## Ejecutar en local

Con Node.js 22 o posterior y npm, abre la carpeta del proyecto y ejecuta

```sh
npm ci
npm test
npm start
```

Abre [localhost:3000](http://localhost:3000), pega una partida, elige el modo de análisis y pulsa **Analizar**. La primera carga de Stockfish puede tardar. Para repetir la evaluación desde cero marca **Recalcular sin caché**.

## Alcance de esta versión

La versión pública incluye la aplicación, las piezas, los modelos entrenados y las pruebas que funcionan sin datos privados. El entrenamiento, las partidas, las auditorías y los informes históricos se mantienen en el entorno local del proyecto. Los comandos de calibración y comparación del entorno de desarrollo requieren esos archivos.

Las cifras son estimaciones. El Elo de rendimiento se refiere a una partida y puede diferir de la puntuación publicada por la plataforma. El análisis multihilo puede variar al repetir una búsqueda.

## Componentes

- [Stockfish](https://github.com/nmrugg/stockfish.js) y [chess.js](https://github.com/jhlywa/chess.js) se instalan con npm.
- Las piezas incluyen su [licencia](../assets/pieces/COPYING.txt).
- El repertorio compilado utiliza [chess-openings](https://github.com/lichess-org/chess-openings) y estadísticas de apertura.
