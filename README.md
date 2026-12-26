# Aprende datos con Julito

Sitio de estudio de ciencia de datos en español, hecho para estudiar y como portafolio: SQL, Python con pandas, estadística para modelos, análisis de datos e inferencia causal, machine learning y más, con laboratorios guiados y simulacros de entrevista técnica.

- Lecciones cortas con explicaciones y ejemplos propios.
- Ejercicios que se corrigen solos en el navegador: SQL con [sql.js](https://github.com/sql-js/sql.js) (SQLite en WebAssembly) y Python con [Pyodide](https://pyodide.org) (pandas, NumPy, SciPy y scikit-learn).
- Todo es estático: no hay servidor y no se envía nada.

## Datos

Todos los datos son **sintéticos**: los genera `src/datos.py` con semilla fija, con forma de datos chilenos (una tienda en línea, estudiantes tipo PAES y casos de inferencia causal con efectos verdaderos conocidos). No describen a personas ni lugares reales. Están en `datos/` y se pueden usar libremente.

## Cómo se construye

El sitio publicado es la carpeta raíz de este repositorio (GitHub Pages desde la rama `main`).

- `src/secciones/*.py`: el contenido de las secciones nuevas (laboratorios, LLM, etc.). `python src/construir.py` las genera y actualiza la portada.
- `src/verificar.py`: corre **todos** los ejercicios del sitio con el mismo corrector del navegador. Revisa que cada solución pase y que el código inicial no pase. Se corre antes de cada subida.

Hecho por Julio con ayuda de Claude.
