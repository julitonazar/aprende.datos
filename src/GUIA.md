# Guía para escribir cursos de aprende.datos

Sitio en español (Chile) de ciencia de datos, "una universidad gratis", al nivel de un magíster de la Universidad de Chile.
Todo lo que lee una persona va en **español**, tuteo neutro, oraciones completas, sin emojis en el texto (salvo los íconos ya usados).

## Vara de calidad (lo pidió el dueño del sitio)
- Cursos **completos y profundos**, no rápidos: que quien termine sepa mucho del tema. Referencia: su ramo de Aprendizaje de Máquinas
  (IA7104: 23 clases: regresión lineal, EMV, inferencia bayesiana, regresión no lineal, optimización, clasificación, selección de
  modelos y validación cruzada, teoría de la información y criterios, SVM, kernels, reducción de dimensionalidad, clustering,
  árboles y ensambles, redes neuronales, transformers), con apunte que deriva todo paso a paso, ejercicios propuestos por clase,
  auxiliares con pauta y controles.
- Cada lección nueva trae: `ideas(...)` clave; teoría con fórmulas (`formula`, `F`, `f`) y **derivaciones completas** (`deriv`)
  cuando corresponda; cuadros `ojo(...)` con errores típicos; `receta(...)` si hay un procedimiento; un `demo(...)` ejecutable;
  **2 a 4 ejercicios autocorregidos** (`Ej`); `propuestos([...])` (3 problemas de lápiz y papel con pauta completa) y `check([...])`.
- Cada curso termina con una lección `Problemas tipo control` (3 `control(...)` con pauta completa) y un **laboratorio guiado**
  propio del área (`Lec(..., lab=True, fin='conclusión')` con `intro_lab(...)` + `pasos_lab(...)`, 5 a 7 pasos, datos del sitio,
  y si hay modelos: separación entrenamiento/validación/prueba, la prueba se usa una sola vez al final).
- Orden de aprendizaje: básico → intermedio → avanzado (`nivel='Básico'|'Intermedio'|'Avanzado'`). Sin repetir lo que ya está
  en otro curso del sitio (enlaza a él en texto si hace falta: `<a href="../ml/#separar">…</a>`).
- Contenido y ejercicios **propios**. Nunca copies textos, diapositivas ni ejercicios de profesores o libros.
- Afirmaciones verificables y correctas. Si mencionas un autor o resultado clásico, que sea real (p. ej. Eckart–Young, Breiman 2001).

## Cómo se arma un curso (API en src/sitio.py)
```python
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)
S = legado('deep')                 # curso existente (sus lecciones antiguas quedan tal cual)
nueva = Lec('id-unico', 'Título', 'Resumen corto para el menú', 'Intermedio', [ ...partes HTML y Ej... ])
S.lecciones += [nueva, ...]
S.subtitulo = '...'                # puedes actualizar el subtítulo del menú (NO cambies emoji ni menu_titulo)
SECCION = S.ordenar()
```
- `Ej(enunciado_html, codigo_inicial, solucion, pista, tipo='py'|'sql', var='resultado', orden=False, rt=0.001, pkgs='scikit-learn')`.
  El corrector ejecuta la solución y el código de la persona y compara la variable `resultado`.
  `orden=True` si importa el orden; `rt` tolerancia relativa (negativa = absoluta).
  - `resultado` debe ser un número, texto, lista **plana** de números/textos, array, Series o DataFrame. **Nunca** una lista que
    mezcle arrays de distintos tamaños (usa `np.concatenate`).
  - El código inicial debe correr o fallar rápido, **nunca colgarse** (nada de `while ...: ...`), y **no** debe pasar el corrector.
  - Usa `...` donde la persona completa. Datos aleatorios siempre con `np.random.default_rng(semilla)` y explicando el orden de sorteo.
  - `pkgs`: paquetes de Pyodide a cargar ('scikit-learn', 'scipy', 'statsmodels', 'networkx', 'matplotlib'), separados por coma.
    pandas y numpy (`pd`, `np`) ya están. No hay torch ni internet.
  - Cada ejercicio debe correr en menos de ~3 s en tu máquina (el navegador es 3–5 veces más lento).
- Fórmulas en LaTeX con `f(r'...')` (en línea) y `F(r'...')` (aparte). Usa cadenas `r'...'`. **No uses `\'`** (prima) dentro de
  `r'...'`: usa `r"..."` o `\prime`. Acentos dentro de fórmulas solo en `\text{...}`.
- Los ids de lección deben ser únicos en la página (no repitas los del legado; míralos en src/legado/<carpeta>.json).
- Datos disponibles (carpeta datos/, se leen con `pd.read_csv('archivo.csv')`): estudiantes.csv (3.000 estudiantes tipo PAES),
  clientes/productos/pedidos/detalle/empleados (tienda; en SQL vía tienda.sql), ab_boton.csv (A/B), tutorias.csv, programa_comunas.csv,
  beca_corte.csv, distancia_u.csv (causal), resenas.csv (texto), tripletas.csv y catalogo.json (grafos/web), digitos.csv (8×8).
  También puedes generar datos sintéticos dentro del ejercicio. No agregues archivos nuevos a datos/ sin decirlo en tu reporte.

## Cómo se revisa (obligatorio antes de terminar)
```bash
cd /home/claude/aprende.datos
SOLO_PAGINA=1 python3 src/construir.py <carpeta>          # NO toques index.html (la portada la genera otra persona)
python3 -W ignore src/verificar.py <carpeta>                # debe decir "Todo bien."
NODE_PATH=/home/claude/tools/node_modules node src/revisar_formulas.js <carpeta>   # 0 con error
```
Además imprime los `resultado` de las soluciones y revisa que lo que dice el texto calce con los números.
No hagas commit ni push, no edites src/sitio.py, assets/, index.html ni módulos de otros cursos.

## Fichas de lección (desde dic 30)

Cada lección tiene una ficha en `src/fichas/<carpeta>.json` (una entrada por id de lección, con la llave = id sin el curso). El generador la muestra arriba de cada lección. `python3 src/revisar_fichas.py <carpeta>` la valida; debe terminar con 0 errores.

```json
"ridge-lasso": {"capa": "a fondo", "nivel": 4, "pre": ["ml/mco", "ml/emv", "previos/convexidad-descenso"],
                "comp": ["MOD-LIN", "MAT-DEM"], "min": 90, "par": "ml/sesgovarianza", "rel": ["estadistica/bayes"]}
```

- `capa`: `panorama` (idea, uso y código, sin derivación completa), `a fondo` (derivación y problemas de lápiz y papel), `control`, `laboratorio` o `simulacro`.
- `nivel` (escala común a todo el sitio): 1 introductorio, sin requisitos · 2 básico universitario (primer año) · 3 intermedio (pregrado avanzado) · 4 avanzado (magíster) · 5 especialización o investigación.
- `pre`: prerrequisitos DIRECTOS (no transitivos), de 0 a 4, como `curso/id`; pueden ser de otros cursos. Un prerrequisito del mismo curso debe aparecer antes en la página (si no, reordena el curso). Nada de ciclos.
- `comp`: 1 a 3 códigos de `src/competencias.json` (no inventes códigos).
- `min`: minutos estimados para leer y hacer los ejercicios (entero).
- `par`: solo entre una lección `panorama` y su versión `a fondo` del mismo tema; recíproco (las dos se apuntan).
- `duena`: si el tema está tratado a fondo en otra lección (normalmente de otro curso), su id. La ficha muestra "Lección principal de este tema".
- `rel`: otras lecciones relacionadas, de 0 a 4.
- No cambies ids de lecciones ni las borres: el avance de los estudiantes está guardado por id. Para reordenar un curso se cambia el orden de `S.lecciones` o el `nivel` (Básico/Intermedio/Avanzado) de una lección en su módulo; para una lección legada, después de `S = legado('x')` puedes hacer `l.nivel = 'Intermedio'`.
- La lista de todas las lecciones está en `src/fichas/LECCIONES.txt`.
