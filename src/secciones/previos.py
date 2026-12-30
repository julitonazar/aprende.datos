"""Conocimientos previos: álgebra lineal, cálculo, probabilidad, optimización, información y Python científico."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('previos')
for _l in S.lecciones:              # las dos lecciones panorama de optimización e información son de nivel intermedio
    if _l.id in ('optimizacion', 'informacion'):
        _l.nivel = 'Intermedio'

EST = "df = pd.read_csv('estudiantes.csv')\n"
DIGX = "dig = pd.read_csv('digitos.csv')\nX = dig.drop(columns='digito').to_numpy(float); y = dig['digito'].to_numpy()\n"

# ============================================================ NumPy
l_np = Lec('numpy', 'NumPy a fondo: vectorización, ejes y broadcasting',
           'Por qué un ciclo en Python es lento, cómo pensar en ejes y las reglas exactas del broadcasting', 'Básico', [
    ideas('Un arreglo de NumPy guarda números de un mismo tipo en un bloque de memoria contiguo. Las operaciones sobre arreglos completos corren en código compilado: suelen ser 10 a 100 veces más rápidas que un ciclo de Python.',
          'El argumento ' + c('axis') + ' dice qué dimensión se "aplasta": ' + c('X.mean(axis=0)') + ' promedia las filas y deja un valor por columna.',
          '<b>Broadcasting</b>: dos formas se alinean por la derecha y cada par de dimensiones debe ser igual o 1; la dimensión 1 se estira sin copiar datos.'),
    '<h3>Forma, tipo y ejes</h3><p>Todo arreglo tiene una forma (' + c('X.shape') + ', por ejemplo ' + c('(3000, 4)') + ') y un tipo (' + c('X.dtype') + ', por ejemplo ' + c('float64') + '). '
    'Una matriz de datos tiene filas = observaciones (eje 0) y columnas = variables (eje 1). Reducir sobre el eje 0 da un resultado por columna:</p>'
    + pre("X.mean(axis=0)          # promedio de cada columna, forma (4,)\nX.sum(axis=1)           # suma de cada fila, forma (3000,)\nX.mean(axis=0, keepdims=True)   # forma (1, 4): lista para restar a X")
    + '<h3>Las reglas del broadcasting</h3><p>Para operar ' + c('A') + ' (forma ' + c('(3000, 4)') + ') con ' + c('b') + ' (forma ' + c('(4,)') + '), NumPy alinea las formas por la derecha y rellena con 1 a la izquierda: '
      + c('(3000, 4)') + ' con ' + c('(1, 4)') + '. En cada dimensión los tamaños deben ser iguales, o uno de ellos 1, que se repite. Así ' + c('A - b') + ' resta ' + c('b') + ' a cada fila.</p>'
    + tabla(['forma A', 'forma B', 'resultado'], [
        [c('(3000, 4)'), c('(4,)'), c('(3000, 4)')], [c('(3000, 4)'), c('(3000,)'), 'error: 4 y 3000 no calzan'],
        [c('(3000, 4)'), c('(3000, 1)'), c('(3000, 4)') + ': resta un valor por fila'], [c('(5, 1)'), c('(1, 7)'), c('(5, 7)') + ': todas las combinaciones']])
    + '<p>La última fila es la clave de muchos cálculos "de todos contra todos": ' + c('x[:, None] - y[None, :]') + ' da la matriz de diferencias ' + f('x_i - y_j') + ' sin un solo ciclo.</p>'
    + deriv('Distancias entre todos los pares sin un arreglo de tres dimensiones', '<p>Con ' + f(r'X\in\mathbb R^{n\times d}') + ' y ' + f(r'Y\in\mathbb R^{m\times d}') + ', la versión directa ' + c('((X[:, None, :] - Y[None, :, :])**2).sum(-1)') + ' crea un arreglo de ' + f(r'n\times m\times d') + '. Expandiendo el cuadrado:</p>'
        + F(r'\lVert x_i-y_j\rVert^2 = \lVert x_i\rVert^2 + \lVert y_j\rVert^2 - 2\,x_i^\top y_j \quad\Longrightarrow\quad D = \mathbf a\mathbf 1^\top + \mathbf 1\mathbf b^\top - 2XY^\top,')
        + '<p>con ' + f(r'a_i=\lVert x_i\rVert^2') + ' y ' + f(r'b_j=\lVert y_j\rVert^2') + '. Solo hace falta un producto de matrices (' + f(r'n\times m') + ' en memoria), que además usa rutinas de álgebra lineal muy optimizadas. '
          'Por errores de redondeo pueden salir valores levemente negativos: se recortan en 0 antes de sacar la raíz.</p>')
    + ojo('Una rebanada ' + c('X[:10]') + ' es una <b>vista</b>: modificarla modifica ' + c('X') + '. Una selección con máscara o con lista de índices (' + c('X[X[:, 0] > 0]') + ') es una <b>copia</b>. '
          'Y cuidado con las formas ' + c('(n,)') + ' y ' + c('(n, 1)') + ': ' + c('a - b') + ' con formas ' + c('(n,)') + ' y ' + c('(n, 1)') + ' da una matriz de ' + f(r'n\times n') + ' en silencio.'),
    demo("""import time
x = np.random.default_rng(0).normal(size=300_000)
t0 = time.perf_counter(); s = 0.0
for v in x:
    s += v * v
t1 = time.perf_counter(); s2 = np.dot(x, x); t2 = time.perf_counter()
print(f'ciclo: {t1 - t0:.3f} s   vectorizado: {t2 - t1:.5f} s   mismo resultado: {np.isclose(s, s2)}')""", 'Suma de cuadrados de 300.000 números, con un ciclo y vectorizada.'),
    Ej('<p>Estandariza las columnas ' + c('nem') + ', ' + c('paes_lec') + ' y ' + c('asistencia') + ' (resta la media y divide por la desviación estándar de cada columna, con ' + c('ddof=0') + ') usando broadcasting, sin ciclos. Guarda las primeras 3 filas de la matriz estandarizada.</p>',
       EST + "X = df[['nem', 'paes_lec', 'asistencia']].to_numpy(float)\nZ = ...\nresultado = Z[:3]",
       EST + "X = df[['nem', 'paes_lec', 'asistencia']].to_numpy(float)\nZ = (X - X.mean(axis=0)) / X.std(axis=0)\nresultado = Z[:3]",
       'X.mean(axis=0) y X.std(axis=0) tienen forma (3,) y se estiran sobre las filas.', orden=True),
    Ej('<p>Implementa la matriz de distancias euclidianas con la identidad ' + f(r'\lVert x\rVert^2+\lVert y\rVert^2-2x^\top y') + ' y compárala con la versión de tres dimensiones. '
       'Guarda ' + c('[diferencia máxima entre ambas, D[0, 0], D[2, 3]]') + '.</p>',
       """rng = np.random.default_rng(0)
X, Y = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
directa = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=-1))
a = (X ** 2).sum(axis=1)
b = (Y ** 2).sum(axis=1)
D2 = ...                                   # usa a[:, None], b[None, :] y X @ Y.T
D = np.sqrt(np.maximum(D2, 0))
resultado = [np.abs(D - directa).max(), D[0, 0], D[2, 3]]""",
       """rng = np.random.default_rng(0)
X, Y = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
directa = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=-1))
a = (X ** 2).sum(axis=1)
b = (Y ** 2).sum(axis=1)
D2 = a[:, None] + b[None, :] - 2 * X @ Y.T  # usa a[:, None], b[None, :] y X @ Y.T
D = np.sqrt(np.maximum(D2, 0))
resultado = [np.abs(D - directa).max(), D[0, 0], D[2, 3]]""",
       'D2 = a[:, None] + b[None, :] - 2 * X @ Y.T', orden=True, rt=-1e-9),
    Ej('<p>Clasificador del vecino más cercano en los dígitos de 8×8, sin ciclos: entrena con las primeras 1.500 imágenes y predice las 297 restantes con la etiqueta de la imagen de entrenamiento más cercana. Guarda la exactitud.</p>',
       DIGX + """tr, te = X[:1500], X[1500:]
D2 = (te ** 2).sum(1)[:, None] + (tr ** 2).sum(1)[None, :] - 2 * te @ tr.T
cercano = ...                              # índice del vecino más cercano de cada imagen de prueba
pred = y[:1500][cercano]
resultado = (pred == y[1500:]).mean()""",
       DIGX + """tr, te = X[:1500], X[1500:]
D2 = (te ** 2).sum(1)[:, None] + (tr ** 2).sum(1)[None, :] - 2 * te @ tr.T
cercano = D2.argmin(axis=1)                # índice del vecino más cercano de cada imagen de prueba
pred = y[:1500][cercano]
resultado = (pred == y[1500:]).mean()""",
       'D2.argmin(axis=1): el mínimo de cada fila (no hace falta la raíz para encontrar el más cercano).'),
    propuestos([
        ('Indica la forma resultante o si hay error: (a) ' + c('(8, 1, 6) + (7, 1)') + '; (b) ' + c('(5, 4) * (5,)') + '; (c) ' + c('(2, 3, 4).sum(axis=(0, 2))') + '.',
         '(a) Se alinean ' + c('(8,1,6)') + ' y ' + c('(1,7,1)') + ': ' + c('(8, 7, 6)') + '. (b) ' + c('(5,4)') + ' con ' + c('(1,5)') + ': 4 y 5 no calzan, error. (c) Se reducen los ejes 0 y 2: ' + c('(3,)') + '.'),
        ('¿Cuánta memoria necesita la versión de tres dimensiones de las distancias para ' + f('n=m=10^4') + ' y ' + f('d=100') + ' en float64? ¿Y la versión con la identidad?',
         f(r'10^4\cdot10^4\cdot100\cdot8') + ' bytes = 80 GB. Con la identidad, la matriz ' + f(r'10^4\times10^4') + ' ocupa 800 MB: cien veces menos.'),
        ('Explica por qué ' + c('X - X.mean(axis=1)') + ' falla (o hace algo raro) si ' + c('X') + ' tiene forma ' + c('(3000, 4)') + ', y cómo se corrige si querías restar la media de cada fila.',
         c('X.mean(axis=1)') + ' tiene forma ' + c('(3000,)') + ', que se alinea con el eje de tamaño 4: error. Para restar por fila: ' + c('X - X.mean(axis=1, keepdims=True)') + ' (forma ' + c('(3000, 1)') + ').'),
    ]),
    check([
        ('¿Qué hace axis=0 en una reducción?', 'Recorre las filas y entrega un valor por columna.'),
        ('¿Cuándo dos dimensiones son compatibles en broadcasting?', 'Cuando son iguales o una de ellas es 1, después de alinear las formas por la derecha.'),
        ('¿Por qué la versión vectorizada es más rápida?', 'Porque el ciclo corre en código compilado sobre memoria contigua, sin el costo del intérprete por elemento.'),
    ]),
])

# ============================================================ espacios, rango y proyecciones
l_esp = Lec('espacios', 'Espacios, rango y proyecciones',
            'Independencia lineal, espacio columna y núcleo, el teorema del rango, proyecciones ortogonales y la factorización QR', 'Intermedio', [
    ideas('Las columnas de ' + f('X') + ' generan un <b>subespacio</b>, el espacio columna; su dimensión es el <b>rango</b>. Si el rango es menor que el número de columnas, alguna columna es combinación de las otras.',
          'El <b>teorema del rango</b>: ' + f(r'\operatorname{rango}(X)+\dim\ker(X)=p') + '. Cada dirección del núcleo es una forma distinta de obtener las mismas predicciones.',
          'Proyectar ' + f('y') + ' sobre el espacio columna es encontrar su punto más cercano ahí: el residuo queda <b>perpendicular</b> a todas las columnas. QR hace esa cuenta de forma estable.'),
    '<h3>Combinaciones, independencia y base</h3><p>Un <b>subespacio</b> es un conjunto de vectores cerrado bajo sumas y múltiplos (por ejemplo, un plano que pasa por el origen). '
    'El conjunto de todas las combinaciones ' + f(r'X\beta=\beta_1x_1+\dots+\beta_px_p') + ' de las columnas de ' + f('X') + ' es el <b>espacio columna</b> ' + f(r'\mathcal C(X)') + '. '
    'Las columnas son <b>linealmente independientes</b> si la única combinación que da cero es ' + f(r'\beta=0') + '. Una <b>base</b> es un conjunto independiente que genera el subespacio; su tamaño es la dimensión.</p>'
    + formula('Espacio columna, núcleo y el teorema del rango', r'\mathcal C(X)=\{X\beta:\beta\in\mathbb R^p\},\qquad \ker(X)=\{v: Xv=0\},\qquad \operatorname{rango}(X)+\dim\ker(X)=p',
              'Si v está en el núcleo, β y β + v dan exactamente las mismas predicciones Xβ: los coeficientes no están identificados.')
    + deriv('El rango de XᵀX es el de X', '<p>Basta ver que los núcleos coinciden (y usar el teorema del rango, porque las dos matrices tienen ' + f('p') + ' columnas). Si ' + f('Xv=0') + ', claramente ' + f(r'X^\top Xv=0') + '. Al revés, si ' + f(r'X^\top Xv=0') + ':</p>'
        + F(r'0=v^\top X^\top X v=(Xv)^\top(Xv)=\lVert Xv\rVert^2\quad\Longrightarrow\quad Xv=0.')
        + '<p>Consecuencia: ' + f(r'X^\top X') + ' es invertible si y solo si las columnas de ' + f('X') + ' son independientes. Es la condición para que la regresión tenga una única solución.</p>')
    + '<p><b>La trampa de las variables indicadoras:</b> si pones un intercepto y una indicadora por <i>cada</i> categoría, las indicadoras suman la columna de unos: ' + f(r'\mathbf 1 - d_1-\dots-d_K = 0') + '. '
      'El vector ' + f('(1,-1,\\dots,-1)') + ' está en el núcleo y el rango baja en uno. Por eso se omite una categoría (la de referencia).</p>'
    + '<h3>Proyección ortogonal</h3>'
    + deriv('La proyección sobre el espacio columna', '<p>Buscamos el punto ' + f(r'\hat y=X\hat\beta\in\mathcal C(X)') + ' más cercano a ' + f('y') + '. Para cualquier otro punto ' + f(r'X\beta') + ' del subespacio, si el residuo ' + f(r'r=y-\hat y') + ' es perpendicular a todas las columnas (' + f(r'X^\top r=0') + '), por Pitágoras</p>'
        + F(r'\lVert y-X\beta\rVert^2=\lVert r+X(\hat\beta-\beta)\rVert^2=\lVert r\rVert^2+\lVert X(\hat\beta-\beta)\rVert^2\ \ge\ \lVert r\rVert^2,')
        + '<p>porque el término cruzado ' + f(r'2r^\top X(\hat\beta-\beta)') + ' es cero. La condición ' + f(r'X^\top(y-X\hat\beta)=0') + ' da las ecuaciones normales y, con columnas independientes,</p>'
        + F(r'\hat y = Py,\qquad P = X(X^\top X)^{-1}X^\top,\qquad P^2=P,\quad P^\top=P,\quad \operatorname{tr}(P)=p.')
        + '<p>' + f('P^2=P') + ' dice que proyectar dos veces es proyectar una; ' + f(r'P^\top=P') + ' que la proyección es ortogonal; y la traza vale ' + f('p') + ' porque ' + f(r'\operatorname{tr}\big(X(X^\top X)^{-1}X^\top\big)=\operatorname{tr}\big((X^\top X)^{-1}X^\top X\big)=\operatorname{tr}(I_p)') + '. '
          'La lectura estadística de todo esto (residuos, grados de libertad, varianza de ' + f(r'\hat\beta') + ') está en <a href="../ml/#mco">la lección de mínimos cuadrados</a>.</p>')
    + '<h3>Gram–Schmidt y QR</h3><p>Gram–Schmidt toma las columnas una a una y les resta su proyección sobre las anteriores, dejando una base <b>ortonormal</b> ' + f('Q') + ' del mismo espacio. '
      'Guardando los coeficientes queda ' + f('X=QR') + ', con ' + f(r'Q^\top Q=I') + ' y ' + f('R') + ' triangular superior. Entonces ' + f(r'P=QQ^\top') + ' y las ecuaciones normales se vuelven ' + f(r'R\hat\beta=Q^\top y') + ', que se resuelven hacia atrás sin formar ' + f(r'X^\top X') + '. '
      'Esto importa: formar ' + f(r'X^\top X') + ' eleva al cuadrado el número de condición (lo verás en la lección de SVD). En la práctica se usa la variante de Householder, más estable que Gram–Schmidt clásico.</p>'
    + ojo('El rango numérico depende de una tolerancia: una columna "casi" combinación de otras da un valor singular de ' + f(r'10^{-13}') + ', no exactamente cero. ' + c('np.linalg.matrix_rank') + ' usa una tolerancia relativa al valor singular mayor. '
          'Con columnas casi dependientes el sistema tiene solución, pero sus coeficientes son inestables: es la multicolinealidad.'),
    Ej('<p>Arma la matriz de diseño con una columna de unos y una indicadora por <b>cada</b> categoría de ' + c('dependencia') + ' (' + c('pd.get_dummies') + '). Calcula su rango, y el rango tras quitar la última indicadora. '
       'Guarda ' + c('[n.º de columnas, rango con todas, rango sin la última]') + '.</p>',
       EST + "D = pd.get_dummies(df['dependencia']).to_numpy(float)\nX = np.column_stack([np.ones(len(df)), D])\nresultado = [X.shape[1], ..., ...]",
       EST + "D = pd.get_dummies(df['dependencia']).to_numpy(float)\nX = np.column_stack([np.ones(len(df)), D])\nresultado = [X.shape[1], np.linalg.matrix_rank(X), np.linalg.matrix_rank(X[:, :-1])]",
       'np.linalg.matrix_rank(X) y np.linalg.matrix_rank(X[:, :-1]).', orden=True),
    Ej('<p>Encuentra el núcleo de la matriz anterior (con todas las indicadoras): es el vector singular derecho del valor singular más chico. Normalízalo para que su primera entrada sea 1 y guarda ese vector seguido de ' + f(r'\max|Xv|') + '.</p>',
       EST + "D = pd.get_dummies(df['dependencia']).to_numpy(float)\nX = np.column_stack([np.ones(len(df)), D])\nU, s, Vt = np.linalg.svd(X, full_matrices=False)   # s de mayor a menor\nv = ...\nv = v / v[0]\nresultado = np.concatenate([v, [np.abs(X @ v).max()]])",
       EST + "D = pd.get_dummies(df['dependencia']).to_numpy(float)\nX = np.column_stack([np.ones(len(df)), D])\nU, s, Vt = np.linalg.svd(X, full_matrices=False)   # s de mayor a menor\nv = Vt[-1]\nv = v / v[0]\nresultado = np.concatenate([v, [np.abs(X @ v).max()]])",
       'El último renglón de Vt corresponde al valor singular más chico.', orden=True, rt=-1e-6),
    '<p>Sale ' + f('(1,-1,-1,-1,-1)') + ': el intercepto menos las cuatro indicadoras da cero, justo la trampa descrita arriba.</p>',
    Ej('<p>Con los primeros 200 estudiantes sin faltantes en ' + c('paes_mat') + ', proyecta ' + c('paes_mat') + ' sobre las columnas ' + c('[1, nem, paes_lec]') + '. Construye ' + f('P') + ' y verifica sus propiedades. '
       'Guarda ' + c('[traza de P, máx |P² − P|, máx |Xᵀ r|]') + ', con ' + f('r=y-Py') + '.</p>',
       EST + "d = df.dropna(subset=['paes_mat']).head(200)\nX = np.column_stack([np.ones(len(d)), d['nem'], d['paes_lec']])\ny = d['paes_mat'].to_numpy(float)\nP = ...\nr = y - P @ y\nresultado = [np.trace(P), np.abs(P @ P - P).max(), np.abs(X.T @ r).max()]",
       EST + "d = df.dropna(subset=['paes_mat']).head(200)\nX = np.column_stack([np.ones(len(d)), d['nem'], d['paes_lec']])\ny = d['paes_mat'].to_numpy(float)\nP = X @ np.linalg.solve(X.T @ X, X.T)\nr = y - P @ y\nresultado = [np.trace(P), np.abs(P @ P - P).max(), np.abs(X.T @ r).max()]",
       'P = X (XᵀX)⁻¹ Xᵀ; mejor con np.linalg.solve(X.T @ X, X.T) que invirtiendo.', orden=True, rt=-1e-5),
    Ej('<p>Implementa Gram–Schmidt clásico: para cada columna, resta sus proyecciones sobre las columnas de ' + f('Q') + ' ya construidas y normaliza. Con la misma ' + f('X') + ' del ejercicio anterior (estandarizando antes '
       + c('nem') + ' y ' + c('paes_lec') + '), guarda ' + c('[máx |QᵀQ − I|, máx |QR − X|]') + ' seguido de los coeficientes ' + f(r'\hat\beta') + ' que salen de resolver ' + f(r'R\hat\beta=Q^\top y') + '.</p>',
       EST + """d = df.dropna(subset=['paes_mat']).head(200)
z = lambda v: (v - v.mean()) / v.std()
X = np.column_stack([np.ones(len(d)), z(d['nem']), z(d['paes_lec'])])
y = d['paes_mat'].to_numpy(float)
n, p = X.shape
Q, R = np.zeros((n, p)), np.zeros((p, p))
for j in range(p):
    v = X[:, j].copy()
    for i in range(j):
        R[i, j] = Q[:, i] @ X[:, j]
        v -= ...
    R[j, j] = np.linalg.norm(v)
    Q[:, j] = v / R[j, j]
beta = np.linalg.solve(R, Q.T @ y)
resultado = np.concatenate([[np.abs(Q.T @ Q - np.eye(p)).max(), np.abs(Q @ R - X).max()], beta])""",
       EST + """d = df.dropna(subset=['paes_mat']).head(200)
z = lambda v: (v - v.mean()) / v.std()
X = np.column_stack([np.ones(len(d)), z(d['nem']), z(d['paes_lec'])])
y = d['paes_mat'].to_numpy(float)
n, p = X.shape
Q, R = np.zeros((n, p)), np.zeros((p, p))
for j in range(p):
    v = X[:, j].copy()
    for i in range(j):
        R[i, j] = Q[:, i] @ X[:, j]
        v -= R[i, j] * Q[:, i]
    R[j, j] = np.linalg.norm(v)
    Q[:, j] = v / R[j, j]
beta = np.linalg.solve(R, Q.T @ y)
resultado = np.concatenate([[np.abs(Q.T @ Q - np.eye(p)).max(), np.abs(Q @ R - X).max()], beta])""",
       'v -= R[i, j] * Q[:, i]: le quitas la componente en la dirección Q[:, i].', orden=True, rt=-1e-6),
    propuestos([
        ('Sea ' + f(r'X=\begin{pmatrix}1&2&3\\1&0&1\\1&1&2\end{pmatrix}') + '. Encuentra su rango y una base del núcleo.',
         'La tercera columna es la suma de las dos primeras, y las dos primeras son independientes: rango 2. Por el teorema del rango, ' + f(r'\dim\ker=1') + ', y ' + f('(1,1,-1)') + ' lo genera: ' + f('x_1+x_2-x_3=0') + '.'),
        ('Muestra que ' + f('I-P') + ' también es una proyección ortogonal y describe sobre qué espacio proyecta. Calcula su traza.',
         f(r'(I-P)^2=I-2P+P^2=I-P') + ' y es simétrica. Proyecta sobre el complemento ortogonal de ' + f(r'\mathcal C(X)') + ' (los vectores perpendiculares a todas las columnas): es la que da los residuos. Traza: ' + f('n-p') + '.'),
        ('Proyecta ' + f('y=(3,1,2)') + ' sobre la recta generada por ' + f('x=(1,1,1)') + '. ¿Qué es el resultado, en lenguaje estadístico?',
         f(r'P=\frac{xx^\top}{x^\top x}') + ', así que ' + f(r'\hat y=\frac{x^\top y}{x^\top x}x=\frac63(1,1,1)=(2,2,2)') + ': cada componente es el promedio. Proyectar sobre la columna de unos es reemplazar por la media; el residuo ' + f('(1,-1,0)') + ' suma cero.'),
    ]),
    check([
        ('¿Cuándo es invertible XᵀX?', 'Cuando las columnas de X son linealmente independientes (rango completo).'),
        ('¿Qué condición caracteriza a la proyección ortogonal?', 'El residuo es perpendicular a todas las columnas: Xᵀ(y − ŷ) = 0.'),
        ('¿Por qué conviene QR en vez de las ecuaciones normales?', 'Porque evita formar XᵀX, que eleva al cuadrado el número de condición y pierde precisión.'),
    ]),
])

# ============================================================ simétricas y definidas positivas
l_sim = Lec('simetricas', 'Matrices simétricas y definidas positivas',
            'El teorema espectral, formas cuadráticas, Cholesky, el cociente de Rayleigh y cómo generar datos correlacionados', 'Intermedio', [
    ideas('Una matriz simétrica tiene valores propios reales y una base <b>ortonormal</b> de vectores propios: ' + f(r'A=Q\Lambda Q^\top') + ' (teorema espectral).',
          f('A') + ' es <b>definida positiva</b> si ' + f(r'v^\top Av>0') + ' para todo ' + f(r'v\ne0') + ': equivale a que todos sus valores propios sean positivos, y a que exista su factorización de Cholesky ' + f(r'A=LL^\top') + '.',
          'Toda matriz de covarianza es semidefinida positiva. El máximo de ' + f(r'v^\top Av/v^\top v') + ' es el mayor valor propio: es la idea detrás de PCA.'),
    formula('Teorema espectral', r'A=A^\top\in\mathbb R^{n\times n}\ \Longrightarrow\ A=Q\Lambda Q^\top=\sum_{i=1}^n\lambda_i\,q_iq_i^\top,\qquad Q^\top Q=I,\ \ \lambda_i\in\mathbb R')
    + deriv('Valores propios reales y vectores propios ortogonales', '<p><b>Reales.</b> Si ' + f(r'Av=\lambda v') + ' con ' + f('v') + ' posiblemente complejo, multiplica por el conjugado transpuesto ' + f(r'v^*') + ': ' + f(r'v^*Av=\lambda\lVert v\rVert^2') + '. '
        'Como ' + f('A') + ' es real y simétrica, ' + f(r'(v^*Av)^*=v^*A^\top v=v^*Av') + ': el número ' + f(r'v^*Av') + ' es igual a su conjugado, o sea real, y entonces ' + f(r'\lambda') + ' también.</p>'
        + '<p><b>Ortogonales.</b> Si ' + f(r'Au=\lambda u') + ', ' + f(r'Av=\mu v') + ' con ' + f(r'\lambda\ne\mu') + ':</p>'
        + F(r'\lambda\,u^\top v=(Au)^\top v=u^\top A^\top v=u^\top Av=\mu\,u^\top v\quad\Longrightarrow\quad(\lambda-\mu)\,u^\top v=0\quad\Longrightarrow\quad u^\top v=0.')
        + '<p>Con valores propios repetidos se elige una base ortonormal dentro de cada espacio propio. La demostración completa (que siempre hay ' + f('n') + ' vectores propios) se hace por inducción en la dimensión.</p>')
    + '<h3>Definidas positivas</h3><p>Una <b>forma cuadrática</b> es ' + f(r'v^\top Av') + '. En la base propia, con ' + f(r'w=Q^\top v') + ', queda ' + f(r'v^\top Av=\sum_i\lambda_iw_i^2') + ': es positiva para todo ' + f(r'v\ne0') + ' exactamente cuando todos los ' + f(r'\lambda_i>0') + '.</p>'
    + tabla(['caracterización de "definida positiva"', 'cómo se revisa'], [
        [f(r'v^\top Av>0') + ' para todo ' + f(r'v\ne0'), 'la definición'], ['todos los valores propios positivos', c('np.linalg.eigvalsh(A).min() > 0')],
        ['existe Cholesky ' + f(r'A=LL^\top') + ' con ' + f('L') + ' triangular y diagonal positiva', c('np.linalg.cholesky(A)') + ' no falla (lo más rápido)'],
        ['todos los menores principales líderes positivos (Sylvester)', 'útil a mano en 2×2 y 3×3']])
    + deriv('Las covarianzas son semidefinidas positivas', '<p>Si ' + f(r'\Sigma=\mathrm{Cov}(X)') + ' para un vector aleatorio ' + f('X') + ', entonces para todo ' + f('v') + ':</p>'
        + F(r'v^\top\Sigma v=\mathrm{Var}(v^\top X)\ \ge\ 0.')
        + '<p>Es cero solo si alguna combinación ' + f(r'v^\top X') + ' es constante: alguna variable es combinación exacta de las otras. Lo mismo vale para la covarianza muestral ' + f(r'S=\frac1n\tilde X^\top\tilde X') + ', con ' + f(r'v^\top Sv=\frac1n\lVert\tilde Xv\rVert^2') + '.</p>')
    + deriv('El cociente de Rayleigh', '<p>Con ' + f(r'w=Q^\top v') + ' (que tiene la misma norma) y ' + f(r'\lambda_1\ge\dots\ge\lambda_n') + ':</p>'
        + F(r'\frac{v^\top Av}{v^\top v}=\frac{\sum_i\lambda_iw_i^2}{\sum_iw_i^2}\ \le\ \lambda_1,')
        + '<p>porque es un promedio ponderado de los ' + f(r'\lambda_i') + '. Se alcanza con ' + f('v=q_1') + '. Del mismo modo, el mínimo es ' + f(r'\lambda_n') + '. Si ' + f('A') + ' es una covarianza, la dirección de máxima varianza es ' + f('q_1') + ': eso es la primera componente principal.</p>')
    + '<h3>Raíces y datos correlacionados</h3><p>Si ' + f(r'\Sigma=LL^\top') + ' y ' + f(r'Z\sim\mathcal N(0,I)') + ', entonces ' + f(r'X=\mu+LZ') + ' tiene covarianza ' + f(r'L\,I\,L^\top=\Sigma') + ': así se simulan datos correlacionados. '
      'Al revés, ' + f(r'L^{-1}(X-\mu)') + ' tiene covarianza identidad: es el <b>blanqueo</b>.</p>'
    + ojo('Una matriz puede tener todas sus entradas positivas y no ser definida positiva, como ' + f(r'\begin{pmatrix}1&2\\2&1\end{pmatrix}') + ' (valores propios 3 y −1). Y una matriz de correlaciones armada "a mano" con valores inventados puede no ser una correlación válida: revisa siempre su menor valor propio.'),
    Ej('<p>Decide cuáles de estas matrices son definidas positivas usando el menor valor propio, y comprueba que coincide con que Cholesky funcione. Guarda dos listas de booleanos, una por método, una detrás de la otra.</p>',
       """mats = [np.array([[2, 1], [1, 2]]), np.array([[1, 2], [2, 1]]), np.array([[4, 2, 0], [2, 3, 1], [0, 1, 2]]),
        np.array([[1, 0.9, 0.9], [0.9, 1, -0.5], [0.9, -0.5, 1]])]
def por_valores(A):
    return ...
def por_cholesky(A):
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False
resultado = [por_valores(A) for A in mats] + [por_cholesky(A) for A in mats]""",
       """mats = [np.array([[2, 1], [1, 2]]), np.array([[1, 2], [2, 1]]), np.array([[4, 2, 0], [2, 3, 1], [0, 1, 2]]),
        np.array([[1, 0.9, 0.9], [0.9, 1, -0.5], [0.9, -0.5, 1]])]
def por_valores(A):
    return bool(np.linalg.eigvalsh(A).min() > 0)
def por_cholesky(A):
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False
resultado = [por_valores(A) for A in mats] + [por_cholesky(A) for A in mats]""",
       'np.linalg.eigvalsh(A).min() > 0 (eigvalsh es para matrices simétricas).', orden=True),
    '<p>La última parece una matriz de correlaciones razonable, pero no lo es: si ' + f('X_1') + ' tiene correlación 0,9 con ' + f('X_2') + ' y con ' + f('X_3') + ', estas dos no pueden tener correlación −0,5.</p>',
    Ej('<p>Con la covarianza ' + f('S') + ' de ' + c('[nem, paes_mat, paes_lec]') + ' (sin faltantes, estandarizadas), evalúa el cociente de Rayleigh en 5.000 direcciones al azar (' + c('rng = np.random.default_rng(0)') + ', normales estándar) '
       'y compara el máximo con el mayor valor propio. Guarda ' + c('[máximo en direcciones al azar, mayor valor propio, mínimo en direcciones al azar, menor valor propio]') + '.</p>',
       EST + """X = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
X = (X - X.mean(0)) / X.std(0)
S = X.T @ X / len(X)
rng = np.random.default_rng(0)
V = rng.normal(size=(5000, 3))
rayleigh = ...                              # un cociente por fila de V
lam = np.linalg.eigvalsh(S)                 # de menor a mayor
resultado = [rayleigh.max(), lam[-1], rayleigh.min(), lam[0]]""",
       EST + """X = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
X = (X - X.mean(0)) / X.std(0)
S = X.T @ X / len(X)
rng = np.random.default_rng(0)
V = rng.normal(size=(5000, 3))
rayleigh = np.einsum('ij,jk,ik->i', V, S, V) / (V ** 2).sum(axis=1)   # un cociente por fila de V
lam = np.linalg.eigvalsh(S)                 # de menor a mayor
resultado = [rayleigh.max(), lam[-1], rayleigh.min(), lam[0]]""",
       'Para cada fila v: (v @ S @ v) / (v @ v). Vectorizado: ((V @ S) * V).sum(1) / (V**2).sum(1).', orden=True),
    Ej('<p>Simula 100.000 vectores con media 0 y covarianza ' + f(r'\Sigma=\begin{pmatrix}4&1{,}2\\1{,}2&1\end{pmatrix}') + ' usando Cholesky (' + c('rng = np.random.default_rng(1)') + ', una matriz ' + c('Z') + ' de 100.000 × 2). '
       'Guarda las 4 entradas de la covarianza muestral y las 4 de la covarianza de los datos blanqueados ' + f(r'L^{-1}X') + '.</p>',
       """Sigma = np.array([[4, 1.2], [1.2, 1]])
L = np.linalg.cholesky(Sigma)
rng = np.random.default_rng(1)
Z = rng.normal(size=(100_000, 2))
X = ...                                     # cada fila: L @ z
W = np.linalg.solve(L, X.T).T               # blanqueo
resultado = np.concatenate([np.cov(X.T).ravel(), np.cov(W.T).ravel()])""",
       """Sigma = np.array([[4, 1.2], [1.2, 1]])
L = np.linalg.cholesky(Sigma)
rng = np.random.default_rng(1)
Z = rng.normal(size=(100_000, 2))
X = Z @ L.T                                 # cada fila: L @ z
W = np.linalg.solve(L, X.T).T               # blanqueo
resultado = np.concatenate([np.cov(X.T).ravel(), np.cov(W.T).ravel()])""",
       'Con filas, L @ z para cada fila es Z @ L.T.', orden=True, rt=-0.03),
    propuestos([
        ('Encuentra los valores y vectores propios de ' + f(r'A=\begin{pmatrix}2&1\\1&2\end{pmatrix}') + ' y escribe ' + f(r'A=Q\Lambda Q^\top') + '.',
         f(r'\det(A-\lambda I)=(2-\lambda)^2-1=0\Rightarrow\lambda=3,1') + '. Vectores: ' + f(r'(1,1)/\sqrt2') + ' y ' + f(r'(1,-1)/\sqrt2') + ', ortogonales. ' + f(r'Q=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}') + ', ' + f(r'\Lambda=\mathrm{diag}(3,1)') + '.'),
        ('¿Para qué valores de ' + f(r'\rho') + ' es ' + f(r'\begin{pmatrix}1&\rho&\rho\\\rho&1&\rho\\\rho&\rho&1\end{pmatrix}') + ' una matriz de correlaciones válida?',
         'Es ' + f(r'(1-\rho)I+\rho\mathbf 1\mathbf 1^\top') + '. El vector ' + f(r'\mathbf 1') + ' tiene valor propio ' + f(r'1+2\rho') + ' y los perpendiculares a él, ' + f(r'1-\rho') + ' (dos veces). Semidefinida positiva si ' + f(r'-\tfrac12\le\rho\le1') + ': tres variables no pueden estar todas muy negativamente correlacionadas.'),
        ('Calcula a mano la factorización de Cholesky de ' + f(r'\begin{pmatrix}4&2\\2&5\end{pmatrix}') + '.',
         f(r'L=\begin{pmatrix}a&0\\b&c\end{pmatrix}') + ', ' + f(r'LL^\top=\begin{pmatrix}a^2&ab\\ab&b^2+c^2\end{pmatrix}') + ': ' + f('a=2') + ', ' + f('b=1') + ', ' + f('c=2') + '. ' + f(r'L=\begin{pmatrix}2&0\\1&2\end{pmatrix}') + '.'),
    ]),
    check([
        ('¿Qué garantiza el teorema espectral?', 'Que una matriz simétrica real tiene valores propios reales y una base ortonormal de vectores propios.'),
        ('¿Cuál es la forma más rápida de revisar si una matriz es definida positiva?', 'Intentar su factorización de Cholesky.'),
        ('¿Qué dirección maximiza la varianza de una proyección?', 'El vector propio del mayor valor propio de la covarianza, por el cociente de Rayleigh.'),
    ]),
])

# ============================================================ SVD, normas y número de condición
l_svd = Lec('svd-condicion', 'SVD a fondo: Eckart–Young, pseudoinversa y número de condición',
            'De dónde sale la SVD, la mejor aproximación de rango k, normas de matrices y cuánta precisión se pierde al resolver un sistema', 'Intermedio', [
    ideas('Toda matriz ' + f(r'A\in\mathbb R^{m\times n}') + ' se escribe ' + f(r'A=U\Sigma V^\top') + ': una rotación, un estiramiento por ejes con los valores singulares ' + f(r'\sigma_1\ge\sigma_2\ge\dots\ge0') + ' y otra rotación.',
          '<b>Eckart–Young</b>: cortar la SVD en ' + f('k') + ' términos da la mejor aproximación de rango ' + f('k') + '; el error es ' + f(r'\sigma_{k+1}') + ' en norma 2 y ' + f(r'\sqrt{\sum_{i>k}\sigma_i^2}') + ' en norma de Frobenius.',
          'El <b>número de condición</b> ' + f(r'\kappa=\sigma_{\max}/\sigma_{\min}') + ' dice cuánto puede amplificarse un error relativo al resolver ' + f('Ax=b') + ': se pierden unos ' + f(r'\log_{10}\kappa') + ' dígitos.'),
    deriv('De dónde sale la SVD', '<p>' + f(r'A^\top A') + ' es simétrica y semidefinida positiva, así que por el teorema espectral ' + f(r'A^\top A=V\Lambda V^\top') + ' con ' + f(r'\lambda_i\ge0') + '. Define ' + f(r'\sigma_i=\sqrt{\lambda_i}') + ' y, para ' + f(r'\sigma_i>0') + ', ' + f(r'u_i=Av_i/\sigma_i') + '. Esos ' + f('u_i') + ' son ortonormales:</p>'
        + F(r'u_i^\top u_j=\frac{v_i^\top A^\top Av_j}{\sigma_i\sigma_j}=\frac{\lambda_j\,v_i^\top v_j}{\sigma_i\sigma_j}=\delta_{ij}.')
        + '<p>Como ' + f(r'Av_i=\sigma_iu_i') + ' para cada ' + f('i') + ', ' + f(r'AV=U\Sigma') + ' y, multiplicando por ' + f(r'V^\top') + ', ' + f(r'A=U\Sigma V^\top=\sum_i\sigma_iu_iv_i^\top') + '. El rango de ' + f('A') + ' es el número de ' + f(r'\sigma_i>0') + '.</p>')
    + '<h3>La mejor aproximación de rango k</h3>'
    + formula('Teorema de Eckart–Young (1936)', r'A_k=\sum_{i=1}^k\sigma_iu_iv_i^\top,\qquad \min_{\operatorname{rango}B\le k}\lVert A-B\rVert_2=\sigma_{k+1},\qquad \min_{\operatorname{rango}B\le k}\lVert A-B\rVert_F=\Big(\sum_{i>k}\sigma_i^2\Big)^{1/2}')
    + deriv('Idea de la demostración en norma 2', '<p>Que ' + f('A_k') + ' logra ' + f(r'\sigma_{k+1}') + ' es directo: ' + f(r'A-A_k=\sum_{i>k}\sigma_iu_iv_i^\top') + ', cuyo mayor valor singular es ' + f(r'\sigma_{k+1}') + '. '
        'Para ver que nadie lo hace mejor, toma cualquier ' + f('B') + ' de rango ' + f(r'\le k') + '. Su núcleo tiene dimensión ' + f(r'\ge n-k') + ' y el espacio generado por ' + f(r'v_1,\dots,v_{k+1}') + ' tiene dimensión ' + f('k+1') + ': como ' + f(r'(n-k)+(k+1)>n') + ', se cortan en algún vector unitario ' + f(r'w=\sum_{i\le k+1}c_iv_i') + '. Entonces</p>'
        + F(r'\lVert(A-B)w\rVert^2=\lVert Aw\rVert^2=\sum_{i\le k+1}\sigma_i^2c_i^2\ \ge\ \sigma_{k+1}^2\sum_ic_i^2=\sigma_{k+1}^2,')
        + '<p>así que ' + f(r'\lVert A-B\rVert_2\ge\sigma_{k+1}') + '. Esto es lo que hace funcionar a PCA, a la compresión y a los sistemas de recomendación por factorización.</p>')
    + '<h3>Pseudoinversa</h3><p>Con ' + f(r'\Sigma^+') + ' que invierte los ' + f(r'\sigma_i>0') + ' y deja los ceros, ' + f(r'A^+=V\Sigma^+U^\top') + '. Para ' + f('Ax=b') + ', ' + f(r'x^+=A^+b') + ' minimiza ' + f(r'\lVert Ax-b\rVert') + ', y entre todas las soluciones de mínimos cuadrados es la de <b>menor norma</b>: '
      'vive en el espacio de las filas, perpendicular al núcleo, y sumarle cualquier vector del núcleo solo la alarga.</p>'
    + '<h3>Normas de matrices</h3>'
    + tabla(['norma', 'definición', 'en términos de la SVD'], [
        [f(r'\lVert A\rVert_2'), f(r'\max_{\lVert x\rVert=1}\lVert Ax\rVert'), f(r'\sigma_1')],
        [f(r'\lVert A\rVert_F'), f(r'\big(\sum_{ij}A_{ij}^2\big)^{1/2}=\sqrt{\operatorname{tr}(A^\top A)}'), f(r'\big(\sum_i\sigma_i^2\big)^{1/2}')],
        [f(r'\lVert A\rVert_1'), 'máxima suma de valores absolutos de una columna', '—'], [f(r'\lVert A\rVert_\infty'), 'máxima suma de valores absolutos de una fila', '—']])
    + '<p>La norma 2 es ' + f(r'\sigma_1') + ' por el cociente de Rayleigh: ' + f(r'\lVert Ax\rVert^2=x^\top A^\top Ax\le\lambda_{\max}(A^\top A)\lVert x\rVert^2') + '.</p>'
    + deriv('Cuánto se amplifica un error al resolver Ax = b', '<p>Si ' + f('b') + ' tiene un error ' + f(r'\delta b') + ' (redondeo, medición), la solución cambia en ' + f(r'\delta x=A^{-1}\delta b') + '. Usando ' + f(r'\lVert\delta x\rVert\le\lVert A^{-1}\rVert\lVert\delta b\rVert') + ' y ' + f(r'\lVert b\rVert\le\lVert A\rVert\lVert x\rVert') + ':</p>'
        + F(r'\frac{\lVert\delta x\rVert}{\lVert x\rVert}\ \le\ \underbrace{\lVert A\rVert\,\lVert A^{-1}\rVert}_{\kappa(A)}\ \frac{\lVert\delta b\rVert}{\lVert b\rVert},\qquad \kappa_2(A)=\frac{\sigma_{\max}}{\sigma_{\min}}.')
        + '<p>Con aritmética de doble precisión (error relativo de unos ' + f(r'10^{-16}') + ') y ' + f(r'\kappa=10^{10}') + ', la solución puede tener solo unos 6 dígitos correctos. '
          'Y como ' + f(r'X^\top X=V\Sigma^2V^\top') + ', ' + f(r'\kappa(X^\top X)=\kappa(X)^2') + ': resolver las ecuaciones normales pierde el doble de dígitos que resolver con QR o con la SVD.</p>')
    + ojo('Variables en escalas muy distintas (un puntaje en cientos y una proporción entre 0 y 1) dan números de condición enormes que no reflejan un problema real de los datos. Estandarizar las columnas suele bajar ' + f(r'\kappa') + ' en varios órdenes de magnitud. '
          'Si después de estandarizar ' + f(r'\kappa') + ' sigue alto, hay multicolinealidad de verdad.'),
    Ej('<p>Aproxima la matriz de los dígitos (centrada, 1.797 × 64) con rango ' + f('k=10') + '. Guarda ' + c('[error de Frobenius directo, error según Eckart–Young, error en norma 2 directo, σ₁₁, fracción de la suma de σ² que capturan los 10 primeros]') + '.</p>',
       DIGX + """A = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(A, full_matrices=False)
k = 10
Ak = ...                                   # suma de los k primeros términos σ_i u_i v_iᵀ
resultado = [np.linalg.norm(A - Ak), np.sqrt((s[k:] ** 2).sum()), np.linalg.norm(A - Ak, 2), s[k], (s[:k] ** 2).sum() / (s ** 2).sum()]""",
       DIGX + """A = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(A, full_matrices=False)
k = 10
Ak = (U[:, :k] * s[:k]) @ Vt[:k]           # suma de los k primeros términos σ_i u_i v_iᵀ
resultado = [np.linalg.norm(A - Ak), np.sqrt((s[k:] ** 2).sum()), np.linalg.norm(A - Ak, 2), s[k], (s[:k] ** 2).sum() / (s ** 2).sum()]""",
       '(U[:, :k] * s[:k]) @ Vt[:k]: multiplicar por s escala cada columna de U.', orden=True),
    Ej('<p>El sistema ' + f('x_1+2x_2+x_3=3') + ', ' + f('x_2+x_3=2') + ' tiene infinitas soluciones. Calcula la de la pseudoinversa, compárala con otra solución, ' + f('(1,0,2)') + ', y verifica que es perpendicular al núcleo (generado por ' + f('(1,-1,1)') + '). '
       'Guarda ' + c('[x⁺ (3 números), ‖x⁺‖, ‖(1, 0, 2)‖, x⁺ · (1, −1, 1)]') + '.</p>',
       "A = np.array([[1, 2, 1], [0, 1, 1]], float)\nb = np.array([3, 2], float)\nxp = ...\notra = np.array([1, 0, 2], float)\nresultado = np.concatenate([xp, [np.linalg.norm(xp), np.linalg.norm(otra), xp @ np.array([1, -1, 1])]])",
       "A = np.array([[1, 2, 1], [0, 1, 1]], float)\nb = np.array([3, 2], float)\nxp = np.linalg.pinv(A) @ b\notra = np.array([1, 0, 2], float)\nresultado = np.concatenate([xp, [np.linalg.norm(xp), np.linalg.norm(otra), xp @ np.array([1, -1, 1])]])",
       'np.linalg.pinv(A) @ b', orden=True, rt=-1e-9),
    Ej('<p>Número de condición en la práctica. (1) La matriz de Hilbert de 8 × 8 (' + c('scipy.linalg.hilbert') + ') es famosa por mal condicionada: resuelve ' + f(r'Hx=H\mathbf 1') + ' y compara el error relativo con la cota ' + f(r'\kappa\,\varepsilon_{\text{máq}}') + '. '
       '(2) Con ' + c('[1, nem, paes_lec, asistencia]') + ' (sin faltantes) verifica que ' + f(r'\kappa(X^\top X)=\kappa(X)^2') + ' y mira cuánto baja ' + f(r'\kappa(X)') + ' al estandarizar las tres variables. '
       'Guarda ' + c('[κ(H), error ≤ κ·eps, κ(XᵀX)/κ(X)², κ(X), κ(X estandarizada)]') + '.</p>',
       EST + """from scipy.linalg import hilbert
H = hilbert(8)
x = np.ones(8)
xh = np.linalg.solve(H, H @ x)
err = np.linalg.norm(xh - x) / np.linalg.norm(x)
cota = ...
d = df[['nem', 'paes_lec', 'asistencia']].dropna().to_numpy(float)
X = np.column_stack([np.ones(len(d)), d])
Z = np.column_stack([np.ones(len(d)), (d - d.mean(0)) / d.std(0)])
resultado = [np.linalg.cond(H), bool(err <= cota), ..., np.linalg.cond(X), np.linalg.cond(Z)]""",
       EST + """from scipy.linalg import hilbert
H = hilbert(8)
x = np.ones(8)
xh = np.linalg.solve(H, H @ x)
err = np.linalg.norm(xh - x) / np.linalg.norm(x)
cota = np.linalg.cond(H) * np.finfo(float).eps
d = df[['nem', 'paes_lec', 'asistencia']].dropna().to_numpy(float)
X = np.column_stack([np.ones(len(d)), d])
Z = np.column_stack([np.ones(len(d)), (d - d.mean(0)) / d.std(0)])
resultado = [np.linalg.cond(H), bool(err <= cota), np.linalg.cond(X.T @ X) / np.linalg.cond(X) ** 2, np.linalg.cond(X), np.linalg.cond(Z)]""",
       'cota = np.linalg.cond(H) * np.finfo(float).eps; y np.linalg.cond(X.T @ X) / np.linalg.cond(X) ** 2.', orden=True, pkgs='scipy'),
    '<p>' + f(r'\kappa(H)\approx1{,}5\cdot10^{10}') + ': la solución pierde unos 9 dígitos (la cota permite hasta 10) y la cota se cumple. Con las variables en sus escalas originales ' + f(r'\kappa(X)\approx10^4') + '; estandarizadas, ' + f(r'\approx1{,}7') + ': el mal condicionamiento era solo de escala.</p>',
    propuestos([
        ('Calcula la SVD de ' + f(r'A=\begin{pmatrix}3&0\\4&5\end{pmatrix}') + ' (valores singulares) y su mejor aproximación de rango 1 en norma 2: ¿cuánto vale el error?',
         f(r'A^\top A=\begin{pmatrix}25&20\\20&25\end{pmatrix}') + ', con valores propios 45 y 5: ' + f(r'\sigma_1=\sqrt{45}=3\sqrt5') + ', ' + f(r'\sigma_2=\sqrt5') + '. El error de la mejor aproximación de rango 1 es ' + f(r'\sigma_2=\sqrt5\approx2{,}236') + ' en norma 2 (y también en Frobenius, porque solo queda un término).'),
        ('Muestra que ' + f(r'\lVert A\rVert_F^2=\sum_i\sigma_i^2') + '.',
         f(r'\lVert A\rVert_F^2=\operatorname{tr}(A^\top A)=\operatorname{tr}(V\Sigma^\top\Sigma V^\top)=\operatorname{tr}(\Sigma^\top\Sigma V^\top V)=\sum_i\sigma_i^2') + ', usando que la traza es invariante ante permutaciones cíclicas.'),
        ('Una matriz tiene ' + f(r'\kappa=10^6') + ' y ' + f('b') + ' se midió con 4 cifras significativas. ¿Cuántas cifras confiables puedes esperar en ' + f('x') + '? ¿Qué cambia si resuelves con las ecuaciones normales?',
         'Error relativo en ' + f('b') + ': ' + f(r'\sim10^{-4}') + '; en ' + f('x') + ' hasta ' + f(r'10^6\cdot10^{-4}=10^2') + ': ninguna cifra garantizada. El problema está en los datos, no en el algoritmo. Con ecuaciones normales y datos exactos, el redondeo daría ' + f(r'\kappa^2\varepsilon=10^{12}\cdot10^{-16}=10^{-4}') + ' en vez de ' + f(r'10^{-10}') + '.'),
    ]),
    check([
        ('¿Qué dice el teorema de Eckart–Young?', 'Que cortar la SVD en k términos da la mejor aproximación de rango k en normas 2 y Frobenius, con error σ_{k+1} y raíz de la suma de los σ² descartados.'),
        ('¿Qué solución entrega la pseudoinversa en un sistema con infinitas soluciones?', 'La de menor norma, perpendicular al núcleo.'),
        ('¿Por qué no conviene resolver mínimos cuadrados con XᵀX?', 'Porque κ(XᵀX) = κ(X)²: se pierden el doble de dígitos.'),
    ]),
])

# ============================================================ cálculo multivariable y matricial
l_cal = Lec('calculo-multi', 'Cálculo multivariable y derivadas matriciales',
            'Gradiente, jacobiano, hessiano, Taylor de segundo orden, la regla de la cadena con matrices y derivadas de trazas, determinantes y formas cuadráticas', 'Intermedio', [
    ideas('El <b>gradiente</b> ' + f(r'\nabla f') + ' apunta hacia donde ' + f('f') + ' crece más rápido; el <b>jacobiano</b> generaliza la derivada a funciones con varias salidas y el <b>hessiano</b> mide la curvatura.',
          'La regla de la cadena es un producto de jacobianos: ' + f(r'J_{g\circ f}=J_g\,J_f') + '. Retropropagación es multiplicarlos de izquierda a derecha, lo barato cuando la salida es un número.',
          'Unas pocas reglas (' + f(r'\nabla_x\,x^\top Ax=(A+A^\top)x') + ', ' + f(r'\nabla_X\log\det X=X^{-\top}') + ') bastan para derivar casi todos los estimadores del sitio.'),
    '<h3>Gradiente, jacobiano y hessiano</h3>'
    + tabla(['objeto', 'para', 'definición', 'forma'], [
        ['gradiente', f(r'f:\mathbb R^n\to\mathbb R'), f(r'(\nabla f)_i=\partial f/\partial x_i'), f('n')],
        ['jacobiano', f(r'F:\mathbb R^n\to\mathbb R^m'), f(r'J_{ij}=\partial F_i/\partial x_j'), f(r'm\times n')],
        ['hessiano', f(r'f:\mathbb R^n\to\mathbb R'), f(r'H_{ij}=\partial^2f/\partial x_i\partial x_j'), f(r'n\times n') + ', simétrica si ' + f('f') + ' es ' + f('C^2')]])
    + deriv('El gradiente es la dirección de máximo crecimiento', '<p>La derivada direccional en la dirección unitaria ' + f('u') + ' es ' + f(r'D_uf=\lim_{t\to0}\frac{f(x+tu)-f(x)}{t}=\nabla f(x)^\top u') + '. Por Cauchy–Schwarz,</p>'
        + F(r'-\lVert\nabla f\rVert\ \le\ \nabla f^\top u\ \le\ \lVert\nabla f\rVert,')
        + '<p>con igualdad a la derecha si ' + f(r'u=\nabla f/\lVert\nabla f\rVert') + ' y a la izquierda en la dirección opuesta. Por eso el descenso de gradiente camina hacia ' + f(r'-\nabla f') + ', y en las direcciones perpendiculares al gradiente (las curvas de nivel) ' + f('f') + ' no cambia a primer orden.</p>')
    + formula('Taylor de segundo orden', r'f(x+h)=f(x)+\nabla f(x)^\top h+\tfrac12\,h^\top H(x)\,h+O(\lVert h\rVert^3)',
              'En un punto crítico (∇f = 0) manda el hessiano: todos sus valores propios positivos = mínimo local; todos negativos = máximo; de signos mixtos = punto silla; algún cero = la prueba no decide.')
    + '<h3>La regla de la cadena con matrices</h3><p>Si ' + f(r'L=\ell(g(f(x)))') + ' con ' + f(r'x\in\mathbb R^n') + ', ' + f(r'f(x)\in\mathbb R^m') + ', ' + f(r'g(\cdot)\in\mathbb R^p') + ' y ' + f(r'L\in\mathbb R') + ', entonces ' + f(r'\nabla_xL^\top=J_\ell\,J_g\,J_f') + ', de formas ' + f(r'(1\times p)(p\times m)(m\times n)') + '. '
      'Multiplicar de izquierda a derecha mantiene siempre un vector fila (costo ' + f('pm+mn') + '); de derecha a izquierda arma una matriz de ' + f(r'p\times n') + ' (costo ' + f('pmn') + '). Con millones de parámetros y una pérdida escalar, la diferencia es enorme: '
      'es por qué la retropropagación (modo inverso) es la forma de entrenar redes. Mira <a href="../deep/#backprop">retropropagación desde cero</a>.</p>'
    + '<h3>Derivadas matriciales que conviene saber</h3>'
    + tabla(['función', 'derivada', 'nota'], [
        [f(r'a^\top x'), f(r'\nabla_x=a'), ''], [f(r'x^\top Ax'), f(r'\nabla_x=(A+A^\top)x'), f('2Ax') + ' si ' + f('A') + ' es simétrica'],
        [f(r'\lVert y-X\beta\rVert^2'), f(r'\nabla_\beta=-2X^\top(y-X\beta)'), 'ecuaciones normales'], [f(r'\operatorname{tr}(AX)'), f(r'\nabla_X=A^\top'), ''],
        [f(r'\log\det X'), f(r'\nabla_X=X^{-\top}'), f(r'X^{-1}') + ' si es simétrica'], [f(r'\operatorname{tr}(X^{-1}A)'), f(r'\nabla_X=-X^{-\top}A^\top X^{-\top}'), '']])
    + deriv('Tres de las reglas', '<p><b>Forma cuadrática.</b> ' + f(r'x^\top Ax=\sum_{ij}x_iA_{ij}x_j') + '; derivando en ' + f('x_k') + ' aparecen los términos con ' + f('i=k') + ' y con ' + f('j=k') + ': ' + f(r'\sum_jA_{kj}x_j+\sum_ix_iA_{ik}=(Ax)_k+(A^\top x)_k') + '.</p>'
        + '<p><b>Log-determinante.</b> Para ' + f('E') + ' chica, ' + f(r'\det(X+E)=\det X\,\det(I+X^{-1}E)') + ' y ' + f(r'\det(I+M)=1+\operatorname{tr}M+O(\lVert M\rVert^2)') + ' (el término lineal del polinomio característico). Así</p>'
        + F(r'\log\det(X+E)-\log\det X\approx\operatorname{tr}(X^{-1}E)=\sum_{ij}(X^{-\top})_{ij}E_{ij}\quad\Longrightarrow\quad\nabla_X\log\det X=X^{-\top}.')
        + '<p><b>Inversa.</b> Derivando ' + f(r'XX^{-1}=I') + ': ' + f(r'dX\,X^{-1}+X\,d(X^{-1})=0') + ', así que ' + f(r'd(X^{-1})=-X^{-1}\,dX\,X^{-1}') + '. Con eso, ' + f(r'd\operatorname{tr}(X^{-1}A)=-\operatorname{tr}(X^{-1}dX\,X^{-1}A)') + ', que da la última fila de la tabla.</p>')
    + deriv('Aplicación: el EMV de la covarianza gaussiana', '<p>Con datos centrados ' + f(r'x_1,\dots,x_n') + ' y ' + f(r'S=\frac1n\sum_ix_ix_i^\top') + ', la log-verosimilitud de ' + f(r'\mathcal N(0,\Sigma)') + ' es, salvo constantes,</p>'
        + F(r'\ell(\Sigma)=-\frac n2\log\det\Sigma-\frac12\sum_ix_i^\top\Sigma^{-1}x_i=-\frac n2\Big[\log\det\Sigma+\operatorname{tr}(\Sigma^{-1}S)\Big],')
        + '<p>usando ' + f(r'x^\top\Sigma^{-1}x=\operatorname{tr}(\Sigma^{-1}xx^\top)') + '. Con las reglas (y ' + f(r'\Sigma') + ' simétrica): ' + f(r'\nabla_\Sigma\ell=-\frac n2\big[\Sigma^{-1}-\Sigma^{-1}S\Sigma^{-1}\big]') + '. Igualando a cero, ' + f(r'\hat\Sigma=S') + ': la covarianza muestral dividiendo por ' + f('n') + '.</p>')
    + ojo('Las convenciones cambian entre libros: algunos escriben el gradiente respecto de una matriz como la matriz de derivadas (lo que usamos aquí, con la misma forma que ' + f('X') + ') y otros como su transpuesta. Cuando dudes, comprueba con diferencias finitas en un caso chico, como en los ejercicios.'),
    Ej('<p>Jacobiano numérico del cambio a coordenadas polares ' + f(r'F(r,\theta)=(r\cos\theta,\ r\sin\theta)') + ' en ' + f(r'(r,\theta)=(2,\ \pi/6)') + ', con diferencias centradas (' + f(r'h=10^{-6}') + '). Guarda las 4 entradas (por filas) y el determinante, que debería ser ' + f('r') + '.</p>',
       """def F(v):
    r, th = v
    return np.array([r * np.cos(th), r * np.sin(th)])
x0, h = np.array([2.0, np.pi / 6]), 1e-6
J = np.zeros((2, 2))
for j in range(2):
    e = np.zeros(2); e[j] = h
    J[:, j] = ...                          # columna j: derivada de F respecto de la variable j
resultado = np.concatenate([J.ravel(), [np.linalg.det(J)]])""",
       """def F(v):
    r, th = v
    return np.array([r * np.cos(th), r * np.sin(th)])
x0, h = np.array([2.0, np.pi / 6]), 1e-6
J = np.zeros((2, 2))
for j in range(2):
    e = np.zeros(2); e[j] = h
    J[:, j] = (F(x0 + e) - F(x0 - e)) / (2 * h)
resultado = np.concatenate([J.ravel(), [np.linalg.det(J)]])""",
       '(F(x0 + e) − F(x0 − e)) / (2h) es la columna j.', orden=True, rt=1e-5),
    Ej('<p>La función ' + f(r'f(x,y)=x^4+y^4-4xy') + ' tiene puntos críticos en ' + f('(0,0)') + ', ' + f('(1,1)') + ' y ' + f('(-1,-1)') + '. Calcula su hessiano exacto en cada uno y clasifícalos con sus valores propios. '
       'Guarda una lista con ' + c("'minimo'") + ', ' + c("'maximo'") + ' o ' + c("'silla'") + ' para cada punto, en ese orden, seguida de los dos valores propios del hessiano en ' + f('(1,1)') + '.</p>',
       """def hess(x, y):
    return np.array([[12 * x ** 2, -4], [-4, 12 * y ** 2]])
def clasificar(H):
    lam = np.linalg.eigvalsh(H)
    ...
resultado = [clasificar(hess(*p)) for p in [(0, 0), (1, 1), (-1, -1)]] + list(np.linalg.eigvalsh(hess(1, 1)))""",
       """def hess(x, y):
    return np.array([[12 * x ** 2, -4], [-4, 12 * y ** 2]])
def clasificar(H):
    lam = np.linalg.eigvalsh(H)
    if lam.min() > 0: return 'minimo'
    if lam.max() < 0: return 'maximo'
    return 'silla'
resultado = [clasificar(hess(*p)) for p in [(0, 0), (1, 1), (-1, -1)]] + list(np.linalg.eigvalsh(hess(1, 1)))""",
       'Todos positivos: mínimo; todos negativos: máximo; si no: silla.', orden=True),
    Ej('<p>Comprueba que el error de Taylor de segundo orden es cúbico: para ' + f(r'f(x,y)=e^x\sin y') + ' en ' + f('(0,\\ 0{,}5)') + ' y la dirección ' + f(r'u=(1,1)/\sqrt2') + ', calcula el error de la aproximación con ' + f('h=0{,}1') + ' y con ' + f('h=0{,}05') + '. '
       'Si es ' + f('O(h^3)') + ', su cociente debería acercarse a 8. Guarda ' + c('[error(0,1), error(0,05), cociente]') + '.</p>',
       """f = lambda v: np.exp(v[0]) * np.sin(v[1])
x0 = np.array([0.0, 0.5]); u = np.array([1.0, 1.0]) / np.sqrt(2)
ex, s, co = np.exp(x0[0]), np.sin(x0[1]), np.cos(x0[1])
g = np.array([ex * s, ex * co])                       # gradiente exacto
H = np.array([[ex * s, ex * co], [ex * co, -ex * s]])  # hessiano exacto
def error(h):
    d = h * u
    taylor = ...
    return abs(f(x0 + d) - taylor)
resultado = [error(0.1), error(0.05), error(0.1) / error(0.05)]""",
       """f = lambda v: np.exp(v[0]) * np.sin(v[1])
x0 = np.array([0.0, 0.5]); u = np.array([1.0, 1.0]) / np.sqrt(2)
ex, s, co = np.exp(x0[0]), np.sin(x0[1]), np.cos(x0[1])
g = np.array([ex * s, ex * co])                       # gradiente exacto
H = np.array([[ex * s, ex * co], [ex * co, -ex * s]])  # hessiano exacto
def error(h):
    d = h * u
    taylor = f(x0) + g @ d + 0.5 * d @ H @ d
    return abs(f(x0 + d) - taylor)
resultado = [error(0.1), error(0.05), error(0.1) / error(0.05)]""",
       'taylor = f(x0) + g @ d + 0.5 * d @ H @ d', orden=True),
    Ej('<p>Verifica numéricamente el gradiente de ' + f(r'\ell(\Sigma)=-\frac n2[\log\det\Sigma+\operatorname{tr}(\Sigma^{-1}S)]') + ' con ' + c('[nem, paes_lec]') + ' centrados: en ' + f(r'\Sigma_0=\mathrm{diag}(10^4,10^4)') + ' compara la fórmula con diferencias centradas (perturbando cada entrada por separado, ' + f(r'h=10^{-2}') + '), '
       'y evalúa la fórmula en ' + f(r'\Sigma=S') + '. Guarda ' + c('[máx |fórmula − numérico| / máx |fórmula|, máx |gradiente en S|]') + '.</p>',
       EST + """Xc = df[['nem', 'paes_lec']].to_numpy(float); Xc = Xc - Xc.mean(0)
n = len(Xc); S = Xc.T @ Xc / n
ell = lambda Sig: -n / 2 * (np.log(np.linalg.det(Sig)) + np.trace(np.linalg.solve(Sig, S)))
def grad(Sig):
    Si = np.linalg.inv(Sig)
    return ...
S0, h = np.diag([1e4, 1e4]), 1e-2
num = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        E = np.zeros((2, 2)); E[i, j] = h
        num[i, j] = (ell(S0 + E) - ell(S0 - E)) / (2 * h)
resultado = [np.abs(grad(S0) - num).max() / np.abs(grad(S0)).max(), np.abs(grad(S)).max()]""",
       EST + """Xc = df[['nem', 'paes_lec']].to_numpy(float); Xc = Xc - Xc.mean(0)
n = len(Xc); S = Xc.T @ Xc / n
ell = lambda Sig: -n / 2 * (np.log(np.linalg.det(Sig)) + np.trace(np.linalg.solve(Sig, S)))
def grad(Sig):
    Si = np.linalg.inv(Sig)
    return -n / 2 * (Si - Si @ S @ Si)
S0, h = np.diag([1e4, 1e4]), 1e-2
num = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        E = np.zeros((2, 2)); E[i, j] = h
        num[i, j] = (ell(S0 + E) - ell(S0 - E)) / (2 * h)
resultado = [np.abs(grad(S0) - num).max() / np.abs(grad(S0)).max(), np.abs(grad(S)).max()]""",
       'grad = −n/2 (Σ⁻¹ − Σ⁻¹ S Σ⁻¹). Perturbar una sola entrada (sin simetrizar) es justo lo que mide la regla de la tabla.', orden=True, rt=-1e-4),
    propuestos([
        ('Calcula el gradiente y el hessiano de ' + f(r'f(\beta)=\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert^2') + ' y deduce la solución de ridge.',
         f(r'\nabla f=-2X^\top(y-X\beta)+2\lambda\beta') + ', ' + f(r'\nabla^2f=2(X^\top X+\lambda I)') + ', definida positiva si ' + f(r'\lambda>0') + ': mínimo único en ' + f(r'\hat\beta=(X^\top X+\lambda I)^{-1}X^\top y') + '.'),
        ('Con ' + f(r'\sigma(z)=1/(1+e^{-z})') + ' y ' + f(r'L(w)=-\sum_i[y_i\log\sigma(x_i^\top w)+(1-y_i)\log(1-\sigma(x_i^\top w))]') + ', usa la regla de la cadena para mostrar que ' + f(r'\nabla L=X^\top(\sigma(Xw)-y)') + ' y calcula el hessiano.',
         'Con ' + f(r'\sigma^\prime=\sigma(1-\sigma)') + ': ' + f(r'\partial_z[-y\log\sigma-(1-y)\log(1-\sigma)]=-y(1-\sigma)+(1-y)\sigma=\sigma-y') + '. Por la cadena con ' + f(r'z_i=x_i^\top w') + ', ' + f(r'\nabla L=\sum_i(\sigma_i-y_i)x_i') + '. Hessiano: ' + f(r'X^\top DX') + ' con ' + f(r'D=\mathrm{diag}(\sigma_i(1-\sigma_i))') + ', semidefinido positivo: la pérdida es convexa.'),
        ('Muestra que ' + f(r'\nabla_X\operatorname{tr}(X^\top AX)=(A+A^\top)X') + '.',
         f(r'\operatorname{tr}(X^\top AX)=\sum_{k}x_k^\top Ax_k') + ' sobre las columnas ' + f('x_k') + ' de ' + f('X') + '. Cada sumando es una forma cuadrática en ' + f('x_k') + ', con gradiente ' + f(r'(A+A^\top)x_k') + '. Juntando columnas: ' + f(r'(A+A^\top)X') + '.'),
    ]),
    check([
        ('¿En qué dirección crece más rápido una función?', 'En la del gradiente; perpendicular a él, la función no cambia a primer orden.'),
        ('¿Cómo se clasifica un punto crítico?', 'Por los valores propios del hessiano: todos positivos mínimo, todos negativos máximo, mixtos silla.'),
        ('¿Por qué retropropagación multiplica jacobianos desde la pérdida hacia atrás?', 'Porque con salida escalar se mantiene un vector fila y el costo es mucho menor que formar jacobianos intermedios completos.'),
    ]),
])

# ============================================================ variables aleatorias y esperanza condicional
l_va = Lec('variables-aleatorias', 'Variables aleatorias, esperanza condicional y esperanza total',
           'Esperanza y varianza de sumas, cambio de variable, la esperanza condicional como mejor predicción y las leyes de esperanza y varianza totales', 'Intermedio', [
    ideas('La esperanza es lineal siempre; la varianza de una suma necesita las covarianzas: ' + f(r'\mathrm{Var}(X+Y)=\mathrm{Var}X+\mathrm{Var}Y+2\,\mathrm{Cov}(X,Y)') + '.',
          f(r'\mathbb E[Y\mid X]') + ' es una <b>función de X</b>: el promedio de ' + f('Y') + ' entre los casos con ese valor de ' + f('X') + '. Es la mejor predicción de ' + f('Y') + ' con ' + f('X') + ' en error cuadrático.',
          '<b>Esperanza total</b>: ' + f(r'\mathbb E[Y]=\mathbb E[\mathbb E[Y\mid X]]') + '. <b>Varianza total</b>: la varianza es la variación dentro de los grupos más la variación entre los promedios de los grupos.'),
    '<h3>Lo básico, con precisión</h3><p>Una variable aleatoria discreta tiene una función de probabilidad ' + f(r'p(x)=P(X=x)') + '; una continua, una densidad ' + f('f(x)') + ' con ' + f(r'P(a\le X\le b)=\int_a^bf') + '. En ambos casos la distribución acumulada es ' + f(r'F(x)=P(X\le x)') + '. '
    'Para una función ' + f('g') + ', ' + f(r'\mathbb E[g(X)]=\sum_xg(x)p(x)') + ' o ' + f(r'\int g(x)f(x)\,dx') + ' (no hace falta conocer la distribución de ' + f('g(X)') + ').</p>'
    + formula('Momentos de combinaciones lineales', r'\mathbb E[a^\top X+b]=a^\top\mu,\qquad \mathrm{Var}(a^\top X)=a^\top\Sigma a,\qquad |\mathrm{Cov}(X,Y)|\le\sqrt{\mathrm{Var}X\,\mathrm{Var}Y}',
              'La última es Cauchy–Schwarz: por eso la correlación está entre −1 y 1.')
    + formula('Cambio de variable (g creciente o decreciente, derivable)', r'Y=g(X)\quad\Longrightarrow\quad f_Y(y)=f_X\big(g^{-1}(y)\big)\,\Big|\frac{d}{dy}g^{-1}(y)\Big|',
              'Sale de derivar F_Y(y) = P(g(X) ≤ y) = F_X(g⁻¹(y)) si g es creciente. El factor |·| corrige cuánto se estira o se comprime el eje.')
    + '<p>Un caso que se usa todo el tiempo: si ' + f(r'U\sim\mathrm{Unif}(0,1)') + ' y ' + f('F') + ' es una acumulada invertible, ' + f(r'F^{-1}(U)') + ' tiene distribución ' + f('F') + ' (porque ' + f(r'P(F^{-1}(U)\le x)=P(U\le F(x))=F(x)') + '). Es el <b>método de la transformada inversa</b> para simular.</p>'
    + '<h3>Esperanza condicional</h3>'
    + deriv('Esperanza total y varianza total', '<p>En el caso discreto, ' + f(r'\mathbb E[Y\mid X=x]=\sum_yy\,P(Y=y\mid X=x)') + '. Promediando sobre ' + f('X') + ':</p>'
        + F(r'\mathbb E\big[\mathbb E[Y\mid X]\big]=\sum_xP(X=x)\sum_yy\,\frac{P(X=x,Y=y)}{P(X=x)}=\sum_y y\sum_xP(X=x,Y=y)=\mathbb E[Y].')
        + '<p>Para la varianza, escribe ' + f(r'Y-\mathbb EY=\big(Y-\mathbb E[Y\mid X]\big)+\big(\mathbb E[Y\mid X]-\mathbb EY\big)') + ', eleva al cuadrado y toma esperanza. El término cruzado se anula: condicionando en ' + f('X') + ', el segundo paréntesis es constante y el primero tiene media cero. Queda</p>'
        + F(r'\mathrm{Var}(Y)=\underbrace{\mathbb E\big[\mathrm{Var}(Y\mid X)\big]}_{\text{dentro de los grupos}}+\underbrace{\mathrm{Var}\big(\mathbb E[Y\mid X]\big)}_{\text{entre los grupos}}.')
        + '<p>Es la descomposición del ANOVA y de la ' + f('R^2') + ': la parte "entre" es la que ' + f('X') + ' puede explicar.</p>')
    + deriv('La esperanza condicional es la mejor predicción', '<p>Para cualquier función ' + f('g') + ', con ' + f(r'm(X)=\mathbb E[Y\mid X]') + ':</p>'
        + F(r'\mathbb E\big[(Y-g(X))^2\big]=\mathbb E\big[(Y-m(X))^2\big]+\mathbb E\big[(m(X)-g(X))^2\big]+2\,\mathbb E\big[(Y-m(X))(m(X)-g(X))\big].')
        + '<p>El último término es cero por el mismo argumento (condicionando en ' + f('X') + ', ' + f('m(X)-g(X)') + ' es constante y ' + f('Y-m(X)') + ' tiene media cero). Así el error es mínimo con ' + f('g=m') + '. '
          'Toda la regresión y el aprendizaje supervisado con error cuadrático intentan estimar ' + f(r'\mathbb E[Y\mid X]') + '; una regresión lineal es la mejor aproximación <i>lineal</i> a ella.</p>')
    + ojo('Que ' + f(r'\mathbb E[Y\mid X]') + ' sea constante (no dependa de ' + f('X') + ') no implica independencia: la varianza o la forma de ' + f('Y') + ' pueden cambiar con ' + f('X') + '. Y correlación cero solo descarta relación <i>lineal</i>: si ' + f(r'X\sim\mathcal N(0,1)') + ' e ' + f('Y=X^2') + ', la correlación es 0 y ' + f('Y') + ' está determinada por ' + f('X') + '.'),
    Ej('<p>Con ' + f('Y') + ' = ' + c('paes_lec') + ' y ' + f('X') + ' = ' + c('quintil') + ', comprueba las leyes totales con las distribuciones empíricas (varianzas con ' + c('ddof=0') + '). '
       'Guarda ' + c('[E[Y], E[E[Y|X]], Var(Y), E[Var(Y|X)], Var(E[Y|X])]') + '.</p>',
       EST + """y = df['paes_lec']
g = df.groupby('quintil')['paes_lec']
p = g.size() / len(df)                     # P(X = x)
media_total = ...                          # Σ P(X = x) E[Y | X = x]
dentro = ...                               # Σ P(X = x) Var(Y | X = x)
entre = (p * (g.mean() - y.mean()) ** 2).sum()
resultado = [y.mean(), media_total, y.var(ddof=0), dentro, entre]""",
       EST + """y = df['paes_lec']
g = df.groupby('quintil')['paes_lec']
p = g.size() / len(df)                     # P(X = x)
media_total = (p * g.mean()).sum()         # Σ P(X = x) E[Y | X = x]
dentro = (p * g.var(ddof=0)).sum()         # Σ P(X = x) Var(Y | X = x)
entre = (p * (g.mean() - y.mean()) ** 2).sum()
resultado = [y.mean(), media_total, y.var(ddof=0), dentro, entre]""",
       '(p * g.mean()).sum() y (p * g.var(ddof=0)).sum().', orden=True),
    '<p>La varianza "entre" es apenas el 12 % del total: el quintil explica poco de la dispersión del puntaje de lectura, aunque los promedios por quintil sean distintos.</p>',
    Ej('<p>La mejor predicción. Compara el error cuadrático medio de predecir ' + c('paes_lec') + ' con (a) la media global, (b) una recta en ' + c('quintil') + ' (' + c('np.polyfit') + ') y (c) la media de cada quintil. Guarda los tres, en ese orden.</p>',
       EST + """y, x = df['paes_lec'], df['quintil']
ecm = lambda pred: ((y - pred) ** 2).mean()
recta = np.poly1d(np.polyfit(x, y, 1))
condicional = ...                          # la media del quintil de cada estudiante
resultado = [ecm(y.mean()), ecm(recta(x)), ecm(condicional)]""",
       EST + """y, x = df['paes_lec'], df['quintil']
ecm = lambda pred: ((y - pred) ** 2).mean()
recta = np.poly1d(np.polyfit(x, y, 1))
condicional = df.groupby('quintil')['paes_lec'].transform('mean')   # la media del quintil de cada estudiante
resultado = [ecm(y.mean()), ecm(recta(x)), ecm(condicional)]""",
       "df.groupby('quintil')['paes_lec'].transform('mean') pone a cada fila la media de su grupo.", orden=True),
    '<p>La media condicional gana (aquí, en los mismos datos con que se calcula; con un modelo con muchos grupos habría que medirlo en datos nuevos). Su error, 8.053, es exactamente la varianza "dentro" del ejercicio anterior.</p>',
    Ej('<p>Transformada inversa: si ' + f(r'U\sim\mathrm{Unif}(0,1)') + ', ' + f(r'Y=-\ln(1-U)/\lambda') + ' es exponencial de tasa ' + f(r'\lambda') + '. Simula 200.000 valores con ' + f(r'\lambda=2') + ' (' + c('rng = np.random.default_rng(0)') + ') y guarda '
       + c('[media, varianza, P(Y > 1)]') + ', que deberían acercarse a ' + f(r'1/\lambda') + ', ' + f(r'1/\lambda^2') + ' y ' + f(r'e^{-\lambda}') + '.</p>',
       "rng = np.random.default_rng(0)\nlam = 2.0\nU = rng.random(200_000)\nY = ...\nresultado = [Y.mean(), Y.var(), (Y > 1).mean()]",
       "rng = np.random.default_rng(0)\nlam = 2.0\nU = rng.random(200_000)\nY = -np.log(1 - U) / lam\nresultado = [Y.mean(), Y.var(), (Y > 1).mean()]",
       'Y = −log(1 − U)/λ: es F⁻¹(U) con F(y) = 1 − e^{−λy}.', orden=True, rt=0.02),
    propuestos([
        ('Deriva la densidad de ' + f('Y=X^2') + ' cuando ' + f(r'X\sim\mathrm{Unif}(0,1)') + ', y calcula ' + f(r'\mathbb E[Y]') + ' de dos maneras.',
         f(r'F_Y(y)=P(X\le\sqrt y)=\sqrt y') + ' en ' + f('[0,1]') + ', así que ' + f(r'f_Y(y)=\frac{1}{2\sqrt y}') + '. ' + f(r'\mathbb E[Y]=\int_0^1y\frac{1}{2\sqrt y}dy=\frac13') + ', igual que ' + f(r'\mathbb E[X^2]=\int_0^1x^2dx=\frac13') + '.'),
        ('Un número de clientes ' + f(r'N\sim\mathrm{Poisson}(\lambda)') + ' compra cada uno un monto ' + f('X_i') + ' independiente con media ' + f(r'\mu') + ' y varianza ' + f(r'\sigma^2') + '. Calcula la media y la varianza del total ' + f(r'T=\sum_{i=1}^NX_i') + '.',
         'Condicionando en ' + f('N') + ': ' + f(r'\mathbb E[T\mid N]=N\mu') + ' y ' + f(r'\mathrm{Var}(T\mid N)=N\sigma^2') + '. Esperanza total: ' + f(r'\mathbb E T=\lambda\mu') + '. Varianza total: ' + f(r'\mathbb E[N\sigma^2]+\mathrm{Var}(N\mu)=\lambda\sigma^2+\lambda\mu^2=\lambda(\sigma^2+\mu^2)') + '.'),
        ('Muestra que ' + f(r'\mathrm{Cov}(X,\ Y-\mathbb E[Y\mid X])=0') + '. ¿Qué dice esto de los residuos de la mejor predicción?',
         f(r'\mathbb E[X(Y-m(X))]=\mathbb E\big[X\,\mathbb E[Y-m(X)\mid X]\big]=0') + ' y ' + f(r'\mathbb E[Y-m(X)]=0') + '. El error de la mejor predicción no está correlacionado con ninguna función de ' + f('X') + ': no queda nada lineal (ni no lineal) en ' + f('X') + ' que explotar.'),
    ]),
    check([
        ('¿Qué es E[Y | X]?', 'Una función de X: el promedio de Y para cada valor de X; la mejor predicción de Y en error cuadrático.'),
        ('¿Cómo se descompone la varianza de Y según X?', 'Varianza dentro de los grupos (promedio de Var(Y|X)) más varianza de los promedios de cada grupo.'),
        ('¿Correlación cero implica independencia?', 'No: solo descarta relación lineal (Y = X² con X simétrica tiene correlación cero).'),
    ]),
])

# ============================================================ desigualdades y teoremas límite
l_lim = Lec('limites', 'Desigualdades y teoremas límite: de la muestra a la población',
            'Markov, Chebyshev, Hoeffding y Chernoff, la ley de los grandes números con su demostración, el teorema central del límite y cuántos datos hacen falta', 'Intermedio', [
    ideas('Las <b>desigualdades</b> acotan la probabilidad de alejarse de la media sin conocer la distribución: Markov usa la media, Chebyshev la varianza y Hoeffding que la variable es acotada.',
          'La <b>ley de los grandes números</b> dice que el promedio se acerca a la media; con Chebyshev se demuestra en dos líneas y además da una tasa.',
          'El <b>teorema central del límite</b> dice cómo se distribuye el error del promedio: aproximadamente normal con desviación ' + f(r'\sigma/\sqrt n') + '. Es una aproximación, no una cota, y puede ser mala con pocas observaciones y distribuciones asimétricas.'),
    deriv('Markov y Chebyshev', '<p><b>Markov.</b> Si ' + f(r'X\ge0') + ' y ' + f('a>0') + ', como ' + f(r'X\ge a\,\mathbf 1[X\ge a]') + ', tomando esperanza: ' + f(r'\mathbb E X\ge a\,P(X\ge a)') + ', es decir</p>'
        + F(r'P(X\ge a)\le\frac{\mathbb E X}{a}.')
        + '<p><b>Chebyshev.</b> Aplica Markov a ' + f(r'(X-\mu)^2\ge0') + ' con ' + f('a=t^2') + ':</p>'
        + F(r'P(|X-\mu|\ge t)=P\big((X-\mu)^2\ge t^2\big)\le\frac{\sigma^2}{t^2}.'))
    + deriv('Ley débil de los grandes números', '<p>Con ' + f(r'X_1,\dots,X_n') + ' independientes, de media ' + f(r'\mu') + ' y varianza ' + f(r'\sigma^2') + ', el promedio tiene ' + f(r'\mathbb E\bar X=\mu') + ' y ' + f(r'\mathrm{Var}\bar X=\sigma^2/n') + ' (las covarianzas son cero). Por Chebyshev:</p>'
        + F(r'P\big(|\bar X_n-\mu|\ge\varepsilon\big)\le\frac{\sigma^2}{n\varepsilon^2}\ \xrightarrow{n\to\infty}\ 0.')
        + '<p>Esto es que ' + f(r'\bar X_n') + ' es un estimador <b>consistente</b> de ' + f(r'\mu') + '. La versión fuerte (convergencia casi segura, de Kolmogorov) necesita solo que la media exista, pero su demostración es más larga. '
          'Sesgo, varianza, error cuadrático y consistencia de estimadores en general se tratan en <a href="../estadistica/#estimadores">estadística</a>.</p>')
    + deriv('El método de Chernoff y la desigualdad de Hoeffding', '<p>Para cualquier ' + f('s>0') + ', Markov aplicado a ' + f(r'e^{sX}') + ' da ' + f(r'P(X\ge t)\le e^{-st}\,\mathbb E[e^{sX}]') + ', y se elige el ' + f('s') + ' que minimiza la cota. '
        'Con sumas de independientes la esperanza se factoriza: ' + f(r'\mathbb E e^{s\sum X_i}=\prod\mathbb E e^{sX_i}') + '. Si cada ' + f(r'X_i\in[a,b]') + ', el lema de Hoeffding acota ' + f(r'\mathbb E e^{s(X_i-\mu)}\le e^{s^2(b-a)^2/8}') + ', y optimizando en ' + f('s') + ':</p>'
        + F(r'P\big(|\bar X_n-\mu|\ge\varepsilon\big)\le 2\exp\Big(-\frac{2n\varepsilon^2}{(b-a)^2}\Big).')
        + '<p>La cota cae <b>exponencialmente</b> en ' + f('n') + ', no como ' + f('1/n') + ': para estar a ' + f(r'\varepsilon') + ' con probabilidad ' + f(r'1-\delta') + ' bastan ' + f(r'n\ge\frac{(b-a)^2\ln(2/\delta)}{2\varepsilon^2}') + '. Es la base de muchas garantías de aprendizaje.</p>')
    + formula('Teorema central del límite (Lindeberg–Lévy)', r'\frac{\sqrt n\,(\bar X_n-\mu)}{\sigma}\ \xrightarrow{d}\ \mathcal N(0,1)',
              'Para X_i independientes e idénticamente distribuidas con varianza finita. El error de la aproximación es del orden de 1/√n, con una constante proporcional al tercer momento absoluto estandarizado, que crece con la asimetría y el peso de las colas (teorema de Berry–Esseen).')
    + ojo('El TCL es un resultado sobre el <b>promedio</b>, no sobre los datos: con 10.000 observaciones los datos siguen teniendo su forma original. Y "con ' + f('n\\ge30') + ' ya es normal" es una regla sin fundamento general: con datos muy asimétricos (ingresos, tiempos de espera) las colas del promedio tardan mucho más en parecerse a la normal.'),
    Ej('<p>Con ' + f(r'X_i\sim\mathrm{Bernoulli}(0{,}5)') + ' y ' + f('n=100') + ', calcula ' + f(r'P(|\bar X-0{,}5|\ge0{,}1)') + ' exacta (binomial: ' + f(r'S\le40') + ' o ' + f(r'S\ge60') + '), la cota de Chebyshev, la de Hoeffding y la aproximación del TCL sin corrección de continuidad. '
       'Guarda ' + c('[exacta, chebyshev, hoeffding, tcl]') + '.</p>',
       """from scipy import stats
n, p, eps = 100, 0.5, 0.1
exacta = stats.binom.cdf(40, n, p) + stats.binom.sf(59, n, p)     # sf(59) = P(S >= 60)
cheb = ...
hoeff = ...
tcl = 2 * stats.norm.sf(eps / np.sqrt(p * (1 - p) / n))
resultado = [exacta, cheb, hoeff, tcl]""",
       """from scipy import stats
n, p, eps = 100, 0.5, 0.1
exacta = stats.binom.cdf(40, n, p) + stats.binom.sf(59, n, p)     # sf(59) = P(S >= 60)
cheb = p * (1 - p) / (n * eps ** 2)
hoeff = 2 * np.exp(-2 * n * eps ** 2)
tcl = 2 * stats.norm.sf(eps / np.sqrt(p * (1 - p) / n))
resultado = [exacta, cheb, hoeff, tcl]""",
       'Chebyshev: σ²/(nε²) con σ² = p(1 − p). Hoeffding con b − a = 1: 2·exp(−2nε²).', orden=True, pkgs='scipy'),
    '<p>Las cotas valen para <i>cualquier</i> distribución con esas características, y lo pagan: exceden la probabilidad real (0,057) entre cuatro y cinco veces. El TCL aproxima mucho mejor, pero no garantiza nada.</p>',
    Ej('<p>¿Cuántos datos necesitas para estimar una proporción a menos de 2 puntos porcentuales con probabilidad 95 %? Calcula ' + f('n') + ' con Hoeffding y con el TCL en el peor caso (' + f('p=0{,}5') + '), ambos redondeados hacia arriba.</p>',
       "eps, delta = 0.02, 0.05\nn_hoeffding = ...\nn_tcl = np.ceil((1.96 * 0.5 / eps) ** 2)\nresultado = [n_hoeffding, n_tcl]",
       "eps, delta = 0.02, 0.05\nn_hoeffding = np.ceil(np.log(2 / delta) / (2 * eps ** 2))\nn_tcl = np.ceil((1.96 * 0.5 / eps) ** 2)\nresultado = [n_hoeffding, n_tcl]",
       'n ≥ ln(2/δ) / (2ε²), con b − a = 1.', orden=True),
    Ej('<p>El TCL con datos asimétricos. Simula 100.000 promedios de ' + f('n') + ' exponenciales de media 1 (' + c('rng = np.random.default_rng(0)') + ', primero ' + f('n=5') + ' y luego ' + f('n=30') + ' con el mismo generador), estandariza con ' + f(r'\sqrt n(\bar X-1)') + ' y mide '
       + f(r'P(Z\le-1{,}645)') + ' y ' + f(r'P(Z\ge1{,}645)') + ', que con una normal serían 0,05 cada una. Guarda ' + c('[izq_5, der_5, izq_30, der_30]') + '.</p>',
       """rng = np.random.default_rng(0)
resultado = []
for n in [5, 30]:
    medias = rng.exponential(1, (100_000, n)).mean(axis=1)
    z = ...
    resultado += [(z <= -1.645).mean(), (z >= 1.645).mean()]""",
       """rng = np.random.default_rng(0)
resultado = []
for n in [5, 30]:
    medias = rng.exponential(1, (100_000, n)).mean(axis=1)
    z = np.sqrt(n) * (medias - 1)
    resultado += [(z <= -1.645).mean(), (z >= 1.645).mean()]""",
       'z = np.sqrt(n) * (medias − 1): la desviación de una exponencial de media 1 también es 1.', orden=True, rt=0.03),
    '<p>Con ' + f('n=30') + ' las colas todavía están desbalanceadas (0,038 y 0,059): un intervalo "al 90 %" basado en la normal fallaría más de un lado que del otro. El bootstrap o una transformación ayudan en estos casos.</p>',
    propuestos([
        ('Un tiempo de respuesta tiene media 200 ms. ¿Qué puedes decir de la fracción de respuestas sobre 1 segundo? ¿Y si además sabes que la desviación estándar es 100 ms?',
         'Markov: a lo más ' + f('200/1000=20\\,\\%') + '. Con la varianza, Chebyshev con ' + f('t=800') + ': ' + f(r'P(|X-200|\ge800)\le100^2/800^2\approx1{,}6\,\%') + '. Más información, cota más fina.'),
        ('Muestra que la cota de Chebyshev es justa: encuentra una variable con media 0 y varianza 1 tal que ' + f(r'P(|X|\ge2)=1/4') + '.',
         'Toma ' + f(r'X=\pm2') + ' con probabilidad ' + f('1/8') + ' cada uno y ' + f('X=0') + ' con ' + f('3/4') + '. Media 0, varianza ' + f(r'2\cdot\tfrac18\cdot4=1') + ', y ' + f(r'P(|X|\ge2)=\tfrac14=\sigma^2/t^2') + '.'),
        ('Un clasificador acierta en 870 de 1.000 casos de prueba independientes. Usa Hoeffding para dar un intervalo con 95 % de confianza para su exactitud verdadera.',
         f(r'\varepsilon=\sqrt{\ln(2/0{,}05)/(2\cdot1000)}=\sqrt{3{,}689/2000}\approx0{,}043') + '. Con probabilidad al menos 95 %, la exactitud está en ' + f(r'0{,}87\pm0{,}043') + '. El intervalo normal sería más angosto (' + f(r'\pm1{,}96\sqrt{0{,}87\cdot0{,}13/1000}\approx\pm0{,}021') + ') pero es aproximado.'),
    ]),
    check([
        ('¿Qué necesita la desigualdad de Hoeffding que no necesita Chebyshev?', 'Que las variables sean independientes y acotadas en un intervalo conocido; a cambio, la cota cae exponencialmente.'),
        ('¿Cómo se demuestra la ley débil de los grandes números?', 'Con Chebyshev: la varianza del promedio es σ²/n y la cota σ²/(nε²) va a cero.'),
        ('¿Qué dice y qué no dice el TCL?', 'Que el promedio estandarizado se acerca a una normal; no dice que los datos sean normales ni da una cota del error.'),
    ]),
])

# ============================================================ gaussiana multivariada
l_gau = Lec('gaussiana-multi', 'La gaussiana multivariada: marginales, condicionales y distancia de Mahalanobis',
            'Densidad, transformaciones afines, la condicional derivada con un truco de no correlación, el complemento de Schur y por qué la regresión es una condicional', 'Avanzado', [
    ideas('Si ' + f(r'X\sim\mathcal N(\mu,\Sigma)') + ', toda combinación lineal ' + f('AX+b') + ' es gaussiana con media ' + f(r'A\mu+b') + ' y covarianza ' + f(r'A\Sigma A^\top') + '. Las marginales salen de quedarse con un bloque de ' + f(r'\mu') + ' y de ' + f(r'\Sigma') + '.',
          'La <b>condicional</b> de un bloque dado el otro también es gaussiana: su media es <b>lineal</b> en lo observado y su covarianza (el complemento de Schur) no depende del valor observado.',
          'La distancia de <b>Mahalanobis</b> ' + f(r'(x-\mu)^\top\Sigma^{-1}(x-\mu)') + ' mide qué tan raro es un punto tomando en cuenta las correlaciones; bajo la gaussiana sigue una ' + f(r'\chi^2_p') + '.'),
    formula('Densidad', r'p(x)=\frac{1}{(2\pi)^{p/2}\det(\Sigma)^{1/2}}\exp\Big(-\frac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big)',
            'Las curvas de nivel son elipses: sus ejes son los vectores propios de Σ y sus semiejes, proporcionales a la raíz de los valores propios.')
    + '<p>En dos variables, con desviaciones ' + f(r'\sigma_1,\sigma_2') + ' y correlación ' + f(r'\rho') + ', ' + f(r'\Sigma=\begin{pmatrix}\sigma_1^2&\rho\sigma_1\sigma_2\\\rho\sigma_1\sigma_2&\sigma_2^2\end{pmatrix}') + '. '
      'Una propiedad exclusiva de la gaussiana: si dos bloques tienen covarianza cero, son <b>independientes</b> (la densidad se factoriza porque ' + f(r'\Sigma^{-1}') + ' queda diagonal por bloques). Para otras distribuciones, covarianza cero no basta.</p>'
    + deriv('La condicional, sin completar cuadrados', '<p>Parte ' + f('X=(X_a,X_b)') + ' con ' + f(r'\mu=(\mu_a,\mu_b)') + ' y ' + f(r'\Sigma=\begin{pmatrix}\Sigma_{aa}&\Sigma_{ab}\\\Sigma_{ba}&\Sigma_{bb}\end{pmatrix}') + '. Define ' + f(r'K=\Sigma_{ab}\Sigma_{bb}^{-1}') + ' y</p>'
        + F(r'Z=X_a-K X_b.\qquad\text{Entonces}\quad \mathrm{Cov}(Z,X_b)=\Sigma_{ab}-K\Sigma_{bb}=0.')
        + '<p>' + f('(Z,X_b)') + ' es una transformación lineal de ' + f('X') + ', así que es conjuntamente gaussiana; con covarianza cero, ' + f('Z') + ' es <b>independiente</b> de ' + f('X_b') + '. Como ' + f('X_a=Z+KX_b') + ', al fijar ' + f('X_b=x_b') + ' la parte ' + f('Z') + ' no se entera:</p>'
        + F(r'X_a\mid X_b=x_b\ \sim\ \mathcal N\Big(\mu_a+\Sigma_{ab}\Sigma_{bb}^{-1}(x_b-\mu_b),\ \ \Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}\Big).')
        + '<p>La media es ' + f(r'\mathbb E Z+Kx_b') + ' y la covarianza es ' + f(r'\mathrm{Cov}(Z)=\Sigma_{aa}-K\Sigma_{ba}-\Sigma_{ab}K^\top+K\Sigma_{bb}K^\top=\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}') + ', el <b>complemento de Schur</b> de ' + f(r'\Sigma_{bb}') + '.</p>')
    + '<p>Tres lecturas: (1) la mejor predicción de ' + f('X_a') + ' dado ' + f('X_b') + ' es lineal, con coeficientes ' + f(r'K=\Sigma_{ab}\Sigma_{bb}^{-1}') + ': son los de la <b>regresión lineal</b> poblacional. '
      '(2) Observar ' + f('X_b') + ' siempre reduce (o deja igual) la varianza, y la reducción no depende del valor observado. '
      '(3) Es la cuenta que hacen el filtro de Kalman, los procesos gaussianos y la imputación de faltantes bajo normalidad.</p>'
    + deriv('Mahalanobis sigue una chi-cuadrado', '<p>Con ' + f(r'\Sigma=LL^\top') + ', ' + f(r'U=L^{-1}(X-\mu)\sim\mathcal N(0,I_p)') + ' y</p>'
        + F(r'(X-\mu)^\top\Sigma^{-1}(X-\mu)=(X-\mu)^\top L^{-\top}L^{-1}(X-\mu)=U^\top U=\sum_{j=1}^pU_j^2\ \sim\ \chi^2_p.')
        + '<p>Así se detectan puntos atípicos multivariados: un estudiante con NEM alto y PAES bajo puede no ser raro en cada variable por separado, pero sí en conjunto.</p>')
    + ojo('Que cada variable por separado sea normal no hace a la conjunta gaussiana multivariada. Y con datos reales la cola suele ser más pesada que la gaussiana: las fracciones sobre el umbral de ' + f(r'\chi^2') + ' son una guía, no una prueba. Además, ' + f(r'\hat\mu') + ' y ' + f(r'\hat\Sigma') + ' se contaminan con los mismos atípicos que quieres encontrar; hay estimadores robustos para eso.'),
    Ej('<p>Con ' + f(r'\Sigma=\begin{pmatrix}4&1{,}5&1\\1{,}5&2&0{,}6\\1&0{,}6&1\end{pmatrix}') + ' y media cero, calcula los coeficientes ' + f(r'K=\Sigma_{ab}\Sigma_{bb}^{-1}') + ' y la varianza condicional de ' + f('X_1') + ' dado ' + f('(X_2,X_3)') + '. '
       'Luego simula 200.000 vectores con Cholesky (' + c('rng = np.random.default_rng(0)') + ') y ajusta una regresión de ' + f('X_1') + ' en ' + f('X_2, X_3') + ' (con intercepto). Guarda ' + c('[K (2), varianza condicional, pendientes de la regresión (2), varianza de los residuos]') + '.</p>',
       """Sigma = np.array([[4, 1.5, 1], [1.5, 2, 0.6], [1, 0.6, 1]])
a, b = [0], [1, 2]
K = ...
var_cond = Sigma[0, 0] - (K @ Sigma[np.ix_(b, a)]).item()
rng = np.random.default_rng(0)
X = rng.normal(size=(200_000, 3)) @ np.linalg.cholesky(Sigma).T
B = np.column_stack([np.ones(len(X)), X[:, 1:]])
coef = np.linalg.lstsq(B, X[:, 0], rcond=None)[0]
res = X[:, 0] - B @ coef
resultado = np.concatenate([K.ravel(), [var_cond], coef[1:], [res.var()]])""",
       """Sigma = np.array([[4, 1.5, 1], [1.5, 2, 0.6], [1, 0.6, 1]])
a, b = [0], [1, 2]
K = Sigma[np.ix_(a, b)] @ np.linalg.inv(Sigma[np.ix_(b, b)])
var_cond = Sigma[0, 0] - (K @ Sigma[np.ix_(b, a)]).item()
rng = np.random.default_rng(0)
X = rng.normal(size=(200_000, 3)) @ np.linalg.cholesky(Sigma).T
B = np.column_stack([np.ones(len(X)), X[:, 1:]])
coef = np.linalg.lstsq(B, X[:, 0], rcond=None)[0]
res = X[:, 0] - B @ coef
resultado = np.concatenate([K.ravel(), [var_cond], coef[1:], [res.var()]])""",
       'K = Sigma[np.ix_(a, b)] @ np.linalg.inv(Sigma[np.ix_(b, b)]).', orden=True, rt=-0.02),
    Ej('<p>Distancia de Mahalanobis en ' + c('[nem, paes_mat, paes_lec]') + ' (sin faltantes; media y covarianza muestrales). Guarda ' + c('[fracción con d² sobre el percentil 95 de χ²₃, ese umbral, promedio de d²]') + '.</p>',
       EST + """from scipy import stats
D = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
mu, C = D.mean(axis=0), np.cov(D.T)
R = D - mu
d2 = ...                                   # (x − μ)ᵀ C⁻¹ (x − μ) para cada fila
umbral = stats.chi2.ppf(0.95, 3)
resultado = [(d2 > umbral).mean(), umbral, d2.mean()]""",
       EST + """from scipy import stats
D = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
mu, C = D.mean(axis=0), np.cov(D.T)
R = D - mu
d2 = np.einsum('ij,jk,ik->i', R, np.linalg.inv(C), R)   # (x − μ)ᵀ C⁻¹ (x − μ) para cada fila
umbral = stats.chi2.ppf(0.95, 3)
resultado = [(d2 > umbral).mean(), umbral, d2.mean()]""",
       "d2 = ((R @ np.linalg.inv(C)) * R).sum(axis=1), o con np.einsum('ij,jk,ik->i', R, Ci, R).", orden=True, pkgs='scipy'),
    '<p>Un 4,4 % supera el umbral del 5 %: los puntajes se parecen bastante a una gaussiana. El promedio de ' + f('d^2') + ' es casi exactamente 3: con la covarianza muestral es siempre ' + f('p(n-1)/n') + ', una identidad algebraica.</p>',
    Ej('<p>La regresión es una condicional. Con la media y covarianza muestrales de ' + c('[nem, paes_mat, paes_lec]') + ', calcula ' + f(r'K=\Sigma_{ab}\Sigma_{bb}^{-1}') + ' para predecir ' + c('paes_mat') + ' con ' + c('[nem, paes_lec]') + ' y compáralo con las pendientes de mínimos cuadrados. Guarda ' + c('[K (2), pendientes MCO (2)]') + '.</p>',
       EST + """D = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
C = np.cov(D.T)
a, b = [1], [0, 2]
K = ...
B = np.column_stack([np.ones(len(D)), D[:, b]])
mco = np.linalg.lstsq(B, D[:, 1], rcond=None)[0]
resultado = np.concatenate([np.ravel(K), mco[1:]])""",
       EST + """D = df[['nem', 'paes_mat', 'paes_lec']].dropna().to_numpy(float)
C = np.cov(D.T)
a, b = [1], [0, 2]
K = C[np.ix_(a, b)] @ np.linalg.inv(C[np.ix_(b, b)])
B = np.column_stack([np.ones(len(D)), D[:, b]])
mco = np.linalg.lstsq(B, D[:, 1], rcond=None)[0]
resultado = np.concatenate([np.ravel(K), mco[1:]])""",
       'Igual que en el primer ejercicio, ahora con la covarianza muestral.', orden=True),
    '<p>Coinciden hasta el último decimal: las pendientes de MCO con intercepto son siempre ' + f(r'\hat\Sigma_{ab}\hat\Sigma_{bb}^{-1}') + ', se suponga normalidad o no. La normalidad agrega que esa recta es además la mejor predicción posible, no solo la mejor lineal.</p>',
    propuestos([
        ('Con ' + f(r'(X,Y)') + ' gaussiana, medias 0, varianzas 1 y correlación ' + f(r'\rho') + ', escribe ' + f(r'Y\mid X=x') + '. ¿Cuánto se reduce la varianza al observar ' + f('X') + '?',
         f(r'Y\mid X=x\sim\mathcal N(\rho x,\ 1-\rho^2)') + '. La varianza baja en una fracción ' + f(r'\rho^2') + ': es la ' + f('R^2') + ' de la regresión. Con ' + f(r'\rho=0{,}5') + ', solo un 25 %.'),
        ('Si ' + f(r'X\sim\mathcal N(\mu,\Sigma)') + ', ¿qué distribución tiene ' + f(r'a^\top X') + '? Úsalo para calcular ' + f(r'P(X_1>X_2)') + ' con ' + f(r'\mu=(1,0)') + ', varianzas 1 y covarianza 0,5.',
         f(r'a^\top X\sim\mathcal N(a^\top\mu,\ a^\top\Sigma a)') + '. Con ' + f('a=(1,-1)') + ': media 1 y varianza ' + f(r'1+1-2\cdot0{,}5=1') + '. ' + f(r'P(X_1-X_2>0)=P(\mathcal N(1,1)>0)=\Phi(1)\approx0{,}841') + '.'),
        ('Verifica la fórmula de la inversa por bloques: el bloque ' + f('(a,a)') + ' de ' + f(r'\Sigma^{-1}') + ' es ' + f(r'(\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba})^{-1}') + '. ¿Qué interpretación tiene?',
         'Multiplicando ' + f(r'\Sigma') + ' por la matriz candidata por bloques se obtiene la identidad (es la eliminación gaussiana por bloques). Interpretación: la precisión (inversa de la varianza) de ' + f('X_a') + ' en ' + f(r'\Sigma^{-1}') + ' es la de su condicional dado ' + f('X_b') + '. Un cero en ' + f(r'\Sigma^{-1}') + ' significa independencia condicional: es la base de los modelos gráficos gaussianos.'),
    ]),
    check([
        ('¿Qué distribución tiene X_a dado X_b en una gaussiana?', 'Gaussiana, con media lineal en x_b y covarianza igual al complemento de Schur, que no depende de x_b.'),
        ('¿Por qué en la gaussiana covarianza cero implica independencia?', 'Porque la densidad conjunta se factoriza en el producto de las marginales.'),
        ('¿Qué distribución tiene la distancia de Mahalanobis al cuadrado?', 'Chi-cuadrado con p grados de libertad, si los datos son gaussianos y se usan μ y Σ verdaderos.'),
    ]),
])

# ============================================================ convexidad y descenso de gradiente
LOGIT = EST + """X = np.column_stack([np.ones(len(df)), df[['nem', 'paes_lec', 'asistencia']].to_numpy(float) / 100])
y = df['postula'].to_numpy(float); n = len(y)
sig = lambda z: 1 / (1 + np.exp(-z))
perdida = lambda w: np.mean(np.logaddexp(0, X @ w) - y * (X @ w))     # log-pérdida promedio
grad = lambda w: X.T @ (sig(X @ w) - y) / n
"""
l_des = Lec('convexidad-descenso', 'Convexidad y descenso de gradiente: cuándo y qué tan rápido converge',
            'Funciones convexas, L-suaves y fuertemente convexas, el lema del descenso, el paso 1/L, tasas de convergencia y el método de Newton', 'Avanzado', [
    ideas('En una función <b>convexa</b> todo punto con gradiente cero es un mínimo global. Por eso la regresión lineal, la logística y las SVM se pueden optimizar sin miedo a mínimos locales.',
          'Si el gradiente es <b>L-Lipschitz</b> (la curvatura está acotada por ' + f('L') + '), el descenso con paso ' + f(r'\eta=1/L') + ' baja la función en cada paso. Con convexidad fuerte ' + f(r'\mu') + ', el error cae como ' + f(r'(1-\mu/L)^k') + ': el número de condición ' + f(r'\kappa=L/\mu') + ' manda.',
          '<b>Newton</b> usa la curvatura: converge en muy pocas iteraciones y no le importa la escala de las variables, pero cada paso resuelve un sistema de ' + f(r'p\times p') + '.'),
    '<h3>Convexidad</h3><p>' + f('f') + ' es convexa si ' + f(r'f(\theta x+(1-\theta)y)\le\theta f(x)+(1-\theta)f(y)') + ' para ' + f(r'\theta\in[0,1]') + ': la cuerda queda sobre el gráfico. Para funciones derivables hay dos caracterizaciones equivalentes:</p>'
    + F(r'f(y)\ \ge\ f(x)+\nabla f(x)^\top(y-x)\quad\text{(primer orden)},\qquad \nabla^2f(x)\succeq0\quad\text{(segundo orden)}.')
    + '<p>La de primer orden dice que el plano tangente queda <b>bajo</b> la función. Si ' + f(r'\nabla f(x^*)=0') + ', queda ' + f(r'f(y)\ge f(x^*)') + ' para todo ' + f('y') + ': un punto estacionario es un mínimo global. '
      'Sumas con pesos positivos, máximos y composiciones con funciones afines de funciones convexas son convexas; así se reconoce la convexidad de casi todas las pérdidas del sitio.</p>'
    + tabla(['propiedad', 'definición', 'para funciones C²'], [
        ['L-suave', f(r'\lVert\nabla f(x)-\nabla f(y)\rVert\le L\lVert x-y\rVert'), 'valores propios del hessiano ' + f(r'\le L')],
        [f(r'\mu') + '-fuertemente convexa', f(r'f(y)\ge f(x)+\nabla f(x)^\top(y-x)+\tfrac\mu2\lVert y-x\rVert^2'), 'valores propios del hessiano ' + f(r'\ge\mu>0')]])
    + deriv('El lema del descenso y el paso 1/L', '<p>Si ' + f('f') + ' es L-suave, integrando el gradiente sobre el segmento de ' + f('x') + ' a ' + f('y') + ':</p>'
        + F(r'f(y)=f(x)+\int_0^1\nabla f(x+t(y-x))^\top(y-x)\,dt\ \le\ f(x)+\nabla f(x)^\top(y-x)+\frac L2\lVert y-x\rVert^2,')
        + '<p>porque ' + f(r'(\nabla f(x+t(y-x))-\nabla f(x))^\top(y-x)\le Lt\lVert y-x\rVert^2') + ' y ' + f(r'\int_0^1t\,dt=\tfrac12') + '. Con ' + f(r'y=x-\eta\nabla f(x)') + ':</p>'
        + F(r'f(x-\eta\nabla f)\ \le\ f(x)-\eta\Big(1-\frac{L\eta}{2}\Big)\lVert\nabla f(x)\rVert^2.')
        + '<p>Baja si ' + f(r'0<\eta<2/L') + ', y la cota es la mejor con ' + f(r'\eta=1/L') + ': ' + f(r'f(x^+)\le f(x)-\frac{1}{2L}\lVert\nabla f(x)\rVert^2') + '. Por eso el paso no puede ser más grande que el inverso de la curvatura máxima.</p>')
    + deriv('Convergencia lineal con convexidad fuerte', '<p>Minimizando en ' + f('y') + ' los dos lados de la definición de convexidad fuerte (el lado derecho es una cuadrática con mínimo en ' + f(r'y=x-\nabla f/\mu') + '):</p>'
        + F(r'f^*\ \ge\ f(x)-\frac{1}{2\mu}\lVert\nabla f(x)\rVert^2\quad\Longleftrightarrow\quad\lVert\nabla f(x)\rVert^2\ge2\mu\,(f(x)-f^*).')
        + '<p>Juntando con el lema del descenso: ' + f(r'f(x^+)-f^*\le f(x)-f^*-\frac{\mu}{L}(f(x)-f^*)') + ', y por inducción</p>'
        + F(r'f(x_k)-f^*\ \le\ \Big(1-\frac{\mu}{L}\Big)^k\big(f(x_0)-f^*\big)=\Big(1-\frac1\kappa\Big)^k\big(f(x_0)-f^*\big).')
        + '<p>Para un error ' + f(r'\varepsilon') + ' hacen falta unas ' + f(r'\kappa\log(1/\varepsilon)') + ' iteraciones. Sin convexidad fuerte (solo convexa y L-suave) la tasa es más lenta: ' + f(r'f(x_k)-f^*\le\frac{L\lVert x_0-x^*\rVert^2}{2k}') + '.</p>')
    + '<h3>El método de Newton</h3><p>En vez de un paso fijo, Newton minimiza el modelo de Taylor de segundo orden: ' + f(r'\min_h f(x)+\nabla f^\top h+\tfrac12h^\top Hh') + ' da</p>'
    + formula('Paso de Newton', r'x^+=x-H(x)^{-1}\nabla f(x)',
              'En una cuadrática llega al mínimo en un paso. Cerca del óptimo, si el hessiano es definido positivo y Lipschitz, la convergencia es cuadrática: los dígitos correctos se duplican en cada iteración.')
    + '<p>Newton es <b>invariante a cambios de escala</b>: si reemplazas ' + f('x') + ' por ' + f('Ax') + ', los pasos se transforman igual y el número de iteraciones no cambia. El descenso de gradiente, en cambio, sufre con variables en escalas distintas porque ' + f(r'\kappa') + ' crece. '
      'El precio: formar y resolver el hessiano cuesta ' + f('O(np^2+p^3)') + ' por paso. Lejos del óptimo se usa con un paso amortiguado (búsqueda lineal). Las variantes estocásticas, momentum y Adam están en <a href="../deep/#optimizadores">la lección de optimizadores</a>.</p>'
    + ojo('El descenso de gradiente con un paso mayor que ' + f('2/L') + ' diverge aunque la función sea convexa; y uno mucho más chico que ' + f('1/L') + ' parece "estancado". Antes de culpar al modelo, estandariza las variables y estima ' + f('L') + '. '
          'En problemas no convexos (redes neuronales) estas garantías no aplican: el gradiente cero puede ser un punto silla.'),
    Ej('<p>Regresión logística de ' + c('postula') + ' en ' + c('[1, nem, paes_lec, asistencia]') + ' (estas tres divididas por 100). Como ' + f(r'\sigma^\prime\le1/4') + ', el hessiano de la log-pérdida promedio es ' + f(r'\frac1nX^\top DX\preceq\frac{1}{4n}X^\top X') + ': su constante de suavidad es ' + f(r'L=\lambda_{\max}(X^\top X)/(4n)') + '. '
       'Corre 200 pasos de descenso con ' + f(r'\eta=1/L') + ' desde cero y guarda ' + c('[L, pérdida inicial, pérdida final, ¿bajó en todos los pasos?]') + '.</p>',
       LOGIT + """L = ...
w = np.zeros(X.shape[1]); hist = [perdida(w)]
for _ in range(200):
    w = ...
    hist.append(perdida(w))
resultado = [L, hist[0], hist[-1], bool(np.all(np.diff(hist) <= 1e-12))]""",
       LOGIT + """L = np.linalg.eigvalsh(X.T @ X).max() / (4 * n)
w = np.zeros(X.shape[1]); hist = [perdida(w)]
for _ in range(200):
    w = w - grad(w) / L
    hist.append(perdida(w))
resultado = [L, hist[0], hist[-1], bool(np.all(np.diff(hist) <= 1e-12))]""",
       'L = eigvalsh(X.T @ X).max() / (4n); el paso es w − grad(w)/L.', orden=True),
    Ej('<p>Ahora Newton en el mismo problema, con hessiano ' + f(r'\frac1nX^\top\mathrm{diag}(p_i(1-p_i))X') + '. Itera hasta que la norma del gradiente baje de ' + f(r'10^{-10}') + ' (a lo más 50 iteraciones). '
       'Guarda ' + c('[iteraciones, pérdida de Newton, pérdida tras 200 pasos de gradiente − pérdida de Newton]') + '.</p>',
       LOGIT + """L = np.linalg.eigvalsh(X.T @ X).max() / (4 * n)
w = np.zeros(X.shape[1])
for _ in range(200):
    w = w - grad(w) / L
wn = np.zeros(X.shape[1])
for it in range(1, 51):
    p = sig(X @ wn)
    H = X.T @ (X * (p * (1 - p))[:, None]) / n
    wn = ...
    if np.linalg.norm(grad(wn)) < 1e-10:
        break
resultado = [it, perdida(wn), perdida(w) - perdida(wn)]""",
       LOGIT + """L = np.linalg.eigvalsh(X.T @ X).max() / (4 * n)
w = np.zeros(X.shape[1])
for _ in range(200):
    w = w - grad(w) / L
wn = np.zeros(X.shape[1])
for it in range(1, 51):
    p = sig(X @ wn)
    H = X.T @ (X * (p * (1 - p))[:, None]) / n
    wn = wn - np.linalg.solve(H, grad(wn))
    if np.linalg.norm(grad(wn)) < 1e-10:
        break
resultado = [it, perdida(wn), perdida(w) - perdida(wn)]""",
       'wn = wn − np.linalg.solve(H, grad(wn)).', orden=True),
    '<p>Newton llega en 4 iteraciones; el gradiente, tras 200 pasos, apenas recorrió una cuarta parte de la distancia (pérdida 0,670 contra 0,608). Con estas escalas, ' + f(r'X^\top X') + ' tiene número de condición cercano a 23.000. '
    'Si estandarizas las tres variables, el mismo descenso de gradiente llega al óptimo en 200 pasos: pruébalo.</p>',
    Ej('<p>La tasa en una cuadrática: ' + f(r'f(x)=\tfrac12x^\top Ax') + ' con ' + f(r'A=\mathrm{diag}(1,10)') + ' (' + f(r'\mu=1') + ', ' + f('L=10') + '). Desde ' + f('(1,1)') + ' con ' + f(r'\eta=1/L') + ', guarda ' + c('[f(x_51)/f(x_50), la cota 1 − μ/L]') + '.</p>',
       "A = np.diag([1.0, 10.0])\nf = lambda x: 0.5 * x @ A @ x\nx = np.array([1.0, 1.0]); valores = []\nfor _ in range(60):\n    valores.append(f(x))\n    x = ...\nresultado = [valores[51] / valores[50], 1 - 1 / 10]",
       "A = np.diag([1.0, 10.0])\nf = lambda x: 0.5 * x @ A @ x\nx = np.array([1.0, 1.0]); valores = []\nfor _ in range(60):\n    valores.append(f(x))\n    x = x - (A @ x) / 10\nresultado = [valores[51] / valores[50], 1 - 1 / 10]",
       'El gradiente de ½xᵀAx es Ax; el paso es x − Ax/L.', orden=True),
    '<p>El cociente observado es ' + f('0{,}81=(1-\\mu/L)^2') + ', bajo la cota 0,9: en una cuadrática la coordenada lenta se achica en ' + f(r'1-\mu/L') + ' por paso, y ' + f('f') + ' depende de su cuadrado.</p>',
    propuestos([
        ('Muestra que ' + f(r'f(w)=\frac1n\sum_i\log(1+e^{-y_iw^\top x_i})') + ' (con ' + f(r'y_i=\pm1') + ') es convexa. ¿Es fuertemente convexa si los datos son separables?',
         'Su hessiano es ' + f(r'\frac1n\sum_i\sigma_i(1-\sigma_i)x_ix_i^\top\succeq0') + '. Si los datos son separables, la pérdida tiende a 0 a lo largo de la dirección separadora sin alcanzarlo: no hay mínimo y la curvatura se anula al infinito, así que no es fuertemente convexa. Con penalización ' + f(r'\tfrac\lambda2\lVert w\rVert^2') + ' sí lo es, con ' + f(r'\mu=\lambda') + '.'),
        ('En ' + f(r'f(x)=\tfrac L2x^2') + ', ¿qué pasa con el descenso de gradiente con ' + f(r'\eta=1/L') + ', ' + f(r'\eta=2/L') + ' y ' + f(r'\eta=3/L') + '?',
         f(r'x^+=(1-\eta L)x') + '. Con ' + f('1/L') + ': ' + f('x^+=0') + ', un paso. Con ' + f('2/L') + ': ' + f('x^+=-x') + ', oscila sin converger. Con ' + f('3/L') + ': ' + f('x^+=-2x') + ', diverge. El límite ' + f('2/L') + ' del lema del descenso es justo.'),
        ('Muestra que Newton aplicado a ' + f(r'g(z)=f(Az)') + ' (con ' + f('A') + ' invertible) da pasos ' + f(r'z^+=A^{-1}x^+') + ', donde ' + f(r'x^+') + ' es el paso de Newton para ' + f('f') + ' en ' + f('x=Az') + '.',
         f(r'\nabla g=A^\top\nabla f') + ' y ' + f(r'\nabla^2g=A^\top HA') + '. Entonces ' + f(r'z^+=z-(A^\top HA)^{-1}A^\top\nabla f=z-A^{-1}H^{-1}\nabla f') + ' y ' + f(r'Az^+=x-H^{-1}\nabla f=x^+') + '. El descenso de gradiente da ' + f(r'z^+=z-\eta A^\top\nabla f') + ', que no es invariante.'),
    ]),
    check([
        ('¿Por qué en una función convexa no hay mínimos locales que no sean globales?', 'Porque el plano tangente queda bajo la función: si el gradiente es cero, todos los demás valores son mayores o iguales.'),
        ('¿Qué paso garantiza que el descenso de gradiente baje una función L-suave?', 'Cualquier η entre 0 y 2/L; el mejor según la cota es 1/L.'),
        ('¿Qué ventaja y qué costo tiene Newton?', 'Pocas iteraciones e invariancia a la escala; el costo es formar y resolver el hessiano en cada paso.'),
    ]),
])

# ============================================================ Lagrange y KKT
l_kkt = Lec('lagrange-kkt', 'Optimización con restricciones: multiplicadores de Lagrange y KKT',
            'La geometría de los multiplicadores, las condiciones KKT con desigualdades, la dualidad débil y ejemplos: mínima varianza, máxima entropía y proyección al símplex', 'Avanzado', [
    ideas('Con una restricción de igualdad, en el óptimo el gradiente de la función es <b>paralelo</b> al de la restricción: ' + f(r'\nabla f=\lambda\nabla h') + '. El multiplicador ' + f(r'\lambda') + ' dice cuánto mejora el óptimo si relajas la restricción.',
          'Con desigualdades aparecen las condiciones de <b>KKT</b>: además, multiplicadores no negativos y <b>holgura complementaria</b> (una restricción que no está activa tiene multiplicador cero).',
          'En problemas convexos (con una condición suave como la de Slater) las KKT son necesarias y suficientes: resolverlas es resolver el problema.'),
    deriv('Por qué los gradientes son paralelos', '<p>Minimiza ' + f('f(x)') + ' sujeto a ' + f('h(x)=0') + '. Si ' + f(r'x^*') + ' es óptimo, ningún movimiento a lo largo de la superficie ' + f('h=0') + ' puede bajar ' + f('f') + ' a primer orden: '
        + f(r'\nabla f(x^*)^\top d=0') + ' para toda dirección tangente ' + f('d') + ' (las que cumplen ' + f(r'\nabla h(x^*)^\top d=0') + '). Un vector perpendicular a todo el espacio tangente es paralelo a la normal ' + f(r'\nabla h') + ':</p>'
        + F(r'\nabla f(x^*)+\lambda\nabla h(x^*)=0\quad\Longleftrightarrow\quad\nabla_x\mathcal L(x^*,\lambda)=0,\qquad\mathcal L(x,\lambda)=f(x)+\lambda\,h(x).')
        + '<p>Con varias restricciones, ' + f(r'\nabla f') + ' es combinación de los ' + f(r'\nabla h_j') + ' (si estos son linealmente independientes). <b>Precio sombra</b>: si la restricción es ' + f('h(x)=c') + ', ' + f(r'\frac{d f^*}{dc}=-\lambda') + ' con esta convención de signos.</p>')
    + formula('Condiciones de Karush–Kuhn–Tucker para min f(x) s.a. h(x) = 0, g(x) ≤ 0', r'\nabla f+\sum_j\lambda_j\nabla h_j+\sum_i\mu_i\nabla g_i=0,\quad h=0,\quad g\le0,\quad \mu\ge0,\quad \mu_i\,g_i(x)=0')
    + '<p>La holgura complementaria ' + f(r'\mu_ig_i=0') + ' dice que, o la restricción está activa (' + f('g_i=0') + ', y puede "empujar" con ' + f(r'\mu_i>0') + '), o está holgada y su multiplicador es cero. En una SVM, los puntos con ' + f(r'\mu_i>0') + ' son justo los vectores de soporte.</p>'
    + deriv('Dualidad débil', '<p>La función dual es ' + f(r'q(\lambda,\mu)=\min_x\mathcal L(x,\lambda,\mu)') + '. Para cualquier ' + f('x') + ' factible y ' + f(r'\mu\ge0') + ', ' + f(r'\lambda^\top h(x)=0') + ' y ' + f(r'\mu^\top g(x)\le0') + ', así que</p>'
        + F(r'q(\lambda,\mu)\ \le\ \mathcal L(x,\lambda,\mu)\ \le\ f(x)\quad\Longrightarrow\quad\max_{\lambda,\ \mu\ge0}q\ \le\ \min_{x\text{ factible}}f.')
        + '<p>El dual siempre da cotas inferiores, y es cóncavo aunque el problema original no sea convexo. En problemas convexos con un punto estrictamente factible (condición de Slater) la igualdad se cumple: <b>dualidad fuerte</b>, y así se resuelven las SVM.</p>')
    + '<h3>Tres ejemplos que reaparecen</h3><ul>'
      '<li><b>Mínima varianza</b>: ' + f(r'\min w^\top\Sigma w') + ' s.a. ' + f(r'\mathbf 1^\top w=1') + '. Lagrange: ' + f(r'2\Sigma w=\lambda\mathbf 1') + ', así que ' + f(r'w\propto\Sigma^{-1}\mathbf 1') + ' y normalizando, ' + f(r'w^*=\frac{\Sigma^{-1}\mathbf 1}{\mathbf 1^\top\Sigma^{-1}\mathbf 1}') + ', con varianza ' + f(r'1/(\mathbf 1^\top\Sigma^{-1}\mathbf 1)') + '. Sirve para combinar mediciones ruidosas de una misma cantidad, o carteras de inversión.</li>'
      '<li><b>Máxima entropía</b>: ' + f(r'\max-\sum p_i\log p_i') + ' s.a. ' + f(r'\sum p_i=1') + ' y ' + f(r'\sum p_ix_i=m') + '. Derivando el lagrangiano, ' + f(r'-\log p_i-1+\lambda_0+\lambda x_i=0') + ': ' + f(r'p_i\propto e^{\lambda x_i}') + ', una familia exponencial. Sin la restricción de media sale la uniforme.</li>'
      '<li><b>Proyección al símplex</b>: ' + f(r'\min\lVert x-a\rVert^2') + ' s.a. ' + f(r'x\ge0,\ \sum x_i=1') + '. Las KKT dan ' + f(r'x_i=\max(a_i-\tau,0)') + ' con ' + f(r'\tau') + ' tal que las ' + f('x_i') + ' sumen 1: un umbral que se encuentra ordenando ' + f('a') + '.</li></ul>'
    + ojo('Los multiplicadores dan condiciones <b>necesarias</b>: un punto que las cumple puede ser un máximo o un punto silla del problema restringido. Sin convexidad, hay que comparar los candidatos o revisar condiciones de segundo orden. '
          'Y si los gradientes de las restricciones activas son dependientes en el óptimo, los multiplicadores pueden no existir.'),
    Ej('<p>Tres instrumentos miden lo mismo con errores de covarianza ' + f(r'\Sigma=\begin{pmatrix}4&1&0{,}5\\1&2&0{,}3\\0{,}5&0{,}3&1\end{pmatrix}') + '. Combínalos con pesos que suman 1 y varianza mínima: calcula ' + f(r'w^*') + ' con la fórmula de Lagrange y compáralo con '
       + c("scipy.optimize.minimize(..., method='SLSQP')") + '. Guarda ' + c('[w fórmula (3), varianza mínima, w numérico (3)]') + '.</p>',
       """from scipy.optimize import minimize
Sigma = np.array([[4, 1, 0.5], [1, 2, 0.3], [0.5, 0.3, 1.0]]); uno = np.ones(3)
w = ...
var_min = w @ Sigma @ w
r = minimize(lambda v: v @ Sigma @ v, uno / 3, method='SLSQP',
             constraints=[{'type': 'eq', 'fun': lambda v: v.sum() - 1}], options={'ftol': 1e-12})
resultado = np.concatenate([w, [var_min], r.x])""",
       """from scipy.optimize import minimize
Sigma = np.array([[4, 1, 0.5], [1, 2, 0.3], [0.5, 0.3, 1.0]]); uno = np.ones(3)
w = np.linalg.solve(Sigma, uno); w = w / w.sum()
var_min = w @ Sigma @ w
r = minimize(lambda v: v @ Sigma @ v, uno / 3, method='SLSQP',
             constraints=[{'type': 'eq', 'fun': lambda v: v.sum() - 1}], options={'ftol': 1e-12})
resultado = np.concatenate([w, [var_min], r.x])""",
       'w = Σ⁻¹1 normalizado para que sume 1: np.linalg.solve(Sigma, uno) y divide por su suma.', orden=True, rt=-1e-4, pkgs='scipy'),
    '<p>El instrumento más preciso (varianza 1) recibe el 69 % del peso, y la combinación (varianza 0,79) es mejor que cualquiera solo. Sin correlaciones, los pesos serían proporcionales al inverso de cada varianza.</p>',
    Ej('<p>El problema de los dados de Jaynes: un dado tiene caras 1 a 6 y promedio observado 4,5. La distribución de máxima entropía es ' + f(r'p_i\propto e^{\lambda i}') + '; encuentra ' + f(r'\lambda') + ' con ' + c('scipy.optimize.brentq') + ' para que la media sea 4,5. '
       'Guarda ' + c('[λ, p (6 valores), entropía en nats, entropía de la uniforme]') + '.</p>',
       """from scipy.optimize import brentq
caras = np.arange(1, 7)
def dist(lam):
    p = np.exp(lam * caras)
    return p / p.sum()
lam = brentq(lambda l: ..., -5, 5)       # la media de dist(l) menos 4,5
p = dist(lam)
resultado = np.concatenate([[lam], p, [-(p * np.log(p)).sum(), np.log(6)]])""",
       """from scipy.optimize import brentq
caras = np.arange(1, 7)
def dist(lam):
    p = np.exp(lam * caras)
    return p / p.sum()
lam = brentq(lambda l: dist(l) @ caras - 4.5, -5, 5)       # la media de dist(l) menos 4,5
p = dist(lam)
resultado = np.concatenate([[lam], p, [-(p * np.log(p)).sum(), np.log(6)]])""",
       'brentq busca un cero: lambda l: dist(l) @ caras − 4.5.', orden=True, rt=-1e-6, pkgs='scipy'),
    Ej('<p>Proyecta ' + f('a=(0{,}8;\\ 0{,}6;\\ -0{,}2;\\ 0{,}1)') + ' al símplex. Ordena ' + f('a') + ' de mayor a menor (' + f('u') + '), toma el mayor ' + f(r'\rho') + ' con ' + f(r'u_\rho-(\sum_{j\le\rho}u_j-1)/\rho>0') + ' y usa ' + f(r'\tau=(\sum_{j\le\rho}u_j-1)/\rho') + '. '
       'Verifica las KKT: con ' + f(r'\nu=2\tau') + ', los multiplicadores de ' + f(r'x\ge0') + ' son ' + f(r'\mu=2(x-a)+\nu') + '. Guarda ' + c('[x (4), mínimo de μ, máx |μᵢ xᵢ|]') + '.</p>',
       """a = np.array([0.8, 0.6, -0.2, 0.1])
u = np.sort(a)[::-1]; cs = np.cumsum(u); j = np.arange(1, len(a) + 1)
rho = j[u - (cs - 1) / j > 0].max()
tau = ...
x = np.maximum(a - tau, 0)
mu = 2 * (x - a) + 2 * tau
resultado = np.concatenate([x, [mu.min(), np.abs(mu * x).max()]])""",
       """a = np.array([0.8, 0.6, -0.2, 0.1])
u = np.sort(a)[::-1]; cs = np.cumsum(u); j = np.arange(1, len(a) + 1)
rho = j[u - (cs - 1) / j > 0].max()
tau = (cs[rho - 1] - 1) / rho
x = np.maximum(a - tau, 0)
mu = 2 * (x - a) + 2 * tau
resultado = np.concatenate([x, [mu.min(), np.abs(mu * x).max()]])""",
       'tau = (cs[rho − 1] − 1) / rho (los índices de Python parten en 0).', orden=True, rt=-1e-9),
    '<p>Sale ' + f('x=(0{,}6;\\ 0{,}4;\\ 0;\\ 0)') + ': se resta el mismo umbral 0,2 a todo y lo negativo se corta en cero. Los multiplicadores son no negativos y cada uno es cero donde ' + f('x_i>0') + ': las KKT se cumplen y, como el problema es convexo, esta es la solución.</p>',
    propuestos([
        ('Maximiza ' + f('xy') + ' sujeto a ' + f('x+y=10') + ' con un multiplicador. Interpreta ' + f(r'\lambda') + ' como precio sombra.',
         f(r'\mathcal L=xy-\lambda(x+y-10)') + ': ' + f(r'y=\lambda') + ', ' + f(r'x=\lambda') + ', así que ' + f('x=y=5') + ', ' + f(r'\lambda=5') + ', ' + f('f^*=25') + '. Con ' + f('x+y=c') + ', ' + f(r'f^*=c^2/4') + ' y ' + f(r'df^*/dc=c/2=5=\lambda') + ': agrandar la restricción en una unidad sube el óptimo en unas 5.'),
        ('Escribe las KKT de ' + f(r'\min(x-2)^2') + ' s.a. ' + f(r'x\le1') + ' y resuélvelas. ¿Qué pasa si la restricción es ' + f(r'x\le3') + '?',
         f(r'2(x-2)+\mu=0') + ', ' + f(r'x\le1') + ', ' + f(r'\mu\ge0') + ', ' + f(r'\mu(x-1)=0') + '. Si ' + f(r'\mu=0') + ', ' + f('x=2') + ' no es factible; entonces ' + f('x=1') + ' y ' + f(r'\mu=2>0') + ': activa. Con ' + f(r'x\le3') + ', ' + f('x=2') + ' es factible con ' + f(r'\mu=0') + ': la restricción no importa.'),
        ('Muestra que ridge ' + f(r'\min\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert^2') + ' resuelve las KKT de ' + f(r'\min\lVert y-X\beta\rVert^2') + ' s.a. ' + f(r'\lVert\beta\rVert^2\le t') + ' para cierto ' + f('t') + '.',
         'Las KKT del problema con restricción son ' + f(r'-2X^\top(y-X\beta)+2\mu\beta=0') + ', ' + f(r'\mu\ge0') + ', ' + f(r'\mu(\lVert\beta\rVert^2-t)=0') + '. Con ' + f(r'\mu=\lambda') + ' y ' + f(r't=\lVert\hat\beta_\lambda\rVert^2') + ', la solución de ridge las cumple; como el problema es convexo, es el óptimo. Cada ' + f(r'\lambda') + ' corresponde a un radio ' + f('t') + '.'),
    ]),
    check([
        ('¿Qué significa geométricamente ∇f = λ∇h?', 'Que en el óptimo no hay dirección a lo largo de la restricción que mejore f: el gradiente es perpendicular a la superficie.'),
        ('¿Qué dice la holgura complementaria?', 'Que una restricción de desigualdad no activa tiene multiplicador cero.'),
        ('¿Qué garantiza la dualidad débil?', 'Que el valor del dual es siempre una cota inferior del valor óptimo del problema original.'),
    ]),
])

# ============================================================ información mutua
l_im = Lec('info-mutua', 'Teoría de la información: entropía conjunta, condicional e información mutua',
           'Regla de la cadena, información mutua como divergencia, desigualdad del procesamiento de datos, entropía diferencial de la gaussiana y el sesgo de estimar con frecuencias', 'Avanzado', [
    ideas('La entropía condicional ' + f(r'H(Y\mid X)') + ' es la incertidumbre que queda sobre ' + f('Y') + ' cuando conoces ' + f('X') + '. La <b>información mutua</b> ' + f(r'I(X;Y)=H(Y)-H(Y\mid X)') + ' es cuánto baja la incertidumbre.',
          f(r'I(X;Y)=D_{\mathrm{KL}}\big(p(x,y)\,\Vert\,p(x)p(y)\big)\ge0') + ': es cero si y solo si ' + f('X') + ' e ' + f('Y') + ' son independientes, y detecta relaciones no lineales que la correlación no ve.',
          'Procesar datos no crea información: si ' + f(r'X\to Y\to Z') + ', entonces ' + f(r'I(X;Z)\le I(X;Y)') + '. Y estimar información con frecuencias tiene un sesgo positivo que hay que corregir.'),
    '<p>Repasa primero <a href="#informacion">entropía, entropía cruzada y KL</a>. Aquí todo se mide en bits (log en base 2) o en nats (logaritmo natural); 1 nat = 1/ln 2 ≈ 1,443 bits.</p>'
    + formula('Entropía conjunta y condicional', r'H(X,Y)=-\sum_{x,y}p(x,y)\log p(x,y),\qquad H(Y\mid X)=\sum_xp(x)\,H(Y\mid X=x)=-\sum_{x,y}p(x,y)\log p(y\mid x)')
    + deriv('La regla de la cadena y la información mutua', '<p>Como ' + f(r'p(x,y)=p(x)\,p(y\mid x)') + ', tomando ' + f(r'-\log') + ' y esperanza:</p>'
        + F(r'H(X,Y)=H(X)+H(Y\mid X)=H(Y)+H(X\mid Y).')
        + '<p>Despejando, la reducción de incertidumbre es simétrica: ' + f(r'H(Y)-H(Y\mid X)=H(X)-H(X\mid Y)=H(X)+H(Y)-H(X,Y)=:I(X;Y)') + '. Escribiéndola con las probabilidades:</p>'
        + F(r'I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)\,p(y)}=D_{\mathrm{KL}}\big(p(x,y)\,\Vert\,p(x)p(y)\big)\ \ge\ 0,')
        + '<p>con igualdad si y solo si ' + f('p(x,y)=p(x)p(y)') + '. De paso: ' + f(r'H(Y\mid X)\le H(Y)') + ', condicionar nunca aumenta la entropía en promedio (aunque para un valor particular ' + f('x') + ' sí puede).</p>')
    + deriv('La uniforme tiene entropía máxima', '<p>Para ' + f('K') + ' valores y ' + f('u') + ' la uniforme, ' + f(r'D_{\mathrm{KL}}(p\Vert u)=\sum p_i\log(Kp_i)=\log K-H(p)\ge0') + '. Así ' + f(r'0\le H(p)\le\log K') + ', con igualdad arriba solo para la uniforme. Es lo que encontraste con multiplicadores de Lagrange en la lección de restricciones.</p>')
    + deriv('Desigualdad del procesamiento de datos', '<p>La información mutua también tiene regla de la cadena: ' + f(r'I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z)=I(X;Y)+I(X;Z\mid Y)') + '. Si ' + f(r'X\to Y\to Z') + ' es una cadena de Markov (' + f('Z') + ' depende de ' + f('X') + ' solo a través de ' + f('Y') + '), entonces ' + f(r'I(X;Z\mid Y)=0') + ' y</p>'
        + F(r'I(X;Y)=I(X;Z)+I(X;Y\mid Z)\ \ge\ I(X;Z).')
        + '<p>Ninguna transformación de los datos (un preprocesamiento, una red neuronal, un resumen) puede aumentar la información que tienen sobre la variable de interés. Puede, eso sí, hacerla más fácil de usar.</p>')
    + deriv('Entropía diferencial e información de la gaussiana', '<p>Para densidades, ' + f(r'h(X)=-\int p\log p') + ' (puede ser negativa y depende de las unidades, pero las diferencias tienen sentido). Para ' + f(r'X\sim\mathcal N(\mu,\Sigma)') + ' en ' + f(r'\mathbb R^p') + ', usando que la esperanza de la forma cuadrática es ' + f(r'\operatorname{tr}(\Sigma^{-1}\Sigma)=p') + ':</p>'
        + F(r'h(X)=\tfrac12\log\big((2\pi)^p\det\Sigma\big)+\tfrac p2=\tfrac12\log\big((2\pi e)^p\det\Sigma\big).')
        + '<p>Para dos variables con correlación ' + f(r'\rho') + ', ' + f(r'\det\Sigma=\sigma_1^2\sigma_2^2(1-\rho^2)') + ' y ' + f(r'I(X;Y)=h(X)+h(Y)-h(X,Y)=-\tfrac12\log(1-\rho^2)') + '. Con la misma covarianza, la gaussiana es la de máxima entropía.</p>')
    + '<h3>Estimar información con datos</h3><p>El estimador "de enchufe" reemplaza las probabilidades por frecuencias. Tiene <b>sesgo positivo</b>: aun con variables independientes, las frecuencias nunca calzan exactamente con el producto de las marginales. '
      'Para variables con ' + f('K_x') + ' y ' + f('K_y') + ' categorías y ' + f('n') + ' datos, el sesgo es aproximadamente ' + f(r'\frac{(K_x-1)(K_y-1)}{2n}') + ' nats (la corrección de Miller–Madow aplicada a cada entropía). Con muchas categorías y pocos datos, todo parece informativo.</p>'
    + ojo('Usar información mutua para elegir variables premia a las que tienen muchas categorías (un identificador único tiene información máxima con cualquier cosa). Compara siempre contra la información de la misma variable <b>barajada</b>, y discretiza variables continuas con cuidado: el número de intervalos cambia el resultado.'),
    Ej('<p>¿Cuánta información da el ' + c('quintil') + ' sobre si un estudiante ' + c('postula') + '? Con la tabla de contingencia, calcula en bits ' + f('H(Y)') + ', ' + f(r'H(Y\mid X)') + ' e ' + f('I(X;Y)') + ' (con la fórmula de KL), y compara con ' + c('sklearn.metrics.mutual_info_score') + ' (en nats). '
       'Guarda ' + c('[H(Y), H(Y|X), I en bits, I de sklearn en nats]') + '.</p>',
       EST + """from sklearn.metrics import mutual_info_score
P = pd.crosstab(df['quintil'], df['postula']).to_numpy(float)
P = P / P.sum()
px, py = P.sum(axis=1), P.sum(axis=0)
H = lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum()
H_y = H(py)
H_y_dado_x = ...                           # Σ p(x) H(Y | X = x)
I = ...                                    # Σ p(x, y) log2[p(x, y) / (p(x) p(y))]
resultado = [H_y, H_y_dado_x, I, mutual_info_score(df['quintil'], df['postula'])]""",
       EST + """from sklearn.metrics import mutual_info_score
P = pd.crosstab(df['quintil'], df['postula']).to_numpy(float)
P = P / P.sum()
px, py = P.sum(axis=1), P.sum(axis=0)
H = lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum()
H_y = H(py)
H_y_dado_x = sum(px[i] * H(P[i] / px[i]) for i in range(len(px)))   # Σ p(x) H(Y | X = x)
I = (P * np.log2(P / np.outer(px, py))).sum()                       # Σ p(x, y) log2[p(x, y) / (p(x) p(y))]
resultado = [H_y, H_y_dado_x, I, mutual_info_score(df['quintil'], df['postula'])]""",
       'La fila i de P dividida por px[i] es p(y | x); np.outer(px, py) es la tabla de independencia.', orden=True, pkgs='scikit-learn'),
    '<p>' + f(r'H(Y)-H(Y\mid X)') + ' coincide con la fórmula de KL (0,063 bits), y 0,063 · ln 2 = 0,044 nats es lo que da sklearn. El quintil reduce la incertidumbre sobre postular en apenas un 6 %.</p>',
    Ej('<p>El sesgo del estimador de enchufe. Baraja 200 veces el quintil (' + c('rng = np.random.default_rng(0)') + ', ' + c('rng.permutation') + '), calcula la información mutua con ' + c('postula') + ' (en nats) y promedia. Compara con ' + f(r'(K_x-1)(K_y-1)/2n') + '. '
       'Guarda ' + c('[promedio con datos barajados, fórmula]') + '.</p>',
       EST + """from sklearn.metrics import mutual_info_score
rng = np.random.default_rng(0)
q, y = df['quintil'].to_numpy(), df['postula'].to_numpy()
barajadas = ...
formula = (5 - 1) * (2 - 1) / (2 * len(df))
resultado = [np.mean(barajadas), formula]""",
       EST + """from sklearn.metrics import mutual_info_score
rng = np.random.default_rng(0)
q, y = df['quintil'].to_numpy(), df['postula'].to_numpy()
barajadas = [mutual_info_score(rng.permutation(q), y) for _ in range(200)]
formula = (5 - 1) * (2 - 1) / (2 * len(df))
resultado = [np.mean(barajadas), formula]""",
       '[mutual_info_score(rng.permutation(q), y) for _ in range(200)]', orden=True, pkgs='scikit-learn', rt=0.01),
    Ej('<p>Información mutua de dos variables continuas. Para ' + c('nem') + ' y ' + c('paes_lec') + ', calcula la correlación, la información que daría una gaussiana con esa correlación, ' + f(r'-\tfrac12\ln(1-\rho^2)') + ', y la estimación de enchufe tras discretizar cada una en deciles (' + c('pd.qcut(..., 10, labels=False)') + '). '
       'Guarda ' + c('[ρ, I gaussiana, I con deciles]') + ', en nats.</p>',
       EST + """from sklearn.metrics import mutual_info_score
rho = np.corrcoef(df['nem'], df['paes_lec'])[0, 1]
I_gauss = ...
I_deciles = mutual_info_score(pd.qcut(df['nem'], 10, labels=False), pd.qcut(df['paes_lec'], 10, labels=False))
resultado = [rho, I_gauss, I_deciles]""",
       EST + """from sklearn.metrics import mutual_info_score
rho = np.corrcoef(df['nem'], df['paes_lec'])[0, 1]
I_gauss = -0.5 * np.log(1 - rho ** 2)
I_deciles = mutual_info_score(pd.qcut(df['nem'], 10, labels=False), pd.qcut(df['paes_lec'], 10, labels=False))
resultado = [rho, I_gauss, I_deciles]""",
       'I = −½ ln(1 − ρ²).', orden=True, pkgs='scikit-learn'),
    '<p>Las dos estimaciones son parecidas (0,104 y 0,101 nats), pero por razones que se compensan: discretizar pierde información y el estimador de enchufe la infla (aquí el sesgo esperado es ' + f(r'81/6000\approx0{,}014') + ' nats). No te fíes de un solo número.</p>',
    propuestos([
        ('Con ' + f(r'X\in\{0,1\}') + ' equiprobable y ' + f('Y=X') + ' con probabilidad 0,9 (y ' + f('1-X') + ' con 0,1), calcula ' + f(r'H(Y)') + ', ' + f(r'H(Y\mid X)') + ' e ' + f('I(X;Y)') + ' en bits.',
         f(r'Y') + ' también es equiprobable: ' + f('H(Y)=1') + '. ' + f(r'H(Y\mid X)=H_2(0{,}1)=-0{,}1\log_20{,}1-0{,}9\log_20{,}9\approx0{,}469') + '. ' + f(r'I=1-0{,}469=0{,}531') + ' bits: es la capacidad de un canal binario simétrico con 10 % de error.'),
        ('Encuentra variables con correlación cero pero información mutua positiva.',
         f(r'X\in\{-1,0,1\}') + ' equiprobable e ' + f('Y=X^2') + '. ' + f(r'\mathrm{Cov}(X,Y)=\mathbb E[X^3]-\mathbb EX\,\mathbb EY=0') + ', pero ' + f('Y') + ' es función de ' + f('X') + ': ' + f(r'I=H(Y)=H_2(1/3)\approx0{,}918') + ' bits.'),
        ('Una red neuronal toma una imagen ' + f('X') + ' y produce una representación ' + f('Z') + ' para predecir la etiqueta ' + f('Y') + '. ¿Qué dice la desigualdad del procesamiento de datos sobre ' + f('I(Y;Z)') + '? ¿Por qué entonces sirve la red?',
         'Como ' + f(r'Y\to X\to Z') + ', ' + f(r'I(Y;Z)\le I(Y;X)') + ': la representación no tiene más información sobre la etiqueta que la imagen. Sirve porque deja esa información en una forma que un clasificador simple (lineal) puede usar con pocos datos: cambia la accesibilidad, no la cantidad.'),
    ]),
    check([
        ('¿Qué mide la información mutua?', 'Cuánto baja, en promedio, la incertidumbre de una variable al conocer la otra; es la KL entre la conjunta y el producto de marginales.'),
        ('¿Cuándo es cero?', 'Exactamente cuando las variables son independientes.'),
        ('¿Por qué hay que comparar contra datos barajados?', 'Porque el estimador con frecuencias es positivo aun con independencia, y su sesgo crece con el número de categorías.'),
    ]),
])

# ============================================================ precisión numérica
l_num = Lec('numerico', 'Precisión numérica: punto flotante, cancelación y log-sum-exp',
            'Cómo se guardan los números reales, el épsilon de la máquina, por qué restar números parecidos destruye dígitos y las fórmulas estables que usan todas las bibliotecas', 'Intermedio', [
    ideas('Un ' + c('float64') + ' guarda unos 16 dígitos significativos: el error relativo de cada operación es a lo más ' + f(r'u=2^{-53}\approx1{,}1\cdot10^{-16}') + '. Los números muy grandes se desbordan a infinito y los muy chicos se vuelven cero.',
          'Restar dos números parecidos (<b>cancelación</b>) conserva el error absoluto pero destruye el relativo: la fórmula ' + f(r'\mathbb E[X^2]-(\mathbb EX)^2') + ' para la varianza puede dar basura.',
          'El truco <b>log-sum-exp</b> ' + f(r'\log\sum e^{x_i}=m+\log\sum e^{x_i-m}') + ' evita desbordes en softmax, verosimilitudes y mezclas.'),
    '<h3>Cómo se guarda un número</h3><p>El estándar IEEE 754 de doble precisión usa 64 bits: 1 de signo, 11 de exponente y 52 de fracción, para representar ' + f(r'\pm(1{,}f)_2\times2^{e}') + '. Consecuencias:</p>'
    + tabla(['cantidad', 'valor', 'en NumPy'], [
        ['épsilon de la máquina (distancia de 1 al siguiente número)', f(r'2^{-52}\approx2{,}2\cdot10^{-16}'), c('np.finfo(float).eps')],
        ['mayor número finito', f(r'\approx1{,}8\cdot10^{308}'), c('np.finfo(float).max')],
        ['menor positivo normal', f(r'\approx2{,}2\cdot10^{-308}'), c('np.finfo(float).tiny')],
        ['dígitos decimales confiables', 'unos 15 a 16', '']])
    + '<p>Cada operación redondea al representable más cercano: ' + f(r'\mathrm{fl}(a\circ b)=(a\circ b)(1+\delta)') + ' con ' + f(r'|\delta|\le u') + '. Por eso ' + c('0.1 + 0.2 == 0.3') + ' es falso (0,1 no tiene representación binaria finita): se compara con tolerancia, ' + c('np.isclose') + '.</p>'
    + deriv('Cancelación catastrófica', '<p>Si ' + f('a') + ' y ' + f('b') + ' traen errores relativos de tamaño ' + f('u') + ' (por haber sido calculados o redondeados), el error absoluto de ' + f('a-b') + ' es del orden de ' + f(r'u(|a|+|b|)') + ' y el relativo:</p>'
        + F(r'\frac{u\,(|a|+|b|)}{|a-b|}.')
        + '<p>Si ' + f('a') + ' y ' + f('b') + ' son casi iguales, el denominador es chico y el error relativo se amplifica. En la fórmula ' + f(r'\overline{x^2}-\bar x^2') + ' con datos alrededor de ' + f(r'10^9') + ' y varianza 1, los dos términos valen ' + f(r'\sim10^{18}') + ': el error absoluto, ' + f(r'\sim10^{18}u\approx10^{2}') + ', es cien veces la respuesta. '
          'La versión de dos pasadas (primero ' + f(r'\bar x') + ', luego ' + f(r'\overline{(x-\bar x)^2}') + ') resta antes de elevar al cuadrado y no sufre esto; el algoritmo de Welford hace lo mismo en una pasada.</p>')
    + deriv('log-sum-exp y softmax estables', '<p>Con ' + f(r'm=\max_ix_i') + ', factorizando ' + f('e^m') + ':</p>'
        + F(r'\log\sum_ie^{x_i}=\log\Big(e^m\sum_ie^{x_i-m}\Big)=m+\log\sum_ie^{x_i-m},\qquad \mathrm{softmax}(x)_i=\frac{e^{x_i-m}}{\sum_je^{x_j-m}}.')
        + '<p>Ahora todos los exponentes son ' + f(r'\le0') + ' (no hay desborde) y al menos uno vale ' + f('e^0=1') + ' (la suma no se hace cero). Es exacto, no una aproximación. '
          'Del mismo modo, ' + f(r'\log\sigma(z)=-\log(1+e^{-z})') + ' se calcula como ' + c('-np.logaddexp(0, -z)') + ', y ' + f(r'\log(1+x)') + ' para ' + f('x') + ' chico con ' + c('np.log1p(x)') + '.</p>')
    + ojo('Trabaja con <b>log-probabilidades</b>: el producto de 1.000 probabilidades de 0,01 es ' + f(r'10^{-2000}') + ', que en float64 es exactamente 0; su logaritmo, ' + f(r'-4.605') + ', no tiene ningún problema. '
          'Y no inviertas matrices para resolver sistemas: ' + c('np.linalg.solve') + ' es más rápido y más preciso que ' + c('np.linalg.inv(A) @ b') + '.'),
    Ej('<p>Calcula ' + f(r'\log(e^{1000}+e^{1001}+e^{1002})') + ' de forma ingenua y con log-sum-exp, y compara con ' + c('scipy.special.logsumexp') + '. Guarda ' + c('[¿la ingenua da infinito?, estable, scipy, softmax estable (3)]') + '.</p>',
       """from scipy.special import logsumexp
x = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over='ignore'):
    ingenua = np.log(np.exp(x).sum())
m = x.max()
estable = ...
softmax = ...
resultado = [bool(np.isinf(ingenua)), estable, logsumexp(x)] + list(softmax)""",
       """from scipy.special import logsumexp
x = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over='ignore'):
    ingenua = np.log(np.exp(x).sum())
m = x.max()
estable = m + np.log(np.exp(x - m).sum())
softmax = np.exp(x - m) / np.exp(x - m).sum()
resultado = [bool(np.isinf(ingenua)), estable, logsumexp(x)] + list(softmax)""",
       'estable = m + log Σ exp(x − m); softmax = exp(x − m) / Σ exp(x − m).', orden=True, pkgs='scipy'),
    Ej('<p>Cancelación en la varianza: genera 100.000 datos ' + f(r'10^9+\varepsilon_i') + ' con ' + f(r'\varepsilon_i\sim\mathcal N(0,1)') + ' (' + c('rng = np.random.default_rng(0)') + '). Calcula la varianza con la fórmula de un paso ' + f(r'\overline{x^2}-\bar x^2') + ', con dos pasadas, y la varianza de los ' + f(r'\varepsilon') + ' (la verdadera). '
       'Guarda ' + c('[un_paso, dos_pasadas, verdadera]') + '.</p>',
       """rng = np.random.default_rng(0)
e = rng.normal(size=100_000)
x = 1e9 + e
un_paso = ...
dos_pasadas = np.mean((x - x.mean()) ** 2)
resultado = [un_paso, dos_pasadas, e.var()]""",
       """rng = np.random.default_rng(0)
e = rng.normal(size=100_000)
x = 1e9 + e
un_paso = np.mean(x ** 2) - np.mean(x) ** 2
dos_pasadas = np.mean((x - x.mean()) ** 2)
resultado = [un_paso, dos_pasadas, e.var()]""",
       'un_paso = np.mean(x**2) − np.mean(x)**2.', orden=True, rt=-1e-6),
    '<p>La fórmula de un paso da un número sin relación con la respuesta (puede ser incluso negativo, según los redondeos); la de dos pasadas coincide con la verdadera en unos diez decimales; la pequeña diferencia viene de que sumar ' + f(r'10^9') + ' ya redondeó los ' + f(r'\varepsilon_i') + '.</p>',
    Ej('<p>La log-pérdida de una regresión logística necesita ' + f(r'\log\sigma(z)') + '. Calcúlala de forma ingenua (' + c('np.log(1 / (1 + np.exp(-z)))') + ') y estable para ' + f(r'z\in\{-800,\ -30,\ 30\}') + '. '
       'Guarda ' + c('[¿la ingenua da -inf en z = −800?, estable(−800), estable(−30), estable(30)]') + '.</p>',
       """z = np.array([-800.0, -30.0, 30.0])
with np.errstate(over='ignore', divide='ignore'):
    ingenua = np.log(1 / (1 + np.exp(-z)))
estable = ...                              # −log(1 + e^{−z}) sin desbordes
resultado = [bool(np.isneginf(ingenua[0]))] + list(estable)""",
       """z = np.array([-800.0, -30.0, 30.0])
with np.errstate(over='ignore', divide='ignore'):
    ingenua = np.log(1 / (1 + np.exp(-z)))
estable = -np.logaddexp(0, -z)             # −log(1 + e^{−z}) sin desbordes
resultado = [bool(np.isneginf(ingenua[0]))] + list(estable)""",
       'np.logaddexp(a, b) = log(e^a + e^b) de forma estable: usa −np.logaddexp(0, −z).', orden=True),
    propuestos([
        ('¿Cuánto vale ' + c('(1e16 + 1) - 1e16') + ' en float64? ¿Y ' + c('(1e15 + 1) - 1e15') + '? Explica con el épsilon de la máquina.',
         'La distancia entre números consecutivos cerca de ' + f('x') + ' es del orden de ' + f(r'x\cdot2^{-52}') + ' (exactamente, una potencia de 2). Entre ' + f(r'2^{53}\approx9\cdot10^{15}') + ' y ' + f(r'2^{54}') + ' es 2: ' + f(r'10^{16}+1') + ' queda justo a medio camino y se redondea a ' + f(r'10^{16}') + ' (al par), así que la resta da 0. Cerca de ' + f(r'10^{15}') + ' la separación es ' + f('0{,}125') + ' y el 1 sobrevive: da 1.'),
        ('Muestra que ' + f(r'\mathrm{softmax}(x+c)=\mathrm{softmax}(x)') + ' para cualquier constante ' + f('c') + ' y explica por qué eso justifica restar el máximo.',
         f(r'\frac{e^{x_i+c}}{\sum_je^{x_j+c}}=\frac{e^ce^{x_i}}{e^c\sum_je^{x_j}}') + '. Como el resultado no cambia, se elige la constante ' + f('c=-m') + ' que deja los exponentes en un rango seguro: el mayor es 0.'),
        ('Para ' + f('x') + ' cercano a 0, ¿por qué ' + c('np.log(1 + x)') + ' pierde precisión y ' + c('np.log1p(x)') + ' no? Estima el error relativo de la primera para ' + f(r'x=10^{-10}') + '.',
         'Al formar ' + f('1+x') + ' se redondea con error absoluto hasta ' + f(r'u\approx10^{-16}') + ', que comparado con ' + f(r'x=10^{-10}') + ' es un error relativo de ' + f(r'\sim10^{-6}') + ' en el resultado ' + f(r'\log(1+x)\approx x') + '. ' + c('log1p') + ' usa una fórmula que no forma ' + f('1+x') + ' y conserva toda la precisión.'),
    ]),
    check([
        ('¿Por qué 0,1 + 0,2 no es exactamente 0,3 en el computador?', 'Porque 0,1 y 0,2 no tienen representación binaria finita y cada uno se redondea.'),
        ('¿Qué es la cancelación catastrófica?', 'La pérdida de dígitos relativos al restar dos números casi iguales que ya traían error.'),
        ('¿Por qué el truco log-sum-exp es exacto?', 'Porque solo factoriza e^m fuera de la suma; cambia el orden de las operaciones, no el valor.'),
    ]),
])

# ============================================================ problemas tipo control
l_ctl = Lec('controles-prev', 'Problemas tipo control', 'Problemas integradores con pauta completa: álgebra lineal, probabilidad y optimización', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones, como en un control. Resuélvelos en papel antes de abrir la pauta.</p>',
    control('Problema 1: proyecciones, SVD y condición',
        '<p>Sea ' + f(r'X=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}') + ' e ' + f('y=(1,1,0)') + '.</p>'
        '<ol type="a"><li>Calcula ' + f(r'X^\top X') + ', sus valores propios y los valores singulares de ' + f('X') + '. ¿Cuánto valen ' + f(r'\kappa(X)') + ' y ' + f(r'\kappa(X^\top X)') + '?</li>'
        '<li>Calcula la matriz de proyección ' + f('P') + ' sobre el espacio columna y su traza.</li>'
        '<li>Proyecta ' + f('y') + ' y verifica que el residuo es perpendicular a las columnas.</li>'
        '<li>¿Cuál es el error, en norma 2 y en Frobenius, de la mejor aproximación de rango 1 de ' + f('X') + '?</li></ol>',
        '<ol type="a"><li>' + f(r'X^\top X=\begin{pmatrix}2&1\\1&2\end{pmatrix}') + ', con valores propios 3 y 1 (vectores ' + f(r'(1,1)/\sqrt2') + ' y ' + f(r'(1,-1)/\sqrt2') + '). Valores singulares: ' + f(r'\sqrt3') + ' y 1. ' + f(r'\kappa(X)=\sqrt3\approx1{,}73') + ' y ' + f(r'\kappa(X^\top X)=3=\kappa(X)^2') + '.</li>'
        '<li>' + f(r'(X^\top X)^{-1}=\tfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}') + ' y ' + f(r'P=X(X^\top X)^{-1}X^\top=\tfrac13\begin{pmatrix}2&-1&1\\-1&2&1\\1&1&2\end{pmatrix}') + '. Traza ' + f('=6/3=2') + ', el número de columnas.</li>'
        '<li>' + f(r'Py=\tfrac13(1,\ 1,\ 2)') + ', residuo ' + f(r'r=y-Py=\tfrac23(1,\ 1,\ -1)') + '. ' + f(r'x_1^\top r=\tfrac23(1-1)=0') + ' y ' + f(r'x_2^\top r=\tfrac23(1-1)=0') + '. ✓</li>'
        '<li>Por Eckart–Young, el error es el valor singular descartado: ' + f(r'\sigma_2=1') + ' en norma 2, y también 1 en Frobenius (solo se descarta un término).</li></ol>'),
    control('Problema 2: gaussianas, condicionales y cotas',
        '<p>Los puntajes ' + f('(X,Y)') + ' de dos pruebas son gaussianos con medias 500, desviaciones 100 y correlación 0,6.</p>'
        '<ol type="a"><li>Calcula la distribución de ' + f('Y') + ' dado ' + f('X=650') + '.</li><li>Calcula ' + f(r'P(Y>600\mid X=650)') + '.</li>'
        '<li>Verifica la ley de la varianza total para ' + f('Y') + ' con ' + f('X') + '.</li>'
        '<li>Acota ' + f(r'P(|Y-500|\ge200)') + ' con Chebyshev y compárala con el valor exacto.</li></ol>',
        '<ol type="a"><li>' + f(r'\mathbb E[Y\mid X=650]=500+0{,}6\cdot\tfrac{100}{100}(650-500)=590') + ' y ' + f(r'\mathrm{Var}(Y\mid X)=100^2(1-0{,}36)=6.400') + ': ' + f(r'Y\mid X=650\sim\mathcal N(590,\ 80^2)') + '.</li>'
        '<li>' + f(r'P\big(Z>\tfrac{600-590}{80}=0{,}125\big)=1-\Phi(0{,}125)\approx0{,}450') + '. Sin saber ' + f('X') + ' sería ' + f(r'1-\Phi(1)\approx0{,}159') + '.</li>'
        '<li>' + f(r'\mathbb E[\mathrm{Var}(Y\mid X)]=6.400') + ' (no depende de ' + f('x') + ') y ' + f(r'\mathrm{Var}(\mathbb E[Y\mid X])=\mathrm{Var}(0{,}6X)=0{,}36\cdot10^4=3.600') + '. Suman ' + f(r'10.000=\mathrm{Var}(Y)') + '. ✓</li>'
        '<li>Chebyshev: ' + f(r'\le10^4/200^2=0{,}25') + '. Exacto: ' + f(r'2(1-\Phi(2))\approx0{,}046') + '. La cota vale para cualquier distribución con esa varianza y por eso es cinco veces más grande.</li></ol>'),
    control('Problema 3: optimización con y sin restricciones',
        '<p>Sea ' + f(r'f(x,y)=x^2+2y^2') + '.</p>'
        '<ol type="a"><li>Minimiza ' + f('f') + ' sujeto a ' + f('x+y=3') + ' con un multiplicador de Lagrange y verifica que el multiplicador es la derivada del óptimo respecto del lado derecho.</li>'
        '<li>Sin restricción, ¿cuánto valen ' + f('L') + ', ' + f(r'\mu') + ' y ' + f(r'\kappa') + '? Haz un paso de descenso de gradiente con ' + f(r'\eta=1/L') + ' desde ' + f('(1,1)') + ' y compara la reducción de ' + f('f') + ' con la cota ' + f(r'1-\mu/L') + '.</li>'
        '<li>¿Qué hace un paso de Newton desde ' + f('(1,1)') + '?</li>'
        '<li>¿Cuál es la distribución de máxima entropía en ' + f(r'\{0,1,2\}') + ' con media 1? Justifica sin resolver ecuaciones.</li></ol>',
        '<ol type="a"><li>' + f(r'\mathcal L=x^2+2y^2-\lambda(x+y-3)') + ': ' + f(r'2x=\lambda') + ', ' + f(r'4y=\lambda') + ', así que ' + f('x=2y') + ', ' + f('y=1') + ', ' + f('x=2') + ', ' + f('f^*=6') + ', ' + f(r'\lambda=4') + '. Con lado derecho ' + f('c') + ': ' + f('x=2c/3') + ', ' + f('y=c/3') + ', ' + f(r'f^*=\tfrac23c^2') + ' y ' + f(r'df^*/dc=\tfrac43c=4') + ' en ' + f('c=3') + '. ✓</li>'
        '<li>Hessiano ' + f(r'\mathrm{diag}(2,4)') + ': ' + f('L=4') + ', ' + f(r'\mu=2') + ', ' + f(r'\kappa=2') + '. ' + f(r'x^+=x-\tfrac14(2x,\ 4y)=(0{,}5;\ 0)') + '. ' + f('f') + ' pasa de 3 a 0,25: se multiplica por ' + f(r'1/12\approx0{,}083') + ', mucho mejor que la cota 0,5 (la coordenada ' + f('y') + ', con curvatura ' + f('L') + ', se resuelve en un paso).</li>'
        '<li>' + f('f') + ' es cuadrática: el modelo de Taylor es exacto y Newton llega al mínimo ' + f('(0,0)') + ' en un paso: ' + f(r'(1,1)-\mathrm{diag}(\tfrac12,\tfrac14)(2,4)=(0,0)') + '.</li>'
        '<li>La uniforme ' + f(r'(\tfrac13,\tfrac13,\tfrac13)') + ': es la de máxima entropía sin restricción de media y ya tiene media 1, así que también es la óptima con la restricción (el multiplicador de la media vale 0).</li></ol>'),
])

# ============================================================ laboratorio
COLS = "cols = ['nem', 'paes_mat', 'asistencia', 'horas_estudio']\n"
BASE_LABP = EST + COLS + "d = df.dropna(subset=cols)\n"
l_lab = Lec('lab-previos', 'Laboratorio: tu propio solucionador de mínimos cuadrados',
            'Ecuaciones normales, QR y descenso de gradiente programados a mano, número de condición, convergencia contra la cota teórica, ridge elegido en validación y una sola evaluación final', 'Avanzado', [
    intro_lab('¿Cuánto se puede predecir el puntaje de <b>lectura</b> con el NEM, el puntaje de matemática, la asistencia y las horas de estudio? Responde con un modelo lineal que programes tú, verificando cada pieza numérica.',
              'separación entrenamiento/validación/prueba, estandarizar sin fugas, ecuaciones normales contra QR, número de condición, descenso de gradiente con paso 1/L y su tasa teórica, ridge con forma cerrada, '
              'elegir con validación, evaluar una vez en prueba y un intervalo bootstrap para el error.',
              '<b>La prueba se toca una sola vez, en el paso 5.</b> Las medias y desviaciones para estandarizar salen solo del entrenamiento, y λ se elige con validación.'),
    *pasos_lab(BASE_LABP, [
        dict(texto='<p>Separa al azar 60 % entrenamiento, 20 % validación y 20 % prueba (' + c('rng = np.random.default_rng(0)') + ', una permutación de las filas). Estandariza las cuatro variables con la media y la desviación (' + c('ddof=0') + ') del <b>entrenamiento</b> y agrega una columna de unos. '
                        'Guarda los tres tamaños.</p>',
             ini="""rng = np.random.default_rng(0)
perm = rng.permutation(len(d)); n = len(d); a, b = int(0.6 * n), int(0.8 * n)
tr, va, te = d.iloc[perm[:a]], d.iloc[perm[a:b]], d.iloc[perm[b:]]
media, desv = ...
matriz = lambda x: np.column_stack([np.ones(len(x)), ((x[cols] - media) / desv).to_numpy()])
Xtr, Xva, Xte = matriz(tr), matriz(va), matriz(te)
ytr, yva, yte = (x['paes_lec'].to_numpy(float) for x in (tr, va, te))
""",
             sol="""rng = np.random.default_rng(0)
perm = rng.permutation(len(d)); n = len(d); a, b = int(0.6 * n), int(0.8 * n)
tr, va, te = d.iloc[perm[:a]], d.iloc[perm[a:b]], d.iloc[perm[b:]]
media, desv = tr[cols].mean(), tr[cols].std(ddof=0)
matriz = lambda x: np.column_stack([np.ones(len(x)), ((x[cols] - media) / desv).to_numpy()])
Xtr, Xva, Xte = matriz(tr), matriz(va), matriz(te)
ytr, yva, yte = (x['paes_lec'].to_numpy(float) for x in (tr, va, te))
""",
             fin='resultado = [len(tr), len(va), len(te)]', pista="media, desv = tr[cols].mean(), tr[cols].std(ddof=0): solo del entrenamiento.", orden=True),
        dict(texto='<p>Resuelve los mínimos cuadrados de dos formas: ecuaciones normales (' + c('np.linalg.solve(X.T @ X, X.T @ y)') + ') y QR (' + c('np.linalg.qr') + ' y resolver ' + f(r'R\beta=Q^\top y') + '). '
                        'Calcula además ' + f(r'\kappa') + ' de la matriz sin estandarizar (unos y las cuatro variables crudas del entrenamiento), ' + f(r'\kappa(X_{tr})') + ' y ' + f(r'\kappa(X_{tr}^\top X_{tr})') + '. '
                        'Guarda ' + c('[β de QR (5), máx |β_normales − β_QR|, κ cruda, κ(X), κ(XᵀX)]') + '.</p>',
             ini="""b_norm = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
Q, R = np.linalg.qr(Xtr)
b_qr = ...
cruda = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(float)])
""",
             sol="""b_norm = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
Q, R = np.linalg.qr(Xtr)
b_qr = np.linalg.solve(R, Q.T @ ytr)
cruda = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(float)])
""",
             fin='resultado = list(b_qr) + [np.abs(b_norm - b_qr).max(), np.linalg.cond(cruda), np.linalg.cond(Xtr), np.linalg.cond(Xtr.T @ Xtr)]',
             pista='b_qr = np.linalg.solve(R, Q.T @ ytr) (R es triangular).', orden=True, rt=-1e-6),
        dict(texto='<p>Estandarizar bajó ' + f(r'\kappa') + ' de más de 10.000 a menos de 2, y por eso los dos métodos coinciden. Ahora el descenso de gradiente sobre la pérdida ' + f(r'\frac1n\lVert y-X\beta\rVert^2') + ', cuyo hessiano es ' + f(r'\frac2nX^\top X') + ': '
                        + f(r'L=2\lambda_{\max}(X^\top X/n)') + ' y ' + f(r'\mu=2\lambda_{\min}(X^\top X/n)') + '. Con ' + f(r'\eta=1/L') + ' desde cero, cuenta las iteraciones hasta que ' + f(r'\lVert\beta_k-\beta_{QR}\rVert<10^{-6}') + ' (a lo más 20.000) '
                        'y compáralas con la cota ' + f(r'k\ge\ln(\lVert\beta_{QR}\rVert/10^{-6})\,/\,(-\ln(1-\mu/L))') + '. Guarda ' + c('[iteraciones, cota, L/μ]') + '.</p>',
             ini="""nt = len(ytr)
lam = np.linalg.eigvalsh(Xtr.T @ Xtr / nt)
L, mu = 2 * lam.max(), 2 * lam.min()
beta = np.zeros(Xtr.shape[1])
for it in range(1, 20001):
    gradiente = ...
    beta = beta - gradiente / L
    if np.linalg.norm(beta - b_qr) < 1e-6:
        break
cota = np.log(np.linalg.norm(b_qr) / 1e-6) / (-np.log(1 - mu / L))
""",
             sol="""nt = len(ytr)
lam = np.linalg.eigvalsh(Xtr.T @ Xtr / nt)
L, mu = 2 * lam.max(), 2 * lam.min()
beta = np.zeros(Xtr.shape[1])
for it in range(1, 20001):
    gradiente = -2 / nt * Xtr.T @ (ytr - Xtr @ beta)
    beta = beta - gradiente / L
    if np.linalg.norm(beta - b_qr) < 1e-6:
        break
cota = np.log(np.linalg.norm(b_qr) / 1e-6) / (-np.log(1 - mu / L))
""",
             fin='resultado = [it, cota, L / mu]', pista='El gradiente de (1/n)‖y − Xβ‖² es −(2/n) Xᵀ(y − Xβ).', orden=True),
        dict(texto='<p>56 iteraciones, bajo la cota de 69: la teoría acierta el orden de magnitud. Ahora ridge sin penalizar el intercepto, ' + f(r'\hat\beta_\lambda=(X^\top X+n\lambda D)^{-1}X^\top y') + ' con ' + f(r'D=\mathrm{diag}(0,1,1,1,1)') + '. '
                        'Calcula el RMSE en <b>validación</b> para ' + f(r'\lambda\in\{0;\ 0{,}01;\ 0{,}1;\ 1;\ 10\}') + ' y elige el menor. Guarda ' + c('[5 RMSE, λ elegido]') + '.</p>',
             ini="""rmse = lambda X, y, b: np.sqrt(np.mean((y - X @ b) ** 2))
Dg = np.eye(Xtr.shape[1]); Dg[0, 0] = 0
lambdas = [0, 0.01, 0.1, 1, 10]
ridge = lambda l: np.linalg.solve(Xtr.T @ Xtr + nt * l * Dg, Xtr.T @ ytr)
errores = ...
mejor = lambdas[int(np.argmin(errores))]
""",
             sol="""rmse = lambda X, y, b: np.sqrt(np.mean((y - X @ b) ** 2))
Dg = np.eye(Xtr.shape[1]); Dg[0, 0] = 0
lambdas = [0, 0.01, 0.1, 1, 10]
ridge = lambda l: np.linalg.solve(Xtr.T @ Xtr + nt * l * Dg, Xtr.T @ ytr)
errores = [rmse(Xva, yva, ridge(l)) for l in lambdas]
mejor = lambdas[int(np.argmin(errores))]
""",
             fin='resultado = errores + [mejor]', pista='[rmse(Xva, yva, ridge(l)) for l in lambdas]', orden=True),
        dict(texto='<p>Gana ' + f(r'\lambda=0') + ': con 1.665 datos y 4 variables la varianza del estimador ya es baja y penalizar solo agrega sesgo. <b>Evaluación final, una sola vez</b>: calcula el RMSE en prueba del modelo elegido y el de predecir siempre la media del entrenamiento. '
                        'Guarda ' + c('[RMSE del modelo, RMSE de la media]') + '.</p>',
             ini="b_final = ridge(mejor)\nrmse_modelo = ...\nrmse_media = np.sqrt(np.mean((yte - ytr.mean()) ** 2))\n",
             sol="b_final = ridge(mejor)\nrmse_modelo = rmse(Xte, yte, b_final)\nrmse_media = np.sqrt(np.mean((yte - ytr.mean()) ** 2))\n",
             fin='resultado = [rmse_modelo, rmse_media]', pista='rmse(Xte, yte, b_final)', orden=True),
        dict(texto='<p>¿Cuánta incertidumbre tiene ese RMSE? Remuestrea con reposición los 556 residuos de prueba 1.000 veces (' + c('rng2 = np.random.default_rng(1)') + ', ' + c('rng2.choice') + ') y calcula el intervalo percentil del 95 %. '
                        'Esto no elige nada: solo describe la incertidumbre del número que ya reportaste. Guarda ' + c('[límite inferior, límite superior]') + '.</p>',
             ini="res = yte - Xte @ b_final\nrng2 = np.random.default_rng(1)\nboot = ...\n",
             sol="res = yte - Xte @ b_final\nrng2 = np.random.default_rng(1)\nboot = [np.sqrt(np.mean(rng2.choice(res, len(res)) ** 2)) for _ in range(1000)]\n",
             fin='resultado = list(np.percentile(boot, [2.5, 97.5]))', pista='[np.sqrt(np.mean(rng2.choice(res, len(res)) ** 2)) for _ in range(1000)]', orden=True, rt=0.002),
    ]),
], lab=True, fin='Tu informe: el modelo lineal con las cuatro variables predice el puntaje de lectura con un RMSE de unos 74 puntos en prueba (intervalo bootstrap de 70 a 78), contra 94 de predecir la media: explica una parte real pero modesta de la variación. '
               'En lo numérico: estandarizar bajó el número de condición de más de 10.000 a 2, QR y ecuaciones normales coinciden, el descenso de gradiente convergió en un número de pasos acorde a la cota (1 − μ/L)^k, y la regularización no ayudó. '
               'Recuerda que esto describe una asociación: no dice cuánto subiría la lectura si alguien estudia más horas.')

S.lecciones += [l_np, l_esp, l_sim, l_svd, l_cal, l_va, l_lim, l_num, l_gau, l_des, l_kkt, l_im, l_ctl, l_lab]
S.subtitulo = 'Álgebra lineal, cálculo, probabilidad, optimización, información y Python científico'
SECCION = S.ordenar()
