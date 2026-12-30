"""Aprendizaje no supervisado y minería de datos: amplía el curso antiguo con derivaciones, algoritmos y un laboratorio."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('nosupervisado')
for _l in S.lecciones:
    if _l.id == 'anomalias':
        _l.nivel = 'Intermedio'   # la versión panorama de anomalías es intermedia: queda antes de las lecciones avanzadas

EST = ("df = pd.read_csv('estudiantes.csv').dropna()\n"
       "X = df[['nem', 'paes_mat', 'paes_lec', 'asistencia', 'horas_estudio']]\n"
       "from sklearn.preprocessing import StandardScaler\n"
       "Z = StandardScaler().fit_transform(X)\n")
BLOBS = ("rng = np.random.default_rng(1)\n"
         "centros_v = np.array([[0, 0], [4, 0], [2, 3.5]])\n"
         "X = np.vstack([rng.normal(cv, 0.8, size=(100, 2)) for cv in centros_v])   # 300 puntos: 100 por grupo, en orden\n")

# ============================================================ k-medias a fondo
l_lloyd = Lec('lloyd', 'k-medias a fondo: por qué converge y cómo partir', 'La inercia como objetivo, el algoritmo de Lloyd como descenso por coordenadas y k-medias++', 'Básico', [
    ideas('k-medias minimiza la <b>inercia</b>: la suma de distancias al cuadrado de cada punto a su centro. El algoritmo de Lloyd alterna dos minimizaciones exactas, así que la inercia nunca sube.',
          'Como hay una cantidad finita de particiones, Lloyd termina en un número finito de pasos, pero en un <b>mínimo local</b> que depende de la partida.',
          '<b>k-medias++</b> elige los centros iniciales lejos unos de otros, con probabilidad proporcional a la distancia al cuadrado, y tiene garantía teórica de calidad.'),
    formula('El objetivo de k-medias', r'J(c,\mu) = \sum_{i=1}^{n}\lVert x_i-\mu_{c(i)}\rVert^2,\qquad c(i)\in\{1,\dots,k\},\ \mu_j\in\mathbb R^d',
            'Se minimiza a la vez en las asignaciones ' + f('c') + ' (discretas) y en los centros ' + f(r'\mu') + ' (continuos). Encontrar el mínimo global es NP-difícil incluso con ' + f('k=2') + ' (Aloise y coautores, 2009).')
    + receta('Algoritmo de Lloyd', ['Parte con ' + f('k') + ' centros (al azar o con k-medias++).',
        '<b>Asignación:</b> manda cada punto al centro más cercano.', '<b>Actualización:</b> mueve cada centro al promedio de sus puntos.',
        'Repite hasta que las asignaciones no cambien. Cada iteración cuesta ' + f(r'O(nkd)') + '.'])
    + deriv('Derivación: cada paso es una minimización exacta, y por eso la inercia baja', '<p><b>Asignación.</b> Con los centros fijos, ' + f('J') + ' es una suma de términos que dependen cada uno de una sola ' + f('c(i)') + '. Se minimiza cada término por separado eligiendo el centro más cercano.</p>'
        '<p><b>Actualización.</b> Con las asignaciones fijas, el término del grupo ' + f('j') + ' es ' + f(r'\sum_{i\in C_j}\lVert x_i-\mu_j\rVert^2') + '. Su gradiente es ' + f(r'-2\sum_{i\in C_j}(x_i-\mu_j)') + ', que se anula en ' + f(r'\mu_j=\bar x_j') + ', el promedio del grupo. Que es un mínimo se ve sin derivar:</p>'
        + F(r'\sum_{i\in C_j}\lVert x_i-\mu\rVert^2 = \sum_{i\in C_j}\lVert x_i-\bar x_j\rVert^2 + n_j\lVert\bar x_j-\mu\rVert^2 \ \ge\ \sum_{i\in C_j}\lVert x_i-\bar x_j\rVert^2,')
        + '<p>porque el término cruzado ' + f(r'2(\bar x_j-\mu)^\top\sum_{i}(x_i-\bar x_j)') + ' vale cero. <b>Encadenando</b> los dos pasos:</p>'
        + F(r'J(c^{(t+1)},\mu^{(t+1)}) \le J(c^{(t+1)},\mu^{(t)}) \le J(c^{(t)},\mu^{(t)}).')
        + '<p>La inercia es una sucesión no creciente y acotada por abajo. Además, cada partición determina sus centros, y hay finitas particiones: si la inercia no puede bajar estrictamente para siempre, el algoritmo se detiene. El punto final es un mínimo local (ninguno de los dos pasos lo mejora), no necesariamente el global.</p>')
    + '<h3>Varianza dentro y entre grupos</h3><p>La misma identidad aplicada a todos los datos da la descomposición de Huygens: la suma de cuadrados total no depende de los grupos, así que <b>minimizar la inercia es lo mismo que maximizar la dispersión entre grupos</b>.</p>'
    + formula('Descomposición de la suma de cuadrados', r'\underbrace{\sum_i\lVert x_i-\bar x\rVert^2}_{\text{total (fija)}} = \underbrace{\sum_j\sum_{i\in C_j}\lVert x_i-\bar x_j\rVert^2}_{\text{dentro (inercia)}} + \underbrace{\sum_j n_j\lVert\bar x_j-\bar x\rVert^2}_{\text{entre grupos}}')
    + receta('Partida con k-medias++ (Arthur y Vassilvitskii, 2007)', ['Elige el primer centro uniforme al azar entre los datos.',
        'Para cada punto calcula ' + f(r'D(x)') + ', la distancia al centro elegido más cercano.',
        'Elige el siguiente centro entre los datos con probabilidad ' + f(r'D(x)^2/\sum_{x^\prime} D(x^\prime)^2') + ': los puntos lejanos tienen más chance.',
        'Repite hasta tener ' + f('k') + ' centros y luego corre Lloyd. La inercia esperada queda a un factor ' + f(r'O(\log k)') + ' del óptimo.'])
    + ojo('k-medias supone grupos más o menos esféricos y de varianza parecida: es el límite de una mezcla de gaussianas con varianzas iguales que tienden a cero (ver <a href="../generativos/#em">mezclas de gaussianas y EM</a>). '
          'Si un grupo queda vacío, su promedio no existe: las implementaciones lo reubican en el punto peor representado. Y siempre conviene varias partidas (' + c('n_init') + ') y quedarse con la de menor inercia.'),
    demo("from sklearn.cluster import KMeans\n" + BLOBS + "for init in ['random', 'k-means++']:\n    J = [KMeans(3, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(30)]\n"
         "    print(f'{init:10s} inercia mínima {min(J):7.1f}  máxima {max(J):7.1f}  peores que el mínimo + 1: {sum(j > min(J) + 1 for j in J)} de 30')",
         'Treinta partidas con cada inicialización: con partida al azar alguna corrida queda en un mínimo local mucho peor; con k-medias++ todas llegan a la mejor inercia encontrada.', pkgs='scikit-learn'),
    Ej('<p>Programa el algoritmo de Lloyd desde cero con una partida mala (los tres centros iniciales salen del mismo grupo). Guarda la inercia de cada iteración, medida justo después del paso de asignación, y entrega '
       + c('[inercia_final, nunca_sube]') + '.</p>',
       BLOBS + """mu = X[[0, 1, 2]].copy()            # partida mala: los tres puntos son del primer grupo
inercias = []
for it in range(20):
    D = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)    # n × k distancias al cuadrado
    asig = ...                                               # centro más cercano de cada punto
    inercias.append(D[np.arange(len(X)), asig].sum())
    mu = ...                                                 # promedio de los puntos de cada grupo
resultado = [inercias[-1], bool(np.all(np.diff(inercias) <= 1e-9))]""",
       BLOBS + """mu = X[[0, 1, 2]].copy()            # partida mala: los tres puntos son del primer grupo
inercias = []
for it in range(20):
    D = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)    # n × k distancias al cuadrado
    asig = D.argmin(axis=1)                                  # centro más cercano de cada punto
    inercias.append(D[np.arange(len(X)), asig].sum())
    mu = np.array([X[asig == j].mean(axis=0) for j in range(3)])   # promedio de los puntos de cada grupo
resultado = [inercias[-1], bool(np.all(np.diff(inercias) <= 1e-9))]""",
       'asig = D.argmin(axis=1); mu = np.array([X[asig == j].mean(axis=0) for j in range(3)]).', orden=True),
    Ej('<p>Programa la partida de k-medias++ para ' + f('k=3') + ' sobre los mismos datos. El primer centro ya está sorteado; en cada vuelta calcula la probabilidad ' + c('p') + ' de elegir cada punto (proporcional a la distancia al cuadrado al centro elegido más cercano). '
       'No cambies las llamadas a ' + c('rng') + ' para que el sorteo coincida. Guarda la lista de los tres índices elegidos.</p>',
       BLOBS + """rng = np.random.default_rng(1)
idx = [int(rng.integers(len(X)))]          # primer centro: uniforme
for _ in range(2):
    D2 = ((X[:, None, :] - X[idx][None, :, :]) ** 2).sum(axis=2).min(axis=1)
    p = ...
    idx.append(int(rng.choice(len(X), p=p)))
resultado = idx""",
       BLOBS + """rng = np.random.default_rng(1)
idx = [int(rng.integers(len(X)))]          # primer centro: uniforme
for _ in range(2):
    D2 = ((X[:, None, :] - X[idx][None, :, :]) ** 2).sum(axis=2).min(axis=1)
    p = D2 / D2.sum()
    idx.append(int(rng.choice(len(X), p=p)))
resultado = idx""",
       'p = D2 / D2.sum(). Los puntos ya elegidos tienen D2 = 0 y no pueden salir de nuevo.', orden=True),
    '<p>Con esta semilla los tres índices caen en grupos distintos (0–99, 100–199 y 200–299), que es lo que busca k-medias++. No está garantizado: repitiendo con mil semillas pasa en unos 7 de cada 10 sorteos, contra un 22 % si eligieras los tres centros uniformes al azar.</p>',
    Ej('<p>Comprueba la descomposición de Huygens con los estudiantes estandarizados y ' + c('KMeans(4, n_init=10, random_state=0)') + '. Calcula los centros como el promedio de cada grupo según '
       + c('labels_') + ' y guarda ' + c('[total, dentro, entre]') + '. Debe cumplirse total = dentro + entre.</p>',
       EST + """from sklearn.cluster import KMeans
lab = KMeans(4, n_init=10, random_state=0).fit(Z).labels_
m = Z.mean(axis=0)
C = np.array([Z[lab == j].mean(axis=0) for j in range(4)])
n_j = np.bincount(lab)
total = ...
dentro = ...
entre = ...
resultado = [total, dentro, entre]""",
       EST + """from sklearn.cluster import KMeans
lab = KMeans(4, n_init=10, random_state=0).fit(Z).labels_
m = Z.mean(axis=0)
C = np.array([Z[lab == j].mean(axis=0) for j in range(4)])
n_j = np.bincount(lab)
total = ((Z - m) ** 2).sum()
dentro = ((Z - C[lab]) ** 2).sum()
entre = (n_j * ((C - m) ** 2).sum(axis=1)).sum()
resultado = [total, dentro, entre]""",
       'dentro usa C[lab] (el centro de cada punto); entre pondera cada distancia al cuadrado ‖C_j − m‖² por n_j.', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Corre Lloyd a mano en 1D con los puntos ' + f(r'\{0,2,4,9,11\}') + ', ' + f('k=2') + ' y centros iniciales ' + f(r'\mu=(0,2)') + '. Anota la inercia después de cada paso.',
         'Asignación: ' + f(r'\{0\},\{2,4,9,11\}') + ', ' + f('J=134') + '. Actualización: ' + f(r'\mu=(0;\,6{,}5)') + ', ' + f('J=53') + '. Asignación: ' + f(r'\{0,2\},\{4,9,11\}') + ', ' + f(r'J=36{,}75') + '. Actualización: ' + f(r'\mu=(1,8)') + ', ' + f('J=28') + '. '
         'Asignación: el 4 queda a 3 del 1 y a 4 del 8, pasa al primero: ' + f(r'\{0,2,4\},\{9,11\}') + ', ' + f('J=21') + '. Actualización: ' + f(r'\mu=(2,10)') + ', ' + f('J=10') + '. Nada cambia después: converge con ' + f('J=10') + '.'),
        ('Con los puntos ' + f(r'(0,0),(0,1),(10,0),(10,1)') + ' y ' + f('k=2') + ', muestra que los centros ' + f(r'(5,0)') + ' y ' + f(r'(5,1)') + ' son un punto fijo de Lloyd. Compara su inercia con la óptima.',
         'Cada punto de abajo está más cerca de ' + f(r'(5,0)') + ' y cada punto de arriba de ' + f(r'(5,1)') + '; los promedios de esos grupos vuelven a ser ' + f(r'(5,0),(5,1)') + '. Inercia ' + f(r'4\cdot25=100') + '. La partición izquierda/derecha tiene inercia ' + f(r'4\cdot0{,}25=1') + ': Lloyd puede quedar atrapado en una solución 100 veces peor.'),
        ('Demuestra que la inercia óptima con ' + f('k+1') + ' grupos nunca es mayor que con ' + f('k') + ' (por eso la inercia sola no sirve para elegir ' + f('k') + ').',
         'Toma la solución óptima con ' + f('k') + ' grupos y agrega un centro nuevo justo en un punto de datos. Ningún punto queda más lejos de su centro más cercano y ese punto pasa a distancia cero, así que esa configuración con ' + f('k+1') + ' centros tiene inercia ' + f(r'\le J^*_k') + '. El óptimo con ' + f('k+1') + ' es todavía menor o igual.'),
    ]),
    check([
        ('¿Por qué Lloyd nunca sube la inercia?', 'Porque cada paso minimiza exactamente J en un grupo de variables con el otro fijo: asignar al más cercano y luego poner cada centro en el promedio.'),
        ('¿Qué garantiza k-medias++ que no garantiza la partida al azar?', 'Una inercia esperada a un factor O(log k) del óptimo, gracias a elegir centros lejanos con probabilidad proporcional a D².'),
        ('Si la suma de cuadrados total está fija, ¿qué maximiza k-medias?', 'La suma de cuadrados entre grupos: centros lejos del promedio general, ponderados por tamaño.'),
    ]),
])

# ============================================================ jerárquico y DBSCAN
LUNAS = "from sklearn.datasets import make_moons\nXm, y = make_moons(400, noise=0.06, random_state=0)   # dos medias lunas entrelazadas\n"
l_jer = Lec('jerarquico', 'Más allá de k-medias: clustering jerárquico y DBSCAN', 'Enlaces simple, completo, promedio y de Ward; grupos por densidad con puntos núcleo y ruido', 'Intermedio', [
    ideas('El clustering <b>jerárquico aglomerativo</b> parte con cada punto como grupo y fusiona, paso a paso, los dos grupos más cercanos. El resultado es un árbol (dendrograma) que se corta a la altura que quieras.',
          'Todo depende de cómo se mide la distancia entre grupos: el <b>enlace</b>. Simple sigue formas alargadas pero encadena; completo y Ward prefieren grupos compactos.',
          '<b>DBSCAN</b> define grupos como regiones densas separadas por zonas vacías. No pide ' + f('k') + ', encuentra formas arbitrarias y marca el <b>ruido</b>.'),
    tabla(['enlace', 'distancia entre grupos A y B', 'tiende a'], [
        ['simple', f(r'\min_{a\in A,b\in B} d(a,b)'), 'formas alargadas; encadena grupos por un puente de puntos'],
        ['completo', f(r'\max_{a\in A,b\in B} d(a,b)'), 'grupos compactos de diámetro parecido'],
        ['promedio', f(r'\frac{1}{|A||B|}\sum_{a,b} d(a,b)'), 'un término medio'],
        ['Ward', 'aumento de la inercia al fusionar', 'grupos esféricos de tamaño parecido, como k-medias']])
    + formula('Costo de fusión de Ward', r'\Delta(A,B) = \mathrm{SSE}(A\cup B)-\mathrm{SSE}(A)-\mathrm{SSE}(B) = \frac{n_An_B}{n_A+n_B}\,\lVert\bar x_A-\bar x_B\rVert^2')
    + deriv('Derivación del costo de Ward', '<p>El promedio del grupo unido es ' + f(r'\bar x = (n_A\bar x_A+n_B\bar x_B)/(n_A+n_B)') + '. Por la descomposición de <a href="#lloyd">k-medias a fondo</a> aplicada a cada parte:</p>'
        + F(r'\mathrm{SSE}(A\cup B) = \mathrm{SSE}(A)+n_A\lVert\bar x_A-\bar x\rVert^2 + \mathrm{SSE}(B)+n_B\lVert\bar x_B-\bar x\rVert^2.')
        + '<p>Como ' + f(r'\bar x_A-\bar x = \frac{n_B}{n_A+n_B}(\bar x_A-\bar x_B)') + ' y ' + f(r'\bar x_B-\bar x = \frac{n_A}{n_A+n_B}(\bar x_B-\bar x_A)') + ':</p>'
        + F(r'\Delta = \frac{n_An_B^2 + n_Bn_A^2}{(n_A+n_B)^2}\lVert\bar x_A-\bar x_B\rVert^2 = \frac{n_An_B}{n_A+n_B}\lVert\bar x_A-\bar x_B\rVert^2.')
        + '<p>Ward fusiona en cada paso el par que menos sube la inercia: es una versión codiciosa de k-medias que además entrega toda la jerarquía.</p>')
    + '<p>El enlace simple tiene una propiedad bonita: sus grupos son los que quedan al cortar las aristas más largas del <b>árbol de expansión mínima</b> de los datos (Gower y Ross, 1969). Por eso un solo "puente" de puntos basta para unir dos grupos. '
      'La implementación directa cuesta ' + f(r'O(n^2)') + ' en memoria (la matriz de distancias), lo que limita el método a decenas de miles de puntos.</p>'
    + '<h3>DBSCAN (Ester y coautores, 1996)</h3><p>Con un radio ' + f(r'\varepsilon') + ' y un mínimo ' + f(r'm') + ' (' + c('min_samples') + ', que cuenta al propio punto):</p><ul>'
      '<li>Un punto es <b>núcleo</b> si tiene al menos ' + f('m') + ' puntos a distancia ' + f(r'\le\varepsilon') + '.</li>'
      '<li>Un punto es <b>borde</b> si no es núcleo pero está a distancia ' + f(r'\le\varepsilon') + ' de un núcleo.</li>'
      '<li>El resto es <b>ruido</b> (etiqueta −1).</li></ul><p>Un grupo es el conjunto de núcleos conectados por cadenas de vecinos a distancia ' + f(r'\le\varepsilon') + ', más sus bordes.</p>'
    + receta('Elegir ε con el gráfico de distancia k', ['Fija ' + f('m') + ' (una regla práctica: ' + f(r'm\ge d+1') + ', a menudo ' + f(r'2d') + ').',
        'Para cada punto calcula la distancia a su vecino número ' + f('m-1') + ' (sin contarse) y ordénalas.',
        'El "codo" de esa curva separa los puntos de zonas densas de los de zonas ralas: úsalo como ' + f(r'\varepsilon') + '.'])
    + ojo('DBSCAN usa un solo ' + f(r'\varepsilon') + ' para todo el espacio: si hay grupos de densidades muy distintas, no hay un valor que sirva para todos. OPTICS (Ankerst y coautores, 1999) y HDBSCAN (Campello y coautores, 2013) resuelven eso recorriendo todos los radios. '
          'Como todo método de distancias, hay que escalar las variables antes.'),
    demo(LUNAS + "from sklearn.neighbors import NearestNeighbors\nd, _ = NearestNeighbors(n_neighbors=5).fit(Xm).kneighbors(Xm)\nk_dist = np.sort(d[:, -1])\n"
         "print('distancia al 4.º vecino (percentiles 50, 90, 98, 100):', np.percentile(k_dist, [50, 90, 98, 100]).round(3))",
         'El gráfico de distancia k para las lunas: el 90 % de los puntos tiene su cuarto vecino a menos de 0,11 y el más aislado a 0,17, así que con ε = 0,2 todos los puntos de las lunas quedan conectados.', pkgs='scikit-learn'),
    Ej('<p>Comprueba numéricamente la fórmula de Ward con dos grupos al azar. Guarda ' + c('[delta_directo, delta_formula]') + '.</p>',
       """rng = np.random.default_rng(2)
A = rng.normal(0, 1, size=(30, 3))
B = rng.normal(2, 1, size=(20, 3))
def sse(M):
    return ((M - M.mean(axis=0)) ** 2).sum()
delta_directo = ...
delta_formula = ...
resultado = [delta_directo, delta_formula]""",
       """rng = np.random.default_rng(2)
A = rng.normal(0, 1, size=(30, 3))
B = rng.normal(2, 1, size=(20, 3))
def sse(M):
    return ((M - M.mean(axis=0)) ** 2).sum()
delta_directo = sse(np.vstack([A, B])) - sse(A) - sse(B)
delta_formula = len(A) * len(B) / (len(A) + len(B)) * ((A.mean(axis=0) - B.mean(axis=0)) ** 2).sum()
resultado = [delta_directo, delta_formula]""",
       'delta_directo = sse(np.vstack([A, B])) − sse(A) − sse(B).', orden=True),
    Ej('<p>Agrupa las dos lunas con cuatro métodos y mide el acuerdo con la verdad con el índice de Rand ajustado (1 = perfecto, 0 = azar; se ve en la lección siguiente). Guarda '
       + c('[ari_kmedias, ari_ward, ari_simple, ari_dbscan]') + ' usando ' + c('KMeans(2, n_init=10, random_state=0)') + ', ' + c('AgglomerativeClustering(2, linkage=...)') + ' y ' + c('DBSCAN(eps=0.2, min_samples=5)') + '.</p>',
       LUNAS + """from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score as ari
etiquetas = [
    KMeans(2, n_init=10, random_state=0).fit_predict(Xm),
    ...,
    ...,
    ...,
]
resultado = [ari(y, e) for e in etiquetas]""",
       LUNAS + """from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score as ari
etiquetas = [
    KMeans(2, n_init=10, random_state=0).fit_predict(Xm),
    AgglomerativeClustering(2, linkage='ward').fit_predict(Xm),
    AgglomerativeClustering(2, linkage='single').fit_predict(Xm),
    DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm),
]
resultado = [ari(y, e) for e in etiquetas]""",
       "AgglomerativeClustering(2, linkage='ward') y linkage='single'; DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm).", orden=True, pkgs='scikit-learn'),
    '<p>k-medias y Ward cortan las lunas por la mitad (ARI cerca de 0,25): buscan grupos redondos. El enlace simple y DBSCAN siguen la forma y aciertan. Pero basta un puente de pocos puntos entre las lunas para que el enlace simple las fusione; DBSCAN resiste porque esos puntos no forman una zona densa:</p>',
    demo(LUNAS + """from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score as ari
t = np.linspace(0, 1, 10)[:, None]
puente = np.array([0.0, 0.45]) * (1 - t) + np.array([0.95, 0.05]) * t     # 10 puntos en línea entre las lunas
X2 = np.vstack([Xm, puente])
simple = AgglomerativeClustering(2, linkage='single').fit_predict(X2)[:400]
dbs = DBSCAN(eps=0.2, min_samples=5).fit_predict(X2)[:400]
print('con el puente: ARI enlace simple', round(ari(y, simple), 2), ' ARI DBSCAN', round(ari(y, dbs), 2))""", 'Diez puntos en línea recta entre las lunas.', pkgs='scikit-learn'),
    Ej('<p>Cuenta a mano los puntos núcleo de DBSCAN con ' + f(r'\varepsilon=0{,}12') + ' y ' + f('m=8') + ' en las lunas: usa ' + c('NearestNeighbors(radius=0.12).radius_neighbors') + ', que incluye al propio punto. '
       'Guarda ' + c('[nucleos_a_mano, nucleos_sklearn, ruido_sklearn]') + ', con los dos últimos de ' + c('DBSCAN(eps=0.12, min_samples=8)') + '.</p>',
       LUNAS + """from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
vecinos = NearestNeighbors(radius=0.12).fit(Xm).radius_neighbors(Xm, return_distance=False)
nucleos_a_mano = ...
db = DBSCAN(eps=0.12, min_samples=8).fit(Xm)
resultado = [nucleos_a_mano, len(db.core_sample_indices_), ...]""",
       LUNAS + """from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
vecinos = NearestNeighbors(radius=0.12).fit(Xm).radius_neighbors(Xm, return_distance=False)
nucleos_a_mano = int(sum(len(v) >= 8 for v in vecinos))
db = DBSCAN(eps=0.12, min_samples=8).fit(Xm)
resultado = [nucleos_a_mano, len(db.core_sample_indices_), int((db.labels_ == -1).sum())]""",
       'Un punto es núcleo si len(v) >= 8; el ruido son las etiquetas −1.', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('En 1D, con los puntos ' + f(r'\{0,1,3,7,8\}') + ', arma el dendrograma con enlace simple y con enlace completo (alturas de cada fusión).',
         'Simple: ' + f(r'\{0,1\}') + ' a altura 1, ' + f(r'\{7,8\}') + ' a 1, ' + f(r'\{0,1,3\}') + ' a 2 y todo a 4 (de 3 a 7). '
         'Completo: ' + f(r'\{0,1\}') + ' y ' + f(r'\{7,8\}') + ' a 1; el 3 está a ' + f(r'\max(3,2)=3') + ' de ' + f(r'\{0,1\}') + ' y a ' + f(r'\max(4,5)=5') + ' de ' + f(r'\{7,8\}') + ', así que ' + f(r'\{0,1,3\}') + ' a 3; la última fusión es a ' + f('8') + ' (de 0 a 8).'),
        ('DBSCAN en 1D con ' + f(r'\{0;\ 0{,}5;\ 1;\ 1{,}5;\ 5;\ 5{,}4;\ 9\}') + ', ' + f(r'\varepsilon=0{,}6') + ' y ' + f('m=3') + ' (contando al propio punto). Clasifica cada punto.',
         'Vecindarios: 0 → {0; 0,5} (2, no núcleo); 0,5 → {0; 0,5; 1} (núcleo); 1 → {0,5; 1; 1,5} (núcleo); 1,5 → {1; 1,5} (no núcleo, pero vecino del núcleo 1: borde); 0 es borde por 0,5. '
         '5 y 5,4 tienen 2 vecinos y ningún núcleo cerca; 9 está solo. Un grupo {0; 0,5; 1; 1,5} y ruido {5; 5,4; 9}.'),
        ('Explica por qué cortar las ' + f('k-1') + ' aristas más largas del árbol de expansión mínima da los ' + f('k') + ' grupos del enlace simple.',
         'El enlace simple fusiona siempre el par de grupos con la arista más corta entre ellos, que es exactamente lo que hace el algoritmo de Kruskal al construir el árbol mínimo. Detenerse con ' + f('k') + ' grupos equivale a no agregar las ' + f('k-1') + ' últimas aristas de Kruskal, que son las más largas del árbol.'),
    ]),
    check([
        ('¿Qué enlace se parece más a k-medias y por qué?', 'Ward, porque fusiona el par que menos aumenta la inercia.'),
        ('¿Qué pasa con un punto aislado en DBSCAN?', 'Queda como ruido (−1): no es núcleo ni está cerca de uno.'),
        ('¿Cuándo falla DBSCAN?', 'Cuando hay grupos de densidades muy distintas: ningún ε único sirve para todos.'),
    ]),
])

# ============================================================ evaluar clustering
l_eval = Lec('evaluar-clusters', 'Evaluar un clustering: índices internos, externos y estabilidad', 'Silueta, Calinski–Harabasz, índice de Rand ajustado (con su derivación), información mutua y estabilidad', 'Intermedio', [
    ideas('Los índices <b>internos</b> (silueta, Davies–Bouldin, Calinski–Harabasz) miran solo los datos y los grupos: premian grupos compactos y separados, lo que favorece formas convexas.',
          'Los índices <b>externos</b> (Rand ajustado, información mutua normalizada) comparan con una partición de referencia. Sirven para validar métodos con datos donde sabes la respuesta, o para comparar dos clusterings entre sí.',
          'La <b>estabilidad</b> mide si los grupos reaparecen al cambiar la muestra: un grupo que desaparece con otra mitad de los datos no es un hallazgo.'),
    tabla(['índice', 'fórmula', 'mejor', 'cuidado'], [
        ['silueta', f(r's_i=\frac{b_i-a_i}{\max(a_i,b_i)}') + ', promedio', 'cerca de 1', 'castiga formas no convexas'],
        ['Calinski–Harabasz', f(r'\frac{B/(k-1)}{W/(n-k)}'), 'alto', 'B y W son las sumas de cuadrados entre y dentro'],
        ['Davies–Bouldin', f(r'\frac1k\sum_j\max_{l\ne j}\frac{s_j+s_l}{d(\mu_j,\mu_l)}'), 'bajo', f('s_j') + ': dispersión promedio del grupo'],
        ['Rand ajustado (ARI)', 'ver abajo', '1 (0 = azar)', 'puede ser negativo'],
        ['información mutua normalizada', f(r'\frac{I(U;V)}{\frac12[H(U)+H(V)]}'), '1', 'sin ajustar por azar sube con k']])
    + '<h3>Del índice de Rand al ajustado</h3><p>Dadas dos particiones ' + f('U') + ' y ' + f('V') + ' de los mismos ' + f('n') + ' puntos, el índice de Rand es la proporción de los ' + f(r'\binom n2') + ' pares en que ambas coinciden (los dos juntos o los dos separados). '
      'Su problema: con muchos grupos casi todos los pares están separados en ambas, y dos particiones al azar ya dan un Rand alto. Hubert y Arabie (1985) lo corrigieron restando lo esperado por azar.</p>'
    + formula('Índice de Rand ajustado', r'\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - \Big[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\Big]\Big/\binom n2}{\frac12\Big[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\Big] - \Big[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\Big]\Big/\binom n2}',
              f('n_{ij}') + ': puntos en el grupo ' + f('i') + ' de ' + f('U') + ' y ' + f('j') + ' de ' + f('V') + ' (tabla de contingencia); ' + f('a_i, b_j') + ': totales de fila y columna.')
    + deriv('Derivación: de dónde sale el término esperado', '<p>El numerador cuenta los pares juntos en ambas particiones, ' + f(r'\sum_{ij}\binom{n_{ij}}2') + ', y le resta su valor esperado si ' + f('V') + ' fuera una partición al azar con los mismos tamaños de grupo (modelo de permutación).</p>'
        + '<p>Toma un par que está junto en ' + f('U') + '. Si se reparten al azar las etiquetas de ' + f('V') + ' respetando los tamaños ' + f('b_j') + ', la probabilidad de que el par quede junto en ' + f('V') + ' es la fracción de pares que ' + f('V') + ' deja juntos: ' + f(r'\sum_j\binom{b_j}2\big/\binom n2') + '. '
          'Hay ' + f(r'\sum_i\binom{a_i}2') + ' pares juntos en ' + f('U') + ', y por linealidad de la esperanza:</p>'
        + F(r'\mathbb E\Big[\sum_{ij}\binom{n_{ij}}{2}\Big] = \sum_i\binom{a_i}{2}\cdot\frac{\sum_j\binom{b_j}{2}}{\binom n2}.')
        + '<p>El denominador es el máximo que podría alcanzar el numerador (se usa el promedio de ' + f(r'\sum_i\binom{a_i}2') + ' y ' + f(r'\sum_j\binom{b_j}2') + ' como cota) menos el mismo valor esperado. Así el ARI vale 1 con particiones idénticas y 0 en promedio con particiones al azar.</p>')
    + receta('Medir estabilidad', ['Parte los datos al azar en dos mitades A y B.', 'Ajusta el método en A y, por separado, en B.',
        'Usa ambos modelos para etiquetar <b>todos</b> los puntos (con ' + c('predict') + ').', 'Calcula el ARI entre las dos etiquetas: cerca de 1 es estable. Repite con varias particiones y para cada ' + f('k') + '.'])
    + ojo('Un índice interno alto no prueba que los grupos existan; solo que la partición es compacta según ese criterio. Y la silueta favorece a k-medias por construcción: con las lunas de la lección anterior, la partición correcta tiene peor silueta que la de k-medias. '
          'Para grupos de forma arbitraria existen índices basados en densidad, como DBCV (Moulavi y coautores, 2014).'),
    demo(EST + "from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_samples, calinski_harabasz_score, davies_bouldin_score\n"
         "idx = np.random.default_rng(0).choice(len(Z), 1000, replace=False)   # la silueta cuesta O(n²): basta una muestra\n"
         "for k in range(2, 6):\n    lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z)\n"
         "    s = silhouette_samples(Z[idx], lab[idx])\n"
         "    print(k, 'silueta por grupo', [round(float(s[lab[idx] == j].mean()), 2) for j in range(k)], ' CH', round(calinski_harabasz_score(Z, lab)), ' DB', round(davies_bouldin_score(Z, lab), 2))",
         'Silueta promedio de cada grupo, Calinski–Harabasz y Davies–Bouldin para varios k.', pkgs='scikit-learn'),
    Ej('<p>Implementa el ARI a partir de la tabla de contingencia (' + c('pd.crosstab') + ') y compáralo con ' + c('adjusted_rand_score') + '. Guarda ' + c('[ari_tuyo, ari_sklearn]') + '.</p>',
       """from sklearn.metrics import adjusted_rand_score
rng = np.random.default_rng(3)
u = rng.integers(0, 3, 200)
v = np.where(rng.random(200) < 0.7, u, rng.integers(0, 4, 200))   # v copia a u el 70 % de las veces
T = pd.crosstab(u, v).to_numpy()
def c2(x):
    return x * (x - 1) / 2
n = T.sum()
juntos = c2(T).sum()
sa, sb = c2(T.sum(axis=1)).sum(), c2(T.sum(axis=0)).sum()
esperado = ...
maximo = ...
resultado = [(juntos - esperado) / (maximo - esperado), adjusted_rand_score(u, v)]""",
       """from sklearn.metrics import adjusted_rand_score
rng = np.random.default_rng(3)
u = rng.integers(0, 3, 200)
v = np.where(rng.random(200) < 0.7, u, rng.integers(0, 4, 200))   # v copia a u el 70 % de las veces
T = pd.crosstab(u, v).to_numpy()
def c2(x):
    return x * (x - 1) / 2
n = T.sum()
juntos = c2(T).sum()
sa, sb = c2(T.sum(axis=1)).sum(), c2(T.sum(axis=0)).sum()
esperado = sa * sb / c2(n)
maximo = (sa + sb) / 2
resultado = [(juntos - esperado) / (maximo - esperado), adjusted_rand_score(u, v)]""",
       'esperado = sa·sb / C(n, 2); maximo = (sa + sb)/2.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Muestra por qué hace falta ajustar: compara dos particiones <b>totalmente al azar</b> de 1.000 puntos en 10 grupos. Guarda ' + c('[rand, ari]') + ' con ' + c('rand_score') + ' y ' + c('adjusted_rand_score') + '.</p>',
       """from sklearn.metrics import rand_score, adjusted_rand_score
rng = np.random.default_rng(4)
u = rng.integers(0, 10, 1000)
v = rng.integers(0, 10, 1000)
resultado = ...""",
       """from sklearn.metrics import rand_score, adjusted_rand_score
rng = np.random.default_rng(4)
u = rng.integers(0, 10, 1000)
v = rng.integers(0, 10, 1000)
resultado = [rand_score(u, v), adjusted_rand_score(u, v)]""",
       'resultado = [rand_score(u, v), adjusted_rand_score(u, v)].', orden=True, rt=-0.005, pkgs='scikit-learn'),
    '<p>El Rand sin ajustar da cerca de 0,82 aunque las particiones no tienen nada que ver: la mayoría de los pares está separada en ambas por puro azar. El ARI da prácticamente 0.</p>',
    Ej('<p>Mide la estabilidad de k-medias en los estudiantes para ' + f('k=2,\\dots,5') + ': parte en dos mitades con ' + c('rng.permutation') + ', ajusta ' + c('KMeans(k, n_init=10, random_state=0)') + ' en cada mitad, etiqueta todos los puntos con ambos modelos y guarda la lista de ARI.</p>',
       EST + """from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
rng = np.random.default_rng(0)
perm = rng.permutation(len(Z))
A, B = perm[:len(Z) // 2], perm[len(Z) // 2:]
estab = []
for k in range(2, 6):
    mA = KMeans(k, n_init=10, random_state=0).fit(Z[A])
    mB = ...
    estab.append(...)
resultado = estab""",
       EST + """from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
rng = np.random.default_rng(0)
perm = rng.permutation(len(Z))
A, B = perm[:len(Z) // 2], perm[len(Z) // 2:]
estab = []
for k in range(2, 6):
    mA = KMeans(k, n_init=10, random_state=0).fit(Z[A])
    mB = KMeans(k, n_init=10, random_state=0).fit(Z[B])
    estab.append(adjusted_rand_score(mA.predict(Z), mB.predict(Z)))
resultado = estab""",
       'mB se ajusta con Z[B]; el ARI compara mA.predict(Z) con mB.predict(Z).', orden=True, rt=0.01, pkgs='scikit-learn'),
    '<p>Con ' + f('k') + ' de 2 a 4 las dos mitades producen casi la misma partición (ARI cerca de 0,85). Con ' + f('k=5') + ' el acuerdo cae a 0,5: el quinto grupo depende de qué estudiantes tocaron en la muestra. Junto con las siluetas bajas (cerca de 0,2), la lectura honesta es que estos datos no tienen grupos marcados, y que cualquier segmentación es una partición útil de un continuo, no un descubrimiento.</p>',
    propuestos([
        ('Dos particiones de 6 puntos tienen la tabla de contingencia ' + f(r'\begin{pmatrix}2&1\\0&3\end{pmatrix}') + '. Calcula el ARI.',
         f(r'\sum\binom{n_{ij}}2 = 1+0+0+3 = 4') + '; filas ' + f('(3,3)') + ': ' + f(r'\sum\binom{a_i}2=6') + '; columnas ' + f('(2,4)') + ': ' + f(r'\sum\binom{b_j}2 = 1+6=7') + '; ' + f(r'\binom62=15') + '. '
         'Esperado ' + f(r'6\cdot7/15=2{,}8') + ', máximo ' + f(r'6{,}5') + ': ' + f(r'\mathrm{ARI} = (4-2{,}8)/(6{,}5-2{,}8) = 1{,}2/3{,}7\approx 0{,}324') + '.'),
        ('En 1D, el punto 0 está en el grupo ' + f(r'\{0,1,2\}') + ' y el grupo vecino es ' + f(r'\{5,6\}') + '. Calcula su silueta.',
         f(r'a = (1+2)/2 = 1{,}5') + ' (distancia promedio a los otros miembros de su grupo), ' + f(r'b=(5+6)/2=5{,}5') + ', ' + f(r's = (5{,}5-1{,}5)/5{,}5 \approx 0{,}727') + '.'),
        ('Explica por qué la partición correcta de dos lunas entrelazadas tiene peor silueta que la de k-medias.',
         'La silueta compara la distancia promedio a tu grupo con la del grupo vecino. En una luna, los puntos de un extremo están lejos de los del otro extremo de su misma luna y cerca de la otra luna, así que ' + f('a') + ' es grande y ' + f('b') + ' chico. '
         'k-medias corta por una recta que hace grupos compactos, justo lo que la silueta premia.'),
    ]),
    check([
        ('¿Por qué el índice de Rand sin ajustar engaña con muchos grupos?', 'Porque casi todos los pares quedan separados en ambas particiones por azar, y eso cuenta como acuerdo.'),
        ('¿Qué valor tiene el ARI de dos particiones independientes?', 'Cerca de 0 en promedio (puede salir levemente negativo).'),
        ('¿Para qué sirve medir estabilidad si no hay etiquetas?', 'Para saber si los grupos son una propiedad de la población o un accidente de la muestra.'),
    ]),
])

# ============================================================ PCA derivado y kernel PCA
CIRC = "from sklearn.datasets import make_circles\nXc, yc = make_circles(300, factor=0.3, noise=0.05, random_state=0)   # dos círculos concéntricos\n"
l_pca = Lec('pca-derivado', 'PCA derivado y su versión con kernels', 'Máxima varianza ⇒ vector propio, error de reconstrucción, SVD, Eckart–Young y kernel PCA', 'Intermedio', [
    ideas('La primera componente principal es la dirección de <b>máxima varianza</b>; resolver ese problema con un multiplicador de Lagrange da que es el vector propio de la covarianza con mayor valor propio, y la varianza capturada es ese valor propio.',
          'Maximizar la varianza proyectada es lo mismo que <b>minimizar el error de reconstrucción</b>, y el error con ' + f('k') + ' componentes es la suma de los valores propios descartados.',
          'Con la SVD de los datos centrados ' + f(r'X=U\Sigma V^\top') + ' sale todo: direcciones ' + f('V') + ', puntajes ' + f(r'U\Sigma') + ' y valores propios ' + f(r'\sigma_j^2/(n-1)') + '. <b>Kernel PCA</b> hace lo mismo con la matriz de productos internos, que se puede reemplazar por un kernel.'),
    '<p>Repasa primero <a href="../previos/#propios">valores propios y SVD</a>. Aquí ' + f('X') + ' es la matriz ' + f(r'n\times d') + ' de datos ya centrados (cada columna con media 0) y ' + f(r'S=X^\top X/(n-1)') + ' su covarianza.</p>'
    + formula('Primera componente', r'w_1 = \arg\max_{\lVert w\rVert=1} \operatorname{Var}(Xw) = \arg\max_{\lVert w\rVert=1} w^\top S\,w \quad\Longrightarrow\quad S\,w_1=\lambda_1w_1,\ \ \operatorname{Var}(Xw_1)=\lambda_1')
    + deriv('Derivación: máxima varianza da un vector propio', '<p>La varianza de las proyecciones ' + f(r'z_i=w^\top x_i') + ' es ' + f(r'\frac1{n-1}\sum_i(w^\top x_i)^2 = w^\top S w') + ' (las ' + f('z_i') + ' tienen media 0 porque los datos están centrados). Sin la restricción ' + f(r'\lVert w\rVert=1') + ' bastaría agrandar ' + f('w') + '. Con el lagrangiano:</p>'
        + F(r'\mathcal L(w,\lambda)=w^\top Sw-\lambda(w^\top w-1),\qquad \nabla_w\mathcal L = 2Sw-2\lambda w = 0 \ \Longrightarrow\ Sw=\lambda w.')
        + '<p>Todo punto estacionario es un vector propio, y en él la varianza vale ' + f(r'w^\top Sw=\lambda w^\top w=\lambda') + '. El máximo es el mayor valor propio. Para la segunda componente se agrega la restricción ' + f(r'w^\top w_1=0') + '; un segundo multiplicador sale cero (multiplicando la condición por ' + f(r'w_1^\top') + ') y queda otra vez ' + f(r'Sw=\lambda w') + ', ahora con el segundo valor propio. Por inducción, las ' + f('k') + ' primeras componentes son los ' + f('k') + ' vectores propios principales.</p>')
    + formula('Error de reconstrucción con k componentes', r'\sum_{i=1}^n\big\lVert x_i - W_kW_k^\top x_i\big\rVert^2 = (n-1)\sum_{j>k}\lambda_j,\qquad W_k=[w_1,\dots,w_k]')
    + deriv('Derivación: máxima varianza = mínimo error', '<p>' + f(r'W_kW_k^\top x') + ' es la proyección ortogonal de ' + f('x') + ' sobre el subespacio. Por Pitágoras, ' + f(r'\lVert x\rVert^2 = \lVert W_kW_k^\top x\rVert^2 + \lVert x-W_kW_k^\top x\rVert^2') + ', y ' + f(r'\lVert W_kW_k^\top x\rVert^2=\lVert W_k^\top x\rVert^2') + '. Sumando sobre los datos:</p>'
        + F(r'\underbrace{\sum_i\lVert x_i\rVert^2}_{(n-1)\operatorname{tr}S} = (n-1)\operatorname{tr}(W_k^\top SW_k) + \text{error}.')
        + '<p>El lado izquierdo no depende de ' + f('W_k') + ': minimizar el error es maximizar la varianza proyectada ' + f(r'\operatorname{tr}(W_k^\top SW_k)') + ', que con los vectores propios vale ' + f(r'\lambda_1+\dots+\lambda_k') + '. Como ' + f(r'\operatorname{tr}S=\sum_j\lambda_j') + ', el error es ' + f(r'(n-1)\sum_{j>k}\lambda_j') + '.</p>')
    + '<h3>La conexión con la SVD</h3><p>Si ' + f(r'X=U\Sigma V^\top') + ', entonces ' + f(r'S = V\frac{\Sigma^2}{n-1}V^\top') + ': las columnas de ' + f('V') + ' son las direcciones principales y ' + f(r'\lambda_j=\sigma_j^2/(n-1)') + '. Los puntajes son ' + f(r'XV=U\Sigma') + '. '
      'El teorema de <b>Eckart–Young</b> (1936) dice que ' + f(r'U_k\Sigma_kV_k^\top') + ' es la mejor aproximación de rango ' + f('k') + ' de ' + f('X') + ' en norma de Frobenius: es el mismo resultado visto como matriz. En la práctica se usa la SVD, que es más estable que formar ' + f(r'X^\top X') + '.</p>'
    + '<p>PCA también tiene versión probabilística, con verosimilitud y todo (ver <a href="../generativos/#elbo">PCA probabilístico</a>).</p>'
    + '<h3>El truco dual y kernel PCA</h3><p>' + f(r'X^\top X') + ' (' + f(r'd\times d') + ') y ' + f(r'K=XX^\top') + ' (' + f(r'n\times n') + ', productos internos entre datos) tienen los mismos valores propios no nulos: si ' + f(r'Ku=\mu u') + ', entonces ' + f(r'X^\top X(X^\top u)=\mu(X^\top u)') + '. '
      'Así PCA se puede escribir solo con productos internos ' + f(r'\langle x_i,x_j\rangle') + '. Schölkopf, Smola y Müller (1998) los reemplazaron por un <b>kernel</b> ' + f(r'k(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle') + ': es PCA en un espacio de características ' + f(r'\phi') + ' que nunca se calcula.</p>'
    + receta('Kernel PCA', ['Calcula ' + f(r'K_{ij}=k(x_i,x_j)') + ', por ejemplo RBF: ' + f(r'e^{-\gamma\lVert x_i-x_j\rVert^2}') + '.',
        'Céntralo en el espacio de características: ' + f(r'\tilde K = K - \mathbf 1_nK - K\mathbf 1_n + \mathbf 1_nK\mathbf 1_n') + ', con ' + f(r'\mathbf 1_n') + ' la matriz de unos dividida por ' + f('n') + '.',
        'Saca los vectores propios unitarios ' + f(r'u_j') + ' y valores propios ' + f(r'\mu_j') + ' de ' + f(r'\tilde K') + ', de mayor a menor.',
        'El puntaje del dato ' + f('i') + ' en la componente ' + f('j') + ' es ' + f(r'\sqrt{\mu_j}\,u_{ij}') + ' (lo mismo que ' + f(r'U\Sigma') + ' en el caso lineal).'])
    + ojo('El signo de cada componente es arbitrario (' + f('w') + ' y ' + f('-w') + ' son igual de buenos): no compares componentes de dos programas sin alinear el signo. Y escala las variables antes, salvo que estén en las mismas unidades: PCA de los datos crudos es PCA de las unidades.'),
    demo(CIRC + "from sklearn.decomposition import PCA, KernelPCA\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import cross_val_score\n"
         "for nombre, Zc in [('originales', Xc), ('PCA lineal', PCA(1).fit_transform(Xc)), ('kernel PCA (1 comp.)', KernelPCA(1, kernel='rbf', gamma=2).fit_transform(Xc))]:\n"
         "    print(f'{nombre:22s} exactitud de una logística: {cross_val_score(LogisticRegression(), Zc, yc, cv=5).mean():.2f}')",
         'Dos círculos concéntricos: ninguna recta los separa, pero la primera componente de kernel PCA sí. (Kernel PCA aquí no ve las etiquetas: solo encuentra la estructura.)', pkgs='scikit-learn'),
    Ej('<p>Calcula los valores propios de la covarianza de los estudiantes estandarizados de dos formas y comprueba que coinciden. Ya está la versión con ' + c('eigh') + '; completa la versión con la SVD de ' + c('Zc') + ' y guárdala.</p>',
       EST + """Zc = Z - Z.mean(axis=0)
n = len(Zc)
lam_eig = np.linalg.eigh(np.cov(Zc.T))[0][::-1]     # de mayor a menor
s = np.linalg.svd(Zc, compute_uv=False)
lam_svd = ...
print(lam_eig)
resultado = lam_svd""",
       EST + """Zc = Z - Z.mean(axis=0)
n = len(Zc)
lam_eig = np.linalg.eigh(np.cov(Zc.T))[0][::-1]     # de mayor a menor
s = np.linalg.svd(Zc, compute_uv=False)
lam_svd = s ** 2 / (n - 1)
print(lam_eig)
resultado = lam_svd""",
       'λ_j = σ_j² / (n − 1).', orden=True, pkgs='scikit-learn'),
    Ej('<p>Reconstruye los datos con las dos primeras componentes y comprueba la fórmula del error. Guarda ' + c('[error_directo, error_formula]') + '.</p>',
       EST + """Zc = Z - Z.mean(axis=0)
n = len(Zc)
U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
lam = s ** 2 / (n - 1)
W = Vt[:2].T                         # d × 2: dos direcciones principales
Zhat = ...                           # proyección sobre el subespacio
error_directo = ((Zc - Zhat) ** 2).sum()
error_formula = ...
resultado = [error_directo, error_formula]""",
       EST + """Zc = Z - Z.mean(axis=0)
n = len(Zc)
U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
lam = s ** 2 / (n - 1)
W = Vt[:2].T                         # d × 2: dos direcciones principales
Zhat = Zc @ W @ W.T                  # proyección sobre el subespacio
error_directo = ((Zc - Zhat) ** 2).sum()
error_formula = (n - 1) * lam[2:].sum()
resultado = [error_directo, error_formula]""",
       'Zhat = Zc @ W @ W.T; el error de la fórmula es (n − 1) por la suma de los valores propios descartados.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Programa kernel PCA con kernel RBF (' + f(r'\gamma=2') + ') sobre los círculos y compáralo con ' + c("KernelPCA(2, kernel='rbf', gamma=2, eigen_solver='dense')") + '. Como el signo es arbitrario, guarda los <b>valores absolutos</b> de tus puntajes de los primeros 5 puntos (10 números).</p>',
       CIRC + """from scipy.spatial.distance import cdist
K = np.exp(-2 * cdist(Xc, Xc, 'sqeuclidean'))
n = len(K)
Un = np.ones((n, n)) / n
Kt = ...                                   # kernel centrado
mu, u = np.linalg.eigh(Kt)
mu, u = mu[::-1][:2], u[:, ::-1][:, :2]    # dos mayores
puntajes = ...
resultado = np.abs(puntajes[:5]).ravel()""",
       CIRC + """from scipy.spatial.distance import cdist
K = np.exp(-2 * cdist(Xc, Xc, 'sqeuclidean'))
n = len(K)
Un = np.ones((n, n)) / n
Kt = K - Un @ K - K @ Un + Un @ K @ Un     # kernel centrado
mu, u = np.linalg.eigh(Kt)
mu, u = mu[::-1][:2], u[:, ::-1][:, :2]    # dos mayores
puntajes = u * np.sqrt(mu)
resultado = np.abs(puntajes[:5]).ravel()""",
       'Kt = K − Un K − K Un + Un K Un; puntajes = u * np.sqrt(mu).', orden=True, rt=0.01, pkgs='scipy'),
    demo(CIRC + "from scipy.spatial.distance import cdist\nfrom sklearn.decomposition import KernelPCA\n"
         "ref = KernelPCA(2, kernel='rbf', gamma=2, eigen_solver='dense').fit_transform(Xc)\nprint(np.abs(ref[:5]).round(4))",
         'Los mismos puntajes según scikit-learn, para comparar con los tuyos.', pkgs='scikit-learn'),
    propuestos([
        ('La covarianza de dos variables es ' + f(r'S=\begin{pmatrix}3&1\\1&3\end{pmatrix}') + '. Encuentra las componentes principales y qué fracción de la varianza explica la primera.',
         f(r'\det(S-\lambda I)=(3-\lambda)^2-1=0\Rightarrow\lambda=4,\ 2') + '. Vectores propios ' + f(r'(1,1)/\sqrt2') + ' para 4 y ' + f(r'(1,-1)/\sqrt2') + ' para 2. La primera explica ' + f(r'4/6\approx 66{,}7\,\%') + '.'),
        ('Demuestra que si ' + f(r'XX^\top u=\mu u') + ' con ' + f(r'\mu>0') + ', entonces ' + f(r'v=X^\top u/\sqrt{\mu}') + ' es un vector propio unitario de ' + f(r'X^\top X') + ' con el mismo valor propio, y que el puntaje ' + f(r'Xv') + ' es ' + f(r'\sqrt\mu\,u') + '.',
         f(r'X^\top X(X^\top u) = X^\top(XX^\top u) = \mu X^\top u') + '. Norma: ' + f(r'\lVert X^\top u\rVert^2 = u^\top XX^\top u = \mu') + ' (con ' + f('u') + ' unitario), así que ' + f('v') + ' es unitario. Puntaje: ' + f(r'Xv = XX^\top u/\sqrt\mu = \mu u/\sqrt\mu = \sqrt\mu\,u') + '. Esto justifica el último paso de la receta de kernel PCA.'),
        ('¿Qué da kernel PCA con el kernel lineal ' + f(r'k(x,y)=x^\top y') + '? ¿Y por qué el centrado ' + f(r'\tilde K') + ' es necesario con un kernel no lineal?',
         'Con el kernel lineal, ' + f(r'\tilde K = X_cX_c^\top') + ' y kernel PCA entrega exactamente los puntajes de PCA (hasta el signo), por el problema anterior. Con un kernel no lineal no se pueden centrar los ' + f(r'\phi(x_i)') + ' directamente porque no se calculan; la fórmula de ' + f(r'\tilde K') + ' es el producto interno de los ' + f(r'\phi(x_i)-\bar\phi') + ' escrito solo con ' + f('K') + '.'),
    ]),
    check([
        ('¿Qué mide el valor propio λ_j?', 'La varianza de los datos proyectados sobre la componente j.'),
        ('¿Por qué conviene la SVD en vez de diagonalizar XᵀX?', 'Porque evita formar XᵀX, que eleva al cuadrado el número de condición y pierde precisión.'),
        ('¿Qué ventaja tiene kernel PCA y qué precio paga?', 'Encuentra estructura no lineal; a cambio trabaja con una matriz n × n (memoria y tiempo crecen con n² y n³) y no da direcciones interpretables en las variables originales.'),
    ]),
])

# ============================================================ Apriori a fondo
CANASTAS = """rng = np.random.default_rng(0)
items = ['pan', 'mantequilla', 'leche', 'café', 'azúcar', 'cerveza', 'papas fritas', 'bebida', 'pañales', 'toallitas', 'fruta', 'yogur']
base = np.array([0.35, 0.10, 0.40, 0.20, 0.10, 0.15, 0.12, 0.25, 0.06, 0.05, 0.30, 0.20])
n = 2000
M = rng.random((n, len(items))) < base          # 2.000 canastas: cada producto entra con su probabilidad base
def asociar(si, entonces, p):                    # regla plantada: quien lleva 'si' agrega 'entonces' con prob. p
    M[:, items.index(entonces)] |= M[:, items.index(si)] & (rng.random(n) < p)
asociar('pan', 'mantequilla', 0.5); asociar('cerveza', 'papas fritas', 0.5); asociar('pañales', 'toallitas', 0.6)
asociar('café', 'azúcar', 0.4); asociar('fruta', 'yogur', 0.3)
"""
l_apriori = Lec('apriori', 'Apriori a fondo: conjuntos frecuentes y medidas de interés', 'Antimonotonía, generación y poda de candidatos, reglas, lift, leverage y convicción', 'Intermedio', [
    ideas('Con ' + f('m') + ' productos hay ' + f(r'2^m-1') + ' conjuntos posibles: no se pueden contar todos. Apriori explota que el soporte es <b>antimonótono</b>: si un conjunto no es frecuente, ninguno que lo contenga lo es.',
          'El algoritmo avanza por tamaños: con los frecuentes de tamaño ' + f('k-1') + ' arma candidatos de tamaño ' + f('k') + ', poda los que tienen algún subconjunto no frecuente y solo cuenta los que sobreviven.',
          'Una regla con confianza alta puede ser trivial si el consecuente es popular. El <b>lift</b>, el <b>leverage</b> y la <b>convicción</b> comparan contra lo esperado por independencia.'),
    formula('Antimonotonía del soporte', r'X\subseteq Y \ \Longrightarrow\ \mathrm{sop}(Y)\le\mathrm{sop}(X)',
            'Toda canasta que contiene a Y contiene a X, así que Y aparece en a lo más tantas canastas como X. Por contrarrecíproco: si X no es frecuente, Y tampoco.')
    + receta('Apriori (Agrawal y Srikant, 1994)', ['Cuenta el soporte de cada producto y quédate con los frecuentes: ' + f('L_1') + '.',
        '<b>Unir:</b> combina pares de conjuntos de ' + f('L_{k-1}') + ' (ordenados) que comparten los primeros ' + f('k-2') + ' elementos; cada par da un candidato de tamaño ' + f('k') + '.',
        '<b>Podar:</b> descarta un candidato si alguno de sus subconjuntos de tamaño ' + f('k-1') + ' no está en ' + f('L_{k-1}') + ' (no puede ser frecuente).',
        '<b>Contar:</b> recorre los datos una vez para el soporte de los candidatos que quedan; los frecuentes forman ' + f('L_k') + '.',
        'Repite hasta que no quede ningún frecuente. Luego, de cada conjunto frecuente ' + f('Z') + ', genera las reglas ' + f(r'X\to Z\setminus X') + ' con confianza suficiente.'])
    + formula('Medidas de una regla A → B', r'\mathrm{conf}=\frac{\mathrm{sop}(A\cup B)}{\mathrm{sop}(A)},\quad \mathrm{lift}=\frac{\mathrm{conf}}{\mathrm{sop}(B)},\quad \mathrm{leverage}=\mathrm{sop}(A\cup B)-\mathrm{sop}(A)\,\mathrm{sop}(B),\quad \mathrm{conv}=\frac{1-\mathrm{sop}(B)}{1-\mathrm{conf}}',
              'Con independencia: lift = 1, leverage = 0 y convicción = 1. El lift y el leverage son simétricos en A y B; la confianza y la convicción no.')
    + deriv('Por qué basta mirar reglas de un mismo conjunto frecuente, y una poda para ellas', '<p>Una regla ' + f(r'X\to Y') + ' tiene soporte ' + f(r'\mathrm{sop}(X\cup Y)') + ': si debe ser frecuente, ' + f(r'Z=X\cup Y') + ' está en la lista de frecuentes y ' + f(r'\mathrm{sop}(X)') + ' ya se contó (por antimonotonía, ' + f('X') + ' también es frecuente). No hay que volver a leer los datos.</p>'
        + '<p>Dentro de un mismo ' + f('Z') + ', ' + f(r'\mathrm{conf}(X\to Z\setminus X)=\mathrm{sop}(Z)/\mathrm{sop}(X)') + '. Si achicas el antecedente, ' + f(r'X^\prime\subset X') + ', entonces ' + f(r'\mathrm{sop}(X^\prime)\ge\mathrm{sop}(X)') + ' y la confianza baja o se mantiene. '
          'Así, si ' + f(r'X\to Z\setminus X') + ' no alcanza la confianza mínima, ninguna regla con un antecedente más chico (y consecuente más grande) la alcanza: la misma idea de poda sirve para las reglas.</p>')
    + '<p>Apriori recorre los datos una vez por nivel. FP-growth (Han, Pei y Yin, 2000) evita generar candidatos comprimiendo las canastas en un árbol de prefijos, y suele ser mucho más rápido cuando hay conjuntos frecuentes largos.</p>'
    + ojo('Con miles de reglas, varias tendrán lift alto por azar, sobre todo con soporte bajo: es el problema de las <a href="../estadistica/#multiples">pruebas múltiples</a>. Exige un soporte mínimo razonable, mira el número de canastas que respaldan cada regla y, si puedes, valida las reglas en un período distinto. '
          'Y una regla es una asociación, no un efecto causal: poner la mantequilla junto al pan no garantiza vender más.'),
    demo("""det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv')
m = det.merge(prod, left_on='producto_id', right_on='id')
B = pd.crosstab(m['pedido_id'], m['categoria']).clip(upper=1).astype(bool)
print('productos por pedido:', B.sum(axis=1).value_counts().sort_index().to_dict())
import itertools
for a, b in itertools.combinations(B.columns, 2):
    print(f'{a:12s} {b:12s} lift {(B[a] & B[b]).mean() / (B[a].mean() * B[b].mean()):.2f}')""",
         'En la tienda del sitio, todos los pares de categorías tienen lift menor que 1. No es que se "repelan": casi todos los pedidos traen una o dos categorías, así que llevar una deja menos espacio para otra. El lift se lee siempre con el contexto de cómo se arman las canastas.'),
    Ej('<p>En canastas sintéticas de un supermercado con algunas asociaciones plantadas, calcula las medidas de las reglas pan → mantequilla y mantequilla → pan. Guarda '
       + c('[conf_pm, conf_mp, lift, leverage, conv_pm]') + '.</p>',
       CANASTAS + """pan, man = M[:, items.index('pan')], M[:, items.index('mantequilla')]
s_p, s_m, s_pm = pan.mean(), man.mean(), (pan & man).mean()
conf_pm = ...
conf_mp = ...
lift = ...
leverage = ...
conv_pm = ...
resultado = [conf_pm, conf_mp, lift, leverage, conv_pm]""",
       CANASTAS + """pan, man = M[:, items.index('pan')], M[:, items.index('mantequilla')]
s_p, s_m, s_pm = pan.mean(), man.mean(), (pan & man).mean()
conf_pm = s_pm / s_p
conf_mp = s_pm / s_m
lift = conf_pm / s_m
leverage = s_pm - s_p * s_m
conv_pm = (1 - s_m) / (1 - conf_pm)
resultado = [conf_pm, conf_mp, lift, leverage, conv_pm]""",
       'conf_pm = s_pm/s_p; conf_mp = s_pm/s_m; lift = conf_pm/s_m; conv = (1 − s_m)/(1 − conf_pm).', orden=True),
    '<p>La regla mantequilla → pan tiene más confianza (0,74) que pan → mantequilla (0,57) porque la mantequilla es menos frecuente, pero el lift es el mismo (2,23): aparecen juntas más del doble de lo esperado por azar. Compara con pan y leche: soporte conjunto 0,13 y confianza 0,39, pero lift 0,99. Son populares, no asociados.</p>',
    Ej('<p>Programa Apriori con soporte mínimo 0,05. El esqueleto ya cuenta los productos frecuentes; completa la condición de <b>unión</b> (comparten todo menos el último) y la de <b>poda</b> (todos los subconjuntos de tamaño ' + f('k-1') + ' son frecuentes). '
       'Guarda ' + c('[conjuntos_frecuentes, candidatos_contados]') + ' y compáralo con los 4.095 conjuntos que contaría la fuerza bruta.</p>',
       CANASTAS + """import itertools
minsup = 0.05
def soporte(cj):
    return M[:, list(cj)].all(axis=1).mean()
L = [{(j,) for j in range(len(items)) if soporte((j,)) >= minsup}]
contados = len(items)
for k in range(2, len(items) + 1):
    previos = sorted(L[-1])
    cand = set()
    for a, b in itertools.combinations(previos, 2):
        if ...:                                            # unir
            cj = tuple(sorted(set(a) | set(b)))
            if ...:                                        # podar
                cand.add(cj)
    contados += len(cand)
    Lk = {cj for cj in cand if soporte(cj) >= minsup}
    if not Lk:
        break
    L.append(Lk)
resultado = [sum(len(x) for x in L), contados]""",
       CANASTAS + """import itertools
minsup = 0.05
def soporte(cj):
    return M[:, list(cj)].all(axis=1).mean()
L = [{(j,) for j in range(len(items)) if soporte((j,)) >= minsup}]
contados = len(items)
for k in range(2, len(items) + 1):
    previos = sorted(L[-1])
    cand = set()
    for a, b in itertools.combinations(previos, 2):
        if a[:-1] == b[:-1]:                               # unir
            cj = tuple(sorted(set(a) | set(b)))
            if all(s in L[-1] for s in itertools.combinations(cj, k - 1)):   # podar
                cand.add(cj)
    contados += len(cand)
    Lk = {cj for cj in cand if soporte(cj) >= minsup}
    if not Lk:
        break
    L.append(Lk)
resultado = [sum(len(x) for x in L), contados]""",
       'Unir: a[:-1] == b[:-1]. Podar: all(s in L[-1] for s in itertools.combinations(cj, k − 1)).', orden=True),
    '<p>Apriori cuenta 121 candidatos (12 productos y 109 conjuntos más grandes) para encontrar los 46 frecuentes, en vez de los 4.095 de la fuerza bruta. Con 1.000 productos la diferencia es entre algo factible y algo imposible.</p>',
    propuestos([
        ('Cinco canastas: {A,B,C}, {A,B}, {A,C}, {B,C}, {A,B,C,D}. Con soporte mínimo 3/5, corre Apriori a mano.',
         'Soportes: A 4, B 4, C 4, D 1 → ' + f(r'L_1=\{A,B,C\}') + '. Candidatos de 2: AB (3), AC (3), BC (3), todos frecuentes. Candidato de 3: ABC (unión de AB y AC; sus subconjuntos AB, AC, BC son frecuentes), soporte 2: no es frecuente. Frecuentes: A, B, C, AB, AC, BC.'),
        ('Demuestra que el lift es simétrico y que la confianza no lo es.',
         f(r'\mathrm{lift}(A\to B)=\frac{\mathrm{sop}(AB)}{\mathrm{sop}(A)\mathrm{sop}(B)}') + ', expresión simétrica en A y B. En cambio ' + f(r'\mathrm{conf}(A\to B)=\mathrm{sop}(AB)/\mathrm{sop}(A)') + ' y ' + f(r'\mathrm{conf}(B\to A)=\mathrm{sop}(AB)/\mathrm{sop}(B)') + ', distintas si los soportes de A y B difieren.'),
        ('Una regla tiene confianza 1. ¿Cuánto vale su convicción? ¿Por qué se usa la convicción en vez del lift para medir implicación?',
         'Con confianza 1 el denominador ' + f(r'1-\mathrm{conf}') + ' es 0: la convicción es infinita (nunca se observa A sin B). La convicción compara la frecuencia esperada de "A sin B" bajo independencia con la observada, así que es direccional, como una implicación; el lift es simétrico y no distingue ' + f(r'A\to B') + ' de ' + f(r'B\to A') + '.'),
    ]),
    check([
        ('¿Qué propiedad hace posible Apriori?', 'La antimonotonía: el soporte de un conjunto no puede superar el de sus subconjuntos.'),
        ('Una regla tiene confianza 0,8 y lift 1,0. ¿Es útil?', 'No para predecir: el consecuente aparece en el 80 % de todas las canastas, con o sin el antecedente.'),
        ('¿Por qué no basta un lift alto para tomar decisiones?', 'Puede venir del azar con soporte bajo (pruebas múltiples) y es una asociación, no un efecto causal.'),
    ]),
])

# ============================================================ t-SNE y UMAP
DIG = "d = pd.read_csv('digitos.csv')\nX = d.drop(columns='digito').to_numpy(float)[:300]   # 300 dígitos de 8×8\ny = d['digito'].to_numpy()[:300]\n"
l_tsne = Lec('tsne', 't-SNE y UMAP: mapas de vecindades', 'Perplejidad, la divergencia que se minimiza, su gradiente, la cola pesada y cómo no leer mal el gráfico', 'Avanzado', [
    ideas('t-SNE convierte distancias en <b>probabilidades de ser vecino</b>, en el espacio original (gaussianas) y en el mapa 2D (t de Student), y mueve los puntos del mapa para que ambas coincidan, minimizando una divergencia KL.',
          'La <b>perplejidad</b> fija cuántos vecinos efectivos mira cada punto: el ancho de cada gaussiana se ajusta punto a punto para lograrla.',
          'El mapa conserva vecindades, no distancias: el tamaño de los grupos y la distancia entre ellos no significan nada. UMAP sigue la misma idea con un grafo de vecinos y es más rápido.'),
    '<h3>Las dos distribuciones</h3>'
    + formula('Similitudes en el espacio original', r'p_{j\mid i} = \frac{\exp(-\lVert x_i-x_j\rVert^2/2\sigma_i^2)}{\sum_{k\ne i}\exp(-\lVert x_i-x_k\rVert^2/2\sigma_i^2)},\qquad p_{ij}=\frac{p_{j\mid i}+p_{i\mid j}}{2n},\qquad \mathrm{Perp}(P_i)=2^{H(P_i)}',
              f(r'H(P_i)=-\sum_jp_{j\mid i}\log_2p_{j\mid i}') + '. Cada ' + f(r'\sigma_i') + ' se busca por bisección para que la perplejidad sea la pedida (típicamente entre 5 y 50).')
    + formula('Similitudes en el mapa y objetivo', r'q_{ij}=\frac{(1+\lVert y_i-y_j\rVert^2)^{-1}}{\sum_{k\ne l}(1+\lVert y_k-y_l\rVert^2)^{-1}},\qquad C = D_{\mathrm{KL}}(P\Vert Q)=\sum_{i\ne j}p_{ij}\log\frac{p_{ij}}{q_{ij}}')
    + formula('Gradiente de t-SNE', r'\frac{\partial C}{\partial y_i} = 4\sum_{j}(p_{ij}-q_{ij})\,(y_i-y_j)\,(1+\lVert y_i-y_j\rVert^2)^{-1}',
              'Un resorte entre cada par: atrae si ' + f(r'p_{ij}>q_{ij}') + ' (vecinos que quedaron lejos) y repele si ' + f(r'p_{ij}<q_{ij}') + '.')
    + deriv('Derivación del gradiente', '<p>Escribe ' + f(r'w_{kl}=(1+d_{kl}^2)^{-1}') + ' con ' + f(r'd_{kl}=\lVert y_k-y_l\rVert') + ' y ' + f(r'Z=\sum_{k\ne l}w_{kl}') + ', así que ' + f(r'q_{kl}=w_{kl}/Z') + '. Como ' + f(r'\sum p_{kl}\log p_{kl}') + ' no depende de ' + f('y') + ' y ' + f(r'\sum_{kl}p_{kl}=1') + ':</p>'
        + F(r'C = \text{cte} - \sum_{k\ne l}p_{kl}\log w_{kl} + \log Z.')
        + '<p>Solo los pares que incluyen a ' + f('i') + ' dependen de ' + f('y_i') + ', y cada par aparece dos veces (' + f('ij') + ' y ' + f('ji') + '). Con ' + f(r'\partial\log w_{ij}/\partial y_i = -2w_{ij}(y_i-y_j)') + ' y ' + f(r'\partial w_{ij}/\partial y_i = -2w_{ij}^2(y_i-y_j)') + ':</p>'
        + F(r'\frac{\partial C}{\partial y_i} = 2\sum_j 2p_{ij}w_{ij}(y_i-y_j) - \frac{2\sum_j 2w_{ij}^2(y_i-y_j)}{Z} = 4\sum_j(p_{ij}-q_{ij})\,w_{ij}\,(y_i-y_j).')
        + '<p>(en el segundo término se usó ' + f(r'w_{ij}^2/Z = q_{ij}w_{ij}') + ').</p>')
    + '<h3>Por qué una t de Student en el mapa</h3><p>En 2D no caben todos los vecinos a la distancia que tenían en 64 dimensiones (el <b>problema del hacinamiento</b>). La t con un grado de libertad tiene cola pesada: una similitud moderada se logra a una distancia mayor en el mapa, '
      'lo que deja separar grupos sin aplastarlos al centro. Es el aporte de van der Maaten y Hinton (2008) sobre el SNE original de Hinton y Roweis (2002). El cálculo directo es ' + f(r'O(n^2)') + ' por iteración; la aproximación de Barnes–Hut lo baja a ' + f(r'O(n\log n)') + '.</p>'
    + '<h3>UMAP</h3><p>UMAP (McInnes, Healy y Melville, 2018) construye un grafo de ' + f('k') + ' vecinos con pesos que decaen desde el vecino más cercano de cada punto, busca un mapa con similitudes ' + f(r'(1+a\,d^{2b})^{-1}') + ' y minimiza una entropía cruzada entre los dos grafos, con muestreo negativo para las repulsiones. '
      'Es más rápido, escala a millones de puntos y tiende a conservar algo más de la estructura global, pero las mismas advertencias valen.</p>'
    + ojo('Antes de interpretar un t-SNE: (1) prueba varias perplejidades y semillas; (2) no leas tamaños de grupo ni distancias entre grupos; (3) datos sin estructura también pueden mostrar "grupos" con perplejidad baja; '
          '(4) no hagas clustering sobre las coordenadas del mapa como si fueran datos; (5) para muchas dimensiones, reduce antes con PCA a unas 50. Mide qué tanto se conservan las vecindades con la <b>confiabilidad</b> (trustworthiness, Venna y Kaski, 2001).'),
    demo(DIG + "from sklearn.manifold import TSNE\nfor perp in [5, 30]:\n    Y = TSNE(2, perplexity=perp, random_state=0, init='pca').fit_transform(X)\n"
         "    cen = np.array([Y[y == k].mean(axis=0) for k in range(10)])\n"
         "    print(f'perplejidad {perp:2d}: distancia entre los centros del 0 y el 6 = {np.linalg.norm(cen[0] - cen[6]):6.1f}, ancho total del mapa = {np.ptp(Y[:, 0]):6.1f}')",
         'Cambiar la perplejidad cambia la escala y las distancias entre grupos del mapa: por eso no se interpretan.', pkgs='scikit-learn'),
    Ej('<p>Busca por bisección el ' + f(r'\sigma') + ' del primer dígito que da perplejidad 30 (60 iteraciones fijas). Si la perplejidad sale mayor que 30, el ' + f(r'\sigma') + ' es muy grande. Guarda ' + c('[sigma, perplejidad]') + '.</p>',
       DIG + """D2 = np.delete(((X[0] - X) ** 2).sum(axis=1), 0)     # distancias al cuadrado a los otros 299
lo, hi = 1e-3, 100.0
for _ in range(60):
    sigma = (lo + hi) / 2
    p = np.exp(-(D2 - D2.min()) / (2 * sigma ** 2))  # restar el mínimo evita desbordes y no cambia p normalizado
    p = p / p.sum()
    perp = 2 ** (-(p * np.log2(p + 1e-300)).sum())
    if perp > 30:
        ...
    else:
        ...
resultado = [sigma, perp]""",
       DIG + """D2 = np.delete(((X[0] - X) ** 2).sum(axis=1), 0)     # distancias al cuadrado a los otros 299
lo, hi = 1e-3, 100.0
for _ in range(60):
    sigma = (lo + hi) / 2
    p = np.exp(-(D2 - D2.min()) / (2 * sigma ** 2))  # restar el mínimo evita desbordes y no cambia p normalizado
    p = p / p.sum()
    perp = 2 ** (-(p * np.log2(p + 1e-300)).sum())
    if perp > 30:
        hi = sigma
    else:
        lo = sigma
resultado = [sigma, perp]""",
       'Si perp > 30, el nuevo techo es sigma (hi = sigma); si no, el nuevo piso (lo = sigma).', orden=True, rt=0.001),
    Ej('<p>Implementa el gradiente de t-SNE y compruébalo contra un gradiente numérico (diferencias centradas) en un ejemplo de 6 puntos. Guarda ' + c('np.concatenate([grad_formula[0], grad_numerico])') + ' (el gradiente respecto del punto 0).</p>',
       """rng = np.random.default_rng(5)
n = 6
P = rng.random((n, n)); P = P + P.T; np.fill_diagonal(P, 0); P = P / P.sum()   # una P simétrica cualquiera
Y = rng.normal(0, 1, (n, 2))
def q_y_w(Y):
    W = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(axis=2))
    np.fill_diagonal(W, 0)
    return W / W.sum(), W
def kl(Y):
    Q, _ = q_y_w(Y)
    m = P > 0
    return (P[m] * np.log(P[m] / Q[m])).sum()
Q, W = q_y_w(Y)
grad_formula = ...                  # n × 2
h = 1e-6
grad_numerico = np.array([(kl(Y + h * np.eye(n * 2)[a].reshape(n, 2)) - kl(Y - h * np.eye(n * 2)[a].reshape(n, 2))) / (2 * h) for a in range(2)])
resultado = np.concatenate([grad_formula[0], grad_numerico])""",
       """rng = np.random.default_rng(5)
n = 6
P = rng.random((n, n)); P = P + P.T; np.fill_diagonal(P, 0); P = P / P.sum()   # una P simétrica cualquiera
Y = rng.normal(0, 1, (n, 2))
def q_y_w(Y):
    W = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(axis=2))
    np.fill_diagonal(W, 0)
    return W / W.sum(), W
def kl(Y):
    Q, _ = q_y_w(Y)
    m = P > 0
    return (P[m] * np.log(P[m] / Q[m])).sum()
Q, W = q_y_w(Y)
grad_formula = 4 * (((P - Q) * W)[:, :, None] * (Y[:, None] - Y[None])).sum(axis=1)   # n × 2
h = 1e-6
grad_numerico = np.array([(kl(Y + h * np.eye(n * 2)[a].reshape(n, 2)) - kl(Y - h * np.eye(n * 2)[a].reshape(n, 2))) / (2 * h) for a in range(2)])
resultado = np.concatenate([grad_formula[0], grad_numerico])""",
       '4 · Σ_j (p_ij − q_ij) w_ij (y_i − y_j): con difusión de NumPy, ((P − Q) * W)[:, :, None] * (Y[:, None] − Y[None]) y suma en axis=1.', orden=True, rt=0.0001),
    Ej('<p>Compara qué tan bien conservan las vecindades PCA a 2D y t-SNE (' + c("TSNE(2, perplexity=30, random_state=0, init='pca')") + ') con ' + c('trustworthiness(X, Y, n_neighbors=10)') + '. Guarda ' + c('[conf_pca, conf_tsne]') + '.</p>',
       DIG + """from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
Y_pca = PCA(2).fit_transform(X)
Y_tsne = ...
resultado = [trustworthiness(X, Y_pca, n_neighbors=10), ...]""",
       DIG + """from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
Y_pca = PCA(2).fit_transform(X)
Y_tsne = TSNE(2, perplexity=30, random_state=0, init='pca').fit_transform(X)
resultado = [trustworthiness(X, Y_pca, n_neighbors=10), trustworthiness(X, Y_tsne, n_neighbors=10)]""",
       "Y_tsne = TSNE(2, perplexity=30, random_state=0, init='pca').fit_transform(X).", orden=True, rt=0.01, pkgs='scikit-learn'),
    propuestos([
        ('Muestra que si ' + f(r'p_{j\mid i}') + ' es uniforme sobre exactamente ' + f('k') + ' vecinos (y 0 en el resto), la perplejidad vale ' + f('k') + '. ¿Qué significa entonces "perplejidad 30"?',
         f(r'H=-\sum_{j=1}^k\frac1k\log_2\frac1k=\log_2k') + ', así que ' + f(r'2^H=k') + '. Perplejidad 30 es "como si cada punto tuviera 30 vecinos con el mismo peso": un número efectivo de vecinos.'),
        ('Compara cuánto cae la similitud entre distancia 1 y distancia 3 con una gaussiana ' + f(r'e^{-d^2/2}') + ' y con la t de Student ' + f(r'(1+d^2)^{-1}') + '. ¿Qué tiene que ver con el hacinamiento?',
         'Gaussiana: ' + f(r'e^{-4{,}5}/e^{-0{,}5}=e^{-4}\approx0{,}018') + '. Student: ' + f(r'(1/10)/(1/2)=0{,}2') + '. La t cae mucho más lento: para representar una similitud chica (vecinos moderados en el espacio original) el mapa puede ponerlos bastante más lejos, dejando espacio entre grupos.'),
        ('Un colega muestra un t-SNE de clientes con 5 grupos y concluye que hay 5 segmentos, que el grupo A es el doble de grande que el B y que A está "lejos" de C. Critica cada conclusión.',
         'Los 5 grupos pueden depender de la perplejidad y la semilla: hay que repetir y validar con un clustering en el espacio original (con estabilidad). El tamaño en el mapa no refleja la dispersión real (t-SNE expande grupos densos y contrae los ralos). La distancia entre grupos tampoco se conserva. Lo único razonablemente fiable es que puntos muy cercanos en el mapa eran vecinos en los datos.'),
    ]),
    check([
        ('¿Qué controla la perplejidad?', 'El número efectivo de vecinos de cada punto, a través del ancho σ_i de su gaussiana.'),
        ('¿Por qué t-SNE usa una t de Student en el mapa?', 'Su cola pesada alivia el hacinamiento: permite separar grupos en 2D.'),
        ('¿Qué parte de un gráfico t-SNE se puede interpretar?', 'Las vecindades locales; no los tamaños ni las distancias entre grupos.'),
    ]),
])

# ============================================================ NMF
VACIAS = "vacias = ['el', 'la', 'los', 'las', 'es', 'un', 'una', 'lo', 'me', 'muy', 'está', 'de', 'y', 'en', 'que', 'mis', 'para', 'por', 'como', 'se', 'mi', 'con', 'al', 'del', 'fue', 'ser', '10']\n"
l_nmf = Lec('nmf', 'Factorización no negativa (NMF) y temas', 'Partes que solo suman, las actualizaciones multiplicativas derivadas y temas en reseñas', 'Avanzado', [
    ideas('NMF aproxima una matriz no negativa ' + f(r'V\ (n\times m)') + ' como ' + f('WH') + ' con ' + f(r'W\ (n\times k)') + ' y ' + f(r'H\ (k\times m)') + ' <b>no negativas</b>. Como nada se resta, cada fila se explica como una <b>suma de partes</b>.',
          'Las actualizaciones multiplicativas de Lee y Seung son un descenso de gradiente con un paso elegido por coordenada: mantienen la no negatividad y no suben el error.',
          'En texto, las filas de ' + f('H') + ' son <b>temas</b> (palabras con peso alto) y ' + f('W') + ' dice cuánto de cada tema tiene cada documento.'),
    formula('Problema de NMF', r'\min_{W\ge0,\ H\ge0}\ \lVert V-WH\rVert_F^2 = \sum_{ij}\big(V_{ij}-(WH)_{ij}\big)^2')
    + formula('Actualizaciones multiplicativas (Lee y Seung, 2001)', r'H \leftarrow H\odot\frac{W^\top V}{W^\top WH},\qquad W\leftarrow W\odot\frac{VH^\top}{WHH^\top}',
              f(r'\odot') + ' y la división son elemento a elemento. Se alternan hasta que el error se estabilice.')
    + deriv('Derivación: un gradiente con el paso justo', '<p>El gradiente respecto de ' + f('H') + ' es ' + f(r'\nabla_H = 2(W^\top WH - W^\top V)') + '. Un paso de descenso con una tasa distinta para cada entrada, ' + f(r'\eta_{aj}') + ', es</p>'
        + F(r'H_{aj}\leftarrow H_{aj} - \eta_{aj}\big[(W^\top WH)_{aj}-(W^\top V)_{aj}\big].')
        + '<p>Elegir ' + f(r'\eta_{aj} = H_{aj}/(W^\top WH)_{aj}') + ' cancela el primer término y deja ' + f(r'H_{aj}(W^\top V)_{aj}/(W^\top WH)_{aj}') + ': la regla multiplicativa. Como todos los factores son no negativos, ' + f('H') + ' sigue no negativa sin proyectar. '
          'Lee y Seung demostraron con una función auxiliar (que acota al error por arriba y lo toca en el punto actual, como en EM) que el error no aumenta. Lo mismo para ' + f('W') + ' por simetría, transponiendo el problema.</p>')
    + '<h3>NMF frente a PCA</h3><p>Con el mismo rango, la SVD truncada siempre reconstruye mejor (Eckart–Young: es la mejor de rango ' + f('k') + ' sin restricciones). NMF paga un poco de error a cambio de factores interpretables: en imágenes de caras, Lee y Seung (1999) obtuvieron partes (ojos, nariz, boca) en vez de "caras fantasma" con signos mezclados. '
      'Con la divergencia de Kullback–Leibler en vez del error cuadrático, NMF está muy emparentada con el análisis semántico latente probabilístico; el modelo de temas más conocido es LDA (Blei, Ng y Jordan, 2003).</p>'
    + ojo('La solución no es única: ' + f(r'WH = (WD)(D^{-1}H)') + ' para cualquier diagonal positiva ' + f('D') + ' (y a veces hay más ambigüedad). Depende de la inicialización, así que fija la semilla, prueba varias y normaliza los factores antes de interpretarlos. '
          'Elegir ' + f('k') + ' es como en clustering: mira el error, la estabilidad y si los temas tienen sentido.'),
    demo("""from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float)
nmf = NMF(8, init='nndsvda', random_state=0, max_iter=500).fit(X)
fig, axs = plt.subplots(1, 8, figsize=(9, 1.5))
for ax, h in zip(axs, nmf.components_):
    ax.imshow(h.reshape(8, 8), cmap='gray_r'); ax.axis('off')
plt.show()""", 'Las 8 partes que NMF encuentra en los dígitos: trazos (arcos, palos, esquinas) que se suman para formar cada número.', pkgs='scikit-learn,matplotlib'),
    Ej('<p>Programa las actualizaciones multiplicativas sobre una matriz sintética de rango 3 con un poco de ruido. Corre 200 iteraciones guardando el error ' + f(r'\lVert V-WH\rVert_F^2') + ' y entrega ' + c('[error_final, nunca_sube]') + ' (tolerancia ' + f(r'10^{-12}') + ').</p>',
       """rng = np.random.default_rng(6)
V = rng.random((40, 3)) @ rng.random((3, 30)) + 0.01 * rng.random((40, 30))   # no negativa, casi de rango 3
W, H = rng.random((40, 3)), rng.random((3, 30))
eps = 1e-12                        # evita dividir por cero
errores = []
for _ in range(200):
    H = ...
    W = ...
    errores.append(((V - W @ H) ** 2).sum())
resultado = [errores[-1], bool(np.all(np.diff(errores) <= 1e-12))]""",
       """rng = np.random.default_rng(6)
V = rng.random((40, 3)) @ rng.random((3, 30)) + 0.01 * rng.random((40, 30))   # no negativa, casi de rango 3
W, H = rng.random((40, 3)), rng.random((3, 30))
eps = 1e-12                        # evita dividir por cero
errores = []
for _ in range(200):
    H = H * (W.T @ V) / (W.T @ W @ H + eps)
    W = W * (V @ H.T) / (W @ H @ H.T + eps)
    errores.append(((V - W @ H) ** 2).sum())
resultado = [errores[-1], bool(np.all(np.diff(errores) <= 1e-12))]""",
       'H = H * (W.T @ V) / (W.T @ W @ H + eps), y luego W con el H nuevo.', orden=True, rt=0.001),
    Ej('<p>Encuentra 6 temas en las reseñas: TF-IDF sin palabras vacías (' + c('min_df=5') + ') y ' + c("NMF(6, init='nndsvda', random_state=0, max_iter=500)") + '. Guarda las 3 palabras de mayor peso de cada tema, en orden de tema y de peso (18 palabras).</p>',
       VACIAS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
r = pd.read_csv('resenas.csv')
vec = TfidfVectorizer(stop_words=vacias, min_df=5)
V = vec.fit_transform(r['texto'])
palabras = vec.get_feature_names_out()
nmf = ...
resultado = [palabras[j] for h in nmf.components_ for j in ...]""",
       VACIAS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
r = pd.read_csv('resenas.csv')
vec = TfidfVectorizer(stop_words=vacias, min_df=5)
V = vec.fit_transform(r['texto'])
palabras = vec.get_feature_names_out()
nmf = NMF(6, init='nndsvda', random_state=0, max_iter=500).fit(V)
resultado = [palabras[j] for h in nmf.components_ for j in np.argsort(-h)[:3]]""",
       'np.argsort(-h)[:3] da los índices de las 3 palabras de mayor peso del tema h.', orden=True, pkgs='scikit-learn'),
    '<p>Salen temas como "buen precio", "vale cada peso", "podría ser mejor", "es un problema, no lo recomiendo", "llegó rápido / llegó roto" y "quedé feliz". Las reseñas del sitio se escribieron con plantillas, así que los temas son justamente las frases que se repiten: NMF las recupera sin saber nada de ellas.</p>',
    Ej('<p>Comprueba Eckart–Young en la práctica: con rango 6, compara el error de reconstrucción ' + f(r'\lVert V-\hat V\rVert_F^2') + ' de la SVD truncada (' + c('TruncatedSVD(6, random_state=0)') + ') con el de la NMF anterior. Guarda ' + c('[error_svd, error_nmf]') + '.</p>',
       VACIAS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
r = pd.read_csv('resenas.csv')
V = TfidfVectorizer(stop_words=vacias, min_df=5).fit_transform(r['texto'])
nmf = NMF(6, init='nndsvda', random_state=0, max_iter=500).fit(V)
svd = TruncatedSVD(6, random_state=0).fit(V)
V_nmf = nmf.transform(V) @ nmf.components_
V_svd = ...
Vd = V.toarray()
resultado = [((Vd - V_svd) ** 2).sum(), ((Vd - V_nmf) ** 2).sum()]""",
       VACIAS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
r = pd.read_csv('resenas.csv')
V = TfidfVectorizer(stop_words=vacias, min_df=5).fit_transform(r['texto'])
nmf = NMF(6, init='nndsvda', random_state=0, max_iter=500).fit(V)
svd = TruncatedSVD(6, random_state=0).fit(V)
V_nmf = nmf.transform(V) @ nmf.components_
V_svd = svd.inverse_transform(svd.transform(V))
Vd = V.toarray()
resultado = [((Vd - V_svd) ** 2).sum(), ((Vd - V_nmf) ** 2).sum()]""",
       'V_svd = svd.inverse_transform(svd.transform(V)).', orden=True, rt=0.01, pkgs='scikit-learn'),
    '<p>La SVD gana por poco (cerca de 1.056 contra 1.069): la no negatividad cuesta poco error y compra temas que se pueden leer.</p>',
    propuestos([
        ('Muestra con un ejemplo que NMF no es única: encuentra dos factorizaciones no negativas distintas de ' + f(r'V=\begin{pmatrix}2&4\\1&2\end{pmatrix}') + ' con ' + f('k=1') + '.',
         f(r'V = \binom{2}{1}(1\ \ 2) = \binom{1}{0{,}5}(2\ \ 4)') + ': cualquier ' + f(r'(cW)(H/c)') + ' con ' + f('c>0') + ' sirve. Por eso se normalizan las filas de ' + f('H') + ' (o las columnas de ' + f('W') + ') antes de comparar.'),
        ('Deriva la actualización multiplicativa de ' + f('W') + ' a partir de su gradiente.',
         f(r'\nabla_W = 2(WHH^\top - VH^\top)') + '. Con ' + f(r'\eta_{ia}=W_{ia}/(WHH^\top)_{ia}') + ': ' + f(r'W_{ia}-\eta_{ia}[(WHH^\top)_{ia}-(VH^\top)_{ia}] = W_{ia}(VH^\top)_{ia}/(WHH^\top)_{ia}') + '.'),
        ('Si una entrada de ' + f('H') + ' llega a valer exactamente 0, ¿puede volver a crecer con las actualizaciones multiplicativas? ¿Qué implica para la inicialización?',
         'No: se multiplica por un factor finito y sigue en 0. Por eso no se inicializa con ceros y se usan inicializaciones como NNDSVD (basada en la SVD) o valores positivos al azar; la variante ' + c('nndsvda') + ' rellena los ceros con el promedio.'),
    ]),
    check([
        ('¿Qué gana NMF frente a PCA y qué pierde?', 'Factores no negativos que se suman (interpretables como partes o temas); pierde algo de error de reconstrucción y la unicidad.'),
        ('¿Por qué las actualizaciones multiplicativas mantienen la no negatividad?', 'Porque multiplican cada entrada por un cociente de cantidades no negativas.'),
        ('¿Qué representan las filas de H en un modelo de temas?', 'Los temas: pesos de cada palabra en ese tema.'),
    ]),
])

# ============================================================ Isolation forest y LOF
DENS = """rng = np.random.default_rng(0)
A = rng.normal([0, 0], 0.3, size=(300, 2))           # grupo denso
B = rng.normal([4, 4], 1.5, size=(300, 2))           # grupo ralo
O = np.array([[1.0, 0], [0, 1.0], [-1, 0], [0, -1], [0.8, 0.8], [-0.8, 0.8], [0.8, -0.8], [-0.8, -0.8], [1.1, 0.3], [-0.3, 1.1]])
X = np.vstack([A, B, O])                              # las 10 últimas son anomalías alrededor del grupo denso
y = np.r_[np.zeros(600), np.ones(10)]
"""
l_iso = Lec('iforest-lof', 'Isolation forest y LOF a fondo', 'Largo de camino esperado, la constante c(n), densidad local alcanzable y cómo evaluar un detector', 'Avanzado', [
    ideas('<b>Isolation forest</b> (Liu, Ting y Zhou, 2008) aísla puntos con cortes al azar: un punto raro queda solo en pocos cortes. El puntaje normaliza el largo de camino promedio con ' + f('c(n)') + ', el largo esperado en un árbol al azar.',
          '<b>LOF</b> (Breunig y coautores, 2000) compara la densidad local de un punto con la de sus vecinos: es <b>local</b>, así que detecta un punto raro al lado de un grupo denso aunque esté en una zona que sería normal para un grupo ralo.',
          'Si hay etiquetas (aunque sean pocas), un detector se evalúa como un ranking: área bajo la curva ROC o precisión entre los primeros marcados.'),
    formula('Puntaje de Isolation forest', r's(x,n)=2^{-\mathbb E[h(x)]/c(n)},\qquad c(n)=2H(n-1)-\frac{2(n-1)}{n},\quad H(i)\approx\ln i+0{,}5772',
            f('h(x)') + ': número de cortes hasta aislar ' + f('x') + ' en un árbol; ' + f('n') + ': tamaño de la submuestra de cada árbol (256 por defecto). ' + f('s') + ' cerca de 1: anomalía; bastante menor que 0,5: normal.')
    + deriv('De dónde sale c(n)', '<p>Un árbol de aislamiento tiene la misma estructura que un árbol binario de búsqueda construido con claves en orden aleatorio: cada corte al azar separa los datos como lo haría una clave elegida al azar. '
        'Un árbol de aislamiento con ' + f('n') + ' puntos tiene ' + f('n') + ' hojas, como un árbol de búsqueda con ' + f('n-1') + ' claves (que tiene ' + f('n') + ' hojas externas). Para él, el largo promedio de una búsqueda <b>sin éxito</b> (que termina en una hoja externa) es un resultado clásico de análisis de algoritmos: ' + f(r'2H(n)-2 = 2H(n-1)-2(n-1)/n') + ', con ' + f('H') + ' el número armónico. '
        'Es el "largo típico" de un punto cualquiera, así que ' + f(r'\mathbb E[h]/c(n)') + ' vale cerca de 1 para un punto normal (' + f(r's\approx0{,}5') + ') y cerca de 0 para uno que se aísla de inmediato (' + f(r's\approx1') + '). '
        'Como ' + f('c(n)') + ' crece como ' + f(r'2\ln n') + ', el puntaje es comparable entre árboles de distinto tamaño.</p>')
    + '<h3>El factor local de anomalía</h3>'
    + formula('LOF con k vecinos', r'\mathrm{alc}_k(p,o)=\max\{d_k(o),\,d(p,o)\},\quad \mathrm{dla}_k(p)=\Big(\frac{1}{k}\sum_{o\in N_k(p)}\mathrm{alc}_k(p,o)\Big)^{-1},\quad \mathrm{LOF}_k(p)=\frac1k\sum_{o\in N_k(p)}\frac{\mathrm{dla}_k(o)}{\mathrm{dla}_k(p)}',
              f('d_k(o)') + ': distancia de ' + f('o') + ' a su vecino número ' + f('k') + '. La distancia alcanzable suaviza las distancias muy chicas; dla es la densidad local alcanzable. LOF cerca de 1: tan denso como sus vecinos; bastante mayor que 1: anomalía.')
    + '<p>Isolation forest trabaja con submuestras chicas a propósito: con todos los datos, las anomalías agrupadas se esconden entre sí (<i>masking</i>) y algunos puntos normales cercanos a ellas parecen raros (<i>swamping</i>). Cuesta ' + f(r'O(t\,\psi\log\psi)') + ' entrenar ' + f('t') + ' árboles con submuestras de tamaño ' + f(r'\psi') + ', casi independiente de ' + f('n') + '. LOF necesita vecinos más cercanos: ' + f(r'O(n^2)') + ' sin índice.</p>'
    + ojo('El parámetro ' + c('contamination') + ' solo fija el umbral para decir "anomalía sí o no": no cambia el orden de los puntajes. Evalúa con ' + c('score_samples') + ' (Isolation forest) o ' + c('negative_outlier_factor_') + ' (LOF) y elige el umbral según cuántos casos puede revisar una persona.'),
    demo(DENS + """from sklearn.ensemble import IsolationForest
iso = IsolationForest(random_state=0).fit(X)
s = -iso.score_samples(X)                      # en sklearn, score_samples es −s(x, n): aquí vuelve a ser s
print('puntaje medio: normales', round(s[y == 0].mean(), 3), ' anomalías', round(s[y == 1].mean(), 3))
for cont in [0.01, 0.02, 0.05]:
    marcados = IsolationForest(contamination=cont, random_state=0).fit(X).predict(X) == -1
    print(f'contamination={cont}: marca {marcados.sum():2d}, de ellos {int(marcados[y == 1].sum())} anomalías reales')""",
         'Los puntajes de Isolation forest en el ejemplo del ejercicio 3 (un grupo denso, uno ralo y 10 anomalías junto al denso) y el efecto de contamination, que cambia cuántos se marcan pero no el orden. Ojo con lo que sale: los primeros marcados son puntos del borde del grupo ralo, no las anomalías. Un AUC razonable puede esconder que la parte de arriba de la lista, la que una persona revisaría, está mal.', pkgs='scikit-learn'),
    Ej('<p>Calcula ' + f('c(256)') + ' con la aproximación del número armónico y el puntaje de un punto cuyo largo de camino promedio es 4. Guarda ' + c('[c, s]') + '.</p>',
       """def c(n):
    return ...
s = ...
resultado = [c(256), s]""",
       """def c(n):
    return 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n
s = 2 ** (-4 / c(256))
resultado = [c(256), s]""",
       'c(n) = 2(ln(n − 1) + 0,5772) − 2(n − 1)/n; s = 2^(−4/c(256)).', orden=True),
    '<p>Con 256 puntos, un punto normal necesita unos 10 cortes. Uno que se aísla en 4 tiene puntaje 0,76: candidato a anomalía.</p>',
    Ej('<p>Programa LOF desde cero con ' + f('k=5') + ' sobre 30 puntos al azar y compáralo con ' + c('LocalOutlierFactor(n_neighbors=5)') + '. Guarda tus 30 valores de LOF.</p>',
       """from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
rng = np.random.default_rng(1)
Xs = rng.normal(0, 1, (30, 2))
k = 5
dist, ind = NearestNeighbors(n_neighbors=k + 1).fit(Xs).kneighbors(Xs)
dist, ind = dist[:, 1:], ind[:, 1:]          # sin contarse a sí mismo
dk = dist[:, -1]                             # distancia al k-ésimo vecino
alc = ...                                    # 30 × k: max(dk del vecino, distancia al vecino)
dla = ...
lof = ...
ref = -LocalOutlierFactor(n_neighbors=k).fit(Xs).negative_outlier_factor_
print('diferencia máxima con sklearn:', np.abs(lof - ref).max())
resultado = lof""",
       """from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
rng = np.random.default_rng(1)
Xs = rng.normal(0, 1, (30, 2))
k = 5
dist, ind = NearestNeighbors(n_neighbors=k + 1).fit(Xs).kneighbors(Xs)
dist, ind = dist[:, 1:], ind[:, 1:]          # sin contarse a sí mismo
dk = dist[:, -1]                             # distancia al k-ésimo vecino
alc = np.maximum(dk[ind], dist)              # 30 × k: max(dk del vecino, distancia al vecino)
dla = 1 / alc.mean(axis=1)
lof = dla[ind].mean(axis=1) / dla
ref = -LocalOutlierFactor(n_neighbors=k).fit(Xs).negative_outlier_factor_
print('diferencia máxima con sklearn:', np.abs(lof - ref).max())
resultado = lof""",
       'alc = np.maximum(dk[ind], dist); dla = 1/alc.mean(axis=1); lof = dla[ind].mean(axis=1)/dla.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Un caso donde importa ser local: un grupo denso, uno ralo y 10 anomalías alrededor del denso (a una distancia que sería normal en el ralo). Compara el área bajo la curva ROC de Isolation forest (' + c('random_state=0') + '), LOF (' + f('k=20') + ') y la distancia al vigésimo vecino. '
       'En los tres, un puntaje más alto debe significar más anómalo. Guarda ' + c('[auc_if, auc_lof, auc_dist]') + '.</p>',
       DENS + """from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.metrics import roc_auc_score
p_if = ...
p_lof = ...
d, _ = NearestNeighbors(n_neighbors=21).fit(X).kneighbors(X)
p_dist = d[:, -1]
resultado = [roc_auc_score(y, p_if), roc_auc_score(y, p_lof), roc_auc_score(y, p_dist)]""",
       DENS + """from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.metrics import roc_auc_score
p_if = -IsolationForest(random_state=0).fit(X).score_samples(X)
p_lof = -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
d, _ = NearestNeighbors(n_neighbors=21).fit(X).kneighbors(X)
p_dist = d[:, -1]
resultado = [roc_auc_score(y, p_if), roc_auc_score(y, p_lof), roc_auc_score(y, p_dist)]""",
       'score_samples y negative_outlier_factor_ son más altos para lo normal: cámbiales el signo.', orden=True, rt=0.01, pkgs='scikit-learn'),
    '<p>LOF ordena casi perfecto (AUC ≈ 0,99), Isolation forest bien (≈ 0,88) y la distancia al vecino mal (≈ 0,70): para la distancia absoluta, los puntos del grupo ralo son "más raros" que las anomalías, porque su vecindario es más grande. LOF corrige eso comparando con la densidad de los vecinos.</p>',
    propuestos([
        ('En 1D, con los puntos ' + f(r'\{0,1,2,10\}') + ' y ' + f('k=1') + ', calcula el LOF del punto 10.',
         'Vecino más cercano: 0→1, 1→0 (empata con 2; toma 0), 2→1, 10→2. ' + f(r'd_1') + ': 1, 1, 1 y 8. dla(10) = ' + f(r'1/\max(d_1(2), 8) = 1/8') + '. dla(2) = ' + f(r'1/\max(d_1(1), 1) = 1') + '. LOF(10) = dla(2)/dla(10) = 8: mucho más ralo que su vecino.'),
        ('¿Por qué un punto con ' + f(r'\mathbb E[h]=c(n)') + ' tiene puntaje 0,5? ¿Y uno con ' + f(r'\mathbb E[h]\to0') + '?',
         f(r's=2^{-1}=0{,}5') + ': se aísla en el número de cortes típico. Con ' + f(r'\mathbb E[h]\to0') + ', ' + f(r's\to2^0=1') + ': se aísla de inmediato.'),
        ('Tienes 100.000 transacciones y tiempo para revisar 200 a mano. ¿Cómo eliges el umbral del detector y cómo mides si funciona?',
         'Ordena por puntaje y revisa las 200 más altas (precisión@200 = proporción que resultó fraude o error). Si hay casos confirmados históricos, mide en un período posterior el recall de esos 200 y el AUC. Ajustar ' + c('contamination') + ' solo cambia cuántos marcas, no el orden.'),
    ]),
    check([
        ('¿Por qué Isolation forest usa submuestras?', 'Para evitar masking y swamping, y porque el costo queda casi independiente de n.'),
        ('¿Qué significa LOF = 1?', 'Que el punto es tan denso como sus vecinos: normal.'),
        ('¿Cambia contamination el ranking de anomalías?', 'No, solo el umbral para clasificar.'),
    ]),
])

# ============================================================ Recomendación
NOTAS = """rng = np.random.default_rng(0)
nu, ni = 300, 80                                       # usuarios e ítems
P0, Q0 = rng.normal(0, 0.7, (nu, 3)), rng.normal(0, 0.7, (ni, 3))   # gustos ocultos de rango 3
bu0, bi0 = rng.normal(0, 0.4, nu), rng.normal(0, 0.5, ni)          # usuarios exigentes e ítems buenos
u, i = np.nonzero(rng.random((nu, ni)) < 0.15)         # cada usuario evalúa ~15 % de los ítems
nota = np.clip(np.round(3.5 + bu0[u] + bi0[i] + (P0[u] * Q0[i]).sum(axis=1) + rng.normal(0, 0.5, len(u))), 1, 5)
R = pd.DataFrame({'usuario': u, 'item': i, 'nota': nota})
perm = rng.permutation(len(R))                         # 70 % entrenamiento, 15 % validación, 15 % prueba
tr, va, te = R.iloc[perm[:2515]], R.iloc[perm[2515:3054]], R.iloc[perm[3054:]]
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
"""
SESGOS = """mu = tr['nota'].mean()
lam_b = 5
b_i = ((tr['nota'] - mu).groupby(tr['item']).sum() / (lam_b + tr.groupby('item').size())).reindex(range(ni), fill_value=0).to_numpy()
res = tr['nota'] - mu - b_i[tr['item']]
b_u = (res.groupby(tr['usuario']).sum() / (lam_b + tr.groupby('usuario').size())).reindex(range(nu), fill_value=0).to_numpy()
"""
ALS_INI = """uu, ii = tr['usuario'].to_numpy(), tr['item'].to_numpy()
e = (tr['nota'] - mu - b_u[uu] - b_i[ii]).to_numpy()   # lo que los sesgos no explican
por_u = [np.nonzero(uu == a)[0] for a in range(nu)]
por_i = [np.nonzero(ii == b)[0] for b in range(ni)]
"""
l_rec = Lec('recomendacion', 'Sistemas de recomendación: filtrado colaborativo y factorización de matrices', 'Sesgos, vecindarios, factorización con ALS y SGD derivados, y cómo evaluar sin engañarse', 'Avanzado', [
    ideas('La matriz de <b>utilidad</b> ' + f('R') + ' (usuarios × ítems) está casi vacía: cada persona evalúa unos pocos ítems. Recomendar es predecir las celdas vacías.',
          'Antes de cualquier modelo, los <b>sesgos</b> explican mucho: hay usuarios exigentes e ítems mejores que otros. Una línea base con sesgos regularizados es difícil de superar por poco.',
          'La <b>factorización de matrices</b> aprende un vector de gustos ' + f('p_u') + ' por usuario y uno de atributos ' + f('q_i') + ' por ítem; ' + f(r'p_u^\top q_i') + ' es la afinidad. Se entrena solo con las celdas observadas, por ALS (mínimos cuadrados alternados) o SGD.'),
    '<h3>Vecindarios</h3><p>El filtrado colaborativo clásico predice con usuarios o ítems parecidos. En la versión por <b>ítems</b> (Sarwar y coautores, 2001), la similitud entre dos ítems es el coseno entre sus columnas (tras restar el promedio de cada usuario) y se predice</p>'
    + F(r'\hat r_{ui} = \frac{\sum_{j\in N_k(i)\cap I_u}\mathrm{sim}(i,j)\,r_{uj}}{\sum_{j\in N_k(i)\cap I_u}|\mathrm{sim}(i,j)|},')
    + '<p>con ' + f('I_u') + ' los ítems que ' + f('u') + ' evaluó. Es fácil de explicar ("porque viste X") y las similitudes entre ítems cambian poco, así que se precalculan.</p>'
    + formula('Factorización con sesgos (Koren, Bell y Volinsky, 2009)', r'\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i,\qquad \min\sum_{(u,i)\in\Omega}\big(r_{ui}-\hat r_{ui}\big)^2 + \lambda\Big(\sum_u\lVert p_u\rVert^2+\sum_i\lVert q_i\rVert^2+b_u^2+b_i^2\Big)',
              f(r'\Omega') + ': pares observados. Sin la regularización, con pocos datos por usuario el modelo memoriza.')
    + deriv('Derivación de ALS: cada paso es una regresión ridge', '<p>Con los ' + f('q_i') + ' fijos, la parte del objetivo que depende de ' + f('p_u') + ' es ' + f(r'\sum_{i\in I_u}(e_{ui}-q_i^\top p_u)^2+\lambda\lVert p_u\rVert^2') + ', con ' + f(r'e_{ui}=r_{ui}-\mu-b_u-b_i') + '. Es una regresión ridge donde los "datos" son los ' + f('q_i') + ' de los ítems que ' + f('u') + ' evaluó. Si ' + f('Q_u') + ' apila esos vectores como filas y ' + f('e_u') + ' los residuos:</p>'
        + F(r'\nabla_{p_u} = -2Q_u^\top(e_u - Q_up_u) + 2\lambda p_u = 0 \ \Longrightarrow\ p_u = (Q_u^\top Q_u+\lambda I)^{-1}Q_u^\top e_u.')
        + '<p>Lo mismo para cada ' + f('q_i') + ' con los ' + f('p_u') + ' fijos. Cada paso resuelve exactamente su subproblema, así que el objetivo no sube (descenso por coordenadas por bloques, como Lloyd y EM), y los usuarios se pueden resolver en paralelo.</p>')
    + deriv('Derivación de SGD', '<p>Para un solo par observado, la pérdida es ' + f(r'\ell = e^2+\lambda(\lVert p_u\rVert^2+\lVert q_i\rVert^2)') + ' con ' + f(r'e=r_{ui}-\hat r_{ui}') + '. Como ' + f(r'\partial e/\partial p_u=-q_i') + ':</p>'
        + F(r'\frac{\partial\ell}{\partial p_u} = -2e\,q_i + 2\lambda p_u \ \Longrightarrow\ p_u \leftarrow p_u + \eta\,(e\,q_i-\lambda p_u),\qquad q_i \leftarrow q_i + \eta\,(e\,p_u-\lambda q_i)')
        + '<p>(el 2 se absorbe en ' + f(r'\eta') + '), y para los sesgos ' + f(r'b_u\leftarrow b_u+\eta(e-\lambda b_u)') + '. Se recorren los pares en orden aleatorio, varias épocas. SGD es simple; ALS converge en menos pasadas y se paraleliza mejor.</p>')
    + '<p>Con datos <b>implícitos</b> (clics, compras, minutos vistos) no hay notas negativas: un cero puede ser "no me gusta" o "no lo vi". Hu, Koren y Volinsky (2008) tratan cada celda como preferencia 0/1 con una confianza que crece con la cantidad de interacción, y lo resuelven con ALS sobre la matriz completa.</p>'
    + ojo('Evaluar bien es la mitad del trabajo. Las notas de prueba no se usan para nada al entrenar (ni para los sesgos). Si hay tiempo, separa por fecha: entrenar con el pasado y evaluar en el futuro. El RMSE mide notas, pero lo que se muestra es una lista: mide también precisión@k y recall@k (ver <a href="../busqueda/#bq-metricas">evaluación de rankings</a>). '
          'Y piensa en el <b>arranque en frío</b> (usuarios o ítems sin historia: usa atributos o popularidad) y en el sesgo de popularidad (el modelo recomienda lo que ya se ve).'),
    demo(NOTAS + """Rm = np.full((nu, ni), np.nan)
Rm[tr['usuario'], tr['item']] = tr['nota']
C = np.nan_to_num(Rm - np.nanmean(Rm, axis=1, keepdims=True))   # resta el promedio de cada usuario; lo no visto queda en 0
nrm = np.linalg.norm(C, axis=0)
sim = (C.T @ C) / np.outer(nrm, nrm)                           # coseno entre ítems
np.fill_diagonal(sim, np.nan)
print('ítems más parecidos al 0:', np.argsort(-np.nan_to_num(sim[0], nan=-9))[:3])
real = Q0 @ Q0.T                                                # parecido verdadero de los gustos ocultos
m = ~np.isnan(sim)
print('correlación entre la similitud estimada y la verdadera:', round(np.corrcoef(sim[m], real[m])[0, 1], 2))""",
         'Filtrado colaborativo por ítems con las notas de entrenamiento: con unas 30 notas por ítem, la similitud estimada recupera solo en parte el parecido verdadero.'),
    Ej('<p>Notas sintéticas de 300 usuarios sobre 80 ítems, ya separadas en entrenamiento, validación y prueba. Calcula dos líneas base en <b>validación</b>: predecir siempre el promedio de entrenamiento, y promedio + sesgos regularizados '
       '(' + f(r'b_i=\sum(r-\mu)/(\lambda+n_i)') + ' primero, luego ' + f(r'b_u') + ' con los residuos, ' + f(r'\lambda=5') + '). Guarda ' + c('[rmse_media, rmse_sesgos]') + '.</p>',
       NOTAS + """mu = tr['nota'].mean()
lam_b = 5
b_i = ((tr['nota'] - mu).groupby(tr['item']).sum() / (lam_b + tr.groupby('item').size())).reindex(range(ni), fill_value=0).to_numpy()
res = ...
b_u = (res.groupby(tr['usuario']).sum() / (lam_b + tr.groupby('usuario').size())).reindex(range(nu), fill_value=0).to_numpy()
pred = ...
resultado = [rmse(va['nota'], mu), rmse(va['nota'], pred)]""",
       NOTAS + SESGOS + """pred = mu + b_u[va['usuario']] + b_i[va['item']]
resultado = [rmse(va['nota'], mu), rmse(va['nota'], pred)]""",
       "res = tr['nota'] − mu − b_i[tr['item']]; pred = mu + b_u[va['usuario']] + b_i[va['item']].", orden=True),
    Ej('<p>Agrega la factorización: completa el paso de usuarios de ALS (el de ítems ya está) con ' + f('k=3') + ', ' + f(r'\lambda=5') + ' y 10 vueltas sobre los residuos de los sesgos. Guarda el RMSE en validación.</p>',
       NOTAS + SESGOS + ALS_INI + """k, lam = 3, 5.0
g = np.random.default_rng(1)
Pm, Qm = g.normal(0, 0.1, (nu, k)), g.normal(0, 0.1, (ni, k))
for _ in range(10):
    for a in range(nu):
        Qa = Qm[ii[por_u[a]]]
        Pm[a] = ...
    for b in range(ni):
        Pb = Pm[uu[por_i[b]]]
        Qm[b] = np.linalg.solve(Pb.T @ Pb + lam * np.eye(k), Pb.T @ e[por_i[b]])
pred = mu + b_u[va['usuario']] + b_i[va['item']] + (Pm[va['usuario']] * Qm[va['item']]).sum(axis=1)
resultado = rmse(va['nota'], pred)""",
       NOTAS + SESGOS + ALS_INI + """k, lam = 3, 5.0
g = np.random.default_rng(1)
Pm, Qm = g.normal(0, 0.1, (nu, k)), g.normal(0, 0.1, (ni, k))
for _ in range(10):
    for a in range(nu):
        Qa = Qm[ii[por_u[a]]]
        Pm[a] = np.linalg.solve(Qa.T @ Qa + lam * np.eye(k), Qa.T @ e[por_u[a]])
    for b in range(ni):
        Pb = Pm[uu[por_i[b]]]
        Qm[b] = np.linalg.solve(Pb.T @ Pb + lam * np.eye(k), Pb.T @ e[por_i[b]])
pred = mu + b_u[va['usuario']] + b_i[va['item']] + (Pm[va['usuario']] * Qm[va['item']]).sum(axis=1)
resultado = rmse(va['nota'], pred)""",
       'Igual que el paso de ítems, con Qa y los residuos e[por_u[a]] del usuario a.'),
    '<p>El RMSE baja de 0,95 (sesgos) a cerca de 0,89. Prueba con ' + f(r'\lambda=1') + ': sube a 0,96, peor que la línea base. Con 3 dimensiones por usuario y unas 8 notas de entrenamiento cada uno, sin regularización suficiente el modelo memoriza.</p>',
    Ej('<p>Elige ' + f('k') + ' y ' + f(r'\lambda') + ' en validación entre ' + f(r'k\in\{1,3,6\}') + ' y ' + f(r'\lambda\in\{1,5\}') + ' (la función ' + c('als') + ' ya está) y, <b>una sola vez</b>, mide el modelo elegido en prueba junto a la línea base de sesgos. Guarda ' + c('[k, lam, rmse_prueba_sesgos, rmse_prueba_als]') + '.</p>',
       NOTAS + SESGOS + ALS_INI + """def als(k, lam, vueltas=10):
    g = np.random.default_rng(1)
    Pm, Qm = g.normal(0, 0.1, (nu, k)), g.normal(0, 0.1, (ni, k))
    for _ in range(vueltas):
        for a in range(nu):
            Qa = Qm[ii[por_u[a]]]; Pm[a] = np.linalg.solve(Qa.T @ Qa + lam * np.eye(k), Qa.T @ e[por_u[a]])
        for b in range(ni):
            Pb = Pm[uu[por_i[b]]]; Qm[b] = np.linalg.solve(Pb.T @ Pb + lam * np.eye(k), Pb.T @ e[por_i[b]])
    return Pm, Qm
def predecir(df, Pm, Qm):
    return mu + b_u[df['usuario']] + b_i[df['item']] + (Pm[df['usuario']] * Qm[df['item']]).sum(axis=1)
val = {}
for k in [1, 3, 6]:
    for lam in [1, 5]:
        Pm, Qm = als(k, lam)
        val[(k, lam)] = ...
k, lam = min(val, key=val.get)
Pm, Qm = als(k, lam)
base_te = mu + b_u[te['usuario']] + b_i[te['item']]
resultado = [k, lam, rmse(te['nota'], base_te), ...]""",
       NOTAS + SESGOS + ALS_INI + """def als(k, lam, vueltas=10):
    g = np.random.default_rng(1)
    Pm, Qm = g.normal(0, 0.1, (nu, k)), g.normal(0, 0.1, (ni, k))
    for _ in range(vueltas):
        for a in range(nu):
            Qa = Qm[ii[por_u[a]]]; Pm[a] = np.linalg.solve(Qa.T @ Qa + lam * np.eye(k), Qa.T @ e[por_u[a]])
        for b in range(ni):
            Pb = Pm[uu[por_i[b]]]; Qm[b] = np.linalg.solve(Pb.T @ Pb + lam * np.eye(k), Pb.T @ e[por_i[b]])
    return Pm, Qm
def predecir(df, Pm, Qm):
    return mu + b_u[df['usuario']] + b_i[df['item']] + (Pm[df['usuario']] * Qm[df['item']]).sum(axis=1)
val = {}
for k in [1, 3, 6]:
    for lam in [1, 5]:
        Pm, Qm = als(k, lam)
        val[(k, lam)] = rmse(va['nota'], predecir(va, Pm, Qm))
k, lam = min(val, key=val.get)
Pm, Qm = als(k, lam)
base_te = mu + b_u[te['usuario']] + b_i[te['item']]
resultado = [k, lam, rmse(te['nota'], base_te), rmse(te['nota'], predecir(te, Pm, Qm))]""",
       "val[(k, lam)] = rmse(va['nota'], predecir(va, Pm, Qm)); al final rmse(te['nota'], predecir(te, Pm, Qm)).", orden=True, rt=0.005),
    '<p>La validación elige ' + f('k=6') + ' y ' + f(r'\lambda=5') + ', y en prueba el RMSE baja de 0,89 a 0,82. Los datos se generaron con rango 3, pero con ' + f(r'\lambda=5') + ' las dimensiones sobrantes casi no estorban. La prueba se miró una sola vez, después de decidir.</p>',
    propuestos([
        ('Haz a mano un paso de SGD con ' + f(r'\mu=3{,}5') + ', ' + f(r'b_u=0{,}2') + ', ' + f(r'b_i=-0{,}1') + ', ' + f(r'p_u=(1,0)') + ', ' + f(r'q_i=(0{,}5;\,0{,}5)') + ', nota ' + f('r=4') + ', ' + f(r'\eta=0{,}1') + ' y ' + f(r'\lambda=0{,}1') + '.',
         f(r'\hat r = 3{,}5+0{,}2-0{,}1+0{,}5=4{,}1') + ', ' + f(r'e=-0{,}1') + '. ' + f(r'p_u\leftarrow(1,0)+0{,}1[(-0{,}05;-0{,}05)-(0{,}1;0)] = (0{,}985;\,-0{,}005)') + '. '
         + f(r'q_i\leftarrow(0{,}5;0{,}5)+0{,}1[(-0{,}1;0)-(0{,}05;0{,}05)]=(0{,}485;\,0{,}495)') + ' (con el ' + f('p_u') + ' anterior). ' + f(r'b_u\leftarrow0{,}2+0{,}1(-0{,}1-0{,}02)=0{,}188') + ', ' + f(r'b_i\leftarrow-0{,}1+0{,}1(-0{,}1+0{,}01)=-0{,}109') + '.'),
        ('Muestra que el sesgo regularizado ' + f(r'b_i=\sum_{u}(r_{ui}-\mu)/(\lambda+n_i)') + ' minimiza ' + f(r'\sum_u(r_{ui}-\mu-b_i)^2+\lambda b_i^2') + ' y explica qué hace con un ítem de una sola nota.',
         'Derivando: ' + f(r'-2\sum_u(r_{ui}-\mu-b_i)+2\lambda b_i=0\Rightarrow b_i(n_i+\lambda)=\sum_u(r_{ui}-\mu)') + '. Con ' + f('n_i=1') + ' y ' + f(r'\lambda=5') + ', el sesgo es la sexta parte de la desviación observada: una nota aislada casi no mueve la predicción (contracción hacia el promedio).'),
        ('Una empresa evalúa su recomendador separando las interacciones al azar y obtiene un recall@10 excelente, pero en producción rinde mucho menos. Da dos razones posibles y cómo evaluar mejor.',
         '(1) Fuga temporal: al separar al azar se entrena con interacciones posteriores a las de prueba (tendencias, secuelas, etc.); hay que separar por fecha. (2) Sesgo de exposición: los datos solo tienen lo que el sistema anterior mostró, y el modelo aprende a recomendar lo popular, que en la prueba al azar "acierta". Conviene evaluar por fecha, con usuarios nuevos aparte y, al final, con un experimento A/B.'),
    ]),
    check([
        ('¿Por qué empezar con sesgos antes de factorizar?', 'Porque explican buena parte de la variación (usuarios exigentes, ítems mejores) y dan una línea base honesta.'),
        ('¿Qué problema resuelve cada paso de ALS?', 'Una regresión ridge por usuario (o por ítem) con los otros vectores fijos.'),
        ('¿Qué es el arranque en frío?', 'Recomendar a usuarios o ítems sin historia; se resuelve con atributos, popularidad o preguntas iniciales.'),
    ]),
])

# ============================================================ Problemas tipo control
l_ctrl = Lec('controles-ns', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Intenta resolverlos en papel antes de abrir la pauta.</p>',
    control('Problema 1: k-medias, mínimos locales y Ward',
        '<p>Datos en 1D: ' + f(r'\{0,1,2,6,7,13\}') + ', ' + f('k=2') + '.</p><ol type="a"><li>Corre Lloyd desde ' + f(r'\mu=(0,13)') + ' hasta converger. ¿Qué inercia obtienes?</li>'
        '<li>Calcula la inercia de la partición ' + f(r'\{0,1,2\},\{6,7,13\}') + '. ¿Qué dice esto del resultado de (a)?</li>'
        '<li>En algún momento el clustering de Ward tiene los grupos ' + f(r'\{0,1,2\}') + ', ' + f(r'\{6,7\}') + ' y ' + f(r'\{13\}') + '. Calcula el costo de Ward de fusionar ' + f(r'\{6,7\}') + ' con cada uno de los otros dos. ¿Cuál elige?</li></ol>',
        '<ol type="a"><li>Asignación: el 6 queda a 6 del 0 y a 7 del 13, el 7 a 7 y 6: grupos ' + f(r'\{0,1,2,6\}') + ' y ' + f(r'\{7,13\}') + '. Centros ' + f(r'(2{,}25;\ 10)') + '. Nueva asignación: el 6 está a 3,75 y 4, el 7 a 4,75 y 3: nada cambia. '
        'Inercia ' + f(r'(2{,}25^2+1{,}25^2+0{,}25^2+3{,}75^2)+(3^2+3^2) = 20{,}75+18 = 38{,}75') + '.</li>'
        '<li>Centros 1 y ' + f(r'26/3\approx8{,}67') + ': ' + f(r'(1+0+1) + (7{,}11+2{,}78+18{,}78) \approx 30{,}67') + '. Es menor: Lloyd quedó en un mínimo local. Más partidas (o k-medias++) lo habrían evitado.</li>'
        '<li>' + f(r'\Delta(\{6,7\},\{13\}) = \frac{2\cdot1}{3}(6{,}5-13)^2 = \frac23\cdot42{,}25\approx28{,}17') + '; ' + f(r'\Delta(\{0,1,2\},\{6,7\}) = \frac{3\cdot2}{5}(1-6{,}5)^2 = 1{,}2\cdot30{,}25 = 36{,}3') + '. '
        'Ward fusiona ' + f(r'\{6,7\}') + ' con ' + f(r'\{13\}') + ' y termina en ' + f(r'\{0,1,2\},\{6,7,13\}') + ', la mejor partición de (b).</li></ol>'),
    control('Problema 2: PCA a mano',
        '<p>101 datos centrados en ' + f(r'\mathbb R^2') + ' tienen covarianza ' + f(r'S=\begin{pmatrix}5&2\\2&2\end{pmatrix}') + '.</p><ol type="a"><li>Encuentra los valores y vectores propios.</li><li>¿Qué fracción de la varianza explica la primera componente?</li>'
        '<li>¿Cuál es el error de reconstrucción total ' + f(r'\sum_i\lVert x_i-\hat x_i\rVert^2') + ' con una componente?</li><li>Para el dato ' + f(r'x=(1,1)') + ', calcula su puntaje en la primera componente, su reconstrucción y su error.</li></ol>',
        '<ol type="a"><li>Traza 7 y determinante 6: ' + f(r'\lambda^2-7\lambda+6=0\Rightarrow\lambda=6,\ 1') + '. Para 6: ' + f(r'-x+2y=0\Rightarrow w_1=(2,1)/\sqrt5') + '. Para 1: ' + f(r'w_2=(1,-2)/\sqrt5') + '.</li>'
        '<li>' + f(r'6/7\approx85{,}7\,\%') + '.</li><li>' + f(r'(n-1)\lambda_2 = 100\cdot1 = 100') + '.</li>'
        '<li>Puntaje ' + f(r'w_1^\top x = 3/\sqrt5\approx1{,}342') + '; reconstrucción ' + f(r'(3/\sqrt5)\,w_1 = (1{,}2;\ 0{,}6)') + '; error ' + f(r'\lVert(-0{,}2;\ 0{,}4)\rVert^2 = 0{,}2') + ' (que es ' + f(r'(w_2^\top x)^2 = (-1/\sqrt5)^2') + ').</li></ol>'),
    control('Problema 3: reglas y recomendación',
        '<p>Seis canastas: {pan, leche}, {pan, mantequilla}, {pan, mantequilla, leche}, {leche}, {pan, mantequilla}, {café}.</p><ol type="a"><li>Calcula confianza y lift de pan → mantequilla y de mantequilla → pan, y el lift de pan → leche. Interpreta.</li>'
        '<li>En un ALS con ' + f('k=1') + ', un usuario evaluó dos ítems con ' + f(r'q=(1,\ 2)') + ' y residuos (nota menos sesgos) ' + f(r'e=(0{,}5;\ 1{,}5)') + '. Con ' + f(r'\lambda=1') + ', calcula su ' + f('p_u') + ' y cuánto suma el término ' + f(r'p_uq_i') + ' para un ítem nuevo con ' + f(r'q_i=1{,}5') + '.</li>'
        '<li>¿Qué pasaría con ' + f('p_u') + ' si ' + f(r'\lambda\to\infty') + '? ¿Y si ' + f(r'\lambda=0') + '?</li></ol>',
        '<ol type="a"><li>sop(pan) = 4/6, sop(mantequilla) = 3/6, sop(pan, mantequilla) = 3/6. conf(pan → mant.) = 3/4; conf(mant. → pan) = 1; lift ' + f(r'=\frac{3/6}{(4/6)(3/6)} = 1{,}5') + ' en ambos sentidos. '
        'Pan y leche: sop conjunto 2/6, lift ' + f(r'=\frac{2/6}{(4/6)(3/6)} = 1') + ': independientes aunque la confianza (1/2) parezca alta. Toda la mantequilla se vende con pan; con 6 canastas, igual es una evidencia débil.</li>'
        '<li>' + f(r'p_u = \frac{\sum q_ie_i}{\sum q_i^2+\lambda} = \frac{0{,}5+3}{1+4+1} = \frac{3{,}5}{6}\approx0{,}583') + '. Para el ítem nuevo suma ' + f(r'0{,}583\cdot1{,}5\approx0{,}875') + ' a la predicción de sesgos.</li>'
        '<li>Con ' + f(r'\lambda\to\infty') + ', ' + f(r'p_u\to0') + ' y solo quedan los sesgos. Con ' + f(r'\lambda=0') + ', ' + f(r'p_u = 3{,}5/5 = 0{,}7') + ': mínimos cuadrados puros, que con pocos datos sobreajusta.</li></ol>'),
])

# ============================================================ Laboratorio
BASE_LAB = """from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
ped = pd.read_csv('pedidos.csv')
ped = ped[ped['estado'] != 'cancelado']
lin = (pd.read_csv('detalle.csv')
       .merge(pd.read_csv('productos.csv'), left_on='producto_id', right_on='id')
       .merge(ped, left_on='pedido_id', right_on='id', suffixes=('', '_p')))
lin['monto'] = lin['cantidad'] * lin['precio']
lin['fecha'] = pd.to_datetime(lin['fecha'])
hoy = pd.Timestamp('2026-12-01')
"""
lab = Lec('lab-segmentos', 'Laboratorio: segmentar los clientes de la tienda', 'RFM, transformaciones, elegir k con silueta y estabilidad, perfiles y clientes atípicos', 'Avanzado', [
    intro_lab('La tienda quiere segmentar a sus clientes para decidir a quién escribirle. ¿Hay grupos de clientes que se reproduzcan con otra muestra y que se puedan describir en una frase? ¿Qué clientes no calzan en ningún grupo?',
              'construir variables RFM (recencia, frecuencia, monto), transformar y escalar, elegir ' + f('k') + ' con silueta y estabilidad entre mitades, perfilar los grupos en unidades originales y detectar atípicos con LOF.',
              'Aquí no hay una respuesta correcta que predecir, así que el papel del conjunto de prueba lo cumple la <b>estabilidad</b>: los grupos se buscan en una mitad y se comprueban en la otra.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Arma una fila por cliente con: <b>recencia</b> (días entre su última compra y ' + c('hoy') + '), <b>frecuencia</b> (pedidos distintos), <b>monto</b> (suma de ' + c('monto') + ') y <b>categorías</b> distintas compradas. Guarda los promedios de las cuatro columnas.</p>',
             ini="rfm = lin.groupby('cliente_id').agg(\n    recencia=('fecha', lambda f: (hoy - f.max()).days),\n    frecuencia=...,\n    monto=...,\n    categorias=...,\n)\n",
             sol="rfm = lin.groupby('cliente_id').agg(\n    recencia=('fecha', lambda f: (hoy - f.max()).days),\n    frecuencia=('pedido_id', 'nunique'),\n    monto=('monto', 'sum'),\n    categorias=('categoria', 'nunique'),\n)\n",
             fin='resultado = rfm.mean()', pista="frecuencia=('pedido_id', 'nunique'), monto=('monto', 'sum'), categorias=('categoria', 'nunique').", orden=True),
        dict(texto='<p>Recencia, frecuencia y monto tienen colas largas a la derecha (unos pocos clientes compran muchísimo). Aplica ' + c('np.log1p') + ' a esas tres, deja categorías igual, estandariza todo y guarda la matriz de correlaciones de ' + c('Z') + '.</p>',
             ini="T = ...\nZ = StandardScaler().fit_transform(T)\nperm = np.random.default_rng(0).permutation(len(Z))   # dos mitades para medir estabilidad\nA, B = perm[:len(Z) // 2], perm[len(Z) // 2:]\n",
             sol="T = np.log1p(rfm[['recencia', 'frecuencia', 'monto']]).assign(categorias=rfm['categorias'])\nZ = StandardScaler().fit_transform(T)\nperm = np.random.default_rng(0).permutation(len(Z))   # dos mitades para medir estabilidad\nA, B = perm[:len(Z) // 2], perm[len(Z) // 2:]\n",
             fin='resultado = np.corrcoef(Z.T)', pista="np.log1p(rfm[['recencia', 'frecuencia', 'monto']]).assign(categorias=rfm['categorias']).", orden=True),
        dict(texto='<p>Frecuencia, monto y categorías están muy correlacionadas (cerca de 0,8): miden casi lo mismo, "cuánto compra". Los clientes ya están partidos en dos mitades, A y B. En la mitad A, calcula la silueta de ' + c('KMeans(k, n_init=4, random_state=0)') + ' para ' + f('k=2,\\dots,6') + '.</p>',
             ini="siluetas = []\nfor k in range(2, 7):\n    mA = KMeans(k, n_init=4, random_state=0).fit(Z[A])\n    siluetas.append(...)\n",
             sol="siluetas = []\nfor k in range(2, 7):\n    mA = KMeans(k, n_init=4, random_state=0).fit(Z[A])\n    siluetas.append(silhouette_score(Z[A], mA.labels_))\n",
             fin='resultado = siluetas', pista='silhouette_score(Z[A], mA.labels_).', orden=True, rt=0.01, sigue=False),
        dict(texto='<p>Ahora la estabilidad: para cada ' + f('k') + ', ajusta otro k-medias en la mitad B, etiqueta a <b>todos</b> los clientes con ambos modelos y guarda la lista de ARI entre las dos etiquetas.</p>',
             ini="estab = []\nfor k in range(2, 7):\n    mA = KMeans(k, n_init=4, random_state=0).fit(Z[A])\n    mB = ...\n    estab.append(...)\n",
             sol="estab = []\nfor k in range(2, 7):\n    mA = KMeans(k, n_init=4, random_state=0).fit(Z[A])\n    mB = KMeans(k, n_init=4, random_state=0).fit(Z[B])\n    estab.append(adjusted_rand_score(mA.predict(Z), mB.predict(Z)))\n",
             fin='resultado = estab', pista='mB se ajusta con Z[B]; compara mA.predict(Z) con mB.predict(Z).', orden=True, rt=0.01),
        dict(texto='<p>Elige el ' + f('k') + ' más estable (el primero si hay empate), ajusta k-medias con ese ' + f('k') + ' en todos los clientes y describe cada grupo en las unidades <b>originales</b>: promedio de las cuatro variables y número de clientes (' + c('n') + '), ordenado por monto de mayor a menor.</p>',
             ini="k_elegido = ...\nlab_final = KMeans(k_elegido, n_init=4, random_state=0).fit_predict(Z)\nperfil = ...\n",
             sol="k_elegido = range(2, 7)[int(np.argmax(estab))]\nlab_final = KMeans(k_elegido, n_init=4, random_state=0).fit_predict(Z)\n"
                 "perfil = rfm.groupby(lab_final).mean().assign(n=np.bincount(lab_final)).sort_values('monto', ascending=False).reset_index(drop=True)\n",
             fin='resultado = perfil', pista="range(2, 7)[int(np.argmax(estab))]; luego rfm.groupby(lab_final).mean().assign(n=np.bincount(lab_final)) y sort_values('monto', ascending=False).reset_index(drop=True).", rt=0.01, sigue=False),
        dict(texto='<p>Por último, ¿quién no calza? Calcula el LOF de cada cliente en ' + c('Z') + ' con ' + c('LocalOutlierFactor(n_neighbors=20)') + ' y guarda los ' + c('cliente_id') + ' de los 5 más atípicos, del más al menos atípico.</p>',
             ini="from sklearn.neighbors import LocalOutlierFactor\nlof = ...\natipicos = ...\n",
             sol="from sklearn.neighbors import LocalOutlierFactor\nlof = -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_\natipicos = list(rfm.index[np.argsort(-lof)[:5]])\n",
             fin='resultado = atipicos', pista='Cambia el signo de negative_outlier_factor_ y ordena con np.argsort(-lof).', orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='La silueta y la estabilidad coinciden: la estructura más clara es de dos grupos, clientes activos que compran seguido y de varias categorías, y clientes dormidos de una o dos compras hace meses. '
                 'Con tres grupos aparece un segmento intermedio, pero se reproduce peor entre mitades (ARI cerca de 0,7 contra 0,97). Entre los atípicos hay clientes de una sola compra muy barata y otros que compran muchísimo: '
                 'casos distintos que conviene mirar uno por uno, no borrar. Si una campaña usa estos segmentos, su efecto se mide con un experimento, no con el clustering.')

S.lecciones += [l_lloyd, l_jer, l_eval, l_pca, l_apriori, l_tsne, l_nmf, l_iso, l_rec, l_ctrl, lab]
S.subtitulo = 'k-medias, jerárquico, DBSCAN, PCA y kernels, t-SNE, NMF, reglas, anomalías y recomendación'
SECCION = S.ordenar()
