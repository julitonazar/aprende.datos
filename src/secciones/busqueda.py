"""Búsqueda y recuperación de información: amplía el curso antiguo con modelos, derivaciones, evaluación, índices y un laboratorio."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('busqueda')
for _l in S.lecciones:
    if _l.id == 'multimedia':
        _l.nivel = 'Intermedio'   # la versión panorama de multimedia es intermedia: queda antes de las lecciones avanzadas

RES = """import re
r = pd.read_csv('resenas.csv')
docs = [re.findall(r'\\w+', t.lower()) for t in r['texto']]       # cada reseña como lista de palabras
"""
INDICE = RES + """from collections import defaultdict
indice = defaultdict(list)                                         # término -> lista ordenada de ids
for i, ts in zip(r['id'], docs):
    for w in sorted(set(ts)):
        indice[w].append(i)
"""
INTERSECCION = """def interseccion(a, b):
    i = j = 0
    out, pasos = [], 0
    for _ in range(len(a) + len(b)):
        if i >= len(a) or j >= len(b):
            break
        pasos += 1
        if a[i] == b[j]:
            out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out, pasos
"""
# Corpus chico con sinónimos: chilenismos (variante A) y sus equivalentes (variante B), más palabras compartidas.
SINON = """rng = np.random.default_rng(3)
temas = [  # (palabras compartidas, variante A, variante B)
    ('motor rueda freno carretera', 'auto manejar estacionar bencina', 'coche conducir aparcar gasolina'),
    ('ropa talla tela algodón', 'polera chaqueta zapatillas calcetines', 'camiseta cazadora deportivas medias'),
    ('fruta mercado precio kilo', 'palta frutilla durazno choclo', 'aguacate fresa melocotón maíz'),
    ('casa pieza ventana cocina', 'departamento living lavaplatos refrigerador', 'piso salón fregadero nevera'),
    ('escuela clase tarea profesor', 'colegio apoderado prueba recreo', 'instituto tutor examen descanso'),
    ('transporte ciudad viaje pasaje', 'micro paradero celular estación', 'autobús parada móvil andén'),
]
docs, tema = [], []
for _ in range(300):                       # cada documento: un tema y una sola variante de vocabulario
    t, var = rng.integers(6), rng.integers(2)
    pal = list(rng.choice(temas[t][0].split(), rng.integers(2, 5))) + list(rng.choice(temas[t][1 + var].split(), rng.integers(2, 5)))
    docs.append(' '.join(pal)); tema.append(t)
tema = np.array(tema)
consultas = [(t, a + ' ' + b) for t in range(6) for a, b in [temas[t][1].split()[:2], temas[t][1].split()[2:]]]   # solo variante A
def ap(puntajes, t):                       # precisión promedio del ranking completo; relevantes = mismo tema
    rel = tema[np.argsort(-puntajes, kind='stable')] == t
    return (np.cumsum(rel) / np.arange(1, len(rel) + 1))[rel].mean()
"""

# ============================================================ booleano
l_bool = Lec('bq-booleano', 'Consultas booleanas y de frase: intersección eficiente e índice posicional', 'Intersección con dos punteros, orden de las listas, punteros de salto, frases y proximidad', 'Básico', [
    ideas('Una consulta Y se resuelve intersectando listas de documentos <b>ordenadas</b> con dos punteros, en tiempo ' + f(r'O(|a|+|b|)') + '. Con varias palabras, conviene empezar por las listas más cortas.',
          'Los <b>punteros de salto</b> permiten saltarse tramos de una lista larga; con unos ' + f(r'\sqrt{L}') + ' saltos por lista se equilibra lo que se salta con lo que cuesta guardarlos.',
          'Para buscar frases exactas ("llegó roto") el índice guarda también las <b>posiciones</b> de cada palabra en cada documento.'),
    receta('Intersección de dos listas ordenadas', ['Pon un puntero al inicio de cada lista.', 'Si los dos apuntan al mismo documento, guárdalo y avanza ambos.',
        'Si no, avanza el que apunta al documento menor (el otro no puede estar antes).', 'Termina cuando una lista se acaba. Cada comparación avanza al menos un puntero: a lo más ' + f(r'|a|+|b|') + ' pasos.'])
    + '<p>Para una consulta ' + f(r't_1\wedge t_2\wedge\cdots\wedge t_m') + ', el resultado nunca es más largo que la lista más corta. Por eso se procesa en orden creciente de frecuencia de documento (' + f(r'\mathrm{df}') + '): cada intersección intermedia queda chica. '
      'Con ' + c('O') + ' (unión) el resultado puede crecer; su tamaño se acota por ' + f(r'\mathrm{df}(t_1)+\mathrm{df}(t_2)') + ', y esa cota sirve para decidir el orden en una consulta que mezcla Y con O. ' + c('NO') + ' se resuelve recorriendo una lista y descartando lo que está en la otra.</p>'
    + '<h3>Punteros de salto</h3><p>Si una lista tiene ' + f('L') + ' elementos y pones un puntero cada ' + f('s') + ' posiciones, al buscar puedes saltar ' + f('s') + ' de una vez si el destino del salto no se pasa del documento buscado. '
      'Con saltos muy largos casi nunca se pueden usar; con saltos muy cortos hay demasiados que revisar y guardar. La heurística clásica es ' + f(r's\approx\sqrt L') + '. Una alternativa sin punteros es la <b>búsqueda galopante</b>: duplicar el paso (1, 2, 4, 8…) hasta pasarse y luego buscar en binario.</p>'
    + '<h3>Índice posicional</h3>' + formula('Entrada de un índice posicional', r'\text{término} \ \to\ \big[\,(d_1;\ p_{11},p_{12},\dots),\ (d_2;\ p_{21},\dots),\ \dots\big]',
        'Para la frase "' + f(r't_1\ t_2') + '" se intersectan los documentos y, en cada uno, se buscan posiciones ' + f('p') + ' de ' + f('t_1') + ' con ' + f('p+1') + ' en ' + f('t_2') + '. La proximidad ("a lo más 3 palabras") cambia ese ' + f('+1') + ' por una ventana.')
    + '<p>El índice posicional ocupa de 2 a 4 veces más que uno con solo documentos, porque guarda una entrada por <b>aparición</b>. Una alternativa para frases frecuentes es indexar pares de palabras (biword) como si fueran términos.</p>'
    + ojo('Antes de indexar hay que decidir cómo se normaliza el texto (minúsculas, tildes, plurales): la misma decisión se aplica a la consulta, o no van a calzar. Ver <a href="../texto/#limpiar">limpiar y tokenizar</a>.'),
    demo(INDICE + """largos = pd.Series({t: len(l) for t, l in indice.items()}).sort_values(ascending=False)
print('términos:', len(largos), ' entradas en total:', largos.sum(), ' largo medio de lista:', round(largos.mean(), 1))
print('listas más largas:', largos.head(5).to_dict())
a, b, c_ = set(indice['batería']), set(indice['cable']), set(indice['roto'])
print('batería O cable:', len(a | b), '  (batería O cable) Y NO roto:', len((a | b) - c_))""", 'El índice de las reseñas: cuántas listas hay, cuáles son las más largas y dos consultas booleanas con conjuntos.'),
    Ej('<p>Completa la intersección con dos punteros y aplícala a las listas de "batería" y "problema" de las reseñas. Guarda ' + c('[documentos_en_ambas, comparaciones]') + '.</p>',
       INDICE + """def interseccion(a, b):
    i = j = 0
    out, pasos = [], 0
    for _ in range(len(a) + len(b)):
        if i >= len(a) or j >= len(b):
            break
        pasos += 1
        if a[i] == b[j]:
            ...
        elif a[i] < b[j]:
            ...
        else:
            ...
    return out, pasos
res, pasos = interseccion(indice['batería'], indice['problema'])
resultado = [len(res), pasos]""",
       INDICE + INTERSECCION + """res, pasos = interseccion(indice['batería'], indice['problema'])
resultado = [len(res), pasos]""",
       'Si son iguales: out.append(a[i]) y avanza i y j; si a[i] < b[j], avanza i; si no, avanza j.', orden=True),
    '<p>Con dos punteros, el costo es casi la suma de los largos sin importar el orden: hay que recorrer la lista larga de todos modos. El orden empieza a importar cuando la lista corta busca dentro de la larga <b>saltando</b>, como en el ejercicio siguiente.</p>',
    Ej('<p>Tres términos en una colección de un millón de documentos, con ' + f(r'\mathrm{df}') + ' de 1.000, 50.000 y 200.000. La intersección busca cada elemento de la lista más corta en la más larga con búsqueda binaria (' + c('np.searchsorted') + '), y cuesta '
       + f(r'|\text{corta}|\cdot\lceil\log_2(|\text{larga}|+1)\rceil') + ' comparaciones. Calcula el costo total de la consulta Y procesando en orden creciente de ' + f(r'\mathrm{df}') + ' y en orden decreciente. Guarda ' + c('[pasos_creciente, pasos_decreciente]') + '.</p>',
       """rng = np.random.default_rng(0)
N = 1_000_000
listas = {t: np.sort(rng.choice(N, df, replace=False)) for t, df in [('a', 1_000), ('b', 50_000), ('c', 200_000)]}
def interseccion_binaria(x, y):
    corta, larga = (x, y) if len(x) <= len(y) else (y, x)
    pos = np.minimum(np.searchsorted(larga, corta), len(larga) - 1)    # búsqueda binaria de cada elemento
    pasos = len(corta) * int(np.ceil(np.log2(len(larga) + 1)))
    return corta[larga[pos] == corta], pasos
def y_varios(orden):
    actual, total = listas[orden[0]], 0
    for t in orden[1:]:
        actual, pasos = ...
        total += pasos
    return total
resultado = [y_varios(['a', 'b', 'c']), ...]""",
       """rng = np.random.default_rng(0)
N = 1_000_000
listas = {t: np.sort(rng.choice(N, df, replace=False)) for t, df in [('a', 1_000), ('b', 50_000), ('c', 200_000)]}
def interseccion_binaria(x, y):
    corta, larga = (x, y) if len(x) <= len(y) else (y, x)
    pos = np.minimum(np.searchsorted(larga, corta), len(larga) - 1)    # búsqueda binaria de cada elemento
    pasos = len(corta) * int(np.ceil(np.log2(len(larga) + 1)))
    return corta[larga[pos] == corta], pasos
def y_varios(orden):
    actual, total = listas[orden[0]], 0
    for t in orden[1:]:
        actual, pasos = interseccion_binaria(actual, listas[t])
        total += pasos
    return total
resultado = [y_varios(['a', 'b', 'c']), y_varios(['c', 'b', 'a'])]""",
       "actual, pasos = interseccion_binaria(actual, listas[t]); el orden decreciente es ['c', 'b', 'a'].", orden=True),
    '<p>Unas 17.000 comparaciones contra 914.000: más de 50 veces. En orden creciente, la primera intersección deja unos 50 documentos y buscarlos en la lista de 200.000 cuesta casi nada; en orden decreciente se buscan 50.000 documentos de una vez.</p>',
    Ej('<p>Construye un índice posicional de las reseñas y cuenta cuántas contienen la frase "muy bien", cuántas la frase "bien muy" y cuántas tienen ambas palabras en cualquier lugar. Guarda ' + c('[frase_muy_bien, frase_bien_muy, con_ambas]') + '.</p>',
       RES + """from collections import defaultdict
posic = defaultdict(lambda: defaultdict(list))          # término -> {doc: [posiciones]}
for d, ts in enumerate(docs):
    for p, w in enumerate(ts):
        posic[w][d].append(p)
def tiene_frase(d, t1, t2):
    return ...
comunes = set(posic['muy']) & set(posic['bien'])
resultado = [sum(tiene_frase(d, 'muy', 'bien') for d in comunes), sum(tiene_frase(d, 'bien', 'muy') for d in comunes), len(comunes)]""",
       RES + """from collections import defaultdict
posic = defaultdict(lambda: defaultdict(list))          # término -> {doc: [posiciones]}
for d, ts in enumerate(docs):
    for p, w in enumerate(ts):
        posic[w][d].append(p)
def tiene_frase(d, t1, t2):
    return any(p + 1 in posic[t2][d] for p in posic[t1][d])
comunes = set(posic['muy']) & set(posic['bien'])
resultado = [sum(tiene_frase(d, 'muy', 'bien') for d in comunes), sum(tiene_frase(d, 'bien', 'muy') for d in comunes), len(comunes)]""",
       'any(p + 1 in posic[t2][d] for p in posic[t1][d]).', orden=True),
    '<p>Casi todas las reseñas con ambas palabras (765 de 771) dicen "muy bien", y 107 contienen "bien muy", que aparece al cruzar una oración ("…bien. Muy cómodo"; la tokenización borró el punto). El índice posicional distingue el orden; uno sin posiciones no puede.</p>',
    propuestos([
        ('Tres términos tienen ' + f(r'\mathrm{df}') + ' de 1.000, 50.000 y 200.000. Estima el costo (comparaciones) de la consulta Y en orden creciente y decreciente, suponiendo que cada intersección intermedia mide lo que la lista más corta.',
         'Creciente: ' + f('1.000+50.000') + ', y el intermedio mide a lo más 1.000; luego ' + f('1.000+200.000') + '. Total ≈ 252.000. Decreciente: ' + f('200.000+50.000') + ', intermedio ≤ 50.000; luego ' + f('50.000+1.000') + '. Total ≈ 301.000, y en la práctica peor porque el intermedio grande se escribe en memoria. Con punteros de salto o búsqueda galopante, el orden creciente baja a cerca de ' + f(r'1.000\cdot\log') + ' del largo de las otras listas.'),
        ('Una lista tiene ' + f('L=10.000') + ' documentos. ¿Cuántos punteros de salto pondrías y cada cuánto? Si al intersectar con una lista de 10 documentos repartidos, cada búsqueda revisa en promedio la mitad de los saltos y luego la mitad de un tramo, ¿cuántas comparaciones cuesta?',
         f(r'\sqrt{10.000}=100') + ' punteros, uno cada 100. Cada búsqueda: unos 50 saltos más 50 posiciones dentro del tramo, ~100 comparaciones; por 10 documentos, ~1.000, contra ~10.000 sin saltos. (Con búsqueda galopante sería aún menos.)'),
        ('Describe cómo resolver "auto" CERCA/3 "eléctrico" (a lo más 3 palabras de distancia, en cualquier orden) con un índice posicional y cuánto cuesta en cada documento.',
         'Intersecta los documentos de ambas listas. En cada documento común recorre las dos listas de posiciones ordenadas con dos punteros: si ' + f(r'|p-p^\prime|\le3') + ' hay calce; si no, avanza el menor. Cuesta ' + f(r'O(n_1+n_2)') + ' por documento, con ' + f(r'n_1,n_2') + ' las apariciones de cada término en él.'),
    ]),
    check([
        ('¿Por qué las listas del índice se guardan ordenadas?', 'Para intersectarlas en tiempo lineal con dos punteros (y comprimir las diferencias).'),
        ('¿En qué orden procesas una consulta Y de varias palabras?', 'De menor a mayor df, para que los resultados intermedios sean chicos.'),
        ('¿Qué guarda de más un índice posicional?', 'Las posiciones de cada aparición del término en cada documento.'),
    ]),
])

# ============================================================ vectorial
MINI = """docs = ['el gato come pescado y el gato duerme',
        'el perro come carne',
        'el gato y el perro juegan',
        'pescado fresco en el mercado']
consulta = 'gato pescado'
voc = sorted({w for d in docs for w in d.split()})
tf = np.array([[d.split().count(w) for w in voc] for d in docs], float)     # documentos × términos
tq = np.array([consulta.split().count(w) for w in voc], float)
"""
l_vec = Lec('bq-vectorial', 'Modelo vectorial a fondo: TF-IDF, coseno y retroalimentación de Rocchio', 'Variantes de tf e idf, por qué el idf es un logaritmo, normalización por largo y mejorar la consulta con lo encontrado', 'Básico', [
    ideas('En el modelo vectorial, documentos y consultas son vectores en el espacio de términos, con pesos ' + f(r'w_{t,d}=\mathrm{tf}\cdot\mathrm{idf}') + ', y el puntaje es el <b>coseno</b> entre ellos.',
          'El <b>idf</b> ' + f(r'\log(N/\mathrm{df}_t)') + ' es la información de saber que el término aparece: los términos raros discriminan, los que están en todos los documentos no aportan nada.',
          'La retroalimentación de <b>Rocchio</b> mueve la consulta hacia los documentos relevantes (o los primeros resultados, si no hay juicios) y suma términos que la persona no escribió.'),
    '<p>Lo básico de TF-IDF está en <a href="../texto/#bolsa">bolsa de palabras y TF-IDF</a>; aquí se mira como modelo de búsqueda.</p>'
    + tabla(['componente', 'variantes comunes', 'para qué'], [
        ['tf', f(r'\mathrm{tf}') + ', ' + f(r'1+\log\mathrm{tf}') + ' (sublineal), binario', 'que la décima aparición pese menos que la primera'],
        ['idf', f(r'\log\frac{N}{\mathrm{df}}') + ', ' + f(r'\log\frac{1+N}{1+\mathrm{df}}+1') + ' (scikit-learn)', 'bajar el peso de lo común'],
        ['normalización', 'coseno (dividir por la norma), por largo pivotado', 'que un documento largo no gane solo por largo']])
    + formula('Puntaje del modelo vectorial', r'\mathrm{sim}(q,d) = \cos(\vec q,\vec d) = \frac{\sum_t w_{t,q}\,w_{t,d}}{\lVert\vec q\rVert\,\lVert\vec d\rVert},\qquad w_{t,d} = (1+\log_{10}\mathrm{tf}_{t,d})\cdot\log_{10}\frac{N}{\mathrm{df}_t}\ \ (\mathrm{tf}>0)',
              'Es el esquema "ltc" de la notación SMART: tf logarítmico, idf y normalización coseno.')
    + deriv('Por qué el idf es un logaritmo', '<p>Si eliges un documento al azar, la probabilidad de que contenga ' + f('t') + ' es ' + f(r'P(t)=\mathrm{df}_t/N') + '. La información (sorpresa) de ese evento es ' + f(r'-\log P(t)=\log(N/\mathrm{df}_t)') + ': el idf. '
        'Spärck Jones (1972) lo propuso por su efecto empírico; esta lectura explica por qué el logaritmo y no ' + f(r'N/\mathrm{df}') + ' directamente: la información de dos términos independientes se <b>suma</b> (' + f(r'-\log P(t_1)P(t_2)') + '), y así los puntajes se suman término a término. '
        'En la lección de BM25 sale una justificación probabilística más fina con la misma forma.</p>')
    + formula('Retroalimentación de Rocchio (1971)', r'\vec q_{\text{nueva}} = \alpha\,\vec q + \frac{\beta}{|D_r|}\sum_{d\in D_r}\vec d - \frac{\gamma}{|D_n|}\sum_{d\in D_n}\vec d',
              f('D_r') + ' y ' + f('D_n') + ': documentos marcados relevantes y no relevantes. Valores típicos ' + f(r'\alpha=1,\ \beta=0{,}75,\ \gamma=0{,}15') + '; los pesos negativos se cortan a 0.')
    + '<p>Sin juicios de nadie, la <b>retroalimentación ciega</b> (pseudo-relevance feedback) supone que los primeros ' + f('k') + ' resultados son relevantes. Funciona cuando la primera búsqueda es razonable y agrega términos relacionados; '
      'si los primeros resultados son malos, empeora la deriva de la consulta (<i>query drift</i>).</p>'
    + ojo('El coseno compara direcciones: dos documentos con las mismas proporciones de palabras tienen coseno 1 aunque uno sea diez veces más largo. Eso a veces castiga de más a los documentos largos, que de verdad tienen más temas; BM25 maneja el largo de forma más fina.'),
    demo(MINI + """from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(token_pattern=r'\\S+')
M = vec.fit_transform(docs)
print('idf de scikit-learn:', dict(zip(vec.get_feature_names_out(), vec.idf_.round(2))))
print('coseno con la consulta:', (M @ vec.transform([consulta]).T).toarray().ravel().round(3))""",
         'Lo mismo con scikit-learn: su idf es ln((1 + N)/(1 + df)) + 1 y usa tf sin logaritmo, así que "el" no queda en cero. El primero y el último no cambian, pero los documentos 3 y 4 casi empatan y se invierten: los detalles del esquema de pesos mueven el orden de los casos parejos.', pkgs='scikit-learn'),
    Ej('<p>Calcula a mano (con NumPy) los pesos ltc de los cuatro documentos y de la consulta "gato pescado" y guarda el coseno de la consulta con cada documento. Usa logaritmos en base 10.</p>',
       MINI + """N = len(docs)
df = (tf > 0).sum(axis=0)
idf = np.log10(N / df)
def ltc(m):
    w = np.where(m > 0, 1 + np.log10(np.where(m > 0, m, 1)), 0) * idf
    return ...                       # normaliza cada fila a norma 1 (cuidado con filas de ceros)
D, q = ltc(tf), ltc(tq[None, :])[0]
resultado = D @ q""",
       MINI + """N = len(docs)
df = (tf > 0).sum(axis=0)
idf = np.log10(N / df)
def ltc(m):
    w = np.where(m > 0, 1 + np.log10(np.where(m > 0, m, 1)), 0) * idf
    return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)   # normaliza cada fila a norma 1
D, q = ltc(tf), ltc(tq[None, :])[0]
resultado = D @ q""",
       'Divide cada fila por np.linalg.norm(w, axis=1, keepdims=True) (con un piso para no dividir por 0).', orden=True),
    '<p>"el" aparece en los cuatro documentos: su idf es ' + f(r'\log_{10}1=0') + ' y no influye. El documento 1, con "gato" dos veces y "pescado", queda primero (0,55) y el 2 tiene coseno 0. El 3 ("gato") queda antes que el 4 ("pescado") aunque ambos términos tienen el mismo idf: el 4 tiene tres palabras únicas (fresco, en, mercado) que alargan su vector y diluyen el coseno.</p>',
    Ej('<p>Un corpus con sinónimos: cada documento habla de un tema con chilenismos ("palta", "polera") o con sus equivalentes ("aguacate", "camiseta"), más algunas palabras compartidas. Las consultas usan solo chilenismos. '
       'Mide la precisión promedio (MAP, con el ranking completo) con TF-IDF y después de una retroalimentación ciega de Rocchio con los 10 primeros resultados (' + f(r'\alpha=1,\ \beta=0{,}75') + '). Guarda ' + c('[map_tfidf, map_rocchio]') + '.</p>',
       SINON + """from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer()
M = vec.fit_transform(docs).toarray()
antes, despues = [], []
for t, q in consultas:
    qv = vec.transform([q]).toarray()[0]
    s = M @ qv
    antes.append(ap(s, t))
    top10 = np.argsort(-s, kind='stable')[:10]
    q2 = ...
    despues.append(ap(M @ q2, t))
resultado = [np.mean(antes), np.mean(despues)]""",
       SINON + """from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer()
M = vec.fit_transform(docs).toarray()
antes, despues = [], []
for t, q in consultas:
    qv = vec.transform([q]).toarray()[0]
    s = M @ qv
    antes.append(ap(s, t))
    top10 = np.argsort(-s, kind='stable')[:10]
    q2 = 1.0 * qv + 0.75 * M[top10].mean(axis=0)
    despues.append(ap(M @ q2, t))
resultado = [np.mean(antes), np.mean(despues)]""",
       'q2 = 1.0 * qv + 0.75 * M[top10].mean(axis=0).', orden=True),
    '<p>El MAP sube de 0,60 a 1,0. TF-IDF encuentra los documentos escritos con chilenismos, pero los que usan la otra variante solo comparten las palabras generales del tema. La retroalimentación agrega esas palabras a la consulta y los trae. (El corpus es fácil a propósito: los temas no comparten palabras, así que no hay deriva.)</p>',
    propuestos([
        ('En una colección de ' + f('N=1.000.000') + ' documentos, calcula el idf (base 10) de términos con ' + f(r'\mathrm{df}=1,\ 100,\ 10.000') + ' y ' + f('1.000.000') + '.',
         '6, 4, 2 y 0. Un término en todos los documentos no discrimina nada.'),
        ('Muestra que, con vectores normalizados, ordenar por coseno es lo mismo que ordenar por distancia euclidiana.',
         'Si ' + f(r'\lVert q\rVert=\lVert d\rVert=1') + ', ' + f(r'\lVert q-d\rVert^2 = 2-2\cos(q,d)') + ': la distancia es una función decreciente del coseno, así que el orden es el mismo. Por eso los índices de vecinos cercanos sirven para buscar por coseno.'),
        ('Explica por qué Rocchio ciego mejora el MAP en el corpus de sinónimos y en qué caso podría empeorar los resultados.',
         'Los primeros resultados usan chilenismos y también las palabras compartidas del tema (motor, rueda…). Al sumarlos a la consulta, esas palabras compartidas pasan a tener peso y traen documentos escritos con la otra variante. Si los primeros 10 fueran de otro tema (consulta ambigua), la consulta derivaría hacia ese tema y empeoraría.'),
    ]),
    check([
        ('¿Qué peso tiene un término que aparece en todos los documentos?', 'Cero con idf = log(N/df): no ayuda a distinguir.'),
        ('¿Por qué usar tf logarítmico?', 'Para que repetir una palabra muchas veces no domine el puntaje.'),
        ('¿Qué hace la retroalimentación ciega?', 'Supone relevantes los primeros resultados y mueve la consulta hacia ellos, sumando términos relacionados.'),
    ]),
])

# ============================================================ BM25
l_bm25 = Lec('bq-bm25', 'BM25: de dónde sale cada término', 'Principio de ordenamiento probabilístico, modelo de independencia binaria, peso de Robertson–Spärck Jones, saturación y largo', 'Intermedio', [
    ideas('El <b>principio de ordenamiento probabilístico</b> (Robertson, 1977) dice que ordenar por probabilidad de relevancia es óptimo. Con supuestos de independencia, eso da una suma de pesos por término.',
          'Sin información de relevancia, el peso de cada término es ' + f(r'\log\frac{N-\mathrm{df}+0{,}5}{\mathrm{df}+0{,}5}') + ': un idf que sale de la teoría, no de una intuición.',
          'BM25 agrega dos correcciones empíricas: la frecuencia del término se <b>satura</b> (parámetro ' + f('k_1') + ') y se normaliza por el <b>largo</b> del documento (parámetro ' + f('b') + ').'),
    formula('BM25', r'\mathrm{BM25}(q,d) = \sum_{t\in q}\ \mathrm{idf}(t)\cdot\frac{\mathrm{tf}_{t,d}\,(k_1+1)}{\mathrm{tf}_{t,d} + k_1\big(1-b+b\,\frac{|d|}{\overline{|d|}}\big)},\qquad \mathrm{idf}(t)=\ln\Big(1+\frac{N-\mathrm{df}_t+0{,}5}{\mathrm{df}_t+0{,}5}\Big)',
            'Valores típicos ' + f(r'k_1\in[1{,}2;\,2]') + ', ' + f(r'b=0{,}75') + '. El 1 dentro del logaritmo (como en Lucene y Elasticsearch) evita idf negativos para términos en más de la mitad de los documentos.')
    + deriv('Derivación: del principio probabilístico al peso de Robertson–Spärck Jones', '<p>Representa un documento por los términos de la consulta que contiene, ' + f(r'x_t\in\{0,1\}') + '. Ordenar por ' + f(r'P(R\mid d)') + ' es lo mismo que ordenar por la razón de chances, y por Bayes:</p>'
        + F(r'\frac{P(R\mid d)}{P(\bar R\mid d)} = \frac{P(d\mid R)}{P(d\mid\bar R)}\cdot\frac{P(R)}{P(\bar R)}.')
        + '<p>El segundo factor no depende del documento. Supón que los términos son independientes dado que el documento es relevante (y dado que no lo es), con ' + f(r'p_t=P(x_t=1\mid R)') + ' y ' + f(r'u_t=P(x_t=1\mid\bar R)') + ':</p>'
        + F(r'\log\frac{P(d\mid R)}{P(d\mid\bar R)} = \sum_t\Big[x_t\log\frac{p_t}{u_t} + (1-x_t)\log\frac{1-p_t}{1-u_t}\Big] = \sum_{t:\,x_t=1}\underbrace{\log\frac{p_t(1-u_t)}{u_t(1-p_t)}}_{w_t} + \text{cte}.')
        + '<p>Solo suman los términos presentes, cada uno con peso ' + f('w_t') + '. Si se conocen ' + f('R') + ' documentos relevantes, de los que ' + f('r') + ' contienen ' + f('t') + ', se estima ' + f(r'p_t\approx r/R') + ' y ' + f(r'u_t\approx(\mathrm{df}-r)/(N-R)') + '; sumar 0,5 a cada conteo evita ceros:</p>'
        + F(r'w_t = \log\frac{(r+0{,}5)\,(N-\mathrm{df}-R+r+0{,}5)}{(R-r+0{,}5)\,(\mathrm{df}-r+0{,}5)}\quad\text{(peso RSJ, 1976)}.')
        + '<p>Sin información (' + f('R=r=0') + '), queda ' + f(r'\log\frac{N-\mathrm{df}+0{,}5}{\mathrm{df}+0{,}5}') + ': equivale a suponer ' + f(r'p_t=0{,}5') + ' y ' + f(r'u_t\approx\mathrm{df}/N') + '. Para un término raro es casi ' + f(r'\log(N/\mathrm{df})') + ', el idf clásico.</p>')
    + '<h3>Saturación y largo</h3><p>El modelo binario ignora cuántas veces aparece el término. Robertson y Walker (1994) partieron de un modelo de "elitismo" con dos Poisson (el documento trata o no del término) y lo aproximaron con una curva que sube rápido y se satura: '
      + f(r'\mathrm{tf}/(\mathrm{tf}+k_1)') + '. El factor ' + f(r'(k_1+1)') + ' hace que un término con ' + f(r'\mathrm{tf}=1') + ' en un documento de largo promedio pese 1, y el máximo es ' + f('k_1+1') + '. '
      'La normalización por largo reemplaza ' + f('k_1') + ' por ' + f(r'K = k_1(1-b+b\,|d|/\overline{|d|})') + ': en un documento largo cada aparición vale menos, porque es más probable por azar. Con ' + f('b=0') + ' no se normaliza; con ' + f('b=1') + ' se normaliza del todo.</p>'
    + '<p>Variantes conocidas: <b>BM25F</b> combina campos (título, cuerpo, enlaces) con pesos y largos propios antes de saturar; y para consultas largas se agrega un factor de saturación para la frecuencia del término en la consulta (' + f('k_3') + ').</p>'
    + ojo('Con la fórmula sin el 1 dentro del logaritmo, un término que está en más de la mitad de los documentos tiene idf negativo, y aparecer en un documento le resta puntaje. Revisa qué versión implementa tu herramienta antes de comparar números.'),
    demo(RES + """from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
N, largo = len(docs), np.array([len(d) for d in docs]); prom = largo.mean()
tf, df = [Counter(d) for d in docs], Counter(w for d in docs for w in set(d))
def bm25(q, k1=1.2, b=0.75):
    s = np.zeros(N)
    for t in q.split():
        f_t = np.array([c[t] for c in tf])
        s += np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * f_t * (k1 + 1) / (f_t + k1 * (1 - b + b * largo / prom))
    return s
vec = TfidfVectorizer(); M = vec.fit_transform(r['texto'])
q = 'mala calidad cable'
for nombre, s in [('BM25', bm25(q)), ('TF-IDF', (M @ vec.transform([q]).T).toarray().ravel())]:
    print(nombre); [print('  ', round(s[i], 2), r['texto'][i]) for i in np.argsort(-s, kind='stable')[:3]]""",
         'Los tres primeros resultados de BM25 y de TF-IDF para la misma consulta en las reseñas.', pkgs='scikit-learn'),
    Ej('<p>Implementa BM25 (' + f(r'k_1=1{,}2') + ', ' + f(r'b=0{,}75') + ', idf con el 1) sobre las reseñas para la consulta "batería problema" y guarda los 5 puntajes más altos, de mayor a menor.</p>',
       RES + """from collections import Counter
N = len(docs)
largo = np.array([len(d) for d in docs])
prom = largo.mean()
tf = [Counter(d) for d in docs]
df = Counter(w for d in docs for w in set(d))
def bm25(consulta, k1=1.2, b=0.75):
    s = np.zeros(N)
    for t in consulta.split():
        idf = ...
        f_t = np.array([c[t] for c in tf])
        s += ...
    return s
resultado = np.sort(bm25('batería problema'))[::-1][:5]""",
       RES + """from collections import Counter
N = len(docs)
largo = np.array([len(d) for d in docs])
prom = largo.mean()
tf = [Counter(d) for d in docs]
df = Counter(w for d in docs for w in set(d))
def bm25(consulta, k1=1.2, b=0.75):
    s = np.zeros(N)
    for t in consulta.split():
        idf = np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        f_t = np.array([c[t] for c in tf])
        s += idf * f_t * (k1 + 1) / (f_t + k1 * (1 - b + b * largo / prom))
    return s
resultado = np.sort(bm25('batería problema'))[::-1][:5]""",
       'idf = ln(1 + (N − df + 0,5)/(df + 0,5)); cada término suma idf · f(k1 + 1)/(f + k1(1 − b + b·largo/prom)).', orden=True),
    Ej('<p>Mira el efecto del largo: calcula solo el factor de frecuencia ' + f(r'\frac{\mathrm{tf}(k_1+1)}{\mathrm{tf}+k_1(1-b+b|d|/\overline{|d|})}') + ' con ' + f(r'\mathrm{tf}=3') + ', ' + f(r'k_1=1{,}2') + ', largo promedio 50, para documentos de largo 10 y 100 y ' + f(r'b\in\{0;\ 0{,}75;\ 1\}') + '. '
       'Guarda los seis valores en el orden (b=0, largo 10), (b=0, largo 100), (b=0,75, largo 10), …</p>',
       """def factor(tf, largo, b, k1=1.2, prom=50):
    return ...
resultado = [factor(3, L, b) for b in [0, 0.75, 1] for L in [10, 100]]""",
       """def factor(tf, largo, b, k1=1.2, prom=50):
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * largo / prom))
resultado = [factor(3, L, b) for b in [0, 0.75, 1] for L in [10, 100]]""",
       'tf·(k1 + 1)/(tf + k1·(1 − b + b·largo/prom)).', orden=True),
    '<p>Con ' + f('b=0') + ' los dos documentos valen lo mismo (1,57). Con ' + f(r'b=0{,}75') + ', las tres apariciones valen 1,90 en el documento corto y 1,29 en el largo; con ' + f('b=1') + ', 2,04 y 1,22. El máximo posible es ' + f(r'k_1+1=2{,}2') + '.</p>',
    Ej('<p>Peso RSJ con información de relevancia: en una colección de ' + f('N=10.000') + ' documentos, un término aparece en 200. De 20 documentos juzgados relevantes, 15 lo contienen. Calcula el peso sin información y con ella (logaritmo natural). Guarda ' + c('[w_sin, w_con]') + '.</p>',
       """N, df, R, r = 10_000, 200, 20, 15
w_sin = ...
w_con = ...
resultado = [w_sin, w_con]""",
       """N, df, R, r = 10_000, 200, 20, 15
w_sin = np.log((N - df + 0.5) / (df + 0.5))
w_con = np.log((r + 0.5) * (N - df - R + r + 0.5) / ((R - r + 0.5) * (df - r + 0.5)))
resultado = [w_sin, w_con]""",
       'Sin información: ln((N − df + 0,5)/(df + 0,5)). Con información, el peso RSJ con los cuatro conteos.', orden=True),
    '<p>El peso sube de 3,89 a 5,00: saber que el término está en 15 de 20 relevantes (y solo en 2 % de la colección) lo vuelve mucho más indicativo. Es la base teórica de la retroalimentación de relevancia en el modelo probabilístico.</p>',
    propuestos([
        ('Muestra que, con ' + f(r'p_t=0{,}5') + ' y ' + f(r'u_t=\mathrm{df}/N') + ', el peso ' + f('w_t') + ' es ' + f(r'\log\frac{N-\mathrm{df}}{\mathrm{df}}') + '.',
         'Con ' + f(r'p_t=0{,}5') + ', ' + f(r'\frac{p_t}{1-p_t}=1') + '. Queda ' + f(r'w_t=\log\frac{1-u_t}{u_t} = \log\frac{1-\mathrm{df}/N}{\mathrm{df}/N} = \log\frac{N-\mathrm{df}}{\mathrm{df}}') + '.'),
        ('Calcula a mano el puntaje BM25 de un documento de largo 20 (promedio 20) que contiene una vez el término A (idf 2) y tres veces el término B (idf 0,5), con ' + f(r'k_1=1{,}2,\ b=0{,}75') + '.',
         'Con largo igual al promedio, ' + f(r'K=k_1=1{,}2') + '. A: ' + f(r'2\cdot\frac{1\cdot2{,}2}{1+1{,}2}=2') + '. B: ' + f(r'0{,}5\cdot\frac{3\cdot2{,}2}{3+1{,}2}=0{,}5\cdot1{,}571=0{,}786') + '. Total ' + f(r'\approx2{,}786') + '. Tres apariciones de B valen menos que una de A: manda el idf.'),
        ('¿Qué pasa con BM25 cuando ' + f(r'k_1\to0') + ' y cuando ' + f(r'k_1\to\infty') + '?',
         'Con ' + f(r'k_1\to0') + ', el factor vale 1 si el término aparece y 0 si no: modelo binario (solo idf). Con ' + f(r'k_1\to\infty') + ', el factor es aproximadamente ' + f(r'\mathrm{tf}\,/\,(1-b+b|d|/\overline{|d|})') + ': crece linealmente con tf, sin saturación.'),
    ]),
    check([
        ('¿Qué supuesto lleva a que el puntaje sea una suma por término?', 'La independencia de los términos dado relevante y dado no relevante.'),
        ('¿Para qué sirve k1?', 'Para controlar qué tan rápido se satura el aporte de las repeticiones de un término.'),
        ('¿Qué hace b = 0?', 'Desactiva la normalización por largo del documento.'),
    ]),
])

# ============================================================ métricas
l_met = Lec('bq-metricas', 'Evaluación a fondo: MAP, nDCG, colecciones de prueba y significancia', 'Curvas de precisión y recall, por qué se normaliza el DCG, juicios incompletos y pruebas pareadas', 'Intermedio', [
    ideas('Una colección de prueba tiene documentos, consultas y <b>juicios de relevancia</b>. Como no se puede juzgar todo, en TREC se juzga el "pozo" de los primeros resultados de varios sistemas.',
          'El <b>nDCG</b> divide el DCG por el del ranking ideal. Sin normalizar, las consultas con muchos documentos muy relevantes pesarían más en el promedio solo por ser "fáciles".',
          'Dos sistemas se comparan con una prueba <b>pareada</b> sobre las consultas (cada consulta es una observación), no mirando solo la diferencia de promedios.'),
    '<p>Las definiciones básicas (precisión@k, recall@k, AP, MRR) están en la lección antigua de este curso y en <a href="../llm/#rag">RAG</a>. Aquí van sus propiedades y cómo se usan.</p>'
    + formula('Precisión promedio y su curva', r'\mathrm{AP} = \frac{1}{|R|}\sum_{k=1}^{n}P@k\cdot\mathrm{rel}_k,\qquad p_{\text{interp}}(\rho) = \max_{\rho^\prime\ge\rho}\,p(\rho^\prime)',
              'AP aproxima el área bajo la curva de precisión contra recall. La precisión interpolada en el nivel de recall ' + f(r'\rho') + ' es la mejor precisión alcanzada con recall al menos ' + f(r'\rho') + '; se reporta en 11 niveles (0; 0,1; …; 1).')
    + formula('DCG y nDCG (Järvelin y Kekäläinen, 2002)', r'\mathrm{DCG@}k=\sum_{i=1}^k\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)},\qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}\in[0,1]',
              'La propuesta original usaba la ganancia ' + f(r'\mathrm{rel}_i') + ' directamente; la ganancia ' + f(r'2^{\mathrm{rel}_i}-1') + ', que premia más los grados altos, es la variante que se popularizó en los buscadores web.')
    + deriv('Derivación: el ranking ideal ordena por relevancia, y por qué hay que normalizar', '<p>El DCG es ' + f(r'\sum_i g_i\,c_i') + ' con ganancias ' + f(r'g_i=2^{\mathrm{rel}_i}-1\ge0') + ' y descuentos ' + f(r'c_i=1/\log_2(i+1)') + ' estrictamente decrecientes. '
        'Si en un ranking hay ' + f(r'g_i<g_j') + ' con ' + f('i<j') + ', intercambiarlos cambia el DCG en ' + f(r'(g_j-g_i)(c_i-c_j) > 0') + ': mejora. Así, cualquier ranking que no esté ordenado por ganancia decreciente se puede mejorar, y el máximo es ordenar de mayor a menor (desigualdad de reordenamiento). Ese máximo es el IDCG, que se calcula con <b>todos</b> los juicios de la consulta, no solo con lo recuperado.</p>'
        + '<p>Por qué normalizar: el DCG crece con cuántos documentos relevantes tiene la consulta y con sus grados. Una consulta con 30 documentos muy relevantes tiene IDCG@10 grande; una con un solo documento relevante, chico. '
          'Promediar DCG mezclaría escalas distintas: un sistema podría ganar solo por hacerlo bien en las consultas "ricas". El cociente pone cada consulta en ' + f('[0,1]') + ' (1 = orden perfecto para esa consulta) y da a todas el mismo peso. Una consulta sin documentos relevantes tiene IDCG = 0 y se excluye.</p>')
    + '<h3>Juicios incompletos y significancia</h3><p>En TREC (Voorhees y Harman, 2005) se juzgan los primeros ' + f('k') + ' de cada sistema participante y el resto se da por no relevante. Un sistema nuevo que encuentra documentos que nadie juzgó sale castigado: '
      'conviene informar qué fracción de su top-' + f('k') + ' está juzgada, o usar medidas pensadas para juicios incompletos como bpref (Buckley y Voorhees, 2004).</p>'
    + receta('Prueba de permutación pareada (cambiando signos al azar)', ['Para cada consulta ' + f('j') + ', calcula la diferencia ' + f(r'\delta_j') + ' de la métrica entre los sistemas A y B.',
        'Si no hay diferencia real, el signo de cada ' + f(r'\delta_j') + ' es intercambiable. Repite muchas veces: cambia el signo de cada ' + f(r'\delta_j') + ' al azar y calcula el promedio.',
        'El valor p es la fracción de repeticiones con ' + f(r'|\bar\delta^{*}|\ge|\bar\delta|') + '. Smucker, Allan y Carterette (2007) encontraron que esta prueba y la t pareada concuerdan bien en recuperación de información.'])
    + '<p>En producción, además, se evalúa en línea: pruebas A/B con métricas de comportamiento o <b>intercalado</b> (interleaving), que mezcla los resultados de los dos sistemas en una sola lista y ve de cuál se hacen más clics. Necesita muchos menos usuarios que un A/B.</p>'
    + ojo('Con 50 consultas, una mejora de 0,01 en MAP rara vez es significativa, y si comparas 20 variantes alguna "gana" por azar (<a href="../estadistica/#multiples">pruebas múltiples</a>). Reporta el intervalo o el valor p, el número de consultas y no ajustes los parámetros con las mismas consultas con que reportas.'),
    demo("""from scipy import stats
rng = np.random.default_rng(0)
ap_a = rng.beta(2, 3, 25)
ap_b = np.clip(ap_a + rng.normal(0.03, 0.08, 25), 0, 1)
print('prueba t pareada:', stats.ttest_rel(ap_b, ap_a))
print('prueba t NO pareada (incorrecta aquí):', stats.ttest_ind(ap_b, ap_a))""",
         'Con los mismos datos del ejercicio de abajo: la prueba t pareada da un valor p parecido al de la permutación; la no pareada ignora que cada consulta tiene su dificultad y da un valor p mucho mayor.', pkgs='scipy'),
    Ej('<p>Implementa nDCG@k con ganancias ' + f(r'2^{\mathrm{rel}}-1') + '. El sistema devolvió documentos con relevancias ' + c('[3, 2, 3, 0, 1, 2]') + ' en ese orden, y la consulta tiene en total, entre todos sus juicios, las relevancias ' + c('[3, 3, 3, 2, 2, 2, 1, 0, 0]') + '. Guarda ' + c('[ndcg@3, ndcg@6]') + '.</p>',
       """devueltos = np.array([3, 2, 3, 0, 1, 2])
todos = np.array([3, 3, 3, 2, 2, 2, 1, 0, 0])
def dcg(rel, k):
    rel = np.asarray(rel, float)[:k]
    return ...
def ndcg(devueltos, todos, k):
    ideal = np.sort(todos)[::-1]
    return ...
resultado = [ndcg(devueltos, todos, 3), ndcg(devueltos, todos, 6)]""",
       """devueltos = np.array([3, 2, 3, 0, 1, 2])
todos = np.array([3, 3, 3, 2, 2, 2, 1, 0, 0])
def dcg(rel, k):
    rel = np.asarray(rel, float)[:k]
    return ((2 ** rel - 1) / np.log2(np.arange(2, len(rel) + 2))).sum()
def ndcg(devueltos, todos, k):
    ideal = np.sort(todos)[::-1]
    return dcg(devueltos, k) / dcg(ideal, k)
resultado = [ndcg(devueltos, todos, 3), ndcg(devueltos, todos, 6)]""",
       'dcg: ((2**rel − 1)/log2(posición + 1)).sum() con posiciones 1..k; ndcg divide por el dcg del ideal ordenado de mayor a menor.', orden=True),
    Ej('<p>Dos sistemas sobre 25 consultas (AP por consulta, simulados). Haz una prueba de permutación pareada con 10.000 cambios de signo al azar (' + c('rng = np.random.default_rng(1)') + ', ya en el código) y guarda ' + c('[diferencia_media, valor_p]') + '.</p>',
       """rng = np.random.default_rng(0)
ap_a = rng.beta(2, 3, 25)
ap_b = np.clip(ap_a + rng.normal(0.03, 0.08, 25), 0, 1)        # B es algo mejor, con ruido por consulta
delta = ap_b - ap_a
obs = delta.mean()
rng = np.random.default_rng(1)
signos = rng.choice([-1, 1], size=(10_000, 25))
promedios = ...
valor_p = ...
resultado = [obs, valor_p]""",
       """rng = np.random.default_rng(0)
ap_a = rng.beta(2, 3, 25)
ap_b = np.clip(ap_a + rng.normal(0.03, 0.08, 25), 0, 1)        # B es algo mejor, con ruido por consulta
delta = ap_b - ap_a
obs = delta.mean()
rng = np.random.default_rng(1)
signos = rng.choice([-1, 1], size=(10_000, 25))
promedios = (signos * delta).mean(axis=1)
valor_p = np.mean(np.abs(promedios) >= abs(obs))
resultado = [obs, valor_p]""",
       'promedios = (signos * delta).mean(axis=1); valor_p = np.mean(np.abs(promedios) >= abs(obs)).', orden=True),
    '<p>B gana por 0,024 en promedio, pero el valor p es cerca de 0,13: con 25 consultas y este ruido no se puede descartar que sea azar, aunque los datos se simularon con B de verdad mejor. Hacen falta más consultas (o menos ruido) para detectarlo.</p>',
    Ej('<p>Calcula la precisión interpolada en los 11 niveles de recall estándar para un ranking con relevancia binaria ' + c('[1, 0, 1, 1, 0, 0, 1, 0, 0, 1]') + ', sabiendo que la consulta tiene 6 documentos relevantes en total (uno nunca se recuperó, así que el recall máximo es 5/6).</p>',
       """rel = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1])
R = 6
k = np.arange(1, len(rel) + 1)
prec = np.cumsum(rel) / k
rec = np.cumsum(rel) / R
niveles = np.linspace(0, 1, 11)
interp = [... for nivel in niveles]       # máximo de prec donde rec >= nivel (0 si no hay)
resultado = interp""",
       """rel = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1])
R = 6
k = np.arange(1, len(rel) + 1)
prec = np.cumsum(rel) / k
rec = np.cumsum(rel) / R
niveles = np.linspace(0, 1, 11)
interp = [prec[rec >= nivel - 1e-12].max() if (rec >= nivel - 1e-12).any() else 0.0 for nivel in niveles]
resultado = interp""",
       'Para cada nivel: prec[rec >= nivel].max(), o 0 si ningún punto alcanza ese recall (resta un 1e−12 para no perder empates por redondeo).', orden=True),
    propuestos([
        ('Un ranking binario es R, N, R, N, N, R (R = relevante) y la consulta tiene 4 relevantes. Calcula P@3, R@6, AP y el nDCG@6 binario (ganancia 1).',
         'P@3 = 2/3; R@6 = 3/4. AP ' + f(r'=\frac14(1+\frac23+\frac36) = 0{,}542') + ' (el cuarto relevante aporta 0). DCG ' + f(r'=1+\frac1{\log_24}+\frac1{\log_27} = 1+0{,}5+0{,}356=1{,}856') + '; IDCG@6 con 4 relevantes ' + f(r'=1+0{,}631+0{,}5+0{,}431=2{,}562') + '; nDCG ' + f(r'\approx0{,}724') + '.'),
        ('Demuestra que AP = 1 si y solo si todos los relevantes aparecen en las primeras ' + f('|R|') + ' posiciones.',
         'Cada término ' + f(r'P@k\cdot\mathrm{rel}_k\le1') + ' y hay a lo más ' + f('|R|') + ' términos no nulos, así que AP = 1 exige que los ' + f('|R|') + ' relevantes estén recuperados y que todos tengan ' + f(r'P@k=1') + ': el relevante número ' + f('m') + ' está en la posición ' + f('m') + '. Eso es estar en las primeras ' + f('|R|') + ' posiciones. La recíproca es directa.'),
        ('Un sistema nuevo encuentra documentos que no estaban en el pozo de TREC. ¿Cómo afecta eso a su MAP y qué harías?',
         'Esos documentos cuentan como no relevantes, así que su MAP baja aunque sean buenos (sesgo a favor de los sistemas que formaron el pozo). Revisaría qué fracción de su top-k está juzgada, juzgaría una muestra de los no juzgados, o usaría bpref o métricas que solo miran documentos juzgados.'),
    ]),
    check([
        ('¿Por qué IDCG se calcula con todos los juicios y no solo con lo recuperado?', 'Porque el ideal es lo mejor posible con toda la colección; si no, un sistema que recupera pocos relevantes saldría perfecto.'),
        ('¿Qué es una prueba pareada en este contexto?', 'Comparar los sistemas consulta por consulta, usando las diferencias, porque las consultas varían mucho en dificultad.'),
        ('¿Qué problema tienen los juicios por pozo?', 'Los documentos no juzgados se dan por no relevantes, lo que castiga a sistemas que no participaron.'),
    ]),
])

# ============================================================ compresión
LISTA = """rng = np.random.default_rng(0)
N, df = 1_000_000, 10_000
lista = np.sort(rng.choice(N, df, replace=False)) + 1          # ids de documentos (desde 1) donde aparece un término
gaps = np.diff(np.r_[0, lista])                                 # se guardan las diferencias, no los ids
"""
l_comp = Lec('bq-compresion', 'Compresión de índices: Zipf, Heaps, gaps y códigos de largo variable', 'Cuánto crece el vocabulario, por qué guardar diferencias, byte variable, Elias gamma y Golomb', 'Intermedio', [
    ideas('La <b>ley de Zipf</b> dice que la frecuencia del término de rango ' + f('r') + ' es aproximadamente proporcional a ' + f('1/r') + '; la <b>ley de Heaps</b>, que el vocabulario crece como ' + f(r'Kn^\beta') + ' con ' + f(r'\beta\approx0{,}4\text{–}0{,}6') + '. Pocas palabras se repiten muchísimo y siempre aparecen palabras nuevas.',
          'Una lista ordenada de documentos se guarda como <b>diferencias</b> (gaps) entre ids consecutivos: para términos frecuentes son números chicos, que se codifican en pocos bits.',
          'Los códigos de <b>largo variable</b> (byte variable, Elias gamma, Golomb) usan menos bits para números chicos. Un índice comprimido cabe en memoria y se lee más rápido del disco.'),
    formula('Leyes empíricas del texto', r'\mathrm{cf}_r \approx \frac{C}{r^{s}}\ (s\approx1),\qquad V(n)\approx K\,n^{\beta}',
            f(r'\mathrm{cf}_r') + ': frecuencia del término de rango ' + f('r') + '; ' + f('V(n)') + ': tamaño del vocabulario tras leer ' + f('n') + ' palabras. En inglés, valores típicos ' + f(r'K\in[10,100]') + ', ' + f(r'\beta\approx0{,}5') + '.')
    + '<p>Las reseñas del sitio tienen solo 98 palabras distintas en 15.000 (son de plantilla), así que no siguen Heaps. En un texto real, la ley de Heaps sale de Zipf: si cada palabra se sortea de una distribución con cola pesada, siempre queda masa en palabras que todavía no aparecen.</p>'
    + '<h3>Gaps</h3><p>Si un término aparece en ' + f(r'\mathrm{df}') + ' de ' + f('N') + ' documentos repartidos al azar, el gap promedio es ' + f(r'N/\mathrm{df}') + '. Un término en un 1 % de los documentos tiene gaps de alrededor de 100: caben en 7 bits, contra los 20 que necesita un id de un millón.</p>'
    + tabla(['código', 'cómo codifica x ≥ 1', 'largo', 'ejemplo: 13'], [
        ['byte variable (VB)', '7 bits de dato por byte; el bit alto marca el último byte', f(r'8\lceil\log_{128}(x+1)\rceil') + ' bits', '10001101'],
        ['Elias gamma', 'unario del largo del desplazamiento, un 0, y el desplazamiento (binario de x sin su 1 inicial)', f(r'2\lfloor\log_2x\rfloor+1') + ' bits', '1110101'],
        ['Golomb–Rice', 'cociente ' + f(r'\lfloor(x-1)/M\rfloor') + ' en unario y resto en binario', 'casi óptimo si los gaps son geométricos', 'depende de M']])
    + deriv('Por qué Golomb conviene con gaps al azar', '<p>Si cada documento contiene el término con probabilidad ' + f(r'p=\mathrm{df}/N') + ' independiente, el gap es geométrico: ' + f(r'P(x)=(1-p)^{x-1}p') + '. Para una geométrica, el código óptimo entre los prefijos es un Golomb con '
        + f(r'M\approx\lceil\ln2/p\rceil\approx0{,}69\,N/\mathrm{df}') + ' (Gallager y van Voorhis, 1975). La idea: cada ' + f('M') + ' posiciones la probabilidad de seguir sin calzar se reduce a la mitad, así que cada bit unario del cociente "vale" un bit de información.</p>'
        + '<p>Elias gamma, en cambio, no necesita conocer ' + f('p') + ': es universal, pero gasta casi el doble de bits que lo mínimo para números grandes. En la práctica se usan esquemas por bloques (como PForDelta) que decodifican muchos gaps a la vez con instrucciones vectoriales.</p>')
    + ojo('Comprimir solo sirve si descomprimir es rápido: un índice se lee muchísimo más de lo que se escribe. Por eso se prefieren códigos alineados a bytes o a bloques sobre códigos de bits sueltos, aunque compriman un poco menos.'),
    Ej('<p>Implementa el código de byte variable (cada byte lleva 7 bits del número, de los más significativos a los menos, y el último byte tiene el bit alto encendido) y codifica los gaps de un término que aparece en 10.000 de un millón de documentos. '
       'Guarda los bytes de ' + c('vb(1000)') + ' seguidos de ' + c('[bytes_totales_vb, bytes_con_4_por_id]') + '.</p>',
       LISTA + """def vb(x):
    b = []
    for _ in range(10):                 # basta para números de hasta 70 bits
        b.insert(0, ...)                # los 7 bits menos significativos van adelante de los ya puestos
        x = ...
        if x == 0:
            break
    b[-1] += 128                        # marca el último byte
    return b
total = sum(len(vb(int(g))) for g in gaps)
resultado = vb(1000) + [total, 4 * len(lista)]""",
       LISTA + """def vb(x):
    b = []
    for _ in range(10):                 # basta para números de hasta 70 bits
        b.insert(0, x % 128)            # los 7 bits menos significativos van adelante de los ya puestos
        x = x // 128
        if x == 0:
            break
    b[-1] += 128                        # marca el último byte
    return b
total = sum(len(vb(int(g))) for g in gaps)
resultado = vb(1000) + [total, 4 * len(lista)]""",
       'b.insert(0, x % 128) y x = x // 128.', orden=True),
    Ej('<p>Implementa Elias gamma como texto de ceros y unos y codifica ' + c('[1, 2, 5, 13]') + '. (El 1 tiene desplazamiento vacío y se codifica como "0".) Guarda la lista de códigos.</p>',
       """def gamma(x):
    binario = bin(x)[2:]          # 13 -> '1101'
    desplazamiento = ...          # sin el 1 inicial
    return ...                    # unario del largo, un 0, y el desplazamiento
resultado = [gamma(x) for x in [1, 2, 5, 13]]""",
       """def gamma(x):
    binario = bin(x)[2:]          # 13 -> '1101'
    desplazamiento = binario[1:]  # sin el 1 inicial
    return '1' * len(desplazamiento) + '0' + desplazamiento
resultado = [gamma(x) for x in [1, 2, 5, 13]]""",
       "desplazamiento = binario[1:]; código = '1' * len(desplazamiento) + '0' + desplazamiento.", orden=True),
    demo(LISTA + """def gamma_bits(x):
    return 2 * int(np.floor(np.log2(x))) + 1
p = df / N
M = int(np.ceil(np.log(2) / p))
def golomb_bits(x):
    q, r = (x - 1) // M, (x - 1) % M
    b = int(np.ceil(np.log2(M)))
    corte = 2 ** b - M                     # Golomb truncado: los restos chicos usan un bit menos
    return q + 1 + (b - 1 if r < corte else b)
print('bits por gap: id fijo 20, byte variable', round(8 * np.mean([1 if g < 128 else 2 if g < 16384 else 3 for g in gaps]), 2),
      ' gamma', round(np.mean([gamma_bits(int(g)) for g in gaps]), 2), ' Golomb (M = %d)' % M, round(np.mean([golomb_bits(int(g)) for g in gaps]), 2))
print('entropía de la geométrica (mínimo posible):', round((-(1 - p) * np.log2(1 - p) - p * np.log2(p)) / p, 2))""",
         'Bits promedio por gap con cada código, contra el mínimo teórico para gaps geométricos.'),
    Ej('<p>De Zipf a Heaps: sortea 200.000 palabras de un vocabulario de 50.000 con probabilidad proporcional a ' + f('1/r') + ' (' + c('rng = np.random.default_rng(0)') + '), calcula el tamaño del vocabulario visto tras ' + f(r'n=1.000,\ 2.000,\dots,200.000') + ' palabras y ajusta ' + f(r'\log V = \log K+\beta\log n') + ' con ' + c('np.polyfit') + '. Guarda ' + c('[beta, vocabulario_final]') + '.</p>',
       """rng = np.random.default_rng(0)
r = np.arange(1, 50_001)
p = (1 / r) / (1 / r).sum()
texto = rng.choice(50_000, size=200_000, p=p)
primera = np.sort(np.unique(texto, return_index=True)[1])     # posición de la primera aparición de cada palabra
ns = np.arange(1_000, 200_001, 1_000)
V = ...                                                       # cuántas primeras apariciones hay antes de cada n
beta = ...
resultado = [beta, V[-1]]""",
       """rng = np.random.default_rng(0)
r = np.arange(1, 50_001)
p = (1 / r) / (1 / r).sum()
texto = rng.choice(50_000, size=200_000, p=p)
primera = np.sort(np.unique(texto, return_index=True)[1])     # posición de la primera aparición de cada palabra
ns = np.arange(1_000, 200_001, 1_000)
V = np.searchsorted(primera, ns)                              # cuántas primeras apariciones hay antes de cada n
beta = np.polyfit(np.log(ns), np.log(V), 1)[0]
resultado = [beta, V[-1]]""",
       'V = np.searchsorted(primera, ns); beta = np.polyfit(np.log(ns), np.log(V), 1)[0].', orden=True, rt=0.001),
    '<p>Sale ' + f(r'\beta\approx0{,}68') + ' y unas 28.500 palabras distintas de 50.000 posibles: el vocabulario sigue creciendo aunque se hayan leído 200.000 palabras. Con textos reales el exponente suele ser algo menor.</p>',
    propuestos([
        ('Codifica 1000 en byte variable y en Elias gamma. ¿Cuántos bits usa cada uno?',
         f(r'1000 = 7\cdot128+104') + ': VB ' + c('00000111 11101000') + ' (16 bits). Binario de 1000 = 1111101000 (10 bits), desplazamiento de 9 bits: gamma = ' + c('111111111 0 111101000') + ', 19 bits.'),
        ('Un término aparece en 1 de cada 2 documentos y otro en 1 de cada 10.000. ¿Qué código conviene para cada uno: VB o gamma?',
         'Con gaps de 1 o 2, gamma usa 1 o 3 bits y VB siempre 8: gamma gana por mucho. Con gaps de ~10.000, gamma usa ' + f(r'2\cdot13+1=27') + ' bits y VB 16: gana VB. Golomb con ' + f('M') + ' adecuado sería casi óptimo en ambos casos.'),
        ('Con la ley de Zipf (' + f(r'\mathrm{cf}_r=C/r') + '), si la palabra más frecuente aparece 1.000.000 de veces, ¿cuántas veces aparece la de rango 1.000? ¿Qué implica para las listas de los términos más comunes?',
         f('1.000.000/1.000 = 1.000') + ' veces. Las primeras decenas de términos concentran una gran fracción de todas las apariciones: sus listas son enormes (de ahí comprimirlas con gaps chicos, o tratarlas como palabras vacías) y la mayoría de los términos tiene listas muy cortas.'),
    ]),
    check([
        ('¿Por qué se guardan gaps en vez de ids?', 'Porque son números más chicos (en promedio N/df) y se codifican en menos bits.'),
        ('¿Qué marca el bit alto en byte variable?', 'Que es el último byte del número.'),
        ('¿Qué predice la ley de Heaps?', 'Que el vocabulario sigue creciendo sin tope, como una potencia del número de palabras leídas.'),
    ]),
])

# ============================================================ vecinos aproximados
DIGN = """d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float)
X = X - X.mean(axis=0)
X = X / np.linalg.norm(X, axis=1, keepdims=True)               # normalizados: coseno = producto punto
consultas, base = X[:100], X[100:]
verdad = np.argsort(-(consultas @ base.T), axis=1)[:, :10]      # 10 vecinos exactos de cada consulta
"""
l_ann = Lec('bq-ann', 'Vecinos aproximados: árboles k-d, maldición de la dimensión y LSH', 'Cuándo sirve un árbol, por qué las distancias se parecen en muchas dimensiones, hiperplanos al azar con su probabilidad y amplificación', 'Avanzado', [
    ideas('Un <b>árbol k-d</b> parte el espacio por la mediana de una coordenada a la vez y descarta ramas lejanas. Funciona muy bien en pocas dimensiones, pero en muchas casi no puede descartar nada.',
          'En alta dimensión las distancias se <b>concentran</b>: el vecino más cercano y el más lejano están casi a la misma distancia, y los métodos exactos pierden su ventaja.',
          '<b>LSH</b> usa funciones hash que hacen chocar a los vectores parecidos con más probabilidad. Con hiperplanos al azar, la probabilidad de choque es ' + f(r'1-\theta/\pi') + ', y combinando hashes se afina el umbral.'),
    '<h3>Árboles k-d (Bentley, 1975)</h3><p>Cada nodo divide los puntos por la mediana de una coordenada (rotando entre coordenadas). Para buscar el vecino más cercano se baja hasta la hoja de la consulta y luego se vuelve atrás, '
      'visitando la otra rama de un nodo solo si la distancia de la consulta al hiperplano de corte es menor que la del mejor vecino encontrado. En 2 o 3 dimensiones visita unos ' + f(r'O(\log n)') + ' nodos; con más de unas 20, casi todos.</p>'
    + formula('Concentración de distancias', r'\lim_{d\to\infty}\ \frac{\max_i\lVert x_i-q\rVert-\min_i\lVert x_i-q\rVert}{\min_i\lVert x_i-q\rVert} = 0',
              'El límite es en probabilidad, bajo condiciones generales (por ejemplo, coordenadas independientes; Beyer y coautores, 1999). La pregunta "¿quién es el más cercano?" pierde sentido si todos están casi igual de cerca; por suerte los datos reales viven cerca de estructuras de baja dimensión.')
    + '<h3>LSH (Indyk y Motwani, 1998)</h3><p>Una familia de funciones hash es <b>sensible a la localidad</b> si objetos cercanos chocan con probabilidad alta ' + f('p_1') + ' y objetos lejanos con probabilidad baja ' + f('p_2') + '. Para el coseno, Charikar (2002) propuso el signo de una proyección al azar: '
      + f(r'h_r(x)=\mathrm{signo}(r^\top x)') + ', con ' + f('r') + ' gaussiano.</p>'
    + formula('Probabilidad de choque de un hiperplano al azar', r'P\big[h_r(x)=h_r(y)\big] = 1-\frac{\theta(x,y)}{\pi}')
    + deriv('Derivación', '<p>Solo importa la proyección de ' + f('r') + ' sobre el plano que generan ' + f('x') + ' e ' + f('y') + ' (la componente perpendicular no cambia ' + f(r'r^\top x') + ' ni ' + f(r'r^\top y') + '). Por la simetría de la gaussiana, la dirección de esa proyección es uniforme en el círculo. '
        'Los signos difieren exactamente cuando la recta perpendicular a esa dirección pasa entre ' + f('x') + ' e ' + f('y') + ', lo que ocurre para las direcciones en dos arcos opuestos de ángulo ' + f(r'\theta') + ' cada uno. La probabilidad es ' + f(r'2\theta/2\pi=\theta/\pi') + ', y la de chocar es ' + f(r'1-\theta/\pi') + '.</p>')
    + formula('Amplificación: b tablas de r bits', r'P[\text{candidato}] = 1-\big(1-p^{\,r}\big)^{b},\qquad \text{umbral}\approx(1/b)^{1/r}',
              'Una tabla usa ' + f('r') + ' hashes juntos (Y: deben coincidir todos, ' + f('p^r') + ') y se consultan ' + f('b') + ' tablas (O). La curva en S pasa de casi 0 a casi 1 cerca del umbral. Más ' + f('r') + ' = menos candidatos falsos; más ' + f('b') + ' = menos vecinos perdidos.')
    + deriv('MinHash: la misma idea para conjuntos', '<p>Para la similitud de Jaccard ' + f(r'J(A,B)=|A\cap B|/|A\cup B|') + ' (Broder, 1997): ordena el universo con una permutación al azar ' + f(r'\pi') + ' y define ' + f(r'h(A)=\min_{a\in A}\pi(a)') + '. El primer elemento de ' + f(r'A\cup B') + ' según ' + f(r'\pi') + ' es cualquiera de ellos con igual probabilidad, y ' + f('h(A)=h(B)') + ' exactamente cuando ese elemento está en ' + f(r'A\cap B') + '. Así ' + f(r'P[h(A)=h(B)]=J(A,B)') + '. Se usa para detectar páginas casi duplicadas.</p>')
    + '<p>Hoy, en bases vectoriales, dominan los grafos de vecinos navegables (HNSW, Malkov y Yashunin, 2018) y la cuantización de productos (Jégou, Douze y Schmid, 2011), que comprime cada vector en unos pocos bytes. LSH sigue siendo la referencia teórica: tiene garantías demostrables.</p>'
    + ojo('Un índice aproximado se evalúa con <b>recall@k</b> contra los vecinos exactos y con la fracción de la colección que revisa (o el tiempo por consulta). Un recall alto que revisa la mitad de los datos no ahorra nada.'),
    demo("""from sklearn.neighbors import KDTree
import time
rng = np.random.default_rng(0)
for d in [3, 30]:
    B, Q = rng.random((10_000, d)), rng.random((200, d))
    arbol = KDTree(B, leaf_size=40)
    t = time.time(); arbol.query(Q, k=1); t_arbol = time.time() - t
    t = time.time(); (-2 * Q @ B.T + (B ** 2).sum(axis=1)).argmin(axis=1); t_fuerza = time.time() - t   # ‖q−x‖² sin el término de q
    print(f'd = {d:2d}: árbol {t_arbol * 1000:6.1f} ms, fuerza bruta {t_fuerza * 1000:6.1f} ms')""",
         'En 3 dimensiones el árbol responde mucho más rápido que comparar con todos; en 30 dimensiones pierde la ventaja y la fuerza bruta (una multiplicación de matrices) le gana. Los tiempos exactos dependen del computador.', pkgs='scikit-learn'),
    Ej('<p>Mide la concentración: para ' + f(r'd\in\{2,10,100,1000\}') + ', sortea 500 puntos uniformes en ' + f(r'[0,1]^d') + ' y una consulta, y calcula ' + f(r'(\max-\min)/\min') + ' de las distancias. Sigue el orden de sorteo del código. Guarda la lista.</p>',
       """rng = np.random.default_rng(0)
contraste = []
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d))
    q = rng.random(d)
    dist = ...
    contraste.append(...)
resultado = contraste""",
       """rng = np.random.default_rng(0)
contraste = []
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d))
    q = rng.random(d)
    dist = np.linalg.norm(P - q, axis=1)
    contraste.append((dist.max() - dist.min()) / dist.min())
resultado = contraste""",
       'dist = np.linalg.norm(P − q, axis=1); contraste = (max − min)/min.', orden=True),
    '<p>En 2 dimensiones el más lejano está unas 40 veces más lejos que el más cercano; en 1.000, solo un 10 % más lejos.</p>',
    Ej('<p>Comprueba la fórmula de choque: construye dos vectores unitarios en ' + f(r'\mathbb R^{50}') + ' con ángulo de 60° y estima con 20.000 hiperplanos al azar la probabilidad de que caigan del mismo lado. Guarda ' + c('[empirica, teorica]') + '.</p>',
       """rng = np.random.default_rng(1)
x = rng.normal(size=50); x /= np.linalg.norm(x)
z = rng.normal(size=50); z -= (z @ x) * x; z /= np.linalg.norm(z)    # z perpendicular a x
y = np.cos(np.pi / 3) * x + np.sin(np.pi / 3) * z                 # 60° de x
H = rng.normal(size=(20_000, 50))
empirica = ...
teorica = ...
resultado = [empirica, teorica]""",
       """rng = np.random.default_rng(1)
x = rng.normal(size=50); x /= np.linalg.norm(x)
z = rng.normal(size=50); z -= (z @ x) * x; z /= np.linalg.norm(z)    # z perpendicular a x
y = np.cos(np.pi / 3) * x + np.sin(np.pi / 3) * z                 # 60° de x
H = rng.normal(size=(20_000, 50))
empirica = np.mean(np.sign(H @ x) == np.sign(H @ y))
teorica = 1 - (np.pi / 3) / np.pi
resultado = [empirica, teorica]""",
       'empirica = np.mean(np.sign(H @ x) == np.sign(H @ y)); teorica = 1 − θ/π con θ = π/3.', orden=True),
    Ej('<p>LSH sobre los dígitos (normalizados, coseno): ' + f('b=10') + ' tablas de ' + f('r=8') + ' bits. Para cada consulta, los candidatos son los documentos que coinciden en la firma de alguna tabla; entre ellos se eligen los 10 más similares. Guarda ' + c('[recall@10, fraccion_revisada]') + ' promediados sobre las 100 consultas.</p>',
       DIGN + """r, b = 8, 10
H = np.random.default_rng(0).normal(size=(b, r, 64))
pot = 2 ** np.arange(r)
firmas_base = (np.einsum('trd,nd->tnr', H, base) > 0) @ pot          # b × n: un entero de r bits por tabla
firmas_cons = (np.einsum('trd,nd->tnr', H, consultas) > 0) @ pot
recalls, fracciones = [], []
for i in range(len(consultas)):
    cand = ...                       # índices de base que coinciden con la consulta i en alguna tabla
    fracciones.append(len(cand) / len(base))
    top = cand[np.argsort(-(base[cand] @ consultas[i]))[:10]]
    recalls.append(len(set(top) & set(verdad[i])) / 10)
resultado = [np.mean(recalls), np.mean(fracciones)]""",
       DIGN + """r, b = 8, 10
H = np.random.default_rng(0).normal(size=(b, r, 64))
pot = 2 ** np.arange(r)
firmas_base = (np.einsum('trd,nd->tnr', H, base) > 0) @ pot          # b × n: un entero de r bits por tabla
firmas_cons = (np.einsum('trd,nd->tnr', H, consultas) > 0) @ pot
recalls, fracciones = [], []
for i in range(len(consultas)):
    cand = np.nonzero((firmas_base == firmas_cons[:, i:i + 1]).any(axis=0))[0]
    fracciones.append(len(cand) / len(base))
    top = cand[np.argsort(-(base[cand] @ consultas[i]))[:10]]
    recalls.append(len(set(top) & set(verdad[i])) / 10)
resultado = [np.mean(recalls), np.mean(fracciones)]""",
       'cand = np.nonzero((firmas_base == firmas_cons[:, i:i + 1]).any(axis=0))[0]: coincide en alguna de las b tablas.', orden=True),
    '<p>Revisando cerca del 8 % de la colección se recupera alrededor del 76 % de los 10 vecinos exactos. Sube ' + f('b') + ' para ganar recall a costa de revisar más; sube ' + f('r') + ' para revisar menos a costa de recall.</p>',
    propuestos([
        ('Quieres que dos vectores con probabilidad de choque por bit ' + f('p=0{,}9') + ' sean candidatos con probabilidad al menos 0,95, y que uno con ' + f('p=0{,}6') + ' lo sea con a lo más 0,05. ¿Sirve ' + f('r=10, b=10') + '?',
         f(r'0{,}9^{10}=0{,}349') + ': ' + f(r'1-(1-0{,}349)^{10}=1-0{,}651^{10}\approx0{,}986') + ' ✓. ' + f(r'0{,}6^{10}=0{,}00605') + ': ' + f(r'1-(0{,}99395)^{10}\approx0{,}059') + ', apenas sobre 0,05. Subir ' + f('r') + ' a 11 lo arregla (0,036) con un leve costo en el primero (cerca de 0,98).'),
        ('Demuestra que ' + f(r'P[h(A)=h(B)]=J(A,B)') + ' para MinHash y calcula ' + f('J') + ' para ' + f(r'A=\{1,2,3,4\}') + ', ' + f(r'B=\{3,4,5\}') + '.',
         'Ver la derivación: el mínimo de ' + f(r'A\cup B') + ' es uniforme entre sus elementos y coincide en ambos si y solo si está en la intersección. ' + f(r'J=|\{3,4\}|/|\{1,2,3,4,5\}| = 2/5') + '.'),
        ('En un árbol k-d en 2D, el mejor vecino actual está a distancia 0,3 de la consulta y la consulta está a 0,5 del hiperplano de corte de la rama no visitada. ¿Hay que visitarla? ¿Y si estuviera a 0,2?',
         'A 0,5: no, todo punto del otro lado está a más de 0,5 > 0,3. A 0,2: sí, podría haber un punto a menos de 0,3 al otro lado. En alta dimensión casi siempre ocurre lo segundo.'),
    ]),
    check([
        ('¿Por qué los árboles k-d fallan en alta dimensión?', 'Porque la bola del mejor vecino casi siempre cruza los hiperplanos de corte, y hay que visitar casi todas las ramas.'),
        ('¿Qué controla r en LSH y qué controla b?', 'r hace más estricta cada tabla (menos falsos candidatos); b da más oportunidades de encontrar a los verdaderos (más recall).'),
        ('¿Cómo se evalúa un índice aproximado?', 'Con recall@k contra los vecinos exactos y con el costo: fracción revisada o tiempo por consulta.'),
    ]),
])

# ============================================================ búsqueda semántica
l_sem = Lec('bq-semantica', 'Búsqueda semántica con embeddings: LSI, recuperación densa e híbrida', 'El problema del vocabulario, LSI con SVD, codificadores dobles entrenados con InfoNCE y fusión de rankings', 'Avanzado', [
    ideas('La búsqueda por palabras falla cuando la consulta y el documento dicen lo mismo con palabras distintas ("palta" y "aguacate"): es el <b>problema del vocabulario</b>.',
          '<b>LSI</b> proyecta documentos y consultas a un espacio de pocos "conceptos" con la SVD de la matriz documento-término; términos que aparecen en contextos parecidos quedan cerca aunque nunca coincidan.',
          'La <b>recuperación densa</b> usa redes que convierten consulta y documento en vectores, entrenadas para que los pares correctos tengan producto punto alto (pérdida InfoNCE). En la práctica se combina con BM25: búsqueda <b>híbrida</b>.'),
    '<p>En los experimentos de Furnas y coautores (1987), dos personas elegían espontáneamente la misma palabra para nombrar una misma cosa menos de una vez de cada cinco. Ninguna variante de TF-IDF o BM25 encuentra un documento que no comparte palabras con la consulta. '
    'Las ideas de embeddings vienen de <a href="../llm/#embeddings">embeddings de palabras</a>; cómo se usa la búsqueda dentro de un asistente está en <a href="../llm/#rag">RAG</a>.</p>'
    + formula('Indexación semántica latente (Deerwester y coautores, 1990)', r'M \approx U_k\Sigma_kV_k^\top,\qquad \text{documento } i\mapsto (U_k\Sigma_k)_{i\cdot},\qquad \text{consulta } q\mapsto q^\top V_k',
              f('M') + ': documentos × términos (TF-IDF). Es la mejor aproximación de rango ' + f('k') + ' (Eckart–Young, ver <a href="../nosupervisado/#pca-derivado">PCA derivado</a>). La consulta se "pliega" al mismo espacio con ' + f('V_k') + ' y se compara por coseno.')
    + '<p>¿Por qué funciona? Si "palta" y "aguacate" aparecen con las mismas palabras compartidas (fruta, mercado, kilo), sus columnas en ' + f('M') + ' son parecidas y la SVD las combina en una misma dimensión. LSI no sabe nada de sinónimos: los deduce de las coocurrencias.</p>'
    + '<h3>Codificadores dobles y la pérdida InfoNCE</h3><p>Un <b>codificador doble</b> (bi-encoder) calcula ' + f(r'u=E_q(\text{consulta})') + ' y ' + f(r'v=E_d(\text{documento})') + ' por separado; los documentos se codifican una vez y se buscan con vecinos aproximados. '
      'Un <b>codificador cruzado</b> lee consulta y documento juntos y es más preciso, pero hay que correrlo por cada par: se usa para reordenar los primeros 100 resultados.</p>'
    + formula('InfoNCE con negativos del lote (como en DPR, Karpukhin y coautores, 2020)', r'\mathcal L = -\frac1B\sum_{i=1}^{B}\log\frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{B}\exp(s_{ij}/\tau)},\qquad s_{ij}=u_i^\top v_j',
              'En un lote de ' + f('B') + ' pares (consulta, documento correcto), los documentos de las otras consultas sirven de negativos gratis. ' + f(r'\tau') + ': temperatura.')
    + deriv('Gradiente de InfoNCE', '<p>Con ' + f(r'P_{ij}=\mathrm{softmax}_j(s_{ij}/\tau)') + ', la pérdida de la fila ' + f('i') + ' es la entropía cruzada de una clasificación con ' + f('B') + ' clases donde la correcta es la ' + f('i') + '. Como en la regresión logística multinomial:</p>'
        + F(r'\frac{\partial\mathcal L}{\partial s_{ij}} = \frac{1}{B\tau}\big(P_{ij}-\mathbb 1[i=j]\big).')
        + '<p>El gradiente sube ' + f(r's_{ii}') + ' (acerca la consulta a su documento) y baja cada ' + f(r's_{ij}') + ' en proporción a ' + f(r'P_{ij}') + ': los negativos que el modelo confunde más reciben el mayor empujón. Por eso ayudan los <b>negativos difíciles</b> (documentos que BM25 pone arriba pero no son relevantes). Una ' + f(r'\tau') + ' chica concentra ese empujón en los negativos más parecidos.</p>')
    + formula('Fusión por rango recíproco (Cormack, Clarke y Büttcher, 2009)', r'\mathrm{RRF}(d) = \sum_{s\in\text{sistemas}}\frac{1}{k+\mathrm{rango}_s(d)},\qquad k=60',
              'Solo usa posiciones, no puntajes: no hay que calibrar BM25 contra cosenos. Un documento que ningún sistema devolvió no suma.')
    + ojo('Un modelo de embeddings general no conoce tu dominio (siglas, nombres de productos, chilenismos) y puede perder lo que BM25 encuentra por coincidencia exacta, como un número de modelo. Evalúa siempre con <b>tus</b> consultas y juicios, compara contra BM25 y prueba la versión híbrida antes de decidir.'),
    demo(SINON + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
vec = TfidfVectorizer()
M = vec.fit_transform(docs)
svd = TruncatedSVD(6, random_state=0).fit(M)
pal = vec.get_feature_names_out()
for k, comp in enumerate(svd.components_):
    print(k, list(pal[np.argsort(-np.abs(comp))[:8]]))""",
         'Las palabras con más peso en cada dimensión de LSI: cada una junta las palabras de un tema, de ambas variantes (por ejemplo, "choclo" y "maíz", o "polera" y "cazadora").', pkgs='scikit-learn'),
    Ej('<p>En el corpus de sinónimos de la lección del modelo vectorial, compara el MAP de TF-IDF con el de LSI de 6 dimensiones (' + c('TruncatedSVD(6, random_state=0)') + ' sobre la matriz TF-IDF; normaliza documentos y consulta antes del coseno). Guarda ' + c('[map_tfidf, map_lsi]') + '.</p>',
       SINON + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
vec = TfidfVectorizer()
M = vec.fit_transform(docs)
svd = TruncatedSVD(6, random_state=0).fit(M)
D = svd.transform(M)
D = D / np.linalg.norm(D, axis=1, keepdims=True)
r_tfidf, r_lsi = [], []
for t, q in consultas:
    qv = vec.transform([q])
    r_tfidf.append(ap((M @ qv.T).toarray().ravel(), t))
    qd = ...                       # la consulta en el espacio de LSI, normalizada
    r_lsi.append(ap(D @ qd, t))
resultado = [np.mean(r_tfidf), np.mean(r_lsi)]""",
       SINON + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
vec = TfidfVectorizer()
M = vec.fit_transform(docs)
svd = TruncatedSVD(6, random_state=0).fit(M)
D = svd.transform(M)
D = D / np.linalg.norm(D, axis=1, keepdims=True)
r_tfidf, r_lsi = [], []
for t, q in consultas:
    qv = vec.transform([q])
    r_tfidf.append(ap((M @ qv.T).toarray().ravel(), t))
    qd = svd.transform(qv).ravel()
    qd = qd / np.linalg.norm(qd)   # la consulta en el espacio de LSI, normalizada
    r_lsi.append(ap(D @ qd, t))
resultado = [np.mean(r_tfidf), np.mean(r_lsi)]""",
       'qd = svd.transform(qv).ravel() y divide por su norma.', orden=True, pkgs='scikit-learn'),
    '<p>LSI también llega a MAP 1 sin mirar ningún resultado: las 6 dimensiones capturan los 6 temas y cada consulta cae en el suyo. En un corpus real ninguna técnica es perfecta, y LSI puede mezclar temas que comparten vocabulario; los modelos densos actuales aprenden estas relaciones de millones de pares de ejemplo.</p>',
    Ej('<p>Fusiona por rango recíproco (' + f('k=60') + ') un ranking léxico y uno denso y guarda los 5 primeros documentos fusionados. Si hay empate de puntaje, ordena por nombre.</p>',
       """lexico = ['d3', 'd1', 'd7', 'd2', 'd9']
denso = ['d1', 'd4', 'd3', 'd8', 'd2']
puntaje = {}
for ranking in [lexico, denso]:
    for pos, doc in enumerate(ranking, start=1):
        puntaje[doc] = ...
resultado = sorted(puntaje, key=lambda d: (-puntaje[d], d))[:5]""",
       """lexico = ['d3', 'd1', 'd7', 'd2', 'd9']
denso = ['d1', 'd4', 'd3', 'd8', 'd2']
puntaje = {}
for ranking in [lexico, denso]:
    for pos, doc in enumerate(ranking, start=1):
        puntaje[doc] = puntaje.get(doc, 0) + 1 / (60 + pos)
resultado = sorted(puntaje, key=lambda d: (-puntaje[d], d))[:5]""",
       'puntaje[doc] = puntaje.get(doc, 0) + 1/(60 + pos).', orden=True),
    '<p>d1 y d3 están arriba en ambos y quedan primeros; d2 aparece en los dos (aunque abajo) y supera a d4 y d7, que solo aparecen en uno. La fusión premia el acuerdo.</p>',
    Ej('<p>Calcula la pérdida InfoNCE y su gradiente respecto de la matriz de similitudes para un lote de 8 pares con ' + f(r'\tau=0{,}1') + '. Verifica que cada fila del gradiente suma 0. Guarda ' + c('[perdida, exactitud, suma_maxima_abs]') + ', donde exactitud es la fracción de consultas cuyo documento correcto tiene la mayor similitud de su fila.</p>',
       """rng = np.random.default_rng(0)
U = rng.normal(size=(8, 16)); U /= np.linalg.norm(U, axis=1, keepdims=True)
V = U + 0.8 * rng.normal(size=(8, 16)); V /= np.linalg.norm(V, axis=1, keepdims=True)   # documentos parecidos a su consulta
tau = 0.1
S = U @ V.T / tau
S = S - S.max(axis=1, keepdims=True)              # estabilidad numérica: no cambia el softmax
P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
perdida = ...
exactitud = ...
grad = ...                                        # dL/ds_ij, de tamaño 8 × 8
resultado = [perdida, exactitud, np.abs(grad.sum(axis=1)).max()]""",
       """rng = np.random.default_rng(0)
U = rng.normal(size=(8, 16)); U /= np.linalg.norm(U, axis=1, keepdims=True)
V = U + 0.8 * rng.normal(size=(8, 16)); V /= np.linalg.norm(V, axis=1, keepdims=True)   # documentos parecidos a su consulta
tau = 0.1
S = U @ V.T / tau
S = S - S.max(axis=1, keepdims=True)              # estabilidad numérica: no cambia el softmax
P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
perdida = -np.log(np.diag(P)).mean()
exactitud = np.mean(P.argmax(axis=1) == np.arange(8))
grad = (P - np.eye(8)) / (8 * tau)                # dL/ds_ij, de tamaño 8 × 8
resultado = [perdida, exactitud, np.abs(grad.sum(axis=1)).max()]""",
       'perdida = −mean(log diag(P)); grad = (P − I)/(B·τ); cada fila de P suma 1, así que la del gradiente suma 0.', orden=True, rt=-1e-6),
    propuestos([
        ('En LSI con ' + f('k=1') + ', la matriz documento-término es ' + f(r'M=\begin{pmatrix}1&1&0\\1&0&1\end{pmatrix}') + ' (términos: fruta, palta, aguacate). ¿Qué similitud tiene la consulta "palta" con el documento 2, que no contiene esa palabra?',
         f(r'M^\top M=\begin{pmatrix}2&1&1\\1&1&0\\1&0&1\end{pmatrix}') + ' tiene vector propio principal ' + f(r'v\propto(2,1,1)') + ' (valor 3). En una dimensión, todo documento y consulta con proyección positiva queda en la misma dirección: el coseno entre "palta" y el documento 2 es 1, aunque en el espacio original es 0. LSI unió palta y aguacate a través de "fruta".'),
        ('Muestra que si ' + f(r'\tau\to0') + ', InfoNCE se vuelve ' + f(r'\max_j(s_{ij}-s_{ii})/\tau') + ' para cada fila (una pérdida de margen), y que con ' + f(r'\tau\to\infty') + ' todos los negativos pesan igual.',
         f(r'\tau\log\sum_j e^{s_{ij}/\tau}\to\max_js_{ij}') + ' cuando ' + f(r'\tau\to0') + ', así que la pérdida de la fila es ' + f(r'(\max_js_{ij}-s_{ii})/\tau') + ' (cero si el correcto ya es el máximo). Con ' + f(r'\tau\to\infty') + ', ' + f(r'P_{ij}\to1/B') + ' y el gradiente empuja a todos los negativos por igual, sin enfocarse en los difíciles.'),
        ('Diseña una evaluación para decidir entre BM25, un modelo denso y la combinación híbrida en el buscador de una biblioteca universitaria.',
         'Juntar unas 100–200 consultas reales (registros de búsqueda), juzgar con bibliotecarios el pozo de los primeros 20 resultados de los tres sistemas, separar consultas para ajustar (fusión, k de RRF) y para reportar, medir nDCG@10 y recall@100 con prueba pareada, y revisar por tipo de consulta: las de códigos o autores exactos suelen favorecer a BM25 y las descriptivas al modelo denso.'),
    ]),
    check([
        ('¿Por qué LSI puede encontrar un documento sin palabras en común con la consulta?', 'Porque proyecta a un espacio de conceptos donde términos que coocurren con los mismos contextos quedan cerca.'),
        ('¿Por qué se usan codificadores dobles para buscar y cruzados para reordenar?', 'El doble permite precalcular los vectores de los documentos; el cruzado es más preciso pero cuesta un cálculo por par.'),
        ('¿Qué ventaja tiene RRF sobre sumar puntajes?', 'No necesita que los puntajes de los sistemas estén en la misma escala.'),
    ]),
])

# ============================================================ descriptores multimedia
HOG = """d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float)
y = d['digito'].to_numpy()
def hog(X, nb=8):                                  # histograma de orientaciones del gradiente en 4 celdas de 4×4
    img = X.reshape(-1, 8, 8)
    gy, gx = np.gradient(img, axis=(1, 2))
    mag = np.hypot(gx, gy)
    b = np.minimum((np.mod(np.arctan2(gy, gx), np.pi) / np.pi * nb).astype(int), nb - 1)
    H = [np.stack([(mag[:, i:i + 4, j:j + 4] * (b[:, i:i + 4, j:j + 4] == k)).sum(axis=(1, 2)) for k in range(nb)], axis=1)
         for i in (0, 4) for j in (0, 4)]
    H = np.hstack(H)
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
def mover(X, dx):                                  # corre cada imagen dx píxeles a la derecha, rellenando con 0
    img = X.reshape(-1, 8, 8); out = np.zeros_like(img)
    out[:, :, dx:] = img[:, :, :8 - dx]
    return out.reshape(len(X), -1)
"""
l_desc = Lec('bq-descriptores', 'Recuperación multimedia a fondo: histogramas, distancias, descriptores e índices métricos', 'Intersección de histogramas, chi cuadrado, distancia del movimiento de tierra, invariancia y pivotes', 'Avanzado', [
    ideas('Un <b>descriptor</b> convierte una imagen, audio o video en un vector. Elegirlo es decidir a qué cambios debe ser <b>invariante</b> (luz, posición, escala) sin perder lo que distingue a los objetos.',
          'Para histogramas, la distancia importa: la <b>intersección</b> y ' + f(r'\chi^2') + ' comparan casilla por casilla; la <b>distancia del movimiento de tierra</b> (EMD) entiende que una casilla vecina es "casi lo mismo".',
          'Si la distancia cumple la desigualdad triangular, se pueden descartar objetos sin compararlos, usando <b>pivotes</b>: es la base de los índices para espacios métricos.'),
    tabla(['distancia entre histogramas h, g', 'fórmula', 'nota'], [
        ['L1', f(r'\sum_k|h_k-g_k|'), 'simple; con histogramas normalizados va de 0 a 2'],
        ['intersección (Swain y Ballard, 1991)', f(r'\sum_k\min(h_k,g_k)'), 'similitud; con normalizados es ' + f(r'1-\tfrac12L_1')],
        [f(r'\chi^2'), f(r'\frac12\sum_k\frac{(h_k-g_k)^2}{h_k+g_k}'), 'da menos peso a diferencias en casillas con mucha masa'],
        ['EMD (Rubner, Tomasi y Guibas, 2000)', 'costo mínimo de mover la masa de h a g', 'en 1D: ' + f(r'\sum_k|H_k-G_k|') + ' con ' + f('H, G') + ' acumuladas']])
    + deriv('Dos resultados sobre distancias entre histogramas', '<p><b>Intersección y L1.</b> Para números ' + f(r'\min(a,b) = \frac{a+b-|a-b|}{2}') + '. Sumando con ' + f(r'\sum h_k=\sum g_k=1') + ': ' + f(r'\sum_k\min(h_k,g_k) = 1-\tfrac12\sum_k|h_k-g_k|') + '.</p>'
        + '<p><b>EMD en 1D.</b> Mover masa entre casillas vecinas cuesta 1 por unidad. Entre las casillas ' + f('k') + ' y ' + f('k+1') + ' tiene que cruzar exactamente ' + f(r'|H_k-G_k|') + ' de masa (lo que sobra a la izquierda en ' + f('h') + ' respecto de ' + f('g') + '), y un plan que mueve siempre hacia el mismo lado logra ese mínimo en cada frontera a la vez. Sumando las fronteras sale la fórmula de la tabla. Así, un histograma corrido una casilla está a EMD 1, mientras que en L1 está tan lejos como uno corrido diez.</p>')
    + '<h3>Familias de descriptores</h3><ul><li><b>Globales</b>: histogramas de color o de intensidad, histogramas de orientaciones del gradiente (HOG, Dalal y Triggs, 2005). Rápidos, pero pierden la disposición espacial (salvo que se calculen por celdas).</li>'
      '<li><b>Locales</b>: puntos de interés con su descriptor, como SIFT (Lowe, 2004) u ORB, invariantes a escala y rotación. Una imagen es un conjunto de descriptores.</li>'
      '<li><b>Bolsa de palabras visuales</b> (Sivic y Zisserman, 2003): agrupa los descriptores locales con k-medias, cada grupo es una "palabra", y cada imagen un histograma de palabras que se busca con TF-IDF e índice invertido: todo lo de la búsqueda de texto vuelve a servir.</li>'
      '<li><b>Aprendidos</b>: la penúltima capa de una red convolucional, o modelos como CLIP (Radford y coautores, 2021) que ponen imágenes y textos en el mismo espacio. Para audio, huellas basadas en picos del espectrograma (Wang, 2003, el método de Shazam).</li></ul>'
    + formula('Cota inferior con pivotes', r'd(q,x)\ \ge\ \max_{p\in\mathcal P}\ \big|d(q,p)-d(x,p)\big|',
              'Por la desigualdad triangular. Las distancias ' + f('d(x,p)') + ' de cada objeto a unos pocos pivotes se calculan una vez; en una búsqueda por rango con radio ' + f('r') + ', todo objeto cuya cota supere ' + f('r') + ' se descarta sin calcular ' + f('d(q,x)') + '.')
    + ojo('Más invariancia no siempre es mejor: un descriptor invariante a la rotación no distingue un 6 de un 9. Y un descriptor se evalúa como cualquier buscador, con precisión y MAP sobre consultas con juicios, incluyendo consultas con las transformaciones que esperas en la práctica.'),
    Ej('<p>Compara L1 y EMD en 1D para tres histogramas de 4 casillas: ' + f('h=(1,0,0,0)') + ', ' + f('g=(0,1,0,0)') + ' y ' + f('m=(0,0,0,1)') + '. Guarda ' + c('[L1(h,g), L1(h,m), EMD(h,g), EMD(h,m)]') + '.</p>',
       """h = np.array([1, 0, 0, 0.])
g = np.array([0, 1, 0, 0.])
m = np.array([0, 0, 0, 1.])
def l1(a, b):
    return np.abs(a - b).sum()
def emd1d(a, b):
    return ...
resultado = [l1(h, g), l1(h, m), emd1d(h, g), emd1d(h, m)]""",
       """h = np.array([1, 0, 0, 0.])
g = np.array([0, 1, 0, 0.])
m = np.array([0, 0, 0, 1.])
def l1(a, b):
    return np.abs(a - b).sum()
def emd1d(a, b):
    return np.abs(np.cumsum(a) - np.cumsum(b)).sum()
resultado = [l1(h, g), l1(h, m), emd1d(h, g), emd1d(h, m)]""",
       'emd1d: suma de |acumulada(a) − acumulada(b)|.', orden=True),
    Ej('<p>Invariancia en la práctica: busca las primeras 200 imágenes de dígitos (como consultas) entre las demás, con píxeles crudos y con el descriptor HOG del código, y mide la precisión@5 (proporción de los 5 vecinos con el mismo dígito). Repite con las consultas corridas 2 píxeles a la derecha. '
       'Guarda ' + c('[crudo, crudo_movido, hog, hog_movido]') + '.</p>',
       HOG + """from sklearn.neighbors import NearestNeighbors
q, base = np.arange(200), np.arange(200, len(X))
def p5(desc_base, desc_cons):
    _, ind = NearestNeighbors(n_neighbors=5).fit(desc_base).kneighbors(desc_cons)
    return ...
Xq_mov = mover(X[q], 2)
resultado = [p5(X[base], X[q]), p5(X[base], Xq_mov), p5(hog(X[base]), hog(X[q])), p5(hog(X[base]), hog(Xq_mov))]""",
       HOG + """from sklearn.neighbors import NearestNeighbors
q, base = np.arange(200), np.arange(200, len(X))
def p5(desc_base, desc_cons):
    _, ind = NearestNeighbors(n_neighbors=5).fit(desc_base).kneighbors(desc_cons)
    return (y[base][ind] == y[q][:, None]).mean()
Xq_mov = mover(X[q], 2)
resultado = [p5(X[base], X[q]), p5(X[base], Xq_mov), p5(hog(X[base]), hog(X[q])), p5(hog(X[base]), hog(Xq_mov))]""",
       'Compara y[base][ind] (los dígitos de los vecinos) con y[q][:, None] y promedia.', orden=True, pkgs='scikit-learn'),
    '<p>Con las imágenes alineadas, los píxeles crudos ganan (0,93 contra 0,78): los dígitos de 8×8 vienen centrados. Corridos 2 píxeles, los crudos se derrumban a 0,09 (peor que el azar, 0,10) y HOG conserva 0,24. Ningún descriptor es mejor siempre: depende de qué cambios trae tu problema.</p>',
    Ej('<p>Un índice con 10 pivotes elegidos al azar. Para 50 consultas y una búsqueda por rango con radio 20, usa la cota de los pivotes para descartar objetos y calcula la distancia real solo a los que quedan. Guarda ' + c('[fraccion_descartada, resultados_iguales]') + ', donde lo segundo indica si el resultado es idéntico al de comparar con todos.</p>',
       """d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float)
base, Q = X[200:], X[:50]
rng = np.random.default_rng(0)
pivotes = base[rng.choice(len(base), 10, replace=False)]
D_piv = np.linalg.norm(base[:, None, :] - pivotes[None, :, :], axis=2)     # se calcula una vez, al indexar
radio = 20
descartes, iguales = [], []
for q in Q:
    dq = np.linalg.norm(pivotes - q, axis=1)                   # solo 10 distancias por consulta
    cota = ...
    cand = np.nonzero(cota <= radio)[0]
    encontrados = set(cand[np.linalg.norm(base[cand] - q, axis=1) <= radio])
    reales = set(np.nonzero(np.linalg.norm(base - q, axis=1) <= radio)[0])
    descartes.append(1 - len(cand) / len(base))
    iguales.append(encontrados == reales)
resultado = [np.mean(descartes), bool(all(iguales))]""",
       """d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float)
base, Q = X[200:], X[:50]
rng = np.random.default_rng(0)
pivotes = base[rng.choice(len(base), 10, replace=False)]
D_piv = np.linalg.norm(base[:, None, :] - pivotes[None, :, :], axis=2)     # se calcula una vez, al indexar
radio = 20
descartes, iguales = [], []
for q in Q:
    dq = np.linalg.norm(pivotes - q, axis=1)                   # solo 10 distancias por consulta
    cota = np.abs(D_piv - dq).max(axis=1)
    cand = np.nonzero(cota <= radio)[0]
    encontrados = set(cand[np.linalg.norm(base[cand] - q, axis=1) <= radio])
    reales = set(np.nonzero(np.linalg.norm(base - q, axis=1) <= radio)[0])
    descartes.append(1 - len(cand) / len(base))
    iguales.append(encontrados == reales)
resultado = [np.mean(descartes), bool(all(iguales))]""",
       'cota = np.abs(D_piv − dq).max(axis=1): el máximo sobre los pivotes de |d(x, p) − d(q, p)|.', orden=True),
    '<p>Con solo 10 pivotes se descarta la mitad de la colección sin perder ningún resultado: la desigualdad triangular garantiza que la cota nunca descarta un objeto que estaba dentro del radio. Con más pivotes se descarta más, pero cada consulta paga más distancias a pivotes.</p>',
    propuestos([
        ('Calcula L1, intersección, ' + f(r'\chi^2') + ' y EMD entre ' + f(r'h=(0{,}5;\ 0{,}5;\ 0)') + ' y ' + f(r'g=(0;\ 0{,}5;\ 0{,}5)') + '.',
         'L1 = 0,5 + 0 + 0,5 = 1; intersección = 0 + 0,5 + 0 = 0,5 (' + f(r'=1-\tfrac12\cdot1') + '); ' + f(r'\chi^2=\frac12\big(\frac{0{,}25}{0{,}5}+0+\frac{0{,}25}{0{,}5}\big)=0{,}5') + '; EMD: acumuladas ' + f('(0{,}5;1;1)') + ' y ' + f('(0;0{,}5;1)') + ', suma de diferencias 1 (mover 0,5 dos casillas o, equivalente, 0,5 una casilla dos veces).'),
        ('Demuestra la cota de los pivotes a partir de la desigualdad triangular.',
         f(r'd(q,p)\le d(q,x)+d(x,p)\Rightarrow d(q,x)\ge d(q,p)-d(x,p)') + '; y ' + f(r'd(x,p)\le d(x,q)+d(q,p)\Rightarrow d(q,x)\ge d(x,p)-d(q,p)') + '. Juntas, ' + f(r'd(q,x)\ge|d(q,p)-d(x,p)|') + ' para cada pivote, y se toma el máximo. La distancia coseno no cumple la triangular, pero la euclidiana entre vectores normalizados sí.'),
        ('¿Por qué la bolsa de palabras visuales usa idf, como en texto?',
         'Las "palabras" visuales comunes (cielo, pasto, bordes genéricos) aparecen en casi todas las imágenes y no distinguen nada, igual que "el" en texto. El idf baja su peso y deja que manden las palabras raras, que identifican el objeto o el lugar.'),
    ]),
    check([
        ('¿Qué ventaja tiene EMD sobre L1 entre histogramas?', 'Considera que casillas cercanas son parecidas: un corrimiento chico da una distancia chica.'),
        ('¿Qué propiedad de la distancia permite usar pivotes?', 'La desigualdad triangular.'),
        ('¿Cuándo pierde un descriptor invariante?', 'Cuando la transformación a la que es invariante cambia el significado (un 6 rotado es un 9) o cuando los datos ya vienen alineados.'),
    ]),
])
BASE_BQ = """rng = np.random.default_rng(7)
temas = {
    'cocina': 'receta horno sartén aceite cebolla ajo harina hervir sal cucharada masa salsa',
    'deporte': 'partido gol entrenador cancha equipo torneo arquero penal camiseta hincha liga balón',
    'salud': 'médico vacuna síntoma fiebre dolor tratamiento hospital presión dosis consulta examen paciente',
    'finanzas': 'interés crédito banco ahorro tasa cuota deuda inflación inversión sueldo impuesto peso',
    'viajes': 'vuelo hotel maleta pasaporte playa reserva aeropuerto mochila ruta tren turista equipaje',
    'tecnología': 'celular batería pantalla aplicación computador internet contraseña nube software cargador wifi teclado',
    'jardín': 'planta riego semilla tierra maceta flor poda abono hoja raíz césped compost',
    'música': 'canción guitarra concierto disco banda letra ritmo piano cantante acorde melodía escenario',
}
V = [np.array(v.split()) for v in temas.values()]
relleno = np.array('el la de que y en un una los las por con para es se lo como más pero sus le ya o fue este ha sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos esto antes algunos qué unos otro otras otra él tanto esa estos mucho nada muchos cual poco ella estar estas algo'.split())
pz = 1 / np.arange(1, 13) ** 0.8; pz /= pz.sum()                         # dentro de un tema, unas palabras son más comunes
pr = 1 / np.arange(1, len(relleno) + 1); pr /= pr.sum()
docs, t1s, focos = [], [], []
for _ in range(600):                      # cada documento: un tema principal, uno secundario y palabras de relleno
    t1, t2 = rng.choice(8, 2, replace=False)
    foco = rng.uniform(0.3, 0.95)         # qué fracción de las palabras temáticas es del tema principal
    L = int(np.clip(rng.lognormal(np.log(40), 0.6), 8, 300))
    u = rng.random(L)
    pal = np.where(u < 0.45, relleno[rng.choice(len(relleno), L, p=pr)],
                   np.where(u < 0.45 + 0.55 * foco, V[t1][rng.choice(12, L, p=pz)], V[t2][rng.choice(12, L, p=pz)]))
    docs.append(list(pal)); t1s.append(t1); focos.append(foco)
t1s, focos = np.array(t1s), np.array(focos)
consultas = [(t, ' '.join(rng.choice(V[t], rng.integers(2, 4), replace=False))) for t in range(8) for _ in range(5)]
qrels = np.array([np.where(t1s == t, np.where(focos > 0.65, 2, 1), 0) for t, _ in consultas])   # 2 muy, 1 algo, 0 nada
orden_q = rng.permutation(len(consultas))
q_va, q_te = orden_q[:20], orden_q[20:]   # 20 consultas para ajustar y 20 para el informe final
"""

# ============================================================ ranking aprendido
LTR = """rng = np.random.default_rng(2)
filas = []
for q in range(120):                       # 120 consultas con 20 documentos candidatos cada una
    desplaz, escala = rng.normal(0, 2, 3), rng.uniform(0.3, 3, 3)       # cada consulta tiene su propia escala de atributos
    lat = rng.normal(0, 1, (20, 3))
    util = lat[:, 0] + 0.7 * lat[:, 1] + 0.4 * lat[:, 2] + rng.normal(0, 0.5, 20)
    rel = np.digitize(util, [0.5, 1.5])                                 # relevancia 0, 1 o 2
    Xq = lat * escala + desplaz
    filas += [[q, *Xq[d], rel[d]] for d in range(20)]
D = pd.DataFrame(filas, columns=['consulta', 'bm25', 'coseno', 'popularidad', 'rel'])
F = ['bm25', 'coseno', 'popularidad']
qs = rng.permutation(120)
q_tr, q_va, q_te = qs[:72], qs[72:96], qs[96:]                          # se separan CONSULTAS, no filas
def ndcg10(s, r):
    o = np.argsort(-s, kind='stable')[:10]
    dcg = ((2.0 ** r[o] - 1) / np.log2(np.arange(2, len(o) + 2))).sum()
    ide = np.sort(r)[::-1][:10]
    return dcg / ((2.0 ** ide - 1) / np.log2(np.arange(2, len(ide) + 2))).sum()
def evaluar(w, qq, datos=D):              # nDCG@10 promedio de un puntaje lineal w·x
    return np.mean([ndcg10(g[F].to_numpy() @ w, g['rel'].to_numpy())
                    for _, g in datos[datos['consulta'].isin(qq)].groupby('consulta') if g['rel'].max() > 0])
"""
PARES = """tr = D[D['consulta'].isin(q_tr)]
dif = []
for _, g in tr.groupby('consulta'):
    Xg, r = g[F].to_numpy(), g['rel'].to_numpy()
    i, j = np.nonzero(r[:, None] > r[None, :])       # pares (i, j) con i más relevante que j
    dif.append(Xg[i] - Xg[j])
dif = np.vstack(dif)
"""
l_ltr = Lec('bq-ltr', 'Ranking aprendido (learning to rank)', 'Atributos por consulta y documento, enfoques puntual, por pares y por listas, RankNet derivado y cómo validar', 'Avanzado', [
    ideas('Un buscador real combina decenas o cientos de señales (BM25 por campo, similitud densa, popularidad, frescura, clics). El <b>ranking aprendido</b> ajusta cómo combinarlas a partir de juicios de relevancia.',
          'Enfoque <b>puntual</b>: predecir la relevancia de cada documento (regresión o clasificación). <b>Por pares</b>: aprender cuál de dos documentos va primero. <b>Por listas</b>: optimizar directamente una métrica de la lista, como nDCG.',
          'La unidad de separación es la <b>consulta</b>: todos los documentos de una consulta van al mismo conjunto, o habrá fuga.'),
    formula('RankNet (Burges y coautores, 2005)', r'P(i\succ j) = \sigma(s_i-s_j)=\frac{1}{1+e^{-(s_i-s_j)}},\qquad \ell_{ij} = -\log\sigma(s_i-s_j)\ \ \text{para cada par con }\mathrm{rel}_i>\mathrm{rel}_j',
            f('s_i=f(x_i)') + ' es el puntaje del modelo para el documento ' + f('i') + '. Con un modelo lineal ' + f(r's=w^\top x') + ', es una regresión logística sobre las diferencias ' + f(r'x_i-x_j') + ', sin intercepto.')
    + deriv('Gradiente de RankNet y el paso a LambdaRank', '<p>Con ' + f(r'\Delta=s_i-s_j') + ', ' + f(r'\ell=\log(1+e^{-\Delta})') + ' y ' + f(r'\partial\ell/\partial\Delta = -\sigma(-\Delta) = -(1-\sigma(\Delta))') + '. Por la regla de la cadena:</p>'
        + F(r'\frac{\partial\ell}{\partial s_i} = -\big(1-\sigma(s_i-s_j)\big) =: \lambda_{ij},\qquad \frac{\partial\ell}{\partial s_j} = -\lambda_{ij}.')
        + '<p>Cada par empuja a ' + f('i') + ' hacia arriba y a ' + f('j') + ' hacia abajo, con más fuerza cuanto peor ordenado está. Sumando sobre los pares, cada documento recibe una "fuerza" ' + f(r'\lambda_i=\sum_j\lambda_{ij}-\sum_j\lambda_{ji}') + '. '
          'Burges, Ragno y Le (2006) observaron que basta multiplicar cada ' + f(r'\lambda_{ij}') + ' por ' + f(r'|\Delta\mathrm{nDCG}_{ij}|') + ' (cuánto cambiaría el nDCG si se intercambian ' + f('i') + ' y ' + f('j') + ') para optimizar en la práctica el nDCG, que no es derivable: es <b>LambdaRank</b>, y con árboles de gradiente, <b>LambdaMART</b>, el estándar de la industria por años.</p>')
    + '<p>¿Por qué no basta el enfoque puntual? Porque la escala de los atributos cambia de una consulta a otra (el BM25 de una consulta de 5 palabras es mucho mayor que el de una de 1), y la relevancia es relativa a la consulta. El enfoque por pares solo compara documentos de la misma consulta, así que esas diferencias se cancelan. '
      'Otra salida simple es <b>normalizar cada atributo dentro de cada consulta</b> (restar el promedio y dividir por la desviación de esa consulta).</p>'
    + ojo('Los clics no son juicios: la gente hace clic arriba porque está arriba (<b>sesgo de posición</b>). Entrenar con clics crudos refuerza el ranking actual. Joachims y coautores (2017) propusieron corregirlo ponderando por la inversa de la probabilidad de que el resultado fuera visto, estimada con experimentos de intercambio de posiciones.'),
    demo(LTR + """from sklearn.linear_model import LinearRegression
print('nDCG@10 en validación usando un solo atributo:')
for k, nombre in enumerate(F):
    print(f'  {nombre:12s}', round(evaluar(np.eye(3)[k], q_va), 3))
print('  pesos iguales  ', round(evaluar(np.ones(3), q_va), 3))""",
         'Antes de aprender nada: cuánto rinde cada señal por sí sola y una suma simple. Es la línea base que un modelo aprendido debe superar.', pkgs='scikit-learn'),
    Ej('<p>Datos sintéticos de ranking aprendido: 120 consultas con 20 candidatos, tres atributos y relevancia 0, 1 o 2. Arma las diferencias ' + f(r'x_i-x_j') + ' de todos los pares de la <b>misma consulta</b> de entrenamiento con ' + f(r'\mathrm{rel}_i>\mathrm{rel}_j') + '. Guarda el número de pares.</p>',
       LTR + """tr = D[D['consulta'].isin(q_tr)]
dif = []
for _, g in tr.groupby('consulta'):
    Xg, r = g[F].to_numpy(), g['rel'].to_numpy()
    i, j = ...                                       # pares (i, j) con i más relevante que j
    dif.append(Xg[i] - Xg[j])
dif = np.vstack(dif)
resultado = len(dif)""",
       LTR + PARES + "resultado = len(dif)",
       'i, j = np.nonzero(r[:, None] > r[None, :]) da todos los pares con r_i > r_j.'),
    Ej('<p>Entrena un modelo puntual (' + c('LinearRegression') + ' sobre la relevancia) y uno por pares (' + c('LogisticRegression(fit_intercept=False)') + ' sobre las diferencias, con cada par en ambos sentidos: ' + f(r'x_i-x_j') + ' con etiqueta 1 y ' + f(r'x_j-x_i') + ' con 0). Compara su nDCG@10 en <b>validación</b>. Guarda ' + c('[ndcg_puntual, ndcg_pares]') + '.</p>',
       LTR + PARES + """from sklearn.linear_model import LinearRegression, LogisticRegression
puntual = LinearRegression().fit(tr[F], tr['rel'])
Xp = np.vstack([dif, -dif])
yp = ...
pares = ...
resultado = [evaluar(puntual.coef_, q_va), evaluar(pares.coef_.ravel(), q_va)]""",
       LTR + PARES + """from sklearn.linear_model import LinearRegression, LogisticRegression
puntual = LinearRegression().fit(tr[F], tr['rel'])
Xp = np.vstack([dif, -dif])
yp = np.r_[np.ones(len(dif)), np.zeros(len(dif))]
pares = LogisticRegression(fit_intercept=False).fit(Xp, yp)
resultado = [evaluar(puntual.coef_, q_va), evaluar(pares.coef_.ravel(), q_va)]""",
       'yp = np.r_[np.ones(len(dif)), np.zeros(len(dif))]; pares = LogisticRegression(fit_intercept=False).fit(Xp, yp).', orden=True, pkgs='scikit-learn'),
    Ej('<p>Prueba la tercera opción: normaliza cada atributo <b>dentro de cada consulta</b> (z-score con ' + c("groupby('consulta').transform") + ') y entrena de nuevo el modelo puntual. Mide su nDCG@10 en validación y, una sola vez, el del modelo con mejor validación entre los tres en <b>prueba</b>. Guarda ' + c('[ndcg_va_normalizado, ndcg_prueba_mejor]') + '.</p>',
       LTR + PARES + """from sklearn.linear_model import LinearRegression, LogisticRegression
puntual = LinearRegression().fit(tr[F], tr['rel'])
pares = LogisticRegression(fit_intercept=False).fit(np.vstack([dif, -dif]), np.r_[np.ones(len(dif)), np.zeros(len(dif))])
Dn = D.copy()
Dn[F] = ...
trn = Dn[Dn['consulta'].isin(q_tr)]
puntual_n = LinearRegression().fit(trn[F], trn['rel'])
val = {'puntual': evaluar(puntual.coef_, q_va), 'pares': evaluar(pares.coef_.ravel(), q_va), 'normalizado': evaluar(puntual_n.coef_, q_va, Dn)}
mejor = max(val, key=val.get)
prueba = {'puntual': lambda: evaluar(puntual.coef_, q_te), 'pares': lambda: evaluar(pares.coef_.ravel(), q_te), 'normalizado': lambda: evaluar(puntual_n.coef_, q_te, Dn)}
resultado = [val['normalizado'], prueba[mejor]()]""",
       LTR + PARES + """from sklearn.linear_model import LinearRegression, LogisticRegression
puntual = LinearRegression().fit(tr[F], tr['rel'])
pares = LogisticRegression(fit_intercept=False).fit(np.vstack([dif, -dif]), np.r_[np.ones(len(dif)), np.zeros(len(dif))])
Dn = D.copy()
Dn[F] = D.groupby('consulta')[F].transform(lambda col: (col - col.mean()) / col.std())
trn = Dn[Dn['consulta'].isin(q_tr)]
puntual_n = LinearRegression().fit(trn[F], trn['rel'])
val = {'puntual': evaluar(puntual.coef_, q_va), 'pares': evaluar(pares.coef_.ravel(), q_va), 'normalizado': evaluar(puntual_n.coef_, q_va, Dn)}
mejor = max(val, key=val.get)
prueba = {'puntual': lambda: evaluar(puntual.coef_, q_te), 'pares': lambda: evaluar(pares.coef_.ravel(), q_te), 'normalizado': lambda: evaluar(puntual_n.coef_, q_te, Dn)}
resultado = [val['normalizado'], prueba[mejor]()]""",
       "Dn[F] = D.groupby('consulta')[F].transform(lambda col: (col − col.mean())/col.std()).", orden=True, pkgs='scikit-learn'),
    '<p>En validación: puntual 0,89, por pares 0,90 y puntual con normalización por consulta 0,92. La normalización gana porque aquí cada consulta tiene su propia escala para cada atributo, y eso confunde a cualquier peso fijo. En prueba, el elegido logra cerca de 0,94. (Usar solo el BM25 daría 0,79.)</p>',
    propuestos([
        ('Para un par con ' + f(r's_i=1') + ', ' + f(r's_j=2') + ' (mal ordenado, ' + f('i') + ' es más relevante), calcula la pérdida de RankNet y ' + f(r'\lambda_{ij}') + '. Repite con ' + f(r's_i=3,\ s_j=0') + '.',
         'Mal ordenado: ' + f(r'\Delta=-1') + ', ' + f(r'\ell=\log(1+e)=1{,}313') + ', ' + f(r'\lambda=-(1-\sigma(-1))=-0{,}731') + ': empuje fuerte. Bien ordenado: ' + f(r'\Delta=3') + ', ' + f(r'\ell=\log(1+e^{-3})=0{,}049') + ', ' + f(r'\lambda=-(1-0{,}953)=-0{,}047') + ': casi nada.'),
        ('Una consulta tiene 20 candidatos: 2 de relevancia 2, 4 de relevancia 1 y el resto 0. ¿Cuántos pares de entrenamiento genera?',
         'Pares con relevancia distinta: ' + f(r'2\cdot4 + 2\cdot14 + 4\cdot14 = 8+28+56 = 92') + '. El número de pares crece cuadráticamente: en la práctica se muestrean.'),
        ('Un equipo separa al azar las <b>filas</b> (consulta, documento) en entrenamiento y prueba y reporta un nDCG muy alto. ¿Qué está mal?',
         'Documentos de la misma consulta quedan en ambos lados: el modelo aprende particularidades de cada consulta (su escala, sus documentos) y la prueba deja de medir cómo le irá con consultas nuevas. Además el nDCG de prueba se calcula sobre listas incompletas. Hay que separar por consulta (GroupKFold o una partición de consultas, como aquí).'),
    ]),
    check([
        ('¿En qué se diferencian los enfoques puntual y por pares?', 'El puntual predice la relevancia de cada documento por separado; el por pares aprende el orden relativo de dos documentos de la misma consulta.'),
        ('¿Qué agrega LambdaRank a RankNet?', 'Pondera el gradiente de cada par por cuánto cambiaría el nDCG al intercambiarlos.'),
        ('¿Por qué no se entrena directo con clics?', 'Por el sesgo de posición: los resultados de arriba reciben más clics por estar arriba.'),
    ]),
])

# ============================================================ Problemas tipo control
l_ctrl = Lec('controles-bq', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Intenta resolverlos en papel antes de abrir la pauta.</p>',
    control('Problema 1: BM25 y evaluación a mano',
        '<p>Colección de ' + f('N=1.000') + ' documentos, largo promedio 100. Consulta "a b" con ' + f(r'\mathrm{df}_a=10') + ' y ' + f(r'\mathrm{df}_b=300') + '. Tres candidatos: ' + f('d_1') + ' (largo 100, ' + f(r'\mathrm{tf}_a=1') + '), ' + f('d_2') + ' (largo 100, ' + f(r'\mathrm{tf}_b=5') + ') y ' + f('d_3') + ' (largo 300, ' + f(r'\mathrm{tf}_a=\mathrm{tf}_b=1') + '). Usa ' + f(r'k_1=1{,}2,\ b=0{,}75') + ' e idf con el 1.</p>'
        '<ol type="a"><li>Calcula los tres puntajes y el ranking.</li><li>Las relevancias son ' + f('d_1') + ': 0, ' + f('d_2') + ': 2, ' + f('d_3') + ': 1 (no hay otros relevantes). Calcula nDCG@3 y la AP binaria (relevante si rel > 0).</li><li>¿Qué parámetro cambiarías para subir a ' + f('d_2') + ' y por qué?</li></ol>',
        '<ol type="a"><li>' + f(r'\mathrm{idf}_a=\ln(1+990{,}5/10{,}5)=4{,}557') + ', ' + f(r'\mathrm{idf}_b=\ln(1+700{,}5/300{,}5)=1{,}203') + '. '
        + f('d_1') + ': ' + f(r'4{,}557\cdot\frac{2{,}2}{2{,}2}=4{,}557') + '. ' + f('d_2') + ': ' + f(r'1{,}203\cdot\frac{5\cdot2{,}2}{5+1{,}2}=2{,}135') + '. ' + f('d_3') + ': ' + f(r'K=1{,}2(0{,}25+0{,}75\cdot3)=3') + ', ' + f(r'4{,}557\cdot\frac{2{,}2}{4}+1{,}203\cdot\frac{2{,}2}{4}=2{,}507+0{,}662=3{,}168') + '. Ranking: ' + f('d_1, d_3, d_2') + '.</li>'
        '<li>DCG ' + f(r'=0+\frac{1}{\log_23}+\frac{3}{\log_24}=0{,}631+1{,}5=2{,}131') + '; IDCG ' + f(r'=3+\frac{1}{\log_23}=3{,}631') + '; nDCG@3 ' + f(r'\approx0{,}587') + '. AP: relevantes en las posiciones 2 y 3: ' + f(r'(\frac12+\frac23)/2\approx0{,}583') + '.</li>'
        '<li>' + f('d_2') + ' solo tiene el término común, repetido. Subir ' + f('k_1') + ' (menos saturación) le da más valor a sus 5 apariciones; pero el problema de fondo es que "a" es mucho más informativo, y BM25 hace bien en premiarlo. Si ' + f('d_2') + ' es el relevante, quizás falte una señal (título, semántica) que solo un modelo aprendido combinaría.</li></ol>'),
    control('Problema 2: índice, intersección y compresión',
        '<p>La lista del término A es ' + f(r'[3, 7, 8, 30, 130, 131]') + ' y la de B es ' + f(r'[7, 30, 99, 131]') + '.</p><ol type="a"><li>Intersecta con dos punteros contando comparaciones.</li><li>Escribe los gaps de A y cuántos bytes ocupan con byte variable, y cuántos bits con Elias gamma.</li>'
        '<li>Compara con guardar cada id en 4 bytes. ¿Cuándo convendría gamma y cuándo byte variable?</li></ol>',
        '<ol type="a"><li>(3, 7): avanza A; (7, 7): calce; (8, 30): avanza A; (30, 30): calce; (130, 99): avanza B; (130, 131): avanza A; (131, 131): calce. Resultado ' + f(r'[7, 30, 131]') + ' en 7 comparaciones.</li>'
        '<li>Gaps ' + f(r'[3, 4, 1, 22, 100, 1]') + ': todos menores que 128, 6 bytes en VB. Gamma: 3 → 101 (3 bits), 4 → 11000 (5), 1 → 0 (1), 22 = 10110 → 11110 0110 (9), 100 = 1100100 → 1111110 100100 (13), 1 → 0 (1): 32 bits = 4 bytes.</li>'
        '<li>Fijo: 24 bytes. Gamma gana con gaps chicos (términos frecuentes) y pierde con gaps grandes, donde VB es más compacto y además más rápido de decodificar porque trabaja por bytes.</li></ol>'),
    control('Problema 3: diseñar un índice LSH',
        '<p>Se quiere encontrar, entre 10 millones de vectores, los que forman un ángulo de 30° o menos con la consulta, usando hiperplanos al azar.</p><ol type="a"><li>¿Cuál es la probabilidad de choque por bit para ángulos de 30° y de 60°?</li>'
        '<li>Calcula la probabilidad de ser candidato con ' + f('(r,b)=(10,20)') + ' y con ' + f('(15,20)') + ' para ambos ángulos.</li><li>Si casi todos los vectores forman unos 60° con una consulta típica, ¿cuántos candidatos revisarías con cada diseño? ¿Cuál eliges?</li></ol>',
        '<ol type="a"><li>' + f(r'1-30/180=0{,}833') + ' y ' + f(r'1-60/180=0{,}667') + '.</li><li>' + f('(10,20)') + ': 30° → ' + f(r'1-(1-0{,}833^{10})^{20}\approx0{,}970') + '; 60° → ' + f(r'\approx0{,}295') + '. ' + f('(15,20)') + ': 30° → ' + f(r'\approx0{,}739') + '; 60° → ' + f(r'\approx0{,}045') + '.</li>'
        '<li>Con ' + f('(10,20)') + ' se revisarían unos 3 millones de candidatos por consulta (30 %): casi no se ahorra nada. Con ' + f('(15,20)') + ', unos 450.000 (4,5 %), a cambio de perder cerca de un cuarto de los vecinos a 30°. Una opción mejor es ' + f('(15,50)') + ': 30° → ' + f(r'1-(1-0{,}065)^{50}\approx0{,}96') + ' y 60° → ' + f(r'\approx0{,}11') + ', con más memoria (50 tablas).</li></ol>'),
])

# ============================================================ Laboratorio
lab = Lec('lab-buscador', 'Laboratorio: un buscador de punta a punta', 'Índice, BM25 desde cero, nDCG, ajuste en validación, prueba final y significancia', 'Avanzado', [
    intro_lab('Una colección de 600 documentos de 8 temas, con 40 consultas y juicios de relevancia graduados (2 = muy relevante, 1 = algo, 0 = nada). ¿Cuánto mejora BM25 sobre TF-IDF, qué parámetros importan y es esa mejora real o ruido?',
              'construir la matriz de frecuencias, programar BM25 vectorizado, medir nDCG@10, ajustar ' + f('k_1') + ' y ' + f('b') + ' en consultas de validación, informar en consultas de prueba una sola vez y hacer una prueba de permutación pareada.',
              'Los documentos son sintéticos: bolsas de palabras de un tema principal, uno secundario y relleno, con largos muy distintos. La relevancia depende del tema principal, que el buscador no ve: tiene que deducirlo de las palabras.'),
    *pasos_lab(BASE_BQ, [
        dict(texto='<p>Arma el vocabulario y la matriz ' + c('TF') + ' (documentos × términos) con los conteos de cada palabra. Calcula el largo de cada documento y la frecuencia de documento de cada término. Guarda ' + c("[tamaño_vocabulario, largo_promedio, df_de_'receta']") + '.</p>',
             ini="voc = sorted({w for d in docs for w in d})\ncol = {w: k for k, w in enumerate(voc)}\nTF = np.zeros((len(docs), len(voc)))\nfor i, d in enumerate(docs):\n    for w in d:\n        ...\nN = len(docs)\nlargo = TF.sum(axis=1)\nprom = largo.mean()\ndf = ...\n",
             sol="voc = sorted({w for d in docs for w in d})\ncol = {w: k for k, w in enumerate(voc)}\nTF = np.zeros((len(docs), len(voc)))\nfor i, d in enumerate(docs):\n    for w in d:\n        TF[i, col[w]] += 1\nN = len(docs)\nlargo = TF.sum(axis=1)\nprom = largo.mean()\ndf = (TF > 0).sum(axis=0)\n",
             fin="resultado = [len(voc), prom, df[col['receta']]]", pista='TF[i, col[w]] += 1; df = (TF > 0).sum(axis=0).', orden=True),
        dict(texto='<p>Programa BM25 vectorizado (idf con el 1): para una consulta, toma las columnas de sus términos y aplica la fórmula a toda la colección de una vez. Guarda los índices de los 5 primeros documentos de la primera consulta.</p>',
             ini="idf = np.log(1 + (N - df + 0.5) / (df + 0.5))\ndef bm25(q, k1=1.2, b=0.75):\n    ids = [col[w] for w in q.split()]\n    f_ = TF[:, ids]\n    return ...\n",
             sol="idf = np.log(1 + (N - df + 0.5) / (df + 0.5))\ndef bm25(q, k1=1.2, b=0.75):\n    ids = [col[w] for w in q.split()]\n    f_ = TF[:, ids]\n    return (idf[ids] * f_ * (k1 + 1) / (f_ + k1 * (1 - b + b * largo / prom)[:, None])).sum(axis=1)\n",
             fin="resultado = list(np.argsort(-bm25(consultas[0][1]), kind='stable')[:5])", pista='(idf[ids] * f_ * (k1 + 1) / (f_ + k1 * (1 − b + b * largo/prom)[:, None])).sum(axis=1).', orden=True),
        dict(texto='<p>Programa nDCG@10 y compara en las 20 consultas de <b>validación</b> TF-IDF (esquema ltc, ya programado) con BM25 por defecto. Guarda ' + c('[ndcg_tfidf, ndcg_bm25]') + '.</p>',
             ini="idf_c = np.log(N / df)\nW = np.where(TF > 0, 1 + np.log(np.maximum(TF, 1)), 0) * idf_c\nW = W / np.linalg.norm(W, axis=1, keepdims=True)\ndef tfidf(q):\n    v = np.zeros(len(voc))\n    for w in q.split():\n        v[col[w]] += 1\n    return W @ (np.where(v > 0, 1 + np.log(np.maximum(v, 1)), 0) * idf_c)\n"
                 "def ndcg10(s, r):\n    o = np.argsort(-s, kind='stable')[:10]\n    dcg = ...\n    ideal = np.sort(r)[::-1][:10]\n    idcg = ...\n    return dcg / idcg\ndef evaluar(fn, qq):\n    return np.mean([ndcg10(fn(consultas[j][1]), qrels[j]) for j in qq])\n",
             sol="idf_c = np.log(N / df)\nW = np.where(TF > 0, 1 + np.log(np.maximum(TF, 1)), 0) * idf_c\nW = W / np.linalg.norm(W, axis=1, keepdims=True)\ndef tfidf(q):\n    v = np.zeros(len(voc))\n    for w in q.split():\n        v[col[w]] += 1\n    return W @ (np.where(v > 0, 1 + np.log(np.maximum(v, 1)), 0) * idf_c)\n"
                 "def ndcg10(s, r):\n    o = np.argsort(-s, kind='stable')[:10]\n    dcg = ((2.0 ** r[o] - 1) / np.log2(np.arange(2, 12))).sum()\n    ideal = np.sort(r)[::-1][:10]\n    idcg = ((2.0 ** ideal - 1) / np.log2(np.arange(2, 12))).sum()\n    return dcg / idcg\ndef evaluar(fn, qq):\n    return np.mean([ndcg10(fn(consultas[j][1]), qrels[j]) for j in qq])\n",
             fin='resultado = [evaluar(tfidf, q_va), evaluar(bm25, q_va)]', pista='dcg = ((2.0**r[o] − 1)/np.log2(np.arange(2, 12))).sum(); idcg igual con ideal.', orden=True),
        dict(texto='<p>Ajusta BM25 en validación: prueba ' + f(r'k_1\in\{0{,}5;\ 1{,}2;\ 2\}') + ' y ' + f(r'b\in\{0;\ 0{,}25;\ 0{,}5;\ 0{,}75;\ 1\}') + '. Guarda ' + c('[k1, b, ndcg]') + ' de la mejor combinación.</p>',
             ini="grilla = {}\nfor k1 in [0.5, 1.2, 2.0]:\n    for b in [0, 0.25, 0.5, 0.75, 1]:\n        grilla[(k1, b)] = ...\nmejor = max(grilla, key=grilla.get)\n",
             sol="grilla = {}\nfor k1 in [0.5, 1.2, 2.0]:\n    for b in [0, 0.25, 0.5, 0.75, 1]:\n        grilla[(k1, b)] = evaluar(lambda q: bm25(q, k1, b), q_va)\nmejor = max(grilla, key=grilla.get)\n",
             fin='resultado = [*mejor, grilla[mejor]]', pista='evaluar(lambda q: bm25(q, k1, b), q_va).', orden=True),
        dict(texto='<p>Mira la grilla: con ' + f('b=0') + ' el nDCG cae a cerca de 0,52 sea cual sea ' + f('k_1') + '; la normalización por largo es lo que más importa en esta colección, porque los documentos largos acumulan palabras del tema secundario. '
                   'Ahora, <b>una sola vez</b>, mide en las 20 consultas de prueba TF-IDF, BM25 por defecto y BM25 ajustado. Guarda la lista de los tres nDCG.</p>',
             ini='informe = ...\n', sol='informe = [evaluar(tfidf, q_te), evaluar(bm25, q_te), evaluar(lambda q: bm25(q, *mejor), q_te)]\n',
             fin='resultado = informe', pista='evaluar(tfidf, q_te), evaluar(bm25, q_te) y evaluar(lambda q: bm25(q, *mejor), q_te).', orden=True),
        dict(texto='<p>¿Es real la diferencia entre BM25 ajustado y TF-IDF en prueba? Haz una prueba de permutación pareada con 10.000 cambios de signo (' + c('np.random.default_rng(1)') + ') sobre las diferencias de nDCG por consulta. Guarda ' + c('[diferencia_media, valor_p]') + '.</p>',
             ini="delta = np.array([ndcg10(bm25(consultas[j][1], *mejor), qrels[j]) - ndcg10(tfidf(consultas[j][1]), qrels[j]) for j in q_te])\nsignos = np.random.default_rng(1).choice([-1, 1], size=(10_000, len(delta)))\nvalor_p = ...\n",
             sol="delta = np.array([ndcg10(bm25(consultas[j][1], *mejor), qrels[j]) - ndcg10(tfidf(consultas[j][1]), qrels[j]) for j in q_te])\nsignos = np.random.default_rng(1).choice([-1, 1], size=(10_000, len(delta)))\nvalor_p = np.mean(np.abs((signos * delta).mean(axis=1)) >= abs(delta.mean()))\n",
             fin='resultado = [delta.mean(), valor_p]', pista='np.mean(np.abs((signos * delta).mean(axis=1)) >= abs(delta.mean())).', orden=True),
    ]),
], lab=True, fin='BM25 ajustado le gana a TF-IDF por poco más de un punto de nDCG en prueba, con un valor p cerca de 0,35: con 20 consultas no se distingue del ruido. '
                 'Lo que sí quedó claro es que sin normalizar por largo (b = 0) el buscador empeora mucho; TF-IDF con coseno ya normaliza por largo, y por eso compite. '
                 'Un informe honesto diría eso, no "BM25 es mejor". Para separar los sistemas harían falta más consultas, o señales nuevas (semánticas o aprendidas) que cambien el orden de verdad.')

S.lecciones += [l_bool, l_vec, l_bm25, l_met, l_comp, l_ann, l_sem, l_desc, l_ltr, l_ctrl, lab]
S.subtitulo = 'Índices, BM25, evaluación, compresión, vecinos aproximados, búsqueda semántica, multimedia y ranking aprendido'
SECCION = S.ordenar()
