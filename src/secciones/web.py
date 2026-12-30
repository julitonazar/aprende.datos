"""Web de datos y grafos: recolección, SPARQL, RDFS/OWL, grafos de conocimiento, PageRank, redes, comunidades y difusión."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('web')
for _l in S.lecciones:              # validar con formas es un tema intermedio: va después de la inferencia
    if _l.id == 'shapes':
        _l.nivel = 'Intermedio'

T = "t = pd.read_csv('tripletas.csv')\n"
# grafo no dirigido de conoceA con los 60 clientes (algunos quedan aislados)
RED = T + """import networkx as nx
k = t[t.predicado == 'conoceA']
G = nx.Graph()
G.add_nodes_from(t[(t.predicado == 'tipo') & (t.objeto == 'Cliente')].sujeto)
G.add_edges_from(zip(k.sujeto, k.objeto))
"""
GIG = RED + "H = G.subgraph(max(nx.connected_components(G), key=len)).copy()   # componente gigante\n"

# ============================================================ recolección
l_rec = Lec('recoleccion', 'Recolectar datos de la web: HTTP, APIs, robots.txt y ética',
            'Peticiones y códigos de estado, paginación por cursor, reintentos con espera exponencial y qué está permitido', 'Básico', [
    ideas('Casi todo dato de la web llega por <b>HTTP</b>: una petición (método, dirección, cabeceras) y una respuesta (código de estado, cabeceras, cuerpo).',
          'Si existe una <b>API</b>, úsala antes que leer el HTML: es más estable, más liviana para el servidor y suele tener términos de uso claros.',
          'Recolectar bien es recolectar con permiso y con cuidado: respeta robots.txt y los términos del sitio, limita la velocidad, identifícate y no guardes datos personales que no necesitas.'),
    '<h3>Peticiones y respuestas</h3><p>Una petición <code>GET https://api.ejemplo.cl/productos?pagina=2</code> pide un recurso; '
    '<code>POST</code> envía datos. La respuesta trae un <b>código de estado</b> que conviene revisar siempre antes de leer el cuerpo:</p>'
    + tabla(['código', 'significa', 'qué hacer'], [
        ['200', 'éxito', 'leer el cuerpo'], ['301 / 302', 'el recurso se movió', 'seguir la nueva dirección (las bibliotecas lo hacen solas)'],
        ['304', 'no cambió desde tu última copia', 'usar la copia guardada'], ['400', 'petición mal formada', 'revisar parámetros; reintentar no sirve'],
        ['401 / 403', 'sin autenticación / sin permiso', 'no insistir: no tienes acceso'], ['404', 'no existe', 'registrar y seguir'],
        ['429', 'demasiadas peticiones', 'esperar (mira la cabecera Retry-After) y reintentar más lento'],
        ['500 / 503', 'error o sobrecarga del servidor', 'reintentar con espera creciente']])
    + '<p>Los códigos 4xx son errores tuyos y los 5xx del servidor: solo tiene sentido reintentar un 429 o un 5xx. '
      'Las credenciales (claves de API, tokens) van en cabeceras y en variables de entorno, <b>nunca</b> escritas en el código que subes a GitHub.</p>'
    + '<h3>Paginación</h3><p>Una API no entrega un millón de filas de una vez. Hay dos estilos: por <b>desplazamiento</b> '
      '(<code>?offset=200&amp;limit=100</code>) y por <b>cursor</b>, donde cada respuesta trae un token opaco para pedir la página siguiente. '
      'El cursor es más robusto: si alguien inserta un registro mientras recorres, con desplazamiento puedes saltarte o repetir filas, porque todas se corren un lugar.</p>'
    + formula('Espera exponencial con tope', r'w_k = \min\big(w_{\max},\ b\cdot 2^{k}\big),\qquad k=0,1,2,\dots',
              'Tras el fallo número k se espera w_k segundos. En la práctica se multiplica por un número al azar entre 0 y 1 (jitter) para que muchos clientes no reintenten todos a la vez.')
    + deriv('Cuánto se espera en total sin tope', '<p>Si el tope no se alcanza, tras ' + f('K') + ' fallos seguidos la espera total es una suma geométrica:</p>'
        + F(r'\sum_{k=0}^{K-1} b\,2^k = b\,\frac{2^K-1}{2-1} = b\,(2^K-1).')
        + '<p>Con ' + f('b=0{,}5') + ' s y ' + f('K=6') + ' fallos, son ' + f(r'0{,}5\cdot 63 = 31{,}5') + ' s. La espera crece rápido, por eso se pone un tope y un número máximo de reintentos. '
          'Con jitter uniforme en ' + f('[0,1]') + ' la espera esperada es la mitad de esa cifra.</p>')
    + '<h3>Leer HTML</h3><p>Cuando no hay API, se descarga la página y se recorre su árbol (DOM) con un analizador como '
      '<code>html.parser</code> de la biblioteca estándar o BeautifulSoup. Es frágil: cualquier rediseño del sitio rompe tu código. '
      'Si el contenido aparece solo después de ejecutar JavaScript, a veces la página lo trae de una API interna que conviene revisar antes de pensar en un navegador automatizado.</p>'
    + '<h3>robots.txt y lo que está permitido</h3><p>El archivo <code>/robots.txt</code> de un sitio dice qué rutas no quiere que recorran los robots. '
      'Se estandarizó como el <i>Robots Exclusion Protocol</i> en el RFC 9309 (2022). Cada grupo empieza con <code>User-agent</code> y trae reglas '
      '<code>Allow</code> y <code>Disallow</code> con prefijos de ruta. Entre todas las reglas que calzan con una ruta, <b>gana la más larga</b> (la más específica); '
      'si empatan un Allow y un Disallow del mismo largo, gana Allow. Si ninguna calza, la ruta está permitida.</p>'
    + ojo('robots.txt no es una barrera técnica ni un permiso legal: es una petición del sitio. Que una ruta esté permitida no te autoriza a copiar todo su contenido; '
          'mira además los términos de uso, los derechos de autor y si hay datos personales. En Chile los datos personales están protegidos por ley '
          '(la Ley 19.628 y la Ley 21.719 de 2024, que la reforma): juntar perfiles de personas desde la web para otro fin sin una base legal es un problema aunque la página sea pública. '
          'Y no todas las bibliotecas aplican igual la regla de la coincidencia más larga: si el robots.txt es complejo, pruébalo con ejemplos.')
    + receta('Recolectar con buenas prácticas', [
        'Busca primero una API o un archivo de datos abiertos del mismo sitio.',
        'Lee robots.txt y los términos de uso; si hay datos personales, pregúntate si los necesitas y para qué.',
        'Identifícate con un <code>User-Agent</code> que diga quién eres y cómo contactarte, y limita la velocidad (por ejemplo, una petición por segundo).',
        'Guarda la respuesta cruda con la fecha antes de transformarla, y usa caché para no pedir dos veces lo mismo.',
        'Maneja errores: reintenta solo 429 y 5xx, con espera exponencial y un máximo de intentos.']),
    demo("""from html.parser import HTMLParser
pagina = '''<table id="comunas"><tr><th>comuna</th><th>region</th></tr>
<tr><td>Peñalolén</td><td>Metropolitana</td></tr><tr><td>Temuco</td><td>La Araucanía</td></tr></table>'''
class Celdas(HTMLParser):
    def __init__(self):
        super().__init__(); self.filas, self.dentro = [], False
    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.filas.append([])
        if tag in ('td', 'th'): self.dentro = True
    def handle_endtag(self, tag):
        if tag in ('td', 'th'): self.dentro = False
    def handle_data(self, data):
        if self.dentro: self.filas[-1].append(data.strip())
p = Celdas(); p.feed(pagina)
print(pd.DataFrame(p.filas[1:], columns=p.filas[0]))""", 'Un analizador de HTML de la biblioteca estándar, recorriendo una tabla. Cambia la página y mira qué pasa.'),
    Ej('<p>Implementa la regla del RFC 9309: entre las reglas cuyo prefijo calza con la ruta gana la más larga, y en un empate gana Allow; si ninguna calza, la ruta está permitida. '
       'Guarda en ' + c('resultado') + ' la lista de booleanos (permitido o no) para las rutas de ' + c('rutas') + ', en ese orden.</p>',
       """reglas = [('Disallow', '/tienda/'), ('Allow', '/tienda/catalogo/'), ('Disallow', '/tienda/catalogo/ofertas'),
          ('Disallow', '/buscar'), ('Allow', '/buscar')]
rutas = ['/tienda/catalogo/libros', '/tienda/carro', '/tienda/catalogo/ofertas-2027', '/buscar?q=lapiz', '/contacto']
def permitido(ruta):
    calzan = [(len(p), tipo == 'Allow') for tipo, p in reglas if ruta.startswith(p)]
    if not calzan:
        return True
    return ...
resultado = [permitido(r) for r in rutas]""",
       """reglas = [('Disallow', '/tienda/'), ('Allow', '/tienda/catalogo/'), ('Disallow', '/tienda/catalogo/ofertas'),
          ('Disallow', '/buscar'), ('Allow', '/buscar')]
rutas = ['/tienda/catalogo/libros', '/tienda/carro', '/tienda/catalogo/ofertas-2027', '/buscar?q=lapiz', '/contacto']
def permitido(ruta):
    calzan = [(len(p), tipo == 'Allow') for tipo, p in reglas if ruta.startswith(p)]
    if not calzan:
        return True
    return max(calzan)[1]
resultado = [permitido(r) for r in rutas]""",
       'Las tuplas (largo, es_allow) se comparan primero por largo y, si empatan, True > False: max(calzan)[1] hace justo la regla.', orden=True),
    Ej('<p>La función ' + c('api(cursor)') + ' simula una API paginada por cursor sobre el catálogo: devuelve un diccionario con ' + c("'datos'") + ' (hasta 4 productos) y '
       + c("'siguiente'") + ' (el cursor de la página siguiente, o ' + c('None') + ' al final). Recorre todas las páginas partiendo de ' + c('cursor = None') + ' y guarda '
       + c('[número de productos, número de páginas pedidas, suma de los precios]') + '.</p>',
       """import json
_cat = json.load(open('catalogo.json'))['productos']
def api(cursor):
    i = 0 if cursor is None else int(cursor[2:])
    sig = None if i + 4 >= len(_cat) else 'c-' + str(i + 4)
    return {'datos': _cat[i:i + 4], 'siguiente': sig}
productos, paginas, cursor = [], 0, None
for _ in range(1000):                    # tope de seguridad: nunca un ciclo sin fin
    r = ...
    paginas += 1
    productos += r['datos']
    cursor = ...
    if cursor is None:
        break
resultado = [len(productos), paginas, sum(p['precio']['monto'] for p in productos)]""",
       """import json
_cat = json.load(open('catalogo.json'))['productos']
def api(cursor):
    i = 0 if cursor is None else int(cursor[2:])
    sig = None if i + 4 >= len(_cat) else 'c-' + str(i + 4)
    return {'datos': _cat[i:i + 4], 'siguiente': sig}
productos, paginas, cursor = [], 0, None
for _ in range(1000):                    # tope de seguridad: nunca un ciclo sin fin
    r = api(cursor)
    paginas += 1
    productos += r['datos']
    cursor = r['siguiente']
    if cursor is None:
        break
resultado = [len(productos), paginas, sum(p['precio']['monto'] for p in productos)]""",
       'r = api(cursor) y cursor = r["siguiente"].', orden=True),
    Ej('<p>Un recolector reintenta tras cada respuesta 429 con espera ' + f(r'w_k=\min(8,\ 0{,}5\cdot2^k)') + ' segundos (sin jitter), donde ' + f('k') + ' cuenta los fallos seguidos desde 0. '
       'Guarda la lista de las esperas para 7 fallos seguidos y, al final, su suma.</p>',
       "b, tope = 0.5, 8\nesperas = ...\nresultado = esperas + [sum(esperas)]",
       "b, tope = 0.5, 8\nesperas = [min(tope, b * 2 ** k) for k in range(7)]\nresultado = esperas + [sum(esperas)]",
       'min(tope, b * 2 ** k) para k = 0, …, 6.', orden=True),
    propuestos([
        ('Una API pagina por desplazamiento de a 100 filas. Vas en ' + c('offset=300') + ' cuando alguien inserta 5 registros nuevos al principio. ¿Qué pasa con tu recorrido? ¿Y si borran 5?',
         'Con 5 insertados, todo se corre 5 lugares hacia atrás: las filas 296–300 que ya leíste reaparecen al comienzo de la página siguiente (duplicados). '
         'Con 5 borrados se corren hacia adelante y te saltas 5 filas que nunca verás. Un cursor apunta a una posición en los datos (por ejemplo, "después del id 8123") y no sufre esto.'),
        ('Con espera ' + f(r'w_k = b\,2^k') + ' y jitter ' + f(r'U\sim\mathrm{Unif}(0,1)') + ' multiplicativo e independiente, ¿cuál es la espera total esperada tras ' + f('K') + ' fallos? ¿Y su varianza?',
         'Por linealidad, ' + f(r'\mathbb E\sum U_k b 2^k = \tfrac12 b(2^K-1)') + '. Por independencia, ' + f(r'\mathrm{Var} = \sum b^2 4^k\,\mathrm{Var}(U) = \frac{b^2}{12}\cdot\frac{4^K-1}{3}') + '.'),
        ('Te piden juntar los comentarios públicos de un foro de salud para estudiar qué se pregunta. Enumera tres riesgos y cómo los mitigarías.',
         'Datos sensibles de personas identificables (salud): minimizar, seudonimizar y no guardar nombres de usuario; términos del sitio que pueden prohibirlo: revisarlos y pedir permiso; '
         'carga sobre un sitio chico: limitar velocidad y usar caché. Además, publicar solo resultados agregados y pasar el proyecto por un comité de ética si es investigación.'),
    ]),
    check([
        ('¿Qué códigos de estado vale la pena reintentar?', 'El 429 y los 5xx: el problema es temporal. Un 4xx distinto de 429 se repetirá igual.'),
        ('¿Por qué la paginación por cursor es más robusta?', 'Porque marca una posición en los datos y no un número de fila, así que inserciones o borrados no producen saltos ni duplicados.'),
        ('Si robots.txt permite una ruta, ¿puedes usar sus datos para lo que quieras?', 'No: robots.txt es una petición sobre qué recorrer; los términos de uso, los derechos y la ley de datos personales siguen aplicando.'),
    ]),
])

# ============================================================ SPARQL a fondo
PAT = T + """def patron(pred, s, o):
    # las tripletas (?s pred ?o) como tabla de dos columnas con nombres de variable
    return t[t.predicado == pred][['sujeto', 'objeto']].rename(columns={'sujeto': s, 'objeto': o})
"""
l_sq = Lec('sparql-avanzado', 'SPARQL a fondo: OPTIONAL, UNION, agregación y caminos',
           'El álgebra de mapeos, por qué OPTIONAL es un LEFT JOIN, GROUP BY y caminos de propiedades', 'Intermedio', [
    ideas('La respuesta a un patrón SPARQL es un conjunto de <b>mapeos</b>: asignaciones de valores a variables. Las consultas se arman con cuatro operaciones sobre esos conjuntos: unión de patrones (join), UNION, OPTIONAL y FILTER.',
          '<b>OPTIONAL</b> es un LEFT JOIN: conserva las soluciones de la izquierda aunque no calcen con la derecha, dejando variables sin valor.',
          'Los <b>caminos de propiedades</b> (' + c(':conoceA+') + ', ' + c(':p/:q') + ', ' + c('^:p') + ') piden alcanzabilidad: se resuelven con un punto fijo, como un cierre transitivo.'),
    '<h3>La semántica en una página</h3><p>Un <b>mapeo</b> ' + f(r'\mu') + ' es una función parcial de variables a términos, por ejemplo ' + f(r'\mu=\{?c\mapsto \texttt{cli1},\ ?x\mapsto\texttt{Santiago}\}') + '. '
    'Dos mapeos son <b>compatibles</b> si coinciden en las variables que comparten. Para conjuntos de mapeos ' + f(r'\Omega_1,\Omega_2') + ':</p>'
    + F(r'\Omega_1\bowtie\Omega_2=\{\mu_1\cup\mu_2 : \mu_1\in\Omega_1,\ \mu_2\in\Omega_2 \text{ compatibles}\},\qquad \Omega_1\cup\Omega_2,')
    + F(r'\Omega_1 \setminus \Omega_2 = \{\mu_1\in\Omega_1:\ \text{no es compatible con ningún } \mu_2\in\Omega_2\},\qquad \Omega_1 \mathbin{\text{OPT}} \Omega_2 = (\Omega_1\bowtie\Omega_2)\cup(\Omega_1\setminus\Omega_2).')
    + '<p>La última es OPTIONAL (un <i>left outer join</i>, que en bases de datos se dibuja ⟕). Esta formalización es de Pérez, Arenas y Gutiérrez (2006, en ACM TODS en 2009), un trabajo hecho en Chile que influyó en la semántica del estándar del W3C. '
      'Ahí también se probó que evaluar consultas con OPTIONAL es PSPACE-completo en complejidad combinada: OPTIONAL anidado es caro, y por eso los motores lo optimizan con cuidado.</p>'
    + tabla(['SPARQL', 'álgebra', 'pandas'], [
        ['patrón ' + c('{ ?a :p ?b . ?b :q ?c }'), f(r'\bowtie'), c("merge(..., on='b')")],
        [c('OPTIONAL { ... }'), f(r'\mathbin{\text{OPT}}'), c("merge(..., how='left')")],
        [c('{ ... } UNION { ... }'), f(r'\cup'), c('pd.concat([...])')],
        [c('FILTER (?precio > 20000)'), 'selección', c("df[df.precio > 20000]")],
        [c('GROUP BY ?r ... COUNT(?c)'), 'agregación', c("groupby('r')['c'].count()")],
        [c('?x :conoceA+ ?y'), 'cierre transitivo', 'iterar merges hasta que no aparezca nada nuevo']])
    + '<h3>Detalles que cambian la respuesta</h3><ul><li>SPARQL trabaja con <b>multiconjuntos</b>: una solución puede repetirse. ' + c('DISTINCT') + ' las deja únicas, igual que ' + c('drop_duplicates()') + '.</li>'
      '<li>' + c('COUNT(?c)') + ' cuenta solo los valores definidos de ' + c('?c') + '; ' + c('COUNT(*)') + ' cuenta filas. Tras un OPTIONAL dan distinto.</li>'
      '<li>Un ' + c('FILTER') + ' dentro del OPTIONAL filtra lo opcional; afuera, filtra el resultado completo y puede borrar las filas que el OPTIONAL quería conservar.</li>'
      '<li>Los caminos ' + c('+') + ' y ' + c('*') + ' responden "¿existe algún camino?", no "¿cuántos caminos hay?". Un borrador de SPARQL 1.1 los contaba, y Arenas, Conca y Pérez (2012) mostraron que ese conteo crece de forma explosiva incluso en grafos chicos; el estándar final pasó a la semántica de existencia.</li></ul>'
    + ojo('Una consulta sin OPTIONAL "pierde" en silencio las entidades a las que les falta un dato. Si preguntas "clientes por región" con un join simple, las regiones sin clientes ni aparecen. '
          'Antes de reportar un conteo, pregúntate si los ceros deberían estar.'),
    Ej('<p>Resuelve, para cada región (' + c('?r :tipo :Region') + '), cuántos clientes viven en alguna comuna de esa región, <b>incluyendo las regiones con cero</b>:</p>'
       + pre("SELECT ?r (COUNT(?c) AS ?n) WHERE {\n  ?r :tipo :Region .\n  OPTIONAL { ?c :viveEn ?comuna . ?comuna :enRegion ?r }\n} GROUP BY ?r")
       + '<p>Guarda en ' + c('resultado') + ' la Series con índice ' + c('r') + ' y el conteo.</p>',
       PAT + """regiones = t[(t.predicado == 'tipo') & (t.objeto == 'Region')][['sujeto']].rename(columns={'sujeto': 'r'})
opcional = patron('viveEn', 'c', 'comuna').merge(patron('enRegion', 'comuna', 'r'), on='comuna')
resultado = ...""",
       PAT + """regiones = t[(t.predicado == 'tipo') & (t.objeto == 'Region')][['sujeto']].rename(columns={'sujeto': 'r'})
opcional = patron('viveEn', 'c', 'comuna').merge(patron('enRegion', 'comuna', 'r'), on='comuna')
resultado = regiones.merge(opcional, on='r', how='left').groupby('r')['c'].count()""",
       "regiones.merge(opcional, on='r', how='left') y luego groupby('r')['c'].count(): count ignora los valores faltantes, como COUNT(?c).", pkgs=''),
    '<p>Antofagasta y Coquimbo quedan con 0: con un join simple habrían desaparecido de la tabla.</p>',
    Ej('<p>Agregación con filtro sobre grupos. Por categoría de producto (' + c('?p :tipo ?cat') + ' con ' + c('?cat') + ' que empieza por ' + c('Cat_') + '), calcula el ingreso total de las compras '
       '(cada tripleta ' + c(':compro') + ' es una unidad al precio del producto) y quédate con las categorías de más de 1.500.000 pesos (' + c('HAVING') + '). '
       'Guarda la Series de ingresos con índice ' + c('cat') + ', de mayor a menor.</p>',
       PAT + """cat = t[(t.predicado == 'tipo') & t.objeto.str.startswith('Cat_')][['sujeto', 'objeto']].rename(columns={'sujeto': 'p', 'objeto': 'cat'})
precio = patron('precio', 'p', 'precio')
precio['precio'] = precio['precio'].astype(int)     # en RDF los literales llegan como texto
compras = patron('compro', 'c', 'p').merge(cat, on='p').merge(precio, on='p')
ingreso = ...
resultado = ...""",
       PAT + """cat = t[(t.predicado == 'tipo') & t.objeto.str.startswith('Cat_')][['sujeto', 'objeto']].rename(columns={'sujeto': 'p', 'objeto': 'cat'})
precio = patron('precio', 'p', 'precio')
precio['precio'] = precio['precio'].astype(int)     # en RDF los literales llegan como texto
compras = patron('compro', 'c', 'p').merge(cat, on='p').merge(precio, on='p')
ingreso = compras.groupby('cat')['precio'].sum()
resultado = ingreso[ingreso > 1_500_000].sort_values(ascending=False)""",
       'groupby("cat")["precio"].sum(), filtra con > 1_500_000 y ordena con sort_values(ascending=False).', orden=True),
    Ej('<p>Camino de propiedades: ¿a cuántos clientes llega ' + c('cli1') + ' siguiendo una o más flechas ' + c(':conoceA') + ' (en su dirección)? Es la consulta '
       + c('SELECT DISTINCT ?y WHERE { :cli1 :conoceA+ ?y }') + '. Resuélvela con un punto fijo: parte de la frontera ' + c("{'cli1'}") + ', agrega los vecinos nuevos y sigue mientras aparezcan. '
       'Guarda ' + c('[número de clientes alcanzados, si cli1 está entre ellos]') + '.</p>',
       PAT + """flechas = patron('conoceA', 'a', 'b')
alcanzados, frontera = set(), {'cli1'}
for _ in range(100):                    # a lo más 100 vueltas: nunca un ciclo sin fin
    nuevos = ...
    if not nuevos:
        break
    alcanzados |= nuevos
    frontera = nuevos
resultado = [len(alcanzados), 'cli1' in alcanzados]""",
       PAT + """flechas = patron('conoceA', 'a', 'b')
alcanzados, frontera = set(), {'cli1'}
for _ in range(100):                    # a lo más 100 vueltas: nunca un ciclo sin fin
    nuevos = set(flechas[flechas.a.isin(frontera)].b) - alcanzados
    if not nuevos:
        break
    alcanzados |= nuevos
    frontera = nuevos
resultado = [len(alcanzados), 'cli1' in alcanzados]""",
       'nuevos = destinos de las flechas que salen de la frontera, menos los ya alcanzados.', orden=True),
    propuestos([
        ('Con ' + f(r'\Omega_1=\{\{?a\mapsto1,?b\mapsto2\},\{?a\mapsto3\}\}') + ' y ' + f(r'\Omega_2=\{\{?b\mapsto2,?c\mapsto5\},\{?a\mapsto 4,?c\mapsto 6\}\}') + ', calcula ' + f(r'\Omega_1\bowtie\Omega_2') + ' y ' + f(r'\Omega_1 \mathbin{\text{OPT}} \Omega_2') + '.',
         'El primer mapeo de ' + f(r'\Omega_1') + ' es compatible con ' + f(r'\{?b\mapsto2,?c\mapsto5\}') + ' (comparten ' + f('?b=2') + ') y no con el segundo (' + f('?a') + ' difiere). '
         'El mapeo ' + f(r'\{?a\mapsto3\}') + ' es compatible con ' + f(r'\{?b\mapsto2,?c\mapsto5\}') + ' (no comparten variables) y no con ' + f(r'\{?a\mapsto4,\dots\}') + '. '
         'Join: ' + f(r'\{\{?a\mapsto1,?b\mapsto2,?c\mapsto5\},\{?a\mapsto3,?b\mapsto2,?c\mapsto5\}\}') + '. Como ambos mapeos de ' + f(r'\Omega_1') + ' calzan con alguno, la diferencia es vacía y el OPTIONAL da lo mismo que el join.'),
        ('Explica por qué estas dos consultas pueden dar resultados distintos: (a) ' + c('?c :tipo :Cliente OPTIONAL { ?c :compro ?p FILTER(?p = :prod1) }') + ' y (b) ' + c('?c :tipo :Cliente OPTIONAL { ?c :compro ?p } FILTER(?p = :prod1)') + '.',
         'En (a) todo cliente aparece; ' + c('?p') + ' queda con valor solo si compró prod1. En (b) primero se juntan todas las compras y después el filtro elimina toda fila con ' + c('?p') + ' distinto de prod1 o sin valor (el filtro sobre una variable sin valor es error, que cuenta como falso): quedan solo los clientes que compraron prod1. (b) equivale a un join, no a un OPTIONAL.'),
        ('Muestra que ' + c(':conoceA+') + ' se puede calcular en a lo más ' + f('n') + ' vueltas de "agregar vecinos de la frontera", con ' + f('n') + ' el número de nodos.',
         'Cada vuelta agrega al menos un nodo nuevo o se detiene. Como hay ' + f('n') + ' nodos, no puede haber más de ' + f('n') + ' vueltas con algo nuevo. La vuelta ' + f('k') + ' descubre justo los nodos a distancia ' + f('k') + ': es una búsqueda en anchura.'),
    ]),
    check([
        ('¿Qué operación del álgebra corresponde a OPTIONAL?', 'El left outer join: el join más las soluciones de la izquierda que no son compatibles con ninguna de la derecha.'),
        ('¿Por qué COUNT(?c) y COUNT(*) difieren después de un OPTIONAL?', 'Porque COUNT(?c) no cuenta las filas donde ?c quedó sin valor.'),
        ('¿Qué pregunta responde :conoceA+?', 'Si existe un camino de una o más flechas conoceA; no cuenta caminos.'),
    ]),
])

# ============================================================ RDFS y OWL
CIERRE = T + """tri = set(map(tuple, t[['sujeto', 'predicado', 'objeto']].to_numpy()))
esquema = {('compro', 'dominio', 'Cliente'), ('compro', 'rango', 'Producto'), ('viveEn', 'rango', 'Comuna'),
           ('enRegion', 'dominio', 'Comuna'), ('enRegion', 'rango', 'Region'), ('Pais', 'subClaseDe', 'Lugar')}
tri |= esquema
n0 = len(tri)
"""
l_owl = Lec('rdfs-owl', 'RDFS y OWL: reglas de inferencia, punto fijo y mundo abierto',
            'Dominio, rango y subclases como reglas, materializar el cierre, sameAs y la suposición de mundo abierto', 'Intermedio', [
    ideas('La semántica de RDFS se puede escribir como <b>reglas</b> "si estas tripletas están, agrega esta otra". Aplicarlas hasta que no aparezca nada nuevo es calcular el <b>cierre</b>.',
          '<b>Dominio y rango no son restricciones</b>: no detectan errores, deducen tipos. Para validar se usan formas (SHACL).',
          'La web semántica supone <b>mundo abierto</b>: que algo no esté escrito no significa que sea falso. Y no supone nombres únicos: dos identificadores pueden ser la misma cosa (' + c('owl:sameAs') + ').'),
    '<h3>Las reglas de RDFS</h3><p>La especificación de RDF 1.1 numera las reglas de implicación de RDFS. Las que más se usan:</p>'
    + tabla(['regla', 'si', 'entonces'], [
        ['rdfs2 (dominio)', f(r'(p,\ \text{dominio},\ C),\ (s,\ p,\ o)'), f(r'(s,\ \text{tipo},\ C)')],
        ['rdfs3 (rango)', f(r'(p,\ \text{rango},\ C),\ (s,\ p,\ o)'), f(r'(o,\ \text{tipo},\ C)')],
        ['rdfs5', f(r'(p,\ \text{subProp},\ q),\ (q,\ \text{subProp},\ r)'), f(r'(p,\ \text{subProp},\ r)')],
        ['rdfs7', f(r'(p,\ \text{subProp},\ q),\ (s,\ p,\ o)'), f(r'(s,\ q,\ o)')],
        ['rdfs9', f(r'(A,\ \text{subClase},\ B),\ (x,\ \text{tipo},\ A)'), f(r'(x,\ \text{tipo},\ B)')],
        ['rdfs11', f(r'(A,\ \text{subClase},\ B),\ (B,\ \text{subClase},\ C)'), f(r'(A,\ \text{subClase},\ C)')]])
    + deriv('Por qué el cierre existe, es único y se alcanza en tiempo polinomial', '<p>Sea ' + f(r'T(D)') + ' el conjunto ' + f('D') + ' más todo lo que las reglas deducen de ' + f('D') + ' en una pasada. '
        'Las reglas son <b>monótonas</b>: si ' + f(r'D\subseteq D^\prime') + ' entonces ' + f(r"T(D)\subseteq T(D^\prime)") + ' (agregar tripletas nunca impide una deducción). La sucesión</p>'
        + F(r'D_0 = D,\qquad D_{k+1} = T(D_k),\qquad D_0\subseteq D_1\subseteq D_2\subseteq\cdots')
        + '<p>es creciente. Las reglas no inventan términos nuevos: solo combinan los ' + f('N') + ' términos que ya existen, así que hay a lo más ' + f('N^3') + ' tripletas posibles. '
          'Una sucesión creciente dentro de un conjunto finito se estabiliza en a lo más ' + f('N^3') + ' pasos, en un ' + f('D^*') + ' con ' + f('T(D^*)=D^*') + ': un punto fijo. '
          'Es el <b>menor</b> punto fijo que contiene a ' + f('D') + ': si ' + f('E') + ' contiene a ' + f('D') + ' y es cerrado, por inducción cada ' + f(r'D_k\subseteq E') + '. Ese es el cierre.</p>')
    + '<p>Hay dos estrategias. <b>Materializar</b> (encadenamiento hacia adelante) calcula el cierre una vez y lo guarda: las consultas son rápidas, pero cada cambio obliga a recalcular. '
      '<b>Reescribir</b> (hacia atrás) aplica las reglas al consultar: no ocupa espacio extra, pero cada consulta es más cara.</p>'
    + '<h3>OWL: un vocabulario más expresivo</h3><p>OWL agrega, entre otras cosas, propiedades inversas (' + c('owl:inverseOf') + '), simétricas, transitivas y funcionales, '
      'clases disjuntas, restricciones de cardinalidad e igualdad entre individuos (' + c('owl:sameAs') + '). Su base son las lógicas descriptivas: razonar con OWL 2 DL completo es decidible, pero muy caro, '
      'así que OWL 2 define perfiles más simples: EL (ontologías grandes de biomedicina), QL (para reescribir consultas a SQL) y RL (implementable con reglas como las de arriba).</p>'
    + '<h3>Mundo abierto y nombres no únicos</h3><p>En una base SQL, si un cliente no tiene una fila en compras, no compró: es la <b>suposición de mundo cerrado</b>. '
      'En RDF la ausencia de una tripleta solo dice que <i>no sabemos</i>. Eso cambia el razonamiento con OWL: si ' + c('viveEn') + ' es funcional (un valor por sujeto) y un cliente tiene dos comunas, '
      'OWL no reporta un error: deduce que las dos comunas son el mismo individuo. Del mismo modo, si ' + c('rut') + ' es <b>inversamente funcional</b> (un valor identifica a un solo sujeto), '
      'dos registros con el mismo RUT son la misma persona: así se enlazan fuentes distintas.</p>'
    + ojo('Error típico: declarar ' + c('compro rdfs:domain Cliente') + ' "para que solo los clientes puedan comprar". Si por error aparece ' + c('(prod3, compro, prod4)') + ', '
          'el razonador no protesta: deduce que prod3 es un Cliente. Las restricciones que deben cumplirse se escriben como formas SHACL (mira la lección de validación) o como clases disjuntas en OWL, que sí producen una contradicción.'),
    Ej('<p>Materializa el cierre del grafo de la tienda con un pequeño esquema (dominio y rango de ' + c('compro') + ', ' + c('viveEn') + ' y ' + c('enRegion') + ', y ' + c('Pais subClaseDe Lugar') + '). '
       'Ya están las reglas rdfs2, rdfs3 y rdfs11: escribe rdfs9 y repite hasta el punto fijo. Guarda ' + c('[n.º de individuos de tipo Producto, n.º de tipo Lugar, n.º de tripletas nuevas]') + '.</p>',
       CIERRE + """for vuelta in range(50):
    dom = {(p, C) for p, q, C in tri if q == 'dominio'}
    ran = {(p, C) for p, q, C in tri if q == 'rango'}
    sub = {(A, B) for A, q, B in tri if q == 'subClaseDe'}
    nuevas = {(s, 'tipo', C) for s, p, o in tri for (pd_, C) in dom if p == pd_}            # rdfs2
    nuevas |= {(o, 'tipo', C) for s, p, o in tri for (pr, C) in ran if p == pr}            # rdfs3
    nuevas |= {(A, 'subClaseDe', C) for (A, B) in sub for (B2, C) in sub if B == B2}      # rdfs11
    nuevas |= ...                                                                          # rdfs9
    if nuevas <= tri:
        break
    tri |= nuevas
tipos = pd.DataFrame([x for x in tri if x[1] == 'tipo'], columns=['s', 'p', 'o'])
resultado = [(tipos.o == 'Producto').sum(), (tipos.o == 'Lugar').sum(), len(tri) - n0]""",
       CIERRE + """for vuelta in range(50):
    dom = {(p, C) for p, q, C in tri if q == 'dominio'}
    ran = {(p, C) for p, q, C in tri if q == 'rango'}
    sub = {(A, B) for A, q, B in tri if q == 'subClaseDe'}
    nuevas = {(s, 'tipo', C) for s, p, o in tri for (pd_, C) in dom if p == pd_}            # rdfs2
    nuevas |= {(o, 'tipo', C) for s, p, o in tri for (pr, C) in ran if p == pr}            # rdfs3
    nuevas |= {(A, 'subClaseDe', C) for (A, B) in sub for (B2, C) in sub if B == B2}      # rdfs11
    nuevas |= {(x, 'tipo', B) for x, q, A in tri if q == 'tipo' for (A2, B) in sub if A == A2}   # rdfs9
    if nuevas <= tri:
        break
    tri |= nuevas
tipos = pd.DataFrame([x for x in tri if x[1] == 'tipo'], columns=['s', 'p', 'o'])
resultado = [(tipos.o == 'Producto').sum(), (tipos.o == 'Lugar').sum(), len(tri) - n0]""",
       'rdfs9: por cada (x, tipo, A) y cada (A, B) en sub, agrega (x, tipo, B).', orden=True),
    Ej('<p>Enlazar fuentes con una propiedad <b>inversamente funcional</b>. Dos sistemas describen personas con identificadores distintos; ' + c('rut') + ' y ' + c('correo') + ' son inversamente funcionales, '
       'así que dos sujetos que comparten un valor de cualquiera de ellas son el mismo individuo (y ' + c('sameAs') + ' es transitivo). '
       'Arma un grafo que una cada sujeto con los valores de sus propiedades identificadoras y cuenta sus componentes. Guarda ' + c('[n.º de individuos distintos, tamaño del grupo más grande]') + '.</p>',
       """import networkx as nx
datos = [('a:1', 'rut', '11.111.111-1'), ('a:1', 'nombre', 'C. Rojas'), ('a:2', 'rut', '22.222.222-2'),
         ('a:3', 'correo', 'mvega@correo.cl'), ('a:4', 'rut', '44.444.444-4'),
         ('b:7', 'rut', '11.111.111-1'), ('b:7', 'correo', 'crojas@correo.cl'), ('b:8', 'correo', 'mvega@correo.cl'),
         ('b:8', 'rut', '33.333.333-3'), ('b:9', 'nombre', 'P. Soto'),
         ('c:5', 'rut', '33.333.333-3'), ('c:6', 'correo', 'crojas@correo.cl'), ('c:6', 'nombre', 'Camila Rojas')]
identificadoras = {'rut', 'correo'}
sujetos = {s for s, p, o in datos}
G = nx.Graph()
G.add_nodes_from(sujetos)
G.add_edges_from(...)                   # une cada sujeto con ('valor', p, o) si p es identificadora
grupos = [comp & sujetos for comp in nx.connected_components(G)]
resultado = [len(grupos), max(len(g) for g in grupos)]""",
       """import networkx as nx
datos = [('a:1', 'rut', '11.111.111-1'), ('a:1', 'nombre', 'C. Rojas'), ('a:2', 'rut', '22.222.222-2'),
         ('a:3', 'correo', 'mvega@correo.cl'), ('a:4', 'rut', '44.444.444-4'),
         ('b:7', 'rut', '11.111.111-1'), ('b:7', 'correo', 'crojas@correo.cl'), ('b:8', 'correo', 'mvega@correo.cl'),
         ('b:8', 'rut', '33.333.333-3'), ('b:9', 'nombre', 'P. Soto'),
         ('c:5', 'rut', '33.333.333-3'), ('c:6', 'correo', 'crojas@correo.cl'), ('c:6', 'nombre', 'Camila Rojas')]
identificadoras = {'rut', 'correo'}
sujetos = {s for s, p, o in datos}
G = nx.Graph()
G.add_nodes_from(sujetos)
G.add_edges_from((s, ('valor', p, o)) for s, p, o in datos if p in identificadoras)
grupos = [comp & sujetos for comp in nx.connected_components(G)]
resultado = [len(grupos), max(len(g) for g in grupos)]""",
       'G.add_edges_from((s, ("valor", p, o)) for s, p, o in datos if p in identificadoras).', orden=True, pkgs='networkx'),
    '<p>a:1, b:7 y c:6 quedan en un mismo grupo aunque a:1 y c:6 no compartan nada directamente: a:1 comparte RUT con b:7, y b:7 comparte correo con c:6. Así trabaja la transitividad de ' + c('sameAs') + ', '
    'y también es su peligro: un solo valor mal ingresado (un correo compartido por una familia) puede fusionar a personas distintas.</p>',
    propuestos([
        ('Con ' + c('(Comuna subClaseDe Lugar)') + ', ' + c('(viveEn rango Comuna)') + ' y ' + c('(cli9 viveEn Ñuñoa)') + ', ¿qué tripletas deduce RDFS? ¿Qué pasa si además está ' + c('(cli9 viveEn Pedro)') + '?',
         'rdfs3: (Ñuñoa tipo Comuna); rdfs9: (Ñuñoa tipo Lugar). Con la segunda tripleta, también (Pedro tipo Comuna) y (Pedro tipo Lugar): RDFS no detecta el error, lo "explica" tipando a Pedro.'),
        ('Explica por qué un razonador con reglas monótonas no puede implementar "todo cliente que no tiene compras es inactivo".',
         'La regla necesita la ausencia de una tripleta. Si después aparece una compra, la conclusión se debería retirar: eso no es monótono. Con mundo abierto, además, no saber de una compra no implica que no exista. Se resuelve fuera de RDFS (una consulta con FILTER NOT EXISTS, o SHACL), asumiendo explícitamente mundo cerrado sobre esos datos.'),
        ('Un grafo tiene ' + f('N=1.000') + ' términos. Da una cota para el número de tripletas del cierre y para el número de pasadas. ¿Por qué en la práctica son muchas menos?',
         'A lo más ' + f(r'N^3=10^9') + ' tripletas y otras tantas pasadas, porque cada pasada útil agrega al menos una. En la práctica las reglas solo producen tripletas de tipo y de subclase (el predicado queda fijo y el objeto es una clase), así que el cierre es del orden de individuos × clases, y la profundidad de la jerarquía de clases acota las pasadas.'),
    ]),
    check([
        ('¿Qué hace la regla rdfs9?', 'Propaga el tipo hacia arriba: si x es de tipo A y A es subclase de B, x es de tipo B.'),
        ('¿Por qué el cierre se alcanza en un número finito de pasos?', 'Porque las reglas solo combinan términos existentes, la sucesión de conjuntos crece y está acotada por N³.'),
        ('¿Qué deduce OWL si una propiedad funcional tiene dos valores para un sujeto?', 'Que los dos valores son el mismo individuo (sameAs), no un error; sin nombres únicos, no hay contradicción.'),
    ]),
])

# ============================================================ completar grafos de conocimiento
KGSIN = """rng = np.random.default_rng(0)
n, R = 30, 3                                   # 30 entidades y 3 relaciones de un grafo sintético
E0, R0 = rng.normal(size=(n, 3)), rng.normal(size=(R, 3))
tri = []
for r in range(R):                             # la cola es la entidad más cercana a cabeza + relación
    for h in range(n):
        dist = np.linalg.norm(E0 - (E0[h] + R0[r]), axis=1); dist[h] = np.inf
        tri.append((h, r, int(np.argmin(dist))))
tri = np.array(tri)
perm = rng.permutation(len(tri))
prueba, entren = tri[perm[:15]], tri[perm[15:]]
E = rng.normal(scale=0.5, size=(n, 3)); Rv = rng.normal(scale=0.5, size=(R, 3))   # partida de TransE
gamma, eta = 1.0, 0.05
"""
KGEVAL = """conocidas = set(map(tuple, tri))
rangos = []
for h, r, cola in prueba:                      # escenario filtrado: no castiga otras colas verdaderas
    d2 = ((E[h] + Rv[r] - E) ** 2).sum(axis=1)
    otras = np.array([(h, r, x) in conocidas and x != cola for x in range(n)])
    d2[otras] = np.inf
    rangos.append(1 + (d2 < d2[cola]).sum())
rangos = np.array(rangos)
resultado = [np.mean(1 / rangos), np.mean(rangos <= 3)]"""
l_kg = Lec('completar-kg', 'Completar grafos de conocimiento: reglas y embeddings (TransE)',
           'Minar reglas con soporte y confianza, la suposición de completitud parcial, TransE derivado y cómo evaluar predicción de enlaces', 'Avanzado', [
    ideas('Todo grafo de conocimiento real (Wikidata, DBpedia, YAGO) está <b>incompleto</b>. Completarlo es predecir enlaces: dado ' + f('(h, r, ?)') + ', ordenar las colas candidatas.',
          'Las <b>reglas</b> (como "si tu conocido compró p, tú compras p") son interpretables; se miden con soporte y confianza, y la confianza debe tomar en cuenta que lo que falta no es falso.',
          'Los <b>embeddings</b> representan entidades y relaciones como vectores. En <b>TransE</b> una relación es una traslación: ' + f(r'h + r \approx t') + '.'),
    '<h3>Reglas y la suposición de completitud parcial</h3><p>Una regla de Horn tiene cuerpo y cabeza, por ejemplo</p>'
    + F(r'\text{conoceA}(x,y)\ \wedge\ \text{compro}(y,p)\ \Rightarrow\ \text{compro}(x,p).')
    + '<p>Sus <b>predicciones</b> son los pares ' + f('(x,p)') + ' que satisfacen el cuerpo. El <b>soporte</b> es cuántas predicciones ya están en el grafo. '
      'La <b>confianza estándar</b> divide por todas las predicciones, lo que trata cada predicción ausente como falsa (mundo cerrado). '
      'AMIE (Galárraga y coautores, 2013) propuso la <b>confianza PCA</b> (de <i>partial completeness assumption</i>): si de un sujeto ' + f('x') + ' conocemos al menos una compra, '
      'suponemos que conocemos todas; si no conocemos ninguna, no contamos sus predicciones como errores.</p>'
    + F(r'\text{conf}=\frac{\text{soporte}}{\#\{(x,p): \text{cuerpo}\}},\qquad \text{conf}_{\text{PCA}}=\frac{\text{soporte}}{\#\{(x,p): \text{cuerpo},\ \exists p^\prime:\ \text{compro}(x,p^\prime)\}}.')
    + '<h3>TransE</h3><p>Bordes y coautores (2013) propusieron representar cada entidad con ' + f(r'\mathbf e\in\mathbb R^k') + ' y cada relación con ' + f(r'\mathbf r\in\mathbb R^k') + ', '
      'de modo que en las tripletas verdaderas la cola quede cerca de la cabeza trasladada (el artículo usa la distancia L1 o L2; aquí usamos L2 al cuadrado, que da gradientes más simples). Se aprende con una pérdida de margen contra tripletas <b>corrompidas</b> (se cambia la cabeza o la cola por una entidad al azar):</p>'
    + formula('Pérdida de TransE (con distancia euclidiana al cuadrado)', r'\mathcal L=\sum_{(h,r,t)}\big[\gamma + d(h,r,t) - d(h^\prime,r,t^\prime)\big]_+,\qquad d(h,r,t)=\lVert \mathbf h+\mathbf r-\mathbf t\rVert^2,\quad [z]_+=\max(0,z)')
    + deriv('Gradientes de un término', '<p>Si el término está activo (' + f(r'\gamma + d - d^\prime > 0') + '), con ' + f(r'\mathbf u = \mathbf h+\mathbf r-\mathbf t') + ' y ' + f(r'\mathbf u^\prime=\mathbf h^\prime+\mathbf r-\mathbf t^\prime') + ', '
        'como ' + f(r'\nabla_{\mathbf u}\lVert\mathbf u\rVert^2=2\mathbf u') + ' y la regla de la cadena:</p>'
        + F(r'\frac{\partial\mathcal L}{\partial\mathbf h}=2\mathbf u,\quad \frac{\partial\mathcal L}{\partial\mathbf t}=-2\mathbf u,\quad \frac{\partial\mathcal L}{\partial\mathbf h^\prime}=-2\mathbf u^\prime,\quad \frac{\partial\mathcal L}{\partial\mathbf t^\prime}=2\mathbf u^\prime,\quad \frac{\partial\mathcal L}{\partial\mathbf r}=2(\mathbf u-\mathbf u^\prime).')
        + '<p>Si se corrompió la cola, ' + f(r'\mathbf h^\prime=\mathbf h') + ' y los dos gradientes respecto de ' + f(r'\mathbf h') + ' se suman: ' + f(r'2\mathbf u-2\mathbf u^\prime = 2(\mathbf t^\prime-\mathbf t)') + '. '
          'El descenso mueve ' + f(r'\mathbf h') + ' hacia la cola verdadera y lejos de la falsa. Si el término no está activo, su gradiente es cero: la tripleta ya está bien separada.</p>')
    + '<p>En el artículo original los vectores de entidad se normalizan a norma 1 en cada paso, para que la pérdida no baje simplemente agrandando todo. '
      'TransE tiene límites que salen de la geometría: una relación <b>simétrica</b> exige ' + f(r'\mathbf h+\mathbf r\approx\mathbf t') + ' y ' + f(r'\mathbf t+\mathbf r\approx\mathbf h') + ', o sea ' + f(r'\mathbf r\approx 0') + ' y ' + f(r'\mathbf h\approx\mathbf t') + '; '
      'y una relación uno a muchos obliga a todas las colas a quedar en el mismo punto. Modelos posteriores lo resuelven con otras geometrías: DistMult (producto trilineal), ComplEx (números complejos, permite asimetría) y RotatE (rotaciones).</p>'
    + '<h3>Evaluar predicción de enlaces</h3><p>Para cada tripleta de prueba ' + f('(h,r,t)') + ' se ordenan todas las colas posibles por puntaje y se anota el <b>rango</b> de la verdadera. '
      'En el escenario <b>filtrado</b> se sacan de la lista las otras colas que también son verdaderas (están en entrenamiento, validación o prueba), para no castigar al modelo por ponerlas arriba.</p>'
    + F(r'\text{MRR}=\frac1{|P|}\sum_{i\in P}\frac{1}{\text{rango}_i},\qquad \text{Hits@}k=\frac1{|P|}\sum_{i\in P}\mathbf 1[\text{rango}_i\le k].')
    + ojo('Fuga clásica: si el grafo tiene relaciones inversas (' + c('compro') + ' y ' + c('compradoPor') + ') y separas tripletas al azar, la inversa de cada tripleta de prueba queda en entrenamiento y el modelo "acierta" copiándola. '
          'Por eso el conjunto FB15k se reemplazó por FB15k-237 (Toutanova y Chen, 2015), que elimina esas inversas. Separa por pares inversos, y elige hiperparámetros con validación, no con prueba.'),
    Ej('<p>Mide la regla ' + f(r'\text{conoceA}(x,y)\wedge\text{compro}(y,p)\Rightarrow\text{compro}(x,p)') + ' en el grafo de la tienda (conoceA en su dirección). '
       'Guarda ' + c('[soporte, confianza estándar, confianza PCA]') + '.</p>',
       T + """conoce = t[t.predicado == 'conoceA'][['sujeto', 'objeto']].rename(columns={'sujeto': 'x', 'objeto': 'y'})
compro = t[t.predicado == 'compro'][['sujeto', 'objeto']].rename(columns={'sujeto': 'y', 'objeto': 'p'})
pred = conoce.merge(compro, on='y')[['x', 'p']].drop_duplicates()       # predicciones de la regla
en_grafo = set(map(tuple, compro.to_numpy()))                           # pares (cliente, producto) conocidos
soporte = sum((x, p) in en_grafo for x, p in pred.to_numpy())
con_compras = set(compro.y)                                             # clientes con al menos una compra
conf = ...
conf_pca = ...
resultado = [soporte, conf, conf_pca]""",
       T + """conoce = t[t.predicado == 'conoceA'][['sujeto', 'objeto']].rename(columns={'sujeto': 'x', 'objeto': 'y'})
compro = t[t.predicado == 'compro'][['sujeto', 'objeto']].rename(columns={'sujeto': 'y', 'objeto': 'p'})
pred = conoce.merge(compro, on='y')[['x', 'p']].drop_duplicates()       # predicciones de la regla
en_grafo = set(map(tuple, compro.to_numpy()))                           # pares (cliente, producto) conocidos
soporte = sum((x, p) in en_grafo for x, p in pred.to_numpy())
con_compras = set(compro.y)                                             # clientes con al menos una compra
conf = soporte / len(pred)
conf_pca = soporte / pred.x.isin(con_compras).sum()
resultado = [soporte, conf, conf_pca]""",
       'conf = soporte / len(pred); para la PCA, el denominador cuenta solo las predicciones cuyo x tiene alguna compra.', orden=True),
    '<p>Una de cada cuatro predicciones ya está en el grafo, y la confianza PCA es algo mayor: los 4 clientes sin compras registradas no cuentan en contra. '
    'Para decidir si la regla sirve hay que compararla con una base: la probabilidad de que un cliente cualquiera haya comprado un producto cualquiera es 467 / (60 · 36) ≈ 0,22, apenas menor.</p>',
    Ej('<p>Un término de la pérdida de TransE con la cola corrompida: ' + f(r'\mathbf h=(0{,}2;\,0{,}1;\,0)') + ', ' + f(r'\mathbf r=(0{,}5;\,0;\,0{,}3)') + ', ' + f(r'\mathbf t=(0{,}6;\,0{,}2;\,0{,}2)') + ' y la cola falsa '
       + f(r'\mathbf t^\prime=(0{,}8;\,-0{,}1;\,0{,}4)') + ', con ' + f(r'\gamma=1') + '. Calcula la pérdida y el gradiente respecto de ' + f(r'\mathbf h') + ' con la fórmula derivada, y compruébalo con diferencias centradas. '
       'Guarda la pérdida, el gradiente analítico y el numérico (7 números).</p>',
       """h = np.array([0.2, 0.1, 0.0]); r = np.array([0.5, 0.0, 0.3])
t_ = np.array([0.6, 0.2, 0.2]); tf = np.array([0.8, -0.1, 0.4]); gamma = 1.0
def perdida(h):
    return max(0.0, gamma + np.sum((h + r - t_) ** 2) - np.sum((h + r - tf) ** 2))
grad = ...                               # fórmula: 2(t' − t) si el término está activo
eps = 1e-6
num = np.array([(perdida(h + eps * e) - perdida(h - eps * e)) / (2 * eps) for e in np.eye(3)])
resultado = np.concatenate([[perdida(h)], grad, num])""",
       """h = np.array([0.2, 0.1, 0.0]); r = np.array([0.5, 0.0, 0.3])
t_ = np.array([0.6, 0.2, 0.2]); tf = np.array([0.8, -0.1, 0.4]); gamma = 1.0
def perdida(h):
    return max(0.0, gamma + np.sum((h + r - t_) ** 2) - np.sum((h + r - tf) ** 2))
grad = 2 * (tf - t_) if perdida(h) > 0 else np.zeros(3)
eps = 1e-6
num = np.array([(perdida(h + eps * e) - perdida(h - eps * e)) / (2 * eps) for e in np.eye(3)])
resultado = np.concatenate([[perdida(h)], grad, num])""",
       'Con la cola corrompida, ∂L/∂h = 2(h + r − t) − 2(h + r − t′) = 2(t′ − t).', orden=True),
    Ej('<p>Entrena TransE en un grafo sintético de 30 entidades y 3 relaciones (90 tripletas; 15 quedan para prueba). En cada época se corrompe, para cada tripleta, la cabeza o la cola al azar, '
       'y se da un paso de descenso con los gradientes de arriba. Completa el gradiente de la relación y de la cola falsa, entrena 400 épocas y guarda ' + c('[MRR, Hits@3]') + ' filtrados en la prueba. '
       'Un orden al azar daría un MRR cercano a 0,13.</p>',
       KGSIN + """for epoca in range(400):
    h, r, tt = entren[:, 0], entren[:, 1], entren[:, 2]
    falsa = rng.integers(0, n, len(entren)); cambia_cabeza = rng.random(len(entren)) < 0.5
    h2, t2 = np.where(cambia_cabeza, falsa, h), np.where(cambia_cabeza, tt, falsa)
    u, u2 = E[h] + Rv[r] - E[tt], E[h2] + Rv[r] - E[t2]
    activo = (gamma + (u ** 2).sum(1) - (u2 ** 2).sum(1) > 0)[:, None]
    gE, gR = np.zeros_like(E), np.zeros_like(Rv)
    np.add.at(gE, h, 2 * u * activo); np.add.at(gE, tt, -2 * u * activo)
    np.add.at(gE, h2, -2 * u2 * activo)
    ...                                        # falta: gradiente de t2 y de la relación
    E -= eta * gE; Rv -= eta * gR
""" + KGEVAL,
       KGSIN + """for epoca in range(400):
    h, r, tt = entren[:, 0], entren[:, 1], entren[:, 2]
    falsa = rng.integers(0, n, len(entren)); cambia_cabeza = rng.random(len(entren)) < 0.5
    h2, t2 = np.where(cambia_cabeza, falsa, h), np.where(cambia_cabeza, tt, falsa)
    u, u2 = E[h] + Rv[r] - E[tt], E[h2] + Rv[r] - E[t2]
    activo = (gamma + (u ** 2).sum(1) - (u2 ** 2).sum(1) > 0)[:, None]
    gE, gR = np.zeros_like(E), np.zeros_like(Rv)
    np.add.at(gE, h, 2 * u * activo); np.add.at(gE, tt, -2 * u * activo)
    np.add.at(gE, h2, -2 * u2 * activo)
    np.add.at(gE, t2, 2 * u2 * activo); np.add.at(gR, r, 2 * (u - u2) * activo)
    E -= eta * gE; Rv -= eta * gR
""" + KGEVAL,
       'np.add.at(gE, t2, 2 * u2 * activo) y np.add.at(gR, r, 2 * (u - u2) * activo). np.add.at suma bien cuando un índice se repite.', orden=True, rt=0.01),
    propuestos([
        ('Muestra que en TransE una relación simétrica y una relación uno a muchos fuerzan soluciones degeneradas, si se pide distancia exactamente cero.',
         'Simétrica: ' + f(r'\mathbf h+\mathbf r=\mathbf t') + ' y ' + f(r'\mathbf t+\mathbf r=\mathbf h') + '; sumando, ' + f(r'2\mathbf r=0') + ', así que ' + f(r'\mathbf r=0') + ' y ' + f(r'\mathbf h=\mathbf t') + ' para todo par relacionado. '
         'Uno a muchos: ' + f(r'\mathbf t_1=\mathbf h+\mathbf r=\mathbf t_2') + ', todas las colas coinciden. Con margen y distancias no nulas el efecto se suaviza, pero las colas quedan amontonadas.'),
        ('Una regla tiene 400 predicciones, 120 de ellas en el grafo. 100 de las predicciones tienen un sujeto del que no se conoce ningún valor de la relación de la cabeza. Calcula la confianza estándar y la PCA.',
         'Estándar: ' + f(r'120/400=0{,}30') + '. PCA: ' + f(r'120/(400-100)=0{,}40') + '. Las 100 predicciones sobre sujetos sin información no cuentan como errores.'),
        ('Rangos filtrados de la cola verdadera en cinco tripletas de prueba: 1, 4, 2, 10, 1. Calcula MRR, Hits@1 y Hits@3. ¿Por qué se reporta MRR además de Hits@k?',
         'MRR ' + f(r'=(1+0{,}25+0{,}5+0{,}1+1)/5=0{,}57') + '; Hits@1 = 0,4; Hits@3 = 0,6. Hits@k ignora todo lo que pasa después de ' + f('k') + ' (un rango 4 y uno 1.000 valen lo mismo); MRR premia de forma continua acercar la respuesta al primer lugar.'),
    ]),
    check([
        ('¿Por qué la confianza estándar subestima una regla en un grafo incompleto?', 'Porque cuenta como error toda predicción ausente, aunque solo falte en los datos.'),
        ('¿Qué hace el descenso en TransE cuando un término está activo?', 'Acerca h + r a la cola verdadera y lo aleja de la cola corrompida.'),
        ('¿Qué significa evaluar en el escenario filtrado?', 'Sacar del ranking las otras respuestas verdaderas, para medir solo los errores reales.'),
    ]),
])

# ============================================================ PageRank y HITS
MATR = T + """clientes = sorted(t[(t.predicado == 'tipo') & (t.objeto == 'Cliente')].sujeto, key=lambda s: int(s[3:]))
idx = {c: i for i, c in enumerate(clientes)}
N = len(clientes)
A = np.zeros((N, N))
k = t[t.predicado == 'conoceA']
A[[idx[a] for a in k.sujeto], [idx[b] for b in k.objeto]] = 1     # A[i, j] = 1 si i conoce a j
"""
l_pr = Lec('pagerank-markov', 'PageRank como cadena de Markov, y HITS',
           'Matriz de Google, vector estacionario, por qué converge el método de potencias, y hubs y autoridades', 'Avanzado', [
    ideas('PageRank es la distribución <b>estacionaria</b> de un paseo al azar: con probabilidad ' + f('d') + ' se sigue un enlace al azar y con ' + f('1-d') + ' se salta a cualquier página.',
          'El salto hace la cadena irreducible y aperiódica: por Perron–Frobenius hay un único vector estacionario y el <b>método de potencias</b> converge, con error que cae al menos como ' + f('d^k') + '.',
          '<b>HITS</b> da a cada nodo dos puntajes: autoridad (lo apuntan buenos hubs) y hub (apunta a buenas autoridades). Son los vectores singulares principales de la matriz de adyacencia.'),
    '<h3>La matriz de Google</h3><p>Con la matriz de adyacencia ' + f('A') + ' (' + f('A_{ij}=1') + ' si ' + f('i') + ' enlaza a ' + f('j') + ') y ' + f(r'k_i=\sum_j A_{ij}') + ' el grado de salida, el paseo al azar sin saltos tiene matriz de transición '
    + f(r'P_{ij}=A_{ij}/k_i') + '. Los nodos <b>colgantes</b> (sin enlaces de salida) dejan filas de ceros; se reemplazan por la distribución uniforme, y queda una matriz ' + f('S') + ' estocástica por filas. Con el salto:</p>'
    + formula('Matriz de Google y PageRank', r'G = d\,S + (1-d)\,\mathbf 1\,\mathbf v^\top,\qquad \boldsymbol\pi^\top = \boldsymbol\pi^\top G,\quad \boldsymbol\pi^\top\mathbf 1 = 1',
              'v es la distribución de salto: uniforme (1/N) en el PageRank clásico de Brin y Page (1998), o concentrada en ciertos nodos en el PageRank personalizado. Lo usual es d = 0,85.')
    + deriv('Fórmula cerrada y su lectura como suma de caminos', '<p>Como ' + f(r'\boldsymbol\pi^\top\mathbf 1=1') + ', ' + f(r'\boldsymbol\pi^\top G = d\,\boldsymbol\pi^\top S + (1-d)\mathbf v^\top') + '. Igualando a ' + f(r'\boldsymbol\pi^\top') + ':</p>'
        + F(r'\boldsymbol\pi^\top(I - dS) = (1-d)\mathbf v^\top \quad\Longrightarrow\quad \boldsymbol\pi^\top = (1-d)\,\mathbf v^\top (I-dS)^{-1}.')
        + '<p>La inversa existe porque ' + f(r'\lVert dS\rVert_\infty = d<1') + ' (cada fila de ' + f('S') + ' suma 1), y entonces vale la serie de Neumann ' + f(r'(I-dS)^{-1}=\sum_{k\ge0}d^kS^k') + ':</p>'
        + F(r'\boldsymbol\pi^\top = \sum_{k\ge 0}(1-d)\,d^k\;\mathbf v^\top S^k.')
        + '<p>Se lee así: el paseo parte de ' + f(r'\mathbf v') + ', da un número geométrico de pasos (' + f('k') + ' pasos con probabilidad ' + f('(1-d)d^k') + ') y PageRank es dónde termina. '
          'Un nodo importa si lo alcanzan muchos caminos cortos desde todas partes.</p>')
    + deriv('Convergencia del método de potencias', '<p>El método repite ' + f(r'\mathbf x_{k+1}^\top=\mathbf x_k^\top G') + ' desde una distribución ' + f(r'\mathbf x_0') + '. El error ' + f(r'\mathbf z_k=\mathbf x_k-\boldsymbol\pi') + ' suma cero, así que '
        + f(r'\mathbf z_k^\top\mathbf 1\mathbf v^\top=0') + ' y</p>'
        + F(r'\mathbf z_{k+1}^\top = \mathbf z_k^\top G = d\,\mathbf z_k^\top S,\qquad \lVert \mathbf z_k^\top S\rVert_1 \le \sum_i |z_i|\sum_j S_{ij} = \lVert\mathbf z_k\rVert_1.')
        + '<p>Encadenando, ' + f(r'\lVert\mathbf x_k-\boldsymbol\pi\rVert_1\le d^k\lVert\mathbf x_0-\boldsymbol\pi\rVert_1\le 2d^k') + '. Para un error de ' + f(r'\varepsilon') + ' bastan '
          + f(r'k\ge \log(\varepsilon/2)/\log d') + ' iteraciones: con ' + f('d=0{,}85') + ' y ' + f(r'\varepsilon=10^{-8}') + ', unas 118, sin importar el tamaño del grafo. '
          'Haveliwala y Kamvar (2003) mostraron además que el segundo valor propio de ' + f('G') + ' tiene módulo a lo más ' + f('d') + ': la cota no se puede mejorar en general.</p>')
    + '<p>Cada iteración es un producto matriz-vector disperso, de costo proporcional al número de enlaces: por eso escala a la web entera, donde invertir ' + f('I-dS') + ' sería imposible.</p>'
    + '<h3>HITS: hubs y autoridades</h3><p>Kleinberg (1999) propuso dos puntajes que se refuerzan: una buena <b>autoridad</b> es apuntada por buenos hubs, y un buen <b>hub</b> apunta a buenas autoridades:</p>'
    + F(r'\mathbf a \leftarrow A^\top\mathbf h,\qquad \mathbf h\leftarrow A\,\mathbf a,\qquad\text{normalizando cada vez.}')
    + '<p>Dos pasos seguidos dan ' + f(r'\mathbf a\leftarrow A^\top A\,\mathbf a') + ': es el método de potencias para ' + f(r'A^\top A') + ', así que ' + f(r'\mathbf a') + ' converge a su vector propio principal, que es el <b>vector singular derecho principal</b> de ' + f('A') + ' (y ' + f(r'\mathbf h') + ' al izquierdo). '
      'Mira la SVD en <a href="../previos/#svd-condicion">Conocimientos previos</a>. A diferencia de PageRank, HITS se calcula sobre un subgrafo ligado a una búsqueda, y si el valor singular principal se repite el resultado depende de la partida.</p>'
    + ojo('Los nodos colgantes no se pueden ignorar: si se deja una fila de ceros, la masa de probabilidad "se pierde" en cada paso y el vector ya no suma 1. Y PageRank mide importancia <b>estructural</b>: '
          'en una red social, un puntaje alto puede deberse a una sola cuenta muy enlazada que te apunta, no a que muchos te sigan.'),
    demo(MATR + """import networkx as nx
G = nx.DiGraph(); G.add_nodes_from(clientes); G.add_edges_from(zip(k.sujeto, k.objeto))
pr = nx.pagerank(G, alpha=0.85)
print('colgantes:', int((A.sum(axis=1) == 0).sum()), '  suma de PageRank:', round(sum(pr.values()), 6))
print(sorted(pr.items(), key=lambda x: -x[1])[:5])""", 'PageRank con NetworkX sobre conoceA (con dirección), para comparar con lo que calcularás a mano.', pkgs='networkx,scipy'),
    Ej('<p>Arma la matriz ' + f('S') + ' de conoceA (con dirección; filas colgantes uniformes) y resuelve el sistema ' + f(r'\boldsymbol\pi^\top(I-dS)=(1-d)\mathbf v^\top') + ' con ' + f('d=0{,}85') + ' y ' + f(r'\mathbf v') + ' uniforme. '
       'Guarda la lista de los 5 clientes con más PageRank, de mayor a menor.</p>',
       MATR + """d = 0.85
salida = A.sum(axis=1)
S = np.where(salida[:, None] > 0, A / np.maximum(salida, 1)[:, None], 1 / N)
v = np.full(N, 1 / N)
pi = ...                                 # resuelve el sistema (transpón: (I − dS)ᵀ π = (1 − d) v)
resultado = [clientes[i] for i in np.argsort(-pi)[:5]]""",
       MATR + """d = 0.85
salida = A.sum(axis=1)
S = np.where(salida[:, None] > 0, A / np.maximum(salida, 1)[:, None], 1 / N)
v = np.full(N, 1 / N)
pi = np.linalg.solve((np.eye(N) - d * S).T, (1 - d) * v)
resultado = [clientes[i] for i in np.argsort(-pi)[:5]]""",
       'np.linalg.solve((np.eye(N) - d * S).T, (1 - d) * v).', orden=True),
    '<p>Coincide con NetworkX. En este grafo cada cliente "conoce a" clientes de número mayor, así que no hay ciclos: la importancia fluye hacia los números altos, que son los que acumulan PageRank. '
    'Sin ciclos, además, el método de potencias converge muy rápido. Para ver la cota en acción hace falta un grafo con ciclos.</p>',
    Ej('<p>En un <b>ciclo dirigido</b> de 20 nodos (' + f(r'i\to i+1') + ', y ' + f(r'19\to0') + ') el PageRank es uniforme, pero partir desde un solo nodo es lo peor posible. '
       'Haz 30 iteraciones del método de potencias desde ' + f(r'\mathbf x_0=\mathbf e_0') + ' con ' + f('d=0{,}85') + ' y guarda ' + c('[error en norma 1, cota 2d^30]') + '.</p>',
       """n, d = 20, 0.85
S = np.roll(np.eye(n), 1, axis=1)          # S[i, i+1] = 1
pi = np.full(n, 1 / n)
x = np.zeros(n); x[0] = 1
for _ in range(30):
    x = ...
resultado = [np.abs(x - pi).sum(), 2 * d ** 30]""",
       """n, d = 20, 0.85
S = np.roll(np.eye(n), 1, axis=1)          # S[i, i+1] = 1
pi = np.full(n, 1 / n)
x = np.zeros(n); x[0] = 1
for _ in range(30):
    x = d * x @ S + (1 - d) / n
resultado = [np.abs(x - pi).sum(), 2 * d ** 30]""",
       'x = d * x @ S + (1 - d) / n (la suma de x es 1, así que el salto aporta (1 − d)/n a cada nodo).', orden=True),
    '<p>El error es exactamente ' + f(r'2(1-1/n)\,d^{k}') + ': la cota es casi justa. En el ciclo la masa que no saltó sigue concentrada en un nodo que da vueltas, y solo el salto la reparte.</p>',
    Ej('<p>HITS en el grafo bipartito de compras: ' + f('B_{ij}=1') + ' si el cliente ' + f('i') + ' compró el producto ' + f('j') + '. Itera 100 veces ' + f(r'\mathbf a\leftarrow B^\top\mathbf h') + ', ' + f(r'\mathbf h\leftarrow B\mathbf a') + ' normalizando con la norma 2, '
       'desde ' + f(r'\mathbf h=\mathbf 1') + '. Guarda los 3 productos con más autoridad, de mayor a menor, y la diferencia máxima entre ' + f(r'\mathbf a') + ' y el valor absoluto del primer vector singular derecho de ' + f('B') + '.</p>',
       T + """clientes = sorted(t[(t.predicado == 'tipo') & (t.objeto == 'Cliente')].sujeto, key=lambda s: int(s[3:]))
comp = t[t.predicado == 'compro']
productos = sorted(set(comp.objeto), key=lambda s: int(s[4:]))
B = np.zeros((len(clientes), len(productos)))
B[[clientes.index(a) for a in comp.sujeto], [productos.index(b) for b in comp.objeto]] = 1
h = np.ones(len(clientes))
for _ in range(100):
    a = ...
    h = ...
U, s, Vt = np.linalg.svd(B)
resultado = [productos[j] for j in np.argsort(-a)[:3]] + [np.abs(a - np.abs(Vt[0])).max()]""",
       T + """clientes = sorted(t[(t.predicado == 'tipo') & (t.objeto == 'Cliente')].sujeto, key=lambda s: int(s[3:]))
comp = t[t.predicado == 'compro']
productos = sorted(set(comp.objeto), key=lambda s: int(s[4:]))
B = np.zeros((len(clientes), len(productos)))
B[[clientes.index(a) for a in comp.sujeto], [productos.index(b) for b in comp.objeto]] = 1
h = np.ones(len(clientes))
for _ in range(100):
    a = B.T @ h; a = a / np.linalg.norm(a)
    h = B @ a; h = h / np.linalg.norm(h)
U, s, Vt = np.linalg.svd(B)
resultado = [productos[j] for j in np.argsort(-a)[:3]] + [np.abs(a - np.abs(Vt[0])).max()]""",
       'a = B.T @ h y normalízalo; luego h = B @ a y normalízalo.', orden=True, rt=-1e-6),
    '<p>La autoridad más alta es la barra de dominadas (prod21), que también es de las más compradas; pero el archivador (prod34), con el mismo número de compras, queda cuarto: sus compradores son peores hubs (compran menos). '
    'La diferencia con el vector singular es del orden de ' + f(r'10^{-15}') + ': HITS <i>es</i> una SVD.</p>',
    propuestos([
        ('Calcula a mano el PageRank de tres páginas con ' + f(r'1\to2') + ', ' + f(r'2\to3') + ', ' + f(r'3\to1') + ', ' + f(r'3\to2') + ', con ' + f('d=0{,}8') + ' y salto uniforme.',
         'Grados de salida: 1, 1 y 2; el salto aporta ' + f(r'0{,}2/3=1/15') + ' a cada página. Ecuaciones: ' + f(r'\pi_1=\tfrac1{15}+0{,}4\,\pi_3') + ', ' + f(r'\pi_2=\tfrac1{15}+0{,}8\,\pi_1+0{,}4\,\pi_3') + ', ' + f(r'\pi_3=\tfrac1{15}+0{,}8\,\pi_2') + '. '
         'Reemplazando la primera en la segunda: ' + f(r'\pi_2=\tfrac{1{,}8}{15}+0{,}72\,\pi_3') + '. En la tercera: ' + f(r'\pi_3=\tfrac{1+1{,}44}{15}+0{,}576\,\pi_3') + ', así que ' + f(r'\pi_3=\tfrac{2{,}44}{15\cdot0{,}424}\approx0{,}384') + '. '
         'Luego ' + f(r'\pi_2\approx0{,}396') + ' y ' + f(r'\pi_1\approx0{,}220') + '; suman 1, como debe ser cuando no hay nodos colgantes. La página 2 gana: la apuntan dos páginas.'),
        ('Muestra que si ' + f(r'\mathbf v=\mathbf e_s') + ' (PageRank personalizado en ' + f('s') + '), ' + f(r'\pi_j') + ' es la probabilidad de terminar en ' + f('j') + ' un paseo que parte de ' + f('s') + ' y se detiene en cada paso con probabilidad ' + f('1-d') + '.',
         'Por la serie, ' + f(r'\pi_j=\sum_k(1-d)d^k(S^k)_{sj}') + '. ' + f(r'(S^k)_{sj}') + ' es la probabilidad de estar en ' + f('j') + ' tras ' + f('k') + ' pasos desde ' + f('s') + ', y ' + f('(1-d)d^k') + ' la de detenerse justo tras ' + f('k') + ' pasos (geométrica). Sumar sobre ' + f('k') + ' es la ley de probabilidad total.'),
        ('Para la matriz ' + f(r'A=\begin{pmatrix}0&1&1\\0&0&1\\0&0&0\end{pmatrix}') + ', calcula ' + f(r'A^\top A') + ' y los puntajes de autoridad de HITS.',
         f(r'A^\top A=\begin{pmatrix}0&0&0\\0&1&1\\0&1&2\end{pmatrix}') + '. En el bloque ' + f(r'\begin{pmatrix}1&1\\1&2\end{pmatrix}') + ' el valor propio mayor es ' + f(r'(3+\sqrt5)/2\approx2{,}618') + ' con vector ' + f(r'(1;\ 1{,}618)') + '. '
         'Autoridades normalizadas: ' + f(r'\mathbf a\approx(0;\ 0{,}526;\ 0{,}851)') + ': el nodo 3 es la mejor autoridad (lo apuntan los dos hubs).'),
    ]),
    check([
        ('¿Para qué sirve el factor de amortiguación?', 'Hace la cadena irreducible y aperiódica (todas las entradas de G positivas), lo que garantiza un único vector estacionario y convergencia rápida.'),
        ('¿Cuántas iteraciones necesita el método de potencias para error ε?', 'Del orden de log(ε/2)/log d, independiente del tamaño del grafo.'),
        ('¿Qué relación hay entre HITS y la SVD?', 'Las autoridades y los hubs son los vectores singulares derecho e izquierdo principales de la matriz de adyacencia.'),
    ]),
])

# ============================================================ centralidades
l_cen = Lec('centralidades', 'Centralidades: grado, cercanía, intermediación y vector propio',
            'Cuatro maneras de decir quién es importante, cómo se calculan (BFS y el algoritmo de Brandes) y cuándo usar cada una', 'Avanzado', [
    ideas('No hay una sola "importancia": el <b>grado</b> mide conexiones directas, la <b>cercanía</b> qué tan rápido llegas a todos, la <b>intermediación</b> cuánto controlas el paso entre otros y la centralidad de <b>vector propio</b> si te conectas con nodos importantes.',
          'En grafos sin pesos, las distancias salen de una búsqueda en anchura (BFS) por nodo; la intermediación se calcula en ' + f('O(nm)') + ' con el algoritmo de Brandes (2001).',
          'Se eligen según la pregunta: ¿a quién le aviso para que todos se enteren rápido? (cercanía) ¿quién es un cuello de botella? (intermediación).'),
    '<h3>Definiciones</h3><p>En un grafo no dirigido y conexo con ' + f('n') + ' nodos, ' + f('m') + ' aristas y distancias ' + f(r'd(u,v)') + ':</p>'
    + tabla(['centralidad', 'fórmula', 'responde'], [
        ['grado', f(r'C_D(v)=\frac{k_v}{n-1}'), '¿cuántos contactos directos tiene?'],
        ['cercanía', f(r'C_C(v)=\frac{n-1}{\sum_{u\ne v}d(v,u)}'), '¿qué tan cerca está, en promedio, de todos?'],
        ['armónica', f(r'C_H(v)=\sum_{u\ne v}\frac{1}{d(v,u)}'), 'lo mismo, pero sirve si el grafo no es conexo (' + f(r'1/\infty=0') + ')'],
        ['intermediación', f(r'C_B(v)=\sum_{s\ne v\ne t}\frac{\sigma_{st}(v)}{\sigma_{st}}'), '¿por cuántos caminos más cortos pasa?'],
        ['vector propio', f(r'A\mathbf x=\lambda_{\max}\mathbf x'), '¿está conectado con nodos centrales?']])
    + '<p>En la intermediación de Freeman (1977), ' + f(r'\sigma_{st}') + ' es el número de caminos más cortos de ' + f('s') + ' a ' + f('t') + ' y ' + f(r'\sigma_{st}(v)') + ' cuántos pasan por ' + f('v') + '. '
      'Se normaliza dividiendo por el número de pares ' + f(r'\binom{n-1}{2}') + '. La cercanía con un grafo no conexo da distancias infinitas: por eso se usa la armónica (Marchiori y Latora, 2000), o se calcula dentro de cada componente.</p>'
    + deriv('Contar caminos más cortos con BFS', '<p>En la BFS desde ' + f('s') + ', los <b>predecesores</b> de ' + f('w') + ' son sus vecinos a distancia ' + f('d(s,w)-1') + '. Todo camino más corto a ' + f('w') + ' termina pasando por exactamente uno de ellos, así que</p>'
        + F(r'\sigma_{sw}=\sum_{v\in \mathrm{pred}_s(w)}\sigma_{sv},\qquad \sigma_{ss}=1.')
        + '<p>Brandes notó que la contribución de ' + f('s') + ' a la intermediación de ' + f('v') + ', ' + f(r'\delta_s(v)=\sum_t\sigma_{st}(v)/\sigma_{st}') + ', cumple una recursión que se recorre desde los nodos más lejanos hacia ' + f('s') + ':</p>'
        + F(r'\delta_s(v)=\sum_{w:\ v\in\mathrm{pred}_s(w)}\frac{\sigma_{sv}}{\sigma_{sw}}\big(1+\delta_s(w)\big).')
        + '<p>La fracción ' + f(r'\sigma_{sv}/\sigma_{sw}') + ' es la parte de los caminos a ' + f('w') + ' que llegan desde ' + f('v') + '; el 1 cuenta a ' + f('w') + ' como destino y ' + f(r'\delta_s(w)') + ' a todos los destinos que están detrás de ' + f('w') + '. '
          'Cada BFS cuesta ' + f('O(m)') + ' y hay ' + f('n') + ': total ' + f('O(nm)') + ', en vez de enumerar caminos.</p>')
    + '<h3>Vector propio y Katz</h3><p>La centralidad de vector propio pide que la importancia de un nodo sea proporcional a la suma de las de sus vecinos: ' + f(r'x_v=\frac1\lambda\sum_u A_{vu}x_u') + '. '
      'Por Perron–Frobenius, en un grafo conexo el vector propio de ' + f(r'\lambda_{\max}') + ' es el único con todas sus entradas positivas. '
      'Katz cuenta todos los caminos que llegan a ' + f('v') + ' con un descuento ' + f(r'\alpha') + ' por paso, ' + f(r'\mathbf x=\sum_{k\ge1}\alpha^kA^k\mathbf 1') + ', que converge solo si ' + f(r'\alpha<1/\lambda_{\max}') + '. PageRank es la versión de esta idea normalizada por grado.</p>'
    + ojo('La intermediación es muy sensible a lo que falta: si tu red no registró algunas aristas, un nodo puede parecer puente sin serlo. Y en una red con pocos nodos, las centralidades de los nodos periféricos casi no se distinguen: reporta rankings con cuidado, no decimales.'),
    Ej('<p>Implementa la cercanía con tu propia BFS (con ' + c('collections.deque') + ') sobre la componente gigante de conoceA (sin dirección), y guárdala como una Series indexada por cliente. Después compárala con ' + c('nx.closeness_centrality(H)') + '.</p>',
       GIG + """from collections import deque
def distancias(H, s):
    dist, cola = {s: 0}, deque([s])
    while cola:                          # termina: cada nodo entra a la cola una sola vez
        u = cola.popleft()
        for w in H[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                cola.append(w)
    return dist
n = H.number_of_nodes()
cercania = {v: ... for v in H}
resultado = pd.Series(cercania).sort_index()""",
       GIG + """from collections import deque
def distancias(H, s):
    dist, cola = {s: 0}, deque([s])
    while cola:                          # termina: cada nodo entra a la cola una sola vez
        u = cola.popleft()
        for w in H[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                cola.append(w)
    return dist
n = H.number_of_nodes()
cercania = {v: (n - 1) / sum(distancias(H, v).values()) for v in H}
resultado = pd.Series(cercania).sort_index()""",
       '(n − 1) / suma de las distancias desde v (la distancia a sí mismo es 0 y no molesta).', pkgs='networkx'),
    Ej('<p>Intermediación por fuerza bruta en un grafo chico: dos triángulos {0, 1, 2} y {4, 5, 6} unidos por el camino 2–3–4. Para cada par ' + f('s<t') + ', reparte 1 entre los caminos más cortos '
       '(' + c('nx.all_shortest_paths') + ') y suma a cada nodo intermedio la fracción de caminos que pasan por él. Normaliza por ' + f(r'\binom{n-1}{2}') + ' y guarda el vector por nodo.</p>',
       """import networkx as nx
from itertools import combinations
H = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (5, 6)])
n = H.number_of_nodes()
b = np.zeros(n)
for s, t in combinations(H.nodes, 2):
    caminos = list(nx.all_shortest_paths(H, s, t))
    for camino in caminos:
        for v in camino[1:-1]:
            b[v] += ...
resultado = b / ((n - 1) * (n - 2) / 2)""",
       """import networkx as nx
from itertools import combinations
H = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (5, 6)])
n = H.number_of_nodes()
b = np.zeros(n)
for s, t in combinations(H.nodes, 2):
    caminos = list(nx.all_shortest_paths(H, s, t))
    for camino in caminos:
        for v in camino[1:-1]:
            b[v] += 1 / len(caminos)
resultado = b / ((n - 1) * (n - 2) / 2)""",
       'Cada camino de un par vale 1 / (número de caminos más cortos del par).', orden=True, pkgs='networkx'),
    '<p>El nodo 3 está en los 9 caminos entre los triángulos: ' + f('9/15=0{,}6') + '. El 2 está en los caminos de 0 y 1 hacia {3, 4, 5, 6}: ' + f('8/15') + '. Los nodos de las esquinas tienen intermediación cero aunque tengan grado 2, igual que el 3.</p>',
    Ej('<p>En la componente gigante, ¿coinciden los nodos con más intermediación y los con más grado? Guarda los 3 clientes con mayor intermediación normalizada (' + c('nx.betweenness_centrality') + '), de mayor a menor, '
       'y la correlación de Spearman entre grado e intermediación.</p>',
       GIG + """from scipy.stats import spearmanr
b = nx.betweenness_centrality(H)
grado = dict(H.degree())
nodos = list(H)
top3 = ...
rho = ...
resultado = top3 + [rho]""",
       GIG + """from scipy.stats import spearmanr
b = nx.betweenness_centrality(H)
grado = dict(H.degree())
nodos = list(H)
top3 = sorted(b, key=b.get, reverse=True)[:3]
rho = spearmanr([grado[v] for v in nodos], [b[v] for v in nodos]).statistic
resultado = top3 + [rho]""",
       'sorted(b, key=b.get, reverse=True)[:3] y spearmanr(lista de grados, lista de intermediaciones).statistic.', orden=True, pkgs='networkx,scipy'),
    '<p>La correlación es alta (0,92), pero el primero en intermediación, cli10, tiene grado 5 y no está entre los de más grado (cli12 tiene 7): sus contactos están en zonas distintas de la red y él es el puente.</p>',
    propuestos([
        ('En una estrella con un centro y ' + f('n-1') + ' hojas, calcula las cuatro centralidades (normalizadas) del centro y de una hoja.',
         'Centro: grado 1, cercanía ' + f(r'(n-1)/(n-1)=1') + ', intermediación 1 (está en todos los caminos entre hojas: ' + f(r'\binom{n-1}{2}') + ' de ' + f(r'\binom{n-1}{2}') + '). '
         'Hoja: grado ' + f('1/(n-1)') + ', cercanía ' + f(r'\frac{n-1}{1+2(n-2)}') + ', intermediación 0. Vector propio: ' + f(r'\lambda=\sqrt{n-1}') + ', y el centro vale ' + f(r'\sqrt{n-1}') + ' veces cada hoja.'),
        ('Verifica la recursión de Brandes en el camino ' + f(r'a-b-c') + ' con ' + f('s=a') + ': calcula ' + f(r'\delta_a(b)') + '.',
         'Desde ' + f('a') + ': ' + f(r'\sigma_{ab}=\sigma_{ac}=1') + ', pred(c) = {b}. ' + f(r'\delta_a(c)=0') + ' (nadie está detrás de c). ' + f(r'\delta_a(b)=\frac{\sigma_{ab}}{\sigma_{ac}}(1+\delta_a(c))=1') + ': b está en el único camino de a a c.'),
        ('¿Por qué la centralidad de Katz exige ' + f(r'\alpha<1/\lambda_{\max}') + '?',
         'La serie ' + f(r'\sum_k\alpha^kA^k') + ' converge si y solo si el radio espectral de ' + f(r'\alpha A') + ' es menor que 1, es decir ' + f(r'\alpha\lambda_{\max}<1') + '. Entonces vale ' + f(r'(I-\alpha A)^{-1}-I') + '; si no, el número de caminos largos crece más rápido que el descuento.'),
    ]),
    check([
        ('¿Qué centralidad usarías para encontrar puentes entre grupos?', 'La intermediación: cuenta caminos más cortos que pasan por el nodo.'),
        ('¿Por qué la cercanía falla en grafos no conexos y qué se usa en su lugar?', 'Porque hay distancias infinitas; la centralidad armónica suma 1/d y deja en 0 a los inalcanzables.'),
        ('¿Cuánto cuesta calcular la intermediación con Brandes?', 'O(nm) en grafos sin pesos: una BFS por nodo y una pasada hacia atrás.'),
    ]),
])

# ============================================================ modelos de redes
WS = """import networkx as nx
def watts_strogatz(n, k, beta, rng):
    # anillo: cada nodo se une a sus k/2 vecinos de cada lado; luego, con prob. beta, el extremo j se cambia por un nodo al azar
    aristas = sorted({(i, (i + j) % n) for i in range(n) for j in range(1, k // 2 + 1)})
    u, nuevo = rng.random(len(aristas)), rng.integers(0, n, len(aristas))   # un sorteo de cada tipo por arista, en orden
    G = nx.Graph(); G.add_nodes_from(range(n))
    G.add_edges_from((i, j) if ui >= beta else (i, int(nv)) for (i, j), ui, nv in zip(aristas, u, nuevo))
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G
def C_y_L(G):
    H = G.subgraph(max(nx.connected_components(G), key=len))
    return nx.average_clustering(G), nx.average_shortest_path_length(H)
"""
l_mod = Lec('modelos-redes', 'Agrupamiento, mundos pequeños y leyes de potencia',
            'Coeficiente de agrupamiento, Erdős–Rényi, Watts–Strogatz, Barabási–Albert, la paradoja de la amistad y cómo estimar un exponente', 'Avanzado', [
    ideas('Las redes reales tienen tres rasgos que un grafo al azar no tiene a la vez: mucho <b>agrupamiento</b> (tus amigos se conocen entre sí), <b>distancias cortas</b> y <b>grados muy desiguales</b>.',
          'Watts y Strogatz (1998) mostraron que unos pocos atajos al azar bastan para un "mundo pequeño"; Barabási y Albert (1999), que el apego preferencial produce una ley de potencia en los grados.',
          'Un exponente de ley de potencia se estima por <b>máxima verosimilitud</b>, no con una recta en un gráfico log-log.'),
    '<h3>Agrupamiento</h3><p>El coeficiente local de un nodo con grado ' + f('k_i') + ' y ' + f('T_i') + ' triángulos es ' + f(r'C_i=\frac{2T_i}{k_i(k_i-1)}') + ': la fracción de pares de vecinos que están unidos. '
    'El promedio de los ' + f('C_i') + ' es el agrupamiento promedio; la <b>transitividad</b> es la versión global:</p>'
    + F(r'C=\frac{3\times\#\text{triángulos}}{\#\text{tríos conectados}}=\frac{\operatorname{tr}(A^3)}{\sum_i k_i(k_i-1)},')
    + '<p>porque ' + f(r'(A^3)_{ii}') + ' cuenta los caminos cerrados de largo 3 desde ' + f('i') + ' (cada triángulo aparece 6 veces en la traza) y cada nodo es el centro de ' + f(r'\binom{k_i}{2}') + ' tríos.</p>'
    + '<h3>El grafo al azar de Erdős–Rényi</h3><p>En ' + f('G(n,p)') + ' cada uno de los ' + f(r'\binom n2') + ' pares se une con probabilidad ' + f('p') + ' independiente. El grado es binomial, ' + f(r'\langle k\rangle=p(n-1)') + ', y se acerca a Poisson si ' + f('n') + ' es grande con ' + f(r'\langle k\rangle') + ' fijo. '
      'Erdős y Rényi (1960) probaron que aparece una componente gigante justo cuando ' + f(r'\langle k\rangle>1') + '.</p>'
    + deriv('Agrupamiento y distancias en G(n, p)', '<p><b>Agrupamiento.</b> Dados dos vecinos de ' + f('i') + ', que estén unidos entre sí es un evento independiente de todo lo demás, con probabilidad ' + f('p') + '. Así ' + f(r'\mathbb E[C_i]=p=\langle k\rangle/(n-1)') + ', que tiende a 0 en redes grandes y ralas.</p>'
        + '<p><b>Distancias.</b> Desde un nodo, hay unos ' + f(r'\langle k\rangle') + ' a distancia 1, ' + f(r'\langle k\rangle^2') + ' a distancia 2 y ' + f(r'\langle k\rangle^\ell') + ' a distancia ' + f(r'\ell') + ' (mientras se repitan pocos). Se cubre la red cuando ' + f(r'\langle k\rangle^\ell\approx n') + ':</p>'
        + F(r'\ell\approx\frac{\ln n}{\ln\langle k\rangle}.')
        + '<p>La distancia típica crece como el logaritmo del tamaño: con ' + f(r'n=8\cdot10^9') + ' y ' + f(r'\langle k\rangle=100') + ' da unos 5 pasos.</p>')
    + '<h3>Mundos pequeños</h3><p>Un anillo donde cada nodo se une a sus ' + f('k') + ' vecinos más cercanos tiene agrupamiento alto, ' + f(r'C=\frac{3(k-2)}{4(k-1)}') + ' (0,6 con ' + f('k=6') + '), pero distancias largas, del orden de ' + f('n/2k') + '. '
      'Watts y Strogatz recablearon cada arista con probabilidad ' + f(r'\beta') + ': con ' + f(r'\beta') + ' chico las distancias caen en picada (los atajos acortan muchos caminos) mientras el agrupamiento casi no cambia (romper un triángulo requiere tocar sus aristas). En ese rango la red es un mundo pequeño.</p>'
    + '<h3>Grados desiguales y apego preferencial</h3>'
    + deriv('Por qué el apego preferencial da ' + f(r'P(k)\propto k^{-3}') + ' (aproximación de campo medio)', '<p>En el modelo de Barabási–Albert, en cada paso ' + f('t') + ' llega un nodo con ' + f('m') + ' aristas que se unen a un nodo existente con probabilidad proporcional a su grado. La suma de grados es ' + f('2mt') + ', así que, tratando ' + f('k_i') + ' como continuo:</p>'
        + F(r'\frac{dk_i}{dt}=m\,\frac{k_i}{2mt}=\frac{k_i}{2t}\quad\Longrightarrow\quad k_i(t)=m\Big(\frac{t}{t_i}\Big)^{1/2},')
        + '<p>donde ' + f('t_i') + ' es cuándo llegó el nodo. Si las llegadas son uniformes en ' + f('[0,t]') + ', ' + f(r'P(k_i<k)=P\big(t_i>m^2t/k^2\big)=1-m^2/k^2') + ', y derivando, ' + f(r'P(k)=2m^2/k^3') + '. Los nodos viejos acumulan conexiones: "el rico se hace más rico".</p>')
    + deriv('Estimador de máxima verosimilitud del exponente', '<p>Para una ley de potencia continua desde ' + f(r'x_{\min}') + ', ' + f(r'p(x)=\frac{\alpha-1}{x_{\min}}\big(\frac{x}{x_{\min}}\big)^{-\alpha}') + ', la log-verosimilitud de ' + f('n') + ' datos es</p>'
        + F(r'\ell(\alpha)=n\ln(\alpha-1)-n\ln x_{\min}-\alpha\sum_i\ln\frac{x_i}{x_{\min}},\qquad \ell^\prime(\alpha)=\frac{n}{\alpha-1}-\sum_i\ln\frac{x_i}{x_{\min}}=0,')
        + F(r'\hat\alpha=1+n\Big[\sum_i\ln\frac{x_i}{x_{\min}}\Big]^{-1},\qquad \mathrm{EE}(\hat\alpha)\approx\frac{\hat\alpha-1}{\sqrt n},')
        + '<p>el error estándar sale de la información de Fisher ' + f(r'-\ell^{\prime\prime}(\alpha)=n/(\alpha-1)^2') + '. Clauset, Shalizi y Newman (2009) mostraron que ajustar una recta a un histograma en escala log-log da estimaciones sesgadas, y propusieron este estimador, elegir ' + f(r'x_{\min}') + ' minimizando la distancia de Kolmogorov–Smirnov, y comparar con alternativas como la log-normal.</p>')
    + '<h3>La paradoja de la amistad</h3><p>Feld (1991) notó que, en promedio, tus amigos tienen más amigos que tú. Si eliges una arista al azar y miras uno de sus extremos, un nodo de grado ' + f('k') + ' aparece con probabilidad proporcional a ' + f('k') + ':</p>'
    + F(r'\mathbb E[\text{grado de un vecino}]=\sum_k k\,\frac{k\,p_k}{\langle k\rangle}=\frac{\langle k^2\rangle}{\langle k\rangle}=\langle k\rangle+\frac{\mathrm{Var}(k)}{\langle k\rangle}\ \ge\ \langle k\rangle.')
    + ojo('Una recta "bonita" en log-log no prueba una ley de potencia: muchas distribuciones (log-normal, exponencial estirada) se ven parecidas en un par de órdenes de magnitud. Con pocos datos, lo honesto es decir "de cola pesada" y comparar modelos con la verosimilitud.'),
    Ej('<p>Genera ' + f(r'G(n{=}300,\ p{=}0{,}02)') + ' con ' + c('rng = np.random.default_rng(0)') + ' (una matriz de uniformes de ' + f(r'300\times300') + ', se usa su triángulo superior) y calcula la transitividad con la fórmula de la traza. '
       'Guarda ' + c('[transitividad, p, grado promedio]') + '.</p>',
       """rng = np.random.default_rng(0)
n, p = 300, 0.02
U = rng.random((n, n))
A = np.triu(U < p, 1); A = (A | A.T).astype(float)
k = A.sum(axis=1)
transitividad = ...
resultado = [transitividad, p, k.mean()]""",
       """rng = np.random.default_rng(0)
n, p = 300, 0.02
U = rng.random((n, n))
A = np.triu(U < p, 1); A = (A | A.T).astype(float)
k = A.sum(axis=1)
transitividad = np.trace(A @ A @ A) / np.sum(k * (k - 1))
resultado = [transitividad, p, k.mean()]""",
       'np.trace(A @ A @ A) / np.sum(k * (k - 1)).', orden=True),
    Ej('<p>Mundo pequeño: con la función dada (anillo de ' + f('n=200') + ', ' + f('k=6') + '), calcula agrupamiento promedio ' + f('C') + ' y distancia promedio ' + f('L') + ' para ' + f(r'\beta=0') + ' y para ' + f(r'\beta\in\{0{,}01;\ 0{,}05;\ 0{,}2\}') + ', cada uno con un generador nuevo '
       + c('np.random.default_rng(1)') + '. Guarda ' + f(r'C(\beta)/C(0)') + ' y ' + f(r'L(\beta)/L(0)') + ' para los tres valores, intercalados: ' + c('[C1, L1, C2, L2, C3, L3]') + '.</p>',
       WS + """C0, L0 = C_y_L(watts_strogatz(200, 6, 0.0, np.random.default_rng(1)))
resultado = []
for beta in [0.01, 0.05, 0.2]:
    C, L = ...
    resultado += [C / C0, L / L0]""",
       WS + """C0, L0 = C_y_L(watts_strogatz(200, 6, 0.0, np.random.default_rng(1)))
resultado = []
for beta in [0.01, 0.05, 0.2]:
    C, L = C_y_L(watts_strogatz(200, 6, beta, np.random.default_rng(1)))
    resultado += [C / C0, L / L0]""",
       'C, L = C_y_L(watts_strogatz(200, 6, beta, np.random.default_rng(1))).', orden=True, pkgs='networkx'),
    '<p>Con ' + f(r'\beta=0{,}05') + ' (unas 30 aristas recableadas de 600) el agrupamiento conserva el 88 % y la distancia baja a menos de un tercio: eso es un mundo pequeño.</p>',
    Ej('<p>Simula 2.000 datos de una ley de potencia con ' + f(r'\alpha=2{,}5') + ' y ' + f(r'x_{\min}=1') + ' por la inversa de la acumulada, ' + f(r'x=(1-U)^{-1/(\alpha-1)}') + ' (con ' + c('rng = np.random.default_rng(0)') + '). '
       'Guarda ' + c('[alfa_mv, error_estandar, alfa_recta]') + ', donde ' + c('alfa_recta') + ' es menos la pendiente de la recta ajustada a log(frecuencia) contra log(centro) de un histograma de 50 intervalos <b>iguales</b> (sin los vacíos).</p>',
       """rng = np.random.default_rng(0)
x = (1 - rng.random(2000)) ** (-1 / 1.5)
alfa_mv = ...
ee = ...
cuenta, bordes = np.histogram(x, bins=50)
centro = (bordes[:-1] + bordes[1:]) / 2; ok = cuenta > 0
alfa_recta = -np.polyfit(np.log(centro[ok]), np.log(cuenta[ok]), 1)[0]
resultado = [alfa_mv, ee, alfa_recta]""",
       """rng = np.random.default_rng(0)
x = (1 - rng.random(2000)) ** (-1 / 1.5)
alfa_mv = 1 + len(x) / np.log(x).sum()
ee = (alfa_mv - 1) / np.sqrt(len(x))
cuenta, bordes = np.histogram(x, bins=50)
centro = (bordes[:-1] + bordes[1:]) / 2; ok = cuenta > 0
alfa_recta = -np.polyfit(np.log(centro[ok]), np.log(cuenta[ok]), 1)[0]
resultado = [alfa_mv, ee, alfa_recta]""",
       'Con x_min = 1, alfa = 1 + n / Σ log x; el error estándar es (alfa − 1)/√n.', orden=True),
    '<p>Máxima verosimilitud da 2,50 ± 0,03; la recta da 2,0, un sesgo enorme: con intervalos iguales casi todos los datos caen en el primero y la cola son intervalos con 0 o 1 dato. Con intervalos logarítmicos y densidad la recta mejora, pero sigue sin dar un error estándar honesto.</p>',
    Ej('<p>La paradoja de la amistad en conoceA (sin dirección, solo clientes con al menos un contacto). Guarda ' + c('[grado promedio, promedio del grado de un vecino (sobre todos los extremos de aristas), <k²>/<k>]') + '.</p>',
       T + """import networkx as nx
k = t[t.predicado == 'conoceA']
G = nx.Graph(zip(k.sujeto, k.objeto))
grados = np.array([d for _, d in G.degree()])
vecino = ...                              # grado de v para cada par (u, v) con v vecino de u
resultado = [grados.mean(), vecino, ...]""",
       T + """import networkx as nx
k = t[t.predicado == 'conoceA']
G = nx.Graph(zip(k.sujeto, k.objeto))
grados = np.array([d for _, d in G.degree()])
vecino = np.mean([G.degree(v) for u in G for v in G[u]])   # grado de v para cada par (u, v) con v vecino de u
resultado = [grados.mean(), vecino, (grados ** 2).mean() / grados.mean()]""",
       'np.mean([G.degree(v) for u in G for v in G[u]]) y (grados**2).mean() / grados.mean().', orden=True, pkgs='networkx'),
    propuestos([
        ('En ' + f('G(n,p)') + ' con ' + f('n=10.000') + ' y ' + f(r'\langle k\rangle=10') + ', estima el agrupamiento y la distancia típica. ¿Qué agrupamiento tendría una red social real de ese tamaño?',
         f(r'p=10/9.999\approx0{,}001') + ', así que ' + f(r'C\approx0{,}001') + '; ' + f(r'\ell\approx\ln10^4/\ln10=4') + '. Una red social real suele tener ' + f('C') + ' entre 0,1 y 0,5: cientos de veces más. Por eso ' + f('G(n,p)') + ' no explica el agrupamiento.'),
        ('Muestra que en un anillo con ' + f('k=4') + ' (cada nodo unido a los 2 más cercanos de cada lado) el agrupamiento local es 1/2 y coincide con la fórmula ' + f(r'3(k-2)/(4(k-1))') + '.',
         'Los vecinos de ' + f('i') + ' son ' + f(r'i\pm1,\ i\pm2') + ': 6 pares. Unidos: ' + f('(i-2,i-1)') + ', ' + f('(i-1,i+1)') + ', ' + f('(i+1,i+2)') + ' (distancia ≤ 2): 3 de 6, ' + f('C=1/2') + '. Fórmula: ' + f(r'3\cdot2/(4\cdot3)=1/2') + '.'),
        ('Una red tiene ' + f(r'\langle k\rangle=4') + ' y ' + f(r'\mathrm{Var}(k)=20') + '. ¿Cuál es el grado promedio de un vecino? ¿Qué implica para una encuesta que pide "nombra a un amigo"?',
         f(r'4+20/4=9') + '. Preguntar por un amigo de alguien elegido al azar encuentra nodos de mucho más grado: sirve para vigilancia de epidemias (los amigos se contagian antes) y obliga a corregir el sesgo si se quiere estimar el grado promedio.'),
    ]),
    check([
        ('¿Por qué G(n, p) tiene poco agrupamiento?', 'Porque que dos vecinos estén unidos tiene probabilidad p, que es muy chica en redes grandes y ralas.'),
        ('¿Qué hace un mundo pequeño en Watts–Strogatz?', 'Pocos atajos al azar bajan mucho las distancias sin destruir el agrupamiento del anillo.'),
        ('¿Por qué no basta una recta en log-log para estimar un exponente?', 'Da estimadores sesgados y sin un error estándar válido; la máxima verosimilitud es consistente y da su error.'),
    ]),
])

# ============================================================ comunidades
SBM = """def sbm(p_in, p_out, semilla=3, n=100):
    # dos bloques de 50 nodos; un par se une con p_in si es del mismo bloque y p_out si no
    rng = np.random.default_rng(semilla)
    g = np.repeat([0, 1], n // 2)
    P = np.where(g[:, None] == g[None, :], p_in, p_out)
    A = np.triu(rng.random((n, n)) < P, 1)
    return (A | A.T).astype(float), g
"""
l_com = Lec('comunidades', 'Comunidades: modularidad, Louvain y método espectral',
            'La modularidad derivada del modelo de configuración, la ganancia al mover un nodo, Louvain, Leiden y sus límites', 'Avanzado', [
    ideas('Una <b>comunidad</b> es un grupo con más aristas adentro de las que se esperarían por azar. La <b>modularidad</b> ' + f('Q') + ' mide ese exceso comparando con un grafo al azar que respeta los grados.',
          '<b>Louvain</b> maximiza ' + f('Q') + ' moviendo nodos uno a uno según una ganancia ' + f(r'\Delta Q') + ' que se calcula en tiempo constante, y luego comprime cada comunidad en un nodo.',
          'Maximizar ' + f('Q') + ' tiene trampas: encuentra "comunidades" incluso en grafos al azar y no ve grupos chicos en redes grandes (límite de resolución).'),
    '<h3>Derivar la modularidad</h3>'
    + deriv('Aristas esperadas en el modelo de configuración', '<p>Corta cada arista por la mitad: el nodo ' + f('i') + ' queda con ' + f('k_i') + ' "medias aristas" y hay ' + f('2m') + ' en total. Si se vuelven a emparejar al azar, '
        'cada media arista de ' + f('i') + ' termina en una de ' + f('j') + ' con probabilidad ' + f(r'k_j/(2m-1)\approx k_j/2m') + '. Sumando las ' + f('k_i') + ' de ' + f('i') + ', el número esperado de aristas entre ' + f('i') + ' y ' + f('j') + ' es '
        + f(r'P_{ij}=k_ik_j/2m') + '. La modularidad suma el exceso observado sobre lo esperado, dentro de las comunidades:</p>'
        + F(r'Q=\frac{1}{2m}\sum_{i,j}\Big(A_{ij}-\frac{k_ik_j}{2m}\Big)\delta(c_i,c_j)=\sum_{c}\Big[\frac{L_c}{m}-\Big(\frac{D_c}{2m}\Big)^2\Big],')
        + '<p>donde ' + f('L_c') + ' son las aristas internas de ' + f('c') + ' y ' + f(r'D_c=\sum_{i\in c}k_i') + '. La segunda forma sale de que ' + f(r'\sum_{i,j\in c}A_{ij}=2L_c') + ' y ' + f(r'\sum_{i,j\in c}k_ik_j=D_c^2') + '. '
          'Con una sola comunidad, ' + f('L=m') + ' y ' + f('D=2m') + ': ' + f('Q=0') + '. Siempre ' + f('Q<1') + ', y en la práctica valores sobre 0,3 suelen leerse como estructura apreciable.</p>')
    + deriv('Ganancia al mover un nodo de A a B', '<p>Sea ' + f(r'k_{i,A}') + ' el número de aristas de ' + f('i') + ' hacia el resto de ' + f('A') + ', ' + f(r'k_{i,B}') + ' hacia ' + f('B') + ', ' + f(r'\Sigma_A') + ' la suma de grados de ' + f('A') + ' sin ' + f('i') + ' y ' + f(r'\Sigma_B') + ' la de ' + f('B') + '. '
        'Al mover ' + f('i') + ', ' + f('L_A') + ' baja en ' + f(r'k_{i,A}') + ', ' + f('L_B') + ' sube en ' + f(r'k_{i,B}') + ', y ' + f('k_i') + ' pasa de ' + f('D_A') + ' a ' + f('D_B') + ':</p>'
        + F(r'\Delta Q=\frac{k_{i,B}-k_{i,A}}{m}-\frac{(\Sigma_A)^2+(\Sigma_B+k_i)^2-(\Sigma_A+k_i)^2-\Sigma_B^2}{4m^2}=\frac{k_{i,B}-k_{i,A}}{m}-\frac{k_i(\Sigma_B-\Sigma_A)}{2m^2}.')
        + '<p>Solo hace falta saber los vecinos de ' + f('i') + ' y dos sumas por comunidad: por eso cada movimiento cuesta lo que el grado de ' + f('i') + '.</p>')
    + receta('Louvain (Blondel y coautores, 2008)', [
        'Parte con cada nodo en su propia comunidad.',
        '<b>Fase local</b>: recorre los nodos y mueve cada uno a la comunidad vecina con mayor ' + f(r'\Delta Q>0') + '. Repite hasta que ningún movimiento mejore.',
        '<b>Agregación</b>: cada comunidad se vuelve un nodo; las aristas entre comunidades se suman como pesos y las internas como lazos.',
        'Repite las dos fases sobre el grafo comprimido hasta que no cambie. Resultado: una jerarquía de particiones.'])
    + '<p>Traag, Waltman y van Eck (2019) mostraron que Louvain puede dejar comunidades mal conectadas, incluso partidas en dos; su algoritmo <b>Leiden</b> agrega una fase de refinamiento que lo impide. '
      'Para dos grupos hay una vía espectral (Newman, 2006): con ' + f(r's_i=\pm1') + ', ' + f(r'\delta(c_i,c_j)=(1+s_is_j)/2') + ' y, como las filas de ' + f(r'B=A-\mathbf k\mathbf k^\top/2m') + ' suman cero, '
      + f(r'Q=\frac{1}{4m}\mathbf s^\top B\mathbf s') + '. Relajando ' + f(r'\mathbf s') + ' a valores reales con norma fija, el óptimo es el vector propio principal de ' + f('B') + ' (cociente de Rayleigh), y su signo da los grupos.</p>'
    + ojo('Un ' + f('Q') + ' alto no prueba que haya comunidades: Guimerà, Sales-Pardo y Amaral (2004) mostraron que grafos completamente al azar tienen particiones con modularidad sorprendentemente alta. '
          'Además, Fortunato y Barthélemy (2007) probaron el <b>límite de resolución</b>: al maximizar ' + f('Q') + ', grupos con un número de aristas internas del orden de ' + f(r'\sqrt{m}') + ' o menor pueden quedar fusionados aunque sean muy densos. '
          'Compara siempre contra grafos al azar con los mismos grados y, si tienes etiquetas, contra ellas.'),
    demo(SBM + """import networkx as nx
A, g = sbm(0.15, 0.02)
G = nx.from_numpy_array(A)
grupos = nx.community.louvain_communities(G, seed=0)
print('tamaños Louvain:', sorted(len(x) for x in grupos), '  Q:', round(nx.community.modularity(G, grupos), 4))
print('Q de la partición verdadera:', round(nx.community.modularity(G, [set(np.where(g == 0)[0]), set(np.where(g == 1)[0])]), 4))""",
         'Louvain de NetworkX sobre un grafo con dos bloques plantados. ¿Encuentra los dos bloques? ¿Su Q es mayor o menor que el de la partición verdadera?', pkgs='networkx'),
    Ej('<p>Calcula la modularidad de la partición verdadera de un grafo de dos bloques con la forma ' + f(r'\sum_c[L_c/m-(D_c/2m)^2]') + ' y compárala con la forma matricial. Guarda ' + c('[Q_bloques, Q_matricial]') + '.</p>',
       SBM + """A, g = sbm(0.15, 0.02)
k = A.sum(axis=1); m = A.sum() / 2
Q_bloques = 0.0
for c in [0, 1]:
    en_c = g == c
    L_c = A[np.ix_(en_c, en_c)].sum() / 2
    D_c = ...
    Q_bloques += ...
B = A - np.outer(k, k) / (2 * m)
Q_matricial = (B * (g[:, None] == g[None, :])).sum() / (2 * m)
resultado = [Q_bloques, Q_matricial]""",
       SBM + """A, g = sbm(0.15, 0.02)
k = A.sum(axis=1); m = A.sum() / 2
Q_bloques = 0.0
for c in [0, 1]:
    en_c = g == c
    L_c = A[np.ix_(en_c, en_c)].sum() / 2
    D_c = k[en_c].sum()
    Q_bloques += L_c / m - (D_c / (2 * m)) ** 2
B = A - np.outer(k, k) / (2 * m)
Q_matricial = (B * (g[:, None] == g[None, :])).sum() / (2 * m)
resultado = [Q_bloques, Q_matricial]""",
       'D_c = k[en_c].sum(); suma L_c/m − (D_c/2m)².', orden=True),
    Ej('<p>Implementa la ganancia ' + f(r'\Delta Q') + ' de mover el nodo 0 desde su bloque (0) al bloque 1, y compárala con recalcular ' + f('Q') + ' antes y después. Guarda ' + c('[dQ_formula, dQ_recalculado]') + '.</p>',
       SBM + """A, g = sbm(0.15, 0.02)
k = A.sum(axis=1); m = A.sum() / 2
B = A - np.outer(k, k) / (2 * m)
Q = lambda lab: (B * (lab[:, None] == lab[None, :])).sum() / (2 * m)
i = 0
k_iA = A[i, g == 0].sum() - A[i, i]          # aristas hacia el resto de su bloque
k_iB = A[i, g == 1].sum()
S_A = k[g == 0].sum() - k[i]                 # grados de A sin i
S_B = k[g == 1].sum()
dQ = ...
nuevo = g.copy(); nuevo[i] = 1
resultado = [dQ, Q(nuevo) - Q(g)]""",
       SBM + """A, g = sbm(0.15, 0.02)
k = A.sum(axis=1); m = A.sum() / 2
B = A - np.outer(k, k) / (2 * m)
Q = lambda lab: (B * (lab[:, None] == lab[None, :])).sum() / (2 * m)
i = 0
k_iA = A[i, g == 0].sum() - A[i, i]          # aristas hacia el resto de su bloque
k_iB = A[i, g == 1].sum()
S_A = k[g == 0].sum() - k[i]                 # grados de A sin i
S_B = k[g == 1].sum()
dQ = (k_iB - k_iA) / m - k[i] * (S_B - S_A) / (2 * m ** 2)
nuevo = g.copy(); nuevo[i] = 1
resultado = [dQ, Q(nuevo) - Q(g)]""",
       'dQ = (k_iB − k_iA)/m − k_i (S_B − S_A)/(2m²).', orden=True),
    Ej('<p>Bisección espectral: separa en dos grupos según el signo del vector propio principal de ' + f('B') + ' y mide la exactitud contra los bloques verdaderos (como el signo es arbitrario, toma el máximo entre ' + f('a') + ' y ' + f('1-a') + '). '
       'Hazlo en un caso fácil (' + f(r'p_{in}=0{,}15,\ p_{out}=0{,}02') + ') y uno difícil (' + f(r'p_{in}=0{,}10,\ p_{out}=0{,}05') + '). Guarda ' + c('[exactitud_facil, exactitud_dificil, Q_verdadera_dificil, Q_espectral_dificil]') + '.</p>',
       SBM + """def biseccion(A, g):
    k = A.sum(axis=1); m = A.sum() / 2
    B = A - np.outer(k, k) / (2 * m)
    w, V = np.linalg.eigh(B)                  # valores propios de menor a mayor
    grupo = ...                               # True donde el vector propio principal es positivo
    a = (grupo == (g == 0)).mean()
    Q = lambda lab: (B * (lab[:, None] == lab[None, :])).sum() / (2 * m)
    return max(a, 1 - a), Q(g), Q(grupo.astype(int))
fac, dif = biseccion(*sbm(0.15, 0.02)), biseccion(*sbm(0.10, 0.05))
resultado = [fac[0], dif[0], dif[1], dif[2]]""",
       SBM + """def biseccion(A, g):
    k = A.sum(axis=1); m = A.sum() / 2
    B = A - np.outer(k, k) / (2 * m)
    w, V = np.linalg.eigh(B)                  # valores propios de menor a mayor
    grupo = V[:, -1] > 0                      # True donde el vector propio principal es positivo
    a = (grupo == (g == 0)).mean()
    Q = lambda lab: (B * (lab[:, None] == lab[None, :])).sum() / (2 * m)
    return max(a, 1 - a), Q(g), Q(grupo.astype(int))
fac, dif = biseccion(*sbm(0.15, 0.02)), biseccion(*sbm(0.10, 0.05))
resultado = [fac[0], dif[0], dif[1], dif[2]]""",
       'eigh ordena de menor a mayor: el principal es la última columna, V[:, -1].', orden=True),
    '<p>En el caso fácil recupera los bloques sin un error. En el difícil acierta apenas más que una moneda, y sin embargo su partición tiene <b>más</b> modularidad que la verdadera: '
    'el método encontró una partición que explota el ruido. Por eso un ' + f('Q') + ' alto, solo, no valida comunidades.</p>',
    propuestos([
        ('Dos triángulos unidos por una arista (' + f('m=7') + '). Calcula ' + f('Q') + ' de la partición en los dos triángulos.',
         'Cada triángulo: ' + f('L_c=3') + ', grados 2, 2, 3, así que ' + f('D_c=7') + '. ' + f(r'Q=2\big[\tfrac37-\big(\tfrac{7}{14}\big)^2\big]=2(0{,}4286-0{,}25)=0{,}357') + '.'),
        ('Muestra que ' + f(r'\sum_jB_{ij}=0') + ' y úsalo para probar que ' + f(r'Q=\frac{1}{4m}\mathbf s^\top B\mathbf s') + ' con dos grupos.',
         f(r'\sum_jB_{ij}=k_i-k_i\frac{\sum_jk_j}{2m}=k_i-k_i=0') + '. Con ' + f(r'\delta=(1+s_is_j)/2') + ': ' + f(r'Q=\frac1{4m}\big[\sum_{ij}B_{ij}+\sum_{ij}B_{ij}s_is_j\big]=\frac1{4m}\mathbf s^\top B\mathbf s') + ', porque la primera suma es cero.'),
        ('Un anillo de 30 cliques de 5 nodos, cada una unida a la siguiente por una arista. Compara ' + f('Q') + ' de separar las 30 cliques con la de juntarlas de a pares. ¿Qué dice esto del límite de resolución?',
         'Cada clique: 10 aristas internas, ' + f('D_c=22') + ' (4·5 + 2). ' + f(r'm=300+30=330') + '. Separadas: ' + f(r'Q=30[10/330-(22/660)^2]=0{,}9091-0{,}0333=0{,}8758') + '. '
         'Por pares (15 grupos, 21 aristas internas, ' + f('D=44') + '): ' + f(r'Q=15[21/330-(44/660)^2]=0{,}9545-0{,}0667=0{,}8879') + '. Juntar pares <b>sube</b> ' + f('Q') + ' aunque cada clique es una comunidad perfecta: con ' + f('m') + ' grande, el término esperado de cada clique es tan chico que fusionarlas sale más barato que lo que se pierde. Es el ejemplo de Fortunato y Barthélemy.'),
    ]),
    check([
        ('¿Con qué grafo al azar compara la modularidad?', 'Con el modelo de configuración, que mantiene los grados: k_i k_j / 2m aristas esperadas entre i y j.'),
        ('¿Por qué Louvain es rápido?', 'Porque la ganancia de mover un nodo se calcula con sus vecinos y dos sumas por comunidad, y la agregación reduce el grafo en cada nivel.'),
        ('¿Qué es el límite de resolución?', 'Que al maximizar la modularidad, comunidades chicas en una red grande pueden quedar fusionadas aunque estén bien definidas.'),
    ]),
])

# ============================================================ difusión
CASC = T + """from collections import deque
k = t[t.predicado == 'conoceA']
nodos = sorted(set(k.sujeto) | set(k.objeto), key=lambda s: int(s[3:]))   # los 57 clientes con contactos
idx = {v: i for i, v in enumerate(nodos)}
n = len(nodos)
E = np.array([[idx[a], idx[b]] for a, b in zip(k.sujeto, k.objeto)])      # aristas (sin dirección)
m = len(E)
"""
l_dif = Lec('difusion', 'Difusión en redes: cascada independiente e influencia',
            'El modelo de cascada independiente, grafos de aristas vivas, submodularidad, el algoritmo voraz con garantía (1 − 1/e) y el umbral epidémico', 'Avanzado', [
    ideas('En el modelo de <b>cascada independiente</b>, cada nodo que se activa tiene una sola oportunidad de activar a cada vecino, con probabilidad ' + f('p') + '.',
          'Lanzar todas las monedas por adelantado da lo mismo: los activados son los nodos alcanzables por aristas "vivas". Con eso, la influencia esperada ' + f(r'\sigma(S)') + ' es <b>submodular</b> y el algoritmo voraz garantiza al menos ' + f(r'1-1/e\approx63\,\%') + ' del óptimo.',
          'Una cascada se vuelve grande solo si cada activado activa, en promedio, a más de uno: eso define un <b>umbral</b> que depende de la varianza de los grados.'),
    '<h3>Cascada independiente y aristas vivas</h3><p>Se parte de un conjunto semilla ' + f('S') + '. En cada ronda, cada nodo recién activado ' + f('u') + ' intenta activar a cada vecino inactivo ' + f('v') + ' con probabilidad ' + f('p_{uv}') + ', una sola vez. '
    'El proceso termina cuando una ronda no activa a nadie. La <b>influencia</b> ' + f(r'\sigma(S)') + ' es el número esperado de activados al final.</p>'
    + deriv('Equivalencia con un grafo de aristas vivas (Kempe, Kleinberg y Tardos, 2003)', '<p>Cada arista se usa a lo más una vez y cada intento es una moneda independiente. Da igual lanzar la moneda de ' + f('(u,v)') + ' cuando ' + f('u') + ' se activa o antes de empezar: '
        'la distribución conjunta de las monedas que importan es la misma. Si se lanzan todas antes, la arista queda <b>viva</b> con probabilidad ' + f('p_{uv}') + ', y un nodo termina activo si y solo si hay un camino de aristas vivas desde ' + f('S') + '. Así:</p>'
        + F(r'\sigma(S)=\mathbb E_X\big[\,|R_X(S)|\,\big],\qquad R_X(S)=\{v:\ v\text{ alcanzable desde }S\text{ en el grafo vivo }X\}.')
        + '<p>Esto da un algoritmo de Monte Carlo: sortear ' + f('R') + ' grafos vivos, contar alcanzables con una BFS y promediar. Como ' + f('|R_X(S)|\\in[0,n]') + ', por Hoeffding ' + f(r'P(|\hat\sigma-\sigma|\ge\varepsilon)\le2e^{-2R\varepsilon^2/n^2}') + '.</p>')
    + deriv('Submodularidad y la garantía del algoritmo voraz', '<p>Fijo un grafo vivo ' + f('X') + ', ' + f(r'f_X(S)=\big|\bigcup_{v\in S}R_X(v)\big|') + ' es una función de <b>cobertura</b>. Agregar ' + f('v') + ' a ' + f('S') + ' suma los nodos de ' + f('R_X(v)') + ' que aún no estaban cubiertos:</p>'
        + F(r'f_X(S\cup\{v\})-f_X(S)=\Big|R_X(v)\setminus\bigcup_{u\in S}R_X(u)\Big|,')
        + '<p>que solo puede achicarse si ' + f('S') + ' crece: rendimientos decrecientes, eso es submodularidad. ' + f(r'\sigma') + ' es un promedio con pesos positivos de funciones submodulares y monótonas, así que también lo es. '
          'Nemhauser, Wolsey y Fisher (1978) probaron que, para maximizar una función así con ' + f('|S|\\le K') + ', elegir en cada paso el nodo de mayor ganancia logra ' + f(r'\sigma(S_{\text{voraz}})\ge(1-1/e)\,\sigma(S^*)') + '. '
          'Encontrar el óptimo exacto es NP-difícil, así que esta garantía es muy valiosa.</p>')
    + deriv('Umbral epidémico en el modelo de configuración', '<p>Sigue una arista hasta un nodo: llega con probabilidad proporcional a su grado, y le quedan ' + f('k-1') + ' aristas para seguir (el grado "en exceso"). En promedio, ' + f(r'\frac{\sum k(k-1)p_k}{\langle k\rangle}=\frac{\langle k^2\rangle-\langle k\rangle}{\langle k\rangle}') + '. '
        'Cada una transmite con probabilidad ' + f('p') + ', así que cada activado produce en promedio</p>'
        + F(r'R=p\,\frac{\langle k^2\rangle-\langle k\rangle}{\langle k\rangle}\qquad\text{nuevos activados, y hay cascada grande si } R>1:\quad p_c=\frac{\langle k\rangle}{\langle k^2\rangle-\langle k\rangle}.')
        + '<p>Es un proceso de ramificación: si ' + f('R<1') + ' las cascadas se apagan solas. Newman (2002) derivó este umbral para epidemias en redes. Si los grados tienen cola pesada, ' + f(r'\langle k^2\rangle') + ' es enorme y el umbral casi desaparece: unos pocos nodos muy conectados sostienen la difusión.</p>')
    + '<p>Hay otros modelos: el de <b>umbral lineal</b> (un nodo se activa cuando la suma de pesos de sus vecinos activos supera un umbral al azar, que también es submodular) y los modelos epidémicos SIR y SIS, donde los nodos se recuperan.</p>'
    + ojo('El voraz necesita estimar ' + f(r'\sigma') + ' muchas veces. Usa los <b>mismos</b> grafos vivos para todos los candidatos (números aleatorios comunes): así las comparaciones no dependen del ruido de sorteos distintos. '
          'Y elegir semillas por grado alto suele ser peor que el voraz, porque los nodos de más grado tienden a estar juntos y sus cascadas se solapan.'),
    Ej('<p>Estima ' + f(r'\sigma(\{\text{cli1}\})') + ' con ' + f('p=0{,}3') + ' y 2.000 grafos vivos (' + c('rng = np.random.default_rng(0)') + ', una fila de uniformes por simulación, una columna por arista en el orden de ' + c('E') + '). '
       'Completa el grafo vivo (cada arista viva sirve en las dos direcciones) y guarda ' + c('[sigma, error estándar]') + '.</p>',
       CASC + """rng = np.random.default_rng(0)
R, p = 2000, 0.3
vivas = rng.random((R, m)) < p
def alcance(semillas, viva):
    ady = [[] for _ in range(n)]
    for a, b in E[viva]:
        ...                                # arista viva en las dos direcciones
    vistos, cola = set(semillas), deque(semillas)
    while cola:                            # termina: cada nodo entra una vez
        u = cola.popleft()
        for w in ady[u]:
            if w not in vistos:
                vistos.add(w); cola.append(w)
    return len(vistos)
tam = np.array([alcance([idx['cli1']], vivas[r]) for r in range(R)])
resultado = [tam.mean(), tam.std() / np.sqrt(R)]""",
       CASC + """rng = np.random.default_rng(0)
R, p = 2000, 0.3
vivas = rng.random((R, m)) < p
def alcance(semillas, viva):
    ady = [[] for _ in range(n)]
    for a, b in E[viva]:
        ady[a].append(b); ady[b].append(a)
    vistos, cola = set(semillas), deque(semillas)
    while cola:                            # termina: cada nodo entra una vez
        u = cola.popleft()
        for w in ady[u]:
            if w not in vistos:
                vistos.add(w); cola.append(w)
    return len(vistos)
tam = np.array([alcance([idx['cli1']], vivas[r]) for r in range(R)])
resultado = [tam.mean(), tam.std() / np.sqrt(R)]""",
       'ady[a].append(b); ady[b].append(a).', orden=True),
    Ej('<p>Algoritmo voraz con 200 grafos vivos comunes (' + c('rng = np.random.default_rng(1)') + ', ' + f('p=0{,}3') + '). Ya está calculado ' + c('alc[r, v, w]') + ' (si ' + f('w') + ' es alcanzable desde ' + f('v') + ' en el grafo vivo ' + f('r') + '). '
       'Elige 3 semillas, cada vez la de mayor ' + f(r'\hat\sigma(S\cup\{v\})') + ', y compáralas con los 3 nodos de más grado. Guarda ' + c('[semilla1, semilla2, semilla3, sigma_voraz, sigma_grado]') + '.</p>',
       CASC + """import networkx as nx
rng = np.random.default_rng(1)
R, p = 200, 0.3
vivas = rng.random((R, m)) < p
alc = np.zeros((R, n, n), dtype=bool)
for r in range(R):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(E[vivas[r]])
    for comp in nx.connected_components(G):
        cc = list(comp); alc[r][np.ix_(cc, cc)] = True
cubiertos, semillas = np.zeros((R, n), dtype=bool), []
for _ in range(3):
    ganancia = np.array([... for v in range(n)])   # sigma estimada de S ∪ {v}
    v = int(np.argmax(ganancia))
    semillas.append(v); cubiertos |= alc[:, v, :]
grado = np.bincount(E.ravel(), minlength=n)
por_grado = np.zeros((R, n), dtype=bool)
for v in np.argsort(-grado)[:3]:
    por_grado |= alc[:, v, :]
resultado = [nodos[v] for v in semillas] + [cubiertos.sum(1).mean(), por_grado.sum(1).mean()]""",
       CASC + """import networkx as nx
rng = np.random.default_rng(1)
R, p = 200, 0.3
vivas = rng.random((R, m)) < p
alc = np.zeros((R, n, n), dtype=bool)
for r in range(R):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(E[vivas[r]])
    for comp in nx.connected_components(G):
        cc = list(comp); alc[r][np.ix_(cc, cc)] = True
cubiertos, semillas = np.zeros((R, n), dtype=bool), []
for _ in range(3):
    ganancia = np.array([(cubiertos | alc[:, v, :]).sum(axis=1).mean() for v in range(n)])   # sigma estimada de S ∪ {v}
    v = int(np.argmax(ganancia))
    semillas.append(v); cubiertos |= alc[:, v, :]
grado = np.bincount(E.ravel(), minlength=n)
por_grado = np.zeros((R, n), dtype=bool)
for v in np.argsort(-grado)[:3]:
    por_grado |= alc[:, v, :]
resultado = [nodos[v] for v in semillas] + [cubiertos.sum(1).mean(), por_grado.sum(1).mean()]""",
       '(cubiertos | alc[:, v, :]).sum(axis=1).mean(): la cobertura promedio si agregas v.', orden=True, pkgs='networkx'),
    '<p>El voraz elige cli12, cli7 y cli25 y alcanza unos 17,5 clientes; los tres de más grado (cli12, cli7 y cli17) alcanzan 16,6: cli17 está a dos pasos de cada uno de los otros dos y su cascada se solapa con las de ellos, mientras que cli25 está a tres pasos de ambos.</p>',
    Ej('<p>Calcula el umbral ' + f(r'p_c=\langle k\rangle/(\langle k^2\rangle-\langle k\rangle)') + ' de la red conoceA y el número promedio de nuevos activados por activado, ' + f('R') + ', con ' + f('p=0{,}3') + '. Guarda ' + c('[p_c, R]') + '.</p>',
       CASC + "k_ = np.bincount(E.ravel(), minlength=n).astype(float)   # grados\np_c = ...\nR = ...\nresultado = [p_c, R]",
       CASC + "k_ = np.bincount(E.ravel(), minlength=n).astype(float)   # grados\np_c = k_.mean() / ((k_ ** 2).mean() - k_.mean())\nR = 0.3 * ((k_ ** 2).mean() - k_.mean()) / k_.mean()\nresultado = [p_c, R]",
       'p_c = ⟨k⟩ / (⟨k²⟩ − ⟨k⟩) y R = p (⟨k²⟩ − ⟨k⟩) / ⟨k⟩ = p / p_c.', orden=True),
    '<p>Con ' + f('p=0{,}3') + ' estamos justo bajo el umbral (' + f(r'R\approx0{,}87') + '): por eso una sola semilla alcanza en promedio menos de 6 clientes de 57. En una red tan chica el umbral es borroso, pero la tendencia se ve si repites el primer ejercicio con ' + f('p=0{,}5') + '.</p>',
    propuestos([
        ('En un camino ' + f(r'a-b-c') + ' con ' + f('p=0{,}5') + ' en cada arista, calcula ' + f(r'\sigma(\{a\})') + ', ' + f(r'\sigma(\{b\})') + ' y ' + f(r'\sigma(\{a,c\})') + '.',
         f(r'\sigma(\{a\})=1+0{,}5+0{,}25=1{,}75') + ' (b con 0,5; c solo si las dos aristas viven). ' + f(r'\sigma(\{b\})=1+0{,}5+0{,}5=2') + '. ' + f(r'\sigma(\{a,c\})=2+P(b)=2+(1-0{,}5^2)=2{,}75') + '.'),
        ('Usa el ejercicio anterior para verificar submodularidad: compara la ganancia de agregar ' + f('c') + ' a ' + f(r'\{a\}') + ' con la de agregar ' + f('c') + ' al vacío.',
         'Al vacío: ' + f(r'\sigma(\{c\})=1{,}75') + '. A ' + f(r'\{a\}') + ': ' + f(r'2{,}75-1{,}75=1') + '. La ganancia baja de 1,75 a 1 porque parte de lo que ' + f('c') + ' alcanzaría ya lo cubre ' + f('a') + '.'),
        ('¿Cuántas simulaciones necesitas para que ' + f(r'\hat\sigma') + ' esté a menos de 1 nodo del valor real con probabilidad 95 %, en una red de ' + f('n=57') + '? Compara con lo que sugiere el error estándar del primer ejercicio.',
         'Hoeffding: ' + f(r'2e^{-2R/57^2}\le0{,}05\Rightarrow R\ge\frac{57^2\ln40}{2}\approx5.993') + '. Con el error estándar observado (desviación ≈ 6,2): ' + f(r'1{,}96\cdot6{,}2/\sqrt R\le1\Rightarrow R\approx150') + '. Hoeffding es mucho más conservador porque supone el peor caso de varianza.'),
    ]),
    check([
        ('¿Por qué se pueden lanzar todas las monedas antes de empezar?', 'Porque cada arista se intenta a lo más una vez y los intentos son independientes: la distribución de quién termina activo no cambia.'),
        ('¿Qué propiedad hace que el voraz tenga garantía?', 'Que la influencia esperada es monótona y submodular (rendimientos decrecientes).'),
        ('¿Qué pasa con el umbral epidémico si los grados son muy desiguales?', 'Baja mucho: ⟨k²⟩ crece y basta una probabilidad de contagio pequeña para una cascada grande.'),
    ]),
])

# ============================================================ problemas tipo control
l_ctl = Lec('controles-web', 'Problemas tipo control', 'Problemas integradores con pauta completa: consultas e inferencia, PageRank y estructura de redes', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones, como en un control. Resuélvelos en papel antes de abrir la pauta.</p>',
    control('Problema 1: consultas e inferencia a mano',
        '<p>Un grafo tiene las tripletas: (ana, tipo, Cliente), (beto, tipo, Cliente), (caro, tipo, Cliente), (ana, viveEn, Ñuñoa), (beto, viveEn, Maipú), (ana, compro, libro1), (caro, compro, libro1), (caro, compro, taza3), '
        '(libro1, tipo, Libro), (taza3, tipo, Hogar). El esquema agrega (Libro, subClaseDe, Producto), (Hogar, subClaseDe, Producto), (compro, rango, Producto) y (viveEn, rango, Comuna).</p>'
        '<ol type="a"><li>Evalúa ' + c('SELECT ?c ?com WHERE { ?c :tipo :Cliente OPTIONAL { ?c :viveEn ?com } }') + ' y ' + c('SELECT ?c (COUNT(?p) AS ?n) WHERE { ?c :tipo :Cliente OPTIONAL { ?c :compro ?p } } GROUP BY ?c') + '.</li>'
        '<li>Lista todas las tripletas nuevas del cierre RDFS e indica qué regla produce cada una.</li>'
        '<li>"¿Qué clientes no compraron productos de Hogar?" Responde con mundo cerrado y explica qué se puede decir con mundo abierto.</li>'
        '<li>Si se declara ' + c('viveEn') + ' como propiedad funcional de OWL y se agrega (ana, viveEn, Providencia), ¿qué deduce un razonador OWL? ¿Qué reportaría una forma SHACL "a lo más un viveEn"?</li></ol>',
        '<ol type="a"><li>Primera: (ana, Ñuñoa), (beto, Maipú), (caro, sin valor): el OPTIONAL conserva a caro. Segunda: ana 1, beto 0, caro 2; beto queda con 0 porque ' + c('COUNT(?p)') + ' no cuenta valores faltantes (con ' + c('COUNT(*)') + ' daría 1).</li>'
        '<li>rdfs3 con el rango de compro: (libro1, tipo, Producto) y (taza3, tipo, Producto). rdfs9 con las subclases da las mismas dos (en un conjunto no se repiten). rdfs3 con el rango de viveEn: (Ñuñoa, tipo, Comuna) y (Maipú, tipo, Comuna). No hay cadenas de subclases para rdfs11. Total: 4 tripletas nuevas.</li>'
        '<li>Con mundo cerrado: ana y beto (solo caro compró taza3, que es Hogar). Con mundo abierto no se puede afirmar que no compraron: solo que no hay registro. Una consulta con ' + c('FILTER NOT EXISTS') + ' responde lo primero, asumiendo explícitamente que los datos están completos.</li>'
        '<li>OWL deduce (Ñuñoa, sameAs, Providencia): no hay suposición de nombres únicos, así que no es contradicción. SHACL valida con mundo cerrado y reporta que ana viola la forma. Si además se declarara que comunas distintas son distintas (' + c('owl:AllDifferent') + '), OWL sí encontraría una inconsistencia.</li></ol>'),
    control('Problema 2: PageRank con un nodo colgante',
        '<p>Tres páginas con enlaces ' + f(r'1\to2') + ', ' + f(r'1\to3') + ', ' + f(r'2\to3') + '; la página 3 no enlaza a nadie. Usa ' + f('d=0{,}5') + ' y salto uniforme.</p>'
        '<ol type="a"><li>Escribe ' + f('S') + ' y la matriz de Google ' + f('G') + '.</li><li>Calcula el PageRank exacto.</li>'
        '<li>Partiendo de ' + f(r'\mathbf x_0=\mathbf e_1') + ', haz una iteración del método de potencias, calcula el error en norma 1 y compáralo con la cota ' + f('2d^k') + '.</li>'
        '<li>¿Cuántas iteraciones garantizan un error menor que ' + f(r'10^{-6}') + '?</li></ol>',
        '<ol type="a"><li>' + f(r'S=\begin{pmatrix}0&\tfrac12&\tfrac12\\0&0&1\\\tfrac13&\tfrac13&\tfrac13\end{pmatrix}') + ' (la fila colgante se reemplaza por la uniforme) y ' + f(r'G=0{,}5S+\tfrac{0{,}5}{3}\mathbf 1\mathbf 1^\top=\begin{pmatrix}\tfrac16&\tfrac5{12}&\tfrac5{12}\\\tfrac16&\tfrac16&\tfrac23\\\tfrac13&\tfrac13&\tfrac13\end{pmatrix}') + '.</li>'
        '<li>Las ecuaciones ' + f(r'\pi_j=\tfrac16+0{,}5\sum_i\pi_iS_{ij}') + ' dan ' + f(r'\pi_1=\tfrac16+\tfrac{\pi_3}{6}') + ' y ' + f(r'\pi_2=\tfrac16+\tfrac{\pi_1}{4}+\tfrac{\pi_3}{6}=\tfrac5{24}+\tfrac{5\pi_3}{24}') + '. Con ' + f(r'\sum\pi_i=1') + ': '
        + f(r'\tfrac9{24}+\pi_3\tfrac{33}{24}=1') + ', así que ' + f(r'\pi_3=\tfrac{15}{33}') + ', ' + f(r'\pi_1=\tfrac{8}{33}') + ', ' + f(r'\pi_2=\tfrac{10}{33}') + ', es decir ' + f(r'(0{,}242;\ 0{,}303;\ 0{,}455)') + '. La página 3 gana: recibe de 1 y de 2.</li>'
        '<li>' + f(r'\mathbf x_1^\top=\mathbf e_1^\top G=(\tfrac16;\ \tfrac5{12};\ \tfrac5{12})') + '. Error: ' + f(r'|0{,}167-0{,}242|+|0{,}417-0{,}303|+|0{,}417-0{,}455|\approx0{,}227') + ', bajo la cota ' + f(r'2\cdot0{,}5=1') + ' (de hecho bajo ' + f(r'0{,}5\lVert\mathbf x_0-\boldsymbol\pi\rVert_1=0{,}5\cdot1{,}515=0{,}758') + ').</li>'
        '<li>' + f(r'2\cdot0{,}5^k<10^{-6}') + ' exige ' + f(r'k>\log_2(2\cdot10^6)\approx20{,}9') + ': 21 iteraciones.</li></ol>'),
    control('Problema 3: estructura de una red chica',
        '<p>Dos triángulos ' + f(r'\{a,b,c\}') + ' y ' + f(r'\{d,e,f\}') + ' unidos por la arista ' + f('c-d') + ' (' + f('n=6') + ', ' + f('m=7') + ').</p>'
        '<ol type="a"><li>Calcula el coeficiente de agrupamiento local de ' + f('c') + ' y la transitividad del grafo.</li>'
        '<li>Calcula la intermediación normalizada de ' + f('c') + '.</li>'
        '<li>Calcula la modularidad de la partición en los dos triángulos.</li>'
        '<li>Calcula con la fórmula la ganancia de mover ' + f('c') + ' al otro grupo y verifícala recalculando ' + f('Q') + '.</li>'
        '<li>Con cascada independiente y ' + f('p=0{,}5') + ' en todas las aristas, ¿cuál es la probabilidad de que una cascada que parte en ' + f('a') + ' llegue a ' + f('d') + '?</li></ol>',
        '<ol type="a"><li>Vecinos de ' + f('c') + ': ' + f('a, b, d') + '; de sus 3 pares solo ' + f('(a,b)') + ' está unido: ' + f('C_c=1/3') + '. Transitividad: 2 triángulos y ' + f(r'\sum\binom{k_i}{2}=1+1+3+3+1+1=10') + ' tríos: ' + f(r'3\cdot2/10=0{,}6') + '.</li>'
        '<li>Por ' + f('c') + ' pasan los únicos caminos más cortos entre ' + f(r'\{a,b\}') + ' y ' + f(r'\{d,e,f\}') + ': 6 pares de ' + f(r'\binom52=10') + ': ' + f('0{,}6') + '.</li>'
        '<li>Cada triángulo tiene ' + f('L=3') + ' y ' + f('D=2+2+3=7') + ': ' + f(r'Q=2[3/7-(7/14)^2]\approx0{,}357') + '.</li>'
        '<li>' + f(r'k_c=3') + ', ' + f(r'k_{c,A}=2') + ', ' + f(r'k_{c,B}=1') + ', ' + f(r'\Sigma_A=7-3=4') + ', ' + f(r'\Sigma_B=7') + ': ' + f(r'\Delta Q=\frac{1-2}{7}-\frac{3(7-4)}{2\cdot49}=-0{,}143-0{,}092=-0{,}235') + '. '
        'Recalculando: ' + f(r'\{a,b\}') + ' tiene ' + f('L=1, D=4') + ' y ' + f(r'\{c,d,e,f\}') + ' tiene ' + f('L=4, D=10') + ': ' + f(r'Q=[1/7-(4/14)^2]+[4/7-(10/14)^2]\approx0{,}122') + ', y ' + f(r'0{,}122-0{,}357=-0{,}235') + '. Mover ' + f('c') + ' empeora: se queda donde está.</li>'
        '<li>Con aristas vivas: ' + f('d') + ' se alcanza si ' + f('c-d') + ' vive y ' + f('a') + ' llega a ' + f('c') + ' (directo, o por ' + f('b') + '). ' + f(r'P(a\leadsto c)=1-(1-0{,}5)(1-0{,}5^2)=1-0{,}5\cdot0{,}75=0{,}625') + '. Total: ' + f(r'0{,}5\cdot0{,}625=0{,}3125') + '.</li></ol>'),
])

# ============================================================ laboratorio
BASE_LAB = T + """import networkx as nx
k = t[t.predicado == 'conoceA']
G = nx.Graph(zip(k.sujeto, k.objeto))        # red social sin dirección (solo clientes con contactos)
"""
COM_LAB = """def Q_espectral(E):
    A = np.zeros((n, n)); A[E[:, 0], E[:, 1]] = 1; A[E[:, 1], E[:, 0]] = 1
    kk = A.sum(1); mm = A.sum() / 2
    B = A - np.outer(kk, kk) / (2 * mm)
    s = np.linalg.eigh(B)[1][:, -1] > 0
    return (B * (s[:, None] == s[None, :])).sum() / (2 * mm)
def barajar(E, rng, intentos=2000):
    # intercambia extremos de pares de aristas: mantiene el grado de cada nodo
    E = E.copy(); hay = set(map(frozenset, E.tolist()))
    for _ in range(intentos):
        i, j = rng.integers(0, len(E), 2)
        a, b = E[i]; c_, d = E[j]
        if len({a, b, c_, d}) < 4 or frozenset((a, d)) in hay or frozenset((c_, b)) in hay:
            continue
        hay -= {frozenset((a, b)), frozenset((c_, d))}; hay |= {frozenset((a, d)), frozenset((c_, b))}
        E[i] = [a, d]; E[j] = [c_, b]
    return E
"""
INF_LAB = """def alcances(R, p, semilla):
    rng = np.random.default_rng(semilla)
    vivas = rng.random((R, m)) < p
    alc = np.zeros((R, n, n), dtype=bool)
    for r in range(R):
        g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(E[vivas[r]])
        for comp in nx.connected_components(g):
            cc = list(comp); alc[r][np.ix_(cc, cc)] = True
    return alc
sigma = lambda alc, S: np.logical_or.reduce([alc[:, v, :] for v in S]).sum(axis=1).mean()
"""
l_lab = Lec('lab-web', 'Laboratorio: una campaña de boca en boca en la red de clientes',
            'Del grafo de tripletas a una decisión: describir la red, compararla con el azar, buscar comunidades y elegir semillas con una evaluación honesta', 'Avanzado', [
    intro_lab('La tienda quiere regalar un producto nuevo a <b>3 clientes</b> para que lo recomienden a sus conocidos. ¿Tiene la red social alguna estructura que aprovechar, a quiénes conviene elegir y cuánto alcance se puede prometer?',
              'armar la red desde las tripletas, comparar agrupamiento y distancias con un grafo al azar, centralidades, modularidad contra grafos barajados con los mismos grados, '
              'el algoritmo voraz para la influencia y separar las simulaciones que eligen de las que evalúan.',
              '<b>Elegir y evaluar con los mismos datos infla el resultado.</b> Igual que en un modelo predictivo, las semillas se eligen con un conjunto de simulaciones y su alcance se reporta con otro, independiente, que se usa una sola vez.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Quédate con la componente gigante ' + c('H') + ' y numera sus nodos por número de cliente. Arma ' + c('E') + ', el arreglo de aristas con índices. Guarda ' + c('[n.º de nodos, n.º de aristas, n.º de componentes de G]') + '.</p>',
             ini="H = ...\nnodos = sorted(H, key=lambda s: int(s[3:]))\nidx = {v: i for i, v in enumerate(nodos)}\nn = len(nodos)\nE = np.array([[idx[a], idx[b]] for a, b in H.edges()])\nm = len(E)\n",
             sol="H = G.subgraph(max(nx.connected_components(G), key=len)).copy()\nnodos = sorted(H, key=lambda s: int(s[3:]))\nidx = {v: i for i, v in enumerate(nodos)}\nn = len(nodos)\nE = np.array([[idx[a], idx[b]] for a, b in H.edges()])\nm = len(E)\n",
             fin='resultado = [n, m, nx.number_connected_components(G)]', pista='H = G.subgraph(max(nx.connected_components(G), key=len)).copy()', orden=True),
        dict(texto='<p>¿Es un "mundo pequeño"? Calcula el agrupamiento promedio y la distancia promedio de ' + c('H') + ', y compáralos con lo que daría un grafo de Erdős–Rényi de la misma densidad: agrupamiento ' + f('p=2m/(n(n-1))') + ' y distancia ' + f(r'\ln n/\ln\langle k\rangle') + '. '
                        'Guarda ' + c('[C, p, L, L_ER]') + '.</p>',
             ini="C = ...\nL = ...\np_er = 2 * m / (n * (n - 1))\nL_er = ...\n",
             sol="C = nx.average_clustering(H)\nL = nx.average_shortest_path_length(H)\np_er = 2 * m / (n * (n - 1))\nL_er = np.log(n) / np.log(2 * m / n)\n",
             fin='resultado = [C, p_er, L, L_er]', pista='⟨k⟩ = 2m/n; usa nx.average_clustering y nx.average_shortest_path_length.', orden=True),
        dict(texto='<p>El agrupamiento es incluso <b>menor</b> que el de un grafo al azar y la distancia se parece a la del azar: no hay cierre de triángulos. Sigamos con las centralidades. '
                        'Guarda los 3 clientes de más grado, de más intermediación y de más PageRank (' + f('d=0{,}85') + '), cada lista de mayor a menor (desempata por número de cliente): 9 nombres en total.</p>',
             ini="top3 = lambda d: sorted(d, key=lambda v: (-d[v], int(v[3:])))[:3]\ngrado = dict(H.degree())\nbetw = ...\npr = ...\n",
             sol="top3 = lambda d: sorted(d, key=lambda v: (-d[v], int(v[3:])))[:3]\ngrado = dict(H.degree())\nbetw = nx.betweenness_centrality(H)\npr = nx.pagerank(H, alpha=0.85)\n",
             fin='resultado = top3(grado) + top3(betw) + top3(pr)', pista='nx.betweenness_centrality(H) y nx.pagerank(H, alpha=0.85).', orden=True),
        dict(texto='<p>¿Hay comunidades? Calcula la modularidad de la bisección espectral de la red real y la de 20 versiones barajadas que mantienen el grado de cada nodo (' + c('rng = np.random.default_rng(0)') + ', una tras otra). '
                        'Guarda ' + c('[Q_real, promedio Q_barajadas, fracción de barajadas con Q mayor o igual a la real]') + '. Esa fracción es un valor p empírico.</p>',
             ini=COM_LAB + "q_real = Q_espectral(E)\nrng = np.random.default_rng(0)\nq_baraj = ...\n",
             sol=COM_LAB + "q_real = Q_espectral(E)\nrng = np.random.default_rng(0)\nq_baraj = np.array([Q_espectral(barajar(E, rng)) for _ in range(20)])\n",
             fin='resultado = [q_real, q_baraj.mean(), (q_baraj >= q_real).mean()]', pista='Una lista por comprensión: Q_espectral(barajar(E, rng)) 20 veces.', orden=True, rt=0.01),
        dict(texto='<p>Las barajadas tienen tanta modularidad como la red real: no hay comunidades más allá del azar. Ahora la campaña, con cascada independiente y ' + f('p=0{,}3') + '. '
                        'Elige 3 semillas con el voraz sobre 200 grafos vivos de <b>selección</b> (semilla 1) y evalúa con 1.000 grafos vivos <b>nuevos</b> (semilla 2), que se usan solo aquí. '
                        'Guarda ' + c('[semillas (3 nombres), sigma en selección, sigma en evaluación, sigma en evaluación de los 3 de más grado]') + '.</p>',
             ini=INF_LAB + """sel, ev = alcances(200, 0.3, 1), alcances(1000, 0.3, 2)
cub, sem = np.zeros((200, n), dtype=bool), []
for _ in range(3):
    gan = ...
    v = int(np.argmax(gan)); sem.append(v); cub |= sel[:, v, :]
por_grado = [idx[v] for v in top3(grado)]
""",
             sol=INF_LAB + """sel, ev = alcances(200, 0.3, 1), alcances(1000, 0.3, 2)
cub, sem = np.zeros((200, n), dtype=bool), []
for _ in range(3):
    gan = np.array([(cub | sel[:, v, :]).sum(axis=1).mean() for v in range(n)])
    v = int(np.argmax(gan)); sem.append(v); cub |= sel[:, v, :]
por_grado = [idx[v] for v in top3(grado)]
""",
             fin='resultado = [nodos[v] for v in sem] + [sigma(sel, sem), sigma(ev, sem), sigma(ev, por_grado)]', pista='gan[v] = (cub | sel[:, v, :]).sum(axis=1).mean(), como en la lección de difusión.', orden=True, rt=0.01),
        dict(texto='<p>El alcance medido con las mismas simulaciones que eligieron es algo optimista (17,1 contra 16,8): el voraz aprovecha el ruido de esas 200 muestras. '
                        'Último paso: nadie sabe cuánto vale ' + f('p') + '. Evalúa las semillas elegidas con 500 grafos vivos nuevos (semilla 3) para ' + f('p=0{,}2') + ' y ' + f('p=0{,}4') + '. Guarda ' + c('[sigma_0,2, sigma_0,4]') + '.</p>',
             ini="sens = [... for p_ in [0.2, 0.4]]\n",
             sol="sens = [sigma(alcances(500, p_, 3), sem) for p_ in [0.2, 0.4]]\n",
             fin='resultado = sens', pista='sigma(alcances(500, p_, 3), sem) para cada p_.', orden=True, rt=0.01),
    ], pkgs='networkx,scipy'),
], lab=True, fin='Tu informe: la red de clientes se parece a un grafo al azar (agrupamiento bajo, distancias como las del azar, sin comunidades más allá de lo que da el barajado), así que no hay grupos que atacar por separado. '
               'Para la campaña, las semillas del voraz (cli12, cli7 y cli25) alcanzan unos 17 de 57 clientes con p = 0,3, un poco más que elegir por grado; pero el número depende mucho de p: entre 10 y 26 clientes. '
               'Lo honesto es prometer un rango y, si se puede, estimar p con una prueba chica antes de la campaña.')

S.lecciones += [l_rec, l_sq, l_owl, l_kg, l_cen, l_pr, l_mod, l_com, l_dif, l_ctl, l_lab]
S.subtitulo = 'APIs, RDF, SPARQL, OWL, grafos de conocimiento, PageRank, redes, comunidades y difusión'
SECCION = S.ordenar()
