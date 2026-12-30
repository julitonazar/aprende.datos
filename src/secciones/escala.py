"""Datos a gran escala: amplía el curso antiguo con joins y desbalance en MapReduce, particiones y shuffles,
formatos columnares, data warehousing y OLAP, algoritmos de flujo derivados, sistemas distribuidos,
problemas tipo control y un laboratorio."""
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('escala')

# ============================================================ joins en MapReduce
ZIPF = """rng = np.random.default_rng(0)
llaves = rng.zipf(1.5, 100_000)          # primero se sortean las llaves (pocas muy frecuentes)
llaves = llaves[llaves <= 1000]
R = 10                                     # reductores
"""
e1 = Lec('joins-mr', 'Joins, combinadores y llaves desbalanceadas en MapReduce', 'Join de reducción y de mapa con su costo, cuándo vale un combinador y cómo salar una llave caliente', 'Intermedio', [
    ideas('Un <b>join de reducción</b> (repartition join) manda las dos tablas por la red agrupadas por llave; sirve siempre, pero mueve todo.',
          'Un <b>join de mapa</b> (broadcast join) copia la tabla chica a cada máquina y une localmente: no mueve la tabla grande. Conviene si la chica cabe en memoria.',
          'Un <b>combinador</b> pre-reduce en cada máquina antes del shuffle. Es correcto solo si la reducción es asociativa y conmutativa (suma, máximo, conteo); para un promedio hay que combinar (suma, conteo).',
          'Si una llave concentra muchos registros, su reductor tarda más que todos los demás juntos. La cura es <b>salar</b> la llave: repartirla en sub-llaves y juntar al final.'),
    '<h3>Join de reducción</h3><p>Para unir ' + c('pedidos') + ' (grande) con ' + c('clientes') + ' (chica) por ' + c('cliente_id') + ':</p><ol>'
      '<li><b>Map:</b> cada registro emite (llave, (tabla, datos)): ' + c("(cliente_id, ('P', pedido))") + ' y ' + c("(id, ('C', region))") + '. La etiqueta dice de qué tabla viene.</li>'
      '<li><b>Shuffle:</b> todos los registros con la misma llave llegan al mismo reductor.</li>'
      '<li><b>Reduce:</b> para cada llave, separa por etiqueta y emite el producto cruzado (cada pedido con su cliente).</li></ol>'
    + '<h3>Join de mapa (broadcast)</h3><p>Si la tabla chica ' + f('S') + ' cabe en la memoria de cada máquina, se copia entera a los ' + f('M') + ' mapeadores y cada uno une sus pedidos con un diccionario. No hay shuffle de la tabla grande ' + f('R') + '. Spark SQL lo hace solo cuando estima que una tabla pesa menos que ' + c('spark.sql.autoBroadcastJoinThreshold') + ' (10 MB por defecto).</p>'
    + formula('Costo en registros movidos por la red', r'\text{reducción: } |R| + |S|\qquad\qquad \text{mapa: } M\,|S|\qquad\Longrightarrow\qquad \text{conviene el de mapa si } M|S| < |R|+|S|',
              'Con 1.000 millones de pedidos, 1 millón de clientes y 200 máquinas: 1.001 millones contra 200 millones. Con 100 millones de clientes, el broadcast costaría 20.000 millones y además no cabría en memoria.')
    + '<h3>Combinadores</h3>' + deriv('Derivación: cuándo un combinador da el mismo resultado', '<p>El reductor calcula ' + f(r'\rho(v_1,\dots,v_m)') + ' con los valores de una llave, que llegan en cualquier orden y repartidos entre mapeadores. Un combinador aplica ' + f(r'\rho') + ' a cada parte y el reductor vuelve a aplicarlo a los resultados parciales. Se necesita</p>'
        + F(r'\rho\big(\rho(A),\rho(B)\big) = \rho(A\cup B)\quad\text{para cualquier partición } A, B,')
        + '<p>que vale si ' + f(r'\rho') + ' es una operación binaria asociativa y conmutativa extendida a listas (suma, producto, mínimo, máximo, unión de conjuntos). El promedio no cumple: ' + f(r'\mathrm{prom}(\mathrm{prom}(1,2),\mathrm{prom}(3)) = \mathrm{prom}(1{,}5;\ 3)=2{,}25\ne2') + '. '
          'La solución es emitir pares ' + f(r'(\text{suma},\text{conteo})') + ', que sí se combinan sumando componente a componente, y dividir al final. Lo mismo para la varianza con ' + f(r'(n,\sum x,\sum x^2)') + ' (o la fórmula de Chan para estabilidad numérica).</p>')
    + '<p>El ahorro puede ser enorme: en un conteo de palabras, cada mapeador manda a lo más una pareja por palabra distinta que vio, en vez de una por ocurrencia.</p>'
    + '<h3>Llaves desbalanceadas (skew)</h3><p>Los datos reales siguen leyes de potencia: unas pocas llaves (un producto, un usuario, la comuna de Santiago) concentran gran parte de los registros. Como cada llave va entera a un reductor, el tiempo del trabajo lo fija el reductor más cargado:</p>'
    + formula('Desbalance', r'\text{desbalance} = \frac{\max_r \text{carga}_r}{\text{promedio}_r\ \text{carga}_r}\qquad\text{tiempo}\approx\text{desbalance}\times\text{tiempo ideal}')
    + receta('Salar una llave caliente', ['Detecta las llaves calientes (con una muestra o un Count-Min Sketch).', 'En el map, reemplaza la llave caliente ' + f('k') + ' por ' + f(r'(k, s)') + ' con una sal ' + f(r's\in\{0,\dots,S-1\}') + ' al azar: se reparte entre ' + f('S') + ' reductores.', 'Reduce por ' + f(r'(k,s)') + ' (resultados parciales).', 'Una segunda reducción, pequeña, junta los ' + f('S') + ' parciales de cada llave. Para un join, la tabla chica se replica ' + f('S') + ' veces, una por sal.'])
    + ojo('Salar solo funciona si la operación se puede partir y volver a juntar, como con los combinadores. Y tras salar la llave más caliente, la siguiente pasa a mandar: mide el desbalance de nuevo.'),
    demo("""from collections import defaultdict
ped = pd.read_csv('pedidos.csv'); cli = pd.read_csv('clientes.csv')
region = dict(zip(cli['id'], cli['region']))           # join de mapa: la tabla chica en un diccionario
conteo = defaultdict(int)
for cid in ped['cliente_id']:                          # cada mapeador recorre sus pedidos sin shuffle
    conteo[region[cid]] += 1
print(pd.Series(conteo).sort_values(ascending=False).head())""", 'Un join de mapa: la tabla chica de clientes cabe en un diccionario y cada pedido se une localmente.'),
    Ej('<p>Implementa un <b>join de reducción</b>: el map emite ' + c("(cliente_id, ('P', id_pedido))") + ' por cada pedido y ' + c("(id, ('C', region))") + ' por cada cliente; el shuffle agrupa por llave; el reduce cuenta, para cada región, los pedidos que se unen. Guarda la Series de pedidos por región (debe coincidir con un ' + c('merge') + ').</p>',
       "from collections import defaultdict\nped = pd.read_csv('pedidos.csv'); cli = pd.read_csv('clientes.csv')\npares = [(r.cliente_id, ('P', r.id)) for r in ped.itertuples()] + [(r.id, ('C', r.region)) for r in cli.itertuples()]\ngrupos = defaultdict(list)\nfor k, v in pares:\n    grupos[k].append(v)              # shuffle\nconteo = defaultdict(int)\nfor k, valores in grupos.items():      # reduce\n    regiones = [v[1] for v in valores if v[0] == 'C']\n    pedidos = ...\n    ...\nresultado = pd.Series(conteo)",
       "from collections import defaultdict\nped = pd.read_csv('pedidos.csv'); cli = pd.read_csv('clientes.csv')\npares = [(r.cliente_id, ('P', r.id)) for r in ped.itertuples()] + [(r.id, ('C', r.region)) for r in cli.itertuples()]\ngrupos = defaultdict(list)\nfor k, v in pares:\n    grupos[k].append(v)              # shuffle\nconteo = defaultdict(int)\nfor k, valores in grupos.items():      # reduce\n    regiones = [v[1] for v in valores if v[0] == 'C']\n    pedidos = [v for v in valores if v[0] == 'P']\n    for reg in regiones:\n        conteo[reg] += len(pedidos)\nresultado = pd.Series(conteo)",
       'pedidos = los valores con etiqueta P; para cada región de la llave, suma len(pedidos).'),
    Ej('<p>Mide el ahorro de un combinador en el conteo de palabras de las reseñas: reparte la lista de palabras en 8 mapeadores consecutivos (' + c('np.array_split') + '). Sin combinador, cada ocurrencia viaja por la red; con combinador, cada mapeador manda una pareja por palabra <b>distinta</b> que vio. Guarda ' + c('[parejas_sin, parejas_con]') + '.</p>',
       "r = pd.read_csv('resenas.csv')\npalabras = [p.strip('.,!') for t in r['texto'] for p in t.lower().split()]\npalabras = [p for p in palabras if p]\npartes = np.array_split(np.array(palabras, dtype=object), 8)\nsin = ...\ncon = ...\nresultado = [sin, con]",
       "r = pd.read_csv('resenas.csv')\npalabras = [p.strip('.,!') for t in r['texto'] for p in t.lower().split()]\npalabras = [p for p in palabras if p]\npartes = np.array_split(np.array(palabras, dtype=object), 8)\nsin = len(palabras)\ncon = sum(len(set(parte)) for parte in partes)\nresultado = [sin, con]",
       'Sin combinador: una pareja por palabra. Con combinador: suma de len(set(parte)) en cada mapeador.', orden=True),
    Ej('<p>Llaves con distribución de Zipf repartidas en 10 reductores con ' + c('llave % R') + '. Calcula el desbalance (máximo / promedio de carga). Después sala la llave más frecuente: sortea una sal por registro (' + c('rng.integers(0, R, n)') + ', <b>después</b> de las llaves) y manda los registros de esa llave al reductor ' + c('(llave + sal) % R') + '. Guarda ' + c('[desbalance_antes, desbalance_despues]') + '.</p>',
       ZIPF + "carga = np.bincount(llaves % R, minlength=R)\nantes = carga.max() / carga.mean()\ncaliente = np.bincount(llaves).argmax()\nsal = rng.integers(0, R, len(llaves))\nreductor = ...\ncarga2 = np.bincount(reductor, minlength=R)\nresultado = [antes, carga2.max() / carga2.mean()]",
       ZIPF + "carga = np.bincount(llaves % R, minlength=R)\nantes = carga.max() / carga.mean()\ncaliente = np.bincount(llaves).argmax()\nsal = rng.integers(0, R, len(llaves))\nreductor = np.where(llaves == caliente, (llaves + sal) % R, llaves % R)\ncarga2 = np.bincount(reductor, minlength=R)\nresultado = [antes, carga2.max() / carga2.mean()]",
       'np.where(llaves == caliente, (llaves + sal) % R, llaves % R).', orden=True),
    propuestos([
        ('Tienes ' + f(r'|R|=5\cdot10^8') + ' registros de ventas, una tabla de productos de ' + f(r'|S|=2\cdot10^5') + ' y 400 mapeadores. ¿Qué join conviene y cuántos registros se mueven en cada caso?',
         'Reducción: ' + f(r'5\cdot10^8+2\cdot10^5\approx5{,}002\cdot10^8') + '. Mapa: ' + f(r'400\cdot2\cdot10^5=8\cdot10^7') + ', seis veces menos y sin shuffle de las ventas. Conviene el de mapa (los productos caben de sobra en memoria).'),
        ('¿Sirve como combinador la mediana? ¿Y el máximo? ¿Y "el número de valores distintos"? Justifica con la condición ' + f(r'\rho(\rho(A),\rho(B))=\rho(A\cup B)') + '.',
         'Máximo sí: ' + f(r'\max(\max A,\max B)=\max(A\cup B)') + '. Mediana no: la mediana de medianas no es la mediana (ej. ' + f(r'A=\{1,2,3\}') + ', ' + f(r'B=\{10\}') + ': mediana de 2 y 10 es 6, la real es 2,5). Distintos no si se combinan conteos (los repetidos entre partes se cuentan dos veces); sí si se combinan los <b>conjuntos</b> (unión) o un HyperLogLog (máximo por registro).'),
        ('En el ejercicio, después de salar la llave 1 el desbalance bajó de 4,2 a 2,0 pero no a 1. Explica por qué y propone qué hacer.',
         'Con Zipf de exponente 1,5 la segunda llave (2) también es enorme (≈ 14 % de los registros) y sigue entera en un reductor: ahora ese es el más cargado. Hay que salar las llaves calientes que superen, por ejemplo, ' + f(r'1/R') + ' de la carga total, o usar más sal en la caliente y también salar la segunda.'),
    ]),
    check([
        ('¿Cuándo conviene un join de mapa?', 'Cuando una tabla es chica, cabe en memoria en cada máquina y copiarla cuesta menos que mover la grande.'),
        ('¿Por qué no se puede usar el promedio como combinador?', 'Porque el promedio de promedios no es el promedio; hay que combinar suma y conteo.'),
        ('¿Qué hace la sal en una llave caliente?', 'La reparte entre varios reductores; al final una segunda reducción junta los parciales.'),
    ]),
])

# ============================================================ particiones y shuffles
RDD = """import hashlib
class MiniRDD:
    # Un RDD de juguete: una lista de particiones; cuenta los registros que cruzan la red.
    def __init__(self, particiones): self.particiones = particiones
    def map(self, f): return MiniRDD([[f(x) for x in p] for p in self.particiones])           # angosta
    def filter(self, f): return MiniRDD([[x for x in p if f(x)] for p in self.particiones])   # angosta
    def _shuffle(self, pares, P):
        destino = [[] for _ in range(P)]
        for k, v in pares: destino[int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) % P].append((k, v))
        return destino
    def groupByKey(self, P):                       # ancha: manda cada par tal cual
        enviados = [kv for p in self.particiones for kv in p]
        return enviados, self._shuffle(enviados, P)
    def reduceByKey(self, f, P):                   # ancha, pero combina dentro de cada partición antes
        enviados = []
        for p in self.particiones:
            parcial = {}
            for k, v in p: parcial[k] = f(parcial[k], v) if k in parcial else v
            enviados += list(parcial.items())
        return enviados, self._shuffle(enviados, P)
"""
e2 = Lec('particiones', 'Particiones, shuffles y el plan de Spark', 'Dependencias angostas y anchas, etapas, reduceByKey contra groupByKey, particionado por hash y la ley de Amdahl', 'Intermedio', [
    ideas('Un RDD o DataFrame de Spark está dividido en <b>particiones</b>; cada tarea procesa una partición en un núcleo.',
          'Las transformaciones <b>angostas</b> (map, filter) usan una partición de entrada por partición de salida y se encadenan sin mover datos. Las <b>anchas</b> (groupByKey, reduceByKey, join, distinct) necesitan un <b>shuffle</b>: cada partición de salida lee de todas las de entrada.',
          'Spark corta el plan en <b>etapas</b> en cada shuffle. Contar shuffles es la mejor estimación rápida del costo de un trabajo.',
          'La ley de Amdahl pone un techo: si una fracción ' + f('1-p') + ' del trabajo es secuencial, ninguna cantidad de máquinas acelera más que ' + f(r'1/(1-p)') + '.'),
    '<h3>El modelo de Spark</h3><p>Zaharia y coautores (2012) introdujeron los RDD (conjuntos de datos distribuidos resilientes): colecciones inmutables y particionadas que recuerdan su <b>linaje</b>, la cadena de transformaciones que las produjo. Si una máquina cae, Spark recalcula solo las particiones perdidas siguiendo el linaje, sin replicar todos los datos intermedios. '
    'Los DataFrames de Spark SQL agregan un esquema y un optimizador (Catalyst) que reordena el plan: empuja filtros hacia la lectura, lee solo las columnas que se usan y elige el tipo de join.</p>'
    + tabla(['operación', 'dependencia', '¿shuffle?'], [
        [c('map, filter, flatMap, union'), 'angosta', 'no'],
        [c('reduceByKey, aggregateByKey'), 'ancha (con combinación previa en cada partición)', 'sí, de los parciales'],
        [c('groupByKey'), 'ancha (sin combinación)', 'sí, de todos los registros'],
        [c('join'), 'ancha, salvo que ambos lados ya estén particionados igual', 'sí (o broadcast)'],
        [c('repartition, sortBy, distinct'), 'ancha', 'sí']])
    + '<p>Un shuffle escribe a disco en cada máquina los registros agrupados por partición de destino y los demás nodos los leen por la red. Es la operación más cara. Por eso ' + c('reduceByKey') + ' es preferible a ' + c('groupByKey') + ' seguido de una suma: el primero hace de combinador.</p>'
    + '<h3>Particionado</h3><p>Por hash, la llave ' + f('k') + ' va a la partición ' + f(r'h(k)\bmod P') + '; por rango (para ordenar), a la partición cuyo intervalo contiene ' + f('k') + ', con cortes elegidos por muestreo. El número de particiones importa: muy pocas desaprovechan núcleos y dejan tareas enormes; demasiadas agregan costo fijo por tarea. Una regla práctica es 2 a 4 particiones por núcleo, con particiones de unos 100 a 200 MB (Spark SQL usa 200 particiones de shuffle por defecto, ' + c('spark.sql.shuffle.partitions') + ').</p>'
    + ojo('El ' + c('hash()') + ' de Python para textos cambia en cada ejecución (por seguridad), así que no sirve para repartir datos de forma reproducible entre máquinas. Los sistemas usan funciones estables como Murmur3 (Spark) o MD5.')
    + '<h3>La ley de Amdahl</h3>' + formula('Ley de Amdahl (1967)', r'S(N) = \frac{1}{(1-p) + p/N}\ \xrightarrow{\,N\to\infty\,}\ \frac{1}{1-p}')
    + deriv('Derivación', '<p>Si un trabajo tarda ' + f('T') + ' en una máquina y una fracción ' + f('p') + ' se puede repartir perfectamente entre ' + f('N') + ' máquinas, el tiempo con ' + f('N') + ' es ' + f(r'T(1-p) + Tp/N') + '. La aceleración es el cociente ' + f(r'T/[T(1-p)+Tp/N]') + ', que da la fórmula. Cuando ' + f(r'N\to\infty') + ' el término ' + f(r'p/N') + ' desaparece.</p>'
        + '<p>Con ' + f('p=0{,}9') + ': 2 máquinas dan 1,82×, 8 dan 4,71×, 64 dan 8,77× y nunca más de 10×. Gustafson (1988) observó que en la práctica con más máquinas se procesan <b>más datos</b>, y entonces la parte paralela crece: la aceleración escalada es ' + f(r'(1-p)+pN') + '. En gran escala, la parte "secuencial" suele ser el shuffle, la lectura de un único archivo o el reductor de la llave caliente.</p>'),
    demo(RDD + """df = pd.read_csv('estudiantes.csv')
rdd = MiniRDD([list(p) for p in np.array_split(df['comuna'].to_numpy(dtype=object), 6)])
pares = rdd.map(lambda c: (c, 1))                 # angosta: no se mueve nada
env_g, _ = pares.groupByKey(4)
env_r, parts = pares.reduceByKey(lambda a, b: a + b, 4)
print('groupByKey envía', len(env_g), 'pares; reduceByKey envía', len(env_r))
print('tamaño de cada partición de destino:', [len(p) for p in parts])""", 'Un RDD de juguete con 6 particiones de comunas: groupByKey contra reduceByKey.'),
    Ej('<p>Ley de Amdahl: calcula la aceleración con ' + f('p = 0{,}9') + ' para ' + f('N = 2, 8, 64') + ' y el límite ' + f(r'1/(1-p)') + '. Guarda las cuatro cifras.</p>',
       "p = 0.9\nN = np.array([2, 8, 64])\nS = ...\nresultado = np.concatenate([S, [1 / (1 - p)]])",
       "p = 0.9\nN = np.array([2, 8, 64])\nS = 1 / ((1 - p) + p / N)\nresultado = np.concatenate([S, [1 / (1 - p)]])",
       'S = 1 / ((1 − p) + p/N).', orden=True),
    Ej('<p>Con el ' + c('MiniRDD') + ' de 6 particiones de comunas, cuenta cuántos pares cruzan la red con ' + c('groupByKey') + ' y con ' + c('reduceByKey') + '. Usa los registros que devuelve cada método (el primer elemento). Guarda ' + c('[envia_group, envia_reduce]') + '.</p>',
       RDD + "df = pd.read_csv('estudiantes.csv')\nrdd = MiniRDD([list(p) for p in np.array_split(df['comuna'].to_numpy(dtype=object), 6)])\npares = rdd.map(lambda c: (c, 1))\nenv_g, _ = ...\nenv_r, _ = ...\nresultado = [len(env_g), len(env_r)]",
       RDD + "df = pd.read_csv('estudiantes.csv')\nrdd = MiniRDD([list(p) for p in np.array_split(df['comuna'].to_numpy(dtype=object), 6)])\npares = rdd.map(lambda c: (c, 1))\nenv_g, _ = pares.groupByKey(4)\nenv_r, _ = pares.reduceByKey(lambda a, b: a + b, 4)\nresultado = [len(env_g), len(env_r)]",
       'pares.groupByKey(4) y pares.reduceByKey(lambda a, b: a + b, 4).', orden=True),
    Ej('<p>Particionado por hash <b>estable</b>: asigna cada comuna a una de 4 particiones con ' + c('int(md5(comuna)[:8], 16) % 4') + ' y calcula cuántos estudiantes caen en cada partición y el desbalance (máximo / promedio). Con solo 20 llaves de tamaños distintos, el hash no reparte parejo. Guarda los 4 tamaños y el desbalance.</p>',
       "import hashlib\ndf = pd.read_csv('estudiantes.csv')\ndef h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)\nparticion = df['comuna'].map(lambda c: ...)\ntam = particion.value_counts().sort_index().to_numpy()\nresultado = np.concatenate([tam, [tam.max() / tam.mean()]])",
       "import hashlib\ndf = pd.read_csv('estudiantes.csv')\ndef h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)\nparticion = df['comuna'].map(lambda c: h(c) % 4)\ntam = particion.value_counts().sort_index().to_numpy()\nresultado = np.concatenate([tam, [tam.max() / tam.mean()]])",
       'particion = df["comuna"].map(lambda c: h(c) % 4).', orden=True),
    propuestos([
        ('Un trabajo lee datos (paralelo, 60 % del tiempo), hace un shuffle (40 %, del que la mitad es una coordinación secuencial). ¿Qué aceleración máxima puedes esperar? ¿Y con 20 máquinas?',
         'Secuencial ' + f(r'1-p=0{,}2') + ', paralelo ' + f(r'p=0{,}8') + '. Máximo ' + f(r'1/0{,}2=5') + '×. Con 20: ' + f(r'1/(0{,}2+0{,}8/20)=1/0{,}24\approx4{,}17') + '×.'),
        ('Cuenta las etapas de este plan: leer → filter → map → reduceByKey → map → join con otra tabla (no particionada igual) → count.',
         'Hay dos shuffles (reduceByKey y join), así que 3 etapas: (1) leer, filter, map y escritura del shuffle; (2) lectura, reducción, map y escritura para el join; (3) join y count. La otra tabla agrega su propia etapa de lectura y escritura del shuffle, que corre en paralelo con las primeras.'),
        ('Con ' + f('n') + ' registros y ' + f('K') + ' llaves distintas repartidos en ' + f('P') + ' particiones, ¿cuántos pares envía groupByKey y cuántos, como máximo, reduceByKey? Evalúa para el ejercicio.',
         'groupByKey: ' + f('n') + '. reduceByKey: a lo más ' + f(r'\min(n,\ P\cdot K)') + ', una pareja por llave distinta en cada partición. En el ejercicio: 3.000 contra ' + f(r'6\cdot20=120') + ' (todas las comunas aparecen en todas las particiones).'),
    ]),
    check([
        ('¿Qué separa a dos etapas de Spark?', 'Un shuffle, causado por una transformación ancha.'),
        ('¿Por qué reduceByKey es mejor que groupByKey y sumar?', 'Porque combina dentro de cada partición antes del shuffle y manda muchos menos registros.'),
        ('Si 5 % del trabajo es secuencial, ¿cuánto es lo máximo que puedes acelerar?', '20 veces, por la ley de Amdahl.'),
    ]),
])

# ============================================================ formatos columnares
EST = "df = pd.read_csv('estudiantes.csv')\n"
e3 = Lec('columnar', 'Formatos columnares y compresión', 'Filas contra columnas, Parquet por dentro, diccionarios, corridas, la cota de la entropía y saltar bloques con mínimos y máximos', 'Intermedio', [
    ideas('Un formato por <b>filas</b> (CSV, JSON, Avro) guarda cada registro junto; uno <b>columnar</b> (Parquet, ORC) guarda cada columna junta. Para análisis, que leen pocas columnas de muchas filas, el columnar lee mucho menos.',
          'Una columna tiene valores del mismo tipo y a menudo repetidos: se comprime mucho mejor que una fila. Las codificaciones típicas son <b>diccionario</b>, <b>corridas</b> (RLE), empaquetado de bits y deltas.',
          'La entropía de Shannon es la cota inferior de bits por valor para cualquier código que comprima valores independientes.',
          'Parquet guarda el mínimo y el máximo de cada bloque: un filtro puede saltarse bloques enteros sin leerlos. Funciona mucho mejor si los datos están ordenados por la columna del filtro.'),
    '<h3>Por qué columnas</h3><p>Una tabla de ' + f('m') + ' columnas de igual tamaño de la que una consulta usa ' + f('k') + ': con filas hay que leer todo; con columnas, una fracción ' + f('k/m') + ' (más algo de metadatos). Con 50 columnas y una consulta que usa 3, es leer 6 % de los datos. '
    'Escribir o actualizar un registro, en cambio, es más caro en columnar: por eso las bases transaccionales (OLTP) guardan por filas y los almacenes de datos y lagos de datos (OLAP), por columnas.</p>'
    + '<h3>Parquet por dentro</h3><p>Un archivo Parquet se divide en <b>grupos de filas</b> (row groups, típicamente de decenas a cientos de MB); dentro de cada uno, cada columna es un <b>trozo de columna</b> dividido en <b>páginas</b>. Al pie del archivo van el esquema y estadísticas por trozo (mínimo, máximo, número de nulos). '
      'Cada página se codifica (diccionario, RLE, deltas) y después se comprime con un códec general (Snappy, el predeterminado de Spark; gzip o Zstandard).</p>'
    + tabla(['codificación', 'idea', 'sirve para'], [
        ['diccionario', 'guardar cada valor distinto una vez y la columna como índices de ' + f(r'\lceil\log_2K\rceil') + ' bits', 'textos repetidos: comuna, estado, categoría'],
        ['corridas (RLE)', 'guardar (valor, cuántas veces seguidas)', 'columnas ordenadas o con largos tramos iguales'],
        ['delta', 'guardar la diferencia con el anterior', 'fechas, identificadores crecientes'],
        ['empaquetado de bits', 'usar solo los bits necesarios', 'enteros chicos, índices de diccionario']])
    + formula('Cota de Shannon para codificar valores', r'H(X) = -\sum_x p(x)\log_2 p(x)\qquad\Rightarrow\qquad \text{bits promedio por valor}\ \ge\ H(X)',
              'Vale para códigos que codifican valores independientes de esa distribución. Un diccionario con índices de largo fijo usa ⌈log₂ K⌉ ≥ H bits; un código de Huffman o aritmético se acerca a H. Las corridas aprovechan la dependencia entre valores vecinos y por eso pueden bajar de H.')
    + deriv('Derivación: cuántas corridas tiene una columna', '<p>El número de corridas es ' + f(r'1+\#\{i: x_i\ne x_{i-1}\}') + '. Si los valores están en orden aleatorio con proporciones ' + f(r'p_x') + ', cada par vecino difiere con probabilidad ' + f(r'1-\sum_x p_x^2') + ', así que esperamos ' + f(r'1+(n-1)(1-\sum_xp_x^2)') + ' corridas: casi una por fila. '
        'Si se ordena por esa columna, quedan exactamente ' + f('K') + ' corridas, una por valor distinto. Con varias columnas, ordenar primero por la de menos valores distintos y después por la siguiente suele dejar menos corridas en total (no siempre es lo óptimo, pero es la heurística habitual).</p>')
    + '<h3>Saltar bloques: mapas de zona</h3><p>Con el mínimo y el máximo de una columna en cada bloque, un filtro ' + c('paes_mat > 800') + ' puede descartar sin leerlo cualquier bloque cuyo máximo sea ' + f(r'\le800') + '. Si los datos están en orden aleatorio, casi todos los bloques tienen algún valor alto y no se salta nada; ordenados (o agrupados) por la columna, se salta casi todo. '
      'Es la misma idea del "empuje de predicados" (predicate pushdown) de Spark: llevar el filtro hasta la lectura.</p>'
    + ojo('Comprimir no es gratis: descomprimir usa CPU. Los códecs rápidos (Snappy, LZ4) comprimen menos pero se leen más rápido; gzip y Zstandard en niveles altos comprimen más. Y un CSV comprimido con gzip no se puede partir entre máquinas: hay que leerlo desde el comienzo.'),
    demo("""import zlib
df = pd.read_csv('estudiantes.csv')
filas = df.to_csv(index=False).encode()
columnas = b''.join(df[c].astype(str).str.cat(sep='\\n').encode() + b'\\n' for c in df.columns)
print('bytes en texto:', len(filas))
print('gzip por filas:   ', len(zlib.compress(filas, 6)))
print('gzip por columnas:', len(zlib.compress(columnas, 6)))""", 'Los mismos datos en texto, comprimidos por filas y por columnas: juntar valores parecidos ayuda al compresor.'),
    Ej('<p>Codificación por diccionario de ' + c('comuna') + ': calcula (1) los bytes de la columna como texto UTF-8 (sin separadores), (2) los bytes con diccionario: ' + f(r'n\lceil\log_2K\rceil/8') + ' más los bytes de los ' + f('K') + ' nombres distintos, y (3) la cota de entropía ' + f(r'nH/8') + ' en bytes. Guarda las tres cifras.</p>',
       EST + "s = df['comuna']\nn, K = len(s), s.nunique()\ntexto = s.str.encode('utf-8').str.len().sum()\ndiccionario = ...\np = s.value_counts(normalize=True)\nentropia = ...\nresultado = [texto, diccionario, entropia]",
       EST + "s = df['comuna']\nn, K = len(s), s.nunique()\ntexto = s.str.encode('utf-8').str.len().sum()\ndiccionario = n * np.ceil(np.log2(K)) / 8 + sum(len(c.encode()) for c in s.unique())\np = s.value_counts(normalize=True)\nentropia = n * (-(p * np.log2(p)).sum()) / 8\nresultado = [texto, diccionario, entropia]",
       'Diccionario: n·ceil(log2 K)/8 + bytes de los nombres; entropía: n·H/8 con H = −Σ p log2 p.', orden=True),
    Ej('<p>Cuenta las corridas de la columna ' + c('region') + ' en el orden original y después de ordenarla. Guarda ' + c('[corridas_original, corridas_ordenada]') + '.</p>',
       EST + "def corridas(x):\n    x = np.asarray(x)\n    return ...\nresultado = [corridas(df['region']), corridas(np.sort(df['region'].to_numpy()))]",
       EST + "def corridas(x):\n    x = np.asarray(x)\n    return int(1 + np.sum(x[1:] != x[:-1]))\nresultado = [corridas(df['region']), corridas(np.sort(df['region'].to_numpy()))]",
       '1 + número de posiciones donde el valor cambia respecto del anterior.', orden=True),
    Ej('<p>Mapas de zona: divide los estudiantes con ' + c('paes_mat') + ' en bloques de 250 filas (en el orden en que están) y cuenta cuántos bloques se pueden saltar con el filtro ' + c('paes_mat > 800') + ' (los que tienen máximo ' + f(r'\le800') + '). Repite con los datos ordenados por ' + c('paes_mat') + '. Guarda ' + c('[saltados_original, saltados_ordenado, total_bloques]') + '.</p>',
       EST + "d = df.dropna(subset=['paes_mat'])\ndef saltables(datos, tam=250):\n    bloque = np.arange(len(datos)) // tam\n    maximos = datos['paes_mat'].groupby(bloque).max()\n    return ...\nresultado = [saltables(d), saltables(d.sort_values('paes_mat')), int(np.ceil(len(d) / 250))]",
       EST + "d = df.dropna(subset=['paes_mat'])\ndef saltables(datos, tam=250):\n    bloque = np.arange(len(datos)) // tam\n    maximos = datos['paes_mat'].groupby(bloque).max()\n    return int((maximos <= 800).sum())\nresultado = [saltables(d), saltables(d.sort_values('paes_mat')), int(np.ceil(len(d) / 250))]",
       'Un bloque se salta si su máximo es ≤ 800: int((maximos <= 800).sum()).', orden=True),
    propuestos([
        ('Una tabla de 2.000 millones de filas tiene 40 columnas de 8 bytes. Una consulta usa 4 columnas y su filtro deja 1 % de las filas, que están agrupadas por la columna del filtro. Estima cuánto se lee en CSV (sin comprimir) y en Parquet con mapas de zona.',
         'Total: ' + f(r'2\cdot10^9\cdot40\cdot8=640') + ' GB; el CSV lee todo (algo más, por el texto). Parquet: 4 columnas son ' + f('64') + ' GB, y si los datos están agrupados por el filtro, se lee cerca del 1 % de los bloques: unos 0,64 GB (más metadatos). Mil veces menos.'),
        ('Una columna toma 4 valores con probabilidades 1/2, 1/4, 1/8, 1/8. Calcula su entropía, los bits por valor con un diccionario de largo fijo y con el código de Huffman 0, 10, 110, 111.',
         f(r'H=\tfrac12\cdot1+\tfrac14\cdot2+\tfrac18\cdot3+\tfrac18\cdot3=1{,}75') + ' bits. Diccionario: ' + f(r'\lceil\log_24\rceil=2') + ' bits. Huffman: ' + f(r'\tfrac12\cdot1+\tfrac14\cdot2+\tfrac14\cdot3=1{,}75') + ' bits: alcanza la cota porque las probabilidades son potencias de 1/2.'),
        ('En el ejercicio, ' + c('region') + ' tiene 1.957 corridas en el orden original. Compáralo con lo esperado en orden aleatorio y explica qué pasaría con las corridas de ' + c('comuna') + ' si se ordena por región y después por comuna.',
         'Con las proporciones de regiones (la Metropolitana es 56 %), ' + f(r'\sum p^2\approx0{,}34') + ', así que se esperan ' + f(r'1+2999\cdot0{,}66\approx1968') + ' corridas: calza con 1.957 (los datos están en orden aleatorio). Ordenando por región y comuna, la comuna queda con 20 corridas (cada comuna pertenece a una sola región).'),
    ]),
    check([
        ('¿Por qué Parquet es mejor que CSV para análisis?', 'Lee solo las columnas que se usan, comprime mejor cada columna y permite saltar bloques con estadísticas.'),
        ('¿Qué cota da la entropía?', 'El mínimo de bits promedio por valor para codificar valores independientes con esa distribución.'),
        ('¿Cuándo sirven los mapas de zona?', 'Cuando los datos están ordenados o agrupados por la columna del filtro, para que muchos bloques queden fuera del rango.'),
    ]),
])

# ============================================================ data warehousing y OLAP
HECHOS = """WITH hechos AS (                 -- tabla de hechos: una fila por producto dentro de un pedido no cancelado
  SELECT p.id AS pedido_id, substr(p.fecha, 1, 4) AS anio, c.region, pr.categoria,
         d.cantidad AS unidades, d.cantidad * pr.precio AS monto
  FROM detalle d
  JOIN pedidos p ON p.id = d.pedido_id
  JOIN clientes c ON c.id = p.cliente_id
  JOIN productos pr ON pr.id = d.producto_id
  WHERE p.estado <> 'cancelado'
)
"""
HECHOS_PY = """ped, det = pd.read_csv('pedidos.csv'), pd.read_csv('detalle.csv')
prod, cli = pd.read_csv('productos.csv'), pd.read_csv('clientes.csv')
h = (det.merge(ped[ped['estado'] != 'cancelado'], left_on='pedido_id', right_on='id')
        .merge(cli[['id', 'region']], left_on='cliente_id', right_on='id', suffixes=('', '_c'))
        .merge(prod[['id', 'categoria', 'precio']], left_on='producto_id', right_on='id', suffixes=('', '_p')))
h['anio'] = h['fecha'].str[:4]
h['monto'] = h['cantidad'] * h['precio']
"""
e4 = Lec('almacen', 'Data warehousing: esquema estrella y cubos OLAP', 'Hechos y dimensiones, granularidad, medidas aditivas y no aditivas, dimensiones lentas, cubos y roll-up en SQL', 'Intermedio', [
    ideas('Un almacén de datos (data warehouse) reúne datos de muchos sistemas en un modelo pensado para <b>analizar</b>, no para registrar transacciones.',
          'El <b>esquema estrella</b> (Kimball) tiene una tabla de <b>hechos</b> (eventos medibles, con una granularidad clara) rodeada de tablas de <b>dimensiones</b> (quién, qué, dónde, cuándo).',
          'Las medidas pueden ser aditivas (montos, unidades), semiaditivas (saldos: se suman entre cuentas pero no en el tiempo) o no aditivas (tasas, promedios): estas se calculan desde sus componentes aditivos.',
          'Un cubo OLAP precalcula agregados para todas las combinaciones de dimensiones: con ' + f('d') + ' dimensiones hay ' + f('2^d') + ' agrupaciones. Roll-up sube de nivel, drill-down baja, slice y dice filtran.'),
    '<h3>OLTP contra OLAP</h3>' + tabla(['', 'transaccional (OLTP)', 'analítico (OLAP)'], [
        ['ejemplo', 'el sistema de pedidos de la tienda', 'el almacén donde se analizan las ventas'],
        ['operaciones', 'muchas lecturas y escrituras de pocas filas', 'pocas consultas que leen millones de filas'],
        ['modelo', 'normalizado (sin redundancia)', 'dimensional (estrella), con redundancia controlada'],
        ['almacenamiento', 'por filas', 'por columnas'],
        ['historia', 'el estado actual', 'la historia completa']])
    + '<h3>El esquema estrella</h3><p>Ralph Kimball (<i>The Data Warehouse Toolkit</i>) propuso diseñar en cuatro pasos: elegir el proceso de negocio, declarar la <b>granularidad</b> (qué es exactamente una fila de hechos), elegir las dimensiones y elegir las medidas. '
      'Para la tienda: proceso "ventas", granularidad "un producto dentro de un pedido", dimensiones fecha, cliente (con su región) y producto (con su categoría), medidas unidades y monto.</p>'
    + pre("""        dim_fecha (fecha, mes, trimestre, año)
                    |
dim_cliente ---- hechos_ventas ---- dim_producto
(cliente, comuna,  (fecha, cliente, producto,  (producto, categoría,
 región)            pedido, unidades, monto)     precio de lista)""")
    + '<p>Las dimensiones se unen a los hechos por <b>llaves sustitutas</b> (enteros propios del almacén), que no cambian aunque cambie el código en el sistema de origen. Si se normalizan las dimensiones (región en su propia tabla), el esquema se llama <b>copo de nieve</b>: ahorra espacio pero agrega joins.</p>'
    + '<h3>Dimensiones que cambian lentamente</h3><p>Si un cliente se cambia de región, ¿sus ventas pasadas son de la región antigua o de la nueva? Kimball clasificó las respuestas: <b>tipo 1</b> sobrescribe (se pierde la historia); <b>tipo 2</b> agrega una fila nueva con fechas de vigencia (las ventas antiguas siguen en la región antigua); <b>tipo 3</b> guarda el valor anterior en una columna extra. El tipo 2 es el más usado cuando la historia importa.</p>'
    + '<h3>Cubos y operaciones OLAP</h3>' + formula('Tamaño de un cubo', r'\text{agrupaciones} = 2^d\qquad\text{con jerarquías de } L_i \text{ niveles: } \prod_{i=1}^d (L_i+1)',
              'Cada dimensión puede estar en uno de sus niveles o "todo" (agregada). Con fecha (día, mes, año), lugar (comuna, región) y producto (producto, categoría): 4·3·3 = 36 agrupaciones. Gray y coautores (1997) introdujeron el operador CUBE en SQL.')
    + tabla(['operación', 'qué hace', 'ejemplo'], [
        ['roll-up', 'sube de nivel en una jerarquía (agrega)', 'de ventas por comuna a por región'],
        ['drill-down', 'baja de nivel (desagrega)', 'de año a mes'],
        ['slice', 'fija una dimensión', 'solo 2026'],
        ['dice', 'filtra varias dimensiones', '2026, región Metropolitana, Electrónica'],
        ['pivot', 'rota filas y columnas', 'categorías en columnas']])
    + '<p>En SQL estándar se escriben con ' + c('GROUP BY ROLLUP(anio, categoria)') + ' (subtotales jerárquicos), ' + c('GROUP BY CUBE(...)') + ' (todas las combinaciones) o ' + c('GROUPING SETS') + '. SQLite, que corre en tu navegador, no los tiene: se emulan uniendo varios ' + c('GROUP BY') + ' con ' + c('UNION ALL') + ', que es exactamente como se definen.</p>'
    + ojo('Nunca promedies promedios ni sumes tasas en un roll-up. El ticket promedio por región es ' + c('SUM(monto) / COUNT(DISTINCT pedido)') + ' de esa región, no el promedio de los tickets de sus comunas. Guarda en los hechos las medidas aditivas y calcula las razones al final.'),
    demo(HECHOS + """SELECT anio, COUNT(DISTINCT pedido_id) AS pedidos, SUM(unidades) AS unidades, SUM(monto) AS ingreso
FROM hechos GROUP BY anio ORDER BY anio""", 'La tabla de hechos de la tienda como CTE y un primer roll-up por año.', tipo='sql'),
    Ej('<p>Con la tabla de hechos, calcula el ingreso por año y categoría (columnas ' + c('anio') + ', ' + c('categoria') + ', ' + c('ingreso') + ').</p>',
       HECHOS + "SELECT anio, categoria, ... AS ingreso\nFROM hechos\n",
       HECHOS + "SELECT anio, categoria, SUM(monto) AS ingreso\nFROM hechos\nGROUP BY anio, categoria",
       'SUM(monto) con GROUP BY anio, categoria.', tipo='sql'),
    Ej('<p>Emula ' + c('GROUP BY ROLLUP(anio, categoria)') + ': el detalle por año y categoría, más un subtotal por año (categoría ' + c("'TOTAL'") + ') y el total general (año y categoría ' + c("'TOTAL'") + '). Usa ' + c('UNION ALL') + '.</p>',
       HECHOS + "SELECT anio, categoria, SUM(monto) AS ingreso FROM hechos GROUP BY anio, categoria\nUNION ALL\nSELECT ...\nUNION ALL\nSELECT ...",
       HECHOS + "SELECT anio, categoria, SUM(monto) AS ingreso FROM hechos GROUP BY anio, categoria\nUNION ALL\nSELECT anio, 'TOTAL', SUM(monto) FROM hechos GROUP BY anio\nUNION ALL\nSELECT 'TOTAL', 'TOTAL', SUM(monto) FROM hechos",
       "Subtotal: SELECT anio, 'TOTAL', SUM(monto) ... GROUP BY anio. Total: SELECT 'TOTAL', 'TOTAL', SUM(monto) FROM hechos.", tipo='sql'),
    Ej('<p>Una medida no aditiva: el ticket promedio por región, calculado como ingreso dividido por pedidos distintos de esa región (redondeado a entero con ' + c('ROUND') + '). Columnas ' + c('region') + ', ' + c('ingreso') + ', ' + c('pedidos') + ', ' + c('ticket') + ', ordenado por ingreso de mayor a menor.</p>',
       HECHOS + "SELECT region, SUM(monto) AS ingreso, ... AS pedidos, ... AS ticket\nFROM hechos GROUP BY region\nORDER BY ingreso DESC",
       HECHOS + "SELECT region, SUM(monto) AS ingreso, COUNT(DISTINCT pedido_id) AS pedidos,\n       ROUND(1.0 * SUM(monto) / COUNT(DISTINCT pedido_id)) AS ticket\nFROM hechos GROUP BY region\nORDER BY ingreso DESC",
       'COUNT(DISTINCT pedido_id) y ROUND(1.0 * SUM(monto) / COUNT(DISTINCT pedido_id)). El 1.0 evita la división entera.', tipo='sql', orden=True),
    Ej('<p>El cubo completo en pandas: para cada subconjunto de ' + c("['anio', 'region', 'categoria']") + ' (los 8, incluido el vacío, que es el total), cuenta cuántas filas tiene su agregación. Guarda el total de filas del cubo y compáralo con el máximo teórico ' + f(r'(3+1)(11+1)(5+1)') + ', que supone que toda combinación aparece.</p>',
       "import itertools\n" + HECHOS_PY + "dims = ['anio', 'region', 'categoria']\nfilas = 0\nfor r in range(len(dims) + 1):\n    for grupo in itertools.combinations(dims, r):\n        filas += ...\nresultado = [filas, (h['anio'].nunique() + 1) * (h['region'].nunique() + 1) * (h['categoria'].nunique() + 1)]",
       "import itertools\n" + HECHOS_PY + "dims = ['anio', 'region', 'categoria']\nfilas = 0\nfor r in range(len(dims) + 1):\n    for grupo in itertools.combinations(dims, r):\n        filas += 1 if not grupo else h.groupby(list(grupo)).ngroups\nresultado = [filas, (h['anio'].nunique() + 1) * (h['region'].nunique() + 1) * (h['categoria'].nunique() + 1)]",
       'El grupo vacío aporta 1 fila (el total); los demás, h.groupby(list(grupo)).ngroups.', orden=True),
    propuestos([
        ('Diseña el esquema estrella para las asistencias de un sistema escolar: proceso, granularidad, dimensiones y medidas. ¿Es aditiva la "tasa de asistencia"?',
         'Proceso: asistencia diaria. Granularidad: un estudiante en un día (o en un bloque de clase). Dimensiones: fecha, estudiante (con curso, nivel, quintil), establecimiento (con comuna, región, dependencia). Medidas: días presentes y días hábiles (aditivas). La tasa no es aditiva: se calcula como suma de presentes dividido por suma de hábiles en el nivel que se pida.'),
        ('Un cubo tiene fecha (día, mes, trimestre, año), cliente (cliente, comuna, región) y producto (producto, subcategoría, categoría). ¿Cuántas agrupaciones tiene? Si materializarlas todas es caro, ¿cuáles priorizarías?',
         f(r'(4+1)(3+1)(3+1)=80') + '. Se priorizan las que se consultan más y las que permiten calcular otras rápido (Harinarayan, Rajaraman y Ullman, 1996, dieron un algoritmo voraz para elegirlas): por ejemplo (mes, región, categoría), desde la cual se obtienen por roll-up todas las agrupaciones más gruesas.'),
        ('El saldo de una cuenta bancaria es una medida semiaditiva. ¿Qué agregación tiene sentido en el tiempo y cuál entre cuentas? Da un ejemplo de error.',
         'Entre cuentas se suma (el saldo total del banco un día). En el tiempo no: sumar los saldos diarios de enero da un número sin sentido; se usa el saldo al cierre del período o el promedio diario. Error típico: un roll-up de "saldo" de días a mes con SUM, que multiplica el saldo por unos 30.'),
    ]),
    check([
        ('¿Qué es la granularidad de una tabla de hechos?', 'Lo que representa exactamente una fila; se declara antes de elegir dimensiones y medidas.'),
        ('¿Qué hace una dimensión de tipo 2?', 'Agrega una fila nueva con fechas de vigencia cuando cambia un atributo, para conservar la historia.'),
        ('¿Cuántas agrupaciones tiene un cubo de 4 dimensiones sin jerarquías?', '2⁴ = 16.'),
    ]),
])

# ============================================================ reservorio y ventanas
EVENTOS = """rng = np.random.default_rng(5)
seg = np.sort(rng.uniform(0, 3 * 3600, 500))          # 500 eventos en 3 horas
ts = pd.Timestamp('2026-12-01 09:00') + pd.to_timedelta(seg, unit='s')
ev = pd.Series(1, index=ts)
"""
e5 = Lec('reservorio', 'Muestrear un flujo y calcular en ventanas', 'El muestreo de reservorio con su demostración, la versión ponderada, ventanas fijas, deslizantes y de sesión, y promedios exponenciales', 'Avanzado', [
    ideas('El <b>muestreo de reservorio</b> mantiene una muestra uniforme de tamaño ' + f('k') + ' de un flujo cuyo largo no se conoce, usando memoria ' + f('O(k)') + '.',
          'La demostración es por inducción: después de ver ' + f('t') + ' elementos, cada uno está en el reservorio con probabilidad exactamente ' + f('k/t') + '.',
          'En streaming no se calcula "sobre todo", sino en <b>ventanas</b>: fijas (cada 15 minutos), deslizantes (los últimos 30 minutos, cada 15) o de sesión (hasta que hay un silencio).',
          'El tiempo del evento no es el tiempo en que llega: hay eventos atrasados. Las <b>marcas de agua</b> (watermarks) dicen hasta cuándo esperar antes de cerrar una ventana.'),
    '<h3>Algoritmo R</h3>' + receta('Muestreo de reservorio (Algoritmo R)', ['Guarda los primeros ' + f('k') + ' elementos.', 'Para el elemento ' + f('t>k') + ', sortea ' + f('j') + ' uniforme en ' + f(r'\{0,\dots,t-1\}') + '.', 'Si ' + f('j<k') + ', reemplaza la posición ' + f('j') + ' del reservorio por el elemento ' + f('t') + ' (esto pasa con probabilidad ' + f('k/t') + ').'])
    + '<p>Vitter (1985) lo llamó Algoritmo R y propuso versiones más rápidas que, en vez de sortear para cada elemento, sortean cuántos elementos saltarse.</p>'
    + deriv('Demostración: cada elemento queda con probabilidad k/t', '<p>Sea ' + f('P_t(i)') + ' la probabilidad de que el elemento ' + f(r'i\le t') + ' esté en el reservorio después de procesar ' + f('t') + ' elementos. Afirmamos ' + f(r'P_t(i)=k/t') + ' para ' + f(r't\ge k') + '.</p>'
        + '<p><b>Base:</b> con ' + f('t=k') + ' todos están, ' + f(r'P_k(i)=1=k/k') + '. <b>Paso:</b> el elemento nuevo ' + f('t') + ' entra con probabilidad ' + f('k/t') + '. Un elemento antiguo ' + f('i') + ' sale solo si entra el nuevo <i>y</i> se elige su posición (probabilidad ' + f('1/k') + '), así que sobrevive con probabilidad ' + f(r'1-\frac kt\cdot\frac1k=\frac{t-1}{t}') + ':</p>'
        + F(r'P_t(i) = P_{t-1}(i)\cdot\frac{t-1}{t} = \frac{k}{t-1}\cdot\frac{t-1}{t} = \frac kt.')
        + '<p>Además todos los subconjuntos de tamaño ' + f('k') + ' son igualmente probables (se prueba igual, con la misma inducción sobre conjuntos), así que es una muestra aleatoria simple sin reemplazo.</p>')
    + '<p><b>Con pesos.</b> Efraimidis y Spirakis (2006) mostraron que, si a cada elemento con peso ' + f('w_i') + ' se le asigna la llave ' + f(r'u_i^{1/w_i}') + ' con ' + f(r'u_i\sim U(0,1)') + ' y se guardan las ' + f('k') + ' llaves más grandes (con un montículo), se obtiene, en un solo pase, una muestra ponderada sin reemplazo: equivale a sacar los ' + f('k') + ' elementos uno a uno, cada vez con probabilidad proporcional al peso entre los que quedan.</p>'
    + '<h3>Ventanas</h3>' + tabla(['ventana', 'definición', 'ejemplo'], [
        ['fija (tumbling)', 'intervalos consecutivos sin traslape', 'pedidos por cada 15 minutos'],
        ['deslizante (hopping, sliding)', 'largo ' + f('L') + ', avanza cada ' + f('s<L') + '; cada evento cae en ' + f('L/s') + ' ventanas', 'últimos 30 minutos, recalculado cada 15'],
        ['de sesión', 'se cierra tras un silencio mayor que ' + f('g'), 'una visita de un usuario a la web']])
    + '<p>Akidau y coautores (2015, el modelo Dataflow, que implementa Apache Beam y cuyas ideas adoptó también Flink) separaron <b>qué</b> se calcula, <b>dónde</b> en el tiempo del evento (ventanas), <b>cuándo</b> se emite el resultado (disparadores y marcas de agua) y <b>cómo</b> se corrigen resultados ya emitidos cuando llegan datos atrasados. '
      'Una marca de agua de ' + f('w') + ' minutos declara "ya no espero eventos con tiempo anterior a ahora menos ' + f('w') + '": una ventana se cierra cuando la marca de agua la pasa, y lo que llega después se descarta o se usa para corregir.</p>'
    + formula('Promedio móvil exponencial', r'm_t = \alpha\,x_t + (1-\alpha)\,m_{t-1}\quad\Longrightarrow\quad m_t = \sum_{j\ge0}\alpha(1-\alpha)^j x_{t-j}',
              'No guarda ventana: los pesos decaen geométricamente. La "edad" promedio de lo que pesa es (1 − α)/α y la vida media (donde el peso cae a la mitad) es ln 2 / (−ln(1 − α)).')
    + ojo('Con una ventana de sesión, el número de sesiones depende fuertemente del umbral de silencio ' + f('g') + ': no es un dato, es una decisión. Y con eventos atrasados, una ventana fija calculada "en tiempo de llegada" puede cambiar mucho respecto de la calculada en tiempo del evento.'),
    demo(EVENTOS + """import matplotlib.pyplot as plt
fijas = ev.resample('15min').sum()
desliz = fijas.rolling(2).sum()        # ventanas de 30 minutos que avanzan cada 15
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(fijas.index, fijas.values, width=0.009, color='#b3bcc6', label='fija 15 min')
ax.plot(desliz.index, desliz.values / 2, color='#264653', marker='o', label='deslizante 30 min (por 15 min)')
ax.legend(); plt.show()""", 'Ventanas fijas y deslizantes sobre 500 eventos simulados.', pkgs='matplotlib'),
    Ej('<p>Implementa el Algoritmo R y verifica la probabilidad ' + f('k/t') + ': flujo ' + c('1, 2, …, 200') + ', ' + f('k=10') + ', 500 repeticiones con el mismo generador (en cada paso se sortea ' + c('j = rng.integers(0, t)') + '). Guarda la frecuencia promedio de inclusión de los elementos 1–10, 11–100 y 101–200. Las tres deberían estar cerca de 0,05.</p>',
       "rng = np.random.default_rng(0)\nk, N, reps = 10, 200, 500\ncuenta = np.zeros(N + 1)\nfor _ in range(reps):\n    res = list(range(1, k + 1))\n    for t in range(k + 1, N + 1):\n        j = rng.integers(0, t)\n        ...\n    cuenta[res] += 1\nfrec = cuenta / reps\nresultado = [frec[1:11].mean(), frec[11:101].mean(), frec[101:201].mean()]",
       "rng = np.random.default_rng(0)\nk, N, reps = 10, 200, 500\ncuenta = np.zeros(N + 1)\nfor _ in range(reps):\n    res = list(range(1, k + 1))\n    for t in range(k + 1, N + 1):\n        j = rng.integers(0, t)\n        if j < k:\n            res[j] = t\n    cuenta[res] += 1\nfrec = cuenta / reps\nresultado = [frec[1:11].mean(), frec[11:101].mean(), frec[101:201].mean()]",
       'if j < k: res[j] = t.', orden=True),
    Ej('<p>Con 500 eventos simulados en 3 horas, calcula: el número de ventanas fijas de 15 minutos, el máximo de eventos en una de ellas y el número de <b>sesiones</b> si una sesión se corta tras más de 1 minuto sin eventos. Guarda las tres cifras.</p>',
       EVENTOS + "fijas = ev.resample('15min').sum()\nsilencios = np.diff(seg)              # segundos entre eventos consecutivos\nsesiones = ...\nresultado = [len(fijas), fijas.max(), sesiones]",
       EVENTOS + "fijas = ev.resample('15min').sum()\nsilencios = np.diff(seg)              # segundos entre eventos consecutivos\nsesiones = int(1 + (silencios > 60).sum())\nresultado = [len(fijas), fijas.max(), sesiones]",
       'Cada silencio de más de 60 segundos abre una sesión nueva: 1 + (silencios > 60).sum().', orden=True),
    Ej('<p>Calcula el promedio móvil exponencial de ' + c('paes_lec') + ' recorriendo los valores uno a uno con ' + f(r'\alpha=0{,}05') + ' (partiendo de ' + f('m_1=x_1') + '), compáralo con ' + c('ewm(alpha=0.05, adjust=False)') + ' de pandas y calcula la vida media en número de observaciones. Guarda ' + c('[m_final, vida_media]') + '.</p>',
       "x = pd.read_csv('estudiantes.csv')['paes_lec'].to_numpy(float)\na = 0.05\nm = x[0]\nfor v in x[1:]:\n    m = ...\nprint(pd.Series(x).ewm(alpha=a, adjust=False).mean().iloc[-1])\nvida_media = ...\nresultado = [m, vida_media]",
       "x = pd.read_csv('estudiantes.csv')['paes_lec'].to_numpy(float)\na = 0.05\nm = x[0]\nfor v in x[1:]:\n    m = a * v + (1 - a) * m\nprint(pd.Series(x).ewm(alpha=a, adjust=False).mean().iloc[-1])\nvida_media = np.log(2) / -np.log(1 - a)\nresultado = [m, vida_media]",
       'm = a·v + (1 − a)·m; vida media = ln 2 / (−ln(1 − a)).', orden=True),
    propuestos([
        ('En el Algoritmo R con ' + f('k=1') + ', ¿con qué probabilidad el elemento ' + f('t') + ' reemplaza al guardado? Demuestra directamente que al final de un flujo de largo ' + f('n') + ' cada elemento quedó con probabilidad ' + f('1/n') + '.',
         'Con probabilidad ' + f('1/t') + '. El elemento ' + f('i') + ' queda si entra (' + f('1/i') + ') y no lo reemplaza ninguno posterior: ' + f(r'\frac1i\prod_{t=i+1}^{n}\Big(1-\frac1t\Big)=\frac1i\prod_{t=i+1}^n\frac{t-1}{t}=\frac1i\cdot\frac in=\frac1n') + ' (producto telescópico).'),
        ('Una ventana deslizante de 1 hora que avanza cada 5 minutos: ¿en cuántas ventanas cae cada evento? Si se calcula ingenuamente, ¿cuánto trabajo extra es respecto de ventanas fijas de 5 minutos? ¿Cómo se evita?',
         'En ' + f('60/5=12') + ' ventanas: 12 veces el trabajo. Se evita calculando agregados de los 12 tramos de 5 minutos y sumando los últimos 12 (posible porque la suma se combina); o manteniendo una suma que agrega el tramo que entra y resta el que sale.'),
        ('Muestra que en el promedio exponencial los pesos ' + f(r'\alpha(1-\alpha)^j') + ' suman 1 y que la edad promedio es ' + f(r'(1-\alpha)/\alpha') + '. ¿Qué ' + f(r'\alpha') + ' da una edad promedio de 19 observaciones?',
         'Serie geométrica: ' + f(r'\alpha\sum_j(1-\alpha)^j=\alpha/\alpha=1') + '. Edad promedio ' + f(r'\sum_j j\,\alpha(1-\alpha)^j = \alpha\frac{1-\alpha}{\alpha^2}=\frac{1-\alpha}{\alpha}') + ' (usando ' + f(r'\sum_j jq^j=q/(1-q)^2') + '). Con 19: ' + f(r'\alpha=1/20=0{,}05') + '.'),
    ]),
    check([
        ('¿Con qué probabilidad entra al reservorio el elemento número 1.000 si k = 50?', '50/1.000 = 5 %.'),
        ('¿Qué diferencia hay entre una ventana fija y una deslizante?', 'Las fijas no se traslapan; las deslizantes sí, y cada evento cae en varias.'),
        ('¿Para qué sirve una marca de agua?', 'Para decidir cuándo cerrar una ventana en tiempo del evento, aceptando que puede llegar algún dato atrasado.'),
    ]),
])

# ============================================================ filtros de Bloom
BLOOM = """P = 2_147_483_647                          # un primo (2^31 − 1)
rng = np.random.default_rng(42)
A, B = rng.integers(1, P, k), rng.integers(0, P, k)   # k funciones de hash h_i(x) = ((a_i x + b_i) mod P) mod m
def posiciones(x):
    x = np.asarray(x, dtype=np.int64)
    return ((A[:, None] * (x[None, :] % P) + B[:, None]) % P) % m
"""
e6 = Lec('bloom', 'Filtros de Bloom', 'Pertenencia aproximada con pocos bits: tasa de falsos positivos derivada, número óptimo de funciones y dimensionamiento', 'Avanzado', [
    ideas('Un filtro de Bloom (Bloom, 1970) responde "¿ya vi este elemento?" con un arreglo de ' + f('m') + ' bits y ' + f('k') + ' funciones de hash.',
          'Nunca da falsos negativos: si dice "no", es no. Puede dar falsos positivos con una tasa que se controla con ' + f('m/n') + ' (bits por elemento) y ' + f('k') + '.',
          'La tasa es ' + f(r'\approx(1-e^{-kn/m})^k') + ', minimizada en ' + f(r'k^*=(m/n)\ln2') + ': con 9,6 bits por elemento se logra 1 %, sin importar cuán grandes sean los elementos.',
          'Se usa para evitar lecturas a disco que no encontrarían nada (Cassandra, HBase, Bigtable), para no repetir URLs en un rastreador web y en joins distribuidos.'),
    receta('Cómo funciona', ['Arreglo de ' + f('m') + ' bits en 0 y ' + f('k') + ' funciones de hash ' + f(r'h_1,\dots,h_k') + ' con valores en ' + f(r'\{0,\dots,m-1\}') + '.', '<b>Insertar</b> ' + f('x') + ': poner en 1 los bits ' + f(r'h_1(x),\dots,h_k(x)') + '.', '<b>Consultar</b> ' + f('y') + ': responder "quizás está" si los ' + f('k') + ' bits están en 1; "no está" si alguno es 0.'])
    + deriv('Derivación: la tasa de falsos positivos y el k óptimo', '<p>Suponemos hashes independientes y uniformes. Tras insertar ' + f('n') + ' elementos se hicieron ' + f('kn') + ' marcas; un bit dado sigue en 0 con probabilidad</p>'
        + F(r'p_0 = \Big(1-\frac1m\Big)^{kn}\approx e^{-kn/m}.')
        + '<p>Un elemento que no se insertó da falso positivo si sus ' + f('k') + ' bits están en 1. Aproximando esos eventos como independientes (con ' + f('m') + ' grande es muy buena aproximación):</p>'
        + F(r'\varepsilon(k) \approx \big(1-e^{-kn/m}\big)^k.')
        + '<p>Para optimizar en ' + f('k') + ', escribe ' + f(r'q=e^{-kn/m}') + ', es decir ' + f(r'k=-\frac mn\ln q') + '. Entonces ' + f(r'\ln\varepsilon = k\ln(1-q) = -\frac mn\ln q\,\ln(1-q)') + ', que es simétrico en ' + f(r'q\leftrightarrow1-q') + ' y se minimiza en ' + f(r'q=\tfrac12') + ' (la mitad de los bits en 1). Así</p>'
        + F(r'k^* = \frac mn\ln2,\qquad \varepsilon^* = 2^{-k^*} = \big(2^{-\ln2}\big)^{m/n}\approx 0{,}6185^{\,m/n}.')
        + '<p>Despejando ' + f('m') + ' para una tasa objetivo ' + f(r'\varepsilon') + ': ' + f(r'm = -\frac{n\ln\varepsilon}{(\ln 2)^2}\approx 1{,}44\,n\log_2\frac1\varepsilon') + '. Para 1 % son 9,59 bits por elemento y ' + f(r'k\approx7') + '; para 0,1 %, 14,4 bits y ' + f(r'k\approx10') + '.</p>')
    + '<p><b>Hashes en la práctica.</b> En vez de ' + f('k') + ' funciones independientes, Kirsch y Mitzenmacher (2006) mostraron que basta ' + f(r'g_i(x)=h_1(x)+i\,h_2(x)\bmod m') + ' con dos hashes, sin empeorar la tasa asintótica. '
      '<b>Borrar</b> no se puede (apagar un bit puede borrar otros elementos); el filtro de Bloom con contadores guarda un contador de pocos bits por posición y permite restar. <b>Unir</b> dos filtros del mismo tamaño y hashes es el OR de sus bits.</p>'
    + ojo('El filtro no guarda los elementos: no se puede listar lo que contiene. Y la tasa de falsos positivos sube rápido si insertas más elementos de los ' + f('n') + ' para los que lo dimensionaste: con el doble de elementos y el mismo ' + f('m') + ' y ' + f('k') + ', 1 % pasa a casi 16 %.'),
    demo("""m_n = np.linspace(2, 20, 100)
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3.2))
for k in [1, 3, 7]:
    ax.plot(m_n, (1 - np.exp(-k / m_n))**k, label=f'k = {k}')
ax.plot(m_n, 0.6185**m_n, 'k--', label='k óptimo')
ax.set_yscale('log'); ax.set_xlabel('bits por elemento (m/n)'); ax.set_ylabel('falsos positivos'); ax.legend(); plt.show()""",
         'La tasa de falsos positivos según los bits por elemento: cada k tiene su zona y la envolvente es el k óptimo.', pkgs='matplotlib'),
    Ej('<p>Dimensiona un filtro para ' + f('n=1000') + ' elementos con tasa objetivo ' + f(r'\varepsilon=0{,}01') + ': ' + f(r'm=\lceil -n\ln\varepsilon/(\ln2)^2\rceil') + ' y ' + f(r'k=\mathrm{round}((m/n)\ln2)') + '. Guarda ' + c('[m, k, m/n]') + '.</p>',
       "n, eps = 1000, 0.01\nm = ...\nk = ...\nresultado = [m, k, m / n]",
       "n, eps = 1000, 0.01\nm = int(np.ceil(-n * np.log(eps) / np.log(2)**2))\nk = int(round(m / n * np.log(2)))\nresultado = [m, k, m / n]",
       'm = ceil(−n·ln ε / (ln 2)²); k = round(m/n · ln 2).', orden=True),
    Ej('<p>Implementa el filtro con esas cifras: inserta 1.000 identificadores al azar, consulta 20.000 que no insertaste y mide la tasa empírica de falsos positivos; compárala con la teórica. Verifica también que no hay falsos negativos. Guarda ' + c('[fp_empirica, fp_teorica, sin_falsos_negativos]') + '.</p>',
       "n, m, k = 1000, 9586, 7\n" + BLOOM + "bits = np.zeros(m, dtype=bool)\ninsertados = rng.choice(10**9, n, replace=False)          # se sortean después de los hashes\notros = rng.choice(10**9, 20_000, replace=False)\notros = otros[~np.isin(otros, insertados)]\nbits[...] = True\nquizas = bits[posiciones(otros)].all(axis=0)\nfp_teo = (1 - np.exp(-k * n / m))**k\nresultado = [quizas.mean(), fp_teo, bool(bits[posiciones(insertados)].all())]",
       "n, m, k = 1000, 9586, 7\n" + BLOOM + "bits = np.zeros(m, dtype=bool)\ninsertados = rng.choice(10**9, n, replace=False)          # se sortean después de los hashes\notros = rng.choice(10**9, 20_000, replace=False)\notros = otros[~np.isin(otros, insertados)]\nbits[posiciones(insertados).ravel()] = True\nquizas = bits[posiciones(otros)].all(axis=0)\nfp_teo = (1 - np.exp(-k * n / m))**k\nresultado = [quizas.mean(), fp_teo, bool(bits[posiciones(insertados)].all())]",
       'Insertar es poner en True las posiciones de todos los insertados: bits[posiciones(insertados).ravel()] = True.', orden=True),
    Ej('<p>El ' + f('k') + ' óptimo continuo no es entero. Con ' + f('m/n=8') + ', evalúa ' + f(r'\varepsilon(k)=(1-e^{-k/8})^k') + ' para ' + f(r'k=1,\dots,15') + ' y guarda ' + c('[k_mejor, eps_min, k_continuo]') + ' con ' + f(r'k_{\text{continuo}}=8\ln2') + '.</p>',
       "k = np.arange(1, 16)\neps = ...\nresultado = [k[np.argmin(eps)], eps.min(), 8 * np.log(2)]",
       "k = np.arange(1, 16)\neps = (1 - np.exp(-k / 8))**k\nresultado = [k[np.argmin(eps)], eps.min(), 8 * np.log(2)]",
       'eps = (1 − exp(−k/8))**k.', orden=True),
    propuestos([
        ('Un rastreador web quiere recordar 1.000 millones de URL con 1 % de falsos positivos. ¿Cuánta memoria usa el filtro? Compáralo con guardar las URL (unos 80 bytes cada una).',
         f(r'm\approx9{,}59\cdot10^9') + ' bits ' + f(r'\approx1{,}2') + ' GB, con 7 hashes. Guardar las URL: 80 GB (más la estructura de búsqueda). Un falso positivo solo significa no visitar una URL nueva, un costo aceptable.'),
        ('Un filtro se dimensionó para ' + f('n') + ' elementos con ' + f(r'm/n=9{,}6') + ' y ' + f('k=7') + '. ¿Qué tasa de falsos positivos tiene si se insertan ' + f('2n') + '?',
         'Con el doble, ' + f(r'kn/m') + ' pasa a ' + f(r'7\cdot2/9{,}6=1{,}458') + ': ' + f(r'(1-e^{-1{,}458})^7=(0{,}767)^7\approx0{,}156') + '. De 1 % a 15,6 %.'),
        ('Explica por qué un filtro de Bloom nunca da falsos negativos y por qué no se puede borrar un elemento apagando sus bits.',
         'Al insertar ' + f('x') + ' sus ' + f('k') + ' bits quedan en 1 y nada los apaga, así que consultar ' + f('x') + ' siempre encuentra todos en 1. Si se apagaran los bits de ' + f('x') + ', alguno podría ser compartido con otro elemento ' + f('y') + ' insertado, y entonces ' + f('y') + ' daría "no está": un falso negativo.'),
    ]),
    check([
        ('¿Qué errores puede cometer un filtro de Bloom?', 'Solo falsos positivos; nunca falsos negativos.'),
        ('¿Cuántos bits por elemento necesita para 1 % de falsos positivos?', 'Cerca de 9,6, con 7 funciones de hash.'),
        ('¿Qué fracción de bits queda en 1 con el k óptimo?', 'La mitad.'),
    ]),
])

# ============================================================ Count-Min y HyperLogLog
MEZCLA = """def mezcla(x):
    # hash de 64 bits (el finalizador de splitmix64): enteros parecidos dan valores muy distintos
    z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))
"""
CM = """rng = np.random.default_rng(1)
flujo = rng.zipf(1.3, 200_000) % 100_000      # 200.000 visitas a páginas; unas pocas muy visitadas
N = len(flujo)
eps, delta = 0.001, 0.01
w, d = int(np.ceil(np.e / eps)), int(np.ceil(np.log(1 / delta)))
P = 2_147_483_647
A, B = rng.integers(1, P, d), rng.integers(0, P, d)   # una función de hash por fila (se sortean después del flujo)
def columnas(x):
    x = np.asarray(x, dtype=np.int64)
    return ((A[:, None] * x[None, :] + B[:, None]) % P) % w
"""
e7 = Lec('sketches', 'Contar en flujos: Count-Min Sketch y HyperLogLog', 'Frecuencias con cota de error garantizada y conteo de distintos con 1 KB, con sus derivaciones', 'Avanzado', [
    ideas('Un <b>sketch</b> es un resumen chico de un flujo que responde preguntas aproximadas con error controlado. Se pueden <b>combinar</b>: el sketch de dos flujos es una operación simple de los sketches de cada uno.',
          'El <b>Count-Min Sketch</b> (Cormode y Muthukrishnan, 2005) estima cuántas veces apareció cada elemento. Nunca subestima, y con ' + f(r'w=\lceil e/\varepsilon\rceil') + ' columnas y ' + f(r'd=\lceil\ln(1/\delta)\rceil') + ' filas el error supera ' + f(r'\varepsilon N') + ' con probabilidad a lo más ' + f(r'\delta') + '.',
          '<b>HyperLogLog</b> (Flajolet y coautores, 2007) estima cuántos elementos <b>distintos</b> hay con un error relativo cercano a ' + f(r'1{,}04/\sqrt m') + ' usando ' + f('m') + ' registros de 5 o 6 bits: con 16.384 registros (12 KB), 0,8 %.'),
    '<h3>Count-Min Sketch</h3>' + receta('Cómo funciona', ['Una tabla de ' + f(r'd\times w') + ' contadores en 0 y una función de hash ' + f('h_j') + ' por fila.', 'Al llegar ' + f('x') + ': suma 1 en ' + f(r'T[j, h_j(x)]') + ' para cada fila ' + f('j') + '.', 'Para estimar la frecuencia de ' + f('x') + ': ' + f(r'\hat f_x = \min_j T[j,h_j(x)]') + '.'])
    + deriv('Derivación: la cota de error', '<p>En la fila ' + f('j') + ', la celda de ' + f('x') + ' tiene ' + f(r'f_x + X_j') + ', donde ' + f(r'X_j=\sum_{y\ne x}f_y\,\mathbb 1[h_j(y)=h_j(x)]\ge0') + ' son los choques. Por eso ' + f(r'\hat f_x\ge f_x') + ': nunca subestima.</p>'
        + '<p>Con hashes de una familia universal (dos valores distintos chocan con probabilidad ' + f(r'\le1/w') + '), ' + f(r'\mathbb E[X_j]\le\sum_{y\ne x}f_y/w\le N/w') + '. Por la desigualdad de Markov, con ' + f(r'w=\lceil e/\varepsilon\rceil') + ':</p>'
        + F(r'P\big(X_j\ge\varepsilon N\big)\le\frac{\mathbb E[X_j]}{\varepsilon N}\le\frac{1}{w\varepsilon}\le\frac1e.')
        + '<p>El mínimo supera ' + f(r'f_x+\varepsilon N') + ' solo si <b>todas</b> las filas lo superan; con hashes independientes entre filas:</p>'
        + F(r'P\big(\hat f_x > f_x+\varepsilon N\big)\le e^{-d}\le\delta\quad\text{si } d=\lceil\ln(1/\delta)\rceil.')
        + '<p>La memoria es ' + f(r'O\big(\tfrac1\varepsilon\log\tfrac1\delta\big)') + ' contadores, independiente del número de elementos distintos. El error es relativo a ' + f('N') + ' (el total), así que es excelente para los elementos frecuentes (encontrar los "más vistos") y malo para los raros.</p>')
    + '<h3>HyperLogLog</h3><p>Para contar distintos sin guardarlos, se aplica un hash uniforme a cada elemento (los repetidos dan el mismo hash, así que no cuentan dos veces) y se mira el patrón de bits.</p>'
    + deriv('La idea: rachas de ceros', '<p>Sea ' + f(r'\rho') + ' la posición del primer 1 en los bits del hash (1 si el primer bit es 1). Para un hash uniforme, ' + f(r'P(\rho\ge r)=2^{-(r-1)}') + ': es como pedir ' + f('r-1') + ' sellos seguidos al lanzar una moneda. Entre ' + f('n') + ' valores distintos, el máximo de ' + f(r'\rho') + ' anda cerca de ' + f(r'\log_2 n') + ', así que ' + f(r'2^{\max\rho}') + ' estima ' + f('n') + ' (la idea de Flajolet y Martin, 1985).</p>'
        + '<p>Un solo máximo tiene una varianza enorme (puede equivocarse por un factor 2 o más). HyperLogLog hace <b>promedio estocástico</b>: usa los primeros ' + f('p') + ' bits del hash para elegir uno de ' + f('m=2^p') + ' registros y guarda en el registro ' + f('M_j') + ' el máximo ' + f(r'\rho') + ' de los bits restantes. Cada registro ve unos ' + f('n/m') + ' valores distintos, y se combinan con una media armónica, poco sensible a los registros con valores grandes:</p>'
        + F(r'\hat n = \alpha_m\, m^2\Big(\sum_{j=1}^m 2^{-M_j}\Big)^{-1},\qquad \alpha_m\approx\frac{0{,}7213}{1+1{,}079/m}\ (m\ge128),\qquad \frac{\mathrm{sd}(\hat n)}{n}\approx\frac{1{,}04}{\sqrt m}.')
        + '<p>La constante ' + f(r'\alpha_m') + ' corrige el sesgo y el error relativo ' + f(r'1{,}04/\sqrt m') + ' lo derivaron Flajolet y coautores. Para pocos elementos (' + f(r'\hat n\le2{,}5m') + ' y con registros en 0) se usa el conteo lineal ' + f(r'm\ln(m/V)') + ', con ' + f('V') + ' registros vacíos.</p>')
    + '<p>Dos HyperLogLog del mismo tamaño se <b>unen</b> tomando el máximo registro a registro: así se cuentan los usuarios distintos de toda la semana juntando los de cada día, algo imposible con conteos exactos sin guardar los identificadores. Redis, BigQuery (' + c('APPROX_COUNT_DISTINCT') + ') y Spark (' + c('approx_count_distinct') + ') lo usan.</p>'
    + ojo('Los sketches dependen de un hash de buena calidad. Un hash malo (por ejemplo, ' + c('x % m') + ' sobre identificadores consecutivos) rompe los supuestos de uniformidad y los errores dejan de cumplir las cotas.'),
    demo(MEZCLA + """rng = np.random.default_rng(2)
usuarios = rng.integers(0, 60_000, 200_000)
real = len(np.unique(usuarios))
h = (mezcla(usuarios) >> np.uint64(32)).astype(np.int64)    # 32 bits de hash
for p in [6, 8, 10, 12]:
    m = 2**p
    idx, resto = h >> (32 - p), h & ((1 << (32 - p)) - 1)
    rho = (32 - p) - np.frexp(resto.astype(float))[1] + 1   # posición del primer 1
    M = np.zeros(m, dtype=np.int64); np.maximum.at(M, idx, rho)
    est = 0.7213 / (1 + 1.079 / m) * m * m / np.sum(2.0 ** -M)
    print(f'm = {m:5d}: estimación {est:8.0f}, error {100 * (est / real - 1):+.1f} %  (típico ±{104 / np.sqrt(m):.1f} %)')
print('distintos reales:', real)""", 'HyperLogLog con distintos números de registros: el error típico baja como 1/√m.'),
    Ej('<p>Dimensiona un Count-Min Sketch con ' + f(r'\varepsilon=0{,}001') + ' y ' + f(r'\delta=0{,}01') + ': calcula ' + f('w') + ', ' + f('d') + ' y la memoria en KB con contadores de 4 bytes. Guarda ' + c('[w, d, kb]') + '.</p>',
       "eps, delta = 0.001, 0.01\nw = ...\nd = ...\nkb = w * d * 4 / 1024\nresultado = [w, d, kb]",
       "eps, delta = 0.001, 0.01\nw = int(np.ceil(np.e / eps))\nd = int(np.ceil(np.log(1 / delta)))\nkb = w * d * 4 / 1024\nresultado = [w, d, kb]",
       'w = ceil(e/ε), d = ceil(ln(1/δ)).', orden=True),
    Ej('<p>Implementa el Count-Min Sketch sobre 200.000 visitas con distribución de Zipf. Llena la tabla (usa ' + c('np.add.at') + '), estima la frecuencia de cada página que apareció y compárala con la real. Guarda ' + c('[nunca_subestima, fraccion_dentro_de_la_cota, error_maximo, eps_N]') + '.</p>',
       CM + "tabla = np.zeros((d, w), dtype=np.int64)\ncol = columnas(flujo)\nfor j in range(d):\n    ...\nreales = np.bincount(flujo)\nids = np.unique(flujo)\nest = tabla[np.arange(d)[:, None], columnas(ids)].min(axis=0)\nerr = est - reales[ids]\nresultado = [bool((err >= 0).all()), (err <= eps * N).mean(), err.max(), eps * N]",
       CM + "tabla = np.zeros((d, w), dtype=np.int64)\ncol = columnas(flujo)\nfor j in range(d):\n    np.add.at(tabla[j], col[j], 1)\nreales = np.bincount(flujo)\nids = np.unique(flujo)\nest = tabla[np.arange(d)[:, None], columnas(ids)].min(axis=0)\nerr = est - reales[ids]\nresultado = [bool((err >= 0).all()), (err <= eps * N).mean(), err.max(), eps * N]",
       'np.add.at(tabla[j], col[j], 1) suma 1 en cada columna de la fila j (también cuando se repite).', orden=True),
    Ej('<p>Implementa HyperLogLog con ' + f('p=10') + ' (1.024 registros) sobre 200.000 visitas de usuarios: el registro es ' + c('h >> (32 - p)') + ' y ' + f(r'\rho') + ' sale de los ' + f('32-p') + ' bits restantes (con ' + c('np.frexp') + ', que da el número de bits de un entero). Guarda ' + c('[distintos_reales, estimacion, error_relativo]') + '.</p>',
       MEZCLA + "rng = np.random.default_rng(2)\nusuarios = rng.integers(0, 60_000, 200_000)\nreal = len(np.unique(usuarios))\np = 10; m = 2**p\nh = (mezcla(usuarios) >> np.uint64(32)).astype(np.int64)\nidx, resto = h >> (32 - p), h & ((1 << (32 - p)) - 1)\nrho = (32 - p) - np.frexp(resto.astype(float))[1] + 1\nM = np.zeros(m, dtype=np.int64)\nnp.maximum.at(M, idx, rho)\nalfa = 0.7213 / (1 + 1.079 / m)\nest = ...\nresultado = [real, est, est / real - 1]",
       MEZCLA + "rng = np.random.default_rng(2)\nusuarios = rng.integers(0, 60_000, 200_000)\nreal = len(np.unique(usuarios))\np = 10; m = 2**p\nh = (mezcla(usuarios) >> np.uint64(32)).astype(np.int64)\nidx, resto = h >> (32 - p), h & ((1 << (32 - p)) - 1)\nrho = (32 - p) - np.frexp(resto.astype(float))[1] + 1\nM = np.zeros(m, dtype=np.int64)\nnp.maximum.at(M, idx, rho)\nalfa = 0.7213 / (1 + 1.079 / m)\nest = alfa * m * m / np.sum(2.0 ** -M)\nresultado = [real, est, est / real - 1]",
       'est = alfa·m²/Σ 2^(−M_j).', orden=True, rt=1e-6),
    propuestos([
        ('Un Count-Min Sketch tiene ' + f('w=2719') + ', ' + f('d=5') + ' y ha visto ' + f(r'N=10^7') + ' eventos. Una página tiene frecuencia estimada 15.000. ¿Qué puedes asegurar sobre su frecuencia real?',
         'Que está entre ' + f(r'15000-\varepsilon N') + ' y 15.000 con probabilidad al menos ' + f(r'1-\delta') + ', con ' + f(r'\varepsilon=e/w\approx0{,}001') + ' y ' + f(r'\delta=e^{-5}\approx0{,}0067') + ': entre unos 5.000 y 15.000. Nunca es mayor que 15.000. Para elementos raros la cota es poco útil.'),
        ('¿Cuántos registros necesita un HyperLogLog para un error relativo típico de 2 %? ¿Cuánta memoria con 6 bits por registro? ¿Y si quieres 0,5 %?',
         f(r'1{,}04/\sqrt m=0{,}02\Rightarrow m=2704') + ', y como debe ser potencia de 2, ' + f(r'm=4096') + ' (3 KB). Para 0,5 %: ' + f(r'm\ge43264') + ', o sea ' + f(r'2^{16}=65536') + ' registros (48 KB). Cuadruplicar la precisión cuesta 16 veces la memoria.'),
        ('Demuestra que si ' + f('U') + ' es un entero de ' + f('b') + ' bits uniforme, ' + f(r'P(\rho\ge r)=2^{-(r-1)}') + ', y explica por qué el máximo de ' + f(r'\rho') + ' entre ' + f('n') + ' valores distintos crece como ' + f(r'\log_2n') + '.',
         f(r'\rho\ge r') + ' exige que los primeros ' + f('r-1') + ' bits sean 0; cada uno lo es con probabilidad 1/2 de forma independiente: ' + f(r'2^{-(r-1)}') + '. Con ' + f('n') + ' valores, ' + f(r'P(\max\rho<r)=(1-2^{-(r-1)})^n\approx\exp(-n2^{-(r-1)})') + ', que pasa de casi 0 a casi 1 cuando ' + f(r'2^{r-1}') + ' cruza ' + f('n') + ', es decir en ' + f(r'r\approx\log_2n+1') + '.'),
    ]),
    check([
        ('¿Puede un Count-Min Sketch subestimar una frecuencia?', 'No: los choques solo suman.'),
        ('¿Cómo se unen dos HyperLogLog?', 'Tomando el máximo de cada registro.'),
        ('¿Por qué el Count-Min sirve para los más frecuentes pero no para los raros?', 'Porque su error es relativo al total N, que es pequeño frente a las frecuencias grandes y enorme frente a las chicas.'),
    ]),
])

# ============================================================ sistemas distribuidos
ANILLO = """import hashlib, bisect
def h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)       # hash estable de 32 bits
llaves = [h(f'usuario{i}') for i in range(10_000)]
def anillo(n, virtuales):
    puntos = sorted((h(f'nodo{j}#{r}'), j) for j in range(n) for r in range(virtuales))
    return [p for p, _ in puntos], [j for _, j in puntos]
def asignar(pos, dueno, x):
    return dueno[bisect.bisect(pos, x) % len(pos)]   # el primer punto del anillo después de x (dando la vuelta)
"""
e8 = Lec('distribuidos', 'Datos distribuidos: CAP, quórums, relojes vectoriales y hashing consistente', 'Qué garantiza una base replicada, cuándo una lectura puede ver un dato viejo y cómo repartir llaves entre nodos', 'Avanzado', [
    ideas('El teorema <b>CAP</b> (conjetura de Brewer en 2000, demostrada por Gilbert y Lynch en 2002): si la red se parte, un sistema replicado debe elegir entre responder siempre (disponibilidad) o responder solo lo más reciente (consistencia linealizable).',
          'Con ' + f('N') + ' réplicas, si cada escritura espera a ' + f('W') + ' y cada lectura consulta ' + f('R') + ', ' + f('R+W>N') + ' garantiza que toda lectura toque al menos una réplica con la última escritura.',
          'Sin un reloj global, los <b>relojes vectoriales</b> dicen si un evento ocurrió antes que otro o si fueron concurrentes (y hay un conflicto que resolver).',
          'El <b>hashing consistente</b> (Karger y coautores, 1997) reparte llaves en un anillo: al agregar un nodo se mueve solo la fracción ' + f(r'\approx1/(n+1)') + ' de las llaves, en vez de casi todas.'),
    '<h3>CAP y PACELC</h3><p>En el teorema CAP, consistencia significa <b>linealizabilidad</b>: el sistema se comporta como si hubiera una sola copia y cada operación ocurriera en un instante. Durante una partición de red, un nodo que no puede hablar con los demás debe elegir entre contestar (quizás con un dato viejo) o negarse. '
    'Abadi (2012) lo completó con PACELC: si hay partición (P), se elige entre disponibilidad (A) y consistencia (C); si no (E, <i>else</i>), entre latencia (L) y consistencia (C), porque esperar a otras réplicas siempre cuesta tiempo. Dynamo y Cassandra son PA/EL por defecto; las bases que replican con consenso (Spanner, etcd) son PC/EC.</p>'
    + tabla(['modelo de consistencia', 'garantiza'], [
        ['linealizable', 'cada lectura ve la última escritura confirmada, como con una sola copia'],
        ['secuencial', 'todos ven las operaciones en el mismo orden, que respeta el de cada cliente'],
        ['causal', 'si A pudo influir en B, todos ven A antes que B; lo concurrente puede verse en distinto orden'],
        ['leer tus escrituras', 'un cliente siempre ve lo que él mismo escribió'],
        ['eventual', 'si dejan de llegar escrituras, todas las réplicas terminan iguales']])
    + '<h3>Quórums</h3>' + deriv('Derivación: R + W > N y la probabilidad de leer un dato viejo', '<p>Una escritura quedó en un conjunto ' + f('Q_W') + ' de ' + f('W') + ' réplicas y una lectura consulta ' + f('Q_R') + ' de ' + f('R') + '. Si ' + f('R+W>N') + ', por el principio del palomar ' + f(r'|Q_R\cap Q_W|\ge R+W-N\ge1') + ': la lectura ve la versión nueva (y elige la de mayor número de versión). '
        'Si además ' + f('W>N/2') + ', dos escrituras siempre comparten una réplica, que puede ordenarlas.</p>'
        + '<p>Si ' + f(r'R+W\le N') + ' y las réplicas de la lectura se eligen al azar, la lectura es vieja cuando ' + f('Q_R') + ' cae entero fuera de ' + f('Q_W') + ':</p>'
        + F(r'P(\text{lectura vieja}) = \binom{N-W}{R}\Big/\binom{N}{R}.')
        + '<p>Con ' + f('N=3, R=W=1') + ': ' + f(r'\binom21/\binom31=2/3') + '. Con ' + f('N=5, R=W=2') + ': ' + f(r'\binom32/\binom52=3/10') + '. (Es el peor caso, justo después de escribir; con el tiempo la replicación de fondo propaga la escritura y la probabilidad baja.) Dynamo (DeCandia y coautores, 2007) usaba típicamente ' + f('(N,R,W)=(3,2,2)') + '.</p>')
    + '<h3>Relojes vectoriales</h3><p>Cada uno de los ' + f('n') + ' procesos mantiene un vector ' + f('V') + ' de ' + f('n') + ' contadores (Fidge y Mattern, 1988). En cada evento propio, el proceso ' + f('i') + ' suma 1 a ' + f('V[i]') + '; al recibir un mensaje con el vector ' + f('U') + ', toma ' + f(r'V\leftarrow\max(V,U)') + ' componente a componente y luego suma 1 a ' + f('V[i]') + '. Entonces:</p>'
    + F(r'a\to b\ (\text{a ocurrió antes que b})\iff V_a\le V_b\ \text{componente a componente y } V_a\ne V_b.')
    + '<p>Si ni ' + f(r'V_a\le V_b') + ' ni ' + f(r'V_b\le V_a') + ', los eventos son <b>concurrentes</b>: dos escrituras concurrentes son un conflicto. Se resuelve con "gana la última escritura" (pierde datos), devolviendo ambas versiones a la aplicación, o con <b>CRDT</b> (Shapiro y coautores, 2011), estructuras cuya fusión es asociativa, conmutativa e idempotente, como un contador que guarda un conteo por réplica y se fusiona con el máximo por componente.</p>'
    + '<h3>Hashing consistente</h3><p>Con ' + f(r'h(k)\bmod n') + ', pasar de ' + f('n') + ' a ' + f('n+1') + ' nodos mueve casi todas las llaves: una llave se queda solo si ' + f(r'h\bmod n=h\bmod(n+1)') + ', lo que por el teorema chino del resto ocurre en ' + f('n') + ' de cada ' + f('n(n+1)') + ' valores, una fracción ' + f(r'1/(n+1)') + '. '
      'En el hashing consistente, nodos y llaves se ubican en un anillo (los valores del hash) y cada llave pertenece al primer nodo que la sigue en el anillo. Un nodo nuevo solo le quita llaves a su vecino: se mueve la fracción esperada ' + f(r'1/(n+1)') + '. '
      'Con un solo punto por nodo los arcos son muy desiguales (el arco más largo mide en promedio cerca de ' + f(r'\ln n/n') + ' del anillo, no ' + f('1/n') + '); por eso cada nodo se ubica en cientos de puntos <b>virtuales</b>.</p>'
    + ojo('"Consistencia" significa cosas distintas en CAP (linealizabilidad) y en ACID (que una transacción respete las reglas de integridad de la base). Y la consistencia eventual no dice cuánto tarda: en un sistema con mucha carga, "eventual" pueden ser segundos o minutos.'),
    demo("""def compara(a, b):
    a, b = np.array(a), np.array(b)
    if (a == b).all(): return 'iguales'
    if (a <= b).all(): return 'a antes que b'
    if (b <= a).all(): return 'b antes que a'
    return 'concurrentes: conflicto'
print(compara([2, 0, 1], [3, 1, 1]))
print(compara([2, 1, 0], [1, 0, 3]))""", 'Comparar relojes vectoriales.'),
    Ej('<p>Con ' + f('N=5') + ' réplicas, cuenta las configuraciones ' + f(r'(R,W)') + ' con ' + f(r'1\le R,W\le5') + ' que cumplen ' + f('R+W>N') + ', y cuántas cumplen además ' + f('W>N/2') + '. Calcula también la probabilidad de lectura vieja (justo después de escribir) para ' + f('N=3,R=W=1') + ' y ' + f('N=5,R=W=2') + '. Guarda las cuatro cifras.</p>',
       "from math import comb\nN = 5\ncfg = [(R, W) for R in range(1, N + 1) for W in range(1, N + 1)]\nfuertes = ...\nfuertes_w = ...\ndef p_vieja(N, R, W):\n    return ...\nresultado = [fuertes, fuertes_w, p_vieja(3, 1, 1), p_vieja(5, 2, 2)]",
       "from math import comb\nN = 5\ncfg = [(R, W) for R in range(1, N + 1) for W in range(1, N + 1)]\nfuertes = sum(R + W > N for R, W in cfg)\nfuertes_w = sum(R + W > N and 2 * W > N for R, W in cfg)\ndef p_vieja(N, R, W):\n    return comb(N - W, R) / comb(N, R)\nresultado = [fuertes, fuertes_w, p_vieja(3, 1, 1), p_vieja(5, 2, 2)]",
       'p_vieja = comb(N − W, R)/comb(N, R).', orden=True),
    Ej('<p>Reparte 10.000 llaves entre 10 nodos y pasa a 11. Calcula la fracción de llaves que cambian de nodo con ' + c('h % n') + ', con un anillo de 1 punto por nodo y con un anillo de 100 puntos virtuales por nodo. Guarda las tres fracciones.</p>',
       ANILLO + "x = np.array(llaves)\nmod = np.mean(x % 10 != x % 11)\ndef fraccion_movida(virtuales):\n    p10, d10 = anillo(10, virtuales)\n    p11, d11 = anillo(11, virtuales)\n    antes = np.array([asignar(p10, d10, k) for k in llaves])\n    despues = ...\n    return ...\nresultado = [mod, fraccion_movida(1), fraccion_movida(100)]",
       ANILLO + "x = np.array(llaves)\nmod = np.mean(x % 10 != x % 11)\ndef fraccion_movida(virtuales):\n    p10, d10 = anillo(10, virtuales)\n    p11, d11 = anillo(11, virtuales)\n    antes = np.array([asignar(p10, d10, k) for k in llaves])\n    despues = np.array([asignar(p11, d11, k) for k in llaves])\n    return np.mean(antes != despues)\nresultado = [mod, fraccion_movida(1), fraccion_movida(100)]",
       'despues: lo mismo con p11 y d11; la fracción es np.mean(antes != despues).', orden=True),
    Ej('<p>Implementa la comparación de relojes vectoriales y clasifica estos cuatro pares ' + f('(a, b)') + ' como ' + c("'antes'") + ' (a ocurrió antes que b), ' + c("'despues'") + ', ' + c("'concurrentes'") + ' o ' + c("'iguales'") + '. Guarda la lista de cuatro textos.</p>',
       "pares = [([1, 2, 0], [2, 2, 1]), ([3, 0, 0], [2, 4, 0]), ([2, 2, 2], [2, 2, 2]), ([4, 1, 3], [1, 1, 2])]\ndef relacion(a, b):\n    a, b = np.array(a), np.array(b)\n    ...\nresultado = [relacion(a, b) for a, b in pares]",
       "pares = [([1, 2, 0], [2, 2, 1]), ([3, 0, 0], [2, 4, 0]), ([2, 2, 2], [2, 2, 2]), ([4, 1, 3], [1, 1, 2])]\ndef relacion(a, b):\n    a, b = np.array(a), np.array(b)\n    if (a == b).all(): return 'iguales'\n    if (a <= b).all(): return 'antes'\n    if (b <= a).all(): return 'despues'\n    return 'concurrentes'\nresultado = [relacion(a, b) for a, b in pares]",
       'Primero revisa si son iguales; después si a ≤ b en todo, o b ≤ a en todo; si no, son concurrentes.', orden=True),
    propuestos([
        ('Una base con ' + f('N=3') + ' quiere tolerar la caída de una réplica tanto para leer como para escribir, sin perder la garantía ' + f('R+W>N') + '. ¿Qué ' + f(r'(R,W)') + ' eliges? ¿Y si las lecturas son 100 veces más frecuentes que las escrituras y la latencia de lectura es lo que más importa?',
         'Con una réplica caída quedan 2, así que ' + f(r'R,W\le2') + ' y ' + f('R+W>3') + ': ' + f('(2,2)') + '. Si las lecturas mandan, ' + f('(R,W)=(1,3)') + ' lee de una sola réplica pero las escrituras fallan si cae cualquiera: es el precio. Otra opción es aceptar ' + f('(1,2)') + ' y consistencia eventual.'),
        ('En un sistema con relojes vectoriales de 3 procesos, P1 escribe (vector [1,0,0]) y le envía el dato a P2; P2 lo recibe (ese es su primer evento); P3, sin recibir nada, escribe. Da los vectores de los tres eventos y di qué pares son concurrentes.',
         'P1: [1,0,0]. P2 al recibir: ' + f(r'\max([0,0,0],[1,0,0])=[1,0,0]') + ' y suma 1 propio: [1,1,0]. P3: [0,0,1]. P1 → P2 (antes). P3 es concurrente con ambos: [0,0,1] no es ≤ ni ≥ que [1,0,0] ni que [1,1,0].'),
        ('Explica con el teorema chino del resto por qué, con ' + c('h % n') + ', pasar de 10 a 11 nodos mueve el 90,9 % de las llaves.',
         'El par ' + f(r'(h\bmod10,\ h\bmod11)') + ' determina ' + f(r'h\bmod110') + ' (10 y 11 son coprimos). La llave no se mueve si ambos restos son iguales a un ' + f(r'b\in\{0,\dots,9\}') + ': 10 de los 110 restos posibles. Con hash uniforme, se queda el ' + f(r'10/110=1/11') + ' y se mueve el ' + f(r'10/11\approx90{,}9\,\%') + '.'),
    ]),
    check([
        ('¿Qué obliga a elegir el teorema CAP?', 'Durante una partición de red, entre disponibilidad y consistencia linealizable.'),
        ('¿Por qué R + W > N evita lecturas viejas?', 'Porque todo conjunto de lectura comparte al menos una réplica con todo conjunto de escritura.'),
        ('¿Para qué sirven los nodos virtuales en hashing consistente?', 'Para repartir la carga parejo: con un solo punto por nodo los arcos del anillo son muy desiguales.'),
    ]),
])

# ============================================================ problemas tipo control
ec = Lec('controles-escala', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Resuélvelos en papel (con calculadora) antes de abrir la pauta.</p>',
    control('Problema 1: un join con una llave caliente',
        '<p>Hay que unir ' + f(r'2\cdot10^9') + ' clics (50 bytes cada uno) con ' + f(r'5\cdot10^6') + ' usuarios (100 bytes cada uno) en un clúster de 500 mapeadores y 200 reductores.</p>'
        '<ol type="a"><li>Compara los bytes que mueve un join de reducción y uno de mapa (broadcast). ¿Cuál eliges?</li>'
        '<li>El usuario más activo (un robot) genera el 4 % de los clics. ¿Cuánto más tarda el reductor que lo recibe respecto de uno con carga promedio? ¿Qué harías?</li>'
        '<li>Después de arreglar el desbalance, el 10 % del tiempo total es una etapa final que corre en una sola máquina. ¿Cuál es la aceleración máxima que puedes esperar respecto de una máquina, y cuánto se obtiene con 200 reductores?</li></ol>',
        '<ol type="a"><li>Reducción: ' + f(r'2\cdot10^9\cdot50+5\cdot10^6\cdot100=100{,}5') + ' GB. Mapa: ' + f(r'500\cdot5\cdot10^6\cdot100=250') + ' GB copiados (500 MB en la memoria de cada mapeador). Aquí conviene el de reducción: la tabla "chica" no es tan chica frente al número de máquinas. (Una variante es filtrar primero los usuarios que aparecen en los clics, o hacer broadcast solo si la tabla baja de unos cientos de MB en total.)</li>'
        '<li>La carga promedio de un reductor es ' + f(r'1/200=0{,}5\,\%') + ' de los clics; el del robot recibe al menos el 4 %: 8 veces más, y el trabajo termina cuando termina él. Se sala la llave: con 16 sales, cada pedazo tiene 0,25 % y el usuario se replica 16 veces en el lado de usuarios (16 filas, despreciable). O se filtra el robot si no debe contarse.</li>'
        '<li>Amdahl con ' + f('1-p=0{,}1') + ': máximo ' + f('10') + '×. Con 200: ' + f(r'1/(0{,}1+0{,}9/200)\approx9{,}57') + '×. Más máquinas casi no ayudan: hay que paralelizar la etapa final.</li></ol>'),
    control('Problema 2: dimensionar estructuras de flujo',
        '<p>Un servicio recibe ' + f(r'5\cdot10^7') + ' eventos al día.</p>'
        '<ol type="a"><li>Para descartar eventos repetidos se usa un filtro de Bloom con 0,1 % de falsos positivos. ¿Cuántos bits y funciones de hash necesita? ¿Qué significa un falso positivo aquí?</li>'
        '<li>Para encontrar las páginas más visitadas se usa un Count-Min Sketch con error a lo más ' + f(r'10^{-4}N') + ' con probabilidad 99,9 %. Dimensiónalo y calcula su memoria con contadores de 4 bytes.</li>'
        '<li>Para contar usuarios distintos por día con 1 % de error típico se usa HyperLogLog. ¿Cuántos registros? ¿Cómo obtienes los distintos de la semana sin volver a leer los eventos?</li></ol>',
        '<ol type="a"><li>' + f(r'm=-n\ln\varepsilon/(\ln2)^2=5\cdot10^7\cdot6{,}908/0{,}4805\approx7{,}19\cdot10^8') + ' bits ' + f(r'\approx89{,}9') + ' MB, con ' + f(r'k=(m/n)\ln2\approx10') + '. Un falso positivo es un evento nuevo que se descarta como si fuera repetido: se pierde 1 de cada 1.000 eventos nuevos.</li>'
        '<li>' + f(r'w=\lceil e/10^{-4}\rceil=27.183') + ', ' + f(r'd=\lceil\ln1000\rceil=7') + ': ' + f(r'27.183\cdot7\cdot4') + ' bytes ' + f(r'\approx743') + ' KB. El error es a lo más ' + f(r'10^{-4}\cdot5\cdot10^7=5000') + ' visitas, despreciable para las páginas más vistas.</li>'
        '<li>' + f(r'(1{,}04/0{,}01)^2=10.816') + ', redondeado a ' + f(r'2^{14}=16.384') + ' registros (12 KB con 6 bits). Los de la semana: máximo registro a registro de los 7 HyperLogLog diarios (es la unión de los conjuntos). Sumar los conteos diarios contaría dos veces a quien vuelve.</li></ol>'),
    control('Problema 3: un almacén replicado',
        '<p>Una cadena de farmacias analiza ventas con dimensiones fecha (día, mes, año), local (local, comuna, región) y producto (producto, categoría). Los datos se replican en ' + f('N=3') + ' nodos.</p>'
        '<ol type="a"><li>Declara la granularidad de la tabla de hechos y dos medidas aditivas. ¿El margen porcentual es aditivo? ¿Cómo lo calculas por región?</li>'
        '<li>¿Cuántas agrupaciones tiene el cubo completo con las jerarquías? ¿Desde cuál se obtienen por roll-up todas las de nivel mes, región o categoría?</li>'
        '<li>Con ' + f('(R,W)=(1,2)') + ', ¿cuál es la probabilidad de leer un dato viejo justo después de una escritura? ¿Y con ' + f('(2,2)') + '? ¿Qué pierdes con la segunda?</li></ol>',
        '<ol type="a"><li>Una fila por producto en una boleta (línea de venta). Medidas aditivas: unidades, ingreso, costo. El margen porcentual no es aditivo: por región se calcula ' + f(r'(\sum\text{ingreso}-\sum\text{costo})/\sum\text{ingreso}') + ', nunca promediando márgenes de locales.</li>'
        '<li>' + f(r'(3+1)(3+1)(2+1)=48') + '. Desde (mes, región, categoría): agrega más arriba en cada jerarquía (año, todo; todo; todo) sin volver al detalle.</li>'
        '<li>' + f(r'\binom{3-2}{1}/\binom31=1/3') + '. Con ' + f('(2,2)') + ', ' + f('R+W=4>3') + ' y la probabilidad es 0. Se pierde latencia en cada lectura (esperar a dos réplicas) y, si caen dos nodos, ya no se puede leer ni escribir.</li></ol>'),
])

# ============================================================ laboratorio
BASE_LAB = MEZCLA + """rng = np.random.default_rng(7)
n = 300_000
seg = np.sort(rng.beta(5, 3, n) * 24 * 3600)      # segundo del día de cada visita (más de tarde)
usuario = rng.integers(0, 80_000, n)
pagina = rng.zipf(1.2, n) % 2000                   # pocas páginas concentran las visitas
duracion = rng.exponential(40, n).round(1)          # segundos en la página
eventos = pd.DataFrame({'seg': seg, 'usuario': usuario, 'pagina': pagina, 'duracion': duracion})
trozos = [eventos.iloc[i:i + 30_000] for i in range(0, n, 30_000)]   # como si se leyera del disco de a 30.000
"""
lab = Lec('lab-escala', 'Laboratorio: un día de visitas a un sitio web, sin cargarlo entero', 'Agregación por partes, combinadores, desbalance, HyperLogLog, Count-Min y ventanas sobre 300.000 eventos', 'Avanzado', [
    intro_lab('Un sitio de noticias registra cada visita: segundo del día, usuario, página y duración. Te piden un resumen del día: las páginas más vistas y su duración media, cuántos usuarios distintos hubo y la hora punta. '
              'Imagina que son 300 millones de eventos repartidos en muchas máquinas: aquí son 300.000 en 10 trozos, para que veas cada técnica y la compares con la respuesta exacta.',
              'agregación combinable por partes, medir el shuffle con y sin combinador, desbalance y sal, HyperLogLog, Count-Min Sketch para los más frecuentes y ventanas de una hora.',
              'No hay modelo que validar: la validación aquí es comparar cada aproximación con el cálculo exacto, que en la vida real no podrías hacer. Así sabes cuánto confiar en ella.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Paso 1. Recorre los ' + c('trozos') + ' y acumula, por página, la suma de duraciones y el número de visitas (con ' + c('Series.add(..., fill_value=0)') + '). Arma ' + c('resumen') + ' con columnas ' + c('visitas') + ' y ' + c('duracion_media') + ' y guarda las 5 páginas con más visitas. Ningún trozo conoce el total: solo se combinan sumas y conteos.</p>',
             ini="suma, cuenta = pd.Series(dtype=float), pd.Series(dtype=float)\nfor t in trozos:\n    g = t.groupby('pagina')['duracion']\n    ...\nresumen = pd.DataFrame({'visitas': cuenta, 'duracion_media': suma / cuenta})\n",
             sol="suma, cuenta = pd.Series(dtype=float), pd.Series(dtype=float)\nfor t in trozos:\n    g = t.groupby('pagina')['duracion']\n    suma = suma.add(g.sum(), fill_value=0)\n    cuenta = cuenta.add(g.count(), fill_value=0)\nresumen = pd.DataFrame({'visitas': cuenta, 'duracion_media': suma / cuenta})\n",
             fin="resultado = resumen.nlargest(5, 'visitas')", pista='suma = suma.add(g.sum(), fill_value=0) y lo mismo con g.count() para cuenta.'),
        dict(texto='<p>Paso 2. Si cada trozo fuera un mapeador que cuenta visitas por página, ¿cuántos pares (página, conteo) cruzarían la red sin combinador y con combinador? Guarda ' + c('[sin, con, ahorro]') + ', con el ahorro como fracción.</p>',
             ini="sin = ...\ncon = ...\n", sol="sin = n\ncon = sum(t['pagina'].nunique() for t in trozos)\n",
             fin='resultado = [sin, con, 1 - con / sin]', pista='Sin combinador, un par por evento; con combinador, uno por página distinta en cada trozo.', orden=True),
        dict(texto='<p>Paso 3. El conteo se reparte en 8 reductores con ' + c('pagina % 8') + '. Mide el desbalance (máximo / promedio de eventos por reductor), sala la página más visitada con ' + c('rng.integers(0, R, n)') + ' (la sal se sortea ahora, después de los datos) y mide de nuevo. Guarda ' + c('[antes, despues]') + '.</p>',
             ini="R = 8\ncarga = np.bincount(pagina % R, minlength=R)\nantes = carga.max() / carga.mean()\ncaliente = resumen['visitas'].idxmax()\nsal = rng.integers(0, R, n)\nreductor = ...\ncarga2 = np.bincount(reductor, minlength=R)\n",
             sol="R = 8\ncarga = np.bincount(pagina % R, minlength=R)\nantes = carga.max() / carga.mean()\ncaliente = resumen['visitas'].idxmax()\nsal = rng.integers(0, R, n)\nreductor = np.where(pagina == caliente, (pagina + sal) % R, pagina % R)\ncarga2 = np.bincount(reductor, minlength=R)\n",
             fin='resultado = [antes, carga2.max() / carga2.mean()]', pista='np.where(pagina == caliente, (pagina + sal) % R, pagina % R).', orden=True),
        dict(texto='<p>Paso 4. ¿Cuántos usuarios distintos hubo? Con HyperLogLog de ' + f('p=14') + ' (16.384 registros, unos 12 KB) estima el número y compáralo con el exacto. Guarda ' + c('[real, estimacion, error_relativo]') + '. El error típico esperado es ' + f(r'1{,}04/\sqrt{16384}\approx0{,}8\,\%') + '.</p>',
             ini="real = eventos['usuario'].nunique()\np = 14; m = 2**p\nh = (mezcla(usuario) >> np.uint64(32)).astype(np.int64)\nidx, resto = h >> (32 - p), h & ((1 << (32 - p)) - 1)\nrho = (32 - p) - np.frexp(resto.astype(float))[1] + 1\nM = np.zeros(m, dtype=np.int64)\n...\nest = 0.7213 / (1 + 1.079 / m) * m * m / np.sum(2.0 ** -M)\n",
             sol="real = eventos['usuario'].nunique()\np = 14; m = 2**p\nh = (mezcla(usuario) >> np.uint64(32)).astype(np.int64)\nidx, resto = h >> (32 - p), h & ((1 << (32 - p)) - 1)\nrho = (32 - p) - np.frexp(resto.astype(float))[1] + 1\nM = np.zeros(m, dtype=np.int64)\nnp.maximum.at(M, idx, rho)\nest = 0.7213 / (1 + 1.079 / m) * m * m / np.sum(2.0 ** -M)\n",
             fin='resultado = [real, est, est / real - 1]', pista='Falta llenar los registros: np.maximum.at(M, idx, rho).', orden=True, rt=1e-6),
        dict(texto='<p>Paso 5. Las 10 páginas más vistas con un Count-Min Sketch (' + f(r'\varepsilon=0{,}001') + ', ' + f(r'\delta=0{,}01') + ', hashes con su propio generador). Estima la frecuencia de las 2.000 páginas posibles, toma las 10 de mayor estimación y cuenta cuántas coinciden con las 10 verdaderas. Guarda ' + c('[coinciden, error_maximo_top10]') + '.</p>',
             ini="eps, delta = 0.001, 0.01\nw, d = int(np.ceil(np.e / eps)), int(np.ceil(np.log(1 / delta)))\nP = 2_147_483_647\nrh = np.random.default_rng(99)\nA, B = rh.integers(1, P, d), rh.integers(0, P, d)\ndef columnas(x):\n    x = np.asarray(x, dtype=np.int64)\n    return ((A[:, None] * x[None, :] + B[:, None]) % P) % w\ntabla = np.zeros((d, w), dtype=np.int64)\ncol = columnas(pagina)\nfor j in range(d):\n    np.add.at(tabla[j], col[j], 1)\nids = np.arange(2000)\nest_cm = ...\ntop_cm = np.argsort(-est_cm, kind='stable')[:10]\ntop_real = resumen['visitas'].nlargest(10).index.astype(int)\n",
             sol="eps, delta = 0.001, 0.01\nw, d = int(np.ceil(np.e / eps)), int(np.ceil(np.log(1 / delta)))\nP = 2_147_483_647\nrh = np.random.default_rng(99)\nA, B = rh.integers(1, P, d), rh.integers(0, P, d)\ndef columnas(x):\n    x = np.asarray(x, dtype=np.int64)\n    return ((A[:, None] * x[None, :] + B[:, None]) % P) % w\ntabla = np.zeros((d, w), dtype=np.int64)\ncol = columnas(pagina)\nfor j in range(d):\n    np.add.at(tabla[j], col[j], 1)\nids = np.arange(2000)\nest_cm = tabla[np.arange(d)[:, None], columnas(ids)].min(axis=0)\ntop_cm = np.argsort(-est_cm, kind='stable')[:10]\ntop_real = resumen['visitas'].nlargest(10).index.astype(int)\n",
             fin="resultado = [len(set(top_cm) & set(top_real)), int((est_cm[top_real] - resumen['visitas'][top_real]).max())]",
             pista='est_cm = tabla[np.arange(d)[:, None], columnas(ids)].min(axis=0): el mínimo entre filas.', orden=True),
        dict(texto='<p>Paso 6. La hora punta: cuenta las visitas en ventanas fijas de una hora (' + c('seg // 3600') + ') y guarda ' + c('[hora_punta, visitas_en_esa_hora, razon_punta_promedio]') + '. Esa razón dice cuánta capacidad extra necesita el sistema respecto del promedio del día.</p>',
             ini="hora = (seg // 3600).astype(int)\npor_hora = ...\n",
             sol="hora = (seg // 3600).astype(int)\npor_hora = np.bincount(hora, minlength=24)\n",
             fin='resultado = [int(por_hora.argmax()), int(por_hora.max()), por_hora.max() / por_hora.mean()]',
             pista='np.bincount(hora, minlength=24) cuenta visitas por hora.', orden=True),
    ]),
], lab=True, fin='Resumiste un día de visitas con estructuras que caben en pocos KB y combinan entre máquinas: sumas y conteos por partes, un HyperLogLog que se equivoca menos de 1 % '
               'y un Count-Min que encuentra las páginas más vistas. En un clúster real, cada trozo sería una máquina y el código casi no cambiaría.')

S.lecciones += [e1, e2, e3, e4, e5, e6, e7, e8, ec, lab]
S.subtitulo = 'MapReduce, Spark, formatos columnares, almacenes OLAP, algoritmos de flujo y sistemas distribuidos'
SECCION = S.ordenar()
