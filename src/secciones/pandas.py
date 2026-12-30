"""pandas: el curso antiguo más lecciones avanzadas (rendimiento, tipos y memoria, uniones complejas, MultiIndex,
ventanas temporales), problemas tipo control y un laboratorio guiado."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('pandas')

EST = "df = pd.read_csv('estudiantes.csv')\n"
PED = "ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\n"
TIENDA = """ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])
det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv')
lineas = (det.merge(prod.rename(columns={'id': 'producto_id'}), on='producto_id', validate='many_to_one')
             .merge(ped.rename(columns={'id': 'pedido_id'}), on='pedido_id', validate='many_to_one'))
lineas['monto'] = lineas['cantidad'] * lineas['precio']
"""

# ============================================================ 1. Rendimiento
rend = Lec('rendimiento', 'Rendimiento: vectorizar en vez de recorrer', 'Por qué un ciclo de Python es lento, np.select, cumsum para marcar grupos y cómo no crecer tablas en un ciclo', 'Avanzado', [
    ideas('En pandas cada operación sobre una columna entera corre en código compilado (C), elemento a elemento en nanosegundos. Un ciclo de Python, o un <code>apply</code> fila a fila, paga en cada elemento el costo del intérprete: microsegundos.',
          'La regla: expresa el cálculo como operaciones sobre columnas completas (<b>vectorizar</b>): aritmética, comparaciones, <code>np.where</code>/<code>np.select</code>, <code>groupby</code> con funciones incorporadas, <code>shift</code>, <code>cumsum</code>.',
          'Lo que más se paga no es un ciclo lento sino uno <b>cuadrático</b>: agregar filas a una tabla dentro de un ciclo copia todo lo anterior en cada vuelta.'),
    formula('Un modelo simple del tiempo', r'T_{\text{ciclo}}(n) \approx n\,t_{py}, \qquad T_{\text{vec}}(n) \approx t_0 + n\,t_c, \qquad \frac{T_{\text{ciclo}}}{T_{\text{vec}}} \xrightarrow[n\to\infty]{} \frac{t_{py}}{t_c}',
            f('t_{py}') + ': costo por elemento en Python (del orden de 0,1 a 1 μs); ' + f('t_c') + ': en código compilado (del orden de 1 ns); ' + f('t_0') + ': costo fijo de llamar a la operación. Con tablas grandes la razón suele ser de 50 a 500 veces.')
    + deriv('El costo de crecer una tabla dentro de un ciclo', '<p>Si en cada vuelta haces <code>df = pd.concat([df, bloque])</code> con bloques de ' + f('m') + ' filas, la vuelta ' + f('i') + ' copia las ' + f('(i-1)m') + ' filas acumuladas más el bloque nuevo: ' + f('im') + ' filas. Tras ' + f('k') + ' vueltas:</p>'
        + F(r'\sum_{i=1}^{k} i\,m = m\,\frac{k(k+1)}{2} = \Theta(k^2 m),')
        + '<p>contra ' + f('km') + ' filas copiadas si guardas los bloques en una lista y haces un solo <code>pd.concat(lista)</code> al final. Con ' + f('k=1000') + ' bloques es unas 500 veces más trabajo. Lo mismo pasa con <code>df.loc[len(df)] = fila</code>.</p>')
    + tabla(['en vez de', 'usa', 'por qué'], [
        [c("df.apply(lambda r: ..., axis=1)"), 'aritmética de columnas, ' + c('np.where') + ', ' + c('np.select'), 'apply por filas es un ciclo de Python disfrazado'],
        [c("for g, d in df.groupby(...): ..."), c("groupby(...).agg('sum')") + ', ' + c('transform'), 'las funciones incorporadas están compiladas'],
        [c("g.apply(lambda d: d['x'].sum() / d['y'].sum())"), 'dos sumas con ' + c('agg') + ' y una división', 'cociente de sumas, sin función de Python por grupo'],
        ['un ciclo que mira la fila anterior', c('shift') + ', ' + c('diff') + ', ' + c('cumsum'), 'son funciones de ventana vectorizadas'],
        [c('df = pd.concat([df, nuevo])') + ' en un ciclo', 'lista de bloques y un ' + c('pd.concat') + ' al final', 'evita el costo cuadrático']])
    + receta('El truco de cumsum para marcar grupos consecutivos', ['Ordena por entidad y tiempo.', 'Crea una columna booleana que vale <code>True</code> donde <b>empieza</b> un grupo nuevo (primera fila de la entidad, o un salto mayor que un umbral).',
        'Su <code>cumsum()</code> asigna un número distinto a cada grupo: cada <code>True</code> suma 1 y las filas siguientes heredan el número.', 'Con ese número agrupas como quieras (duración, tamaño, monto de cada racha o sesión).'])
    + ojo('Antes de optimizar, <b>mide</b>: <code>%timeit</code> en un cuaderno, o <code>time.perf_counter()</code>. Muchas veces el cuello de botella es leer el archivo, no el cálculo.')
    + ojo('<code>np.where</code> anidado se vuelve ilegible con más de dos casos. <code>np.select(condiciones, valores, default)</code> evalúa las condiciones en orden: la primera que se cumple gana, como un <code>CASE WHEN</code>.'),
    demo(EST + """import time
t0 = time.perf_counter()
a = df.apply(lambda r: r['nem'] * 0.5 + r['paes_lec'] * 0.5, axis=1)
t1 = time.perf_counter()
b = df['nem'] * 0.5 + df['paes_lec'] * 0.5
t2 = time.perf_counter()
print(f'apply por filas: {1000 * (t1 - t0):.1f} ms   vectorizado: {1000 * (t2 - t1):.2f} ms   iguales: {np.allclose(a, b)}')""",
         'Compara un apply por filas con la misma cuenta vectorizada. En tu navegador las diferencias se notan aún más.'),
    Ej('<p>Clasifica cada estudiante según <code>paes_mat</code>: <code>\'alto\'</code> si es 700 o más, <code>\'medio\'</code> si está entre 500 y 699, <code>\'bajo\'</code> si es menos de 500 y <code>\'sin dato\'</code> si falta. '
       'Hazlo con <code>np.select</code> (sin <code>apply</code>) y guarda los conteos de cada tramo con <code>value_counts()</code>.</p>',
       EST + "tramo = np.select(..., ..., default=...)\nresultado = pd.Series(tramo).value_counts()",
       EST + "tramo = np.select([df['paes_mat'] >= 700, df['paes_mat'] >= 500, df['paes_mat'] < 500],\n                  ['alto', 'medio', 'bajo'], default='sin dato')\nresultado = pd.Series(tramo).value_counts()",
       "np.select([df['paes_mat'] >= 700, df['paes_mat'] >= 500, df['paes_mat'] < 500], ['alto', 'medio', 'bajo'], default='sin dato'). Un NaN no cumple ninguna comparación, así que cae en el default."),
    Ej('<p><b>Rachas de compra.</b> Para cada cliente, ordena sus pedidos (de cualquier estado) por fecha. Una racha nueva empieza en su primer pedido o cuando pasan <b>más de 60 días</b> desde el pedido anterior. '
       'Sin ciclos: usa <code>groupby(...).diff()</code> y la receta de <code>cumsum</code>. Guarda <code>[total_de_rachas, maximo_de_rachas_de_un_cliente]</code>.</p>',
       PED + """ped = ped.sort_values(['cliente_id', 'fecha'])
dias = ped.groupby('cliente_id')['fecha'].diff().dt.days
nueva = ...
ped['racha'] = nueva.groupby(ped['cliente_id']).cumsum()
por_cliente = ped.groupby('cliente_id')['racha'].max()
resultado = [int(por_cliente.sum()), int(por_cliente.max())]""",
       PED + """ped = ped.sort_values(['cliente_id', 'fecha'])
dias = ped.groupby('cliente_id')['fecha'].diff().dt.days
nueva = dias.isna() | (dias > 60)
ped['racha'] = nueva.groupby(ped['cliente_id']).cumsum()
por_cliente = ped.groupby('cliente_id')['racha'].max()
resultado = [int(por_cliente.sum()), int(por_cliente.max())]""",
       'nueva = dias.isna() | (dias > 60): el primer pedido de cada cliente tiene diff NaN.', orden=True),
    Ej('<p>Para cada pedido no cancelado, calcula qué fracción del gasto total de su cliente representa (' + c('monto / total del cliente') + '), <b>sin</b> agrupar en un ciclo ni unir de vuelta: con <code>transform</code>. '
       'Guarda la fracción promedio entre los pedidos de clientes con al menos 5 pedidos válidos.</p>',
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
por_pedido = v.groupby(['pedido_id', 'cliente_id'], as_index=False)['monto'].sum()
por_pedido['fraccion'] = ...
por_pedido['n'] = por_pedido.groupby('cliente_id')['pedido_id'].transform('size')
resultado = por_pedido.loc[por_pedido['n'] >= 5, 'fraccion'].mean()""",
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
por_pedido = v.groupby(['pedido_id', 'cliente_id'], as_index=False)['monto'].sum()
por_pedido['fraccion'] = por_pedido['monto'] / por_pedido.groupby('cliente_id')['monto'].transform('sum')
por_pedido['n'] = por_pedido.groupby('cliente_id')['pedido_id'].transform('size')
resultado = por_pedido.loc[por_pedido['n'] >= 5, 'fraccion'].mean()""",
       "por_pedido['monto'] / por_pedido.groupby('cliente_id')['monto'].transform('sum')"),
    propuestos([
        ('Un ciclo de Python procesa una fila en 2 μs y la versión vectorizada tiene un costo fijo de 50 μs más 5 ns por fila. ¿Desde cuántas filas conviene vectorizar? ¿Cuánto tarda cada una con 10 millones de filas?',
         'Conviene cuando ' + f(r'n\cdot 2 > 50 + 0{,}005n') + ', o sea ' + f(r'n > 50/1{,}995\approx 25') + ' filas. Con ' + f('10^7') + ': ciclo 20 s; vectorizado ' + f(r'50\,\mu s + 0{,}05\,s\approx 0{,}05') + ' s, unas 400 veces más rápido.'),
        ('Un script lee 365 archivos diarios de 10.000 filas y hace <code>df = pd.concat([df, nuevo])</code> en cada vuelta. ¿Cuántas filas copia en total? ¿Y con una lista y un solo concat?',
         f(r'10^4\cdot\frac{365\cdot 366}{2}\approx 6{,}7\cdot10^8') + ' filas contra ' + f(r'3{,}65\cdot 10^6') + ': unas 183 veces más.'),
        ('Explica qué hace <code>(s != s.shift()).cumsum()</code> sobre una serie de estados como <code>A A B B B A</code> y para qué sirve.',
         'Marca <code>True</code> donde el valor cambia respecto del anterior (la primera fila también, porque compara contra NaN), y el cumsum numera los tramos consecutivos: 1 1 2 2 2 3. Sirve para medir duraciones de estados seguidos (rachas, sesiones, períodos sin stock).'),
    ]),
    check([
        ('¿Por qué <code>apply(axis=1)</code> es lento?', 'Porque llama a una función de Python por cada fila: paga el costo del intérprete n veces.'),
        ('¿Qué tiene de malo concatenar dentro de un ciclo?', 'Que cada vuelta copia todo lo acumulado: el costo total crece con el cuadrado del número de vueltas.'),
        ('¿Cómo numeras grupos de filas consecutivas sin un ciclo?', 'Marcando con True el inicio de cada grupo y haciendo cumsum (dentro de cada entidad si hace falta).'),
    ]),
])

# ============================================================ 2. Tipos y memoria
mem = Lec('memoria', 'Tipos de datos y memoria', 'object contra category, enteros chicos, faltantes en enteros y las trampas de float', 'Avanzado', [
    ideas('Una columna de texto (<code>object</code>) guarda un puntero de 8 bytes por fila a un objeto de Python aparte. Si el texto se repite mucho (región, comuna, estado), <code>category</code> guarda cada valor una sola vez y un código entero por fila.',
          'Los enteros chicos caben en <code>int8</code> (−128 a 127) o <code>int16</code> (hasta 32.767): un octavo o un cuarto de <code>int64</code>.',
          'Un solo faltante convierte una columna de enteros en <code>float64</code>. Los tipos <b>anulables</b> (<code>Int64</code>, <code>boolean</code>, <code>string</code>) guardan el faltante sin cambiar de tipo.'),
    formula('Memoria aproximada de una columna de texto', r'M_{\text{object}} \approx n\,(8 + \bar s), \qquad M_{\text{category}} \approx n\,b + K\,(8 + \bar s), \qquad \frac{M_{\text{category}}}{M_{\text{object}}} \approx \frac{b}{8+\bar s} + \frac{K}{n}',
            f('n') + ': filas; ' + f(r'\bar s') + ': bytes de cada objeto de texto (en CPython, unos 40 bytes fijos más el largo); ' + f('K') + ': valores distintos; ' + f('b') + ': bytes del código (1 si ' + f(r'K\le 127') + ', 2 hasta 32.767).')
    + deriv('Cuándo conviene category', '<p>De la razón anterior, ' + f('category') + ' ahorra si ' + f(r'\frac{b}{8+\bar s} + \frac{K}{n} < 1') + '. El primer término es chico (con textos cortos, ' + f(r'1/50') + '), así que lo que manda es ' + f('K/n') + ': '
        'conviene cuando hay <b>muchas filas por valor distinto</b>. Con ' + f(r'n=3000') + ' estudiantes, ' + f('K=11') + ' regiones y textos de unos 50 bytes, la razón es ' + f(r'1/58 + 11/3000\approx 0{,}02') + ': se ahorra cerca de un 98 %. Con una columna de correos (un valor por fila, ' + f('K=n') + '), la razón supera 1: empeora.</p>'
        '<p>Además del espacio, las operaciones (<code>groupby</code>, comparaciones, <code>value_counts</code>) trabajan sobre los códigos enteros y son más rápidas.</p>')
    + tabla(['tipo', 'bytes por valor', 'rango o precisión', 'faltante'], [
        [c('int8') + ' / ' + c('int16') + ' / ' + c('int32') + ' / ' + c('int64'), '1 / 2 / 4 / 8', f(r'\pm 2^{7}, 2^{15}, 2^{31}, 2^{63}'), 'no admite (pasa a float64)'],
        [c('Int8') + ' … ' + c('Int64') + ' (anulables)', 'igual + 1 byte de máscara', 'el mismo', c('pd.NA')],
        [c('float32'), '4', 'unos 7 dígitos significativos', c('NaN')],
        [c('float64'), '8', 'unos 16 dígitos; enteros exactos hasta ' + f('2^{53}'), c('NaN')],
        [c('category'), 'código de 1 a 4 + los valores una vez', 'conjunto fijo de valores', c('NaN') + ' (código −1)'],
        [c('bool') + ' / ' + c('boolean'), '1 / 2 (con su máscara)', 'verdadero o falso', 'no admite / ' + c('pd.NA')]])
    + ojo('<b>Identificadores que se vuelven decimales.</b> Si una columna de ids tiene un faltante, pandas la lee como <code>float64</code>: el cliente 82 pasa a ser <code>82.0</code>. Al convertirlo a texto para unir con otra tabla, <code>\'82.0\'</code> no calza con <code>\'82\'</code> y el join pierde filas sin avisar.')
    + ojo('<b>float32 y plata.</b> <code>float32</code> solo representa exactos los enteros hasta ' + f(r'2^{24}=16.777.216') + ': sobre esa cifra, un monto impar como 20.000.001 pesos se guarda como 20.000.000. Para montos usa enteros (pesos) o <code>float64</code>.')
    + ojo('Una <code>category</code> recuerda <b>todas</b> sus categorías, aunque filtres la tabla. Un <code>groupby</code> sobre ella puede devolver grupos vacíos; usa <code>observed=True</code> para ver solo los presentes.'),
    demo("""cli = pd.read_csv('clientes.csv')
antes = cli.memory_usage(deep=True)
cli2 = cli.astype({'region': 'category', 'comuna': 'category'})
despues = cli2.memory_usage(deep=True)
print(pd.DataFrame({'antes (bytes)': antes, 'después (bytes)': despues}))
print('valores distintos:', cli['region'].nunique(), 'regiones,', cli['comuna'].nunique(), 'comunas, en', len(cli), 'filas')""",
         'Memoria real de cada columna antes y después de pasar región y comuna a category. Prueba también con email (un valor por fila).'),
    Ej('<p>Pasa <code>region</code> y <code>comuna</code> de <code>clientes.csv</code> a <code>category</code>. Guarda <code>[categorías de region, categorías de comuna, bytes por código de comuna]</code>; '
       'el último es <code>.cat.codes.dtype.itemsize</code>. Con la fórmula, ¿qué fracción de la memoria original esperas para <code>region</code>?</p>',
       """cli = pd.read_csv('clientes.csv')
cli['region'] = ...
cli['comuna'] = ...
resultado = [len(cli['region'].cat.categories), len(cli['comuna'].cat.categories), cli['comuna'].cat.codes.dtype.itemsize]""",
       """cli = pd.read_csv('clientes.csv')
cli['region'] = cli['region'].astype('category')
cli['comuna'] = cli['comuna'].astype('category')
resultado = [len(cli['region'].cat.categories), len(cli['comuna'].cat.categories), cli['comuna'].cat.codes.dtype.itemsize]""",
       ".astype('category'). Con menos de 128 categorías, el código es int8 (1 byte).", orden=True),
    Ej('<p>Reduce los enteros de <code>estudiantes.csv</code>: aplica <code>pd.to_numeric(..., downcast=\'integer\')</code> a <code>quintil</code>, <code>preu</code>, <code>postula</code> y <code>nem</code>, y guarda la lista de los nombres de sus tipos nuevos (<code>str(dtype)</code>), en ese orden. '
       'Luego intenta lo mismo con <code>paes_mat</code>: ¿por qué no baja a entero?</p>',
       EST + "cols = ['quintil', 'preu', 'postula', 'nem']\ntipos = []\nfor col in cols:\n    ...\nresultado = tipos",
       EST + "cols = ['quintil', 'preu', 'postula', 'nem']\ntipos = []\nfor col in cols:\n    tipos.append(str(pd.to_numeric(df[col], downcast='integer').dtype))\nresultado = tipos",
       "tipos.append(str(pd.to_numeric(df[col], downcast='integer').dtype)). paes_mat tiene faltantes, así que es float.", orden=True),
    Ej('<p><b>La trampa de los ids decimales.</b> Un sistema exportó los reclamos con <code>cliente_id</code> que a veces falta, así que llega como <code>float64</code>. Hay que unirlo con un archivo donde la clave es <b>texto</b>. '
       'Arregla la conversión con el tipo anulable <code>Int64</code> antes de pasar a texto y guarda <code>[calces_con_el_error, calces_bien]</code> (filas de <code>reclamos</code> que encuentran su cliente).</p>',
       """reclamos = pd.DataFrame({'cliente_id': [82, 15, np.nan, 203, 7, np.nan, 138]})   # float64 por los NaN
cli = pd.read_csv('clientes.csv')
cli['clave'] = cli['id'].astype(str)
mal = reclamos.assign(clave=reclamos['cliente_id'].astype(str)).merge(cli[['clave']], on='clave')
bien = reclamos.assign(clave=...).merge(cli[['clave']], on='clave')
resultado = [len(mal), len(bien)]""",
       """reclamos = pd.DataFrame({'cliente_id': [82, 15, np.nan, 203, 7, np.nan, 138]})   # float64 por los NaN
cli = pd.read_csv('clientes.csv')
cli['clave'] = cli['id'].astype(str)
mal = reclamos.assign(clave=reclamos['cliente_id'].astype(str)).merge(cli[['clave']], on='clave')
bien = reclamos.assign(clave=reclamos['cliente_id'].astype('Int64').astype(str)).merge(cli[['clave']], on='clave')
resultado = [len(mal), len(bien)]""",
       "reclamos['cliente_id'].astype('Int64').astype(str): el faltante queda como '<NA>', que no calza con nadie, y 82.0 pasa a '82'.", orden=True),
    propuestos([
        ('Una tabla tiene 50 millones de filas con una columna <code>comuna</code> (346 valores, textos de 10 letras en promedio, unos 50 bytes por objeto). Estima la memoria como <code>object</code> y como <code>category</code>.',
         'object: ' + f(r'5\cdot10^7\cdot(8+50)\approx 2{,}9') + ' GB (el texto se repite como objetos distintos al leer desde CSV). category: 346 categorías necesitan ' + f('int16') + ' (2 bytes): ' + f(r'5\cdot10^7\cdot 2 = 100') + ' MB más ' + f(r'346\cdot 58\approx 20') + ' KB. Unas 29 veces menos.'),
        ('¿Qué valor guarda <code>np.float32(16_777_217)</code>? ¿Por qué? ¿Desde qué entero deja de ser exacto <code>float64</code>?',
         '16.777.216: float32 tiene 24 bits de mantisa, así que entre ' + f('2^{24}') + ' y ' + f('2^{25}') + ' solo representa los pares. float64 tiene 53 bits: deja de ser exacto en ' + f(r'2^{53}+1\approx 9\cdot10^{15}') + '. Por eso los ids muy largos (como los de redes sociales) se guardan como texto.'),
        ('Una columna <code>category</code> con categorías <code>[\'Básico\', \'Medio\', \'Alto\']</code> se ordena alfabéticamente al hacer <code>sort_values</code>. ¿Cómo haces que respete el orden lógico y que <code>&gt; \'Medio\'</code> funcione?',
         "Con una categoría ordenada: <code>pd.Categorical(x, categories=['Básico', 'Medio', 'Alto'], ordered=True)</code> o <code>pd.CategoricalDtype(..., ordered=True)</code>. Entonces el orden y las comparaciones siguen la lista dada."),
    ]),
    check([
        ('¿Cuándo conviene category?', 'Cuando hay muchas filas por valor distinto (pocas categorías, muchas filas).'),
        ('¿Por qué una columna de enteros con un faltante se vuelve float64?', 'Porque int64 no tiene forma de representar NaN; el tipo anulable Int64 sí (pd.NA).'),
        ('¿Por qué no usar float32 para montos grandes?', 'Porque solo es exacto hasta unos 16,7 millones y tiene unos 7 dígitos significativos.'),
    ]),
])

# ============================================================ 3. Uniones complejas
PRECIOS = """# historia de precios: Electrónica subió 10 % el 2025-07-01 y Libros bajó 5 % el 2026-01-01
prod = pd.read_csv('productos.csv').rename(columns={'id': 'producto_id'})
base = prod.assign(desde=pd.Timestamp('2024-01-01'))
p1 = prod[prod['categoria'] == 'Electrónica'].assign(precio=lambda d: (d['precio'] * 1.10).round(), desde=pd.Timestamp('2025-07-01'))
p2 = prod[prod['categoria'] == 'Libros'].assign(precio=lambda d: (d['precio'] * 0.95).round(), desde=pd.Timestamp('2026-01-01'))
historia = pd.concat([base, p1, p2])[['producto_id', 'desde', 'precio']]
historia['desde'] = historia['desde'].astype('datetime64[ns]')   # mismo tipo que las fechas de pedidos
ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])
det = pd.read_csv('detalle.csv')
lineas = det.merge(ped.rename(columns={'id': 'pedido_id'}), on='pedido_id', validate='many_to_one')
lineas = lineas[lineas['estado'] != 'cancelado']
"""
uni = Lec('uniones', 'Uniones complejas: explosiones, anti-uniones, uniones por tiempo y validación', 'Cuántas filas salen de un merge, semi y anti-joins, merge_asof y validate como prueba automática', 'Avanzado', [
    ideas('El número de filas de un <code>merge</code> se puede <b>predecir</b>: por cada clave, multiplica cuántas veces aparece a cada lado. Si la clave se repite en las dos tablas, el resultado explota.',
          'Además de unir, se puede <b>filtrar</b> con otra tabla: semi-unión (los que tienen pareja) y anti-unión (los que no). En pandas se hacen con <code>isin</code> o con <code>indicator=True</code>.',
          'Cuando la clave es una fecha y quieres "el valor vigente en ese momento", la unión no es por igualdad: es <code>pd.merge_asof</code>, que busca el último registro anterior.'),
    '<p>La <a href="#merge">lección de merge</a> presentó <code>how</code>, <code>validate</code> e <code>indicator</code>. Aquí vamos a lo que falla en proyectos reales.</p>'
    + formula('Filas de una unión interna', r'|A \bowtie_k B| = \sum_{v} n_A(v)\, n_B(v)',
              f('n_A(v)') + ' y ' + f('n_B(v)') + ': veces que la clave vale ' + f('v') + ' en cada tabla. En una unión izquierda, las claves de ' + f('A') + ' sin pareja aportan ' + f('n_A(v)') + ' filas cada una.')
    + deriv('Cuándo una unión conserva el número de filas', '<p>Si la clave es única en ' + f('B') + ' (' + f(r'n_B(v)\le 1') + ' para todo ' + f('v') + ') y todas las claves de ' + f('A') + ' están en ' + f('B') + ', entonces ' + f(r'\sum_v n_A(v)n_B(v) = \sum_v n_A(v) = |A|') + '. '
        'Esa es exactamente la condición que revisa <code>validate=\'many_to_one\'</code> (la primera parte) y la que te dice <code>indicator</code> (la segunda). Si en cambio una clave se repite ' + f('r') + ' veces por error en ' + f('B') + ', sus filas de ' + f('A') + ' se multiplican por ' + f('r') + ' y las sumas quedan infladas.</p>'
        '<p>En una autounión por una columna con ' + f('K') + ' valores repartidos en ' + f('n') + ' filas, ' + f(r'\sum_v n(v)^2 \ge n^2/K') + ' (por Cauchy–Schwarz, con igualdad si todos los valores son igual de frecuentes): unir 2.823 líneas de pedido consigo mismas por producto (36 productos) da al menos 221.000 filas.</p>')
    + tabla(['quiero', 'en pandas', 'en SQL'], [
        ['filas de A con pareja en B (sin traer columnas de B)', c("A[A['k'].isin(B['k'])]"), c('WHERE k IN (SELECT k FROM B)')],
        ['filas de A sin pareja en B', c("A[~A['k'].isin(B['k'])]") + ' o ' + c("indicator=True") + ' y ' + c("_merge == 'left_only'"), c('LEFT JOIN ... WHERE b.k IS NULL')],
        ['el último valor de B anterior a la fecha de A', c("pd.merge_asof(A, B, on='fecha', by='k')"), 'una ventana o una subconsulta correlacionada'],
        ['asegurar que la clave de B es única', c("validate='many_to_one'"), 'una restricción UNIQUE']])
    + ojo('<code>merge_asof</code> exige que las dos tablas estén <b>ordenadas</b> por la columna de tiempo (<code>on</code>), no por la de grupo (<code>by</code>). Si no, lanza un error. Y por defecto busca hacia atrás (<code>direction=\'backward\'</code>): el valor vigente, no el siguiente.')
    + ojo('Unir con <code>validate</code> es una <b>prueba automática</b> que cuesta una línea. Si mañana alguien carga la tabla de productos dos veces, tu informe se cae con un error claro en vez de mostrar ventas duplicadas.'),
    demo("""precios = pd.DataFrame({'producto': ['A', 'A', 'B'], 'desde': pd.to_datetime(['2025-01-01', '2025-06-01', '2025-01-01']), 'precio': [100, 120, 50]})
ventas = pd.DataFrame({'producto': ['A', 'A', 'B', 'A'], 'fecha': pd.to_datetime(['2025-03-10', '2025-06-01', '2025-07-04', '2025-12-24'])})
print(pd.merge_asof(ventas.sort_values('fecha'), precios.sort_values('desde'), left_on='fecha', right_on='desde', by='producto'))
# compáralo con un merge normal: cada venta de A calza con los dos precios
print(ventas.merge(precios, on='producto'))""", 'merge_asof toma, para cada venta, el último precio vigente de su producto; el merge por igualdad duplica las ventas de A.'),
    Ej('<p><b>Predice la explosión.</b> Calcula cuántas filas tendría unir <code>detalle</code> consigo mismo por <code>producto_id</code> usando solo <code>value_counts</code> y la fórmula, y compruébalo haciendo el merge. Guarda <code>[predicho, real]</code>.</p>',
       "det = pd.read_csv('detalle.csv')\nn = det['producto_id'].value_counts()\npredicho = ...\nreal = len(det.merge(det, on='producto_id'))\nresultado = [predicho, real]",
       "det = pd.read_csv('detalle.csv')\nn = det['producto_id'].value_counts()\npredicho = int((n ** 2).sum())\nreal = len(det.merge(det, on='producto_id'))\nresultado = [predicho, real]",
       'Cada producto que aparece n veces aporta n × n filas: (n ** 2).sum().', orden=True),
    Ej('<p><b>Anti-unión.</b> ¿Cuántos clientes no tienen <b>ningún pedido válido</b> (no cancelado)? Ojo: un cliente con solo pedidos cancelados también cuenta. Hazlo con <code>indicator=True</code> y guarda el número.</p>',
       """cli = pd.read_csv('clientes.csv')
ped = pd.read_csv('pedidos.csv')
validos = ped.loc[ped['estado'] != 'cancelado', ['cliente_id']].drop_duplicates()
m = cli.merge(validos, left_on='id', right_on='cliente_id', how='left', indicator=True)
resultado = ...""",
       """cli = pd.read_csv('clientes.csv')
ped = pd.read_csv('pedidos.csv')
validos = ped.loc[ped['estado'] != 'cancelado', ['cliente_id']].drop_duplicates()
m = cli.merge(validos, left_on='id', right_on='cliente_id', how='left', indicator=True)
resultado = int((m['_merge'] == 'left_only').sum())""",
       "(m['_merge'] == 'left_only').sum(). El drop_duplicates evita que un cliente con varios pedidos se repita."),
    Ej('<p><b>Precio vigente.</b> La tabla <code>historia</code> tiene los cambios de precio. Calcula el ingreso de las líneas no canceladas usando el precio <b>vigente el día del pedido</b> con <code>pd.merge_asof</code> (por <code>producto_id</code>), y compáralo con usar siempre el precio de la primera versión. '
       'Guarda <code>[ingreso_vigente, ingreso_precio_inicial]</code>.</p>',
       PRECIOS + """v = pd.merge_asof(..., ..., left_on='fecha', right_on='desde', by='producto_id')
ingreso_vigente = (v['cantidad'] * v['precio']).sum()
ini = lineas.merge(base[['producto_id', 'precio']], on='producto_id', validate='many_to_one')
resultado = [ingreso_vigente, (ini['cantidad'] * ini['precio']).sum()]""",
       PRECIOS + """v = pd.merge_asof(lineas.sort_values('fecha'), historia.sort_values('desde'), left_on='fecha', right_on='desde', by='producto_id')
ingreso_vigente = (v['cantidad'] * v['precio']).sum()
ini = lineas.merge(base[['producto_id', 'precio']], on='producto_id', validate='many_to_one')
resultado = [ingreso_vigente, (ini['cantidad'] * ini['precio']).sum()]""",
       "pd.merge_asof(lineas.sort_values('fecha'), historia.sort_values('desde'), left_on='fecha', right_on='desde', by='producto_id'). Ordena por la columna de tiempo.", orden=True),
    Ej('<p><b>Validar atrapa el error.</b> Alguien cargó dos veces el producto 12 en la tabla de productos. Haz el merge de <code>detalle</code> con <code>validate=\'many_to_one\'</code> dentro de un <code>try</code> y guarda '
       '<code>[nombre de la excepción, filas que salen si no validas, filas de detalle]</code>.</p>',
       """det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv').rename(columns={'id': 'producto_id'})
prod_mal = pd.concat([prod, prod[prod['producto_id'] == 12]])
try:
    det.merge(prod_mal, on='producto_id', validate=...)
    error = 'ninguna'
except Exception as e:
    error = type(e).__name__
sin_validar = len(det.merge(prod_mal, on='producto_id'))
resultado = [error, sin_validar, len(det)]""",
       """det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv').rename(columns={'id': 'producto_id'})
prod_mal = pd.concat([prod, prod[prod['producto_id'] == 12]])
try:
    det.merge(prod_mal, on='producto_id', validate='many_to_one')
    error = 'ninguna'
except Exception as e:
    error = type(e).__name__
sin_validar = len(det.merge(prod_mal, on='producto_id'))
resultado = [error, sin_validar, len(det)]""",
       "validate='many_to_one'. La excepción es pandas.errors.MergeError.", orden=True),
    propuestos([
        ('La tabla A tiene claves (1, 1, 2, 3, 3, 3) y B tiene (1, 2, 2, 4). ¿Cuántas filas salen de un inner, un left y un outer merge?',
         'Inner: ' + f(r'2\cdot1 + 1\cdot2 + 3\cdot0 = 4') + '. Left: las 4 más las 3 filas de la clave 3 sin pareja: 7. Outer: 7 más la clave 4 de B: 8.'),
        ('Tienes lecturas de un sensor cada 10 minutos y alarmas en instantes irregulares. Quieres, para cada alarma, la última lectura <b>anterior</b> que tenga a lo más 15 minutos de antigüedad. ¿Qué argumentos de <code>merge_asof</code> usas?',
         "<code>pd.merge_asof(alarmas.sort_values('t'), lecturas.sort_values('t'), on='t', by='sensor', direction='backward', tolerance=pd.Timedelta('15min'))</code>; si quieres excluir una lectura en el mismo instante, <code>allow_exact_matches=False</code>."),
        ('¿Por qué <code>A.merge(B, how=\'left\')</code> puede tener <b>más</b> filas que A? Da dos pruebas automáticas para un pipeline.',
         'Porque una clave de A puede calzar con varias filas de B. Pruebas: <code>validate=\'many_to_one\'</code> en el merge, y <code>assert len(resultado) == len(A)</code> después; además, comparar una suma de control (por ejemplo, el monto total) antes y después.'),
    ]),
    check([
        ('¿Cómo predices el número de filas de un inner merge?', 'Sumando, para cada clave, el producto de sus frecuencias en las dos tablas.'),
        ('¿Qué diferencia hay entre una semi-unión y una unión interna?', 'La semi-unión solo filtra A (no trae columnas de B ni duplica filas); la interna puede duplicar si la clave se repite en B.'),
        ('¿Qué requisito tiene merge_asof?', 'Que ambas tablas estén ordenadas por la columna de tiempo; busca el último valor anterior (o el siguiente, según direction).'),
    ]),
])

# ============================================================ 4. MultiIndex
VREG = TIENDA + """cli = pd.read_csv('clientes.csv').rename(columns={'id': 'cliente_id'})
v = lineas[lineas['estado'] != 'cancelado'].merge(cli[['cliente_id', 'region']], on='cliente_id', validate='many_to_one')
"""
multi = Lec('multiindex', 'Datos jerárquicos con MultiIndex', 'Índices de varios niveles, stack y unstack, xs, participaciones dentro de grupos y grillas completas', 'Avanzado', [
    ideas('Un <code>groupby</code> por varias columnas devuelve una Serie con un índice de varios niveles (<b>MultiIndex</b>): cada fila se identifica por una tupla, como (región, categoría).',
          '<code>unstack</code> pasa un nivel del índice a columnas (de largo a ancho); <code>stack</code> hace lo contrario. <code>xs</code> y <code>loc</code> con tuplas seleccionan dentro de un nivel.',
          'Las combinaciones que no ocurrieron <b>no aparecen</b>. Para una grilla completa se reindexa con <code>MultiIndex.from_product</code>, el equivalente del calendario en SQL.'),
    pre("""s = v.groupby(['region', 'categoria'])['monto'].sum()   # Series con MultiIndex
s.loc['Biobío']                      # todas las categorías de Biobío
s.loc[('Biobío', 'Libros')]          # una celda
s.xs('Libros', level='categoria')    # Libros en todas las regiones
s.unstack('categoria')               # regiones en filas, categorías en columnas
s.groupby(level='region').sum()      # total por región, sin volver a las filas""")
    + formula('Participación dentro de un grupo', r'p_{ij} = \frac{x_{ij}}{\sum_{j\prime} x_{ij\prime}}, \qquad \sum_j p_{ij} = 1 \ \text{para cada } i',
              'En pandas: ' + c("s / s.groupby(level='region').transform('sum')") + '. El denominador se alinea solo con el índice.')
    + deriv('Participaciones de dos niveles y el cambio de mezcla', '<p>El ingreso total de una región cambia por dos razones: cuánto vende de cada categoría y cuánto pesa cada categoría. Con ' + f('x_{ij}=T_i\\,p_{ij}') + ', entre dos años</p>'
        + F(r'x_{ij}^{(1)} - x_{ij}^{(0)} = \underbrace{\big(T_i^{(1)}-T_i^{(0)}\big)p_{ij}^{(0)}}_{\text{efecto volumen}} + \underbrace{T_i^{(1)}\big(p_{ij}^{(1)}-p_{ij}^{(0)}\big)}_{\text{efecto mezcla}},')
        + '<p>que se verifica sumando y restando ' + f(r'T_i^{(1)}p_{ij}^{(0)}') + '. Sumado sobre ' + f('j') + ', el efecto mezcla da cero (las participaciones suman 1 en ambos años): la mezcla redistribuye entre categorías, no cambia el total. Esta descomposición es típica de los informes comerciales y se calcula en una línea con un MultiIndex.</p>')
    + ojo('Después de <code>unstack</code>, las combinaciones que no existían quedan como <code>NaN</code>, no como 0. Decide cuál corresponde: "no vendió" es 0, "no había datos" es faltante. <code>unstack(fill_value=0)</code> lo rellena.')
    + ojo('Seleccionar rangos en un MultiIndex (<code>s.loc[\'A\':\'C\']</code>) exige que el índice esté ordenado: usa <code>sort_index()</code> antes, o pandas avisa con un <code>PerformanceWarning</code> o un error.'),
    demo(VREG + """s = v.groupby(['region', 'categoria'])['monto'].sum()
print(s.head(8))
print(s.unstack('categoria', fill_value=0).head())""", 'Una Serie con MultiIndex y la misma información en formato ancho.'),
    Ej('<p>Calcula el ingreso (líneas no canceladas) por <code>region</code> y <code>categoria</code> y la <b>participación de cada categoría dentro de su región</b>. Guarda la Serie de participaciones de la Región Metropolitana (índice = categoría), de mayor a menor.</p>',
       VREG + """s = v.groupby(['region', 'categoria'])['monto'].sum()
part = ...
resultado = part.loc['Metropolitana'].sort_values(ascending=False)""",
       VREG + """s = v.groupby(['region', 'categoria'])['monto'].sum()
part = s / s.groupby(level='region').transform('sum')
resultado = part.loc['Metropolitana'].sort_values(ascending=False)""",
       "part = s / s.groupby(level='region').transform('sum')", orden=True),
    Ej('<p><b>Grilla completa.</b> Cuenta los pedidos (cualquier estado) por <code>region</code> del cliente y <code>anio</code>. Las combinaciones sin pedidos no aparecen: reindexa con '
       '<code>pd.MultiIndex.from_product</code> (todas las regiones de <code>clientes.csv</code> × los años 2024, 2025 y 2026) rellenando con 0, y guarda cuántas celdas valen 0.</p>',
       PED + """cli = pd.read_csv('clientes.csv')
m = ped.merge(cli[['id', 'region']], left_on='cliente_id', right_on='id', validate='many_to_one')
n = m.groupby(['region', m['fecha'].dt.year.rename('anio')]).size()
grilla = pd.MultiIndex.from_product([sorted(cli['region'].unique()), [2024, 2025, 2026]], names=['region', 'anio'])
completa = ...
resultado = int((completa == 0).sum())""",
       PED + """cli = pd.read_csv('clientes.csv')
m = ped.merge(cli[['id', 'region']], left_on='cliente_id', right_on='id', validate='many_to_one')
n = m.groupby(['region', m['fecha'].dt.year.rename('anio')]).size()
grilla = pd.MultiIndex.from_product([sorted(cli['region'].unique()), [2024, 2025, 2026]], names=['region', 'anio'])
completa = n.reindex(grilla, fill_value=0)
resultado = int((completa == 0).sum())""",
       'completa = n.reindex(grilla, fill_value=0)'),
    Ej('<p>Ingreso por <code>anio</code> y <code>mes</code> (líneas no canceladas). Pasa el año a columnas con <code>unstack</code> y calcula, para cada mes de enero a noviembre, el crecimiento porcentual de 2026 respecto de 2025 (1 decimal). Guarda esa Serie (índice = mes).</p>',
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
s = v.groupby([v['fecha'].dt.year.rename('anio'), v['fecha'].dt.month.rename('mes')])['monto'].sum()
ancho = ...
crec = (100 * (ancho[2026] / ancho[2025] - 1)).round(1)
resultado = crec.loc[1:11]""",
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
s = v.groupby([v['fecha'].dt.year.rename('anio'), v['fecha'].dt.month.rename('mes')])['monto'].sum()
ancho = s.unstack('anio')
crec = (100 * (ancho[2026] / ancho[2025] - 1)).round(1)
resultado = crec.loc[1:11]""",
       "ancho = s.unstack('anio'): los meses quedan en filas y los años en columnas.", orden=True),
    propuestos([
        ('Una Serie tiene índice (región, categoría, año). Escribe la expresión que da, para cada región y año, la categoría con más ingreso.',
         "<code>s.groupby(level=['region', 'anio']).idxmax()</code> devuelve la tupla completa; para solo la categoría: <code>s.reset_index().sort_values('monto').groupby(['region', 'anio']).tail(1)</code>, o <code>s.unstack('categoria').idxmax(axis=1)</code>."),
        ('Una región vendió 100 (Libros 40, Hogar 60) en un año y 150 (Libros 90, Hogar 60) al siguiente. Descompón el cambio de cada categoría en efecto volumen y efecto mezcla.',
         'Participaciones: 0,4/0,6 y luego 0,6/0,4. Libros: volumen ' + f(r'50\cdot0{,}4=20') + ', mezcla ' + f(r'150\cdot0{,}2=30') + ' (total 50). Hogar: volumen ' + f(r'50\cdot 0{,}6=30') + ', mezcla ' + f(r'150\cdot(-0{,}2)=-30') + ' (total 0). La mezcla suma 0.'),
        ('¿Qué diferencia hay entre <code>s.unstack()</code> seguido de <code>.stack()</code> y la Serie original, si había combinaciones faltantes?',
         'El unstack crea NaN en las combinaciones faltantes; en pandas 2.x, <code>stack()</code> los elimina por defecto (con el comportamiento clásico), así que vuelves a la original. Pero si haces <code>unstack(fill_value=0)</code>, el stack conserva los ceros y la Serie queda con más filas.'),
    ]),
    check([
        ('¿Qué hace unstack?', 'Pasa un nivel del índice a columnas: de formato largo a ancho.'),
        ('¿Cómo calculas la participación de cada categoría dentro de su región?', "Dividiendo por s.groupby(level='region').transform('sum')."),
        ('¿Por qué hace falta from_product para una grilla completa?', 'Porque groupby solo devuelve las combinaciones que ocurrieron; reindexar con el producto cartesiano agrega las que faltan.'),
    ]),
])

# ============================================================ 5. Ventanas temporales
DIARIO = TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
dia = v.groupby('fecha')['monto'].sum()          # solo los días con ventas
"""
vent = Lec('ventanas-tiempo', 'Ventanas temporales: rolling por tiempo, expanding y promedios exponenciales', 'Ventanas por filas contra por días, closed para evitar fugas, variables por cliente y la fórmula del EWMA', 'Avanzado', [
    ideas('<code>rolling(7)</code> toma las últimas 7 <b>filas</b>; <code>rolling(\'7D\')</code> toma lo ocurrido en los últimos 7 <b>días</b>. Si la serie tiene huecos (días sin ventas), son cosas distintas.',
          'Para construir variables de un modelo, la ventana debe terminar <b>antes</b> del momento a predecir: <code>closed=\'left\'</code> o <code>shift(1)</code>. Si incluye la fila actual, hay fuga.',
          'El promedio móvil exponencial (EWMA) pondera más lo reciente con pesos que decaen geométricamente; se controla con ' + f(r'\alpha') + ', con una vida media o con un "span".'),
    tabla(['herramienta', 'qué ventana usa', 'cuándo'], [
        [c('s.rolling(7)'), 'las 7 filas anteriores, incluida la actual', 'serie regular sin huecos'],
        [c("s.rolling('7D')"), 'el intervalo (t − 7 días, t]', 'serie irregular con índice de fechas'],
        [c("s.rolling('7D', closed='left')"), '[t − 7 días, t): excluye el instante actual', 'variables para predecir t sin fuga'],
        [c('s.expanding()'), 'todo el pasado hasta t', 'promedios históricos, máximos acumulados'],
        [c('s.ewm(alpha=0.3)'), 'todo el pasado con pesos ' + f(r'\alpha(1-\alpha)^k'), 'suavizar y pronosticar el nivel'],
        [c("g.rolling('90D', on='fecha')"), 'ventana por tiempo dentro de cada grupo', 'variables por cliente']])
    + formula('Promedio móvil exponencial', r's_t = \alpha x_t + (1-\alpha)\,s_{t-1} \;=\; \sum_{k=0}^{t-1}\alpha(1-\alpha)^k x_{t-k} + (1-\alpha)^t x_0',
              'Es lo que calcula ' + c('ewm(alpha=α, adjust=False).mean()') + ' partiendo de ' + f('s_0=x_0') + '. Con ' + c('adjust=True') + ' (por defecto), pandas divide por la suma de los pesos usados, ' + f(r'\sum_{k=0}^{t}(1-\alpha)^k') + '.')
    + deriv('Vida media, span y atraso promedio', '<p>Desarrollando la recursión ' + f('t') + ' veces se obtiene la suma de la fórmula. Los pesos ' + f(r'w_k=\alpha(1-\alpha)^k') + ' son una distribución geométrica: suman ' + f(r'1-(1-\alpha)^t\to 1') + '.</p>'
        '<ul><li><b>Vida media</b> ' + f('h') + ': el peso se reduce a la mitad tras ' + f('h') + ' pasos. ' + f(r'(1-\alpha)^h=\tfrac12 \iff \alpha = 1-2^{-1/h}') + '.</li>'
        '<li><b>Atraso promedio</b>: ' + f(r'\mathbb E[k] = \sum_k k\,\alpha(1-\alpha)^k = \frac{1-\alpha}{\alpha}') + ' (media de una geométrica que parte en 0).</li>'
        '<li><b>Span</b> ' + f('N') + ': pandas define ' + f(r'\alpha = 2/(N+1)') + ', que hace que el atraso promedio ' + f(r'(1-\alpha)/\alpha=(N-1)/2') + ' coincida con el de una media móvil simple de ' + f('N') + ' períodos.</li></ul>')
    + ojo('<code>rolling(..., center=True)</code> usa datos del futuro. Sirve para dibujar una tendencia, nunca para construir variables de un modelo.')
    + ojo('<code>rolling(\'7D\')</code> necesita un índice de fechas <b>ordenado</b> (o <code>on=\'fecha\'</code>). Y al principio de la serie la ventana tiene menos datos: usa <code>min_periods</code> si no quieres valores calculados con muy poca información.'),
    demo(DIARIO + """comp = pd.DataFrame({'7 filas': dia.rolling(7).sum(), '7 días': dia.rolling('7D').sum()})
print(comp.tail(8))
print('días con ventas:', len(dia), 'de', (dia.index.max() - dia.index.min()).days + 1)""",
         'La misma "suma de 7" calculada por filas y por días, en una serie con huecos.'),
    Ej('<p>Con la serie <code>dia</code> (solo días con ventas), calcula para cada fecha la suma de los últimos 7 <b>días</b> (<code>\'7D\'</code>) y la de las últimas 7 <b>filas</b> (<code>rolling(7, min_periods=1)</code>). '
       'Luego rellena los días faltantes con 0 (<code>asfreq(\'D\', fill_value=0)</code>), calcula la de 7 filas sobre esa serie y vuelve a las fechas de <code>dia</code> con <code>reindex</code>. '
       'Guarda <code>[fechas donde 7 filas ≠ 7 días, fechas donde 7 filas rellenada ≠ 7 días, total de fechas]</code>, comparando con <code>np.isclose</code>.</p>',
       DIARIO + """s7d = ...
s7f = ...
lleno = dia.asfreq('D', fill_value=0)
s7f_lleno = ...
resultado = [int((~np.isclose(s7f, s7d)).sum()), int((~np.isclose(s7f_lleno, s7d)).sum()), len(dia)]""",
       DIARIO + """s7d = dia.rolling('7D').sum()
s7f = dia.rolling(7, min_periods=1).sum()
lleno = dia.asfreq('D', fill_value=0)
s7f_lleno = lleno.rolling(7, min_periods=1).sum().reindex(dia.index)
resultado = [int((~np.isclose(s7f, s7d)).sum()), int((~np.isclose(s7f_lleno, s7d)).sum()), len(dia)]""",
       "s7d = dia.rolling('7D').sum(); s7f = dia.rolling(7, min_periods=1).sum(); con la serie rellenada, lleno.rolling(7, min_periods=1).sum().reindex(dia.index).", orden=True),
    '<p>En 405 de las 594 fechas con ventas, "las últimas 7 filas" abarcan más de una semana: en 2024, cuando había pocas ventas, pasa en casi todas las fechas, y hay días en que la suma por filas es 35 veces la venta real de esa semana. En 2026, con ventas casi diarias, pasa en menos de la mitad. Con el calendario rellenado, filas y días vuelven a coincidir en todas.</p>',
    Ej('<p><b>Variable sin fuga por cliente.</b> Para cada pedido no cancelado, calcula el gasto del mismo cliente en los <b>90 días anteriores</b> sin incluir ese día (<code>closed=\'left\'</code>; 0 si no hay nada). '
       'Guarda el promedio de esa variable y la fracción de pedidos con valor 0, en una lista.</p>',
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
pp = v.groupby(['cliente_id', 'fecha'], as_index=False)['monto'].sum().sort_values(['cliente_id', 'fecha'])
r = pp.groupby('cliente_id').rolling(...)['monto'].sum()          # índice: (cliente_id, fecha)
pp = pp.merge(r.rename('gasto_90d').reset_index(), on=['cliente_id', 'fecha'], validate='one_to_one')
pp['gasto_90d'] = pp['gasto_90d'].fillna(0)
resultado = [pp['gasto_90d'].mean(), (pp['gasto_90d'] == 0).mean()]""",
       TIENDA + """v = lineas[lineas['estado'] != 'cancelado']
pp = v.groupby(['cliente_id', 'fecha'], as_index=False)['monto'].sum().sort_values(['cliente_id', 'fecha'])
r = pp.groupby('cliente_id').rolling('90D', on='fecha', closed='left')['monto'].sum()          # índice: (cliente_id, fecha)
pp = pp.merge(r.rename('gasto_90d').reset_index(), on=['cliente_id', 'fecha'], validate='one_to_one')
pp['gasto_90d'] = pp['gasto_90d'].fillna(0)
resultado = [pp['gasto_90d'].mean(), (pp['gasto_90d'] == 0).mean()]""",
       "pp.groupby('cliente_id').rolling('90D', on='fecha', closed='left')['monto'].sum(). La primera compra de cada cliente queda NaN (ventana vacía) y se rellena con 0.", orden=True),
    '<p>Agrupamos primero por cliente y día para que dos pedidos del mismo día no se "vean" entre sí. Si no, con <code>closed=\'left\'</code> el segundo pedido del día sí excluye al primero (mismo instante), pero un cálculo hecho por filas no lo haría: conviene fijar la granularidad antes de la ventana.</p>',
    Ej('<p>Implementa el EWMA con la recursión (ciclo sobre una serie corta de 52 semanas) y compáralo con <code>ewm(alpha=..., adjust=False)</code>. Usa la ' + f(r'\alpha') + ' correspondiente a una vida media de 4 semanas. '
       'Guarda <code>[alpha, diferencia_máxima_absoluta, atraso_promedio_en_semanas]</code>.</p>',
       DIARIO + """sem = dia.resample('W-SUN').sum().iloc[-52:].to_numpy(float)
alpha = ...
s = np.empty_like(sem)
s[0] = sem[0]
for t in range(1, len(sem)):
    s[t] = ...
pandas_ewm = pd.Series(sem).ewm(alpha=alpha, adjust=False).mean().to_numpy()
resultado = [alpha, np.abs(s - pandas_ewm).max(), (1 - alpha) / alpha]""",
       DIARIO + """sem = dia.resample('W-SUN').sum().iloc[-52:].to_numpy(float)
alpha = 1 - 2 ** (-1 / 4)
s = np.empty_like(sem)
s[0] = sem[0]
for t in range(1, len(sem)):
    s[t] = alpha * sem[t] + (1 - alpha) * s[t - 1]
pandas_ewm = pd.Series(sem).ewm(alpha=alpha, adjust=False).mean().to_numpy()
resultado = [alpha, np.abs(s - pandas_ewm).max(), (1 - alpha) / alpha]""",
       'α = 1 − 2^(−1/4); s[t] = α·x[t] + (1 − α)·s[t−1].', orden=True, rt=-1e-6),
    propuestos([
        ('Con ' + f(r'\alpha=0{,}5') + ' y la serie ' + f('x=(10, 20, 0, 40)') + ', calcula ' + f('s_t') + ' con <code>adjust=False</code> y con <code>adjust=True</code> en el último punto.',
         'adjust=False: 10; 15; 7,5; 23,75. adjust=True en ' + f('t=3') + ': pesos ' + f(r'1, 0{,}5, 0{,}25, 0{,}125') + ' sobre ' + f('40, 0, 20, 10') + ': ' + f(r'(40+0+5+1{,}25)/1{,}875 \approx 24{,}67') + '.'),
        ('Muestra que el atraso promedio de una media móvil simple de ' + f('N') + ' períodos es ' + f(r'(N-1)/2') + ' y deduce el ' + f(r'\alpha') + ' del EWMA con el mismo atraso.',
         'Pesos ' + f('1/N') + ' en ' + f(r'k=0,\dots,N-1') + ': ' + f(r'\mathbb E[k]=\frac1N\sum_{k=0}^{N-1}k=\frac{N-1}{2}') + '. Igualando con ' + f(r'(1-\alpha)/\alpha') + ': ' + f(r'\alpha=\frac{2}{N+1}') + ', que es el "span" de pandas.'),
        ('Para predecir si un cliente compra mañana, alguien usa como variable <code>rolling(\'30D\').sum()</code> del gasto, calculado sobre la tabla de pedidos. ¿Qué fuga tiene y cómo se corrige?',
         'La ventana (t − 30, t] incluye la compra del propio día t, que es lo que se quiere predecir: la variable vale más justo cuando hay compra. Se corrige con <code>closed=\'left\'</code> (o calculando hasta el día anterior), y evaluando con una separación temporal.'),
    ]),
    check([
        ('¿Cuándo dan lo mismo rolling(7) y rolling(\'7D\')?', 'Cuando la serie tiene exactamente una fila por día, sin huecos.'),
        ('¿Qué hace closed=\'left\'?', 'Excluye el instante actual de la ventana: solo usa el pasado estricto.'),
        ('¿Qué α corresponde a una vida media de h períodos?', f(r'\alpha = 1-2^{-1/h}') + '.'),
    ]),
])

# ============================================================ 6. Controles
ctrl = Lec('controles-pandas', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Resuélvelos en papel (unos 25 minutos cada uno) y después compara con la pauta. Puedes comprobar tus respuestas en los editores de las lecciones.</p>',
    control('Problema 1: un pipeline que infla las ventas',
        '<p>Un informe une <code>ventas</code> (1 millón de filas, una por boleta) con <code>tiendas</code> (200 filas) por <code>tienda_id</code> y luego con <code>promociones</code> por <code>(tienda_id, fecha)</code>. '
        'El total de ventas del informe es 7 % mayor que el del sistema contable.</p>'
        '<ol type="a"><li>Da dos causas posibles relacionadas con las uniones y cómo detectar cada una.</li><li>Si en <code>promociones</code> 3.500 pares (tienda, fecha) aparecen dos veces y cada par tiene en promedio 20 boletas, ¿cuánto se infla el total? ¿Calza con el 7 %?</li>'
        '<li>Escribe las dos líneas de código que habrían evitado el problema.</li></ol>',
        '<ol type="a"><li>(1) <code>tiendas</code> con un id repetido: se detecta con <code>tiendas[\'tienda_id\'].duplicated().sum()</code> o con <code>validate=\'many_to_one\'</code>. '
        '(2) Dos promociones el mismo día en la misma tienda: <code>promociones.duplicated([\'tienda_id\', \'fecha\']).sum()</code>. En ambos casos, comparar <code>len</code> y la suma de ventas antes y después de cada merge.</li>'
        '<li>Cada par duplicado repite sus boletas una vez más: ' + f(r'3500\cdot 20 = 70\,000') + ' boletas extra, un 7 % de 1 millón si las boletas tienen el monto promedio. Calza.</li>'
        '<li><code>m = ventas.merge(tiendas, on=\'tienda_id\', validate=\'many_to_one\')</code> y <code>m = m.merge(promociones, on=[\'tienda_id\', \'fecha\'], how=\'left\', validate=\'many_to_one\')</code>; o agregar las promociones por par antes de unir.</li></ol>'),
    control('Problema 2: ventanas sin fuga',
        '<p>Las compras de una clienta: 1 de marzo 10.000; 10 de marzo 20.000; 10 de marzo 5.000; 2 de abril 30.000.</p>'
        '<ol type="a"><li>Calcula, para cada compra, <code>rolling(\'30D\').sum()</code> y <code>rolling(\'30D\', closed=\'left\').sum()</code> sobre la tabla de compras ordenada por fecha (en las filas del 10 de marzo, en el orden dado).</li>'
        '<li>¿Cuál de las dos es una variable válida para predecir el monto de cada compra? ¿Hay algún problema con las dos compras del mismo día?</li><li>Calcula el EWMA con ' + f(r'\alpha=0{,}5') + ' y <code>adjust=False</code> de la serie de montos (en ese orden) y su atraso promedio teórico.</li></ol>',
        '<ol type="a"><li>Ventana (t − 30 d, t]: 10.000; 30.000; 35.000; 2 de abril: (3 mar, 2 abr] = 20.000 + 5.000 + 30.000 = 55.000. Con <code>closed=\'left\'</code>, [t − 30 d, t): NaN; 10.000; 10.000; [3 mar, 2 abr) = 25.000.</li>'
        '<li>La de <code>closed=\'left\'</code>: solo usa el pasado. Las dos compras del 10 de marzo no se ven entre sí (mismo instante), lo que está bien; pero en la versión sin <code>closed</code>, la segunda del día incluye a la primera y a sí misma. Lo más limpio es agregar por día antes.</li>'
        '<li>10.000; 15.000; 10.000; 20.000. Atraso promedio ' + f(r'(1-\alpha)/\alpha = 1') + ' compra.</li></ol>'),
    control('Problema 3: memoria y rendimiento',
        '<p>Un archivo de 20 millones de filas tiene <code>region</code> (16 valores, unos 55 bytes por objeto), <code>rut</code> (un valor distinto por fila, unos 60 bytes por objeto) y <code>monto</code> (pesos, hasta 50 millones).</p>'
        '<ol type="a"><li>Estima la memoria de cada columna con los tipos por defecto y con los tipos que elegirías.</li>'
        '<li>Un compañero calcula una columna con <code>apply(axis=1)</code> y tarda 40 segundos. Estima cuánto tardaría vectorizado (modelo del curso, ' + f(r't_{py}=2\,\mu s') + ', ' + f(r't_c = 5') + ' ns).</li>'
        '<li>¿Qué tipo usarías para <code>monto</code> y por qué no <code>float32</code>?</li></ol>',
        '<ol type="a"><li><code>region</code>: object ' + f(r'2\cdot10^7\cdot 63\approx 1{,}26') + ' GB; category 20 MB (código int8). '
        '<code>rut</code>: object ' + f(r'2\cdot10^7\cdot 68\approx 1{,}36') + ' GB; category no sirve (un valor por fila); si es un número, <code>int32</code> (80 MB) sin el dígito verificador, o texto con <code>string[pyarrow]</code>. '
        '<code>monto</code>: int64 160 MB; cabe en <code>int32</code> (hasta 2.147 millones): 80 MB.</li>'
        '<li>40 s / 2 μs = ' + f(r'2\cdot 10^7') + ' filas; vectorizado ' + f(r'2\cdot10^7\cdot 5\,\text{ns}=0{,}1') + ' s: unas 400 veces más rápido.</li>'
        '<li><code>int32</code> o <code>int64</code>: los pesos son enteros y la suma debe ser exacta. float32 solo es exacto hasta unos 16,7 millones: montos de 50 millones ya pierden precisión.</li></ol>'),
])

# ============================================================ 7. Laboratorio
BASE_LAB = """ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])
det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv')
cli = pd.read_csv('clientes.csv', parse_dates=['fecha_registro'])
"""
lab = Lec('lab-pandas', 'Laboratorio: un panel de ventas confiable, de los archivos crudos al pronóstico', 'Uniones validadas, chequeos de integridad, calendario completo, ventanas, MultiIndex y un pronóstico evaluado sin mirar el futuro',
          'Avanzado', [
    intro_lab('El equipo comercial quiere un panel semanal: cuánto se vende, dónde crece y cuánto se espera vender la próxima semana. Tienes los cuatro archivos crudos de la tienda. '
              'Antes de mostrar un número hay que garantizar que las uniones no duplican nada; al final, el pronóstico se elige con un período de validación y se evalúa una sola vez en semanas que no se usaron para elegir.',
              'merge con validate y sumas de control, anti-uniones, tipos category, asfreq para rellenar el calendario, resample semanal, rolling y shift sin fugas, MultiIndex con unstack y comparación de métodos de pronóstico en validación y prueba.',
              'Un panel que muestra números inflados es peor que no tener panel: la gente toma decisiones con él. Cada paso deja una <b>prueba</b> (un número que tiene que calzar) antes de seguir.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p><b>Paso 1. La tabla de líneas.</b> Une <code>detalle</code> con <code>productos</code>, con <code>pedidos</code> y con la <code>region</code> de <code>clientes</code>, cada merge con <code>validate=\'many_to_one\'</code>. '
                   'Pasa <code>categoria</code>, <code>estado</code> y <code>region</code> a <code>category</code> y crea <code>monto = cantidad × precio</code>. '
                   'La prueba: el número de filas debe ser el de <code>detalle</code> (2.823). Guarda <code>[filas, monto_total]</code>.</p>',
             ini="""lineas = (det.merge(prod.rename(columns={'id': 'producto_id'}), on='producto_id', validate=...)
             .merge(...)
             .merge(...))
lineas = lineas.astype({'categoria': 'category', 'estado': 'category', 'region': 'category'})
lineas['monto'] = ...
""",
             sol="""lineas = (det.merge(prod.rename(columns={'id': 'producto_id'}), on='producto_id', validate='many_to_one')
             .merge(ped.rename(columns={'id': 'pedido_id'}), on='pedido_id', validate='many_to_one')
             .merge(cli.rename(columns={'id': 'cliente_id'})[['cliente_id', 'region']], on='cliente_id', validate='many_to_one'))
lineas = lineas.astype({'categoria': 'category', 'estado': 'category', 'region': 'category'})
lineas['monto'] = lineas['cantidad'] * lineas['precio']
""",
             fin="resultado = [len(lineas), int(lineas['monto'].sum())]",
             pista="Renombra las claves para que coincidan: pedidos id → pedido_id, clientes id → cliente_id. De clientes trae solo ['cliente_id', 'region'].", orden=True),
        dict(texto='<p><b>Paso 2. Integridad.</b> Tres chequeos que un panel serio corre siempre: (a) pedidos sin ninguna línea de detalle; (b) clientes sin ningún pedido (de cualquier estado), con una anti-unión; '
                   '(c) pedidos con fecha anterior al registro de su cliente (imposibles). Guarda <code>[a, b, c]</code>. Si (a) o (c) no fueran 0, habría que parar e investigar.</p>',
             ini="""sin_detalle = ...
sin_pedidos = ...
pc = ped.merge(cli, left_on='cliente_id', right_on='id', suffixes=('', '_cli'), validate='many_to_one')
imposibles = ...
""",
             sol="""sin_detalle = int((~ped['id'].isin(det['pedido_id'])).sum())
sin_pedidos = int((~cli['id'].isin(ped['cliente_id'])).sum())
pc = ped.merge(cli, left_on='cliente_id', right_on='id', suffixes=('', '_cli'), validate='many_to_one')
imposibles = int((pc['fecha'] < pc['fecha_registro']).sum())
""",
             fin='resultado = [sin_detalle, sin_pedidos, imposibles]',
             pista="~ped['id'].isin(det['pedido_id']) marca los pedidos sin detalle; igual para clientes sin pedidos. Para (c), compara pc['fecha'] < pc['fecha_registro'].", orden=True),
        dict(texto='<p><b>Paso 3. Ventas diarias con calendario completo.</b> Suma el <code>monto</code> de las líneas <b>no canceladas</b> por día y rellena los días sin ventas con 0, desde el primero hasta el último. '
                   'Guarda <code>[días del calendario, días sin ventas, venta media diaria]</code>. ¿Qué pasaría con la venta media si no rellenaras?</p>',
             ini="""v = lineas[lineas['estado'] != 'cancelado']
diaria = ...
""",
             sol="""v = lineas[lineas['estado'] != 'cancelado']
diaria = v.groupby('fecha')['monto'].sum().asfreq('D', fill_value=0)
""",
             fin='resultado = [len(diaria), int((diaria == 0).sum()), diaria.mean()]',
             pista="v.groupby('fecha')['monto'].sum().asfreq('D', fill_value=0)", orden=True),
        dict(texto='<p><b>Paso 4. La serie semanal.</b> Agrega <code>diaria</code> por semana (de lunes a domingo, <code>\'W-SUN\'</code>). Arma una tabla con <code>venta</code>, <code>mm4</code> (media de las 4 semanas <b>anteriores</b>, sin incluir la actual) '
                   'y <code>interanual</code> (variación % contra la misma semana 52 semanas antes, 1 decimal). Guarda las últimas 6 filas. '
                   'La última semana del archivo termina el domingo 29 de noviembre de 2026: está completa.</p>',
             ini="""semanal = pd.DataFrame({'venta': diaria.resample('W-SUN').sum()})
semanal['mm4'] = ...
semanal['interanual'] = ...
""",
             sol="""semanal = pd.DataFrame({'venta': diaria.resample('W-SUN').sum()})
semanal['mm4'] = semanal['venta'].shift(1).rolling(4).mean()
semanal['interanual'] = (100 * (semanal['venta'] / semanal['venta'].shift(52) - 1)).round(1)
""",
             fin='resultado = semanal.tail(6)',
             pista="mm4: semanal['venta'].shift(1).rolling(4).mean() (el shift deja fuera la semana actual). interanual con shift(52).", orden=True),
        dict(texto='<p><b>Paso 5. ¿Dónde crece?</b> Con las líneas no canceladas, compara <b>el mismo período</b> de dos años: enero a noviembre de 2025 contra enero a noviembre de 2026 (comparar 2026 incompleto contra 2025 completo sería injusto). '
                   'Calcula el ingreso por (<code>zona</code>, <code>categoria</code>, <code>anio</code>), donde <code>zona</code> es <code>\'Metropolitana\'</code> o <code>\'Regiones\'</code>; pasa el año a columnas con <code>unstack</code> '
                   'y calcula el crecimiento % (1 decimal). Guarda la Serie de crecimiento ordenada de mayor a menor.</p>',
             ini="""p = v[(v['fecha'].dt.month <= 11) & (v['fecha'].dt.year.isin([2025, 2026]))].copy()
p['zona'] = np.where(p['region'] == 'Metropolitana', 'Metropolitana', 'Regiones')
p['anio'] = p['fecha'].dt.year
tabla_zona = ...
crecimiento = ...
""",
             sol="""p = v[(v['fecha'].dt.month <= 11) & (v['fecha'].dt.year.isin([2025, 2026]))].copy()
p['zona'] = np.where(p['region'] == 'Metropolitana', 'Metropolitana', 'Regiones')
p['anio'] = p['fecha'].dt.year
tabla_zona = p.groupby(['zona', 'categoria', 'anio'], observed=True)['monto'].sum().unstack('anio')
crecimiento = (100 * (tabla_zona[2026] / tabla_zona[2025] - 1)).round(1)
""",
             fin='resultado = crecimiento.sort_values(ascending=False)',
             pista="p.groupby(['zona', 'categoria', 'anio'], observed=True)['monto'].sum().unstack('anio'); luego 100 * (t[2026] / t[2025] − 1). observed=True evita combinaciones vacías de la categoría.", orden=True),
        dict(texto='<p><b>Paso 6. Elegir un pronóstico en validación.</b> Tres reglas para pronosticar la venta de cada semana usando solo semanas anteriores: '
                   '<b>ingenua</b> (la semana pasada), <b>mm4</b> (media de las 4 anteriores) y <b>ewm</b> (EWMA con ' + f(r'\alpha=0{,}3') + ', <code>adjust=False</code>, desplazado una semana). '
                   'Separa en el tiempo: las últimas 12 semanas son la <b>prueba</b> y las 12 anteriores la <b>validación</b>. Calcula el error absoluto medio (MAE) de cada regla en validación y guarda la lista en el orden ingenua, mm4, ewm.</p>',
             ini="""pron = pd.DataFrame({
    'ingenua': semanal['venta'].shift(1),
    'mm4': semanal['mm4'],
    'ewm': ...,
})
val = semanal.index[-24:-12]
prueba = semanal.index[-12:]
mae_val = ...
""",
             sol="""pron = pd.DataFrame({
    'ingenua': semanal['venta'].shift(1),
    'mm4': semanal['mm4'],
    'ewm': semanal['venta'].ewm(alpha=0.3, adjust=False).mean().shift(1),
})
val = semanal.index[-24:-12]
prueba = semanal.index[-12:]
mae_val = (pron.loc[val].sub(semanal.loc[val, 'venta'], axis=0)).abs().mean()
""",
             fin='resultado = mae_val.round(0).tolist()',
             pista="ewm: semanal['venta'].ewm(alpha=0.3, adjust=False).mean().shift(1). MAE: pron.loc[val].sub(semanal.loc[val, 'venta'], axis=0).abs().mean().", orden=True, rt=0.002),
        dict(texto='<p><b>Paso 7. Evaluación final, una sola vez.</b> Quédate con la regla de menor MAE en validación y calcula su MAE en las 12 semanas de <b>prueba</b>, junto con el de la regla ingenua como referencia. '
                   'Guarda <code>[mae_prueba_elegida, mae_prueba_ingenua]</code>. Ese es el número que se reporta, aunque sea peor que en validación.</p>',
             ini="""elegida = ...
mae_te = pron.loc[prueba].sub(semanal.loc[prueba, 'venta'], axis=0).abs().mean()
""",
             sol="""elegida = mae_val.idxmin()
mae_te = pron.loc[prueba].sub(semanal.loc[prueba, 'venta'], axis=0).abs().mean()
""",
             fin="resultado = [mae_te[elegida], mae_te['ingenua']]",
             pista='elegida = mae_val.idxmin(): el nombre de la regla con menor error en validación.', orden=True),
    ]),
], lab=True, fin='Tu panel tiene ahora pruebas que lo respaldan: las uniones no duplican filas (2.823 líneas), no hay pedidos imposibles y el calendario incluye los 457 días sin ventas. '
                 'Para el informe: la venta semanal de noviembre de 2026 es entre 28 % y 259 % mayor que la de hace un año; Electrónica es lo que más crece en las dos zonas y en regiones crecen menos Deportes y Papelería. '
                 'Para el pronóstico, el EWMA ganó en validación y en la prueba se equivoca en unos 240 mil pesos por semana, contra 306 mil de repetir la semana anterior: ese es el número que reportas. '
                 'Si quisieras afinar el α del EWMA, se elige en validación, nunca en la prueba.')

S.lecciones += [rend, mem, uni, multi, vent, ctrl, lab]
S.subtitulo = 'Leer, limpiar, agrupar y unir; rendimiento, memoria, MultiIndex y ventanas temporales'
SECCION = S.ordenar()
