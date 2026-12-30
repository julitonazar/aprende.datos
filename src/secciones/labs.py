"""Laboratorios guiados: proyectos completos paso a paso."""
from sitio import Ej, Lec, Seccion, c, pre, caja, tabla


def pasos(base, defs, **kw):
    """Arma los pasos de un laboratorio de Python.

    base: código común al inicio de todos los pasos (leer datos, imports).
    defs: lista de dicts con
        texto: enunciado (HTML)
        ini:   lo nuevo que ve quien estudia (con ... donde tiene que completar)
        sol:   lo nuevo resuelto
        fin:   línea final (por lo general 'resultado = ...'), igual en ambos
        pista
        sigue: si True (por defecto) lo resuelto se arrastra a los pasos siguientes
    Así cada paso trae listo el trabajo de los anteriores, como un cuaderno.
    """
    arrastre, out = '', []
    for d in defs:
        b = base.strip('\n') + '\n' + arrastre
        ini = b + d['ini'].strip('\n') + '\n' + d['fin'].strip('\n')
        sol = b + d['sol'].strip('\n') + '\n' + d['fin'].strip('\n')
        opts = {k: d[k] for k in ('orden', 'rt', 'var') if k in d}
        out.append(Ej(d['texto'], ini, sol, d.get('pista', ''), **{**kw, **opts}))
        if d.get('sigue', True): arrastre += d['sol'].strip('\n') + '\n'
    return out


def intro(pregunta, practica, nota=''):
    return (f'<p><b>La pregunta.</b> {pregunta}</p><p class="pasos"><b>Practicas:</b> {practica}</p>' + (nota and caja(nota))
            + '<p class="nota">Cada paso se abre cuando resuelves el anterior y ya trae listo tu trabajo previo, como un cuaderno.</p>')


# ---------------------------------------------------------------- Lab 1: SQL
VENTAS = """WITH lineas AS (
    SELECT p.id AS pedido_id, p.cliente_id, p.fecha, pr.categoria,
           d.cantidad * pr.precio AS monto
    FROM pedidos p
    JOIN detalle d ON d.pedido_id = p.id
    JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado'
)
"""
lab1 = Lec('lab-tienda', 'Radiografía de ventas de una tienda en línea', 'SQL de punta a punta: ingresos, categorías, regiones y clientes',
           'Básico', [
    intro('La gerenta de una tienda en línea te pide un informe: cuánto vende, qué vende, dónde y si los clientes vuelven. '
          'Todo sale de la base <code>tienda</code> (clientes, productos, pedidos y detalle).',
          'JOIN de tres tablas, filtros, GROUP BY, HAVING, subconsultas, CTE y funciones de ventana.',
          'Un pedido <b>cancelado</b> no es venta. Esa decisión de negocio va en el primer paso y se arrastra a todo el informe: '
          'si te equivocas ahí, todos los números siguientes quedan mal.'),
    Ej('<p>Cada fila de <code>detalle</code> es un producto dentro de un pedido. Su monto es <code>cantidad × precio</code>. '
       'Completa el CTE <code>lineas</code> con el filtro que deja fuera los pedidos cancelados y, abajo, calcula dos columnas: '
       '<code>pedidos</code> (pedidos distintos) e <code>ingreso</code> (suma de montos).</p>',
       """WITH lineas AS (
    SELECT p.id AS pedido_id, p.cliente_id, p.fecha, pr.categoria,
           d.cantidad * pr.precio AS monto
    FROM pedidos p
    JOIN detalle d ON d.pedido_id = p.id
    JOIN productos pr ON pr.id = d.producto_id
    -- falta el filtro
)
SELECT COUNT(*) AS pedidos, SUM(monto) AS ingreso
FROM lineas;""",
       VENTAS + 'SELECT COUNT(DISTINCT pedido_id) AS pedidos, SUM(monto) AS ingreso\nFROM lineas;',
       "WHERE p.estado <> 'cancelado', y COUNT(DISTINCT pedido_id): un pedido tiene varias líneas.", tipo='sql'),
    Ej('<p>Ingreso por año, de más antiguo a más nuevo. Columnas: <code>anio</code> e <code>ingreso</code>. '
       'Fíjate en el último año: ¿está completo? (Mira la fecha máxima antes de concluir que las ventas cayeron.)</p>',
       VENTAS + "SELECT ... AS anio, SUM(monto) AS ingreso\nFROM lineas\nGROUP BY anio\nORDER BY anio;",
       VENTAS + "SELECT strftime('%Y', fecha) AS anio, SUM(monto) AS ingreso\nFROM lineas\nGROUP BY anio\nORDER BY anio;",
       "strftime('%Y', fecha) saca el año como texto.", tipo='sql', orden=True),
    Ej('<p>¿Qué categorías mueven el negocio? Para cada <code>categoria</code> da su <code>ingreso</code> y su <code>pct</code> '
       '(porcentaje del ingreso total, redondeado a 1 decimal), de mayor a menor ingreso.</p>',
       VENTAS + "SELECT categoria, SUM(monto) AS ingreso,\n       ... AS pct\nFROM lineas\nGROUP BY categoria\nORDER BY ingreso DESC;",
       VENTAS + "SELECT categoria, SUM(monto) AS ingreso,\n       ROUND(100.0 * SUM(monto) / (SELECT SUM(monto) FROM lineas), 1) AS pct\n"
                "FROM lineas\nGROUP BY categoria\nORDER BY ingreso DESC;",
       'Divide por una subconsulta escalar: (SELECT SUM(monto) FROM lineas). Usa 100.0 para no dividir enteros.', tipo='sql', orden=True),
    Ej('<p><b>Ticket promedio</b> por región: primero el monto total de cada pedido, después el promedio por región. '
       'Muestra solo regiones con al menos 30 pedidos (con menos, el promedio es ruido). Columnas: <code>region</code>, '
       '<code>pedidos</code>, <code>ticket</code> (redondeado a entero), de mayor a menor ticket.</p>',
       VENTAS + """, por_pedido AS (
    SELECT pedido_id, cliente_id, SUM(monto) AS total
    FROM lineas
    GROUP BY pedido_id, cliente_id
)
SELECT c.region, COUNT(*) AS pedidos, ROUND(AVG(pp.total)) AS ticket
FROM por_pedido pp
JOIN clientes c ON c.id = pp.cliente_id
GROUP BY c.region
-- falta el filtro de grupos
ORDER BY ticket DESC;""",
       VENTAS + """, por_pedido AS (
    SELECT pedido_id, cliente_id, SUM(monto) AS total
    FROM lineas
    GROUP BY pedido_id, cliente_id
)
SELECT c.region, COUNT(*) AS pedidos, ROUND(AVG(pp.total)) AS ticket
FROM por_pedido pp
JOIN clientes c ON c.id = pp.cliente_id
GROUP BY c.region
HAVING COUNT(*) >= 30
ORDER BY ticket DESC;""",
       'Para filtrar grupos se usa HAVING, no WHERE.', tipo='sql', orden=True),
    Ej('<p>¿Vuelven los clientes? Entre los clientes con al menos una compra válida, calcula <code>con_compra</code>, '
       '<code>recurrentes</code> (2 o más pedidos) y <code>pct</code> (porcentaje de recurrentes, 1 decimal).</p>',
       VENTAS + """, por_cliente AS (
    SELECT cliente_id, COUNT(DISTINCT pedido_id) AS n
    FROM lineas
    GROUP BY cliente_id
)
SELECT COUNT(*) AS con_compra,
       ... AS recurrentes,
       ... AS pct
FROM por_cliente;""",
       VENTAS + """, por_cliente AS (
    SELECT cliente_id, COUNT(DISTINCT pedido_id) AS n
    FROM lineas
    GROUP BY cliente_id
)
SELECT COUNT(*) AS con_compra,
       SUM(CASE WHEN n >= 2 THEN 1 ELSE 0 END) AS recurrentes,
       ROUND(100.0 * SUM(CASE WHEN n >= 2 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct
FROM por_cliente;""",
       'SUM(CASE WHEN n >= 2 THEN 1 ELSE 0 END) cuenta los que cumplen.', tipo='sql'),
    Ej('<p>Para el gráfico del informe: ingreso de cada mes de 2025 y el <b>acumulado del año</b>. Columnas <code>mes</code> '
       "(formato <code>'2025-01'</code>), <code>ingreso</code> y <code>acumulado</code>, en orden de mes.</p>",
       VENTAS + """, mensual AS (
    SELECT strftime('%Y-%m', fecha) AS mes, SUM(monto) AS ingreso
    FROM lineas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT mes, ingreso, ... AS acumulado
FROM mensual
ORDER BY mes;""",
       VENTAS + """, mensual AS (
    SELECT strftime('%Y-%m', fecha) AS mes, SUM(monto) AS ingreso
    FROM lineas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT mes, ingreso, SUM(ingreso) OVER (ORDER BY mes) AS acumulado
FROM mensual
ORDER BY mes;""",
       'SUM(ingreso) OVER (ORDER BY mes) suma desde el primer mes hasta el actual.', tipo='sql', orden=True),
], lab=True, fin='Ya tienes el informe completo. Escríbelo en tres frases: cuánto vende la tienda, qué categoría pesa más y qué '
               'porcentaje de clientes vuelve. Y una advertencia: el último año tiene meses que todavía no terminan.')

# ---------------------------------------------------------------- Lab 2: pandas
BASE2 = "df = pd.read_csv('estudiantes.csv')\n"
lab2 = Lec('lab-estudiantes', 'Explorar y limpiar datos de estudiantes', 'Faltantes, imputación con criterio y brechas por quintil',
           'Básico', [
    intro('Un centro de estudios quiere saber cuánto pesa el origen socioeconómico en el puntaje PAES de matemáticas y en la '
          'decisión de postular a la universidad. Antes de responder hay que revisar y limpiar los datos.',
          'isna, groupby, transform, pivot_table y una decisión de limpieza que hay que justificar.',
          '<b>Limpiar no es borrar lo que molesta.</b> Cada decisión (borrar, imputar o dejar el faltante) cambia los resultados. '
          'Aquí la tomas mirando si los faltantes se reparten al azar o no.'),
    *pasos(BASE2, [
        dict(texto='<p>¿Qué columnas tienen datos faltantes y cuántos? Calcula <code>faltantes</code>, el número de faltantes de '
                   'cada columna; la última línea deja solo las que tienen alguno.</p>',
             ini='faltantes = ...\n', sol='faltantes = df.isna().sum()\n', fin='resultado = faltantes[faltantes > 0]',
             pista='df.isna() marca con True cada faltante; .sum() los cuenta por columna.'),
        dict(texto='<p>Antes de imputar, mira <b>quién</b> tiene faltantes. Calcula la proporción de <code>horas_estudio</code> '
                   'faltante en cada <code>quintil</code>. Si fuera parecida en todos, los faltantes no dependerían del quintil (eso no prueba que sean al azar respecto de todo lo demás).</p>',
             ini='tasa_faltante = ...\n', sol="tasa_faltante = df['horas_estudio'].isna().groupby(df['quintil']).mean()\n",
             fin='resultado = tasa_faltante', pista="df['horas_estudio'].isna().groupby(df['quintil']).mean()"),
        dict(texto='<p>La proporción de faltantes va de 5 % a 7 % según el quintil, una diferencia chica que bien puede ser azar. Lo que pesa más es que las horas de estudio '
                   'sí cambian con el quintil (la mediana sube de 5,3 a 7,0): imputar con la mediana <b>general</b> acercaría a todos al centro y achicaría esa diferencia. Crea <code>horas_imp</code>: igual a <code>horas_estudio</code>, pero donde falta pon la '
                   'mediana <b>de su quintil</b>. Guarda en <code>resultado</code> el promedio de <code>horas_imp</code>.</p>',
             ini="df['horas_imp'] = ...\n",
             sol="df['horas_imp'] = df['horas_estudio'].fillna(df.groupby('quintil')['horas_estudio'].transform('median'))\n",
             fin="resultado = df['horas_imp'].mean()",
             pista="transform('median') devuelve la mediana del grupo en cada fila; úsala dentro de fillna."),
        dict(texto='<p>Ahora la primera pregunta: promedio de <code>paes_mat</code> por <code>quintil</code>. Los 41 puntajes '
                   'faltantes <b>no</b> se imputan: inventar el resultado que quieres explicar distorsiona la respuesta. pandas los '
                   'ignora solo al promediar.</p>',
             ini='brecha = ...\n', sol="brecha = df.groupby('quintil')['paes_mat'].mean()\n", fin='resultado = brecha',
             pista="df.groupby('quintil')['paes_mat'].mean()"),
        dict(texto='<p>Segunda pregunta: tasa de postulación (<code>postula</code>) por quintil (filas) y según si fue a preuniversitario '
                   '(<code>preu</code>, columnas). Usa <code>pivot_table</code>.</p>',
             ini='tabla = ...\n', sol="tabla = df.pivot_table(index='quintil', columns='preu', values='postula', aggfunc='mean')\n",
             fin='resultado = tabla', pista="df.pivot_table(index='quintil', columns='preu', values='postula', aggfunc='mean')"),
        dict(texto='<p>El número para el titular: ¿cuántos <b>puntos porcentuales</b> más postula el quintil 5 que el 1? '
                   'Redondea a 1 decimal.</p>',
             ini='tasa = df.groupby(\'quintil\')[\'postula\'].mean()\n', sol="tasa = df.groupby('quintil')['postula'].mean()\n",
             fin='resultado = round(100 * (tasa[5] - tasa[1]), 1)' , pista='Ya está casi listo: revisa que la resta sea quintil 5 menos quintil 1.'),
    ]),
], lab=True, fin='Ojo con cómo lo cuentas: esto describe una brecha, no prueba que el quintil la cause. El quintil va junto con el '
               'colegio, el preuniversitario y mucho más. Para separar causas ve los laboratorios de inferencia causal.')
# El último paso ya viene casi resuelto; se le quita la línea final para que haya algo que hacer.
_u = lab2.partes[-1]
_u.inicial = _u.inicial.replace('resultado = round(100 * (tasa[5] - tasa[1]), 1)', 'resultado = ...')

# ---------------------------------------------------------------- Lab 3: A/B
BASE3 = "from scipy import stats\nab = pd.read_csv('ab_boton.csv')\n"
lab3 = Lec('lab-ab', 'Analizar un experimento A/B de principio a fin', 'Chequeo de asignación, intervalos, prueba z y bootstrap',
           'Intermedio', [
    intro('La tienda probó un botón de compra nuevo: a cada visitante le tocó al azar el botón antiguo (<code>control</code>) o el '
          'nuevo (<code>tratamiento</code>). ¿Conviene cambiarlo?',
          'chequeo de razón de muestras, diferencia de proporciones con intervalo, prueba z, bootstrap y análisis por segmento.',
          'El orden importa: <b>primero</b> se revisa que el experimento esté sano, <b>después</b> se mira el efecto. '
          'Un experimento con la asignación rota no se arregla con estadística.'),
    *pasos(BASE3, [
        dict(texto='<p><b>Chequeo de asignación (SRM).</b> Se diseñó 50/50. Cuenta usuarios por grupo y usa '
                   '<code>stats.chisquare</code> para probar si la diferencia de tamaños es compatible con el azar. '
                   'Guarda el valor p. Si fuera menor que 0,01, habría que parar e investigar.</p>',
             ini="n = ab['grupo'].value_counts()\np_srm = ...\n", sol="n = ab['grupo'].value_counts()\np_srm = stats.chisquare(n).pvalue\n",
             fin='resultado = p_srm', pista='Sin esperados, chisquare asume que todos los grupos deberían ser iguales.'),
        dict(texto='<p>Tasa de conversión (<code>convirtio</code>) por grupo.</p>',
             ini='conv = ...\n', sol="conv = ab.groupby('grupo')['convirtio'].mean()\n", fin='resultado = conv',
             pista="ab.groupby('grupo')['convirtio'].mean()"),
        dict(texto='<p>Diferencia <code>tratamiento − control</code> con su intervalo de 95 %: '
                   '<code>ee = √(p₁(1−p₁)/n₁ + p₀(1−p₀)/n₀)</code> y <code>dif ± 1,96·ee</code>. '
                   'Guarda la lista <code>[dif, li, ls]</code>.</p>',
             ini="p1, p0 = conv['tratamiento'], conv['control']\nn1, n0 = n['tratamiento'], n['control']\ndif = p1 - p0\nee = ...\n",
             sol="p1, p0 = conv['tratamiento'], conv['control']\nn1, n0 = n['tratamiento'], n['control']\ndif = p1 - p0\n"
                 "ee = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)\n",
             fin='resultado = [dif, dif - 1.96 * ee, dif + 1.96 * ee]', pista='np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)', orden=True),
        dict(texto='<p>Prueba z de dos colas. Bajo la hipótesis nula las dos tasas son iguales, así que el error estándar usa la tasa '
                   '<b>combinada</b> <code>p = (conversiones totales) / (usuarios totales)</code>: '
                   '<code>ee₀ = √(p(1−p)(1/n₁ + 1/n₀))</code>. Guarda el valor p.</p>',
             ini="p = ab['convirtio'].mean()\nee0 = ...\nz = dif / ee0\np_valor = ...\n",
             sol="p = ab['convirtio'].mean()\nee0 = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))\nz = dif / ee0\n"
                 "p_valor = 2 * stats.norm.sf(abs(z))\n",
             fin='resultado = p_valor', pista='2 * stats.norm.sf(abs(z)) da el área de las dos colas.'),
        dict(texto='<p>El negocio también mira el <b>gasto por usuario</b> (incluye ceros), que es muy asimétrico. En vez de suponer '
                   'normalidad, usa <b>bootstrap</b>: 2.000 veces remuestrea cada grupo con reposición y guarda la diferencia de medias. '
                   'Usa <code>rng = np.random.default_rng(1)</code> y, en cada vuelta, remuestrea primero el tratamiento y luego el control. '
                   'Guarda el intervalo de percentiles 2,5 y 97,5.</p>',
             ini="g1 = ab.loc[ab['grupo'] == 'tratamiento', 'gasto'].to_numpy()\ng0 = ab.loc[ab['grupo'] == 'control', 'gasto'].to_numpy()\n"
                 "rng = np.random.default_rng(1)\ndifs = []\nfor _ in range(2000):\n    ...\nic = np.percentile(difs, [2.5, 97.5])\n",
             sol="g1 = ab.loc[ab['grupo'] == 'tratamiento', 'gasto'].to_numpy()\ng0 = ab.loc[ab['grupo'] == 'control', 'gasto'].to_numpy()\n"
                 "rng = np.random.default_rng(1)\ndifs = []\nfor _ in range(2000):\n"
                 "    difs.append(rng.choice(g1, len(g1)).mean() - rng.choice(g0, len(g0)).mean())\n"
                 "ic = np.percentile(difs, [2.5, 97.5])\n",
             fin='resultado = ic', pista='rng.choice(g1, len(g1)) remuestrea con reposición (es el valor por defecto).', orden=True, rt=0.02),
        dict(texto='<p>Por último, ¿funciona igual en celular y en computador? Calcula la diferencia de conversión '
                   '(<code>tratamiento − control</code>) dentro de cada <code>dispositivo</code>. Cuidado: mirar muchos segmentos hasta '
                   'encontrar uno "significativo" es pescar; esto se reporta como exploración, no como hallazgo.</p>',
             ini="tasas = ab.pivot_table(index='dispositivo', columns='grupo', values='convirtio', aggfunc='mean')\npor_disp = ...\n",
             sol="tasas = ab.pivot_table(index='dispositivo', columns='grupo', values='convirtio', aggfunc='mean')\n"
                 "por_disp = tasas['tratamiento'] - tasas['control']\n",
             fin='resultado = por_disp', pista="tasas['tratamiento'] - tasas['control']"),
    ]),
], lab=True, fin='Tu recomendación debería decir: la asignación está sana; la conversión sube cerca de 1 punto, pero el intervalo '
               'incluye el cero (p ≈ 0,06), así que no es concluyente al 5 %; el gasto por usuario sí sube con un intervalo positivo; y que la diferencia entre dispositivos es exploratoria y habría que confirmarla con otro experimento.')

# ---------------------------------------------------------------- Lab 4: tutorías
BASE4 = "t = pd.read_csv('tutorias.csv')\n"
lab4 = Lec('lab-tutorias', '¿Funcionan las tutorías? Un estudio observacional', 'Confusión, balance, regresión y ponderación por propensión',
           'Intermedio', [
    intro('Un programa ofreció tutorías y cada estudiante <b>decidió</b> si ir. Los que fueron sacaron más puntaje. '
          '¿Cuánto de esa diferencia es efecto de la tutoría y cuánto es que fueron los más motivados?',
          'diferencia ingenua, balance de covariables, regresión con controles, puntaje de propensión e IPW.',
          'Estos datos son sintéticos y por eso conocemos el efecto verdadero (lo verás al final). En un estudio real no lo sabrías: '
          'todo depende de haber medido los confusores importantes.'),
    *pasos(BASE4, [
        dict(texto='<p>Diferencia ingenua: promedio de <code>puntaje_final</code> de quienes fueron a tutoría menos el de quienes no.</p>',
             ini='ingenua = ...\n', sol="m = t.groupby('tutoria')['puntaje_final'].mean()\ningenua = m[1] - m[0]\n",
             fin='resultado = ingenua', pista="t.groupby('tutoria')['puntaje_final'].mean() y resta los dos valores."),
        dict(texto='<p><b>Balance.</b> ¿Se parecen los dos grupos antes del programa? Para <code>quintil</code>, '
                   '<code>puntaje_previo</code> y <code>motivacion</code> calcula la <b>diferencia estandarizada de medias</b>: '
                   '<code>(media₁ − media₀) / √((var₁ + var₀)/2)</code>. Más de 0,1 en valor absoluto se considera desbalance.</p>',
             ini="covs = ['quintil', 'puntaje_previo', 'motivacion']\ng = t.groupby('tutoria')[covs]\nmed, var = g.mean(), g.var()\ndme = ...\n",
             sol="covs = ['quintil', 'puntaje_previo', 'motivacion']\ng = t.groupby('tutoria')[covs]\nmed, var = g.mean(), g.var()\n"
                 "dme = (med.loc[1] - med.loc[0]) / np.sqrt((var.loc[1] + var.loc[0]) / 2)\n",
             fin='resultado = dme', pista='med.loc[1] es la fila de quienes fueron; todo es por columna, sin ciclos.'),
        dict(texto='<p>Con desbalance en las tres, compara "manzanas con manzanas" con una regresión: '
                   '<code>puntaje_final ~ tutoria + quintil + puntaje_previo + motivacion</code>. Usa '
                   '<code>np.linalg.lstsq</code> con una columna de unos y guarda el coeficiente de <code>tutoria</code>.</p>',
             ini="X = np.column_stack([np.ones(len(t)), t['tutoria'], t[covs]])\nbeta = ...\n",
             sol="X = np.column_stack([np.ones(len(t)), t['tutoria'], t[covs]])\nbeta = np.linalg.lstsq(X, t['puntaje_final'], rcond=None)[0]\n",
             fin='resultado = beta[1]', pista="np.linalg.lstsq(X, t['puntaje_final'], rcond=None)[0] devuelve los coeficientes."),
        dict(texto='<p>Otra estrategia, que no supone una relación lineal con el resultado: el <b>puntaje de propensión</b>, la '
                   'probabilidad de ir a tutoría dadas las covariables. Ajusta una regresión logística (<code>max_iter=1000</code>) y '
                   'revisa el <b>soporte común</b>: guarda la proporción de estudiantes con propensión entre 0,05 y 0,95.</p>',
             ini="from sklearn.linear_model import LogisticRegression\nps_mod = LogisticRegression(max_iter=1000).fit(t[covs], t['tutoria'])\n"
                 "ps = ...\nsoporte = ...\n",
             sol="from sklearn.linear_model import LogisticRegression\nps_mod = LogisticRegression(max_iter=1000).fit(t[covs], t['tutoria'])\n"
                 "ps = ps_mod.predict_proba(t[covs])[:, 1]\nsoporte = ((ps > 0.05) & (ps < 0.95)).mean()\n",
             fin='resultado = soporte', pista='predict_proba(...)[:, 1] es la probabilidad de la clase 1.'),
        dict(texto='<p><b>Ponderación por propensión (IPW).</b> Quien fue a tutoría pesa <code>1/ps</code> y quien no, '
                   '<code>1/(1−ps)</code>: así cada grupo "representa" a toda la población. Estima el efecto como la diferencia de '
                   'promedios ponderados (<code>np.average</code> con <code>weights</code>).</p>',
             ini="T, Y = t['tutoria'].to_numpy(), t['puntaje_final'].to_numpy()\nw = ...\nipw = ...\n",
             sol="T, Y = t['tutoria'].to_numpy(), t['puntaje_final'].to_numpy()\nw = np.where(T == 1, 1 / ps, 1 / (1 - ps))\n"
                 "ipw = np.average(Y[T == 1], weights=w[T == 1]) - np.average(Y[T == 0], weights=w[T == 0])\n",
             fin='resultado = ipw', pista='np.where(T == 1, 1 / ps, 1 / (1 - ps)) arma los pesos.'),
        dict(texto='<p>El efecto verdadero con que se generaron estos datos es <b>+20 puntos</b>. Guarda la lista '
                   '<code>[ingenua, regresión, ipw]</code> redondeada a 1 decimal y compárala.</p>',
             ini='resumen = ...\n', sol='resumen = [round(ingenua, 1), round(beta[1], 1), round(ipw, 1)]\n',
             fin='resultado = resumen', pista='round(x, 1) para cada uno, en ese orden.', orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='La diferencia ingenua casi triplica el efecto: mezcla la tutoría con la motivación y el puntaje previo. Ajustando '
               'por los confusores medidos, los dos métodos se acercan a +20. Si existiera un confusor que no mediste, ninguno de '
               'los dos lo arreglaría: eso se discute, no se calcula.')

# ---------------------------------------------------------------- Lab 5: ML
BASE5 = """from sklearn.model_selection import train_test_split
df = pd.read_csv('estudiantes.csv')
num = ['quintil', 'asistencia', 'preu', 'nem', 'paes_lec', 'horas_estudio']
cat = ['dependencia']
X, y = df[num + cat], df['postula']
"""
lab5 = Lec('lab-ml', 'Un modelo de clasificación de punta a punta', 'Separar, línea base, pipeline, ajuste en validación, umbral y prueba final',
           'Avanzado', [
    intro('Un programa de orientación quiere detectar temprano a quienes probablemente <b>no</b> postularán a la universidad, para '
          'ofrecerles apoyo. Construye el modelo y entrega una estimación honesta de cuánto va a funcionar.',
          'train/validación/prueba estratificado, línea base, Pipeline con imputación y one-hot sin fugas, comparación de modelos, '
          'elección de umbral y una sola evaluación final.',
          '<b>La prueba se toca una vez, en el último paso.</b> Todo lo que elijas (modelo, profundidad, umbral) se elige con '
          'validación. Si miras la prueba para decidir, tu número final deja de ser creíble.'),
    *pasos(BASE5, [
        dict(texto='<p>Divide en 60 % entrenamiento, 20 % validación y 20 % prueba, estratificando por <code>y</code>: primero separa '
                   'la prueba (<code>test_size=0.2</code>), luego del resto la validación (<code>test_size=0.25</code>), ambos con '
                   '<code>random_state=0</code>. Guarda los tres tamaños.</p>',
             ini='X_resto, X_te, y_resto, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)\nX_tr, X_va, y_tr, y_va = ...\n',
             sol='X_resto, X_te, y_resto, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)\n'
                 'X_tr, X_va, y_tr, y_va = train_test_split(X_resto, y_resto, test_size=0.25, random_state=0, stratify=y_resto)\n',
             fin='resultado = [len(X_tr), len(X_va), len(X_te)]', pista='Estratifica la segunda división por y_resto.', orden=True),
        dict(texto='<p><b>Línea base:</b> la exactitud (accuracy) en validación de predecir siempre la clase más común del '
                   'entrenamiento. Cualquier modelo tiene que ganarle a esto.</p>',
             ini='clase_comun = ...\nbase = ...\n', sol='clase_comun = y_tr.mode()[0]\nbase = (y_va == clase_comun).mean()\n',
             fin='resultado = base', pista='y_tr.mode()[0] y compara con y_va.'),
        dict(texto='<p>Arma un <code>Pipeline</code>: a las numéricas, imputar con la mediana y estandarizar; a <code>dependencia</code>, '
                   'one-hot. Luego regresión logística (<code>max_iter=1000</code>). Al ir dentro del pipeline, la mediana y la escala se '
                   'aprenden <b>solo del entrenamiento</b>: no hay fuga. Ajusta y guarda el AUC en validación.</p>',
             ini="""from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
    (OneHotEncoder(handle_unknown='ignore'), cat))
logit = make_pipeline(prep, LogisticRegression(max_iter=1000))
...
auc_logit = ...
""",
             sol="""from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
    (OneHotEncoder(handle_unknown='ignore'), cat))
logit = make_pipeline(prep, LogisticRegression(max_iter=1000))
logit.fit(X_tr, y_tr)
auc_logit = roc_auc_score(y_va, logit.predict_proba(X_va)[:, 1])
""",
             fin='resultado = auc_logit', pista='logit.fit(X_tr, y_tr) y roc_auc_score(y_va, logit.predict_proba(X_va)[:, 1]).'),
        dict(texto='<p>¿Le gana un bosque aleatorio? Prueba <code>max_depth</code> 3, 5, 8 y 12 (con <code>n_estimators=100</code>, '
                   '<code>random_state=0</code>, reusando <code>prep</code>) y guarda la lista de AUC en <b>validación</b>, en ese orden.</p>',
             ini="from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.base import clone\naucs_rf = []\nfor d in [3, 5, 8, 12]:\n"
                 "    rf = make_pipeline(clone(prep), RandomForestClassifier(n_estimators=100, max_depth=d, random_state=0))\n    ...\n",
             sol="from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.base import clone\naucs_rf = []\nfor d in [3, 5, 8, 12]:\n"
                 "    rf = make_pipeline(clone(prep), RandomForestClassifier(n_estimators=100, max_depth=d, random_state=0))\n"
                 "    rf.fit(X_tr, y_tr)\n    aucs_rf.append(roc_auc_score(y_va, rf.predict_proba(X_va)[:, 1]))\n",
             fin='resultado = aucs_rf', pista='Dentro del ciclo: rf.fit(X_tr, y_tr) y append del AUC en validación.', orden=True),
        dict(texto='<p>El mejor bosque supera a la logística por menos de 0,01 de AUC: es ruido. Ante un empate, gana el modelo más simple y explicable, así que se queda la logística. Ahora el '
                   '<b>umbral</b>: 0,5 no tiene nada de especial. Busca en validación el umbral entre 0,10 y 0,89 (de a 0,01) que '
                   'maximiza el F1 de la clase "no postula" (la que nos interesa detectar).</p>',
             ini="from sklearn.metrics import f1_score\np_no = logit.predict_proba(X_va)[:, 0]   # probabilidad de NO postular\n"
                 "umbrales = np.round(np.arange(0.10, 0.90, 0.01), 2)\nf1s = [f1_score(y_va == 0, p_no >= u) for u in umbrales]\numbral = ...\n",
             sol="from sklearn.metrics import f1_score\np_no = logit.predict_proba(X_va)[:, 0]   # probabilidad de NO postular\n"
                 "umbrales = np.round(np.arange(0.10, 0.90, 0.01), 2)\nf1s = [f1_score(y_va == 0, p_no >= u) for u in umbrales]\n"
                 "umbral = umbrales[int(np.argmax(f1s))]\n",
             fin='resultado = umbral', pista='umbrales[np.argmax(f1s)]'),
        dict(texto='<p><b>Evaluación final, una sola vez.</b> Con el modelo y el umbral elegidos, calcula en la <b>prueba</b> el AUC '
                   '(para "no postula") y el F1 de la clase "no postula". Guarda <code>[auc, f1]</code>. Ese es el número que se '
                   'reporta, aunque sea peor que en validación.</p>',
             ini="p_no_te = logit.predict_proba(X_te)[:, 0]\nauc_te = ...\nf1_te = ...\n",
             sol="p_no_te = logit.predict_proba(X_te)[:, 0]\nauc_te = roc_auc_score(y_te == 0, p_no_te)\nf1_te = f1_score(y_te == 0, p_no_te >= umbral)\n",
             fin='resultado = [auc_te, f1_te]', pista='Igual que en validación, pero con X_te, y_te y el umbral que ya elegiste.', orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tu informe: línea base, modelo elegido y por qué, umbral y su lógica, y el desempeño en prueba. Si quisieras usar '
               'todos los datos, podrías reentrenar con entrenamiento + validación con las mismas decisiones, pero el número que '
               'reportas sigue siendo el de la prueba.')

# ---------------------------------------------------------------- Lab 6: regresión discontinua
BASE6 = "b = pd.read_csv('beca_corte.csv')\ncorte = 700\n"
lab6 = Lec('lab-rd', 'Una beca con puntaje de corte: regresión discontinua', 'Discontinuidad nítida, ventanas, sensibilidad y placebo',
           'Avanzado', [
    intro('Una beca se entrega a quienes sacan 700 puntos o más. ¿Aumenta la probabilidad de seguir en segundo año '
          '(<code>sigue_2do_anio</code>)? Quien sacó 701 y quien sacó 699 son casi iguales, salvo por la beca: esa es la idea.',
          'verificar la regla de asignación, estimación lineal local, sensibilidad al ancho de ventana y prueba placebo.'),
    *pasos(BASE6, [
        dict(texto='<p>¿La regla se cumple siempre (discontinuidad <b>nítida</b>)? Guarda la proporción de filas en que '
                   '<code>beca</code> coincide con <code>puntaje ≥ 700</code>.</p>',
             ini='cumple = ...\n', sol="cumple = (b['beca'] == (b['puntaje'] >= corte)).mean()\n", fin='resultado = cumple',
             pista="(b['beca'] == (b['puntaje'] >= corte)).mean()"),
        dict(texto='<p>La comparación ingenua: tasa de <code>sigue_2do_anio</code> con beca menos sin beca. Mezcla el efecto de la '
                   'beca con que los becados tienen más puntaje.</p>',
             ini='ingenua = ...\n', sol="m = b.groupby('beca')['sigue_2do_anio'].mean()\ningenua = m[1] - m[0]\n", fin='resultado = ingenua',
             pista="b.groupby('beca')['sigue_2do_anio'].mean()"),
        dict(texto='<p><b>Lineal local.</b> Usa solo puntajes a 50 puntos o menos del corte. Con <code>x = puntaje − 700</code> y '
                   '<code>D = beca</code>, ajusta <code>y ~ 1 + D + x + D·x</code> (una recta a cada lado). El coeficiente de '
                   '<code>D</code> es el salto en el corte. Completa la función y guarda la estimación con ventana 50.</p>',
             ini="def salto(datos, c, h):\n    v = datos[(datos['puntaje'] - c).abs() <= h]\n    x = v['puntaje'] - c\n"
                 "    D = (v['puntaje'] >= c).astype(float)\n    X = ...\n    return np.linalg.lstsq(X, v['sigue_2do_anio'], rcond=None)[0][1]\n",
             sol="def salto(datos, c, h):\n    v = datos[(datos['puntaje'] - c).abs() <= h]\n    x = v['puntaje'] - c\n"
                 "    D = (v['puntaje'] >= c).astype(float)\n    X = np.column_stack([np.ones(len(v)), D, x, D * x])\n"
                 "    return np.linalg.lstsq(X, v['sigue_2do_anio'], rcond=None)[0][1]\n",
             fin='resultado = salto(b, corte, 50)', pista='np.column_stack([np.ones(len(v)), D, x, D * x]); D va en la segunda columna.'),
        dict(texto='<p><b>Sensibilidad.</b> Una ventana chica tiene poco sesgo pero mucho ruido; una grande, al revés. Calcula el salto '
                   'con ventanas 25, 50, 100 y 200 y guarda la lista. Si cambiara mucho, la conclusión sería frágil.</p>',
             ini='sens = ...\n', sol='sens = [salto(b, corte, h) for h in [25, 50, 100, 200]]\n', fin='resultado = sens',
             pista='Una lista por comprensión con la función salto.', orden=True),
        dict(texto='<p><b>Placebo.</b> Si el método es bueno, no debería encontrar un salto donde no hay beca. Usa solo a quienes '
                   '<b>no</b> tienen beca (puntaje bajo 700), finge un corte en 650 y estima el salto con ventana 50. '
                   'Debería ser cercano a cero.</p>',
             ini="sin_beca = b[b['puntaje'] < corte]\nplacebo = ...\n", sol="sin_beca = b[b['puntaje'] < corte]\nplacebo = salto(sin_beca, 650, 50)\n",
             fin='resultado = placebo', pista='Es la misma función con otros datos y otro corte.'),
    ]),
], lab=True, fin='El efecto que estimaste vale <b>en el corte</b>: para estudiantes cerca de 700 puntos. No dice cuánto ayudaría la '
               'beca a alguien con 500. En estos datos sintéticos el efecto verdadero es +0,10 en la probabilidad de seguir: compáralo con tus estimaciones.')

# ---------------------------------------------------------------- Lab 7: diferencias en diferencias
BASE7 = "c = pd.read_csv('programa_comunas.csv')\n"
lab7 = Lec('lab-did', 'Un programa en comunas: diferencias en diferencias', 'Tabla 2×2, tendencias paralelas, efectos fijos y placebo',
           'Avanzado', [
    intro('Desde 2021, diez comunas aplicaron un programa de cuidados. ¿Bajó su tasa de hospitalizaciones evitables '
          '(<code>tasa_evitables</code>, por 1.000 adultos mayores)? Las otras diez comunas sirven de comparación.',
          'tabla 2×2, estimador de diferencias en diferencias, revisión de tendencias previas, regresión con efectos fijos y placebo.',
          'El supuesto clave es que, sin programa, las comunas tratadas habrían seguido la <b>misma tendencia</b> que las de control. '
          'No se puede probar, pero sí revisar que antes de 2021 se movían en paralelo.'),
    *pasos(BASE7, [
        dict(texto='<p>Tabla 2×2: promedio de <code>tasa_evitables</code> con filas <code>tratada</code> y columnas <code>post</code>.</p>',
             ini='t22 = ...\n', sol="t22 = c.pivot_table(index='tratada', columns='post', values='tasa_evitables', aggfunc='mean')\n",
             fin='resultado = t22', pista="c.pivot_table(index='tratada', columns='post', values='tasa_evitables', aggfunc='mean')"),
        dict(texto='<p>El estimador: (cambio de las tratadas) − (cambio de las de control).</p>',
             ini='did = ...\n', sol='did = (t22.loc[1, 1] - t22.loc[1, 0]) - (t22.loc[0, 1] - t22.loc[0, 0])\n', fin='resultado = did',
             pista='t22.loc[fila, columna]; fila = tratada, columna = post.'),
        dict(texto='<p><b>Tendencias previas.</b> Para cada año antes de 2021, calcula la diferencia de promedios tratadas − control. '
                   'Después ajusta una recta a esa diferencia en función del año (<code>np.polyfit</code>, grado 1) y guarda la '
                   'pendiente. Cerca de cero significa tendencias paralelas.</p>',
             ini="pre = c[c['post'] == 0]\nbrecha = pre.pivot_table(index='anio', columns='tratada', values='tasa_evitables', aggfunc='mean')\n"
                 "dif = brecha[1] - brecha[0]\npendiente = ...\n",
             sol="pre = c[c['post'] == 0]\nbrecha = pre.pivot_table(index='anio', columns='tratada', values='tasa_evitables', aggfunc='mean')\n"
                 "dif = brecha[1] - brecha[0]\npendiente = np.polyfit(dif.index, dif.to_numpy(), 1)[0]\n",
             fin='resultado = pendiente', pista='np.polyfit(x, y, 1)[0] es la pendiente.', rt=-0.02),
        dict(texto='<p><b>Efectos fijos.</b> La versión en regresión: un intercepto por comuna, uno por año y la variable '
                   '<code>tratada·post</code>. Arma la matriz con <code>pd.get_dummies</code> (quita una categoría de cada uno con '
                   '<code>drop_first=True</code>) y guarda el coeficiente de <code>tratada·post</code>. Debería coincidir con el paso 2 '
                   'porque el panel está balanceado.</p>',
             ini="tp = (c['tratada'] * c['post']).to_numpy(float)\n"
                 "fe = pd.get_dummies(c[['comuna', 'anio']].astype(str), drop_first=True).to_numpy(float)\n"
                 "X = np.column_stack([np.ones(len(c)), tp, fe])\nbeta = ...\n",
             sol="tp = (c['tratada'] * c['post']).to_numpy(float)\n"
                 "fe = pd.get_dummies(c[['comuna', 'anio']].astype(str), drop_first=True).to_numpy(float)\n"
                 "X = np.column_stack([np.ones(len(c)), tp, fe])\nbeta = np.linalg.lstsq(X, c['tasa_evitables'], rcond=None)[0]\n",
             fin='resultado = beta[1]', pista="np.linalg.lstsq(X, c['tasa_evitables'], rcond=None)[0][1]"),
        dict(texto='<p><b>Placebo en el tiempo.</b> Toma solo los años 2015 a 2020 (sin programa), finge que empezó en 2018 y calcula '
                   'el mismo estimador 2×2. Si saliera grande, la comparación no sería confiable.</p>',
             ini="p = c[c['anio'] <= 2020].copy()\np['post_falso'] = (p['anio'] >= 2018).astype(int)\nplacebo = ...\n",
             sol="p = c[c['anio'] <= 2020].copy()\np['post_falso'] = (p['anio'] >= 2018).astype(int)\n"
                 "q = p.pivot_table(index='tratada', columns='post_falso', values='tasa_evitables', aggfunc='mean')\n"
                 "placebo = (q.loc[1, 1] - q.loc[1, 0]) - (q.loc[0, 1] - q.loc[0, 0])\n",
             fin='resultado = placebo', pista='Repite el paso 1 y 2 con p y la columna post_falso.'),
    ]),
], lab=True, fin='Con tendencias previas paralelas y un placebo cercano a cero, el estimador es creíble. Al reportarlo di que es el '
               'efecto promedio en las comunas que aplicaron el programa, y que con solo 10 comunas tratadas el error estándar '
               'debería agruparse por comuna. (El efecto verdadero en estos datos es −2,5.)')

# ---------------------------------------------------------------- Lab 8: texto
BASE8 = """from sklearn.model_selection import train_test_split
r = pd.read_csv('resenas.csv')
"""
lab8 = Lec('lab-texto', 'Clasificar reseñas de productos', 'Texto a números con TF-IDF, validación, errores y palabras que pesan',
           'Avanzado', [
    intro('La tienda recibe cientos de reseñas y quiere marcar automáticamente las negativas para que alguien las responda. '
          'Construye un clasificador, valídalo y mira dónde se equivoca.',
          'TF-IDF dentro de un pipeline, comparar con una línea base, elegir regularización en validación, matriz de confusión '
          'y leer los coeficientes.'),
    *pasos(BASE8, [
        dict(texto='<p>Separa 60/20/20 estratificando por <code>positiva</code>, como en el laboratorio de ML '
                   '(<code>random_state=0</code>). Guarda la proporción de reseñas positivas en entrenamiento.</p>',
             ini="X, y = r['texto'], r['positiva']\nX_resto, X_te, y_resto, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)\n"
                 "X_tr, X_va, y_tr, y_va = ...\n",
             sol="X, y = r['texto'], r['positiva']\nX_resto, X_te, y_resto, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)\n"
                 "X_tr, X_va, y_tr, y_va = train_test_split(X_resto, y_resto, test_size=0.25, random_state=0, stratify=y_resto)\n",
             fin='resultado = y_tr.mean()', pista='Igual que antes: test_size=0.25 sobre el resto, estratificado por y_resto.'),
        dict(texto='<p>Pipeline <code>TfidfVectorizer</code> (unigramas y bigramas: <code>ngram_range=(1, 2)</code>) + regresión '
                   'logística. El vocabulario se aprende solo del entrenamiento. Prueba <code>C</code> 0,1, 1 y 10 y guarda la lista de '
                   'exactitudes en validación.</p>',
             ini="from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_extraction.text import TfidfVectorizer\n"
                 "from sklearn.linear_model import LogisticRegression\naccs = []\nfor C in [0.1, 1, 10]:\n"
                 "    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=C, max_iter=1000))\n    ...\n",
             sol="from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_extraction.text import TfidfVectorizer\n"
                 "from sklearn.linear_model import LogisticRegression\naccs = []\nfor C in [0.1, 1, 10]:\n"
                 "    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=C, max_iter=1000))\n"
                 "    m.fit(X_tr, y_tr)\n    accs.append(m.score(X_va, y_va))\n",
             fin='resultado = accs', pista='m.fit(X_tr, y_tr) y m.score(X_va, y_va) da la exactitud.', orden=True),
        dict(texto='<p>Quédate con el mejor <code>C</code> de validación (si empatan, el más chico: más regularización). Reentrena con '
                   'ese valor y guarda la <b>matriz de confusión</b> en validación (filas = real, columnas = predicho).</p>',
             ini="from sklearn.metrics import confusion_matrix\nmejor_C = ...\n"
                 "modelo = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=mejor_C, max_iter=1000)).fit(X_tr, y_tr)\n"
                 "cm = ...\n",
             sol="from sklearn.metrics import confusion_matrix\nmejor_C = [0.1, 1, 10][int(np.argmax(accs))]\n"
                 "modelo = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=mejor_C, max_iter=1000)).fit(X_tr, y_tr)\n"
                 "cm = confusion_matrix(y_va, modelo.predict(X_va))\n",
             fin='resultado = cm', pista='np.argmax devuelve el primer máximo, que es el C más chico si empatan.', orden=True),
        dict(texto='<p>¿Qué aprendió? Guarda las 5 palabras o bigramas con coeficiente <b>más negativo</b> (los que más empujan a '
                   '"negativa"), del más negativo al menos.</p>',
             ini="vec, lr = modelo[0], modelo[-1]\npalabras = vec.get_feature_names_out()\ncoef = lr.coef_[0]\nnegativas = ...\n",
             sol="vec, lr = modelo[0], modelo[-1]\npalabras = vec.get_feature_names_out()\ncoef = lr.coef_[0]\n"
                 "negativas = list(palabras[np.argsort(coef)[:5]])\n",
             fin='resultado = negativas', pista='np.argsort(coef) ordena de menor a mayor.', orden=True),
        dict(texto='<p>Una sola vez, la exactitud en <b>prueba</b> del modelo elegido.</p>',
             ini='acc_te = ...\n', sol='acc_te = modelo.score(X_te, y_te)\n', fin='resultado = acc_te', pista='modelo.score(X_te, y_te)'),
    ], pkgs='scikit-learn'),
], lab=True, fin='Mira algunas reseñas mal clasificadas: muchas mezclan una frase buena y una mala. Ese es el límite de contar palabras '
               'sin orden; los modelos de la sección de LLM leen la oración completa.')

SECCION = Seccion(
    'labs', '🧪', 'Laboratorios guiados', 'Proyectos completos paso a paso, de lo básico a lo avanzado',
    'Proyectos completos paso a paso: cargar, limpiar, explorar, modelar o estimar con validación bien hecha e interpretar.',
    '<p>Las lecciones enseñan una herramienta a la vez. Los laboratorios las juntan en un proyecto real, en el orden en que se hace '
    'el trabajo: entender la pregunta, revisar los datos, analizar con el método correcto y contar el resultado sin exagerar.</p>'
    + caja('<b>Cómo funcionan.</b> Cada laboratorio tiene entre 5 y 6 pasos. Un paso se abre cuando resuelves el anterior y trae listo '
           'tu trabajo previo. Si te trabas: Pista, y si sigues trabado, Ver solución. Al final hay una conclusión para comparar con la tuya.')
    + tabla(['laboratorio', 'antes conviene ver'], [
        ['Ventas de una tienda', 'SQL hasta funciones de ventana'], ['Datos de estudiantes', 'pandas básico e intermedio'],
        ['Experimento A/B', 'Estadística: intervalos y pruebas'], ['Tutorías', 'Inferencia causal: confusión y regresión'],
        ['Clasificación', 'Machine learning: validación y métricas'], ['Beca y diferencias en diferencias', 'Inferencia causal: cuasiexperimentos'],
        ['Reseñas', 'Texto: TF-IDF y clasificación']]),
    [lab1, lab2, lab3, lab4, lab5, lab6, lab7, lab8])
