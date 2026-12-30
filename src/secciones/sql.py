"""SQL: el curso antiguo más lecciones avanzadas (recursión, marcos de ventana, costo de índices, modelado dimensional),
problemas tipo control y un laboratorio guiado de cohortes."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, intro_lab)

S = legado('sql')

VENTAS = """WITH ventas AS (
    SELECT p.id AS pedido_id, p.cliente_id, p.fecha, pr.categoria, d.cantidad * pr.precio AS monto
    FROM pedidos p
    JOIN detalle d ON d.pedido_id = p.id
    JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado'
)
"""

# ============================================================ 1. Recursión
rec = Lec('recursivas', 'Consultas recursivas con WITH RECURSIVE', 'Calendarios, jerarquías y recorridos de grafos; cómo termina una recursión', 'Avanzado', [
    ideas('Una CTE recursiva tiene un <b>ancla</b> (las filas de partida) y un <b>paso</b> que produce filas nuevas a partir de las de la vuelta anterior. Se detiene cuando una vuelta no produce nada.',
          'Sirve para tres familias de problemas: <b>generar series</b> (un calendario para rellenar meses sin ventas), <b>recorrer jerarquías</b> (organigramas, categorías dentro de categorías) y <b>recorrer grafos</b> (rutas, amigos de amigos).',
          'La condición de término es responsabilidad tuya. Sin ella, la consulta no termina nunca.'),
    '<h3>Cómo se evalúa</h3>'
    + pre("""WITH RECURSIVE r(col1, col2) AS (
    SELECT ...            -- ancla: se ejecuta una vez
    UNION ALL
    SELECT ... FROM r     -- paso: ve solo las filas nuevas de la vuelta anterior
    WHERE ...             -- condición de término
)
SELECT * FROM r;""")
    + '<p>Si llamamos ' + f('A') + ' al resultado del ancla y ' + f(r'\varphi') + ' al paso, la base calcula ' + f(r'R_0=A') + ', ' + f(r'R_{i+1}=\varphi(R_i)') + ' y entrega '
    + f(r'R=\bigcup_i R_i') + '. Es la misma idea que una iteración de punto fijo: el resultado es el conjunto más chico que contiene al ancla y es cerrado bajo el paso.</p>'
    + formula('Punto fijo de una CTE recursiva', r'R = A \,\cup\, \varphi(R),\qquad R = \bigcup_{i\ge 0} \varphi^{\,i}(A)')
    + deriv('Por qué termina en una jerarquía y cuántas vueltas da', '<p>En un organigrama cada persona tiene a lo más un jefe y no hay ciclos (es un árbol). Si el ancla es la raíz, '
        + f(r'R_i') + ' son exactamente las personas a distancia ' + f('i') + ' de la raíz: cada vuelta baja un nivel. Si la profundidad del árbol es ' + f('h') + ', ' + f(r'R_{h+1}=\varnothing') + ' y la evaluación termina tras ' + f('h+1') + ' vueltas. '
        'Como cada persona aparece en un solo ' + f(r'R_i') + ', el total de filas es el número de personas.</p>'
        '<p>En un <b>grafo con ciclos</b> (A conoce a B y B conoce a A), con <code>UNION ALL</code> las filas se repiten para siempre. Con <code>UNION</code>, SQLite descarta las filas que ya produjo: '
        'como el número de filas distintas posibles es finito, en algún momento una vuelta no agrega nada y se detiene. Ojo: eso solo funciona si las columnas no crecen sin límite (una columna <code>ruta</code> que se alarga hace que cada fila sea nueva).</p>')
    + tabla(['problema', 'ancla', 'paso', 'término'], [
        ['calendario de meses', 'el primer mes', c("date(m, '+1 month')"), c("WHERE m < '2025-12-01'")],
        ['organigrama', 'quien no tiene jefe', 'unir empleados cuyo jefe está en la vuelta anterior', 'se acaba solo (árbol finito)'],
        ['rutas en un grafo', 'el nodo de origen', 'unir aristas que salen del último nodo', 'tope de largo o UNION para no repetir'],
        ['total de un equipo', 'cada jefe como raíz', 'bajar arrastrando la raíz', 'se acaba solo']])
    + ojo('Una recursión sin condición de término se cuelga (y en el navegador congela la página). Prueba primero con un tope generoso, como <code>WHERE nivel &lt; 20</code>, y quítalo cuando estés seguro.')
    + ojo('El <b>calendario</b> es el uso más práctico: un <code>GROUP BY</code> por mes no muestra los meses sin ventas, porque no hay filas que agrupar. Si después calculas promedios o variaciones mes a mes, esos huecos te dan resultados falsos.'),
    demo("""WITH RECURSIVE n(i, cuadrado) AS (
    SELECT 1, 1
    UNION ALL
    SELECT i + 1, (i + 1) * (i + 1) FROM n WHERE i < 10
)
SELECT * FROM n;""", 'Una serie del 1 al 10 con su cuadrado. Cambia el tope y mira cuántas filas salen.', tipo='sql'),
    Ej('<p>Los clientes de Magallanes compran poco. Muestra los pedidos (de cualquier estado) de clientes de <b>Magallanes</b> en cada mes de <b>2025</b>, '
       '<b>incluyendo los meses con cero</b>. Columnas: <code>mes</code> (texto <code>\'2025-01\'</code>) y <code>n</code>, los 12 meses en orden.</p>',
       """WITH RECURSIVE meses(m) AS (
    SELECT '2025-01-01'
    UNION ALL
    SELECT ... FROM meses WHERE ...
),
mag AS (
    SELECT strftime('%Y-%m', p.fecha) AS mes, COUNT(*) AS n
    FROM pedidos p JOIN clientes c ON c.id = p.cliente_id
    WHERE c.region = 'Magallanes'
    GROUP BY mes
)
SELECT strftime('%Y-%m', m) AS mes, ... AS n
FROM meses
LEFT JOIN mag ON mag.mes = strftime('%Y-%m', m)
ORDER BY mes;""",
       """WITH RECURSIVE meses(m) AS (
    SELECT '2025-01-01'
    UNION ALL
    SELECT date(m, '+1 month') FROM meses WHERE m < '2025-12-01'
),
mag AS (
    SELECT strftime('%Y-%m', p.fecha) AS mes, COUNT(*) AS n
    FROM pedidos p JOIN clientes c ON c.id = p.cliente_id
    WHERE c.region = 'Magallanes'
    GROUP BY mes
)
SELECT strftime('%Y-%m', m) AS mes, COALESCE(mag.n, 0) AS n
FROM meses
LEFT JOIN mag ON mag.mes = strftime('%Y-%m', m)
ORDER BY mes;""",
       "El paso es date(m, '+1 month') con WHERE m < '2025-12-01'; los meses sin pedidos quedan NULL tras el LEFT JOIN: COALESCE(mag.n, 0).",
       tipo='sql', orden=True),
    '<p>Sin el calendario, la consulta devolvería solo 5 filas (julio, agosto, octubre, noviembre y diciembre). Un "promedio mensual" calculado sobre esas filas daría 6/5 = 1,2 pedidos por mes, más del doble del verdadero (6/12 = 0,5).</p>',
    Ej('<p>Arma el <b>organigrama</b> completo desde la gerenta: <code>id</code>, <code>nombre</code>, <code>nivel</code> (0 para quien no tiene jefe, 1 para sus reportes directos, etc.) '
       'y <code>ruta</code>, el camino de nombres desde la raíz separados por <code>\' &gt; \'</code> (por ejemplo <code>Paula Reyes &gt; Benja Soto</code>).</p>',
       """WITH RECURSIVE org(id, nombre, nivel, ruta) AS (
    SELECT id, nombre, 0, nombre FROM empleados WHERE jefe_id IS NULL
    UNION ALL
    SELECT ...
)
SELECT * FROM org ORDER BY ruta;""",
       """WITH RECURSIVE org(id, nombre, nivel, ruta) AS (
    SELECT id, nombre, 0, nombre FROM empleados WHERE jefe_id IS NULL
    UNION ALL
    SELECT e.id, e.nombre, o.nivel + 1, o.ruta || ' > ' || e.nombre
    FROM empleados e JOIN org o ON e.jefe_id = o.id
)
SELECT * FROM org ORDER BY ruta;""",
       "En el paso, une empleados e con org o por e.jefe_id = o.id; el nivel es o.nivel + 1 y la ruta o.ruta || ' > ' || e.nombre.", tipo='sql'),
    Ej('<p>¿Cuánto cuesta cada área? Para cada reporte directo de la gerenta (los de nivel 1), calcula cuántas personas tiene su equipo <b>completo</b> (directos e indirectos, incluyéndose) '
       'y la suma de sus sueldos. Columnas: <code>jefe</code>, <code>personas</code>, <code>costo</code>. La idea: en la recursión, arrastra una columna <code>raiz</code> que no cambia al bajar.</p>',
       """WITH RECURSIVE equipo(raiz, id) AS (
    SELECT id, id FROM empleados WHERE jefe_id = 1
    UNION ALL
    SELECT ...
)
SELECT j.nombre AS jefe, COUNT(*) AS personas, SUM(e.sueldo) AS costo
FROM equipo q
JOIN empleados j ON j.id = q.raiz
JOIN empleados e ON e.id = q.id
GROUP BY q.raiz, j.nombre;""",
       """WITH RECURSIVE equipo(raiz, id) AS (
    SELECT id, id FROM empleados WHERE jefe_id = 1
    UNION ALL
    SELECT q.raiz, e.id FROM empleados e JOIN equipo q ON e.jefe_id = q.id
)
SELECT j.nombre AS jefe, COUNT(*) AS personas, SUM(e.sueldo) AS costo
FROM equipo q
JOIN empleados j ON j.id = q.raiz
JOIN empleados e ON e.id = q.id
GROUP BY q.raiz, j.nombre;""",
       'El paso es SELECT q.raiz, e.id FROM empleados e JOIN equipo q ON e.jefe_id = q.id: la raíz se copia tal cual.', tipo='sql'),
    '<p>La tabla <code>equipo(raiz, id)</code> que armaste se llama <b>tabla de clausura</b>: guarda todos los pares (jefe, persona bajo su mando). Con ella, preguntas como '
    '"¿quién está bajo Benja?" o "¿cuál es el sueldo promedio de cada subárbol?" son un simple <code>JOIN</code>. Muchas empresas la materializan para no recalcular la recursión.</p>',
    propuestos([
        ('Escribe la CTE recursiva que genera todos los días de febrero de 2028 y di cuántas filas devuelve. ¿Qué cambia si el tope es <code>WHERE d &lt;= \'2028-02-29\'</code> en vez de <code>WHERE d &lt; \'2028-02-29\'</code>?',
         pre("""WITH RECURSIVE dias(d) AS (
  SELECT '2028-02-01'
  UNION ALL SELECT date(d, '+1 day') FROM dias WHERE d < '2028-02-29'
) SELECT COUNT(*) FROM dias;""")
         + '<p>2028 es bisiesto: 29 filas. La condición se revisa sobre la fila de la vuelta <b>anterior</b>: con <code>&lt;=</code>, la fila del 29 todavía genera el 1 de marzo y salen 30 filas. Es el error de "uno de más" típico de las recursiones.</p>'),
        ('En un árbol de ' + f('n') + ' nodos y profundidad ' + f('h') + ', ¿cuántas filas produce la CTE de clausura (todos los pares ancestro–descendiente, incluyendo cada nodo consigo mismo)? Da las cotas para una cadena y para una estrella.',
         'Cada nodo a profundidad ' + f('d') + ' aparece con sus ' + f('d') + ' ancestros y consigo mismo: ' + f(r'\sum_v (d_v+1)') + ' filas. '
         'En una <b>estrella</b> (raíz y ' + f('n-1') + ' hojas) son ' + f(r'1 + 2(n-1) = 2n-1') + '. En una <b>cadena</b> son ' + f(r'\sum_{d=0}^{n-1}(d+1)=\frac{n(n+1)}{2}') + ': crece cuadrático, y por eso las clausuras de jerarquías muy profundas se vuelven pesadas.'),
        ('Una tabla <code>amistades(a, b)</code> tiene cada amistad en las dos direcciones. Quieres los amigos de amigos de la persona 1 (a distancia exactamente 2). ¿Por qué no basta una recursión con <code>UNION ALL</code>? Propón una consulta que termine.',
         'Con ciclos (1→2→1) <code>UNION ALL</code> no termina. Opciones: (a) sin recursión, un autojoin: <code>SELECT DISTINCT y.b FROM amistades x JOIN amistades y ON y.a = x.b WHERE x.a = 1 AND y.b &lt;&gt; 1 AND y.b NOT IN (SELECT b FROM amistades WHERE a = 1)</code>; '
         '(b) recursión con una columna de distancia y tope <code>WHERE dist &lt; 2</code>, quedándose al final con el mínimo de distancia por persona.'),
    ]),
    check([
        ('¿Qué filas ve el paso recursivo en cada vuelta?', 'Solo las filas producidas en la vuelta anterior, no todo lo acumulado.'),
        ('¿Por qué un GROUP BY por mes puede esconder meses?', 'Porque un mes sin filas no genera ningún grupo; hay que unir con un calendario completo.'),
        ('¿Cuándo UNION (sin ALL) ayuda a que una recursión termine?', 'Cuando el grafo tiene ciclos y las filas no crecen: al descartar repetidas, eventualmente una vuelta no agrega nada.'),
    ]),
])

# ============================================================ 2. Marcos de ventana
marcos = Lec('marcos', 'Ventanas con marcos: ROWS, RANGE y GROUPS', 'Medias móviles, empates, ventanas por tiempo y la trampa de LAST_VALUE', 'Avanzado', [
    ideas('Una función de ventana agregada (' + c('SUM') + ', ' + c('AVG') + ', ' + c('COUNT') + ') se calcula sobre un <b>marco</b>: el conjunto de filas alrededor de la actual que entran al cálculo.',
          '<b>ROWS</b> cuenta filas físicas; <b>RANGE</b> mira el <b>valor</b> de la columna de orden (incluye a todos los empatados); <b>GROUPS</b> cuenta grupos de empatados.',
          'Si pones <code>ORDER BY</code> y no escribes marco, el marco por defecto es <code>RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW</code>: con empates, la fila "actual" incluye a todos sus pares.'),
    pre("""función(...) OVER (
    PARTITION BY ...           -- grupos independientes
    ORDER BY ...               -- orden dentro del grupo
    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW   -- el marco
)""")
    + tabla(['marco', 'qué filas entran', 'uso típico'], [
        [c('ROWS BETWEEN 2 PRECEDING AND CURRENT ROW'), 'la fila actual y las 2 anteriores', 'media móvil de 3 períodos'],
        [c('ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW'), 'desde la primera hasta la actual', 'acumulado sin sorpresas con empates'],
        [c('RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING'), 'filas cuyo valor de orden está entre ' + f('v-30') + ' y ' + f('v-1'), 'ventanas de tiempo (con días como número)'],
        [c('ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING'), 'toda la partición', 'LAST_VALUE, comparar con el total'],
        [c('GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW'), 'el grupo de empatados actual y el anterior', 'días con varios registros']])
    + formula('Media móvil de ancho w', r'm_t = \frac{1}{w}\sum_{j=0}^{w-1} x_{t-j},\qquad \operatorname{Var}(m_t) = \frac{\sigma^2}{w}\ \text{ si los } x_t \text{ son independientes con varianza } \sigma^2',
              'En los primeros ' + f('w-1') + ' períodos el marco tiene menos filas: SQL promedia las que hay, así que esos valores son más ruidosos.')
    + deriv('Por qué suaviza y qué precio cobra', '<p>Si ' + f(r'x_t = \mu_t + \varepsilon_t') + ' con ruido independiente de varianza ' + f(r'\sigma^2') + ':</p>'
        + F(r'\operatorname{Var}(m_t)=\frac{1}{w^2}\sum_{j=0}^{w-1}\operatorname{Var}(\varepsilon_{t-j})=\frac{w\sigma^2}{w^2}=\frac{\sigma^2}{w}.')
        + '<p>El precio es el <b>sesgo</b> cuando la tendencia cambia: si ' + f(r'\mu_t = a + bt') + ', ' + f(r'\mathbb E[m_t] = a + b\big(t - \tfrac{w-1}{2}\big)') + '. La media móvil "atrasa" ' + f(r'(w-1)/2') + ' períodos: '
          'con ' + f('w=3') + ' va un mes detrás de la tendencia. Más ancho, menos ruido y más atraso: el mismo dilema sesgo–varianza de los modelos.</p>')
    + ojo('<b>La trampa de los empates.</b> <code>COUNT(*) OVER (ORDER BY fecha)</code> no es "el número de pedido": con el marco por defecto (RANGE), todos los pedidos de un mismo día reciben el mismo valor, el del último de ese día. Si quieres una cuenta fila a fila, escribe <code>ROWS</code> y agrega un desempate (<code>ORDER BY fecha, id</code>).')
    + ojo('<b>La trampa de LAST_VALUE.</b> Con <code>ORDER BY</code> y sin marco, <code>LAST_VALUE(x)</code> devuelve el valor de la fila actual (el marco termina en ella). Para el último de la partición, el marco tiene que llegar a <code>UNBOUNDED FOLLOWING</code>.'),
    demo("""SELECT fecha, id,
       COUNT(*) OVER (ORDER BY fecha) AS por_defecto,
       COUNT(*) OVER (ORDER BY fecha, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS fila_a_fila
FROM pedidos
ORDER BY fecha, id
LIMIT 15;""", 'Mira los días con más de un pedido: la columna por defecto salta.', tipo='sql'),
    Ej('<p>Ingreso mensual de 2025 (pedidos no cancelados) con su <b>media móvil de 3 meses</b> (el mes y los 2 anteriores), redondeada a entero. Columnas <code>mes</code>, <code>ingreso</code>, <code>mm3</code>, en orden. '
       'Fíjate en enero y febrero: ¿con cuántos meses se promedian?</p>',
       VENTAS + """, m AS (
    SELECT strftime('%Y-%m', fecha) AS mes, SUM(monto) AS ingreso
    FROM ventas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT mes, ingreso, ROUND(AVG(ingreso) OVER (...)) AS mm3
FROM m
ORDER BY mes;""",
       VENTAS + """, m AS (
    SELECT strftime('%Y-%m', fecha) AS mes, SUM(monto) AS ingreso
    FROM ventas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT mes, ingreso, ROUND(AVG(ingreso) OVER (ORDER BY mes ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) AS mm3
FROM m
ORDER BY mes;""",
       'OVER (ORDER BY mes ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).', tipo='sql', orden=True),
    Ej('<p>Mide la trampa de los empates. Para cada pedido calcula <code>r</code> = <code>COUNT(*)</code> con marco <code>ROWS</code> desde el inicio hasta la fila actual y <code>g</code> = <code>COUNT(*) OVER (ORDER BY fecha)</code> (marco por defecto). '
       'Devuelve una sola columna <code>n</code>: cuántos pedidos tienen <code>r &lt;&gt; g</code>. Antes de ejecutar, predícelo: hay 1.500 pedidos en 642 fechas distintas.</p>',
       """WITH a AS (
    SELECT id, fecha,
           COUNT(*) OVER (...) AS r,
           COUNT(*) OVER (ORDER BY fecha) AS g
    FROM pedidos
)
SELECT COUNT(*) AS n FROM a WHERE r <> g;""",
       """WITH a AS (
    SELECT id, fecha,
           COUNT(*) OVER (ORDER BY fecha ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS r,
           COUNT(*) OVER (ORDER BY fecha) AS g
    FROM pedidos
)
SELECT COUNT(*) AS n FROM a WHERE r <> g;""",
       'COUNT(*) OVER (ORDER BY fecha ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW). En un día con m pedidos, difieren m − 1.', tipo='sql'),
    '<p>Salen 858 = 1.500 − 642: en cada fecha con ' + f('m') + ' pedidos, solo el último (en el orden arbitrario que eligió la base) coincide. Ese orden arbitrario es justo el problema: '
    'sin desempate, dos ejecuciones podrían numerar distinto los pedidos de un mismo día.</p>',
    Ej('<p><b>Ventana de tiempo.</b> Para cada pedido no cancelado, cuenta cuántos pedidos no cancelados hizo el <b>mismo cliente</b> en los 30 días <b>anteriores</b> (sin contar el mismo día). '
       'Usa <code>julianday(fecha)</code> como orden y un marco <code>RANGE</code> con números. Devuelve la distribución: <code>previos</code> y <code>pedidos</code> (cuántos pedidos tienen ese número de previos), ordenada por <code>previos</code>.</p>',
       """WITH v AS (
    SELECT id, cliente_id, fecha,
           COUNT(*) OVER (PARTITION BY cliente_id ORDER BY julianday(fecha) ...) AS previos
    FROM pedidos
    WHERE estado <> 'cancelado'
)
SELECT previos, COUNT(*) AS pedidos FROM v GROUP BY previos ORDER BY previos;""",
       """WITH v AS (
    SELECT id, cliente_id, fecha,
           COUNT(*) OVER (PARTITION BY cliente_id ORDER BY julianday(fecha)
                          RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING) AS previos
    FROM pedidos
    WHERE estado <> 'cancelado'
)
SELECT previos, COUNT(*) AS pedidos FROM v GROUP BY previos ORDER BY previos;""",
       'RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING: el valor de orden es un número de días, así que el marco va de 30 días antes a 1 día antes.', tipo='sql', orden=True),
    '<p>Esta es una <b>variable de comportamiento sin fuga</b>: usa solo lo que pasó antes del pedido. Si el marco llegara a <code>CURRENT ROW</code>, contaría el propio pedido (y los del mismo día), y un modelo que la use vería información del momento que quiere predecir.</p>',
    Ej('<p>Para cada producto, muestra <code>categoria</code>, <code>nombre</code>, <code>precio</code> y <code>mas_caro</code>: el nombre del producto más caro <b>de su categoría</b>, usando <code>LAST_VALUE</code> ordenado por precio. '
       'El código de partida tiene la trampa: ejecútalo y mira qué devuelve.</p>',
       """SELECT categoria, nombre, precio,
       LAST_VALUE(nombre) OVER (PARTITION BY categoria ORDER BY precio) AS mas_caro
FROM productos
ORDER BY categoria, precio;""",
       """SELECT categoria, nombre, precio,
       LAST_VALUE(nombre) OVER (PARTITION BY categoria ORDER BY precio
                                ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS mas_caro
FROM productos
ORDER BY categoria, precio;""",
       'Agrega el marco ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING. (Otra salida: FIRST_VALUE con ORDER BY precio DESC.)', tipo='sql', orden=True),
    propuestos([
        ('La serie ' + f('x = (4, 8, 6, 10, 12)') + ' tiene empates en la columna de orden: los dos primeros valores son del mismo día (día 1) y el resto de los días 2, 3 y 4. '
         'Calcula para cada fila ' + c('SUM(x) OVER (ORDER BY dia)') + ' y ' + c('SUM(x) OVER (ORDER BY dia ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)') + ' (suponiendo que el desempate deja 4 antes que 8).',
         'RANGE (por defecto): 12, 12, 18, 28, 40. ROWS: 4, 12, 18, 28, 40. Solo difiere la primera fila del día con empate.'),
        ('Muestra que una media móvil de ancho ' + f('w') + ' aplicada a una serie con tendencia lineal ' + f(r'\mu_t=a+bt') + ' y sin ruido devuelve ' + f(r'a+b(t-\tfrac{w-1}{2})') + '. ¿Cuánto atrasa una media de 12 meses?',
         f(r'\frac1w\sum_{j=0}^{w-1}(a+b(t-j)) = a+bt-\frac bw\cdot\frac{(w-1)w}{2} = a+b\big(t-\tfrac{w-1}{2}\big)') + '. Con ' + f('w=12') + ' atrasa 5,5 meses: por eso una media anual se dibuja centrada o se compara con el punto medio.'),
        ('Una tabla de lecturas de un sensor tiene una fila por minuto, pero a veces faltan minutos. Quieres el promedio de los últimos 10 minutos. ¿Usas <code>ROWS BETWEEN 9 PRECEDING AND CURRENT ROW</code> o <code>RANGE</code>? Justifica.',
         '<code>RANGE BETWEEN 9 PRECEDING AND CURRENT ROW</code> sobre el tiempo en minutos (como número): mira valores, así que si faltan minutos promedia los que caen en esos 10 minutos. '
         '<code>ROWS 9 PRECEDING</code> tomaría las 10 últimas filas aunque abarquen media hora si hubo huecos.'),
    ]),
    check([
        ('¿Cuál es el marco por defecto con ORDER BY y sin marco explícito?', 'RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, que incluye a todos los empatados con la fila actual.'),
        ('¿Qué diferencia hay entre ROWS y RANGE?', 'ROWS cuenta filas físicas; RANGE usa el valor de la columna de orden e incluye a los empatados.'),
        ('¿Por qué una variable "pedidos en los 30 días previos" debe terminar en 1 PRECEDING?', 'Para no incluir el propio pedido ni los del mismo día: así solo usa información del pasado y no hay fuga.'),
    ]),
])

# ============================================================ 3. Plan y costo
COSTO = """N = 1_000_000      # filas de la tabla
R = 100            # filas por página de disco
F = 200            # punteros por página del índice (abanico del árbol B)
c_s, c_r = 1, 4    # costo de leer una página en secuencia y al azar
"""
plan = Lec('plan', 'Plan de ejecución y costo de los índices', 'Árboles B, selectividad, el punto de quiebre de un índice, índices cubrientes y cómo se estiman', 'Avanzado', [
    ideas('El optimizador elige un <b>plan</b> comparando costos estimados, medidos en páginas de disco leídas. Para estimar necesita la <b>selectividad</b> de cada filtro: la fracción de filas que lo cumplen.',
          'Un índice no siempre conviene: si el filtro deja pasar muchas filas, saltar al azar a cada una cuesta más que leer la tabla entera en orden. Hay un <b>punto de quiebre</b> de selectividad, y suele ser bajo.',
          'Las estimaciones suponen independencia entre columnas. Con columnas correlacionadas (región y comuna) se equivocan, y el plan puede ser malo.'),
    '<p>La <a href="#indices">lección de índices</a> mostró qué hace un índice. Aquí lo convertimos en números. Una tabla de ' + f('N') + ' filas ocupa ' + f('P=N/R') + ' páginas si caben ' + f('R') + ' filas por página. '
    'Un índice de árbol B con abanico ' + f('F') + ' (punteros por página) tiene altura ' + f(r'h=\lceil\log_F N\rceil') + ': con un millón de filas y ' + f('F=200') + ', basta ' + f('h=3') + '.</p>'
    + formula('Costo de las dos estrategias para un filtro de selectividad s', r'\text{escaneo completo: } C_{\text{scan}} = \frac{N}{R}\,c_s \qquad\quad \text{índice no agrupado: } C_{\text{idx}}(s) = \big(h + sN\big)\,c_r',
              f('c_s') + ': costo de leer una página en secuencia; ' + f('c_r') + ': al azar (más caro en disco). En el peor caso, cada fila que cumple el filtro está en una página distinta.')
    + deriv('El punto de quiebre del índice', '<p>El índice gana mientras ' + f(r'C_{\text{idx}}(s) < C_{\text{scan}}') + ':</p>'
        + F(r'(h+sN)\,c_r < \frac{N}{R}c_s \iff s < s^* = \frac{c_s}{c_r\,R} - \frac{h}{N}\ \approx\ \frac{c_s}{c_r R}.')
        + '<p>Con ' + f('R=100') + ' y ' + f(r'c_r/c_s=4') + ', ' + f(r's^*\approx 0{,}25\,\%') + '. Es decir: si el filtro deja pasar más de un cuarto del uno por ciento de la tabla, leerla entera es más barato. '
          'La intuición: el escaneo lee cada página una vez; el índice puede leer la misma página muchas veces, una por cada fila, y cada lectura es un salto al azar.</p>'
          '<p>Dos casos cambian la cuenta. Si la tabla está <b>ordenada físicamente</b> por la columna del índice (índice agrupado), las filas que cumplen están juntas y el costo es ' + f(r'h\,c_r + \frac{sN}{R}c_s') + ', que le gana al escaneo salvo cuando ' + f('s') + ' es cercana a 1 (sobran solo las ' + f('h') + ' lecturas del árbol). '
          'Y si el índice <b>cubre</b> todas las columnas que pide la consulta, ni siquiera hay que visitar la tabla.</p>')
    + tabla(['situación', 'qué hace el plan', 'qué se lee en EXPLAIN QUERY PLAN (SQLite)'], [
        ['sin índice útil', 'recorre toda la tabla', c('SCAN pedidos')],
        ['filtro selectivo con índice', 'baja por el árbol y salta a cada fila', c('SEARCH pedidos USING INDEX idx (cliente_id=?)')],
        ['el índice tiene todas las columnas pedidas', 'no visita la tabla', c('USING COVERING INDEX')],
        ['JOIN con índice en la tabla interna', 'ciclo anidado: por cada fila externa, una búsqueda', c('SCAN c') + ' y luego ' + c('SEARCH p USING INDEX ...')],
        ['ORDER BY sin índice que sirva', 'ordena en una estructura temporal', c('USE TEMP B-TREE FOR ORDER BY')]])
    + '<h3>Cómo estima la selectividad</h3><p>Tras <code>ANALYZE</code>, SQLite guarda en <code>sqlite_stat1</code>, para cada índice, el número de filas y cuántas filas hay en promedio por valor de la clave. '
      'Si ' + f('V(a)') + ' es el número de valores distintos de la columna ' + f('a') + ', la estimación clásica (System R, de los años 70) es ' + f(r's(a=v)\approx 1/V(a)') + ' y, para dos filtros, ' + f(r's(a\wedge b)\approx s(a)\,s(b)') + ' (independencia).</p>'
    + formula('Joins: tres algoritmos', r'\text{ciclo anidado: } |A|\cdot|B| \qquad \text{ciclo anidado con índice: } |A|\,(h + m) \qquad \text{hash: } \approx |A| + |B|',
              f('m') + ': filas de ' + f('B') + ' que calzan por cada fila de ' + f('A') + '. El hash join construye una tabla hash con la tabla chica y recorre la grande una vez; SQLite usa ciclos anidados, y si no hay índice crea uno temporal ("automatic index").')
    + ojo('Indexar una columna con pocos valores (<code>estado</code>, con 3) casi nunca ayuda a filtrar: cada valor deja pasar un tercio de la tabla, muy por encima del punto de quiebre. Sí puede servir dentro de un índice compuesto o si un valor es muy raro.')
    + ojo('El optimizador trabaja con estimaciones. Si una consulta es lenta, mira el plan y <b>mide</b>; no supongas que la base eligió bien. Y un índice que no se usa igual cuesta: ocupa espacio y hace más lenta cada escritura.'),
    demo("""CREATE INDEX idx_cli_fecha ON pedidos(cliente_id, fecha);
CREATE INDEX idx_estado ON pedidos(estado);
ANALYZE;
SELECT * FROM sqlite_stat1 WHERE tbl = 'pedidos';
-- prueba también, una a la vez:
-- EXPLAIN QUERY PLAN SELECT fecha FROM pedidos WHERE cliente_id = 42;
-- EXPLAIN QUERY PLAN SELECT * FROM pedidos WHERE fecha >= '2026-01-01';""",
         'La columna stat dice "filas, filas por valor de la primera columna, filas por valor de las dos primeras". Después prueba los EXPLAIN: el primero usa el índice como cubriente; el segundo no puede usarlo (fecha no es la primera columna).', tipo='sql'),
    Ej('<p>Implementa el modelo de costo. Calcula la altura ' + f(r'h=\lceil\log_F N\rceil') + ', el punto de quiebre exacto ' + f(r's^*') + ' (donde ' + f(r'C_{\text{idx}}=C_{\text{scan}}') + ') y la razón ' + f(r'C_{\text{idx}}(s)/C_{\text{scan}}') + ' para ' + f('s=0{,}001') + ' y ' + f('s=0{,}01') + '. '
       'Guarda ' + c('[h, s_estrella, razon_0001, razon_001]') + '.</p>',
       COSTO + """import math
h = ...
costo_scan = N / R * c_s
def costo_idx(s):
    return ...
s_estrella = ...
resultado = [h, s_estrella, costo_idx(0.001) / costo_scan, costo_idx(0.01) / costo_scan]""",
       COSTO + """import math
h = math.ceil(math.log(N) / math.log(F))
costo_scan = N / R * c_s
def costo_idx(s):
    return (h + s * N) * c_r
s_estrella = (costo_scan / c_r - h) / N
resultado = [h, s_estrella, costo_idx(0.001) / costo_scan, costo_idx(0.01) / costo_scan]""",
       'h = ceil(log N / log F); costo_idx(s) = (h + s·N)·c_r; despeja s de (h + s·N)·c_r = N/R·c_s.', orden=True),
    '<p>Con 0,1 % de las filas el índice cuesta el 40 % del escaneo; con 1 % ya cuesta <b>cuatro veces más</b>. Por eso los índices brillan en búsquedas puntuales (un cliente, un pedido) y no en filtros amplios.</p>',
    Ej('<p>Calcula las estadísticas que guardaría <code>ANALYZE</code>: para la tabla <code>pedidos</code>, el promedio de filas por valor distinto de <code>cliente_id</code>, de <code>estado</code> y de <code>fecha</code> '
       '(' + c('COUNT(*) / COUNT(DISTINCT col)') + ', con 1 decimal). Una sola fila con columnas <code>por_cliente</code>, <code>por_estado</code>, <code>por_fecha</code>.</p>',
       """SELECT ROUND(... , 1) AS por_cliente,
       ROUND(... , 1) AS por_estado,
       ROUND(... , 1) AS por_fecha
FROM pedidos;""",
       """SELECT ROUND(1.0 * COUNT(*) / COUNT(DISTINCT cliente_id), 1) AS por_cliente,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT estado), 1) AS por_estado,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT fecha), 1) AS por_fecha
FROM pedidos;""",
       'Multiplica por 1.0 para no dividir enteros: ROUND(1.0 * COUNT(*) / COUNT(DISTINCT cliente_id), 1).', tipo='sql'),
    '<p>Un índice por <code>cliente_id</code> deja pasar unas 5,6 filas por búsqueda (' + f(r's\approx 0{,}4\,\%') + ' en una tabla de 1.500, pero cada vez menos a medida que la tabla crece con clientes nuevos). Uno por <code>estado</code> deja pasar 500 (' + f(r's=1/3') + '): inútil como filtro.</p>',
    Ej('<p>Pon a prueba el supuesto de independencia en <code>clientes</code>. Calcula <code>estimada</code> = ' + f(r"s(\text{region}=\text{'Metropolitana'})\cdot s(\text{comuna}=\text{'Santiago'})") + ' y <code>real</code> = la fracción de clientes que cumplen las dos condiciones (ambas con 4 decimales). '
       'Recuerda que en SQLite una comparación vale 1 o 0, así que <code>AVG(condición)</code> es una proporción.</p>',
       """SELECT ROUND(... , 4) AS estimada,
       ROUND(... , 4) AS real
FROM clientes;""",
       """SELECT ROUND(AVG(region = 'Metropolitana') * AVG(comuna = 'Santiago'), 4) AS estimada,
       ROUND(AVG(region = 'Metropolitana' AND comuna = 'Santiago'), 4) AS real
FROM clientes;""",
       "AVG(region = 'Metropolitana') * AVG(comuna = 'Santiago') contra AVG(region = 'Metropolitana' AND comuna = 'Santiago').", tipo='sql'),
    '<p>La estimación (0,054) es casi la mitad de la real (0,1): toda la comuna de Santiago está en la Región Metropolitana, así que saber la comuna ya dice la región. En una consulta con varios joins, un error así se multiplica en cada paso y el optimizador puede elegir un orden de joins muy malo. '
    'Las bases más completas (PostgreSQL, por ejemplo) permiten declarar estadísticas de varias columnas para esto.</p>',
    propuestos([
        ('Una tabla de 50 millones de filas tiene 80 filas por página; un índice tiene abanico 400 y ' + f(r'c_r/c_s=10') + '. Calcula la altura del índice y el punto de quiebre ' + f(r's^*') + '. ¿Conviene el índice para un filtro que deja pasar 10.000 filas?',
         f(r'h=\lceil \log_{400} 5\cdot10^7\rceil = \lceil 2{,}96\rceil = 3') + '. ' + f(r's^*\approx \frac{1}{10\cdot 80} - \frac{3}{5\cdot 10^7}\approx 1{,}25\cdot10^{-3}') + '. 10.000 filas es ' + f(r's=2\cdot10^{-4} < s^*') + ': sí conviene (cuesta unas ' + f(r'10\,003\cdot 10') + ' contra ' + f(r'625\,000') + ' unidades).'),
        ('Tienes el índice <code>(region, comuna, fecha_registro)</code>. ¿Cuáles de estas consultas pueden usarlo para buscar, y hasta qué columna? (a) <code>WHERE region = ? AND fecha_registro &gt; ?</code>; (b) <code>WHERE comuna = ?</code>; (c) <code>WHERE region = ? AND comuna = ? ORDER BY fecha_registro</code>.',
         '(a) Usa solo <code>region</code> para buscar; <code>fecha_registro</code> se filtra después, porque falta <code>comuna</code> entre medio. (b) No puede buscar (no es prefijo izquierdo); a lo más recorrer el índice entero. '
         '(c) Busca por <code>region</code> y <code>comuna</code>, y además entrega las filas ya ordenadas por <code>fecha_registro</code>: se ahorra el ordenamiento.'),
        ('Para unir <code>pedidos</code> (1.500 filas) con <code>detalle</code> (2.823 filas), compara el número de comparaciones de un ciclo anidado sin índice con el de un ciclo anidado con índice en <code>detalle(pedido_id)</code> (altura 2, unas 1,9 líneas por pedido) y con un hash join.',
         'Ciclo anidado: ' + f(r'1500\cdot2823\approx 4{,}2\cdot10^6') + '. Con índice: ' + f(r'1500\cdot(2+1{,}9)\approx 5{,}9\cdot10^3') + '. Hash: ' + f(r'\approx 1500+2823 = 4{,}3\cdot10^3') + '. Por eso nunca hay que dejar un join grande sin índice ni hash: es tres órdenes de magnitud.'),
    ]),
    check([
        ('¿Por qué un índice puede ser más lento que leer toda la tabla?', 'Porque cada fila encontrada cuesta un salto al azar a su página; si son muchas filas, eso supera leer todas las páginas una vez en secuencia.'),
        ('¿Qué es un índice cubriente?', 'Uno que contiene todas las columnas que la consulta necesita, de modo que no hay que visitar la tabla.'),
        ('¿Qué supuesto usa el optimizador para combinar dos filtros y cuándo falla?', 'Independencia: multiplica selectividades. Falla con columnas correlacionadas, como comuna y región.'),
    ]),
])

# ============================================================ 4. Modelado dimensional
FACT = """CREATE TABLE fact_ventas AS
SELECT p.id AS pedido_id, d.producto_id, p.cliente_id, p.fecha, d.cantidad,
       d.cantidad * pr.precio AS monto
FROM pedidos p
JOIN detalle d ON d.pedido_id = p.id
JOIN productos pr ON pr.id = d.producto_id
WHERE p.estado <> 'cancelado';
"""
SCD = """CREATE TABLE dim_cliente AS
SELECT id AS cliente_id, region, '2000-01-01' AS desde, '9999-12-31' AS hasta
FROM clientes WHERE id NOT IN (82, 138);
-- dos clientes que se cambiaron de región (tipo 2: una fila por versión)
INSERT INTO dim_cliente VALUES
  (82,  'Metropolitana', '2000-01-01', '2025-03-01'),
  (82,  'Valparaíso',    '2025-03-01', '9999-12-31'),
  (138, 'Valparaíso',    '2000-01-01', '2025-12-01'),
  (138, 'Biobío',        '2025-12-01', '9999-12-31');
"""
dim = Lec('dimensional', 'Modelado dimensional: hechos, dimensiones y el esquema estrella', 'Granularidad, medidas aditivas y no aditivas, dimensiones que cambian (SCD) y por qué se desnormaliza para analizar', 'Avanzado', [
    ideas('Una base para <b>operar</b> (OLTP: registrar pedidos) se normaliza para escribir rápido y sin contradicciones. Una para <b>analizar</b> (OLAP: informes) se organiza en <b>hechos</b> y <b>dimensiones</b>.',
          'La tabla de hechos guarda eventos medibles a una <b>granularidad</b> declarada (una fila por línea de pedido); las dimensiones guardan el contexto (quién, qué, cuándo, dónde). Unidas por claves, forman una <b>estrella</b>.',
          'No todas las medidas se pueden sumar: un promedio o una tasa de cada grupo <b>no</b> se promedia para obtener el total. Se guardan numerador y denominador.'),
    '<p>Ralph Kimball popularizó este enfoque en los años 90 (<i>The Data Warehouse Toolkit</i>). La receta tiene cuatro decisiones, en este orden:</p>'
    + receta('Diseñar una estrella', ['Elegir el <b>proceso de negocio</b> (ventas, despachos, visitas a la web).',
        'Declarar la <b>granularidad</b>: qué representa exactamente una fila de hechos. Es la decisión más importante: todo lo demás se deriva de ella.',
        'Elegir las <b>dimensiones</b> que describen cada fila a esa granularidad (fecha, producto, cliente, canal).',
        'Elegir las <b>medidas</b> numéricas (cantidad, monto, costo), de preferencia aditivas.'])
    + tabla(['tipo de medida', 'ejemplo', '¿se suma?'], [
        ['aditiva', 'monto vendido, unidades', 'en todas las dimensiones'],
        ['semiaditiva', 'stock en bodega, saldo de una cuenta', 'entre productos sí; en el tiempo no (se toma el último o el promedio)'],
        ['no aditiva', 'ticket promedio, tasa de conversión, precio unitario', 'nunca: se recalcula como cociente de sumas']])
    + formula('Promedio de promedios contra promedio global', r'\bar x = \frac{\sum_g n_g\,\bar x_g}{\sum_g n_g} \;\neq\; \frac{1}{G}\sum_g \bar x_g \quad\text{salvo que todos los } n_g \text{ sean iguales}')
    + deriv('Cuándo coinciden y cuánto se desvían', '<p>Escribe ' + f(r'w_g = n_g/\sum n_h') + '. El promedio global es ' + f(r'\sum_g w_g\bar x_g') + ' y el promedio simple usa pesos ' + f('1/G') + '. La diferencia es</p>'
        + F(r'\sum_g \Big(w_g-\frac1G\Big)\bar x_g = G\cdot\operatorname{Cov}_g\big(w_g,\ \bar x_g\big),')
        + '<p>la covarianza (calculada sobre los ' + f('G') + ' grupos, con pesos iguales) entre el tamaño relativo del grupo y su promedio. Si los meses con más pedidos tienen ticket más alto, el promedio simple <b>subestima</b>. Es cero si los tamaños son iguales o no se relacionan con el promedio.</p>')
    + '<h3>Dimensiones que cambian en el tiempo</h3><p>Un cliente se cambia de región. ¿A qué región se le atribuyen sus compras antiguas? Kimball llama a esto <b>dimensión de cambio lento</b> (SCD):</p>'
    + tabla(['tipo', 'qué hace', 'consecuencia'], [
        ['1', 'sobrescribe el valor', 'la historia se reescribe: las ventas antiguas "se mudan" con el cliente'],
        ['2', 'agrega una fila nueva con vigencia (desde, hasta)', 'cada venta queda con la región que tenía ese día; hay que unir por clave <b>y</b> fecha'],
        ['3', 'guarda columnas "anterior" y "actual"', 'solo recuerda un cambio']])
    + ojo('Con SCD tipo 2 la clave del cliente ya no es única en la dimensión. Si unes solo por <code>cliente_id</code>, las compras de quien se mudó se <b>duplican</b> (una vez por versión) y los totales quedan inflados sin ningún error visible.')
    + ojo('El esquema "copo de nieve" normaliza las dimensiones (producto → categoría → departamento). Ahorra espacio, pero cada informe necesita más joins; en análisis se prefiere la estrella con dimensiones anchas.'),
    demo(FACT + """SELECT COUNT(*) AS filas, COUNT(DISTINCT pedido_id) AS pedidos, SUM(monto) AS ingreso
FROM fact_ventas;""", 'La tabla de hechos a granularidad de línea de pedido: una fila por producto dentro de cada pedido válido.', tipo='sql'),
    Ej('<p>Con la tabla de hechos <code>fact_ventas</code> y la dimensión <code>productos</code>, calcula el ingreso de 2025 por <b>trimestre</b> y <b>categoría</b>. Columnas <code>trimestre</code> (texto como <code>\'2025-T1\'</code>), '
       '<code>categoria</code>, <code>ingreso</code>; ordena por trimestre y, dentro, de mayor a menor ingreso. El trimestre de un mes ' + f('m') + ' es ' + f(r'\lfloor (m+2)/3\rfloor') + '.</p>',
       FACT + """SELECT ... AS trimestre, pr.categoria, SUM(f.monto) AS ingreso
FROM fact_ventas f
JOIN productos pr ON pr.id = f.producto_id
WHERE f.fecha >= '2025-01-01' AND f.fecha < '2026-01-01'
GROUP BY trimestre, pr.categoria
ORDER BY trimestre, ingreso DESC;""",
       FACT + """SELECT strftime('%Y', f.fecha) || '-T' || ((CAST(strftime('%m', f.fecha) AS INTEGER) + 2) / 3) AS trimestre,
       pr.categoria, SUM(f.monto) AS ingreso
FROM fact_ventas f
JOIN productos pr ON pr.id = f.producto_id
WHERE f.fecha >= '2025-01-01' AND f.fecha < '2026-01-01'
GROUP BY trimestre, pr.categoria
ORDER BY trimestre, ingreso DESC;""",
       "strftime('%Y', f.fecha) || '-T' || ((CAST(strftime('%m', f.fecha) AS INTEGER) + 2) / 3): entre enteros, / ya trunca.", tipo='sql', orden=True),
    Ej('<p>El ticket promedio es una medida <b>no aditiva</b>. Para 2025 calcula <code>correcto</code> (ingreso total / pedidos totales) y <code>prom_de_prom</code> (el promedio simple de los 12 tickets mensuales), ambos redondeados a entero.</p>',
       FACT + """WITH m AS (
    SELECT strftime('%Y-%m', fecha) AS mes,
           1.0 * SUM(monto) / COUNT(DISTINCT pedido_id) AS ticket
    FROM fact_ventas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT ... AS correcto,
       ... AS prom_de_prom
FROM m;""",
       FACT + """WITH m AS (
    SELECT strftime('%Y-%m', fecha) AS mes,
           1.0 * SUM(monto) / COUNT(DISTINCT pedido_id) AS ticket
    FROM fact_ventas
    WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01'
    GROUP BY mes
)
SELECT (SELECT ROUND(1.0 * SUM(monto) / COUNT(DISTINCT pedido_id)) FROM fact_ventas
        WHERE fecha >= '2025-01-01' AND fecha < '2026-01-01') AS correcto,
       ROUND(AVG(ticket)) AS prom_de_prom
FROM m;""",
       'correcto es una subconsulta sobre fact_ventas (cociente de sumas del año); prom_de_prom es ROUND(AVG(ticket)) sobre m.', tipo='sql'),
    '<p>Salen 48.759 y 47.754: el promedio de promedios subestima en unos mil pesos porque los meses con más pedidos (el segundo semestre) tienen tickets más altos, justo la covarianza positiva de la derivación. '
    'En un cubo OLAP o un tablero, el ticket se guarda como dos medidas aditivas (ingreso y pedidos) y se divide al final.</p>',
    Ej('<p><b>SCD tipo 2.</b> La dimensión <code>dim_cliente</code> guarda la historia de región de dos clientes que se mudaron. Calcula el ingreso (pedidos no cancelados) de los clientes 82 y 138 '
       'según la región <b>vigente el día de cada pedido</b>. Columnas <code>cliente_id</code>, <code>region</code>, <code>ingreso</code>. El código de partida tiene la trampa del join: ejecútalo y compara con el total real de cada cliente.</p>',
       SCD + """SELECT p.cliente_id, d.region, SUM(dt.cantidad * pr.precio) AS ingreso
FROM pedidos p
JOIN detalle dt ON dt.pedido_id = p.id
JOIN productos pr ON pr.id = dt.producto_id
JOIN dim_cliente d ON d.cliente_id = p.cliente_id
WHERE p.estado <> 'cancelado' AND p.cliente_id IN (82, 138)
GROUP BY p.cliente_id, d.region;""",
       SCD + """SELECT p.cliente_id, d.region, SUM(dt.cantidad * pr.precio) AS ingreso
FROM pedidos p
JOIN detalle dt ON dt.pedido_id = p.id
JOIN productos pr ON pr.id = dt.producto_id
JOIN dim_cliente d ON d.cliente_id = p.cliente_id
                  AND p.fecha >= d.desde AND p.fecha < d.hasta
WHERE p.estado <> 'cancelado' AND p.cliente_id IN (82, 138)
GROUP BY p.cliente_id, d.region;""",
       'Agrega al ON la vigencia: AND p.fecha >= d.desde AND p.fecha < d.hasta (intervalo cerrado a la izquierda, abierto a la derecha).', tipo='sql'),
    propuestos([
        ('Una cadena de farmacias quiere analizar ventas por local, producto, día y promoción, y también el stock al cierre de cada día. Propón las tablas de hechos (con su granularidad), las dimensiones y di qué medidas son aditivas, semiaditivas o no aditivas.',
         'Hechos de <b>ventas</b>: una fila por línea de boleta (local, producto, fecha, promoción, boleta); medidas unidades, monto y descuento (aditivas). '
         'Hechos de <b>stock</b> (instantánea periódica): una fila por local × producto × día; unidades en stock (semiaditiva: se suma entre locales, no entre días). '
         'Dimensiones: fecha (con día de semana, feriado, mes), local (comuna, región, formato), producto (categoría, laboratorio, requiere receta), promoción. El precio unitario y el margen porcentual son no aditivos: se guardan monto y costo.'),
        ('Dos meses tienen 100 y 300 pedidos, con tickets de 40.000 y 60.000. Calcula el ticket global y el promedio de promedios, y verifica la fórmula de la covarianza.',
         'Global: ' + f(r'(100\cdot 40 + 300\cdot 60)/400 = 55') + ' mil. Simple: 50 mil. Pesos ' + f(r'w=(0{,}25;0{,}75)') + ': ' + f(r'\sum(w_g-\tfrac12)\bar x_g = -0{,}25\cdot40+0{,}25\cdot 60 = 5') + ' mil, que es la diferencia; ' + f(r'G\operatorname{Cov} = 2\cdot\tfrac12[(-0{,}25)(-10)+(0{,}25)(10)] = 5') + '.'),
        ('Un cliente cambió de comuna tres veces. Con SCD tipo 2, ¿cuántas filas tiene en la dimensión? Si unes la tabla de hechos solo por <code>cliente_id</code>, ¿por cuánto queda multiplicado su ingreso? ¿Cómo lo detectarías con una prueba automática?',
         'Cuatro filas (versión original más tres cambios). Sin la condición de vigencia, cada venta suya se cuenta 4 veces. Prueba: después del join, la suma de montos debe ser igual a la de la tabla de hechos sola, y el número de filas también; '
         'en la dimensión, para cada cliente los intervalos no deben traslaparse.'),
    ]),
    check([
        ('¿Qué es la granularidad de una tabla de hechos?', 'Lo que representa exactamente una fila (por ejemplo, una línea de pedido); determina qué dimensiones y medidas caben.'),
        ('¿Por qué no se guarda el ticket promedio por mes para luego promediarlo?', 'Porque es no aditivo: el promedio de promedios pondera mal. Se guardan ingreso y pedidos y se divide al final.'),
        ('¿Qué hay que agregar al join con una dimensión SCD tipo 2?', 'La condición de vigencia: la fecha del hecho dentro del intervalo [desde, hasta) de la versión.'),
    ]),
])

# ============================================================ 5. Controles
ctrl = Lec('controles-sql', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Resuélvelos en papel, con el tiempo de una prueba (unos 25 minutos cada uno), y después compara con la pauta.</p>',
    control('Problema 1: una jerarquía de categorías',
        '<p>La tabla <code>categorias(id, nombre, padre_id)</code> guarda un árbol: Tecnología (1, sin padre) contiene Computación (2) y Audio (3); Computación contiene Notebooks (4) y Accesorios (5); Accesorios contiene Mouse (6). '
        'Cada producto tiene un <code>categoria_id</code> que apunta a una hoja.</p><ol type="a"><li>Escribe la consulta que lista todas las categorías bajo Computación (incluida) con su profundidad relativa.</li>'
        '<li>Escribe la consulta que da el ingreso total de cada categoría <b>contando sus subcategorías</b>, a partir de <code>ventas(producto_id, monto)</code> y <code>productos(id, categoria_id)</code>.</li>'
        '<li>¿Cuántas vueltas da la recursión del punto (a) y cuántas filas produce en cada una?</li></ol>',
        '<ol type="a"><li>' + pre("""WITH RECURSIVE sub(id, nombre, prof) AS (
  SELECT id, nombre, 0 FROM categorias WHERE id = 2
  UNION ALL
  SELECT c.id, c.nombre, s.prof + 1 FROM categorias c JOIN sub s ON c.padre_id = s.id
) SELECT * FROM sub;""") + '</li>'
        '<li>Clausura con la raíz arrastrada y luego un join: ' + pre("""WITH RECURSIVE clau(anc, id) AS (
  SELECT id, id FROM categorias
  UNION ALL
  SELECT c.anc, k.id FROM clau c JOIN categorias k ON k.padre_id = c.id
)
SELECT a.nombre, SUM(v.monto) AS ingreso
FROM clau c JOIN categorias a ON a.id = c.anc
JOIN productos p ON p.categoria_id = c.id
JOIN ventas v ON v.producto_id = p.id
GROUP BY a.id, a.nombre;""") + 'Cada venta suma en su hoja y en todos sus ancestros; no hay doble conteo porque cada par (ancestro, hoja) aparece una vez.</li>'
        '<li>Vuelta 0 (ancla): Computación (1 fila). Vuelta 1: Notebooks y Accesorios (2). Vuelta 2: Mouse (1). Vuelta 3: nada, se detiene. Tres vueltas productivas, 4 filas en total.</li></ol>'),
    control('Problema 2: marcos a mano',
        '<p>Una tabla tiene estas ventas diarias de un local: día 1: 10; día 2: 20; día 4: 30; día 5: 40 (el día 3 cerró). Con <code>ORDER BY dia</code>, calcula para cada fila:</p>'
        '<ol type="a"><li><code>AVG(v) OVER (ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)</code>.</li><li><code>AVG(v) OVER (RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)</code>.</li>'
        '<li><code>SUM(v) OVER (RANGE BETWEEN 2 PRECEDING AND 1 PRECEDING)</code>. ¿Qué significa en el negocio?</li><li>¿Cuál de (a) o (b) es "promedio de los dos últimos días"? Explica la diferencia en el día 4.</li></ol>',
        '<ol type="a"><li>10; 15; 25; 35 (siempre la fila anterior, aunque sea de hace dos días).</li><li>10; 15; 30; 35. En el día 4 el rango es [3, 4] y el día 3 no existe: solo entra el 30.</li>'
        '<li>Día 1: nada (NULL); día 2: 10; día 4: días 2 y 3, o sea 20; día 5: días 3 y 4, o sea 30. Son las ventas de los dos días previos sin contar el actual: una variable sin fuga para predecir la venta del día.</li>'
        '<li>(b): RANGE mira el calendario; ROWS mira filas. Con días faltantes, ROWS "estira" la ventana hacia atrás sin avisar.</li></ol>'),
    control('Problema 3: diseñar y optimizar un informe',
        '<p>Un informe diario calcula el ingreso por región de los últimos 7 días uniendo <code>pedidos</code> (10 millones de filas, 2 años), <code>detalle</code> (25 millones) y <code>clientes</code> (1 millón). Tarda 40 minutos.</p>'
        '<ol type="a"><li>Estima la selectividad del filtro de fecha y di si un índice por <code>pedidos(fecha)</code> conviene, con 50 filas por página y ' + f(r'c_r/c_s=4') + '.</li>'
        '<li>¿Qué índices necesitan los dos joins para no recorrer tablas enteras?</li><li>Propón un diseño dimensional que haga el informe trivial y di su granularidad.</li><li>Si un cliente cambia de región, ¿qué región debería usar este informe? ¿Qué tipo de SCD lo resuelve?</li></ol>',
        '<ol type="a"><li>7 días de unos 730: ' + f(r's\approx 0{,}96\,\%') + '. El punto de quiebre es ' + f(r's^*\approx 1/(4\cdot 50)=0{,}5\,\%') + ': para un índice no agrupado, no conviene. Pero los pedidos se insertan en orden de fecha, así que la tabla está casi ordenada por fecha (índice casi agrupado) y el costo real es ' + f(r'\approx sN/R') + ' páginas: sí conviene. La correlación entre el orden físico y la columna es clave.</li>'
        '<li><code>detalle(pedido_id)</code> para bajar de los pedidos a sus líneas, y la clave primaria de <code>clientes(id)</code> (ya es índice).</li>'
        '<li>Una tabla de hechos de ventas a granularidad de línea de pedido con la región del cliente ya resuelta (o su clave de dimensión), particionada o indexada por fecha; o una tabla agregada diaria por región, que hace el informe una suma de 7 × 16 filas.</li>'
        '<li>Para ventas, la región vigente al momento de la compra: SCD tipo 2 y join por clave y fecha. Si el negocio quiere "dónde están hoy mis clientes", tipo 1.</li></ol>'),
])

# ============================================================ 6. Laboratorio: cohortes en SQL
CTE = {
    'compras': """compras AS (
    SELECT p.id AS pedido_id, p.cliente_id, p.fecha,
           CAST(strftime('%Y', p.fecha) AS INTEGER) * 12 + CAST(strftime('%m', p.fecha) AS INTEGER) - 1 AS mes_n,
           SUM(d.cantidad * pr.precio) AS monto
    FROM pedidos p
    JOIN detalle d ON d.pedido_id = p.id
    JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado'
    GROUP BY p.id, p.cliente_id, p.fecha
)""",
    'cohorte': """cohorte AS (
    SELECT cliente_id, MIN(mes_n) AS cohorte_n
    FROM compras
    GROUP BY cliente_id
)""",
    'actividad': """actividad AS (
    SELECT DISTINCT c.cliente_id, h.cohorte_n, c.mes_n - h.cohorte_n AS k
    FROM compras c
    JOIN cohorte h ON h.cliente_id = c.cliente_id
)""",
    'cal': """cal(n) AS (
    SELECT MIN(mes_n) FROM compras
    UNION ALL
    SELECT n + 1 FROM cal WHERE n < (SELECT MAX(mes_n) FROM compras)
)""",
    'mensual': """mensual AS (
    SELECT cal.n, printf('%04d-%02d', cal.n / 12, cal.n % 12 + 1) AS mes, COALESCE(SUM(c.monto), 0) AS ingreso
    FROM cal LEFT JOIN compras c ON c.mes_n = cal.n
    GROUP BY cal.n
)""",
}

def paso_sql(texto, previas, nueva_ini, nueva_sol, final_ini, final_sol, pista, orden=False, recursiva=False):
    """Un paso de laboratorio SQL: las CTE de pasos anteriores vienen resueltas; la nueva se completa."""
    w = 'WITH RECURSIVE ' if recursiva else 'WITH '
    cab = [CTE[k] for k in previas]
    ini = w + ',\n'.join(cab + ([nueva_ini] if nueva_ini else [])) + '\n' + final_ini
    sol = w + ',\n'.join(cab + ([nueva_sol] if nueva_sol else [])) + '\n' + final_sol
    return Ej(texto, ini, sol, pista, tipo='sql', orden=orden)

lab = Lec('lab-sql', 'Laboratorio: cohortes, retención y valor de los clientes', 'CTE encadenadas, calendario recursivo, retención por cohorte, ventanas con marco y segmentación RFM',
          'Avanzado', [
    intro_lab('La gerenta comercial de la tienda pregunta: <b>¿los clientes nuevos vuelven a comprar, y cuánto valen?</b> Quiere una tabla de retención por cohorte, la serie de clientes nuevos e ingresos con su tendencia y una segmentación de la base de clientes para una campaña.',
              'CTE encadenadas como un pipeline, aritmética de meses, cohortes, retención con censura, calendario recursivo, medias móviles con marco ROWS, comparación interanual con LAG y segmentación RFM con NTILE y desempates.',
              'Una <b>cohorte</b> agrupa a los clientes por el mes de su primera compra. Comparar cohortes, en vez de mirar el total del negocio, separa "llegan más clientes" de "los clientes vuelven más". '
              'Cada paso agrega una CTE que queda resuelta para los siguientes: al final tienes un pipeline completo de SQL que puedes subir tal cual a tu portafolio.'),
    paso_sql('<p><b>Paso 1. La tabla base.</b> Completa la CTE <code>compras</code>: una fila por pedido <b>no cancelado</b>, con su <code>monto</code> total y <code>mes_n</code>, un número de mes que se pueda restar: '
             + f(r'12\cdot\text{año} + \text{mes} - 1') + ' (enero de 2025 es 24.300). Abajo, calcula <code>pedidos</code>, <code>clientes</code> (distintos) y <code>ticket</code> (promedio por pedido, redondeado a entero).</p>',
             [], CTE['compras'].replace("CAST(strftime('%Y', p.fecha) AS INTEGER) * 12 + CAST(strftime('%m', p.fecha) AS INTEGER) - 1", '...').replace("WHERE p.estado <> 'cancelado'", '-- falta el filtro'),
             CTE['compras'],
             'SELECT COUNT(*) AS pedidos, COUNT(DISTINCT cliente_id) AS clientes, ... AS ticket\nFROM compras;',
             'SELECT COUNT(*) AS pedidos, COUNT(DISTINCT cliente_id) AS clientes, ROUND(AVG(monto)) AS ticket\nFROM compras;',
             "mes_n = CAST(strftime('%Y', p.fecha) AS INTEGER) * 12 + CAST(strftime('%m', p.fecha) AS INTEGER) - 1; filtro WHERE p.estado <> 'cancelado'; ticket = ROUND(AVG(monto))."),
    paso_sql('<p><b>Paso 2. Cohortes.</b> Completa <code>cohorte</code>: para cada cliente, el <code>mes_n</code> de su primera compra válida (<code>cohorte_n</code>). Abajo, cuenta clientes por <b>año</b> de cohorte '
             '(<code>anio</code>, que sale de dividir <code>cohorte_n</code> por 12 con división entera, y <code>clientes</code>), en orden.</p>',
             ['compras'], 'cohorte AS (\n    ...\n)', CTE['cohorte'],
             'SELECT ... AS anio, COUNT(*) AS clientes\nFROM cohorte\nGROUP BY anio\nORDER BY anio;',
             'SELECT cohorte_n / 12 AS anio, COUNT(*) AS clientes\nFROM cohorte\nGROUP BY anio\nORDER BY anio;',
             'cohorte: SELECT cliente_id, MIN(mes_n) AS cohorte_n FROM compras GROUP BY cliente_id. El año es cohorte_n / 12 (división entera).', orden=True),
    paso_sql('<p><b>Paso 3. Retención.</b> Completa <code>actividad</code>: pares distintos (cliente, cohorte, <code>k</code>) donde ' + f('k') + ' es cuántos meses después de su primera compra volvió a comprar (' + f('k=0') + ' es el mes de entrada). '
             'Abajo, para las cohortes del <b>primer semestre de 2025</b> (de enero a junio), da la curva <code>k</code>, <code>activos</code> y <code>tasa</code> (activos / tamaño de esas cohortes, 3 decimales) para ' + f('k=0,\\dots,6') + '.</p>'
             '<p>¿Por qué solo esas cohortes? Los datos terminan en noviembre de 2026: una cohorte de octubre de 2026 no ha tenido 6 meses para volver. Mezclarla bajaría la tasa sin que nadie se haya ido. Eso se llama <b>censura</b>.</p>',
             ['compras', 'cohorte'], 'actividad AS (\n    ...\n)', CTE['actividad'],
             """SELECT k, COUNT(*) AS activos,
       ROUND(1.0 * COUNT(*) / (SELECT COUNT(*) FROM cohorte WHERE cohorte_n BETWEEN 2025 * 12 AND 2025 * 12 + 5), 3) AS tasa
FROM actividad
WHERE ...
GROUP BY k
ORDER BY k;""",
             """SELECT k, COUNT(*) AS activos,
       ROUND(1.0 * COUNT(*) / (SELECT COUNT(*) FROM cohorte WHERE cohorte_n BETWEEN 2025 * 12 AND 2025 * 12 + 5), 3) AS tasa
FROM actividad
WHERE cohorte_n BETWEEN 2025 * 12 AND 2025 * 12 + 5 AND k BETWEEN 0 AND 6
GROUP BY k
ORDER BY k;""",
             'actividad: SELECT DISTINCT c.cliente_id, h.cohorte_n, c.mes_n - h.cohorte_n AS k FROM compras c JOIN cohorte h ... Filtra cohorte_n entre 2025*12 y 2025*12+5 y k entre 0 y 6.', orden=True),
    paso_sql('<p><b>Paso 4. Clientes nuevos por mes, sin huecos.</b> Completa el calendario recursivo <code>cal(n)</code> con todos los <code>mes_n</code> desde el primero hasta el último de <code>compras</code>. '
             'Abajo, lista <code>mes</code> (texto <code>\'AAAA-MM\'</code>, ya armado con <code>printf</code>) y <code>nuevos</code> (clientes cuya cohorte es ese mes, 0 si ninguno), en orden. ¿Hay meses sin clientes nuevos?</p>',
             ['compras', 'cohorte'], 'cal(n) AS (\n    SELECT MIN(mes_n) FROM compras\n    UNION ALL\n    ...\n)', CTE['cal'],
             """, nuevos AS (SELECT cohorte_n, COUNT(*) AS n FROM cohorte GROUP BY cohorte_n)
SELECT printf('%04d-%02d', cal.n / 12, cal.n % 12 + 1) AS mes, ... AS nuevos
FROM cal LEFT JOIN nuevos ON nuevos.cohorte_n = cal.n
ORDER BY cal.n;""",
             """, nuevos AS (SELECT cohorte_n, COUNT(*) AS n FROM cohorte GROUP BY cohorte_n)
SELECT printf('%04d-%02d', cal.n / 12, cal.n % 12 + 1) AS mes, COALESCE(nuevos.n, 0) AS nuevos
FROM cal LEFT JOIN nuevos ON nuevos.cohorte_n = cal.n
ORDER BY cal.n;""",
             'El paso es SELECT n + 1 FROM cal WHERE n < (SELECT MAX(mes_n) FROM compras); los meses vacíos se rellenan con COALESCE(nuevos.n, 0).', orden=True, recursiva=True),
    paso_sql('<p><b>Paso 5. Tendencia del ingreso.</b> La CTE <code>mensual</code> (ya escrita) pone el ingreso de cada mes del calendario, con cero si no hubo ventas. Para los meses de <b>2026</b>, muestra <code>mes</code>, <code>ingreso</code>, '
             '<code>mm3</code> (media móvil de 3 meses, redondeada a entero) y <code>interanual</code> (variación porcentual contra el mismo mes del año anterior, con 1 decimal). '
             'Ojo: calcula las ventanas <b>antes</b> de filtrar 2026; si filtras primero, enero y febrero pierden sus meses anteriores y <code>LAG</code> no encuentra el año previo.</p>',
             ['compras', 'cal'], CTE['mensual'], CTE['mensual'],
             """, v AS (
    SELECT n, mes, ingreso,
           ROUND(AVG(ingreso) OVER (...)) AS mm3,
           ROUND(100.0 * (ingreso - LAG(ingreso, 12) OVER (ORDER BY n)) / LAG(ingreso, 12) OVER (ORDER BY n), 1) AS interanual
    FROM mensual
)
SELECT mes, ingreso, mm3, interanual FROM v WHERE ... ORDER BY n;""",
             """, v AS (
    SELECT n, mes, ingreso,
           ROUND(AVG(ingreso) OVER (ORDER BY n ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) AS mm3,
           ROUND(100.0 * (ingreso - LAG(ingreso, 12) OVER (ORDER BY n)) / LAG(ingreso, 12) OVER (ORDER BY n), 1) AS interanual
    FROM mensual
)
SELECT mes, ingreso, mm3, interanual FROM v WHERE mes >= '2026-01' ORDER BY n;""",
             "mm3: OVER (ORDER BY n ROWS BETWEEN 2 PRECEDING AND CURRENT ROW). Filtra al final: WHERE mes >= '2026-01'. LAG(ingreso, 12) funciona porque el calendario no tiene huecos.", orden=True, recursiva=True),
    paso_sql('<p><b>Paso 6. Segmentación RFM.</b> Para cada cliente con compras: <b>R</b>ecencia (días desde su última compra hasta el 2026-11-30), <b>F</b>recuencia (pedidos) y <b>M</b>onto (gasto total). '
             'Asigna cuartiles con <code>NTILE(4)</code> de modo que 4 sea siempre lo mejor (más reciente, más frecuente, más gasto) y <b>desempata por <code>cliente_id</code></b> para que el resultado no dependa de la base. '
             'Segmentos: <code>\'campeón\'</code> si r = 4 y f = 4; <code>\'en riesgo\'</code> si r ≤ 2 y f ≥ 3; <code>\'dormido\'</code> si r = 1 y f ≤ 2; <code>\'otro\'</code> en los demás casos. Devuelve <code>segmento</code>, <code>clientes</code> y <code>gasto_medio</code> (entero), de más a menos clientes.</p>',
             ['compras'], """rfm AS (
    SELECT cliente_id,
           julianday('2026-11-30') - julianday(MAX(fecha)) AS recencia,
           COUNT(*) AS frecuencia,
           SUM(monto) AS gasto
    FROM compras
    GROUP BY cliente_id
)""", """rfm AS (
    SELECT cliente_id,
           julianday('2026-11-30') - julianday(MAX(fecha)) AS recencia,
           COUNT(*) AS frecuencia,
           SUM(monto) AS gasto
    FROM compras
    GROUP BY cliente_id
)""",
             """, q AS (
    SELECT cliente_id, gasto,
           NTILE(4) OVER (ORDER BY ...) AS r,
           NTILE(4) OVER (ORDER BY ...) AS f
    FROM rfm
), s AS (
    SELECT gasto, CASE ... END AS segmento
    FROM q
)
SELECT segmento, COUNT(*) AS clientes, ROUND(AVG(gasto)) AS gasto_medio
FROM s GROUP BY segmento ORDER BY clientes DESC;""",
             """, q AS (
    SELECT cliente_id, gasto,
           NTILE(4) OVER (ORDER BY recencia DESC, cliente_id) AS r,
           NTILE(4) OVER (ORDER BY frecuencia, cliente_id) AS f
    FROM rfm
), s AS (
    SELECT gasto, CASE WHEN r = 4 AND f = 4 THEN 'campeón'
                       WHEN r <= 2 AND f >= 3 THEN 'en riesgo'
                       WHEN r = 1 AND f <= 2 THEN 'dormido'
                       ELSE 'otro' END AS segmento
    FROM q
)
SELECT segmento, COUNT(*) AS clientes, ROUND(AVG(gasto)) AS gasto_medio
FROM s GROUP BY segmento ORDER BY clientes DESC;""",
             'Para que 4 sea "más reciente", ordena por recencia DESC (más días = peor = cuartil 1). Frecuencia en orden ascendente. Agrega cliente_id al ORDER BY de cada NTILE. El CASE se evalúa en orden: el primer WHEN que se cumple gana.', orden=True),
], lab=True, fin='Tu informe para la gerenta: cuántos clientes nuevos llegan por mes y si la entrada se está frenando (desde julio de 2026 llegan menos de 10 por mes, contra unos 11 por mes en la primera mitad del año, entre 5 y 17); '
                 'qué fracción de una cohorte vuelve en los meses siguientes (entre 10 % y 21 % compra en cada uno de los seis meses siguientes, que no es lo mismo que "el 20 % vuelve alguna vez"); '
                 'cómo va el ingreso de 2026 contra 2025 (crece entre 61 % y 715 % según el mes; el ingreso sigue subiendo aunque la llegada de clientes nuevos se frena: vale la pena averiguar si lo sostienen los clientes antiguos); '
                 'y a quiénes apuntaría una campaña de reactivación (los "en riesgo": compraban seguido y dejaron de venir). Explica también por qué desempataste el NTILE: sin eso, otra base de datos podría poner a un cliente en otro segmento.')

S.lecciones += [rec, marcos, plan, dim, ctrl, lab]
S.subtitulo = 'Consultas, ventanas con marco, recursión, índices y su costo, modelado dimensional y transacciones'
SECCION = S.ordenar()
