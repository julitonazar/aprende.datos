"""Simulacros de entrevista: el curso antiguo más tres simulacros difíciles y una prueba técnica para llevar a casa."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, pasos_lab, intro_lab)

S = legado('entrevista')

def reloj(m): return f'<div class="reloj" data-min="{m}"><button>⏱ Empezar reloj de {m} minutos</button> <span></span></div>'

COMPRAS = """WITH compras AS (
    SELECT p.id AS pedido_id, p.cliente_id, p.fecha, SUM(d.cantidad * pr.precio) AS monto
    FROM pedidos p
    JOIN detalle d ON d.pedido_id = p.id
    JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado'
    GROUP BY p.id, p.cliente_id, p.fecha
)"""

# ============================================================ Simulacro 7: producto y métricas
AB_RATIO = """rng = np.random.default_rng(7)
n = 2000                                    # usuarios del grupo
pedidos = rng.poisson(rng.gamma(2.0, 1.0, n)) + 1          # pedidos por usuario (al menos 1)
estilo = rng.lognormal(10.5, 0.5, n)                       # ticket típico de cada usuario
u = np.repeat(np.arange(n), pedidos)                       # a qué usuario pertenece cada pedido
ticket = rng.lognormal(np.log(estilo[u]), 0.3)             # monto de cada pedido
Y = np.bincount(u, weights=ticket)                         # gasto total por usuario
N = pedidos.astype(float)
R = Y.sum() / N.sum()                                      # métrica: ingreso por pedido
"""
sim7 = Lec('sim7', 'Simulacro 7: caso de producto y métricas (35 minutos)', 'Descomponer el crecimiento, métricas de razón y su error estándar', 'Avanzado', [
    reloj(35)
    + '<p>En las entrevistas de científico de datos de producto, la mitad del puntaje está en <b>cómo estructuras</b> la pregunta. Este simulacro mezcla una descomposición de ingresos en SQL, '
      'su lectura en Python y una trampa estadística muy común: el error estándar de una métrica que es un cociente.</p>'
    + ideas('Toda métrica de negocio se puede descomponer en factores: ingreso = compradores × pedidos por comprador × ticket. Con logaritmos, el crecimiento se reparte exacto entre los factores.',
            'Si el experimento asigna <b>usuarios</b> pero la métrica se mide por <b>pedido</b> (ticket promedio, clics por sesión), los pedidos de un mismo usuario no son independientes: el error estándar "de libro" se queda corto. Se usa el <b>método delta</b>.',
            'Antes de calcular, define: período comparable, qué cuenta como compra, y cuál es la métrica principal y cuáles son de resguardo (guardrails).')
    + receta('Estructura para un caso de métricas', ['<b>Aclarar</b> el objetivo y el período (¿enero a noviembre contra el mismo período del año anterior?).',
        '<b>Descomponer</b> la métrica en factores y ver cuál se movió.', '<b>Segmentar</b> (región, canal, cohorte) para localizar el cambio.',
        '<b>Descartar</b> problemas de medición (un cambio en el registro, días faltantes).', '<b>Proponer</b> hipótesis y cómo probar cada una (un experimento, un análisis de cohortes).'])
    + formula('Descomposición logarítmica del crecimiento', r'\ln\frac{I_1}{I_0} = \ln\frac{C_1}{C_0} + \ln\frac{F_1}{F_0} + \ln\frac{T_1}{T_0},\qquad I = C\cdot F\cdot T',
              f('C') + ': compradores; ' + f('F') + ': pedidos por comprador; ' + f('T') + ': ticket. Cada término dividido por ' + f(r'\ln(I_1/I_0)') + ' es la fracción del crecimiento que explica ese factor; las fracciones suman 1.')
    + formula('Método delta para una métrica de razón', r'R=\frac{\bar Y}{\bar N},\qquad \operatorname{Var}(\hat R)\approx\frac{1}{n\,\bar N^{2}}\Big(s_Y^2 - 2R\,s_{YN} + R^2 s_N^2\Big)',
              f('Y_i') + ' y ' + f('N_i') + ': numerador y denominador del usuario ' + f('i') + ' (gasto y pedidos); ' + f('s^2') + ' y ' + f(r's_{YN}') + ': varianzas y covarianza entre usuarios. La unidad de análisis es la de asignación.')
    + deriv('De dónde sale el método delta', '<p>Con ' + f(r'g(a,b)=a/b') + ' y la expansión de Taylor de primer orden en torno a las medias ' + f(r'(\mu_Y,\mu_N)') + ':</p>'
        + F(r'g(\bar Y,\bar N)\approx \frac{\mu_Y}{\mu_N} + \frac{1}{\mu_N}(\bar Y-\mu_Y) - \frac{\mu_Y}{\mu_N^2}(\bar N-\mu_N).')
        + '<p>La varianza de una combinación lineal es ' + f(r'\frac{1}{\mu_N^2}\big[\operatorname{Var}\bar Y - 2R\operatorname{Cov}(\bar Y,\bar N) + R^2\operatorname{Var}\bar N\big]') + ', y como los usuarios son independientes, ' + f(r'\operatorname{Var}\bar Y=\sigma_Y^2/n') + ', etc. '
          'El error "ingenuo" trata los ' + f(r'\sum N_i') + ' pedidos como independientes: ignora que los pedidos de un mismo usuario se parecen (mismo estilo de compra) y subestima la varianza.</p>'),
    Ej('<p>Ingreso de enero a noviembre de 2025 y de 2026 (pedidos no cancelados) descompuesto en factores. Para cada <code>periodo</code> (año como texto) da <code>compradores</code> (clientes distintos), '
       '<code>frecuencia</code> (pedidos por comprador, 3 decimales), <code>ticket</code> (promedio por pedido, entero) e <code>ingreso</code>, en orden.</p>',
       COMPRAS + """, per AS (
    SELECT strftime('%Y', fecha) AS periodo, *
    FROM compras
    WHERE ...
)
SELECT periodo, ...
FROM per
GROUP BY periodo
ORDER BY periodo;""",
       COMPRAS + """, per AS (
    SELECT strftime('%Y', fecha) AS periodo, *
    FROM compras
    WHERE fecha >= '2025-01-01' AND strftime('%m', fecha) <= '11'
)
SELECT periodo, COUNT(DISTINCT cliente_id) AS compradores,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT cliente_id), 3) AS frecuencia,
       ROUND(AVG(monto)) AS ticket, SUM(monto) AS ingreso
FROM per
GROUP BY periodo
ORDER BY periodo;""",
       "Filtra fecha >= '2025-01-01' y strftime('%m', fecha) <= '11' (texto de dos dígitos, así que compara bien). frecuencia = 1.0 * COUNT(*) / COUNT(DISTINCT cliente_id).",
       tipo='sql', orden=True),
    Ej('<p>Con esos números, ¿qué fracción del crecimiento del ingreso explica cada factor? Calcula las tres fracciones de la descomposición logarítmica (compradores, frecuencia, ticket) y guarda la lista. Deben sumar 1.</p>',
       """C = [139, 228]
Fr = [2.403, 3.544]
T = [50606, 51385]
I = [16902540, 41519220]
total = np.log(I[1] / I[0])
fracciones = ...
resultado = fracciones""",
       """C = [139, 228]
Fr = [2.403, 3.544]
T = [50606, 51385]
I = [16902540, 41519220]
total = np.log(I[1] / I[0])
fracciones = [np.log(C[1] / C[0]) / total, np.log(Fr[1] / Fr[0]) / total, np.log(T[1] / T[0]) / total]
resultado = fracciones""",
       'Cada fracción es ln(x₁/x₀) / ln(I₁/I₀).', orden=True, rt=0.005),
    '<p>Un 55 % del crecimiento viene de tener más compradores, un 43 % de que cada uno compra más seguido y casi nada del ticket. En la entrevista, eso cambia la conversación: no es un tema de precios sino de captación y recompra. '
    '(Las fracciones suman casi 1 y no exacto porque la frecuencia y el ticket están redondeados.)</p>',
    Ej('<p>Un experimento asigna <b>usuarios</b> al azar y la métrica es <b>ingreso por pedido</b>. Con los datos simulados de un grupo, calcula el error estándar ingenuo (desviación de los tickets dividida por la raíz del número de pedidos) '
       'y el del método delta a nivel de usuario. Guarda <code>[R, se_ingenuo, se_delta]</code>.</p>',
       AB_RATIO + """se_ingenuo = ...
s2Y, s2N, sYN = Y.var(ddof=1), N.var(ddof=1), np.cov(Y, N)[0, 1]
se_delta = ...
resultado = [R, se_ingenuo, se_delta]""",
       AB_RATIO + """se_ingenuo = ticket.std(ddof=1) / np.sqrt(len(ticket))
s2Y, s2N, sYN = Y.var(ddof=1), N.var(ddof=1), np.cov(Y, N)[0, 1]
se_delta = np.sqrt((s2Y - 2 * R * sYN + R**2 * s2N) / (n * N.mean()**2))
resultado = [R, se_ingenuo, se_delta]""",
       'se_delta = sqrt((s²_Y − 2R·s_YN + R²·s²_N) / (n · N̄²)).', orden=True),
    '<p>El error estándar correcto (unos 660 pesos) es casi 1,8 veces el ingenuo (unos 370). Un "intervalo del 95 %" armado con el ingenuo en realidad cubre el valor verdadero cerca del 73 % de las veces: '
    'en un experimento, eso se traduce en declarar ganadores que no lo son. La razón es que los pedidos de un mismo usuario se parecen (el mismo estilo de compra) y no son 5.888 observaciones independientes sino 2.000. '
    'Alternativas equivalentes: bootstrap remuestreando <b>usuarios</b> (no pedidos) o una regresión con errores agrupados por usuario.</p>',
    propuestos([
        ('"El número de sesiones en la aplicación subió 10 %, pero las compras no se movieron." ¿Cómo lo investigas?',
         'Primero, medición: ¿cambió cómo se cuenta una sesión (una actualización que corta sesiones en dos)? Luego descompón compras = sesiones × conversión por sesión: si la conversión cayó en la misma proporción, las sesiones nuevas son de baja intención (por ejemplo, notificaciones que abren la app). '
         'Segmenta por fuente de tráfico, dispositivo y usuarios nuevos o antiguos. Si las sesiones extra vienen de una campaña, compárala con un grupo de control.'),
        ('Propón una métrica principal y dos de resguardo para un experimento que muestra productos recomendados en el carrito.',
         'Principal: ingreso por usuario (no por pedido, para no premiar menos pedidos más grandes), en la ventana del experimento. Resguardo: tasa de conversión (que no baje porque el carrito distrae), tasa de devoluciones y tiempo de carga de la página. '
         'Unidad de asignación: usuario; error estándar a nivel de usuario.'),
        ('Un experimento sube la conversión 2 % pero baja el ticket 3 %. ¿Lo lanzas?',
         'Depende de la métrica que importa: el ingreso por usuario cambia aproximadamente ' + f(r'(1{,}02)(0{,}97)-1\approx -1\,\%') + ', así que en ingreso empeora, salvo que los nuevos compradores tengan valor futuro (recompra) que el experimento no alcanza a medir. '
         'Revisaría intervalos de las dos métricas, si el efecto es heterogéneo (quizás funciona en un segmento) y el margen, no solo el ingreso.'),
    ]),
    check([
        ('¿Por qué conviene descomponer con logaritmos y no con diferencias?', 'Porque el logaritmo convierte el producto en suma: las contribuciones suman exacto el crecimiento total, sin un término de interacción.'),
        ('¿Cuál es la unidad de análisis para el error estándar de un experimento?', 'La unidad de asignación (por lo general el usuario), aunque la métrica se mida por pedido o por sesión.'),
        ('¿Qué pasa si usas el error estándar ingenuo en una métrica de razón?', 'Lo subestimas: los intervalos quedan demasiado angostos y declaras efectos que no existen más seguido que el 5 % nominal.'),
    ]),
])

# ============================================================ Simulacro 8: SQL con ventanas
sim8 = Lec('sim8', 'Simulacro 8: SQL avanzado con ventanas (35 minutos)', 'Rachas (gaps and islands), medianas sin MEDIAN, rankings con empates y tiempo hasta la segunda compra', 'Avanzado', [
    reloj(35)
    + '<p>Cuatro preguntas del tipo que separa a quien sabe ventanas de quien las memorizó. Antes de escribir, di en voz alta cómo vas a tratar los empates y los pedidos cancelados.</p>'
    + ideas('<b>Islas y huecos:</b> en una secuencia de períodos con actividad, ' + c('periodo − ROW_NUMBER()') + ' es constante dentro de cada tramo consecutivo. Agrupar por esa diferencia da las rachas.',
            '<b>Mediana sin MEDIAN:</b> numera dentro del grupo y quédate con la fila del medio (o las dos del medio si hay un número par).',
            '<b>Empates:</b> ROW_NUMBER los rompe arbitrariamente, RANK salta puestos y DENSE_RANK no. "Los 2 más vendidos" con empates es una pregunta para aclarar, no para adivinar.')
    + deriv('Por qué funciona el truco de las islas', '<p>Sea ' + f(r'm_1<m_2<\dots<m_k') + ' la lista ordenada de meses con compra de un cliente y ' + f('r_j=j') + ' su número de fila. Si ' + f(r'm_{j+1}=m_j+1') + ' (meses seguidos), entonces ' + f(r'm_{j+1}-r_{j+1} = m_j+1-(j+1) = m_j - r_j') + ': la diferencia no cambia. '
        'Si hay un hueco, ' + f(r'm_{j+1}\ge m_j+2') + ' y la diferencia sube al menos en 1. Por lo tanto la diferencia es constante exactamente dentro de cada racha y distinta entre rachas: es una etiqueta de grupo.</p>'),
    Ej('<p><b>Rachas.</b> Para cada cliente, la racha más larga de <b>meses consecutivos</b> con al menos un pedido no cancelado. Muestra los 5 clientes con la racha más larga: <code>cliente_id</code> y <code>racha</code>, desempatando por <code>cliente_id</code> menor.</p>',
       COMPRAS + """, m AS (
    SELECT DISTINCT cliente_id,
           CAST(strftime('%Y', fecha) AS INTEGER) * 12 + CAST(strftime('%m', fecha) AS INTEGER) AS mes_n
    FROM compras
)
-- completa
""",
       COMPRAS + """, m AS (
    SELECT DISTINCT cliente_id,
           CAST(strftime('%Y', fecha) AS INTEGER) * 12 + CAST(strftime('%m', fecha) AS INTEGER) AS mes_n
    FROM compras
), g AS (
    SELECT cliente_id, mes_n - ROW_NUMBER() OVER (PARTITION BY cliente_id ORDER BY mes_n) AS grupo
    FROM m
), r AS (
    SELECT cliente_id, grupo, COUNT(*) AS largo FROM g GROUP BY cliente_id, grupo
)
SELECT cliente_id, MAX(largo) AS racha
FROM r
GROUP BY cliente_id
ORDER BY racha DESC, cliente_id
LIMIT 5;""",
       'g: mes_n − ROW_NUMBER() OVER (PARTITION BY cliente_id ORDER BY mes_n) AS grupo; cuenta filas por (cliente, grupo) y toma el máximo por cliente.', tipo='sql', orden=True),
    Ej('<p><b>Mediana del ticket por región</b> (pedidos no cancelados, región del cliente), solo regiones con al menos 30 pedidos. SQLite no tiene <code>MEDIAN</code>. Columnas <code>region</code> y <code>mediana</code>, de mayor a menor mediana.</p>',
       COMPRAS + """, t AS (
    SELECT c.region, cp.monto,
           ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY cp.monto) AS rn,
           COUNT(*) OVER (PARTITION BY c.region) AS n
    FROM compras cp JOIN clientes c ON c.id = cp.cliente_id
)
SELECT region, ... AS mediana
FROM t
WHERE ...
GROUP BY region
ORDER BY mediana DESC;""",
       COMPRAS + """, t AS (
    SELECT c.region, cp.monto,
           ROW_NUMBER() OVER (PARTITION BY c.region ORDER BY cp.monto) AS rn,
           COUNT(*) OVER (PARTITION BY c.region) AS n
    FROM compras cp JOIN clientes c ON c.id = cp.cliente_id
)
SELECT region, AVG(monto) AS mediana
FROM t
WHERE n >= 30 AND rn IN ((n + 1) / 2, (n + 2) / 2)
GROUP BY region
ORDER BY mediana DESC;""",
       'Con división entera, (n + 1) / 2 y (n + 2) / 2 son la misma fila si n es impar y las dos del medio si es par: promédialas.', tipo='sql', orden=True),
    '<p>Compara con el promedio: en la Región Metropolitana el ticket promedio es unos 50 mil pesos y la mediana unos 37 mil. La distribución tiene cola a la derecha (pocos pedidos grandes); para un informe, la mediana describe mejor el pedido "típico".</p>',
    Ej('<p><b>Los 2 productos más vendidos de cada categoría en 2026</b> (unidades, pedidos no cancelados), <b>con empates</b>: si dos productos empatan, los dos van, y el puesto siguiente es el 2 (no el 3). '
       'Columnas <code>categoria</code>, <code>nombre</code>, <code>unidades</code>, <code>puesto</code>, ordenadas por categoría, puesto y nombre.</p>',
       """WITH u AS (
    SELECT pr.categoria, pr.nombre, SUM(d.cantidad) AS unidades
    FROM pedidos p JOIN detalle d ON d.pedido_id = p.id JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado' AND p.fecha >= '2026-01-01'
    GROUP BY pr.id, pr.categoria, pr.nombre
), r AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY categoria ORDER BY unidades DESC) AS puesto FROM u
)
SELECT categoria, nombre, unidades, puesto FROM r WHERE puesto <= 2 ORDER BY categoria, puesto, nombre;""",
       """WITH u AS (
    SELECT pr.categoria, pr.nombre, SUM(d.cantidad) AS unidades
    FROM pedidos p JOIN detalle d ON d.pedido_id = p.id JOIN productos pr ON pr.id = d.producto_id
    WHERE p.estado <> 'cancelado' AND p.fecha >= '2026-01-01'
    GROUP BY pr.id, pr.categoria, pr.nombre
), r AS (
    SELECT *, DENSE_RANK() OVER (PARTITION BY categoria ORDER BY unidades DESC) AS puesto FROM u
)
SELECT categoria, nombre, unidades, puesto FROM r WHERE puesto <= 2 ORDER BY categoria, puesto, nombre;""",
       'Cambia ROW_NUMBER por DENSE_RANK. Mira Deportes: hay dos empates.', tipo='sql', orden=True),
    Ej('<p><b>Tiempo hasta la segunda compra.</b> Entre los clientes con al menos un pedido no cancelado, da <code>clientes</code>, <code>con_segunda</code> (cuántos hicieron una segunda compra válida) y <code>dias_promedio</code> '
       '(días promedio entre la primera y la segunda, 1 decimal). Desempata pedidos del mismo día por <code>pedido_id</code>.</p>',
       COMPRAS + """, s AS (
    SELECT cliente_id, fecha,
           ... AS siguiente,
           ROW_NUMBER() OVER (PARTITION BY cliente_id ORDER BY fecha, pedido_id) AS rn
    FROM compras
)
SELECT COUNT(*) AS clientes, ... AS con_segunda, ... AS dias_promedio
FROM s
WHERE rn = 1;""",
       COMPRAS + """, s AS (
    SELECT cliente_id, fecha,
           LEAD(fecha) OVER (PARTITION BY cliente_id ORDER BY fecha, pedido_id) AS siguiente,
           ROW_NUMBER() OVER (PARTITION BY cliente_id ORDER BY fecha, pedido_id) AS rn
    FROM compras
)
SELECT COUNT(*) AS clientes, SUM(siguiente IS NOT NULL) AS con_segunda,
       ROUND(AVG(julianday(siguiente) - julianday(fecha)), 1) AS dias_promedio
FROM s
WHERE rn = 1;""",
       'LEAD(fecha) OVER (PARTITION BY cliente_id ORDER BY fecha, pedido_id); AVG ignora los NULL de quienes no volvieron.', tipo='sql'),
    '<p>Ojo con interpretar ese promedio: solo incluye a quienes <b>ya</b> volvieron. Los clientes recientes que todavía no vuelven (pero volverán) quedan fuera, y eso sesga el promedio hacia tiempos cortos. Es censura, igual que en el análisis de cohortes; la herramienta correcta es una curva de supervivencia (Kaplan–Meier).</p>',
    propuestos([
        ('¿Cómo cambiarías la consulta de rachas para que cuente <b>semanas</b> consecutivas en vez de meses?',
         "Reemplaza mes_n por un número de semana continuo, por ejemplo <code>CAST((julianday(fecha) - julianday('2024-01-01')) / 7 AS INTEGER)</code> (que no se reinicia cada año, a diferencia de <code>strftime('%W')</code>). El resto queda igual."),
        ('Te piden el percentil 90 del ticket por región. Adapta la consulta de la mediana.',
         'Con ' + c('rn') + ' y ' + c('n') + ', toma la fila ' + c('rn = CAST(0.9 * n + 0.9999 AS INTEGER)') + ' (el techo de ' + f('0{,}9n') + ', definición del percentil "más cercano por arriba"), o interpola entre ' + f(r'\lfloor 0{,}9(n-1)\rfloor+1') + ' y la siguiente. Hay varias definiciones; en la entrevista, di cuál usas.'),
        ('En "los 3 clientes que más gastaron por región", ¿qué responderías si hay empate en el tercer lugar?',
         'Preguntar qué prefiere el negocio. ROW_NUMBER con un desempate explícito (por ejemplo, el id o la fecha de registro) da exactamente 3; RANK o DENSE_RANK incluyen a todos los empatados y pueden dar 4 o más. Lo importante es que el resultado no dependa de un orden arbitrario de la base.'),
    ]),
    check([
        ('¿Por qué mes − ROW_NUMBER() identifica rachas?', 'Porque dentro de meses consecutivos ambos suben de a 1 y la diferencia no cambia; un hueco la hace saltar.'),
        ('¿Qué diferencia hay entre RANK y DENSE_RANK con un empate en el primer lugar?', 'RANK da 1, 1, 3; DENSE_RANK da 1, 1, 2.'),
        ('¿Qué sesgo tiene el promedio de días hasta la segunda compra?', 'Excluye a quienes todavía no vuelven (censura): tiende a subestimar el tiempo.'),
    ]),
])

# ============================================================ Simulacro 9: probabilidad
MARKOV = """estados = ['nuevo', 'activo', 'en riesgo']            # transitorios; 'perdido' es absorbente
Q = np.array([[0.0, 0.5, 0.3],      # desde nuevo:     a activo 0,5; a en riesgo 0,3; (perdido 0,2)
              [0.0, 0.7, 0.2],      # desde activo:    sigue activo 0,7; en riesgo 0,2; (perdido 0,1)
              [0.0, 0.3, 0.3]])     # desde en riesgo: vuelve a activo 0,3; sigue 0,3; (perdido 0,4)
"""
sim9 = Lec('sim9', 'Simulacro 9: probabilidad (30 minutos)', 'Bayes con dos pruebas, el coleccionista de cupones y cadenas de Markov absorbentes', 'Avanzado', [
    reloj(30)
    + '<p>Tres problemas de probabilidad como los de una entrevista de científico de datos o cuantitativa. Primero resuélvelos en papel, después comprueba con código (en la entrevista te pedirán las dos cosas: la cuenta y una simulación que la confirme).</p>'
    + ideas('Con una prevalencia baja, una prueba muy buena igual da mayoría de falsos positivos. En forma de <b>chances</b>, Bayes es multiplicar: chances posteriores = chances previas × razón de verosimilitud.',
            'Esperanzas de "cuánto falta para..." se descomponen en etapas: si cada etapa es geométrica, la esperanza total es la suma de las esperanzas de las etapas.',
            'En una cadena de Markov con estados absorbentes, la <b>matriz fundamental</b> ' + f(r'(I-Q)^{-1}') + ' da cuántas veces se visita cada estado antes de absorber.')
    + formula('Bayes en chances', r'\underbrace{\frac{P(F\mid +)}{P(\bar F\mid +)}}_{\text{chances posteriores}} = \underbrace{\frac{P(F)}{P(\bar F)}}_{\text{previas}}\times \underbrace{\frac{P(+\mid F)}{P(+\mid \bar F)}}_{\text{razón de verosimilitud}}',
              'Con dos pruebas condicionalmente independientes, se multiplica por las dos razones.')
    + formula('Coleccionista de cupones', r'\mathbb E[T_n] = \sum_{i=0}^{n-1}\frac{n}{n-i} = n\,H_n \approx n\ln n + 0{,}5772\,n + \tfrac12',
              'Tras tener ' + f('i') + ' distintos, cada intento trae uno nuevo con probabilidad ' + f(r'(n-i)/n') + ': la espera es geométrica con media ' + f(r'n/(n-i)') + '.')
    + deriv('Matriz fundamental de una cadena absorbente', '<p>Ordena los estados en transitorios y absorbentes, con ' + f('Q') + ' las probabilidades entre transitorios. La probabilidad de estar en ' + f('j') + ' tras ' + f('k') + ' pasos partiendo de ' + f('i') + ' (sin haber absorbido) es ' + f(r'(Q^k)_{ij}') + '. El número esperado de visitas es</p>'
        + F(r'N_{ij}=\sum_{k\ge0}(Q^k)_{ij} = \big[(I-Q)^{-1}\big]_{ij},')
        + '<p>la serie geométrica de matrices, que converge porque desde todo estado transitorio se puede absorber (el radio espectral de ' + f('Q') + ' es menor que 1). El tiempo esperado hasta la absorción es la suma de cada fila: ' + f(r't = N\mathbf 1') + '. '
          'Si cada mes activo deja un margen ' + f('m') + ', el valor de vida del cliente desde ' + f('i') + ' es ' + f(r'm\,N_{i,\text{activo}}') + ' (sin descontar).</p>'),
    Ej('<p><b>Alertas de fraude.</b> El 0,5 % de las compras es fraude. Un sistema alerta en el 95 % de los fraudes y en el 2 % de las compras legítimas. (a) Si salta una alerta, ¿cuál es la probabilidad de fraude? '
       '(b) Un segundo sistema, con las mismas tasas e independiente del primero dado el tipo de compra, también alerta. ¿Y ahora? Guarda <code>[p_una, p_dos]</code>.</p>',
       """prev, sens, fpr = 0.005, 0.95, 0.02
def posterior(chances_previas, razon):
    ...
chances0 = prev / (1 - prev)
razon = sens / fpr
resultado = [posterior(chances0, razon), posterior(chances0, razon**2)]""",
       """prev, sens, fpr = 0.005, 0.95, 0.02
def posterior(chances_previas, razon):
    ch = chances_previas * razon
    return ch / (1 + ch)
chances0 = prev / (1 - prev)
razon = sens / fpr
resultado = [posterior(chances0, razon), posterior(chances0, razon**2)]""",
       'Chances posteriores = chances previas × razón; probabilidad = ch / (1 + ch).', orden=True),
    '<p>Con una alerta, solo uno de cada cinco casos marcados es fraude (19 %): por eso las alertas van a revisión humana y no a bloqueo automático. Con dos alertas independientes sube a 92 %. '
    'En la entrevista, pregunta si las dos alertas son de verdad independientes: si usan las mismas variables, la segunda aporta mucho menos.</p>',
    Ej('<p><b>Coleccionista.</b> Cada pedido trae uno de los 36 productos al azar (todos igual de probables). ¿Cuántos pedidos se esperan hasta haber visto los 36? Calcula ' + f('nH_n') + ' exacto y compruébalo con 2.000 simulaciones '
       '(<code>rng = np.random.default_rng(0)</code>; en cada simulación, sortea de a un pedido con <code>rng.integers(36)</code> hasta completar). Guarda <code>[exacto, simulado]</code>.</p>',
       """n = 36
exacto = ...
rng = np.random.default_rng(0)
largos = []
for _ in range(2000):
    vistos, k = set(), 0
    for _ in range(10_000):          # tope de seguridad
        ...
    largos.append(k)
resultado = [exacto, np.mean(largos)]""",
       """n = 36
exacto = n * sum(1 / i for i in range(1, n + 1))
rng = np.random.default_rng(0)
largos = []
for _ in range(2000):
    vistos, k = set(), 0
    for _ in range(10_000):          # tope de seguridad
        vistos.add(int(rng.integers(n)))
        k += 1
        if len(vistos) == n:
            break
    largos.append(k)
resultado = [exacto, np.mean(largos)]""",
       'exacto = n · Σ 1/i. En el ciclo: agrega rng.integers(n) a vistos, suma 1 a k y corta (break) cuando len(vistos) == n.', orden=True),
    Ej('<p><b>Vida de un cliente.</b> Cada mes un cliente está nuevo, activo, en riesgo o perdido (absorbente), con las transiciones de la matriz. Calcula la matriz fundamental y guarda '
       '<code>[meses esperados hasta perderse partiendo de nuevo, meses activos esperados partiendo de nuevo, probabilidad de que un cliente en riesgo vuelva alguna vez a activo]</code>. '
       'Para lo último, piensa en una cadena donde "activo" también es absorbente.</p>',
       MARKOV + """N = ...
vida = ...
meses_activo = ...
# cadena auxiliar: desde en riesgo, se absorbe en activo (prob. 0,3) o en perdido (0,4); se queda con 0,3
p_vuelve = ...
resultado = [vida, meses_activo, p_vuelve]""",
       MARKOV + """N = np.linalg.inv(np.eye(3) - Q)
vida = N[0].sum()
meses_activo = N[0, 1]
# cadena auxiliar: desde en riesgo, se absorbe en activo (prob. 0,3) o en perdido (0,4); se queda con 0,3
p_vuelve = 0.3 / (1 - 0.3)
resultado = [vida, meses_activo, p_vuelve]""",
       'N = inv(I − Q); la vida es la suma de la fila de nuevo; los meses activos, la entrada (nuevo, activo). Desde en riesgo: p = 0,3 + 0,3·p, así que p = 0,3/0,7.', orden=True),
    '<p>Un cliente nuevo dura en promedio 5,2 meses antes de perderse, y de esos está unos 2,9 meses activo. Si cada mes activo deja 8.000 pesos de margen, su valor de vida esperado es unos 23.500 pesos: '
    'ese es el techo razonable para lo que cuesta captarlo. Y de cada 7 clientes en riesgo, 3 vuelven a estar activos alguna vez: una campaña para ese segmento tiene un piso de 43 % de "éxito" sin hacer nada, que hay que descontar al medir su efecto.</p>',
    propuestos([
        ('Lanzas una moneda justa hasta obtener dos caras seguidas. ¿Cuántos lanzamientos esperas?',
         'Estados: 0 caras seguidas (' + f('e_0') + '), 1 cara (' + f('e_1') + '). ' + f(r'e_0 = 1+\tfrac12 e_1+\tfrac12 e_0') + ', ' + f(r'e_1 = 1+\tfrac12\cdot 0+\tfrac12 e_0') + '. Resolviendo: ' + f('e_0=6') + '. (Para cara-sello, en cambio, son 4: los patrones que se traslapan consigo mismos tardan más.)'),
        ('Dos variables independientes uniformes en [0, 1]. ¿Cuál es ' + f(r'P(X+Y>1{,}5)') + ' y ' + f(r'\mathbb E[\max(X,Y)]') + '?',
         'La región ' + f(r'x+y>1{,}5') + ' es un triángulo de catetos 0,5: área ' + f(r'0{,}125') + '. ' + f(r'P(\max\le t)=t^2') + ', densidad ' + f('2t') + ' y ' + f(r'\mathbb E[\max]=\int_0^1 2t^2\,dt = 2/3') + '.'),
        ('Un test A/B tiene 20 métricas y ninguna tiene efecto real. Si pruebas cada una al 5 %, ¿cuál es la probabilidad de al menos un "significativo"? ¿Qué corrección propones?',
         f(r'1-0{,}95^{20}\approx 0{,}64') + '. Declarar una métrica principal antes del experimento; para las secundarias, Bonferroni (' + f(r'\alpha/20') + ') o Benjamini–Hochberg si se tolera una tasa de falsos descubrimientos.'),
    ]),
    check([
        ('¿Por qué con prevalencia baja una prueba buena da muchos falsos positivos?', 'Porque los legítimos son tantos que un 2 % de ellos supera al 95 % de los pocos fraudes.'),
        ('¿Qué representa la entrada (i, j) de la matriz fundamental?', 'El número esperado de visitas al estado transitorio j partiendo de i antes de la absorción.'),
        ('¿Cuántos intentos se esperan para el último cupón cuando falta uno de n?', f('n') + ': la espera es geométrica con probabilidad ' + f('1/n') + '.'),
    ]),
])

# ============================================================ Prueba para llevar a casa
BASE_TH = """ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])
det = pd.read_csv('detalle.csv')
prod = pd.read_csv('productos.csv')
m = (det.merge(prod.rename(columns={'id': 'producto_id'}), on='producto_id', validate='many_to_one')
        .merge(ped.rename(columns={'id': 'pedido_id'}), on='pedido_id', validate='many_to_one'))
m = m[m['estado'] != 'cancelado']
compras = (m.assign(monto=m['cantidad'] * m['precio'])
            .groupby(['pedido_id', 'cliente_id', 'fecha'], as_index=False)['monto'].sum())
X_COLS = ['recencia', 'frecuencia', 'monto', 'antiguedad', 'recientes']
"""
lab = Lec('lab-entrevista', 'Prueba técnica para llevar a casa: ¿qué clientes volverán a comprar?', 'Variables a una fecha de corte, validación temporal, línea base, modelo, decisión con presupuesto y prueba final',
          'Avanzado', [
    intro_lab('Una empresa te manda su prueba técnica: <i>"Tenemos presupuesto para contactar al 30 % de nuestros clientes con una campaña. Construye un modelo que diga a quiénes, '
              'estima cuánto mejor es que nuestra regla actual (contactar a los que compraron más recientemente) y entréganos el código y tus conclusiones."</i> '
              'Es el formato más común después de la entrevista de SQL, y lo que más se evalúa es que la validación sea honesta.',
              'variables calculadas a una fecha de corte (sin mirar el futuro), etiqueta en una ventana posterior, validación temporal con varios cortes, línea base, regularización elegida en validación, precisión entre los primeros k y una evaluación final única.',
              '<b>El error que reprueba la prueba:</b> calcular las variables con toda la historia y separar al azar. Entonces el modelo "ve" compras posteriores al corte y el número es fantasía. '
              'Aquí cada fila es (cliente, fecha de corte): variables con lo anterior al corte, etiqueta con los 90 días siguientes.'),
    *pasos_lab(BASE_TH, [
        dict(texto='<p><b>Paso 1. La tabla a una fecha de corte.</b> Completa <code>tabla(corte)</code>: para cada cliente con compras <b>antes</b> del corte, '
                   '<code>recencia</code> (días desde la última compra), <code>frecuencia</code> (pedidos), <code>monto</code> (gasto total), <code>antiguedad</code> (días desde la primera compra), '
                   '<code>recientes</code> (pedidos en los 90 días previos) y la etiqueta <code>vuelve</code> (1 si compra en los 90 días desde el corte, incluido el día del corte). '
                   'Para el corte <code>2025-06-01</code>, guarda <code>[clientes, tasa de vuelve, recencia media]</code>.</p>',
             ini="""def tabla(corte, H=90):
    corte = pd.Timestamp(corte)
    pasado = compras[compras['fecha'] < corte]
    futuro = ...
    t = pasado.groupby('cliente_id').agg(ultima=('fecha', 'max'), primera=('fecha', 'min'),
                                        frecuencia=('pedido_id', 'count'), monto=('monto', 'sum'))
    t['recencia'] = ...
    t['antiguedad'] = ...
    t['recientes'] = pasado[pasado['fecha'] >= corte - pd.Timedelta(days=90)].groupby('cliente_id').size().reindex(t.index, fill_value=0)
    t['vuelve'] = ...
    t['corte'] = corte
    return t.drop(columns=['ultima', 'primera']).reset_index()
t0 = tabla('2025-06-01')
""",
             sol="""def tabla(corte, H=90):
    corte = pd.Timestamp(corte)
    pasado = compras[compras['fecha'] < corte]
    futuro = compras[(compras['fecha'] >= corte) & (compras['fecha'] < corte + pd.Timedelta(days=H))]
    t = pasado.groupby('cliente_id').agg(ultima=('fecha', 'max'), primera=('fecha', 'min'),
                                        frecuencia=('pedido_id', 'count'), monto=('monto', 'sum'))
    t['recencia'] = (corte - t['ultima']).dt.days
    t['antiguedad'] = (corte - t['primera']).dt.days
    t['recientes'] = pasado[pasado['fecha'] >= corte - pd.Timedelta(days=90)].groupby('cliente_id').size().reindex(t.index, fill_value=0)
    t['vuelve'] = t.index.isin(futuro['cliente_id']).astype(int)
    t['corte'] = corte
    return t.drop(columns=['ultima', 'primera']).reset_index()
t0 = tabla('2025-06-01')
""",
             fin="resultado = [len(t0), t0['vuelve'].mean(), t0['recencia'].mean()]",
             pista="futuro: compras con fecha >= corte y < corte + 90 días. recencia = (corte − ultima).dt.days. vuelve = t.index.isin(futuro['cliente_id']).astype(int).", orden=True),
        dict(texto='<p><b>Paso 2. Separación temporal.</b> Entrenamiento: los cortes <code>2025-03-01</code>, <code>2025-06-01</code> y <code>2025-09-01</code> apilados (la ventana de etiqueta del último termina el 30 de noviembre, antes del corte de validación). '
                   'Validación: <code>2025-12-01</code>. Prueba: <code>2026-08-01</code> (su ventana termina antes del fin de los datos). Guarda <code>[filas de entrenamiento, de validación, de prueba, tasa de vuelve en prueba]</code>.</p>'
                   '<p>¿Por qué no al azar? Porque un mismo cliente aparece en varios cortes, y porque en producción el modelo siempre predice el futuro con datos del pasado: la validación debe imitar eso.</p>',
             ini="""tr = ...
va = ...
te = ...
""",
             sol="""tr = pd.concat([tabla(c) for c in ['2025-03-01', '2025-06-01', '2025-09-01']], ignore_index=True)
va = tabla('2025-12-01')
te = tabla('2026-08-01')
""",
             fin="resultado = [len(tr), len(va), len(te), te['vuelve'].mean()]",
             pista="pd.concat([tabla(c) for c in [...]], ignore_index=True) para el entrenamiento; tabla('2025-12-01') y tabla('2026-08-01').", orden=True),
        dict(texto='<p><b>Paso 3. La regla actual.</b> La empresa contacta a quienes compraron más recientemente: su puntaje es <code>−recencia</code>. Calcula en <b>validación</b> su AUC y su <b>precisión entre el 30 % mejor puntuado</b> '
                   '(fracción de los contactados que efectivamente vuelve; ordena de mayor a menor puntaje con <code>kind=\'stable\'</code> y toma los primeros ' + f(r'\lceil 0{,}3n\rceil') + '). '
                   'Guarda <code>[auc_regla, precision_regla, tasa_base]</code>; la tasa base es la precisión de contactar al azar.</p>',
             ini="""from sklearn.metrics import roc_auc_score
def precision_top(y, puntaje, q=0.3):
    k = int(np.ceil(q * len(y)))
    orden = np.argsort(-np.asarray(puntaje, float), kind='stable')
    return ...
auc_regla = ...
prec_regla = ...
""",
             sol="""from sklearn.metrics import roc_auc_score
def precision_top(y, puntaje, q=0.3):
    k = int(np.ceil(q * len(y)))
    orden = np.argsort(-np.asarray(puntaje, float), kind='stable')
    return np.asarray(y)[orden[:k]].mean()
auc_regla = roc_auc_score(va['vuelve'], -va['recencia'])
prec_regla = precision_top(va['vuelve'], -va['recencia'])
""",
             fin="resultado = [auc_regla, prec_regla, va['vuelve'].mean()]",
             pista="np.asarray(y)[orden[:k]].mean(); el AUC de la regla es roc_auc_score(va['vuelve'], -va['recencia']).", orden=True),
        dict(texto='<p><b>Paso 4. Un modelo y su regularización.</b> Pipeline: <code>log1p</code> a las variables (todas son conteos o montos asimétricos), estandarizar y regresión logística. '
                   'Prueba ' + c('C') + ' en 0,01, 0,1, 1 y 10, entrenando con <code>tr</code> y midiendo AUC en <code>va</code>. Guarda la lista de AUC en ese orden.</p>',
             ini="""from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
def modelo(C):
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=C, max_iter=1000))
Cs = [0.01, 0.1, 1, 10]
aucs = []
for C in Cs:
    ...
""",
             sol="""from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
def modelo(C):
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=C, max_iter=1000))
Cs = [0.01, 0.1, 1, 10]
aucs = []
for C in Cs:
    mod = modelo(C).fit(tr[X_COLS], tr['vuelve'])
    aucs.append(roc_auc_score(va['vuelve'], mod.predict_proba(va[X_COLS])[:, 1]))
""",
             fin='resultado = aucs',
             pista="mod = modelo(C).fit(tr[X_COLS], tr['vuelve']) y roc_auc_score(va['vuelve'], mod.predict_proba(va[X_COLS])[:, 1]).", orden=True),
        dict(texto='<p><b>Paso 5. ¿Sirve para la decisión?</b> Con el ' + c('C') + ' de mejor AUC en validación, calcula la precisión entre el 30 % mejor puntuado en validación y compárala con la de la regla. '
                   'Guarda <code>[C_elegido, precision_modelo, precision_regla]</code>. Con 152 clientes en validación (46 contactados), una diferencia de unos pocos puntos puede ser ruido: anótalo para tus conclusiones.</p>',
             ini="""C_elegido = ...
mod = modelo(C_elegido).fit(tr[X_COLS], tr['vuelve'])
prec_modelo = ...
""",
             sol="""C_elegido = Cs[int(np.argmax(aucs))]
mod = modelo(C_elegido).fit(tr[X_COLS], tr['vuelve'])
prec_modelo = precision_top(va['vuelve'], mod.predict_proba(va[X_COLS])[:, 1])
""",
             fin='resultado = [C_elegido, prec_modelo, prec_regla]',
             pista='C_elegido = Cs[int(np.argmax(aucs))]; precision_top con predict_proba(va[X_COLS])[:, 1].', orden=True),
        dict(texto='<p><b>Paso 6. Evaluación final, una sola vez.</b> Reentrena con entrenamiento + validación (las mismas decisiones) y evalúa en la <b>prueba</b> (corte 2026-08-01): AUC y precisión del 30 % para el modelo y para la regla. '
                   'Guarda <code>[auc_modelo, auc_regla, precision_modelo, precision_regla]</code>. Estos son los números de tu informe.</p>',
             ini="""final = modelo(C_elegido).fit(..., ...)
p_te = final.predict_proba(te[X_COLS])[:, 1]
""",
             sol="""trva = pd.concat([tr, va], ignore_index=True)
final = modelo(C_elegido).fit(trva[X_COLS], trva['vuelve'])
p_te = final.predict_proba(te[X_COLS])[:, 1]
""",
             fin="resultado = [roc_auc_score(te['vuelve'], p_te), roc_auc_score(te['vuelve'], -te['recencia']), precision_top(te['vuelve'], p_te), precision_top(te['vuelve'], -te['recencia'])]",
             pista="trva = pd.concat([tr, va], ignore_index=True); final = modelo(C_elegido).fit(trva[X_COLS], trva['vuelve']).", orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tus conclusiones para la empresa: la regla actual ya es buena (AUC 0,67) porque la recencia es la variable que más informa; el modelo, con regularización fuerte (C = 0,01, elegida en validación), '
                 'mejora el AUC a 0,73 en la prueba y, entre los 73 clientes que se contactarían, acierta 55 contra 47 de la regla (75 % contra 64 %, con una tasa base de 49 %). '
                 'Di también lo que no sabes: la prueba tiene 243 clientes, así que esa diferencia de 8 clientes tiene bastante incertidumbre (un bootstrap de clientes daría su intervalo), y "vuelve" no es lo mismo que "vuelve gracias a la campaña": '
                 'para medir el efecto de contactar hay que hacer un experimento con un grupo de control. Sube a tu GitHub el cuaderno con estas seis etapas y un README con estas conclusiones.')

S.lecciones += [sim7, sim8, sim9, lab]
S.subtitulo = 'SQL, Python, estadística, probabilidad, casos de producto y una prueba para llevar a casa'
SECCION = S.ordenar()
