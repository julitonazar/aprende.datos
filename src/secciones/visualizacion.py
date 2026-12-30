"""Visualización de datos: amplía el curso antiguo con percepción, gramática, color, densidades, mapas,
alta dimensión, incertidumbre y narrativa, con derivaciones, problemas tipo control y un laboratorio."""
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('visualizacion')
for _l in S.lecciones:   # lecciones legadas de nivel panorama que deben ir antes de sus versiones a fondo
    if _l.id in ('honesto', 'multiples'): _l.nivel = 'Intermedio'
PLT = "import matplotlib.pyplot as plt\n"
EST = "df = pd.read_csv('estudiantes.csv')\n"

# ============================================================ percepción
v1 = Lec('percepcion', 'Percepción: cómo lee el ojo un gráfico', 'Jerarquía de Cleveland y McGill, ley de Stevens, ley de Weber y la relación de aspecto', 'Básico', [
    ideas('Un gráfico <b>codifica</b> números en propiedades visuales (posición, largo, ángulo, área, color). No todas se leen con la misma precisión: la posición sobre un eje común es la mejor; el área y el color, las peores.',
          'La ley de Stevens dice que percibimos una magnitud como una potencia de la real: el área se subestima (exponente cerca de 0,7), así que los círculos proporcionales engañan.',
          'La ley de Weber dice que notamos diferencias <b>relativas</b>: por eso conviene alinear las barras a una base común y agregar referencias.',
          'La relación de aspecto cambia cómo se leen las pendientes. Cleveland propuso elegirla para que las pendientes típicas queden cerca de 45°.'),
    '<h3>La jerarquía de Cleveland y McGill</h3><p>En 1984 William Cleveland y Robert McGill midieron, con experimentos, qué tan bien juzgan las personas razones entre dos valores según cómo se codifican. '
    'El resultado es un orden de precisión que sigue siendo la base del diseño de gráficos:</p>'
    + tabla(['precisión', 'codificación', 'gráfico típico'], [
        ['1 (mejor)', 'posición sobre una escala común', 'puntos o barras alineadas a un mismo eje'],
        ['2', 'posición sobre escalas no alineadas', 'paneles con el mismo eje, pero separados'],
        ['3', 'largo, dirección, ángulo', 'barras apiladas (segmentos interiores), torta'],
        ['4', 'área', 'círculos proporcionales, treemap'],
        ['5', 'volumen, curvatura', 'barras 3D'],
        ['6 (peor)', 'sombreado, saturación del color', 'mapas de calor, coropletas']])
    + '<p>La consecuencia práctica: si la pregunta pide comparar valores con precisión, usa posición (un gráfico de puntos o de barras). Reserva el área y el color para cuando la posición ya está ocupada (por ejemplo, en un mapa, donde la posición es la geografía).</p>'
    + '<h3>Ley de Stevens: no vemos las áreas como son</h3>'
    + formula('Ley de la potencia de Stevens', r'\psi(I) = k\,I^{\beta}\qquad\Longrightarrow\qquad \frac{\psi(I_2)}{\psi(I_1)} = \Big(\frac{I_2}{I_1}\Big)^{\beta}',
              'Exponentes aproximados medidos por Stevens: largo β ≈ 1, área β ≈ 0,7, volumen β ≈ 0,6.')
    + deriv('Derivación: cuánto hay que agrandar un círculo para que se vea el doble', '<p>Si un círculo tiene el doble de área que otro, la razón percibida es ' + f(r'2^{0{,}7}\approx 1{,}62') + ': se ve 62 % más grande, no 100 %. '
        'Para que la razón <b>percibida</b> sea ' + f('r') + ' necesitamos ' + f(r'(A_2/A_1)^{\beta} = r') + ', es decir ' + f(r'A_2/A_1 = r^{1/\beta}') + '. Con ' + f(r'\beta=0{,}7') + ' y ' + f('r=2') + ', el área debe crecer ' + f(r'2^{1/0{,}7}\approx 2{,}69') + ' veces.</p>'
        '<p>Como el área de un círculo es ' + f(r'\pi\rho^2') + ', el radio que respeta el área real es ' + f(r'\rho\propto v^{1/2}') + '; el que compensa la percepción es ' + f(r'\rho\propto v^{1/(2\beta)}') + '. El cartógrafo James Flannery (1971) propuso un exponente de 0,57 para el radio, muy cerca de ' + f(r'1/(2\cdot 0{,}87)') + ' que corresponde a su estimación de β para círculos. '
        'Aun así, la mayoría de los manuales recomiendan escalar por área real y agregar una leyenda: compensar engaña a quien sí lee bien las áreas.</p>')
    + '<h3>Ley de Weber: diferencias relativas</h3><p>La diferencia mínima que notamos, ' + f(r'\Delta I') + ', es proporcional a la magnitud: ' + f(r'\Delta I / I \approx \text{constante}') + '. '
      'Dos barras de 98 y 100 cm son difíciles de distinguir; dos de 2 y 4 cm, no. Por eso Cleveland recomendaba la <b>alineación</b> (todas las barras desde la misma base) y las <b>líneas de referencia</b>: al comparar la parte que sobra respecto de una referencia, la diferencia relativa se agranda.</p>'
    + '<h3>Atributos preatentivos</h3><p>Algunas propiedades (un color distinto, una orientación, un tamaño) se detectan "sin buscar", en menos de un cuarto de segundo, aunque haya muchos elementos. '
      'Combinaciones de dos propiedades (el único punto rojo <i>y</i> grande) ya exigen buscar uno por uno. Úsalo para <b>resaltar</b>: un color fuerte para lo importante, gris para el resto.</p>'
    + '<h3>Relación de aspecto y el banking a 45°</h3><p>El mismo gráfico de líneas cambia de mensaje si lo estiras: alto y angosto, todo parece dispararse; bajo y ancho, todo parece plano. '
      'Cleveland, McGill y McGill (1988) mostraron que juzgamos mejor las pendientes cuando los segmentos están cerca de 45°, y propusieron elegir la relación de aspecto con ese criterio.</p>'
    + deriv('Derivación: la relación de aspecto que pone la pendiente mediana en 45°', '<p>Sea una serie con segmentos de pendiente ' + f(r's_i=\Delta y_i/\Delta x_i') + ' en unidades de los datos, y un gráfico de ancho ' + f('W') + ' y alto ' + f('H') + ' que muestra los rangos ' + f(r'R_x') + ' y ' + f(r'R_y') + '. '
        'Un segmento se dibuja con pendiente ' + f(r's_i\cdot\frac{H/R_y}{W/R_x}') + '. Si llamamos ' + f(r'\alpha=H/W') + ' a la relación de aspecto y pedimos que la mediana de las pendientes dibujadas en valor absoluto sea 1 (45°):</p>'
        + F(r'\operatorname{mediana}_i|s_i|\cdot\alpha\,\frac{R_x}{R_y} = 1\quad\Longrightarrow\quad \alpha = \frac{R_y}{R_x\cdot\operatorname{mediana}_i|s_i|}.')
        + '<p>Es la versión más simple (banking por la mediana). Cleveland también propuso promediar ángulos ponderados por el largo de cada segmento, que da valores parecidos.</p>')
    + ojo('La relación de aspecto no es neutral: es una decisión de diseño que debes poder justificar. Usar el banking como punto de partida evita estirar el gráfico a conveniencia del mensaje.'),
    demo(PLT + EST + """m = df.groupby('comuna')['paes_mat'].mean().sort_values()
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
axs[0].pie(m.values[:6], labels=m.index[:6]); axs[0].set_title('Torta: ¿cuál es mayor?')
axs[1].plot(m.values[:6], range(6), 'o', color='#264653'); axs[1].set_yticks(range(6), m.index[:6])
axs[1].set_title('Puntos alineados: se lee al tiro'); axs[1].set_xlabel('PAES Matemática promedio')
plt.tight_layout(); plt.show()""", 'Las mismas seis comunas en una torta y en un gráfico de puntos. En la torta casi no se ve la diferencia; en los puntos, sí.', pkgs='matplotlib'),
    Ej('<p>Con la ley de Stevens (' + f(r'\beta=0{,}7') + ' para áreas), calcula para las razones reales de área ' + c('[2, 4, 10]') + ': la razón <b>percibida</b> y el factor por el que habría que multiplicar el área para que se perciba la razón real. Guarda ambas en un arreglo, primero las tres percibidas.</p>',
       "beta = 0.7\nr = np.array([2, 4, 10])\npercibida = ...\nnecesaria = ...\nresultado = np.concatenate([percibida, necesaria])",
       "beta = 0.7\nr = np.array([2, 4, 10])\npercibida = r ** beta\nnecesaria = r ** (1 / beta)\nresultado = np.concatenate([percibida, necesaria])",
       'Percibida = r^β; necesaria = r^(1/β).', orden=True),
    Ej('<p>Haz un gráfico de puntos de Cleveland: el promedio de ' + c('paes_mat') + ' por comuna, <b>ordenado de menor a mayor</b> (ordenar es lo que hace legible el gráfico). '
       'Se corrige leyendo las posiciones horizontales de los puntos desde el objeto ' + c('ax') + '.</p>',
       PLT + EST + "m = df.groupby('comuna')['paes_mat'].mean()\nm = ...   # ordénala\nfig, ax = plt.subplots(figsize=(6, 5))\nax.plot(m.values, range(len(m)), 'o', color='#264653')\nax.set_yticks(range(len(m)), m.index)\nax.set_xlabel('PAES Matemática promedio')\nplt.show()\nresultado = ax.lines[0].get_xdata()",
       PLT + EST + "m = df.groupby('comuna')['paes_mat'].mean()\nm = m.sort_values()\nfig, ax = plt.subplots(figsize=(6, 5))\nax.plot(m.values, range(len(m)), 'o', color='#264653')\nax.set_yticks(range(len(m)), m.index)\nax.set_xlabel('PAES Matemática promedio')\nplt.show()\nresultado = ax.lines[0].get_xdata()",
       'm.sort_values() ordena de menor a mayor.', orden=True, pkgs='matplotlib'),
    Ej('<p>Banking a 45°: con los pedidos por mes de la tienda (eje x en meses 0, 1, 2…), calcula las pendientes entre meses consecutivos, su mediana en valor absoluto y la relación de aspecto ' + f(r'\alpha=R_y/(R_x\cdot\text{mediana}|s_i|)') + '. '
       'Guarda ' + f(r'\alpha') + ' y dibuja la serie con ' + c('figsize=(8, 8 * alfa)') + '.</p>',
       PLT + "ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\ny = ped.set_index('fecha').resample('MS').size().to_numpy(float)\nx = np.arange(len(y))\npendientes = ...\nRx, Ry = x.max() - x.min(), y.max() - y.min()\nalfa = ...\nfig, ax = plt.subplots(figsize=(8, 8 * alfa)); ax.plot(x, y, color='#264653'); plt.show()\nresultado = alfa",
       PLT + "ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\ny = ped.set_index('fecha').resample('MS').size().to_numpy(float)\nx = np.arange(len(y))\npendientes = np.diff(y) / np.diff(x)\nRx, Ry = x.max() - x.min(), y.max() - y.min()\nalfa = Ry / (Rx * np.median(np.abs(pendientes)))\nfig, ax = plt.subplots(figsize=(8, 8 * alfa)); ax.plot(x, y, color='#264653'); plt.show()\nresultado = alfa",
       'pendientes = np.diff(y) / np.diff(x); alfa = Ry / (Rx * mediana de |pendientes|).', pkgs='matplotlib'),
    propuestos([
        ('Un informe muestra la población de dos comunas con círculos: el radio del segundo es el doble del primero. ¿Cuántas veces mayor es la población que representa? ¿Cuántas veces mayor se percibe (β = 0,7)?',
         'El área crece ' + f(r'2^2=4') + ' veces, así que la población es 4 veces mayor (si se escaló bien, por área). Se percibe ' + f(r'4^{0{,}7}\approx 2{,}64') + ' veces mayor. Si alguien escaló mal, <b>por radio</b>, la población sería solo el doble y se vería 2,64 veces mayor: un error de 32 %.'),
        ('Ordena de más a menos precisa, según Cleveland y McGill, la lectura de un porcentaje en: (a) una torta, (b) barras horizontales alineadas, (c) un mapa coroplético, (d) barras apiladas (segmento del medio).',
         '(b) posición en escala común; (d) largo sin base común; (a) ángulo; (c) color. Si el dato es geográfico, el mapa puede valer la pena igual, pero acompáñalo de un gráfico de puntos para leer valores.'),
        ('Una serie tiene ' + f(r'R_x=24') + ' meses, ' + f(r'R_y=60') + ' unidades y pendiente mediana absoluta de 5 unidades por mes. ¿Qué relación de aspecto da el banking? Si el gráfico mide 900 px de ancho, ¿cuánto de alto?',
         f(r'\alpha = 60/(24\cdot5)=0{,}5') + '. Alto ' + f(r'=0{,}5\cdot900=450') + ' px.'),
    ]),
    check([
        ('¿Por qué un gráfico de puntos ordenado suele ganarle a una torta?', 'Porque usa posición en una escala común, la codificación que mejor se lee, y el orden facilita comparar.'),
        ('¿Qué dice la ley de Weber sobre comparar barras largas casi iguales?', 'Que la diferencia relativa es chica y cuesta verla; una línea de referencia o mostrar la diferencia directamente ayuda.'),
        ('¿Para qué sirve el banking a 45°?', 'Para elegir la relación de aspecto con un criterio y no a conveniencia: las pendientes cerca de 45° se comparan mejor.'),
    ]),
])

# ============================================================ gramática
v2 = Lec('gramatica', 'La gramática de los gráficos', 'Datos ordenados, mapeos estéticos, geometrías, estadísticas, escalas, coordenadas y facetas', 'Básico', [
    ideas('Leland Wilkinson (<i>The Grammar of Graphics</i>, 1999) propuso describir cualquier gráfico como una combinación de piezas independientes, igual que una oración se arma con palabras. Hadley Wickham la llevó a la práctica en ggplot2 (2010).',
          'Las piezas: datos, <b>mapeos estéticos</b> (qué variable va a x, y, color, tamaño), <b>geometrías</b> (puntos, líneas, barras), <b>estadísticas</b> (contar, promediar, suavizar), <b>escalas</b>, <b>coordenadas</b> y <b>facetas</b>.',
          'La gramática funciona sobre <b>datos ordenados</b> (tidy): una fila por observación y una columna por variable.',
          'Una torta es una barra apilada en coordenadas polares: cambiar una pieza cambia el gráfico entero.'),
    '<h3>Las piezas</h3>' + tabla(['pieza', 'pregunta que responde', 'ejemplo'], [
        ['datos', '¿qué tabla?', 'estudiantes, una fila por estudiante'],
        ['mapeo estético', '¿qué variable va a cada canal visual?', 'x = nem, y = paes_mat, color = dependencia'],
        ['geometría', '¿con qué marca se dibuja?', 'punto, línea, barra, área, texto'],
        ['estadística', '¿se transforma antes de dibujar?', 'identidad, contar en tramos (histograma), promedio por grupo, suavizado'],
        ['escala', '¿cómo se traduce cada valor a la estética?', 'lineal, logarítmica, raíz (para áreas), paleta de colores'],
        ['coordenadas', '¿en qué sistema se ubica?', 'cartesianas, polares, una proyección geográfica'],
        ['facetas', '¿se divide en paneles?', 'un panel por sexo (small multiples)']])
    + '<p>Escribir el gráfico como oración obliga a pensar cada decisión: "<i>puntos</i> con <i>x = nem</i>, <i>y = paes_mat</i>, <i>color = dependencia</i>, con <i>escala lineal</i>, <i>facetas por sexo</i>". '
      'Un histograma es "barras con estadística <i>contar en tramos</i>"; un gráfico de barras de promedios es "barras con estadística <i>promedio por grupo</i>". Ver la estadística escondida evita errores, como olvidar que una barra resume a cientos de personas.</p>'
    + '<h3>Escalas: de dato a pantalla</h3>'
    + formula('Escala lineal y logarítmica', r'\text{lineal: } p(v) = r_0 + \frac{v-d_0}{d_1-d_0}(r_1-r_0),\qquad \text{log: } p(v) = r_0 + \frac{\log v-\log d_0}{\log d_1-\log d_0}(r_1-r_0)',
              'El dominio [d₀, d₁] son los datos; el rango [r₀, r₁], los píxeles (o colores). La escala log pone a igual distancia las razones iguales: de 10 a 100 ocupa lo mismo que de 100 a 1.000.')
    + '<p>La escala log es la correcta cuando importan las <b>razones</b> (crecimiento, ingresos, poblaciones) o los datos cubren varios órdenes de magnitud. En una escala log, una serie que crece a tasa constante se ve como una recta, porque ' + f(r'\log(y_0(1+g)^t) = \log y_0 + t\log(1+g)') + '. '
      'Para tamaños de puntos se usa la escala <b>raíz</b> (radio ' + f(r'\propto\sqrt v') + '), para que el <i>área</i> sea proporcional al valor.</p>'
    + '<h3>Datos ordenados (tidy)</h3><p>Wickham (2014) definió los datos ordenados: cada variable en una columna, cada observación en una fila, cada tipo de unidad en una tabla. '
      'Una tabla "ancha" con columnas ' + c('paes_mat') + ' y ' + c('paes_lec') + ' tiene una variable (la prueba) escondida en los nombres de columnas; para mapear "prueba" a color o a facetas hay que pasarla a formato "largo" con ' + c('melt') + '.</p>'
    + receta('Diseñar un gráfico con la gramática', ['Escribe la pregunta y elige la unidad de cada fila.', 'Deja la tabla en formato largo (una fila por lo que se dibuja).', 'Decide los mapeos: lo más importante a posición (x, y); lo secundario a color o facetas.', 'Elige la geometría y la estadística (¿cada fila es una marca o se resume?).', 'Elige escalas (lineal o log, desde cero o no) y coordenadas.', 'Agrega títulos que digan la conclusión y anotaciones.'])
    + ojo('Mapear una variable continua a color y otra a tamaño en el mismo gráfico casi nunca funciona: son las codificaciones menos precisas. Mejor facetas o dos gráficos.'),
    demo(PLT + EST + """def grafico(datos, x, y, color, geom='punto', ax=None):
    # una mini-gramática: mismo mapeo, distinta geometría
    ax = ax or plt.gca()
    for i, (g, d) in enumerate(datos.groupby(color)):
        if geom == 'punto': ax.scatter(d[x], d[y], s=6, alpha=0.4, label=g)
        elif geom == 'promedio':
            t = d.groupby(x)[y].mean(); ax.plot(t.index, t.values, marker='o', label=g)
    ax.set_xlabel(x); ax.set_ylabel(y); ax.legend(fontsize=7)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
grafico(df, 'nem', 'paes_mat', 'dependencia', 'punto', axs[0])
grafico(df, 'quintil', 'paes_mat', 'dependencia', 'promedio', axs[1])
plt.tight_layout(); plt.show()""", 'Una función que recibe datos, mapeos y una geometría: cambiar una pieza cambia el gráfico.', pkgs='matplotlib'),
    Ej('<p>Implementa las escalas lineal y logarítmica (base 10) con dominio ' + f('[10, 100000]') + ' y rango ' + f('[0, 500]') + ' píxeles, y aplícalas a ' + c('[100, 1000, 10000]') + '. Guarda las tres posiciones lineales seguidas de las tres logarítmicas. Fíjate en lo que pasa con las lineales.</p>',
       "def lineal(v, d0, d1, r0, r1):\n    return ...\ndef logaritmica(v, d0, d1, r0, r1):\n    return ...\nv = np.array([100, 1000, 10000])\nresultado = np.concatenate([lineal(v, 10, 1e5, 0, 500), logaritmica(v, 10, 1e5, 0, 500)])",
       "def lineal(v, d0, d1, r0, r1):\n    return r0 + (v - d0) / (d1 - d0) * (r1 - r0)\ndef logaritmica(v, d0, d1, r0, r1):\n    return lineal(np.log10(v), np.log10(d0), np.log10(d1), r0, r1)\nv = np.array([100, 1000, 10000])\nresultado = np.concatenate([lineal(v, 10, 1e5, 0, 500), logaritmica(v, 10, 1e5, 0, 500)])",
       'La logarítmica es la lineal aplicada a log10(v), log10(d0) y log10(d1).', orden=True),
    Ej('<p>Pasa a formato largo la tabla ancha de promedios por dependencia: columnas ' + c('dependencia') + ', ' + c('prueba') + ' (con valores ' + c('paes_mat') + ' o ' + c('paes_lec') + ') y ' + c('puntaje') + '. '
       'Después dibuja barras agrupadas mapeando la prueba a color.</p>',
       PLT + EST + "ancha = df.groupby('dependencia')[['paes_mat', 'paes_lec']].mean().reset_index()\nlarga = ...\nresultado = larga",
       PLT + EST + "ancha = df.groupby('dependencia')[['paes_mat', 'paes_lec']].mean().reset_index()\nlarga = ancha.melt(id_vars='dependencia', var_name='prueba', value_name='puntaje')\nfig, ax = plt.subplots(figsize=(6, 3))\nlarga.pivot(index='dependencia', columns='prueba', values='puntaje').plot.barh(ax=ax)\nplt.show()\nresultado = larga",
       "ancha.melt(id_vars='dependencia', var_name='prueba', value_name='puntaje')", pkgs='matplotlib'),
    Ej('<p>Una torta es una barra apilada en coordenadas polares: cada porción va desde el ángulo acumulado anterior hasta el siguiente. Calcula los ángulos <b>finales</b> (en grados) de las porciones de ' + c('dependencia') + ', ordenadas de mayor a menor frecuencia. El último debe ser 360.</p>',
       EST + "p = df['dependencia'].value_counts(normalize=True)   # ya viene de mayor a menor\nangulos = ...\nresultado = angulos",
       EST + "p = df['dependencia'].value_counts(normalize=True)   # ya viene de mayor a menor\nangulos = 360 * p.cumsum()\nresultado = angulos",
       'Suma acumulada de las proporciones, por 360.', orden=True),
    propuestos([
        ('Describe con la gramática (datos, mapeos, geometría, estadística, escala, coordenadas, facetas) un histograma de ' + c('nem') + ' por sexo en dos paneles.',
         'Datos: estudiantes. Mapeo: x = nem. Geometría: barras. Estadística: contar en tramos (y = conteo o densidad). Escala: lineal. Coordenadas: cartesianas. Facetas: por sexo, con el mismo eje x en ambos paneles.'),
        ('Una serie crece 7 % al año durante 10 años desde 100. ¿Qué forma tiene en escala lineal y en escala log? ¿Cuál es la pendiente en la escala log (base 10)?',
         'En lineal es una curva exponencial que se empina; en log es una recta. La pendiente es ' + f(r'\log_{10}1{,}07\approx 0{,}0294') + ' por año: el valor final es ' + f(r'100\cdot1{,}07^{10}\approx 196{,}7') + ', y ' + f(r'\log_{10}196{,}7-\log_{10}100\approx 0{,}294') + '.'),
        ('Una tabla tiene columnas ' + c('comuna, tasa_2024, tasa_2025, tasa_2026') + '. ¿Está ordenada? ¿Qué forma necesita para dibujar una línea por comuna con el año en x?',
         'No: el año es una variable escondida en los nombres de columnas. Hay que pasarla a largo con columnas ' + c('comuna, anio, tasa') + ' (por ejemplo con ' + c("melt(id_vars='comuna')") + ' y extrayendo el año del nombre).'),
    ]),
    check([
        ('¿Qué estadística usa un histograma?', 'Contar observaciones por tramos de x; la barra dibuja ese conteo, no un dato individual.'),
        ('¿Cuándo conviene una escala logarítmica?', 'Cuando importan las razones o los datos abarcan varios órdenes de magnitud.'),
        ('¿Por qué la gramática pide datos en formato largo?', 'Porque cada variable debe estar en una columna para poder mapearla a una estética.'),
    ]),
])

# ============================================================ color
LUM = """from matplotlib import colors
def lineal(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def luminancia(hexa):
    r, g, b = lineal(colors.to_rgb(hexa))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
"""
v3 = Lec('color-perceptual', 'Color con fundamento: luminancia, escalas y daltonismo', 'Espacios de color, luminancia relativa, contraste, paletas perceptualmente uniformes y escalas divergentes', 'Intermedio', [
    ideas('El color tiene tres dimensiones perceptuales: <b>tono</b> (rojo, azul…), <b>luminosidad</b> (claro u oscuro) y <b>saturación</b>. La luminosidad es la que mejor transmite orden y cantidad.',
          'RGB no es perceptualmente uniforme: pasos iguales en RGB no se ven iguales. CIELAB (CIE, 1976) aproxima un espacio donde las distancias sí corresponden a diferencias percibidas.',
          'Una paleta secuencial debe tener luminosidad <b>monótona</b>. El arcoíris (jet) no la tiene: sube y baja, y crea bordes falsos.',
          'El contraste entre colores se mide con la luminancia relativa; las pautas WCAG piden al menos 4,5:1 para texto y 3:1 para elementos gráficos.'),
    '<h3>De sRGB a luminancia</h3><p>Los valores de un color en pantalla (sRGB, entre 0 y 1) no son proporcionales a la luz emitida: tienen una corrección gamma. Para calcular cuánta luz percibe el ojo primero se "linealiza" cada canal y después se ponderan los canales según la sensibilidad del ojo, que es máxima en el verde.</p>'
    + formula('Luminancia relativa (sRGB, WCAG 2)', r'c_{\text{lin}} = \begin{cases} c/12{,}92 & c\le 0{,}04045\\ \big((c+0{,}055)/1{,}055\big)^{2{,}4} & c>0{,}04045\end{cases},\qquad L = 0{,}2126\,R_{\text{lin}} + 0{,}7152\,G_{\text{lin}} + 0{,}0722\,B_{\text{lin}}')
    + formula('Razón de contraste', r'\text{contraste} = \frac{L_{\text{claro}} + 0{,}05}{L_{\text{oscuro}} + 0{,}05}\ \in [1, 21]',
              'Las pautas de accesibilidad WCAG 2.1 piden 4,5:1 para texto normal, 3:1 para texto grande y 3:1 para los elementos gráficos que hay que distinguir (líneas, barras).')
    + '<p>La luminosidad percibida no es lineal en ' + f('L') + ': CIELAB define ' + f(r'L^* = 116\,f(L) - 16') + ', con ' + f(r'f(t)=t^{1/3}') + ' si ' + f(r't>(6/29)^3') + ' y ' + f(r'f(t)=t/(3(6/29)^2)+4/29') + ' si no. ' + f(r'L^*') + ' va de 0 (negro) a 100 (blanco) y pasos iguales de ' + f(r'L^*') + ' se ven aproximadamente iguales.</p>'
    + '<h3>Tres tipos de escala</h3>' + tabla(['tipo', 'cuándo', 'cómo se construye', 'ejemplos'], [
        ['secuencial', 'cantidades de menor a mayor', 'un tono (o pocos) con luminosidad monótona', 'viridis, cividis, Blues'],
        ['divergente', 'hay un centro con significado (0, el promedio, la meta)', 'dos tonos que se oscurecen hacia los extremos y un centro claro', 'RdBu, PuOr, BrBG'],
        ['categórica', 'grupos sin orden', 'tonos distintos con luminosidad parecida; no más de 6 a 8', 'tab10, Set2']])
    + '<p>Viridis fue diseñada para matplotlib (van der Walt y Smith, 2015) con luminosidad que sube en forma pareja y que sigue siendo ordenada para la mayoría de las personas con daltonismo y en blanco y negro. El arcoíris (jet) tiene la luminosidad más alta en el medio (amarillo y cian): el ojo ve bandas donde los datos no cambian y no puede ordenar los colores.</p>'
    + '<h3>Daltonismo</h3><p>Cerca del 8 % de los hombres y el 0,5 % de las mujeres de ascendencia norte-europea tienen alguna deficiencia en la percepción del rojo y el verde (las más comunes son la deuteranomalía y la protanomalía). '
      'La regla práctica: no codifiques una diferencia <b>solo</b> con rojo contra verde; asegúrate de que los colores se distingan también en luminosidad, y refuerza con forma, posición o etiquetas directas.</p>'
    + deriv('Derivación: por qué una escala divergente necesita dos pendientes', '<p>Con datos en ' + f(r'[v_{\min}, v_{\max}]') + ' y un centro ' + f('v_c') + ' que no está al medio, una normalización lineal simple manda ' + f('v_c') + ' a un color que no es el central. La normalización de dos pendientes usa una recta a cada lado:</p>'
        + F(r'n(v) = \begin{cases} \tfrac12\,\dfrac{v-v_{\min}}{v_c-v_{\min}} & v\le v_c\\[2mm] \tfrac12 + \tfrac12\,\dfrac{v-v_c}{v_{\max}-v_c} & v>v_c\end{cases}')
        + '<p>Así ' + f(r'n(v_c)=\tfrac12') + ' siempre cae en el color neutro. El costo: una unidad a la izquierda y una a la derecha pueden ocupar distinto largo de la paleta. Si quieres que pesen igual, usa límites simétricos ' + f(r'v_c\pm\max|v-v_c|') + '.</p>')
    + ojo('El color de fondo cambia cómo se ve un color (contraste simultáneo): el mismo gris se ve más claro sobre negro que sobre blanco. En mapas de calor y coropletas, no confíes en leer valores exactos por el color: agrega etiquetas o un gráfico complementario.'),
    demo(PLT + LUM + """import matplotlib
def Lstar(Y):
    d = 6 / 29
    return 116 * np.where(Y > d**3, np.cbrt(Y), Y / (3 * d * d) + 4 / 29) - 16
t = np.linspace(0, 1, 128)
fig, ax = plt.subplots(figsize=(7, 3))
for nombre in ['viridis', 'cividis', 'jet']:
    rgb = matplotlib.colormaps[nombre](t)[:, :3]
    ax.plot(t, Lstar(lineal(rgb) @ [0.2126, 0.7152, 0.0722]), label=nombre)
ax.set_xlabel('posición en la paleta'); ax.set_ylabel('luminosidad L*'); ax.legend(); plt.show()""",
         'La luminosidad L* a lo largo de tres paletas: viridis y cividis suben parejo; jet sube y baja.', pkgs='matplotlib'),
    Ej('<p>Calcula la luminancia relativa del azul petróleo ' + c('#264653') + ' y su razón de contraste con el blanco y con el rosado ' + c('#b84a62') + '. Guarda ' + c('[L_azul, contraste_blanco, contraste_rosado]') + '. ¿Pasa el umbral de 3:1 para elementos gráficos contra el rosado?</p>',
       LUM + "def contraste(a, b):\n    la, lb = luminancia(a), luminancia(b)\n    return ...\nresultado = [luminancia('#264653'), contraste('#264653', 'white'), contraste('#264653', '#b84a62')]",
       LUM + "def contraste(a, b):\n    la, lb = luminancia(a), luminancia(b)\n    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)\nresultado = [luminancia('#264653'), contraste('#264653', 'white'), contraste('#264653', '#b84a62')]",
       '(L del más claro + 0,05) / (L del más oscuro + 0,05).', orden=True, pkgs='matplotlib'),
    Ej('<p>Revisa si la luminosidad es monótona: toma 64 colores equiespaciados de ' + c('viridis') + ' y de ' + c('jet') + ', calcula ' + f(r'L^*') + ' y cuenta cuántas veces cambia de signo la diferencia entre colores consecutivos (cada cambio es un máximo o mínimo local, es decir, un borde falso). Guarda ' + c('[cambios_viridis, cambios_jet]') + '.</p>',
       LUM + "import matplotlib\ndef Lstar(Y):\n    d = 6 / 29\n    return 116 * np.where(Y > d**3, np.cbrt(Y), Y / (3 * d * d) + 4 / 29) - 16\ndef cambios(nombre):\n    rgb = matplotlib.colormaps[nombre](np.linspace(0, 1, 64))[:, :3]\n    L = Lstar(lineal(rgb) @ [0.2126, 0.7152, 0.0722])\n    s = np.sign(np.diff(L))\n    return ...\nresultado = [cambios('viridis'), cambios('jet')]",
       LUM + "import matplotlib\ndef Lstar(Y):\n    d = 6 / 29\n    return 116 * np.where(Y > d**3, np.cbrt(Y), Y / (3 * d * d) + 4 / 29) - 16\ndef cambios(nombre):\n    rgb = matplotlib.colormaps[nombre](np.linspace(0, 1, 64))[:, :3]\n    L = Lstar(lineal(rgb) @ [0.2126, 0.7152, 0.0722])\n    s = np.sign(np.diff(L))\n    return int(np.sum(s[1:] != s[:-1]))\nresultado = [cambios('viridis'), cambios('jet')]",
       'Compara cada signo con el siguiente: np.sum(s[1:] != s[:-1]).', orden=True, pkgs='matplotlib'),
    Ej('<p>Para un mapa de la diferencia entre la tasa de postulación de cada comuna y la tasa nacional, implementa la normalización divergente de dos pendientes con centro 0 y compárala con ' + c('matplotlib.colors.TwoSlopeNorm') + '. Guarda tus valores normalizados (en el orden de las comunas de ' + c('dif') + ').</p>',
       EST + "from matplotlib import colors\ndif = df.groupby('comuna')['postula'].mean() - df['postula'].mean()\nvmin, vmax = dif.min(), dif.max()\nn = ...\nprint(np.allclose(n, colors.TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)(dif.to_numpy())))\nresultado = n",
       EST + "from matplotlib import colors\ndif = df.groupby('comuna')['postula'].mean() - df['postula'].mean()\nvmin, vmax = dif.min(), dif.max()\nn = np.where(dif < 0, 0.5 * (dif - vmin) / (0 - vmin), 0.5 + 0.5 * dif / vmax)\nprint(np.allclose(n, colors.TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)(dif.to_numpy())))\nresultado = n",
       'Bajo el centro: 0,5·(v − vmin)/(0 − vmin). Sobre el centro: 0,5 + 0,5·v/vmax.', orden=True, pkgs='matplotlib'),
    propuestos([
        ('Calcula a mano la luminancia relativa del gris ' + c('#777777') + ' (cada canal vale 119/255) y su contraste con el blanco. ¿Sirve para texto normal?',
         f(r'c=119/255=0{,}4667') + '; ' + f(r'c_{\text{lin}}=((0{,}4667+0{,}055)/1{,}055)^{2{,}4}\approx0{,}1845') + '. Como los tres canales son iguales, ' + f(r'L=0{,}1845') + '. Contraste ' + f(r'(1+0{,}05)/(0{,}1845+0{,}05)\approx4{,}48') + ': queda justo bajo 4,5:1, así que no cumple para texto normal (sí para texto grande).'),
        ('¿Qué tipo de escala usarías para: (a) la tasa de pobreza por comuna; (b) el cambio en la matrícula respecto del año anterior; (c) la región? Justifica.',
         '(a) Secuencial: es una cantidad sin centro especial. (b) Divergente centrada en 0: subir y bajar tienen significado opuesto. (c) Categórica: no hay orden; y con 16 regiones conviene no usar color, sino etiquetas o facetas.'),
        ('Explica por qué un rojo y un verde con la misma luminosidad son una mala pareja para distinguir dos líneas, aunque se vean muy distintos para ti.',
         'Para las personas con deficiencia rojo-verde esos tonos se confunden; si además tienen la misma luminosidad, no queda ninguna dimensión que los separe. Hay que elegir colores que difieran en luminosidad (por ejemplo, azul oscuro y naranjo claro) o agregar otra codificación (tipo de línea, etiqueta al final de cada línea).'),
    ]),
    check([
        ('¿Qué propiedad debe cumplir una paleta secuencial?', 'Luminosidad monótona: que lo más claro y lo más oscuro correspondan a los extremos de los datos.'),
        ('¿Por qué jet es una mala paleta?', 'Su luminosidad sube y baja, crea bordes falsos y no se puede ordenar; además falla con daltonismo y en gris.'),
        ('¿Cuándo usar una paleta divergente?', 'Cuando hay un valor central con significado, como 0, el promedio o una meta.'),
    ]),
])

# ============================================================ densidades
v4 = Lec('densidades', 'Estimar distribuciones: ancho de banda, kernels y binning hexagonal', 'El histograma como estimador, la regla de Freedman–Diaconis derivada, densidades de kernel y sobreposición en 2D', 'Intermedio', [
    ideas('Un histograma es un <b>estimador</b> de la densidad, y el ancho de las barras ' + f('h') + ' controla un compromiso sesgo-varianza: barras angostas son ruidosas; anchas esconden la forma.',
          'Minimizando el error cuadrático integrado se obtiene que el ancho óptimo decrece como ' + f(r'n^{-1/3}') + '. Freedman y Diaconis (1981) propusieron la versión robusta ' + f(r'h = 2\,\mathrm{IQR}\,n^{-1/3}') + '.',
          'Una densidad de kernel (KDE) suaviza cada dato con una campana; su ancho óptimo decrece como ' + f(r'n^{-1/5}') + ' (regla de Silverman).',
          'Con miles de puntos en 2D, la transparencia se satura; contar puntos por celda (binning hexagonal o rectangular) muestra dónde está la masa.'),
    '<h3>El histograma como estimador</h3><p>Con tramos de ancho ' + f('h') + ', el histograma en densidad estima ' + f(r'\hat f(x) = N_j/(nh)') + ' para ' + f('x') + ' en el tramo ' + f('j') + ', donde ' + f('N_j') + ' es el número de datos en el tramo. Su calidad se mide con el error cuadrático integrado medio:</p>'
    + formula('Error cuadrático integrado medio (MISE)', r'\mathrm{MISE}(h) = \mathbb E\int\big(\hat f(x)-f(x)\big)^2dx = \int\mathrm{Var}\,\hat f(x)\,dx + \int\mathrm{sesgo}^2\big(\hat f(x)\big)\,dx')
    + deriv('Derivación: el ancho óptimo de un histograma', '<p><b>Varianza.</b> ' + f(r'N_j\sim\mathrm{Binomial}(n,p_j)') + ' con ' + f(r'p_j=\int_{\text{tramo}}f\approx h f(x)') + '. Entonces ' + f(r'\mathrm{Var}\,\hat f(x)=\frac{p_j(1-p_j)}{nh^2}\approx\frac{f(x)}{nh}') + ', e integrando (la densidad integra 1): ' + f(r'\int\mathrm{Var}\approx\frac{1}{nh}') + '.</p>'
        '<p><b>Sesgo.</b> ' + f(r'\mathbb E\hat f(x)=p_j/h') + ' es el promedio de ' + f('f') + ' en el tramo, que con una aproximación de Taylor vale ' + f(r'f(m_j)') + ' en el centro ' + f('m_j') + '. Entonces ' + f(r'\mathrm{sesgo}(x)\approx f^{\prime}(x)\,(m_j-x)') + '. Integrando en un tramo, ' + f(r'\int_{-h/2}^{h/2}u^2du=h^3/12') + ', y sumando tramos: ' + f(r'\int\mathrm{sesgo}^2\approx\frac{h^2}{12}\int f^{\prime}(x)^2dx = \frac{h^2}{12}R(f^{\prime})') + '.</p>'
        + F(r'\mathrm{AMISE}(h) = \frac{1}{nh} + \frac{h^2}{12}R(f^{\prime})\quad\Rightarrow\quad \frac{d}{dh}: -\frac{1}{nh^2}+\frac{h}{6}R(f^{\prime})=0\quad\Rightarrow\quad h^* = \Big(\frac{6}{n\,R(f^{\prime})}\Big)^{1/3}.')
        + '<p>Para una normal con desviación ' + f(r'\sigma') + ', ' + f(r'R(f^{\prime})=\frac{1}{4\sqrt\pi\,\sigma^3}') + ' y queda ' + f(r'h^*=(24\sqrt\pi)^{1/3}\sigma n^{-1/3}\approx 3{,}49\,\sigma n^{-1/3}') + ' (regla de Scott, 1979). '
          'La desviación estándar es sensible a colas pesadas y atípicos; Freedman y Diaconis la reemplazaron por el rango intercuartílico (en una normal ' + f(r'\mathrm{IQR}\approx1{,}349\sigma') + ') y propusieron ' + f(r'h=2\,\mathrm{IQR}\,n^{-1/3}') + ', algo más angosto que Scott. '
          'Lo esencial es la tasa: para duplicar la resolución hay que multiplicar los datos por 8.</p>')
    + formula('Reglas de ancho de un histograma', r'\text{Sturges: } k = \lceil\log_2 n\rceil+1\qquad \text{Scott: } h=3{,}49\,\hat\sigma\,n^{-1/3}\qquad \text{Freedman–Diaconis: } h = 2\,\mathrm{IQR}\,n^{-1/3}',
              'Sturges (1926) supone datos casi normales y da muy pocas barras con n grande: el número de barras crece solo como log n. np.histogram acepta bins="fd", "scott" o "sturges".')
    + '<h3>Densidades de kernel</h3>' + formula('Estimador de densidad de kernel', r'\hat f_h(x) = \frac{1}{nh}\sum_{i=1}^n K\Big(\frac{x-x_i}{h}\Big),\qquad K(u)=\frac{1}{\sqrt{2\pi}}e^{-u^2/2}')
    + '<p>Con el mismo argumento de sesgo y varianza (ahora el sesgo es de orden ' + f('h^2') + ' porque el kernel es simétrico), ' + f(r'\mathrm{AMISE}=\frac{R(K)}{nh}+\frac{h^4}{4}\mu_2(K)^2R(f^{\prime\prime})') + ', que se minimiza en ' + f(r'h^*=\big[R(K)/(\mu_2^2R(f^{\prime\prime})\,n)\big]^{1/5}') + '. '
      'Con kernel gaussiano y una normal de referencia queda ' + f(r'h^*=(4/3)^{1/5}\sigma n^{-1/5}\approx1{,}06\,\sigma n^{-1/5}') + '. Silverman (1986) propuso la versión robusta y algo más angosta ' + f(r'h=0{,}9\min(\hat\sigma,\mathrm{IQR}/1{,}34)\,n^{-1/5}') + ', que funciona mejor con distribuciones bimodales.</p>'
    + ojo('Una KDE pone masa fuera del rango posible: si el puntaje no puede pasar de 1.000 o bajar de 0, la curva igual "se derrama" en los bordes. Recórtala o usa una corrección de borde. Y con una regla de referencia normal, una distribución con dos modos tiende a quedar sobresuavizada.')
    + '<h3>Dos dimensiones: sobreposición</h3><p>Con transparencia ' + f(r'\alpha') + ', ' + f('k') + ' puntos encimados dan una opacidad ' + f(r'1-(1-\alpha)^k') + '. Con ' + f(r'\alpha=0{,}1') + ', 22 puntos ya dan 90 %: zonas con 50 o con 500 puntos se ven igual de oscuras. '
      'La alternativa es contar puntos por celda y colorear la celda (un histograma 2D). Carr y coautores (1987) popularizaron las celdas <b>hexagonales</b>: el hexágono es la teselación regular más parecida a un círculo, así que sus puntos están en promedio más cerca del centro que en un cuadrado de la misma área, y las celdas vecinas están todas a la misma distancia.</p>'
    + receta('Elegir cómo mostrar una distribución', ['Pocos datos (menos de 50): puntos o un gráfico de franjas; no inventes forma.', 'Una distribución: histograma con regla FD y, si quieres una curva, KDE con Silverman; prueba dos anchos.', 'Comparar grupos: ECDF o densidades en paneles con el mismo eje.', 'Dos variables con miles de puntos: transparencia baja si son hasta unos pocos miles; si no, binning hexagonal con escala log de conteos.'])
    + '',
    demo(PLT + EST + """d = df.dropna(subset=['paes_mat'])
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, b in zip(axs[:2], ['sturges', 'fd']):
    ax.hist(d['paes_mat'], bins=b, color='#264653', edgecolor='white'); ax.set_title(f'bins = {b!r}')
hb = axs[2].hexbin(d['nem'], d['paes_mat'], gridsize=25, cmap='viridis', mincnt=1)
axs[2].set_xlabel('NEM'); axs[2].set_ylabel('PAES Mat.'); fig.colorbar(hb, ax=axs[2], label='estudiantes')
plt.tight_layout(); plt.show()""", 'La regla de Sturges contra Freedman–Diaconis, y un binning hexagonal de NEM contra PAES.', pkgs='matplotlib'),
    Ej('<p>Calcula a mano el ancho de Freedman–Diaconis para ' + c('paes_lec') + ' (usa ' + c('np.percentile') + ' para los cuartiles) y el número de barras ' + f(r'\lceil(\max-\min)/h\rceil') + '. Comprueba que coincide con ' + c("np.histogram_bin_edges(x, 'fd')") + '. Guarda ' + c('[h, barras]') + '.</p>',
       EST + "x = df['paes_lec'].to_numpy(float)\nq1, q3 = np.percentile(x, [25, 75])\nh = ...\nbarras = ...\nprint(len(np.histogram_bin_edges(x, 'fd')) - 1)\nresultado = [h, barras]",
       EST + "x = df['paes_lec'].to_numpy(float)\nq1, q3 = np.percentile(x, [25, 75])\nh = 2 * (q3 - q1) * len(x) ** (-1 / 3)\nbarras = int(np.ceil((x.max() - x.min()) / h))\nprint(len(np.histogram_bin_edges(x, 'fd')) - 1)\nresultado = [h, barras]",
       'h = 2·(q3 − q1)·n^(−1/3); barras = ceil(rango / h).', orden=True),
    Ej('<p>Implementa una KDE gaussiana para ' + c('paes_mat') + ' (sin faltantes) con el ancho de Silverman ' + f(r'h=0{,}9\min(\hat\sigma,\mathrm{IQR}/1{,}34)n^{-1/5}') + ' (' + f(r'\hat\sigma') + ' con ' + c('ddof=1') + ') y evalúala en ' + c('[400, 500, 600, 700, 800]') + '. Guarda las cinco densidades.</p>',
       EST + "x = df['paes_mat'].dropna().to_numpy(float)\nq1, q3 = np.percentile(x, [25, 75])\nh = ...\ng = np.array([400, 500, 600, 700, 800])\nu = (g[:, None] - x[None, :]) / h\ndens = ...\nresultado = dens",
       EST + "x = df['paes_mat'].dropna().to_numpy(float)\nq1, q3 = np.percentile(x, [25, 75])\nh = 0.9 * min(x.std(ddof=1), (q3 - q1) / 1.34) * len(x) ** (-1 / 5)\ng = np.array([400, 500, 600, 700, 800])\nu = (g[:, None] - x[None, :]) / h\ndens = np.exp(-u**2 / 2).sum(axis=1) / (np.sqrt(2 * np.pi) * len(x) * h)\nresultado = dens",
       'Promedia el kernel gaussiano exp(−u²/2)/√(2π) sobre los datos y divide por h.', orden=True),
    Ej('<p>Saturación de la transparencia: para ' + f(r'\alpha\in\{0{,}05;\ 0{,}1;\ 0{,}2;\ 0{,}5\}') + ', ¿cuántos puntos encimados se necesitan, como mínimo, para llegar a 95 % de opacidad? Despeja ' + f('k') + ' de ' + f(r'1-(1-\alpha)^k\ge0{,}95') + '.</p>',
       "alfa = np.array([0.05, 0.1, 0.2, 0.5])\nk = ...\nresultado = k",
       "alfa = np.array([0.05, 0.1, 0.2, 0.5])\nk = np.ceil(np.log(0.05) / np.log(1 - alfa))\nresultado = k",
       '(1 − α)^k ≤ 0,05 ⇒ k ≥ log(0,05)/log(1 − α).', orden=True),
    Ej('<p>Con un histograma 2D de ' + c('nem') + ' contra ' + c('paes_mat') + ' (' + c('np.histogram2d') + ', 20×20 celdas), calcula qué fracción de las celdas <b>no vacías</b> concentra la mitad de los estudiantes (ordena las celdas de más a menos llena y acumula). Una fracción chica significa que la masa está muy concentrada: justo lo que un gráfico de dispersión sin transparencia esconde.</p>',
       EST + "d = df.dropna(subset=['paes_mat'])\nH, _, _ = np.histogram2d(d['nem'], d['paes_mat'], bins=20)\nllenas = np.sort(H[H > 0])[::-1]\nacum = np.cumsum(llenas) / llenas.sum()\nresultado = ...",
       EST + "d = df.dropna(subset=['paes_mat'])\nH, _, _ = np.histogram2d(d['nem'], d['paes_mat'], bins=20)\nllenas = np.sort(H[H > 0])[::-1]\nacum = np.cumsum(llenas) / llenas.sum()\nresultado = (np.searchsorted(acum, 0.5) + 1) / len(llenas)",
       'np.searchsorted(acum, 0.5) da cuántas celdas van antes de llegar a 50 %; súmale 1 y divide por el número de celdas llenas.'),
    propuestos([
        ('Con ' + f('n=1000') + ' datos, la regla de FD da un ancho de 20 puntos. ¿Qué ancho daría con ' + f('n=8000') + ' datos de la misma distribución? ¿Y con Sturges, cuántas barras en cada caso?',
         'FD: ' + f(r'h\propto n^{-1/3}') + ', así que ' + f(r'20\cdot8^{-1/3}=10') + ' puntos. Sturges: ' + f(r'\lceil\log_2 1000\rceil+1=11') + ' y ' + f(r'\lceil\log_2 8000\rceil+1=14') + ' barras: casi no cambia, por eso con muchos datos Sturges sobresuaviza.'),
        ('Verifica que para una normal ' + f(r'R(f^{\prime})=\int f^{\prime}(x)^2dx = \frac{1}{4\sqrt\pi\sigma^3}') + '.',
         f(r"f^{\prime}(x)=-\frac{x}{\sigma^2}f(x)") + ', así que ' + f(r"\int f^{\prime 2}=\frac{1}{\sigma^4}\int x^2 f(x)^2dx") + '. Como ' + f(r'f(x)^2=\frac{1}{2\sqrt\pi\sigma}\,\phi_{\sigma/\sqrt2}(x)') + ' (una normal de varianza ' + f(r'\sigma^2/2') + ' por una constante), ' + f(r'\int x^2f^2 = \frac{1}{2\sqrt\pi\sigma}\cdot\frac{\sigma^2}{2}') + '. Entonces ' + f(r"R(f^{\prime})=\frac{1}{\sigma^4}\cdot\frac{\sigma}{4\sqrt\pi}=\frac{1}{4\sqrt\pi\sigma^3}") + '.'),
        ('Muestra que para un cuadrado de área 1 la distancia cuadrática media de un punto al azar al centro es 1/6, y explica qué significa que la del hexágono regular de área 1 sea ' + f(r'5/(18\sqrt3)\approx0{,}160') + '.',
         'En el cuadrado ' + f(r'[-\tfrac12,\tfrac12]^2') + ': ' + f(r'\mathbb E[x^2+y^2]=2\int_{-1/2}^{1/2}x^2dx=2\cdot\tfrac{1}{12}=\tfrac16\approx0{,}167') + '. El hexágono da 0,160, menos: con la misma área (el mismo nivel de resumen) sus puntos quedan más cerca del centro, así que asignar cada punto al centro de su celda distorsiona menos.'),
    ]),
    check([
        ('¿Qué pasa con el ancho óptimo del histograma si tienes 8 veces más datos?', 'Se reduce a la mitad, porque decrece como n^(−1/3).'),
        ('¿Por qué Freedman–Diaconis usa el rango intercuartílico?', 'Porque es robusto a colas pesadas y atípicos, que inflan la desviación estándar.'),
        ('¿Por qué la transparencia no basta con 100.000 puntos?', 'Porque la opacidad se satura: con pocas decenas de puntos encimados la zona ya se ve negra.'),
    ]),
])

# ============================================================ mapas
COORD = "coord = {'Santiago': (-33.45, -70.66), 'Arica': (-18.48, -70.31), 'Antofagasta': (-23.65, -70.40),\n         'Concepción': (-36.83, -73.05), 'Punta Arenas': (-53.16, -70.91)}   # (latitud, longitud) aproximadas\n"
MAUP = """rng = np.random.default_rng(3)
n = 4000
x, y = rng.uniform(0, 1, n), rng.uniform(0, 1, n)       # ubicación de cada persona en un territorio cuadrado
senal = np.sin(3 * x)                                     # algo que cambia de oeste a este
a = senal + rng.normal(0, 1, n)                           # dos variables con mucho ruido individual
b = senal + rng.normal(0, 1, n)
d = pd.DataFrame({'x': x, 'y': y, 'a': a, 'b': b})
"""
v5 = Lec('mapas', 'Datos geográficos: proyecciones, coropletas y la unidad de área modificable', 'Distancias en la esfera, distorsión de Mercator, normalizar por población, tasas inestables y el MAUP', 'Avanzado', [
    ideas('La Tierra es (casi) una esfera y la pantalla es plana: toda proyección distorsiona algo. Ninguna conserva a la vez áreas y ángulos.',
          'Mercator conserva ángulos (sirve para navegar) pero agranda las áreas por ' + f(r'\sec^2\varphi') + ': un mal mapa para comparar cantidades por territorio. Para coropletas se usan proyecciones de igual área.',
          'Una coropleta debe mostrar <b>tasas o densidades</b>, no conteos: un mapa de conteos es casi siempre un mapa de población.',
          'Las tasas de zonas con poca población son inestables y dominan los extremos del mapa; se corrigen con contracción hacia la media.',
          'El problema de la unidad de área modificable (MAUP): los resultados cambian según el tamaño y la forma de las zonas con que agregas.'),
    '<h3>Coordenadas y distancias</h3><p>Una ubicación se da en latitud ' + f(r'\varphi') + ' y longitud ' + f(r'\lambda') + ' (grados, en el sistema WGS84 que usa el GPS). La distancia entre dos puntos no es la euclidiana entre los pares de números: se mide sobre la esfera.</p>'
    + formula('Distancia de gran círculo (fórmula del haversine)', r'd = 2R\arcsin\sqrt{\sin^2\tfrac{\Delta\varphi}{2} + \cos\varphi_1\cos\varphi_2\sin^2\tfrac{\Delta\lambda}{2}},\qquad R\approx 6371\ \text{km}')
    + '<h3>Proyecciones</h3><p>Gauss demostró (Theorema Egregium, 1827) que la esfera no se puede aplanar sin deformar distancias; por eso cada proyección elige qué conservar:</p>'
    + tabla(['proyección', 'conserva', 'uso'], [
        ['Mercator', 'ángulos (conforme)', 'navegación, mapas web; mala para comparar áreas'],
        ['Equirrectangular', 'distancias a lo largo de los meridianos (ni áreas ni ángulos); es la más simple', 'visualización rápida; x = λ, y = φ'],
        ['Lambert cilíndrica, Albers', 'áreas', 'coropletas y mapas de densidad'],
        ['UTM (Mercator transversa por zonas)', 'ángulos, y distancias casi exactas dentro de cada zona', 'cartografía oficial; Chile continental usa las zonas 18S y 19S']])
    + deriv('Derivación: cuánto agranda Mercator', '<p>Mercator usa ' + f(r'x = R\lambda') + ' y ' + f(r'y = R\ln\tan(\pi/4+\varphi/2)') + '. Un paralelo a latitud ' + f(r'\varphi') + ' mide en la esfera ' + f(r'2\pi R\cos\varphi') + ' pero en el mapa ' + f(r'2\pi R') + ': se estira por ' + f(r'1/\cos\varphi=\sec\varphi') + ' en dirección este-oeste. '
        'Para conservar ángulos, la dirección norte-sur debe estirarse igual: ' + f(r'dy/d\varphi = R\sec\varphi') + ', que es exactamente la derivada de la fórmula de ' + f('y') + '. '
        'Como ambas direcciones crecen por ' + f(r'\sec\varphi') + ', las áreas crecen por ' + f(r'\sec^2\varphi') + '. A la latitud de Punta Arenas (≈ −53,2°) el factor es ' + f(r'1/\cos^2(53{,}2^\circ)\approx2{,}78') + '; en Arica (≈ −18,5°), ' + f(r'\approx1{,}11') + '.</p>')
    + '<h3>Coropletas bien hechas</h3><p>Una coropleta colorea cada zona según un valor. Tres reglas:</p><ul>'
      '<li><b>Normaliza.</b> Muestra tasas (por cada 1.000 habitantes), proporciones o densidades (por km²). Los conteos absolutos reproducen el mapa de población.</li>'
      '<li><b>Cuidado con las zonas chicas.</b> Una comuna con 26 estudiantes puede tener la tasa más alta o más baja del país por azar. La varianza de una proporción es ' + f(r'p(1-p)/n') + ': con ' + f('n') + ' chico, los extremos los ponen las zonas chicas. Una corrección simple es contraer hacia la tasa global: ' + f(r'\tilde p_i = \frac{x_i + m\,\bar p}{n_i + m}') + ', donde ' + f('m') + ' actúa como un número de "observaciones de prioridad" (es el estimador bayesiano con una beta como distribución a priori). Otra opción es un gráfico de embudo (tasa contra tamaño, con bandas de ' + f(r'\bar p\pm 2\sqrt{\bar p(1-\bar p)/n}') + ').</li>'
      '<li><b>Elige los cortes de clases a conciencia.</b> Intervalos iguales, cuantiles (misma cantidad de zonas por color) o cortes naturales (Jenks, 1967) cuentan historias distintas con los mismos datos. Dilo en la leyenda.</li></ul>'
      '<p>Además, en una coropleta las zonas grandes y poco pobladas (Aysén, Magallanes) dominan visualmente. Los mapas de símbolos proporcionales (círculos en cada zona, con área proporcional al conteo) y los cartogramas (zonas deformadas según su población) son alternativas.</p>'
    + '<h3>El problema de la unidad de área modificable</h3><p>Openshaw (1984) bautizó así un problema conocido desde antes: con datos individuales agregados en zonas, las estadísticas (promedios, correlaciones, coeficientes de regresión) dependen de cómo se trazaron las zonas. Tiene dos caras:</p><ul>'
      '<li><b>Efecto de escala:</b> zonas más grandes promedian más ruido individual y las correlaciones tienden a subir.</li><li><b>Efecto de zonificación:</b> con el mismo número de zonas, distintas formas dan resultados distintos.</li></ul>'
      '<p>Relacionado: la <b>falacia ecológica</b> (Robinson, 1950) es concluir sobre las personas a partir de correlaciones entre zonas. Que las comunas con más preuniversitarios tengan más postulación no implica que cada estudiante que va al preu postule más.</p>'
    + ojo('Un mapa no es automáticamente mejor que un gráfico. Si la pregunta no depende de la geografía (vecindad, distancia, patrones espaciales), un gráfico de puntos ordenado por valor comunica mejor y sin la distorsión del área.'),
    demo(PLT + EST + COORD + """coord.update({'Viña del Mar': (-33.02, -71.55), 'La Serena': (-29.90, -71.25), 'Temuco': (-38.74, -72.60),
              'Puerto Montt': (-41.47, -72.94), 'Talca': (-35.43, -71.66), 'Rancagua': (-34.17, -70.74)})
g = df[df['comuna'].isin(coord)].groupby('comuna')['postula'].agg(['mean', 'size'])
lat = np.array([coord[k][0] for k in g.index]); lon = np.array([coord[k][1] for k in g.index])
fig, ax = plt.subplots(figsize=(3.6, 7))
sc = ax.scatter(lon, lat, s=g['size'] * 2, c=g['mean'], cmap='viridis', edgecolor='k')
for k, xo, yo in zip(g.index, lon, lat): ax.annotate(k, (xo, yo), xytext=(6, 0), textcoords='offset points', fontsize=7)
ax.set_aspect(1 / np.cos(np.radians(-33)))   # equirrectangular centrada en Santiago
fig.colorbar(sc, label='tasa de postulación'); ax.set_xlabel('longitud'); ax.set_ylabel('latitud'); plt.show()""",
         'Un mapa de símbolos: el área de cada círculo es proporcional a los estudiantes y el color a la tasa. La relación de aspecto 1/cos(φ₀) corrige la proyección equirrectangular cerca de Santiago.', pkgs='matplotlib'),
    Ej('<p>Implementa la fórmula del haversine y calcula la distancia (km) desde Santiago a Arica, Antofagasta, Concepción y Punta Arenas, en ese orden.</p>',
       COORD + "def haversine(p, q, R=6371.0):\n    f1, l1 = np.radians(p); f2, l2 = np.radians(q)\n    h = ...\n    return 2 * R * np.arcsin(np.sqrt(h))\nresultado = [haversine(coord['Santiago'], coord[k]) for k in ['Arica', 'Antofagasta', 'Concepción', 'Punta Arenas']]",
       COORD + "def haversine(p, q, R=6371.0):\n    f1, l1 = np.radians(p); f2, l2 = np.radians(q)\n    h = np.sin((f2 - f1) / 2)**2 + np.cos(f1) * np.cos(f2) * np.sin((l2 - l1) / 2)**2\n    return 2 * R * np.arcsin(np.sqrt(h))\nresultado = [haversine(coord['Santiago'], coord[k]) for k in ['Arica', 'Antofagasta', 'Concepción', 'Punta Arenas']]",
       'h = sin²(Δφ/2) + cos φ1 · cos φ2 · sin²(Δλ/2).', orden=True),
    Ej('<p>Calcula el factor de agrandamiento de áreas de Mercator, ' + f(r'\sec^2\varphi') + ', en Arica, Santiago y Punta Arenas, y la razón entre el de Punta Arenas y el de Arica. Guarda los tres factores y la razón.</p>',
       COORD + "lat = np.array([coord[k][0] for k in ['Arica', 'Santiago', 'Punta Arenas']])\nfactor = ...\nresultado = np.concatenate([factor, [factor[2] / factor[0]]])",
       COORD + "lat = np.array([coord[k][0] for k in ['Arica', 'Santiago', 'Punta Arenas']])\nfactor = 1 / np.cos(np.radians(lat))**2\nresultado = np.concatenate([factor, [factor[2] / factor[0]]])",
       'factor = 1 / cos(φ)², con φ en radianes.', orden=True),
    Ej('<p>Tasas inestables: calcula la tasa de postulación cruda por comuna y la contraída hacia la tasa nacional con ' + f('m=50') + '. Guarda una tabla con columnas ' + c('n') + ', ' + c('cruda') + ' y ' + c('contraida') + ' (índice: comuna). ¿Qué comuna se mueve más y por qué?</p>',
       EST + "p = df['postula'].mean()\ng = df.groupby('comuna')['postula'].agg(['sum', 'count'])\nm = 50\ntabla_c = pd.DataFrame({'n': g['count'], 'cruda': ..., 'contraida': ...})\nresultado = tabla_c",
       EST + "p = df['postula'].mean()\ng = df.groupby('comuna')['postula'].agg(['sum', 'count'])\nm = 50\ntabla_c = pd.DataFrame({'n': g['count'], 'cruda': g['sum'] / g['count'], 'contraida': (g['sum'] + m * p) / (g['count'] + m)})\nresultado = tabla_c",
       'cruda = sum/count; contraída = (sum + m·p)/(count + m).'),
    Ej('<p>El MAUP con datos simulados: 4.000 personas en un territorio, con dos variables ' + c('a') + ' y ' + c('b') + ' casi independientes a nivel individual. Calcula la correlación individual y la correlación entre los <b>promedios por zona</b> con dos zonificaciones de 10 zonas cada una: franjas verticales (' + c('floor(10·x)') + ') y franjas horizontales (' + c('floor(10·y)') + '). Guarda ' + c('[individual, verticales, horizontales]') + '.</p>',
       MAUP + "def corr_zonas(zona):\n    g = d.groupby(zona)[['a', 'b']].mean()\n    return ...\nresultado = [np.corrcoef(d['a'], d['b'])[0, 1], corr_zonas(np.floor(10 * d['x'])), corr_zonas(np.floor(10 * d['y']))]",
       MAUP + "def corr_zonas(zona):\n    g = d.groupby(zona)[['a', 'b']].mean()\n    return np.corrcoef(g['a'], g['b'])[0, 1]\nresultado = [np.corrcoef(d['a'], d['b'])[0, 1], corr_zonas(np.floor(10 * d['x'])), corr_zonas(np.floor(10 * d['y']))]",
       'Correlación de las columnas a y b del promedio por zona: np.corrcoef(g["a"], g["b"])[0, 1].', orden=True),
    propuestos([
        ('Dos comunas tienen 12 y 1.200 casos de una enfermedad. La primera tiene 3.000 habitantes y la segunda 600.000. ¿Cuál mostraría más oscura una coropleta de conteos? ¿Y una de tasas por 1.000? ¿Qué cuidado adicional pide la primera?',
         'Conteos: la segunda (1.200). Tasas: la primera tiene 4 por 1.000 y la segunda 2 por 1.000, así que la primera es más oscura. Pero con 3.000 habitantes y 12 casos, el error estándar de la tasa es ' + f(r'\sqrt{0{,}004\cdot0{,}996/3000}\approx0{,}00115') + ', es decir ±2,3 por 1.000 al 95 %: no se distingue con claridad de la segunda. Conviene contraer o mostrar la incertidumbre.'),
        ('Explica con el ejercicio del MAUP por qué las franjas verticales dan una correlación cercana a 1 y las horizontales no, si ambas tienen 10 zonas.',
         'La parte común de ' + c('a') + ' y ' + c('b') + ' depende solo de ' + c('x') + '. Las franjas verticales agrupan personas con ' + c('x') + ' parecido: al promediar, el ruido individual (varianza 1/400 por zona) desaparece y queda la señal común, que varía mucho entre franjas. Las horizontales mezclan todos los ' + c('x') + ' en cada zona: la señal se promedia a casi lo mismo en todas y lo que queda es ruido.'),
        ('¿Por qué no se debe usar Mercator para una coropleta de Chile con Magallanes y Arica?',
         'Mercator agranda las áreas por ' + f(r'\sec^2\varphi') + ': Magallanes se vería casi 2,5 veces más agrandada que Arica y su color pesaría mucho más en la impresión general. Una proyección de igual área (Albers o Lambert) da a cada zona el peso visual de su superficie real.'),
    ]),
    check([
        ('¿Qué debe mostrar una coropleta?', 'Una tasa, proporción o densidad; nunca un conteo absoluto.'),
        ('¿Por qué las zonas pequeñas dominan los extremos de un mapa de tasas?', 'Porque su tasa tiene mucha más varianza por azar.'),
        ('¿Qué es el efecto de zonificación del MAUP?', 'Que con el mismo número de zonas, distintas formas de trazarlas cambian los resultados.'),
    ]),
])

# ============================================================ alta dimensión
NUM = "cols = ['horas_estudio', 'asistencia', 'nem', 'paes_mat', 'paes_lec', 'quintil', 'preu', 'postula']\n"
v6 = Lec('altadim', 'Muchas variables: matrices de dispersión, coordenadas paralelas y proyecciones', 'Ordenar una matriz de correlaciones, leer cruces en coordenadas paralelas y cuándo proyectar', 'Avanzado', [
    ideas('Con ' + f('p') + ' variables hay ' + f(r'p(p-1)/2') + ' pares: una matriz de dispersión (SPLOM) los muestra todos, pero solo de a dos.',
          'Una matriz de correlaciones se lee mucho mejor si se <b>ordenan</b> las variables para que las parecidas queden juntas (seriación).',
          'En coordenadas paralelas (Inselberg, 1985) cada observación es una línea que cruza ' + f('p') + ' ejes. Entre dos ejes vecinos, las líneas que se cruzan son exactamente los pares discordantes: una relación negativa se ve como una "X".',
          'El orden de los ejes cambia lo que se ve; con ' + f('p') + ' ejes, se necesitan al menos ' + f(r'\lceil p/2\rceil') + ' órdenes para que todo par quede vecino alguna vez.',
          'Las proyecciones (componentes principales, tour) muestran combinaciones de variables; se ven en el curso de <a href="../nosupervisado/">aprendizaje no supervisado</a>.'),
    '<h3>Matrices de dispersión y de correlación</h3><p>La SPLOM pone cada par de variables en un panel; en la diagonal va la distribución de cada una. Con más de 8 o 10 variables ya no se lee, y se reemplaza por una <b>matriz de correlaciones</b> como mapa de calor (con escala divergente centrada en 0). '
    'El orden de filas y columnas es arbitrario, así que se elige para revelar estructura. Un método simple es ordenar por la carga de cada variable en el primer vector propio de la matriz de correlaciones (la primera componente principal): variables que se mueven juntas tienen cargas parecidas. Otro es ordenar por las hojas de un dendrograma de agrupamiento jerárquico.</p>'
    + '<h3>Coordenadas paralelas</h3><p>Se dibujan ' + f('p') + ' ejes verticales, cada uno con su variable normalizada (por ejemplo a ' + f('[0,1]') + ' con mínimo y máximo), y cada observación como una poligonal que une sus valores. '
      'Wegman (1990) mostró su uso estadístico: grupos de líneas paralelas revelan correlación positiva, cruces en forma de X revelan correlación negativa, y los atípicos se ven como líneas que se separan del haz.</p>'
    + deriv('Derivación: los cruces entre dos ejes son los pares discordantes', '<p>Dos observaciones ' + f('i') + ' y ' + f('j') + ' dibujan segmentos de ' + f(r'(0,u_i)') + ' a ' + f(r'(1,v_i)') + ' y de ' + f(r'(0,u_j)') + ' a ' + f(r'(1,v_j)') + ', donde ' + f('u') + ' y ' + f('v') + ' son los valores normalizados en los dos ejes. '
        'La diferencia de alturas, ' + f(r'(u_i-u_j)(1-t)+(v_i-v_j)t') + ', es lineal en ' + f(r't\in[0,1]') + ' y se anula en el interior si y solo si cambia de signo entre ' + f('t=0') + ' y ' + f('t=1') + ', es decir, si ' + f(r'(u_i-u_j)(v_i-v_j)<0') + ': el par es <b>discordante</b>.</p>'
        + '<p>La normalización min-máx es creciente, así que no cambia qué pares son discordantes. Con ' + f('C') + ' pares concordantes y ' + f('D') + ' discordantes (sin empates), la tau de Kendall es ' + f(r'\tau=\frac{C-D}{\binom n2}') + ', y entonces</p>'
        + F(r'\#\text{cruces} = D = \binom n2\frac{1-\tau}{2}.')
        + '<p>Con ' + f(r'\tau=1') + ' no hay cruces; con ' + f(r'\tau=-1') + ', todos los pares se cruzan (la "X" perfecta). El número de cruces mide la asociación ordinal entre ejes vecinos.</p>')
    + deriv('Cuántos órdenes de ejes se necesitan', '<p>Hay ' + f(r'\binom p2') + ' pares de variables y cada orden de ejes deja ' + f('p-1') + ' pares vecinos. Para que todos los pares sean vecinos al menos una vez se necesitan al menos ' + f(r'\binom p2/(p-1) = p/2') + ' órdenes, es decir ' + f(r'\lceil p/2\rceil') + '. Wegman dio una construcción en zigzag que alcanza esa cota.</p>')
    + '<h3>Proyecciones y otras ideas</h3><p>Proyectar a 2D con componentes principales muestra la combinación lineal de mayor varianza (con un biplot se ven además las direcciones de las variables). El <b>gran tour</b> (Asimov, 1985) anima una secuencia de proyecciones 2D aleatorias, como girar una nube de puntos. Los glifos (caras de Chernoff, estrellas) son llamativos pero difíciles de leer.</p>'
    + ojo('En coordenadas paralelas, el orden de los ejes y la normalización cambian todo. Con más de unos cientos de observaciones el gráfico se vuelve una mancha: usa transparencia, resalta un grupo y deja el resto en gris, o muestra percentiles por grupo.'),
    demo(PLT + EST + NUM + """d = df[cols].dropna().sample(300, random_state=0)
z = (d - d.min()) / (d.max() - d.min())
fig, ax = plt.subplots(figsize=(9, 3.6))
color = np.where(d['postula'] == 1, '#264653', '#e0a458')
for i in range(len(z)): ax.plot(range(len(cols)), z.iloc[i].values, color=color[i], alpha=0.15, lw=0.8)
ax.set_xticks(range(len(cols)), cols, rotation=20); ax.set_yticks([]); ax.set_title('Coordenadas paralelas (azul: postula)')
plt.tight_layout(); plt.show()""", 'Coordenadas paralelas de 300 estudiantes, normalizadas a [0, 1], con la postulación resaltada en color.', pkgs='matplotlib'),
    Ej('<p>Ordena (seriación) la matriz de correlaciones de las 8 variables numéricas: calcula el vector propio del mayor valor propio de la matriz de correlaciones (sin faltantes), fija su signo para que sus cargas sumen positivo y guárdalo como una Series indexada por variable y ordenada de menor a mayor carga. Ese es el orden para filas y columnas del mapa de calor.</p>',
       PLT + EST + NUM + "R = df[cols].dropna().corr()\nvalores, vectores = np.linalg.eigh(R.to_numpy())   # eigh entrega los valores propios de menor a mayor\nv = ...\nv = v * np.sign(v.sum())\norden = pd.Series(v, index=cols).sort_values()\nfig, ax = plt.subplots(figsize=(5, 4.5)); o = list(orden.index)\nim = ax.imshow(R.loc[o, o], cmap='RdBu_r', vmin=-1, vmax=1); ax.set_xticks(range(8), o, rotation=90); ax.set_yticks(range(8), o)\nfig.colorbar(im); plt.show()\nresultado = orden",
       PLT + EST + NUM + "R = df[cols].dropna().corr()\nvalores, vectores = np.linalg.eigh(R.to_numpy())   # eigh entrega los valores propios de menor a mayor\nv = vectores[:, -1]\nv = v * np.sign(v.sum())\norden = pd.Series(v, index=cols).sort_values()\nfig, ax = plt.subplots(figsize=(5, 4.5)); o = list(orden.index)\nim = ax.imshow(R.loc[o, o], cmap='RdBu_r', vmin=-1, vmax=1); ax.set_xticks(range(8), o, rotation=90); ax.set_yticks(range(8), o)\nfig.colorbar(im); plt.show()\nresultado = orden",
       'El vector del mayor valor propio es la última columna: vectores[:, -1].', pkgs='matplotlib'),
    Ej('<p>Toma una muestra de 200 estudiantes (' + c('random_state=0') + ') y, para los ejes ' + c('nem') + ' y ' + c('paes_mat') + ', cuenta los pares concordantes ' + f('C') + ' y discordantes ' + f('D') + ' (los cruces en coordenadas paralelas; los empates no cuentan) y calcula ' + f(r'\tau_a=(C-D)/\binom n2') + '. Guarda ' + c('[C, D, tau_a]') + '.</p>',
       EST + "s = df.dropna(subset=['paes_mat']).sample(200, random_state=0)\nu, v = s['nem'].to_numpy(), s['paes_mat'].to_numpy()\ni, j = np.triu_indices(len(u), 1)          # todos los pares i < j\nprod = np.sign(u[i] - u[j]) * np.sign(v[i] - v[j])\nC = ...\nD = ...\ntau_a = ...\nresultado = [C, D, tau_a]",
       EST + "s = df.dropna(subset=['paes_mat']).sample(200, random_state=0)\nu, v = s['nem'].to_numpy(), s['paes_mat'].to_numpy()\ni, j = np.triu_indices(len(u), 1)          # todos los pares i < j\nprod = np.sign(u[i] - u[j]) * np.sign(v[i] - v[j])\nC = int((prod > 0).sum())\nD = int((prod < 0).sum())\ntau_a = (C - D) / len(prod)\nresultado = [C, D, tau_a]",
       'Concordante: producto de signos positivo; discordante: negativo. len(prod) es n(n − 1)/2.', orden=True),
    propuestos([
        ('Con 8 variables, ¿cuántos paneles fuera de la diagonal tiene una SPLOM? ¿Cuántos órdenes de ejes de coordenadas paralelas se necesitan como mínimo para ver todos los pares como vecinos?',
         f(r'8\cdot7=56') + ' paneles fuera de la diagonal (28 pares distintos, cada uno dos veces). Órdenes: ' + f(r'\lceil 8/2\rceil=4') + ': 28 pares, 7 vecinos por orden.'),
        ('Entre dos ejes vecinos de coordenadas paralelas con 100 observaciones sin empates, la tau de Kendall es −0,6. ¿Cuántos cruces hay?',
         f(r'\binom{100}{2}\frac{1-(-0{,}6)}{2}=4950\cdot0{,}8=3960') + ' cruces.'),
        ('¿Por qué la normalización min-máx no cambia el número de cruces, pero sí la impresión visual del gráfico?',
         'Porque es una transformación creciente en cada eje: conserva el orden y por lo tanto qué pares son discordantes. Pero cambia dónde se producen los cruces y cuán inclinadas se ven las líneas: un atípico extremo aplasta a todos los demás contra un borde del eje.'),
    ]),
    check([
        ('¿Por qué ordenar las variables de una matriz de correlaciones?', 'Para que las variables relacionadas queden juntas y se vean bloques; el orden alfabético es arbitrario.'),
        ('¿Qué revela una X entre dos ejes de coordenadas paralelas?', 'Una relación negativa: muchos pares discordantes.'),
        ('¿Cuál es la principal limitación de la SPLOM?', 'Solo muestra relaciones de a dos variables, y con muchas variables los paneles se vuelven diminutos.'),
    ]),
])

# ============================================================ incertidumbre
v7 = Lec('incertidumbre', 'Visualizar la incertidumbre', 'Desviación, error estándar e intervalos; por qué los intervalos que se tocan no son una prueba; bandas y gráficos Q-Q', 'Avanzado', [
    ideas('Una barra de error puede mostrar tres cosas muy distintas: la <b>desviación estándar</b> (cuánto varían los datos), el <b>error estándar</b> (cuánto variaría el promedio) o un <b>intervalo de confianza</b>. Siempre di cuál es.',
          'Que dos intervalos de 95 % se toquen no significa que la diferencia "no sea significativa": con errores iguales, se tocan cuando ' + f(r'p\approx0{,}006') + '.',
          'En una regresión, la banda de confianza (para la recta) es angosta; la de predicción (para un caso nuevo) es mucho más ancha. Confundirlas exagera la precisión.',
          'Para mostrar distribuciones de resultados posibles funcionan mejor las frecuencias que las probabilidades: gráficos de cuantiles con puntos y gráficos de resultados hipotéticos.'),
    '<h3>Tres barras de error</h3>' + tabla(['barra', 'fórmula', 'responde'], [
        ['desviación estándar', f(r'\hat\sigma'), '¿cuánto varían los estudiantes?'],
        ['error estándar', f(r'\hat\sigma/\sqrt n'), '¿cuán preciso es el promedio?'],
        ['intervalo de 95 %', f(r'\bar x\pm t_{0{,}975,n-1}\,\hat\sigma/\sqrt n'), 'rango de valores del promedio compatibles con los datos']])
    + '<p>Con ' + f('n') + ' grande, la desviación estándar no cambia y el error estándar se achica como ' + f(r'1/\sqrt n') + '. Un gráfico con barras de desviación estándar de 1.000 estudiantes y otro con barras de error estándar se ven completamente distintos: hay que rotularlo.</p>'
    + deriv('Derivación: intervalos que se tocan y diferencias significativas', '<p>Dos promedios independientes con el mismo error estándar ' + f('s') + ' tienen diferencia ' + f(r'd=\bar x_1-\bar x_2') + ' con error estándar ' + f(r'\sqrt{s^2+s^2}=\sqrt2\,s') + '. La prueba al 5 % rechaza si ' + f(r'|d|>1{,}96\sqrt2\,s\approx2{,}77\,s') + '.</p>'
        + '<p>Los intervalos de 95 % de cada grupo son ' + f(r'\bar x_k\pm1{,}96\,s') + ' y dejan de tocarse cuando ' + f(r'|d|>2\cdot1{,}96\,s=3{,}92\,s') + '. Entre ' + f('2{,}77s') + ' y ' + f('3{,}92s') + ' la diferencia es significativa aunque los intervalos se traslapen. Justo cuando se tocan:</p>'
        + F(r'z = \frac{3{,}92\,s}{\sqrt2\,s}=2{,}77\quad\Rightarrow\quad p = 2\big(1-\Phi(2{,}77)\big)\approx 0{,}0056.')
        + '<p>Cumming y Finch (2005) dieron una regla práctica: con muestras de al menos 10 y errores parecidos, un traslape de cerca de la mitad del brazo del intervalo corresponde a ' + f(r'p\approx0{,}05') + '. Si lo que importa es la diferencia, lo honesto es graficar <b>la diferencia</b> con su intervalo.</p>')
    + '<h3>Bandas en una regresión</h3>' + formula('Bandas de confianza y de predicción (regresión simple)', r'\hat y(x_0)\pm t\,\hat\sigma\sqrt{\frac1n+\frac{(x_0-\bar x)^2}{S_{xx}}}\qquad\text{y}\qquad \hat y(x_0)\pm t\,\hat\sigma\sqrt{1+\frac1n+\frac{(x_0-\bar x)^2}{S_{xx}}}',
                                                     'La primera es para la recta promedio y se angosta como 1/√n; la segunda, para un caso nuevo, nunca baja de ± t·σ̂ por mucho que crezca n. Ambas se abren lejos de x̄.')
    + '<h3>Gráficos Q-Q</h3><p>Para comparar una muestra con una distribución teórica, se grafican los datos ordenados contra los cuantiles teóricos ' + f(r'F^{-1}\big((i-0{,}5)/n\big)') + '. Si la distribución calza, los puntos caen en una recta; colas pesadas se ven como una S, asimetría como una curva. '
      'La correlación de los puntos del Q-Q (Filliben, 1975) resume el ajuste en un número.</p>'
    + '<h3>Frecuencias en vez de probabilidades</h3><p>Las personas entienden mejor "3 de cada 20" que "15 %". Kay y coautores (2016) propusieron los <b>gráficos de cuantiles con puntos</b>: 20 puntos, cada uno un cuantil de la distribución predicha, apilados como un histograma ("¿cuándo llega mi micro?"). '
      'Hullman y coautores (2015) propusieron los <b>gráficos de resultados hipotéticos</b>: una animación de muestras posibles. Ambos hacen visible la variabilidad que un intervalo esconde.</p>'
    + ojo('Una barra de un gráfico de barras con una "antena" de error invita a pensar que los valores bajo el tope de la barra son más probables que los de arriba, lo que es falso. Para promedios con incertidumbre, mejor puntos con intervalos.'),
    demo(PLT + EST + """from scipy import stats
d = df.dropna(subset=['paes_mat'])
g = d.groupby('dependencia')['paes_mat']
t = pd.DataFrame({'media': g.mean(), 'de': g.std(), 'n': g.count()}).sort_values('media')
t['ee'] = t['de'] / np.sqrt(t['n'])
fig, axs = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, col, nom in [(axs[0], 'de', 'desviación estándar'), (axs[1], 'ee', 'intervalo 95 % (±1,96 EE)')]:
    k = 1 if col == 'de' else 1.96
    ax.errorbar(t['media'], range(len(t)), xerr=k * t[col], fmt='o', color='#264653', capsize=3)
    ax.set_title(nom); ax.set_yticks(range(len(t)), t.index)
plt.tight_layout(); plt.show()""", 'Los mismos promedios con barras de desviación estándar y con intervalos de confianza: cuentan historias opuestas.', pkgs='matplotlib,scipy'),
    Ej('<p>Construye la tabla para un gráfico de puntos con intervalos: por ' + c('dependencia') + ', la media de ' + c('paes_mat') + ' (sin faltantes), su error estándar ' + c('ee') + ' y los límites del intervalo de 95 % con la ' + f('t') + ' de Student (' + c('li') + ', ' + c('ls') + ').</p>',
       EST + "from scipy import stats\ng = df.dropna(subset=['paes_mat']).groupby('dependencia')['paes_mat']\nmedia, de, n = g.mean(), g.std(), g.count()\nee = ...\nq = stats.t.ppf(0.975, n - 1)\nresultado = pd.DataFrame({'media': media, 'ee': ee, 'li': ..., 'ls': ...})",
       EST + "from scipy import stats\ng = df.dropna(subset=['paes_mat']).groupby('dependencia')['paes_mat']\nmedia, de, n = g.mean(), g.std(), g.count()\nee = de / np.sqrt(n)\nq = stats.t.ppf(0.975, n - 1)\nresultado = pd.DataFrame({'media': media, 'ee': ee, 'li': media - q * ee, 'ls': media + q * ee})",
       'ee = de/√n; li = media − q·ee; ls = media + q·ee.', pkgs='scipy'),
    Ej('<p>Comprueba la derivación: con errores estándar iguales, ¿cuál es el valor ' + f('p') + ' de la diferencia cuando los dos intervalos de 95 % <b>justo se tocan</b>? ¿Y a cuántos errores estándar de distancia está el umbral de significancia al 5 %? Guarda ' + c('[p_toque, umbral]') + ' (usa 1,96 como cuantil).</p>',
       "from scipy import stats\nz_toque = ...\np_toque = 2 * (1 - stats.norm.cdf(z_toque))\numbral = ...\nresultado = [p_toque, umbral]",
       "from scipy import stats\nz_toque = 2 * 1.96 / np.sqrt(2)\np_toque = 2 * (1 - stats.norm.cdf(z_toque))\numbral = 1.96 * np.sqrt(2)\nresultado = [p_toque, umbral]",
       'Al tocarse, la diferencia es 2·1,96·s y su error estándar √2·s; el umbral es 1,96·√2.', orden=True, pkgs='scipy'),
    Ej('<p>Ajusta ' + c('paes_mat ~ nem') + ' por mínimos cuadrados y calcula el semiancho de la banda de confianza y de la banda de predicción al 95 % en ' + c('nem = 400, 560, 800') + '. Guarda los tres de confianza seguidos de los tres de predicción. Compara los órdenes de magnitud.</p>',
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat'])\nx, y = d['nem'].to_numpy(float), d['paes_mat'].to_numpy(float)\nn = len(x)\nb1, b0 = np.polyfit(x, y, 1)\nsigma = np.sqrt(((y - b0 - b1 * x)**2).sum() / (n - 2))\nSxx = ((x - x.mean())**2).sum()\nt = stats.t.ppf(0.975, n - 2)\nx0 = np.array([400, 560, 800])\nconf = ...\npred = ...\nresultado = np.concatenate([conf, pred])",
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat'])\nx, y = d['nem'].to_numpy(float), d['paes_mat'].to_numpy(float)\nn = len(x)\nb1, b0 = np.polyfit(x, y, 1)\nsigma = np.sqrt(((y - b0 - b1 * x)**2).sum() / (n - 2))\nSxx = ((x - x.mean())**2).sum()\nt = stats.t.ppf(0.975, n - 2)\nx0 = np.array([400, 560, 800])\nconf = t * sigma * np.sqrt(1 / n + (x0 - x.mean())**2 / Sxx)\npred = t * sigma * np.sqrt(1 + 1 / n + (x0 - x.mean())**2 / Sxx)\nresultado = np.concatenate([conf, pred])",
       'La de predicción agrega 1 dentro de la raíz.', orden=True, pkgs='scipy'),
    Ej('<p>Gráfico Q-Q: estandariza ' + c('paes_mat') + ' (sin faltantes), ordénalo, calcula los cuantiles normales teóricos ' + f(r'\Phi^{-1}((i-0{,}5)/n)') + ' y guarda la correlación entre ambos (la correlación del Q-Q). Dibuja los puntos con la recta identidad.</p>',
       PLT + EST + "from scipy import stats\ny = df['paes_mat'].dropna().to_numpy(float)\nn = len(y)\nz = np.sort((y - y.mean()) / y.std(ddof=1))\nteo = ...\nfig, ax = plt.subplots(figsize=(4, 4)); ax.plot(teo, z, '.', ms=2); ax.plot([-4, 4], [-4, 4], 'k--', lw=1); plt.show()\nresultado = np.corrcoef(teo, z)[0, 1]",
       PLT + EST + "from scipy import stats\ny = df['paes_mat'].dropna().to_numpy(float)\nn = len(y)\nz = np.sort((y - y.mean()) / y.std(ddof=1))\nteo = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)\nfig, ax = plt.subplots(figsize=(4, 4)); ax.plot(teo, z, '.', ms=2); ax.plot([-4, 4], [-4, 4], 'k--', lw=1); plt.show()\nresultado = np.corrcoef(teo, z)[0, 1]",
       'teo = stats.norm.ppf((np.arange(1, n + 1) − 0,5)/n).', rt=1e-5, pkgs='matplotlib,scipy'),
    propuestos([
        ('Dos grupos de 400 estudiantes tienen promedios 580 y 595, con desviación 100 en ambos. ¿Se traslapan sus intervalos de 95 %? ¿Es significativa la diferencia al 5 %?',
         'EE ' + f(r'=100/\sqrt{400}=5') + '. Intervalos: ' + f(r'580\pm9{,}8') + ' y ' + f(r'595\pm9{,}8') + ', es decir [570,2; 589,8] y [585,2; 604,8]: se traslapan. Diferencia 15 con EE ' + f(r'5\sqrt2=7{,}07') + ': ' + f(r'z=2{,}12') + ', ' + f(r'p\approx0{,}034') + '. Es significativa al 5 % pese al traslape.'),
        ('En la regresión del ejercicio, la banda de confianza en nem = 560 mide unos ±3,5 puntos y la de predicción unos ±190. Explica por qué la segunda casi no cambia entre nem = 400 y 800, mientras la primera va de unos ±3,5 en el centro a más de ±9 en nem = 800.',
         'La de predicción está dominada por el 1 dentro de la raíz (la variabilidad de cada estudiante, ' + f(r'\hat\sigma\approx97') + '), que no depende de ' + f('x_0') + '. La de confianza solo tiene ' + f(r'1/n+(x_0-\bar x)^2/S_{xx}') + ', muy chico cerca de ' + f(r'\bar x\approx560') + ' y que crece con la distancia a ' + f(r'\bar x') + '.'),
        ('Diseña un gráfico de cuantiles con 20 puntos para el tiempo de espera de una micro modelado como exponencial con media 8 minutos. ¿Qué valores tienen los puntos? ¿Cuántos puntos quedan sobre 15 minutos?',
         'Los puntos son los cuantiles ' + f(r'F^{-1}((i-0{,}5)/20) = -8\ln(1-(i-0{,}5)/20)') + ', ' + f(r'i=1,\dots,20') + '. ' + f(r'P(T>15)=e^{-15/8}\approx0{,}153') + ', así que unos 3 de 20 puntos quedan sobre 15 minutos: se lee directo "3 de cada 20 veces esperaré más de 15 minutos". (Exactamente: el cuantil 17 vale ' + f(r'-8\ln(0{,}175)\approx13{,}9') + ' y el 18, ' + f(r'-8\ln(0{,}125)\approx16{,}6') + ', así que son 3.)'),
    ]),
    check([
        ('¿Qué barra de error crece si duplico la muestra: la desviación estándar o el error estándar?', 'Ninguna crece: la desviación queda igual y el error estándar se reduce por √2.'),
        ('Si dos intervalos de 95 % se traslapan un poco, ¿se puede concluir que no hay diferencia?', 'No: con errores iguales la diferencia puede ser significativa con traslapes de hasta cerca de la mitad del brazo.'),
        ('¿Qué muestra un gráfico Q-Q con forma de S?', 'Colas más pesadas (o más livianas) que la distribución teórica.'),
    ]),
])

# ============================================================ narrativa, tableros y engaños
VENTAS = """ped = pd.read_csv('pedidos.csv', parse_dates=['fecha'])
det, prod = pd.read_csv('detalle.csv'), pd.read_csv('productos.csv')
l = det.merge(prod, left_on='producto_id', right_on='id').merge(ped[ped['estado'] != 'cancelado'], left_on='pedido_id', right_on='id')
l['monto'] = l['cantidad'] * l['precio']
mes = l.set_index('fecha').resample('MS')['monto'].sum()   # ingreso mensual sin cancelados
"""
v8 = Lec('narrativa', 'Tableros, narrativa y gráficos que engañan', 'Diseño de tableros, estructuras narrativas, índices base 100 y las trampas de ventana, eje doble y acumulados', 'Avanzado', [
    ideas('Un <b>tablero</b> sirve para monitorear y explorar; un <b>gráfico explicativo</b>, para convencer de una conclusión. Se diseñan distinto.',
          'El mantra de Shneiderman (1996): "primero la vista general, después acercar y filtrar, y el detalle a pedido".',
          'Un indicador sin comparación (contra la meta, contra el período anterior, contra el mismo mes del año pasado) no dice nada.',
          'Las trampas más comunes no son mentiras: son elecciones. Elegir la ventana de tiempo, la escala de un eje doble o mostrar acumulados puede hacer que los mismos datos cuenten historias opuestas.'),
    '<h3>Tableros</h3><p>Stephen Few distinguió tableros operativos (qué pasa ahora: inventario, pedidos del día), analíticos (por qué pasa: cortes y filtros) y estratégicos (cómo vamos contra las metas). Buenas prácticas que comparten:</p><ul>'
      '<li>Lo más importante arriba a la izquierda (es donde se empieza a leer) y en grande: los 3 a 5 indicadores clave.</li>'
      '<li>Cada indicador con su comparación y su tendencia (un número, la variación y una línea pequeña sin ejes, la <i>sparkline</i> de Tufte).</li>'
      '<li>Las mismas escalas y los mismos colores para lo mismo en todas las vistas; el color de alerta solo para alertas.</li>'
      '<li>Filtros globales visibles y que digan qué está filtrado. Pocas vistas: si hay que hacer scroll para entenderlo, son dos tableros.</li></ul>'
    + formula('Variaciones que acompañan a un indicador', r'\text{var. mensual} = 100\Big(\frac{y_t}{y_{t-1}}-1\Big),\qquad \text{var. interanual} = 100\Big(\frac{y_t}{y_{t-12}}-1\Big),\qquad \text{índice base 100: } I_t = 100\,\frac{y_t}{y_{t_0}}',
              'Con estacionalidad (diciembre siempre vende más), la comparación honesta es la interanual. El índice base 100 permite comparar series de distinta escala a partir de un mismo punto de partida.')
    + '<h3>Narrativa</h3><p>Segel y Heer (2010) estudiaron cómo los medios cuentan historias con datos y describieron un continuo entre lo guiado por el autor (una secuencia fija de gráficos con mensajes, como una presentación) y lo guiado por el lector (exploración libre). '
      'Una estructura muy usada es la "copa de martini": primero un tramo guiado que explica la conclusión y después se abre la exploración. Para un informe:</p>'
    + receta('Contar una historia con datos', ['Una oración con la conclusión y a quién le importa.', 'El gráfico que mejor la prueba, con el título que la dice y una anotación sobre el punto clave.', 'Contexto: comparado con qué, desde cuándo, con cuánta incertidumbre.', 'Lo que no se sabe y qué haría falta para saberlo.', 'Recién al final, el detalle para quien quiera explorar.'])
    + '<h3>Gráficos que engañan (sin mentir)</h3>' + tabla(['trampa', 'cómo funciona', 'defensa'], [
        ['elegir la ventana', 'empezar la serie en un mínimo o en un máximo cambia el signo del titular', 'mostrar la serie completa o justificar el inicio'],
        ['eje doble', 'con dos escalas libres, cualquier par de series se puede hacer coincidir', 'índices base 100 en un solo eje, o dos paneles'],
        ['acumulados', 'una suma acumulada siempre sube y esconde caídas', 'mostrar el valor por período'],
        ['escala log sin aviso', 'aplana un crecimiento explosivo', 'rotular y explicar la escala'],
        ['agregar mal', 'el total esconde que cada grupo va al revés (paradoja de Simpson)', 'mostrar por grupo; ver <a href="../causal/">inferencia causal</a>'],
        ['porcentaje sin base', '"+100 %" de 2 a 4 casos', 'dar el número absoluto junto al relativo']])
    + deriv('Derivación: por qué un eje doble puede alinear cualquier par de series', '<p>Sea ' + f('a_t') + ' en el eje izquierdo con límites ' + f(r'[L_0,L_1]') + '. Si el eje derecho tiene límites ' + f(r'[M_0,M_1]') + ', un valor ' + f('b') + ' se dibuja a la altura de ' + f(r'L_0+(b-M_0)\frac{L_1-L_0}{M_1-M_0}') + ': una transformación afín ' + f(r'b\mapsto\beta_0+\beta_1 b') + ' que elige quien hace el gráfico. '
        'Eligiendo los límites para que ' + f(r'\beta_0+\beta_1b_t') + ' tenga la misma media y desviación que ' + f('a_t') + ', es decir ' + f(r'M_k = \bar b + (L_k-\bar a)\,s_b/s_a') + ', las dos curvas quedan encimadas lo más posible. '
        'Con dos tendencias crecientes cualesquiera el resultado parece una relación fortísima. La correlación no cambia con la transformación afín, pero el gráfico sí.</p>')
    + ojo('Antes de publicar un gráfico, pregúntate: ¿el mismo dato, con otra ventana, otra escala u otra agregación, daría el titular contrario? Si sí, muestra eso o justifica tu elección.'),
    demo(PLT + VENTAS + """fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
axs[0].plot(mes.index, mes.cumsum() / 1e6, color='#264653'); axs[0].set_title('Acumulado: siempre sube')
axs[1].plot(mes.index, mes / 1e6, color='#264653'); axs[1].set_title('Por mes: se ven las caídas')
for ax in axs: ax.set_ylabel('millones de pesos'); ax.tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.show()""", 'El mismo ingreso de la tienda, acumulado y por mes.', pkgs='matplotlib'),
    Ej('<p>Arma el indicador principal de un tablero de ventas: el ingreso del último mes, su variación mensual y su variación interanual (en %). Guarda ' + c('[ultimo, var_mensual, var_interanual]') + '.</p>',
       VENTAS + "ultimo = mes.iloc[-1]\nvar_mensual = ...\nvar_interanual = ...\nresultado = [ultimo, var_mensual, var_interanual]",
       VENTAS + "ultimo = mes.iloc[-1]\nvar_mensual = 100 * (mes.iloc[-1] / mes.iloc[-2] - 1)\nvar_interanual = 100 * (mes.iloc[-1] / mes.iloc[-13] - 1)\nresultado = [ultimo, var_mensual, var_interanual]",
       'Interanual: compara con mes.iloc[-13], el mismo mes del año anterior.', orden=True),
    Ej('<p>La trampa de la ventana: con el ingreso mensual desde junio de 2025, calcula la variación porcentual a 3 meses para cada mes de inicio posible ' + f(r'100(y_{t+3}/y_t-1)') + ' y guarda la menor y la mayor. Con los mismos datos se puede titular "cayó" o "casi se duplicó".</p>',
       VENTAS + "q = mes['2025-06':]\nvar3 = ...\nresultado = [var3.min(), var3.max()]",
       VENTAS + "q = mes['2025-06':]\nvar3 = (100 * (q.shift(-3) / q - 1)).dropna()\nresultado = [var3.min(), var3.max()]",
       'q.shift(-3) trae el valor de tres meses después a la fila actual.', orden=True),
    Ej('<p>Fabrica un eje doble engañoso: con dos caminatas aleatorias independientes ' + c('a') + ' y ' + c('b') + ', calcula los límites del eje derecho ' + f(r'M_k=\bar b+(L_k-\bar a)s_b/s_a') + ' que las encima, si el eje izquierdo va de ' + c('a.min()') + ' a ' + c('a.max()') + '. Guarda ' + c('[M0, M1]') + ' y dibuja el resultado con ' + c('ax.twinx()') + '.</p>',
       PLT + "rng = np.random.default_rng(1)\na = np.cumsum(rng.normal(0, 1, 36)) + 50          # primero se sortea a, después b\nb = np.cumsum(rng.normal(0, 1, 36)) * 3 + 200\nL0, L1 = a.min(), a.max()\nM0 = ...\nM1 = ...\nfig, ax = plt.subplots(figsize=(6, 3)); ax.plot(a, color='#264653'); ax.set_ylim(L0, L1)\nax2 = ax.twinx(); ax2.plot(b, color='#b84a62'); ax2.set_ylim(M0, M1); plt.show()\nresultado = [M0, M1]",
       PLT + "rng = np.random.default_rng(1)\na = np.cumsum(rng.normal(0, 1, 36)) + 50          # primero se sortea a, después b\nb = np.cumsum(rng.normal(0, 1, 36)) * 3 + 200\nL0, L1 = a.min(), a.max()\nM0 = b.mean() + (L0 - a.mean()) * b.std() / a.std()\nM1 = b.mean() + (L1 - a.mean()) * b.std() / a.std()\nfig, ax = plt.subplots(figsize=(6, 3)); ax.plot(a, color='#264653'); ax.set_ylim(L0, L1)\nax2 = ax.twinx(); ax2.plot(b, color='#b84a62'); ax2.set_ylim(M0, M1); plt.show()\nresultado = [M0, M1]",
       'M = b.mean() + (L − a.mean())·b.std()/a.std(), para L0 y L1.', orden=True, pkgs='matplotlib'),
    propuestos([
        ('Un ministerio informa: "la matrícula técnica creció 50 %". Los datos: 2 liceos pasaron de 40 a 60 estudiantes, y en total el sistema tiene 20.000. ¿Qué preguntas harías y cómo lo graficarías honestamente?',
         '¿50 % de qué base? Son 20 estudiantes más sobre 20.000 (0,1 % del sistema). ¿Desde qué año y por qué ese? Graficaría la serie completa del número absoluto, con el total como contexto, y diría ambos números: "+20 estudiantes (+50 % en esos 2 liceos)".'),
        ('Un tablero muestra en grande "Ventas: $4.475.310". Propón qué le agregarías para que sirva para decidir.',
         'La variación contra el mes anterior (+18,1 %) y contra el mismo mes del año pasado (+83,4 %), la meta o el presupuesto y la brecha, una sparkline de 12 a 24 meses, y un desglose a un clic (por categoría o región). Con el color de alerta solo si se está bajo la meta.'),
        ('Muestra que la correlación de Pearson entre ' + f('a') + ' y ' + f(r'\beta_0+\beta_1b') + ' es la misma que entre ' + f('a') + ' y ' + f('b') + ' si ' + f(r'\beta_1>0') + '. ¿Qué implica para los ejes dobles?',
         f(r'\mathrm{Cov}(a,\beta_0+\beta_1b)=\beta_1\mathrm{Cov}(a,b)') + ' y ' + f(r'\mathrm{sd}(\beta_0+\beta_1b)=\beta_1\mathrm{sd}(b)') + ', así que ' + f(r'\beta_1') + ' se cancela. El gráfico de eje doble cambia la apariencia de la relación sin cambiar la relación: su escala es una elección libre, por eso puede inventar parecidos.'),
    ]),
    check([
        ('¿Qué le falta a un indicador que solo muestra un número?', 'Una comparación: contra la meta, el período anterior o el mismo período del año anterior.'),
        ('¿Por qué un gráfico acumulado puede engañar?', 'Porque siempre sube (con valores positivos) y esconde las caídas de cada período.'),
        ('¿Qué alternativa hay al eje doble?', 'Índices base 100 en un solo eje, o dos paneles alineados en el tiempo.'),
    ]),
])

# ============================================================ problemas tipo control
vc = Lec('controles-viz', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Resuélvelos en papel (con calculadora) antes de abrir la pauta.</p>',
    control('Problema 1: elegir anchos de banda',
        '<p>Tienes ' + f('n=1000') + ' puntajes con desviación estándar 100, rango intercuartílico 130 y rango total 600.</p>'
        '<ol type="a"><li>Calcula el ancho de barra de Scott y el de Freedman–Diaconis, y el número de barras que da FD.</li>'
        '<li>Calcula el ancho de Silverman para una KDE gaussiana.</li>'
        '<li>Si consigues ' + f('n=64000') + ' puntajes de la misma distribución, ¿cómo cambian el ancho FD y el de Silverman? Explica de dónde salen las tasas.</li></ol>',
        '<ol type="a"><li>' + f(r'n^{-1/3}=0{,}1') + '. Scott: ' + f(r'3{,}49\cdot100\cdot0{,}1=34{,}9') + '. FD: ' + f(r'2\cdot130\cdot0{,}1=26') + '. Barras: ' + f(r'\lceil600/26\rceil=\lceil23{,}1\rceil=24') + '.</li>'
        '<li>' + f(r'\min(100,\ 130/1{,}34)=97{,}0') + ' y ' + f(r'1000^{-1/5}\approx0{,}251') + ': ' + f(r'h=0{,}9\cdot97{,}0\cdot0{,}251\approx21{,}9') + '.</li>'
        '<li>Con 64 veces más datos: FD se divide por ' + f(r'64^{1/3}=4') + ' (queda 6,5) y Silverman por ' + f(r'64^{1/5}\approx2{,}30') + ' (queda ≈ 9,5). Las tasas salen de minimizar el AMISE: en el histograma ' + f(r'1/(nh)+h^2R(f^{\prime})/12') + ' da ' + f(r'h\propto n^{-1/3}') + '; en la KDE el sesgo es de orden ' + f('h^2') + ' (kernel simétrico) y ' + f(r'R(K)/(nh)+h^4\mu_2^2R(f^{\prime\prime})/4') + ' da ' + f(r'h\propto n^{-1/5}') + '.</li></ol>'),
    control('Problema 2: percepción, color y aspecto',
        '<p>Una agencia muestra las ventas de dos tiendas (100 y 300 millones) con círculos cuyo <b>radio</b> es proporcional a las ventas, dibujados en amarillo ' + c('#e9c46a') + ' sobre fondo blanco.</p>'
        '<ol type="a"><li>¿Qué razón de áreas se dibuja? ¿Qué razón se percibe (β = 0,7)? Compárala con la real.</li>'
        '<li>Si se escalara correctamente, ¿qué razón de radios tendría que usar y qué razón se percibiría?</li>'
        '<li>La luminancia relativa del amarillo es 0,578. ¿Cumple el contraste 3:1 con el blanco? ¿Qué cambiarías?</li>'
        '<li>La serie mensual de ventas tiene ' + f(r'R_x=34') + ' meses, ' + f(r'R_y=99') + ' y pendiente mediana absoluta 3,5. ¿Qué relación de aspecto da el banking a 45°?</li></ol>',
        '<ol type="a"><li>Radios 1:3 dan áreas 1:9. Se percibe ' + f(r'9^{0{,}7}\approx4{,}66') + ' cuando la real es 3: exagera la diferencia en 55 %.</li>'
        '<li>Radios en razón ' + f(r'\sqrt3\approx1{,}73') + ' (áreas 1:3). Se percibe ' + f(r'3^{0{,}7}\approx2{,}16') + ': se subestima, pero es el error conocido de leer áreas. Mejor aún: barras o puntos, que se leen por posición.</li>'
        '<li>' + f(r'(1+0{,}05)/(0{,}578+0{,}05)\approx1{,}67') + ': no cumple. Un amarillo oscuro (por ejemplo ' + c('#8a6d1f') + ', luminancia ≈ 0,164 y contraste ≈ 4,9) o un borde oscuro en los círculos lo arreglan.</li>'
        '<li>' + f(r'\alpha=99/(34\cdot3{,}5)\approx0{,}83') + ': un gráfico de 900 px de ancho debería medir unos 750 px de alto.</li></ol>'),
    control('Problema 3: un mapa de tasas',
        '<p>Un mapa muestra la tasa de postulación por comuna. Punta Arenas tiene 10 postulantes de 26 estudiantes y Puente Alto 111 de 279; la tasa nacional es 0,456.</p>'
        '<ol type="a"><li>Calcula ambas tasas, sus errores estándar y sus intervalos de 95 % (aproximación normal). ¿Se puede afirmar que Punta Arenas tiene la tasa más baja?</li>'
        '<li>Calcula las tasas contraídas con ' + f('m=50') + '. ¿Cambia el orden?</li>'
        '<li>Al agrupar por región en vez de comuna, la correlación entre tasa de preuniversitario y tasa de postulación sube de 0,3 a 0,8. ¿Qué concluyes sobre los estudiantes? Nombra los fenómenos.</li></ol>',
        '<ol type="a"><li>Punta Arenas: ' + f(r'0{,}385') + ', EE ' + f(r'\sqrt{0{,}385\cdot0{,}615/26}\approx0{,}095') + ', IC ' + f(r'[0{,}20;\ 0{,}57]') + '. Puente Alto: ' + f(r'0{,}398') + ', EE ' + f(r'\approx0{,}029') + ', IC ' + f(r'[0{,}34;\ 0{,}46]') + '. Los intervalos se traslapan casi por completo y el de Punta Arenas es tres veces más ancho: no se puede afirmar que sea la más baja.</li>'
        '<li>Punta Arenas: ' + f(r'(10+50\cdot0{,}456)/(26+50)\approx0{,}432') + '. Puente Alto: ' + f(r'(111+22{,}8)/329\approx0{,}407') + '. Sí: Punta Arenas, con pocos datos, se acerca mucho a la media nacional y Puente Alto, con muchos, casi no se mueve. Ahora la más baja es Puente Alto.</li>'
        '<li>Nada directo sobre los estudiantes: es el efecto de escala del MAUP (agregar promedia el ruido individual y sube la correlación) y concluir sobre personas sería la falacia ecológica. Para hablar de estudiantes hay que analizar los datos individuales.</li></ol>'),
])

# ============================================================ laboratorio
BASE_LAB = PLT + "from scipy import stats\n" + EST
lab = Lec('lab-visual', 'Laboratorio: un informe visual sobre las brechas en la PAES', 'De la tabla ordenada a la figura final con intervalos, paleta accesible y tasas estables', 'Avanzado', [
    intro_lab('Un centro de estudios te pide un informe visual de una página sobre cómo cambian el puntaje PAES de Matemática y la postulación según el quintil, la dependencia y la comuna. '
              'Tiene que ser honesto (con incertidumbre), accesible (colores legibles) y no dejarse engañar por las comunas chicas.',
              'datos ordenados, regla de Freedman–Diaconis, intervalos para proporciones, contraste de colores, contracción de tasas y una figura final con puntos e intervalos.',
              'No hay modelo que validar: el riesgo aquí es <b>mostrar ruido como si fuera señal</b>. Cada paso agrega una defensa contra eso.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Paso 1. Deja los datos ordenados para graficar: una fila por combinación de ' + c('quintil') + ' y ' + c('dependencia') + ', con columnas ' + c('n') + ' (estudiantes), ' + c('paes_mat') + ' (promedio) y ' + c('postula') + ' (tasa). Usa ' + c('agg') + ' con nombres y ' + c('reset_index') + '.</p>',
             ini="resumen = ...\n",
             sol="resumen = df.groupby(['quintil', 'dependencia']).agg(n=('id', 'size'), paes_mat=('paes_mat', 'mean'), postula=('postula', 'mean')).reset_index()\n",
             fin='resultado = resumen', pista="df.groupby(['quintil', 'dependencia']).agg(n=('id', 'size'), paes_mat=('paes_mat', 'mean'), postula=('postula', 'mean')).reset_index()"),
        dict(texto='<p>Paso 2. Antes de resumir, mira la distribución. Calcula el número de barras de Freedman–Diaconis para ' + c('paes_mat') + ' (sin faltantes) con ' + c("np.histogram_bin_edges(x, 'fd')") + ' y dibuja los histogramas en densidad de los quintiles 1 y 5 con esos bordes.</p>',
             ini="x = df['paes_mat'].dropna().to_numpy(float)\nbordes = ...\nbarras = len(bordes) - 1\n",
             sol="x = df['paes_mat'].dropna().to_numpy(float)\nbordes = np.histogram_bin_edges(x, 'fd')\nbarras = len(bordes) - 1\n",
             fin="fig, ax = plt.subplots(figsize=(6, 3))\nfor q in [1, 5]:\n    ax.hist(df.loc[df['quintil'] == q, 'paes_mat'].dropna(), bins=bordes, density=True, alpha=0.5, label=f'quintil {q}')\nax.legend(); plt.show()\nresultado = barras", pista="bordes = np.histogram_bin_edges(x, 'fd')"),
        dict(texto='<p>Paso 3. La tasa de postulación por quintil con su intervalo de 95 % (aproximación normal, ' + f(r'\hat p\pm1{,}96\sqrt{\hat p(1-\hat p)/n}') + '). Guarda una tabla ' + c('ic') + ' indexada por quintil con columnas ' + c('tasa') + ', ' + c('li') + ' y ' + c('ls') + '.</p>',
             ini="g = df.groupby('quintil')['postula']\np, n = g.mean(), g.count()\nee = ...\nic = pd.DataFrame({'tasa': p, 'li': ..., 'ls': ...})\n",
             sol="g = df.groupby('quintil')['postula']\np, n = g.mean(), g.count()\nee = np.sqrt(p * (1 - p) / n)\nic = pd.DataFrame({'tasa': p, 'li': p - 1.96 * ee, 'ls': p + 1.96 * ee})\n",
             fin='resultado = ic', pista='ee = √(p(1 − p)/n); li = p − 1,96·ee; ls = p + 1,96·ee.'),
        dict(texto='<p>Paso 4. Elige una paleta accesible: de los cinco colores candidatos, quédate (en el mismo orden) solo con los que tienen contraste de al menos 3:1 con el fondo blanco.</p>',
             ini=LUM + "def contraste_blanco(h):\n    return 1.05 / (luminancia(h) + 0.05)\ncandidatos = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']\npaleta = ...\n",
             sol=LUM + "def contraste_blanco(h):\n    return 1.05 / (luminancia(h) + 0.05)\ncandidatos = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']\npaleta = [h for h in candidatos if contraste_blanco(h) >= 3]\n",
             fin='resultado = paleta', pista='Una lista por comprensión con la condición contraste_blanco(h) >= 3.', orden=True),
        dict(texto='<p>Paso 5. El informe quiere nombrar las tres comunas con <b>menor</b> postulación. Contrae las tasas hacia la nacional con ' + f('m=50') + ' y guarda los nombres de las tres más bajas, de menor a mayor. Compáralas con las tres más bajas de la tasa cruda: ¿qué comuna sale y por qué?</p>',
             ini="pn = df['postula'].mean()\nc = df.groupby('comuna')['postula'].agg(['sum', 'count'])\ncontraida = ...\nprint((c['sum'] / c['count']).nsmallest(3))\nmas_bajas = ...\n",
             sol="pn = df['postula'].mean()\nc = df.groupby('comuna')['postula'].agg(['sum', 'count'])\ncontraida = (c['sum'] + 50 * pn) / (c['count'] + 50)\nprint((c['sum'] / c['count']).nsmallest(3))\nmas_bajas = list(contraida.nsmallest(3).index)\n",
             fin='resultado = mas_bajas', pista="contraida = (sum + 50·pn)/(count + 50); list(contraida.nsmallest(3).index).", orden=True),
        dict(texto='<p>Paso 6. La figura final: un gráfico de puntos con la tasa por quintil (en %) y barras de error horizontales con el semiancho del intervalo (también en %), en el primer color de tu paleta y con un título que diga la conclusión. '
                   'Completa ' + c('semiancho') + '. Se corrige con las posiciones de los puntos que dibujaste y los semianchos.</p>',
             ini="semiancho = ...\nfig, ax = plt.subplots(figsize=(6, 3))\ncont = ax.errorbar(100 * ic['tasa'], ic.index, xerr=semiancho, fmt='o', color=paleta[0], capsize=3)\nax.set_xlabel('postula (%)'); ax.set_ylabel('quintil')\nax.set_title(f\"El quintil 5 postula {100 * (ic['tasa'][5] - ic['tasa'][1]):.0f} puntos más que el quintil 1\")\nplt.show()\n",
             sol="semiancho = 100 * (ic['ls'] - ic['tasa'])\nfig, ax = plt.subplots(figsize=(6, 3))\ncont = ax.errorbar(100 * ic['tasa'], ic.index, xerr=semiancho, fmt='o', color=paleta[0], capsize=3)\nax.set_xlabel('postula (%)'); ax.set_ylabel('quintil')\nax.set_title(f\"El quintil 5 postula {100 * (ic['tasa'][5] - ic['tasa'][1]):.0f} puntos más que el quintil 1\")\nplt.show()\n",
             fin='resultado = np.concatenate([cont[0].get_xdata(), np.asarray(semiancho)])', pista="semiancho = 100 * (ic['ls'] − ic['tasa'])", orden=True),
    ], pkgs='matplotlib,scipy'),
], lab=True, fin='Tu informe muestra brechas con su incertidumbre, colores que se leen y un ranking de comunas que no premia ni castiga el azar de las comunas chicas. '
               'Recuerda que es descriptivo: el quintil va junto con el colegio y muchas otras cosas, así que no prueba causas.')

S.lecciones += [v1, v2, v3, v4, v5, v6, v7, v8, vc, lab]
S.subtitulo = 'Percepción, gramática, color, densidades, mapas, incertidumbre y narrativa'
SECCION = S.ordenar()
