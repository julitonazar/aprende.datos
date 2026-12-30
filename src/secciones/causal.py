"""Análisis de datos e inferencia causal: lecciones antiguas + identificación y estimación al nivel de un magíster
(aleatorización, grafos, matching, doble robustez, instrumentos, LATE, eventos, control sintético, panel, CATE y sensibilidad)."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('causal')
TUT = "t = pd.read_csv('tutorias.csv')\ncovs = ['quintil', 'puntaje_previo', 'motivacion']\nX = t[covs].to_numpy(float)\nT = t['tutoria'].to_numpy()\nY = t['puntaje_final'].to_numpy(float)\n"

# ============================================================ 1 Aleatorización
POB = """rng = np.random.default_rng(0)
N = 1000
y0 = rng.normal(50, 10, N)                          # resultado sin tratamiento
tau = 5 + 0.3 * (y0 - 50) + rng.normal(0, 2, N)     # efecto individual (heterogéneo)
y1 = y0 + tau
ATE = tau.mean()
"""
c1 = Lec('aleatorizacion', 'Aleatorización: por qué identifica el efecto y cómo se hace inferencia', 'Supuestos SUTVA y de consistencia, ATE, ATT y ATC, la varianza de Neyman y el ajuste por covariables', 'Intermedio', [
    ideas('Un efecto causal compara dos resultados potenciales de la misma unidad; el problema es que solo se observa uno. La pregunta de <b>identificación</b> es: ¿bajo qué supuestos un promedio observable es igual al efecto?',
          'Con asignación al azar, el tratamiento es independiente de los resultados potenciales, y la diferencia de medias es insesgada para el <b>ATE</b>. Sin azar, hay que defender otros supuestos.',
          'La varianza de la diferencia de medias tiene una fórmula exacta (Neyman, 1923) que no se puede estimar del todo: el estimador usual es <b>conservador</b>. Ajustar por covariables previas bien hecho reduce la varianza sin sesgar.'),
    '<h3>El marco de resultados potenciales</h3><p>Para cada unidad ' + f('i') + ' hay dos resultados, ' + f('Y_i(1)') + ' y ' + f('Y_i(0)') + '. Se necesitan dos supuestos para conectarlos con los datos:</p>'
    + tabla(['supuesto', 'qué dice', 'cuándo falla'], [
        ['SUTVA (no interferencia)', 'el resultado de ' + f('i') + ' depende solo de su propio tratamiento', 'vacunas (protegen a los vecinos), tutorías entre compañeros, mercados con precios que se ajustan'],
        ['consistencia', f(r'Y_i = T_iY_i(1)+(1-T_i)Y_i(0)') + ': hay una sola versión del tratamiento', '"ir a tutoría" significa cosas distintas en distintos colegios']])
    + formula('Estimandos', r'\mathrm{ATE}=\mathbb E[Y(1)-Y(0)],\qquad \mathrm{ATT}=\mathbb E[Y(1)-Y(0)\mid T=1],\qquad \mathrm{ATC}=\mathbb E[Y(1)-Y(0)\mid T=0]',
              'Son preguntas distintas: el ATT responde "¿le sirvió a quienes lo recibieron?" y el ATE "¿qué pasaría si se lo diéramos a todos?". Con efectos heterogéneos y autoselección, pueden diferir mucho.')
    + deriv('Por qué la aleatorización identifica el ATE', '<p>Si ' + f(r'T\perp\big(Y(1),Y(0)\big)') + ' (el azar decide, sin mirar a la persona), entonces por consistencia e independencia:</p>'
        + F(r'\mathbb E[Y\mid T=1] = \mathbb E[Y(1)\mid T=1] = \mathbb E[Y(1)],\qquad \mathbb E[Y\mid T=0]=\mathbb E[Y(0)].')
        + '<p>Restando, ' + f(r'\mathbb E[Y\mid T=1]-\mathbb E[Y\mid T=0]=\mathrm{ATE}') + '. Sin independencia, la misma resta es ' + f(r'\mathrm{ATT} + \big(\mathbb E[Y(0)\mid T=1]-\mathbb E[Y(0)\mid T=0]\big)') + ': efecto en los tratados más sesgo de selección. Con azar, además, ' + f(r'\mathrm{ATT}=\mathrm{ATC}=\mathrm{ATE}') + '.</p>')
    + formula('Varianza de Neyman (población finita, asignación completamente aleatoria)', r'\mathrm{Var}(\hat\tau) = \frac{S_1^2}{n_1}+\frac{S_0^2}{n_0}-\frac{S_\tau^2}{N},\qquad \hat\tau=\bar Y_{T=1}-\bar Y_{T=0}',
              f(r'S_1^2,S_0^2') + ' son las varianzas de ' + f('Y(1)') + ' y ' + f('Y(0)') + ' en la población y ' + f(r'S_\tau^2') + ' la de los efectos individuales. Como ' + f(r'S_\tau^2') + ' nunca se observa (no vemos ' + f('Y(1)') + ' y ' + f('Y(0)') + ' de la misma persona), se usa ' + f(r's_1^2/n_1+s_0^2/n_0') + ', que es insesgado para una cota superior: el intervalo es conservador, y exacto si el efecto es constante.')
    + '<h3>Ajuste por covariables en un experimento</h3><p>Agregar una variable medida <b>antes</b> del tratamiento (como el puntaje previo) no es necesario para la insesgadez, pero reduce la varianza si predice el resultado. '
      'Freedman (2008) advirtió que la regresión ' + f(r'Y\sim T+X') + ' puede tener sesgo de muestra finita y errores estándar engañosos; Lin (2013) mostró que la versión con <b>covariables centradas e interacción</b>, ' + f(r'Y\sim T + (X-\bar X) + T(X-\bar X)') + ', nunca empeora la precisión asintótica y con errores robustos da intervalos válidos. '
      'La idea práctica de CUPED en empresas tecnológicas es la misma. Lo que <b>no</b> se debe ajustar es una variable medida después del tratamiento, porque puede ser un mediador o un colisionador.</p>'
    + ojo('La aleatorización garantiza igualdad <b>en promedio</b> sobre repeticiones, no en tu muestra: en un experimento chico los grupos pueden quedar desbalanceados por azar. Eso no sesga el estimador, pero lo hace ruidoso; se evita con <b>bloques</b> (aleatorizar dentro de estratos de una covariable importante).'),
    demo("rng = np.random.default_rng(0)\nt = pd.read_csv('tutorias.csv')\nazar = rng.permutation(len(t)) < len(t) // 2\ncovs = ['quintil', 'puntaje_previo', 'motivacion']\nprint(pd.DataFrame({'elegido': t.groupby('tutoria')[covs].mean().diff().iloc[-1], 'al azar': t[covs][azar].mean() - t[covs][~azar].mean()}).round(3))",
         'Diferencias de covariables previas entre grupos: cuando cada estudiante eligió, y con una asignación al azar.'),
    Ej('<p>Con la población finita de la celda (' + f('N=1000') + ', efectos heterogéneos), repite 2.000 asignaciones completamente aleatorias de 500 tratados (' + c('rng.permutation(N) < 500') + ', con el mismo ' + c('rng') + ' a continuación). '
       'Para cada una calcula ' + f(r'\hat\tau') + ' y el estimador de varianza ' + f(r's_1^2/n_1+s_0^2/n_0') + '. Calcula también la varianza exacta con la fórmula de Neyman (usa ' + c('var(ddof=1)') + ' de ' + c('y1') + ', ' + c('y0') + ' y ' + c('tau') + '). Guarda ' + c('[sesgo, varianza simulada de τ̂, varianza exacta, promedio de la varianza estimada]') + '.</p>',
       POB + "est, vhat = [], []\nfor _ in range(2000):\n    T = rng.permutation(N) < 500\n    yobs = np.where(T, y1, y0)\n    est.append(...)\n    vhat.append(...)\nexacta = ...\nresultado = [np.mean(est) - ATE, np.var(est), exacta, np.mean(vhat)]",
       POB + "est, vhat = [], []\nfor _ in range(2000):\n    T = rng.permutation(N) < 500\n    yobs = np.where(T, y1, y0)\n    est.append(yobs[T].mean() - yobs[~T].mean())\n    vhat.append(yobs[T].var(ddof=1) / 500 + yobs[~T].var(ddof=1) / 500)\nexacta = y1.var(ddof=1) / 500 + y0.var(ddof=1) / 500 - tau.var(ddof=1) / N\nresultado = [np.mean(est) - ATE, np.var(est), exacta, np.mean(vhat)]",
       'est: media de tratados − media de controles; vhat: var(ddof=1)/500 de cada grupo, sumadas; exacta: S₁²/500 + S₀²/500 − S_τ²/N.', orden=True, rt=-0.01),
    '<p>El sesgo es prácticamente cero. La varianza simulada (cerca de 0,49) se parece a la exacta (0,515; la diferencia es error de simulación, de unos ±0,016 con 2.000 repeticiones), y el estimador usual promedia 0,528: la excede justo en ' + f(r'S_\tau^2/N\approx0{,}013') + ', el término que no se puede estimar.</p>',
    Ej('<p>Ganancia del ajuste por covariables. Repite 1.000 experimentos de ' + f('n=400') + ' (' + c('rng = np.random.default_rng(1)') + '; en cada uno se sortean ' + c('x') + ', luego el ruido y luego la asignación de 200 tratados) con ' + f(r'Y(0)=2x+\varepsilon') + ' y efecto 1. '
       'Compara la desviación estándar entre experimentos de la diferencia de medias y del estimador de Lin (coeficiente de ' + f('T') + ' en ' + f(r'Y\sim 1+T+\tilde x+T\tilde x') + ', con ' + f(r'\tilde x=x-\bar x') + '). Guarda ' + c('[de_diferencia, de_lin, promedio_lin]') + '.</p>',
       """rng = np.random.default_rng(1)
dif, lin = [], []
for _ in range(1000):
    x = rng.normal(0, 1, 400)
    y0 = 2 * x + rng.normal(0, 1, 400)
    T = rng.permutation(400) < 200
    y = y0 + 1.0 * T
    dif.append(y[T].mean() - y[~T].mean())
    xc = x - x.mean()
    Z = np.column_stack([np.ones(400), T, xc, T * xc])
    lin.append(...)
resultado = [np.std(dif), np.std(lin), np.mean(lin)]""",
       """rng = np.random.default_rng(1)
dif, lin = [], []
for _ in range(1000):
    x = rng.normal(0, 1, 400)
    y0 = 2 * x + rng.normal(0, 1, 400)
    T = rng.permutation(400) < 200
    y = y0 + 1.0 * T
    dif.append(y[T].mean() - y[~T].mean())
    xc = x - x.mean()
    Z = np.column_stack([np.ones(400), T, xc, T * xc])
    lin.append(np.linalg.lstsq(Z, y, rcond=None)[0][1])
resultado = [np.std(dif), np.std(lin), np.mean(lin)]""",
       'np.linalg.lstsq(Z, y, rcond=None)[0][1] es el coeficiente de T.', orden=True, rt=0.02),
    '<p>La desviación baja a menos de la mitad (de cerca de ' + f(r'\sqrt{4\cdot5/400}\approx0{,}22') + ' a cerca de ' + f(r'\sqrt{4\cdot1/400}=0{,}10') + '): es como tener unas cinco veces más datos, gratis, porque ' + f('x') + ' explica el 80 % de la varianza del resultado.</p>',
    Ej('<p>Autoselección: en la misma población, supón que cada persona decide tratarse si ' + f(r'\tau_i+u_i>6') + ' con ' + f(r'u_i\sim\mathcal N(0,2^2)') + ' (sigue el mismo ' + c('rng') + ' de la celda). Guarda ' + c('[ATE, ATT, diferencia_ingenua]') + '.</p>',
       POB + "T = tau + rng.normal(0, 2, N) > 6\nyobs = np.where(T, y1, y0)\nATT = ...\ningenua = ...\nresultado = [ATE, ATT, ingenua]",
       POB + "T = tau + rng.normal(0, 2, N) > 6\nyobs = np.where(T, y1, y0)\nATT = tau[T].mean()\ningenua = yobs[T].mean() - yobs[~T].mean()\nresultado = [ATE, ATT, ingenua]",
       'ATT = promedio de tau entre los tratados.', orden=True),
    '<p>Quienes se tratan son los que más ganan (ATT mayor que ATE), y además tenían ' + f('Y(0)') + ' más alto (el efecto crece con ' + f('Y(0)') + '): la diferencia ingenua suma ambas cosas y exagera el efecto.</p>',
    propuestos([
        ('Demuestra que en un experimento completamente aleatorio con ' + f('n_1') + ' tratados de ' + f('N') + ', ' + f(r'\mathbb E[\bar Y_{T=1}] = \bar Y(1)') + ', el promedio poblacional de ' + f('Y(1)') + '.',
         f(r'\bar Y_{T=1} = \frac{1}{n_1}\sum_i T_iY_i(1)') + ' y, por simetría, ' + f(r'P(T_i=1)=n_1/N') + ' para todo ' + f('i') + '. Entonces ' + f(r'\mathbb E[\bar Y_{T=1}] = \frac1{n_1}\sum_i\frac{n_1}{N}Y_i(1)=\bar Y(1)') + '. Lo único aleatorio es ' + f('T') + ': los resultados potenciales son fijos.'),
        ('Si el efecto es constante (' + f(r'Y_i(1)=Y_i(0)+\tau') + '), ¿cuánto vale ' + f(r'S_\tau^2') + '? ¿Qué implica para el estimador de varianza de Neyman?',
         f(r'S_\tau^2=0') + ' y además ' + f('S_1^2=S_0^2') + ': la fórmula queda ' + f(r'S_1^2/n_1+S_0^2/n_0') + ' y el estimador usual es insesgado (no conservador). Cuanto más heterogéneo el efecto, más conservador.'),
        ('Una ONG entrega tutorías al azar a la mitad de los estudiantes de un curso, y los estudiantes estudian en grupos. ¿Qué supuesto se arriesga y cómo rediseñarías el experimento?',
         'SUTVA: un compañero con tutoría puede ayudar a otro sin ella, contaminando el control y achicando el efecto estimado. Se aleatoriza por <b>curso</b> o por colegio (conglomerados), aceptando menos precisión, y se analiza con errores por conglomerado.'),
    ]),
    check([
        ('¿Qué garantiza la aleatorización?', 'Que el tratamiento sea independiente de los resultados potenciales, de modo que la diferencia de medias estima el ATE sin sesgo.'),
        ('¿Por qué el estimador de varianza de Neyman es conservador?', 'Porque no puede estimar la varianza de los efectos individuales, que se resta en la fórmula exacta.'),
        ('¿Qué covariables se pueden ajustar en un experimento?', 'Solo las medidas antes del tratamiento; las posteriores pueden ser mediadores o colisionadores.'),
    ]),
])

# ============================================================ 2 d-separación
DAG = """import networkx as nx
G = nx.DiGraph([('Q', 'T'), ('Q', 'Y'), ('Q', 'P'), ('M', 'T'), ('M', 'Y'), ('M', 'P'), ('P', 'T'),
                ('T', 'A'), ('A', 'Y'), ('T', 'Y'), ('T', 'S'), ('Y', 'S')])
def d_separados(G, x, y, z):
    z = set(z)
    anc = z | {x, y}
    for v in list(anc):
        anc |= nx.ancestors(G, v)
    H = G.subgraph(anc)
    M = nx.Graph(H.to_undirected())
    for v in H:
        padres = list(H.predecessors(v))
        for i in range(len(padres)):
            for j in range(i + 1, len(padres)):
                M.add_edge(padres[i], padres[j])
    M.remove_nodes_from(z)
    return not nx.has_path(M, x, y)
"""
c2 = Lec('dsep', 'Grafos causales a fondo: d-separación, puerta trasera y sesgo de selección', 'Caminos y bloqueo, el algoritmo de d-separación, la fórmula de ajuste y por qué filtrar la muestra puede crear correlaciones', 'Intermedio', [
    ideas('Un DAG codifica supuestos causales; la <b>d-separación</b> dice qué independencias implican esos supuestos, y por lo tanto qué se puede comprobar con datos.',
          'El <b>criterio de la puerta trasera</b> dice qué conjunto de variables basta ajustar para identificar el efecto, y la <b>fórmula de ajuste</b> dice cómo.',
          'Condicionar en un colisionador (o en algo que causa) abre un camino falso. Seleccionar la muestra por una consecuencia del tratamiento y del resultado es eso mismo: <b>sesgo de selección</b>.'),
    '<h3>Bloqueo de caminos</h3><p>Un camino entre ' + f('X') + ' e ' + f('Y') + ' es una secuencia de aristas sin importar su dirección. Un camino está <b>bloqueado</b> por un conjunto ' + f('Z') + ' si contiene:</p>'
    + tabla(['estructura', 'dibujo', 'bloqueado si…'], [['cadena', f(r'A\to B\to C'), f('B\\in Z')], ['bifurcación', f(r'A\leftarrow B\to C'), f('B\\in Z')],
                                                     ['colisionador', f(r'A\to B\leftarrow C'), f('B\\notin Z') + ' y ningún descendiente de ' + f('B') + ' está en ' + f('Z')]])
    + formula('d-separación (Pearl, 1988)', r'X\perp_d Y\mid Z\iff \text{todo camino entre } X \text{ e } Y \text{ está bloqueado por } Z\ \ \Longrightarrow\ \ X\perp\!\!\!\perp Y\mid Z \text{ en toda distribución compatible con el DAG}',
              'Al revés no: los datos pueden tener independencias "accidentales" que el grafo no implica (por ejemplo, dos caminos que se cancelan exactamente).')
    + receta('Algoritmo para decidir X ⊥ Y | Z (Lauritzen et al., 1990)', ['Quédate con el subgrafo de ' + f('X, Y, Z') + ' y todos sus ancestros.', '"Casa a los padres": une con una arista sin dirección cada par de nodos con un hijo común en ese subgrafo; luego olvida las direcciones (grafo moral).', 'Borra los nodos de ' + f('Z') + '.', 'Si ' + f('X') + ' e ' + f('Y') + ' quedan desconectados, están d-separados.'])
    + formula('Criterio de la puerta trasera y fórmula de ajuste (Pearl, 1993)', r'Z \text{ válido si: (i) ningún nodo de } Z \text{ desciende de } T;\ \text{(ii) } Z \text{ bloquea todo camino de } T \text{ a } Y \text{ que entra a } T.\qquad P\big(y\mid do(t)\big)=\sum_z P(y\mid t,z)\,P(z)',
              'La condición (ii) se comprueba con d-separación en el grafo sin las flechas que <b>salen</b> de ' + f('T') + '. La fórmula de ajuste (estandarización) promedia las comparaciones dentro de cada ' + f('z') + ' con los pesos de toda la población.')
    + deriv('Por qué condicionar en un colisionador crea dependencia', '<p>Sean ' + f(r'X,Y\sim\mathcal N(0,1)') + ' independientes y ' + f('K=X+Y') + '. La correlación de ' + f('X') + ' e ' + f('Y') + ' dentro de cada valor de ' + f('K') + ' es la correlación parcial:</p>'
        + F(r'\rho_{XY\cdot K} = \frac{\rho_{XY}-\rho_{XK}\rho_{YK}}{\sqrt{(1-\rho_{XK}^2)(1-\rho_{YK}^2)}} = \frac{0-\frac{1}{\sqrt2}\cdot\frac{1}{\sqrt2}}{\frac12} = -1.')
        + '<p>Si sabes que ' + f('X+Y=k') + ', saber ' + f('X') + ' determina ' + f('Y') + '. Con ruido en ' + f('K') + ' la correlación es negativa pero no −1. Lo mismo pasa al <b>seleccionar</b> por ' + f('K') + ' (solo admitidos, solo hospitalizados): es el sesgo de Berkson (1946).</p>')
    + '<p>En el grafo de la celda: ' + f('Q') + ' quintil, ' + f('M') + ' motivación, ' + f('P') + ' puntaje previo, ' + f('T') + ' tutoría, ' + f('A') + ' asistencia (mediador), ' + f('Y') + ' puntaje final y ' + f('S') + ' "aparece en la encuesta de seguimiento" (lo causan ' + f('T') + ' e ' + f('Y') + ').</p>'
    + ojo('Una variable puede ser confusor y colisionador a la vez (el sesgo M: ' + f(r'T\leftarrow U_1\to C\leftarrow U_2\to Y') + '). Ajustar por ' + f('C') + ' ahí abre un camino. La regla "ajusta por todo lo previo al tratamiento" es una buena heurística, no un teorema.'),
    demo("rng = np.random.default_rng(2)\ntalento, esfuerzo = rng.normal(size=(2, 20_000))\nadmitido = talento + esfuerzo + rng.normal(0, 0.5, 20_000) > 1.5\n"
         "print('correlación en toda la población:', np.corrcoef(talento, esfuerzo)[0, 1].round(3))\nprint('correlación entre admitidos:     ', np.corrcoef(talento[admitido], esfuerzo[admitido])[0, 1].round(3))",
         'Sesgo de Berkson: talento y esfuerzo son independientes, pero entre los admitidos parecen sustitutos.'),
    Ej('<p>La función ' + c('d_separados') + ' de la celda implementa el algoritmo. Úsala para responder, en este orden: ' + f(r'Q\perp M') + '; ' + f(r'Q\perp M\mid P') + '; ' + f(r'A\perp Q\mid T') + '; ' + f(r'M\perp S\mid\{T,Y\}') + '. Guarda la lista de cuatro booleanos.</p>',
       DAG + "resultado = [d_separados(G, 'Q', 'M', []), ...]",
       DAG + "resultado = [d_separados(G, 'Q', 'M', []), d_separados(G, 'Q', 'M', ['P']), d_separados(G, 'A', 'Q', ['T']), d_separados(G, 'M', 'S', ['T', 'Y'])]",
       "Llama a d_separados(G, x, y, z) con cada pregunta; z es una lista.", orden=True, pkgs='networkx'),
    '<p>' + f('Q') + ' y ' + f('M') + ' son independientes, pero dejan de serlo al condicionar en ' + f('P') + ' (un colisionador). ' + f('A') + ' solo depende de ' + f('Q') + ' a través de ' + f('T') + '. Y aunque condicionar en ' + f('T') + ' abre ' + f(r'M\to T\leftarrow Q') + ', ese camino vuelve a cerrarse en ' + f('Y') + '.</p>',
    Ej('<p>Escribe ' + c('puerta_trasera(G, t, y, Z)') + ': verdadero si ningún nodo de ' + c('Z') + ' desciende de ' + c('t') + ' y ' + c('t') + ' queda d-separado de ' + c('y') + ' dado ' + c('Z') + ' en el grafo sin las aristas que salen de ' + c('t') + '. Evalúa para ' + f('T\\to Y') + ' los conjuntos '
       + c("['Q', 'M']") + ', ' + c("['Q']") + ', ' + c("['Q', 'M', 'P']") + ', ' + c("['P']") + ' y ' + c("['Q', 'M', 'A']") + '. Guarda la lista de booleanos.</p>',
       DAG + "def puerta_trasera(G, t, y, Z):\n    if set(Z) & nx.descendants(G, t):\n        return False\n    G2 = G.copy()\n    G2.remove_edges_from(...)\n    return ...\nconjuntos = [['Q', 'M'], ['Q'], ['Q', 'M', 'P'], ['P'], ['Q', 'M', 'A']]\nresultado = [puerta_trasera(G, 'T', 'Y', Z) for Z in conjuntos]",
       DAG + "def puerta_trasera(G, t, y, Z):\n    if set(Z) & nx.descendants(G, t):\n        return False\n    G2 = G.copy()\n    G2.remove_edges_from(list(G.out_edges(t)))\n    return d_separados(G2, t, y, Z)\nconjuntos = [['Q', 'M'], ['Q'], ['Q', 'M', 'P'], ['P'], ['Q', 'M', 'A']]\nresultado = [puerta_trasera(G, 'T', 'Y', Z) for Z in conjuntos]",
       'G2.remove_edges_from(list(G.out_edges(t))) y luego d_separados(G2, t, y, Z).', orden=True, pkgs='networkx'),
    '<p>Ajustar solo por ' + f('P') + ' no basta: ' + f('P') + ' es un colisionador entre ' + f('Q') + ' y ' + f('M') + ', y condicionar en él deja abierto ' + f(r'T\leftarrow Q\to Y') + ' y abre caminos nuevos. Agregar ' + f('A') + ' (un mediador) viola la condición (i).</p>',
    Ej('<p>Sesgo del colisionador en una regresión. Simula ' + f('n=10.000') + ' (' + c('rng = np.random.default_rng(3)') + ': primero ' + f('T') + ', luego el ruido de ' + f('Y') + ', luego el de ' + f('K') + ') con ' + f(r'T\sim\mathcal N(0,1)') + ', ' + f(r'Y=1\cdot T+\varepsilon') + ' y ' + f(r'K=T+Y+\nu') + ' (todas las perturbaciones normales estándar). '
       'Guarda ' + c('[coef de T en Y ~ T, coef de T en Y ~ T + K]') + '.</p>',
       "rng = np.random.default_rng(3)\nn = 10_000\nT = rng.normal(size=n)\nY = T + rng.normal(size=n)\nK = T + Y + rng.normal(size=n)\nuno = np.ones(n)\nsin = np.linalg.lstsq(np.column_stack([uno, T]), Y, rcond=None)[0][1]\ncon = ...\nresultado = [sin, con]",
       "rng = np.random.default_rng(3)\nn = 10_000\nT = rng.normal(size=n)\nY = T + rng.normal(size=n)\nK = T + Y + rng.normal(size=n)\nuno = np.ones(n)\nsin = np.linalg.lstsq(np.column_stack([uno, T]), Y, rcond=None)[0][1]\ncon = np.linalg.lstsq(np.column_stack([uno, T, K]), Y, rcond=None)[0][1]\nresultado = [sin, con]",
       'Agrega K como columna y toma el coeficiente de T.', orden=True, rt=0.02),
    '<p>Sin ' + f('K') + ' sale el efecto correcto (1). Con ' + f('K') + ' el coeficiente baja a cerca de 0: dentro de un mismo ' + f('K') + ', un ' + f('T') + ' alto "obliga" a un ' + f('Y') + ' más bajo. Puedes comprobar con FWL que el valor teórico es ' + f('0') + '.</p>',
    propuestos([
        ('En el DAG ' + f(r'Z_1\to T\to Y,\ Z_1\to Z_2\to Y,\ T\to M\to Y,\ U\to Z_2,\ U\to Y') + ' (' + f('U') + ' no se mide), ¿cuáles de ' + f(r'\{Z_1\}') + ', ' + f(r'\{Z_2\}') + ', ' + f(r'\{Z_1,Z_2\}') + ', ' + f(r'\{Z_1,M\}') + ' cumplen la puerta trasera?',
         'Caminos traseros: ' + f(r'T\leftarrow Z_1\to Z_2\to Y') + ' y ' + f(r'T\leftarrow Z_1\to Z_2\leftarrow U\to Y') + '. ' + f(r'\{Z_1\}') + ' los bloquea todos: válido. ' + f(r'\{Z_2\}') + ' bloquea el primero pero abre el segundo (' + f('Z_2') + ' es colisionador ahí): no válido. ' + f(r'\{Z_1,Z_2\}') + ': ' + f('Z_1') + ' bloquea ambos, válido. ' + f(r'\{Z_1,M\}') + ': ' + f('M') + ' desciende de ' + f('T') + ', no válido.'),
        ('Con ' + f('T') + ' y ' + f('Y') + ' binarias y un confusor binario ' + f('Z') + ' con ' + f('P(Z=1)=0{,}4') + ', ' + f(r'P(Y=1\mid t,z)') + ' es 0,2 (t=0, z=0), 0,3 (1, 0), 0,5 (0, 1), 0,7 (1, 1). Calcula ' + f(r'P(Y=1\mid do(T=1))-P(Y=1\mid do(T=0))') + '.',
         f(r'P(y\mid do(1)) = 0{,}6\cdot0{,}3+0{,}4\cdot0{,}7=0{,}46') + '; ' + f(r'P(y\mid do(0))=0{,}6\cdot0{,}2+0{,}4\cdot0{,}5=0{,}32') + '. Efecto: 0,14. Se usa ' + f('P(z)') + ' de toda la población, no ' + f(r'P(z\mid t)') + '.'),
        ('Un estudio con pacientes hospitalizados encuentra que fumar "protege" contra cierta enfermedad respiratoria. Explica con un DAG cómo puede deberse a selección.',
         'Fumar → hospitalización ← enfermedad. Al estudiar solo hospitalizados se condiciona en un colisionador: entre hospitalizados, quien no fuma necesita otra razón para estar ahí (por ejemplo, la enfermedad), lo que induce una asociación negativa entre fumar y la enfermedad aunque en la población no exista o sea positiva.'),
    ]),
    check([
        ('¿Cuándo un colisionador bloquea un camino?', 'Cuando ni él ni sus descendientes están en el conjunto condicionante.'),
        ('¿Qué dos condiciones pide la puerta trasera?', 'Que ninguna variable ajustada descienda del tratamiento y que se bloqueen todos los caminos que entran al tratamiento.'),
        ('¿Por qué seleccionar la muestra puede sesgar?', 'Porque seleccionar por una consecuencia común de dos variables es condicionar en un colisionador.'),
    ]),
])

# ============================================================ 3 Regresión vs matching
c3 = Lec('matching', 'Ajuste por regresión frente a matching: Mahalanobis y puntaje de propensión', 'Imputar resultados potenciales, emparejar vecinos, el teorema del puntaje de propensión, calibres y balance', 'Intermedio', [
    ideas('Bajo <b>ignorabilidad</b> (' + f(r'Y(t)\perp T\mid X') + ') y <b>soporte común</b> (' + f(r'0<e(X)<1') + '), el efecto se identifica comparando personas con el mismo ' + f('X') + '. Regresión y matching son dos maneras de hacer esa comparación.',
          'La regresión <b>imputa</b> el resultado potencial que falta con un modelo; si los grupos no se traslapan, el modelo extrapola.',
          'El matching busca para cada tratado el control más parecido (con la distancia de Mahalanobis o con el puntaje de propensión) y estima el <b>ATT</b> sin suponer una forma para el resultado.'),
    formula('Imputación por regresión (g-computación)', r'\hat\mu_t(x) = \hat{\mathbb E}[Y\mid T=t,X=x],\qquad \widehat{\mathrm{ATE}}=\frac1n\sum_i\big[\hat\mu_1(X_i)-\hat\mu_0(X_i)\big],\qquad \widehat{\mathrm{ATT}}=\frac1{n_1}\sum_{i:T_i=1}\big[Y_i-\hat\mu_0(X_i)\big]',
            'Con un modelo lineal que tiene el mismo coeficiente de ' + f('X') + ' en los dos grupos (' + f(r'Y\sim T+X') + '), ATE y ATT estimados coinciden. Ajustar un modelo por grupo (o con interacciones) deja que difieran.')
    + formula('Matching con el vecino más cercano y la distancia de Mahalanobis', r'd(x,x^{\prime}) = \sqrt{(x-x^{\prime})^\top S^{-1}(x-x^{\prime})},\qquad \widehat{\mathrm{ATT}} = \frac1{n_1}\sum_{i:T_i=1}\big(Y_i - Y_{j(i)}\big),\quad j(i)=\arg\min_{j:T_j=0}d(X_i,X_j)',
              f('S') + ' es la covarianza de las covariables: Mahalanobis estandariza las escalas (un punto de puntaje y un punto de motivación no valen lo mismo) y descuenta las correlaciones. Con reemplazo, un control puede servir a varios tratados.')
    + deriv('Teorema del puntaje de propensión (Rosenbaum y Rubin, 1983)', '<p>Sea ' + f(r'e(X)=P(T=1\mid X)') + '. Si ' + f(r'Y(t)\perp T\mid X') + ', entonces ' + f(r'Y(t)\perp T\mid e(X)') + '. Basta mostrar que ' + f(r'P(T=1\mid Y(t),e(X))') + ' no depende de ' + f('Y(t)') + ':</p>'
        + F(r'P\big(T=1\mid Y(t),e(X)\big) = \mathbb E\big[P(T=1\mid Y(t),X)\,\big|\,Y(t),e(X)\big] = \mathbb E\big[e(X)\mid Y(t),e(X)\big] = e(X).')
        + '<p>La primera igualdad es la ley de esperanzas iteradas (' + f('X') + ' contiene a ' + f('e(X)') + '); la segunda usa la ignorabilidad. Así, una sola variable resume todo ' + f('X') + ' para el propósito de balancear: emparejar en ' + f('e(X)') + ' en vez de en muchas dimensiones.</p>')
    + receta('Matching en la práctica', ['Estima ' + f('e(X)') + ' (logística u otro clasificador) y mira su distribución en ambos grupos: soporte común.', 'Empareja en el logit de ' + f('e(X)') + ' con un <b>calibre</b> (un máximo de distancia; una regla común es 0,2 desviaciones del logit) y descarta tratados sin pareja.',
                                    'Revisa el <b>balance</b> después: diferencias estandarizadas de medias bajo 0,1 en todas las covariables. Si no, cambia el modelo de propensión: el objetivo es balance, no predecir bien ' + f('T') + '.', 'Estima el efecto en la muestra emparejada y di a quién representa (los tratados con pareja).'])
    + ojo('El matching por vecino más cercano tiene un sesgo que no desaparece rápido cuando hay varias covariables continuas (Abadie e Imbens, 2006): las parejas no son idénticas. Se corrige ajustando por la diferencia de ' + f('X') + ' con una regresión (matching con corrección de sesgo). Y ningún método arregla un confusor no medido.'),
    demo("t = pd.read_csv('tutorias.csv')\ncovs = ['quintil', 'puntaje_previo', 'motivacion']\nprint(t.groupby('tutoria')[covs + ['puntaje_final']].mean().round(2))",
         'Los que fueron a tutoría eran distintos antes de ir: más motivación y mejor puntaje previo.'),
    Ej('<p>Matching 1 a 1 con reemplazo y distancia de Mahalanobis en ' + c('tutorias.csv') + ' (covariables ' + c('quintil') + ', ' + c('puntaje_previo') + ', ' + c('motivacion') + '; ' + f('S') + ' es la covarianza de todas las filas). Estima el ATT. El efecto verdadero con que se simularon los datos es +20.</p>',
       TUT + "Si = np.linalg.inv(np.cov(X.T))\nXt, Xc, Yt, Yc = X[T == 1], X[T == 0], Y[T == 1], Y[T == 0]\nD = Xt[:, None, :] - Xc[None, :, :]\nd2 = np.einsum('ijk,kl,ijl->ij', D, Si, D)    # distancia² de cada tratado a cada control\nj = ...\nresultado = ...",
       TUT + "Si = np.linalg.inv(np.cov(X.T))\nXt, Xc, Yt, Yc = X[T == 1], X[T == 0], Y[T == 1], Y[T == 0]\nD = Xt[:, None, :] - Xc[None, :, :]\nd2 = np.einsum('ijk,kl,ijl->ij', D, Si, D)    # distancia² de cada tratado a cada control\nj = d2.argmin(axis=1)\nresultado = (Yt - Yc[j]).mean()",
       'j = d2.argmin(axis=1) es el índice del control más cercano a cada tratado.'),
    Ej('<p>Balance antes y después: calcula la diferencia estandarizada de medias de las tres covariables entre tratados y sus parejas, ' + f(r'(\bar x_1-\bar x_0)/\sqrt{(s_1^2+s_0^2)/2}') + '. Guarda el arreglo <b>después</b> del matching (antes eran 0,28; 0,49 y 0,77).</p>',
       TUT + "Si = np.linalg.inv(np.cov(X.T))\nXt, Xc = X[T == 1], X[T == 0]\nD = Xt[:, None, :] - Xc[None, :, :]\nj = np.einsum('ijk,kl,ijl->ij', D, Si, D).argmin(axis=1)\ndef dem(a, b):\n    return ...\nresultado = dem(Xt, Xc[j])",
       TUT + "Si = np.linalg.inv(np.cov(X.T))\nXt, Xc = X[T == 1], X[T == 0]\nD = Xt[:, None, :] - Xc[None, :, :]\nj = np.einsum('ijk,kl,ijl->ij', D, Si, D).argmin(axis=1)\ndef dem(a, b):\n    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)\nresultado = dem(Xt, Xc[j])",
       'Todo por columnas (axis=0) y var con ddof=1.', orden=True, rt=0.01),
    Ej('<p>Matching en el logit del puntaje de propensión (logística con ' + c('max_iter=1000') + '), vecino más cercano con reemplazo y calibre de 0,2 desviaciones estándar del logit. Guarda ' + c('[ATT entre los tratados con pareja, fracción de tratados con pareja]') + '.</p>',
       TUT + "from sklearn.linear_model import LogisticRegression\nps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]\nlg = np.log(ps / (1 - ps))\ncal = 0.2 * lg.std()\nlt, lc = lg[T == 1], lg[T == 0]\ndist = np.abs(lt[:, None] - lc[None, :])\nj = dist.argmin(axis=1)\nok = ...\natt = ...\nresultado = [att, ok.mean()]",
       TUT + "from sklearn.linear_model import LogisticRegression\nps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]\nlg = np.log(ps / (1 - ps))\ncal = 0.2 * lg.std()\nlt, lc = lg[T == 1], lg[T == 0]\ndist = np.abs(lt[:, None] - lc[None, :])\nj = dist.argmin(axis=1)\nok = dist[np.arange(len(lt)), j] <= cal\natt = (Y[T == 1][ok] - Y[T == 0][j[ok]]).mean()\nresultado = [att, ok.mean()]",
       'ok: la distancia de cada tratado a su pareja, dist[np.arange(len(lt)), j], no supera el calibre.', orden=True, rt=0.01, pkgs='scikit-learn'),
    Ej('<p>Imputación por regresión con un modelo lineal <b>por grupo</b> (intercepto + las tres covariables, ajustado solo con tratados y solo con controles). Guarda ' + c('[ATE, ATT]') + '.</p>',
       TUT + "Z = np.column_stack([np.ones(len(t)), X])\nb1 = np.linalg.lstsq(Z[T == 1], Y[T == 1], rcond=None)[0]\nb0 = ...\nm1, m0 = Z @ b1, Z @ b0\nresultado = ...",
       TUT + "Z = np.column_stack([np.ones(len(t)), X])\nb1 = np.linalg.lstsq(Z[T == 1], Y[T == 1], rcond=None)[0]\nb0 = np.linalg.lstsq(Z[T == 0], Y[T == 0], rcond=None)[0]\nm1, m0 = Z @ b1, Z @ b0\nresultado = [(m1 - m0).mean(), (m1 - m0)[T == 1].mean()]",
       'ATE promedia m1 − m0 en todos; ATT solo en los tratados.', orden=True),
    '<p>Los cuatro estimadores quedan entre 18,8 y 21,5, cerca de +20 y muy lejos de la diferencia ingenua (55): aquí los confusores importantes están medidos. Las diferencias entre ellos son de método y de ruido.</p>',
    propuestos([
        ('Dos covariables con varianzas 100 y 1 y correlación cero. Un tratado está en ' + f('(50, 0)') + '; los controles candidatos están en ' + f('(55, 0)') + ' y ' + f('(50, 3)') + '. ¿Cuál es más cercano con distancia euclidiana y cuál con Mahalanobis?',
         'Euclidiana: 5 y 3, gana ' + f('(50,3)') + '. Mahalanobis: ' + f(r'\sqrt{25/100}=0{,}5') + ' y ' + f(r'\sqrt{9/1}=3') + ', gana ' + f('(55,0)') + ': 5 puntos en una variable que varía mucho es menos que 3 en una que casi no varía.'),
        ('Muestra que si ' + f('Y=\\alpha+\\tau T+\\beta X+\\varepsilon') + ' es el modelo verdadero (efecto constante, lineal), la regresión sin interacciones es insesgada aunque los grupos difieran en ' + f('X') + '. ¿Qué pasa si el verdadero es ' + f(r'\beta X^2') + ' y los grupos no se traslapan?',
         'Con el modelo correcto, MCO es insesgado condicional en ' + f('X,T') + ' (exogeneidad). Si el verdadero es cuadrático y se ajusta una recta, el término omitido ' + f(r'\beta X^2') + ' se correlaciona con ' + f('T') + ' cuando las distribuciones de ' + f('X') + ' difieren: sesgo, y peor cuanto menos se traslapan, porque la recta extrapola donde no hay datos de un grupo.'),
        ('¿Por qué el puntaje de propensión se elige para lograr balance y no para maximizar el AUC prediciendo ' + f('T') + '?',
         'Porque su papel es hacer comparables los grupos. Un modelo que predice ' + f('T') + ' casi perfecto (por ejemplo, usando un instrumento o una variable que causa ' + f('T') + ' pero no ' + f('Y') + ') empuja las propensiones a 0 o 1, destruye el soporte común, aumenta la varianza y puede amplificar sesgos, sin mejorar el balance de los confusores.'),
    ]),
    check([
        ('¿Qué efecto estima el matching de tratados con controles?', 'El ATT: el efecto promedio en los tratados que encuentran pareja.'),
        ('¿Por qué Mahalanobis y no euclidiana?', 'Porque estandariza las escalas y considera la correlación entre covariables.'),
        ('¿Qué revisas después de emparejar?', 'El balance de las covariables (diferencias estandarizadas bajo 0,1) y cuántos tratados quedaron sin pareja.'),
    ]),
])

# ============================================================ 4 AIPW
DR = """from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0)
n = 10_000
x = rng.normal(size=n)
T = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)     # propensión verdadera: logística en x
Y = 2 * T + 2 * np.exp(x) + rng.normal(size=n)              # efecto verdadero: 2
def aipw(m1, m0, ps):
    return np.mean(m1 - m0 + T * (Y - m1) / ps - (1 - T) * (Y - m0) / (1 - ps))
"""
c4 = Lec('aipw', 'Doble robustez: el estimador AIPW', 'Combinar un modelo de resultado y uno de propensión, por qué basta que uno esté bien, su error estándar y el ajuste cruzado', 'Avanzado', [
    ideas('IPW depende de que la propensión esté bien; la imputación por regresión, de que el modelo del resultado esté bien. <b>AIPW</b> combina ambos y es consistente si <b>cualquiera de los dos</b> es correcto.',
          'Se escribe como la imputación por regresión más una corrección con los residuos ponderados por el inverso de la propensión.',
          'Su varianza se estima con la varianza de los términos individuales (la función de influencia), y con modelos flexibles (bosques, boosting) se usa <b>ajuste cruzado</b>.'),
    formula('Estimador aumentado ponderado por el inverso de la propensión (Robins, Rotnitzky y Zhao, 1994)', r'\hat\tau_{\mathrm{AIPW}} = \frac1n\sum_{i=1}^n\underbrace{\Big[\hat\mu_1(X_i)-\hat\mu_0(X_i) + \frac{T_i\big(Y_i-\hat\mu_1(X_i)\big)}{\hat e(X_i)} - \frac{(1-T_i)\big(Y_i-\hat\mu_0(X_i)\big)}{1-\hat e(X_i)}\Big]}_{\hat\psi_i}')
    + deriv('Por qué es doblemente robusto', '<p>Mira el término de los tratados, ' + f(r'\mu_1(X) + T(Y-\mu_1(X))/e(X)') + ', con modelos cualquiera ' + f(r'\mu_1,e') + ' y los verdaderos ' + f(r'\mu_1^*,e^*') + '. Condicionando en ' + f('X') + ' y usando ignorabilidad (' + f(r'\mathbb E[TY\mid X] = e^*(X)\mu_1^*(X)') + '):</p>'
        + F(r'\mathbb E\Big[\mu_1 + \frac{T(Y-\mu_1)}{e}\,\Big|\,X\Big] = \mu_1 + \frac{e^*}{e}\big(\mu_1^*-\mu_1\big) = \mu_1^* + \Big(\frac{e^*}{e}-1\Big)\big(\mu_1^*-\mu_1\big).')
        + '<p>El error es un <b>producto</b> de dos errores: si ' + f(r'\mu_1=\mu_1^*') + ' (resultado bien), se anula; si ' + f(r'e=e^*') + ' (propensión bien), también. Promediando sobre ' + f('X') + ' se obtiene ' + f(r'\mathbb E[Y(1)]') + '. Lo mismo para el término de controles.</p>'
        + '<p>Que el sesgo sea un producto tiene una segunda consecuencia: si ambos modelos convergen a su verdad aunque sea lento (más lento que ' + f(r'1/\sqrt n') + ', como los de aprendizaje de máquinas), el producto puede ser despreciable y ' + f(r'\hat\tau') + ' sigue siendo ' + f(r'\sqrt n') + '-consistente y normal. Es la base del <b>aprendizaje automático doble</b> (Chernozhukov et al., 2018).</p>')
    + formula('Error estándar por la función de influencia', r'\widehat{\mathrm{ee}}(\hat\tau_{\mathrm{AIPW}}) = \sqrt{\frac{1}{n(n-1)}\sum_i\big(\hat\psi_i-\hat\tau\big)^2}',
              'Cuando ambos modelos son correctos, AIPW alcanza la varianza más baja posible entre los estimadores regulares bajo ignorabilidad (Hahn, 1998).')
    + receta('Ajuste cruzado (cross-fitting)', ['Divide los datos en ' + f('K') + ' partes.', 'Para cada parte, ajusta ' + f(r'\hat\mu_0,\hat\mu_1,\hat e') + ' con las otras ' + f('K-1') + ' y calcula ' + f(r'\hat\psi_i') + ' en la parte que quedó fuera.', 'Promedia todos los ' + f(r'\hat\psi_i') + '. Así ningún dato se usa para ajustar el modelo que lo evalúa, lo que evita el sobreajuste con modelos flexibles.'])
    + ojo('Doble robustez no es triple: si los dos modelos están mal, AIPW puede ser tan malo como cualquiera (o peor, si hay propensiones cercanas a 0 o 1 que inflan los residuos). Y nada de esto protege contra un confusor no medido. Recorta o revisa propensiones extremas y repórtalo.'),
    demo("from sklearn.linear_model import LogisticRegression\nt = pd.read_csv('tutorias.csv')\nX = t[['quintil', 'puntaje_previo', 'motivacion']].to_numpy(float)\nT, Y = t['tutoria'].to_numpy(), t['puntaje_final'].to_numpy(float)\nps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]\nprint('propensión: mínimo', ps.min().round(3), ' máximo', ps.max().round(3))\nprint('IPW:', round(np.mean(T * Y / ps - (1 - T) * Y / (1 - ps)), 2))",
         'Antes de combinar modelos, mira el rango de las propensiones: valores cerca de 0 o 1 inflan los pesos.', pkgs='scikit-learn'),
    Ej('<p>AIPW en ' + c('tutorias.csv') + ' con modelos lineales del resultado por grupo y propensión logística (' + c('max_iter=1000') + '). Guarda ' + c('[tau, ee]') + ' con el error estándar de la función de influencia.</p>',
       TUT + "from sklearn.linear_model import LogisticRegression\nZ = np.column_stack([np.ones(len(t)), X])\nm1 = Z @ np.linalg.lstsq(Z[T == 1], Y[T == 1], rcond=None)[0]\nm0 = Z @ np.linalg.lstsq(Z[T == 0], Y[T == 0], rcond=None)[0]\nps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]\npsi = ...\ntau = psi.mean()\nee = ...\nresultado = [tau, ee]",
       TUT + "from sklearn.linear_model import LogisticRegression\nZ = np.column_stack([np.ones(len(t)), X])\nm1 = Z @ np.linalg.lstsq(Z[T == 1], Y[T == 1], rcond=None)[0]\nm0 = Z @ np.linalg.lstsq(Z[T == 0], Y[T == 0], rcond=None)[0]\nps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]\npsi = m1 - m0 + T * (Y - m1) / ps - (1 - T) * (Y - m0) / (1 - ps)\ntau = psi.mean()\nee = psi.std(ddof=1) / np.sqrt(len(psi))\nresultado = [tau, ee]",
       'psi = m1 − m0 + T(Y − m1)/ps − (1 − T)(Y − m0)/(1 − ps); ee = desviación de psi / √n.', orden=True, rt=0.005, pkgs='scikit-learn'),
    Ej('<p>Comprueba la doble robustez en la simulación de la celda (efecto verdadero 2; el resultado depende de ' + f('e^x') + '). Los modelos "buenos" son: resultado lineal en ' + f('e^x') + ' por grupo y propensión logística en ' + f('x') + '. Los "malos" ignoran ' + f('x') + ': resultado igual a la media de cada grupo y propensión constante. '
       'Guarda ' + c('[ingenua, aipw(resultado malo, propensión buena), aipw(resultado bueno, propensión mala), aipw(ambos malos)]') + '.</p>',
       DR + """Zb = np.column_stack([np.ones(n), np.exp(x)])
m1_b = Zb @ np.linalg.lstsq(Zb[T == 1], Y[T == 1], rcond=None)[0]
m0_b = Zb @ np.linalg.lstsq(Zb[T == 0], Y[T == 0], rcond=None)[0]
m1_m, m0_m = np.full(n, Y[T == 1].mean()), np.full(n, Y[T == 0].mean())
ps_b = LogisticRegression(C=1e6, max_iter=1000).fit(x[:, None], T).predict_proba(x[:, None])[:, 1]
ps_m = np.full(n, T.mean())
ingenua = Y[T == 1].mean() - Y[T == 0].mean()
resultado = [ingenua, ...]""",
       DR + """Zb = np.column_stack([np.ones(n), np.exp(x)])
m1_b = Zb @ np.linalg.lstsq(Zb[T == 1], Y[T == 1], rcond=None)[0]
m0_b = Zb @ np.linalg.lstsq(Zb[T == 0], Y[T == 0], rcond=None)[0]
m1_m, m0_m = np.full(n, Y[T == 1].mean()), np.full(n, Y[T == 0].mean())
ps_b = LogisticRegression(C=1e6, max_iter=1000).fit(x[:, None], T).predict_proba(x[:, None])[:, 1]
ps_m = np.full(n, T.mean())
ingenua = Y[T == 1].mean() - Y[T == 0].mean()
resultado = [ingenua, aipw(m1_m, m0_m, ps_b), aipw(m1_b, m0_b, ps_m), aipw(m1_m, m0_m, ps_m)]""",
       'Llama aipw(m1, m0, ps) con cada combinación, en ese orden.', orden=True, rt=0.01, pkgs='scikit-learn'),
    '<p>Con un solo modelo bueno, AIPW queda cerca de 2; con los dos malos vuelve a la diferencia ingenua (más del doble del efecto).</p>',
    propuestos([
        ('Muestra que si ' + f(r'\hat e(X)') + ' es constante igual a ' + f(r'\bar T') + ' y ' + f(r'\hat\mu_t') + ' es la media del grupo ' + f('t') + ', AIPW es exactamente la diferencia de medias.',
         'Con ' + f(r'\hat\mu_1=\bar Y_1') + ', ' + f(r'\sum_iT_i(Y_i-\bar Y_1)=0') + ', y lo mismo para controles. Los términos de corrección suman cero y queda ' + f(r'\bar Y_1-\bar Y_0') + '.'),
        ('Escribe AIPW como IPW más una corrección. ¿Qué agrega el modelo de resultado cuando la propensión es correcta?',
         f(r'\hat\tau_{\mathrm{AIPW}} = \hat\tau_{\mathrm{IPW}} - \frac1n\sum_i\Big[\frac{T_i-\hat e_i}{\hat e_i}\hat\mu_1(X_i) + \frac{T_i-\hat e_i}{1-\hat e_i}\hat\mu_0(X_i)\Big]') + '. Si ' + f('e') + ' es correcta la corrección tiene media cero (pues ' + f(r'\mathbb E[T-e\mid X]=0') + '), pero está correlacionada con el ruido de IPW y lo cancela en parte: reduce la varianza.'),
        ('¿Por qué el ajuste cruzado es importante si ' + f(r'\hat\mu') + ' es un bosque aleatorio profundo?',
         'Un bosque profundo puede casi memorizar ' + f('Y_i') + ' en el entrenamiento, haciendo ' + f(r'Y_i-\hat\mu_1(X_i)\approx0') + ' en los mismos datos: la corrección desaparece y el estimador hereda el sesgo de sobreajuste. Evaluando en datos que el modelo no vio, los residuos son honestos.'),
    ]),
    check([
        ('¿Qué significa doble robustez?', 'Que el estimador es consistente si el modelo de resultado o el de propensión es correcto.'),
        ('¿Por qué el error de AIPW es un producto?', 'Porque el sesgo es (error de la propensión) × (error del resultado), y se anula si cualquiera es cero.'),
        ('¿Para qué sirve el ajuste cruzado?', 'Para que cada dato se evalúe con modelos ajustados sin él, evitando el sesgo por sobreajuste.'),
    ]),
])

# ============================================================ 5 IV a fondo
DU = "d = pd.read_csv('distancia_u.csv')\nn = len(d)\ny = d['log_ingreso'].to_numpy(float)\nD = d['estudia'].to_numpy(float)\n"
c5 = Lec('iv-2sls', 'Variables instrumentales a fondo: Wald, MC2E y instrumentos débiles', 'El estimador de Wald y el de mínimos cuadrados en dos etapas derivados, sus errores estándar correctos y qué pasa con un instrumento débil', 'Avanzado', [
    ideas('Si ' + f('Z') + ' mueve el tratamiento ' + f('D') + ' y no tiene otra relación con ' + f('Y') + ', el efecto es el cociente entre cómo ' + f('Z') + ' mueve a ' + f('Y') + ' (forma reducida) y cómo mueve a ' + f('D') + ' (primera etapa).',
          '<b>MC2E</b> generaliza esa idea a varios instrumentos y controles; es una proyección de ' + f('D') + ' sobre los instrumentos seguida de una regresión.',
          'Con un instrumento <b>débil</b> (primera etapa chica), MC2E se sesga hacia MCO y sus intervalos mienten. Regla práctica: F de la primera etapa mayor que 10, y hoy se recomiendan umbrales más exigentes o intervalos robustos.'),
    formula('Modelo e identificación', r'Y = \alpha+\beta D+u,\qquad \mathrm{Cov}(Z,u)=0\ (\text{exclusión e independencia}),\quad \mathrm{Cov}(Z,D)\ne0\ (\text{relevancia})\ \ \Rightarrow\ \ \beta=\frac{\mathrm{Cov}(Z,Y)}{\mathrm{Cov}(Z,D)}')
    + deriv('Derivación del estimador de Wald', '<p>Tomando covarianza con ' + f('Z') + ' a ambos lados de ' + f(r'Y=\alpha+\beta D+u') + ': ' + f(r'\mathrm{Cov}(Z,Y)=\beta\,\mathrm{Cov}(Z,D)+\mathrm{Cov}(Z,u)=\beta\,\mathrm{Cov}(Z,D)') + '. Si ' + f('Z') + ' es binario con ' + f(r'p=P(Z=1)') + ', para cualquier ' + f('W') + ':</p>'
        + F(r'\mathrm{Cov}(Z,W) = p(1-p)\big(\mathbb E[W\mid Z=1]-\mathbb E[W\mid Z=0]\big)\ \Rightarrow\ \beta=\frac{\mathbb E[Y\mid Z=1]-\mathbb E[Y\mid Z=0]}{\mathbb E[D\mid Z=1]-\mathbb E[D\mid Z=0]}.')
        + '<p>Es el <b>estimador de Wald</b> (1940): forma reducida dividida por primera etapa. Si la distancia baja el ingreso solo porque baja la probabilidad de estudiar, dividir por cuánto baja esa probabilidad "reescala" el efecto a una persona que pasa de no estudiar a estudiar.</p>')
    + formula('Mínimos cuadrados en dos etapas', r'\hat\beta_{\mathrm{MC2E}} = \big(X^\top P_ZX\big)^{-1}X^\top P_Z\,y,\qquad P_Z = Z(Z^\top Z)^{-1}Z^\top',
              f('X') + ' tiene el intercepto, los controles y ' + f('D') + '; ' + f('Z') + ' tiene el intercepto, los mismos controles y los instrumentos. Se necesitan al menos tantos instrumentos como variables endógenas.')
    + deriv('Por qué se llama "en dos etapas" y el error que no hay que cometer', '<p>Como ' + f(r'P_Z') + ' es simétrica e idempotente, con ' + f(r'\hat X=P_ZX') + ' (los valores ajustados de regresionar cada columna de ' + f('X') + ' en ' + f('Z') + '):</p>'
        + F(r'\big(X^\top P_ZX\big)^{-1}X^\top P_Zy = \big(\hat X^\top\hat X\big)^{-1}\hat X^\top y,')
        + '<p>que es MCO de ' + f('y') + ' sobre ' + f(r'\hat X') + ': la segunda etapa. El coeficiente sale bien, pero los residuos de esa regresión, ' + f(r'y-\hat X\hat\beta') + ', <b>no</b> son los del modelo. Los correctos son ' + f(r'\hat u = y-X\hat\beta') + ' (con el ' + f('D') + ' real), y la varianza es</p>'
        + F(r'\widehat{\mathrm{Var}}(\hat\beta) = \hat\sigma^2\big(\hat X^\top\hat X\big)^{-1},\qquad \hat\sigma^2=\frac{\hat u^\top\hat u}{n-k}\quad(\text{o su versión robusta}).')
        + '<p>Hacer las dos etapas "a mano" con un programa de regresión da errores estándar equivocados.</p>')
    + '<h3>Instrumentos débiles</h3><p>Con un instrumento débil, el pequeño componente de ' + f('D') + ' que explica ' + f('Z') + ' en la muestra se parece mucho a ruido correlacionado con ' + f('u') + ', y MC2E se acerca a MCO. Staiger y Stock (1997) y Stock y Yogo (2005) mostraron que el sesgo relativo de MC2E respecto del de MCO es del orden de ' + f('1/F') + ', con ' + f('F') + ' el estadístico de la primera etapa: de ahí la regla ' + f('F>10') + '. '
      'Lee, McCrary, Moreira y Porter (2022) mostraron que, para que el intervalo t usual tenga 95 % de cobertura real, hace falta ' + f('F') + ' cercano a 104; alternativas son el intervalo de Anderson–Rubin, válido con cualquier fuerza del instrumento. Con un solo instrumento, MC2E ni siquiera tiene media finita: por eso se mira su mediana.</p>'
    + ojo('La relevancia se comprueba con datos (primera etapa). La exclusión y la independencia no: se argumentan con conocimiento del problema. Que la distancia a la universidad no afecte el ingreso por otro camino es discutible, porque vivir cerca de una universidad suele significar vivir en una ciudad grande, con mejores salarios. Un instrumento "un poco" inválido y débil puede dar un sesgo mayor que MCO.'),
    demo("d = pd.read_csv('distancia_u.csv')\nd['tramo'] = pd.cut(d['distancia_km'], [-1, 5, 15, 40, 400])\nprint(d.groupby('tramo', observed=True)[['estudia', 'log_ingreso']].mean().round(3))",
         'Más lejos, menos estudian y menos ganan: la forma reducida y la primera etapa a simple vista.'),
    Ej('<p>Wald con un instrumento binario: ' + c('cerca = distancia_km <= 10') + '. Guarda ' + c('[primera_etapa, forma_reducida, wald]') + '. El efecto con que se simularon los datos es 0,30.</p>',
       DU + "z = (d['distancia_km'] <= 10).to_numpy()\nprimera = ...\nreducida = ...\nresultado = [primera, reducida, reducida / primera]",
       DU + "z = (d['distancia_km'] <= 10).to_numpy()\nprimera = D[z].mean() - D[~z].mean()\nreducida = y[z].mean() - y[~z].mean()\nresultado = [primera, reducida, reducida / primera]",
       'Diferencias de medias de D y de y entre z verdadero y falso.', orden=True),
    Ej('<p>MC2E con matrices usando como instrumentos ' + f('[1,\\ \\text{distancia},\\ \\text{distancia}^2]') + ' (sobreidentificado). Calcula ' + f(r'\hat\beta') + ', el error estándar <b>correcto</b> (residuos con el ' + f('D') + ' real) y el <b>ingenuo</b> (residuos de la segunda etapa con ' + f(r'\hat X') + '). Guarda ' + c('[beta_estudia, ee_correcto, ee_ingenuo]') + '.</p>',
       DU + "km = d['distancia_km'].to_numpy(float)\nZ = np.column_stack([np.ones(n), km, km ** 2])\nX = np.column_stack([np.ones(n), D])\nXh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)       # P_Z X\nbeta = np.linalg.solve(Xh.T @ X, Xh.T @ y)\nu = ...\nu_ing = ...\nV = (u @ u / (n - 2)) * np.linalg.inv(Xh.T @ Xh)\nV_ing = (u_ing @ u_ing / (n - 2)) * np.linalg.inv(Xh.T @ Xh)\nresultado = [beta[1], np.sqrt(V[1, 1]), np.sqrt(V_ing[1, 1])]",
       DU + "km = d['distancia_km'].to_numpy(float)\nZ = np.column_stack([np.ones(n), km, km ** 2])\nX = np.column_stack([np.ones(n), D])\nXh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)       # P_Z X\nbeta = np.linalg.solve(Xh.T @ X, Xh.T @ y)\nu = y - X @ beta\nu_ing = y - Xh @ beta\nV = (u @ u / (n - 2)) * np.linalg.inv(Xh.T @ Xh)\nV_ing = (u_ing @ u_ing / (n - 2)) * np.linalg.inv(Xh.T @ Xh)\nresultado = [beta[1], np.sqrt(V[1, 1]), np.sqrt(V_ing[1, 1])]",
       'u usa X (con D real); u_ing usa Xh.', orden=True),
    '<p>El instrumento es fuerte aquí (F de la primera etapa sobre 600) y el coeficiente queda cerca de 0,34. El error estándar ingenuo es más de 10 % mayor que el correcto en este caso; puede equivocarse en cualquier dirección.</p>',
    Ej('<p>Instrumento débil en una simulación con efecto verdadero 1 y ' + f(r'\mathrm{Cov}(u,v)=0{,}8') + ' (MCO sesgado hacia arriba). Repite 1.000 veces (' + c('rng = np.random.default_rng(1)') + ', ' + f('n=500') + ') con primera etapa ' + f(r'\pi=0{,}05') + ' y luego, con un ' + c('rng') + ' nuevo de la misma semilla, con ' + f(r'\pi=0{,}5') + '. '
       'Guarda ' + c('[mediana_debil, mediana_fuerte, F_medio_debil]') + '.</p>',
       """def simular(pi, reps=1000, n=500, semilla=1):
    rng = np.random.default_rng(semilla)
    betas, Fs = [], []
    for _ in range(reps):
        z = rng.normal(size=n)
        u = rng.normal(size=n)
        v = 0.8 * u + 0.6 * rng.normal(size=n)
        d = pi * z + v
        y = 1.0 * d + u
        betas.append(...)                      # Wald: Cov(z, y) / Cov(z, d)
        g = np.cov(z, d)[0, 1] / z.var(ddof=1)
        res = d - d.mean() - g * (z - z.mean())
        ee_g = np.sqrt(res.var(ddof=2) / ((z - z.mean()) ** 2).sum())
        Fs.append((g / ee_g) ** 2)
    return np.median(betas), np.mean(Fs)
med_d, F_d = simular(0.05)
med_f, F_f = simular(0.5)
resultado = [med_d, med_f, F_d]""",
       """def simular(pi, reps=1000, n=500, semilla=1):
    rng = np.random.default_rng(semilla)
    betas, Fs = [], []
    for _ in range(reps):
        z = rng.normal(size=n)
        u = rng.normal(size=n)
        v = 0.8 * u + 0.6 * rng.normal(size=n)
        d = pi * z + v
        y = 1.0 * d + u
        betas.append(np.cov(z, y)[0, 1] / np.cov(z, d)[0, 1])                      # Wald: Cov(z, y) / Cov(z, d)
        g = np.cov(z, d)[0, 1] / z.var(ddof=1)
        res = d - d.mean() - g * (z - z.mean())
        ee_g = np.sqrt(res.var(ddof=2) / ((z - z.mean()) ** 2).sum())
        Fs.append((g / ee_g) ** 2)
    return np.median(betas), np.mean(Fs)
med_d, F_d = simular(0.05)
med_f, F_f = simular(0.5)
resultado = [med_d, med_f, F_d]""",
       'np.cov(z, y)[0, 1] / np.cov(z, d)[0, 1]', orden=True, rt=0.01),
    '<p>Con ' + f('F') + ' cercano a 2, la mediana de MC2E queda en 1,26: se movió un tercio del camino hacia el MCO sesgado (cerca de 1,8). Con el instrumento fuerte (' + f('F') + ' cercano a 125) queda en 1,00.</p>',
    propuestos([
        ('Con un instrumento binario, ' + f(r'\mathbb E[Y\mid Z=1]-\mathbb E[Y\mid Z=0]=0{,}06') + ' y ' + f(r'\mathbb E[D\mid Z=1]-\mathbb E[D\mid Z=0]=0{,}15') + '. ¿Cuál es el efecto estimado? Si la primera etapa fuera 0,015, ¿qué cambiaría en la interpretación y en la precisión?',
         'Wald: ' + f('0{,}06/0{,}15=0{,}4') + '. Con 0,015 la misma forma reducida daría 4,0: dividir por un número chico amplifica cualquier sesgo o ruido de la forma reducida (diez veces), y el instrumento sería débil.'),
        ('Muestra que con un solo instrumento y un solo regresor endógeno (más intercepto), MC2E es igual a Wald/' + f(r'\mathrm{Cov}(Z,Y)/\mathrm{Cov}(Z,D)') + '.',
         'La primera etapa da ' + f(r'\hat D = a+gZ') + ' con ' + f(r'g=\mathrm{Cov}(Z,D)/\mathrm{Var}(Z)') + '. La segunda: ' + f(r'\hat\beta=\mathrm{Cov}(\hat D,Y)/\mathrm{Var}(\hat D) = \frac{g\,\mathrm{Cov}(Z,Y)}{g^2\mathrm{Var}(Z)} = \frac{\mathrm{Cov}(Z,Y)}{\mathrm{Cov}(Z,D)}') + '.'),
        ('Supón que la distancia afecta el ingreso también directamente: ' + f(r'Y=\alpha+\beta D+\gamma Z+u') + '. ¿Cuál es el sesgo del estimador IV?',
         f(r'\frac{\mathrm{Cov}(Z,Y)}{\mathrm{Cov}(Z,D)} = \beta+\gamma\frac{\mathrm{Var}(Z)}{\mathrm{Cov}(Z,D)}') + '. El sesgo es ' + f('\\gamma') + ' dividido por la pendiente de la primera etapa: una violación chica de la exclusión se vuelve grande si el instrumento es débil.'),
    ]),
    check([
        ('¿Qué supuestos de IV se pueden comprobar con datos?', 'Solo la relevancia (la primera etapa); exclusión e independencia se argumentan.'),
        ('¿Qué residuos se usan para el error estándar de MC2E?', 'Los del modelo con el D real, y − Xβ̂, no los de la segunda etapa.'),
        ('¿Qué le pasa a MC2E con un instrumento débil?', 'Se sesga hacia MCO y sus intervalos usuales cubren menos de lo prometido.'),
    ]),
])

# ============================================================ 6 LATE y RD difusa
TIPOS = """rng = np.random.default_rng(2)
n = 20_000
tipo = rng.choice(['siempre', 'nunca', 'cumplidor'], n, p=[0.2, 0.3, 0.5])
z = rng.integers(0, 2, n)                                   # instrumento asignado al azar
d = np.where(tipo == 'siempre', 1, np.where(tipo == 'nunca', 0, z))
efecto = np.where(tipo == 'siempre', 3.0, np.where(tipo == 'nunca', 0.5, 1.0))
y0 = rng.normal(10, 1, n) + np.where(tipo == 'siempre', 2.0, 0.0)
y = y0 + d * efecto
"""
FUZZY = """rng = np.random.default_rng(1)
n = 20_000
puntaje = np.clip(rng.normal(650, 70, n).round(), 400, 900)
elegible = (puntaje >= 700).astype(int)
beca = (rng.random(n) < np.where(elegible == 1, 0.75, 0.15)).astype(int)   # no todos los elegibles la toman
notas = 4.5 + 0.004 * (puntaje - 650) + 0.30 * beca + rng.normal(0, 0.5, n)  # efecto verdadero de la beca: 0,30
x = puntaje - 700
"""
c6 = Lec('late', 'LATE, cumplidores y regresión discontinua difusa', 'Tipos de cumplimiento, monotonía, el teorema de Imbens–Angrist y la RD difusa como un instrumento local', 'Avanzado', [
    ideas('Cuando el efecto varía entre personas, el estimador de Wald no estima el ATE: estima el efecto en los <b>cumplidores</b>, quienes reciben el tratamiento porque el instrumento los empuja (el <b>LATE</b>).',
          'Para eso hace falta <b>monotonía</b>: nadie hace lo contrario de lo que el instrumento empuja (no hay desafiantes).',
          'La <b>regresión discontinua difusa</b> es exactamente esto en el corte: el salto en el resultado dividido por el salto en la probabilidad de tratamiento.'),
    '<h3>Cuatro tipos de personas</h3><p>Con instrumento y tratamiento binarios, cada persona tiene dos tratamientos potenciales, ' + f('D(1)') + ' y ' + f('D(0)') + ' (lo que haría con ' + f('Z=1') + ' y con ' + f('Z=0') + '):</p>'
    + tabla(['tipo', f('D(0)'), f('D(1)'), 'ejemplo con "vivir cerca de una universidad"'], [
        ['siempre tratados', '1', '1', 'estudian aunque vivan lejos'], ['nunca tratados', '0', '0', 'no estudian aunque vivan cerca'],
        ['cumplidores', '0', '1', 'estudian solo si viven cerca'], ['desafiantes', '1', '0', 'estudian solo si viven lejos (se supone que no existen)']])
    + formula('Teorema LATE (Imbens y Angrist, 1994)', r'\frac{\mathbb E[Y\mid Z=1]-\mathbb E[Y\mid Z=0]}{\mathbb E[D\mid Z=1]-\mathbb E[D\mid Z=0]} = \mathbb E\big[Y(1)-Y(0)\mid D(1)>D(0)\big]',
              'Supuestos: independencia del instrumento, exclusión, relevancia y monotonía (' + f(r'D(1)\ge D(0)') + ' para todos).')
    + deriv('Derivación', '<p>Por independencia y exclusión, ' + f(r'\mathbb E[Y\mid Z=1]-\mathbb E[Y\mid Z=0] = \mathbb E[Y(D(1))-Y(D(0))]') + '. Para cada tipo:</p>'
        + F(r'Y(D(1))-Y(D(0)) = \begin{cases}0 & \text{siempre o nunca tratados (el instrumento no les cambia } D)\\ Y(1)-Y(0) & \text{cumplidores}\\ -(Y(1)-Y(0)) & \text{desafiantes}\end{cases}')
        + '<p>Sin desafiantes, la forma reducida es ' + f(r'P(\text{cumplidor})\cdot\mathbb E[Y(1)-Y(0)\mid\text{cumplidor}]') + '. La primera etapa es ' + f(r'\mathbb E[D(1)-D(0)] = P(\text{cumplidor})') + '. El cociente es el LATE.</p>'
        + '<p>Con desafiantes, la forma reducida mezclaría efectos con signo opuesto y el cociente podría no parecerse a ningún efecto.</p>')
    + '<h3>¿Quiénes son los cumplidores?</h3><p>No se puede saber quién es cumplidor, pero sí cuántos hay y cómo son en promedio. Con monotonía, ' + f(r'P(\text{siempre})=P(D=1\mid Z=0)') + ', ' + f(r'P(\text{nunca})=P(D=0\mid Z=1)') + ' y ' + f(r'P(\text{cumplidor})') + ' es la primera etapa. '
      'Además, ' + f(r'\mathbb E[Y(1)\mid\text{cumplidor}] = \frac{\mathbb E[YD\mid Z=1]-\mathbb E[YD\mid Z=0]}{\mathbb E[D\mid Z=1]-\mathbb E[D\mid Z=0]}') + ' (Abadie, 2002; Angrist y Pischke, 2009). Comparar a los cumplidores con el resto ayuda a decir a quién representa el LATE.</p>'
    + formula('Regresión discontinua difusa (Hahn, Todd y van der Klaauw, 2001)', r'\tau_{\mathrm{RD}} = \frac{\lim_{x\downarrow c}\mathbb E[Y\mid X=x]-\lim_{x\uparrow c}\mathbb E[Y\mid X=x]}{\lim_{x\downarrow c}\mathbb E[D\mid X=x]-\lim_{x\uparrow c}\mathbb E[D\mid X=x]}',
              'El corte cambia la probabilidad de tratamiento sin llevarla de 0 a 1 (unos elegibles no toman la beca; algunos no elegibles reciben otra). Es un Wald local: el efecto en los cumplidores que están en el corte. Se estima con MC2E local, usando "estar sobre el corte" como instrumento y rectas a cada lado.')
    + ojo('Distintos instrumentos identifican efectos en distintos cumplidores: la distancia a la universidad y una beca por puntaje pueden dar LATE distintos y ambos ser correctos. Antes de extrapolar el LATE a una política para todos, pregunta si los cumplidores se parecen a la población a la que va la política.'),
    demo("d = pd.read_csv('distancia_u.csv')\ncerca = d['distancia_km'] <= 10\nprint('estudian viviendo cerca:', round(d.loc[cerca, 'estudia'].mean(), 3))\nprint('estudian viviendo lejos:', round(d.loc[~cerca, 'estudia'].mean(), 3))",
         'Muchos estudian aunque vivan lejos (siempre tratados) y muchos no aunque vivan cerca (nunca tratados).'),
    Ej('<p>En la simulación de la celda hay 20 % siempre tratados (efecto 3), 30 % nunca tratados (efecto 0,5) y 50 % cumplidores (efecto 1), y el instrumento se sorteó. Guarda ' + c('[wald, LATE verdadero, ATE verdadero, diferencia ingenua]') + '.</p>',
       TIPOS + "wald = ...\nresultado = [wald, efecto[tipo == 'cumplidor'].mean(), efecto.mean(), y[d == 1].mean() - y[d == 0].mean()]",
       TIPOS + "wald = (y[z == 1].mean() - y[z == 0].mean()) / (d[z == 1].mean() - d[z == 0].mean())\nresultado = [wald, efecto[tipo == 'cumplidor'].mean(), efecto.mean(), y[d == 1].mean() - y[d == 0].mean()]",
       'Forma reducida / primera etapa, con medias según z.', orden=True, rt=0.01),
    '<p>Wald queda en el LATE (1, salvo error de muestreo), no en el ATE (1,25). La diferencia ingenua mezcla el efecto grande de los siempre tratados con su ' + f('Y(0)') + ' más alto.</p>',
    Ej('<p>Caracteriza a los cumplidores sin saber quién es quién: estima ' + f(r'P(\text{siempre})') + ', ' + f(r'P(\text{nunca})') + ', ' + f(r'P(\text{cumplidor})') + ' y ' + f(r'\mathbb E[Y(1)\mid\text{cumplidor}]') + ' con las fórmulas de arriba. Guarda los cuatro números (la verdad: 0,2; 0,3; 0,5 y 11).</p>',
       TIPOS + "p_siempre = ...\np_nunca = ...\np_cumplidor = ...\ny1_c = ...\nresultado = [p_siempre, p_nunca, p_cumplidor, y1_c]",
       TIPOS + "p_siempre = d[z == 0].mean()\np_nunca = 1 - d[z == 1].mean()\np_cumplidor = d[z == 1].mean() - d[z == 0].mean()\ny1_c = ((y * d)[z == 1].mean() - (y * d)[z == 0].mean()) / p_cumplidor\nresultado = [p_siempre, p_nunca, p_cumplidor, y1_c]",
       'P(siempre) = P(D = 1 | Z = 0); P(nunca) = P(D = 0 | Z = 1); E[Y(1) | cumplidor] usa Y·D.', orden=True, rt=0.02),
    Ej('<p>RD difusa en la beca simulada de la celda (corte 700, efecto verdadero 0,30 en la nota). Con ventana ' + f('h=60') + ' y rectas a cada lado, estima el salto en ' + c('notas') + ' y el salto en ' + c('beca') + ' (coeficiente de ' + c('elegible') + ' en ' + f(r'W\sim 1+\text{elegible}+x+\text{elegible}\cdot x') + '), y su cociente. Guarda ' + c('[salto_notas, salto_beca, tau]') + '.</p>',
       FUZZY + "m = np.abs(x) <= 60\nW = np.column_stack([np.ones(m.sum()), elegible[m], x[m], elegible[m] * x[m]])\ndef salto(v):\n    return ...\nresultado = [salto(notas[m]), salto(beca[m]), salto(notas[m]) / salto(beca[m])]",
       FUZZY + "m = np.abs(x) <= 60\nW = np.column_stack([np.ones(m.sum()), elegible[m], x[m], elegible[m] * x[m]])\ndef salto(v):\n    return np.linalg.lstsq(W, v, rcond=None)[0][1]\nresultado = [salto(notas[m]), salto(beca[m]), salto(notas[m]) / salto(beca[m])]",
       'salto(v) = coeficiente 1 (elegible) de np.linalg.lstsq(W, v).', orden=True, rt=0.01),
    '<p>El salto en las notas (cerca de 0,17) subestima el efecto porque la probabilidad de recibir la beca sube solo unos 60 puntos porcentuales en el corte; dividir por ese salto da cerca de 0,28, compatible con el 0,30 verdadero (el error estándar ronda 0,03). Es el mismo número que da MC2E usando ' + c('elegible') + ' como instrumento de ' + c('beca') + ' con las mismas rectas.</p>',
    propuestos([
        ('En un sorteo de cupos para un programa, 80 % de los sorteados participa y 10 % de los no sorteados también (por otra vía). El ingreso de los sorteados es 50 mil pesos mayor. ¿Cuál es el LATE y a quién se refiere?',
         'Primera etapa 0,8 − 0,1 = 0,7; LATE ' + f(r'= 50/0{,}7\approx71') + ' mil pesos. Se refiere a quienes participan si son sorteados y no si no lo son (70 % de la población).'),
        ('Construye un ejemplo numérico con desafiantes donde el cociente de Wald dé un número fuera del rango de todos los efectos individuales.',
         'Por ejemplo, 50 % cumplidores con efecto 1 y 40 % desafiantes con efecto 2. Forma reducida: ' + f(r'0{,}5\cdot1-0{,}4\cdot2=-0{,}3') + '; primera etapa ' + f('0{,}5-0{,}4=0{,}1') + '. Wald ' + f('=-3') + ', aunque todos los efectos son positivos.'),
        ('¿Por qué en la RD difusa importa que nadie manipule su puntaje para quedar justo sobre el corte?',
         'Porque el argumento es que justo a ambos lados del corte las personas son comparables. Si quienes más se benefician pueden empujar su puntaje sobre 700, los de arriba difieren de los de abajo en algo más que la elegibilidad (independencia local falla). Se revisa con la densidad del puntaje en el corte (McCrary, 2008) y con el balance de covariables previas.'),
    ]),
    check([
        ('¿Qué estima el cociente de Wald con efectos heterogéneos?', 'El efecto promedio en los cumplidores (LATE), bajo monotonía.'),
        ('¿Cómo se estima la proporción de cumplidores?', 'Con la primera etapa: P(D = 1 | Z = 1) − P(D = 1 | Z = 0).'),
        ('¿Qué es la RD difusa en términos de IV?', 'Un estimador de Wald local en el corte, con "estar sobre el corte" como instrumento.'),
    ]),
])

# ============================================================ 7 Estudio de eventos y adopción escalonada
ESC = """rng = np.random.default_rng(3)
N, Tn = 300, 10
cohorte = np.repeat([3, 6, np.inf], 100)          # período de inicio (inf = nunca tratada)
alfa = rng.normal(0, 2, N)
lam = np.linspace(0, 3, Tn) + rng.normal(0, 0.3, Tn)
filas = []
for i in range(N):
    for s in range(Tn):
        k = s - cohorte[i]
        tau = 1.0 + 0.5 * k if k >= 0 else 0.0       # el efecto crece con el tiempo desde el inicio
        filas.append((i, s, cohorte[i], int(k >= 0), tau, alfa[i] + lam[s] + tau + rng.normal(0, 0.5)))
p = pd.DataFrame(filas, columns=['id', 't', 'cohorte', 'D', 'tau', 'y'])
"""
c7 = Lec('eventos', 'Diferencias en diferencias con efectos fijos y estudio de eventos', 'El modelo de dos vías, rezagos y adelantos, la prueba de tendencias previas y el problema de la adopción escalonada', 'Avanzado', [
    ideas('El DiD con <b>efectos fijos de unidad y de tiempo</b> (dos vías) generaliza la tabla 2×2 a muchos períodos y unidades.',
          'El <b>estudio de eventos</b> reemplaza el único coeficiente por uno para cada período relativo al inicio: muestra la dinámica del efecto y, en los períodos previos, si las tendencias eran paralelas.',
          'Si las unidades empiezan en fechas distintas y el efecto cambia en el tiempo, el coeficiente de dos vías mezcla comparaciones prohibidas (tratadas antiguas usadas como control) y puede sesgarse mucho.'),
    formula('Dos vías y estudio de eventos', r'y_{it} = \alpha_i+\lambda_t+\delta D_{it}+\varepsilon_{it}\qquad\longrightarrow\qquad y_{it}=\alpha_i+\lambda_t+\sum_{k\ne-1}\beta_k\,\mathbf 1\{t-E_i=k\}+\varepsilon_{it}',
            f('E_i') + ' es el período de inicio de la unidad ' + f('i') + ' (las nunca tratadas no tienen dummies). Se omite ' + f('k=-1') + ': cada ' + f(r'\beta_k') + ' compara con el período anterior al inicio.')
    + '<p>Los ' + f(r'\beta_k') + ' con ' + f('k<-1') + ' (adelantos) deberían ser cercanos a cero si las tendencias eran paralelas; los ' + f(r'k\ge0') + ' muestran cómo evoluciona el efecto. Un efecto que "aparece" antes del inicio sugiere anticipación o que el programa se asignó a unidades que ya venían cambiando. '
      'Que los adelantos no sean significativos no prueba tendencias paralelas: con poca potencia, una tendencia previa importante puede pasar inadvertida (Roth, 2022).</p>'
    + deriv('Qué compara el estimador de dos vías con adopción escalonada', '<p>Goodman-Bacon (2021) mostró que, con adopción escalonada, ' + f(r'\hat\delta') + ' es un promedio ponderado de todos los DiD 2×2 posibles entre grupos de inicio y períodos:</p>'
        + '<ul><li>tratadas temprano contra nunca tratadas (válido),</li><li>tratadas tarde contra nunca tratadas (válido),</li><li>tratadas temprano contra tratadas tarde, antes de que las tardías partan, con las tardías como control (válido),</li>'
          '<li>tratadas tarde contra tratadas temprano, cuando las tardías parten, con las tempranas como control: aquí las "de control" ya están tratadas, y si su efecto sigue creciendo, ese crecimiento se resta.</li></ul>'
        + '<p>Con efectos que crecen en el tiempo, la cuarta comparación sesga ' + f(r'\hat\delta') + ' hacia abajo, y algunos pesos pueden ser negativos (de Chaisemartin y D\u2019Haultfœuille, 2020). La solución es estimar efectos por grupo de inicio y período usando solo controles limpios (nunca tratadas o aún no tratadas) y luego promediarlos (Callaway y Sant\u2019Anna, 2021; Sun y Abraham, 2021).</p>')
    + receta('Un estimador limpio por grupo y período', ['Para cada grupo de inicio ' + f('g') + ' y período ' + f(r't\ge g') + ': DiD entre las unidades del grupo y las nunca tratadas, comparando ' + f('t') + ' con ' + f('g-1') + '.', 'Promedia esos efectos ' + f(r'\mathrm{ATT}(g,t)') + ' con pesos según el número de unidades tratadas en cada celda.', 'Para la dinámica, agrupa por tiempo desde el inicio ' + f('k=t-g') + '.'])
    + ojo('Los errores estándar de un DiD deben agruparse por unidad (por comuna): los errores de una misma comuna están correlacionados en el tiempo, y tratarlos como independientes produce intervalos demasiado angostos (Bertrand, Duflo y Mullainathan, 2004). Con pocas unidades, como 20 comunas, incluso eso es frágil.'),
    demo("c = pd.read_csv('programa_comunas.csv')\ntab = c.pivot_table(index='anio', columns='tratada', values='tasa_evitables', aggfunc='mean')\ntab['diferencia'] = tab[1] - tab[0]\nprint(tab.round(2))",
         'La diferencia entre tratadas y controles año a año: oscila entre −0,1 y 0,8 antes de 2021 y cae a cerca de −2 después.'),
    Ej('<p>Estudio de eventos en ' + c('programa_comunas.csv') + ' (el programa parte en 2021 en las tratadas). Arma una dummy para cada año relativo ' + f('k=') + ' año − 2021 de las tratadas, desde ' + f('-6') + ' hasta ' + f('3') + ' omitiendo ' + f('k=-1') + ', y estima con efectos fijos de comuna y de año. Guarda los 9 ' + f(r'\beta_k') + ' en orden de ' + f('k') + '.</p>',
       "c = pd.read_csv('programa_comunas.csv')\nc['k'] = np.where(c['tratada'] == 1, c['anio'] - 2021, np.nan)\nks = [k for k in range(-6, 4) if k != -1]\nEV = np.column_stack([(c['k'] == k).astype(float) for k in ks])\nFE = pd.get_dummies(c[['comuna', 'anio']].astype(str), drop_first=True, dtype=float).to_numpy()\nXm = ...\nbeta = ...\nresultado = beta",
       "c = pd.read_csv('programa_comunas.csv')\nc['k'] = np.where(c['tratada'] == 1, c['anio'] - 2021, np.nan)\nks = [k for k in range(-6, 4) if k != -1]\nEV = np.column_stack([(c['k'] == k).astype(float) for k in ks])\nFE = pd.get_dummies(c[['comuna', 'anio']].astype(str), drop_first=True, dtype=float).to_numpy()\nXm = np.column_stack([np.ones(len(c)), FE, EV])\nbeta = np.linalg.lstsq(Xm, c['tasa_evitables'].to_numpy(), rcond=None)[0][-len(ks):]\nresultado = beta",
       'Xm = intercepto + efectos fijos + dummies de evento; los β_k son los últimos len(ks) coeficientes.', orden=True),
    '<p>Los adelantos son chicos (entre −0,9 y 0) y los rezagos, de −2,8 a −3,5: un efecto claro desde 2021. Pero los adelantos no son exactamente cero y tienden a ser negativos: con 10 comunas por grupo no se puede descartar una leve tendencia previa, lo que pide prudencia con el tamaño exacto (el efecto con que se simularon los datos es −2,5).</p>',
    Ej('<p>Adopción escalonada en la simulación de la celda: 100 unidades empiezan en el período 3, 100 en el 6 y 100 nunca; el efecto es ' + f('1+0{,}5k') + ' con ' + f('k') + ' los períodos desde el inicio. Compara el estimador de dos vías con el ATT verdadero (promedio de ' + c('tau') + ' en las celdas tratadas) y con el estimador limpio de la receta. Guarda ' + c('[dos_vias, att_verdadero, limpio]') + '.</p>',
       ESC + """FE = pd.get_dummies(p[['id', 't']].astype(str), drop_first=True, dtype=float).to_numpy()
dos_vias = np.linalg.lstsq(np.column_stack([np.ones(len(p)), FE, p['D']]), p['y'], rcond=None)[0][-1]
att = ...
nunca = p[p['cohorte'] == np.inf]
efectos = []
for g in (3, 6):
    grupo = p[p['cohorte'] == g]
    for s in range(g, Tn):
        cambio_g = grupo.loc[grupo['t'] == s, 'y'].mean() - grupo.loc[grupo['t'] == g - 1, 'y'].mean()
        cambio_n = ...
        efectos.append(cambio_g - cambio_n)
resultado = [dos_vias, att, np.mean(efectos)]""",
       ESC + """FE = pd.get_dummies(p[['id', 't']].astype(str), drop_first=True, dtype=float).to_numpy()
dos_vias = np.linalg.lstsq(np.column_stack([np.ones(len(p)), FE, p['D']]), p['y'], rcond=None)[0][-1]
att = p.loc[p['D'] == 1, 'tau'].mean()
nunca = p[p['cohorte'] == np.inf]
efectos = []
for g in (3, 6):
    grupo = p[p['cohorte'] == g]
    for s in range(g, Tn):
        cambio_g = grupo.loc[grupo['t'] == s, 'y'].mean() - grupo.loc[grupo['t'] == g - 1, 'y'].mean()
        cambio_n = nunca.loc[nunca['t'] == s, 'y'].mean() - nunca.loc[nunca['t'] == g - 1, 'y'].mean()
        efectos.append(cambio_g - cambio_n)
resultado = [dos_vias, att, np.mean(efectos)]""",
       'cambio_n: lo mismo que cambio_g, con las nunca tratadas. Todas las celdas tienen 100 unidades, así que el promedio simple ya está bien ponderado.', orden=True, rt=0.01),
    '<p>El estimador de dos vías da cerca de 1,65 cuando el ATT es 2,23: subestima en un cuarto, porque usa a las unidades del período 3, cuyo efecto sigue creciendo, como control de las del período 6. El estimador limpio queda cerca del valor verdadero.</p>',
    propuestos([
        ('En un estudio de eventos, ¿por qué hay que omitir una categoría de ' + f('k') + ' (o más) cuando también hay efectos fijos de unidad y de tiempo?',
         'Porque la suma de todas las dummies de evento de una unidad tratada es 1 en todos sus períodos, que es colineal con su efecto fijo de unidad. Omitir ' + f('k=-1') + ' fija la referencia. Si no hay unidades nunca tratadas, además hay colinealidad entre ' + f('k') + ', el período y la fecha de inicio, y se debe omitir una segunda categoría.'),
        ('Dos grupos: A empieza en el período 2 y B en el 3; hay períodos 1 a 4 y ninguna unidad nunca tratada. Enumera los DiD 2×2 que usa el estimador de dos vías y marca cuál es problemático si el efecto crece con el tiempo.',
         '(i) A contra B en los períodos 1 contra 2 (B aún no tratada): válido. (ii) B contra A en los períodos 2 contra 3 y 4: A ya está tratada y su efecto crece, así que su cambio incluye efecto, y se resta del de B: problemático. Con efectos constantes, (ii) no sesga.'),
        ('Un estudio de eventos muestra adelantos cercanos a cero pero con intervalos que van de −2 a +2, y un efecto posterior de −2,5. ¿Qué concluyes sobre las tendencias paralelas?',
         'Que la prueba no tiene potencia para descartar tendencias previas del mismo tamaño que el efecto. "No significativo" no es "paralelas". Conviene un análisis de sensibilidad que pregunte cuánta violación de tendencias paralelas haría desaparecer el efecto (Rambachan y Roth, 2023).'),
    ]),
    check([
        ('¿Para qué sirven los adelantos en un estudio de eventos?', 'Para mirar si tratadas y controles ya divergían antes del programa (tendencias previas o anticipación).'),
        ('¿Cuál es la comparación problemática del estimador de dos vías con adopción escalonada?', 'Usar unidades tratadas antes como control de unidades tratadas después, cuando el efecto cambia en el tiempo.'),
        ('¿Cómo se agrupan los errores estándar en un DiD?', 'Por unidad (por ejemplo, por comuna), porque sus errores están correlacionados en el tiempo.'),
    ]),
])

# ============================================================ 8 Control sintético
SC = """from scipy.optimize import nnls
c = pd.read_csv('programa_comunas.csv')
W = c.pivot(index='anio', columns='comuna', values='tasa_evitables')
tratada = c.groupby('comuna')['tratada'].first()
donantes = tratada[tratada == 0].index.tolist()
pre = (W.index < 2021)
def sintetico(unidad, donantes):
    A = W.loc[pre, donantes].to_numpy()
    b = W.loc[pre, unidad].to_numpy()
    M = 1000.0                                         # fila extra que obliga a que los pesos sumen 1
    w, _ = nnls(np.vstack([A, M * np.ones(len(donantes))]), np.r_[b, M])
    brecha = W[unidad].to_numpy() - W[donantes].to_numpy() @ w
    return w, brecha
"""
c8 = Lec('sintetico', 'Control sintético', 'Un promedio ponderado de unidades de control como contrafactual de una sola unidad tratada, y su inferencia por placebos', 'Avanzado', [
    ideas('Cuando se trata <b>una</b> unidad (una comuna, un país), se construye un "gemelo" como un promedio ponderado de unidades no tratadas que reproduce su trayectoria antes del programa.',
          'Los pesos son no negativos y suman 1: el sintético es una interpolación, no una extrapolación, y se puede ver quién lo compone.',
          'La inferencia se hace con <b>placebos</b>: se repite el método fingiendo que cada control fue el tratado y se ve qué tan rara es la brecha de la unidad real.'),
    formula('El estimador (Abadie y Gardeazabal, 2003; Abadie, Diamond y Hainmueller, 2010)', r'\hat w = \arg\min_{w}\ \sum_{t<T_0}\Big(y_{1t}-\sum_{j\ge2}w_jy_{jt}\Big)^2\quad\text{s.a.}\ \ w_j\ge0,\ \sum_jw_j=1;\qquad \hat\tau_t = y_{1t}-\sum_j\hat w_jy_{jt},\ \ t\ge T_0',
            'En la versión original se ajustan también covariables previas con una matriz de pesos ' + f('V') + '; aquí se usa solo el resultado previo, que suele ser lo más informativo.')
    + deriv('Cuándo funciona: un modelo de factores', '<p>Supón ' + f(r'y_{jt}(0)=\delta_t+\theta_t^\top Z_j+\lambda_t^\top\mu_j+\varepsilon_{jt}') + ', con factores comunes ' + f(r'\lambda_t') + ' a los que cada unidad responde distinto (' + f(r'\mu_j') + ' no observado). '
        'Si los pesos reproducen bien la trayectoria previa durante muchos períodos, entonces aproximadamente ' + f(r'\sum_jw_j\mu_j\approx\mu_1') + ', y el sintético también responde como la tratada a los factores futuros. '
        'Es más general que DiD, que supone que todas las unidades responden igual (' + f(r'\lambda_t^\top\mu_j') + ' con ' + f(r'\mu_j') + ' constante = efectos fijos).</p>'
        + '<p>El ajuste previo es la condición. Abadie, Diamond y Hainmueller muestran que el sesgo es chico cuando el período previo es largo en relación con la variabilidad de ' + f(r'\varepsilon') + '; con pocos años previos y mucho ruido, un buen ajuste puede ser casualidad (sobreajuste).</p>')
    + receta('Inferencia por placebos en el espacio', ['Para cada unidad de control, construye su sintético con los demás controles y calcula su brecha.', 'Mide cada brecha con la razón ' + f(r'\frac{\mathrm{RMSPE}_{\text{post}}}{\mathrm{RMSPE}_{\text{pre}}}') + ' (error cuadrático medio después y antes), para no premiar a unidades mal ajustadas.',
                                                 'El valor p es la posición de la unidad tratada en el ranking: ' + f(r'\frac{1+\#\{\text{placebos con razón}\ge\text{la tratada}\}}{1+J}') + '. Con ' + f('J=10') + ' controles, el menor posible es ' + f('1/11\\approx0{,}09') + '.'])
    + '<p>En la práctica, el problema de optimización con restricciones se resuelve con programación cuadrática. Un truco simple: mínimos cuadrados no negativos (' + c('nnls') + ') con una fila extra, muy pesada, que exige ' + f(r'\sum_jw_j=1') + '.</p>'
    + ojo('Si la unidad tratada está fuera del rango de los controles (la comuna con la tasa más alta de todas), ningún promedio con pesos positivos la reproduce, y el método no sirve. Revisa siempre el ajuste previo y los pesos: un sintético con peso 1 en una sola comuna es solo una comparación con esa comuna.'),
    demo("c = pd.read_csv('programa_comunas.csv')\nW = c.pivot(index='anio', columns='comuna', values='tasa_evitables')\ncontroles = c.loc[c['tratada'] == 0, 'comuna'].unique()\nprint(pd.DataFrame({'Maipú': W['Maipú'], 'promedio de controles': W[controles].mean(axis=1)}).round(2))",
         'Antes del programa, el promedio simple de los controles queda entre 1 y 2 puntos bajo Maipú, y no de forma constante: el sintético busca pesos que lo sigan de cerca.'),
    Ej('<p>Control sintético para <b>Maipú</b> con las 10 comunas no tratadas como donantes y los años 2015–2020 como período previo. Guarda ' + c('[RMSPE previo, efecto promedio 2021–2024]') + '.</p>',
       SC + "w, brecha = sintetico('Maipú', donantes)\nprint(pd.Series(w, index=donantes).round(3))\nrmspe_pre = ...\nefecto = ...\nresultado = [rmspe_pre, efecto]",
       SC + "w, brecha = sintetico('Maipú', donantes)\nprint(pd.Series(w, index=donantes).round(3))\nrmspe_pre = np.sqrt(np.mean(brecha[pre] ** 2))\nefecto = brecha[~pre].mean()\nresultado = [rmspe_pre, efecto]",
       'brecha[pre] son los años antes de 2021; brecha[~pre], los siguientes.', orden=True, rt=0.01, pkgs='scipy'),
    '<p>El sintético mezcla sobre todo Ñuñoa, Viña del Mar y Puerto Montt y sigue a Maipú con un error previo de 0,1 por 1.000; después del programa, Maipú queda unos 2,2 por debajo de su gemelo (el efecto simulado es −2,5).</p>',
    Ej('<p>Inferencia por placebos: para cada comuna donante, construye su sintético con las otras 9 y calcula la razón ' + f(r'\mathrm{RMSPE}_{\text{post}}/\mathrm{RMSPE}_{\text{pre}}') + '. Guarda ' + c('[razón de Maipú, valor p]') + '.</p>',
       SC + "def razon(brecha):\n    return np.sqrt(np.mean(brecha[~pre] ** 2)) / np.sqrt(np.mean(brecha[pre] ** 2))\nr_maipu = razon(sintetico('Maipú', donantes)[1])\nplacebos = ...\np = ...\nresultado = [r_maipu, p]",
       SC + "def razon(brecha):\n    return np.sqrt(np.mean(brecha[~pre] ** 2)) / np.sqrt(np.mean(brecha[pre] ** 2))\nr_maipu = razon(sintetico('Maipú', donantes)[1])\nplacebos = [razon(sintetico(u, [k for k in donantes if k != u])[1]) for u in donantes]\np = (1 + sum(r >= r_maipu for r in placebos)) / (1 + len(placebos))\nresultado = [r_maipu, p]",
       'placebos: para cada u en donantes, sintetico(u, los otros donantes).', orden=True, rt=0.01, pkgs='scipy'),
    '<p>Ningún placebo tiene una brecha tan grande en relación con su ajuste previo: el valor p es el mínimo posible con 10 controles, 1/11.</p>',
    propuestos([
        ('La comuna tratada tiene tasas de 40 por 1.000 y los controles van de 20 a 35. ¿Qué pasa con el control sintético? ¿Qué alternativa tienes?',
         'Con pesos no negativos que suman 1, el sintético no puede superar 35: el ajuste previo será malo y la brecha mezclará efecto con desajuste. Alternativas: trabajar con el resultado en diferencias respecto de su promedio previo (permite un intercepto), o métodos que relajan las restricciones (control sintético aumentado, Ben-Michael, Feller y Rothstein, 2021), con más riesgo de extrapolar.'),
        ('Con 6 años previos y 10 donantes, ¿por qué un ajuste previo perfecto no garantiza un buen contrafactual?',
         'Porque con 10 pesos libres (9 por la restricción) y 6 puntos, el problema puede ajustar el ruido de esos 6 años. Un ajuste perfecto con pocos años puede ser sobreajuste; se valida reservando los últimos años previos para comprobar (validación en el tiempo), y se prefieren períodos previos largos.'),
        ('Explica por qué DiD es un caso particular de un control sintético con pesos iguales y un intercepto.',
         'DiD compara la tratada con el promedio simple de los controles (pesos ' + f('1/J') + ') después de restar la diferencia previa constante (el intercepto). El sintético, en cambio, elige los pesos para que la trayectoria previa coincida, sin intercepto en la versión original.'),
    ]),
    check([
        ('¿Por qué los pesos del sintético son no negativos y suman 1?', 'Para interpolar entre controles reales y no extrapolar, y para que el resultado sea interpretable.'),
        ('¿Qué condición hace creíble un control sintético?', 'Un buen ajuste durante un período previo largo.'),
        ('¿Cómo se hace inferencia con una sola unidad tratada?', 'Con placebos: aplicando el método a cada control y viendo qué tan extrema es la brecha de la tratada.'),
    ]),
])

# ============================================================ 9 Panel: efectos fijos y aleatorios
PAN = """rng = np.random.default_rng(4)
N, Tp = 300, 6
a = rng.normal(0, 1, N)                                   # heterogeneidad no observada de cada persona
x = 0.8 * a[:, None] + rng.normal(0, 1, (N, Tp))          # x está correlacionada con a
y = 1.5 * x + 2 * a[:, None] + rng.normal(0, 1, (N, Tp))  # efecto verdadero de x: 1,5
"""
c9 = Lec('panel', 'Datos de panel: efectos fijos, efectos aleatorios y la prueba de Hausman', 'La transformación within, su equivalencia con las dummies, el estimador de efectos aleatorios y cómo elegir', 'Avanzado', [
    ideas('Con datos de panel (las mismas unidades en varios períodos) se puede eliminar todo lo que es <b>constante en el tiempo</b> de cada unidad, se haya medido o no.',
          'El estimador de <b>efectos fijos</b> usa solo la variación dentro de cada unidad; es consistente aunque la heterogeneidad no observada esté correlacionada con ' + f('x') + '.',
          'El de <b>efectos aleatorios</b> es más eficiente, pero supone que esa heterogeneidad no está correlacionada con ' + f('x') + '. La prueba de <b>Hausman</b> compara ambos.'),
    formula('El modelo', r'y_{it} = x_{it}^\top\beta + a_i + \varepsilon_{it},\qquad i=1,\dots,N,\ \ t=1,\dots,T',
            f('a_i') + ' resume lo propio de cada unidad que no cambia (habilidad, cultura de una empresa, geografía de una comuna). MCO agrupado (ignorando el panel) está sesgado si ' + f(r'\mathrm{Cov}(x_{it},a_i)\ne0') + ': es un confusor no medido.')
    + deriv('La transformación within elimina a_i', '<p>Promediando la ecuación en el tiempo para cada unidad, ' + f(r'\bar y_i=\bar x_i^\top\beta+a_i+\bar\varepsilon_i') + '. Restando:</p>'
        + F(r'y_{it}-\bar y_i = (x_{it}-\bar x_i)^\top\beta + (\varepsilon_{it}-\bar\varepsilon_i).')
        + '<p>' + f('a_i') + ' desapareció. MCO sobre los datos centrados por unidad da ' + f(r'\hat\beta_{\mathrm{EF}}') + ', consistente si ' + f(r'\mathbb E[\varepsilon_{is}\mid x_{i1},\dots,x_{iT},a_i]=0') + ' (exogeneidad estricta: los shocks no afectan las ' + f('x') + ' futuras). '
          'Por el teorema de Frisch–Waugh–Lovell, es idéntico a MCO con una dummy por unidad (LSDV): regresionar en las dummies es justamente restar el promedio de cada unidad. Los grados de libertad del error son ' + f('NT-N-k') + ', no ' + f('NT-k') + '.</p>')
    + formula('Efectos aleatorios: MCG con cuasi-centrado', r'y_{it}-\theta\bar y_i = (x_{it}-\theta\bar x_i)^\top\beta + \text{error},\qquad \theta = 1-\sqrt{\frac{\sigma_\varepsilon^2}{\sigma_\varepsilon^2+T\sigma_a^2}}',
              'Si ' + f(r'a_i') + ' es independiente de ' + f('x') + ', es parte del error y crea correlación entre los errores de una misma unidad; MCG la corrige restando solo una fracción ' + f(r'\theta') + ' del promedio. ' + f(r'\theta=0') + ' es MCO agrupado y ' + f(r'\theta=1') + ' es efectos fijos.')
    + formula('Prueba de Hausman (1978)', r'H = (\hat\beta_{\mathrm{EF}}-\hat\beta_{\mathrm{EA}})^\top\big[\widehat{\mathrm{Var}}(\hat\beta_{\mathrm{EF}})-\widehat{\mathrm{Var}}(\hat\beta_{\mathrm{EA}})\big]^{-1}(\hat\beta_{\mathrm{EF}}-\hat\beta_{\mathrm{EA}})\ \sim\ \chi^2_k\ \text{ bajo } H_0',
              'La idea: bajo ' + f(r'H_0') + ' (efectos aleatorios válido) ambos son consistentes y EA es eficiente, así que la varianza de la diferencia es la diferencia de varianzas. Si difieren mucho, EA está sesgado. Una alternativa más robusta es agregar ' + f(r'\bar x_i') + ' como regresor (Mundlak, 1978) y probar si su coeficiente es cero.')
    + tabla(['', 'MCO agrupado', 'efectos aleatorios', 'efectos fijos'], [['usa variación', 'toda', 'toda, con peso menor a la entre unidades', 'solo dentro de cada unidad'], ['consistente si ' + f('a_i') + ' se correlaciona con ' + f('x'), 'no', 'no', 'sí'],
                                                                            ['estima variables constantes en el tiempo', 'sí', 'sí', 'no (las absorbe ' + f('a_i') + ')'], ['eficiencia si todo está bien', 'baja', 'la mayor', 'menor']])
    + ojo('Efectos fijos no arregla confusores que <b>cambian en el tiempo</b>, ni la causalidad inversa, y amplifica el error de medición (al centrar, queda poca señal y mucho ruido). Si ' + f('x') + ' casi no varía dentro de cada unidad, el estimador es muy impreciso.'),
    demo("rng = np.random.default_rng(4)\na = rng.normal(0, 1, 300)\nx = 0.8 * a[:, None] + rng.normal(0, 1, (300, 6))\nprint('correlación entre a y el promedio de x de cada persona:', np.corrcoef(a, x.mean(axis=1))[0, 1].round(3))\nprint('varianza entre personas de x̄:', x.mean(axis=1).var().round(3), '  varianza dentro:', (x - x.mean(axis=1, keepdims=True)).var().round(3))",
         'La heterogeneidad fija está correlacionada con x; efectos fijos usa solo la variación dentro.'),
    Ej('<p>En el panel simulado de la celda (300 personas, 6 períodos, efecto verdadero 1,5 y ' + f('a_i') + ' correlacionada con ' + f('x') + '), calcula la pendiente de MCO agrupado, la de efectos fijos con la transformación within y la de LSDV (con una dummy por persona, sin intercepto). Guarda ' + c('[agrupado, within, lsdv]') + '.</p>',
       PAN + "X, Yv = x.ravel(), y.ravel()\nagrupado = np.polyfit(X, Yv, 1)[0]\nxd = ...\nyd = ...\nwithin = (xd @ yd) / (xd @ xd)\nids = np.repeat(np.arange(N), Tp)\nDum = pd.get_dummies(ids, dtype=float).to_numpy()\nlsdv = ...\nresultado = [agrupado, within, lsdv]",
       PAN + "X, Yv = x.ravel(), y.ravel()\nagrupado = np.polyfit(X, Yv, 1)[0]\nxd = (x - x.mean(axis=1, keepdims=True)).ravel()\nyd = (y - y.mean(axis=1, keepdims=True)).ravel()\nwithin = (xd @ yd) / (xd @ xd)\nids = np.repeat(np.arange(N), Tp)\nDum = pd.get_dummies(ids, dtype=float).to_numpy()\nlsdv = np.linalg.lstsq(np.column_stack([X, Dum]), Yv, rcond=None)[0][0]\nresultado = [agrupado, within, lsdv]",
       'Centra cada fila (persona) restando su promedio con keepdims=True; LSDV: columnas [x, dummies].', orden=True),
    '<p>MCO agrupado da cerca de 2,5: absorbe parte de ' + f('a_i') + '. Within y LSDV coinciden (cerca de 1,5).</p>',
    Ej('<p>Efectos aleatorios y Hausman. Estima ' + f(r'\sigma_\varepsilon^2') + ' con los residuos within (divide por ' + f('NT-N-1') + '), ' + f(r'\sigma_a^2') + ' con la regresión entre unidades (' + f(r'\bar y_i') + ' sobre ' + f(r'\bar x_i') + ': su varianza residual estima ' + f(r'\sigma_a^2+\sigma_\varepsilon^2/T') + '), luego ' + f(r'\theta') + ', el estimador cuasi-centrado y el estadístico ' + f('H') + ' (con una sola ' + f('x') + ', ' + f(r'H=(\hat\beta_{EF}-\hat\beta_{EA})^2/(V_{EF}-V_{EA})') + ', ambas varianzas con ' + f(r'\hat\sigma_\varepsilon^2') + '). Guarda ' + c('[theta, beta_ea, H]') + '.</p>',
       PAN + """xd = (x - x.mean(axis=1, keepdims=True)).ravel()
yd = (y - y.mean(axis=1, keepdims=True)).ravel()
b_ef = (xd @ yd) / (xd @ xd)
e = yd - b_ef * xd
s2e = e @ e / (N * Tp - N - 1)
V_ef = s2e / (xd @ xd)
xb, yb = x.mean(axis=1), y.mean(axis=1)
rb = yb - np.polyval(np.polyfit(xb, yb, 1), xb)
s2a = max(0.0, rb @ rb / (N - 2) - s2e / Tp)
theta = ...
xs = (x - theta * x.mean(axis=1, keepdims=True)).ravel()
ys = (y - theta * y.mean(axis=1, keepdims=True)).ravel()
Z = np.column_stack([np.full(N * Tp, 1 - theta), xs])
b_ea = np.linalg.lstsq(Z, ys, rcond=None)[0][1]
V_ea = s2e * np.linalg.inv(Z.T @ Z)[1, 1]
H = ...
resultado = [theta, b_ea, H]""",
       PAN + """xd = (x - x.mean(axis=1, keepdims=True)).ravel()
yd = (y - y.mean(axis=1, keepdims=True)).ravel()
b_ef = (xd @ yd) / (xd @ xd)
e = yd - b_ef * xd
s2e = e @ e / (N * Tp - N - 1)
V_ef = s2e / (xd @ xd)
xb, yb = x.mean(axis=1), y.mean(axis=1)
rb = yb - np.polyval(np.polyfit(xb, yb, 1), xb)
s2a = max(0.0, rb @ rb / (N - 2) - s2e / Tp)
theta = 1 - np.sqrt(s2e / (s2e + Tp * s2a))
xs = (x - theta * x.mean(axis=1, keepdims=True)).ravel()
ys = (y - theta * y.mean(axis=1, keepdims=True)).ravel()
Z = np.column_stack([np.full(N * Tp, 1 - theta), xs])
b_ea = np.linalg.lstsq(Z, ys, rcond=None)[0][1]
V_ea = s2e * np.linalg.inv(Z.T @ Z)[1, 1]
H = (b_ef - b_ea) ** 2 / (V_ef - V_ea)
resultado = [theta, b_ea, H]""",
       'θ = 1 − √(s2e/(s2e + T·s2a)); H = (b_ef − b_ea)²/(V_ef − V_ea).', orden=True, rt=0.005),
    '<p>Efectos aleatorios queda entre MCO agrupado y efectos fijos (cerca de 1,8), y ' + f('H') + ' es enorme comparado con el cuantil 0,95 de una ' + f(r'\chi^2_1') + ' (3,84): se rechaza que ' + f('a_i') + ' sea independiente de ' + f('x') + ', como sabemos que pasa.</p>',
    propuestos([
        ('Con ' + f('T=2') + ', muestra que efectos fijos es igual a MCO en primeras diferencias ' + f(r'\Delta y_i = \Delta x_i\beta+\Delta\varepsilon_i') + '.',
         'Con dos períodos, ' + f(r'x_{i1}-\bar x_i = -\Delta x_i/2') + ' y ' + f(r'x_{i2}-\bar x_i=\Delta x_i/2') + '. Entonces ' + f(r'\sum_t(x_{it}-\bar x_i)(y_{it}-\bar y_i) = \Delta x_i\Delta y_i/2') + ' y ' + f(r'\sum_t(x_{it}-\bar x_i)^2=\Delta x_i^2/2') + ': el cociente es el de primeras diferencias.'),
        ('Calcula ' + f(r'\theta') + ' con ' + f(r'\sigma_\varepsilon^2=1') + ', ' + f(r'\sigma_a^2=2') + ' y ' + f('T=6') + '. ¿A qué estimador se acerca efectos aleatorios cuando ' + f(r'T\to\infty') + '?',
         f(r'\theta = 1-\sqrt{1/13}\approx0{,}72') + '. Cuando ' + f(r'T\to\infty') + ', ' + f(r'\theta\to1') + ' y EA se acerca a EF: con muchos períodos, los promedios de cada unidad ya identifican bien ' + f('a_i') + '.'),
        ('Un estudio con datos de colegios y años encuentra que más computadores por alumno se asocian a mejores puntajes con MCO agrupado, pero no con efectos fijos de colegio. ¿Qué interpretación y qué cautela?',
         'Lo más probable es que los colegios con más computadores sean distintos de manera permanente (más recursos, otro alumnado): un confusor fijo que EF elimina. Cautela: con EF se identifica solo con los cambios de computadores dentro de cada colegio, que pueden ser chicos y medidos con error (atenuación), y no se descartan confusores que cambian en el tiempo.'),
    ]),
    check([
        ('¿Qué elimina la transformación within?', 'Todo lo constante en el tiempo de cada unidad, medido o no.'),
        ('¿Qué supone efectos aleatorios que no supone efectos fijos?', 'Que la heterogeneidad no observada no está correlacionada con los regresores.'),
        ('¿Qué compara la prueba de Hausman?', 'Los estimadores de efectos fijos y aleatorios: si difieren más de lo que permite el azar, efectos aleatorios está sesgado.'),
    ]),
])

# ============================================================ 10 CATE y metaaprendices
CATE = """from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(5)
n = 3000
Xc = rng.uniform(-1, 1, (n, 4))
tau = 1 + 2 * (Xc[:, 0] > 0)                            # efecto verdadero: 1 o 3 según x1
e = 1 / (1 + np.exp(-(-1.5 + Xc[:, 1])))                # solo ~20 % se trata; depende de x2
T = (rng.random(n) < e).astype(int)
Y = 2 * Xc[:, 1] + np.sin(3 * Xc[:, 2]) + T * tau + rng.normal(0, 1, n)
ent, pru = np.arange(n) < 2000, np.arange(n) >= 2000    # 2.000 para entrenar, 1.000 de prueba
def gb():
    return GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
def pehe(est):
    return np.sqrt(np.mean((est - tau[pru]) ** 2))
"""
c10 = Lec('cate', 'Efectos heterogéneos: CATE y metaaprendices S, T y X', 'Efecto condicional, tres maneras de estimarlo con modelos de aprendizaje y cómo evaluarlos sin ver el efecto individual', 'Avanzado', [
    ideas('El <b>efecto condicional promedio</b> ' + f(r'\tau(x)=\mathbb E[Y(1)-Y(0)\mid X=x]') + ' responde "¿a quién le sirve más?", la pregunta de focalizar una política o una oferta.',
          'Los <b>metaaprendices</b> convierten cualquier modelo de regresión (boosting, bosques) en un estimador de ' + f(r'\tau(x)') + ': S usa un modelo, T usa dos, X combina los dos con una corrección cruzada.',
          'El efecto individual nunca se observa, así que la evaluación honesta se hace en datos de prueba con verdad conocida (simulaciones) o con métricas que solo usan promedios por grupo.'),
    formula('Identificación', r'\tau(x) = \mu_1(x)-\mu_0(x),\qquad \mu_t(x)=\mathbb E[Y\mid T=t,X=x]\quad\text{bajo ignorabilidad y soporte común}')
    + tabla(['metaaprendiz', 'cómo se ajusta', 'cuándo sufre'], [
        ['S (un solo modelo)', 'un modelo ' + f(r'\hat\mu(x,t)') + ' con ' + f('T') + ' como una variable más; ' + f(r'\hat\tau(x)=\hat\mu(x,1)-\hat\mu(x,0)'), 'la regularización puede ignorar ' + f('T') + ' y encoger el efecto hacia cero'],
        ['T (dos modelos)', f(r'\hat\mu_1') + ' con tratados, ' + f(r'\hat\mu_0') + ' con controles; ' + f(r'\hat\tau=\hat\mu_1-\hat\mu_0'), 'grupos desbalanceados: el error del modelo del grupo chico domina, y las diferencias de dos funciones ruidosas son ruidosas'],
        ['X (Künzel et al., 2019)', 'imputa efectos individuales con el modelo del otro grupo, los modela, y combina con la propensión', 'si la propensión está mal estimada o hay poco soporte común']])
    + receta('El X-learner', ['Ajusta ' + f(r'\hat\mu_0') + ' con controles y ' + f(r'\hat\mu_1') + ' con tratados (como el T).', 'Efectos imputados: ' + f(r'\tilde D^1_i = Y_i-\hat\mu_0(X_i)') + ' para tratados y ' + f(r'\tilde D^0_i=\hat\mu_1(X_i)-Y_i') + ' para controles.',
                                'Ajusta ' + f(r'\hat\tau_1(x)') + ' sobre los ' + f(r'\tilde D^1') + ' y ' + f(r'\hat\tau_0(x)') + ' sobre los ' + f(r'\tilde D^0') + '.', 'Combina: ' + f(r'\hat\tau(x)=g(x)\hat\tau_0(x)+(1-g(x))\hat\tau_1(x)') + ', con ' + f(r'g(x)=\hat e(x)') + '. Donde hay pocos tratados (' + f(r'\hat e') + ' chico), pesa más ' + f(r'\hat\tau_1') + ', que usa el modelo ' + f(r'\hat\mu_0') + ' bien estimado con muchos controles.'])
    + '<p>Hay estimadores con mejores garantías teóricas: el R-learner (Nie y Wager, 2021), que minimiza una pérdida basada en residuos del resultado y del tratamiento, y los bosques causales (Wager y Athey, 2018), que eligen las particiones para maximizar diferencias de efecto y dan intervalos de confianza "honestos" (una muestra para construir los árboles y otra para estimar).</p>'
    + formula('Error de estimación del efecto heterogéneo (solo con verdad conocida)', r'\mathrm{PEHE} = \sqrt{\frac{1}{n_{\text{prueba}}}\sum_i\big(\hat\tau(X_i)-\tau(X_i)\big)^2}',
              'En datos reales no hay ' + f(r'\tau(X_i)') + '. Se puede, en un experimento, ordenar a los de prueba por ' + f(r'\hat\tau') + ', agruparlos en cuantiles y comparar la diferencia de medias observada en cada grupo con el promedio de ' + f(r'\hat\tau') + ' (calibración), o usar curvas de ganancia (Qini).')
    + ojo('Buscar heterogeneidad en muchos subgrupos es la receta del falso descubrimiento: con 20 variables siempre aparece un grupo "al que le sirve el doble". Define los subgrupos o el procedimiento antes, separa entrenamiento y prueba, y trata lo encontrado como hipótesis a confirmar.'),
    demo("rng = np.random.default_rng(5)\nX = rng.uniform(-1, 1, (3000, 4))\ntau = 1 + 2 * (X[:, 0] > 0)\nprint('efecto promedio verdadero:', tau.mean().round(3))\nprint(pd.Series(tau).groupby(X[:, 0] > 0).mean().rename(index={False: 'x1 ≤ 0', True: 'x1 > 0'}))",
         'En la simulación de la lección el efecto es 1 o 3 según x1: el promedio esconde esa diferencia.'),
    Ej('<p>En la simulación de la celda, ajusta un <b>S-learner</b> con boosting (' + c('gb()') + ') sobre ' + c('[Xc, T]') + ' en los datos de entrenamiento y estima ' + f(r'\hat\tau') + ' en la prueba poniendo ' + f('T') + ' en 1 y en 0. Guarda su PEHE.</p>',
       CATE + "s = gb().fit(np.column_stack([Xc[ent], T[ent]]), Y[ent])\nunos, ceros = np.ones(pru.sum()), np.zeros(pru.sum())\ntau_s = ...\nresultado = pehe(tau_s)",
       CATE + "s = gb().fit(np.column_stack([Xc[ent], T[ent]]), Y[ent])\nunos, ceros = np.ones(pru.sum()), np.zeros(pru.sum())\ntau_s = s.predict(np.column_stack([Xc[pru], unos])) - s.predict(np.column_stack([Xc[pru], ceros]))\nresultado = pehe(tau_s)",
       's.predict con la columna T en 1 menos s.predict con la columna T en 0, para los de prueba.', rt=0.01, pkgs='scikit-learn'),
    Ej('<p>Ahora un <b>T-learner</b>: un modelo para los tratados y otro para los controles del entrenamiento. Guarda su PEHE en la prueba.</p>',
       CATE + "m1 = gb().fit(Xc[ent & (T == 1)], Y[ent & (T == 1)])\nm0 = ...\ntau_t = ...\nresultado = pehe(tau_t)",
       CATE + "m1 = gb().fit(Xc[ent & (T == 1)], Y[ent & (T == 1)])\nm0 = gb().fit(Xc[ent & (T == 0)], Y[ent & (T == 0)])\ntau_t = m1.predict(Xc[pru]) - m0.predict(Xc[pru])\nresultado = pehe(tau_t)",
       'm0 igual que m1 con los controles; tau_t = m1.predict − m0.predict en la prueba.', rt=0.01, pkgs='scikit-learn'),
    Ej('<p>Y un <b>X-learner</b> siguiendo la receta, con la propensión estimada por una logística en el entrenamiento. Guarda su PEHE en la prueba.</p>',
       CATE + """t1, t0 = ent & (T == 1), ent & (T == 0)
m1 = gb().fit(Xc[t1], Y[t1])
m0 = gb().fit(Xc[t0], Y[t0])
D1 = ...                                  # efectos imputados de los tratados
D0 = ...                                  # efectos imputados de los controles
tau1 = gb().fit(Xc[t1], D1)
tau0 = gb().fit(Xc[t0], D0)
g = LogisticRegression().fit(Xc[ent], T[ent]).predict_proba(Xc[pru])[:, 1]
tau_x = ...
resultado = pehe(tau_x)""",
       CATE + """t1, t0 = ent & (T == 1), ent & (T == 0)
m1 = gb().fit(Xc[t1], Y[t1])
m0 = gb().fit(Xc[t0], Y[t0])
D1 = Y[t1] - m0.predict(Xc[t1])                                  # efectos imputados de los tratados
D0 = m1.predict(Xc[t0]) - Y[t0]                                  # efectos imputados de los controles
tau1 = gb().fit(Xc[t1], D1)
tau0 = gb().fit(Xc[t0], D0)
g = LogisticRegression().fit(Xc[ent], T[ent]).predict_proba(Xc[pru])[:, 1]
tau_x = g * tau0.predict(Xc[pru]) + (1 - g) * tau1.predict(Xc[pru])
resultado = pehe(tau_x)""",
       'D1 = Y − m0(X) en tratados; D0 = m1(X) − Y en controles; τ̂ = g·τ0 + (1 − g)·τ1.', rt=0.01, pkgs='scikit-learn'),
    '<p>Aquí gana el S-learner (cerca de 0,31), seguido del X (0,35) y el T (0,52): con solo 20 % de tratados, el modelo de los tratados del T-learner se ajusta con unas 400 observaciones y su error pasa directo al efecto. El X lo corrige en parte. Ningún metaaprendiz gana siempre: depende de qué es más simple, el efecto o el resultado, y de cuán desbalanceados estén los grupos.</p>',
    propuestos([
        ('En un modelo lineal ' + f(r'\mu(x,t)=\alpha+\beta x+\tau t') + ' (sin interacción) usado como S-learner, ¿qué ' + f(r'\hat\tau(x)') + ' obtienes? ¿Qué le falta?',
         'Un efecto constante ' + f(r'\hat\tau') + ' para todos: el modelo no permite heterogeneidad. Hay que incluir interacciones ' + f(r't\cdot x') + ' o usar un modelo flexible; e incluso así la regularización puede encoger esas interacciones.'),
        ('Muestra que si ' + f(r'\hat\mu_0') + ' y ' + f(r'\hat\mu_1') + ' fueran perfectos, ' + f(r'\mathbb E[\tilde D^1_i\mid X_i=x,T_i=1]=\tau(x)') + ' en el X-learner.',
         f(r'\mathbb E[Y_i-\mu_0(X_i)\mid X=x,T=1] = \mu_1(x)-\mu_0(x)=\tau(x)') + ', usando que bajo ignorabilidad ' + f(r'\mathbb E[Y\mid X=x,T=1]=\mu_1(x)') + '. Los efectos imputados son ruidosos pero insesgados, y modelarlos promedia el ruido.'),
        ('Un banco quiere ofrecer un descuento solo a los clientes con mayor efecto estimado en la retención. Diseña la evaluación del modelo de CATE.',
         'Con datos de un experimento (descuento al azar): separar entrenamiento y prueba; ajustar el CATE en entrenamiento; en prueba, ordenar por ' + f(r'\hat\tau') + ', formar deciles y comparar en cada uno la retención de tratados y controles (efecto observado por decil); construir la curva de ganancia de focalizar al ' + f('k') + ' % superior frente a focalizar al azar, con intervalos. Si no hay experimento, cuidado: el CATE hereda cualquier confusión no medida.'),
    ]),
    check([
        ('¿Qué es el CATE?', 'El efecto promedio para personas con las mismas características X = x.'),
        ('¿Por qué el S-learner puede subestimar efectos?', 'Porque el modelo, regularizado, puede usar poco o nada la variable de tratamiento.'),
        ('¿Cómo se evalúa un modelo de CATE con datos reales?', 'Con datos de prueba de un experimento, comparando efectos observados por grupos de efecto estimado (calibración, curvas de ganancia).'),
    ]),
])

# ============================================================ 11 Sensibilidad
SEN = "t = pd.read_csv('tutorias.csv')\nn = len(t)\nY = t['puntaje_final'].to_numpy(float)\nD = t['tutoria'].to_numpy(float)\nM = t['motivacion'].to_numpy(float)\nXs = np.column_stack([np.ones(n), t['quintil'], t['puntaje_previo']])   # lo que sí medimos\ndef resid(v, A):\n    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]\n"
c11 = Lec('sensibilidad', 'Análisis de sensibilidad: ¿cuánto confusor haría falta?', 'Sesgo por variable omitida, R² parciales, el valor de robustez y el valor E', 'Avanzado', [
    ideas('Casi ningún estudio observacional puede descartar un confusor no medido. Lo que sí se puede es decir <b>qué tan fuerte</b> tendría que ser para cambiar la conclusión.',
          'En regresión lineal, el sesgo por omitir una variable es exactamente (su efecto en ' + f('Y') + ') × (su relación con el tratamiento). Con R² parciales esto se escribe sin unidades.',
          'El <b>valor de robustez</b> (Cinelli y Hazlett, 2020) y el <b>valor E</b> (VanderWeele y Ding, 2017) resumen en un número cuánto confusor haría falta; se comparan con confusores medidos ("benchmarking").'),
    formula('Sesgo por variable omitida', r'\hat\beta_{\text{corto}} = \hat\beta_{\text{largo}} + \hat\gamma\,\hat\delta',
            'Largo: ' + f(r'Y\sim D+X+U') + ' (con ' + f(r'\hat\gamma') + ' el coeficiente de ' + f('U') + '). Corto: ' + f(r'Y\sim D+X') + '. ' + f(r'\hat\delta') + ' es el coeficiente de ' + f('D') + ' en la regresión auxiliar ' + f(r'U\sim D+X') + '. En la muestra es una identidad exacta de MCO.')
    + deriv('Derivación de la identidad', '<p>Escribe el ajuste largo ' + f(r'Y=\hat\beta_\ell D+X\hat\pi+\hat\gamma U+\hat e') + ' y regresiona ambos lados en ' + f('(D,X)') + '. La regresión de una suma es la suma de las regresiones; la de ' + f(r'\hat e') + ' da cero (es ortogonal a ' + f('D,X') + ' y a ' + f('U') + '), y la de ' + f('U') + ' da ' + f(r'\hat\delta D+X\hat\rho') + '. Así</p>'
        + F(r'\hat\beta_{\text{corto}} = \hat\beta_\ell + \hat\gamma\hat\delta.')
        + '<p>El sesgo tiene el signo de ' + f(r'\gamma\delta') + ': si el confusor sube el resultado y es más común entre tratados, el corto sobreestima.</p>')
    + formula('Sesgo en términos de R² parciales (Cinelli y Hazlett, 2020)', r'|\widehat{\text{sesgo}}| = \sqrt{\frac{R^2_{Y\sim U\mid D,X}\ R^2_{D\sim U\mid X}}{1-R^2_{D\sim U\mid X}}}\ \cdot\ \frac{\mathrm{sd}(Y^{\perp D,X})}{\mathrm{sd}(D^{\perp X})}',
              f(r'R^2_{Y\sim U\mid D,X}') + ' es la fracción de la varianza residual de ' + f('Y') + ' que explicaría ' + f('U') + '; ' + f(r'R^2_{D\sim U\mid X}') + ', la del tratamiento. ' + f(r'Y^{\perp D,X}') + ' es el residuo de ' + f('Y') + ' en ' + f('D,X') + ' y ' + f(r'D^{\perp X}') + ' el de ' + f('D') + ' en ' + f('X') + '.')
    + formula('Valor de robustez', r'\mathrm{RV}_q = \frac12\Big(\sqrt{f_q^4+4f_q^2}-f_q^2\Big),\qquad f_q = q\,\frac{|t_D|}{\sqrt{\mathrm{gl}}}',
              'Un confusor que explique al menos ' + f(r'100\cdot\mathrm{RV}_1') + ' % de la varianza residual <b>tanto</b> del tratamiento como del resultado basta para llevar la estimación a cero (con ' + f('q=1') + '). ' + f(r'|t_D|/\sqrt{\mathrm{gl}}') + ' es la "f de Cohen" parcial del tratamiento.')
    + formula('Valor E para un riesgo relativo', r'E = \mathrm{RR}+\sqrt{\mathrm{RR}(\mathrm{RR}-1)}\qquad(\mathrm{RR}>1;\ \text{si } \mathrm{RR}<1 \text{ se usa } 1/\mathrm{RR})',
              'Es la asociación mínima, en escala de riesgo relativo, que un confusor tendría que tener con el tratamiento <b>y</b> con el resultado para explicar por completo el RR observado. Se calcula también para el límite del intervalo más cercano a 1.')
    + receta('Benchmarking', ['Toma un confusor medido que conozcas bien (aquí, el puntaje previo).', 'Calcula sus R² parciales con el tratamiento y con el resultado.', 'Pregunta: ¿es plausible que un confusor no medido sea ' + f('k') + ' veces tan fuerte? Si haría falta uno mucho más fuerte que cualquier variable medida importante, la conclusión es robusta.'])
    + ojo('El análisis de sensibilidad no estima el sesgo: lo acota bajo supuestos sobre su fuerza. Y hace falta conocimiento del tema para decir qué fuerza es plausible; un valor de robustez de 0,4 puede ser tranquilizador en un problema y no en otro.'),
    demo("for t, gl in [(25.7, 2496), (5.0, 2496), (2.2, 900)]:\n    f = t / np.sqrt(gl)\n    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)\n    print(f't = {t:5.1f}, gl = {gl}: valor de robustez = {rv:.3f}')",
         'El valor de robustez depende del estadístico t y de los grados de libertad: estimaciones con t chico son frágiles.'),
    Ej('<p>En ' + c('tutorias.csv') + ', finge que no mediste ' + c('motivacion') + '. Ajusta el modelo corto (' + c('tutoria') + ' + quintil + puntaje previo), el largo (más motivación) y la regresión auxiliar de motivación en el corto. Guarda ' + c('[beta_corto − beta_largo, gamma · delta]') + ': deben ser iguales.</p>',
       SEN + "XD = np.column_stack([Xs, D])\nb_corto = np.linalg.lstsq(XD, Y, rcond=None)[0][-1]\nb_largo_todo = np.linalg.lstsq(np.column_stack([XD, M]), Y, rcond=None)[0]\nb_largo, gamma = b_largo_todo[-2], b_largo_todo[-1]\ndelta = ...\nresultado = [b_corto - b_largo, gamma * delta]",
       SEN + "XD = np.column_stack([Xs, D])\nb_corto = np.linalg.lstsq(XD, Y, rcond=None)[0][-1]\nb_largo_todo = np.linalg.lstsq(np.column_stack([XD, M]), Y, rcond=None)[0]\nb_largo, gamma = b_largo_todo[-2], b_largo_todo[-1]\ndelta = np.linalg.lstsq(XD, M, rcond=None)[0][-1]\nresultado = [b_corto - b_largo, gamma * delta]",
       'delta es el coeficiente de D en la regresión de M sobre [Xs, D].', orden=True),
    Ej('<p>Valor de robustez del modelo corto: calcula el estadístico t de ' + c('tutoria') + ' (errores clásicos), los grados de libertad ' + f('n-k') + ' y ' + f(r'\mathrm{RV}_1') + '. Guarda ' + c('[t, RV]') + '.</p>',
       SEN + "XD = np.column_stack([Xs, D])\nk = XD.shape[1]\nb = np.linalg.lstsq(XD, Y, rcond=None)[0]\ne = Y - XD @ b\nee = np.sqrt(e @ e / (n - k) * np.linalg.inv(XD.T @ XD)[-1, -1])\ntD = b[-1] / ee\nfq = ...\nRV = ...\nresultado = [tD, RV]",
       SEN + "XD = np.column_stack([Xs, D])\nk = XD.shape[1]\nb = np.linalg.lstsq(XD, Y, rcond=None)[0]\ne = Y - XD @ b\nee = np.sqrt(e @ e / (n - k) * np.linalg.inv(XD.T @ XD)[-1, -1])\ntD = b[-1] / ee\nfq = abs(tD) / np.sqrt(n - k)\nRV = 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)\nresultado = [tD, RV]",
       'f = |t|/√(n − k); RV = (√(f⁴ + 4f²) − f²)/2.', orden=True),
    Ej('<p>Ahora "revela" la motivación: calcula sus R² parciales, ' + f(r'R^2_{Y\sim M\mid D,X}') + ' y ' + f(r'R^2_{D\sim M\mid X}') + ', y el sesgo que predice la fórmula de Cinelli y Hazlett (usa la razón de raíces de sumas de cuadrados de los residuos para las desviaciones). Guarda ' + c('[R2_y, R2_d, sesgo_formula]') + ' y compara el sesgo con el del ejercicio 1.</p>',
       SEN + "XD = np.column_stack([Xs, D])\nrY, rD = resid(Y, XD), resid(D, Xs)\nR2_y = 1 - (resid(Y, np.column_stack([XD, M])) ** 2).sum() / (rY ** 2).sum()\nR2_d = ...\nsesgo = ...\nresultado = [R2_y, R2_d, sesgo]",
       SEN + "XD = np.column_stack([Xs, D])\nrY, rD = resid(Y, XD), resid(D, Xs)\nR2_y = 1 - (resid(Y, np.column_stack([XD, M])) ** 2).sum() / (rY ** 2).sum()\nR2_d = 1 - (resid(D, np.column_stack([Xs, M])) ** 2).sum() / (rD ** 2).sum()\nsesgo = np.sqrt(R2_y * R2_d / (1 - R2_d)) * np.sqrt((rY ** 2).sum() / (rD ** 2).sum())\nresultado = [R2_y, R2_d, sesgo]",
       'R2_d: como R2_y pero con D, Xs y M; sesgo = √(R2_y·R2_d/(1 − R2_d)) · √(Σ rY² / Σ rD²).', orden=True),
    '<p>La motivación explica 31 % de la varianza residual del puntaje y 9 % de la del tratamiento, y la fórmula reproduce exacto el sesgo de 11 puntos. El valor de robustez (0,40) decía que haría falta un confusor que explicara 40 % de ambas para borrar el efecto: la motivación no alcanza a borrarlo, pero sí a exagerarlo en un 50 %. '
    'Por eso el valor de robustez se reporta junto con el ' + f(r'\mathrm{RV}_q') + ' para reducciones parciales y con comparaciones con variables medidas.</p>',
    Ej('<p>Un estudio de cohorte reporta un riesgo relativo de 1,8 (intervalo del 95 %: 1,3 a 2,5) entre una exposición y una enfermedad. Calcula el valor E del estimador y el del límite inferior. Guarda ' + c('[E, E_limite]') + '.</p>',
       "def valor_e(rr):\n    return ...\nresultado = [valor_e(1.8), valor_e(1.3)]",
       "def valor_e(rr):\n    return rr + np.sqrt(rr * (rr - 1))\nresultado = [valor_e(1.8), valor_e(1.3)]",
       'RR + √(RR·(RR − 1)).', orden=True),
    '<p>Un confusor asociado con riesgo relativo 3 tanto con la exposición como con la enfermedad bastaría para explicar el 1,8; uno de 1,9 bastaría para mover el intervalo hasta incluir el 1.</p>',
    propuestos([
        ('Un modelo corto da ' + f(r'\hat\beta=10') + '. Crees que un confusor omitido sube el resultado en 4 unidades por unidad de confusor y que los tratados tienen, en promedio, 1,5 unidades más de él (dado ' + f('X') + '). ¿Qué estimación corregida obtienes?',
         'Sesgo ' + f(r'=\gamma\delta=4\cdot1{,}5=6') + '; corregido ' + f('10-6=4') + '. Con el signo: si el confusor bajara el resultado (' + f(r'\gamma<0') + '), el corto subestimaría.'),
        ('Muestra que el valor E de un RR = 1 es 1 y que crece con el RR. ¿Cuánto vale para RR = 4?',
         f(r'E(1)=1+\sqrt0=1') + '. ' + f(r'dE/d\mathrm{RR} = 1+\frac{2\mathrm{RR}-1}{2\sqrt{\mathrm{RR}(\mathrm{RR}-1)}}>0') + '. ' + f(r'E(4)=4+\sqrt{12}\approx7{,}46') + '.'),
        ('Con un ' + f(r'|t|=2{,}2') + ' y 900 grados de libertad, calcula ' + f(r'\mathrm{RV}_1') + '. ¿Qué dice comparado con el del ejercicio?',
         f(r'f = 2{,}2/30 = 0{,}0733') + '; ' + f(r'\mathrm{RV}=\frac12(\sqrt{0{,}0733^4+4\cdot0{,}0733^2}-0{,}0733^2)\approx0{,}071') + '. Un confusor que explique 7 % de la varianza residual de ambos borraría el efecto: mucho más frágil que el 0,40 del ejercicio.'),
    ]),
    check([
        ('¿De qué dos cosas depende el sesgo por omitir un confusor?', 'De su efecto en el resultado y de su relación con el tratamiento, dado lo que sí se controló.'),
        ('¿Qué mide el valor de robustez?', 'La fracción de varianza residual que un confusor tendría que explicar, del tratamiento y del resultado, para llevar el efecto a cero.'),
        ('¿Para qué sirve el benchmarking?', 'Para juzgar si un confusor de esa fuerza es plausible, comparándolo con variables medidas.'),
    ]),
])

# ============================================================ Problemas tipo control
cc = Lec('controles-causal', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Resuélvelos en papel antes de abrir la pauta.</p>',
    control('Problema 1: un grafo, un ajuste y un sesgo de selección',
        '<p>Un estudio quiere el efecto de un programa de empleo ' + f('T') + ' sobre el ingreso ' + f('Y') + '. El DAG propuesto es ' + f(r'E\to T,\ E\to Y,\ R\to T,\ T\to H\to Y,\ T\to S,\ Y\to S') + ', con ' + f('E') + ' escolaridad, ' + f('R') + ' región, ' + f('H') + ' horas trabajadas y ' + f('S') + ' "respondió la encuesta de seguimiento".</p>'
        '<ol type="a"><li>¿Qué conjuntos mínimos cumplen la puerta trasera? ¿' + f('R') + ' es necesaria? ¿Conviene incluirla?</li><li>¿Se puede ajustar por ' + f('H') + '? ¿Qué efecto se estimaría?</li>'
        '<li>El estudio solo tiene datos de quienes respondieron (' + f('S=1') + '). ¿Qué problema crea y en qué dirección iría si responden más quienes están en el programa y quienes ganan más?</li>'
        '<li>Con ' + f('E') + ' binaria, ' + f('P(E=1)=0{,}3') + ' y ' + f(r'\mathbb E[Y\mid T,E]') + ' igual a 400 (T=0, E=0), 450 (1, 0), 600 (0, 1), 640 (1, 1) en miles de pesos, calcula el efecto por la fórmula de ajuste.</li></ol>',
        '<ol type="a"><li>El único camino trasero es ' + f(r'T\leftarrow E\to Y') + ': ' + f(r'\{E\}') + ' basta. ' + f('R') + ' solo causa ' + f('T') + ': no es necesaria; incluirla no sesga, pero aumenta la varianza (es como un instrumento: explica ' + f('T') + ' y no ' + f('Y') + ').</li>'
        '<li>No, si se quiere el efecto total: ' + f('H') + ' es un mediador. Ajustar por él daría una especie de efecto "directo", y además podría sesgar si hay confusores entre ' + f('H') + ' e ' + f('Y') + '.</li>'
        '<li>' + f('S') + ' es un colisionador de ' + f('T') + ' e ' + f('Y') + ': condicionar en ' + f('S=1') + ' induce una asociación negativa entre ellos (entre los que responden, quien no está en el programa "necesita" ganar más para responder). El efecto estimado quedaría sesgado hacia abajo.</li>'
        '<li>' + f(r'\mathbb E[Y\mid do(1)] = 0{,}7\cdot450+0{,}3\cdot640=507') + '; ' + f(r'\mathbb E[Y\mid do(0)] = 0{,}7\cdot400+0{,}3\cdot600=460') + '. Efecto: 47 mil pesos (promedio de 50 y 40 ponderado por ' + f('P(E)') + ').</li></ol>'),
    control('Problema 2: un sorteo con cumplimiento imperfecto',
        '<p>Se sortearon cupos de un preuniversitario gratuito. Entre los sorteados, 70 % asistió; entre los no sorteados, 20 % asistió (pagando otro). El puntaje promedio fue 530 entre los sorteados y 515 entre los no sorteados. Además, ' + f(r'\mathbb E[Y\cdot D\mid Z=1]=378') + ' y ' + f(r'\mathbb E[Y\cdot D\mid Z=0]=110') + '.</p>'
        '<ol type="a"><li>Calcula la forma reducida, la primera etapa y el LATE. ¿Qué supuestos usas?</li><li>Estima las proporciones de siempre tratados, nunca tratados y cumplidores.</li>'
        '<li>Calcula ' + f(r'\mathbb E[Y(1)\mid\text{cumplidor}]') + ' y ' + f(r'\mathbb E[Y(0)\mid\text{cumplidor}]') + '.</li><li>¿Por qué este LATE no tiene por qué ser el efecto de ir al preu para un estudiante que ya lo pagaba?</li></ol>',
        '<ol type="a"><li>Forma reducida 15; primera etapa 0,5; LATE ' + f('15/0{,}5=30') + ' puntos. Supuestos: el sorteo es independiente de todo (lo garantiza el azar), exclusión (ganar el sorteo afecta el puntaje solo vía asistir) y monotonía (nadie deja de ir por ganar).</li>'
        '<li>Siempre: ' + f('P(D=1\\mid Z=0)=0{,}2') + '; nunca: ' + f('P(D=0\\mid Z=1)=0{,}3') + '; cumplidores: 0,5.</li>'
        '<li>' + f(r'\mathbb E[Y(1)\mid C] = (378-110)/0{,}5 = 536') + '; ' + f(r'\mathbb E[Y(0)\mid C] = 536-30=506') + '.</li>'
        '<li>Porque quien ya pagaba es un "siempre tratado": su efecto no entra en el LATE. Los cumplidores son quienes van solo si es gratis, y pueden tener efectos distintos (por ejemplo, más bajos o más altos si partían de más atrás).</li></ol>'),
    control('Problema 3: adopción escalonada a mano',
        '<p>Tres comunas, tasa de hospitalizaciones evitables (por 1.000):</p>'
        + tabla(['comuna', 'inicio del programa', '2020', '2022', '2024'], [['A', '2021', '35', '34', '33'], ['B', '2023', '28', '29', '28'], ['C', 'nunca', '30', '31', '32']])
        + '<ol type="a"><li>Calcula los efectos limpios (con C como control): A en 2022 y en 2024 (base 2020), y B en 2024 (base 2022).</li>'
          '<li>Calcula el DiD que compara B (tratada) con A (como "control") entre 2022 y 2024. ¿Qué estima y por qué está mal?</li>'
          '<li>Si además hubiera 10 comunas como C, ¿cómo harías un control sintético para A y cómo evaluarías si su efecto es distinto de cero?</li></ol>',
        '<ol type="a"><li>A en 2022: ' + f('(34-35)-(31-30)=-2') + '. A en 2024: ' + f('(33-35)-(32-30)=-4') + '. B en 2024: ' + f('(28-29)-(32-31)=-2') + '. El efecto de A crece con el tiempo.</li>'
        '<li>' + f('(28-29)-(33-34)=-1-(-1)=0') + ': no encuentra efecto en B, cuando el limpio es −2. Usa a A como control cuando A ya está tratada y su efecto sigue creciendo (−2 entre 2022 y 2024), y ese crecimiento se resta. Es la comparación prohibida del estimador de dos vías.</li>'
        '<li>Pesos no negativos que suman 1 sobre las comunas nunca tratadas que reproduzcan la trayectoria de A antes de 2021 (idealmente con más años previos que solo 2020); la brecha después es el efecto. Para inferencia, placebos: repetir con cada control como si fuera tratado y ubicar la razón RMSPE post/pre de A en el ranking.</li></ol>'),
])

# ============================================================ Laboratorio: variables instrumentales
BASE_IV = """d = pd.read_csv('distancia_u.csv')
n = len(d)
y = d['log_ingreso'].to_numpy(float)
D = d['estudia'].to_numpy(float)
km = d['distancia_km'].to_numpy(float)
uno = np.ones(n)
def mco(X, v):
    return np.linalg.lstsq(X, v, rcond=None)[0]
"""
lab = Lec('lab-iv', 'Laboratorio: ¿cuánto sube el ingreso por estudiar? Un estudio con instrumento', 'MCO sesgado, primera etapa y F, forma reducida, MC2E con error estándar correcto, instrumentos en tramos y quiénes son los cumplidores', 'Avanzado', [
    intro_lab('Quienes estudian en la universidad ganan más, pero también suelen tener más habilidad, que no está en los datos. ¿Cuánto del ingreso extra se debe a estudiar? Usa la distancia a la universidad más cercana al salir del colegio como instrumento y escribe una conclusión honesta.',
              'MCO con errores robustos, primera etapa y su F, forma reducida, MC2E con matrices y su error estándar correcto, instrumentos múltiples y caracterización de cumplidores.',
              'Los datos son sintéticos y sabemos que el efecto verdadero es 0,30 en log del ingreso (cerca de 35 % más). En un estudio real lo que se discute es si la distancia cumple la exclusión.'),
    *pasos_lab(BASE_IV, [
        dict(texto='<p><b>MCO ingenuo.</b> Regresiona ' + c('log_ingreso') + ' en ' + c('estudia') + ' con intercepto y calcula el error estándar robusto HC1 del coeficiente. Guarda ' + c('[beta_mco, ee_hc1]') + '.</p>',
             ini="X = np.column_stack([uno, D])\nb_mco = mco(X, y)\ne = y - X @ b_mco\nXi = np.linalg.inv(X.T @ X)\nV = ...\n",
             sol="X = np.column_stack([uno, D])\nb_mco = mco(X, y)\ne = y - X @ b_mco\nXi = np.linalg.inv(X.T @ X)\nV = n / (n - 2) * Xi @ ((X * e[:, None] ** 2).T @ X) @ Xi\n",
             fin='resultado = [b_mco[1], np.sqrt(V[1, 1])]', pista='El sándwich con n/(n − 2).', orden=True),
        dict(texto='<p><b>Primera etapa.</b> Regresiona ' + c('estudia') + ' en ' + c('distancia_km') + ' con intercepto. Guarda ' + c('[pendiente, F]') + ', con ' + f('F=t^2') + ' del coeficiente de la distancia (errores clásicos).</p>',
             ini="Z = np.column_stack([uno, km])\ng = mco(Z, D)\nr1 = D - Z @ g\nee_g = ...\nF = ...\n",
             sol="Z = np.column_stack([uno, km])\ng = mco(Z, D)\nr1 = D - Z @ g\nee_g = np.sqrt(r1 @ r1 / (n - 2) * np.linalg.inv(Z.T @ Z)[1, 1])\nF = (g[1] / ee_g) ** 2\n",
             fin='resultado = [g[1], F]', pista='ee = √(σ̂² · [(ZᵀZ)⁻¹]₁₁) con σ̂² = Σr²/(n − 2).', orden=True),
        dict(texto='<p><b>Forma reducida</b> (' + c('log_ingreso') + ' en la distancia) y el estimador IV como su cociente con la primera etapa. Guarda ' + c('[pendiente_reducida, iv]') + '.</p>',
             ini="rf = ...\niv = ...\n", sol="rf = mco(Z, y)[1]\niv = rf / g[1]\n",
             fin='resultado = [rf, iv]', pista='mco(Z, y)[1] es la pendiente de la forma reducida.', orden=True),
        dict(texto='<p><b>MC2E con matrices</b> y su error estándar correcto (residuos ' + f(r'y-X\hat\beta') + ' con el ' + c('estudia') + ' real, versión robusta HC1: ' + f(r'(\hat X^\top\hat X)^{-1}\big(\sum\hat u_i^2\hat x_i\hat x_i^\top\big)(\hat X^\top\hat X)^{-1}') + ' por ' + f('n/(n-2)') + '). Guarda ' + c('[beta_iv, ee_iv]') + '.</p>',
             ini="Xh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)\nb_iv = np.linalg.solve(Xh.T @ X, Xh.T @ y)\nu = ...\nXhi = np.linalg.inv(Xh.T @ Xh)\nV_iv = ...\n",
             sol="Xh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)\nb_iv = np.linalg.solve(Xh.T @ X, Xh.T @ y)\nu = y - X @ b_iv\nXhi = np.linalg.inv(Xh.T @ Xh)\nV_iv = n / (n - 2) * Xhi @ ((Xh * u[:, None] ** 2).T @ Xh) @ Xhi\n",
             fin='resultado = [b_iv[1], np.sqrt(V_iv[1, 1])]', pista='u usa X (con D real); la "carne" del sándwich usa Xh.', orden=True),
        dict(texto='<p><b>Varios instrumentos.</b> Usa como instrumentos dummies de los cuartiles de la distancia (' + c('pd.qcut(km, 4, labels=False)') + ', omitiendo el primero) en vez de la distancia lineal. Guarda el ' + f(r'\hat\beta') + ' de MC2E. Si los dos instrumentos son válidos, deberían dar números parecidos.</p>',
             ini="q = pd.qcut(km, 4, labels=False)\nZq = np.column_stack([uno] + [(q == k).astype(float) for k in (1, 2, 3)])\nXhq = ...\nb_q = ...\n",
             sol="q = pd.qcut(km, 4, labels=False)\nZq = np.column_stack([uno] + [(q == k).astype(float) for k in (1, 2, 3)])\nXhq = Zq @ np.linalg.solve(Zq.T @ Zq, Zq.T @ X)\nb_q = np.linalg.solve(Xhq.T @ X, Xhq.T @ y)\n",
             fin='resultado = b_q[1]', pista='Igual que el paso anterior, con Zq en vez de Z.'),
        dict(texto='<p><b>¿Quiénes son los cumplidores?</b> Con el instrumento binario ' + c('cerca = km <= 10') + ', estima las proporciones de siempre tratados, nunca tratados y cumplidores. Guarda ' + c('[p_siempre, p_nunca, p_cumplidores]') + '.</p>',
             ini="cerca = km <= 10\np_s = ...\np_n = ...\np_c = ...\n",
             sol="cerca = km <= 10\np_s = D[~cerca].mean()\np_n = 1 - D[cerca].mean()\np_c = D[cerca].mean() - D[~cerca].mean()\n",
             fin='resultado = [p_s, p_n, p_c]', pista='Siempre: estudian aunque vivan lejos; nunca: no estudian aunque vivan cerca.', orden=True),
        dict(texto='<p><b>Resumen.</b> Guarda ' + c('[mco, iv_lineal, iv_cuartiles]') + ' redondeados a 3 decimales.</p>',
             ini="resumen = ...\n", sol="resumen = [round(b_mco[1], 3), round(b_iv[1], 3), round(b_q[1], 3)]\n",
             fin='resultado = resumen', pista='round(x, 3) para cada uno.', orden=True),
    ]),
], lab=True, fin='MCO da cerca de 0,47: sobreestima porque la habilidad sube a la vez la probabilidad de estudiar y el ingreso. La distancia es un instrumento fuerte (F de la primera etapa sobre 1.000) y MC2E da cerca de 0,33 con un error estándar cercano a 0,03, '
               'compatible con el 0,30 verdadero; los cuartiles dan un número parecido. Es un LATE: el efecto para quienes estudian si viven cerca y no si viven lejos, una cuarta parte de la muestra con el instrumento binario. '
               'La conclusión honesta agrega que todo descansa en que la distancia no afecte el ingreso por otro camino (vivir en una ciudad con universidad suele implicar mejores salarios), lo que se argumenta, no se prueba.')

S.lecciones += [c1, c2, c3, c4, c5, c6, c9, c7, c8, c10, c11, cc, lab]   # panel (c9) antes de eventos: los efectos fijos son prerrequisito
S.subtitulo = 'Resultados potenciales, grafos, matching, instrumentos, paneles, efectos heterogéneos y sensibilidad'
SECCION = S.ordenar()
