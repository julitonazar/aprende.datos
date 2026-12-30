"""Proyecto de ciencia de datos: del problema a producción, con experimentos, comunicación, equidad y privacidad."""
from sitio import (Ej, Lec, Seccion, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta, propuestos, check, control)

EST = "df = pd.read_csv('estudiantes.csv')\n"

# ============================================================ 1
l1 = Lec('problema', 'Del problema a la pregunta de datos', 'CRISP-DM, métricas de negocio, línea base y el umbral que minimiza el costo', 'Básico', [
    ideas('Un proyecto de datos parte de una <b>decisión</b> que alguien tiene que tomar, no de un modelo. Si no sabes qué decisión cambia con tu resultado, no hay proyecto.',
          'Hay que traducir el objetivo a una métrica medible, fijar una línea base y saber cuánto cuesta cada tipo de error.',
          'Con costos asimétricos, el umbral óptimo de un clasificador sale de la matriz de costos, no del 0,5.'),
    '<h3>CRISP-DM: el ciclo de un proyecto</h3>' + tabla(['fase', 'pregunta guía', 'entregable'], [
        ['1. Entender el negocio', '¿Qué decisión se quiere mejorar y cómo sabremos que mejoró?', 'objetivo, métrica de éxito, restricciones'],
        ['2. Entender los datos', '¿Qué datos hay, de dónde vienen y qué tan buenos son?', 'diccionario de datos, informe de calidad'],
        ['3. Preparar los datos', '¿Cómo llego a una tabla analizable sin fugas?', 'pipeline reproducible'],
        ['4. Modelar', '¿Qué método responde la pregunta?', 'modelo validado contra una línea base'],
        ['5. Evaluar', '¿Cumple el objetivo del negocio, no solo la métrica?', 'informe con incertidumbre y riesgos'],
        ['6. Desplegar', '¿Cómo se usa, se monitorea y se mantiene?', 'sistema en uso y plan de monitoreo']])
    + '<p>No es lineal: casi siempre se vuelve atrás (por ejemplo, de modelar a entender los datos). Lo importante es no saltarse la fase 1.</p>'
    '<h3>Tipos de pregunta</h3><ul><li><b>Descriptiva</b>: ¿qué pasó? (tablas, visualización)</li><li><b>Predictiva</b>: ¿qué va a pasar? (machine learning, validación)</li>'
    '<li><b>Causal</b>: ¿qué pasa si intervengo? (experimentos, inferencia causal)</li><li><b>Prescriptiva</b>: ¿qué conviene hacer? (optimización con lo anterior)</li></ul>'
    '<p>Confundirlas es el error más caro: un modelo predictivo excelente no dice qué pasaría si cambias una variable.</p>'
    + formula('Umbral óptimo con costos', r'\text{predecir positivo} \iff p(y=1\mid x) > t^* = \frac{C_{FP} - C_{TN}}{(C_{FP}-C_{TN}) + (C_{FN}-C_{TP})}',
              'Con costo cero para los aciertos queda ' + f(r't^* = \frac{C_{FP}}{C_{FP}+C_{FN}}') + '. Supone que las probabilidades están bien calibradas.')
    + deriv('Derivación del umbral', '<p>Para un caso con probabilidad ' + f('p') + ' de ser positivo, el costo esperado de cada decisión es:</p>'
        + F(r'\mathbb E[\text{costo}\mid\text{positivo}] = p\,C_{TP} + (1-p)\,C_{FP},\qquad \mathbb E[\text{costo}\mid\text{negativo}] = p\,C_{FN} + (1-p)\,C_{TN}.')
        + '<p>Conviene decir "positivo" cuando el primero es menor: ' + f(r'(1-p)(C_{FP}-C_{TN}) < p\,(C_{FN}-C_{TP})') + ', y despejando ' + f('p') + ' sale ' + f(r't^*') + '. '
          'Si no detectar a un estudiante en riesgo cuesta 9 veces más que una tutoría innecesaria, ' + f(r't^*=1/10') + ': hay que alertar con probabilidades bajas.</p>')
    + ojo('Una exactitud de 95 % puede ser pésima si el 95 % de los casos es de una clase. Antes de mostrar una métrica, calcula la <b>línea base</b> (la regla más simple) y compárala.'),
    Ej('<p>Un programa contacta estudiantes con riesgo de no postular. Una llamada innecesaria cuesta 1 y no contactar a quien no postulará cuesta 4 (aciertos sin costo). '
       'Calcula el umbral óptimo y el costo total en la prueba de una logística (entrenada con 70 %, ' + c('random_state=0') + ') usando ese umbral y usando 0,5. Guarda ' + c('[t_opt, costo_t_opt, costo_05]') + '.</p>',
       EST + """from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X = df[['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']]
y = 1 - df['postula']          # positivo = NO postula (lo que queremos detectar)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
C_FP, C_FN = 1, 4
def costo(t):
    pred = p >= t
    return C_FP * np.sum(pred & (y_te == 0)) + C_FN * np.sum(~pred & (y_te == 1))
t_opt = ...
resultado = [t_opt, costo(t_opt), costo(0.5)]""",
       EST + """from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X = df[['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']]
y = 1 - df['postula']          # positivo = NO postula (lo que queremos detectar)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
C_FP, C_FN = 1, 4
def costo(t):
    pred = p >= t
    return C_FP * np.sum(pred & (y_te == 0)) + C_FN * np.sum(~pred & (y_te == 1))
t_opt = C_FP / (C_FP + C_FN)
resultado = [t_opt, costo(t_opt), costo(0.5)]""",
       't* = C_FP / (C_FP + C_FN).', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Un banco evalúa créditos: aprobar a quien no paga cuesta 10 (pérdida), rechazar a quien sí pagaría cuesta 2 (ganancia perdida). Si el modelo estima la probabilidad de <b>no pago</b>, ¿desde qué probabilidad conviene rechazar?',
         'Positivo = no paga; rechazar = predecir positivo. ' + f(r'C_{FP}=2') + ' (rechazar a quien paga), ' + f(r'C_{FN}=10') + ' (aprobar a quien no paga): ' + f(r't^*=2/12\approx0{,}17') + '.'),
        ('Para cada caso, di si la pregunta es descriptiva, predictiva o causal: (a) ¿cuántos clientes compraron en marzo?; (b) ¿quién dejará de comprar el próximo mes?; (c) ¿un descuento de 10 % hace que vuelvan?',
         '(a) descriptiva; (b) predictiva; (c) causal: requiere un experimento o un diseño cuasiexperimental, no basta con un modelo predictivo.'),
        ('Un modelo para detectar fraude (0,5 % de los casos) tiene exactitud 99,4 %. ¿Es bueno? ¿Qué mirarías?',
         'La línea base "nunca es fraude" tiene 99,5 %: el modelo es peor. Hay que mirar precisión y recall de la clase fraude, la curva precisión-recall y el costo según la matriz de costos.'),
    ]),
    check([
        ('¿Qué fase de CRISP-DM se salta más seguido y por qué es grave?', 'La de entender el negocio: sin ella se optimiza una métrica que no cambia ninguna decisión.'),
        ('¿Por qué 0,5 no es un umbral "natural"?', 'Porque solo minimiza el costo si los dos errores cuestan lo mismo.'),
        ('¿Qué supuesto hace la fórmula del umbral óptimo?', 'Que las probabilidades del modelo están calibradas.'),
    ]),
])

# ============================================================ 2
l2 = Lec('calidad', 'Entender los datos y su calidad', 'Diccionario, validaciones, faltantes y sesgos de selección', 'Básico', [
    ideas('Antes de analizar, escribe un <b>diccionario de datos</b> (qué es cada columna, unidad, origen) y corre <b>validaciones</b> automáticas.',
          'Los faltantes y los errores casi nunca son al azar: el patrón dice algo del proceso que generó los datos.',
          'El sesgo de selección (quién quedó en los datos) puede invalidar cualquier conclusión, por bien hecho que esté el modelo.'),
    '<h3>Dimensiones de calidad</h3>' + tabla(['dimensión', 'pregunta', 'ejemplo de chequeo'], [
        ['completitud', '¿faltan valores?', 'porcentaje de faltantes por columna'], ['validez', '¿los valores tienen sentido?', 'puntaje PAES entre 100 y 1.000'],
        ['unicidad', '¿hay duplicados?', 'un email por cliente'], ['consistencia', '¿las tablas concuerdan?', 'ningún pedido antes del registro del cliente'],
        ['oportunidad', '¿están al día?', 'fecha máxima cercana a hoy'], ['representatividad', '¿representan a la población?', 'comparar con fuentes oficiales']])
    + '<h3>Mecanismos de datos faltantes</h3><ul><li><b>MCAR</b> (completamente al azar): faltar no depende de nada. Borrar filas solo pierde potencia.</li>'
      '<li><b>MAR</b> (al azar dado lo observado): depende de variables que sí ves. Se corrige modelando con esas variables (imputación múltiple, ponderación).</li>'
      '<li><b>MNAR</b> (no al azar): depende del propio valor que falta (por ejemplo, las personas con ingresos altos no los declaran). Ninguna técnica lo arregla sin supuestos adicionales.</li></ul>'
    + formula('Sesgo de selección (intuición)', r'\mathbb E[Y\mid S=1] \ne \mathbb E[Y] \quad\text{si } S \text{ (estar en los datos) depende de } Y',
              'Por ejemplo, estudiar el ingreso de egresados con quienes respondieron una encuesta: responden más los que les fue bien.')
    + ojo('No "limpies" sacando lo que no te gusta: cada fila borrada es una decisión que cambia la población. Documenta cada regla, cuántas filas afectó y por qué.'),
    Ej('<p>Escribe validaciones para la tabla de clientes y guarda un diccionario ' + c('{nombre_chequeo: número de filas que fallan}') + ' convertido a Series: '
       + c("'email_faltante'") + ', ' + c("'email_duplicado'") + ' (entre los emails no faltantes) y ' + c("'registro_futuro'") + ' (fecha de registro posterior a 2026-12-01).</p>',
       "c = pd.read_csv('clientes.csv', parse_dates=['fecha_registro'])\nchequeos = {\n    'email_faltante': ...,\n    'email_duplicado': ...,\n    'registro_futuro': ...,\n}\nresultado = pd.Series(chequeos)",
       "c = pd.read_csv('clientes.csv', parse_dates=['fecha_registro'])\nchequeos = {\n    'email_faltante': int(c['email'].isna().sum()),\n    'email_duplicado': int(c['email'].dropna().duplicated().sum()),\n    'registro_futuro': int((c['fecha_registro'] > '2026-12-01').sum()),\n}\nresultado = pd.Series(chequeos)",
       "c['email'].dropna().duplicated().sum() evita contar los faltantes como duplicados.", orden=True),
    Ej('<p>Consistencia entre tablas: cuenta los pedidos cuyo ' + c('cliente_id') + ' no existe en clientes y los pedidos con fecha anterior al registro de su cliente. Guarda ' + c('[huerfanos, antes_de_registro]') + '.</p>',
       "c = pd.read_csv('clientes.csv', parse_dates=['fecha_registro'])\np = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\nhuerfanos = ...\nm = p.merge(c, left_on='cliente_id', right_on='id', how='inner')\nantes = ...\nresultado = [huerfanos, antes]",
       "c = pd.read_csv('clientes.csv', parse_dates=['fecha_registro'])\np = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\nhuerfanos = int((~p['cliente_id'].isin(c['id'])).sum())\nm = p.merge(c, left_on='cliente_id', right_on='id', how='inner')\nantes = int((m['fecha'] < m['fecha_registro']).sum())\nresultado = [huerfanos, antes]",
       "~p['cliente_id'].isin(c['id']) marca los huérfanos.", orden=True),
    propuestos([
        ('En una encuesta de satisfacción, el 40 % no responde la pregunta de ingreso, y los que no responden tienden a tener más educación. ¿Qué mecanismo de faltantes es plausible? ¿Qué harías?',
         'MAR si el no responder depende de la educación (observada): imputar o ponderar usando educación y otras variables. Si además depende del propio ingreso, es MNAR: hacer análisis de sensibilidad con supuestos explícitos.'),
        ('Un hospital quiere predecir reingresos usando solo pacientes que volvieron al mismo hospital. ¿Qué sesgo hay?',
         'Selección: los reingresos en otros hospitales no se ven y se cuentan como "no reingresó". El modelo subestima el riesgo, sobre todo para quienes viven lejos o se atienden en otras redes.'),
        ('Propón 5 validaciones automáticas para la tabla de estudiantes y explica qué error real detectaría cada una.',
         'Por ejemplo: puntajes en rango (digitación), NEM coherente con el rango oficial, quintil entre 1 y 5 (códigos mal mapeados), id único (cargas duplicadas), proporción de faltantes por región estable entre cargas (fallas de integración).'),
    ]),
    check([
        ('¿Qué diferencia hay entre MAR y MNAR?', 'En MAR el faltar depende de lo observado; en MNAR, del propio valor que falta.'),
        ('¿Por qué conviene automatizar las validaciones?', 'Porque los datos cambian: cada carga nueva puede romper supuestos y nadie lo revisaría a mano.'),
        ('¿Qué sesgo tiene analizar solo a los clientes que siguen activos?', 'Sesgo de supervivencia: se excluye justo a quienes se fueron.'),
    ]),
])

# ============================================================ 3
l3 = Lec('fugas', 'Fugas de información y diseño de la validación', 'Fugas del objetivo, del preprocesamiento, temporales y por grupos', 'Básico', [
    ideas('Una <b>fuga</b> (leakage) es usar, al entrenar o validar, información que no estará disponible cuando el modelo se use. Produce métricas espectaculares que se desploman en producción.',
          'La validación tiene que imitar el uso real: si el modelo predice el futuro, se valida con el futuro; si se aplica a personas nuevas, con personas que no vio.'),
    tabla(['tipo de fuga', 'ejemplo', 'cómo evitarla'], [
        ['del objetivo', 'usar "número de tutorías tomadas" para predecir deserción, cuando las tutorías se asignan a quien ya está desertando', 'preguntar para cada variable: ¿la conozco al momento de decidir?'],
        ['del preprocesamiento', 'estandarizar o imputar con media de todos los datos antes de separar', 'todo dentro de un Pipeline ajustado solo en entrenamiento'],
        ['temporal', 'separar al azar datos de ventas y entrenar con el futuro para predecir el pasado', 'separar por fecha'],
        ['por grupo', 'filas de la misma persona en entrenamiento y prueba', 'GroupKFold / separar por persona'],
        ['por selección', 'elegir variables mirando la correlación con el objetivo en todos los datos', 'selección dentro de la validación cruzada']])
    + deriv('Por qué seleccionar variables antes de validar es una fuga', '<p>Con ' + f('p') + ' variables de ruido puro y ' + f('n') + ' observaciones, la correlación muestral de cada una con el objetivo tiene desviación cercana a ' + f(r'1/\sqrt n') + '. '
        'El máximo de ' + f('p') + ' de ellas crece como ' + f(r'\sqrt{2\log p/n}') + '. Si eliges las más correlacionadas en <b>todos</b> los datos y luego validas, la validación ve esas mismas correlaciones casuales y te dice que el modelo funciona, aunque no haya ninguna señal.</p>')
    + ojo('Sospecha de cualquier resultado "demasiado bueno". Un AUC de 0,99 en un problema humano difícil suele ser una fuga, no un descubrimiento.'),
    Ej('<p>Demuestra la fuga por selección: con 200 observaciones y 5.000 variables de <b>ruido</b> (' + c('rng = np.random.default_rng(0)') + '; primero ' + c('X') + ', después ' + c('y') + ' binaria), '
       'compara la exactitud por validación cruzada (5 particiones) de una logística con las 20 variables más correlacionadas elegidas (a) con todos los datos antes de validar y (b) dentro de cada partición con un Pipeline. Guarda ' + c('[exactitud_con_fuga, exactitud_correcta]') + '.</p>',
       """from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5000))
y = rng.integers(0, 2, 200)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
# (a) con fuga: selecciona con todos los datos
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)
con_fuga = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv).mean()
# (b) correcto: la selección va dentro del pipeline
modelo = ...
correcta = cross_val_score(modelo, X, y, cv=cv).mean()
resultado = [con_fuga, correcta]""",
       """from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5000))
y = rng.integers(0, 2, 200)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
# (a) con fuga: selecciona con todos los datos
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)
con_fuga = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv).mean()
# (b) correcto: la selección va dentro del pipeline
modelo = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
correcta = cross_val_score(modelo, X, y, cv=cv).mean()
resultado = [con_fuga, correcta]""",
       'make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)).', orden=True, rt=0.001, pkgs='scikit-learn'),
    '<p>Con fuga, un modelo sobre ruido puro "acierta" mucho más que al azar; bien hecho, queda cerca de 50 %, que es la verdad.</p>',
    Ej('<p>Validación temporal: con los pedidos no cancelados, cuenta pedidos por mes. Separa entrenamiento (meses hasta 2025-12) y prueba (desde 2026-01). Guarda ' + c('[meses_entrenamiento, meses_prueba, ultimo_mes_entrenamiento]') + ' (el último como texto ' + c("'AAAA-MM'") + ').</p>',
       "p = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\np = p[p['estado'] != 'cancelado']\nmes = p['fecha'].dt.strftime('%Y-%m')\nserie = mes.value_counts().sort_index()\ntr = ...\nte = ...\nresultado = [len(tr), len(te), tr.index.max()]",
       "p = pd.read_csv('pedidos.csv', parse_dates=['fecha'])\np = p[p['estado'] != 'cancelado']\nmes = p['fecha'].dt.strftime('%Y-%m')\nserie = mes.value_counts().sort_index()\ntr = serie[serie.index <= '2025-12']\nte = serie[serie.index >= '2026-01']\nresultado = [len(tr), len(te), tr.index.max()]",
       "Los meses en texto 'AAAA-MM' se pueden comparar como texto.", orden=True),
    propuestos([
        ('Un modelo predice si un paciente será hospitalizado usando, entre otras, "número de exámenes pedidos en la última semana". ¿Puede haber fuga? ¿Cómo lo verificarías?',
         'Sí, si los exámenes se piden porque ya se decidió hospitalizar o en la urgencia previa. Verificar la fecha de cada variable respecto del momento de decisión y revisar la importancia de esa variable: si domina, sospechar.'),
        ('Con ' + f('n=100') + ' y ' + f('p=10.000') + ' variables de ruido, estima la mayor correlación absoluta esperada con el objetivo usando ' + f(r'\sqrt{2\log p/n}') + '.',
         f(r'\sqrt{2\ln 10000/100} = \sqrt{0{,}184}\approx 0{,}43') + ': una correlación que parecería "fuerte" aparece solo por azar.'),
        ('Tienes 5 radiografías por paciente de 1.000 pacientes. ¿Cómo separas entrenamiento, validación y prueba? ¿Qué pasa si separas por imagen?',
         'Por paciente (GroupShuffleSplit/GroupKFold). Separando por imagen, el modelo reconoce al paciente (forma del tórax, marcas) y el desempeño se infla.'),
    ]),
    check([
        ('¿Qué pregunta detecta la mayoría de las fugas del objetivo?', '¿Esta variable está disponible en el momento en que se toma la decisión?'),
        ('¿Por qué el preprocesamiento va dentro del Pipeline?', 'Para que medias, escalas y vocabularios se aprendan solo del entrenamiento de cada partición.'),
        ('¿Cómo se valida un modelo de pronóstico?', 'Entrenando con el pasado y probando con el futuro (validación hacia adelante).'),
    ]),
])

# ============================================================ 4
l4 = Lec('potencia', 'Diseñar un experimento: tamaño de muestra y potencia', 'Error tipo I y II, efecto mínimo detectable y cuántos usuarios necesitas', 'Intermedio', [
    ideas('Antes de lanzar un experimento se decide cuántos datos hacen falta para detectar el efecto que importa. Sin eso, un "no significativo" no dice nada.',
          'La potencia es la probabilidad de detectar un efecto que de verdad existe; se suele pedir 80 %.',
          'Mirar los resultados todos los días y parar cuando sale significativo infla los falsos positivos.'),
    tabla(['', 'H₀ verdadera (no hay efecto)', 'H₁ verdadera (hay efecto)'], [['rechazas H₀', 'error tipo I (α)', 'acierto: potencia 1−β'], ['no rechazas', 'acierto', 'error tipo II (β)']])
    + formula('Tamaño de muestra por grupo (diferencia de medias)', r'n = \frac{2\sigma^2\,(z_{1-\alpha/2}+z_{1-\beta})^2}{\delta^2}',
              f(r'\delta') + ' es el efecto mínimo que te interesa detectar. Para proporciones, ' + f(r'\sigma^2\approx\bar p(1-\bar p)') + '.')
    + deriv('Derivación', '<p>El estimador ' + f(r'\hat\delta=\bar Y_1-\bar Y_0') + ' tiene error estándar ' + f(r'\sqrt{2\sigma^2/n}') + '. Se rechaza ' + f(r'H_0') + ' si ' + f(r'\hat\delta > z_{1-\alpha/2}\sqrt{2\sigma^2/n}') + ' (mirando la cola relevante). '
        'Si el efecto verdadero es ' + f(r'\delta') + ', ' + f(r'\hat\delta\sim\mathcal N(\delta,2\sigma^2/n)') + ' y la potencia es</p>'
        + F(r'1-\beta = P\Big(Z > z_{1-\alpha/2} - \frac{\delta}{\sqrt{2\sigma^2/n}}\Big) \;\Rightarrow\; \frac{\delta}{\sqrt{2\sigma^2/n}} = z_{1-\alpha/2}+z_{1-\beta}.')
        + '<p>Despejando ' + f('n') + ' queda la fórmula. Ojo con las escalas: el efecto entra al cuadrado. Detectar la mitad del efecto requiere <b>cuatro veces</b> más datos.</p>')
    + formula('Efecto mínimo detectable (dado n)', r'\mathrm{MDE} = (z_{1-\alpha/2}+z_{1-\beta})\sqrt{\frac{2\sigma^2}{n}}')
    + ojo('<b>Mirar y parar</b> ("peeking"): si revisas el valor p cada día y paras la primera vez que baja de 0,05, la tasa real de falsos positivos puede pasar de 20 %. O fijas el tamaño antes, o usas métodos secuenciales diseñados para mirar (con umbrales corregidos).'),
    Ej('<p>Una tienda convierte 6 % y quiere detectar un aumento a 7 % con ' + f(r'\alpha=0{,}05') + ' (dos colas) y potencia 80 %. Calcula ' + f('n') + ' por grupo con ' + f(r'\sigma^2=\bar p(1-\bar p)') + ', ' + f(r'\bar p') + ' el promedio de las dos tasas, y redondea hacia arriba. Guarda ese ' + f('n') + '.</p>',
       "from scipy import stats\np0, p1 = 0.06, 0.07\nalpha, potencia = 0.05, 0.80\nza, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(potencia)\npbar = (p0 + p1) / 2\nn = ...\nresultado = int(np.ceil(n))",
       "from scipy import stats\np0, p1 = 0.06, 0.07\nalpha, potencia = 0.05, 0.80\nza, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(potencia)\npbar = (p0 + p1) / 2\nn = 2 * pbar * (1 - pbar) * (za + zb) ** 2 / (p1 - p0) ** 2\nresultado = int(np.ceil(n))",
       'n = 2σ²(z_a + z_b)² / δ² con σ² = p̄(1 − p̄).', pkgs='scipy'),
    Ej('<p>El experimento del botón tuvo unos 4.000 usuarios por grupo con conversión de control 6,2 %. ¿Cuál era su efecto mínimo detectable (en puntos de proporción) con ' + f(r'\alpha=0{,}05') + ' y 80 % de potencia? Guarda el MDE.</p>',
       "from scipy import stats\nab = pd.read_csv('ab_boton.csv')\nn = ab['grupo'].value_counts().min()\np0 = ab.loc[ab['grupo'] == 'control', 'convirtio'].mean()\nza, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)\nmde = ...\nresultado = mde",
       "from scipy import stats\nab = pd.read_csv('ab_boton.csv')\nn = ab['grupo'].value_counts().min()\np0 = ab.loc[ab['grupo'] == 'control', 'convirtio'].mean()\nza, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)\nmde = (za + zb) * np.sqrt(2 * p0 * (1 - p0) / n)\nresultado = mde",
       'MDE = (z_a + z_b)·√(2σ²/n) con σ² = p₀(1 − p₀).', pkgs='scipy'),
    '<p>El MDE resulta mayor que el efecto observado (cerca de 1 punto): el experimento estaba <b>subdimensionado</b> para ese efecto. Por eso su intervalo incluía el cero: no es evidencia de que el botón no sirva.</p>',
    Ej('<p>Simula el problema de mirar y parar: 2.000 experimentos <b>sin efecto</b> (ambos grupos con conversión 10 %), que se revisan cada 200 usuarios por grupo hasta 4.000 con una prueba z, parando si ' + f('p<0{,}05') + '. '
       'Usa ' + c('rng = np.random.default_rng(0)') + ' y genera cada experimento completo de una vez (primero control, luego tratamiento, cada uno de forma ' + c('(2000, 4000)') + '). Guarda la fracción de experimentos con algún "significativo".</p>',
       """from scipy import stats
rng = np.random.default_rng(0)
A = rng.random((2000, 4000)) < 0.10
B = rng.random((2000, 4000)) < 0.10
cortes = np.arange(200, 4001, 200)
alguna = np.zeros(2000, bool)
for n in cortes:
    pa, pb = A[:, :n].mean(axis=1), B[:, :n].mean(axis=1)
    p = (pa + pb) / 2
    z = (pb - pa) / np.sqrt(p * (1 - p) * 2 / n)
    alguna |= ...
resultado = alguna.mean()""",
       """from scipy import stats
rng = np.random.default_rng(0)
A = rng.random((2000, 4000)) < 0.10
B = rng.random((2000, 4000)) < 0.10
cortes = np.arange(200, 4001, 200)
alguna = np.zeros(2000, bool)
for n in cortes:
    pa, pb = A[:, :n].mean(axis=1), B[:, :n].mean(axis=1)
    p = (pa + pb) / 2
    z = (pb - pa) / np.sqrt(p * (1 - p) * 2 / n)
    alguna |= 2 * stats.norm.sf(np.abs(z)) < 0.05
resultado = alguna.mean()""",
       'El valor p de dos colas es 2·sf(|z|); marca los experimentos donde alguna vez fue menor que 0,05.', rt=0.001, pkgs='scipy'),
    propuestos([
        ('Si quieres detectar un efecto la mitad de grande con la misma potencia y ' + f(r'\alpha') + ', ¿cuántos datos más necesitas? ¿Y para subir la potencia de 80 % a 90 %?',
         '4 veces más (el efecto entra al cuadrado). Para 90 %: ' + f(r'((1{,}96+1{,}28)/(1{,}96+0{,}84))^2\approx1{,}34') + ' veces más.'),
        ('Un experimento con potencia 20 % sale significativo. ¿Por qué hay que desconfiar del tamaño del efecto estimado?',
         'Con baja potencia, solo los resultados que por azar estimaron un efecto grande cruzan el umbral: el efecto publicado está inflado (maldición del ganador / error tipo M).'),
        ('Se prueban 10 variantes contra control con ' + f(r'\alpha=0{,}05') + ' cada una. ¿Cuál es la probabilidad de al menos un falso positivo si ninguna funciona? ¿Qué umbral pondría Bonferroni?',
         f(r'1-0{,}95^{10}\approx0{,}40') + '. Bonferroni: ' + f(r'0{,}05/10=0{,}005') + ' por comparación.'),
    ]),
    check([
        ('¿Qué es la potencia?', 'La probabilidad de rechazar H₀ cuando el efecto existe (1 − β).'),
        ('¿Un resultado no significativo prueba que no hay efecto?', 'No, sobre todo con baja potencia: puede haber un efecto que el experimento no podía detectar.'),
        ('¿Qué hace "mirar y parar" con los falsos positivos?', 'Los aumenta mucho por encima del α nominal.'),
    ]),
])

# ============================================================ 5
l5 = Lec('comunicar', 'Comunicar resultados con su incertidumbre', 'Del número al mensaje: intervalos, efectos en unidades del negocio y gráficos honestos', 'Intermedio', [
    ideas('Un resultado sin incertidumbre es incompleto: reporta intervalos y explica qué significan en la decisión.',
          'Traduce el efecto a las unidades del negocio (pesos, personas, horas), con su intervalo.',
          'El informe empieza por la conclusión y la recomendación; los detalles técnicos van después o en anexos.'),
    receta('Estructura de un informe de datos', ['<b>Conclusión y recomendación</b> en dos o tres frases, con el número clave y su intervalo.',
        '<b>Contexto</b>: la pregunta y por qué importa.', '<b>Datos y método</b>: lo justo para confiar en el resultado.',
        '<b>Resultados</b>: un gráfico principal y una tabla.', '<b>Limitaciones y riesgos</b>: qué podría estar mal y qué haría falta para saberlo.', '<b>Próximos pasos</b>.'])
    + formula('Propagar la incertidumbre al negocio', r'\Delta\text{ingreso} = N\cdot\Delta\text{gasto por usuario}\quad\Rightarrow\quad \mathrm{IC}(\Delta\text{ingreso}) = N\cdot\mathrm{IC}(\Delta\text{gasto})',
              'Si la transformación es más compleja (un cociente, un retorno sobre la inversión), el bootstrap entrega el intervalo sin fórmulas.')
    + deriv('Método delta: la varianza de una función de un estimador', '<p>Si ' + f(r'\hat\theta\approx\mathcal N(\theta,\sigma^2/n)') + ' y ' + f('g') + ' es derivable, por Taylor ' + f(r"g(\hat\theta)\approx g(\theta)+g'(\theta)(\hat\theta-\theta)") + ', así que</p>'
        + F(r"\mathrm{Var}\big(g(\hat\theta)\big)\approx g'(\theta)^2\,\frac{\sigma^2}{n}.")
        + '<p>Por ejemplo, para el retorno ' + f(r'g(\theta)=\theta/c') + ' con ' + f('c') + ' fijo, el error estándar se divide por ' + f('c') + '. Para cocientes de dos estimadores se usa la versión multivariada, o el bootstrap.</p>')
    + ojo('Evita los gráficos que mienten sin querer: ejes que no parten en cero en barras, áreas o volúmenes para comparar cantidades, demasiados decimales (falsa precisión) y promedios sin mostrar la dispersión.'),
    Ej('<p>La tienda tiene 200.000 visitantes al mes. Con el experimento del botón, estima el aumento de ingreso mensual por usar el botón nuevo y su intervalo de 95 % por bootstrap (2.000 repeticiones, ' + c('rng = np.random.default_rng(3)') + ', remuestreando primero tratamiento y luego control). Guarda ' + c('[estimacion, li, ls]') + ' en millones de pesos.</p>',
       """ab = pd.read_csv('ab_boton.csv')
g1 = ab.loc[ab['grupo'] == 'tratamiento', 'gasto'].to_numpy()
g0 = ab.loc[ab['grupo'] == 'control', 'gasto'].to_numpy()
N = 200_000
rng = np.random.default_rng(3)
difs = np.array([rng.choice(g1, len(g1)).mean() - rng.choice(g0, len(g0)).mean() for _ in range(2000)])
estimacion = ...
li, ls = ...
resultado = [estimacion, li, ls]""",
       """ab = pd.read_csv('ab_boton.csv')
g1 = ab.loc[ab['grupo'] == 'tratamiento', 'gasto'].to_numpy()
g0 = ab.loc[ab['grupo'] == 'control', 'gasto'].to_numpy()
N = 200_000
rng = np.random.default_rng(3)
difs = np.array([rng.choice(g1, len(g1)).mean() - rng.choice(g0, len(g0)).mean() for _ in range(2000)])
estimacion = N * (g1.mean() - g0.mean()) / 1e6
li, ls = N * np.percentile(difs, [2.5, 97.5]) / 1e6
resultado = [estimacion, li, ls]""",
       'Multiplica la diferencia de medias y los percentiles por N y divide por un millón.', orden=True, rt=0.02),
    propuestos([
        ('Reescribe este titular para que sea honesto: "El nuevo botón aumenta la conversión 17 %". Datos: de 6,2 % a 7,3 %, IC 95 % de la diferencia [−0,06; 2,1] puntos.',
         'Algo como: "El botón nuevo subió la conversión de 6,2 % a 7,3 %, pero con este tamaño de muestra el aumento podría ser de cero a 2 puntos; recomendamos extender la prueba". 17 % es relativo y omite la incertidumbre.'),
        ('Con el método delta, aproxima el error estándar de ' + f(r'\log\hat p') + ' si ' + f(r'\hat p=0{,}2') + ' con ' + f('n=400') + '.',
         f(r'\mathrm{EE}(\hat p)=\sqrt{0{,}2\cdot0{,}8/400}=0{,}02') + ' y ' + f(r"g'(p)=1/p=5") + ': ' + f(r'\mathrm{EE}(\log\hat p)\approx 0{,}1') + '.'),
        ('Tu gerente pide "un número, sin intervalos, que confunden". ¿Qué le respondes y cómo presentas la incertidumbre de forma simple?',
         'El número solo puede llevar a una decisión equivocada. Presentarlo como rango en palabras ("entre X e Y millones; lo más probable, Z") y con el peor caso razonable, que es lo que importa para decidir.'),
    ]),
    check([
        ('¿Qué va primero en un informe?', 'La conclusión y la recomendación.'),
        ('¿Cuándo conviene el bootstrap sobre fórmulas?', 'Cuando la cantidad es una función complicada de los datos o la distribución es muy asimétrica.'),
        ('¿Por qué "17 % más" puede engañar?', 'Porque es un cambio relativo sobre una base chica y omite la incertidumbre.'),
    ]),
])

# ============================================================ 6
l6 = Lec('reproducible', 'Reproducibilidad y buenas prácticas', 'Semillas, entornos, versiones, pipelines, pruebas y documentación de modelos', 'Intermedio', [
    ideas('Un resultado que no se puede reproducir no es un resultado. Otra persona (o tú en seis meses) debe poder obtener los mismos números.',
          'Se fija todo lo que cambia: datos (versión), código (git), entorno (versiones de librerías) y aleatoriedad (semillas).',
          'Documentar el modelo (para qué sirve, cómo se evaluó y sus límites) es parte del entregable.'),
    tabla(['qué fijar', 'cómo', 'qué pasa si no'], [
        ['código', 'git, con mensajes que expliquen el porqué', 'no sabes qué versión produjo el informe'],
        ['datos', 'copia inmutable o huella (hash) de cada versión', 'los datos cambian y los números también'],
        ['entorno', 'requirements.txt / environment.yml con versiones exactas', 'otra versión de pandas cambia un resultado'],
        ['aleatoriedad', 'random_state y generadores con semilla', 'cada corrida da otro número'],
        ['pasos', 'pipelines y scripts, no clics manuales', 'nadie sabe qué se hizo']])
    + formula('Huella de un archivo', r'h = \mathrm{SHA256}(\text{bytes del archivo})', 'Si cambia un solo byte, cambia la huella. Guardarla junto a cada resultado permite saber con qué datos se calculó.')
    + '<h3>Pruebas para ciencia de datos</h3><ul><li><b>De datos</b>: esquemas, rangos y unicidad (como en la lección de calidad).</li>'
      '<li><b>De código</b>: funciones de limpieza con casos chicos cuyo resultado conoces.</li><li><b>De modelo</b>: que le gane a la línea base y que no cambie más de lo esperado entre versiones.</li></ul>'
    '<h3>Fichas de modelo y de datos</h3><p>Una <b>ficha de modelo</b> (model card) resume: uso previsto y usos no previstos, datos de entrenamiento, métricas por subgrupo, limitaciones y consideraciones éticas. '
    'Una <b>ficha de datos</b> (datasheet) explica cómo se recolectaron los datos, quién está y quién falta, y cómo se pueden usar.</p>'
    + ojo('"En mi computador funciona" no es reproducibilidad. La prueba real es correr todo desde cero en una máquina limpia.'),
    Ej('<p>Calcula la huella SHA-256 del archivo ' + c('estudiantes.csv') + ' (los bytes tal como están) y guarda sus primeros 12 caracteres.</p>',
       "import hashlib\nwith open('estudiantes.csv', 'rb') as fh:\n    datos = fh.read()\nhuella = ...\nresultado = huella[:12]",
       "import hashlib\nwith open('estudiantes.csv', 'rb') as fh:\n    datos = fh.read()\nhuella = hashlib.sha256(datos).hexdigest()\nresultado = huella[:12]",
       'hashlib.sha256(datos).hexdigest()'),
    Ej('<p>Escribe una función de limpieza y su <b>prueba</b>: ' + c('limpiar_comuna(s)') + ' debe quitar espacios al inicio y al final, pasar a título y unificar "Nunoa" con "Ñuñoa". '
       'Guarda la lista de resultados para los casos de prueba.</p>',
       "def limpiar_comuna(s):\n    s = ...\n    return {'Nunoa': 'Ñuñoa'}.get(s, s)\ncasos = ['  santiago', 'LAS CONDES ', 'nunoa', 'Ñuñoa']\nresultado = [limpiar_comuna(x) for x in casos]\nassert resultado[2] == resultado[3], 'Ñuñoa debería quedar igual escrita de las dos formas'",
       "def limpiar_comuna(s):\n    s = s.strip().title()\n    return {'Nunoa': 'Ñuñoa'}.get(s, s)\ncasos = ['  santiago', 'LAS CONDES ', 'nunoa', 'Ñuñoa']\nresultado = [limpiar_comuna(x) for x in casos]\nassert resultado[2] == resultado[3], 'Ñuñoa debería quedar igual escrita de las dos formas'",
       's.strip().title()', orden=True),
    propuestos([
        ('Un compañero entrega un notebook con celdas ejecutadas en desorden y un número final. ¿Qué tres cosas pedirías para confiar en él?',
         'Que se pueda correr de arriba abajo desde cero (reiniciar y ejecutar todo), las versiones de librerías y la versión o huella de los datos usados; idealmente, el código en git.'),
        ('Escribe la sección "limitaciones" de una ficha para el modelo del laboratorio de clasificación (predecir quién no postula).',
         'Por ejemplo: entrenado con datos sintéticos; no evaluado en otras cohortes; desempeño distinto por dependencia y quintil; predice, no explica causas; no debe usarse para negar apoyos, solo para ofrecerlos; requiere revisar calibración antes de usar el umbral.'),
    ]),
    check([
        ('¿Qué cuatro cosas hay que fijar para reproducir un resultado?', 'Código, datos, entorno y aleatoriedad.'),
        ('¿Para qué sirve la huella de un archivo?', 'Para saber exactamente con qué versión de los datos se calculó algo.'),
        ('¿Qué incluye una ficha de modelo?', 'Uso previsto, datos, métricas por subgrupo, limitaciones y consideraciones éticas.'),
    ]),
])

# ============================================================ 7
l7 = Lec('produccion', 'Del modelo a producción: monitoreo y deriva', 'Cambios en los datos, el índice de estabilidad poblacional y cuándo reentrenar', 'Avanzado', [
    ideas('Un modelo en uso se degrada porque el mundo cambia. Hay que monitorear los <b>datos de entrada</b>, las <b>predicciones</b> y, cuando llega, el <b>resultado real</b>.',
          'Se distingue el cambio en las variables (' + f('p(x)') + ', deriva de covariables) del cambio en la relación (' + f(r'p(y\mid x)') + ', deriva de concepto).',
          'El índice de estabilidad poblacional (PSI) y la prueba de Kolmogorov–Smirnov son herramientas simples para detectar deriva.'),
    formula('Índice de estabilidad poblacional', r'\mathrm{PSI} = \sum_{b=1}^{B}(a_b - e_b)\,\ln\frac{a_b}{e_b}',
            f('e_b') + ' y ' + f('a_b') + ' son las proporciones en el tramo ' + f('b') + ' en la referencia (entrenamiento) y en los datos actuales. Regla práctica: menos de 0,1 estable; 0,1 a 0,25 vigilar; más de 0,25 cambio importante.')
    + deriv('El PSI es una KL simétrica', '<p>Sumando las dos direcciones de la KL entre las distribuciones por tramos:</p>'
        + F(r'D_{\mathrm{KL}}(a\Vert e)+D_{\mathrm{KL}}(e\Vert a) = \sum_b a_b\ln\frac{a_b}{e_b} + \sum_b e_b\ln\frac{e_b}{a_b} = \sum_b(a_b-e_b)\ln\frac{a_b}{e_b} = \mathrm{PSI}.')
        + '<p>Por eso es siempre ' + f(r'\ge0') + ' y vale 0 solo si las distribuciones por tramos coinciden.</p>')
    + tabla(['tipo de cambio', 'qué cambia', 'ejemplo', 'cómo se detecta'], [
        ['covariables', f('p(x)'), 'llegan más estudiantes de una región', 'PSI/KS sobre cada variable, sin esperar etiquetas'],
        ['etiquetas', f('p(y)'), 'sube la tasa de postulación general', 'tasa de positivos predicha vs observada'],
        ['concepto', f(r'p(y\mid x)'), 'una nueva beca cambia quién postula con igual perfil', 'solo con etiquetas: caída de la métrica, calibración']])
    + ojo('Una alarma de deriva no implica reentrenar de inmediato: primero se investiga la causa (¿cambió el mundo o se rompió una integración de datos?). Muchas "derivas" son errores de carga.'),
    Ej('<p>Implementa el PSI con 10 tramos definidos por los <b>deciles de la referencia</b>. Referencia: ' + c('paes_lec') + ' de los estudiantes; actual: los mismos puntajes con 25 y con 50 puntos menos (una prueba más difícil). '
       'Guarda ' + c('[psi_igual, psi_25, psi_50]') + ' (el primero comparando la referencia consigo misma). Usa un piso de ' + f(r'10^{-6}') + ' para las proporciones.</p>',
       EST + """ref = df['paes_lec'].to_numpy(float)
def psi(ref, act, B=10):
    cortes = np.quantile(ref, np.linspace(0, 1, B + 1))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.histogram(ref, cortes)[0] / len(ref)
    a = np.histogram(act, cortes)[0] / len(act)
    e, a = np.maximum(e, 1e-6), np.maximum(a, 1e-6)
    return ...
resultado = [psi(ref, ref), psi(ref, ref - 25), psi(ref, ref - 50)]""",
       EST + """ref = df['paes_lec'].to_numpy(float)
def psi(ref, act, B=10):
    cortes = np.quantile(ref, np.linspace(0, 1, B + 1))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.histogram(ref, cortes)[0] / len(ref)
    a = np.histogram(act, cortes)[0] / len(act)
    e, a = np.maximum(e, 1e-6), np.maximum(a, 1e-6)
    return np.sum((a - e) * np.log(a / e))
resultado = [psi(ref, ref), psi(ref, ref - 25), psi(ref, ref - 50)]""",
       'Σ (a − e)·ln(a/e).', orden=True, rt=-1e-6),
    '<p>Un corrimiento de 25 puntos (un cuarto de desviación) queda bajo 0,1; uno de 50 ya pasa 0,25. El PSI sirve para alertar, pero el umbral es una convención: lo que importa es si el cambio afecta las decisiones.</p>',
    Ej('<p>Deriva de concepto: entrena una logística para ' + c('postula') + ' con ' + c("['nem', 'paes_lec']") + ' en los datos originales. Luego simula un cambio en la relación: '
       'en los datos "nuevos", postula quien tiene ' + c('asistencia > 90') + ' (por ejemplo, porque una beca nueva lo exige). Guarda ' + c('[AUC original, AUC en los datos nuevos]') + ' evaluando en los mismos estudiantes.</p>',
       EST + """from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
X = df[['nem', 'paes_lec']]
m = LogisticRegression(max_iter=1000).fit(X, df['postula'])
p = m.predict_proba(X)[:, 1]
y_nuevo = ...
resultado = [roc_auc_score(df['postula'], p), roc_auc_score(y_nuevo, p)]""",
       EST + """from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
X = df[['nem', 'paes_lec']]
m = LogisticRegression(max_iter=1000).fit(X, df['postula'])
p = m.predict_proba(X)[:, 1]
y_nuevo = (df['asistencia'] > 90).astype(int)
resultado = [roc_auc_score(df['postula'], p), roc_auc_score(y_nuevo, p)]""",
       "(df['asistencia'] > 90).astype(int)", orden=True, pkgs='scikit-learn'),
    '<p>Aquí las variables no cambiaron (el PSI sería 0), pero la relación sí: la deriva de concepto solo se ve cuando llegan las etiquetas.</p>',
    propuestos([
        ('Calcula el PSI a mano para 3 tramos con ' + f(r'e=(0{,}3;\ 0{,}4;\ 0{,}3)') + ' y ' + f(r'a=(0{,}2;\ 0{,}4;\ 0{,}4)') + '. ¿Está estable?',
         f(r'(0{,}2-0{,}3)\ln\frac{0{,}2}{0{,}3} + 0 + (0{,}4-0{,}3)\ln\frac{0{,}4}{0{,}3} = 0{,}0405+0{,}0288\approx0{,}069') + ': bajo 0,1, estable.'),
        ('Diseña un plan de monitoreo para el modelo que detecta estudiantes en riesgo: qué mides, cada cuánto, qué umbrales y qué haces si se activan.',
         'Semanal: PSI de cada variable y de la probabilidad predicha (umbral 0,25), tasa de faltantes. Al cerrar el proceso de postulación (anual): AUC, calibración y métricas por subgrupo contra la línea base. Si se activa: revisar integraciones, luego causas reales, y reentrenar con datos recientes validando en el período más nuevo.'),
        ('¿Por qué una caída de la métrica en producción puede deberse a que el modelo funciona (por ejemplo, porque la intervención cambia el resultado)?',
         'Si el modelo dispara tutorías y las tutorías evitan la deserción, los casos marcados ya no desertan: la etiqueta observada contradice la predicción aunque el modelo acertó. Medir el desempeño exige un grupo de control sin intervención o tener en cuenta la intervención.'),
    ]),
    check([
        ('¿Qué deriva se puede detectar sin etiquetas?', 'La de covariables (y la de las predicciones).'),
        ('¿Qué relación tiene el PSI con la KL?', 'Es la suma de la KL en las dos direcciones entre las distribuciones por tramos.'),
        ('¿Qué hay que revisar antes de reentrenar ante una alarma?', 'Si es un cambio real o un error en la carga de datos.'),
    ]),
])

# ============================================================ 8 equidad
l8 = Lec('equidad', 'Equidad algorítmica', 'Métricas de equidad por grupo, por qué no se pueden cumplir todas y qué hacer', 'Avanzado', [
    ideas('Un modelo puede funcionar bien en promedio y mal para un grupo. Hay que medir el desempeño <b>por subgrupo</b>.',
          'Las definiciones de equidad (paridad demográfica, igualdad de oportunidades, calibración por grupo) responden a ideas distintas de justicia y, en general, no se pueden cumplir todas a la vez.',
          'Sacar la variable sensible del modelo no basta: otras variables la representan.'),
    tabla(['criterio', 'exige', 'en palabras'], [
        ['paridad demográfica', f(r'P(\hat Y=1\mid A=a) = P(\hat Y=1\mid A=b)'), 'misma tasa de selección en cada grupo'],
        ['igualdad de oportunidades', f(r'P(\hat Y=1\mid Y=1,A=a) = P(\hat Y=1\mid Y=1,A=b)'), 'misma tasa de verdaderos positivos'],
        ['probabilidades igualadas', 'igual TPR y FPR entre grupos', 'mismos errores en ambos sentidos'],
        ['calibración por grupo', f(r'P(Y=1\mid \hat p=s, A=a) = s') + ' para todo grupo', 'un 70 % significa lo mismo en cada grupo']])
    + deriv('Por qué no se pueden tener calibración y errores iguales a la vez', '<p>Para un clasificador binario en un grupo con prevalencia ' + f('p') + ', valor predictivo positivo PPV, tasa de falsos negativos FNR y de falsos positivos FPR, se cumple la identidad (Chouldechova, 2017):</p>'
        + F(r'\mathrm{FPR} = \frac{p}{1-p}\cdot\frac{1-\mathrm{PPV}}{\mathrm{PPV}}\cdot(1-\mathrm{FNR}).')
        + '<p>Sale de escribir ' + f(r'\mathrm{PPV} = \frac{p\,\mathrm{TPR}}{p\,\mathrm{TPR}+(1-p)\mathrm{FPR}}') + ' y despejar FPR. Si dos grupos tienen <b>distinta prevalencia</b> ' + f('p') + ' y el modelo tiene igual PPV (una forma de calibración) e igual FNR, la identidad obliga a que sus FPR sean distintos. '
          'Solo con prevalencias iguales o un clasificador perfecto se cumplen todos. Elegir qué criterio priorizar es una decisión ética y del contexto, no técnica.</p>')
    + ojo('Quitar "sexo" o "comuna" del modelo no elimina la discriminación: el colegio, el puntaje o la dirección pueden actuar como sustitutos. Para auditar equidad <b>necesitas</b> la variable sensible (al menos para medir).'),
    Ej('<p>Con el modelo del laboratorio (logística para ' + c('postula') + ' con quintil, asistencia, preu, nem y paes_lec; 70/30, ' + c('random_state=0') + ', umbral 0,5), calcula en la prueba, para cada ' + c('dependencia') + ', '
       'la tasa de selección (predecir que postula) y la tasa de verdaderos positivos. Guarda un DataFrame con índice dependencia y columnas ' + c('seleccion') + ' y ' + c('tpr') + '.</p>',
       EST + """from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
cols = ['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']
tr, te = train_test_split(df, test_size=0.3, random_state=0, stratify=df['postula'])
m = LogisticRegression(max_iter=1000).fit(tr[cols], tr['postula'])
te = te.assign(pred=m.predict(te[cols]))
por_grupo = te.groupby('dependencia').apply(lambda g: pd.Series({
    'seleccion': ...,
    'tpr': ...,
}))
resultado = por_grupo""",
       EST + """from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
cols = ['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']
tr, te = train_test_split(df, test_size=0.3, random_state=0, stratify=df['postula'])
m = LogisticRegression(max_iter=1000).fit(tr[cols], tr['postula'])
te = te.assign(pred=m.predict(te[cols]))
por_grupo = te.groupby('dependencia').apply(lambda g: pd.Series({
    'seleccion': g['pred'].mean(),
    'tpr': g.loc[g['postula'] == 1, 'pred'].mean(),
}))
resultado = por_grupo""",
       "Selección: g['pred'].mean(). TPR: el promedio de pred entre los que sí postulan.", rt=0.001, pkgs='scikit-learn'),
    Ej('<p>Verifica la identidad de Chouldechova con números: un grupo tiene prevalencia 0,3, PPV 0,6 y FNR 0,2. Calcula su FPR con la fórmula y comprueba construyendo la matriz de confusión para 1.000 personas. Guarda ' + c('[fpr_formula, fpr_matriz]') + '.</p>',
       "n, p, ppv, fnr = 1000, 0.3, 0.6, 0.2\nfpr_formula = ...\npos = n * p\ntp = pos * (1 - fnr)\nfp = tp * (1 - ppv) / ppv\nneg = n - pos\nfpr_matriz = fp / neg\nresultado = [fpr_formula, fpr_matriz]",
       "n, p, ppv, fnr = 1000, 0.3, 0.6, 0.2\nfpr_formula = p / (1 - p) * (1 - ppv) / ppv * (1 - fnr)\npos = n * p\ntp = pos * (1 - fnr)\nfp = tp * (1 - ppv) / ppv\nneg = n - pos\nfpr_matriz = fp / neg\nresultado = [fpr_formula, fpr_matriz]",
       'p/(1 − p) · (1 − PPV)/PPV · (1 − FNR).', orden=True),
    propuestos([
        ('Dos grupos tienen prevalencias 0,2 y 0,4. Si el modelo tiene PPV 0,5 y FNR 0,3 en ambos, calcula el FPR de cada grupo. ¿Es "justo"?',
         'Grupo 1: ' + f(r'\frac{0{,}2}{0{,}8}\cdot1\cdot0{,}7=0{,}175') + '. Grupo 2: ' + f(r'\frac{0{,}4}{0{,}6}\cdot1\cdot0{,}7\approx0{,}467') + '. Cumple un criterio (PPV y FNR iguales) y viola otro (FPR): depende de qué error importa más en el contexto.'),
        ('¿En qué contexto priorizarías igualdad de oportunidades sobre paridad demográfica? Da un ejemplo y argumenta.',
         'Cuando la decisión es un beneficio que debería llegar a todos los que lo necesitan por igual (por ejemplo, ofrecer tutorías a quienes están en riesgo): importa que la tasa de detección entre los que sí lo necesitan sea igual entre grupos, no que se seleccione la misma proporción de cada grupo.'),
        ('Explica cómo una variable aparentemente neutra (la comuna) puede volver discriminatorio un modelo que no usa la variable sensible.',
         'Si la comuna está correlacionada con nivel socioeconómico u origen, el modelo aprende esa relación y reproduce diferencias históricas aunque la variable sensible no esté: la comuna actúa como sustituto.'),
    ]),
    check([
        ('¿Qué exige la igualdad de oportunidades?', 'Igual tasa de verdaderos positivos entre grupos.'),
        ('¿Por qué no se pueden cumplir todos los criterios a la vez?', 'Porque con prevalencias distintas, la identidad entre PPV, FNR y FPR obliga a que alguno difiera.'),
        ('¿Por qué se necesita la variable sensible para auditar?', 'Para poder medir el desempeño por grupo.'),
    ]),
])

# ============================================================ 9 privacidad
l9 = Lec('privacidad', 'Privacidad de datos', 'Reidentificación, k-anonimato y privacidad diferencial con el mecanismo de Laplace', 'Avanzado', [
    ideas('Quitar nombres y RUT no anonimiza: combinaciones de atributos (comuna, fecha de nacimiento, sexo) identifican a muchas personas.',
          'El <b>k-anonimato</b> exige que cada combinación de atributos cuasi-identificadores la compartan al menos ' + f('k') + ' personas.',
          'La <b>privacidad diferencial</b> da una garantía matemática: el resultado casi no cambia si se agrega o quita a una persona. Se logra agregando ruido calibrado.'),
    '<p>Sweeney mostró en los años 90 que código postal, fecha de nacimiento y sexo bastaban para identificar a la mayoría de los estadounidenses. Por eso se habla de <b>cuasi-identificadores</b>: atributos inocentes que, combinados, señalan a una persona. '
    'En Chile, la Ley 21.719 (publicada en 2024) moderniza la protección de datos personales: conviene conocerla antes de trabajar con datos de personas.</p>'
    + formula('Privacidad diferencial (ε-DP)', r'P\big(M(D)\in S\big) \le e^{\varepsilon}\,P\big(M(\tilde{D})\in S\big)\quad\text{para todo } S \text{ y todo par } D, \tilde{D} \text{ que difieren en una persona}',
              'Un ' + f(r'\varepsilon') + ' chico (por ejemplo 0,1 a 1) da más privacidad y más ruido.')
    + formula('Mecanismo de Laplace', r'M(D) = f(D) + \mathrm{Laplace}\Big(0,\ \frac{\Delta f}{\varepsilon}\Big),\qquad \Delta f = \max_{D\sim \tilde{D}}|f(D)-f(\tilde{D})|',
              'Para un conteo, ' + f(r'\Delta f = 1') + ': agregar o quitar una persona cambia el conteo en a lo más 1.')
    + deriv('Por qué el mecanismo de Laplace cumple ε-DP', '<p>La densidad de ' + f('M(D)') + ' en ' + f('y') + ' es ' + f(r'\frac{\varepsilon}{2\Delta f}e^{-\varepsilon|y-f(D)|/\Delta f}') + '. El cociente para dos bases vecinas es</p>'
        + F(r'\frac{e^{-\varepsilon|y-f(D)|/\Delta f}}{e^{-\varepsilon|y-f(\tilde{D})|/\Delta f}} = e^{\varepsilon(|y-f(\tilde{D})|-|y-f(D)|)/\Delta f} \le e^{\varepsilon|f(D)-f(\tilde{D})|/\Delta f}\le e^{\varepsilon},')
        + '<p>usando la desigualdad triangular. Integrando sobre cualquier conjunto ' + f('S') + ' se obtiene la definición. Además, si se publican ' + f('k') + ' resultados con ' + f(r'\varepsilon_1,\dots,\varepsilon_k') + ', la garantía total es ' + f(r'\sum\varepsilon_i') + ' (composición): cada consulta "gasta" presupuesto de privacidad.</p>')
    + ojo('Los datos sintéticos no son privados por arte de magia: un generador puede memorizar registros reales. Hay que evaluarlo (ver la lección de evaluación de modelos generativos) o entrenarlo con privacidad diferencial.'),
    Ej('<p>¿Qué tan anónima es la tabla de estudiantes si se publican ' + c("['comuna', 'sexo', 'quintil']") + '? Calcula el ' + f('k') + ' (tamaño del grupo más chico) y cuántos estudiantes están en grupos de menos de 5. Guarda ' + c('[k, en_riesgo]') + '.</p>',
       EST + "qi = ['comuna', 'sexo', 'quintil']\ntam = df.groupby(qi)['id'].transform('size')\nk = ...\nen_riesgo = ...\nresultado = [k, en_riesgo]",
       EST + "qi = ['comuna', 'sexo', 'quintil']\ntam = df.groupby(qi)['id'].transform('size')\nk = int(tam.min())\nen_riesgo = int((tam < 5).sum())\nresultado = [k, en_riesgo]",
       'tam tiene, para cada fila, el tamaño de su grupo.', orden=True),
    Ej('<p>Publica con privacidad diferencial el número de estudiantes que postulan en cada región (' + f(r'\varepsilon=0{,}5') + '): a cada conteo agrégale ruido de Laplace con escala ' + f(r'1/\varepsilon') + '. '
       'Repite 2.000 veces (' + c('rng = np.random.default_rng(0)') + ', una matriz de ruido de forma ' + c('(2000, regiones)') + ') y guarda ' + c('[error absoluto medio, error relativo medio en la región más chica]') + '.</p>',
       EST + "conteo = df[df['postula'] == 1].groupby('region').size().sort_values()\neps = 0.5\nrng = np.random.default_rng(0)\nruido = ...\npublicado = conteo.to_numpy() + ruido\nerr_abs = np.abs(publicado - conteo.to_numpy()).mean()\nerr_rel_chica = (np.abs(publicado[:, 0] - conteo.iloc[0]) / conteo.iloc[0]).mean()\nresultado = [err_abs, err_rel_chica]",
       EST + "conteo = df[df['postula'] == 1].groupby('region').size().sort_values()\neps = 0.5\nrng = np.random.default_rng(0)\nruido = rng.laplace(0, 1 / eps, size=(2000, len(conteo)))\npublicado = conteo.to_numpy() + ruido\nerr_abs = np.abs(publicado - conteo.to_numpy()).mean()\nerr_rel_chica = (np.abs(publicado[:, 0] - conteo.iloc[0]) / conteo.iloc[0]).mean()\nresultado = [err_abs, err_rel_chica]",
       'rng.laplace(0, 1/eps, size=(2000, len(conteo))).', orden=True, rt=0.001),
    '<p>El error absoluto medio es cercano a ' + f(r'1/\varepsilon=2') + ' (la media del valor absoluto de una Laplace es su escala) y no depende del tamaño del grupo: en los grupos grandes casi no se nota, en los chicos sí. Esa es la tensión central entre privacidad y utilidad.</p>',
    propuestos([
        ('Una consulta calcula el promedio de un puntaje acotado en ' + f('[0, 1000]') + ' sobre ' + f('n') + ' personas. ¿Cuál es su sensibilidad? ¿Qué escala de Laplace usarías con ' + f(r'\varepsilon=1') + ' y ' + f('n=500') + '?',
         'Cambiar una persona mueve el promedio a lo más ' + f(r'1000/n') + '. Con ' + f('n=500') + ', ' + f(r'\Delta f=2') + ' y escala ' + f(r'2/1=2') + ' puntos.'),
        ('Muestra que el k-anonimato no protege si todos en un grupo comparten el atributo sensible (ataque de homogeneidad), y propón un criterio adicional.',
         'Si los 5 de un grupo tienen el mismo diagnóstico, saber que alguien está en el grupo revela su diagnóstico. ' + f(r'\ell') + '-diversidad exige al menos ' + f(r'\ell') + ' valores distintos del atributo sensible por grupo.'),
        ('Se publican 10 estadísticas de la misma base, cada una con ' + f(r'\varepsilon=0{,}3') + '. ¿Cuál es la garantía total? ¿Qué implica para un instituto de estadísticas?',
         f(r'\varepsilon_{\text{total}}=3') + '. Hay que administrar un presupuesto de privacidad: decidir de antemano qué se publica y cuánto ruido lleva cada tabla.'),
    ]),
    check([
        ('¿Qué es un cuasi-identificador?', 'Un atributo que solo no identifica, pero combinado con otros sí (comuna, sexo, fecha de nacimiento).'),
        ('¿De qué depende la escala del ruido de Laplace?', 'De la sensibilidad de la consulta dividida por ε.'),
        ('¿Por qué el ruido afecta más a los grupos chicos?', 'Porque el ruido tiene el mismo tamaño absoluto y es grande en proporción a un conteo chico.'),
    ]),
])

lc = Lec('controles-proy', 'Problemas tipo control', 'Casos integradores con pauta completa', 'Avanzado', [
    '<p>Casos que mezclan varias lecciones, como en una evaluación. Resuélvelos por escrito antes de abrir la pauta.</p>',
    control('Caso 1: alerta temprana de deserción',
        '<p>Una universidad quiere un modelo que, a fines del primer semestre, avise qué estudiantes podrían desertar para ofrecerles apoyo. Hay datos de 5 cohortes.</p>'
        '<ol type="a"><li>¿Cómo separarías entrenamiento, validación y prueba? Justifica.</li><li>Nombra dos variables con riesgo de fuga y por qué.</li>'
        '<li>Una tutoría cuesta 1 y una deserción no detectada cuesta 6. ¿Qué umbral usarías?</li><li>¿Qué medirías por subgrupo y por qué?</li></ol>',
        '<ol type="a"><li>Por cohorte: entrenar con las 3 primeras, validar con la cuarta, probar una vez con la quinta. Así se imita predecir una cohorte nueva y se evitan fugas temporales.</li>'
        '<li>"Inscribió ramos del segundo semestre" (se conoce después de la fecha de decisión y casi define la deserción) y "derivado a apoyo psicológico en el año" (puede ocurrir después de la alerta).</li>'
        '<li>' + f(r't^*=1/(1+6)\approx0{,}14') + ', suponiendo probabilidades calibradas (verificarlo en validación).</li>'
        '<li>Tasa de verdaderos positivos y calibración por quintil, vía de ingreso y sexo: el apoyo debe llegar por igual a quienes lo necesitan (igualdad de oportunidades) y la probabilidad debe significar lo mismo en cada grupo.</li></ol>'),
    control('Caso 2: dimensionar y leer un experimento',
        '<p>Un municipio quiere probar si un recordatorio por mensaje reduce las inasistencias a controles de salud (hoy 20 %). Le interesa detectar una baja a 17 %.</p>'
        '<ol type="a"><li>¿Cuántas personas por grupo necesita con ' + f(r'\alpha=0{,}05') + ' y potencia 80 %?</li><li>Solo puede enrolar 1.000 por grupo. ¿Cuál es su MDE?</li>'
        '<li>Con 1.000 por grupo sale 18,5 % contra 20 %, ' + f('p=0{,}39') + '. ¿Qué concluyes y qué recomiendas?</li></ol>',
        '<ol type="a"><li>' + f(r'\bar p=0{,}185') + ', ' + f(r'n = 2\cdot0{,}185\cdot0{,}815\cdot(1{,}96+0{,}84)^2/0{,}03^2\approx 2.627') + ' por grupo.</li>'
        '<li>' + f(r'\mathrm{MDE}=2{,}80\sqrt{2\cdot0{,}2\cdot0{,}8/1000}\approx 0{,}050') + ': 5 puntos.</li>'
        '<li>No hay evidencia suficiente, pero tampoco evidencia de que no funcione: el experimento solo podía detectar efectos de 5 puntos. Reportar el intervalo (aproximadamente de −4,9 a +1,9 puntos), y si el mensaje es barato, extender el piloto o juntar datos de otros centros.</li></ol>'),
    control('Caso 3: publicar datos de salud',
        '<p>Un servicio de salud quiere publicar una tabla de hospitalizaciones por comuna, sexo, tramo de edad (5 años) y diagnóstico para que investigadores la usen.</p>'
        '<ol type="a"><li>¿Qué riesgos de reidentificación ves?</li><li>Propón dos estrategias de protección y su costo en utilidad.</li><li>Si se publicaran conteos con privacidad diferencial (' + f(r'\varepsilon=1') + ' por tabla), ¿qué error típico tendría cada celda?</li></ol>',
        '<ol type="a"><li>Celdas con conteos chicos (comunas pequeñas, edades extremas, diagnósticos raros) identifican personas; cruzadas con otras fuentes (prensa, redes) revelan diagnósticos.</li>'
        '<li>(1) Generalizar (tramos de 10 años, agrupar comunas chicas) y suprimir celdas menores a 5 (k-anonimato): pierde detalle geográfico y etario. (2) Privacidad diferencial con ruido de Laplace: garantía formal, pero las celdas chicas quedan muy ruidosas y hay que administrar el presupuesto entre tablas.</li>'
        '<li>Escala ' + f(r'1/\varepsilon=1') + ': error absoluto medio de 1 caso por celda (desviación ' + f(r'\sqrt2') + '), despreciable en celdas de cientos y enorme en celdas de 2 o 3.</li></ol>'),
])

# ============================================================ Laboratorio: un proyecto completo con decisión de negocio
from sitio import pasos_lab, intro_lab

BASE_PROY = """from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
df = pd.read_csv('estudiantes.csv')
C_FP, C_FN = 1, 5        # costo de un cupo a quien no lo necesitaba / de no dar cupo a quien sí
CUPOS = 0.20             # el programa puede atender como máximo al 20 % de la cohorte
"""
lab_proy = Lec('lab-proyecto', 'Laboratorio: cupos de un preuniversitario gratuito, de la pregunta al monitoreo', 'Objetivo sin fugas, modelo, umbral por costos con cupos limitados, auditoría de equidad, prueba final y deriva',
               'Avanzado', [
    intro_lab('Una fundación ofrece un preuniversitario gratuito con cupos para el <b>20 %</b> de una cohorte de cuarto medio. Quiere asignarlos a principio de año a quienes tienen más riesgo de sacar <b>menos de 450 puntos</b> en la PAES de matemáticas. '
              'Hoy asigna los cupos al quintil 1 de ingresos. Te piden un sistema mejor, una estimación honesta de cuánto mejor es, una revisión de si trata parejo a hombres y mujeres y un plan para saber si deja de funcionar.',
              'definir el objetivo y las variables disponibles al momento de decidir, separación entrenamiento/validación/prueba, pipeline sin fugas, umbral por costos con una restricción de capacidad, equidad de oportunidades por grupo, comparación con la política actual y PSI para monitorear.',
              'Este laboratorio junta las lecciones del curso: <a href="#problema">el umbral por costos</a>, <a href="#fugas">las fugas</a>, <a href="#equidad">la equidad</a> y <a href="#produccion">el monitoreo</a>. '
              'La regla de siempre: todo se decide en validación y la prueba se usa una vez.'),
    *pasos_lab(BASE_PROY, [
        dict(texto='<p><b>Paso 1. El objetivo y las variables.</b> El positivo es <code>paes_mat &lt; 450</code>. Sin puntaje no hay etiqueta: esas filas se excluyen (y se anota cuántas son). '
                   'Las variables son solo las que se conocen en marzo: <code>quintil</code>, <code>horas_estudio</code>, <code>asistencia</code>, <code>nem</code> y <code>dependencia</code>. Nada de <code>paes_lec</code> (se rinde en diciembre, junto con la de matemáticas) ni <code>postula</code> (ocurre después). '
                   'Separa 60/20/20 estratificando por <code>y</code>: primero la prueba (<code>test_size=0.2</code>) y luego la validación (<code>test_size=0.25</code>), ambas con <code>random_state=1</code>. Guarda <code>[excluidas, n_entrenamiento, n_validación, n_prueba, tasa de positivos en entrenamiento]</code>.</p>',
             ini="""d = ...
d['y'] = ...
num = ['quintil', 'horas_estudio', 'asistencia', 'nem']
cat = ['dependencia']
X, y = d[num + cat], d['y']
X_r, X_te, y_r, y_te = ...
X_tr, X_va, y_tr, y_va = ...
""",
             sol="""d = df.dropna(subset=['paes_mat']).copy()
d['y'] = (d['paes_mat'] < 450).astype(int)
num = ['quintil', 'horas_estudio', 'asistencia', 'nem']
cat = ['dependencia']
X, y = d[num + cat], d['y']
X_r, X_te, y_r, y_te = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(X_r, y_r, test_size=0.25, random_state=1, stratify=y_r)
""",
             fin='resultado = [len(df) - len(d), len(X_tr), len(X_va), len(X_te), y_tr.mean()]',
             pista="d = df.dropna(subset=['paes_mat']).copy(); y = (paes_mat < 450). La segunda división se estratifica con y_r.", orden=True),
        dict(texto='<p><b>Paso 2. El modelo y la tentación de la fuga.</b> Pipeline con imputación por mediana y estandarización para las numéricas, one-hot para <code>dependencia</code> y regresión logística (<code>max_iter=1000</code>). '
                   'Calcula el AUC en validación. Después, solo para medir la tentación, repite agregando <code>paes_lec</code> a las numéricas. Guarda <code>[auc_valido, auc_con_fuga]</code>. La segunda cifra <b>no</b> se puede usar: en marzo nadie tiene ese puntaje.</p>',
             ini="""def pipeline(numericas):
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numericas),
        (OneHotEncoder(handle_unknown='ignore'), cat))
    return make_pipeline(prep, LogisticRegression(max_iter=1000))
modelo = pipeline(num).fit(X_tr, y_tr)
p_va = ...
auc_va = ...
con_fuga = pipeline(num + ['paes_lec']).fit(d.loc[X_tr.index], y_tr)
auc_fuga = ...
""",
             sol="""def pipeline(numericas):
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numericas),
        (OneHotEncoder(handle_unknown='ignore'), cat))
    return make_pipeline(prep, LogisticRegression(max_iter=1000))
modelo = pipeline(num).fit(X_tr, y_tr)
p_va = modelo.predict_proba(X_va)[:, 1]
auc_va = roc_auc_score(y_va, p_va)
con_fuga = pipeline(num + ['paes_lec']).fit(d.loc[X_tr.index], y_tr)
auc_fuga = roc_auc_score(y_va, con_fuga.predict_proba(d.loc[X_va.index])[:, 1])
""",
             fin='resultado = [auc_va, auc_fuga]',
             pista='p_va = modelo.predict_proba(X_va)[:, 1]; para la versión con fuga, predice sobre d.loc[X_va.index] (que trae paes_lec).', orden=True),
        dict(texto='<p><b>Paso 3. La decisión: umbral por costos con cupos limitados.</b> Con ' + f(r'C_{FP}=1') + ' y ' + f(r'C_{FN}=5') + ', el umbral sin restricciones es ' + f(r't^*=C_{FP}/(C_{FP}+C_{FN})') + '. '
                   'Pero solo hay cupos para el 20 %: el umbral de capacidad es el cuantil ' + f('0{,}8') + ' de los puntajes de validación, y el umbral final es el <b>mayor</b> de los dos. '
                   'Calcula el costo promedio por estudiante en validación con el umbral final y el de no dar ningún cupo. Guarda <code>[t_estrella, t_final, fracción con cupo, costo_modelo, costo_sin_programa]</code>.</p>',
             ini="""def costo(y, puntaje, t):
    y, sel = np.asarray(y), np.asarray(puntaje) >= t
    return (C_FP * np.sum(sel & (y == 0)) + C_FN * np.sum(~sel & (y == 1))) / len(y)
t_estrella = ...
t_cupos = ...
t_final = ...
""",
             sol="""def costo(y, puntaje, t):
    y, sel = np.asarray(y), np.asarray(puntaje) >= t
    return (C_FP * np.sum(sel & (y == 0)) + C_FN * np.sum(~sel & (y == 1))) / len(y)
t_estrella = C_FP / (C_FP + C_FN)
t_cupos = np.quantile(p_va, 1 - CUPOS)
t_final = max(t_estrella, t_cupos)
""",
             fin='resultado = [t_estrella, t_final, (p_va >= t_final).mean(), costo(y_va, p_va, t_final), costo(y_va, p_va, np.inf)]',
             pista='t_estrella = C_FP / (C_FP + C_FN); t_cupos = np.quantile(p_va, 1 − CUPOS); el final es max(...): si t* daría más cupos de los que hay, manda la capacidad.', orden=True),
        dict(texto='<p><b>Paso 4. Auditoría de equidad.</b> El modelo no usa <code>sexo</code>, pero eso no garantiza que trate parejo. En validación y con el umbral final, calcula por <code>sexo</code>: '
                   '<code>n</code>, <code>tasa_cupo</code> (fracción que recibe cupo), <code>prevalencia</code> (fracción de positivos) y <code>tpr</code> (fracción de los positivos que recibe cupo, la "igualdad de oportunidades"). Guarda la tabla con el sexo como índice.</p>',
             ini="""aud = pd.DataFrame({'sexo': d.loc[X_va.index, 'sexo'].to_numpy(), 'y': y_va.to_numpy(), 'cupo': p_va >= t_final})
tabla_eq = aud.groupby('sexo').agg(...)
""",
             sol="""aud = pd.DataFrame({'sexo': d.loc[X_va.index, 'sexo'].to_numpy(), 'y': y_va.to_numpy(), 'cupo': p_va >= t_final})
tabla_eq = aud.groupby('sexo').agg(n=('y', 'size'), tasa_cupo=('cupo', 'mean'), prevalencia=('y', 'mean'))
tabla_eq['tpr'] = aud[aud['y'] == 1].groupby('sexo')['cupo'].mean()
""",
             fin='resultado = tabla_eq',
             pista="agg(n=('y', 'size'), tasa_cupo=('cupo', 'mean'), prevalencia=('y', 'mean')); el tpr se calcula solo entre los positivos: aud[aud['y'] == 1].groupby('sexo')['cupo'].mean().", rt=0.001),
        dict(texto='<p><b>Paso 5. La prueba, una sola vez, contra la política actual.</b> Con el modelo y el umbral final, calcula en <b>prueba</b> el costo por estudiante y el <b>recall</b> (fracción de los positivos que recibe cupo). '
                   'Haz lo mismo con la política actual: cupo a todo el quintil 1 (usa como puntaje <code>quintil == 1</code> y umbral 0,5). Guarda <code>[costo_modelo, costo_politica, recall_modelo, recall_politica, fraccion_cupo_politica]</code>.</p>',
             ini="""p_te = ...
pol = (X_te['quintil'] == 1).astype(float).to_numpy()
def recall(y, sel):
    y = np.asarray(y)
    return ...
""",
             sol="""p_te = modelo.predict_proba(X_te)[:, 1]
pol = (X_te['quintil'] == 1).astype(float).to_numpy()
def recall(y, sel):
    y = np.asarray(y)
    return np.sum(sel & (y == 1)) / np.sum(y == 1)
""",
             fin='resultado = [costo(y_te, p_te, t_final), costo(y_te, pol, 0.5), recall(y_te, p_te >= t_final), recall(y_te, pol >= 0.5), pol.mean()]',
             pista='p_te = modelo.predict_proba(X_te)[:, 1]; recall = np.sum(sel & (y == 1)) / np.sum(y == 1).', orden=True),
        dict(texto='<p><b>Paso 6. Monitorear la deriva.</b> Al año siguiente llega una cohorte con <b>menos asistencia</b> (simúlala restando a la asistencia de los estudiantes de prueba un ruido normal de media 6 y desviación 2, con <code>np.random.default_rng(3)</code>). '
                   'Con la función <code>psi</code> de la lección de producción, calcula el PSI de la <code>asistencia</code> (referencia: validación) y el del <b>puntaje del modelo</b> (referencia: <code>p_va</code>), y la fracción que recibiría cupo con el mismo umbral. Guarda las tres cifras.</p>',
             ini="""def psi(ref, act, B=10):
    cortes = np.quantile(ref, np.linspace(0, 1, B + 1))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.maximum(np.histogram(ref, cortes)[0] / len(ref), 1e-6)
    a = np.maximum(np.histogram(act, cortes)[0] / len(act), 1e-6)
    return np.sum((a - e) * np.log(a / e))
nueva = X_te.copy()
nueva['asistencia'] = ...
p_nueva = ...
""",
             sol="""def psi(ref, act, B=10):
    cortes = np.quantile(ref, np.linspace(0, 1, B + 1))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.maximum(np.histogram(ref, cortes)[0] / len(ref), 1e-6)
    a = np.maximum(np.histogram(act, cortes)[0] / len(act), 1e-6)
    return np.sum((a - e) * np.log(a / e))
nueva = X_te.copy()
nueva['asistencia'] = nueva['asistencia'] - np.random.default_rng(3).normal(6, 2, len(nueva))
p_nueva = modelo.predict_proba(nueva)[:, 1]
""",
             fin="resultado = [psi(X_va['asistencia'].dropna().to_numpy(), nueva['asistencia'].dropna().to_numpy()), psi(p_va, p_nueva), (p_nueva >= t_final).mean()]",
             pista="nueva['asistencia'] − np.random.default_rng(3).normal(6, 2, len(nueva)); p_nueva = modelo.predict_proba(nueva)[:, 1].", orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tu informe para la fundación, en cinco puntos. (1) Se excluyeron 41 estudiantes sin puntaje y el modelo usa solo información de marzo; con el puntaje de lenguaje el AUC subiría de 0,85 a 0,86, pero sería una fuga. '
                  '(2) Con cupos para el 20 %, la capacidad manda sobre el umbral de costos (0,20 contra 1/6). (3) En prueba, el modelo llega al 59 % de quienes sacarán menos de 450 contra el 34 % de la política del quintil 1, con casi la misma cantidad de cupos, y baja el costo por estudiante de 0,58 a 0,41. '
                  '(4) La auditoría encontró una brecha grande: el modelo llega al 76 % de los hombres en riesgo y solo al 43 % de las mujeres en riesgo (con 41 hombres y 35 mujeres en riesgo en validación, la cifra es ruidosa pero la brecha es demasiado grande para ignorarla). Una pista para investigar: entre quienes sí sacan menos de 450, las mujeres tienen un NEM algo mayor (490 contra 481), que el modelo lee como menos riesgo. Opciones: umbrales por grupo, agregar variables que capten mejor el riesgo o revisar con la fundación qué criterio de equidad quiere. '
                  '(5) La cohorte simulada con menos asistencia mueve mucho esa variable (PSI 0,85) y casi nada el puntaje (PSI 0,02), porque el modelo pesa poco la asistencia; aun así, la fracción sobre el umbral sube a 22 %: el umbral de capacidad hay que recalcularlo con cada cohorte nueva.')

SECCION = Seccion(
    'proyecto', '🧭', 'Proyecto de ciencia de datos', 'Del problema al modelo en producción, con ética y privacidad',
    'Todo lo que rodea al modelo: formular el problema, revisar los datos, evitar fugas, diseñar experimentos, comunicar con incertidumbre, reproducir, monitorear en producción, equidad y privacidad.',
    '<p>Los cursos técnicos enseñan métodos; este enseña a usarlos en un proyecto real, donde lo difícil suele estar antes y después del modelo. '
    'Es el complemento natural de los laboratorios guiados.</p>'
    + caja('<b>Antes de empezar.</b> Conviene haber pasado por estadística (pruebas e intervalos) y machine learning (validación y métricas). '
           'Cada lección trae teoría con derivaciones, ejercicios que se corrigen solos, propuestos con pauta y un check; al final hay casos tipo control.'),
    [l1, l2, l3, l4, l5, l6, l7, l8, l9, lc, lab_proy],
    quiz=[
        ('Si un falso negativo cuesta 4 y un falso positivo 1, el umbral óptimo es…', ['0,5', '0,25', '0,2', '0,8'], 2, 't* = C_FP / (C_FP + C_FN) = 1/5.'),
        ('¿Qué mecanismo de faltantes no se puede corregir sin supuestos adicionales?', ['MCAR', 'MAR', 'MNAR', 'Ninguno'], 2, 'En MNAR el faltar depende del propio valor que falta.'),
        ('Estandarizar con la media de todos los datos antes de separar es…', ['Correcto', 'Una fuga del preprocesamiento', 'Una fuga temporal', 'Irrelevante'], 1, 'La prueba influye en el preprocesamiento: va dentro del Pipeline.'),
        ('Para detectar un efecto la mitad de grande, necesitas…', ['El doble de datos', 'Cuatro veces más datos', 'La mitad de datos', 'Lo mismo'], 1, 'El efecto entra al cuadrado en la fórmula del tamaño de muestra.'),
        ('Un PSI de 0,4 indica…', ['Estabilidad', 'Un cambio importante en la distribución', 'Que hay que borrar datos', 'Que el modelo es justo'], 1, 'Sobre 0,25 se considera un cambio importante; primero se investiga la causa.'),
        ('Con prevalencias distintas entre grupos, ¿qué no se puede tener a la vez (salvo un clasificador perfecto)?', ['Igual PPV, igual FNR e igual FPR', 'Igual exactitud y AUC', 'Calibración y ROC', 'Nada, todo se puede'], 0, 'La identidad FPR = p/(1−p)·(1−PPV)/PPV·(1−FNR) lo impide.'),
        ('En el mecanismo de Laplace, si ε se reduce a la mitad, el ruido…', ['Se reduce a la mitad', 'Se duplica', 'No cambia', 'Se cuadruplica'], 1, 'La escala es Δf/ε.'),
    ])
