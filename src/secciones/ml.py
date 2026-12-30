"""Machine learning: las 10 lecciones antiguas (scikit-learn y validación) más la teoría del ramo de aprendizaje de máquinas,
con derivaciones: mínimos cuadrados, máxima verosimilitud, regularización, inferencia bayesiana, clasificación, selección de
modelos, SVM, kernels, procesos gaussianos, árboles, ensambles y calibración."""
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

EST = "df = pd.read_csv('estudiantes.csv')\n"
REG = "df = pd.read_csv('estudiantes.csv').dropna(subset=['paes_mat'])\n"
XREG = REG + "X = np.column_stack([np.ones(len(df)), df['nem'], df['paes_lec']])\ny = df['paes_mat'].to_numpy(float)\n"
COLS = "cols = ['nem', 'paes_lec', 'quintil', 'preu', 'asistencia']\n"

# ============================================================ MCO
mco = Lec('mco', 'Regresión lineal por mínimos cuadrados: álgebra y geometría', 'Ecuaciones normales, proyección, matriz sombrero y la varianza del estimador', 'Básico', [
    ideas('Mínimos cuadrados ordinarios (MCO) elige ' + f(r'\hat\beta') + ' para minimizar ' + f(r'\lVert y-X\beta\rVert^2') + '. Derivando se llega a las <b>ecuaciones normales</b> ' + f(r'X^\top X\hat\beta = X^\top y') + '.',
          'Geométricamente, ' + f(r'\hat y = X\hat\beta') + ' es la <b>proyección ortogonal</b> de ' + f('y') + ' sobre el espacio que generan las columnas de ' + f('X') + ': el residuo queda perpendicular a todas las columnas.',
          'Si el ruido tiene media cero y varianza ' + f(r'\sigma^2') + ', el estimador es insesgado y ' + f(r'\mathrm{Var}(\hat\beta)=\sigma^2(X^\top X)^{-1}') + '. Con columnas casi colineales esa varianza explota.'),
    '<p>En la lección de <a href="#regresion">regresión con scikit-learn</a> usaste ' + c('LinearRegression') + ' como caja negra. Aquí se abre la caja. El modelo es</p>'
    + F(r'y = X\beta + \varepsilon,\qquad X\in\mathbb R^{n\times p}\ (\text{primera columna de unos}),\quad \mathbb E[\varepsilon\mid X]=0,\quad \mathrm{Var}(\varepsilon\mid X)=\sigma^2 I_n.')
    + formula('Estimador de mínimos cuadrados', r'\hat\beta = \arg\min_\beta \lVert y-X\beta\rVert^2 = (X^\top X)^{-1}X^\top y', 'Existe y es único si las columnas de ' + f('X') + ' son linealmente independientes (rango ' + f('p') + ').')
    + deriv('Derivación matricial de las ecuaciones normales', '<p>Expande la pérdida: ' + f(r'L(\beta) = (y-X\beta)^\top(y-X\beta) = y^\top y - 2\beta^\top X^\top y + \beta^\top X^\top X\beta') + '. Con las reglas '
        + f(r'\nabla_\beta(a^\top\beta)=a') + ' y ' + f(r'\nabla_\beta(\beta^\top A\beta) = 2A\beta') + ' (para ' + f('A') + ' simétrica):</p>'
        + F(r'\nabla L(\beta) = -2X^\top y + 2X^\top X\beta = -2X^\top(y-X\beta) = 0 \ \Longrightarrow\ X^\top X\hat\beta = X^\top y.')
        + '<p>El hessiano es ' + f(r'\nabla^2L = 2X^\top X') + ', semidefinido positivo porque ' + f(r'v^\top X^\top Xv = \lVert Xv\rVert^2\ge0') + ': la pérdida es convexa y el punto crítico es un mínimo global. '
          'Si ' + f('X') + ' tiene rango completo, ' + f(r'X^\top X') + ' es definida positiva, invertible, y el mínimo es único.</p>')
    + '<h3>La geometría: proyectar</h3><p>Las predicciones son ' + f(r'\hat y = X\hat\beta = Hy') + ' con la <b>matriz sombrero</b> ' + f(r'H = X(X^\top X)^{-1}X^\top') + '. Cumple ' + f(r'H^\top = H') + ' y ' + f(r'H^2=H') + ': es la proyección ortogonal sobre el espacio columna de ' + f('X') + '. '
      'Las ecuaciones normales dicen ' + f(r'X^\top(y-\hat y) = X^\top e = 0') + ': el residuo es perpendicular a cada columna. Como una columna es de unos, <b>los residuos suman cero</b>. '
      'La diagonal ' + f(r'h_{ii}') + ' se llama <b>apalancamiento</b>: cuánto pesa ' + f('y_i') + ' en su propia predicción. Su suma es ' + f(r'\mathrm{tr}(H) = p') + '.</p>'
    + formula('Media y varianza del estimador', r'\mathbb E[\hat\beta\mid X] = \beta,\qquad \mathrm{Var}(\hat\beta\mid X) = \sigma^2 (X^\top X)^{-1},\qquad s^2 = \frac{\lVert y-X\hat\beta\rVert^2}{n-p}\ \text{ es insesgado para }\sigma^2')
    + deriv('Derivación del sesgo, la varianza y de por qué se divide por n − p', '<p>Reemplaza ' + f(r'y = X\beta+\varepsilon') + ': ' + f(r'\hat\beta = (X^\top X)^{-1}X^\top(X\beta+\varepsilon) = \beta + (X^\top X)^{-1}X^\top\varepsilon') + '. '
        'Tomando esperanza condicional a ' + f('X') + ', el segundo término tiene media cero: insesgado. Para la varianza, con ' + f(r'A=(X^\top X)^{-1}X^\top') + ':</p>'
        + F(r'\mathrm{Var}(\hat\beta) = A\,\mathrm{Var}(\varepsilon)\,A^\top = \sigma^2 (X^\top X)^{-1}X^\top X(X^\top X)^{-1} = \sigma^2(X^\top X)^{-1}.')
        + '<p>El residuo es ' + f(r'e = (I-H)y = (I-H)\varepsilon') + ' (porque ' + f(r'(I-H)X=0') + '). Como ' + f(r'I-H') + ' es simétrica e idempotente y la traza es lineal:</p>'
        + F(r'\mathbb E[e^\top e] = \mathbb E[\varepsilon^\top(I-H)\varepsilon] = \mathrm{tr}\big((I-H)\,\mathbb E[\varepsilon\varepsilon^\top]\big) = \sigma^2\,\mathrm{tr}(I-H) = \sigma^2(n-p).')
        + '<p>Por eso se divide por ' + f('n-p') + ': cada parámetro estimado "se come" un grado de libertad del residuo. El teorema de Gauss–Markov agrega que, entre los estimadores lineales insesgados, MCO es el de menor varianza.</p>')
    + ojo('No calcules ' + f(r'(X^\top X)^{-1}') + ' con ' + c('np.linalg.inv') + ' para estimar: es más lento y menos estable que ' + c('np.linalg.solve') + ' o ' + c('np.linalg.lstsq') + ' (que usa descomposiciones). '
          'Y si dos variables son casi colineales, ' + f(r'X^\top X') + ' es casi singular: los coeficientes cambian mucho de muestra en muestra aunque las predicciones sigan bien.'),
    demo(XREG + """beta = np.linalg.lstsq(X, y, rcond=None)[0]
e = y - X @ beta
print('beta (intercepto, nem, paes_lec):', beta.round(4))
print('suma de residuos:', round(e.sum(), 6), '  X^T e:', (X.T @ e).round(4))"""),
    Ej('<p>Estima ' + f(r'\hat\beta') + ' de ' + c('paes_mat ~ 1 + nem + paes_lec') + ' resolviendo las ecuaciones normales con ' + c('np.linalg.solve') + '. Guarda el vector de 3 coeficientes.</p>',
       XREG + "beta = ...\nresultado = beta", XREG + "beta = np.linalg.solve(X.T @ X, X.T @ y)\nresultado = beta",
       'np.linalg.solve(X.T @ X, X.T @ y)', orden=True),
    Ej('<p>Calcula los <b>errores estándar</b> de los tres coeficientes: ' + f(r's^2 = e^\top e/(n-p)') + ' y la raíz de la diagonal de ' + f(r's^2(X^\top X)^{-1}') + '. Son los mismos que reporta ' + c('statsmodels') + ' en ' + c('OLS(...).fit().bse') + '.</p>',
       XREG + "beta = np.linalg.solve(X.T @ X, X.T @ y)\nn, p = X.shape\ne = y - X @ beta\ns2 = ...\nse = ...\nresultado = se",
       XREG + "beta = np.linalg.solve(X.T @ X, X.T @ y)\nn, p = X.shape\ne = y - X @ beta\ns2 = e @ e / (n - p)\nse = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))\nresultado = se",
       's2 = e @ e / (n - p); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))).', orden=True),
    Ej('<p>Calcula los apalancamientos ' + f(r'h_{ii}') + ' <b>sin formar</b> la matriz ' + f('H') + ' de ' + f(r'n\times n') + ' (tendría casi 9 millones de entradas): ' + f(r'h_{ii} = x_i^\top(X^\top X)^{-1}x_i') + '. Guarda ' + c('[suma, máximo]') + '. La suma debe dar ' + f('p=3') + '.</p>',
       XREG + "A = np.linalg.inv(X.T @ X)\nh = ...\nresultado = [h.sum(), h.max()]",
       XREG + "A = np.linalg.inv(X.T @ X)\nh = np.sum((X @ A) * X, axis=1)\nresultado = [h.sum(), h.max()]",
       'Fila a fila: np.sum((X @ A) * X, axis=1).', orden=True),
    propuestos([
        ('Muestra que ' + f(r'H=X(X^\top X)^{-1}X^\top') + ' es simétrica, idempotente y que ' + f(r'\mathrm{tr}(H)=p') + '.',
         'Simetría: ' + f(r'H^\top = X[(X^\top X)^{-1}]^\top X^\top = H') + ' porque ' + f(r'X^\top X') + ' es simétrica. Idempotencia: ' + f(r'H^2 = X(X^\top X)^{-1}X^\top X(X^\top X)^{-1}X^\top = H') + '. '
         'Traza: por la propiedad cíclica, ' + f(r'\mathrm{tr}(H) = \mathrm{tr}\big((X^\top X)^{-1}X^\top X\big) = \mathrm{tr}(I_p) = p') + '.'),
        ('Con un solo predictor, ' + f(r'y=\beta_0+\beta_1x') + ', deduce de las ecuaciones normales que ' + f(r'\hat\beta_1 = S_{xy}/S_{xx}') + ' y ' + f(r'\hat\beta_0 = \bar y-\hat\beta_1\bar x') + ', y que ' + f(r'\mathrm{Var}(\hat\beta_1) = \sigma^2/S_{xx}') + '.',
         'Las dos ecuaciones son ' + f(r'\sum(y_i-\beta_0-\beta_1x_i)=0') + ' y ' + f(r'\sum x_i(y_i-\beta_0-\beta_1x_i)=0') + '. La primera da ' + f(r'\beta_0=\bar y-\beta_1\bar x') + '; reemplazando en la segunda, ' + f(r'\sum x_i(y_i-\bar y) = \beta_1\sum x_i(x_i-\bar x)') + ', es decir ' + f(r'\beta_1 = S_{xy}/S_{xx}') + '. '
         'Como ' + f(r'\hat\beta_1 = \sum (x_i-\bar x)y_i/S_{xx}') + ' es lineal en ' + f('y') + ', su varianza es ' + f(r'\sigma^2\sum(x_i-\bar x)^2/S_{xx}^2 = \sigma^2/S_{xx}') + ': más dispersión en ' + f('x') + ' da pendientes más precisas.'),
        ('Duplicas todas las filas de los datos (cada observación aparece dos veces). ¿Qué pasa con ' + f(r'\hat\beta') + ' y con los errores estándar que reporta el software? ¿Es correcto?',
         f(r'X^\top X') + ' y ' + f(r'X^\top y') + ' se multiplican por 2: ' + f(r'\hat\beta') + ' no cambia. ' + f(r's^2') + ' queda casi igual y ' + f(r'(X^\top X)^{-1}') + ' se divide por 2, así que los errores estándar bajan en un factor ' + f(r'\sqrt2') + '. '
         'Es incorrecto: las copias no son información nueva (no son independientes). Lo mismo ocurre, en menor grado, con observaciones repetidas de una misma persona: hay que usar errores agrupados.'),
    ]),
    check([
        ('¿Qué condición garantiza que la solución de MCO sea única?', 'Que las columnas de X sean linealmente independientes (X de rango completo), así X^T X es invertible.'),
        ('¿Por qué los residuos de una regresión con intercepto suman cero?', 'Porque X^T e = 0 y una de las columnas de X es de unos.'),
        ('¿Qué significa un apalancamiento alto?', 'Que la observación tiene valores de x atípicos y pesa mucho en su propia predicción: conviene revisarla.'),
    ]),
])

# ============================================================ EMV
emv = Lec('emv', 'Máxima verosimilitud y su relación con mínimos cuadrados', 'Verosimilitud, ruido gaussiano = MCO, ruido de Laplace = mediana, información de Fisher', 'Básico', [
    ideas('La <b>verosimilitud</b> ' + f(r'L(\theta)=\prod_i p(y_i\mid x_i,\theta)') + ' mide qué tan probables son los datos observados bajo cada valor de ' + f(r'\theta') + '. El estimador de máxima verosimilitud (EMV) la maximiza; en la práctica se maximiza su logaritmo.',
          'Con ruido gaussiano, maximizar la verosimilitud es exactamente minimizar la suma de cuadrados: <b>EMV = MCO</b> para ' + f(r'\beta') + '. Con ruido de Laplace, se minimizan los errores absolutos.',
          'Con muchos datos, el EMV es consistente y aproximadamente normal, con varianza igual a la inversa de la <b>información de Fisher</b>. De ahí salen errores estándar para casi cualquier modelo.'),
    '<p>La idea viene de la <a href="../previos/#informacion">sección de conocimientos previos</a> (verosimilitud y entropía cruzada). Aquí se usa para justificar los modelos de regresión y clasificación del curso.</p>'
    + formula('Log-verosimilitud de la regresión lineal gaussiana', r'y_i\mid x_i\sim\mathcal N(x_i^\top\beta,\ \sigma^2)\ \Longrightarrow\ \ell(\beta,\sigma^2) = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\lVert y-X\beta\rVert^2')
    + deriv('Derivación: el EMV de β es MCO y el de σ² divide por n', '<p>Para cualquier ' + f(r'\sigma^2') + ' fijo, ' + f(r'\ell') + ' depende de ' + f(r'\beta') + ' solo a través de ' + f(r'-\lVert y-X\beta\rVert^2/(2\sigma^2)') + ': maximizar en ' + f(r'\beta') + ' es minimizar la suma de cuadrados, así que ' + f(r'\hat\beta_{\text{EMV}} = (X^\top X)^{-1}X^\top y') + '.</p>'
        + '<p>Reemplazando y derivando en ' + f(r'\sigma^2') + ', con ' + f(r'\mathrm{RSS}=\lVert y-X\hat\beta\rVert^2') + ':</p>'
        + F(r'\frac{\partial\ell}{\partial\sigma^2} = -\frac{n}{2\sigma^2} + \frac{\mathrm{RSS}}{2\sigma^4} = 0\ \Longrightarrow\ \hat\sigma^2_{\text{EMV}} = \frac{\mathrm{RSS}}{n},\qquad \ell_{\max} = -\frac n2\Big(\log(2\pi\hat\sigma^2)+1\Big).')
        + '<p>Comparado con ' + f(r's^2=\mathrm{RSS}/(n-p)') + ', el EMV de la varianza es sesgado hacia abajo, aunque la diferencia desaparece con ' + f('n') + ' grande. El valor ' + f(r'\ell_{\max}') + ' es el que entra en AIC y BIC (<a href="#criterios">lección de criterios</a>).</p>')
    + '<h3>Otra pérdida, otro ruido</h3>' + tabla(['supuesto sobre el ruido', 'menos log-verosimilitud ∝', 'estimador'], [
        ['gaussiano ' + f(r'\mathcal N(0,\sigma^2)'), f(r'\sum(y_i-x_i^\top\beta)^2'), 'MCO (media condicional)'],
        ['Laplace ' + f(r'\tfrac{1}{2b}e^{-|\varepsilon|/b}'), f(r'\sum|y_i-x_i^\top\beta|'), 'desviaciones absolutas (mediana condicional), robusto a atípicos'],
        ['Bernoulli ' + f(r'y\in\{0,1\}'), f(r'-\sum[y_i\log p_i+(1-y_i)\log(1-p_i)]'), 'regresión logística (<a href="#logistica">ver lección</a>)'],
        ['Poisson (conteos)', f(r'\sum(\lambda_i - y_i\log\lambda_i)'), 'regresión de Poisson']])
    + formula('Propiedades asintóticas del EMV', r'\sqrt n\,(\hat\theta-\theta_0)\ \xrightarrow{d}\ \mathcal N\big(0,\ \mathcal I_1(\theta_0)^{-1}\big),\qquad \mathcal I_1(\theta) = -\mathbb E\Big[\frac{\partial^2\log p(y\mid\theta)}{\partial\theta\,\partial\theta^\top}\Big]',
              'En la práctica: ' + f(r'\widehat{\mathrm{Var}}(\hat\theta)\approx\big[-\nabla^2\ell(\hat\theta)\big]^{-1}') + ', la inversa del hessiano de menos la log-verosimilitud en el óptimo. Vale si el modelo está bien especificado y es regular.')
    + '<p>Ejemplo: con ' + f(r'y_i\sim\text{Bernoulli}(p)') + ', ' + f(r'\ell(p) = k\log p + (n-k)\log(1-p)') + ' da ' + f(r'\hat p = k/n') + ' y ' + f(r'-\ell^{\prime\prime}(p) = k/p^2 + (n-k)/(1-p)^2') + ', que en ' + f(r'\hat p') + ' vale ' + f(r'n/(\hat p(1-\hat p))') + ': el error estándar de siempre, ' + f(r'\sqrt{\hat p(1-\hat p)/n}') + '.</p>'
    + ojo('El EMV es invariante: el EMV de ' + f(r'g(\theta)') + ' es ' + f(r'g(\hat\theta)') + ' (el de ' + f(r'\sigma') + ' es ' + f(r'\sqrt{\hat\sigma^2}') + '). Pero la insesgadez no se conserva, y con pocos datos o muchos parámetros el EMV sobreajusta: por eso se regulariza (<a href="#ridge-lasso">ridge y lasso</a>).'),
    demo("""from scipy import stats
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 200)
y = 2 + 0.5 * x + rng.laplace(0, 1, 200)
y[:5] += 25                                   # cinco atípicos
X = np.column_stack([np.ones_like(x), x])
b_mco = np.linalg.lstsq(X, y, rcond=None)[0]
import statsmodels.api as sm
b_lad = sm.QuantReg(y, X).fit(q=0.5).params    # mediana condicional = EMV con ruido de Laplace
print('MCO:', b_mco.round(3), '   desviaciones absolutas:', b_lad.round(3), '   verdadero: [2, 0.5]')""", pkgs='scipy,statsmodels'),
    Ej('<p>Conteos de visitas por día ' + f(r'k_i\sim\text{Poisson}(\lambda)') + '. Escribe menos la log-verosimilitud (sin el término ' + f(r'\log k_i!') + ', que no depende de ' + f(r'\lambda') + '), minimízala numéricamente con ' + c('minimize_scalar') + ' y compárala con el EMV en forma cerrada, el promedio. Guarda ' + c('[lam_numerico, promedio]') + '.</p>',
       """from scipy.optimize import minimize_scalar
rng = np.random.default_rng(1)
k = rng.poisson(3.4, 200)
def nll(lam):
    return ...
lam_num = minimize_scalar(nll, bounds=(0.01, 20), method='bounded', options={'xatol': 1e-8}).x
resultado = [lam_num, k.mean()]""",
       """from scipy.optimize import minimize_scalar
rng = np.random.default_rng(1)
k = rng.poisson(3.4, 200)
def nll(lam):
    return np.sum(lam - k * np.log(lam))
lam_num = minimize_scalar(nll, bounds=(0.01, 20), method='bounded', options={'xatol': 1e-8}).x
resultado = [lam_num, k.mean()]""",
       '−ℓ(λ) = Σ (λ − k_i log λ).', orden=True, pkgs='scipy'),
    Ej('<p>Para la proporción de estudiantes que postula, calcula ' + f(r'\hat p') + ', su error estándar con la fórmula ' + f(r'\sqrt{\hat p(1-\hat p)/n}') + ' y el mismo error estándar con la segunda derivada <b>numérica</b> de la log-verosimilitud (diferencia central con ' + f(r'h=10^{-4}') + '). Guarda ' + c('[p, se_formula, se_numerico]') + '.</p>',
       EST + """y = df['postula'].to_numpy()
n = len(y)
def ll(p):
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
p = y.mean()
se_f = ...
h = 1e-4
d2 = ...
se_n = 1 / np.sqrt(-d2)
resultado = [p, se_f, se_n]""",
       EST + """y = df['postula'].to_numpy()
n = len(y)
def ll(p):
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
p = y.mean()
se_f = np.sqrt(p * (1 - p) / n)
h = 1e-4
d2 = (ll(p + h) - 2 * ll(p) + ll(p - h)) / h**2
se_n = 1 / np.sqrt(-d2)
resultado = [p, se_f, se_n]""",
       'd2 = (ll(p + h) − 2 ll(p) + ll(p − h)) / h².', orden=True),
    Ej('<p>En la regresión gaussiana ' + c('paes_mat ~ 1 + nem + paes_lec') + ', calcula ' + f(r'\hat\sigma^2_{\text{EMV}} = \mathrm{RSS}/n') + ', ' + f(r's^2 = \mathrm{RSS}/(n-p)') + ' y la log-verosimilitud máxima ' + f(r'\ell_{\max}') + '. Guarda ' + c('[sigma2_emv, s2, ll_max]') + '.</p>',
       XREG + "beta = np.linalg.solve(X.T @ X, X.T @ y)\nn, p = X.shape\nrss = np.sum((y - X @ beta) ** 2)\nsigma2 = ...\ns2 = ...\nll_max = ...\nresultado = [sigma2, s2, ll_max]",
       XREG + "beta = np.linalg.solve(X.T @ X, X.T @ y)\nn, p = X.shape\nrss = np.sum((y - X @ beta) ** 2)\nsigma2 = rss / n\ns2 = rss / (n - p)\nll_max = -n / 2 * (np.log(2 * np.pi * sigma2) + 1)\nresultado = [sigma2, s2, ll_max]",
       'll_max = −n/2 · (log(2π σ²) + 1) con σ² = RSS/n.', orden=True),
    propuestos([
        ('Deriva el EMV de ' + f(r'\lambda') + ' para datos Poisson y su varianza asintótica con la información de Fisher.',
         f(r'\ell(\lambda) = \sum(k_i\log\lambda - \lambda) + C') + '; ' + f(r'\ell^\prime = \sum k_i/\lambda - n = 0\Rightarrow\hat\lambda=\bar k') + '. ' + f(r'-\ell^{\prime\prime} = \sum k_i/\lambda^2') + ', con esperanza ' + f(r'n/\lambda') + ': ' + f(r'\mathrm{Var}(\hat\lambda)\approx\lambda/n') + ', que coincide con la varianza exacta de ' + f(r'\bar k') + '.'),
        ('Muestra que si ' + f(r'y_i = \mu + \varepsilon_i') + ' con ruido de Laplace, el EMV de ' + f(r'\mu') + ' es la mediana. ¿Por qué es robusto a atípicos?',
         f(r'-\ell(\mu) = n\log(2b) + \frac1b\sum|y_i-\mu|') + '. La subderivada de ' + f(r'\sum|y_i-\mu|') + ' es (número de ' + f(r'y_i<\mu') + ') − (número de ' + f(r'y_i>\mu') + '), que se anula cuando hay tantos datos a cada lado: la mediana. '
         'Mover un dato extremo más lejos no cambia cuántos hay a cada lado, así que la mediana no se mueve; la media sí.'),
        ('Una muestra de ' + f('n=400') + ' tiene 120 éxitos. Da el EMV, su error estándar y un intervalo de 95 % de Wald. ¿Qué pasaría con 0 éxitos?',
         f(r'\hat p=0{,}3') + ', ' + f(r'\mathrm{se}=\sqrt{0{,}3\cdot0{,}7/400}\approx0{,}0229') + ', intervalo ' + f(r'0{,}3\pm1{,}96\cdot0{,}0229 = [0{,}255;\ 0{,}345]') + '. Con 0 éxitos, ' + f(r'\hat p=0') + ' y el error estándar de Wald es 0: el intervalo degenera. '
         'La aproximación normal falla en el borde; se usa el intervalo de Wilson o uno bayesiano (<a href="#bayes-reg">lección bayesiana</a>).'),
    ]),
    check([
        ('¿Qué supuesto hace que MCO sea el EMV?', 'Ruido gaussiano independiente con varianza constante.'),
        ('¿Por qué se maximiza el logaritmo de la verosimilitud?', 'Porque convierte el producto en suma (más fácil de derivar y numéricamente estable) y tiene el mismo máximo.'),
        ('¿Cómo se obtiene un error estándar para un EMV sin fórmula cerrada?', 'Con la inversa del hessiano de −ℓ en el óptimo (información de Fisher observada).'),
    ]),
])

# ============================================================ funciones base y sesgo-varianza
SENO = """rng = np.random.default_rng(1)
x = rng.uniform(0, 10, 300)
y = np.sin(x) + rng.normal(0, 0.3, 300)
x_tr, y_tr, x_te, y_te = x[:200], y[:200], x[200:], y[200:]
"""
bases = Lec('bases', 'Funciones base, regresión no lineal y la descomposición sesgo-varianza', 'Polinomios, bisagras y splines; el error esperado = ruido + sesgo² + varianza, derivado', 'Intermedio', [
    ideas('Un modelo lineal en los <b>parámetros</b> puede ser no lineal en ' + f('x') + ': basta transformar la entrada con funciones base ' + f(r'\phi_j(x)') + ' y ajustar ' + f(r'y\approx\sum_j\beta_j\phi_j(x)') + ' por MCO.',
          'El error esperado en un punto nuevo se descompone exactamente en <b>ruido irreducible + sesgo² + varianza</b>. Más funciones base bajan el sesgo y suben la varianza.',
          'Con ' + f('d') + ' variables, los polinomios de grado ' + f('M') + ' tienen ' + f(r'\binom{d+M}{M}') + ' términos: la "maldición de la dimensionalidad" obliga a regularizar o a elegir bases locales.'),
    '<h3>Bases típicas</h3>' + tabla(['base', r'\(\phi_j(x)\)', 'comentario'], [
        ['polinomial', f(r'x^j'), 'global: un dato lejano mueve toda la curva; inestable en los bordes con grados altos'],
        ['bisagras (lineal por tramos)', f(r'(x-\xi_j)_+ = \max(0,\ x-\xi_j)'), 'cada nodo ' + f(r'\xi_j') + ' permite un cambio de pendiente; es lo que hace una capa ReLU'],
        ['spline cúbico', f(r'1,x,x^2,x^3,(x-\xi_j)_+^3'), 'continuo hasta la segunda derivada; los splines naturales son lineales fuera de los nodos'],
        ['gaussiana (radial)', f(r'\exp\big(-(x-c_j)^2/2s^2\big)'), 'local; con centros en cada dato lleva a los <a href="#kernels">métodos de kernel</a>']])
    + '<p>Todo lo de la <a href="#mco">lección de MCO</a> se mantiene cambiando ' + f('X') + ' por la matriz de diseño ' + f(r'\Phi_{ij}=\phi_j(x_i)') + ': ' + f(r'\hat\beta = (\Phi^\top\Phi)^{-1}\Phi^\top y') + '. El modelo es lineal en ' + f(r'\beta') + ', y eso es lo que importa para la convexidad.</p>'
    + formula('Descomposición sesgo-varianza', r'\mathbb E\big[(y_0-\hat f(x_0))^2\big] = \underbrace{\sigma^2}_{\text{ruido}} + \underbrace{\big(f(x_0)-\mathbb E[\hat f(x_0)]\big)^2}_{\text{sesgo}^2} + \underbrace{\mathbb E\big[(\hat f(x_0)-\mathbb E\hat f(x_0))^2\big]}_{\text{varianza}}',
              'La esperanza es sobre los datos de entrenamiento (que definen ' + f(r'\hat f') + ') y sobre el ruido del punto nuevo ' + f(r'y_0 = f(x_0)+\varepsilon_0') + '.')
    + deriv('Derivación', '<p>El punto nuevo es independiente del entrenamiento, así que ' + f(r'\varepsilon_0') + ' es independiente de ' + f(r'\hat f(x_0)') + ' y tiene media cero. Escribe ' + f(r'\bar f = \mathbb E[\hat f(x_0)]') + ':</p>'
        + F(r'\mathbb E[(f+\varepsilon_0-\hat f)^2] = \mathbb E[\varepsilon_0^2] + 2\,\mathbb E[\varepsilon_0]\,\mathbb E[f-\hat f] + \mathbb E[(f-\hat f)^2] = \sigma^2 + \mathbb E[(f-\hat f)^2].')
        + F(r'\mathbb E[(f-\hat f)^2] = \mathbb E[(f-\bar f + \bar f-\hat f)^2] = (f-\bar f)^2 + 2(f-\bar f)\underbrace{\mathbb E[\bar f-\hat f]}_{=0} + \mathbb E[(\hat f-\bar f)^2].')
        + '<p>Para MCO con ' + f('p') + ' funciones base, la varianza promedio en los puntos de entrenamiento es ' + f(r'\frac1n\mathrm{tr}\,\mathrm{Var}(Hy) = \frac{\sigma^2}{n}\mathrm{tr}(HH^\top) = \sigma^2\frac pn') + ': crece <b>linealmente</b> con el número de parámetros.</p>')
    + ojo('El sesgo y la varianza no se pueden medir con un solo conjunto de datos: requieren imaginar muchos conjuntos de entrenamiento. En simulación sí se puede (ejercicio 1). En datos reales se mira su efecto conjunto con validación: el error de validación baja y luego sube al agregar complejidad.'),
    demo(SENO + """for nodos in [2, 5, 9, 30]:
    xi = np.linspace(0, 10, nodos + 2)[1:-1]
    base = lambda t: np.column_stack([np.ones_like(t), t] + [np.maximum(0, t - k) for k in xi])
    b = np.linalg.lstsq(base(x_tr), y_tr, rcond=None)[0]
    rmse = lambda t, u: np.sqrt(np.mean((base(t) @ b - u) ** 2))
    print(f'{nodos:2d} nodos   RMSE entrenamiento {rmse(x_tr, y_tr):.3f}   prueba {rmse(x_te, y_te):.3f}')"""),
    Ej('<p><b>Sesgo y varianza por simulación.</b> Diseño fijo ' + c('x = np.linspace(-3, 3, 30)') + ', ' + f(r'y=\sin x+\varepsilon') + ', ' + f(r'\varepsilon\sim\mathcal N(0;0{,}3^2)') + '. En 300 réplicas (cada una sortea un vector de 30 ruidos con ' + c('rng = np.random.default_rng(0)') + ') ajusta polinomios de grado 1, 3 y 9 con ' + c('np.polyfit') + ' y predice en ' + f(r'x_0=2{,}5') + '. '
       'Guarda ' + c('[sesgo²_1, sesgo²_3, sesgo²_9, var_1, var_3, var_9]') + ' (varianza con ' + c('np.var') + ').</p>',
       """rng = np.random.default_rng(0)
x = np.linspace(-3, 3, 30)
x0, grados = 2.5, [1, 3, 9]
pred = {g: [] for g in grados}
for _ in range(300):
    y = np.sin(x) + rng.normal(0, 0.3, 30)
    for g in grados:
        pred[g].append(np.polyval(np.polyfit(x, y, g), x0))
sesgo2 = [...]
var = [...]
resultado = np.array(sesgo2 + var)""",
       """rng = np.random.default_rng(0)
x = np.linspace(-3, 3, 30)
x0, grados = 2.5, [1, 3, 9]
pred = {g: [] for g in grados}
for _ in range(300):
    y = np.sin(x) + rng.normal(0, 0.3, 30)
    for g in grados:
        pred[g].append(np.polyval(np.polyfit(x, y, g), x0))
sesgo2 = [(np.mean(pred[g]) - np.sin(x0)) ** 2 for g in grados]
var = [np.var(pred[g]) for g in grados]
resultado = np.array(sesgo2 + var)""",
       'sesgo² = (promedio de las predicciones − sin(x0))²; varianza = np.var de las predicciones.', orden=True),
    Ej('<p>Ajusta a los datos de seno una regresión con base de <b>bisagras</b>: ' + f(r'1,\ x,\ (x-\xi)_+') + ' con nodos ' + f(r'\xi=1,2,\dots,9') + '. Compara su RMSE de prueba con el de una recta. Guarda ' + c('[rmse_recta, rmse_bisagras]') + '.</p>',
       SENO + """def base(t, nodos):
    return np.column_stack([np.ones_like(t), t] + [np.maximum(0, t - k) for k in nodos])
def rmse_prueba(nodos):
    b = ...
    return np.sqrt(np.mean((base(x_te, nodos) @ b - y_te) ** 2))
resultado = [rmse_prueba([]), rmse_prueba(range(1, 10))]""",
       SENO + """def base(t, nodos):
    return np.column_stack([np.ones_like(t), t] + [np.maximum(0, t - k) for k in nodos])
def rmse_prueba(nodos):
    b = np.linalg.lstsq(base(x_tr, nodos), y_tr, rcond=None)[0]
    return np.sqrt(np.mean((base(x_te, nodos) @ b - y_te) ** 2))
resultado = [rmse_prueba([]), rmse_prueba(range(1, 10))]""",
       'b = np.linalg.lstsq(base(x_tr, nodos), y_tr, rcond=None)[0]', orden=True),
    Ej('<p>¿Cuántos términos (con el intercepto) tiene un polinomio completo de grado ' + f('M=3') + ' en ' + f('d=5,\\ 20') + ' y ' + f('100') + ' variables? Usa ' + c('math.comb') + '. Guarda la lista de tres números.</p>',
       "import math\nresultado = [... for d in (5, 20, 100)]", "import math\nresultado = [math.comb(d + 3, 3) for d in (5, 20, 100)]",
       'Hay comb(d + M, M) monomios de grado ≤ M en d variables.', orden=True),
    propuestos([
        ('Muestra que el número de monomios de grado a lo más ' + f('M') + ' en ' + f('d') + ' variables es ' + f(r'\binom{d+M}{M}') + '.',
         'Un monomio ' + f(r'x_1^{a_1}\cdots x_d^{a_d}') + ' con ' + f(r'\sum a_j\le M') + ' corresponde a soluciones de ' + f(r'a_1+\dots+a_d+a_{d+1} = M') + ' con una variable de holgura. Por "estrellas y barras", hay ' + f(r'\binom{M+d}{d}=\binom{d+M}{M}') + '.'),
        ('Un estimador "tonto" ignora los datos y predice siempre ' + f(r'\hat f(x_0)=c') + '. ¿Cuánto vale su varianza? ¿Y su sesgo? ¿Cuándo le gana a MCO?',
         'Varianza 0 y sesgo ' + f(r'f(x_0)-c') + '. Le gana a un estimador insesgado de varianza ' + f('v') + ' cuando ' + f(r'(f(x_0)-c)^2 < v') + ': con pocos datos y mucho ruido, un sesgo chico puede convenir. Es la lógica de la regularización.'),
        ('Para MCO con ' + f('p') + ' funciones base y ' + f('n') + ' datos, el error de entrenamiento promedio esperado es ' + f(r'\sigma^2(n-p)/n') + ' (sin sesgo). ¿Cuánto vale el error esperado en los mismos ' + f('x_i') + ' con ruido nuevo? Interpreta la diferencia.',
         'Con ruido nuevo: ' + f(r'\sigma^2 + \sigma^2p/n') + ' (ruido + varianza promedio). La diferencia es ' + f(r'2\sigma^2p/n') + ': el <b>optimismo</b> del error de entrenamiento, que crece con ' + f('p') + '. Es la base del ' + f(r'C_p') + ' de Mallows y del AIC.'),
    ]),
    check([
        ('¿Por qué un polinomio de grado 9 sigue siendo un "modelo lineal"?', 'Porque es lineal en los parámetros β; lo no lineal son las funciones base de x.'),
        ('¿Qué término de la descomposición no se puede reducir con ningún modelo?', 'El ruido σ², la variación de y que x no explica.'),
        ('¿Por qué los polinomios de grado alto se portan mal en los bordes?', 'Son globales y allí hay pocos datos que los anclen: la varianza de la predicción se dispara.'),
    ]),
])

# ============================================================ ridge y lasso
ZST = REG + COLS + "Z = df[cols].to_numpy(float)\nZ = (Z - Z.mean(axis=0)) / Z.std(axis=0)   # estandarizadas\ny = df['paes_mat'].to_numpy(float)\nyc = y - y.mean()                           # centrada: el intercepto no se penaliza\nn, p = Z.shape\n"
ridge = Lec('ridge-lasso', 'Ridge y lasso: forma cerrada, priors y umbral suave', 'Ridge como MAP gaussiano y encogimiento en la SVD; lasso como MAP de Laplace y descenso por coordenadas', 'Intermedio', [
    ideas('<b>Ridge</b> agrega ' + f(r'\lambda\lVert\beta\rVert_2^2') + ' y tiene forma cerrada ' + f(r'\hat\beta=(X^\top X+\lambda I)^{-1}X^\top y') + ': siempre invertible, encoge todos los coeficientes.',
          '<b>Lasso</b> agrega ' + f(r'\lambda\lVert\beta\rVert_1') + ': no tiene forma cerrada, pero cada coordenada sí, el <b>umbral suave</b>. Por eso deja coeficientes exactamente en cero.',
          'Ambos son estimadores MAP: ridge corresponde a un prior gaussiano sobre ' + f(r'\beta') + ' y lasso a uno de Laplace, con ' + f(r'\lambda=\sigma^2/\tau^2') + ' (varianza del ruido / varianza del prior) en ridge y ' + f(r'\lambda=\sigma^2/b') + ' (escala ' + f('b') + ' del prior) en lasso.'),
    formula('Ridge', r'\hat\beta_\lambda = \arg\min_\beta\ \lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert^2 = (X^\top X+\lambda I)^{-1}X^\top y')
    + deriv('Derivación y lectura en la SVD', '<p>El gradiente es ' + f(r'-2X^\top(y-X\beta)+2\lambda\beta') + '; igualando a cero, ' + f(r'(X^\top X+\lambda I)\beta = X^\top y') + '. Para ' + f(r'\lambda>0') + ' la matriz es definida positiva, así que hay solución única aunque haya colinealidad o ' + f('p>n') + '.</p>'
        + '<p>Con la SVD ' + f(r'X = UDV^\top') + ' (valores singulares ' + f('d_j') + '):</p>'
        + F(r'X\hat\beta_\lambda = \sum_j u_j\,\frac{d_j^2}{d_j^2+\lambda}\,u_j^\top y,\qquad \mathrm{gl}(\lambda) = \mathrm{tr}\big(X(X^\top X+\lambda I)^{-1}X^\top\big) = \sum_j\frac{d_j^2}{d_j^2+\lambda}.')
        + '<p>MCO proyecta en cada dirección principal con factor 1; ridge encoge la dirección ' + f('j') + ' por ' + f(r'd_j^2/(d_j^2+\lambda)') + ': casi nada en las direcciones de mucha varianza y mucho en las de poca (justo donde MCO es inestable). '
          'Los <b>grados de libertad efectivos</b> ' + f(r'\mathrm{gl}(\lambda)') + ' bajan de ' + f('p') + ' (con ' + f(r'\lambda=0') + ') a 0.</p>')
    + deriv('Ridge es el MAP con prior gaussiano', '<p>Con ' + f(r'y\mid\beta\sim\mathcal N(X\beta,\sigma^2I)') + ' y ' + f(r'\beta\sim\mathcal N(0,\tau^2I)') + ', la posterior cumple</p>'
        + F(r'-\log p(\beta\mid y) = \frac{1}{2\sigma^2}\lVert y-X\beta\rVert^2 + \frac{1}{2\tau^2}\lVert\beta\rVert^2 + C \ \propto\ \lVert y-X\beta\rVert^2 + \frac{\sigma^2}{\tau^2}\lVert\beta\rVert^2.')
        + '<p>Maximizar la posterior (MAP) es ridge con ' + f(r'\lambda=\sigma^2/\tau^2') + ': un prior más estrecho ' + f(r'(\tau\downarrow)') + ' es más regularización. Con un prior de Laplace ' + f(r'p(\beta_j)\propto e^{-|\beta_j|/b}') + ' el término es ' + f(r'\lVert\beta\rVert_1/b') + ': multiplicando por ' + f(r'\sigma^2') + ' queda el lasso de abajo, ' + f(r'\tfrac12\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert_1') + ', con ' + f(r'\lambda = \sigma^2/b') + '.</p>')
    + formula('Lasso y el umbral suave', r'\min_\beta\ \tfrac12\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert_1,\qquad \hat\beta_j \leftarrow \frac{S\big(x_j^\top r_{(j)},\ \lambda\big)}{x_j^\top x_j},\qquad S(z,\lambda)=\mathrm{sign}(z)\max(|z|-\lambda,\,0)',
              f(r'r_{(j)} = y-\sum_{k\ne j}x_k\beta_k') + ' es el residuo parcial, sin la variable ' + f('j') + '.')
    + deriv('Derivación del paso por coordenadas', '<p>Fijando todas las coordenadas menos la ' + f('j') + ', la función en ' + f(r'b=\beta_j') + ' es ' + f(r'g(b)=\tfrac12\lVert r_{(j)}-x_jb\rVert^2+\lambda|b| + C') + '. Como ' + f('|b|') + ' no es derivable en 0, se usa la <b>subderivada</b>: ' + f(r'\partial|b| = \{\mathrm{sign}(b)\}') + ' si ' + f(r'b\neq0') + ' y ' + f('[-1,1]') + ' si ' + f('b=0') + '. Con ' + f(r'z=x_j^\top r_{(j)}') + ' y ' + f(r'a=x_j^\top x_j') + ', el óptimo cumple ' + f(r'0\in ab - z + \lambda\,\partial|b|') + ':</p>'
        + '<ul><li>si ' + f('b>0') + ': ' + f(r'b=(z-\lambda)/a') + ', válido solo si ' + f(r'z>\lambda') + ';</li><li>si ' + f('b<0') + ': ' + f(r'b=(z+\lambda)/a') + ', válido solo si ' + f(r'z<-\lambda') + ';</li><li>si ' + f('b=0') + ': hace falta ' + f(r'z\in[-\lambda,\lambda]') + '.</li></ul>'
        + '<p>Juntando los tres casos, ' + f(r'b = S(z,\lambda)/a') + '. Si la correlación de la variable con el residuo parcial no supera ' + f(r'\lambda') + ', el coeficiente queda en <b>cero exacto</b>. Ciclar sobre las coordenadas converge al óptimo porque la función es convexa y la parte no diferenciable se separa por coordenadas (Tseng, 2001).</p>')
    + '<p>Geométricamente, la bola ' + f(r'\ell_1') + ' tiene puntas en los ejes: las curvas de nivel de la suma de cuadrados suelen tocarla en una punta, donde algunas coordenadas son cero. La bola ' + f(r'\ell_2') + ' es redonda y casi nunca da ceros exactos.</p>'
    + ojo('Estandariza las variables antes de penalizar (si no, la penalización castiga más a las variables medidas en unidades chicas) y <b>no penalices el intercepto</b>: centra ' + f('y') + ' o ajústalo aparte. '
          'Y cuidado con la escala de ' + f(r'\lambda') + ': ' + c('sklearn.linear_model.Lasso') + ' minimiza ' + f(r'\frac{1}{2n}\lVert y-X\beta\rVert^2+\alpha\lVert\beta\rVert_1') + ', así que ' + f(r'\alpha=\lambda/n') + '; ' + c('Ridge') + ' usa ' + f(r'\alpha=\lambda') + ' sin dividir.'),
    receta('Lasso por descenso de coordenadas', ['Estandariza ' + f('X') + ', centra ' + f('y') + ' y parte con ' + f(r'\beta=0') + ' y ' + f('r=y') + '.',
        'Para cada ' + f('j') + ': suma de vuelta su aporte ' + f(r'r_{(j)} = r + x_j\beta_j') + ', calcula ' + f(r'\beta_j = S(x_j^\top r_{(j)},\lambda)/x_j^\top x_j') + ' y actualiza ' + f(r'r = r_{(j)} - x_j\beta_j') + '.',
        'Repite las pasadas hasta que los coeficientes casi no cambien.']),
    demo(ZST + """from sklearn.linear_model import Ridge, Lasso
for lam in [0, 100, 1000, 10000]:
    b = np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ yc)
    d = np.linalg.svd(Z, compute_uv=False)
    print(f'lambda={lam:6d}  coef={b.round(2)}  gl={np.sum(d**2 / (d**2 + lam)):.2f}')
print('sklearn Lasso(alpha=10):', Lasso(alpha=10).fit(Z, y).coef_.round(2))""", pkgs='scikit-learn'),
    Ej('<p>Calcula ridge en forma cerrada con ' + f(r'\lambda=500') + ' sobre las 5 variables estandarizadas y ' + f('y') + ' centrada. Debe coincidir con ' + c('Ridge(alpha=500).fit(Z, y).coef_') + '. Guarda los 5 coeficientes.</p>',
       ZST + "lam = 500\nbeta = ...\nresultado = beta",
       ZST + "lam = 500\nbeta = np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ yc)\nresultado = beta",
       'np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ yc)', orden=True),
    Ej('<p>Implementa el umbral suave ' + f(r'S(z,\lambda)') + ' vectorizado (sin ' + c('if') + ') y aplícalo a ' + c('z = [-3, -0.5, 0, 0.8, 2.5]') + ' con ' + f(r'\lambda=1') + '.</p>',
       "def S(z, lam):\n    return ...\nresultado = S(np.array([-3, -0.5, 0, 0.8, 2.5]), 1.0)",
       "def S(z, lam):\n    return np.sign(z) * np.maximum(np.abs(z) - lam, 0)\nresultado = S(np.array([-3, -0.5, 0, 0.8, 2.5]), 1.0)",
       'np.sign(z) * np.maximum(np.abs(z) − lam, 0)', orden=True),
    Ej('<p>Programa lasso por coordenadas (200 pasadas) con ' + f(r'\lambda = 10n') + ', para que coincida con ' + c('Lasso(alpha=10)') + ' de scikit-learn. Guarda los 5 coeficientes: alguno debería quedar en cero exacto.</p>',
       ZST + """lam = 10 * n
S = lambda z, l: np.sign(z) * np.maximum(np.abs(z) - l, 0)
beta = np.zeros(p)
r = yc.copy()
for _ in range(200):
    for j in range(p):
        r = r + Z[:, j] * beta[j]          # residuo parcial sin la variable j
        beta[j] = ...
        r = r - Z[:, j] * beta[j]
resultado = beta""",
       ZST + """lam = 10 * n
S = lambda z, l: np.sign(z) * np.maximum(np.abs(z) - l, 0)
beta = np.zeros(p)
r = yc.copy()
for _ in range(200):
    for j in range(p):
        r = r + Z[:, j] * beta[j]          # residuo parcial sin la variable j
        beta[j] = S(Z[:, j] @ r, lam) / (Z[:, j] @ Z[:, j])
        r = r - Z[:, j] * beta[j]
resultado = beta""",
       'beta[j] = S(Z[:, j] @ r, lam) / (Z[:, j] @ Z[:, j])', orden=True, rt=0.002),
    propuestos([
        ('Con un solo predictor estandarizado (' + f(r'x^\top x = n') + ') y ' + f(r'z = x^\top y') + ', escribe ridge y lasso en función del coeficiente de MCO ' + f(r'\hat b = z/n') + '. Dibuja ambos contra ' + f(r'\hat b') + '.',
         'Ridge: ' + f(r'\hat b\,n/(n+\lambda)') + ', una recta de pendiente menor que 1 (encoge proporcionalmente). Lasso: ' + f(r'S(z,\lambda)/n = \mathrm{sign}(\hat b)\max(|\hat b|-\lambda/n,0)') + ': cero en ' + f(r'[-\lambda/n,\lambda/n]') + ' y luego paralela a la identidad, desplazada ' + f(r'\lambda/n') + '.'),
        ('Muestra que si dos columnas de ' + f('X') + ' son idénticas, ridge les da el mismo coeficiente. ¿Qué hace lasso?',
         'Si ' + f(r'x_1=x_2') + ', la pérdida depende de ' + f(r'\beta_1+\beta_2') + ' y la penalización ' + f(r'\beta_1^2+\beta_2^2') + ', con suma fija, es mínima en ' + f(r'\beta_1=\beta_2') + ' (desigualdad entre medias). Lasso penaliza ' + f(r'|\beta_1|+|\beta_2|') + ', que es constante para cualquier reparto del mismo signo: la solución no es única y en la práctica elige una de las dos. La red elástica mezcla ambas penalizaciones para repartir.'),
        ('Calcula ' + f(r'\mathrm{gl}(\lambda)') + ' para valores singulares ' + f(r'd=(10,\,3,\,1)') + ' y ' + f(r'\lambda = 1, 9, 100') + '.',
         f(r'\lambda=1') + ': ' + f(r'100/101+9/10+1/2\approx2{,}39') + '. ' + f(r'\lambda=9') + ': ' + f(r'100/109+9/18+1/10\approx1{,}52') + '. ' + f(r'\lambda=100') + ': ' + f(r'0{,}5+0{,}083+0{,}0099\approx0{,}59') + '. La dirección de menor varianza es la primera en "apagarse".'),
    ]),
    check([
        ('¿Por qué ridge siempre tiene solución única con λ > 0?', 'Porque X^T X + λI es definida positiva, aunque X^T X sea singular.'),
        ('¿Qué propiedad de la penalización ℓ1 produce ceros exactos?', 'Su no diferenciabilidad en 0: el subgradiente admite un intervalo, y si |x_j^T r| ≤ λ el óptimo es 0.'),
        ('¿Qué prior corresponde a lasso?', 'Uno de Laplace (doble exponencial) centrado en 0 para cada coeficiente; lasso es su estimador MAP.'),
    ]),
])

# ============================================================ regresión bayesiana
BAY = """rng = np.random.default_rng(2)
x = rng.uniform(-1, 1, 15)
sigma, tau = 0.4, 1.0                       # ruido conocido y escala del prior
y = 0.5 + 2 * x + rng.normal(0, sigma, 15)
X = np.column_stack([np.ones_like(x), x])
"""
bayes = Lec('bayes-reg', 'Inferencia bayesiana y regresión lineal bayesiana', 'Prior, posterior y predictiva: beta-binomial y el caso lineal-gaussiano derivado', 'Intermedio', [
    ideas('En el enfoque bayesiano los parámetros son variables aleatorias: ' + f(r'p(\theta\mid D)\propto p(D\mid\theta)\,p(\theta)') + '. El resultado no es un número sino una <b>distribución</b> que resume la incertidumbre.',
          'Con priors <b>conjugados</b> la posterior es de la misma familia que el prior y se calcula a mano: beta para proporciones, gaussiana para la regresión lineal.',
          'La <b>predictiva</b> integra sobre los parámetros: su varianza suma el ruido y la incertidumbre de ' + f(r'\beta') + ', que crece lejos de los datos.'),
    '<h3>Calentamiento: una proporción</h3><p>Con ' + f(r'k') + ' éxitos en ' + f('n') + ' ensayos y prior ' + f(r'p\sim\mathrm{Beta}(a,b)') + ':</p>'
    + F(r'p(p\mid k)\ \propto\ p^k(1-p)^{n-k}\cdot p^{a-1}(1-p)^{b-1} = p^{a+k-1}(1-p)^{b+n-k-1}\ \Longrightarrow\ p\mid k\sim\mathrm{Beta}(a+k,\ b+n-k).')
    + '<p>La media posterior ' + f(r'\frac{a+k}{a+b+n}') + ' es un promedio ponderado entre la media del prior ' + f(r'\frac{a}{a+b}') + ' y la proporción observada ' + f('k/n') + ', con pesos ' + f('a+b') + ' y ' + f('n') + ': el prior vale como ' + f('a+b') + ' observaciones previas. '
      'Un <b>intervalo de credibilidad</b> de 95 % son los cuantiles 2,5 % y 97,5 % de la posterior: dice "con probabilidad 0,95, ' + f('p') + ' está aquí", algo que un intervalo de confianza no dice.</p>'
    + '<h3>Regresión lineal bayesiana</h3><p>Modelo: ' + f(r'y\mid X,\beta\sim\mathcal N(X\beta,\sigma^2I)') + ' con ' + f(r'\sigma^2') + ' conocido y prior ' + f(r'\beta\sim\mathcal N(m_0,S_0)') + '.</p>'
    + formula('Posterior y predictiva', r'\beta\mid y\sim\mathcal N(m_N,S_N),\quad S_N^{-1}=S_0^{-1}+\tfrac{1}{\sigma^2}X^\top X,\quad m_N = S_N\Big(S_0^{-1}m_0+\tfrac{1}{\sigma^2}X^\top y\Big);\qquad y_*\mid x_*,y\sim\mathcal N\big(x_*^\top m_N,\ \sigma^2+x_*^\top S_Nx_*\big)')
    + deriv('Derivación completando el cuadrado', '<p>El log de la posterior es, salvo constantes,</p>'
        + F(r'-\tfrac{1}{2\sigma^2}(y-X\beta)^\top(y-X\beta) - \tfrac12(\beta-m_0)^\top S_0^{-1}(\beta-m_0) = -\tfrac12\beta^\top\underbrace{\Big(S_0^{-1}+\tfrac{X^\top X}{\sigma^2}\Big)}_{S_N^{-1}}\beta + \beta^\top\underbrace{\Big(S_0^{-1}m_0+\tfrac{X^\top y}{\sigma^2}\Big)}_{S_N^{-1}m_N} + C.')
        + '<p>Una forma cuadrática ' + f(r'-\frac12\beta^\top A\beta+\beta^\top b') + ' es el log de una gaussiana con precisión ' + f('A') + ' y media ' + f(r'A^{-1}b') + ' (expande ' + f(r'-\frac12(\beta-\mu)^\top A(\beta-\mu)') + ' para verlo). De ahí ' + f('S_N') + ' y ' + f('m_N') + '.</p>'
        + '<p>Para la predictiva, ' + f(r'y_* = x_*^\top\beta+\varepsilon_*') + ' con ' + f(r'\beta\mid y') + ' gaussiano e independiente de ' + f(r'\varepsilon_*\sim\mathcal N(0,\sigma^2)') + '. Una combinación lineal de gaussianas independientes es gaussiana: media ' + f(r'x_*^\top m_N') + ' y varianza ' + f(r'x_*^\top S_Nx_* + \sigma^2') + '.</p>'
        + '<p>Con ' + f(r'm_0=0') + ' y ' + f(r'S_0=\tau^2I') + ': ' + f(r'm_N = (X^\top X+\tfrac{\sigma^2}{\tau^2}I)^{-1}X^\top y') + ', exactamente <a href="#ridge-lasso">ridge</a> con ' + f(r'\lambda=\sigma^2/\tau^2') + '. La media posterior coincide con el MAP porque la posterior gaussiana es simétrica.</p>')
    + '<p>La <b>evidencia</b> o verosimilitud marginal integra ' + f(r'\beta') + ': ' + f(r'y\sim\mathcal N(Xm_0,\ \sigma^2I+XS_0X^\top)') + '. Maximizarla en ' + f(r'\tau') + ' y ' + f(r'\sigma') + ' (Bayes empírico) es una alternativa a la validación cruzada para elegir la regularización; es lo que hace ' + c('BayesianRidge') + ' de scikit-learn.</p>'
    + ojo('La posterior depende del prior, sobre todo con pocos datos. Repórtalo y prueba la sensibilidad a otros priors razonables. Y la incertidumbre de la predictiva supone que el modelo es correcto: si la relación real es curva y ajustas una recta, los intervalos serán estrechos y equivocados.'),
    demo(BAY + """from sklearn.linear_model import Ridge
S_N = np.linalg.inv(np.eye(2) / tau**2 + X.T @ X / sigma**2)
m_N = S_N @ X.T @ y / sigma**2
print('media posterior:', m_N.round(4))
print('ridge con lambda = sigma²/tau²:', Ridge(alpha=sigma**2 / tau**2, fit_intercept=False).fit(X, y).coef_.round(4))""", pkgs='scikit-learn'),
    Ej('<p>De los primeros 25 estudiantes de Concepción, ¿qué proporción postula? Con prior ' + f(r'\mathrm{Beta}(2,2)') + ', calcula la media posterior y un intervalo de credibilidad de 95 % con ' + c('stats.beta.ppf') + '. Guarda ' + c('[media, li, ls]') + '.</p>',
       EST + "from scipy import stats\ny = df[df['comuna'] == 'Concepción']['postula'].head(25)\nk, n, a, b = y.sum(), len(y), 2, 2\nmedia = ...\nli, ls = ...\nresultado = [media, li, ls]",
       EST + "from scipy import stats\ny = df[df['comuna'] == 'Concepción']['postula'].head(25)\nk, n, a, b = y.sum(), len(y), 2, 2\nmedia = (a + k) / (a + b + n)\nli, ls = stats.beta.ppf([0.025, 0.975], a + k, b + n - k)\nresultado = [media, li, ls]",
       'La posterior es Beta(a + k, b + n − k).', orden=True, pkgs='scipy'),
    Ej('<p>Calcula la posterior de ' + f(r'\beta=(\beta_0,\beta_1)') + ' para los datos simulados (ruido ' + f(r'\sigma=0{,}4') + ' conocido, prior ' + f(r'\mathcal N(0,\tau^2I)') + ' con ' + f(r'\tau=1') + '). Guarda ' + c('[m_N, desviaciones estándar posteriores]') + ' (4 números).</p>',
       BAY + "S_N = ...\nm_N = ...\nresultado = np.concatenate([m_N, np.sqrt(np.diag(S_N))])",
       BAY + "S_N = np.linalg.inv(np.eye(2) / tau**2 + X.T @ X / sigma**2)\nm_N = S_N @ X.T @ y / sigma**2\nresultado = np.concatenate([m_N, np.sqrt(np.diag(S_N))])",
       'S_N = inv(I/τ² + XᵀX/σ²); m_N = S_N Xᵀy/σ².', orden=True),
    Ej('<p>Con la misma posterior, calcula la desviación estándar <b>predictiva</b> en ' + f(r'x_*=0') + ' (en medio de los datos) y en ' + f(r'x_*=3') + ' (fuera de su rango, que es ' + f('[-1,1]') + '). Guarda ' + c('[sd_0, sd_3]') + '.</p>',
       BAY + "S_N = np.linalg.inv(np.eye(2) / tau**2 + X.T @ X / sigma**2)\ndef sd_pred(xs):\n    v = np.array([1.0, xs])\n    return ...\nresultado = [sd_pred(0), sd_pred(3)]",
       BAY + "S_N = np.linalg.inv(np.eye(2) / tau**2 + X.T @ X / sigma**2)\ndef sd_pred(xs):\n    v = np.array([1.0, xs])\n    return np.sqrt(sigma**2 + v @ S_N @ v)\nresultado = [sd_pred(0), sd_pred(3)]",
       'sqrt(σ² + vᵀ S_N v).', orden=True),
    propuestos([
        ('Con prior ' + f(r'\mathrm{Beta}(1,1)') + ' (uniforme) y 0 éxitos en 10 ensayos, da la media posterior y compárala con el EMV. ¿Por qué la diferencia es razonable?',
         'Posterior ' + f(r'\mathrm{Beta}(1,11)') + ', media ' + f(r'1/12\approx0{,}083') + '; el EMV es 0. Diez fracasos no prueban que la probabilidad sea cero: el prior evita una conclusión extrema (es la "regla de sucesión" de Laplace).'),
        ('Muestra que con ' + f(r'S_0=\tau^2I') + ' y ' + f(r'\tau\to\infty') + ', ' + f(r'm_N') + ' tiende a MCO y ' + f(r'S_N') + ' a ' + f(r'\sigma^2(X^\top X)^{-1}') + '.',
         f(r'S_0^{-1}=I/\tau^2\to0') + ', así que ' + f(r'S_N^{-1}\to X^\top X/\sigma^2') + ' y ' + f(r'm_N\to(X^\top X)^{-1}X^\top y') + '. Un prior plano reproduce los resultados frecuentistas: la covarianza posterior coincide con la varianza de muestreo del estimador MCO.'),
        ('Explica por qué actualizar la posterior con un lote de datos y luego con otro da lo mismo que usar todos juntos.',
         'La posterior del primer lote, ' + f(r'p(\beta\mid D_1)\propto p(D_1\mid\beta)p(\beta)') + ', actúa como prior del segundo: ' + f(r'p(\beta\mid D_1,D_2)\propto p(D_2\mid\beta)p(D_1\mid\beta)p(\beta)') + ' si los lotes son condicionalmente independientes dado ' + f(r'\beta') + '. En las fórmulas, las precisiones ' + f(r'X^\top X/\sigma^2') + ' simplemente se suman.'),
    ]),
    check([
        ('¿Qué es un prior conjugado?', 'Uno que da una posterior de la misma familia, de modo que la actualización se hace cambiando parámetros.'),
        ('¿De qué dos fuentes viene la varianza de la predictiva?', 'Del ruido σ² y de la incertidumbre sobre β, x*ᵀ S_N x*.'),
        ('¿Qué relación hay entre la media posterior con prior N(0, τ²I) y ridge?', 'Son iguales con λ = σ²/τ².'),
    ]),
])

# ============================================================ regresión logística y softmax
LOG = EST + COLS + "Z = df[cols].to_numpy(float)\nZ = (Z - Z.mean(axis=0)) / Z.std(axis=0)\nX = np.column_stack([np.ones(len(Z)), Z])\ny = df['postula'].to_numpy(float)\nsig = lambda t: 1 / (1 + np.exp(-t))\n"
NEWTON = """w = np.zeros(X.shape[1])
for _ in range(8):
    p = sig(X @ w)
    g = X.T @ (p - y)
    H = X.T @ (X * (p * (1 - p))[:, None])
    w = w - np.linalg.solve(H, g)
"""
DIGM = """dig = pd.read_csv('digitos.csv')
X = np.column_stack([np.ones(len(dig)), dig.drop(columns='digito').to_numpy() / 16])
y = dig['digito'].to_numpy()
Y = np.eye(10)[y]                                   # one-hot
X_tr, Y_tr, X_te, y_te = X[:1400], Y[:1400], X[1400:], y[1400:]
"""
logistica = Lec('logistica', 'Regresión logística a fondo y clasificación multiclase', 'Gradiente y hessiano derivados, Newton/IRLS, separabilidad y softmax', 'Intermedio', [
    ideas('La regresión logística es el EMV del modelo ' + f(r'y\mid x\sim\text{Bernoulli}(\sigma(x^\top w))') + '. Su pérdida (entropía cruzada) es <b>convexa</b>, con gradiente ' + f(r'X^\top(p-y)') + ' y hessiano ' + f(r'X^\top WX') + '.',
          'El método de Newton converge en pocas iteraciones y equivale a resolver una regresión por mínimos cuadrados <b>ponderados</b> en cada paso (IRLS).',
          'Para ' + f('K') + ' clases se usa <b>softmax</b>: el gradiente tiene la misma forma, (probabilidad predicha − etiqueta) por ' + f('x') + '.'),
    formula('Modelo y pérdida', r'p_i = \sigma(x_i^\top w) = \frac{1}{1+e^{-x_i^\top w}},\qquad L(w) = -\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big],\qquad \log\frac{p_i}{1-p_i} = x_i^\top w')
    + '<p>El modelo es lineal en el <b>log-odds</b>: subir ' + f('x_j') + ' en una unidad multiplica las chances ' + f('p/(1-p)') + ' por ' + f(r'e^{w_j}') + ' (la <i>odds ratio</i>).</p>'
    + deriv('Derivación del gradiente y del hessiano', '<p>La sigmoide cumple ' + f(r'\sigma^\prime(t)=\sigma(t)(1-\sigma(t))') + '. Escribe la pérdida de un dato con ' + f(r't=x^\top w') + ': ' + f(r'\ell(t) = -y\log\sigma(t) - (1-y)\log(1-\sigma(t))') + '. Entonces</p>'
        + F(r'\frac{d\ell}{dt} = -y\frac{\sigma(1-\sigma)}{\sigma} + (1-y)\frac{\sigma(1-\sigma)}{1-\sigma} = -y(1-\sigma)+(1-y)\sigma = \sigma(t)-y.')
        + '<p>Por la regla de la cadena, ' + f(r'\nabla_w\ell = (\sigma(x^\top w)-y)\,x') + ' y, sumando, ' + f(r'\nabla L = X^\top(p-y)') + '. Derivando otra vez, ' + f(r'\nabla^2\ell = \sigma(1-\sigma)\,xx^\top') + ', así que</p>'
        + F(r'\nabla^2L = X^\top WX,\qquad W=\mathrm{diag}\big(p_i(1-p_i)\big),\qquad v^\top X^\top WXv = \sum_i p_i(1-p_i)(x_i^\top v)^2\ \ge 0.')
        + '<p>El hessiano es semidefinido positivo: la pérdida es convexa y cualquier mínimo local es global. A diferencia de MCO, la ecuación ' + f(r'X^\top(p-y)=0') + ' no se puede despejar: hay que iterar.</p>')
    + deriv('Newton es mínimos cuadrados reponderados (IRLS)', '<p>El paso de Newton es ' + f(r'w^{\text{nuevo}} = w - (X^\top WX)^{-1}X^\top(p-y)') + '. Sacando ' + f(r'(X^\top WX)^{-1}') + ' de factor común:</p>'
        + F(r'w^{\text{nuevo}} = (X^\top WX)^{-1}X^\top W\Big(Xw + W^{-1}(y-p)\Big) = (X^\top WX)^{-1}X^\top Wz,\qquad z = Xw+W^{-1}(y-p).')
        + '<p>Es la solución de mínimos cuadrados ponderados con pesos ' + f('W') + ' y respuesta "de trabajo" ' + f('z') + '. Cada iteración resuelve un sistema lineal; los pesos cambian y se repite. Converge cuadráticamente cerca del óptimo: típicamente en 5 a 10 iteraciones. '
          'Así ajustan los modelos lineales generalizados ' + c('statsmodels') + ' y R. Y la inversa del hessiano en el óptimo es la covarianza asintótica del EMV (<a href="#emv">lección de EMV</a>).</p>')
    + ojo('Si las clases son <b>linealmente separables</b>, el EMV no existe: escalar ' + f('w') + ' hacia infinito sigue bajando la pérdida hacia 0 y los coeficientes divergen (con avisos de no convergencia). '
          'La regularización lo arregla; por eso ' + c('LogisticRegression') + ' de scikit-learn penaliza por defecto (' + c('C=1') + ', que es ' + f(r'\lambda = 1/C') + ' sobre ' + f(r'\tfrac12\lVert w\rVert^2') + ').')
    + '<h3>Varias clases: softmax</h3>'
    + formula('Regresión logística multinomial', r'p_{ik} = \frac{e^{w_k^\top x_i}}{\sum_{j=1}^K e^{w_j^\top x_i}},\qquad L(W) = -\sum_i\sum_k y_{ik}\log p_{ik},\qquad \nabla_{w_k}L = \sum_i (p_{ik}-y_{ik})\,x_i')
    + deriv('Derivación del gradiente de softmax', '<p>Con ' + f(r'z_k = w_k^\top x') + ' y etiqueta one-hot ' + f('y') + ', ' + f(r'\ell = -\sum_k y_k z_k + \log\sum_j e^{z_j}') + ' (porque ' + f(r'\sum_k y_k=1') + '). Derivando: ' + f(r'\partial\ell/\partial z_k = -y_k + e^{z_k}/\sum_je^{z_j} = p_k-y_k') + '. La regla de la cadena da ' + f(r'(p_k-y_k)x') + '. En matrices: ' + f(r'\nabla_WL = X^\top(P-Y)') + '.</p>'
        + '<p>Sumar el mismo vector a todos los ' + f(r'w_k') + ' no cambia las probabilidades: el modelo tiene una redundancia (se fija ' + f(r'w_K=0') + ' o se regulariza). Con ' + f('K=2') + ' se recupera la logística con ' + f(r'w=w_1-w_2') + '.</p>')
    + ojo('Calcula softmax restando el máximo de cada fila: ' + f(r'\mathrm{softmax}(z) = \mathrm{softmax}(z-\max_j z_j)') + '. Sin eso, ' + f(r'e^{1000}') + ' es infinito y el resultado es ' + c('nan') + '. El mismo truco sirve para ' + f(r'\log\sum e^{z_j}') + ' (log-sum-exp).'),
    demo(LOG + NEWTON + """import statsmodels.api as sm
print('Newton a mano:', w.round(4))
print('statsmodels  :', sm.Logit(y, X).fit(disp=0).params.round(4))""", pkgs='statsmodels'),
    Ej('<p>Programa Newton para la logística de ' + c('postula') + ' con las 5 variables estandarizadas e intercepto: 8 iteraciones desde ' + f('w=0') + '. Completa el gradiente y el hessiano. Guarda ' + c('w') + '.</p>',
       LOG + "w = np.zeros(X.shape[1])\nfor _ in range(8):\n    p = sig(X @ w)\n    g = ...\n    H = ...\n    w = w - np.linalg.solve(H, g)\nresultado = w",
       LOG + NEWTON + "resultado = w",
       'g = X.T @ (p − y); H = X.T @ (X * (p*(1−p))[:, None]) (multiplica cada fila por su peso).', orden=True),
    Ej('<p>Con el ' + c('w') + ' de Newton, calcula los errores estándar como la raíz de la diagonal de ' + f(r'(X^\top WX)^{-1}') + ' y los <i>odds ratio</i> ' + f(r'e^{w_j}') + ' de las 5 variables (sin el intercepto). Guarda ' + c('[errores estándar (6), odds ratio (5)]') + '.</p>',
       LOG + NEWTON + "p = sig(X @ w)\nH = X.T @ (X * (p * (1 - p))[:, None])\nse = ...\nodds = ...\nresultado = np.concatenate([se, odds])",
       LOG + NEWTON + "p = sig(X @ w)\nH = X.T @ (X * (p * (1 - p))[:, None])\nse = np.sqrt(np.diag(np.linalg.inv(H)))\nodds = np.exp(w[1:])\nresultado = np.concatenate([se, odds])",
       'se = sqrt(diag(inv(H))); odds = exp(w[1:]).', orden=True),
    Ej('<p>Entrena una regresión <b>softmax</b> para los dígitos (10 clases, píxeles divididos por 16, con intercepto) por descenso de gradiente: 300 pasos con tasa 0,5 sobre ' + f(r'\frac1n X^\top(P-Y)') + ', desde ' + f('W=0') + ', con las primeras 1.400 imágenes. Completa un softmax estable y guarda la exactitud en las imágenes restantes.</p>',
       DIGM + """def softmax(S):
    ...
W = np.zeros((X.shape[1], 10))
for _ in range(300):
    P = softmax(X_tr @ W)
    W -= 0.5 * X_tr.T @ (P - Y_tr) / len(X_tr)
resultado = np.mean(np.argmax(X_te @ W, axis=1) == y_te)""",
       DIGM + """def softmax(S):
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)
W = np.zeros((X.shape[1], 10))
for _ in range(300):
    P = softmax(X_tr @ W)
    W -= 0.5 * X_tr.T @ (P - Y_tr) / len(X_tr)
resultado = np.mean(np.argmax(X_te @ W, axis=1) == y_te)""",
       'E = np.exp(S − S.max(axis=1, keepdims=True)); divide por la suma de cada fila.'),
    propuestos([
        ('Muestra que con ' + f('K=2') + ' clases, el modelo softmax es una regresión logística. ¿Qué vector de pesos le corresponde?',
         f(r'p_1 = \frac{e^{w_1^\top x}}{e^{w_1^\top x}+e^{w_2^\top x}} = \frac{1}{1+e^{-(w_1-w_2)^\top x}} = \sigma\big((w_1-w_2)^\top x\big)') + '. Solo se identifica la diferencia ' + f(r'w=w_1-w_2') + '.'),
        ('Datos 1D: ' + f(r'x=(-2,-1,1,2)') + ', ' + f(r'y=(0,0,1,1)') + ', sin intercepto. Escribe la pérdida en función de ' + f('w') + ' y explica por qué no tiene mínimo. ¿Qué pasa con una penalización ' + f(r'\tfrac\lambda2w^2') + '?',
         f(r'L(w) = 2\log(1+e^{-2w}) + 2\log(1+e^{-w})') + ' (por simetría). Es estrictamente decreciente y tiende a 0 cuando ' + f(r'w\to\infty') + ': no hay mínimo porque los datos son separables. Con la penalización, ' + f(r'L(w)+\frac\lambda2w^2') + ' tiende a infinito y tiene un mínimo único finito.'),
        ('En el ejercicio 2, el coeficiente estandarizado de ' + c('quintil') + ' sale ' + f(r'w\approx0{,}406') + ' con error estándar ' + f(r'\approx0{,}043') + '. Da e interpreta su odds ratio con un intervalo de 95 %.',
         f(r'e^{0{,}406}\approx1{,}50') + ', intervalo ' + f(r'[e^{0{,}406-1{,}96\cdot0{,}043},\ e^{0{,}406+1{,}96\cdot0{,}043}] \approx [1{,}38;\ 1{,}63]') + '. Subir una desviación estándar en el quintil (unos 1,4 quintiles) multiplica las chances de postular por cerca de 1,5, con las demás variables fijas. Es asociación, no efecto causal: el quintil va junto con muchas otras diferencias.'),
    ]),
    check([
        ('¿Por qué la logística no tiene forma cerrada y MCO sí?', 'Porque X^T(p − y) = 0 es no lineal en w (p pasa por la sigmoide).'),
        ('¿Qué pesos usa IRLS en cada iteración?', 'p_i(1 − p_i): más peso a los puntos con probabilidad cercana a 0,5.'),
        ('¿Qué le pasa al EMV logístico con datos separables?', 'No existe: los coeficientes crecen sin límite. Se regulariza.'),
    ]),
])

# ============================================================ LDA, QDA y naive Bayes
DIGB = "dig = pd.read_csv('digitos.csv')\nX = (dig.drop(columns='digito').to_numpy() >= 8).astype(int)\ny = dig['digito'].to_numpy()\nX_tr, y_tr, X_te, y_te = X[:1400], y[:1400], X[1400:], y[1400:]\n"
discr = Lec('discriminante', 'Análisis discriminante (LDA y QDA) y naive Bayes', 'Clasificación generativa con Bayes: fronteras lineales y cuadráticas derivadas, y el supuesto ingenuo', 'Intermedio', [
    ideas('Un clasificador <b>generativo</b> modela cómo se ve cada clase, ' + f(r'p(x\mid y=k)') + ', y la proporción de cada una, ' + f(r'\pi_k') + '. Bayes da ' + f(r'p(y=k\mid x)\propto\pi_k\,p(x\mid y=k)') + '.',
          'Con gaussianas de covarianza <b>común</b> (LDA) la frontera es un hiperplano; con covarianzas distintas (QDA), una cuádrica.',
          '<b>Naive Bayes</b> supone que las variables son independientes dentro de cada clase: muchos menos parámetros, probabilidades mal calibradas pero buenas decisiones con frecuencia.'),
    formula('Funciones discriminantes', r'\delta_k(x) = \log\pi_k - \tfrac12\log|\Sigma_k| - \tfrac12(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)\quad(\text{QDA}),\qquad \delta_k(x) = x^\top\Sigma^{-1}\mu_k - \tfrac12\mu_k^\top\Sigma^{-1}\mu_k + \log\pi_k\quad(\text{LDA})',
              'Se clasifica en la clase con mayor ' + f(r'\delta_k(x)') + '; las probabilidades son ' + f(r'\mathrm{softmax}(\delta(x))') + '.')
    + deriv('Derivación: por qué LDA es lineal y QDA cuadrática', '<p>Con ' + f(r'x\mid k\sim\mathcal N(\mu_k,\Sigma_k)') + ', ' + f(r'\log[\pi_kp(x\mid k)] = \log\pi_k - \frac d2\log2\pi - \frac12\log|\Sigma_k| - \frac12(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)') + '. Quitando lo que no depende de ' + f('k') + ' queda el ' + f(r'\delta_k') + ' de QDA, cuadrático en ' + f('x') + '.</p>'
        + '<p>Si todas las clases comparten ' + f(r'\Sigma') + ', expandimos ' + f(r'(x-\mu_k)^\top\Sigma^{-1}(x-\mu_k) = x^\top\Sigma^{-1}x - 2x^\top\Sigma^{-1}\mu_k + \mu_k^\top\Sigma^{-1}\mu_k') + '. El término ' + f(r'x^\top\Sigma^{-1}x') + ' y ' + f(r'\log|\Sigma|') + ' son iguales para todas las clases y se cancelan al comparar: queda el ' + f(r'\delta_k') + ' de LDA, lineal en ' + f('x') + '.</p>'
        + '<p>Para dos clases, la log-razón de posteriores es</p>'
        + F(r'\log\frac{p(1\mid x)}{p(0\mid x)} = \delta_1(x)-\delta_0(x) = x^\top\underbrace{\Sigma^{-1}(\mu_1-\mu_0)}_{w} \underbrace{- \tfrac12\big(\mu_1^\top\Sigma^{-1}\mu_1-\mu_0^\top\Sigma^{-1}\mu_0\big) + \log\tfrac{\pi_1}{\pi_0}}_{b}.')
        + '<p>Es la <b>misma forma</b> que la regresión logística. La diferencia está en cómo se estiman ' + f('w') + ' y ' + f('b') + ': LDA usa medias y covarianzas (EMV de la conjunta), la logística maximiza la verosimilitud condicional. Si los datos son gaussianos, LDA es más eficiente; si no, la logística es más robusta.</p>')
    + '<p>Estimadores: ' + f(r'\hat\pi_k = n_k/n') + ', ' + f(r'\hat\mu_k') + ' el promedio de la clase, y la covarianza común ' + f(r'\hat\Sigma = \frac{1}{n-K}\sum_k\sum_{i:y_i=k}(x_i-\hat\mu_k)(x_i-\hat\mu_k)^\top') + '.</p>'
    + tabla(['modelo', 'parámetros de covarianza con ' + f('d') + ' variables y ' + f('K') + ' clases', 'frontera'], [
        ['LDA', f(r'd(d+1)/2'), 'lineal'], ['QDA', f(r'K\,d(d+1)/2'), 'cuadrática'], ['naive Bayes gaussiano', f(r'K\,d'), 'cuadrática (ejes alineados)']])
    + '<h3>Naive Bayes</h3><p>Supone ' + f(r'p(x\mid k)=\prod_j p(x_j\mid k)') + '. Para variables binarias (píxeles encendidos o no), ' + f(r'p(x_j=1\mid k)=\theta_{kj}') + ' y</p>'
    + F(r'\log p(y=k\mid x) = \log\pi_k + \sum_j\big[x_j\log\theta_{kj} + (1-x_j)\log(1-\theta_{kj})\big] + C,\qquad \hat\theta_{kj} = \frac{n_{kj}+1}{n_k+2}')
    + '<p>El "+1, +2" es el <b>suavizado de Laplace</b>: la media posterior con prior ' + f(r'\mathrm{Beta}(1,1)') + ' (<a href="#bayes-reg">lección bayesiana</a>). Sin él, un píxel nunca visto encendido en una clase da probabilidad 0 y anula toda la clase.</p>'
    + ojo('Naive Bayes multiplica evidencia que en realidad está repetida (píxeles vecinos muy correlacionados), así que sus probabilidades se van a 0 o 1 aunque se equivoque. Úsalo para ordenar o decidir; si necesitas probabilidades, <a href="#calibracion">calíbralas</a>.'),
    demo(EST + """from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
X, y = df[['nem', 'paes_lec', 'asistencia']], df['postula']
for nombre, m in [('LDA', LinearDiscriminantAnalysis()), ('QDA', QuadraticDiscriminantAnalysis()),
                  ('naive Bayes', GaussianNB()), ('logística', LogisticRegression(max_iter=1000))]:
    print(f'{nombre:12s} exactitud CV: {cross_val_score(m, X, y, cv=5).mean():.3f}')""", pkgs='scikit-learn'),
    Ej('<p>Calcula LDA a mano para ' + c('postula') + ' con ' + c('[nem, paes_lec]') + ': medias por clase, covarianza común (dividiendo por ' + f('n-2') + '), proporciones, y luego ' + f('w') + ' y ' + f('b') + ' de la log-razón. Guarda ' + c('[w1, w2, b]') + '. Coincide con ' + c('LinearDiscriminantAnalysis().fit(X, y).coef_') + ' e ' + c('intercept_') + '.</p>',
       EST + """X = df[['nem', 'paes_lec']].to_numpy(float)
y = df['postula'].to_numpy()
X0, X1 = X[y == 0], X[y == 1]
mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
S = ((X0 - mu0).T @ (X0 - mu0) + (X1 - mu1).T @ (X1 - mu1)) / (len(X) - 2)
pi1 = y.mean()
w = ...
b = ...
resultado = [w[0], w[1], b]""",
       EST + """X = df[['nem', 'paes_lec']].to_numpy(float)
y = df['postula'].to_numpy()
X0, X1 = X[y == 0], X[y == 1]
mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
S = ((X0 - mu0).T @ (X0 - mu0) + (X1 - mu1).T @ (X1 - mu1)) / (len(X) - 2)
pi1 = y.mean()
w = np.linalg.solve(S, mu1 - mu0)
b = -0.5 * (mu1 @ np.linalg.solve(S, mu1) - mu0 @ np.linalg.solve(S, mu0)) + np.log(pi1 / (1 - pi1))
resultado = [w[0], w[1], b]""",
       'w = Σ⁻¹(μ1 − μ0); b = −½(μ1ᵀΣ⁻¹μ1 − μ0ᵀΣ⁻¹μ0) + log(π1/π0).', orden=True),
    Ej('<p>QDA a mano: con las primeras 2.400 filas como entrenamiento, estima ' + f(r'\pi_k,\mu_k,\Sigma_k') + ' (con ' + c('np.cov') + ') y calcula ' + f(r'p(y=1\mid x)') + ' para las 5 primeras filas restantes usando ' + c('stats.multivariate_normal') + '. Coincide con ' + c('QuadraticDiscriminantAnalysis') + '.</p>',
       EST + """from scipy import stats
X = df[['nem', 'paes_lec']].to_numpy(float)
y = df['postula'].to_numpy()
X_tr, y_tr, X_nuevos = X[:2400], y[:2400], X[2400:2405]
dens = []
for k in (0, 1):
    Xk = X_tr[y_tr == k]
    dens.append(...)
dens = np.array(dens)
resultado = dens[1] / dens.sum(axis=0)""",
       EST + """from scipy import stats
X = df[['nem', 'paes_lec']].to_numpy(float)
y = df['postula'].to_numpy()
X_tr, y_tr, X_nuevos = X[:2400], y[:2400], X[2400:2405]
dens = []
for k in (0, 1):
    Xk = X_tr[y_tr == k]
    dens.append(np.mean(y_tr == k) * stats.multivariate_normal(Xk.mean(axis=0), np.cov(Xk.T)).pdf(X_nuevos))
dens = np.array(dens)
resultado = dens[1] / dens.sum(axis=0)""",
       'π_k · densidad gaussiana con la media y np.cov(Xk.T) de la clase k.', orden=True, pkgs='scipy'),
    Ej('<p><b>Naive Bayes de Bernoulli</b> a mano para los dígitos binarizados: estima ' + f(r'\hat\pi_k') + ' y ' + f(r'\hat\theta_{kj}') + ' con suavizado de Laplace en las primeras 1.400 imágenes y clasifica las restantes con la log-posterior. Guarda la exactitud.</p>',
       DIGB + """logpost = np.zeros((len(X_te), 10))
for k in range(10):
    Xk = X_tr[y_tr == k]
    theta = ...
    logpost[:, k] = np.log(len(Xk) / len(X_tr)) + X_te @ np.log(theta) + (1 - X_te) @ np.log(1 - theta)
resultado = np.mean(np.argmax(logpost, axis=1) == y_te)""",
       DIGB + """logpost = np.zeros((len(X_te), 10))
for k in range(10):
    Xk = X_tr[y_tr == k]
    theta = (Xk.sum(axis=0) + 1) / (len(Xk) + 2)
    logpost[:, k] = np.log(len(Xk) / len(X_tr)) + X_te @ np.log(theta) + (1 - X_te) @ np.log(1 - theta)
resultado = np.mean(np.argmax(logpost, axis=1) == y_te)""",
       'theta = (Xk.sum(axis=0) + 1) / (len(Xk) + 2)'),
    propuestos([
        ('En 1D, dos clases con ' + f(r'\mathcal N(0,1)') + ' y ' + f(r'\mathcal N(2,1)') + ' y ' + f(r'\pi_1 = 0{,}2') + '. Encuentra el umbral de decisión. ¿Hacia dónde se mueve respecto de 1 y por qué?',
         'Se iguala ' + f(r'\log0{,}8 - x^2/2 = \log0{,}2-(x-2)^2/2') + ': ' + f(r'2x - 2 = \log(0{,}8/0{,}2)') + ', ' + f(r'x = 1+\tfrac12\log4\approx1{,}69') + '. Se aleja de la clase rara: hace falta más evidencia para declarar la clase menos frecuente.'),
        ('Muestra que si las clases tienen covarianzas distintas pero proporcionales, ' + f(r'\Sigma_1 = c\,\Sigma_0') + ' con ' + f(r'c\neq1') + ', la frontera de QDA sigue siendo cuadrática.',
         'El término cuadrático de ' + f(r'\delta_1-\delta_0') + ' es ' + f(r'-\tfrac12x^\top(\Sigma_1^{-1}-\Sigma_0^{-1})x = -\tfrac12(1/c-1)\,x^\top\Sigma_0^{-1}x') + ', distinto de cero si ' + f(r'c\ne1') + '. La frontera es un elipsoide (la clase de mayor varianza "rodea" a la otra).'),
        ('Cuenta los parámetros de covarianza de LDA, QDA y naive Bayes gaussiano para los dígitos (' + f('d=64') + ', ' + f('K=10') + '). ¿Cuál es arriesgado con 1.400 imágenes?',
         'LDA: ' + f(r'64\cdot65/2=2.080') + '. QDA: ' + f('20.800') + ' (cerca de 140 imágenes por clase para estimar 2.080 parámetros cada una: covarianzas singulares, hay que regularizar). Naive Bayes: ' + f('640') + '.'),
    ]),
    check([
        ('¿Qué supuesto separa LDA de QDA?', 'LDA supone la misma covarianza para todas las clases; QDA permite una por clase.'),
        ('¿En qué se parecen LDA y la regresión logística?', 'Las dos dan un log-odds lineal en x; difieren en cómo estiman los coeficientes.'),
        ('¿Para qué sirve el suavizado de Laplace?', 'Para que ninguna probabilidad estimada sea 0 y una sola variable no anule una clase.'),
    ]),
])

# ============================================================ criterios y validación cruzada
POLI = """rng = np.random.default_rng(6)
n = 60
x = rng.uniform(-2, 2, n)
y = 1 + 2 * x - 0.5 * x**3 + rng.normal(0, 1, n)     # el modelo verdadero es cúbico
"""
criterios = Lec('criterios', 'Selección de modelos: AIC, BIC y el sesgo de la validación cruzada', 'Optimismo del error de entrenamiento, criterios de información y el atajo de dejar uno fuera', 'Intermedio', [
    ideas('El error de entrenamiento es <b>optimista</b>: para un ajuste lineal con ' + f('p') + ' parámetros, subestima el error en datos nuevos en ' + f(r'2\sigma^2p/n') + ' en promedio.',
          '<b>AIC</b> corrige el optimismo de la log-verosimilitud sumando 2 por parámetro; <b>BIC</b> aproxima la evidencia bayesiana y castiga ' + f(r'\log n') + ' por parámetro. AIC busca predecir bien; BIC, encontrar el modelo verdadero si está entre los candidatos.',
          'La validación cruzada estima el error de un modelo entrenado con <b>menos</b> datos, así que tiende a ser pesimista; dejar uno fuera casi no tiene sesgo pero sí más varianza. Para MCO se calcula sin reentrenar.'),
    '<p>La <a href="#cv">lección de validación cruzada</a> mostró cómo usarla. Aquí se ve qué estima y cómo se relaciona con los criterios de información, que salen de la teoría de la información (la <a href="../previos/#informacion">divergencia KL</a>).</p>'
    + formula('Optimismo del error de entrenamiento', r'\mathbb E[\mathrm{Err}_{\text{in}}] - \mathbb E[\overline{\mathrm{err}}] = \frac2n\sum_{i=1}^n\mathrm{Cov}(\hat y_i,y_i) = \frac{2\sigma^2}{n}\mathrm{tr}(S)\quad\text{si }\hat y=Sy',
              f(r'\mathrm{Err}_{\text{in}}') + ': error con respuestas nuevas en los mismos ' + f('x_i') + '. Para MCO, ' + f(r'\mathrm{tr}(H)=p') + '; para ridge, ' + f(r'\mathrm{tr}(S)=\mathrm{gl}(\lambda)') + '.')
    + deriv('Derivación del optimismo', '<p>Sea ' + f(r'y_i^0') + ' una respuesta nueva en ' + f('x_i') + ', independiente de ' + f('y') + ', con la misma media ' + f(r'f_i') + '. Restando y sumando ' + f(r'f_i') + ':</p>'
        + F(r'\mathbb E(y_i^0-\hat y_i)^2 = \sigma^2 + \mathbb E(f_i-\hat y_i)^2,\qquad \mathbb E(y_i-\hat y_i)^2 = \sigma^2 + \mathbb E(f_i-\hat y_i)^2 - 2\,\mathbb E\big[(y_i-f_i)(\hat y_i-f_i)\big].')
        + '<p>El último término es ' + f(r'2\,\mathrm{Cov}(y_i,\hat y_i)') + ' (porque ' + f(r'\mathbb E[y_i-f_i]=0') + '). Promediando en ' + f('i') + ' sale la fórmula. Si ' + f(r'\hat y = Sy') + ' con ' + f('S') + ' fija, ' + f(r'\mathrm{Cov}(\hat y_i,y_i) = \sigma^2S_{ii}') + ' y la suma es ' + f(r'\sigma^2\mathrm{tr}(S)') + '. '
          'Por eso el ' + f(r'C_p') + ' de Mallows, ' + f(r'\overline{\mathrm{err}} + 2\hat\sigma^2p/n') + ', es un estimador insesgado del error dentro de la muestra.</p>')
    + formula('Criterios de información', r'\mathrm{AIC} = -2\ell(\hat\theta) + 2k,\qquad \mathrm{BIC} = -2\ell(\hat\theta) + k\log n',
              f('k') + ': número de parámetros estimados (en una regresión gaussiana, los coeficientes más ' + f(r'\sigma^2') + '). Se elige el modelo con el criterio <b>menor</b>. Akaike (1974) y Schwarz (1978).')
    + '<p><b>De dónde salen.</b> Akaike mostró que ' + f(r'-2\ell(\hat\theta)/n') + ' subestima, en aproximadamente ' + f('2k/n') + ', la log-pérdida esperada en datos nuevos, que es la entropía cruzada entre la distribución real y el modelo (igual a la KL más una constante). El AIC corrige ese sesgo, como el ' + f(r'C_p') + '. '
      'El BIC sale de aproximar la evidencia ' + f(r'p(D\mid M)=\int p(D\mid\theta)p(\theta)d\theta') + ' por el método de Laplace: ' + f(r'\log p(D\mid M)\approx\ell(\hat\theta) - \frac k2\log n + O(1)') + '. Así, ' + f(r'e^{-\mathrm{BIC}/2}') + ' es proporcional a la probabilidad posterior aproximada del modelo con priors iguales.</p>'
    + tabla(['', 'AIC', 'BIC'], [['castigo por parámetro', '2', f(r'\log n') + ' (más que 2 si ' + f(r'n\ge8') + ')'], ['objetivo', 'predecir bien (eficiente)', 'elegir el modelo verdadero (consistente)'],
        ['con muchos datos', 'tiende a quedarse con modelos algo grandes', 'elige el verdadero con probabilidad → 1, si está en la lista']])
    + formula('Dejar uno fuera sin reentrenar (MCO y suavizadores lineales)', r'\mathrm{CV}_{(n)} = \frac1n\sum_{i=1}^n\big(y_i-\hat y_{(-i)}\big)^2 = \frac1n\sum_{i=1}^n\Big(\frac{y_i-\hat y_i}{1-h_{ii}}\Big)^2')
    + deriv('Derivación con Sherman–Morrison', '<p>Sea ' + f(r'A=X^\top X') + '. Sin la fila ' + f('i') + ', ' + f(r'A_{(-i)} = A - x_ix_i^\top') + ' y, por la fórmula de Sherman–Morrison, ' + f(r'A_{(-i)}^{-1} = A^{-1} + \frac{A^{-1}x_ix_i^\top A^{-1}}{1-h_{ii}}') + ', con ' + f(r'h_{ii} = x_i^\top A^{-1}x_i') + '. Multiplicando por ' + f(r'x_i^\top') + ' a la izquierda:</p>'
        + F(r'x_i^\top A_{(-i)}^{-1} = x_i^\top A^{-1}\Big(1+\frac{h_{ii}}{1-h_{ii}}\Big) = \frac{x_i^\top A^{-1}}{1-h_{ii}}.')
        + '<p>Como ' + f(r'\hat\beta_{(-i)} = A_{(-i)}^{-1}(X^\top y - x_iy_i)') + ', la predicción sin ' + f('i') + ' es ' + f(r'\hat y_{(-i)} = \frac{\hat y_i - h_{ii}y_i}{1-h_{ii}}') + ', y entonces ' + f(r'y_i-\hat y_{(-i)} = \frac{y_i - h_{ii}y_i - \hat y_i + h_{ii}y_i}{1-h_{ii}} = \frac{y_i-\hat y_i}{1-h_{ii}}') + '. '
          'Los puntos de alto apalancamiento tienen residuos de entrenamiento chicos, pero al dejarlos fuera se equivocan mucho.</p>')
    + '<h3>El sesgo de la validación cruzada</h3><p>Con ' + f('K') + ' partes, cada modelo se entrena con ' + f(r'n(K-1)/K') + ' datos. Si la curva de aprendizaje aún baja en ese tamaño, la CV <b>sobrestima</b> el error del modelo entrenado con los ' + f('n') + ' datos. Con ' + f('K=n') + ' el sesgo casi desaparece, pero los ' + f('n') + ' modelos se parecen mucho entre sí, sus errores están muy correlacionados y el promedio es más variable. ' + f('K=5') + ' o ' + f('10') + ' es el compromiso usual. '
      'Otro sesgo, más grave: si eliges el mejor de muchos modelos por su error de CV, ese mínimo es optimista. Para reportar, usa una prueba aparte o <b>validación cruzada anidada</b> (la selección se repite dentro de cada parte).</p>'
    + ojo('AIC y BIC suponen que el modelo se ajustó por máxima verosimilitud y que ' + f('k') + ' cuenta bien los parámetros libres. No sirven para comparar modelos con distinta variable respuesta (por ejemplo ' + f('y') + ' contra ' + f(r'\log y') + ') ni con datos distintos, y no se aplican directamente a árboles o redes, donde "número de parámetros" no mide la complejidad.'),
    demo(POLI + """for g in range(1, 9):
    X = np.vander(x, g + 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.mean((y - X @ b) ** 2)
    ll = -n / 2 * (np.log(2 * np.pi * s2) + 1)
    k = g + 2
    print(f'grado {g}: error entrenamiento {s2:.3f}   AIC {2*k - 2*ll:7.2f}   BIC {k*np.log(n) - 2*ll:7.2f}')"""),
    Ej('<p>Para los datos simulados (el modelo verdadero es cúbico), ajusta polinomios de grado 1 a 8 por MCO y calcula AIC y BIC con ' + f('k') + ' = grado + 2 (coeficientes y varianza). Guarda ' + c('[grado_aic, grado_bic]') + ', los grados que minimizan cada criterio.</p>',
       POLI + """aic, bic = [], []
for g in range(1, 9):
    X = np.vander(x, g + 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.mean((y - X @ b) ** 2)
    ll = -n / 2 * (np.log(2 * np.pi * s2) + 1)
    k = g + 2
    aic.append(...)
    bic.append(...)
resultado = [int(np.argmin(aic)) + 1, int(np.argmin(bic)) + 1]""",
       POLI + """aic, bic = [], []
for g in range(1, 9):
    X = np.vander(x, g + 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.mean((y - X @ b) ** 2)
    ll = -n / 2 * (np.log(2 * np.pi * s2) + 1)
    k = g + 2
    aic.append(2 * k - 2 * ll)
    bic.append(k * np.log(n) - 2 * ll)
resultado = [int(np.argmin(aic)) + 1, int(np.argmin(bic)) + 1]""",
       'AIC = 2k − 2ℓ; BIC = k log n − 2ℓ.', orden=True),
    Ej('<p>Calcula el error de dejar uno fuera de ' + c('paes_mat') + ' con las 5 variables (más intercepto) de dos formas: con el atajo ' + f(r'(y_i-\hat y_i)/(1-h_{ii})') + ' y reentrenando ' + f('n') + ' veces. Guarda ' + c('[cv_atajo, cv_bucle]') + '.</p>',
       REG + COLS + """X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])
y = df['paes_mat'].to_numpy(float)
n = len(y)
beta = np.linalg.lstsq(X, y, rcond=None)[0]
h = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)
cv_atajo = ...
err = np.empty(n)
for i in range(n):
    m = np.arange(n) != i
    b = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    err[i] = ...
resultado = [cv_atajo, np.mean(err ** 2)]""",
       REG + COLS + """X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])
y = df['paes_mat'].to_numpy(float)
n = len(y)
beta = np.linalg.lstsq(X, y, rcond=None)[0]
h = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)
cv_atajo = np.mean(((y - X @ beta) / (1 - h)) ** 2)
err = np.empty(n)
for i in range(n):
    m = np.arange(n) != i
    b = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    err[i] = y[i] - X[i] @ b
resultado = [cv_atajo, np.mean(err ** 2)]""",
       'cv_atajo = mean(((y − Xβ)/(1 − h))²); en el bucle, err[i] = y[i] − X[i] @ b.', orden=True),
    Ej('<p>Tres modelos tienen BIC ' + c('[1012.3, 1008.1, 1010.9]') + '. Calcula la probabilidad posterior aproximada de cada uno, ' + f(r'\propto e^{-\mathrm{BIC}/2}') + ' (resta el mínimo antes de exponenciar).</p>',
       "bic = np.array([1012.3, 1008.1, 1010.9])\npesos = ...\nresultado = pesos / pesos.sum()",
       "bic = np.array([1012.3, 1008.1, 1010.9])\npesos = np.exp(-(bic - bic.min()) / 2)\nresultado = pesos / pesos.sum()",
       'np.exp(−(bic − bic.min()) / 2) y normaliza.', orden=True),
    propuestos([
        ('Con ' + f('n=100') + ', ¿desde qué diferencia de log-verosimilitud conviene agregar un parámetro según AIC? ¿Y según BIC?',
         'AIC baja si ' + f(r'2\Delta\ell > 2') + ', o sea ' + f(r'\Delta\ell>1') + '. BIC baja si ' + f(r'2\Delta\ell > \log100\approx4{,}61') + ', o sea ' + f(r'\Delta\ell>2{,}30') + '. BIC exige más evidencia y elige modelos más chicos.'),
        ('Muestra que para ridge el atajo de dejar uno fuera también vale, con ' + f(r'S = X(X^\top X+\lambda I)^{-1}X^\top') + ' en lugar de ' + f('H') + '.',
         'La derivación usa solo que ' + f(r'\hat\beta = A^{-1}X^\top y') + ' con ' + f(r'A = X^\top X+\lambda I') + ' y que quitar una fila cambia ' + f('A') + ' en ' + f(r'-x_ix_i^\top') + '. Todo se repite con ' + f(r'S_{ii} = x_i^\top A^{-1}x_i') + '. Por eso ' + c('RidgeCV') + ' calcula la validación de dejar uno fuera para muchos ' + f(r'\lambda') + ' casi gratis.'),
        ('Eliges, entre 200 variables de puro ruido, la que tiene mejor error de validación cruzada y reportas ese error. ¿Qué sesgo tiene? ¿Cómo lo evitarías?',
         'Es optimista: el mínimo de 200 estimaciones ruidosas está por debajo de su valor esperado, aunque ninguna variable sirva. Se evita con validación cruzada anidada (elegir dentro de cada parte externa) o reservando una prueba que no se usa para elegir.'),
    ]),
    check([
        ('¿Por qué el error de entrenamiento subestima el error en datos nuevos?', 'Porque los parámetros se ajustaron a ese mismo ruido: la covarianza entre ŷ_i e y_i es positiva.'),
        ('¿Cuándo prefiere BIC un modelo más chico que AIC?', 'Siempre que log n > 2 (n ≥ 8), porque castiga más cada parámetro.'),
        ('¿Por qué la validación cruzada de 5 partes es algo pesimista?', 'Porque cada modelo se entrena con el 80 % de los datos y suele rendir algo peor que con el 100 %.'),
    ]),
])

# ============================================================ árboles CART
ARB = EST + "from sklearn.model_selection import train_test_split\nX = df[['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']]\ny = df['postula']\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n"
cart = Lec('cart', 'Árboles CART por dentro: impurezas, cortes y poda', 'Gini y entropía, por qué no el error de clasificación, búsqueda del mejor corte y poda por costo-complejidad', 'Intermedio', [
    ideas('CART (Breiman, Friedman, Olshen y Stone, 1984) parte el espacio en rectángulos con cortes ' + f(r'x_j\le s') + ' elegidos de forma <b>codiciosa</b>: en cada nodo, el corte que más baja la impureza.',
          'Para clasificar se usa Gini o entropía, que son <b>estrictamente cóncavas</b>; el error de clasificación no lo es y puede no ver cortes que sí ayudan.',
          'Se deja crecer un árbol grande y luego se <b>poda</b> minimizando error + ' + f(r'\alpha\cdot') + '(número de hojas); ' + f(r'\alpha') + ' se elige con validación.'),
    '<p>La <a href="#arboles">lección de árboles y random forest</a> los mostró desde afuera. Aquí va el algoritmo.</p>'
    + formula('Impurezas de un nodo con proporciones ' + f(r'p_1,\dots,p_K'), r'\text{Gini} = \sum_k p_k(1-p_k) = 1-\sum_kp_k^2,\qquad \text{entropía} = -\sum_kp_k\log p_k,\qquad \text{error} = 1-\max_kp_k')
    + formula('Ganancia de un corte', r'\Delta = I(\text{padre}) - \frac{n_L}{n}I(L) - \frac{n_R}{n}I(R)',
              'En regresión, ' + f('I') + ' es la varianza del nodo (la predicción es el promedio) y la ganancia es la baja en suma de cuadrados.')
    + deriv('Por qué la ganancia de Gini o entropía nunca es negativa, y la del error puede ser cero', '<p>Las proporciones del padre son el promedio ponderado de las de los hijos: ' + f(r'p = \frac{n_L}{n}p_L + \frac{n_R}{n}p_R') + '. Si ' + f('I') + ' es cóncava, por Jensen ' + f(r'I(p)\ge\frac{n_L}{n}I(p_L)+\frac{n_R}{n}I(p_R)') + ': la ganancia es ' + f(r'\ge0') + '. '
        'Si es <b>estrictamente</b> cóncava (Gini, entropía), la igualdad solo ocurre cuando ' + f(r'p_L=p_R') + ': todo corte que cambie las proporciones gana algo.</p>'
        + '<p>El error ' + f(r'1-\max_kp_k') + ' es cóncavo pero lineal por tramos. Si en ambos hijos gana la misma clase que en el padre, el error es lineal en ese tramo y la ganancia es exactamente cero, aunque un hijo sea mucho más puro. '
          'Ejemplo: padre con 70 positivos y 30 negativos; hijos (40, 10) y (30, 20). Error: ' + f(r'0{,}30') + ' antes y ' + f(r'(10+20)/100 = 0{,}30') + ' después. Gini: ' + f(r'0{,}42') + ' antes y ' + f(r'0{,}5\cdot0{,}32+0{,}5\cdot0{,}48 = 0{,}40') + ' después. '
          'El árbol con error no seguiría partiendo, y se perdería un corte que prepara otros buenos más abajo.</p>')
    + receta('Buscar el mejor corte de una variable numérica', ['Ordena los ' + f('n') + ' valores (costo ' + f(r'n\log n') + ').', 'Recorre los cortes entre valores consecutivos distintos, actualizando los conteos de cada lado (cada paso cuesta ' + f('O(1)') + ').',
        'Calcula la ganancia de cada corte y quédate con la mayor. Repite para cada variable y elige la mejor.', 'Como umbral se usa el punto medio entre los dos valores (así lo hace scikit-learn).'])
    + formula('Poda por costo-complejidad', r'R_\alpha(T) = R(T) + \alpha|T|,\qquad \alpha_{\text{ef}}(t) = \frac{R(t)-R(T_t)}{|T_t|-1}',
              f('R(T)') + ': error (o impureza ponderada) del árbol; ' + f('|T|') + ': número de hojas; ' + f(r'T_t') + ': la rama que cuelga del nodo ' + f('t') + '. Se poda primero el "eslabón más débil", la rama de menor ' + f(r'\alpha_{\text{ef}}') + '.')
    + '<p>Al subir ' + f(r'\alpha') + ' desde 0 se obtiene una secuencia anidada de árboles, cada vez más chicos (Breiman y otros mostraron que es única). ' + c('cost_complexity_pruning_path') + ' la calcula; se elige ' + f(r'\alpha') + ' con validación y se usa ' + c('ccp_alpha') + '.</p>'
    + ojo('Los árboles son inestables: un cambio chico en los datos puede cambiar el primer corte y todo lo de abajo. Eso es varianza alta, y es justo lo que arreglan el <a href="#bagging">bagging y el random forest</a>. Además, la importancia "por impureza" favorece a variables con muchos valores posibles; prefiere la <a href="#importancia">importancia por permutación</a>.'),
    demo(ARB + """from sklearn.tree import DecisionTreeClassifier, export_text
t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_tr, y_tr)
print(export_text(t, feature_names=list(X.columns)))""", pkgs='scikit-learn'),
    Ej('<p>Encuentra a mano el mejor corte de ' + c('nem') + ' para ' + c('postula') + ' según Gini, en el entrenamiento: prueba los puntos medios entre valores distintos consecutivos. Guarda ' + c('[umbral, ganancia]') + '. El umbral coincide con el de ' + c('DecisionTreeClassifier(max_depth=1)') + ' entrenado solo con ' + c('nem') + '.</p>',
       ARB + """x, t = X_tr['nem'].to_numpy(), y_tr.to_numpy()
def gini(v):
    p = v.mean()
    return 2 * p * (1 - p)
u = np.unique(x)
cortes = (u[:-1] + u[1:]) / 2
def ganancia(s):
    izq = x <= s
    return ...
g = np.array([ganancia(s) for s in cortes])
resultado = [cortes[np.argmax(g)], g.max()]""",
       ARB + """x, t = X_tr['nem'].to_numpy(), y_tr.to_numpy()
def gini(v):
    p = v.mean()
    return 2 * p * (1 - p)
u = np.unique(x)
cortes = (u[:-1] + u[1:]) / 2
def ganancia(s):
    izq = x <= s
    return gini(t) - izq.mean() * gini(t[izq]) - (1 - izq.mean()) * gini(t[~izq])
g = np.array([ganancia(s) for s in cortes])
resultado = [cortes[np.argmax(g)], g.max()]""",
       'gini(t) − (n_L/n)·gini(t[izq]) − (n_R/n)·gini(t[~izq]).', orden=True, pkgs='scikit-learn'),
    Ej('<p>Un nodo tiene 400 casos de cada clase. El corte A lo deja en (300, 100) y (100, 300); el corte B en (200, 400) y (200, 0). Calcula la impureza ponderada de los hijos con el error de clasificación y con Gini para ambos cortes. Guarda ' + c('[error_A, error_B, gini_A, gini_B]') + '.</p>',
       "def ponderada(hijos, imp):\n    n = sum(sum(h) for h in hijos)\n    return sum(sum(h) / n * imp(np.array(h) / sum(h)) for h in hijos)\nerror = lambda p: ...\ngini = lambda p: ...\nA, B = [(300, 100), (100, 300)], [(200, 400), (200, 0)]\nresultado = [ponderada(A, error), ponderada(B, error), ponderada(A, gini), ponderada(B, gini)]",
       "def ponderada(hijos, imp):\n    n = sum(sum(h) for h in hijos)\n    return sum(sum(h) / n * imp(np.array(h) / sum(h)) for h in hijos)\nerror = lambda p: 1 - p.max()\ngini = lambda p: 1 - np.sum(p ** 2)\nA, B = [(300, 100), (100, 300)], [(200, 400), (200, 0)]\nresultado = [ponderada(A, error), ponderada(B, error), ponderada(A, gini), ponderada(B, gini)]",
       'error = 1 − max(p); gini = 1 − Σp².', orden=True),
    Ej('<p><b>Poda.</b> Separa del entrenamiento un 25 % de validación (' + c('random_state=0') + ', estratificado). Calcula el camino de poda con el resto y prueba uno de cada cinco ' + c('ccp_alphas') + '. Guarda ' + c('[alpha_elegido, hojas, exactitud_validación]') + ' del mejor en validación.</p>',
       ARB + """from sklearn.tree import DecisionTreeClassifier
X_a, X_v, y_a, y_v = train_test_split(X_tr, y_tr, test_size=0.25, random_state=0, stratify=y_tr)
alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_a, y_a).ccp_alphas[::5]
arboles = [DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(X_a, y_a) for a in alphas]
acc = ...
i = int(np.argmax(acc))
resultado = [alphas[i], arboles[i].get_n_leaves(), acc[i]]""",
       ARB + """from sklearn.tree import DecisionTreeClassifier
X_a, X_v, y_a, y_v = train_test_split(X_tr, y_tr, test_size=0.25, random_state=0, stratify=y_tr)
alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_a, y_a).ccp_alphas[::5]
arboles = [DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(X_a, y_a) for a in alphas]
acc = [t.score(X_v, y_v) for t in arboles]
i = int(np.argmax(acc))
resultado = [alphas[i], arboles[i].get_n_leaves(), acc[i]]""",
       'acc = [t.score(X_v, y_v) for t in arboles]', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Muestra que el Gini de un nodo es la probabilidad de equivocarse si se etiqueta un caso al azar según las proporciones del nodo.',
         'Se sortea la etiqueta ' + f(r'k') + ' con probabilidad ' + f(r'p_k') + ' y el caso es de la clase ' + f('j') + ' con probabilidad ' + f(r'p_j') + ', independientes. Error: ' + f(r'\sum_k p_k(1-p_k)') + '.'),
        ('Un árbol de regresión con una sola variable y ' + f('n') + ' valores distintos: ¿cuántos cortes hay que evaluar en el primer nodo? Si se actualizan sumas y sumas de cuadrados al recorrer, ¿cuánto cuesta en total?',
         f('n-1') + ' cortes. Ordenar cuesta ' + f(r'O(n\log n)') + ' y cada corte ' + f('O(1)') + ' (pasar un punto de derecha a izquierda actualiza ' + f(r'\sum y') + ' y ' + f(r'\sum y^2') + ' de ambos lados): ' + f(r'O(n\log n)') + ' por variable.'),
        ('Un nodo interno ' + f('t') + ' tiene error ' + f('R(t)=0{,}20') + ' si se convierte en hoja; su rama tiene 4 hojas con error total 0,12. Otro nodo tiene ' + f('R=0{,}10') + ' y su rama, 2 hojas con 0,07. ¿Cuál se poda primero?',
         f(r'\alpha_{\text{ef}} = (0{,}20-0{,}12)/3\approx0{,}027') + ' y ' + f(r'(0{,}10-0{,}07)/1 = 0{,}03') + '. Se poda primero la rama del primer nodo: ahorra 3 hojas a un costo de error de 0,027 cada una.'),
    ]),
    check([
        ('¿Por qué CART es "codicioso"?', 'Elige el mejor corte en cada nodo sin mirar cortes futuros; encontrar el árbol óptimo global es intratable.'),
        ('¿Qué controla α en la poda por costo-complejidad?', 'El precio de cada hoja: α grande da árboles chicos.'),
        ('¿Por qué un árbol es un modelo de alta varianza?', 'Porque pequeños cambios en los datos cambian los primeros cortes y toda la estructura de abajo.'),
    ]),
])

# ============================================================ SVM
SEP = """rng = np.random.default_rng(4)
X = np.vstack([rng.normal([2, 2], 0.8, (20, 2)), rng.normal([-1, -1], 0.8, (20, 2))])
y = np.r_[np.ones(20), -np.ones(20)]          # etiquetas +1 y -1, separables
"""
svm = Lec('svm', 'Máquinas de soporte vectorial: margen, dual y bisagra', 'El problema primal y el dual con KKT, vectores de soporte, margen blando y la pérdida bisagra', 'Avanzado', [
    ideas('Entre todos los hiperplanos que separan dos clases, la SVM elige el de <b>margen máximo</b>: el que deja la mayor distancia al punto más cercano. Es un problema convexo (cuadrático).',
          'Su <b>dual</b> depende de los datos solo a través de productos punto ' + f(r'x_i^\top x_j') + ', y la solución ' + f(r'w=\sum_i\alpha_iy_ix_i') + ' usa solo los puntos con ' + f(r'\alpha_i>0') + ': los <b>vectores de soporte</b>.',
          'Con <b>margen blando</b>, la SVM equivale a minimizar la pérdida bisagra ' + f(r'\max(0,1-y_if(x_i))') + ' más una penalización ridge: es regularización, como en las lecciones anteriores.'),
    '<p>Etiquetas ' + f(r'y_i\in\{-1,+1\}') + ' y clasificador ' + f(r'f(x)=w^\top x+b') + ', se predice ' + f(r'\mathrm{sign}(f(x))') + '. La distancia de ' + f('x_i') + ' al hiperplano ' + f(r'w^\top x+b=0') + ' es ' + f(r'|w^\top x_i+b|/\lVert w\rVert') + '. '
      'Como reescalar ' + f('(w,b)') + ' no cambia el hiperplano, se fija la escala con ' + f(r'\min_iy_i(w^\top x_i+b)=1') + ': el margen (distancia de cada lado) es ' + f(r'1/\lVert w\rVert') + ' y el ancho total ' + f(r'2/\lVert w\rVert') + '.</p>'
    + formula('Problema primal (margen duro)', r'\min_{w,b}\ \tfrac12\lVert w\rVert^2\quad\text{sujeto a}\quad y_i(w^\top x_i+b)\ge1,\ \ i=1,\dots,n')
    + deriv('Derivación del dual con Lagrange y KKT', '<p>Con multiplicadores ' + f(r'\alpha_i\ge0') + ', el lagrangiano es ' + f(r'\mathcal L = \tfrac12\lVert w\rVert^2 - \sum_i\alpha_i\big[y_i(w^\top x_i+b)-1\big]') + '. Minimizando en ' + f('w') + ' y ' + f('b') + ':</p>'
        + F(r'\nabla_w\mathcal L = w-\sum_i\alpha_iy_ix_i = 0\ \Rightarrow\ w=\sum_i\alpha_iy_ix_i,\qquad \frac{\partial\mathcal L}{\partial b} = -\sum_i\alpha_iy_i = 0.')
        + '<p>Reemplazando, ' + f(r'\tfrac12\lVert w\rVert^2 = \tfrac12\sum_{ij}\alpha_i\alpha_jy_iy_jx_i^\top x_j') + ' y ' + f(r'\sum_i\alpha_iy_iw^\top x_i = \sum_{ij}\alpha_i\alpha_jy_iy_jx_i^\top x_j') + '; el término con ' + f('b') + ' se anula. Queda el problema dual:</p>'
        + F(r'\max_{\alpha}\ \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,x_i^\top x_j\quad\text{sujeto a}\quad \alpha_i\ge0,\ \ \sum_i\alpha_iy_i=0.')
        + '<p>El problema es convexo y cumple la condición de Slater (si los datos son separables), así que no hay brecha de dualidad y valen las condiciones de <b>KKT</b>: factibilidad, ' + f(r'\alpha_i\ge0') + ', estacionariedad (lo de arriba) y <b>holgura complementaria</b> ' + f(r'\alpha_i\big[y_i(w^\top x_i+b)-1\big]=0') + '. '
          'Esta última dice que ' + f(r'\alpha_i>0') + ' solo para puntos <b>sobre</b> el margen: los vectores de soporte. Los demás no influyen en la solución. Para ' + f('b') + ', cualquier vector de soporte cumple ' + f(r'y_s(w^\top x_s+b)=1') + ', o sea ' + f(r'b = y_s - w^\top x_s') + ' (se promedia sobre todos por estabilidad numérica).</p>')
    + formula('Margen blando y pérdida bisagra', r'\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2 + C\sum_i\xi_i\ \ \text{s.a.}\ \ y_i(w^\top x_i+b)\ge1-\xi_i,\ \xi_i\ge0\quad\Longleftrightarrow\quad \min_{w,b}\ \sum_i\max\big(0,\,1-y_if(x_i)\big) + \frac{1}{2C}\lVert w\rVert^2',
              'En el dual solo cambia una restricción: ' + f(r'0\le\alpha_i\le C') + '. Los puntos con ' + f(r'\alpha_i=C') + ' están dentro del margen o mal clasificados.')
    + deriv('Por qué son equivalentes', '<p>Para ' + f('(w,b)') + ' fijos, el mejor ' + f(r'\xi_i') + ' es el más chico permitido: ' + f(r'\xi_i = \max(0,\,1-y_if(x_i))') + '. Reemplazando queda ' + f(r'\tfrac12\lVert w\rVert^2 + C\sum_i\max(0,1-y_if(x_i))') + ', y dividiendo por ' + f('C') + ' sale la forma bisagra + ridge con ' + f(r'\lambda = 1/C') + '. '
        'La bisagra es una cota convexa del error 0-1 que vale cero cuando el punto está bien clasificado con holgura (' + f(r'y_if\ge1') + '): por eso muchos ' + f(r'\alpha_i') + ' son cero. La logística, en cambio, nunca llega a cero y todos los puntos influyen.</p>')
    + tabla(['', 'pérdida en ' + f(r'm=y\,f(x)'), 'qué estima'], [['SVM', f(r'\max(0,1-m)'), 'solo la frontera (no da probabilidades)'], ['logística', f(r'\log(1+e^{-m})'), f(r'\log\frac{p}{1-p}') + ': probabilidades'], ['AdaBoost', f(r'e^{-m}'), f(r'\tfrac12\log\frac{p}{1-p}') + ' (<a href="#boosting">ver boosting</a>)']])
    + ojo('La SVM es sensible a la escala: estandariza antes. ' + f('C') + ' grande es poca regularización (margen estrecho, sobreajuste) y se elige con validación cruzada. La función ' + f('f(x)') + ' no es una probabilidad; ' + c('SVC(probability=True)') + ' la convierte con escalamiento de Platt (<a href="#calibracion">calibración</a>).'),
    demo(SEP + """from sklearn.svm import SVC
m = SVC(kernel='linear', C=1e6).fit(X, y)          # C enorme ≈ margen duro
print('w =', m.coef_[0].round(4), ' b =', m.intercept_.round(4))
print('vectores de soporte (índices):', m.support_, ' alpha_i * y_i:', m.dual_coef_.round(4))""", pkgs='scikit-learn'),
    Ej('<p>Con la SVM de margen duro del ejemplo, calcula el <b>ancho total del margen</b> ' + f(r'2/\lVert w\rVert') + ' y el menor margen funcional ' + f(r'\min_iy_i(w^\top x_i+b)') + ', que debe ser 1 (salvo la tolerancia del optimizador). Guarda ' + c('[ancho, min_funcional]') + '.</p>',
       SEP + "from sklearn.svm import SVC\nm = SVC(kernel='linear', C=1e6).fit(X, y)\nw, b = m.coef_[0], m.intercept_[0]\nancho = ...\nmin_func = ...\nresultado = [ancho, min_func]",
       SEP + "from sklearn.svm import SVC\nm = SVC(kernel='linear', C=1e6).fit(X, y)\nw, b = m.coef_[0], m.intercept_[0]\nancho = 2 / np.linalg.norm(w)\nmin_func = np.min(y * (X @ w + b))\nresultado = [ancho, min_func]",
       'ancho = 2 / np.linalg.norm(w); min_func = np.min(y * (X @ w + b)).', orden=True, pkgs='scikit-learn'),
    Ej('<p>Resuelve el <b>dual</b> con ' + c('scipy.optimize.minimize') + ' (SLSQP): minimiza ' + f(r'\tfrac12\alpha^\top Q\alpha - \mathbf 1^\top\alpha') + ' con ' + f(r'Q_{ij}=y_iy_jx_i^\top x_j') + ', ' + f(r'\alpha\ge0') + ' y ' + f(r'y^\top\alpha=0') + '. Recupera ' + f(r'w=\sum\alpha_iy_ix_i') + ' y ' + f('b') + ' (promedio sobre los ' + f(r'\alpha_i>10^{-6}') + '). Guarda ' + c('[w1, w2, b, n_soporte]') + '. Debe coincidir con scikit-learn.</p>',
       SEP + """from scipy.optimize import minimize
Q = (y[:, None] * X) @ (y[:, None] * X).T
res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(40), jac=lambda a: Q @ a - 1,
               bounds=[(0, None)] * 40, constraints=[{'type': 'eq', 'fun': lambda a: a @ y, 'jac': lambda a: y}],
               method='SLSQP', options={'ftol': 1e-12, 'maxiter': 500})
a = res.x
w = ...
sv = a > 1e-6
b = ...
resultado = [w[0], w[1], b, sv.sum()]""",
       SEP + """from scipy.optimize import minimize
Q = (y[:, None] * X) @ (y[:, None] * X).T
res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(40), jac=lambda a: Q @ a - 1,
               bounds=[(0, None)] * 40, constraints=[{'type': 'eq', 'fun': lambda a: a @ y, 'jac': lambda a: y}],
               method='SLSQP', options={'ftol': 1e-12, 'maxiter': 500})
a = res.x
w = (a * y) @ X
sv = a > 1e-6
b = np.mean(y[sv] - X[sv] @ w)
resultado = [w[0], w[1], b, sv.sum()]""",
       'w = (a * y) @ X; b = promedio de y_s − w·x_s sobre los vectores de soporte.', orden=True, rt=0.005, pkgs='scipy'),
    Ej('<p>Margen blando con datos reales que <b>no</b> son separables: SVM lineal para ' + c('postula') + ' con ' + c('[nem, paes_lec]') + ' estandarizadas, en las primeras 600 filas. Cuenta los vectores de soporte para ' + f('C=0{,}01;\\ 0{,}1;\\ 1;\\ 10') + '. Guarda la lista de conteos.</p>',
       EST + "from sklearn.svm import SVC\nZ = df[['nem', 'paes_lec']].to_numpy(float)[:600]\nZ = (Z - Z.mean(axis=0)) / Z.std(axis=0)\nt = df['postula'].to_numpy()[:600]\nresultado = [... for C in [0.01, 0.1, 1, 10]]",
       EST + "from sklearn.svm import SVC\nZ = df[['nem', 'paes_lec']].to_numpy(float)[:600]\nZ = (Z - Z.mean(axis=0)) / Z.std(axis=0)\nt = df['postula'].to_numpy()[:600]\nresultado = [int(SVC(kernel='linear', C=C).fit(Z, t).n_support_.sum()) for C in [0.01, 0.1, 1, 10]]",
       'SVC(kernel=\'linear\', C=C).fit(Z, t).n_support_.sum()', orden=True, pkgs='scikit-learn'),
    '<p>Con datos que se traslapan mucho, casi todos los puntos quedan dentro del margen o mal clasificados y son vectores de soporte: con ' + f('C') + ' chico son más de 500 de 600. Al subir ' + f('C') + ' el margen se angosta y bajan, pero poco, porque el traslape es real.</p>',
    propuestos([
        ('Dos puntos: ' + f(r'x_1=(1,1)') + ' con ' + f(r'y_1=+1') + ' y ' + f(r'x_2=(-1,-1)') + ' con ' + f(r'y_2=-1') + '. Resuelve el dual a mano y da ' + f('w') + ', ' + f('b') + ' y el ancho del margen.',
         'Por ' + f(r'\sum\alpha_iy_i=0') + ', ' + f(r'\alpha_1=\alpha_2=\alpha') + '. ' + f(r'Q_{11}=Q_{22}=2') + ', ' + f(r'Q_{12}=(+1)(-1)(-2) = 2') + ', así que el dual es ' + f(r'2\alpha - \tfrac12\alpha^2(2+2+2+2) = 2\alpha-4\alpha^2') + ', máximo en ' + f(r'\alpha=1/4') + '. '
         + f(r'w = \tfrac14(1,1)+\tfrac14(1,1) = (\tfrac12,\tfrac12)') + ', ' + f(r'b = 1 - w^\top x_1 = 0') + '. Ancho ' + f(r'2/\lVert w\rVert = 2/(1/\sqrt2) = 2\sqrt2') + ', que es la distancia entre los puntos.'),
        ('Muestra que en el margen blando, un punto con ' + f(r'0<\alpha_i<C') + ' está exactamente sobre el margen, y uno con ' + f(r'\alpha_i=C') + ' cumple ' + f(r'y_if(x_i)\le1') + '.',
         'El lagrangiano tiene además ' + f(r'-\sum\mu_i\xi_i') + ' con ' + f(r'\mu_i\ge0') + '; la estacionariedad en ' + f(r'\xi_i') + ' da ' + f(r'C-\alpha_i-\mu_i=0') + '. Si ' + f(r'\alpha_i<C') + ', ' + f(r'\mu_i>0') + ' y por holgura complementaria ' + f(r'\xi_i=0') + '; si además ' + f(r'\alpha_i>0') + ', ' + f(r'y_if(x_i)=1-\xi_i=1') + '. Si ' + f(r'\alpha_i=C') + ', ' + f(r'\xi_i\ge0') + ' y ' + f(r'y_if(x_i) = 1-\xi_i\le1') + '.'),
        ('¿Por qué las predicciones de la SVM son robustas a mover un punto bien clasificado lejos del margen, y las de la logística no del todo?',
         'Ese punto tiene ' + f(r'\alpha_i=0') + ' (bisagra cero y derivada cero) y no entra en ' + f('w') + ': moverlo sin cruzar el margen no cambia nada. En la logística su gradiente ' + f(r'(p_i-y_i)x_i') + ' es chico pero no cero, así que influye un poco.'),
    ]),
    check([
        ('¿Qué son los vectores de soporte?', 'Los puntos con α_i > 0: sobre el margen o dentro de él. La solución depende solo de ellos.'),
        ('¿Qué hace el parámetro C?', 'Pondera el costo de violar el margen; es el inverso de la regularización: C grande = margen estrecho.'),
        ('¿Por qué importa que el dual dependa solo de x_i^T x_j?', 'Porque permite reemplazar el producto punto por un kernel y obtener fronteras no lineales sin calcular las características.'),
    ]),
])

# ============================================================ kernels y procesos gaussianos
GPD = SENO + """xs, ys = x_tr[:30], y_tr[:30]        # 30 puntos para el proceso gaussiano
s2, ell = 0.09, 1.0                  # varianza del ruido y largo del kernel
kern = lambda a, b: np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ell**2))
x_nuevo = np.array([2.5, 5.0, 12.0])
"""
kernels = Lec('kernels', 'Kernels: el truco del kernel, kernel ridge y procesos gaussianos', 'Características implícitas, condición de Mercer, kernel ridge derivado y la posterior de un proceso gaussiano', 'Avanzado', [
    ideas('Un <b>kernel</b> ' + f(r'k(x,z)=\varphi(x)^\top\varphi(z)') + ' calcula un producto punto en un espacio de características (incluso de dimensión infinita) sin construirlo. Todo algoritmo que dependa de los datos solo por productos punto se puede "kernelizar".',
          'Una función es un kernel válido si toda matriz de Gram ' + f(r'K_{ij}=k(x_i,x_j)') + ' es <b>semidefinida positiva</b> (condición de Mercer).',
          '<b>Kernel ridge</b> resuelve ' + f(r'\alpha=(K+\lambda I)^{-1}y') + '. Un <b>proceso gaussiano</b> da exactamente esa media como posterior, y además una varianza: la incertidumbre de la predicción.'),
    '<h3>El truco</h3><p>En 2D, ' + f(r'k(x,z) = (1+x^\top z)^2') + ' se expande como ' + f(r'1 + 2x_1z_1 + 2x_2z_2 + x_1^2z_1^2 + x_2^2z_2^2 + 2x_1x_2z_1z_2 = \varphi(x)^\top\varphi(z)') + ' con ' + f(r'\varphi(x) = (1,\sqrt2x_1,\sqrt2x_2,x_1^2,x_2^2,\sqrt2x_1x_2)') + ': todos los monomios de grado a lo más 2 (6 dimensiones), a costo de un producto punto en 2. '
      'Con grado ' + f('M') + ' en ' + f('d') + ' dimensiones serían ' + f(r'\binom{d+M}{M}') + ' características (<a href="#bases">lección de bases</a>); el kernel cuesta lo mismo. El kernel gaussiano (RBF) ' + f(r'k(x,z)=\exp(-\gamma\lVert x-z\rVert^2)') + ' corresponde a un ' + f(r'\varphi') + ' de dimensión infinita.</p>'
    + formula('Condición de Mercer (versión finita)', r'k\ \text{es un kernel}\iff \sum_{i,j}c_ic_j\,k(x_i,x_j)\ \ge\ 0\quad\text{para todo } n,\ x_1,\dots,x_n\ \text{y}\ c\in\mathbb R^n',
              'Si ' + f(r'k=\varphi^\top\varphi') + ', la suma es ' + f(r'\lVert\sum_ic_i\varphi(x_i)\rVert^2\ge0') + '. El teorema de Mercer da el recíproco. Sumas, productos, múltiplos positivos y exponenciales de kernels son kernels.')
    + formula('Kernel ridge', r'\hat f(x) = \sum_{i=1}^n\alpha_i\,k(x_i,x),\qquad \alpha = (K+\lambda I)^{-1}y')
    + deriv('Derivación: de ridge en las características a kernel ridge', '<p>Ridge en el espacio de características, con ' + f(r'\Phi') + ' de filas ' + f(r'\varphi(x_i)^\top') + ', da ' + f(r'w = (\Phi^\top\Phi+\lambda I)^{-1}\Phi^\top y') + '. La identidad de "empuje" ' + f(r'(\Phi^\top\Phi+\lambda I)^{-1}\Phi^\top = \Phi^\top(\Phi\Phi^\top+\lambda I)^{-1}') + ' se verifica multiplicando ambos lados por ' + f(r'(\Phi^\top\Phi+\lambda I)') + ' a la izquierda y ' + f(r'(\Phi\Phi^\top+\lambda I)') + ' a la derecha: los dos dan ' + f(r'\Phi^\top\Phi\Phi^\top + \lambda\Phi^\top') + '.</p>'
        + F(r'w = \Phi^\top\underbrace{(K+\lambda I)^{-1}y}_{\alpha},\quad K=\Phi\Phi^\top\ \Longrightarrow\ \hat f(x) = \varphi(x)^\top w = \sum_i\alpha_i\,\varphi(x)^\top\varphi(x_i) = \sum_i\alpha_ik(x_i,x).')
        + '<p>Se invierte una matriz de ' + f(r'n\times n') + ' en lugar de una de la dimensión de ' + f(r'\varphi') + ', que puede ser infinita. Que ' + f('w') + ' sea combinación de los ' + f(r'\varphi(x_i)') + ' es un caso del <b>teorema del representante</b>. El costo es ' + f(r'O(n^3)') + ': para muchos datos se usan aproximaciones (Nyström, características aleatorias de Fourier).</p>')
    + '<h3>Procesos gaussianos para regresión</h3><p>Un proceso gaussiano ' + f(r'f\sim\mathcal{GP}(0,k)') + ' es un prior sobre funciones: para cualquier conjunto de puntos, ' + f(r'(f(x_1),\dots,f(x_n))\sim\mathcal N(0,K)') + '. Con ' + f(r'y_i = f(x_i)+\varepsilon_i') + ', ' + f(r'\varepsilon_i\sim\mathcal N(0,\sigma^2)') + ':</p>'
    + formula('Posterior en un punto nuevo', r'f_*\mid y\sim\mathcal N\Big(k_*^\top(K+\sigma^2I)^{-1}y,\ \ k(x_*,x_*) - k_*^\top(K+\sigma^2I)^{-1}k_*\Big),\qquad (k_*)_i = k(x_i,x_*)')
    + deriv('Derivación condicionando una gaussiana', '<p>Bajo el prior, el vector conjunto es gaussiano:</p>'
        + F(r'\begin{pmatrix}y\\ f_*\end{pmatrix}\sim\mathcal N\left(0,\ \begin{pmatrix}K+\sigma^2I & k_*\\ k_*^\top & k_{**}\end{pmatrix}\right).')
        + '<p>Para un vector gaussiano ' + f(r'(a,b)') + ' con media cero y bloques ' + f(r'\Sigma_{aa},\Sigma_{ab},\Sigma_{bb}') + ', se tiene ' + f(r'b\mid a\sim\mathcal N(\Sigma_{ba}\Sigma_{aa}^{-1}a,\ \Sigma_{bb}-\Sigma_{ba}\Sigma_{aa}^{-1}\Sigma_{ab})') + '. Se prueba viendo que ' + f(r'b-\Sigma_{ba}\Sigma_{aa}^{-1}a') + ' tiene covarianza cero con ' + f('a') + ' (por lo tanto, al ser gaussianos, es independiente) y calculando su varianza, que es el complemento de Schur. Con ' + f('a=y') + ' y ' + f(r'b=f_*') + ' sale la fórmula.</p>'
        + '<p>La media es ' + f(r'\sum_i\alpha_ik(x_i,x_*)') + ' con ' + f(r'\alpha=(K+\sigma^2I)^{-1}y') + ': <b>kernel ridge con ' + f(r'\lambda=\sigma^2') + '</b>. La varianza no depende de ' + f('y') + ': baja cerca de los datos y vuelve a ' + f(r'k(x_*,x_*)') + ' lejos de ellos. Para predecir ' + f(r'y_*') + ' (con ruido) se suma ' + f(r'\sigma^2') + '.</p>')
    + formula('Verosimilitud marginal (para elegir hiperparámetros)', r'\log p(y) = -\tfrac12y^\top(K+\sigma^2I)^{-1}y - \tfrac12\log|K+\sigma^2I| - \tfrac n2\log2\pi',
              'El primer término premia el ajuste y el segundo castiga la complejidad: es una navaja de Occam automática. Se calcula con Cholesky ' + f(r'K+\sigma^2I=LL^\top') + ', donde ' + f(r'\log|K+\sigma^2I| = 2\sum_i\log L_{ii}') + '.')
    + ojo('El largo ' + f(r'\ell') + ' (o ' + f(r'\gamma = 1/(2\ell^2)') + ') del kernel RBF lo es todo: muy chico memoriza (cada punto es una isla), muy grande suaviza hasta una constante. Elígelo con validación o con la verosimilitud marginal, y estandariza las variables, porque el kernel usa distancias.'),
    demo(GPD + """K = kern(xs, xs) + s2 * np.eye(30)
L = np.linalg.cholesky(K)
alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
for x0 in [0.5, 2.5, 5.0, 9.0, 12.0, 20.0]:
    ks = kern(xs, np.array([x0]))[:, 0]
    v = np.linalg.solve(L, ks)
    print(f'x = {x0:5.1f}   media {ks @ alpha:6.3f}   desviación {np.sqrt(1 - v @ v):.3f}   sin(x) = {np.sin(x0):6.3f}')
print('los datos van de', xs.min().round(2), 'a', xs.max().round(2))"""),
    Ej('<p>Verifica el truco: para ' + f(r'x=(1,2)') + ' y ' + f(r'z=(3,-1)') + ', calcula ' + f(r'(1+x^\top z)^2') + ' y ' + f(r'\varphi(x)^\top\varphi(z)') + ' con el ' + f(r'\varphi') + ' de 6 componentes. Guarda ' + c('[kernel, producto]') + '.</p>',
       "x, z = np.array([1.0, 2.0]), np.array([3.0, -1.0])\ndef phi(v):\n    return ...\nresultado = [(1 + x @ z) ** 2, phi(x) @ phi(z)]",
       "x, z = np.array([1.0, 2.0]), np.array([3.0, -1.0])\ndef phi(v):\n    r = np.sqrt(2)\n    return np.array([1, r * v[0], r * v[1], v[0]**2, v[1]**2, r * v[0] * v[1]])\nresultado = [(1 + x @ z) ** 2, phi(x) @ phi(z)]",
       'φ(v) = (1, √2 v1, √2 v2, v1², v2², √2 v1 v2).', orden=True),
    Ej('<p><b>Kernel ridge a mano</b> con kernel RBF ' + f(r'\gamma=0{,}5') + ' y ' + f(r'\lambda=0{,}1') + ' sobre los 200 datos de entrenamiento del seno: calcula ' + f(r'\alpha') + ' y predice en ' + f('x=1,3,5,7,9') + '. Coincide con ' + c("KernelRidge(alpha=0.1, kernel='rbf', gamma=0.5)") + '.</p>',
       SENO + "k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2)\nalpha = ...\ngrilla = np.array([1.0, 3, 5, 7, 9])\nresultado = k(grilla, x_tr) @ alpha",
       SENO + "k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2)\nalpha = np.linalg.solve(k(x_tr, x_tr) + 0.1 * np.eye(len(x_tr)), y_tr)\ngrilla = np.array([1.0, 3, 5, 7, 9])\nresultado = k(grilla, x_tr) @ alpha",
       'alpha = np.linalg.solve(K + 0.1·I, y_tr) con K = k(x_tr, x_tr).', orden=True),
    Ej('<p><b>Proceso gaussiano a mano</b> (kernel RBF con ' + f(r'\ell=1') + ', ' + f(r'\sigma^2=0{,}09') + ', 30 datos). Con Cholesky, calcula la media y la desviación posterior de ' + f('f') + ' en ' + f('x=2{,}5;\\ 5;\\ 12') + ' y la log-verosimilitud marginal. Guarda ' + c('[3 medias, 3 desviaciones, log_ml]') + '. Coincide con ' + c('GaussianProcessRegressor(RBF(1.0), alpha=0.09, optimizer=None)') + '.</p>',
       GPD + """L = np.linalg.cholesky(kern(xs, xs) + s2 * np.eye(30))
alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
Ks = kern(xs, x_nuevo)
media = ...
v = np.linalg.solve(L, Ks)
desv = ...
log_ml = ...
resultado = np.concatenate([media, desv, [log_ml]])""",
       GPD + """L = np.linalg.cholesky(kern(xs, xs) + s2 * np.eye(30))
alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
Ks = kern(xs, x_nuevo)
media = Ks.T @ alpha
v = np.linalg.solve(L, Ks)
desv = np.sqrt(1 - np.sum(v ** 2, axis=0))
log_ml = -0.5 * ys @ alpha - np.sum(np.log(np.diag(L))) - 30 / 2 * np.log(2 * np.pi)
resultado = np.concatenate([media, desv, [log_ml]])""",
       'media = Ksᵀα; varianza = k(x,x) − ‖v‖² con v = L⁻¹k*, y k(x,x) = 1; log|K| = 2 Σ log L_ii.', orden=True),
    Ej('<p>¿Es kernel la distancia ' + f(r'k(x,z)=\lVert x-z\rVert') + '? Toma 20 puntos al azar en ' + f(r'\mathbb R^2') + ' (' + c('rng = np.random.default_rng(0)') + ', normales estándar), arma la matriz de Gram de la distancia y la del RBF ' + f(r'e^{-\lVert x-z\rVert^2}') + ', y revisa si su menor valor propio es ' + f(r'\ge -10^{-10}') + '. Guarda ' + c('[rbf_es_sdp, distancia_es_sdp]') + '.</p>',
       "rng = np.random.default_rng(0)\nP = rng.normal(size=(20, 2))\nD = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)\nes_sdp = lambda M: ...\nresultado = [es_sdp(np.exp(-D**2)), es_sdp(D)]",
       "rng = np.random.default_rng(0)\nP = rng.normal(size=(20, 2))\nD = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)\nes_sdp = lambda M: bool(np.linalg.eigvalsh(M).min() >= -1e-10)\nresultado = [es_sdp(np.exp(-D**2)), es_sdp(D)]",
       'np.linalg.eigvalsh(M).min() >= −1e−10', orden=True),
    '<p>La distancia tiene diagonal cero y entradas positivas fuera de ella, así que su traza (la suma de los valores propios) es 0: algún valor propio es negativo. No es un kernel.</p>',
    propuestos([
        ('Muestra que si ' + f('k_1') + ' y ' + f('k_2') + ' son kernels, ' + f('k_1+k_2') + ' y ' + f(r'c\,k_1') + ' (' + f('c>0') + ') también lo son. Para el producto, usa que el producto de Hadamard de matrices semidefinidas positivas lo es (teorema de Schur).',
         'Para cualquier ' + f('c') + ': ' + f(r'c^\top(K_1+K_2)c = c^\top K_1c + c^\top K_2c\ge0') + ' y ' + f(r'c^\top(aK_1)c = a\,c^\top K_1c\ge0') + '. El producto da la matriz ' + f(r'K_1\circ K_2') + ', semidefinida positiva por Schur. Con esto, ' + f(r'e^{k}=\sum k^m/m!') + ' es kernel (límite de sumas de productos) y el RBF también.'),
        ('En un proceso gaussiano con un solo dato ' + f(r'x_1') + ' y kernel RBF con ' + f(r'k(x,x)=1') + ', escribe la media y la varianza posterior en ' + f(r'x_*') + ' como función de ' + f(r'r = k(x_1,x_*)') + ' y ' + f(r'\sigma^2') + '.',
         'Media ' + f(r'\frac{r}{1+\sigma^2}y_1') + ', varianza ' + f(r'1-\frac{r^2}{1+\sigma^2}') + '. Si ' + f(r'x_*=x_1') + ' (' + f('r=1') + ') y ' + f(r'\sigma^2\to0') + ', la media es ' + f('y_1') + ' y la varianza 0; lejos (' + f(r'r\to0') + '), media 0 y varianza 1: vuelve al prior.'),
        ('¿Cuánto cuesta en tiempo y memoria un proceso gaussiano exacto con ' + f(r'n=50.000') + ' datos? ¿Qué harías?',
         'Cholesky cuesta ' + f(r'n^3/3\approx4\cdot10^{13}') + ' operaciones y la matriz ' + f(r'n^2 = 2{,}5\cdot10^9') + ' números (20 GB en doble precisión): inviable en un computador común. Se usan aproximaciones con ' + f(r'm\ll n') + ' puntos inducidos (costo ' + f(r'O(nm^2)') + '), Nyström o características aleatorias.'),
    ]),
    check([
        ('¿Qué condición debe cumplir una función para ser kernel?', 'Que toda matriz de Gram sea semidefinida positiva.'),
        ('¿Qué relación hay entre kernel ridge y la media posterior de un proceso gaussiano?', 'Son iguales si λ = σ², la varianza del ruido.'),
        ('¿Qué entrega un proceso gaussiano que kernel ridge no?', 'La varianza posterior: cuánta incertidumbre hay en cada predicción.'),
    ]),
])

# ============================================================ bagging y random forest
ENS = REG + COLS + "from sklearn.model_selection import train_test_split\nX = df[cols].to_numpy(float)\ny = df['paes_mat'].to_numpy(float)\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)\nrmse = lambda p: np.sqrt(np.mean((p - y_te) ** 2))\n"
bagging = Lec('bagging', 'Bagging y random forest: por qué promediar reduce la varianza', 'Varianza de un promedio correlacionado derivada, bootstrap, error fuera de la bolsa y decorrelación', 'Avanzado', [
    ideas('<b>Bagging</b> (Breiman, 1996) entrena el mismo modelo en muchas muestras bootstrap y promedia. Casi no cambia el sesgo y baja la varianza: sirve para modelos inestables, como los árboles profundos.',
          'El promedio de ' + f('B') + ' predictores con varianza ' + f(r'\sigma^2') + ' y correlación ' + f(r'\rho') + ' tiene varianza ' + f(r'\rho\sigma^2 + (1-\rho)\sigma^2/B') + ': con ' + f('B') + ' grande queda ' + f(r'\rho\sigma^2') + '. Lo que limita es la <b>correlación</b>.',
          '<b>Random forest</b> (Breiman, 2001) baja esa correlación eligiendo al azar ' + f('m') + ' de las ' + f('p') + ' variables en cada corte. Cada dato queda fuera de cerca del 37 % de las muestras: eso da una validación gratis (error OOB).'),
    formula('Varianza de un promedio de variables correlacionadas', r'\mathrm{Var}\Big(\frac1B\sum_{b=1}^BT_b\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2')
    + deriv('Derivación', '<p>Con ' + f(r'\mathrm{Var}(T_b)=\sigma^2') + ' y ' + f(r'\mathrm{Cov}(T_b,T_c)=\rho\sigma^2') + ' para ' + f(r'b\neq c') + ':</p>'
        + F(r'\mathrm{Var}\Big(\frac1B\sum_bT_b\Big) = \frac{1}{B^2}\Big[\sum_b\mathrm{Var}(T_b) + \sum_{b\neq c}\mathrm{Cov}(T_b,T_c)\Big] = \frac{1}{B^2}\big[B\sigma^2 + B(B-1)\rho\sigma^2\big] = \frac{\sigma^2}{B} + \frac{B-1}{B}\rho\sigma^2.')
        + '<p>Reordenando, ' + f(r'\rho\sigma^2 + (1-\rho)\sigma^2/B') + '. Subir ' + f('B') + ' solo ataca el segundo término, así que agregar árboles <b>no sobreajusta</b>: el error se estabiliza. Para bajar el primero hay que bajar ' + f(r'\rho') + ' sin subir mucho ' + f(r'\sigma^2') + ' ni el sesgo: eso hace el sorteo de variables.</p>')
    + formula('Probabilidad de quedar fuera de una muestra bootstrap', r'P(i\notin\text{muestra}) = \Big(1-\frac1n\Big)^n\ \xrightarrow[n\to\infty]{}\ e^{-1}\approx0{,}368')
    + '<p>Cada muestra bootstrap sortea ' + f('n') + ' filas con reemplazo, y cada sorteo evita a la fila ' + f('i') + ' con probabilidad ' + f('1-1/n') + '. Para predecir la fila ' + f('i') + ' "fuera de la bolsa" se promedian solo los árboles que no la vieron (cerca de un tercio): el error OOB es una estimación casi gratuita del error de generalización.</p>'
    + receta('Random forest', ['Para ' + f('b=1,\\dots,B') + ': sortea una muestra bootstrap.', 'Haz crecer un árbol profundo; en cada nodo, elige al azar ' + f('m') + ' variables y busca el mejor corte solo entre ellas (típico: ' + f(r'm\approx\sqrt p') + ' en clasificación y ' + f('p/3') + ' en regresión).',
        'Predice promediando (regresión) o por votación o promedio de probabilidades (clasificación).', 'Usa el error OOB para elegir ' + f('m') + ' y el tamaño mínimo de hoja.'])
    + ojo('Bagging no ayuda a un modelo estable y de alto sesgo (como una regresión lineal): promediar rectas casi iguales da la misma recta. En estos datos la relación con ' + c('paes_mat') + ' es casi lineal, así que el bosque no le gana a MCO (en el ejemplo queda un par de puntos de RMSE peor). Compara siempre con un modelo simple antes de declarar que el bosque "gana".'),
    demo(ENS + """from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
print('MCO           RMSE prueba:', round(rmse(LinearRegression().fit(X_tr, y_tr).predict(X_te)), 2))
for m in [5, 2, 1]:
    rf = RandomForestRegressor(n_estimators=100, max_features=m, min_samples_leaf=5, oob_score=True, random_state=0).fit(X_tr, y_tr)
    print(f'bosque m = {m}  RMSE prueba: {rmse(rf.predict(X_te)):.2f}   RMSE fuera de la bolsa: {np.sqrt(np.mean((rf.oob_prediction_ - y_tr) ** 2)):.2f}')""", pkgs='scikit-learn'),
    Ej('<p>Calcula ' + f(r'(1-1/n)^n') + ' para ' + f('n=10, 100, 3.000') + ', y la fracción de filas que quedan fuera de una muestra bootstrap real de tamaño 3.000 (' + c('rng = np.random.default_rng(0)') + ', ' + c('rng.integers(0, n, n)') + '). Guarda los 4 números.</p>',
       "rng = np.random.default_rng(0)\nn = 3000\nmuestra = rng.integers(0, n, n)\nfuera = ...\nresultado = [(1 - 1 / k) ** k for k in (10, 100, 3000)] + [fuera]",
       "rng = np.random.default_rng(0)\nn = 3000\nmuestra = rng.integers(0, n, n)\nfuera = 1 - len(np.unique(muestra)) / n\nresultado = [(1 - 1 / k) ** k for k in (10, 100, 3000)] + [fuera]",
       'Fuera = 1 − (número de filas distintas en la muestra)/n.', orden=True),
    Ej('<p><b>Bagging a mano</b> para ' + c('paes_mat') + ': 50 muestras bootstrap (' + c('rng = np.random.default_rng(0)') + ', una llamada a ' + c('rng.integers') + ' por árbol), un ' + c('DecisionTreeRegressor(random_state=0)') + ' sin límite en cada una, y promedio de las predicciones en la prueba. Guarda ' + c('[rmse_un_arbol, rmse_bagging]') + ', donde el árbol solo se entrena con todo el entrenamiento.</p>',
       ENS + """from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(0)
preds = []
for _ in range(50):
    i = rng.integers(0, len(X_tr), len(X_tr))
    ...
solo = DecisionTreeRegressor(random_state=0).fit(X_tr, y_tr).predict(X_te)
resultado = [rmse(solo), rmse(np.mean(preds, axis=0))]""",
       ENS + """from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(0)
preds = []
for _ in range(50):
    i = rng.integers(0, len(X_tr), len(X_tr))
    preds.append(DecisionTreeRegressor(random_state=0).fit(X_tr[i], y_tr[i]).predict(X_te))
solo = DecisionTreeRegressor(random_state=0).fit(X_tr, y_tr).predict(X_te)
resultado = [rmse(solo), rmse(np.mean(preds, axis=0))]""",
       'preds.append(DecisionTreeRegressor(random_state=0).fit(X_tr[i], y_tr[i]).predict(X_te))', orden=True, pkgs='scikit-learn'),
    Ej('<p>Comprueba la fórmula de la varianza por simulación: genera 20.000 réplicas de ' + f('B=10') + ' variables con varianza 1 y correlación ' + f(r'\rho=0{,}4') + ' como ' + f(r'T_b = \sqrt\rho\,Z + \sqrt{1-\rho}\,E_b') + ' (con ' + c('rng = np.random.default_rng(0)') + ': primero ' + c('Z') + ' de tamaño 20.000, luego ' + c('E') + ' de 20.000 × 10). Guarda ' + c('[varianza_simulada, varianza_formula]') + '.</p>',
       "rng = np.random.default_rng(0)\nrho, B, R = 0.4, 10, 20000\nZ = rng.normal(size=R)\nE = rng.normal(size=(R, B))\nT = np.sqrt(rho) * Z[:, None] + np.sqrt(1 - rho) * E\nvar_sim = ...\nvar_form = ...\nresultado = [var_sim, var_form]",
       "rng = np.random.default_rng(0)\nrho, B, R = 0.4, 10, 20000\nZ = rng.normal(size=R)\nE = rng.normal(size=(R, B))\nT = np.sqrt(rho) * Z[:, None] + np.sqrt(1 - rho) * E\nvar_sim = T.mean(axis=1).var()\nvar_form = rho + (1 - rho) / B\nresultado = [var_sim, var_form]",
       'var_sim = T.mean(axis=1).var(); var_form = ρ + (1 − ρ)/B.', orden=True, rt=0.03),
    propuestos([
        ('Con ' + f(r'\sigma^2=1') + ' y ' + f(r'\rho=0{,}5') + ', ¿cuánto baja la varianza al pasar de 1 a 10 y a 1.000 árboles? ¿Y si el sorteo de variables baja ' + f(r'\rho') + ' a 0,2 pero sube ' + f(r'\sigma^2') + ' a 1,3?',
         f('B=1') + ': 1. ' + f('B=10') + ': ' + f(r'0{,}5+0{,}05=0{,}55') + '. ' + f('B=1000') + ': ' + f(r'\approx0{,}5005') + '. Con ' + f(r'\rho=0{,}2,\ \sigma^2=1{,}3') + ' y ' + f('B=1000') + ': ' + f(r'0{,}26+0{,}001\approx0{,}261') + ': casi la mitad, aunque cada árbol es peor.'),
        ('¿Por qué agregar árboles a un random forest no produce sobreajuste, pero hacer cada árbol más profundo sí puede?',
         'Más árboles solo reducen el término ' + f(r'(1-\rho)\sigma^2/B') + ' y el error converge a un límite. La profundidad cambia cada árbol: sube su varianza ' + f(r'\sigma^2') + ' y puede subir ' + f(r'\rho') + ' (todos memorizan los mismos datos), lo que sí se nota en el límite.'),
        ('Explica por qué el error OOB es parecido a una validación cruzada y en qué se diferencia.',
         'Cada fila se predice solo con modelos que no la usaron, como en CV. Pero cada predicción usa cerca de ' + f(r'0{,}37B') + ' árboles en vez de ' + f('B') + ', así que es algo pesimista con pocos árboles, y no sirve para evaluar decisiones tomadas mirando el propio error OOB muchas veces (ahí vuelve el sesgo de selección).'),
    ]),
    check([
        ('¿Qué parte del error reduce el bagging?', 'La varianza; el sesgo queda casi igual al de un árbol.'),
        ('¿Qué hace el sorteo de variables del random forest?', 'Decorrelaciona los árboles, bajando ρ y con ello el piso ρσ² de la varianza.'),
        ('¿Qué fracción de los datos queda fuera de cada muestra bootstrap?', 'Cerca de 1/e ≈ 36,8 %.'),
    ]),
])

# ============================================================ boosting
ADA = EST + "from sklearn.model_selection import train_test_split\nfrom sklearn.tree import DecisionTreeClassifier\nX = df[['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']]\ny = 2 * df['postula'].to_numpy() - 1        # etiquetas -1 y +1\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n"
boosting = Lec('boosting', 'Boosting: AdaBoost y gradient boosting derivados', 'Modelos aditivos por etapas, pérdida exponencial, descenso de gradiente en el espacio de funciones', 'Avanzado', [
    ideas('<b>Boosting</b> construye un modelo aditivo ' + f(r'F_M(x)=\sum_m\beta_mh_m(x)') + ' agregando, uno por uno, modelos débiles (árboles chicos) que corrigen lo que falta. A diferencia de bagging, baja sobre todo el <b>sesgo</b>.',
          '<b>AdaBoost</b> (Freund y Schapire, 1997) es exactamente el ajuste por etapas del modelo aditivo con <b>pérdida exponencial</b> ' + f(r'e^{-yF(x)}') + ' (Friedman, Hastie y Tibshirani, 2000).',
          '<b>Gradient boosting</b> (Friedman, 2001) generaliza a cualquier pérdida derivable: cada árbol se ajusta a menos el gradiente de la pérdida (los <b>pseudo-residuos</b>). Con error cuadrático, son los residuos de siempre.'),
    receta('AdaBoost (etiquetas ' + f(r'y_i\in\{-1,+1\}') + ')', ['Parte con pesos ' + f(r'w_i=1/n') + '.',
        'Para ' + f('m=1,\\dots,M') + ': ajusta un clasificador ' + f(r'h_m') + ' con pesos ' + f('w') + '; calcula su error ponderado ' + f(r'\mathrm{err}_m = \sum_iw_i\,\mathbb 1[h_m(x_i)\ne y_i]/\sum_iw_i') + '.',
        'Pon ' + f(r'\beta_m = \tfrac12\log\frac{1-\mathrm{err}_m}{\mathrm{err}_m}') + ' y actualiza ' + f(r'w_i\leftarrow w_i\,e^{-\beta_my_ih_m(x_i)}') + ' (suben los mal clasificados), y normaliza.',
        'Predice ' + f(r'\mathrm{sign}\big(\sum_m\beta_mh_m(x)\big)') + '.'])
    + deriv('Derivación: AdaBoost minimiza la pérdida exponencial por etapas', '<p>Con ' + f(r'F_{m-1}') + ' fijo, se busca ' + f(r'(\beta,h)') + ' que minimice ' + f(r'\sum_ie^{-y_i(F_{m-1}(x_i)+\beta h(x_i))} = \sum_iw_i\,e^{-\beta y_ih(x_i)}') + ', con ' + f(r'w_i = e^{-y_iF_{m-1}(x_i)}') + '. Como ' + f(r'y_ih(x_i)=\pm1') + ':</p>'
        + F(r'\sum_iw_ie^{-\beta y_ih(x_i)} = e^{-\beta}\!\!\sum_{y_i=h(x_i)}\!\!w_i + e^{\beta}\!\!\sum_{y_i\ne h(x_i)}\!\!w_i = (e^\beta - e^{-\beta})\sum_iw_i\mathbb 1[y_i\ne h(x_i)] + e^{-\beta}\sum_iw_i.')
        + '<p>Para cualquier ' + f(r'\beta>0') + ', el mejor ' + f('h') + ' minimiza el <b>error ponderado</b>. Dividiendo por ' + f(r'\sum w_i') + ' y derivando en ' + f(r'\beta') + ': ' + f(r'e^\beta\mathrm{err} - e^{-\beta}(1-\mathrm{err}) = 0') + ', o sea ' + f(r'\beta = \tfrac12\log\frac{1-\mathrm{err}}{\mathrm{err}}') + '. '
          'Los pesos de la etapa siguiente son ' + f(r'w_i\,e^{-\beta y_ih(x_i)}') + ': justo la actualización de AdaBoost.</p>'
        + '<p>¿Qué estima? En la población, minimizar ' + f(r'\mathbb E[e^{-yF(x)}\mid x] = p\,e^{-F} + (1-p)e^{F}') + ' da ' + f(r'F^*(x) = \tfrac12\log\frac{p(x)}{1-p(x)}') + ': la mitad del log-odds. Por eso ' + f(r'p\approx\sigma(2F)') + '. La pérdida exponencial castiga muchísimo los errores con margen muy negativo: AdaBoost es sensible a etiquetas mal puestas.</p>')
    + formula('Gradient boosting', r'r_{im} = -\Big[\frac{\partial L(y_i,F(x_i))}{\partial F(x_i)}\Big]_{F=F_{m-1}},\qquad F_m(x) = F_{m-1}(x) + \nu\,h_m(x)',
              f(r'h_m') + ' es un árbol de regresión ajustado a ' + f(r'(x_i,r_{im})') + '; ' + f(r'\nu\in(0,1]') + ' es la tasa de aprendizaje (encogimiento). En cada hoja se puede reoptimizar la constante para la pérdida exacta.')
    + deriv('Derivación: descenso de gradiente en el espacio de funciones', '<p>Mira la pérdida de entrenamiento como función de los ' + f('n') + ' valores ' + f(r'F=(F(x_1),\dots,F(x_n))') + ': ' + f(r'\mathcal L(F)=\sum_iL(y_i,F_i)') + '. Un paso de descenso de gradiente es ' + f(r'F\leftarrow F - \nu\nabla\mathcal L(F)') + ', con ' + f(r'(\nabla\mathcal L)_i = \partial L(y_i,F_i)/\partial F_i') + '. '
        'Ese paso solo define valores en los datos de entrenamiento; para generalizar, se ajusta un árbol que aproxime ' + f(r'-\nabla\mathcal L') + ' y se avanza en su dirección.</p>'
        + tabla(['pérdida ' + f('L(y,F)'), 'pseudo-residuo ' + f(r'-\partial L/\partial F')], [[f(r'\tfrac12(y-F)^2'), f('y-F') + ' (el residuo)'], [f('|y-F|'), f(r'\mathrm{sign}(y-F)') + ' (robusto)'],
            ['log-pérdida con ' + f(r'p=\sigma(F)') + ', ' + f(r'y\in\{0,1\}'), f(r'y-p')], ['exponencial, ' + f(r'y\in\{-1,1\}'), f(r'y\,e^{-yF}')]])
        + '<p>Con error cuadrático y ' + f(r'F_0=\bar y') + ', el algoritmo es: ajusta un árbol a los residuos, suma ' + f(r'\nu') + ' veces su predicción, recalcula los residuos y repite.</p>')
    + ojo('Boosting <b>sí</b> sobreajusta si se agregan demasiados árboles. Se controla con la tasa ' + f(r'\nu') + ' (chica, como 0,05 a 0,1), la profundidad de cada árbol (2 a 6), el submuestreo de filas (boosting estocástico) y, sobre todo, eligiendo el número de árboles con validación o parada temprana. Tasa más chica pide más árboles y suele generalizar mejor.'),
    demo(ENS + """from sklearn.ensemble import GradientBoostingRegressor
gb = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.1, random_state=0).fit(X_tr, y_tr)
for m, p in enumerate(gb.staged_predict(X_te), start=1):
    if m in (1, 10, 50, 100, 200, 400):
        print(f'{m:3d} árboles   RMSE prueba {rmse(p):.2f}')""", pkgs='scikit-learn'),
    Ej('<p>Una ronda de AdaBoost a mano: etiquetas ' + c('y = [1, 1, -1, -1, 1]') + ', predicciones del clasificador débil ' + c('h = [1, -1, -1, 1, 1]') + ' y pesos iniciales iguales. Calcula el error ponderado, ' + f(r'\beta') + ' y los pesos nuevos normalizados. Guarda ' + c('[err, beta, w1, ..., w5]') + '.</p>',
       "y = np.array([1, 1, -1, -1, 1])\nh = np.array([1, -1, -1, 1, 1])\nw = np.ones(5) / 5\nerr = ...\nbeta = ...\nw_nuevo = ...\nresultado = np.concatenate([[err, beta], w_nuevo / w_nuevo.sum()])",
       "y = np.array([1, 1, -1, -1, 1])\nh = np.array([1, -1, -1, 1, 1])\nw = np.ones(5) / 5\nerr = w[h != y].sum() / w.sum()\nbeta = 0.5 * np.log((1 - err) / err)\nw_nuevo = w * np.exp(-beta * y * h)\nresultado = np.concatenate([[err, beta], w_nuevo / w_nuevo.sum()])",
       'err = 0,4; β = ½ log(0,6/0,4); w ← w·exp(−β y h).', orden=True),
    Ej('<p><b>AdaBoost con tocones</b> (árboles de profundidad 1) para ' + c('postula') + ': 100 rondas, cada tocón ' + c('DecisionTreeClassifier(max_depth=1)') + ' ajustado con ' + c('sample_weight=w') + '. Acumula ' + f(r'F(x)=\sum\beta_mh_m(x)') + ' en la prueba y guarda la exactitud de ' + f(r'\mathrm{sign}(F)') + ' después de 10 y de 100 rondas.</p>',
       ADA + """w = np.ones(len(y_tr)) / len(y_tr)
F = np.zeros(len(y_te))
acc = []
for m in range(100):
    h = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr, sample_weight=w)
    pred = h.predict(X_tr)
    err = w[pred != y_tr].sum() / w.sum()
    beta = ...
    w = ...
    w = w / w.sum()
    F += beta * h.predict(X_te)
    acc.append(np.mean(np.sign(F) == y_te))
resultado = [acc[9], acc[99]]""",
       ADA + """w = np.ones(len(y_tr)) / len(y_tr)
F = np.zeros(len(y_te))
acc = []
for m in range(100):
    h = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr, sample_weight=w)
    pred = h.predict(X_tr)
    err = w[pred != y_tr].sum() / w.sum()
    beta = 0.5 * np.log((1 - err) / err)
    w = w * np.exp(-beta * y_tr * pred)
    w = w / w.sum()
    F += beta * h.predict(X_te)
    acc.append(np.mean(np.sign(F) == y_te))
resultado = [acc[9], acc[99]]""",
       'beta = ½ log((1 − err)/err); w = w · exp(−beta · y_tr · pred).', orden=True, pkgs='scikit-learn'),
    '<p>Aquí 10 rondas ya logran lo mismo que 100 (cerca de 65 % de exactitud): la relación es casi aditiva y suave, y unos pocos tocones bien ponderados la capturan. Más rondas no ayudan, pero gracias a la pérdida exponencial y a los tocones, que son muy simples, tampoco empeoran mucho.</p>',
    Ej('<p><b>Gradient boosting a mano</b> con error cuadrático para ' + c('paes_mat') + ': ' + f(r'F_0=\bar y') + ' del entrenamiento, 100 árboles ' + c('DecisionTreeRegressor(max_depth=2, random_state=0)') + ' ajustados a los residuos, tasa ' + f(r'\nu=0{,}1') + '. Guarda el RMSE de prueba tras 10 y 100 árboles. Coincide con ' + c('GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1)') + '.</p>',
       ENS + """from sklearn.tree import DecisionTreeRegressor
F = np.full(len(y_tr), y_tr.mean())
F_te = np.full(len(y_te), y_tr.mean())
errores = []
for m in range(100):
    h = ...
    F += 0.1 * h.predict(X_tr)
    F_te += 0.1 * h.predict(X_te)
    errores.append(rmse(F_te))
resultado = [errores[9], errores[99]]""",
       ENS + """from sklearn.tree import DecisionTreeRegressor
F = np.full(len(y_tr), y_tr.mean())
F_te = np.full(len(y_te), y_tr.mean())
errores = []
for m in range(100):
    h = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X_tr, y_tr - F)
    F += 0.1 * h.predict(X_tr)
    F_te += 0.1 * h.predict(X_te)
    errores.append(rmse(F_te))
resultado = [errores[9], errores[99]]""",
       'h = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X_tr, y_tr − F): los residuos actuales.', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Deriva el pseudo-residuo de la log-pérdida ' + f(r'L = -[y\log p+(1-y)\log(1-p)]') + ' con ' + f(r'p=\sigma(F)') + '.',
         'Es la misma cuenta de la <a href="#logistica">logística</a>: ' + f(r'\partial L/\partial F = p-y') + ', así que ' + f(r'r = y - p') + '. Cada árbol se ajusta a la diferencia entre la etiqueta y la probabilidad actual.'),
        ('¿Qué pasa en AdaBoost si un clasificador débil tiene error ponderado 0,5? ¿Y mayor que 0,5?',
         'Con 0,5, ' + f(r'\beta=\tfrac12\log1=0') + ': no aporta y los pesos no cambian (el algoritmo se estanca). Con más de 0,5, ' + f(r'\beta<0') + ': se usa el clasificador al revés, que tiene error menor que 0,5. Por eso basta que el débil sea apenas mejor que el azar.'),
        ('Muestra que el minimizador poblacional de la pérdida exponencial es ' + f(r'F^* = \tfrac12\log\frac{p}{1-p}') + '.',
         f(r'g(F) = p\,e^{-F}+(1-p)e^{F}') + '; ' + f(r'g^\prime(F) = -pe^{-F}+(1-p)e^F = 0\Rightarrow e^{2F} = \frac{p}{1-p}') + ', y ' + f(r'g^{\prime\prime}>0') + '. Es un mínimo.'),
    ]),
    check([
        ('¿En qué se diferencian bagging y boosting?', 'Bagging promedia modelos independientes para bajar varianza; boosting los agrega en secuencia para bajar sesgo.'),
        ('¿Qué es un pseudo-residuo?', 'Menos la derivada de la pérdida respecto de la predicción actual, en cada dato.'),
        ('¿Cómo se evita que gradient boosting sobreajuste?', 'Con tasa de aprendizaje chica, árboles poco profundos, submuestreo y eligiendo el número de árboles por validación.'),
    ]),
])

# ============================================================ calibración
CAL = EST + """from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
X = df[['quintil', 'asistencia', 'preu', 'nem', 'paes_lec']].to_numpy(float)
y = df['postula'].to_numpy()
X_r, X_p, y_r, y_p = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)          # prueba
X_e, X_c, y_e, y_c = train_test_split(X_r, y_r, test_size=0.25, random_state=0, stratify=y_r)  # entrenamiento y calibración
nb = GaussianNB().fit(X_e, y_e)
def ece(p, t, B=10):
    caja = np.minimum((p * B).astype(int), B - 1)
    return sum(np.mean(caja == k) * abs(t[caja == k].mean() - p[caja == k].mean()) for k in range(B) if np.any(caja == k))
"""
calibracion = Lec('calibracion', 'Calibración de probabilidades', 'Diagramas de confiabilidad, ECE, puntajes propios, Brier y su descomposición, Platt e isotónica', 'Avanzado', [
    ideas('Un clasificador está <b>calibrado</b> si, entre todos los casos a los que da probabilidad 0,7, cerca del 70 % son positivos: ' + f(r'P(Y=1\mid\hat p=s)=s') + '.',
          'Discriminar (ordenar bien, AUC alto) y estar calibrado son cosas distintas. Muchos modelos ordenan bien pero entregan probabilidades sesgadas: naive Bayes, SVM, árboles potenciados.',
          'Se recalibra con una función monótona ajustada en datos <b>aparte</b>: logística sobre el puntaje (Platt) o regresión isotónica.'),
    '<p>Las probabilidades importan cuando se usan como tales: para fijar un umbral por costos (la fórmula del <a href="../proyecto/#problema">umbral óptimo</a> supone calibración), para calcular cuántos casos esperar o para combinar modelos.</p>'
    + formula('Error de calibración esperado (ECE) y puntaje de Brier', r'\mathrm{ECE} = \sum_{b=1}^B\frac{n_b}{n}\big|\bar y_b - \bar p_b\big|,\qquad \mathrm{BS} = \frac1n\sum_i(\hat p_i-y_i)^2',
              'Para el ECE se agrupan las predicciones en ' + f('B') + ' cajas (por ejemplo, de ancho 0,1) y se compara la frecuencia observada ' + f(r'\bar y_b') + ' con la probabilidad promedio ' + f(r'\bar p_b') + '. El diagrama de confiabilidad grafica ' + f(r'\bar y_b') + ' contra ' + f(r'\bar p_b') + ': calibrado = diagonal.')
    + deriv('Puntajes propios: por qué Brier y log-pérdida premian decir la verdad', '<p>Si la probabilidad real de un caso es ' + f('q') + ' y el modelo anuncia ' + f('s') + ', el Brier esperado es</p>'
        + F(r'\mathbb E[(s-Y)^2] = q(1-s)^2 + (1-q)s^2,\qquad \frac{d}{ds} = -2q(1-s)+2(1-q)s = 2(s-q) = 0\ \Rightarrow\ s=q.')
        + '<p>Igual con la log-pérdida: ' + f(r'-q\log s-(1-q)\log(1-s)') + ' tiene derivada ' + f(r'-q/s+(1-q)/(1-s)') + ', cero en ' + f('s=q') + '. Un puntaje así se llama <b>propio</b>: el mejor anuncio es la probabilidad verdadera. '
          'El error absoluto ' + f('|s-Y|') + ' <b>no</b> es propio: su esperanza ' + f(r'q(1-s)+(1-q)s') + ' es lineal en ' + f('s') + ' y se minimiza en 0 o 1, premiando exagerar.</p>'
        + '<p>Murphy (1973) descompuso el Brier: ' + f(r'\mathrm{BS} = \underbrace{\textstyle\sum_b\frac{n_b}{n}(\bar p_b-\bar y_b)^2}_{\text{calibración}} - \underbrace{\textstyle\sum_b\frac{n_b}{n}(\bar y_b-\bar y)^2}_{\text{resolución}} + \underbrace{\bar y(1-\bar y)}_{\text{incertidumbre}}') + ' (exacta cuando las predicciones toman pocos valores). Recalibrar ataca el primer término; la resolución depende de cuánto separa el modelo.</p>')
    + tabla(['método', 'qué ajusta', 'cuándo'], [
        ['Platt (Platt, 1999)', f(r'\hat p = \sigma(a\,s+b)') + ' sobre el puntaje ' + f('s') + ' (o su logit)', 'pocos datos de calibración; distorsión en forma de "S"'],
        ['isotónica', 'una función escalonada no decreciente (algoritmo de pool adjacent violators)', 'más datos (cientos o miles); cualquier distorsión monótona']])
    + '<p>Ambos son monótonos, así que no cambian el orden de los casos: el AUC queda igual (la isotónica puede crear empates y moverlo un poco). Lo que cambia es el significado de los números.</p>'
    + ojo('Calibra con datos que el modelo <b>no</b> vio al entrenar: en el entrenamiento, un modelo sobreajustado parece seguro y bien calibrado. La práctica estándar es separar entrenamiento, calibración y prueba, o usar ' + c('CalibratedClassifierCV') + ', que hace la separación con validación cruzada. Y revisa la calibración por subgrupo: un modelo calibrado en promedio puede no estarlo para un grupo (ver <a href="../proyecto/#equidad">equidad</a>).'),
    demo(CAL + """from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
for nombre, m in [('naive Bayes', nb), ('logística', LogisticRegression(max_iter=1000).fit(X_e, y_e)),
                  ('bosque', RandomForestClassifier(n_estimators=200, random_state=0).fit(X_e, y_e))]:
    p = m.predict_proba(X_p)[:, 1]
    print(f'{nombre:12s} AUC {roc_auc_score(y_p, p):.3f}   ECE {ece(p, y_p):.3f}   Brier {np.mean((p - y_p) ** 2):.4f}')""", pkgs='scikit-learn'),
    Ej('<p>Comprueba numéricamente qué puntajes son propios: para ' + f(r'q=0{,}3') + ' y anuncios ' + c('s = np.linspace(0.01, 0.99, 99)') + ', calcula el Brier, la log-pérdida y el error absoluto <b>esperados</b> y guarda el ' + f('s') + ' que minimiza cada uno: ' + c('[s_brier, s_log, s_abs]') + '.</p>',
       "q = 0.3\ns = np.linspace(0.01, 0.99, 99)\nbrier = q * (1 - s) ** 2 + (1 - q) * s ** 2\nlogp = ...\nabsol = ...\nresultado = [s[np.argmin(brier)], s[np.argmin(logp)], s[np.argmin(absol)]]",
       "q = 0.3\ns = np.linspace(0.01, 0.99, 99)\nbrier = q * (1 - s) ** 2 + (1 - q) * s ** 2\nlogp = -(q * np.log(s) + (1 - q) * np.log(1 - s))\nabsol = q * (1 - s) + (1 - q) * s\nresultado = [s[np.argmin(brier)], s[np.argmin(logp)], s[np.argmin(absol)]]",
       'log-pérdida esperada: −[q log s + (1 − q) log(1 − s)]; absoluto: q(1 − s) + (1 − q)s.', orden=True),
    Ej('<p>Calcula el ECE (10 cajas de ancho 0,1) de naive Bayes gaussiano en la <b>prueba</b> y su puntaje de Brier. Guarda ' + c('[ece, brier]') + '. La función ' + c('ece') + ' ya está escrita: léela.</p>',
       CAL + "p = ...\nresultado = [ece(p, y_p), np.mean((p - y_p) ** 2)]",
       CAL + "p = nb.predict_proba(X_p)[:, 1]\nresultado = [ece(p, y_p), np.mean((p - y_p) ** 2)]",
       'p = nb.predict_proba(X_p)[:, 1]', orden=True, pkgs='scikit-learn'),
    Ej('<p><b>Escalamiento de Platt.</b> Ajusta en el conjunto de <b>calibración</b> una logística (' + c('C=1e6') + ', casi sin penalización) de ' + c('y_c') + ' sobre el logit de la probabilidad de naive Bayes (recortada a ' + f(r'[10^{-6},\ 1-10^{-6}]') + '), y aplícala a la prueba. Guarda ' + c('[ece_antes, ece_despues, brier_antes, brier_despues]') + '.</p>',
       CAL + """from sklearn.linear_model import LogisticRegression
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
p_c, p_p = nb.predict_proba(X_c)[:, 1], nb.predict_proba(X_p)[:, 1]
platt = ...
p_p2 = platt.predict_proba(logit(p_p)[:, None])[:, 1]
resultado = [ece(p_p, y_p), ece(p_p2, y_p), np.mean((p_p - y_p) ** 2), np.mean((p_p2 - y_p) ** 2)]""",
       CAL + """from sklearn.linear_model import LogisticRegression
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
p_c, p_p = nb.predict_proba(X_c)[:, 1], nb.predict_proba(X_p)[:, 1]
platt = LogisticRegression(C=1e6).fit(logit(p_c)[:, None], y_c)
p_p2 = platt.predict_proba(logit(p_p)[:, None])[:, 1]
resultado = [ece(p_p, y_p), ece(p_p2, y_p), np.mean((p_p - y_p) ** 2), np.mean((p_p2 - y_p) ** 2)]""",
       'platt = LogisticRegression(C=1e6).fit(logit(p_c)[:, None], y_c)', orden=True, pkgs='scikit-learn'),
    '<p>La pendiente de Platt sale cerca de 0,56: naive Bayes estaba demasiado seguro (multiplica evidencia correlacionada) y la recalibración "encoge" sus log-odds a casi la mitad. El ECE baja a menos de la mitad y el Brier mejora, sin tocar el AUC.</p>',
    propuestos([
        ('Un modelo predice 0,8 para 200 casos, de los cuales 120 son positivos, y 0,2 para 300 casos, de los cuales 90 son positivos. Calcula el ECE con esas dos cajas. ¿Está sobreconfiado o subconfiado?',
         'Caja 0,8: ' + f(r'\bar y=0{,}6') + ', diferencia 0,2. Caja 0,2: ' + f(r'\bar y=0{,}3') + ', diferencia 0,1. ECE ' + f(r'=0{,}4\cdot0{,}2+0{,}6\cdot0{,}1 = 0{,}14') + '. Sobreconfiado: sus probabilidades son más extremas que las frecuencias reales.'),
        ('Muestra que el Brier esperado al anunciar ' + f('s') + ' cuando la verdad es ' + f('q') + ' es ' + f(r'(s-q)^2 + q(1-q)') + '. ¿Qué significan los dos términos?',
         f(r'q(1-s)^2+(1-q)s^2 = s^2 - 2qs + q = (s-q)^2 + q - q^2') + '. El primero es el costo de estar mal calibrado; el segundo, la incertidumbre propia del caso, que ningún modelo puede eliminar.'),
        ('¿Por qué no conviene calibrar con los mismos datos con que se entrenó un bosque aleatorio?',
         'Con árboles profundos, las probabilidades en entrenamiento están cerca de 0 o 1 y casi siempre aciertan: la calibración aprendería que hay que confiar en ellas, y en datos nuevos el modelo quedaría sobreconfiado. Se calibra con predicciones fuera de muestra (un conjunto aparte o las predicciones OOB o de validación cruzada).'),
    ]),
    check([
        ('¿Puede un modelo tener AUC alto y estar mal calibrado?', 'Sí: el AUC solo mide el orden; cualquier transformación monótona de las probabilidades lo deja igual.'),
        ('¿Qué es un puntaje propio?', 'Uno cuyo valor esperado se minimiza anunciando la probabilidad verdadera, como Brier o la log-pérdida.'),
        ('¿Por qué Platt e isotónica no cambian el orden?', 'Porque aplican una función no decreciente al puntaje.'),
    ]),
])

# ============================================================ problemas tipo control
controles = Lec('controles-ml', 'Problemas tipo control', 'Tres problemas integradores con pauta completa, para resolver en papel', 'Avanzado', [
    '<p>Problemas largos al estilo de un control de magíster. Cada uno mezcla varias lecciones. Resuélvelos en papel (son cuentas a mano) y recién después abre la pauta.</p>',
    control('Problema 1: mínimos cuadrados, ridge, Bayes y dejar uno fuera',
        '<p>Datos: ' + f(r'x=(-1,\ 0,\ 1)') + ', ' + f(r'y=(1,\ 2,\ 6)') + '. Modelo ' + f(r'y=\beta_0+\beta_1x+\varepsilon') + '.</p><ol type="a">'
        '<li>Escribe ' + f(r'X^\top X') + ' y ' + f(r'X^\top y') + ', y calcula ' + f(r'\hat\beta') + ', los residuos, ' + f(r's^2') + ' y el error estándar de ' + f(r'\hat\beta_1') + '.</li>'
        '<li>Ajusta ridge penalizando <b>solo la pendiente</b> con ' + f(r'\lambda=2') + '. ¿Por qué el intercepto no cambia?</li>'
        '<li>Supón ' + f(r'\sigma^2=1{,}5') + ' conocido. ¿Qué prior ' + f(r'\beta_1\sim\mathcal N(0,\tau^2)') + ' hace que la media posterior sea la pendiente de (b)? Calcula la varianza posterior de ' + f(r'\beta_1') + ' y compárala con la de MCO.</li>'
        '<li>Calcula los apalancamientos y el error de dejar uno fuera de MCO con el atajo. Verifica a mano el del primer punto. ¿Qué enseña el resultado?</li></ol>',
        '<ol type="a"><li>' + f(r'X^\top X = \begin{pmatrix}3&0\\0&2\end{pmatrix}') + ' (las ' + f('x') + ' suman cero), ' + f(r'X^\top y = (9,\ 5)') + '. Entonces ' + f(r'\hat\beta = (3;\ 2{,}5)') + '. Predicciones ' + f(r'(0{,}5;\ 3;\ 5{,}5)') + ', residuos ' + f(r'(0{,}5;\ -1;\ 0{,}5)') + ' (suman cero), RSS ' + f(r'=1{,}5') + ', ' + f(r's^2 = 1{,}5/(3-2) = 1{,}5') + ', '
        + f(r'\mathrm{Var}(\hat\beta_1) = s^2/2 = 0{,}75') + ', error estándar ' + f(r'\approx0{,}866') + '.</li>'
        '<li>Con ' + f(r'X^\top X') + ' diagonal, cada coeficiente se resuelve por separado: ' + f(r'\hat\beta_1 = 5/(2+2) = 1{,}25') + ' y ' + f(r'\hat\beta_0 = 9/3 = 3') + '. El intercepto no cambia porque ' + f('x') + ' está centrada: no hay covarianza entre ambos y la penalización de la pendiente no se "filtra" al intercepto.</li>'
        '<li>' + f(r'\lambda=\sigma^2/\tau^2=2\Rightarrow\tau^2=0{,}75') + '. Varianza posterior ' + f(r'(1/\tau^2 + \sum x_i^2/\sigma^2)^{-1} = (1{,}333+1{,}333)^{-1} = 0{,}375') + ' y media ' + f(r'0{,}375\cdot5/1{,}5 = 1{,}25') + ', como en (b). Es la mitad de la de MCO (0,75): el prior aporta tanta información como los datos.</li>'
        '<li>' + f(r'h_{ii} = \tfrac13 + x_i^2/2 = (0{,}833;\ 0{,}333;\ 0{,}833)') + ' (suman 2 = ' + f('p') + '). Residuos de dejar uno fuera: ' + f(r'0{,}5/0{,}167=3') + ', ' + f(r'-1/0{,}667=-1{,}5') + ', ' + f('3') + '; ' + f(r'\mathrm{CV} = (9+2{,}25+9)/3 = 6{,}75') + '. '
        'A mano: sin el primer punto, la recta por ' + f('(0,2)') + ' y ' + f('(1,6)') + ' es ' + f('2+4x') + ', que en ' + f('x=-1') + ' predice ' + f('-2') + ': residuo ' + f('1-(-2)=3') + '. El error de entrenamiento (0,5 por punto) era muy optimista: con tres datos, los extremos tienen apalancamiento altísimo.</li></ol>'),
    control('Problema 2: un SVM con kernel, a mano',
        '<p>En una dimensión: ' + f(r'x=-2') + ' y ' + f('x=2') + ' son de la clase ' + f('+1') + '; ' + f('x=-1') + ' y ' + f('x=1') + ', de la clase ' + f('-1') + '.</p><ol type="a">'
        '<li>Muestra que no son linealmente separables en ' + f(r'\mathbb R') + '.</li>'
        '<li>Con ' + f(r'\varphi(x)=(x,\ x^2)') + ', encuentra el hiperplano de margen máximo ' + f(r'(w,b)') + ' y el ancho del margen. (Usa la simetría para suponer ' + f('w_1=0') + '.)</li>'
        '<li>Encuentra los ' + f(r'\alpha_i') + ' del dual y verifica las condiciones de KKT. ¿Cuáles son vectores de soporte?</li>'
        '<li>Escribe ' + f('f(x)') + ' usando solo el kernel ' + f(r'k(x,z)=xz+x^2z^2') + ' y clasifica ' + f('x=0') + ' y ' + f('x=3') + '.</li></ol>',
        '<ol type="a"><li>Un clasificador lineal en ' + f(r'\mathbb R') + ' es un umbral: ' + f(r'\mathrm{sign}(wx+b)') + ' cambia de signo una sola vez. Pero las etiquetas en orden ' + f('-2,-1,1,2') + ' son ' + f('+,-,-,+') + ': cambian dos veces.</li>'
        '<li>Con ' + f('w=(0,w_2)') + ', las restricciones son ' + f(r'4w_2+b\ge1') + ' (positivos) y ' + f(r'-(w_2+b)\ge1') + ' (negativos). Restando, ' + f(r'3w_2\ge2') + '; minimizar ' + f(r'w_2^2') + ' da ' + f(r'w_2 = 2/3') + ' con ambas activas, y ' + f(r'b = -1-w_2 = -5/3') + '. Ancho ' + f(r'2/\lVert w\rVert = 3') + ': justo la distancia entre ' + f('x^2=1') + ' y ' + f('x^2=4') + '.</li>'
        '<li>Por simetría, ' + f(r'\alpha_1=\alpha_4=a') + ' (positivos) y ' + f(r'\alpha_2=\alpha_3=c') + '. ' + f(r'\sum\alpha_iy_i=0') + ' da ' + f('a=c') + '. La segunda coordenada de ' + f(r'w=\sum\alpha_iy_i\varphi(x_i)') + ' es ' + f(r'4a+4a-c-c = 6a = 2/3') + ', así que ' + f(r'a=c=1/9') + '; la primera coordenada es ' + f(r'-2a+c-c+2a=0') + ', consistente. '
        'KKT: ' + f(r'\alpha_i>0') + ' y los cuatro puntos cumplen ' + f(r'y_if(x_i)=1') + ' (holgura complementaria): los cuatro son vectores de soporte.</li>'
        '<li>' + f(r'f(x) = \sum_i\alpha_iy_ik(x_i,x)+b = \tfrac19\big[(-2x+4x^2)-(-x+x^2)-(x+x^2)+(2x+4x^2)\big]-\tfrac53 = \tfrac23x^2-\tfrac53') + '. ' + f(r'f(0)=-5/3<0') + ': clase ' + f('-1') + '. ' + f(r'f(3)=6-5/3\approx4{,}33>0') + ': clase ' + f('+1') + '. La frontera es ' + f(r'x^2 = 2{,}5') + ', o sea ' + f(r'|x|\approx1{,}58') + '.</li></ol>'),
    control('Problema 3: árboles, bagging y boosting',
        '<ol type="a"><li>Un nodo tiene 60 positivos y 40 negativos. El corte en ' + f('x_1') + ' da hijos (45, 5) y (15, 35); el corte en ' + f('x_2') + ' da (55, 15) y (5, 25). ¿Cuál elige CART con Gini?</li>'
        '<li>Cada árbol de un conjunto tiene varianza de predicción 400 y correlación 0,6 entre árboles. Calcula la varianza del promedio con 1, 25 e infinitos árboles. Un random forest baja la correlación a 0,3 pero sube la varianza de cada árbol a 480: ¿conviene?</li>'
        '<li>En la primera ronda de AdaBoost con 10 datos de igual peso, el clasificador débil se equivoca en 2. Calcula ' + f(r'\beta_1') + ' y los pesos nuevos. ¿Qué error ponderado tiene ese mismo clasificador con los pesos nuevos?</li>'
        '<li>Gradient boosting con error cuadrático: ' + f('y=(3,\\ 5,\\ 10)') + ', ' + f(r'F_0=\bar y') + ', un tocón que separa ' + f(r'\{1,2\}') + ' de ' + f(r'\{3\}') + ' y ' + f(r'\nu=0{,}5') + '. Calcula los residuos, ' + f('F_1') + ' y los residuos siguientes.</li></ol>',
        '<ol type="a"><li>Padre: ' + f(r'2\cdot0{,}6\cdot0{,}4=0{,}48') + '. Corte ' + f('x_1') + ': hijos con ' + f(r'p=0{,}9') + ' (Gini 0,18) y ' + f(r'p=0{,}3') + ' (0,42), ponderado ' + f(r'0{,}5\cdot0{,}18+0{,}5\cdot0{,}42=0{,}30') + ', ganancia 0,18. '
        'Corte ' + f('x_2') + ': ' + f(r'p=55/70') + ' (Gini ' + f(r'\approx0{,}337') + ') con peso 0,7, y ' + f(r'p=5/30') + ' (' + f(r'\approx0{,}278') + ') con peso 0,3: ponderado ' + f(r'\approx0{,}319') + ', ganancia ' + f(r'\approx0{,}161') + '. Elige ' + f('x_1') + '.</li>'
        '<li>' + f(r'\rho\sigma^2+(1-\rho)\sigma^2/B') + ': ' + f('B=1') + ': 400; ' + f('B=25') + ': ' + f(r'240+6{,}4=246{,}4') + '; ' + f(r'B\to\infty') + ': 240. Bosque con ' + f(r'B\to\infty') + ': ' + f(r'0{,}3\cdot480 = 144') + '. Conviene: el piso de la varianza baja 40 %, aunque cada árbol sea peor (si el sesgo no sube mucho).</li>'
        '<li>' + f(r'\mathrm{err}=0{,}2') + ', ' + f(r'\beta_1=\tfrac12\log4\approx0{,}693') + '. Los mal clasificados se multiplican por ' + f(r'e^{\beta}=2') + ' y los bien clasificados por ' + f(r'e^{-\beta}=0{,}5') + ': ' + f(r'2\cdot0{,}2+8\cdot0{,}05=0{,}8') + ' antes de normalizar. Pesos nuevos: 0,25 cada mal clasificado y 0,0625 cada bien clasificado. '
        'El error ponderado del mismo clasificador es ahora ' + f(r'2\cdot0{,}25=0{,}5') + ': AdaBoost siempre deja al último clasificador como una moneda, y obliga al siguiente a fijarse en otra cosa.</li>'
        '<li>' + f(r'F_0 = 6') + ', residuos ' + f('(-3,\\ -1,\\ 4)') + '. El tocón predice el promedio de cada hoja: ' + f('(-2,\\ -2,\\ 4)') + '. ' + f(r'F_1 = 6+0{,}5\cdot(-2,-2,4) = (5,\ 5,\ 8)') + '. Residuos nuevos ' + f('(-2,\\ 0,\\ 2)') + ': la suma de cuadrados bajó de 26 a 8.</li></ol>'),
])

# ============================================================ laboratorio
BASE_LAB = """from sklearn.model_selection import train_test_split, KFold, cross_val_score
df = pd.read_csv('estudiantes.csv').dropna(subset=['paes_mat'])
num = ['nem', 'paes_lec', 'quintil', 'preu', 'asistencia', 'horas_estudio']
cat = ['dependencia']
X, y = df[num + cat], df['paes_mat']
"""
lab = Lec('lab-regresion', 'Laboratorio: predecir el puntaje de matemática con validación honesta', 'Separar la prueba, línea base, MCO, ridge y boosting comparados con validación cruzada, y una sola evaluación final', 'Avanzado', [
    intro_lab('Un programa quiere estimar el puntaje PAES de matemática de cada estudiante a partir de su NEM, su puntaje de lectura y su contexto, para planificar apoyo. ¿Qué modelo usar, y cuánto se va a equivocar con estudiantes nuevos?',
              'separar una prueba que no se toca, validación cruzada de 5 partes con semilla, pipelines sin fugas, la línea base, MCO contra ridge (lo que dice la teoría de sesgo y varianza) contra gradient boosting, y un único número final.',
              '<b>Regla del laboratorio:</b> la prueba se usa una sola vez, en el último paso. Todas las comparaciones se hacen con el error de validación cruzada en el entrenamiento.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Separa un 20 % de <b>prueba</b> (' + c('random_state=0') + ') y define ' + c('kf = KFold(5, shuffle=True, random_state=0)') + ' para todas las comparaciones. Guarda ' + c('[filas_entrenamiento, filas_prueba]') + '.</p>',
             ini="X_tr, X_te, y_tr, y_te = ...\nkf = KFold(5, shuffle=True, random_state=0)\n",
             sol="X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)\nkf = KFold(5, shuffle=True, random_state=0)\n",
             fin='resultado = [len(X_tr), len(X_te)]', pista='train_test_split(X, y, test_size=0.2, random_state=0)', orden=True),
        dict(texto='<p><b>Línea base:</b> el RMSE de validación cruzada de predecir siempre el promedio (' + c('DummyRegressor()') + '). Define la función ' + c('cv_rmse(modelo)') + ' que usarás en todo el laboratorio (scikit-learn entrega el RMSE con signo negativo).</p>',
             ini="from sklearn.dummy import DummyRegressor\ndef cv_rmse(modelo):\n    return ...\nrmse_base = cv_rmse(DummyRegressor())\n",
             sol="from sklearn.dummy import DummyRegressor\ndef cv_rmse(modelo):\n    return -cross_val_score(modelo, X_tr, y_tr, cv=kf, scoring='neg_root_mean_squared_error').mean()\nrmse_base = cv_rmse(DummyRegressor())\n",
             fin='resultado = rmse_base', pista="-cross_val_score(modelo, X_tr, y_tr, cv=kf, scoring='neg_root_mean_squared_error').mean()"),
        dict(texto='<p><b>MCO sin fugas.</b> Arma el preprocesamiento: a las numéricas, imputar la mediana (' + c('horas_estudio') + ' tiene faltantes) y estandarizar; a ' + c('dependencia') + ', one-hot. Encadénalo con ' + c('LinearRegression') + ' en un pipeline y calcula su RMSE de validación cruzada. Dentro del pipeline, la mediana y la escala se aprenden en cada parte de entrenamiento.</p>',
             ini="""from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
    (OneHotEncoder(handle_unknown='ignore'), cat))
rmse_mco = ...
""",
             sol="""from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
    (OneHotEncoder(handle_unknown='ignore'), cat))
rmse_mco = cv_rmse(make_pipeline(prep, LinearRegression()))
""",
             fin='resultado = rmse_mco', pista='cv_rmse(make_pipeline(prep, LinearRegression()))'),
        dict(texto='<p><b>Ridge.</b> Prueba ' + f(r'\lambda') + ' en ' + c('[0.1, 1, 10, 100, 1000]') + ' (usa ' + c('clone(prep)') + ' en cada pipeline) y guarda ' + c('[mejor_alpha, su_rmse]') + '. Antes de correrlo, piensa: con unas 2.400 filas y 10 columnas, ' + f(r'p/n') + ' es chico. ¿Cuánto esperas que ayude la regularización?</p>',
             ini="from sklearn.base import clone\nfrom sklearn.linear_model import Ridge\nrmse_ridge = {}\nfor a in [0.1, 1, 10, 100, 1000]:\n    rmse_ridge[a] = ...\nmejor_alpha = min(rmse_ridge, key=rmse_ridge.get)\n",
             sol="from sklearn.base import clone\nfrom sklearn.linear_model import Ridge\nrmse_ridge = {}\nfor a in [0.1, 1, 10, 100, 1000]:\n    rmse_ridge[a] = cv_rmse(make_pipeline(clone(prep), Ridge(alpha=a)))\nmejor_alpha = min(rmse_ridge, key=rmse_ridge.get)\n",
             fin='resultado = [mejor_alpha, rmse_ridge[mejor_alpha]]', pista='rmse_ridge[a] = cv_rmse(make_pipeline(clone(prep), Ridge(alpha=a)))', orden=True),
        dict(texto='<p><b>Un modelo no lineal.</b> Gradient boosting con ' + c('n_estimators=60, max_depth=2, learning_rate=0.2, random_state=0') + ' (mismo preprocesamiento). Guarda su RMSE de validación cruzada. ¿Le gana al modelo lineal?</p>',
             ini="from sklearn.ensemble import GradientBoostingRegressor\ngb = make_pipeline(clone(prep), GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.2, random_state=0))\nrmse_gb = ...\n",
             sol="from sklearn.ensemble import GradientBoostingRegressor\ngb = make_pipeline(clone(prep), GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.2, random_state=0))\nrmse_gb = cv_rmse(gb)\n",
             fin='resultado = rmse_gb', pista='rmse_gb = cv_rmse(gb)'),
        dict(texto='<p><b>Decisión y evaluación final, una sola vez.</b> Elige el modelo con menor RMSE de validación cruzada entre MCO, el mejor ridge y boosting; reentrénalo con <b>todo</b> el entrenamiento y evalúalo en la prueba. Guarda ' + c('[rmse_prueba, r2_prueba]') + '.</p>',
             ini="""candidatos = {
    'mco': (rmse_mco, make_pipeline(clone(prep), LinearRegression())),
    'ridge': (rmse_ridge[mejor_alpha], make_pipeline(clone(prep), Ridge(alpha=mejor_alpha))),
    'boosting': (rmse_gb, gb)}
elegido = min(candidatos, key=lambda k: candidatos[k][0])
modelo = candidatos[elegido][1]
...
pred = ...
rmse_te = np.sqrt(np.mean((pred - y_te) ** 2))
r2_te = 1 - np.sum((pred - y_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
""",
             sol="""candidatos = {
    'mco': (rmse_mco, make_pipeline(clone(prep), LinearRegression())),
    'ridge': (rmse_ridge[mejor_alpha], make_pipeline(clone(prep), Ridge(alpha=mejor_alpha))),
    'boosting': (rmse_gb, gb)}
elegido = min(candidatos, key=lambda k: candidatos[k][0])
modelo = candidatos[elegido][1]
modelo.fit(X_tr, y_tr)
pred = modelo.predict(X_te)
rmse_te = np.sqrt(np.mean((pred - y_te) ** 2))
r2_te = 1 - np.sum((pred - y_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
""",
             fin='resultado = [rmse_te, r2_te]', pista='modelo.fit(X_tr, y_tr) y pred = modelo.predict(X_te).', orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tu informe: la línea base se equivoca en unos 108 puntos; el modelo lineal baja a unos 77 en validación cruzada; ridge empata con MCO '
               '(con ' + f(r'p/n') + ' tan chico la varianza ya era baja, como predice la teoría) y boosting no mejora, señal de que la relación es casi lineal. '
               'En la prueba, el modelo elegido se equivoca en unos 79 puntos y explica cerca de la mitad de la varianza (' + f(r'R^2\approx0{,}48') + '). '
               'Que la prueba salga algo peor que la validación es normal: ese es el número que se reporta.')

# ============================================================ armar la sección
S = legado('ml')
L = {l.id: l for l in S.lecciones}
L['sesgovarianza'].nivel = 'Intermedio'   # panorama de ml/bases: va justo antes de ella
S.lecciones = [
    # Básico
    L['separar'], L['regresion'], L['clasificacion'], mco, emv,
    # Intermedio
    L['cv'], L['pipeline'], L['metricas'], L['sesgovarianza'], bases, ridge, bayes, logistica, discr, criterios, L['arboles'], cart,
    # Avanzado
    svm, kernels, bagging, boosting, calibracion, L['importancia'], L['protocolo'], controles, lab,
]
S.subtitulo = 'Del modelo lineal a SVM, kernels y ensambles: teoría derivada y validación bien hecha'
S.intro += caja('<b>Teoría a fondo.</b> Además de usar scikit-learn con buena validación, el curso deriva paso a paso lo que hay detrás, al nivel de un '
                'ramo de magíster: mínimos cuadrados y su geometría, máxima verosimilitud, ridge y lasso como estimadores bayesianos, regresión '
                'bayesiana, logística con Newton, análisis discriminante, criterios de información, SVM, kernels y procesos gaussianos, árboles, '
                'bagging, boosting y calibración. Cada lección trae derivaciones plegables, ejercicios que se corrigen solos, problemas de lápiz y '
                'papel con pauta y un check; al final hay problemas tipo control y un laboratorio. Reducción de dimensionalidad y clustering están en '
                '<a href="../nosupervisado/">aprendizaje no supervisado</a>, y las redes neuronales en <a href="../deep/">deep learning</a>.')
SECCION = S.ordenar()
