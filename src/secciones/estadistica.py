"""Estadística para modelos: lecciones antiguas + inferencia al nivel de un magíster (estimadores, verosimilitud, pruebas,
regresión, ANOVA, no paramétricas, bayesiana, series de tiempo y remuestreo), con derivaciones."""
from sitio import (Ej, Lec, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('estadistica')
EST = "df = pd.read_csv('estudiantes.csv')\n"

# ============================================================ 1 Propiedades de estimadores
e1 = Lec('estimadores', 'Propiedades de los estimadores', 'Sesgo, varianza, error cuadrático medio, consistencia y eficiencia', 'Intermedio', [
    ideas('Un <b>estimador</b> es una función de la muestra; como la muestra es aleatoria, el estimador es una variable aleatoria con su propia distribución.',
          'Se juzga por su <b>sesgo</b> (si apunta al valor correcto en promedio), su <b>varianza</b> (cuánto se mueve entre muestras) y su <b>error cuadrático medio</b>, que suma ambas cosas.',
          'Insesgado no significa mejor: a veces un poco de sesgo compra mucha menos varianza. <b>Consistente</b> significa que con más datos se acerca al valor verdadero.'),
    '<h3>Definiciones</h3><p>Sea ' + f(r'\hat\theta = T(X_1,\dots,X_n)') + ' un estimador del parámetro ' + f(r'\theta') + '.</p>'
    + tabla(['propiedad', 'definición', 'qué dice'], [
        ['sesgo', f(r'\mathrm{B}(\hat\theta) = \mathbb E[\hat\theta] - \theta'), 'error sistemático'],
        ['varianza', f(r'\mathrm{Var}(\hat\theta) = \mathbb E\big[(\hat\theta - \mathbb E\hat\theta)^2\big]'), 'cuánto cambia de una muestra a otra'],
        ['error cuadrático medio', f(r'\mathrm{ECM}(\hat\theta) = \mathbb E\big[(\hat\theta-\theta)^2\big]'), 'distancia promedio al valor verdadero'],
        ['consistencia', f(r'\hat\theta_n \xrightarrow{p} \theta'), f(r'P(|\hat\theta_n-\theta|>\varepsilon)\to 0') + ' para todo ' + f(r'\varepsilon>0')],
        ['eficiencia relativa', f(r'\mathrm{Var}(\hat\theta_2)/\mathrm{Var}(\hat\theta_1)'), 'entre dos insesgados, cuántas veces más datos necesita el peor']])
    + formula('Descomposición del error cuadrático medio', r'\mathrm{ECM}(\hat\theta) = \mathrm{Var}(\hat\theta) + \mathrm{B}(\hat\theta)^2')
    + deriv('Derivación de la descomposición', '<p>Suma y resta ' + f(r'\mathbb E\hat\theta') + ' dentro del cuadrado:</p>'
        + F(r'\mathbb E\big[(\hat\theta-\theta)^2\big] = \mathbb E\big[(\hat\theta-\mathbb E\hat\theta)^2\big] + 2\,\mathbb E\big[\hat\theta-\mathbb E\hat\theta\big]\big(\mathbb E\hat\theta-\theta\big) + \big(\mathbb E\hat\theta-\theta\big)^2.')
        + '<p>El término del medio es cero porque ' + f(r'\mathbb E[\hat\theta-\mathbb E\hat\theta]=0') + ' y ' + f(r'(\mathbb E\hat\theta-\theta)') + ' es una constante. Quedan la varianza y el sesgo al cuadrado.</p>')
    + deriv('Por qué la varianza muestral divide por n − 1', '<p>Con ' + f(r'X_i') + ' independientes de media ' + f(r'\mu') + ' y varianza ' + f(r'\sigma^2') + ', separa la suma de cuadrados respecto de ' + f(r'\mu') + ':</p>'
        + F(r'\sum_{i=1}^n (X_i-\bar X)^2 = \sum_{i=1}^n (X_i-\mu)^2 - n(\bar X-\mu)^2.')
        + '<p>Tomando esperanza: ' + f(r'n\sigma^2 - n\cdot\frac{\sigma^2}{n} = (n-1)\sigma^2') + '. Por eso ' + f(r'S^2=\frac{1}{n-1}\sum(X_i-\bar X)^2') + ' es insesgado y el estimador que divide por ' + f('n') + ' subestima en un factor ' + f(r'(n-1)/n') + '. '
          'Se "pierde" un grado de libertad porque los residuos ' + f(r'X_i-\bar X') + ' suman cero.</p>')
    + deriv('Consistencia a partir del ECM', '<p>Por la desigualdad de Markov aplicada a ' + f(r'(\hat\theta_n-\theta)^2') + ':</p>'
        + F(r'P\big(|\hat\theta_n-\theta|>\varepsilon\big) \le \frac{\mathbb E[(\hat\theta_n-\theta)^2]}{\varepsilon^2} = \frac{\mathrm{ECM}(\hat\theta_n)}{\varepsilon^2}.')
        + '<p>Si el ECM tiende a cero (sesgo y varianza tienden a cero), el estimador es consistente. Para la media, ' + f(r'\mathrm{ECM}(\bar X)=\sigma^2/n\to0') + ': es la ley débil de los grandes números.</p>')
    + '<h3>Insesgado no es lo mismo que bueno</h3><p>Para datos normales, ' + f(r'\mathrm{SC}=\sum(X_i-\bar X)^2 \sim \sigma^2\chi^2_{n-1}') + ', con media ' + f(r'(n-1)\sigma^2') + ' y varianza ' + f(r'2(n-1)\sigma^4') + '. '
      'Si se estima ' + f(r'\sigma^2') + ' con ' + f(r'\mathrm{SC}/k') + ', el ECM es</p>'
    + F(r'\mathrm{ECM}(k) = \sigma^4\Big[\Big(\frac{n-1}{k}-1\Big)^2 + \frac{2(n-1)}{k^2}\Big],')
    + '<p>que se minimiza en ' + f('k=n+1') + ', no en ' + f('k=n-1') + '. El estimador insesgado no es el de menor error: dividir por un número mayor encoge el estimador, agrega un sesgo chico y quita bastante varianza. '
      'Es la misma lógica de la regularización en <a href="../ml/">aprendizaje de máquinas</a>.</p>'
    + ojo('Un estimador puede ser insesgado y no consistente: usar solo el primer dato, ' + f(r'\hat\mu=X_1') + ', tiene sesgo cero pero su varianza es ' + f(r'\sigma^2') + ' aunque tengas un millón de datos. Y uno sesgado puede ser consistente, como ' + f(r'\mathrm{SC}/n') + '.'),
    demo("rng = np.random.default_rng(0)\nmuestras = rng.normal(0, 2, size=(20_000, 5))   # 20.000 muestras de tamaño 5, sigma² = 4\n"
         "s2_n1 = muestras.var(axis=1, ddof=1)\ns2_n = muestras.var(axis=1, ddof=0)\n"
         "print('promedio con n-1:', s2_n1.mean().round(3), '  con n:', s2_n.mean().round(3), '  verdadero: 4')\n"
         "print('ECM con n-1:', ((s2_n1 - 4) ** 2).mean().round(3), '  con n:', ((s2_n - 4) ** 2).mean().round(3))",
         'El estimador con n − 1 acierta en promedio; el que divide por n tiene sesgo, pero menor ECM.'),
    Ej('<p>Simula 20.000 muestras de tamaño ' + f('n=10') + ' de una normal con ' + f(r'\sigma=2') + ' (' + c('rng = np.random.default_rng(0)') + ', ' + c('rng.normal(0, 2, size=(20_000, 10))') + ') y estima el ECM de '
       + f(r'\mathrm{SC}/k') + ' para ' + f('k = n-1,\\ n,\\ n+1') + '. Guarda ' + c('[ecm_9, ecm_10, ecm_11]') + '. Compáralos con la fórmula: 3,56; 3,04 y 2,91.</p>',
       "rng = np.random.default_rng(0)\nx = rng.normal(0, 2, size=(20_000, 10))\nsc = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)\nresultado = ...",
       "rng = np.random.default_rng(0)\nx = rng.normal(0, 2, size=(20_000, 10))\nsc = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)\nresultado = [((sc / k - 4) ** 2).mean() for k in (9, 10, 11)]",
       'Para cada k: promedio de (sc/k − 4)², porque σ² = 4.', orden=True, rt=0.01),
    Ej('<p>Para ' + f(r'X\sim\mathrm{Uniforme}(0,\theta)') + ' con ' + f(r'\theta=5') + ' y ' + f('n=20') + ', hay dos estimadores insesgados: ' + f(r'\hat\theta_1=2\bar X') + ' y ' + f(r'\hat\theta_2=\frac{n+1}{n}\max_i X_i') + '. '
       'Con 20.000 muestras (' + c('rng = np.random.default_rng(1)') + ', ' + c('rng.uniform(0, 5, size=(20_000, 20))') + ') estima sus ECM y guarda ' + c('[ecm_1, ecm_2]') + '. La teoría da ' + f(r'\theta^2/(3n)\approx0{,}417') + ' y ' + f(r'\theta^2/(n(n+2))\approx0{,}057') + '.</p>',
       "rng = np.random.default_rng(1)\nx = rng.uniform(0, 5, size=(20_000, 20))\nt1 = ...\nt2 = ...\nresultado = [((t1 - 5) ** 2).mean(), ((t2 - 5) ** 2).mean()]",
       "rng = np.random.default_rng(1)\nx = rng.uniform(0, 5, size=(20_000, 20))\nt1 = 2 * x.mean(axis=1)\nt2 = 21 / 20 * x.max(axis=1)\nresultado = [((t1 - 5) ** 2).mean(), ((t2 - 5) ** 2).mean()]",
       't1 = 2·promedio por fila; t2 = (21/20)·máximo por fila.', orden=True, rt=0.02),
    '<p>Los dos apuntan bien, pero el basado en el máximo tiene unas siete veces menos error: usar la información correcta de la muestra (aquí, el máximo es suficiente para ' + f(r'\theta') + ') importa más que la insesgadez.</p>',
    propuestos([
        ('Con la fórmula ' + f(r'\mathrm{ECM}(k)') + ' de arriba, demuestra que el mínimo está en ' + f('k=n+1') + '.',
         'Con ' + f('u=1/k') + ': ' + f(r'g(u)=((n-1)u-1)^2+2(n-1)u^2') + '. ' + f(r"g^{\prime}(u) = 2(n-1)((n-1)u-1)+4(n-1)u = 0 \Rightarrow (n-1)u - 1 + 2u = 0 \Rightarrow u = \frac{1}{n+1}") + '. Como ' + f('g') + ' es una parábola convexa en ' + f('u') + ', es un mínimo.'),
        ('Para ' + f(r'X\sim\mathrm{Uniforme}(0,\theta)') + ', calcula la densidad de ' + f(r'M=\max_i X_i') + ' y muestra que ' + f(r'\mathbb E[M]=\frac{n}{n+1}\theta') + '.',
         f(r'P(M\le m) = (m/\theta)^n') + ', así que ' + f(r'f_M(m) = n m^{n-1}/\theta^n') + ' en ' + f(r'[0,\theta]') + '. ' + f(r'\mathbb E[M]=\int_0^\theta m\,\frac{nm^{n-1}}{\theta^n}dm = \frac{n}{n+1}\theta') + '. Por eso se corrige por ' + f(r'(n+1)/n') + '.'),
        ('Muestra que ' + f(r'\hat\mu=X_1') + ' es insesgado pero no consistente, y que ' + f(r'\hat\mu = \bar X + 1/n') + ' es sesgado pero consistente.',
         f(r'\mathbb E X_1=\mu') + ' pero ' + f(r'P(|X_1-\mu|>\varepsilon)') + ' no depende de ' + f('n') + ' y no tiende a cero. El segundo tiene sesgo ' + f('1/n') + ' y varianza ' + f(r'\sigma^2/n') + ': su ECM ' + f(r'\sigma^2/n+1/n^2\to0') + ', luego es consistente.'),
    ]),
    check([
        ('¿Qué dos fuentes de error suma el ECM?', 'La varianza del estimador y su sesgo al cuadrado.'),
        ('¿Por qué S² divide por n − 1?', 'Porque los residuos respecto de la media muestral suman cero: la esperanza de la suma de cuadrados es (n − 1)σ².'),
        ('¿Un estimador sesgado puede ser preferible?', 'Sí, si su menor varianza compensa el sesgo y tiene menor ECM.'),
    ]),
])

# ============================================================ 2 EMV, Fisher y Cramér-Rao
e2 = Lec('emv', 'Máxima verosimilitud, información de Fisher y Cramér–Rao', 'Score, información, distribución asintótica del EMV y la mejor varianza posible', 'Avanzado', [
    ideas('El <b>estimador de máxima verosimilitud</b> (EMV) elige el parámetro que hace más probable la muestra observada.',
          'La <b>información de Fisher</b> mide cuánto informa cada dato sobre el parámetro: es la curvatura esperada de la log-verosimilitud.',
          'Con muestras grandes, el EMV es aproximadamente normal con varianza ' + f(r'1/I_n(\theta)') + ', y la <b>cota de Cramér–Rao</b> dice que ningún estimador insesgado puede tener menos varianza.'),
    formula('Verosimilitud, score e información', r'\ell(\theta) = \sum_{i=1}^n\log f(x_i;\theta),\qquad U(\theta)=\ell^{\prime}(\theta),\qquad I_n(\theta) = \mathrm{Var}\big(U(\theta)\big) = -\mathbb E\big[\ell^{\prime\prime}(\theta)\big] = n\,I_1(\theta)')
    + deriv('El score tiene media cero y varianza igual a menos la curvatura esperada', '<p>Para un dato, como ' + f(r'\int f(x;\theta)\,dx=1') + ' para todo ' + f(r'\theta') + ', derivando bajo la integral (condiciones de regularidad: el soporte no depende de ' + f(r'\theta') + '):</p>'
        + F(r'0 = \int \partial_\theta f\,dx = \int \partial_\theta\log f\cdot f\,dx = \mathbb E\big[\partial_\theta\log f(X;\theta)\big].')
        + '<p>Derivando otra vez la última igualdad:</p>'
        + F(r'0 = \int \big(\partial^2_\theta\log f\big) f\,dx + \int \big(\partial_\theta\log f\big)^2 f\,dx \ \Rightarrow\ \mathbb E\big[(\partial_\theta\log f)^2\big] = -\mathbb E\big[\partial^2_\theta\log f\big].')
        + '<p>Como el score tiene media cero, el lado izquierdo es su varianza: ' + f(r'I_1(\theta)') + '. Con ' + f('n') + ' datos independientes los scores se suman y la información también.</p>')
    + formula('Distribución asintótica del EMV', r'\sqrt n\,(\hat\theta_n - \theta) \xrightarrow{d} \mathcal N\big(0,\ I_1(\theta)^{-1}\big),\qquad \mathrm{ee}(\hat\theta)\approx \frac{1}{\sqrt{I_n(\hat\theta)}}\ \text{ o }\ \frac{1}{\sqrt{-\ell^{\prime\prime}(\hat\theta)}}')
    + deriv('Idea de la demostración', '<p>Expande el score alrededor del verdadero ' + f(r'\theta') + ' y evalúa en ' + f(r'\hat\theta') + ', donde ' + f(r'U(\hat\theta)=0') + ':</p>'
        + F(r'0 = U(\hat\theta) \approx U(\theta) + U^{\prime}(\theta)(\hat\theta-\theta) \ \Rightarrow\ \sqrt n(\hat\theta-\theta) \approx \frac{U(\theta)/\sqrt n}{-U^{\prime}(\theta)/n}.')
        + '<p>El numerador es una suma de ' + f('n') + ' términos independientes de media 0 y varianza ' + f(r'I_1') + ': por el teorema central del límite tiende a ' + f(r'\mathcal N(0,I_1)') + '. '
          'El denominador, por la ley de los grandes números, tiende a ' + f(r'I_1') + '. El cociente tiende a ' + f(r'\mathcal N(0, I_1/I_1^2) = \mathcal N(0,1/I_1)') + '.</p>')
    + formula('Cota de Cramér–Rao', r'\mathrm{Var}(T) \ \ge\ \frac{\big(\psi^{\prime}(\theta)\big)^2}{I_n(\theta)}\qquad\text{para todo estimador } T \text{ con } \mathbb E[T]=\psi(\theta)',
              'Si ' + f(r'\psi(\theta)=\theta') + ' (insesgado para ' + f(r'\theta') + '), la cota es ' + f(r'1/I_n(\theta)') + '. Un estimador que la alcanza se llama <b>eficiente</b>.')
    + deriv('Derivación de la cota (desigualdad de Cauchy–Schwarz)', '<p>Como ' + f(r'\mathbb E U=0') + ', ' + f(r'\mathrm{Cov}(T,U) = \mathbb E[TU] = \int T(x)\,\partial_\theta f_n(x;\theta)\,dx = \partial_\theta\mathbb E[T] = \psi^{\prime}(\theta)') + '. Por Cauchy–Schwarz:</p>'
        + F(r'\psi^{\prime}(\theta)^2 = \mathrm{Cov}(T,U)^2 \le \mathrm{Var}(T)\,\mathrm{Var}(U) = \mathrm{Var}(T)\,I_n(\theta).')
        + '<p>La igualdad se da solo si ' + f('T') + ' es una función lineal del score, lo que pasa en las familias exponenciales.</p>')
    + '<h3>Un ejemplo completo: la exponencial</h3><p>Con ' + f(r'f(x;\lambda)=\lambda e^{-\lambda x}') + ': ' + f(r'\ell(\lambda) = n\log\lambda - \lambda\sum x_i') + ', ' + f(r'U = n/\lambda - \sum x_i') + ', así que ' + f(r'\hat\lambda = 1/\bar x') + '. '
      'Además ' + f(r"\ell^{\prime\prime} = -n/\lambda^2") + ', luego ' + f(r'I_n = n/\lambda^2') + ' y ' + f(r'\mathrm{ee}(\hat\lambda)\approx\hat\lambda/\sqrt n') + '. El EMV es <b>invariante</b>: el EMV de la media ' + f(r'1/\lambda') + ' es ' + f(r'\bar x') + ', sin hacer cuentas nuevas.</p>'
    + ojo('Las fórmulas asintóticas necesitan regularidad. Si el soporte depende del parámetro (como en la uniforme en ' + f(r'(0,\theta)') + '), el EMV es el máximo, su varianza baja como ' + f(r'1/n^2') + ' y la cota de Cramér–Rao no aplica. Con muestras chicas o parámetros cerca del borde (una probabilidad cerca de 0), la normal asintótica puede ser mala.'),
    demo("rng = np.random.default_rng(2)\nx = rng.exponential(scale=2, size=200)\nfor lam in [0.3, 0.4, 0.5, 0.6, 0.7]:\n    print('λ =', lam, '  log-verosimilitud =', round(200 * np.log(lam) - lam * x.sum(), 2))\nprint('EMV 1/x̄ =', round(1 / x.mean(), 4))",
         'La log-verosimilitud de la exponencial es cóncava y su máximo está en 1/x̄.'),
    Ej('<p>Simula 200 tiempos de espera exponenciales con ' + f(r'\lambda=0{,}5') + ' (' + c('rng = np.random.default_rng(2)') + ', ' + c('rng.exponential(scale=2, size=200)') + '). Calcula el EMV ' + f(r'\hat\lambda') + ', su error estándar con la información de Fisher evaluada en ' + f(r'\hat\lambda') + ' y el intervalo de Wald del 95 %. Guarda ' + c('[lam, ee, inferior, superior]') + '.</p>',
       "rng = np.random.default_rng(2)\nx = rng.exponential(scale=2, size=200)\nlam = ...\nee = ...\nresultado = [lam, ee, lam - 1.96 * ee, lam + 1.96 * ee]",
       "rng = np.random.default_rng(2)\nx = rng.exponential(scale=2, size=200)\nlam = 1 / x.mean()\nee = lam / np.sqrt(len(x))\nresultado = [lam, ee, lam - 1.96 * ee, lam + 1.96 * ee]",
       'λ̂ = 1/promedio; I_n = n/λ², así que ee = λ̂/√n.', orden=True),
    Ej('<p>Cuando no hay fórmula cerrada, se maximiza numéricamente. Ajusta por máxima verosimilitud una gamma (forma ' + f('k') + ', escala ' + f(r'\theta') + ') al gasto de quienes compraron en ' + c('ab_boton.csv') + ', minimizando menos la log-verosimilitud con '
       + c('scipy.optimize.minimize') + ' sobre ' + f(r'(\log k,\log\theta)') + ' (así ambos quedan positivos). Guarda ' + c('[k, theta]') + '.</p>',
       """from scipy import stats, optimize
ab = pd.read_csv('ab_boton.csv')
g = ab.loc[ab['gasto'] > 0, 'gasto'].to_numpy()
def menos_logv(p):
    k, theta = np.exp(p)
    return ...
inicio = np.log([1.0, g.mean()])
opt = optimize.minimize(menos_logv, inicio, method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-8, 'maxiter': 2000})
resultado = list(np.exp(opt.x))""",
       """from scipy import stats, optimize
ab = pd.read_csv('ab_boton.csv')
g = ab.loc[ab['gasto'] > 0, 'gasto'].to_numpy()
def menos_logv(p):
    k, theta = np.exp(p)
    return -stats.gamma.logpdf(g, a=k, scale=theta).sum()
inicio = np.log([1.0, g.mean()])
opt = optimize.minimize(menos_logv, inicio, method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-8, 'maxiter': 2000})
resultado = list(np.exp(opt.x))""",
       '−stats.gamma.logpdf(g, a=k, scale=theta).sum()', orden=True, rt=0.005, pkgs='scipy'),
    Ej('<p>Comprueba la cota de Cramér–Rao. Para ' + f(r'X\sim\mathrm{Poisson}(\lambda=3)') + ' y ' + f('n=25') + ', tanto ' + f(r'\bar X') + ' como ' + f(r'S^2') + ' son insesgados para ' + f(r'\lambda') + '. '
       'Con 20.000 muestras (' + c('rng = np.random.default_rng(3)') + ', ' + c('rng.poisson(3, size=(20_000, 25))') + ') estima sus varianzas y guarda ' + c('[var_media, var_s2, cota]') + ', con la cota ' + f(r'\lambda/n') + ' (pues ' + f(r'I_1=1/\lambda') + ').</p>',
       "rng = np.random.default_rng(3)\nx = rng.poisson(3, size=(20_000, 25))\nresultado = ...",
       "rng = np.random.default_rng(3)\nx = rng.poisson(3, size=(20_000, 25))\nresultado = [x.mean(axis=1).var(), x.var(axis=1, ddof=1).var(), 3 / 25]",
       'Varianza (entre muestras) de los promedios por fila y de las varianzas muestrales por fila (ddof=1).', orden=True, rt=0.02),
    '<p>La media alcanza la cota (0,12): es eficiente. La varianza muestral, también insesgada, tiene unas siete veces más varianza (cerca de 0,87): para la Poisson, ' + f(r'\mathrm{Var}(S^2)=\lambda/n+2\lambda^2/(n-1)') + '.</p>',
    propuestos([
        ('Calcula la información de Fisher de una Bernoulli(' + f('p') + ') y muestra que ' + f(r'\hat p=\bar X') + ' alcanza la cota de Cramér–Rao.',
         f(r'\log f = x\log p+(1-x)\log(1-p)') + '; ' + f(r'\partial^2_p\log f = -x/p^2-(1-x)/(1-p)^2') + '; ' + f(r'I_1 = 1/p + 1/(1-p) = \frac{1}{p(1-p)}') + '. La cota es ' + f(r'p(1-p)/n = \mathrm{Var}(\bar X)') + '.'),
        ('Para la exponencial, calcula la cota de Cramér–Rao para estimar la media ' + f(r'\psi=1/\lambda') + ' y verifica que ' + f(r'\bar X') + ' la alcanza.',
         f(r'\psi^{\prime}(\lambda) = -1/\lambda^2') + ', así que la cota es ' + f(r'\frac{1/\lambda^4}{n/\lambda^2} = \frac{1}{n\lambda^2}') + '. ' + f(r'\mathrm{Var}(\bar X)=\frac{1}{n\lambda^2}') + ': la alcanza.'),
        ('Para ' + f(r'X\sim\mathrm{Uniforme}(0,\theta)') + ', ¿cuál es el EMV? Explica por qué no se puede derivar e igualar a cero y por qué su varianza puede ser menor que "' + f(r'1/I_n') + '".',
         f(r'L(\theta)=\theta^{-n}\,\mathbf 1\{\theta\ge\max x_i\}') + ': decrece en ' + f(r'\theta') + ' desde ' + f(r'\max x_i') + ', así que ' + f(r'\hat\theta=\max x_i') + ' (un borde, no un punto con derivada cero). El soporte depende de ' + f(r'\theta') + ' y no se puede derivar bajo la integral: la teoría de Fisher no aplica, y la varianza es de orden ' + f(r'1/n^2') + '.'),
    ]),
    check([
        ('¿Qué mide la información de Fisher?', 'La curvatura esperada de la log-verosimilitud: cuánta información trae la muestra sobre el parámetro.'),
        ('¿Cuál es el error estándar aproximado de un EMV?', '1/√I_n(θ̂), o la raíz del inverso de la curvatura observada.'),
        ('¿Qué dice la cota de Cramér–Rao?', 'Que ningún estimador insesgado tiene varianza menor que 1/I_n(θ).'),
    ]),
])

# ============================================================ 3 Pivotes, t y método delta
e3 = Lec('pivotes', 'Cómo se construye un intervalo: pivotes, t de Student y método delta', 'Cantidades pivotales, chi-cuadrado, la t derivada de su definición, Wilson y el método delta', 'Intermedio', [
    ideas('Un <b>pivote</b> es una función de los datos y del parámetro cuya distribución no depende del parámetro. Despejar el parámetro de un pivote da un intervalo con cobertura exacta.',
          'La t de Student aparece al reemplazar ' + f(r'\sigma') + ' por ' + f('S') + ': es una normal dividida por la raíz de una chi-cuadrado independiente sobre sus grados de libertad.',
          'El <b>método delta</b> da el error estándar de una función de un estimador, como una razón o un logaritmo.'),
    '<h3>Tres pivotes para datos normales</h3>'
    + tabla(['pivote', 'distribución', 'intervalo que da'], [
        [f(r'Z=\frac{\bar X-\mu}{\sigma/\sqrt n}'), f(r'\mathcal N(0,1)'), 'media con ' + f(r'\sigma') + ' conocida'],
        [f(r'\frac{(n-1)S^2}{\sigma^2}'), f(r'\chi^2_{n-1}'), 'varianza: ' + f(r'\Big[\frac{(n-1)S^2}{\chi^2_{n-1,\,0{,}975}},\ \frac{(n-1)S^2}{\chi^2_{n-1,\,0{,}025}}\Big]')],
        [f(r'T=\frac{\bar X-\mu}{S/\sqrt n}'), f(r't_{n-1}'), 'media con ' + f(r'\sigma') + ' desconocida']])
    + formula('Definición de la t de Student', r'T = \frac{Z}{\sqrt{V/\nu}},\qquad Z\sim\mathcal N(0,1),\ V\sim\chi^2_\nu,\ Z\perp V')
    + deriv('Derivación: por qué (X̄ − μ)/(S/√n) sigue una t con n − 1 grados de libertad', '<p>Para datos normales se usan dos resultados (teorema de Cochran): ' + f(r'(n-1)S^2/\sigma^2\sim\chi^2_{n-1}') + ' y ' + f(r'\bar X') + ' es independiente de ' + f(r'S^2') + '. '
        'La intuición: ' + f(r'\bar X') + ' es la proyección del vector de datos sobre la dirección ' + f(r'(1,\dots,1)') + ' y los residuos viven en el espacio ortogonal de dimensión ' + f('n-1') + '; para una normal con covarianza ' + f(r'\sigma^2I') + ', proyecciones ortogonales son independientes.</p>'
        + '<p>Con ' + f(r'Z = \frac{\bar X-\mu}{\sigma/\sqrt n}') + ' y ' + f(r'V = \frac{(n-1)S^2}{\sigma^2}') + ':</p>'
        + F(r'\frac{Z}{\sqrt{V/(n-1)}} = \frac{(\bar X-\mu)\sqrt n/\sigma}{S/\sigma} = \frac{\bar X-\mu}{S/\sqrt n}\ \sim\ t_{n-1}.')
        + '<p>La ' + f(r'\sigma') + ' desconocida se cancela: por eso es un pivote. Despejando ' + f(r'\mu') + ' de ' + f(r'P(|T|\le t_{n-1,\,0{,}975})=0{,}95') + ' sale ' + f(r'\bar X \pm t_{n-1,\,0{,}975}\,S/\sqrt n') + '. Como ' + f(r'V/\nu\to1') + ' cuando ' + f(r'\nu\to\infty') + ', la t se acerca a la normal.</p>')
    + '<h3>Proporciones: Wald y Wilson</h3><p>El intervalo de Wald ' + f(r'\hat p\pm z\sqrt{\hat p(1-\hat p)/n}') + ' usa el error estándar evaluado en ' + f(r'\hat p') + ' y cubre mal cuando ' + f('p') + ' está cerca de 0 o 1 o ' + f('n') + ' es chico. '
      'El de <b>Wilson</b> (1927) invierte la prueba usando el error estándar bajo cada valor candidato de ' + f('p') + ', es decir, resuelve ' + f(r'|\hat p-p|\le z\sqrt{p(1-p)/n}') + ':</p>'
    + F(r'\frac{\hat p + \frac{z^2}{2n}}{1+\frac{z^2}{n}}\ \pm\ \frac{z}{1+\frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.')
    + formula('Método delta', r'\sqrt n\big(g(\hat\theta)-g(\theta)\big)\xrightarrow{d}\mathcal N\big(0,\ g^{\prime}(\theta)^2\,\sigma^2\big)\quad\text{si}\quad\sqrt n(\hat\theta-\theta)\xrightarrow{d}\mathcal N(0,\sigma^2)',
              'En varias variables: ' + f(r'\mathrm{Var}\,g(\hat\theta)\approx\nabla g^\top\,\Sigma\,\nabla g') + '.')
    + deriv('Derivación del método delta y un ejemplo', '<p>Expansión de Taylor de primer orden: ' + f(r'g(\hat\theta)\approx g(\theta) + g^{\prime}(\theta)(\hat\theta-\theta)') + '. Una constante por una variable aproximadamente normal sigue siendo normal, con la varianza multiplicada por ' + f(r'g^{\prime}(\theta)^2') + '.</p>'
        + '<p>Ejemplo: el <b>lift relativo</b> de un A/B, ' + f(r'r = p_t/p_c') + '. En escala logarítmica, ' + f(r'\log r = \log p_t-\log p_c') + ' y, como ' + f(r'(\log p)^{\prime}=1/p') + ' con ' + f(r'\mathrm{Var}(\hat p)=p(1-p)/n') + ':</p>'
        + F(r'\mathrm{Var}(\log\hat r) \approx \frac{1-p_t}{n_t\,p_t} + \frac{1-p_c}{n_c\,p_c}.')
        + '<p>Se arma el intervalo para ' + f(r'\log r') + ' y se exponencia: queda asimétrico y siempre positivo, como corresponde a una razón.</p>')
    + ojo('Un intervalo del 95 % construido con una aproximación no garantiza 95 % de cobertura: hay que revisarlo, por ejemplo con una simulación como la del ejercicio 3. Con proporciones chicas, prefiere Wilson (o el exacto de Clopper–Pearson) a Wald.'),
    demo("from scipy import stats\nfor gl in [2, 5, 10, 30, 100]:\n    print('t con', gl, 'g.l.:', round(stats.t.ppf(0.975, gl), 3))\nprint('normal:      ', round(stats.norm.ppf(0.975), 3))",
         'El cuantil 0,975 de la t baja hacia 1,96 a medida que crecen los grados de libertad.', pkgs='scipy'),
    Ej('<p>Con los primeros 15 estudiantes de ' + c('estudiantes.csv') + ', calcula el intervalo t del 95 % para la media de ' + c('paes_lec') + '. Guarda ' + c('[inferior, superior]') + '.</p>',
       EST + "x = df['paes_lec'].head(15).to_numpy(float)\nfrom scipy import stats\nt = ...\nee = ...\nresultado = [x.mean() - t * ee, x.mean() + t * ee]",
       EST + "x = df['paes_lec'].head(15).to_numpy(float)\nfrom scipy import stats\nt = stats.t.ppf(0.975, len(x) - 1)\nee = x.std(ddof=1) / np.sqrt(len(x))\nresultado = [x.mean() - t * ee, x.mean() + t * ee]",
       'stats.t.ppf(0.975, n − 1) y S/√n con ddof=1.', orden=True, pkgs='scipy'),
    Ej('<p>Intervalo del 95 % para la <b>desviación estándar</b> de ' + c('paes_lec') + ' en Temuco, con el pivote chi-cuadrado. Calcula el intervalo para ' + f(r'\sigma^2') + ' y sácale raíz. Guarda ' + c('[inferior, superior]') + '.</p>',
       EST + "from scipy import stats\nx = df.loc[df['comuna'] == 'Temuco', 'paes_lec'].to_numpy(float)\nn, s2 = len(x), x.var(ddof=1)\nresultado = ...",
       EST + "from scipy import stats\nx = df.loc[df['comuna'] == 'Temuco', 'paes_lec'].to_numpy(float)\nn, s2 = len(x), x.var(ddof=1)\nresultado = [np.sqrt((n - 1) * s2 / stats.chi2.ppf(0.975, n - 1)), np.sqrt((n - 1) * s2 / stats.chi2.ppf(0.025, n - 1))]",
       'El cuantil 0,975 va en el denominador del límite inferior.', orden=True, pkgs='scipy'),
    Ej('<p>Cobertura real con ' + f('p=0{,}05') + ' y ' + f('n=40') + ': simula 20.000 conteos (' + c('rng = np.random.default_rng(3)') + ', ' + c('rng.binomial(40, 0.05, 20_000)') + '), arma los intervalos de Wald y de Wilson con ' + f('z=1{,}96') + ' y guarda la fracción que contiene a 0,05: ' + c('[cobertura_wald, cobertura_wilson]') + '.</p>',
       """rng = np.random.default_rng(3)
n, p, z = 40, 0.05, 1.96
ph = rng.binomial(n, p, 20_000) / n
ee = np.sqrt(ph * (1 - ph) / n)
cob_wald = ...
centro = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
medio = z / (1 + z**2 / n) * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2))
cob_wilson = ...
resultado = [cob_wald, cob_wilson]""",
       """rng = np.random.default_rng(3)
n, p, z = 40, 0.05, 1.96
ph = rng.binomial(n, p, 20_000) / n
ee = np.sqrt(ph * (1 - ph) / n)
cob_wald = ((ph - z * ee <= p) & (p <= ph + z * ee)).mean()
centro = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
medio = z / (1 + z**2 / n) * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2))
cob_wilson = ((centro - medio <= p) & (p <= centro + medio)).mean()
resultado = [cob_wald, cob_wilson]""",
       'Para cada intervalo: promedio de (inferior ≤ p) & (p ≤ superior).', orden=True),
    '<p>El de Wald cubre bastante menos que el 95 % prometido (cuando no hay ningún éxito su ancho es cero). Wilson queda mucho más cerca.</p>',
    Ej('<p>Método delta: en ' + c('ab_boton.csv') + ', calcula la razón ' + f(r'\hat r=\hat p_t/\hat p_c') + ' de tasas de conversión y su intervalo del 95 % armado en escala logarítmica. Guarda ' + c('[r, inferior, superior]') + '.</p>',
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.groupby('grupo')['convirtio'].agg(['mean', 'count'])\npt, nt = g.loc['tratamiento']\npc, nc = g.loc['control']\nr = pt / pc\nee_log = ...\nresultado = [r, r * np.exp(-1.96 * ee_log), r * np.exp(1.96 * ee_log)]",
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.groupby('grupo')['convirtio'].agg(['mean', 'count'])\npt, nt = g.loc['tratamiento']\npc, nc = g.loc['control']\nr = pt / pc\nee_log = np.sqrt((1 - pt) / (nt * pt) + (1 - pc) / (nc * pc))\nresultado = [r, r * np.exp(-1.96 * ee_log), r * np.exp(1.96 * ee_log)]",
       'ee del log de la razón: √((1 − p_t)/(n_t p_t) + (1 − p_c)/(n_c p_c)).', orden=True),
    propuestos([
        ('Sea ' + f(r'X_1,\dots,X_n\sim\mathrm{Exponencial}(\lambda)') + '. Muestra que ' + f(r'2\lambda\sum X_i\sim\chi^2_{2n}') + ' es un pivote y úsalo para un intervalo exacto para ' + f(r'\lambda') + '.',
         f(r'\lambda X_i\sim\mathrm{Exp}(1)') + ' y ' + f(r'2\lambda X_i\sim\chi^2_2') + '; sumando ' + f('n') + ' independientes, ' + f(r'\chi^2_{2n}') + '. Intervalo: ' + f(r'\Big[\frac{\chi^2_{2n,0{,}025}}{2\sum X_i},\ \frac{\chi^2_{2n,0{,}975}}{2\sum X_i}\Big]') + '.'),
        ('Con el método delta, aproxima el error estándar de ' + f(r'\log\bar X') + ' cuando los datos tienen media ' + f(r'\mu') + ' y desviación ' + f(r'\sigma') + '. ¿Qué es ' + f(r'\sigma/\mu') + '?',
         f(r'g^{\prime}(\mu)=1/\mu') + ', así que ' + f(r'\mathrm{ee}\approx\frac{\sigma}{\mu\sqrt n}') + '. ' + f(r'\sigma/\mu') + ' es el coeficiente de variación: el error relativo de la media.'),
        ('¿Por qué el intervalo t es más ancho que el normal con los mismos datos, y cuándo da casi lo mismo?',
         'Porque reemplazar ' + f(r'\sigma') + ' por ' + f('S') + ' agrega incertidumbre (la raíz de una chi-cuadrado en el denominador engorda las colas). Con ' + f('n') + ' grande, ' + f(r'S\approx\sigma') + ' y ' + f(r't_{n-1,0{,}975}\to1{,}96') + ' (con ' + f('n=30') + ' ya es 2,05; con 100, 1,98).'),
    ]),
    check([
        ('¿Qué hace que una cantidad sea un pivote?', 'Que su distribución no depende del parámetro desconocido.'),
        ('¿De dónde salen los grados de libertad n − 1 de la t?', 'De la chi-cuadrado de (n − 1)S²/σ²: los residuos viven en un espacio de dimensión n − 1.'),
        ('¿Para qué sirve el método delta?', 'Para aproximar el error estándar de una función suave de un estimador (razones, logaritmos, productos).'),
    ]),
])

# ============================================================ 4 Neyman-Pearson, razón de verosimilitud, Wilks
e4 = Lec('neyman-pearson', 'Pruebas óptimas: Neyman–Pearson, razón de verosimilitud y Wilks', 'Errores tipo I y II, la prueba más potente, la función de potencia y la chi-cuadrado de Wilks', 'Avanzado', [
    ideas('Una prueba fija el error tipo I en ' + f(r'\alpha') + ' y busca la mayor <b>potencia</b> (probabilidad de rechazar cuando la alternativa es cierta).',
          'El <b>lema de Neyman–Pearson</b>: para comparar dos hipótesis simples, la prueba más potente rechaza cuando la razón de verosimilitudes es grande.',
          'La <b>razón de verosimilitud generalizada</b> extiende la idea a hipótesis compuestas, y el <b>teorema de Wilks</b> da su distribución: ' + f(r'-2\log\lambda\approx\chi^2_r') + '.'),
    tabla(['', f(r'H_0') + ' cierta', f(r'H_1') + ' cierta'], [['no rechazo', 'correcto', 'error tipo II (prob. ' + f(r'\beta') + ')'], ['rechazo', 'error tipo I (prob. ' + f(r'\alpha') + ')', 'correcto: potencia ' + f(r'1-\beta')]])
    + formula('Lema de Neyman–Pearson (1933)', r'H_0:\theta=\theta_0\ \text{vs}\ H_1:\theta=\theta_1:\quad \text{rechazar si}\ \ \Lambda(x)=\frac{L(\theta_1;x)}{L(\theta_0;x)} > k,\ \ \text{con } k \text{ tal que } P_{\theta_0}(\Lambda>k)=\alpha',
              'Entre todas las pruebas de tamaño ' + f(r'\le\alpha') + ', esta tiene la mayor potencia.')
    + deriv('Demostración', '<p>Sea ' + f(r'\phi^*(x)=\mathbf 1\{f_1(x)>kf_0(x)\}') + ' la prueba de Neyman–Pearson y ' + f(r'\phi(x)\in[0,1]') + ' cualquier otra con ' + f(r'\mathbb E_0\phi\le\alpha') + '. Para todo ' + f('x') + ':</p>'
        + F(r'\big(\phi^*(x)-\phi(x)\big)\big(f_1(x)-k f_0(x)\big)\ \ge\ 0,')
        + '<p>porque si ' + f(r'f_1>kf_0') + ' entonces ' + f(r'\phi^*=1\ge\phi') + ', y si ' + f(r'f_1<kf_0') + ' entonces ' + f(r'\phi^*=0\le\phi') + '. Integrando:</p>'
        + F(r'\mathbb E_1\phi^* - \mathbb E_1\phi \ \ge\ k\big(\mathbb E_0\phi^*-\mathbb E_0\phi\big) = k(\alpha - \mathbb E_0\phi)\ \ge\ 0.')
        + '<p>La potencia de ' + f(r'\phi^*') + ' es mayor o igual que la de cualquier otra prueba del mismo tamaño.</p>')
    + deriv('Ejemplo: media de una normal y su función de potencia', '<p>Con ' + f(r'X_i\sim\mathcal N(\mu,\sigma^2)') + ', ' + f(r'\sigma') + ' conocida y ' + f(r'\mu_1>\mu_0') + ':</p>'
        + F(r'\log\Lambda = \frac{1}{2\sigma^2}\sum_i\big[(x_i-\mu_0)^2-(x_i-\mu_1)^2\big] = \frac{n(\mu_1-\mu_0)}{\sigma^2}\,\bar x + \text{cte}.')
        + '<p>Es creciente en ' + f(r'\bar x') + ', así que la prueba rechaza si ' + f(r'\bar x > \mu_0 + z_{1-\alpha}\sigma/\sqrt n') + ', y esto no depende de qué ' + f(r'\mu_1>\mu_0') + ' se eligió: es <b>uniformemente más potente</b> para la alternativa unilateral. Su potencia es</p>'
        + F(r'1-\beta(\mu_1) = P_{\mu_1}\Big(\bar X>\mu_0+z_{1-\alpha}\tfrac{\sigma}{\sqrt n}\Big) = 1-\Phi\Big(z_{1-\alpha}-\frac{(\mu_1-\mu_0)\sqrt n}{\sigma}\Big).'))
    + formula('Razón de verosimilitud generalizada y teorema de Wilks (1938)', r'\lambda(x) = \frac{\sup_{\theta\in\Theta_0}L(\theta;x)}{\sup_{\theta\in\Theta}L(\theta;x)}\in(0,1],\qquad -2\log\lambda \xrightarrow{d}\chi^2_r\ \text{ bajo } H_0',
              f('r') + ' es el número de restricciones que impone ' + f(r'H_0') + ' (parámetros libres en ' + f(r'\Theta') + ' menos en ' + f(r'\Theta_0') + ').')
    + deriv('Un caso exacto de Wilks', '<p>Con ' + f(r'\sigma') + ' conocida y ' + f(r'H_0:\mu=\mu_0') + ', el EMV libre es ' + f(r'\bar x') + ' y, usando ' + f(r'\sum(x_i-\mu_0)^2 = \sum(x_i-\bar x)^2 + n(\bar x-\mu_0)^2') + ':</p>'
        + F(r'-2\log\lambda = \frac{1}{\sigma^2}\Big[\sum(x_i-\mu_0)^2-\sum(x_i-\bar x)^2\Big] = \Big(\frac{\bar x-\mu_0}{\sigma/\sqrt n}\Big)^2 = Z^2\ \sim\ \chi^2_1.')
        + '<p>En general la demostración es una expansión de Taylor de segundo orden de ' + f(r'\ell') + ' alrededor del EMV, donde aparece la información de Fisher de la lección anterior. Las pruebas de Wald, del score y de razón de verosimilitud son asintóticamente equivalentes.</p>')
    + '<p>La prueba chi-cuadrado de independencia es, en el fondo, una aproximación de la razón de verosimilitud: el estadístico ' + f(r'G = 2\sum O\log(O/E)') + ' es ' + f(r'-2\log\lambda') + ' para tablas de conteo, y el ' + f(r'\chi^2') + ' de Pearson es su aproximación de segundo orden.</p>'
    + ojo('Wilks necesita que el valor de ' + f(r'H_0') + ' esté en el interior del espacio de parámetros. Si se prueba que una varianza es cero (un borde), ' + f(r'-2\log\lambda') + ' se distribuye como una mezcla 50 % en cero y 50 % ' + f(r'\chi^2_1') + ': usar ' + f(r'\chi^2_1') + ' da valores p el doble de grandes.'),
    demo("from scipy import stats\nz = stats.norm.ppf(0.95)\nfor mu1 in [500, 510, 520, 530, 550]:\n    print('μ1 =', mu1, '  potencia con n = 50:', round(1 - stats.norm.cdf(z - (mu1 - 500) * np.sqrt(50) / 100), 3))",
         'La función de potencia de la prueba z unilateral: vale α = 0,05 en la nula y sube con el efecto.', pkgs='scipy'),
    Ej('<p>Potencia de la prueba z unilateral: ' + f(r'\mu_0=500') + ', ' + f(r'\sigma=100') + ', ' + f('n=50') + ', ' + f(r'\alpha=0{,}05') + '. Guarda la potencia contra ' + f(r'\mu_1=530') + ' y el ' + f('n') + ' mínimo (entero) para que la potencia llegue a 0,9.</p>',
       "from scipy import stats\nmu0, mu1, sigma, alfa = 500, 530, 100, 0.05\nz = stats.norm.ppf(1 - alfa)\ndef potencia(n):\n    return ...\nn_min = ...\nresultado = [potencia(50), n_min]",
       "from scipy import stats\nmu0, mu1, sigma, alfa = 500, 530, 100, 0.05\nz = stats.norm.ppf(1 - alfa)\ndef potencia(n):\n    return 1 - stats.norm.cdf(z - (mu1 - mu0) * np.sqrt(n) / sigma)\nn_min = int(np.ceil(((z + stats.norm.ppf(0.9)) * sigma / (mu1 - mu0)) ** 2))\nresultado = [potencia(50), n_min]",
       'Potencia 0,9 exige (μ₁ − μ₀)√n/σ ≥ z₀,₉₅ + z₀,₉₀; despeja n y redondea hacia arriba.', orden=True, pkgs='scipy'),
    Ej('<p>Comprueba Wilks con una Poisson. Para ' + f(r'H_0:\lambda=4') + ' y ' + f('n=30') + ', ' + f(r'-2\log\lambda = 2n\big[\bar x\log(\bar x/4)-(\bar x-4)\big]') + '. Simula 20.000 muestras bajo ' + f(r'H_0') + ' (' + c('rng = np.random.default_rng(4)') + ', ' + c('rng.poisson(4, size=(20_000, 30))') + ') y guarda '
       + c('[fracción que supera el cuantil 0,95 de la chi-cuadrado con 1 g.l., promedio del estadístico]') + '. Deberían ser cercanos a 0,05 y a 1.</p>',
       "from scipy import stats\nrng = np.random.default_rng(4)\nxb = rng.poisson(4, size=(20_000, 30)).mean(axis=1)\nest = ...\nresultado = [(est > stats.chi2.ppf(0.95, 1)).mean(), est.mean()]",
       "from scipy import stats\nrng = np.random.default_rng(4)\nxb = rng.poisson(4, size=(20_000, 30)).mean(axis=1)\nest = 2 * 30 * (xb * np.log(xb / 4) - (xb - 4))\nresultado = [(est > stats.chi2.ppf(0.95, 1)).mean(), est.mean()]",
       '2·n·(x̄·log(x̄/4) − (x̄ − 4)) con x̄ por fila.', orden=True, rt=0.03, pkgs='scipy'),
    Ej('<p>Prueba de razón de verosimilitud (estadístico ' + f('G') + ') de independencia entre ' + c('dependencia') + ' y ' + c('postula') + '. Con la tabla observada ' + f('O') + ' y la esperada ' + f(r'E_{ij}=\frac{(\text{fila}_i)(\text{columna}_j)}{n}') + ', calcula ' + f(r'G=2\sum O\log(O/E)') + ' y su valor p con ' + f(r'(f-1)(c-1)') + ' grados de libertad. Guarda ' + c('[G, p]') + '.</p>',
       EST + "from scipy import stats\nO = pd.crosstab(df['dependencia'], df['postula']).to_numpy(float)\nE = ...\nG = ...\ngl = (O.shape[0] - 1) * (O.shape[1] - 1)\nresultado = [G, stats.chi2.sf(G, gl)]",
       EST + "from scipy import stats\nO = pd.crosstab(df['dependencia'], df['postula']).to_numpy(float)\nE = O.sum(axis=1, keepdims=True) * O.sum(axis=0, keepdims=True) / O.sum()\nG = 2 * (O * np.log(O / E)).sum()\ngl = (O.shape[0] - 1) * (O.shape[1] - 1)\nresultado = [G, stats.chi2.sf(G, gl)]",
       'E = totales de fila (columna) × totales de columna (fila) / n; usa keepdims para que el producto sea una tabla.', orden=True, rt=0.005, pkgs='scipy'),
    propuestos([
        ('Con ' + f(r'X_1,\dots,X_n\sim\mathrm{Exponencial}(\lambda)') + ', encuentra la prueba más potente de ' + f(r'H_0:\lambda=1') + ' contra ' + f(r'H_1:\lambda=2') + '. ¿En qué estadístico se basa y en qué dirección rechaza?',
         f(r'\Lambda = \frac{2^n e^{-2\sum x}}{e^{-\sum x}} = 2^n e^{-\sum x_i}') + ', decreciente en ' + f(r'\sum x_i') + ': se rechaza si ' + f(r'\sum x_i < c') + ', con ' + f('c') + ' el cuantil ' + f(r'\alpha') + ' de una Gamma(' + f('n') + ', 1) (o ' + f(r'2\sum x_i<\chi^2_{2n,\alpha}') + '). Tiene sentido: tasas más altas dan esperas más cortas.'),
        ('Para dos poblaciones Bernoulli, escribe ' + f(r'-2\log\lambda') + ' para ' + f(r'H_0:p_1=p_2') + '. ¿Cuántos grados de libertad tiene?',
         f(r'-2\log\lambda = 2\big[\ell(\hat p_1,\hat p_2) - \ell(\hat p,\hat p)\big]') + ' con ' + f(r'\ell(p_1,p_2)=\sum_j x_j\log p_j+(n_j-x_j)\log(1-p_j)') + ' y ' + f(r'\hat p') + ' la tasa conjunta. Hay 2 parámetros libres contra 1 bajo ' + f(r'H_0') + ': 1 grado de libertad. Es el ' + f('G') + ' de la tabla 2×2.'),
        ('Una prueba tiene potencia 0,5 con ' + f('n=100') + ' para cierto efecto. Usando la fórmula de la potencia, ¿qué ' + f('n') + ' da potencia 0,8 con ' + f(r'\alpha=0{,}05') + ' unilateral?',
         'Potencia 0,5 significa ' + f(r'\delta\sqrt{100}/\sigma = z_{0{,}95}=1{,}645') + '. Para 0,8: ' + f(r'\delta\sqrt n/\sigma = 1{,}645+0{,}842=2{,}487') + '. Entonces ' + f(r'n = 100\cdot(2{,}487/1{,}645)^2\approx 229') + '.'),
    ]),
    check([
        ('¿Qué maximiza la prueba de Neyman–Pearson?', 'La potencia, entre todas las pruebas con el mismo error tipo I.'),
        ('¿Qué distribución tiene −2 log λ bajo H₀ con muestras grandes?', 'Una chi-cuadrado con tantos grados de libertad como restricciones impone H₀.'),
        ('¿Cuándo falla la aproximación de Wilks?', 'Cuando el valor de H₀ está en el borde del espacio de parámetros, o con muestras chicas.'),
    ]),
])

# ============================================================ 5 FWER, Holm, BH
e5 = Lec('fdr', 'Muchas pruebas a la vez: FWER, Holm y Benjamini–Hochberg', 'Error de familia, tasa de falsos descubrimientos, por qué BH la controla y qué hacer con dependencia', 'Avanzado', [
    ideas('Con ' + f('m') + ' pruebas hay dos metas distintas: no cometer <b>ningún</b> falso positivo (FWER) o mantener baja la <b>proporción</b> de falsos entre los descubrimientos (FDR).',
          'Bonferroni y Holm controlan el FWER; Holm es siempre al menos tan potente como Bonferroni.',
          'Benjamini–Hochberg controla la FDR en ' + f(r'\frac{m_0}{m}q\le q') + ' con pruebas independientes, y rechaza muchas más hipótesis cuando hay bastantes efectos reales.'),
    tabla(['', 'no rechazadas', 'rechazadas', 'total'], [[f('H_0') + ' verdaderas', f('U'), f('V') + ' (falsos descubrimientos)', f('m_0')], [f('H_0') + ' falsas', f('T'), f('S'), f('m-m_0')], ['total', f('m-R'), f('R'), f('m')]])
    + formula('Dos tasas de error', r'\mathrm{FWER} = P(V\ge1),\qquad \mathrm{FDR} = \mathbb E\Big[\frac{V}{\max(R,1)}\Big]',
              'Si todas las nulas son ciertas, ' + f('V=R') + ' y la FDR coincide con el FWER. En otro caso, ' + f(r'\mathrm{FDR}\le\mathrm{FWER}') + '.')
    + deriv('Bonferroni: la cota de la unión', F(r'P(V\ge1) = P\Big(\bigcup_{i\in H_0}\{p_i\le\alpha/m\}\Big) \le \sum_{i\in H_0}P(p_i\le\alpha/m) = m_0\frac{\alpha}{m}\le\alpha.')
        + '<p>No necesita independencia: vale para cualquier dependencia. El precio es potencia: con ' + f('m=1.000') + ', cada prueba se hace al 0,005 %.</p>')
    + receta('Holm (1979): Bonferroni por pasos', ['Ordena los valores p: ' + f(r'p_{(1)}\le\dots\le p_{(m)}') + '.', 'Rechaza ' + f(r'H_{(1)}') + ' si ' + f(r'p_{(1)}\le\alpha/m') + '; luego ' + f(r'H_{(2)}') + ' si ' + f(r'p_{(2)}\le\alpha/(m-1)') + ', y así.', 'Detente en el primer ' + f('k') + ' con ' + f(r'p_{(k)}>\alpha/(m-k+1)') + ': no rechazas esa ni las siguientes.'])
    + receta('Benjamini–Hochberg (1995)', ['Ordena los valores p.', 'Busca el mayor ' + f('k') + ' con ' + f(r'p_{(k)}\le\frac{k}{m}q') + '.', 'Rechaza ' + f(r'H_{(1)},\dots,H_{(k)}') + ' (todas las de valor p hasta ese, aunque alguna intermedia no cumpla).'])
    + deriv('Por qué BH controla la FDR con pruebas independientes', '<p>Escribe ' + f(r'\mathrm{FDR}=\sum_{i\in H_0}\mathbb E\big[\mathbf 1\{i\text{ rechazada}\}/\max(R,1)\big]') + ' y fija una nula ' + f('i') + '. Sea ' + f(r'R^{(i)}_k') + ' el evento "si ' + f(r'p_i') + ' se pusiera en 0, BH rechazaría exactamente ' + f('k') + ' hipótesis": depende solo de los demás valores p, que son independientes de ' + f(r'p_i') + '. '
        'Se puede ver que ' + f('i') + ' es rechazada con ' + f('R=k') + ' exactamente cuando ' + f(r'p_i\le kq/m') + ' y ocurre ' + f(r'R^{(i)}_k') + '. Entonces, como ' + f(r'p_i\sim\mathrm{U}(0,1)') + ':</p>'
        + F(r'\mathbb E\Big[\frac{\mathbf 1\{i\text{ rech.}\}}{\max(R,1)}\Big] = \sum_{k=1}^m\frac1k\,P\Big(p_i\le\frac{kq}{m}\Big)P\big(R^{(i)}_k\big) = \sum_k\frac1k\cdot\frac{kq}{m}\,P\big(R^{(i)}_k\big) = \frac{q}{m}.')
        + '<p>(Los eventos ' + f(r'R^{(i)}_k') + ' son disjuntos y suman 1.) Sumando sobre las ' + f('m_0') + ' nulas: ' + f(r'\mathrm{FDR} = \frac{m_0}{m}q') + '. Benjamini y Yekutieli (2001) mostraron que sigue valiendo con cierta dependencia positiva, y que con dependencia arbitraria basta usar ' + f(r'q/\sum_{j=1}^m 1/j') + '.</p>')
    + tabla(['situación', 'qué controlar'], [['ensayo clínico confirmatorio con 3 desenlaces', 'FWER (Holm): un solo falso positivo cambia una decisión'],
                                              ['20.000 genes o 500 variantes de un sitio web', 'FDR (BH): se aceptan algunos falsos si la lista de descubrimientos es mayormente real'],
                                              ['análisis exploratorio para generar hipótesis', 'reportar todo y confirmar con datos nuevos']])
    + ojo('Corregir no arregla el <b>p-hacking</b>: si probaste 50 análisis y reportas 5, la corrección se hace con ' + f('m=50') + ', no con 5. Y "significativo después de BH" no dice cuál de los descubrimientos es falso: dice que en promedio una fracción ' + f(r'\le q') + ' lo es.'),
    demo("rng = np.random.default_rng(0)\nm = 10\np = np.sort(rng.uniform(size=m) ** 3)    # valores p de ejemplo\nk = np.arange(1, m + 1)\n"
         "print(pd.DataFrame({'p': p.round(4), 'umbral_holm': (0.05 / (m - k + 1)).round(4), 'umbral_bh': (k / m * 0.05).round(4)}))"),
    Ej('<p>Simula 1.000 pruebas unilaterales: 900 nulas (estadístico ' + f(r'\mathcal N(0,1)') + ') y 100 con efecto (' + f(r'\mathcal N(3,1)') + '), en ese orden, con ' + c('rng = np.random.default_rng(5)') + '. Cuenta cuántas rechaza cada método al 5 % e implementa Holm y BH a mano. Guarda ' + c('[n_bonferroni, n_holm, n_bh]') + '.</p>',
       """from scipy import stats
rng = np.random.default_rng(5)
z = np.concatenate([rng.normal(0, 1, 900), rng.normal(3, 1, 100)])
p = stats.norm.sf(z)
m, a = len(p), 0.05
ps = np.sort(p)
k = np.arange(1, m + 1)
n_bonf = (p <= a / m).sum()
pasa_holm = ps <= a / (m - k + 1)
n_holm = ...          # cuántas pasan ANTES del primer fracaso
pasa_bh = ps <= k / m * a
n_bh = ...            # el mayor k que pasa (0 si ninguno)
resultado = [n_bonf, n_holm, n_bh]""",
       """from scipy import stats
rng = np.random.default_rng(5)
z = np.concatenate([rng.normal(0, 1, 900), rng.normal(3, 1, 100)])
p = stats.norm.sf(z)
m, a = len(p), 0.05
ps = np.sort(p)
k = np.arange(1, m + 1)
n_bonf = (p <= a / m).sum()
pasa_holm = ps <= a / (m - k + 1)
n_holm = m if pasa_holm.all() else int(np.argmin(pasa_holm))
pasa_bh = ps <= k / m * a
n_bh = int(k[pasa_bh].max()) if pasa_bh.any() else 0
resultado = [n_bonf, n_holm, n_bh]""",
       'Holm: np.argmin(pasa_holm) es el índice del primer False. BH: el mayor k con pasa_bh verdadero.', orden=True, pkgs='scipy'),
    '<p>Aquí Holm rechaza lo mismo que Bonferroni (los umbrales casi no cambian cuando hay pocos rechazos entre 1.000), mientras que BH encuentra cerca de tres veces más efectos, con una proporción esperada de falsos de a lo más 5 %.</p>',
    Ej('<p>Estima la FDR por simulación. Repite 500 veces: ' + f('m=200') + ' pruebas, las primeras 160 nulas y 40 con efecto ' + f(r'\mathcal N(3,1)') + ' (' + c('rng = np.random.default_rng(6)') + ', una matriz de ' + f(r'500\times200') + '). En cada repetición calcula la proporción de falsos entre los rechazos (0 si no rechaza nada) '
       'con BH (' + f('q=0{,}05') + ') y sin corregir (' + f(r'p\le0{,}05') + '). Guarda ' + c('[fdr_bh, fdr_sin_corregir]') + '. La teoría dice ' + f(r'\mathrm{FDR}_{BH}=\frac{160}{200}0{,}05=0{,}04') + '.</p>',
       """from scipy import stats
rng = np.random.default_rng(6)
efecto = np.r_[np.zeros(160), np.full(40, 3.0)]
P = stats.norm.sf(rng.normal(size=(500, 200)) + efecto)
nula = efecto == 0
def fdp(rechazo):
    return (rechazo & nula).sum() / max(rechazo.sum(), 1)
def bh(p, q=0.05):
    orden = np.argsort(p)
    pasa = p[orden] <= np.arange(1, len(p) + 1) / len(p) * q
    k = pasa.nonzero()[0].max() + 1 if pasa.any() else 0
    rech = np.zeros(len(p), bool)
    rech[orden[:k]] = True
    return rech
resultado = ...""",
       """from scipy import stats
rng = np.random.default_rng(6)
efecto = np.r_[np.zeros(160), np.full(40, 3.0)]
P = stats.norm.sf(rng.normal(size=(500, 200)) + efecto)
nula = efecto == 0
def fdp(rechazo):
    return (rechazo & nula).sum() / max(rechazo.sum(), 1)
def bh(p, q=0.05):
    orden = np.argsort(p)
    pasa = p[orden] <= np.arange(1, len(p) + 1) / len(p) * q
    k = pasa.nonzero()[0].max() + 1 if pasa.any() else 0
    rech = np.zeros(len(p), bool)
    rech[orden[:k]] = True
    return rech
resultado = [np.mean([fdp(bh(p)) for p in P]), np.mean([fdp(p <= 0.05) for p in P])]""",
       'Promedia fdp(bh(p)) y fdp(p <= 0.05) sobre las 500 filas de P.', orden=True, rt=0.05, pkgs='scipy'),
    propuestos([
        ('Valores p ordenados: 0,001; 0,008; 0,012; 0,041; 0,20. Con 5 % aplica Bonferroni, Holm y BH. ¿Cuántas rechaza cada uno?',
         'Bonferroni (umbral 0,01): 2. Holm: 0,001 ≤ 0,01, 0,008 ≤ 0,0125, 0,012 ≤ 0,0167, 0,041 > 0,025 → 3. BH (umbrales 0,01; 0,02; 0,03; 0,04; 0,05): el mayor ' + f('k') + ' que cumple es 3 (0,041 > 0,04 y 0,20 > 0,05) → 3.'),
        ('Demuestra que Holm controla el FWER. Pista: considera la primera nula verdadera que se rechaza.',
         'Sea ' + f('j') + ' la posición, en el orden de los p, de la nula verdadera con menor valor p. Antes de ella hay a lo más ' + f('m-m_0') + ' hipótesis, así que ' + f(r'j\le m-m_0+1') + ' y su umbral es ' + f(r'\alpha/(m-j+1)\le\alpha/m_0') + '. Para cometer un error Holm debe rechazarla, lo que exige que alguna nula tenga ' + f(r'p\le\alpha/m_0') + ', con probabilidad ' + f(r'\le m_0\cdot\alpha/m_0=\alpha') + ' por la cota de la unión.'),
        ('Si todas las hipótesis son nulas (' + f('m_0=m') + '), ¿qué controla BH? ¿Y si casi todas son falsas?',
         'Con ' + f('m_0=m') + ', cualquier rechazo es falso, así que FDR = FWER y BH controla el FWER en ' + f('q') + ' (control <i>débil</i>: solo cuando todas las nulas son ciertas). Si casi todas son falsas, ' + f(r'm_0/m\approx0') + ' y BH es muy permisivo: la FDR real queda muy por debajo de ' + f('q') + '; hay métodos adaptativos que estiman ' + f('m_0') + ' (Storey, 2002).'),
    ]),
    check([
        ('¿Qué diferencia hay entre FWER y FDR?', 'El FWER es la probabilidad de al menos un falso positivo; la FDR es la proporción esperada de falsos entre los descubrimientos.'),
        ('¿Necesita Bonferroni independencia?', 'No: se apoya en la cota de la unión, que vale siempre.'),
        ('¿Cuánto vale la FDR de BH con pruebas independientes?', 'Exactamente m₀q/m, que es a lo más q.'),
    ]),
])

# ============================================================ 6 Regresión inferencial
REG = EST + "d = df.dropna(subset=['paes_mat', 'horas_estudio'])\ny = d['paes_mat'].to_numpy(float)\nX = np.column_stack([np.ones(len(d)), d[['nem', 'horas_estudio', 'preu']].to_numpy(float)])\nn, p = X.shape\n"
e6 = Lec('reg-inferencia', 'Regresión lineal inferencial: errores estándar, errores robustos y multicolinealidad', 'Var(β̂) derivada, la prueba t, el sándwich de White y el factor de inflación de la varianza', 'Avanzado', [
    ideas('Bajo los supuestos clásicos, ' + f(r'\hat\beta') + ' es insesgado y su varianza es ' + f(r'\sigma^2(X^\top X)^{-1}') + ': de ahí salen los errores estándar que entrega cualquier programa.',
          'Si la varianza del error cambia entre observaciones (<b>heterocedasticidad</b>), ' + f(r'\hat\beta') + ' sigue insesgado, pero esos errores estándar están mal. Los errores <b>robustos</b> (sándwich) lo corrigen.',
          'Con predictores muy correlacionados (<b>multicolinealidad</b>), la varianza de cada coeficiente se infla en el factor ' + f(r'\mathrm{VIF}_j=1/(1-R_j^2)') + '.'),
    formula('Modelo y estimador', r'y = X\beta + \varepsilon,\quad \mathbb E[\varepsilon\mid X]=0,\quad \mathrm{Var}(\varepsilon\mid X)=\sigma^2 I_n,\qquad \hat\beta=(X^\top X)^{-1}X^\top y')
    + deriv('Insesgadez y varianza de β̂', '<p>Reemplazando ' + f(r'y=X\beta+\varepsilon') + ':</p>'
        + F(r'\hat\beta = (X^\top X)^{-1}X^\top(X\beta+\varepsilon) = \beta + (X^\top X)^{-1}X^\top\varepsilon.')
        + '<p>Como ' + f(r'\mathbb E[\varepsilon\mid X]=0') + ', ' + f(r'\mathbb E[\hat\beta\mid X]=\beta') + '. Con ' + f(r'A=(X^\top X)^{-1}X^\top') + ':</p>'
        + F(r'\mathrm{Var}(\hat\beta\mid X) = A\,\mathrm{Var}(\varepsilon\mid X)\,A^\top = (X^\top X)^{-1}X^\top\,\Omega\,X(X^\top X)^{-1}.')
        + '<p>Con ' + f(r'\Omega=\sigma^2I') + ' se simplifica a ' + f(r'\sigma^2(X^\top X)^{-1}') + '. Se estima ' + f(r'\sigma^2') + ' con ' + f(r'\hat\sigma^2 = \frac{\sum e_i^2}{n-p}') + ', que es insesgado porque ' + f(r'\mathbb E[e^\top e] = \sigma^2\,\mathrm{tr}(I-H) = \sigma^2(n-p)') + ', con ' + f(r'H=X(X^\top X)^{-1}X^\top') + ' de traza ' + f('p') + '.</p>')
    + formula('Prueba t de un coeficiente', r't_j = \frac{\hat\beta_j - \beta_j^0}{\mathrm{ee}(\hat\beta_j)}\ \sim\ t_{n-p}\quad\text{(errores normales)},\qquad \mathrm{ee}(\hat\beta_j)=\sqrt{\hat\sigma^2\,[(X^\top X)^{-1}]_{jj}}',
              'El teorema de Gauss–Markov dice además que, con errores homocedásticos y no correlacionados, MCO tiene la menor varianza entre los estimadores lineales insesgados.')
    + formula('Errores estándar robustos a heterocedasticidad (White, 1980)', r'\widehat{\mathrm{Var}}_{\mathrm{HC0}}(\hat\beta) = (X^\top X)^{-1}\Big(\sum_i e_i^2\,x_ix_i^\top\Big)(X^\top X)^{-1},\qquad \mathrm{HC1} = \frac{n}{n-p}\,\mathrm{HC0}',
              'Es el sándwich de la derivación con ' + f(r'\Omega') + ' estimada por ' + f(r'\mathrm{diag}(e_i^2)') + '. Si los datos vienen en grupos (estudiantes de un mismo colegio), se usan errores por conglomerado, que suman ' + f(r'x_ie_i') + ' dentro de cada grupo.')
    + deriv('Varianza de un coeficiente y el VIF', '<p>Por el teorema de Frisch–Waugh–Lovell, ' + f(r'\hat\beta_j') + ' es la pendiente de ' + f('y') + ' sobre el residuo ' + f(r'\tilde x_j') + ' de regresionar ' + f(r'x_j') + ' en las demás columnas. Entonces</p>'
        + F(r'\mathrm{Var}(\hat\beta_j) = \frac{\sigma^2}{\sum_i\tilde x_{ij}^2} = \frac{\sigma^2}{\mathrm{SCT}_j\,(1-R_j^2)} = \frac{\sigma^2}{\mathrm{SCT}_j}\cdot\mathrm{VIF}_j,')
        + '<p>con ' + f(r'\mathrm{SCT}_j=\sum(x_{ij}-\bar x_j)^2') + ' y ' + f(r'R_j^2') + ' el ' + f('R^2') + ' de esa regresión auxiliar: ' + f(r'\sum\tilde x_{ij}^2 = (1-R_j^2)\mathrm{SCT}_j') + '. Un VIF de 10 significa que el error estándar es ' + f(r'\sqrt{10}\approx3{,}2') + ' veces el que tendría sin correlación con los demás.</p>')
    + ojo('La multicolinealidad no sesga nada ni empeora las predicciones: solo hace imprecisos los coeficientes individuales. No se "arregla" borrando variables a ciegas, porque si la variable que borras es un confusor, introduces sesgo (ver <a href="../causal/#dags">confusores y DAGs</a>).'),
    demo("import statsmodels.formula.api as smf\ndf = pd.read_csv('estudiantes.csv').dropna(subset=['paes_mat', 'horas_estudio'])\nm = smf.ols('paes_mat ~ nem + horas_estudio + preu', data=df)\nprint(pd.DataFrame({'clásico': m.fit().bse, 'HC1': m.fit(cov_type='HC1').bse}).round(4))",
         'statsmodels entrega los mismos errores estándar que calcularás a mano.', pkgs='statsmodels'),
    Ej('<p>Ajusta ' + c('paes_mat ~ 1 + nem + horas_estudio + preu') + ' a mano: ' + f(r'\hat\beta') + ', ' + f(r'\hat\sigma^2=\sum e^2/(n-p)') + ' y los errores estándar clásicos. Guarda el arreglo de los 4 errores estándar.</p>',
       REG + "XtX_inv = np.linalg.inv(X.T @ X)\nbeta = XtX_inv @ X.T @ y\ne = y - X @ beta\nsigma2 = ...\nresultado = ...",
       REG + "XtX_inv = np.linalg.inv(X.T @ X)\nbeta = XtX_inv @ X.T @ y\ne = y - X @ beta\nsigma2 = e @ e / (n - p)\nresultado = np.sqrt(sigma2 * np.diag(XtX_inv))",
       'ee = √(σ̂² · diagonal de (XᵀX)⁻¹).', orden=True),
    Ej('<p>Ahora los errores estándar robustos HC1 para el mismo modelo, con la fórmula del sándwich. Guarda el arreglo de 4.</p>',
       REG + "XtX_inv = np.linalg.inv(X.T @ X)\nbeta = XtX_inv @ X.T @ y\ne = y - X @ beta\ncarne = ...      # suma de e_i² x_i x_iᵀ\nV = ...\nresultado = np.sqrt(np.diag(V))",
       REG + "XtX_inv = np.linalg.inv(X.T @ X)\nbeta = XtX_inv @ X.T @ y\ne = y - X @ beta\ncarne = (X * e[:, None] ** 2).T @ X\nV = n / (n - p) * XtX_inv @ carne @ XtX_inv\nresultado = np.sqrt(np.diag(V))",
       'carne = (X * e[:, None]**2).T @ X; V = n/(n − p) · (XᵀX)⁻¹ carne (XᵀX)⁻¹.', orden=True),
    '<p>En estos datos los errores robustos casi no difieren de los clásicos (menos de 3 %): no hay señales fuertes de heterocedasticidad. Cuando sí la hay, la diferencia puede ser grande, y la recomendación práctica es reportar siempre los robustos.</p>',
    Ej('<p>Calcula el VIF de ' + c('nem') + ', ' + c('paes_lec') + ', ' + c('horas_estudio') + ' y ' + c('asistencia') + ' (en ese orden): para cada una, regresiona contra las otras tres con intercepto y usa ' + f(r'1/(1-R_j^2)') + '. Guarda el arreglo.</p>',
       EST + "d = df.dropna(subset=['horas_estudio'])\ncols = ['nem', 'paes_lec', 'horas_estudio', 'asistencia']\nvif = []\nfor j in cols:\n    xj = d[j].to_numpy(float)\n    Z = np.column_stack([np.ones(len(d)), d[[k for k in cols if k != j]].to_numpy(float)])\n    res = xj - Z @ np.linalg.lstsq(Z, xj, rcond=None)[0]\n    r2 = ...\n    vif.append(...)\nresultado = np.array(vif)",
       EST + "d = df.dropna(subset=['horas_estudio'])\ncols = ['nem', 'paes_lec', 'horas_estudio', 'asistencia']\nvif = []\nfor j in cols:\n    xj = d[j].to_numpy(float)\n    Z = np.column_stack([np.ones(len(d)), d[[k for k in cols if k != j]].to_numpy(float)])\n    res = xj - Z @ np.linalg.lstsq(Z, xj, rcond=None)[0]\n    r2 = 1 - (res ** 2).sum() / ((xj - xj.mean()) ** 2).sum()\n    vif.append(1 / (1 - r2))\nresultado = np.array(vif)",
       'R² = 1 − Σres² / Σ(x − media)².', orden=True),
    '<p>Todos los VIF están cerca de 1,2–1,3: estas variables están algo correlacionadas, pero lejos de los valores (sobre 5 o 10) que suelen preocupar.</p>',
    propuestos([
        ('Suponga ' + f(r'\mathrm{Var}(\varepsilon_i)=\sigma^2x_i^2') + ' en una regresión simple sin intercepto ' + f(r'y_i=\beta x_i+\varepsilon_i') + '. Calcula ' + f(r'\mathrm{Var}(\hat\beta)') + ' de MCO y compárala con la fórmula clásica ' + f(r'\sigma^2/\sum x_i^2') + '.',
         f(r'\hat\beta = \sum x_iy_i/\sum x_i^2') + ', así que ' + f(r'\mathrm{Var}(\hat\beta) = \frac{\sum x_i^2\cdot\sigma^2x_i^2}{(\sum x_i^2)^2} = \sigma^2\frac{\sum x_i^4}{(\sum x_i^2)^2}') + '. Difiere de la clásica salvo que todos los ' + f(r'x_i^2') + ' sean iguales: la fórmula clásica se equivoca, pero ' + f(r'\hat\beta') + ' sigue insesgado.'),
        ('Muestra que ' + f(r'\mathrm{tr}(I-H)=n-p') + ' y explica por qué eso hace insesgado a ' + f(r'\hat\sigma^2') + '.',
         f(r'\mathrm{tr}(H)=\mathrm{tr}(X(X^\top X)^{-1}X^\top)=\mathrm{tr}((X^\top X)^{-1}X^\top X)=\mathrm{tr}(I_p)=p') + '. Con ' + f(r'e=(I-H)\varepsilon') + ' y ' + f('I-H') + ' simétrica e idempotente, ' + f(r'\mathbb E[e^\top e]=\mathbb E[\varepsilon^\top(I-H)\varepsilon]=\sigma^2\mathrm{tr}(I-H)=\sigma^2(n-p)') + '.'),
        ('Dos predictores tienen correlación 0,95. ¿Cuánto vale el VIF de cada uno (sin otras variables)? ¿Cuánto más ancho es su intervalo?',
         'Con dos predictores, ' + f(r'R_j^2=r^2=0{,}9025') + ' y ' + f(r'\mathrm{VIF}=1/0{,}0975\approx10{,}3') + '. El error estándar se multiplica por ' + f(r'\sqrt{10{,}3}\approx3{,}2') + ': el intervalo es unas 3,2 veces más ancho.'),
    ]),
    check([
        ('¿Qué supuesto se necesita para que β̂ sea insesgado?', 'E[ε | X] = 0 (exogeneidad); la homocedasticidad no hace falta para eso.'),
        ('¿Qué corrigen los errores robustos HC?', 'Los errores estándar cuando la varianza del error cambia entre observaciones.'),
        ('¿La multicolinealidad sesga los coeficientes?', 'No: solo aumenta su varianza.'),
    ]),
])

# ============================================================ 7 ANOVA
e7 = Lec('anova', 'ANOVA: comparar varias medias y su relación con la regresión', 'Descomposición de la suma de cuadrados, la prueba F, su equivalencia con regresión y ANOVA de dos factores', 'Intermedio', [
    ideas('El análisis de varianza pregunta si ' + f('k') + ' grupos tienen la misma media, con una sola prueba en vez de ' + f(r'\binom k2') + ' pruebas t.',
          'La variación total se separa en variación <b>entre</b> grupos y <b>dentro</b> de los grupos; la prueba F compara ambas.',
          'ANOVA es una regresión con variables dummy: la F del ANOVA es la F global de esa regresión, y ' + f(r'\eta^2') + ' es su ' + f('R^2') + '.'),
    formula('Descomposición de la suma de cuadrados', r'\underbrace{\sum_{g}\sum_{i\in g}(y_{gi}-\bar y)^2}_{\mathrm{SCT}} = \underbrace{\sum_g n_g(\bar y_g-\bar y)^2}_{\mathrm{SCE}\ \text{(entre)}} + \underbrace{\sum_g\sum_{i\in g}(y_{gi}-\bar y_g)^2}_{\mathrm{SCD}\ \text{(dentro)}}')
    + deriv('Derivación', '<p>Escribe ' + f(r'y_{gi}-\bar y = (y_{gi}-\bar y_g) + (\bar y_g-\bar y)') + ' y eleva al cuadrado. El término cruzado es</p>'
        + F(r'2\sum_g(\bar y_g-\bar y)\sum_{i\in g}(y_{gi}-\bar y_g) = 0,')
        + '<p>porque dentro de cada grupo las desviaciones respecto de su propia media suman cero.</p>')
    + formula('La prueba F', r'F = \frac{\mathrm{SCE}/(k-1)}{\mathrm{SCD}/(n-k)}\ \sim\ F_{k-1,\,n-k}\ \text{ bajo } H_0:\mu_1=\dots=\mu_k',
              'Supuestos: independencia, normalidad dentro de cada grupo y varianzas iguales. El denominador estima ' + f(r'\sigma^2') + ' siempre; el numerador solo si ' + f(r'H_0') + ' es cierta (si no, lo sobreestima).')
    + '<h3>ANOVA es una regresión</h3><p>Con ' + f('k-1') + ' dummies (una categoría de referencia), los valores ajustados de la regresión son las medias de cada grupo. Entonces ' + f(r'\mathrm{SCR}=\mathrm{SCD}') + ', ' + f(r'R^2 = \mathrm{SCE}/\mathrm{SCT}') + ' (que en ANOVA se llama ' + f(r'\eta^2') + ') y</p>'
    + F(r'F = \frac{R^2/(k-1)}{(1-R^2)/(n-k)}.')
    + '<p>Con ' + f('k=2') + ', ' + f('F=t^2') + ' de la prueba t con varianza común. Con dos factores (por ejemplo dependencia y sexo) se agregan sus dummies y las interacciones; la tabla de ANOVA compara modelos anidados, y con diseños desbalanceados importa el orden (sumas de cuadrados tipo I, II o III).</p>'
    + receta('Después de un F significativo', ['Mira el tamaño del efecto (' + f(r'\eta^2') + ') y las medias con sus intervalos, no solo el valor p.', 'Compara pares con una corrección por comparaciones múltiples (Tukey o Holm).', 'Si las varianzas son muy distintas, usa la ANOVA de Welch; si hay atípicos fuertes, Kruskal–Wallis (lección de pruebas no paramétricas).'])
    + ojo('Un F significativo dice que <b>alguna</b> media difiere, no cuál. Y con 3.000 datos casi cualquier diferencia sale significativa: un ' + f(r'\eta^2') + ' de 0,01 significa que el grupo explica el 1 % de la variación.'),
    demo("from scipy import stats\ndf = pd.read_csv('estudiantes.csv').dropna(subset=['paes_mat'])\ngrupos = [g['paes_mat'].to_numpy() for _, g in df.groupby('dependencia')]\nprint(df.groupby('dependencia')['paes_mat'].agg(['count', 'mean', 'std']).round(1))\nprint('ANOVA:', stats.f_oneway(*grupos))\nprint('Kruskal–Wallis:', stats.kruskal(*grupos))",
         'Medias por grupo, la prueba F y su versión de rangos.', pkgs='scipy'),
    Ej('<p>ANOVA de una vía a mano: ¿difiere ' + c('paes_mat') + ' según ' + c('dependencia') + '? Calcula SCE, SCD, el estadístico F y su valor p. Guarda ' + c('[F, p]') + ' (compáralo con ' + c('stats.f_oneway') + ').</p>',
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat'])\ny, g = d['paes_mat'], d['dependencia']\nk, n = g.nunique(), len(y)\nmedias = y.groupby(g).transform('mean')\nsce = ...\nscd = ...\nF = ...\nresultado = [F, stats.f.sf(F, k - 1, n - k)]",
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat'])\ny, g = d['paes_mat'], d['dependencia']\nk, n = g.nunique(), len(y)\nmedias = y.groupby(g).transform('mean')\nsce = ((medias - y.mean()) ** 2).sum()\nscd = ((y - medias) ** 2).sum()\nF = (sce / (k - 1)) / (scd / (n - k))\nresultado = [F, stats.f.sf(F, k - 1, n - k)]",
       'Con transform(\'mean\') cada fila tiene la media de su grupo: SCE suma (media_grupo − media_total)² por fila.', orden=True, pkgs='scipy'),
    Ej('<p>Ahora como regresión: ' + c('paes_mat') + ' sobre las dummies de ' + c('dependencia') + ' (' + c('drop_first=True') + ') con intercepto. Calcula el ' + f('R^2') + ' y la F global con ' + f(r'\frac{R^2/(k-1)}{(1-R^2)/(n-k)}') + '. Guarda ' + c('[R2, F]') + ': la F debe coincidir con la del ejercicio anterior.</p>',
       EST + "d = df.dropna(subset=['paes_mat'])\ny = d['paes_mat'].to_numpy(float)\nX = pd.get_dummies(d['dependencia'], drop_first=True, dtype=float)\nX.insert(0, 'const', 1.0)\nX = X.to_numpy()\nn, k = len(y), X.shape[1]\npred = X @ np.linalg.lstsq(X, y, rcond=None)[0]\nR2 = ...\nF = ...\nresultado = [R2, F]",
       EST + "d = df.dropna(subset=['paes_mat'])\ny = d['paes_mat'].to_numpy(float)\nX = pd.get_dummies(d['dependencia'], drop_first=True, dtype=float)\nX.insert(0, 'const', 1.0)\nX = X.to_numpy()\nn, k = len(y), X.shape[1]\npred = X @ np.linalg.lstsq(X, y, rcond=None)[0]\nR2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()\nF = (R2 / (k - 1)) / ((1 - R2) / (n - k))\nresultado = [R2, F]",
       'k es el número de columnas de X (intercepto + 3 dummies = número de grupos).', orden=True),
    Ej('<p>ANOVA de dos factores con ' + c('statsmodels') + ': ajusta ' + c("paes_mat ~ C(dependencia) * C(sexo)") + ' y usa ' + c('anova_lm(modelo, typ=2)') + '. Guarda el valor p de la interacción.</p>',
       EST + "import statsmodels.formula.api as smf\nfrom statsmodels.stats.anova import anova_lm\nd = df.dropna(subset=['paes_mat'])\nmodelo = smf.ols('paes_mat ~ C(dependencia) * C(sexo)', data=d).fit()\ntabla = anova_lm(modelo, typ=2)\nprint(tabla)\nresultado = ...",
       EST + "import statsmodels.formula.api as smf\nfrom statsmodels.stats.anova import anova_lm\nd = df.dropna(subset=['paes_mat'])\nmodelo = smf.ols('paes_mat ~ C(dependencia) * C(sexo)', data=d).fit()\ntabla = anova_lm(modelo, typ=2)\nprint(tabla)\nresultado = tabla.loc['C(dependencia):C(sexo)', 'PR(>F)']",
       "La fila se llama 'C(dependencia):C(sexo)' y la columna 'PR(>F)'.", rt=0.01, pkgs='statsmodels'),
    propuestos([
        ('Tres grupos con datos {1, 2, 3}, {4, 5, 6} y {7, 8, 9}. Calcula SCE, SCD, F y ' + f(r'\eta^2') + '.',
         'Medias 2, 5, 8; media total 5. SCE ' + f(r'=3(9+0+9)=54') + '; SCD ' + f(r'=3\cdot2=6') + '; ' + f(r'F=\frac{54/2}{6/6}=27') + '; ' + f(r'\eta^2=54/60=0{,}9') + '.'),
        ('Demuestra que con dos grupos ' + f(r'F=t^2') + ', donde ' + f('t') + ' es la prueba t con varianza común.',
         'Con ' + f(r'\bar y=(n_1\bar y_1+n_2\bar y_2)/n') + ', ' + f(r'\mathrm{SCE}=\frac{n_1n_2}{n}(\bar y_1-\bar y_2)^2') + '. El denominador es ' + f(r's_p^2=\mathrm{SCD}/(n-2)') + '. Así ' + f(r'F=\frac{(\bar y_1-\bar y_2)^2}{s_p^2(1/n_1+1/n_2)}=t^2') + ', usando ' + f(r'\frac{n_1n_2}{n}=\big(\frac1{n_1}+\frac1{n_2}\big)^{-1}') + '.'),
        ('¿Por qué hacer las ' + f(r'\binom{5}{2}=10') + ' pruebas t entre 5 grupos al 5 % no es lo mismo que una ANOVA al 5 %?',
         'Con 10 pruebas la probabilidad de al menos un falso positivo bajo ' + f(r'H_0') + ' es mucho mayor que 5 % (hasta ' + f(r'1-0{,}95^{10}\approx40\,\%') + ' si fueran independientes). La ANOVA controla el error de la pregunta global con una sola prueba.'),
    ]),
    check([
        ('¿Qué compara la prueba F?', 'La variación entre grupos con la variación dentro de los grupos, cada una dividida por sus grados de libertad.'),
        ('¿Qué es η² en términos de regresión?', 'El R² de la regresión del resultado sobre las dummies de grupo.'),
        ('¿Qué hacer si la ANOVA rechaza?', 'Mirar tamaños de efecto y comparar pares con corrección por comparaciones múltiples.'),
    ]),
])

# ============================================================ 8 No paramétricas y permutación
AB = "ab = pd.read_csv('ab_boton.csv')\ncomp = ab[ab['gasto'] > 0]\nxt = comp.loc[comp['grupo'] == 'tratamiento', 'gasto'].to_numpy()\nxc = comp.loc[comp['grupo'] == 'control', 'gasto'].to_numpy()\n"
e8 = Lec('noparametricas', 'Pruebas no paramétricas y de permutación', 'Rangos, Mann–Whitney y su relación con el AUC, Wilcoxon de signos y pruebas de permutación exactas', 'Intermedio', [
    ideas('Las pruebas de <b>rangos</b> reemplazan los datos por sus puestos: no suponen normalidad y casi no las mueven los valores extremos.',
          'El estadístico de Mann–Whitney dividido por ' + f(r'n_1n_2') + ' estima ' + f(r'P(X>Y)') + ': es el mismo número que el AUC de un clasificador.',
          'Una <b>prueba de permutación</b> es exacta con cualquier estadístico si, bajo la nula, las etiquetas de grupo son intercambiables.'),
    formula('Mann–Whitney (Wilcoxon de suma de rangos)', r'U_1 = R_1 - \frac{n_1(n_1+1)}{2} = \#\{(i,j): x_i>y_j\} + \tfrac12\#\{(i,j): x_i=y_j\},\qquad \frac{U_1}{n_1n_2}\approx P(X>Y)+\tfrac12P(X=Y)',
            f('R_1') + ' es la suma de los rangos del grupo 1 cuando se ordenan los dos grupos juntos.')
    + deriv('Media y varianza de U bajo la nula', '<p>Bajo ' + f(r'H_0') + ' (las dos distribuciones son iguales), cada uno de los ' + f(r'\binom{n}{n_1}') + ' repartos de rangos es igualmente probable. Cada par ' + f('(i,j)') + ' cumple ' + f(r'x_i>y_j') + ' con probabilidad 1/2 (sin empates), así que</p>'
        + F(r'\mathbb E[U_1] = \frac{n_1n_2}{2}.')
        + '<p>La suma de rangos ' + f('R_1') + ' es la suma de una muestra sin reemplazo de tamaño ' + f('n_1') + ' de ' + f(r'\{1,\dots,n\}') + ', cuya varianza poblacional es ' + f(r'(n^2-1)/12') + '. Con la corrección por población finita:</p>'
        + F(r'\mathrm{Var}(U_1)=\mathrm{Var}(R_1) = n_1\frac{n^2-1}{12}\cdot\frac{n-n_1}{n-1} = \frac{n_1n_2(n+1)}{12}.')
        + '<p>Con muestras medianas, ' + f(r'z=(U_1-n_1n_2/2)/\sqrt{\mathrm{Var}(U_1)}') + ' es aproximadamente normal (con empates se corrige la varianza).</p>')
    + '<h3>Datos pareados: Wilcoxon de signos y rangos</h3><p>Para diferencias ' + f(r'd_i') + ' (por ejemplo, dos pruebas de la misma persona), se ordenan los ' + f(r'|d_i|') + ', se suman los rangos de las diferencias positivas (' + f('W^+') + ') y bajo la nula de simetría en torno a cero ' + f(r'\mathbb E[W^+]=\frac{n(n+1)}{4}') + ' y ' + f(r'\mathrm{Var}(W^+)=\frac{n(n+1)(2n+1)}{24}') + ': cada rango ' + f('k') + ' entra con probabilidad 1/2.</p>'
    + receta('Prueba de permutación para dos grupos', ['Elige un estadístico ' + f('T') + ' (diferencia de medias, de medianas, de lo que quieras) y calcúlalo con las etiquetas reales: ' + f(r'T_{\text{obs}}') + '.',
        'Revuelve las etiquetas de grupo al azar ' + f('B') + ' veces y recalcula ' + f('T') + ' cada vez.', 'Valor p ' + f(r'= \frac{1+\#\{|T_b|\ge|T_{\text{obs}}|\}}{1+B}') + '. El "+1" (cuenta el reparto observado) evita valores p iguales a cero y hace la prueba válida (Phipson y Smyth, 2010).'])
    + '<p>La justificación es la <b>intercambiabilidad</b>: si la nula dice que las dos distribuciones son iguales, cualquier reparto de etiquetas era igual de probable, y la distribución de ' + f('T') + ' sobre todos los repartos es su distribución exacta bajo ' + f(r'H_0') + '. Es la misma idea que la prueba de aleatorización de Fisher en <a href="../causal/#aleatorizacion">inferencia causal</a>.</p>'
    + ojo('Mann–Whitney no prueba igualdad de <b>medianas</b> en general: prueba si ' + f(r'P(X>Y)=1/2') + '. Dos distribuciones con igual mediana y distinta forma pueden dar un valor p chico. Y una prueba de permutación no es válida si los grupos tienen distinta varianza y la nula es solo "igual media": la intercambiabilidad exige distribuciones iguales.'),
    demo("from scipy import stats\nab = pd.read_csv('ab_boton.csv')\ncomp = ab[ab['gasto'] > 0]\nt, c = [comp.loc[comp['grupo'] == g, 'gasto'] for g in ('tratamiento', 'control')]\nprint('Welch:        p =', round(stats.ttest_ind(t, c, equal_var=False).pvalue, 4))\nprint('Mann–Whitney: p =', round(stats.mannwhitneyu(t, c).pvalue, 4))",
         'Con un gasto muy asimétrico, la prueba de medias y la de rangos responden preguntas distintas.', pkgs='scipy'),
    Ej('<p>Entre quienes compraron en ' + c('ab_boton.csv') + ', calcula ' + f('U') + ' de Mann–Whitney del gasto del grupo tratamiento con los rangos conjuntos (' + c('stats.rankdata') + ', que promedia empates) y la probabilidad estimada ' + f(r'U/(n_1n_2)') + '. Guarda ' + c('[U, U / (n1 * n2)]') + ' (compáralo con ' + c('stats.mannwhitneyu(xt, xc)') + ').</p>',
       "from scipy import stats\n" + AB + "n1, n2 = len(xt), len(xc)\nrangos = stats.rankdata(np.concatenate([xt, xc]))\nR1 = ...\nU = ...\nresultado = [U, U / (n1 * n2)]",
       "from scipy import stats\n" + AB + "n1, n2 = len(xt), len(xc)\nrangos = stats.rankdata(np.concatenate([xt, xc]))\nR1 = rangos[:n1].sum()\nU = R1 - n1 * (n1 + 1) / 2\nresultado = [U, U / (n1 * n2)]",
       'Los primeros n1 rangos son los del tratamiento; U = R1 − n1(n1 + 1)/2.', orden=True, pkgs='scipy'),
    Ej('<p>Prueba de permutación para la <b>diferencia de medianas</b> del gasto entre compradores (tratamiento − control), con ' + c('rng = np.random.default_rng(6)') + ' y 2.000 permutaciones de ' + c('np.concatenate([xt, xc])') + '. Guarda ' + c('[diferencia_observada, valor_p]') + ' con el "+1".</p>',
       AB + "rng = np.random.default_rng(6)\ntodo = np.concatenate([xt, xc])\nn1 = len(xt)\nobs = np.median(xt) - np.median(xc)\nB = 2000\nperm = np.empty(B)\nfor b in range(B):\n    z = rng.permutation(todo)\n    perm[b] = ...\np = ...\nresultado = [obs, p]",
       AB + "rng = np.random.default_rng(6)\ntodo = np.concatenate([xt, xc])\nn1 = len(xt)\nobs = np.median(xt) - np.median(xc)\nB = 2000\nperm = np.empty(B)\nfor b in range(B):\n    z = rng.permutation(todo)\n    perm[b] = np.median(z[:n1]) - np.median(z[n1:])\np = (1 + (np.abs(perm) >= abs(obs)).sum()) / (1 + B)\nresultado = [obs, p]",
       'perm[b] = mediana(z[:n1]) − mediana(z[n1:]); p = (1 + #{|perm| ≥ |obs|}) / (1 + B).', orden=True, rt=0.02),
    Ej('<p>Wilcoxon de signos y rangos para ' + c('paes_mat − paes_lec') + ' en los primeros 40 estudiantes sin faltantes en ' + c('paes_mat') + ' (descarta diferencias iguales a cero). Calcula ' + f('W^+') + ' y el estadístico ' + f('z') + ' con la media y varianza de arriba (sin corrección por empates). Guarda ' + c('[W_mas, z]') + '.</p>',
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat']).head(40)\ndif = (d['paes_mat'] - d['paes_lec']).to_numpy(float)\ndif = dif[dif != 0]\nn = len(dif)\nr = stats.rankdata(np.abs(dif))\nW_mas = ...\nz = ...\nresultado = [W_mas, z]",
       EST + "from scipy import stats\nd = df.dropna(subset=['paes_mat']).head(40)\ndif = (d['paes_mat'] - d['paes_lec']).to_numpy(float)\ndif = dif[dif != 0]\nn = len(dif)\nr = stats.rankdata(np.abs(dif))\nW_mas = r[dif > 0].sum()\nz = (W_mas - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)\nresultado = [W_mas, z]",
       'W⁺ suma los rangos de |d| donde d > 0.', orden=True, pkgs='scipy'),
    propuestos([
        ('Grupo A = {3, 7, 9}, grupo B = {1, 4, 5}. Calcula ' + f('U_A') + ', el valor p exacto unilateral de la prueba de permutación con el estadístico ' + f('U_A') + ' y compáralo con el de la aproximación normal.',
         'Pares con ' + f('a>b') + ': 3>1; 7>1, 4, 5; 9>1, 4, 5, así que ' + f('U_A=7') + '. Con los seis valores ordenados, A tiene los rangos 2, 5 y 6 (' + f('R_A=13') + ') y ' + f('U=R-6') + '. '
         'Bajo la nula los ' + f(r'\binom63=20') + ' repartos de rangos son igual de probables, y ' + f(r'U\ge7\iff R\ge13') + ' ocurre en {4,5,6}, {3,5,6}, {2,5,6} y {3,4,6}: ' + f('p=4/20=0{,}20') + '. '
         'Normal: ' + f(r'z=(7-4{,}5)/\sqrt{9\cdot7/12}\approx1{,}09') + ', ' + f(r'p\approx0{,}14') + '. Con muestras tan chicas, usa la exacta.'),
        ('Muestra que ' + f(r'U_1+U_2=n_1n_2') + ' y que ' + f(r'U_1/(n_1n_2)') + ' es el AUC de usar el valor como puntaje para separar el grupo 1 del grupo 2.',
         'Cada uno de los ' + f(r'n_1n_2') + ' pares aporta 1 a ' + f('U_1') + ' o a ' + f('U_2') + ' (½ a cada uno si hay empate). El AUC es la probabilidad de que un elemento positivo al azar tenga mayor puntaje que uno negativo al azar, con empates a ½: exactamente la fracción de pares que cuenta ' + f('U_1') + '.'),
        ('¿Por qué una prueba de permutación con 2.000 repeticiones no puede dar un valor p menor que 1/2.001? ¿Cuántas necesitas para poder reportar ' + f(r'p<0{,}001') + ' con alguna seguridad?',
         'Con el "+1", el mínimo es ' + f(r'1/(1+B)') + '. Para que ' + f(r'p<0{,}001') + ' sea posible y estable, ' + f('B') + ' debe ser bastante mayor que 1.000: con ' + f('B=10.000') + ' el mínimo es 0,0001 y el error de Monte Carlo cerca de 0,001 es ' + f(r'\sqrt{0{,}001\cdot0{,}999/10^4}\approx0{,}0003') + '.'),
    ]),
    check([
        ('¿Qué estima U/(n₁n₂)?', 'La probabilidad de que un valor del grupo 1 supere a uno del grupo 2 (el AUC).'),
        ('¿Qué supuesto hace válida una prueba de permutación?', 'Que bajo la nula las etiquetas de grupo sean intercambiables.'),
        ('¿Para qué sirve el "+1" en el valor p de permutación?', 'Para contar el reparto observado: la prueba queda válida y nunca da p = 0.'),
    ]),
])

# ============================================================ 9 Bayesiana
e9 = Lec('bayes', 'Estadística bayesiana: priors, posteriores y credibilidad', 'Conjugadas beta-binomial y normal-normal derivadas, intervalos de credibilidad, predictiva y comparación con la frecuentista', 'Avanzado', [
    ideas('En la mirada bayesiana el parámetro es incierto y se describe con una distribución: el <b>prior</b> resume lo que se sabe antes, la verosimilitud actualiza, y la <b>posterior</b> es lo que se sabe después.',
          'Con priors <b>conjugados</b> la posterior es de la misma familia y se actualiza sumando conteos (beta-binomial) o precisiones (normal-normal).',
          'Un intervalo de credibilidad del 95 % sí se lee como "el parámetro está ahí con 95 % de probabilidad", dado el modelo y el prior.'),
    formula('Regla de Bayes para parámetros', r'p(\theta\mid x) = \frac{p(x\mid\theta)\,p(\theta)}{\int p(x\mid\theta^{\prime})p(\theta^{\prime})\,d\theta^{\prime}}\ \propto\ \underbrace{p(x\mid\theta)}_{\text{verosimilitud}}\ \underbrace{p(\theta)}_{\text{prior}}')
    + deriv('Beta-binomial', '<p>Prior ' + f(r'p\sim\mathrm{Beta}(a,b)') + ', con densidad ' + f(r'\propto p^{a-1}(1-p)^{b-1}') + '; datos: ' + f('x') + ' éxitos en ' + f('n') + ' intentos, verosimilitud ' + f(r'\propto p^x(1-p)^{n-x}') + '. Multiplicando:</p>'
        + F(r'p(p\mid x)\propto p^{a+x-1}(1-p)^{b+n-x-1}\ \Rightarrow\ p\mid x\sim\mathrm{Beta}(a+x,\ b+n-x).')
        + '<p>La media posterior es un promedio ponderado entre la media del prior y la proporción observada:</p>'
        + F(r'\mathbb E[p\mid x] = \frac{a+x}{a+b+n} = \underbrace{\frac{a+b}{a+b+n}}_{\text{peso del prior}}\cdot\frac{a}{a+b} + \frac{n}{a+b+n}\cdot\frac{x}{n}.')
        + '<p>El prior vale como ' + f('a+b') + ' observaciones "previas". Con ' + f('n') + ' grande domina el dato.</p>')
    + deriv('Normal-normal (varianza conocida)', '<p>Prior ' + f(r'\mu\sim\mathcal N(\mu_0,\tau_0^2)') + ' y datos ' + f(r'x_i\mid\mu\sim\mathcal N(\mu,\sigma^2)') + ' con ' + f(r'\sigma') + ' conocida. El log de la posterior, salvo constantes, es</p>'
        + F(r'-\frac{(\mu-\mu_0)^2}{2\tau_0^2} - \frac{n(\bar x-\mu)^2}{2\sigma^2} = -\frac12\Big(\frac{1}{\tau_0^2}+\frac{n}{\sigma^2}\Big)\mu^2 + \Big(\frac{\mu_0}{\tau_0^2}+\frac{n\bar x}{\sigma^2}\Big)\mu + \text{cte},')
        + '<p>(usando ' + f(r'\sum(x_i-\mu)^2=\sum(x_i-\bar x)^2+n(\bar x-\mu)^2') + '). Es una cuadrática en ' + f(r'\mu') + ': completando el cuadrado, la posterior es normal con</p>'
        + F(r'\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2}+\frac{n}{\sigma^2},\qquad \mu_n = \tau_n^2\Big(\frac{\mu_0}{\tau_0^2}+\frac{n\bar x}{\sigma^2}\Big).')
        + '<p>Las <b>precisiones</b> (inversos de varianzas) se suman, y la media posterior pondera cada fuente por su precisión. La media "se encoge" hacia ' + f(r'\mu_0') + ' tanto más cuanto menos datos hay: es la base de los modelos jerárquicos.</p>')
    + '<h3>Intervalos de credibilidad y predictiva</h3><p>Un intervalo de credibilidad del 95 % de colas iguales usa los cuantiles 2,5 % y 97,5 % de la posterior; el de máxima densidad (HPD) es el más corto con esa probabilidad. '
      'La <b>predictiva posterior</b> responde qué esperar de datos nuevos integrando la incertidumbre del parámetro: ' + f(r'p(\tilde x\mid x)=\int p(\tilde x\mid\theta)p(\theta\mid x)\,d\theta') + '. Con muestras de la posterior se calcula cualquier cosa, por ejemplo ' + f(r'P(p_t>p_c\mid\text{datos})') + ' en un A/B.</p>'
    + tabla(['', 'frecuentista', 'bayesiano'], [['el parámetro', 'fijo y desconocido', 'variable aleatoria'], ['intervalo del 95 %', 'el procedimiento cubre el valor el 95 % de las veces', '95 % de probabilidad posterior de contener el valor'],
                                               ['lo que se reporta', 'estimador, ee, valor p', 'posterior completa, probabilidades de hipótesis'], ['muestras grandes', 'EMV ≈ normal', 'posterior ≈ normal centrada en el EMV (Bernstein–von Mises)']])
    + ojo('El prior importa con pocos datos, y ahí hay que justificarlo y probar sensibilidad (¿cambia la conclusión con otro prior razonable?). Un prior "plano" no es siempre neutral: plano en ' + f('p') + ' no es plano en ' + f(r'\log\frac{p}{1-p}') + '. El prior de Jeffreys, ' + f(r'\mathrm{Beta}(\tfrac12,\tfrac12)') + ' para una proporción, es invariante a reparametrizaciones.'),
    demo("from scipy import stats\nfor n, x in [(10, 1), (100, 7), (1000, 73), (4019, 292)]:\n    a, b = 1 + x, 1 + n - x\n    print(f'n = {n:5d}: media {a / (a + b):.4f}, intervalo 95 % [{stats.beta.ppf(0.025, a, b):.4f}, {stats.beta.ppf(0.975, a, b):.4f}]')",
         'La posterior de una tasa de conversión se angosta a medida que llegan datos.', pkgs='scipy'),
    Ej('<p>Con prior ' + f(r'\mathrm{Beta}(1,1)') + ' (uniforme), calcula la posterior de la tasa de conversión del grupo tratamiento de ' + c('ab_boton.csv') + ': sus parámetros, su media y el intervalo de credibilidad del 95 % de colas iguales (' + c('stats.beta.ppf') + '). Guarda ' + c('[a_post, b_post, media, inferior, superior]') + '.</p>',
       "from scipy import stats\nab = pd.read_csv('ab_boton.csv')\nt = ab.loc[ab['grupo'] == 'tratamiento', 'convirtio']\nx, n = t.sum(), len(t)\na_post, b_post = ...\nmedia = ...\nresultado = [a_post, b_post, media, stats.beta.ppf(0.025, a_post, b_post), stats.beta.ppf(0.975, a_post, b_post)]",
       "from scipy import stats\nab = pd.read_csv('ab_boton.csv')\nt = ab.loc[ab['grupo'] == 'tratamiento', 'convirtio']\nx, n = t.sum(), len(t)\na_post, b_post = 1 + x, 1 + n - x\nmedia = a_post / (a_post + b_post)\nresultado = [a_post, b_post, media, stats.beta.ppf(0.025, a_post, b_post), stats.beta.ppf(0.975, a_post, b_post)]",
       'Beta(a + x, b + n − x); media a/(a + b).', orden=True, pkgs='scipy'),
    Ej('<p>¿Qué tan probable es que el botón nuevo convierta más? Con priors ' + f(r'\mathrm{Beta}(1,1)') + ' en ambos grupos, saca 200.000 muestras de cada posterior (' + c('rng = np.random.default_rng(7)') + ', primero tratamiento y luego control, con ' + c('rng.beta') + '). Guarda ' + c('[P(p_t > p_c), lift relativo medio p_t/p_c − 1]') + '.</p>',
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.groupby('grupo')['convirtio'].agg(['sum', 'count'])\nrng = np.random.default_rng(7)\npt = rng.beta(1 + g.loc['tratamiento', 'sum'], 1 + g.loc['tratamiento', 'count'] - g.loc['tratamiento', 'sum'], 200_000)\npc = ...\nresultado = ...",
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.groupby('grupo')['convirtio'].agg(['sum', 'count'])\nrng = np.random.default_rng(7)\npt = rng.beta(1 + g.loc['tratamiento', 'sum'], 1 + g.loc['tratamiento', 'count'] - g.loc['tratamiento', 'sum'], 200_000)\npc = rng.beta(1 + g.loc['control', 'sum'], 1 + g.loc['control', 'count'] - g.loc['control', 'sum'], 200_000)\nresultado = [(pt > pc).mean(), (pt / pc - 1).mean()]",
       'pc igual que pt con la fila control; luego (pt > pc).mean() y (pt/pc − 1).mean().', orden=True, rt=0.01),
    '<p>Una probabilidad posterior cercana a 0,97 de que el tratamiento sea mejor es más fácil de comunicar que "p = 0,06 bilateral", pero responde otra pregunta y depende del prior. Ojo con decidir mirando esta probabilidad todos los días: el problema de detener temprano también existe aquí.</p>',
    Ej('<p>Encogimiento: estima la media de ' + c('paes_lec') + ' en Punta Arenas (pocos estudiantes) con prior ' + f(r'\mu\sim\mathcal N(570,\,20^2)') + ' y ' + f(r'\sigma=96') + ' conocida. Guarda ' + c('[media_posterior, desv_posterior, media_muestral]') + '.</p>',
       EST + "x = df.loc[df['comuna'] == 'Punta Arenas', 'paes_lec'].to_numpy(float)\nmu0, tau0, sigma, n = 570, 20, 96, len(x)\nprec = ...\nmu_n = ...\nresultado = [mu_n, np.sqrt(1 / prec), x.mean()]",
       EST + "x = df.loc[df['comuna'] == 'Punta Arenas', 'paes_lec'].to_numpy(float)\nmu0, tau0, sigma, n = 570, 20, 96, len(x)\nprec = 1 / tau0**2 + n / sigma**2\nmu_n = (mu0 / tau0**2 + n * x.mean() / sigma**2) / prec\nresultado = [mu_n, np.sqrt(1 / prec), x.mean()]",
       'precisión = 1/τ₀² + n/σ²; media = (μ₀/τ₀² + n·x̄/σ²)/precisión.', orden=True),
    propuestos([
        ('Con prior ' + f(r'\mathrm{Beta}(2,8)') + ' observas 3 éxitos en 10 intentos. Da la posterior, su media y compárala con ' + f(r'\hat p') + ' y con la media del prior.',
         'Posterior ' + f(r'\mathrm{Beta}(5,15)') + ', media ' + f('5/20=0{,}25') + '. Está entre la media del prior (0,2) y ' + f(r'\hat p=0{,}3') + ', con peso ' + f('10/20') + ' en cada uno.'),
        ('Muestra que la predictiva posterior de un nuevo éxito en el modelo beta-binomial es ' + f(r'P(\tilde x=1\mid x)=\frac{a+x}{a+b+n}') + ' (la media posterior).',
         f(r'P(\tilde x=1\mid x)=\int p\cdot\mathrm{Beta}(p;a+x,b+n-x)\,dp = \mathbb E[p\mid x] = \frac{a+x}{a+b+n}') + '. Con ' + f('a=b=1') + ' es la regla de sucesión de Laplace: ' + f(r'\frac{x+1}{n+2}') + '.'),
        ('En el modelo normal-normal, ¿qué pasa con ' + f(r'\mu_n') + ' y ' + f(r'\tau_n') + ' cuando ' + f(r'\tau_0\to\infty') + '? ¿Y cuando ' + f(r'n\to\infty') + '? Relaciónalo con el intervalo frecuentista.',
         'Con ' + f(r'\tau_0\to\infty') + ' (prior muy vago): ' + f(r'\mu_n\to\bar x') + ' y ' + f(r'\tau_n^2\to\sigma^2/n') + ': el intervalo de credibilidad coincide numéricamente con el de confianza ' + f(r'\bar x\pm1{,}96\sigma/\sqrt n') + '. Con ' + f(r'n\to\infty') + ' pasa lo mismo para cualquier prior con ' + f(r'\tau_0>0') + ': los datos dominan.'),
    ]),
    check([
        ('¿Qué es un prior conjugado?', 'Uno que produce una posterior de la misma familia, con parámetros que se actualizan con fórmulas simples.'),
        ('¿Cómo se combinan prior y datos en el modelo normal-normal?', 'Se suman las precisiones y la media posterior es un promedio ponderado por precisión.'),
        ('¿Qué diferencia de lectura hay entre un intervalo de credibilidad y uno de confianza?', 'El de credibilidad da una probabilidad sobre el parámetro; el de confianza, sobre el procedimiento.'),
    ]),
])

# ============================================================ 10 Series de tiempo
AR = """rng = np.random.default_rng(8)
n, phi, c0 = 3000, 0.7, 3.0
x = np.empty(n)
x[0] = c0 / (1 - phi)
eps = rng.normal(0, 1, n)
for t in range(1, n):
    x[t] = c0 + phi * x[t - 1] + eps[t]
"""
e10 = Lec('series', 'Series de tiempo: estacionariedad, AR(1) y validación temporal', 'Autocorrelación, ACF y PACF, el AR(1) derivado, paseo aleatorio, pronóstico y cómo validar sin mirar el futuro', 'Avanzado', [
    ideas('En una serie de tiempo las observaciones no son independientes: lo de hoy se parece a lo de ayer. Casi toda la estadística de las lecciones anteriores supone lo contrario.',
          'Una serie es <b>(débilmente) estacionaria</b> si su media, su varianza y sus autocovarianzas no cambian con el tiempo. El AR(1) con ' + f(r'|\phi|<1') + ' lo es; el paseo aleatorio no.',
          'Para evaluar un pronóstico se entrena con el pasado y se prueba con el futuro, nunca al revés: <b>validación con origen móvil</b>.'),
    formula('Autocovarianza y autocorrelación', r'\gamma(k) = \mathrm{Cov}(X_t, X_{t-k}),\qquad \rho(k)=\frac{\gamma(k)}{\gamma(0)},\qquad \hat\rho(k) = \frac{\sum_{t=k+1}^n(x_t-\bar x)(x_{t-k}-\bar x)}{\sum_{t=1}^n(x_t-\bar x)^2}',
            'La ACF muestra ' + f(r'\hat\rho(k)') + ' para cada rezago. La PACF muestra la correlación entre ' + f('X_t') + ' y ' + f('X_{t-k}') + ' quitando el efecto de los rezagos intermedios (el último coeficiente de una regresión de ' + f('X_t') + ' sobre ' + f('X_{t-1},\\dots,X_{t-k}') + ').')
    + formula('Proceso autorregresivo de orden 1', r'X_t = c + \phi X_{t-1} + \varepsilon_t,\qquad \varepsilon_t\ \text{iid}\ (0,\sigma^2)')
    + deriv('Media, varianza y autocorrelación del AR(1) estacionario', '<p>Si el proceso es estacionario, ' + f(r'\mathbb E X_t=\mathbb E X_{t-1}=\mu') + ', así que ' + f(r'\mu=c+\phi\mu') + ' y ' + f(r'\mu=\frac{c}{1-\phi}') + '. Con ' + f(r'\varepsilon_t') + ' independiente del pasado:</p>'
        + F(r'\gamma(0) = \phi^2\gamma(0)+\sigma^2\ \Rightarrow\ \gamma(0)=\frac{\sigma^2}{1-\phi^2}\quad(\text{exige }|\phi|<1).')
        + '<p>Para ' + f(r'k\ge1') + ', multiplicando ' + f(r'X_t-\mu=\phi(X_{t-1}-\mu)+\varepsilon_t') + ' por ' + f(r'X_{t-k}-\mu') + ' y tomando esperanza: ' + f(r'\gamma(k)=\phi\gamma(k-1)') + ', luego</p>'
        + F(r'\rho(k)=\phi^k.')
        + '<p>La ACF decae geométricamente; la PACF es ' + f(r'\phi') + ' en el rezago 1 y cero después (lo que importa de ' + f('X_{t-2}') + ' ya está en ' + f('X_{t-1}') + '). Ese patrón sirve para reconocer un AR(1).</p>')
    + deriv('Pronóstico a h pasos y su incertidumbre', '<p>Iterando, ' + f(r'X_{t+h}-\mu = \phi^h(X_t-\mu)+\sum_{j=0}^{h-1}\phi^j\varepsilon_{t+h-j}') + '. Entonces</p>'
        + F(r'\hat X_{t+h\mid t} = \mu+\phi^h(X_t-\mu),\qquad \mathrm{Var}(X_{t+h}-\hat X_{t+h\mid t}) = \sigma^2\frac{1-\phi^{2h}}{1-\phi^2}.')
        + '<p>El pronóstico vuelve a la media y su varianza sube hacia la varianza de la serie: a largo plazo, lo mejor que se puede decir es "el promedio".</p>')
    + '<h3>Paseo aleatorio y regresión espuria</h3><p>Con ' + f(r'\phi=1') + ' y ' + f('c=0') + ', ' + f(r'X_t=X_0+\sum_{s\le t}\varepsilon_s') + ' tiene ' + f(r'\mathrm{Var}(X_t)=t\sigma^2') + ': no es estacionario. Se vuelve estacionario <b>diferenciando</b>: ' + f(r'\Delta X_t=\varepsilon_t') + '. '
      'Regresionar un paseo aleatorio sobre otro independiente da pendientes "significativas" la mayoría de las veces (Granger y Newbold, 1974): la prueba t supone independencia y aquí no la hay. Por eso se trabaja con series estacionarias (diferencias, tasas de cambio) o con modelos de cointegración.</p>'
    + receta('Validación con origen móvil', ['Elige un origen inicial (por ejemplo, el 70 % de la serie).', 'Ajusta el modelo solo con los datos hasta el origen y pronostica el siguiente valor (o los siguientes ' + f('h') + ').', 'Mueve el origen un paso, reajusta y repite hasta el final.', 'Compara el error con el de pronósticos simples: el último valor (ingenuo), el valor de hace una temporada (ingenuo estacional) o la media.'])
    + ojo('Una validación cruzada con <b>barajado</b> en una serie mezcla futuro en el entrenamiento y da errores optimistas. Lo mismo pasa con variables calculadas con datos de todo el período (una media móvil centrada, una normalización con la media total). Ver <a href="../proyecto/#fugas">fugas de información</a>.'),
    demo(AR + "def acf(x, k):\n    z = x - x.mean()\n    return (z[k:] * z[:len(z) - k]).sum() / (z * z).sum()\n"
         "print('rezago  ACF muestral  teórica')\nfor k in range(1, 6):\n    print(k, round(acf(x, k), 3), round(0.7 ** k, 3))",
         'La ACF muestral del AR(1) simulado sigue a φᵏ.'),
    Ej('<p>Para el AR(1) simulado (' + f(r'\phi=0{,}7') + ', ' + f('c=3') + ', ' + f(r'\sigma=1') + '), guarda ' + c('[media, varianza, rho_1, rho_2]') + ' muestrales (usa la fórmula de ' + f(r'\hat\rho(k)') + '). La teoría da 10; 1,96; 0,7 y 0,49.</p>',
       AR + "def acf(x, k):\n    z = x - x.mean()\n    return ...\nresultado = [x.mean(), x.var(), acf(x, 1), acf(x, 2)]",
       AR + "def acf(x, k):\n    z = x - x.mean()\n    return (z[k:] * z[:len(z) - k]).sum() / (z * z).sum()\nresultado = [x.mean(), x.var(), acf(x, 1), acf(x, 2)]",
       'Suma de z[k:]·z[:n − k] dividida por la suma de z².', orden=True, rt=0.05),
    Ej('<p>Estima el AR(1) por MCO (regresión de ' + f('x_t') + ' sobre ' + f('x_{t-1}') + ' con intercepto) y pronostica ' + f('h = 1, 3') + ' y 10 pasos desde el último dato con ' + f(r'\hat\mu+\hat\phi^h(x_n-\hat\mu)') + ', ' + f(r'\hat\mu=\hat c/(1-\hat\phi)') + '. Guarda ' + c('[phi, pron_1, pron_3, pron_10]') + '.</p>',
       AR + "Z = np.column_stack([np.ones(n - 1), x[:-1]])\nc_hat, phi_hat = np.linalg.lstsq(Z, x[1:], rcond=None)[0]\nmu_hat = ...\npron = [...]\nresultado = [phi_hat] + pron",
       AR + "Z = np.column_stack([np.ones(n - 1), x[:-1]])\nc_hat, phi_hat = np.linalg.lstsq(Z, x[1:], rcond=None)[0]\nmu_hat = c_hat / (1 - phi_hat)\npron = [mu_hat + phi_hat ** h * (x[-1] - mu_hat) for h in (1, 3, 10)]\nresultado = [phi_hat] + pron",
       'pron = [mu_hat + phi_hat**h * (x[-1] − mu_hat) for h in (1, 3, 10)].', orden=True),
    Ej('<p>Validación con origen móvil en los últimos 300 puntos: para cada ' + f('t') + ' desde ' + f('n-300') + ', ajusta el AR(1) con ' + c('x[:t]') + ' y pronostica ' + c('x[t]') + '. Compara su RMSE con el pronóstico ingenuo (' + c('x[t-1]') + ') y con la media de ' + c('x[:t]') + '. Guarda ' + c('[rmse_ar, rmse_ingenuo, rmse_media]') + '.</p>',
       AR + "err = {'ar': [], 'ingenuo': [], 'media': []}\nfor t in range(n - 300, n):\n    pasado = x[:t]\n    Z = np.column_stack([np.ones(t - 1), pasado[:-1]])\n    c_hat, phi_hat = np.linalg.lstsq(Z, pasado[1:], rcond=None)[0]\n    err['ar'].append(...)\n    err['ingenuo'].append(...)\n    err['media'].append(...)\nresultado = [np.sqrt(np.mean(np.square(err[k]))) for k in ('ar', 'ingenuo', 'media')]",
       AR + "err = {'ar': [], 'ingenuo': [], 'media': []}\nfor t in range(n - 300, n):\n    pasado = x[:t]\n    Z = np.column_stack([np.ones(t - 1), pasado[:-1]])\n    c_hat, phi_hat = np.linalg.lstsq(Z, pasado[1:], rcond=None)[0]\n    err['ar'].append(x[t] - (c_hat + phi_hat * pasado[-1]))\n    err['ingenuo'].append(x[t] - pasado[-1])\n    err['media'].append(x[t] - pasado.mean())\nresultado = [np.sqrt(np.mean(np.square(err[k]))) for k in ('ar', 'ingenuo', 'media')]",
       'El pronóstico del AR(1) para x[t] es c_hat + phi_hat · x[t − 1]; el error es real menos pronóstico.', orden=True),
    '<p>El AR(1) logra un RMSE cercano a ' + f(r'\sigma=1') + ' (el ruido que nadie puede predecir); el ingenuo queda cerca de ' + f(r'\sqrt{2(1-\phi)}\,\sqrt{\gamma(0)}\approx1{,}08') + ' y la media cerca de ' + f(r'\sqrt{\gamma(0)}=1{,}4') + '.</p>',
    propuestos([
        ('Para el AR(1) con ' + f(r'\phi=0{,}8') + ', ' + f(r'\sigma=2') + ', calcula ' + f(r'\gamma(0)') + ', ' + f(r'\rho(3)') + ' y la desviación del error de pronóstico a 1, 2 e infinitos pasos.',
         f(r'\gamma(0)=4/0{,}36\approx11{,}1') + '; ' + f(r'\rho(3)=0{,}512') + '. Error: ' + f('h=1') + ': ' + f(r'\sigma=2') + '; ' + f('h=2') + ': ' + f(r'2\sqrt{1+0{,}64}\approx2{,}56') + '; ' + f(r'h\to\infty') + ': ' + f(r'\sqrt{11{,}1}\approx3{,}33') + '.'),
        ('Demuestra que el error cuadrático medio del pronóstico ingenuo ' + f(r'\hat X_{t+1}=X_t') + ' en un AR(1) estacionario es ' + f(r'2\gamma(0)(1-\phi)') + '.',
         f(r'\mathbb E(X_{t+1}-X_t)^2 = \gamma(0)+\gamma(0)-2\gamma(1) = 2\gamma(0)(1-\phi)') + '. Con ' + f(r'\phi') + ' cercano a 1 el ingenuo es casi óptimo; con ' + f(r'\phi') + ' chico es peor que la media.'),
        ('Explica por qué una validación cruzada de 5 particiones con barajado sobreestima el desempeño de un modelo que usa ' + f('x_{t-1}') + ' para predecir ' + f('x_t') + ' en una serie con tendencia.',
         'Con barajado, para predecir un punto de 2023 el modelo se entrenó con puntos de 2024: aprende el nivel futuro de la tendencia. En producción solo tendrá el pasado, y el error será mayor. Además las observaciones vecinas están correlacionadas, así que prueba y entrenamiento no son independientes.'),
    ]),
    check([
        ('¿Qué condición hace estacionario a un AR(1)?', '|φ| < 1.'),
        ('¿Cómo se ve la ACF de un AR(1)?', 'Decae geométricamente como φᵏ; la PACF se corta después del rezago 1.'),
        ('¿Por qué no se baraja al validar un pronóstico?', 'Porque mezcla información del futuro en el entrenamiento y rompe la dependencia temporal.'),
    ]),
])

# ============================================================ 11 Bootstrap a fondo y jackknife
e11 = Lec('remuestreo', 'Remuestreo a fondo: por qué funciona el bootstrap, sus variantes y el jackknife', 'Principio de sustitución, error estándar y sesgo bootstrap, intervalos percentil y básico, jackknife y cuándo fallan', 'Avanzado', [
    ideas('El bootstrap reemplaza la distribución desconocida ' + f('F') + ' por la empírica ' + f(r'\hat F_n') + ' (cada dato con probabilidad ' + f('1/n') + ') y simula el muestreo desde ella.',
          'Sirve para errores estándar, sesgo e intervalos de estadísticos suaves (medias, correlaciones, razones, coeficientes). Falla con estadísticos extremos como el máximo.',
          'El <b>jackknife</b> deja fuera un dato a la vez: es determinista y da sesgo y varianza con ' + f('n') + ' recálculos.'),
    '<h3>El principio de sustitución</h3><p>Queremos la distribución de ' + f(r'\hat\theta-\theta') + ' cuando los datos vienen de ' + f('F') + '. No conocemos ' + f('F') + ', pero ' + f(r'\hat F_n\to F') + ' (teorema de Glivenko–Cantelli). El bootstrap aproxima</p>'
    + F(r'\underbrace{\hat\theta - \theta}_{\text{mundo real: datos de }F} \quad\approx\quad \underbrace{\hat\theta^* - \hat\theta}_{\text{mundo bootstrap: datos de }\hat F_n}')
    + '<p>En el mundo bootstrap todo se conoce (el "verdadero" es ' + f(r'\hat\theta') + ') y se puede simular cuantas veces se quiera. Para estadísticos que son funciones suaves de ' + f('F') + ', Bickel y Freedman (1981) y otros mostraron que la aproximación es asintóticamente correcta.</p>'
    + formula('Estimaciones bootstrap', r'\mathrm{ee}^* = \sqrt{\frac{1}{B-1}\sum_b\big(\hat\theta^*_b-\bar\theta^*\big)^2},\qquad \widehat{\mathrm{sesgo}}^* = \bar\theta^*-\hat\theta')
    + deriv('Intervalos percentil y básico', '<p>El <b>percentil</b> usa directamente ' + f(r'[q^*_{0{,}025},\ q^*_{0{,}975}]') + ' de los ' + f(r'\hat\theta^*_b') + '. El <b>básico</b> usa la aproximación de arriba: si ' + f(r'\hat\theta^*-\hat\theta') + ' se distribuye como ' + f(r'\hat\theta-\theta') + ', entonces</p>'
        + F(r'0{,}95\approx P\big(q^*_{0{,}025}-\hat\theta \le \hat\theta-\theta\le q^*_{0{,}975}-\hat\theta\big) = P\big(2\hat\theta-q^*_{0{,}975}\le\theta\le 2\hat\theta-q^*_{0{,}025}\big).')
        + '<p>El básico "refleja" los cuantiles alrededor de ' + f(r'\hat\theta') + '. Si la distribución bootstrap es simétrica, los dos coinciden; si es asimétrica, difieren. Hay versiones más precisas (bootstrap-t, BCa de Efron, 1987) que corrigen sesgo y asimetría.</p>')
    + formula('Jackknife (Quenouille, 1949; Tukey, 1958)', r'\hat\theta_{(i)} = \hat\theta\ \text{sin el dato } i,\quad \bar\theta_{(\cdot)}=\frac1n\sum_i\hat\theta_{(i)},\qquad \widehat{\mathrm{sesgo}}_{J}=(n-1)\big(\bar\theta_{(\cdot)}-\hat\theta\big),\qquad \widehat{\mathrm{Var}}_J = \frac{n-1}{n}\sum_i\big(\hat\theta_{(i)}-\bar\theta_{(\cdot)}\big)^2')
    + deriv('Por qué el factor n − 1: el jackknife de la media', '<p>Para ' + f(r'\hat\theta=\bar x') + ': ' + f(r'\hat\theta_{(i)} = \frac{n\bar x-x_i}{n-1}') + ', así que ' + f(r'\hat\theta_{(i)}-\bar\theta_{(\cdot)} = \frac{\bar x-x_i}{n-1}') + '. Entonces</p>'
        + F(r'\widehat{\mathrm{Var}}_J = \frac{n-1}{n}\cdot\frac{\sum(x_i-\bar x)^2}{(n-1)^2} = \frac{S^2}{n},')
        + '<p>exactamente la varianza clásica de la media. Los recálculos sin un dato se parecen demasiado entre sí (comparten ' + f('n-2') + ' datos), y el factor ' + f('n-1') + ' los "infla" a la escala correcta. Para el sesgo, si ' + f(r'\mathbb E\hat\theta=\theta+a/n+O(1/n^2)') + ', la corrección ' + f(r'\hat\theta-\widehat{\mathrm{sesgo}}_J') + ' elimina el término ' + f('a/n') + '.</p>')
    + tabla(['situación', 'qué pasa'], [['estadístico suave (media, correlación, coeficiente)', 'bootstrap y jackknife funcionan'], ['mediana o cuantiles', 'bootstrap funciona; el jackknife da varianzas inconsistentes'],
                                        ['máximo o mínimo', 'el bootstrap falla: repite el máximo observado con probabilidad ' + f(r'\approx1-1/e')], ['datos dependientes (series, conglomerados)', 'remuestrear bloques o grupos completos, no observaciones sueltas'], ['muestras muy chicas', f(r'\hat F_n') + ' es una mala aproximación de ' + f('F')]])
    + ojo('El bootstrap no crea información: si la muestra está sesgada (por ejemplo, solo estudiantes que respondieron una encuesta), remuestrearla reproduce el mismo sesgo con intervalos muy seguros de sí mismos. Y hay que remuestrear la unidad que se sorteó de verdad: si se sortearon colegios, se remuestrean colegios.'),
    demo("rng = np.random.default_rng(0)\nx = pd.read_csv('estudiantes.csv')['nem'].to_numpy(float)\nboot = [rng.choice(x, len(x)).mean() for _ in range(2000)]\nprint('ee bootstrap de la media:', round(np.std(boot, ddof=1), 3))\nprint('ee clásico s/√n:        ', round(x.std(ddof=1) / np.sqrt(len(x)), 3))",
         'Para la media, el bootstrap reproduce el error estándar de siempre.'),
    Ej('<p>Jackknife de la correlación entre ' + c('nem') + ' y ' + c('paes_lec') + ' en los primeros 300 estudiantes: calcula las 300 correlaciones sin un dato, el sesgo y el error estándar jackknife. Guarda ' + c('[r, sesgo_j, ee_j]') + '.</p>',
       EST + "d = df.head(300)\nx, y = d['nem'].to_numpy(float), d['paes_lec'].to_numpy(float)\nn = len(x)\nr = np.corrcoef(x, y)[0, 1]\nr_i = np.array([np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1] for i in range(n)])\nsesgo = ...\nee = ...\nresultado = [r, sesgo, ee]",
       EST + "d = df.head(300)\nx, y = d['nem'].to_numpy(float), d['paes_lec'].to_numpy(float)\nn = len(x)\nr = np.corrcoef(x, y)[0, 1]\nr_i = np.array([np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1] for i in range(n)])\nsesgo = (n - 1) * (r_i.mean() - r)\nee = np.sqrt((n - 1) / n * ((r_i - r_i.mean()) ** 2).sum())\nresultado = [r, sesgo, ee]",
       'sesgo = (n − 1)(promedio(r_i) − r); ee = √((n − 1)/n · Σ(r_i − promedio)²).', orden=True, rt=0.002),
    Ej('<p>Intervalos percentil y básico del 95 % para el <b>coeficiente de variación</b> (desviación/media) del gasto de quienes compraron, con ' + c('rng = np.random.default_rng(10)') + ' y ' + c('B = 2000') + '. Guarda ' + c('[cv, pct_inf, pct_sup, bas_inf, bas_sup]') + '.</p>',
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.loc[ab['gasto'] > 0, 'gasto'].to_numpy()\ndef cv(v):\n    return v.std(ddof=1) / v.mean()\nrng = np.random.default_rng(10)\nB = 2000\nboot = np.array([cv(rng.choice(g, len(g), replace=True)) for _ in range(B)])\nq_inf, q_sup = np.percentile(boot, [2.5, 97.5])\ntheta = cv(g)\nresultado = ...",
       "ab = pd.read_csv('ab_boton.csv')\ng = ab.loc[ab['gasto'] > 0, 'gasto'].to_numpy()\ndef cv(v):\n    return v.std(ddof=1) / v.mean()\nrng = np.random.default_rng(10)\nB = 2000\nboot = np.array([cv(rng.choice(g, len(g), replace=True)) for _ in range(B)])\nq_inf, q_sup = np.percentile(boot, [2.5, 97.5])\ntheta = cv(g)\nresultado = [theta, q_inf, q_sup, 2 * theta - q_sup, 2 * theta - q_inf]",
       'Básico: [2θ̂ − q_sup, 2θ̂ − q_inf].', orden=True, rt=0.002),
    Ej('<p>Dónde falla: toma 50 datos ' + f(r'\mathrm{Uniforme}(0,1)') + ' y 2.000 remuestras bootstrap (' + c('rng = np.random.default_rng(11)') + ': primero los datos, luego las remuestras). Guarda la fracción de remuestras cuyo máximo es <b>igual</b> al máximo de la muestra, y el valor teórico ' + f(r'1-(1-1/n)^n') + '.</p>',
       "rng = np.random.default_rng(11)\nx = rng.uniform(0, 1, 50)\nmaximos = np.array([rng.choice(x, 50, replace=True).max() for _ in range(2000)])\nfrac = ...\nresultado = [frac, 1 - (1 - 1 / 50) ** 50]",
       "rng = np.random.default_rng(11)\nx = rng.uniform(0, 1, 50)\nmaximos = np.array([rng.choice(x, 50, replace=True).max() for _ in range(2000)])\nfrac = (maximos == x.max()).mean()\nresultado = [frac, 1 - (1 - 1 / 50) ** 50]",
       'Compara cada máximo bootstrap con x.max().', orden=True, rt=0.03),
    '<p>Casi dos tercios de las remuestras dan exactamente el mismo máximo: la distribución bootstrap tiene un "átomo" enorme, mientras que la distribución real del máximo es continua. El bootstrap no puede imitarla.</p>',
    propuestos([
        ('Muestra que la probabilidad de que un dato dado aparezca en una remuestra bootstrap es ' + f(r'1-(1-1/n)^n') + ' y que tiende a ' + f(r'1-1/e\approx0{,}632') + '.',
         'Cada una de las ' + f('n') + ' extracciones evita ese dato con probabilidad ' + f(r'1-1/n') + ': no aparece con probabilidad ' + f(r'(1-1/n)^n\to e^{-1}') + '. Es la razón del 63,2 % de datos "en la bolsa" en bagging y bosques aleatorios.'),
        ('Para la varianza con divisor ' + f('n') + ', ' + f(r'\hat\theta=\frac1n\sum(x_i-\bar x)^2') + ', el sesgo es ' + f(r'-\sigma^2/n') + '. Muestra que la corrección jackknife ' + f(r'\hat\theta-\widehat{\mathrm{sesgo}}_J') + ' da exactamente ' + f(r'S^2') + ' (divisor ' + f('n-1') + ').',
         'Se puede verificar con álgebra que ' + f(r'\bar\theta_{(\cdot)} = \frac{n(n-2)}{(n-1)^2}\hat\theta') + '. Entonces ' + f(r'\widehat{\mathrm{sesgo}}_J = (n-1)\Big(\frac{n(n-2)}{(n-1)^2}-1\Big)\hat\theta = -\frac{\hat\theta}{n-1}') + ' y ' + f(r'\hat\theta+\frac{\hat\theta}{n-1} = \frac{n}{n-1}\hat\theta = S^2') + '.'),
        ('Tienes 40 colegios con 30 estudiantes cada uno y quieres un intervalo para el promedio nacional. ¿Qué remuestreas y por qué?',
         'Colegios completos (bootstrap por conglomerados): los estudiantes de un mismo colegio se parecen entre sí, y remuestrear estudiantes sueltos trataría 1.200 observaciones como independientes, dando un intervalo demasiado angosto. La información real es más cercana a 40 unidades.'),
    ]),
    check([
        ('¿Qué distribución usa el bootstrap en lugar de la verdadera?', 'La distribución empírica de la muestra.'),
        ('¿En qué se diferencian el intervalo percentil y el básico?', 'El básico refleja los cuantiles bootstrap alrededor de θ̂: [2θ̂ − q_sup, 2θ̂ − q_inf].'),
        ('¿Por qué falla el bootstrap con el máximo?', 'Porque la remuestra repite el máximo observado con probabilidad cercana a 0,632 y nunca puede superarlo.'),
    ]),
])

# ============================================================ Problemas tipo control
ec = Lec('controles-est', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Resuélvelos en papel (con calculadora) antes de abrir la pauta.</p>',
    control('Problema 1: verosimilitud de principio a fin',
        '<p>Las visitas diarias a una página siguen una Poisson(' + f(r'\lambda') + '). En 6 días se observó ' + f(r'x=\{2,0,3,1,4,2\}') + '.</p>'
        '<ol type="a"><li>Deriva el EMV de ' + f(r'\lambda') + ' y calcúlalo.</li><li>Calcula la información de Fisher, el error estándar y el intervalo de Wald del 95 %.</li>'
        '<li>Estima la probabilidad de un día sin visitas, ' + f(r'e^{-\lambda}') + ', y su error estándar con el método delta.</li>'
        '<li>Prueba ' + f(r'H_0:\lambda=1') + ' con la razón de verosimilitud al 5 %.</li></ol>',
        '<ol type="a"><li>' + f(r'\ell(\lambda)=\sum x_i\log\lambda - n\lambda - \sum\log x_i!') + '; ' + f(r'\ell^{\prime}=\sum x_i/\lambda-n=0\Rightarrow\hat\lambda=\bar x=12/6=2') + '.</li>'
        '<li>' + f(r'\ell^{\prime\prime}=-\sum x_i/\lambda^2') + ', ' + f(r'I_n=n/\lambda') + '. ' + f(r'\mathrm{ee}=\sqrt{\hat\lambda/n}=\sqrt{1/3}=0{,}577') + '. Intervalo: ' + f(r'2\pm1{,}96\cdot0{,}577=[0{,}87;\ 3{,}13]') + ' (con 6 datos, una aproximación gruesa).</li>'
        '<li>Por invariancia, ' + f(r'e^{-\hat\lambda}=e^{-2}=0{,}135') + '. Con ' + f(r'g(\lambda)=e^{-\lambda}') + ', ' + f(r'|g^{\prime}|=e^{-\lambda}') + ': ' + f(r'\mathrm{ee}\approx0{,}135\cdot0{,}577=0{,}078') + '.</li>'
        '<li>' + f(r'-2\log\lambda = 2n\big[\bar x\log(\bar x/\lambda_0)-(\bar x-\lambda_0)\big]=12\,[2\ln2-1]=12\cdot0{,}386=4{,}64') + ' > 3,84 (cuantil 0,95 de ' + f(r'\chi^2_1') + '): se rechaza al 5 %.</li></ol>'),
    control('Problema 2: un informe de regresión con varias pruebas',
        '<p>Un modelo con intercepto y dos predictores se ajustó con ' + f('n=103') + ' datos. El coeficiente de ' + f('x_1') + ' es 4,0 con error estándar 1,6. La correlación entre ' + f('x_1') + ' y ' + f('x_2') + ' es 0,9.</p>'
        '<ol type="a"><li>Calcula el estadístico t de ' + f(r'H_0:\beta_1=0') + ', sus grados de libertad y aproxima el valor p.</li>'
        '<li>Calcula el VIF de ' + f('x_1') + '. Si se quitara ' + f('x_2') + ' y ' + f(r'\hat\sigma') + ' no cambiara, ¿cuánto sería el error estándar de ' + f(r'\hat\beta_1') + '? ¿Por qué eso no basta para quitarla?</li>'
        '<li>El informe además prueba otros efectos y reporta 5 valores p: 0,004; 0,011; 0,02; 0,03; 0,40. ¿Cuántos se rechazan con Holm al 5 %? ¿Y con BH al 5 %?</li></ol>',
        '<ol type="a"><li>' + f('t=4{,}0/1{,}6=2{,}5') + ' con ' + f('103-3=100') + ' grados de libertad; ' + f(r'p\approx0{,}014') + ' bilateral.</li>'
        '<li>' + f(r'\mathrm{VIF}=1/(1-0{,}81)=5{,}26') + '; sin ' + f('x_2') + ' el error estándar sería ' + f(r'1{,}6/\sqrt{5{,}26}\approx0{,}70') + '. Pero si ' + f('x_2') + ' es un confusor, quitarla sesga ' + f(r'\hat\beta_1') + ': se cambia varianza por sesgo, y eso se decide con el modelo causal, no con el VIF.</li>'
        '<li>Holm (umbrales 0,01; 0,0125; 0,0167; 0,025; 0,05): 0,004 y 0,011 pasan, 0,02 > 0,0167 se detiene → 2. BH (umbrales 0,01; 0,02; 0,03; 0,04; 0,05): el mayor ' + f('k') + ' con ' + f(r'p_{(k)}\le0{,}01k') + ' es ' + f('k=4') + ' (0,03 ≤ 0,04) → 4.</li></ol>'),
    control('Problema 3: dos miradas sobre una proporción',
        '<p>En un piloto, 4 de 20 pacientes presentan un efecto adverso.</p>'
        '<ol type="a"><li>Da el intervalo de Wald del 95 % y comenta si es confiable.</li><li>Con prior ' + f(r'\mathrm{Beta}(1,1)') + ', da la posterior y su media.</li>'
        '<li>Una experta dice que la tasa suele ser cercana a 10 %, con la confianza de unas 20 observaciones: usa ' + f(r'\mathrm{Beta}(2,18)') + '. Da la posterior, su media y la probabilidad predictiva de que el próximo paciente tenga el efecto.</li>'
        '<li>¿Cómo explicarías a un comité la diferencia entre el intervalo de (a) y un intervalo de credibilidad?</li></ol>',
        '<ol type="a"><li>' + f(r'\hat p=0{,}2') + ', ' + f(r'\mathrm{ee}=\sqrt{0{,}2\cdot0{,}8/20}=0{,}089') + ': ' + f('[0{,}025;\\ 0{,}375]') + '. Con ' + f('n=20') + ' y solo 4 eventos, Wald cubre menos de lo prometido; Wilson daría aproximadamente ' + f('[0{,}08;\\ 0{,}42]') + '.</li>'
        '<li>' + f(r'\mathrm{Beta}(1+4,\ 1+16)=\mathrm{Beta}(5,17)') + ', media ' + f('5/22=0{,}227') + '.</li>'
        '<li>' + f(r'\mathrm{Beta}(6,34)') + ', media ' + f('6/40=0{,}15') + '; la predictiva del próximo paciente es esa misma media, 0,15. El prior pesa 20 frente a 20 datos: la mitad del camino entre 0,10 y 0,20.</li>'
        '<li>El de confianza describe el método: si se repitiera el estudio, 95 % de los intervalos contendrían la tasa. El de credibilidad describe lo que creemos de la tasa dados estos datos y el prior: hay 95 % de probabilidad de que esté ahí. Con priors distintos, conclusiones bayesianas distintas; por eso hay que reportar el prior y probar otro.</li></ol>'),
])

# ============================================================ Laboratorio
BASE_LAB = """from scipy import stats
df = pd.read_csv('estudiantes.csv')
d = df.dropna(subset=['paes_mat']).copy()
"""
lab = Lec('lab-estadistica', 'Laboratorio: ¿cuánto se asocia el preuniversitario al puntaje, comuna por comuna?', 'Veinte pruebas, BH, regresión con errores robustos, bootstrap y encogimiento bayesiano', 'Avanzado', [
    intro_lab('Un ministerio quiere saber en qué comunas los estudiantes que van al preuniversitario sacan más puntaje en matemáticas, y cuánto más en promedio. Haz un informe estadístico honesto: con pruebas múltiples bien corregidas, un efecto global con su incertidumbre y estimaciones por comuna que no sobrerreaccionen al ruido.',
              'prueba de Welch por grupo, Bonferroni y Benjamini–Hochberg, regresión con errores HC1, bootstrap de un coeficiente y bayes empírico (normal-normal).',
              'Esto es <b>asociación</b>, no efecto causal: quienes van al preu pueden diferir en motivación o ingreso. Las herramientas de la sección de inferencia causal se ocupan de eso.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Para cada comuna, calcula el valor p de la prueba de Welch de ' + c('paes_mat') + ' entre ' + c('preu = 1') + ' y ' + c('preu = 0') + '. Guarda una Series con índice ' + c('comuna') + ' (en orden alfabético, como la entrega ' + c('groupby') + ').</p>',
             ini="ps = ...\n",
             sol="ps = d.groupby('comuna').apply(lambda g: stats.ttest_ind(g.loc[g['preu'] == 1, 'paes_mat'], g.loc[g['preu'] == 0, 'paes_mat'], equal_var=False).pvalue)\n",
             fin='resultado = ps', pista="d.groupby('comuna').apply(lambda g: stats.ttest_ind(..., equal_var=False).pvalue)"),
        dict(texto='<p>Son 20 pruebas. Cuenta cuántas comunas quedan significativas con Bonferroni al 5 % y con Benjamini–Hochberg con ' + f('q=0{,}10') + '. Guarda ' + c('[n_bonferroni, n_bh]') + '.</p>',
             ini="m = len(ps)\npo = np.sort(ps.to_numpy())\nn_bonf = ...\npasa = po <= np.arange(1, m + 1) / m * 0.10\nn_bh = ...\n",
             sol="m = len(ps)\npo = np.sort(ps.to_numpy())\nn_bonf = int((po <= 0.05 / m).sum())\npasa = po <= np.arange(1, m + 1) / m * 0.10\nn_bh = int(np.nonzero(pasa)[0].max() + 1) if pasa.any() else 0\n",
             fin='resultado = [n_bonf, n_bh]', pista='BH: el mayor k (contando desde 1) con pasa verdadero.', orden=True),
        dict(texto='<p>El tamaño importa más que el valor p. Calcula por comuna la diferencia de medias (preu − no preu) y su error estándar de Welch, ' + f(r'\sqrt{s_1^2/n_1+s_0^2/n_0}') + '. Guarda un DataFrame con columnas ' + c('efecto') + ' y ' + c('ee') + ', índice ' + c('comuna') + '.</p>',
             ini="def resumen(g):\n    a, b = g.loc[g['preu'] == 1, 'paes_mat'], g.loc[g['preu'] == 0, 'paes_mat']\n    return pd.Series({'efecto': ..., 'ee': ...})\ntab = d.groupby('comuna').apply(resumen)\n",
             sol="def resumen(g):\n    a, b = g.loc[g['preu'] == 1, 'paes_mat'], g.loc[g['preu'] == 0, 'paes_mat']\n    return pd.Series({'efecto': a.mean() - b.mean(), 'ee': np.sqrt(a.var() / len(a) + b.var() / len(b))})\ntab = d.groupby('comuna').apply(resumen)\n",
             fin='resultado = tab', pista='a.var() usa ddof=1 por defecto en pandas.'),
        dict(texto='<p>Un número global, ajustado por nivel socioeconómico y tipo de colegio: regresión de ' + c('paes_mat') + ' sobre ' + c('preu') + ' y dummies de ' + c('quintil') + ' y ' + c('dependencia') + ' (' + c('drop_first=True') + ', con intercepto). Calcula el coeficiente de ' + c('preu') + ' y su error estándar robusto HC1. Guarda ' + c('[coef, ee_hc1]') + '.</p>',
             ini="X = pd.get_dummies(d[['preu', 'quintil', 'dependencia']], columns=['quintil', 'dependencia'], drop_first=True, dtype=float)\nX.insert(0, 'const', 1.0)\nX = X.to_numpy()\ny = d['paes_mat'].to_numpy(float)\nn, p = X.shape\nXi = np.linalg.inv(X.T @ X)\nbeta = Xi @ X.T @ y\ne = y - X @ beta\nV = ...\n",
             sol="X = pd.get_dummies(d[['preu', 'quintil', 'dependencia']], columns=['quintil', 'dependencia'], drop_first=True, dtype=float)\nX.insert(0, 'const', 1.0)\nX = X.to_numpy()\ny = d['paes_mat'].to_numpy(float)\nn, p = X.shape\nXi = np.linalg.inv(X.T @ X)\nbeta = Xi @ X.T @ y\ne = y - X @ beta\nV = n / (n - p) * Xi @ ((X * e[:, None] ** 2).T @ X) @ Xi\n",
             fin='resultado = [beta[1], np.sqrt(V[1, 1])]', pista='El sándwich: (XᵀX)⁻¹ (Σ e²xxᵀ) (XᵀX)⁻¹ por n/(n − p); preu es la columna 1.', orden=True),
        dict(texto='<p>Contrasta ese error estándar con un <b>bootstrap</b> por estudiante: 300 remuestras de filas (' + c('rng = np.random.default_rng(12)') + ', ' + c('rng.integers(0, n, n)') + ' en cada una), reajustando el modelo con ' + c('np.linalg.lstsq') + '. Guarda el error estándar bootstrap del coeficiente de ' + c('preu') + '.</p>',
             ini="rng = np.random.default_rng(12)\nboot = []\nfor _ in range(300):\n    i = rng.integers(0, n, n)\n    boot.append(...)\nee_boot = np.std(boot, ddof=1)\n",
             sol="rng = np.random.default_rng(12)\nboot = []\nfor _ in range(300):\n    i = rng.integers(0, n, n)\n    boot.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][1])\nee_boot = np.std(boot, ddof=1)\n",
             fin='resultado = ee_boot', pista='np.linalg.lstsq(X[i], y[i], rcond=None)[0][1]', rt=0.02),
        dict(texto='<p><b>¿Hay diferencias reales entre comunas o es ruido?</b> Con ' + f(r'\hat\tau_j\sim\mathcal N(\tau_j,\mathrm{ee}_j^2)') + ', estima el efecto común ' + f(r'\hat\mu') + ' como el promedio de los efectos ponderado por ' + f(r'1/\mathrm{ee}_j^2') + ' y el estadístico de heterogeneidad de Cochran '
                   + f(r'Q=\sum_j(\hat\tau_j-\hat\mu)^2/\mathrm{ee}_j^2') + ', que bajo "todos los ' + f(r'\tau_j') + ' iguales" es ' + f(r'\chi^2_{J-1}') + '. Estima también la varianza entre comunas por momentos, ' + f(r'\hat\omega^2=\max(0,\ \mathrm{Var}(\hat\tau)-\overline{\mathrm{ee}^2})') + '. Guarda ' + c('[mu, Q, p_Q, omega2]') + '.</p>',
             ini="ef, ee2 = tab['efecto'], tab['ee'] ** 2\nJ = len(ef)\nmu = ...\nQ = ...\np_Q = stats.chi2.sf(Q, J - 1)\nomega2 = ...\n",
             sol="ef, ee2 = tab['efecto'], tab['ee'] ** 2\nJ = len(ef)\nmu = np.average(ef, weights=1 / ee2)\nQ = (((ef - mu) ** 2) / ee2).sum()\np_Q = stats.chi2.sf(Q, J - 1)\nomega2 = max(0.0, ef.var() - ee2.mean())\n",
             fin='resultado = [mu, Q, p_Q, omega2]', pista='np.average(ef, weights=1/ee2); ef.var() usa ddof=1.', orden=True),
        dict(texto='<p><b>Encogimiento.</b> Los datos no muestran heterogeneidad (' + f(r'\hat\omega^2=0') + ' llevaría todas las comunas al promedio), pero no la descartan. Como análisis de sensibilidad, supón diferencias reales del orden de ' + f(r'\omega=15') + ' puntos y calcula la media posterior de cada comuna, '
                   + f(r'w_j\hat\tau_j+(1-w_j)\hat\mu') + ' con ' + f(r'w_j=\omega^2/(\omega^2+\mathrm{ee}_j^2)') + '. Guarda la Series de efectos encogidos (índice ' + c('comuna') + ').</p>',
             ini="w = ...\nencogido = ...\n",
             sol="w = 15 ** 2 / (15 ** 2 + ee2)\nencogido = w * ef + (1 - w) * mu\n",
             fin='resultado = encogido', pista='w = 225/(225 + ee2); todo es por comuna, sin ciclos.'),
    ], pkgs='scipy'),
], lab=True, fin='En bruto, ir al preu se asocia con unos 70 puntos más de matemáticas (promedio ponderado entre comunas); al ajustar por quintil y dependencia baja a cerca de 49, con un error estándar de 4,1 tanto con HC1 como con el bootstrap, porque parte de la diferencia es nivel socioeconómico. '
               'BH declara 18 comunas contra 13 de Bonferroni. La prueba de Cochran (p ≈ 0,93) no encuentra diferencias reales entre comunas: los efectos brutos van de 22 a 98 puntos, pero eso es compatible con puro ruido, y al encoger quedan entre 58 y 82. '
               'Un informe que destacara "Las Condes, la comuna donde más rinde el preu" estaría leyendo ruido. Recuerda que todo esto es asociación, no efecto causal.')

S.lecciones += [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, ec, lab]
S.subtitulo = 'Estimadores, verosimilitud, pruebas, regresión, bayesiana, series y remuestreo'
SECCION = S.ordenar()
