"""Modelos generativos: de la máxima verosimilitud a la difusión, con derivaciones."""
from sitio import (Ej, Lec, Seccion, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta, propuestos, check, control)

DIG = "dig = pd.read_csv('digitos.csv')\nX = (dig.drop(columns='digito').to_numpy() >= 8).astype(int)   # 1.797 imágenes de 8×8, binarizadas\n"

# ============================================================ 1
l1 = Lec('vision', 'Qué es un modelo generativo y por qué máxima verosimilitud', 'Generativo vs discriminativo, densidad explícita e implícita y la conexión con la divergencia KL', 'Básico', [
    ideas('Un modelo discriminativo aprende ' + f(r'p(y\mid x)') + '; uno <b>generativo</b> aprende la distribución de los datos ' + f(r'p(x)') + ' (o ' + f(r'p(x,y)') + ') y puede producir ejemplos nuevos.',
          'Maximizar la verosimilitud es lo mismo que minimizar la divergencia KL entre la distribución de los datos y la del modelo.',
          'Los modelos se diferencian en cómo representan ' + f(r'p_\theta(x)') + ': explícita y exacta, explícita aproximada o implícita (solo saben muestrear).'),
    '<h3>Un mapa de la sección</h3>' + tabla(['familia', 'densidad', 'muestrear', 'idea'], [
        ['mezclas y autorregresivos', 'exacta', 'fácil (secuencial en AR)', 'factorizar ' + f('p(x)') + ' en piezas simples'],
        ['flujos normalizantes', 'exacta', 'fácil', 'transformación invertible de un ruido simple'],
        ['VAE', 'cota inferior (ELBO)', 'fácil', 'variable latente con inferencia aproximada'],
        ['GAN', 'implícita', 'fácil', 'un juego entre generador y discriminador'],
        ['difusión', 'cota (ELBO) o vía score', 'iterativo (muchos pasos)', 'aprender a quitar ruido']])
    + '<h3>Máxima verosimilitud es minimizar KL</h3><p>Con datos ' + f(r'x_1,\dots,x_n\sim p_{\text{datos}}') + ', el estimador de máxima verosimilitud maximiza ' + f(r'\frac1n\sum_i\log p_\theta(x_i)') + ', que por la ley de los grandes números se acerca a ' + f(r'\mathbb E_{p_{\text{datos}}}[\log p_\theta(x)]') + '.</p>'
    + formula('Divergencia de Kullback–Leibler', r'D_{\mathrm{KL}}(p\,\Vert\,q) = \mathbb E_{x\sim p}\Big[\log\frac{p(x)}{q(x)}\Big] \ge 0,\qquad = 0 \iff p=q')
    + deriv('Derivación: argmax de la verosimilitud = argmin de la KL', F(r'D_{\mathrm{KL}}(p_{\text{datos}}\Vert p_\theta) = \underbrace{\mathbb E_{p_{\text{datos}}}[\log p_{\text{datos}}(x)]}_{\text{no depende de }\theta} - \mathbb E_{p_{\text{datos}}}[\log p_\theta(x)].')
        + '<p>Minimizar en ' + f(r'\theta') + ' el lado izquierdo equivale a maximizar el segundo término, que es la log-verosimilitud esperada. '
          'Que ' + f(r'D_{\mathrm{KL}}\ge 0') + ' sale de la desigualdad de Jensen con ' + f(r'-\log') + ' convexa: ' + f(r'\mathbb E_p[-\log(q/p)] \ge -\log\mathbb E_p[q/p] = -\log 1 = 0') + '.</p>')
    + '<p>La KL no es simétrica. ' + f(r'D_{\mathrm{KL}}(p_{\text{datos}}\Vert p_\theta)') + ' castiga fuerte que el modelo ponga probabilidad casi nula donde hay datos: el modelo tiende a <b>cubrir todos los modos</b>, aunque ponga masa donde no hay datos (muestras borrosas). '
      'La KL al revés, ' + f(r'D_{\mathrm{KL}}(p_\theta\Vert p_{\text{datos}})') + ', castiga lo contrario: tiende a <b>elegir un modo</b> y muestrear bien ahí. Esta diferencia explica mucho del comportamiento de VAE (borrosos) y GAN (nítidos pero con colapso de modos).</p>'
    + formula('KL entre dos gaussianas univariadas', r'D_{\mathrm{KL}}\big(\mathcal N(\mu_1,\sigma_1^2)\,\Vert\,\mathcal N(\mu_2,\sigma_2^2)\big) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1-\mu_2)^2}{2\sigma_2^2} - \frac12')
    + ojo('Una log-verosimilitud alta no garantiza muestras buenas, y muestras lindas no garantizan buena verosimilitud: un modelo puede memorizar el entrenamiento. Se evalúa siempre en datos que no vio.'),
    Ej('<p>Ajusta por máxima verosimilitud una gaussiana multivariada a los puntajes ' + c('[nem, paes_lec]') + ' (sin faltantes). El EMV de la covarianza divide por ' + f('n') + ', no por ' + f('n-1') + '. Se guarda ' + c('mu') + ' seguido de las 4 entradas de ' + c('Sigma') + '.</p>',
       "df = pd.read_csv('estudiantes.csv')\nX = df[['nem', 'paes_lec']].dropna().to_numpy(float)\nmu = ...\nSigma = ...\nresultado = np.concatenate([mu, Sigma.ravel()])",
       "df = pd.read_csv('estudiantes.csv')\nX = df[['nem', 'paes_lec']].dropna().to_numpy(float)\nmu = X.mean(axis=0)\nSigma = (X - mu).T @ (X - mu) / len(X)\nresultado = np.concatenate([mu, Sigma.ravel()])",
       'Σ = (X − μ)ᵀ(X − μ)/n; equivale a np.cov(X.T, bias=True).', orden=True),
    Ej('<p>Implementa la fórmula de la KL entre gaussianas y compruébala contra una estimación de Monte Carlo con 200.000 muestras (' + c('rng = np.random.default_rng(0)') + '). '
       'Guarda ' + c('[kl_formula, kl_montecarlo]') + ' para ' + f(r'p=\mathcal N(0,1)') + ', ' + f(r'q=\mathcal N(1,2^2)') + '.</p>',
       """from scipy import stats
def kl_gauss(m1, s1, m2, s2):
    return ...
rng = np.random.default_rng(0)
x = rng.normal(0, 1, 200_000)
kl_mc = np.mean(stats.norm.logpdf(x, 0, 1) - stats.norm.logpdf(x, 1, 2))
resultado = [kl_gauss(0, 1, 1, 2), kl_mc]""",
       """from scipy import stats
def kl_gauss(m1, s1, m2, s2):
    return np.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
rng = np.random.default_rng(0)
x = rng.normal(0, 1, 200_000)
kl_mc = np.mean(stats.norm.logpdf(x, 0, 1) - stats.norm.logpdf(x, 1, 2))
resultado = [kl_gauss(0, 1, 1, 2), kl_mc]""",
       'log(s2/s1) + (s1² + (m1 − m2)²)/(2 s2²) − 1/2.', orden=True, pkgs='scipy'),
    propuestos([
        ('Deriva el EMV de ' + f(r'\mu') + ' y ' + f(r'\sigma^2') + ' para una gaussiana univariada y muestra que el de ' + f(r'\sigma^2') + ' es sesgado.',
         'Con ' + f(r'\ell = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum(x_i-\mu)^2') + ': ' + f(r'\partial_\mu\ell=0\Rightarrow\hat\mu=\bar x') + '; ' + f(r'\partial_{\sigma^2}\ell = -\frac{n}{2\sigma^2}+\frac{1}{2\sigma^4}\sum(x_i-\mu)^2=0\Rightarrow \hat\sigma^2=\frac1n\sum(x_i-\bar x)^2') + '. '
         'Como ' + f(r'\mathbb E\sum(x_i-\bar x)^2 = (n-1)\sigma^2') + ', ' + f(r'\mathbb E\hat\sigma^2 = \frac{n-1}{n}\sigma^2') + '.'),
        ('Calcula ' + f(r'D_{\mathrm{KL}}(p\Vert q)') + ' y ' + f(r'D_{\mathrm{KL}}(q\Vert p)') + ' para ' + f(r'p=(0{,}5;0{,}5)') + ' y ' + f(r'q=(0{,}9;0{,}1)') + ' (nats). ¿Son iguales?',
         f(r'D(p\Vert q) = 0{,}5\ln\frac{0{,}5}{0{,}9}+0{,}5\ln\frac{0{,}5}{0{,}1}\approx 0{,}511') + '; ' + f(r'D(q\Vert p)=0{,}9\ln 1{,}8+0{,}1\ln 0{,}2\approx 0{,}368') + '. No: la KL no es simétrica.'),
        ('Un modelo asigna densidad ' + f(r'p_\theta(x)>0') + ' en todo ' + f(r'\mathbb R') + ' pero los datos viven en ' + f('[0,1]') + '. ¿Qué KL es finita? ¿Qué pasa al revés?',
         f(r'D(p_{\text{datos}}\Vert p_\theta)') + ' puede ser finita (el modelo cubre el soporte). ' + f(r'D(p_\theta\Vert p_{\text{datos}})') + ' es infinita: el modelo pone masa donde ' + f(r'p_{\text{datos}}=0') + '.'),
    ]),
    check([
        ('¿Qué puede hacer un modelo generativo que no puede uno discriminativo?', 'Producir ejemplos nuevos y evaluar qué tan probable es un dato (detectar anomalías, por ejemplo).'),
        ('¿Por qué maximizar verosimilitud tiende a "cubrir" todos los modos?', 'Porque minimiza KL(datos‖modelo), que se dispara si el modelo da probabilidad casi nula donde hay datos.'),
        ('¿Qué significa que una GAN tenga densidad implícita?', 'Que sabe muestrear pero no puede calcular p(x) de un punto.'),
    ]),
])

# ============================================================ 2 GMM y EM
GMM = """rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(-2, 0.7, 300), rng.normal(1.5, 1.0, 500)])
def normal_pdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
pi, mu, sd = np.array([0.5, 0.5]), np.array([-1.0, 1.0]), np.array([1.0, 1.0])   # partida
"""
l2 = Lec('em', 'Mezclas de gaussianas y el algoritmo EM', 'Variables latentes, responsabilidades y por qué EM nunca empeora la verosimilitud', 'Básico', [
    ideas('Una mezcla de gaussianas genera cada dato eligiendo primero un componente ' + f('z') + ' (latente) y luego muestreando de su gaussiana.',
          'La verosimilitud tiene un log de una suma y no hay fórmula cerrada. <b>EM</b> alterna: estimar a qué componente pertenece cada punto (paso E) y reajustar los parámetros con esos pesos (paso M).',
          'EM sube la verosimilitud en cada iteración (o la deja igual), pero puede quedar en un máximo local.'),
    formula('Mezcla de K gaussianas', r'p(x) = \sum_{k=1}^K \pi_k\,\mathcal N(x\mid\mu_k,\Sigma_k),\qquad \pi_k\ge 0,\ \sum_k\pi_k=1')
    + '<p>Equivale al modelo con latente ' + f(r'z\sim\text{Categórica}(\pi)') + ' y ' + f(r'x\mid z=k\sim\mathcal N(\mu_k,\Sigma_k)') + '. La log-verosimilitud es '
      + f(r'\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)') + ': el logaritmo no "entra" a la suma y derivar da ecuaciones acopladas.</p>'
    + receta('Algoritmo EM para mezclas de gaussianas', [
        '<b>Paso E</b>: calcula las responsabilidades ' + f(r'\gamma_{ik} = \frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)}') + ' (probabilidad posterior de que ' + f('x_i') + ' venga del componente ' + f('k') + ').',
        '<b>Paso M</b>: con ' + f(r'N_k=\sum_i\gamma_{ik}') + ', actualiza ' + f(r'\pi_k = N_k/n') + ', ' + f(r'\mu_k=\frac1{N_k}\sum_i\gamma_{ik}x_i') + ', ' + f(r'\Sigma_k=\frac1{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top') + '.',
        'Repite hasta que la log-verosimilitud deje de subir.'])
    + deriv('Por qué funciona: la cota inferior (ELBO)', '<p>Para cualquier distribución ' + f(r'q_i(z)') + ' sobre el componente, por Jensen (' + f(r'\log') + ' cóncavo):</p>'
        + F(r'\log p(x_i) = \log\sum_k q_i(k)\frac{p(x_i,k)}{q_i(k)} \ \ge\ \sum_k q_i(k)\log\frac{p(x_i,k)}{q_i(k)} =: \mathcal L_i(q_i,\theta).')
        + '<p>La diferencia es exactamente ' + f(r'\log p(x_i) - \mathcal L_i = D_{\mathrm{KL}}(q_i\,\Vert\,p(z\mid x_i))') + '. El paso E elige ' + f(r'q_i = p(z\mid x_i,\theta^{(t)})') + ', que hace la KL cero: la cota toca a la log-verosimilitud. '
          'El paso M maximiza ' + f(r'\mathcal L') + ' en ' + f(r'\theta') + ' con ' + f('q') + ' fijo. Encadenando:</p>'
        + F(r'\ell(\theta^{(t+1)}) \ \ge\ \mathcal L(q^{(t)},\theta^{(t+1)}) \ \ge\ \mathcal L(q^{(t)},\theta^{(t)}) = \ell(\theta^{(t)}).')
        + '<p>Las fórmulas del paso M salen de derivar ' + f(r'\sum_i\sum_k\gamma_{ik}[\log\pi_k + \log\mathcal N(x_i\mid\mu_k,\Sigma_k)]') + ': es una MLE gaussiana con datos ponderados, más un multiplicador de Lagrange para que las ' + f(r'\pi_k') + ' sumen 1.</p>')
    + ojo('Si un componente se queda con un solo punto, su varianza tiende a 0 y la verosimilitud a infinito: es una singularidad, no un buen modelo. Se evita con un piso para la varianza o regularización, y se corren varias inicializaciones.'),
    Ej('<p>Paso E: calcula la matriz de responsabilidades ' + f(r'\gamma') + ' (una fila por punto, una columna por componente) con los parámetros de partida y guarda sus primeras 5 filas.</p>',
       GMM + "dens = np.column_stack([pi[k] * normal_pdf(x, mu[k], sd[k]) for k in range(2)])\ngamma = ...\nresultado = gamma[:5]",
       GMM + "dens = np.column_stack([pi[k] * normal_pdf(x, mu[k], sd[k]) for k in range(2)])\ngamma = dens / dens.sum(axis=1, keepdims=True)\nresultado = gamma[:5]",
       'Normaliza cada fila de dens para que sume 1.', orden=True),
    Ej('<p>Completa EM (pasos E y M) y córrelo 50 iteraciones guardando la log-verosimilitud de cada iteración. Guarda ' + c('[pi, mu, sd, todas_suben]') + ', donde '
       + c('todas_suben') + ' indica si la log-verosimilitud nunca bajó (tolerancia ' + f(r'10^{-9}') + ').</p>',
       GMM + """logv = []
for _ in range(50):
    dens = np.column_stack([pi[k] * normal_pdf(x, mu[k], sd[k]) for k in range(2)])
    logv.append(np.log(dens.sum(axis=1)).sum())
    gamma = dens / dens.sum(axis=1, keepdims=True)
    Nk = gamma.sum(axis=0)
    pi = ...
    mu = ...
    sd = ...
todas_suben = bool(np.all(np.diff(logv) > -1e-9))
resultado = np.concatenate([pi, mu, sd, [todas_suben]])""",
       GMM + """logv = []
for _ in range(50):
    dens = np.column_stack([pi[k] * normal_pdf(x, mu[k], sd[k]) for k in range(2)])
    logv.append(np.log(dens.sum(axis=1)).sum())
    gamma = dens / dens.sum(axis=1, keepdims=True)
    Nk = gamma.sum(axis=0)
    pi = Nk / len(x)
    mu = (gamma * x[:, None]).sum(axis=0) / Nk
    sd = np.sqrt((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / Nk)
todas_suben = bool(np.all(np.diff(logv) > -1e-9))
resultado = np.concatenate([pi, mu, sd, [todas_suben]])""",
       'Promedios ponderados por gamma: mu_k = Σ γ_ik x_i / N_k; la desviación usa el mu nuevo.', orden=True, rt=0.001),
    propuestos([
        ('Muestra que si fijas ' + f(r'\Sigma_k=\sigma^2 I') + ' iguales y haces ' + f(r'\sigma\to 0') + ', las responsabilidades se vuelven 0 o 1 y EM se convierte en k-medias.',
         f(r'\gamma_{ik}\propto\pi_k e^{-\lVert x_i-\mu_k\rVert^2/2\sigma^2}') + '. Al dividir por el término del centro más cercano, los demás cocientes son ' + f(r'e^{-(d_j^2-d_{\min}^2)/2\sigma^2}\to 0') + '. Asignación dura al centro más cercano (paso E de k-medias) y medias de cada grupo (paso M).'),
        ('Deriva la actualización de ' + f(r'\pi_k') + ' en el paso M con un multiplicador de Lagrange.',
         'Maximiza ' + f(r'\sum_k N_k\log\pi_k - \lambda(\sum_k\pi_k-1)') + ': ' + f(r'N_k/\pi_k=\lambda') + '. Sumando, ' + f(r'\lambda=\sum_kN_k=n') + ' y ' + f(r'\pi_k=N_k/n') + '.'),
        ('¿Cuántos parámetros libres tiene una mezcla de ' + f('K') + ' gaussianas en ' + f(r'\mathbb R^d') + ' con covarianzas completas? Evalúa para ' + f('K=5, d=10') + '.',
         f(r'(K-1) + Kd + K\frac{d(d+1)}{2}') + '. Con ' + f('K=5, d=10') + ': ' + f('4+50+275=329') + '.'),
    ]),
    check([
        ('¿Qué es una responsabilidad?', 'La probabilidad posterior de que un punto venga de cada componente, dados los parámetros actuales.'),
        ('¿Por qué EM no puede bajar la log-verosimilitud?', 'Porque el paso E hace la cota igual a la log-verosimilitud y el paso M sube la cota.'),
        ('¿Garantiza EM el máximo global?', 'No: converge a un punto estacionario que depende de la partida; por eso se prueban varias.'),
    ]),
])

# ============================================================ 3 Autorregresivos
l3 = Lec('autorregresivos', 'Modelos autorregresivos', 'Regla de la cadena, orden de las variables, verosimilitud exacta y muestreo secuencial', 'Básico', [
    ideas('Por la regla de la cadena, ' + f(r'p(x)=\prod_d p(x_d\mid x_{<d})') + ' para cualquier orden de las variables. Un modelo autorregresivo aprende cada condicional.',
          'Ventaja: verosimilitud exacta y entrenamiento en paralelo. Desventaja: muestrear es secuencial, una variable a la vez.',
          'Los LLM son modelos autorregresivos sobre tokens; PixelCNN lo es sobre píxeles.'),
    formula('Factorización autorregresiva', r'\log p_\theta(x) = \sum_{d=1}^{D}\log p_\theta(x_d\mid x_1,\dots,x_{d-1})')
    + '<p>Cada condicional puede ser cualquier modelo de clasificación o regresión. El caso más simple, para píxeles binarios, es una regresión logística por píxel '
      '(el modelo FVSBN): ' + f(r'p(x_d=1\mid x_{<d}) = \sigma\big(b_d + \textstyle\sum_{j<d}w_{dj}x_j\big)') + '. NADE y PixelCNN comparten parámetros entre los condicionales con redes neuronales, y los transformers usan máscaras causales para lo mismo.</p>'
    + receta('Muestrear de un modelo autorregresivo', ['Sortea ' + f(r'x_1\sim p(x_1)') + '.', 'Para ' + f(r'd=2,\dots,D') + ', calcula ' + f(r'p(x_d\mid x_{<d})') + ' con lo ya sorteado y sortea ' + f('x_d') + '.', 'Son ' + f('D') + ' pasadas: lento para imágenes grandes.'])
    + formula('Bits por dimensión', r'\text{bpd} = \frac{-\log_2 p_\theta(x)}{D}', 'La medida estándar para comparar modelos de imágenes: cuántos bits por píxel necesitaría un compresor basado en el modelo.')
    + ojo('El orden importa en la práctica: con un modelo limitado, unos órdenes se aprenden mejor que otros. Y la verosimilitud exacta se mide en datos de <b>prueba</b>: un modelo con suficientes parámetros puede memorizar el entrenamiento.'),
    Ej('<p>El modelo más simple: píxeles <b>independientes</b>, ' + f(r'p(x)=\prod_d\theta_d^{x_d}(1-\theta_d)^{1-x_d}') + '. Ajusta ' + f(r'\theta_d') + ' (con suavizado: ' + f(r'(\text{unos}+1)/(n+2)') + ') con las primeras 1.400 imágenes y calcula los bits por dimensión promedio en las restantes.</p>',
       DIG + "tr, te = X[:1400], X[1400:]\ntheta = ...\nlog2p = te @ np.log2(theta) + (1 - te) @ np.log2(1 - theta)\nresultado = ...",
       DIG + "tr, te = X[:1400], X[1400:]\ntheta = (tr.sum(axis=0) + 1) / (len(tr) + 2)\nlog2p = te @ np.log2(theta) + (1 - te) @ np.log2(1 - theta)\nresultado = -log2p.mean() / X.shape[1]",
       'theta = (tr.sum(axis=0) + 1) / (len(tr) + 2); bpd = −promedio(log2p)/64.'),
    Ej('<p>Ahora un modelo <b>autorregresivo</b>: para cada píxel ' + f('d') + ', una regresión logística que usa los píxeles anteriores (en orden de lectura) '
       '(' + c('C=1.0') + ', ' + c('max_iter=200') + '). Si en el entrenamiento un píxel es siempre igual, usa la frecuencia suavizada. Calcula los bits por dimensión en la prueba. Debería bajar respecto del anterior.</p>',
       DIG + """from sklearn.linear_model import LogisticRegression
tr, te = X[:1400], X[1400:]
log2p = np.zeros(len(te))
for d in range(X.shape[1]):
    y = tr[:, d]
    if d == 0 or y.min() == y.max():
        p1 = np.full(len(te), (y.sum() + 1) / (len(y) + 2))
    else:
        m = LogisticRegression(C=1.0, max_iter=200).fit(tr[:, :d], y)
        p1 = ...
    log2p += np.where(te[:, d] == 1, np.log2(p1), np.log2(1 - p1))
resultado = -log2p.mean() / X.shape[1]""",
       DIG + """from sklearn.linear_model import LogisticRegression
tr, te = X[:1400], X[1400:]
log2p = np.zeros(len(te))
for d in range(X.shape[1]):
    y = tr[:, d]
    if d == 0 or y.min() == y.max():
        p1 = np.full(len(te), (y.sum() + 1) / (len(y) + 2))
    else:
        m = LogisticRegression(C=1.0, max_iter=200).fit(tr[:, :d], y)
        p1 = m.predict_proba(te[:, :d])[:, 1]
    log2p += np.where(te[:, d] == 1, np.log2(p1), np.log2(1 - p1))
resultado = -log2p.mean() / X.shape[1]""",
       'p1 = m.predict_proba(te[:, :d])[:, 1]: la probabilidad de que el píxel d sea 1 dado lo anterior.', pkgs='scikit-learn'),
    propuestos([
        ('¿Cuántos parámetros tiene el modelo FVSBN (logística por píxel con todos los anteriores) para imágenes de ' + f(r'D') + ' píxeles? Evalúa para 8×8 y 28×28.',
         'El píxel ' + f('d') + ' tiene ' + f('d') + ' parámetros (sesgo + ' + f('d-1') + ' pesos): total ' + f(r'D(D+1)/2') + '. 8×8: 2.080; 28×28: 307.720.'),
        ('Un modelo logra 0,8 bits por dimensión en imágenes binarias de 64 píxeles. ¿Cuántos bits cuesta en promedio codificar una imagen? ¿Y uno que trata cada píxel como moneda justa?',
         f(r'0{,}8\cdot64=51{,}2') + ' bits contra 64 bits: el modelo ahorra 20 % capturando la estructura.'),
        ('¿Por qué entrenar un modelo autorregresivo es paralelo pero muestrear no?',
         'Al entrenar se conoce todo ' + f('x') + ' y cada condicional usa valores verdaderos (teacher forcing); al muestrear, cada ' + f('x_d') + ' depende de los ya sorteados.'),
    ]),
    check([
        ('¿Qué supuesto hace el modelo de píxeles independientes?', 'Que ningún píxel informa sobre otro: ignora toda la forma del dígito.'),
        ('¿La factorización autorregresiva es una aproximación?', 'No, la regla de la cadena es exacta; la aproximación está en cómo se modela cada condicional.'),
        ('¿Qué mide un bit por dimensión más bajo?', 'Que el modelo asigna más probabilidad a datos nuevos: comprime mejor.'),
    ]),
])

# ============================================================ 4 Latentes y ELBO
l4 = Lec('elbo', 'Variables latentes, inferencia y la ELBO', 'La identidad fundamental, PCA probabilístico y por qué se aproxima la posterior', 'Intermedio', [
    ideas('Un modelo de variable latente genera ' + f('z\\sim p(z)') + ' y luego ' + f(r'x\sim p_\theta(x\mid z)') + '. La verosimilitud ' + f(r'p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz') + ' casi nunca tiene forma cerrada.',
          'Para cualquier ' + f(r'q(z)') + ': ' + f(r'\log p(x) = \text{ELBO}(q) + D_{\mathrm{KL}}(q\Vert p(z\mid x))') + '. Maximizar la ELBO sube la verosimilitud y acerca ' + f('q') + ' a la posterior.',
          'PCA probabilístico es el caso lineal-gaussiano, donde todo se puede calcular exacto.'),
    formula('La identidad de la ELBO', r'\log p_\theta(x) = \underbrace{\mathbb E_{q(z)}\big[\log p_\theta(x\mid z)\big] - D_{\mathrm{KL}}\big(q(z)\,\Vert\,p(z)\big)}_{\text{ELBO}(q,\theta)} + D_{\mathrm{KL}}\big(q(z)\,\Vert\,p_\theta(z\mid x)\big)')
    + deriv('Derivación de la identidad', '<p>Como ' + f(r'p_\theta(x) = p_\theta(x,z)/p_\theta(z\mid x)') + ' para todo ' + f('z') + ', tomando log y esperanza bajo ' + f('q') + ':</p>'
        + F(r'\log p_\theta(x) = \mathbb E_q\Big[\log\frac{p_\theta(x,z)}{p_\theta(z\mid x)}\Big] = \mathbb E_q\Big[\log\frac{p_\theta(x,z)}{q(z)}\Big] + \mathbb E_q\Big[\log\frac{q(z)}{p_\theta(z\mid x)}\Big].')
        + '<p>El primer término es la ELBO; separando ' + f(r'p_\theta(x,z)=p(z)p_\theta(x\mid z)') + ' queda "reconstrucción menos KL al prior". El segundo es una KL, que es ' + f(r'\ge0') + ': por eso la ELBO es una cota inferior, igual a ' + f(r'\log p(x)') + ' exactamente cuando ' + f('q') + ' es la posterior.</p>')
    + '<h3>PCA probabilístico</h3><p>Con ' + f(r'z\sim\mathcal N(0,I_k)') + ' y ' + f(r'x = Wz+\mu+\varepsilon') + ', ' + f(r'\varepsilon\sim\mathcal N(0,\sigma^2 I_d)') + ', todo es gaussiano:</p>'
    + F(r'x\sim\mathcal N(\mu,\ C),\quad C=WW^\top+\sigma^2 I,\qquad z\mid x\sim\mathcal N\big(M^{-1}W^\top(x-\mu),\ \sigma^2M^{-1}\big),\quad M=W^\top W+\sigma^2I_k.')
    + '<p>Tipping y Bishop (1999) mostraron que el EMV tiene forma cerrada: ' + f(r'\hat W = U_k(\Lambda_k-\sigma^2I)^{1/2}') + ' con los ' + f('k') + ' vectores y valores propios principales de la covarianza, y ' + f(r'\hat\sigma^2') + ' el promedio de los ' + f('d-k') + ' valores propios descartados. '
      'Es PCA, pero ahora con una verosimilitud: sirve para elegir ' + f('k') + ', detectar anomalías e imputar faltantes.</p>'
    + ojo('Cuando el decodificador es una red neuronal, la posterior ' + f(r'p_\theta(z\mid x)') + ' ya no tiene forma cerrada. Ahí entra la <b>inferencia variacional</b>: elegir ' + f('q') + ' de una familia simple (por ejemplo gaussianas diagonales) y maximizar la ELBO.'),
    Ej('<p>En el modelo ' + f(r'z\sim\mathcal N(0,1)') + ', ' + f(r'x\mid z\sim\mathcal N(z,\ 0{,}5^2)') + ', la posterior es gaussiana con media ' + f(r'x/(1+0{,}25)') + ' y varianza ' + f(r'0{,}25/1{,}25') + ', y ' + f(r'p(x)=\mathcal N(0,\ 1{,}25)') + '. '
       'Calcula con Monte Carlo (100.000 muestras de ' + f('q') + ', ' + c('rng = np.random.default_rng(0)') + ') la ELBO para ' + f('x=1') + ' con ' + f('q') + ' igual a la posterior y con ' + f(r'q=\mathcal N(0,1)') + ', y guarda ' + c('[elbo_posterior, elbo_prior, log p(x)]') + '.</p>',
       """from scipy import stats
x, s = 1.0, 0.5
def elbo(mq, sq, n=100_000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(mq, sq, n)
    logpxz = stats.norm.logpdf(x, z, s) + stats.norm.logpdf(z, 0, 1)
    logq = stats.norm.logpdf(z, mq, sq)
    return ...
m_post, s_post = x / 1.25, np.sqrt(0.25 / 1.25)
resultado = [elbo(m_post, s_post), elbo(0, 1), stats.norm.logpdf(x, 0, np.sqrt(1.25))]""",
       """from scipy import stats
x, s = 1.0, 0.5
def elbo(mq, sq, n=100_000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(mq, sq, n)
    logpxz = stats.norm.logpdf(x, z, s) + stats.norm.logpdf(z, 0, 1)
    logq = stats.norm.logpdf(z, mq, sq)
    return np.mean(logpxz - logq)
m_post, s_post = x / 1.25, np.sqrt(0.25 / 1.25)
resultado = [elbo(m_post, s_post), elbo(0, 1), stats.norm.logpdf(x, 0, np.sqrt(1.25))]""",
       'ELBO = promedio de log p(x, z) − log q(z) con z ~ q.', orden=True, pkgs='scipy'),
    '<p>Con ' + f('q') + ' igual a la posterior la ELBO coincide con ' + f(r'\log p(x)') + ' (salvo ruido); con el prior queda por debajo, y la diferencia es la KL a la posterior.</p>',
    Ej('<p>Ajusta PCA probabilístico con la fórmula cerrada a los dígitos (sin binarizar, ' + f('k=10') + '): ' + f(r'\hat\sigma^2') + ' es el promedio de los valores propios descartados de la covarianza (EMV, dividida por ' + f('n') + '). '
       'Guarda ' + c('[sigma2, fracción de varianza explicada por los 10 componentes]') + '.</p>',
       "dig = pd.read_csv('digitos.csv')\nX = dig.drop(columns='digito').to_numpy(float)\nk = 10\nS = np.cov(X.T, bias=True)\nvals = np.sort(np.linalg.eigvalsh(S))[::-1]\nsigma2 = ...\nexplicada = ...\nresultado = [sigma2, explicada]",
       "dig = pd.read_csv('digitos.csv')\nX = dig.drop(columns='digito').to_numpy(float)\nk = 10\nS = np.cov(X.T, bias=True)\nvals = np.sort(np.linalg.eigvalsh(S))[::-1]\nsigma2 = vals[k:].mean()\nexplicada = vals[:k].sum() / vals.sum()\nresultado = [sigma2, explicada]",
       'vals ya está de mayor a menor: los descartados son vals[k:].', orden=True),
    propuestos([
        ('Muestra que en PCA probabilístico la covarianza marginal es ' + f(r'WW^\top+\sigma^2 I') + '.',
         f(r'\mathrm{Cov}(x)=\mathrm{Cov}(Wz+\varepsilon) = W\,\mathrm{Cov}(z)W^\top + \sigma^2I = WW^\top+\sigma^2I') + ', usando independencia de ' + f('z') + ' y ' + f(r'\varepsilon') + '.'),
        ('Muestra que la ELBO también se escribe ' + f(r'\mathbb E_q[\log p(x,z)] + H(q)') + ', con ' + f('H') + ' la entropía. ¿Qué rol cumple la entropía al maximizar?',
         f(r'\mathbb E_q[\log p(x,z) - \log q] = \mathbb E_q[\log p(x,z)] - \mathbb E_q[\log q]') + ' y ' + f(r'-\mathbb E_q\log q = H(q)') + '. Sin ella, ' + f('q') + ' colapsaría a un punto (la moda de ' + f('p(x,z)') + '); la entropía la obliga a repartirse.'),
        ('¿Por qué no se puede simplemente maximizar ' + f(r'\log p_\theta(x)') + ' con descenso de gradiente cuando ' + f(r'p(x\mid z)') + ' es una red?',
         'Porque ' + f(r'p_\theta(x)=\int p(z)p_\theta(x\mid z)dz') + ' es una integral en muchas dimensiones sin forma cerrada; estimarla con muestras del prior tiene varianza enorme (casi ningún ' + f('z') + ' explica bien a ' + f('x') + ').'),
    ]),
    check([
        ('¿Cuándo la ELBO es igual a log p(x)?', 'Cuando q es exactamente la posterior p(z|x).'),
        ('¿Qué dos términos tiene la ELBO?', 'Reconstrucción esperada E_q[log p(x|z)] menos la KL de q al prior.'),
        ('¿Qué agrega PCA probabilístico a PCA?', 'Una verosimilitud: permite comparar k, detectar anomalías y manejar faltantes.'),
    ]),
])

# ============================================================ 5 VAE
l5 = Lec('vae', 'Autoencoders variacionales (VAE)', 'Codificador, decodificador, truco de reparametrización y la KL en forma cerrada', 'Intermedio', [
    ideas('Un VAE aprende a la vez un <b>decodificador</b> ' + f(r'p_\theta(x\mid z)') + ' y un <b>codificador</b> ' + f(r'q_\phi(z\mid x)') + ' que aproxima la posterior, maximizando la ELBO promedio.',
          'El truco de reparametrización ' + f(r'z=\mu+\sigma\odot\varepsilon') + ' permite pasar gradientes por el muestreo.',
          'Con prior ' + f(r'\mathcal N(0,I)') + ' y codificador gaussiano diagonal, la KL tiene forma cerrada.'),
    formula('Objetivo del VAE (por dato)', r'\mathcal L(\theta,\phi;x) = \mathbb E_{q_\phi(z\mid x)}\big[\log p_\theta(x\mid z)\big] - D_{\mathrm{KL}}\big(q_\phi(z\mid x)\,\Vert\,\mathcal N(0,I)\big)')
    + '<p>El codificador es una red que recibe ' + f('x') + ' y entrega ' + f(r'\mu_\phi(x)') + ' y ' + f(r'\log\sigma^2_\phi(x)') + ' (inferencia <b>amortizada</b>: una sola red para todos los datos, en vez de optimizar un ' + f('q') + ' por dato). '
      'El primer término castiga reconstruir mal; el segundo ordena el espacio latente cerca del prior, para poder muestrear ' + f(r'z\sim\mathcal N(0,I)') + ' y decodificar.</p>'
    + deriv('KL en forma cerrada (gaussiana diagonal vs normal estándar)', '<p>Las dimensiones son independientes, así que la KL es la suma de KL univariadas. Usando la fórmula de la lección 1 con ' + f(r'\mu_2=0,\sigma_2=1') + ':</p>'
        + F(r'D_{\mathrm{KL}}\big(\mathcal N(\mu,\mathrm{diag}(\sigma^2))\Vert\mathcal N(0,I)\big) = \sum_{j=1}^{k}\Big(-\log\sigma_j + \frac{\sigma_j^2+\mu_j^2}{2} - \frac12\Big) = \frac12\sum_{j=1}^k\big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\big).'))
    + deriv('El truco de reparametrización', '<p>Queremos ' + f(r'\nabla_\phi\,\mathbb E_{q_\phi(z)}[g(z)]') + '. La dependencia de ' + f(r'\phi') + ' está en la distribución, así que no se puede meter el gradiente adentro directamente. '
        'Pero si ' + f(r'z = \mu_\phi + \sigma_\phi\varepsilon') + ' con ' + f(r'\varepsilon\sim\mathcal N(0,1)') + ' fijo:</p>'
        + F(r'\nabla_\phi\,\mathbb E_{\varepsilon}\big[g(\mu_\phi+\sigma_\phi\varepsilon)\big] = \mathbb E_\varepsilon\big[g^\prime(\mu_\phi+\sigma_\phi\varepsilon)\,\nabla_\phi(\mu_\phi+\sigma_\phi\varepsilon)\big].')
        + '<p>Ahora la esperanza es sobre algo que no depende de ' + f(r'\phi') + ' y el gradiente pasa por ' + f('g') + ' con retropropagación normal. La alternativa sin reparametrizar (el estimador de la función score, ' + f(r'\mathbb E[g(z)\nabla_\phi\log q_\phi(z)]') + ') es insesgada pero tiene mucha más varianza.</p>')
    + ojo('<b>Colapso de la posterior:</b> si el decodificador es muy poderoso (por ejemplo autorregresivo), puede ignorar ' + f('z') + ' y la KL se va a cero: el VAE deja de usar el latente. Se mitiga con "KL annealing" (subir el peso de la KL de a poco) o con decodificadores más débiles. '
          'Y los VAE con decodificador gaussiano tienden a dar muestras <b>borrosas</b>: promediar bajo incertidumbre es lo que minimiza el error cuadrático.'),
    Ej('<p>Implementa la KL en forma cerrada para un lote de codificaciones (filas = datos, columnas = dimensiones latentes; el codificador entrega ' + c('logvar') + ') y guarda la KL de cada dato.</p>',
       "mu = np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 2.0]])\nlogvar = np.array([[0.0, 0.0], [-1.0, 0.5], [0.0, -2.0]])\ndef kl_normal_estandar(mu, logvar):\n    return ...\nresultado = kl_normal_estandar(mu, logvar)",
       "mu = np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 2.0]])\nlogvar = np.array([[0.0, 0.0], [-1.0, 0.5], [0.0, -2.0]])\ndef kl_normal_estandar(mu, logvar):\n    return 0.5 * np.sum(mu**2 + np.exp(logvar) - logvar - 1, axis=1)\nresultado = kl_normal_estandar(mu, logvar)",
       '0.5 · Σ_j (μ² + e^{logvar} − logvar − 1), sumando por fila.', orden=True),
    Ej('<p>Compara la varianza de dos estimadores del gradiente de ' + f(r'\mathbb E_{z\sim\mathcal N(\mu,1)}[z^2]') + ' respecto de ' + f(r'\mu') + ' en ' + f(r'\mu=1') + ' (el valor exacto es ' + f(r'2\mu=2') + '): '
       'reparametrización, ' + f(r'2(\mu+\varepsilon)') + ', y función score, ' + f(r'z^2(z-\mu)') + '. Usa las mismas 100.000 ' + f(r'\varepsilon') + ' (' + c('rng = np.random.default_rng(0)') + '). Guarda ' + c('[media_rep, var_rep, media_score, var_score]') + '.</p>',
       "rng = np.random.default_rng(0)\nmu = 1.0\neps = rng.normal(size=100_000)\nz = mu + eps\ng_rep = ...\ng_score = ...\nresultado = [g_rep.mean(), g_rep.var(), g_score.mean(), g_score.var()]",
       "rng = np.random.default_rng(0)\nmu = 1.0\neps = rng.normal(size=100_000)\nz = mu + eps\ng_rep = 2 * (mu + eps)\ng_score = z**2 * (z - mu)\nresultado = [g_rep.mean(), g_rep.var(), g_score.mean(), g_score.var()]",
       'd/dμ de (μ+ε)² es 2(μ+ε); el score de N(μ,1) es (z − μ).', orden=True, rt=0.001),
    '<p>Los dos estimadores son insesgados (medias cercanas a 2), pero la varianza del de la función score es varias veces mayor: necesitaría muchas más muestras para el mismo ruido.</p>',
    propuestos([
        ('Calcula la KL de ' + f(r'\mathcal N(\mu,\sigma^2)') + ' a ' + f(r'\mathcal N(0,1)') + ' para ' + f(r'(\mu,\sigma)=(0,1),\ (2,1),\ (0,0{,}1)') + '. ¿Qué castiga cada caso?',
         f('0') + '; ' + f(r'\tfrac12(4)=2') + ' (castiga alejarse del origen); ' + f(r'\tfrac12(0{,}01-\ln 0{,}01-1)\approx 1{,}81') + ' (castiga una varianza muy chica: codificaciones demasiado "seguras").'),
        ('Si el decodificador es ' + f(r'p(x\mid z)=\mathcal N(f_\theta(z),\ s^2I)') + ', muestra que el término de reconstrucción es, salvo constantes, ' + f(r'-\frac{1}{2s^2}\mathbb E_q\lVert x-f_\theta(z)\rVert^2') + '. ¿Qué papel juega ' + f('s') + '?',
         'El log de la gaussiana es ' + f(r'-\frac{d}{2}\log(2\pi s^2) - \frac{1}{2s^2}\lVert x-f_\theta(z)\rVert^2') + '. ' + f('s') + ' pesa la reconstrucción contra la KL: ' + f('s') + ' chico privilegia reconstruir (parecido a un autoencoder), grande privilegia el prior (muestras más genéricas). Es la idea del β-VAE.'),
        ('Explica por qué un autoencoder común (sin la KL) no sirve para generar muestreando ' + f(r'z\sim\mathcal N(0,I)') + '.',
         'Nada obliga a que los códigos de los datos llenen el espacio de forma parecida a ' + f(r'\mathcal N(0,I)') + ': entre y fuera de los códigos, el decodificador nunca se entrenó y produce basura.'),
    ]),
    check([
        ('¿Qué entrega el codificador de un VAE?', 'Los parámetros (μ y log σ²) de una distribución sobre z para cada x.'),
        ('¿Por qué se necesita reparametrizar?', 'Para poder derivar a través del muestreo con varianza baja.'),
        ('¿Qué es el colapso de la posterior?', 'Cuando el decodificador ignora z y la KL se va a cero.'),
    ]),
])

# ============================================================ 6 Flujos
l6 = Lec('flujos', 'Flujos normalizantes', 'Cambio de variable, log-determinante del jacobiano y capas de acoplamiento', 'Intermedio', [
    ideas('Un flujo transforma un ruido simple ' + f(r'z\sim\mathcal N(0,I)') + ' con una función invertible ' + f(r'x=f_\theta(z)') + '. La densidad de ' + f('x') + ' es exacta por la fórmula de cambio de variable.',
          'El costo está en el determinante del jacobiano: se diseñan capas cuyo jacobiano es triangular, así el determinante es el producto de la diagonal.',
          'Ventajas: verosimilitud exacta, muestreo e inferencia de ' + f('z') + ' directos. Límite: ' + f('z') + ' y ' + f('x') + ' deben tener la misma dimensión.'),
    formula('Cambio de variable', r'\log p_X(x) = \log p_Z\big(f^{-1}(x)\big) + \log\Big|\det\frac{\partial f^{-1}(x)}{\partial x}\Big| = \log p_Z(z) - \log\Big|\det\frac{\partial f(z)}{\partial z}\Big|')
    + deriv('De dónde sale (caso 1D)', '<p>Para ' + f('f') + ' creciente, ' + f(r'P(X\le x) = P(Z\le f^{-1}(x))') + '. Derivando con la regla de la cadena: ' + f(r'p_X(x) = p_Z(f^{-1}(x))\,\frac{d f^{-1}}{dx}') + '. '
        'Si ' + f('f') + ' es decreciente aparece un signo menos, de ahí el valor absoluto. En varias dimensiones, el jacobiano mide cuánto estira o encoge ' + f('f') + ' el volumen alrededor de cada punto: la probabilidad se conserva, así que la densidad se divide por ese factor.</p>')
    + '<p>Al componer capas ' + f(r'f = f_K\circ\cdots\circ f_1') + ', los log-determinantes se suman. Para que sea barato, cada capa tiene jacobiano triangular.</p>'
    + formula('Capa de acoplamiento afín (RealNVP)', r'x_{1:d} = z_{1:d},\qquad x_{d+1:D} = z_{d+1:D}\odot e^{s(z_{1:d})} + t(z_{1:d}),\qquad \log|\det J| = \sum_j s_j(z_{1:d})',
              f('s') + ' y ' + f('t') + ' pueden ser redes arbitrarias: no hace falta invertirlas, porque la inversa es ' + f(r'z_{d+1:D} = (x_{d+1:D}-t(x_{1:d}))\odot e^{-s(x_{1:d})}') + '.')
    + '<p>El jacobiano es triangular por bloques: la parte que se copia tiene la identidad y la que se transforma tiene ' + f(r'\mathrm{diag}(e^{s})') + '. Como una capa deja la primera mitad sin tocar, se alternan las mitades (o se permutan) entre capas.</p>'
    + ojo('Un flujo no puede cambiar la "topología": transformar una gaussiana (una sola masa) en una distribución con dos islas separadas exige estirar mucho una región, y el modelo pone algo de densidad en el puente entre las islas.'),
    Ej('<p>Un flujo afín en 1D: ' + f(r'x = a z + b') + ' con ' + f(r'z\sim\mathcal N(0,1)') + '. Escribe ' + c('log_densidad(x, a, b)') + ' con la fórmula de cambio de variable y guarda su valor para ' + f('x=[0, 1, 3]') + ' con ' + f('a=2, b=1') + ' (debe coincidir con la de ' + f(r'\mathcal N(1,4)') + ').</p>',
       "from scipy import stats\ndef log_densidad(x, a, b):\n    z = ...\n    return stats.norm.logpdf(z) - ...\nresultado = log_densidad(np.array([0.0, 1.0, 3.0]), 2.0, 1.0)",
       "from scipy import stats\ndef log_densidad(x, a, b):\n    z = (x - b) / a\n    return stats.norm.logpdf(z) - np.log(abs(a))\nresultado = log_densidad(np.array([0.0, 1.0, 3.0]), 2.0, 1.0)",
       'z = (x − b)/a y se resta log|a|.', orden=True, pkgs='scipy'),
    Ej('<p>Implementa una capa de acoplamiento afín en 2D con ' + f(r's(u)=\tanh(u)') + ' y ' + f(r't(u)=u^2') + ': ' + f(r'x_1=z_1') + ', ' + f(r'x_2 = z_2e^{s(z_1)}+t(z_1)') + '. '
       'Escribe la pasada directa (con su log-det) y la inversa. Guarda ' + c('[x, logdet, error de reconstrucción]') + ' para los puntos dados.</p>',
       """z = np.array([[0.5, -1.0], [-2.0, 0.3], [1.0, 1.0]])
s, t = np.tanh, np.square
def directa(z):
    x = z.copy()
    x[:, 1] = ...
    logdet = ...
    return x, logdet
def inversa(x):
    z = x.copy()
    z[:, 1] = ...
    return z
x, logdet = directa(z)
resultado = np.concatenate([x.ravel(), logdet, [np.abs(inversa(x) - z).max()]])""",
       """z = np.array([[0.5, -1.0], [-2.0, 0.3], [1.0, 1.0]])
s, t = np.tanh, np.square
def directa(z):
    x = z.copy()
    x[:, 1] = z[:, 1] * np.exp(s(z[:, 0])) + t(z[:, 0])
    logdet = s(z[:, 0])
    return x, logdet
def inversa(x):
    z = x.copy()
    z[:, 1] = (x[:, 1] - t(x[:, 0])) * np.exp(-s(x[:, 0]))
    return z
x, logdet = directa(z)
resultado = np.concatenate([x.ravel(), logdet, [np.abs(inversa(x) - z).max()]])""",
       'El log-det es s(z₁) (una sola dimensión transformada). La inversa usa x₁ = z₁.', orden=True, rt=-1e-9),
    propuestos([
        ('Calcula el jacobiano de la capa de acoplamiento 2D y verifica que su determinante es ' + f(r'e^{s(z_1)}') + '.',
         f(r'J = \begin{pmatrix}1 & 0\\ z_2 s^\prime(z_1)e^{s(z_1)} + t^\prime(z_1) & e^{s(z_1)}\end{pmatrix}') + ', triangular inferior: ' + f(r'\det J = e^{s(z_1)}') + '. El término fuera de la diagonal no importa.'),
        ('Un flujo lineal ' + f(r'x = Az') + ' con ' + f(r'A\in\mathbb R^{D\times D}') + ' general cuesta ' + f(r'O(D^3)') + ' por el determinante. ¿Cómo lo abarata la descomposición LU?',
         'Con ' + f('A=PLU') + ' (P permutación, L triangular con unos, U triangular), ' + f(r'\log|\det A| = \sum_i\log|U_{ii}|') + ': ' + f('O(D)') + '. Es la idea de las convoluciones 1×1 invertibles de Glow.'),
        ('¿Qué distribución de ' + f('x') + ' produce el flujo ' + f(r'x=e^{z}') + ' con ' + f(r'z\sim\mathcal N(0,1)') + '? Escribe su densidad.',
         'Log-normal: ' + f(r'p(x) = \frac{1}{x\sqrt{2\pi}}e^{-(\ln x)^2/2}') + ' para ' + f('x>0') + ', con ' + f(r'z=\ln x') + ' y ' + f(r'|dz/dx|=1/x') + '.'),
    ]),
    check([
        ('¿Por qué los flujos necesitan transformaciones invertibles?', 'Para calcular z = f⁻¹(x) y aplicar la fórmula de cambio de variable.'),
        ('¿Qué hace barato el log-det en una capa de acoplamiento?', 'Que el jacobiano es triangular: el determinante es el producto de la diagonal.'),
        ('¿Puede un flujo reducir la dimensión?', 'No: z y x deben tener la misma dimensión para que f sea biyectiva.'),
    ]),
])

# ============================================================ 7 GAN
l7 = Lec('gan', 'Redes generativas adversarias (GAN)', 'El juego minimax, el discriminador óptimo, Jensen–Shannon y sus problemas', 'Intermedio', [
    ideas('Un <b>generador</b> ' + f('G(z)') + ' transforma ruido en muestras; un <b>discriminador</b> ' + f('D(x)') + ' intenta distinguir reales de falsas. Se entrenan uno contra otro.',
          'Con el discriminador óptimo, el objetivo del generador es (salvo constantes) la divergencia de Jensen–Shannon entre los datos y el modelo.',
          'Las GAN dan muestras nítidas pero son difíciles de entrenar: inestabilidad y colapso de modos.'),
    formula('Juego de las GAN', r'\min_G\max_D\ V(D,G) = \mathbb E_{x\sim p_{\text{datos}}}\big[\log D(x)\big] + \mathbb E_{z\sim p(z)}\big[\log\big(1-D(G(z))\big)\big]')
    + deriv('El discriminador óptimo y la divergencia de Jensen–Shannon', '<p>Para ' + f('G') + ' fijo con densidad ' + f(r'p_g') + ', ' + f(r'V = \int\big[p_{\text{d}}(x)\log D(x) + p_g(x)\log(1-D(x))\big]dx') + '. '
        'Punto a punto, ' + f(r'a\log y + b\log(1-y)') + ' se maximiza en ' + f(r'y=\frac{a}{a+b}') + ':</p>' + F(r'D^*(x) = \frac{p_{\text{d}}(x)}{p_{\text{d}}(x)+p_g(x)}.')
        + '<p>Reemplazando y sumando y restando ' + f(r'\log 2') + ' en cada término:</p>'
        + F(r'V(D^*,G) = -\log 4 + D_{\mathrm{KL}}\Big(p_{\text{d}}\,\Big\Vert\,\tfrac{p_{\text{d}}+p_g}{2}\Big) + D_{\mathrm{KL}}\Big(p_g\,\Big\Vert\,\tfrac{p_{\text{d}}+p_g}{2}\Big) = -\log 4 + 2\,\mathrm{JS}(p_{\text{d}}\Vert p_g).')
        + '<p>Como ' + f(r'\mathrm{JS}\ge0') + ' con igualdad solo si ' + f(r'p_g=p_{\text{d}}') + ', el óptimo global del generador es reproducir los datos, y ahí ' + f(r'D^*=1/2') + ' en todas partes.</p>')
    + '<h3>Problemas y arreglos</h3><ul>'
      '<li><b>Gradientes que se apagan:</b> al inicio el discriminador gana fácil, ' + f(r'D(G(z))\approx 0') + ' y ' + f(r'\log(1-D(G(z)))') + ' es plano. Se usa la pérdida <b>no saturante</b> para el generador: maximizar ' + f(r'\log D(G(z))') + '.</li>'
      '<li><b>Soportes disjuntos:</b> si datos y modelo viven en regiones sin traslape, JS vale ' + f(r'\log 2') + ' constante y no da dirección. La <b>Wasserstein GAN</b> usa la distancia de transporte, que sí crece de forma suave con la separación.</li>'
      '<li><b>Colapso de modos:</b> el generador produce pocas variantes que engañan al discriminador, en vez de cubrir toda la distribución.</li></ul>'
    + formula('Divergencia de Jensen–Shannon', r'\mathrm{JS}(p\Vert q) = \tfrac12 D_{\mathrm{KL}}(p\Vert m) + \tfrac12 D_{\mathrm{KL}}(q\Vert m),\qquad m=\tfrac{p+q}{2},\qquad 0\le\mathrm{JS}\le\log 2')
    + ojo('Una GAN no entrega verosimilitud, así que no se puede comparar con la pérdida. Se evalúa con métricas sobre muestras (FID, precisión y recall) y mirándolas, siempre con datos que no se usaron para entrenar.'),
    Ej('<p>Para dos distribuciones discretas sobre 4 valores, calcula el discriminador óptimo ' + f(r'D^*') + ', el valor ' + f(r'V(D^*,G)') + ' y ' + f(r'-\log 4 + 2\,\mathrm{JS}') + '. Guarda ' + c('[D_opt, V, -log4 + 2 JS]') + ' (los dos últimos deben coincidir).</p>',
       """p_datos = np.array([0.1, 0.4, 0.4, 0.1])
p_g = np.array([0.25, 0.25, 0.25, 0.25])
def kl(p, q):
    return np.sum(p * np.log(p / q))
D_opt = ...
V = np.sum(p_datos * np.log(D_opt)) + np.sum(p_g * np.log(1 - D_opt))
m = (p_datos + p_g) / 2
js = ...
resultado = np.concatenate([D_opt, [V, -np.log(4) + 2 * js]])""",
       """p_datos = np.array([0.1, 0.4, 0.4, 0.1])
p_g = np.array([0.25, 0.25, 0.25, 0.25])
def kl(p, q):
    return np.sum(p * np.log(p / q))
D_opt = p_datos / (p_datos + p_g)
V = np.sum(p_datos * np.log(D_opt)) + np.sum(p_g * np.log(1 - D_opt))
m = (p_datos + p_g) / 2
js = 0.5 * kl(p_datos, m) + 0.5 * kl(p_g, m)
resultado = np.concatenate([D_opt, [V, -np.log(4) + 2 * js]])""",
       'D* = p_datos / (p_datos + p_g); JS = ½KL(p‖m) + ½KL(q‖m).', orden=True),
    Ej('<p>Problema de los soportes disjuntos: datos en el punto 0 y generador en el punto ' + f(r'\theta') + ' (distribuciones discretas en una grilla). Calcula JS (en nats) y la distancia de Wasserstein-1 (que en este caso es ' + f(r'|\theta|') + ') para ' + f(r'\theta') + ' = 0,5, 1, 2 y 4. '
       'Guarda ' + c('[lista_js, lista_w]') + '. JS no cambia: no le dice al generador hacia dónde moverse.</p>',
       """grilla = np.arange(-1, 5.01, 0.5)
def punto(v):
    p = np.full(len(grilla), 1e-12); p[np.argmin(np.abs(grilla - v))] = 1.0
    return p / p.sum()
def kl(p, q):
    return np.sum(p * np.log(p / q))
def js(p, q):
    m = (p + q) / 2
    return ...
thetas = [0.5, 1, 2, 4]
resultado = [[js(punto(0), punto(t)) for t in thetas], [abs(t) for t in thetas]]""",
       """grilla = np.arange(-1, 5.01, 0.5)
def punto(v):
    p = np.full(len(grilla), 1e-12); p[np.argmin(np.abs(grilla - v))] = 1.0
    return p / p.sum()
def kl(p, q):
    return np.sum(p * np.log(p / q))
def js(p, q):
    m = (p + q) / 2
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
thetas = [0.5, 1, 2, 4]
resultado = [[js(punto(0), punto(t)) for t in thetas], [abs(t) for t in thetas]]""",
       'La misma JS del ejercicio anterior.', orden=True, rt=0.001),
    propuestos([
        ('Demuestra que ' + f(r'a\log y + b\log(1-y)') + ' con ' + f('a,b>0') + ' tiene su máximo en ' + f(r'y = a/(a+b)') + ' en ' + f('(0,1)') + '.',
         'Derivando: ' + f(r'a/y - b/(1-y)=0\Rightarrow a(1-y)=by\Rightarrow y=a/(a+b)') + '. La segunda derivada ' + f(r'-a/y^2-b/(1-y)^2<0') + ': es un máximo.'),
        ('Compara los gradientes de ' + f(r'\log(1-D)') + ' y de ' + f(r'-\log D') + ' respecto de los logits del discriminador ' + f(r'D=\sigma(u)') + ' cuando ' + f(r'D\approx0') + '. ¿Por qué la pérdida no saturante ayuda al generador?',
         f(r'\frac{d}{du}\log(1-\sigma(u)) = -\sigma(u)\approx0') + ' cuando ' + f(r'D\approx0') + ': casi no hay gradiente. ' + f(r'\frac{d}{du}(-\log\sigma(u)) = -(1-\sigma(u))\approx -1') + ': gradiente fuerte justo cuando el generador lo hace mal.'),
        ('Explica con la asimetría de la KL por qué una GAN tiende a colapsar modos y un VAE a dar muestras borrosas.',
         'El generador, en la práctica, se parece a minimizar una divergencia del tipo ' + f(r'D(p_g\Vert p_{\text{d}})') + ' (castiga muestras irreales, no modos faltantes): elige pocos modos nítidos. El VAE maximiza verosimilitud, que es ' + f(r'D(p_{\text{d}}\Vert p_g)') + ': debe cubrir todo y reparte masa entre modos.'),
    ]),
    check([
        ('¿Cuánto vale D* cuando el generador es perfecto?', '1/2 en todas partes: no puede distinguir.'),
        ('¿Qué divergencia minimiza implícitamente la GAN original?', 'La de Jensen–Shannon (con el discriminador óptimo).'),
        ('¿Por qué no se reporta la verosimilitud de una GAN?', 'Porque su densidad es implícita: no se puede evaluar p(x).'),
    ]),
])

# ============================================================ 8 Difusión
DIF = """T = 1000
betas = np.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_bar = np.cumprod(alphas)
"""
l8 = Lec('difusion', 'Modelos de difusión', 'Agregar ruido paso a paso, la fórmula cerrada y aprender a predecir el ruido', 'Avanzado', [
    ideas('El proceso <b>hacia adelante</b> agrega ruido gaussiano en ' + f('T') + ' pasos hasta destruir la imagen; el modelo aprende el proceso <b>hacia atrás</b>, quitando ruido de a poco.',
          'Gracias a que todo es gaussiano, ' + f(r'x_t') + ' se obtiene de ' + f(r'x_0') + ' en un solo salto, y entrenar se reduce a predecir el ruido que se agregó.',
          'Generar exige muchos pasos de la red: es la gran desventaja frente a VAE y GAN.'),
    formula('Proceso hacia adelante', r'q(x_t\mid x_{t-1}) = \mathcal N\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_tI\big),\qquad q(x_t\mid x_0) = \mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)',
            'Con ' + f(r'\alpha_t = 1-\beta_t') + ' y ' + f(r'\bar\alpha_t = \prod_{s\le t}\alpha_s') + '. Equivale a ' + f(r'x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon') + ', ' + f(r'\varepsilon\sim\mathcal N(0,I)') + '.')
    + deriv('Derivación del salto directo', '<p>Por inducción. Para ' + f('t=1') + ' es la definición. Si ' + f(r'x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_1') + ', entonces</p>'
        + F(r'x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{1-\alpha_t}\,\varepsilon_2 = \sqrt{\bar\alpha_t}\,x_0 + \underbrace{\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\varepsilon_1 + \sqrt{1-\alpha_t}\,\varepsilon_2}_{\text{suma de gaussianas independientes}}.')
        + '<p>La suma tiene varianza ' + f(r'\alpha_t(1-\bar\alpha_{t-1}) + 1-\alpha_t = 1-\alpha_t\bar\alpha_{t-1} = 1-\bar\alpha_t') + ', así que es ' + f(r'\sqrt{1-\bar\alpha_t}\,\varepsilon') + '. Al final ' + f(r'\bar\alpha_T\approx0') + ' y ' + f(r'x_T') + ' es casi ruido puro.</p>')
    + formula('Objetivo simplificado (DDPM)', r'\mathcal L = \mathbb E_{t,\,x_0,\,\varepsilon}\Big[\big\lVert \varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\ t\big)\big\rVert^2\Big]',
              'Ho et al. (2020) derivan esto de la ELBO (con pesos que se simplifican). Se entrena eligiendo un ' + f('t') + ' al azar por ejemplo: no hay que recorrer la cadena.')
    + '<p>Si la red predice bien el ruido, se puede estimar la imagen limpia: ' + f(r'\hat x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta\big)/\sqrt{\bar\alpha_t}') + '. Muestrear es partir de ' + f(r'x_T\sim\mathcal N(0,I)') + ' y aplicar ' + f('T') + ' pasos:</p>'
    + F(r'x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\Big) + \sigma_t\,\xi,\qquad \xi\sim\mathcal N(0,I).')
    + formula('Relación señal-ruido', r'\mathrm{SNR}(t) = \frac{\bar\alpha_t}{1-\bar\alpha_t}', 'Decrece con ' + f('t') + '. Muchos trabajos describen y diseñan el calendario de ruido a través de la SNR.')
    + ojo('Los modelos de difusión entrenados con millones de imágenes pueden reproducir casi exactamente algunas del entrenamiento (memorización). Es un problema de privacidad y de derechos: hay que evaluarlo, no suponer que no pasa.'),
    Ej('<p>Con el calendario lineal de la celda, guarda ' + c('[alpha_bar en t=1, 250, 500, 1000]') + ' (índices 0, 249, 499 y 999) y el primer ' + f('t') + ' (contando desde 1) en que la SNR baja de 1.</p>',
       DIF + "puntos = ...\nsnr = alpha_bar / (1 - alpha_bar)\nt_cruce = ...\nresultado = puntos + [t_cruce]",
       DIF + "puntos = list(alpha_bar[[0, 249, 499, 999]])\nsnr = alpha_bar / (1 - alpha_bar)\nt_cruce = int(np.argmax(snr < 1)) + 1\nresultado = puntos + [t_cruce]",
       'np.argmax(snr < 1) da el primer índice donde se cumple; súmale 1.', orden=True),
    Ej('<p>Verifica el salto directo: con 50.000 escalares ' + f(r'x_0=2') + ', aplica 300 pasos del proceso hacia adelante uno a uno y compara media y varianza de ' + f(r'x_{300}') + ' con ' + f(r'\sqrt{\bar\alpha_{300}}\,x_0') + ' y ' + f(r'1-\bar\alpha_{300}') + '. '
       'Usa ' + c('rng = np.random.default_rng(0)') + '. Guarda ' + c('[media_sim, var_sim, media_teo, var_teo]') + '.</p>',
       DIF + "rng = np.random.default_rng(0)\nx = np.full(50_000, 2.0)\nfor t in range(300):\n    x = ...\nresultado = [x.mean(), x.var(), np.sqrt(alpha_bar[299]) * 2.0, 1 - alpha_bar[299]]",
       DIF + "rng = np.random.default_rng(0)\nx = np.full(50_000, 2.0)\nfor t in range(300):\n    x = np.sqrt(1 - betas[t]) * x + np.sqrt(betas[t]) * rng.normal(size=x.shape)\nresultado = [x.mean(), x.var(), np.sqrt(alpha_bar[299]) * 2.0, 1 - alpha_bar[299]]",
       'Cada paso: √(1 − β_t)·x + √β_t·ruido.', orden=True, rt=0.001),
    Ej('<p>Si conocieras el ruido exacto, la fórmula de ' + f(r'\hat x_0') + ' recupera la imagen. Toma la primera imagen de dígitos escalada a ' + f('[-1,1]') + ', genera ' + f(r'x_t') + ' con ' + f('t=600') + ' (' + c('rng = np.random.default_rng(1)') + ') y recupera ' + f(r'\hat x_0') + '. '
       'Guarda ' + c('[error_max con el ruido exacto, error_max si la red se equivoca en 10 % (usa 0.9·ε)]') + '.</p>',
       DIF + "dig = pd.read_csv('digitos.csv')\nx0 = dig.drop(columns='digito').to_numpy(float)[0] / 8 - 1\nrng = np.random.default_rng(1)\neps = rng.normal(size=x0.shape)\nab = alpha_bar[599]\nxt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps\ndef x0_hat(xt, eps_pred):\n    return ...\nresultado = [np.abs(x0_hat(xt, eps) - x0).max(), np.abs(x0_hat(xt, 0.9 * eps) - x0).max()]",
       DIF + "dig = pd.read_csv('digitos.csv')\nx0 = dig.drop(columns='digito').to_numpy(float)[0] / 8 - 1\nrng = np.random.default_rng(1)\neps = rng.normal(size=x0.shape)\nab = alpha_bar[599]\nxt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps\ndef x0_hat(xt, eps_pred):\n    return (xt - np.sqrt(1 - ab) * eps_pred) / np.sqrt(ab)\nresultado = [np.abs(x0_hat(xt, eps) - x0).max(), np.abs(x0_hat(xt, 0.9 * eps) - x0).max()]",
       'x̂₀ = (x_t − √(1 − ᾱ_t)·ε̂) / √ᾱ_t.', orden=True, rt=-1e-6),
    '<p>Un error de 10 % en el ruido produce un error grande en ' + f(r'\hat x_0') + ' cuando ' + f('t') + ' es alto (se divide por ' + f(r'\sqrt{\bar\alpha_t}') + ', que es chico). Por eso se generan muchos pasos pequeños en vez de un salto.</p>',
    propuestos([
        ('Con ' + f(r'\beta_t') + ' constante igual a ' + f(r'\beta') + ', escribe ' + f(r'\bar\alpha_t') + ' en forma cerrada y calcula cuántos pasos hacen falta para que ' + f(r'\bar\alpha_t<0{,}01') + ' con ' + f(r'\beta=0{,}01') + '.',
         f(r'\bar\alpha_t=(1-\beta)^t') + '. ' + f(r't > \ln 0{,}01/\ln 0{,}99\approx 458{,}2') + ': 459 pasos.'),
        ('Muestra que, dado ' + f('x_t') + ' y ' + f('x_0') + ', predecir el ruido ' + f(r'\varepsilon') + ' y predecir ' + f('x_0') + ' son equivalentes, y que el error cuadrático en ' + f(r'x_0') + ' es ' + f(r'\frac{1-\bar\alpha_t}{\bar\alpha_t}') + ' veces el error en ' + f(r'\varepsilon') + '.',
         'De ' + f(r'x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon') + ', ' + f(r'\hat x_0 - x_0 = -\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}(\hat\varepsilon-\varepsilon)') + '. Al cuadrado aparece el factor ' + f(r'(1-\bar\alpha_t)/\bar\alpha_t = 1/\mathrm{SNR}') + '.'),
        ('Generar una imagen con 1.000 pasos usando una red de ' + f(r'10^{9}') + ' operaciones por pasada, ¿cuántas operaciones son? ¿Por qué se buscan muestreadores de pocos pasos (DDIM, destilación)?',
         f(r'10^{12}') + ' operaciones por imagen, mil veces una GAN o un VAE con la misma red. Reducir a 20–50 pasos baja el costo 20 a 50 veces con poca pérdida de calidad.'),
    ]),
    check([
        ('¿Por qué no hay que recorrer toda la cadena para entrenar?', 'Porque q(x_t|x₀) tiene forma cerrada: se salta directo a cualquier t.'),
        ('¿Qué predice la red en DDPM?', 'El ruido ε que se agregó a x₀ para obtener x_t.'),
        ('¿Qué pasa con la SNR cuando t crece?', 'Baja: hay cada vez menos señal y más ruido.'),
    ]),
])

# ============================================================ 9 Score
l9 = Lec('score', 'Funciones score y dinámica de Langevin', 'Aprender el gradiente del log de la densidad y muestrear siguiéndolo', 'Avanzado', [
    ideas('El <b>score</b> de una densidad es ' + f(r's(x)=\nabla_x\log p(x)') + ': apunta hacia donde la densidad crece. No depende de la constante de normalización.',
          'Con el score se puede muestrear usando <b>dinámica de Langevin</b>: subir por el gradiente más un poco de ruido.',
          'Predecir el ruido en difusión es, salvo un factor, estimar el score de los datos con ruido: difusión y modelos de score son dos vistas de lo mismo.'),
    formula('Dinámica de Langevin', r'x_{k+1} = x_k + \frac{\eta}{2}\,\nabla_x\log p(x_k) + \sqrt{\eta}\,\xi_k,\qquad \xi_k\sim\mathcal N(0,I)',
            'Con ' + f(r'\eta\to0') + ' y muchos pasos, la distribución de ' + f(r'x_k') + ' converge a ' + f('p') + '. El término de ruido es lo que evita que todo caiga en la moda.')
    + '<p>Como ' + f(r'\nabla_x\log\frac{\tilde p(x)}{Z} = \nabla_x\log\tilde p(x)') + ', basta conocer la densidad salvo constante: por eso los modelos basados en energía (' + f(r'p\propto e^{-E(x)}') + ') y los modelos de score evitan calcular ' + f('Z') + '.</p>'
    + deriv('Por qué predecir el ruido es estimar el score', '<p>Para ' + f(r'x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon') + ', la densidad condicional es gaussiana y su score es</p>'
        + F(r'\nabla_{x_t}\log q(x_t\mid x_0) = -\frac{x_t-\sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t} = -\frac{\varepsilon}{\sqrt{1-\bar\alpha_t}}.')
        + '<p>El <b>score matching con eliminación de ruido</b> (Vincent, 2011) muestra que minimizar ' + f(r'\mathbb E\lVert s_\theta(x_t)-\nabla\log q(x_t\mid x_0)\rVert^2') + ' tiene el mismo óptimo que aproximar el score de la marginal ' + f(r'q(x_t)') + '. '
          'Así, ' + f(r's_\theta(x_t,t) = -\varepsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}') + ': la red de DDPM es un estimador del score.</p>')
    + ojo('En regiones con pocos datos el score estimado es malo, y Langevin desde un punto al azar empieza justo ahí. Por eso se usan varios niveles de ruido: con mucho ruido la distribución "llena" el espacio y el score es fácil de estimar, y se va bajando el ruido de a poco (la misma idea de la difusión).'),
    Ej('<p>Score de una mezcla de dos gaussianas en 1D: ' + f(r'p=\tfrac12\mathcal N(-2,0{,}5^2)+\tfrac12\mathcal N(2,0{,}5^2)') + '. Escribe ' + c('score(x)') + ' (la derivada del log de la densidad, combinando los scores de cada componente con sus responsabilidades) y guárdalo en ' + f('x = -3, -2, 0, 1, 2') + '.</p>',
       """from scipy import stats
mus, s = np.array([-2.0, 2.0]), 0.5
def score(x):
    x = np.asarray(x, float)[:, None]
    dens = 0.5 * stats.norm.pdf(x, mus, s)
    resp = dens / dens.sum(axis=1, keepdims=True)
    return ...
resultado = score([-3, -2, 0, 1, 2])""",
       """from scipy import stats
mus, s = np.array([-2.0, 2.0]), 0.5
def score(x):
    x = np.asarray(x, float)[:, None]
    dens = 0.5 * stats.norm.pdf(x, mus, s)
    resp = dens / dens.sum(axis=1, keepdims=True)
    return np.sum(resp * (-(x - mus) / s**2), axis=1)
resultado = score([-3, -2, 0, 1, 2])""",
       'El score de cada gaussiana es −(x − μ)/s²; se pondera por la responsabilidad y se suma.', orden=True, pkgs='scipy'),
    Ej('<p>Muestrea con Langevin: 5.000 partículas que parten en ' + f(r'\mathcal N(0,3^2)') + ', 1.000 pasos con ' + f(r'\eta=0{,}01') + ' (' + c('rng = np.random.default_rng(0)') + '; primero las partículas iniciales y luego un ruido por paso). '
       'Guarda ' + c('[fracción de partículas con x > 0, desviación estándar final]') + ': deberían ser cercanas a 0,5 y a ' + f(r'\sqrt{4+0{,}25}\approx2{,}06') + '.</p>',
       """from scipy import stats
mus, s = np.array([-2.0, 2.0]), 0.5
def score(x):
    x = np.asarray(x, float)[:, None]
    dens = 0.5 * stats.norm.pdf(x, mus, s)
    resp = dens / dens.sum(axis=1, keepdims=True)
    return np.sum(resp * (-(x - mus) / s**2), axis=1)
rng = np.random.default_rng(0)
x = rng.normal(0, 3, 5000)
eta = 0.01
for _ in range(1000):
    x = ...
resultado = [(x > 0).mean(), x.std()]""",
       """from scipy import stats
mus, s = np.array([-2.0, 2.0]), 0.5
def score(x):
    x = np.asarray(x, float)[:, None]
    dens = 0.5 * stats.norm.pdf(x, mus, s)
    resp = dens / dens.sum(axis=1, keepdims=True)
    return np.sum(resp * (-(x - mus) / s**2), axis=1)
rng = np.random.default_rng(0)
x = rng.normal(0, 3, 5000)
eta = 0.01
for _ in range(1000):
    x = x + eta / 2 * score(x) + np.sqrt(eta) * rng.normal(size=x.shape)
resultado = [(x > 0).mean(), x.std()]""",
       'x + (η/2)·score(x) + √η·ruido.', orden=True, rt=0.001, pkgs='scipy'),
    propuestos([
        ('Calcula el score de ' + f(r'\mathcal N(\mu,\Sigma)') + ' y muestra que Langevin con ese score y ' + f(r'\eta') + ' chico tiene como distribución estacionaria (aproximada) a esa misma gaussiana en 1D.',
         f(r'\nabla\log p = -\Sigma^{-1}(x-\mu)') + '. En 1D: ' + f(r'x_{k+1}-\mu = (1-\frac{\eta}{2\sigma^2})(x_k-\mu)+\sqrt\eta\xi') + '. Estacionaria con ' + f(r'v = (1-\frac{\eta}{2\sigma^2})^2v + \eta') + ', o sea ' + f(r'v=\frac{\eta}{1-(1-\eta/2\sigma^2)^2}\to\sigma^2') + ' cuando ' + f(r'\eta\to0') + '.'),
        ('¿Por qué Langevin sin ruido (' + f(r'x_{k+1}=x_k+\frac\eta2\nabla\log p') + ') no muestrea ' + f('p') + '?', 'Es ascenso de gradiente: todas las partículas terminan en máximos locales (modos), sin la dispersión de la distribución.'),
        ('Con la relación entre score y ruido, ¿qué valor tiene el score estimado si la red predice ' + f(r'\varepsilon_\theta=0{,}6') + ' con ' + f(r'\bar\alpha_t=0{,}64') + '?',
         f(r's = -0{,}6/\sqrt{1-0{,}64} = -0{,}6/0{,}6 = -1') + '.'),
    ]),
    check([
        ('¿Por qué el score no necesita la constante de normalización?', 'Porque el gradiente del log de una constante es cero.'),
        ('¿Qué papel cumple el ruido en Langevin?', 'Hace que las partículas exploren y se repartan según p, en vez de caer todas en la moda.'),
        ('¿Qué relación hay entre DDPM y los modelos de score?', 'La red que predice el ruido es, salvo un factor −1/√(1 − ᾱ_t), una estimación del score.'),
    ]),
])

# ============================================================ 10 Evaluación
l10 = Lec('evaluar-gen', 'Evaluar modelos generativos', 'Verosimilitud, FID, precisión y recall, y memorización', 'Avanzado', [
    ideas('No hay una sola métrica: la verosimilitud mide qué tan bien el modelo explica datos nuevos, el FID qué tan parecidas son las muestras a los datos, y precisión y recall separan calidad de diversidad.',
          'Todas se calculan con datos de prueba. Además hay que revisar <b>memorización</b>: muestras que copian el entrenamiento.'),
    formula('Distancia de Fréchet entre gaussianas (base del FID)', r'd^2 = \lVert\mu_1-\mu_2\rVert^2 + \mathrm{tr}\Big(\Sigma_1+\Sigma_2-2\big(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\big)^{1/2}\Big)',
            'El FID ajusta una gaussiana a las características (de una red preentrenada) de imágenes reales y otra a las generadas, y calcula esta distancia. Más bajo es mejor.')
    + '<p>En 1D la fórmula queda ' + f(r'(\mu_1-\mu_2)^2 + (\sigma_1-\sigma_2)^2') + '. Es la distancia de Wasserstein-2 entre gaussianas: mira medias y "formas".</p>'
    + '<h3>Precisión y recall de distribuciones</h3><p><b>Precisión</b>: qué fracción de las muestras generadas cae en la región de los datos reales (calidad). <b>Recall</b>: qué fracción de los datos reales queda cubierta por la región de las generadas (diversidad). '
      'Una versión práctica (Kynkäänniemi et al., 2019) aproxima cada región con bolas alrededor de cada punto, de radio igual a la distancia a su ' + f('k') + '-ésimo vecino.</p>'
    + tabla(['síntoma', 'precisión', 'recall', 'típico de'], [['muestras nítidas pero repetidas', 'alta', 'baja', 'colapso de modos (GAN)'], ['muestras variadas pero borrosas', 'baja', 'alta', 'VAE']])
    + '<h3>Memorización</h3><p>Para cada muestra generada, busca su vecino más cercano en el <b>entrenamiento</b> y compáralo con la distancia típica entre datos de prueba y entrenamiento. Muestras mucho más cerca del entrenamiento que un dato de prueba sugieren copia.</p>'
    + ojo('El FID depende del número de muestras (está sesgado con pocas) y de la red de características. Solo se comparan FID calculados igual: misma red, misma cantidad de muestras y mismo conjunto de referencia.'),
    Ej('<p>Implementa la distancia de Fréchet entre dos gaussianas (usa ' + c('scipy.linalg.sqrtm') + ' y toma la parte real) y calcula la distancia entre los dígitos reales de prueba (imágenes 1.400 en adelante) y dos "modelos": el modelo de píxeles independientes (muestras de Bernoulli con ' + f(r'\theta') + ' de entrenamiento) y los propios datos de entrenamiento. '
       'Trabaja sobre los dígitos binarizados y con ' + c('rng = np.random.default_rng(0)') + '. Guarda ' + c('[d2_independiente, d2_entrenamiento]') + '.</p>',
       DIG + """from scipy.linalg import sqrtm
tr, te = X[:1400], X[1400:]
def frechet(A, B):
    m1, m2 = A.mean(axis=0), B.mean(axis=0)
    S1, S2 = np.cov(A.T), np.cov(B.T)
    r = sqrtm(sqrtm(S1) @ S2 @ sqrtm(S1)).real
    return ...
rng = np.random.default_rng(0)
theta = tr.mean(axis=0)
muestras = (rng.random((1400, 64)) < theta).astype(int)
resultado = [frechet(te, muestras), frechet(te, tr)]""",
       DIG + """from scipy.linalg import sqrtm
tr, te = X[:1400], X[1400:]
def frechet(A, B):
    m1, m2 = A.mean(axis=0), B.mean(axis=0)
    S1, S2 = np.cov(A.T), np.cov(B.T)
    r = sqrtm(sqrtm(S1) @ S2 @ sqrtm(S1)).real
    return np.sum((m1 - m2) ** 2) + np.trace(S1 + S2 - 2 * r)
rng = np.random.default_rng(0)
theta = tr.mean(axis=0)
muestras = (rng.random((1400, 64)) < theta).astype(int)
resultado = [frechet(te, muestras), frechet(te, tr)]""",
       '‖m1 − m2‖² + tr(S1 + S2 − 2r).', orden=True, rt=0.01, pkgs='scipy'),
    '<p>El modelo independiente acierta las medias de cada píxel pero no sus correlaciones (la forma del dígito): por eso su distancia es mucho mayor que la de los datos reales de entrenamiento.</p>',
    Ej('<p>Convierte unidades: un modelo de imágenes de ' + f(r'32\times32\times3') + ' valores tiene log-verosimilitud promedio de ' + f(r'-6{.}500') + ' nats por imagen en la prueba. Guarda sus bits por dimensión.</p>',
       "D = 32 * 32 * 3\nlog_nats = -6500\nresultado = ...", "D = 32 * 32 * 3\nlog_nats = -6500\nresultado = -log_nats / (D * np.log(2))",
       'bpd = −log p / (D · ln 2).'),
    propuestos([
        ('Muestra que en 1D la distancia de Fréchet entre ' + f(r'\mathcal N(\mu_1,\sigma_1^2)') + ' y ' + f(r'\mathcal N(\mu_2,\sigma_2^2)') + ' es ' + f(r'(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2') + '.',
         'Con escalares, ' + f(r'(\sigma_1\sigma_2^2\sigma_1)^{1/2} = \sigma_1\sigma_2') + ', y la traza da ' + f(r'\sigma_1^2+\sigma_2^2-2\sigma_1\sigma_2 = (\sigma_1-\sigma_2)^2') + '.'),
        ('Un modelo copia exactamente 100 imágenes del entrenamiento y las devuelve al azar. ¿Qué precisión, recall y FID esperarías? ¿Qué detectaría el chequeo de memorización?',
         'Precisión alta (son imágenes reales), recall bajo (100 imágenes cubren poco), FID moderado o alto por la falta de diversidad. El chequeo de vecino más cercano encontraría distancia cero al entrenamiento: memorización evidente.'),
        ('Diseña una evaluación honesta para un generador de datos tabulares sintéticos que se usará para compartir datos de salud sin exponer personas.',
         'Separar entrenamiento y prueba; medir fidelidad (distribuciones marginales y correlaciones contra la prueba); utilidad (entrenar un modelo con sintéticos y evaluarlo en datos reales de prueba); privacidad (distancia al registro real más cercano comparada con la de la prueba, ataques de pertenencia); y revisar subgrupos pequeños, donde es más fácil reidentificar.'),
    ]),
    check([
        ('¿Qué mide el recall de un modelo generativo?', 'Qué parte de la variedad de los datos reales logra cubrir.'),
        ('¿Por qué el FID usa una red preentrenada?', 'Para comparar en un espacio de características con sentido visual en vez de píxeles crudos.'),
        ('¿Cómo se detecta memorización?', 'Comparando la distancia de cada muestra a su vecino más cercano del entrenamiento con la de datos de prueba.'),
    ]),
])

lc = Lec('controles-gen', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones. Intenta resolverlos en papel antes de abrir la pauta.</p>',
    control('Problema 1: EM a mano',
        '<p>Datos en 1D: ' + f(r'x=\{0,\ 1,\ 9,\ 10\}') + '. Mezcla de dos gaussianas con varianzas fijas iguales a 1 y ' + f(r'\pi=(0{,}5;0{,}5)') + ' fijos. Partida: ' + f(r'\mu_1=1,\ \mu_2=8') + '.</p>'
        '<ol type="a"><li>Calcula las responsabilidades ' + f(r'\gamma_{i1}') + ' (puedes aproximar ' + f(r'e^{-a}\approx 0') + ' si ' + f('a>20') + ').</li><li>Haz un paso M para ' + f(r'\mu_1,\mu_2') + '.</li><li>¿Converge? ¿A qué?</li></ol>',
        '<ol type="a"><li>' + f(r'\gamma_{i1} = \frac{1}{1+e^{-[(x_i-\mu_2)^2-(x_i-\mu_1)^2]/2}}') + '. Para ' + f('x=0') + ': exponente ' + f('-(64-1)/2') + ' → ' + f(r'\gamma\approx1') + '. Para ' + f('x=1') + ': ' + f('-(49-0)/2') + ' → 1. Para ' + f('x=9') + ': ' + f('-(1-64)/2 = 31{,}5') + ' → ' + f(r'\gamma_{31}\approx e^{-31{,}5}\approx0') + '. Para ' + f('x=10') + ': ' + f(r'\approx0') + '.</li>'
        '<li>' + f(r'\mu_1 = (0+1)/2 = 0{,}5') + ', ' + f(r'\mu_2=(9+10)/2=9{,}5') + '.</li><li>En el paso siguiente las responsabilidades no cambian (los grupos están muy separados): ya convergió a ' + f(r'\mu=(0{,}5;\ 9{,}5)') + '.</li></ol>'),
    control('Problema 2: un VAE de una dimensión',
        '<p>El codificador entrega ' + f(r'\mu=1') + ' y ' + f(r'\log\sigma^2=-2') + ' para un dato. El decodificador es ' + f(r'p(x\mid z)=\mathcal N(2z,\ 1)') + ' y el dato es ' + f('x=2{,}5') + '.</p>'
        '<ol type="a"><li>Calcula la KL al prior ' + f(r'\mathcal N(0,1)') + '.</li><li>Calcula exacto ' + f(r'\mathbb E_q[\log p(x\mid z)]') + ' usando ' + f(r'\mathbb E_q[(x-2z)^2] = (x-2\mu)^2 + 4\sigma^2') + '.</li><li>Calcula la ELBO. ¿Es mayor o menor que ' + f(r'\log p(x)') + '?</li></ol>',
        '<ol type="a"><li>' + f(r'\sigma^2=e^{-2}\approx0{,}135') + ': ' + f(r'\tfrac12(1+0{,}135-(-2)-1)=1{,}068') + '.</li>'
        '<li>' + f(r'\mathbb E[(x-2z)^2] = 0{,}25+0{,}541=0{,}791') + ', y ' + f(r'\mathbb E_q\log p = -\tfrac12\ln(2\pi) - \tfrac12(0{,}791)\approx -0{,}919-0{,}396=-1{,}315') + '.</li>'
        '<li>ELBO ' + f(r'\approx -1{,}315-1{,}068 = -2{,}383') + '. Es menor o igual que ' + f(r'\log p(x)') + ' (aquí ' + f(r'p(x)=\mathcal N(0,5)') + ' da ' + f(r'\log p(2{,}5)\approx -2{,}35') + '): la diferencia, unos 0,03, es la KL de ' + f('q') + ' a la posterior.</li></ol>'),
    control('Problema 3: difusión y GAN',
        '<ol type="a"><li>Con ' + f(r'\bar\alpha_t=0{,}36') + ', un dato ' + f(r'x_0=1') + ' y ruido ' + f(r'\varepsilon=0{,}5') + ', calcula ' + f(r'x_t') + ', la SNR y el ' + f(r'\hat x_0') + ' que obtendría una red que predice ' + f(r'\hat\varepsilon=0{,}4') + '.</li>'
        '<li>En una GAN, en un punto donde ' + f(r'p_{\text{datos}}=0{,}3') + ' y ' + f(r'p_g=0{,}1') + ', ¿cuánto vale ' + f(r'D^*') + '? Interprétalo.</li></ol>',
        '<ol type="a"><li>' + f(r'x_t = 0{,}6\cdot1+0{,}8\cdot0{,}5=1{,}0') + '; ' + f(r'\mathrm{SNR}=0{,}36/0{,}64=0{,}5625') + '; ' + f(r'\hat x_0=(1{,}0-0{,}8\cdot0{,}4)/0{,}6 = 1{,}133') + ' (el error de 0,1 en el ruido se amplifica por ' + f(r'0{,}8/0{,}6') + ').</li>'
        '<li>' + f(r'D^* = 0{,}3/0{,}4 = 0{,}75') + ': ahí hay tres veces más datos reales que generados, así que el discriminador apuesta 75 % a "real". El generador debería poner más masa ahí.</li></ol>'),
])

# ============================================================ Laboratorio: comparar tres modelos generativos
from sitio import pasos_lab, intro_lab

BASE_GEN = """from scipy.special import logsumexp
dig = pd.read_csv('digitos.csv')
X = (dig.drop(columns='digito').to_numpy() >= 8).astype(int)    # 1.797 imágenes de 8×8, binarizadas
etiqueta = dig['digito'].to_numpy()
D = X.shape[1]
"""
lab_gen = Lec('lab-generativos', 'Laboratorio: ¿qué modelo describe mejor los dígitos?', 'Píxeles independientes, mezcla de Bernoullis con EM y un autorregresivo, comparados en bits por dimensión de prueba',
              'Avanzado', [
    intro_lab('Tienes 1.797 dígitos manuscritos de 8×8 píxeles en blanco y negro. ¿Qué modelo de ' + f('p(x)') + ' los describe mejor: uno que trata cada píxel por separado, una mezcla (cada dígito es "un tipo de trazo" más ruido) o uno autorregresivo (cada píxel depende de los anteriores)? '
              'La vara es la log-verosimilitud en datos que ningún modelo vio, medida en <b>bits por dimensión</b>.',
              'separación entrenamiento/validación/prueba, suavizado, log-sum-exp, EM para una mezcla de Bernoullis, elección del número de componentes y de la regularización en validación, y una comparación final única en prueba.',
              'Los modelos se ajustan con entrenamiento, sus perillas (suavizado, número de componentes, regularización) se eligen con <b>validación</b> y la <b>prueba</b> se mira una vez, al final. '
              'La verosimilitud en entrenamiento siempre mejora con un modelo más grande: por eso no sirve para elegir. Revisa las lecciones de <a href="#em">EM</a> y <a href="#autorregresivos">modelos autorregresivos</a> si algo no se entiende.'),
    *pasos_lab(BASE_GEN, [
        dict(texto='<p><b>Paso 1. Separar y la línea base.</b> Permuta las filas con <code>rng = np.random.default_rng(0)</code> y separa: las primeras 1.100 para entrenamiento, las siguientes 350 para validación y el resto para prueba. '
                   'Ajusta el modelo de <b>píxeles independientes</b> con suavizado ' + f(r'\theta_d = (\text{unos}_d + a)/(n + 2a)') + ' y calcula los bits por dimensión en validación para ' + f(r'a\in\{0{,}1;\ 0{,}5;\ 1;\ 2\}') + '. Guarda la lista.</p>',
             ini="""rng = np.random.default_rng(0)
idx = rng.permutation(len(X))
tr, va, te = ...
y_tr = etiqueta[idx[:1100]]
def bpd_indep(theta, Z):
    return ...
def ajustar_indep(Z, a):
    return (Z.sum(axis=0) + a) / (len(Z) + 2 * a)
bpd_a = [bpd_indep(ajustar_indep(tr, a), va) for a in [0.1, 0.5, 1, 2]]
""",
             sol="""rng = np.random.default_rng(0)
idx = rng.permutation(len(X))
tr, va, te = X[idx[:1100]], X[idx[1100:1450]], X[idx[1450:]]
y_tr = etiqueta[idx[:1100]]
def bpd_indep(theta, Z):
    return -(Z @ np.log2(theta) + (1 - Z) @ np.log2(1 - theta)).mean() / D
def ajustar_indep(Z, a):
    return (Z.sum(axis=0) + a) / (len(Z) + 2 * a)
bpd_a = [bpd_indep(ajustar_indep(tr, a), va) for a in [0.1, 0.5, 1, 2]]
""",
             fin='resultado = bpd_a',
             pista='tr, va, te = X[idx[:1100]], X[idx[1100:1450]], X[idx[1450:]]. bpd = −promedio(Z·log2 θ + (1 − Z)·log2(1 − θ)) / D.', orden=True),
        dict(texto='<p><b>Paso 2. La log-verosimilitud de una mezcla, sin desbordes.</b> Una mezcla de Bernoullis es ' + f(r'p(x)=\sum_k\pi_k\prod_d\mu_{kd}^{x_d}(1-\mu_{kd})^{1-x_d}') + '. Cada producto de 64 probabilidades es diminuto: '
                   'hay que trabajar en logaritmos y sumar con <b>log-sum-exp</b>, ' + f(r'\log\sum_k e^{L_k} = m + \log\sum_k e^{L_k-m}') + ' con ' + f(r'm=\max_k L_k') + '. '
                   'Completa <code>loglik_mezcla</code> (devuelve el log de ' + f('p(x)') + ' de cada fila y la matriz ' + f(r'L_{ik}=\log\pi_k+\log p(x_i\mid k)') + '). Pruébala con una mezcla "supervisada": un componente por dígito, '
                   'con ' + f(r'\pi_k') + ' la frecuencia del dígito y ' + f(r'\mu_k') + ' su promedio de píxeles suavizado (' + f('a=1') + '). Guarda sus bits por dimensión en validación.</p>',
             ini="""def loglik_mezcla(Z, pi, mu):
    L = ...
    return logsumexp(L, axis=1), L
pi_sup = np.array([(y_tr == k).mean() for k in range(10)])
mu_sup = np.array([ajustar_indep(tr[y_tr == k], 1.0) for k in range(10)])
def bpd_mezcla(Z, pi, mu):
    return -loglik_mezcla(Z, pi, mu)[0].mean() / np.log(2) / D
""",
             sol="""def loglik_mezcla(Z, pi, mu):
    L = Z @ np.log(mu).T + (1 - Z) @ np.log(1 - mu).T + np.log(pi)
    return logsumexp(L, axis=1), L
pi_sup = np.array([(y_tr == k).mean() for k in range(10)])
mu_sup = np.array([ajustar_indep(tr[y_tr == k], 1.0) for k in range(10)])
def bpd_mezcla(Z, pi, mu):
    return -loglik_mezcla(Z, pi, mu)[0].mean() / np.log(2) / D
""",
             fin='resultado = bpd_mezcla(va, pi_sup, mu_sup)',
             pista='L = Z @ np.log(mu).T + (1 − Z) @ np.log(1 − mu).T + np.log(pi): una fila por imagen, una columna por componente.'),
        dict(texto='<p><b>Paso 3. EM sin etiquetas.</b> Ahora la mezcla se aprende sola. Parte con responsabilidades al azar (<code>np.random.default_rng(semilla).dirichlet(np.ones(K), n)</code>) y repite 50 veces: '
                   '<b>paso M</b> ' + f(r'N_k=\sum_i\gamma_{ik}') + ', ' + f(r'\pi_k=N_k/n') + ', ' + f(r'\mu_k = (\sum_i\gamma_{ik}x_i + a)/(N_k+2a)') + ' con ' + f('a=1') + '; <b>paso E</b> ' + f(r'\gamma_{ik}=\exp(L_{ik}-\log p(x_i))') + '. '
                   'Con ' + f('K=10') + ' y semilla 0, guarda <code>[bpd en entrenamiento, bpd en validación]</code>. ¿Le gana a la mezcla supervisada?</p>',
             ini="""def em(Z, K, iters=50, semilla=0, a=1.0):
    gamma = np.random.default_rng(semilla).dirichlet(np.ones(K), len(Z))
    for _ in range(iters):
        Nk = gamma.sum(axis=0)
        pi = ...
        mu = ...
        logp, L = loglik_mezcla(Z, pi, mu)
        gamma = ...
    return pi, mu
pi10, mu10 = em(tr, 10)
""",
             sol="""def em(Z, K, iters=50, semilla=0, a=1.0):
    gamma = np.random.default_rng(semilla).dirichlet(np.ones(K), len(Z))
    for _ in range(iters):
        Nk = gamma.sum(axis=0)
        pi = Nk / len(Z)
        mu = (gamma.T @ Z + a) / (Nk[:, None] + 2 * a)
        logp, L = loglik_mezcla(Z, pi, mu)
        gamma = np.exp(L - logp[:, None])
    return pi, mu
pi10, mu10 = em(tr, 10)
""",
             fin='resultado = [bpd_mezcla(tr, pi10, mu10), bpd_mezcla(va, pi10, mu10)]',
             pista='mu = (gamma.T @ Z + a) / (Nk[:, None] + 2 * a); gamma = np.exp(L − logp[:, None]) normaliza cada fila en el espacio de logaritmos.', orden=True),
        dict(texto='<p><b>Paso 4. ¿Cuántos componentes?</b> Ajusta EM con ' + f(r'K\in\{2, 5, 10, 20, 40\}') + ' y guarda los bits por dimensión en <b>validación</b> en ese orden. Deja en <code>K_mejor</code> el de menor valor. '
                   'Mira también el de entrenamiento (con un <code>print</code>): ¿qué pasa con la brecha entre los dos a medida que crece ' + f('K') + '?</p>',
             ini="""Ks = [2, 5, 10, 20, 40]
mezclas = {}
bpd_K = []
for K in Ks:
    ...
K_mejor = Ks[int(np.argmin(bpd_K))]
""",
             sol="""Ks = [2, 5, 10, 20, 40]
mezclas = {}
bpd_K = []
for K in Ks:
    mezclas[K] = em(tr, K)
    bpd_K.append(bpd_mezcla(va, *mezclas[K]))
K_mejor = Ks[int(np.argmin(bpd_K))]
""",
             fin='resultado = bpd_K',
             pista='mezclas[K] = em(tr, K) y bpd_K.append(bpd_mezcla(va, *mezclas[K])).', orden=True),
        dict(texto='<p><b>Paso 5. El autorregresivo y su regularización.</b> Para cada píxel ' + f('d') + ', una regresión logística con los ' + f('d') + ' píxeles anteriores (orden de lectura); si en entrenamiento el píxel es constante (o ' + f('d=0') + '), su frecuencia suavizada. '
                   'Completa <code>bpd_ar</code> y evalúa en validación con ' + f(r'C\in\{0{,}01;\ 0{,}1;\ 1;\ 10\}') + ' (<code>max_iter=200</code>). Guarda la lista y deja en <code>C_mejor</code> el mejor.</p>',
             ini="""from sklearn.linear_model import LogisticRegression
def bpd_ar(entreno, Z, C):
    log2p = np.zeros(len(Z))
    for d in range(D):
        y = entreno[:, d]
        if d == 0 or y.min() == y.max():
            p1 = np.full(len(Z), (y.sum() + 1) / (len(y) + 2))
        else:
            m = LogisticRegression(C=C, max_iter=200).fit(entreno[:, :d], y)
            p1 = ...
        log2p += ...
    return -log2p.mean() / D
Cs = [0.01, 0.1, 1, 10]
bpd_C = [bpd_ar(tr, va, C) for C in Cs]
C_mejor = Cs[int(np.argmin(bpd_C))]
""",
             sol="""from sklearn.linear_model import LogisticRegression
def bpd_ar(entreno, Z, C):
    log2p = np.zeros(len(Z))
    for d in range(D):
        y = entreno[:, d]
        if d == 0 or y.min() == y.max():
            p1 = np.full(len(Z), (y.sum() + 1) / (len(y) + 2))
        else:
            m = LogisticRegression(C=C, max_iter=200).fit(entreno[:, :d], y)
            p1 = m.predict_proba(Z[:, :d])[:, 1]
        log2p += np.where(Z[:, d] == 1, np.log2(p1), np.log2(1 - p1))
    return -log2p.mean() / D
Cs = [0.01, 0.1, 1, 10]
bpd_C = [bpd_ar(tr, va, C) for C in Cs]
C_mejor = Cs[int(np.argmin(bpd_C))]
""",
             fin='resultado = bpd_C',
             pista='p1 = m.predict_proba(Z[:, :d])[:, 1]; log2p += np.where(Z[:, d] == 1, np.log2(p1), np.log2(1 − p1)).', orden=True),
        dict(texto='<p><b>Paso 6. La comparación final, una sola vez.</b> Con las perillas elegidas en validación (el ' + f('a') + ' de menor bpd en el paso 1, ' + f(r'K_{\text{mejor}}') + ' y ' + f(r'C_{\text{mejor}}') + '), calcula los bits por dimensión en <b>prueba</b> de los tres modelos ajustados con entrenamiento. '
                   'Guarda <code>[independiente, mezcla, autorregresivo]</code>.</p>',
             ini="""a_mejor = [0.1, 0.5, 1, 2][int(np.argmin(bpd_a))]
bpd_te = [..., ..., ...]
""",
             sol="""a_mejor = [0.1, 0.5, 1, 2][int(np.argmin(bpd_a))]
bpd_te = [bpd_indep(ajustar_indep(tr, a_mejor), te), bpd_mezcla(te, *mezclas[K_mejor]), bpd_ar(tr, te, C_mejor)]
""",
             fin='resultado = bpd_te',
             pista='bpd_indep(ajustar_indep(tr, a_mejor), te), bpd_mezcla(te, *mezclas[K_mejor]) y bpd_ar(tr, te, C_mejor).', orden=True),
    ], pkgs='scikit-learn,scipy'),
], lab=True, fin='Tu informe: en prueba, el modelo de píxeles independientes necesita 0,57 bits por píxel, la mezcla de 40 componentes 0,42 y el autorregresivo 0,41: modelar la forma del dígito ahorra cerca de un 28 %. '
                  'Detalles para comentar: el suavizado casi no importa con 1.100 imágenes (las cuatro opciones difieren en la cuarta cifra); EM sin etiquetas (10 componentes, 0,445 en validación) superó a la mezcla armada con las etiquetas (0,450), porque los "tipos de trazo" no coinciden uno a uno con los dígitos; '
                  'la mezcla mejora poco desde 20 componentes mientras la brecha con entrenamiento crece (señal de que empieza a memorizar); y en el autorregresivo, una regularización demasiado fuerte (C = 0,01) es peor que la mezcla. '
                  'La diferencia final entre mezcla y autorregresivo (0,012 bits por píxel) es chica: con otra semilla de separación podría cambiar el orden, así que repetir con varias separaciones sería el siguiente paso.')

SECCION = Seccion(
    'generativos', '✨', 'Modelos generativos', 'Mezclas, autorregresivos, autoencoders, GAN y difusión',
    'Cómo aprender una distribución de datos y generar ejemplos nuevos: máxima verosimilitud, EM, modelos autorregresivos, VAE, flujos, GAN, difusión y cómo evaluarlos, con las derivaciones.',
    '<p>Esta sección recorre las grandes familias de modelos generativos con un hilo común: cómo representar y aprender ' + f(r'p(x)') + '. Todos los ejercicios corren en tu navegador con NumPy y SciPy, '
    'sobre datos chicos (dígitos de 8×8 y simulaciones) donde se ve cada idea sin necesitar una GPU.</p>'
    + caja('<b>Antes de empezar.</b> Conviene tener fresco probabilidad (esperanzas, gaussianas multivariadas, Jensen), máxima verosimilitud y descenso de gradiente. '
           'Cada lección trae teoría con derivaciones, ejercicios que se corrigen solos, propuestos con pauta y un check; al final hay problemas tipo control.'),
    [l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, lc, lab_gen],
    quiz=[
        ('Maximizar la verosimilitud equivale a minimizar…', ['KL(modelo ‖ datos)', 'KL(datos ‖ modelo)', 'La distancia de Wasserstein', 'El error cuadrático'], 1, 'La entropía de los datos no depende de θ, así que maximizar E[log p_θ] es minimizar KL(datos‖modelo).'),
        ('En EM, ¿qué garantiza el paso E?', ['Que la cota inferior iguala a la log-verosimilitud', 'Que se llega al máximo global', 'Que las varianzas no se anulen', 'Que los componentes se separen'], 0, 'Con q igual a la posterior, la KL a la posterior es cero y la ELBO toca a log p.'),
        ('¿Qué ventaja tiene un flujo normalizante sobre un VAE?', ['Muestras más nítidas siempre', 'Verosimilitud exacta', 'Latente de menor dimensión', 'Entrenamiento sin gradientes'], 1, 'La fórmula de cambio de variable da log p(x) exacto; el VAE solo una cota.'),
        ('Con el discriminador óptimo, el generador de una GAN minimiza…', ['La KL directa', 'La divergencia de Jensen–Shannon', 'El FID', 'La entropía'], 1, 'V(D*, G) = −log 4 + 2·JS.'),
        ('En DDPM, ¿qué se entrena a predecir?', ['La imagen limpia directamente', 'El ruido agregado', 'El paso de tiempo', 'La clase de la imagen'], 1, 'Se minimiza ‖ε − ε_θ(x_t, t)‖².'),
        ('¿Por qué el score no necesita la constante de normalización?', ['Porque se aproxima con Monte Carlo', 'Porque ∇ log Z = 0', 'Porque Z = 1 siempre', 'Porque se usa la KL'], 1, 'Z no depende de x, así que su gradiente es cero.'),
        ('Muestras nítidas pero muy parecidas entre sí indican…', ['Alta precisión, bajo recall', 'Baja precisión, alto recall', 'Memorización', 'FID igual a cero'], 0, 'Buena calidad (precisión) y poca diversidad (recall): colapso de modos.'),
    ])
