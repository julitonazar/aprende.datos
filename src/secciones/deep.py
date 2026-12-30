"""Deep learning: el curso antiguo más lecciones nuevas con derivaciones (pérdidas, inicialización, optimizadores,
regularización, convoluciones, arquitecturas, recurrentes, visión, interpretabilidad), problemas tipo control y un laboratorio."""
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('deep')

DIG = ("d = pd.read_csv('digitos.csv')\nX = d.drop(columns='digito').to_numpy(float) / 16   # 1.797 imágenes de 8×8, entre 0 y 1\n"
       "y = d['digito'].to_numpy()\n")

# ============================================================ 1 Pérdidas
LOGITS = """rng = np.random.default_rng(0)
Z = rng.normal(0, 3, (6, 4))     # logits: 6 ejemplos, 4 clases
Z[0, 0] = 800.0                  # un logit enorme: la versión ingenua se desborda
y = np.array([0, 3, 1, 1, 2, 0]) # clase correcta de cada ejemplo
"""
perdidas = Lec('perdidas', 'Funciones de pérdida desde la verosimilitud', 'Error cuadrático, entropía cruzada y error absoluto como menos log-verosimilitud, y el gradiente p − y', 'Básico', [
    ideas('Casi toda pérdida razonable es <b>menos la log-verosimilitud</b> de un modelo de ruido: elegir la pérdida es elegir qué distribución supones para ' + f(r'y\mid x') + '.',
          'Ruido gaussiano da error cuadrático; Bernoulli da entropía cruzada binaria; categórica da entropía cruzada; Laplace da error absoluto.',
          'Con softmax y entropía cruzada el gradiente respecto de los logits es simplemente ' + f(r'p - y') + ': grande cuando el modelo se equivoca con seguridad.'),
    '<p>Una red con parámetros ' + f(r'\theta') + ' entrega, para cada entrada ' + f('x') + ', los parámetros de una distribución sobre la respuesta: la media de una gaussiana, la probabilidad de una Bernoulli o el vector de probabilidades de una categórica. '
    'Entrenar por máxima verosimilitud con datos independientes es minimizar</p>'
    + formula('Pérdida como menos log-verosimilitud', r'\mathcal L(\theta) = -\frac1n\sum_{i=1}^n \log p_\theta(y_i\mid x_i)', 'Dividir por n no cambia el óptimo y hace que la escala no dependa del tamaño de los datos.')
    + tabla(['supuesto sobre y | x', 'pérdida', 'la red predice', 'el óptimo con una constante'], [
        ['gaussiana ' + f(r'\mathcal N(f(x),\sigma^2)'), 'error cuadrático ' + f(r'(y-f)^2'), 'la media', 'el promedio'],
        ['Laplace ' + f(r'\propto e^{-|y-f|/b}'), 'error absoluto ' + f(r'|y-f|'), 'la mediana', 'la mediana'],
        ['Bernoulli ' + f(r'\mathrm{Ber}(\sigma(z))'), 'entropía cruzada binaria', 'el logit ' + f('z'), 'la proporción de unos'],
        ['categórica ' + f(r'\mathrm{Cat}(\mathrm{softmax}(z))'), 'entropía cruzada', 'los logits ' + f(r'z_1,\dots,z_K'), 'las frecuencias de cada clase']])
    + deriv('Derivación: de la gaussiana al error cuadrático', '<p>Con ' + f(r'y\mid x\sim\mathcal N(f_\theta(x),\sigma^2)') + ':</p>'
        + F(r'-\log p_\theta(y\mid x) = \frac{(y-f_\theta(x))^2}{2\sigma^2} + \frac12\log(2\pi\sigma^2).')
        + '<p>Si ' + f(r'\sigma') + ' es fijo, el segundo término no depende de ' + f(r'\theta') + ' y el primero es el error cuadrático multiplicado por una constante: mismo óptimo. '
          'Si la red también predice ' + f(r'\sigma^2(x)') + ' (regresión heterocedástica), la pérdida completa castiga los errores grandes donde dice estar segura y el término ' + f(r'\log\sigma^2') + ' le impide declarar varianza infinita.</p>')
    + deriv('Derivación: el gradiente de softmax con entropía cruzada', '<p>Con ' + f(r'p_k = e^{z_k}/\sum_j e^{z_j}') + ' y la clase correcta ' + f('y') + ', la pérdida de un ejemplo es</p>'
        + F(r'\ell(z) = -\log p_y = -z_y + \log\sum_j e^{z_j}.')
        + '<p>Derivando el primer término da ' + f(r'-\mathbb 1[k=y]') + ' y el segundo da ' + f(r'e^{z_k}/\sum_j e^{z_j} = p_k') + '. Por lo tanto</p>'
        + F(r'\frac{\partial \ell}{\partial z_k} = p_k - \mathbb 1[k=y],\qquad \nabla_z\ell = p - e_y.')
        + '<p>El caso binario es igual: con ' + f(r'p=\sigma(z)') + ' y ' + f(r'\ell = -y\log p-(1-y)\log(1-p)') + ', usando ' + f(r'\sigma^{\prime}(z)=p(1-p)') + ' se obtiene ' + f(r'\partial\ell/\partial z = p-y') + '. Es el mismo gradiente de la regresión logística: la última capa de una red de clasificación es una regresión logística sobre las variables que construyen las capas anteriores.</p>')
    + '<h3>Calcularla sin desbordes</h3><p>' + f(r'e^{z}') + ' se desborda para ' + f(r'z\gtrsim 710') + ' en doble precisión. Como ' + f(r'\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j-m}') + ' para cualquier ' + f('m') + ', se usa ' + f(r'm=\max_j z_j') + ' (el truco <i>log-sum-exp</i>) y se calcula ' + f(r'\log p_k = z_k - \mathrm{LSE}(z)') + ' directamente, sin pasar por ' + f('p') + '. '
      'Por eso las librerías ofrecen pérdidas que reciben <b>logits</b> y no probabilidades.</p>'
    + ojo('Usar error cuadrático sobre la salida de una sigmoide para clasificar es mala idea: su gradiente respecto del logit es ' + f(r'2(p-y)\,p(1-p)') + ', que casi se anula cuando la red se equivoca con seguridad (' + f(r'p\approx0') + ' con ' + f('y=1') + '). La entropía cruzada da ' + f(r'p-y\approx-1') + ': aprende más rápido justo cuando más lo necesita.')
    + ojo('Con clases desbalanceadas, la entropía cruzada promedio está dominada por la clase mayoritaria. Se puede ponderar cada clase (por ejemplo, por el inverso de su frecuencia), pero eso descalibra las probabilidades: si las vas a usar como probabilidades, recalibra en validación.'),
    demo("""sig = lambda z: 1 / (1 + np.exp(-z))
y = 1
for z in [-6, -3, 0, 3]:
    p = sig(z)
    print(f'z={z:>3}  p={p:.4f}   grad MSE={2*(p-y)*p*(1-p):+.4f}   grad entropía cruzada={p-y:+.4f}')""",
         'Compara el gradiente respecto del logit de las dos pérdidas cuando la clase verdadera es 1.'),
    Ej('<p>Implementa ' + c('log_softmax') + ' por filas con el truco log-sum-exp y guarda la entropía cruzada promedio de los 6 ejemplos. La primera fila tiene un logit de 800: la versión ingenua ' + c('np.log(np.exp(Z) / ...)') + ' daría ' + c('nan') + '.</p>',
       LOGITS + "def log_softmax(Z):\n    m = Z.max(axis=1, keepdims=True)\n    return ...\nresultado = -np.mean(log_softmax(Z)[np.arange(len(y)), y])",
       LOGITS + "def log_softmax(Z):\n    m = Z.max(axis=1, keepdims=True)\n    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))\nresultado = -np.mean(log_softmax(Z)[np.arange(len(y)), y])",
       'log p = z − m − log Σ exp(z − m), con m el máximo de la fila.'),
    Ej('<p>Calcula el gradiente de la entropía cruzada <b>promedio</b> respecto de la matriz de logits ' + c('Z') + ' (forma 6×4) usando ' + f(r'(P-Y)/n') + ', con ' + c('Y') + ' la matriz one-hot de las clases. Guarda la matriz completa.</p>',
       LOGITS + "def log_softmax(Z):\n    m = Z.max(axis=1, keepdims=True)\n    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))\nP = np.exp(log_softmax(Z))\nY = ...\nresultado = ...",
       LOGITS + "def log_softmax(Z):\n    m = Z.max(axis=1, keepdims=True)\n    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))\nP = np.exp(log_softmax(Z))\nY = np.eye(4)[y]\nresultado = (P - Y) / len(y)",
       'np.eye(4)[y] arma la matriz one-hot. Cada fila del gradiente suma cero.', orden=True),
    Ej('<p>¿Qué constante ' + f('c') + ' minimiza cada pérdida? Con los 7 datos de abajo (uno es atípico), evalúa el error cuadrático medio y el error absoluto medio en la grilla ' + c('np.linspace(0, 16, 1601)') + ' y guarda ' + c('[c_cuadratico, c_absoluto]') + '. Compáralos con el promedio y la mediana.</p>',
       "yv = np.array([3.1, 2.8, 3.4, 3.0, 2.9, 3.3, 15.0])\ngrilla = np.linspace(0, 16, 1601)\nmse = ...\nmae = ...\nresultado = [grilla[mse.argmin()], grilla[mae.argmin()]]",
       "yv = np.array([3.1, 2.8, 3.4, 3.0, 2.9, 3.3, 15.0])\ngrilla = np.linspace(0, 16, 1601)\nmse = ((yv[None, :] - grilla[:, None]) ** 2).mean(axis=1)\nmae = np.abs(yv[None, :] - grilla[:, None]).mean(axis=1)\nresultado = [grilla[mse.argmin()], grilla[mae.argmin()]]",
       'Arma una matriz grilla × datos con broadcasting y promedia por fila. Deberías obtener 4,79 (≈ promedio) y 3,1 (la mediana).', orden=True),
    propuestos([
        ('Deriva la entropía cruzada binaria desde la verosimilitud de una Bernoulli y muestra que su gradiente respecto del logit es ' + f('p-y') + '.',
         f(r'p(y\mid x)=p^y(1-p)^{1-y}') + ', así que ' + f(r'-\log p(y\mid x) = -y\log p-(1-y)\log(1-p)') + '. Con ' + f(r'p=\sigma(z)') + ': ' + f(r'\partial_z[-y\log p] = -y(1-p)') + ' y ' + f(r'\partial_z[-(1-y)\log(1-p)] = (1-y)p') + '. Sumando: ' + f(r'-y+yp+p-yp = p-y') + '.'),
        ('Muestra que el error absoluto corresponde a ruido de Laplace y que la constante que lo minimiza es la mediana.',
         'Con densidad ' + f(r'\frac{1}{2b}e^{-|y-f|/b}') + ', menos el log es ' + f(r'|y-f|/b+\log 2b') + '. La derivada (subgradiente) de ' + f(r'\sum_i|y_i-c|') + ' es ' + f(r'\#\{y_i<c\}-\#\{y_i>c\}') + ', que vale cero cuando hay tantos datos a cada lado de ' + f('c') + ': la mediana.'),
        ('Para ' + f('z=-5') + ' e ' + f('y=1') + ', calcula el gradiente respecto de ' + f('z') + ' del error cuadrático sobre ' + f(r'p=\sigma(z)') + ' y el de la entropía cruzada. ¿Cuántas veces más grande es el segundo?',
         f(r'p=\sigma(-5)\approx0{,}00669') + '. Cuadrático: ' + f(r'2(p-1)p(1-p)\approx 2(-0{,}9933)(0{,}00669)(0{,}9933)\approx -0{,}0132') + '. Entropía cruzada: ' + f(r'p-1\approx-0{,}9933') + '. Unas 75 veces más grande.'),
    ]),
    check([
        ('¿Qué supuesto haces al entrenar una regresión con error cuadrático?', 'Que el ruido alrededor de la predicción es gaussiano con varianza constante; la red estima la media condicional.'),
        ('¿Por qué las librerías piden logits y no probabilidades para la entropía cruzada?', 'Para calcular log-softmax con log-sum-exp sin desbordes ni log(0).'),
        ('¿Cuánto suma cada fila del gradiente de softmax con entropía cruzada respecto de los logits?', 'Cero: las probabilidades suman 1 y el one-hot también.'),
    ]),
])

# ============================================================ 2 Inicialización y normalización
BN = """rng = np.random.default_rng(0)
Xb = rng.normal(5, 3, (8, 4))          # un lote: 8 ejemplos, 4 variables
gamma = np.array([1.0, 2.0, 0.5, 1.0])
beta = np.array([0.0, 1.0, 0.0, -1.0])
eps = 1e-5
"""
inicializacion = Lec('inicializacion', 'Inicialización y normalización por lotes', 'Por qué la varianza de las activaciones debe mantenerse: Xavier, He y batch norm con su gradiente', 'Intermedio', [
    ideas('En una red profunda, la señal pasa por muchas multiplicaciones: si cada capa la achica o la agranda un poco, después de 50 capas desaparece o explota, hacia adelante y hacia atrás.',
          'La inicialización elige la varianza de los pesos para que la varianza de las activaciones se mantenga: ' + f(r'\mathrm{Var}(w)=2/(n_{\text{ent}}+n_{\text{sal}})') + ' (Xavier, para tanh) y ' + f(r'\mathrm{Var}(w)=2/n_{\text{ent}}') + ' (He, para ReLU).',
          '<b>Batch norm</b> estandariza cada variable con la media y la varianza del lote y después aplica una escala y un desplazamiento aprendidos. En inferencia usa promedios móviles, no el lote.'),
    '<h3>La varianza de una capa</h3><p>Una neurona calcula ' + f(r'z=\sum_{i=1}^{n}w_ix_i') + '. Supón pesos independientes de las entradas, con media cero y varianza ' + f(r'\mathrm{Var}(w)') + '.</p>'
    + deriv('Derivación: Xavier (Glorot y Bengio, 2010)', '<p>Con ' + f(r'\mathbb E[w_i]=0') + ' e independencia, ' + f(r'\mathrm{Var}(w_ix_i) = \mathbb E[w_i^2]\mathbb E[x_i^2] = \mathrm{Var}(w)\,\mathbb E[x^2]') + ', y sumando ' + f('n') + ' términos no correlacionados:</p>'
        + F(r'\mathrm{Var}(z) = n_{\text{ent}}\,\mathrm{Var}(w)\,\mathbb E[x^2].')
        + '<p>Si las entradas tienen media cero (como con tanh cerca del origen, donde se comporta como la identidad), ' + f(r'\mathbb E[x^2]=\mathrm{Var}(x)') + ' y para que la varianza no cambie hacia adelante hace falta ' + f(r'n_{\text{ent}}\mathrm{Var}(w)=1') + '. '
          'El mismo argumento para los gradientes hacia atrás, que pasan por ' + f(r'W^\top') + ', pide ' + f(r'n_{\text{sal}}\mathrm{Var}(w)=1') + '. Como no se pueden cumplir ambas si ' + f(r'n_{\text{ent}}\ne n_{\text{sal}}') + ', Glorot y Bengio proponen el promedio:</p>'
        + F(r'\mathrm{Var}(w) = \frac{2}{n_{\text{ent}}+n_{\text{sal}}},\qquad w\sim U(-a,a)\ \text{con}\ a=\sqrt{\frac{6}{n_{\text{ent}}+n_{\text{sal}}}}\ \ (\text{pues } \mathrm{Var}\,U(-a,a)=a^2/3).'))
    + deriv('Derivación: He (He y coautores, 2015)', '<p>Con ReLU, ' + f(r'x=\max(0,z_{\text{prev}})') + ' no tiene media cero. Si ' + f(r'z_{\text{prev}}') + ' es simétrica alrededor de cero, la mitad de las veces ' + f('x=0') + ' y la otra mitad ' + f(r'x=z_{\text{prev}}') + ', así que</p>'
        + F(r'\mathbb E[x^2] = \tfrac12\mathbb E[z_{\text{prev}}^2] = \tfrac12\mathrm{Var}(z_{\text{prev}}) \ \Rightarrow\ \mathrm{Var}(z) = \tfrac12\,n_{\text{ent}}\,\mathrm{Var}(w)\,\mathrm{Var}(z_{\text{prev}}).')
        + '<p>Para que la varianza de las preactivaciones se mantenga capa a capa: ' + f(r'\mathrm{Var}(w)=2/n_{\text{ent}}') + '. Con ' + f(r'1/n_{\text{ent}}') + ' (bueno para funciones lineales) la varianza se divide por 2 en cada capa: tras ' + f('L') + ' capas queda multiplicada por ' + f(r'2^{-L}') + '.</p>')
    + '<h3>Normalización por lotes</h3><p>Ioffe y Szegedy (2015) propusieron normalizar dentro de la red. Para un lote de ' + f('m') + ' ejemplos y cada variable por separado:</p>'
    + formula('Batch norm (entrenamiento)', r'\mu_B=\frac1m\sum_{i}x_i,\quad \sigma_B^2=\frac1m\sum_i(x_i-\mu_B)^2,\quad \hat x_i = \frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}},\quad y_i = \gamma\hat x_i+\beta',
              'γ y β se aprenden: si a la red le conviene, puede deshacer la normalización. El sesgo de la capa anterior sobra, porque β lo reemplaza.')
    + deriv('Derivación: el gradiente de batch norm', '<p>Sea ' + f(r'g_i=\partial\mathcal L/\partial y_i') + '. Directamente, ' + f(r'\partial\mathcal L/\partial\gamma=\sum_ig_i\hat x_i') + ' y ' + f(r'\partial\mathcal L/\partial\beta=\sum_ig_i') + '. Para ' + f(r'x_i') + ' hay que recordar que ' + f(r'\mu_B') + ' y ' + f(r'\sigma_B^2') + ' también dependen de todos los ' + f(r'x_j') + '. Con ' + f(r'\hat g_i = \gamma g_i') + ' y ' + f(r's=\sqrt{\sigma_B^2+\varepsilon}') + ':</p>'
        + F(r'\frac{\partial\mathcal L}{\partial\sigma_B^2} = -\frac{1}{2s^3}\sum_i\hat g_i(x_i-\mu_B),\qquad \frac{\partial\mathcal L}{\partial\mu_B} = -\frac1s\sum_i\hat g_i\ \ (\text{el término por }\sigma_B^2\text{ se anula porque }\textstyle\sum_i(x_i-\mu_B)=0).')
        + '<p>Con la regla de la cadena ' + f(r'\frac{\partial\mathcal L}{\partial x_i} = \frac{\hat g_i}{s} + \frac{\partial\mathcal L}{\partial\sigma_B^2}\frac{2(x_i-\mu_B)}{m}+\frac{\partial\mathcal L}{\partial\mu_B}\frac1m') + ' y reemplazando ' + f(r'x_i-\mu_B = s\hat x_i') + ' queda la forma compacta</p>'
        + F(r'\frac{\partial\mathcal L}{\partial x_i} = \frac{\gamma}{m\,s}\Big(m\,g_i - \sum_j g_j - \hat x_i\sum_j g_j\hat x_j\Big).')
        + '<p>Se lee bien: al gradiente se le quita su promedio y su componente en la dirección de ' + f(r'\hat x') + ', porque mover todos los ' + f(r'x_i') + ' juntos o escalarlos no cambia la salida normalizada.</p>')
    + ojo('En inferencia no hay lote: se usan la media y la varianza <b>móviles</b> acumuladas al entrenar (' + f(r'\mu \leftarrow (1-\rho)\mu+\rho\,\mu_B') + '). Olvidar pasar el modelo a modo evaluación (' + c('model.eval()') + ' en PyTorch) hace que las predicciones dependan de qué otros ejemplos venían en el lote. Con lotes muy chicos las estadísticas son ruidosas; ahí se prefiere layer norm (que normaliza cada ejemplo, como en el <a href="../llm/#transformer">transformer</a>) o group norm.'),
    demo("""rng = np.random.default_rng(0)
n = 256
x = rng.normal(0, 1, (500, n))
for nombre, var_w in [('1/n', 1 / n), ('2/n (He)', 2 / n), ('4/n', 4 / n)]:
    h, rms = x, []
    for capa in range(20):
        h = np.maximum(0, h @ rng.normal(0, np.sqrt(var_w), (n, n)))
        rms.append(np.sqrt(np.mean(h ** 2)))
    print(f'{nombre:>9}: capa 5 {rms[4]:.3g}   capa 10 {rms[9]:.3g}   capa 20 {rms[19]:.3g}')""",
         'Una red de 20 capas ReLU sin entrenar: con 1/n la señal se apaga y con 4/n explota; con 2/n se mantiene.'),
    Ej('<p>Completa la pasada hacia adelante de una red de 10 capas ReLU de ancho 256 y guarda la raíz del segundo momento de la salida, ' + c('np.sqrt(np.mean(h**2))') + ', para ' + f(r'\mathrm{Var}(w)=1/n') + ' y para ' + f(r'\mathrm{Var}(w)=2/n') + ' (en ese orden). '
       'La derivación predice ' + f(r'2^{-5}\approx0{,}031') + ' y ' + f(r'\approx1') + '; con 256 neuronas por capa hay fluctuaciones y obtendrás unos 0,027 y 0,88.</p>',
       "rng = np.random.default_rng(0)\nn, L = 256, 10\nx = rng.normal(0, 1, (500, n))\ndef rms_final(var_w):\n    rng_w = np.random.default_rng(1)          # los mismos sorteos para ambas varianzas\n    h = x\n    for _ in range(L):\n        W = rng_w.normal(0, np.sqrt(var_w), (n, n))\n        h = ...\n    return np.sqrt(np.mean(h ** 2))\nresultado = [rms_final(1 / n), rms_final(2 / n)]",
       "rng = np.random.default_rng(0)\nn, L = 256, 10\nx = rng.normal(0, 1, (500, n))\ndef rms_final(var_w):\n    rng_w = np.random.default_rng(1)          # los mismos sorteos para ambas varianzas\n    h = x\n    for _ in range(L):\n        W = rng_w.normal(0, np.sqrt(var_w), (n, n))\n        h = np.maximum(0, h @ W)\n    return np.sqrt(np.mean(h ** 2))\nresultado = [rms_final(1 / n), rms_final(2 / n)]",
       'h = np.maximum(0, h @ W): multiplicar y aplicar ReLU.', orden=True, rt=0.01),
    Ej('<p>Batch norm en modo entrenamiento: normaliza el lote ' + c('Xb') + ' por columna (varianza dividida por ' + f('m') + '), aplica ' + c('gamma') + ' y ' + c('beta') + ', y actualiza la media móvil (que parte en cero) con ' + f(r'\rho=0{,}1') + '. Guarda las dos primeras filas de la salida y la media móvil.</p>',
       BN + "media_movil, rho = np.zeros(4), 0.1\nmu = ...\nvar = ...\nXhat = ...\nYb = gamma * Xhat + beta\nmedia_movil = (1 - rho) * media_movil + rho * mu\nresultado = np.concatenate([Yb[0], Yb[1], media_movil])",
       BN + "media_movil, rho = np.zeros(4), 0.1\nmu = Xb.mean(axis=0)\nvar = Xb.var(axis=0)\nXhat = (Xb - mu) / np.sqrt(var + eps)\nYb = gamma * Xhat + beta\nmedia_movil = (1 - rho) * media_movil + rho * mu\nresultado = np.concatenate([Yb[0], Yb[1], media_movil])",
       'Xb.var(axis=0) usa ddof=0, que es lo que pide la fórmula.', orden=True),
    Ej('<p>Implementa el gradiente de batch norm con la forma compacta de la derivación y guarda ' + c('[dX (las 8×4 entradas), dgamma, dbeta]') + ' concatenados. El código compara tu ' + c('dX') + ' con una derivada numérica para que veas que la fórmula está bien.</p>',
       BN + """def bn(X):
    mu, var = X.mean(axis=0), X.var(axis=0)
    return (X - mu) / np.sqrt(var + eps)
G = np.random.default_rng(1).normal(0, 1, Xb.shape)      # dL/dY que llega desde arriba
Xhat, m, s = bn(Xb), len(Xb), np.sqrt(Xb.var(axis=0) + eps)
dgamma = (G * Xhat).sum(axis=0)
dbeta = G.sum(axis=0)
dX = ...
# comprobación numérica de una entrada: L = suma(G * (gamma * bn(X) + beta))
h = 1e-6; Xp = Xb.copy(); Xp[2, 1] += h
num = ((G * (gamma * bn(Xp) + beta)).sum() - (G * (gamma * bn(Xb) + beta)).sum()) / h
print('numérica', round(num, 5), ' tuya', np.round(dX[2, 1], 5))
resultado = np.concatenate([dX.ravel(), dgamma, dbeta])""",
       BN + """def bn(X):
    mu, var = X.mean(axis=0), X.var(axis=0)
    return (X - mu) / np.sqrt(var + eps)
G = np.random.default_rng(1).normal(0, 1, Xb.shape)      # dL/dY que llega desde arriba
Xhat, m, s = bn(Xb), len(Xb), np.sqrt(Xb.var(axis=0) + eps)
dgamma = (G * Xhat).sum(axis=0)
dbeta = G.sum(axis=0)
dX = gamma / (m * s) * (m * G - G.sum(axis=0) - Xhat * (G * Xhat).sum(axis=0))
# comprobación numérica de una entrada: L = suma(G * (gamma * bn(X) + beta))
h = 1e-6; Xp = Xb.copy(); Xp[2, 1] += h
num = ((G * (gamma * bn(Xp) + beta)).sum() - (G * (gamma * bn(Xb) + beta)).sum()) / h
print('numérica', round(num, 5), ' tuya', np.round(dX[2, 1], 5))
resultado = np.concatenate([dX.ravel(), dgamma, dbeta])""",
       'dX = gamma / (m*s) * (m*G − G.sum(0) − Xhat * (G*Xhat).sum(0)).', orden=True),
    propuestos([
        ('Calcula el límite ' + f('a') + ' de la inicialización uniforme de Xavier para una capa de 784 a 256 neuronas, y la desviación estándar de He para la misma capa.',
         f(r'a=\sqrt{6/(784+256)}=\sqrt{6/1040}\approx0{,}0760') + '. He: ' + f(r'\sqrt{2/784}\approx0{,}0505') + '.'),
        ('Muestra que inicializar todos los pesos de una capa con el mismo valor (por ejemplo, 0,01) impide que las neuronas aprendan cosas distintas.',
         'Si todas las neuronas de la capa tienen los mismos pesos, calculan la misma salida y reciben el mismo gradiente (la derivada respecto de cada una es la misma expresión). Tras cada actualización siguen iguales: la simetría nunca se rompe y la capa equivale a una sola neurona. Por eso se sortean.'),
        ('Una capa convolucional con 64 canales de salida va seguida de batch norm. ¿Cuántos parámetros aprendibles y cuántas estadísticas guardadas agrega batch norm? ¿Por qué la convolución no necesita sesgo?',
         'Batch norm en convoluciones normaliza por canal (promediando lote y posiciones): 64 ' + f(r'\gamma') + ' y 64 ' + f(r'\beta') + ' = 128 aprendibles, más 64 medias y 64 varianzas móviles = 128 guardadas que no se entrenan con gradiente. El sesgo de la convolución se cancela al restar la media y ' + f(r'\beta') + ' cumple su papel.'),
    ]),
    check([
        ('¿Qué pasa con la señal en una red ReLU profunda inicializada con varianza 1/n?', 'Su segundo momento se divide por 2 en cada capa: después de 20 capas es un millonésimo del inicial.'),
        ('¿Por qué He usa 2/n y no 1/n?', 'Porque ReLU anula la mitad de las entradas y eso divide por 2 el segundo momento.'),
        ('¿Qué estadísticas usa batch norm al predecir?', 'Las medias y varianzas móviles acumuladas durante el entrenamiento, no las del lote.'),
    ]),
])

# ============================================================ 3 Optimizadores
CUAD = """H = np.array([1.0, 50.0])          # f(θ) = ½(θ₁² + 50 θ₂²): número de condición 50
def grad(th):
    return H * th
"""
optimizadores = Lec('optimizadores', 'Optimizadores: SGD, momentum, RMSProp y Adam', 'Por qué el número de condición frena al descenso de gradiente y cómo lo arreglan el momentum y los pasos por coordenada', 'Intermedio', [
    ideas('El gradiente de un minilote es un estimador <b>insesgado</b> del gradiente completo, con varianza que baja como ' + f('1/B') + ': lotes más grandes dan pasos menos ruidosos, no necesariamente mejores.',
          'En una función mal condicionada (un valle largo y angosto) el descenso de gradiente rebota entre las paredes; el <b>momentum</b> promedia los gradientes y avanza por el fondo.',
          '<b>RMSProp</b> y <b>Adam</b> dividen cada coordenada por una estimación de la escala de su gradiente. Adam corrige el sesgo de sus promedios móviles, que parten en cero.'),
    formula('Las reglas de actualización', r'\begin{aligned}&\text{SGD:} && \theta \leftarrow \theta-\eta g\\ &\text{Momentum:} && v\leftarrow\beta v+g,\quad \theta\leftarrow\theta-\eta v\\ &\text{RMSProp:} && s\leftarrow\rho s+(1-\rho)g^2,\quad \theta\leftarrow\theta-\eta\,g/(\sqrt{s}+\varepsilon)\\ &\text{Adam:} && m\leftarrow\beta_1m+(1-\beta_1)g,\ \ v\leftarrow\beta_2v+(1-\beta_2)g^2,\\ & && \hat m=m/(1-\beta_1^t),\ \ \hat v=v/(1-\beta_2^t),\ \ \theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\varepsilon)\end{aligned}',
              'Valores típicos de Adam (Kingma y Ba, 2015): β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸. Las operaciones con g² y la división son por coordenada.')
    + deriv('Derivación: el descenso de gradiente en una cuadrática', '<p>Cerca de un mínimo, la pérdida se parece a ' + f(r'f(\theta)=\frac12\theta^\top H\theta') + '. En la base de vectores propios de ' + f('H') + ' cada coordenada evoluciona sola: ' + f(r'\theta_i^{(t+1)} = (1-\eta h_i)\,\theta_i^{(t)}') + ', o sea ' + f(r'\theta_i^{(t)}=(1-\eta h_i)^t\theta_i^{(0)}') + '.</p>'
        + '<p>Converge si ' + f(r'|1-\eta h_i|<1') + ' para todo ' + f('i') + ', es decir ' + f(r'0<\eta<2/h_{\max}') + '. La coordenada más lenta es la de ' + f(r'h_{\min}') + '. El mejor paso fijo iguala las dos peores tasas, ' + f(r'1-\eta h_{\min} = \eta h_{\max}-1') + ', lo que da</p>'
        + F(r'\eta^* = \frac{2}{h_{\min}+h_{\max}},\qquad \text{tasa} = \frac{\kappa-1}{\kappa+1},\qquad \kappa=\frac{h_{\max}}{h_{\min}}.')
        + '<p>Con ' + f(r'\kappa=50') + ' la tasa es ' + f(r'49/51\approx0{,}961') + ': hacen falta unas 173 iteraciones para reducir el error mil veces. El momentum bien elegido (Polyak, 1964) logra tasa ' + f(r'(\sqrt\kappa-1)/(\sqrt\kappa+1)\approx0{,}752') + ': unas 25 iteraciones en el mejor caso.</p>')
    + deriv('Derivación: la corrección de sesgo de Adam', '<p>Desarrollando la recursión con ' + f(r'm_0=0') + ':</p>'
        + F(r'm_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}g_i \ \Rightarrow\ \mathbb E[m_t] = \mathbb E[g]\,(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i} = \mathbb E[g]\,(1-\beta_1^{\,t})')
        + '<p>si la media del gradiente no cambia. Al principio ' + f(r'm_t') + ' está sesgado hacia cero (con ' + f(r'\beta_1=0{,}9') + ', en ' + f('t=1') + ' vale solo el 10 % del gradiente). Dividir por ' + f(r'1-\beta_1^t') + ' lo corrige; lo mismo para ' + f(r'v_t') + ' con ' + f(r'\beta_2') + ', cuyo sesgo dura mucho más (' + f(r'0{,}999^t') + '). '
          'Consecuencia: en el primer paso ' + f(r'\hat m_1=g_1') + ', ' + f(r'\hat v_1=g_1^2') + ' y el paso es ' + f(r'-\eta\,g_1/|g_1|\approx-\eta\operatorname{signo}(g_1)') + ': cada coordenada se mueve ' + f(r'\eta') + ', sin importar la escala de su gradiente.</p>')
    + deriv('Derivación: la varianza del gradiente de un minilote', '<p>Si ' + f(r'g_i') + ' es el gradiente del ejemplo ' + f('i') + ' y se sortean ' + f('B') + ' ejemplos con reposición, ' + f(r'\hat g=\frac1B\sum_{b}g_{i_b}') + ' cumple ' + f(r'\mathbb E[\hat g]=\bar g') + ' y, por independencia,</p>'
        + F(r'\mathbb E\lVert\hat g-\bar g\rVert^2 = \frac1B\cdot\frac1n\sum_{i=1}^n\lVert g_i-\bar g\rVert^2.')
        + '<p>Cuadruplicar el lote solo divide por 2 la desviación estándar del ruido. Por eso, al agrandar el lote se suele agrandar la tasa de aprendizaje (regla lineal de Goyal y coautores, 2017, con un calentamiento inicial).</p>')
    + receta('Cómo se entrena en la práctica', ['Empieza con Adam o AdamW (η ≈ 10⁻³) o con SGD con momentum 0,9; barre η en escala logarítmica mirando la pérdida de validación.',
        'Usa un <b>calendario</b> de tasa: calentamiento lineal las primeras iteraciones y después decaimiento (escalones o coseno).',
        'Si la pérdida se vuelve <code>nan</code>, baja η o recorta la norma del gradiente.',
        'Fija las semillas y registra la curva de entrenamiento y la de validación en cada época.'])
    + ojo('Adam converge rápido pero a veces generaliza peor que SGD con momentum en visión, y su regularización L2 dentro de la pérdida no equivale a weight decay (lo ves en <a href="#regularizacion">la lección de regularización</a>). No hay optimizador ganador para todo: compáralos en validación con la tasa bien ajustada para cada uno.'),
    demo(CUAD + """for nombre, eta, beta in [('GD η=0,035', 0.035, 0.0), ('momentum β=0,6', 0.035, 0.6), ('GD η=0,041 (diverge)', 0.041, 0.0)]:
    th, v = np.array([1.0, 1.0]), np.zeros(2)
    for t in range(60):
        v = beta * v + grad(th)
        th = th - eta * v
    print(f'{nombre:>22}: después de 60 pasos θ = {np.round(th, 5)}')""", 'Descenso de gradiente y momentum en un valle mal condicionado. Con η > 2/50 = 0,04 la coordenada empinada diverge.'),
    Ej('<p>Cuenta cuántas iteraciones necesitan el descenso de gradiente (' + f(r'\eta=0{,}035') + ', ' + f(r'\beta=0') + ') y el momentum (' + f(r'\eta=0{,}035') + ', ' + f(r'\beta=0{,}6') + ') para que ' + f(r'\lVert\theta\rVert<10^{-3}') + ' partiendo de ' + f('(1, 1)') + '. Guarda ' + c('[iter_gd, iter_momentum]') + '.</p>',
       CUAD + "def iteraciones(eta, beta, max_it=2000):\n    th, v = np.array([1.0, 1.0]), np.zeros(2)\n    for t in range(1, max_it + 1):\n        v = ...\n        th = ...\n        if np.linalg.norm(th) < 1e-3:\n            return t\n    return None\nresultado = [iteraciones(0.035, 0.0), iteraciones(0.035, 0.6)]",
       CUAD + "def iteraciones(eta, beta, max_it=2000):\n    th, v = np.array([1.0, 1.0]), np.zeros(2)\n    for t in range(1, max_it + 1):\n        v = beta * v + grad(th)\n        th = th - eta * v\n        if np.linalg.norm(th) < 1e-3:\n            return t\n    return None\nresultado = [iteraciones(0.035, 0.0), iteraciones(0.035, 0.6)]",
       'v = beta * v + grad(th); th = th − eta * v. Con beta = 0 es descenso de gradiente común.', orden=True),
    Ej('<p>Implementa tres pasos de Adam (' + f(r'\eta=0{,}1') + ', ' + f(r'\beta_1=0{,}9') + ', ' + f(r'\beta_2=0{,}999') + ', ' + f(r'\varepsilon=10^{-8}') + ') sobre ' + f(r'f(\theta)=\theta_1^2+100\,\theta_2^2') + ' desde ' + f('(1, 1)') + ' y guarda ' + f(r'\theta') + ' después de cada paso (6 números). '
       'Fíjate en que las dos coordenadas bajan igual aunque sus gradientes difieran 100 veces.</p>',
       "grad = lambda th: np.array([2 * th[0], 200 * th[1]])\nth, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)\nb1, b2, eta, eps = 0.9, 0.999, 0.1, 1e-8\ntray = []\nfor t in range(1, 4):\n    g = grad(th)\n    m = ...\n    v = ...\n    m_hat = ...\n    v_hat = ...\n    th = th - eta * m_hat / (np.sqrt(v_hat) + eps)\n    tray.append(th.copy())\nresultado = np.concatenate(tray)",
       "grad = lambda th: np.array([2 * th[0], 200 * th[1]])\nth, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)\nb1, b2, eta, eps = 0.9, 0.999, 0.1, 1e-8\ntray = []\nfor t in range(1, 4):\n    g = grad(th)\n    m = b1 * m + (1 - b1) * g\n    v = b2 * v + (1 - b2) * g ** 2\n    m_hat = m / (1 - b1 ** t)\n    v_hat = v / (1 - b2 ** t)\n    th = th - eta * m_hat / (np.sqrt(v_hat) + eps)\n    tray.append(th.copy())\nresultado = np.concatenate(tray)",
       'La corrección usa la potencia t del paso actual: m / (1 − b1**t).', orden=True),
    Ej('<p>Comprueba que la varianza del gradiente de un minilote baja como ' + f('1/B') + '. Para una regresión lineal con ' + f('w=0') + ' se dan los gradientes por ejemplo ' + c('Gi') + '. Sortea 2.000 minilotes de tamaño 8 y otros 2.000 de tamaño 32 (índices con reposición, primero los de 8), calcula para cada tamaño ' + f(r'\mathbb E\lVert\hat g-\bar g\rVert^2') + ' y guarda el cociente (debería estar cerca de 4).</p>',
       "rng = np.random.default_rng(0)\nn = 1000\nXr = rng.normal(0, 1, (n, 3))\nyr = Xr @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, n)\nGi = -2 * yr[:, None] * Xr               # gradiente de (y − x·w)² en w = 0, uno por fila\ng_bar = Gi.mean(axis=0)\nr = np.random.default_rng(1)\ndef var_lote(B):\n    idx = r.integers(0, n, (2000, B))\n    g_hat = ...\n    return np.mean(np.sum((g_hat - g_bar) ** 2, axis=1))\nresultado = var_lote(8) / var_lote(32)",
       "rng = np.random.default_rng(0)\nn = 1000\nXr = rng.normal(0, 1, (n, 3))\nyr = Xr @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, n)\nGi = -2 * yr[:, None] * Xr               # gradiente de (y − x·w)² en w = 0, uno por fila\ng_bar = Gi.mean(axis=0)\nr = np.random.default_rng(1)\ndef var_lote(B):\n    idx = r.integers(0, n, (2000, B))\n    g_hat = Gi[idx].mean(axis=1)\n    return np.mean(np.sum((g_hat - g_bar) ** 2, axis=1))\nresultado = var_lote(8) / var_lote(32)",
       'Gi[idx] tiene forma (2000, B, 3): promedia sobre el eje 1.'),
    propuestos([
        ('Para ' + f(r'f(\theta)=\frac12 h\theta^2') + ' con ' + f('h=4') + ', ¿para qué tasas converge el descenso de gradiente? ¿Qué pasa con ' + f(r'\eta=0{,}25') + ' y con ' + f(r'\eta=0{,}45') + '?',
         f(r'\theta_{t+1}=(1-4\eta)\theta_t') + ': converge si ' + f(r'|1-4\eta|<1') + ', o sea ' + f(r'0<\eta<0{,}5') + '. Con ' + f(r'\eta=0{,}25') + ' el factor es 0: llega en un paso (es ' + f('1/h') + ', el paso de Newton). Con ' + f(r'\eta=0{,}45') + ' el factor es ' + f(r'-0{,}8') + ': converge oscilando de signo.'),
        ('Muestra que el primer paso de Adam mueve cada coordenada aproximadamente ' + f(r'\eta') + ', y explica por qué eso es bueno y malo.',
         'Con ' + f('t=1') + ': ' + f(r'\hat m_1=g_1') + ', ' + f(r'\hat v_1=g_1^2') + ', paso ' + f(r'-\eta g_1/(|g_1|+\varepsilon)\approx-\eta\,\mathrm{signo}(g_1)') + '. Bueno: no depende de la escala del gradiente (coordenadas con gradientes chicos también avanzan). Malo: ignora la curvatura y los primeros pasos pueden ser demasiado grandes si ' + f(r'\eta') + ' lo es; por eso se usa calentamiento.'),
        ('Con ' + f(r'\kappa=100') + ', ¿cuántas iteraciones necesita el descenso de gradiente con el mejor paso fijo para reducir el error 1.000 veces? ¿Y el momentum de Polyak con sus parámetros óptimos?',
         'Tasa ' + f(r'99/101\approx0{,}9802') + ': ' + f(r'\ln 1000/(-\ln 0{,}9802)\approx 345') + ' iteraciones. Momentum: tasa ' + f(r'9/11\approx0{,}818') + ', ' + f(r'\ln1000/(-\ln0{,}818)\approx 34') + ' iteraciones.'),
    ]),
    check([
        ('¿Qué limita la tasa de aprendizaje máxima del descenso de gradiente?', 'La curvatura más grande: hace falta η < 2/h_max.'),
        ('¿Por qué Adam necesita corrección de sesgo?', 'Porque sus promedios móviles parten en cero y en los primeros pasos subestiman la media del gradiente y de su cuadrado.'),
        ('Si cuadruplicas el tamaño del lote, ¿qué pasa con el ruido del gradiente?', 'Su varianza se divide por 4 y su desviación estándar por 2.'),
    ]),
])

# ============================================================ 4 Regularización
POLI = """rng = np.random.default_rng(0)
x_tr = rng.uniform(-1, 1, 15); y_tr = np.sin(3 * x_tr) + rng.normal(0, 0.3, 15)
x_va = rng.uniform(-1, 1, 50); y_va = np.sin(3 * x_va) + rng.normal(0, 0.3, 50)
A_tr = np.polynomial.legendre.legvander(x_tr, 14)    # 15 variables (polinomios de Legendre hasta grado 14)
A_va = np.polynomial.legendre.legvander(x_va, 14)    # tantas como datos: puede interpolar el ruido
"""
regularizacion = Lec('regularizacion', 'Regularización: weight decay, dropout y early stopping', 'Weight decay como prior gaussiano, dropout como ensamble y como L2 adaptativa, y early stopping como ridge', 'Intermedio', [
    ideas('<b>Weight decay</b> es la estimación MAP con un prior gaussiano sobre los pesos; en Adam hay que aplicarlo desacoplado (AdamW), no como L2 dentro de la pérdida.',
          '<b>Dropout</b> apaga cada neurona con probabilidad ' + f('p') + ' al entrenar y escala por ' + f('1/(1-p)') + ' para que la esperanza no cambie: entrena a la vez un ensamble de ' + f('2^n') + ' subredes que comparten pesos.',
          '<b>Early stopping</b> detiene el entrenamiento cuando la validación deja de mejorar; para una pérdida cuadrática equivale aproximadamente a ridge con ' + f(r'\lambda\approx1/(\eta t)') + '.'),
    deriv('Derivación: weight decay es un prior gaussiano', '<p>Con un prior ' + f(r'w\sim\mathcal N(0,\tau^2I)') + ', la posterior cumple ' + f(r'-\log p(w\mid\mathcal D) = -\log p(\mathcal D\mid w) + \frac{1}{2\tau^2}\lVert w\rVert^2 + \text{cte}') + '. Minimizarla es minimizar la pérdida más ' + f(r'\frac\lambda2\lVert w\rVert^2') + ' con ' + f(r'\lambda=1/\tau^2') + ' (por ejemplo, con la pérdida sin promediar por ' + f('n') + '). '
        'El gradiente agrega ' + f(r'\lambda w') + ' y el paso de SGD queda</p>' + F(r'w\leftarrow (1-\eta\lambda)\,w - \eta\,\nabla\mathcal L(w),')
        + '<p>que encoge los pesos en cada paso: de ahí el nombre. En SGD ambas formas son lo mismo. En Adam no: si ' + f(r'\lambda w') + ' entra al gradiente, también se divide por ' + f(r'\sqrt{\hat v}') + ' y los pesos con gradientes grandes quedan menos regularizados. Loshchilov y Hutter (2019) proponen aplicar el encogimiento aparte (AdamW): ' + f(r'w\leftarrow w-\eta(\hat m/(\sqrt{\hat v}+\varepsilon)+\lambda w)') + '.</p>')
    + '<h3>Dropout</h3><p>Srivastava y coautores (2014): en cada paso de entrenamiento se sortea una máscara ' + f(r'm_i\sim\mathrm{Bernoulli}(1-p)') + ' por neurona y se usa ' + f(r'\tilde h_i = h_i m_i/(1-p)') + ' (<i>inverted dropout</i>). Como ' + f(r'\mathbb E[\tilde h_i]=h_i') + ', en prueba se usa la red completa sin cambios. '
      'Cada máscara define una subred; con ' + f('n') + ' neuronas hay ' + f('2^n') + ' subredes que comparten pesos, y la red completa en prueba aproxima el promedio de ese ensamble. Obliga a que ninguna neurona dependa de que otra específica esté presente.</p>'
    + deriv('Derivación: en un modelo lineal, dropout es una L2 adaptativa', '<p>Con ' + f(r'\hat y = \sum_iw_ix_iu_i') + ' y ' + f(r'u_i = m_i/(1-p)') + ', se tiene ' + f(r'\mathbb E[u_i]=1') + ' y ' + f(r'\mathrm{Var}(u_i) = \frac{(1-p)p}{(1-p)^2} = \frac{p}{1-p}') + '. Como ' + f(r'\mathbb E[(y-\hat y)^2] = (y-\mathbb E\hat y)^2 + \mathrm{Var}(\hat y)') + ' y las ' + f(r'u_i') + ' son independientes:</p>'
        + F(r'\mathbb E_m\big[(y-\hat y)^2\big] = (y-w^\top x)^2 + \frac{p}{1-p}\sum_i w_i^2x_i^2.')
        + '<p>Es error cuadrático más una penalización L2 en la que cada peso se castiga según el tamaño de su entrada: una ridge que se adapta a la escala de cada variable (Wager y coautores, 2013).</p>')
    + deriv('Idea: early stopping se parece a ridge', '<p>Con pérdida ' + f(r'\frac12(w-w^*)^\top H(w-w^*)') + ' y descenso de gradiente desde ' + f('w=0') + ', en la base propia de ' + f('H') + ':</p>'
        + F(r'w_i^{(t)} = \big[1-(1-\eta h_i)^t\big]\,w_i^*,\qquad w_i^{\text{ridge}} = \frac{h_i}{h_i+\lambda}\,w_i^*.')
        + '<p>Las direcciones con curvatura ' + f(r'h_i') + ' grande se aprenden rápido; las de curvatura chica (las más ruidosas) casi no se mueven si se para pronto. Ridge hace lo mismo con el factor ' + f(r'h_i/(h_i+\lambda)') + '. Para ' + f(r'\eta h_i') + ' chico, ' + f(r'(1-\eta h_i)^t\approx e^{-\eta h_it}') + ', y los dos factores se parecen con ' + f(r'\lambda\approx 1/(\eta t)') + ' (Goodfellow, Bengio y Courville, 2016, sección 7.8). Parar antes es regularizar más.</p>')
    + receta('Early stopping con paciencia', ['Evalúa la pérdida de validación al final de cada época.', 'Si mejora, guarda una copia de los parámetros y reinicia el contador.', 'Si no mejora durante ' + f('P') + ' épocas seguidas (la paciencia), detente.', 'Restaura los parámetros guardados: el modelo final es el de la mejor época, no el último.'])
    + ojo('El aumento de datos (rotar, recortar, cambiar el brillo, agregar ruido) también regulariza y suele ser lo más efectivo en imágenes, pero cada transformación debe preservar la etiqueta: girar 180° un 6 lo convierte en 9. Y todo lo que se elige mirando la validación (λ, p, la época de parada) se elige en validación, nunca en prueba.'),
    demo("""rng = np.random.default_rng(0)
h = np.array([1.0, 2.0, 3.0, 4.0])
p = 0.5
for _ in range(3):
    m = rng.random(4) > p                 # True = la neurona sigue encendida
    print('máscara', m.astype(int), ' salida', h * m / (1 - p))""",
         'Tres pasadas de entrenamiento con dropout (p = 0,5) sobre la misma capa: cada una usa una subred distinta.'),
    Ej('<p>Comprueba que el <i>inverted dropout</i> conserva la esperanza: con ' + c('h = [1, 2, 3, 4]') + ' y ' + f('p=0{,}3') + ', sortea 100.000 máscaras (' + c('rng.random((100000, 4)) > p') + ') y guarda el promedio de la salida escalada por neurona.</p>',
       "rng = np.random.default_rng(0)\nh = np.array([1.0, 2.0, 3.0, 4.0])\np = 0.3\nM = rng.random((100000, 4)) > p\nsalida = ...\nresultado = salida.mean(axis=0)",
       "rng = np.random.default_rng(0)\nh = np.array([1.0, 2.0, 3.0, 4.0])\np = 0.3\nM = rng.random((100000, 4)) > p\nsalida = h * M / (1 - p)\nresultado = salida.mean(axis=0)",
       'Multiplica por la máscara y divide por 1 − p.', orden=True),
    Ej('<p>Verifica la identidad de dropout en un modelo lineal. Con los ' + c('x') + ', ' + c('w') + ', ' + c('y') + ' de abajo y ' + f('p=0{,}3') + ', estima ' + f(r'\mathbb E_m[(y-\hat y)^2]') + ' con 200.000 máscaras y calcula la fórmula de la derivación. Guarda ' + c('[montecarlo, formula]') + '.</p>',
       "rng = np.random.default_rng(0)\nx = np.array([1.0, 2.0, -1.0, 0.5]); w = np.array([0.5, -0.3, 0.8, 1.0]); yv = 1.0; p = 0.3\nU = (rng.random((200000, 4)) > p) / (1 - p)\nmontecarlo = ...\nformula = ...\nresultado = [montecarlo, formula]",
       "rng = np.random.default_rng(0)\nx = np.array([1.0, 2.0, -1.0, 0.5]); w = np.array([0.5, -0.3, 0.8, 1.0]); yv = 1.0; p = 0.3\nU = (rng.random((200000, 4)) > p) / (1 - p)\nmontecarlo = np.mean((yv - (U * w * x).sum(axis=1)) ** 2)\nformula = (yv - w @ x) ** 2 + p / (1 - p) * np.sum(w ** 2 * x ** 2)\nresultado = [montecarlo, formula]",
       'ŷ por fila es (U * w * x).sum(axis=1). La fórmula: (y − w·x)² + p/(1 − p) Σ w²x².', orden=True),
    Ej('<p>Early stopping: con 15 datos y 15 polinomios de Legendre el modelo puede interpolar el ruido. Haz 30.000 pasos de descenso de gradiente (' + f(r'\eta=0{,}05') + ') sobre el error cuadrático medio de entrenamiento desde ' + f('w=0') + ', guarda el error de validación después de cada paso y entrega ' + c('[mejor_paso (desde 1), error_val_en_el_mejor, error_val_final]') + '.</p>',
       POLI + "w = np.zeros(15)\nval = []\nfor t in range(30000):\n    w -= ...\n    val.append(np.mean((A_va @ w - y_va) ** 2))\nval = np.array(val)\nresultado = [val.argmin() + 1, val.min(), val[-1]]",
       POLI + "w = np.zeros(15)\nval = []\nfor t in range(30000):\n    w -= 0.05 * (2 / len(y_tr)) * A_tr.T @ (A_tr @ w - y_tr)\n    val.append(np.mean((A_va @ w - y_va) ** 2))\nval = np.array(val)\nresultado = [val.argmin() + 1, val.min(), val[-1]]",
       'El gradiente del error cuadrático medio es (2/n) Aᵀ(Aw − y).', orden=True),
    propuestos([
        ('Si una red se entrena con dropout <i>clásico</i> (sin dividir por ' + f('1-p') + ' al entrenar), ¿qué hay que hacer en prueba? Con ' + f('p=0{,}2') + ', ¿por cuánto se escala en cada caso?',
         'En el clásico, al entrenar cada neurona aporta en promedio ' + f('(1-p)h') + ', así que en prueba se multiplican las activaciones (o los pesos salientes) por ' + f('1-p=0{,}8') + '. En el invertido se divide por 0,8 (multiplica por 1,25) al entrenar y en prueba no se toca nada.'),
        ('Para la identidad de dropout lineal, con ' + f(r'x=(1,\,2)') + ', ' + f(r'w=(1,\,1)') + ', ' + f('y=3') + ' y ' + f('p=0{,}5') + ', calcula el error esperado. ¿Qué peso se castiga más?',
         f(r'(3-3)^2 + \frac{0{,}5}{0{,}5}(1\cdot1+1\cdot4) = 5') + '. Se castiga más el peso de la entrada grande (' + f('x_2=2') + '): ' + f(r'w_2^2x_2^2=4') + ' contra 1.'),
        ('Con curvaturas ' + f(r'h=(10,\ 0{,}01)') + ', ' + f(r'\eta=0{,}05') + ' y ' + f('t=100') + ' pasos desde cero, calcula la fracción aprendida de ' + f(r'w^*') + ' en cada dirección y compárala con ridge con ' + f(r'\lambda=1/(\eta t)') + '.',
         'GD: ' + f(r'1-(1-0{,}5)^{100}\approx1') + ' y ' + f(r'1-(1-0{,}0005)^{100}\approx0{,}049') + '. Ridge con ' + f(r'\lambda=0{,}2') + ': ' + f(r'10/10{,}2\approx0{,}98') + ' y ' + f(r'0{,}01/0{,}21\approx0{,}048') + '. Casi iguales: la dirección de curvatura chica queda casi sin aprender.'),
    ]),
    check([
        ('¿Por qué en Adam conviene weight decay desacoplado?', 'Porque si λw entra al gradiente se divide por √v̂ y la regularización queda desigual entre pesos.'),
        ('¿Por qué inverted dropout divide por 1 − p al entrenar?', 'Para que la esperanza de cada activación sea la misma al entrenar y al predecir sin dropout.'),
        ('¿Con qué parámetros te quedas al usar early stopping?', 'Con los de la época de menor pérdida de validación, que guardaste en su momento.'),
    ]),
])

# ============================================================ 5 Convoluciones a fondo
CONV = DIG + """rng = np.random.default_rng(0)
Xc = np.stack([X[0].reshape(8, 8), X[1].reshape(8, 8)])   # una "imagen" de 2 canales de 8×8
W = rng.normal(0, 0.5, (3, 2, 3, 3))                     # 3 filtros de salida, 2 canales de entrada, 3×3
b = np.array([0.1, 0.0, -0.1])
"""
cnn = Lec('cnn', 'Convoluciones a fondo: tamaños, parámetros y campo receptivo', 'Relleno, paso, varios canales, cuántos parámetros y operaciones, cuánto ve cada neurona y cómo se calcula rápido', 'Avanzado', [
    ideas('Una capa convolucional tiene ' + f(r'(k^2C_{\text{ent}}+1)\,C_{\text{sal}}') + ' parámetros, sin importar el tamaño de la imagen: comparte pesos entre posiciones.',
          'El tamaño de la salida es ' + f(r'\lfloor (n+2p-k)/s\rfloor+1') + ' (entrada ' + f('n') + ', filtro ' + f('k') + ', relleno ' + f('p') + ', paso ' + f('s') + ').',
          'El <b>campo receptivo</b> crece con cada capa y se multiplica con los pasos y el pooling: así las capas profundas "ven" objetos completos.'),
    formula('Convolución con varios canales (lo que calculan las librerías)', r'Y[o,i,j] = b_o + \sum_{c=1}^{C_{\text{ent}}}\sum_{a=0}^{k-1}\sum_{e=0}^{k-1} W[o,c,a,e]\;X_{\text{rell}}[c,\ is+a,\ js+e]',
            'Técnicamente es una correlación cruzada (el filtro no se invierte). Como el filtro se aprende, da lo mismo: aprendería la versión invertida.')
    + deriv('Derivación: el tamaño de la salida', '<p>Con relleno ' + f('p') + ' la entrada mide ' + f('n+2p') + '. El filtro de ancho ' + f('k') + ' puede empezar en las posiciones ' + f(r'0, s, 2s,\dots') + ' mientras quepa: el último inicio válido es ' + f(r'\le n+2p-k') + '. El número de inicios es</p>'
        + F(r'n_{\text{sal}} = \Big\lfloor\frac{n+2p-k}{s}\Big\rfloor + 1.')
        + '<p>Con ' + f('s=1') + ' y ' + f('k') + ' impar, el relleno ' + f('p=(k-1)/2') + ' deja ' + f(r'n_{\text{sal}}=n') + ' (relleno "same"). Con ' + f('s=2') + ' la salida queda a la mitad.</p>')
    + deriv('Derivación: el campo receptivo', '<p>Sea ' + f(r'r_l') + ' el campo receptivo (en píxeles de la entrada) de una neurona de la capa ' + f('l') + ' y ' + f(r'j_l') + ' la distancia, en píxeles de la entrada, entre neuronas vecinas de esa capa (' + f(r'r_0=j_0=1') + '). '
        'Una neurona de la capa ' + f('l') + ' mira ' + f(r'k_l') + ' neuronas de la capa anterior, separadas por ' + f(r'j_{l-1}') + ' píxeles, y cada una ve ' + f(r'r_{l-1}') + ' píxeles. La unión mide</p>'
        + F(r'r_l = r_{l-1} + (k_l-1)\,j_{l-1},\qquad j_l = j_{l-1}\,s_l.')
        + '<p>Dos capas de 3×3 con paso 1 ven 5×5; tres ven 7×7. Un pooling de paso 2 duplica ' + f('j') + ' y desde ahí cada capa agranda el campo el doble de rápido.</p>')
    + '<h3>Parámetros y operaciones</h3>' + tabla(['capa', 'parámetros', 'multiplicaciones'], [
        ['densa ' + f(r'n_{\text{ent}}\to n_{\text{sal}}'), f(r'(n_{\text{ent}}+1)\,n_{\text{sal}}'), f(r'n_{\text{ent}}n_{\text{sal}}')],
        ['convolución ' + f(r'k\times k,\ C_{\text{ent}}\to C_{\text{sal}}'), f(r'(k^2C_{\text{ent}}+1)\,C_{\text{sal}}'), f(r'H_{\text{sal}}W_{\text{sal}}\,C_{\text{sal}}\,k^2C_{\text{ent}}')],
        ['convolución 1×1', f(r'(C_{\text{ent}}+1)\,C_{\text{sal}}'), f(r'H W\,C_{\text{sal}}C_{\text{ent}}')],
        ['pooling', '0', 'comparaciones o sumas']])
    + '<p>Ejemplo: de una imagen 32×32×3 a 32×32×16. Una capa densa necesitaría ' + f(r'(3072+1)\cdot16384\approx 5\cdot10^7') + ' parámetros; una convolución 3×3, ' + f(r'(27+1)\cdot16=448') + '. La convolución supone <b>localidad</b> (un píxel se relaciona con sus vecinos) y <b>equivarianza a traslaciones</b> (desplazar la entrada desplaza la salida); el pooling agrega algo de invarianza local.</p>'
    + '<p>La convolución 1×1 (Lin y coautores, 2014) es una capa densa aplicada en cada píxel sobre los canales: sirve para mezclar o reducir canales a bajo costo. Las convoluciones dilatadas (con huecos de ' + f('d') + ') tienen campo de ' + f('k+(k-1)(d-1)') + ' con los mismos parámetros.</p>'
    + '<h3>Cómo se calcula: im2col</h3><p>En vez de cuatro ciclos anidados, se copia cada parche de ' + f(r'C_{\text{ent}}\times k\times k') + ' como una fila de una matriz (' + f(r'n_{\text{sal}}^2') + ' filas) y la convolución entera queda como <b>una multiplicación de matrices</b> por los filtros aplanados (' + f(r'C_{\text{ent}}k^2\times C_{\text{sal}}') + '). Las GPU son muy rápidas multiplicando matrices.</p>'
    + ojo('Los gradientes también son convoluciones: el gradiente respecto del filtro es la correlación de la entrada con el gradiente de la salida, y el gradiente respecto de la entrada es la convolución "completa" del gradiente de la salida con el filtro invertido. Por eso una convolución de paso 2 se puede "deshacer" con una convolución transpuesta, que se usa para agrandar mapas en segmentación y en generadores.'),
    demo(DIG + """img = X[0].reshape(8, 8)
k = np.array([[1, 0, -1]] * 3, float)
def conv(img, k):
    m = img.shape[0] - k.shape[0] + 1
    return np.array([[(img[i:i+3, j:j+3] * k).sum() for j in range(m)] for i in range(m)])
corrida = np.roll(img, 1, axis=1); corrida[:, 0] = 0      # la imagen desplazada un píxel a la derecha
print('¿conv(desplazada) = desplazar(conv)?', np.allclose(conv(corrida, k)[:, 1:], conv(img, k)[:, :-1]))""",
         'Equivarianza: convolucionar la imagen desplazada da la salida desplazada (salvo en el borde).'),
    Ej('<p>Escribe ' + c('tam_salida(n, k, p, s)') + ' y guarda los tamaños para estos casos, en orden: ' + c('(32, 3, 1, 1)') + ', ' + c('(32, 5, 0, 1)') + ', ' + c('(224, 7, 3, 2)') + ', ' + c('(56, 3, 1, 2)') + ', ' + c('(7, 7, 0, 1)') + '.</p>',
       "def tam_salida(n, k, p, s):\n    return ...\ncasos = [(32, 3, 1, 1), (32, 5, 0, 1), (224, 7, 3, 2), (56, 3, 1, 2), (7, 7, 0, 1)]\nresultado = [tam_salida(*caso) for caso in casos]",
       "def tam_salida(n, k, p, s):\n    return (n + 2 * p - k) // s + 1\ncasos = [(32, 3, 1, 1), (32, 5, 0, 1), (224, 7, 3, 2), (56, 3, 1, 2), (7, 7, 0, 1)]\nresultado = [tam_salida(*caso) for caso in casos]",
       '(n + 2p − k) // s + 1 (división entera).', orden=True),
    Ej('<p>Calcula el campo receptivo después de cada capa de esta pila (filtro, paso): conv 3×3, conv 3×3, pooling 2×2 de paso 2, conv 3×3, conv 3×3, pooling 2×2 de paso 2. Guarda la lista de los 6 campos receptivos.</p>',
       "capas = [(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)]\nr, j = 1, 1\ncampos = []\nfor k, s in capas:\n    r = ...\n    j = ...\n    campos.append(r)\nresultado = campos",
       "capas = [(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)]\nr, j = 1, 1\ncampos = []\nfor k, s in capas:\n    r = r + (k - 1) * j\n    j = j * s\n    campos.append(r)\nresultado = campos",
       'Primero actualiza r con el j anterior y después j = j·s. Debería terminar en 16.', orden=True),
    Ej('<p>Implementa una convolución de varios canales con relleno y paso usando im2col: arma la matriz de parches ' + c('cols') + ' y multiplícala por los filtros aplanados. Aplícala a la imagen de 2 canales con ' + f('p=1') + ', ' + f('s=2') + ' (salida 3×4×4) y guarda la salida aplanada.</p>',
       CONV + """def conv_im2col(Xc, W, b, s=1, p=0):
    C, n, _ = Xc.shape
    Co, _, k, _ = W.shape
    Xp = np.pad(Xc, ((0, 0), (p, p), (p, p)))
    m = (n + 2 * p - k) // s + 1
    cols = np.array([Xp[:, i*s:i*s+k, j*s:j*s+k].ravel() for i in range(m) for j in range(m)])   # (m·m, C·k·k)
    out = ...                                                                                     # (m·m, Co)
    return out.T.reshape(Co, m, m)
Y = conv_im2col(Xc, W, b, s=2, p=1)
resultado = Y.ravel()""",
       CONV + """def conv_im2col(Xc, W, b, s=1, p=0):
    C, n, _ = Xc.shape
    Co, _, k, _ = W.shape
    Xp = np.pad(Xc, ((0, 0), (p, p), (p, p)))
    m = (n + 2 * p - k) // s + 1
    cols = np.array([Xp[:, i*s:i*s+k, j*s:j*s+k].ravel() for i in range(m) for j in range(m)])   # (m·m, C·k·k)
    out = cols @ W.reshape(Co, -1).T + b                                                          # (m·m, Co)
    return out.T.reshape(Co, m, m)
Y = conv_im2col(Xc, W, b, s=2, p=1)
resultado = Y.ravel()""",
       'W.reshape(Co, -1) aplana cada filtro en el mismo orden que los parches (canal, fila, columna).', orden=True),
    propuestos([
        ('La primera capa de ResNet-50 recibe 224×224×3 y aplica 64 filtros de 7×7 con paso 2 y relleno 3, sin sesgo. Calcula el tamaño de salida, los parámetros y las multiplicaciones.',
         'Salida ' + f(r'\lfloor(224+6-7)/2\rfloor+1=112') + ': 112×112×64. Parámetros ' + f(r'7\cdot7\cdot3\cdot64=9408') + '. Multiplicaciones ' + f(r'112^2\cdot64\cdot147\approx1{,}18\cdot10^8') + '.'),
        ('Compara dos convoluciones 3×3 seguidas con una de 5×5, ambas de ' + f('C') + ' a ' + f('C') + ' canales: campo receptivo, parámetros (sin sesgo) y no linealidades.',
         'Mismo campo (5×5). Parámetros ' + f(r'2\cdot9C^2=18C^2') + ' contra ' + f(r'25C^2') + ' (28 % menos), y dos ReLU en vez de una. Es el argumento de VGG (Simonyan y Zisserman, 2015) para usar solo filtros de 3×3.'),
        ('Demuestra que la convolución es equivariante a traslaciones y explica por qué el max pooling con paso 2 solo da invarianza aproximada.',
         'Si ' + f(r'X^\prime[i,j]=X[i-t,j-u]') + ', entonces ' + f(r'\sum_{a,b}W[a,b]X^\prime[i+a,j+b]=\sum_{a,b}W[a,b]X[i-t+a,j-u+b]=Y[i-t,j-u]') + ' (salvo bordes). El pooling de paso 2 toma el máximo de bloques fijos: un desplazamiento de 1 píxel puede sacar el máximo de un bloque y meterlo en el vecino, cambiando la salida; solo desplazamientos múltiplos de 2 dentro de la región se preservan exactamente.'),
    ]),
    check([
        ('¿De qué depende el número de parámetros de una convolución?', 'Del tamaño del filtro y de los canales de entrada y salida; no del tamaño de la imagen.'),
        ('¿Qué hace una convolución 1×1?', 'Mezcla los canales en cada píxel, como una capa densa aplicada en cada posición.'),
        ('¿Por qué im2col acelera las convoluciones?', 'Convierte la operación en una multiplicación de matrices, que el hardware hace muy rápido.'),
    ]),
])

# ============================================================ 6 Arquitecturas y transferencia
PROF = """rng = np.random.default_rng(0)
n, L = 32, 50
Ws = [rng.normal(0, 1 / np.sqrt(n), (n, n)) for _ in range(L)]
x0 = rng.normal(0, 1, n)
"""
resnet = Lec('resnet', 'De LeNet a ResNet, y aprendizaje por transferencia', 'Hitos de las redes convolucionales, por qué las conexiones residuales dejan pasar el gradiente y cómo reutilizar una red entrenada', 'Avanzado', [
    ideas('<b>LeNet-5</b> (LeCun y coautores, 1998) ya tenía la receta: convolución, submuestreo y capas densas, con unos 60 mil parámetros. <b>AlexNet</b> (2012) la escaló con ReLU, dropout y GPU; <b>VGG</b> (2015) apiló filtros de 3×3.',
          'Más capas no siempre entrenan mejor: redes "planas" muy profundas tienen <b>más</b> error de entrenamiento. <b>ResNet</b> (He y coautores, 2016) suma un atajo: ' + f(r'x_{l+1}=x_l+F(x_l)') + '.',
          'Con el atajo, el gradiente que llega a una capa temprana es una <b>suma</b> y no solo un producto de jacobianos: tiene un camino directo que no se apaga.',
          '<b>Transferencia</b>: usar las capas de una red entrenada en una tarea grande como extractor de variables para otra tarea con pocos datos.'),
    tabla(['red', 'año', 'qué aportó'], [
        ['LeNet-5', '1998', 'convolución + submuestreo + densas para dígitos; ~60 mil parámetros'],
        ['AlexNet', '2012', 'ReLU, dropout, aumento de datos y GPU; ganó ImageNet por amplio margen'],
        ['VGG', '2015', 'solo filtros 3×3 apilados, redes de 16 a 19 capas'],
        ['GoogLeNet / Inception', '2015', 'ramas en paralelo con convoluciones 1×1 para reducir costo'],
        ['ResNet', '2016', 'conexiones residuales: redes de 50, 101 y 152 capas que sí entrenan'],
        ['vision transformers', '2021', 'dividir la imagen en parches y usar atención (ver <a href="../llm/#atencion">atención</a>)']])
    + deriv('Derivación: por qué la conexión residual ayuda al gradiente', '<p>En una red plana ' + f(r'x_{l+1}=F_l(x_l)') + ', la regla de la cadena da un producto de jacobianos:</p>'
        + F(r'\frac{\partial\mathcal L}{\partial x_l} = \frac{\partial\mathcal L}{\partial x_L}\prod_{i=l}^{L-1}\frac{\partial F_i}{\partial x_i}.')
        + '<p>Si los jacobianos achican (norma menor que 1), el producto se desvanece exponencialmente con la profundidad; si agrandan, explota. Con bloques residuales ' + f(r'x_{i+1}=x_i+F_i(x_i)') + ', sumando desde ' + f('l') + ' hasta ' + f('L') + ':</p>'
        + F(r'x_L = x_l + \sum_{i=l}^{L-1}F_i(x_i)\ \Rightarrow\ \frac{\partial\mathcal L}{\partial x_l} = \frac{\partial\mathcal L}{\partial x_L}\Big(I + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1}F_i(x_i)\Big).')
        + '<p>El término ' + f('I') + ' lleva el gradiente de la salida directo a cualquier capa (He y coautores, 2016b). Además, si a un bloque no le conviene hacer nada, le basta con ' + f(r'F_i\approx0') + ', que es fácil; en una red plana tendría que aprender la identidad.</p>')
    + ojo('El atajo solo no basta: si cada rama suma una señal de tamaño parecido a la entrada, la varianza crece con cada bloque y el gradiente puede explotar. Por eso los bloques llevan batch norm, y es común inicializar en cero la última γ de cada rama (Goyal y coautores, 2017) o escalar las ramas por ' + f(r'1/\sqrt L') + ': al empezar, la red es casi la identidad.')
    + '<h3>Aprendizaje por transferencia</h3>' + receta('Cómo reutilizar una red entrenada', [
        '<b>Extraer variables</b>: congela la red preentrenada, quítale la última capa y entrena solo un clasificador sobre sus activaciones. Funciona con muy pocos datos.',
        '<b>Ajuste fino</b>: parte de los pesos preentrenados y entrena también las capas superiores (o todas) con una tasa de aprendizaje chica, para no borrar lo aprendido.',
        'Elige según cuántos datos tienes y cuánto se parecen a los originales: pocos y parecidos, congela; muchos o distintos, ajusta más capas.',
        'La validación decide cuántas capas descongelar y la tasa. Las capas tempranas (bordes, texturas) transfieren mejor que las finales (Yosinski y coautores, 2014).'])
    + ojo('La transferencia no es gratis: si la tarea de origen es muy distinta, las variables pueden ser peores que los datos crudos ("transferencia negativa"). Y ojo con las fugas: si la red se preentrenó con imágenes que después usas para evaluar, la evaluación queda optimista.'),
    demo("""def parametros_conv(k, c_ent, c_sal): return (k * k * c_ent + 1) * c_sal
def parametros_densa(n_ent, n_sal): return (n_ent + 1) * n_sal
vgg_bloque = 2 * parametros_conv(3, 64, 64)
uno_5x5 = parametros_conv(5, 64, 64)
print('dos 3×3 de 64 canales:', vgg_bloque, '   una 5×5:', uno_5x5)
print('la densa final de VGG-16 (7·7·512 → 4096):', parametros_densa(7 * 7 * 512, 4096))""",
         'En VGG la mayoría de los parámetros está en las capas densas del final, no en las convoluciones.'),
    Ej('<p>Cuenta los parámetros, capa por capa, de una LeNet-5 moderna para imágenes de 32×32 en escala de grises (con todas las conexiones entre canales): conv 5×5 de 1 a 6 canales, pooling, conv 5×5 de 6 a 16, pooling (queda 5×5×16), densa a 120, densa a 84 y densa a 10. Guarda la lista de los 5 conteos de las capas con parámetros.</p>',
       "def parametros_conv(k, c_ent, c_sal):\n    return ...\ndef parametros_densa(n_ent, n_sal):\n    return ...\nresultado = [parametros_conv(5, 1, 6), parametros_conv(5, 6, 16), parametros_densa(5 * 5 * 16, 120),\n             parametros_densa(120, 84), parametros_densa(84, 10)]",
       "def parametros_conv(k, c_ent, c_sal):\n    return (k * k * c_ent + 1) * c_sal\ndef parametros_densa(n_ent, n_sal):\n    return (n_ent + 1) * n_sal\nresultado = [parametros_conv(5, 1, 6), parametros_conv(5, 6, 16), parametros_densa(5 * 5 * 16, 120),\n             parametros_densa(120, 84), parametros_densa(84, 10)]",
       'Cada filtro tiene k·k·c_ent pesos y un sesgo. El total debería ser 61.706.', orden=True),
    Ej('<p>Compara el gradiente en una red plana y en una residual de 50 capas tanh de ancho 32, con los mismos pesos. Plana: ' + f(r'h\leftarrow\tanh(Wh)') + '. Residual: ' + f(r'h\leftarrow h+\alpha\tanh(Wh)') + ' con ' + f(r'\alpha=1/\sqrt{50}') + '. Propaga hacia atrás un gradiente unitario ' + c('g = 1/√n') + ' en cada coordenada y guarda ' + c('[norma_plana, norma_residual]') + ' del gradiente que llega a la entrada.</p>',
       PROF + """def norma_grad(residual, alpha=1 / np.sqrt(L)):
    h, acts = x0, []
    for W in Ws:
        a = np.tanh(W @ h); acts.append(a)
        h = h + alpha * a if residual else a
    g = np.ones(n) / np.sqrt(n)
    for W, a in zip(Ws[::-1], acts[::-1]):
        g_rama = W.T @ ((1 - a ** 2) * g)          # gradiente a través de tanh(W h)
        g = ...
    return np.linalg.norm(g)
resultado = [norma_grad(False), norma_grad(True)]""",
       PROF + """def norma_grad(residual, alpha=1 / np.sqrt(L)):
    h, acts = x0, []
    for W in Ws:
        a = np.tanh(W @ h); acts.append(a)
        h = h + alpha * a if residual else a
    g = np.ones(n) / np.sqrt(n)
    for W, a in zip(Ws[::-1], acts[::-1]):
        g_rama = W.T @ ((1 - a ** 2) * g)          # gradiente a través de tanh(W h)
        g = g + alpha * g_rama if residual else g_rama
    return np.linalg.norm(g)
resultado = [norma_grad(False), norma_grad(True)]""",
       'En la residual el gradiente es el que viene por el atajo (g) más el de la rama escalado por alpha.', orden=True),
    Ej('<p>Transferencia con pocos datos. Una red entrenada para reconocer los 10 dígitos en un grupo de imágenes (A) se reutiliza para otra tarea, <b>¿el dígito es impar?</b>, en otras imágenes (B) de las que solo 20 o 40 tienen etiqueta. Compara una regresión logística sobre los píxeles con una sobre la capa oculta de la red (congelada). Guarda ' + c('[px_20, red_20, px_40, red_40]') + ' (exactitud en las imágenes de prueba de B).</p>',
       DIG + """from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
idx = np.random.default_rng(0).permutation(len(X))
A, B = idx[:900], idx[900:]
red = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=0).fit(X[A], y[A])   # tarea de origen
def variables(Z):
    return ...                                 # activaciones ReLU de la capa oculta
impar = y % 2
prueba = B[300:]
res = []
for n_et in [20, 40]:
    tr = B[:n_et]
    px = LogisticRegression(max_iter=2000).fit(X[tr], impar[tr]).score(X[prueba], impar[prueba])
    rd = LogisticRegression(max_iter=2000).fit(variables(X[tr]), impar[tr]).score(variables(X[prueba]), impar[prueba])
    res += [px, rd]
resultado = res""",
       DIG + """from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
idx = np.random.default_rng(0).permutation(len(X))
A, B = idx[:900], idx[900:]
red = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=0).fit(X[A], y[A])   # tarea de origen
def variables(Z):
    return np.maximum(0, Z @ red.coefs_[0] + red.intercepts_[0])   # activaciones ReLU de la capa oculta
impar = y % 2
prueba = B[300:]
res = []
for n_et in [20, 40]:
    tr = B[:n_et]
    px = LogisticRegression(max_iter=2000).fit(X[tr], impar[tr]).score(X[prueba], impar[prueba])
    rd = LogisticRegression(max_iter=2000).fit(variables(X[tr]), impar[tr]).score(variables(X[prueba]), impar[prueba])
    res += [px, rd]
resultado = res""",
       'red.coefs_[0] y red.intercepts_[0] son los pesos y sesgos de la primera capa; aplica ReLU.', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Un bloque residual de ResNet-34 tiene dos convoluciones 3×3 de 64 a 64 canales sin sesgo, cada una con batch norm. ¿Cuántos parámetros aprendibles tiene?',
         'Convoluciones: ' + f(r'2\cdot 3\cdot3\cdot64\cdot64 = 73.728') + '. Batch norm: ' + f(r'2\cdot(64+64)=256') + '. Total ' + f('73.984') + '.'),
        ('Cuando un bloque cambia de 64 a 128 canales y reduce el tamaño a la mitad, el atajo no puede ser la identidad. ¿Qué se usa y cuántos parámetros agrega?',
         'Una convolución 1×1 de paso 2 de 64 a 128 canales (proyección): ' + f(r'64\cdot128=8.192') + ' pesos (más batch norm, 256 parámetros).'),
        ('Una red escalar plana tiene 30 capas, cada una con derivada 0,8. Otra residual tiene ' + f(r'x_{l+1}=x_l+f_l(x_l)') + ' con ' + f(r"f_l^{\prime}=-0{,}2") + '. Compara las derivadas de la salida respecto de la entrada.',
         'Plana: ' + f(r'0{,}8^{30}\approx1{,}2\cdot10^{-3}') + '. Residual: cada bloque tiene derivada ' + f(r'1-0{,}2=0{,}8') + ' y da lo mismo, ' + f(r'0{,}8^{30}') + '. Moraleja: el atajo ayuda porque al inicio las ramas son chicas (derivadas cercanas a 1); por eso se inicializan cerca de cero o se escalan.'),
    ]),
    check([
        ('¿Qué problema resolvió ResNet?', 'Que redes planas muy profundas tenían más error de entrenamiento que las menos profundas, por gradientes que no llegaban.'),
        ('¿Cuándo congelas la red preentrenada y cuándo la ajustas?', 'Con pocos datos parecidos, congela y entrena solo la cabeza; con más datos o datos distintos, ajusta más capas con tasa chica.'),
        ('¿Por qué las capas tempranas transfieren mejor?', 'Porque aprenden patrones generales (bordes, texturas) que sirven para muchas tareas.'),
    ]),
])

# ============================================================ 7 Recurrentes
RNN = """rng = np.random.default_rng(0)
d_x, d_h, T = 3, 5, 6
U = rng.normal(0, 0.5, (d_h, d_x))      # entrada → estado
W = rng.normal(0, 0.5, (d_h, d_h))      # estado → estado (el mismo en cada paso)
b = np.zeros(d_h)
xs = rng.normal(0, 1, (T, d_x))         # una secuencia de 6 vectores
"""
JAC = """rng = np.random.default_rng(0)
n, T = 20, 50
Q, _ = np.linalg.qr(rng.normal(0, 1, (n, n)))   # matriz ortogonal: todos sus valores singulares valen 1
xs = rng.normal(0, 0.1, (T, n))
"""
rnn = Lec('rnn', 'Redes recurrentes, gradientes que se desvanecen y LSTM', 'Retropropagación en el tiempo, la cota del producto de jacobianos, recorte del gradiente y por qué la celda de la LSTM conserva la memoria', 'Avanzado', [
    ideas('Una red recurrente aplica <b>la misma</b> transformación en cada paso: ' + f(r'h_t=\tanh(Wh_{t-1}+Ux_t+b)') + '. El estado ' + f(r'h_t') + ' resume lo leído hasta ' + f('t') + '.',
          'El gradiente respecto de un estado lejano es un producto de ' + f('T-k') + ' jacobianos: se desvanece si ' + f(r'\lVert W\rVert\max|\tanh^{\prime}|<1') + ' y puede explotar si es mayor que 1.',
          'La <b>LSTM</b> agrega una celda ' + f(r'c_t=f_t\odot c_{t-1}+i_t\odot g_t') + ': el camino de la memoria es una suma regulada por compuertas, no una multiplicación por ' + f('W') + ' en cada paso.'),
    '<p>Entrenar una red recurrente es aplicar backpropagation a la red <b>desenrollada</b> en el tiempo (BPTT): una red profunda de ' + f('T') + ' capas que comparten pesos. El gradiente respecto de ' + f('W') + ' suma las contribuciones de todos los pasos.</p>'
    + deriv('Derivación: por qué el gradiente se desvanece o explota', '<p>Con ' + f(r'h_t=\tanh(a_t)') + ' y ' + f(r'a_t=Wh_{t-1}+Ux_t+b') + ', el jacobiano de un paso es ' + f(r'\frac{\partial h_t}{\partial h_{t-1}}=D_tW') + ' con ' + f(r'D_t=\mathrm{diag}(1-h_t^2)') + '. Para llegar del paso ' + f('T') + ' al ' + f('k') + ':</p>'
        + F(r'\frac{\partial h_T}{\partial h_k}=\prod_{t=k+1}^{T}D_tW,\qquad \Big\lVert\frac{\partial h_T}{\partial h_k}\Big\rVert\le\prod_{t=k+1}^{T}\lVert D_t\rVert\,\lVert W\rVert\le\big(\gamma\,\sigma_{\max}(W)\big)^{T-k},')
        + '<p>con ' + f(r'\gamma=\max|\tanh^{\prime}|\le1') + ' y ' + f(r'\sigma_{\max}') + ' el mayor valor singular. Si ' + f(r'\gamma\sigma_{\max}<1') + ' la cota cae exponencialmente: la red no puede aprender dependencias largas porque su señal de error no llega (Bengio, Simard y Frasconi, 1994). '
          'Al revés, ' + f(r'\gamma\sigma_{\max}>1') + ' es condición necesaria (no suficiente) para que el producto crezca exponencialmente y el gradiente explote (Pascanu, Mikolov y Bengio, 2013).</p>')
    + receta('Remedios', ['<b>Recorte del gradiente</b> por norma: si ' + f(r'\lVert g\rVert>\tau') + ', usar ' + f(r'g\,\tau/\lVert g\rVert') + '. Mantiene la dirección y evita pasos gigantes cuando explota.',
        '<b>Inicialización</b> ortogonal o cercana a la identidad para ' + f('W') + '.',
        '<b>Compuertas</b> (LSTM, GRU) que crean un camino aditivo para la memoria.',
        'BPTT truncado: propagar hacia atrás solo los últimos ' + f('k') + ' pasos, a cambio de no ver dependencias más largas.'])
    + formula('LSTM (Hochreiter y Schmidhuber, 1997, con compuerta de olvido de Gers y coautores, 2000)', r'\begin{aligned}i_t&=\sigma(W_ix_t+V_ih_{t-1}+b_i), & f_t&=\sigma(W_fx_t+V_fh_{t-1}+b_f),\\ g_t&=\tanh(W_gx_t+V_gh_{t-1}+b_g), & o_t&=\sigma(W_ox_t+V_oh_{t-1}+b_o),\\ c_t&=f_t\odot c_{t-1}+i_t\odot g_t, & h_t&=o_t\odot\tanh(c_t).\end{aligned}',
              'i: cuánto escribir; f: cuánto conservar; g: qué escribir; o: cuánto mostrar.')
    + deriv('Por qué la celda ayuda', '<p>Por el camino de la celda, ' + f(r'\partial c_t/\partial c_{t-1}=\mathrm{diag}(f_t)') + ' (más términos que pasan por ' + f(r'h_{t-1}') + '). No hay multiplicación por ' + f('W') + ' ni por la derivada de una tanh: si la red aprende ' + f(r'f_t\approx1') + ', el gradiente viaja muchos pasos casi sin cambiar. '
        'Es la misma idea de la conexión residual, en el tiempo. Por eso se suele inicializar el sesgo de olvido en 1 (Jozefowicz, Zaremba y Sutskever, 2015): al inicio ' + f(r'f\approx\sigma(1)\approx0{,}73') + ' y la memoria no se borra.</p>')
    + '<p>La <b>GRU</b> (Cho y coautores, 2014) simplifica: dos compuertas y sin celda separada, con ' + f('3/4') + ' de los parámetros. Las redes <b>bidireccionales</b> leen la secuencia en ambos sentidos (útil para etiquetar, no para predecir el futuro). Hoy los <a href="../llm/#atencion">transformers</a> reemplazaron a las recurrentes en texto porque conectan cualquier par de posiciones en un paso y se entrenan en paralelo, pero las recurrentes siguen siendo útiles en series de tiempo y dispositivos chicos.</p>'
    + ojo('Una recurrente procesa la secuencia de a un paso: no se puede paralelizar en el tiempo al entrenar. Y para series de tiempo, la separación de entrenamiento, validación y prueba debe respetar el orden temporal: nunca entrenar con el futuro para predecir el pasado.'),
    demo("""for w in [0.9, 1.0, 1.1]:
    print(f'red lineal escalar h_t = {w}·h_(t−1):  derivada de h_50 respecto de h_0 = {w ** 50:.4g}')""",
         'En el caso más simple (lineal y escalar) el producto de jacobianos es una potencia.'),
    Ej('<p>Completa la pasada hacia adelante de la red recurrente (estado inicial cero) y guarda el estado final ' + f(r'h_6') + '.</p>',
       RNN + "h = np.zeros(d_h)\nfor x in xs:\n    h = ...\nresultado = h",
       RNN + "h = np.zeros(d_h)\nfor x in xs:\n    h = np.tanh(W @ h + U @ x + b)\nresultado = h",
       'h = np.tanh(W @ h + U @ x + b), con el mismo W y U en cada paso.', orden=True),
    Ej('<p>Mide el producto de jacobianos ' + f(r'\partial h_{50}/\partial h_0') + ' de una red tanh con ' + f(r'W=a\,Q') + ' (' + f('Q') + ' ortogonal) para ' + f(r'a=0{,}5,\ 1{,}0,\ 1{,}5') + '. Acumula ' + f(r'J\leftarrow D_tWJ') + ' en cada paso y guarda ' + c('log10') + ' de su norma espectral (' + c('np.linalg.norm(J, 2)') + ') para cada ' + f('a') + '.</p>',
       JAC + "def log_norma(a):\n    W = a * Q\n    h, J = np.zeros(n), np.eye(n)\n    for x in xs:\n        h = np.tanh(W @ h + x)\n        J = ...\n    return np.log10(np.linalg.norm(J, 2))\nresultado = [log_norma(a) for a in [0.5, 1.0, 1.5]]",
       JAC + "def log_norma(a):\n    W = a * Q\n    h, J = np.zeros(n), np.eye(n)\n    for x in xs:\n        h = np.tanh(W @ h + x)\n        J = np.diag(1 - h ** 2) @ W @ J\n    return np.log10(np.linalg.norm(J, 2))\nresultado = [log_norma(a) for a in [0.5, 1.0, 1.5]]",
       'D_t = np.diag(1 − h**2) usa el h recién calculado. Deberías ver algo como −15, −1 y +2: se desvanece, se mantiene más o menos y explota.', orden=True, rt=0.01),
    Ej('<p>Implementa el recorte por norma con umbral ' + f(r'\tau=5') + ' y aplícalo a los tres gradientes de abajo. Guarda los tres vectores recortados, concatenados.</p>',
       "def recortar(g, tau=5.0):\n    norma = np.linalg.norm(g)\n    return ...\ngs = [np.array([3.0, 4.0]), np.array([30.0, 40.0]), np.array([-6.0, 8.0])]\nresultado = np.concatenate([recortar(g) for g in gs])",
       "def recortar(g, tau=5.0):\n    norma = np.linalg.norm(g)\n    return g * tau / norma if norma > tau else g\ngs = [np.array([3.0, 4.0]), np.array([30.0, 40.0]), np.array([-6.0, 8.0])]\nresultado = np.concatenate([recortar(g) for g in gs])",
       'Si la norma supera tau, escala por tau/norma; si no, devuelve g tal cual.', orden=True),
    Ej('<p>Un paso de LSTM. Los pesos vienen apilados en el orden de PyTorch (' + f('i, f, g, o') + '), con el sesgo de olvido en 1. Calcula ' + f(r'c_t') + ' y ' + f(r'h_t') + ' y guarda ' + c('np.concatenate([c, h])') + '.</p>',
       "rng = np.random.default_rng(0)\nd_x, d_h = 3, 4\nWx = rng.normal(0, 0.5, (4 * d_h, d_x)); Wh = rng.normal(0, 0.5, (4 * d_h, d_h))\nb = np.zeros(4 * d_h); b[d_h:2 * d_h] = 1.0         # sesgo de la compuerta de olvido\nx = rng.normal(0, 1, d_x); h_prev = 0.5 * rng.normal(0, 1, d_h); c_prev = rng.normal(0, 1, d_h)\nsig = lambda z: 1 / (1 + np.exp(-z))\na = Wx @ x + Wh @ h_prev + b\ni, f_, g, o = sig(a[:d_h]), sig(a[d_h:2 * d_h]), np.tanh(a[2 * d_h:3 * d_h]), sig(a[3 * d_h:])\nc = ...\nh = ...\nresultado = np.concatenate([c, h])",
       "rng = np.random.default_rng(0)\nd_x, d_h = 3, 4\nWx = rng.normal(0, 0.5, (4 * d_h, d_x)); Wh = rng.normal(0, 0.5, (4 * d_h, d_h))\nb = np.zeros(4 * d_h); b[d_h:2 * d_h] = 1.0         # sesgo de la compuerta de olvido\nx = rng.normal(0, 1, d_x); h_prev = 0.5 * rng.normal(0, 1, d_h); c_prev = rng.normal(0, 1, d_h)\nsig = lambda z: 1 / (1 + np.exp(-z))\na = Wx @ x + Wh @ h_prev + b\ni, f_, g, o = sig(a[:d_h]), sig(a[d_h:2 * d_h]), np.tanh(a[2 * d_h:3 * d_h]), sig(a[3 * d_h:])\nc = f_ * c_prev + i * g\nh = o * np.tanh(c)\nresultado = np.concatenate([c, h])",
       'c = f·c_prev + i·g y h = o·tanh(c), todo elemento a elemento.', orden=True),
    propuestos([
        ('En una red lineal escalar ' + f(r'h_t=wh_{t-1}') + ', calcula ' + f(r'\partial h_{50}/\partial h_0') + ' para ' + f('w=0{,}9') + ' y ' + f('w=1{,}1') + '. ¿Cuántos pasos hacen falta, con ' + f('w=0{,}9') + ', para que la señal caiga bajo 1 %?',
         f(r'0{,}9^{50}\approx0{,}0052') + ' y ' + f(r'1{,}1^{50}\approx117{,}4') + '. ' + f(r'0{,}9^k<0{,}01\iff k>\ln0{,}01/\ln0{,}9\approx43{,}7') + ': 44 pasos.'),
        ('Cuenta los parámetros de una LSTM y de una GRU con entrada de dimensión 100 y estado de 256 (un sesgo por compuerta).',
         'LSTM: ' + f(r'4\,[256(256+100)+256]=4\cdot91.392=365.568') + '. GRU: ' + f(r'3\cdot91.392=274.176') + '. (PyTorch usa dos sesgos por compuerta y suma ' + f(r'4\cdot256') + ' o ' + f(r'3\cdot256') + ' más.)'),
        ('Muestra que si ' + f(r'f_t=1') + ' e ' + f(r'i_t=0') + ' en todos los pasos, la celda de la LSTM conserva exactamente su valor y su gradiente. ¿Qué limita a una RNN simple para hacer lo mismo?',
         'Con ' + f(r'f=1,\ i=0') + ': ' + f(r'c_t=c_{t-1}') + ' y ' + f(r'\partial c_t/\partial c_{t-1}=I') + ' en cada paso, así que ' + f(r'\partial c_T/\partial c_k=I') + '. En la RNN simple el estado pasa siempre por ' + f(r'\tanh(W\cdot)') + ': para conservarlo necesitaría ' + f('W=I') + ' y quedarse en la zona lineal de tanh, y además cualquier entrada lo modifica.'),
    ]),
    check([
        ('¿Por qué una RNN simple no aprende dependencias de 100 pasos?', 'Porque el gradiente es un producto de 100 jacobianos que, si achican, lo hacen desaparecer.'),
        ('¿Qué hace el recorte del gradiente y qué no hace?', 'Evita pasos gigantes cuando el gradiente explota; no arregla que se desvanezca.'),
        ('¿Para qué sirve la compuerta de olvido?', 'Para decidir cuánto de la memoria anterior se conserva; con valores cercanos a 1 deja pasar el gradiente.'),
    ]),
])

# ============================================================ 8 Visión
DET = """cajas = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [100, 100, 140, 140],
                  [11, 9, 49, 51], [102, 98, 138, 141], [60, 60, 80, 80]], float)   # (x1, y1, x2, y2)
puntajes = np.array([0.9, 0.8, 0.75, 0.6, 0.7, 0.3])
def iou(a, b):
    ancho = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    alto = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ancho * alto
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)
"""
vision = Lec('vision', 'Visión por computador: detección, IoU y segmentación', 'Qué tareas hay, cómo se mide si una caja está bien, supresión de no máximos, AP y mAP, y segmentación con IoU y Dice', 'Avanzado', [
    ideas('<b>Clasificar</b> dice qué hay; <b>detectar</b> dice qué hay y dónde (cajas con clase y puntaje); <b>segmentar</b> asigna una clase a cada píxel (semántica) o separa cada objeto (por instancia).',
          'La <b>IoU</b> (intersección sobre unión) mide cuánto coincide una caja predicha con la real. Una detección es correcta si su IoU con una caja real de su clase supera un umbral (0,5 es lo clásico).',
          'Un detector entrega muchas cajas casi iguales: la <b>supresión de no máximos</b> (NMS) se queda con la de mayor puntaje y borra las que se le traslapan.',
          'La métrica estándar es el <b>AP</b> por clase (área bajo la curva precisión–recall) y su promedio, el <b>mAP</b>.'),
    formula('Intersección sobre unión y coeficiente de Dice', r'\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad \mathrm{Dice}(A,B)=\frac{2|A\cap B|}{|A|+|B|}')
    + deriv('Derivación: Dice y IoU miden lo mismo con otra escala', '<p>Sea ' + f(r'I=|A\cap B|') + ' y ' + f(r'U=|A\cup B|=|A|+|B|-I') + '. Entonces ' + f(r'|A|+|B|=U+I') + ' y</p>'
        + F(r'\mathrm{Dice}=\frac{2I}{U+I}=\frac{2\,(I/U)}{1+I/U}=\frac{2\,\mathrm{IoU}}{1+\mathrm{IoU}}.')
        + '<p>Es una función creciente: ordenan igual a los modelos para una imagen, pero Dice es siempre mayor o igual (por ejemplo, IoU 0,5 equivale a Dice 0,667). Al promediar sobre muchas imágenes sí pueden dar órdenes distintos, porque la transformación no es lineal.</p>')
    + '<h3>Detectores</h3><p>Los de <b>dos etapas</b> (R-CNN y sucesores; Faster R-CNN de Ren y coautores, 2015) primero proponen regiones con una red y después clasifican y ajustan cada una. Los de <b>una etapa</b> (YOLO de Redmon y coautores, 2016; SSD) predicen directamente, en una grilla, cajas relativas a <i>anclas</i> de tamaños fijos, y son más rápidos. '
      'En ambos, la red predice desplazamientos de la caja y una probabilidad por clase, y la pérdida combina clasificación y regresión de la caja. Después se aplica NMS.</p>'
    + receta('AP de una clase', ['Ordena todas las detecciones de esa clase (en todas las imágenes) por puntaje, de mayor a menor.',
        'Marca cada una como verdadero positivo si su IoU con una caja real no usada supera el umbral (cada caja real se usa una vez); si no, falso positivo.',
        'Recorre la lista acumulando: precisión ' + f(r'=TP/(TP+FP)') + ' y recall ' + f(r'=TP/\#\text{cajas reales}') + '.',
        'Haz la precisión monótona: en cada punto, el máximo de la precisión desde ahí hacia la derecha.',
        'AP = ' + f(r'\sum_k (r_k-r_{k-1})\,p^{\text{interp}}_k') + '. El mAP promedia sobre clases (y en COCO, además, sobre umbrales de IoU de 0,50 a 0,95).'])
    + '<h3>Segmentación</h3><p>Las redes totalmente convolucionales (FCN, Long y coautores, 2015) predicen un mapa de clases del tamaño de la imagen: bajan la resolución para ver contexto y la suben de nuevo con convoluciones transpuestas. <b>U-Net</b> (Ronneberger y coautores, 2015) agrega conexiones que copian los mapas de alta resolución del codificador al decodificador para recuperar bordes finos; es el estándar en imágenes médicas. '
      'Se evalúa con IoU por clase promediada (mIoU) o Dice.</p>'
    + ojo('El aumento de datos en detección y segmentación debe transformar también las etiquetas: si volteas la imagen, volteas las cajas y las máscaras. Y la IoU castiga mucho más un error de pocos píxeles en objetos chicos que en grandes: reporta el desempeño por tamaño de objeto.'),
    demo(DET + """print('IoU de la caja 0 con cada una:', np.round([iou(cajas[0], c) for c in cajas], 3))""",
         'Las cajas 1 y 3 son casi la misma detección que la 0; la 2 y la 4 son otro objeto.'),
    Ej('<p>Completa ' + c('iou') + ' (ya viene en el ejemplo, pero escríbela tú) y guarda la IoU de estos cuatro pares de cajas en formato ' + c('(x1, y1, x2, y2)') + '.</p>',
       "def iou(a, b):\n    ancho = ...\n    alto = ...\n    inter = ancho * alto\n    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])\n    return inter / (area(a) + area(b) - inter)\npares = [([0, 0, 2, 2], [1, 1, 3, 3]), ([0, 0, 4, 4], [1, 1, 3, 3]), ([0, 0, 1, 1], [2, 2, 3, 3]), ([1, 1, 5, 4], [2, 0, 6, 3])]\nresultado = [iou(a, b) for a, b in pares]",
       "def iou(a, b):\n    ancho = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))\n    alto = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))\n    inter = ancho * alto\n    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])\n    return inter / (area(a) + area(b) - inter)\npares = [([0, 0, 2, 2], [1, 1, 3, 3]), ([0, 0, 4, 4], [1, 1, 3, 3]), ([0, 0, 1, 1], [2, 2, 3, 3]), ([1, 1, 5, 4], [2, 0, 6, 3])]\nresultado = [iou(a, b) for a, b in pares]",
       'El ancho de la intersección es min de los x2 menos max de los x1, pero nunca negativo.', orden=True),
    Ej('<p>Implementa NMS con umbral 0,5: ordena por puntaje, toma la mejor caja, descarta las que tengan IoU > 0,5 con ella y repite con las que quedan. Guarda los índices conservados, en el orden en que los eliges.</p>',
       DET + "def nms(cajas, puntajes, umbral=0.5):\n    orden = list(np.argsort(-puntajes))\n    elegidas = []\n    for _ in range(len(orden)):\n        if not orden:\n            break\n        mejor = orden.pop(0)\n        elegidas.append(int(mejor))\n        orden = ...\n    return elegidas\nresultado = nms(cajas, puntajes)",
       DET + "def nms(cajas, puntajes, umbral=0.5):\n    orden = list(np.argsort(-puntajes))\n    elegidas = []\n    for _ in range(len(orden)):\n        if not orden:\n            break\n        mejor = orden.pop(0)\n        elegidas.append(int(mejor))\n        orden = [k for k in orden if iou(cajas[mejor], cajas[k]) <= umbral]\n    return elegidas\nresultado = nms(cajas, puntajes)",
       'Quédate en la lista solo con las cajas k cuya IoU con la elegida sea ≤ umbral.', orden=True),
    Ej('<p>Calcula el AP de una clase. Las 8 detecciones ya vienen ordenadas por puntaje y marcadas (1 = verdadero positivo); hay 5 cajas reales. Sigue la receta con precisión interpolada.</p>',
       "tp = np.array([1, 1, 0, 1, 0, 0, 1, 0])\nn_reales = 5\ntp_acum = np.cumsum(tp)\nfp_acum = np.cumsum(1 - tp)\nrecall = ...\nprecision = ...\np_interp = np.maximum.accumulate(precision[::-1])[::-1]     # máximo hacia la derecha\nr_ant = np.concatenate([[0], recall[:-1]])\nresultado = np.sum((recall - r_ant) * p_interp)",
       "tp = np.array([1, 1, 0, 1, 0, 0, 1, 0])\nn_reales = 5\ntp_acum = np.cumsum(tp)\nfp_acum = np.cumsum(1 - tp)\nrecall = tp_acum / n_reales\nprecision = tp_acum / (tp_acum + fp_acum)\np_interp = np.maximum.accumulate(precision[::-1])[::-1]     # máximo hacia la derecha\nr_ant = np.concatenate([[0], recall[:-1]])\nresultado = np.sum((recall - r_ant) * p_interp)",
       'recall = TP acumulados / 5; precisión = TP acumulados / detecciones hasta ahí. Debería dar ≈ 0,664.'),
    Ej('<p>Dos máscaras de segmentación (círculos en una grilla de 40×40). Calcula la IoU y el Dice, y comprueba la relación ' + f(r'\mathrm{Dice}=2\,\mathrm{IoU}/(1+\mathrm{IoU})') + '. Guarda ' + c('[iou, dice, 2*iou/(1+iou)]') + '.</p>',
       "yy, xx = np.mgrid[0:40, 0:40]\nreal = (xx - 18) ** 2 + (yy - 20) ** 2 <= 10 ** 2\npred = (xx - 22) ** 2 + (yy - 19) ** 2 <= 9 ** 2\ninter = ...\nunion = ...\niou_m = inter / union\ndice = ...\nresultado = [iou_m, dice, 2 * iou_m / (1 + iou_m)]",
       "yy, xx = np.mgrid[0:40, 0:40]\nreal = (xx - 18) ** 2 + (yy - 20) ** 2 <= 10 ** 2\npred = (xx - 22) ** 2 + (yy - 19) ** 2 <= 9 ** 2\ninter = np.sum(real & pred)\nunion = np.sum(real | pred)\niou_m = inter / union\ndice = 2 * inter / (real.sum() + pred.sum())\nresultado = [iou_m, dice, 2 * iou_m / (1 + iou_m)]",
       'Con máscaras booleanas: & es la intersección y | la unión.', orden=True),
    propuestos([
        ('Calcula a mano la IoU entre ' + f('(0,0,10,10)') + ' y ' + f('(5,0,15,10)') + '. ¿Cuánto vale el Dice?',
         'Intersección ' + f(r'5\times10=50') + ', unión ' + f(r'100+100-50=150') + ': IoU ' + f(r'=1/3') + '. Dice ' + f(r'=2\cdot50/200=0{,}5=\frac{2/3}{4/3}') + '.'),
        ('Una caja predicha es igual a la real pero desplazada ' + f('d') + ' píxeles en ' + f('x') + '. Si ambas son cuadrados de lado ' + f('L') + ', escribe la IoU en función de ' + f('d/L') + ' y encuentra el desplazamiento máximo para IoU ≥ 0,5.',
         'Intersección ' + f('(L-d)L') + ', unión ' + f('(L+d)L') + ': ' + f(r'\mathrm{IoU}=\frac{1-d/L}{1+d/L}') + '. ' + f(r'\ge0{,}5\iff d/L\le1/3') + '. Un objeto de 30 píxeles tolera 10 píxeles de error; uno de 6, solo 2.'),
        ('¿Por qué el mAP de COCO (promedio de umbrales 0,50 a 0,95) suele ser mucho menor que el AP con IoU 0,5 del mismo detector?',
         'Porque a umbrales altos (0,85; 0,9; 0,95) casi ninguna caja coincide tan exactamente: muchos verdaderos positivos a 0,5 pasan a ser falsos positivos. Premia la localización precisa, no solo encontrar el objeto.'),
    ]),
    check([
        ('¿Qué decide si una detección cuenta como correcta?', 'Que su clase sea la correcta y su IoU con una caja real todavía no asignada supere el umbral.'),
        ('¿Para qué sirve NMS?', 'Para quedarse con una sola caja por objeto, eliminando las duplicadas que se traslapan con una de mayor puntaje.'),
        ('¿Qué aporta U-Net sobre una red que solo baja y sube la resolución?', 'Conexiones que copian los mapas de alta resolución, para recuperar bordes precisos.'),
    ]),
])

# ============================================================ 9 Interpretabilidad
INT = DIG + """from sklearn.neural_network import MLPClassifier
red = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=0).fit(X[:1000], y[:1000])
W1, b1, W2, b2 = red.coefs_[0], red.intercepts_[0], red.coefs_[1], red.intercepts_[1]
def logits(Z):
    return np.maximum(0, Z @ W1 + b1) @ W2 + b2
x = X[1413]                       # la imagen que vamos a explicar (un 0 que no se usó para entrenar)
clase = int(logits(x[None])[0].argmax())
"""
interpretabilidad = Lec('interpretabilidad', 'Interpretabilidad: saliencia, gradiente por entrada y gradientes integrados', 'Qué píxeles mira la red, cómo calcular su gradiente, la propiedad de completitud y cómo no engañarse', 'Avanzado', [
    ideas('Un <b>mapa de saliencia</b> es el gradiente del puntaje de una clase respecto de la entrada: dice qué píxeles, movidos un poco, cambiarían más la decisión (Simonyan, Vedaldi y Zisserman, 2014).',
          '<b>Gradiente por entrada</b> (' + f(r'x\odot\nabla_x f') + ') reparte la salida entre las entradas; en un modelo lineal es exactamente ' + f(r'w_ix_i') + '.',
          'Los <b>gradientes integrados</b> (Sundararajan, Taly y Yan, 2017) promedian el gradiente en el camino desde una referencia hasta la entrada y cumplen <b>completitud</b>: las atribuciones suman ' + f(r"f(x)-f(x^{\prime})") + '.',
          'Una explicación que no cambia cuando se cambian los pesos de la red no explica la red (Adebayo y coautores, 2018). Y atribuir no es causalidad.'),
    '<p>Para una red ' + f(r'f_c(x)') + ' (el logit de la clase ' + f('c') + '), el gradiente ' + f(r'\nabla_xf_c') + ' se calcula con backpropagation igual que el gradiente respecto de los pesos, pero llegando hasta la entrada. Para una red de una capa oculta ReLU:</p>'
    + F(r'f_c(x)=\sum_jW^{(2)}_{jc}\,\mathrm{ReLU}\Big(\sum_iW^{(1)}_{ij}x_i+b^{(1)}_j\Big)+b^{(2)}_c\ \Rightarrow\ \frac{\partial f_c}{\partial x_i}=\sum_j W^{(1)}_{ij}\,\mathbb 1[a_j>0]\,W^{(2)}_{jc}.')
    + '<p>El gradiente es <b>local</b>: si un píxel ya saturó la decisión (la red está segurísima), su gradiente puede ser cero aunque sea importante. Ese es el problema de saturación que motiva los gradientes integrados.</p>'
    + formula('Gradientes integrados', r"\mathrm{GI}_i(x)=(x_i-x^{\prime}_i)\int_0^1\frac{\partial f\big(x^{\prime}+t(x-x^{\prime})\big)}{\partial x_i}\,dt\ \approx\ (x_i-x^{\prime}_i)\,\frac1M\sum_{k=1}^{M}\frac{\partial f}{\partial x_i}\Big(x^{\prime}+\tfrac{k-1/2}{M}(x-x^{\prime})\Big)",
              'x′ es una referencia "sin información": una imagen negra, borrosa o el promedio. La elección importa y hay que reportarla.')
    + deriv('Derivación: la completitud', '<p>Sea ' + f(r"\gamma(t)=x^{\prime}+t(x-x^{\prime})") + ' el camino recto. Por el teorema fundamental del cálculo y la regla de la cadena:</p>'
        + F(r"f(x)-f(x^{\prime})=\int_0^1\frac{d}{dt}f(\gamma(t))\,dt=\int_0^1\sum_i\frac{\partial f}{\partial x_i}(\gamma(t))\,(x_i-x^{\prime}_i)\,dt=\sum_i\mathrm{GI}_i(x).")
        + '<p>La saliencia y el gradiente por entrada no cumplen esto: en el ejemplo saturado ' + f(r'f(x)=\min(1,\,x_1+x_2)') + ' con ' + f(r'x=(1,1)') + ', el gradiente es cero pero ' + f(r'f(x)-f(0)=1') + '; los gradientes integrados dan ' + f('0{,}5') + ' a cada entrada.</p>')
    + receta('Otras técnicas y cómo validarlas', ['<b>Oclusión</b>: tapa un parche y mide cuánto baja la probabilidad de la clase. Es lento pero fácil de entender y no usa gradientes.',
        '<b>Grad-CAM</b> (Selvaraju y coautores, 2017): pondera los mapas de la última capa convolucional por el gradiente promedio de la clase; da mapas gruesos pero estables.',
        '<b>Prueba de cordura</b>: aleatoriza los pesos de la red (o las etiquetas) y recalcula. Si el mapa casi no cambia, el método está mostrando la imagen, no lo que aprendió la red.',
        'Valida con casos conocidos: agrega un artefacto (una marca en la esquina) asociado a una clase y verifica que el método lo encuentre.'])
    + ojo('Un mapa de calor convincente no prueba que la red "entendió": las explicaciones pueden ser frágiles (cambian mucho con perturbaciones imperceptibles) y reflejan correlaciones del entrenamiento. Úsalas para encontrar problemas (atajos, fugas, sesgos), no para certificar que el modelo es correcto.'),
    demo(INT + """grad = W1 @ ((x @ W1 + b1 > 0) * W2[:, clase])
print('clase predicha:', clase, '  real:', y[1413])
print('saliencia |grad| (8×8, ×100):')
print((np.abs(grad).reshape(8, 8) * 100).round(0).astype(int))""",
         'La saliencia de una imagen de prueba para la clase que predice la red.', pkgs='scikit-learn'),
    Ej('<p>Calcula el gradiente por entrada ' + f(r'x\odot\nabla_xf_c') + ' para la imagen ' + c('x') + ' y la clase predicha, con la fórmula de arriba. Guarda el vector de 64 atribuciones.</p>',
       INT + "activas = (x @ W1 + b1 > 0)\ngrad = ...\nresultado = x * grad",
       INT + "activas = (x @ W1 + b1 > 0)\ngrad = W1 @ (activas * W2[:, clase])\nresultado = x * grad",
       'grad = W1 @ (activas * W2[:, clase]): la suma sobre neuronas ocultas activas.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Gradientes integrados con referencia negra (' + f(r"x^{\prime}=0") + ') y ' + f('M=50') + ' puntos medios. Guarda ' + c('[suma_GI, f(x) − f(0)]') + ' para el logit de la clase predicha: deberían casi coincidir.</p>',
       INT + """def grad_logit(z):
    return W1 @ ((z @ W1 + b1 > 0) * W2[:, clase])
M = 50
ts = (np.arange(1, M + 1) - 0.5) / M
grad_prom = ...
GI = x * grad_prom
resultado = [GI.sum(), logits(x[None])[0, clase] - logits(np.zeros((1, 64)))[0, clase]]""",
       INT + """def grad_logit(z):
    return W1 @ ((z @ W1 + b1 > 0) * W2[:, clase])
M = 50
ts = (np.arange(1, M + 1) - 0.5) / M
grad_prom = np.mean([grad_logit(t * x) for t in ts], axis=0)
GI = x * grad_prom
resultado = [GI.sum(), logits(x[None])[0, clase] - logits(np.zeros((1, 64)))[0, clase]]""",
       'Promedia grad_logit(t·x) sobre los 50 valores de t.', orden=True, rt=0.01, pkgs='scikit-learn'),
    Ej('<p>Oclusión: para cada uno de los 16 bloques de 2×2 de la imagen, ponlo en cero y mide cuánto baja la probabilidad (softmax) de la clase predicha. Guarda la matriz de 4×4 de caídas.</p>',
       INT + """def prob(z):
    zz = logits(z[None])[0]
    e = np.exp(zz - zz.max())
    return (e / e.sum())[clase]
p0 = prob(x)
img = x.reshape(8, 8)
caidas = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        tapada = img.copy()
        ...
        caidas[i, j] = p0 - prob(tapada.ravel())
resultado = caidas""",
       INT + """def prob(z):
    zz = logits(z[None])[0]
    e = np.exp(zz - zz.max())
    return (e / e.sum())[clase]
p0 = prob(x)
img = x.reshape(8, 8)
caidas = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        tapada = img.copy()
        tapada[2 * i:2 * i + 2, 2 * j:2 * j + 2] = 0
        caidas[i, j] = p0 - prob(tapada.ravel())
resultado = caidas""",
       'El bloque (i, j) son las filas 2i a 2i+1 y las columnas 2j a 2j+1.', orden=True, rt=-1e-4, pkgs='scikit-learn'),
    propuestos([
        ('Para un modelo lineal ' + f(r'f(x)=w^\top x+b') + ', calcula los gradientes integrados con referencia ' + f(r"x^{\prime}=0") + ' y comprueba la completitud.',
         'El gradiente es ' + f('w') + ' en todo el camino: ' + f(r'\mathrm{GI}_i=x_iw_i') + '. Suman ' + f(r'w^\top x=f(x)-f(0)') + '. Coinciden con gradiente por entrada.'),
        ('Para ' + f(r'f(x)=\min(1,\,x_1+x_2)') + ' en ' + f('x=(1,1)') + ', calcula la saliencia, el gradiente por entrada y los gradientes integrados con referencia cero.',
         'En ' + f('(1,1)') + ' la función vale 1 y es plana: saliencia y gradiente por entrada son 0. En el camino ' + f('t(1,1)') + ', ' + f('f=\\min(1,2t)') + ' tiene derivada 1 respecto de cada entrada para ' + f('t<1/2') + ' y 0 después: ' + f(r'\mathrm{GI}_i=1\cdot\int_0^{1/2}1\,dt=0{,}5') + '. Suman 1 ' + f('=f(x)-f(0)') + '.'),
        ('Diseña una prueba para saber si un mapa de saliencia depende de lo que aprendió la red.',
         'Aleatoriza los pesos capa por capa (desde la salida) o reentrena con etiquetas permutadas y recalcula los mapas. Mide la similitud (por ejemplo, correlación de rangos) con los originales: si sigue alta, el método refleja sobre todo la imagen (sus bordes) y no la red.'),
    ]),
    check([
        ('¿Qué mide la saliencia de un píxel?', 'Cuánto cambiaría el puntaje de la clase si ese píxel cambiara un poco: una sensibilidad local.'),
        ('¿Qué garantiza la completitud de los gradientes integrados?', 'Que las atribuciones suman la diferencia entre la salida en la entrada y en la referencia.'),
        ('Un mapa no cambia al aleatorizar los pesos. ¿Qué concluyes?', 'Que el método no está explicando la red: probablemente refleja la estructura de la imagen.'),
    ]),
])

# ============================================================ Problemas tipo control
controles = Lec('controles-deep', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones, como en un control. Resuélvelos en papel antes de abrir la pauta; usa tres decimales.</p>',
    control('Problema 1: backpropagation a mano',
        '<p>Una red con entrada ' + f(r'x=(1,\,2)') + ', capa oculta ReLU ' + f(r'h=\mathrm{ReLU}(W_1x)') + ' con ' + f(r'W_1=\begin{pmatrix}1&0{,}5\\-1&1\end{pmatrix}') + ' (sin sesgo), y salida ' + f(r'p=\sigma(w_2^\top h+b_2)') + ' con ' + f(r'w_2=(1,\,-2)') + ', ' + f(r'b_2=0{,}5') + '. La etiqueta es ' + f('y=0') + ' y la pérdida es la entropía cruzada binaria.</p>'
        '<ol type="a"><li>Haz la pasada hacia adelante y calcula la pérdida.</li><li>Calcula ' + f(r'\partial\mathcal L/\partial w_2') + ', ' + f(r'\partial\mathcal L/\partial b_2') + ' y ' + f(r'\partial\mathcal L/\partial W_1') + '.</li>'
        '<li>Da un paso de descenso de gradiente con ' + f(r'\eta=0{,}1') + ' solo en ' + f('w_2') + ' y ' + f('b_2') + '. ¿Bajó la pérdida?</li></ol>',
        '<ol type="a"><li>' + f(r'a=W_1x=(1+1,\ -1+2)=(2,\,1)') + ', ' + f('h=(2,\\,1)') + '. ' + f(r'z=2-2+0{,}5=0{,}5') + ', ' + f(r'p=\sigma(0{,}5)=0{,}622') + '. Pérdida ' + f(r'-\ln(1-0{,}622)=0{,}974') + '.</li>'
        '<li>' + f(r'\partial\mathcal L/\partial z=p-y=0{,}622') + '. ' + f(r'\partial\mathcal L/\partial w_2=0{,}622\,h=(1{,}245;\ 0{,}622)') + ', ' + f(r'\partial\mathcal L/\partial b_2=0{,}622') + '. '
        + f(r'\partial\mathcal L/\partial h=0{,}622\,w_2=(0{,}622;\ -1{,}245)') + '; las dos neuronas están activas (' + f('a>0') + '), así que ' + f(r'\partial\mathcal L/\partial a') + ' es lo mismo, y ' + f(r'\partial\mathcal L/\partial W_1=(\partial\mathcal L/\partial a)\,x^\top=\begin{pmatrix}0{,}622&1{,}245\\-1{,}245&-2{,}490\end{pmatrix}') + '.</li>'
        '<li>' + f(r'w_2=(0{,}876;\ -2{,}062)') + ', ' + f(r'b_2=0{,}438') + '. Nuevo ' + f(r'z=1{,}751-2{,}062+0{,}438=0{,}127') + ', ' + f(r'p=0{,}532') + ', pérdida ' + f(r'0{,}758<0{,}974') + ': sí bajó.</li></ol>'),
    control('Problema 2: diseñar una red convolucional',
        '<p>Entrada de 28×28×1. Capas: conv 3×3 con 16 filtros (relleno 1, paso 1) + ReLU; max pooling 2×2 de paso 2; conv 3×3 con 32 filtros (relleno 1) + ReLU; max pooling 2×2 de paso 2; conv 3×3 con 64 filtros (sin relleno) + ReLU; promedio global por canal; densa a 10 clases.</p>'
        '<ol type="a"><li>Da el tamaño de la salida de cada capa.</li><li>Cuenta los parámetros de cada capa y el total.</li><li>Calcula el campo receptivo de una neurona de la última convolución.</li>'
        '<li>¿Cuántos parámetros tendría la capa densa si en vez del promedio global se aplanara la salida? ¿Qué se gana con el promedio?</li></ol>',
        '<ol type="a"><li>28×28×16 → 14×14×16 → 14×14×32 → 7×7×32 → 5×5×64 → 64 → 10.</li>'
        '<li>' + f(r'(9\cdot1+1)\cdot16=160') + '; ' + f(r'(9\cdot16+1)\cdot32=4.640') + '; ' + f(r'(9\cdot32+1)\cdot64=18.496') + '; densa ' + f(r'(64+1)\cdot10=650') + '. Total ' + f('23.946') + ' (los pooling no tienen parámetros).</li>'
        '<li>Con ' + f(r'r_l=r_{l-1}+(k_l-1)j_{l-1}') + ': conv ' + f('r=3,\\ j=1') + '; pool ' + f('r=4,\\ j=2') + '; conv ' + f('r=8') + '; pool ' + f('r=10,\\ j=4') + '; conv ' + f(r'r=10+2\cdot4=18') + '. Ve 18×18 píxeles de los 28×28.</li>'
        '<li>Aplanando: ' + f(r'(5\cdot5\cdot64+1)\cdot10=16.010') + ' parámetros, 25 veces más. El promedio global reduce parámetros (menos sobreajuste), acepta imágenes de cualquier tamaño y da invarianza a la posición dentro del mapa.</li></ol>'),
    control('Problema 3: optimización, inicialización y memoria',
        '<ol type="a"><li>Un parámetro escalar parte en 0 y recibe los gradientes ' + f('g_1=0{,}5') + ' y ' + f('g_2=-0{,}1') + '. Calcula los dos primeros pasos de Adam con ' + f(r'\eta=0{,}01') + ', ' + f(r'\beta_1=0{,}9') + ', ' + f(r'\beta_2=0{,}999') + '. ¿Por qué el segundo paso sigue en la misma dirección que el primero?</li>'
        '<li>¿Con qué desviación estándar inicializas, según He, una capa ReLU de 512 a 256 neuronas? ¿Y según Xavier?</li>'
        '<li>Una red recurrente lineal escalar tiene ' + f('w=0{,}95') + '. ¿Cuánto vale ' + f(r'\partial h_{100}/\partial h_0') + '? ¿Qué cambio de arquitectura propondrías y por qué?</li></ol>',
        '<ol type="a"><li>Paso 1: ' + f(r'm_1=0{,}05') + ', ' + f(r'v_1=0{,}00025') + ', ' + f(r'\hat m_1=0{,}5') + ', ' + f(r'\hat v_1=0{,}25') + ': paso ' + f(r'-0{,}01\cdot0{,}5/0{,}5=-0{,}01') + '. '
        'Paso 2: ' + f(r'm_2=0{,}045-0{,}01=0{,}035') + ', ' + f(r'v_2=0{,}00024975+0{,}00001=0{,}00025975') + ', ' + f(r'\hat m_2=0{,}035/0{,}19=0{,}184') + ', ' + f(r'\hat v_2=0{,}00025975/0{,}001999=0{,}130') + ': paso ' + f(r'-0{,}01\cdot0{,}184/0{,}360=-0{,}0051') + '. '
        'El parámetro queda en ' + f(r'-0{,}0151') + '. Sigue bajando porque el momento ' + f('m') + ' todavía recuerda el gradiente grande y positivo del primer paso.</li>'
        '<li>He: ' + f(r'\sqrt{2/512}=0{,}0625') + '. Xavier: ' + f(r'\sqrt{2/(512+256)}\approx0{,}051') + '.</li>'
        '<li>' + f(r'0{,}95^{100}\approx0{,}0059') + ': la señal de error de hace 100 pasos llega con menos del 1 %. Una LSTM o GRU, cuya celda tiene un camino aditivo regulado por la compuerta de olvido; si ' + f(r'f\approx1') + ' el gradiente pasa casi intacto. Otra opción es un transformer, que conecta los dos extremos en un solo paso de atención.</li></ol>'),
])

# ============================================================ Laboratorio
BASE_LAB = """from sklearn.model_selection import train_test_split
d = pd.read_csv('digitos.csv')
X = d.drop(columns='digito').to_numpy(float) / 16
y = d['digito'].to_numpy()
X_resto, X_te, y_resto, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(X_resto, y_resto, test_size=0.25, random_state=0, stratify=y_resto)
"""
lab = Lec('lab-mlp', 'Laboratorio: una red neuronal en NumPy para dígitos', 'Inicialización, pasada hacia adelante y atrás, SGD con momentum, early stopping y una sola evaluación en prueba', 'Avanzado', [
    intro_lab('¿Puedes construir, sin librerías de deep learning, una red que reconozca dígitos escritos a mano y saber honestamente qué tan bien funciona?',
              'one-hot e inicialización de He, softmax estable con entropía cruzada, backpropagation verificada con una derivada numérica, SGD con momentum por minilotes, early stopping con paciencia usando validación, análisis de errores y una única evaluación en prueba.',
              'Los datos ya vienen separados 60/20/20 (entrenamiento, validación y prueba), estratificados por dígito. La prueba no se mira hasta el último paso.'),
    *pasos_lab(BASE_LAB, [
        dict(texto='<p>Prepara los datos y los parámetros. Arma ' + c('Y_tr') + ', la matriz one-hot de ' + c('y_tr') + ', e inicializa una red 64 → 32 → 10 con He: primero ' + c('W1') + ' (forma 64×32, desviación ' + f(r'\sqrt{2/64}') + ') y después ' + c('W2') + ' (32×10, desviación ' + f(r'\sqrt{2/32}') + '), con ' + c('rng = np.random.default_rng(0)') + ' y sesgos en cero. Guarda los conteos por clase y las desviaciones de ' + c('W1') + ' y ' + c('W2') + '.</p>',
             ini="Y_tr = ...\nrng = np.random.default_rng(0)\nH = 32\nW1 = ...\nb1 = np.zeros(H)\nW2 = ...\nb2 = np.zeros(10)\nparams = [W1, b1, W2, b2]\n",
             sol="Y_tr = np.eye(10)[y_tr]\nrng = np.random.default_rng(0)\nH = 32\nW1 = rng.normal(0, np.sqrt(2 / 64), (64, H))\nb1 = np.zeros(H)\nW2 = rng.normal(0, np.sqrt(2 / H), (H, 10))\nb2 = np.zeros(10)\nparams = [W1, b1, W2, b2]\n",
             fin='resultado = np.concatenate([Y_tr.sum(axis=0), [W1.std(), W2.std()]])', orden=True,
             pista='np.eye(10)[y_tr] arma el one-hot. rng.normal(0, desviación, forma).'),
        dict(texto='<p>Escribe la pasada hacia adelante (ReLU en la capa oculta, softmax estable en la salida) y la entropía cruzada promedio. Guarda la pérdida inicial en entrenamiento: con pesos al azar debería estar cerca de ' + f(r'\ln 10\approx2{,}303') + '.</p>',
             ini="def adelante(Xs, p):\n    W1, b1, W2, b2 = p\n    A = Xs @ W1 + b1\n    Hh = ...\n    Z = Hh @ W2 + b2\n    Z = Z - Z.max(axis=1, keepdims=True)\n    P = ...\n    return A, Hh, P\ndef perdida(P, ys):\n    return ...\n",
             sol="def adelante(Xs, p):\n    W1, b1, W2, b2 = p\n    A = Xs @ W1 + b1\n    Hh = np.maximum(0, A)\n    Z = Hh @ W2 + b2\n    Z = Z - Z.max(axis=1, keepdims=True)\n    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)\n    return A, Hh, P\ndef perdida(P, ys):\n    return -np.mean(np.log(P[np.arange(len(ys)), ys]))\n",
             fin='resultado = perdida(adelante(X_tr, params)[2], y_tr)',
             pista='P = exp(Z) / suma por fila. La pérdida es −promedio de log P[i, y_i].'),
        dict(texto='<p>Escribe la pasada hacia atrás. Con softmax y entropía cruzada, ' + f(r'\partial\mathcal L/\partial Z=(P-Y)/n') + '; después la regla de la cadena por la capa densa y por la ReLU. El código compara una entrada con la derivada numérica. Guarda la norma de cada uno de los cuatro gradientes.</p>',
             ini="def atras(Xs, Ys, A, Hh, P, p):\n    n = len(Xs)\n    dZ = (P - Ys) / n\n    dW2 = ...\n    db2 = ...\n    dH = dZ @ p[2].T\n    dA = ...\n    dW1 = ...\n    db1 = ...\n    return [dW1, db1, dW2, db2]\n",
             sol="def atras(Xs, Ys, A, Hh, P, p):\n    n = len(Xs)\n    dZ = (P - Ys) / n\n    dW2 = Hh.T @ dZ\n    db2 = dZ.sum(axis=0)\n    dH = dZ @ p[2].T\n    dA = dH * (A > 0)\n    dW1 = Xs.T @ dA\n    db1 = dA.sum(axis=0)\n    return [dW1, db1, dW2, db2]\n",
             fin="A, Hh, P = adelante(X_tr, params)\ng = atras(X_tr, Y_tr, A, Hh, P, params)\nq = [x.copy() for x in params]; q[0][10, 3] += 1e-6\nprint('dW1[10, 3] numérica', round((perdida(adelante(X_tr, q)[2], y_tr) - perdida(P, y_tr)) / 1e-6, 6), '  tuya', round(g[0][10, 3], 6))\nresultado = [np.linalg.norm(x) for x in g]",
             orden=True, pista='dW2 = Hhᵀ dZ; la ReLU deja pasar el gradiente solo donde A > 0; dW1 = Xᵀ dA.'),
        dict(texto='<p>Una época de SGD con momentum: recorre los datos de entrenamiento en un orden al azar, en minilotes de 32, y en cada uno actualiza ' + f(r'v\leftarrow\beta v+g') + ', ' + f(r'\theta\leftarrow\theta-\eta v') + ' (' + f(r'\eta=0{,}05') + ', ' + f(r'\beta=0{,}9') + ') <b>en el lugar</b> (con ' + c('*=') + ', ' + c('+=') + ' y ' + c('-=') + '). Guarda la exactitud en validación después de una época, partiendo de los parámetros iniciales.</p>',
             ini="def exactitud(Xs, ys, p):\n    return np.mean(adelante(Xs, p)[2].argmax(axis=1) == ys)\ndef una_epoca(p, vel, rng_lotes, eta=0.05, beta=0.9, lote=32):\n    orden = rng_lotes.permutation(len(X_tr))\n    for i in range(0, len(orden), lote):\n        idx = orden[i:i + lote]\n        A, Hh, P = adelante(X_tr[idx], p)\n        grads = atras(X_tr[idx], Y_tr[idx], A, Hh, P, p)\n        for q, v, g in zip(p, vel, grads):\n            ...\n",
             sol="def exactitud(Xs, ys, p):\n    return np.mean(adelante(Xs, p)[2].argmax(axis=1) == ys)\ndef una_epoca(p, vel, rng_lotes, eta=0.05, beta=0.9, lote=32):\n    orden = rng_lotes.permutation(len(X_tr))\n    for i in range(0, len(orden), lote):\n        idx = orden[i:i + lote]\n        A, Hh, P = adelante(X_tr[idx], p)\n        grads = atras(X_tr[idx], Y_tr[idx], A, Hh, P, p)\n        for q, v, g in zip(p, vel, grads):\n            v *= beta\n            v += g\n            q -= eta * v\n",
             fin="p = [q.copy() for q in params]\nvel = [np.zeros_like(q) for q in p]\nuna_epoca(p, vel, np.random.default_rng(1))\nresultado = exactitud(X_va, y_va, p)",
             pista='v *= beta; v += g; q -= eta * v. Hay que modificar los arreglos en el lugar para que los cambios queden en la lista.'),
        dict(texto='<p>Entrena con <b>early stopping</b>: hasta 100 épocas, evaluando la pérdida de validación al final de cada una; guarda una copia de los parámetros cada vez que mejora y detente tras 10 épocas sin mejorar. Guarda ' + c('[mejor_epoca, mejor_perdida_val, exactitud_val_con_los_mejores]') + '.</p>',
             ini="p = [q.copy() for q in params]\nvel = [np.zeros_like(q) for q in p]\nrng_lotes = np.random.default_rng(1)\nmejor_perdida, mejor_epoca, mejores = np.inf, 0, None\npaciencia, sin_mejora = 10, 0\nfor epoca in range(1, 101):\n    una_epoca(p, vel, rng_lotes)\n    pv = perdida(adelante(X_va, p)[2], y_va)\n    if pv < mejor_perdida:\n        ...\n    else:\n        sin_mejora += 1\n        if sin_mejora >= paciencia:\n            break\n",
             sol="p = [q.copy() for q in params]\nvel = [np.zeros_like(q) for q in p]\nrng_lotes = np.random.default_rng(1)\nmejor_perdida, mejor_epoca, mejores = np.inf, 0, None\npaciencia, sin_mejora = 10, 0\nfor epoca in range(1, 101):\n    una_epoca(p, vel, rng_lotes)\n    pv = perdida(adelante(X_va, p)[2], y_va)\n    if pv < mejor_perdida:\n        mejor_perdida, mejor_epoca, mejores = pv, epoca, [q.copy() for q in p]\n        sin_mejora = 0\n    else:\n        sin_mejora += 1\n        if sin_mejora >= paciencia:\n            break\n",
             fin='resultado = [mejor_epoca, mejor_perdida, exactitud(X_va, y_va, mejores)]', orden=True,
             pista='Al mejorar: guarda pv, la época y [q.copy() for q in p], y deja sin_mejora en 0.'),
        dict(texto='<p>Análisis de errores, todavía en <b>validación</b>: arma la matriz de confusión del modelo elegido, borra la diagonal y cuenta cuántos errores hay por dígito real (la suma de cada fila). Guarda esos 10 conteos: ¿qué dígitos le cuestan más?</p>',
             ini="from sklearn.metrics import confusion_matrix\npred_va = adelante(X_va, mejores)[2].argmax(axis=1)\ncm = confusion_matrix(y_va, pred_va)\nnp.fill_diagonal(cm, 0)\nerrores_por_digito = ...\n",
             sol="from sklearn.metrics import confusion_matrix\npred_va = adelante(X_va, mejores)[2].argmax(axis=1)\ncm = confusion_matrix(y_va, pred_va)\nnp.fill_diagonal(cm, 0)\nerrores_por_digito = cm.sum(axis=1)\n",
             fin='print(pd.DataFrame(cm))\nresultado = errores_por_digito', orden=True,
             pista='Con la diagonal en cero, cm.sum(axis=1) cuenta los errores de cada fila (dígito real).'),
        dict(texto='<p>Una sola vez, al final: la exactitud en <b>prueba</b> de los parámetros elegidos por early stopping.</p>',
             ini='acc_te = ...\n', sol='acc_te = exactitud(X_te, y_te, mejores)\n', fin='resultado = acc_te',
             pista='exactitud(X_te, y_te, mejores)'),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tu red de 2.410 parámetros, escrita desde cero, reconoce cerca de 97 de cada 100 dígitos que nunca vio, en línea con el MLPClassifier de la lección sobre la red para dígitos. '
               'Para tu informe: la arquitectura, cómo elegiste la época (validación, no prueba), qué dígitos se equivoca más y el resultado en prueba con su tamaño (360 imágenes: cada error mueve la exactitud en 0,3 puntos).')

S.lecciones += [perdidas, inicializacion, optimizadores, regularizacion, cnn, resnet, rnn, vision, interpretabilidad, controles, lab]
S.subtitulo = 'Pérdidas, optimizadores, regularización, convoluciones, recurrentes, visión e interpretabilidad'
SECCION = S.ordenar()
