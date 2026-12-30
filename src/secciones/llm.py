"""LLM: modelos de lenguaje grandes. Teoría con derivaciones, ejercicios autocorregidos, propuestos y tipo control."""
from sitio import (Ej, Lec, Seccion, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta, propuestos, check, control)

CORPUS = """import re
r = pd.read_csv('resenas.csv')
oraciones = [['<s>'] + re.findall(r'\\w+', t.lower()) + ['</s>'] for t in r['texto']]
"""

# ============================================================ 1. Modelos de lenguaje
l1 = Lec('ml-prob', 'Un modelo de lenguaje es una distribución de probabilidad', 'Regla de la cadena, n-gramas, máxima verosimilitud, suavizado y perplejidad', 'Básico', [
    ideas('Un modelo de lenguaje asigna probabilidad a secuencias de tokens; generar texto es muestrear de esa distribución.',
          'Por la regla de la cadena, basta con modelar la probabilidad del <b>siguiente</b> token dado lo anterior. Un LLM y un modelo de bigramas hacen lo mismo; cambia cuánto contexto usan y cómo lo estiman.',
          'La perplejidad es la exponencial de la entropía cruzada por token: el "número efectivo de opciones" que el modelo duda en cada paso.'),
    '<h3>La regla de la cadena</h3><p>Para cualquier secuencia ' + f(r'w_1,\dots,w_T') + ', sin suponer nada:</p>'
    + F(r'P(w_1,\dots,w_T) = \prod_{t=1}^{T} P(w_t \mid w_1,\dots,w_{t-1}) = \prod_{t=1}^{T} P(w_t \mid w_{<t}).')
    + '<p>Todo modelo de lenguaje autorregresivo, desde un contador de pares hasta GPT, es una forma de aproximar el factor '
      + f(r'P(w_t\mid w_{<t})') + '. Se agregan los símbolos ' + c('<s>') + ' (inicio) y ' + c('</s>') + ' (fin) para que la '
      'probabilidad de "terminar la oración" también se modele.</p>'
    '<h3>n-gramas: memoria corta</h3><p>Un modelo de <b>n-gramas</b> supone que solo importan los ' + f('n-1') + ' tokens anteriores '
    '(supuesto de Markov de orden ' + f('n-1') + '). Con bigramas (' + f('n=2') + '):</p>'
    + F(r'P(w_t \mid w_{<t}) \approx P(w_t \mid w_{t-1}) = \theta_{w_t \mid w_{t-1}}.')
    + '<p>Los parámetros son una tabla: para cada historia ' + f('h') + ' una distribución ' + f(r'\theta_{\cdot\mid h}') + ' sobre el vocabulario ' + f('V') + '. '
      'Con ' + f('|V|') + ' palabras hay ' + f(r'|V|^{n-1}(|V|-1)') + ' parámetros libres: con 50.000 palabras y trigramas son más de '
      + f(r'10^{14}') + '. Por eso los n-gramas no escalan a contextos largos y los LLM comparten parámetros entre contextos.</p>'
    + formula('Estimador de máxima verosimilitud', r"\hat\theta_{w\mid h} = \frac{c(h,w)}{\sum_{w'} c(h,w')} = \frac{c(h,w)}{c(h)}",
              'Donde ' + f('c(h,w)') + ' es cuántas veces aparece la historia ' + f('h') + ' seguida de ' + f('w') + '.')
    + deriv('Derivación: por qué el estimador es "contar y dividir"',
        '<p>La log-verosimilitud del corpus es una suma sobre todas las posiciones; agrupando por pares (historia, palabra):</p>'
        + F(r'\ell(\theta) = \sum_{t} \log \theta_{w_t\mid h_t} = \sum_{h}\sum_{w} c(h,w)\,\log\theta_{w\mid h}.')
        + '<p>Cada historia aporta un término separado, así que se maximiza por separado con la restricción '
          + f(r'\sum_w \theta_{w\mid h}=1') + '. Con un multiplicador de Lagrange ' + f(r'\lambda_h') + ':</p>'
        + F(r'\mathcal L = \sum_w c(h,w)\log\theta_{w\mid h} - \lambda_h\Big(\sum_w \theta_{w\mid h} - 1\Big),\qquad '
            r'\frac{\partial \mathcal L}{\partial \theta_{w\mid h}} = \frac{c(h,w)}{\theta_{w\mid h}} - \lambda_h = 0 \;\Rightarrow\; \theta_{w\mid h} = \frac{c(h,w)}{\lambda_h}.')
        + '<p>Sumando sobre ' + f('w') + ' y usando la restricción, ' + f(r'\lambda_h = \sum_w c(h,w) = c(h)') + '. Como '
          + f(r'\log') + ' es cóncava, el punto crítico es el máximo.</p>')
    + '<h3>El problema de los ceros y el suavizado</h3><p>Si un par nunca apareció en el entrenamiento, su probabilidad estimada es 0. '
      'Basta un par nuevo en una oración de prueba para que toda la oración tenga probabilidad 0 y la perplejidad sea infinita. '
      'El <b>suavizado de Laplace</b> (o add-' + f(r'\alpha') + ') suma ' + f(r'\alpha') + ' a cada conteo:</p>'
    + formula('Suavizado add-α', r'\hat\theta^{(\alpha)}_{w\mid h} = \frac{c(h,w)+\alpha}{c(h)+\alpha|V|}',
              'Con ' + f(r'\alpha=1') + ' es Laplace. Si ' + f(r'\alpha\to\infty') + ' la distribución tiende a la uniforme; si ' + f(r'\alpha\to 0') + ', al MLE.')
    + '<p>Equivale a un promedio ponderado entre el MLE y la uniforme: '
      + f(r'\hat\theta^{(\alpha)} = \lambda\,\hat\theta^{\text{MLE}} + (1-\lambda)\tfrac{1}{|V|}') + ' con '
      + f(r'\lambda = \frac{c(h)}{c(h)+\alpha|V|}') + ': las historias con muchos datos confían en sus conteos, las raras se acercan a la uniforme. '
      'Es la misma idea de "encoger hacia una referencia" que la regularización.</p>'
    '<h3>Cómo se mide: entropía cruzada y perplejidad</h3>'
    + formula('Entropía cruzada por token y perplejidad', r'H = -\frac{1}{T}\sum_{t=1}^{T}\log P(w_t\mid w_{<t}),\qquad \mathrm{PP} = e^{H} = \Big(\prod_{t=1}^T P(w_t\mid w_{<t})\Big)^{-1/T}',
              'Se calcula en datos de <b>prueba</b>. Si el logaritmo es en base 2, ' + f('H') + ' está en bits y ' + f(r'\mathrm{PP}=2^H') + '.')
    + deriv('Por qué la perplejidad es "el número efectivo de opciones"',
        '<p>Si el modelo es uniforme sobre ' + f('K') + ' opciones en cada paso, ' + f(r'P(w_t\mid w_{<t}) = 1/K') + ' y</p>'
        + F(r'H = -\frac{1}{T}\sum_{t=1}^T \log\frac1K = \log K \;\Rightarrow\; \mathrm{PP} = K.')
        + '<p>Un modelo con perplejidad 20 está, en promedio, tan indeciso como si eligiera al azar entre 20 tokens igual de probables. '
          'Además, ' + f('H') + ' es una estimación de la entropía cruzada ' + f(r'H(p^*,q) = H(p^*) + D_{\mathrm{KL}}(p^*\Vert q)') + ' entre el lenguaje real '
          + f('p^*') + ' y el modelo ' + f('q') + ': como ' + f(r'D_{\mathrm{KL}}\ge 0') + ', ningún modelo baja de la entropía del propio lenguaje.</p>')
    + ojo('Dos perplejidades solo se comparan si usan el <b>mismo vocabulario y la misma tokenización</b> sobre el mismo texto. '
          'Un modelo con tokens más largos tiene menos pasos ' + f('T') + ' y su perplejidad por token no es comparable.')
    + '<p>En todos los ejercicios el corpus son las reseñas de la tienda (sintéticas), separadas en palabras en minúscula.</p>',
    demo(CORPUS + """from collections import Counter
pares = Counter((a, b) for o in oraciones for a, b in zip(o, o[1:]))
uni = Counter(a for o in oraciones for a in o[:-1])     # historias: todo menos el último
print('tokens:', sum(len(o) for o in oraciones), ' vocabulario:', len({w for o in oraciones for w in o}))
print('pares más comunes:', pares.most_common(5))
print('P(bien | muy) =', round(pares[('muy', 'bien')] / uni['muy'], 3))"""),
    Ej('<p>Con el estimador de máxima verosimilitud, calcula ' + f(r'P(\text{calidad}\mid\text{excelente})') + ' y '
       + f(r'P(\text{\textless/s\textgreater}\mid\text{gracias})') + '. Guarda la lista con las dos.</p>',
       CORPUS + "from collections import Counter\npares = Counter((a, b) for o in oraciones for a, b in zip(o, o[1:]))\n"
                "uni = Counter(a for o in oraciones for a in o[:-1])\ndef p_mle(w, h):\n    ...\nresultado = [p_mle('calidad', 'excelente'), p_mle('</s>', 'gracias')]",
       CORPUS + "from collections import Counter\npares = Counter((a, b) for o in oraciones for a, b in zip(o, o[1:]))\n"
                "uni = Counter(a for o in oraciones for a in o[:-1])\ndef p_mle(w, h):\n    return pares[(h, w)] / uni[h]\nresultado = [p_mle('calidad', 'excelente'), p_mle('</s>', 'gracias')]",
       'c(h, w) / c(h): pares[(h, w)] / uni[h].', orden=True),
    Ej('<p>Entrena un modelo de bigramas con suavizado add-' + f(r'\alpha') + ' sobre las primeras 1.200 reseñas y calcula la '
       '<b>perplejidad</b> en las 300 restantes (todas sus transiciones, incluido ' + c('</s>') + '), para ' + f(r'\alpha') + ' = 0,01, 0,1 y 1. '
       'El vocabulario es el del entrenamiento más ' + c('<unk>') + ', que reemplaza a las palabras nuevas. Guarda la lista de perplejidades.</p>',
       CORPUS + """from collections import Counter
tr, te = oraciones[:1200], oraciones[1200:]
V = {w for o in tr for w in o} | {'<unk>'}
te = [[w if w in V else '<unk>' for w in o] for o in te]
pares = Counter((a, b) for o in tr for a, b in zip(o, o[1:]))
uni = Counter(a for o in tr for a in o[:-1])
def perplejidad(alpha):
    logs = []
    for o in te:
        for h, w in zip(o, o[1:]):
            p = ...
            logs.append(np.log(p))
    return ...
resultado = [perplejidad(a) for a in [0.01, 0.1, 1]]""",
       CORPUS + """from collections import Counter
tr, te = oraciones[:1200], oraciones[1200:]
V = {w for o in tr for w in o} | {'<unk>'}
te = [[w if w in V else '<unk>' for w in o] for o in te]
pares = Counter((a, b) for o in tr for a, b in zip(o, o[1:]))
uni = Counter(a for o in tr for a in o[:-1])
def perplejidad(alpha):
    logs = []
    for o in te:
        for h, w in zip(o, o[1:]):
            p = (pares[(h, w)] + alpha) / (uni[h] + alpha * len(V))
            logs.append(np.log(p))
    return np.exp(-np.mean(logs))
resultado = [perplejidad(a) for a in [0.01, 0.1, 1]]""",
       'p = (c(h,w) + α) / (c(h) + α|V|) y perplejidad = exp(−promedio de los log).', orden=True),
    '<p>Fíjate en la tendencia: en este corpus tan repetitivo casi no hay pares nuevos y el suavizado fuerte solo empeora. '
    'En texto real, con muchos pares raros, el óptimo de ' + f(r'\alpha') + ' se elige con un conjunto de <b>validación</b>, igual que cualquier hiperparámetro.</p>',
    propuestos([
        ('Un modelo asigna probabilidades 0,5; 0,25; 0,125 y 0,125 a los cuatro tokens de una oración de prueba. Calcula la entropía cruzada en bits y la perplejidad.',
         f(r'H = -\tfrac14(\log_2 0{,}5 + \log_2 0{,}25 + 2\log_2 0{,}125) = \tfrac14(1+2+3+3) = 2{,}25') + ' bits; ' + f(r'\mathrm{PP} = 2^{2{,}25}\approx 4{,}76') + '.'),
        ('Muestra que con add-' + f(r'\alpha') + ' la probabilidad de un par <b>nunca visto</b> es ' + f(r'\alpha/(c(h)+\alpha|V|)') + ' y que, para una historia '
         'fija, la masa total que se "le quita" a los pares vistos es ' + f(r'\frac{\alpha\,n_0}{c(h)+\alpha|V|}') + ', con ' + f('n_0') + ' el número de palabras nunca vistas tras ' + f('h') + '.',
         'Con ' + f('c(h,w)=0') + ' la fórmula da ' + f(r'\alpha/(c(h)+\alpha|V|)') + '. Hay ' + f('n_0') + ' de esas palabras y la suma de sus probabilidades es la masa que antes era cero: '
         + f(r'n_0\alpha/(c(h)+\alpha|V|)') + '. Como todo suma 1, exactamente esa masa salió de los pares vistos.'),
        ('Un vocabulario tiene 30.000 tokens. ¿Cuál es la entropía cruzada (en nats) de un modelo que asigna la misma probabilidad a todos? ¿Y la perplejidad? '
         'Un LLM al inicio del entrenamiento (pesos al azar pequeños) tiene una pérdida cercana a ese valor: ¿por qué?',
         f(r'H=\ln 30000\approx 10{,}31') + ' nats, ' + f(r'\mathrm{PP}=30000') + '. Con pesos pequeños los logits son casi iguales y el softmax es casi uniforme. '
         'Si la pérdida inicial es mucho mayor que ' + f(r'\ln|V|') + ', la inicialización está mal.'),
        ('Prueba que la perplejidad de un modelo en un conjunto es mayor o igual que la del "mejor modelo posible" en ese mismo conjunto (el MLE ajustado a la prueba). '
         '¿Por qué esa cota no sirve para elegir modelos?',
         'El MLE en la prueba maximiza la verosimilitud de la prueba, así que minimiza ' + f('H') + ' y por tanto ' + f(r'\mathrm{PP}') + '. No sirve porque usa la prueba para ajustar: '
         'es memorizarla. Por eso los hiperparámetros se eligen en validación y la prueba se usa una vez.'),
    ]),
    check([
        ('¿Qué supuesto hace un modelo de trigramas que un transformer no hace?', 'Que el siguiente token depende solo de los 2 anteriores (Markov de orden 2). El transformer condiciona en toda la ventana de contexto.'),
        ('¿Por qué una sola transición nunca vista arruina la perplejidad sin suavizado?', 'Su probabilidad es 0, su log es −∞ y el promedio de logs también: la perplejidad es infinita.'),
        ('Si el modelo A tiene perplejidad 12 y el B 15 en el mismo texto con el mismo tokenizador, ¿cuál predice mejor?', 'A: asigna en promedio más probabilidad a lo que de verdad ocurrió.'),
    ]),
])

# ============================================================ 2. Tokenización
VOCAB = """def a_simbolos(palabra):
    return tuple(palabra) + ('</w>',)
textos = ['bajo', 'baja', 'bajos', 'bajas', 'rebaja', 'rebajas', 'bajo', 'baja', 'bajo']
from collections import Counter
vocab = Counter(a_simbolos(p) for p in textos)
"""
l2 = Lec('tokens', 'Tokenización: de texto a tokens con BPE', 'Por qué subpalabras, el algoritmo BPE y sus consecuencias en costo e idioma', 'Básico', [
    ideas('Un LLM no ve letras ni palabras: ve <b>tokens</b>, pedazos de texto de un vocabulario fijo (típicamente 30.000 a 200.000).',
          'Las subpalabras equilibran dos problemas: palabras desconocidas (si el token es la palabra) y secuencias larguísimas (si el token es la letra).',
          'BPE construye el vocabulario uniendo una y otra vez el par de símbolos vecinos más frecuente.'),
    '<h3>El dilema</h3>' + tabla(['unidad', 'vocabulario', 'largo de la secuencia', 'palabra nueva'], [
        ['carácter', 'chico (cientos)', 'muy largo', 'nunca es problema'],
        ['palabra', 'enorme y abierto', 'corto', '<b>desconocida</b> (' + c('<unk>') + ')'],
        ['subpalabra', 'fijo (miles)', 'intermedio', 'se arma con pedazos']])
    + '<p>La atención cuesta ' + f(r'O(T^2)') + ' en el largo ' + f('T') + ': secuencias 4 veces más largas cuestan ~16 veces más. '
      'Por eso importa comprimir. Y un vocabulario de palabras no puede representar "rebajísimas" si nunca la vio; uno de subpalabras sí: '
      + c('re') + ' + ' + c('baj') + ' + ' + c('ísimas') + '.</p>'
    '<h3>Byte Pair Encoding (BPE)</h3>'
    + receta('Algoritmo de entrenamiento de BPE', [
        'Parte con cada palabra del corpus partida en caracteres, más un símbolo de fin de palabra ' + c('</w>') + ', y su frecuencia.',
        'Cuenta todos los pares de símbolos vecinos, ponderados por la frecuencia de la palabra.',
        'Une el par más frecuente en un símbolo nuevo y regístralo como una <b>regla de fusión</b>.',
        'Repite hasta alcanzar el tamaño de vocabulario deseado (número de fusiones).',
        'Para tokenizar texto nuevo, aplica las reglas <b>en el mismo orden</b> en que se aprendieron.'])
    + '<p>Los tokenizadores modernos trabajan sobre <b>bytes</b> (UTF-8) en vez de caracteres: así cualquier texto, emoji o idioma se puede '
      'representar con un vocabulario base de 256 símbolos, sin ' + c('<unk>') + '.</p>'
    + formula('Tasa de compresión', r'\text{caracteres por token} = \frac{\#\,\text{caracteres}}{\#\,\text{tokens}}',
              'En inglés, con tokenizadores comunes, ronda 4. En español suele ser menor, porque el corpus de entrenamiento tiene menos español.')
    + '<h3>Consecuencias que se ven en la práctica</h3><ul>'
      '<li><b>Costo:</b> las API cobran por token y el contexto se mide en tokens. El mismo texto en español usa más tokens que en inglés: cuesta más y cabe menos.</li>'
      '<li><b>Números:</b> "1234567" puede partirse como "123" + "456" + "7": la aritmética dígito a dígito se vuelve difícil.</li>'
      '<li><b>Letras:</b> contar cuántas "r" tiene una palabra es difícil si la palabra es un solo token: el modelo no "ve" sus letras.</li>'
      '<li><b>Espacios y mayúsculas:</b> " Hola", "Hola" y "HOLA" suelen ser tokens distintos.</li></ul>'
    + ojo('El tokenizador es parte del modelo. Cambiarlo obliga a reentrenar los embeddings: un mismo id significa otra cosa en otro vocabulario.'),
    demo(VOCAB + """for simbolos, n in vocab.items():
    print(n, ' '.join(simbolos))"""),
    Ej('<p>Paso 2 del algoritmo: cuenta los pares de símbolos vecinos ponderados por frecuencia y guarda en ' + c('resultado') + ' el par más frecuente '
       '(una tupla). Si hay empate, gana el que aparece primero al recorrer; ' + c('Counter.most_common') + ' respeta ese orden.</p>',
       VOCAB + "def contar_pares(vocab):\n    pares = Counter()\n    for simbolos, n in vocab.items():\n        ...\n    return pares\nresultado = contar_pares(vocab).most_common(1)[0][0]",
       VOCAB + "def contar_pares(vocab):\n    pares = Counter()\n    for simbolos, n in vocab.items():\n        for a, b in zip(simbolos, simbolos[1:]):\n            pares[(a, b)] += n\n    return pares\nresultado = contar_pares(vocab).most_common(1)[0][0]",
       'Para cada palabra, recorre zip(simbolos, simbolos[1:]) y suma n a ese par.', orden=True),
    Ej('<p>Paso 3: escribe ' + c('fusionar(vocab, par)') + ', que reemplaza cada aparición del par por un símbolo unido (por ejemplo '
       + c("('b', 'a')") + ' → ' + c("'ba'") + '). Luego corre 6 fusiones y guarda la lista de las reglas aprendidas, en orden, como textos unidos '
       '(por ejemplo ' + c("'ba'") + ').</p>',
       VOCAB + """def contar_pares(vocab):
    pares = Counter()
    for simbolos, n in vocab.items():
        for a, b in zip(simbolos, simbolos[1:]):
            pares[(a, b)] += n
    return pares
def fusionar(vocab, par):
    nuevo = Counter()
    for simbolos, n in vocab.items():
        s, i = [], 0
        while i < len(simbolos):
            # completa: si el par empieza en i, agrega los dos unidos y avanza 2;
            # si no, agrega simbolos[i] y avanza 1 (lo que hace ahora)
            s.append(simbolos[i]); i += 1
        nuevo[tuple(s)] += n
    return nuevo
reglas = []
for _ in range(6):
    par = contar_pares(vocab).most_common(1)[0][0]
    vocab = fusionar(vocab, par)
    reglas.append(par[0] + par[1])
resultado = reglas""",
       VOCAB + """def contar_pares(vocab):
    pares = Counter()
    for simbolos, n in vocab.items():
        for a, b in zip(simbolos, simbolos[1:]):
            pares[(a, b)] += n
    return pares
def fusionar(vocab, par):
    nuevo = Counter()
    for simbolos, n in vocab.items():
        s, i = [], 0
        while i < len(simbolos):
            if i + 1 < len(simbolos) and (simbolos[i], simbolos[i + 1]) == par:
                s.append(simbolos[i] + simbolos[i + 1]); i += 2
            else:
                s.append(simbolos[i]); i += 1
        nuevo[tuple(s)] += n
    return nuevo
reglas = []
for _ in range(6):
    par = contar_pares(vocab).most_common(1)[0][0]
    vocab = fusionar(vocab, par)
    reglas.append(par[0] + par[1])
resultado = reglas""",
       'Si el símbolo i y el i+1 forman el par, agrega los dos unidos y avanza 2; si no, agrega el símbolo i y avanza 1.', orden=True),
    Ej('<p>Ahora usa las reglas para tokenizar una palabra <b>nueva</b>, que no estaba en el corpus: ' + c("'rebajos'") + '. Aplica las reglas en '
       'orden sobre sus caracteres y guarda la lista de tokens resultante.</p>',
       VOCAB + """reglas = [('b', 'a'), ('ba', 'j'), ('baj', 'a'), ('baj', 'o'), ('bajo', '</w>'), ('baja', '</w>')]   # las 6 que aprendiste
def tokenizar(palabra, reglas):
    s = list(a_simbolos(palabra))
    for par in reglas:
        ...
    return s
resultado = tokenizar('rebajos', reglas)""",
       VOCAB + """reglas = [('b', 'a'), ('ba', 'j'), ('baj', 'a'), ('baj', 'o'), ('bajo', '</w>'), ('baja', '</w>')]   # las 6 que aprendiste
def tokenizar(palabra, reglas):
    s = list(a_simbolos(palabra))
    for par in reglas:
        i, t = 0, []
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) == par:
                t.append(s[i] + s[i + 1]); i += 2
            else:
                t.append(s[i]); i += 1
        s = t
    return s
resultado = tokenizar('rebajos', reglas)""",
       'Es la misma fusión del ejercicio anterior, aplicada a una sola palabra y regla por regla.', orden=True),
    propuestos([
        ('Un corpus tiene 1.000.000 de palabras con 6 caracteres en promedio. Con un tokenizador de 4 caracteres por token, ¿cuántos tokens son (contando un espacio por palabra)? '
         'Si el costo de la atención crece como ' + f(r'T^2') + ', ¿cuántas veces más cara es una ventana con tokens de 1 carácter que con tokens de 4?',
         'Son ' + f(r'7\cdot 10^6') + ' caracteres, así que ' + f(r'1{,}75\cdot 10^6') + ' tokens. Con 1 carácter por token la secuencia es 4 veces más larga y la atención ' + f(r'4^2=16') + ' veces más cara.'),
        ('¿Por qué BPE aplica las reglas en el orden en que las aprendió y no "la fusión más larga posible"? Da un ejemplo en que el orden cambia el resultado.',
         'Porque las reglas se aprendieron sobre símbolos que ya incluían las fusiones anteriores. Con reglas (a,b)→ab y (b,c)→bc, "abc" queda [ab, c] aplicando en orden, '
         'pero [a, bc] si se aplicara primero la segunda. El orden hace que entrenar y tokenizar sean consistentes.'),
        ('Un tokenizador entrenado casi solo con inglés comprime el español a 2,8 caracteres por token y el inglés a 4,2. Una API cobra por token. ¿Cuánto más cuesta procesar el mismo contenido en español? '
         '¿Qué efecto tiene en la ventana de contexto?',
         f(r'4{,}2/2{,}8 = 1{,}5') + ': 50 % más tokens, 50 % más caro, y en la misma ventana cabe un tercio menos de texto en español (' + f(r'1/1{,}5\approx 0{,}67') + ').'),
    ]),
    check([
        ('¿Qué ventaja tiene partir de bytes en vez de caracteres Unicode?', 'El vocabulario base es de 256 símbolos y cualquier texto se puede representar: nunca hay token desconocido.'),
        ('¿Por qué a un LLM le puede costar contar las letras de una palabra?', 'Porque la palabra suele ser uno o dos tokens y el modelo recibe esos ids, no las letras.'),
        ('¿Qué controla el número de fusiones en BPE?', 'El tamaño del vocabulario: cada fusión agrega un símbolo.'),
    ]),
])

# ============================================================ 3. Embeddings
l3 = Lec('embeddings', 'Embeddings: palabras como vectores', 'Hipótesis distribucional, PMI, SVD y word2vec con su gradiente', 'Básico', [
    ideas('Un <b>embedding</b> es un vector denso que representa un token. Tokens que aparecen en contextos parecidos terminan con vectores parecidos.',
          'Hay dos caminos equivalentes en el fondo: contar coocurrencias y factorizar la matriz (PMI + SVD), o predecir el contexto con una red (word2vec).',
          'La similitud se mide con el coseno, que ignora el largo de los vectores.'),
    '<h3>De one-hot a vectores densos</h3><p>Con one-hot, cada palabra es un vector de largo ' + f('|V|') + ' con un solo 1. Todos los pares son '
    'ortogonales: "excelente" está tan lejos de "buenísimo" como de "roto". La <b>hipótesis distribucional</b> (Firth, 1957: "conocerás una palabra por '
    'la compañía que tiene") sugiere representar cada palabra por sus contextos.</p>'
    + formula('Información mutua puntual (PMI)', r'\mathrm{PMI}(w,c) = \log\frac{P(w,c)}{P(w)\,P(c)},\qquad \mathrm{PPMI}(w,c) = \max(0,\ \mathrm{PMI}(w,c))',
              'Positiva si ' + f('w') + ' y ' + f('c') + ' aparecen juntas más de lo que esperarías si fueran independientes. PPMI corta los negativos, que con pocos datos son ruido.')
    + '<p>Con las probabilidades estimadas desde una matriz de conteos ' + f('N') + ' (filas = palabras, columnas = contextos): '
      + f(r'P(w,c) = N_{wc}/\sum N') + ', ' + f(r'P(w) = \sum_c N_{wc}/\sum N') + ' y ' + f(r'P(c) = \sum_w N_{wc}/\sum N') + '. '
      'Después, la <b>SVD truncada</b> ' + f(r'M \approx U_k\Sigma_k V_k^\top') + ' da embeddings de dimensión ' + f('k') + ': las filas de ' + f(r'U_k\Sigma_k^{1/2}') + '. '
      'Es el mejor resumen de rango ' + f('k') + ' en norma de Frobenius (teorema de Eckart–Young), el mismo resultado detrás de PCA.</p>'
    '<h3>word2vec: aprender prediciendo</h3><p>El modelo <b>skip-gram</b> aprende dos vectores por palabra: ' + f(r'v_w') + ' (como centro) y '
    + f(r'u_c') + ' (como contexto). Con <b>muestreo negativo</b>, para cada par observado (palabra, contexto) se sortean ' + f('k') + ' contextos falsos '
    + f(r'c_1,\dots,c_k') + ' y se minimiza:</p>'
    + formula('Pérdida de skip-gram con muestreo negativo', r'\mathcal L = -\log\sigma(u_c^\top v_w) - \sum_{i=1}^k \log\sigma(-u_{c_i}^\top v_w),\qquad \sigma(x)=\frac{1}{1+e^{-x}}')
    + deriv('Derivación del gradiente', '<p>Usando ' + f(r"\frac{d}{dx}\log\sigma(x) = 1-\sigma(x)") + ' y ' + f(r"\frac{d}{dx}\log\sigma(-x) = -\sigma(x)") + ':</p>'
        + F(r'\frac{\partial\mathcal L}{\partial v_w} = -(1-\sigma(u_c^\top v_w))\,u_c + \sum_{i=1}^k \sigma(u_{c_i}^\top v_w)\,u_{c_i} = (\sigma(u_c^\top v_w)-1)\,u_c + \sum_{i=1}^k \sigma(u_{c_i}^\top v_w)\,u_{c_i}.')
        + '<p>Se lee así: el vector de la palabra se acerca al contexto real con fuerza ' + f(r'1-\sigma(u_c^\top v_w)') + ' (grande si el modelo aún no lo predice bien) y se '
          'aleja de cada contexto falso con fuerza ' + f(r'\sigma(u_{c_i}^\top v_w)') + ' (grande si el modelo lo confunde con uno real). '
          'Levy y Goldberg (2014) mostraron que, en el óptimo, ' + f(r'u_c^\top v_w = \mathrm{PMI}(w,c) - \log k') + ': word2vec factoriza implícitamente una matriz PMI desplazada.</p>')
    + formula('Similitud coseno', r'\cos(a,b) = \frac{a^\top b}{\lVert a\rVert\,\lVert b\rVert}\in[-1,1]')
    + ojo('Los embeddings aprenden los sesgos del corpus: si en los textos "enfermera" aparece casi siempre con "ella", su vector lo refleja. '
          'Antes de usarlos para decidir sobre personas hay que medir esos sesgos.'),
    Ej('<p>Escribe ' + c('coseno(a, b)') + ' y úsala para encontrar, entre las filas de ' + c('E') + ', la palabra más parecida a '
       + c("'excelente'") + ' (sin contarse a sí misma). Guarda esa palabra.</p>',
       """palabras = ['excelente', 'buenísimo', 'perfecto', 'roto', 'malo', 'demoró']
E = np.array([[0.9, 0.8, 0.1], [0.8, 0.9, 0.2], [0.7, 0.6, 0.0], [-0.8, 0.1, 0.9], [-0.9, -0.2, 0.7], [-0.3, 0.1, 0.8]])
def coseno(a, b):
    ...
q = E[0]
sims = [coseno(q, E[i]) for i in range(1, len(E))]
resultado = ...""",
       """palabras = ['excelente', 'buenísimo', 'perfecto', 'roto', 'malo', 'demoró']
E = np.array([[0.9, 0.8, 0.1], [0.8, 0.9, 0.2], [0.7, 0.6, 0.0], [-0.8, 0.1, 0.9], [-0.9, -0.2, 0.7], [-0.3, 0.1, 0.8]])
def coseno(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
q = E[0]
sims = [coseno(q, E[i]) for i in range(1, len(E))]
resultado = palabras[1 + int(np.argmax(sims))]""",
       'a @ b / (np.linalg.norm(a) * np.linalg.norm(b)); el índice va corrido en 1 porque saltaste la fila 0.'),
    Ej('<p>Calcula la matriz <b>PPMI</b> a partir de la matriz de coocurrencias ' + c('N') + ' (logaritmo natural). Guarda la matriz.</p>',
       """N = np.array([[10, 0, 3], [8, 1, 2], [0, 9, 4]], dtype=float)
total = N.sum()
Pwc = N / total
Pw = ...   # vector columna: suma por fila
Pc = ...   # vector fila: suma por columna
with np.errstate(divide='ignore'):
    pmi = np.log(Pwc / (Pw * Pc))
resultado = ...""",
       """N = np.array([[10, 0, 3], [8, 1, 2], [0, 9, 4]], dtype=float)
total = N.sum()
Pwc = N / total
Pw = Pwc.sum(axis=1, keepdims=True)   # vector columna: suma por fila
Pc = Pwc.sum(axis=0, keepdims=True)   # vector fila: suma por columna
with np.errstate(divide='ignore'):
    pmi = np.log(Pwc / (Pw * Pc))
resultado = np.maximum(pmi, 0)""",
       'sum(axis=1, keepdims=True) para las filas; np.maximum(pmi, 0) corta los negativos (y −∞ de los ceros).', orden=True),
    Ej('<p>Implementa el gradiente de la pérdida de muestreo negativo respecto de ' + f('v_w') + ' (fórmula de arriba) y guárdalo. '
       'La celda compara tu resultado con una derivada numérica para que veas que la fórmula está bien.</p>',
       """sig = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(0)
v, u = rng.normal(size=4), rng.normal(size=4)       # palabra y contexto real
U_neg = rng.normal(size=(3, 4))                      # k = 3 contextos falsos
def perdida(v):
    return -np.log(sig(u @ v)) - np.sum(np.log(sig(-U_neg @ v)))
def gradiente(v):
    ...
num = np.array([(perdida(v + 1e-6 * e) - perdida(v - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
resultado = gradiente(v)
print('diferencia con la derivada numérica:', np.abs(resultado - num).max())""",
       """sig = lambda x: 1 / (1 + np.exp(-x))
rng = np.random.default_rng(0)
v, u = rng.normal(size=4), rng.normal(size=4)       # palabra y contexto real
U_neg = rng.normal(size=(3, 4))                      # k = 3 contextos falsos
def perdida(v):
    return -np.log(sig(u @ v)) - np.sum(np.log(sig(-U_neg @ v)))
def gradiente(v):
    return (sig(u @ v) - 1) * u + sig(U_neg @ v) @ U_neg
num = np.array([(perdida(v + 1e-6 * e) - perdida(v - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
resultado = gradiente(v)
print('diferencia con la derivada numérica:', np.abs(resultado - num).max())""",
       '(σ(u·v) − 1)·u + Σ σ(u_i·v)·u_i; la suma es sig(U_neg @ v) @ U_neg.', orden=True),
    propuestos([
        ('Muestra que si ' + f('w') + ' y ' + f('c') + ' son independientes, ' + f(r'\mathrm{PMI}(w,c)=0') + '. ¿Qué significa un PMI de ' + f(r'\log 4') + '?',
         'Si son independientes ' + f(r'P(w,c)=P(w)P(c)') + ' y el cociente es 1, cuyo log es 0. Un PMI de ' + f(r'\log 4') + ' significa que aparecen juntas 4 veces más de lo esperado bajo independencia.'),
        ('Prueba que el coseno no cambia si multiplicas un vector por una constante positiva, y que sí cambia el producto punto. ¿Por qué eso hace al coseno preferible para comparar palabras con frecuencias muy distintas?',
         f(r'\cos(\lambda a,b) = \frac{\lambda a^\top b}{\lambda\lVert a\rVert\lVert b\rVert} = \cos(a,b)') + ' para ' + f(r'\lambda>0') + '. El producto punto crece con la norma, y las palabras frecuentes suelen tener normas mayores: dominarían cualquier comparación.'),
        ('Con la fórmula del gradiente, explica qué pasa cuando el modelo ya predice muy bien un contexto real (' + f(r'u_c^\top v_w \gg 0') + ') y no confunde ningún negativo (' + f(r'u_{c_i}^\top v_w \ll 0') + ').',
         'Los factores ' + f(r'1-\sigma(u_c^\top v_w)') + ' y ' + f(r'\sigma(u_{c_i}^\top v_w)') + ' tienden a 0: el gradiente se anula y ese par casi no mueve los vectores. El aprendizaje se concentra en los ejemplos que el modelo aún hace mal.'),
    ]),
    check([
        ('¿Por qué dos sinónimos que nunca aparecen juntos pueden tener embeddings muy parecidos?', 'Porque lo que importa es que compartan <b>contextos</b>, no que aparezcan juntos.'),
        ('¿Qué relación hay entre la SVD de la matriz PPMI y PCA?', 'Ambas son la mejor aproximación de rango k en norma de Frobenius (Eckart–Young); PCA es la SVD de los datos centrados.'),
        ('En word2vec, ¿para qué sirven los ejemplos negativos?', 'Para que la tarea no se resuelva con todos los vectores iguales y grandes: el modelo tiene que distinguir contextos reales de falsos.'),
    ]),
])

# ============================================================ 4. Atención
l4 = Lec('atencion', 'Atención: cada token mira a los demás', 'Consultas, claves y valores; por qué se divide por √d; máscara causal y costo', 'Intermedio', [
    ideas('La atención es una <b>búsqueda suave</b>: cada token arma una consulta, la compara con las claves de todos los tokens y promedia sus valores según el parecido.',
          'Se divide por ' + f(r'\sqrt{d_k}') + ' para que los puntajes no crezcan con la dimensión y el softmax no se sature.',
          'En un modelo que genera texto, la <b>máscara causal</b> impide mirar tokens futuros.'),
    '<h3>La fórmula</h3><p>Cada token ' + f('i') + ', con representación ' + f(r'x_i\in\mathbb R^{d}') + ', produce tres vectores con matrices aprendidas: '
    'consulta ' + f(r'q_i = W_Q x_i') + ', clave ' + f(r'k_i = W_K x_i') + ' y valor ' + f(r'v_i = W_V x_i') + '. Apilando por filas, ' + f(r'Q,K\in\mathbb R^{T\times d_k}') + ', ' + f(r'V\in\mathbb R^{T\times d_v}') + ':</p>'
    + formula('Atención de producto punto escalado', r'\text{Atención}(Q,K,V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)\,V',
              'El softmax se aplica por fila. ' + f('M') + ' es la máscara: 0 donde se permite mirar y ' + f(r'-\infty') + ' donde no.')
    + '<p>Cada fila de ' + f(r'A = \mathrm{softmax}(\cdot)') + ' es una distribución de probabilidad: suma 1 y es no negativa. Por eso la salida del token '
      + f('i') + ' es una <b>combinación convexa</b> de los valores: ' + f(r'o_i = \sum_j A_{ij} v_j') + '. Es como un diccionario en que, en vez de buscar la clave '
      'exacta, devuelves un promedio de todos los valores ponderado por qué tanto se parece cada clave a tu consulta.</p>'
    + deriv('Por qué dividir por √d_k', '<p>Supón que las componentes de ' + f('q') + ' y ' + f('k') + ' son independientes, con media 0 y varianza 1. Entonces</p>'
        + F(r'\mathbb E[q^\top k] = \sum_{l=1}^{d_k}\mathbb E[q_l]\,\mathbb E[k_l] = 0,\qquad \mathrm{Var}(q^\top k) = \sum_{l=1}^{d_k}\mathrm{Var}(q_l k_l) = \sum_{l=1}^{d_k}\mathbb E[q_l^2]\,\mathbb E[k_l^2] = d_k.')
        + '<p>La desviación de los puntajes crece como ' + f(r'\sqrt{d_k}') + '. Con ' + f(r'd_k=128') + ' los puntajes típicos están en ±11: el softmax pone casi toda la probabilidad '
          'en un solo token y su gradiente, ' + f(r'\partial a_i/\partial z_j = a_i(\delta_{ij}-a_j)') + ', se vuelve casi cero (si ' + f(r'a_i\approx 1') + ' o ' + f(r'a_i\approx 0') + ', todos los productos son chicos). '
          'Dividiendo por ' + f(r'\sqrt{d_k}') + ' la varianza vuelve a 1 sin importar la dimensión.</p>')
    + '<h3>Máscara causal</h3><p>Para generar texto, el token ' + f('i') + ' solo puede usar los tokens ' + f(r'j\le i') + ': si mirara el futuro, durante el entrenamiento '
      'estaría copiando la respuesta. La máscara pone ' + f(r'M_{ij}=-\infty') + ' para ' + f('j>i') + ' (triángulo superior), y como ' + f(r'e^{-\infty}=0') + ', esos pesos quedan en cero. '
      'Así se entrenan las ' + f('T') + ' predicciones de una secuencia <b>en paralelo</b>, en una sola pasada.</p>'
    + formula('Costo', r'\text{tiempo } O(T^2 d_k),\qquad \text{memoria de } A:\ O(T^2)',
              'Por eso duplicar la ventana de contexto cuadruplica el costo de la atención, y existen variantes eficientes (FlashAttention reordena el cálculo para no guardar ' + f('A') + ' entera).')
    + ojo('Un peso de atención alto no es una "explicación" de la predicción: hay muchas capas y cabezas, y la salida pasa además por la red feed-forward. '
          'Mirar mapas de atención sirve para explorar, no para concluir.'),
    demo("""Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
z = Q @ K.T / np.sqrt(2)
A = np.exp(z - z.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
print('pesos (cada fila suma 1):\\n', A.round(3))
print('salida:\\n', (A @ V).round(2))"""),
    Ej('<p>Implementa ' + c('atencion(Q, K, V, causal)') + ': puntajes escalados, máscara opcional (' + c('-np.inf') + ' sobre la diagonal), softmax estable '
       'por fila y producto con ' + c('V') + '. Guarda la salida con máscara causal para las matrices dadas.</p>',
       """rng = np.random.default_rng(1)
T, d = 4, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 3))
def softmax_filas(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
def atencion(Q, K, V, causal=False):
    z = ...
    if causal:
        z = z + np.triu(np.full((len(Q), len(K)), -np.inf), k=1)
    return ...
resultado = atencion(Q, K, V, causal=True)""",
       """rng = np.random.default_rng(1)
T, d = 4, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 3))
def softmax_filas(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
def atencion(Q, K, V, causal=False):
    z = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        z = z + np.triu(np.full((len(Q), len(K)), -np.inf), k=1)
    return softmax_filas(z) @ V
resultado = atencion(Q, K, V, causal=True)""",
       'z = Q @ K.T / np.sqrt(d_k); al final softmax_filas(z) @ V.', orden=True),
    Ej('<p>Comprueba la derivación con una simulación: genera 20.000 pares de vectores ' + f('q, k') + ' con componentes normales estándar en '
       'dimensión 64 (' + c('rng = np.random.default_rng(0)') + ', primero ' + c('q') + ' y después ' + c('k') + ', cada uno de forma ' + c('(20000, 64)') + '). '
       'Guarda la lista ' + c('[varianza de q·k, varianza de q·k/√64]') + '.</p>',
       """rng = np.random.default_rng(0)
q = rng.normal(size=(20000, 64))
k = rng.normal(size=(20000, 64))
punto = ...   # un producto punto por fila
resultado = [punto.var(), ...]""",
       """rng = np.random.default_rng(0)
q = rng.normal(size=(20000, 64))
k = rng.normal(size=(20000, 64))
punto = (q * k).sum(axis=1)   # un producto punto por fila
resultado = [punto.var(), (punto / np.sqrt(64)).var()]""",
       '(q * k).sum(axis=1) da los 20.000 productos punto.', orden=True),
    Ej('<p>Un modelo con ventana de contexto ' + f('T') + ' guarda la matriz de atención en ' + c('float16') + ' (2 bytes por número) para cada una de sus '
       + f('h') + ' cabezas y ' + f('L') + ' capas (sin trucos como FlashAttention). Escribe la función de memoria en GB (' + f(r'10^9') + ' bytes) y guarda la lista para '
       + f('T') + ' = 2.048 y 32.768 con ' + f('h=32') + ', ' + f('L=32') + '.</p>',
       "def memoria_atencion_gb(T, h, L, bytes_=2):\n    return ...\nresultado = [memoria_atencion_gb(2048, 32, 32), memoria_atencion_gb(32768, 32, 32)]",
       "def memoria_atencion_gb(T, h, L, bytes_=2):\n    return T * T * h * L * bytes_ / 1e9\nresultado = [memoria_atencion_gb(2048, 32, 32), memoria_atencion_gb(32768, 32, 32)]",
       'Son T × T números por cabeza y por capa.', orden=True),
    '<p>Mira el segundo número: con 32.768 tokens la matriz no cabe en ninguna GPU. Por eso los modelos de contexto largo no la guardan entera.</p>',
    propuestos([
        ('Muestra que si todas las claves son iguales, la salida de la atención es el promedio simple de los valores, sin importar la consulta.',
         'Si ' + f(r'k_j=k') + ' para todo ' + f('j') + ', todos los puntajes de la fila ' + f('i') + ' valen ' + f(r'q_i^\top k/\sqrt{d_k}') + ' y el softmax de valores iguales es uniforme: ' + f(r'A_{ij}=1/T') + ', así que ' + f(r'o_i=\frac1T\sum_j v_j') + '.'),
        ('Con la máscara causal, ¿cuántos de los ' + f(r'T^2') + ' pesos de atención pueden ser distintos de cero? ¿Qué fracción es para ' + f(r'T\to\infty') + '?',
         'Los de ' + f(r'j\le i') + ': ' + f(r'T(T+1)/2') + '. La fracción ' + f(r'\frac{T+1}{2T}\to\tfrac12') + '.'),
        ('Deriva el jacobiano del softmax: si ' + f(r'a=\mathrm{softmax}(z)') + ', muestra que ' + f(r'\partial a_i/\partial z_j = a_i(\delta_{ij}-a_j)') + ' y úsalo para explicar por qué un softmax saturado casi no aprende.',
         'Con ' + f(r'a_i = e^{z_i}/S') + ' y ' + f(r'S=\sum_l e^{z_l}') + ': si ' + f('i=j') + ', ' + f(r'\partial a_i/\partial z_i = (e^{z_i}S - e^{z_i}e^{z_i})/S^2 = a_i - a_i^2') + '; si ' + f(r'i\ne j') + ', '
         + f(r'\partial a_i/\partial z_j = -e^{z_i}e^{z_j}/S^2 = -a_ia_j') + '. Si una ' + f(r'a_m\approx 1') + ' y las demás ' + f(r'\approx 0') + ', todas las entradas ' + f(r'a_i(\delta_{ij}-a_j)') + ' son casi cero: el gradiente no fluye.'),
    ]),
    check([
        ('¿Qué garantiza que la salida de la atención esté "dentro" de los valores?', 'Que los pesos de cada fila son no negativos y suman 1: es un promedio ponderado.'),
        ('¿Qué pasa con la varianza de los puntajes si no se divide y la dimensión se cuadruplica?', 'Se cuadruplica (crece como d_k) y la desviación se duplica.'),
        ('¿Por qué la máscara usa −∞ y no 0?', 'Porque se suma antes del softmax: e^{−∞} = 0 deja el peso en cero; sumar 0 no cambiaría nada.'),
    ]),
])

# ============================================================ 5. Transformer
l5 = Lec('transformer', 'El transformer por dentro', 'Varias cabezas, residuales, LayerNorm, posiciones y cuántos parámetros tiene', 'Intermedio', [
    ideas('Un transformer apila bloques iguales. Cada bloque tiene atención (los tokens se comunican) y una red feed-forward (cada token se procesa por separado), ambas con conexión residual y normalización.',
          'Casi todos los parámetros están en matrices de ' + f(r'd\times d') + ': un bloque tiene unos ' + f(r'12d^2') + '. Con eso puedes estimar el tamaño de cualquier modelo.',
          'La atención no sabe de orden: la posición se agrega aparte.'),
    '<h3>Un bloque, en ecuaciones</h3><p>Con la variante "pre-LN" (la que usan casi todos los modelos actuales), la representación ' + f(r'X\in\mathbb R^{T\times d}') + ' pasa por:</p>'
    + F(r'X \leftarrow X + \mathrm{MHA}(\mathrm{LN}(X)),\qquad X \leftarrow X + \mathrm{FFN}(\mathrm{LN}(X)).')
    + '<p><b>Atención de varias cabezas (MHA).</b> En vez de una atención de dimensión ' + f('d') + ', se hacen ' + f('h') + ' en paralelo con ' + f(r'd_k = d/h') + ' cada una, se concatenan y se mezclan con ' + f(r'W_O\in\mathbb R^{d\times d}') + '. '
      'Cada cabeza puede especializarse (una sigue la sintaxis, otra copia nombres, etc.) con el mismo costo total.</p>'
      '<p><b>Red feed-forward (FFN).</b> Dos capas lineales con una activación (GELU) en medio, aplicadas a cada token por separado: '
      + f(r'\mathrm{FFN}(x) = W_2\,\mathrm{GELU}(W_1x+b_1)+b_2') + ', con la capa oculta de tamaño ' + f('4d') + '.</p>'
    + formula('Normalización de capa (LayerNorm)', r'\mathrm{LN}(x) = \gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta,\qquad \mu=\frac1d\sum_{l}x_l,\ \ \sigma^2=\frac1d\sum_l (x_l-\mu)^2',
              'Normaliza cada token por separado (no por lote, a diferencia de BatchNorm), así funciona igual con cualquier largo de secuencia y tamaño de lote.')
    + '<p><b>Residuales.</b> La suma ' + f(r'X + f(X)') + ' crea un "flujo residual": cada bloque escribe una corrección sobre lo que ya había. '
      'El gradiente llega a las primeras capas por el camino de la identidad ' + f(r'\partial(X+f(X))/\partial X = I + \partial f/\partial X') + ', lo que permite entrenar cientos de capas.</p>'
    '<h3>Posiciones</h3><p>La atención es <b>equivariante a permutaciones</b>: si desordenas los tokens, la salida se desordena igual. "El perro mordió al cartero" y '
    '"el cartero mordió al perro" se verían iguales. Se agrega información de posición; la versión original usa senos y cosenos:</p>'
    + F(r'PE_{p,\,2i} = \sin\!\Big(\frac{p}{10000^{2i/d}}\Big),\qquad PE_{p,\,2i+1} = \cos\!\Big(\frac{p}{10000^{2i/d}}\Big).')
    + '<p>Cada par de dimensiones es un reloj con otra frecuencia. Modelos más recientes usan <b>RoPE</b>, que rota las consultas y claves según la posición para que el producto '
      + f(r'q_i^\top k_j') + ' dependa de la distancia ' + f('i-j') + '.</p>'
    '<h3>Contar parámetros</h3>'
    + deriv('Derivación: un bloque tiene 12d² + 13d parámetros', '<p>Atención: ' + f(r'W_Q,W_K,W_V,W_O') + ' son ' + f(r'd\times d') + ' con sesgo cada una: ' + f(r'4d^2+4d') + '. '
        'FFN: ' + f(r'W_1\in\mathbb R^{4d\times d}') + ' con sesgo ' + f('4d') + ' y ' + f(r'W_2\in\mathbb R^{d\times 4d}') + ' con sesgo ' + f('d') + ': ' + f(r'8d^2+5d') + '. '
        'Dos LayerNorm: ' + f('4d') + ' (' + f(r'\gamma') + ' y ' + f(r'\beta') + ' cada una). Total:</p>' + F(r'(4d^2+4d)+(8d^2+5d)+4d = 12d^2+13d.')
        + '<p>Fuera de los bloques: embeddings de tokens ' + f(r'|V|\,d') + ', de posición ' + f(r'T_{\max}\,d') + ' (si son aprendidos) y una LayerNorm final (' + f('2d') + '). '
          'Si la capa de salida comparte pesos con los embeddings ("pesos atados"), no suma nada.</p>')
    + formula('Tamaño aproximado de un transformer', r'N \approx 12\,L\,d^2 + |V|\,d', 'Para modelos grandes el término ' + f(r'12Ld^2') + ' domina.')
    + ojo('La memoria para <b>generar</b> no es solo la de los pesos. La caché de claves y valores (KV cache) guarda ' + f(r'2\cdot L\cdot T\cdot d') + ' números por secuencia: '
          'con contextos largos y muchos usuarios a la vez, puede pesar más que el modelo.'),
    Ej('<p>Escribe ' + c('n_parametros(L, d, V, T_max)') + ' con la cuenta exacta de arriba (pesos atados) y comprueba que GPT-2 pequeño '
       '(' + f(r'L=12') + ', ' + f(r'd=768') + ', ' + f(r'|V|=50.257') + ', ' + f(r'T_{\max}=1.024') + ') da 124.439.808, el número oficial. Guarda ese valor.</p>',
       "def n_parametros(L, d, V, T_max):\n    por_bloque = ...\n    return ...\nresultado = n_parametros(12, 768, 50257, 1024)",
       "def n_parametros(L, d, V, T_max):\n    por_bloque = 12 * d**2 + 13 * d\n    return L * por_bloque + V * d + T_max * d + 2 * d\nresultado = n_parametros(12, 768, 50257, 1024)",
       'L·(12d² + 13d) + |V|·d + T_max·d + 2d (la LayerNorm final).'),
    Ej('<p>Implementa LayerNorm por fila (' + f(r'\varepsilon = 10^{-5}') + ', con ' + c('gamma') + ' y ' + c('beta') + ' dados) y guarda el resultado de aplicarla a ' + c('X') + '.</p>',
       """X = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 14.0], [-1.0, 0.0, 1.0, 0.0]])
gamma = np.array([1.0, 1.0, 2.0, 2.0])
beta = np.array([0.0, 0.5, 0.0, -0.5])
def layer_norm(X, gamma, beta, eps=1e-5):
    mu = ...
    var = ...
    return ...
resultado = layer_norm(X, gamma, beta)""",
       """X = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 14.0], [-1.0, 0.0, 1.0, 0.0]])
gamma = np.array([1.0, 1.0, 2.0, 2.0])
beta = np.array([0.0, 0.5, 0.0, -0.5])
def layer_norm(X, gamma, beta, eps=1e-5):
    mu = X.mean(axis=1, keepdims=True)
    var = X.var(axis=1, keepdims=True)
    return gamma * (X - mu) / np.sqrt(var + eps) + beta
resultado = layer_norm(X, gamma, beta)""",
       'Media y varianza por fila (axis=1, keepdims=True); la varianza es la poblacional (np.var por defecto).', orden=True),
    Ej('<p>Arma la matriz de codificación posicional sinusoidal para ' + f(r'T=6') + ' posiciones y ' + f(r'd=8') + ' (columnas pares con seno, impares con coseno) y guárdala.</p>',
       "T, d = 6, 8\np = np.arange(T)[:, None]\ni = np.arange(d // 2)[None, :]\nangulo = ...\nPE = np.zeros((T, d))\nPE[:, 0::2] = ...\nPE[:, 1::2] = ...\nresultado = PE",
       "T, d = 6, 8\np = np.arange(T)[:, None]\ni = np.arange(d // 2)[None, :]\nangulo = p / 10000 ** (2 * i / d)\nPE = np.zeros((T, d))\nPE[:, 0::2] = np.sin(angulo)\nPE[:, 1::2] = np.cos(angulo)\nresultado = PE",
       'angulo = p / 10000 ** (2 * i / d), con broadcasting entre la columna p y la fila i.', orden=True),
    Ej('<p>Memoria de la KV cache en GB para un modelo con ' + f(r'L=32') + ' capas y ' + f(r'd=4.096') + ', en ' + c('bfloat16') + ' (2 bytes), con '
       '64 usuarios a la vez, cada uno con 8.192 tokens de contexto. Guarda el número.</p>',
       "L, d, T, usuarios, bytes_ = 32, 4096, 8192, 64, 2\nresultado = ...",
       "L, d, T, usuarios, bytes_ = 32, 4096, 8192, 64, 2\nresultado = 2 * L * T * d * bytes_ * usuarios / 1e9",
       'Claves y valores (×2), en cada capa, para cada token y cada usuario.'),
    propuestos([
        ('Un modelo tiene ' + f(r'L=80') + ' capas, ' + f(r'd=8.192') + ' y ' + f(r'|V|=128.000') + '. Estima su número de parámetros con ' + f(r'12Ld^2+|V|d') + '. ¿Qué fracción está en los embeddings?',
         f(r'12\cdot 80\cdot 8192^2\approx 6{,}44\cdot10^{10}') + ' y ' + f(r'128000\cdot 8192\approx 1{,}05\cdot 10^9') + ': unos 65 mil millones, con 1,6 % en los embeddings.'),
        ('Demuestra que una capa de atención sin posiciones es equivariante a permutaciones: si ' + f('P') + ' es una matriz de permutación, ' + f(r'\text{Atención}(PQ,PK,PV) = P\,\text{Atención}(Q,K,V)') + ' (sin máscara).',
         f(r'(PQ)(PK)^\top = PQK^\top P^\top') + '. El softmax por filas conmuta con permutar filas y columnas a la vez: ' + f(r'\mathrm{softmax}(PZP^\top) = P\,\mathrm{softmax}(Z)\,P^\top') + '. '
         'Multiplicando por ' + f('PV') + ' y usando ' + f(r'P^\top P = I') + ' queda ' + f(r'P\,\mathrm{softmax}(Z)V') + '.'),
        ('¿Por qué, con varias cabezas de dimensión ' + f('d/h') + ', el número de parámetros de la atención no depende de ' + f('h') + '?',
         'Cada cabeza tiene ' + f(r'W_Q,W_K,W_V') + ' de ' + f(r'(d/h)\times d') + ': en total ' + f(r'3h\cdot\frac{d}{h}\cdot d = 3d^2') + ', más ' + f(r'W_O') + ' de ' + f(r'd^2') + '. El número de cabezas reparte la dimensión, no la multiplica.'),
    ]),
    check([
        ('¿Qué parte del bloque mezcla información entre tokens y cuál no?', 'La atención mezcla entre tokens; la FFN procesa cada token por separado.'),
        ('¿Qué diferencia hay entre LayerNorm y BatchNorm?', 'LayerNorm normaliza cada ejemplo (token) sobre sus dimensiones; BatchNorm normaliza cada dimensión sobre el lote.'),
        ('Si duplicas d y dejas igual L, ¿cuánto crece aproximadamente el modelo?', 'Unas 4 veces, porque domina 12Ld².'),
    ]),
])

# ============================================================ 6. Entrenamiento y escala
l6 = Lec('escala', 'Entrenar un LLM: pérdida, cómputo, memoria y leyes de escala', 'Entropía cruzada, 6ND, 16 bytes por parámetro, Chinchilla y energía', 'Intermedio', [
    ideas('Un LLM se preentrena minimizando la entropía cruzada del siguiente token: es máxima verosimilitud sobre billones de tokens.',
          'El costo de entrenar se estima con una regla simple: ' + f(r'C\approx 6ND') + ' operaciones para ' + f('N') + ' parámetros y ' + f('D') + ' tokens.',
          'Con un presupuesto de cómputo fijo, conviene crecer en parámetros y en datos a la vez (Chinchilla: unos 20 tokens por parámetro).'),
    '<h3>La pérdida</h3><p>Para cada posición, la red entrega logits ' + f(r'z\in\mathbb R^{|V|}') + ' y la pérdida es la entropía cruzada con el token que sí venía:</p>'
    + F(r'\ell_t = -\log\mathrm{softmax}(z)_{w_t} = -z_{w_t} + \log\sum_{v} e^{z_v},\qquad \frac{\partial\ell_t}{\partial z} = \mathrm{softmax}(z) - e_{w_t}.')
    + '<p>El gradiente respecto de los logits es "lo que predije menos lo que era": simple y estable. Durante el entrenamiento se usa <b>teacher forcing</b>: '
      'cada posición recibe el texto real anterior, no lo que el modelo generó, y por eso las ' + f('T') + ' predicciones se calculan en paralelo.</p>'
    + deriv('De dónde sale C ≈ 6ND', '<p>Una capa lineal ' + f(r'y=Wx') + ' con ' + f(r'W\in\mathbb R^{m\times n}') + ' hace ' + f('mn') + ' multiplicaciones y ' + f('mn') + ' sumas por token: '
        '<b>2 operaciones por parámetro</b> en la pasada hacia adelante. Hacia atrás hay que calcular dos productos del mismo tamaño: el gradiente respecto de la entrada '
        + f(r'\partial\ell/\partial x = W^\top\partial\ell/\partial y') + ' y respecto de los pesos ' + f(r'\partial\ell/\partial W = (\partial\ell/\partial y)\,x^\top') + ': 4 operaciones por parámetro. '
        'En total 6 por parámetro y por token:</p>' + F(r'C \approx 6\,N\,D\ \text{FLOP}.')
        + '<p>Ignora la atención (' + f(r'O(T^2)') + '), que es menor salvo con contextos muy largos.</p>')
    + '<h3>Memoria para entrenar</h3><p>Con precisión mixta y el optimizador Adam, por cada parámetro se guardan: pesos en bf16 (2 bytes), gradientes en bf16 (2), una copia '
      'maestra en fp32 (4) y los dos momentos de Adam en fp32 (4 + 4).</p>'
    + formula('Regla de memoria', r'\text{memoria} \approx 16\ \text{bytes} \times N\quad(\text{sin contar activaciones})',
              'Un modelo de 7.000 millones de parámetros necesita unos 112 GB solo en estado: no cabe en una GPU de 80 GB y hay que repartirlo.')
    + '<h3>Leyes de escala</h3><p>Empíricamente, la pérdida de prueba baja como una ley de potencia en parámetros y datos:</p>'
    + F(r'L(N,D) \approx E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}')
    + '<p>' + f('E') + ' es la entropía irreducible del texto. El trabajo de Chinchilla (Hoffmann et al., 2022) estimó que, para un cómputo fijo ' + f(r'C=6ND') + ', '
      'el óptimo crece en ' + f('N') + ' y en ' + f('D') + ' en proporciones parecidas, con unos <b>20 tokens por parámetro</b>.</p>'
    + deriv('Tamaño óptimo con la regla de 20 tokens por parámetro', F(r'D = 20N,\quad C = 6ND = 120N^2 \;\Rightarrow\; N^* = \sqrt{C/120},\qquad D^* = 20N^*.')
        + '<p>Muchos modelos actuales se entrenan con <b>muchos más</b> tokens que eso: si el modelo se va a usar millones de veces, conviene uno más chico entrenado más tiempo, '
          'porque el costo de usarlo (inferencia, ~' + f('2N') + ' operaciones por token generado) domina.</p>')
    + '<h3>Tiempo y energía</h3>' + formula('Horas de GPU', r'\text{horas} = \frac{C}{\text{FLOP/s pico}\times \mathrm{MFU}\times 3600}',
              'MFU (uso de los FLOP del modelo) es qué fracción del pico se aprovecha de verdad; 35 % a 50 % es típico.')
    + '<p>La energía es horas × potencia por GPU × PUE (sobrecosto del centro de datos, ~1,1 a 1,5). A eso se suma el agua de enfriamiento. '
      'Las cuentas de esta lección son las que permiten comparar el costo ambiental de distintas decisiones de diseño.</p>'
    + ojo('Una pérdida de entrenamiento que baja no garantiza nada: hay que mirar la pérdida en datos de <b>validación</b> que el modelo no vio, y cuidar que esos datos no estén repetidos en el entrenamiento (contaminación).'),
    Ej('<p>Verifica el gradiente de la entropía cruzada respecto de los logits: implementa la pérdida y ' + c('grad = softmax(z) − e_w') + ' y guarda el gradiente para los logits dados y el token correcto 2.</p>',
       """z = np.array([2.0, -1.0, 0.5, 0.0, 1.5])
w = 2
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
def perdida(z):
    return -np.log(softmax(z)[w])
grad = ...
num = np.array([(perdida(z + 1e-6 * e) - perdida(z - 1e-6 * e)) / 2e-6 for e in np.eye(5)])
print('máxima diferencia con la numérica:', np.abs(grad - num).max())
resultado = grad""",
       """z = np.array([2.0, -1.0, 0.5, 0.0, 1.5])
w = 2
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
def perdida(z):
    return -np.log(softmax(z)[w])
grad = softmax(z) - np.eye(5)[w]
num = np.array([(perdida(z + 1e-6 * e) - perdida(z - 1e-6 * e)) / 2e-6 for e in np.eye(5)])
print('máxima diferencia con la numérica:', np.abs(grad - num).max())
resultado = grad""",
       'np.eye(5)[w] es el vector one-hot del token correcto.', orden=True),
    Ej('<p>Con la regla de Chinchilla, ¿qué ' + f('N^*') + ' y ' + f('D^*') + ' corresponden a un presupuesto ' + f(r'C = 10^{23}') + ' FLOP? Guarda ' + c('[N, D]') + '.</p>',
       "C = 1e23\nN = ...\nD = ...\nresultado = [N, D]", "C = 1e23\nN = np.sqrt(C / 120)\nD = 20 * N\nresultado = [N, D]",
       'C = 6·N·20N = 120 N².', orden=True),
    Ej('<p>Entrenar un modelo de 7.000 millones de parámetros con 2 billones (' + f(r'2\cdot10^{12}') + ') de tokens en GPU de ' + f(r'10^{15}') + ' FLOP/s pico al 40 % de MFU. '
       'Cada GPU consume 0,7 kW y el PUE es 1,2. Guarda ' + c('[horas de GPU, energía en MWh]') + '.</p>',
       "N, D = 7e9, 2e12\npico, mfu = 1e15, 0.40\nkw, pue = 0.7, 1.2\nC = ...\nhoras = ...\nmwh = ...\nresultado = [horas, mwh]",
       "N, D = 7e9, 2e12\npico, mfu = 1e15, 0.40\nkw, pue = 0.7, 1.2\nC = 6 * N * D\nhoras = C / (pico * mfu * 3600)\nmwh = horas * kw * pue / 1000\nresultado = [horas, mwh]",
       'C = 6ND; horas = C / (pico·MFU·3600); MWh = horas · kW · PUE / 1000.', orden=True),
    propuestos([
        ('Muestra que el gradiente de la entropía cruzada respecto de los logits suma cero. ¿Qué significa esto?',
         f(r'\sum_v(\mathrm{softmax}(z)_v - [v=w]) = 1 - 1 = 0') + '. Sumar una constante a todos los logits no cambia el softmax, así que la pérdida no puede cambiar en esa dirección.'),
        ('Un modelo de 70.000 millones de parámetros se entrena con 15 billones de tokens. ¿Cuántos tokens por parámetro usa? ¿Cuántas veces más cómputo que el óptimo de Chinchilla para ese mismo ' + f('N') + '?',
         f(r'15\cdot10^{12}/7\cdot10^{10}\approx 214') + ' tokens por parámetro, unas ' + f(r'214/20\approx 10{,}7') + ' veces los datos (y el cómputo) de Chinchilla para ese tamaño. Se hace porque abarata la inferencia.'),
        ('Para generar un token, un modelo hace unas ' + f('2N') + ' operaciones. Si el modelo de 7.000 millones del ejercicio genera ' + f(r'10^{12}') + ' tokens en su vida útil, compara el cómputo de inferencia con el de entrenamiento.',
         'Inferencia: ' + f(r'2\cdot 7\cdot10^9\cdot10^{12} = 1{,}4\cdot10^{22}') + '. Entrenamiento: ' + f(r'6\cdot7\cdot10^9\cdot2\cdot10^{12} = 8{,}4\cdot10^{22}') + '. La inferencia es 1/6 del entrenamiento; con '
         + f(r'10^{13}') + ' tokens generados lo superaría.'),
    ]),
    check([
        ('¿Por qué hacia atrás se gasta el doble que hacia adelante?', 'Porque hay que calcular dos gradientes de igual tamaño: respecto de la entrada y respecto de los pesos.'),
        ('¿De dónde salen los 16 bytes por parámetro?', '2 (pesos bf16) + 2 (gradientes) + 4 (copia fp32) + 4 + 4 (momentos de Adam).'),
        ('¿Por qué un laboratorio entrenaría "de más" un modelo chico?', 'Porque luego se usa muchísimo y el costo de inferencia crece con N: un modelo chico y bien entrenado es más barato de servir.'),
    ]),
])

# ============================================================ 7. Decodificación
SOFT = """def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()
"""
l7 = Lec('decodificar', 'Generar texto: temperatura, top-k y top-p', 'Codicioso, haz, muestreo y cómo cada perilla cambia la distribución', 'Intermedio', [
    ideas('El modelo entrega una distribución sobre el siguiente token; la <b>decodificación</b> decide qué hacer con ella.',
          'La temperatura estira o aplana la distribución; top-k y top-p cortan la cola de tokens improbables antes de sortear.',
          'Elegir siempre el más probable produce texto repetitivo; sortear sin cortar produce texto incoherente.'),
    '<h3>Estrategias</h3>' + tabla(['estrategia', 'qué hace', 'cuándo'], [
        ['codiciosa (greedy)', 'toma siempre el token más probable', 'respuestas cortas y deterministas'],
        ['búsqueda en haz (beam)', 'mantiene las ' + f('B') + ' secuencias parciales más probables', 'traducción, resúmenes'],
        ['muestreo', 'sortea según las probabilidades', 'texto abierto, creatividad']])
    + '<p>Ni la codiciosa ni el haz encuentran necesariamente la secuencia <b>más probable</b> (eso exigiría revisar ' + f(r'|V|^T') + ' secuencias), y además la secuencia más probable suele ser aburrida y repetitiva.</p>'
    + formula('Softmax con temperatura', r'p_i(T) = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}')
    + deriv('Qué pasa en los extremos de T', '<p>Sea ' + f(r'z_m = \max_j z_j') + ' (único). Dividiendo numerador y denominador por ' + f(r'e^{z_m/T}') + ':</p>'
        + F(r'p_i(T) = \frac{e^{(z_i-z_m)/T}}{\sum_j e^{(z_j-z_m)/T}}.')
        + '<p>Si ' + f(r'T\to 0^+') + ', para ' + f(r'i\ne m') + ' el exponente ' + f(r'(z_i-z_m)/T\to-\infty') + ' y ' + f(r'p_i\to 0') + ', mientras ' + f(r'p_m\to 1') + ': es la decodificación codiciosa. '
          'Si ' + f(r'T\to\infty') + ', todos los exponentes tienden a 0 y ' + f(r'p_i\to 1/|V|') + ': uniforme. Entre medio, la entropía de ' + f('p(T)') + ' crece con ' + f('T') + '.</p>')
    + '<h3>Cortar la cola</h3><ul><li><b>Top-k:</b> quédate con los ' + f('k') + ' tokens más probables, pon el resto en cero y renormaliza.</li>'
      '<li><b>Top-p (núcleo):</b> ordena de mayor a menor y quédate con el conjunto más chico cuya probabilidad acumulada llegue a ' + f('p') + '. '
      'Se adapta: si el modelo está seguro, quedan pocos tokens; si duda, quedan muchos.</li></ul>'
    + F(r'S_p = \text{el menor conjunto de tokens más probables con } \sum_{i\in S_p} p_i \ge p,\qquad \tilde p_i = \frac{p_i\,[i\in S_p]}{\sum_{j\in S_p}p_j}.')
    + ojo('Temperatura 0 no hace que el modelo "diga la verdad": solo lo hace determinista. Una respuesta equivocada con temperatura 0 es equivocada todas las veces.'),
    Ej('<p>Con los logits dados, guarda la lista de distribuciones (como listas) para ' + f('T') + ' = 0,5, 1 y 2.</p>',
       SOFT + "z = [3.0, 2.0, 1.0, 0.0]\nresultado = ...", SOFT + "z = [3.0, 2.0, 1.0, 0.0]\nresultado = [list(softmax(z, T)) for T in [0.5, 1, 2]]",
       'Una lista por comprensión que llame a softmax(z, T).', orden=True),
    Ej('<p>Implementa el filtro <b>top-k</b>: deja las ' + f('k') + ' probabilidades más altas, pon el resto en 0 y renormaliza. Guarda el resultado con ' + f('k=3') + '.</p>',
       "p = np.array([0.05, 0.40, 0.10, 0.25, 0.15, 0.05])\ndef top_k(p, k):\n    q = np.zeros_like(p)\n    idx = ...\n    q[idx] = p[idx]\n    return ...\nresultado = top_k(p, 3)",
       "p = np.array([0.05, 0.40, 0.10, 0.25, 0.15, 0.05])\ndef top_k(p, k):\n    q = np.zeros_like(p)\n    idx = np.argsort(p)[::-1][:k]\n    q[idx] = p[idx]\n    return q / q.sum()\nresultado = top_k(p, 3)",
       'np.argsort(p)[::-1][:k] da los índices de las k más altas.', orden=True),
    Ej('<p>Implementa el filtro <b>top-p</b> (núcleo) con ' + f('p=0,8') + '. Ojo con el borde: incluye el token que hace que la suma llegue o pase de ' + f('p') + '.</p>',
       "p = np.array([0.05, 0.40, 0.10, 0.25, 0.15, 0.05])\ndef top_p(p, umbral):\n    orden = np.argsort(p)[::-1]\n    acum = np.cumsum(p[orden])\n    n = ...   # cuántos tokens quedan\n    q = np.zeros_like(p)\n    q[orden[:n]] = p[orden[:n]]\n    return q / q.sum()\nresultado = top_p(p, 0.8)",
       "p = np.array([0.05, 0.40, 0.10, 0.25, 0.15, 0.05])\ndef top_p(p, umbral):\n    orden = np.argsort(p)[::-1]\n    acum = np.cumsum(p[orden])\n    n = int(np.searchsorted(acum, umbral - 1e-12) + 1)   # cuántos tokens quedan\n    q = np.zeros_like(p)\n    q[orden[:n]] = p[orden[:n]]\n    return q / q.sum()\nresultado = top_p(p, 0.8)",
       'El primer índice en que la suma acumulada llega a 0,8, más uno. np.searchsorted lo encuentra; resta un épsilon por los errores de redondeo.', orden=True),
    Ej('<p>Calcula la entropía (en nats) de ' + c('softmax(z, T)') + ' para ' + f('T') + ' = 0,1, 0,5, 1, 2 y 10 y guarda la lista. Debería crecer y acercarse a ' + f(r'\ln 4') + '.</p>',
       SOFT + "z = [3.0, 2.0, 1.0, 0.0]\ndef entropia(p):\n    ...\nresultado = [entropia(softmax(z, T)) for T in [0.1, 0.5, 1, 2, 10]]",
       SOFT + "z = [3.0, 2.0, 1.0, 0.0]\ndef entropia(p):\n    p = p[p > 0]\n    return -np.sum(p * np.log(p))\nresultado = [entropia(softmax(z, T)) for T in [0.1, 0.5, 1, 2, 10]]",
       'H = −Σ p log p; filtra los ceros para evitar 0·log 0.', orden=True),
    propuestos([
        ('Demuestra que la temperatura no cambia el <b>orden</b> de los tokens: si ' + f(r'z_i > z_j') + ', entonces ' + f(r'p_i(T) > p_j(T)') + ' para todo ' + f('T>0') + '. ¿Qué implica para la decodificación codiciosa?',
         f(r'p_i/p_j = e^{(z_i-z_j)/T} > 1') + '. La codiciosa elige siempre el mismo token sin importar ' + f('T') + ': la temperatura solo afecta cuando se muestrea.'),
        ('Para ' + f(r'p = (0{,}5;\ 0{,}3;\ 0{,}1;\ 0{,}1)') + ', calcula a mano el resultado de top-k con ' + f('k=2') + ' y de top-p con ' + f('p=0{,}85') + '.',
         'Top-2: ' + f(r'(0{,}625;\ 0{,}375;\ 0;\ 0)') + '. Top-p: la suma acumulada es 0,5; 0,8; 0,9: quedan 3 tokens, ' + f(r'(0{,}5;0{,}3;0{,}1)/0{,}9 \approx (0{,}556;\ 0{,}333;\ 0{,}111;\ 0)') + '.'),
        ('Explica por qué la búsqueda en haz con haz muy grande tiende a preferir respuestas cortas, y cómo se corrige.',
         'Cada token multiplica por una probabilidad menor que 1, así que las secuencias largas tienen probabilidad total menor. Se corrige normalizando por el largo (promedio de log-probabilidades, a veces con exponente).'),
    ]),
    check([
        ('¿Qué hace top-p cuando el modelo está muy seguro?', 'Deja muy pocos tokens (a veces uno): el núcleo es chico.'),
        ('¿Temperatura 2 hace al modelo más o menos aleatorio?', 'Más: aplana la distribución y sube la entropía.'),
        ('¿Por qué no se usa siempre la búsqueda en haz para chatear?', 'Porque produce texto genérico y repetitivo; el muestreo con cortes da respuestas más naturales.'),
    ]),
])

# ============================================================ 8. RAG y evaluación
DOCS = """docs = [
    'La beca se entrega a quienes obtienen 700 puntos o más en la prueba.',
    'El despacho a regiones demora entre 3 y 5 días hábiles.',
    'Los productos de electrónica tienen garantía de 6 meses.',
    'Para devolver un producto tienes 10 días desde que lo recibes.',
    'El despacho en la Región Metropolitana demora 1 a 2 días hábiles.',
    'La garantía no cubre daños por mal uso del producto.',
]
"""
l8 = Lec('rag', 'RAG: buscar antes de responder, y cómo evaluarlo', 'Recuperación, métricas de ranking, evaluación de respuestas y alucinaciones', 'Avanzado', [
    ideas('Un LLM solo sabe lo que vio al entrenar, hasta una fecha. <b>RAG</b> (generación aumentada con recuperación) busca documentos relevantes y se los pasa en el contexto.',
          'Un sistema RAG tiene dos partes que se evalúan por separado: el <b>buscador</b> (¿trajo los documentos correctos?) y el <b>generador</b> (¿respondió bien con ellos?).',
          'Sin evaluación sistemática, un RAG "parece funcionar" en los cinco ejemplos que probaste.'),
    receta('Cómo se arma un RAG', ['Partir los documentos en fragmentos (de unos cientos de tokens, con algo de traslape).',
        'Convertir cada fragmento en un vector (embeddings o TF-IDF) y guardarlo en un índice.',
        'Con la pregunta, buscar los ' + f('k') + ' fragmentos más similares.',
        'Armar el prompt: instrucciones + fragmentos + pregunta, pidiendo que responda <b>solo</b> con esa información y cite la fuente.',
        'Evaluar con un conjunto de preguntas cuyas respuestas y documentos correctos conoces.'])
    + '<h3>Métricas del buscador</h3><p>Para una pregunta con conjunto de documentos relevantes ' + f('R') + ' y ranking devuelto ' + f(r'd_1,d_2,\dots') + ':</p>'
    + formula('Recall@k, precisión@k y MRR', r'\mathrm{Recall@}k = \frac{|R\cap\{d_1..d_k\}|}{|R|},\quad \mathrm{P@}k = \frac{|R\cap\{d_1..d_k\}|}{k},\quad \mathrm{MRR} = \frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\text{rango}_q}',
              f(r'\text{rango}_q') + ' es la posición del primer documento relevante (si no aparece, aporta 0).')
    + formula('nDCG@k (relevancia graduada)', r'\mathrm{DCG@}k = \sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)},\qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}',
              'IDCG es el DCG del ranking ideal: nDCG vale 1 si ordenaste perfecto.')
    + '<p>En RAG suele importar más el <b>recall@k</b>: si el documento correcto no está entre los ' + f('k') + ' que pasas al modelo, el generador no puede responder bien.</p>'
    '<h3>Métricas de la respuesta</h3><ul><li><b>Coincidencia exacta</b> (tras normalizar mayúsculas, puntuación y espacios): estricta.</li>'
    '<li><b>F1 de tokens</b>: precisión y recall de las palabras de la respuesta respecto de la de referencia.</li>'
    '<li><b>Fidelidad</b>: ¿cada afirmación está respaldada por los documentos recuperados? Una respuesta correcta pero sin respaldo también es un problema.</li>'
    '<li><b>LLM como juez</b>: útil a escala, pero sesgado (prefiere respuestas largas, o las suyas). Se calibra contra evaluaciones humanas.</li></ul>'
    + formula('F1 de tokens', r'P = \frac{|\hat y\cap y|}{|\hat y|},\quad R = \frac{|\hat y\cap y|}{|y|},\quad F_1 = \frac{2PR}{P+R}', 'Las intersecciones cuentan repeticiones (como multiconjuntos).')
    + ojo('<b>Contaminación:</b> si las preguntas de evaluación (o sus respuestas) estaban en los datos de entrenamiento, el puntaje mide memoria, no capacidad. '
          'Es la versión LLM de "probar con datos de entrenamiento".')
    + ojo('<b>Alucinación:</b> un LLM genera texto plausible, no necesariamente verdadero. RAG la reduce pero no la elimina: el modelo puede ignorar el documento o mezclarlo con lo que "recuerda".'),
    Ej('<p>Escribe ' + c('recall_at_k(ranking, relevantes, k)') + ' y guarda el recall@3 promedio de las tres preguntas.</p>',
       """rankings = [[4, 1, 0, 2], [2, 5, 3, 1], [0, 3, 5, 4]]
relevantes = [{1, 4}, {5, 3}, {2}]
def recall_at_k(ranking, rel, k):
    ...
resultado = np.mean([recall_at_k(r, rel, 3) for r, rel in zip(rankings, relevantes)])""",
       """rankings = [[4, 1, 0, 2], [2, 5, 3, 1], [0, 3, 5, 4]]
relevantes = [{1, 4}, {5, 3}, {2}]
def recall_at_k(ranking, rel, k):
    return len(set(ranking[:k]) & rel) / len(rel)
resultado = np.mean([recall_at_k(r, rel, 3) for r, rel in zip(rankings, relevantes)])""",
       'len(set(ranking[:k]) & rel) / len(rel)'),
    Ej('<p>Ahora el <b>MRR</b> de esos mismos rankings: el promedio de ' + f(r'1/\text{rango}') + ' del primer relevante (0 si no aparece).</p>',
       """rankings = [[4, 1, 0, 2], [2, 5, 3, 1], [0, 3, 5, 4]]
relevantes = [{1, 4}, {5, 3}, {2}]
def rr(ranking, rel):
    ...
resultado = np.mean([rr(r, rel) for r, rel in zip(rankings, relevantes)])""",
       """rankings = [[4, 1, 0, 2], [2, 5, 3, 1], [0, 3, 5, 4]]
relevantes = [{1, 4}, {5, 3}, {2}]
def rr(ranking, rel):
    for i, d in enumerate(ranking, start=1):
        if d in rel:
            return 1 / i
    return 0.0
resultado = np.mean([rr(r, rel) for r, rel in zip(rankings, relevantes)])""",
       'Recorre con enumerate(ranking, start=1) y devuelve 1/i en el primer relevante.'),
    Ej('<p>Un buscador mínimo: vectoriza los documentos con TF-IDF, vectoriza la pregunta con el <b>mismo</b> vectorizador y devuelve los índices de los 2 documentos con mayor similitud coseno, en orden.</p>',
       DOCS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
vec = TfidfVectorizer()
D = vec.fit_transform(docs)
pregunta = '¿Cuántos días demora el despacho a Valparaíso, que es región?'
q = ...
sims = ...
resultado = ...""",
       DOCS + """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
vec = TfidfVectorizer()
D = vec.fit_transform(docs)
pregunta = '¿Cuántos días demora el despacho a Valparaíso, que es región?'
q = vec.transform([pregunta])
sims = cosine_similarity(q, D)[0]
resultado = list(np.argsort(sims)[::-1][:2])""",
       'vec.transform([pregunta]) (no fit_transform); cosine_similarity(q, D)[0]; argsort al revés.', orden=True, pkgs='scikit-learn'),
    '<p>Mira el orden: sale <b>primero</b> el documento de la Región Metropolitana (el equivocado) y segundo el de regiones. TF-IDF compara palabras exactas: '
    '"región" coincide con "Región Metropolitana", y "regiones" cuenta como otra palabra. Con ' + f('k=1') + ' el generador respondería mal; con ' + f('k=2') + ' tiene el dato, pero debe '
    'distinguir cuál aplica. Por eso se usa ' + f('k>1') + ', se normalizan las palabras (raíces o lemas) o se usan embeddings, y el prompt pide citar de dónde sale cada dato.</p>',
    Ej('<p>Implementa el <b>F1 de tokens</b> entre una respuesta y la referencia (minúsculas, palabras con ' + c(r"re.findall(r'\w+', ...)") + ', contando repeticiones) y guarda la lista de F1 para las tres respuestas.</p>',
       """import re
from collections import Counter
ref = 'entre 3 y 5 días hábiles'
respuestas = ['demora entre 3 y 5 días hábiles', '1 a 2 días hábiles', 'entre 3 y 5 días']
def f1(pred, ref):
    p, r = Counter(re.findall(r'\\w+', pred.lower())), Counter(re.findall(r'\\w+', ref.lower()))
    comunes = ...
    if comunes == 0:
        return 0.0
    ...
resultado = [f1(x, ref) for x in respuestas]""",
       """import re
from collections import Counter
ref = 'entre 3 y 5 días hábiles'
respuestas = ['demora entre 3 y 5 días hábiles', '1 a 2 días hábiles', 'entre 3 y 5 días']
def f1(pred, ref):
    p, r = Counter(re.findall(r'\\w+', pred.lower())), Counter(re.findall(r'\\w+', ref.lower()))
    comunes = sum((p & r).values())
    if comunes == 0:
        return 0.0
    prec, rec = comunes / sum(p.values()), comunes / sum(r.values())
    return 2 * prec * rec / (prec + rec)
resultado = [f1(x, ref) for x in respuestas]""",
       '(p & r) es la intersección de multiconjuntos de Counter; suma sus valores.', orden=True),
    propuestos([
        ('Un ranking devuelve documentos con relevancias (3, 0, 2, 1) en las posiciones 1 a 4. Calcula DCG@4, el IDCG@4 y nDCG@4.',
         'DCG = ' + f(r'\frac{7}{1}+\frac{0}{1{,}585}+\frac{3}{2}+\frac{1}{2{,}322}\approx 8{,}93') + '. Ideal (3,2,1,0): ' + f(r'7+\frac{3}{1{,}585}+\frac{1}{2}+0\approx 9{,}39') + '. nDCG ' + f(r'\approx 0{,}951') + '.'),
        ('¿Por qué en RAG se prefiere maximizar recall@k antes que precisión@k? ¿Qué costo tiene subir mucho ' + f('k') + '?',
         'Porque un documento correcto ausente no se puede recuperar después, mientras que el generador puede ignorar documentos irrelevantes. Subir ' + f('k') + ' gasta contexto (tokens, costo) y agrega ruido que puede confundir al modelo.'),
        ('Diseña una evaluación de un asistente RAG para las preguntas frecuentes de una tienda: qué datos necesitas, qué métricas, cómo separas desarrollo y prueba y cómo evitas la contaminación.',
         'Un conjunto de preguntas reales con respuesta y documento fuente marcados por personas; separar preguntas de desarrollo (para ajustar fragmentos, k y el prompt) y de prueba (una vez); '
         'medir recall@k y MRR del buscador, F1 o coincidencia y fidelidad de la respuesta; preguntas escritas después de la fecha de corte del modelo o sobre documentos privados para evitar contaminación; revisar a mano una muestra de errores.'),
    ]),
    check([
        ('Si recall@5 es 0,6, ¿qué cota tiene el acierto del sistema completo (suponiendo que sin el documento no puede responder)?', 'Como máximo 60 %: en el 40 % de las preguntas el documento correcto no llegó al modelo.'),
        ('¿Por qué al buscar se usa transform y no fit_transform en la pregunta?', 'Porque el vocabulario y los pesos IDF se aprendieron de los documentos; reajustarlos con la pregunta cambiaría el espacio y las similitudes no serían comparables.'),
        ('¿Qué mide la fidelidad que no mide la exactitud?', 'Si la respuesta está respaldada por los documentos recuperados, aunque coincida con la referencia por casualidad o por memoria.'),
    ]),
])

# ============================================================ 9. Ajuste fino y alineamiento
l9 = Lec('alinear', 'Ajuste fino y alineamiento: SFT, LoRA, RLHF y DPO', 'De un modelo que completa texto a un asistente, con sus derivaciones', 'Avanzado', [
    ideas('Un modelo preentrenado completa texto; para que siga instrucciones se le hace <b>ajuste supervisado</b> (SFT) con ejemplos de conversaciones.',
          'Para que prefiera las respuestas que las personas prefieren, se aprende de <b>comparaciones</b>: RLHF con un modelo de recompensa, o DPO directamente.',
          'LoRA ajusta solo una corrección de rango bajo de cada matriz: entrena una fracción mínima de los parámetros.'),
    '<h3>SFT</h3><p>Es el mismo objetivo del preentrenamiento (entropía cruzada del siguiente token), pero sobre pares (instrucción, respuesta) y '
    'calculando la pérdida <b>solo en los tokens de la respuesta</b>: no queremos que el modelo aprenda a escribir preguntas.</p>'
    '<h3>LoRA: ajustar con pocos parámetros</h3><p>En vez de actualizar ' + f(r'W\in\mathbb R^{d\times k}') + ', se congela y se aprende una corrección de rango ' + f(r'r\ll\min(d,k)') + ':</p>'
    + formula('LoRA', r"W' = W + \frac{\alpha}{r}\,BA,\qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k}",
              'Parámetros entrenables: ' + f('r(d+k)') + ' en vez de ' + f('dk') + '. ' + f('B') + ' parte en cero para que al inicio ' + f(r"W'=W") + '.')
    + '<p>La hipótesis es que la adaptación a una tarea vive en un subespacio de dimensión baja. Al terminar, ' + f('BA') + ' se suma a ' + f('W') + ' y no hay costo extra al usar el modelo.</p>'
    '<h3>Aprender de preferencias</h3><p>Se muestran dos respuestas ' + f(r'y_w') + ' (preferida) e ' + f(r'y_l') + ' (rechazada) a una persona. El modelo de <b>Bradley–Terry</b> supone '
    'que la preferencia depende de una recompensa latente ' + f('r(x,y)') + ':</p>'
    + formula('Bradley–Terry y pérdida del modelo de recompensa', r'P(y_w\succ y_l\mid x) = \sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad \mathcal L_R = -\log\sigma\big(r(x,y_w)-r(x,y_l)\big)')
    + '<p><b>RLHF</b> luego ajusta la política ' + f(r'\pi_\theta') + ' para maximizar la recompensa sin alejarse demasiado del modelo de referencia (el SFT), con un castigo KL:</p>'
    + F(r'\max_{\pi}\ \mathbb E_{y\sim\pi(\cdot\mid x)}\big[r(x,y)\big] - \beta\,D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\Vert\,\pi_{\mathrm{ref}}(\cdot\mid x)\big).')
    + '<p>El castigo KL evita el <b>hackeo de la recompensa</b>: sin él, el modelo encuentra respuestas raras que engañan al modelo de recompensa.</p>'
    + deriv('Derivación: la política óptima tiene forma cerrada', '<p>Para un ' + f('x') + ' fijo, el objetivo es ' + f(r'\sum_y \pi(y)\,r(y) - \beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}') + ' con ' + f(r'\sum_y\pi(y)=1') + '. '
        'Con un multiplicador ' + f(r'\lambda') + ' y derivando respecto de ' + f(r'\pi(y)') + ':</p>'
        + F(r'r(y) - \beta\Big(\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)} + 1\Big) - \lambda = 0 \;\Rightarrow\; \pi^*(y) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y)\,\exp\!\Big(\frac{r(y)}{\beta}\Big),')
        + '<p>con ' + f('Z(x)') + ' la constante que hace sumar 1. Despejando la recompensa: ' + f(r'r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta\log Z(x)') + '. '
          'Al reemplazar esto en Bradley–Terry, el término ' + f(r'\beta\log Z(x)') + ' se cancela en la diferencia ' + f(r'r(x,y_w)-r(x,y_l)') + ', y queda una pérdida que depende solo de la política: eso es DPO.</p>')
    + formula('DPO (optimización directa de preferencias)', r'\mathcal L_{\mathrm{DPO}} = -\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\Big]\Big)',
              'No necesita modelo de recompensa ni aprendizaje reforzado: es una clasificación sobre pares, con las log-probabilidades del modelo.')
    + ojo('Alinear con preferencias optimiza lo que los evaluadores <b>prefieren</b>, que no siempre es lo verdadero: respuestas seguras de sí mismas, largas o halagadoras pueden ganar comparaciones. '
          'Por eso se combinan preferencias con evaluaciones de veracidad y seguridad.'),
    Ej('<p>Parámetros entrenables de LoRA. Un modelo tiene 32 capas y en cada una aplica LoRA a las 4 matrices de atención de ' + f(r'4.096\times4.096') + ' con ' + f('r=8') + '. '
       'Guarda ' + c('[parámetros LoRA, parámetros de esas matrices completas, porcentaje]') + '.</p>',
       "capas, matrices, d, k, r = 32, 4, 4096, 4096, 8\nlora = ...\ncompleto = ...\nresultado = [lora, completo, 100 * lora / completo]",
       "capas, matrices, d, k, r = 32, 4, 4096, 4096, 8\nlora = capas * matrices * r * (d + k)\ncompleto = capas * matrices * d * k\nresultado = [lora, completo, 100 * lora / completo]",
       'Por matriz: r(d + k) con LoRA y d·k completa.', orden=True),
    Ej('<p>Pérdida promedio de Bradley–Terry para un modelo de recompensa en cuatro pares (recompensas de la preferida y de la rechazada). '
       'Usa la forma estable ' + c('np.logaddexp(0, -m)') + ', que es ' + f(r'-\log\sigma(m)') + '.</p>',
       "r_w = np.array([2.0, 0.5, 1.0, -0.5])\nr_l = np.array([1.0, 1.0, -1.0, -0.4])\nresultado = ...",
       "r_w = np.array([2.0, 0.5, 1.0, -0.5])\nr_l = np.array([1.0, 1.0, -1.0, -0.4])\nresultado = np.mean(np.logaddexp(0, -(r_w - r_l)))",
       'm = r_w − r_l; −log σ(m) = log(1 + e^{−m}) = np.logaddexp(0, −m).'),
    Ej('<p>Pérdida <b>DPO</b> con ' + f(r'\beta = 0{,}1') + ' para tres pares, dadas las log-probabilidades (de la respuesta completa) del modelo y del de referencia. Guarda la pérdida promedio.</p>',
       """beta = 0.1
lp_w, lp_l = np.array([-12.0, -30.0, -8.0]), np.array([-15.0, -28.0, -20.0])          # modelo
ref_w, ref_l = np.array([-13.0, -29.0, -9.0]), np.array([-14.0, -29.0, -18.0])         # referencia
margen = ...
resultado = ...""",
       """beta = 0.1
lp_w, lp_l = np.array([-12.0, -30.0, -8.0]), np.array([-15.0, -28.0, -20.0])          # modelo
ref_w, ref_l = np.array([-13.0, -29.0, -9.0]), np.array([-14.0, -29.0, -18.0])         # referencia
margen = beta * ((lp_w - ref_w) - (lp_l - ref_l))
resultado = np.mean(np.logaddexp(0, -margen))""",
       'margen = β·[(lp_w − ref_w) − (lp_l − ref_l)] y la pérdida es −log σ(margen).'),
    Ej('<p>La política óptima de RLHF para un prompt con 4 respuestas posibles: ' + f(r'\pi^*\propto\pi_{\mathrm{ref}}\,e^{r/\beta}') + '. '
       'Guarda la lista de distribuciones para ' + f(r'\beta') + ' = 0,1, 1 y 10 y fíjate cómo ' + f(r'\beta') + ' grande la mantiene cerca de la referencia.</p>',
       "pi_ref = np.array([0.4, 0.3, 0.2, 0.1])\nr = np.array([0.0, 1.0, 2.0, 0.5])\ndef optima(beta):\n    ...\nresultado = [list(optima(b)) for b in [0.1, 1, 10]]",
       "pi_ref = np.array([0.4, 0.3, 0.2, 0.1])\nr = np.array([0.0, 1.0, 2.0, 0.5])\ndef optima(beta):\n    w = pi_ref * np.exp(r / beta)\n    return w / w.sum()\nresultado = [list(optima(b)) for b in [0.1, 1, 10]]",
       'w = pi_ref · exp(r/β), y normaliza dividiendo por la suma.', orden=True),
    propuestos([
        ('Muestra que la pérdida de Bradley–Terry no cambia si sumas la misma constante a todas las recompensas. ¿Qué implica sobre la "escala" de un modelo de recompensa?',
         'Solo depende de ' + f(r'r(y_w)-r(y_l)') + ', que no cambia al sumar una constante. La recompensa está definida salvo una traslación: su valor absoluto no significa nada, solo las diferencias.'),
        ('Calcula el gradiente de ' + f(r'\mathcal L_{\mathrm{DPO}}') + ' respecto de ' + f(r'\log\pi_\theta(y_w\mid x)') + ' y respecto de ' + f(r'\log\pi_\theta(y_l\mid x)') + '. Interpreta los signos y el factor común.',
         'Con ' + f(r'm') + ' el margen, ' + f(r'\partial\mathcal L/\partial m = -(1-\sigma(m)) = -\sigma(-m)') + '. Como ' + f(r'\partial m/\partial\log\pi(y_w) = \beta') + ' y ' + f(r'\partial m/\partial\log\pi(y_l) = -\beta') + ': '
         + f(r'-\beta\sigma(-m)') + ' y ' + f(r'+\beta\sigma(-m)') + '. El descenso sube la probabilidad de la preferida y baja la de la rechazada, con más fuerza cuando el modelo los ordena mal (' + f(r'\sigma(-m)') + ' grande).'),
        ('Con la fórmula de ' + f(r'\pi^*') + ', ¿qué pasa si ' + f(r'\beta\to 0') + '? ¿Y si ' + f(r'\beta\to\infty') + '? Relaciónalo con la temperatura de la lección de decodificación.',
         'Si ' + f(r'\beta\to0') + ', ' + f(r'\pi^*') + ' pone toda la masa en la respuesta de mayor recompensa (entre las que ' + f(r'\pi_{\mathrm{ref}}') + ' no descarta). Si ' + f(r'\beta\to\infty') + ', ' + f(r'\pi^*\to\pi_{\mathrm{ref}}') + '. '
         'Es un softmax con temperatura ' + f(r'\beta') + ' sobre ' + f(r'r + \beta\log\pi_{\mathrm{ref}}') + '.'),
    ]),
    check([
        ('¿Por qué en SFT no se calcula la pérdida sobre los tokens de la instrucción?', 'Porque el objetivo es aprender a responder, no a imitar preguntas; además la instrucción no es "la respuesta correcta" de nada.'),
        ('¿Para qué sirve el término KL en RLHF?', 'Para que la política no se aleje del modelo de referencia y no explote los errores del modelo de recompensa.'),
        ('¿Por qué B empieza en cero en LoRA?', 'Para que al inicio la corrección BA sea cero y el modelo arranque exactamente igual al preentrenado.'),
    ]),
])

# ============================================================ Problemas tipo control
lc = Lec('controles', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones, con el estilo de una evaluación. Intenta resolverlos con lápiz y papel antes de abrir la pauta.</p>',
    control('Problema 1: un modelo de bigramas a mano',
        '<p>Un corpus tiene tres oraciones: ' + c('<s> me gustó </s>') + ', ' + c('<s> me encantó </s>') + ' y ' + c('<s> no me gustó </s>') + '.</p>'
        '<ol type="a"><li>Estima con máxima verosimilitud ' + f(r'P(\text{me}\mid\text{<s>})') + ', ' + f(r'P(\text{gustó}\mid\text{me})') + ' y ' + f(r'P(\text{</s>}\mid\text{gustó})') + '.</li>'
        '<li>Calcula la probabilidad y la perplejidad (por transición, base ' + f('e') + ') de la oración ' + c('<s> me gustó </s>') + '.</li>'
        '<li>¿Qué probabilidad le asigna el MLE a ' + c('<s> no gustó </s>') + '? Con Laplace (' + f(r'\alpha=1') + ', vocabulario de 6 símbolos: me, gustó, encantó, no, &lt;/s&gt; y &lt;s&gt;), calcula ' + f(r'P(\text{gustó}\mid\text{no})') + '.</li></ol>',
        '<ol type="a"><li>' + f(r'c(\text{<s>})=3') + ' y ' + f(r'c(\text{<s> me})=2') + ': ' + f(r'2/3') + '. ' + f(r'c(\text{me})=3') + ' y ' + f(r'c(\text{me gustó})=2') + ': ' + f(r'2/3') + '. ' + f(r'c(\text{gustó})=2') + ' y ambas van seguidas de &lt;/s&gt;: 1.</li>'
        '<li>' + f(r'P = \tfrac23\cdot\tfrac23\cdot 1 = \tfrac49') + '. Con 3 transiciones, ' + f(r'H = -\tfrac13\ln\tfrac49 \approx 0{,}270') + ' y ' + f(r'\mathrm{PP} = (4/9)^{-1/3}\approx 1{,}31') + '.</li>'
        '<li>' + f(r'c(\text{no gustó}) = 0') + ', así que la oración tiene probabilidad 0. Con Laplace: ' + f(r'c(\text{no})=1') + ', ' + f(r'P(\text{gustó}\mid\text{no}) = \frac{0+1}{1+6} = \frac17') + '.</li></ol>'),
    control('Problema 2: diseñar y presupuestar un modelo',
        '<p>Tienes ' + f(r'10^{22}') + ' FLOP de presupuesto y GPU de ' + f(r'4\cdot10^{14}') + ' FLOP/s pico al 40 % de MFU.</p>'
        '<ol type="a"><li>Con la regla de Chinchilla, ¿qué tamaño ' + f('N') + ' y cuántos tokens ' + f('D') + ' corresponden?</li>'
        '<li>Si ' + f(r'd = 128\,L') + ' (proporción típica) y se ignoran los embeddings, ¿qué ' + f('L') + ' y ' + f('d') + ' dan ese ' + f('N') + ' con ' + f(r'12Ld^2') + '?</li>'
        '<li>¿Cuántas horas de GPU toma? ¿Cuántos días con 64 GPU?</li>'
        '<li>¿Cuánta memoria de estado de entrenamiento necesita con Adam en precisión mixta? ¿Cabe en una GPU de 80 GB?</li></ol>',
        '<ol type="a"><li>' + f(r'N^*=\sqrt{10^{22}/120}\approx 9{,}1\cdot10^9') + ' y ' + f(r'D^*\approx 1{,}8\cdot10^{11}') + ' tokens.</li>'
        '<li>' + f(r'12L(128L)^2 = 196608\,L^3 = 9{,}1\cdot10^9 \Rightarrow L\approx 36') + ' y ' + f(r'd\approx 4.600') + ' (en la práctica, 36 capas y ' + f('d=4.608') + ', múltiplo de 128).</li>'
        '<li>' + f(r'10^{22}/(4\cdot10^{14}\cdot0{,}4\cdot3600)\approx 17.400') + ' horas de GPU; con 64 GPU, ' + f(r'17400/64/24\approx 11') + ' días.</li>'
        '<li>' + f(r'16\cdot9{,}1\cdot10^9\approx 146') + ' GB: no cabe; hay que repartir el estado del optimizador entre GPU (por ejemplo con ZeRO o FSDP).</li></ol>'),
    control('Problema 3: decodificación y alineamiento',
        '<p>Para un prompt, el modelo de referencia asigna ' + f(r'\pi_{\mathrm{ref}} = (0{,}5;\ 0{,}3;\ 0{,}2)') + ' a tres respuestas, y un modelo de recompensa les da ' + f(r'r=(0;\ 1;\ 3)') + '.</p>'
        '<ol type="a"><li>Calcula la política óptima de RLHF con ' + f(r'\beta=1') + '.</li>'
        '<li>Con esa política, ¿qué respuestas sobreviven a un filtro top-p con ' + f('p=0{,}9') + '?</li>'
        '<li>Un evaluador prefiere la respuesta 2 sobre la 3. ¿Cuál es la pérdida de Bradley–Terry del modelo de recompensa en ese par? ¿Qué le pasa a la recompensa de la respuesta 3 tras un paso de gradiente?</li></ol>',
        '<ol type="a"><li>Pesos ' + f(r'0{,}5e^0=0{,}5') + ', ' + f(r'0{,}3e^1\approx0{,}815') + ', ' + f(r'0{,}2e^3\approx4{,}017') + '; suma 5,332: ' + f(r'\pi^*\approx(0{,}094;\ 0{,}153;\ 0{,}753)') + '.</li>'
        '<li>Ordenadas: 0,753; 0,153 (acumulado 0,906 ≥ 0,9): quedan las respuestas 3 y 2, renormalizadas a ' + f(r'(0{,}831;\ 0{,}169)') + '.</li>'
        '<li>' + f(r'-\log\sigma(r_2-r_3) = -\log\sigma(-2) = \log(1+e^{2})\approx 2{,}13') + '. El gradiente respecto de ' + f('r_3') + ' es ' + f(r'\sigma(r_3-r_2)\approx0{,}88>0') + ', así que el descenso <b>baja</b> la recompensa de la 3 (y sube la de la 2).</li></ol>'),
])

# ============================================================ Laboratorio: un mini RAG evaluado
from sitio import pasos_lab, intro_lab

BASE_RAG = """import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
docs = [   # base de conocimiento de una tienda en línea ficticia: un documento por tema
 'Despacho en la Región Metropolitana. Los pedidos a comunas de Santiago llegan en 1 a 2 días hábiles. El despacho es gratis en compras sobre 30.000 pesos; bajo ese monto cuesta 2.990 pesos.',
 'Despacho a regiones. Enviamos a todas las regiones del país con un operador logístico. La entrega demora entre 3 y 5 días hábiles y el costo depende del peso del paquete.',
 'Zonas extremas. Los envíos a Arica, Aysén y Magallanes tardan de 6 a 10 días hábiles. Algunos productos voluminosos no se pueden enviar a esas zonas.',
 'Retiro en tienda. Puedes elegir retirar tu compra sin costo en nuestra tienda de Peñalolén. Te avisamos por correo cuando el pedido está listo y lo guardamos por 15 días.',
 'Cambios y devoluciones. Tienes 30 días desde que recibes el producto para devolverlo o cambiarlo. Debe venir sin uso, con su caja y la boleta. El reembolso se hace al mismo medio de pago en un plazo de 10 días hábiles.',
 'Garantía de productos electrónicos. Los equipos electrónicos tienen 12 meses de garantía por fallas de fábrica. Para hacerla válida, completa el formulario de soporte con el número de pedido y una foto de la falla.',
 'Medios de pago. Aceptamos tarjetas de crédito y débito, transferencia bancaria y vale vista. Las transferencias se confirman en hasta 24 horas y el pedido se prepara después de la confirmación.',
 'Pago en cuotas. Con tarjeta de crédito puedes pagar hasta en 6 cuotas sin interés en compras sobre 50.000 pesos. Sobre ese tope, las cuotas adicionales tienen el interés que fije tu banco.',
 'Boleta y factura. Emitimos boleta electrónica en todas las compras. Si necesitas factura, ingresa el RUT y la razón social de la empresa antes de pagar; no se puede cambiar después.',
 'Seguimiento del pedido. Al despachar te enviamos un código de seguimiento por correo. Con ese código puedes ver en qué etapa va tu paquete en la página del operador.',
 'Cancelar un pedido. Puedes anular tu compra sin costo mientras el pedido no haya sido despachado, desde la sección Mis compras. Si ya salió, debes esperar a recibirlo y pedir una devolución.',
 'Productos agotados y preventa. Cuando un producto está agotado puedes dejar tu correo para que te avisemos al reponerlo. Los productos en preventa indican la fecha estimada de envío en su ficha.',
 'Cupones de descuento. Los cupones se ingresan en el carrito antes de pagar. Solo se puede usar un cupón por compra y no se acumulan con otras ofertas.',
 'Programa de puntos. Cada 1.000 pesos de compra suman 10 puntos. Los puntos se canjean por descuentos en compras futuras y vencen a los 12 meses.',
 'Atención al cliente. Respondemos consultas por chat y por correo de lunes a viernes, de 9 a 18 horas. Los mensajes recibidos el fin de semana se contestan el lunes.',
 'Privacidad de tus datos. Usamos tus datos solo para procesar compras y enviarte información si lo autorizas. Puedes pedir que borremos tu cuenta escribiendo a atención al cliente.',
]
# preguntas con el documento que las responde: validación (para decidir) y prueba (una sola vez, al final)
val = [('¿En cuántos días llega un pedido a Concepción?', 1), ('¿Cuánto cuesta el envío dentro de Santiago?', 0),
       ('¿Puedo devolver unos audífonos que no me gustaron?', 4), ('¿Cuánto tiempo de garantía tiene un monitor?', 5),
       ('¿Se puede pagar con transferencia?', 6), ('¿Cuántas cuotas sin interés puedo pagar?', 7),
       ('Necesito factura para mi empresa', 8), ('¿Cómo sé dónde está mi paquete?', 9),
       ('Me equivoqué de producto, ¿puedo anular la compra?', 10), ('¿Me avisan cuando vuelva a haber stock?', 11),
       ('¿Puedo usar dos cupones juntos?', 12), ('¿Hasta qué hora atienden en el chat?', 14)]
prueba = [('¿Cuánto demora el despacho a Punta Arenas en Magallanes?', 2), ('¿Puedo retirar mi pedido en persona?', 3),
          ('¿En cuánto tiempo me devuelven la plata de una devolución?', 4), ('Mi teclado dejó de funcionar, ¿cómo hago válida la garantía?', 5),
          ('¿Cuándo vencen los puntos?', 13), ('¿Cómo borro mi cuenta?', 15), ('¿Despachan a regiones?', 1),
          ('¿Desde qué monto el despacho es gratis?', 0), ('¿Puedo cambiar los datos de la factura después de pagar?', 8),
          ('¿Atienden los sábados?', 14), ('¿Cuándo se envían los productos en preventa?', 11), ('¿Puedo cancelar si el pedido ya fue despachado?', 10)]
# preguntas que la base NO responde: el sistema debería abstenerse
fuera_val = ['¿Venden bicicletas eléctricas?', '¿Cuál es la capital de Australia?', '¿Tienen trabajo disponible para estudiantes?', '¿Qué opinan del último partido de la selección?']
fuera_prueba = ['¿Arriendan herramientas?', '¿Cuál es la receta del pebre?', '¿Hacen clases de yoga?', '¿Quién ganó el mundial de 2014?']
"""

lab_rag = Lec('lab-rag', 'Laboratorio: un mini sistema RAG evaluado como corresponde', 'Fragmentar, indexar, buscar, medir recall@k y MRR, comparar configuraciones, abstenerse y evaluar una vez en prueba',
              'Avanzado', [
    intro_lab('La tienda quiere un asistente que responda las preguntas de sus clientes con su base de políticas (despachos, devoluciones, pagos). Antes de conectar un LLM, hay que construir y '
              '<b>medir</b> el buscador: si no trae el documento correcto, ningún modelo de lenguaje va a responder bien. Y el sistema tiene que saber decir "no sé" cuando la pregunta no está en la base.',
              'fragmentación con traslape, TF-IDF de palabras y de caracteres, agregación de fragmentos a documentos, recall@k y MRR, selección de configuración en validación, umbral de abstención y una evaluación final única.',
              'La <a href="#rag">lección de RAG</a> trae las métricas. Aquí las usas como en un proyecto: las preguntas de <b>validación</b> sirven para decidir (configuración y umbral) y las de <b>prueba</b> se usan una sola vez. '
              'Con 12 preguntas por conjunto, cada pregunta mueve el recall en 8 puntos: los números son ruidosos y hay que decirlo.'),
    *pasos_lab(BASE_RAG, [
        dict(texto='<p><b>Paso 1. Fragmentar.</b> Los documentos reales son largos y se parten en fragmentos para que cada uno trate de una sola cosa. Completa <code>fragmentar(doc)</code>: separa en oraciones (después de cada punto seguido de espacio) '
                   'y arma ventanas de <code>w = 2</code> oraciones que avanzan de a una (traslape de una oración). Un documento de 3 oraciones da 2 fragmentos; uno de 1 oración, 1 fragmento. '
                   'Guarda <code>[número total de fragmentos, fragmentos del documento 4]</code>.</p>',
             ini="""def fragmentar(doc, w=2, paso=1):
    oraciones = [o.strip() for o in re.split(r'(?<=\\.)\\s+', doc) if o.strip()]
    return ...
frag_texto, frag_doc = [], []
for i, d in enumerate(docs):
    for x in fragmentar(d):
        frag_texto.append(x)
        frag_doc.append(i)
frag_doc = np.array(frag_doc)
""",
             sol="""def fragmentar(doc, w=2, paso=1):
    oraciones = [o.strip() for o in re.split(r'(?<=\\.)\\s+', doc) if o.strip()]
    return [' '.join(oraciones[i:i + w]) for i in range(0, max(1, len(oraciones) - w + 1), paso)]
frag_texto, frag_doc = [], []
for i, d in enumerate(docs):
    for x in fragmentar(d):
        frag_texto.append(x)
        frag_doc.append(i)
frag_doc = np.array(frag_doc)
""",
             fin='resultado = [len(frag_texto), int((frag_doc == 4).sum())]',
             pista="[' '.join(oraciones[i:i + w]) for i in range(0, max(1, len(oraciones) - w + 1), paso)]", orden=True),
        dict(texto='<p><b>Paso 2. El buscador.</b> Completa <code>montar(vec)</code>: ajusta el vectorizador con los <b>fragmentos</b> y devuelve una función <code>buscar(pregunta, k)</code> que calcula la similitud coseno con cada fragmento, '
                   'le da a cada documento el puntaje de su <b>mejor</b> fragmento y devuelve los <code>k</code> documentos de mayor puntaje (desempate por número de documento) junto con el puntaje máximo. '
                   'Guarda el top 3 de "¿Puedo devolver unos audífonos que no me gustaron?" con TF-IDF de palabras.</p>',
             ini="""def montar(vec):
    F = vec.fit_transform(frag_texto)
    def buscar(pregunta, k=3):
        s = ...
        mejor = {}
        for j in range(len(s)):
            ...
        orden = sorted(mejor, key=lambda d: (-mejor[d], d))
        return orden[:k], max(mejor.values())
    return buscar
buscar_pal = montar(TfidfVectorizer())
top = buscar_pal('¿Puedo devolver unos audífonos que no me gustaron?')[0]
""",
             sol="""def montar(vec):
    F = vec.fit_transform(frag_texto)
    def buscar(pregunta, k=3):
        s = cosine_similarity(vec.transform([pregunta]), F)[0]
        mejor = {}
        for j in range(len(s)):
            d = int(frag_doc[j])
            mejor[d] = max(mejor.get(d, 0.0), s[j])
        orden = sorted(mejor, key=lambda d: (-mejor[d], d))
        return orden[:k], max(mejor.values())
    return buscar
buscar_pal = montar(TfidfVectorizer())
top = buscar_pal('¿Puedo devolver unos audífonos que no me gustaron?')[0]
""",
             fin='resultado = top',
             pista='s = cosine_similarity(vec.transform([pregunta]), F)[0]; en el ciclo, d = int(frag_doc[j]) y mejor[d] = max(mejor.get(d, 0.0), s[j]).', orden=True),
        dict(texto='<p><b>Paso 3. Medir.</b> Completa <code>evaluar(buscar, preguntas)</code>: para cada pregunta, la posición del documento correcto en el ranking completo; devuelve <code>[recall@1, recall@3, MRR]</code> promediados. '
                   'Guarda la evaluación del buscador de palabras en <b>validación</b>.</p>',
             ini="""def evaluar(buscar, preguntas):
    r1 = r3 = rr = 0.0
    for q, correcto in preguntas:
        ranking, _ = buscar(q, k=len(docs))
        pos = ...
        ...
    n = len(preguntas)
    return [r1 / n, r3 / n, rr / n]
""",
             sol="""def evaluar(buscar, preguntas):
    r1 = r3 = rr = 0.0
    for q, correcto in preguntas:
        ranking, _ = buscar(q, k=len(docs))
        pos = ranking.index(correcto) + 1
        r1 += pos <= 1
        r3 += pos <= 3
        rr += 1 / pos
    n = len(preguntas)
    return [r1 / n, r3 / n, rr / n]
""",
             fin='resultado = evaluar(buscar_pal, val)',
             pista='pos = ranking.index(correcto) + 1; suma pos <= 1, pos <= 3 y 1 / pos.', orden=True),
        dict(texto='<p><b>Paso 4. Elegir la configuración en validación.</b> Compara tres vectorizadores por su MRR en validación: (a) palabras; (b) palabras sin tildes (<code>strip_accents=\'unicode\'</code>); '
                   '(c) <b>n-gramas de caracteres</b> dentro de cada palabra (<code>analyzer=\'char_wb\', ngram_range=(3, 5), strip_accents=\'unicode\', sublinear_tf=True</code>), que hacen que "transferencia" y "transferencias" compartan casi todo. '
                   'Guarda la lista de los tres MRR y deja en <code>elegida</code> el nombre de la mejor.</p>',
             ini="""configs = {
    'palabras': TfidfVectorizer(),
    'sin_tildes': ...,
    'caracteres': ...,
}
mrr_val = {}
for nombre, vec in configs.items():
    ...
elegida = max(mrr_val, key=mrr_val.get)
""",
             sol="""configs = {
    'palabras': TfidfVectorizer(),
    'sin_tildes': TfidfVectorizer(strip_accents='unicode'),
    'caracteres': TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), strip_accents='unicode', sublinear_tf=True),
}
mrr_val = {}
for nombre, vec in configs.items():
    mrr_val[nombre] = evaluar(montar(vec), val)[2]
elegida = max(mrr_val, key=mrr_val.get)
""",
             fin='resultado = list(mrr_val.values())',
             pista="mrr_val[nombre] = evaluar(montar(vec), val)[2]", orden=True),
        dict(texto='<p><b>Paso 5. Saber decir "no sé".</b> Con la configuración elegida, el sistema responde solo si el puntaje máximo es al menos ' + f(r'\tau') + '; si no, se abstiene. '
                   'Usa las 12 preguntas de validación (deberían responderse) y las 4 de <code>fuera_val</code> (deberían abstenerse). Busca ' + f(r'\tau') + ' entre 0,05 y 0,49 (de a 0,01) que maximiza la exactitud de esa decisión; '
                   'ante empates, el menor. Guarda <code>[tau, exactitud]</code>.</p>',
             ini="""buscar_ok = montar(configs[elegida])
s_dentro = np.array([buscar_ok(q)[1] for q, _ in val])
s_fuera = np.array([buscar_ok(q)[1] for q in fuera_val])
taus = np.round(np.arange(0.05, 0.50, 0.01), 2)
exactitudes = [...]
tau = ...
""",
             sol="""buscar_ok = montar(configs[elegida])
s_dentro = np.array([buscar_ok(q)[1] for q, _ in val])
s_fuera = np.array([buscar_ok(q)[1] for q in fuera_val])
taus = np.round(np.arange(0.05, 0.50, 0.01), 2)
exactitudes = [(np.sum(s_dentro >= t) + np.sum(s_fuera < t)) / (len(s_dentro) + len(s_fuera)) for t in taus]
tau = taus[int(np.argmax(exactitudes))]
""",
             fin='resultado = [tau, max(exactitudes)]',
             pista='Acierto = responder si es de dentro (s ≥ τ) o abstenerse si es de fuera (s < τ). np.argmax devuelve el primer máximo.', orden=True),
        dict(texto='<p><b>Paso 6. Evaluación final, una sola vez.</b> Con la configuración y el ' + f(r'\tau') + ' elegidos, evalúa en <b>prueba</b>: <code>[recall@1, recall@3, MRR]</code> en <code>prueba</code> '
                   'y la exactitud de la abstención con <code>prueba</code> y <code>fuera_prueba</code>. Guarda las cuatro cifras en una lista. Por curiosidad (no para decidir), compara después con el buscador de palabras.</p>',
             ini="""metricas = ...
p_dentro = np.array([buscar_ok(q)[1] for q, _ in prueba])
p_fuera = np.array([buscar_ok(q)[1] for q in fuera_prueba])
exactitud_abst = ...
""",
             sol="""metricas = evaluar(buscar_ok, prueba)
p_dentro = np.array([buscar_ok(q)[1] for q, _ in prueba])
p_fuera = np.array([buscar_ok(q)[1] for q in fuera_prueba])
exactitud_abst = (np.sum(p_dentro >= tau) + np.sum(p_fuera < tau)) / (len(p_dentro) + len(p_fuera))
""",
             fin='resultado = metricas + [exactitud_abst]',
             pista='metricas = evaluar(buscar_ok, prueba); la exactitud de abstención se calcula igual que en validación pero con el tau ya elegido.', orden=True),
    ], pkgs='scikit-learn'),
], lab=True, fin='Tu informe: los n-gramas de caracteres subieron el MRR de validación de 0,77 a 0,89 (sacar las tildes, por sí solo, lo bajó a 0,72), y en la prueba el buscador elegido pone el documento correcto primero en 11 de 12 preguntas (MRR 0,93). '
                  'El único error de prueba es de significado, no de forma: "¿Atienden los sábados?" no comparte palabras con "fin de semana"; en validación pasó lo mismo con "Concepción" (hay que saber que es una región) y con "stock" frente a "reponerlo". Eso es lo que resuelven los embeddings densos o una lista de sinónimos. '
                  'La abstención acierta en 14 de 16 casos de prueba, pero responde dos preguntas que no debía ("arriendan herramientas" y "receta del pebre"): con TF-IDF, un umbral separa mal lo que está fuera de la base, y en producción convendría además que el LLM pueda decir "no encuentro esa información". '
                  'Con 12 preguntas por conjunto todo esto es ruidoso: el siguiente paso de un proyecto real sería juntar cien o más preguntas reales con su documento correcto.')

SECCION = Seccion(
    'llm', '🦜', 'LLM: modelos de lenguaje grandes', 'Tokens, atención, transformers, muestreo, RAG, evaluación y ajuste fino',
    'Cómo funcionan los modelos de lenguaje grandes por dentro, con las derivaciones completas: de los n-gramas al transformer, el entrenamiento a escala, RAG y el alineamiento.',
    '<p>Esta sección explica un LLM desde la probabilidad hasta el alineamiento, construyendo cada pieza con NumPy. No necesitas una GPU: los ejercicios usan matrices chicas '
    'y las cuentas de tamaño, cómputo y memoria se hacen con las fórmulas que derivamos.</p>'
    + caja('<b>Antes de empezar.</b> Conviene tener fresco: álgebra lineal y probabilidad (conocimientos previos), entropía cruzada y descenso de gradiente '
           '(machine learning) y redes neuronales (deep learning). Cada lección trae teoría con derivaciones, ejercicios que se corrigen solos, '
           'ejercicios propuestos con pauta y un check final; al final hay problemas tipo control.'),
    [l1, l2, l3, l4, l5, l6, l7, l8, l9, lc, lab_rag],
    quiz=[
        ('La perplejidad de un modelo uniforme sobre un vocabulario de 1.000 tokens es…', ['1', '≈ 6,9', '1.000', 'Depende del texto'], 2, 'Con probabilidad 1/1.000 en cada paso, H = ln 1000 y PP = e^H = 1.000.'),
        ('¿Por qué se divide por √d_k en la atención?', ['Para normalizar las filas', 'Para que la varianza de los puntajes no crezca con la dimensión', 'Para ahorrar memoria', 'Para que los valores sumen 1'], 1, 'Sin dividir, la varianza de q·k es d_k y el softmax se satura.'),
        ('¿Cuántos parámetros tiene aproximadamente un bloque transformer con d = 1.024?', ['≈ 1 millón', '≈ 4 millones', '≈ 12,6 millones', '≈ 50 millones'], 2, '12d² = 12 · 1.048.576 ≈ 12,6 millones.'),
        ('El costo de entrenar un modelo de N parámetros con D tokens es cerca de…', ['N·D', '2ND', '6ND', 'N²D'], 2, '2 operaciones por parámetro y token hacia adelante y 4 hacia atrás.'),
        ('Con temperatura muy cercana a 0, el muestreo equivale a…', ['Muestreo uniforme', 'Decodificación codiciosa', 'Top-p con p = 1', 'Búsqueda en haz'], 1, 'Toda la probabilidad se concentra en el token de mayor logit.'),
        ('En un RAG, el recall@5 del buscador es 0,5. ¿Qué es lo primero que conviene mejorar?', ['El prompt del generador', 'La temperatura', 'La recuperación (fragmentos, embeddings, k)', 'El tamaño del modelo'], 2, 'Si el documento correcto no llega al modelo en la mitad de las preguntas, ningún generador lo compensa.'),
        ('¿Qué ventaja tiene DPO sobre RLHF clásico?', ['No necesita datos de preferencias', 'No necesita entrenar un modelo de recompensa ni hacer aprendizaje reforzado', 'Siempre da mejores modelos', 'No usa un modelo de referencia'], 1, 'Reescribe el objetivo de RLHF como una pérdida de clasificación sobre pares, usando la política y la referencia.'),
        ('Con LoRA de rango 16 sobre una matriz de 4.096 × 4.096, ¿qué fracción de sus parámetros se entrena?', ['≈ 0,8 %', '≈ 4 %', '≈ 16 %', '≈ 50 %'], 0, '16 · 8.192 / 4.096² = 131.072 / 16.777.216 ≈ 0,78 %.'),
    ])
