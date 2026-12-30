"""Texto y procesamiento de lenguaje natural: el curso antiguo más lecciones nuevas con derivaciones (normalización,
naive Bayes, regresión logística, evaluación y acuerdo, HMM y Viterbi, entidades y CRF, temas, deduplicación, sesgos),
problemas tipo control y un laboratorio."""
from sitio import (Ej, Lec, Seccion, legado, c, pre, caja, tabla, demo, f, F, ideas, formula, deriv, ojo, receta,
                   propuestos, check, control, pasos_lab, intro_lab)

S = legado('texto')
for _l in S.lecciones:              # la lección legada de embeddings es un panorama (coocurrencias + SVD): nivel intermedio
    if _l.id == 'embeddings':
        _l.nivel = 'Intermedio'

RES = """r = pd.read_csv('resenas.csv')
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(r['texto'], r['positiva'], test_size=0.25, random_state=0, stratify=r['positiva'])
"""

# ============================================================ 1 Normalización
normalizar = Lec('normalizar', 'Normalizar español y la forma del vocabulario', 'Unicode, tildes sin perder la ñ, raíces por sufijos y las leyes de Zipf y Heaps', 'Básico', [
    ideas('Un mismo texto visible puede tener <b>bytes distintos</b>: "é" puede ser un carácter o una "e" más un acento combinante. Normaliza a NFC antes de comparar o contar.',
          'Quitar tildes con NFD borra también la tilde de la <b>ñ</b> ("año" → "ano"). En español hay que protegerla.',
          'Recortar sufijos (<i>stemming</i>) junta formas de una palabra sin diccionario, con errores en ambos sentidos; lematizar necesita análisis morfológico.',
          'Las frecuencias de palabras siguen aproximadamente la <b>ley de Zipf</b>: pocas palabras son la mayoría del texto y la mayoría de las palabras son raras. El vocabulario crece sin tope (<b>ley de Heaps</b>).'),
    '<h3>Unicode y las formas normales</h3><p>Unicode permite escribir "á" como el carácter U+00E1 o como "a" (U+0061) seguida del acento agudo combinante (U+0301). Se ven iguales, pero ' + c("'á' == 'á'") + ' puede dar ' + c('False') + ' si vienen de fuentes distintas (un PDF, un teclado de celular, una base de datos). '
    'La forma <b>NFC</b> compone todo lo que se puede; la <b>NFD</b> descompone. Para limpiar: pasar a NFC para comparar y a NFD solo como truco para quitar las marcas combinantes (categoría ' + c('Mn') + ').</p>'
    + tabla(['paso', 'ejemplo', 'cuidado'], [
        ['NFC + minúsculas', '"CAMIÓN" → "camión"', 'excepciones de mayúsculas como la "ß" alemana (usa <code>casefold()</code>); la "I" turca necesita reglas del idioma'],
        ['quitar tildes', '"camión" → "camion"', 'protege la ñ; "papa" y "papá" quedan iguales'],
        ['separar en tokens', '"¡No me gustó!" → no, me, gustó', 'signos de interrogación y exclamación de apertura, emojis, "x" por "por"'],
        ['palabras vacías', 'quitar "el", "de", "que"', 'nunca quites "no" en análisis de sentimiento'],
        ['raíces o lemas', '"funcionaba", "funciona" → "funcion"', 'errores de más y de menos (ver propuestos)']])
    + '<h3>Raíces por sufijos</h3><p>El algoritmo de Porter (1980) para inglés y su versión para español en el proyecto Snowball quitan sufijos según reglas ordenadas. La idea básica: probar los sufijos del más largo al más corto y quitar el primero que calce, siempre que quede una raíz mínima. No usa diccionario, así que comete <b>sobre-recorte</b> (juntar palabras distintas: "general" y "generoso") y <b>sub-recorte</b> (no juntar formas de la misma: "decir" y "dijo").</p>'
    + formula('Ley de Zipf y ley de Heaps', r'f(r)\approx \frac{C}{r^{s}}\quad(s\approx1),\qquad V(N)\approx K N^{\beta}\quad(0{,}4\lesssim\beta\lesssim0{,}6)',
              'f(r): frecuencia de la palabra en el lugar r del ranking. V(N): tamaño del vocabulario después de leer N tokens.')
    + deriv('Derivación: estimar el exponente y qué fracción cubren las palabras frecuentes', '<p>Tomando logaritmo, ' + f(r'\log f(r) = \log C - s\log r') + ': una recta en escala log-log, y ' + f('s') + ' se estima con mínimos cuadrados (menos la pendiente). '
        'Si ' + f('s=1') + ' exacto y hay ' + f('V') + ' palabras, la fracción de tokens que cubren las ' + f('k') + ' más frecuentes es</p>'
        + F(r'\frac{\sum_{r=1}^{k}1/r}{\sum_{r=1}^{V}1/r} = \frac{H_k}{H_V}\approx\frac{\ln k+0{,}577}{\ln V+0{,}577},')
        + '<p>con ' + f('H_n') + ' el número armónico. Con ' + f('V=10.000') + ', las 100 palabras más frecuentes cubren cerca de 53 % del texto. Y la cola es enorme: alrededor de la mitad del vocabulario aparece una sola vez (<i>hapax</i>), lo que obliga a suavizar y a tratar las palabras desconocidas.</p>')
    + ojo('Las reseñas del sitio son sintéticas, armadas con plantillas: tienen solo 98 palabras distintas. Ahí Zipf se cumple solo a grandes rasgos y el vocabulario deja de crecer muy rápido. En texto real (noticias, redes sociales) el vocabulario no se satura nunca: siempre aparecen nombres, errores de tipeo y palabras nuevas.'),
    demo("""import unicodedata
a = 'camión'                                  # compuesto: 6 caracteres
b = unicodedata.normalize('NFD', a)           # descompuesto: 7 caracteres
print(len(a), len(b), a == b, unicodedata.normalize('NFC', b) == a)
print([unicodedata.name(ch) for ch in b[-3:]])
print('quitar Mn sin cuidado:', ''.join(ch for ch in unicodedata.normalize('NFD', 'año') if unicodedata.category(ch) != 'Mn'))""",
         'Dos escrituras de la misma palabra, y el error clásico de quitar tildes.'),
    Ej('<p>Escribe ' + c('quitar_tildes') + ' que pase a NFC y a minúsculas, quite las marcas combinantes y <b>conserve la ñ</b>. Guarda el resultado para las 5 palabras (la última viene escrita en forma descompuesta).</p>',
       "import unicodedata\ndef quitar_tildes(t):\n    t = unicodedata.normalize('NFC', t).lower()\n    t = t.replace('ñ', '\\0')                  # protege la ñ con un carácter que no aparece en el texto\n    t = ...\n    return t.replace('\\0', 'ñ')\npalabras = ['Año', 'camión', 'PINGÜINO', 'niño', 'an\\u0303o']\nresultado = [quitar_tildes(p) for p in palabras]",
       "import unicodedata\ndef quitar_tildes(t):\n    t = unicodedata.normalize('NFC', t).lower()\n    t = t.replace('ñ', '\\0')                  # protege la ñ con un carácter que no aparece en el texto\n    t = ''.join(ch for ch in unicodedata.normalize('NFD', t) if unicodedata.category(ch) != 'Mn')\n    return t.replace('\\0', 'ñ')\npalabras = ['Año', 'camión', 'PINGÜINO', 'niño', 'an\\u0303o']\nresultado = [quitar_tildes(p) for p in palabras]",
       "Descompón con NFD y conserva solo los caracteres cuya categoría no sea 'Mn'. Debe quedar año, camion, pinguino, niño, año.", orden=True),
    Ej('<p>Un recortador de sufijos mínimo: prueba los sufijos de la lista del más largo al más corto y quita el primero que calce, siempre que queden al menos 3 letras. Guarda las raíces de las 8 palabras. Mira qué pares quedan juntos y cuáles no.</p>',
       "SUFIJOS = ['amiento', 'imiento', 'aciones', 'ación', 'mente', 'idades', 'idad', 'able', 'ible', 'aron', 'ieron', 'aba',\n           'ando', 'iendo', 'ar', 'er', 'ir', 'as', 'es', 'os', 'a', 'e', 'o', 's']\ndef raiz(w):\n    for suf in sorted(SUFIJOS, key=len, reverse=True):\n        ...\n    return w\npalabras = ['funcionaba', 'funciona', 'funcionamiento', 'rápidamente', 'calidades', 'recomiendo', 'recomendable', 'llegaron']\nresultado = [raiz(p) for p in palabras]",
       "SUFIJOS = ['amiento', 'imiento', 'aciones', 'ación', 'mente', 'idades', 'idad', 'able', 'ible', 'aron', 'ieron', 'aba',\n           'ando', 'iendo', 'ar', 'er', 'ir', 'as', 'es', 'os', 'a', 'e', 'o', 's']\ndef raiz(w):\n    for suf in sorted(SUFIJOS, key=len, reverse=True):\n        if w.endswith(suf) and len(w) - len(suf) >= 3:\n            return w[:-len(suf)]\n    return w\npalabras = ['funcionaba', 'funciona', 'funcionamiento', 'rápidamente', 'calidades', 'recomiendo', 'recomendable', 'llegaron']\nresultado = [raiz(p) for p in palabras]",
       'if w.endswith(suf) and len(w) − len(suf) >= 3: return w[:-len(suf)]', orden=True),
    Ej('<p>Estima el exponente de Zipf de las reseñas: cuenta las palabras (minúsculas, con ' + c("re.findall(r'\\w+', ...)") + '), ordénalas de más a menos frecuente y ajusta una recta a ' + f(r'(\log r,\ \log f)') + ' para los rangos 1 a 50 con ' + c('np.polyfit') + '. Guarda ' + f('s') + ' (menos la pendiente).</p>',
       "import re\nfrom collections import Counter\nr = pd.read_csv('resenas.csv')\nconteo = Counter(w for t in r['texto'] for w in re.findall(r'\\w+', t.lower()))\nfrec = np.array(sorted(conteo.values(), reverse=True))\nrango = np.arange(1, 51)\npendiente = ...\nresultado = -pendiente",
       "import re\nfrom collections import Counter\nr = pd.read_csv('resenas.csv')\nconteo = Counter(w for t in r['texto'] for w in re.findall(r'\\w+', t.lower()))\nfrec = np.array(sorted(conteo.values(), reverse=True))\nrango = np.arange(1, 51)\npendiente = np.polyfit(np.log(rango), np.log(frec[:50]), 1)[0]\nresultado = -pendiente",
       'np.polyfit(x, y, 1) devuelve [pendiente, intercepto]. Debería salir cerca de 0,78: menos que el 1 de los textos reales, porque las plantillas reparten mucho las frecuencias.'),
    propuestos([
        ('Con ' + f('s=1') + ' y un vocabulario de 10.000 palabras, ¿qué fracción del texto cubren las 100 más frecuentes? ¿Y las 1.000?',
         f(r'H_{100}\approx5{,}187') + ', ' + f(r'H_{1000}\approx7{,}485') + ', ' + f(r'H_{10000}\approx9{,}788') + '. Fracciones: ' + f(r'5{,}187/9{,}788\approx0{,}53') + ' y ' + f(r'7{,}485/9{,}788\approx0{,}76') + '. Por eso quitar unas pocas palabras vacías achica mucho el texto.'),
        ('Con la ley de Heaps ' + f(r'V=30\,N^{0{,}5}') + ', ¿cuántos tokens hay que leer para ver 30.000 palabras distintas? ¿Cuántas palabras nuevas aparecen entre el token un millón y el dos millones?',
         f(r'N=(30.000/30)^2=10^6') + '. ' + f(r'V(2\cdot10^6)-V(10^6)=30(1.414-1.000)\approx12.400') + ' palabras nuevas: el vocabulario sigue creciendo, más lento.'),
        ('Da un ejemplo de sobre-recorte y uno de sub-recorte con el recortador del ejercicio y explica cómo afectan a un buscador.',
         'Sobre-recorte: "calidades" queda en "cal" (como la cal de construcción) y "casa" y "caso" quedan ambas en "cas"; una búsqueda por "casa" traería documentos sobre casos (baja la precisión). Sub-recorte: "recomiendo" queda en "recom" y "recomendable" en "recomend"; una búsqueda por una no encuentra la otra (baja el recall). Un lematizador lleva ambas a "recomendar".'),
    ]),
    check([
        ('¿Por qué normalizar a NFC antes de contar palabras?', 'Porque la misma palabra puede venir compuesta o descompuesta y se contaría como dos distintas.'),
        ('¿Qué se pierde si quitas las tildes con NFD sin cuidado?', 'La ñ: "año" se vuelve "ano" y "niño" se vuelve "nino".'),
        ('¿Qué consecuencia práctica tiene la ley de Zipf?', 'Muchas palabras aparecen una sola vez o nunca en el entrenamiento: hay que suavizar y manejar palabras desconocidas.'),
    ]),
])

# ============================================================ 2 Naive Bayes
NB = RES + """from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer()
C_tr = vec.fit_transform(X_tr); C_te = vec.transform(X_te)       # conteos: documentos × palabras (dispersa)
y_tr, y_te = y_tr.to_numpy(), y_te.to_numpy()
palabras = vec.get_feature_names_out()
conteos = np.vstack([np.asarray(C_tr[y_tr == k].sum(axis=0)).ravel() for k in [0, 1]])   # 2 × V: veces de cada palabra por clase
"""
bayes = Lec('bayes-ingenuo', 'Naive Bayes multinomial', 'El modelo generativo de bolsa de palabras, su estimador derivado, el suavizado como prior de Dirichlet y por qué es un clasificador lineal', 'Básico', [
    ideas('Naive Bayes es <b>generativo</b>: supone que cada documento de la clase ' + f('k') + ' se escribe sacando palabras, una por una e independientes, de una distribución ' + f(r'\theta_k') + ' sobre el vocabulario.',
          'El estimador de máxima verosimilitud es contar: ' + f(r'\hat\theta_{wk}=n_{wk}/n_k') + '. Con una palabra que nunca apareció en una clase, la probabilidad es cero y anula todo: se <b>suaviza</b> sumando ' + f(r'\alpha') + '.',
          'En logaritmos la decisión es <b>lineal</b> en los conteos: un peso por palabra, ' + f(r'\log(\theta_{w1}/\theta_{w0})') + '.',
          'El supuesto de independencia es falso y hace que las probabilidades sean demasiado extremas, pero el orden de los puntajes suele ser bueno: clasifica bien, calibra mal.'),
    formula('El modelo', r'p(k\mid d)\ \propto\ \pi_k\prod_{w\in V}\theta_{wk}^{\,n_w(d)},\qquad \log p(k\mid d) = \log\pi_k + \sum_w n_w(d)\log\theta_{wk} + \text{cte}',
            'n_w(d): veces que aparece la palabra w en el documento d. El coeficiente multinomial no depende de la clase y se cancela.')
    + deriv('Derivación: el estimador de máxima verosimilitud', '<p>La log-verosimilitud de los documentos de la clase ' + f('k') + ' es ' + f(r'\sum_w n_{wk}\log\theta_{wk}') + ' (con ' + f(r'n_{wk}') + ' el total de veces que ' + f('w') + ' aparece en esa clase), sujeta a ' + f(r'\sum_w\theta_{wk}=1') + '. Con un multiplicador de Lagrange:</p>'
        + F(r'\frac{\partial}{\partial\theta_{wk}}\Big[\sum_v n_{vk}\log\theta_{vk}-\lambda\Big(\sum_v\theta_{vk}-1\Big)\Big]=\frac{n_{wk}}{\theta_{wk}}-\lambda=0\ \Rightarrow\ \theta_{wk}=\frac{n_{wk}}{\lambda}.')
        + '<p>Sumando sobre ' + f('w') + ', ' + f(r'\lambda=\sum_vn_{vk}=n_k') + ': ' + f(r'\hat\theta_{wk}=n_{wk}/n_k') + '. Igual para la priori: ' + f(r'\hat\pi_k') + ' = proporción de documentos de la clase.</p>')
    + deriv('Derivación: el suavizado es un prior de Dirichlet', '<p>Con un prior ' + f(r'\theta_k\sim\mathrm{Dirichlet}(\alpha,\dots,\alpha)') + ' la posterior es ' + f(r'\mathrm{Dirichlet}(\alpha+n_{1k},\dots,\alpha+n_{Vk})') + ' (la Dirichlet es conjugada de la multinomial), y su media es</p>'
        + F(r'\mathbb E[\theta_{wk}\mid\text{datos}] = \frac{n_{wk}+\alpha}{n_k+\alpha V}.')
        + '<p>Con ' + f(r'\alpha=1') + ' es el suavizado de Laplace; con ' + f(r'\alpha<1') + ', de Lidstone. Es lo mismo que en los <a href="../llm/#ml-prob">modelos de n-gramas</a>, pero aquí por clase. ' + f(r'\alpha') + ' se elige en validación.</p>')
    + deriv('Derivación: es un clasificador lineal', '<p>Con dos clases, la diferencia de log-posteriores es</p>'
        + F(r'\log\frac{p(1\mid d)}{p(0\mid d)} = \underbrace{\log\frac{\pi_1}{\pi_0}}_{b} + \sum_w n_w(d)\underbrace{\log\frac{\theta_{w1}}{\theta_{w0}}}_{\beta_w},')
        + '<p>una función lineal de los conteos, como la regresión logística. La diferencia está en cómo se eligen los pesos: Naive Bayes los saca de contar por separado cada palabra (rápido, con pocos datos); la logística los ajusta todos a la vez para separar las clases (mejor cuando hay muchos datos; ver la <a href="#logistica-texto">próxima lección</a>).</p>')
    + ojo('Repetir una palabra multiplica su peso: una reseña que dice "malo" cinco veces tiene cinco veces la evidencia, porque el modelo cree que cada aparición es independiente. Por eso sus probabilidades son exageradas (cerca de 0 o 1). Si vas a usar la probabilidad para decidir (por ejemplo, un umbral de costo), calíbrala en validación. Una variante útil es usar solo presencia o ausencia (Naive Bayes de Bernoulli o conteos binarizados).'),
    demo(NB + """from sklearn.naive_bayes import MultinomialNB
nb = MultinomialNB(alpha=1.0).fit(C_tr, y_tr)
print('exactitud en prueba:', round(nb.score(C_te, y_te), 3))
prob = nb.predict_proba(C_te)[:, 1]
print('fracción de probabilidades por debajo de 0,02 o sobre 0,98:', round(np.mean((prob < 0.02) | (prob > 0.98)), 3))""",
         'Naive Bayes de scikit-learn como referencia, y cuán extremas son sus probabilidades.', pkgs='scikit-learn'),
    Ej('<p>Implementa Naive Bayes multinomial desde los conteos por clase con ' + f(r'\alpha=1') + ': ' + c('log_theta') + ' (2 × V) y la log-priori. Clasifica la prueba con ' + f(r'\arg\max_k\ \log\pi_k+\sum_w n_w\log\theta_{wk}') + ' y guarda la exactitud. Debería coincidir con la de scikit-learn del ejemplo.</p>',
       NB + "alpha = 1.0\nV = conteos.shape[1]\nlog_prior = np.log(np.bincount(y_tr) / len(y_tr))\nlog_theta = ...\npuntajes = C_te @ log_theta.T + log_prior\nresultado = np.mean(puntajes.argmax(axis=1) == y_te)",
       NB + "alpha = 1.0\nV = conteos.shape[1]\nlog_prior = np.log(np.bincount(y_tr) / len(y_tr))\nlog_theta = np.log((conteos + alpha) / (conteos.sum(axis=1, keepdims=True) + alpha * V))\npuntajes = C_te @ log_theta.T + log_prior\nresultado = np.mean(puntajes.argmax(axis=1) == y_te)",
       'log((n_wk + α) / (n_k + αV)), con n_k = suma de la fila de conteos.', pkgs='scikit-learn'),
    Ej('<p>Los pesos de la decisión lineal: ' + f(r'\beta_w=\log\theta_{w1}-\log\theta_{w0}') + '. Guarda las 5 palabras con ' + f(r'\beta_w') + ' más negativo (las que más empujan a "negativa"), de la más negativa a la menos.</p>',
       NB + "alpha = 1.0\nV = conteos.shape[1]\nlog_theta = np.log((conteos + alpha) / (conteos.sum(axis=1, keepdims=True) + alpha * V))\nbeta = ...\nresultado = list(palabras[np.argsort(beta)[:5]])",
       NB + "alpha = 1.0\nV = conteos.shape[1]\nlog_theta = np.log((conteos + alpha) / (conteos.sum(axis=1, keepdims=True) + alpha * V))\nbeta = log_theta[1] - log_theta[0]\nresultado = list(palabras[np.argsort(beta)[:5]])",
       'beta = log_theta[1] − log_theta[0]; np.argsort ordena de menor a mayor. ¿Te sorprende "bueno"? Casi siempre aparece en "Ni bueno ni malo" (3 estrellas, que cuentan como negativa): la bolsa de palabras no ve la frase.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Un ejemplo a mano. Con los cuatro documentos de entrenamiento de abajo y ' + f(r'\alpha=1') + ', calcula ' + f(r'P(\text{pos}\mid\text{"no me gustó"})') + '. Hazlo con conteos (puedes revisarlo con lápiz: debería dar ' + f('9/21') + ').</p>',
       "docs = ['me gustó mucho', 'muy bueno me gustó', 'no me gustó', 'muy malo no sirve']\nclase = np.array([1, 1, 0, 0])\nvocab = sorted({w for d in docs for w in d.split()})\nV = len(vocab)\nn = np.array([[sum(d.split().count(w) for d, k in zip(docs, clase) if k == c) for w in vocab] for c in [0, 1]])\nprueba = 'no me gustó'.split()\nlog_post = []\nfor c in [0, 1]:\n    theta = ...\n    log_post.append(np.log(0.5) + sum(np.log(theta[vocab.index(w)]) for w in prueba))\nlog_post = np.array(log_post)\nresultado = np.exp(log_post[1]) / np.exp(log_post).sum()",
       "docs = ['me gustó mucho', 'muy bueno me gustó', 'no me gustó', 'muy malo no sirve']\nclase = np.array([1, 1, 0, 0])\nvocab = sorted({w for d in docs for w in d.split()})\nV = len(vocab)\nn = np.array([[sum(d.split().count(w) for d, k in zip(docs, clase) if k == c) for w in vocab] for c in [0, 1]])\nprueba = 'no me gustó'.split()\nlog_post = []\nfor c in [0, 1]:\n    theta = (n[c] + 1) / (n[c].sum() + V)\n    log_post.append(np.log(0.5) + sum(np.log(theta[vocab.index(w)]) for w in prueba))\nlog_post = np.array(log_post)\nresultado = np.exp(log_post[1]) / np.exp(log_post).sum()",
       'Cada clase tiene 7 palabras y V = 8: θ = (n + 1)/15.'),
    propuestos([
        ('Resuelve a mano el ejercicio 3: escribe ' + f(r'\theta') + ' de "no", "me" y "gustó" en cada clase y la posterior.',
         'Positivas: "me" 2, "gustó" 2, "no" 0 de 7 palabras; negativas: "no" 2, "me" 1, "gustó" 1 de 7. Con ' + f(r'\alpha=1,\ V=8') + ': pos ' + f(r'\tfrac1{15},\tfrac3{15},\tfrac3{15}') + '; neg ' + f(r'\tfrac3{15},\tfrac2{15},\tfrac2{15}') + '. Productos (prioris iguales): ' + f('9') + ' contra ' + f('12') + ' (en quinceavos al cubo). ' + f(r'P(\text{pos})=9/21\approx0{,}43') + '.'),
        ('Una reseña dice "malo" y nada más. Con ' + f(r'\theta_{\text{malo},0}=0{,}02') + ', ' + f(r'\theta_{\text{malo},1}=0{,}002') + ' y prioris iguales, calcula ' + f(r'P(\text{neg})') + '. ¿Y si dice "malo malo malo"?',
         'Una vez: ' + f(r'0{,}02/(0{,}02+0{,}002)=0{,}909') + '. Tres veces: ' + f(r'0{,}02^3/(0{,}02^3+0{,}002^3)=1000/1001\approx0{,}999') + '. Repetir triplica el log-cociente: la confianza se dispara aunque la información real casi no cambió.'),
        ('¿Qué pasa con la decisión de Naive Bayes sin suavizado si en la prueba aparece una palabra que nunca se vio en la clase positiva, pero sí en la negativa?',
         f(r'\theta_{w1}=0') + ', así que ' + f(r'\log\theta_{w1}=-\infty') + ' y la clase positiva queda descartada sin importar el resto del documento. Una sola palabra decide todo; el suavizado lo evita.'),
    ]),
    check([
        ('¿Qué supone Naive Bayes sobre las palabras?', 'Que, dada la clase, cada palabra se saca independiente de las demás.'),
        ('¿A qué prior corresponde sumar α a cada conteo?', 'A la media posterior con un prior de Dirichlet simétrico de parámetro α.'),
        ('¿Por qué clasifica bien aunque sus probabilidades estén mal calibradas?', 'Porque la decisión solo depende del orden de los puntajes, que suele ser razonable aunque las probabilidades sean exageradas.'),
    ]),
])

# ============================================================ 3 Regresión logística para texto
LOG = RES + """from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer()
A_tr = vec.fit_transform(X_tr); A_te = vec.transform(X_te)      # dispersas: documentos × palabras
y_tr, y_te = y_tr.to_numpy(), y_te.to_numpy()
sig = lambda z: 1 / (1 + np.exp(-z))
"""
logistica = Lec('logistica-texto', 'Regresión logística para texto', 'El gradiente y la convexidad derivados, qué pasa cuando hay más palabras que documentos, el truco del hashing y cuándo gana Naive Bayes', 'Intermedio', [
    ideas('La regresión logística modela directamente ' + f(r'p(y=1\mid x)=\sigma(w^\top x+b)') + ': es <b>discriminativa</b>. Su pérdida es convexa y el gradiente es ' + f(r'X^\top(p-y)/n') + '.',
          'En texto suele haber más palabras que documentos y los datos pueden ser <b>separables</b>: sin regularización los pesos crecen sin límite. L2 los mantiene acotados; L1 deja muchos en cero.',
          'Ng y Jordan (2002): Naive Bayes llega antes a su error asintótico (gana con pocos datos) y la logística tiene un error asintótico menor (gana con muchos).',
          'Con vocabularios enormes, el <b>truco del hashing</b> asigna cada palabra a una de ' + f('m') + ' columnas con una función hash, sin guardar el vocabulario.'),
    formula('Pérdida regularizada', r'J(w,b)=\frac1n\sum_{i=1}^n\Big[-y_i\log p_i-(1-y_i)\log(1-p_i)\Big]+\frac\lambda2\lVert w\rVert^2,\qquad p_i=\sigma(w^\top x_i+b)')
    + deriv('Derivación: gradiente, hessiana y convexidad', '<p>Como ' + f(r'\partial p_i/\partial w = p_i(1-p_i)x_i') + ', cada término da ' + f(r'(p_i-y_i)x_i') + ' (es el mismo cálculo de la <a href="../deep/#perdidas">entropía cruzada binaria</a>). Entonces</p>'
        + F(r'\nabla_wJ=\frac1nX^\top(p-y)+\lambda w,\qquad \nabla^2_wJ=\frac1nX^\top SX+\lambda I,\quad S=\mathrm{diag}\big(p_i(1-p_i)\big).')
        + '<p>Para cualquier ' + f('v') + ', ' + f(r'v^\top X^\top SXv=\sum_ip_i(1-p_i)(x_i^\top v)^2\ge0') + ': la hessiana es semidefinida positiva y, con ' + f(r'\lambda>0') + ', definida positiva. La pérdida es convexa (estrictamente con L2): hay un único mínimo y el descenso de gradiente lo encuentra.</p>')
    + deriv('Derivación: sin regularización, los datos separables no tienen óptimo', '<p>Si existe ' + f('w') + ' con ' + f(r'y_i=1\Rightarrow w^\top x_i>0') + ' e ' + f(r'y_i=0\Rightarrow w^\top x_i<0') + ', para ' + f(r'c\to\infty') + ' cada ' + f(r'p_i') + ' con ' + f(r'cw') + ' tiende a la etiqueta correcta y la pérdida tiende a 0 sin alcanzarlo nunca. '
        'El "mínimo" está en el infinito: el optimizador sigue agrandando los pesos y las probabilidades se vuelven 0 y 1. Con 20.000 palabras y 1.000 documentos esto es lo normal, por eso en texto siempre se regulariza (el ' + c('C') + ' de scikit-learn es ' + f(r'1/(n\lambda)') + ' salvo constantes) y se elige en validación.</p>')
    + '<h3>Muchas clases y muchas palabras</h3><p>Para ' + f('K') + ' clases (por ejemplo, 1 a 5 estrellas) se usa softmax con un vector de pesos por clase: ' + f(r'K(V+1)') + ' parámetros. Con un vocabulario de millones (bigramas, nombres, errores de tipeo), el <b>hashing</b> (Weinberger y coautores, 2009) usa ' + f(r'j=h(w)\bmod m') + ' como índice de la palabra ' + f('w') + ': memoria fija, sin vocabulario que guardar, a cambio de colisiones (dos palabras en la misma columna). '
      'Con ' + f('V') + ' palabras y ' + f('m') + ' columnas, cada palabra comparte columna con otra con probabilidad ' + f(r'1-(1-1/m)^{V-1}\approx1-e^{-V/m}') + '.</p>'
    + ojo('Las estrellas son <b>ordinales</b>: confundir 4 con 5 es menos grave que 1 con 5, pero la exactitud y la entropía cruzada los cuentan igual. Mira la matriz de confusión, reporta el error absoluto medio en estrellas o usa un modelo ordinal.'),
    demo(LOG + """from sklearn.linear_model import LogisticRegression
for C in [0.01, 1, 100, 10000]:
    m = LogisticRegression(C=C, max_iter=5000).fit(A_tr, y_tr)
    print(f'C={C:>7}: norma de w = {np.linalg.norm(m.coef_):7.1f}   exactitud en prueba = {m.score(A_te, y_te):.3f}')""",
         'Menos regularización (C grande) agranda los pesos sin mejorar la prueba.', pkgs='scikit-learn'),
    Ej('<p>Programa el descenso de gradiente de la pérdida regularizada (' + f(r'\lambda=10^{-3}') + ', ' + f(r'\eta=2') + ', 500 iteraciones, desde cero) sobre la matriz TF-IDF dispersa. Guarda ' + c('[pérdida_final_entrenamiento, exactitud_prueba]') + '.</p>',
       LOG + """lam, eta = 1e-3, 2.0
w, b = np.zeros(A_tr.shape[1]), 0.0
n = A_tr.shape[0]
for _ in range(500):
    p = sig(A_tr @ w + b)
    grad_w = ...
    grad_b = ...
    w -= eta * grad_w
    b -= eta * grad_b
p = sig(A_tr @ w + b)
J = np.mean(-y_tr * np.log(p) - (1 - y_tr) * np.log(1 - p)) + lam / 2 * w @ w
resultado = [J, np.mean((sig(A_te @ w + b) > 0.5) == y_te)]""",
       LOG + """lam, eta = 1e-3, 2.0
w, b = np.zeros(A_tr.shape[1]), 0.0
n = A_tr.shape[0]
for _ in range(500):
    p = sig(A_tr @ w + b)
    grad_w = A_tr.T @ (p - y_tr) / n + lam * w
    grad_b = np.mean(p - y_tr)
    w -= eta * grad_w
    b -= eta * grad_b
p = sig(A_tr @ w + b)
J = np.mean(-y_tr * np.log(p) - (1 - y_tr) * np.log(1 - p)) + lam / 2 * w @ w
resultado = [J, np.mean((sig(A_te @ w + b) > 0.5) == y_te)]""",
       'grad_w = Aᵀ(p − y)/n + λw (A_tr.T funciona con matrices dispersas); grad_b = promedio de p − y.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Curva de aprendizaje: entrena Naive Bayes multinomial y regresión logística (' + c('max_iter=1000') + ') sobre conteos con los primeros ' + f('n') + ' documentos de entrenamiento, para ' + f(r'n=20,\ 40,\ 160,\ 400,\ 1125') + ', y guarda las exactitudes en prueba intercaladas: ' + c('[nb_20, lr_20, nb_40, lr_40, ...]') + '. ¿Dónde se cruzan?</p>',
       RES + """from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
vec = CountVectorizer()
C_tr = vec.fit_transform(X_tr); C_te = vec.transform(X_te)
y_tr = y_tr.to_numpy()
res = []
for n in [20, 40, 160, 400, 1125]:
    nb = ...
    lr = ...
    res += [nb, lr]
resultado = res""",
       RES + """from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
vec = CountVectorizer()
C_tr = vec.fit_transform(X_tr); C_te = vec.transform(X_te)
y_tr = y_tr.to_numpy()
res = []
for n in [20, 40, 160, 400, 1125]:
    nb = MultinomialNB().fit(C_tr[:n], y_tr[:n]).score(C_te, y_te)
    lr = LogisticRegression(max_iter=1000).fit(C_tr[:n], y_tr[:n]).score(C_te, y_te)
    res += [nb, lr]
resultado = res""",
       'Ajusta cada modelo con C_tr[:n], y_tr[:n] y evalúa con .score(C_te, y_te). Naive Bayes gana hasta 160 documentos y la logística desde 400.', orden=True, pkgs='scikit-learn'),
    Ej('<p>Estrellas de 1 a 5 con regresión logística multiclase (softmax) sobre conteos. Guarda ' + c('[exactitud, fracción_de_errores_a_una_estrella]') + ': de los errores, ¿qué parte confunde estrellas vecinas (diferencia 1)?</p>',
       """r = pd.read_csv('resenas.csv')
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
X_tr, X_te, e_tr, e_te = train_test_split(r['texto'], r['estrellas'], test_size=0.25, random_state=0, stratify=r['estrellas'])
vec = CountVectorizer()
modelo = LogisticRegression(max_iter=1000).fit(vec.fit_transform(X_tr), e_tr)
pred = modelo.predict(vec.transform(X_te))
errores = pred != e_te.to_numpy()
vecinos = ...
resultado = [1 - errores.mean(), vecinos]""",
       """r = pd.read_csv('resenas.csv')
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
X_tr, X_te, e_tr, e_te = train_test_split(r['texto'], r['estrellas'], test_size=0.25, random_state=0, stratify=r['estrellas'])
vec = CountVectorizer()
modelo = LogisticRegression(max_iter=1000).fit(vec.fit_transform(X_tr), e_tr)
pred = modelo.predict(vec.transform(X_te))
errores = pred != e_te.to_numpy()
vecinos = np.mean(np.abs(pred - e_te.to_numpy())[errores] == 1)
resultado = [1 - errores.mean(), vecinos]""",
       'Entre los errores, la proporción con |predicción − real| = 1.', orden=True, pkgs='scikit-learn'),
    propuestos([
        ('Deriva ' + f(r'\partial J/\partial w') + ' para un solo documento sin regularización, partiendo de ' + f(r'\sigma^{\prime}(z)=\sigma(z)(1-\sigma(z))') + '.',
         f(r'\ell=-y\log p-(1-y)\log(1-p)') + ', ' + f(r'\partial\ell/\partial p=-y/p+(1-y)/(1-p)=(p-y)/(p(1-p))') + '. Por la cadena, ' + f(r'\partial\ell/\partial w=\frac{p-y}{p(1-p)}\,p(1-p)\,x=(p-y)x') + '.'),
        ('¿Cuántos parámetros tiene una logística multiclase para 5 estrellas con un vocabulario de 20.000 palabras? ¿Y si usas hashing con ' + f(r'm=2^{18}') + '? ¿Qué fracción de palabras comparte columna en ese caso?',
         f(r'5\cdot20.001=100.005') + '. Con hashing ' + f(r'5(2^{18}+1)=1.310.725') + ' (más, pero fijo, aunque el vocabulario crezca). Colisión: ' + f(r'1-e^{-20.000/262.144}\approx0{,}073') + ': cerca de 7 %.'),
        ('Explica con la derivación de la lección por qué una logística sin regularización entrenada en 200 reseñas puede dar probabilidad 0,9999 a una reseña de prueba ambigua.',
         'Con muchas palabras y pocos documentos los datos suelen ser separables; la pérdida baja agrandando ' + f(r'\lVert w\rVert') + ' indefinidamente. Con pesos enormes, ' + f(r'w^\top x') + ' es enorme para cualquier documento que tenga alguna palabra "positiva": la sigmoide satura en casi 1. La regularización acota los pesos y deja probabilidades moderadas.'),
    ]),
    check([
        ('¿Por qué la pérdida logística con L2 tiene un único mínimo?', 'Porque su hessiana XᵀSX/n + λI es definida positiva: la función es estrictamente convexa.'),
        ('¿Cuándo conviene Naive Bayes sobre la logística?', 'Con pocos datos de entrenamiento; con muchos, la logística suele ganar.'),
        ('¿Qué se gana y qué se pierde con el truco del hashing?', 'Se gana memoria fija sin guardar vocabulario; se pierden colisiones entre palabras y la posibilidad de leer qué palabra es cada columna.'),
    ]),
])

# ============================================================ 4 Evaluar y acuerdo
evaluar_texto = Lec('evaluar-texto', 'Evaluar en NLP: F1 macro y micro, y acuerdo entre anotadores', 'Promediar por clase o por ejemplo, por qué el micro-F1 es la exactitud, y el kappa de Cohen derivado como acuerdo corregido por azar', 'Intermedio', [
    ideas('Con varias clases, el <b>micro</b>-F1 junta todos los conteos (cada ejemplo pesa igual) y el <b>macro</b>-F1 promedia el F1 de cada clase (cada clase pesa igual). Con clases raras importantes, mira el macro.',
          'En clasificación con una sola etiqueta por ejemplo, el micro-F1 es exactamente la exactitud.',
          'Las etiquetas las ponen personas que no siempre coinciden. El <b>kappa de Cohen</b> mide su acuerdo descontando el que esperarías por azar con las mismas frecuencias.',
          'El acuerdo entre anotadores es un techo razonable para el modelo: si dos personas coinciden en el 80 %, un 95 % del modelo es sospechoso.'),
    formula('Por clase, micro y macro', r'P_k=\frac{TP_k}{TP_k+FP_k},\quad R_k=\frac{TP_k}{TP_k+FN_k},\quad F1_k=\frac{2P_kR_k}{P_k+R_k},\qquad \text{macro-}F1=\frac1K\sum_kF1_k,\quad \text{micro-}F1=\frac{2\sum TP}{2\sum TP+\sum FP+\sum FN}')
    + deriv('Derivación: el micro-F1 es la exactitud', '<p>Con una etiqueta por ejemplo, cada error es a la vez un falso positivo (de la clase predicha) y un falso negativo (de la clase real). Entonces ' + f(r'\sum_kFP_k=\sum_kFN_k=E') + ' (el número de errores) y ' + f(r'\sum_kTP_k=n-E') + '. Así, micro-' + f('P') + ' = micro-' + f('R') + ' = ' + f(r'(n-E)/n') + ' y su media armónica también.</p>')
    + formula('Kappa de Cohen', r'\kappa=\frac{p_o-p_e}{1-p_e},\qquad p_o=\sum_k n_{kk}/n,\qquad p_e=\sum_k\frac{n_{k\cdot}}{n}\cdot\frac{n_{\cdot k}}{n}',
              'n_kk: veces que ambos anotadores eligieron k; n_k· y n_·k: totales de cada anotador (filas y columnas de la tabla de acuerdo).')
    + deriv('Derivación: de dónde sale el kappa (Cohen, 1960)', '<p>Si los anotadores eligieran al azar e independientes, cada uno con sus propias frecuencias ' + f(r'a_k=n_{k\cdot}/n') + ' y ' + f(r'b_k=n_{\cdot k}/n') + ', coincidirían en ' + f('k') + ' con probabilidad ' + f(r'a_kb_k') + ', y el acuerdo esperado sería ' + f(r'p_e=\sum_ka_kb_k') + '. '
        'El acuerdo que va más allá del azar es ' + f(r'p_o-p_e') + ', y el máximo posible más allá del azar es ' + f(r'1-p_e') + '. Kappa es el cociente: vale 1 con acuerdo perfecto, 0 cuando el acuerdo es el del azar y es negativo si coinciden menos que al azar.</p>'
        + '<p>Es independiente de cómo se llamen las clases y no premia que ambos digan siempre la clase mayoritaria: si cada anotador marca el 95 % de los casos con la clase mayoritaria y nunca coinciden en los raros, tienen ' + f('p_o=0{,}9') + ', pero ' + f(r'p_e=0{,}95^2+0{,}05^2=0{,}905') + ' y ' + f(r'\kappa\approx-0{,}05') + '.</p>')
    + receta('Cómo armar un conjunto anotado', ['Escribe una guía con definiciones y ejemplos difíciles.', 'Haz que dos personas anoten independientemente una muestra (por ejemplo, 200 casos) y calcula kappa.',
        'Revisa los desacuerdos, mejora la guía y repite hasta un acuerdo aceptable.', 'Para más de dos anotadores usa el kappa de Fleiss o el alfa de Krippendorff; la escala de Landis y Koch (1977) que llama "sustancial" a 0,61–0,80 es solo una convención.'])
    + ojo('Kappa depende de la prevalencia: con clases muy desbalanceadas, un acuerdo bruto alto puede dar kappa bajo (la "paradoja del kappa"). Reporta siempre ' + f('p_o') + ', ' + f('p_e') + ' y la tabla, no solo el número.'),
    demo("""from sklearn.metrics import f1_score
real = np.array([0] * 90 + [1] * 10)
pred = np.zeros(100, int)                          # un modelo que siempre dice "clase 0"
print('exactitud', (real == pred).mean(), '  micro-F1', f1_score(real, pred, average='micro'),
      '  macro-F1', round(f1_score(real, pred, average='macro', zero_division=0), 3))""",
         'Un modelo que nunca encuentra la clase rara: micro alto, macro bajo.', pkgs='scikit-learn'),
    Ej('<p>Esta es la matriz de confusión (filas = real, columnas = predicho) de un modelo que predice estrellas de 1 a 5. Calcula P, R y F1 por clase desde la matriz y guarda ' + c('[micro_F1, macro_F1]') + '.</p>',
       "cm = np.array([[22, 17, 0, 2, 5], [19, 8, 2, 6, 3], [0, 0, 57, 0, 0], [0, 2, 0, 59, 54], [0, 1, 0, 58, 60]])\ntp = np.diag(cm)\nfp = cm.sum(axis=0) - tp\nfn = cm.sum(axis=1) - tp\nP = ...\nR = ...\nF1 = 2 * P * R / (P + R)\nmicro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())\nresultado = [micro, F1.mean()]",
       "cm = np.array([[22, 17, 0, 2, 5], [19, 8, 2, 6, 3], [0, 0, 57, 0, 0], [0, 2, 0, 59, 54], [0, 1, 0, 58, 60]])\ntp = np.diag(cm)\nfp = cm.sum(axis=0) - tp\nfn = cm.sum(axis=1) - tp\nP = tp / (tp + fp)\nR = tp / (tp + fn)\nF1 = 2 * P * R / (P + R)\nmicro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())\nresultado = [micro, F1.mean()]",
       'P = tp/(tp + fp) y R = tp/(tp + fn), por clase. El micro debería ser igual a la exactitud, 206/375.', orden=True),
    Ej('<p>Dos anotadores etiquetan 300 reseñas con 3 clases. Calcula el kappa de Cohen desde la tabla de acuerdo y guárdalo (puedes compararlo con ' + c('sklearn.metrics.cohen_kappa_score') + ').</p>',
       "rng = np.random.default_rng(0)\nverdad = rng.choice(3, size=300, p=[0.6, 0.3, 0.1])\na = np.where(rng.random(300) < 0.85, verdad, rng.choice(3, size=300))   # el anotador A acierta 85 %, si no responde al azar\nb = np.where(rng.random(300) < 0.75, verdad, rng.choice(3, size=300))   # el B, 75 %\ntabla = np.zeros((3, 3))\nnp.add.at(tabla, (a, b), 1)\nn = tabla.sum()\np_o = ...\np_e = ...\nresultado = (p_o - p_e) / (1 - p_e)",
       "rng = np.random.default_rng(0)\nverdad = rng.choice(3, size=300, p=[0.6, 0.3, 0.1])\na = np.where(rng.random(300) < 0.85, verdad, rng.choice(3, size=300))   # el anotador A acierta 85 %, si no responde al azar\nb = np.where(rng.random(300) < 0.75, verdad, rng.choice(3, size=300))   # el B, 75 %\ntabla = np.zeros((3, 3))\nnp.add.at(tabla, (a, b), 1)\nn = tabla.sum()\np_o = np.trace(tabla) / n\np_e = np.sum(tabla.sum(axis=1) / n * tabla.sum(axis=0) / n)\nresultado = (p_o - p_e) / (1 - p_e)",
       'p_o es la diagonal sobre n; p_e es la suma de los productos de las proporciones de filas y columnas.'),
    Ej('<p>La paradoja: dos anotadores marcan si una reseña es spam. Tabla: ambos "no" 90, A "no" y B "sí" 5, A "sí" y B "no" 4, ambos "sí" 1. Guarda ' + c('[p_o, kappa]') + '.</p>',
       "tabla = np.array([[90, 5], [4, 1]])\nn = tabla.sum()\np_o = ...\np_e = ...\nresultado = [p_o, (p_o - p_e) / (1 - p_e)]",
       "tabla = np.array([[90, 5], [4, 1]])\nn = tabla.sum()\np_o = np.trace(tabla) / n\np_e = np.sum(tabla.sum(axis=1) / n * tabla.sum(axis=0) / n)\nresultado = [p_o, (p_o - p_e) / (1 - p_e)]",
       'p_e = 0,95·0,94 + 0,05·0,06. Coinciden 91 % pero el kappa queda cerca de 0,13: en los casos de spam casi nunca coinciden.', orden=True),
    propuestos([
        ('Calcula a mano el kappa para la tabla 2×2 con 40 (sí, sí), 10 (sí, no), 20 (no, sí) y 30 (no, no).',
         f(r'p_o=70/100=0{,}7') + '. A dice sí 50 %, B dice sí 60 %: ' + f(r'p_e=0{,}5\cdot0{,}6+0{,}5\cdot0{,}4=0{,}5') + '. ' + f(r'\kappa=(0{,}7-0{,}5)/0{,}5=0{,}4') + '.'),
        ('Un clasificador de tres clases con 1.000 ejemplos comete 120 errores. ¿Cuánto valen la micro-precisión, el micro-recall y el micro-F1? ¿Puedes saber el macro-F1?',
         'Los tres valen ' + f(r'880/1000=0{,}88') + ' (cada error es un FP y un FN). El macro-F1 no se puede saber sin la distribución de los errores por clase.'),
        ('Muestra que ' + f(r'\kappa\ge -1') + ' cuando las dos clases son equiprobables para ambos anotadores, y da un caso con ' + f(r'\kappa=-1') + '.',
         'Con ' + f(r'a_k=b_k=1/2') + ', ' + f(r'p_e=1/2') + ' y ' + f(r'\kappa=(p_o-1/2)/(1/2)=2p_o-1\ge-1') + ' porque ' + f(r'p_o\ge0') + '. Si nunca coinciden (A dice sí justo cuando B dice no, mitad y mitad), ' + f(r'p_o=0') + ' y ' + f(r'\kappa=-1') + '.'),
    ]),
    check([
        ('¿Cuándo prefieres el macro-F1?', 'Cuando todas las clases importan por igual, en especial si hay clases raras que el modelo podría ignorar.'),
        ('¿Por qué no basta el porcentaje de acuerdo entre anotadores?', 'Porque parte del acuerdo ocurre por azar, más aún si una clase domina; kappa lo descuenta.'),
        ('¿Qué te dice un kappa de 0?', 'Que los anotadores coinciden lo mismo que si eligieran al azar con sus propias frecuencias.'),
    ]),
])

# ============================================================ 5 HMM
GEN = """LEX = {'DET': ['el', 'la', 'un'], 'SUST': ['envío', 'producto', 'cable', 'vendedor'],
       'ADJ': ['rápido', 'roto', 'nuevo', 'caro'], 'VERB': ['llegó', 'funciona', 'sirve'],
       'ADV': ['rápido', 'bien', 'tarde', 'mal'], 'ADVn': ['no', 'ya'], 'PREP': ['sin', 'con']}
PLANTILLAS = [['DET', 'SUST', 'VERB', 'ADV'], ['DET', 'SUST', 'ADJ', 'VERB', 'ADV'],
              ['DET', 'SUST', 'ADVn', 'VERB'], ['DET', 'SUST', 'VERB', 'PREP', 'DET', 'SUST']]
ETQ = ['DET', 'SUST', 'ADJ', 'VERB', 'ADV', 'PREP']
def corpus(n, semilla):          # oraciones etiquetadas sintéticas: listas de (palabra, etiqueta)
    r = np.random.default_rng(semilla)
    out = []
    for _ in range(n):
        pl = PLANTILLAS[r.integers(len(PLANTILLAS))]
        out.append([(LEX[t][r.integers(len(LEX[t]))], 'ADV' if t == 'ADVn' else t) for t in pl])
    return out
entrenamiento = corpus(300, 0)
"""
EST = GEN + """def estimar(datos, alfa=0.1):
    vocab = sorted({w for s in datos for w, _ in s})
    K, V = len(ETQ), len(vocab)
    pi, A, B = np.full(K, alfa), np.full((K, K), alfa), np.full((K, V), alfa)
    for s in datos:
        pi[ETQ.index(s[0][1])] += 1
        for (_, a), (_, b) in zip(s, s[1:]):
            A[ETQ.index(a), ETQ.index(b)] += 1
        for w, e in s:
            B[ETQ.index(e), vocab.index(w)] += 1
    return pi / pi.sum(), A / A.sum(axis=1, keepdims=True), B / B.sum(axis=1, keepdims=True), vocab
pi, A, B, vocab = estimar(entrenamiento)
"""
hmm = Lec('hmm', 'Etiquetado de secuencias con modelos ocultos de Markov', 'Etiquetas ocultas que emiten palabras, estimar contando y el algoritmo forward para la probabilidad de una oración', 'Intermedio', [
    ideas('Etiquetar una secuencia es asignar una etiqueta a cada token: categoría gramatical (sustantivo, verbo…), entidad, sílaba. La etiqueta de una palabra depende de sus vecinas: "rápido" es adjetivo en "el envío rápido" y adverbio en "llegó rápido".',
          'Un <b>HMM</b> supone que las etiquetas forman una cadena de Markov (cada una depende de la anterior) y que cada etiqueta <b>emite</b> una palabra.',
          'Con datos etiquetados, los parámetros se estiman contando (máxima verosimilitud), con suavizado.',
          'El algoritmo <b>forward</b> suma sobre las ' + f('K^T') + ' secuencias de etiquetas posibles en tiempo ' + f(r'O(TK^2)') + ' con programación dinámica.'),
    formula('El modelo oculto de Markov', r'p(x_{1:T},y_{1:T}) = \pi_{y_1}B_{y_1x_1}\prod_{t=2}^{T}A_{y_{t-1}y_t}B_{y_tx_t},\qquad A_{ij}=p(y_t=j\mid y_{t-1}=i),\quad B_{jw}=p(x_t=w\mid y_t=j)',
            'π: probabilidad de la etiqueta inicial. Es un modelo generativo: dice cómo se produce la oración completa con sus etiquetas.')
    + deriv('Derivación: estimar contando', '<p>La log-verosimilitud de un corpus etiquetado se separa en tres sumas que no comparten parámetros:</p>'
        + F(r'\sum_{\text{oraciones}}\Big[\log\pi_{y_1}+\sum_{t\ge2}\log A_{y_{t-1}y_t}+\sum_t\log B_{y_tx_t}\Big] = \sum_i c_i\log\pi_i+\sum_{i,j}c_{ij}\log A_{ij}+\sum_{j,w}c_{jw}\log B_{jw},')
        + '<p>con ' + f(r'c_{ij}') + ' las veces que la etiqueta ' + f('j') + ' sigue a la ' + f('i') + ' y ' + f(r'c_{jw}') + ' las veces que ' + f('j') + ' emite ' + f('w') + '. Cada fila de ' + f('A') + ' y de ' + f('B') + ' es una distribución que suma 1, así que el mismo argumento de Lagrange de <a href="#bayes-ingenuo">Naive Bayes</a> da</p>'
        + F(r'\hat A_{ij}=\frac{c_{ij}}{\sum_kc_{ik}},\qquad \hat B_{jw}=\frac{c_{jw}}{\sum_vc_{jv}},\qquad\hat\pi_i=\frac{c_i}{\#\text{oraciones}}.')
        + '<p>Y, como siempre con conteos, se suaviza sumando ' + f(r'\alpha') + ' para no dar probabilidad cero a lo que no se vio.</p>')
    + deriv('Derivación: el algoritmo forward', '<p>La probabilidad de la oración es ' + f(r'p(x_{1:T})=\sum_{y_{1:T}}p(x_{1:T},y_{1:T})') + ', una suma de ' + f('K^T') + ' términos. Define ' + f(r'\alpha_t(j)=p(x_{1:t},\,y_t=j)') + '. Separando según la etiqueta anterior y usando que ' + f(r'x_t') + ' depende solo de ' + f(r'y_t') + ' e ' + f(r'y_t') + ' solo de ' + f(r'y_{t-1}') + ':</p>'
        + F(r'\alpha_1(j)=\pi_jB_{jx_1},\qquad \alpha_t(j)=\Big[\sum_i\alpha_{t-1}(i)A_{ij}\Big]B_{jx_t},\qquad p(x_{1:T})=\sum_j\alpha_T(j).')
        + '<p>Cada paso cuesta ' + f('K^2') + ' operaciones: ' + f(r'O(TK^2)') + ' en total. En forma matricial, ' + f(r'\alpha_t=(\alpha_{t-1}^\top A)\odot B_{:,x_t}') + '. Para oraciones largas los ' + f(r'\alpha') + ' se vuelven tan chicos que se redondean a cero: se trabaja con logaritmos y log-sum-exp, o se reescala en cada paso.</p>')
    + '<p>El algoritmo <b>backward</b> hace lo mismo desde el final, ' + f(r'\beta_t(i)=p(x_{t+1:T}\mid y_t=i)') + ', y juntos dan la probabilidad posterior de cada etiqueta en cada posición, ' + f(r'p(y_t=j\mid x)\propto\alpha_t(j)\beta_t(j)') + '. Sin datos etiquetados, el algoritmo de Baum–Welch (un caso de <a href="../generativos/#em">EM</a>) usa esas posteriores para estimar ' + f('A') + ' y ' + f('B') + '.</p>'
    + ojo('El HMM solo "ve" la palabra actual y la etiqueta anterior. No puede usar a la vez varias pistas solapadas (mayúscula inicial, sufijo "-mente", la palabra siguiente) sin romper su propia historia generativa. Para eso están los modelos discriminativos como el <a href="#ner">CRF</a>.'),
    demo(EST + """print('ejemplo:', entrenamiento[0])
print('etiquetas que siguen a SUST:', dict(zip(ETQ, A[ETQ.index('SUST')].round(3))))
print('p("rápido" | ADJ) =', B[ETQ.index('ADJ'), vocab.index('rápido')].round(3), '   p("rápido" | ADV) =', B[ETQ.index('ADV'), vocab.index('rápido')].round(3))""",
         'Un corpus sintético de 300 oraciones etiquetadas y el HMM estimado (con α = 0,1).'),
    Ej('<p>Estima la matriz de transición por máxima verosimilitud <b>sin suavizado</b>: cuenta los pares de etiquetas consecutivas y normaliza cada fila. Guarda la fila de ' + c('SUST') + ' (qué etiqueta sigue a un sustantivo).</p>',
       GEN + "K = len(ETQ)\nc = np.zeros((K, K))\nfor s in entrenamiento:\n    for (_, a), (_, b) in zip(s, s[1:]):\n        ...\nA_mv = ...\nresultado = A_mv[ETQ.index('SUST')]",
       GEN + "K = len(ETQ)\nc = np.zeros((K, K))\nfor s in entrenamiento:\n    for (_, a), (_, b) in zip(s, s[1:]):\n        c[ETQ.index(a), ETQ.index(b)] += 1\nA_mv = c / c.sum(axis=1, keepdims=True)\nresultado = A_mv[ETQ.index('SUST')]",
       'c[ETQ.index(a), ETQ.index(b)] += 1 y luego divide cada fila por su suma.', orden=True),
    Ej('<p>Implementa el algoritmo forward y comprueba que da lo mismo que sumar sobre las ' + f(r'6^5=7.776') + ' secuencias de etiquetas posibles para "el envío rápido llegó bien". Guarda ' + c('[p_forward, p_fuerza_bruta]') + '.</p>',
       EST + """import itertools
x = [vocab.index(w) for w in 'el envío rápido llegó bien'.split()]
alfa_t = pi * B[:, x[0]]
for t in range(1, len(x)):
    alfa_t = ...
p_forward = alfa_t.sum()
p_bruta = 0.0
for ys in itertools.product(range(len(ETQ)), repeat=len(x)):
    p = pi[ys[0]] * B[ys[0], x[0]]
    for t in range(1, len(x)):
        p *= A[ys[t - 1], ys[t]] * B[ys[t], x[t]]
    p_bruta += p
resultado = [p_forward, p_bruta]""",
       EST + """import itertools
x = [vocab.index(w) for w in 'el envío rápido llegó bien'.split()]
alfa_t = pi * B[:, x[0]]
for t in range(1, len(x)):
    alfa_t = (alfa_t @ A) * B[:, x[t]]
p_forward = alfa_t.sum()
p_bruta = 0.0
for ys in itertools.product(range(len(ETQ)), repeat=len(x)):
    p = pi[ys[0]] * B[ys[0], x[0]]
    for t in range(1, len(x)):
        p *= A[ys[t - 1], ys[t]] * B[ys[t], x[t]]
    p_bruta += p
resultado = [p_forward, p_bruta]""",
       'alfa_t = (alfa_t @ A) * B[:, x[t]]: suma sobre la etiqueta anterior y multiplica por la emisión.', orden=True, rt=1e-6),
    Ej('<p>Une las 100 oraciones de ' + c('corpus(100, 1)') + ' en una sola secuencia (unos 480 tokens). El forward directo se redondea a 0. Implementa el forward en <b>logaritmos</b> con ' + c('logsumexp') + ' y guarda ' + f(r'\log p(x)') + '.</p>',
       EST + """from scipy.special import logsumexp
x = [vocab.index(w) for s in corpus(100, 1) for w, _ in s]
a = pi * B[:, x[0]]
for t in range(1, len(x)):
    a = (a @ A) * B[:, x[t]]
print('forward directo:', a.sum())
lA, lB = np.log(A), np.log(B)
la = np.log(pi) + lB[:, x[0]]
for t in range(1, len(x)):
    la = ...
resultado = logsumexp(la)""",
       EST + """from scipy.special import logsumexp
x = [vocab.index(w) for s in corpus(100, 1) for w, _ in s]
a = pi * B[:, x[0]]
for t in range(1, len(x)):
    a = (a @ A) * B[:, x[t]]
print('forward directo:', a.sum())
lA, lB = np.log(A), np.log(B)
la = np.log(pi) + lB[:, x[0]]
for t in range(1, len(x)):
    la = logsumexp(la[:, None] + lA, axis=0) + lB[:, x[t]]
resultado = logsumexp(la)""",
       'la[:, None] + lA tiene en la fila i, columna j, log α(i) + log A(i, j); logsumexp sobre el eje 0 suma sobre i.', pkgs='scipy'),
    propuestos([
        ('En un corpus, la etiqueta DET aparece 1.000 veces seguida de: SUST 800, ADJ 150, otras 50. ¿Cuánto vale ' + f(r'\hat A_{\text{DET},\text{SUST}}') + '? ¿Y con suavizado ' + f(r'\alpha=1') + ' si hay 12 etiquetas?',
         f(r'800/1000=0{,}8') + '. Suavizado: ' + f(r'(800+1)/(1000+12)\approx0{,}7915') + '.'),
        ('¿Cuántas operaciones necesita el forward para una oración de 30 tokens con las 45 etiquetas del Penn Treebank? Compáralo con la suma directa.',
         f(r'TK^2=30\cdot45^2=60.750') + ' operaciones contra ' + f(r'45^{30}\approx4\cdot10^{49}') + ' secuencias.'),
        ('Muestra que ' + f(r'\sum_j\alpha_t(j)\beta_t(j)=p(x_{1:T})') + ' para cualquier ' + f('t') + '.',
         f(r'\alpha_t(j)\beta_t(j)=p(x_{1:t},y_t=j)\,p(x_{t+1:T}\mid y_t=j)=p(x_{1:T},y_t=j)') + ', porque dado ' + f(r'y_t') + ' el futuro no depende del pasado. Sumando sobre ' + f('j') + ' queda ' + f(r'p(x_{1:T})') + '.'),
    ]),
    check([
        ('¿Qué dos supuestos hace un HMM?', 'Que cada etiqueta depende solo de la anterior y que cada palabra depende solo de su etiqueta.'),
        ('¿Qué calcula el algoritmo forward?', 'La probabilidad de la oración, sumando sobre todas las secuencias de etiquetas, en tiempo lineal en el largo.'),
        ('¿Por qué se usa logaritmo en secuencias largas?', 'Porque el producto de cientos de probabilidades se redondea a cero en punto flotante.'),
    ]),
])

# ============================================================ 6 Viterbi
VIT = EST + """lpi, lA, lB = np.log(pi), np.log(A), np.log(B)
"""
viterbi = Lec('viterbi', 'El algoritmo de Viterbi', 'La mejor secuencia de etiquetas con programación dinámica, derivada desde el principio de optimalidad', 'Intermedio', [
    ideas('Para etiquetar se busca ' + f(r'\hat y=\arg\max_y p(y\mid x)=\arg\max_y p(x,y)') + ': la secuencia completa más probable.',
          '<b>Viterbi</b> es el forward con un máximo en vez de una suma, y guarda de dónde vino cada máximo para reconstruir el camino.',
          'Cuesta ' + f(r'O(TK^2)') + ' en tiempo y ' + f('O(TK)') + ' en memoria, y encuentra el óptimo exacto, no una aproximación.'),
    formula('Recursión de Viterbi (en logaritmos)', r'\delta_1(j)=\log\pi_j+\log B_{jx_1},\qquad \delta_t(j)=\max_i\big[\delta_{t-1}(i)+\log A_{ij}\big]+\log B_{jx_t},\qquad \psi_t(j)=\arg\max_i\big[\delta_{t-1}(i)+\log A_{ij}\big]',
            'δ_t(j): log-probabilidad del mejor camino que termina en la etiqueta j en la posición t. ψ: el puntero hacia atrás.')
    + deriv('Derivación: por qué basta guardar un número por etiqueta', '<p>La log-probabilidad conjunta es una suma de términos locales: ' + f(r'\log p(x,y)=\log\pi_{y_1}+\log B_{y_1x_1}+\sum_{t\ge2}\big[\log A_{y_{t-1}y_t}+\log B_{y_tx_t}\big]') + '. '
        'Sea ' + f(r'y^*_{1:t}') + ' el mejor camino que termina en ' + f(r'y_t=j') + '. Su prefijo ' + f(r'y^*_{1:t-1}') + ' tiene que ser el mejor camino que termina en ' + f(r'y^*_{t-1}') + ': si hubiera uno mejor con el mismo final, cambiándolo se mejoraría el camino completo, porque los términos desde ' + f('t') + ' en adelante solo dependen de ' + f(r'y_{t-1}') + ' (principio de optimalidad de Bellman). Por lo tanto</p>'
        + F(r'\delta_t(j)=\max_{y_{1:t-1}}\log p(x_{1:t},y_{1:t-1},y_t=j)=\max_i\Big[\underbrace{\delta_{t-1}(i)}_{\text{mejor hasta }i}+\log A_{ij}\Big]+\log B_{jx_t}.')
        + '<p>Al final, ' + f(r'\hat y_T=\arg\max_j\delta_T(j)') + ' y se retrocede con ' + f(r'\hat y_{t-1}=\psi_t(\hat y_t)') + '. Es programación dinámica, como en el problema del camino más corto: un grafo de ' + f('T') + ' columnas con ' + f('K') + ' nodos cada una, donde el peso de cada arco es una log-probabilidad y se busca el camino de mayor peso.</p>')
    + receta('Viterbi paso a paso', ['Inicializa ' + f(r'\delta_1') + ' con la priori y la emisión de la primera palabra.', 'Para cada posición, arma la matriz ' + f(r'\delta_{t-1}(i)+\log A_{ij}') + ' (' + f('K\\times K') + '), guarda el argmax por columna en ' + f(r'\psi_t') + ' y el máximo más la emisión en ' + f(r'\delta_t') + '.',
        'Elige la mejor etiqueta final y sigue los punteros hacia atrás.', 'Da vuelta la lista.'])
    + '<p><b>Viterbi o posteriores.</b> Elegir en cada posición la etiqueta con mayor ' + f(r'p(y_t\mid x)') + ' (decodificación posterior, con forward-backward) maximiza el número esperado de etiquetas correctas, pero puede armar una secuencia imposible (con una transición de probabilidad cero). Viterbi maximiza la probabilidad de la secuencia completa y siempre da una secuencia válida.</p>'
    + ojo('Las palabras que no aparecen en el entrenamiento tienen emisión cero (o solo el suavizado) en todas las etiquetas, y entonces solo deciden las transiciones. La práctica estándar es reemplazar las palabras raras del entrenamiento por clases como "<i>desconocida con mayúscula</i>" o "<i>desconocida terminada en -mente</i>" y estimar sus emisiones: lo haces en el laboratorio.'),
    demo(VIT + """x = [vocab.index(w) for w in 'el envío rápido llegó bien'.split()]
d = lpi + lB[:, x[0]]
for t in range(1, len(x)):
    d = (d[:, None] + lA).max(axis=0) + lB[:, x[t]]
    print('t =', t, ' mejor log-prob por etiqueta:', dict(zip(ETQ, d.round(1))))""",
         'Los valores δ_t de Viterbi para una oración (sin reconstruir todavía el camino).'),
    Ej('<p>Completa Viterbi con punteros hacia atrás y etiqueta las dos oraciones. Guarda las dos listas de etiquetas concatenadas. Fíjate en "rápido".</p>',
       VIT + """def viterbi_tags(palabras):
    x = [vocab.index(w) for w in palabras]
    T, K = len(x), len(ETQ)
    d = lpi + lB[:, x[0]]
    psi = np.zeros((T, K), int)
    for t in range(1, T):
        cand = d[:, None] + lA                     # cand[i, j] = δ(i) + log A(i, j)
        psi[t] = ...
        d = ...
    camino = [int(d.argmax())]
    for t in range(T - 1, 0, -1):
        camino.append(int(psi[t, camino[-1]]))
    return [ETQ[k] for k in camino[::-1]]
resultado = viterbi_tags('el envío rápido llegó bien'.split()) + viterbi_tags('el cable llegó rápido'.split())""",
       VIT + """def viterbi_tags(palabras):
    x = [vocab.index(w) for w in palabras]
    T, K = len(x), len(ETQ)
    d = lpi + lB[:, x[0]]
    psi = np.zeros((T, K), int)
    for t in range(1, T):
        cand = d[:, None] + lA                     # cand[i, j] = δ(i) + log A(i, j)
        psi[t] = cand.argmax(axis=0)
        d = cand.max(axis=0) + lB[:, x[t]]
    camino = [int(d.argmax())]
    for t in range(T - 1, 0, -1):
        camino.append(int(psi[t, camino[-1]]))
    return [ETQ[k] for k in camino[::-1]]
resultado = viterbi_tags('el envío rápido llegó bien'.split()) + viterbi_tags('el cable llegó rápido'.split())""",
       'psi[t] = cand.argmax(axis=0) y d = cand.max(axis=0) + lB[:, x[t]].', orden=True),
    Ej('<p>Comprueba que Viterbi encuentra el óptimo: calcula la log-probabilidad del mejor camino con Viterbi (' + f(r'\max_j\delta_T(j)') + ') y por fuerza bruta sobre las ' + f('6^5') + ' secuencias. Guarda ' + c('[viterbi, fuerza_bruta]') + '.</p>',
       VIT + """import itertools
x = [vocab.index(w) for w in 'el envío rápido llegó bien'.split()]
d = lpi + lB[:, x[0]]
for t in range(1, len(x)):
    d = ...
mejor_bruta = -np.inf
for ys in itertools.product(range(len(ETQ)), repeat=len(x)):
    lp = lpi[ys[0]] + lB[ys[0], x[0]] + sum(lA[ys[t - 1], ys[t]] + lB[ys[t], x[t]] for t in range(1, len(x)))
    mejor_bruta = max(mejor_bruta, lp)
resultado = [d.max(), mejor_bruta]""",
       VIT + """import itertools
x = [vocab.index(w) for w in 'el envío rápido llegó bien'.split()]
d = lpi + lB[:, x[0]]
for t in range(1, len(x)):
    d = (d[:, None] + lA).max(axis=0) + lB[:, x[t]]
mejor_bruta = -np.inf
for ys in itertools.product(range(len(ETQ)), repeat=len(x)):
    lp = lpi[ys[0]] + lB[ys[0], x[0]] + sum(lA[ys[t - 1], ys[t]] + lB[ys[t], x[t]] for t in range(1, len(x)))
    mejor_bruta = max(mejor_bruta, lp)
resultado = [d.max(), mejor_bruta]""",
       'La misma recursión del ejemplo: d = (d[:, None] + lA).max(axis=0) + lB[:, x[t]].', orden=True),
    Ej('<p>Compara con la línea base que da a cada palabra su etiqueta más frecuente en el entrenamiento. Etiqueta las 200 oraciones de ' + c('corpus(200, 5)') + ' con ambos métodos y guarda ' + c('[exactitud_base, exactitud_viterbi]') + ' por token.</p>',
       VIT + """from collections import Counter, defaultdict
cuenta = defaultdict(Counter)
for s in entrenamiento:
    for w, e in s:
        cuenta[w][e] += 1
mas_frecuente = {w: c.most_common(1)[0][0] for w, c in cuenta.items()}
def viterbi_tags(palabras):
    x = [vocab.index(w) for w in palabras]
    d = lpi + lB[:, x[0]]
    psi = np.zeros((len(x), len(ETQ)), int)
    for t in range(1, len(x)):
        cand = d[:, None] + lA
        psi[t] = cand.argmax(axis=0); d = cand.max(axis=0) + lB[:, x[t]]
    camino = [int(d.argmax())]
    for t in range(len(x) - 1, 0, -1):
        camino.append(int(psi[t, camino[-1]]))
    return [ETQ[k] for k in camino[::-1]]
prueba = corpus(200, 5)
ok_base = ok_vit = n = 0
for s in prueba:
    palabras, reales = [w for w, _ in s], [e for _, e in s]
    base = ...
    vit = viterbi_tags(palabras)
    ok_base += sum(a == b for a, b in zip(base, reales))
    ok_vit += sum(a == b for a, b in zip(vit, reales))
    n += len(s)
resultado = [ok_base / n, ok_vit / n]""",
       VIT + """from collections import Counter, defaultdict
cuenta = defaultdict(Counter)
for s in entrenamiento:
    for w, e in s:
        cuenta[w][e] += 1
mas_frecuente = {w: c.most_common(1)[0][0] for w, c in cuenta.items()}
def viterbi_tags(palabras):
    x = [vocab.index(w) for w in palabras]
    d = lpi + lB[:, x[0]]
    psi = np.zeros((len(x), len(ETQ)), int)
    for t in range(1, len(x)):
        cand = d[:, None] + lA
        psi[t] = cand.argmax(axis=0); d = cand.max(axis=0) + lB[:, x[t]]
    camino = [int(d.argmax())]
    for t in range(len(x) - 1, 0, -1):
        camino.append(int(psi[t, camino[-1]]))
    return [ETQ[k] for k in camino[::-1]]
prueba = corpus(200, 5)
ok_base = ok_vit = n = 0
for s in prueba:
    palabras, reales = [w for w, _ in s], [e for _, e in s]
    base = [mas_frecuente[w] for w in palabras]
    vit = viterbi_tags(palabras)
    ok_base += sum(a == b for a, b in zip(base, reales))
    ok_vit += sum(a == b for a, b in zip(vit, reales))
    n += len(s)
resultado = [ok_base / n, ok_vit / n]""",
       'base = [mas_frecuente[w] for w in palabras]. La base se equivoca justo con "rápido" cuando es adjetivo.', orden=True),
    propuestos([
        ('Viterbi a mano. Dos etiquetas N y V; ' + f(r'\pi=(0{,}6;\ 0{,}4)') + '; ' + f(r'A=\begin{pmatrix}0{,}3&0{,}7\\0{,}8&0{,}2\end{pmatrix}') + ' (filas: desde N, desde V); emisiones de la palabra "corre": N 0,1, V 0,6; de "perro": N 0,5, V 0,1. Etiqueta "perro corre" sin logaritmos.',
         f(r'\delta_1=(0{,}6\cdot0{,}5;\ 0{,}4\cdot0{,}1)=(0{,}30;\ 0{,}04)') + '. Para ' + f('t=2') + ': N: ' + f(r'\max(0{,}30\cdot0{,}3;\ 0{,}04\cdot0{,}8)\cdot0{,}1=0{,}009') + ' (viene de N); V: ' + f(r'\max(0{,}30\cdot0{,}7;\ 0{,}04\cdot0{,}2)\cdot0{,}6=0{,}126') + ' (viene de N). Gana V y viene de N: "perro/N corre/V", con probabilidad conjunta 0,126.'),
        ('¿Por qué no basta elegir, palabra por palabra, la etiqueta con mayor ' + f(r'\delta_t(j)') + '?',
         'Porque ' + f(r'\delta_t') + ' es el mejor camino que termina en ' + f('j') + ' en ' + f('t') + ', pero el camino óptimo completo puede pasar por otra etiqueta en ' + f('t') + ' si eso permite transiciones mejores después. Solo al final se elige el máximo y se retrocede.'),
        ('Construye un ejemplo de dos posiciones y tres etiquetas (A, B, C) en que la decodificación posterior arme una secuencia con probabilidad cero, y di qué elige Viterbi.',
         'Probabilidades conjuntas dadas las palabras: (B, B) 0,20; (B, C) 0,20; (A, A) 0,32; (C, A) 0,28; las demás 0 (en particular B → A está prohibida). Marginales en la posición 1: A 0,32, B 0,40, C 0,28: gana B. En la posición 2: A 0,60, B 0,20, C 0,20: gana A. La posterior arma (B, A), de probabilidad 0. Viterbi elige la secuencia más probable, (A, A) con 0,32.'),
    ]),
    check([
        ('¿En qué se diferencia Viterbi del forward?', 'Usa máximo en vez de suma y guarda punteros para reconstruir el mejor camino.'),
        ('¿Por qué Viterbi encuentra el óptimo exacto?', 'Por el principio de optimalidad: el prefijo de un camino óptimo es óptimo para su propio final, y la puntuación es una suma de términos locales.'),
        ('¿Qué decide la etiqueta de una palabra nunca vista?', 'Casi solo las transiciones desde y hacia sus vecinas, salvo que se modelen clases de palabras desconocidas.'),
    ]),
])

# ============================================================ 7 Entidades y CRF
TRAMOS = """def tramos(etiquetas):
    \"\"\"Convierte etiquetas BIO en tramos (tipo, inicio, fin) con fin exclusivo. Un I- sin B- antes abre un tramo nuevo.\"\"\"
    out, ini, tipo = [], None, None
    for i, e in enumerate(list(etiquetas) + ['O']):
        if ini is not None and (e == 'O' or e.startswith('B-') or e[2:] != tipo):
            out.append((tipo, ini, i)); ini = None
        if e != 'O' and ini is None:
            ini, tipo = i, e[2:]
    return out
"""
ner = Lec('ner', 'Reconocimiento de entidades y campos aleatorios condicionales', 'Entidades con el esquema BIO, evaluación por entidad, de HMM a CRF y el gradiente "observado menos esperado"', 'Avanzado', [
    ideas('Reconocer entidades (NER) es encontrar tramos de texto que nombran personas, lugares, organizaciones, fechas o montos. Se reduce a etiquetar tokens con el esquema <b>BIO</b>: B- inicia una entidad, I- la continúa, O está fuera (Ramshaw y Marcus, 1995).',
          'Se evalúa <b>por entidad</b>, con coincidencia exacta de tipo y límites, no por token: "Puerto" bien y "Montt" mal es una entidad perdida (convención de CoNLL-2003).',
          'Un <b>CRF</b> de cadena lineal (Lafferty, McCallum y Pereira, 2001) modela ' + f(r'p(y\mid x)') + ' directamente con variables arbitrarias de toda la oración, y se decodifica con el mismo Viterbi.',
          'Su gradiente es <b>conteo observado menos conteo esperado</b> de cada variable, y el esperado se calcula con forward-backward.'),
    '<p>Ejemplo: "Camila Rojas trabaja en Clínica Los Andes en Puerto Montt" se etiqueta '
    + c('B-PER I-PER O O B-ORG I-ORG I-ORG O B-LOC I-LOC') + '. Con ' + f('E') + ' tipos hay ' + f('2E+1') + ' etiquetas, y algunas transiciones son inválidas (O → I-PER).</p>'
    + '<h3>Por qué un modelo discriminativo</h3><p>Las mejores pistas para una entidad se solapan: la palabra, si empieza con mayúscula, su sufijo, la palabra anterior ("en" antes de un lugar), si está en una lista de lugares (<i>gazetteer</i>). '
      'Un HMM tendría que modelar cómo se generan todas a la vez. Un modelo condicional no modela ' + f('x') + ': solo usa sus variables. Los <b>MEMM</b> (McCallum y coautores, 2000) normalizan en cada paso, ' + f(r'p(y_t\mid y_{t-1},x)') + ', y sufren de <i>sesgo de etiqueta</i>: un estado con pocas salidas posibles pasa la probabilidad completa aunque la observación no calce. El CRF normaliza una sola vez sobre la secuencia entera.</p>'
    + formula('CRF de cadena lineal', r'p_w(y\mid x)=\frac{1}{Z_w(x)}\exp\Big(\sum_{t=1}^{T}w^\top\phi(y_{t-1},y_t,x,t)\Big),\qquad Z_w(x)=\sum_{y^{\prime}}\exp\Big(\sum_tw^\top\phi(y^{\prime}_{t-1},y^{\prime}_t,x,t)\Big)',
              'φ: variables como "la palabra t es «en» y y_t = O", "la palabra t empieza con mayúscula y y_t = B-LOC", "y_(t−1) = B-PER e y_t = I-PER".')
    + deriv('Derivación: el gradiente de la log-verosimilitud', '<p>Con ' + f(r'\Phi(x,y)=\sum_t\phi(y_{t-1},y_t,x,t)') + ', ' + f(r'\log p_w(y\mid x)=w^\top\Phi(x,y)-\log Z_w(x)') + '. Derivando el log de la suma:</p>'
        + F(r"\nabla_w\log Z_w(x)=\frac{1}{Z_w(x)}\sum_{y^{\prime}}e^{w^\top\Phi(x,y^{\prime})}\Phi(x,y^{\prime})=\mathbb E_{y^{\prime}\sim p_w(\cdot\mid x)}\big[\Phi(x,y^{\prime})\big],")
        + F(r"\nabla_w\log p_w(y\mid x)=\underbrace{\Phi(x,y)}_{\text{observado}}-\underbrace{\mathbb E_{p_w}\big[\Phi(x,y^{\prime})\big]}_{\text{esperado por el modelo}}.")
        + '<p>En el óptimo, el modelo predice en promedio tantas veces cada variable como aparece en los datos. La esperanza parece una suma sobre ' + f('K^T') + ' secuencias, pero cada ' + f(r'\phi') + ' depende solo de un par ' + f(r'(y_{t-1},y_t)') + ', así que bastan las marginales de pares, que da forward-backward. ' + f(r'\log Z') + ' sale del forward con puntajes en vez de probabilidades. La log-verosimilitud es cóncava (es log-lineal): se agrega L2 y se optimiza con L-BFGS o SGD.</p>')
    + '<p>Hoy las variables las aprende una red: BiLSTM-CRF (Lample y coautores, 2016) o un transformer ajustado con etiquetas BIO (ver <a href="../llm/#alinear">ajuste fino</a>), a veces con una capa CRF encima para respetar las transiciones válidas.</p>'
    + ojo('El tokenizador de subpalabras de los transformers parte "Valparaíso" en varios trozos: hay que decidir qué etiqueta lleva cada trozo (lo usual es etiquetar el primero y entrenar ignorando el resto) y volver a juntar las palabras antes de evaluar por entidad.'),
    demo(TRAMOS + """etq = ['B-PER', 'I-PER', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'B-LOC', 'I-LOC']
palabras = 'Camila Rojas trabaja en Clínica Los Andes en Puerto Montt'.split()
for tipo, i, j in tramos(etq):
    print(tipo, '→', ' '.join(palabras[i:j]))""", 'De etiquetas BIO a entidades.'),
    Ej('<p>Escribe ' + c('tramos') + ' (de BIO a tramos ' + c('(tipo, inicio, fin)') + ', fin exclusivo; un I- sin B- anterior, o de otro tipo, abre un tramo nuevo) y guarda los tramos de la secuencia como textos ' + c("'TIPO:inicio-fin'") + '.</p>',
       "def tramos(etiquetas):\n    out, ini, tipo = [], None, None\n    for i, e in enumerate(list(etiquetas) + ['O']):      # una O al final cierra el último tramo\n        if ini is not None and (e == 'O' or e.startswith('B-') or e[2:] != tipo):\n            ...\n        if e != 'O' and ini is None:\n            ...\n    return out\netq = ['B-PER', 'I-PER', 'O', 'B-LOC', 'O', 'I-ORG', 'I-ORG', 'B-PER', 'B-PER']\nresultado = [f'{t}:{i}-{j}' for t, i, j in tramos(etq)]",
       "def tramos(etiquetas):\n    out, ini, tipo = [], None, None\n    for i, e in enumerate(list(etiquetas) + ['O']):      # una O al final cierra el último tramo\n        if ini is not None and (e == 'O' or e.startswith('B-') or e[2:] != tipo):\n            out.append((tipo, ini, i)); ini = None\n        if e != 'O' and ini is None:\n            ini, tipo = i, e[2:]\n    return out\netq = ['B-PER', 'I-PER', 'O', 'B-LOC', 'O', 'I-ORG', 'I-ORG', 'B-PER', 'B-PER']\nresultado = [f'{t}:{i}-{j}' for t, i, j in tramos(etq)]",
       'Al cerrar: out.append((tipo, ini, i)) y ini = None. Al abrir: ini, tipo = i, e[2:].', orden=True),
    Ej('<p>Evaluación por entidad: con las etiquetas reales y predichas de tres oraciones, cuenta los tramos que coinciden exactamente (tipo y límites), los predichos que sobran y los reales que faltan. Guarda ' + c('[precision, recall, F1]') + '.</p>',
       TRAMOS + """reales = [['B-PER', 'I-PER', 'O', 'O', 'B-LOC'], ['B-ORG', 'I-ORG', 'O', 'B-PER'], ['O', 'B-LOC', 'I-LOC', 'O']]
predichas = [['B-PER', 'I-PER', 'O', 'O', 'B-ORG'], ['B-ORG', 'O', 'O', 'B-PER'], ['O', 'B-LOC', 'I-LOC', 'O']]
tp = fp = fn = 0
for r_, p_ in zip(reales, predichas):
    g, q = set(tramos(r_)), set(tramos(p_))
    tp += ...
    fp += ...
    fn += ...
P, R = tp / (tp + fp), tp / (tp + fn)
resultado = [P, R, 2 * P * R / (P + R)]""",
       TRAMOS + """reales = [['B-PER', 'I-PER', 'O', 'O', 'B-LOC'], ['B-ORG', 'I-ORG', 'O', 'B-PER'], ['O', 'B-LOC', 'I-LOC', 'O']]
predichas = [['B-PER', 'I-PER', 'O', 'O', 'B-ORG'], ['B-ORG', 'O', 'O', 'B-PER'], ['O', 'B-LOC', 'I-LOC', 'O']]
tp = fp = fn = 0
for r_, p_ in zip(reales, predichas):
    g, q = set(tramos(r_)), set(tramos(p_))
    tp += len(g & q)
    fp += len(q - g)
    fn += len(g - q)
P, R = tp / (tp + fp), tp / (tp + fn)
resultado = [P, R, 2 * P * R / (P + R)]""",
       'Intersección de conjuntos para los aciertos; diferencias para los que sobran y faltan. Ojo: "B-ORG O" no es "B-ORG I-ORG".', orden=True),
    Ej('<p>Un CRF diminuto: 3 etiquetas (O, B, I), 4 tokens, puntajes unarios ' + c('U[t, j]') + ' y de transición ' + c('Tr[i, j]') + ' ya calculados. Obtén ' + f(r'\log Z(x)') + ' con el forward en logaritmos, compruébalo por fuerza bruta (81 secuencias) y calcula ' + f(r'p(y\mid x)') + ' para ' + f('y=(B, I, O, O)') + '. Guarda ' + c('[logZ_forward, logZ_bruta, p_y]') + '.</p>',
       """import itertools
from scipy.special import logsumexp
rng = np.random.default_rng(0)
U = rng.normal(0, 1, (4, 3))                       # puntaje de la etiqueta j en el token t (vendría de w·φ)
Tr = rng.normal(0, 1, (3, 3)); Tr[0, 2] = -10.0    # O → I casi prohibido
def puntaje(ys):
    return sum(U[t, ys[t]] for t in range(4)) + sum(Tr[ys[t - 1], ys[t]] for t in range(1, 4))
la = U[0].copy()
for t in range(1, 4):
    la = ...
logZ = logsumexp(la)
logZ_bruta = logsumexp([puntaje(ys) for ys in itertools.product(range(3), repeat=4)])
y = (1, 2, 0, 0)
resultado = [logZ, logZ_bruta, np.exp(puntaje(y) - logZ)]""",
       """import itertools
from scipy.special import logsumexp
rng = np.random.default_rng(0)
U = rng.normal(0, 1, (4, 3))                       # puntaje de la etiqueta j en el token t (vendría de w·φ)
Tr = rng.normal(0, 1, (3, 3)); Tr[0, 2] = -10.0    # O → I casi prohibido
def puntaje(ys):
    return sum(U[t, ys[t]] for t in range(4)) + sum(Tr[ys[t - 1], ys[t]] for t in range(1, 4))
la = U[0].copy()
for t in range(1, 4):
    la = logsumexp(la[:, None] + Tr, axis=0) + U[t]
logZ = logsumexp(la)
logZ_bruta = logsumexp([puntaje(ys) for ys in itertools.product(range(3), repeat=4)])
y = (1, 2, 0, 0)
resultado = [logZ, logZ_bruta, np.exp(puntaje(y) - logZ)]""",
       'Es el forward del HMM con puntajes: la = logsumexp(la[:, None] + Tr, axis=0) + U[t].', orden=True, pkgs='scipy'),
    propuestos([
        ('Escribe las etiquetas BIO de "Ayer Tomás Soto visitó Viña del Mar con Javiera" y lista sus entidades.',
         c('O B-PER I-PER O B-LOC I-LOC I-LOC O B-PER') + '. Entidades: PER "Tomás Soto", LOC "Viña del Mar", PER "Javiera".'),
        ('Un sistema predice "Puerto" como B-LOC y "Montt" como O en "viajó a Puerto Montt". ¿Cuántos verdaderos positivos, falsos positivos y falsos negativos cuenta la evaluación por entidad? ¿Y la exactitud por token?',
         'Por entidad: el tramo predicho "Puerto" no coincide con "Puerto Montt": 0 VP, 1 FP, 1 FN. Por token, 3 de 4 correctos (75 %). La evaluación por entidad es más exigente y más fiel a lo que importa.'),
        ('Muestra que la log-verosimilitud condicional de un CRF es cóncava en ' + f('w') + '.',
         f(r'\log p_w(y\mid x)=w^\top\Phi(x,y)-\log Z_w(x)') + '. El primer término es lineal. La hessiana de ' + f(r'\log Z_w') + ' es la matriz de covarianza de ' + f(r'\Phi(x,y^{\prime})') + ' bajo ' + f(r'p_w') + ', que es semidefinida positiva; así ' + f(r'-\log Z_w') + ' es cóncava y la suma también.'),
    ]),
    check([
        ('¿Qué indica una etiqueta I-LOC?', 'Que el token continúa una entidad de tipo lugar empezada antes.'),
        ('¿Por qué un CRF puede usar variables solapadas y un HMM no?', 'Porque el CRF modela p(y | x) y no necesita explicar cómo se generan las palabras; el HMM sí modela p(x | y).'),
        ('¿Qué significa que el gradiente sea observado menos esperado?', 'Que el modelo ajusta los pesos hasta que el número esperado de veces que se activa cada variable coincide con el observado en los datos.'),
    ]),
])

# ============================================================ 8 Modelos de temas
LDA = """rng = np.random.default_rng(0)
VOC = ['envío', 'despacho', 'demora', 'courier', 'llegó',                  # tema 0: envío
       'calidad', 'material', 'roto', 'resistente', 'terminación',        # tema 1: calidad
       'precio', 'caro', 'barato', 'oferta', 'descuento']                 # tema 2: precio
K, V, D, L = 3, len(VOC), 300, 40
phi = np.full((K, V), 0.01)
for k in range(K):
    phi[k, 5 * k:5 * k + 5] = 1.0
phi /= phi.sum(axis=1, keepdims=True)                                     # cada tema: una distribución sobre palabras
"""
temas = Lec('temas', 'Modelos de temas: NMF y LDA', 'Descubrir de qué hablan muchos documentos sin etiquetas: factorización no negativa derivada y el modelo generativo de LDA', 'Avanzado', [
    ideas('Un <b>tema</b> es una distribución sobre palabras ("envío, demora, courier"). Cada documento mezcla unos pocos temas.',
          '<b>NMF</b> aproxima la matriz documentos × palabras por ' + f(r'V\approx WH') + ' con ' + f(r'W,H\ge0') + ': las filas de ' + f('H') + ' son temas y las de ' + f('W') + ' cuánto de cada tema tiene cada documento. Las actualizaciones multiplicativas de Lee y Seung salen del gradiente con un paso elegido.',
          '<b>LDA</b> (Blei, Ng y Jordan, 2003) es un modelo generativo: proporciones de temas ' + f(r'\theta_d\sim\mathrm{Dir}(\alpha)') + ', para cada palabra un tema ' + f(r'z\sim\theta_d') + ' y una palabra ' + f(r'w\sim\phi_z') + '.',
          'Los temas no vienen con nombre ni garantía: hay que elegir ' + f('K') + ', mirar las palabras principales y validar con personas.'),
    formula('NMF con error cuadrático y sus actualizaciones', r'\min_{W,H\ge0}\ \tfrac12\lVert V-WH\rVert_F^2,\qquad H\leftarrow H\odot\frac{W^\top V}{W^\top WH},\qquad W\leftarrow W\odot\frac{VH^\top}{WHH^\top}',
            'La multiplicación ⊙ y la división son elemento a elemento. Se suma un ε chico al denominador.')
    + deriv('Derivación: de dónde salen las actualizaciones multiplicativas', '<p>El gradiente respecto de ' + f('H') + ' es ' + f(r'\nabla_H=W^\top WH-W^\top V') + '. Un paso de gradiente con una tasa distinta para cada entrada, ' + f(r'\eta_{kj}=H_{kj}/(W^\top WH)_{kj}') + ', da</p>'
        + F(r'H_{kj}-\eta_{kj}\big[(W^\top WH)_{kj}-(W^\top V)_{kj}\big]=H_{kj}-H_{kj}+H_{kj}\frac{(W^\top V)_{kj}}{(W^\top WH)_{kj}}=H_{kj}\frac{(W^\top V)_{kj}}{(W^\top WH)_{kj}}.')
        + '<p>Como todo es no negativo, ' + f('H') + ' sigue siendo no negativa sin proyectar, y Lee y Seung (2001) demostraron que el error nunca sube. Un punto fijo con ' + f(r'H_{kj}>0') + ' cumple ' + f(r'(W^\top V)_{kj}=(W^\top WH)_{kj}') + ', es decir gradiente cero en esa coordenada (condición de KKT). Igual para ' + f('W') + ' por simetría. La no negatividad obliga a explicar cada documento <b>sumando</b> partes, y por eso los temas salen interpretables (Lee y Seung, 1999).</p>')
    + '<h3>LDA</h3>' + receta('La historia generativa de LDA', ['Para cada tema ' + f('k') + ': ' + f(r'\phi_k\sim\mathrm{Dir}(\beta)') + ' (palabras del tema).', 'Para cada documento ' + f('d') + ': ' + f(r'\theta_d\sim\mathrm{Dir}(\alpha)') + ' (mezcla de temas).',
        'Para cada posición: ' + f(r'z\sim\text{Categórica}(\theta_d)') + ' y ' + f(r'w\sim\text{Categórica}(\phi_z)') + '.'])
    + '<p>Con ' + f(r'\alpha<1') + ' cada documento usa pocos temas. Inferir ' + f(r'\theta') + ' y ' + f(r'\phi') + ' se hace con inferencia variacional (el artículo original) o con muestreo de Gibbs colapsado (Griffiths y Steyvers, 2004), que integra ' + f(r'\theta') + ' y ' + f(r'\phi') + ' y sortea el tema de cada palabra dado el resto:</p>'
    + formula('Condicional del Gibbs colapsado', r'p(z_i=k\mid z_{-i},w)\ \propto\ \big(n_{dk}^{-i}+\alpha\big)\,\frac{n_{kw}^{-i}+\beta}{n_{k}^{-i}+V\beta}',
              'n_dk: palabras del documento d asignadas al tema k; n_kw: veces que la palabra w está asignada a k en todo el corpus; n_k: total del tema k. El superíndice −i: sin contar la palabra que se sortea.')
    + ojo('Elegir ' + f('K') + ' por la verosimilitud en datos de prueba suele preferir más temas de los que una persona encuentra útiles (Chang y coautores, 2009). Se combinan medidas de coherencia (qué tanto coaparecen las palabras principales de cada tema) con revisión humana. Y los temas reflejan lo que hay en el corpus: en las reseñas sintéticas del sitio, NMF encuentra las <b>plantillas</b> de frases, no las categorías de producto.'),
    demo("""r = pd.read_csv('resenas.csv')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
vec = TfidfVectorizer(min_df=5)
M = vec.fit_transform(r['texto'])
nmf = NMF(n_components=5, init='nndsvd', max_iter=400, random_state=0).fit(M)
voc = vec.get_feature_names_out()
for k, fila in enumerate(nmf.components_):
    print('tema', k, ':', ', '.join(voc[np.argsort(-fila)[:6]]))""", 'NMF sobre las reseñas: los temas son las frases de las plantillas.', pkgs='scikit-learn'),
    Ej('<p>Genera un corpus con la historia de LDA: para cada uno de los 300 documentos sortea ' + f(r'\theta_d\sim\mathrm{Dir}(0{,}3)') + ', luego los temas de sus 40 palabras y luego cada palabra. Guarda cuántas veces aparece cada palabra del vocabulario en todo el corpus.</p>',
       LDA + """N = np.zeros((D, V))                     # conteos documento × palabra
for d in range(D):
    theta = rng.dirichlet(np.full(K, 0.3))
    z = rng.choice(K, size=L, p=theta)
    w = ...                              # una palabra por posición, sorteada desde phi[z]
    np.add.at(N[d], w, 1)
resultado = N.sum(axis=0)""",
       LDA + """N = np.zeros((D, V))                     # conteos documento × palabra
for d in range(D):
    theta = rng.dirichlet(np.full(K, 0.3))
    z = rng.choice(K, size=L, p=theta)
    w = np.array([rng.choice(V, p=phi[k]) for k in z])   # una palabra por posición, sorteada desde phi[z]
    np.add.at(N[d], w, 1)
resultado = N.sum(axis=0)""",
       'w = np.array([rng.choice(V, p=phi[k]) for k in z]): respeta ese orden de sorteo.', orden=True),
    Ej('<p>Recupera los temas con NMF. Sobre el corpus generado (' + f('300\\times15') + '), corre 300 iteraciones de las actualizaciones multiplicativas con ' + f('K=3') + ' (partida ' + c('np.random.default_rng(1).random') + ', primero ' + c('W') + ' y después ' + c('H') + '). Guarda ' + c('[error_final, pureza]') + ', con la pureza = fracción de las 5 palabras principales de cada tema que pertenecen al mismo bloque verdadero.</p>',
       LDA + """N = np.zeros((D, V))
for d in range(D):
    theta = rng.dirichlet(np.full(K, 0.3))
    z = rng.choice(K, size=L, p=theta)
    w = np.array([rng.choice(V, p=phi[k]) for k in z])
    np.add.at(N[d], w, 1)
r1 = np.random.default_rng(1)
W, H = r1.random((D, K)), r1.random((K, V))
eps = 1e-10
for _ in range(300):
    H *= ...
    W *= ...
error = np.linalg.norm(N - W @ H)
bloques = [np.bincount(np.argsort(-H[k])[:5] // 5, minlength=3).max() for k in range(K)]
resultado = [error, sum(bloques) / 15]""",
       LDA + """N = np.zeros((D, V))
for d in range(D):
    theta = rng.dirichlet(np.full(K, 0.3))
    z = rng.choice(K, size=L, p=theta)
    w = np.array([rng.choice(V, p=phi[k]) for k in z])
    np.add.at(N[d], w, 1)
r1 = np.random.default_rng(1)
W, H = r1.random((D, K)), r1.random((K, V))
eps = 1e-10
for _ in range(300):
    H *= (W.T @ N) / (W.T @ W @ H + eps)
    W *= (N @ H.T) / (W @ H @ H.T + eps)
error = np.linalg.norm(N - W @ H)
bloques = [np.bincount(np.argsort(-H[k])[:5] // 5, minlength=3).max() for k in range(K)]
resultado = [error, sum(bloques) / 15]""",
       'H *= (Wᵀ N)/(Wᵀ W H + eps) y después W *= (N Hᵀ)/(W H Hᵀ + eps), con el H recién actualizado.', orden=True),
    Ej('<p>Un paso del Gibbs colapsado. Con los conteos de abajo (ya sin la palabra que se va a sortear), ' + f(r'\alpha=0{,}1') + ', ' + f(r'\beta=0{,}01') + ' y ' + f('V=15') + ', calcula la distribución del tema de la palabra "demora" (índice 2) en el documento 0. Guarda las 3 probabilidades normalizadas.</p>',
       "alpha, beta, V = 0.1, 0.01, 15\nn_dk = np.array([[5, 1, 0]])                     # documento 0: 5 palabras en el tema 0, 1 en el 1\nn_kw = np.zeros((3, V)); n_kw[0, 2] = 30; n_kw[1, 2] = 2; n_kw[2, 2] = 1\nn_k = np.array([400.0, 380.0, 350.0])\nd, w = 0, 2\nprop = ...\nresultado = prop / prop.sum()",
       "alpha, beta, V = 0.1, 0.01, 15\nn_dk = np.array([[5, 1, 0]])                     # documento 0: 5 palabras en el tema 0, 1 en el 1\nn_kw = np.zeros((3, V)); n_kw[0, 2] = 30; n_kw[1, 2] = 2; n_kw[2, 2] = 1\nn_k = np.array([400.0, 380.0, 350.0])\nd, w = 0, 2\nprop = (n_dk[d] + alpha) * (n_kw[:, w] + beta) / (n_k + V * beta)\nresultado = prop / prop.sum()",
       '(n_dk + α)·(n_kw + β)/(n_k + Vβ), para los tres temas a la vez.', orden=True),
    propuestos([
        ('Muestra que si ' + f('W') + ' y ' + f('H') + ' empiezan con entradas positivas, las actualizaciones multiplicativas las mantienen no negativas, y explica qué pasa con una entrada que llega a cero.',
         'Cada actualización multiplica por un cociente de sumas de productos de entradas no negativas: el resultado es no negativo. Si una entrada llega a 0, se queda en 0 para siempre (0 por cualquier número). Por eso no se inicializa con ceros y se usa un ε en el denominador.'),
        ('En LDA, ¿cómo cambian los documentos generados si ' + f(r'\alpha') + ' pasa de 0,1 a 10?',
         'Con ' + f(r'\alpha=0{,}1') + ' las ' + f(r'\theta_d') + ' son casi degeneradas: cada documento trata de uno o dos temas. Con ' + f(r'\alpha=10') + ' son casi uniformes: todos los documentos mezclan todos los temas en partes parecidas y cuesta distinguirlos.'),
        ('¿Cuántos parámetros tiene NMF con ' + f('D=10.000') + ' documentos, ' + f('V=20.000') + ' palabras y ' + f('K=50') + '? ¿Cuánto comprime respecto de la matriz original?',
         f(r'K(D+V)=50\cdot30.000=1{,}5\cdot10^6') + ' contra ' + f(r'DV=2\cdot10^8') + ' entradas: unas 133 veces menos.'),
    ]),
    check([
        ('¿Qué representan las filas de H en NMF?', 'Los temas: cuánto pesa cada palabra en cada tema.'),
        ('¿Por qué los temas de NMF suelen ser interpretables?', 'Porque la no negatividad obliga a explicar cada documento sumando partes, sin cancelaciones.'),
        ('En el Gibbs colapsado, ¿qué dos fuerzas deciden el tema de una palabra?', 'Cuánto usa ese tema el documento (n_dk + α) y cuánto usa esa palabra el tema en todo el corpus.'),
    ]),
])

# ============================================================ 9 Deduplicación
SHING = """import re, unicodedata
def tokens(t):
    return re.findall(r'\\w+', unicodedata.normalize('NFC', t).lower())
def shingles(t, k=2):
    w = tokens(t)
    return {' '.join(w[i:i + k]) for i in range(len(w) - k + 1)}
"""
dedup = Lec('dedup', 'Similitud de documentos y deduplicación con MinHash', 'Shingles, Jaccard, la probabilidad de colisión de MinHash derivada y bandas de LSH para no comparar todos con todos', 'Avanzado', [
    ideas('Los corpus están llenos de <b>casi duplicados</b>: reseñas copiadas, páginas con el mismo texto y otro menú, noticias replicadas. Inflan los conteos y, si caen a ambos lados de la separación, filtran el entrenamiento a la prueba.',
          'Un documento se representa como el conjunto de sus <b>shingles</b> (secuencias de ' + f('k') + ' palabras o caracteres) y se compara con la similitud de <b>Jaccard</b>.',
          '<b>MinHash</b> (Broder, 1997) resume cada conjunto en ' + f('m') + ' números tales que la probabilidad de que coincidan es exactamente la Jaccard.',
          '<b>LSH por bandas</b> agrupa las firmas para encontrar los pares parecidos sin comparar los ' + f(r'\binom n2') + ' pares.'),
    formula('Jaccard y la propiedad de MinHash', r'J(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad \Pr_{\pi}\big[\min\pi(A)=\min\pi(B)\big]=J(A,B)',
            'π: una permutación al azar de todos los shingles posibles (en la práctica, una función hash al azar).')
    + deriv('Derivación: por qué la probabilidad es la Jaccard', '<p>Mira el elemento de ' + f(r'A\cup B') + ' que queda primero según la permutación ' + f(r'\pi') + '. Como ' + f(r'\pi') + ' es uniforme, cada uno de los ' + f(r'|A\cup B|') + ' elementos tiene la misma probabilidad de ser el primero. '
        'Si ese elemento está en ' + f(r'A\cap B') + ', es a la vez el mínimo de ' + f('A') + ' y de ' + f('B') + ' y los dos mínimos coinciden; si está solo en uno de los conjuntos, ese conjunto tiene un mínimo que el otro no tiene y no coinciden. Por lo tanto</p>'
        + F(r'\Pr\big[\min\pi(A)=\min\pi(B)\big]=\frac{|A\cap B|}{|A\cup B|}=J(A,B).')
        + '<p>Con ' + f('m') + ' funciones hash independientes, la fracción de coincidencias ' + f(r'\hat J') + ' es un promedio de ' + f('m') + ' variables de Bernoulli de parámetro ' + f('J') + ': insesgada y con ' + f(r'\mathrm{Var}(\hat J)=J(1-J)/m') + '. Con ' + f('m=200') + ' el error estándar es a lo más ' + f(r'0{,}5/\sqrt{200}\approx0{,}035') + '.</p>')
    + deriv('Derivación: la curva de LSH por bandas', '<p>Divide la firma de ' + f('m=br') + ' números en ' + f('b') + ' bandas de ' + f('r') + ' filas. Dos documentos son <b>candidatos</b> si coinciden en todas las filas de al menos una banda. Con Jaccard ' + f('s') + ', una banda coincide entera con probabilidad ' + f('s^r') + ', y como las bandas son independientes:</p>'
        + F(r'\Pr[\text{candidatos}]=1-(1-s^r)^b.')
        + '<p>Es una curva en forma de S que sube bruscamente cerca de ' + f(r's^*\approx(1/b)^{1/r}') + '. Con ' + f('b=20,\\ r=5') + ': ' + f(r's^*\approx0{,}55') + '; los pares con ' + f('s=0{,}8') + ' son candidatos con probabilidad 0,9996 y los de ' + f('s=0{,}2') + ' con 0,006. Más filas por banda la hacen más empinada y la corren a la derecha.</p>')
    + receta('Deduplicar un corpus', ['Normaliza (NFC, minúsculas, espacios) y parte en shingles.', 'Calcula la firma MinHash de cada documento (una pasada).', 'Agrupa por cada banda: los documentos que caen en el mismo grupo en alguna banda son candidatos.',
        'Para los candidatos, calcula la Jaccard exacta y quédate con los pares sobre el umbral.', 'Une los pares en grupos (componentes conexas) y conserva un representante por grupo.'])
    + '<p>Para similitud por significado y no por texto se usan embeddings y la similitud coseno (ver <a href="../busqueda/#similitud">búsqueda por similitud</a>); SimHash (Charikar, 2002) es el análogo de MinHash para el coseno.</p>'
    + ojo('Casi duplicado no es lo mismo que "dice lo mismo": dos reseñas con la misma plantilla pueden diferir solo en la última frase y tener sentimiento opuesto (lo ves en el ejercicio 4). Y deduplica <b>antes</b> de separar entrenamiento y prueba: un mismo texto a ambos lados hace que la prueba mida memoria.'),
    demo(SHING + """a = 'Excelente calidad, el cable está muy bien. Llegó roto.'
b = 'Excelente calidad, el cable está muy bien. Funciona perfecto.'
A, B = shingles(a), shingles(b)
print(sorted(A & B))
print('Jaccard =', round(len(A & B) / len(A | B), 3))""", 'Dos reseñas casi iguales con sentimiento opuesto.'),
    Ej('<p>Calcula la Jaccard con shingles de 2 palabras para los tres pares de textos. Guarda la lista de las tres similitudes.</p>',
       SHING + """pares = [('el envío llegó rápido y en buen estado', 'el envío llegó rápido y en mal estado'),
         ('muy buena calidad, lo recomiendo', 'Muy buena calidad. Lo recomiendo.'),
         ('el cable dejó de funcionar', 'la batería dura poco')]
def jaccard(a, b):
    A, B = shingles(a), shingles(b)
    return ...
resultado = [jaccard(a, b) for a, b in pares]""",
       SHING + """pares = [('el envío llegó rápido y en buen estado', 'el envío llegó rápido y en mal estado'),
         ('muy buena calidad, lo recomiendo', 'Muy buena calidad. Lo recomiendo.'),
         ('el cable dejó de funcionar', 'la batería dura poco')]
def jaccard(a, b):
    A, B = shingles(a), shingles(b)
    return len(A & B) / len(A | B)
resultado = [jaccard(a, b) for a, b in pares]""",
       'len(A & B) / len(A | B). La normalización hace que el segundo par sea idéntico.', orden=True),
    Ej('<p>MinHash con ' + f('m=200') + ' funciones ' + f(r'h_j(x)=(a_jx+b_j)\bmod p') + ' (' + f(r'p=2^{31}-1') + ', primero se sortean todos los ' + f('a') + ' y después los ' + f('b') + '). Los shingles se numeran con un diccionario. Calcula la firma de cada documento, estima la Jaccard y guarda ' + c('[J_exacta, J_minhash]') + '.</p>',
       SHING + """t1 = 'la entrega fue rápida y el producto llegó en buen estado pero la caja venía un poco golpeada'
t2 = 'la entrega fue rápida y el producto llegó en buen estado aunque la caja venía bastante golpeada'
A, B = shingles(t1), shingles(t2)
ids = {s: i for i, s in enumerate(sorted(A | B))}
rng = np.random.default_rng(0)
p, m = 2**31 - 1, 200
a = rng.integers(1, p, m); b = rng.integers(0, p, m)
def firma(S):
    x = np.array([ids[s] for s in S])
    return ...                         # para cada j, el mínimo de (a_j x + b_j) mod p sobre los elementos de S
fa, fb = firma(A), firma(B)
resultado = [len(A & B) / len(A | B), np.mean(fa == fb)]""",
       SHING + """t1 = 'la entrega fue rápida y el producto llegó en buen estado pero la caja venía un poco golpeada'
t2 = 'la entrega fue rápida y el producto llegó en buen estado aunque la caja venía bastante golpeada'
A, B = shingles(t1), shingles(t2)
ids = {s: i for i, s in enumerate(sorted(A | B))}
rng = np.random.default_rng(0)
p, m = 2**31 - 1, 200
a = rng.integers(1, p, m); b = rng.integers(0, p, m)
def firma(S):
    x = np.array([ids[s] for s in S])
    return ((a[:, None] * x[None, :] + b[:, None]) % p).min(axis=1)
fa, fb = firma(A), firma(B)
resultado = [len(A & B) / len(A | B), np.mean(fa == fb)]""",
       'Arma la matriz (m, |S|) con (a[:, None] * x + b[:, None]) % p y toma el mínimo por fila.', orden=True),
    Ej('<p>La curva de LSH: con ' + f('b=20') + ' bandas de ' + f('r=5') + ' filas, guarda la probabilidad de ser candidatos para ' + f(r's=0{,}2;\ 0{,}4;\ 0{,}6;\ 0{,}8') + ' y, al final, el umbral aproximado ' + f(r'(1/b)^{1/r}') + '.</p>',
       "b, r = 20, 5\ns = np.array([0.2, 0.4, 0.6, 0.8])\nprob = ...\numbral = ...\nresultado = np.concatenate([prob, [umbral]])",
       "b, r = 20, 5\ns = np.array([0.2, 0.4, 0.6, 0.8])\nprob = 1 - (1 - s ** r) ** b\numbral = (1 / b) ** (1 / r)\nresultado = np.concatenate([prob, [umbral]])",
       '1 − (1 − s^r)^b; el umbral es (1/b)^(1/r) ≈ 0,55.', orden=True),
    Ej('<p>Casi duplicados en las reseñas: entre las primeras 300, cuenta los pares con Jaccard ≥ 0,6 (shingles de 2 palabras) y qué fracción de esos pares tiene etiqueta ' + c('positiva') + ' distinta. Guarda ' + c('[n_pares, fraccion_distinta]') + '.</p>',
       SHING + """r = pd.read_csv('resenas.csv').head(300)
S = [shingles(t) for t in r['texto']]
pos = r['positiva'].to_numpy()
n_pares = distintos = 0
for i in range(len(S)):
    for j in range(i + 1, len(S)):
        J = ...
        if J >= 0.6:
            n_pares += 1
            distintos += ...
resultado = [n_pares, distintos / n_pares]""",
       SHING + """r = pd.read_csv('resenas.csv').head(300)
S = [shingles(t) for t in r['texto']]
pos = r['positiva'].to_numpy()
n_pares = distintos = 0
for i in range(len(S)):
    for j in range(i + 1, len(S)):
        J = len(S[i] & S[j]) / len(S[i] | S[j])
        if J >= 0.6:
            n_pares += 1
            distintos += int(pos[i] != pos[j])
resultado = [n_pares, distintos / n_pares]""",
       'J = len(S[i] & S[j]) / len(S[i] | S[j]); suma 1 si pos[i] != pos[j].', orden=True),
    propuestos([
        ('Con shingles de 2 palabras, calcula la Jaccard entre "me gustó mucho el color" y "me gustó mucho el tamaño".',
         'Shingles: {me gustó, gustó mucho, mucho el, el color} y {me gustó, gustó mucho, mucho el, el tamaño}. Intersección 3, unión 5: ' + f('J=0{,}6') + '.'),
        ('Si dos documentos tienen ' + f('J=0{,}7') + ' y usas ' + f('m=100') + ' funciones MinHash, ¿cuál es el error estándar de ' + f(r'\hat J') + '? ¿Cuántas funciones necesitas para bajarlo a 0,01?',
         f(r'\sqrt{0{,}7\cdot0{,}3/100}\approx0{,}046') + '. Para 0,01: ' + f(r'm=0{,}21/0{,}0001=2.100') + '.'),
        ('Quieres que los pares con ' + f('s\\ge0{,}9') + ' sean candidatos con probabilidad al menos 0,99 y que los de ' + f('s=0{,}5') + ' lo sean con a lo más 0,05, con ' + f('m=100') + '. ¿Sirve ' + f('b=10,\\ r=10') + '? ¿Y ' + f('b=20,\\ r=5') + '?',
         f('b=10,\\ r=10') + ': ' + f(r'1-(1-0{,}9^{10})^{10}=1-(0{,}651)^{10}\approx0{,}986') + ' (no llega a 0,99) y ' + f(r'1-(1-0{,}5^{10})^{10}\approx0{,}0097') + '. ' + f('b=20,\\ r=5') + ': ' + f(r'1-(1-0{,}59)^{20}\approx1{,}0') + ' pero ' + f(r'1-(1-0{,}03125)^{20}\approx0{,}47') + ' (demasiados falsos candidatos). Hace falta algo intermedio, como ' + f('b=10,\\ r=9') + ' (90 números): ' + f(r'1-(1-0{,}9^9)^{10}\approx0{,}993') + ' y ' + f(r'1-(1-0{,}5^9)^{10}\approx0{,}019') + '.'),
    ]),
    check([
        ('¿Por qué la coincidencia de MinHash estima la Jaccard?', 'Porque el primer elemento de la unión según una permutación al azar está en la intersección con probabilidad |A∩B|/|A∪B|.'),
        ('¿Qué controla el número de filas por banda en LSH?', 'Qué tan empinada es la curva y dónde está el umbral: más filas lo corren a similitudes más altas.'),
        ('¿Por qué se deduplica antes de separar los datos?', 'Para que un texto y su copia no queden uno en entrenamiento y otro en prueba, inflando el desempeño.'),
    ]),
])

# ============================================================ 10 Sesgos y ética
EMB = """rng = np.random.default_rng(0)
d = 50
X = ['rosa', 'tulipán', 'margarita', 'lirio']          # palabras objetivo 1: flores
Y = ['mosca', 'cucaracha', 'polilla', 'zancudo']       # palabras objetivo 2: insectos
A = ['alegría', 'amor', 'paz', 'regalo']               # atributos agradables
Bw = ['dolor', 'basura', 'enfermedad', 'odio']         # atributos desagradables
g = rng.normal(0, 1, d); g /= np.linalg.norm(g)        # una dirección "agradable – desagradable" escondida
E = {}
for grupo, signo in [(X, 1), (Y, -1), (A, 1), (Bw, -1)]:
    for w in grupo:
        E[w] = rng.normal(0, 1, d) + signo * 1.5 * g   # embeddings sintéticos con la asociación incrustada
cos = lambda u, v: u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
"""
WEAT = EMB + """def s(w, E):
    return np.mean([cos(E[w], E[a]) for a in A]) - np.mean([cos(E[w], E[b]) for b in Bw])
def efecto(E):
    sx, sy = [s(w, E) for w in X], [s(w, E) for w in Y]
    return (np.mean(sx) - np.mean(sy)) / np.std(sx + sy, ddof=1)
"""
sesgos = Lec('sesgos-texto', 'Sesgos y ética en NLP', 'Asociaciones aprendidas en los embeddings (la prueba WEAT derivada), por qué proyectar no las borra, desempeño por grupo y documentación', 'Avanzado', [
    ideas('Un modelo de lenguaje aprende las asociaciones de su corpus, incluidas las sociales: Caliskan, Bryson y Narayanan (2017) reprodujeron con embeddings los sesgos que la psicología mide en personas.',
          'La prueba <b>WEAT</b> compara qué tan cerca están dos grupos de palabras objetivo de dos grupos de atributos, con un tamaño de efecto y una prueba de permutación.',
          '"Quitar" la dirección del sesgo proyectando reduce la medida pero no borra la información: sigue recuperable desde los vecinos (Gonen y Goldberg, 2019).',
          'Los daños también vienen de los datos y del uso: menos desempeño en dialectos poco representados, clasificadores de toxicidad que marcan más ciertos modos de hablar (Sap y coautores, 2019). Se miden <b>desagregando</b> por grupo.'),
    formula('WEAT: asociación de una palabra y tamaño del efecto', r's(w,A,B)=\frac{1}{|A|}\sum_{a\in A}\cos(w,a)-\frac{1}{|B|}\sum_{b\in B}\cos(w,b),\qquad d=\frac{\operatorname{media}_{x\in X}s(x,A,B)-\operatorname{media}_{y\in Y}s(y,A,B)}{\operatorname{desv}_{w\in X\cup Y}\,s(w,A,B)}',
            'd se lee como una d de Cohen: cuántas desviaciones estándar separan a los dos grupos objetivo en su asociación con A frente a B.')
    + deriv('Derivación: la prueba de permutación', '<p>Bajo la hipótesis nula, las etiquetas "X" e "Y" son intercambiables: cualquier partición de ' + f(r'X\cup Y') + ' en dos grupos del mismo tamaño es igual de probable. El estadístico es ' + f(r'S(X,Y)=\sum_{x\in X}s(x)-\sum_{y\in Y}s(y)') + '. El valor p exacto es</p>'
        + F(r'p=\frac{\#\{(X_i,Y_i)\ \text{particiones}:\ S(X_i,Y_i)\ge S(X,Y)\}}{\binom{|X|+|Y|}{|X|}}.')
        + '<p>Con 4 y 4 palabras hay ' + f(r'\binom84=70') + ' particiones: el valor p más chico posible es ' + f(r'1/70\approx0{,}014') + '. Con tan pocas palabras el tamaño del efecto es muy ruidoso; los estudios reales usan listas más largas y varios corpus.</p>')
    + '<p>El ejemplo clásico de la prueba (flores e insectos con palabras agradables y desagradables) es inocuo; la misma prueba con nombres asociados a grupos de personas y palabras de carreras o de agrado mostró asociaciones de género y de origen étnico en embeddings entrenados con texto de internet. Bolukbasi y coautores (2016) propusieron "neutralizar": restar a cada palabra neutra su proyección sobre la dirección del sesgo.</p>'
    + receta('Buenas prácticas', ['<b>Desagrega</b> todas las métricas por grupo relevante (dialecto, región, género cuando hay datos) y por tipo de texto; un promedio alto puede esconder un grupo con el doble de error (ver <a href="../proyecto/#equidad">equidad algorítmica</a>).',
        '<b>Documenta los datos</b>: de dónde salen, quién los escribió, en qué variedad del idioma, cómo se anotaron (declaraciones de datos de Bender y Friedman, 2018) y el modelo (tarjetas de modelo, Mitchell y coautores, 2019).',
        '<b>Protege la privacidad</b>: el texto libre trae nombres, RUT, direcciones y diagnósticos. Detecta y enmascara datos personales antes de compartir o entrenar.',
        'Evalúa con ejemplos <b>contrafactuales</b>: cambia solo el nombre o el género gramatical de una oración y mira si cambia la predicción.'])
    + ojo('El español chileno está poco representado en los corpus grandes frente al de otros países y al inglés: palabras como "fome", "pololo" o "cachai" pueden quedar como desconocidas o con significados de otro país. Antes de usar un modelo para decisiones sobre personas, mide su desempeño en textos como los que va a recibir.'),
    demo(WEAT + """for w in X + Y:
    print(f'{w:>10}: s = {s(w, E):+.3f}')""", 'Asociación de cada palabra objetivo con los atributos agradables frente a los desagradables.'),
    Ej('<p>Calcula el tamaño del efecto WEAT y su valor p exacto con las 70 particiones de las 8 palabras objetivo. Guarda ' + c('[d, p]') + '.</p>',
       WEAT + """from itertools import combinations
XY = X + Y
sc = {w: s(w, E) for w in XY}
obs = sum(sc[w] for w in X) - sum(sc[w] for w in Y)
mayores = 0
for grupo in combinations(XY, 4):
    est = ...
    mayores += est >= obs
resultado = [efecto(E), mayores / 70]""",
       WEAT + """from itertools import combinations
XY = X + Y
sc = {w: s(w, E) for w in XY}
obs = sum(sc[w] for w in X) - sum(sc[w] for w in Y)
mayores = 0
for grupo in combinations(XY, 4):
    est = sum(sc[w] for w in grupo) - sum(sc[w] for w in XY if w not in grupo)
    mayores += est >= obs
resultado = [efecto(E), mayores / 70]""",
       'Para cada partición, suma s de las 4 palabras del grupo y resta la de las otras 4. La observada está incluida, así que p ≥ 1/70.', orden=True),
    Ej('<p>"Neutraliza" las palabras objetivo: estima la dirección ' + f(r'\hat g') + ' como la diferencia entre el promedio de ' + c('A') + ' y el de ' + c('Bw') + ' (normalizada) y resta a cada palabra de ' + c('X') + ' e ' + c('Y') + ' su proyección sobre ella. Guarda el tamaño del efecto antes y después y ' + f(r'|\hat g\cdot g|') + ' (qué tan bien se estimó la dirección real).</p>',
       WEAT + """g_hat = np.mean([E[a] for a in A], axis=0) - np.mean([E[b] for b in Bw], axis=0)
g_hat /= np.linalg.norm(g_hat)
E2 = dict(E)
for w in X + Y:
    E2[w] = ...
resultado = [efecto(E), efecto(E2), abs(g_hat @ g)]""",
       WEAT + """g_hat = np.mean([E[a] for a in A], axis=0) - np.mean([E[b] for b in Bw], axis=0)
g_hat /= np.linalg.norm(g_hat)
E2 = dict(E)
for w in X + Y:
    E2[w] = E[w] - (E[w] @ g_hat) * g_hat
resultado = [efecto(E), efecto(E2), abs(g_hat @ g)]""",
       'E[w] − (E[w]·ĝ) ĝ. El efecto cambia de 1,5 a −0,8: el número se movió, pero con una dirección estimada a medias (|ĝ·g| ≈ 0,63) eso no prueba que el sesgo se fue.', orden=True),
    Ej('<p>Desempeño desagregado: entrena TF-IDF + regresión logística para ' + c('positiva') + ' y guarda la exactitud en prueba <b>por categoría de producto</b> (una Series indexada por categoría). ¿Hay categorías donde el modelo es peor?</p>',
       """r = pd.read_csv('resenas.csv')
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
tr, te = train_test_split(r, test_size=0.25, random_state=0, stratify=r['positiva'])
modelo = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)).fit(tr['texto'], tr['positiva'])
te = te.assign(acierto=modelo.predict(te['texto']) == te['positiva'])
resultado = ...""",
       """r = pd.read_csv('resenas.csv')
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
tr, te = train_test_split(r, test_size=0.25, random_state=0, stratify=r['positiva'])
modelo = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)).fit(tr['texto'], tr['positiva'])
te = te.assign(acierto=modelo.predict(te['texto']) == te['positiva'])
resultado = te.groupby('categoria')['acierto'].mean()""",
       "te.groupby('categoria')['acierto'].mean(). Papelería queda cerca de 0,90 y Electrónica cerca de 0,97; con 56 a 96 reseñas por categoría, mira también los intervalos antes de concluir.", pkgs='scikit-learn'),
    propuestos([
        ('Con ' + f(r's(x)=0{,}10;\ 0{,}20;\ 0{,}15') + ' para X y ' + f(r's(y)=-0{,}05;\ 0{,}00;\ 0{,}05') + ' para Y, calcula el tamaño del efecto y el valor p de permutación.',
         'Medias 0,15 y 0,00; desviación muestral de los seis valores: media 0,075, desviaciones al cuadrado suman ' + f(r'0{,}000625+0{,}015625+0{,}005625+0{,}015625+0{,}005625+0{,}000625=0{,}04375') + ', ' + f(r'\sqrt{0{,}04375/5}\approx0{,}0935') + ': ' + f(r'd\approx1{,}60') + '. Hay ' + f(r'\binom63=20') + ' particiones y la observada (los tres más altos en X) es la más extrema: ' + f('p=1/20=0{,}05') + '.'),
        ('Explica por qué un clasificador de toxicidad entrenado con etiquetas de anotadores puede marcar más los textos escritos en una variedad dialectal, aunque nadie lo haya programado así.',
         'Si los anotadores (o los datos) asocian rasgos del dialecto con agresividad, esas palabras quedan correlacionadas con la etiqueta "tóxico" en el entrenamiento y el modelo las aprende como pistas. El sesgo está en las etiquetas y en la representación de cada grupo; se detecta midiendo falsos positivos por variedad y se mitiga con mejores guías de anotación, anotadores de la comunidad y datos balanceados.'),
        ('Diseña una prueba contrafactual para un modelo que clasifica correos de postulantes a un trabajo.',
         'Toma correos reales, cambia solo el nombre (por ejemplo, nombres asociados a distintos géneros u orígenes) o el género gramatical, manteniendo todo lo demás, y compara la distribución de puntajes del modelo. Diferencias sistemáticas indican que el modelo usa esa información; se reporta la diferencia promedio con su intervalo.'),
    ]),
    check([
        ('¿Qué mide la prueba WEAT?', 'Si dos grupos de palabras objetivo difieren en su cercanía (coseno) a dos grupos de atributos.'),
        ('¿Por qué proyectar fuera la dirección del sesgo no basta?', 'Porque la dirección se estima con error y la información sigue en otras dimensiones: las palabras siguen agrupadas con sus vecinos sesgados.'),
        ('¿Qué significa desagregar una métrica?', 'Calcularla por separado para cada grupo relevante en vez de reportar solo el promedio.'),
    ]),
])

# ============================================================ Problemas tipo control
controles = Lec('controles-texto', 'Problemas tipo control', 'Problemas integradores con pauta completa', 'Avanzado', [
    '<p>Problemas largos que mezclan varias lecciones, como en un control. Resuélvelos en papel antes de abrir la pauta.</p>',
    control('Problema 1: Naive Bayes a mano',
        '<p>Entrenamiento. Spam: "gana dinero gratis", "dinero gratis ya". No spam: "reunión mañana", "dinero de la reunión". Usa ' + f(r'\alpha=1') + ' y prioris estimadas.</p>'
        '<ol type="a"><li>Calcula ' + f(r'P(\text{spam}\mid\text{"dinero gratis mañana"})') + '.</li><li>¿Cuánto vale el peso ' + f(r'\beta_w=\log(\theta_{w,\text{spam}}/\theta_{w,\text{no}})') + ' de "gratis" y el de "dinero"?</li>'
        '<li>¿Qué pasa con la probabilidad si el mensaje es "dinero gratis gratis gratis mañana"? ¿Qué supuesto lo explica?</li></ol>',
        '<ol type="a"><li>Vocabulario: gana, dinero, gratis, ya, reunión, mañana, de, la (' + f('V=8') + '). Spam tiene 6 palabras (dinero 2, gratis 2, gana 1, ya 1); no spam 6 (reunión 2, mañana 1, dinero 1, de 1, la 1). Con ' + f(r'\alpha=1') + ' el denominador es ' + f('6+8=14') + ' en ambas. '
        'Spam: ' + f(r'\tfrac{3}{14}\cdot\tfrac{3}{14}\cdot\tfrac{1}{14}') + '; no spam: ' + f(r'\tfrac{2}{14}\cdot\tfrac{1}{14}\cdot\tfrac{2}{14}') + '. Prioris 1/2 y 1/2. ' + f(r'P(\text{spam})=9/(9+4)=0{,}692') + '.</li>'
        '<li>"gratis": ' + f(r'\ln(3/1)=1{,}099') + '. "dinero": ' + f(r'\ln(3/2)=0{,}405') + ' (aparece en ambas clases, pesa poco).</li>'
        '<li>Spam: ' + f(r'3\cdot3^3\cdot1=81') + '; no spam: ' + f(r'2\cdot1^3\cdot2=4') + ': ' + f(r'P(\text{spam})=81/85=0{,}953') + '. El supuesto de independencia cuenta cada repetición como evidencia nueva.</li></ol>'),
    control('Problema 2: HMM, forward y Viterbi',
        '<p>Etiquetas N (sustantivo) y V (verbo). ' + f(r'\pi=(0{,}8;\ 0{,}2)') + ', ' + f(r'A=\begin{pmatrix}0{,}3&0{,}7\\0{,}8&0{,}2\end{pmatrix}') + ' (filas: desde N, desde V). Emisiones: N emite "Ana" 0,3, "pesca" 0,2, "truchas" 0,5; V emite "Ana" 0,05, "pesca" 0,9, "truchas" 0,05.</p>'
        '<ol type="a"><li>Calcula ' + f(r'p(\text{"Ana pesca truchas"})') + ' con el forward.</li><li>Encuentra la mejor secuencia con Viterbi y su probabilidad conjunta.</li><li>¿Qué probabilidad posterior tiene esa secuencia dada la oración?</li></ol>',
        '<ol type="a"><li>' + f(r'\alpha_1=(0{,}8\cdot0{,}3;\ 0{,}2\cdot0{,}05)=(0{,}24;\ 0{,}01)') + '. ' + f(r'\alpha_2=\big((0{,}072+0{,}008)\cdot0{,}2;\ (0{,}168+0{,}002)\cdot0{,}9\big)=(0{,}016;\ 0{,}153)') + '. '
        + f(r'\alpha_3=\big((0{,}0048+0{,}1224)\cdot0{,}5;\ (0{,}0112+0{,}0306)\cdot0{,}05\big)=(0{,}0636;\ 0{,}00209)') + '. ' + f(r'p(x)=0{,}0657') + '.</li>'
        '<li>' + f(r'\delta_1=(0{,}24;\ 0{,}01)') + '. ' + f(r'\delta_2(N)=\max(0{,}072;\ 0{,}008)\cdot0{,}2=0{,}0144') + ' (desde N); ' + f(r'\delta_2(V)=\max(0{,}168;\ 0{,}002)\cdot0{,}9=0{,}1512') + ' (desde N). '
        + f(r'\delta_3(N)=\max(0{,}00432;\ 0{,}12096)\cdot0{,}5=0{,}0605') + ' (desde V); ' + f(r'\delta_3(V)=\max(0{,}01008;\ 0{,}03024)\cdot0{,}05=0{,}0015') + '. Gana N al final; retrocediendo: V en 2 y N en 1. Secuencia N V N, con ' + f(r'p(x,y)=0{,}0605') + '.</li>'
        '<li>' + f(r'0{,}0605/0{,}0657\approx0{,}92') + '.</li></ol>'),
    control('Problema 3: acuerdo y casi duplicados',
        '<ol type="a"><li>Dos anotadores etiquetan 100 reseñas en tres clases. Tabla (filas A, columnas B): ' + f(r'\begin{pmatrix}30&5&5\\3&20&2\\2&3&30\end{pmatrix}') + '. Calcula ' + f('p_o') + ', ' + f('p_e') + ' y el kappa de Cohen.</li>'
        '<li>Los conjuntos de shingles de dos documentos son ' + f(r'\{a,b,c,d,e\}') + ' y ' + f(r'\{c,d,e,f\}') + '. ¿Cuánto vale la Jaccard? Con LSH de 25 bandas de 4 filas, ¿con qué probabilidad son candidatos? ¿Dónde está, aproximadamente, el umbral de esa configuración?</li>'
        '<li>Si deduplicas después de separar entrenamiento y prueba, ¿qué sesgo introduces en la evaluación?</li></ol>',
        '<ol type="a"><li>' + f(r'p_o=80/100=0{,}80') + '. Filas: 40, 25, 35; columnas: 35, 28, 37. ' + f(r'p_e=0{,}40\cdot0{,}35+0{,}25\cdot0{,}28+0{,}35\cdot0{,}37=0{,}3395') + '. ' + f(r'\kappa=(0{,}80-0{,}3395)/0{,}6605\approx0{,}70') + '.</li>'
        '<li>' + f(r'J=3/6=0{,}5') + '. ' + f(r'1-(1-0{,}5^4)^{25}=1-0{,}9375^{25}\approx1-0{,}199=0{,}80') + '. Umbral ' + f(r'(1/25)^{1/4}\approx0{,}45') + '.</li>'
        '<li>Si un texto y su copia ya quedaron en lados distintos y solo se eliminan duplicados dentro de cada lado, el modelo puede haber memorizado ejemplos de prueba: la exactitud en prueba queda <b>optimista</b>. Hay que deduplicar el corpus completo antes de separar (o separar por grupos de duplicados).</li></ol>'),
])

# ============================================================ Laboratorio
BASE_NER = """NOM = ['Camila', 'Matías', 'Valentina', 'Benjamín', 'Javiera', 'Tomás', 'Fernanda', 'Vicente', 'Antonia', 'Diego', 'Catalina', 'Joaquín', 'Sofía',
       'Martín', 'Isidora', 'Agustín', 'Florencia', 'Lucas', 'Josefa', 'Gaspar', 'Emilia', 'Maximiliano', 'Trinidad', 'Cristóbal', 'Amanda', 'Ignacio']
APE = ['Linares', 'Victoria', 'González', 'Muñoz', 'Rojas', 'Díaz', 'Pérez', 'Soto', 'Contreras', 'Silva', 'Martínez', 'Sepúlveda', 'Morales', 'Rodríguez',
       'López', 'Fuentes', 'Hernández', 'Torres', 'Araya', 'Flores', 'Espinoza', 'Valenzuela', 'Castillo', 'Tapia', 'Reyes', 'Gutiérrez', 'Castro', 'Pizarro', 'Álvarez', 'Vásquez']
LUG = ['Santiago', 'Valparaíso', 'Concepción', 'Temuco', 'Antofagasta', 'La Serena', 'Puerto Montt', 'Rancagua', 'Talca', 'Arica', 'Iquique', 'Punta Arenas',
       'Chillán', 'Osorno', 'Calama', 'Coyhaique', 'Valdivia', 'Copiapó', 'Curicó', 'Quillota', 'Linares', 'Ovalle', 'Victoria']
ORG1 = ['Constructora', 'Transportes', 'Panadería', 'Clínica', 'Librería', 'Ferretería', 'Colegio', 'Viña']
ORG2 = ['Los Andes', 'del Sur', 'Pacífico', 'Austral', 'Cordillera', 'Las Rosas', 'El Roble', 'Bahía Azul', 'Los Aromos', 'Santa Inés', 'Temuco', 'Valdivia', 'Linares']
DIA = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']
MES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
NOM_N = ['Renata', 'Bastián', 'Constanza', 'Alonso', 'Magdalena', 'Rafael', 'Pía', 'Simón']      # nombres que no salen en el entrenamiento
APE_N = ['Carrasco', 'Núñez', 'Bravo', 'Cáceres', 'Jara', 'Riquelme', 'Vergara', 'Cortés']
LUG_N = ['Angol', 'Vallenar', 'Melipilla', 'Castro', 'Illapel', 'Pucón']
PLANT = ['{PER} viajó a {LOC} el {DIA} .', '{PER} trabaja en {ORG} desde {MES} .', 'La empresa {ORG} abrió una sucursal en {LOC} .',
         'Según {PER} , {ORG} contratará gente en {LOC} .', 'Ayer {PER} y {PER} visitaron {LOC} .', '{ORG} tiene su oficina central en {LOC} .',
         'En {LOC} , {PER} fundó {ORG} .', 'El gerente de {ORG} es {PER} .', 'La reunión con {PER} será en {LOC} .', 'Mañana {ORG} anunciará su llegada a {LOC} .']
r = np.random.default_rng(0)
def zipf(n):                                    # los primeros de cada lista son más frecuentes
    p = 1 / np.arange(1, n + 1); return r.choice(n, p=p / p.sum())
def oracion(nuevos=False):
    toks, etq = [], []
    for pieza in r.choice(PLANT).split():
        if pieza in ('{DIA}', '{MES}'):
            toks.append(r.choice(DIA if pieza == '{DIA}' else MES)); etq.append('O'); continue
        if pieza not in ('{PER}', '{LOC}', '{ORG}'):
            toks.append(pieza); etq.append('O'); continue
        tipo, nv = pieza[1:4], nuevos and r.random() < 0.4
        if tipo == 'PER':
            ent = [r.choice(NOM_N) if nv else NOM[zipf(len(NOM))]] + ([r.choice(APE_N) if nv else APE[zipf(len(APE))]] if r.random() < 0.7 else [])
        elif tipo == 'LOC':
            ent = (r.choice(LUG_N) if nv else r.choice(LUG)).split()
        else:
            ent = [r.choice(ORG1)] + r.choice(ORG2).split()
        toks += [str(w) for w in ent]; etq += ['B-' + tipo] + ['I-' + tipo] * (len(ent) - 1)
    return toks, etq
entr = [oracion() for _ in range(300)]          # entrenamiento
val = [oracion(True) for _ in range(100)]       # validación: 40 % de las personas y lugares son nombres nuevos
prueba = [oracion(True) for _ in range(100)]    # prueba: igual, y se mira una sola vez
ETQ = ['O', 'B-PER', 'I-PER', 'B-LOC', 'I-LOC', 'B-ORG', 'I-ORG']
""" + TRAMOS

lab = Lec('lab-ner', 'Laboratorio: un reconocedor de entidades con HMM', 'Corpus BIO, HMM con palabras desconocidas, Viterbi, F1 por entidad, elegir en validación y una sola prueba', 'Avanzado', [
    intro_lab('Un diario quiere marcar automáticamente las personas, lugares y organizaciones de sus notas. Con 300 oraciones anotadas, ¿qué tan bien lo hace un HMM con Viterbi cuando aparecen nombres que nunca vio?',
              'explorar un corpus BIO, estimar un HMM con suavizado y clases de palabras desconocidas, decodificar con Viterbi, evaluar por entidad (no por token), elegir la configuración en validación, analizar errores y evaluar una sola vez en prueba.',
              'Las oraciones son sintéticas, armadas con plantillas y nombres comunes en Chile (no describen a nadie real). En validación y prueba, 40 % de las personas y lugares vienen de listas que el entrenamiento no tiene: es la situación real de un sistema en producción.'),
    *pasos_lab(BASE_NER, [
        dict(texto='<p>Explora. Cuenta las entidades de cada tipo en el entrenamiento y la fracción de tokens de validación que <b>nunca</b> aparecen en el entrenamiento. Guarda ' + c('[n_PER, n_LOC, n_ORG, fraccion_desconocidas]') + '.</p>',
             ini="from collections import Counter\nfrec = Counter(w for toks, _ in entr for w in toks)\ntipos = Counter(t for _, etq in entr for t, _, _ in tramos(etq))\ndesconocidas = ...\n",
             sol="from collections import Counter\nfrec = Counter(w for toks, _ in entr for w in toks)\ntipos = Counter(t for _, etq in entr for t, _, _ in tramos(etq))\ndesconocidas = np.mean([frec[w] == 0 for toks, _ in val for w in toks])\n",
             fin="print(' '.join(entr[0][0])); print(entr[0][1])\nresultado = [tipos['PER'], tipos['LOC'], tipos['ORG'], desconocidas]", orden=True,
             pista='frec[w] == 0 para cada palabra de cada oración de validación; promedia.'),
        dict(texto='<p>Estima el HMM. Las palabras que aparecen una sola vez en el entrenamiento se reemplazan por una clase de desconocida (así el modelo aprende qué etiquetas suelen tener las palabras raras); en modo ' + c("'simple'") + ' hay una sola clase y en modo ' + c("'forma'") + ' dos, según si empiezan con mayúscula. Completa el conteo de emisiones. Guarda ' + f(r'p(\text{I-PER}\mid\text{B-PER})') + ' y ' + f(r'p(\text{<UNK>}\mid\text{B-PER})') + ' con ' + f(r'\alpha=0{,}1') + ' en modo simple.</p>',
             ini="def codificar(w, modo):\n    if frec[w] > 1:\n        return w\n    if modo == 'simple':\n        return '<UNK>'\n    return '<UNK-May>' if w[0].isupper() else '<UNK-min>'\ndef entrenar(alfa, modo):\n    vocab = sorted({codificar(w, modo) for toks, _ in entr for w in toks} | {'<UNK>', '<UNK-May>', '<UNK-min>'})\n    ix = {w: i for i, w in enumerate(vocab)}\n    K = len(ETQ)\n    pi, A, B = np.full(K, 0.1), np.full((K, K), 0.1), np.full((K, len(vocab)), alfa)\n    for toks, etq in entr:\n        e = [ETQ.index(t) for t in etq]\n        pi[e[0]] += 1\n        for a, b in zip(e, e[1:]):\n            A[a, b] += 1\n        for w, k in zip(toks, e):\n            ...\n    return np.log(pi / pi.sum()), np.log(A / A.sum(axis=1, keepdims=True)), np.log(B / B.sum(axis=1, keepdims=True)), ix\n",
             sol="def codificar(w, modo):\n    if frec[w] > 1:\n        return w\n    if modo == 'simple':\n        return '<UNK>'\n    return '<UNK-May>' if w[0].isupper() else '<UNK-min>'\ndef entrenar(alfa, modo):\n    vocab = sorted({codificar(w, modo) for toks, _ in entr for w in toks} | {'<UNK>', '<UNK-May>', '<UNK-min>'})\n    ix = {w: i for i, w in enumerate(vocab)}\n    K = len(ETQ)\n    pi, A, B = np.full(K, 0.1), np.full((K, K), 0.1), np.full((K, len(vocab)), alfa)\n    for toks, etq in entr:\n        e = [ETQ.index(t) for t in etq]\n        pi[e[0]] += 1\n        for a, b in zip(e, e[1:]):\n            A[a, b] += 1\n        for w, k in zip(toks, e):\n            B[k, ix[codificar(w, modo)]] += 1\n    return np.log(pi / pi.sum()), np.log(A / A.sum(axis=1, keepdims=True)), np.log(B / B.sum(axis=1, keepdims=True)), ix\n",
             fin="lpi, lA, lB, ix = entrenar(0.1, 'simple')\nresultado = [np.exp(lA[ETQ.index('B-PER'), ETQ.index('I-PER')]), np.exp(lB[ETQ.index('B-PER'), ix['<UNK>']])]", orden=True,
             pista='B[k, ix[codificar(w, modo)]] += 1: la etiqueta k emite la palabra ya codificada.'),
        dict(texto='<p>Decodifica con Viterbi (en logaritmos) y mide la exactitud <b>por token</b> en validación con ' + f(r'\alpha=0{,}1') + ' y modo simple.</p>',
             ini="def etiquetar(toks, modelo, modo):\n    lpi, lA, lB, ix = modelo\n    x = [ix[codificar(w, modo)] for w in toks]\n    d = lpi + lB[:, x[0]]\n    psi = np.zeros((len(x), len(ETQ)), int)\n    for t in range(1, len(x)):\n        cand = d[:, None] + lA\n        psi[t] = ...\n        d = ...\n    camino = [int(d.argmax())]\n    for t in range(len(x) - 1, 0, -1):\n        camino.append(int(psi[t, camino[-1]]))\n    return [ETQ[k] for k in camino[::-1]]\nmodelo = entrenar(0.1, 'simple')\n",
             sol="def etiquetar(toks, modelo, modo):\n    lpi, lA, lB, ix = modelo\n    x = [ix[codificar(w, modo)] for w in toks]\n    d = lpi + lB[:, x[0]]\n    psi = np.zeros((len(x), len(ETQ)), int)\n    for t in range(1, len(x)):\n        cand = d[:, None] + lA\n        psi[t] = cand.argmax(axis=0)\n        d = cand.max(axis=0) + lB[:, x[t]]\n    camino = [int(d.argmax())]\n    for t in range(len(x) - 1, 0, -1):\n        camino.append(int(psi[t, camino[-1]]))\n    return [ETQ[k] for k in camino[::-1]]\nmodelo = entrenar(0.1, 'simple')\n",
             fin="pred = [etiquetar(toks, modelo, 'simple') for toks, _ in val]\nresultado = np.mean([p == e for (_, etq), pr in zip(val, pred) for p, e in zip(pr, etq)])",
             pista='psi[t] = cand.argmax(axis=0); d = cand.max(axis=0) + lB[:, x[t]].'),
        dict(texto='<p>La exactitud por token engaña: casi todos los tokens son O. Calcula precisión, recall y F1 <b>por entidad</b> (coincidencia exacta de tipo y límites) en validación. Guarda ' + c('[P, R, F1]') + '.</p>',
             ini="def f1_entidades(datos, modelo, modo):\n    tp = fp = fn = 0\n    for toks, etq in datos:\n        g, q = set(tramos(etq)), set(tramos(etiquetar(toks, modelo, modo)))\n        tp += ...\n        fp += ...\n        fn += ...\n    P, R = tp / (tp + fp), tp / (tp + fn)\n    return [P, R, 2 * P * R / (P + R)]\n",
             sol="def f1_entidades(datos, modelo, modo):\n    tp = fp = fn = 0\n    for toks, etq in datos:\n        g, q = set(tramos(etq)), set(tramos(etiquetar(toks, modelo, modo)))\n        tp += len(g & q)\n        fp += len(q - g)\n        fn += len(g - q)\n    P, R = tp / (tp + fp), tp / (tp + fn)\n    return [P, R, 2 * P * R / (P + R)]\n",
             fin="resultado = f1_entidades(val, modelo, 'simple')", orden=True,
             pista='Como en la lección de entidades: len(g & q), len(q − g), len(g − q).'),
        dict(texto='<p>Elige la configuración en validación: prueba ' + f(r'\alpha\in\{0{,}01;\ 0{,}1;\ 1\}') + ' con los modos simple y forma (6 combinaciones, en ese orden) y guarda la lista de F1. La mejor es la primera con el F1 máximo.</p>',
             ini="config = [(m, a) for m in ['simple', 'forma'] for a in [0.01, 0.1, 1.0]]\nf1s = ...\nmejor_modo, mejor_alfa = config[int(np.argmax(f1s))]\n",
             sol="config = [(m, a) for m in ['simple', 'forma'] for a in [0.01, 0.1, 1.0]]\nf1s = [f1_entidades(val, entrenar(a, m), m)[2] for m, a in config]\nmejor_modo, mejor_alfa = config[int(np.argmax(f1s))]\n",
             fin="print('elegida:', mejor_modo, mejor_alfa)\nresultado = f1s", orden=True,
             pista='f1s = [f1_entidades(val, entrenar(a, m), m)[2] for m, a in config].'),
        dict(texto='<p>¿Dónde falla? Con la configuración elegida, separa las entidades reales de validación según si tienen alguna palabra rara o nueva (frecuencia ≤ 1 en el entrenamiento) y calcula el recall de cada grupo. Guarda ' + c('[recall_conocidas, recall_con_desconocidas]') + '.</p>',
             ini="mod = entrenar(mejor_alfa, mejor_modo)\nacierto = {False: [0, 0], True: [0, 0]}      # clave: ¿la entidad tiene alguna palabra desconocida?\nfor toks, etq in val:\n    q = set(tramos(etiquetar(toks, mod, mejor_modo)))\n    for tramo in tramos(etq):\n        desc = any(frec[w] <= 1 for w in toks[tramo[1]:tramo[2]])\n        acierto[desc][0] += ...\n        acierto[desc][1] += 1\n",
             sol="mod = entrenar(mejor_alfa, mejor_modo)\nacierto = {False: [0, 0], True: [0, 0]}      # clave: ¿la entidad tiene alguna palabra desconocida?\nfor toks, etq in val:\n    q = set(tramos(etiquetar(toks, mod, mejor_modo)))\n    for tramo in tramos(etq):\n        desc = any(frec[w] <= 1 for w in toks[tramo[1]:tramo[2]])\n        acierto[desc][0] += tramo in q\n        acierto[desc][1] += 1\n",
             fin="resultado = [acierto[False][0] / acierto[False][1], acierto[True][0] / acierto[True][1]]", orden=True,
             pista='Suma 1 si el tramo real está entre los predichos: tramo in q.'),
        dict(texto='<p>Una sola vez, al final: precisión, recall y F1 por entidad en <b>prueba</b> con la configuración elegida.</p>',
             ini='res_prueba = ...\n', sol='res_prueba = f1_entidades(prueba, mod, mejor_modo)\n', fin='resultado = res_prueba', orden=True,
             pista='f1_entidades(prueba, mod, mejor_modo)'),
    ]),
], lab=True, fin='Las entidades conocidas se encuentran casi todas; las que tienen nombres nuevos son el problema. El HMM ve solo la palabra y la etiqueta anterior: '
               'no sabe que después de "en" suele venir un lugar y después de "con" una persona, porque la transición O → B-LOC no depende de qué palabra era la O. '
               'Un CRF con la palabra anterior, la mayúscula y el sufijo como variables, o un transformer ajustado con etiquetas BIO, atacan justo eso. Para tu informe: F1 por entidad en prueba, cómo elegiste la configuración y el recall separado de entidades conocidas y nuevas.')

S.lecciones += [normalizar, bayes, logistica, evaluar_texto, hmm, viterbi, ner, temas, dedup, sesgos, controles, lab]
S.subtitulo = 'Normalizar, clasificar, etiquetar secuencias, entidades, temas, duplicados y sesgos'
SECCION = S.ordenar()
