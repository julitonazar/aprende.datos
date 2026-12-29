"""Convierte una página antigua (hecha con el generador perdido) en un JSON editable en src/legado/<carpeta>.json.
Uso: python src/importar_legado.py <carpeta> [...]. Se corre una sola vez por curso."""
import html, json, os, re, sys
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def importar(sec):
    h = open(os.path.join(RAIZ, sec, 'index.html'), encoding='utf-8').read()
    portada = open(os.path.join(RAIZ, 'index.html'), encoding='utf-8').read()
    titulo = html.unescape(re.search(r'<title>(.*?) · Aprende', h).group(1))
    desc = html.unescape(re.search(r'<meta name="description" content="([^"]*)"', h).group(1))
    hero = re.search(r'<section class="hero"><h1>(\S+) (.*?)</h1><p>(.*?)</p></section>', h, re.S)
    emoji, hero_desc = hero.group(1), hero.group(3)
    cuerpo = h[hero.end():h.index('<footer>')]
    i_quiz = cuerpo.find('<h2 id="quiz">')
    quiz = cuerpo[i_quiz:] if i_quiz >= 0 else ''
    cuerpo = cuerpo[:i_quiz] if i_quiz >= 0 else cuerpo
    primera = min(i for i in (cuerpo.find('<div class="lvl">'), cuerpo.find('<details class="lec"')) if i >= 0)
    intro, resto = cuerpo[:primera], cuerpo[primera:]
    datos = ''
    m = re.search(r'<details class="nivel" id="datos"><summary>.*?</summary><div class="panel">(.*)</div></details>', intro, re.S)
    if m: datos, intro = m.group(1), intro[:m.start()] + intro[m.end():]
    # resúmenes desde la portada
    menu = re.search(r'<span class="mt">' + re.escape(emoji) + r' (.*?)<small>(.*?) · \d+ lecciones', portada, re.S)
    menu_titulo, subtitulo = menu.group(1), menu.group(2)
    res = dict(re.findall(r'<a class="item" href="' + sec + r'/#([^"]+)"[^>]*><span><h3>.*?</h3><p>(.*?) <span class="badge">', portada, re.S))
    lecciones, nivel = [], None
    for m in re.finditer(r'<div class="lvl">(.*?)</div>|<details class="lec" id="([^"]+)"><summary><span class="num">\d+</span><span>(.*?)</span><i class="chev">›</i></summary><div class="panel">(.*?)</div></details>(?=<div class="lvl">|<details class="lec"|$)', resto, re.S):
        if m.group(1): nivel = m.group(1); continue
        lecciones.append({'id': m.group(2), 'titulo': m.group(3), 'resumen': res.get(m.group(2), ''), 'nivel': nivel, 'panel': m.group(4)})
    n_orig = len(re.findall(r'<details class="lec"', resto))
    assert len(lecciones) == n_orig, (sec, len(lecciones), n_orig)
    d = dict(carpeta=sec, emoji=emoji, titulo=titulo, menu_titulo=menu_titulo, subtitulo=subtitulo, descripcion=desc, hero=hero_desc,
             intro=intro, datos=datos, quiz_html=quiz, lecciones=lecciones)
    json.dump(d, open(os.path.join(RAIZ, 'src', 'legado', sec + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(sec, len(lecciones), 'lecciones importadas')

for s in sys.argv[1:]: importar(s)
