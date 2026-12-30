"""Piezas para armar páginas del sitio con el mismo HTML que las secciones existentes.

Cada sección nueva vive en src/secciones/<carpeta>.py y define SECCION (ver construir.py).
"""
import html, os, re

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = '20261230a'
PIE = ('<footer>Hecho por Julio con ayuda de Claude. Explicaciones y ejercicios propios. Los datos de práctica son '
       '<b>sintéticos</b>: los generó un programa con semilla fija para que se parezcan a datos reales chilenos, pero no '
       'describen a ninguna persona, tienda ni comuna real. Todo corre en tu navegador: no se envía nada a ningún servidor.'
       '<br><a class="estrella" href="https://github.com/julitonazar/aprende.datos" target="_blank" rel="noopener">⭐ Apóyame con una estrellita en GitHub</a></footer>')
NIVELES = [('Básico', '🌱'), ('Intermedio', '🌿'), ('Avanzado', '🌳')]

def e(s): return html.escape(s, quote=True)
def c(s): return '<code>' + e(s) + '</code>'
def pre(s): return '<pre><code>' + e(s.strip('\n')) + '</code></pre>'
def caja(s): return '<div class="caja">' + s + '</div>'
def tabla(cab, filas):
    return ('<div class="tw"><table><thead><tr>' + ''.join(f'<th>{x}</th>' for x in cab) + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in f) + '</tr>' for f in filas) + '</tbody></table></div>')

def _ta(codigo):
    codigo = codigo.strip('\n')
    filas = max(4, min(24, codigo.count('\n') + 2))
    return (f'<textarea class="code" rows="{filas}" spellcheck="false" autocapitalize="off" autocomplete="off" '
            f'aria-label="Editor de código">{e(codigo)}</textarea>')

class Ej:
    """Un ejercicio autocorregido (o un ejemplo, si demo=True)."""
    def __init__(self, enunciado, inicial, sol=None, pista='', tipo='py', var='resultado', orden=False, rt=0.001,
                 pkgs='', demo=False, pill=None):
        self.__dict__.update(locals()); del self.__dict__['self']
        self.id = None

    def html(self, id_, n, total=None, lab=False):
        pk = f' data-pkgs="{self.pkgs}"' if self.pkgs else ''
        if self.demo:
            en = self.enunciado or 'Pruébalo y cámbialo.'
            return (f'<div class="ej demo" data-tipo="{self.tipo}"{pk}><div class="en"><span class="pill">Ejemplo</span>{en}</div>'
                    + _ta(self.inicial) + '<div class="bts"><button class="pri" data-a="run">▶ Ejecutar</button>'
                    '<button data-a="reset">Reiniciar</button></div><div class="fb"></div><div class="out"></div></div>')
        self.id = id_
        pill = self.pill or (f'Paso {n} de {total}' if lab else f'Ejercicio {n}')
        sol = self.sol.strip('\n')
        at = (f'data-tipo="{self.tipo}" data-id="{id_}" data-orden="{int(self.orden)}" data-rt="{self.rt}" '
              f'data-pista="{e(self.pista)}"' + (f' data-var="{self.var}"' if self.var != 'resultado' else '') + pk)
        return (f'<div class="ej" {at}><div class="en"><span class="pill">{pill}</span>{self.enunciado}</div>' + _ta(self.inicial)
                + '<div class="bts"><button data-a="run">▶ Ejecutar</button><button class="pri" data-a="rev">✓ Revisar</button>'
                '<button data-a="pista">Pista</button><button data-a="sol">Ver solución</button><button data-a="reset">Reiniciar</button></div>'
                '<div class="fb"></div><div class="out"></div>'
                f'<div class="sol">{pre(sol)}</div><script type="text/plain" class="solcode">\n{sol}</script></div>')

def demo(codigo, enunciado='', pkgs='', tipo='py'):
    return Ej(enunciado, codigo, demo=True, pkgs=pkgs, tipo=tipo)

class Lec:
    def __init__(self, id, titulo, resumen, nivel, partes, lab=False, fin=''):
        """partes: lista de str (HTML) y Ej, en orden."""
        self.__dict__.update(locals()); del self.__dict__['self']

    def ids(self): return [p.id for p in self.partes if isinstance(p, Ej) and not p.demo]

    def html(self, num):
        ejs = [p for p in self.partes if isinstance(p, Ej) and not p.demo]
        out, k = [], 0
        for p in self.partes:
            if isinstance(p, Ej):
                if p.demo: out.append(p.html(None, None))
                else:
                    k += 1; out.append(p.html(f'{self.id}-{k}', k, len(ejs), self.lab))
            else: out.append(p)
        if self.lab and self.fin:
            out.append(f'<div class="labfin" hidden><b>🎉 Laboratorio terminado.</b> {self.fin}</div>')
        cls = 'lec lab' if self.lab else 'lec'
        return (f'<details class="{cls}" id="{self.id}"><summary><span class="num">{num}</span><span>{self.titulo}</span>'
                f'<i class="chev">›</i></summary><div class="panel">' + ''.join(out) + '</div></details>')

class Seccion:
    def __init__(self, carpeta, emoji, titulo, subtitulo, descripcion, intro, lecciones, quiz=(), datos='', menu_titulo=None,
                 hero=None, quiz_html=''):
        self.__dict__.update(locals()); del self.__dict__['self']

    def ordenar(self):
        """Ordena las lecciones por nivel (básico → avanzado), respetando el orden dentro de cada nivel."""
        orden = {n: i for i, (n, _) in enumerate(NIVELES)}
        self.lecciones.sort(key=lambda l: orden.get(l.nivel, 9))
        return self

    def pagina(self):
        cuerpo = [self.intro]
        if self.datos:
            cuerpo.append('<details class="nivel" id="datos"><summary><b>🗂️</b><span>Los datos de esta sección</span>'
                          f'<i class="chev">›</i></summary><div class="panel">{self.datos}</div></details>')
        nivel, num = None, 0
        for l in self.lecciones:
            if l.nivel != nivel:
                nivel = l.nivel; cuerpo.append(f'<div class="lvl">{nivel}</div>')
            num += 1; cuerpo.append(l.html(num).replace('<div class="panel">', '<div class="panel">' + ficha_html(self.carpeta, l.id), 1))
        if self.quiz_html:
            cuerpo.append(self.quiz_html)
        elif self.quiz:
            cuerpo.append('<h2 id="quiz">Quiz de la sección</h2><p class="nota">Toca una alternativa: se corrige al tiro y te explica por qué.</p>')
        if self.quiz:
            for p, ops, ok, exp in self.quiz:
                cuerpo.append('<div class="q"><div class="p">' + p + '</div>' + ''.join(
                    f'<button class="op" data-ok="{int(i == ok)}">{o}</button>' for i, o in enumerate(ops)) + f'<div class="exp">{exp}</div></div>')
        return ('<!DOCTYPE html>\n<html lang="es" data-root="../"><head><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width,initial-scale=1">\n'
                f'<title>{e(self.titulo)} · Aprende datos con Julito</title><meta name="description" content="{e(self.descripcion)}">\n'
                f'<link rel="stylesheet" href="../assets/estilo.css?v={V}"><script src="../assets/app.js?v={V}" defer></script></head><body>\n'
                '<header class="top"><div class="wrap"><a class="brand" href="../">Aprende datos <span>con Julito</span></a>'
                '<a class="home" href="../">‹ Inicio</a></div></header>\n'
                f'<main class="wrap"><section class="hero"><h1>{self.emoji} {e(self.titulo)}</h1><p>{self.hero or self.descripcion}</p></section>'
                + ''.join(cuerpo) + PIE + '\n</main></body></html>\n')

    def menu(self):
        todos = [i for l in self.lecciones for i in l.ids()]
        n = len(self.lecciones)
        partes = []
        for nivel, ico in NIVELES:
            ls = [l for l in self.lecciones if l.nivel == nivel]
            if not ls: continue
            items = ''.join(f'<a class="item" href="{self.carpeta}/#{l.id}" data-ejs="{",".join(l.ids())}"><span><h3>{l.titulo}</h3>'
                            f'<p>{l.resumen} <span class="badge"></span></p></span><span class="go">›</span></a>' for l in ls)
            partes.append(f'<details class="nivel"><summary><b>{ico}</b><span>{nivel} · {len(ls)} '
                          f'{"lección" if len(ls) == 1 else "lecciones"}</span><i class="chev">›</i></summary><div class="panel">{items}</div></details>')
        nq = len(self.quiz) + self.quiz_html.count('<div class="q">')
        if nq:
            partes.append(f'<a class="item" href="{self.carpeta}/#quiz"><span><h3>Quiz de la sección</h3><p>{nq} preguntas '
                          'con explicación</p></span><span class="go">›</span></a>')
        palabra = 'laboratorios' if all(l.lab for l in self.lecciones) else 'lecciones'
        return (f'<details class="menu" data-ejs="{",".join(todos)}"><summary><span class="burger">☰</span><span class="mt">'
                f'{self.emoji} {self.menu_titulo or self.titulo}<small>{self.subtitulo} · {n} {palabra} · <span class="badge"></span></small></span>'
                '<i class="chev">›</i></summary><div class="panel">' + ''.join(partes) + '</div></details>')

    def escribir(self):
        os.makedirs(os.path.join(RAIZ, self.carpeta), exist_ok=True)
        open(os.path.join(RAIZ, self.carpeta, 'index.html'), 'w', encoding='utf-8').write(self.pagina())
        if os.environ.get('SOLO_PAGINA'):   # para trabajar en paralelo sin tocar la portada
            return
        # Reemplaza en la portada el menú de esta sección (el "próximamente" o una versión anterior).
        p = os.path.join(RAIZ, 'index.html'); h = open(p, encoding='utf-8').read()
        titulo = re.escape(f'{self.emoji} {self.menu_titulo or self.titulo}<small>')
        pat = re.compile(r'<details class="menu"[^>]*><summary><span class="burger">☰</span><span class="mt">' + titulo
                         + r'.*?</div></details>(?=<details class="menu"|<h2|<!--/m-->)', re.S)
        if not pat.search(h): raise SystemExit(f'No encontré el menú de «{self.titulo}» en la portada.')
        h = pat.sub(lambda m: self.menu(), h, count=1)
        open(p, 'w', encoding='utf-8').write(h)



# ---------------------------------------------------------------- fichas de cada lección
# Cada lección tiene una ficha en src/fichas/<carpeta>.json:
#   "<id>": {"capa": "panorama|a fondo|control|laboratorio|simulacro", "nivel": 1..5, "pre": ["curso/id", ...],
#            "comp": ["MOD-VAL", ...], "min": 60, "par": "curso/id", "duena": "curso/id", "rel": ["curso/id", ...]}
# Nivel común a todo el sitio: 1 introductorio, 2 básico universitario, 3 intermedio, 4 avanzado (magíster), 5 especialización.
CAPAS = {'panorama': 'Panorama', 'a fondo': 'A fondo', 'control': 'Control', 'laboratorio': 'Laboratorio', 'simulacro': 'Simulacro'}
NIVEL_COMUN = {1: 'introductorio', 2: 'básico universitario', 3: 'intermedio', 4: 'avanzado', 5: 'especialización'}
_FICHAS, _COMP, TITULOS, CURSOS = {}, None, {}, {}

def fichas(carpeta):
    import json
    if carpeta not in _FICHAS:
        p = os.path.join(RAIZ, 'src', 'fichas', carpeta + '.json')
        _FICHAS[carpeta] = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
    return _FICHAS[carpeta]

def competencias():
    global _COMP
    if _COMP is None:
        import json
        _COMP = json.load(open(os.path.join(RAIZ, 'src', 'competencias.json'), encoding='utf-8'))
    return _COMP

def registrar(seccion):
    """Guarda títulos de curso y lecciones para enlazar fichas entre cursos."""
    CURSOS[seccion.carpeta] = seccion.menu_titulo or seccion.titulo
    for l in seccion.lecciones:
        TITULOS[f'{seccion.carpeta}/{l.id}'] = re.sub('<[^>]+>', '', l.titulo)

def _enlace(desde, ref):
    curso, lid = ref.split('/', 1)
    t = TITULOS.get(ref, lid)
    if curso == desde:
        return f'<a href="#{lid}">{t}</a>'
    return f'<a href="../{curso}/#{lid}">{t}</a> <span class="fc">({CURSOS.get(curso, curso)})</span>'

def ficha_html(carpeta, lid):
    fi = fichas(carpeta).get(lid)
    if not fi: return ''
    capa = fi.get('capa', '')
    cab = [f'<span class="capa capa-{capa.replace(" ", "")}">{CAPAS.get(capa, capa)}</span>']
    if fi.get('nivel'): cab.append(f'<span>Nivel {fi["nivel"]} de 5 · {NIVEL_COMUN.get(fi["nivel"], "")}</span>')
    if fi.get('min'): cab.append(f'<span>~{fi["min"]} min</span>')
    filas = ['<div class="fcab">' + ''.join(cab) + '</div>']
    pre = fi.get('pre', [])
    filas.append('<div><b>Antes conviene:</b> ' + (', '.join(_enlace(carpeta, r) for r in pre) if pre else 'nada en particular; puedes empezar aquí.') + '</div>')
    if fi.get('par'):
        rot = 'Versión panorama' if capa == 'a fondo' else 'Versión a fondo'
        filas.append(f'<div><b>{rot}:</b> {_enlace(carpeta, fi["par"])}</div>')
    if fi.get('duena'):
        filas.append(f'<div><b>Lección principal de este tema:</b> {_enlace(carpeta, fi["duena"])}</div>')
    if fi.get('rel'):
        filas.append('<div><b>Relacionadas:</b> ' + ', '.join(_enlace(carpeta, r) for r in fi['rel']) + '</div>')
    if fi.get('comp'):
        comp = competencias()
        filas.append('<div class="fcomp"><b>Desarrollas:</b> ' + ' · '.join(e(comp.get(c, c)) for c in fi['comp']) + '</div>')
    return '<div class="ficha">' + ''.join(filas) + '</div>'

# ---------------------------------------------------------------- teoría
# Fórmulas: se escriben en LaTeX entre \( \) (en línea) o \[ \] (aparte); el sitio las dibuja con KaTeX.
# Usa cadenas r'' para no pelear con las barras invertidas.
def f(tex): return r'\(' + e(tex) + r'\)'
def F(tex): return r'\[' + e(tex) + r'\]'

def ideas(*items):
    return '<div class="caja"><b>Ideas clave.</b><ul>' + ''.join(f'<li>{x}</li>' for x in items) + '</ul></div>'

def formula(titulo, tex, nota=''):
    """Resultado importante en un recuadro."""
    return f'<div class="formula"><b>{titulo}</b>{F(tex)}' + (f'<p class="nota">{nota}</p>' if nota else '') + '</div>'

def deriv(titulo, cuerpo):
    """Derivación paso a paso, plegada para no tapar el hilo de la lección."""
    return f'<details class="deriv"><summary>✍️ {titulo}</summary><div>{cuerpo}</div></details>'

def ojo(s): return f'<div class="ojo"><b>Ojo.</b> {s}</div>'

def receta(titulo, pasos_):
    return f'<div class="receta"><b>{titulo}</b><ol>' + ''.join(f'<li>{p}</li>' for p in pasos_) + '</ol></div>'

def propuestos(items, titulo='Ejercicios propuestos'):
    """Problemas de lápiz y papel con pauta plegada. items: lista de (enunciado, pauta)."""
    return (f'<div class="prop"><h4>✏️ {titulo}</h4><ol>' + ''.join(
        f'<li>{q}<details class="pauta"><summary>Ver pauta</summary><div>{a}</div></details></li>' for q, a in items) + '</ol></div>')

def check(items):
    """Autoevaluación rápida: preguntas con respuesta plegada."""
    return ('<div class="prop"><h4>✅ Check: ¿quedó claro?</h4><ol>' + ''.join(
        f'<li>{q}<details class="pauta"><summary>Respuesta</summary><div>{a}</div></details></li>' for q, a in items) + '</ol></div>')

def control(titulo, enunciado, pauta):
    """Problema tipo control, con pauta completa."""
    return (f'<div class="control"><h4>📝 {titulo}</h4>{enunciado}'
            f'<details class="pauta"><summary>Ver pauta completa</summary><div>{pauta}</div></details></div>')


# ---------------------------------------------------------------- cursos antiguos
class LecLegado:
    """Lección de un curso antiguo, guardada como HTML en src/legado/<carpeta>.json."""
    lab = False
    def __init__(self, d):
        self.id, self.titulo, self.resumen, self.nivel, self.panel = d['id'], d['titulo'], d['resumen'], d['nivel'], d['panel']
    def ids(self): return re.findall(r'<div class="ej" [^>]*data-id="([^"]+)"', self.panel)
    def html(self, num):
        return (f'<details class="lec" id="{self.id}"><summary><span class="num">{num}</span><span>{self.titulo}</span>'
                f'<i class="chev">›</i></summary><div class="panel">{self.panel}</div></details>')

def legado(carpeta):
    """Devuelve la Seccion de un curso antiguo para ampliarla: S = legado('deep'); S.lecciones += [...]; S.ordenar()."""
    import json
    d = json.load(open(os.path.join(RAIZ, 'src', 'legado', carpeta + '.json'), encoding='utf-8'))
    return Seccion(d['carpeta'], d['emoji'], d['titulo'], d['subtitulo'], d['descripcion'], d['intro'],
                   [LecLegado(x) for x in d['lecciones']], datos=d['datos'], menu_titulo=d['menu_titulo'],
                   hero=d['hero'], quiz_html=d['quiz_html'])


# ---------------------------------------------------------------- laboratorios
def pasos_lab(base, defs, **kw):
    """Pasos de un laboratorio de Python; cada paso trae resuelto lo anterior, como un cuaderno.
    defs: dicts con texto (HTML), ini (lo nuevo con ... por completar), sol (lo nuevo resuelto), fin (línea final, igual en ambos),
    pista, y opcionales orden, rt, var, sigue (False = no arrastrar este paso)."""
    arrastre, out = '', []
    for d in defs:
        b = base.strip('\n') + '\n' + arrastre
        ini = b + d['ini'].strip('\n') + '\n' + d['fin'].strip('\n')
        sol = b + d['sol'].strip('\n') + '\n' + d['fin'].strip('\n')
        opts = {k: d[k] for k in ('orden', 'rt', 'var') if k in d}
        out.append(Ej(d['texto'], ini, sol, d.get('pista', ''), **{**kw, **opts}))
        if d.get('sigue', True): arrastre += d['sol'].strip('\n') + '\n'
    return out

def intro_lab(pregunta, practica, nota=''):
    return (f'<p><b>La pregunta.</b> {pregunta}</p><p class="pasos"><b>Practicas:</b> {practica}</p>' + (nota and caja(nota))
            + '<p class="nota">Cada paso se abre cuando resuelves el anterior y ya trae listo tu trabajo previo, como un cuaderno. '
              'Intenta cada paso sin mirar la solución: así lo puedes subir a tu GitHub como trabajo propio.</p>')
