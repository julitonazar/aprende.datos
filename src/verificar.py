"""Revisa todos los ejercicios del sitio con el mismo corrector que usa el navegador.

Para cada ejercicio con botón Revisar:
  - la solución tiene que pasar su propio corrector,
  - el código inicial (lo que ve quien estudia) NO tiene que pasar.
Para cada ejemplo (sin Revisar), el código tiene que correr sin error.

Uso:  python src/verificar.py            # todo el sitio
      python src/verificar.py labs llm   # solo esas carpetas
"""
import glob, html, json, os, re, signal, sys, sqlite3, time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = open(os.path.join(RAIZ, 'assets', 'app.js'), encoding='utf-8').read()
PYHELP = APP.split('const PYHELP = String.raw`', 1)[1].split('`;', 1)[0]

os.chdir(os.path.join(RAIZ, 'datos'))
import matplotlib; matplotlib.use('Agg')
G = {}
exec(PYHELP, G)
def _alarma(*_): raise TimeoutError
signal.signal(signal.SIGALRM, _alarma)

EJ = re.compile(r'<div class="ej( demo)?"([^>]*)>(.*?)(?=<div class="ej[ "]|</details>|<h2|<div class="labfin|<div class="q"|$)', re.S)
def attrs(s): return {k: html.unescape(v) for k, v in re.findall(r'data-([a-z]+)="([^"]*)"', s)}

def sql_run(db_txt, q):
    con = sqlite3.connect(':memory:'); con.executescript(db_txt)
    cur = None
    for st in [s for s in split_sql(q)]:
        cur = con.execute(st)
    if cur is None or cur.description is None: return [], []
    cols = [d[0] for d in cur.description]; vals = [list(r) for r in cur.fetchall()]
    con.close(); return cols, vals

def split_sql(q):
    out, buf = [], ''
    for part in q.split(';'):
        buf += part
        if sqlite3.complete_statement(buf + ';'):
            if buf.strip(): out.append(buf)
            buf = ''
        else: buf += ';'
    if buf.strip(): out.append(buf)
    return out

def norm(v):
    if v is None: return '∅'
    if isinstance(v, (int, float)):
        r = round(v * 100) / 100
        return str(int(r)) if float(r).is_integer() else repr(r)
    return str(v).strip()

def sql_cmp(u, s, orden):
    (uc, uv), (sc, sv) = u, s
    if len(uc) != len(sc) or len(uv) != len(sv): return False
    a = [[norm(x) for x in r] for r in uv]; b = [[norm(x) for x in r] for r in sv]
    if not orden: a, b = sorted(map(json.dumps, a)), sorted(map(json.dumps, b))
    return a == b

def main(carpetas):
    db_txt = open('tienda.sql', encoding='utf-8').read()
    paginas = sorted(glob.glob(os.path.join(RAIZ, '*', 'index.html')))
    if carpetas: paginas = [p for p in paginas if p.split(os.sep)[-2] in carpetas]
    malos, n = [], 0
    for pag in paginas:
        sec = pag.split(os.sep)[-2]; h = open(pag, encoding='utf-8').read()
        ids = set()
        for demo, at, cuerpo in EJ.findall(h):
            a = attrs(at); n += 1
            ini = html.unescape(re.search(r'<textarea[^>]*>(.*?)</textarea>', cuerpo, re.S).group(1))
            m = re.search(r'<script type="text/plain" class="solcode">\n?(.*?)</script>', cuerpo, re.S)
            sol = m.group(1) if m else ''
            nombre = f"{sec}/{a.get('id', '(ejemplo)')}"
            if 'id' in a:
                if a['id'] in ids: malos.append((nombre, 'id repetido en la página'))
                ids.add(a['id'])
            t0 = time.time(); signal.alarm(60)
            try:
                if a.get('tipo') == 'sql':
                    if demo: sql_run(db_txt, ini)
                    else:
                        s = sql_run(db_txt, sol)
                        if not sql_cmp(s, s, a.get('orden') == '1'): malos.append((nombre, 'la solución no se pasa a sí misma'))
                        try: ok_ini = sql_cmp(sql_run(db_txt, ini), s, a.get('orden') == '1')
                        except Exception: ok_ini = False
                        if ok_ini: malos.append((nombre, 'el código inicial ya pasa'))
                else:
                    v = a.get('var', 'resultado'); orden = a.get('orden') == '1'; rt = float(a.get('rt', '0.001'))
                    if demo:
                        r = json.loads(G['_correr'](ini, ''))
                        if r['err']: malos.append((nombre, 'el ejemplo falla: ' + r['err'][-300:]))
                    else:
                        r = json.loads(G['_revisar'](sol, sol, v, orden, rt))
                        if not r['ok']: malos.append((nombre, 'la solución no pasa: ' + r['msg'] + ' ' + (r.get('err') or '')[-300:]))
                        r2 = json.loads(G['_revisar'](ini, sol, v, orden, rt))
                        if r2['ok']: malos.append((nombre, 'el código inicial ya pasa'))
            except TimeoutError:
                malos.append((nombre, 'más de 60 s: ¿ciclo infinito en el código inicial?'))
            except Exception as e:
                malos.append((nombre, f'excepción: {type(e).__name__}: {e}'))
            signal.alarm(0)
            dt = time.time() - t0
            if dt > 8: malos.append((nombre, f'lento: {dt:.1f} s'))
    print(f'{n} bloques revisados en {len(paginas)} páginas.')
    for nm, msg in malos: print('  ✗', nm, '→', msg)
    print('Todo bien.' if not malos else f'{len(malos)} problema(s).')
    return 1 if malos else 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
