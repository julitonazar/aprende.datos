"""Revisa las fichas de todas las lecciones (src/fichas/*.json).  Uso: python src/revisar_fichas.py [carpeta ...]
Errores (salida 1): lección sin ficha, campos inválidos, prerrequisitos que no existen, ciclos,
pares no recíprocos, o un prerrequisito del mismo curso que aparece DESPUÉS en la página.
Avisos: un prerrequisito con nivel común mayor que la lección."""
import glob, importlib, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import sitio
todas = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(AQUI, 'secciones', '*.py')) if not p.endswith('__init__.py'))
secs = {n: importlib.import_module('secciones.' + n).SECCION for n in todas}
orden, F = {}, {}
for n, S in secs.items():
    for i, l in enumerate(S.lecciones):
        orden[f'{S.carpeta}/{l.id}'] = (S.carpeta, i)
    for lid, fi in sitio.fichas(S.carpeta).items():
        F[f'{S.carpeta}/{lid}'] = fi
comp = sitio.competencias()
objetivo = set(sys.argv[1:]) or set(s.carpeta for s in secs.values())
err, avi = [], []
for ref, (curso, i) in orden.items():
    if curso not in objetivo: continue
    fi = F.get(ref)
    if fi is None: err.append(f'{ref}: sin ficha'); continue
    if fi.get('capa') not in sitio.CAPAS: err.append(f'{ref}: capa inválida {fi.get("capa")!r}')
    if fi.get('nivel') not in (1, 2, 3, 4, 5): err.append(f'{ref}: nivel inválido {fi.get("nivel")!r}')
    if not isinstance(fi.get('min'), int) or not 5 <= fi['min'] <= 600: err.append(f'{ref}: min inválido {fi.get("min")!r}')
    if not fi.get('comp'): err.append(f'{ref}: sin competencias')
    for c in fi.get('comp', []):
        if c not in comp: err.append(f'{ref}: competencia desconocida {c}')
    for campo in ('pre', 'rel'):
        for r in fi.get(campo, []):
            if r not in orden: err.append(f'{ref}: {campo} apunta a {r}, que no existe')
            elif r == ref: err.append(f'{ref}: {campo} se apunta a sí misma')
    for campo in ('par', 'duena'):
        r = fi.get(campo)
        if r and r not in orden: err.append(f'{ref}: {campo} apunta a {r}, que no existe')
    for r in fi.get('pre', []):
        if r in orden and orden[r][0] == curso and orden[r][1] > i:
            err.append(f'{ref}: su prerrequisito {r} aparece después en la página')
        if r in F and F[r].get('nivel', 0) > fi.get('nivel', 9):
            avi.append(f'{ref} (nivel {fi.get("nivel")}) pide {r} (nivel {F[r]["nivel"]})')
    p = fi.get('par')
    if p and p in F:
        if F[p].get('par') != ref: err.append(f'{ref}: par {p} no es recíproco')
        if {fi.get('capa'), F[p].get('capa')} != {'panorama', 'a fondo'}: err.append(f'{ref}: par {p} debe unir panorama con a fondo')
for ref in F:
    if ref not in orden and ref.split('/')[0] in objetivo: err.append(f'{ref}: ficha sin lección')
# ciclos
estado = {}
def dfs(u, pila):
    estado[u] = 1
    for v in F.get(u, {}).get('pre', []):
        if estado.get(v) == 1: err.append('ciclo: ' + ' → '.join(pila + [u, v])); continue
        if v in F and not estado.get(v): dfs(v, pila + [u])
    estado[u] = 2
for u in F:
    if not estado.get(u): dfs(u, [])
for a in avi: print('aviso:', a)
for x in err: print('ERROR:', x)
print(f'{len([r for r in orden if r.split("/")[0] in objetivo])} lecciones revisadas, {len(err)} errores, {len(avi)} avisos.')
sys.exit(1 if err else 0)
