"""Ordena los cursos de la portada por categorías. Uso: python src/portada.py (después de construir.py)."""
import os, re
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATEGORIAS = [
    ('Fundamentos', 'La matemática y la programación que se usan en todo lo demás.', ['Conocimientos previos']),
    ('Datos', 'Consultar, ordenar, limpiar, mostrar y procesar datos, de una tabla a un clúster.',
     ['SQL', 'Python con pandas', 'Visualización de datos', 'Datos a gran escala', 'Web de datos y grafos']),
    ('Estadística e inferencia causal', 'Sacar conclusiones con incertidumbre y separar correlación de causa.',
     ['Estadística para modelos', 'Análisis de datos e inferencia causal']),
    ('Aprendizaje automático', 'Modelos que aprenden de datos, con validación bien hecha.',
     ['Machine learning', 'Aprendizaje no supervisado y minería de datos', 'Búsqueda y recuperación de información']),
    ('Deep learning y lenguaje', 'Redes neuronales, texto, modelos de lenguaje y modelos generativos.',
     ['Deep learning', 'Texto y procesamiento de lenguaje natural', 'LLM: modelos de lenguaje grandes', 'Modelos generativos']),
    ('Práctica', 'Proyectos completos, de punta a punta, y preparación para entrevistas.',
     ['Proyecto de ciencia de datos', 'Laboratorios guiados', 'Simulacros de entrevista técnica']),
]
p = os.path.join(RAIZ, 'index.html'); h = open(p, encoding='utf-8').read()
ini = min(i for i in (h.find('<details class="cat"'), h.find('<h2 class="cat"'), h.find('<details class="menu"')) if i >= 0)
fin = h.index('<h2>Sobre los datos</h2>')
zona = h[ini:fin]
if '<!--m-->' in zona:
    bloques = re.findall(r'<!--m-->(.*?)<!--/m-->', zona, re.S)
else:
    bloques = re.findall(r'<details class="menu".*?</div></details>(?=<details class="menu"|<h2|$)', re.sub(r'<h2 class="cat".*?</p>', '', zona), re.S)
def titulo(b): return re.sub(r'<[^>]+>', '', re.search(r'<span class="mt">(.*?)<small>', b, re.S).group(1)).split(' ', 1)[1].strip()
por_titulo = {titulo(b): b for b in bloques}
usados, out = set(), []
for nombre, desc, cursos in CATEGORIAS:
    out.append(f'<details class="cat"><summary><span class="ct">{nombre}<small>{desc} · {len(cursos)} {"curso" if len(cursos) == 1 else "cursos"}</small></span>'
               '<i class="chev">›</i></summary><div class="panel">')
    for t in cursos:
        out.append('<!--m-->' + por_titulo[t] + '<!--/m-->'); usados.add(t)
    out.append('</div></details>')
falta = set(por_titulo) - usados
if falta: raise SystemExit(f'Cursos sin categoría: {falta}')
open(p, 'w', encoding='utf-8').write(h[:ini] + ''.join(out) + h[fin:])
print('portada ordenada:', len(usados), 'cursos en', len(CATEGORIAS), 'categorías')
