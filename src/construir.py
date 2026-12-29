"""Genera las secciones y actualiza la portada.  Uso: python src/construir.py [carpeta ...]
Sin argumentos genera todas las que tienen módulo en src/secciones/. Con SOLO_PAGINA=1 no toca la portada."""
import glob, importlib, os, subprocess, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
todas = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(AQUI, 'secciones', '*.py')) if not p.endswith('__init__.py'))
for nombre in (sys.argv[1:] or todas):
    m = importlib.import_module('secciones.' + nombre)
    m.SECCION.escribir(); print('ok', nombre)
if not os.environ.get('SOLO_PAGINA'):
    subprocess.run([sys.executable, os.path.join(AQUI, 'portada.py')], check=True)
