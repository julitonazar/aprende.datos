"""Genera las secciones y actualiza la portada.  Uso: python src/construir.py [carpeta ...]
Sin argumentos genera todas las que tienen módulo en src/secciones/. Con SOLO_PAGINA=1 no toca la portada."""
import glob, importlib, os, subprocess, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
todas = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(AQUI, 'secciones', '*.py')) if not p.endswith('__init__.py'))
import sitio
pedidas = sys.argv[1:] or todas
mods = {}
for n in todas:   # se importan todas, para enlazar fichas entre cursos
    try: mods[n] = importlib.import_module('secciones.' + n)
    except Exception as ex:
        if n in pedidas: raise
        print(f'aviso: no pude importar {n} ({ex}); sus títulos no se enlazan')
for m in mods.values(): sitio.registrar(m.SECCION)
for nombre in pedidas:
    mods[nombre].SECCION.escribir(); print('ok', nombre)
if not os.environ.get('SOLO_PAGINA'):
    subprocess.run([sys.executable, os.path.join(AQUI, 'portada.py')], check=True)
