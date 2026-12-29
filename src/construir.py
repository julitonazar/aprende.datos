"""Genera las secciones nuevas y actualiza la portada.  Uso: python src/construir.py [carpeta ...]"""
import importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ORDEN = ['labs', 'llm', 'generativos', 'proyecto']
for nombre in (sys.argv[1:] or ORDEN):
    m = importlib.import_module('secciones.' + nombre)
    m.SECCION.escribir(); print('ok', nombre)
import subprocess; subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'portada.py')], check=True)
