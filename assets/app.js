// Aprende datos con Julito: ejecuta SQL (sql.js) y Python (Pyodide) en el navegador y corrige los ejercicios.
(function(){
const ROOT = document.documentElement.dataset.root || './';
const SQLJS = 'https://cdn.jsdelivr.net/npm/sql.js@1.10.3/dist/';
const PYO = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const CSVS = ['estudiantes.csv','clientes.csv','productos.csv','pedidos.csv','detalle.csv','empleados.csv',
  'ab_boton.csv','tutorias.csv','programa_comunas.csv','beca_corte.csv','distancia_u.csv',
  'resenas.csv','tripletas.csv','catalogo.json','digitos.csv'];
const $ = (s, el=document) => el.querySelector(s), $$ = (s, el=document) => [...el.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
// El avance se guarda por sección ("sql/groupby-1"), porque dos secciones pueden usar el mismo id de ejercicio.
const SEC = ROOT === './' ? '' : location.pathname.replace(/index\.html$/, '').split('/').filter(Boolean).pop() || '';
const KEY = id => 'ad:ok:' + (id.includes('/') ? id : SEC + '/' + id);
const done = id => localStorage.getItem(KEY(id)) === '1';

function loadScript(src){ return new Promise((ok, ko) => { const s = document.createElement('script'); s.src = src;
  s.onload = ok; s.onerror = () => ko(new Error('No se pudo cargar ' + src + '. Revisa tu conexión.')); document.head.appendChild(s); }); }

// ---------- SQL ----------
let sqlP = null;
function sqlEngine(){
  if (!sqlP) sqlP = (async () => {
    await loadScript(SQLJS + 'sql-wasm.js');
    const SQL = await initSqlJs({locateFile: f => SQLJS + f});
    const txt = await (await fetch(ROOT + 'datos/tienda.sql')).text();
    return {SQL, txt};
  })().catch(e => { sqlP = null; throw e; });
  return sqlP;
}
async function runSQL(q){
  const {SQL, txt} = await sqlEngine();
  const db = new SQL.Database(); db.exec(txt);       // base nueva en cada corrida: puedes romperla sin miedo
  try { const r = db.exec(q); return r.length ? r[r.length-1] : {columns: [], values: []}; }
  finally { db.close(); }
}
function fmt(v){ if (v === null) return '<i class="nota">NULL</i>';
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString('es-CL') : (Math.round(v*10000)/10000).toLocaleString('es-CL', {maximumFractionDigits: 4});
  return esc(v); }
function tabla(r, max=50){
  if (!r.columns.length) return '<div class="nota">La consulta no devolvió filas.</div>';
  let h = '<div class="tw"><table><thead><tr>' + r.columns.map(c => '<th>' + esc(c) + '</th>').join('') + '</tr></thead><tbody>';
  for (const row of r.values.slice(0, max)) h += '<tr>' + row.map(v => '<td' + (typeof v === 'number' ? ' class="n"' : '') + '>' + fmt(v) + '</td>').join('') + '</tr>';
  h += '</tbody></table></div>';
  return h + '<div class="nota">' + r.values.length + (r.values.length === 1 ? ' fila' : ' filas') + (r.values.length > max ? ` (se muestran ${max})` : '') + '</div>';
}
const normSQL = v => v === null ? '∅' : typeof v === 'number' ? String(Math.round(v*100)/100) : String(v).trim();
function cmpSQL(u, s, orden){
  if (!u.columns.length && s.values.length) return [false, 'Tu consulta no devolvió filas.'];
  if (u.columns.length !== s.columns.length) return [false, `Tu resultado tiene ${u.columns.length} columna(s) y se esperaban ${s.columns.length} (${s.columns.join(', ')}).`];
  if (u.values.length !== s.values.length) return [false, `Tu resultado tiene ${u.values.length} fila(s) y se esperaban ${s.values.length}.`];
  let a = u.values.map(r => r.map(normSQL)), b = s.values.map(r => r.map(normSQL));
  if (!orden){ const k = r => JSON.stringify(r); a = a.map(k).sort(); b = b.map(k).sort(); a = a.map(JSON.parse); b = b.map(JSON.parse); }
  for (let i = 0; i < b.length; i++) for (let j = 0; j < b[i].length; j++) if (a[i][j] !== b[i][j]) {
    // ¿solo cambia el orden?
    if (orden){ const k = r => JSON.stringify(r); const sa = a.map(k).sort().join('|'), sb = b.map(k).sort().join('|');
      if (sa === sb) return [false, 'Tienes las filas correctas, pero en otro orden. Revisa el ORDER BY.']; }
    return [false, `Las filas no coinciden. Por ejemplo, en la fila ${i+1}, columna ${j+1}, obtuviste ${a[i][j]} y se esperaba ${b[i][j]}.`];
  }
  return [true, '¡Correcto! Tu consulta devuelve exactamente lo pedido.'];
}

// ---------- Python ----------
let pyP = null; const pkgOk = new Set(['pandas']);
const PYHELP = String.raw`
import sys, io, os, json, math, base64, traceback
os.environ['MPLBACKEND'] = 'AGG'
import pandas as pd, numpy as np
pd.set_option('display.width', 100); pd.set_option('display.max_columns', 20); pd.set_option('display.max_rows', 40)
def _exec(code):
    ns = {'pd': pd, 'np': np, '__name__': '__main__'}
    buf = io.StringIO(); old = sys.stdout; sys.stdout = buf; err = None
    try:
        exec(compile(code, '<tu código>', 'exec'), ns)
    except Exception:
        tb = traceback.format_exc().splitlines()
        i = next((k for k, l in enumerate(tb) if '<tu código>' in l), 1)
        err = '\n'.join([tb[0]] + tb[i:])
    finally:
        sys.stdout = old
    return ns, buf.getvalue(), err
def _cel(v):
    try:
        if v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and math.isnan(v)): return None
    except Exception: pass
    if isinstance(v, (bool, np.bool_)): return float(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)): return float(v)
    if isinstance(v, pd.Timestamp): return str(v.date()) if v == v.normalize() else str(v)
    return str(v).strip()
def _tab(x, ref=None):
    if isinstance(x, pd.Series): x = x.to_frame()
    if not isinstance(x, pd.DataFrame): return None
    if isinstance(x.index, pd.MultiIndex) or x.index.name is not None or not pd.api.types.is_integer_dtype(x.index): x = x.reset_index()
    else: x = x.reset_index(drop=True)
    if isinstance(x.columns, pd.MultiIndex): x.columns = ['_'.join(map(str, c)) for c in x.columns]
    if ref is not None and set(map(str, x.columns)) == set(map(str, ref.columns)) and list(map(str, x.columns)) != list(map(str, ref.columns)):
        x = x[[c for c in ref.columns]]
    return x
def _key(r): return tuple(('~' if v is None else (f'{v:.6g}' if isinstance(v, float) else v)) for v in r)
def _eq(a, b, rt):
    if a is None or b is None: return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if rt < 0: return abs(a - b) <= -rt   # tolerancia absoluta
        return math.isclose(a, b, rel_tol=rt, abs_tol=1e-6)
    return str(a) == str(b)
def _cmp(u, s, orden, rt):
    if isinstance(s, (pd.Series, pd.DataFrame)):
        if not isinstance(u, (pd.Series, pd.DataFrame)):
            return False, 'Se esperaba una tabla (DataFrame o Series) y obtuviste ' + type(u).__name__ + '.'
        ts = _tab(s); tu = _tab(u, ts)
        if tu.shape[1] != ts.shape[1]:
            return False, f'Tu resultado tiene {tu.shape[1]} columna(s) contando el índice y se esperaban {ts.shape[1]}: ' + ', '.join(map(str, ts.columns)) + '.'
        if len(tu) != len(ts): return False, f'Tu resultado tiene {len(tu)} fila(s) y se esperaban {len(ts)}.'
        A = [[_cel(v) for v in r] for r in tu.itertuples(index=False)]; B = [[_cel(v) for v in r] for r in ts.itertuples(index=False)]
        if not orden: A.sort(key=_key); B.sort(key=_key)
        for i, (ra, rb) in enumerate(zip(A, B)):
            for j, (x, y) in enumerate(zip(ra, rb)):
                if not _eq(x, y, rt):
                    if orden and sorted(map(_key, A)) == sorted(map(_key, B)): return False, 'Tienes los valores correctos, pero en otro orden.'
                    return False, f'Los valores no coinciden: en la fila {i+1}, columna «{ts.columns[j]}», obtuviste {x} y se esperaba {y}.'
        return True, '¡Correcto!'
    if isinstance(s, (list, tuple, np.ndarray, pd.Index, set)):
        try: a = list(np.ravel(np.array(list(u) if not isinstance(u, np.ndarray) else u, dtype=object)))
        except Exception: return False, 'Se esperaba una lista de valores y obtuviste ' + type(u).__name__ + '.'
        b = list(np.ravel(np.array(list(s) if not isinstance(s, np.ndarray) else s, dtype=object)))
        if len(a) != len(b): return False, f'Tu lista tiene {len(a)} elemento(s) y se esperaban {len(b)}.'
        a = [_cel(v) for v in a]; b = [_cel(v) for v in b]
        if not orden or isinstance(s, set): a.sort(key=lambda v: _key([v])); b.sort(key=lambda v: _key([v]))
        for x, y in zip(a, b):
            if not _eq(x, y, rt): return False, f'Obtuviste {x} donde se esperaba {y}.'
        return True, '¡Correcto!'
    if isinstance(u, (pd.Series, pd.DataFrame)) and getattr(u, 'size', 0) == 1: u = u.to_numpy().ravel()[0]
    x, y = _cel(u), _cel(s)
    if _eq(x, y, rt): return True, '¡Correcto!'
    if isinstance(y, float) and isinstance(x, float): return False, f'Obtuviste {x:.6g} y se esperaba {y:.6g}.'
    return False, f'Obtuviste {x!r} y se esperaba otro valor.'
def _figs():
    m = sys.modules.get('matplotlib.pyplot')
    if m is None: return []
    imgs = []
    for n in m.get_fignums():
        b = io.BytesIO(); m.figure(n).savefig(b, format='png', dpi=90, bbox_inches='tight')
        imgs.append(base64.b64encode(b.getvalue()).decode())
    m.close('all')
    return imgs
def _correr(code, var):
    ns, out, err = _exec(code)
    imgs = _figs()
    if err is None and var and var in ns: out = (out + ('\n' if out else '') + f'{var} =\n' + str(ns[var]))
    return json.dumps({'out': out[-30000:], 'err': err, 'imgs': imgs})
def _revisar(code, sol, var, orden, rt):
    ns, out, err = _exec(code); imgs = _figs()
    if err: return json.dumps({'ok': False, 'msg': 'Tu código tiene un error. Míralo abajo.', 'out': out[-20000:], 'err': err})
    if var not in ns: return json.dumps({'ok': False, 'msg': f'No encontré la variable «{var}». Guarda tu respuesta en ella.', 'out': out[-20000:]})
    ns2, _, e2 = _exec(sol); _figs()
    if e2: return json.dumps({'ok': False, 'msg': 'Hubo un error interno al calcular la respuesta esperada.', 'err': e2})
    ok, msg = _cmp(ns[var], ns2[var], orden, rt)
    return json.dumps({'ok': ok, 'msg': msg, 'out': out[-20000:], 'imgs': imgs})
`;
function pyEngine(pkgs, status){
  if (!pyP) pyP = (async () => {
    status('Cargando Python en tu navegador. La primera vez tarda entre 10 y 30 segundos…');
    await loadScript(PYO + 'pyodide.js');
    const py = await loadPyodide({indexURL: PYO});
    await py.loadPackage(['pandas']);
    status('Cargando los datos…');
    await Promise.all(CSVS.map(async f => py.FS.writeFile(f, await (await fetch(ROOT + 'datos/' + f)).text())));
    py.runPython(PYHELP);
    return py;
  })().catch(e => { pyP = null; throw e; });
  return pyP.then(async py => {
    const need = pkgs.filter(p => p && !pkgOk.has(p));
    if (need.length){ status('Cargando ' + need.join(', ') + '…'); await py.loadPackage(need); need.forEach(p => pkgOk.add(p)); }
    return py;
  });
}
const pyStr = s => JSON.stringify(s);

function imgs(out, l){ (l || []).forEach(b => { const i = document.createElement('img'); i.src = 'data:image/png;base64,' + b; i.alt = 'Gráfico generado por tu código'; i.className = 'fig'; out.after(i); }); }
function clearImgs(ej){ $$('img.fig', ej).forEach(i => i.remove()); }

// ---------- Ejercicios ----------
function lessonDone(lec){
  if (!lec) return;
  const ejs = $$('.ej[data-id]', lec), ids = ejs.map(e => e.dataset.id);
  lec.classList.toggle('hecha', ids.length > 0 && ids.every(done));
  if (lec.classList.contains('lab')){   // laboratorio: cada paso se abre al resolver el anterior
    let abierto = true;
    ejs.forEach(e => { e.classList.toggle('bloq', !abierto); if (!done(e.dataset.id)) abierto = false; });
    const r = $('.labfin', lec); if (r) r.hidden = !ids.every(done);
  }
}
function setup(ej){
  const ta = $('textarea', ej), out = $('.out', ej), fb = $('.fb', ej), tipo = ej.dataset.tipo;
  const sol = $('script.solcode', ej)?.textContent.replace(/^\n/, '') ?? '';
  const pkgs = (ej.dataset.pkgs || '').split(',').filter(Boolean), v = ej.dataset.var || 'resultado';
  const orden = ej.dataset.orden === '1', rt = parseFloat(ej.dataset.rt || '0.001');
  const btns = $$('button', ej);
  const status = m => { fb.className = 'fb inf'; fb.textContent = m; };
  const busy = b => btns.forEach(x => x.disabled = b);
  ta.addEventListener('keydown', e => {
    if (e.key === 'Tab' && !e.shiftKey){ e.preventDefault(); const s = ta.selectionStart; ta.setRangeText('    ', s, ta.selectionEnd, 'end'); }
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)){ e.preventDefault(); (ej.querySelector('[data-a=rev]') || ej.querySelector('[data-a=run]')).click(); }
  });
  ej.addEventListener('click', async e => {
    const b = e.target.closest('button'); if (!b) return; const a = b.dataset.a;
    if (a === 'pista'){ status('Pista: ' + ej.dataset.pista); return; }
    if (a === 'sol'){ $('.sol', ej).classList.toggle('ver'); return; }
    if (a === 'reset'){ ta.value = ta.defaultValue; out.innerHTML = ''; fb.textContent = ''; return; }
    busy(true); out.className = 'out'; out.innerHTML = ''; clearImgs(ej);
    try {
      if (tipo === 'sql'){
        status('Ejecutando…');
        const r = await runSQL(ta.value);
        out.innerHTML = tabla(r);
        if (a === 'rev'){ const [ok, msg] = cmpSQL(r, await runSQL(sol), orden); fb.className = 'fb ' + (ok ? 'ok' : 'no'); fb.textContent = msg;
          if (ok){ localStorage.setItem(KEY(ej.dataset.id), '1'); lessonDone(ej.closest('details.lec')); } }
        else fb.textContent = '';
      } else {
        const py = await pyEngine(pkgs, status); status('Ejecutando…');
        await new Promise(r => setTimeout(r, 30));
        if (a === 'rev'){
          const r = JSON.parse(py.globals.get('_revisar')(ta.value, sol, v, orden, rt));
          fb.className = 'fb ' + (r.ok ? 'ok' : 'no'); fb.textContent = r.msg;
          const t = (r.out || '') + (r.err ? '\n' + r.err : ''); if (t.trim()){ out.className = 'out txt'; out.textContent = t; }
          imgs(out, r.imgs);
          if (r.ok){ localStorage.setItem(KEY(ej.dataset.id), '1'); lessonDone(ej.closest('details.lec')); }
        } else {
          const r = JSON.parse(py.globals.get('_correr')(ta.value, ej.dataset.id ? v : ''));
          const t = (r.out || '') + (r.err ? '\n' + r.err : ''); out.className = 'out txt'; out.textContent = t.trim() ? t : ((r.imgs || []).length ? '' : '(sin salida: usa print() para ver valores)'); imgs(out, r.imgs);
          fb.textContent = '';
        }
      }
    } catch (err) {
      fb.className = 'fb no'; fb.textContent = tipo === 'sql' ? 'Error de SQL: ' + err.message : err.message;
    } finally { busy(false); }
  });
}

// ---------- Quiz ----------
function quiz(q){
  q.addEventListener('click', e => {
    const b = e.target.closest('button.op'); if (!b || q.classList.contains('r')) return;
    q.classList.add('r'); const ok = b.dataset.ok === '1';
    b.classList.add(ok ? 'ok' : 'no'); if (!ok) $('button.op[data-ok="1"]', q).classList.add('ok');
  });
}

// ---------- Portada: progreso ----------
function progreso(){
  $$('[data-ejs]').forEach(el => {
    const a = el.matches('a.item') ? el : $('a.item[href*="/"]', el), sec = a ? a.getAttribute('href').split('/')[0] : '';
    const ids = el.dataset.ejs.split(',').filter(Boolean).map(i => sec + '/' + i); if (!ids.length) return;
    const n = ids.filter(done).length, b = $('.badge', el);
    if (b) b.textContent = n ? (n === ids.length ? '✓ completa' : `${n} de ${ids.length} ejercicios`) : '';
  });
}

function reloj(r){
  const b = $('button', r), sp = $('span', r), min = +r.dataset.min; let t = null, fin = 0;
  const pinta = () => { const s = Math.max(0, Math.round((fin - Date.now()) / 1000));
    sp.textContent = s ? `quedan ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` : '¡Tiempo! Revisa tus respuestas.';
    if (!s){ clearInterval(t); t = null; b.textContent = `⏱ Empezar de nuevo (${min} min)`; } };
  b.addEventListener('click', () => {
    if (t){ clearInterval(t); t = null; sp.textContent = 'Reloj detenido.'; b.textContent = `⏱ Empezar reloj de ${min} minutos`; return; }
    fin = Date.now() + min * 60000; t = setInterval(pinta, 1000); pinta(); b.textContent = '⏹ Detener';
  });
}

// ---------- Fórmulas (KaTeX, solo si la página tiene) ----------
const KTX = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
function formulas(){
  if (!/\\\(|\\\[/.test(document.body.textContent)) return;
  const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = KTX + 'katex.min.css'; document.head.appendChild(l);
  loadScript(KTX + 'katex.min.js').then(() => loadScript(KTX + 'contrib/auto-render.min.js')).then(() => {
    renderMathInElement(document.querySelector('main'), {delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'], throwOnError: false});
  }).catch(() => {});
}

document.addEventListener('DOMContentLoaded', () => {
  formulas();
  $$('.reloj').forEach(reloj);
  $$('.ej').forEach(setup); $$('.q').forEach(quiz); progreso();
  $$('details.lec').forEach(lessonDone);
  const open = () => { const h = decodeURIComponent(location.hash.slice(1)); if (!h) return; const d = document.getElementById(h);
    if (d && d.tagName === 'DETAILS'){ d.open = true; setTimeout(() => d.scrollIntoView({block: 'start'}), 50); } };
  open(); window.addEventListener('hashchange', open);
  $$('details.lec').forEach(d => d.addEventListener('toggle', () => { if (d.open) history.replaceState(null, '', '#' + d.id); }));
});
})();
