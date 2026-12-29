// Revisa que todas las fórmulas \( \) y \[ \] de las páginas compilen en KaTeX.
// Uso: NODE_PATH=<carpeta con node_modules> node src/revisar_formulas.js [carpeta ...]
const fs = require('fs'), path = require('path'), katex = require('katex');
const raiz = path.dirname(__dirname);
const he = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&amp;/g, '&');
let malos = 0, n = 0;
const dirs = process.argv.slice(2).length ? process.argv.slice(2) : fs.readdirSync(raiz).filter(d => fs.existsSync(path.join(raiz, d, 'index.html')));
for (const d of dirs) {
  let h = fs.readFileSync(path.join(raiz, d, 'index.html'), 'utf8');
  h = h.replace(/<(textarea|script|pre)[\s\S]*?<\/\1>/g, '');
  for (const [re, disp] of [[/\\\[([\s\S]*?)\\\]/g, true], [/\\\(([\s\S]*?)\\\)/g, false]]) {
    for (const m of h.matchAll(re)) {
      n++;
      try { katex.renderToString(he(m[1]), {displayMode: disp, throwOnError: true}); }
      catch (e) { malos++; console.log('✗', d, ':', e.message.slice(0, 160), '\n   ', m[1].slice(0, 120)); }
    }
  }
}
console.log(n + ' fórmulas revisadas, ' + malos + ' con error.');
process.exit(malos ? 1 : 0);
