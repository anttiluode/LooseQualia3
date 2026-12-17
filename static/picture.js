// The painting: its own window beside the galaxy, with the knobs and the live-show controls.
(() => {
const css = `
#painting{background:var(--glass);border:1px solid var(--edge);border-radius:14px;padding:8px;overflow-y:auto;max-height:100%}
#app.big #painting .knobs div:not(:last-child){display:none}
#painting.full{position:fixed;inset:0;max-height:none;border-radius:0;z-index:50;display:flex;flex-direction:column;background:#05060c}
#painting .view{position:relative;flex:none;aspect-ratio:1/1;background:#000;border-radius:8px;overflow:hidden}
#painting.full .view{flex:1;min-height:0;aspect-ratio:auto}
#painting img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:0;transition:opacity .45s}
#painting img.on{opacity:1}
#painting.black img{opacity:0 !important}
#pcap{font-size:12px;color:var(--dim);margin:6px 2px 0;display:flex;justify-content:space-between;gap:8px}
#painting .knobs{font-size:11px;color:var(--dim)}
#painting .knobs div{display:flex;gap:8px;align-items:center;margin-top:5px;flex-wrap:wrap}
#painting .knobs label{display:flex;gap:5px;align-items:center;flex:1;white-space:nowrap}
#painting input[type=range]{flex:1;min-width:50px;accent-color:#9fb0ff}
#painting select,#painting input[type=number]{background:#111428;color:var(--ink);border:1px solid var(--edge);border-radius:6px;padding:2px 4px}
#painting input[type=number]{width:48px}
#voice{border-top:1px solid var(--edge);margin-top:4px;padding-top:8px}
#voice select{flex:1;min-width:0;background:#111428;color:var(--ink);border:1px solid var(--edge);border-radius:6px;padding:3px 4px;font-size:11.5px}`;
document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`);
document.getElementById('c_paint').insertAdjacentHTML('beforeend', `
<div id="painting">
 <div class="view"><img id="pa"><img id="pb"></div>
 <div id="pcap"><span id="ptext">waiting for the first picture…</span><span id="pinfo"></span></div>
 <div id="psaw" style="font-size:12px;color:#7fe3ff;margin:3px 2px 0"></div>
 <div class="knobs">
  <div><label>paint <select id="k_source"><option value="spot">the spot itself</option><option value="word">the nearest word</option><option value="thought">what it thinks</option></select></label>
       <label><input type="checkbox" id="k_sealed" checked> sealed</label>
       <label title="when it circles one area, send it somewhere far"><input type="checkbox" id="k_restless"> restless</label>
       <label title="pictures between where a trip starts and where it ends">images between <input type="number" id="k_per_step" value="6" min="0" max="60"></label></div>
  <div><label>knob: words <input type="range" id="k_words" min="0" max="3" step="0.05" value="1"> <b id="v_words">1.00</b></label>
       <label>picture <input type="range" id="k_picture" min="0" max="2.5" step="0.05" value="1"> <b id="v_picture">1.00</b></label></div>
  <div><label>knob: its mind <input type="range" id="k_mind" min="0.3" max="2" step="0.05" value="1"> <b id="v_mind">1.00</b></label>
       <label>show after <input type="number" id="delay" value="5" min="0" max="60"> s</label></div>
  <div><label title="look at the painting and move toward what is in it">eye <select id="k_eye"><option value="off">closed</option><option value="on">sees its painting</option><option value="shuffled">shuffled (control)</option></select></label>
       <label title="turns: the body turns toward what it saw and walks there. drags: it is slid there">it <select id="k_eye_moves"><option value="turn">turns the body</option><option value="pull">drags it</option></select></label>
       <label>pull <input type="range" id="k_pull" min="0" max="1" step="0.05" value="0.5"> <b id="v_pull">0.50</b></label>
       <label>boredom <input type="range" id="k_boredom" min="0" max="2" step="0.05" value="0.5"> <b id="v_boredom">0.50</b></label></div>
  <div><button class="b" id="freeze">Freeze</button><button class="b" id="black">Black</button>
       <button class="b" id="size">Size</button><button class="b" id="film">Save film</button>
       <button class="b" id="trip">Save trip</button></div>
 </div>
</div>`);
document.getElementById('controls').insertAdjacentHTML('beforeend', `
<div id="voice">
 <div class="row"><label><input type="checkbox" id="speak"> Read its thoughts aloud</label>
  <label>speed <input type="range" id="rate" min="0.6" max="1.6" step="0.05" value="1"></label></div>
 <div class="row"><select id="vname" aria-label="voice"></select></div>
</div>`);
const $ = id => document.getElementById(id);
const post = (path, body) => fetch(path, {method:'POST', headers:{'Content-Type':'application/json'},
  body: JSON.stringify(body)}).then(r => r.json());

let after = -1, waiting = [], guard = {freeze:false, black:false, drop:-1, stops:0}, front = 0, lastShown = 0, heard = 0;
async function poll() {
  try {
    const sent = Date.now();                 // the reply knows of every STOP pressed before this
    const r = await (await fetch('/frames?after=' + after)).json();
    for (const f of r.items) { after = f.i; waiting.push({...f, got: Date.now()}); }
    obey(r.guard);
    hear(r.say);
    $('psaw').textContent = r.saw || '';
    heard = sent;
    $('pinfo').textContent = `${r.count} painted` + (r.skipped ? ` · ${r.skipped} held back` : '')
      + (waiting.length ? ` · ${waiting.length} waiting` : '') + (guard.freeze ? ' · FROZEN' : '');
  } catch (e) {}
  setTimeout(poll, 700);
}
function obey(g) {
  if (g.stops !== guard.stops || g.freeze || g.black) hush();     // STOP silences the voice too
  guard = g;
  waiting = waiting.filter(f => f.i > g.drop);
  $('painting').classList.toggle('black', g.black);
  $('freeze').textContent = g.freeze ? 'Unfreeze' : 'Freeze';
}
const set = c => post('/guard', c).then(r => obey(r.guard));
// A picture is shown only after the delay: time to see it in /preview and stop it before the audience does.
function show() {
  const now = Date.now();
  speakWhenDue(now);
  // due = the delay is over AND the server has been heard from since, so a STOP pressed during the delay is known
  const due = waiting.length ? waiting[0].got + 1000 * $('delay').value : Infinity;
  if (!guard.freeze && now >= due && heard >= due && now - lastShown >= 450) {
    const f = waiting.shift(), imgs = [$('pa'), $('pb')];
    front = 1 - front;
    imgs[front].src = f.img;
    imgs[front].onload = () => { imgs[front].classList.add('on'); imgs[1 - front].classList.remove('on'); };
    $('ptext').textContent = f.caption;
    lastShown = now;
  }
}
for (const id of ['words', 'picture', 'mind', 'pull', 'boredom']) {
  $('k_' + id).oninput = () => $('v_' + id).textContent = (+$('k_' + id).value).toFixed(2);
  $('k_' + id).onchange = () => post('/knob', {[id]: +$('k_' + id).value});
}
$('k_eye_moves').onchange = () => post('/knob', {eye_moves: $('k_eye_moves').value});
$('k_eye').onchange = () => post('/knob', {eye: $('k_eye').value});
$('k_source').onchange = () => post('/knob', {source: $('k_source').value});
$('k_sealed').onchange = () => post('/knob', {sealed: $('k_sealed').checked});
$('k_restless').onchange = () => post('/knob', {restless: $('k_restless').checked});
$('k_per_step').onchange = () => post('/knob', {per_step: +$('k_per_step').value});
$('freeze').onclick = () => set({freeze: !guard.freeze});
$('black').onclick = () => set({black: !guard.black});
const sizes = ['', 'big', 'full'];
let size = 0;
$('size').onclick = () => { size = (size + 1) % sizes.length;
  $('painting').classList.toggle('full', sizes[size] === 'full');
  $('app').classList.toggle('big', sizes[size] === 'big'); };
addEventListener('keydown', e => { if (e.key === 'Escape') set({freeze: true, black: true}); });
$('trip').onclick = async () => { const r = await post('/trip', {}); $('ptext').textContent = `trip saved: ${r.path}`; };
$('film').onclick = async () => { $('ptext').textContent = 'writing the film…';
  const r = await post('/film', {}); $('ptext').textContent = r.ok ? `saved ${r.files.join(', ')} in ${r.folder}` : r.error; };
// ---- the voice: the browser's own speech. Thoughts wait the same delay as pictures; while one is being read,
// only the newest of those that follow is kept, so the voice does not fall further and further behind.
const tts = window.speechSynthesis;
let next = null, lastHeard = '';
function hear(text) {
  if (text && text !== lastHeard) { lastHeard = text; next = {text, got: Date.now()}; }
}
function hush() { next = null; if (tts) tts.cancel(); }
function speakWhenDue(now) {
  if (!tts || !next || !$('speak').checked || tts.speaking || tts.pending) return;
  const due = next.got + 1000 * $('delay').value;
  if (guard.freeze || guard.black || now < due || heard < due) return;
  const u = new SpeechSynthesisUtterance(next.text);
  const v = tts.getVoices().find(v => v.name === $('vname').value);
  if (v) { u.voice = v; u.lang = v.lang; }
  u.rate = +$('rate').value;
  next = null;
  tts.speak(u);
}
function remember(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
function listVoices() {
  if (!tts) return;
  const score = v => (v.lang.startsWith('en') ? 2 : 0) + (/natural/i.test(v.name) ? 1 : 0);
  const all = tts.getVoices().slice().sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name));
  $('vname').replaceChildren(...all.map(v => new Option(v.name, v.name)));
  const kept = remember('voice');
  if (kept && all.some(v => v.name === kept)) $('vname').value = kept;
}
if (tts) { listVoices(); tts.onvoiceschanged = listVoices; }
else { $('speak').disabled = true; $('vname').replaceChildren(new Option('this browser has no speech voices', '')); }
$('speak').onchange = () => { if (!$('speak').checked) tts.cancel(); else { lastHeard = ''; } };
$('vname').onchange = () => { remember('voice', $('vname').value); tts.cancel(); };
addEventListener('beforeunload', () => tts && tts.cancel());
poll(); setInterval(show, 100);   // not requestAnimationFrame: that stops when the window is behind another
})();
