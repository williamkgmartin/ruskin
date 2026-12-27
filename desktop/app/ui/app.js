'use strict';
const { invoke } = window.__TAURI__.core, { listen } = window.__TAURI__.event, { open } = window.__TAURI__.dialog;
const $ = (id) => document.getElementById(id);
const call = (args, input) => invoke('call', { args, input: input === undefined ? null : JSON.stringify(input) });
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const show = (id, on) => { $(id).hidden = !on; };

// ---- setup

const STEPS = { check: [4, 'Preparing'], linux: [10, 'Preparing'], permission: [16, 'Waiting for your permission'], packages: [30, 'Downloading'], test: [92, 'Testing your GPU'] };
const setupView = (view) => ['where', 'installing', 'restart', 'failed'].forEach((v) => show(v, v === view));

async function install() {
  setupView('installing'); $('bar').value = 2; $('now').textContent = 'Preparing';
  try { await invoke('install', { dir: $('dir').value.trim() }); } catch (e) { setupFailed(e); }
}
function setupFailed(message) { $('why').textContent = message; setupView('failed'); }
listen('setup', ({ payload: p }) => {
  if (p.step && STEPS[p.step]) { [$('bar').value, $('now').textContent] = STEPS[p.step]; }
  else if (p.error) setupFailed(p.message);
  else if (p.restart) setupView('restart');
  else if (p.done) main();
});
$('where').onsubmit = (e) => { e.preventDefault(); install(); };
$('again').onclick = install;
$('reboot').onclick = () => invoke('restart');
$('later').onclick = () => window.close();
$('browse').onclick = async () => { const d = await open({ directory: true }); if (d) $('dir').value = d.replace(/[\\/]+$/, '') + '\\Ruskin'; };

// ---- new training

const MODELS = [
  ['Qwen4 35B', '29.8 GB', 'unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS'],
  ['Inkling 2 Mini', '16.4 GB', 'unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL'],
  ['Qwen3.8 Flash Next', '77.9 GB', 'unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ3_XXS']];
const PRESETS = [['standard', 'Standard', 'Best quality'], ['fast', 'Fast', 'Trains on fewer experts']];
// setting, label, Ruskin's default, lowest, whole numbers only
const ADVANCED = [['epochs', 'Passes over the data', 1, 0.01], ['lr', 'Learning rate', 0.0002, 1e-8], ['rank', 'LoRA rank', 16, 1, true], ['max_len', 'Longest example (tokens)', 1024, 16, true],
  ['expert_lora_k', 'Experts to adapt per layer', 0, 0, true], ['eval_n', 'Held-out examples', 64, 0, true], ['max_ram_gb', 'Memory limit (GB)', '', 1]];
const modelName = (id) => (MODELS.find((m) => m[2] === id) || [String(id).split(/[\\/]/).pop()])[0];
let data = null, jobs = [], current = null, named = false;

function choice(group, value, title, note, checked) {
  return el('label', { className: 'choice' }, el('input', { type: 'radio', name: group, value, checked }), el('span', { textContent: title }), el('span', { className: 'dim', textContent: note }));
}
MODELS.forEach((m, i) => $('models').append(choice('model', m[2], m[0], m[1], i === 0)));
$('models').append(choice('model', '', 'Other', 'GGUF', false), el('input', { id: 'other', hidden: true, placeholder: 'owner/repository:quant or C:\\model.gguf', spellcheck: false, ariaLabel: 'Other model' }));
PRESETS.forEach((p, i) => $('presets').append(choice('preset', p[0], p[1], p[2], i === 0)));
ADVANCED.forEach(([key, label, def, min, whole]) => $('advanced').append(el('label', { textContent: label }, el('input', { id: 'a-' + key, type: 'number', step: whole ? 1 : 'any', min, value: def, placeholder: 'Auto' }))));
const picked = (group) => document.querySelector(`input[name=${group}]:checked`).value;
$('models').onchange = () => { show('other', picked('model') === ''); if (picked('model') === '') $('other').focus(); };
$('name').oninput = () => { named = $('name').value !== ''; };

function setData(d, file) {
  data = d && { ...d, file };
  $('file').textContent = d ? file : 'No file chosen';
  $('file-note').textContent = d ? `${d.examples.toLocaleString()} examples` + (d.skipped ? `, ${d.skipped.toLocaleString()} skipped (${d.problem})` : '') : 'JSONL, CSV or Parquet';
  show('sample', !!(d && d.sample));
  if (d && d.sample) { $('s-prompt').textContent = d.sample.prompt; $('s-reply').textContent = d.sample.reply; }
  if (d && !named) $('name').value = file.replace(/\.[^.]*$/, '');
}
function oops(message) { $('oops').textContent = message || ''; show('oops', !!message); }
$('pick').onclick = async () => {
  const path = await open({ filters: [{ name: 'Examples', extensions: ['jsonl', 'json', 'csv', 'parquet'] }] });
  if (!path) return;
  oops(); $('pick').disabled = true; $('file').textContent = path.split(/[\\/]/).pop(); $('file-note').textContent = 'Checking';
  try { setData(await call(['data'], { path }), path.split(/[\\/]/).pop()); } catch (e) { setData(null); oops(e); }
  $('pick').disabled = false;
};
$('new').onsubmit = async (e) => {
  e.preventDefault();
  const model = picked('model') || $('other').value.trim().replace(/^"|"$/g, '');
  if (!model) return oops('Choose a model.');
  if (!data) return oops('Choose your examples.');
  const args = { model, data: data.path, preset: picked('preset') };
  for (const [key, , def] of ADVANCED) { const v = $('a-' + key).value; if (v !== '' && Number(v) !== def) args[key] = Number(v); }
  oops(); $('go').disabled = true;
  try {
    const busy = active(), job = await call(['jobs', 'add'], { kind: 'train', name: $('name').value.trim() || modelName(model), args });
    files[data.path] = data; localStorage.files = JSON.stringify(files);
    await call(['jobs', 'start']);
    if (!busy) current = job.id;
    await refresh();
  } catch (err) { oops(err); }
  $('go').disabled = false;
};
// What each clean copy was called, for Duplicate
let files = {}; try { files = JSON.parse(localStorage.files || '{}'); } catch { /* start over */ }

function duplicate(j) {
  const known = MODELS.some((m) => m[2] === j.args.model);
  document.querySelector(`input[name=model][value="${known ? j.args.model : ''}"]`).checked = true;
  $('other').value = known ? '' : j.args.model; show('other', !known);
  document.querySelector(`input[name=preset][value="${j.args.preset || 'standard'}"]`).checked = true;
  for (const [key, , def] of ADVANCED) $('a-' + key).value = j.args[key] ?? def;
  const d = files[j.args.data];
  if (d) setData(d, d.file); else setData(null);
  $('name').value = j.name; named = true;
  current = null; draw();
}

// ---- queue

const active = () => jobs.find((j) => j.status === 'running');
const pct = (j) => (j.progress && j.progress.steps ? Math.floor((100 * j.progress.step) / j.progress.steps) : 0);
const num = (v, d = 2) => (v == null ? '–' : v.toFixed(d));
const held = (j) => j.held_out && j.held_out.trained;
function doing(j) {
  if (j.status === 'running') return j.stop ? 'stopping' : j.progress ? `${pct(j)}%` : j.download ? `downloading ${j.download.percent}%` : 'preparing';
  if (j.status === 'done' && held(j)) return `held-out loss ${num(j.held_out.base.loss)} → ${num(j.held_out.trained.loss)}`;
  return { queued: 'queued', done: 'finished', stopped: 'stopped', failed: 'failed' }[j.status];
}
function action(j) {
  return { queued: ['Remove', 'remove'], running: [j.stop ? 'Stop now' : 'Stop', 'stop'], stopped: ['Continue', 'retry'], failed: ['Try again', 'retry'], done: ['Remove', 'remove'] }[j.status];
}
async function act(j) {
  const [, cmd] = action(j);
  if (cmd === 'remove' && j.status === 'done' && !confirm(`Delete ${j.name}?`)) return;
  try {
    await call(['jobs', cmd, String(j.id)]);
    if (cmd === 'retry') await call(['jobs', 'start']);
    if (cmd === 'remove' && current === j.id) current = null;
  } catch { /* it changed meanwhile: the refresh shows how */ }
  refresh();
}
let drawn = '';
function drawQueue() {
  const key = JSON.stringify(jobs.map((j) => [j.id, j.name, doing(j), action(j)]));
  if (key === drawn) return; // leaves focus and hover alone
  drawn = key;
  document.querySelectorAll('.queue').forEach((q) => {
    const focus = q.contains(document.activeElement) && document.activeElement.dataset.key;
    q.hidden = !jobs.length;
    q.querySelector('ul').replaceChildren(...jobs.map((j) => {
      const o = el('button', { type: 'button', className: 'open', onclick: () => { current = j.id; refresh(); } }, el('span', { textContent: j.name }), el('span', { className: 'dim', textContent: `${modelName(j.args.model)}, ${doing(j)}` }));
      const a = el('button', { type: 'button', className: 'act', textContent: action(j)[0], ariaLabel: `${action(j)[0]} ${j.name}`, onclick: () => act(j) });
      o.dataset.key = 'o' + j.id; a.dataset.key = 'a' + j.id;
      return el('li', {}, o, a);
    }));
    if (focus) q.querySelector(`[data-key=${focus}]`)?.focus();
  });
}

// ---- one job

function chart(points) {
  const svg = $('chart'), L = 48, R = 708, T = 14, B = 222;
  svg.parentElement.hidden = points.length < 2;
  if (points.length < 2) return;
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]), x0 = xs[0], x1 = xs[xs.length - 1];
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const X = (v) => (L + ((v - x0) / (x1 - x0)) * (R - L)).toFixed(1), Y = (v) => (B - ((v - lo) / (hi - lo)) * (B - T)).toFixed(1);
  const d = points.map((p, i) => (i ? 'L' : 'M') + X(p[0]) + ' ' + Y(p[1])).join('');
  svg.innerHTML = `<path d="M${L} ${T}H${R}M${L} ${(T + B) / 2}H${R}M${L} ${B}H${R}" stroke="#e3e9e3"/><text x="0" y="${T + 5}">${hi.toFixed(2)}</text><text x="0" y="${B + 5}">${lo.toFixed(2)}</text>` +
    `<text x="${L}" y="${B + 26}">${x0}</text><text x="${R}" y="${B + 26}" text-anchor="end">${x1}</text><path d="${d}" fill="none" stroke="#2f6239" stroke-width="2.5" stroke-linejoin="round"/>`;
}
const lasting = (s) => (s < 90 ? 'about a minute' : s < 5400 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`);
function drawJob(j) {
  const p = j.progress || {}, h = j.held_out || {}, running = j.status === 'running';
  $('j-name').textContent = j.name;
  $('j-sub').textContent = `${modelName(j.args.model)}, ` + (running && !j.stop && p.steps && p.step_s ? lasting((p.steps - p.step) * p.step_s) + ' left' : j.status === 'done' ? 'finished' : doing(j));
  const bar = $('j-bar');
  bar.value = j.status === 'done' ? 100 : p.steps ? pct(j) : j.download ? j.download.percent : 0;
  $('j-act').textContent = action(j)[0]; $('j-act').onclick = () => act(j);
  $('j-copy').onclick = () => duplicate(j);
  $('j-error').textContent = j.error || ''; show('j-error', j.status === 'failed');
  chart(j.curve);
  const facts = [['Step', p.step ? (p.steps ? `${p.step} of ${p.steps}` : p.step) : '–'], ['Loss', num(p.loss, 3)], ['Speed', p.tok_s ? `${Math.round(p.tok_s).toLocaleString()} tokens/s` : '–'], ['VRAM', p.vram_gb ? `${num(p.vram_gb, 1)} GB` : '–']];
  if (j.download) facts.unshift(['Download', `${j.download.done} of ${j.download.total}`]);
  $('facts').replaceChildren(...facts.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: v })]));
  const n = h.base && h.base.examples, none = j.status === 'done' && !h.base;
  $('h-title').textContent = 'Held-out examples' + (n ? ` (${n})` : '');
  const percent = (s) => (s ? `${Math.round(100 * s.exact)}%` : '–');
  $('held').replaceChildren(...(none ? [el('tr', {}, el('td', { colSpan: 3, textContent: 'Too few examples to compare' }))] :
    [['Loss', num(h.base?.loss), num(h.trained?.loss)], ['Exact matches', percent(h.base), percent(h.trained)]].map((r) => el('tr', {}, ...r.map((t) => el('td', { textContent: t }))))));
  $('log').textContent = j.log.join('\n');
}

function draw() {
  drawQueue();
  const a = active(), waiting = jobs.filter((j) => j.status === 'queued').length;
  show('new', current === null); show('job', current !== null);
  $('go').textContent = a ? 'Add to queue' : 'Start training';
  $('status').textContent = a ? `Training ${a.name}, ${doing(a)}` + (waiting ? `, ${waiting} queued` : '') : 'Idle';
}
$('j-new').onclick = () => { current = null; draw(); };

let turn = 0;
async function refresh() {
  const mine = ++turn;
  try {
    const list = await call(['jobs', 'list']), id = current;
    const j = id !== null && list.some((x) => x.id === id) ? await call(['jobs', 'show', String(id)]) : null;
    if (mine !== turn) return; // a newer refresh is on its way
    jobs = list;
    if (id === current) { if (j) drawJob(j); else current = null; }
    draw();
  } catch { /* the next one may work */ }
  clearTimeout(refresh.timer);
  refresh.timer = setTimeout(refresh, active() ? 2000 : 6000);
}

async function main() {
  show('setup', false); show('app', true);
  call(['check']).then((c) => { $('gpu').textContent = c.pc.gpu || ""; }).catch(() => {});
  await refresh();
  if (active()) { current = active().id; refresh(); }
  if (jobs.some((j) => j.status === 'running' || j.status === 'queued')) call(['jobs', 'start']).catch(() => {}); // cut off by a restart
}

(async () => {
  const s = await invoke('state');
  $('dir').value = s.dir;
  if (s.ready) return main();
  show('setup', true);
  if (s.resumed || s.update) install(); else setupView('where');
})();
