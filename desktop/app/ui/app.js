'use strict';
const { invoke } = window.__TAURI__.core, { listen } = window.__TAURI__.event, { open, confirm: ask } = window.__TAURI__.dialog;
// Always `await sure(...)`. Tauri's own window.confirm looks like the browser's but gives a promise, which counts as a yes.
const sure = (question) => ask(question, { title: 'Ruskin' });
const $ = (id) => document.getElementById(id);
const call = (args, input) => invoke('call', { args, input: input === undefined ? null : JSON.stringify(input) });
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const show = (id, on) => { $(id).hidden = !on; };

// ---- setup

const STEPS = { check: [4, 'Preparing'], linux: [10, 'Preparing'], permission: [16, 'Waiting for your permission. If you see no question, click the shield in the taskbar.'], packages: [30, 'Downloading'], test: [92, 'Testing your GPU'] };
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

// Training needs the GPU to itself. If serving goes on, the job waits until it stops.
async function startQueue() {
  if (srv.status !== 'off') {
    if (!await sure(`Stop serving ${srv.name} and start training?`)) return;
    await stopServing();
  }
  await call(['jobs', 'start']);
}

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
    const busy = pending(), job = await call(['jobs', 'add'], { kind: 'train', name: $('name').value.trim() || modelName(model), args });
    files[data.path] = data; localStorage.files = JSON.stringify(files);
    if (!busy) current = job.id;
    await startQueue();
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
const pending = () => jobs.some((j) => j.status === 'running' || j.status === 'queued'); // between two jobs nothing is running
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
  if (cmd === 'remove' && j.status === 'done' && !await sure(`Delete ${j.name}?`)) return;
  try {
    await call(['jobs', cmd, String(j.id)]);
    if (cmd === 'retry') await startQueue();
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
  show('j-chat', !!j.adapter && !running && j.status !== 'queued'); $('j-chat').onclick = () => chatWith(j);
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

// ---- serve

let srv = { status: 'off', log: [] }, tab = 'train', starting = false;
const S_PRESETS = [['standard', 'Standard', 'Best quality'], ['fast', 'Fast', 'Prefers experts already on the GPU'], ['turbo', 'Turbo', 'Fastest replies']];
S_PRESETS.forEach((p, i) => $('s-presets').append(choice('s-preset', p[0], p[1], p[2], i === 0)));
const trained = () => jobs.filter((j) => j.adapter && j.status !== 'running' && j.status !== 'queued').reverse();
let listed = null, chosen = false;
function drawModels() {
  const mine = trained(), key = JSON.stringify(mine.map((j) => [j.id, j.name]));
  if (key === listed) return;
  const was = chosen ? picked('s-model') : null, other = $('s-other')?.value || '';
  listed = key;
  const rows = [...mine.map((j) => ['job:' + j.id, j.name, modelName(j.args.model)]), ...MODELS.map((m) => [m[2], m[0], m[1]]), ['', 'Other', 'GGUF']];
  const on = rows.some((r) => r[0] === was) ? was : rows[0][0];
  $('s-models').replaceChildren($('s-models').firstElementChild, ...rows.map((r) => choice('s-model', r[0], r[1], r[2], r[0] === on)),
    el('input', { id: 's-other', hidden: on !== '', value: other, placeholder: 'owner/repository:quant or C:\\model.gguf', spellcheck: false, ariaLabel: 'Other model' }));
}
$('s-models').onchange = () => { chosen = true; show('s-other', picked('s-model') === ''); if (picked('s-model') === '') $('s-other').focus(); };

function loading() {
  if (srv.status === 'stopping') return 'stopping';
  return srv.download ? `downloading ${srv.download.percent}%` : srv.percent != null ? `loading ${srv.percent}%` : 'loading';
}
function serveOops(message) { $('s-oops').textContent = message || ''; show('s-oops', !!message); }
async function startServing(what) {
  if (starting) return;
  serveOops(); starting = true;
  try {
    if (srv.status !== 'off') { if (!await sure(`Stop serving ${srv.name}?`)) return; await stopServing(); }
    const context = $('s-context').value;
    srv = { ...what, status: 'loading', log: [] }; draw();
    srv = await call(['serve', 'set', $('s-port').value], { ...what, preset: picked('s-preset'), context: context ? Number(context) : null });
    await call(['serve', 'start']);
  } catch (e) { srv = { status: 'off', log: [] }; serveOops(e); go('serve'); } finally { starting = false; refresh(); }
}
async function stopServing() { srv = { ...srv, status: 'stopping' }; draw(); srv = await call(['serve', 'stop']); }
const jobModel = (j) => ({ model: j.args.model, name: j.name, adapter: j.adapter });
$('s-new').onsubmit = (e) => {
  e.preventDefault();
  const v = picked('s-model'), j = v.startsWith('job:') && jobs.find((x) => 'job:' + x.id === v), model = v || $('s-other').value.trim().replace(/^"|"$/g, '');
  if (!model) return serveOops('Choose a model.');
  startServing(j ? jobModel(j) : { model, name: modelName(model) });
};
$('s-stop').onclick = async () => {
  try { await stopServing(); if (jobs.some((j) => j.status === 'queued')) await call(['jobs', 'start']); } catch (e) { serveOops(e); }
  refresh();
};
$('s-chat').onclick = () => go('chat');
document.querySelectorAll('[data-copy]').forEach((b) => { b.onclick = async () => { await navigator.clipboard.writeText($(b.dataset.copy).value); b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); }; });
function chatWith(j) { go('chat'); if (srv.status === 'off' || srv.adapter !== j.adapter) startServing(jobModel(j)); }

let failure = null;
function drawServe() {
  drawModels();
  const on = srv.status !== 'off', ready = srv.status === 'ready', busy = !!active();
  show('s-new', !on); show('s-on', on); show('s-busy', busy); $('s-go').disabled = busy || starting; $('j-chat').disabled = busy;
  if (!on && srv.error !== failure) { failure = srv.error; if (failure) serveOops(failure); }
  if (on) {
    failure = null;
    $('s-name').textContent = srv.name; $('s-sub').textContent = ready ? 'Ready' : loading().replace(/^./, (c) => c.toUpperCase());
    show('s-bar', !ready); $('s-bar').value = (srv.download || srv).percent || 0;
    show('s-api', ready); show('s-chat', ready); $('s-stop').disabled = srv.status === 'stopping';
    $('s-url').value = `http://127.0.0.1:${srv.port}/v1`; $('s-id').value = srv.id || '';
  }
  show('s-details', !!srv.log.length); $('s-log').textContent = srv.log.join('\n');
}

// ---- memory: what WSL may use, for training and serving alike

let mem = null, applying = false;
const idle = () => !pending() && srv.status === 'off' && !starting;
async function readMemory() {
  try { mem = await call(['memory']); } catch { return; } // the rest works without it
  $('m-gb').min = mem.min; $('m-gb').max = Math.max(mem.max, mem.limit); $('m-gb').value = mem.limit;
  drawMemory();
}
function drawMemory() {
  show('memory', !!mem && mem.max > mem.min);
  if (!mem) return;
  const gb = Number($('m-gb').value);
  $('m-text').textContent = `${gb === mem.limit ? 'Ruskin can use' : 'Let Ruskin use'} ${gb} of ${mem.ram} GB`;
  $('m-note').textContent = applying ? 'Restarting Linux' : idle() ? `Leaves ${mem.ram - gb} GB for Windows. More is faster.` : 'You can change this when nothing is running.';
  $('m-gb').disabled = applying || !idle();
  show('m-set', gb !== mem.limit); $('m-set').disabled = applying || !idle() || gb > mem.max;
}
$('m-gb').oninput = () => { show('m-oops', false); drawMemory(); };
$('m-set').onclick = async () => {
  const gb = Number($('m-gb').value);
  show('m-oops', false); applying = true; drawMemory();
  try {
    await refresh();
    const { running } = await call(['memory']);
    if (idle() && await sure(`Let Linux use up to ${gb} GB? This counts for everything in WSL and restarts it now.` + (running.length ? ` It closes ${running.join(', ')}.` : ''))) {
      mem = await call(['memory', String(gb)]);
    }
  } catch (e) { $('m-oops').textContent = e; show('m-oops', true); }
  applying = false; drawMemory();
};

// ---- chat: up to two conversations side by side, the served model and the one it was trained from

let chats = { model: [], base: [] }, sending = null, talkingTo = null;
function newChat() { sending?.abort(); chats = { model: [], base: [] }; $('turns').replaceChildren(); $('c-text').focus(); }
$('c-new').onclick = newChat;
$('c-go').onclick = () => go('serve');
function drawChat() {
  const ready = srv.status === 'ready', who = ready ? `${srv.port} ${srv.id}` : talkingTo;
  if (who !== talkingTo) { talkingTo = who; newChat(); $('c-compare').checked = !!srv.adapter; }
  show('c-off', !ready); show('c-on', ready); show('c-both', !!srv.adapter); $('c-name').textContent = srv.name || '';
  $('c-why').textContent = srv.status !== 'off' ? `${srv.name}, ${loading()}` : active() ? 'Training is using the GPU' : 'No model is running'; show('c-go', srv.status === 'off' && !active());
}
async function reply(side, model, box, signal) {
  const text = el('p'), think = el('p'), more = el('details', { hidden: true }, el('summary', { textContent: 'Thoughts' }), think);
  box.append(more, text);
  const past = chats[side], thinkFirst = $('c-think').checked;
  try {
    // Training renders examples without thinking, so that is the default here too
    const r = await fetch(`http://127.0.0.1:${srv.port}/v1/chat/completions`, { method: 'POST', signal, headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model, messages: past, stream: true, chat_template_kwargs: { enable_thinking: thinkFirst } }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `Error ${r.status}`);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = ''; ;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split('\n'); rest = lines.pop();
      const near = $('turns').scrollHeight - $('turns').scrollTop - $('turns').clientHeight < 60;
      for (const line of lines) {
        if (!line.startsWith('data: {')) continue;
        const d = JSON.parse(line.slice(6));
        if (d.error) throw new Error(d.error.message);
        const delta = d.choices?.[0]?.delta || {};
        if (delta.reasoning_content) { more.hidden = false; think.textContent += delta.reasoning_content; }
        if (delta.content) text.textContent += delta.content;
      }
      if (near) $('turns').scrollTop = $('turns').scrollHeight;
    }
  } catch (e) {
    if (e.name !== 'AbortError') box.append(el('p', { role: 'alert', textContent: e instanceof TypeError ? 'No answer from the model.' : e.message }));
  }
  if (past === chats[side]) { if (text.textContent) past.push({ role: 'assistant', content: text.textContent.trim() }); else past.pop(); } // an unanswered question is not part of the conversation
}
$('c-form').onsubmit = async (e) => {
  e.preventDefault();
  if (sending) return sending.abort();
  const content = $('c-text').value.trim();
  if (!content) return;
  $('c-text').value = '';
  const both = !!srv.adapter && $('c-compare').checked, replies = el('div', { className: 'replies' }), mine = new AbortController(), sides = both ? ['base', 'model'] : ['model'];
  sending = mine; $('c-send').textContent = 'Stop';
  $('turns').append(el('p', { className: 'ask', textContent: content }), replies);
  await Promise.all(sides.map((side) => {
    const box = el('div'); if (both) box.append(el('h3', { textContent: side === 'base' ? 'Base' : srv.name }));
    replies.append(box); $('turns').scrollTop = $('turns').scrollHeight;
    chats[side].push({ role: 'user', content });
    return reply(side, side === 'base' ? 'base' : srv.id, box, mine.signal);
  }));
  if (sending === mine) { sending = null; $('c-send').textContent = 'Send'; }
};
$('c-text').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!sending) $('c-form').requestSubmit(); } };

// ---- window

function go(to) {
  tab = to;
  if (to !== 'chat') $(to === 'train' ? 'go' : 's-go').parentElement.after($('memory')); // one setting, on both forms
  ['train', 'serve', 'chat'].forEach((t) => { show(t, t === to); document.querySelector(`[data-tab=${t}]`).setAttribute('aria-pressed', t === to); });
  draw(); refresh();
}
document.querySelectorAll('[data-tab]').forEach((b) => { b.onclick = () => go(b.dataset.tab); });

function draw() {
  drawQueue(); drawServe(); drawChat(); drawMemory();
  const a = active(), waiting = jobs.filter((j) => j.status === 'queued').length, on = srv.status !== 'off';
  show('new', current === null); show('job', current !== null);
  $('go').textContent = pending() ? 'Add to queue' : 'Start training';
  $('status').textContent = (a ? `Training ${a.name}, ${doing(a)}` : on ? (srv.status === 'ready' ? `Serving ${srv.name}` : `${srv.name}, ${loading()}`) : 'Idle') + (waiting ? `, ${waiting} queued` : '');
}
$('j-new').onclick = () => { current = null; draw(); };

let turn = 0;
async function refresh() {
  const mine = ++turn;
  try {
    const id = current;
    const [list, serving] = await Promise.all([call(['jobs', 'list']), call(['serve', 'status'])]);
    const j = id !== null && list.some((x) => x.id === id) ? await call(['jobs', 'show', String(id)]) : null;
    if (mine !== turn) return; // a newer refresh is on its way
    jobs = list;
    if (!starting && srv.status !== 'stopping') srv = serving; else if (serving.status === 'off' && !starting) srv = serving;
    if (id === current) { if (j) drawJob(j); else current = null; }
    draw();
  } catch { /* the next one may work */ }
  clearTimeout(refresh.timer);
  refresh.timer = setTimeout(refresh, pending() || ['loading', 'stopping'].includes(srv.status) ? 2000 : 6000);
}

async function main() {
  show('setup', false); show('app', true);
  call(['check']).then((c) => { $('gpu').textContent = c.pc.gpu || ""; }).catch(() => {});
  readMemory();
  await refresh();
  if (active()) { current = active().id; refresh(); }
  if (srv.status === 'off' && pending()) call(['jobs', 'start']).catch(() => {}); // cut off by a restart
}

(async () => {
  const s = await invoke('state');
  $('dir').value = s.dir;
  if (s.ready) return main();
  show('setup', true);
  if (s.resumed || s.update) install(); else setupView('where');
})();
