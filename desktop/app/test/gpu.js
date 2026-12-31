// The page against the real ruskin and ruskinfer. Needs the GPU, a few minutes, and node with playwright-core.
// RUSKIN_BIN=venv/bin RUSKIN_JOBS=scratch/jobs node test/gpu.js examples.jsonl [model.gguf or owner/repo:quant] [screenshot folder]
// Without a model it takes the first in the list, from the Hugging Face cache or a download. CHROME: a browser to use.
const { chromium } = require('playwright-core'), { spawn } = require('child_process'), path = require('path'), assert = require('assert');
const here = path.join(__dirname, '..'), jobsDir = path.join(here, '../jobs'), [data, model, shots] = process.argv.slice(2), env = { ...process.env, PYTHONDONTWRITEBYTECODE: '1' };
const python = env.RUSKIN_BIN + '/python', born = Date.now(), say = (...a) => console.log(`${((Date.now() - born) / 1000).toFixed(1).padStart(6)} s `, ...a);
assert(data && env.RUSKIN_BIN && env.RUSKIN_JOBS, 'see the top of this file');

// As in ui.js, which tests the page itself with stand-ins
const backend = async (cmd, a) => {
  if (cmd === 'state') return { dir: 'C:\\Ruskin', ready: true, resumed: false, update: false };
  if (cmd !== 'call') return null;
  if (a.args[0] === 'check') return { pc: { gpu: 'NVIDIA' } };
  if (a.args[1] === 'start') { spawn('python3', [`${jobsDir}/${a.args[0]}.py`, 'run'], { env, stdio: 'ignore' }); return null; }
  const [exe, file, rest] = a.args[0] === 'data' ? [python, 'data_check', []] : ['python3', a.args[0], a.args.slice(1)];
  return new Promise((done) => {
    const c = spawn(exe, [`${jobsDir}/${file}.py`, ...rest], { env }); let out = '';
    c.stdout.on('data', (d) => { out += d; }); c.stdin.end(a.input || '');
    c.on('close', (code) => { const v = JSON.parse(out); done(code ? { __error: v.error } : v); });
  });
};

(async () => {
  const browser = await chromium.launch({ executablePath: env.CHROME }), p = await browser.newPage({ viewport: { width: 1180, height: 860 } }), errors = [];
  p.setDefaultTimeout(240000); p.on('pageerror', (e) => errors.push(e.message)); p.on('dialog', (d) => { say('asked:', d.message()); d.accept(); });
  await p.exposeFunction('backend', backend);
  await p.addInitScript((file) => {
    window.__TAURI__ = { event: { listen: () => {} }, dialog: { open: async () => file, confirm: async () => true },
      core: { invoke: async (c, a) => { const v = await window.backend(c, a || {}); if (v && v.__error) throw v.__error; return v; } } };
  }, path.resolve(data));
  // The window's own address: RuskInfer answers pages from there, and not one opened from disk
  await p.route('http://tauri.localhost/**', (r) => r.fulfill({ path: here + '/ui' + new URL(r.request().url()).pathname }));
  await p.context().grantPermissions(['local-network-access'], { origin: 'http://tauri.localhost' }); // Chrome 142 and later ask; the real window has not (CI's window test)
  await p.goto('http://tauri.localhost/index.html');
  const shot = async (name) => { if (shots) await p.screenshot({ path: `${shots}/${name}.png`, fullPage: true }); };
  const text = (id) => p.textContent('#' + id), sub = (re) => p.waitForFunction((s) => new RegExp(s).test(document.getElementById('j-sub').textContent), re.source);
  const step = (n) => p.waitForFunction((n) => parseInt(document.querySelector('#facts dd')?.textContent, 10) >= n, n);
  const add = async (name, steps) => {
    await p.click('#pick'); await p.waitForFunction(() => !document.getElementById('pick').disabled);
    if (model) { await p.click('#models >> text=Other'); await p.fill('#other', model); }
    await p.evaluate((n) => { ADVANCED.length = 7; ADVANCED[7] = ['steps', '', 0]; const i = document.getElementById('a-steps') || document.createElement('input'); i.id = 'a-steps'; document.getElementById('advanced').append(i); i.value = n; }, steps);
    await p.fill('#name', name); await p.click('#go');
  };

  await p.waitForSelector('#new'); await add('real one', 10); await p.waitForSelector('#job');
  await step(3); say(await text('j-sub'), '|', await text('facts'), '|', await text('held')); await shot('training');
  assert.match(await text('j-sub'), /left$/); assert.match(await text('facts'), /VRAM[\d.]+ GB/); assert(await p.isVisible('#chart path')); assert.match(await text('held'), /^Loss[\d.]+–/);
  await p.click('#j-act'); await sub(/stopped/); const at = parseInt(await p.textContent('#facts dd'), 10); say('stopped at step', at); assert(at < 10); await shot('stopped');
  await p.click('#j-act'); await sub(/finished/); say('continued:', await text('facts'), '|', await text('held')); await shot('finished');
  assert.match(await text('held'), /^Loss[\d.]+\d[\d.]+Exact/); assert.match(await text('facts'), /10 of 10/);

  await p.click('#j-chat'); const asked = Date.now(); const seen = new Set();
  const watch = setInterval(async () => { try { seen.add(await text('c-why')); } catch { /* closing */ } }, 500);
  await p.waitForSelector('#c-on:not([hidden])'); clearInterval(watch); say(`chat ready after ${Math.round((Date.now() - asked) / 1000)} s;`, [...seen].join(' > '));
  await p.fill('#c-text', 'A shop sells pens at $3 each. Tom buys 4 pens and pays with a $20 note. How much change does he get?'); await p.press('#c-text', 'Enter');
  await p.waitForFunction(() => document.getElementById('c-send').textContent === 'Send'); await shot('chat');
  const [base, mine] = await Promise.all([1, 2].map((i) => p.textContent(`.replies > div:nth-child(${i}) > p:not([role])`)));
  say('base:', JSON.stringify(base)); say('trained:', JSON.stringify(mine)); assert(base && mine); assert.notEqual(base, mine);
  assert.equal(await p.locator('.replies [role=alert]').count(), 0);

  // Training takes over from serving, with the whole GPU
  await p.click('[data-tab=train]'); await p.click('#j-copy'); await add('after serving', 2); await p.click('.queue:visible li:last-child .open');
  await p.waitForFunction(() => document.getElementById('j-name').textContent === 'after serving'); await sub(/finished/); say('trained after serving:', await text('facts')); assert.equal(await text('status'), 'Idle');
  assert.deepEqual(errors, []); await browser.close(); say('ok');
})().catch((e) => { console.error(e); spawn('python3', [`${jobsDir}/serve.py`, 'stop'], { env, stdio: 'ignore' }); process.exit(1); });
