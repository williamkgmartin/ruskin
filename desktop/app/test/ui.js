// node test/ui.js [screenshot folder]: the page in Chromium, the real queue and dataset check, a stand-in for ruskin train.
// PYTHON must be able to import ruskin (for the dataset check).
const { chromium } = require('playwright'), { spawnSync, spawn, execFileSync } = require('child_process');
const fs = require('fs'), path = require('path'), os = require('os'), assert = require('assert');
const here = path.join(__dirname, '..'), jobsDir = path.join(here, '../jobs'), shots = process.argv[2];
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ui-')), python = process.env.PYTHON || 'python3';
fs.mkdirSync(tmp + '/bin');
const fake = execFileSync('python3', ['-c', 'import test_jobs; print(test_jobs.FAKE)'], { cwd: jobsDir }).toString();
fs.writeFileSync(tmp + '/bin/ruskin', fake, { mode: 0o755 });
const env = { ...process.env, RUSKIN_JOBS: tmp + '/jobs', RUSKIN_BIN: tmp + '/bin', PYTHONDONTWRITEBYTECODE: '1' };
const rows = (n) => Array.from({ length: n }, (_, i) => JSON.stringify({ prompt: `My order ${i} arrived with a cracked lid. What do I do?`, completion: 'Send us a photo and we’ll post a new lid today.' })).join('\n');
fs.writeFileSync(tmp + '/support replies.jsonl', '\ufeff' + rows(200) + '\nbroken\n');
fs.writeFileSync(tmp + '/bad.csv', 'a,b\n1,2\n');

(async () => {
  const browser = await chromium.launch(), errors = [];
  const page = async (state) => {
    const p = await browser.newPage({ viewport: { width: 1180, height: 860 } });
    p.setDefaultTimeout(8000); p.on('pageerror', (e) => errors.push(e.message)); p.on('dialog', (d) => d.accept());
    await p.exposeFunction('backend', (cmd, a) => {
      if (cmd === 'state') return { dir: 'C:\\Users\\me\\AppData\\Local\\Ruskin', ready: true, resumed: false, update: false, ...state };
      if (cmd !== 'call') return null;
      if (a.args[0] === 'check') return { pc: { gpu: 'NVIDIA RTX 4060' } };
      if (a.args[1] === 'start') { spawn('python3', [jobsDir + '/jobs.py', 'run'], { env, stdio: 'ignore' }); return null; }
      const r = a.args[0] === 'data' ? spawnSync(python, [jobsDir + '/data_check.py'], { env, input: a.input }) : spawnSync('python3', [jobsDir + '/jobs.py', ...a.args.slice(1)], { env, input: a.input || '' });
      const v = JSON.parse(r.stdout.toString()); if (r.status) return { __error: v.error }; return v;
    });
    await p.addInitScript(() => {
      const heard = {}; window.fire = (e, payload) => heard[e]({ payload });
      window.__TAURI__ = { event: { listen: (e, f) => { heard[e] = f; } }, dialog: { open: async () => window.pickNext },
        core: { invoke: async (c, a) => { const v = await window.backend(c, a || {}); if (v && v.__error) throw v.__error; return v; } } };
    });
    await p.goto('file://' + here + '/ui/index.html');
    return p;
  };
  const shot = async (p, name) => { if (shots) await p.screenshot({ path: `${shots}/${name}.png`, fullPage: true }); };

  // Setup
  const s = await page({ ready: false });
  await shot(s, 'setup');
  await s.click('#where .primary');
  await s.evaluate(() => window.fire('setup', { step: 'packages' }));
  assert.equal(await s.textContent('#now'), 'Downloading'); await shot(s, 'installing');
  await s.evaluate(() => window.fire('setup', { error: 'gpu', message: 'No NVIDIA graphics card or driver found.' }));
  assert(await s.isVisible('text=No NVIDIA')); await shot(s, 'failed');
  await s.evaluate(() => window.fire('setup', { restart: true })); assert(await s.isVisible('text=Restart now')); await shot(s, 'restart');
  await s.evaluate(() => window.fire('setup', { done: true })); await s.waitForSelector('#new');
  const r = await page({ ready: false, resumed: true }); await r.waitForSelector('#installing'); // goes on by itself

  // Train
  const p = await page({});
  await p.waitForSelector('#new');
  await p.click('#go'); assert(await p.isVisible('text=Choose your examples.'));
  const pick = async (f) => { await p.evaluate((f) => { window.pickNext = f; }, tmp + '/' + f); await p.click('#pick'); await p.waitForFunction(() => !document.getElementById('pick').disabled, null, { timeout: 30000 }); };
  await pick('bad.csv'); assert(await p.isVisible('text=No usable examples.'));
  await pick('support replies.jsonl');
  assert.equal(await p.textContent('#file-note'), '200 examples, 1 skipped (Line 201: not valid JSON)');
  assert.equal(await p.inputValue('#name'), 'support replies');
  await shot(p, 'new');
  const set = async (steps) => p.evaluate((n) => { ADVANCED.length = 7; ADVANCED[7] = ['steps', '', 0]; if (!document.getElementById('a-steps')) { const i = document.createElement('input'); i.id = 'a-steps'; document.getElementById('advanced').append(i); } document.getElementById('a-steps').value = n; }, steps);
  await set(60); await p.click('#go'); await p.waitForSelector('#job');
  await p.waitForSelector('#chart path');
  await p.click('#j-copy'); assert.equal(await p.textContent('#go'), 'Add to queue');
  assert.equal(await p.textContent('#file'), 'support replies.jsonl');
  await p.click('text=Inkling 2 Mini'); await p.fill('#name', 'second'); await set(8); await p.click('#go');
  await p.waitForFunction(() => document.querySelectorAll('#new .queue li').length === 2);
  await p.click('text=Other'); await p.fill('#other', 'bad'); await p.fill('#name', 'a name that is far too long to fit in the queue without being cut off'); await p.click('#go');
  await p.waitForFunction(() => document.querySelectorAll('#new .queue li').length === 3); await shot(p, 'queued');
  await p.click('#new .queue li:first-child .open'); await p.waitForSelector('#job'); await shot(p, 'running');
  await p.waitForFunction(() => /finished/.test(document.getElementById('j-sub').textContent), null, { timeout: 30000 });
  assert.match(await p.textContent('#held'), /Loss2\.000\.03Exact matches0%60%/);
  await p.waitForFunction(() => /failed/.test(document.querySelector('#job .queue li:last-child').textContent), null, { timeout: 30000 }); await shot(p, 'finished');
  await p.click('#job .queue li:last-child .open'); await p.waitForSelector('text=error: model not found'); await shot(p, 'error');
  await p.click('#j-act'); await p.waitForFunction(() => /failed/.test(document.getElementById('j-sub').textContent));
  await p.click('#job .queue li:nth-child(2) .act'); await p.waitForFunction(() => document.querySelectorAll('#job .queue li').length === 2);
  await p.setViewportSize({ width: 760, height: 700 }); assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)); await shot(p, 'narrow');
  assert.deepEqual(errors, []);
  await browser.close(); fs.rmSync(tmp, { recursive: true, force: true }); console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
