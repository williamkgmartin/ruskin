// node test/ui.js [screenshot folder]: the page in Chromium, the real queue, serving and dataset check, stand-ins for ruskin and ruskinfer.
// PYTHON must be able to import ruskin (for the dataset check).
const { chromium } = require('playwright'), { spawn, execFileSync } = require('child_process');
const fs = require('fs'), path = require('path'), os = require('os'), assert = require('assert');
const here = path.join(__dirname, '..'), jobsDir = path.join(here, '../jobs'), shots = process.argv[2];
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ui-')), python = process.env.PYTHON || 'python3';
fs.mkdirSync(tmp + '/bin');
const fake = execFileSync('python3', ['-c', 'import test_jobs; print(test_jobs.FAKE)'], { cwd: jobsDir }).toString();
fs.writeFileSync(tmp + '/bin/ruskin', fake, { mode: 0o755 });
fs.copyFileSync(jobsDir + '/fake_ruskinfer.py', tmp + '/bin/ruskinfer'); fs.chmodSync(tmp + '/bin/ruskinfer', 0o755);
fs.writeFileSync(tmp + '/bin/python', '#!/bin/sh\nshift 2\nexec "$@"\n', { mode: 0o755 }); // serve.py finds the file for a model's name with it: here the name will do
const env = { ...process.env, RUSKIN_JOBS: tmp + '/jobs', RUSKIN_BIN: tmp + '/bin', PYTHONDONTWRITEBYTECODE: '1' };
const rows = (n) => Array.from({ length: n }, (_, i) => JSON.stringify({ prompt: `My order ${i} arrived with a cracked lid. What do I do?`, completion: 'Send us a photo and we’ll post a new lid today.' })).join('\n');
fs.writeFileSync(tmp + '/support replies.jsonl', '\ufeff' + rows(200) + '\nbroken\n');
fs.writeFileSync(tmp + '/bad.csv', 'a,b\n1,2\n');

(async () => {
  const ram = { ram: 32, limit: 16, min: 4, max: 28, running: ['Ubuntu'] };
  const browser = await chromium.launch(), errors = [], asked = [];
  const page = async (state) => {
    const p = await browser.newPage({ viewport: { width: 1180, height: 860 } });
    p.setDefaultTimeout(8000); p.on('pageerror', (e) => errors.push(e.message));
    await p.exposeFunction('backend', async (cmd, a) => {
      if (cmd === 'state') return { dir: 'C:\\Users\\me\\AppData\\Local\\Ruskin', ready: true, resumed: false, update: false, ...state };
      if (cmd !== 'call') return null;
      if (a.args[0] === 'check') return { pc: { gpu: 'NVIDIA RTX 4060' } };
      if (a.args[0] === 'memory') {
        if (a.args[1] === '5') return { __error: 'Linux did not start with this limit, so the old one is back.' };
        if (a.args[1]) ram.limit = Number(a.args[1]);
        return { ...ram };
      }
      if (a.args[1] === 'start') { spawn('python3', [`${jobsDir}/${a.args[0]}.py`, 'run'], { env, stdio: 'ignore' }); return null; }
      const [exe, file, rest] = a.args[0] === 'data' ? [python, 'data_check', []] : ['python3', a.args[0], a.args.slice(1)];
      return new Promise((done) => {
        const c = spawn(exe, [`${jobsDir}/${file}.py`, ...rest], { env }); let out = '';
        c.stdout.on('data', (d) => { out += d; }); c.stdin.end(a.input || '');
        c.on('close', (code) => { const v = JSON.parse(out); done(code ? { __error: v.error } : v); });
      });
    });
    await p.exposeFunction('question', (text) => { asked.push(text); return !p.decline; });
    await p.addInitScript(() => {
      window.confirm = window.alert = () => { throw new Error('Tauri does not wait for these'); };
      const heard = {}; window.fire = (e, payload) => heard[e]({ payload });
      window.__TAURI__ = { event: { listen: (e, f) => { heard[e] = f; } }, dialog: { open: async () => window.pickNext, confirm: (text) => window.question(text) },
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
  // Memory: nothing changes without a yes
  const slide = (gb) => p.fill('#m-gb', String(gb)), note = () => p.textContent('#m-note');
  assert.equal(await p.textContent('#m-text'), 'Ruskin can use 16 of 32 GB'); assert(await p.isHidden('#m-set'));
  assert.equal(await p.getAttribute('#m-gb', 'max'), '28');
  await slide(28); assert.equal(await p.textContent('#m-text'), 'Let Ruskin use 28 of 32 GB'); assert.match(await note(), /^Leaves 4 GB for Windows/); await shot(p, 'memory');
  p.decline = true; asked.length = 0; await p.click('#m-set'); await p.waitForSelector('#m-set:enabled'); p.decline = false;
  assert.deepEqual(asked, ['Let Linux use up to 28 GB? This counts for everything in WSL and restarts it now. It closes Ubuntu.']); assert.equal(ram.limit, 16);
  await p.click('#m-set'); await p.waitForSelector('#m-set', { state: 'hidden' }); assert.equal(ram.limit, 28);
  await slide(5); await p.click('#m-set'); await p.waitForSelector('text=the old one is back'); assert.equal(ram.limit, 28); await slide(28); assert(await p.isHidden('#m-oops'));
  const set = async (steps) => p.evaluate((n) => { ADVANCED.length = 7; ADVANCED[7] = ['steps', '', 0]; if (!document.getElementById('a-steps')) { const i = document.createElement('input'); i.id = 'a-steps'; document.getElementById('advanced').append(i); } document.getElementById('a-steps').value = n; }, steps);
  await set(90); await p.click('#go'); await p.waitForSelector('#job');
  await p.waitForSelector('#chart path');
  assert(await p.isDisabled('#m-gb')); assert.match(await note(), /when nothing is running/);
  await p.click('#j-copy'); assert.equal(await p.textContent('#go'), 'Add to queue');
  assert.equal(await p.textContent('#file'), 'support replies.jsonl');
  await p.click('text=Inkling 2 Mini'); await p.fill('#name', 'second'); await set(8); await p.click('#go');
  await p.waitForFunction(() => document.querySelectorAll('#new .queue li').length === 2);
  await p.click('text=Other'); await p.fill('#other', 'bad'); await p.fill('#name', 'a name that is far too long to fit in the queue without being cut off'); await p.click('#go');
  await p.waitForFunction(() => document.querySelectorAll('#new .queue li').length === 3); await shot(p, 'queued');
  await p.click('#new .queue li:first-child .open'); await p.waitForSelector('#job'); await shot(p, 'running');
  await p.waitForFunction(() => /finished/.test(document.getElementById('j-sub').textContent), null, { timeout: 30000 });
  assert.match(await p.textContent('#held'), /Loss2\.000\.02Exact matches0%90%/);
  await p.waitForFunction(() => /failed/.test(document.querySelector('#job .queue li:last-child').textContent), null, { timeout: 30000 }); await shot(p, 'finished');
  await p.click('#job .queue li:last-child .open'); await p.waitForSelector('text=error: model not found'); await shot(p, 'error');
  await p.click('#j-act'); await p.waitForFunction(() => /failed/.test(document.getElementById('j-sub').textContent));
  await p.click('#job .queue li:nth-child(2) .act'); await p.waitForFunction(() => document.querySelectorAll('#job .queue li').length === 2);

  // Serve and chat with what was just trained
  await p.click('[data-tab=serve]'); await p.click('#serve summary:text("Advanced")'); await p.fill('#s-port', process.env.PORT || '8123');
  assert.match(await p.textContent('#s-models'), /second.*support replies|support replies/); await shot(p, 'serve');
  assert(await p.isVisible('#serve #m-gb')); await p.waitForSelector('#m-gb:enabled');
  await p.click('#s-models .choice:has-text("support replies")'); await p.click('#s-go');
  await p.waitForSelector('#s-api:not([hidden])', { timeout: 20000 }); await shot(p, 'serving');
  assert.equal(await p.inputValue('#s-id'), 'support-replies'); assert.equal(await p.textContent('#status'), 'Serving support replies');
  await p.click('#s-chat');
  const say = async (t) => { await p.fill('#c-text', t); await p.press('#c-text', 'Enter'); };
  const quiet = () => p.waitForFunction(() => document.getElementById('c-send').textContent === 'Send');
  const last = (i) => p.textContent(`.replies:last-child > div:nth-child(${i}) > p:not([role])`);
  await say('My order arrived with a cracked lid.'); await quiet();
  assert.equal((await last(1)).trim(), 'Base answer 1 to “My order arrived with a cracked lid.”'); assert.equal((await last(2)).trim(), 'Trained answer 1 to “My order arrived with a cracked lid.”');
  assert.equal(await p.locator('.replies details:not([hidden])').count(), 0); // no thinking unless asked
  await p.check('#c-think'); await say('And now?'); await quiet(); assert.match(await last(2), /^Trained answer 3/); assert.equal(await p.locator('.replies:last-child details:not([hidden])').count(), 2); await shot(p, 'chat');
  await say('fail'); await quiet(); assert.equal(await p.locator('.replies:last-child [role=alert]').count(), 2);
  await p.uncheck('#c-compare'); await say('long'); await p.waitForFunction(() => document.getElementById('c-send').textContent === 'Stop'); await p.waitForTimeout(300); await p.click('#c-send'); await quiet();
  assert.match(await last(1), /^Trained answer 5/); // the failed question was not kept
  await p.click('#c-new'); assert.equal(await p.locator('#turns > *').count(), 0);
  // One GPU: declining keeps serving and the job waits, stopping lets it run
  await p.click('[data-tab=train]'); await p.click('#job .queue li:first-child .open'); await p.waitForFunction(() => document.getElementById('j-name').textContent === 'support replies'); await p.click('#j-copy'); await p.fill('#name', 'later'); await set(60);
  p.decline = true; asked.length = 0; await p.click('#go'); await p.waitForFunction(() => /1 queued/.test(document.getElementById('status').textContent)); p.decline = false;
  assert.deepEqual(asked, ['Stop serving support replies and start training?']); assert.match(await p.textContent('#status'), /^Serving/);
  await p.click('[data-tab=serve]'); await p.click('#s-stop');
  await p.waitForFunction(() => /^Training later/.test(document.getElementById('status').textContent), null, { timeout: 20000 });
  assert(await p.isVisible('#s-busy')); assert(await p.isDisabled('#s-go'));
  await p.waitForFunction(() => document.getElementById('status').textContent === 'Idle', null, { timeout: 30000 });
  await p.click('#s-models .choice:has-text("Other")'); await p.fill('#s-other', 'bad'); await p.click('#s-go');
  await p.waitForSelector('text=Error: model not found'); await shot(p, 'serve failed');
  // Chat straight from a finished job
  await p.click('[data-tab=train]'); await p.click('.queue:visible li:last-child .open'); await p.click('#j-chat'); await shot(p, 'chat loading'); await p.waitForSelector('#c-on:not([hidden])', { timeout: 20000 });
  assert.equal(await p.textContent('#c-name'), 'later'); await say('Hello'); await quiet(); await shot(p, 'chat from job');
  for (const t of ['train', 'serve', 'chat']) {
    await p.click(`[data-tab=${t}]`); await p.setViewportSize({ width: 760, height: 700 }); assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), t); await shot(p, 'narrow ' + t); await p.setViewportSize({ width: 1180, height: 860 });
  }
  await p.click('[data-tab=serve]'); await p.click('#s-stop'); await p.waitForFunction(() => document.getElementById('status').textContent === 'Idle', null, { timeout: 20000 });
  await p.setViewportSize({ width: 760, height: 700 }); assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth)); await shot(p, 'narrow');
  assert.deepEqual(errors, []);
  await browser.close(); fs.rmSync(tmp, { recursive: true, force: true }); console.log('ok');
})().catch((e) => { console.error(e); try { execFileSync('python3', [jobsDir + '/serve.py', 'stop'], { env }); } catch { /* it was not running */ } process.exit(1); });
