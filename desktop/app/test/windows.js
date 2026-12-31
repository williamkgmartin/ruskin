// node test/windows.js Ruskin.exe: the real window on Windows without a GPU: install, queue a job, see why it failed, serve, chat, reopen.
const { chromium } = require('playwright-core'), { spawn, execSync, execFileSync } = require('child_process'), fs = require('fs'), assert = require('assert');
const exe = process.argv[2], dir = 'D:\\Ruskin app', t0 = Date.now();
const say = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s] ${s}`);
const env = { ...process.env, RUSKIN_NO_GPU: '1', WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: '--remote-debugging-port=9333' };
async function launch(args = []) {
  const app = spawn(exe, args, { env, stdio: 'ignore' });
  app.on('exit', (code, signal) => say(`app ended: ${code ?? signal}`)); app.on('error', (e) => say(e.message));
  for (let i = 0; ; i++) {
    try {
      const browser = await chromium.connectOverCDP('http://127.0.0.1:9333');
      const page = browser.contexts()[0].pages()[0];
      await page.waitForSelector('#setup:not([hidden]), #app:not([hidden])', { timeout: 30000 });
      page.on('pageerror', (e) => say('page error: ' + e.message));
      return { app, page };
    } catch (e) { if (i > 60) throw e; await new Promise((r) => setTimeout(r, 500)); }
  }
}
async function quit({ app }) { app.kill(); await new Promise((r) => setTimeout(r, 3000)); }
// Do something that must ask first, and answer the question in Windows' own dialog
async function answered(answer, act) {
  const p = spawn('pwsh', ['-NoProfile', '-File', __dirname + '\\answer.ps1', answer]); let text = '';
  for (const s of [p.stdout, p.stderr]) s.on('data', (d) => { text += d; });
  const end = new Promise((r) => p.on('close', r)); await act();
  assert.equal(await end, 0, text); say(`asked: ${text.trim()} -> ${answer}`);
}
async function shot(page, name) {
  const text = (await page.screenshot({ type: 'jpeg', quality: 45 })).toString('base64');
  console.log(`PICTURE ${name}`); for (let i = 0; i < text.length; i += 4000) console.log(`B64 ${text.slice(i, i + 4000)}`);
}
(async () => {
  let w = await launch(); say('window open');
  assert(await w.page.isVisible('#where')); await shot(w.page, 'setup');
  await w.page.fill('#dir', dir); await w.page.click('#where .primary');
  await w.page.waitForSelector('#app:not([hidden]), #failed:not([hidden]), #restart:not([hidden])', { timeout: 480000 });
  assert(await w.page.isVisible('#app'), await w.page.textContent('#why')); say('installed');

  fs.writeFileSync('D:\\my examples é.csv', '\ufeffPrompt,Completion\r\n' + Array.from({ length: 30 }, (_, i) => `Question ${i},"Answer, ${i}"\r\n`).join(''));
  await w.page.evaluate(async () => setData(await call(['data'], { path: 'D:\\my examples é.csv' }), 'my examples é.csv')); // the file dialog is Windows' own
  assert.match(await w.page.textContent('#file-note'), /^30 examples$/); say('dataset checked');
  await w.page.click('#go');
  await w.page.waitForSelector('#j-error:not([hidden])', { timeout: 120000 }); await shot(w.page, 'job');
  assert.match(await w.page.textContent('#j-error'), /CUDA GPU not detected/); say('job ran and explained itself');

  // Memory: a limit someone set before, moved with the slider, measured inside Linux after WSL restarted
  const config = process.env.USERPROFILE + '\\.wslconfig', memGB = () => Number(execFileSync('wsl', ['-d', 'RuskinDesktop', '--exec', 'grep', 'MemTotal', '/proc/meminfo']).toString().match(/\d+/)[0]) / 1048576;
  fs.writeFileSync(config, '[wsl2]\r\nmemory=5GB # mine\r\nswap=1GB\r\n'); execSync('wsl --shutdown'); const small = memGB(); assert(small > 4 && small < 5, small);
  await w.page.evaluate(() => readMemory()); await w.page.click('#j-new'); assert.match(await w.page.textContent('#m-text'), /can use 5 of/);
  const top = Number(await w.page.getAttribute('#m-gb', 'max')); assert(top >= 8, top);
  await w.page.fill('#m-gb', String(top)); await shot(w.page, 'memory');
  await answered('no', () => w.page.click('#m-set')); await w.page.waitForSelector('#m-set:enabled', { timeout: 60000 }); assert.match(fs.readFileSync(config, 'utf8'), /memory=5GB/);
  await answered('yes', () => w.page.click('#m-set')); await w.page.waitForSelector('#m-set', { state: 'hidden', timeout: 180000 });
  assert(await w.page.isHidden('#m-oops'), await w.page.textContent('#m-oops'));
  assert.equal(fs.readFileSync(config, 'utf8'), `[wsl2]\r\nmemory=${top}GB # mine\r\nswap=1GB\r\n`); assert.match(fs.readFileSync(config + '.before-ruskin', 'utf8'), /memory=5GB/);
  const big = memGB(); assert(big > top * 0.93 && big <= top, big); say(`memory in Linux: ${small.toFixed(1)} GB, then ${big.toFixed(1)} of ${top}`);

  // Serve and chat: the real RuskInfer explains what is wrong, then a stand-in answers in its place
  const serve = async (model) => { await w.page.click('[data-tab=serve]'); await w.page.click('#s-models .choice:has-text("Other")'); await w.page.fill('#s-other', model); await w.page.click('#s-go'); };
  const chat = async (text) => {
    await w.page.click('[data-tab=chat]'); await w.page.waitForSelector('#c-on:not([hidden])', { timeout: 60000 });
    await w.page.fill('#c-text', text); await w.page.press('#c-text', 'Enter');
    await w.page.waitForFunction((t) => document.querySelector('.replies:last-child > div > p')?.textContent.includes(`“${t}”`), text, { timeout: 20000 });
  };
  await serve('D:\\none.gguf'); await w.page.waitForSelector('#s-oops:not([hidden])', { timeout: 120000 }); say('serving explained itself: ' + await w.page.textContent('#s-oops'));
  execFileSync('wsl', ['-d', 'RuskinDesktop', '--user', 'ruskin', '--exec', 'tee', '/home/ruskin/env/bin/ruskinfer'], { input: fs.readFileSync(__dirname + '/../../jobs/fake_ruskinfer.py', 'utf8').replace(/\r/g, ''), stdio: ['pipe', 'ignore', 'inherit'] });
  await serve('m'); await chat('Hello é'); await shot(w.page, 'chat'); say('chat answered from Linux');
  await quit(w); await new Promise((r) => setTimeout(r, 75000)); // longer than WSL's idle shutdown
  w = await launch(); await chat('Still there?'); say('kept serving while the window was closed');
  await w.page.click('[data-tab=serve]'); await w.page.click('#s-stop'); await w.page.waitForFunction(() => document.getElementById('status').textContent === 'Idle', null, { timeout: 60000 }); say('stopped');
  await quit(w);

  w = await launch(); assert(await w.page.isVisible('#app')); say('reopened without setup');
  await w.page.waitForSelector('#new .queue li'); await shot(w.page, 'reopened'); await quit(w);
  w = await launch(['install', '--resumed', '--no-gpu', '--dir', dir]); assert(await w.page.isVisible('#app')); say('Windows can reopen it after a restart'); await quit(w);
  process.exit(0);
})().catch(async (e) => { console.error(e);
  try { console.log(execSync(`pwsh -NoProfile -File "${__dirname}\\screen.ps1"`, { maxBuffer: 1e8 }).toString()); } catch (x) { console.error(x.message); }
  try { console.log(execSync('type "D:\\Ruskin app\\setup.log" "D:\\Ruskin app\\events.log"', { shell: 'cmd' }).toString().slice(-3000)); } catch {} process.exit(1); });
