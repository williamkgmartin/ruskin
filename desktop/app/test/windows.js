// node test/windows.js Ruskin.exe: the real window on Windows without a GPU: install, queue a job, see why it failed, reopen.
const { chromium } = require('playwright-core'), { spawn, execSync } = require('child_process'), fs = require('fs'), assert = require('assert');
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
  await quit(w);

  w = await launch(); assert(await w.page.isVisible('#app')); say('reopened without setup');
  await w.page.waitForSelector('#new .queue li'); await shot(w.page, 'reopened'); await quit(w);
  w = await launch(['install', '--resumed', '--no-gpu', '--dir', dir]); assert(await w.page.isVisible('#app')); say('Windows can reopen it after a restart'); await quit(w);
  process.exit(0);
})().catch(async (e) => { console.error(e);
  try { console.log(execSync(`pwsh -NoProfile -File "${__dirname}\\screen.ps1"`, { maxBuffer: 1e8 }).toString()); } catch (x) { console.error(x.message); }
  try { console.log(execSync('type "D:\\Ruskin app\\setup.log" "D:\\Ruskin app\\events.log"', { shell: 'cmd' }).toString().slice(-3000)); } catch {} process.exit(1); });
