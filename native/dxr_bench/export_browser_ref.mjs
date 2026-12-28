// Self-contained zero-dependency exporter for resonant/sponza.html default packets,
// 5-view browser reference depth buffers (1280x800), sponza.compare() metrics,
// and direct-light browser GPU timings on the local GPU.
// Uses an ephemeral 127.0.0.1:0 HTTP server (never touches port 8123) and closes Chrome cleanly on exit.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const OUT_DIR = __dirname;
const REF_DIR = path.join(OUT_DIR, 'browser_ref');
fs.mkdirSync(REF_DIR, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js':   'text/javascript; charset=utf-8',
  '.mjs':  'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.gltf': 'application/json; charset=utf-8',
  '.bin':  'application/octet-stream',
  '.png':  'image/png',
  '.jpg':  'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.css':  'text/css; charset=utf-8',
};

function findChrome() {
  const localApp = process.env.LOCALAPPDATA || '';
  const candidates = [
    path.join(localApp, 'ms-playwright', 'chromium-1243', 'chrome-win64', 'chrome.exe'),
    path.join(localApp, 'ms-playwright', 'chromium-1234', 'chrome-win64', 'chrome.exe'),
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error('Could not locate Chrome or Edge executable.');
}

// Ephemeral HTTP server on 127.0.0.1:0 serving REPO_ROOT + receiving binary POST uploads into OUT_DIR
const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, 'http://127.0.0.1');
  if (req.method === 'POST' && urlObj.pathname === '/__upload') {
    const relName = urlObj.searchParams.get('name') || '';
    const safeName = relName.replace(/[^a-zA-Z0-9._/-]/g, '');
    const destPath = path.resolve(OUT_DIR, safeName);
    if (!destPath.startsWith(OUT_DIR)) {
      res.writeHead(403); res.end('Forbidden'); return;
    }
    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    const ws = fs.createWriteStream(destPath);
    let total = 0;
    req.on('data', chunk => { total += chunk.length; });
    req.pipe(ws);
    ws.on('finish', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, bytes: total, path: destPath }));
    });
    ws.on('error', err => {
      res.writeHead(500); res.end(String(err));
    });
    return;
  }

  let relPath = decodeURIComponent(urlObj.pathname);
  if (relPath.endsWith('/')) relPath += 'index.html';
  const fullPath = path.resolve(REPO_ROOT, relPath.replace(/^\/+/, ''));
  if (!fullPath.startsWith(REPO_ROOT) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
    res.writeHead(404); res.end('Not found'); return;
  }
  const ext = path.extname(fullPath).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(fullPath).pipe(res);
});

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;
console.log(`[export] Ephemeral server listening on ${baseUrl}`);

const chromePath = findChrome();
const userDataDir = path.join(REF_DIR, `.chrome_profile_${process.pid}`);
fs.mkdirSync(userDataDir, { recursive: true });

const chromeArgs = [
  '--headless=new',
  '--no-sandbox',
  '--disable-gpu-sandbox',
  '--enable-unsafe-webgpu',
  '--enable-features=WebGPUExperimentalFeatures',
  '--ignore-gpu-blocklist',
  '--window-size=1280,800',
  `--user-data-dir=${userDataDir}`,
  '--remote-debugging-port=0',
  '--no-first-run',
  '--no-default-browser-check',
  'about:blank',
];
const targetUrl = `${baseUrl}/resonant/sponza.html?hideui=1`;

console.log(`[export] Launching Chrome (${chromePath})...`);
const chrome = spawn(chromePath, chromeArgs, { stdio: ['ignore', 'pipe', 'pipe'] });

let wsUrl = null;
let stderrLog = '';
const waitForWs = new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools WS URL\n' + stderrLog)), 20000);
  const onData = chunk => {
    const s = chunk.toString();
    stderrLog += s;
    const m = s.match(/DevTools listening on (ws:\/\/[^\s]+)/);
    if (m && !wsUrl) {
      wsUrl = m[1];
      clearTimeout(timer);
      resolve(wsUrl);
    }
  };
  chrome.stderr.on('data', onData);
  chrome.stdout.on('data', onData);
  chrome.on('exit', code => {
    if (!wsUrl) { clearTimeout(timer); reject(new Error(`Chrome exited early with code ${code}\n${stderrLog}`)); }
  });
});

async function cleanup() {
  try { chrome.kill('SIGTERM'); } catch {}
  await new Promise(r => setTimeout(r, 400));
  try { chrome.kill('SIGKILL'); } catch {}
  try { server.close(); } catch {}
  try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}

class CdpClient {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    const failPending = reason => {
      for (const { reject } of this.pending.values()) reject(new Error(reason));
      this.pending.clear();
    };
    this.ws.addEventListener('close', () => failPending('CDP WebSocket closed unexpectedly'));
    this.ws.addEventListener('error', () => failPending('CDP WebSocket error'));
    this.ws.addEventListener('message', ev => {
      const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
        else resolve(msg.result);
      } else if (msg.method && this.listeners.has(msg.method)) {
        for (const fn of this.listeners.get(msg.method)) {
          try { fn(msg.params); } catch {}
        }
      }
    });
  }
  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }
  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evalAsync(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
      timeout: 300000,
    });
    if (res.exceptionDetails) {
      const txt = res.exceptionDetails.exception?.description || res.exceptionDetails.text || JSON.stringify(res.exceptionDetails);
      throw new Error(`Page eval error: ${txt}`);
    }
    return res.result?.value;
  }
  close() { try { this.ws.close(); } catch {} }
}

const isTransientNavError = err => /Execution context was destroyed|Cannot find (?:default execution )?context|Inspected target navigated|Promise was collected/i.test(String(err?.message || err));

try {
  const browserWs = await waitForWs;
  const httpBase = browserWs.replace(/^ws:\/\//, 'http://').replace(/\/devtools\/browser\/.*$/, '');
  // Find page target
  let pageWs = null;
  for (let i = 0; i < 40; i++) {
    const targets = await (await fetch(`${httpBase}/json/list`)).json();
    const pg = targets.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
    if (pg?.webSocketDebuggerUrl) { pageWs = pg.webSocketDebuggerUrl; break; }
    await new Promise(r => setTimeout(r, 250));
  }
  if (!pageWs) throw new Error('Could not find Chrome page target');

  const cdp = new CdpClient(pageWs);
  await cdp.ready;
  let navigating = false;
  let loadEventFired = false;
  let resolveLoad = null;
  const loadPromise = new Promise(r => { resolveLoad = r; });
  cdp.on('Page.frameStartedLoading', () => { if (navigating) loadEventFired = false; });
  cdp.on('Page.loadEventFired', () => { if (navigating) { loadEventFired = true; if (resolveLoad) resolveLoad(); } });
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');

  console.log(`[export] Navigating to ${targetUrl}...`);
  navigating = true;
  await cdp.send('Page.navigate', { url: targetUrl });
  await Promise.race([loadPromise, new Promise(r => setTimeout(r, 30000))]);

  console.log('[export] Waiting for page load + window.sponza.ready...');
  let readyInfo = null;
  let navRetries = 0;
  const deadline = Date.now() + 90000;
  while (Date.now() < deadline) {
    try {
      const st = await cdp.evalAsync(`(() => {
        const errEl = document.getElementById('error');
        const errText = (errEl && errEl.style.display && errEl.style.display !== 'none' && errEl.textContent)
          ? errEl.textContent : null;
        return {
          url: String(location.href || ''),
          readyState: String(document.readyState || ''),
          errText,
          ready: Boolean(window.sponza && window.sponza.ready),
          nPkts: window.sponza?.nPkts ?? null,
          nTris: window.sponza?.nTris ?? null,
          buildMs: window.sponza?.buildMs ?? null,
        };
      })()`);
      if (st?.errText) {
        throw new Error('Page error: ' + st.errText);
      }
      if (st?.url?.includes('sponza.html') && (loadEventFired || st.readyState === 'complete') && st.ready) {
        readyInfo = { nPkts: st.nPkts, nTris: st.nTris, buildMs: st.buildMs };
        break;
      }
    } catch (err) {
      if (isTransientNavError(err)) {
        navRetries++;
      } else {
        throw err;
      }
    }
    await new Promise(r => setTimeout(r, 100));
  }
  if (!readyInfo) throw new Error('Timed out waiting for page load + window.sponza.ready');
  console.log('[export] Page ready:', readyInfo, navRetries ? `(recovered from ${navRetries} transient nav context reset(s))` : '');

  // 1. Export exact default packet binary via HTTP POST to our ephemeral server
  console.log('[export] Exporting default 347,305 packets -> sponza_default_packets.bin...');
  const pktMeta = await cdp.evalAsync(`(async () => {
    const exp = window.sponza.exportDefaultPackets();
    const r = await fetch('/__upload?name=sponza_default_packets.bin', {
      method: 'POST',
      body: exp.buffer,
    });
    const j = await r.json();
    return { meta: exp.meta, upload: j };
  })()`);
  console.log('[export] Exported packets:', pktMeta.meta.nPkts, 'bytes:', pktMeta.upload.bytes, 'flags:', pktMeta.meta.flags);

  // 2. Capture all 5 views: sponza.compare(view) stats + raw float32 pktDepth & triDepth (1280x800)
  const views = ['courtyard', 'colonnade', 'banners', 'gallery', 'bannerBack'];
  const compareResults = {};
  for (const v of views) {
    console.log(`[export] Capturing browser compare + depth buffers for view "${v}" (1280x800)...`);
    const res = await cdp.evalAsync(`(async () => {
      const c = await window.sponza.compare(${JSON.stringify(v)}, { w: 1280, h: 800, skipBench: true, returnDepths: true });
      const pktBuf = c.pktDepth.buffer;
      const triBuf = c.triDepth.buffer;
      delete c.pktDepth;
      delete c.triDepth;
      await fetch('/__upload?name=browser_ref/pkt_depth_${v}.f32', { method: 'POST', body: pktBuf });
      await fetch('/__upload?name=browser_ref/tri_depth_${v}.f32', { method: 'POST', body: triBuf });
      return c;
    })()`);
    compareResults[v] = res;
    console.log(`  [${v}] match=${res.matchPct}% hole=${res.holePct}% over=${res.overhangPct}% rms=${res.depthRmsM}m gt10cmMut=${res.gt10cmMutPct}% gt10cmAll=${res.gt10cmAllPct}% (dsFix=${res.cfg.dsFix})`);
  }

  // 3. Benchmark browser direct-only times (3 interleaved rounds x 40 frames) at 1280x800 & 1920x1080
  //    for courtyard & colonnade, BOTH lanterns=false (pure direct sun parity) and lanterns=true (page default direct view)!
  console.log('[export] Running browser GPU direct-light benchmarks (3 rounds x 40 frames, 800p & 1080p)...');
  const browserTimings = await cdp.evalAsync(`(async () => {
    const out = {};
    const med = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
    const runMode = async (label, lanternsOn) => {
      window.sponza.setLanterns(lanternsOn, false);
      const resObj = {};
      for (const preset of ['courtyard', 'colonnade']) {
        window.sponza.setPreset(preset);
        resObj[preset] = {};
        for (const [rk, w, h] of [['1280x800', 1280, 800], ['1920x1080', 1920, 1080]]) {
          const triR = [], pktR = [];
          const cnv = document.querySelector('canvas');
          for (let r = 0; r < 3; r++) {
            window.sponza.setView(5);
            triR.push(await window.sponza.bench(w, h, 40));
            if (cnv && (cnv.width !== w || cnv.height !== h)) {
              throw new Error('Canvas resized during tri bench: got ' + cnv.width + 'x' + cnv.height + ', expected ' + w + 'x' + h);
            }
            window.sponza.setView(2);
            pktR.push(await window.sponza.bench(w, h, 40));
            if (cnv && (cnv.width !== w || cnv.height !== h)) {
              throw new Error('Canvas resized during pkt bench: got ' + cnv.width + 'x' + cnv.height + ', expected ' + w + 'x' + h);
            }
          }
          resObj[preset][rk] = {
            hw_tri_direct: {
              shadowMs: med(triR.map(x => x.shadowMs)),
              rasterMs: med(triR.map(x => x.giMs)),
              totalMs:  med(triR.map(x => x.totalMs)),
              roundTotalsMs: triR.map(x => x.totalMs),
            },
            wave_pkt_direct: {
              shadowMs:  med(pktR.map(x => x.shadowMs)),
              binMs:     med(pktR.map(x => x.binMs)),
              resolveMs: med(pktR.map(x => x.resolveMs)),
              blitMs:    med(pktR.map(x => x.blitMs)),
              totalMs:   med(pktR.map(x => x.totalMs)),
              roundTotalsMs: pktR.map(x => x.totalMs),
            },
          };
        }
      }
      out[label] = resObj;
    };
    await runMode('directSunOnly_noLanterns', false);
    await runMode('directWithDefaultLanterns', true);
    return out;
  })()`);

  const summary = {
    exportedAt: new Date().toISOString(),
    shaderVariant: 'SHADER_SPONZA_PROJECT + SHADER_SPONZA_SCAN + SHADER_SPONZA_BIN + SHADER_SPONZA_RESOLVE_DB (csMainDB) + SHADER_SPONZA_PKT_SHADOW',
    defaultSwitches: {
      adaptive: pktMeta.meta.adaptive,
      clipSeed: pktMeta.meta.clipSeed,
      depthBuckets: pktMeta.meta.depthBuckets,
      dsFix: pktMeta.meta.dsFix,
      discMul: pktMeta.meta.discMul,
      footMul: pktMeta.meta.footMul,
      tileSize: 16,
      hiz: false,
      compact: false,
      split: false,
      thiz: false,
      mls: false,
      aniso: false,
      curved: false,
    },
    packetMeta: pktMeta.meta,
    compare5Views: compareResults,
    browserTimings,
  };

  const jsonPath = path.join(REF_DIR, 'browser_ref.json');
  fs.writeFileSync(jsonPath, JSON.stringify(summary, null, 2));
  console.log(`[export] Saved ${jsonPath}`);
  console.log('[export] Browser direct-sun-only timings (no lanterns):');
  for (const preset of ['courtyard', 'colonnade']) {
    for (const rk of ['1280x800', '1920x1080']) {
      const t = browserTimings.directSunOnly_noLanterns[preset][rk];
      const ratio = (t.wave_pkt_direct.totalMs / Math.max(t.hw_tri_direct.totalMs, 1e-4)).toFixed(2);
      console.log(`  [${preset} ${rk}] tri=${t.hw_tri_direct.totalMs}ms (sh=${t.hw_tri_direct.shadowMs} ras=${t.hw_tri_direct.rasterMs}) | wave_pkt=${t.wave_pkt_direct.totalMs}ms (sh=${t.wave_pkt_direct.shadowMs} bin=${t.wave_pkt_direct.binMs} res=${t.wave_pkt_direct.resolveMs} blit=${t.wave_pkt_direct.blitMs}) | ratio=${ratio}x`);
    }
  }
  console.log('[export] Browser direct + default 3 lanterns timings:');
  for (const preset of ['courtyard', 'colonnade']) {
    for (const rk of ['1280x800', '1920x1080']) {
      const t = browserTimings.directWithDefaultLanterns[preset][rk];
      const ratio = (t.wave_pkt_direct.totalMs / Math.max(t.hw_tri_direct.totalMs, 1e-4)).toFixed(2);
      console.log(`  [${preset} ${rk}] tri=${t.hw_tri_direct.totalMs}ms | wave_pkt=${t.wave_pkt_direct.totalMs}ms (sh=${t.wave_pkt_direct.shadowMs} bin=${t.wave_pkt_direct.binMs} res=${t.wave_pkt_direct.resolveMs} blit=${t.wave_pkt_direct.blitMs}) | ratio=${ratio}x`);
    }
  }

  cdp.close();
} finally {
  await cleanup();
}
