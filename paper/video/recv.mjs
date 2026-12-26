// Receives recorded clips from the demo pages and writes them into paper/video/footage/.
//   node paper/video/recv.mjs        (listens on 127.0.0.1:8126; only accepts WebM from the local demo pages)
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), 'footage'); fs.mkdirSync(dir, { recursive: true });
http.createServer((q, r) => {
  const o = q.headers.origin; if (/^http:\/\/localhost:812[35]$/.test(o ?? '')) r.setHeader('Access-Control-Allow-Origin', o);
  r.setHeader('Access-Control-Allow-Headers', 'content-type');
  if (q.method === 'OPTIONS') { r.end(); return; }
  const fig = /^\/fig\/([a-z0-9-]+)\.png$/.exec(q.url || '');   // a still for paper/figures/
  if (q.method === 'POST' && fig) { const ps = []; let n = 0; q.on('data', c => { n += c.length; if (n < 3e7) ps.push(c); }); q.on('end', () => { const b = Buffer.concat(ps);
    if (n >= 3e7 || b.length < 8 || b.readUInt32BE(0) !== 0x89504e47) { r.statusCode = 400; r.end('not a PNG'); return; }
    fs.writeFileSync(path.join(dir, '..', '..', 'figures', fig[1] + '.png'), b); r.end(String(b.length)); }); return; }
  const dat = /^\/data\/([a-z0-9-]+)\.f32$/.exec(q.url || '');   // raw float32 measurement data for thread/external/ (git-ignored)
  if (q.method === 'POST' && dat) { const ps = []; let n = 0; q.on('data', c => { n += c.length; if (n < 3e8) ps.push(c); }); q.on('end', () => { const b = Buffer.concat(ps);
    if (n >= 3e8 || b.length % 4) { r.statusCode = 400; r.end('not float32 data'); return; }
    fs.writeFileSync(path.join(dir, '..', '..', '..', 'thread', 'external', dat[1] + '.f32'), b); r.end(String(b.length)); }); return; }
  const m = /^\/save\/([a-z0-9-]+)\.webm$/.exec(q.url || '');
  if (q.method !== 'POST' || !m) { r.statusCode = 404; r.end(); return; }
  const parts = []; let size = 0; q.on('data', c => { size += c.length; if (size < 6e8) parts.push(c); }); q.on('end', () => { const b = Buffer.concat(parts);
    if (size >= 6e8 || b.length < 4 || b.readUInt32BE(0) !== 0x1a45dfa3) { r.statusCode = 400; r.end('not a WebM clip'); return; }
    fs.writeFileSync(path.join(dir, m[1] + '.webm'), b); r.end(String(b.length)); });
}).listen(8126, '127.0.0.1');
