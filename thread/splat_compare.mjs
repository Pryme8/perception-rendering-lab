// Thread order on real Gaussian-splat files.   node thread/splat_compare.mjs
// Files (not kept in the repository; put them in thread/external/):
//   https://assets.babylonjs.com/splats/gs_Skull.splat  and  https://assets.babylonjs.com/splats/Halo_Believe.splat
// A .splat record is 32 bytes: position 3 x f32, scale 3 x f32, colour RGBA 4 x u8, rotation 4 x u8.
// Every order below codes the SAME quantised record: position 3 x u16 on a cubic grid, log scale 3 x 12 bits (in u16),
// colour and rotation bytes as they are. 20 bytes a splat. Only the order of the splats changes, and each row is
// unpacked again and compared. Draco gets the same integers. No spherical harmonics: .splat files do not carry them.
import fs from 'node:fs';
import zlib from 'node:zlib';
import draco3d from 'draco3d';
import { MeshoptEncoder } from 'meshoptimizer';
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;
await MeshoptEncoder.ready; const enc = await draco3d.createEncoderModule({});

function mortonOrder(q, n) {
  const key = new Float64Array(n), part = v => { let r = 0; for (let b = 0; b < 16; b++) r += ((v >> b) & 1) * 8 ** b; return r; };
  for (let i = 0; i < n; i++) key[i] = part(q[i*3]) + 2 * part(q[i*3+1]) + 4 * part(q[i*3+2]);
  return Array.from({ length: n }, (_, i) => i).sort((a, b) => key[a] - key[b]);
}
// One thread: always step to the nearest splat not yet visited. "Nearest" is distance in space, plus (if w > 0) w times the
// squared difference of the attribute bytes, so the thread can prefer a neighbour that also looks alike.
function threadOrder(q, n, A, ch, w = 0) {
  let lo = Infinity, hi = 0; for (const v of q) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const G = Math.max(4, Math.min(256, Math.round(Math.cbrt(n / 2)))), cs = (hi - lo + 1) / G, cell = (i, k) => Math.min(G - 1, (q[i*3+k] - lo) / cs | 0);
  const head = new Int32Array(G * G * G).fill(-1), next = new Int32Array(n), prev = new Int32Array(n), cellOf = new Int32Array(n);
  for (let i = 0; i < n; i++) { const c = cell(i, 0) + G * (cell(i, 1) + G * cell(i, 2)); cellOf[i] = c; next[i] = head[c]; prev[i] = -1; if (head[c] >= 0) prev[head[c]] = i; head[c] = i; }
  const drop = i => { if (prev[i] >= 0) next[prev[i]] = next[i]; else head[cellOf[i]] = next[i]; if (next[i] >= 0) prev[next[i]] = prev[i]; };
  const order = [0]; drop(0); let cur = 0;
  for (let left = n - 1; left > 0; left--) {
    const cx = cell(cur, 0), cy = cell(cur, 1), cz = cell(cur, 2), x = q[cur*3], y = q[cur*3+1], z = q[cur*3+2]; let best = -1, bd = Infinity;
    for (let R = 0; R < G; R++) {
      if (best >= 0 && bd <= ((R - 1) * cs) ** 2) break;                     // nothing in a farther shell can be nearer (the attribute term only adds)
      for (let a = Math.max(0, cx - R); a <= Math.min(G - 1, cx + R); a++) for (let b = Math.max(0, cy - R); b <= Math.min(G - 1, cy + R); b++)
        for (let c = Math.max(0, cz - R); c <= Math.min(G - 1, cz + R); c++) {
          if (Math.max(Math.abs(a - cx), Math.abs(b - cy), Math.abs(c - cz)) !== R) continue;
          for (let j = head[a + G * (b + G * c)]; j >= 0; j = next[j]) { let d = (q[j*3] - x) ** 2 + (q[j*3+1] - y) ** 2 + (q[j*3+2] - z) ** 2;
            if (w > 0 && d < bd) { let s = 0; for (let k = 0; k < ch; k++) s += (A[j*ch+k] - A[cur*ch+k]) ** 2; d += w * s; }
            if (d < bd) { bd = d; best = j; } }
        }
    }
    order.push(best); drop(best); cur = best;
  }
  return order;
}

// fields of the quantised record: [typed array, values per splat, bytes per value]
function pack(F, n, order, delta = true) {   // per value: difference to the previous splat (wrapping), zigzag, one stream per byte
  const out = new Uint8Array(n * F.reduce((s, [, c, w]) => s + c * w, 0)); let at = 0;
  for (const [a, c, w] of F) for (let k = 0; k < c; k++) for (let b = 0; b < w; b++) for (let i = 0; i < n; i++) {
    const v = a[order[i]*c+k]; let z = v;
    if (delta) { const p = i ? a[order[i-1]*c+k] : 0, d = w === 2 ? (v - p) << 16 >> 16 : (v - p) << 24 >> 24; z = w === 2 ? ((d << 1) ^ (d >> 15)) & 65535 : ((d << 1) ^ (d >> 7)) & 255; }
    out[at++] = (z >> (8 * b)) & 255; }
  return out;
}
function check(F, n, order, buf) {
  let at = 0;
  for (const [a, c, w] of F) for (let k = 0; k < c; k++) { let p = 0;
    for (let i = 0; i < n; i++) { const z = w === 2 ? buf[at + i] | buf[at + n + i] << 8 : buf[at + i]; p = (p + ((z >> 1) ^ -(z & 1))) & (w === 2 ? 65535 : 255); if (p !== a[order[i]*c+k]) throw new Error('packing lost data'); }
    at += w * n; }
}
function meshopt(F, n, order) {   // 20-byte records
  const rec = new Uint8Array(n * 20), dv = new DataView(rec.buffer), [[q], [sc], [col], [rot]] = F;
  order.forEach((o, i) => { for (let k = 0; k < 3; k++) { dv.setUint16(i * 20 + k * 2, q[o*3+k], true); dv.setUint16(i * 20 + 6 + k * 2, sc[o*3+k], true); }
    for (let k = 0; k < 4; k++) { rec[i * 20 + 12 + k] = col[o*4+k]; rec[i * 20 + 16 + k] = rot[o*4+k]; } });
  const e = MeshoptEncoder.encodeVertexBuffer(rec, n, 20); return { plain: e.length, deflated: deflate(e) };
}
function draco(F, n, kd, order) {
  const [[q], [sc], [col], [rot]] = F, pick = (a, c, T) => { const o = new T(n * c); for (let i = 0; i < n; i++) for (let k = 0; k < c; k++) o[i*c+k] = a[(order ? order[i] : i)*c+k]; return o; };
  const b = new enc.PointCloudBuilder(), pc = new enc.PointCloud(), e = new enc.Encoder(), out = new enc.DracoInt8Array();
  b.AddFloatAttribute(pc, enc.POSITION, n, 3, pick(q, 3, Float32Array)); e.SetAttributeQuantization(enc.POSITION, 16);
  b.AddUInt16Attribute(pc, enc.GENERIC, n, 3, pick(sc, 3, Uint16Array)); b.AddUInt8Attribute(pc, enc.COLOR, n, 4, pick(col, 4, Uint8Array)); b.AddUInt8Attribute(pc, enc.GENERIC, n, 4, pick(rot, 4, Uint8Array));
  e.SetEncodingMethod(kd); e.SetSpeedOptions(0, 0); return e.EncodePointCloudToDracoBuffer(pc, false, out);
}

for (const name of ['gs_Skull.splat', 'Halo_Believe.splat']) {
  const path = new URL('./external/' + name, import.meta.url); if (!fs.existsSync(path)) { console.log(`(no thread/external/${name})`); continue; }
  const file = fs.readFileSync(path), n = file.length / 32, dv = new DataView(file.buffer, file.byteOffset, file.length);
  let lo = Infinity, hi = -Infinity, slo = Infinity, shi = -Infinity;
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = dv.getFloat32(i * 32 + k * 4, true); lo = Math.min(lo, v); hi = Math.max(hi, v);
    const s = Math.log(Math.max(dv.getFloat32(i * 32 + 12 + k * 4, true), 1e-7)); slo = Math.min(slo, s); shi = Math.max(shi, s); }
  const q = new Uint16Array(n * 3), sc = new Uint16Array(n * 3), col = new Uint8Array(n * 4), rot = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) { for (let k = 0; k < 3; k++) { q[i*3+k] = Math.round((dv.getFloat32(i * 32 + k * 4, true) - lo) / (hi - lo) * 65535);
      sc[i*3+k] = Math.round((Math.log(Math.max(dv.getFloat32(i * 32 + 12 + k * 4, true), 1e-7)) - slo) / (shi - slo) * 4095); }
    col.set(file.subarray(i * 32 + 24, i * 32 + 28), i * 4); rot.set(file.subarray(i * 32 + 28, i * 32 + 32), i * 4); }
  const F = [[q, 3, 2], [sc, 3, 2], [col, 4, 1], [rot, 4, 1]], ids = Array.from({ length: n }, (_, i) => i), line = {}, parts = {};
  const orders = [['file order', ids], ['grid curve (Morton)', mortonOrder(q, n)]], times = [];
  for (const w of [0, 30, 300, 3000]) { const t0 = Date.now(), o = threadOrder(q, n, col, 4, w); times.push(Date.now() - t0); orders.push([w ? `one thread, colour weight ${w}` : 'one thread (space only)', o]); }
  for (const [label, o] of orders) {
    const buf = pack(F, n, o); check(F, n, o, buf); line[`delta+deflate, ${label}`] = deflate(buf) / n;
    parts[label] = F.map(f => deflate(pack([f], n, o)) / n);
    const m = meshopt(F, n, o); line[`meshopt+deflate, ${label}`] = m.deflated / n;
  }
  line['deflate only, file order (no delta)'] = deflate(pack(F, n, ids, false)) / n;
  line['Draco kd-tree (orders splats itself)'] = draco(F, n, 1) / n;
  line['Draco sequential, one thread (space only)'] = draco(F, n, 0, orders[2][1]) / n;
  console.log(`\n${name}: ${n} splats; the file is 32 bytes a splat, ${(deflate(file) / n).toFixed(2)} deflated as it is; quantised record 20; thread orders took ${times.join(', ')} ms`);
  for (const [k, v] of Object.entries(line).sort((a, b) => a[1] - b[1])) console.log(`    ${v.toFixed(2).padStart(6)}  ${k}`);
  console.log('  delta+deflate by field (position, scale, colour, rotation):');
  for (const [k, v] of Object.entries(parts)) console.log(`    ${v.map(x => x.toFixed(2)).join('  ')}   ${k}`);
}
