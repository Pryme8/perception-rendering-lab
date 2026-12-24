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
import { fastThreadOrder as threadOrder, hilbertOrder } from './fast_thread.mjs';
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;
await MeshoptEncoder.ready; const enc = await draco3d.createEncoderModule({});

function mortonOrder(q, n) {
  const key = new Float64Array(n), part = v => { let r = 0; for (let b = 0; b < 16; b++) r += ((v >> b) & 1) * 8 ** b; return r; };
  for (let i = 0; i < n; i++) key[i] = part(q[i*3]) + 2 * part(q[i*3+1]) + 4 * part(q[i*3+2]);
  return Array.from({ length: n }, (_, i) => i).sort((a, b) => key[a] - key[b]);
}
// threadOrder imported from ./fast_thread.mjs.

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
  const tH0 = Date.now(), hilb = hilbertOrder(q, n, 16), tH = Date.now() - tH0;
  const orders = [['file order', ids], ['grid curve (Morton)', mortonOrder(q, n)], ['3D Hilbert curve', hilb]], times = [];
  for (const w of [0, 30, 300, 3000]) { const t0 = Date.now(), o = threadOrder(q, n, col, 4, w); times.push(Date.now() - t0); orders.push([w ? `one thread, colour weight ${w}` : 'one thread (space only)', o]); }
  for (const [label, o] of orders) {
    const buf = pack(F, n, o); check(F, n, o, buf); line[`delta+deflate, ${label}`] = deflate(buf) / n;
    parts[label] = F.map(f => deflate(pack([f], n, o)) / n);
    const m = meshopt(F, n, o); line[`meshopt+deflate, ${label}`] = m.deflated / n;
  }
  line['deflate only, file order (no delta)'] = deflate(pack(F, n, ids, false)) / n;
  line['Draco kd-tree (orders splats itself)'] = draco(F, n, 1) / n;
  line['Draco sequential, 3D Hilbert'] = draco(F, n, 0, hilb) / n;
  line['Draco sequential, one thread (space only)'] = draco(F, n, 0, orders[3][1]) / n;
  console.log(`\n${name}: ${n} splats; the file is 32 bytes a splat, ${(deflate(file) / n).toFixed(2)} deflated as it is; quantised record 20; Hilbert ${tH} ms, thread orders took ${times.join(', ')} ms`);
  for (const [k, v] of Object.entries(line).sort((a, b) => a[1] - b[1])) console.log(`    ${v.toFixed(2).padStart(6)}  ${k}`);
  console.log('  delta+deflate by field (position, scale, colour, rotation):');
  for (const [k, v] of Object.entries(parts)) console.log(`    ${v.map(x => x.toFixed(2)).join('  ')}   ${k}`);
}
