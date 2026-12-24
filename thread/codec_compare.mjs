// How does thread order + delta + deflate compare with existing point codecs on the same integers?
//   node thread/codec_compare.mjs
// Every codec gets the same points, already rounded to a cubic grid (BITS on the longest side) plus one byte of
// colour or intensity per channel, and must give them back exactly (order is free). Sizes are bytes a point.
// Data: a knot surface (random points, like our packets) and a SIMULATED spinning laser scan of a made-up street.
// The scan is not real LiDAR data: no dropouts, no multi-echo, clean geometry. It is here for the scan-line order.
import zlib from 'node:zlib';
import draco3d from 'draco3d';
import { MeshoptEncoder } from 'meshoptimizer';

const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;

// ---------- data
function knotPoints(n, seed) {
  const rnd = seeded(seed), R = .72, r = .25, tube = .17, P = new Float64Array(n * 3), C = new Uint8Array(n * 3);
  const curve = t => { const q = R + r * Math.cos(3 * t); return [q * Math.cos(2 * t), q * Math.sin(2 * t), r * Math.sin(3 * t) * 1.3]; };
  const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  for (let i = 0; i < n; i++) {   // not exactly area-uniform; close enough for a file-size test
    const t = 2 * Math.PI * rnd(), a = 2 * Math.PI * rnd(), c = curve(t), d = curve(t + 1e-4), e = curve(t - 1e-4), T = unit(d.map((v, k) => v - e[k]));
    const B = unit(cross(T, [c[0], c[1], 0])), M = cross(B, T);
    const p = c.map((v, k) => v + tube * (M[k] * Math.cos(a) + B[k] * Math.sin(a)));
    P.set(p, i * 3);
    C.set([.5 + .4 * Math.sin(3 * p[0] + p[1]), .5 + .4 * Math.sin(3 * p[1] + 2 * p[2]), .5 + .4 * Math.sin(2 * p[2] - 3 * p[0])].map(v => v * 255 | 0), i * 3);
  }
  return { name: `Knot surface, ${n} random points, RGB`, P, C, ch: 3 };
}
function scan(rings, steps, seed) {   // one turn of a spinning scanner 1.8 m above a street; returns points in firing order
  const rnd = seeded(seed), boxes = [], cyl = [];
  for (let i = 0; i < 14; i++) { const side = i & 1 ? 1 : -1, z = -60 + i * 9 + rnd() * 3, w = 4 + rnd() * 5, d = 5 + rnd() * 4;
    boxes.push([side * (9 + rnd() * 2), z, w, d, 6 + rnd() * 14, 60 + rnd() * 150]); }                    // buildings: x, z, half sizes, height, brightness
  for (let i = 0; i < 9; i++) boxes.push([(rnd() - .5) * 9, -50 + rnd() * 100, .9, 2.2, 1.5, 30 + rnd() * 200]);   // cars
  for (let i = 0; i < 16; i++) cyl.push([(i & 1 ? 1 : -1) * 6.5, -56 + i * 7, .15 + rnd() * .2, 5 + rnd() * 3]);      // poles and trunks
  const P = [], C = [], o = [0, 1.8, 0];
  for (let s = 0; s < steps; s++) for (let r = 0; r < rings; r++) {
    const az = 2 * Math.PI * s / steps, el = (-25 + 40 * r / (rings - 1)) * Math.PI / 180, d = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
    let t = 1e9, I = 0;
    if (d[1] < -1e-6) { t = -o[1] / d[1]; const x = d[0] * t, z = d[2] * t; I = Math.abs(x) < 5 ? (Math.abs(x) < .12 && (z % 6 + 6) % 6 < 3 ? 230 : 55) : 95; }
    for (const [bx, bz, hw, hd, h, bi] of boxes) {
      let t0 = 0, t1 = 1e9; const lo = [bx - hw, 0, bz - hd], hi = [bx + hw, h, bz + hd];
      for (let k = 0; k < 3; k++) { const a = (lo[k] - o[k]) / d[k], b = (hi[k] - o[k]) / d[k]; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
      if (t0 < t1 && t0 > 0 && t0 < t) { t = t0; I = bi; }
    }
    for (const [cx, cz, cr, h] of cyl) {
      const ox = -cx, oz = -cz, a = d[0] * d[0] + d[2] * d[2], b = ox * d[0] + oz * d[2], c = ox * ox + oz * oz - cr * cr, disc = b * b - a * c;
      if (disc > 0) { const tc = (-b - Math.sqrt(disc)) / a, y = o[1] + d[1] * tc; if (tc > 0 && tc < t && y > 0 && y < h) { t = tc; I = 120; } }
    }
    if (t > 80) continue;                                                     // out of range: no return
    t += (rnd() + rnd() - 1) * .02;                                           // about 1 cm of range noise
    P.push(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t); C.push(Math.max(0, Math.min(255, I + (rnd() - .5) * 20)) | 0);
  }
  return { name: `Simulated laser scan, ${rings} rings x ${steps} steps, ${P.length / 3} returns, intensity`, P: Float64Array.from(P), C: Uint8Array.from(C), ch: 1, scanOrder: true };
}

// ---------- same integers for everyone
function quantise(S, bits) {
  const n = S.P.length / 3, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], S.P[i*3+k]); hi[k] = Math.max(hi[k], S.P[i*3+k]); }
  const ext = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), q = new Uint16Array(n * 3), top = 2 ** bits - 1;
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) q[i*3+k] = Math.round((S.P[i*3+k] - lo[k]) / ext * top);
  return { q, n, step: ext / top };
}

// ---------- orders
function mortonOrder(q, n, bits) {
  const key = new Float64Array(n), sh = Math.max(0, bits - 16);
  const part = v => { let r = 0; for (let b = 0; b < 16; b++) r += ((v >> b) & 1) * 8 ** b; return r; };   // float maths: 48 bits fit
  for (let i = 0; i < n; i++) key[i] = part(q[i*3] >> sh) + 2 * part(q[i*3+1] >> sh) + 4 * part(q[i*3+2] >> sh);
  return Array.from({ length: n }, (_, i) => i).sort((a, b) => key[a] - key[b]);
}
function threadOrder(q, n) {   // one thread: always step to the nearest point not yet visited (grid search, growing shells)
  let lo = Infinity, hi = 0; for (const v of q) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const G = Math.max(4, Math.min(256, Math.round(Math.cbrt(n / 2)))), cs = (hi - lo + 1) / G, cell = (i, k) => Math.min(G - 1, (q[i*3+k] - lo) / cs | 0);
  const head = new Int32Array(G * G * G).fill(-1), next = new Int32Array(n), prev = new Int32Array(n), cellOf = new Int32Array(n);
  for (let i = 0; i < n; i++) { const c = cell(i, 0) + G * (cell(i, 1) + G * cell(i, 2)); cellOf[i] = c; next[i] = head[c]; prev[i] = -1; if (head[c] >= 0) prev[head[c]] = i; head[c] = i; }
  const drop = i => { if (prev[i] >= 0) next[prev[i]] = next[i]; else head[cellOf[i]] = next[i]; if (next[i] >= 0) prev[next[i]] = prev[i]; };
  const order = [0]; drop(0); let cur = 0;
  for (let left = n - 1; left > 0; left--) {
    const cx = cell(cur, 0), cy = cell(cur, 1), cz = cell(cur, 2), x = q[cur*3], y = q[cur*3+1], z = q[cur*3+2]; let best = -1, bd = Infinity;
    for (let R = 0; R < G; R++) {
      if (best >= 0 && bd <= ((R - 1) * cs) ** 2) break;                     // nothing in a farther shell can be nearer
      for (let a = Math.max(0, cx - R); a <= Math.min(G - 1, cx + R); a++) for (let b = Math.max(0, cy - R); b <= Math.min(G - 1, cy + R); b++)
        for (let c = Math.max(0, cz - R); c <= Math.min(G - 1, cz + R); c++) {
          if (Math.max(Math.abs(a - cx), Math.abs(b - cy), Math.abs(c - cz)) !== R) continue;
          for (let j = head[a + G * (b + G * c)]; j >= 0; j = next[j]) { const d = (q[j*3] - x) ** 2 + (q[j*3+1] - y) ** 2 + (q[j*3+2] - z) ** 2; if (d < bd) { bd = d; best = j; } }
        }
    }
    order.push(best); drop(best); cur = best;
  }
  return order;
}

// ---------- our packing: difference to the previous point, zigzag, one stream per byte of each field, deflate
function deltaPlanes(q, C, ch, order, withColour) {
  const n = order.length, out = new Uint8Array(n * (6 + (withColour ? ch : 0))); let at = 0;
  for (let k = 0; k < 3; k++) for (let byte = 0; byte < 2; byte++) for (let i = 0; i < n; i++) {
    const d = (q[order[i]*3+k] - (i ? q[order[i-1]*3+k] : 0)) << 16 >> 16, z = ((d << 1) ^ (d >> 15)) & 65535; out[at++] = byte ? z >> 8 : z & 255; }
  if (withColour) for (let k = 0; k < ch; k++) for (let i = 0; i < n; i++) {
    const d = (C[order[i]*ch+k] - (i ? C[order[i-1]*ch+k] : 0)) << 24 >> 24; out[at++] = ((d << 1) ^ (d >> 7)) & 255; }
  return out;
}
function undo(buf, n, ch, withColour) {   // inverse of deltaPlanes, to prove nothing is lost
  const q = new Uint16Array(n * 3), C = new Uint8Array(n * ch); let at = 0;
  for (let k = 0; k < 3; k++) { const lo = at; at += 2 * n; let p = 0; for (let i = 0; i < n; i++) { const z = buf[lo + i] | buf[lo + n + i] << 8; p = (p + ((z >> 1) ^ -(z & 1))) & 65535; q[i*3+k] = p; } }
  if (withColour) for (let k = 0; k < ch; k++) { let p = 0; for (let i = 0; i < n; i++) { const z = buf[at++]; p = (p + ((z >> 1) ^ -(z & 1))) & 255; C[i*ch+k] = p; } }
  return { q, C };
}
const keyOf = (q, C, ch, i, wc) => `${q[i*3]},${q[i*3+1]},${q[i*3+2]}` + (wc ? ',' + Array.from(C.subarray(i * ch, i * ch + ch)) : '');
function sameSet(q, C, q2, C2, n, ch, wc) {
  const a = [], b = []; for (let i = 0; i < n; i++) { a.push(keyOf(q, C, ch, i, wc)); b.push(keyOf(q2, C2, ch, i, wc)); }
  a.sort(); b.sort(); return a.every((v, i) => v === b[i]);
}

// ---------- Draco and meshoptimizer on the same integers
const enc = await draco3d.createEncoderModule({}), dec = await draco3d.createDecoderModule({});
function draco(q0, C0, ch, n, withColour, kd, check, bits, order) {
  // Positions go in as floats holding the grid integers; with the quantiser set to the same bit count over the same range they come back exact.
  const q = new Float32Array(n * 3), C = new Uint8Array(n * ch);
  for (let i = 0; i < n; i++) { const j = order ? order[i] : i; for (let k = 0; k < 3; k++) q[i*3+k] = q0[j*3+k]; for (let k = 0; k < ch; k++) C[i*ch+k] = C0[j*ch+k]; }
  const b = new enc.PointCloudBuilder(), pc = new enc.PointCloud(), e = new enc.Encoder(), out = new enc.DracoInt8Array();
  b.AddFloatAttribute(pc, enc.POSITION, n, 3, q); e.SetAttributeQuantization(enc.POSITION, bits);
  if (withColour) b.AddUInt8Attribute(pc, ch === 3 ? enc.COLOR : enc.GENERIC, n, ch, C);
  e.SetEncodingMethod(kd ? 1 : 0);   // 1 = kd-tree, 0 = sequential; the npm build does not export the point-cloud names e.SetSpeedOptions(0, 0);   // slowest, smallest
  const len = e.EncodePointCloudToDracoBuffer(pc, false, out); let ok = null;
  if (check && len) {
    const bytes = new Int8Array(len); for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i);
    const d = new dec.Decoder(), buf = new dec.DecoderBuffer(), pc2 = new dec.PointCloud(); buf.Init(bytes, len); d.DecodeBufferToPointCloud(buf, pc2);
    const pa = d.GetAttribute(pc2, d.GetAttributeId(pc2, dec.POSITION)), arr = new dec.DracoFloat32Array(); d.GetAttributeFloatForAllPoints(pc2, pa, arr);
    const q2 = new Uint16Array(n * 3); for (let i = 0; i < n * 3; i++) q2[i] = Math.round(arr.GetValue(i));
    ok = pc2.num_points() === n && sameSet(q0, C0, q2, C0, n, ch, false);
    dec.destroy(arr); dec.destroy(pc2); dec.destroy(buf); dec.destroy(d);
  }
  enc.destroy(out); enc.destroy(e); enc.destroy(pc); enc.destroy(b);
  return { size: len, ok };
}
await MeshoptEncoder.ready;
function meshopt(q, C, ch, order, withColour) {   // 8-byte records: 3 x u16 position, then colour, padded
  const n = order.length, stride = 8, rec = new Uint8Array(n * stride), dv = new DataView(rec.buffer);
  for (let i = 0; i < n; i++) { for (let k = 0; k < 3; k++) dv.setUint16(i * stride + k * 2, q[order[i]*3+k], true);
    if (withColour) for (let k = 0; k < Math.min(ch, 2); k++) rec[i * stride + 6 + k] = C[order[i]*ch+k]; }
  let extra = 0, eplus = 0;
  if (withColour && ch === 3) { const r2 = new Uint8Array(n * 4); for (let i = 0; i < n; i++) r2[i * 4] = C[order[i]*3+2]; const e2 = MeshoptEncoder.encodeVertexBuffer(r2, n, 4); extra = e2.length; eplus = deflate(e2); }
  const e = MeshoptEncoder.encodeVertexBuffer(rec, n, stride);
  return { plain: e.length + extra, deflated: deflate(e) + eplus };
}

// ---------- run
const sets = process.argv.includes("--real-only") ? [] : [knotPoints(12000, 11), knotPoints(200000, 12), scan(32, 2000, 13), scan(64, 4000, 14)];
for (const S of sets) for (const bits of [16, 12]) {
  const { q, n, step } = quantise(S, bits), ids = Array.from({ length: n }, (_, i) => i), rows = [];
  const t0 = Date.now(), thread = threadOrder(q, n), tThread = Date.now() - t0, mort = mortonOrder(q, n, bits);
  const orders = [['file order as made', ids], ['grid curve (Morton)', mort], ['one thread', thread]];
  console.log(`\n${S.name}; ${bits} bits on the longest side (step ${step.toExponential(2)} units); thread order took ${tThread} ms`);
  for (const wc of [false, true]) {
    const raw = 6 + (wc ? S.ch : 0), line = {};
    for (const [name, o] of orders) {
      const planes = deltaPlanes(q, S.C, S.ch, o, wc); line[`delta+deflate, ${name}`] = deflate(planes) / n;
      if (name === 'one thread') { const back = undo(planes, n, S.ch, wc), oq = new Uint16Array(n * 3), oc = new Uint8Array(n * S.ch);
        o.forEach((j, i) => { oq.set(q.subarray(j * 3, j * 3 + 3), i * 3); oc.set(S.C.subarray(j * S.ch, j * S.ch + S.ch), i * S.ch); });
        if (!back.q.every((v, i) => v === oq[i]) || (wc && !back.C.every((v, i) => v === oc[i]))) throw new Error('our packing lost data'); }
      const m = meshopt(q, S.C, S.ch, o, wc); line[`meshopt, ${name}`] = m.plain / n; line[`meshopt+deflate, ${name}`] = m.deflated / n;
    }
    const dk = draco(q, S.C, S.ch, n, wc, true, !wc, bits), ds = draco(q, S.C, S.ch, n, wc, false, false, bits), dt = draco(q, S.C, S.ch, n, wc, false, false, bits, thread);
    line['Draco kd-tree (orders points itself)'] = dk.size / n; line['Draco sequential, file order as made'] = ds.size / n; line['Draco sequential, one thread'] = dt.size / n;
    if (!wc && dk.ok !== true) console.log('  WARNING: Draco round trip did not return the same points:', dk.ok);
    console.log(`  ${wc ? 'positions + ' + (S.ch === 3 ? 'RGB' : 'intensity') : 'positions only'} (raw ${raw} bytes a point)`);
    for (const [k, v] of Object.entries(line).sort((a, b) => a[1] - b[1])) console.log(`    ${v.toFixed(2).padStart(6)}  ${k}`);
  }
}

// ---------- a real scan, if it is there: thread/external/autzen_trim.laz (110,000 points, airborne, LAS 1.2 format 3)
// from https://github.com/hobuinc/laz-perf/raw/master/cpp/test/raw-sets/autzen_trim.laz (not kept in the repository).
// LAZ's figure is the file's own point data. Ours packs the identical 34-byte records, every field, and unpacks them to check.
import fs from 'node:fs';
import { createLazPerf } from 'laz-perf';
const lazPath = new URL('./external/autzen_trim.laz', import.meta.url);
if (fs.existsSync(lazPath)) {
  const file = fs.readFileSync(lazPath), hd = new DataView(file.buffer, file.byteOffset, file.length), dataAt = hd.getUint32(96, true);
  const L = await createLazPerf(), z = new L.LASZip(), fp = L._malloc(file.length); L.HEAPU8.set(file, fp); z.open(fp, file.length);
  const n = z.getCount(), len = z.getPointLength(), pp = L._malloc(len), raw = new Uint8Array(n * len);
  for (let i = 0; i < n; i++) { z.getPoint(pp); raw.set(L.HEAPU8.subarray(pp, pp + len), i * len); }
  // LAS point format 3: x y z i32, intensity u16, return bits, class, scan angle, user byte, source u16, GPS time f64 (as i64 bits), r g b u16
  const layout = [['x', 4], ['y', 4], ['z', 4], ['intensity', 2], ['returns', 1], ['class', 1], ['angle', 1], ['user', 1], ['source', 2], ['time', 8], ['r', 2], ['g', 2], ['b', 2]];
  const rd = new DataView(raw.buffer), F = {}; let off = 0;
  for (const [name, w] of layout) { const a = w === 8 ? new BigInt64Array(n) : new Int32Array(n);
    for (let i = 0; i < n; i++) a[i] = w === 8 ? rd.getBigInt64(i * len + off, true) : w === 4 ? rd.getInt32(i * len + off, true) : w === 2 ? rd.getUint16(i * len + off, true) : raw[i * len + off];
    F[name] = { a, w }; off += w; }
  if (off !== len) throw new Error('record layout does not match the file');
  const q = new Uint32Array(n * 3), mins = ['x', 'y', 'z'].map(k => F[k].a.reduce((m, v) => Math.min(m, v), Infinity));
  for (let i = 0; i < n; i++) ['x', 'y', 'z'].forEach((k, j) => q[i*3+j] = F[k].a[i] - mins[j]);
  const zig = (d, w) => w === 8 ? BigInt.asUintN(64, (d << 1n) ^ (d >> 63n)) : w === 4 ? ((d << 1) ^ (d >> 31)) >>> 0 : w === 2 ? ((d << 1) ^ (d >> 15)) & 65535 : ((d << 1) ^ (d >> 7)) & 255;
  const wrap = (d, w) => w === 8 ? BigInt.asIntN(64, d) : w === 4 ? d | 0 : w === 2 ? d << 16 >> 16 : d << 24 >> 24;
  function pack(names, order) {   // per field: difference to the previous point, zigzag, one stream per byte; then deflate everything
    const out = new Uint8Array(n * names.reduce((s, k) => s + F[k].w, 0)); let at = 0;
    for (const k of names) { const { a, w } = F[k], zs = new Array(n);
      for (let i = 0; i < n; i++) zs[i] = zig(wrap(a[order[i]] - (i ? a[order[i-1]] : (w === 8 ? 0n : 0)), w), w);
      for (let b = 0; b < w; b++) for (let i = 0; i < n; i++) out[at++] = w === 8 ? Number((zs[i] >> BigInt(8 * b)) & 255n) : (zs[i] >>> (8 * b)) & 255; }
    return out;
  }
  function check(names, order, buf) {   // undo pack() and compare with the source records in that order
    let at = 0;
    for (const k of names) { const { a, w } = F[k]; let p = w === 8 ? 0n : 0;
      for (let i = 0; i < n; i++) { let zv = w === 8 ? 0n : 0;
        for (let b = 0; b < w; b++) zv = w === 8 ? zv | BigInt(buf[at + b * n + i]) << BigInt(8 * b) : (zv | buf[at + b * n + i] << (8 * b)) >>> 0;
        const d = w === 8 ? (zv >> 1n) ^ -(zv & 1n) : (zv >>> 1) ^ -(zv & 1); p = wrap(p + d, w);
        const want = w === 8 || w === 4 ? a[order[i]] : wrap(a[order[i]], w), got = p;
        if (want !== got && !(w < 4 && ((want ^ got) & (w === 2 ? 65535 : 255)) === 0)) throw new Error(`our packing lost data in ${k} at ${i}`); }
      at += w * n; }
  }
  const ids = Array.from({ length: n }, (_, i) => i), t0 = Date.now(), thread = threadOrder(q, n), tT = Date.now() - t0, mort = mortonOrder(q, n, 17);
  const orders = [['file order as made', ids], ['grid curve (Morton)', mort], ['one thread', thread]], all = layout.map(l => l[0]);
  console.log(`\nReal airborne scan autzen_trim.laz: ${n} points, ${len}-byte records, 1 cm grid; thread order took ${tT} ms`);
  for (const [title, names] of [['positions only (raw 12 bytes a point)', ['x', 'y', 'z']], ['positions + intensity + RGB (raw 20)', ['x', 'y', 'z', 'intensity', 'r', 'g', 'b']], [`whole record, every field (raw ${len})`, all]]) {
    const line = {};
    for (const [name, o] of orders) { const buf = pack(names, o); check(names, o, buf); line[`delta+deflate, ${name}`] = deflate(buf) / n; }
    if (names.length === all.length) {
      line['LAZ (the file itself, keeps file order)'] = (file.length - dataAt) / n;
      const rest = all.filter(k => !['x', 'y', 'z', 'intensity', 'r', 'g', 'b'].includes(k));      // time, flags and ids do not follow space
      line['delta+deflate, thread for xyz/intensity/RGB + file order for the rest + the permutation'] =
        (deflate(pack(['x', 'y', 'z', 'intensity', 'r', 'g', 'b'], thread)) + deflate(pack(rest, ids)) + deflate(new Uint8Array(Uint32Array.from(thread).buffer))) / n;
    }
    if (names.length === 3) {
      for (const [name, o] of orders) { const rec = new Uint8Array(n * 12), dv = new DataView(rec.buffer); for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) dv.setUint32(i * 12 + k * 4, q[o[i]*3+k], true);
        const e = MeshoptEncoder.encodeVertexBuffer(rec, n, 12); line[`meshopt+deflate, ${name}`] = deflate(e) / n; }
      for (const [label, kd, o] of [['Draco kd-tree (orders points itself)', 1, null], ['Draco sequential, one thread', 0, thread]]) {
        const fq = new Float32Array(n * 3); for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) fq[i*3+k] = q[(o ? o[i] : i)*3+k];
        const b = new enc.PointCloudBuilder(), pc = new enc.PointCloud(), e = new enc.Encoder(), out = new enc.DracoInt8Array();
        b.AddFloatAttribute(pc, enc.POSITION, n, 3, fq); e.SetAttributeQuantization(enc.POSITION, 17); e.SetEncodingMethod(kd); e.SetSpeedOptions(0, 0);
        line[label + ', 17 bits'] = e.EncodePointCloudToDracoBuffer(pc, false, out) / n; }
    }
    console.log('  ' + title);
    for (const [k, v] of Object.entries(line).sort((a, b) => a[1] - b[1])) console.log(`    ${v.toFixed(2).padStart(6)}  ${k}`);
  }
} else console.log('\n(no thread/external/autzen_trim.laz: real-scan rows skipped)');
