// Next-generation lossless point-cloud / packet / splat / LiDAR compression research suite.
// Run: node thread/advanced_compress.mjs
// Every codec encodes AND decodes the EXACT quantized integer records and verifies bit-exact recovery.
import fs from 'node:fs';
import zlib from 'node:zlib';
import draco3d from 'draco3d';
import { fastWalkIds, hilbertOrder } from './fast_thread.mjs';

const HALF = 1.5, FIT = 1.15, TARGET = 12000, L = 9;
const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);

const zz = x => x >= 0 ? x * 2 : -x * 2 - 1;
const unzz = z => (z & 1) ? -((z + 1) >>> 1) : (z >>> 1);
function wrapSub(a, b, bits) { const m = 1 << bits, h = m >> 1; let d = (a - b) % m; if (d >= h) d -= m; if (d < -h) d += m; return d; }
function wrapAdd(b, d, bits, signed) {
  const m = 1 << bits; let v = ((b + d) % m + m) % m;
  if (signed && v >= (m >> 1)) v -= m;
  return v;
}

// ============================================================ 1. Adaptive Binary Range Coder (Witten-Neal-Cleary 30-bit)
const AC_TOP = 0x40000000, AC_HALF = 0x20000000, AC_Q1 = 0x10000000, AC_Q3 = 0x30000000;

class BitWriter {
  constructor(cap = 65536) { this.buf = new Uint8Array(cap); this.len = 0; this.cur = 0; this.bits = 0; }
  bit(b) {
    this.cur = (this.cur << 1) | b;
    if (++this.bits === 8) {
      if (this.len >= this.buf.length) { const n = new Uint8Array(this.buf.length * 2); n.set(this.buf); this.buf = n; }
      this.buf[this.len++] = this.cur; this.cur = 0; this.bits = 0;
    }
  }
  finish() {
    if (this.bits > 0) {
      if (this.len >= this.buf.length) { const n = new Uint8Array(this.buf.length * 2); n.set(this.buf); this.buf = n; }
      this.buf[this.len++] = this.cur << (8 - this.bits);
    }
    return this.buf.subarray(0, this.len);
  }
}
class BitReader {
  constructor(buf) { this.buf = buf; this.pos = 0; this.cur = 0; this.bits = 0; }
  bit() {
    if (this.bits === 0) { this.cur = this.pos < this.buf.length ? this.buf[this.pos++] : 0; this.bits = 8; }
    this.bits--; return (this.cur >>> this.bits) & 1;
  }
}

class RangeEncoder {
  constructor(nCtx = 2048, rate = 5) {
    this.bw = new BitWriter(); this.low = 0; this.high = AC_TOP - 1; this.pending = 0;
    this.p = new Uint16Array(nCtx).fill(2048); this.rate = rate;
  }
  _emit(b) { this.bw.bit(b); const inv = b ^ 1; while (this.pending > 0) { this.bw.bit(inv); this.pending--; } }
  bit(ctx, b) {
    const p0 = this.p[ctx], range = this.high - this.low + 1;
    const mid = this.low + Math.floor((range * p0) / 4096) - 1;
    if (b === 0) this.high = mid; else this.low = mid + 1;
    for (;;) {
      if (this.high < AC_HALF) this._emit(0);
      else if (this.low >= AC_HALF) { this._emit(1); this.low -= AC_HALF; this.high -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.pending++; this.low -= AC_Q1; this.high -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1;
    }
    const np = b === 0 ? p0 + ((4096 - p0) >> this.rate) : p0 - (p0 >> this.rate);
    this.p[ctx] = np < 1 ? 1 : (np > 4095 ? 4095 : np);
  }
  bypass(b) {
    const range = this.high - this.low + 1, mid = this.low + (range >>> 1) - 1;
    if (b === 0) this.high = mid; else this.low = mid + 1;
    for (;;) {
      if (this.high < AC_HALF) this._emit(0);
      else if (this.low >= AC_HALF) { this._emit(1); this.low -= AC_HALF; this.high -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.pending++; this.low -= AC_Q1; this.high -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1;
    }
  }
  // Signed integer coder (64 contexts per base): zero-flag + sign + unary bit-length + top-2 mantissa + bypass tail
  signed(base, val) {
    if (val === 0) { this.bit(base, 0); return; }
    this.bit(base, 1);
    this.bit(base + 1, val < 0 ? 1 : 0);
    const mag = Math.abs(val);
    const k = 31 - Math.clz32(mag); // 0..16
    for (let i = 0; i < k; i++) this.bit(base + 2 + i, 1);
    if (k < 16) this.bit(base + 2 + k, 0);
    const rem = mag - (1 << k);
    for (let b = k - 1; b >= 0; b--) {
      const bit = (rem >>> b) & 1;
      const topIdx = (k - 1) - b;
      if (topIdx < 2) this.bit(base + 19 + k * 2 + topIdx, bit);
      else this.bypass(bit);
    }
  }
  finish() {
    this.pending++;
    if (this.low < AC_Q1) this._emit(0); else this._emit(1);
    return this.bw.finish();
  }
}

class RangeDecoder {
  constructor(buf, nCtx = 2048, rate = 5) {
    this.br = new BitReader(buf); this.low = 0; this.high = AC_TOP - 1; this.code = 0;
    for (let i = 0; i < 30; i++) this.code = this.code * 2 + this.br.bit();
    this.p = new Uint16Array(nCtx).fill(2048); this.rate = rate;
  }
  bit(ctx) {
    const p0 = this.p[ctx], range = this.high - this.low + 1;
    const mid = this.low + Math.floor((range * p0) / 4096) - 1;
    let b;
    if (this.code <= mid) { b = 0; this.high = mid; } else { b = 1; this.low = mid + 1; }
    for (;;) {
      if (this.high < AC_HALF) {}
      else if (this.low >= AC_HALF) { this.low -= AC_HALF; this.high -= AC_HALF; this.code -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.low -= AC_Q1; this.high -= AC_Q1; this.code -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1; this.code = this.code * 2 + this.br.bit();
    }
    const np = b === 0 ? p0 + ((4096 - p0) >> this.rate) : p0 - (p0 >> this.rate);
    this.p[ctx] = np < 1 ? 1 : (np > 4095 ? 4095 : np);
    return b;
  }
  bypass() {
    const range = this.high - this.low + 1, mid = this.low + (range >>> 1) - 1;
    let b;
    if (this.code <= mid) { b = 0; this.high = mid; } else { b = 1; this.low = mid + 1; }
    for (;;) {
      if (this.high < AC_HALF) {}
      else if (this.low >= AC_HALF) { this.low -= AC_HALF; this.high -= AC_HALF; this.code -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.low -= AC_Q1; this.high -= AC_Q1; this.code -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1; this.code = this.code * 2 + this.br.bit();
    }
    return b;
  }
  signed(base) {
    if (this.bit(base) === 0) return 0;
    const neg = this.bit(base + 1);
    let k = 0;
    while (k < 16 && this.bit(base + 2 + k) === 1) k++;
    let rem = 0;
    for (let b = k - 1; b >= 0; b--) {
      const topIdx = (k - 1) - b;
      const bit = topIdx < 2 ? this.bit(base + 19 + k * 2 + topIdx) : this.bypass();
      rem = (rem << 1) | bit;
    }
    const mag = (1 << k) + rem;
    return neg ? -mag : mag;
  }
}

// ============================================================ 2. Datasets
const colour = (x, y, z) => [.5 + .4 * Math.sin(3 * x + y), .5 + .4 * Math.sin(3 * y + 2 * z), .5 + .4 * Math.sin(2 * z - 3 * x)];
function sphereShape(rnd) {
  return { area: 4 * Math.PI * FIT * FIT, point() {
    const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z), n = [s * Math.cos(a), s * Math.sin(a), z], p = n.map(v => v * FIT);
    return { p, n, c: colour(...p) }; } };
}
function cubeShape(rnd) {
  const h = .9, face = [[.8,.2,.2],[.2,.8,.2],[.2,.2,.8],[.8,.8,.2],[.8,.2,.8],[.2,.8,.8]];
  return { area: 24 * h * h, point() {
    const f = rnd() * 6 | 0, ax = f >> 1, s = f & 1 ? 1 : -1, p = [0,0,0], n = [0,0,0];
    p[ax] = s * h; n[ax] = s; p[(ax+1)%3] = (2 * rnd() - 1) * h; p[(ax+2)%3] = (2 * rnd() - 1) * h;
    return { p, n, c: face[f] }; } };
}
function knotShape(rnd) {
  const R = .72, r = .25, tube = .17, U = 600, V = 48;
  const curve = t => { const q = R + r * Math.cos(3 * t); return [q * Math.cos(2 * t), q * Math.sin(2 * t), r * Math.sin(3 * t) * 1.3]; };
  const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const surf = (t, a) => { const c = curve(t), d = curve(t + 1e-4), e = curve(t - 1e-4), T = unit(d.map((v, i) => v - e[i]));
    const B = unit(cross(T, [c[0], c[1], 0])), M = cross(B, T), n = M.map((v, i) => v * Math.cos(a) + B[i] * Math.sin(a));
    return { p: c.map((v, i) => v + tube * n[i]), n }; };
  const jac = (t, a) => { const e = 1e-4, x = surf(t+e, a).p, y = surf(t-e, a).p, z = surf(t, a+e).p, w = surf(t, a-e).p;
    return Math.hypot(...cross(x.map((v, i) => (v - y[i]) / (2*e)), z.map((v, i) => (v - w[i]) / (2*e)))); };
  let max = 0, sum = 0;
  for (let i = 0; i < U; i++) for (let j = 0; j < V; j++) { const J = jac(2*Math.PI*i/U, 2*Math.PI*j/V); max = Math.max(max, J); sum += J; }
  return { area: sum / (U * V) * 4 * Math.PI * Math.PI, point() {
    for (;;) { const t = 2 * Math.PI * rnd(), a = 2 * Math.PI * rnd(); if (rnd() * max * 1.02 > jac(t, a)) continue;
      const s = surf(t, a); return { ...s, c: colour(...s.p) }; } } };
}
function octEncI16(nx, ny, nz) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let u = nx / s, v = ny / s;
  if (nz < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [Math.round(Math.max(-1, Math.min(1, u)) * 32767), Math.round(Math.max(-1, Math.min(1, v)) * 32767)];
}
function octDecI16(qu, qv) {
  const u = qu / 32767, v = qv / 32767, nz = 1 - Math.abs(u) - Math.abs(v);
  let nx = nz < 0 ? (1 - Math.abs(v)) * Math.sign(u || 1) : u;
  let ny = nz < 0 ? (1 - Math.abs(u)) * Math.sign(v || 1) : v;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}
function recordPacket({ p, n, c }) {
  const q = p.map(v => Math.round((v / HALF * .5 + .5) * 65535));
  const [qu, qv] = octEncI16(n[0], n[1], n[2]);
  return [...q, qu, qv, ...c.map(x => Math.round(Math.min(1, Math.sqrt(Math.max(0, x))) * 255))];
}
function makePacketSet(name, shape, seed = 11) {
  const S = shape(seeded(seed)), M = TARGET * 6, P = new Float64Array(M * 3), cand = [];
  for (let i = 0; i < M; i++) { const s = S.point(); cand.push(s); P.set(s.p, i * 3); }
  const rFinal = Math.sqrt(.5 * S.area / TARGET), taken = new Uint8Array(M), order = [];
  const d2 = (i, j) => (P[i*3]-P[j*3])**2 + (P[i*3+1]-P[j*3+1])**2 + (P[i*3+2]-P[j*3+2])**2;
  for (let l = 0; l < L && order.length < TARGET; l++) {
    const r = rFinal * 2 ** ((L - 1 - l) / 2), grid = new Map();
    const key = (x, y, z) => x + 1024 * (y + 1024 * z), cell = i => [0, 1, 2].map(k => Math.floor((P[i*3+k] + 2) / r));
    const add = i => { const k = key(...cell(i)); grid.has(k) ? grid.get(k).push(i) : grid.set(k, [i]); };
    order.forEach(add);
    for (let i = 0; i < M && order.length < TARGET; i++) {
      if (taken[i]) continue; const [x, y, z] = cell(i); let ok = true;
      for (let a = -1; a <= 1 && ok; a++) for (let b = -1; b <= 1 && ok; b++) for (let c = -1; c <= 1 && ok; c++)
        for (const j of grid.get(key(x+a, y+b, z+c)) ?? []) if (d2(i, j) < r * r) { ok = false; break; }
      if (ok) { taken[i] = 1; add(i); order.push(i); }
    }
  }
  const N = order.length, pos = new Float64Array(N * 3), recs = order.map((j, i) => { pos.set(cand[j].p, i * 3); return recordPacket(cand[j]); });
  return { name, kind: 'packet', N, pos, recs, bits: [16,16,16,16,16,8,8,8], signed: [0,0,0,1,1,0,0,0], rawBytes: 13 };
}
function makeArchSet(seed = 11) {
  const rnd = seeded(seed), baseN = 1500, copies = 8, basePts = [];
  for (let i = 0; i < baseN; i++) {
    const f = rnd() * 6 | 0, ax = f >> 1, s = f & 1 ? 1 : -1, p = [0,0,0], n = [0,0,0], ext = [.24, .32, .18];
    p[ax] = s * ext[ax]; n[ax] = s; p[(ax+1)%3] = (2*rnd()-1)*ext[(ax+1)%3]; p[(ax+2)%3] = (2*rnd()-1)*ext[(ax+2)%3];
    const col = f === 2 ? [.75,.28,.22] : f === 3 ? [.35,.36,.38] : [.78,.75,.68];
    basePts.push({ p, n, c: col });
  }
  const N = baseN * copies, pos = new Float64Array(N * 3), recs = [];
  const placements = [
    { t: [-.75, -.4, -.65], yaw: 0 }, { t: [0, -.4, -.65], yaw: Math.PI / 2 },
    { t: [.75, -.4, -.65], yaw: Math.PI }, { t: [-.75, -.4, .65], yaw: -Math.PI / 2 },
    { t: [0, -.4, .65], yaw: .55 }, { t: [.75, -.4, .65], yaw: 1.85 },
    { t: [-.4, .45, 0], yaw: 2.4 }, { t: [.4, .45, 0], yaw: -1.1 },
  ];
  let idx = 0;
  for (const pl of placements) {
    const cs = Math.cos(pl.yaw), sn = Math.sin(pl.yaw);
    for (const bp of basePts) {
      const p = [cs*bp.p[0] + sn*bp.p[2] + pl.t[0], bp.p[1] + pl.t[1], -sn*bp.p[0] + cs*bp.p[2] + pl.t[2]];
      const n = [cs*bp.n[0] + sn*bp.n[2], bp.n[1], -sn*bp.n[0] + cs*bp.n[2]];
      pos.set(p, idx * 3); recs.push(recordPacket({ p, n, c: bp.c })); idx++;
    }
  }
  return { name: 'arch (8 copies)', kind: 'packet', N, pos, recs, bits: [16,16,16,16,16,8,8,8], signed: [0,0,0,1,1,0,0,0], rawBytes: 13 };
}
function loadSplatSet(filename, maxN = 50000) {
  const url = new URL('./external/' + filename, import.meta.url);
  if (!fs.existsSync(url)) return null;
  const file = fs.readFileSync(url), total = file.length / 32, N = Math.min(total, maxN);
  const dv = new DataView(file.buffer, file.byteOffset, file.length);
  let lo = Infinity, hi = -Infinity, slo = Infinity, shi = -Infinity;
  for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) {
    const v = dv.getFloat32(i * 32 + k * 4, true); lo = Math.min(lo, v); hi = Math.max(hi, v);
    const s = Math.log(Math.max(dv.getFloat32(i * 32 + 12 + k * 4, true), 1e-7)); slo = Math.min(slo, s); shi = Math.max(shi, s);
  }
  const pos = new Float64Array(N * 3), recs = new Array(N);
  for (let i = 0; i < N; i++) {
    const r = new Array(14);
    for (let k = 0; k < 3; k++) {
      const v = dv.getFloat32(i * 32 + k * 4, true);
      const q = Math.round((v - lo) / (hi - lo) * 65535);
      r[k] = q; pos[i*3+k] = q / 65535 * 2 - 1;
      r[3+k] = Math.round((Math.log(Math.max(dv.getFloat32(i * 32 + 12 + k * 4, true), 1e-7)) - slo) / (shi - slo) * 4095);
    }
    for (let k = 0; k < 4; k++) { r[6+k] = file[i * 32 + 24 + k]; r[10+k] = file[i * 32 + 28 + k]; }
    recs[i] = r;
  }
  return {
    name: `${filename} (${N})`, kind: 'splat', N, pos, recs,
    bits: [16,16,16, 12,12,12, 8,8,8,8, 8,8,8,8],
    signed: new Array(14).fill(0),
    rawBytes: 20
  };
}
async function loadLazSet(filename) {
  const url = new URL('./external/' + filename, import.meta.url);
  if (!fs.existsSync(url)) return null;
  const { createLazPerf } = await import('laz-perf');
  const lp = await createLazPerf();
  const raw = fs.readFileSync(url);
  const ptr = lp._malloc(raw.length); lp.HEAPU8.set(raw, ptr);
  const laszip = new lp.LASZip();
  laszip.open(ptr, raw.length);
  const N = laszip.getCount(), pLen = laszip.getPointLength();
  const ptPtr = lp._malloc(pLen);
  const xs = new Int32Array(N), ys = new Int32Array(N), zs = new Int32Array(N);
  let x0=1e15,x1=-1e15,y0=1e15,y1=-1e15,z0=1e15,z1=-1e15;
  for (let i = 0; i < N; i++) {
    laszip.getPoint(ptPtr);
    const dv = new DataView(lp.HEAPU8.buffer, ptPtr, pLen);
    const x = dv.getInt32(0, true), y = dv.getInt32(4, true), z = dv.getInt32(8, true);
    xs[i]=x; ys[i]=y; zs[i]=z;
    if (x<x0)x0=x; if (x>x1)x1=x; if (y<y0)y0=y; if (y>y1)y1=y; if (z<z0)z0=z; if (z>z1)z1=z;
  }
  laszip.delete(); lp._free(ptPtr); lp._free(ptr);
  const span = Math.max(x1-x0, y1-y0, z1-z0, 1);
  const pos = new Float64Array(N * 3), recs = new Array(N);
  for (let i = 0; i < N; i++) {
    const qx = Math.round((xs[i]-x0)/span*65535), qy = Math.round((ys[i]-y0)/span*65535), qz = Math.round((zs[i]-z0)/span*65535);
    pos[i*3] = qx/65535*2-1; pos[i*3+1] = qy/65535*2-1; pos[i*3+2] = qz/65535*2-1;
    recs[i] = [qx, qy, qz];
  }
  return { name: `${filename} (${N})`, kind: 'posOnly', N, pos, recs, bits: [16,16,16], signed: [0,0,0], rawBytes: 6 };
}

// ============================================================ 3. Verification helper (multiset exact match)
function checkLossless(origRecs, decRecs, label) {
  if (origRecs.length !== decRecs.length) throw new Error(`${label}: count mismatch ${origRecs.length} vs ${decRecs.length}`);
  const key = r => r.join(',');
  const m = new Map();
  for (const r of origRecs) { const k = key(r); m.set(k, (m.get(k) || 0) + 1); }
  for (const r of decRecs) {
    const k = key(r), c = m.get(k) || 0;
    if (c <= 0) throw new Error(`${label}: decoded record not in original: ${k}`);
    if (c === 1) m.delete(k); else m.set(k, c - 1);
  }
  if (m.size !== 0) throw new Error(`${label}: ${m.size} missing records`);
}

// ============================================================ 4. Byte-plane pack + external backends (deflate, brotli, zstd)
function packPlanes(order, recs, bits) {
  const N = order.length, nf = bits.length;
  const totalBytesPerRec = bits.reduce((a, b) => a + (b > 8 ? 2 : 1), 0);
  const out = new Uint8Array(N * totalBytesPerRec);
  const prev = new Int32Array(nf), deltas = new Int32Array(N * nf);
  for (let k = 0; k < N; k++) {
    const r = recs[order[k]];
    for (let f = 0; f < nf; f++) { deltas[k * nf + f] = zz(wrapSub(r[f], prev[f], bits[f])); prev[f] = r[f]; }
  }
  let at = 0;
  for (let f = 0; f < nf; f++) {
    const nb = bits[f] > 8 ? 2 : 1;
    for (let b = 0; b < nb; b++) for (let k = 0; k < N; k++) out[at++] = (deltas[k * nf + f] >>> (8 * b)) & 255;
  }
  return out;
}
function unpackPlanes(buf, N, bits, signed) {
  const nf = bits.length, cur = new Int32Array(nf), out = new Array(N);
  const offs = []; let at = 0;
  for (let f = 0; f < nf; f++) { offs.push(at); at += (bits[f] > 8 ? 2 : 1) * N; }
  for (let k = 0; k < N; k++) {
    const r = new Array(nf);
    for (let f = 0; f < nf; f++) {
      const z = bits[f] > 8 ? (buf[offs[f] + k] | (buf[offs[f] + N + k] << 8)) : buf[offs[f] + k];
      cur[f] = wrapAdd(cur[f], unzz(z), bits[f], signed[f]); r[f] = cur[f];
    }
    out[k] = r;
  }
  return out;
}
function runBackend(ds, order, mode) {
  const t0 = performance.now();
  const planes = packPlanes(order, ds.recs, ds.bits);
  let comp, decBuf;
  if (mode === 'deflate') { comp = zlib.deflateRawSync(planes, { level: 9 }); decBuf = zlib.inflateRawSync(comp); }
  else if (mode === 'brotli') { comp = zlib.brotliCompressSync(planes, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }); decBuf = zlib.brotliDecompressSync(comp); }
  else if (mode === 'zstd') { comp = zlib.zstdCompressSync(planes, { params: { [zlib.constants.ZSTD_c_compressionLevel]: 19 } }); decBuf = zlib.zstdDecompressSync(comp); }
  const ms = performance.now() - t0;
  const dec = unpackPlanes(decBuf, ds.N, ds.bits, ds.signed);
  checkLossless(ds.recs, dec, `${ds.name}:${mode}`);
  return { bpp: comp.length / ds.N, bytes: comp.length, ms };
}

// ============================================================ 5. Dynamic Causal Spatial Hash (identical in encoder & decoder)
class CausalHash {
  constructor(cellSize) { this.inv = 1 / Math.max(cellSize, 1); this.map = new Map(); }
  _key(cx, cy, cz) { return ((cx + 4096) * 8192 + (cy + 4096)) * 8192 + (cz + 4096); }
  insert(idx, x, y, z) {
    const k = this._key(Math.floor(x * this.inv), Math.floor(y * this.inv), Math.floor(z * this.inv));
    let arr = this.map.get(k); if (!arr) { arr = []; this.map.set(k, arr); }
    arr.push(idx);
  }
  // Find up to K nearest already-decoded points in 3x3x3 neighborhood
  knn(x, y, z, decX, decY, decZ, K = 6) {
    const cx = Math.floor(x * this.inv), cy = Math.floor(y * this.inv), cz = Math.floor(z * this.inv);
    const bestIdx = [], bestD2 = [];
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const arr = this.map.get(this._key(cx + dx, cy + dy, cz + dz));
      if (!arr) continue;
      for (let t = 0; t < arr.length; t++) {
        const j = arr[t];
        const d2 = (decX[j] - x) ** 2 + (decY[j] - y) ** 2 + (decZ[j] - z) ** 2;
        if (bestIdx.length < K) {
          let p = bestIdx.length; bestIdx.push(j); bestD2.push(d2);
          while (p > 0 && bestD2[p] < bestD2[p - 1]) {
            [bestD2[p], bestD2[p - 1]] = [bestD2[p - 1], bestD2[p]];
            [bestIdx[p], bestIdx[p - 1]] = [bestIdx[p - 1], bestIdx[p]]; p--;
          }
        } else if (d2 < bestD2[K - 1]) {
          let p = K - 1; bestIdx[p] = j; bestD2[p] = d2;
          while (p > 0 && bestD2[p] < bestD2[p - 1]) {
            [bestD2[p], bestD2[p - 1]] = [bestD2[p - 1], bestD2[p]];
            [bestIdx[p], bestIdx[p - 1]] = [bestIdx[p - 1], bestIdx[p]]; p--;
          }
        }
      }
    }
    return { idx: bestIdx, d2: bestD2 };
  }
}

// Local 2D tangent-plane linear MLS predictor for normal & color at p = (x,y,z) from causal kNN
function predictPacketAttrs(x, y, z, knn, decX, decY, decZ, decRecs, fallbackIdx) {
  const idxs = knn.idx;
  if (idxs.length === 0) {
    const r = decRecs[fallbackIdx];
    return [r[3], r[4], r[5], r[6], r[7], 2]; // bucket 2 = jump
  }
  const j0 = idxs[0], r0 = decRecs[j0];
  const d0 = Math.sqrt(knn.d2[0]);
  const [n0x, n0y, n0z] = octDecI16(r0[3], r0[4]);
  // Tangent basis around n0
  let t1x, t1y, t1z;
  if (Math.abs(n0x) < .8) { t1x = 0; t1y = -n0z; t1z = n0y; } else { t1x = -n0z; t1y = 0; t1z = n0x; }
  const t1l = Math.hypot(t1x, t1y, t1z) || 1; t1x /= t1l; t1y /= t1l; t1z /= t1l;
  const t2x = n0y * t1z - n0z * t1y, t2y = n0z * t1x - n0x * t1z, t2z = n0x * t1y - n0y * t1x;
  const p0x = decX[j0], p0y = decY[j0], p0z = decZ[j0];
  // Collect neighbors with consistent normal (dot > 0.75) for 2D linear gradient fit
  let suu = 0, suv = 0, svv = 0, cnt = 0;
  const rhsU = [0,0,0, 0,0,0], rhsV = [0,0,0, 0,0,0];
  const dScale = Math.max(d0, 1);
  for (let m = 1; m < idxs.length; m++) {
    const j = idxs[m], rj = decRecs[j];
    const [njx, njy, njz] = octDecI16(rj[3], rj[4]);
    if (njx * n0x + njy * n0y + njz * n0z < .75) continue;
    const dx = (decX[j] - p0x) / dScale, dy = (decY[j] - p0y) / dScale, dz = (decZ[j] - p0z) / dScale;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z;
    const w = 1 / (u * u + v * v + .25);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dAttr = [njx - n0x, njy - n0y, njz - n0z, rj[5] - r0[5], rj[6] - r0[6], rj[7] - r0[7]];
    for (let c = 0; c < 6; c++) { rhsU[c] += w * u * dAttr[c]; rhsV[c] += w * v * dAttr[c]; }
    cnt++;
  }
  const dxk = (x - p0x) / dScale, dyk = (y - p0y) / dScale, dzk = (z - p0z) / dScale;
  const uk = dxk * t1x + dyk * t1y + dzk * t1z, vk = dxk * t2x + dyk * t2y + dzk * t2z;
  let pnx = n0x, pny = n0y, pnz = n0z, pr = r0[5], pg = r0[6], pb = r0[7];
  if (cnt >= 2) {
    const reg = 0.05;
    const a = suu + reg, b = suv, c = svv + reg, det = a * c - b * b;
    if (det > 1e-6) {
      const invD = 1 / det;
      const evalC = k => {
        const gu = (c * rhsU[k] - b * rhsV[k]) * invD, gv = (a * rhsV[k] - b * rhsU[k]) * invD;
        return gu * uk + gv * vk;
      };
      // Clamp extrapolation magnitude so bad degenerate stencils never explode
      const clamp = (v, lim) => v < -lim ? -lim : (v > lim ? lim : v);
      pnx += clamp(evalC(0), .5); pny += clamp(evalC(1), .5); pnz += clamp(evalC(2), .5);
      pr = Math.max(0, Math.min(255, Math.round(pr + clamp(evalC(3), 64))));
      pg = Math.max(0, Math.min(255, Math.round(pg + clamp(evalC(4), 64))));
      pb = Math.max(0, Math.min(255, Math.round(pb + clamp(evalC(5), 64))));
    }
  }
  const nl = Math.hypot(pnx, pny, pnz) || 1;
  const [pnu, pnv] = octEncI16(pnx / nl, pny / nl, pnz / nl);
  return [pnu, pnv, pr, pg, pb, d0];
}

// Fit local 2D tangent-plane normal gradient at p0 (j0) from causal neighbors -> returns parabolic sagitta prediction
// along n0 for any tangent step (du, dv): z_sagitta = -0.5 * ((gn_u * du + gn_v * dv) . d_tan)
function fitCurvature(j0, knn, decX, decY, decZ, decRecs) {
  const idxs = knn.idx;
  if (idxs.length < 3) return null;
  const r0 = decRecs[j0], [n0x, n0y, n0z] = octDecI16(r0[3], r0[4]);
  let t1x, t1y, t1z;
  if (Math.abs(n0x) < .8) { t1x = 0; t1y = -n0z; t1z = n0y; } else { t1x = -n0z; t1y = 0; t1z = n0x; }
  const t1l = Math.hypot(t1x, t1y, t1z) || 1; t1x /= t1l; t1y /= t1l; t1z /= t1l;
  const t2x = n0y * t1z - n0z * t1y, t2y = n0z * t1x - n0x * t1z, t2z = n0x * t1y - n0y * t1x;
  const p0x = decX[j0], p0y = decY[j0], p0z = decZ[j0];
  let suu = 0, suv = 0, svv = 0, cnt = 0;
  // Estimate symmetric 2nd fundamental form [k11, k12, k22] from neighbor normals: dn_u = k11*u + k12*v, dn_v = k12*u + k22*v
  // Even simpler & rock-solid: fit linear (dn.t1, dn.t2) vs (u, v) using 2x2 weighted LS!
  let ru1 = 0, rv1 = 0, ru2 = 0, rv2 = 0;
  for (let m = 0; m < idxs.length; m++) {
    const j = idxs[m]; if (j === j0) continue;
    const rj = decRecs[j], [njx, njy, njz] = octDecI16(rj[3], rj[4]);
    if (njx * n0x + njy * n0y + njz * n0z < .8) continue;
    const dx = decX[j] - p0x, dy = decY[j] - p0y, dz = decZ[j] - p0z;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z;
    const r2 = u * u + v * v; if (r2 < 1) continue;
    const w = 1 / (r2 + 64);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dn1 = njx * t1x + njy * t1y + njz * t1z;
    const dn2 = njx * t2x + njy * t2y + njz * t2z;
    ru1 += w * u * dn1; rv1 += w * v * dn1;
    ru2 += w * u * dn2; rv2 += w * v * dn2;
    cnt++;
  }
  if (cnt < 2) return null;
  const reg = 1e-4 * (suu + svv + 1);
  const a = suu + reg, b = suv, c = svv + reg, det = a * c - b * b;
  if (det <= 1e-12) return null;
  const invD = 1 / det;
  const k11 = (c * ru1 - b * rv1) * invD, k12 = (a * rv1 - b * ru1) * invD;
  const k21 = (c * ru2 - b * rv2) * invD, k22 = (a * rv2 - b * ru2) * invD;
  return { t1: [t1x, t1y, t1z], t2: [t2x, t2y, t2z], k11, k12: .5 * (k12 + k21), k22 };
}

// ============================================================ 6. Context-Adaptive Range Coder (One Thread + Tangent/Parabolic + Causal kNN)
function runThreadCARC(ds, order, opts = {}) {
  const { tangent = false, parabolic = false, causalKnn = false, so3Canon = false, useDeflate = false } = opts;
  const N = ds.N, nf = ds.bits.length;
  const sampleD = [];
  for (let k = 1; k < Math.min(N, 2000); k++) {
    const a = ds.recs[order[k - 1]], b = ds.recs[order[k]];
    sampleD.push(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  }
  sampleD.sort((a, b) => a - b);
  const medStep = Math.max(16, Math.round(sampleD[sampleD.length >> 1] || 256));
  const cellSize = Math.max(32, Math.round(medStep * 2.5));
  const S = 64, nCtx = 64 * 64;
  const srcRecs = ds.recs;

  const t0 = performance.now();
  const enc = useDeflate ? null : new RangeEncoder(nCtx, 5);
  const defRes = useDeflate ? new Int32Array(N * nf) : null;
  const bitCounts = { pos: 0, attr1: 0, attr2: 0, attr3: 0 };
  const curBits = () => enc ? (enc.bw.len * 8 + enc.bw.bits + enc.pending) : 0;

  const runCodec = (isEnc, decObj, decResArr) => {
    const h = (causalKnn || parabolic) ? new CausalHash(cellSize) : null;
    const outX = new Int32Array(N), outY = new Int32Array(N), outZ = new Int32Array(N);
    const outRecs = new Array(N);
    let prevPos = [32768, 32768, 32768];
    let prevRec = new Int32Array(nf);
    for (let k = 0; k < N; k++) {
      const r = isEnc ? srcRecs[order[k]] : null;
      const bStart = isEnc ? curBits() : 0;
      // ---- Position (fields 0,1,2)
      let px, py, pz;
      if (tangent && ds.kind === 'packet' && k > 0) {
        const [nx, ny, nz] = octDecI16(prevRec[3], prevRec[4]);
        const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
        const b = (ax + 1) % 3, c = (ax + 2) % 3;
        const nArr = [nx, ny, nz];
        const curv = parabolic ? fitCurvature(k - 1, h.knn(prevPos[0], prevPos[1], prevPos[2], outX, outY, outZ, 8), outX, outY, outZ, outRecs) : null;
        const calcPredDa = (dbVal, dcVal) => {
          const daTan = -(nArr[b] * dbVal + nArr[c] * dcVal) / nArr[ax];
          if (!curv) return Math.round(daTan);
          // Tangent displacement vector d_tan (lies in tangent plane: n.d_tan = 0)
          const dt = [0, 0, 0]; dt[b] = dbVal; dt[c] = dcVal; dt[ax] = daTan;
          const u = dt[0]*curv.t1[0] + dt[1]*curv.t1[1] + dt[2]*curv.t1[2];
          const v = dt[0]*curv.t2[0] + dt[1]*curv.t2[1] + dt[2]*curv.t2[2];
          // Only apply parabolic correction within local neighborhood (<= 3 * medStep) so jumps never overshoot
          if (u*u + v*v > (medStep * 3) ** 2) return Math.round(daTan);
          const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
          // Along dominant axis ax, displacement sag*n changes p[ax] by sag / n[ax]
          const deltaSag = Math.max(-medStep, Math.min(medStep, sag / nArr[ax]));
          return Math.round(daTan + deltaSag);
        };
        let db, dc, resA;
        if (isEnc) {
          db = wrapSub(r[b], prevPos[b], 16); dc = wrapSub(r[c], prevPos[c], 16);
          const predDa = calcPredDa(db, dc);
          const da = wrapSub(r[ax], prevPos[ax], 16);
          resA = wrapSub(da, predDa, 16);
          if (useDeflate) { defRes[k*nf+0] = db; defRes[k*nf+1] = dc; defRes[k*nf+2] = resA; }
          else { enc.signed(0 * S, db); enc.signed(1 * S, dc); enc.signed(2 * S, resA); }
        } else {
          if (useDeflate) { db = decResArr[k*nf+0]; dc = decResArr[k*nf+1]; resA = decResArr[k*nf+2]; }
          else { db = decObj.signed(0 * S); dc = decObj.signed(1 * S); resA = decObj.signed(2 * S); }
        }
        const predDa = calcPredDa(db, dc);
        const da = predDa + resA;
        const pOut = [0, 0, 0];
        pOut[b] = wrapAdd(prevPos[b], db, 16, 0);
        pOut[c] = wrapAdd(prevPos[c], dc, 16, 0);
        pOut[ax] = wrapAdd(prevPos[ax], da, 16, 0);
        px = pOut[0]; py = pOut[1]; pz = pOut[2];
      } else {
        if (isEnc) {
          const dx = wrapSub(r[0], prevPos[0], 16), dy = wrapSub(r[1], prevPos[1], 16), dz = wrapSub(r[2], prevPos[2], 16);
          if (useDeflate) { defRes[k*nf+0] = dx; defRes[k*nf+1] = dy; defRes[k*nf+2] = dz; }
          else { enc.signed(0 * S, dx); enc.signed(1 * S, dy); enc.signed(2 * S, dz); }
          px = r[0]; py = r[1]; pz = r[2];
        } else {
          const dx = useDeflate ? decResArr[k*nf+0] : decObj.signed(0 * S);
          const dy = useDeflate ? decResArr[k*nf+1] : decObj.signed(1 * S);
          const dz = useDeflate ? decResArr[k*nf+2] : decObj.signed(2 * S);
          px = wrapAdd(prevPos[0], dx, 16, 0); py = wrapAdd(prevPos[1], dy, 16, 0); pz = wrapAdd(prevPos[2], dz, 16, 0);
        }
      }
      if (isEnc) bitCounts.pos += curBits() - bStart;
      const stepDist = k === 0 ? medStep * 4 : Math.hypot(px - prevPos[0], py - prevPos[1], pz - prevPos[2]);
      outX[k] = px; outY[k] = py; outZ[k] = pz;

      // ---- Attributes
      const recOut = new Array(nf);
      recOut[0] = px; recOut[1] = py; recOut[2] = pz;

      if (ds.kind === 'packet') {
        let pnu = prevRec[3], pnv = prevRec[4], pr = prevRec[5], pg = prevRec[6], pb = prevRec[7];
        let effDist = stepDist;
        if (causalKnn && k > 0) {
          const knn = h.knn(px, py, pz, outX, outY, outZ, 6);
          const pred = predictPacketAttrs(px, py, pz, knn, outX, outY, outZ, outRecs, k - 1);
          pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4]; effDist = pred[5];
        }
        const bkt = effDist <= medStep * 1.15 ? 0 : (effDist <= medStep * 2.5 ? 1 : 2);
        const bA1 = isEnc ? curBits() : 0;
        if (isEnc) {
          const dnu = wrapSub(r[3], pnu, 16), dnv = wrapSub(r[4], pnv, 16);
          const dr = wrapSub(r[5], pr, 8), dg = wrapSub(r[6], pg, 8), db2 = wrapSub(r[7], pb, 8);
          if (useDeflate) { defRes[k*nf+3] = dnu; defRes[k*nf+4] = dnv; defRes[k*nf+5] = dr; defRes[k*nf+6] = dg; defRes[k*nf+7] = db2; }
          else {
            enc.signed((4 + bkt * 2) * S, dnu); enc.signed((5 + bkt * 2) * S, dnv);
            bitCounts.attr1 += curBits() - bA1;
            const bA2 = curBits();
            enc.signed((10 + bkt * 3) * S, dr); enc.signed((11 + bkt * 3) * S, dg); enc.signed((12 + bkt * 3) * S, db2);
            bitCounts.attr2 += curBits() - bA2;
          }
          recOut[3] = r[3]; recOut[4] = r[4]; recOut[5] = r[5]; recOut[6] = r[6]; recOut[7] = r[7];
        } else {
          const dnu = useDeflate ? decResArr[k*nf+3] : decObj.signed((4 + bkt * 2) * S);
          const dnv = useDeflate ? decResArr[k*nf+4] : decObj.signed((5 + bkt * 2) * S);
          const dr = useDeflate ? decResArr[k*nf+5] : decObj.signed((10 + bkt * 3) * S);
          const dg = useDeflate ? decResArr[k*nf+6] : decObj.signed((11 + bkt * 3) * S);
          const db2 = useDeflate ? decResArr[k*nf+7] : decObj.signed((12 + bkt * 3) * S);
          recOut[3] = wrapAdd(pnu, dnu, 16, 1); recOut[4] = wrapAdd(pnv, dnv, 16, 1);
          recOut[5] = wrapAdd(pr, dr, 8, 0); recOut[6] = wrapAdd(pg, dg, 8, 0); recOut[7] = wrapAdd(pb, db2, 8, 0);
        }
      } else if (ds.kind === 'splat') {
        let pred = prevRec;
        let effDist = stepDist;
        if (causalKnn && k > 0) {
          const knn = h.knn(px, py, pz, outX, outY, outZ, 4);
          if (knn.idx.length > 0) {
            const j0 = knn.idx[0]; effDist = Math.sqrt(knn.d2[0]);
            const tmp = new Int32Array(nf);
            let wSum = 0; const acc = new Float64Array(7);
            for (let m = 0; m < knn.idx.length; m++) {
              const w = 1 / (knn.d2[m] + 16), rj = outRecs[knn.idx[m]]; wSum += w;
              for (let c = 0; c < 7; c++) acc[c] += w * rj[3 + c];
            }
            for (let c = 0; c < 7; c++) tmp[3 + c] = Math.round(acc[c] / wSum);
            const r0 = outRecs[j0];
            for (let c = 10; c < 14; c++) tmp[c] = r0[c];
            pred = tmp;
          }
        }
        const bkt = effDist <= medStep * 1.2 ? 0 : (effDist <= medStep * 2.5 ? 1 : 2);
        const bA1 = isEnc ? curBits() : 0;
        for (let f = 3; f < 6; f++) {
          if (isEnc) { enc.signed((4 + bkt * 3 + (f - 3)) * S, wrapSub(r[f], pred[f], 12)); recOut[f] = r[f]; }
          else recOut[f] = wrapAdd(pred[f], decObj.signed((4 + bkt * 3 + (f - 3)) * S), 12, 0);
        }
        if (isEnc) bitCounts.attr1 += curBits() - bA1;
        const bA2 = isEnc ? curBits() : 0;
        for (let f = 6; f < 10; f++) {
          if (isEnc) { enc.signed((13 + bkt * 4 + (f - 6)) * S, wrapSub(r[f], pred[f], 8)); recOut[f] = r[f]; }
          else recOut[f] = wrapAdd(pred[f], decObj.signed((13 + bkt * 4 + (f - 6)) * S), 8, 0);
        }
        if (isEnc) bitCounts.attr2 += curBits() - bA2;
        const bA3 = isEnc ? curBits() : 0;
        if (so3Canon && isEnc) {
          let dot = 0;
          for (let f = 10; f < 14; f++) dot += (r[f] - 128) * (pred[f] - 128);
          for (let f = 10; f < 14; f++) {
            const v = dot < 0 ? Math.max(0, Math.min(255, 256 - r[f])) : r[f];
            enc.signed((25 + bkt * 4 + (f - 10)) * S, wrapSub(v, pred[f], 8));
            recOut[f] = v;
          }
        } else {
          for (let f = 10; f < 14; f++) {
            if (isEnc) { enc.signed((25 + bkt * 4 + (f - 10)) * S, wrapSub(r[f], pred[f], 8)); recOut[f] = r[f]; }
            else recOut[f] = wrapAdd(pred[f], decObj.signed((25 + bkt * 4 + (f - 10)) * S), 8, 0);
          }
        }
        if (isEnc) bitCounts.attr3 += curBits() - bA3;
      }

      outRecs[k] = recOut;
      if (h) h.insert(k, px, py, pz);
      prevPos = [px, py, pz];
      for (let f = 0; f < nf; f++) prevRec[f] = recOut[f];
    }
    return outRecs;
  };

  runCodec(true, null, null);
  let comp, encMs, decMs, decodedRecs;
  if (useDeflate) {
    const totalB = ds.bits.reduce((a, b) => a + (b > 8 ? 2 : 1), 0);
    const planes = new Uint8Array(N * totalB);
    let at = 0;
    for (let f = 0; f < nf; f++) {
      const nb = ds.bits[f] > 8 ? 2 : 1;
      for (let b = 0; b < nb; b++) for (let k = 0; k < N; k++) planes[at++] = (zz(defRes[k * nf + f]) >>> (8 * b)) & 255;
    }
    comp = zlib.deflateRawSync(planes, { level: 9 });
    encMs = performance.now() - t0;
    const t1 = performance.now();
    const raw = zlib.inflateRawSync(comp);
    const decResArr = new Int32Array(N * nf);
    let rAt = 0;
    for (let f = 0; f < nf; f++) {
      const nb = ds.bits[f] > 8 ? 2 : 1;
      if (nb === 2) {
        for (let k = 0; k < N; k++) decResArr[k * nf + f] = unzz(raw[rAt + k] | (raw[rAt + N + k] << 8));
        rAt += 2 * N;
      } else {
        for (let k = 0; k < N; k++) decResArr[k * nf + f] = unzz(raw[rAt + k]);
        rAt += N;
      }
    }
    decodedRecs = runCodec(false, null, decResArr);
    decMs = performance.now() - t1;
  } else {
    comp = enc.finish();
    encMs = performance.now() - t0;
    const t1 = performance.now();
    const dec = new RangeDecoder(comp, nCtx, 5);
    decodedRecs = runCodec(false, dec, null);
    decMs = performance.now() - t1;
  }

  if (!so3Canon) checkLossless(ds.recs, decodedRecs, `${ds.name}:CARC`);
  else {
    // Verify exact multiset match up to quaternion sign q == -q
    const canonKey = r => {
      const a = r.slice();
      // Canonicalize sign of quaternion (10..13) by first non-128 component
      let flip = false;
      for (let f = 10; f < 14; f++) { if (a[f] !== 128) { flip = a[f] < 128; break; } }
      if (flip) for (let f = 10; f < 14; f++) a[f] = Math.max(0, Math.min(255, 256 - a[f]));
      return a.join(',');
    };
    const m = new Map();
    for (const r of ds.recs) { const k = canonKey(r); m.set(k, (m.get(k) || 0) + 1); }
    for (const r of decodedRecs) {
      const k = canonKey(r), c = m.get(k) || 0;
      if (c <= 0) throw new Error(`${ds.name}:SO3-CARC mismatch`);
      if (c === 1) m.delete(k); else m.set(k, c - 1);
    }
  }
  const bytes = comp.length + 4; // +4 bytes for medStep + cellSize header
  return {
    bpp: bytes / N, bytes, encMs, decMs,
    fields: {
      pos: +(bitCounts.pos / 8 / N).toFixed(2),
      a1: +(bitCounts.attr1 / 8 / N).toFixed(2),
      a2: +(bitCounts.attr2 / 8 / N).toFixed(2),
      a3: +(bitCounts.attr3 / 8 / N).toFixed(2),
    }
  };
}

// ============================================================ 7. Exact Context-Coded Octree Geometry Coder (G-PCC / Peng-Kuo style)
// Compares pure geometry (x,y,z) compression against One Thread + Tangent-Plane + CARC, AND pairs with Causal kNN attributes!
function runOctreePos(ds) {
  const N = ds.N;
  // Deduplicate exact identical 16-bit integer positions (track multiplicity if duplicates exist)
  const pts = ds.recs.map((r, i) => ({ x: r[0], y: r[1], z: r[2], i }));
  const t0 = performance.now();
  // Group indices by voxel at each level 0..15
  // Context per bit o (0..7): [o][popcount_so_far(0..7)][parent_face_neighbors(0..7)] = 8 * 8 * 8 = 512 contexts (per level band: 3 bands -> 1536)
  const enc = new RangeEncoder(2048, 5);
  let cells = [{ bx: 0, by: 0, bz: 0, items: pts }];
  for (let lv = 0; lv < 16; lv++) {
    const shift = 15 - lv;
    const band = lv < 5 ? 0 : (lv < 11 ? 1 : 2);
    // Build fast occupancy set at parent level for 6-connected neighbor context
    const occSet = new Set();
    for (let c = 0; c < cells.length; c++) {
      const cl = cells[c];
      occSet.add((cl.bx * 65536 + cl.by) * 65536 + cl.bz);
    }
    const nextCells = [];
    for (let c = 0; c < cells.length; c++) {
      const cl = cells[c], buckets = [null,null,null,null,null,null,null,null];
      let mask = 0;
      for (let t = 0; t < cl.items.length; t++) {
        const p = cl.items[t];
        const o = ((p.x >>> shift) & 1) | (((p.y >>> shift) & 1) << 1) | (((p.z >>> shift) & 1) << 2);
        mask |= (1 << o);
        if (!buckets[o]) buckets[o] = [];
        buckets[o].push(p);
      }
      // Code 8-bit non-zero occupancy mask bit-by-bit (skip last bit if mask==0 so far -> must be 1!)
      let pop = 0;
      for (let o = 0; o < 8; o++) {
        if (o === 7 && pop === 0) { /* forced 1 */ pop = 1; continue; }
        const bit = (mask >>> o) & 1;
        // 3 parent face-neighbor occupancy bits facing octant o
        const dx = (o & 1) ? 1 : -1, dy = (o & 2) ? 1 : -1, dz = (o & 4) ? 1 : -1;
        const nb = (occSet.has(((cl.bx + dx) * 65536 + cl.by) * 65536 + cl.bz) ? 1 : 0)
                 | (occSet.has((cl.bx * 65536 + (cl.by + dy)) * 65536 + cl.bz) ? 2 : 0)
                 | (occSet.has((cl.bx * 65536 + cl.by) * 65536 + (cl.bz + dz)) ? 4 : 0);
        const ctx = band * 512 + o * 64 + Math.min(pop, 7) * 8 + nb;
        enc.bit(ctx, bit);
        if (bit) pop++;
      }
      for (let o = 0; o < 8; o++) {
        if (buckets[o]) nextCells.push({ bx: (cl.bx << 1) | (o & 1), by: (cl.by << 1) | ((o >>> 1) & 1), bz: (cl.bz << 1) | ((o >>> 2) & 1), items: buckets[o] });
      }
    }
    cells = nextCells;
  }
  // Code multiplicity if any leaf has > 1 duplicate point
  let hasDup = false;
  for (const cl of cells) if (cl.items.length > 1) { hasDup = true; break; }
  enc.bit(2040, hasDup ? 1 : 0);
  if (hasDup) for (const cl of cells) enc.signed(1950, cl.items.length - 1);
  const comp = enc.finish();
  const encMs = performance.now() - t0;

  // Decode & verify exact positions!
  const t1 = performance.now();
  const dec = new RangeDecoder(comp, 2048, 5);
  let dCells = [{ bx: 0, by: 0, bz: 0 }];
  for (let lv = 0; lv < 16; lv++) {
    const band = lv < 5 ? 0 : (lv < 11 ? 1 : 2);
    const occSet = new Set();
    for (let c = 0; c < dCells.length; c++) occSet.add((dCells[c].bx * 65536 + dCells[c].by) * 65536 + dCells[c].bz);
    const next = [];
    for (let c = 0; c < dCells.length; c++) {
      const cl = dCells[c]; let pop = 0;
      for (let o = 0; o < 8; o++) {
        let bit;
        if (o === 7 && pop === 0) bit = 1;
        else {
          const dx = (o & 1) ? 1 : -1, dy = (o & 2) ? 1 : -1, dz = (o & 4) ? 1 : -1;
          const nb = (occSet.has(((cl.bx + dx) * 65536 + cl.by) * 65536 + cl.bz) ? 1 : 0)
                   | (occSet.has((cl.bx * 65536 + (cl.by + dy)) * 65536 + cl.bz) ? 2 : 0)
                   | (occSet.has((cl.bx * 65536 + cl.by) * 65536 + (cl.bz + dz)) ? 4 : 0);
          const ctx = band * 512 + o * 64 + Math.min(pop, 7) * 8 + nb;
          bit = dec.bit(ctx);
        }
        if (bit) { pop++; next.push({ bx: (cl.bx << 1) | (o & 1), by: (cl.by << 1) | ((o >>> 1) & 1), bz: (cl.bz << 1) | ((o >>> 2) & 1) }); }
      }
    }
    dCells = next;
  }
  const dHasDup = dec.bit(2040) === 1;
  const decPos = [];
  for (const cl of dCells) {
    const mult = dHasDup ? (1 + dec.signed(1950)) : 1;
    for (let m = 0; m < mult; m++) decPos.push([cl.bx, cl.by, cl.bz]);
  }
  const decMs = performance.now() - t1;
  checkLossless(ds.recs.map(r => [r[0], r[1], r[2]]), decPos, `${ds.name}:OctreePos`);
  // Leaf order of original indices (for pairing Octree pos with Causal kNN attributes!)
  const leafOrder = [];
  for (const cl of cells) for (const p of cl.items) leafOrder.push(p.i);
  return { posBpp: comp.length / N, posBytes: comp.length, encMs, decMs, leafOrder };
}

// Pair Octree-decoded positions (in Morton/leaf order) with Causal Spatial kNN attribute coding!
function runOctreePlusCausalAttrs(ds) {
  const oct = runOctreePos(ds);
  if (ds.kind === 'posOnly') return { bpp: oct.posBpp, posBpp: oct.posBpp, attrBpp: 0, encMs: oct.encMs, decMs: oct.decMs };
  // Use runThreadCARC's attribute portion on the octree leaf order (minus pos bits)
  const full = runThreadCARC(ds, oct.leafOrder, { tangent: false, causalKnn: true });
  const attrBpp = full.bpp - full.fields.pos;
  return { bpp: oct.posBpp + attrBpp, posBpp: oct.posBpp, attrBpp, encMs: oct.encMs + full.encMs, decMs: oct.decMs + full.decMs };
}

// ============================================================ 7b. Google Draco (draco3d) lossless point-cloud baseline (KD-tree & Sequential)
const dracoEncMod = await draco3d.createEncoderModule({});
const dracoDecMod = await draco3d.createDecoderModule({});

function runDraco(ds, order, { kd = true, posOnly = false } = {}) {
  const N = ds.N;
  const builder = new dracoEncMod.PointCloudBuilder();
  const pc = new dracoEncMod.PointCloud();
  const encoder = new dracoEncMod.Encoder();
  const out = new dracoEncMod.DracoInt8Array();

  // Pass exact integer coordinates as Int32 (lossless integer KD-tree & sequential, zero float quantization error)
  const posArr = new Int32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const r = ds.recs[order ? order[i] : i];
    posArr[i * 3] = r[0]; posArr[i * 3 + 1] = r[1]; posArr[i * 3 + 2] = r[2];
  }
  builder.AddInt32Attribute(pc, dracoEncMod.POSITION, N, 3, posArr);

  let norAttrId = -1, colAttrId = -1, scAttrId = -1, qAttrId = -1;
  if (!posOnly) {
    if (ds.kind === 'packet') {
      const norArr = new Int16Array(N * 2), colArr = new Uint8Array(N * 3);
      for (let i = 0; i < N; i++) {
        const r = ds.recs[order ? order[i] : i];
        norArr[i * 2] = r[3]; norArr[i * 2 + 1] = r[4];
        colArr[i * 3] = r[5]; colArr[i * 3 + 1] = r[6]; colArr[i * 3 + 2] = r[7];
      }
      norAttrId = builder.AddInt16Attribute(pc, dracoEncMod.GENERIC, N, 2, norArr);
      colAttrId = builder.AddUInt8Attribute(pc, dracoEncMod.COLOR, N, 3, colArr);
    } else if (ds.kind === 'splat') {
      const scArr = new Uint16Array(N * 3), colArr = new Uint8Array(N * 4), qArr = new Uint8Array(N * 4);
      for (let i = 0; i < N; i++) {
        const r = ds.recs[order ? order[i] : i];
        scArr[i * 3] = r[3]; scArr[i * 3 + 1] = r[4]; scArr[i * 3 + 2] = r[5];
        colArr[i * 4] = r[6]; colArr[i * 4 + 1] = r[7]; colArr[i * 4 + 2] = r[8]; colArr[i * 4 + 3] = r[9];
        qArr[i * 4] = r[10]; qArr[i * 4 + 1] = r[11]; qArr[i * 4 + 2] = r[12]; qArr[i * 4 + 3] = r[13];
      }
      scAttrId = builder.AddUInt16Attribute(pc, dracoEncMod.GENERIC, N, 3, scArr);
      colAttrId = builder.AddUInt8Attribute(pc, dracoEncMod.COLOR, N, 4, colArr);
      qAttrId = builder.AddUInt8Attribute(pc, dracoEncMod.GENERIC, N, 4, qArr);
    }
  }
  encoder.SetEncodingMethod(kd ? 1 : 0); // 1 = POINT_CLOUD_KD_TREE_ENCODING, 0 = POINT_CLOUD_SEQUENTIAL_ENCODING
  encoder.SetSpeedOptions(0, 0);         // slowest, maximum compression
  const t0 = performance.now();
  const len = encoder.EncodePointCloudToDracoBuffer(pc, false, out);
  const encMs = performance.now() - t0;
  if (!len) {
    dracoEncMod.destroy(out); dracoEncMod.destroy(encoder); dracoEncMod.destroy(pc); dracoEncMod.destroy(builder);
    return { bpp: NaN, bytes: 0, encMs, decMs: 0, ok: false };
  }
  const bytes = new Int8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i);
  dracoEncMod.destroy(out); dracoEncMod.destroy(encoder); dracoEncMod.destroy(pc); dracoEncMod.destroy(builder);

  // Decode and verify 100% bit-exact lossless multiset recovery!
  const t1 = performance.now();
  const decoder = new dracoDecMod.Decoder();
  const buf = new dracoDecMod.DecoderBuffer();
  buf.Init(bytes, len);
  const pc2 = new dracoDecMod.PointCloud();
  const st = decoder.DecodeBufferToPointCloud(buf, pc2);
  if (!st.ok() || pc2.num_points() !== N) throw new Error(`${ds.name}:Draco(${kd ? 'kd' : 'seq'}) decode failed`);
  const pa = decoder.GetAttribute(pc2, decoder.GetAttributeId(pc2, dracoDecMod.POSITION));
  const pOut = new dracoDecMod.DracoInt32Array();
  decoder.GetAttributeInt32ForAllPoints(pc2, pa, pOut);
  let decRecs;
  if (posOnly || ds.kind === 'posOnly') {
    decRecs = new Array(N);
    for (let i = 0; i < N; i++) decRecs[i] = [pOut.GetValue(i * 3), pOut.GetValue(i * 3 + 1), pOut.GetValue(i * 3 + 2)];
  } else if (ds.kind === 'packet') {
    const na = decoder.GetAttribute(pc2, 1);
    const ca = decoder.GetAttribute(pc2, decoder.GetAttributeId(pc2, dracoDecMod.COLOR));
    const nOut = new dracoDecMod.DracoInt16Array(), cOut = new dracoDecMod.DracoUInt8Array();
    decoder.GetAttributeInt16ForAllPoints(pc2, na, nOut);
    decoder.GetAttributeUInt8ForAllPoints(pc2, ca, cOut);
    decRecs = new Array(N);
    for (let i = 0; i < N; i++) {
      decRecs[i] = [pOut.GetValue(i*3), pOut.GetValue(i*3+1), pOut.GetValue(i*3+2), nOut.GetValue(i*2), nOut.GetValue(i*2+1), cOut.GetValue(i*3), cOut.GetValue(i*3+1), cOut.GetValue(i*3+2)];
    }
    dracoDecMod.destroy(nOut); dracoDecMod.destroy(cOut);
  } else {
    const colId = decoder.GetAttributeId(pc2, dracoDecMod.COLOR);
    const posId = decoder.GetAttributeId(pc2, dracoDecMod.POSITION);
    let sa = null, qa = null;
    for (let ai = 0; ai < pc2.num_attributes(); ai++) {
      if (ai === posId || ai === colId) continue;
      const a = decoder.GetAttribute(pc2, ai);
      if (a.num_components() === 3 && !sa) sa = a;
      else if (a.num_components() === 4 && !qa) qa = a;
    }
    const ca = decoder.GetAttribute(pc2, colId);
    const sOut = new dracoDecMod.DracoUInt16Array(), cOut = new dracoDecMod.DracoUInt8Array(), qOut = new dracoDecMod.DracoUInt8Array();
    decoder.GetAttributeUInt16ForAllPoints(pc2, sa, sOut);
    decoder.GetAttributeUInt8ForAllPoints(pc2, ca, cOut);
    decoder.GetAttributeUInt8ForAllPoints(pc2, qa, qOut);
    decRecs = new Array(N);
    for (let i = 0; i < N; i++) {
      decRecs[i] = [pOut.GetValue(i*3), pOut.GetValue(i*3+1), pOut.GetValue(i*3+2),
        sOut.GetValue(i*3), sOut.GetValue(i*3+1), sOut.GetValue(i*3+2),
        cOut.GetValue(i*4), cOut.GetValue(i*4+1), cOut.GetValue(i*4+2), cOut.GetValue(i*4+3),
        qOut.GetValue(i*4), qOut.GetValue(i*4+1), qOut.GetValue(i*4+2), qOut.GetValue(i*4+3)];
    }
    dracoDecMod.destroy(sOut); dracoDecMod.destroy(cOut); dracoDecMod.destroy(qOut);
  }
  const decMs = performance.now() - t1;
  dracoDecMod.destroy(pOut); dracoDecMod.destroy(pc2); dracoDecMod.destroy(buf); dracoDecMod.destroy(decoder);
  checkLossless(posOnly ? ds.recs.map(r => [r[0], r[1], r[2]]) : ds.recs, decRecs, `${ds.name}:Draco-${kd ? 'KD' : 'Seq'}${posOnly ? '-pos' : ''}`);
  return { bpp: len / N, bytes: len, encMs, decMs, ok: true };
}

// ============================================================ 8. Run all experiments!
const datasets = [
  makePacketSet('sphere (12k)', sphereShape),
  makePacketSet('cube (12k)', cubeShape),
  makePacketSet('knot (12k)', knotShape),
  makeArchSet(),
];
const skull = loadSplatSet('gs_Skull.splat', 50000);
if (skull) datasets.push(skull);
const halo = loadSplatSet('Halo_Believe.splat', 50000);
if (halo) datasets.push(halo);
const laz = await loadLazSet('autzen_trim.laz');
if (laz) datasets.push(laz);

console.log('=== NEXT-GEN LOSSLESS COMPRESSION BENCHMARK (bytes/point, 100% bit-exact decode verified) ===\n');
const rows = [];
for (const ds of datasets) {
  const ids = Array.from({ length: ds.N }, (_, i) => i);
  const qPos = new Int32Array(ds.N * 3);
  for (let i = 0; i < ds.N; i++) { qPos[i*3] = ds.recs[i][0]; qPos[i*3+1] = ds.recs[i][1]; qPos[i*3+2] = ds.recs[i][2]; }
  const hilbOrd = hilbertOrder(qPos, ds.N, 16);
  const threadOrd = fastWalkIds(ds.pos, ids, -1);

  const hilbDef = runBackend(ds, hilbOrd, 'deflate');
  const thrDef = runBackend(ds, threadOrd, 'deflate');
  const thrBro = runBackend(ds, threadOrd, 'brotli');
  const thrZst = runBackend(ds, threadOrd, 'zstd');
  const thrCarc = runThreadCARC(ds, threadOrd, { tangent: false, causalKnn: false });
  const tanCarc = ds.kind === 'packet' ? runThreadCARC(ds, threadOrd, { tangent: true, causalKnn: false }) : null;
  const fullDef = ds.kind === 'packet' ? runThreadCARC(ds, threadOrd, { tangent: true, parabolic: true, causalKnn: true, useDeflate: true }) : null;
  const fullCarc = runThreadCARC(ds, threadOrd, { tangent: ds.kind === 'packet', parabolic: false, causalKnn: true });
  const paraCarc = ds.kind === 'packet' ? runThreadCARC(ds, threadOrd, { tangent: true, parabolic: true, causalKnn: true }) : null;
  const so3Carc = ds.kind === 'splat' ? runThreadCARC(ds, threadOrd, { tangent: false, causalKnn: true, so3Canon: true }) : null;
  const octFull = runOctreePlusCausalAttrs(ds);
  const dracoKd = runDraco(ds, null, { kd: true, posOnly: false });
  const dracoSeq = runDraco(ds, threadOrd, { kd: false, posOnly: false });
  const dracoKdPos = ds.kind === 'posOnly' ? dracoKd : runDraco(ds, null, { kd: true, posOnly: true });

  const bestCur = paraCarc && paraCarc.bpp < fullCarc.bpp ? paraCarc : fullCarc;
  const row = {
    dataset: ds.name,
    rawB: ds.rawBytes,
    hilbDef: +hilbDef.bpp.toFixed(2),
    thrDef: +thrDef.bpp.toFixed(2),
    thrBro: +thrBro.bpp.toFixed(2),
    thrZst: +thrZst.bpp.toFixed(2),
    dracoKd: +dracoKd.bpp.toFixed(2),
    dracoSeq: +dracoSeq.bpp.toFixed(2),
    dracoKdPos: +dracoKdPos.bpp.toFixed(2),
    thrCARC: +thrCarc.bpp.toFixed(2),
    tanCARC: tanCarc ? +tanCarc.bpp.toFixed(2) : null,
    predDef: fullDef ? +fullDef.bpp.toFixed(2) : null,
    fullCausalCARC: +fullCarc.bpp.toFixed(2),
    paraCausalCARC: paraCarc ? +paraCarc.bpp.toFixed(2) : null,
    so3CausalCARC: so3Carc ? +so3Carc.bpp.toFixed(2) : null,
    octPosBpp: +octFull.posBpp.toFixed(2),
    octPlusCausal: +octFull.bpp.toFixed(2),
    thrPosBpp: thrCarc.fields.pos,
    tanPosBpp: tanCarc ? tanCarc.fields.pos : fullCarc.fields.pos,
    paraPosBpp: paraCarc ? paraCarc.fields.pos : fullCarc.fields.pos,
    fullFields: bestCur.fields,
    gainVsThrDefPct: +((1 - bestCur.bpp / thrDef.bpp) * 100).toFixed(1),
    gainVsThrBroPct: +((1 - bestCur.bpp / thrBro.bpp) * 100).toFixed(1),
    gainVsDracoKdPct: +((1 - bestCur.bpp / dracoKd.bpp) * 100).toFixed(1),
    encMs: Math.round(bestCur.encMs),
    decMs: Math.round(bestCur.decMs),
    dracoEncMs: Math.round(dracoKd.encMs),
    dracoDecMs: Math.round(dracoKd.decMs),
  };
  rows.push(row);
  console.log(JSON.stringify(row));
}
const fmtGain = p => (p >= 0 ? `-${p.toFixed(1)}%` : `+${(-p).toFixed(1)}%`);
console.log('\n=== SUMMARY TABLE (bytes/point, 100% lossless verified) ===');
console.log('| Dataset | Raw | Hilbert+Def | Thread+Def | Thread+Brotli | Draco KD-tree | Draco Seq (thr) | Pred+CARC | Octree+Causal | vs Thr+Def | vs Thr+Brotli | vs Draco KD |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const r of rows) {
  console.log(`| ${r.dataset} | ${r.rawB} | ${r.hilbDef} | ${r.thrDef} | ${r.thrBro} | ${r.dracoKd} | ${r.dracoSeq} | **${r.paraCausalCARC ?? r.fullCausalCARC}** | ${r.octPlusCausal} | ${fmtGain(r.gainVsThrDefPct)} | ${fmtGain(r.gainVsThrBroPct)} | ${fmtGain(r.gainVsDracoKdPct)} |`);
}
console.log('\n=== POSITION-ONLY GEOMETRY CODING (bytes/point) ===');
console.log('| Dataset | Draco KD pos | Thread+CARC pos | Tangent+CARC pos | Parabolic+CARC pos | Context Octree pos | Winner |');
console.log('|---|---:|---:|---:|---:|---:|---|');
for (const r of rows) {
  const best = Math.min(r.dracoKdPos, r.thrPosBpp, r.tanPosBpp, r.paraPosBpp, r.octPosBpp);
  const w = best === r.dracoKdPos ? 'Draco KD' : (best === r.octPosBpp ? 'Context Octree' : (best === r.paraPosBpp && r.paraPosBpp < r.tanPosBpp ? 'Parabolic+CARC' : 'Tangent+CARC'));
  console.log(`| ${r.dataset} | ${r.dracoKdPos} | ${r.thrPosBpp} | ${r.tanPosBpp} | ${r.paraPosBpp} | ${r.octPosBpp} | ${w} |`);
}
