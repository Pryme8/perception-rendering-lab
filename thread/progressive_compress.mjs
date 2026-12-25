// Progressive Hierarchical Surface Subdivision Lossless Compression Benchmark.
// Tests whether 360-degree coarse-to-fine interpolation (Parabolic Osculating Surface + MLS + CARC)
// eliminates the ~+0.93 B/pt progressive penalty and beats whole-file coding while preserving full LoD!
// Run: node thread/progressive_compress.mjs
import zlib from 'node:zlib';
import { fastWalkIds } from './fast_thread.mjs';
import { encodePacketsCARC, decodePacketsCARC } from './packet_carc.mjs';

const HALF = 1.5, FIT = 1.15, TARGET = 12000, L = 9;
const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);
const AC_TOP = 0x40000000, AC_HALF = 0x20000000, AC_Q1 = 0x10000000, AC_Q3 = 0x30000000;

const zz = x => x >= 0 ? x * 2 : -x * 2 - 1;
const unzz = z => (z & 1) ? -((z + 1) >>> 1) : (z >>> 1);
function wrapSub(a, b, bits) { const m = 1 << bits, h = m >> 1; let d = (a - b) % m; if (d >= h) d -= m; if (d < -h) d += m; return d; }
function wrapAdd(b, d, bits, signed) { const m = 1 << bits; let v = ((b + d) % m + m) % m; if (signed && v >= (m >> 1)) v -= m; return v; }
function octEncI16(nx, ny, nz) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let u = nx / s, v = ny / s;
  if (nz < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [Math.round(Math.max(-1, Math.min(1, u)) * 32767), Math.round(Math.max(-1, Math.min(1, v)) * 32767)];
}
function octDecI16(qu, qv) {
  const u = qu / 32767, v = qv / 32767, nz = 1 - Math.abs(u) - Math.abs(v);
  const nx = nz < 0 ? (1 - Math.abs(v)) * Math.sign(u || 1) : u, ny = nz < 0 ? (1 - Math.abs(u)) * Math.sign(v || 1) : v;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}

class BitWriter {
  constructor(cap = 16384) { this.buf = new Uint8Array(cap); this.len = 0; this.cur = 0; this.bits = 0; }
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
    return this.buf.slice(0, this.len);
  }
}
class BitReader {
  constructor(buf, offset = 0) { this.buf = buf; this.pos = offset; this.cur = 0; this.bits = 0; }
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
  unsignedSmall(base, val) {
    // Unary + exp-golomb for small counts (0, 1, 2, 3...)
    let k = 0;
    while (k < val && k < 12) { this.bit(base + k, 1); k++; }
    if (val < 12) this.bit(base + k, 0);
    else this.signed(base + 16, val - 12);
  }
  signed(base, val) {
    if (val === 0) { this.bit(base, 0); return; }
    this.bit(base, 1);
    this.bit(base + 1, val < 0 ? 1 : 0);
    const mag = Math.abs(val);
    const k = 31 - Math.clz32(mag);
    for (let i = 0; i < k; i++) this.bit(base + 2 + i, 1);
    if (k < 16) this.bit(base + 2 + k, 0);
    const rem = mag - (1 << k);
    for (let b = k - 1; b >= 0; b--) {
      const bit = (rem >>> b) & 1, topIdx = (k - 1) - b;
      if (topIdx < 2) this.bit(base + 19 + k * 2 + topIdx, bit);
      else this.bypass(bit);
    }
  }
  finish() { this.pending++; if (this.low < AC_Q1) this._emit(0); else this._emit(1); return this.bw.finish(); }
}
class RangeDecoder {
  constructor(buf, offset = 0, nCtx = 2048, rate = 5) {
    this.br = new BitReader(buf, offset); this.low = 0; this.high = AC_TOP - 1; this.code = 0;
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
  unsignedSmall(base) {
    let k = 0;
    while (k < 12 && this.bit(base + k) === 1) k++;
    if (k < 12) return k;
    return 12 + this.signed(base + 16);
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

// ============================================================ Multi-scale Spatial Hash
class SpatialHash {
  constructor(cellSize) { this.inv = 1 / Math.max(cellSize, 1); this.map = new Map(); }
  _key(cx, cy, cz) { return ((cx + 4096) * 8192 + (cy + 4096)) * 8192 + (cz + 4096); }
  insert(idx, x, y, z) {
    const k = this._key(Math.floor(x * this.inv), Math.floor(y * this.inv), Math.floor(z * this.inv));
    let arr = this.map.get(k); if (!arr) { arr = []; this.map.set(k, arr); }
    arr.push(idx);
  }
  rebuild(outRecs, count, newCellSize) {
    this.inv = 1 / Math.max(newCellSize, 1); this.map.clear();
    for (let i = 0; i < count; i++) this.insert(i, outRecs[i*8], outRecs[i*8+1], outRecs[i*8+2]);
  }
  knn(x, y, z, outRecs, K = 8, radius = 1) {
    const cx = Math.floor(x * this.inv), cy = Math.floor(y * this.inv), cz = Math.floor(z * this.inv);
    const bestIdx = [], bestD2 = [];
    for (let dz = -radius; dz <= radius; dz++) for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      const arr = this.map.get(this._key(cx + dx, cy + dy, cz + dz));
      if (!arr) continue;
      for (let t = 0; t < arr.length; t++) {
        const j = arr[t], o = j * 8;
        const d2 = (outRecs[o] - x) ** 2 + (outRecs[o + 1] - y) ** 2 + (outRecs[o + 2] - z) ** 2;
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

function fitCurvature(j0, knn, outRecs) {
  const idxs = knn.idx;
  if (idxs.length < 3) return null;
  const o0 = j0 * 8, [n0x, n0y, n0z] = octDecI16(outRecs[o0 + 3], outRecs[o0 + 4]);
  let t1x, t1y, t1z;
  if (Math.abs(n0x) < .8) { t1x = 0; t1y = -n0z; t1z = n0y; } else { t1x = -n0z; t1y = 0; t1z = n0x; }
  const t1l = Math.hypot(t1x, t1y, t1z) || 1; t1x /= t1l; t1y /= t1l; t1z /= t1l;
  const t2x = n0y * t1z - n0z * t1y, t2y = n0z * t1x - n0x * t1z, t2z = n0x * t1y - n0y * t1x;
  const p0x = outRecs[o0], p0y = outRecs[o0 + 1], p0z = outRecs[o0 + 2];
  let suu = 0, suv = 0, svv = 0, ru1 = 0, rv1 = 0, ru2 = 0, rv2 = 0, cnt = 0;
  for (let m = 0; m < idxs.length; m++) {
    const j = idxs[m]; if (j === j0) continue;
    const oj = j * 8, [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
    if (njx * n0x + njy * n0y + njz * n0z < .75) continue;
    const dx = outRecs[oj] - p0x, dy = outRecs[oj + 1] - p0y, dz = outRecs[oj + 2] - p0z;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z;
    const r2 = u * u + v * v; if (r2 < 1) continue;
    const w = 1 / (r2 + 64);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dn1 = njx * t1x + njy * t1y + njz * t1z, dn2 = njx * t2x + njy * t2y + njz * t2z;
    ru1 += w * u * dn1; rv1 += w * v * dn1; ru2 += w * u * dn2; rv2 += w * v * dn2;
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

function predictAttrs360(x, y, z, knn, outRecs, fallbackIdx) {
  const idxs = knn.idx;
  if (idxs.length === 0) {
    const o = fallbackIdx * 8;
    return [outRecs[o + 3], outRecs[o + 4], outRecs[o + 5], outRecs[o + 6], outRecs[o + 7], 1e9];
  }
  const j0 = idxs[0], o0 = j0 * 8, d0 = Math.sqrt(knn.d2[0]);
  const [n0x, n0y, n0z] = octDecI16(outRecs[o0 + 3], outRecs[o0 + 4]);
  let t1x, t1y, t1z;
  if (Math.abs(n0x) < .8) { t1x = 0; t1y = -n0z; t1z = n0y; } else { t1x = -n0z; t1y = 0; t1z = n0x; }
  const t1l = Math.hypot(t1x, t1y, t1z) || 1; t1x /= t1l; t1y /= t1l; t1z /= t1l;
  const t2x = n0y * t1z - n0z * t1y, t2y = n0z * t1x - n0x * t1z, t2z = n0x * t1y - n0y * t1x;
  const p0x = outRecs[o0], p0y = outRecs[o0 + 1], p0z = outRecs[o0 + 2];
  let suu = 0, suv = 0, svv = 0, cnt = 0;
  const rhsU = [0, 0, 0, 0, 0, 0], rhsV = [0, 0, 0, 0, 0, 0];
  const dScale = Math.max(d0, 1);
  for (let m = 1; m < idxs.length; m++) {
    const oj = idxs[m] * 8, [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
    if (njx * n0x + njy * n0y + njz * n0z < .75) continue;
    const dx = (outRecs[oj] - p0x) / dScale, dy = (outRecs[oj + 1] - p0y) / dScale, dz = (outRecs[oj + 2] - p0z) / dScale;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z;
    const w = 1 / (u * u + v * v + .2);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dAttr = [njx - n0x, njy - n0y, njz - n0z, outRecs[oj + 5] - outRecs[o0 + 5], outRecs[oj + 6] - outRecs[o0 + 6], outRecs[oj + 7] - outRecs[o0 + 7]];
    for (let c = 0; c < 6; c++) { rhsU[c] += w * u * dAttr[c]; rhsV[c] += w * v * dAttr[c]; }
    cnt++;
  }
  const dxk = (x - p0x) / dScale, dyk = (y - p0y) / dScale, dzk = (z - p0z) / dScale;
  const uk = dxk * t1x + dyk * t1y + dzk * t1z, vk = dxk * t2x + dyk * t2y + dzk * t2z;
  let pnx = n0x, pny = n0y, pnz = n0z, pr = outRecs[o0 + 5], pg = outRecs[o0 + 6], pb = outRecs[o0 + 7];
  if (cnt >= 2) {
    const reg = .03, a = suu + reg, b = suv, c = svv + reg, det = a * c - b * b;
    if (det > 1e-6) {
      const invD = 1 / det;
      const clamp = (v, lim) => v < -lim ? -lim : (v > lim ? lim : v);
      const evalC = k => ((c * rhsU[k] - b * rhsV[k]) * uk + (a * rhsV[k] - b * rhsU[k]) * vk) * invD;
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

// ============================================================ Datasets with Progressive Levels (matching packet_order.mjs)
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
function recordPacket({ p, n, c }) {
  const q = p.map(v => Math.round((v / HALF * .5 + .5) * 65535));
  const [qu, qv] = octEncI16(n[0], n[1], n[2]);
  return [...q, qu, qv, ...c.map(x => Math.round(Math.min(1, Math.sqrt(Math.max(0, x))) * 255))];
}
function makeProgressiveSet(name, shape, seed = 11) {
  const S = shape(seeded(seed)), M = TARGET * 6, P = new Float64Array(M * 3), cand = [];
  for (let i = 0; i < M; i++) { const s = S.point(); cand.push(s); P.set(s.p, i * 3); }
  const rFinal = Math.sqrt(.5 * S.area / TARGET), taken = new Uint8Array(M), order = [], levelEnds = [];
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
    levelEnds.push(order.length);
  }
  const N = order.length, pos = new Float64Array(N * 3), recs = new Int32Array(N * 8);
  for (let i = 0; i < N; i++) {
    const j = order[i]; pos.set(cand[j].p, i * 3);
    const r = recordPacket(cand[j]);
    for (let f = 0; f < 8; f++) recs[i * 8 + f] = r[f];
  }
  // Build level slices (merge tiny initial levels into base level >= 128 pts)
  const levels = []; let prev = 0;
  for (let i = 0; i < levelEnds.length; i++) {
    const end = levelEnds[i];
    if (end - prev < 128 && i < levelEnds.length - 1) continue;
    levels.push([prev, end]); prev = end;
  }
  return { name, N, pos, recs, levels };
}

function verifyExact(origFlat, decFlat, N, label) {
  const m = new Map();
  for (let i = 0; i < N; i++) {
    const o = i * 8, k = `${origFlat[o]},${origFlat[o+1]},${origFlat[o+2]},${origFlat[o+3]},${origFlat[o+4]},${origFlat[o+5]},${origFlat[o+6]},${origFlat[o+7]}`;
    m.set(k, (m.get(k) || 0) + 1);
  }
  for (let i = 0; i < N; i++) {
    const o = i * 8, k = `${decFlat[o]},${decFlat[o+1]},${decFlat[o+2]},${decFlat[o+3]},${decFlat[o+4]},${decFlat[o+5]},${decFlat[o+6]},${decFlat[o+7]}`;
    const c = m.get(k) || 0;
    if (c <= 0) throw new Error(`${label}: mismatch ${k}`);
    if (c === 1) m.delete(k); else m.set(k, c - 1);
  }
  if (m.size !== 0) throw new Error(`${label}: missing ${m.size}`);
}

// Baseline 1: Existing progressive levels + thread walk + deflate (like .rss)
function baselineProgDeflate(ds) {
  const ord = [];
  for (const [a, b] of ds.levels) {
    const ids = Array.from({ length: b - a }, (_, i) => a + i);
    ord.push(...fastWalkIds(ds.pos, ids, -1));
  }
  const bits = [16,16,16,16,16,8,8,8], prev = [0,0,0,0,0,0,0,0];
  const deltas = new Int32Array(ds.N * 8), planes = new Uint8Array(ds.N * 13);
  for (let k = 0; k < ds.N; k++) {
    const o = ord[k] * 8;
    for (let f = 0; f < 8; f++) { deltas[k*8+f] = zz(wrapSub(ds.recs[o+f], prev[f], bits[f])); prev[f] = ds.recs[o+f]; }
  }
  let at = 0;
  for (let f = 0; f < 8; f++) { const nb = bits[f] >> 3; for (let b = 0; b < nb; b++) for (let k = 0; k < ds.N; k++) planes[at++] = (deltas[k*8+f] >>> (8*b)) & 255; }
  return zlib.deflateRawSync(planes, { level: 9 }).length / ds.N;
}

// Baseline 2: Whole-file One Thread + Parabolic + Causal-kNN + CARC (our new non-progressive champion!)
function baselineWholeCARC(ds) {
  const ord = fastWalkIds(ds.pos, Array.from({ length: ds.N }, (_, i) => i), -1);
  const flat = new Int32Array(ds.N * 8);
  for (let k = 0; k < ds.N; k++) flat.set(ds.recs.subarray(ord[k] * 8, ord[k] * 8 + 8), k * 8);
  const bytes = encodePacketsCARC(flat, ds.N);
  const dec = decodePacketsCARC(bytes, ds.N);
  verifyExact(ds.recs, dec, ds.N, `${ds.name}:WholeCARC`);
  return bytes.length / ds.N;
}

// Variant A: Progressive Levels + Thread Walk inside each level + 360° Coarse-to-Fine Parabolic & MLS + CARC
function runProgWalk360(ds) {
  const t0 = performance.now();
  const S = 64, enc = new RangeEncoder(32 * S, 5);
  const out = new Int32Array(ds.N * 8);
  const lvSizes = ds.levels.map(([a, b]) => b - a);
  const lvSteps = [];
  const levelOrders = [];
  for (const [a, b] of ds.levels) {
    const ids = Array.from({ length: b - a }, (_, i) => a + i);
    const w = fastWalkIds(ds.pos, ids, -1);
    levelOrders.push(w);
    const d = [];
    for (let k = 1; k < Math.min(w.length, 1000); k++) {
      const i0 = w[k - 1] * 8, i1 = w[k] * 8;
      d.push(Math.hypot(ds.recs[i1]-ds.recs[i0], ds.recs[i1+1]-ds.recs[i0+1], ds.recs[i1+2]-ds.recs[i0+2]));
    }
    d.sort((x, y) => x - y);
    lvSteps.push(Math.max(16, Math.round(d[d.length >> 1] || 1024)));
  }

  const run = (isEnc, decObj) => {
    const h = new SpatialHash(lvSteps[0] * 2.5);
    let written = 0;
    const prefixBytes = [];
    for (let li = 0; li < ds.levels.length; li++) {
      const cnt = lvSizes[li], medStep = lvSteps[li];
      const cellSize = Math.max(32, Math.round(medStep * 2.2));
      if (li > 0) h.rebuild(out, written, cellSize);
      const ord = isEnc ? levelOrders[li] : null;
      let p0 = written > 0 ? out[(written - 1) * 8] : 32768;
      let p1 = written > 0 ? out[(written - 1) * 8 + 1] : 32768;
      let p2 = written > 0 ? out[(written - 1) * 8 + 2] : 32768;
      let prevIdx = written > 0 ? written - 1 : -1;

      for (let k = 0; k < cnt; k++) {
        const idx = written, o = idx * 8;
        const srcO = isEnc ? ord[k] * 8 : 0;
        let x, y, z;
        if (prevIdx >= 0) {
          const po = prevIdx * 8, [nx, ny, nz] = octDecI16(out[po + 3], out[po + 4]);
          const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
          const b = (ax + 1) % 3, c = (ax + 2) % 3;
          const nArr = [nx, ny, nz], prevP = [p0, p1, p2];
          const curv = fitCurvature(prevIdx, h.knn(p0, p1, p2, out, 8), out);
          const calcPredDa = (dbVal, dcVal) => {
            const daTan = -(nArr[b] * dbVal + nArr[c] * dcVal) / nArr[ax];
            if (!curv) return Math.round(daTan);
            const dt = [0, 0, 0]; dt[b] = dbVal; dt[c] = dcVal; dt[ax] = daTan;
            const u = dt[0]*curv.t1[0] + dt[1]*curv.t1[1] + dt[2]*curv.t1[2];
            const v = dt[0]*curv.t2[0] + dt[1]*curv.t2[1] + dt[2]*curv.t2[2];
            if (u*u + v*v > (medStep * 3) ** 2) return Math.round(daTan);
            const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
            return Math.round(daTan + Math.max(-medStep, Math.min(medStep, sag / nArr[ax])));
          };
          let db, dc, resA;
          if (isEnc) {
            const curP = [ds.recs[srcO], ds.recs[srcO + 1], ds.recs[srcO + 2]];
            db = wrapSub(curP[b], prevP[b], 16); dc = wrapSub(curP[c], prevP[c], 16);
            resA = wrapSub(wrapSub(curP[ax], prevP[ax], 16), calcPredDa(db, dc), 16);
            enc.signed(0 * S, db); enc.signed(1 * S, dc); enc.signed(2 * S, resA);
          } else {
            db = decObj.signed(0 * S); dc = decObj.signed(1 * S); resA = decObj.signed(2 * S);
          }
          const curP = [0, 0, 0];
          curP[b] = wrapAdd(prevP[b], db, 16, 0); curP[c] = wrapAdd(prevP[c], dc, 16, 0);
          curP[ax] = wrapAdd(prevP[ax], calcPredDa(db, dc) + resA, 16, 0);
          x = curP[0]; y = curP[1]; z = curP[2];
        } else {
          if (isEnc) {
            x = ds.recs[srcO]; y = ds.recs[srcO + 1]; z = ds.recs[srcO + 2];
            enc.signed(0 * S, wrapSub(x, p0, 16)); enc.signed(1 * S, wrapSub(y, p1, 16)); enc.signed(2 * S, wrapSub(z, p2, 16));
          } else {
            x = wrapAdd(p0, decObj.signed(0 * S), 16, 0); y = wrapAdd(p1, decObj.signed(1 * S), 16, 0); z = wrapAdd(p2, decObj.signed(2 * S), 16, 0);
          }
        }
        out[o] = x; out[o + 1] = y; out[o + 2] = z;

        let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0, effDist = medStep * 4;
        if (written > 0) {
          const pred = predictAttrs360(x, y, z, h.knn(x, y, z, out, 8), out, prevIdx);
          pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4]; effDist = pred[5];
        }
        const bkt = effDist <= medStep * 0.85 ? 0 : (effDist <= medStep * 1.8 ? 1 : 2);
        if (isEnc) {
          enc.signed((4 + bkt * 2) * S, wrapSub(ds.recs[srcO + 3], pnu, 16));
          enc.signed((5 + bkt * 2) * S, wrapSub(ds.recs[srcO + 4], pnv, 16));
          enc.signed((10 + bkt * 3) * S, wrapSub(ds.recs[srcO + 5], pr, 8));
          enc.signed((11 + bkt * 3) * S, wrapSub(ds.recs[srcO + 6], pg, 8));
          enc.signed((12 + bkt * 3) * S, wrapSub(ds.recs[srcO + 7], pb, 8));
          for (let f = 3; f < 8; f++) out[o + f] = ds.recs[srcO + f];
        } else {
          out[o + 3] = wrapAdd(pnu, decObj.signed((4 + bkt * 2) * S), 16, 1);
          out[o + 4] = wrapAdd(pnv, decObj.signed((5 + bkt * 2) * S), 16, 1);
          out[o + 5] = wrapAdd(pr, decObj.signed((10 + bkt * 3) * S), 8, 0);
          out[o + 6] = wrapAdd(pg, decObj.signed((11 + bkt * 3) * S), 8, 0);
          out[o + 7] = wrapAdd(pb, decObj.signed((12 + bkt * 3) * S), 8, 0);
        }
        h.insert(idx, x, y, z);
        p0 = x; p1 = y; p2 = z; prevIdx = idx; written++;
      }
      if (isEnc) prefixBytes.push({ level: li, pts: written, bytes: enc.bw.len });
    }
    return prefixBytes;
  };
  const prefix = run(true, null);
  const comp = enc.finish();
  const encMs = performance.now() - t0;
  const t1 = performance.now();
  const dec = new RangeDecoder(comp, 0, 32 * S, 5);
  out.fill(0);
  run(false, dec);
  const decMs = performance.now() - t1;
  verifyExact(ds.recs, out, ds.N, `${ds.name}:ProgWalk360`);
  const hdr = 2 + ds.levels.length * 6;
  return { bpp: (comp.length + hdr) / ds.N, encMs, decMs, prefix };
}

// Variant B: Hierarchical Parent-Subdivision + 360° Parabolic Osculating Surface + 360° MLS + CARC
// Level 0 uses One Thread + CARC; each level L >= 1 attaches every fine point to its nearest coarse parent c in 0..L-1!
function runHierarchicalSubdiv(ds) {
  const t0 = performance.now();
  const S = 64, enc = new RangeEncoder(36 * S, 5);
  const out = new Int32Array(ds.N * 8);
  const lvSizes = ds.levels.map(([a, b]) => b - a);
  const lvSteps = new Array(ds.levels.length).fill(256);
  // Level 0 order via thread walk
  const lv0Ids = Array.from({ length: lvSizes[0] }, (_, i) => ds.levels[0][0] + i);
  const lv0Ord = fastWalkIds(ds.pos, lv0Ids, -1);
  {
    const d0 = [];
    for (let k = 1; k < lv0Ord.length; k++) {
      const i0 = lv0Ord[k - 1] * 8, i1 = lv0Ord[k] * 8;
      d0.push(Math.hypot(ds.recs[i1]-ds.recs[i0], ds.recs[i1+1]-ds.recs[i0+1], ds.recs[i1+2]-ds.recs[i0+2]));
    }
    d0.sort((x, y) => x - y);
    lvSteps[0] = Math.max(32, Math.round(d0[d0.length >> 1] || 2048));
    for (let li = 1; li < ds.levels.length; li++) {
      lvSteps[li] = Math.max(24, Math.round(lvSteps[0] * Math.sqrt(lvSizes[0] / ds.levels[li][1])));
    }
  }

  // Pre-group fine points to their nearest already-decoded coarse parent (done during encoding)
  const bitCounts = { cnt: 0, pos: 0, nor: 0, col: 0 };
  const curBits = () => enc.bw.len * 8 + enc.bw.bits + enc.pending;

  const run = (isEnc, decObj) => {
    const h = new SpatialHash(lvSteps[0] * 2.5);
    let written = 0;
    const prefixBytes = [];
    // ---- Level 0: thread walk + CARC
    let p0 = 32768, p1 = 32768, p2 = 32768, prevIdx = -1;
    for (let k = 0; k < lvSizes[0]; k++) {
      const idx = written, o = idx * 8, srcO = isEnc ? lv0Ord[k] * 8 : 0;
      const b0 = isEnc ? curBits() : 0;
      let x, y, z;
      if (isEnc) {
        x = ds.recs[srcO]; y = ds.recs[srcO + 1]; z = ds.recs[srcO + 2];
        enc.signed(0 * S, wrapSub(x, p0, 16)); enc.signed(1 * S, wrapSub(y, p1, 16)); enc.signed(2 * S, wrapSub(z, p2, 16));
      } else {
        x = wrapAdd(p0, decObj.signed(0 * S), 16, 0); y = wrapAdd(p1, decObj.signed(1 * S), 16, 0); z = wrapAdd(p2, decObj.signed(2 * S), 16, 0);
      }
      if (isEnc) bitCounts.pos += curBits() - b0;
      out[o] = x; out[o + 1] = y; out[o + 2] = z;
      let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0;
      if (prevIdx >= 0) {
        const pred = predictAttrs360(x, y, z, h.knn(x, y, z, out, 8, 2), out, prevIdx);
        pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4];
      }
      const b1 = isEnc ? curBits() : 0;
      if (isEnc) {
        enc.signed(4 * S, wrapSub(ds.recs[srcO + 3], pnu, 16)); enc.signed(5 * S, wrapSub(ds.recs[srcO + 4], pnv, 16));
        bitCounts.nor += curBits() - b1;
        const b2 = curBits();
        enc.signed(10 * S, wrapSub(ds.recs[srcO + 5], pr, 8)); enc.signed(11 * S, wrapSub(ds.recs[srcO + 6], pg, 8)); enc.signed(12 * S, wrapSub(ds.recs[srcO + 7], pb, 8));
        bitCounts.col += curBits() - b2;
        for (let f = 3; f < 8; f++) out[o + f] = ds.recs[srcO + f];
      } else {
        out[o + 3] = wrapAdd(pnu, decObj.signed(4 * S), 16, 1); out[o + 4] = wrapAdd(pnv, decObj.signed(5 * S), 16, 1);
        out[o + 5] = wrapAdd(pr, decObj.signed(10 * S), 8, 0); out[o + 6] = wrapAdd(pg, decObj.signed(11 * S), 8, 0); out[o + 7] = wrapAdd(pb, decObj.signed(12 * S), 8, 0);
      }
      h.insert(idx, x, y, z); p0 = x; p1 = y; p2 = z; prevIdx = idx; written++;
    }
    if (isEnc) prefixBytes.push({ level: 0, pts: written, bytes: enc.bw.len });

    // ---- Levels 1..P-1: Parent-Anchored 360° Subdivision!
    for (let li = 1; li < ds.levels.length; li++) {
      const parentCount = written, medStep = lvSteps[li];
      const cellSize = Math.max(32, Math.round(medStep * 2.2));
      // Build spatial hash over ALL coarse parents 0..parentCount-1 (360° surrounding coverage!)
      h.rebuild(out, parentCount, cellSize);

      // Encoder assigns every point in level li to its nearest coarse parent c in 0..parentCount-1
      let childrenOf = null;
      if (isEnc) {
        childrenOf = Array.from({ length: parentCount }, () => []);
        const [a, b] = ds.levels[li];
        for (let i = a; i < b; i++) {
          const io = i * 8, x = ds.recs[io], y = ds.recs[io + 1], z = ds.recs[io + 2];
          let knn = h.knn(x, y, z, out, 1, 1);
          if (!knn.idx.length) knn = h.knn(x, y, z, out, 1, 3);
          let bestC = knn.idx.length ? knn.idx[0] : 0;
          if (!knn.idx.length) {
            let bestD2 = Infinity;
            for (let c = 0; c < parentCount; c++) {
              const co = c * 8, d2 = (out[co]-x)**2 + (out[co+1]-y)**2 + (out[co+2]-z)**2;
              if (d2 < bestD2) { bestD2 = d2; bestC = c; }
            }
          }
          childrenOf[bestC].push(i);
        }
      }

      // Context bank per level band (offset variance halves every 2 levels!)
      const lvPosBase = 16 + Math.min(li - 1, 4) * 3; // 3 signed fields per level!
      for (let c = 0; c < parentCount; c++) {
        const bCnt = isEnc ? curBits() : 0;
        const m = isEnc ? childrenOf[c].length : decObj.unsignedSmall(31 * S);
        if (isEnc) { enc.unsignedSmall(31 * S, m); bitCounts.cnt += curBits() - bCnt; }
        if (m === 0) continue;

        const co = c * 8, cx = out[co], cy = out[co + 1], cz = out[co + 2];
        const [nx, ny, nz] = octDecI16(out[co + 3], out[co + 4]);
        const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
        const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
        const nArr = [nx, ny, nz], parP = [cx, cy, cz];
        // 360° osculating paraboloid at coarse parent c (uses coarse + already-decoded fine neighbors!)
        const curv = fitCurvature(c, h.knn(cx, cy, cz, out, 8, 1), out);
        const calcPredDa = (dbVal, dcVal) => {
          const daTan = -(nArr[bAx] * dbVal + nArr[cAx] * dcVal) / nArr[ax];
          if (!curv) return Math.round(daTan);
          const dt = [0, 0, 0]; dt[bAx] = dbVal; dt[cAx] = dcVal; dt[ax] = daTan;
          const u = dt[0]*curv.t1[0] + dt[1]*curv.t1[1] + dt[2]*curv.t1[2];
          const v = dt[0]*curv.t2[0] + dt[1]*curv.t2[1] + dt[2]*curv.t2[2];
          if (u*u + v*v > (medStep * 4) ** 2) return Math.round(daTan);
          const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
          return Math.round(daTan + Math.max(-medStep * 2, Math.min(medStep * 2, sag / nArr[ax])));
        };

        for (let ci = 0; ci < m; ci++) {
          const idx = written, o = idx * 8, srcO = isEnc ? childrenOf[c][ci] * 8 : 0;
          const bP = isEnc ? curBits() : 0;
          let db, dc, resA;
          if (isEnc) {
            const curP = [ds.recs[srcO], ds.recs[srcO + 1], ds.recs[srcO + 2]];
            db = wrapSub(curP[bAx], parP[bAx], 16); dc = wrapSub(curP[cAx], parP[cAx], 16);
            resA = wrapSub(wrapSub(curP[ax], parP[ax], 16), calcPredDa(db, dc), 16);
            enc.signed(lvPosBase * S, db); enc.signed((lvPosBase + 1) * S, dc); enc.signed((lvPosBase + 2) * S, resA);
            bitCounts.pos += curBits() - bP;
          } else {
            db = decObj.signed(lvPosBase * S); dc = decObj.signed((lvPosBase + 1) * S); resA = decObj.signed((lvPosBase + 2) * S);
          }
          const curP = [0, 0, 0];
          curP[bAx] = wrapAdd(parP[bAx], db, 16, 0); curP[cAx] = wrapAdd(parP[cAx], dc, 16, 0);
          curP[ax] = wrapAdd(parP[ax], calcPredDa(db, dc) + resA, 16, 0);
          const x = curP[0], y = curP[1], z = curP[2];
          out[o] = x; out[o + 1] = y; out[o + 2] = z;

          // 360° Linear MLS interpolation for normal & color from ALL decoded points!
          const pred = predictAttrs360(x, y, z, h.knn(x, y, z, out, 8, 1), out, c);
          const pnu = pred[0], pnv = pred[1], pr = pred[2], pg = pred[3], pb = pred[4], effDist = pred[5];
          const bkt = effDist <= medStep * 0.85 ? 0 : (effDist <= medStep * 1.6 ? 1 : 2);
          const bN = isEnc ? curBits() : 0;
          if (isEnc) {
            enc.signed((4 + bkt * 2) * S, wrapSub(ds.recs[srcO + 3], pnu, 16));
            enc.signed((5 + bkt * 2) * S, wrapSub(ds.recs[srcO + 4], pnv, 16));
            bitCounts.nor += curBits() - bN;
            const bC = curBits();
            enc.signed((10 + bkt * 3) * S, wrapSub(ds.recs[srcO + 5], pr, 8));
            enc.signed((11 + bkt * 3) * S, wrapSub(ds.recs[srcO + 6], pg, 8));
            enc.signed((12 + bkt * 3) * S, wrapSub(ds.recs[srcO + 7], pb, 8));
            bitCounts.col += curBits() - bC;
            for (let f = 3; f < 8; f++) out[o + f] = ds.recs[srcO + f];
          } else {
            out[o + 3] = wrapAdd(pnu, decObj.signed((4 + bkt * 2) * S), 16, 1);
            out[o + 4] = wrapAdd(pnv, decObj.signed((5 + bkt * 2) * S), 16, 1);
            out[o + 5] = wrapAdd(pr, decObj.signed((10 + bkt * 3) * S), 8, 0);
            out[o + 6] = wrapAdd(pg, decObj.signed((11 + bkt * 3) * S), 8, 0);
            out[o + 7] = wrapAdd(pb, decObj.signed((12 + bkt * 3) * S), 8, 0);
          }
          h.insert(idx, x, y, z);
          written++;
        }
      }
      if (isEnc) prefixBytes.push({ level: li, pts: written, bytes: enc.bw.len });
    }
    return prefixBytes;
  };

  const prefix = run(true, null);
  const comp = enc.finish();
  const encMs = performance.now() - t0;
  const t1 = performance.now();
  const dec = new RangeDecoder(comp, 0, 36 * S, 5);
  out.fill(0);
  run(false, dec);
  const decMs = performance.now() - t1;
  verifyExact(ds.recs, out, ds.N, `${ds.name}:HierSubdiv`);
  const hdr = 2 + ds.levels.length * 6;
  return {
    bpp: (comp.length + hdr) / ds.N, encMs, decMs, prefix,
    fields: {
      cnt: +(bitCounts.cnt / 8 / ds.N).toFixed(2),
      pos: +(bitCounts.pos / 8 / ds.N).toFixed(2),
      nor: +(bitCounts.nor / 8 / ds.N).toFixed(2),
      col: +(bitCounts.col / 8 / ds.N).toFixed(2),
    }
  };
}

// ============================================================ Run!
const sets = [
  makeProgressiveSet('sphere (12k)', sphereShape),
  makeProgressiveSet('cube (12k)', cubeShape),
  makeProgressiveSet('knot (12k)', knotShape),
];

console.log('=== PROGRESSIVE HIERARCHICAL SURFACE SUBDIVISION BENCHMARK (bytes/pkt, 100% lossless verified) ===\n');
console.log('| Dataset | Prog Levels+Walk+Def (old .rss) | Whole-File Parabolic+CARC (non-prog) | Prog Walk + 360° MLS + CARC | **Hier Parent-Subdiv + 360° + CARC** | Subdiv breakdown (cnt/pos/nor/col) | Enc / Dec ms |');
console.log('|---|---:|---:|---:|---:|---|---:|');
for (const ds of sets) {
  const bProgDef = baselineProgDeflate(ds);
  const bWhole = baselineWholeCARC(ds);
  const vA = runProgWalk360(ds);
  const vB = runHierarchicalSubdiv(ds);
  console.log(`| ${ds.name} | ${bProgDef.toFixed(2)} | ${bWhole.toFixed(2)} | ${vA.bpp.toFixed(2)} | **${vB.bpp.toFixed(2)}** (${((1 - vB.bpp / bProgDef) * 100).toFixed(1)}% vs .rss, ${((vB.bpp - bWhole) >= 0 ? '+' : '') + (vB.bpp - bWhole).toFixed(2)} vs whole) | ${vB.fields.cnt}/${vB.fields.pos}/${vB.fields.nor}/${vB.fields.col} | ${Math.round(vB.encMs)} / ${Math.round(vB.decMs)} ms |`);
  console.log('  Progressive levels (HierSubdiv):', vB.prefix.map(p => `L${p.level}:${p.pts}pts=${(p.bytes/1024).toFixed(1)}KB`).join(' -> '));
}
