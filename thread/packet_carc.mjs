// Bit-exact lossless codec for oriented surface wave packets:
// 2nd-order parabolic osculating-surface geometry prediction + zero-topology causal spatial k-NN linear MLS
// attribute prediction + step-distance-conditioned 30-bit adaptive binary range coder (CARC).
// Zero external dependencies; works identically in Node.js and browsers.

const AC_TOP = 0x40000000, AC_HALF = 0x20000000, AC_Q1 = 0x10000000, AC_Q3 = 0x30000000;

function wrapSub(a, b, bits) {
  const m = 1 << bits, h = m >> 1;
  let d = (a - b) % m;
  if (d >= h) d -= m;
  if (d < -h) d += m;
  return d;
}
function wrapAdd(b, d, bits, signed) {
  const m = 1 << bits;
  let v = ((b + d) % m + m) % m;
  if (signed && v >= (m >> 1)) v -= m;
  return v;
}
function octEncI16(nx, ny, nz) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let u = nx / s, v = ny / s;
  if (nz < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [Math.round(Math.max(-1, Math.min(1, u)) * 32767), Math.round(Math.max(-1, Math.min(1, v)) * 32767)];
}
function octDecI16(qu, qv) {
  const u = qu / 32767, v = qv / 32767, nz = 1 - Math.abs(u) - Math.abs(v);
  const nx = nz < 0 ? (1 - Math.abs(v)) * Math.sign(u || 1) : u;
  const ny = nz < 0 ? (1 - Math.abs(u)) * Math.sign(v || 1) : v;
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
  constructor(nCtx = 1600, rate = 5) {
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
  unsignedSmall(base, val) {
    let k = 0;
    while (k < val && k < 12) { this.bit(base + k, 1); k++; }
    if (val < 12) this.bit(base + k, 0);
    else this.signed(base + 16, val - 12);
  }
  finish() {
    this.pending++;
    if (this.low < AC_Q1) this._emit(0); else this._emit(1);
    return this.bw.finish();
  }
}

class RangeDecoder {
  constructor(buf, offset = 0, nCtx = 1600, rate = 5) {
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
  unsignedSmall(base) {
    let k = 0;
    while (k < 12 && this.bit(base + k) === 1) k++;
    if (k < 12) return k;
    return 12 + this.signed(base + 16);
  }
}

class CausalHash {
  constructor(cellSize) { this.inv = 1 / Math.max(cellSize, 1); this.map = new Map(); }
  _key(cx, cy, cz) { return ((cx + 4096) * 8192 + (cy + 4096)) * 8192 + (cz + 4096); }
  insert(idx, x, y, z) {
    const k = this._key(Math.floor(x * this.inv), Math.floor(y * this.inv), Math.floor(z * this.inv));
    let arr = this.map.get(k); if (!arr) { arr = []; this.map.set(k, arr); }
    arr.push(idx);
  }
  rebuild(outRecs, count, newCellSize) {
    this.inv = 1 / Math.max(newCellSize, 1); this.map.clear();
    for (let i = 0; i < count; i++) this.insert(i, outRecs[i * 8], outRecs[i * 8 + 1], outRecs[i * 8 + 2]);
  }
  knn(x, y, z, outRecs, K = 6, radius = 1) {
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
    if (njx * n0x + njy * n0y + njz * n0z < .8) continue;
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

function predictAttrs(x, y, z, knn, outRecs, fallbackIdx) {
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
    const w = 1 / (u * u + v * v + .25);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dAttr = [njx - n0x, njy - n0y, njz - n0z, outRecs[oj + 5] - outRecs[o0 + 5], outRecs[oj + 6] - outRecs[o0 + 6], outRecs[oj + 7] - outRecs[o0 + 7]];
    for (let c = 0; c < 6; c++) { rhsU[c] += w * u * dAttr[c]; rhsV[c] += w * v * dAttr[c]; }
    cnt++;
  }
  const dxk = (x - p0x) / dScale, dyk = (y - p0y) / dScale, dzk = (z - p0z) / dScale;
  const uk = dxk * t1x + dyk * t1y + dzk * t1z, vk = dxk * t2x + dyk * t2y + dzk * t2z;
  let pnx = n0x, pny = n0y, pnz = n0z, pr = outRecs[o0 + 5], pg = outRecs[o0 + 6], pb = outRecs[o0 + 7];
  if (cnt >= 2) {
    const reg = .05, a = suu + reg, b = suv, c = svv + reg, det = a * c - b * b;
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

// Flat Int32Array `recs` of length n*8: [qx, qy, qz, qnu, qnv, cr, cg, cb] in thread order.
export function encodePacketsCARC(recs, n) {
  const sampleD = [];
  for (let k = 1; k < Math.min(n, 2000); k++) {
    const a = (k - 1) * 8, b = k * 8;
    sampleD.push(Math.hypot(recs[b] - recs[a], recs[b + 1] - recs[a + 1], recs[b + 2] - recs[a + 2]));
  }
  sampleD.sort((a, b) => a - b);
  const medStep = Math.max(16, Math.min(65535, Math.round(sampleD[sampleD.length >> 1] || 256)));
  const cellSize = Math.max(32, Math.min(65535, Math.round(medStep * 2.5)));
  const S = 64, enc = new RangeEncoder(24 * S, 5);
  const h = new CausalHash(cellSize);
  let p0 = 32768, p1 = 32768, p2 = 32768, pnU = 0, pnV = 0, pR = 0, pG = 0, pB = 0;

  for (let k = 0; k < n; k++) {
    const o = k * 8;
    const x = recs[o], y = recs[o + 1], z = recs[o + 2];
    if (k > 0) {
      const [nx, ny, nz] = octDecI16(pnU, pnV);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const b = (ax + 1) % 3, c = (ax + 2) % 3;
      const nArr = [nx, ny, nz], prevP = [p0, p1, p2], curP = [x, y, z];
      const curv = fitCurvature(k - 1, h.knn(p0, p1, p2, recs, 8), recs);
      const db = wrapSub(curP[b], prevP[b], 16), dc = wrapSub(curP[c], prevP[c], 16);
      const daTan = -(nArr[b] * db + nArr[c] * dc) / nArr[ax];
      let predDa = Math.round(daTan);
      if (curv) {
        const dt = [0, 0, 0]; dt[b] = db; dt[c] = dc; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v <= (medStep * 3) ** 2) {
          const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
          predDa = Math.round(daTan + Math.max(-medStep, Math.min(medStep, sag / nArr[ax])));
        }
      }
      const resA = wrapSub(wrapSub(curP[ax], prevP[ax], 16), predDa, 16);
      enc.signed(0 * S, db); enc.signed(1 * S, dc); enc.signed(2 * S, resA);
    } else {
      enc.signed(0 * S, wrapSub(x, p0, 16)); enc.signed(1 * S, wrapSub(y, p1, 16)); enc.signed(2 * S, wrapSub(z, p2, 16));
    }

    let pnu = pnU, pnv = pnV, pr = pR, pg = pG, pb = pB, effDist = medStep * 4;
    if (k > 0) {
      const pred = predictAttrs(x, y, z, h.knn(x, y, z, recs, 6), recs, k - 1);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4]; effDist = pred[5];
    }
    const bkt = effDist <= medStep * 1.15 ? 0 : (effDist <= medStep * 2.5 ? 1 : 2);
    enc.signed((4 + bkt * 2) * S, wrapSub(recs[o + 3], pnu, 16));
    enc.signed((5 + bkt * 2) * S, wrapSub(recs[o + 4], pnv, 16));
    enc.signed((10 + bkt * 3) * S, wrapSub(recs[o + 5], pr, 8));
    enc.signed((11 + bkt * 3) * S, wrapSub(recs[o + 6], pg, 8));
    enc.signed((12 + bkt * 3) * S, wrapSub(recs[o + 7], pb, 8));

    h.insert(k, x, y, z);
    p0 = x; p1 = y; p2 = z; pnU = recs[o + 3]; pnV = recs[o + 4]; pR = recs[o + 5]; pG = recs[o + 6]; pB = recs[o + 7];
  }
  const body = enc.finish();
  const out = new Uint8Array(4 + body.length);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, medStep, true); dv.setUint16(2, cellSize, true);
  out.set(body, 4);
  return out;
}

export function decodePacketsCARC(bytes, n) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const medStep = dv.getUint16(0, true), cellSize = dv.getUint16(2, true);
  const S = 64, dec = new RangeDecoder(bytes, 4, 24 * S, 5);
  const h = new CausalHash(cellSize);
  const out = new Int32Array(n * 8);
  let p0 = 32768, p1 = 32768, p2 = 32768, pnU = 0, pnV = 0, pR = 0, pG = 0, pB = 0;

  for (let k = 0; k < n; k++) {
    const o = k * 8;
    let x, y, z;
    if (k > 0) {
      const [nx, ny, nz] = octDecI16(pnU, pnV);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const b = (ax + 1) % 3, c = (ax + 2) % 3;
      const nArr = [nx, ny, nz], prevP = [p0, p1, p2];
      const curv = fitCurvature(k - 1, h.knn(p0, p1, p2, out, 8), out);
      const db = dec.signed(0 * S), dc = dec.signed(1 * S), resA = dec.signed(2 * S);
      const daTan = -(nArr[b] * db + nArr[c] * dc) / nArr[ax];
      let predDa = Math.round(daTan);
      if (curv) {
        const dt = [0, 0, 0]; dt[b] = db; dt[c] = dc; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v <= (medStep * 3) ** 2) {
          const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
          predDa = Math.round(daTan + Math.max(-medStep, Math.min(medStep, sag / nArr[ax])));
        }
      }
      const curP = [0, 0, 0];
      curP[b] = wrapAdd(prevP[b], db, 16, 0);
      curP[c] = wrapAdd(prevP[c], dc, 16, 0);
      curP[ax] = wrapAdd(prevP[ax], predDa + resA, 16, 0);
      x = curP[0]; y = curP[1]; z = curP[2];
    } else {
      x = wrapAdd(p0, dec.signed(0 * S), 16, 0);
      y = wrapAdd(p1, dec.signed(1 * S), 16, 0);
      z = wrapAdd(p2, dec.signed(2 * S), 16, 0);
    }
    out[o] = x; out[o + 1] = y; out[o + 2] = z;

    let pnu = pnU, pnv = pnV, pr = pR, pg = pG, pb = pB, effDist = medStep * 4;
    if (k > 0) {
      const pred = predictAttrs(x, y, z, h.knn(x, y, z, out, 6), out, k - 1);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4]; effDist = pred[5];
    }
    const bkt = effDist <= medStep * 1.15 ? 0 : (effDist <= medStep * 2.5 ? 1 : 2);
    out[o + 3] = wrapAdd(pnu, dec.signed((4 + bkt * 2) * S), 16, 1);
    out[o + 4] = wrapAdd(pnv, dec.signed((5 + bkt * 2) * S), 16, 1);
    out[o + 5] = wrapAdd(pr, dec.signed((10 + bkt * 3) * S), 8, 0);
    out[o + 6] = wrapAdd(pg, dec.signed((11 + bkt * 3) * S), 8, 0);
    out[o + 7] = wrapAdd(pb, dec.signed((12 + bkt * 3) * S), 8, 0);

    h.insert(k, x, y, z);
    p0 = x; p1 = y; p2 = z; pnU = out[o + 3]; pnV = out[o + 4]; pR = out[o + 5]; pG = out[o + 6]; pB = out[o + 7];
  }
  return out;
}

// ============================================================ Progressive Hierarchical Parent-Subdivision + 360° MLS + CARC
// Input `recs` (Int32Array length n*8) is ALREADY in progressive Poisson-disc order; `levelEnds` gives cumulative ends.
// Returns { bytes: Uint8Array, outOrder: Int32Array } where `outOrder[k]` is the input index placed at progressive slot `k`.
export function encodePacketsProgressiveCARC(recs, posFloat, n, levelEnds, walkFn) {
  const levels = [];
  let prevEnd = 0;
  const ends = (levelEnds && levelEnds.length) ? levelEnds : (() => {
    const e = []; let c = Math.min(256, n);
    while (c < n) { e.push(c); c = Math.min(n, c * 2); }
    e.push(n); return e;
  })();
  for (let i = 0; i < ends.length; i++) {
    const end = Math.min(n, ends[i]);
    if (end <= prevEnd) continue;
    if (end - prevEnd < 128 && i < ends.length - 1) continue;
    levels.push([prevEnd, end]); prevEnd = end;
  }
  if (!levels.length || levels[levels.length - 1][1] < n) levels.push([prevEnd, n]);

  const nLv = levels.length, lv0Len = levels[0][1] - levels[0][0];
  const lv0Ids = Array.from({ length: lv0Len }, (_, i) => levels[0][0] + i);
  const lv0Ord = walkFn ? walkFn(posFloat, lv0Ids, -1) : lv0Ids;
  const d0 = [];
  for (let k = 1; k < lv0Ord.length; k++) {
    const i0 = lv0Ord[k - 1] * 8, i1 = lv0Ord[k] * 8;
    d0.push(Math.hypot(recs[i1] - recs[i0], recs[i1 + 1] - recs[i0 + 1], recs[i1 + 2] - recs[i0 + 2]));
  }
  d0.sort((a, b) => a - b);
  const lvSteps = new Uint16Array(nLv);
  lvSteps[0] = Math.max(32, Math.min(65535, Math.round(d0[d0.length >> 1] || 2048)));
  for (let li = 1; li < nLv; li++) {
    lvSteps[li] = Math.max(24, Math.min(65535, Math.round(lvSteps[0] * Math.sqrt(lv0Len / Math.max(levels[li][1], 1)))));
  }

  const S = 64, enc = new RangeEncoder(36 * S, 5);
  const out = new Int32Array(n * 8), outOrder = new Int32Array(n);
  const h = new CausalHash(lvSteps[0] * 2.5);
  let written = 0, p0 = 32768, p1 = 32768, p2 = 32768, prevIdx = -1;

  // Level 0: base thread walk
  for (let k = 0; k < lv0Len; k++) {
    const srcIdx = lv0Ord[k], srcO = srcIdx * 8, idx = written, o = idx * 8;
    const x = recs[srcO], y = recs[srcO + 1], z = recs[srcO + 2];
    enc.signed(0 * S, wrapSub(x, p0, 16)); enc.signed(1 * S, wrapSub(y, p1, 16)); enc.signed(2 * S, wrapSub(z, p2, 16));
    out[o] = x; out[o + 1] = y; out[o + 2] = z;
    let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0;
    if (prevIdx >= 0) {
      const pred = predictAttrs(x, y, z, h.knn(x, y, z, out, 8, 2), out, prevIdx);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4];
    }
    enc.signed(4 * S, wrapSub(recs[srcO + 3], pnu, 16)); enc.signed(5 * S, wrapSub(recs[srcO + 4], pnv, 16));
    enc.signed(10 * S, wrapSub(recs[srcO + 5], pr, 8)); enc.signed(11 * S, wrapSub(recs[srcO + 6], pg, 8)); enc.signed(12 * S, wrapSub(recs[srcO + 7], pb, 8));
    for (let f = 3; f < 8; f++) out[o + f] = recs[srcO + f];
    h.insert(idx, x, y, z); outOrder[idx] = srcIdx;
    p0 = x; p1 = y; p2 = z; prevIdx = idx; written++;
  }

  // Levels 1..nLv-1: 360° Parent-Anchored Parabolic Subdivision + 360° Linear MLS
  for (let li = 1; li < nLv; li++) {
    const parentCount = written, medStep = lvSteps[li];
    h.rebuild(out, parentCount, Math.max(32, Math.round(medStep * 2.2)));
    const childrenOf = Array.from({ length: parentCount }, () => []);
    const [a, b] = levels[li];
    for (let i = a; i < b; i++) {
      const io = i * 8, x = recs[io], y = recs[io + 1], z = recs[io + 2];
      let knn = h.knn(x, y, z, out, 1, 1);
      if (!knn.idx.length) knn = h.knn(x, y, z, out, 1, 3);
      let bestC = knn.idx.length ? knn.idx[0] : 0;
      if (!knn.idx.length) {
        let bestD2 = Infinity;
        for (let c = 0; c < parentCount; c++) {
          const co = c * 8, d2 = (out[co] - x) ** 2 + (out[co + 1] - y) ** 2 + (out[co + 2] - z) ** 2;
          if (d2 < bestD2) { bestD2 = d2; bestC = c; }
        }
      }
      childrenOf[bestC].push(i);
    }
    const lvPosBase = 16 + Math.min(li - 1, 4) * 3;
    for (let c = 0; c < parentCount; c++) {
      const list = childrenOf[c], m = list.length;
      enc.unsignedSmall(31 * S, m);
      if (m === 0) continue;
      const co = c * 8, cx = out[co], cy = out[co + 1], cz = out[co + 2];
      const [nx, ny, nz] = octDecI16(out[co + 3], out[co + 4]);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
      const nArr = [nx, ny, nz], parP = [cx, cy, cz];
      const curv = fitCurvature(c, h.knn(cx, cy, cz, out, 8, 1), out);
      const calcPredDa = (dbVal, dcVal) => {
        const daTan = -(nArr[bAx] * dbVal + nArr[cAx] * dcVal) / nArr[ax];
        if (!curv) return Math.round(daTan);
        const dt = [0, 0, 0]; dt[bAx] = dbVal; dt[cAx] = dcVal; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v > (medStep * 4) ** 2) return Math.round(daTan);
        const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
        return Math.round(daTan + Math.max(-medStep * 2, Math.min(medStep * 2, sag / nArr[ax])));
      };
      for (let ci = 0; ci < m; ci++) {
        const srcIdx = list[ci], srcO = srcIdx * 8, idx = written, o = idx * 8;
        const curP = [recs[srcO], recs[srcO + 1], recs[srcO + 2]];
        const db = wrapSub(curP[bAx], parP[bAx], 16), dc = wrapSub(curP[cAx], parP[cAx], 16);
        const resA = wrapSub(wrapSub(curP[ax], parP[ax], 16), calcPredDa(db, dc), 16);
        enc.signed(lvPosBase * S, db); enc.signed((lvPosBase + 1) * S, dc); enc.signed((lvPosBase + 2) * S, resA);
        const x = curP[0], y = curP[1], z = curP[2];
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        const pred = predictAttrs(x, y, z, h.knn(x, y, z, out, 8, 1), out, c);
        const bkt = pred[5] <= medStep * 0.85 ? 0 : (pred[5] <= medStep * 1.6 ? 1 : 2);
        enc.signed((4 + bkt * 2) * S, wrapSub(recs[srcO + 3], pred[0], 16));
        enc.signed((5 + bkt * 2) * S, wrapSub(recs[srcO + 4], pred[1], 16));
        enc.signed((10 + bkt * 3) * S, wrapSub(recs[srcO + 5], pred[2], 8));
        enc.signed((11 + bkt * 3) * S, wrapSub(recs[srcO + 6], pred[3], 8));
        enc.signed((12 + bkt * 3) * S, wrapSub(recs[srcO + 7], pred[4], 8));
        for (let f = 3; f < 8; f++) out[o + f] = recs[srcO + f];
        h.insert(idx, x, y, z); outOrder[idx] = srcIdx; written++;
      }
    }
  }
  const body = enc.finish();
  const hdrLen = 4 + nLv * 2;
  const bytes = new Uint8Array(hdrLen + body.length);
  const dv = new DataView(bytes.buffer);
  dv.setUint16(0, nLv, true); dv.setUint16(2, lv0Len, true);
  for (let li = 0; li < nLv; li++) dv.setUint16(4 + li * 2, lvSteps[li], true);
  bytes.set(body, hdrLen);
  return { bytes, outOrder, levelEnds: levels.map(l => l[1]) };
}

export function decodePacketsProgressiveCARC(bytes, n) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const nLv = dv.getUint16(0, true), lv0Len = dv.getUint16(2, true);
  const lvSteps = new Uint16Array(nLv);
  for (let li = 0; li < nLv; li++) lvSteps[li] = dv.getUint16(4 + li * 2, true);
  const hdrLen = 4 + nLv * 2;
  const S = 64, dec = new RangeDecoder(bytes, hdrLen, 36 * S, 5);
  const out = new Int32Array(n * 8), levelEnds = [];
  const h = new CausalHash(lvSteps[0] * 2.5);
  let written = 0, p0 = 32768, p1 = 32768, p2 = 32768, prevIdx = -1;

  for (let k = 0; k < lv0Len; k++) {
    const idx = written, o = idx * 8;
    const x = wrapAdd(p0, dec.signed(0 * S), 16, 0);
    const y = wrapAdd(p1, dec.signed(1 * S), 16, 0);
    const z = wrapAdd(p2, dec.signed(2 * S), 16, 0);
    out[o] = x; out[o + 1] = y; out[o + 2] = z;
    let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0;
    if (prevIdx >= 0) {
      const pred = predictAttrs(x, y, z, h.knn(x, y, z, out, 8, 2), out, prevIdx);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4];
    }
    out[o + 3] = wrapAdd(pnu, dec.signed(4 * S), 16, 1); out[o + 4] = wrapAdd(pnv, dec.signed(5 * S), 16, 1);
    out[o + 5] = wrapAdd(pr, dec.signed(10 * S), 8, 0); out[o + 6] = wrapAdd(pg, dec.signed(11 * S), 8, 0); out[o + 7] = wrapAdd(pb, dec.signed(12 * S), 8, 0);
    h.insert(idx, x, y, z); p0 = x; p1 = y; p2 = z; prevIdx = idx; written++;
  }
  levelEnds.push(written);

  for (let li = 1; li < nLv; li++) {
    const parentCount = written, medStep = lvSteps[li];
    h.rebuild(out, parentCount, Math.max(32, Math.round(medStep * 2.2)));
    const lvPosBase = 16 + Math.min(li - 1, 4) * 3;
    for (let c = 0; c < parentCount; c++) {
      const m = dec.unsignedSmall(31 * S);
      if (m === 0) continue;
      const co = c * 8, cx = out[co], cy = out[co + 1], cz = out[co + 2];
      const [nx, ny, nz] = octDecI16(out[co + 3], out[co + 4]);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
      const nArr = [nx, ny, nz], parP = [cx, cy, cz];
      const curv = fitCurvature(c, h.knn(cx, cy, cz, out, 8, 1), out);
      const calcPredDa = (dbVal, dcVal) => {
        const daTan = -(nArr[bAx] * dbVal + nArr[cAx] * dcVal) / nArr[ax];
        if (!curv) return Math.round(daTan);
        const dt = [0, 0, 0]; dt[bAx] = dbVal; dt[cAx] = dcVal; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v > (medStep * 4) ** 2) return Math.round(daTan);
        const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
        return Math.round(daTan + Math.max(-medStep * 2, Math.min(medStep * 2, sag / nArr[ax])));
      };
      for (let ci = 0; ci < m; ci++) {
        const idx = written, o = idx * 8;
        const db = dec.signed(lvPosBase * S), dc = dec.signed((lvPosBase + 1) * S), resA = dec.signed((lvPosBase + 2) * S);
        const curP = [0, 0, 0];
        curP[bAx] = wrapAdd(parP[bAx], db, 16, 0); curP[cAx] = wrapAdd(parP[cAx], dc, 16, 0);
        curP[ax] = wrapAdd(parP[ax], calcPredDa(db, dc) + resA, 16, 0);
        const x = curP[0], y = curP[1], z = curP[2];
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        const pred = predictAttrs(x, y, z, h.knn(x, y, z, out, 8, 1), out, c);
        const bkt = pred[5] <= medStep * 0.85 ? 0 : (pred[5] <= medStep * 1.6 ? 1 : 2);
        out[o + 3] = wrapAdd(pred[0], dec.signed((4 + bkt * 2) * S), 16, 1);
        out[o + 4] = wrapAdd(pred[1], dec.signed((5 + bkt * 2) * S), 16, 1);
        out[o + 5] = wrapAdd(pred[2], dec.signed((10 + bkt * 3) * S), 8, 0);
        out[o + 6] = wrapAdd(pred[3], dec.signed((11 + bkt * 3) * S), 8, 0);
        out[o + 7] = wrapAdd(pred[4], dec.signed((12 + bkt * 3) * S), 8, 0);
        h.insert(idx, x, y, z); written++;
      }
    }
    levelEnds.push(written);
  }
  return { recs: out, levelEnds };
}
