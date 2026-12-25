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
  const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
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
    this.cell = Math.max(newCellSize, 1);
    this.inv = 1 / this.cell; this.map.clear();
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
  const nl = Math.sqrt(pnx * pnx + pny * pny + pnz * pnz) || 1;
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

// ============================================================ RSI5: Canonical Tangent-Frame Surface Subdivision + Tangent-Frame Cubic Hermite + Parent-Anchored 3D-Cubic MLS + 14-bit Warm-Start CARC
// Eliminates random lateral Poisson-disc jitter by placing progressive child packets at deterministic canonical
// tangent-plane slots (alternating 45° quincunx grid) snapped onto the exact curved surface along the dominant normal axis.
// Transmits ONLY: zero-bit dead-slot skipped causal-distance-conditioned occupancy + 1D tangent-frame Cubic Hermite sagitta residual
// + parent-anchored 3D-cubic MLS normal/color residuals with level-warm-started 14-bit adaptive binary range coding.
// 100% bit-exact lossless round-trip for every generated packet [qx, qy, qz, qnu, qnv, cr, cg, cb].

const P14_MAX = 16384, P14_HALF = 8192;

class RangeEncoder14 {
  constructor(nCtx = 4224, rate = 5) {
    this.bw = new BitWriter(); this.low = 0; this.high = AC_TOP - 1; this.pending = 0;
    this.p = new Uint16Array(nCtx).fill(P14_HALF); this.rate = rate;
  }
  copyCtx(dst, src, len) { for (let i = 0; i < len; i++) this.p[dst + i] = this.p[src + i]; }
  _emit(b) { this.bw.bit(b); const inv = b ^ 1; while (this.pending > 0) { this.bw.bit(inv); this.pending--; } }
  bit(ctx, b) {
    const p0 = this.p[ctx], range = this.high - this.low + 1;
    const mid = this.low + Math.floor((range * p0) / P14_MAX) - 1;
    if (b === 0) this.high = mid; else this.low = mid + 1;
    for (;;) {
      if (this.high < AC_HALF) this._emit(0);
      else if (this.low >= AC_HALF) { this._emit(1); this.low -= AC_HALF; this.high -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.pending++; this.low -= AC_Q1; this.high -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1;
    }
    const np = b === 0 ? p0 + ((P14_MAX - p0) >> this.rate) : p0 - (p0 >> this.rate);
    this.p[ctx] = np < 4 ? 4 : (np > P14_MAX - 4 ? P14_MAX - 4 : np);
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
  finish() {
    this.pending++;
    if (this.low < AC_Q1) this._emit(0); else this._emit(1);
    return this.bw.finish();
  }
}

class RangeDecoder14 {
  constructor(buf, offset = 0, nCtx = 4224, rate = 5) {
    this.br = new BitReader(buf, offset); this.low = 0; this.high = AC_TOP - 1; this.code = 0;
    for (let i = 0; i < 30; i++) this.code = this.code * 2 + this.br.bit();
    this.p = new Uint16Array(nCtx).fill(P14_HALF); this.rate = rate;
  }
  copyCtx(dst, src, len) { for (let i = 0; i < len; i++) this.p[dst + i] = this.p[src + i]; }
  bit(ctx) {
    const p0 = this.p[ctx], range = this.high - this.low + 1;
    const mid = this.low + Math.floor((range * p0) / P14_MAX) - 1;
    let b;
    if (this.code <= mid) { b = 0; this.high = mid; } else { b = 1; this.low = mid + 1; }
    for (;;) {
      if (this.high < AC_HALF) {}
      else if (this.low >= AC_HALF) { this.low -= AC_HALF; this.high -= AC_HALF; this.code -= AC_HALF; }
      else if (this.low >= AC_Q1 && this.high < AC_Q3) { this.low -= AC_Q1; this.high -= AC_Q1; this.code -= AC_Q1; }
      else break;
      this.low = this.low * 2; this.high = this.high * 2 + 1; this.code = this.code * 2 + this.br.bit();
    }
    const np = b === 0 ? p0 + ((P14_MAX - p0) >> this.rate) : p0 - (p0 >> this.rate);
    this.p[ctx] = np < 4 ? 4 : (np > P14_MAX - 4 ? P14_MAX - 4 : np);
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

const OFF27 = [
  [0,0,0],
  [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
  [1,1,0],[1,-1,0],[-1,1,0],[-1,-1,0],[1,0,1],[1,0,-1],[-1,0,1],[-1,0,-1],[0,1,1],[0,1,-1],[0,-1,1],[0,-1,-1],
  [1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1],[-1,1,1],[-1,1,-1],[-1,-1,1],[-1,-1,-1],
];

// Fast zero-allocation typed-array spatial hash for RSI5
class FastCausalHash {
  constructor(cellSize, cap = 32768) {
    this.cell = Math.max(cellSize, 1);
    this.inv = 1 / this.cell;
    let sz = 1024; while (sz < cap * 2) sz *= 2;
    this.mask = sz - 1;
    this.head = new Int32Array(sz).fill(-1);
    this.next = new Int32Array(Math.max(cap, 1024));
    this.bestIdx = new Int32Array(32);
    this.bestD2 = new Float64Array(32);
  }
  _slot(cx, cy, cz) { return ((Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) >>> 0) & this.mask; }
  insert(idx, x, y, z) {
    if (idx >= this.next.length) { const n = new Int32Array(this.next.length * 2); n.set(this.next); this.next = n; }
    const s = this._slot(Math.floor(x * this.inv), Math.floor(y * this.inv), Math.floor(z * this.inv));
    this.next[idx] = this.head[s]; this.head[s] = idx;
  }
  rebuild(outRecs, count, newCellSize) {
    this.cell = Math.max(newCellSize, 1);
    this.inv = 1 / this.cell;
    if (count * 2 > this.head.length) {
      let sz = this.head.length; while (sz < count * 2) sz *= 2;
      this.head = new Int32Array(sz); this.mask = sz - 1;
    }
    this.head.fill(-1);
    if (count > this.next.length) this.next = new Int32Array(count * 2);
    const inv = this.inv, head = this.head, next = this.next, mask = this.mask;
    for (let i = 0; i < count; i++) {
      const o = i * 8;
      const cx = Math.floor(outRecs[o] * inv), cy = Math.floor(outRecs[o + 1] * inv), cz = Math.floor(outRecs[o + 2] * inv);
      const s = ((Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) >>> 0) & mask;
      next[i] = head[s]; head[s] = i;
    }
  }
  // Ultra-fast nearest squared distance query (zero array writes)
  nearestD2(x, y, z, outRecs, radius = 1) {
    const cx = Math.floor(x * this.inv), cy = Math.floor(y * this.inv), cz = Math.floor(z * this.inv);
    const head = this.head, next = this.next, mask = this.mask;
    let best = 1e30;
    for (let dz = -radius; dz <= radius; dz++) {
      const hz = Math.imul(cz + dz, 83492791);
      for (let dy = -radius; dy <= radius; dy++) {
        const hyz = Math.imul(cy + dy, 19349663) ^ hz;
        for (let dx = -radius; dx <= radius; dx++) {
          let j = head[((Math.imul(cx + dx, 73856093) ^ hyz) >>> 0) & mask];
          while (j >= 0) {
            const o = j * 8;
            const d0 = outRecs[o] - x, d1 = outRecs[o + 1] - y, d2 = outRecs[o + 2] - z;
            const dist2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (dist2 < best) best = dist2;
            j = next[j];
          }
        }
      }
    }
    return best;
  }
  knn(x, y, z, outRecs, K = 16, radius = 1) {
    const cx = Math.floor(x * this.inv), cy = Math.floor(y * this.inv), cz = Math.floor(z * this.inv);
    const bi = this.bestIdx, bd = this.bestD2, head = this.head, next = this.next, mask = this.mask;
    let len = 0;
    if (radius === 1) {
      const cell = this.cell;
      const dxn = Math.max(0, x - cx * cell - 1), dxp = Math.max(0, (cx + 1) * cell - x - 1);
      const dyn = Math.max(0, y - cy * cell - 1), dyp = Math.max(0, (cy + 1) * cell - y - 1);
      const dzn = Math.max(0, z - cz * cell - 1), dzp = Math.max(0, (cz + 1) * cell - z - 1);
      const ex2 = [dxn * dxn, 0, dxp * dxp], ey2 = [dyn * dyn, 0, dyp * dyp], ez2 = [dzn * dzn, 0, dzp * dzp];
      for (let oi = 0; oi < 27; oi++) {
        const off = OFF27[oi];
        if (len === K && ex2[off[0] + 1] + ey2[off[1] + 1] + ez2[off[2] + 1] > bd[K - 1]) continue;
        let j = head[((Math.imul(cx + off[0], 73856093) ^ Math.imul(cy + off[1], 19349663) ^ Math.imul(cz + off[2], 83492791)) >>> 0) & mask];
        while (j >= 0) {
          const o = j * 8;
          const d0 = outRecs[o] - x, d1 = outRecs[o + 1] - y, d2 = outRecs[o + 2] - z;
          const dist2 = d0 * d0 + d1 * d1 + d2 * d2;
          if (len < K) {
            let p = len++; bi[p] = j; bd[p] = dist2;
            while (p > 0 && bd[p] < bd[p - 1]) {
              const td = bd[p]; bd[p] = bd[p - 1]; bd[p - 1] = td;
              const ti = bi[p]; bi[p] = bi[p - 1]; bi[p - 1] = ti; p--;
            }
          } else if (dist2 < bd[K - 1]) {
            let p = K - 1; bi[p] = j; bd[p] = dist2;
            while (p > 0 && bd[p] < bd[p - 1]) {
              const td = bd[p]; bd[p] = bd[p - 1]; bd[p - 1] = td;
              const ti = bi[p]; bi[p] = bi[p - 1]; bi[p - 1] = ti; p--;
            }
          }
          j = next[j];
        }
      }
      return { len, idx: bi, d2: bd };
    }
    for (let dz = -radius; dz <= radius; dz++) {
      const hz = Math.imul(cz + dz, 83492791);
      for (let dy = -radius; dy <= radius; dy++) {
        const hyz = Math.imul(cy + dy, 19349663) ^ hz;
        for (let dx = -radius; dx <= radius; dx++) {
          let j = head[((Math.imul(cx + dx, 73856093) ^ hyz) >>> 0) & mask];
          while (j >= 0) {
            const o = j * 8;
            const d0 = outRecs[o] - x, d1 = outRecs[o + 1] - y, d2 = outRecs[o + 2] - z;
            const dist2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (len < K) {
              let p = len++; bi[p] = j; bd[p] = dist2;
              while (p > 0 && bd[p] < bd[p - 1]) {
                const td = bd[p]; bd[p] = bd[p - 1]; bd[p - 1] = td;
                const ti = bi[p]; bi[p] = bi[p - 1]; bi[p - 1] = ti; p--;
              }
            } else if (dist2 < bd[K - 1]) {
              let p = K - 1; bi[p] = j; bd[p] = dist2;
              while (p > 0 && bd[p] < bd[p - 1]) {
                const td = bd[p]; bd[p] = bd[p - 1]; bd[p - 1] = td;
                const ti = bi[p]; bi[p] = bi[p - 1]; bi[p - 1] = ti; p--;
              }
            }
            j = next[j];
          }
        }
      }
    }
    return { len, idx: bi, d2: bd };
  }
}

// Pre-allocated scratch buffers for zero-GC linear solves in RSI5
const _M12 = new Float64Array(144), _B12 = new Float64Array(72), _sol12 = new Float64Array(72);
const _phi12 = new Float64Array(12), _dpu10 = new Float64Array(10), _dpv10 = new Float64Array(10);
const _pU = new Float64Array(18), _pV = new Float64Array(18), _pH = new Float64Array(18), _pW = new Float64Array(18);
const _pNx = new Float64Array(18), _pNy = new Float64Array(18), _pNz = new Float64Array(18);
const _pR = new Float64Array(18), _pG = new Float64Array(18), _pB = new Float64Array(18);

const _invD12 = new Float64Array(12);
function solveSpdInPlace(M, B, sol, n, nRhs) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = M[ri + i];
    for (let k = 0; k < i; k++) { const lik = M[ri + k]; s -= lik * lik; }
    if (s <= 1e-12) return false;
    const lii = Math.sqrt(s), id = 1 / lii;
    M[ri + i] = lii; _invD12[i] = id;
    for (let j = i + 1; j < n; j++) {
      const rj = j * n;
      let t = M[ri + j];
      for (let k = 0; k < i; k++) t -= M[ri + k] * M[rj + k];
      M[rj + i] = t * id;
    }
  }
  for (let i = 0; i < n; i++) {
    const ri = i * n, bi = i * nRhs, id = _invD12[i];
    for (let k = 0; k < nRhs; k++) {
      let acc = B[bi + k];
      for (let c = 0; c < i; c++) acc -= M[ri + c] * B[c * nRhs + k];
      B[bi + k] = acc * id;
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    const bi = i * nRhs, id = _invD12[i];
    for (let k = 0; k < nRhs; k++) {
      let acc = B[bi + k];
      for (let j = i + 1; j < n; j++) acc -= M[j * n + i] * sol[j * nRhs + k];
      sol[bi + k] = acc * id;
    }
  }
  return true;
}

const _S45 = Math.SQRT1_2;
const _DIRS_0 = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const _DIRS_45 = [[_S45, _S45], [-_S45, _S45], [-_S45, -_S45], [_S45, -_S45]];

function tangentFrame(nx, ny, nz) {
  let t1x, t1y, t1z;
  if (Math.abs(nx) < 0.8) { t1x = 0; t1y = -nz; t1z = ny; } else { t1x = -nz; t1y = 0; t1z = nx; }
  const l = Math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z) || 1;
  t1x /= l; t1y /= l; t1z /= l;
  const t2x = ny * t1z - nz * t1y, t2y = nz * t1x - nx * t1z, t2z = nx * t1y - ny * t1x;
  return [t1x, t1y, t1z, t2x, t2y, t2z];
}

function fitCurvatureFast(j0, knn, outRecs) {
  const len = knn.len;
  if (len < 3) return null;
  const o0 = j0 * 8, baseNu = outRecs[o0 + 3], baseNv = outRecs[o0 + 4];
  const [n0x, n0y, n0z] = octDecI16(baseNu, baseNv);
  const [t1x, t1y, t1z, t2x, t2y, t2z] = tangentFrame(n0x, n0y, n0z);
  const p0x = outRecs[o0], p0y = outRecs[o0 + 1], p0z = outRecs[o0 + 2];
  let suu = 0, suv = 0, svv = 0, ru1 = 0, rv1 = 0, ru2 = 0, rv2 = 0, cnt = 0, anyDiff = false;
  for (let m = 0; m < len; m++) {
    const j = knn.idx[m]; if (j === j0) continue;
    const oj = j * 8;
    if (outRecs[oj + 3] === baseNu && outRecs[oj + 4] === baseNv) { cnt++; continue; }
    const [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
    if (njx * n0x + njy * n0y + njz * n0z < .8) continue;
    anyDiff = true;
    const dx = outRecs[oj] - p0x, dy = outRecs[oj + 1] - p0y, dz = outRecs[oj + 2] - p0z;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z;
    const r2 = u * u + v * v; if (r2 < 1) continue;
    const w = 1 / (r2 + 64);
    suu += w * u * u; suv += w * u * v; svv += w * v * v;
    const dn1 = njx * t1x + njy * t1y + njz * t1z, dn2 = njx * t2x + njy * t2y + njz * t2z;
    ru1 += w * u * dn1; rv1 += w * v * dn1; ru2 += w * u * dn2; rv2 += w * v * dn2;
    cnt++;
  }
  if (!anyDiff || cnt < 2) return null;
  const reg = 1e-4 * (suu + svv + 1);
  const a = suu + reg, b = suv, c = svv + reg, det = a * c - b * b;
  if (det <= 1e-12) return null;
  const invD = 1 / det;
  const k11 = (c * ru1 - b * rv1) * invD, k12 = (a * rv1 - b * ru1) * invD;
  const k21 = (c * ru2 - b * rv2) * invD, k22 = (a * rv2 - b * ru2) * invD;
  return { t1: [t1x, t1y, t1z], t2: [t2x, t2y, t2z], k11, k12: .5 * (k12 + k21), k22 };
}

// Local Tangent-Frame Cubic Hermite Surface + 3-step exact ray-intersection along cardinal axis `ax`!
// Runs ONLY on occupied slots (zero cost on empty slots!) and fast-paths planar patches in O(1).
function predictHeightTangentHermite(ax, bAx, cAx, bVal, cVal, predAx0, parNu, parNv, parN, knn, outRecs, step, fastMode = false) {
  const len = Math.min(knn.len, fastMode ? 9 : 14);
  if (len < 5) return predAx0;
  // Planar patch fast-path: if all coherent neighbors share parent's exact normal, tangent plane is exact!
  let anyCurved = false;
  for (let m = 0; m < len; m++) {
    const o = knn.idx[m] * 8;
    if (outRecs[o + 3] !== parNu || outRecs[o + 4] !== parNv) { anyCurved = true; break; }
  }
  if (!anyCurved) return predAx0;

  const p0x = ax === 0 ? predAx0 : (bAx === 0 ? bVal : cVal);
  const p0y = ax === 1 ? predAx0 : (bAx === 1 ? bVal : cVal);
  const p0z = ax === 2 ? predAx0 : (bAx === 2 ? bVal : cVal);
  const scale = Math.max(step, 1), invScale2 = 1 / (scale * scale);

  let rx = parN[0], ry = parN[1], rz = parN[2];
  for (let m = 0; m < Math.min(len, 6); m++) {
    const o = knn.idx[m] * 8, [njx, njy, njz] = octDecI16(outRecs[o + 3], outRecs[o + 4]);
    if (njx * parN[0] + njy * parN[1] + njz * parN[2] < 0.5) continue;
    const w = 1 / (knn.d2[m] * invScale2 + 0.15);
    rx += w * njx; ry += w * njy; rz += w * njz;
  }
  const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1; rx /= rl; ry /= rl; rz /= rl;
  const [t1x, t1y, t1z, t2x, t2y, t2z] = tangentFrame(rx, ry, rz);

  if (fastMode) {
    const M = _M12, B = _B12, phi = _phi12;
    M.fill(0, 0, 36); B.fill(0, 0, 6);
    let cnt = 0;
    const UI = [1, 3, 4], VI = [2, 4, 5];
    for (let m = 0; m < len; m++) {
      const o = knn.idx[m] * 8, [njx, njy, njz] = octDecI16(outRecs[o + 3], outRecs[o + 4]);
      const nw = njx * rx + njy * ry + njz * rz;
      if (nw < 0.35) continue;
      const dx = (outRecs[o] - p0x) / scale, dy = (outRecs[o + 1] - p0y) / scale, dz = (outRecs[o + 2] - p0z) / scale;
      const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z, h = dx * rx + dy * ry + dz * rz;
      const r2 = u * u + v * v + h * h;
      if (r2 > 9) continue;
      const w = 1 / (r2 * r2 + 0.03);
      phi[0] = 1; phi[1] = u; phi[2] = v; phi[3] = u * u; phi[4] = u * v; phi[5] = v * v;
      for (let r = 0; r < 6; r++) {
        const wr = w * phi[r], r6 = r * 6;
        for (let c = r; c < 6; c++) M[r6 + c] += wr * phi[c];
        B[r] += wr * h;
      }
      const gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
      const gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
      const ws = w * 0.55, uvV = [1, 2 * u, v], vvV = [1, u, 2 * v];
      for (let i = 0; i < 3; i++) { const r = UI[i], wru = ws * uvV[i], r6 = r * 6; for (let j = i; j < 3; j++) M[r6 + UI[j]] += wru * uvV[j]; B[r] += wru * gu; }
      for (let i = 0; i < 3; i++) { const r = VI[i], wrv = ws * vvV[i], r6 = r * 6; for (let j = i; j < 3; j++) M[r6 + VI[j]] += wrv * vvV[j]; B[r] += wrv * gv; }
      cnt++;
    }
    if (cnt < 4) return predAx0;
    const tr = M[0] + 1;
    for (let d = 1; d < 6; d++) M[d * 6 + d] += (d < 3 ? 1e-6 : 1e-5) * tr;
    if (!solveSpdInPlace(M, B, _sol12, 6, 1)) return predAx0;
    const c = _sol12;
    const eU = ax === 0 ? t1x : (ax === 1 ? t1y : t1z);
    const eV = ax === 0 ? t2x : (ax === 1 ? t2y : t2z);
    const eH = ax === 0 ? rx : (ax === 1 ? ry : rz);
    if (Math.abs(eH) < 0.25) return predAx0;
    let s = c[0] / eH;
    for (let it = 0; it < 3; it++) {
      const u = s * eU, v = s * eV;
      const val = c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v;
      const du = c[1] + 2 * c[3] * u + c[4] * v, dv = c[2] + c[4] * u + 2 * c[5] * v;
      const f = s * eH - val, df = eH - du * eU - dv * eV;
      if (Math.abs(df) < 0.15) break;
      s -= f / df;
    }
    const delta = s * scale;
    if (!Number.isFinite(delta) || Math.abs(delta) > step * 1.5) return predAx0;
    return Math.max(0, Math.min(65535, Math.round(predAx0 + delta)));
  }

  const M = _M12, B = _B12, phi = _phi12, dpu = _dpu10, dpv = _dpv10;
  M.fill(0, 0, 100); B.fill(0, 0, 10);
  let cnt = 0;
  for (let m = 0; m < len; m++) {
    const o = knn.idx[m] * 8, [njx, njy, njz] = octDecI16(outRecs[o + 3], outRecs[o + 4]);
    const nw = njx * rx + njy * ry + njz * rz;
    if (nw < 0.35) continue;
    const dx = (outRecs[o] - p0x) / scale, dy = (outRecs[o + 1] - p0y) / scale, dz = (outRecs[o + 2] - p0z) / scale;
    const u = dx * t1x + dy * t1y + dz * t1z, v = dx * t2x + dy * t2y + dz * t2z, h = dx * rx + dy * ry + dz * rz;
    const r2 = u * u + v * v + h * h;
    if (r2 > 9) continue;
    const w = 1 / (r2 * r2 + 0.03);
    const u2 = u * u, uv = u * v, v2 = v * v;
    phi[0] = 1; phi[1] = u; phi[2] = v; phi[3] = u2; phi[4] = uv; phi[5] = v2;
    phi[6] = u2 * u; phi[7] = u2 * v; phi[8] = u * v2; phi[9] = v2 * v;
    for (let r = 0; r < 10; r++) {
      const wr = w * phi[r], r10 = r * 10;
      for (let c = r; c < 10; c++) M[r10 + c] += wr * phi[c];
      B[r] += wr * h;
    }
    const gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
    const gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
    const ws = w * 0.55;
    dpu[1] = 1; dpu[2] = 0; dpu[3] = 2 * u; dpu[4] = v; dpu[5] = 0;
    dpu[6] = 3 * u2; dpu[7] = 2 * uv; dpu[8] = v2; dpu[9] = 0;
    dpv[1] = 0; dpv[2] = 1; dpv[3] = 0; dpv[4] = u; dpv[5] = 2 * v;
    dpv[6] = 0; dpv[7] = u2; dpv[8] = 2 * uv; dpv[9] = 3 * v2;
    for (let r = 1; r < 10; r++) {
      const wru = ws * dpu[r], wrv = ws * dpv[r], r10 = r * 10;
      for (let c = r; c < 10; c++) M[r10 + c] += wru * dpu[c] + wrv * dpv[c];
      B[r] += wru * gu + wrv * gv;
    }
    cnt++;
  }
  if (cnt < 5) return predAx0;
  const tr = M[0] + 1;
  for (let d = 1; d < 10; d++) M[d * 10 + d] += (d < 3 ? 1e-6 : (d < 6 ? 1e-5 : 5e-5)) * tr;
  if (!solveSpdInPlace(M, B, _sol12, 10, 1)) return predAx0;
  const c = _sol12;
  const eU = ax === 0 ? t1x : (ax === 1 ? t1y : t1z);
  const eV = ax === 0 ? t2x : (ax === 1 ? t2y : t2z);
  const eH = ax === 0 ? rx : (ax === 1 ? ry : rz);
  if (Math.abs(eH) < 0.25) return predAx0;
  let s = c[0] / eH;
  for (let it = 0; it < 3; it++) {
    const u = s * eU, v = s * eV, u2 = u * u, uv = u * v, v2 = v * v;
    const val = c[0] + c[1] * u + c[2] * v + c[3] * u2 + c[4] * uv + c[5] * v2 + c[6] * u2 * u + c[7] * u2 * v + c[8] * u * v2 + c[9] * v2 * v;
    const du = c[1] + 2 * c[3] * u + c[4] * v + 3 * c[6] * u2 + 2 * c[7] * uv + c[8] * v2;
    const dv = c[2] + c[4] * u + 2 * c[5] * v + c[7] * u2 + 2 * c[8] * uv + 3 * c[9] * v2;
    const f = s * eH - val, df = eH - du * eU - dv * eV;
    if (Math.abs(df) < 0.15) break;
    s -= f / df;
  }
  const delta = s * scale;
  if (!Number.isFinite(delta) || Math.abs(delta) > step * 1.5) return predAx0;
  return Math.max(0, Math.min(65535, Math.round(predAx0 + delta)));
}

// Parent-Anchored 3D-Cubic MLS for Normal & Color (exact O(1) fast-path on planar/constant patches!)
function predictAttrsSubdiv(x, y, z, knn, outRecs, fallbackIdx, anchorParent = true, fastMode = false) {
  const len = knn.len;
  if (len === 0) {
    const o = fallbackIdx * 8;
    return [outRecs[o + 3], outRecs[o + 4], outRecs[o + 5], outRecs[o + 6], outRecs[o + 7], 1e9];
  }
  const oPar = fallbackIdx * 8;
  const [pn0x, pn0y, pn0z] = octDecI16(outRecs[oPar + 3], outRecs[oPar + 4]);
  let j0 = fallbackIdx, d0 = Math.sqrt(knn.d2[0]);
  if (anchorParent) {
    for (let m = 0; m < len; m++) {
      const oj = knn.idx[m] * 8, [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
      if (njx * pn0x + njy * pn0y + njz * pn0z >= 0.55) { j0 = knn.idx[m]; d0 = Math.sqrt(knn.d2[m]); break; }
    }
  } else {
    j0 = knn.idx[0];
  }
  const o0 = j0 * 8;
  const baseNu = outRecs[o0 + 3], baseNv = outRecs[o0 + 4];
  const baseR = outRecs[o0 + 5], baseG = outRecs[o0 + 6], baseB = outRecs[o0 + 7];
  const [n0x, n0y, n0z] = octDecI16(baseNu, baseNv);
  const dScale = Math.max(d0, 1), invD2 = 1 / (dScale * dScale);
  let rx = n0x, ry = n0y, rz = n0z;
  for (let m = 0; m < Math.min(len, 6); m++) {
    const j = knn.idx[m]; if (j === j0) continue;
    const oj = j * 8, [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
    if (njx * n0x + njy * n0y + njz * n0z < 0.55) continue;
    const w = 1 / (knn.d2[m] * invD2 + 0.25);
    rx += w * njx; ry += w * njy; rz += w * njz;
  }
  const rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1; rx /= rl; ry /= rl; rz /= rl;
  const [t1x, t1y, t1z, t2x, t2y, t2z] = tangentFrame(rx, ry, rz);

  let cnt = 0, flatNor = true, flatCol = true;
  for (let m = 0; m < len && cnt < 18; m++) {
    const oj = knn.idx[m] * 8, [njx, njy, njz] = octDecI16(outRecs[oj + 3], outRecs[oj + 4]);
    if (njx * rx + njy * ry + njz * rz < 0.45) continue;
    const dx = (outRecs[oj] - x) / dScale, dy = (outRecs[oj + 1] - y) / dScale, dz = (outRecs[oj + 2] - z) / dScale;
    const dist2 = dx * dx + dy * dy + dz * dz;
    _pU[cnt] = dx * t1x + dy * t1y + dz * t1z;
    _pV[cnt] = dx * t2x + dy * t2y + dz * t2z;
    _pH[cnt] = dx * rx + dy * ry + dz * rz;
    _pW[cnt] = 1 / (dist2 * dist2 + 0.03);
    _pNx[cnt] = njx; _pNy[cnt] = njy; _pNz[cnt] = njz;
    _pR[cnt] = outRecs[oj + 5]; _pG[cnt] = outRecs[oj + 6]; _pB[cnt] = outRecs[oj + 7];
    if (outRecs[oj + 3] !== baseNu || outRecs[oj + 4] !== baseNv) flatNor = false;
    if (outRecs[oj + 5] !== baseR || outRecs[oj + 6] !== baseG || outRecs[oj + 7] !== baseB) flatCol = false;
    cnt++;
  }
  if (cnt > 0 && flatNor && flatCol) return [baseNu, baseNv, baseR, baseG, baseB, d0];

  let pnx = rx, pny = ry, pnz = rz, pr = baseR, pg = baseG, pb = baseB;
  const clamp = (v, lim) => v < -lim ? -lim : (v > lim ? lim : v);
  const dim = fastMode ? (cnt >= 7 ? 6 : 0) : (cnt >= 14 ? 11 : (cnt >= 12 ? 10 : (cnt >= 7 ? 6 : 0)));
  if (dim > 0) {
    const M = _M12, B = _B12, phi = _phi12;
    M.fill(0, 0, dim * dim); B.fill(0, 0, dim * 6);
    for (let i = 0; i < cnt; i++) {
      const u = _pU[i], v = _pV[i], h = _pH[i], w = _pW[i];
      phi[0] = 1; phi[1] = u; phi[2] = v; phi[3] = u * u; phi[4] = u * v; phi[5] = v * v;
      if (dim >= 10) {
        const u2 = u * u, v2 = v * v;
        phi[6] = u2 * u; phi[7] = u2 * v; phi[8] = u * v2; phi[9] = v2 * v;
        if (dim === 11) phi[10] = h;
      }
      const dnx = _pNx[i] - rx, dny = _pNy[i] - ry, dnz = _pNz[i] - rz;
      const dr = _pR[i] - baseR, dg = _pG[i] - baseG, db = _pB[i] - baseB;
      for (let r = 0; r < dim; r++) {
        const wr = w * phi[r], rd = r * dim, r6 = r * 6;
        for (let c = r; c < dim; c++) M[rd + c] += wr * phi[c];
        B[r6] += wr * dnx; B[r6 + 1] += wr * dny; B[r6 + 2] += wr * dnz;
        B[r6 + 3] += wr * dr; B[r6 + 4] += wr * dg; B[r6 + 5] += wr * db;
      }
    }
    const tr = M[dim + 1] + M[2 * dim + 2] + 1;
    for (let d = 1; d < dim; d++) M[d * dim + d] += (d < 3 ? 1e-6 : (d < 6 ? 1e-5 : 5e-5)) * tr;
    if (solveSpdInPlace(M, B, _sol12, dim, 6)) {
      if (!flatNor) { pnx += clamp(_sol12[0], 0.7); pny += clamp(_sol12[1], 0.7); pnz += clamp(_sol12[2], 0.7); }
      if (!flatCol) {
        pr = Math.max(0, Math.min(255, Math.round(baseR + clamp(_sol12[3], 80))));
        pg = Math.max(0, Math.min(255, Math.round(baseG + clamp(_sol12[4], 80))));
        pb = Math.max(0, Math.min(255, Math.round(baseB + clamp(_sol12[5], 80))));
      }
    }
  } else if (cnt >= 3) {
    let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    const r0 = [0, 0, 0, 0, 0, 0], r1 = [0, 0, 0, 0, 0, 0], r2 = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < cnt; i++) {
      const u = _pU[i], v = _pV[i], w = _pW[i];
      s00 += w; s01 += w * u; s02 += w * v; s11 += w * u * u; s12 += w * u * v; s22 += w * v * v;
      const da = [_pNx[i] - rx, _pNy[i] - ry, _pNz[i] - rz, _pR[i] - baseR, _pG[i] - baseG, _pB[i] - baseB];
      for (let k = 0; k < 6; k++) { r0[k] += w * da[k]; r1[k] += w * u * da[k]; r2[k] += w * v * da[k]; }
    }
    const reg = 1e-3 * (s11 + s22 + 1), a11 = s11 + reg, a22 = s22 + reg;
    const c0 = a11 * a22 - s12 * s12, c1 = s02 * s12 - s01 * a22, c2 = s01 * s12 - s02 * a11;
    const det = s00 * c0 + s01 * c1 + s02 * c2;
    if (det > 1e-6) {
      const invD = 1 / det;
      const evalA0 = k => (c0 * r0[k] + c1 * r1[k] + c2 * r2[k]) * invD;
      if (!flatNor) { pnx += clamp(evalA0(0), 0.7); pny += clamp(evalA0(1), 0.7); pnz += clamp(evalA0(2), 0.7); }
      if (!flatCol) {
        pr = Math.max(0, Math.min(255, Math.round(baseR + clamp(evalA0(3), 80))));
        pg = Math.max(0, Math.min(255, Math.round(baseG + clamp(evalA0(4), 80))));
        pb = Math.max(0, Math.min(255, Math.round(baseB + clamp(evalA0(5), 80))));
      }
    }
  }
  if (flatNor) return [baseNu, baseNv, pr, pg, pb, d0];
  const nl = Math.sqrt(pnx * pnx + pny * pny + pnz * pnz) || 1;
  const [pnu, pnv] = octEncI16(pnx / nl, pny / nl, pnz / nl);
  return [pnu, pnv, pr, pg, pb, d0];
}

// `lv0Recs`: Int32Array(lv0Len * 8) of Level-0 base packets in thread order.
// `snapFn(ax, bAx, cAx, bValQ, cValQ, predAxQ, maxDeltaQ, parNormal)`:
//   returns `{ axQ, qnu, qnv, cr, cg, cb }` snapped to the exact surface along axis `ax` near `predAxQ`, or `null` if no hit.
// `target`: desired total packet count (stops cleanly once written === target).
export function encodePacketsSubdivCARC(lv0Recs, lv0Len, target, snapFn, { nLevels = 12, minSepMul = 0.72, posBits = 16, norBits = 16, fast = false } = {}) {
  const posShift = Math.max(0, Math.min(6, 16 - (posBits | 0)));
  const norShift = Math.max(0, Math.min(8, 16 - (norBits | 0)));
  const effPosBits = 16 - posShift, effNorBits = 16 - norShift;
  const pMax = 65535 >>> posShift, pHalf = posShift > 0 ? (1 << (posShift - 1)) : 0;
  const nMax = (1 << (effNorBits - 1)) - 1, nHalf = norShift > 0 ? (1 << (norShift - 1)) : 0;
  const qPos = v => { if (posShift === 0) return v; const q = (v + pHalf) >> posShift; return q < 0 ? 0 : (q > pMax ? pMax : q); };
  const dqPos = q => posShift === 0 ? q : Math.min(65535, q << posShift);
  const qNor = v => { if (norShift === 0) return v; const q = (v + nHalf) >> norShift; return q < -nMax ? -nMax : (q > nMax ? nMax : q); };
  const dqNor = q => { if (norShift === 0) return q; const v = q << norShift; return v < -32767 ? -32767 : (v > 32767 ? 32767 : v); };

  const minSepQ = Math.max(100, Math.min(2000, Math.round(minSepMul * 1000)));
  const effMinSepMul = minSepQ / 1000;
  const d0 = [];
  for (let k = 1; k < lv0Len; k++) {
    const i0 = (k - 1) * 8, i1 = k * 8;
    d0.push(Math.hypot(lv0Recs[i1] - lv0Recs[i0], lv0Recs[i1 + 1] - lv0Recs[i0 + 1], lv0Recs[i1 + 2] - lv0Recs[i0 + 2]));
  }
  d0.sort((a, b) => a - b);
  const step0 = Math.max(64, Math.min(65535, Math.round(d0[d0.length >> 1] || 2048)));
  const lvSteps = new Uint16Array(nLevels);
  lvSteps[0] = step0;
  for (let li = 1; li < nLevels; li++) {
    lvSteps[li] = Math.max(16, Math.min(65535, Math.round(step0 / Math.pow(Math.SQRT2, li))));
  }

  // Context layout (disjoint banks, warm-started across levels):
  // 0..2: lv0 pos (3*S); 3..4: lv0 nor (2*S); 5..7: lv0 col (3*S)
  // 8 .. 8 + N_LV_CTX*6 - 1: per-level [sag, nor0, nor1, col0, col1, col2] (11 * 6 = 66*S -> ends at 74*S)
  // 74*S .. 77*S: per-level occ contexts (11 * 16 = 176)
  const S = 64, N_LV_CTX = 11;
  const enc = new RangeEncoder14(78 * S, 5);
  const out = new Int32Array(target * 8);
  const h = new FastCausalHash(step0 * 2.5, target);
  const levelEnds = [];
  const bitCounts = { occ: 0, sag: 0, nor: 0, col: 0, lv0: 0 };
  const curBits = () => enc.bw.len * 8 + enc.bw.bits + enc.pending;
  const prefixBytes = [];
  let written = 0, p0 = qPos(32768), p1 = qPos(32768), p2 = qPos(32768), prevIdx = -1;

  // Level 0: base thread walk + 360° 3D-Cubic MLS
  const bLv0 = curBits();
  for (let k = 0; k < lv0Len && written < target; k++) {
    const srcO = k * 8, idx = written, o = idx * 8;
    const xq = qPos(lv0Recs[srcO]), yq = qPos(lv0Recs[srcO + 1]), zq = qPos(lv0Recs[srcO + 2]);
    enc.signed(0 * S, wrapSub(xq, p0, effPosBits)); enc.signed(1 * S, wrapSub(yq, p1, effPosBits)); enc.signed(2 * S, wrapSub(zq, p2, effPosBits));
    const x = dqPos(xq), y = dqPos(yq), z = dqPos(zq);
    out[o] = x; out[o + 1] = y; out[o + 2] = z;
    let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0;
    if (prevIdx >= 0) {
      const pred = predictAttrsSubdiv(x, y, z, h.knn(x, y, z, out, 12, 2), out, prevIdx, false);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4];
    }
    const qnuQ = qNor(lv0Recs[srcO + 3]), qnvQ = qNor(lv0Recs[srcO + 4]);
    enc.signed(3 * S, wrapSub(qnuQ, qNor(pnu), effNorBits));
    enc.signed(4 * S, wrapSub(qnvQ, qNor(pnv), effNorBits));
    enc.signed(5 * S, wrapSub(lv0Recs[srcO + 5], pr, 8));
    enc.signed(6 * S, wrapSub(lv0Recs[srcO + 6], pg, 8));
    enc.signed(7 * S, wrapSub(lv0Recs[srcO + 7], pb, 8));
    out[o + 3] = dqNor(qnuQ); out[o + 4] = dqNor(qnvQ);
    out[o + 5] = lv0Recs[srcO + 5]; out[o + 6] = lv0Recs[srcO + 6]; out[o + 7] = lv0Recs[srcO + 7];
    h.insert(idx, x, y, z);
    p0 = xq; p1 = yq; p2 = zq; prevIdx = idx; written++;
  }
  bitCounts.lv0 = curBits() - bLv0;
  levelEnds.push(written);
  prefixBytes.push({ level: 0, pts: written, bytes: enc.bw.len });

  // Levels 1..nLevels-1: Canonical Tangent-Frame Quincunx Subdivision
  let usedLevels = 1;
  let sGg = 64, sRg = 0, sBg = 0;
  for (let li = 1; li < nLevels && written < target; li++) {
    const parentCount = written, step = lvSteps[li];
    const minSep = step * effMinSepMul, minSep2 = minSep * minSep, deadSep2 = (minSep * 0.65) ** 2;
    h.rebuild(out, parentCount, Math.max(24, Math.round(step * (fast ? 1.55 : 2.1))));
    const dirs = (li & 1) ? _DIRS_45 : _DIRS_0;
    const ctxLv = Math.min(li - 1, N_LV_CTX - 1);
    const lvBase = (8 + ctxLv * 6) * S;
    const occLvOff = 74 * S + ctxLv * 16;
    if (li >= 2 && ctxLv > 0 && li - 1 < N_LV_CTX) {
      enc.copyCtx(lvBase, (8 + (ctxLv - 1) * 6) * S, 6 * S);
      enc.copyCtx(occLvOff, 74 * S + (ctxLv - 1) * 16, 16);
    }

    for (let c = 0; c < parentCount && written < target; c++) {
      const co = c * 8, cx = out[co], cy = out[co + 1], cz = out[co + 2];
      const parNu = out[co + 3], parNv = out[co + 4];
      const [nx, ny, nz] = octDecI16(parNu, parNv);
      const [t1x, t1y, t1z, t2x, t2y, t2z] = tangentFrame(nx, ny, nz);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
      const nArr = [nx, ny, nz], parP = [cx, cy, cz];
      const curv = (fast && li >= 3) ? null : fitCurvatureFast(c, h.knn(cx, cy, cz, out, 8, 1), out);

      const calcPredDa = (dbVal, dcVal) => {
        const daTan = -(nArr[bAx] * dbVal + nArr[cAx] * dcVal) / nArr[ax];
        if (!curv) return Math.round(daTan);
        const dt = [0, 0, 0]; dt[bAx] = dbVal; dt[cAx] = dcVal; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v > (step * 4) ** 2) return Math.round(daTan);
        const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
        return Math.round(daTan + Math.max(-step * 2, Math.min(step * 2, sag / nArr[ax])));
      };

      for (let s = 0; s < 4 && written < target; s++) {
        const du = step * dirs[s][0], dv = step * dirs[s][1];
        const sag0 = curv ? Math.max(-step * 1.5, Math.min(step * 1.5, -0.5 * (curv.k11 * du * du + 2 * curv.k12 * du * dv + curv.k22 * dv * dv))) : 0;
        const qPred = [
          cx + du * t1x + dv * t2x + sag0 * nx,
          cy + du * t1y + dv * t2y + sag0 * ny,
          cz + du * t1z + dv * t2z + sag0 * nz,
        ];
        const bVal = Math.max(0, Math.min(65535, Math.round(qPred[bAx])));
        const cVal = Math.max(0, Math.min(65535, Math.round(qPred[cAx])));
        const db = wrapSub(bVal, parP[bAx], 16), dc = wrapSub(cVal, parP[cAx], 16);
        const predAx0 = Math.max(0, Math.min(65535, parP[ax] + calcPredDa(db, dc)));
        const cand = [0, 0, 0]; cand[bAx] = bVal; cand[cAx] = cVal; cand[ax] = predAx0;
        const dNear2 = h.nearestD2(cand[0], cand[1], cand[2], out, 1);
        // Zero-bit impossible-slot skipping (deterministic on both encoder and decoder!)
        if (dNear2 < deadSep2) continue;

        const dNear = Math.sqrt(dNear2);
        const distBkt = dNear < step * 0.72 ? 0 : (dNear < step * 0.92 ? 1 : (dNear < step * 1.15 ? 2 : 3));
        const occCtx = occLvOff + distBkt * 4 + s;

        let snapped = snapFn(ax, bAx, cAx, bVal, cVal, predAx0, step * 0.75, nArr);
        if (snapped) {
          const pTest = [0, 0, 0]; pTest[bAx] = bVal; pTest[cAx] = cVal; pTest[ax] = snapped.axQ;
          if (h.nearestD2(pTest[0], pTest[1], pTest[2], out, 1) < minSep2) snapped = null;
        }
        const bOcc = curBits();
        if (!snapped) {
          enc.bit(occCtx, 0);
          bitCounts.occ += curBits() - bOcc;
          continue;
        }
        enc.bit(occCtx, 1);
        bitCounts.occ += curBits() - bOcc;

        // Deferred Tangent-Frame Cubic Hermite + Parent-Anchored 3D-Cubic MLS sharing ONE kNN query!
        const nearK = h.knn(cand[0], cand[1], cand[2], out, fast ? 10 : 18, 1);
        const predAx = predictHeightTangentHermite(ax, bAx, cAx, bVal, cVal, predAx0, parNu, parNv, nArr, nearK, out, step, fast);

        const bSag = curBits();
        const axQQ = qPos(snapped.axQ), predAxQ = qPos(predAx);
        enc.signed(lvBase, wrapSub(axQQ, predAxQ, effPosBits));
        bitCounts.sag += curBits() - bSag;

        const curP = [0, 0, 0]; curP[bAx] = bVal; curP[cAx] = cVal; curP[ax] = dqPos(axQQ);
        const idx = written, o = idx * 8;
        out[o] = curP[0]; out[o + 1] = curP[1]; out[o + 2] = curP[2];

        const pred = predictAttrsSubdiv(curP[0], curP[1], curP[2], nearK, out, c, true, fast);
        const qnuQ = qNor(snapped.qnu), qnvQ = qNor(snapped.qnv);
        const bNor = curBits();
        enc.signed(lvBase + 1 * S, wrapSub(qnuQ, qNor(pred[0]), effNorBits));
        enc.signed(lvBase + 2 * S, wrapSub(qnvQ, qNor(pred[1]), effNorBits));
        bitCounts.nor += curBits() - bNor;
        const bCol = curBits();
        const aRg = Math.max(-16, Math.min(16, (sRg * 16 / sGg) | 0));
        const aBg = Math.max(-16, Math.min(16, (sBg * 16 / sGg) | 0));
        const dg = wrapSub(snapped.cg, pred[3], 8);
        enc.signed(lvBase + 4 * S, dg);
        const prAdj = Math.max(0, Math.min(255, pred[2] + ((aRg * dg + 8) >> 4)));
        const pbAdj = Math.max(0, Math.min(255, pred[4] + ((aBg * dg + 8) >> 4)));
        enc.signed(lvBase + 3 * S, wrapSub(snapped.cr, prAdj, 8));
        enc.signed(lvBase + 5 * S, wrapSub(snapped.cb, pbAdj, 8));
        bitCounts.col += curBits() - bCol;
        if (dg !== 0) {
          const drRaw = wrapSub(snapped.cr, pred[2], 8), dbRaw = wrapSub(snapped.cb, pred[4], 8);
          sGg += dg * dg; sRg += drRaw * dg; sBg += dbRaw * dg;
          while (sGg > 4096) { sGg >>= 1; sRg >>= 1; sBg >>= 1; }
        }

        out[o + 3] = dqNor(qnuQ); out[o + 4] = dqNor(qnvQ);
        out[o + 5] = snapped.cr; out[o + 6] = snapped.cg; out[o + 7] = snapped.cb;
        h.insert(idx, curP[0], curP[1], curP[2]);
        written++;
      }
    }
    usedLevels++;
    levelEnds.push(written);
    prefixBytes.push({ level: li, pts: written, bytes: enc.bw.len });
  }

  const body = enc.finish();
  const hdrLen = 10 + usedLevels * 2;
  const bytes = new Uint8Array(hdrLen + body.length);
  const dv = new DataView(bytes.buffer);
  dv.setUint16(0, (usedLevels & 31) | ((posShift & 15) << 5) | ((norShift & 15) << 9) | 0x2000 | (fast ? 0x4000 : 0), true); dv.setUint16(2, Math.min(lv0Len, written), true);
  dv.setUint32(4, written, true); dv.setUint16(8, minSepQ, true);
  for (let li = 0; li < usedLevels; li++) dv.setUint16(10 + li * 2, lvSteps[li], true);
  bytes.set(body, hdrLen);
  const invW = 1 / (8 * Math.max(written, 1));
  return {
    bytes, recs: out.slice(0, written * 8), n: written, levelEnds, prefixBytes,
    fields: {
      lv0: +(bitCounts.lv0 * invW).toFixed(2),
      occ: +(bitCounts.occ * invW).toFixed(2),
      sag: +(bitCounts.sag * invW).toFixed(2),
      nor: +(bitCounts.nor * invW).toFixed(2),
      col: +(bitCounts.col * invW).toFixed(2),
    }
  };
}

export function decodePacketsSubdivCARC(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hdr0 = dv.getUint16(0, true);
  const nLv = hdr0 & 31, posShift = (hdr0 >>> 5) & 15, norShift = (hdr0 >>> 9) & 15, chromaAdapt = (hdr0 & 0x2000) !== 0, fastMode = (hdr0 & 0x4000) !== 0;
  const effPosBits = 16 - posShift, effNorBits = 16 - norShift;
  const pMax = 65535 >>> posShift, pHalf = posShift > 0 ? (1 << (posShift - 1)) : 0;
  const nMax = (1 << (effNorBits - 1)) - 1, nHalf = norShift > 0 ? (1 << (norShift - 1)) : 0;
  const qPos = v => { if (posShift === 0) return v; const q = (v + pHalf) >> posShift; return q < 0 ? 0 : (q > pMax ? pMax : q); };
  const dqPos = q => posShift === 0 ? q : Math.min(65535, q << posShift);
  const qNor = v => { if (norShift === 0) return v; const q = (v + nHalf) >> norShift; return q < -nMax ? -nMax : (q > nMax ? nMax : q); };
  const dqNor = q => { if (norShift === 0) return q; const v = q << norShift; return v < -32767 ? -32767 : (v > 32767 ? 32767 : v); };
  const lv0Len = dv.getUint16(2, true), nTotal = dv.getUint32(4, true);
  const effMinSepMul = dv.getUint16(8, true) / 1000;
  const lvSteps = new Uint16Array(nLv);
  for (let li = 0; li < nLv; li++) lvSteps[li] = dv.getUint16(10 + li * 2, true);
  const hdrLen = 10 + nLv * 2;
  const S = 64, N_LV_CTX = 11;
  const dec = new RangeDecoder14(bytes, hdrLen, 78 * S, 5);
  const out = new Int32Array(nTotal * 8), levelEnds = [];
  const h = new FastCausalHash(lvSteps[0] * 2.5, nTotal);
  let written = 0, p0 = qPos(32768), p1 = qPos(32768), p2 = qPos(32768), prevIdx = -1;

  for (let k = 0; k < lv0Len && written < nTotal; k++) {
    const idx = written, o = idx * 8;
    const xq = wrapAdd(p0, dec.signed(0 * S), effPosBits, false);
    const yq = wrapAdd(p1, dec.signed(1 * S), effPosBits, false);
    const zq = wrapAdd(p2, dec.signed(2 * S), effPosBits, false);
    const x = dqPos(xq), y = dqPos(yq), z = dqPos(zq);
    out[o] = x; out[o + 1] = y; out[o + 2] = z;
    let pnu = 0, pnv = 0, pr = 0, pg = 0, pb = 0;
    if (prevIdx >= 0) {
      const pred = predictAttrsSubdiv(x, y, z, h.knn(x, y, z, out, 12, 2), out, prevIdx, false);
      pnu = pred[0]; pnv = pred[1]; pr = pred[2]; pg = pred[3]; pb = pred[4];
    }
    out[o + 3] = dqNor(wrapAdd(qNor(pnu), dec.signed(3 * S), effNorBits, true));
    out[o + 4] = dqNor(wrapAdd(qNor(pnv), dec.signed(4 * S), effNorBits, true));
    out[o + 5] = wrapAdd(pr, dec.signed(5 * S), 8, 0);
    out[o + 6] = wrapAdd(pg, dec.signed(6 * S), 8, 0);
    out[o + 7] = wrapAdd(pb, dec.signed(7 * S), 8, 0);
    h.insert(idx, x, y, z);
    p0 = xq; p1 = yq; p2 = zq; prevIdx = idx; written++;
  }
  levelEnds.push(written);
  let sGg = 64, sRg = 0, sBg = 0;

  for (let li = 1; li < nLv && written < nTotal; li++) {
    const parentCount = written, step = lvSteps[li];
    const deadSep2 = (step * effMinSepMul * 0.65) ** 2;
    h.rebuild(out, parentCount, Math.max(24, Math.round(step * (fastMode ? 1.55 : 2.1))));
    const dirs = (li & 1) ? _DIRS_45 : _DIRS_0;
    const ctxLv = Math.min(li - 1, N_LV_CTX - 1);
    const lvBase = (8 + ctxLv * 6) * S;
    const occLvOff = 74 * S + ctxLv * 16;
    if (li >= 2 && ctxLv > 0 && li - 1 < N_LV_CTX) {
      dec.copyCtx(lvBase, (8 + (ctxLv - 1) * 6) * S, 6 * S);
      dec.copyCtx(occLvOff, 74 * S + (ctxLv - 1) * 16, 16);
    }

    for (let c = 0; c < parentCount && written < nTotal; c++) {
      const co = c * 8, cx = out[co], cy = out[co + 1], cz = out[co + 2];
      const parNu = out[co + 3], parNv = out[co + 4];
      const [nx, ny, nz] = octDecI16(parNu, parNv);
      const [t1x, t1y, t1z, t2x, t2y, t2z] = tangentFrame(nx, ny, nz);
      const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
      const nArr = [nx, ny, nz], parP = [cx, cy, cz];
      const curv = (fastMode && li >= 3) ? null : fitCurvatureFast(c, h.knn(cx, cy, cz, out, 8, 1), out);

      const calcPredDa = (dbVal, dcVal) => {
        const daTan = -(nArr[bAx] * dbVal + nArr[cAx] * dcVal) / nArr[ax];
        if (!curv) return Math.round(daTan);
        const dt = [0, 0, 0]; dt[bAx] = dbVal; dt[cAx] = dcVal; dt[ax] = daTan;
        const u = dt[0] * curv.t1[0] + dt[1] * curv.t1[1] + dt[2] * curv.t1[2];
        const v = dt[0] * curv.t2[0] + dt[1] * curv.t2[1] + dt[2] * curv.t2[2];
        if (u * u + v * v > (step * 4) ** 2) return Math.round(daTan);
        const sag = -0.5 * (curv.k11 * u * u + 2 * curv.k12 * u * v + curv.k22 * v * v);
        return Math.round(daTan + Math.max(-step * 2, Math.min(step * 2, sag / nArr[ax])));
      };

      for (let s = 0; s < 4 && written < nTotal; s++) {
        const du = step * dirs[s][0], dv = step * dirs[s][1];
        const sag0 = curv ? Math.max(-step * 1.5, Math.min(step * 1.5, -0.5 * (curv.k11 * du * du + 2 * curv.k12 * du * dv + curv.k22 * dv * dv))) : 0;
        const qPred = [
          cx + du * t1x + dv * t2x + sag0 * nx,
          cy + du * t1y + dv * t2y + sag0 * ny,
          cz + du * t1z + dv * t2z + sag0 * nz,
        ];
        const bVal = Math.max(0, Math.min(65535, Math.round(qPred[bAx])));
        const cVal = Math.max(0, Math.min(65535, Math.round(qPred[cAx])));
        const db = wrapSub(bVal, parP[bAx], 16), dc = wrapSub(cVal, parP[cAx], 16);
        const predAx0 = Math.max(0, Math.min(65535, parP[ax] + calcPredDa(db, dc)));
        const cand = [0, 0, 0]; cand[bAx] = bVal; cand[cAx] = cVal; cand[ax] = predAx0;
        const dNear2 = h.nearestD2(cand[0], cand[1], cand[2], out, 1);
        if (dNear2 < deadSep2) continue;

        const dNear = Math.sqrt(dNear2);
        const distBkt = dNear < step * 0.72 ? 0 : (dNear < step * 0.92 ? 1 : (dNear < step * 1.15 ? 2 : 3));
        const occCtx = occLvOff + distBkt * 4 + s;
        if (dec.bit(occCtx) === 0) continue;

        const nearK = h.knn(cand[0], cand[1], cand[2], out, fastMode ? 10 : 18, 1);
        const predAx = predictHeightTangentHermite(ax, bAx, cAx, bVal, cVal, predAx0, parNu, parNv, nArr, nearK, out, step, fastMode);
        const axQ = dqPos(wrapAdd(qPos(predAx), dec.signed(lvBase), effPosBits, false));
        const curP = [0, 0, 0]; curP[bAx] = bVal; curP[cAx] = cVal; curP[ax] = axQ;
        const idx = written, o = idx * 8;
        out[o] = curP[0]; out[o + 1] = curP[1]; out[o + 2] = curP[2];

        const pred = predictAttrsSubdiv(curP[0], curP[1], curP[2], nearK, out, c, true, fastMode);
        out[o + 3] = dqNor(wrapAdd(qNor(pred[0]), dec.signed(lvBase + 1 * S), effNorBits, true));
        out[o + 4] = dqNor(wrapAdd(qNor(pred[1]), dec.signed(lvBase + 2 * S), effNorBits, true));
        if (chromaAdapt) {
          const aRg = Math.max(-16, Math.min(16, (sRg * 16 / sGg) | 0));
          const aBg = Math.max(-16, Math.min(16, (sBg * 16 / sGg) | 0));
          const dg = dec.signed(lvBase + 4 * S);
          const cg = wrapAdd(pred[3], dg, 8, 0);
          const prAdj = Math.max(0, Math.min(255, pred[2] + ((aRg * dg + 8) >> 4)));
          const pbAdj = Math.max(0, Math.min(255, pred[4] + ((aBg * dg + 8) >> 4)));
          const cr = wrapAdd(prAdj, dec.signed(lvBase + 3 * S), 8, 0);
          const cb = wrapAdd(pbAdj, dec.signed(lvBase + 5 * S), 8, 0);
          out[o + 5] = cr; out[o + 6] = cg; out[o + 7] = cb;
          if (dg !== 0) {
            const drRaw = wrapSub(cr, pred[2], 8), dbRaw = wrapSub(cb, pred[4], 8);
            sGg += dg * dg; sRg += drRaw * dg; sBg += dbRaw * dg;
            while (sGg > 4096) { sGg >>= 1; sRg >>= 1; sBg >>= 1; }
          }
        } else {
          out[o + 5] = wrapAdd(pred[2], dec.signed(lvBase + 3 * S), 8, 0);
          out[o + 6] = wrapAdd(pred[3], dec.signed(lvBase + 4 * S), 8, 0);
          out[o + 7] = wrapAdd(pred[4], dec.signed(lvBase + 5 * S), 8, 0);
        }
        h.insert(idx, curP[0], curP[1], curP[2]);
        written++;
      }
    }
    levelEnds.push(written);
  }
  return { recs: out, n: nTotal, levelEnds };
}

// ============================================================ Optional Rust WebAssembly Accelerator (thread/rsi5_wasm.wasm)
// 100% bit-exact compatible with encodePacketsSubdivCARC / decodePacketsSubdivCARC; works in both Node.js and browsers.
let _wasmInst = null, _wasmInitPromise = null, _activeSnapFn = null;
const _parN3 = [0, 0, 0];

export function isSubdivWasmReady() { return !!_wasmInst; }

export async function initSubdivWasm(wasmUrl) {
  if (_wasmInst) return true;
  if (_wasmInitPromise) return _wasmInitPromise;
  _wasmInitPromise = (async () => {
    try {
      const url = wasmUrl || new URL('./rsi5_wasm.wasm', import.meta.url);
      let raw;
      if (typeof process !== 'undefined' && process.versions?.node && (url instanceof URL ? url.protocol === 'file:' : !/^https?:/i.test(String(url)))) {
        const fs = await import('node:fs');
        raw = fs.readFileSync(url);
      } else {
        const resp = await fetch(url);
        if (!resp.ok) return false;
        raw = new Uint8Array(await resp.arrayBuffer());
      }
      const imports = {
        env: {
          js_snap(ax, bAx, cAx, bVal, cVal, predAx, maxDelta, nx, ny, nz, out6Ptr) {
            if (!_activeSnapFn) return 0;
            _parN3[0] = nx; _parN3[1] = ny; _parN3[2] = nz;
            const hit = _activeSnapFn(ax, bAx, cAx, bVal, cVal, predAx, maxDelta, _parN3);
            if (!hit) return 0;
            const i32 = new Int32Array(_wasmInst.exports.memory.buffer, out6Ptr, 6);
            i32[0] = hit.axQ; i32[1] = hit.qnu; i32[2] = hit.qnv;
            i32[3] = hit.cr; i32[4] = hit.cg; i32[5] = hit.cb;
            return 1;
          }
        }
      };
      const { instance } = await WebAssembly.instantiate(raw, imports);
      _wasmInst = instance;
      return true;
    } catch (e) {
      _wasmInitPromise = null;
      return false;
    }
  })();
  return _wasmInitPromise;
}

export function decodePacketsSubdivWasm(bytes) {
  if (!_wasmInst) return decodePacketsSubdivCARC(bytes);
  const ex = _wasmInst.exports;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const nLv = dv.getUint16(0, true) & 31, nTotal = dv.getUint32(4, true);
  const mark = ex.wasm_mark();
  try {
    const inPtr = ex.wasm_alloc(bytes.byteLength);
    const outPtr = ex.wasm_alloc(nTotal * 8 * 4);
    const lvPtr = ex.wasm_alloc(nLv * 4);
    new Uint8Array(ex.memory.buffer, inPtr, bytes.byteLength).set(bytes);
    ex.decode_rsi5(inPtr, bytes.byteLength, outPtr, lvPtr);
    const recs = new Int32Array(nTotal * 8);
    recs.set(new Int32Array(ex.memory.buffer, outPtr, nTotal * 8));
    const levelEnds = Array.from(new Int32Array(ex.memory.buffer, lvPtr, nLv));
    return { recs, n: nTotal, levelEnds };
  } finally {
    ex.wasm_reset(mark);
  }
}

export function encodePacketsSubdivWasm(lv0Recs, lv0Len, target, snapFn, { nLevels = 12, minSepMul = 0.72, posBits = 16, norBits = 16, fast = false } = {}) {
  if (!_wasmInst) return encodePacketsSubdivCARC(lv0Recs, lv0Len, target, snapFn, { nLevels, minSepMul, posBits, norBits, fast });
  const ex = _wasmInst.exports;
  const minSepQ = Math.max(100, Math.min(2000, Math.round(minSepMul * 1000)));
  const posShift = Math.max(0, Math.min(6, 16 - (posBits | 0)));
  const norShift = Math.max(0, Math.min(8, 16 - (norBits | 0)));
  const nLvPacked = (nLevels & 31) | ((posShift & 15) << 5) | ((norShift & 15) << 9) | (fast ? 0x4000 : 0);
  const d0 = [];
  for (let k = 1; k < lv0Len; k++) {
    const i0 = (k - 1) * 8, i1 = k * 8;
    d0.push(Math.hypot(lv0Recs[i1] - lv0Recs[i0], lv0Recs[i1 + 1] - lv0Recs[i0 + 1], lv0Recs[i1 + 2] - lv0Recs[i0 + 2]));
  }
  d0.sort((a, b) => a - b);
  const step0 = Math.max(64, Math.min(65535, Math.round(d0[d0.length >> 1] || 2048)));
  const outCap = Math.max(65536, target * 16);
  const mark = ex.wasm_mark();
  _activeSnapFn = snapFn;
  try {
    const lv0Ptr = ex.wasm_alloc(lv0Len * 8 * 4);
    const outBytesPtr = ex.wasm_alloc(outCap);
    const outRecsPtr = ex.wasm_alloc(target * 8 * 4);
    const outLvPtr = ex.wasm_alloc(nLevels * 4);
    const outMetaPtr = ex.wasm_alloc(7 * 4);
    new Int32Array(ex.memory.buffer, lv0Ptr, lv0Len * 8).set(lv0Recs.subarray(0, lv0Len * 8));
    const byteLen = ex.encode_rsi5(lv0Ptr, lv0Len, target, nLvPacked, minSepQ, step0, outBytesPtr, outCap, outRecsPtr, outLvPtr, outMetaPtr);
    const meta = new Uint32Array(ex.memory.buffer, outMetaPtr, 7);
    const written = meta[0], usedLevels = meta[1];
    const bytes = new Uint8Array(byteLen);
    bytes.set(new Uint8Array(ex.memory.buffer, outBytesPtr, byteLen));
    const recs = new Int32Array(written * 8);
    recs.set(new Int32Array(ex.memory.buffer, outRecsPtr, written * 8));
    const levelEnds = Array.from(new Int32Array(ex.memory.buffer, outLvPtr, usedLevels));
    const invW = 1 / (8 * Math.max(written, 1));
    return {
      bytes, recs, n: written, levelEnds,
      fields: {
        lv0: +(meta[2] * invW).toFixed(2),
        occ: +(meta[3] * invW).toFixed(2),
        sag: +(meta[4] * invW).toFixed(2),
        nor: +(meta[5] * invW).toFixed(2),
        col: +(meta[6] * invW).toFixed(2),
      }
    };
  } finally {
    _activeSnapFn = null;
    ex.wasm_reset(mark);
  }
}
