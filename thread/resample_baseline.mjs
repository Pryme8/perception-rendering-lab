// Re-sampling baselines for RSI5 (orchestrator). These are our own minimal coders in the style of published
// work, not the published codecs themselves:
//   ico  : one scalar (radius) per vertex of a subdivided icosahedron, butterfly-predicted level by level.
//          Style of normal meshes (Guskov et al. 2000) / progressive geometry compression. Only for surfaces
//          that are a radial function over the sphere.
//   grid : one scalar (height) per cell of a regular grid, MED-predicted in raster order.
//          Style of height-field coders (Ochotta and Saupe 2004). Not progressive.
// Both send no lateral coordinates and no connectivity: the decoder rebuilds them from a few header numbers.
// Normals are predicted either from the decoded geometry or from decoded neighbours (the smaller is kept);
// colours are predicted from decoded neighbours. Entropy coding is one adaptive binary range coder.
// encode*() returns { bytes, n, P, N, C }, decode() returns the same P, N, C from the bytes alone.

// ---- adaptive binary range coder (LZMA style)
class Enc {
  constructor() { this.low = 0; this.range = 0xFFFFFFFF; this.cache = 0; this.cacheSize = 1; this.out = []; }
  shiftLow() {
    if (this.low < 0xFF000000 || this.low > 0xFFFFFFFF) {
      const c = this.low > 0xFFFFFFFF ? 1 : 0; let t = this.cache;
      do { this.out.push((t + c) & 255); t = 0xFF; } while (--this.cacheSize !== 0);
      this.cache = Math.floor(this.low / 16777216) & 255;
    }
    this.cacheSize++; this.low = (this.low % 16777216) * 256;
  }
  bit(p, i, b) {
    const bound = (this.range >>> 11) * p[i];
    if (!b) { this.range = bound; p[i] += (2048 - p[i]) >> 5; } else { this.low += bound; this.range -= bound; p[i] -= p[i] >> 5; }
    while (this.range < 16777216) { this.range = (this.range * 256) >>> 0; this.shiftLow(); }
    return b;
  }
  finish() { for (let i = 0; i < 5; i++) this.shiftLow(); return Uint8Array.from(this.out); }
}
class Dec {
  constructor(buf, at) { this.b = buf; this.at = at + 1; this.range = 0xFFFFFFFF; this.code = 0; for (let i = 0; i < 4; i++) this.code = ((this.code * 256) + (this.b[this.at++] ?? 0)) >>> 0; }
  bit(p, i) {
    const bound = (this.range >>> 11) * p[i]; let b;
    if (this.code < bound) { this.range = bound; p[i] += (2048 - p[i]) >> 5; b = 0; } else { this.code -= bound; this.range -= bound; p[i] -= p[i] >> 5; b = 1; }
    while (this.range < 16777216) { this.range = (this.range * 256) >>> 0; this.code = ((this.code * 256) + (this.b[this.at++] ?? 0)) >>> 0; }
    return b;
  }
}
// signed integer: zero flag, sign, unary exponent, mantissa; every bit adaptive, context sets named by key
function makeIO(buf, at) {
  const enc = !buf, rc = enc ? new Enc() : new Dec(buf, at), sets = new Map(), last = new Map();
  const set = k => { let s = sets.get(k); if (!s) { s = new Uint16Array(26 + 24 * 24).fill(1024); sets.set(k, s); } return s; };
  return {
    enc,
    int(chan, v) {                                            // chan: context name; conditioned on the size of the previous residual
      const pv = last.get(chan) ?? 0, p = set(chan + '/' + Math.min(4, 32 - Math.clz32(pv)));
      let r = 0;
      if (rc.bit(p, 0, v !== 0 ? 1 : 0)) {
        const neg = rc.bit(p, 1, v < 0 ? 1 : 0); let m = enc ? Math.abs(v) : 0, e = 0;
        if (enc) { e = 31 - Math.clz32(m); for (let k = 0; k < e; k++) rc.bit(p, 2 + k, 1); if (e < 23) rc.bit(p, 2 + e, 0); }
        else while (e < 23 && rc.bit(p, 2 + e)) e++;
        r = 1; for (let b = e - 1; b >= 0; b--) r = (r << 1) | rc.bit(p, 26 + e * 24 + b, (m >> b) & 1);
        if (neg) r = -r;
      }
      last.set(chan, Math.abs(r)); return r;
    },
    finish() { return rc.finish(); },
  };
}

// ---- octahedral normals at a given bit depth
function octEnc(nx, ny, nz, shift) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1; let u = nx / s, v = ny / s;
  if (nz < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [Math.round(Math.max(-1, Math.min(1, u)) * 32767) >> shift, Math.round(Math.max(-1, Math.min(1, v)) * 32767) >> shift];
}
function octDec(qu, qv, shift) {
  const half = shift ? 1 << (shift - 1) : 0, cl = x => Math.max(-32767, Math.min(32767, x));
  const u = cl((qu << shift) + half) / 32767, v = cl((qv << shift) + half) / 32767, nz = 1 - Math.abs(u) - Math.abs(v);
  const nx = nz < 0 ? (1 - Math.abs(v)) * Math.sign(u || 1) : u, ny = nz < 0 ? (1 - Math.abs(u)) * Math.sign(v || 1) : v;
  const l = Math.hypot(nx, ny, nz) || 1; return [nx / l, ny / l, nz / l];
}
function vertexNormals(P, tris, n) {
  const N = new Float64Array(n * 3);
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const k of [a, b, c]) { N[k] += nx; N[k + 1] += ny; N[k + 2] += nz; }
  }
  return N;
}

// ---- subdivided icosahedron: directions, the two parents of every new vertex and its butterfly stencil.
// Same construction and vertex order as buildIcosphereMesh in subdiv_compress.mjs.
function icoTopology(subdiv) {
  const t = (1 + Math.sqrt(5)) / 2;
  const verts = [[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]].map(v => { const l = Math.hypot(...v); return [v[0]/l, v[1]/l, v[2]/l]; });
  let faces = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]];
  const sten = verts.map(() => null), level = verts.map(() => 0), key = (a, b) => a < b ? a * 1e7 + b : b * 1e7 + a;
  for (let s = 0; s < subdiv; s++) {
    const opp = new Map(), add = (a, b, c) => { const k = key(a, b); (opp.get(k) ?? opp.set(k, []).get(k)).push(c); };
    for (const [a, b, c] of faces) { add(a, b, c); add(b, c, a); add(c, a, b); }
    const other = (a, b, not) => (opp.get(key(a, b)) ?? []).find(x => x !== not) ?? -1;
    const cache = new Map(), mid = (a, b) => {
      const k = key(a, b); if (cache.has(k)) return cache.get(k);
      const va = verts[a], vb = verts[b]; let x = va[0] + vb[0], y = va[1] + vb[1], z = va[2] + vb[2]; const l = Math.hypot(x, y, z) || 1;
      const [c, d] = opp.get(k), idx = verts.length; verts.push([x / l, y / l, z / l]); level.push(s + 1);
      sten.push([a, b, c, d, other(a, c, b), other(c, b, a), other(b, d, a), other(d, a, b)]); cache.set(k, idx); return idx;
    };
    const nf = []; for (const [a, b, c] of faces) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    faces = nf;
  }
  return { n: verts.length, verts, sten, level, tris: Uint32Array.from(faces.flat()) };
}
const butterfly = (f, s) => s[4] < 0 || s[5] < 0 || s[6] < 0 || s[7] < 0 ? (f(s[0]) + f(s[1])) / 2 : (f(s[0]) + f(s[1])) / 2 + (f(s[2]) + f(s[3])) / 8 - (f(s[4]) + f(s[5]) + f(s[6]) + f(s[7])) / 16;

// One pass shared by encoder and decoder. T is the truth (encoder) or null (decoder).
function icoPass(io, top, step, norShift, norMode, T) {
  const n = top.n, R = new Int32Array(n), C = new Uint8Array(n * 3), P = new Float64Array(n * 3), NQ = new Int32Array(n * 2), N = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const s = top.sten[i], L = top.level[i], pr = s ? Math.round(butterfly(j => R[j], s)) : (i ? R[i - 1] : 0);
    R[i] = pr + io.int('r' + L, T ? T.R[i] - pr : 0);
    for (let k = 0; k < 3; k++) { const pc = s ? Math.max(0, Math.min(255, Math.round(butterfly(j => C[j*3+k], s)))) : (i ? C[(i-1)*3+k] : 128); C[i*3+k] = pc + io.int('c' + k + L, T ? T.C[i*3+k] - pc : 0); }
    const d = top.verts[i], r = R[i] * step; P[i*3] = d[0] * r; P[i*3+1] = d[1] * r; P[i*3+2] = d[2] * r;
  }
  const G = norMode ? vertexNormals(P, top.tris, n) : null;
  for (let i = 0; i < n; i++) {
    const s = top.sten[i], L = top.level[i]; let g;
    if (norMode) g = [G[i*3], G[i*3+1], G[i*3+2]];
    else if (s) g = [0, 1, 2].map(k => butterfly(j => N[j*3+k], s));
    else g = i ? [N[(i-1)*3], N[(i-1)*3+1], N[(i-1)*3+2]] : top.verts[0];
    const pq = octEnc(g[0], g[1], g[2], norShift);
    for (let k = 0; k < 2; k++) NQ[i*2+k] = pq[k] + io.int('n' + k + L, T ? T.NQ[i*2+k] - pq[k] : 0);
    N.set(octDec(NQ[i*2], NQ[i*2+1], norShift), i * 3);
  }
  return { n, P, N, C };
}

// m: { nV, pos, nor } with pos = direction * radius on a subdivided icosahedron; colU8: Uint8Array(nV*3)
export function encodeIco(m, colU8, { subdiv, posBits, norBits, span }) {
  const top = icoTopology(subdiv), n = top.n; if (n !== m.nV) throw new Error('ico: vertex count ' + m.nV + ' is not a subdivided icosahedron');
  const step = span / 2 ** posBits, norShift = 16 - norBits, T = { R: new Int32Array(n), C: colU8, NQ: new Int32Array(n * 2) };
  for (let i = 0; i < n; i++) {
    const x = m.pos[i*3], y = m.pos[i*3+1], z = m.pos[i*3+2], r = Math.hypot(x, y, z), d = top.verts[i];
    if (Math.abs(x / r - d[0]) + Math.abs(y / r - d[1]) + Math.abs(z / r - d[2]) > 1e-6) throw new Error('ico: vertex ' + i + ' is not radial over the icosahedron');
    T.R[i] = Math.round(r / step); const q = octEnc(m.nor[i*3], m.nor[i*3+1], m.nor[i*3+2], norShift); T.NQ[i*2] = q[0]; T.NQ[i*2+1] = q[1];
  }
  let best = null;
  for (const mode of [0, 1]) { const io = makeIO(null), rec = icoPass(io, top, step, norShift, mode, T), body = io.finish(); if (!best || body.length < best.body.length) best = { body, rec, mode }; }
  const bytes = new Uint8Array(9 + best.body.length), dv = new DataView(bytes.buffer);
  bytes[0] = 1; bytes[1] = subdiv; bytes[2] = posBits; bytes[3] = norBits; bytes[4] = best.mode; dv.setFloat32(5, span, true); bytes.set(best.body, 9);
  return { bytes, ...best.rec, normalMode: best.mode };
}

// ---- regular grid height field
const med = (a, b, c) => c >= Math.max(a, b) ? Math.min(a, b) : c <= Math.min(a, b) ? Math.max(a, b) : a + b - c;
function gridTris(GX, GY) { const t = new Uint32Array((GX - 1) * (GY - 1) * 6); let k = 0; for (let y = 0; y < GY - 1; y++) for (let x = 0; x < GX - 1; x++) { const a = y * GX + x; t[k++] = a; t[k++] = a + GX; t[k++] = a + GX + 1; t[k++] = a; t[k++] = a + GX + 1; t[k++] = a + 1; } return t; }
function gridPass(io, h, norShift, norMode, T) {
  const { GX, GY, x0, dx, z0, dz, y0, step } = h, n = GX * GY, H = new Int32Array(n), C = new Uint8Array(n * 3), P = new Float64Array(n * 3), NQ = new Int32Array(n * 2), N = new Float64Array(n * 3);
  const pred = (A, i, x, y, st, k, d0) => !x && !y ? d0 : !y ? A[(i-1)*st+k] : !x ? A[(i-GX)*st+k] : med(A[(i-1)*st+k], A[(i-GX)*st+k], A[(i-GX-1)*st+k]);
  for (let y = 0; y < GY; y++) for (let x = 0; x < GX; x++) {
    const i = y * GX + x, ph = pred(H, i, x, y, 1, 0, 0); H[i] = ph + io.int('h', T ? T.H[i] - ph : 0);
    let eg = 0;                                              // green first; red and blue predicted with green's residual added
    for (const k of [1, 0, 2]) { const pc = Math.max(0, Math.min(255, pred(C, i, x, y, 3, k, 128) + (k === 1 ? 0 : eg))); const e = io.int('c' + k, T ? T.C[i*3+k] - pc : 0); C[i*3+k] = pc + e; if (k === 1) eg = e; }
    P[i*3] = x0 + x * dx; P[i*3+1] = y0 + H[i] * step; P[i*3+2] = z0 + y * dz;
  }
  const G = norMode ? vertexNormals(P, gridTris(GX, GY), n) : null;
  for (let y = 0; y < GY; y++) for (let x = 0; x < GX; x++) {
    const i = y * GX + x, pq = norMode ? octEnc(G[i*3], G[i*3+1], G[i*3+2], norShift) : [pred(NQ, i, x, y, 2, 0, 0), pred(NQ, i, x, y, 2, 1, 0)];
    for (let k = 0; k < 2; k++) NQ[i*2+k] = pq[k] + io.int('n' + k, T ? T.NQ[i*2+k] - pq[k] : 0);
    N.set(octDec(NQ[i*2], NQ[i*2+1], norShift), i * 3);
  }
  return { n, P, N, C };
}
// m: { nV, pos, nor } with vertex y*GX+x at (x0 + x*dx, height, z0 + y*dz)
export function encodeGrid(m, colU8, { posBits, norBits, span }) {
  let GX = 1; while (GX < m.nV && m.pos[GX*3+2] === m.pos[2]) GX++;
  const GY = m.nV / GX; if (!Number.isInteger(GY) || GY < 2) throw new Error('grid: not a regular grid');
  const f = Math.fround, x0 = f(m.pos[0]), z0 = f(m.pos[2]), dx = f((m.pos[(GX-1)*3] - m.pos[0]) / (GX - 1)), dz = f((m.pos[(m.nV-1)*3+2] - m.pos[2]) / (GY - 1));
  let lo = Infinity; for (let i = 0; i < m.nV; i++) lo = Math.min(lo, m.pos[i*3+1]);
  const y0 = f(lo), step = span / 2 ** posBits, norShift = 16 - norBits, h = { GX, GY, x0, dx, z0, dz, y0, step }, T = { H: new Int32Array(m.nV), C: colU8, NQ: new Int32Array(m.nV * 2) };
  for (let i = 0; i < m.nV; i++) {
    const x = i % GX, y = (i - x) / GX; if (Math.abs(m.pos[i*3] - (x0 + x * dx)) + Math.abs(m.pos[i*3+2] - (z0 + y * dz)) > 1e-4) throw new Error('grid: vertex ' + i + ' is off the grid');
    T.H[i] = Math.round((m.pos[i*3+1] - y0) / step); const q = octEnc(m.nor[i*3], m.nor[i*3+1], m.nor[i*3+2], norShift); T.NQ[i*2] = q[0]; T.NQ[i*2+1] = q[1];
  }
  let best = null;
  for (const mode of [0, 1]) { const io = makeIO(null), rec = gridPass(io, h, norShift, mode, T), body = io.finish(); if (!best || body.length < best.body.length) best = { body, rec, mode }; }
  const bytes = new Uint8Array(32 + best.body.length), dv = new DataView(bytes.buffer);
  bytes[0] = 2; bytes[1] = posBits; bytes[2] = norBits; bytes[3] = best.mode; dv.setUint16(4, GX, true); dv.setUint16(6, GY, true);
  [x0, dx, z0, dz, y0, span].forEach((v, k) => dv.setFloat32(8 + k * 4, v, true)); bytes.set(best.body, 32);
  return { bytes, ...best.rec, normalMode: best.mode };
}

export function decode(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes[0] === 1) { const span = dv.getFloat32(5, true); return icoPass(makeIO(bytes, 9), icoTopology(bytes[1]), span / 2 ** bytes[2], 16 - bytes[3], bytes[4], null); }
  if (bytes[0] === 2) { const g = k => dv.getFloat32(8 + k * 4, true), h = { GX: dv.getUint16(4, true), GY: dv.getUint16(6, true), x0: g(0), dx: g(1), z0: g(2), dz: g(3), y0: g(4), step: g(5) / 2 ** bytes[1] }; return gridPass(makeIO(bytes, 32), h, 16 - bytes[2], bytes[3], null); }
  throw new Error('unknown stream');
}
