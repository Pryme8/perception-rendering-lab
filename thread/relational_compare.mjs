// Empirical comparison of relational / anchor / transform / tree point-cloud coders vs One Thread.
// Run: node thread/relational_compare.mjs
// Every method encodes and decodes the EXACT same quantised integer records and verifies bit-exact lossless recovery.
import fs from 'node:fs';
import zlib from 'node:zlib';
import { fastWalkIds, hilbert3d, hilbertOrder } from './fast_thread.mjs';

const HALF = 1.5, FIT = 1.15, TARGET = 12000, L = 9;
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;
const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);

// ============================================================ 1. Datasets (matching packet_order.mjs & splat_compare.mjs)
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
// Repeating/symmetric architectural test: 8 identical rotated & translated L-shaped building modules (exact copies)
function makeArchSet(seed = 11) {
  const rnd = seeded(seed), baseN = 1500, copies = 8;
  const basePts = [];
  // One detailed module (box + pitched roof + recess), 1,500 points
  for (let i = 0; i < baseN; i++) {
    const f = rnd() * 6 | 0, ax = f >> 1, s = f & 1 ? 1 : -1;
    const p = [0, 0, 0], n = [0, 0, 0], ext = [.24, .32, .18];
    p[ax] = s * ext[ax]; n[ax] = s;
    p[(ax+1)%3] = (2 * rnd() - 1) * ext[(ax+1)%3];
    p[(ax+2)%3] = (2 * rnd() - 1) * ext[(ax+2)%3];
    const col = f === 2 ? [.75, .28, .22] : f === 3 ? [.35, .36, .38] : [.78, .75, .68];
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
      const p = [cs * bp.p[0] + sn * bp.p[2] + pl.t[0], bp.p[1] + pl.t[1], -sn * bp.p[0] + cs * bp.p[2] + pl.t[2]];
      const n = [cs * bp.n[0] + sn * bp.n[2], bp.n[1], -sn * bp.n[0] + cs * bp.n[2]];
      pos.set(p, idx * 3); recs.push(recordPacket({ p, n, c: bp.c })); idx++;
    }
  }
  return { name: 'arch (8 rotated copies)', N, pos, recs, bits: [16,16,16,16,16,8,8,8], signed: [0,0,0,1,1,0,0,0], rawBytes: 13 };
}
function recordPacket({ p, n, c }) {
  const q = p.map(v => Math.round((v / HALF * .5 + .5) * 65535));
  const s = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]); let u = n[0] / s, v = n[1] / s;
  if (n[2] < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [...q, Math.round(u * 32767), Math.round(v * 32767), ...c.map(x => Math.round(Math.min(1, Math.sqrt(x)) * 255))];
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
  return { name, N, pos, recs, bits: [16,16,16,16,16,8,8,8], signed: [0,0,0,1,1,0,0,0], rawBytes: 13 };
}
function loadSplatSet(filename, maxN = 40000) {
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
  return { name: `${filename} (${N})`, N, pos, recs, bits: [16,16,16,16,16,16,8,8,8,8,8,8,8,8], signed: new Array(14).fill(0), rawBytes: 20 };
}

// ============================================================ 2. Common byte-plane + zigzag + lossless check helpers
const zz = d => d >= 0 ? 2 * d : -2 * d - 1;
const unzz = z => (z & 1) ? -((z + 1) >> 1) : (z >> 1);
function wrapSub(v, p, b) { const m = 2 ** b, h = m / 2; return ((v - p) % m + m + h) % m - h; }
function wrapAdd(p, d, b, isSigned) {
  const m = 2 ** b, r = ((p + d) % m + m) % m;
  return isSigned && r >= m / 2 ? r - m : r;
}
function packPlanes(rows, bits) {
  const n = rows.length, totalBytes = bits.reduce((s, b) => s + Math.ceil(b / 8), 0);
  const out = Buffer.allocUnsafe(n * totalBytes);
  let at = 0;
  for (let f = 0; f < bits.length; f++) {
    const nb = Math.ceil(bits[f] / 8);
    for (let b = 0; b < nb; b++) for (let i = 0; i < n; i++) out[at++] = (rows[i][f] >> (8 * b)) & 255;
  }
  return out;
}
function verifyMultiset(origRecs, decodedRecs, label) {
  if (origRecs.length !== decodedRecs.length) throw new Error(`${label}: length mismatch ${decodedRecs.length} vs ${origRecs.length}`);
  const key = r => r.join(',');
  const map = new Map();
  for (const r of origRecs) { const k = key(r); map.set(k, (map.get(k) || 0) + 1); }
  for (const r of decodedRecs) { const k = key(r), c = map.get(k); if (!c) throw new Error(`${label}: decoded unknown record ${k}`); if (c === 1) map.delete(k); else map.set(k, c - 1); }
  if (map.size !== 0) throw new Error(`${label}: missing ${map.size} records`);
}

// ============================================================ 3. Fast KD-tree for k-NN & balanced spatial chunking
function buildKd(pts, n) {
  const idx = Int32Array.from({ length: n }, (_, i) => i);
  const nodes = [];
  function rec(lo, hi) {
    const id = nodes.length; nodes.push(null);
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    for (let i = lo; i < hi; i++) {
      const p = idx[i] * 3, x = pts[p], y = pts[p+1], z = pts[p+2];
      if (x<x0)x0=x; if (x>x1)x1=x; if (y<y0)y0=y; if (y>y1)y1=y; if (z<z0)z0=z; if (z>z1)z1=z;
    }
    if (hi - lo <= 16) { nodes[id] = { leaf: 1, lo, hi, x0, y0, z0, x1, y1, z1 }; return id; }
    const ax = (x1-x0 >= y1-y0 && x1-x0 >= z1-z0) ? 0 : (y1-y0 >= z1-z0 ? 1 : 2);
    const mid = (lo + hi) >> 1;
    // nth_element quickselect
    let l = lo, r = hi - 1;
    while (l < r) {
      const piv = pts[idx[(l + r) >> 1] * 3 + ax];
      let i = l, j = r;
      while (i <= j) {
        while (pts[idx[i]*3+ax] < piv) i++;
        while (pts[idx[j]*3+ax] > piv) j--;
        if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
      }
      if (mid <= j) r = j; else if (mid >= i) l = i; else break;
    }
    const left = rec(lo, mid), right = rec(mid, hi);
    nodes[id] = { leaf: 0, ax, left, right, x0, y0, z0, x1, y1, z1 };
    return id;
  }
  rec(0, n);
  function knn(qx, qy, qz, k, skip = -1) {
    const bestId = new Int32Array(k).fill(-1), bestD = new Float64Array(k).fill(Infinity);
    let worst = Infinity, worstIdx = 0;
    function boxD2(nd) {
      const dx = qx < nd.x0 ? nd.x0 - qx : qx > nd.x1 ? qx - nd.x1 : 0;
      const dy = qy < nd.y0 ? nd.y0 - qy : qy > nd.y1 ? qy - nd.y1 : 0;
      const dz = qz < nd.z0 ? nd.z0 - qz : qz > nd.z1 ? qz - nd.z1 : 0;
      return dx*dx + dy*dy + dz*dz;
    }
    function search(id) {
      const nd = nodes[id];
      if (boxD2(nd) >= worst) return;
      if (nd.leaf) {
        for (let i = nd.lo; i < nd.hi; i++) {
          const p = idx[i]; if (p === skip) continue;
          const dx = pts[p*3]-qx, dy = pts[p*3+1]-qy, dz = pts[p*3+2]-qz, d = dx*dx+dy*dy+dz*dz;
          if (d < worst) {
            bestD[worstIdx] = d; bestId[worstIdx] = p;
            worst = bestD[0]; worstIdx = 0;
            for (let m = 1; m < k; m++) if (bestD[m] > worst) { worst = bestD[m]; worstIdx = m; }
          }
        }
        return;
      }
      const dL = boxD2(nodes[nd.left]), dR = boxD2(nodes[nd.right]);
      if (dL < dR) { if (dL < worst) search(nd.left); if (dR < worst) search(nd.right); }
      else { if (dR < worst) search(nd.right); if (dL < worst) search(nd.left); }
    }
    search(0);
    return { bestId, bestD };
  }
  return { idx, nodes, knn };
}

function splitBalancedChunks(pts, n, chunkSize) {
  const idx = Int32Array.from({ length: n }, (_, i) => i), chunks = [];
  function rec(lo, hi) {
    if (hi - lo <= chunkSize) { chunks.push(Array.from(idx.subarray(lo, hi))); return; }
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    for (let i = lo; i < hi; i++) {
      const p = idx[i]*3, x = pts[p], y = pts[p+1], z = pts[p+2];
      if (x<x0)x0=x; if (x>x1)x1=x; if (y<y0)y0=y; if (y>y1)y1=y; if (z<z0)z0=z; if (z>z1)z1=z;
    }
    const ax = (x1-x0 >= y1-y0 && x1-x0 >= z1-z0) ? 0 : (y1-y0 >= z1-z0 ? 1 : 2);
    const mid = (lo + hi) >> 1;
    let l = lo, r = hi - 1;
    while (l < r) {
      const piv = pts[idx[(l + r) >> 1] * 3 + ax];
      let i = l, j = r;
      while (i <= j) {
        while (pts[idx[i]*3+ax] < piv) i++;
        while (pts[idx[j]*3+ax] > piv) j--;
        if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
      }
      if (mid <= j) r = j; else if (mid >= i) l = i; else break;
    }
    rec(lo, mid); rec(mid, hi);
  }
  rec(0, n);
  return chunks;
}

// ============================================================ 4. Codecs
// 4.0 Baselines: chain delta (thread / Hilbert) and single global reference point
function encodeChain(ds, order) {
  const { recs, bits, signed, N } = ds, rows = new Array(N), prev = bits.map(() => 0);
  for (let k = 0; k < N; k++) {
    const r = recs[order[k]];
    rows[k] = r.map((v, f) => { const d = wrapSub(v, prev[f], bits[f]); prev[f] = v; return zz(d); });
  }
  // Verify lossless decode
  const dec = new Array(N), cur = bits.map(() => 0);
  for (let k = 0; k < N; k++) dec[k] = rows[k].map((z, f) => cur[f] = wrapAdd(cur[f], unzz(z), bits[f], signed[f]));
  verifyMultiset(recs, dec, 'chain');
  return deflate(packPlanes(rows, bits)) / N;
}

function encodeGlobalRef(ds) {
  // Pick medoid closest to centroid as singular reference point p0, store p_i - p0 for all i
  const { recs, pos, bits, signed, N } = ds;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < N; i++) { cx += pos[i*3]; cy += pos[i*3+1]; cz += pos[i*3+2]; }
  cx /= N; cy /= N; cz /= N;
  let ref = 0, best = Infinity;
  for (let i = 0; i < N; i++) { const d = (pos[i*3]-cx)**2 + (pos[i*3+1]-cy)**2 + (pos[i*3+2]-cz)**2; if (d < best) { best = d; ref = i; } }
  const refRec = recs[ref], rows = new Array(N);
  rows[0] = refRec.map((v, f) => zz(wrapSub(v, 0, bits[f])));
  let k = 1;
  for (let i = 0; i < N; i++) { if (i === ref) continue; rows[k++] = recs[i].map((v, f) => zz(wrapSub(v, refRec[f], bits[f]))); }
  // Verify lossless decode
  const dec = new Array(N);
  dec[0] = rows[0].map((z, f) => wrapAdd(0, unzz(z), bits[f], signed[f]));
  for (let i = 1; i < N; i++) dec[i] = rows[i].map((z, f) => wrapAdd(dec[0][f], unzz(z), bits[f], signed[f]));
  verifyMultiset(recs, dec, 'globalRef');
  return deflate(packPlanes(rows, bits)) / N;
}

// 4.1 Method A: Local-Anchor Hub-and-Spoke Chunks (unordered inside chunks; spatial random access)
function encodeAnchorHubSpoke(ds, chunkSize = 32) {
  const { recs, pos, bits, signed, N } = ds;
  const chunks = splitBalancedChunks(pos, N, chunkSize);
  const M = chunks.length;
  // Pick each chunk's medoid as anchor
  const anchors = new Int32Array(M), anchorPos = new Float64Array(M * 3);
  chunks.forEach((ch, ci) => {
    let cx = 0, cy = 0, cz = 0;
    for (const i of ch) { cx += pos[i*3]; cy += pos[i*3+1]; cz += pos[i*3+2]; }
    cx /= ch.length; cy /= ch.length; cz /= ch.length;
    let best = ch[0], bd = Infinity;
    for (const i of ch) { const d = (pos[i*3]-cx)**2 + (pos[i*3+1]-cy)**2 + (pos[i*3+2]-cz)**2; if (d < bd) { bd = d; best = i; } }
    anchors[ci] = best; anchorPos.set([pos[best*3], pos[best*3+1], pos[best*3+2]], ci * 3);
  });
  // Order anchors by thread so anchor header is compact
  const aOrd = fastWalkIds(anchorPos, Array.from({ length: M }, (_, i) => i), -1);
  const aRows = [], aPrev = bits.map(() => 0), mRows = [], szBytes = Buffer.allocUnsafe(M);
  aOrd.forEach((ci, k) => {
    const ar = recs[anchors[ci]];
    aRows.push(ar.map((v, f) => { const d = wrapSub(v, aPrev[f], bits[f]); aPrev[f] = v; return zz(d); }));
    const ch = chunks[ci]; szBytes[k] = ch.length - 1;
    for (const i of ch) { if (i === anchors[ci]) continue; mRows.push(recs[i].map((v, f) => zz(wrapSub(v, ar[f], bits[f])))); }
  });
  // Verify lossless decode
  const dec = [], curA = bits.map(() => 0); let mAt = 0;
  for (let k = 0; k < M; k++) {
    const ar = aRows[k].map((z, f) => curA[f] = wrapAdd(curA[f], unzz(z), bits[f], signed[f]));
    dec.push(ar);
    const cnt = szBytes[k];
    for (let j = 0; j < cnt; j++) dec.push(mRows[mAt++].map((z, f) => wrapAdd(ar[f], unzz(z), bits[f], signed[f])));
  }
  verifyMultiset(recs, dec, 'anchorHubSpoke');
  const bytes = deflate(packPlanes(aRows, bits)) + deflate(packPlanes(mRows, bits)) + deflate(szBytes);
  return { total: bytes / N, chunks: M };
}

// 4.2 Method B: Unordered Relational Tree (Minimum Spanning Tree prediction — Merry et al. 2006)
function encodeMST(ds, kd, kNN = 24) {
  const { recs, pos, bits, signed, N } = ds;
  // Build symmetric kNN adjacency list
  const adj = Array.from({ length: N }, () => []);
  for (let i = 0; i < N; i++) {
    const { bestId, bestD } = kd.knn(pos[i*3], pos[i*3+1], pos[i*3+2], kNN, i);
    for (let m = 0; m < kNN; m++) {
      const j = bestId[m]; if (j < 0) continue;
      adj[i].push(j, bestD[m]); adj[j].push(i, bestD[m]);
    }
  }
  // Prim's MST with binary min-heap + exact disconnected-component bridge fallback
  const inTree = new Uint8Array(N), parent = new Int32Array(N).fill(-1);
  const children = Array.from({ length: N }, () => []);
  const heapV = [], heapP = [], heapD = [];
  const push = (v, p, d) => {
    let i = heapV.length; heapV.push(v); heapP.push(p); heapD.push(d);
    while (i > 0) { const pr = (i - 1) >> 1; if (heapD[pr] <= heapD[i]) break;
      [heapV[pr], heapV[i]] = [heapV[i], heapV[pr]]; [heapP[pr], heapP[i]] = [heapP[i], heapP[pr]]; [heapD[pr], heapD[i]] = [heapD[i], heapD[pr]]; i = pr; }
  };
  const pop = () => {
    const v = heapV[0], p = heapP[0], d = heapD[0];
    const lv = heapV.pop(), lp = heapP.pop(), ld = heapD.pop();
    if (heapV.length) {
      heapV[0] = lv; heapP[0] = lp; heapD[0] = ld;
      let i = 0, n = heapV.length;
      for (;;) { let s = i, l = 2*i+1, r = 2*i+2;
        if (l < n && heapD[l] < heapD[s]) s = l; if (r < n && heapD[r] < heapD[s]) s = r;
        if (s === i) break;
        [heapV[s], heapV[i]] = [heapV[i], heapV[s]]; [heapP[s], heapP[i]] = [heapP[i], heapP[s]]; [heapD[s], heapD[i]] = [heapD[i], heapD[s]]; i = s; }
    }
    return [v, p, d];
  };
  let added = 0, nextUnvisited = 0;
  const addNode = (v, p) => {
    inTree[v] = 1; parent[v] = p; if (p >= 0) children[p].push(v); added++;
    const a = adj[v]; for (let k = 0; k < a.length; k += 2) if (!inTree[a[k]]) push(a[k], v, a[k+1]);
  };
  addNode(0, -1);
  while (added < N) {
    let found = false;
    while (heapV.length) {
      const [v, p] = pop();
      if (!inTree[v]) { addNode(v, p); found = true; break; }
    }
    if (!found) {
      while (inTree[nextUnvisited]) nextUnvisited++;
      // Connect disconnected component to nearest in-tree node (exact scan over kNN fallback: connect to closest visited)
      let bestP = 0, bestD = Infinity;
      const x = pos[nextUnvisited*3], y = pos[nextUnvisited*3+1], z = pos[nextUnvisited*3+2];
      for (let i = 0; i < N; i++) if (inTree[i]) { const d = (pos[i*3]-x)**2+(pos[i*3+1]-y)**2+(pos[i*3+2]-z)**2; if (d < bestD) { bestD = d; bestP = i; } }
      addNode(nextUnvisited, bestP);
    }
  }
  // DFS pre-order emission: child count stream + parent-relative residuals
  const rows = new Array(N), degs = Buffer.allocUnsafe(N);
  const stack = [[0, -1]]; let at = 0;
  while (stack.length) {
    const [v, p] = stack.pop();
    const pr = p >= 0 ? recs[p] : bits.map(() => 0);
    rows[at] = recs[v].map((val, f) => zz(wrapSub(val, pr[f], bits[f])));
    const ch = children[v]; degs[at] = ch.length; at++;
    for (let i = ch.length - 1; i >= 0; i--) stack.push([ch[i], v]);
  }
  // Verify lossless decode
  const dec = new Array(N), dStack = [bits.map(() => 0)];
  for (let i = 0; i < N; i++) {
    const pr = dStack.pop();
    const r = rows[i].map((z, f) => wrapAdd(pr[f], unzz(z), bits[f], signed[f]));
    dec[i] = r;
    for (let c = 0; c < degs[i]; c++) dStack.push(r);
  }
  verifyMultiset(recs, dec, 'MST');
  const resBytes = deflate(packPlanes(rows, bits)), topoBytes = deflate(degs);
  const posBytes = deflate(packPlanes(rows.map(r => r.slice(0, 3)), [16,16,16]));
  return { total: (resBytes + topoBytes) / N, resid: resBytes / N, topo: topoBytes / N, posOnly: posBytes / N };
}

// ============================================================ 5. PCA 3x3 eigensolver + exact integer 3D shear rotation
function pca3(coords) { // coords: array of [x,y,z]
  const m = coords.length;
  let mx = 0, my = 0, mz = 0;
  for (const p of coords) { mx += p[0]; my += p[1]; mz += p[2]; }
  mx /= m; my /= m; mz /= m;
  let cxx=0, cxy=0, cxz=0, cyy=0, cyz=0, czz=0;
  for (const p of coords) {
    const x = p[0]-mx, y = p[1]-my, z = p[2]-mz;
    cxx += x*x; cxy += x*y; cxz += x*z; cyy += y*y; cyz += y*z; czz += z*z;
  }
  const A = [[cxx/m, cxy/m, cxz/m], [cxy/m, cyy/m, cyz/m], [cxz/m, cyz/m, czz/m]];
  const V = [[1,0,0],[0,1,0],[0,0,1]];
  // Jacobi eigenvalues for symmetric 3x3
  for (let it = 0; it < 20; it++) {
    let p = 0, q = 1, mv = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > mv) { p = 0; q = 2; mv = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > mv) { p = 1; q = 2; mv = Math.abs(A[1][2]); }
    if (mv < 1e-12) break;
    const tau = (A[q][q] - A[p][p]) / (2 * A[p][q]);
    const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
    A[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
    A[p][q] = A[q][p] = 0;
    const r = 3 - p - q;
    const apr = A[p][r], aqr = A[q][r];
    A[p][r] = A[r][p] = c*apr - s*aqr;
    A[q][r] = A[r][q] = s*apr + c*aqr;
    for (let i = 0; i < 3; i++) {
      const vp = V[i][p], vq = V[i][q];
      V[i][p] = c*vp - s*vq; V[i][q] = s*vp + c*vq;
    }
  }
  const ord = [0, 1, 2].sort((a, b) => A[b][b] - A[a][a]);
  const e0 = [V[0][ord[0]], V[1][ord[0]], V[2][ord[0]]];
  const e1 = [V[0][ord[1]], V[1][ord[1]], V[2][ord[1]]];
  // Enforce right-handed basis e2 = e0 x e1
  const e2 = [e0[1]*e1[2]-e0[2]*e1[1], e0[2]*e1[0]-e0[0]*e1[2], e0[0]*e1[1]-e0[1]*e1[0]];
  const l2 = Math.hypot(...e2) || 1; e2[0]/=l2; e2[1]/=l2; e2[2]/=l2;
  return { mean: [mx, my, mz], evals: ord.map(i => Math.max(0, A[i][i])), R: [e0, e1, e2] }; // rows of R are principal axes
}

// Exact lossless integer 2D Givens rotation (Paeth 3-shear lifting) for angle in [-pi/2, pi/2]
function rot2Fwd(a, b, ang) {
  const t = Math.tan(ang * .5), s = Math.sin(ang);
  let x = a - Math.round(t * b);
  let y = b + Math.round(s * x);
  x = x - Math.round(t * y);
  return [x, y];
}
function rot2Inv(x, y, ang) {
  const t = Math.tan(ang * .5), s = Math.sin(ang);
  let x1 = x + Math.round(t * y);
  let b = y - Math.round(s * x1);
  let a = x1 + Math.round(t * b);
  return [a, b];
}
// Factor 3x3 rotation matrix R (rows = local axes) into 3 exact integer Givens angles + axis permutation/flips
function quantAngles(R) {
  // Align row 2 (normal) onto +Z via two Givens rotations (ZY, then ZX), then align row 0 onto +X via XY
  // Using Euler ZYX decomposition quantized to 8-bit angles in [-pi/2, pi/2] + 3 sign/quadrant bits
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const qAng = rad => {
    let a = ((rad % (2*Math.PI)) + 2*Math.PI) % (2*Math.PI);
    let q = Math.round(a / (Math.PI / 2)) & 3;
    let rem = a - q * (Math.PI / 2);
    if (rem > Math.PI / 2) { rem -= Math.PI / 2; q = (q + 1) & 3; }
    if (rem < -Math.PI / 2) { rem += Math.PI / 2; q = (q + 3) & 3; }
    const qb = clamp(Math.round(rem / (Math.PI / 2) * 127), -127, 127);
    return { q, qb, ang: qb / 127 * (Math.PI / 2) };
  };
  const yaw = Math.atan2(R[0][1], R[0][0]);
  const pitch = Math.atan2(-R[0][2], Math.hypot(R[1][2], R[2][2]));
  const roll = Math.atan2(R[1][2], R[2][2]);
  return [qAng(yaw), qAng(pitch), qAng(roll)];
}
function rot90Fwd(a, b, q) { return q === 0 ? [a, b] : q === 1 ? [-b, a] : q === 2 ? [-a, -b] : [b, -a]; }
function rot90Inv(a, b, q) { return rot90Fwd(a, b, (4 - q) & 3); }
function intRot3Fwd(x, y, z, angs) {
  let a, b;
  [a, b] = rot90Fwd(x, y, angs[0].q); [x, y] = rot2Fwd(a, b, angs[0].ang);
  [a, b] = rot90Fwd(x, z, angs[1].q); [x, z] = rot2Fwd(a, b, angs[1].ang);
  [a, b] = rot90Fwd(y, z, angs[2].q); [y, z] = rot2Fwd(a, b, angs[2].ang);
  return [x, y, z];
}
function intRot3Inv(x, y, z, angs) {
  let a, b;
  [a, b] = rot2Inv(y, z, angs[2].ang); [y, z] = rot90Inv(a, b, angs[2].q);
  [a, b] = rot2Inv(x, z, angs[1].ang); [x, z] = rot90Inv(a, b, angs[1].q);
  [a, b] = rot2Inv(x, y, angs[0].ang); [x, y] = rot90Inv(a, b, angs[0].q);
  return [x, y, z];
}

// 4.3 Method C: Anchor-Aligned Local Tangent Frame (exact integer shear rotation) + Integer Haar/RAHT Lifting
function encodeAnchorSpectral(ds, chunkSize = 64) {
  const { recs, pos, bits, signed, N } = ds;
  const chunks = splitBalancedChunks(pos, N, chunkSize);
  const M = chunks.length;
  // Exact 1D integer Haar lifting on a chunk (after sorting by 2D tangent coordinates inside the rotated frame)
  const haarFwd = arr => { // arr: array of int arrays (length n)
    const n = arr.length, F = arr[0].length;
    let cur = arr.map(r => r.slice());
    const details = [];
    while (cur.length > 1) {
      const next = [], det = [];
      for (let i = 0; i + 1 < cur.length; i += 2) {
        const a = cur[i], b = cur[i+1], lo = new Array(F), hi = new Array(F);
        for (let f = 0; f < F; f++) { const d = b[f] - a[f]; hi[f] = d; lo[f] = a[f] + (d >> 1); }
        next.push(lo); det.push(hi);
      }
      if (cur.length & 1) next.push(cur[cur.length - 1]);
      details.push(det); cur = next;
    }
    return { dc: cur[0], details }; // details from finest to coarsest
  };
  const haarInv = (dc, details, n) => {
    const F = dc.length;
    let cur = [dc.slice()];
    // Reconstruct sizes at each level
    const sizes = [n]; while (sizes[sizes.length - 1] > 1) sizes.push((sizes[sizes.length - 1] + 1) >> 1);
    for (let lv = details.length - 1; lv >= 0; lv--) {
      const det = details[lv], prevSz = sizes[lv], next = [];
      for (let i = 0; i < det.length; i++) {
        const lo = cur[i], hi = det[i], a = new Array(F), b = new Array(F);
        for (let f = 0; f < F; f++) { a[f] = lo[f] - (hi[f] >> 1); b[f] = a[f] + hi[f]; }
        next.push(a, b);
      }
      if (prevSz & 1) next.push(cur[cur.length - 1]);
      cur = next;
    }
    return cur;
  };

  // Encode chunks: per-chunk anchor (rounded mean pos + first point attr) + 3 quantized angles + Haar coeffs (or local chain in rotated frame)
  const headerBuf = [], dcRows = [], detailRows = [], rotChainRows = [];
  const decHaar = [], decRotChain = [];
  const prevDc = bits.map(() => 0);

  for (let ci = 0; ci < M; ci++) {
    const ch = chunks[ci];
    const pCoords = ch.map(i => [recs[i][0], recs[i][1], recs[i][2]]);
    const { mean, R } = pca3(pCoords);
    const mInt = mean.map(v => Math.round(v));
    const angs = quantAngles(R);
    // Rotate integer positions into local tangent frame around mInt (exact bijective integer lifting!)
    const localRecs = ch.map(i => {
      const r = recs[i];
      const [lx, ly, lz] = intRot3Fwd(r[0] - mInt[0], r[1] - mInt[1], r[2] - mInt[2], angs);
      return [lx, ly, lz, ...r.slice(3)];
    });
    // Order points inside chunk spatially along tangent plane (nearest-neighbor walk in local frame) so Haar pairs are true neighbors
    const lPos = new Float64Array(ch.length * 3);
    localRecs.forEach((lr, k) => { lPos[k*3] = lr[0]; lPos[k*3+1] = lr[1]; lPos[k*3+2] = lr[2]; });
    const lOrd = fastWalkIds(lPos, Array.from({ length: ch.length }, (_, k) => k), -1);
    const ordered = lOrd.map(k => localRecs[k]);

    // Store chunk header: count (1B), mInt (6B), 3 angles (3B + 1B quadrants) = 11 bytes/chunk (~0.17 B/pt)
    headerBuf.push(ch.length, mInt[0]&255, (mInt[0]>>8)&255, mInt[1]&255, (mInt[1]>>8)&255, mInt[2]&255, (mInt[2]>>8)&255,
      angs[0].qb & 255, angs[1].qb & 255, angs[2].qb & 255, angs[0].q | (angs[1].q << 2) | (angs[2].q << 4));

    // Variant C1: Integer Haar lifting inside rotated anchor frame
    const { dc, details } = haarFwd(ordered);
    dcRows.push(dc.map((v, f) => { const d = v - prevDc[f]; prevDc[f] = v; return zz(d); }));
    for (const lv of details) for (const d of lv) detailRows.push(d.map(zz));
    // Verify lossless decode C1
    const recOrd = haarInv(dc, details, ch.length);
    for (const lr of recOrd) {
      const [rx, ry, rz] = intRot3Inv(lr[0], lr[1], lr[2], angs);
      decHaar.push([rx + mInt[0], ry + mInt[1], rz + mInt[2], ...lr.slice(3)]);
    }

    // Variant C2: Delta chain inside the PCA-rotated anchor frame (isolates the rotation gain vs Haar!)
    let prev = ordered[0].map(() => 0);
    for (const lr of ordered) {
      rotChainRows.push(lr.map((v, f) => { const d = v - prev[f]; prev[f] = v; return zz(d); }));
    }
    let cur = ordered[0].map(() => 0);
    for (let k = rotChainRows.length - ch.length; k < rotChainRows.length; k++) {
      const lr = rotChainRows[k].map((z, f) => cur[f] += unzz(z));
      const [rx, ry, rz] = intRot3Inv(lr[0], lr[1], lr[2], angs);
      decRotChain.push([rx + mInt[0], ry + mInt[1], rz + mInt[2], ...lr.slice(3)]);
    }
  }
  verifyMultiset(recs, decHaar, 'anchorSpectralHaar');
  verifyMultiset(recs, decRotChain, 'anchorRotChain');
  const wideBits = bits.map(b => b + 8); // allow signed overflow room in rotated frame (mostly 0 in high byte so deflate crushes it)
  // Actually check max needed bits per field so we don't unfairly bloat plane count!
  const fitBits = rows => bits.map((b, f) => { let mx = 0; for (const r of rows) if (r[f] > mx) mx = r[f]; return mx < 256 ? 8 : mx < 65536 ? 16 : 24; });
  const hBytes = deflate(Buffer.from(headerBuf));
  const c1Bytes = hBytes + deflate(packPlanes(dcRows, fitBits(dcRows))) + deflate(packPlanes(detailRows, fitBits(detailRows)));
  const c2Bytes = hBytes + deflate(packPlanes(rotChainRows, fitBits(rotChainRows)));
  return { haar: c1Bytes / N, rotChain: c2Bytes / N, chunks: M };
}

// 4.4 Method D: Rigid-Transform Patch Dictionary (Precursor Scan for Canonical Anchor Chunks + R,t + Exact Residuals)
function encodeRigidPatchDict(ds, chunkSize = 32) {
  const { recs, pos, bits, signed, N } = ds;
  const chunks = splitBalancedChunks(pos, N, chunkSize);
  const M = chunks.length;

  // Precursor scan: compute canonical PCA frame + 4 right-handed sign flips + rotation-invariant descriptor per chunk
  const FLIPS = [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
  const meta = chunks.map(ch => {
    const pts = ch.map(i => [recs[i][0], recs[i][1], recs[i][2]]);
    const { mean, evals, R } = pca3(pts);
    // Centered points in canonical frame (base flip)
    const loc = pts.map(p => {
      const dx = p[0]-mean[0], dy = p[1]-mean[1], dz = p[2]-mean[2];
      return [R[0][0]*dx+R[0][1]*dy+R[0][2]*dz, R[1][0]*dx+R[1][1]*dy+R[1][2]*dz, R[2][0]*dx+R[2][1]*dy+R[2][2]*dz];
    });
    const desc = evals.map(v => Math.sqrt(v)); // 3 principal radii (rotation-invariant)
    return { ch, pts, mean, R, loc, desc };
  });

  // Helper: best 1-to-1 rigid alignment from dictionary chunk D to target chunk T
  // Returns { R3 (3x3), t (3), perm (target index for each dict point), avgDist }
  function matchRigid(D, T) {
    if (D.ch.length !== T.ch.length) return null;
    const K = D.ch.length;
    let bestCost = Infinity, bestFlip = 0, bestPerm = null;
    for (let fl = 0; fl < 4; fl++) {
      const s = FLIPS[fl];
      // Greedy nearest-unmatched in canonical PCA space
      const used = new Uint8Array(K), perm = new Int32Array(K);
      let cost = 0;
      for (let i = 0; i < K; i++) {
        const px = D.loc[i][0]*s[0], py = D.loc[i][1]*s[1], pz = D.loc[i][2]*s[2];
        let bj = -1, bd = Infinity;
        for (let j = 0; j < K; j++) {
          if (used[j]) continue;
          const dx = T.loc[j][0]-px, dy = T.loc[j][1]-py, dz = T.loc[j][2]-pz, d = dx*dx+dy*dy+dz*dz;
          if (d < bd) { bd = d; bj = j; }
        }
        used[bj] = 1; perm[i] = bj; cost += Math.sqrt(bd);
      }
      if (cost < bestCost) { bestCost = cost; bestFlip = fl; bestPerm = perm; }
    }
    // Compose rotation R_world = T.R^T * diag(s) * D.R
    const s = FLIPS[bestFlip], Rw = [[0,0,0],[0,0,0],[0,0,0]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
      Rw[r][c] = T.R[0][r]*s[0]*D.R[0][c] + T.R[1][r]*s[1]*D.R[1][c] + T.R[2][r]*s[2]*D.R[2][c];
    // Quantize Rw via 3x s16 unit quaternion (6 bytes) and t via 3x s32 (actually 3x u16 centroid = 6 bytes)
    const tr = Rw[0][0] + Rw[1][1] + Rw[2][2];
    let qx, qy, qz, qw;
    if (tr > 0) { const S = Math.sqrt(tr + 1) * 2; qw = .25*S; qx = (Rw[2][1]-Rw[1][2])/S; qy = (Rw[0][2]-Rw[2][0])/S; qz = (Rw[1][0]-Rw[0][1])/S; }
    else if (Rw[0][0] > Rw[1][1] && Rw[0][0] > Rw[2][2]) { const S = Math.sqrt(1+Rw[0][0]-Rw[1][1]-Rw[2][2])*2; qw=(Rw[2][1]-Rw[1][2])/S; qx=.25*S; qy=(Rw[0][1]+Rw[1][0])/S; qz=(Rw[0][2]+Rw[2][0])/S; }
    else if (Rw[1][1] > Rw[2][2]) { const S = Math.sqrt(1+Rw[1][1]-Rw[0][0]-Rw[2][2])*2; qw=(Rw[0][2]-Rw[2][0])/S; qx=(Rw[0][1]+Rw[1][0])/S; qy=.25*S; qz=(Rw[1][2]+Rw[2][1])/S; }
    else { const S = Math.sqrt(1+Rw[2][2]-Rw[0][0]-Rw[1][1])*2; qw=(Rw[1][0]-Rw[0][1])/S; qx=(Rw[0][2]+Rw[2][0])/S; qy=(Rw[1][2]+Rw[2][1])/S; qz=.25*S; }
    if (qw < 0) { qx=-qx; qy=-qy; qz=-qz; qw=-qw; }
    const qInt = [Math.round(qx*32767), Math.round(qy*32767), Math.round(qz*32767)];
    const dq = qInt.map(v => v / 32767), dqw = Math.sqrt(Math.max(0, 1 - dq[0]**2 - dq[1]**2 - dq[2]**2));
    // Reconstruct exact decoder rotation matrix from quantized quaternion
    const [x,y,z] = dq, w = dqw;
    const Rd = [
      [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ];
    const tInt = T.mean.map(v => Math.round(v)), dMeanInt = D.mean.map(v => Math.round(v));
    // Compute exact integer prediction & residual sum of log2 magnitudes
    const resRows = new Array(K); let estBits = 0;
    for (let i = 0; i < K; i++) {
      const dr = recs[D.ch[i]], trRec = recs[T.ch[bestPerm[i]]];
      const vx = dr[0]-dMeanInt[0], vy = dr[1]-dMeanInt[1], vz = dr[2]-dMeanInt[2];
      const px = Math.round(Rd[0][0]*vx + Rd[0][1]*vy + Rd[0][2]*vz) + tInt[0];
      const py = Math.round(Rd[1][0]*vx + Rd[1][1]*vy + Rd[1][2]*vz) + tInt[1];
      const pz = Math.round(Rd[2][0]*vx + Rd[2][1]*vy + Rd[2][2]*vz) + tInt[2];
      // For octahedral normals (if packet dataset, bits.length===8), rotate normal too!
      let pred = [px, py, pz, ...dr.slice(3)];
      if (bits.length === 8) {
        const u = dr[3]/32767, v = dr[4]/32767, nz = 1 - Math.abs(u) - Math.abs(v);
        let nx = nz < 0 ? (1-Math.abs(v))*Math.sign(u||1) : u, ny = nz < 0 ? (1-Math.abs(u))*Math.sign(v||1) : v;
        const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; const nzz = nz/nl;
        const rnx = Rd[0][0]*nx+Rd[0][1]*ny+Rd[0][2]*nzz, rny = Rd[1][0]*nx+Rd[1][1]*ny+Rd[1][2]*nzz, rnz = Rd[2][0]*nx+Rd[2][1]*ny+Rd[2][2]*nzz;
        const s1 = Math.abs(rnx)+Math.abs(rny)+Math.abs(rnz) || 1;
        let ou = rnx/s1, ov = rny/s1;
        if (rnz < 0) { const a = ou; ou = (1-Math.abs(ov))*Math.sign(a||1); ov = (1-Math.abs(a))*Math.sign(ov||1); }
        pred[3] = Math.round(ou * 32767); pred[4] = Math.round(ov * 32767);
      }
      const row = trRec.map((val, f) => { const d = wrapSub(val, pred[f], bits[f]); const z = zz(d); estBits += z > 0 ? Math.log2(z + 1) + 1 : 1; return z; });
      resRows[i] = row;
    }
    return { qInt, tInt, Rd, dMeanInt, resRows, estBits, avgDist: bestCost / K };
  }

  // Helper: local walk cost inside a chunk (baseline for adaptive decision)
  function localWalkChunk(ch) {
    const lp = new Float64Array(ch.length * 3);
    ch.forEach((id, k) => { lp[k*3] = pos[id*3]; lp[k*3+1] = pos[id*3+1]; lp[k*3+2] = pos[id*3+2]; });
    const ord = fastWalkIds(lp, Array.from({ length: ch.length }, (_, k) => k), -1);
    const rows = [], prev = bits.map(() => 0); let estBits = 0;
    for (const k of ord) {
      const r = recs[ch[k]];
      rows.push(r.map((v, f) => { const d = wrapSub(v, prev[f], bits[f]); prev[f] = v; const z = zz(d); estBits += z > 0 ? Math.log2(z + 1) + 1 : 1; return z; }));
    }
    return { ord, rows, estBits };
  }

  // Precursor scan: greedily build dictionary of canonical anchor chunks, matching each chunk against top-6 descriptor neighbors
  const dictIds = [], assignments = new Array(M);
  let matchedChunks = 0, exactMatches = 0;
  for (let ci = 0; ci < M; ci++) {
    const T = meta[ci], loc = localWalkChunk(T.ch);
    let bestDict = -1, bestMatch = null, bestScore = loc.estBits; // must beat local walk + 14-byte transform header (~112 bits)
    // Candidate filter: top-8 dictionary entries closest in rotation-invariant descriptor
    const cands = [];
    for (let di = 0; di < dictIds.length; di++) {
      const D = meta[dictIds[di]];
      if (D.ch.length !== T.ch.length) continue;
      const dd = (D.desc[0]-T.desc[0])**2 + (D.desc[1]-T.desc[1])**2 + (D.desc[2]-T.desc[2])**2;
      cands.push([dd, di]);
    }
    cands.sort((a, b) => a[0] - b[0]);
    for (let c = 0; c < Math.min(8, cands.length); c++) {
      const di = cands[c][1], m = matchRigid(meta[dictIds[di]], T);
      if (m && m.estBits + 112 < bestScore) { bestScore = m.estBits + 112; bestDict = di; bestMatch = m; }
    }
    if (bestDict >= 0) {
      assignments[ci] = { type: 1, di: bestDict, match: bestMatch };
      matchedChunks++;
      if (bestMatch.avgDist < 2.0) exactMatches++;
    } else {
      const di = dictIds.length; dictIds.push(ci);
      assignments[ci] = { type: 0, di, loc };
    }
  }

  // Pack & verify bit-exact lossless decode
  const dictRows = [], matchRows = [], metaBytes = [];
  const decDict = new Array(dictIds.length), decAll = [];
  for (let ci = 0; ci < M; ci++) {
    const a = assignments[ci], K = meta[ci].ch.length;
    if (a.type === 0) {
      metaBytes.push(0, K, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
      for (const r of a.loc.rows) dictRows.push(r);
      // Decode dictionary chunk
      const cur = bits.map(() => 0), recList = [];
      for (const row of a.loc.rows) { const r = row.map((z, f) => cur[f] = wrapAdd(cur[f], unzz(z), bits[f], signed[f])); recList.push(r); decAll.push(r); }
      // Keep original index order mapping for decoder reference (stored in walk order; mean matches original)
      // Note: matchRigid indexed D.ch[i], so store decoded dict chunk in D.ch order by sorting/mapping!
      const inChOrder = new Array(K);
      a.loc.ord.forEach((origK, step) => { inChOrder[origK] = recList[step]; });
      decDict[a.di] = { recs: inChOrder, meanInt: meta[ci].mean.map(v => Math.round(v)) };
    } else {
      const m = a.match;
      metaBytes.push(1, a.di & 255, (a.di >> 8) & 255,
        m.qInt[0]&255, (m.qInt[0]>>8)&255, m.qInt[1]&255, (m.qInt[1]>>8)&255, m.qInt[2]&255, (m.qInt[2]>>8)&255,
        m.tInt[0]&255, (m.tInt[0]>>8)&255, m.tInt[1]&255, (m.tInt[1]>>8)&255, m.tInt[2]&255, (m.tInt[2]>>8)&255);
      for (const r of m.resRows) matchRows.push(r);
      // Decode matched chunk purely from decDict[a.di] + (qInt, tInt) + m.resRows
      const Drec = decDict[a.di];
      for (let i = 0; i < K; i++) {
        const dr = Drec.recs[i];
        const vx = dr[0]-Drec.meanInt[0], vy = dr[1]-Drec.meanInt[1], vz = dr[2]-Drec.meanInt[2];
        const px = Math.round(m.Rd[0][0]*vx + m.Rd[0][1]*vy + m.Rd[0][2]*vz) + m.tInt[0];
        const py = Math.round(m.Rd[1][0]*vx + m.Rd[1][1]*vy + m.Rd[1][2]*vz) + m.tInt[1];
        const pz = Math.round(m.Rd[2][0]*vx + m.Rd[2][1]*vy + m.Rd[2][2]*vz) + m.tInt[2];
        const pred = [px, py, pz, ...dr.slice(3)];
        if (bits.length === 8) {
          const u = dr[3]/32767, v = dr[4]/32767, nz = 1 - Math.abs(u) - Math.abs(v);
          let nx = nz < 0 ? (1-Math.abs(v))*Math.sign(u||1) : u, ny = nz < 0 ? (1-Math.abs(u))*Math.sign(v||1) : v;
          const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; const nzz = nz/nl;
          const rnx = m.Rd[0][0]*nx+m.Rd[0][1]*ny+m.Rd[0][2]*nzz, rny = m.Rd[1][0]*nx+m.Rd[1][1]*ny+m.Rd[1][2]*nzz, rnz = m.Rd[2][0]*nx+m.Rd[2][1]*ny+m.Rd[2][2]*nzz;
          const s1 = Math.abs(rnx)+Math.abs(rny)+Math.abs(rnz) || 1;
          let ou = rnx/s1, ov = rny/s1;
          if (rnz < 0) { const aa = ou; ou = (1-Math.abs(ov))*Math.sign(aa||1); ov = (1-Math.abs(aa))*Math.sign(ov||1); }
          pred[3] = Math.round(ou * 32767); pred[4] = Math.round(ov * 32767);
        }
        decAll.push(m.resRows[i].map((z, f) => wrapAdd(pred[f], unzz(z), bits[f], signed[f])));
      }
    }
  }
  verifyMultiset(recs, decAll, 'rigidPatchDict');
  const bytes = deflate(Buffer.from(metaBytes)) + deflate(packPlanes(dictRows, bits)) + (matchRows.length ? deflate(packPlanes(matchRows, bits)) : 0);
  return { total: bytes / N, chunks: M, dictChunks: dictIds.length, matchedChunks, exactMatches };
}

// 4.5 Object/Component-level Rigid Instancing (Precursor scan segments natural components instead of world-axis KD cuts)
function encodeComponentRigidDict(ds, kd, gapDist = 0.15) {
  const { recs, pos, bits, signed, N } = ds;
  // Connected components via kNN edges shorter than gapDist
  const vis = new Uint8Array(N), comps = [];
  for (let i = 0; i < N; i++) {
    if (vis[i]) continue;
    const comp = [], q = [i]; vis[i] = 1;
    while (q.length) {
      const u = q.pop(); comp.push(u);
      const { bestId, bestD } = kd.knn(pos[u*3], pos[u*3+1], pos[u*3+2], 8, u);
      for (let m = 0; m < 8; m++) { const v = bestId[m]; if (v >= 0 && !vis[v] && bestD[m] < gapDist * gapDist) { vis[v] = 1; q.push(v); } }
    }
    comps.push(comp);
  }
  if (comps.length < 2) return null;
  const FLIPS = [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
  const meta = comps.map(ch => {
    const pts = ch.map(i => [recs[i][0], recs[i][1], recs[i][2]]);
    const { mean, evals, R } = pca3(pts);
    const loc = pts.map(p => {
      const dx = p[0]-mean[0], dy = p[1]-mean[1], dz = p[2]-mean[2];
      return [R[0][0]*dx+R[0][1]*dy+R[0][2]*dz, R[1][0]*dx+R[1][1]*dy+R[1][2]*dz, R[2][0]*dx+R[2][1]*dy+R[2][2]*dz];
    });
    const locFlat = new Float64Array(ch.length * 3);
    loc.forEach((p, k) => locFlat.set(p, k * 3));
    return { ch, pts, mean, R, loc, locKd: buildKd(locFlat, ch.length), desc: evals.map(v => Math.sqrt(v)) };
  });
  function matchComp(D, T) {
    if (D.ch.length !== T.ch.length) return null;
    const K = D.ch.length;
    let bestCost = Infinity, bestFlip = 0, bestPerm = null;
    for (let fl = 0; fl < 4; fl++) {
      const s = FLIPS[fl], used = new Uint8Array(K), perm = new Int32Array(K);
      let cost = 0;
      for (let i = 0; i < K; i++) {
        const px = D.loc[i][0]*s[0], py = D.loc[i][1]*s[1], pz = D.loc[i][2]*s[2];
        const { bestId, bestD } = T.locKd.knn(px, py, pz, 8, -1);
        let bj = -1, bd = Infinity;
        for (let m = 0; m < 8; m++) { const j = bestId[m]; if (j >= 0 && !used[j] && bestD[m] < bd) { bd = bestD[m]; bj = j; } }
        if (bj < 0) {
          for (let j = 0; j < K; j++) { if (used[j]) continue; const d = (T.loc[j][0]-px)**2+(T.loc[j][1]-py)**2+(T.loc[j][2]-pz)**2; if (d < bd) { bd = d; bj = j; } }
        }
        used[bj] = 1; perm[i] = bj; cost += Math.sqrt(bd);
      }
      if (cost < bestCost) { bestCost = cost; bestFlip = fl; bestPerm = perm; }
    }
    const s = FLIPS[bestFlip], Rw = [[0,0,0],[0,0,0],[0,0,0]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
      Rw[r][c] = T.R[0][r]*s[0]*D.R[0][c] + T.R[1][r]*s[1]*D.R[1][c] + T.R[2][r]*s[2]*D.R[2][c];
    const tr = Rw[0][0] + Rw[1][1] + Rw[2][2];
    let qx, qy, qz, qw;
    if (tr > 0) { const S = Math.sqrt(tr + 1) * 2; qw = .25*S; qx = (Rw[2][1]-Rw[1][2])/S; qy = (Rw[0][2]-Rw[2][0])/S; qz = (Rw[1][0]-Rw[0][1])/S; }
    else if (Rw[0][0] > Rw[1][1] && Rw[0][0] > Rw[2][2]) { const S = Math.sqrt(1+Rw[0][0]-Rw[1][1]-Rw[2][2])*2; qw=(Rw[2][1]-Rw[1][2])/S; qx=.25*S; qy=(Rw[0][1]+Rw[1][0])/S; qz=(Rw[0][2]+Rw[2][0])/S; }
    else if (Rw[1][1] > Rw[2][2]) { const S = Math.sqrt(1+Rw[1][1]-Rw[0][0]-Rw[2][2])*2; qw=(Rw[0][2]-Rw[2][0])/S; qx=(Rw[0][1]+Rw[1][0])/S; qy=.25*S; qz=(Rw[1][2]+Rw[2][1])/S; }
    else { const S = Math.sqrt(1+Rw[2][2]-Rw[0][0]-Rw[1][1])*2; qw=(Rw[1][0]-Rw[0][1])/S; qx=(Rw[0][2]+Rw[2][0])/S; qy=(Rw[1][2]+Rw[2][1])/S; qz=.25*S; }
    if (qw < 0) { qx=-qx; qy=-qy; qz=-qz; qw=-qw; }
    const qInt = [Math.round(qx*32767), Math.round(qy*32767), Math.round(qz*32767)];
    const dq = qInt.map(v => v / 32767), dqw = Math.sqrt(Math.max(0, 1 - dq[0]**2 - dq[1]**2 - dq[2]**2));
    const [x,y,z] = dq, w = dqw;
    const Rd = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]];
    const tInt = T.mean.map(v => Math.round(v)), dMeanInt = D.mean.map(v => Math.round(v));
    const resRows = new Array(K); let estBits = 0;
    for (let i = 0; i < K; i++) {
      const dr = recs[D.ch[i]], trRec = recs[T.ch[bestPerm[i]]];
      const vx = dr[0]-dMeanInt[0], vy = dr[1]-dMeanInt[1], vz = dr[2]-dMeanInt[2];
      const px = Math.round(Rd[0][0]*vx + Rd[0][1]*vy + Rd[0][2]*vz) + tInt[0];
      const py = Math.round(Rd[1][0]*vx + Rd[1][1]*vy + Rd[1][2]*vz) + tInt[1];
      const pz = Math.round(Rd[2][0]*vx + Rd[2][1]*vy + Rd[2][2]*vz) + tInt[2];
      const pred = [px, py, pz, ...dr.slice(3)];
      if (bits.length === 8) {
        const u = dr[3]/32767, v = dr[4]/32767, nz = 1 - Math.abs(u) - Math.abs(v);
        let nx = nz < 0 ? (1-Math.abs(v))*Math.sign(u||1) : u, ny = nz < 0 ? (1-Math.abs(u))*Math.sign(v||1) : v;
        const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; const nzz = nz/nl;
        const rnx = Rd[0][0]*nx+Rd[0][1]*ny+Rd[0][2]*nzz, rny = Rd[1][0]*nx+Rd[1][1]*ny+Rd[1][2]*nzz, rnz = Rd[2][0]*nx+Rd[2][1]*ny+Rd[2][2]*nzz;
        const s1 = Math.abs(rnx)+Math.abs(rny)+Math.abs(rnz) || 1;
        let ou = rnx/s1, ov = rny/s1;
        if (rnz < 0) { const aa = ou; ou = (1-Math.abs(ov))*Math.sign(aa||1); ov = (1-Math.abs(aa))*Math.sign(ov||1); }
        pred[3] = Math.round(ou * 32767); pred[4] = Math.round(ov * 32767);
      }
      resRows[i] = trRec.map((val, f) => { const d = wrapSub(val, pred[f], bits[f]); const z = zz(d); estBits += z > 0 ? Math.log2(z + 1) + 1 : 1; return z; });
    }
    return { qInt, tInt, Rd, dMeanInt, resRows, estBits, avgDist: bestCost / K };
  }
  const dictIds = [], dictRows = [], matchRows = [], metaBytes = [], decDict = [], decAll = [];
  let matched = 0;
  for (let ci = 0; ci < meta.length; ci++) {
    const T = meta[ci], K = T.ch.length;
    let bestDi = -1, bestM = null, bestBits = Infinity;
    for (let di = 0; di < dictIds.length; di++) {
      const m = matchComp(meta[dictIds[di]], T);
      if (m && m.estBits < bestBits) { bestBits = m.estBits; bestDi = di; bestM = m; }
    }
    if (bestDi >= 0 && bestM.avgDist < 5.0) {
      matched++;
      metaBytes.push(1, bestDi, ...bestM.qInt.flatMap(v => [v&255,(v>>8)&255]), ...bestM.tInt.flatMap(v => [v&255,(v>>8)&255]));
      for (const r of bestM.resRows) matchRows.push(r);
      const Drec = decDict[bestDi];
      for (let i = 0; i < K; i++) {
        const dr = Drec.recs[i];
        const vx = dr[0]-Drec.meanInt[0], vy = dr[1]-Drec.meanInt[1], vz = dr[2]-Drec.meanInt[2];
        const px = Math.round(bestM.Rd[0][0]*vx + bestM.Rd[0][1]*vy + bestM.Rd[0][2]*vz) + bestM.tInt[0];
        const py = Math.round(bestM.Rd[1][0]*vx + bestM.Rd[1][1]*vy + bestM.Rd[1][2]*vz) + bestM.tInt[1];
        const pz = Math.round(bestM.Rd[2][0]*vx + bestM.Rd[2][1]*vy + bestM.Rd[2][2]*vz) + bestM.tInt[2];
        const pred = [px, py, pz, ...dr.slice(3)];
        if (bits.length === 8) {
          const u = dr[3]/32767, v = dr[4]/32767, nz = 1 - Math.abs(u) - Math.abs(v);
          let nx = nz < 0 ? (1-Math.abs(v))*Math.sign(u||1) : u, ny = nz < 0 ? (1-Math.abs(u))*Math.sign(v||1) : v;
          const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; const nzz = nz/nl;
          const rnx = bestM.Rd[0][0]*nx+bestM.Rd[0][1]*ny+bestM.Rd[0][2]*nzz, rny = bestM.Rd[1][0]*nx+bestM.Rd[1][1]*ny+bestM.Rd[1][2]*nzz, rnz = bestM.Rd[2][0]*nx+bestM.Rd[2][1]*ny+bestM.Rd[2][2]*nzz;
          const s1 = Math.abs(rnx)+Math.abs(rny)+Math.abs(rnz) || 1;
          let ou = rnx/s1, ov = rny/s1;
          if (rnz < 0) { const aa = ou; ou = (1-Math.abs(ov))*Math.sign(aa||1); ov = (1-Math.abs(aa))*Math.sign(ov||1); }
          pred[3] = Math.round(ou * 32767); pred[4] = Math.round(ov * 32767);
        }
        decAll.push(bestM.resRows[i].map((z, f) => wrapAdd(pred[f], unzz(z), bits[f], signed[f])));
      }
    } else {
      const di = dictIds.length; dictIds.push(ci);
      const lp = new Float64Array(K * 3); T.ch.forEach((id, k) => { lp[k*3]=pos[id*3]; lp[k*3+1]=pos[id*3+1]; lp[k*3+2]=pos[id*3+2]; });
      const ord = fastWalkIds(lp, Array.from({ length: K }, (_, k) => k), -1);
      const prev = bits.map(() => 0), cur = bits.map(() => 0), inChOrder = new Array(K);
      metaBytes.push(0, K & 255, (K >> 8) & 255);
      for (const k of ord) {
        const r = recs[T.ch[k]];
        const row = r.map((v, f) => { const d = wrapSub(v, prev[f], bits[f]); prev[f] = v; return zz(d); });
        dictRows.push(row);
        const decR = row.map((z, f) => cur[f] = wrapAdd(cur[f], unzz(z), bits[f], signed[f]));
        inChOrder[k] = decR; decAll.push(decR);
      }
      decDict[di] = { recs: inChOrder, meanInt: T.mean.map(v => Math.round(v)) };
    }
  }
  verifyMultiset(recs, decAll, 'componentRigidDict');
  const bytes = deflate(Buffer.from(metaBytes)) + deflate(packPlanes(dictRows, bits)) + (matchRows.length ? deflate(packPlanes(matchRows, bits)) : 0);
  return { total: bytes / N, comps: comps.length, matched };
}

// ============================================================ 6. Run all datasets & print markdown table
const datasets = [
  makePacketSet('sphere (12k pkts)', sphereShape, 11),
  makePacketSet('cube (12k pkts)', cubeShape, 11),
  makePacketSet('knot (12k pkts)', knotShape, 11),
  makeArchSet(11),
];
const skull = loadSplatSet('gs_Skull.splat', 32768);
if (skull) datasets.push(skull);

console.log('| Dataset | Raw B | 1 Global Ref | 3D Hilbert | One Thread | Anchor Hub (C=32) | MST Tree (res+topo) | Anchor PCA+Haar | Anchor PCA+Chain | Rigid Patch Dict (matched/tot) |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|');

for (const ds of datasets) {
  const t0 = Date.now();
  const kd = buildKd(ds.pos, ds.N);
  const allIds = Array.from({ length: ds.N }, (_, i) => i);
  const threadOrd = fastWalkIds(ds.pos, allIds, -1);
  const qPos = new Uint16Array(ds.N * 3);
  for (let i = 0; i < ds.N; i++) { qPos[i*3] = ds.recs[i][0]; qPos[i*3+1] = ds.recs[i][1]; qPos[i*3+2] = ds.recs[i][2]; }
  const hilbOrd = hilbertOrder(qPos, ds.N, 16);

  const bGlob = encodeGlobalRef(ds);
  const bHilb = encodeChain(ds, hilbOrd);
  const bThread = encodeChain(ds, threadOrd);
  const bHub = encodeAnchorHubSpoke(ds, 32);
  const bMst = encodeMST(ds, kd, 24);
  const bSpec = encodeAnchorSpectral(ds, 64);
  const bDict = encodeRigidPatchDict(ds, 32);
  const bComp = ds.name.startsWith('arch') ? encodeComponentRigidDict(ds, kd, 0.15) : null;

  console.log(`| ${ds.name} | ${ds.rawBytes} | ${bGlob.toFixed(2)} | ${bHilb.toFixed(2)} | **${bThread.toFixed(2)}** | ${bHub.total.toFixed(2)} | **${bMst.total.toFixed(2)}** (${bMst.resid.toFixed(2)}+${bMst.topo.toFixed(2)}) | ${bSpec.haar.toFixed(2)} | ${bSpec.rotChain.toFixed(2)} | **${bDict.total.toFixed(2)}** (${bDict.matchedChunks}/${bDict.chunks})${bComp ? ` / comp **${bComp.total.toFixed(2)}** (${bComp.matched}/${bComp.comps})` : ''} |`);
  console.error(`  ${ds.name} done in ${Date.now() - t0} ms (all 7 codecs lossless-verified)`);
}
