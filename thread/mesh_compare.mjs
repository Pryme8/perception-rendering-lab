// Does thread order help ordinary triangle meshes?   node thread/mesh_compare.mjs
// Each mesh: positions on a 14-bit grid, normals as two signed bytes (octahedral), triangles as 32-bit indices.
// Sizes are whole-mesh bytes (vertices + triangles), shown per vertex. meshoptimizer is lossless on these integers;
// Draco is given the same grid positions with 14-bit position and 8-bit normal quantisation.
// The meshes are MADE here (a bumpy sphere, a knot tube): very regular, no UV seams, no hard edges, one material.
import zlib from 'node:zlib';
import draco3d from 'draco3d';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;
await MeshoptEncoder.ready; await MeshoptDecoder.ready;
const enc = await draco3d.createEncoderModule({});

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

// ---------- meshes
function bumpySphere(level) {
  let V = [], F = []; const t = (1 + Math.sqrt(5)) / 2;
  for (const [a, b] of [[-1, t], [1, t], [-1, -t], [1, -t]]) V.push([a, b, 0], [0, a, b], [b, 0, a]);
  V = [[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]];
  F = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]];
  for (let l = 0; l < level; l++) { const mids = new Map(), G = [];
    const mid = (a, b) => { const k = a < b ? a * 4194304 + b : b * 4194304 + a; if (!mids.has(k)) { mids.set(k, V.length); V.push(V[a].map((v, i) => (v + V[b][i]) / 2)); } return mids.get(k); };
    for (const [a, b, c] of F) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); G.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); } F = G; }
  const P = V.map(v => { const l = Math.hypot(...v), n = v.map(x => x / l), r = 1 + .12 * Math.sin(7 * n[0] + 3 * n[1]) * Math.cos(5 * n[2]) + .05 * Math.sin(23 * n[1] * n[0] + 11 * n[2]); return n.map(x => x * r); });
  return finish(`Bumpy sphere, ${P.length} vertices, ${F.length} triangles`, P, F);
}
function knotTube(U, W) {
  const R = .72, r = .25, tube = .17, P = [], F = [];
  const curve = t => { const q = R + r * Math.cos(3 * t); return [q * Math.cos(2 * t), q * Math.sin(2 * t), r * Math.sin(3 * t) * 1.3]; };
  const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); }, cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  for (let i = 0; i < U; i++) for (let j = 0; j < W; j++) { const tt = 2 * Math.PI * i / U, a = 2 * Math.PI * j / W, c = curve(tt), d = curve(tt + 1e-4), e = curve(tt - 1e-4), T = unit(d.map((v, k) => v - e[k]));
    const B = unit(cross(T, [c[0], c[1], 0])), M = cross(B, T); P.push(c.map((v, k) => v + tube * (M[k] * Math.cos(a) + B[k] * Math.sin(a)))); }
  for (let i = 0; i < U; i++) for (let j = 0; j < W; j++) { const a = i * W + j, b = ((i + 1) % U) * W + j, c = ((i + 1) % U) * W + (j + 1) % W, d = i * W + (j + 1) % W; F.push([a, b, c], [a, c, d]); }
  return finish(`Knot tube, ${P.length} vertices, ${F.length} triangles`, P, F);
}
function finish(name, P, F) {   // smooth normals, 14-bit positions, octahedral byte normals; vertex order is then shuffled so no pipeline inherits a lucky order
  const n = P.length, N = P.map(() => [0, 0, 0]);
  for (const [a, b, c] of F) { const u = P[b].map((v, k) => v - P[a][k]), w = P[c].map((v, k) => v - P[a][k]), x = [u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]]; for (const i of [a, b, c]) for (let k = 0; k < 3; k++) N[i][k] += x[k]; }
  let lo = Infinity, hi = -Infinity; for (const p of P) for (const v of p) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  let s = 12345; const rnd = () => (s = Math.imul(s, 1103515245) + 12345 | 0, (s >>> 8) / 2 ** 24), perm = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = rnd() * (i + 1) | 0; [perm[i], perm[j]] = [perm[j], perm[i]]; }   // perm[new] = old
  const inv = new Uint32Array(n); perm.forEach((o, i) => inv[o] = i);
  const q = new Uint16Array(n * 3), oct = new Int8Array(n * 2), nf = new Float32Array(n * 3);
  perm.forEach((o, i) => { for (let k = 0; k < 3; k++) q[i*3+k] = Math.round((P[o][k] - lo) / (hi - lo) * 16383);
    const l = Math.hypot(...N[o]), m = N[o].map(v => v / l); nf.set(m, i * 3); const a = Math.abs(m[0]) + Math.abs(m[1]) + Math.abs(m[2]); let x = m[0] / a, y = m[1] / a;
    if (m[2] < 0) { const ox = x; x = (1 - Math.abs(y)) * Math.sign(ox || 1); y = (1 - Math.abs(ox)) * Math.sign(y || 1); } oct[i*2] = Math.round(x * 127); oct[i*2+1] = Math.round(y * 127); });
  const idx = new Uint32Array(F.length * 3); F.forEach((f, i) => f.forEach((v, k) => idx[i*3+k] = inv[v]));
  return { name, n, q, oct, nf, idx };
}

// ---------- pieces
function vbytes(M, order) {   // 8-byte records in the given vertex order
  const rec = new Uint8Array(M.n * 8), dv = new DataView(rec.buffer);
  order.forEach((o, i) => { for (let k = 0; k < 3; k++) dv.setUint16(i * 8 + k * 2, M.q[o*3+k], true); dv.setInt8(i * 8 + 6, M.oct[o*2]); dv.setInt8(i * 8 + 7, M.oct[o*2+1]); });
  return rec;
}
const rankOf = order => { const r = new Uint32Array(order.length); order.forEach((o, i) => r[o] = i); return r; };
function measure(M, order, idx) {   // idx already speaks the new vertex numbers
  const rec = vbytes(M, order), ev = MeshoptEncoder.encodeVertexBuffer(rec, M.n, 8), ei = MeshoptEncoder.encodeIndexBuffer(new Uint8Array(idx.buffer, idx.byteOffset, idx.byteLength), idx.length, 4);
  const back = new Uint8Array(rec.length); MeshoptDecoder.decodeVertexBuffer(back, M.n, 8, ev); if (!back.every((v, i) => v === rec[i])) throw new Error('vertex round trip failed');
  const bi = new Uint8Array(idx.byteLength); MeshoptDecoder.decodeIndexBuffer(bi, idx.length, 4, ei); const bj = new Uint32Array(bi.buffer);   // the index codec may rotate a triangle's corners; winding and order are kept
  for (let f = 0; f < idx.length; f += 3) { const [a, b, c] = idx.subarray(f, f + 3), [x, y, z] = bj.subarray(f, f + 3);
    if (!((a === x && b === y && c === z) || (a === y && b === z && c === x) || (a === z && b === x && c === y))) throw new Error('index round trip failed'); }
  return { v: ev.length, i: ei.length, vd: deflate(ev), id: deflate(ei) };
}
function firstUse(idx, n) {   // vertex order = order of first appearance in the triangle list
  const seen = new Int32Array(n).fill(-1), order = []; for (const v of idx) if (seen[v] < 0) { seen[v] = order.length; order.push(v); }
  for (let v = 0; v < n; v++) if (seen[v] < 0) { seen[v] = order.length; order.push(v); }
  return order;
}
const remapIdx = (idx, rank) => Uint32Array.from(idx, v => rank[v]);
function dracoMesh(M) {
  const b = new enc.MeshBuilder(), mesh = new enc.Mesh(), e = new enc.Encoder(), out = new enc.DracoInt8Array(), pf = Float32Array.from(M.q);
  b.AddFacesToMesh(mesh, M.idx.length / 3, M.idx); b.AddFloatAttributeToMesh(mesh, enc.POSITION, M.n, 3, pf); b.AddFloatAttributeToMesh(mesh, enc.NORMAL, M.n, 3, M.nf);
  e.SetEncodingMethod(enc.MESH_EDGEBREAKER_ENCODING); e.SetAttributeQuantization(enc.POSITION, 14); e.SetAttributeQuantization(enc.NORMAL, 8); e.SetSpeedOptions(0, 0);
  return e.EncodeMeshToDracoBuffer(mesh, out);
}

// ---------- run
for (const M of [bumpySphere(6), bumpySphere(7), knotTube(1200, 64)]) {
  const tris = M.idx.length / 3, rows = {}, ids = Array.from({ length: M.n }, (_, i) => i);
  const add = (name, r) => { rows[name] = r; };
  add('shuffled vertices, triangles as made (no ordering at all)', measure(M, ids, M.idx));
  // meshoptimizer as normally used: triangles ordered for the vertex cache, vertices in order of first use
  const mi = M.idx.slice(), [remap] = MeshoptEncoder.reorderMesh(mi, true, false), mo = new Array(M.n); remap.forEach((nw, old) => { if (nw !== 0xffffffff) mo[nw] = old; });
  add('meshoptimizer as normally used', measure(M, mo, mi));
  // thread through the vertices
  const t0 = Date.now(), th = threadOrder(M.q, M.n), tT = Date.now() - t0, rk = rankOf(th);
  const triCache = new Uint32Array(mi.length); for (let i = 0; i < mi.length; i++) triCache[i] = rk[mo[mi[i]]];
  add('vertices on one thread, triangles in meshoptimizer order', measure(M, th, triCache));
  const T = []; for (let i = 0; i < tris; i++) { let f = [rk[M.idx[i*3]], rk[M.idx[i*3+1]], rk[M.idx[i*3+2]]]; while (f[0] > f[1] || f[0] > f[2]) f = [f[1], f[2], f[0]]; T.push(f); }
  T.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  add('vertices on one thread, triangles sorted along it', measure(M, th, Uint32Array.from(T.flat())));
  // thread through the triangles (their centres), vertices in order of first use
  const cq = new Uint16Array(tris * 3); for (let i = 0; i < tris; i++) for (let k = 0; k < 3; k++) cq[i*3+k] = (M.q[M.idx[i*3]*3+k] + M.q[M.idx[i*3+1]*3+k] + M.q[M.idx[i*3+2]*3+k]) / 3;
  const tt = threadOrder(cq, tris), ti = new Uint32Array(tris * 3); tt.forEach((f, i) => ti.set(M.idx.subarray(f * 3, f * 3 + 3), i * 3));
  const fo = firstUse(ti, M.n); add('triangles on one thread, vertices by first use', measure(M, fo, remapIdx(ti, rankOf(fo))));
  const dr = dracoMesh(M);
  console.log(`\n${M.name}; raw ${8 * M.n + 12 * tris} bytes (${(8 + 12 * tris / M.n).toFixed(1)} a vertex); thread took ${tT} ms`);
  console.log('    total  +deflate   vertices  triangles   (bytes a vertex; vertices and triangles are the +deflate parts)');
  for (const [k, r] of Object.entries(rows)) console.log(`   ${((r.v + r.i) / M.n).toFixed(2).padStart(6)}  ${((r.vd + r.id) / M.n).toFixed(2).padStart(6)}     ${(r.vd / M.n).toFixed(2).padStart(6)}     ${(r.id / M.n).toFixed(2).padStart(6)}   ${k}`);
  console.log(`   ${(dr / M.n).toFixed(2).padStart(6)}                                  Draco mesh mode (edgebreaker; orders everything itself)`);
}
