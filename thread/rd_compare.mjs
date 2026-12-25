// Rate against error: RSI5 against Draco allowed to quantise.
//
// subdiv_compress.mjs compares RSI5 with Draco storing 16-bit points exactly. That is not like for like: RSI5 picks its
// own sample positions. Here every method is judged the same way: it is given the SURFACE, it writes a file, the file is
// decoded to oriented, coloured points, and we measure
//   bytes        the whole file
//   surface err  RMS distance of the decoded points from the true surface, percent of the shape's radius (FIT)
//   normal err   RMS angle between a decoded normal and the true normal there, degrees
// Draco gets its normal settings: float positions and normals as POSITION / NORMAL attributes with
// SetAttributeQuantization, so its own prediction schemes apply (parallelogram and geometric-normal prediction in mesh
// mode). The earlier table fed it pre-quantised integers with normals as a GENERIC attribute, which switches those off.
//   Draco KD    a Poisson-disc sampling of the surface with the same number of points as RSI5, kd-tree mode
//   Draco mesh  a triangle mesh of the surface with about the same number of vertices, Edgebreaker mode
// Run: node thread/rd_compare.mjs
import fs from 'node:fs';
import { createLazPerf } from 'laz-perf';
import { encodeIco, encodeGrid, decode as decodeBaseline } from './resample_baseline.mjs';
import { loadScans, gpcc, tmc3Path } from './scan_cases.mjs';
process.env.RSI5_NO_RUN = '1';
const S = await import('./subdiv_compress.mjs');
const { cases, buildPoissonBase, octEncI16, octDecI16, toU8Col, dracoEncMod: E, dracoDecMod: D, FIT } = S;
const { fastWalkIds } = await import('./fast_thread.mjs');
const { initSubdivWasm, encodePacketsSubdivWasm, decodePacketsSubdivWasm, decodePacketsSubdivCARC } = await import('./packet_carc.mjs');
await initSubdivWasm();

const deg = 180 / Math.PI;

// ---- nearest original sample to a decoded point (Draco reorders points), by hash grid
function matcher(pos, n, cell) {
  const inv = 1 / cell, map = new Map(), key = (a, b, c) => (a * 73856093) ^ (b * 19349663) ^ (c * 83492791);
  for (let i = 0; i < n; i++) { const k = key(Math.floor(pos[i*3]*inv), Math.floor(pos[i*3+1]*inv), Math.floor(pos[i*3+2]*inv)); (map.get(k) ?? map.set(k, []).get(k)).push(i); }
  return (x, y, z) => { const cx = Math.floor(x*inv), cy = Math.floor(y*inv), cz = Math.floor(z*inv); let best = -1, bd = Infinity;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const l = map.get(key(cx+dx, cy+dy, cz+dz)); if (!l) continue;
      for (const i of l) { const d = (x-pos[i*3])**2 + (y-pos[i*3+1])**2 + (z-pos[i*3+2])**2; if (d < bd) { bd = d; best = i; } } }
    return best; };
}

// ---- error of a decoded set of oriented points against the surface. trueNormal(x,y,z) or a matched original normal.
function errors(surf, n, P, N, origPos, origNor, cell) {
  const find = surf.isMesh ? matcher(origPos, origPos.length / 3, cell) : null;
  let s2 = 0, a2 = 0, na = 0, worst = 0;
  for (let i = 0; i < n; i++) {
    const x = P[i*3], y = P[i*3+1], z = P[i*3+2]; let nx = N[i*3], ny = N[i*3+1], nz = N[i*3+2]; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const e = surf.isMesh ? surf.pointErr(x, y, z, nx, ny, nz) : Math.abs(surf.sdf(x, y, z)); s2 += e * e; worst = Math.max(worst, e);
    let t; if (surf.isMesh) { const j = find(x, y, z); if (j < 0) continue; t = [origNor[j*3], origNor[j*3+1], origNor[j*3+2]]; } else t = surf.normal(x, y, z);
    const d = Math.max(-1, Math.min(1, nx*t[0] + ny*t[1] + nz*t[2])); a2 += Math.acos(d) ** 2; na++;
  }
  let gap = NaN;
  if (origPos) { const cg = Math.sqrt(surf.area / n) * 2, near = matcher(P, n, cg), M = origPos.length / 3, st = Math.max(1, Math.floor(M / 50000)); let g2 = 0, cnt = 0;
    for (let i = 0; i < M; i += st) { const j = near(origPos[i*3], origPos[i*3+1], origPos[i*3+2]), d = j < 0 ? cg : Math.hypot(origPos[i*3] - P[j*3], origPos[i*3+1] - P[j*3+1], origPos[i*3+2] - P[j*3+2]); g2 += d * d; cnt++; }
    gap = Math.sqrt(g2 / cnt) / FIT * 100; }
  return { gap, surf: Math.sqrt(s2 / n) / FIT * 100, max: worst / FIT * 100, nor: Math.sqrt(a2 / Math.max(1, na)) * deg };
}

// ---- two-sided surface error (after Metro / Khodakovsky et al. 2000; recipe in thread/METRO_MEASURE.md) -------------------
// forward  = RMS distance from the reconstruction to the original mesh T
// backward = RMS distance from samples of T to the reconstruction
// two-sided = max of the two, reported in 1e-4 of T's bounding-box diagonal.
// A decoded mesh (Draco) is its own reconstruction. A decoded point set has no faces, so its reconstruction is a moving-least-squares
// surface through the decoded POSITIONS only: for a sample q of T, the 16 nearest decoded points, a plane through them by PCA, and a
// weighted quadric height over that plane, evaluated under q. Decoded normals are not used. Where fewer than six decoded points lie
// within three sample spacings, the distance to the nearest point (or the search radius) is charged, so holes count.
function eigSmallest(c) { // unit eigenvector of the smallest eigenvalue of a symmetric 3x3 [xx,xy,xz,yy,yz,zz], by Jacobi rotations
  const a = [[c[0], c[1], c[2]], [c[1], c[3], c[4]], [c[2], c[4], c[5]]], v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 8; sweep++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) { if (Math.abs(a[p][q]) < 1e-300) continue;
    const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
    for (let k = 0; k < 3; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = cs * akp - sn * akq; a[k][q] = sn * akp + cs * akq; }
    for (let k = 0; k < 3; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = cs * apk - sn * aqk; a[q][k] = sn * apk + cs * aqk; }
    for (let k = 0; k < 3; k++) { const vkp = v[k][p], vkq = v[k][q]; v[k][p] = cs * vkp - sn * vkq; v[k][q] = sn * vkp + cs * vkq; } }
  let m = 0; if (a[1][1] < a[m][m]) m = 1; if (a[2][2] < a[m][m]) m = 2; return [v[0][m], v[1][m], v[2][m]];
}
function solve6(A, b) { // Gaussian elimination with partial pivoting; null if singular
  for (let i = 0; i < 6; i++) { let piv = i; for (let r = i + 1; r < 6; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r; if (Math.abs(A[piv][i]) < 1e-14) return null;
    [A[i], A[piv]] = [A[piv], A[i]]; [b[i], b[piv]] = [b[piv], b[i]];
    for (let r = i + 1; r < 6; r++) { const f = A[r][i] / A[i][i]; for (let k = i; k < 6; k++) A[r][k] -= f * A[i][k]; b[r] -= f * b[i]; } }
  const x = new Array(6); for (let i = 5; i >= 0; i--) { let t = b[i]; for (let k = i + 1; k < 6; k++) t -= A[i][k] * x[k]; x[i] = t / A[i][i]; } return x;
}
// Backward distance for a point set, two reconstructions, both from decoded POSITIONS only:
//  lin    piecewise linear: the neighbours of a sample q of T are projected on q's tangent plane, the Delaunay triangle of those
//         projections that contains q is found, and the distance is the height of that triangle over q. It interpolates, so it
//         cannot overshoot, and it is the same kind of surface a mesh codec is scored on. This is the one used for the two-sided value.
//  smooth a weighted quadric through the same neighbours (kinder to points on smooth parts, but it can oscillate; reported beside lin).
// Neighbours are the 12 nearest decoded points that lie on q's own sheet: within a slab |h| <= sp + 0.6 |t| around q's tangent plane
// (h along the reference normal at q, t across it), so the far side of a thin part is not mixed in. The reference normal is used only
// for this selection and the projection, the same for every codec. Where q is outside the hull of its neighbours or has fewer than
// three, the distance to the nearest decoded point (or the search radius) is charged and counted as open.
function mlsBackward(P, n, area, oP, oN, maxSamples = 100000) {
  const sp = Math.sqrt(area / n), cg = sp * 3, inv = 1 / cg, map = new Map(), key = (a, b, c) => (a * 73856093) ^ (b * 19349663) ^ (c * 83492791);
  for (let i = 0; i < n; i++) { const k = key(Math.floor(P[i*3]*inv), Math.floor(P[i*3+1]*inv), Math.floor(P[i*3+2]*inv)); (map.get(k) ?? map.set(k, []).get(k)).push(i); }
  const M = oP.length / 3, st = Math.max(1, Math.floor(M / maxSamples)), K = 12; let sL = 0, sS = 0, cnt = 0, open = 0; const cand = [];
  for (let i = 0; i < M; i += st) { const qx = oP[i*3], qy = oP[i*3+1], qz = oP[i*3+2]; let nx = oN[i*3], ny = oN[i*3+1], nz = oN[i*3+2]; const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    const cx = Math.floor(qx*inv), cy = Math.floor(qy*inv), cz = Math.floor(qz*inv); cand.length = 0; let dNear = cg;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const l = map.get(key(cx+dx, cy+dy, cz+dz)); if (!l) continue;
      for (const j of l) { const x = P[j*3]-qx, y = P[j*3+1]-qy, z = P[j*3+2]-qz, d2 = x*x + y*y + z*z; if (d2 > cg * cg) continue; if (d2 < dNear * dNear) dNear = Math.sqrt(d2);
        const h = x*nx + y*ny + z*nz, t = Math.sqrt(Math.max(0, d2 - h*h)); if (Math.abs(h) <= sp + 0.6 * t) cand.push([d2, x, y, z, h]); } }
    cnt++;
    if (cand.length < 3) { sL += dNear * dNear; sS += dNear * dNear; open++; continue; }
    cand.sort((a, b) => a[0] - b[0]); const k = Math.min(K, cand.length);
    const ax = Math.abs(nx) < 0.9 ? [1, 0, 0] : [0, 1, 0]; let ux = ax[1]*nz - ax[2]*ny, uy = ax[2]*nx - ax[0]*nz, uz = ax[0]*ny - ax[1]*nx; const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul;
    const vx = ny*uz - nz*uy, vy = nz*ux - nx*uz, vz = nx*uy - ny*ux, U = new Float64Array(k), V = new Float64Array(k), H = new Float64Array(k);
    for (let t = 0; t < k; t++) { const c = cand[t]; U[t] = c[1]*ux + c[2]*uy + c[3]*uz; V[t] = c[1]*vx + c[2]*vy + c[3]*vz; H[t] = c[4]; }
    // the Delaunay triangle of the projections that contains the origin
    let dl = -1;
    search: for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) for (let c = b + 1; c < k; c++) {
      const det = (U[b]-U[a]) * (V[c]-V[a]) - (U[c]-U[a]) * (V[b]-V[a]); if (Math.abs(det) < 1e-300) continue;
      const wb = ((0-U[a]) * (V[c]-V[a]) - (U[c]-U[a]) * (0-V[a])) / det, wc = ((U[b]-U[a]) * (0-V[a]) - (0-U[a]) * (V[b]-V[a])) / det, wa = 1 - wb - wc;
      if (wa < -1e-9 || wb < -1e-9 || wc < -1e-9) continue;
      const a2 = U[a]*U[a] + V[a]*V[a], b2 = U[b]*U[b] + V[b]*V[b], c2 = U[c]*U[c] + V[c]*V[c], dd = 2 * (U[a]*(V[b]-V[c]) + U[b]*(V[c]-V[a]) + U[c]*(V[a]-V[b]));
      const ox = (a2*(V[b]-V[c]) + b2*(V[c]-V[a]) + c2*(V[a]-V[b])) / dd, oy = (a2*(U[c]-U[b]) + b2*(U[a]-U[c]) + c2*(U[b]-U[a])) / dd, r2 = (U[a]-ox)**2 + (V[a]-oy)**2;
      let empty = true; for (let e = 0; e < k; e++) { if (e === a || e === b || e === c) continue; if ((U[e]-ox)**2 + (V[e]-oy)**2 < r2 * (1 - 1e-9)) { empty = false; break; } }
      if (empty) { dl = Math.abs(wa*H[a] + wb*H[b] + wc*H[c]); break search; } }
    if (dl < 0) { sL += dNear * dNear; sS += dNear * dNear; open++; continue; }
    sL += dl * dl;
    // smooth: weighted quadric height over the tangent plane, evaluated at q
    let ds = dl;
    if (k >= 6) { const h2 = Math.max(cand[k-1][0], 1e-30) * 0.5, A = Array.from({ length: 6 }, () => new Array(6).fill(0)), bb = new Array(6).fill(0);
      for (let t = 0; t < k; t++) { const w = Math.exp(-cand[t][0] / h2), f = [1, U[t], V[t], U[t]*U[t], U[t]*V[t], V[t]*V[t]]; for (let r = 0; r < 6; r++) { bb[r] += w * f[r] * H[t]; for (let c2 = 0; c2 < 6; c2++) A[r][c2] += w * f[r] * f[c2]; } }
      const sol = solve6(A, bb); if (sol && Number.isFinite(sol[0])) ds = Math.abs(sol[0]); }
    sS += ds * ds; }
  return { rms: Math.sqrt(sL / cnt), smooth: Math.sqrt(sS / cnt), holes: open / cnt };
}
// r: a decoded result { n, P, [tris, nT] }. T: the original mesh surface (wrapMeshSurf) with its dense samples oP, oN.
function twoSided(T, r, oP, oN, fwdPts) {
  const D = T.bboxDiag, u = v => v / D * 1e4; let fwd, bwd, holes = 0, miss = 0, smooth = null; const m0 = T.misses || 0;
  if (r.tris) { // mesh reconstruction: sample its faces, and query T's samples against it
    const R = wrapMeshSurf('recon', { pos: Float64Array.from(r.P), nor: new Float64Array(r.n * 3).fill(1), col: new Float64Array(r.n * 3), tris: r.tris, nT: r.nT, nV: r.n }, T.gridN);
    let sd = 7; const rnd = () => (sd = Math.imul(sd ^ sd >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((sd ^ sd >>> 13) >>> 0) / 2 ** 32); let f2 = 0; const NS = 100000;
    for (let i = 0; i < NS; i++) { const q = R.sampleWithAttrs(rnd), e = T.pointErr(q.p[0], q.p[1], q.p[2], q.n[0], q.n[1], q.n[2]); f2 += e * e; } fwd = Math.sqrt(f2 / NS);
    const M = oP.length / 3, st = Math.max(1, Math.floor(M / 100000)); let b2 = 0, cnt = 0;
    for (let i = 0; i < M; i += st) { const e = R.pointErr(oP[i*3], oP[i*3+1], oP[i*3+2], oN[i*3], oN[i*3+1], oN[i*3+2]); b2 += e * e; cnt++; } bwd = Math.sqrt(b2 / cnt); miss = ((R.misses || 0) + (T.misses || 0) - m0) / (NS + cnt);
  } else { fwd = fwdPts; const b = mlsBackward(r.P, r.n, T.area, oP, oN); bwd = b.rms; holes = b.holes; smooth = b.smooth; }
  return { fwd: u(fwd), bwd: u(bwd), l2: u(Math.max(fwd, bwd)), holes, miss, smooth: smooth == null ? null : u(Math.max(fwd, smooth)) };
}

function readAttr(dec, geo, type, n, comps) {
  const id = dec.GetAttributeId(geo, type), at = dec.GetAttribute(geo, id), arr = new D.DracoFloat32Array();
  dec.GetAttributeFloatForAllPoints(geo, at, arr); const out = new Float32Array(n * comps); for (let i = 0; i < n * comps; i++) out[i] = arr.GetValue(i);
  D.destroy(arr); return out;
}
function finish(enc, len, out) { const bytes = new Int8Array(len); for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i); E.destroy(out); E.destroy(enc); return bytes; }

function dracoKD(pos, nor, col, n, qp, qn) {
  const enc = new E.Encoder(), b = new E.PointCloudBuilder(), pc = new E.PointCloud();
  b.AddFloatAttribute(pc, E.POSITION, n, 3, pos); b.AddFloatAttribute(pc, E.NORMAL, n, 3, nor); b.AddUInt8Attribute(pc, E.COLOR, n, 3, col);
  enc.SetEncodingMethod(1); enc.SetSpeedOptions(0, 0); enc.SetAttributeQuantization(E.POSITION, qp); enc.SetAttributeQuantization(E.NORMAL, qn);
  const out = new E.DracoInt8Array(), len = enc.EncodePointCloudToDracoBuffer(pc, false, out); E.destroy(pc); E.destroy(b);
  const bytes = finish(enc, len, out), dec = new D.Decoder(), buf = new D.DecoderBuffer(), g = new D.PointCloud(); buf.Init(bytes, len);
  const td0 = performance.now();
  if (!dec.DecodeBufferToPointCloud(buf, g).ok() || g.num_points() !== n) throw new Error('Draco KD decode failed');
  const decMs = performance.now() - td0;
  const r = { bytes: len, n, decMs, P: readAttr(dec, g, D.POSITION, n, 3), N: readAttr(dec, g, D.NORMAL, n, 3) }; D.destroy(g); D.destroy(buf); D.destroy(dec); return r;
}
function dracoMesh(m, qp, qn, noNor = false) {
  const enc = new E.Encoder(), b = new E.MeshBuilder(), g0 = new E.Mesh(), col = new Uint8Array(m.nV * 3); for (let i = 0; i < m.nV * 3; i++) col[i] = toU8Col(m.col[i]);
  b.AddFacesToMesh(g0, m.nT, m.tris); b.AddFloatAttribute(g0, E.POSITION, m.nV, 3, Float32Array.from(m.pos)); if (!noNor) b.AddFloatAttribute(g0, E.NORMAL, m.nV, 3, Float32Array.from(m.nor)); b.AddUInt8Attribute(g0, E.COLOR, m.nV, 3, col);
  enc.SetEncodingMethod(E.MESH_EDGEBREAKER_ENCODING); enc.SetSpeedOptions(0, 0); enc.SetAttributeQuantization(E.POSITION, qp); if (!noNor) enc.SetAttributeQuantization(E.NORMAL, qn);
  const out = new E.DracoInt8Array(), len = enc.EncodeMeshToDracoBuffer(g0, out); E.destroy(g0); E.destroy(b);
  const bytes = finish(enc, len, out), dec = new D.Decoder(), buf = new D.DecoderBuffer(), g = new D.Mesh(); buf.Init(bytes, len);
  const td0 = performance.now();
  if (!dec.DecodeBufferToMesh(buf, g).ok() || g.num_faces() !== m.nT) throw new Error('Draco mesh decode failed');
  const decMs = performance.now() - td0;
  const n = g.num_points(), P = readAttr(dec, g, D.POSITION, n, 3); let N;
  const dTris = new Uint32Array(m.nT * 3); { const ib = new D.DracoInt32Array(); for (let f = 0; f < m.nT; f++) { dec.GetFaceFromMesh(g, f, ib); dTris[f*3] = ib.GetValue(0); dTris[f*3+1] = ib.GetValue(1); dTris[f*3+2] = ib.GetValue(2); } D.destroy(ib); }
  if (!noNor) N = readAttr(dec, g, D.NORMAL, n, 3);
  else { N = new Float32Array(n * 3); const ia = new D.DracoInt32Array();          // area-weighted vertex normals of the decoded mesh
    for (let f = 0; f < m.nT; f++) { dec.GetFaceFromMesh(g, f, ia); const a = ia.GetValue(0) * 3, b2 = ia.GetValue(1) * 3, c2 = ia.GetValue(2) * 3;
      const ux = P[b2] - P[a], uy = P[b2+1] - P[a+1], uz = P[b2+2] - P[a+2], vx = P[c2] - P[a], vy = P[c2+1] - P[a+1], vz = P[c2+2] - P[a+2], nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
      for (const k of [a, b2, c2]) { N[k] += nx; N[k+1] += ny; N[k+2] += nz; } }
    D.destroy(ia);
    // winding convention is a property of the input (one bit): flip if the input's triangles face against its normals
    let sg = 0; for (let f = 0; f < m.nT; f += 7) { const a = m.tris[f*3] * 3, b2 = m.tris[f*3+1] * 3, c2 = m.tris[f*3+2] * 3, ux = m.pos[b2] - m.pos[a], uy = m.pos[b2+1] - m.pos[a+1], uz = m.pos[b2+2] - m.pos[a+2], vx = m.pos[c2] - m.pos[a], vy = m.pos[c2+1] - m.pos[a+1], vz = m.pos[c2+2] - m.pos[a+2];
      sg += (uy*vz - uz*vy) * m.nor[a] + (uz*vx - ux*vz) * m.nor[a+1] + (ux*vy - uy*vx) * m.nor[a+2]; }
    if (sg < 0) for (let i = 0; i < N.length; i++) N[i] = -N[i]; }
  const r = { bytes: len, n, decMs, P, N, tris: dTris, nT: m.nT }; D.destroy(g); D.destroy(buf); D.destroy(dec); return r;
}

function rsi5(c, posBits = 16, norBits = 16, fast = false, v2 = false, extra = {}) {
  const { surf, target, lv0 } = c, base0 = buildPoissonBase(surf, lv0, 11), ord = fastWalkIds(base0.posF, Array.from({ length: base0.n }, (_, i) => i), -1);
  const lv0Recs = new Int32Array(base0.n * 8); for (let k = 0; k < base0.n; k++) lv0Recs.set(base0.recs.subarray(ord[k]*8, ord[k]*8 + 8), k * 8);
  const origin = [surf.x0, surf.y0, surf.z0];
  const snapFn = (ax, bAx, cAx, bQ, cQ, predQ, maxQ, parN) => {
    const bW = origin[bAx] + bQ / 65535 * surf.span, cW = origin[cAx] + cQ / 65535 * surf.span;
    const hit = surf.snapExact(ax, bAx, cAx, bW, cW, origin[ax] + predQ / 65535 * surf.span, maxQ / 65535 * surf.span, parN); if (!hit) return null;
    const axQ = Math.max(0, Math.min(65535, Math.round((hit.p[ax] - origin[ax]) / surf.span * 65535))); let nE, cE;
    if (surf.isMesh) { nE = hit.n; cE = hit.col; } else { const q = [0, 0, 0]; q[bAx] = bW; q[cAx] = cW; q[ax] = origin[ax] + axQ / 65535 * surf.span; nE = surf.normal(q[0], q[1], q[2]); cE = surf.color(q[0], q[1], q[2], nE); }
    const [u, v] = octEncI16(nE[0], nE[1], nE[2]); return { axQ, qnu: u, qnv: v, cr: toU8Col(cE[0]), cg: toU8Col(cE[1]), cb: toU8Col(cE[2]) };
  };
  const r = encodePacketsSubdivWasm(lv0Recs, base0.n, target, snapFn, { nLevels: 12, minSepMul: 0.72, posBits, norBits, fast, v2, ...extra });
  const td0 = performance.now();
  const d = decodePacketsSubdivWasm(r.bytes), n = d.n;
  const decMs = performance.now() - td0;
  // Verify 100% bit-exact JS/WASM cross-decode on every (posBits, norBits, fast) setting!
  const dJs = decodePacketsSubdivCARC(r.bytes);
  for (let i = 0; i < n * 8; i++) if (d.recs[i] !== r.recs[i] || dJs.recs[i] !== r.recs[i]) throw new Error(`RSI5(${posBits},${norBits},${fast ? 'fast' : 'full'}) mismatch at ${i>>3}:${i&7}`);
  const P = new Float32Array(n * 3), N = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { const o = i * 8; for (let k = 0; k < 3; k++) P[i*3+k] = origin[k] + d.recs[o+k] / 65535 * surf.span; N.set(octDecI16(d.recs[o+3], d.recs[o+4]), i * 3); }
  return { bytes: r.bytes.byteLength, n, decMs, P, N };
}

// Wrap a triangle mesh into a snapping surface with point-to-mesh error evaluation
function wrapMeshSurf(name, m, GG = 24) {
  const { pos, nor, col, tris, nT } = m;
  // quantise over the model's own bounding cube (as Draco does), not a fixed 3-unit box; RD_BOX=fixed restores the old box
  const lo3 = [Infinity, Infinity, Infinity], hi3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.nV * 3; i++) { const k = i % 3; if (pos[i] < lo3[k]) lo3[k] = pos[i]; if (pos[i] > hi3[k]) hi3[k] = pos[i]; }
  const tight = process.env.RD_BOX !== 'fixed', qspan = tight ? Math.fround(Math.max(hi3[0] - lo3[0], hi3[1] - lo3[1], hi3[2] - lo3[2]) * 1.002) : 3;
  const qx0 = tight ? (lo3[0] + hi3[0] - qspan) / 2 : -1.5, qy0 = tight ? (lo3[1] + hi3[1] - qspan) / 2 : -1.5, qz0 = tight ? (lo3[2] + hi3[2] - qspan) / 2 : -1.5;
  // the triangle search grid keeps its own fixed box; only the quantisation box (returned below) is tight
  const HALF = 1.5, x0 = -HALF, y0 = -HALF, z0 = -HALF, span = 2 * HALF, inv = GG / span;
  const bboxDiag = Math.hypot(hi3[0] - lo3[0], hi3[1] - lo3[1], hi3[2] - lo3[2]);
  const grids = [Array.from({ length: GG * GG }, () => []), Array.from({ length: GG * GG }, () => []), Array.from({ length: GG * GG }, () => [])];
  const cdf = new Float64Array(nT), fNor = new Float64Array(nT * 3);
  let totalArea = 0;
  for (let t = 0; t < nT; t++) {
    const a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
    const ax = pos[a], ay = pos[a+1], az = pos[a+2], bx = pos[b], by = pos[b+1], bz = pos[b+2], cx = pos[c], cy = pos[c+1], cz = pos[c+2];
    const ux = bx-ax, uy = by-ay, uz = bz-az, vx = cx-ax, vy = cy-ay, vz = cz-az;
    const nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx, lenN = Math.hypot(nx, ny, nz);
    totalArea += 0.5 * lenN; cdf[t] = totalArea;
    if (lenN > 1e-12) { fNor[t*3] = nx/lenN; fNor[t*3+1] = ny/lenN; fNor[t*3+2] = nz/lenN; }
    const mn = [Math.min(ax,bx,cx), Math.min(ay,by,cy), Math.min(az,bz,cz)];
    const mx = [Math.max(ax,bx,cx), Math.max(ay,by,cy), Math.max(az,bz,cz)];
    for (let axis = 0; axis < 3; axis++) {
      const bAx = (axis+1)%3, cAx = (axis+2)%3;
      const b0 = Math.max(0, Math.min(GG-1, Math.floor((mn[bAx]-x0)*inv))), b1 = Math.max(0, Math.min(GG-1, Math.floor((mx[bAx]-x0)*inv)));
      const c0 = Math.max(0, Math.min(GG-1, Math.floor((mn[cAx]-x0)*inv))), c1 = Math.max(0, Math.min(GG-1, Math.floor((mx[cAx]-x0)*inv)));
      for (let ci = c0; ci <= c1; ci++) for (let bi = b0; bi <= b1; bi++) grids[axis][ci*GG+bi].push(t);
    }
  }
  const orig = [x0, y0, z0];
  function snapTri(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN) {
    const bi = Math.max(0, Math.min(GG-1, Math.floor((bW-orig[bAx])*inv))), ci = Math.max(0, Math.min(GG-1, Math.floor((cW-orig[cAx])*inv)));
    const cell = grids[ax][ci*GG+bi];
    let bestD = maxDeltaW, bestHit = null;
    for (let k = 0; k < cell.length; k++) {
      const t = cell[k];
      if (fNor[t*3]*parN[0] + fNor[t*3+1]*parN[1] + fNor[t*3+2]*parN[2] < 0.25) continue;
      const a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
      const ab = pos[a+bAx], ac = pos[a+cAx], e1b = pos[b+bAx]-ab, e1c = pos[b+cAx]-ac, e2b = pos[c+bAx]-ab, e2c = pos[c+cAx]-ac;
      const det = e1b*e2c - e1c*e2b; if (Math.abs(det) < 1e-12) continue;
      const invD = 1/det, rb = bW-ab, rc = cW-ac, u = (rb*e2c - rc*e2b)*invD, v = (e1b*rc - e1c*rb)*invD;
      if (u < -1e-5 || v < -1e-5 || u+v > 1+1e-5) continue;
      const w0 = 1-u-v, axW = w0*pos[a+ax] + u*pos[b+ax] + v*pos[c+ax], dist = Math.abs(axW - predAxW);
      if (dist >= bestD) continue;
      let nx = w0*nor[a]+u*nor[b]+v*nor[c], ny = w0*nor[a+1]+u*nor[b+1]+v*nor[c+1], nz = w0*nor[a+2]+u*nor[b+2]+v*nor[c+2];
      const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; nz/=nl;
      if (nx*parN[0] + ny*parN[1] + nz*parN[2] < 0.30) continue;
      bestD = dist; const p = [0, 0, 0]; p[bAx] = bW; p[cAx] = cW; p[ax] = axW;
      bestHit = { p, n: [nx, ny, nz], col: (col[a] === col[b] && col[b] === col[c] && col[a+1] === col[b+1] && col[b+1] === col[c+1] && col[a+2] === col[b+2] && col[b+2] === col[c+2]) ? [col[a], col[a+1], col[a+2]] : [w0*col[a]+u*col[b]+v*col[c], w0*col[a+1]+u*col[b+1]+v*col[c+1], w0*col[a+2]+u*col[b+2]+v*col[c+2]] };
    }
    return bestHit;
  }
  return {
    name, gridN: GG, x0: qx0, y0: qy0, z0: qz0, span: qspan, bboxDiag, area: totalArea, isMesh: true, mesh: m,
    sampleWithAttrs(rnd) {
      const target = rnd() * totalArea;
      let lo = 0, hi = nT - 1;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < target) lo = mid + 1; else hi = mid; }
      const t = lo, a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
      let u = rnd(), v = rnd(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w0 = 1 - u - v;
      const p = [w0*pos[a]+u*pos[b]+v*pos[c], w0*pos[a+1]+u*pos[b+1]+v*pos[c+1], w0*pos[a+2]+u*pos[b+2]+v*pos[c+2]];
      let nx = w0*nor[a]+u*nor[b]+v*nor[c], ny = w0*nor[a+1]+u*nor[b+1]+v*nor[c+1], nz = w0*nor[a+2]+u*nor[b+2]+v*nor[c+2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      const same = col[a] === col[b] && col[b] === col[c] && col[a+1] === col[b+1] && col[b+1] === col[c+1] && col[a+2] === col[b+2] && col[b+2] === col[c+2];
      return { p, n: [nx/nl, ny/nl, nz/nl], col: same ? [col[a], col[a+1], col[a+2]] : [w0*col[a]+u*col[b]+v*col[c], w0*col[a+1]+u*col[b+1]+v*col[c+1], w0*col[a+2]+u*col[b+2]+v*col[c+2]] };
    },
    snapExact: snapTri,
    pointErr(x, y, z, nx, ny, nz) {
      // Exact 3D Euclidean point-to-triangle distance over local triangles in the y-projection 3x3 cells (or dominant axis)
      const bi0 = Math.max(0, Math.min(GG - 1, Math.floor((z - z0) * inv)));
      const ci0 = Math.max(0, Math.min(GG - 1, Math.floor((x - x0) * inv)));
      let bestD2 = Infinity;
      // Search triangles covering (x,z) across axis=1 (y-up) 3x3 cells; fallback to dominant axis if empty
      const searchAxis = (axis, pB, pC) => {
        const cb0 = Math.max(0, Math.min(GG - 1, Math.floor((pB - orig[(axis + 1) % 3]) * inv)));
        const cc0 = Math.max(0, Math.min(GG - 1, Math.floor((pC - orig[(axis + 2) % 3]) * inv)));
        for (let dc = -1; dc <= 1; dc++) {
          const cc = cc0 + dc; if (cc < 0 || cc >= GG) continue;
          for (let db = -1; db <= 1; db++) {
            const cb = cb0 + db; if (cb < 0 || cb >= GG) continue;
            const cell = grids[axis][cc * GG + cb];
            for (let k = 0; k < cell.length; k++) {
              const t = cell[k], a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
              const ax = pos[a], ay = pos[a+1], az = pos[a+2];
              const abx = pos[b]-ax, aby = pos[b+1]-ay, abz = pos[b+2]-az;
              const acx = pos[c]-ax, acy = pos[c+1]-ay, acz = pos[c+2]-az;
              const apx = x-ax, apy = y-ay, apz = z-az;
              const d1 = abx*apx + aby*apy + abz*apz, d2 = acx*apx + acy*apy + acz*apz;
              let qx, qy, qz;
              if (d1 <= 0 && d2 <= 0) { qx = ax; qy = ay; qz = az; }
              else {
                const bpx = x-pos[b], bpy = y-pos[b+1], bpz = z-pos[b+2];
                const d3 = abx*bpx + aby*bpy + abz*bpz, d4 = acx*bpx + acy*bpy + acz*bpz;
                if (d3 >= 0 && d4 <= d3) { qx = pos[b]; qy = pos[b+1]; qz = pos[b+2]; }
                else {
                  const vc = d1*d4 - d3*d2;
                  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); qx = ax + v*abx; qy = ay + v*aby; qz = az + v*abz; }
                  else {
                    const cpx = x-pos[c], cpy = y-pos[c+1], cpz = z-pos[c+2];
                    const d5 = abx*cpx + aby*cpy + abz*cpz, d6 = acx*cpx + acy*cpy + acz*cpz;
                    if (d6 >= 0 && d5 <= d6) { qx = pos[c]; qy = pos[c+1]; qz = pos[c+2]; }
                    else {
                      const vb = d5*d2 - d1*d6;
                      if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); qx = ax + w*acx; qy = ay + w*acy; qz = az + w*acz; }
                      else {
                        const va = d3*d6 - d5*d4;
                        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                          const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                          qx = pos[b] + w*(pos[c]-pos[b]); qy = pos[b+1] + w*(pos[c+1]-pos[b+1]); qz = pos[b+2] + w*(pos[c+2]-pos[b+2]);
                        } else {
                          const denom = 1 / (va + vb + vc), v = vb * denom, w = vc * denom;
                          qx = ax + abx*v + acx*w; qy = ay + aby*v + acy*w; qz = az + abz*v + acz*w;
                        }
                      }
                    }
                  }
                }
              }
              const dd = (x-qx)*(x-qx) + (y-qy)*(y-qy) + (z-qz)*(z-qz);
              if (dd < bestD2) bestD2 = dd;
            }
          }
        }
      };
      const dom = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
      const p3 = [x, y, z];
      searchAxis(dom, p3[(dom + 1) % 3], p3[(dom + 2) % 3]);
      if (dom !== 1) searchAxis(1, z, x);
      if (!Number.isFinite(bestD2)) for (let a3 = 0; a3 < 3; a3++) if (a3 !== dom && a3 !== 1) searchAxis(a3, p3[(a3 + 1) % 3], p3[(a3 + 2) % 3]);
      if (!Number.isFinite(bestD2)) { this.misses = (this.misses || 0) + 1; return 0; }   // no triangle found near the query: counted, scored 0
      return Math.sqrt(bestD2);
    },
  };
}

// Optional real airborne LiDAR scan cases (when thread/external/autzen_trim.laz is present)
const realCases = [];
const lazUrl = new URL('./external/autzen_trim.laz', import.meta.url);
if (fs.existsSync(lazUrl)) {
  const file = fs.readFileSync(lazUrl), L = await createLazPerf(), z = new L.LASZip(), fp = L._malloc(file.length);
  L.HEAPU8.set(file, fp); z.open(fp, file.length);
  const nPts = z.getCount(), len = z.getPointLength(), pp = L._malloc(len), raw = new Uint8Array(nPts * len);
  for (let i = 0; i < nPts; i++) { z.getPoint(pp); raw.set(L.HEAPU8.subarray(pp, pp + len), i * len); }
  const rd = new DataView(raw.buffer);
  let minX = 1e18, maxX = -1e18, minY = 1e18, maxY = -1e18, minZ = 1e18, maxZ = -1e18;
  const xs = new Float64Array(nPts), ys = new Float64Array(nPts), zs = new Float64Array(nPts);
  const rs = new Uint16Array(nPts), gs = new Uint16Array(nPts), bs = new Uint16Array(nPts);
  for (let i = 0; i < nPts; i++) {
    const o = i * len;
    xs[i] = rd.getInt32(o, true); ys[i] = rd.getInt32(o + 4, true); zs[i] = rd.getInt32(o + 8, true);
    rs[i] = rd.getUint16(o + 28, true); gs[i] = rd.getUint16(o + 30, true); bs[i] = rd.getUint16(o + 32, true);
    if (xs[i] < minX) minX = xs[i]; if (xs[i] > maxX) maxX = xs[i];
    if (ys[i] < minY) minY = ys[i]; if (ys[i] > maxY) maxY = ys[i];
    if (zs[i] < minZ) minZ = zs[i]; if (zs[i] > maxZ) maxZ = zs[i];
  }
  const GX = 156, GY = 76, spanXY = Math.max(maxX - minX, maxY - minY);
  const sumZ = new Float64Array(GX * GY), sumR = new Float64Array(GX * GY), sumG = new Float64Array(GX * GY), sumB = new Float64Array(GX * GY), cnt = new Int32Array(GX * GY);
  for (let i = 0; i < nPts; i++) {
    const gx = Math.min(GX - 1, Math.max(0, Math.floor((xs[i] - minX) / (maxX - minX + 1e-6) * GX)));
    const gy = Math.min(GY - 1, Math.max(0, Math.floor((ys[i] - minY) / (maxY - minY + 1e-6) * GY)));
    const c = gy * GX + gx; sumZ[c] += zs[i]; sumR[c] += rs[i]; sumG[c] += gs[i]; sumB[c] += bs[i]; cnt[c]++;
  }
  const hGrid = new Float64Array(GX * GY), rGrid = new Float64Array(GX * GY), gGrid = new Float64Array(GX * GY), bGrid = new Float64Array(GX * GY);
  for (let i = 0; i < GX * GY; i++) if (cnt[i] > 0) { hGrid[i] = sumZ[i] / cnt[i]; rGrid[i] = sumR[i] / cnt[i] / 255; gGrid[i] = sumG[i] / cnt[i] / 255; bGrid[i] = sumB[i] / cnt[i] / 255; }
  for (let pass = 0; pass < 12; pass++) for (let y = 0; y < GY; y++) for (let x = 0; x < GX; x++) {
    const i = y * GX + x; if (cnt[i] > 0) continue;
    let sz = 0, sr = 0, sg = 0, sb = 0, nc = 0;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && nx < GX && ny >= 0 && ny < GY && cnt[ny * GX + nx] > 0) { const j = ny * GX + nx; sz += hGrid[j]; sr += rGrid[j]; sg += gGrid[j]; sb += bGrid[j]; nc++; }
    }
    if (nc > 0) { hGrid[i] = sz / nc; rGrid[i] = sr / nc; gGrid[i] = sg / nc; bGrid[i] = sb / nc; cnt[i] = 1; }
  }
  const buildAutzen = (jitter) => {
    let seed = 77;
    const rnd = () => (seed = Math.imul(seed ^ seed >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((seed ^ seed >>> 13) >>> 0) / 2 ** 32);
    const nV = GX * GY, nT = (GX - 1) * (GY - 1) * 2;
    const pos = new Float64Array(nV * 3), nor = new Float64Array(nV * 3), col = new Float64Array(nV * 3), tris = new Uint32Array(nT * 3);
    const midZ = (minZ + maxZ) * 0.5, sc = (2 * FIT) / spanXY, dxStep = (maxX - minX) / (GX - 1), dyStep = (maxY - minY) / (GY - 1);
    for (let y = 0; y < GY; y++) for (let x = 0; x < GX; x++) {
      const i = y * GX + x;
      const jx = (x > 0 && x < GX - 1) ? (rnd() - 0.5) * jitter * dxStep : 0;
      const jy = (y > 0 && y < GY - 1) ? (rnd() - 0.5) * jitter * dyStep : 0;
      pos[i*3] = ((x / (GX - 1)) * (maxX - minX) + jx - (maxX - minX) * 0.5) * sc;
      pos[i*3+1] = (hGrid[i] - midZ) * sc;
      pos[i*3+2] = ((y / (GY - 1)) * (maxY - minY) + jy - (maxY - minY) * 0.5) * sc;
      col[i*3] = rGrid[i] ** 2; col[i*3+1] = gGrid[i] ** 2; col[i*3+2] = bGrid[i] ** 2;
    }
    let ti = 0;
    for (let y = 0; y < GY - 1; y++) for (let x = 0; x < GX - 1; x++) { const a = y * GX + x; tris[ti++] = a; tris[ti++] = a + GX; tris[ti++] = a + GX + 1; tris[ti++] = a; tris[ti++] = a + GX + 1; tris[ti++] = a + 1; }
    for (let t = 0; t < nT; t++) {
      const a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
      const nx = (pos[b+1]-pos[a+1])*(pos[c+2]-pos[a+2])-(pos[b+2]-pos[a+2])*(pos[c+1]-pos[a+1]);
      const ny = (pos[b+2]-pos[a+2])*(pos[c]-pos[a])-(pos[b]-pos[a])*(pos[c+2]-pos[a+2]);
      const nz = (pos[b]-pos[a])*(pos[c+1]-pos[a+1])-(pos[b+1]-pos[a+1])*(pos[c]-pos[a]);
      nor[a]+=nx; nor[a+1]+=ny; nor[a+2]+=nz; nor[b]+=nx; nor[b+1]+=ny; nor[b+2]+=nz; nor[c]+=nx; nor[c+1]+=ny; nor[c+2]+=nz;
    }
    for (let i = 0; i < nV; i++) { const l = Math.hypot(nor[i*3], nor[i*3+1], nor[i*3+2]) || 1; nor[i*3]/=l; nor[i*3+1]/=l; nor[i*3+2]/=l; }
    return { nV, nT, pos, nor, col, tris };
  };
  // 1. Sculpted organic mesh with real aerial RGB photography (from autzen_trim.laz)
  const orgBase = cases.find(c => c.label.includes('organic-mesh'));
  if (orgBase) {
    const m = { ...orgBase.meshRef, col: new Float64Array(orgBase.meshRef.nV * 3) };
    for (let i = 0; i < m.nV; i++) {
      const x = m.pos[i*3], y = m.pos[i*3+1], z = m.pos[i*3+2];
      const gx = Math.min(GX - 1, Math.max(0, Math.round((Math.atan2(z, x) / (2 * Math.PI) + 0.5) * (GX - 1))));
      const gy = Math.min(GY - 1, Math.max(0, Math.round((Math.asin(Math.max(-1, Math.min(1, y / (Math.hypot(x, y, z) || 1)))) / Math.PI + 0.5) * (GY - 1))));
      const gi = gy * GX + gx; m.col[i*3] = rGrid[gi] ** 2; m.col[i*3+1] = gGrid[gi] ** 2; m.col[i*3+2] = bGrid[gi] ** 2;
    }
    realCases.push({ label: 'organic-mesh + real aerial RGB (10.2k)', surf: wrapMeshSurf('organic-real-rgb', m), meshRef: m, target: m.nV, lv0: 600 });
  }
  // 2. Real airborne LiDAR scan mesh (autzen_trim.laz, irregular scan verts + real aerial RGB)
  const mJit = buildAutzen(0.65);
  realCases.push({ label: 'autzen-lidar real scan, irregular verts + real RGB (11.9k)', surf: wrapMeshSurf('autzen-jit', mJit), meshRef: mJit, target: mJit.nV, lv0: 600 });
  // 3. Real airborne LiDAR scan mesh (regular grid — best case for Draco parallelogram predictor)
  const mReg = buildAutzen(0);
  realCases.push({ label: 'autzen-lidar real scan, regular grid + real RGB (11.9k)', surf: wrapMeshSurf('autzen-reg', mReg), meshRef: mReg, target: mReg.nV, lv0: 600 });
}

const SETTINGS = [[10, 8], [11, 8], [12, 8], [12, 10], [13, 10], [14, 10], [16, 10], [16, 14]];   // [position bits, normal bits]
const RSI5_SETTINGS = [[10, 8], [11, 8], [12, 8], [12, 10], [13, 10], [14, 10], [16, 10], [16, 14], [16, 16]];
const RSI5_FAST_SETTINGS = [[12, 8], [14, 10], [16, 10]];
// rows with 10-bit normals (and G-PCC octree rows) also feed a size-against-error curve for the equal-error table
const curves = new Map();
const curves2 = new Map(); let cur = null;   // cur = { surf, oP, oN } of the case being printed
const CURVE_KEYS = [/^\**(.+?), pos \d+ bits, normal 10\**$/, /^(G-PCC octree, positions only), \d+ bits$/, /^(Draco mesh, no normals stored), pos \d+ bits$/, /^\**(RSI5-V2[^,(]*?)(?: \(x[\d.]+\))?, no normals stored, pos \d+ bits\**$/];
const row = (name, r, e) => {
  let m = null; for (const re of CURVE_KEYS) if ((m = name.match(re))) break;
  let ts = null; if (m && cur && cur.surf.isMesh && cur.surf.bboxDiag && r.P && process.env.RD_L2 !== '0') ts = twoSided(cur.surf, r, cur.oP, cur.oN, e.surf / 100 * FIT);
  console.log(`| ${name} | ${r.n} | ${(r.bytes / 1024).toFixed(1)} | ${(r.bytes / r.n).toFixed(2)} | ${e.surf.toFixed(4)} | ${e.max.toFixed(3)} | ${e.nor.toFixed(3)} | ${r.decMs.toFixed(1)} | ${e.gap == null || isNaN(e.gap) ? '' : e.gap.toFixed(3)} | ${ts ? `${ts.fwd.toFixed(3)} | ${ts.bwd.toFixed(3)} | ${ts.l2.toFixed(3)}${ts.smooth != null ? ` (smooth ${ts.smooth.toFixed(3)})` : ''}${ts.holes > 0.001 ? ` (open ${(ts.holes * 100).toFixed(1)}%)` : ''}${ts.miss > 0 ? ` (search misses ${(ts.miss * 100).toFixed(2)}%)` : ''}` : ' | | '} |`);
  if (m) { (curves.get(m[1]) ?? curves.set(m[1], []).get(m[1])).push([e.surf, r.bytes]); if (ts) (curves2.get(m[1]) ?? curves2.set(m[1], []).get(m[1])).push([ts.l2, r.bytes]); }
};
// file size at a given surface error, by straight-line interpolation in log(size) against log(error); null outside the measured range
function sizeAt(curve, err) { const c = [...curve].sort((a, b) => a[0] - b[0]); for (let k = 0; k + 1 < c.length; k++) if (err >= c[k][0] && err <= c[k+1][0]) { const t = (Math.log(err) - Math.log(c[k][0])) / (Math.log(c[k+1][0]) - Math.log(c[k][0])); return Math.exp(Math.log(c[k][1]) + t * (Math.log(c[k+1][1]) - Math.log(c[k][1]))); } return null; }
function equalErrorTable() {
  const T = [0.015, 0.008, 0.004, 0.002, 0.0012], r5 = curves.get('RSI5');
  console.log(`\nSize in KB at equal surface error (interpolated; 10-bit normals; blank = outside that codec's measured range):\n\n| Method | ${T.map(t => t + '%').join(' | ')} |\n|---|${T.map(() => '---:').join('|')}|`);
  for (const [k, c] of curves) console.log(`| ${k} | ${T.map(t => { const v = sizeAt(c, t), b = r5 && sizeAt(r5, t); return v == null ? '' : (v / 1024).toFixed(1) + (b && k !== 'RSI5' ? ` (${(v / b).toFixed(2)}x RSI5)` : ''); }).join(' | ')} |`);
  curves.clear();
  if (curves2.size) { const T2 = [5.1, 2.5, 1.4, 0.95, 0.6, 0.4], b5 = curves2.get('RSI5');
    console.log(`\nSize in KB at equal TWO-SIDED error, in 1e-4 of the bounding-box diagonal (max of reconstruction-to-original and original-to-reconstruction RMS; point sets are reconstructed piecewise linearly from decoded positions; blank = outside the measured range):\n\n| Method | measured range | ${T2.join(' | ')} |\n|---|---|${T2.map(() => '---:').join('|')}|`);
    for (const [k, c] of curves2) { const es = c.map(x => x[0]); console.log(`| ${k} | ${Math.min(...es).toFixed(2)} to ${Math.max(...es).toFixed(2)} | ${T2.map(t => { const v = sizeAt(c, t), b = b5 && sizeAt(b5, t); return v == null ? '' : (v / 1024).toFixed(1) + (b && k !== 'RSI5' ? ` (${(v / b).toFixed(2)}x RSI5)` : ''); }).join(' | ')} |`); }
    curves2.clear(); }
}

// RD_SCANS=bunny,armadillo runs the standard scanned meshes instead (see scan_cases.mjs), at three settings, with G-PCC rows.
const scanCases = process.env.RD_SCANS ? loadScans(process.env.RD_SCANS.split(','), FIT).map(s => ({ label: s.label, surf: wrapMeshSurf(s.label, s.mesh, s.grid), meshRef: s.mesh, target: s.mesh.nV, lv0: Math.min(2400, Math.max(600, Math.round(s.mesh.nV * 0.015))), scan: true })) : null;
const SCAN_SETTINGS = [[12, 10], [14, 10], [16, 10]];
for (const c of scanCases ?? [...cases.filter(c => c.target === 12000 && c.meshRef), ...realCases]) {
  const { surf, meshRef: m } = c, cell = Math.sqrt(surf.area / c.target) * 2;
  if (c.surf.bboxDiag) console.log(`\n(${c.label}: quantisation cube ${c.surf.span.toFixed(4)}, bounding-box diagonal ${c.surf.bboxDiag.toFixed(4)}, errors are % of radius ${FIT})`);
  console.log(`\n### ${c.label}\n\n| Method | points | file KB | B/pt | surface err RMS % | max % | normal err RMS deg | dec ms | gap RMS % | fwd 1e-4 diag | bwd 1e-4 diag | two-sided 1e-4 diag |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|`);
  // truth for mesh surfaces: a dense sampling of the mesh with its interpolated normals
  let oP = null, oN = null;
  if (surf.isMesh) { let s = 99; const rnd = () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32); const K = 400000; oP = new Float32Array(K * 3); oN = new Float32Array(K * 3);
    for (let i = 0; i < K; i++) { const q = surf.sampleWithAttrs(rnd); oP.set(q.p, i * 3); oN.set(q.n, i * 3); } }
  const tcell = surf.isMesh ? Math.sqrt(surf.area / 400000) * 3 : cell;
  cur = { surf, oP, oN };
  // RD_DENSITY=1: only the density experiment. Does the two-sided floor of a point file fall when it carries more points than the input has vertices?
  if (process.env.RD_DENSITY) {
    const muls = (process.env.RD_DENSITY_MULS || '1,2,4').split(',').map(Number);
    for (const mul of muls) for (const qp of mul >= 4 ? [12, 14] : [10, 11, 12, 14]) {
      const r = rsi5({ ...c, target: Math.round(c.target * mul) }, qp, 0, false, true); row(`**RSI5-V2 x${mul} points, no normals stored, pos ${qp} bits**`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
    // curvature-adaptive refinement (second agent, pass 2): extra points only where the surface needs them; one curve across densities
    for (const [mul, qp] of [[1.5, 11], [2, 11], [3, 12], [4, 12]]) { if (mul > Math.max(...muls) && mul > 2) continue;
      const r = rsi5({ ...c, target: Math.round(c.target * mul) }, qp, 0, false, true, { adapt: 50 }); row(`**RSI5-V2 adaptive (x${mul}), no normals stored, pos ${qp} bits**`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
    for (const qp of [9, 10, 11, 12, 14]) { const r = dracoMesh(m, qp, 0, true), e = errors(surf, r.n, r.P, r.N, oP, oN, tcell); e.gap = NaN; row(`Draco mesh, no normals stored, pos ${qp} bits`, r, e); }
    equalErrorTable(); continue;
  }
  let r5Full = null;
  for (const [qp, qn] of c.scan ? SCAN_SETTINGS : RSI5_SETTINGS) {
    const r5 = rsi5(c, qp, qn, false);
    if (qp === 16 && (qn === 16 || c.scan)) r5Full = r5;
    row(`**RSI5, pos ${qp} bits, normal ${qn}**`, r5, errors(surf, r5.n, r5.P, r5.N, oP, oN, tcell));
  }
  if (process.env.RD_V2) for (const fastV of [false, true]) {   // the second agent's version in progress
    for (const qp of [10, 12, 14, 16]) { const r = rsi5(c, qp, 0, fastV, true); row(`**RSI5-V2${fastV ? '-Fast' : ''}, no normals stored, pos ${qp} bits**`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
    for (const qp of [12, 14, 16]) { const r = rsi5(c, qp, 10, fastV, true); row(`**RSI5-V2${fastV ? '-Fast' : ''}, pos ${qp} bits, normal 10**`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
  }
  for (const [qp, qn] of c.scan ? [[14, 10]] : RSI5_FAST_SETTINGS) {
    const r5f = rsi5(c, qp, qn, true);
    row(`**RSI5-Fast, pos ${qp} bits, normal ${qn}**`, r5f, errors(surf, r5f.n, r5f.P, r5f.N, oP, oN, tcell));
  }
  // Re-sampling baselines (resample_baseline.mjs): our own minimal coders that, like RSI5, send no lateral coordinates.
  const isIco = m.nV === 10242 && !c.label.includes('autzen'), isGrid = c.label.includes('regular grid');
  if (isIco || isGrid) {
    const cu = Uint8Array.from(m.col, toU8Col);
    for (const [qp, qn] of SETTINGS) {
      const o = { subdiv: 5, posBits: qp, norBits: qn, span: surf.span }, e = isIco ? encodeIco(m, cu, o) : encodeGrid(m, cu, o);
      const t0 = performance.now(), d = decodeBaseline(e.bytes), decMs = performance.now() - t0;
      for (let i = 0; i < d.n * 3; i++) if (d.P[i] !== e.P[i] || d.N[i] !== e.N[i] || d.C[i] !== cu[i]) throw new Error(`baseline round trip mismatch at ${i}`);
      row(`Re-sampling baseline (${isIco ? 'icosahedron radius' : 'grid height'}), pos ${qp} bits, normal ${qn}`, { n: d.n, bytes: e.bytes.length, decMs }, errors(surf, d.n, d.P, d.N, oP, oN, tcell));
    }
  }
  const pois = buildPoissonBase(surf, r5Full.n, 11), n = pois.n, pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), col = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { pos.set(pois.posF.subarray(i*3, i*3+3), i * 3); nor.set(octDecI16(pois.recs[i*8+3], pois.recs[i*8+4]), i * 3); col.set([pois.recs[i*8+5], pois.recs[i*8+6], pois.recs[i*8+7]], i * 3); }
  for (const [qp, qn] of c.scan ? SCAN_SETTINGS : SETTINGS) { const r = dracoKD(pos, nor, col, n, qp, qn); row(`Draco KD, pos ${qp} bits, normal ${qn}`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
  // a mesh fills the gaps between its vertices, so the gap column is left blank for mesh rows
  for (const [qp, qn] of c.scan ? SCAN_SETTINGS : SETTINGS) { const r = dracoMesh(m, qp, qn), e = errors(surf, r.n, r.P, r.N, oP, oN, tcell); e.gap = NaN; row(`Draco mesh, pos ${qp} bits, normal ${qn}`, r, e); }
  // the same without a normal attribute: the decoder recomputes vertex normals from the triangles (free for a mesh codec)
  for (const qp of [...new Set([...(c.scan ? [9, 10, 11] : []), ...(c.scan ? SCAN_SETTINGS : SETTINGS).map(x => x[0])])]) { const r = dracoMesh(m, qp, 0, true), e = errors(surf, r.n, r.P, r.N, oP, oN, tcell); e.gap = NaN; row(`Draco mesh, no normals stored, pos ${qp} bits`, r, e); }
  // MPEG G-PCC reference software, geometry only (no normals, no colours), on the same Poisson points as Draco KD
  if (c.scan && fs.existsSync(tmc3Path)) {
    const o = [surf.x0, surf.y0, surf.z0], grow = (name, r) => { const e = errors(surf, r.n, r.P, r.N, oP, oN, tcell); e.nor = NaN; row(name, r, e); };
    for (const b of [10, 11, 12, 14]) grow(`G-PCC octree, positions only, ${b} bits`, gpcc(pos, n, b, o, surf.span));
    // trisoup (G-PCC's surface mode) needs a dense voxelisation, so it is fed the 400,000 surface samples, not the Poisson points
    for (const [b, t] of [[9, 2], [9, 3], [10, 3]]) grow(`G-PCC trisoup, node ${2 ** t}, ${b}-bit grid, dense input, positions only`, gpcc(oP, 400000, b, o, surf.span, [`--trisoupNodeSizeLog2=${t}`]));
  }
  equalErrorTable();
}
