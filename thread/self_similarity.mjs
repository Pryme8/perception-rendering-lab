// Self-similarity measurement: can a surface patch be rebuilt from another patch of the same model by a
// rotation, mirror, scale and shift, and is what is left over cheaper to store than with neighbour prediction?
//
//   node thread/self_similarity.mjs            (bunny, armadillo: see scan_cases.mjs for the files; facade is generated)
//   SS_BITS=14 node thread/self_similarity.mjs (quantisation step = bounding-box diagonal / 2^bits, default 12)
//   SS_MODELS=town,bunny SS_LEVELS=0.01,0.025,0.05 SS_MS=8e6 node thread/self_similarity.mjs
//     (the town is Hill Valley, fetched into memory from babylonjs.com as the demos do, 60 MB, cropped as in the engine;
//      its flat patches, those within one step of a plane, are counted and left out of the scores)
//
// Method. Each model is sampled with 2 million points on its triangles. Patches are discs of radius 2.5%, 5%, 10% and
// 20% of the bounding-box diagonal around farthest-point-sampled centres. A patch is a height field over its tangent
// plane on a 16 by 16 grid (cells inside the disc only; large patches are built from a thinned set of samples), heights divided by the radius, built at 16 rotations and
// mirrored: 32 variants. For a target patch the best reference is the variant, of any other patch at any size that
// does not overlap it, that leaves the smallest residual after a least-squares height scale. The three best candidates
// then have their position refined by a pattern search (up to 4 cells each way, down to 1/8 of a cell).
// Schemes scored, in bits per height sample (empirical entropy of the quantised symbols, pooled per size):
//   A  neighbour prediction only (each sample from left, up and up-left; the plane is removed in every scheme)
//   B  subtract the placed reference, then neighbour prediction          + index and scale bits
//   Bd subtract the placed reference, no neighbour prediction            + index and scale bits
//   C  subtract the patch's own quadratic (3 more coefficients), then neighbour prediction
//   D  reference and quadratic fitted together, then neighbour prediction + index, scale and coefficient bits
// "other" columns take the references from a different model: if they do as well, the gain is not self-similarity
// but a general dictionary of smooth shapes.
// Limits: references start from the sampled centres and 16 angles (the angle is not refined), so a full search would
// find better matches;
// height fields cannot represent folded patches (those with under 90% of cells filled are dropped); one grid size.
import { loadScans } from './scan_cases.mjs';

const G = 16, NROT = 16, NVAR = NROT * 2, LEVELS = (process.env.SS_LEVELS || '0.025,0.05,0.1,0.2').split(',').map(Number), BITS = +process.env.SS_BITS || 12;
const TMAX = 300, KMAX = 1500, MS = +process.env.SS_MS || 2e6, SCALE_BITS = 10, COEF_BITS = 12, SHIFT_BITS = 12, TOP = 3;
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// ---- grid cells inside the disc, mirror permutation, orthonormal polynomial basis
const cellOf = new Int32Array(G * G).fill(-1), cu = [], cv = [];
for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { const u = (i + .5) / G * 2 - 1, v = (j + .5) / G * 2 - 1; if (u * u + v * v <= 1) { cellOf[j * G + i] = cu.length; cu.push(u); cv.push(v); } }
const D = cu.length, mirror = new Int32Array(D);
for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { const c = cellOf[j * G + i]; if (c >= 0) mirror[c] = cellOf[j * G + (G - 1 - i)]; }
const basis = [];
for (const f of [(u, v) => 1, (u, v) => u, (u, v) => v, (u, v) => u * u, (u, v) => u * v, (u, v) => v * v]) {
  const b = Float64Array.from(cu, (u, k) => f(u, cv[k]));
  for (const q of basis) { let d = 0; for (let k = 0; k < D; k++) d += b[k] * q[k]; for (let k = 0; k < D; k++) b[k] -= d * q[k]; }
  let n = 0; for (let k = 0; k < D; k++) n += b[k] * b[k]; n = Math.sqrt(n); for (let k = 0; k < D; k++) b[k] /= n; basis.push(b);
}
function project(src, so, dst, doff, nb) {                             // dst = src minus its first nb basis components
  for (let k = 0; k < D; k++) dst[doff + k] = src[so + k];
  for (let b = 0; b < nb; b++) { const q = basis[b]; let d = 0; for (let k = 0; k < D; k++) d += src[so + k] * q[k]; for (let k = 0; k < D; k++) dst[doff + k] -= d * q[k]; }
}

// ---- generated positive control: a wall with a 6 by 6 grid of window recesses and sills, plus low smooth noise
function facade() {
  const n = 500, pos = new Float64Array((n + 1) * (n + 1) * 3), tris = [], rnd = rng(7), ph = Array.from({ length: 12 }, () => [rnd() * 6.28, rnd() * 6.28, 2 + rnd() * 9, 2 + rnd() * 9]);
  const ss = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, pitch = 1 / 3;
  const f = (x, y) => {
    const px = ((x + 1) / pitch % 1 - .5) * pitch, py = ((y + 1) / pitch % 1 - .5) * pitch;
    const win = (1 - ss(.08, .095, Math.abs(px))) * (1 - ss(.10, .115, Math.abs(py - .02)));
    const sill = (1 - ss(.10, .11, Math.abs(px))) * (1 - ss(.012, .02, Math.abs(py + .105)));
    let z = -.06 * win + .025 * sill; for (const p of ph) z += .0012 * Math.sin(p[2] * x + p[0]) * Math.sin(p[3] * y + p[1]); return z;
  };
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { const o = (j * (n + 1) + i) * 3, x = i / n * 2 - 1, y = j / n * 2 - 1; pos[o] = x; pos[o + 1] = y; pos[o + 2] = f(x, y); }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1; tris.push(a, b, d, a, d, c); }
  return { label: `Generated facade, 36 repeated windows (${(n + 1) * (n + 1)} vertices)`, mesh: { pos, tris: Uint32Array.from(tris) } };
}

// ---- Hill Valley as a triangle soup, placed and cropped as resonant/engine.html does
async function town() {
  const data = await (await fetch('https://www.babylonjs.com/Scenes/hillvalley/HillValley.babylon')).json(), crop = [-85, -2, -45, 60, 30, 45], pos = [];
  const quat = (rx, ry, rz) => { const cy = Math.cos(ry * .5), sy = Math.sin(ry * .5), cp = Math.cos(rx * .5), sp = Math.sin(rx * .5), cr = Math.cos(rz * .5), sr = Math.sin(rz * .5); return [cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * sr - sy * sp * cr, cy * cp * cr + sy * sp * sr]; };
  const rot = (q, v) => { const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]); return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx]; };
  for (const m of data.meshes ?? []) {
    if (!m.positions?.length || !m.indices?.length || m.isEnabled === false || m.isVisible === false || /sky/i.test(m.name || '')) continue;
    const tr = m.position ?? [0, 0, 0], sc = m.scaling ?? [1, 1, 1], rq = m.rotationQuaternion ?? quat(...(m.rotation ?? [0, 0, 0])), mp = m.positions, idx = m.indices;
    const X = i => { const v = rot(rq, [mp[i * 3] * sc[0], mp[i * 3 + 1] * sc[1], mp[i * 3 + 2] * sc[2]]); return [v[0] + tr[0], v[1] + tr[1], v[2] + tr[2]]; };
    for (let q = 0; q + 2 < idx.length; q += 3) { const a = X(idx[q]), b = X(idx[q + 1]), c = X(idx[q + 2]), gx = (a[0] + b[0] + c[0]) / 3, gy = (a[1] + b[1] + c[1]) / 3, gz = (a[2] + b[2] + c[2]) / 3;
      if (gx <= crop[0] || gx >= crop[3] || gy <= crop[1] || gy >= crop[4] || gz <= crop[2] || gz >= crop[5]) continue; pos.push(...a, ...b, ...c); }
  }
  return { label: `Hill Valley town (${pos.length / 9} triangles)`, skipFlat: true, mesh: { pos: Float64Array.from(pos), tris: Uint32Array.from({ length: pos.length / 3 }, (_, i) => i) } };
}

// ---- sample the triangles, hash the samples, pick patch centres, build patches
function prepare(model, seed) {
  const { pos, tris } = model.mesh, nT = tris.length / 3, rnd = rng(seed), cum = new Float64Array(nT), fn = new Float32Array(nT * 3);
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < pos.length; i++) { const k = i % 3; lo[k] = Math.min(lo[k], pos[i]); hi[k] = Math.max(hi[k], pos[i]); }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); let area = 0;
  for (let t = 0; t < nT; t++) {
    const a = tris[t * 3] * 3, b = tris[t * 3 + 1] * 3, c = tris[t * 3 + 2] * 3, ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz); area += l / 2; cum[t] = area;
    fn[t * 3] = nx / (l || 1); fn[t * 3 + 1] = ny / (l || 1); fn[t * 3 + 2] = nz / (l || 1);
  }
  const P = new Float32Array(MS * 3), N = new Float32Array(MS * 3);
  for (let s = 0; s < MS; s++) {
    const x = rnd() * area; let a = 0, b = nT - 1; while (a < b) { const m = (a + b) >> 1; if (cum[m] < x) a = m + 1; else b = m; }
    let u = rnd(), v = rnd(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w = 1 - u - v, i0 = tris[a * 3] * 3, i1 = tris[a * 3 + 1] * 3, i2 = tris[a * 3 + 2] * 3;
    for (let k = 0; k < 3; k++) { P[s * 3 + k] = w * pos[i0 + k] + u * pos[i1 + k] + v * pos[i2 + k]; N[s * 3 + k] = fn[a * 3 + k]; }
  }
  const cs = LEVELS[0] * diag, dim = [0, 1, 2].map(k => Math.floor((hi[k] - lo[k]) / cs) + 1), cid = new Int32Array(MS), start = new Int32Array(dim[0] * dim[1] * dim[2] + 1);
  const ci = (p, k) => Math.min(dim[k] - 1, Math.max(0, Math.floor((p - lo[k]) / cs)));
  for (let s = 0; s < MS; s++) { cid[s] = (ci(P[s * 3 + 2], 2) * dim[1] + ci(P[s * 3 + 1], 1)) * dim[0] + ci(P[s * 3], 0); start[cid[s] + 1]++; }
  for (let c = 0; c < start.length - 1; c++) start[c + 1] += start[c];
  const fill = start.slice(), order = new Int32Array(MS); for (let s = 0; s < MS; s++) order[fill[cid[s]]++] = s;
  const sub = Array.from({ length: 20000 }, () => Math.floor(rnd() * MS));
  const fps = K => { const dmin = new Float64Array(sub.length).fill(1e30), out = []; let cur = 0;
    for (let k = 0; k < K; k++) { out.push(sub[cur]); const c = sub[cur] * 3; let best = -1, bi = 0;
      for (let i = 0; i < sub.length; i++) { const o = sub[i] * 3, d = (P[o] - P[c]) ** 2 + (P[o + 1] - P[c + 1]) ** 2 + (P[o + 2] - P[c + 2]) ** 2; if (d < dmin[i]) dmin[i] = d; if (dmin[i] > best) { best = dmin[i]; bi = i; } }
      cur = bi; } return out; };
  const ta = new Float32Array(MS), tb = new Float32Array(MS), th = new Float32Array(MS), sum = new Float64Array(G * G), cnt = new Int32Array(G * G), raw = new Float32Array(D);
  const each = (px, py, pz, R, fn, st = 1) => { const c0 = [ci(px - R, 0), ci(py - R, 1), ci(pz - R, 2)], c1 = [ci(px + R, 0), ci(py + R, 1), ci(pz + R, 2)];
    for (let z = c0[2]; z <= c1[2]; z++) for (let y = c0[1]; y <= c1[1]; y++) for (let x = c0[0]; x <= c1[0]; x++) { const c = (z * dim[1] + y) * dim[0] + x;
      for (let e = start[c]; e < start[c + 1]; e += st) { const q = order[e] * 3, dx = P[q] - px, dy = P[q + 1] - py, dz = P[q + 2] - pz, d2 = dx * dx + dy * dy + dz * dz; if (d2 <= R * R) fn(q, dx, dy, dz); } } };
  // large patches use every n-th sample (samples are in random order inside a hash cell), aiming at about 15,000 a patch
  const stride = r => Math.max(1, Math.round(MS * 2 * Math.PI * r * r / area / 15000));
  const frameAt = (px, py, pz, r) => { let nx = 0, ny = 0, nz = 0; each(px, py, pz, r, q => { nx += N[q]; ny += N[q + 1]; nz += N[q + 2]; }, stride(r));
    const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    let ux = Math.abs(nx) < .7 ? 0 : -nz, uy = Math.abs(nx) < .7 ? -nz : 0, uz = Math.abs(nx) < .7 ? ny : nx; const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul;
    return [nx, ny, nz, ux, uy, uz, ny * uz - nz * uy, nz * ux - nx * uz, nx * uy - ny * ux]; };
  // height grid of the disc of radius r at (px,py,pz) in frame F, for rotations k0..k1-1; emit(k, raw, cover)
  const build = (px, py, pz, F, r, k0, k1, emit) => { let m = 0;
    each(px, py, pz, r * Math.SQRT2, (q, dx, dy, dz) => { if (N[q] * F[0] + N[q + 1] * F[1] + N[q + 2] * F[2] < .2) return; const h = dx * F[0] + dy * F[1] + dz * F[2]; if (Math.abs(h) > r) return; ta[m] = (dx * F[3] + dy * F[4] + dz * F[5]) / r; tb[m] = (dx * F[6] + dy * F[7] + dz * F[8]) / r; th[m++] = h / r; }, stride(r));
    for (let k = k0; k < k1; k++) {
      const c = Math.cos(k * 2 * Math.PI / NROT), sn = Math.sin(k * 2 * Math.PI / NROT); sum.fill(0); cnt.fill(0); let f = 0;
      for (let e = 0; e < m; e++) { const a = c * ta[e] + sn * tb[e], b = c * tb[e] - sn * ta[e]; if (a <= -1 || a >= 1 || b <= -1 || b >= 1) continue; const g = Math.floor((b + 1) / 2 * G) * G + Math.floor((a + 1) / 2 * G); sum[g] += th[e]; cnt[g]++; }
      for (let g = 0; g < G * G; g++) if (cellOf[g] >= 0 && cnt[g]) f++;
      for (let it = 0; it < 8; it++) { let holes = 0; const add = [];
        for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { const g = j * G + i; if (cnt[g]) continue; let s2 = 0, n2 = 0; for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const x = i + di, y = j + dj; if (x < 0 || y < 0 || x >= G || y >= G || !cnt[y * G + x]) continue; s2 += sum[y * G + x] / cnt[y * G + x]; n2++; } if (n2) add.push([g, s2 / n2]); else holes++; }
        for (const [g, v] of add) { sum[g] = v; cnt[g] = 1; } if (!holes) break; }
      for (let g = 0; g < G * G; g++) if (cellOf[g] >= 0) raw[cellOf[g]] = cnt[g] ? sum[g] / cnt[g] : 0;
      emit(k, raw, f / D);
    } };
  const centre = [], rad = [], lev = [], cover = [], vp = [], vq = [], frame = [];
  for (let L = 0; L < LEVELS.length; L++) {
    const r = LEVELS[L] * diag, K = Math.max(40, Math.min(KMAX, Math.round(2 * area / (Math.PI * r * r))));
    for (const s of fps(K)) {
      const px = P[s * 3], py = P[s * 3 + 1], pz = P[s * 3 + 2], F = frameAt(px, py, pz, r), P3 = new Float32Array(NVAR * D), Q6 = new Float32Array(NVAR * D); let cov = 0;
      build(px, py, pz, F, r, 0, NROT, (k, rw, cv2) => { if (k === 0) cov = cv2; project(rw, 0, P3, k * D, 3); project(rw, 0, Q6, k * D, 6);
        for (let e = 0; e < D; e++) { P3[(NROT + k) * D + mirror[e]] = P3[k * D + e]; Q6[(NROT + k) * D + mirror[e]] = Q6[k * D + e]; } });
      centre.push([px, py, pz]); rad.push(r); lev.push(L); cover.push(cov); vp.push(P3); vq.push(Q6); frame.push(F);
    }
  }
  // variant k of patch j with its centre moved by (da, db) cells in its own plane, minus nb polynomial terms
  const tmp = new Float32Array(D);
  const shifted = (j, k, da, db, nb, out) => { const F = frame[j], r = rad[j], cs2 = 2 * r / G, c = centre[j], x = c[0] + (da * F[3] + db * F[6]) * cs2, y = c[1] + (da * F[4] + db * F[7]) * cs2, z = c[2] + (da * F[5] + db * F[8]) * cs2; let cv2 = 0;
    build(x, y, z, F, r, k % NROT, k % NROT + 1, (kk, rw, f) => { cv2 = f; project(rw, 0, tmp, 0, nb); });
    if (k >= NROT) for (let e = 0; e < D; e++) out[mirror[e]] = tmp[e]; else out.set(tmp); return cv2; };
  const norms = v => v.map(a => { const o = new Float64Array(NVAR); for (let k = 0; k < NVAR; k++) { let s = 0; for (let e = 0; e < D; e++) s += a[k * D + e] ** 2; o[k] = s; } return o; });
  return { label: model.label, skipFlat: !!model.skipFlat, diag, area, centre, rad, lev, cover, vp, vq, np: norms(vp), nq: norms(vq), n: centre.length, shifted };
}

// ---- best reference for one target vector: the TOP patches by fixed-position score, each refined in position
function best(x, ref, vecs, nrm, skip, nb) {
  const top = [];
  for (let j = 0; j < ref.n; j++) {
    if (ref.cover[j] < .9 || (skip && skip(j))) continue; const y = vecs[j], ny = nrm[j]; let bs = 0, bk = -1;
    for (let k = 0; k < NVAR; k++) { if (ny[k] < 1e-10) continue; let d = 0; const o = k * D; for (let e = 0; e < D; e++) d += x[e] * y[o + e]; const sc = d * d / ny[k]; if (sc > bs) { bs = sc; bk = k; } }
    if (bk >= 0 && (top.length < TOP || bs > top[top.length - 1].sc)) { top.push({ sc: bs, j, k: bk }); top.sort((a, b) => b.sc - a.sc); if (top.length > TOP) top.pop(); }
  }
  let out = null; const y = new Float32Array(D);
  const score = () => { let d = 0, n = 0; for (let e = 0; e < D; e++) { d += x[e] * y[e]; n += y[e] * y[e]; } return n < 1e-10 ? [0, 0] : [d * d / n, d / n]; };
  for (const c of top) {
    let a = 0, b = 0, step = 2, cur = c.sc, sc0 = c.sc, keep = vecs[c.j].slice(c.k * D, c.k * D + D), ks = null;
    while (step >= .125) { let mv = null;
      for (const [da, db] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) { const na = a + da * step, nb2 = b + db * step; if (Math.abs(na) > 4 || Math.abs(nb2) > 4) continue;
        if (ref.shifted(c.j, c.k, na, nb2, nb, y) < .9) continue; const [sc] = score(); if (sc > cur) { cur = sc; mv = [na, nb2]; keep = y.slice(); } }
      if (mv) [a, b] = mv; else step /= 2; }
    if (!out || cur > out.sc) { let d = 0, n = 0; for (let e = 0; e < D; e++) { d += x[e] * keep[e]; n += keep[e] * keep[e]; } out = { sc: cur, sc0, j: c.j, y: keep, s: Math.max(-8, Math.min(8, Math.round(d / (n || 1) * 64) / 64)) }; }
  }
  return out || { j: -1, y: null, s: 0 };
}
const lorenzo = (q, out) => { for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { const c = cellOf[j * G + i]; if (c < 0) continue;
  const l = i ? cellOf[j * G + i - 1] : -1, u = j ? cellOf[(j - 1) * G + i] : -1, ul = i && j ? cellOf[(j - 1) * G + i - 1] : -1;
  out.push(q[c] - (l >= 0 && u >= 0 && ul >= 0 ? q[l] + q[u] - q[ul] : l >= 0 ? q[l] : u >= 0 ? q[u] : 0)); } };
const entropy = sy => { const h = new Map(); for (const s of sy) h.set(s, (h.get(s) || 0) + 1); let e = 0; for (const c of h.values()) e -= c / sy.length * Math.log2(c / sy.length); return e; };
const median = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };

function measure(tgt, other) {
  console.log(`\n${tgt.label}\n  diagonal ${tgt.diag.toFixed(3)}, ${tgt.n} patches, step = diagonal / 2^${BITS}; references from itself (own) and from: ${other.label}`);
  console.log('  size  targets | left-over height RMS, median, % of the patch\'s own   | rebuilt within one step, %  | bits per sample, side information included');
  console.log('   %diag        | own ref  other ref  quadratic  own+quad  other+quad | own ref  quadratic  own+quad | A neigh   B own   Bd own  B other  C quad   D own+q  D other+q');
  for (let L = 0; L < LEVELS.length; L++) {
    const ids = []; let flat = 0, seen = 0;
    for (let i = 0; i < tgt.n && ids.length < TMAX; i++) { if (tgt.lev[i] !== L || tgt.cover[i] < .9) continue; seen++;
      if (tgt.skipFlat && Math.sqrt(tgt.np[i][0] / D) < tgt.diag / 2 ** BITS / tgt.rad[i]) { flat++; continue; } ids.push(i); }
    if (tgt.skipFlat) console.log(`  ${(LEVELS[L] * 100).toFixed(1)}%: ${flat} of ${seen} patches looked at are flat to within one step and are left out`);
    const step = tgt.diag / 2 ** BITS, sy = { A: [], B: [], Bd: [], Bo: [], C: [], Dd: [], Do: [] }, rat = { own: [], oth: [], quad: [], ownq: [], othq: [] }, within = { own: 0, quad: 0, ownq: 0 };
    const q = new Int32Array(D), nOwn = tgt.cover.filter(c => c >= .9).length, nOth = other.cover.filter(c => c >= .9).length;
    for (const i of ids) {
      const r = tgt.rad[i], dn = step / r, xp = tgt.vp[i].subarray(0, D), xq = tgt.vq[i].subarray(0, D), c = tgt.centre[i];
      const skip = j => j === i || Math.hypot(tgt.centre[j][0] - c[0], tgt.centre[j][1] - c[1], tgt.centre[j][2] - c[2]) < r + 1.5 * tgt.rad[j];
      const rms = (x, m) => { let e = 0; for (let k = 0; k < D; k++) e += (x[k] - (m && m.y ? m.s * m.y[k] : 0)) ** 2; return Math.sqrt(e / D); };
      const code = (x, m, dst, direct) => { for (let k = 0; k < D; k++) q[k] = Math.round(x[k] / dn) - (m && m.y ? Math.round(m.s * m.y[k] / dn) : 0); if (direct) for (let k = 0; k < D; k++) direct.push(q[k]); if (dst) lorenzo(q, dst); };
      const base = rms(xp), bq = rms(xq);
      const m1 = best(xp, tgt, tgt.vp, tgt.np, skip, 3), m2 = best(xp, other, other.vp, other.np, null, 3), m3 = best(xq, tgt, tgt.vq, tgt.nq, skip, 6), m4 = best(xq, other, other.vq, other.nq, null, 6);
      const e1 = rms(xp, m1), e2 = rms(xp, m2), e3 = rms(xq, m3), e4 = rms(xq, m4);
      const pc = v => 100 * v / (base || 1e-30); rat.own.push(pc(e1)); rat.oth.push(pc(e2)); rat.quad.push(pc(bq)); rat.ownq.push(pc(e3)); rat.othq.push(pc(e4));
      if (e1 < dn) within.own++; if (bq < dn) within.quad++; if (e3 < dn) within.ownq++;
      code(xp, null, sy.A); code(xp, m1, sy.B, sy.Bd); code(xp, m2, sy.Bo); code(xq, null, sy.C); code(xq, m3, sy.Dd); code(xq, m4, sy.Do);
    }
    if (!ids.length) { console.log(`  ${(LEVELS[L] * 100).toFixed(1).padStart(5)}  none valid`); continue; }
    const sideOwn = (Math.log2(nOwn * NVAR) + SCALE_BITS + SHIFT_BITS) / D, sideOth = (Math.log2(nOth * NVAR) + SCALE_BITS + SHIFT_BITS) / D, sideQ = 3 * COEF_BITS / D, f = (v, w = 8) => v.toFixed(2).padStart(w), p = (v, w) => v.toFixed(0).padStart(w);
    console.log(`  ${(LEVELS[L] * 100).toFixed(1).padStart(5)}  ${String(ids.length).padStart(6)} |${p(median(rat.own), 7)}${p(median(rat.oth), 10)}${p(median(rat.quad), 11)}${p(median(rat.ownq), 10)}${p(median(rat.othq), 12)} |${p(100 * within.own / ids.length, 7)}${p(100 * within.quad / ids.length, 11)}${p(100 * within.ownq / ids.length, 10)} |` +
      `${f(entropy(sy.A))}${f(entropy(sy.B) + sideOwn)}${f(entropy(sy.Bd) + sideOwn, 9)}${f(entropy(sy.Bo) + sideOth, 9)}${f(entropy(sy.C) + sideQ)}${f(entropy(sy.Dd) + sideOwn + sideQ, 10)}${f(entropy(sy.Do) + sideOth + sideQ, 11)}`);
  }
}

const t0 = performance.now(), which = (process.env.SS_MODELS || 'bunny,armadillo,facade').split(',');
const src = { facade: () => facade() }; if (which.includes('town')) { const t = await town(); src.town = () => t; }
for (const s of loadScans(which.filter(w => w !== 'facade' && w !== 'town'), 1)) src[s.label.includes('bunny') ? 'bunny' : 'armadillo'] = () => s;
const prep = {}; for (const w of which) { prep[w] = prepare(src[w](), 11 + which.indexOf(w)); console.log(`prepared ${w}: ${prep[w].n} patches, ${D} samples a patch, ${((performance.now() - t0) / 1000).toFixed(0)} s`); }
for (const w of which) measure(prep[w], prep[which.find(o => o !== w && o !== 'facade' && o !== 'town') || which.find(o => o !== w) || w]);
console.log(`\n${((performance.now() - t0) / 1000).toFixed(0)} s`);
