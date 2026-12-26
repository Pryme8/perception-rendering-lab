// Patches across time: is a frame of moving particles cheaper to store as "chunks of the previous frame, each moved
// by a transform, plus what is left over" than by predicting each particle on its own?
//
//   node thread/temporal_patches.mjs            (needs thread/external/matter-drop.f32 and matter-split.f32)
//   TP_BITS=14 node thread/temporal_patches.mjs (positions on a grid of bounding-box diagonal / 2^bits, default 12)
//
// Data: particle positions from resonant/matter.html, 240 frames at 60 Hz after a reset, recorded in the page with
//   const d = await matter.record('drop', 16384, 240)      // also 'split'
// and saved as float32 [n, frames, x y z ...] (git-ignored; paper/video/recv.mjs has a /data/ route for it).
// Every frame is first rounded to the grid, so all schemes code the same integers without loss and predict only
// from frames the decoder would already have. Particles keep their index from frame to frame.
// Schemes, in bits per particle per frame (empirical entropy of the symbols, pooled over the frames of a segment):
//   A        difference from the particle's previous position
//   B        difference from constant-velocity extrapolation of its two previous positions (no side information)
//   C        the previous frame is cut into chunks by a kd-tree (1, 4, 16 ... chunks; nested, like an octree);
//            each chunk gets one transform fitted to where its particles went: shift (3 numbers), affine (12) or
//            quadratic (30, the "bend function"); the coefficients are quantised and their entropy is charged
//   C layered  the affine coefficients are coded as differences from the parent chunk's transform (coarse to fine)
//   E        the same affine chunks, fitted on top of B's extrapolation, so the chunks only correct what B misses
// Limits: one simulation, two scenarios; the entropy model is a plain histogram per segment; coefficient steps are a
// reasonable choice, not tuned; no comparison with a published dynamic point cloud codec.
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url)), BITS = +process.env.TP_BITS || 12, DEPTHS = [0, 2, 4, 6, 8, 10], EVERY = 3, SEG = 60;

function solve(M, n, rhs) {                                           // n by n system, rhs has n entries per right-hand side
  const k = rhs.length / n, A = Float64Array.from(M), B = Float64Array.from(rhs);
  for (let i = 0; i < n; i++) A[i * n + i] += 1e-9 * (1 + A[i * n + i]);
  for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[p * n + c])) p = r;
    if (p !== c) { for (let j = 0; j < n; j++) { const t = A[c * n + j]; A[c * n + j] = A[p * n + j]; A[p * n + j] = t; } for (let j = 0; j < k; j++) { const t = B[j * n + c]; B[j * n + c] = B[j * n + p]; B[j * n + p] = t; } }
    const d = A[c * n + c] || 1e-30; for (let r = c + 1; r < n; r++) { const f = A[r * n + c] / d; if (!f) continue; for (let j = c; j < n; j++) A[r * n + j] -= f * A[c * n + j]; for (let j = 0; j < k; j++) B[j * n + r] -= f * B[j * n + c]; } }
  for (let j = 0; j < k; j++) for (let r = n - 1; r >= 0; r--) { let s = B[j * n + r]; for (let c = r + 1; c < n; c++) s -= A[r * n + c] * B[j * n + c]; B[j * n + r] = s / (A[r * n + r] || 1e-30); }
  return B;
}
const hist = () => new Map(), add = (h, v) => h.set(v, (h.get(v) || 0) + 1);
const bitsOf = h => { let n = 0, e = 0; for (const c of h.values()) n += c; for (const c of h.values()) e -= c * Math.log2(c / n); return e; };   // total bits

// Ball scene: K points on the surface of every body, placed by its recorded position and rotation. A static body is a
// sphere of its bound radius (rotation is what matters); a morphing body is the scene's own blend (1-s) A + s B of two
// support maps with s taken from its recorded radius, where A is a sphere and B a rounded cube (stand-ins: the real
// shape pairs are not read from the page).
function ballPoints(file, K) {
  const d = new Float32Array(fs.readFileSync(file).buffer.slice(0)), NB = d[0], F = d[1], raw = new Float32Array(2 + NB * K * 3 * F), dirs = [];
  for (let k = 0; k < K; k++) { const y = 1 - 2 * (k + .5) / K, r = Math.sqrt(1 - y * y), a = k * 2.399963; dirs.push([r * Math.cos(a), y, r * Math.sin(a)]); }
  raw[0] = NB * K; raw[1] = F; let morph = 0;
  for (let f = 1; f <= F; f++) for (let i = 0; i < NB; i++) {
    const st = 2 + i * 8, o = 2 + NB * 8 * f + i * 8, mm = d[st + 2], bA = d[st + 6], bB = d[st + 7], r = d[o + 3], [qx, qy, qz, qw] = d.subarray(o + 4, o + 8);
    const mo = mm > 0 && Math.abs(bB - bA) > 1e-4, sB = mo ? Math.min(1, Math.max(0, (r - bA) / (bB - bA))) : 0; if (f === 1 && mm > 0) morph++;
    for (let k = 0; k < K; k++) { const n = dirs[k]; let v = n.map(c => c * (mm > 0 ? bA : r));
      if (mm > 0) v = v.map((c, j) => (1 - sB) * c + sB * bB * (.45 * Math.sign(n[j]) + .221 * n[j]));
      const tx = 2 * (qy * v[2] - qz * v[1]), ty = 2 * (qz * v[0] - qx * v[2]), tz = 2 * (qx * v[1] - qy * v[0]), w = 2 + ((f - 1) * NB * K + i * K + k) * 3;
      raw[w] = d[o] + v[0] + qw * tx + qy * tz - qz * ty; raw[w + 1] = d[o + 1] + v[1] + qw * ty + qz * tx - qx * tz; raw[w + 2] = d[o + 2] + v[2] + qw * tz + qx * ty - qy * tx; } }
  console.log(`\n${NB} bodies (${morph} morphing), ${K} surface points each`);
  return raw;
}
function run(name) {
  const balls = name.startsWith('balls'), K = +process.env.TP_K || 32;
  const file = path.join(here, 'external', balls ? `${name}.f32` : `matter-${name}.f32`); if (!fs.existsSync(file)) { console.log(`missing ${file} (see the header)`); return; }
  const raw = balls ? ballPoints(file, K) : new Float32Array(fs.readFileSync(file).buffer.slice(0)), N = raw[0], F = raw[1], lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 2; i < raw.length; i++) { const k = (i - 2) % 3; if (raw[i] < lo[k]) lo[k] = raw[i]; if (raw[i] > hi[k]) hi[k] = raw[i]; }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), step = diag / 2 ** BITS, Q = new Int32Array(raw.length - 2);
  for (let i = 0; i < Q.length; i++) Q[i] = Math.round((raw[i + 2] - lo[i % 3]) / step);
  const fr = t => Q.subarray(t * N * 3, (t + 1) * N * 3), nb = k => [1, 4, 10, 4][k];
  console.log(`\n${name}: ${N} particles, ${F} frames, box diagonal ${diag.toFixed(2)}, grid step diagonal / 2^${BITS}; every ${EVERY}rd frame scored; raw cost ${3 * BITS} bits a particle`);
  const idx = new Int32Array(N), xs = new Float64Array(N * 3), pred = new Float64Array(N * 3);
  for (let s0 = 2; s0 < F; s0 += SEG) {
    const s1 = Math.min(F, s0 + SEG), H = { A: hist(), B: hist() }, C = DEPTHS.map(() => [0, 1, 2].map(() => ({ res: hist(), coef: [hist(), hist(), hist()], lay: [hist(), hist()], n: 0 }))), E = DEPTHS.map(() => ({ res: hist(), coef: [hist(), hist()] })), mk = () => ({ res: hist(), coef: [hist(), hist(), hist()], lay: [hist(), hist()] }), G = [0, 1, 2, 3].map(mk), GE = [0, 1, 2, 3].map(mk);
    let frames = 0, moved = 0;
    for (let t = s0; t < s1; t += EVERY) {
      const P0 = fr(t - 2), P1 = fr(t - 1), P2 = fr(t); frames++;
      for (let i = 0; i < N * 3; i++) { add(H.A, P2[i] - P1[i]); add(H.B, P2[i] - 2 * P1[i] + P0[i]); moved += Math.abs(P2[i] - P1[i]); }
      for (let i = 0; i < N; i++) idx[i] = i;
      // nested chunks: split the longest axis of the previous frame at the median, depth by depth
      let chunks = [[0, N, null]];                                     // start, end, parent transform
      const split = (a, b) => { const l = [1e9, 1e9, 1e9], h = [-1e9, -1e9, -1e9]; for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) { const v = P1[idx[i] * 3 + k]; if (v < l[k]) l[k] = v; if (v > h[k]) h[k] = v; }
        const ax = h[0] - l[0] > h[1] - l[1] ? (h[0] - l[0] > h[2] - l[2] ? 0 : 2) : (h[1] - l[1] > h[2] - l[2] ? 1 : 2), part = Array.from(idx.subarray(a, b)).sort((p, q) => P1[p * 3 + ax] - P1[q * 3 + ax]); idx.set(part, a); return (a + b) >> 1; };
      const fit = (chunks, src, kind, acc) => { const m = nb(kind), rigid = kind === 3;         // kind 0 shift, 1 affine, 2 quadratic, 3 rigid (shift + rotation)
            for (const ch of chunks) {
              const [a, b] = ch, n = b - a; if (n < m + 2 && kind) { for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) add(acc.res, P2[idx[i] * 3 + k] - (src ? 2 * P1[idx[i] * 3 + k] - P0[idx[i] * 3 + k] : P1[idx[i] * 3 + k])); continue; }
              const c = [0, 0, 0]; for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) { const p = idx[i] * 3 + k, v = src ? 2 * P1[p] - P0[p] : P1[p]; xs[(i - a) * 3 + k] = v; c[k] += v / n; }
              let R = 0; for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { xs[i * 3 + k] -= c[k]; R += xs[i * 3 + k] ** 2; } R = Math.sqrt(R / n) || 1;
              const M = new Float64Array(m * m), rhs = new Float64Array(m * 3), f = new Float64Array(m);
              for (let i = 0; i < n; i++) { const x = xs[i * 3] / R, y = xs[i * 3 + 1] / R, z = xs[i * 3 + 2] / R; f[0] = 1; if (m > 1) { f[1] = x; f[2] = y; f[3] = z; } if (m > 4) { f[4] = x * x; f[5] = y * y; f[6] = z * z; f[7] = x * y; f[8] = y * z; f[9] = z * x; }
                for (let p = 0; p < m; p++) { for (let q = 0; q < m; q++) M[p * m + q] += f[p] * f[q]; for (let k = 0; k < 3; k++) rhs[k * m + p] += f[p] * (P2[idx[a + i] * 3 + k] - c[k] - xs[i * 3 + k]); } }
              const w = solve(M, m, rhs);                              // displacement field, in grid steps, per axis, over x/R
              if (rigid) {                                             // keep the shift and the rotation part of the fitted gradient: 6 numbers
                const sh = [0, 1, 2].map(k => { const v = Math.round(w[k * 4] / .5); add(acc.coef[0], v); return v * .5; });
                const g = (k, j) => w[k * 4 + 1 + j], om = [(g(2, 1) - g(1, 2)) / 2, (g(0, 2) - g(2, 0)) / 2, (g(1, 0) - g(0, 1)) / 2].map(v => { const q = Math.round(v / .25); add(acc.coef[1], q); return q * .25 / R; });
                const th = Math.hypot(...om), ax = th ? om.map(v => v / th) : [1, 0, 0], cs = Math.cos(th), sn = Math.sin(th);
                for (let i = 0; i < n; i++) { const x = xs[i * 3], y = xs[i * 3 + 1], z = xs[i * 3 + 2], dt = (ax[0] * x + ax[1] * y + ax[2] * z) * (1 - cs);
                  const rx = x * cs + (ax[1] * z - ax[2] * y) * sn + ax[0] * dt, ry = y * cs + (ax[2] * x - ax[0] * z) * sn + ax[1] * dt, rz = z * cs + (ax[0] * y - ax[1] * x) * sn + ax[2] * dt, rr = [rx, ry, rz];
                  for (let k = 0; k < 3; k++) add(acc.res, P2[idx[a + i] * 3 + k] - Math.round(rr[k] + c[k] + sh[k])); }
                continue; }
              // quantise: shift to half a step, higher terms so that they move a particle at the chunk radius by a quarter step
              for (let k = 0; k < 3; k++) for (let p = 0; p < m; p++) { const qs = p ? .25 : .5, v = Math.round(w[k * m + p] / qs); add(acc.coef[p === 0 ? 0 : p < 4 ? 1 : 2], v);
                if (!src && kind === 1) { const par = ch[2]; let pv = 0;                                   // parent's prediction of this coefficient
                  if (par) { if (p === 0) { pv = par.w[k * 4]; for (let j = 0; j < 3; j++) pv += par.w[k * 4 + 1 + j] * (c[j] - par.c[j]) / par.R; } else pv = par.w[k * 4 + p] * R / par.R; }
                  add(acc.lay[p ? 1 : 0], v - Math.round(pv / qs)); }
                w[k * m + p] = v * qs; }
              if (!src && kind === 1) ch[3] = { w, c, R };
              for (let i = 0; i < n; i++) { const x = xs[i * 3] / R, y = xs[i * 3 + 1] / R, z = xs[i * 3 + 2] / R; f[0] = 1; if (m > 1) { f[1] = x; f[2] = y; f[3] = z; } if (m > 4) { f[4] = x * x; f[5] = y * y; f[6] = z * z; f[7] = x * y; f[8] = y * z; f[9] = z * x; }
                for (let k = 0; k < 3; k++) { let dsp = 0; for (let p = 0; p < m; p++) dsp += w[k * m + p] * f[p]; add(acc.res, P2[idx[a + i] * 3 + k] - Math.round(xs[i * 3 + k] + c[k] + dsp)); } }
            } };
      if (balls) { const bod = []; for (let i = 0; i < N; i += K) bod.push([i, i + K, null]);        // chunks = the bodies themselves
        for (let kind = 0; kind < 4; kind++) { fit(bod, 0, kind, G[kind]); fit(bod, 1, kind, GE[kind]); } }
      for (let d = 0, di = 0; di < DEPTHS.length; d++) {
        if (d === DEPTHS[di]) {
          for (const src of [0, 1]) for (let kind = src ? 1 : 0; kind < (src ? 2 : 3); kind++) fit(chunks, src, kind, src ? E[di] : C[di][kind]);     // src 0: from the previous frame (C); 1: from the extrapolation (E, affine only)
          di++;
        }
        if (di < DEPTHS.length) { const next = []; for (const ch of chunks) { const mid = split(ch[0], ch[1]), par = ch[3] ?? ch[2]; next.push([ch[0], mid, par], [mid, ch[1], par]); } chunks = next; }
      }
    }
    const per = frames * N, b = h => bitsOf(h) / per, f = v => v.toFixed(2).padStart(7);
    console.log(`  frames ${s0} to ${s1 - 1} (mean move ${(moved / per / 3).toFixed(1)} steps an axis): A previous ${f(b(H.A))}   B extrapolated ${f(b(H.B))}`);
    console.log('     chunks  particles |  C shift  C affine  C affine layered  C quadratic |  E affine on extrapolation   (of which coefficients: affine, layered, quadratic)');
    if (balls) { const t = a => b(a.res) + b(a.coef[0]) + b(a.coef[1]) + b(a.coef[2]), c = a => (b(a.coef[0]) + b(a.coef[1]) + b(a.coef[2])).toFixed(2);
      console.log(`     one chunk per body, from previous:      shift${f(t(G[0]))}  rigid${f(t(G[3]))}  affine${f(t(G[1]))}  quadratic${f(t(G[2]))}   (coefficients ${c(G[0])}, ${c(G[3])}, ${c(G[1])}, ${c(G[2])})`);
      console.log(`     one chunk per body, on extrapolation:   shift${f(t(GE[0]))}  rigid${f(t(GE[3]))}  affine${f(t(GE[1]))}  quadratic${f(t(GE[2]))}   (coefficients ${c(GE[0])}, ${c(GE[3])}, ${c(GE[1])}, ${c(GE[2])})`); }
    DEPTHS.forEach((d, di) => { const cs = C[di], co = k => b(cs[k].coef[0]) + b(cs[k].coef[1]) + b(cs[k].coef[2]), lay = b(cs[1].lay[0]) + b(cs[1].lay[1]), e = E[di];
      console.log(`     ${String(2 ** d).padStart(6)}  ${String(Math.round(N / 2 ** d)).padStart(9)} |${f(b(cs[0].res) + co(0))}${f(b(cs[1].res) + co(1))}  ${f(b(cs[1].res) + lay)}         ${N / 2 ** d < 24 ? '      -' : f(b(cs[2].res) + co(2))}      |${f(b(e.res) + b(e.coef[0]) + b(e.coef[1]))}                      (${co(1).toFixed(2)}, ${lay.toFixed(2)}, ${co(2).toFixed(2)})`); });
  }
}
for (const n of (process.env.TP_SETS || 'drop,split').split(',')) run(n);
