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

function run(name) {
  const file = path.join(here, 'external', `matter-${name}.f32`); if (!fs.existsSync(file)) { console.log(`missing ${file} (see the header)`); return; }
  const raw = new Float32Array(fs.readFileSync(file).buffer.slice(0)), N = raw[0], F = raw[1], lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 2; i < raw.length; i++) { const k = (i - 2) % 3; if (raw[i] < lo[k]) lo[k] = raw[i]; if (raw[i] > hi[k]) hi[k] = raw[i]; }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), step = diag / 2 ** BITS, Q = new Int32Array(raw.length - 2);
  for (let i = 0; i < Q.length; i++) Q[i] = Math.round((raw[i + 2] - lo[i % 3]) / step);
  const fr = t => Q.subarray(t * N * 3, (t + 1) * N * 3), nb = k => [1, 4, 10][k];
  console.log(`\n${name}: ${N} particles, ${F} frames, box diagonal ${diag.toFixed(2)}, grid step diagonal / 2^${BITS}; every ${EVERY}rd frame scored; raw cost ${3 * BITS} bits a particle`);
  const idx = new Int32Array(N), xs = new Float64Array(N * 3), pred = new Float64Array(N * 3);
  for (let s0 = 2; s0 < F; s0 += SEG) {
    const s1 = Math.min(F, s0 + SEG), H = { A: hist(), B: hist() }, C = DEPTHS.map(() => [0, 1, 2].map(() => ({ res: hist(), coef: [hist(), hist(), hist()], lay: [hist(), hist()], n: 0 }))), E = DEPTHS.map(() => ({ res: hist(), coef: [hist(), hist()] }));
    let frames = 0, moved = 0;
    for (let t = s0; t < s1; t += EVERY) {
      const P0 = fr(t - 2), P1 = fr(t - 1), P2 = fr(t); frames++;
      for (let i = 0; i < N * 3; i++) { add(H.A, P2[i] - P1[i]); add(H.B, P2[i] - 2 * P1[i] + P0[i]); moved += Math.abs(P2[i] - P1[i]); }
      for (let i = 0; i < N; i++) idx[i] = i;
      // nested chunks: split the longest axis of the previous frame at the median, depth by depth
      let chunks = [[0, N, null]];                                     // start, end, parent transform
      const split = (a, b) => { const l = [1e9, 1e9, 1e9], h = [-1e9, -1e9, -1e9]; for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) { const v = P1[idx[i] * 3 + k]; if (v < l[k]) l[k] = v; if (v > h[k]) h[k] = v; }
        const ax = h[0] - l[0] > h[1] - l[1] ? (h[0] - l[0] > h[2] - l[2] ? 0 : 2) : (h[1] - l[1] > h[2] - l[2] ? 1 : 2), part = Array.from(idx.subarray(a, b)).sort((p, q) => P1[p * 3 + ax] - P1[q * 3 + ax]); idx.set(part, a); return (a + b) >> 1; };
      for (let d = 0, di = 0; di < DEPTHS.length; d++) {
        if (d === DEPTHS[di]) {
          for (const src of [0, 1]) for (let kind = src ? 1 : 0; kind < (src ? 2 : 3); kind++) {     // src 0: from the previous frame (C); 1: from the extrapolation (E, affine only)
            const acc = src ? E[di] : C[di][kind], m = nb(kind);
            for (const ch of chunks) {
              const [a, b] = ch, n = b - a; if (n < m + 2 && kind) { for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) add(acc.res, P2[idx[i] * 3 + k] - (src ? 2 * P1[idx[i] * 3 + k] - P0[idx[i] * 3 + k] : P1[idx[i] * 3 + k])); continue; }
              const c = [0, 0, 0]; for (let i = a; i < b; i++) for (let k = 0; k < 3; k++) { const p = idx[i] * 3 + k, v = src ? 2 * P1[p] - P0[p] : P1[p]; xs[(i - a) * 3 + k] = v; c[k] += v / n; }
              let R = 0; for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { xs[i * 3 + k] -= c[k]; R += xs[i * 3 + k] ** 2; } R = Math.sqrt(R / n) || 1;
              const M = new Float64Array(m * m), rhs = new Float64Array(m * 3), f = new Float64Array(m);
              for (let i = 0; i < n; i++) { const x = xs[i * 3] / R, y = xs[i * 3 + 1] / R, z = xs[i * 3 + 2] / R; f[0] = 1; if (m > 1) { f[1] = x; f[2] = y; f[3] = z; } if (m > 4) { f[4] = x * x; f[5] = y * y; f[6] = z * z; f[7] = x * y; f[8] = y * z; f[9] = z * x; }
                for (let p = 0; p < m; p++) { for (let q = 0; q < m; q++) M[p * m + q] += f[p] * f[q]; for (let k = 0; k < 3; k++) rhs[k * m + p] += f[p] * (P2[idx[a + i] * 3 + k] - c[k] - xs[i * 3 + k]); } }
              const w = solve(M, m, rhs);                              // displacement field, in grid steps, per axis, over x/R
              // quantise: shift to half a step, higher terms so that they move a particle at the chunk radius by a quarter step
              for (let k = 0; k < 3; k++) for (let p = 0; p < m; p++) { const qs = p ? .25 : .5, v = Math.round(w[k * m + p] / qs); add(acc.coef[p === 0 ? 0 : p < 4 ? 1 : 2], v);
                if (!src && kind === 1) { const par = ch[2]; let pv = 0;                                   // parent's prediction of this coefficient
                  if (par) { if (p === 0) { pv = par.w[k * 4]; for (let j = 0; j < 3; j++) pv += par.w[k * 4 + 1 + j] * (c[j] - par.c[j]) / par.R; } else pv = par.w[k * 4 + p] * R / par.R; }
                  add(acc.lay[p ? 1 : 0], v - Math.round(pv / qs)); }
                w[k * m + p] = v * qs; }
              if (!src && kind === 1) ch[3] = { w, c, R };
              for (let i = 0; i < n; i++) { const x = xs[i * 3] / R, y = xs[i * 3 + 1] / R, z = xs[i * 3 + 2] / R; f[0] = 1; if (m > 1) { f[1] = x; f[2] = y; f[3] = z; } if (m > 4) { f[4] = x * x; f[5] = y * y; f[6] = z * z; f[7] = x * y; f[8] = y * z; f[9] = z * x; }
                for (let k = 0; k < 3; k++) { let dsp = 0; for (let p = 0; p < m; p++) dsp += w[k * m + p] * f[p]; add(acc.res, P2[idx[a + i] * 3 + k] - Math.round(xs[i * 3 + k] + c[k] + dsp)); } }
            }
          }
          di++;
        }
        if (di < DEPTHS.length) { const next = []; for (const ch of chunks) { const mid = split(ch[0], ch[1]), par = ch[3] ?? ch[2]; next.push([ch[0], mid, par], [mid, ch[1], par]); } chunks = next; }
      }
    }
    const per = frames * N, b = h => bitsOf(h) / per, f = v => v.toFixed(2).padStart(7);
    console.log(`  frames ${s0} to ${s1 - 1} (mean move ${(moved / per / 3).toFixed(1)} steps an axis): A previous ${f(b(H.A))}   B extrapolated ${f(b(H.B))}`);
    console.log('     chunks  particles |  C shift  C affine  C affine layered  C quadratic |  E affine on extrapolation   (of which coefficients: affine, layered, quadratic)');
    DEPTHS.forEach((d, di) => { const cs = C[di], co = k => b(cs[k].coef[0]) + b(cs[k].coef[1]) + b(cs[k].coef[2]), lay = b(cs[1].lay[0]) + b(cs[1].lay[1]), e = E[di];
      console.log(`     ${String(2 ** d).padStart(6)}  ${String(Math.round(N / 2 ** d)).padStart(9)} |${f(b(cs[0].res) + co(0))}${f(b(cs[1].res) + co(1))}  ${f(b(cs[1].res) + lay)}         ${N / 2 ** d < 24 ? '      -' : f(b(cs[2].res) + co(2))}      |${f(b(e.res) + b(e.coef[0]) + b(e.coef[1]))}                      (${co(1).toFixed(2)}, ${lay.toFixed(2)}, ${co(2).toFixed(2)})`); });
  }
}
for (const n of (process.env.TP_SETS || 'drop,split').split(',')) run(n);
