// Curved packets: does giving each wave packet its surface curvature lower the surface error at a given packet count?
//
//   node resonant/curved_packets.mjs                 (sphere, torus and a bumpy sphere; under a minute)
//   CP_COUNTS=500,2000 CP_RAYS=2000 node resonant/curved_packets.mjs
//
// A CPU model of the tile engine's maths (resonant/compute-engine.js, resonant/engine.html), not the engine itself:
//   field at x = sum_i a_i exp(-(ut + un)) exp(i (K dn_i + ph_i)),  dn_i = (x - p_i) . n_i,
//   ut = |x - p_i|_tangent^2 / (2 st^2), un = dn_i^2 / (2 sn^2); the surface is where the phase of the sum is zero.
//   Phases ph_i are "locked" with the engine's two Jacobi passes so the surface passes through every packet centre.
//   A ray seeds on the nearest front-facing flat disc (radius st) and is refined by the engine's two phase steps;
//   "8 steps" repeats the same step to show what the representation gives when the solver is not the limit.
//   "false hits" are rays that miss the exact shape but find a surface (overhang at the silhouette), in % of all rays.
// Curved: dn_i is replaced by dn_i - h_i(u, v), where h_i = (1/2) qt^T B_i qt is the height of the true surface over
//   the packet's tangent plane (B_i = minus the Hessian of the exact distance function at p_i, so this is the best
//   case: exact curvature, not a fitted one), and the packet's normal tilts to normalize(n_i - B_i qt).
// Fitted: the same, with B_i estimated from how the neighbouring packets' normals turn (no knowledge of the shape).
// MLS: the same weights and offsets with the complex sum replaced by the plain weighted mean of dn (implicit moving
//   least squares), to see whether the zero-phase rule gives a different surface on smooth shapes.
// Two sizing rules: "prop" sets sn = 0.18 st and K = 1.55 / sn (the Sponza page); "fixed" uses wavelength 0.2,
//   sn = 0.05 whatever the count (the engine's built-in smooth models).
// Error is the distance of each found point from the exact surface, as a percentage of the shape's diameter.
// Limits: analytic shapes only, no creases, no clip planes, no 16-bit floats, uniform packet size, exact normals.
const COUNTS = (process.env.CP_COUNTS || '500,1000,2000,4000,8000,16000').split(',').map(Number), RAYS = +process.env.CP_RAYS || 3000;
const seeded = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

const SHAPES = {
  sphere: { diam: 2, area: 4 * Math.PI,
    f: p => Math.hypot(p[0], p[1], p[2]) - 1, g: p => { const l = Math.hypot(p[0], p[1], p[2]); return [p[0] / l, p[1] / l, p[2] / l]; },
    sample: r => { const z = 2 * r() - 1, a = 2 * Math.PI * r(), s = Math.sqrt(1 - z * z); return [s * Math.cos(a), z, s * Math.sin(a)]; } },
  torus: { diam: 2.8, area: 4 * Math.PI * Math.PI * 0.4,
    f: p => Math.hypot(Math.hypot(p[0], p[2]) - 1, p[1]) - .4,
    g: p => { const q = Math.hypot(p[0], p[2]), a = q - 1, d = Math.hypot(a, p[1]); return [a / d * p[0] / q, p[1] / d, a / d * p[2] / q]; },
    sample: r => { for (;;) { const th = 2 * Math.PI * r(), ph = 2 * Math.PI * r(); if (r() * 1.4 > 1 + .4 * Math.cos(th)) continue; const q = 1 + .4 * Math.cos(th); return [q * Math.cos(ph), .4 * Math.sin(th), q * Math.sin(ph)]; } } },
};
{ // bumpy: a sphere whose radius varies by +-10% (curvature changes sign and size). Not an exact distance function,
  // so g returns the unit normal and the error is |F| / |grad F|.
  const A = .1, s = d => Math.sin(4 * d[0]) * Math.sin(4 * d[1]) * Math.sin(4 * d[2]);
  const gs = d => [4 * Math.cos(4 * d[0]) * Math.sin(4 * d[1]) * Math.sin(4 * d[2]), 4 * Math.sin(4 * d[0]) * Math.cos(4 * d[1]) * Math.sin(4 * d[2]), 4 * Math.sin(4 * d[0]) * Math.sin(4 * d[1]) * Math.cos(4 * d[2])];
  const grad = p => { const l = Math.hypot(p[0], p[1], p[2]), d = [p[0] / l, p[1] / l, p[2] / l], g = gs(d), k = g[0] * d[0] + g[1] * d[1] + g[2] * d[2]; return [0, 1, 2].map(i => d[i] - A * (g[i] - k * d[i]) / l); };
  const unit = v => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
  const F = p => { const l = Math.hypot(p[0], p[1], p[2]); return l - 1 - A * s([p[0] / l, p[1] / l, p[2] / l]); };
  const dir = r => { const z = 2 * r() - 1, a = 2 * Math.PI * r(), q = Math.sqrt(1 - z * z); return [q * Math.cos(a), z, q * Math.sin(a)]; };
  const r0 = seeded(3); let acc = 0; const NS = 200000;
  for (let i = 0; i < NS; i++) { const d = dir(r0), rr = 1 + A * s(d), n = unit(grad([d[0] * rr, d[1] * rr, d[2] * rr])); acc += rr * rr / (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]); }
  SHAPES.bumpy = { diam: 2.2, area: 4 * Math.PI * acc / NS, lip: 2, f: F, dist: p => { const g = grad(p); return Math.abs(F(p)) / Math.hypot(g[0], g[1], g[2]); }, g: p => unit(grad(p)),
    sample: r => { const d = dir(r), rr = 1 + A * s(d); return [d[0] * rr, d[1] * rr, d[2] * rr]; } };
}

function build(shape, target, rule) {
  const S = SHAPES[shape], rnd = seeded(7 + target), rho = .8 * Math.sqrt(S.area / target), inv = 1 / rho, cells = new Map(), P = [];
  const key = (a, b, c) => (a * 73856093 ^ b * 19349663 ^ c * 83492791) | 0;
  for (let i = 0; i < 40 * target; i++) {                                // dart throwing: an even set of about `target` points
    const p = S.sample(rnd), c = p.map(v => Math.floor(v * inv)); let ok = true;
    for (let dz = -1; dz <= 1 && ok; dz++) for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1 && ok; dx++) {
      const l = cells.get(key(c[0] + dx, c[1] + dy, c[2] + dz)); if (!l) continue;
      for (const j of l) { const q = P[j]; if ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2 < rho * rho) { ok = false; break; } } }
    if (!ok) continue; const k = key(c[0], c[1], c[2]); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(P.length); P.push(p);
  }
  const n = P.length, h = Math.sqrt(S.area / n), st = 1.1 * h, sn = rule === 'prop' ? .18 * st : .05, K = rule === 'prop' ? 1.55 / sn : 2 * Math.PI / .2;
  const pos = new Float64Array(n * 3), nor = new Float64Array(n * 3), B = new Float64Array(n * 9), e = 1e-5;
  for (let i = 0; i < n; i++) { const p = P[i], g = S.g(p); pos.set(p, i * 3); nor.set(g, i * 3);
    for (let a = 0; a < 3; a++) { const pp = p.slice(), pm = p.slice(); pp[a] += e; pm[a] -= e; const gp = S.g(pp), gm = S.g(pm); for (let b = 0; b < 3; b++) B[i * 9 + b * 3 + a] = -(gp[b] - gm[b]) / (2 * e); } }
  const Rc = Math.sqrt(Math.max(7.5 * st * st, 9.5 * sn * sn)), gi = 1 / Rc, grid = new Map();
  for (let i = 0; i < n; i++) { const k = key(Math.floor(pos[i * 3] * gi), Math.floor(pos[i * 3 + 1] * gi), Math.floor(pos[i * 3 + 2] * gi)); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
  // Fitted curvature: what a build without the exact shape would have. Least-squares fit of how the neighbours'
  // normals turn across the tangent plane (neighbours within 2.2 spacings, Gaussian weights), made symmetric.
  const Bf = new Float64Array(n * 9), rr2 = (2.2 * h) ** 2;
  for (let i = 0; i < n; i++) { const o = i * 3, N = [nor[o], nor[o + 1], nor[o + 2]], a = Math.abs(N[0]) < .7 ? [1, 0, 0] : [0, 1, 0];
    let t1 = [a[1] * N[2] - a[2] * N[1], a[2] * N[0] - a[0] * N[2], a[0] * N[1] - a[1] * N[0]]; const l1 = Math.hypot(...t1); t1 = t1.map(v => v / l1);
    const t2 = [N[1] * t1[2] - N[2] * t1[1], N[2] * t1[0] - N[0] * t1[2], N[0] * t1[1] - N[1] * t1[0]];
    let suu = 0, suv = 0, svv = 0, a00 = 0, a01 = 0, a10 = 0, a11 = 0; const cx = Math.floor(pos[o] * gi), cy = Math.floor(pos[o + 1] * gi), cz = Math.floor(pos[o + 2] * gi);
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const l = grid.get(key(cx + dx, cy + dy, cz + dz)); if (!l) continue;
      for (const j of l) { if (j === i) continue; const q = [pos[j * 3] - pos[o], pos[j * 3 + 1] - pos[o + 1], pos[j * 3 + 2] - pos[o + 2]], d2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2]; if (d2 > rr2) continue;
        const w = Math.exp(-d2 / (2 * h * h)), u = q[0] * t1[0] + q[1] * t1[1] + q[2] * t1[2], v = q[0] * t2[0] + q[1] * t2[1] + q[2] * t2[2], dn = [nor[j * 3] - N[0], nor[j * 3 + 1] - N[1], nor[j * 3 + 2] - N[2]];
        const du = dn[0] * t1[0] + dn[1] * t1[1] + dn[2] * t1[2], dv = dn[0] * t2[0] + dn[1] * t2[1] + dn[2] * t2[2];
        suu += w * u * u; suv += w * u * v; svv += w * v * v; a00 += w * du * u; a01 += w * du * v; a10 += w * dv * u; a11 += w * dv * v; } }
    const det = suu * svv - suv * suv || 1e-30, m00 = -(a00 * svv - a01 * suv) / det, m01 = -(a01 * suu - a00 * suv) / det, m10 = -(a10 * svv - a11 * suv) / det, m11 = -(a11 * suu - a10 * suv) / det, mx = .5 * (m01 + m10);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Bf[i * 9 + r * 3 + c] = m00 * t1[r] * t1[c] + mx * (t1[r] * t2[c] + t2[r] * t1[c]) + m11 * t2[r] * t2[c]; }
  return { S, n, h, st, sn, K, pos, nor, B, Bexact: B, Bfit: Bf, Rc, gi, grid, key, amp: 1 / (2 * Math.PI * 1.21) };
}

// Sum at x. off = per-packet offsets (phase / K). Returns [re, im, weight, nx, ny, nz, mlsNumerator].
function field(M, x, off, curved, out) {
  const { pos, nor, B, st, sn, K, Rc, gi, grid, key, amp } = M, cx = Math.floor(x[0] * gi), cy = Math.floor(x[1] * gi), cz = Math.floor(x[2] * gi);
  let re = 0, im = 0, w = 0, nx = 0, ny = 0, nz = 0, num = 0; const i2t = .5 / (st * st), i2n = .5 / (sn * sn), R2 = Rc * Rc;
  for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const l = grid.get(key(cx + dx, cy + dy, cz + dz)); if (!l) continue;
    for (const i of l) { const o = i * 3, qx = x[0] - pos[o], qy = x[1] - pos[o + 1], qz = x[2] - pos[o + 2], d2 = qx * qx + qy * qy + qz * qz; if (d2 > R2) continue;
      let ax = nor[o], ay = nor[o + 1], az = nor[o + 2]; const dn = qx * ax + qy * ay + qz * az; let dc = dn;
      if (curved) { const tx = qx - dn * ax, ty = qy - dn * ay, tz = qz - dn * az, b = i * 9;
        const bx = B[b] * tx + B[b + 1] * ty + B[b + 2] * tz, by = B[b + 3] * tx + B[b + 4] * ty + B[b + 5] * tz, bz = B[b + 6] * tx + B[b + 7] * ty + B[b + 8] * tz;
        dc = dn - .5 * (tx * bx + ty * by + tz * bz); ax -= bx; ay -= by; az -= bz; const il = 1 / Math.hypot(ax, ay, az); ax *= il; ay *= il; az *= il; }
      const arg = -((d2 - dn * dn) * i2t + dc * dc * i2n); if (arg < -11.5) continue;
      const a = amp * Math.exp(arg), d = dc + off[i], ph = K * d;
      re += a * Math.cos(ph); im += a * Math.sin(ph); w += a; nx += a * ax; ny += a * ay; nz += a * az; num += a * d; } }
  out[0] = re; out[1] = im; out[2] = w; out[3] = nx; out[4] = ny; out[5] = nz; out[6] = num; return out;
}

function lock(M, curved, mls) {                                          // two Jacobi passes, as in the engine's csLock
  let off = new Float64Array(M.n); const o = new Float64Array(7), x = [0, 0, 0];
  for (let it = 0; it < 2; it++) { const nx = new Float64Array(M.n);
    for (let i = 0; i < M.n; i++) { x[0] = M.pos[i * 3]; x[1] = M.pos[i * 3 + 1]; x[2] = M.pos[i * 3 + 2]; field(M, x, off, curved, o);
      nx[i] = off[i] - (mls ? o[6] / Math.max(o[2], 1e-30) : Math.atan2(o[1], o[0]) / M.K); }
    off = nx; }
  return off;
}

function rays(shape, count) {
  const S = SHAPES[shape], rnd = seeded(99), out = [];
  while (out.length < count) {
    const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z), ro = [4 * s * Math.cos(a), 4 * z, 4 * s * Math.sin(a)];
    const tg = [(rnd() * 2 - 1) * S.diam * .55, (rnd() * 2 - 1) * S.diam * .55, (rnd() * 2 - 1) * S.diam * .55], rd = tg.map((v, k) => v - ro[k]), l = Math.hypot(...rd); for (let k = 0; k < 3; k++) rd[k] /= l;
    let t = 0, hit = false; for (let i = 0; i < 4000 && t < 9; i++) { const d = S.f([ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t]); if (d < 1e-9) { hit = true; break; } t += d / (S.lip || 1); }
    out.push({ ro, rd, t: hit ? t : -1 });
  }
  return out;
}

function trace(M, off, curved, mls, R, steps) {
  const { pos, nor, st, K, n } = M, S = M.S, o = new Float64Array(7), graze = .08, tw = .04, r2 = st * st;
  let both = 0, holes = 0, extra = 0, sq = 0, ang = 0; const errs = [];
  for (const { ro, rd, t: tx } of R) {
    let t0 = 1e9;                                                        // seed: nearest front-facing flat disc
    for (let i = 0; i < n; i++) { const j = i * 3, ax = nor[j], ay = nor[j + 1], az = nor[j + 2], dn = rd[0] * ax + rd[1] * ay + rd[2] * az; if (dn >= -.35 * graze) continue;
      const cx = pos[j] - ax * off[i], cy = pos[j + 1] - ay * off[i], cz = pos[j + 2] - az * off[i], t = ((cx - ro[0]) * ax + (cy - ro[1]) * ay + (cz - ro[2]) * az) / dn; if (t <= .05 || t >= t0) continue;
      const qx = ro[0] + rd[0] * t - cx, qy = ro[1] + rd[1] * t - cy, qz = ro[2] + rd[2] * t - cz; if (qx * qx + qy * qy + qz * qz <= r2) t0 = t; }
    let ok = t0 < 1e8, t = t0, nrm = null;
    for (let s = 0; ok && s <= steps; s++) {
      field(M, [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t], off, curved, o);
      const nl = Math.hypot(o[3], o[4], o[5]) + 1e-30, cs = (rd[0] * o[3] + rd[1] * o[4] + rd[2] * o[5]) / nl;
      if (!(o[2] > 1e-5) || cs > -.25 * graze) { ok = false; break; }
      nrm = [o[3] / nl, o[4] / nl, o[5] / nl]; if (s === steps) break;
      const len = mls ? o[2] : Math.hypot(o[0], o[1]), slope = Math.min((rd[0] * o[3] + rd[1] * o[4] + rd[2] * o[5]) / Math.max(len, 1e-20), -tw), lim = Math.PI / K / Math.max(-slope, .25);
      const d = mls ? o[6] / o[2] * (o[2] / Math.max(len, 1e-20)) : Math.atan2(o[1], o[0]) / K;
      t -= Math.max(-lim, Math.min(lim, d / slope));
    }
    if (tx < 0) { if (ok) extra++; continue; }
    if (!ok) { holes++; continue; }
    const p = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t], e = S.dist ? S.dist(p) : Math.abs(S.f(p)), g = S.g(p);
    both++; sq += e * e; errs.push(e); ang += Math.acos(Math.min(1, g[0] * nrm[0] + g[1] * nrm[1] + g[2] * nrm[2]));
  }
  errs.sort((a, b) => a - b); const hits = R.filter(r => r.t >= 0).length;
  return { rms: 100 * Math.sqrt(sq / Math.max(both, 1)) / S.diam, p95: 100 * (errs[Math.floor(errs.length * .95)] || 0) / S.diam, holes: 100 * holes / hits, extra: 100 * extra / R.length, deg: ang / Math.max(both, 1) * 180 / Math.PI };
}

const f = (v, d = 4) => v.toFixed(d).padStart(8);
for (const shape of (process.env.CP_SHAPES || 'sphere,torus,bumpy').split(',')) for (const rule of (process.env.CP_RULES || 'prop,fixed').split(',')) {
  const R = rays(shape, RAYS);
  console.log(`\n${shape}, sizing rule "${rule}", ${RAYS} rays (${R.filter(r => r.t >= 0).length} hit the exact shape). Surface error in % of diameter; normal error in degrees.`);
  console.log('  packets  spacing |  variant          rms%     p95%   holes%  normal |  rms% after 8 steps');
  for (const target of COUNTS) { const M = build(shape, target, rule);
    for (const [name, curved, mls, fit] of [['flat, phase', false, false], ['curved, phase', true, false], ['fitted, phase', true, false, true], ['flat, MLS', false, true], ['curved, MLS', true, true]]) { M.B = fit ? M.Bfit : M.Bexact;
      const off = lock(M, curved, mls), a = trace(M, off, curved, mls, R, 2), b = trace(M, off, curved, mls, R, 8);
      console.log(`  ${String(M.n).padStart(7)}  ${M.h.toFixed(4)}  |  ${name.padEnd(14)}${f(a.rms)} ${f(a.p95)} ${f(a.holes, 2)} ${f(a.deg, 2)} | ${f(b.rms)}   holes ${b.holes.toFixed(2)}   false hits ${a.extra.toFixed(2)}`); }
  }
}
