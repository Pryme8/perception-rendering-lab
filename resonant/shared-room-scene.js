// The room: a water tank open to the sky, a dark room, and between them a wall of loose blocks with a thin sluice gate.
// Everything is a box, so the exact scene is a short list that the reference path tracer can test one by one.

export const GRID = { dims: [96, 40, 48], min: [-.037, -.043, -.031], size: [.1, .1, .1] };
export const IN = { x0: .3, x1: 9.3, y0: .3, y1: 3.7, z0: .3, z1: 4.5, wall: 4.2, wallT: .2 };
const COLS = 10, ROWS = 8, CW = (IN.z1 - IN.z0) / COLS, CH = (IN.y1 - IN.y0) / ROWS, GATE = 7;
const qmul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const axes = q => { const [x, y, z, w] = q; return [[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

export class Room {
  constructor() { this.gate = 0; this.reset(); }
  box(lo, hi, col, tag = 0) { return { c: lo.map((v, a) => (v + hi[a]) / 2), h: lo.map((v, a) => (hi[a] - v) / 2), q: [0, 0, 0, 1], col, tag }; }
  reset() {
    const { x0, x1, y0, y1, z0, z1, wall, wallT } = IN, B = (...a) => this.box(...a), grey = [.62, .6, .56], warm = [.7, .62, .5]; this.r = rng(5);
    this.fixed = [B([.1, .1, .1], [x1 + .2, y0, z1 + .2], [.5, .48, .45], 0), B([.1, y0, .1], [x0, y1, z1 + .2], grey, 1), B([x1, y0, .1], [x1 + .2, y1, z1 + .2], [.72, .22, .16], 2), B([x0, y0, .1], [x1, y1, z0], grey, 3), B([x0, y0, z1], [x1, y1, z1 + .2], grey, 4), B([wall, y1, .1], [x1 + .2, y1 + .17, z1 + .2], grey, 5),
      B([1.55, y0, 1.95], [2.05, 1.93, 2.45], [.4, .38, .36]), B([1.45, 1.93, 1.85], [2.15, 2.03, 2.55], [.25, .23, .22]),                       // stand for the smoke source
      B([7.2, y0, .9], [8.0, 1.15, 1.7], [.16, .42, .62]), B([7.35, 1.15, 1.05], [7.85, 1.65, 1.55], [.75, .6, .15]), B([6.2, y0, 3.3], [8.4, .85, 4.0], warm)];
    for (const b of this.fixed) b.skip = [0, 1, 2].map(a => [-1, 1].map(s => { const p = (a + 1) % 3, q = (a + 2) % 3; return this.fixed.some(o => o !== b && [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]].every(([i, j]) => { const v = [...b.c]; v[a] += s * (b.h[a] + .001); v[p] += i * (b.h[p] - .001); v[q] += j * (b.h[q] - .001); return v.every((x, k) => Math.abs(x - o.c[k]) <= o.h[k]); })); }));   // faces flat against another solid
    this.chunks = []; const inset = 0;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) { if (r === 0 && c === GATE) continue; const t = .92 + .16 * this.r(), b = this.box([wall, y0 + r * CH + inset, z0 + c * CW + inset], [wall + wallT, y0 + (r + 1) * CH - inset, z0 + (c + 1) * CW - inset], [.66 * t, .5 * t, .38 * t]); Object.assign(b, { r, k: c, c0: [...b.c], loose: false, v: [0, 0, 0], w: [0, 0, 0], still: 0 }); this.chunks.push(b); }
    this.at = (r, c) => this.chunks.find(b => b.r === r && b.k === c && !b.loose); this.changed = 0;
  }
  gateBox() { const z = IN.z0 + GATE * CW; const b = this.box([IN.wall + .09, IN.y0 - .03 + this.gate, z - .03], [IN.wall + .11, IN.y0 + CH + .03 + this.gate, z + CW + .03], [.35, .38, .42]); b.skip = [[false, false], [this.gate < .03, true], [true, true]]; return b; }   // its edges sit in slots inside the wall
  /** True open area of the sluice, m2. */
  gateArea() { return CW * Math.max(0, Math.min(CH, this.gate - .03)); }
  boxes() { return [...this.fixed, ...this.chunks, this.gateBox()]; }
  /** Knock blocks out around a point of the wall. */
  hit(y, z, radius = .85, power = 3.2) { for (const b of this.chunks) { if (b.loose) continue; const d = Math.hypot(b.c[1] - y, b.c[2] - z); if (d > radius) continue; const f = power * (1.15 - .6 * d / radius); b.loose = true; b.v = [f * (.8 + .4 * this.r()), .9 * (this.r() - .2), 1.2 * (b.c[2] - z) + .5 * (this.r() - .5)]; b.w = [0, 1, 2].map(() => 5 * (this.r() - .5)); b.h = b.h.map(h => h * .97); } this.changed = 90; }
  /** Small rigid-body step: boxes against the floor and the walls corner by corner, blocks against each other as balls. */
  step(dt) {
    let moving = 0; const L = this.chunks.filter(b => b.loose), sub = 4, h = dt / sub;
    for (let s = 0; s < sub; s++) for (const b of L) { if (b.still > 40) continue; moving++; b.v[1] -= 9.81 * h; const A = axes(b.q), m = 1, I = [0, 1, 2].map(a => m / 3 * (b.h[(a + 1) % 3] ** 2 + b.h[(a + 2) % 3] ** 2));
        const inv = v => { const l = A.map((x, a) => dot(x, v) / I[a]); return [0, 1, 2].map(i => A[0][i] * l[0] + A[1][i] * l[1] + A[2][i] * l[2]); };
        const corner = i => [0, 1, 2].map(j => A[0][j] * b.h[0] * (i & 1 ? 1 : -1) + A[1][j] * b.h[1] * (i & 2 ? 1 : -1) + A[2][j] * b.h[2] * (i & 4 ? 1 : -1)), push = (n, r, depth) => { const vp = cross(b.w, r).map((x, a) => x + b.v[a]), vn = dot(vp, n), rn = cross(r, n), K = 1 + dot(rn, inv(rn)), jn = Math.max(0, (-1.15 * vn + 8 * Math.max(0, depth - .003)) / K) * .6; if (jn <= 0) return;
            const tv = vp.map((x, a) => x - n[a] * vn), tl = Math.hypot(...tv) || 1, t = tv.map(x => -x / tl), rt = cross(r, t), jt = Math.min(.6 * jn, tl / (1 + dot(rt, inv(rt)))), j = n.map((x, a) => x * jn + t[a] * jt), dw = inv(cross(r, j)); for (let a = 0; a < 3; a++) { b.v[a] += j[a]; b.w[a] += dw[a]; } };
        const touch = (n, lim) => { for (let i = 0; i < 8; i++) { const r = corner(i), depth = lim - dot(n, r) - dot(n, b.c); if (depth > 0) push(n, r, depth); } };
        // furniture: a block's corner in a box goes out by the nearest face, and a box's corner in a block pushes the block away
        for (const o of this.fixed) { if (o.tag !== undefined && o.tag !== 0 || o === this.fixed[0]) continue; if (b.c.some((v, a) => Math.abs(v - o.c[a]) > o.h[a] + .42)) continue;
          const out = q => { let a = 0, m = 1e9; for (let k = 0; k < 3; k++) { const d = o.h[k] - Math.abs(q[k] - o.c[k]); if (d < m && !(k === 1 && q[1] < o.c[1])) { m = d; a = k; } } const n = [0, 0, 0]; n[a] = Math.sign(q[a] - o.c[a]) || 1; return [n, m]; };
          for (let i = 0; i < 8; i++) { const r = corner(i), q = r.map((v, a) => v + b.c[a]); if (q.every((v, a) => Math.abs(v - o.c[a]) < o.h[a])) push(out(q)[0], r, out(q)[1]); }
          for (let i = 0; i < 27; i++) { const t = [i % 3 - 1, (i / 3 | 0) % 3 - 1, (i / 9 | 0) - 1], q = o.c.map((v, a) => t[a] ? v + t[a] * o.h[a] : Math.min(v + o.h[a], Math.max(v - o.h[a], b.c[a]))), r = q.map((v, a) => v - b.c[a]), l = A.map((x, a) => dot(x, r)); if (t.filter(v => v).length < 1 || l.some((v, a) => Math.abs(v) >= b.h[a])) continue;
            let a = 0, m = 1e9; for (let k = 0; k < 3; k++) { const d = b.h[k] - Math.abs(l[k]); if (d < m) { m = d; a = k; } } push(A[a].map(v => -v * (Math.sign(l[a]) || 1)), r, m); } }
        touch([0, 1, 0], IN.y0); touch([-1, 0, 0], -IN.x1); touch([0, 0, 1], IN.z0); touch([0, 0, -1], -IN.z1); if (b.c[0] > IN.wall + .45) touch([1, 0, 0], IN.wall + IN.wallT);
        for (const o of L) if (o !== b) { const d = b.c.map((x, a) => x - o.c[a]), l = Math.hypot(...d), R = .33; if (l < R && l > 1e-4) { const n = d.map(x => x / l), vn = dot(b.v, n) - dot(o.v, n), j = Math.max(0, -vn * .6 + 6 * (R - l)) * .5; for (let a = 0; a < 3; a++) b.v[a] += n[a] * j; } }
        for (let a = 0; a < 3; a++) { b.v[a] *= 1 - .3 * h; b.w[a] *= 1 - 1.5 * h; b.c[a] += b.v[a] * h; } const dq = qmul([b.w[0] * h / 2, b.w[1] * h / 2, b.w[2] * h / 2, 0], b.q); b.q = b.q.map((x, i) => x + dq[i]); const l = Math.hypot(...b.q); b.q = b.q.map(x => x / l);
        b.still = Math.hypot(...b.v) + .2 * Math.hypot(...b.w) < .12 ? b.still + 1 / sub : 0; }
    if (moving) this.changed = Math.max(this.changed, 90); else if (this.changed) this.changed--; return moving;
  }
  /** Triangles for the cells and for drawing, 12 floats each. Faces between blocks that still stand are left out. */
  triangles(out, edge = 0) {
    if (edge) return this.rough(out, edge); const u = new Uint32Array(out.buffer); let n = 0; const F = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
    for (const b of this.boxes()) { const A = axes(b.q), col = (b.col.reduce((s, v, i) => s | Math.round(Math.sqrt(v) * 255) << 8 * i, 0) | (b.loose ? 2 + this.chunks.indexOf(b) : 1) << 24) >>> 0;
      for (const [a, p, q] of F) for (const s of [-1, 1]) { if (b.skip?.[a][(s + 1) / 2]) continue; if (b.r !== undefined && !b.loose && a > 0) { const nr = b.r + (a === 1 ? s : 0), nk = b.k + (a === 2 ? s : 0); if (nr < 0 || nr >= ROWS || nk < 0 || nk >= COLS || this.at(nr, nk)) continue; }
          const v = (i, j) => b.c.map((x, k) => x + s * A[a][k] * b.h[a] + i * A[p][k] * b.h[p] + s * j * A[q][k] * b.h[q]), c = [v(-1, -1), v(1, -1), v(1, 1), v(-1, 1)];
          for (const t of [[0, 1, 2], [0, 2, 3]]) { const o = n++ * 12; for (let i = 0; i < 3; i++) out.set(c[t[i]], o + i * 4); u[o + 3] = col; out[o + 7] = 0; out[o + 11] = b.tag || 0; } } }
    return n; }
  /** The same solids with rough rock surfaces cut into triangles of about the given edge length. The bumps follow the place a point had when the wall stood, so joints stay shut. */
  rough(out, edge) {
    const u = new Uint32Array(out.buffer); let n = 0; const A2 = .012, bump = p => [0, 1, 2].map(a => { const q = p[(a + 1) % 3], r = p[(a + 2) % 3], s = p[a]; return A2 * (Math.sin(17.3 * q + 5.1 * r + a) * Math.cos(13.7 * r - 6.3 * s + 2 * a) + .5 * Math.sin(41.1 * r + 23.9 * q + 3 * a) * Math.cos(37.7 * s + 19.1 * q)); });
    for (const b of this.boxes()) { const A = axes(b.q), col = (b.col.reduce((s, v, i) => s | Math.round(Math.sqrt(v) * 255) << 8 * i, 0) | (b.loose ? 2 + this.chunks.indexOf(b) : 1) << 24) >>> 0, thin = Math.min(...b.h) < .03, rest = b.c0 || b.c;
      for (const [a, p, q] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const s of [-1, 1]) { if (b.skip?.[a][(s + 1) / 2]) continue; if (b.r !== undefined && !b.loose && a > 0) { const nr = b.r + (a === 1 ? s : 0), nk = b.k + (a === 2 ? s : 0); if (nr < 0 || nr >= ROWS || nk < 0 || nk >= COLS || this.at(nr, nk)) continue; }
        const N = thin ? 1 : Math.max(1, Math.round(2 * b.h[p] / edge)), M = thin ? 1 : Math.max(1, Math.round(2 * b.h[q] / edge)), W = N + 1, V = new Float64Array(W * (M + 1) * 3); for (let j = 0; j <= M; j++) for (let i = 0; i <= N; i++) { const l = [0, 0, 0]; l[a] = s * b.h[a]; l[p] = (2 * i / N - 1) * b.h[p]; l[q] = s * (2 * j / M - 1) * b.h[q]; const d = thin ? [0, 0, 0] : bump(l.map((x, k) => x + rest[k])); for (let k = 0; k < 3; k++) l[k] += d[k]; for (let k = 0; k < 3; k++) V[(j * W + i) * 3 + k] = b.c[k] + A[0][k] * l[0] + A[1][k] * l[1] + A[2][k] * l[2]; }
        for (let j = 0; j < M; j++) for (let i = 0; i < N; i++) { const c = [j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i]; for (const t of [[0, 1, 2], [0, 2, 3]]) { const o = n++ * 12; if (o + 12 > out.length) throw new Error('triangle buffer too small'); for (let v = 0; v < 3; v++) for (let k = 0; k < 3; k++) out[o + v * 4 + k] = V[c[t[v]] * 3 + k]; u[o + 3] = col; out[o + 7] = 0; out[o + 11] = b.tag || 0; } } } }
    return n; }
  /** Points on the triangles themselves that face the tank or the dark room. */
  triPoints(data, nT, n, seed = 7) { const r = rng(seed), at = new Float64Array(nT); let sum = 0; for (let i = 0; i < nT; i++) { const o = i * 12, e = [0, 1, 2].map(k => data[o + 4 + k] - data[o + k]), f = [0, 1, 2].map(k => data[o + 8 + k] - data[o + k]); at[i] = sum += Math.hypot(...cross(e, f)) / 2; } const out = [];
    for (let g = 0; g < n * 80 && out.length < n; g++) { const x = r() * sum; let a = 0, b = nT - 1; while (a < b) { const m = a + b >> 1; if (at[m] < x) a = m + 1; else b = m; } const o = a * 12; let u = r(), v = r(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const e = [0, 1, 2].map(k => data[o + 4 + k] - data[o + k]), f = [0, 1, 2].map(k => data[o + 8 + k] - data[o + k]), N = cross(e, f), l = Math.hypot(...N), nn = N.map(x => x / l), p = e.map((x, k) => data[o + k] + x * u + f[k] * v), q = p.map((x, k) => x + nn[k] * .045);
      if (q[0] < IN.x0 || q[0] > IN.x1 || q[1] < IN.y0 || q[1] > IN.y1 || q[2] < IN.z0 || q[2] > IN.z1 || this.inside(q)) continue; out.push({ p, n: nn, dark: p[0] > IN.wall + .1 }); } return out; }
  /** Exact boxes for the reference: centre, three axes with half sizes, colour. */
  exact() { const B = this.boxes(), d = new Float32Array(B.length * 20); B.forEach((b, i) => { const A = axes(b.q); d.set([...b.c, 0, ...A[0], b.h[0], ...A[1], b.h[1], ...A[2], b.h[2], ...b.col, 0], i * 20); }); return { data: d, n: B.length }; }
  inside(p, skip) { return this.boxes().some((b, i) => { if (i === skip) return false; const A = axes(b.q), d = p.map((x, a) => x - b.c[a]); return A.every((x, a) => Math.abs(dot(x, d)) < b.h[a]); }); }
  /** Points on surfaces that face the tank or the dark room, by area: position, normal, colour. */
  points(n, seed = 7) { const r = rng(seed), B = this.boxes(), faces = []; let sum = 0; B.forEach((b, i) => { const A = axes(b.q); for (let a = 0; a < 3; a++) for (const s of [-1, 1]) { const p = (a + 1) % 3, q = (a + 2) % 3; faces.push({ b, i, A, a, s, p, q, at: sum += b.h[p] * b.h[q] }); } }); const out = [];
    for (let g = 0; g < n * 60 && out.length < n; g++) { const x = r() * sum, f = faces.find(e => e.at >= x), { b, A, a, s, p, q } = f, i = 2 * r() - 1, j = 2 * r() - 1, N = A[a].map(v => v * s), P = b.c.map((v, k) => v + N[k] * b.h[a] + i * A[p][k] * b.h[p] + j * A[q][k] * b.h[q]), o = P.map((v, k) => v + N[k] * .004);
      if (o[0] < IN.x0 || o[0] > IN.x1 || o[1] < IN.y0 || o[1] > IN.y1 || o[2] < IN.z0 || o[2] > IN.z1 || this.inside(o, f.i)) continue; out.push({ p: P, n: N, col: b.col, dark: P[0] > IN.wall + .1 }); } return out; }
}
