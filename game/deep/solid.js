// Everything a body can touch. A stone is a convex shape, kept as its flat sides (nx, ny, nz, d: inside where n·p < d); a root is a string of balls.
// Shapes stand in a grid of 2 m columns, so a question about one place only looks at the few shapes there. Things that move (doors, the raft) are bodies:
// they are asked separately and carry whoever stands on them. No graphics here: the same file runs in the page and in the test (deep/test.mjs).
const D = Math.PI / 180, CELL = 2, NEAR = [];
export const mul = (a, b) => { const o = new Float64Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[i * 4 + j] = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j] + a[i * 4 + 3] * b[12 + j]; return o; };
const M = (...r) => Float64Array.from(r), rx = a => { const c = Math.cos(a), s = Math.sin(a); return M(1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1); }, ry = a => { const c = Math.cos(a), s = Math.sin(a); return M(c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1); }, rz = a => { const c = Math.cos(a), s = Math.sin(a); return M(c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); };
/** Where an item of layout.json stands (the plan has z up, the scene has y up). Row vectors, the same numbers as a Babylon matrix. */
export function placing(q) { let m = M(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); if (q.s) m = M(q.s[0], 0, 0, 0, 0, q.s[2], 0, 0, 0, 0, q.s[1], 0, 0, 0, 0, 1); if (q.roll) m = mul(m, rz(-q.roll * D)); if (q.lie) m = mul(m, rx(-90 * D)); if (q.tilt) m = mul(m, rx(q.tilt * D)); m = mul(m, ry(q.a * D)); m[12] = q.x; m[13] = q.z; m[14] = -q.y; return m; }
function shape(h, m, out = { n: new Float32Array(h.n.length), lo: [0, 0, 0], hi: [0, 0, 0], ball: null, body: null }) {
  const { lo, hi } = out; if (h.ball) { const [x, y, z, r] = h.ball, c = [0, 1, 2].map(k => x * m[k] + y * m[4 + k] + z * m[8 + k] + m[12 + k]), s = r * Math.hypot(m[0], m[1], m[2]); out.ball = [...c, s]; for (let k = 0; k < 3; k++) lo[k] = c[k] - s, hi[k] = c[k] + s; return out; }
  // a side turns with the inverse transpose
  const [a, b, c, , d, e, f, , g, i, j] = m, A = e * j - f * i, B = f * g - d * j, C = d * i - e * g, det = a * A + b * B + c * C, I = [A, B, C, c * i - b * j, a * j - c * g, b * g - a * i, b * f - c * e, c * d - a * f, a * e - b * d].map(v => v / det);
  for (let q = 0; q < h.n.length; q += 4) { const x = h.n[q], y = h.n[q + 1], z = h.n[q + 2]; let X = x * I[0] + y * I[3] + z * I[6], Y = x * I[1] + y * I[4] + z * I[7], Z = x * I[2] + y * I[5] + z * I[8]; const l = 1 / Math.hypot(X, Y, Z); out.n[q] = X *= l; out.n[q + 1] = Y *= l; out.n[q + 2] = Z *= l; out.n[q + 3] = -h.n[q + 3] * l + X * m[12] + Y * m[13] + Z * m[14]; }
  lo.fill(1e9); hi.fill(-1e9); for (let q = 0; q < h.v.length; q += 3) for (let k = 0; k < 3; k++) { const p = h.v[q] * m[k] + h.v[q + 1] * m[4 + k] + h.v[q + 2] * m[8 + k] + m[12 + k]; if (p < lo[k]) lo[k] = p; if (p > hi[k]) hi[k] = p; } return out;
}
export function createSolid(buffer, items, moving = () => false) {
  const len = new DataView(buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, len))), F = new Float32Array(buffer, 4 + len), P = {}, grid = new Map(), bodies = []; let at = 0, count = 0;
  for (const [k, p] of Object.entries(head.pieces)) { const L = P[k] = []; for (const [n, v] of p.hulls) { L.push({ n: F.subarray(at, at + n * 4), v: F.subarray(at + n * 4, at + n * 4 + v * 3) }); at += n * 4 + v * 3; } for (let i = 0; i < p.balls; i++, at += 4) L.push({ n: [], ball: F.subarray(at, at + 4) }); }
  const add = s => { count++; for (let x = Math.floor(s.lo[0] / CELL); x <= Math.floor(s.hi[0] / CELL); x++) for (let z = Math.floor(s.lo[2] / CELL); z <= Math.floor(s.hi[2] / CELL); z++) { const k = x * 4096 + z; let c = grid.get(k); if (!c) grid.set(k, c = []); c.push(s); } };
  for (const q of items) { if (!P[q.p]) continue; const m = placing(q); if (moving(q)) { const b = { item: q, on: true, m, was: m, local: P[q.p], shapes: P[q.p].map(h => shape(h, m)) }; b.shapes.forEach(s => s.body = b); b.set = t => { b.was = b.m; b.m = t; b.shapes.forEach((s, i) => shape(b.local[i], t, s)); }; bodies.push(b); } else for (const h of P[q.p]) { const s = shape(h, m); s.item = q; add(s); } }
  /** Lowers or raises fixed stones for which test(item) is true. They stay in the columns of the grid they stand in. */
  const groups = new Map(); function shift(test, dy) { let L = groups.get(test); if (!L) { const s = new Set(); for (const c of grid.values()) for (const q of c) if (!q.ball && test(q.item)) s.add(q); groups.set(test, L = [...s]); } for (const s of L) { for (let q = 0; q < s.n.length; q += 4) s.n[q + 3] += s.n[q + 1] * dy; s.lo[1] += dy; s.hi[1] += dy; } return L.length; }
  let stamp = 0;
  /** The shapes that reach into a box. */
  function near(x0, y0, z0, x1, y1, z1, out = NEAR) {
    out.length = 0; stamp++; const take = s => { if (s.stamp !== stamp && s.lo[0] < x1 && s.hi[0] > x0 && s.lo[1] < y1 && s.hi[1] > y0 && s.lo[2] < z1 && s.hi[2] > z0) s.stamp = stamp, out.push(s); };
    for (let x = Math.floor(x0 / CELL); x <= Math.floor(x1 / CELL); x++) for (let z = Math.floor(z0 / CELL); z <= Math.floor(z1 / CELL); z++) { const c = grid.get(x * 4096 + z); if (c) for (const s of c) take(s); } for (const b of bodies) if (b.on) for (const s of b.shapes) take(s); return out;
  }
  /** Distance between a shape and an upright line from y0 to y1, and the way out; below zero they overlap. */
  function apart(s, x, y0, y1, z, out) {
    if (s.ball) { const [a, b, c, r] = s.ball, y = Math.min(Math.max(b, y0), y1), dx = x - a, dy = y - b, dz = z - c, l = Math.hypot(dx, dy, dz) || 1e-6; out[0] = dx / l; out[1] = dy / l; out[2] = dz / l; return l - r; }
    let m = -1e9; const n = s.n; for (let q = 0; q < n.length; q += 4) { const d = n[q] * x + n[q + 1] * (n[q + 1] > 0 ? y0 : y1) + n[q + 2] * z - n[q + 3]; if (d > m) m = d, out[0] = n[q], out[1] = n[q + 1], out[2] = n[q + 2]; } return m;
  }
  /** The stretch of an upright line through (x, z) that lies inside a shape: [low, high, how flat the top is], or null. */
  function column(s, x, z, out) {
    if (x < s.lo[0] || x > s.hi[0] || z < s.lo[2] || z > s.hi[2]) return null; if (s.ball) { const [a, b, c, r] = s.ball, q = r * r - (x - a) ** 2 - (z - c) ** 2; if (q <= 0) return null; const h = Math.sqrt(q); out[0] = b - h; out[1] = b + h; out[2] = h / r; return out; }
    let lo = -1e9, hi = 1e9, f = 1; const n = s.n; for (let q = 0; q < n.length; q += 4) { const e = n[q + 3] - n[q] * x - n[q + 2] * z, v = n[q + 1]; if (v > 1e-5) { if (e / v < hi) hi = e / v, f = v; } else if (v < -1e-5) lo = Math.max(lo, e / v); else if (e < 0) return null; } if (hi <= lo) return null; out[0] = lo; out[1] = hi; out[2] = f; return out;
  }
  /** How far a ray flies before it enters something solid (what it starts inside of does not count). */
  function ray(ox, oy, oz, dx, dy, dz, far) {
    stamp++; let best = far, X = Math.floor(ox / CELL), Z = Math.floor(oz / CELL); const sx = dx > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1, ex = Math.abs(CELL / (dx || 1e-12)), ez = Math.abs(CELL / (dz || 1e-12)), ix = 1 / (dx || 1e-12), iy = 1 / (dy || 1e-12), iz = 1 / (dz || 1e-12); let tx = ((X + (dx > 0)) * CELL - ox) * ix, tz = ((Z + (dz > 0)) * CELL - oz) * iz, t = 0;
    for (; t < best;) { const c = grid.get(X * 4096 + Z); if (c) for (const s of c) { if (s.stamp === stamp) continue; s.stamp = stamp; const l = s.lo, h = s.hi; let a = (l[0] - ox) * ix, b = (h[0] - ox) * ix, n0 = Math.min(a, b), n1 = Math.max(a, b); a = (l[1] - oy) * iy; b = (h[1] - oy) * iy; n0 = Math.max(n0, Math.min(a, b)); n1 = Math.min(n1, Math.max(a, b)); a = (l[2] - oz) * iz; b = (h[2] - oz) * iz; n0 = Math.max(n0, Math.min(a, b)); n1 = Math.min(n1, Math.max(a, b)); if (n0 > n1 || n1 < 0 || n0 >= best) continue;
        if (s.ball) { const [p, q, r, R] = s.ball, u = p - ox, v = q - oy, w = r - oz, k = u * dx + v * dy + w * dz, m = R * R - (u * u + v * v + w * w - k * k); if (m > 0) { const d = k - Math.sqrt(m); if (d > 0 && d < best) best = d; } continue; }
        const P = s.n; let i = -1e9, o = 1e9; for (let q = 0; q < P.length; q += 4) { const e = P[q + 3] - P[q] * ox - P[q + 1] * oy - P[q + 2] * oz, v = P[q] * dx + P[q + 1] * dy + P[q + 2] * dz; if (v < -1e-9) { if (e / v > i) i = e / v; } else if (v > 1e-9) { if (e / v < o) o = e / v; } else if (e < 0) { i = 1e9; break; } if (i > o) break; } if (i > 0 && i < o && i < best) best = i; }
      if (tx < tz) { t = tx; tx += ex; X += sx; } else { t = tz; tz += ez; Z += sz; } } return best;
  }
  return { near, ray, apart, column, shift, bodies, get count() { return count; }, pieces: P };
}
