// The temple machine in plain blocks: a cistern, a sluice, a bucket wheel the water turns, gears, two roof discs whose openings chop the sun, doors that rise
// and doors that revolve, tubes with valves, a small spinner that works a ceiling of slats, a tipping bucket, stone columns that heave the pool, a pendulum,
// and a drain that sends the water back up. Water alone turns the wheel, the spinner and the bucket; everything else hangs on those three.
// Lengths in metres. x runs from the cistern to the sealed chamber, y is up, z towards the viewer.

export const GRID = { dims: [96, 56, 48], min: [-.037, -.043, -.031], size: [.1, .1, .1], maxVoxels: 81920 };
export const IN = { x0: .3, x1: 9.3, y0: .5, y1: 5.1, z0: .3, z1: 4.5, wall: 6.7, wallT: .25, pit: .15 };
export const WHEEL = { c: [4.5, 2.0, 2.4], r: 1.2, half: .5, inertia: 2400, load: 1300, rub: 150 }, RATIO = 8, DROP = 1000 * .05 ** 3;      // the master gear turns once for eight turns of the wheel; a drop weighs an eighth of a kilo
export const SPIN = { c: [5.86, 1.85, 3.8], r: .56, half: .27, inertia: 60, load: 55, rub: 8 }, TIP = { c: [7.75, 1.75, 3.8], r: .85, half: .34, inertia: 34, top: 55, damp: 16, lean: .42 };
export const FIRES = [[1.4, 2.22, 3.1], [8.85, 1.95, 3.85]], DRAIN = { lo: [8.2, .1, 2.0], hi: [9.0, .36, 2.8] }, TRAP = { lo: [5.9, .1, 1.5], hi: [6.5, .36, 2.1] }, SPOUT = [.75, 4.75, 1.0], SUN = [-.42, .85, .2];
const TAU = 2 * Math.PI, sub = (a, b) => a.map((v, i) => v - b[i]), cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const ease = (x, a, b) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

/** A list of triangles with outward faces: nine numbers, colour, tag of the wall it belongs to. */
class Mesh {
  constructor() { this.t = []; }
  tri(a, b, c, col, tag = 0) { const n = cross(sub(b, a), sub(c, a)); if (Math.hypot(...n) > 1e-9) this.t.push({ v: [a, b, c], col, tag }); return this; }
  quad(a, b, c, d, col, tag) { return this.tri(a, b, c, col, tag).tri(a, c, d, col, tag); }
  /** Outline (counter-clockwise in the plane across axis a) pushed out from h0 to h1. inner: a second outline of the same length, for a ring. caps: which ends to close. */
  prism(a, out, h0, h1, col, { inner = null, caps = [1, 1], centre = [0, 0] } = {}) { const P = ([p, q], h) => { const v = [0, 0, 0]; v[a] = h; v[(a + 1) % 3] = p; v[(a + 2) % 3] = q; return v; }, n = out.length;
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; this.quad(P(out[i], h0), P(out[j], h0), P(out[j], h1), P(out[i], h1), col); if (inner) this.quad(P(inner[j], h0), P(inner[i], h0), P(inner[i], h1), P(inner[j], h1), col);
      if (caps[1]) inner ? this.quad(P(inner[i], h1), P(out[i], h1), P(out[j], h1), P(inner[j], h1), col) : this.tri(P(centre, h1), P(out[i], h1), P(out[j], h1), col); if (caps[0]) inner ? this.quad(P(inner[j], h0), P(out[j], h0), P(out[i], h0), P(inner[i], h0), col) : this.tri(P(centre, h0), P(out[j], h0), P(out[i], h0), col); } return this; }
  box(lo, hi, col, caps = [1, 1], a = 2) { const p = (a + 1) % 3, q = (a + 2) % 3; return this.prism(a, [[lo[p], lo[q]], [hi[p], lo[q]], [hi[p], hi[q]], [lo[p], hi[q]]], lo[a], hi[a], col, { caps, centre: [(lo[p] + hi[p]) / 2, (lo[q] + hi[q]) / 2] }); }
}
const circle = (r, n, off = 0) => Array.from({ length: n }, (_, i) => { const a = TAU * (i + off) / n; return [r * Math.cos(a), r * Math.sin(a)]; });
const gearLine = (r, teeth, h = .07) => Array.from({ length: teeth * 4 }, (_, i) => { const k = i & 3, a = TAU * ((i >> 2) + [-.27, -.13, .13, .27][k]) / teeth, q = k === 0 || k === 3 ? r - h : r + h * .9; return [q * Math.cos(a), q * Math.sin(a)]; });

const STONE = [.60, .56, .48], DARK = [.40, .37, .33], WOOD = [.45, .29, .16], BRONZE = [.62, .42, .17], RED = [.62, .2, .13], BLUE = [.14, .38, .52], PALE = [.72, .66, .54];

/** Union of boxes in order; a box without colour cuts a hole. Outer faces of the shell are left out. cells: keep every little face, so that neighbours share corners. */
function union(list, cells) {
  const C = [0, 1, 2].map(a => [...new Set(list.flatMap(b => [b.lo[a], b.hi[a]]).map(v => +v.toFixed(5)))].sort((x, y) => x - y)), N = C.map(c => c.length - 1), id = (x, y, z) => (z * N[1] + y) * N[0] + x, own = new Int16Array(N[0] * N[1] * N[2]).fill(-1);
  list.forEach((b, k) => { const r = [0, 1, 2].map(a => [C[a].indexOf(+b.lo[a].toFixed(5)), C[a].indexOf(+b.hi[a].toFixed(5))]); for (let z = r[2][0]; z < r[2][1]; z++) for (let y = r[1][0]; y < r[1][1]; y++) for (let x = r[0][0]; x < r[0][1]; x++) own[id(x, y, z)] = b.col ? k : -1; });
  const m = new Mesh(); m.caps = new Mesh(); { const i = C[2].indexOf(IN.z1), n = N[0] * N[1], f = (x, y) => list[own[id(x, y, i - 1)]]; for (let y = 0; y < N[1]; y++) for (let x = 0; x < N[0]; x++) if (own[id(x, y, i - 1)] >= 0) { const c = f(x, y).col.map(v => v * .55), [p, q, r, s] = [C[0][x], C[0][x + 1], C[1][y], C[1][y + 1]]; m.caps.quad([p, r, IN.z1], [q, r, IN.z1], [q, s, IN.z1], [p, s, IN.z1], c); } }      // cut faces of the solids for pictures with the front wall left out
  for (let a = 0; a < 3; a++) { const p = (a + 1) % 3, q = (a + 2) % 3; for (let i = 1; i < N[a]; i++) for (const s of [-1, 1]) { const at = (j, k, side) => { const c = [0, 0, 0]; c[a] = side; c[p] = j; c[q] = k; return own[id(...c)]; }, F = new Int16Array(N[p] * N[q]).fill(-1);      // s: the way the face looks
        for (let k = 0; k < N[q]; k++) for (let j = 0; j < N[p]; j++) { const solid = at(j, k, s > 0 ? i - 1 : i), open = at(j, k, s > 0 ? i : i - 1); if (solid >= 0 && open < 0) F[k * N[p] + j] = solid; }
        for (let k = 0; k < N[q]; k++) for (let j = 0; j < N[p]; j++) { const f = F[k * N[p] + j]; if (f < 0) continue; const alike = (x, y) => { const g = F[y * N[p] + x]; return g >= 0 && list[g].col === list[f].col && list[g].tag === list[f].tag; }; let w = 1, h = 1; if (!cells) { while (j + w < N[p] && alike(j + w, k)) w++; for (; k + h < N[q]; h++) { let ok = true; for (let x = 0; x < w && ok; x++) ok = alike(j + x, k + h); if (!ok) break; } } for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) F[(k + y) * N[p] + j + x] = -1;
          const P = (u, v) => { const r = [0, 0, 0]; r[a] = C[a][i]; r[p] = C[p][u]; r[q] = C[q][v]; return r; }, c = [P(j, k), P(j + w, k), P(j + w, k + h), P(j, k + h)]; if (s < 0) c.reverse(); m.quad(...c, list[f].col, list[f].tag); } } }
  return m; }

function fixedScene(cells) {
  const { x0, x1, y0, y1, z0, z1, wall, wallT } = IN, a = .1, X = x1 + .2, Z = z1 + .2, T = 5.4, w2 = wall + wallT, L = [], B = (lo, hi, col, tag = 0) => L.push({ lo, hi, col, tag });
  B([a, .05, a], [X, y0, Z], DARK); B([a, y0, a], [x0, T, Z], STONE, 1); B([x1, y0, a], [X, T, Z], RED, 2); B([x0, y0, a], [x1, T, z0], STONE, 3); B([x0, y0, z1], [x1, T, Z], STONE, 4); B([x0, y1, z0], [x1, T, z1], STONE, 5);
  B([x0, y0, z0], [3.0, 1.2, z1], DARK); B([3.0, y0, z0], [3.35, .85, z1], DARK);                                                        // terrace under the cistern
  B([x0, 3.15, z0], [2.6, 3.4, z1], PALE); B([2.4, 3.4, z0], [2.6, 4.85, z1], PALE); B([2.4, 3.4, 2.1], [2.6, 3.9, 2.7], null);           // cistern and its outlet
  B([2.25, 1.2, .8], [2.6, 3.15, 1.15], STONE); B([2.25, 1.2, 3.65], [2.6, 3.15, 4.0], STONE); B([2.7, 1.2, 2.25], [2.95, 3.28, 2.55], STONE);
  B([2.6, 3.28, 2.0], [4.35, 3.4, 2.8], WOOD); B([2.6, 3.4, 2.0], [4.35, 3.75, 2.1], WOOD); B([2.6, 3.4, 2.7], [4.35, 3.75, 2.8], WOOD);   // channel
  B([4.32, y0, 1.35], [4.68, 2.25, 1.6], STONE); B([4.38, y0, 3.1], [4.62, 2.2, 3.3], STONE);                                            // the wheel's bearings
  B([wall, y0, z0], [w2, y1, z1], PALE); for (const [p, q] of [[.6, 1.6], [1.89, 2.91], [3.19, 4.21]]) B([wall, y0, p], [w2, 3.3, q], null);
  // tubes: a run from the cistern through the wall, one arm down over the spinner, one down over the bucket; their front (tag 6) is left out of cutaway pictures
  B([2.6, 3.42, 3.57], [7.98, 3.88, 3.95], BRONZE); B([2.6, 3.42, 3.95], [7.98, 3.88, 4.03], BRONZE, 6); for (const [x, y] of [[5.95, 2.7], [7.6, 2.9]]) { B([x - .08, y, 3.57], [x + .38, 3.42, 3.95], BRONZE); B([x - .08, y, 3.95], [x + .38, 3.42, 4.03], BRONZE, 6); B([x, y, 3.65], [x + .3, 3.5, 3.95], null); } B([2.4, 3.5, 3.65], [7.9, 3.8, 3.95], null);
  B([5.79, y0, 3.33], [5.93, 1.95, 3.45], STONE); B([7.68, y0, 3.3], [7.82, 1.62, 3.42], STONE); B([7.68, y0, 4.18], [7.82, 1.62, 4.3], STONE);                    // stands of spinner and bucket
  B([7.6, y0, .5], [8.4, 1.3, 1.2], BLUE); B([7.75, 1.3, .6], [8.25, 1.9, 1.1], BRONZE); B([7.85, 1.9, .65], [8.15, 2.25, 1.0], BLUE);     // idol
  B([1.2, 1.2, 2.9], [1.6, 1.9, 3.3], STONE); B([1.1, 1.9, 2.8], [1.7, 2.0, 3.4], BRONZE); B([8.7, y0, 3.7], [9.0, 1.6, 4.0], STONE); B([8.6, 1.6, 3.6], [9.1, 1.7, 4.1], BRONZE);      // fire bowls
  B([8.2, IN.pit, 2.0], [9.0, y0, 2.8], null); B([5.9, IN.pit, 1.5], [6.5, y0, 2.1], null); B([3.7, y1, 2.7], [6.7, T, 4.3], null); B([7.15, y1, 2.75], [9.05, T, 4.2], null);                                                   // drain; room for the half-round roof opening
  const m = union(L, cells), c = [5.2, 2.7], r = 1.3, n = 18, ang = [...new Set([...Array.from({ length: n + 1 }, (_, i) => Math.PI * i / n), Math.atan2(1.6, 1.5), Math.PI - Math.atan2(1.6, 1.5)])].sort((p, q) => p - q);
  const pt = (t, k, h) => { const d = [Math.cos(t), Math.max(0, Math.sin(t))], l = k ? Math.min(1.5 / Math.max(Math.abs(d[0]), 1e-9), 1.6 / Math.max(d[1], 1e-9)) : r; return [c[0] + d[0] * l, h, c[1] + d[1] * l]; };
  for (let i = 0; i + 1 < ang.length; i++) { const [s, t] = [ang[i], ang[i + 1]]; m.quad(pt(s, 0, y1), pt(s, 1, y1), pt(t, 1, y1), pt(t, 0, y1), STONE, 5); m.quad(pt(s, 0, y1), pt(t, 0, y1), pt(t, 0, T), pt(s, 0, T), STONE, 5); }
  return m; }

/** Everything that turns or slides, each around its own origin. */
function movingParts() {
  const wheel = new Mesh(), h = WHEEL.half, seg = 24; for (const s of [-1, 1]) wheel.prism(2, circle(1.2, seg), s < 0 ? -h : h - .08, s < 0 ? .08 - h : h, WOOD, { inner: circle(.72, seg) }); wheel.prism(2, circle(.8, seg), .08 - h, h - .08, WOOD, { inner: circle(.72, seg), caps: [0, 0] });
  for (let i = 0; i < 12; i++) { const a = TAU * i / 12, at = (r, t) => [r * Math.cos(t), r * Math.sin(t)], p = at(.785, a), q = at(1.2, a + .34), d = sub(q, p), l = Math.hypot(...d), n = [-d[1] / l * .06, d[0] / l * .06], o = [p, q, [q[0] + n[0], q[1] + n[1]], [p[0] + n[0], p[1] + n[1]]], c = o.reduce((s, v) => [s[0] + v[0] / 4, s[1] + v[1] / 4], [0, 0]); wheel.prism(2, o, .08 - h, h - .08, i % 6 ? BRONZE : RED, { caps: [0, 0], centre: c }); }
  for (let i = 0; i < 3; i++) { const a = TAU * i / 6, u = [Math.cos(a), Math.sin(a)], v = [-u[1], u[0]], k = (s, t) => [u[0] * s + v[0] * t, u[1] * s + v[1] * t]; for (const s of [1, -1]) wheel.prism(2, [k(.09 * s, -.06 * s), k(.73 * s, -.06 * s), k(.73 * s, .06 * s), k(.09 * s, .06 * s)], -.09, .09, WOOD, { centre: k(.4 * s, 0) }); }
  wheel.prism(2, circle(.13, 8, .5), -2.09, .85, DARK); wheel.prism(2, gearLine(.3, 6), -1.98, -1.78, BRONZE);
  const B = new Mesh(); B.prism(2, gearLine(1.2, 24), -.1, .1, BRONZE, { inner: circle(.92, 96, -.5) }); for (let i = 0; i < 2; i++) { const a = TAU * i / 4, u = [Math.cos(a), Math.sin(a)], v = [-u[1], u[0]], k = (s, t) => [u[0] * s + v[0] * t, u[1] * s + v[1] * t]; for (const s of [1, -1]) B.prism(2, [k(.08 * s, -.08 * s), k(.94 * s, -.08 * s), k(.94 * s, .08 * s), k(.08 * s, .08 * s)], -.07, .07, WOOD, { centre: k(.5 * s, 0) }); } B.prism(2, circle(.12, 8, .5), -.2, .5, DARK); B.prism(2, gearLine(.3, 6), .16, .36, BRONZE);
  const C = new Mesh(); C.prism(2, gearLine(.6, 12), -.1, .1, BRONZE); C.prism(2, circle(.1, 8, .5), .1, .24, DARK, { caps: [0, 1] }); C.prism(2, circle(.1, 8, .5), -.44, -.1, DARK, { caps: [1, 0] });
  const post = new Mesh(); post.box([-.06, -.62, -.06], [.06, -.08, .06], DARK, [1, 0], 1); post.prism(1, gearLine(.2, 6, .05), -.08, .08, BRONZE);
  // roof discs: rings and sectors with openings in the middle ring
  const S = 60, plate = (r0, r1, tip, shut, g, col2) => { const disc = new Mesh(), rad = (k, j) => k < 3 ? [0, r0, r1][k] : (j & 2 ? tip : tip - .09), P = (k, j, y) => { const i = (j + S) % S, a = TAU * i / S; return [rad(k, i) * Math.cos(a), y, rad(k, i) * Math.sin(a)]; }, solid = (k, j) => k >= 0 && k < 3 && !(k === 1 && shut((j + S) % S));
    for (let k = 0; k < 3; k++) for (let j = 0; j < S; j++) { if (!solid(k, j)) continue; const col = k === 2 ? BRONZE : col2; disc.quad(P(k, j, -g), P(k + 1, j, -g), P(k + 1, j + 1, -g), P(k, j + 1, -g), col); disc.quad(P(k, j + 1, g), P(k + 1, j + 1, g), P(k + 1, j, g), P(k, j, g), col);
      if (k === 2 || !solid(k + 1, j)) disc.quad(P(k + 1, j, g), P(k + 1, j + 1, g), P(k + 1, j + 1, -g), P(k + 1, j, -g), col); if (k > 0 && !solid(k - 1, j)) disc.quad(P(k, j + 1, g), P(k, j, g), P(k, j, -g), P(k, j + 1, -g), col); if (!solid(k, j + 1)) disc.quad(P(k, j + 1, g), P(k, j + 1, -g), P(k + 1, j + 1, -g), P(k + 1, j + 1, g), col); if (!solid(k, j - 1)) disc.quad(P(k, j, -g), P(k, j, g), P(k + 1, j, g), P(k + 1, j, -g), col); } return disc; };
  const disc = plate(.45, 1.15, 1.56, j => j < 12, .05, STONE), disc2 = plate(.4, 1.15, 1.45, j => j % 20 < 10, .04, RED);
  const spin = new Mesh(); for (let i = 0; i < 8; i++) { const a = TAU * i / 8, u = [Math.cos(a), Math.sin(a)], v = [-u[1], u[0]], k = (s, t) => [u[0] * s + v[0] * t, u[1] * s + v[1] * t]; spin.prism(2, [k(.13, -.04), k(.55, -.04), k(.55, .04), k(.13, .04)], -.25, .25, i & 1 ? WOOD : RED, { centre: k(.35, 0) }); } spin.prism(2, circle(.16, 8, .5), -.4, .7, DARK);
  const tip = new Mesh(), tz = .3; tip.box([-.7, -.06, -tz], [.7, 0, tz], WOOD); tip.box([-.03, 0, -tz], [.03, .42, tz], RED, [0, 1], 1); for (const q of [-1, 1]) tip.box([-.7, -.06, q > 0 ? tz : -tz - .05], [.7, .34, q > 0 ? tz + .05 : -tz], WOOD); tip.prism(2, circle(.06, 8, .5), -.5, .5, DARK);
  const swing = new Mesh(); swing.box([-.05, -2.9, -.05], [.05, .1, .05], DARK, [1, 1], 1); swing.prism(2, circle(.4, 16), -.06, .06, BRONZE); { const n = swing.t.length; for (let i = n - 64; i < n; i++) swing.t[i].v = swing.t[i].v.map(([x, y, z]) => [x, y - 3.1, z]); }
  const slab = (h, col) => new Mesh().box(h.map(v => -v), h, col), plug = slab([.44, .055, .44], BRONZE); plug.box([-.05, .055, -.05], [.05, 4.8, .05], DARK, [0, 1], 1);
  const trap = new Mesh().box([-.68, -.028, -.34], [.04, .028, .34], RED);
  return { wheel, B, C, post, disc, plug, trap, doorA: slab([.065, 1.45, .55], STONE), doorB: slab([.06, 1.397, .505], BRONZE), doorC: slab([.06, 1.397, .505], BRONZE), valve1: slab([.03, .145, .145], RED), valve2: slab([.145, .03, .145], RED), valve3: slab([.145, .03, .145], RED), spin, tip, swing, disc2,
    ...Object.fromEntries([0, 1, 2].map(i => ['col' + i, slab([.24, .42, .3], i & 1 ? STONE : PALE)])), ...Object.fromEntries([0, 1, 2, 3, 4].map(i => ['slat' + i, slab([.18, .03, .715], i & 1 ? WOOD : BRONZE)])), gate: slab([.03, .3, .35], BRONZE) };
}
// where each part sits, what it turns about, and the space it sweeps (half sizes; round about its axis when it turns)
const PLACE = { wheel: { c: WHEEL.c, ax: 2, h: [1.23, 1.23, .52] }, B: { c: [5.4, 3.2, .52], ax: 2, h: [1.28, 1.28, .12] }, C: { c: [4.8, 3.87, .78], ax: 2, h: [.68, .68, .12] }, post: { c: [4.55, 4.99, 1.09], ax: 1, h: [.27, .1, .27] }, disc: { c: [5.2, 4.99, 2.7], ax: 1, h: [1.57, .07, 1.57] },
  doorA: { c: [6.825, 1.9, 1.1], h: [.07, 1.46, .56] }, doorB: { c: [6.825, 1.9, 2.4], ax: 1, h: [.505, 1.4, .505] }, doorC: { c: [6.825, 1.9, 3.7], ax: 1, h: [.505, 1.4, .505] }, plug: { c: [8.6, .56, 2.4], h: [.45, .06, .45] }, trap: { c: [6.52, .533, 1.8], ax: 2, h: [.7, .7, .345] }, gate: { c: [2.5, 3.67, 2.4], h: [.035, .31, .36] },
  valve1: { c: [3.2, 3.65, 3.8], ax: 2, h: [.145, .145, .145] }, valve2: { c: [6.1, 3.1, 3.8], ax: 2, h: [.145, .145, .145] }, valve3: { c: [7.75, 3.2, 3.8], ax: 2, h: [.145, .145, .145] }, spin: { c: SPIN.c, ax: 2, h: [.57, .57, .26] }, tip: { c: TIP.c, ax: 2, h: [.83, .83, .36] }, swing: { c: [8.0, 5.0, 1.72], ax: 2, h: [3.55, 3.55, .07] }, disc2: { c: [5.2, 4.8, 2.7], ax: 1, h: [1.46, .05, 1.46] },
  ...Object.fromEntries([0, 1, 2].map(i => ['col' + i, { c: [5.0 + .6 * i, .1, .98], h: [.245, .425, .305] }])), ...Object.fromEntries([0, 1, 2, 3, 4].map(i => ['slat' + i, { c: [7.34 + .38 * i, 5.24, 3.475], ax: 2, h: [.185, .185, .72] }])) };
export const NAMES = Object.keys(PLACE);

/** Cut triangles until no edge is longer than len; the rule looks at the edge alone, so neighbours stay joined. Then rough them up. */
function refine(tris, len, amp) { const mid = (a, b) => a.map((v, i) => (v + b[i]) / 2), long = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 > len * len * 1.0001, out = [], st = [...tris];
  while (st.length) { const t = st.pop(), [a, b, c] = t.v, e = [long(a, b), long(b, c), long(c, a)], n = e.filter(x => x).length, put = (...v) => st.push({ v, col: t.col, tag: t.tag }); if (!n) { out.push(t); continue; } const A = mid(a, b), B = mid(b, c), C = mid(c, a); if (n === 3) { put(a, A, C); put(A, b, B); put(C, B, c); put(A, B, C); continue; }
    const k = n === 1 ? e.indexOf(true) : (e.indexOf(false) + 1) % 3, V = [a, b, c], M = [A, B, C], p = V[k], q = V[(k + 1) % 3], r = V[(k + 2) % 3], m0 = M[k], m1 = M[(k + 1) % 3]; if (n === 1) { put(p, m0, r); put(m0, q, r); } else { put(m0, q, m1); put(p, m0, m1); put(p, m1, r); } }
  const bump = p => p.map((x, a) => { const q = p[(a + 1) % 3], r = p[(a + 2) % 3]; return x + amp * (Math.sin(17.3 * q + 5.1 * r + a) * Math.cos(13.7 * r - 6.3 * x + 2 * a) + .5 * Math.sin(41.1 * r + 23.9 * q + 3 * a) * Math.cos(37.7 * x + 19.1 * q)); });
  for (const t of out) t.v = t.v.map(bump); return out; }

export class Temple {
  constructor(edge = 0) { this.edge = edge; const parts = movingParts(), whole = fixedScene(edge > 0), fix = whole.t; this.caps = whole.caps.t; this.fixed = edge ? refine(fix, edge, .012) : fix; this.parts = NAMES.map((name, i) => ({ name, id: i + 2, ...PLACE[name], tris: edge ? refine(parts[name].t, edge, .004) : parts[name].t, ang: 0, y: 0, w: 0, vy: 0 })); this.by = Object.fromEntries(this.parts.map(p => [p.name, p])); this.count = this.fixed.length + this.parts.reduce((s, p) => s + p.tris.length, 0);
    this.rest = this.parts.map(p => { const f = new Float32Array(p.tris.length * 9); p.tris.forEach((t, i) => f.set(t.v.flat(), i * 9)); return f; }); this.hold = {}; this.reset(); }
  reset() { this.turn = 0; this.speed = 0; this.u = 0; this.phase = 'fill'; this.stall = 0; this.time = 0; this.cycles = 0; this.push = 0; this.force = false; this.full = 0; this.spin = { a: 0, w: 0 }; this.tip = { a: TIP.lean, w: 0, tips: 0 }; this.beat = 0; this.amp = 0; for (const p of this.parts) { p.y = 0; p.vy = 0; p.w = 0; p.ang = 0; } this.pose(0); }
  /** What the cams on the master gear ask for at a point of its turn. */
  cams(u) { const w = (a, b, c, d) => ease(u, a, b) - ease(u, c, d); return { doorA: 2.15 * w(.08, .18, .83, .93), plug: .75 * w(.46, .52, .94, .99), doorB: 3 * Math.PI * ease(u, .14, .9), doorC: -2 * Math.PI * ease(u, .26, .86),
      valve1: Math.PI / 2 * w(.03, .06, .86, .9), valve2: Math.PI / 2 * (w(.05, .08, .34, .38) + w(.62, .66, .84, .88)), valve3: Math.PI / 2 * w(.3, .34, .66, .7) }; }
  /** One step. impulse: turning push of the water on wheel, spinner and bucket since the last step (kg m2/s, counter-clockwise seen from the front); share: part of all drops now in the cistern. */
  step(dt, [pushW, pushS, pushT] = [0, 0, 0], share = null) { const impulse = -pushW;
    this.time += dt; if (share !== null) this.full = share; this.push += (impulse / dt - this.push) * .05; const W = WHEEL;
    this.speed += (impulse - (this.speed > 0 ? W.rub * dt : 0) - W.load * this.speed * dt) / W.inertia; this.speed = clamp(this.speed, 0, 3); const was = this.u; this.turn += this.speed * dt; this.u += this.speed * dt / (TAU * RATIO);
    if (this.phase === 'fill') { this.speed = 0; this.u = was; if (this.full > .74) this.phase = 'run'; } else if (this.u >= 1) { this.u = 0; this.turn = Math.round(this.turn / (TAU * RATIO)) * TAU * RATIO; this.speed = 0; this.phase = 'fill'; this.cycles++; }      // a catch stops the wheel after a full turn of the master gear, until the cistern is full again
    { const s = this.spin; s.w += (pushS - Math.sign(s.w) * Math.min(SPIN.rub * dt, SPIN.inertia * Math.abs(s.w)) - SPIN.load * s.w * dt) / SPIN.inertia; s.w = clamp(s.w, -4, 4); s.a += s.w * dt; }
    { const t = this.tip; t.w += (pushT + TIP.top * Math.sin(t.a) * dt - TIP.damp * t.w * dt) / TIP.inertia; t.w = clamp(t.w, -3, 3); const side = Math.sign(t.a); t.a += t.w * dt; if (Math.abs(t.a) > TIP.lean) { t.a = Math.sign(t.a) * TIP.lean; t.w *= Math.sign(t.w) === Math.sign(t.a) ? -.15 : 1; } if (Math.sign(t.a) !== side) t.tips++; }
    this.beat += 1.78 * dt; this.amp += ((this.phase === 'run' ? clamp(this.speed / 1.1, 0, 1) * .27 : 0) - this.amp) * dt * .5;      // the pendulum gets its nudges from the wheel and swings at the pace of its length
    this.stall = this.phase === 'run' && this.speed < .06 ? this.stall + dt : 0; if (this.stall > 5) this.force = true; if (this.full > .5 || this.phase === 'fill') this.force = false; this.pose(dt); }
  pose(dt) { const c = this.cams(this.u), go = (name, to, rate) => { const p = this.by[name], h = this.hold[name]; if (h !== undefined && h !== null) to = h; const d = dt ? clamp(to - p.y, -rate * dt, rate * dt) : to - p.y; p.y += d; p.vy = dt ? d / dt : 0; };
    go('doorA', c.doorA, .7); go('plug', this.force ? .75 : c.plug, .5); { const p = this.by.trap, to = this.hold.trap ?? (this.phase === 'fill' && this.time > 1 || this.u > .93 ? -1.25 : 0), d = dt ? clamp(to - p.ang, -1.2 * dt, 1.2 * dt) : to - p.ang; p.ang += d; p.w = dt ? d / dt : 0; }      // the trapdoor hangs on a float in the cistern: open while that is low
    go('gate', this.phase === 'run' && this.u < .965 ? .17 : 0, .2);
    const spin = (name, a, w) => { const p = this.by[name]; p.ang = a; p.w = w; }, t = this.turn, s = this.phase === 'run' ? this.speed : 0; spin('wheel', -t, -s); spin('B', t / 4 + Math.PI / 24, s / 4); spin('C', -t / 8 - .06, -s / 8);
    spin('disc', TAU * (-.25 - .075) + 2 * TAU * this.u, 2 * s / RATIO); spin('post', -TAU * this.u * 15, -15 * s / RATIO); spin('disc2', -5 * TAU * this.u, -5 * s / RATIO);
    for (const name of ['doorB', 'doorC', 'valve1', 'valve2', 'valve3']) { const b = this.by[name], to = this.hold[name] ?? c[name], d = dt ? clamp(to - b.ang, -1.8 * dt, 1.8 * dt) : to - b.ang; if (this.u === 0 && this.phase === 'fill' && this.hold[name] == null) { b.ang = Math.abs(b.ang % Math.PI) < .02 || Math.abs(b.ang % Math.PI) > Math.PI - .02 ? 0 : b.ang + d; } else b.ang += d; b.w = dt ? d / dt : 0; }
    spin('spin', this.spin.a, this.spin.w); spin('tip', this.tip.a, this.tip.w); const q = this.by.swing, qa = this.amp * Math.sin(this.beat); q.w = dt ? clamp((qa - q.ang) / dt, -1, 1) : 0; q.ang = qa;
    for (let i = 0; i < 3; i++) go('col' + i, .38 * (1 - Math.cos(TAU * clamp(this.u * 9 - i / 3, 0, 9 - i / 3 >= 8 ? 8 : 9))), .9);      // the columns rise and sink in turn, eight times a cycle
    const open = clamp(Math.abs(this.spin.w) / 1.6, 0, 1); for (let i = 0; i < 5; i++) { const p = this.by['slat' + i], to = open * (1.05 + .5 * Math.sin(.5 * this.spin.a + .8 * i)), d = dt ? clamp(to - p.ang, -2 * dt, 2 * dt) : to - p.ang; p.ang += d; p.w = dt ? d / dt : 0; } }      // slats: a governor on the spinner opens them, and its turning makes them ripple
  /** Angles seen from the y axis run the other way round in x and z, so a turn about y uses the plane z, x. */
  place(p) { const c = Math.cos(p.ang), s = Math.sin(p.ang), o = [p.c[0], p.c[1] + p.y, p.c[2]]; if (p.ax === 2) return (x, y, z) => [o[0] + c * x - s * y, o[1] + s * x + c * y, o[2] + z]; if (p.ax === 1) return (x, y, z) => [o[0] + c * x - s * z, o[1] + y, o[2] + s * x + c * z]; return (x, y, z) => [o[0] + x, o[1] + y, o[2] + z]; }
  /** Triangles, 12 floats each: the fixed ones only when asked for, then the moving ones. Returns the number of all. */
  triangles(out, all = true) { const u = new Uint32Array(out.buffer), pack = (o, t, id) => { u[o + 3] = (t.col.reduce((s, v, i) => s | Math.round(Math.sqrt(v) * 255) << 8 * i, 0) | id << 24) >>> 0; out[o + 7] = 0; out[o + 11] = t.tag; }; let o = 0; if (this.count * 12 > out.length) throw new Error('triangle buffer too small');
    if (all) for (const t of this.fixed) { out.set(t.v[0], o); out.set(t.v[1], o + 4); out.set(t.v[2], o + 8); pack(o, t, 1); o += 12; } else o = this.fixed.length * 12;
    this.parts.forEach((p, k) => { const r = this.rest[k], c = Math.cos(p.ang), s = Math.sin(p.ang), X = p.c[0], Y = p.c[1] + p.y, Z = p.c[2]; for (let i = 0; i < p.tris.length; i++, o += 12) { for (let v = 0; v < 3; v++) { const x = r[i * 9 + v * 3], y = r[i * 9 + v * 3 + 1], z = r[i * 9 + v * 3 + 2], q = o + v * 4; if (p.ax === 2) { out[q] = X + c * x - s * y; out[q + 1] = Y + s * x + c * y; out[q + 2] = Z + z; } else if (p.ax === 1) { out[q] = X + c * x - s * z; out[q + 1] = Y + y; out[q + 2] = Z + s * x + c * z; } else { out[q] = X + x; out[q + 1] = Y + y; out[q + 2] = Z + z; } } if (all) pack(o, p.tris[i], p.id); } });
    return this.count; }
  capTriangles() { const out = new Float32Array(this.caps.length * 12), u = new Uint32Array(out.buffer); this.caps.forEach((t, i) => { const o = i * 12; t.v.forEach((v, k) => out.set(v, o + k * 4)); u[o + 3] = t.col.reduce((s, v, i) => s | Math.round(Math.sqrt(v) * 255) << 8 * i, 0); }); return out; }
  /** Motion of every part for the shaders: place and kind (0 box, 1 + axis round), half sizes, turning speed, sliding speed. */
  bodies() { const f = new Float32Array(NAMES.length * 16); this.parts.forEach((p, i) => { const w = [0, 0, 0]; if (p.ax !== undefined) w[p.ax] = p.ax === 1 ? -p.w : p.w; f.set([p.c[0], p.c[1] + p.y, p.c[2], p.ax === undefined ? 0 : 1 + p.ax, ...p.h, 0, ...w, 0, 0, p.vy, 0, 0], i * 16); }); return f; }
  save() { return JSON.stringify({ turn: this.turn, speed: this.speed, u: this.u, phase: this.phase, spin: this.spin, tip: this.tip, beat: this.beat, amp: this.amp, parts: this.parts.map(p => [p.ang, p.y, p.w, p.vy]) }); }
  load(s) { const o = JSON.parse(s); Object.assign(this, { turn: o.turn, speed: o.speed, u: o.u, phase: o.phase, spin: { ...o.spin }, tip: { ...o.tip }, beat: o.beat, amp: o.amp }); o.parts.forEach(([ang, y, w, vy], i) => Object.assign(this.parts[i], { ang, y, w, vy })); }
}
