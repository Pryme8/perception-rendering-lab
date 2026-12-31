// Terracotta pots that can be walked into, knocked over and broken. Rigid bodies: a pot is its outline points against the stones' flat sides,
// and a solid of revolution (kind.profile) against the player and other pots. A broken pot is replaced by its shards. No graphics: runs in the page and in node (pots-test.mjs).
// Scene coordinates, y up, metres. A matrix is a row-vector matrix (as in solid.js): it takes the mesh of whole.glb / shards.glb (origin at the middle of the pot's bottom) into the world.
const G = 9.81, H = 1 / 120, MOST = 12, BODY_R = .30, BODY_H = 1.8, LIMIT = 3.05, SPREAD = .2, SOFT = .78;      // break at this impact speed, give or take; a body is softer than stone
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s], len = a => Math.hypot(a[0], a[1], a[2]), unit = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mv = (M, a) => [M[0] * a[0] + M[1] * a[1] + M[2] * a[2], M[3] * a[0] + M[4] * a[1] + M[5] * a[2], M[6] * a[0] + M[7] * a[1] + M[8] * a[2]];
const mtv = (M, a) => [M[0] * a[0] + M[3] * a[1] + M[6] * a[2], M[1] * a[0] + M[4] * a[1] + M[7] * a[2], M[2] * a[0] + M[5] * a[1] + M[8] * a[2]];
function inverse(I) { const [[a, b, c], [d, e, f], [g, h, i]] = I, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C; return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map(v => v / det); }
/** Distance from a point (in pot space) to the solid made by turning the outline about the pot's axis, and the way out. */
function revolved(prof, x, y, z) {
  const r = Math.hypot(x, z); let best = -1e9, nr = 0, ny = 1;
  for (let i = 0; i + 1 < prof.length; i++) { const [ar, ay] = prof[i], [br, by] = prof[i + 1], l = Math.hypot(br - ar, by - ay), a = (by - ay) / l, b = -(br - ar) / l, d = a * (r - ar) + b * (y - ay); if (d > best) best = d, nr = a, ny = b; }
  const k = r > 1e-6 ? nr / r : 0; return { d: best, n: unit([x * k, ny, z * k]) };
}
export function createPots(solid, kinds, places, { water = () => -Infinity, seed = 1 } = {}) {
  let s_ = seed; const rnd = () => (s_ = (s_ * 16807) % 2147483647) / 2147483647, events = {}, emit = (n, ...a) => (events[n] ?? []).forEach(f => f(...a)), moving = new Set();
  const list = [], near = []; let time = 0, rest = 0;
  function make(pot, points, centre, mass, inertia, q, origin) {
    const b = { pot, m: mass, Ib: inverse(inertia), c: centre, local: points.map(p => add(p, centre, -1)), q, x: null, R: new Float64Array(9), I: null, v: [0, 0, 0], w: [0, 0, 0], asleep: false, still: 0, wet: 0, fill: 0, touch: false, at: points.map(() => [0, 0, 0]), M: new Float64Array(16), moved: false };
    b.reach = Math.max(...b.local.map(len)); turn(b); b.x = add(origin, mv(b.R, centre)); place(b); return b;
  }
  function turn(b) { const [w, x, y, z] = b.q, R = b.R; R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y); R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x); R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
    const Ib = b.Ib, T = [0, 1, 2].map(i => mv(R, mv(Ib, [R[i * 3], R[i * 3 + 1], R[i * 3 + 2]]))); b.I = [T[0][0], T[1][0], T[2][0], T[0][1], T[1][1], T[2][1], T[0][2], T[1][2], T[2][2]]; }
  function place(b) {      // points and matrix from where the body is now
    for (let i = 0; i < b.local.length; i++) { const p = b.local[i], R = b.R, a = b.at[i]; a[0] = b.x[0] + R[0] * p[0] + R[1] * p[1] + R[2] * p[2]; a[1] = b.x[1] + R[3] * p[0] + R[4] * p[1] + R[5] * p[2]; a[2] = b.x[2] + R[6] * p[0] + R[7] * p[1] + R[8] * p[2]; }
    const R = b.R, o = add(b.x, mv(R, b.c), -1), M = b.M; M[0] = R[0]; M[1] = R[3]; M[2] = R[6]; M[4] = R[1]; M[5] = R[4]; M[6] = R[7]; M[8] = R[2]; M[9] = R[5]; M[10] = R[8]; M[12] = o[0]; M[13] = o[1]; M[14] = o[2]; M[15] = 1; b.moved = true;
  }
  const origin = b => [b.M[12], b.M[13], b.M[14]], toPot = (b, p) => mtv(b.R, add(p, origin(b), -1));
  const speedAt = (b, r) => add(b.v, cross(b.w, r));
  const give = (b, r, J) => { b.v = add(b.v, J, 1 / b.m); b.w = add(b.w, mv(b.I, cross(r, J))); };
  const yielding = (b, r, n) => { const t = cross(r, n); return 1 / b.m + dot(t, mv(b.I, t)); };
  const wake = b => { if (b.asleep) b.asleep = false, b.still = 0; };
  // ---------------------------------------------------------------- stones
  const inside = (s, p) => { if (s.ball) return Math.hypot(p[0] - s.ball[0], p[1] - s.ball[1], p[2] - s.ball[2]) < s.ball[3]; const n = s.n; for (let q = 0; q < n.length; q += 4) if (n[q] * p[0] + n[q + 1] * p[1] + n[q + 2] * p[2] >= n[q + 3]) return false; return true; };
  /** A point going from p to p1: does it meet this stone, through which side, and how far is it from that side now (below zero: already in). */
  function meet(s, p, p1, all) {
    for (let k = 0; k < 3; k++) if (Math.max(p[k], p1[k]) < s.lo[k] || Math.min(p[k], p1[k]) > s.hi[k]) return null;
    if (s.ball) { const [a, b, c, r] = s.ball, d = [p[0] - a, p[1] - b, p[2] - c], l = len(d); if (l >= r && !inside(s, p1)) return null; return { n: unit(d), s: l - r }; }
    const n = s.n; let t0 = -1e9, t1 = 1e9, at = -1, s0 = 0;
    for (let q = 0; q < n.length; q += 4) { const a = n[q] * p[0] + n[q + 1] * p[1] + n[q + 2] * p[2] - n[q + 3], b = n[q] * p1[0] + n[q + 1] * p1[1] + n[q + 2] * p1[2] - n[q + 3];
      if (a >= 0 && b >= 0) return null; if (a >= 0) { const t = a / (a - b); if (t > t0) t0 = t, at = q, s0 = a; } else if (b >= 0) t1 = Math.min(t1, a / (a - b)); }
    if (at >= 0) return t0 < t1 ? { n: [n[at], n[at + 1], n[at + 2]], s: s0, d: n[at + 3] } : null;
    // inside already: out by the nearest side that leads into the open (not into the next slab)
    const sides = []; for (let q = 0; q < n.length; q += 4) sides.push([n[q + 3] - n[q] * p[0] - n[q + 1] * p[1] - n[q + 2] * p[2], q]); sides.sort((a, b) => a[0] - b[0]);
    for (const [d, q] of sides) { const u = [n[q], n[q + 1], n[q + 2]], out = add(p, u, d + .008); if (!all.some(o => o !== s && inside(o, out))) return { n: u, s: -d }; }
    const [d, q] = sides[0]; return { n: [n[q], n[q + 1], n[q + 2]], s: -d };
  }
  function stones(b, pad) { const x = b.x, r = b.reach + pad; return solid.near(x[0] - r, x[1] - r, x[2] - r, x[0] + r, x[1] + r, x[2] + r, b.near ??= []); }
  /** How deep the deepest outline point is inside a stone: its way to that stone's nearest side. */
  function depth(b, L) {
    let worst = 0; for (const p of b.at) for (const s of L) { if (!inside(s, p)) continue; let d = 1e9; if (s.ball) d = s.ball[3] - Math.hypot(p[0] - s.ball[0], p[1] - s.ball[1], p[2] - s.ball[2]); else for (let q = 0; q < s.n.length; q += 4) d = Math.min(d, s.n[q + 3] - s.n[q] * p[0] - s.n[q + 1] * p[1] - s.n[q + 2] * p[2]); if (d > worst) worst = d; } return worst;
  }
  /** The last word: no point stays in a stone, whatever pushed it there. */
  function project(b, L = stones(b, .05)) {
    let moved = false;
    for (let it = 0; it < 4; it++) { let worst = .004, way = null;
      for (const p of b.at) for (const s of L) { if (!inside(s, p)) continue;
        // back the way it came: through the side that lies between the body's middle and the point
        const from = !s.ball && !inside(s, b.x) && meet(s, b.x, p, L), c = from || meet(s, p, p, L), deep = from ? from.d - dot(from.n, p) : c && -c.s; if (deep > worst) worst = deep, way = c.n; }
      if (!way) break; moved = true; b.x = add(b.x, way, worst - .002); const v = dot(b.v, way); if (v < 0) b.v = add(b.v, way, -v); place(b); }
    // caught between two that push it into each other: back to where it last was clear
    if (depth(b, L) <= .012) b.ok = [[...b.x], [...b.q]]; else if (b.ok) b.x = [...b.ok[0]], b.q = [...b.ok[1]], b.v = [0, 0, 0], b.w = [0, 0, 0], turn(b), place(b);
    return moved;
  }
  // ---------------------------------------------------------------- the pots themselves
  /** Where this pot can really stand: its own place, or the nearest one with a level floor under its whole foot and no stone or pot in it. */
  function spot(b, K, P) {
    const lo = Math.min(...K.points.map(p => p[1])), o = origin(b), foot = b.at.filter(p => p[1] - o[1] < lo + .012).map(p => [p[0] - o[0], p[2] - o[2]]), all = b.at.map(p => [p[0] - o[0], p[1] - o[1], p[2] - o[2]]), wide = Math.max(...K.profile.map(p => p[0])), tall = Math.max(...K.profile.map(p => p[1]));
    for (const [level, drop] of [[.01, .3], [.03, .3], [.08, .6]]) for (let ring = 0; ring <= 18; ring++) for (let k = 0; k < (ring ? 16 : 1); k++) {
      const x = P.x + Math.cos(k * Math.PI / 8) * ring * .1, z = P.z + Math.sin(k * Math.PI / 8) * ring * .1; if (list.some(q => Math.abs(q.b.M[13] - P.y) < 1 && Math.hypot(q.b.x[0] - x, q.b.x[2] - z) < wide + Math.max(...q.b.K.profile.map(p => p[0])) + .03)) continue;
      let top = -1e9, low = 1e9; for (const [dx, dz] of foot) { const d = solid.ray(x + dx, P.y + .35, z + dz, 0, -1, 0, 1.2); top = Math.max(top, P.y + .35 - d); low = Math.min(low, P.y + .35 - d); } if (top - low > level || Math.abs(top - P.y) > drop) continue;
      const y = top - lo + .001, L = solid.near(x - wide, y, z - wide, x + wide, y + tall, z + wide, []);
      if (all.some(([dx, dy, dz]) => L.some(s => inside(s, [x + dx, y + dy + .005, z + dz])))) continue;
      let hit = false; for (let h = .12; h < tall && !hit; h += .2) for (let i = 0; i < 12; i++) if (solid.ray(x, y + h, z, Math.cos(i * Math.PI / 6), 0, Math.sin(i * Math.PI / 6), wide) < wide - 1e-3) { hit = true; break; }
      if (!hit) return [x, y, z];
    }
    return null;
  }
  for (const P of places) {
    const K = kinds[P.kind], a = (P.a ?? 0) * Math.PI / 360, pot = { kind: P.kind, broken: false, shards: null, m: null, moved: false, asleep: true };
    const b = make(pot, K.points, K.com, K.mass, K.inertia, [Math.cos(a), 0, Math.sin(a), 0], [P.x, P.y, P.z]); b.K = K; b.limit = K.solid ? Infinity : LIMIT + (rnd() - .5) * SPREAD * 2; b.said = -9;
    b.room = 0; for (let i = 0; i + 1 < K.profile.length; i++) { const [r0, y0] = K.profile[i], [r1, y1] = K.profile[i + 1]; b.room += Math.PI / 3 * (y1 - y0) * (r0 * r0 + r0 * r1 + r1 * r1); }
    if (K.solid) b.room = 0; const at = spot(b, K, P); if (at) b.x = add(at, mv(b.R, K.com)); place(b); if (!at) project(b); pot.shift = at ? Math.hypot(at[0] - P.x, at[2] - P.z) : -1; b.asleep = true; pot.first = [...b.x]; pot.firstQ = [...b.q]; pot.b = b; pot.m = b.M; list.push(pot);
  }
  // ---------------------------------------------------------------- breaking
  function shatter(pot, hit, strength, extra = [0, 0, 0]) {
    const b = pot.b, K = b.K, o = origin(b); pot.broken = true; pot.moved = true; moving.delete(pot);
    pot.shards = K.shards.map((S, i) => { const s = make(pot, S.points, S.centre, S.mass, S.inertia, [...b.q], o); s.index = i; s.shard = true;
      const out = unit(add(s.x, hit, -1)), k = (.25 + .09 * Math.min(strength, 8)) * (.5 + rnd()); s.v = add(add(speedAt(b, add(s.x, b.x, -1)), out, k), extra); s.v[1] += .5 * rnd(); s.w = add(b.w, [rnd() - .5, rnd() - .5, rnd() - .5], 6); project(s); return { index: i, m: s.M, moved: true, asleep: false, b: s }; });
    emit('break', pot, [...hit], strength);
  }
  function knock(pot, at, strength) { if (strength > .45 && time - pot.b.said > .15) pot.b.said = time, emit('knock', pot, [...at], strength); }
  // ---------------------------------------------------------------- one small step
  function contacts(b, C, player) {
    const L = stones(b, len(b.v) * H + .05); if (!L.length) return;
    for (let i = 0; i < b.at.length; i++) { const p = b.at[i], r = add(p, b.x, -1), p1 = add(p, speedAt(b, r), H); for (const s of L) { const c = meet(s, p, p1, L); if (c) C.push({ a: b, o: null, r, n: c.n, s: c.s, mu: b.shard ? .7 : .6, kv: null }); } }
  }
  function man(b, C, P) {
    const speed = Math.hypot(P.vx ?? 0, P.vy ?? 0, P.vz ?? 0), kv = [P.vx ?? 0, P.vy ?? 0, P.vz ?? 0], margin = speed * H + .012;
    if (Math.hypot(b.x[0] - P.x, b.x[2] - P.z) > b.reach + BODY_R + margin || b.x[1] - b.reach > P.y + BODY_H || b.x[1] + b.reach < P.y) return;
    if (b.shard) {      // a shard is kicked out of the way
      for (const p of b.at) { const dx = p[0] - P.x, dz = p[2] - P.z, d = Math.hypot(dx, dz); if (d < BODY_R && p[1] > P.y - .02 && p[1] < P.y + BODY_H) { const n = unit([dx, 0, dz]), want = Math.max(dot(kv, n), 0) * 1.1 + .25, v = dot(b.v, n); if (v < want) wake(b), b.v = add(b.v, n, want - v), b.v[1] += speed > 1 ? .5 * rnd() : 0, b.w = add(b.w, [rnd() - .5, rnd() - .5, rnd() - .5], 2); return; } }
      return;
    }
    let best = null; for (const h of [.3, .55, .8, Math.min(Math.max(b.x[1] - P.y, .3), BODY_H - .3)]) { const at = [P.x, P.y + h, P.z], q = toPot(b, at), c = revolved(b.K.profile, q[0], q[1], q[2]), d = c.d - BODY_R; if (d < margin && (!best || d < best.s)) best = { s: d, out: mv(b.R, c.n), at }; }
    if (!best) return; const n = unit([-best.out[0], Math.min(Math.max(-best.out[1], (P.vy ?? 0) < -1.5 ? -1 : 0), .2), -best.out[2]])      // a walker pushes level, only a landing one pushes down
   , point = add(best.at, best.out, -(best.s + BODY_R));
    wake(b); if (speed > .3 && speed < 3.5) b.nudged = time; C.push({ a: b, o: null, r: add(point, b.x, -1), n, s: best.s, mu: .2, kv, man: true });
  }
  function pair(a, c, C) {      // points of a against the outline of c
    const margin = (len(a.v) + len(c.v)) * H + .006;
    for (const p of a.at) { const q = toPot(c, p), h = revolved(c.K.profile, q[0], q[1], q[2]); if (h.d >= margin) continue; const n = mv(c.R, h.n), r = add(p, a.x, -1), rc = add(p, c.x, -1), v = dot(add(speedAt(a, r), speedAt(c, rc), -1), n);
      if (c.asleep) { if (v > -.08 && h.d > -.01) continue; wake(c); } C.push({ a, o: c, r, ro: rc, n, s: h.d, mu: .4, kv: null }); }
  }
  function solve(C) {
    for (const c of C) { c.J = 0; c.T = [0, 0, 0]; c.K = yielding(c.a, c.r, c.n) + (c.o ? yielding(c.o, c.ro, c.n) : 0); c.goal = c.s > 0 ? -c.s / H : Math.min(-c.s * 12, c.man ? 1.5 : .6); if (c.kv && c.s < 0) c.goal = Math.min(-c.s * 6, .8); }
    const rel = c => { let v = speedAt(c.a, c.r); if (c.o) v = add(v, speedAt(c.o, c.ro), -1); if (c.kv) v = add(v, c.kv, -1); return v; };
    for (const c of C) c.hard = -dot(rel(c), c.n);
    const apply = (c, J) => { give(c.a, c.r, J); if (c.o) give(c.o, c.ro, [-J[0], -J[1], -J[2]]); };
    for (let it = 0; it < 10; it++) for (const c of C) {
      const j = Math.max(c.J + (c.goal - dot(rel(c), c.n)) / c.K, 0), d = j - c.J; c.J = j; if (d) apply(c, [c.n[0] * d, c.n[1] * d, c.n[2] * d]);
      const v = rel(c), vt = add(v, c.n, -dot(v, c.n)), l = len(vt); if (l < 1e-5 || !c.J) continue; const t = [vt[0] / l, vt[1] / l, vt[2] / l], k = yielding(c.a, c.r, t) + (c.o ? yielding(c.o, c.ro, t) : 0);
      let T = add(c.T, t, -l / k); const m = c.mu * c.J, tl = len(T); if (tl > m) T = [T[0] * m / tl, T[1] * m / tl, T[2] * m / tl]; apply(c, add(T, c.T, -1)); c.T = T; }
  }
  function sub(player) {
    time += H; const awake = [];
    for (const pot of list) { if (pot.held) continue; if (!pot.broken) { const b = pot.b; if (b.asleep && player && Math.abs(player.x - b.x[0]) < b.reach + .5 && Math.abs(player.z - b.x[2]) < b.reach + .5) awake.push(b); else if (!b.asleep) awake.push(b); }
      else for (const s of pot.shards) if (!s.b.asleep || (player && Math.abs(player.x - s.b.x[0]) < s.b.reach + .45 && Math.abs(player.z - s.b.x[2]) < s.b.reach + .45 && Math.abs(player.y - s.b.x[1]) < 1.9)) awake.push(s.b); }
    if (!awake.length) return;
    // gravity and water
    for (const b of awake) { if (b.asleep) continue; b.v[1] -= G * H; let lo = 1e9, hi = -1e9; for (const p of b.at) lo = Math.min(lo, p[1]), hi = Math.max(hi, p[1]); const h = water(b.x[0], b.x[2]), wet = h > lo ? Math.min((h - lo) / Math.max(hi - lo, .02), 1) : 0;
      if (wet && !b.wet && len(b.v) > .6) emit('splash', [b.x[0], h, b.x[2]], len(b.v));
      b.wet = wet; if (!wet) { if (!b.shard && b.R[4] < .5) b.fill = 0; continue; } // lying on its side it runs out
      // clay displaces its own volume; a whole pot also the air in it, until it has filled
      let lift = b.m * 1000 / 1900; if (!b.shard) { b.fill = Math.min(b.fill + wet * .13 * H, 1); lift += b.room * 1000 * (1 - b.fill); }
      const c = [0, 0, 0]; let n = 0; for (const p of b.at) if (p[1] < h) c[0] += p[0], c[1] += p[1], c[2] += p[2], n++;
      const r = n ? [(c[0] / n - b.x[0]) * .3, (c[1] / n - b.x[1]) * .3, (c[2] / n - b.x[2]) * .3] : [0, 0, 0]; give(b, r, [0, lift * G * wet * H, 0]); const k = Math.exp(-wet * 2.8 * H); b.v = [b.v[0] * k, b.v[1] * k, b.v[2] * k]; b.w = [b.w[0] * k, b.w[1] * k, b.w[2] * k]; }
    const first = [], mid = [], last = [];
    for (const b of awake) if (player) man(b, first, player);
    for (const b of awake) { if (b.shard || b.asleep) continue; for (const pot of list) { const c = pot.b; if (pot.broken || pot.held || c === b || len(add(b.x, c.x, -1)) > b.reach + c.reach + .05) continue; pair(b, c, mid); pair(c, b, mid); } }
    for (const pot of list) if (!pot.broken && !pot.held && !pot.b.asleep && !awake.includes(pot.b)) awake.push(pot.b);      // woken just now
    for (const b of awake) if (!b.asleep) contacts(b, last, player);
    const C = [...first, ...mid, ...last]; if (C.length) solve(C);
    // who was hit too hard
    const broke = new Map(), hurt = (pot, c, strength, at, extra) => { const b = pot.b; if (strength > b.limit + (!c.man && time - (b.nudged ?? -9) < 1.2 ? 1 : 0))      // one that was only walked into goes over without breaking
       { const h = broke.get(pot); if (!h || h.strength < strength) broke.set(pot, { at, strength, extra }); } else knock(pot, at, strength); };
    for (const c of C) { if (c.a.shard || c.hard < .45 || c.hard * H < Math.max(c.s, 0) - 1e-4) continue;
      for (const [b, r] of c.o ? [[c.a, c.r], [c.o, c.ro]] : [[c.a, c.r]]) { if (b.wet > .3) continue; const share = Math.sqrt(Math.min(1 / (c.K * b.m), 1)); hurt(b.pot, c, c.man ? c.hard * SOFT : c.hard * share * (c.o ? 1.1 : 1), add(b.x, r), c.man ? [c.kv[0] * .35, 0, c.kv[2] * .35] : undefined); } }
    // caught between the player and something that will not give: it breaks
    for (const c of first) { const b = c.a; if (b.shard || c.s > -.05) continue; const held = last.some(q => q.a === b && q.J > 0 && dot(q.n, c.n) < -.45 && b.x[1] + q.r[1] > player.y + .1)      // a wall holds it, not the lip of a floor slab
         || mid.some(q => (q.a === b || q.o === b) && q.J > 0 && (q.a === b ? dot(q.n, c.n) : -dot(q.n, c.n)) < -.45);
      if (held) hurt(b.pot, c, b.limit + .5 + len(c.kv) * .2, add(b.x, c.r)); }
    for (const [pot, h] of broke) shatter(pot, h.at, h.strength, h.extra);
    // move
    const touched = new Set(); for (const c of C) if (c.J > 0) { touched.add(c.a); if (c.o) touched.add(c.o); }
    for (const b of awake) { if (b.asleep || (!b.shard && b.pot.broken)) continue;
      if (touched.has(b)) b.ground = .12; else b.ground = Math.max((b.ground ?? 0) - H, 0);      // resting things leave the floor for a step or two
      const on = b.ground > 0, v2 = dot(b.v, b.v), w2 = dot(b.w, b.w);
      if (on) {      // rolling resistance and the grit under it, so that things come to rest
        const slow = v2 < .12 && w2 < 3, k = 1 - (slow ? (b.shard ? 9 : 2.5) : .5) * H, kw = 1 - (slow ? (b.shard ? 9 : 3) : b.shard ? 2 : .9) * H; b.v[0] *= k; b.v[2] *= k; b.w = [b.w[0] * kw, b.w[1] * kw, b.w[2] * kw]; }
      const s = len(b.v); if (s > 14) b.v = [b.v[0] * 14 / s, b.v[1] * 14 / s, b.v[2] * 14 / s]; const s_w = len(b.w); if (s_w > 30) b.w = [b.w[0] * 30 / s_w, b.w[1] * 30 / s_w, b.w[2] * 30 / s_w];
      const [a, x, y, z] = b.q, [p, q, r] = b.w, h = H / 2; const Q = [a - h * (p * x + q * y + r * z), x + h * (p * a + q * z - r * y), y + h * (q * a + r * x - p * z), z + h * (r * a + p * y - q * x)], l = Math.hypot(...Q); b.q = [Q[0] / l, Q[1] / l, Q[2] / l, Q[3] / l];
      b.x = add(b.x, b.v, H); turn(b); place(b); project(b, stones(b, .05));
      const quiet = (on && v2 < (b.shard ? .012 : .006) && w2 < (b.shard ? .3 : .08)) || (b.wet === 1 && v2 < .002 && w2 < .02); b.still = quiet ? b.still + H : Math.max(b.still - H * 2, 0); if (b.shard) { b.age = (b.age ?? 0) + H; if (b.age > 4.5 && on && v2 < .09) b.still = 1; }      // a shard that only trembles has had long enough
      if (b.still > .4 || b.x[1] < -30) b.asleep = true, b.v = [0, 0, 0], b.w = [0, 0, 0];
    }
  }
  const renew = pot => { pot.broken = false; pot.shards = null; pot.b.fill = 0; pot.b.wet = 0; pot.b.v = [0, 0, 0]; pot.b.w = [0, 0, 0]; pot.b.x = [...pot.first]; pot.b.q = [...pot.firstQ]; turn(pot.b); place(pot.b); pot.b.asleep = true; pot.b.late = true; emit('mend', pot); };
  return {
    list,
    on(name, f) { (events[name] ??= []).push(f); },
    /** dt: seconds since the last call. player: {x, y (feet), z, vx, vy, vz}, or nothing. */
    step(dt, player) {
      for (const pot of list) { pot.moved = false; pot.b.moved = false; if (pot.shards) for (const s of pot.shards) s.moved = s.b.moved = false; }
      rest += dt; let n = Math.floor(rest / H + 1e-6); rest -= n * H; if (n > MOST) n = MOST, rest = 0; for (let i = 0; i < n; i++) sub(player);
      for (const pot of list) { if (pot.broken) { let all = true; for (const s of pot.shards) { s.moved ||= s.b.moved; s.asleep = s.b.asleep; all &&= s.asleep; } pot.asleep = all; } else pot.moved = pot.b.moved || !!pot.b.late, pot.b.late = false, pot.asleep = pot.b.asleep; }
    },
    /** Somebody's hands, or the raft, hold this pot: it goes where set() puts it (the middle of its foot, turned a degrees) until free() lets it stand on its own. */
    hold(pot) { pot.held = true; pot.b.v = [0, 0, 0]; pot.b.w = [0, 0, 0]; }, free(pot) { pot.held = false; pot.b.ok = null; pot.b.asleep = false; pot.b.still = 0; pot.b.wet = 0; },
    set(pot, [x, y, z], a = 0, lean = null) { const b = pot.b, h = a * Math.PI / 360, c = Math.cos(h), s = Math.sin(h); b.q = [c, 0, s, 0]; if (lean) { const [w, i, j, k] = lean; b.q = [w * c - j * s, i * c - k * s, w * s + j * c, k * c + i * s]; } /* first turned, then leaned */ turn(b); b.x = add([x, y, z], mv(b.R, b.c)); place(b); b.late = true; },
    /** So that nobody runs out of them: while fewer than `most` are whole, broken ones that nobody is near stand in their old places again. */
    mend(player, most = 10) { let whole = list.filter(q => !q.broken && !q.b.K.solid).length; for (const pot of list) { if (whole >= most) return; if (!pot.broken || Math.hypot(pot.first[0] - player.x, pot.first[2] - player.z) < 12 || pot.shards.some(s => Math.hypot(s.b.x[0] - player.x, s.b.x[2] - player.z) < 12)) continue; renew(pot); whole++; } },
    /** One of this kind is always left in a room, even one that is shut: behind the back of whoever broke the last one it stands in its old place again. */
    stock(player, kind, inside) { if (!inside(player.x, player.z) || list.some(q => q.kind === kind && !q.broken && (q.held || inside(q.b.x[0], q.b.x[2])))) return; for (const pot of list) { if (pot.kind !== kind || !pot.broken || !inside(pot.first[0], pot.first[2])) continue; const dx = pot.first[0] - player.x, dz = pot.first[2] - player.z, d = Math.hypot(dx, dz); if (d > 3 && (dx * Math.sin(player.yaw) - dz * Math.cos(player.yaw)) / d < .15) return renew(pot); } },
    /** A blow (a thrown thing, a falling stone): impulse in N s at a point. A pot here weighs 50 to 90 kg. */
    hit(point, impulse) {
      let best = null, d = .3; for (const pot of list) for (const b of pot.broken ? pot.shards.map(s => s.b) : [pot.b]) { const l = len(add(point, b.x, -1)) - b.reach; if (l < d) d = l, best = b; }
      if (!best) return false; const pot = best.pot, r = add(point, best.x, -1), strength = len(impulse) / best.m * .85; wake(best); give(best, r, impulse); if (!best.shard) { if (strength > best.limit) shatter(pot, point, strength); else knock(pot, point, strength); } return true;
    },
  };
}
