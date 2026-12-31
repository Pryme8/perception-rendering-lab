// The raft with the second mirror, and the pots that weigh it down (puzzle 3). It is a real float: how deep it lies follows from what it weighs and from the shape of its
// logs, and nothing but its height decides whether the mirror passes under the low arch. No graphics here: the page and deep/test.mjs use the same file.
//   Once it lies at the path it leans to the side where the weight is (puzzle 4): its mirror turns but does not tilt, so the whole raft has to. On the way the hands
//   that hold it keep it level.
//   too little water: it lies on the slip and cannot be moved. Enough water: it floats, but light as it is the mirror strikes the arch. Three or four full pots push it down.
import { pool } from './place.js'; import { placing, mul } from './solid.js';
export const LIGHT = 1110, MAN = 80, BERTH = { x: 53.4, z: 3.68 }, LANDING = { x: 23.72, z: 15.6 } /* where the stair used to begin, for a raft that comes up with the flood */, SLOTS = [[-.88, -1], [.88, -1], [-.88, 1], [.88, 1], [-.88, 0], [.88, 0]].map(([x, z], i) => ({ x, z, y: i < 4 ? .715 : .53 })); // kg; scene metres; places for pots seen from the raft's middle
/** For trying the later steps: the raft at the path, loaded and aimed so that the sunbeam finds the god's eye. */
export const AIMED = { slots: [0, 2, 4, 1], a: 66.88, tilt: -44.32, raft: -148.75, load(raft, pots) { pots.list.filter(q => q.kind !== 'idol').slice(-4).forEach((q, i) => { raft.take(q); raft.fill(); raft.load_(raft.slots[AIMED.slots[i]]); }); }, aim(raft, beams, level) { raft.a = AIMED.raft; raft.put(BERTH.x, BERTH.z, level - .36); for (let i = 0; i < 900; i++) raft.step(1 / 60, null); beams.a = AIMED.a; beams.tilt = AIMED.tilt; beams.pose(); beams.measure(); } };
const HALF = [1.23, 1.6], FOOT = .03, STEP = 1 / 60, SPEED = 1.0;
/** Cubic metres under water when the raft lies d metres deep: seven logs, two beams, the stone in the middle. */
export const under = d => { const a = .155, b = .247, c = .276, u = Math.max(-1, Math.min(1, (d - c) / b)), part = (lo, hi, v) => v * Math.max(0, Math.min(1, (d - lo) / (hi - lo))); return 7 * 3.15 * a * b * (Math.PI / 2 + Math.asin(u) + u * Math.sqrt(1 - u * u)) + part(.506, .713, .255) + part(.713, .989, .35); };
export const draught = kg => { let lo = 0, hi = 1.2; for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (under(m) * 1000 < kg) lo = m; else hi = m; } return (lo + hi) / 2; };
/** How far the floating raft leans under loads [[kg, x, z], ...]: radians, +x side down, +z side down. The logs' waterline (cubic metres a radian) against how high the weight sits. */
export const leans = loads => { let w = 0, a = 0, b = 0; for (const [m, x, z] of loads) w += m, a += m * x, b += m * z; const high = 666 + .85 * w, most = .21, c = v => most * Math.tanh(v / most); return [c(a / Math.max(3440 - high, 500)), c(b / Math.max(5640 - high, 800))]; };
/** What a pot weighs with the water in it. */
export const weigh = pot => pot.b.m + pot.b.fill * Math.max(pot.b.room - pot.b.m / 1900, 0) * 900;
export function createRaft(solid, pots) {
  const bodies = solid.bodies.filter(b => b.item.at === 'raft'), get = n => bodies.find(b => b.item.part === n), deck = get('raft'), home = [deck.m[12], deck.m[13], deck.m[14]], start = bodies.map(b => Float64Array.from(b.m)), own = new Set(bodies);
  // the points that can strike something: the rim of the logs, and the corners of the stand and the mirror
  const points = []; for (const h of [.2, .45]) for (let k = 0; k < 2; k++) for (const s of [-1, 1]) for (let i = 0, n = k ? 8 : 10; i <= n; i++) { const u = (i / n * 2 - 1); points.push(k ? [u * HALF[0], h, s * HALF[1]] : [s * HALF[0], h, u * HALF[1]]); } const low = points.length;
  for (const n of ['raft-stand', 'raft-mirror']) { const b = get(n), v = b.local.flatMap(h => [...h.v]), P = []; for (let i = 0; i < v.length; i += 3) P.push([0, 1, 2].map(k => v[i] * b.m[k] + v[i + 1] * b.m[4 + k] + v[i + 2] * b.m[8 + k] + b.m[12 + k] - home[k])); P.sort((a, c) => c[1] - a[1]); for (let i = 0; i < P.length; i += Math.ceil(P.length / 40)) points.push(P[i]); points.push(P[0]); }
  const tall = Math.max(...points.map(p => p[1])), slots = SLOTS.map(s => ({ ...s, pot: null })), list = [], col = [0, 0, 0];
  const r = { x: home[0], y: home[1], z: home[2], vx: 0, vz: 0, slots, tall, points, bodies, start, home, deck, held: null, afloat: false, moored: false, jammed: false, strike: null, kg: LIGHT, moved: true, left: false, carried: null, lean: [0, 0], a: get('raft-mirror').item.a, mirror: get('raft-mirror'),
    /** Turns the mirror on its stand; it has no way to tilt. */
    turn(a) { r.a = (r.a + a) % 360; place(); },
    get load() { return slots.reduce((s, q) => s + (q.pot ? weigh(q.pot) : 0), 0); }, get top() { return r.y + tall; }, slotAt: q => { const v = [r.x + q.x, r.y + q.y, r.z + q.z]; return L ? [0, 1, 2].map(k => v[0] * L[k] + v[1] * L[4 + k] + v[2] * L[8 + k] + L[12 + k]) : v; },
    /** Is this place on the raft (or within m metres of its edge)? */
    beside(p, m = 0) { return Math.abs(p.x - r.x) < HALF[0] + m && Math.abs(p.z - r.z) < HALF[1] + m; }, aboard: p => p.on === deck,
    grab(p) { r.held = { x: p.x - r.x, z: p.z - r.z }; if (r.moored) r.left = true, r.moored = false; }, drop() { r.held = null; },
    // --- pots in the hands and on board
    take(pot) { if (r.carried || pot.broken) return false; for (const s of slots) if (s.pot === pot) s.pot = null; r.carried = pot; pots.hold(pot); return true; },
    fill() { if (r.carried) r.carried.b.fill = 1; }, free: () => slots.filter(s => !s.pot),
    load_(slot) { const p = r.carried; if (!p || slot.pot) return false; slot.pot = p; r.carried = null; stow(slot); return true; },
    down(x, y, z, a = 0) { const p = r.carried; if (!p) return false; r.carried = null; pots.set(p, [x, y, z], a); pots.free(p); return true; },
    put(x, z, y) { r.x = x; r.z = z; if (y !== undefined) r.y = y; r.vx = r.vz = 0; place(); },
    /** wish: where the one who holds it wants to go, -1..1 in x and z. Returns how far it went. */
    step(dt, p, wish = [0, 0]) { left_ = Math.min(left_ + dt, .1); const x0 = r.x, y0 = r.y, z0 = r.z; r.moved = false; while (left_ >= STEP) { left_ -= STEP; small(p, wish); } const d = [r.x - x0, r.y - y0, r.z - z0]; { const on = p && r.aboard(p), want = r.moored && r.afloat ? leans([...slots.filter(s => s.pot).map(s => [weigh(s.pot), s.x, s.z]), ...(on ? [[MAN + (r.carried ? weigh(r.carried) : 0), p.x - r.x, p.z - r.z]] : [])]) : [0, 0], e = 1 - Math.exp(-dt * 1.3), was = [...r.lean]; for (let i = 0; i < 2; i++) r.lean[i] = Math.abs(want[i] - r.lean[i]) < 2e-5 ? want[i] : r.lean[i] + (want[i] - r.lean[i]) * e; if (r.lean[0] !== was[0] || r.lean[1] !== was[1]) { if (on) p.y -= (r.lean[0] - was[0]) * (p.x - r.x) + (r.lean[1] - was[1]) * (p.z - r.z); r.moved = true; place(); } }
      if (Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]) > 1e-6) { r.moved = true; place(); if (p && (r.held || r.aboard(p))) { p.x += d[0]; p.z += d[2]; if (r.aboard(p)) p.y += d[1]; } } return d; } };
  let left_ = 0, L = null, turned = null; const stow = s => pots.set(s.pot, r.slotAt(s), s.x * 90 + s.z * 40, turned);
  // leaning is a small turn about the middle of the raft at the waterline: the axis lies flat, across the way it leans
  function tip() { const [a, b] = r.lean, l = Math.hypot(a, b); if (l < 1e-5) { L = turned = null; return; } const k = [b / l, 0, -a / l], c = Math.cos(l), s = Math.sin(l), row = v => { const d = k[0] * v[0] + k[2] * v[2], x = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]]; return v.map((q, i) => q * c + x[i] * s + k[i] * d * (1 - c)); }, X = row([1, 0, 0]), Y = row([0, 1, 0]), Z = row([0, 0, 1]), o = [r.x, r.y + .35, r.z];
    L = [...X, 0, ...Y, 0, ...Z, 0, ...[0, 1, 2].map(i => o[i] - o[0] * X[i] - o[1] * Y[i] - o[2] * Z[i]), 1]; turned = [Math.cos(l / 2), k[0] * Math.sin(l / 2), 0, k[2] * Math.sin(l / 2)]; }
  function place() { tip(); bodies.forEach((b, i) => { let m = b === r.mirror ? placing({ ...b.item, a: r.a }) : Float64Array.from(start[i]); m[12] += r.x - home[0]; m[13] += r.y - home[1]; m[14] += r.z - home[2]; if (L) m = mul(m, L); b.set(m); b.was = b.m; }); for (const s of slots) if (s.pot) stow(s); }
  /** A point going from a to b: through which side of this stone does it enter? */
  function enters(s, a, b) { for (let k = 0; k < 3; k++) if (Math.max(a[k], b[k]) < s.lo[k] || Math.min(a[k], b[k]) > s.hi[k]) return null; const n = s.n; let t0 = -1e9, t1 = 1e9, at = -1, deep = 0; for (let q = 0; q < n.length; q += 4) { const u = n[q] * a[0] + n[q + 1] * a[1] + n[q + 2] * a[2] - n[q + 3], v = n[q] * b[0] + n[q + 1] * b[1] + n[q + 2] * b[2] - n[q + 3]; if (u >= 0 && v >= 0) return null; if (u >= 0) { const t = u / (u - v); if (t > t0) t0 = t, at = q, deep = -v; } else if (v >= 0) t1 = Math.min(t1, u / (u - v)); }
    if (at >= 0) return t0 < t1 && deep > 0 ? { x: n[at], z: n[at + 2], deep } : null; let best = 1e9; for (let q = 0; q < n.length; q += 4) { const h = Math.hypot(n[q], n[q + 2]); if (h < .7) continue; const v = (n[q + 3] - n[q] * b[0] - n[q + 1] * b[1] - n[q + 2] * b[2]) / h; if (v < best) best = v, at = q; } return at < 0 || best > .25 ? null : { x: n[at], z: n[at + 2], deep: best * Math.hypot(n[at], n[at + 2]) }; }
  function small(p, wish) {
    const t = STEP, on = p && r.aboard(p); r.kg = LIGHT + r.load + (on ? MAN + (r.carried ? weigh(r.carried) : 0) : 0); const want = pool.y - draught(r.kg);
    let ground = -9; solid.near(r.x - HALF[0], r.y - 1.2, r.z - HALF[1], r.x + HALF[0], r.y + .1, r.z + HALF[1], list); for (const s of list) if (!s.ball && !own.has(s.body)) for (const u of [-.9, 0, .9]) for (const v of [-.9, -.3, .3, .9]) { const c = solid.column(s, r.x + u * HALF[0], r.z + v * HALF[1], col); if (c && c[1] < r.y + .1) ground = Math.max(ground, c[1] - FOOT); } // roots give way, stone does not
    r.afloat = want > ground + .004; const goal = Math.max(want, ground); let y = r.y + (goal - r.y) * (1 - Math.exp(-t * 2.2)); if (Math.abs(goal - y) < 2e-4) y = goal; y = Math.max(y, ground);
    if (y > r.y) for (let i = low; i < points.length; i++) { const q = points[i]; if (q[1] < tall - .5) continue; const o = r.y + q[1] - .3, d = solid.ray(r.x + q[0], o, r.z + q[2], 1e-6, 1, 1e-6, .6); if (d < .6) y = Math.min(y, Math.max(r.y, o + d - .004 - q[1])); } r.jammed = want - y > .03 && y <= r.y + 1e-6 && want - ground > .03; r.y = y;
    // where it is wanted: by whoever holds it, or by its berth once it is near
    let vx = 0, vz = 0, pull = .9; const high = pool.y > 11.6, berth = high ? LANDING : BERTH, bx = berth.x - r.x, bz = berth.z - r.z, far = Math.hypot(bx, bz); if (far > 1.5) r.left = false; if (r.held && !r.left && far < .8) r.held = null;
    if (r.held) { const l = Math.max(Math.hypot(...wish), 1), k = SPEED * Math.sqrt(LIGHT / r.kg); vx = wish[0] / l * k; vz = wish[1] / l * k; } else if (far < 1.3 && !r.left) { const k = Math.min(.45, far * 1.2) / (far || 1); vx = bx * k; vz = bz * k; } else { pull = 2.2; if (high && !r.left) vx = bx / far * .32, vz = bz / far * .32; /* the water that leaves through the passage takes it along */ }
    if (!r.afloat || r.jammed) { r.vx = r.vz = 0; return; } const e = 1 - Math.exp(-t / pull); r.vx += (vx - r.vx) * e; r.vz += (vz - r.vz) * e; if (Math.hypot(r.vx, r.vz) < .002) r.vx = r.vz = 0;
    r.moored = !r.held && !r.left && far < .05; if (r.moored && Math.hypot(r.vx, r.vz) < .02) { r.x = berth.x; r.z = berth.z; r.vx = r.vz = 0; return; } if (!r.vx && !r.vz) return;
    let x = r.x + r.vx * t, z = r.z + r.vz * t; for (let k = 0; k < 4; k++) { solid.near(x - 1.5, r.y + .1, z - 1.8, x + 1.5, r.y + tall + .02, z + 1.8, list); let worst = 1e-4, c = null, who = 0, st = null;
      for (const s of list) { if (s.ball || own.has(s.body)) continue; for (let i = 0; i < points.length; i++) { const q = points[i], h = enters(s, [r.x + q[0], r.y + q[1], r.z + q[2]], [x + q[0], r.y + q[1], z + q[2]]); if (!h) continue; const l = Math.hypot(h.x, h.z); if (l < .2) continue; const d = h.deep / l; if (d > worst) worst = d, c = [h.x / l, h.z / l], who = i, st = s; } }
      if (!c) break; x += c[0] * (worst + 1e-4); z += c[1] * (worst + 1e-4); const v = r.vx * c[0] + r.vz * c[1]; if (v < 0) { if (v < -.08) r.hit = -v; if (who >= low && st.lo[1] > r.y + 1.6) r.strike = { gap: r.y + tall - st.lo[1], speed: -v, n: (r.strike?.n ?? 0) + 1 }; r.vx -= v * c[0]; r.vz -= v * c[1]; } if (k === 3) x = r.x, z = r.z, r.vx = r.vz = 0; }
    r.x = x; r.z = z; }
  place(); return r;
}
