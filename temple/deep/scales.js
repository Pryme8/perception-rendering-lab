// The scale in the sun room (puzzle 5). The light that woke the god comes out behind his eyes, through two small stone suns over the door, and falls on the two pans.
// One pan is polished: whatever flat bright thing lies there throws the light on, up to a third small sun on the far wall, and while that one is lit the stone door stays
// open. Nothing asks what lies on the scale; it is only counted how much light arrives. So a thing in the idol's place has to do two jobs:
//   weigh enough: the light comes in at a slant, so it only meets a surface that hangs at the right height, and how high the pan hangs is a matter of weight
//   send the light on: jade lets it through to the polished pan. Clay stops it. Water in a wide bowl throws it back like a mirror; in a narrow neck the rim is in the way
// The water stands higher than the pan's own floor, so the bowl has to hang a little lower than the idol did: the same weight is not quite enough, a full bowl is too much.
// No graphics here: the page draws the same light, deep/test.mjs plays it.
import { weigh } from './raft.js?v=f2dd8f3f';
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], add = (a, b, t) => a.map((v, i) => v + b[i] * t), unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
export const PAN = [84.6, 1.15, -1.45], OTHER = [84.6, 1.15, 1.45], LOCK = [91.08, 5.1, 0], BEAM = .15, SEEN = .22, NEED = .34, GIVE = .019, MOST = .50, WIDE = .42; // metres: the polished floor of both pans when they hang level, the heart of the sun on the far wall, how wide the beam and that heart are; share of the beam that has to arrive; metres a pan sinks for a kilogram too much, and at most; how wide the polish is
export const HOME = [86.3, .02, -2.6]; // a free place on the floor before the altar
const rise = (LOCK[1] - PAN[1]) / (LOCK[0] - PAN[0]), aside = (LOCK[2] - PAN[2]) / (LOCK[0] - PAN[0]), DOOR = 76.46, back = PAN[0] - DOOR;
export const PORTS = [[DOOR, PAN[1] + rise * back, PAN[2] - aside * back], [DOOR, PAN[1] + rise * back, OTHER[2] + aside * back]], IN = [unit([1, -rise, aside]), unit([1, -rise, -aside])], OUT = unit([1, rise, aside]);
export const SLANT = -IN[0][1] / Math.hypot(IN[0][0], IN[0][2]); // how steep the light falls: metres down for a metre along
// the inside of the pots, bottom to rim: [height, radius] (tools/temple_pots.py), and how high the water stands in a full one
const INNER = { olla: { full: .675, r: [[.032, .15], [.055, .236], [.175, .303], [.30, .313], [.44, .278], [.545, .188], [.598, .13], [.64, .126], [.69, .15], [.72, .19]] }, vase: { full: .895, r: [[.028, .117], [.03, .12], [.075, .094], [.18, .137], [.37, .194], [.52, .21], [.65, .186], [.755, .112], [.83, .084], [.895, .102], [.95, .154]] },
  tripod: { full: .36, r: [[.149, .09], [.17, .19], [.21, .245], [.29, .263], [.355, .248], [.42, .278]] }, face: { full: .70, r: [[.03, .13], [.05, .205], [.16, .248], [.29, .257], [.42, .234], [.53, .182], [.60, .14], [.655, .138], [.74, .165], [.78, .202]] } };
const wide = (K, h) => { const r = K.r; for (let i = 1; i < r.length; i++) if (h <= r[i][0]) { const t = Math.max((h - r[i - 1][0]) / (r[i][0] - r[i - 1][0]), 0); return r[i - 1][1] + (r[i][1] - r[i - 1][1]) * t; } return r.at(-1)[1]; };
for (const K of Object.values(INNER)) { K.up = [[0, K.r[0][0]]]; let v = 0; for (let i = 0, n = 60, lo = K.r[0][0], s = (K.full - lo) / n; i < n; i++) { v += wide(K, lo + (i + .5) * s) ** 2; K.up.push([v, lo + (i + 1) * s]); } K.up.forEach(q => q[0] /= v); }
/** Where the water stands in a pot: height over its foot, and how wide it is there. null: nothing to see. */
export function level(pot) { const K = INNER[pot.kind], f = pot.b.fill; if (!K || f < .02) return null; let i = 1; while (i < K.up.length - 1 && K.up[i][0] < f) i++; const [a, b] = [K.up[i - 1], K.up[i]], h = a[1] + (b[1] - a[1]) * Math.min((f - a[0]) / (b[0] - a[0] || 1), 1); return { h, r: wide(K, h) }; }
/** Kilograms of water a pot holds, as raft.js weighs it. */
export const holds = pot => Math.max(pot.b.room - pot.b.m / 1900, 0) * 900;
/** idol: the pot-like thing of kind idol. awake(): the god's eyes are lit. */
export function createScales({ raft, idol, awake }) {
  const s = { pan: { pot: null }, sink: 0, v: 0, a: 0, light: 0, charge: 0, open: false, idol, floor: [...PAN], what: 'bare', rings: [], surface: PAN[1], reflect: WIDE, taken: false, ripple: 0, at: [...PAN], won: false }, own = idol.b.m, N = 7, P = [], side = unit([-IN[0][2], 0, IN[0][0]]), up = [side[1] * IN[0][2] - side[2] * IN[0][1], side[2] * IN[0][0] - side[0] * IN[0][2], side[0] * IN[0][1] - side[1] * IN[0][0]]; for (let i = -N; i <= N; i++) for (let j = -N; j <= N; j++) if (i * i + j * j <= N * N) P.push(add(add(PORTS[0], side, i / N * BEAM), up, j / N * BEAM));
  const face = q => q === idol || q.kind === 'face' ? -90 : 20; // they look at the door
  function settle() { s.floor[1] = PAN[1] - s.sink; s.floor[2] = PAN[2] * Math.sqrt(1 - (s.sink / PAN[2]) ** 2); s.at = [...s.floor]; const q = s.pan.pot; if (q) q.held = true; const w = q && q !== idol ? level(q) : null; s.what = !q ? 'bare' : q === idol ? 'idol' : w ? 'water' : 'clay'; s.surface = s.floor[1] + (w?.h ?? 0); s.reflect = w ? w.r : s.what === 'clay' ? 0 : WIDE; s.rings = w ? INNER[q.kind].r.filter(([h]) => h > w.h).map(([h, r]) => [h - w.h, r]) : []; }
  /** How much of the beam gets to the sun on the far wall: every thread of it is followed down to the bright surface, past the rim both ways, and up. */
  function count() { let n = 0; const c = s.floor; if (s.reflect > 0) for (const p of P) { const t = (s.surface - p[1]) / IN[0][1], q = add(p, IN[0], t), x = q[0] - c[0], z = q[2] - c[2]; if (x * x + z * z > s.reflect ** 2) continue; let free = true; for (const [h, r] of s.rings) { const a = h / IN[0][1], b = h / OUT[1]; if ((x + IN[0][0] * a) ** 2 + (z + IN[0][2] * a) ** 2 > r * r || (x + OUT[0] * b) ** 2 + (z + OUT[2] * b) ** 2 > r * r) { free = false; break; } } if (!free) continue;
      const u = (LOCK[0] - q[0]) / OUT[0]; if ((q[1] + OUT[1] * u - LOCK[1]) ** 2 + (q[2] + OUT[2] * u - LOCK[2]) ** 2 < SEEN * SEEN) n++; } return n / P.length; }
  /** The narrowest ring over the water, for the page: [height over the water, radius]. */
  s.rim = () => s.rings.reduce((a, b) => b[1] - b[0] / SLANT < a[1] - a[0] / SLANT ? b : a, [0, 9]);
  s.load = pot => { if (s.pan.pot || !pot) return false; s.pan.pot = pot; if (raft.carried === pot) raft.carried = null; pot.b.v = [0, 0, 0]; s.v += .25; s.moved = true; return true; };
  /** As it is after a step, for trying a later one: the god awake (4), or the bowl in the idol's place (5). */
  s.jump = (n, bowl) => { if (n >= 5) { s.pan.pot = null; pots.set(idol, HOME, 0); pots.free(idol); bowl.b.fill = .92; s.load(bowl); s.taken = s.won = true; for (let i = 0; i < 900; i++) s.step(1 / 60); s.taken = true; } s.charge = 1; s.open = true; };
  /** Is this place inside the room behind the stone door? */
  s.inside = (x, z) => x > 76.6 && x < 92 && Math.abs(z) < 8;
  s.measure = () => { settle(); return s.light = awake() ? count() : 0; };
  let pots = null, lost = 0; s.use = p => { pots = p; };
  /** tell(n): 'dark' when the idol is lifted and the door goes shut, 'idol' when something else holds it open. */
  s.step = (dt, tell = () => { }) => { if (s.pan.pot && (raft.carried === s.pan.pot || s.pan.pot.broken)) { if (s.pan.pot === idol) s.taken = true; s.pan.pot = null; s.v -= .2; }
    const q = s.pan.pot, kg = q ? weigh(q) : 0, want = Math.max(-MOST, Math.min(MOST, (kg - own) * GIVE)); for (let left = Math.min(dt, .1); left > 0; left -= 1 / 120) { const h = Math.min(left, 1 / 120); s.v += ((want - s.sink) * 14 - s.v * 4.6) * h; s.sink += s.v * h; if (Math.abs(s.sink) > MOST + .02) s.sink = Math.sign(s.sink) * (MOST + .02), s.v *= -.25; }
    // an idol that fell into deep water comes back by itself
    lost = !idol.held && idol.b.wet > .3 ? lost + dt : 0; if (lost > 8 && pots) { lost = 0; if (s.back?.()) { /* flood.js knows a better place */ } else if (!q) s.load(idol); else pots.set(idol, HOME), pots.free(idol); }
    settle(); if (q && pots) pots.set(q, s.floor, face(q)); s.ripple = Math.max(s.ripple * Math.exp(-dt * .9), Math.min(Math.abs(s.v) * .8, 1)); s.light = awake() ? count() : 0;
    const e = s.light / NEED; s.charge = e >= 1 ? Math.min(s.charge + dt / 1.1, 1) : Math.max(s.charge - dt / .6, .35 * Math.min(e, 1)); if (s.charge >= 1) s.open = true; else if (e < 1 && s.charge < .5) { if (s.open && s.taken && !q) tell('dark'); s.open = false; }
    if (s.open && q && q !== idol) { if (!s.won) s.won = true, tell('idol'); } };
  s.load(idol); s.v = 0; settle(); return s;
}
