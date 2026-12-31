// The way of the sunbeam over both mirrors to the rain god's eyes (puzzle 4). Real reflection and nothing else: the sun meets the island's mirror, that one sends it on,
// the raft's mirror meets it again, and it is counted how much light arrives in each eye. No graphics here: the page draws the same beam, deep/test.mjs plays it.
//   The island's mirror turns and tilts, but its frame strikes the stand before it could look up as far as the eyes: alone it only reaches the god's chest.
//   The raft's mirror turns but does not tilt. On a level raft its light goes over the god's head, and pots set down
//   where one reaches first (the quay's side) send it higher still; it has to bow the way
//   its mirror faces, to the island and the path, and that brings the light down to the eyes. The island's mirror does the fine aiming.
import { placing } from './solid.js?v=9c796aa6'; import { SUN } from './place.js?v=9c796aa6';
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const RADIUS = .97, EYES = [[65.12, 15.72, -1.62], [65.12, 15.72, 1.62]], EYE = .60, NEED = .20, HOLD = 1.8, TILT = [-52, -8]; // metres; square metres of beam that wake an eye, seconds it takes; degrees the island's mirror can tilt
export const bend = (d, n) => { const k = 2 * dot(d, n); return [d[0] - k * n[0], d[1] - k * n[1], d[2] - k * n[2]]; };
/** A mirror from the matrix of its model: middle of the bright side, its axes, its radius. */
export function disc(m) { const row = i => { const v = [m[i], m[i + 1], m[i + 2]], l = Math.hypot(...v); return [v.map(q => q / l), l]; }, [right, s] = row(0), [up] = row(4), [n] = row(8); return { at: [m[12] + n[0] * .05 * s, m[13] + n[1] * .05 * s, m[14] + n[2] * .05 * s], right, up, n, r: RADIUS * s }; }
/** item, body: the island's mirror. raft: raft.js. sun(): how far the roof is open, 0 to 1. */
export function createBeams({ solid, item, body, raft, sun }) {
  const b = { a: item.a, tilt: Math.max(item.tilt, TILT[0]), one: null, two: null, out: [null, null], meets: 0, /* the island's mirror is under water */ drowned: false, eye: [0, 0], charge: [0, 0], lit: [false, false], awake: false, spot: null, stopped: 0, version: 0, m: null };
  const K = 9, P = []; for (let i = -K; i <= K; i++) for (let j = -K; j <= K; j++) if (i * i + j * j < K * K) P.push([i / K, j / K]); let old = null, wait = 0;
  function pose() { b.m = placing({ ...item, a: b.a, tilt: b.tilt }); body.set(b.m); body.set(b.m); b.version++; }
  /** Turns the island's mirror a degrees around and t degrees up or down. Returns false where the frame strikes the stand. */
  b.turn = (a, t) => { const want = b.tilt + t; b.a = (b.a + a) % 360; b.tilt = Math.max(TILT[0], Math.min(TILT[1], want)); pose(); return want >= TILT[0] - 1e-9; }; b.pose = pose;
  function look() { b.one = disc(b.m); b.two = disc(raft.mirror.m); b.out[0] = bend(SUN.dir, b.one.n); b.out[1] = bend(b.out[0], b.two.n); }
  /** Follows a hundred and more threads of light from the raft's mirror both ways. */
  function count() {
    const { one, two, out: [u, w] } = b, face = -dot(u, two.n), leave = dot(u, one.n), lit = b.drowned ? 0 : sun(), dA = Math.PI * two.r * two.r / P.length * Math.max(face, 0) * lit, sum = [0, 0]; b.meets = 0; b.spot = null; b.eye = sum; if (lit < .02 || face < .02 || leave < .02 || dot(SUN.dir, one.n) > -.02) return;
    let n = 0, clear = null; for (const [x, y] of P) { const p = [0, 1, 2].map(i => two.at[i] + (two.right[i] * x + two.up[i] * y) * two.r), e = p.map((v, i) => v - one.at[i]), s = dot(e, one.n) / leave; if (s < .1) continue; const q = e.map((v, i) => v - u[i] * s); if (dot(q, q) > one.r * one.r) continue;
      const o = [0, 1, 2].map(i => one.at[i] + q[i] + u[i] * .1); if (solid.ray(...o, ...u, s) < s - .35) continue; n++; for (let k = 0; k < 2; k++) { const E = EYES[k], t = (E[0] - p[0]) / w[0]; if (!(t > 0) || (p[1] + w[1] * t - E[1]) ** 2 + (p[2] + w[2] * t - E[2]) ** 2 > EYE * EYE) continue; clear ??= {}; const way = clear[k] ??= []; if (way.length < 9 || way.some(v => !v)) { const free = solid.ray(p[0] + w[0] * .15, p[1] + w[1] * .15, p[2] + w[2] * .15, ...w, t) > t - .5; if (way.length < 9) way.push(free); if (!free) continue; } sum[k] += dA; } }
    b.meets = n / P.length; if (n) { const far = solid.ray(...two.at.map((v, i) => v + w[i] * .15), ...w, 60); b.spot = two.at.map((v, i) => v + w[i] * (far + .15)); } }
  /** tell(n): 'eye' when one eye has drunk enough, which wakes the god. */
  b.step = (dt, tell = () => { }) => { const m = raft.mirror.m, key = b.version + (b.drowned ? 'x' : '') + sun().toFixed(3) + [m[4], m[8], m[9], m[12], m[13], m[14]].map(v => v.toFixed(5)).join(); wait -= dt; if (key !== old && wait <= 0) { old = key; wait = .06; look(); count(); }
    for (let k = 0; k < 2; k++) { const e = b.eye[k] / NEED, c = b.charge[k], faint = .3 * Math.min(e, 1); b.charge[k] = b.lit[k] ? 1 : e >= 1 ? Math.min(c + dt / HOLD, 1) : c < faint ? Math.min(c + dt, faint) : Math.max(c - dt / (2 * HOLD), faint); if (b.charge[k] >= 1 && !b.lit[k]) { b.lit[k] = true; if (!b.awake) b.awake = true, tell('god'); } } };
  b.measure = () => { look(); count(); return b.eye; };
  pose(); look(); count(); return b;
}
