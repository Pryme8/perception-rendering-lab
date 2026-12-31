// The gears behind the wheel. All teeth have one size (tools/regear.py cuts them), so the radius follows from the number of teeth, a gear turns as often as its
// teeth say, and two gears mesh when their circles touch. The first one sits on the wheel's own shaft, the last one winds the roof open. Between them a gear is
// missing: two pegs are free, three gears lie about, and one choice is right.
export const TOOTH = 3.68 / 36, SIZE = n => n * TOOTH, HALF = .192; // radius a tooth adds; half the thickness of a gear one can carry
const G = (id, x, z, n) => ({ id, x, z, n, r: SIZE(n) });
export const TRAIN = [ // plan x and z on the north wall, teeth. tools/temple_layout.py puts them at the same places
  G('pinion', 38, 2.9, 16), G('sun', 42.801, 5.1815, 36), G('out', 47.8145, 2.1609, 10), G('up-1', 49.0667, 4.5052, 16), G('up-2', 49.6357, 7.7264, 16), G('up-3', 49.7504, 10.9955, 16)];
export const PEGS = [{ id: 'left', x: 45.9814, z: 2.0011 }, { id: 'right', x: 49.4138, z: 1.8209 }], TEETH = { small: 6, medium: 8, large: 11 }, LOOSE = Object.fromEntries(Object.entries(TEETH).map(([k, n]) => [k, SIZE(n)]));
const NEAR = .06, TAU = 2 * Math.PI, touch = (a, b) => Math.abs(Math.hypot(a.x - b.x, a.z - b.z) - a.r - b.r) <= NEAR; // teeth reach this far
/** How far b must still turn so that a tooth of a stands in a gap of b. Gears turn with the clock, seen from the room; the first tooth points along x. */
export const slip = (a, ta, b, tb) => { const p = Math.atan2(b.z - a.z, b.x - a.x), u = (p + ta) * a.n / TAU + (p + Math.PI + tb) * b.n / TAU - .5; return (Math.round(u) - u) * TAU / b.n; };
export function createWorks() {
  const on = { left: null, right: null }, turn = {}, w = { on, turn, held: null, roof: 0, rate: {}, lastTry: null,
    /** What would happen with this gear on this peg: 'fits' or 'big'. */
    fit(size, peg) { const p = PEGS.find(q => q.id === peg), r = LOOSE[size], all = [...TRAIN, ...PEGS.filter(q => q.id !== peg && on[q.id]).map(q => ({ ...q, n: TEETH[on[q.id]], r: LOOSE[on[q.id]] }))]; return all.some(g => Math.hypot(g.x - p.x, g.z - p.z) < g.r + r - NEAR) ? 'big' : 'fits'; },
    take(size) { if (w.held) return false; for (const k in on) if (on[k] === size) { if (w.winding) return false; on[k] = null; } w.held = size; return true; }, drop() { const s = w.held; w.held = null; return s; },
    put(peg) { if (!w.held || on[peg]) return null; const r = w.fit(w.held, peg); w.lastTry = r; if (r === 'fits') on[peg] = w.held, w.held = null; return r; },
    gears: () => [...TRAIN, ...PEGS.filter(q => on[q.id]).map(q => ({ ...q, id: 'peg-' + q.id, n: TEETH[on[q.id]], r: LOOSE[on[q.id]] }))],
    /** Teeth into gaps, starting from the shaft and then in every group that stands apart: a gear just put on is nudged into place, by half a tooth at most. */
    settle(k) { const L = w.gears(), done = new Set(); for (const g of L) { if (done.has(g)) continue; done.add(g); const todo = [g]; while (todo.length) { const a = todo.pop(); for (const b of L) if (!done.has(b) && touch(a, b)) done.add(b), turn[b.id] = (turn[b.id] ?? 0) + k * slip(a, turn[a.id] ?? 0, b, turn[b.id] ?? 0), todo.push(b); } } },
    /** drive: how fast the wheel's shaft turns. */
    step(dt, drive) { const L = w.gears(), rate = w.rate = { pinion: drive }, todo = [L[0]]; while (todo.length) { const a = todo.pop(); for (const b of L) if (rate[b.id] === undefined && touch(a, b)) rate[b.id] = -rate[a.id] * a.n / b.n, todo.push(b); } for (const g of L) turn[g.id] = ((turn[g.id] ?? 0) + (rate[g.id] ?? 0) * dt) % TAU; w.settle(1 - Math.exp(-dt * 14)); w.roof = Math.max(0, Math.min(w.roof + Math.abs(rate['up-3'] ?? 0) * Math.sign(drive) * dt / 2.6, 1)); }, get joined() { return w.rate['up-3'] !== undefined; }, get winding() { const v = (w.rate['up-3'] ?? 0) && w.rate.pinion; return v > .01 && w.roof < 1 || v < -.01 && w.roof > 0; } }; // turned back, the train winds the roof shut again
  turn.pinion = slip(TRAIN[1], 0, TRAIN[0], 0); w.settle(1); // the sun's face starts upright
  return w;
}
