// The way out (puzzle 6). Whoever carries the idol out of the god's room sets off an old trap: the stair sinks into the pool, and the stone disc in the hall's outlet is let go
// and rolls shut. But the god is awake. His look moves to the small stone sun over the outlet, and like in the room behind him the stone stays open while that sun is lit.
// So the hall does not drown, and nobody gets up to the balcony either. Nothing here asks for the right idea; the rules are only these:
//   it took light in his eyes to wake the god; he stays awake as long as the sunbeam over both mirrors (beams.js) still falls on his face, from moment to moment.
//   Either mirror will do to take it away. A raft that merely leans under the idol or under feet moves the light too; that alone does not count against him so soon
//   lit eyes light the sun over the outlet, a lit sun holds the disc open, an open outlet keeps the pool at its old line. Without it the water has nowhere to go and rises
//   what floats rises with it, and with the raft its mirror: once the water has lifted it a little the light does not find back
//   the idol weighs a hundred kilograms. Nobody swims with it
//   at the balcony the water finds the passage, and pushes the slab at its end down
// The pool would really need a day to fill at this rate; here it takes a good minute. And it waits for whoever is under a ceiling. No graphics: the page and deep/flood-test.mjs use the same file.
import { pool, LOW, HIGH, isStair, isSlab, waterAt } from './place.js?v=c0138689'; import { NEED, EYES } from './beams.js?v=c0138689';
export const TOP = 12.07, SINK = 13.3, SLAB = 8.1, LAMP = [62, 8.9, -17.05], RATE = .21, STAIR = 7, SHUT = 5.5, OPEN = 3.2, FACE = 2.3, LEAN = 4.2; // metres; metres a second; seconds
const ease = t => t * t * (3 - 2 * t), unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); }, EYE = EYES[0], AT = unit(LAMP.map((v, i) => v - EYE[i])), BEFORE = unit([-1, -.32, .1]);
/** say(text): a word to the player. */
export function createFlood({ story, raft, scales, beams, player, solid, pots, say = () => { } }) {
  const p = player.p, idol = scales.idol, f = { on: false, stair: 0, /* 1: gone */ outlet: 1, /* 1: open */ hold: false, sees: true, look: 0, turn: 0, charge: 0, speed: 0, gate: 0, full: false, done: false, waits: false, t: 0, from: EYE, dir: BEFORE, sunk: 0, slab: 0, pause: 0 }; let kept = null;
  /** What the player can do about the light: the two mirrors, and what stands on the raft. The water's own small rise does not count. */
  const pose = () => [beams.a, beams.tilt, raft.a, ...raft.lean.map(v => v * 2)].map(v => v.toFixed(2)).join();
  /** Does the light still fall on his face? How far the beam passes from the nearer eye, in metres; FACE once a hand has turned a mirror, LEAN as long as only the raft leans. */
  const hand = () => [beams.a, beams.tilt, raft.a].map(v => v.toFixed(1)).join(); let aimed = '';
  f.off = () => { const s = beams.spot; if (!s || beams.meets <= .12 || s[0] < 61.5) return 99; const o = beams.two.at, w = beams.out[1], k = (EYE[0] - o[0]) / w[0]; return Math.min(...EYES.map(e => Math.hypot(o[1] + w[1] * k - e[1], o[2] + w[2] * k - e[2]))); };
  const struck = () => f.off() < (hand() === aimed ? LEAN : FACE); let wet = 0;
  /** How high the water may stand while the player is where he is. */
  const room = () => { const x = p.x, y = -p.z; if (scales.inside(p.x, p.z) || x > 72.6 && Math.abs(y) < 3) return -.15; if (y > 18 && x > 30 && x < 54) return 1.9; if (y < -17.6 && x > 42 && x < 70) return 1.6; const up = solid.ray(p.x, p.y + 1.7, p.z, 1e-6, 1, 1e-6, 16); return up < 16 && p.y < 11 ? p.y + 1.7 + up - .9 : 99; };
  function begin(tell) { f.on = story.hall = true; f.t = 0; f.look = 1; /* awake, and stays so */ kept = pose(); aimed = hand(); tell('stair'); }
  const sink = to => { solid.shift(isStair, f.sunk - to); f.sunk = to; }, drop = to => { solid.shift(isSlab, f.slab - to); f.slab = to; };
  /** An idol that sank comes back: while the hall is dry onto the path by the god, later onto the raft. */
  scales.back = () => { if (!f.on) return false; if (pool.y < -.25) { pots.set(idol, [57.4, .14, -2.6], 90); pots.free(idol); return true; } let s = raft.free()[0]; if (!s) { s = raft.slots.at(-1); const q = s.pot; s.pot = null; pots.free(q); } const had = raft.carried; raft.carried = idol; pots.hold(idol); raft.load_(s); raft.carried = had; return true; };
  /** tell(n): 'stair' it begins, 'flood' the outlet is shut, 'top' the water has reached the balcony, 'out' it is over. */
  f.step = (dt, tell = () => { }) => {
    if (!f.on) { if (scales.won && raft.carried === idol && p.x > 50 && p.x < 69.5 && Math.abs(p.z) < 17) begin(tell); else return; }
    f.t += dt; if (f.stair < 1) { const a = f.sunk; f.stair = Math.min(f.stair + dt / STAIR, 1); sink(SINK * ease(f.stair)); pool.y += .14 * (f.sunk - a) / SINK; } // the stones push the water up by a hand's breadth
        const e = Math.max(...beams.eye) / NEED; if (kept && (kept !== pose() || !raft.moored || pool.y > HIGH + .45)) kept = null; f.sees = !!kept || e >= 1 || f.sees && struck(); f.look += Math.sign(+f.sees - f.look) * Math.min(Math.abs(+f.sees - f.look), dt / .8);
    if (f.stair >= 1 && f.outlet < .3) f.hold = true; if (f.hold && (f.pause += dt) > 1.6 && f.look > .5) f.turn = Math.min(f.turn + dt / 2.6, 1); /* he takes his time, so one sees it */ { const u = ease(f.turn); f.dir = unit(BEFORE.map((v, i) => v + (AT[i] - v) * u)); }
    f.charge = f.turn >= 1 && f.look > .9 ? Math.min(f.charge + dt / 1.1, 1) : Math.max(f.charge - dt / .6, 0);
    if (f.stair >= 1) { const open = f.charge >= 1 || f.open && f.charge > .5; f.open = open; f.outlet = open ? Math.min(f.outlet + dt / OPEN, 1) : Math.max(f.outlet - dt / (f.hold ? OPEN : SHUT), 0); }
    // the water
    const side = story.flow.side, line = LOW + (HIGH - LOW) * Math.min(side / .16, 1), most = room(); f.waits = false;
    if (f.stair < 1) f.speed = 0; else if (f.outlet > .15) { f.speed = 0; const d = line - pool.y; pool.y += Math.sign(d) * Math.min(Math.abs(d), dt * (d > 0 ? .0135 : Math.min(.35, .012 + -d * .35) * f.outlet * (f.open ? 1 : .2))); }
    else { f.speed += ((f.sees ? .008 : RATE) /* a breath, while he is still turning his head */ - f.speed) * (1 - Math.exp(-dt / 11)); f.waits = pool.y >= Math.min(most, TOP) - 1e-6 && most < TOP; if (pool.y < Math.min(most, TOP)) pool.y = Math.min(pool.y + f.speed * dt * Math.min(1, .15 + (TOP - pool.y) * .9), most, TOP); if (f.outlet === 0 && f.hold && f.look === 0) tell('flood'); }
    story.mouth += ((f.sees ? 1 : 1.5) - story.mouth) * (1 - Math.exp(-dt / 2)); beams.drowned = pool.y > beams.one.at[1] - .4;
    // the idol is far too heavy to swim with, and where the water has covered it nobody finds it again
    wet = !idol.held && waterAt(idol.b.x[0], idol.b.x[2]) > idol.b.x[1] + .3 ? wet + dt : 0; if (wet > 7) wet = 0, scales.back();
    if (raft.carried === idol && p.swim) { raft.carried = null; pots.free(idol); say('Far too heavy. Nobody can swim with it.'); }
    if (pool.y > TOP - .05 && !f.full) f.full = true, tell('top'); if (f.full && f.gate < 1) f.gate = Math.min(f.gate + dt / 6.5, 1), drop(SLAB * ease(f.gate));
    if (f.gate >= 1 && !f.done && raft.carried === idol && p.y > 11 && p.x < .6) f.done = true, tell('out'); };
  /** As it is once the stair is gone and the god holds the outlet open. */
  f.jump = () => { begin(() => { }); f.stair = 1; sink(SINK); f.hold = f.open = true; f.pause = 9; f.turn = f.look = f.charge = f.outlet = 1; f.dir = AT; };
  return f;
}
