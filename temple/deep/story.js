// What wakes what. The hall is asleep at first; every step follows from the one before because the parts really drive each other: gates let water through, enough
// water turns the wheel, the wheel turns the gears, the right gear winds the roof open. No graphics: the page shows this, deep/test.mjs plays it.
import { createFlow } from './flow.js?v=c0138689'; import { createWheel } from './grip.js?v=c0138689'; import { createWorks, PEGS } from './works.js?v=c0138689'; import { pool, LOW, HIGH } from './place.js?v=c0138689';
export const REACH = { 'valve-overflow': [17.3, 13.06, -4.35], 'valve-main': [20.5, 13.06, -4.35], ...Object.fromEntries(PEGS.map(p => ['peg-' + p.id, [p.x, p.z, -36.4]])) }; // where hands go, in the scene's axes
export const NEED = .28, ENOUGH = .22; // cubic metres a second: to tear the wheel loose, to keep it going
export function createStory(roots) {
  pool.y = HIGH; // the overflow has fed the pools for ages
  const flow = createFlow(), wheel = createWheel(roots), works = createWorks(), gate = { overflow: 1, main: 0 }, seen = [], heard = {}; let plenty = 0, scarce = 0;
  let raft = null, lay = false; const tell = n => { if (seen.includes(n)) return; seen.push(n); heard[n]?.(); }, s = { flow, wheel, works, gate, seen, tell, set raft(r) { raft = r; }, get raft() { return raft; }, /* true once the way out has begun: from then on flood.js moves the pool and the god */ hall: false, on: (n, f) => { heard[n] = f; }, mouth: 0, /* 5: the idol is free */ get sun() { const t = works.roof; return t * t * (3 - 2 * t); },
    valve(n) { gate[n] = 1 - gate[n]; },
    step(dt, near) { for (const n of ['overflow', 'main']) flow[n] += Math.sign(gate[n] - flow[n]) * Math.min(Math.abs(gate[n] - flow[n]), dt * .42); flow.step(dt);
      if (gate.main && !gate.overflow && flow.overflow < .5 && flow.front > 29) tell('water'); // on its way, and enough of it
      plenty = flow.end > NEED ? plenty + dt : 0; scarce = flow.end < ENOUGH ? scarce + dt : 0; if (!wheel.on && plenty > 1.2) wheel.push(), tell('push'); if (wheel.on && scarce > 2) wheel.push(); wheel.pull = Math.min(flow.end / NEED, 1); wheel.step(dt, near); if (wheel.speed > .3) tell('wheel'); works.step(dt, wheel.speed); if (wheel.dragged) tell('back');
      // the overflow feeds the pools: they rise while it runs and sink to the outlet when it is shut. A pool this wide would need an hour; here it takes a minute
      if (!s.hall) { const goal = LOW + (HIGH - LOW) * Math.min(flow.side / .16, 1); pool.y += Math.sign(goal - pool.y) * Math.min(dt * Math.min(.0135, .0015 + Math.abs(goal - pool.y) * .09), Math.abs(goal - pool.y)); }
      if (raft) { if (!raft.afloat) lay = true; else if (lay && works.roof > 0) tell('float'); if (raft.moored) tell('raft'); if (raft.moored && works.roof >= 1 && pool.y > HIGH - .05) tell('second'); } if (seen.includes('god') && !s.hall) s.mouth = Math.min(s.mouth + dt / 3, 1); if (works.winding) tell('gears'); if (works.roof >= 1) tell('roof'); },
    /** Puts everything as it is after a step, for trying a later one: 0 asleep, 1 the wheel turns, 2 the roof is open, 3 the second mirror lies in the hall, 4 the god is awake, 5 something else holds the stone door open and the idol is free. */
    jump(n) { if (n >= 1) { gate.overflow = 0; gate.main = 1; seen.push('water', 'push', 'wheel'); for (let i = 0; i < 60 * 45; i++) s.step(1 / 60, true); } if (n >= 2) { works.held = 'medium'; works.put('left'); seen.push('gears', 'roof'); for (let i = 0; i < 60 * 30; i++) s.step(1 / 60, true); } if (n >= 3) { works.on.left = null; works.held = null; gate.overflow = 1; for (let i = 0; i < 60 * 90; i++) s.step(1 / 60, false); seen.push('back', 'float', 'raft', 'second'); } if (n >= 4) { seen.push('god'); s.mouth = 1; } if (n >= 5) seen.push('dark', 'idol'); } };
  return s;
}
