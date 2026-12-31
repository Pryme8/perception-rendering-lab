// Tries the pots in the real temple stones, without a picture: node deep/pots-test.mjs concept/temple [seed]
import fs from 'node:fs'; import { createSolid } from './solid.js'; import { createPots } from './pots.js'; import { waterAt, moves } from './place.js';
const C = process.argv[2], b = fs.readFileSync(C + '/solid.bin'), J = JSON.parse(fs.readFileSync(C + '/layout.json')), K = JSON.parse(fs.readFileSync(C + '/shapes/pots/pots.json'));
const solid = createSolid(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), J.items.filter(q => q.p !== 'jar'), moves), names = Object.keys(K);
const places = J.items.filter(q => q.p === 'jar').map((q, i) => ({ kind: names[i % names.length], x: q.x, y: q.z, z: -q.y, a: q.a }));
let seed = +(process.argv[3] ?? 1); const R = () => (seed = (seed * 16807) % 2147483647) / 2147483647, f = (v, n = 2) => v.toFixed(n), dt = 1 / 60;
let bad = 0; const say = (ok, ...x) => { if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', ...x); };
const world = (some = places, o = {}) => createPots(solid, K, some, { water: waterAt, ...o });
const up = m => Math.acos(Math.min(m[5], 1)) * 180 / Math.PI, run = (W, sec, man) => { for (let i = 0; i < sec * 60; i++) { man?.go?.(dt); W.step(dt, man); } };
/** How far the deepest outline point of a body is inside a fixed stone or ball. */
function sunk(body) {
  let worst = 0; for (const p of body.at) for (const s of solid.near(p[0] - .01, p[1] - .01, p[2] - .01, p[0] + .01, p[1] + .01, p[2] + .01, [])) {
    let d; if (s.ball) d = s.ball[3] - Math.hypot(p[0] - s.ball[0], p[1] - s.ball[1], p[2] - s.ball[2]); else { d = 1e9; for (let q = 0; q < s.n.length; q += 4) d = Math.min(d, s.n[q + 3] - s.n[q] * p[0] - s.n[q + 1] * p[1] - s.n[q + 2] * p[2]); } worst = Math.max(worst, d); } return worst;
}
const bodies = W => W.list.flatMap(p => p.broken ? p.shards.map(s => s.b) : [p.b]), finite = W => bodies(W).every(b => [...b.x, ...b.q, ...b.v, ...b.w].every(Number.isFinite));
console.log(places.length, 'pots;', places.map((p, i) => `${i} ${p.kind} (${f(p.x, 1)}, ${f(p.y, 1)}, ${f(p.z, 1)})`).join('; '));
// 1. left alone: as they stand, and again with every one of them woken
for (const woken of [false, true]) {
  const W = world(), was = W.list.map(p => [...p.m]); if (woken) W.list.forEach(p => p.b.asleep = false); run(W, 20);
  let d = 0, a = 0, broke = 0; W.list.forEach((p, i) => { broke += p.broken; d = Math.max(d, Math.hypot(p.m[12] - was[i][12], p.m[13] - was[i][13], p.m[14] - was[i][14])); a = Math.max(a, Math.acos(Math.min(1, was[i][4] * p.m[4] + was[i][5] * p.m[5] + was[i][6] * p.m[6])) * 180 / Math.PI); });
  say(d < .01 && a < 1 && !broke && W.list.every(p => p.asleep), woken ? 'woken and left 20 s:' : 'left 20 s:', 'moved at most', f(d * 100), 'cm, tipped', f(a), 'deg, broken', broke, ', asleep', W.list.filter(p => p.asleep).length, 'of', W.list.length);
}
// an open piece of floor to try things on: the widest flat room among the pots' places
function open() {
  let best = null; for (const q of places) for (let dx = -4; dx <= 4; dx += .5) for (let dz = -4; dz <= 4; dz += .5) { const x = q.x + dx, z = q.z + dz, y = q.y; if (waterAt(x, z) > -1e9) continue; let r = 3.6; for (let k = 0; k < 16; k++) { const a = k * Math.PI / 8; for (const h of [.25, 1.2]) r = Math.min(r, solid.ray(x, y + h, z, Math.cos(a), 0, Math.sin(a), 3.6)); for (let t = .5; t <= r; t += .5) { const d = solid.ray(x + Math.cos(a) * t, y + .4, z + Math.sin(a) * t, 0, -1, 0, 1); if (Math.abs(d - .4) > .06) r = Math.min(r, t - .25); } } if (!best || r > best.r) best = { x, y, z, r }; if (r >= 3.6) return best; } return best;
}
const O = open(); console.log('trying ground at', f(O.x, 1), f(O.y, 1), f(O.z, 1), 'clear for', f(O.r, 1), 'm');
const one = (kind, x = O.x, y = O.y, z = O.z, o = {}) => world([{ kind, x, y, z, a: R() * 360 }], o);
/** A person who walks a straight line. */
const person = (x, y, z, vx, vz) => ({ x, y, z, vx, vy: 0, vz, go(dt) { this.x += this.vx * dt; this.z += this.vz * dt; } });
for (const [what, speed, far] of [['walking', 2.9, false], ['running', 5, true]]) {
  let broke = 0, moved = 0, later = 0, least = 1e9; const which = [];
  for (let i = 0; i < 30; i++) { const kind = names[i % 4], W = one(kind, O.x, O.y, O.z, { seed: i + 1 }), pot = W.list[0], a = R() * 6.283, side = (R() - .5) * .2, from = Math.min(O.r - .3, 1.6), m = person(O.x - Math.cos(a) * from - Math.sin(a) * side, O.y, O.z - Math.sin(a) * from + Math.cos(a) * side, Math.cos(a) * speed, Math.sin(a) * speed);
    const start = [pot.m[12], pot.m[14]]; let at = null, t = 0; W.on('break', (p, _, s) => { at = t; if (t < from / speed + .12) which.push(`${kind} at ${f(t)} s, strength ${f(s, 1)}, tipped ${f(up(p.m), 0)} deg`); }); for (; t < from / speed + .12; t += dt) { m.go(dt); W.step(dt, m); } const early = pot.broken; m.vx = m.vz = 0; run(W, 2.5);
    broke += early; later += !early && pot.broken; if (!pot.broken) { const d = Math.hypot(pot.m[12] - start[0], pot.m[14] - start[1]); least = Math.min(least, d); moved += d > .05; } else moved++; }
  if (far) say(broke >= 16, 'running into one, 30 tries: broke at once', broke, ', later', later);
  else say(broke === 0 && moved >= 29, 'walking into one, 30 tries: broke at once', broke, ', broke after toppling', later, ', moved', moved, which.length ? `(${which.join('; ')})` : '');
}
// 3. drops, each kind, standing upright, and tipping over from standing
for (const h of [.3, .8, 1.5]) { let n = 0, broke = 0; for (const kind of names) for (let i = 0; i < 5; i++) { const W = one(kind, O.x, O.y, O.z, { seed: i * 7 + 3 }), p = W.list[0].b; p.x[1] += h; p.asleep = false; run(W, 2); n++; broke += W.list[0].broken; }
  say(h < .5 ? broke === 0 : h > 1 ? broke === n : true, `dropped ${h} m: broke ${broke} of ${n}`); }
{ let n = 0, broke = 0, fell = 0; for (const kind of names) for (let i = 0; i < 8; i++) { const W = one(kind, O.x, O.y, O.z, { seed: i * 5 + 1 }), p = W.list[0], a = i * .785, k = K[kind], edge = k.profile[1][0]; p.b.asleep = false;
    // a push just enough to go over the edge of its foot
    const d = k.com[1], I = k.inertia[0][0] + p.b.m * (d * d + edge * edge), w = Math.sqrt(2 * p.b.m * 9.81 * (Math.hypot(d, edge) - d) / I) * 1.45; p.b.w = [Math.sin(a) * w, 0, -Math.cos(a) * w]; p.b.v = [Math.cos(a) * w * d, w * edge, Math.sin(a) * w * d]; run(W, 3); n++; broke += p.broken; fell += p.broken || up(p.m) > 45; }
  say(broke <= n * .2, `pushed over from standing: fell ${fell} of ${n}, broke ${broke}`); }
// 4. squeezed against a wall
{ let n = 0, broke = 0, worst = 0, buried = 0, where = '';
  for (const q of places) for (let k = 0; k < 8; k++) { const a = k * .785, dx = Math.cos(a), dz = Math.sin(a), wall = solid.ray(q.x, q.y + .35, q.z, dx, 0, dz, 4); if (wall > 3.5 || wall < .45) continue;
    const kind = names[n % 4], W = one(kind, q.x + dx * (wall - .45), q.y, q.z + dz * (wall - .45), { seed: n + 1 }), pot = W.list[0], back = Math.min(1.1, solid.ray(q.x, q.y + .9, q.z, -dx, 0, -dz, 4) + wall - .8); const m = person(q.x + dx * (wall - .45 - back), q.y, q.z + dz * (wall - .45 - back), dx * 2.9, dz * 2.9); n++;
    for (let t = 0; t < 2.5; t += dt) { if ((m.x - q.x) * dx + (m.z - q.z) * dz < wall - .3) m.go(dt); else m.vx = m.vz = 0; W.step(dt, m);
      for (const b of bodies(W)) { const d = sunk(b); if (d > worst) worst = d, where = `${b.shard ? 'shard' : kind} at ${b.x.map(v => f(v)).join(', ')}`; if (!b.shard) buried = Math.max(buried, sunk({ at: [b.x] })); } } broke += pot.broken; }
  say(n > 0 && worst <= .02, `pushed into a wall ${n} times: broke ${broke}, deepest in a stone ${f(worst * 100)} cm, middle of a whole pot deepest ${f(buried * 100)} cm (worst: ${where})`); }
// 5. random shoves
{ const W = world(); let lost = 0, nan = 0, worst = 0, fell = 0; const start = W.list.map(p => p.b.x[1]);
  for (let i = 0; i < 200; i++) { const L = bodies(W), t = L[Math.floor(R() * L.length)], a = R() * 6.283, v = 1 + R() * 6; W.hit([t.x[0] + (R() - .5) * .3, t.x[1] + (R() - .5) * .4, t.x[2] + (R() - .5) * .3], [Math.cos(a) * v * t.m, (R() - .3) * v * t.m * .6, Math.sin(a) * v * t.m]); run(W, .3); if (!finite(W)) nan++; }
  run(W, 8); for (const b of bodies(W)) { worst = Math.max(worst, sunk(b)); if (b.x[1] < -12) lost++; }
  // nothing hangs: under some point of each piece that is out of the water there is ground
  for (const b of bodies(W)) if (!b.wet && Math.min(...b.at.map(p => solid.ray(p[0], p[1] + .04, p[2], 0, -1, 0, 3))) > .12) fell++;
  say(!nan && !lost && worst <= .02, `200 shoves: NaN ${nan}, fallen out of the world ${lost}, deepest in a stone ${f(worst * 100)} cm, in the air at the end ${fell}, broken ${W.list.filter(p => p.broken).length} of ${W.list.length}, still awake ${bodies(W).filter(b => !b.asleep).length} of ${bodies(W).length}`); }
// 6. shards come to rest
{ let worst = 0, sum = 0, n = 0; for (const kind of names) for (let i = 0; i < 5; i++) { const W = one(kind, O.x, O.y, O.z, { seed: i * 11 + 2 }), p = W.list[0]; p.b.x[1] += 1.5; p.b.asleep = false; let t = 0, broke = null; W.on('break', () => broke = t); for (; t < 14; t += dt) { W.step(dt); if (broke !== null && p.asleep) break; } if (broke === null) continue; n++; sum += t - broke; worst = Math.max(worst, t - broke); }
  say(n === 20 && worst < 6.5, `shards at rest after ${f(sum / n, 1)} s on average, ${f(worst, 1)} s at worst (${n} breaks)`); }
// 7. water
{ const W = one('olla', 30, -.5, 0); const p = W.list[0], level = waterAt(30, 0); if (level > -1e9) { p.b.x[1] = level + .5; p.b.asleep = false; let splash = 0, high = 0; W.on('splash', () => splash++); for (let t = 0; t < 25; t += dt) { W.step(dt); if (t > 2 && t < 3) high = p.m[13]; } console.log('    water at', f(level), ': splashes', splash, ', whole', !p.broken, ', after 2 to 3 s at', f(high), ', after 25 s at', f(p.m[13]), p.asleep ? 'asleep' : 'awake'); } }
// 8. cost
{ const twelve = [...places]; while (twelve.length < 12) twelve.push({ kind: names[twelve.length % 4], x: O.x + twelve.length, y: O.y, z: O.z, a: 0 }); const W = world(twelve.slice(0, 12)), m = person(200, 0, 200, 0, 0); for (let i = 0; i < 200; i++) W.step(dt, m); let a = performance.now(); for (let i = 0; i < 20000; i++) W.step(dt, m); console.log(`    12 sleeping pots: ${f((performance.now() - a) / 20000 * 1000, 2)} microseconds a step of 1/60 s`);
  let total = 0, n = 0, worst = 0; for (let k = 0; k < 8; k++) { const V = one('olla', O.x, O.y, O.z, { seed: k + 1 }), p = V.list[0]; p.b.x[1] += 1.5; p.b.asleep = false; while (!p.broken) V.step(dt); for (let i = 0; i < 90; i++) { if (p.asleep) break; a = performance.now(); V.step(dt); const t = performance.now() - a; total += t; n++; if (k > 1) worst = Math.max(worst, t); } }
  console.log(`    one broken olla, ${K.olla.shards.length} shards moving: ${f(total / n, 3)} ms a step of 1/60 s on average, ${f(worst, 2)} ms at worst`); }
console.log(bad ? `${bad} problems` : 'all good');
