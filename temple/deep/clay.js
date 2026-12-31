// Shows the clay pots of pots.js: one model for a whole pot, one for each shard, all with the same paint. Moving pots move their models; a broken one is swapped for its shards.
import { createPots } from './pots.js?v=9c796aa6'; import { waterAt } from './place.js?v=9c796aa6'; import { PAN } from './scales.js?v=9c796aa6';
export async function loadClay(B, lv, load, dull, dir, V = '') {
  const kinds = await fetch(dir + 'pots.json' + V).then(r => r.json()); let paint = null;
  for (const n of Object.keys(kinds)) { const [[whole], shards] = await Promise.all([load(dir + n + '/whole.glb'), load(dir + n + '/shards.glb')]); paint ??= whole.material; dull(paint); for (const m of [whole, ...shards]) if (m.material !== paint) { const old = m.material; m.material = paint; old?.dispose(false, true); }
    lv.kind('pot-' + n, [{ mesh: whole, error: 0 }]); const by = new Map(shards.map(m => [m.name, m])); kinds[n].shards.forEach((s, i) => { const m = by.get(s.name) ?? shards[i]; lv.kind(`pot-${n}-${i}`, [{ mesh: m, error: 0 }]); }); }
  // the jade idol is carried, set down and thrown like a pot, only it does not break
  const J = dir + '../idol-jade/', [idol, L] = await Promise.all([fetch(J + 'idol.json' + V).then(r => r.json()), fetch(J + 'levels.json' + V).then(r => r.json())]), three = await Promise.all(['painted', 'level-1', 'level-2'].map(async (f, i) => { const [m] = await load(J + f + '.glb'); dull(m.material); return { mesh: m, error: i ? L.levels[i].seen ?? L.levels[i].p95 : 0 }; })); lv.kind('pot-idol', three); kinds.idol = idol; kinds.idol.paint = three.map(q => q.mesh.material);
  return kinds;
}
export function createClay(B, lv, kinds, jars, { solid, water, wet }) {
  const names = Object.keys(kinds).filter(n => !kinds[n].solid), pots = createPots(solid, kinds, jars.map((q, i) => ({ kind: q.kind ?? names[i % names.length], x: q.x, y: q.z, z: -q.y, a: q.a })).concat({ kind: 'idol', x: PAN[0], y: PAN[1], z: PAN[2], a: -90 }), { water: waterAt }), M = m => B.Matrix.FromArray(m), shown = new Map(pots.list.map(p => [p, [lv.place('pot-' + p.kind, M(p.m))]]));
  pots.on('break', p => { shown.get(p).forEach(q => q.remove()); shown.set(p, p.shards.map(s => lv.place(`pot-${p.kind}-${s.index}`, M(s.m)))); });
  pots.on('mend', p => { shown.get(p).forEach(q => q.remove()); shown.set(p, [lv.place('pot-' + p.kind, M(p.m))]); });
  pots.on('splash', ([x, y, z], v) => { water?.poke(x, z, .5, -Math.min(v * .35, 1.6)); wet?.splash([x, y, z], .7, .8); });
  return { pots, step(dt, player) { pots.step(dt, player); for (const p of pots.list) { const L = shown.get(p); if (p.broken) p.shards.forEach((s, i) => { if (s.moved) L[i].move(M(s.m)); }); else if (p.moved) L[0].move(M(p.m)); } } };
}
