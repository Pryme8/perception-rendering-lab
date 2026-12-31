// The picture that belongs to flood.js: the stair and the slab sink, the disc rolls in front of the outlet, the god's look moves to the small sun over it as a beam,
// the water spreads into rooms that were dry, and daylight falls into the passage. The beam's numbers go to light.js (rows [22] and [23]); air.js draws it in the mist.
import { pool, FLOOD, pocket, isStair, isSlab } from './place.js?v=9c796aa6'; import { LAMP } from './flood.js?v=9c796aa6'; import { EYES } from './beams.js?v=9c796aa6'; import { mul, placing } from './solid.js?v=9c796aa6';
export const OUTLET_GLOWS = [{ at: [LAMP[0], LAMP[1], LAMP[2] + .55], reach: 7, color: [9, 6.2, 2.0] }, { at: [-1.7, 14.3, 2], reach: 17, color: [30, 34, 32], dull: true /* a whole doorway of light, and it knows no shadows: as one bright point it would glint in every joint */ }];
/** glow: where OUTLET_GLOWS begin in light.glow. */
export function showOutlet({ B, scene, light, placed, solid, items, plants, flood, air, water, glow, dress }) {
  const mat = m => B.Matrix.FromArray(m), group = test => items.filter(test).map(q => ({ m: placing(q), put: placed.get(q) })), stair = group(isStair), slab = group(isSlab), lower = (L, y) => { for (const q of L) { const m = Float64Array.from(q.m); m[13] -= y; q.put.move(mat(m)); } };
  const disc = solid.bodies.find(b => b.item.part === 'outlet-door'), home = placing(disc.item), box = disc.shapes[0], r = (box.hi[1] - box.lo[1]) / 2, y = (box.lo[1] + box.hi[1]) / 2 - home[13], k = Math.hypot(home[4], home[5], home[6]); let was = { stair: 0, slab: 0, out: -1 };
  const roll = open => { const u = open * open * (3 - 2 * open) * 3.7, c = Math.cos(u / r), g = Math.sin(u / r), m = mul(mul([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -y / k, 0, 1], [c, g, 0, 0, -g, c, 0, 0, 0, 0, 1, 0, 0, y / k, 0, 1]), home); m[12] -= u; disc.set(m); placed.get(disc.item).move(mat(m)); };
  // the tunnel behind the disc is dark on all sides
  { const v = new B.VertexData(), P = [], I = [], a = [57.4, -3.6, -30], b = [66.6, 5.6, -18.9], c = (x, y, z) => [x ? b[0] : a[0], y ? b[1] : a[1], z ? b[2] : a[2]]; for (const q of [[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]], [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]]) { const o = P.length / 3; for (const p of q) P.push(...c(...p)); I.push(o, o + 1, o + 2, o, o + 2, o + 3); }
    v.positions = P; v.indices = I; v.normals = P.map((_, i) => i % 3 === 2 ? 1 : 0); const m = new B.Mesh('outlet dark', scene); v.applyToMesh(m); m.isPickable = false; const t = m.material = new B.PBRMaterial('outlet dark', scene); t.albedoColor = new B.Color3(.02, .016, .011); t.metallic = 0; t.roughness = 1; t.backFaceCulling = false; light.lit(t, 'solid'); dress(m); }
  // the heart of the small sun
  const s = new B.PBRMaterial('outlet sun', scene), h = B.MeshBuilder.CreateSphere('outlet sun', { diameter: .5, segments: 20 }, scene); h.position.set(LAMP[0], LAMP[1], LAMP[2] - .12); h.isPickable = false; s.albedoColor = new B.Color3(.045, .032, .016); s.metallic = 0; s.roughness = .12; h.material = s; light.lit(s, 'solid'); dress(h);
  // the day outside, seen through mist
  const day = B.MeshBuilder.CreatePlane('day', { width: 7, height: 10, sideOrientation: 2 }, scene), dm = new B.PBRMaterial('day', scene); day.position.set(-3.9, 15.5, 2); day.rotation.y = Math.PI / 2; day.isPickable = false; dm.albedoColor = new B.Color3(0, 0, 0); dm.metallic = 0; dm.roughness = 1; dm.emissiveColor = new B.Color3(1.5, 1.75, 1.7); day.material = dm; light.lit(dm, 'solid'); day.setEnabled(false); dress(day);
  // water where it was dry
  const pools = FLOOD.map(([a, b, c, d], i) => { const w = B.MeshBuilder.CreateGround('flood ' + i, { width: b - a, height: d - c }, scene); w.position.set((a + b) / 2, -9, -(c + d) / 2); w.material = scene.getMaterialByName('water'); w.alphaIndex = 4; w.isPickable = false; w.setEnabled(false); return w; });
  let on = 0, far = 0, seen = '';
  return { roll, step() { const f = flood;
    if (was.stair !== f.sunk) { if (!was.stair) for (const q of plants) if (q.x > 20 && q.x < 36.5 && q.z > 13.6 && q.z < 18.2 && q.y > -3.6) q.put.move(B.Matrix.Translation(0, -99, 0)); lower(stair, was.stair = f.sunk); } if (was.slab !== f.slab) lower(slab, was.slab = f.slab); if (was.out !== f.outlet) roll(was.out = f.outlet);
    s.emissiveColor.set(2.5 * f.charge, 1.5 * f.charge, .45 * f.charge); light.glow[glow] = f.charge * f.charge; const lit = Math.max(0, Math.min((f.slab - 3.8) / 3.6, 1)); /* its top comes out from behind the ceiling */ light.glow[glow + 1] = lit; if (day.isEnabled() !== f.slab > .05) day.setEnabled(f.slab > .05);
    // the beam leaves the room behind him as it turns to the outlet
    const want = f.hold ? f.look * Math.min(f.turn * 3, 1) : 0; if (want > 0) { const key = f.dir.map(v => v.toFixed(3)).join(); if (key !== seen) seen = key, far = 1.2 + solid.ray(...EYES[0].map((v, i) => v + f.dir[i] * 1.2), ...f.dir, 60); } light.eyes.set([...f.dir, want, far, 0, 0, 0], 20);
    pools.forEach((w, i) => { const [, , , , h] = FLOOD[i], show = pool.y > h; if (w.isEnabled() !== show) w.setEnabled(show); w.position.y = i === 1 ? Math.min(pool.y, pocket.works) : pool.y; });
    if (air) for (let i = 0; i < 2; i++) if (pool.y > [9.8, 9.8][i]) air.spray[i] = 0; } };
}
