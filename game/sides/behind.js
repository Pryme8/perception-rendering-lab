// Looking back (concept/sheets/view-behind.png): the river leaves under a giant arching root.
export function build(k) {
  const { V, R, A, B, at, on, top } = k, TAU = 2 * R;
  // cliffs either side, with their falls
  k.cliff('cliff-slab-0', on(300, 25, -.6), 23, { ry: .4, w: 1.2 }); k.cliff('cliff-blocks-1', on(430, 29, -.6), 21, { ry: -.3, w: 1.1 }); k.cliff('cliff-slab-1', on(560, 39, -.6), 17, { ry: .8, w: 1.1 }); k.cliff('cliff-corner-0', on(120, 27, -.6), 24, { ry: 1 }); k.cliff('cliff-blocks-0', on(990, 30, -.6), 14, { ry: .5 }); k.cliff('cliff-slab-0', on(1250, 27, -.6), 21, { ry: 2.6, w: 1.2 }); k.cliff('cliff-blocks-1', on(1420, 25, -.6), 23, { ry: 1.1 }); k.settle();
  k.fall(255, -40, 430, 19.5, 2); k.cliff('cliff-slab-1', on(262, 23, -.6), 20, { ry: .2 }); k.fall(1235, 60, 420, 21, 1.4);
  // the arching root: strands wound round one arc, thickest at the right foot where the tree stands
  const arc = (t, turn, w) => { const a = turn + t * TAU * 1.15, x = -6.3 + 12.9 * t, y = 6.05 * Math.sin(R * Math.min(Math.max(t * .96 + .02, 0), 1)) ** .72 - .35, q = at(688, 480, 14.2 + Math.cos(a) * w * .8); const r = V(-1, 0, 0); return V(q.x + r.x * (x - Math.sin(a) * w * .35), y + Math.sin(a) * w, q.z); };
  const strand = (turn, w, r0, r1, a = 0, b = 1, n = 18) => k.root(Array.from({ length: n + 1 }, (_, i) => arc(a + (b - a) * i / n, turn, w)), r0, r1);
  const drawn = A['root-arch-0'].getTotalVertices() > 99; let arch = null; if (drawn) { const p = at(688, 480, 14.2); p.y = -.7; p.x -= .2; arch = k.put('root-arch-0', p, 7.6, { w: 1.62, l: 1.15, sink: 0, name: 'arch' }); arch.computeWorldMatrix(true); }
  // a point on the arch: straight above or below the line it follows
  const hold = (t, turn, w) => { const p = arc(t, turn, w); if (!arch) return p; const h = arch.intersects(new B.Ray(V(p.x, 14, at(688, 480, 14.2).z), V(0, -1, 0), 20)); return h.hit ? V(p.x, h.pickedPoint.y - (w > .6 ? 0 : .35), at(688, 480, 14.2).z) : p; };
  if (!drawn) { strand(0, .3, .5, .66); strand(R, .36, .42, .5); strand(R / 2, .62, .2, .26); strand(-R / 2.4, .7, .15, .2, .04, .98); }
  const foot = (t, dx, dz, r) => { const a = arc(t, 0, .2), b = V(a.x - dx, k.bank(a.x - dx, a.z + dz) - .5, a.z + dz); k.root(Array.from({ length: 7 }, (_, i) => { const u = i / 6, q = a.add(b.subtract(a).scale(u)); q.y += Math.sin(u * R) * .55; return q; }), r, r * .45, .5); };
  if (!drawn) { foot(.08, -1.6, 1.4, .26); foot(.12, .6, 1.9, .2); foot(.05, -2.6, -.8, .3); foot(.9, 1.4, 1.5, .26); foot(.84, -.6, 1.7, .2); foot(.95, 2.4, -.5, .3); } k.settle();
  // the old tree and a broken trunk at the right foot
  k.tree(0, 1115, 15, 13.5, .8); k.logModel(at(975, 555, 11.6), at(1130, 300, 13), .5, 1); k.put('dead-branch-0', top(1010, 12), 2.4, { ry: .4, rz: -.3 });
  k.tree(1, 925, 27, 15, 2); k.tree(0, 450, 23, 13, 3.2); k.tree(1, 610, 44, 17, 1); k.tree(0, 900, 47, 19, 4); k.tree(1, 1320, 18, 14, 2.6); k.tree(0, 40, 17, 13, 1.8); k.tree(1, -190, 20, 15, .6); k.tree(0, 1560, 21, 15, 3.6); k.tree(1, 1000, 42, 20, 5);
  // rocks and banks at the water's edge
  for (const [n, px, d, h, ry] of [['fallen-blocks-0', 470, 19, 2.4, 1], ['boulder-0', 905, 18, 2, 2], ['fallen-blocks-1', 935, 22, 3, .5], ['boulder-1', 530, 24, 2.4, 3]]) k.rock(n, on(px, d, -.3), h, { ry, w: 1.4 }); k.settle();
  for (const [v, px, d, ry] of [[2, 560, 11.5, .5], [3, 470, 9, .7], [3, 885, 11, -.5], [2, 985, 8.8, -.7]]) k.put('river-bank-' + v, on(px, d), 1.3, { ry, sink: .25, name: 'shore' });
  k.root([[800, 596], [835, 560], [885, 550], [920, 566], [940, 600]].map(([x, y]) => at(x, y, 8)), .17, .12, .4);
  // mossy logs in both lower corners
  const L = [at(-40, 395, 4.4), at(492, 642, 5.3)], M = [at(1420, 440, 4.3), at(1005, 726, 4.1)]; k.logModel(L[0], L[1], .34, 0); k.logModel(M[0], M[1], .33, 1); k.trunk(1, at(-20, 700, 6.6).add(V(0, -.6, 0)), 7, .3, .15, 1); k.settle();
  for (const [q, t, z, v] of [[L, .4, .85, 0], [L, .64, .75, 1], [L, .5, .45, 1], [M, .36, .6, 1], [M, .5, .9, 0], [M, .68, .45, 1], [M, .76, .4, 0]]) k.cluster(v, k.along(q, t), z, t * 9);
  for (const [t, z, v] of [[.72, .9, 1], [.8, 1.1, 0], [.12, .9, 0]]) { const p = hold(t, R / 2, .75); k.cluster(v, p, z, t * 20); } k.glow(at(940, 330, 12.6), 1.1, 5);
  k.put('stump-3', at(403, 700, 4.6), 1.15, { ry: 2 }).position.y = -.35; const drift = at(520, 480, 5.4); drift.y = -.12; k.put('island-0', drift, .55, { ry: 1, w: 1.5 });
  for (const [px, d, q, v] of [[555, 7.8, .3, 4], [600, 8.6, .22, 3], [500, 7.2, .28, 5], [905, 5.6, .32, 4], [1010, 5.1, .4, 5], [950, 6.2, .22, 3], [290, 4.2, .5, 5], [430, 4.6, .28, 4], [110, 4, .45, 5]]) k.pad(px, d, q, v);
  // plants
  k.reeds(380, 660, 8, 13, 46, 1.2, .25); k.reeds(420, 600, 11, 14, 20, 1.5); k.reeds(800, 1120, 12.5, 7.6, 46, 1.2, .1); k.reeds(860, 1100, 14.5, 10, 24, 1.4); k.reeds(1100, 1330, 6.8, 6, 16, 1.4, .4); k.reeds(150, 380, 6.6, 7.6, 18, 1.4, .3); k.reeds(-300, 100, 7, 7, 20, 1.5, .3);
  for (const [n, px, d, c, len, wid, b, l] of [['broad-leaves-7', 320, 8.4, 9, 2.3, .8, 1.3, .6], ['ferns-2', 200, 8, 9, 2.5, 1, 1.5, .55], ['ferns-2', 60, 7, 8, 2.4, .95, 1.6, .6], ['broad-leaves-7', 1190, 8, 9, 2.4, .85, 1.3, .6], ['ferns-1', 690, 24, 8, 2.4, 1, 1.4, .6], ['broad-leaves-5', 1290, 7, 8, 1.7, 1.1, 1, .8], ['ferns-2', 430, 12.5, 8, 2, .8, 1.5, .6], ['ferns-2', 1450, 8, 9, 2.4, .95, 1.5, .6], ['broad-leaves-7', -150, 8.5, 9, 2.3, .8, 1.3, .6]]) k.plant(n, top(px, d), c, len, wid, b, l);
  for (const [px, d, h, v] of [[400, 13, 2, 0], [330, 12, 2.2, 1], [560, 18, 2, 0], [600, 28, 3, 1], [860, 20, 2.4, 0], [900, 24, 3, 1], [1060, 17, 2.4, 0], [1200, 13, 2.6, 1], [1330, 12, 2.6, 0], [1500, 13, 2.8, 1], [180, 13, 2.8, 0], [0, 12, 2.6, 1], [-200, 13, 2.8, 0], [650, 36, 4, 0], [840, 40, 4, 1]]) k.bush(top(px, d), h, v, px);
  for (const [px, d, h] of [[1250, 3.4, 1.8], [1305, 3.2, 1.9], [48, 3.4, 1.9], [165, 3.3, 1.7]]) k.cattail(px, d, h);
  k.flower(580, 7.4, .45, 0); k.flower(960, 5.4, .5, 1); k.flower(350, 4.4, .5, 0);
  for (const [px, py, l, n, v] of [[330, 90, 5, 3], [400, 210, 4, 3, 'moss'], [560, 230, 4, 2], [1010, 250, 3.5, 3], [1230, 130, 5, 3, 'moss']]) k.drape(px, py, l, n, v);
  // moss and vines from the arch and overhead
  for (const [a, b, sag] of [[.28, .5, .5], [.45, .7, .7], [.6, .84, .6], [.14, .34, .6]]) k.vine(hold(a, 0, .5), hold(b, 0, .5), sag, .035, 7);
  k.vine(at(335, -30, 4.8), at(730, -30, 5), .42, .026, 7); k.vine(at(500, -20, 4.6), at(150, 170, 4.6), .2, .022, 4); k.vine(at(910, -30, 4.6), at(1400, 150, 4.8), .2, .026, 6); k.vine(at(1070, -30, 4.4), at(1420, 350, 4.2), .3, .022, 4);
  // bright mist where the river goes
  k.mist(720, 380, 50, 40, 22, [.45, .85, .92], .55); k.mist(740, 430, 42, 26, 8, [.4, .74, .8], .4); k.mist(330, 440, 20.5, 14, 6, k.blue, .42); k.mist(1210, 390, 22, 12, 7, k.blue, .35); k.mist(700, 420, 27, 12, 5, k.blue, .22);
}
