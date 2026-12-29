// Looking right (concept/sheets/view-right.png): a mossy wall with a waterfall that steps down over boulders into the river.
export function build(k) {
  const { V, R, A, at, on, top } = k;
  // the wall, set into the bank, with a gap for the water
  k.rock('broken-wall-0', on(885, 13.4, -.1), 3.1, { ry: -.12, w: .85 }); k.rock('broken-wall-0', on(1215, 12.6, -.1), 3.4, { ry: .28, w: .95, flip: 1 }); k.rock('waterfall-ledge-0', on(1030, 14.6, -.2), 3.3, { ry: .1, w: 1.1 }); k.rock('fallen-blocks-1', on(1420, 11.5, -.4), 3.6, { ry: 1.2, w: 1.3 }); k.rock('fallen-blocks-0', on(1640, 11, -.4), 3.2, { ry: .4, w: 1.4 });
  // steps of the cascade
  for (const [n, px, d, h, ry, w] of [['boulder-0', 955, 12, 1.5, .4, 1.5], ['boulder-1', 1075, 11.7, 1.6, 2, 1.5], ['boulder-1', 890, 11.2, 1.1, 1, 1.6], ['boulder-0', 985, 10.8, .95, 3, 1.6], ['boulder-0', 770, 10, 1, 1.5, 1.6], ['boulder-1', 930, 9.6, .9, 4, 1.7], ['boulder-1', 700, 9.8, 1.2, 5, 1.4], ['boulder-0', 1070, 9.4, 1.3, .2, 1.5], ['boulder-1', 1190, 8.4, 1.7, .8, 1.4]]) k.rock(n, on(px, d, -.15), h, { ry, w }); k.settle();
  k.fall(1022, 300, 462, 12.5, 1.05); k.fall(948, 470, 508, 11.1, 1.3); k.fall(868, 505, 545, 10, 1.4); k.fall(800, 535, 578, 9.1, 1.6);
  // the dark boulder close by
  const near = at(1300, 480, 5.9); near.y = -.9; k.rock('boulder-1', near, 2.3, { ry: 1.9, w: 1.7, sink: 0 }); const near2 = at(1560, 480, 5.6); near2.y = -.8; k.rock('boulder-1', near2, 2.5, { ry: 4, w: 1.6, sink: 0 }); k.rock('boulder-0', on(1180, 7.2, -.3), 1.2, { ry: 2, w: 1.5 }); k.settle();
  // trees: one on top of the wall, the rest in the mist
  k.tree(0, 850, 16.5, 13.5, 1.2); k.tree(1, 560, 23, 16, .4); k.tree(1, 1250, 23, 16, 2.2); k.tree(0, 1040, 29, 18, 4); k.tree(0, 700, 35, 21, 3); k.tree(0, 1520, 17, 13, .7); k.tree(1, 1780, 21, 16, 1.5); k.tree(0, 1400, 31, 19, 5); k.tree(1, 420, 34, 20, 2); k.tree(0, 1960, 24, 16, 4.4);
  // fallen logs and branches left of the cascade
  k.logModel(at(628, 505, 9.4), at(842, 395, 11.2), .34, 0); k.logModel(at(660, 540, 8.9), at(800, 440, 10.6), .26, 1); k.put('dead-branch-0', top(690, 10.4), 2.6, { ry: .3, rz: .5 }); k.put('dead-branch-1', top(620, 10), 2.2, { ry: 1.2, rz: .7 }); k.put('dead-branch-0', top(880, 11), 2, { ry: 2.4 }); k.put('dead-branch-1', top(770, 11), 2.4, { ry: 4, rz: -.4 });
  k.root([[800, 600], [835, 562], [885, 550], [925, 570], [945, 612]].map(([x, y]) => at(x, y, 7.6)), .19, .12, .3); const L = [at(1105, 455, 8.2), at(890, 618, 6.9)]; k.logModel(L[0], L[1], .27, 1); k.settle();
  k.put('stump-3', at(400, 700, 4.6), 1.1, { ry: 2 }).position.y = -.35; const drift = at(520, 480, 5.6); drift.y = -.12; k.put('island-1', drift, .55, { ry: 1, w: 1.5 });
  for (const [px, d, q, v] of [[560, 7.6, .32, 4], [590, 8, .22, 3], [490, 7.4, .3, 5], [905, 5.4, .32, 4], [1000, 5, .4, 5], [1060, 5.5, .26, 3], [330, 4.4, .5, 5], [430, 4.7, .28, 4], [470, 3.6, .5, 5]]) k.pad(px, d, q, v);
  k.flower(540, 7.3, .45, 1); k.flower(960, 5.2, .5, 0); k.flower(380, 4.5, .5, 1);
  if (A['broken-stairs-0'].getTotalVertices() > 99) k.rock('broken-stairs-0', on(1330, 13, -.2), 4.2, { ry: -.25, w: 1.1 }); // a ruined stair beside the wall
  for (const [px, py, l, n, v] of [[880, 315, 1.8, 4], [1215, 290, 2, 4], [1100, 310, 1.4, 2, 'moss']]) k.drape(px, py, l, n, v);
  // plants
  k.reeds(400, 640, 8.6, 9.2, 40, 1.35, .3); k.reeds(470, 660, 10.4, 10.6, 22, 1.5); k.reeds(300, 430, 8, 8.4, 14, 1.5, .5); k.reeds(960, 1130, 8.6, 8, 12, .8, 0); k.reeds(1340, 1900, 8, 8, 40, 1.4, .3);
  for (const [n, px, d, c, len, wid, b, l] of [['ferns-2', 740, 12.4, 9, 2.4, .95, 1.5, .6], ['ferns-1', 905, 12.2, 9, 1.3, .5, 1.4, .6], ['ferns-2', 1100, 15.5, 8, 2, .8, 1.5, .6], ['broad-leaves-7', 965, 15.2, 9, 2.2, .7, 1.4, .6], ['ferns-1', 1040, 11, 9, 1.2, .5, 1.4, .6], ['broad-leaves-7', 1235, 7.4, 9, 2.3, .8, 1.3, .6], ['broad-leaves-7', 520, 12, 9, 2.2, .75, 1.4, .6], ['broad-leaves-5', 1330, 7.2, 8, 1.8, 1.1, 1, .8], ['ferns-2', 1560, 9.5, 9, 2.4, .95, 1.5, .6], ['broad-leaves-7', 1740, 9.5, 9, 2.2, .75, 1.4, .6]]) k.plant(n, top(px, d), c, len, wid, b, l);
  for (const [px, d, h, v] of [[650, 14, 2.2, 0], [560, 15, 2.6, 1], [450, 14, 2.6, 0], [800, 14.8, 2, 1], [1150, 15.5, 2, 0], [1310, 14.5, 2.4, 1], [1400, 13.5, 2.4, 0], [1550, 14, 2.8, 1], [1700, 13, 2.6, 0], [1850, 13, 2.8, 1], [350, 16, 3, 1], [740, 20, 3, 0], [960, 21, 3, 1]]) k.bush(top(px, d), h, v, px);
  for (const [px, d, h] of [[1255, 3.4, 1.8], [1305, 3.2, 1.85], [1215, 3.6, 1.45]]) k.cattail(px, d, h);
  for (const [v, px, d, q] of [[0, 880, 13.4, 1], [1, 1120, 13.6, .9], [1, 1185, 12.8, .7], [0, 760, 11.4, .8]]) k.cluster(v, top(px, d), q, px); k.glow(at(1130, 240, 12.6), 1.1, 5);
  // vines overhead, mist, and the glow of the temple fires to the left
  k.vine(at(330, -30, 4.8), at(730, -30, 5), .42, .026, 7); k.vine(at(500, -20, 4.6), at(150, 170, 4.6), .2, .022, 4); k.vine(at(910, -30, 4.6), at(1400, 150, 4.8), .2, .026, 6); k.vine(at(1070, -30, 4.4), at(1420, 350, 4.2), .3, .022, 4); k.vine(at(660, 100, 14), at(800, 130, 14), 1.1, .05, 6);
  k.mist(210, 290, 30, 22, 20, k.gold, .3); k.mist(640, 330, 21, 24, 13, [.34, .68, .76], .24); k.mist(1080, 260, 23, 24, 11, [.34, .68, .76], .2); k.mist(1000, 455, 12, 3.4, 1.8, k.blue, .5); k.mist(830, 560, 8.8, 4.4, 1.1, k.blue, .4); k.mist(1650, 350, 17, 22, 10, [.3, .6, .7], .3);
}
