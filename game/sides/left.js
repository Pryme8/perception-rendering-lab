// Looking left (concept/sheets/view-left.png): an old tree on a mossy mound, carved stones, a small glowing pool, a cliff in the mist.
export function build(k) {
  const { V, R, A, at, on, top } = k;
  // cliff on the right, with its waterfall
  k.cliff('cliff-slab-1', on(905, 27, -.6), 21, { ry: .5, w: 1.1 }); k.cliff('cliff-blocks-0', on(1010, 30, -.6), 25, { ry: -.4, w: 1.2 }); k.cliff('cliff-corner-0', on(1180, 30, -.6), 24, { ry: .2 }); k.cliff('cliff-slab-0', on(835, 34, -.6), 15, { ry: .9 });
  k.fall(1062, -30, 440, 19.5, 1.9); k.cliff('rock-pillar-1', on(985, 22, -.6), 17, { ry: 1 }); k.cliff('cliff-slab-0', on(1085, 23.5, -.6), 19, { ry: .1 });
  // the mound: rocks under the tree
  k.rock('fallen-blocks-0', on(395, 13.6, -.6), 1.8, { ry: .7, w: 1.5 }); k.rock('boulder-0', on(620, 11.5, -.3), 1.7, { ry: 1.1, w: 1.4 }); k.rock('fallen-blocks-1', on(610, 14, -.4), 2.4, { ry: 2.2, w: 1.5 }); k.rock('boulder-1', on(300, 10.5, -.3), 1.4, { ry: 3 }); k.settle();
  k.tree(0, 455, 14.5, 13.5, .6); k.tree(1, 640, 25, 17, 1.4); k.tree(0, 270, 23, 17, 2.7); k.tree(1, 20, 17, 13, .3); k.tree(0, -230, 22, 16, 1); k.tree(1, -470, 19, 15, 2); k.tree(1, 760, 37, 22, .2); k.tree(0, 540, 36, 21, 4); k.tree(1, 140, 35, 22, 5); k.tree(0, 380, 33, 19, 2);
  // carved stones
  k.put('carved-pillar-0', on(205, 9.4), 2.7, { ry: .25, rz: -.05, w: 1.35, name: 'stone' }); k.put('carved-pillar-1', on(525, 9.8), 2, { ry: -.35, rx: .22, rz: .3, w: 1.35, name: 'stone' }); k.put('idol-1', on(85, 10), 2.9, { ry: .35, rz: .06, name: 'stone' }); k.put('temple-rubble-0', on(330, 11.5), 1.2, { ry: 1 });
  // glowing pool at the foot of the mound
  for (const [v, px, d, q, ry] of [[0, 432, 8.6, 1.5, .4], [1, 405, 8.9, .9, 2], [1, 565, 8.7, 1.1, 3], [0, 585, 9, .8, 1]]) { const p = on(px, d); p.y = Math.max(p.y, -.02); k.cluster(v, p, q, ry); }
  k.glow(at(470, 470, 8.4), 1.3, 4.5);
  for (const [px, d, q, v] of [[405, 7.9, .5, 5], [510, 8, .38, 4], [545, 7.6, .25, 3], [470, 6.2, .34, 5], [370, 5.8, .4, 5], [815, 7.2, .3, 4], [860, 6.6, .26, 3], [330, 6.9, .3, 4], [1090, 4.3, .4, 5]]) k.pad(px, d, q, v);
  // logs and branches in the water
  k.logModel(at(540, 535, 8.4), at(690, 455, 9.3), .36, 0); k.root([[435, 604], [462, 566], [505, 553], [548, 566], [575, 604]].map(([x, y]) => at(x, y, 7.2)), .15, .11, .4); k.put('dead-branch-1', on(350, 9.2), 1.5, { ry: .5 }); k.put('stump-2', at(975, 700, 4.6), 1.1, { ry: 1 }).position.y = -.35;
  const L = [at(-60, 420, 4.5), at(372, 728, 4.3)]; k.logModel(L[0], L[1], .33, 1); k.settle(); for (const [t, q, v] of [[.38, .7, 1], [.52, .85, 0], [.68, .5, 1], [.78, .4, 0]]) k.cluster(v, k.along(L, t), q, t * 9);
  // plants
  k.reeds(700, 880, 9.4, 8.6, 34, 1); k.reeds(720, 960, 11, 9.5, 26, 1.3); k.reeds(300, 420, 9.6, 9.6, 14, .9, 0); k.reeds(-120, 260, 8.6, 9, 26, 1.3); k.reeds(900, 1080, 8.2, 7, 22, 1.4, .5); k.reeds(-480, -120, 8, 8.4, 24, 1.5);
  for (const [n, px, d, c, len, wid, b, l] of [['ferns-2', 650, 11.5, 8, 2, .8, 1.5, .6], ['broad-leaves-7', 765, 11, 9, 2.1, .7, 1.4, .6], ['broad-leaves-7', 95, 8.6, 9, 2.3, .8, 1.3, .6], ['ferns-1', 390, 10.8, 9, 1.3, .55, 1.4, .6], ['ferns-2', 300, 13, 8, 2.2, .9, 1.5, .6], ['broad-leaves-5', 1010, 9, 8, 1.6, 1, 1, .8], ['broad-leaves-7', -260, 9.6, 9, 2.2, .8, 1.3, .6], ['ferns-2', -90, 10.5, 9, 2.4, .95, 1.5, .6]]) k.plant(n, top(px, d), c, len, wid, b, l);
  for (const [px, d, h, v] of [[330, 12, 1.6, 0], [420, 12.2, 1.4, 1], [560, 12.4, 1.5, 0], [700, 13, 1.5, 1], [820, 15, 2.4, 0], [150, 12, 2.4, 1], [30, 13, 2.6, 0], [-160, 13, 2.6, 1], [-330, 13, 2.8, 0], [930, 18, 2.6, 1], [1000, 14, 2.2, 0], [740, 19, 3, 0]]) k.bush(top(px, d), h, v, px);
  for (const [px, d, h] of [[62, 3.3, 1.9], [105, 3.5, 1.75], [140, 3.2, 1.45]]) k.cattail(px, d, h);
  for (const [px, py, l, n, v] of [[960, 120, 5, 3], [1000, 260, 3.5, 3, 'moss'], [905, 200, 4, 3], [1190, 150, 5, 3], [820, 210, 3.5, 2, 'moss']]) k.drape(px, py, l, n, v);
  k.flower(500, 7.4, .5, 0); k.flower(425, 5.5, .5, 1); k.flower(850, 6.9, .4, 0);
  if (A['fallen-pillar-0'].getTotalVertices() > 99) k.put('fallen-pillar-0', on(800, 7.7, .1), .7, { ry: .3, rz: .06, name: 'stone' });
  // vines overhead
  k.vine(at(655, -30, 5), at(1040, -10, 5.2), .5, .026, 7); k.vine(at(300, -40, 4.6), at(-40, 345, 4.4), .25, .024, 5); k.vine(at(560, 90, 13), at(745, 90, 13), .9, .05, 6);
  k.mist(640, 330, 22, 26, 13, [.34, .68, .76], .16); k.mist(860, 450, 21, 13, 5, k.blue, .45); k.mist(300, 300, 21, 22, 12, [.3, .6, .7], .14); k.mist(-200, 380, 18, 22, 10, [.3, .6, .7], .15);
}
