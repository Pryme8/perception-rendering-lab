// What the page and the test both know about the temple: where water stands, and which pieces move.
export const LOW = -1, HIGH = -.5, pool = { y: LOW }; // the pools stand low, or high while the overflow runs into them; story.js moves pool.y
export const POOLS = [[14.4, 69.8, -17.8, 17.8], [42.4, 69.8, -37.8, -18]];      // x0, x1, y0, y1 on the plan
// where the water goes besides when the hall is flooded (flood.js): behind the god's feet, into the wheel works, and at last out through the passage. The last number: only when it stands higher than this
export const FLOOD = [[69.8, 73.3, -10, 10, -.3], [30, 54, 17.8, 38, -.3], [-9, 14.4, -4, 0, 12]];
const at = (L, x, z) => L.findIndex(([a, b, c, d, h = -9]) => pool.y > h && x > a && x < b && -z > c && -z < d);
/** Behind a door whose top is under water the air cannot get out, so the water in those rooms stays lower: in the sunken columns, and in the wheel works. */
export const pocket = { columns: 2.9, works: 4.0 };
export const waterAt = (x, z) => { const i = at(POOLS, x, z); if (i >= 0) return i ? Math.min(pool.y, pocket.columns) : pool.y; const k = at(FLOOD, x, z); return k < 0 ? -Infinity : k === 1 && -z > 18.4 ? Math.min(pool.y, pocket.works) : pool.y; };
/** What stands like any other stone until the way out begins: the stair, and the slab at the entrance. */
export const isStair = q => q.at === 'stair', isSlab = q => q.part === 'end-wall';
export const BASIN = { x: 82, y: .95, z: -6.3, r: .66, lip: [82, 3.04, -6.55] }; // the bowl of water in the sun room, and where the spout over it ends
export const moves = q => q.p === 'sun-door' || q.p === 'scale-beam' || q.part === 'scale-weight' || q.at === 'raft' || q.p === 'root-grip' || q.p === 'mirror' || q.p === 'jar' || /^loose/.test(q.part ?? '');
// The sunbeam: it falls through one of the openings of the roof discs, onto the mirror under them. at: a point on its axis; up: how far above that point the measuring starts.
const n3 = a => { const l = Math.hypot(...a); return a.map(q => q / l); }, dir = n3([0, -1, -.09]), u = n3([-dir[1], dir[0], 0]), v = [dir[1] * u[2] - dir[2] * u[1], dir[2] * u[0] - dir[0] * u[2], dir[0] * u[1] - dir[1] * u[0]];
export const SUN = { dir, u, v, at: [44 + dir[0] / -dir[1] * 29, 0, dir[2] / -dir[1] * 29], up: 34, half: 5.5 };
// The cells the air moves in: about a metre each. Smoke and mist are kept twice as fine.
export const AIR = { lo: [-4, -5, -40], hi: [94, 33, 40], n: [96, 40, 80] };
// What shiny things mirror: one probe a room, or several where a room is big. at: where it looks from; lo, hi: the walls it stands for (x, y up, z).
export const PROBES = [{ at: [8, 14, 0], lo: [-2, 12, -2.4], hi: [17.5, 17, 2.4] }, { at: [24, 15, 0], lo: [16, 11.5, -18], hi: [44, 28, 18] }, { at: [58, 15, 0], lo: [44, 11.5, -18], hi: [74, 28, 18] }, { at: [30, 3.2, 8], lo: [17, -1, -18], hi: [44, 12, 18] }, { at: [46, 3.0, 9], lo: [38, -1, -18], hi: [58, 12, 18] }, { at: [62, 2.6, 0], lo: [54, 0, -18], hi: [74, 12, 18] },
  { at: [82, 2.8, 0], lo: [74.5, 0, -8], hi: [93, 7.5, 8] }, { at: [46, 3.4, -29], lo: [34, 0, -38.5], hi: [56.5, 9, -19] }, { at: [58, 2.2, 29], lo: [41.6, -1, 18], hi: [70.4, 8, 38.5] }];
