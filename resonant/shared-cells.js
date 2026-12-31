// Shared cells: a voxel grid whose voxels hold up to four flat pieces of surface, eight where it is crowded, rebuilt on the GPU from
// triangles every frame. Light rays, smoke and water all ask the same buffers the same question: what is in the way?
//
//   head[brick * 4]    64 bits: which of the brick's 4x4x4 voxels hold surface; then the number of such voxels before it
//   slots[rank * 4 + k]  64 bits a piece: normal 14, offset 9, two-sided 1, octants 8 | colour 18, cuts 14
//   With the option objects the last bit of blue says instead that a piece belongs to the fixed scene.
//   A voxel with more than four pieces has a second block of four behind the last voxel; slots[MV * 4 ...] says which.
//   Its first block then stays full: a piece that came to nothing keeps its place with an empty octant mask.
//
// The build: large triangles take free slots of a voxel first, small ones join a piece in nearly the same plane or
// take what is left; every piece is then averaged over the triangles that lie closest to it, and cut by its neighbours.

/** Constants and unpacking; g = { dims, min, size } with size the voxel edge lengths. */
export const gridWGSL = g => { const v = a => `vec3f(${a.map(x => x.toFixed(7))})`, B = g.dims.map(d => d >> 2); return /* wgsl */`
const GD = vec3i(${g.dims}); const BD = vec3i(${B}); const GMIN = ${v(g.min)}; const VS = ${v(g.size)}; const IVS = ${v(g.size.map(x => 1 / x))};
const MV = ${g.maxVoxels || 0}u; const OFFR = ${(.9 * Math.max(...g.size)).toFixed(7)}; const CL = ${(Math.hypot(...g.size) / Math.sqrt(3)).toFixed(7)};
fn octUnpack(w: u32) -> vec3f { var o = vec2f(f32(w & 127u), f32((w >> 7u) & 127u)) / 63.0 - 1.0; let z = 1.0 - abs(o.x) - abs(o.y);
  if (z < 0.0) { o = (1.0 - abs(o.yx)) * select(vec2f(-1.0), vec2f(1.0), o >= vec2f(0.0)); } return normalize(vec3f(o, z)); }
fn octPack(n: vec3f) -> u32 { let q = n / (abs(n.x) + abs(n.y) + abs(n.z)); var o = q.xy; if (q.z < 0.0) { o = (1.0 - abs(q.yx)) * select(vec2f(-1.0), vec2f(1.0), q.xy >= vec2f(0.0)); }
  let u = vec2u(round((o * 0.5 + 0.5) * 126.0)); return u.x | (u.y << 7u); }
fn pieceOf(w: u32) -> vec4f { return vec4f(octUnpack(w), (f32((w >> 14u) & 511u) / 255.0 - 1.0) * OFFR); }      // normal, offset from the voxel centre
fn brickOf(c: vec3i) -> u32 { let b = c >> vec3u(2u); return u32((b.z * BD.y + b.y) * BD.x + b.x); }
fn bitOf(c: vec3i) -> u32 { let l = vec3u(c & vec3i(3)); return (l.z << 4u) | (l.y << 2u) | l.x; }
fn centreOf(c: vec3i) -> vec3f { return GMIN + (vec3f(c) + 0.5) * VS; }
fn inGrid(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < GD); }
fn colP(w: u32) -> vec3f { let c = vec3f(vec3u(w, w >> 6u, w >> 12u) & vec3u(63u)) / 63.0; return c * c; }                   // colour of a piece
`; };

/** Rank lookup, piece test and ray walk over head and slots. front: pieces seen from behind are passed over, for things that must be stopped even when a block has rolled over them. */
export const traceWGSL = (head = 'head', slots = 'slots', cubes = false, front = false) => /* wgsl */`
struct Hit { t: f32, slot: i32, front: bool, n: vec3f };
fn rankOf(c: vec3i) -> i32 {                                                 // -1 when the voxel is empty
  let b = brickOf(c) * 4u; let i = bitOf(c); let lo = ${head}[b]; let hi = ${head}[b + 1u];
  if (((select(hi, lo, i < 32u) >> (i & 31u)) & 1u) == 0u) { return -1; }
  let m = (1u << (i & 31u)) - 1u; let r = ${head}[b + 2u] + select(countOneBits(lo) + countOneBits(hi & m), countOneBits(lo & m), i < 32u); return select(-1, i32(r), r < MV); }
/** Where piece k of a voxel lies; 0xffffffff when there is no second block. */
fn slotOf(r: u32, k: u32) -> u32 { if (k < 4u) { return r * 4u + k; } let v = ${slots}[MV * 4u + (r >> 1u)]; let m = select(v.x, v.y, (r & 1u) == 1u); return select(m * 4u + k - 4u, 0xffffffffu, m == 0u); }
fn octTouch(lp: vec3f) -> u32 { let a = lp > vec3f(0.05); let b = lp > vec3f(-0.05);       // octants within a tenth of a half voxel, as a mask
  return (select(0x55u, 0xaau, a.x) | select(0x55u, 0xaau, b.x)) & (select(0x33u, 0xccu, a.y) | select(0x33u, 0xccu, b.y)) & (select(0x0fu, 0xf0u, a.z) | select(0x0fu, 0xf0u, b.z)); }
/** Is point q (relative to the voxel centre, on piece k's plane) really on the piece: octant mask, then corner cuts. */
fn cutAway(r: u32, k: u32, cuts: u32, q: vec3f) -> bool { var ops = cuts;                       // two bits for every other piece in order: 1 keep behind it, 2 keep in front
  while (ops != 0u) { let b = firstTrailingBit(ops) >> 1u; let op = (ops >> (2u * b)) & 3u; ops &= ~(3u << (2u * b)); let c = pieceOf(${slots}[slotOf(r, b + select(0u, 1u, b >= k))].x); if (select(-1.0, 1.0, op == 1u) * (dot(c.xyz, q) - c.w) > 0.02 * CL) { return true; } } return false; }
fn onPiece(r: u32, k: u32, q: vec3f) -> bool { let w = ${slots}[slotOf(r, k)]; return ((w.x >> 24u) & octTouch(q * IVS)) != 0u && !cutAway(r, k, w.y >> 18u, q); }
/** Four pieces against a ray; false when the block has room left, so nothing follows it. */
fn hitBlock(h: ptr<function, Hit>, r: u32, base: u32, k0: u32, o: vec3f, rd: vec3f, tMin: f32) -> bool {
  for (var k = 0u; k < 4u; k++) { let i = base + k; let w = ${slots}[i].x; if (w == 0u) { return false; }${front ? ` if (FIXED && ((${slots}[i].y >> 12u) & 1u) == 0u) { continue; }` : ''} let n = pieceOf(w); let dn = dot(rd, n.xyz); if (${front ? 'dn > -1e-4 && (CULL || dn < 1e-4)' : 'abs(dn) < 1e-4'}) { continue; }
    let t = (n.w - dot(o, n.xyz)) / dn; if (t <= tMin || t >= (*h).t) { continue; } let q = o + rd * t; if (any(abs(q) > 0.5 * VS + 0.06 * CL) || ((w >> 24u) & octTouch(q * IVS)) == 0u) { continue; }
    let cuts = ${slots}[i].y >> 18u; if (cuts != 0u && cutAway(r, k0 + k, cuts, q)) { continue; } *h = Hit(t, i32(i), dn < 0.0, n.xyz); }
  return true; }
fn hitVoxel(c: vec3i, rank: i32, ro: vec3f, rd: vec3f, tMin: f32, tMax: f32) -> Hit {
  var h = Hit(tMax, -1, true, vec3f(0.0)); let cc = centreOf(c); let r = u32(rank);
${cubes ? `  let inv = 1.0 / rd; let a = (cc - 0.5 * VS - ro) * inv; let b = (cc + 0.5 * VS - ro) * inv; let lo = min(a, b); let t = max(lo.x, max(lo.y, lo.z));   // comparison only: the voxel as a solid cube
  if (t > tMin && t < tMax) { let ax = select(select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), lo.y >= lo.z), vec3f(1.0, 0.0, 0.0), lo.x >= lo.y && lo.x >= lo.z); h = Hit(t, i32(r * 4u), true, -ax * sign(rd));
    var bd = -2.0; for (var k = 0u; k < 8u; k++) { let i = slotOf(r, k); if (i == 0xffffffffu) { break; } let w = ${slots}[i]; if (w.x == 0u) { break; } if ((w.x >> 24u) == 0u) { continue; } let d = dot(octUnpack(w.x), h.n); if (d > bd) { bd = d; h.slot = i32(i); } } }`
  : `  if (hitBlock(&h, r, r * 4u, 0u, ro - cc, rd, tMin)) { let m = slotOf(r, 4u); if (m != 0xffffffffu) { hitBlock(&h, r, m, 4u, ro - cc, rd, tMin); } }`}
  return h; }
/** First piece along a ray, seen from either side; slot is -1 when nothing is in the way before tMax. */
fn trace(ro: vec3f, rd0: vec3f, tMin: f32, tMax: f32) -> Hit {
  let rd = select(rd0, select(vec3f(-1e-6), vec3f(1e-6), rd0 >= vec3f(0.0)), abs(rd0) < vec3f(1e-6)); let inv = 1.0 / rd; let up = rd > vec3f(0.0);
  let g0 = (GMIN - ro) * inv; let g1 = (GMIN + vec3f(GD) * VS - ro) * inv; let lo = min(g0, g1); let hi = max(g0, g1);
  var t = max(max(lo.x, lo.y), max(lo.z, 0.0)); let end = min(min(hi.x, hi.y), min(hi.z, tMax)); let nudge = 2e-3 * CL;
  for (var i = 0; i < 400 && t < end; i++) {
    let c = vec3i(floor((ro + rd * (t + nudge) - GMIN) * IVS)); if (!inGrid(c)) { break; } let b = brickOf(c) * 4u;
    if ((${head}[b] | ${head}[b + 1u]) == 0u) { let e = (GMIN + vec3f((c >> vec3u(2u)) * 4 + select(vec3i(0), vec3i(4), up)) * VS - ro) * inv; t = max(min(e.x, min(e.y, e.z)), t + nudge); continue; }
    let r = rankOf(c); let e3 = (GMIN + vec3f(c + select(vec3i(0), vec3i(1), up)) * VS - ro) * inv; let e = min(e3.x, min(e3.y, e3.z));
    if (r >= 0) { let h = hitVoxel(c, r, ro, rd, tMin, tMax); if (h.slot >= 0 && h.t <= e + 0.08 * CL) { return h; } }
    t = max(e, t + nudge);
  }
  return Hit(tMax, -1, true, vec3f(0.0)); }
fn blocked(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32) -> bool { return trace(ro, rd, tMin, tMax).slot >= 0; }
`;

const BUILD = (g, j) => gridWGSL(g) + `const JOIN_BIG = ${j[0]}; const JOIN_SMALL = ${j[1]}; const NEAR_BIG = ${j[2]}; const NEAR_SMALL = ${j[3]}; const OCT = ${j[4]};\n` + /* wgsl */`
struct Tri { a: vec4f, b: vec4f, c: vec4f };                                 // world positions; a.w colour 8:8:8 and object number 8 as bits (pieces of different objects never merge, so a slot between two blocks stays a slot), b.w two-sided when above 0.5
@group(0) @binding(0) var<storage, read> tris: array<Tri>;
@group(0) @binding(1) var<storage, read_write> head: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> slots: array<atomic<u32>>;    // two words a piece
@group(0) @binding(3) var<storage, read_write> tally: array<atomic<u32>>;    // occupied voxels, triangles that found no free slot, pieces, work items, group counts, extra blocks
@group(0) @binding(4) var<uniform> info: vec4u;                              // triangles, voxels and work items the buffers can hold
@group(0) @binding(5) var<storage, read_write> work: array<vec2u>;           // triangle, tile of TILE by TILE columns across its facing axis
@group(0) @binding(6) var<storage, read_write> sums: array<atomic<i32>>;     // nine numbers a piece: area, normal, offset, colour (all times area), octants
var<private> P: array<vec3f, 3>; var<private> N: vec3f;
fn axisOut(ax: vec3f, h: vec3f) -> bool { let a = dot(P[0], ax); let b = dot(P[1], ax); let c = dot(P[2], ax); let r = dot(h, abs(ax)); return max(-max(a, max(b, c)), min(a, min(b, c))) > r; }
/** Triangle P (already relative to the box centre) against a box: separating axes. */
fn touches(h: vec3f) -> bool {
  if (abs(dot(N, P[0])) > dot(h, abs(N))) { return false; } if (any(min(P[0], min(P[1], P[2])) > h) || any(max(P[0], max(P[1], P[2])) < -h)) { return false; }
  for (var i = 0u; i < 3u; i++) { let e = P[(i + 1u) % 3u] - P[i]; if (axisOut(vec3f(0.0, -e.z, e.y), h) || axisOut(vec3f(e.z, 0.0, -e.x), h) || axisOut(vec3f(-e.y, e.x, 0.0), h)) { return false; } }
  return true; }
fn rank(c: vec3i) -> u32 { let b = brickOf(c) * 4u; let i = bitOf(c); let lo = atomicLoad(&head[b]); let m = (1u << (i & 31u)) - 1u;
  return atomicLoad(&head[b + 2u]) + select(countOneBits(lo) + countOneBits(atomicLoad(&head[b + 1u]) & m), countOneBits(lo & m), i < 32u); }
/** Does a triangle with normal N, whose part in this voxel is centred on m, belong to piece w: nearly the same tilt, and close to its plane where the triangle is. */
fn same(n: vec3f, m: vec3f, w: u32, big: bool) -> bool { let p = pieceOf(w); return dot(n, p.xyz) > select(JOIN_SMALL, JOIN_BIG, big) && abs(dot(p.xyz, m) - p.w) < select(NEAR_SMALL, NEAR_BIG, big) * CL; }
fn slotAt(r: u32, k: u32) -> u32 { if (k < 4u) { return r * 4u + k; } let m = atomicLoad(&slots[MV * 8u + r]); return select(m * 4u + k - 4u, 0xffffffffu, m == 0u || m >= info.y); }
fn mark(c: vec3i) { let i = bitOf(c); atomicOr(&head[brickOf(c) * 4u + (i >> 5u)], 1u << (i & 31u)); }
fn insert(c: vec3i, T: array<vec3f, 3>, ob: u32, two: bool, big: bool) {      // until the averages are in, the octant bits hold the object number
  let r = rank(c); if (r >= info.y) { return; } var m = vec3f(0.0); var known = false;
  let off = u32(round((clamp(dot(N, T[0] - centreOf(c)) / OFFR, -1.0, 1.0) * 0.5 + 0.5) * 510.0)); let w = octPack(N) | (off << 14u) | select(0u, 1u << 23u, two) | (ob << 24u);
  for (var k = 0u; k < 8u; k++) {
    if (k == 4u && atomicLoad(&slots[MV * 8u + r]) == 0u) { let m = atomicLoad(&tally[0]) + atomicAdd(&tally[7], 1u); if (m >= info.y) { break; } for (var q = 0; q < 8; q++) { let x = atomicCompareExchangeWeak(&slots[MV * 8u + r], 0u, m); if (x.exchanged || x.old_value != 0u) { break; } } }   // full: take a second block
    let at = slotAt(r, k); if (at == 0xffffffffu) { break; } let s = at * 2u;
    for (var q = 0; q < 8; q++) { let x = atomicCompareExchangeWeak(&slots[s], 0u, w); if (x.exchanged) { return; } if (x.old_value != 0u) { break; } }
    let have = atomicLoad(&slots[s]); if ((have >> 24u) != ob) { continue; } if (!known) { let cn = cutToVoxel(centreOf(c), T); if (cn == 0u) { return; } m = middle(cn).xyz; known = true; }
    if (same(N, m, have, big) || (two && same(-N, m, have, big))) { return; } }
  atomicAdd(&tally[1], 1u);
}
fn clip(src: ptr<function, array<vec3f, 10>>, n: u32, ax: u32, lim: f32, sg: f32) -> u32 { var out: array<vec3f, 10>; var m = 0u;
  for (var i = 0u; i < n; i++) { let a = (*src)[i]; let b = (*src)[(i + 1u) % n]; let da = lim - sg * a[ax]; let db = lim - sg * b[ax];
    if (da >= 0.0 && m < 10u) { out[m] = a; m++; } if ((da >= 0.0) != (db >= 0.0) && m < 10u) { out[m] = a + (b - a) * (da / (da - db)); m++; } }
  *src = out; return m; }
var<private> V: array<vec3f, 10>;
fn cutToVoxel(cc: vec3f, T: array<vec3f, 3>) -> u32 { var v: array<vec3f, 10>; for (var i = 0u; i < 3u; i++) { v[i] = T[i] - cc; } var n = 3u;
  for (var a = 0u; a < 3u; a++) { n = clip(&v, n, a, 0.5 * VS[a], 1.0); if (n < 3u) { return 0u; } n = clip(&v, n, a, 0.5 * VS[a], -1.0); if (n < 3u) { return 0u; } } V = v; return n; }
/** The piece of the same object that describes a bit of triangle best, 9 when it has none: distance (in voxels) and turned normal. */
fn closest(r: u32, q: vec3f, ob: u32, two: bool, late: bool) -> u32 { var k = 9u; var b = 1e9;
  for (var j = 0u; j < 8u; j++) { let at = slotAt(r, j); if (at == 0xffffffffu) { break; } let w = atomicLoad(&slots[at * 2u]); if (w == 0u) { break; } if ((w >> 24u) == 0u) { continue; } var o = w >> 24u; if (late) { o = atomicLoad(&slots[at * 2u + 1u]) >> 18u; } if (o != ob) { continue; } let p = pieceOf(w); var dn = dot(p.xyz, N); if (two) { dn = abs(dn); } let h = (dot(p.xyz, q) - p.w) / CL; let e = 4.0 * h * h + 0.5 * (1.0 - dn); if (e < b) { b = e; k = j; } }
  return k; }
fn middle(n: u32) -> vec4f { var a = 0.0; var m = vec3f(0.0); for (var i = 1u; i + 1u < n; i++) { let t = 0.5 * length(cross(V[i] - V[0], V[i + 1u] - V[0])); a += t; m += t * (V[0] + V[i] + V[i + 1u]) / 3.0; } return vec4f(m / max(a, 1e-20), a); }
/** Add this bit of triangle to the averages of its piece. */
fn fit(c: vec3i, T: array<vec3f, 3>, col: u32, ob: u32, two: bool) {
  let r = rank(c); if (r >= info.y) { return; } let cc = centreOf(c); let n = cutToVoxel(cc, T); if (n == 0u) { return; } let m = middle(n); let k = closest(r, m.xyz, ob, two, false); if (k > 7u) { return; } let me = slotAt(r, k);
  var mask = 0u; for (var o = 0u; o < 8u; o++) { let oc = cc + (vec3f(f32(o & 1u), f32((o >> 1u) & 1u), f32(o >> 2u)) - 0.5) * 0.5 * VS; for (var i = 0u; i < 3u; i++) { P[i] = T[i] - oc; } if (touches(OCT * VS)) { mask |= 1u << o; } }
  let s = me * 9u; let a = m.w / (CL * CL) * 262144.0; let sg = select(1.0, -1.0, two && dot(pieceOf(atomicLoad(&slots[me * 2u])).xyz, N) < 0.0);
  let rgb = vec3f(vec3u(col, col >> 8u, col >> 16u) & vec3u(255u)) / 255.0; let v = array(1.0, sg * N.x, sg * N.y, sg * N.z, sg * dot(N, m.xyz) / CL, rgb.x * rgb.x, rgb.y * rgb.y, rgb.z * rgb.z);
  for (var i = 0u; i < 8u; i++) { atomicAdd(&sums[s + i], i32(round(a * v[i]))); } atomicOr(&sums[s + 8u], i32(mask)); }
/** How much of this bit of triangle lies on each side of the other pieces (sums is used again: its area, then the part in front of each neighbour). */
fn reach(c: vec3i, T: array<vec3f, 3>, ob: u32, two: bool) {
  let r = rank(c); if (r >= info.y || atomicLoad(&slots[r * 8u + 2u]) == 0u) { return; } let n = cutToVoxel(centreOf(c), T); if (n == 0u) { return; } let m = middle(n); let k = closest(r, m.xyz, ob, two, true); if (k > 7u) { return; }
  let me = slotAt(r, k); let pk = pieceOf(atomicLoad(&slots[me * 2u])); let s = me * 9u; let u = 262144.0 / (CL * CL); atomicAdd(&sums[s + 8u], i32(round(m.w * u)));
  for (var j = 0u; j < 8u; j++) { if (j == k) { continue; } let at = slotAt(r, j); if (at == 0xffffffffu) { break; } let w = atomicLoad(&slots[at * 2u]); if (w == 0u) { break; } let p = pieceOf(w); if ((w >> 24u) == 0u || atomicLoad(&slots[at * 2u + 1u]) >> 18u != ob || abs(dot(p.xyz, pk.xyz)) > 0.94) { continue; }
    var front = 0.0; for (var i = 1u; i + 1u < n; i++) { front += above(p, V[0], V[i], V[i + 1u]); }
    atomicAdd(&sums[s + j], i32(round(front * u))); } }
/** Area of a triangle on the front side of a plane. */
fn above(p: vec4f, a: vec3f, b: vec3f, c: vec3f) -> f32 { let area = 0.5 * length(cross(b - a, c - a)); let d = vec3f(dot(p.xyz, a), dot(p.xyz, b), dot(p.xyz, c)) - p.w; let up = d > vec3f(0.0); let n = countOneBits(select(0u, 1u, up.x) | select(0u, 2u, up.y) | select(0u, 4u, up.z));
  if (n == 0u) { return 0.0; } if (n == 3u) { return area; } var i = 0u; for (var q = 0u; q < 3u; q++) { if (up[q] == (n == 1u)) { i = q; } } let x = d[i]; let f = x / (x - d[(i + 1u) % 3u]) * x / (x - d[(i + 2u) % 3u]); return area * select(1.0 - f, f, n == 1u); }
const TILE = ${j[5]};
struct Face { k: u32, u: u32, v: u32, lo: vec2i, hi: vec2i };                // facing axis and the columns the triangle covers
fn faceOf(T: array<vec3f, 3>) -> Face { let a = abs(N) / VS; var f: Face; f.k = select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z); f.u = (f.k + 1u) % 3u; f.v = (f.k + 2u) % 3u;
  let lo = max(vec3i(floor((min(T[0], min(T[1], T[2])) - GMIN) * IVS)), vec3i(0)); let hi = min(vec3i(floor((max(T[0], max(T[1], T[2])) - GMIN) * IVS)), GD - 1); f.lo = vec2i(lo[f.u], lo[f.v]); f.hi = vec2i(hi[f.u], hi[f.v]); return f; }
fn load(t: u32) -> array<vec3f, 3> { let q = tris[t]; let T = array(q.a.xyz, q.b.xyz, q.c.xyz); let x = cross(T[1] - T[0], T[2] - T[0]); let l = length(x); N = select(vec3f(0.0), x / max(l, 1e-20), l > 1e-12); return T; }
@compute @workgroup_size(64) fn csSplit(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) { let t = id.x + id.y * nw.x * 64u; if (t >= info.x) { return; } let T = load(t); if (all(N == vec3f(0.0))) { return; }
  let f = faceOf(T); let n = (f.hi - f.lo) / TILE + 1; if (any(f.hi < f.lo)) { return; } let m = u32(n.x * n.y); let at = atomicAdd(&tally[3], m); for (var i = 0u; i < m && at + i < info.z; i++) { work[at + i] = vec2u(t, i); } }
@compute @workgroup_size(1) fn csSize() { let n = min(atomicLoad(&tally[3]), info.z); atomicStore(&tally[4], (n + 63u) / 64u); atomicStore(&tally[5], 1u); atomicStore(&tally[6], 1u); }
fn walk(at: u32, job: u32) {
  if (at >= min(atomicLoad(&tally[3]), info.z)) { return; } let it = work[at]; let T = load(it.x); let q = tris[it.x]; let f = faceOf(T); let nx = (f.hi.x - f.lo.x) / TILE + 1; let lo = f.lo + vec2i(i32(it.y) % nx, i32(it.y) / nx) * TILE; let hi = min(lo + TILE - 1, f.hi);
  let area = 0.5 * length(cross(T[1] - T[0], T[2] - T[0])); let big = area > 0.3 * CL * CL; let first = (bitcast<u32>(q.a.w) >> 24u) < 2u; if ((job == 1u && !(big && first)) || (job == 2u && (big || !first)) || (job == 5u && first)) { return; }      // object 0 or 1 is the fixed scene: it takes its places before anything that moves
  let col = bitcast<u32>(q.a.w) & 0xffffffu; let ob = max(bitcast<u32>(q.a.w) >> 24u, 1u); let two = q.b.w > 0.5; let nk = N[f.k]; let sl = 0.5 * (abs(N[f.u]) * VS[f.u] + abs(N[f.v]) * VS[f.v]) / abs(nk);
  for (var b = lo.y; b <= hi.y; b++) { for (var a = lo.x; a <= hi.x; a++) {
    var p = GMIN; p[f.u] += (f32(a) + 0.5) * VS[f.u]; p[f.v] += (f32(b) + 0.5) * VS[f.v]; p[f.k] = 0.0; let z = (dot(N, T[0]) - dot(N, p)) / nk - GMIN[f.k];
    let k0 = max(i32(floor((z - sl) * IVS[f.k])), 0); let k1 = min(i32(floor((z + sl) * IVS[f.k])), GD[f.k] - 1);
    for (var k = k0; k <= k1; k++) { var c: vec3i; c[f.u] = a; c[f.v] = b; c[f.k] = k; let cc = centreOf(c); for (var i = 0u; i < 3u; i++) { P[i] = T[i] - cc; } if (!touches(0.5005 * VS)) { continue; }
      switch (job) { case 0u: { mark(c); } case 1u, 2u, 5u: { insert(c, T, ob, two, big); } case 3u: { fit(c, T, col, ob, two); } default: { reach(c, T, ob, two); } } } } } }
@compute @workgroup_size(64) fn csResolve(@builtin(global_invocation_id) id: vec3u) { let r = id.x; let nv = atomicLoad(&tally[0]); if (r >= min(nv + atomicLoad(&tally[7]), info.y)) { return; } var at = 0u; let full = r < nv && atomicLoad(&slots[MV * 8u + r]) != 0u;      // averages back into 64 bits; empty pieces dropped, or left as marks when a second block follows
  for (var k = 0u; k < 4u; k++) { let w = atomicLoad(&slots[(r * 4u + k) * 2u]); if (w == 0u) { break; } let s = (r * 4u + k) * 9u; atomicStore(&slots[(r * 4u + k) * 2u], 0u); let mask = u32(atomicLoad(&sums[s + 8u])); let a = f32(atomicLoad(&sums[s])); if (mask == 0u || a < 1.0) { continue; }
    var v: array<f32, 8>; for (var i = 1u; i < 8u; i++) { v[i] = f32(atomicLoad(&sums[s + i])) / a; } let n0 = vec3f(v[1], v[2], v[3]); let l = length(n0); if (l < 0.05) { continue; } let n = n0 / l; let q = octPack(n);
    let off = u32(round((clamp(v[4] * CL / l / OFFR, -1.0, 1.0) * 0.5 + 0.5) * 510.0)); let c = vec3u(round(sqrt(clamp(vec3f(v[5], v[6], v[7]), vec3f(0.0), vec3f(1.0))) * 63.0));
    atomicStore(&slots[(r * 4u + at) * 2u], q | (off << 14u) | (w & (1u << 23u)) | (mask << 24u)); atomicStore(&slots[(r * 4u + at) * 2u + 1u], c.x | (c.y << 6u) | (${j[6] ? 'select(c.z & 62u, c.z | 1u, (w >> 24u) == 1u)' : 'c.z'} << 12u) | ((w >> 24u) << 18u)); at++; }
  if (full) { for (var k = at; k < 4u; k++) { atomicStore(&slots[(r * 4u + k) * 2u], 255u << 14u); } }
  for (var i = 0u; i < 36u; i++) { atomicStore(&sums[r * 36u + i], 0); } atomicAdd(&tally[2], at); }
@compute @workgroup_size(64) fn csBig(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 1u); }
@compute @workgroup_size(64) fn csSmall(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 2u); }
@compute @workgroup_size(64) fn csMoving(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 5u); }
@compute @workgroup_size(64) fn csFit(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 3u); }
@compute @workgroup_size(64) fn csMark(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 0u); }
@compute @workgroup_size(64) fn csReach(@builtin(global_invocation_id) id: vec3u) { walk(id.x, 4u); }
// running count of occupied voxels: inside groups of 64 bricks, then over the groups, then added back
const NB = ${g.dims.reduce((a, d) => a * d) / 64}u; const NG = ${Math.ceil(g.dims.reduce((a, d) => a * d) / 4096)}u;
var<workgroup> cnt: array<u32, 64>;
fn pop(b: u32) -> u32 { if (b >= NB) { return 0u; } return countOneBits(atomicLoad(&head[b * 4u])) + countOneBits(atomicLoad(&head[b * 4u + 1u])); }
@compute @workgroup_size(64) fn csScan1(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) { let b = w.x * 64u + l; cnt[l] = pop(b); workgroupBarrier();
  for (var s = 1u; s < 64u; s <<= 1u) { if ((l & s) != 0u) { cnt[l] += cnt[(l & ~(2u * s - 1u)) | (s - 1u)]; } workgroupBarrier(); }
  if (b < NB) { atomicStore(&head[b * 4u + 2u], cnt[l] - pop(b)); } if (l == 63u) { atomicStore(&tally[8u + w.x], cnt[63]); } }
@compute @workgroup_size(1) fn csScan2() { var s = 0u; for (var i = 0u; i < NG; i++) { let c = atomicLoad(&tally[8u + i]); atomicStore(&tally[8u + i], s); s += c; } atomicStore(&tally[0], s); }
@compute @workgroup_size(1) fn csTotal() { let k = min(atomicLoad(&tally[0]) + atomicLoad(&tally[7]), info.y); atomicStore(&tally[4], (k + 63u) / 64u); atomicStore(&tally[5], 1u); atomicStore(&tally[6], 1u); }
@compute @workgroup_size(64) fn csScan3(@builtin(global_invocation_id) id: vec3u) { if (id.x < NB) { atomicAdd(&head[id.x * 4u + 2u], atomicLoad(&tally[8u + id.x / 64u])); } }
// a piece that lies at least 92% on one side of its neighbour is cut there; only pieces of one object cut each other, or a block lying on the floor would trim slivers off it
@compute @workgroup_size(64) fn csCuts(@builtin(global_invocation_id) id: vec3u) { let r = id.x; if (r >= min(atomicLoad(&tally[0]), info.y)) { return; }
  var ids: array<u32, 8>; for (var k = 0u; k < 8u; k++) { let at = slotAt(r, k); if (at == 0xffffffffu) { break; } ids[k] = atomicLoad(&slots[at * 2u + 1u]) >> 18u; }
  for (var k = 0u; k < 8u; k++) { let me = slotAt(r, k); if (me == 0xffffffffu) { break; } let wk = atomicLoad(&slots[me * 2u]); if (wk == 0u) { break; } let nk = octUnpack(wk); let s = me * 9u; let a = f32(atomicLoad(&sums[s + 8u])); if ((wk >> 24u) == 0u || a < 1.0) { atomicAnd(&slots[me * 2u + 1u], 0x3ffffu); continue; }
    var ops = 0u; var sh = 0u; for (var j = 0u; j < 8u; j++) { if (j == k) { continue; } let at = slotAt(r, j); if (at == 0xffffffffu) { break; } let w = atomicLoad(&slots[at * 2u]); if (w == 0u) { break; }
      if ((w >> 24u) != 0u && ids[j] == ids[k] && abs(dot(octUnpack(w), nk)) <= 0.94) { let f = f32(atomicLoad(&sums[s + j])) / a; if (f <= 0.08) { ops |= 1u << sh; } else if (f >= 0.92) { ops |= 2u << sh; } } sh += 2u; }
    atomicAnd(&slots[me * 2u + 1u], 0x3ffffu); atomicOr(&slots[me * 2u + 1u], ops << 18u); } }
`;

export class SharedCells {
  /** grid: { dims, min, size }; maxVoxels: occupied voxels and second blocks the buffers can hold; maxTris: triangles a frame; maxWork: jobs a frame (a triangle makes more of them on a finer grid). status() tells whether anything ran over. */
  static async create(device, { grid, maxVoxels = 98304, maxTris = 16384, maxWork = maxTris * 2 + 65536, join = [.9, .7, .25, .4, .2475], tile = 4, objects = false }) {
    maxVoxels += maxVoxels & 1; grid = { ...grid, maxVoxels }; const s = new SharedCells(), S = GPUBufferUsage, mk = (size, usage = S.STORAGE | S.COPY_SRC | S.COPY_DST) => device.createBuffer({ size, usage }), nB = grid.dims.reduce((a, d) => a * d) / 64;
    Object.assign(s, { device, grid, maxVoxels, maxTris, nBricks: nB, nTris: 0, tris: mk(maxTris * 48), head: mk(nB * 16), slots: mk(maxVoxels * 36), tally: mk((8 + Math.ceil(nB / 64)) * 4, S.STORAGE | S.COPY_SRC | S.COPY_DST | S.INDIRECT), info: mk(16, S.UNIFORM | S.COPY_DST), maxWork, work: mk(maxWork * 8), sums: mk(maxVoxels * 144) });
    const module = device.createShaderModule({ code: BUILD(grid, [...[...join, ...[.9, .7, .25, .4, .2475].slice(join.length)].map(x => x.toFixed(4)), tile, objects]) }), msg = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error'); if (msg.length) throw new Error('shared-cells build: ' + msg.map(m => m.lineNum + ': ' + m.message).join('; '));
    const layout = device.createBindGroupLayout({ entries: ['read-only-storage', 'storage', 'storage', 'storage', 'uniform', 'storage', 'storage'].map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) }), pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    s.p = {}; await Promise.all(['csSplit', 'csSize', 'csMark', 'csScan1', 'csScan2', 'csScan3', 'csBig', 'csSmall', 'csMoving', 'csTotal', 'csFit', 'csResolve', 'csReach', 'csCuts'].map(async e => { s.p[e] = await device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: e } }); }));
    // the last pass takes its size from the tally, so it runs with a copy of those three numbers
    s.args = mk(32, S.INDIRECT | S.COPY_DST); s.bg = device.createBindGroup({ layout, entries: [s.tris, s.head, s.slots, s.tally, s.info, s.work, s.sums].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    return s;
  }
  /** How full the buffers are, read back from the last build: anything that did not fit is a hole in a wall, so callers should look now and then. */
  async status() { if (this.reading) return this.last; this.reading = true; const n = 32, b = this.device.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), e = this.device.createCommandEncoder(); e.copyBufferToBuffer(this.tally, 0, b, 0, n); this.device.queue.submit([e.finish()]); await b.mapAsync(GPUMapMode.READ); const t = new Uint32Array(b.getMappedRange().slice(0)); b.destroy(); this.reading = false;
    return this.last = { voxels: t[0], extra: t[7], blocksFree: this.maxVoxels - t[0] - t[7], pieces: t[2], work: t[3], workFree: this.maxWork - t[3], lost: t[1], ok: t[0] + t[7] <= this.maxVoxels && t[3] <= this.maxWork && t[1] === 0 }; }
  /** data: 12 floats a triangle (a.xyz colour, b.xyz two-sided, c.xyz 0). */
  setTriangles(data, n = data.length / 12, from = 0) { if (n > this.maxTris) throw new Error('too many triangles'); this.nTris = n; this.device.queue.writeBuffer(this.tris, from * 48, data, from * 12, (n - from) * 12); }      // from: triangles before this one have not changed
  build(enc, ts = null) {
    this.device.queue.writeBuffer(this.info, 0, new Uint32Array([this.nTris, this.maxVoxels, this.maxWork, 0])); for (const b of [this.head, this.slots, this.tally, this.sums]) enc.clearBuffer(b);
    const g = Math.ceil(this.nTris / 64), nG = Math.ceil(this.nBricks / 64);
    const run = (list, w) => { const c = enc.beginComputePass(w ? { timestampWrites: w } : undefined); c.setBindGroup(0, this.bg); for (const [e, x] of list) { c.setPipeline(this.p[e]); if (Array.isArray(x)) c.dispatchWorkgroupsIndirect(...x); else c.dispatchWorkgroups(x); } c.end(); }, W = [this.args, 0], C = [this.args, 16];
    run([['csSplit', g], ['csSize', 1]], ts && { querySet: ts.set, beginningOfPassWriteIndex: ts.a }); enc.copyBufferToBuffer(this.tally, 16, this.args, 0, 12);
    run([['csMark', W], ['csScan1', nG], ['csScan2', 1], ['csScan3', nG], ['csBig', W], ['csSmall', W], ['csMoving', W], ['csTotal', 1]]); enc.copyBufferToBuffer(this.tally, 16, this.args, 16, 12);
    run([['csFit', W], ['csResolve', C], ['csReach', W], ['csCuts', C]], ts && { querySet: ts.set, endOfPassWriteIndex: ts.b });
  }
}
