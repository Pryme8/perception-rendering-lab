// What the pouring water runs through, as shapes. Lengths are in channel widths, y points up.
//
// Open space is the union of convex pieces, less the solid pieces. Each piece is a "drop" (hull of two circles, see
// valve-shape.js) or a box; both are known by their support functions, and their distances have closed forms.
import { makeValve, dropDistance } from './valve-shape.js';

// A corridor shortened to run between two places along x
const cut = (d, lo, hi) => { const at = (x) => d.ay + (d.by - d.ay) * (x - d.ax) / (d.bx - d.ax), a = Math.max(d.ax, lo), b = Math.min(d.bx, hi); return { ax: a, ay: at(a), ra: d.ra, bx: b, by: at(b), rb: d.rb }; };
const box = (x0, y0, x1, y1) => ({ box: true, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, hx: (x1 - x0) / 2, hy: (y1 - y0) / 2 });
export const makeBox = box;
export function boxDistance(b, x, y) {
  const qx = Math.abs(x - b.cx) - b.hx, qy = Math.abs(y - b.cy) - b.hy;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
}
export const pieceDistance = (d, x, y) => d.box ? boxDistance(d, x, y) : dropDistance(d, x, y);

// Below zero in open space
export function sceneDistance(s, x, y) {
  let open = 1e9, solid = 1e9;
  for (const d of s.opens) open = Math.min(open, pieceDistance(d, x, y));
  for (const d of s.solids) solid = Math.min(solid, pieceDistance(d, x, y));
  return Math.max(open, -solid);
}
export const gateDistance = (s, x, y) => s.gates.reduce((m, g) => Math.min(m, boxDistance(g, x, y)), 1e9);

const f = (n) => { const t = String(+n.toFixed(6)); return /[.e]/.test(t) ? t : t + '.0'; };
export const WGSL_SCENE = (s) => {
  const one = (d) => d.box ? `boxDistance(p, vec2f(${f(d.cx)}, ${f(d.cy)}), vec2f(${f(d.hx)}, ${f(d.hy)}))` : `dropDistance(p, vec2f(${f(d.ax)}, ${f(d.ay)}), ${f(d.ra)}, vec2f(${f(d.bx - d.ax)}, ${f(d.by - d.ay)}), ${f(d.rb)})`;
  const all = (l) => l.map((d) => `  m = min(m, ${one(d)});`).join('\n');
  return /* wgsl */`
fn boxDistance(p: vec2f, c: vec2f, b: vec2f) -> f32 { let q = abs(p - c) - b; return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0); }
fn dropDistance(p: vec2f, a: vec2f, ra: f32, ab: vec2f, rb: f32) -> f32 {
  let l = length(ab); let u = ab / l; let w = p - a;
  let q = vec2f(dot(w, u), abs(w.y * u.x - w.x * u.y));
  let s = (ra - rb) / l; let c = sqrt(1.0 - s * s); let t = q.x * c - q.y * s;
  if (t < 0.0) { return length(q) - ra; }
  if (t > c * l) { return length(q - vec2f(l, 0.0)) - rb; }
  return q.x * s + q.y * c - ra;
}
fn openDistance(p: vec2f) -> f32 { var m = 1e9;
${all(s.opens)}
  return m; }
fn solidDistance(p: vec2f) -> f32 { var m = 1e9;
${all(s.solids)}
  return m; }
fn gateDistance(p: vec2f) -> f32 { var m = 1e9;
${all(s.gates)}
  return m; }
fn sceneDistance(p: vec2f, gateOpen: f32) -> f32 { let d = max(openDistance(p), -solidDistance(p)); return select(max(d, -gateDistance(p)), d, gateOpen > 0.5); }
`;
};

// Two valves standing upright under equal tanks, each above its own basin. On the left the easy way is down, on the
// right the hard way. With `drain`, a slot in each basin floor lets water out; it comes back in above the tank.
export function makePour({ water = 2.3, tank = 2.9, basin = 3.3, half = 3.05, apart = 7.0, slot = 0, plan } = {}) {
  const v = makeValve(plan), P = v.period, from = -0.4, to = P + 1.7, length = to - from;
  const opens = [], solids = [], gates = [], sides = [];
  const top = length / 2, bottom = -length / 2;
  [1, -1].forEach((way, k) => {
    const X = (k ? 1 : -1) * apart / 2;
    // s runs along the valve in its easy direction; the plan's t goes across
    const put = (s, t) => way > 0 ? [X + t, top - (s - from)] : [X + t, bottom + (s - from)];
    const turn = (d, shift) => { const [ax, ay] = put(d.ax + shift, d.ay), [bx, by] = put(d.bx + shift, d.by); return { ax, ay, ra: d.ra, bx, by, rb: d.rb }; };
    for (const d of v.outers) for (const shift of [-P, 0, P]) {
      const lo = Math.min(d.ax - d.ra, d.bx - d.rb) + shift, hi = Math.max(d.ax + d.ra, d.bx + d.rb) + shift, corridor = d.ra === d.rb;
      if (corridor ? hi > from && lo < to : shift === 0) opens.push(turn(corridor ? cut(d, from - shift - 0.6, to - shift + 0.6) : d, shift));
    }
    for (const d of v.islands) solids.push(turn(d, 0));
    opens.push(box(X - half, top, X + half, top + tank + (slot ? 1.2 : 0)), box(X - half, bottom - basin, X + half, bottom));
    // where the corridor meets the tank: the gate goes here
    const s = way > 0 ? from : to; let a = 1e9, b = -1e9;
    for (let t = -half; t < half; t += 0.005) { const [x, y] = put(s, t); let d = 1e9; for (const o of opens) if (!o.box) d = Math.min(d, dropDistance(o, x, y)); if (d < 0) { a = Math.min(a, x); b = Math.max(b, x); } }
    gates.push(box(a - 0.15, top - 0.22, b + 0.15, top));
    if (slot) opens.push(box(X - slot / 2, bottom - basin - 1.6, X + slot / 2, bottom - basin + 0.4)); // overlaps: pieces that only touch leave a wall between them
    sides.push({ X, way, mouth: [a, b] });
  });
  const floor = bottom - basin;
  return { opens, solids, gates, sides, half, apart, top, bottom, floor, roof: top + tank + (slot ? 1.2 : 0), tank, basin, water, slot, valve: v,
    bounds: [-apart / 2 - half, floor - (slot ? 1.6 : 0), apart / 2 + half, top + tank + (slot ? 1.2 : 0)],
    // water that leaves through a slot comes back this much higher, with the speed it had
    drainAt: slot ? floor - 0.8 : -1e6, lift: slot ? top + tank + 1.0 - (floor - 0.8) : 0, meter: bottom,
    fill: (x, y) => y > top && y < top + water };
}
