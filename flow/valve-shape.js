// The Tesla valve as shapes. Lengths are in channel widths; flow goes along x, the plan repeats along x.
//
// Every piece is the convex hull of two circles, a "drop", so it is known by its support function alone:
//   h(n) = max(dot(a, n) + ra, dot(b, n) + rb)
// and the distance to it is the same statement read the other way: the largest dot(p, n) - h(n) over directions n.
// For a drop that maximum has a closed form (dropDistance). The space open to the fluid is
//   (all outer drops together) minus (all island drops).
// The loop is what is left between an island and the same island grown by one channel width.

export const DEFAULT_PLAN = { angle: 25, bend: 0.9, tip: 0.04, gap: 2.8, width: 1 };

// A corridor of width 1 runs in zigzag between the tips of the islands. Over each island a loop leaves the corridor at
// the tip, straight on for anything that comes from the right, and returns at the round end, facing right again.
// So flow to the right passes the loops by; flow to the left runs into them and is turned against itself.
export function makeValve(plan = {}) {
  const o = { ...DEFAULT_PLAN, ...plan };
  const th = o.angle * Math.PI / 180, c = Math.cos(th), s = Math.sin(th);
  const reach = (o.bend - o.tip) / s; // from the round end's centre to the tip's centre
  const step = reach * c + o.gap;     // from one tip to the next, along the corridor
  const stepX = step * c, rise = step * s;
  const period = 2 * stepX;
  const islands = [], outers = [];
  for (let k = 0; k < 2; k++) {
    const up = k === 0 ? 1 : -1;
    const x = (k + 1) * stepX, y = up * rise / 2; // the tip
    const a = { ax: x - reach, ay: y, ra: o.bend, bx: x, by: y, rb: o.tip };
    islands.push(a);
    outers.push({ ...a, ra: a.ra + o.width, rb: a.rb + o.width });
    // the corridor from the corner before this tip to the corner after it
    const corner = 0.5 / s;
    outers.push({ ax: x - stepX + corner, ay: -y, ra: 0.5, bx: x + corner, by: y, rb: 0.5 });
  }
  let top = 0;
  for (const d of outers) top = Math.max(top, Math.abs(d.ay) + d.ra);
  return { islands, outers, period, halfHeight: top, angle: th };
}

export function makeStraight(period = 2) { // a plain channel, for the check with a known answer
  return { islands: [], outers: [], period, halfHeight: 0.5, straight: true };
}

export function dropSupport(d, nx, ny) {
  return Math.max(d.ax * nx + d.ay * ny + d.ra, d.bx * nx + d.by * ny + d.rb);
}

export function dropDistance(d, px, py) {
  const bx = d.bx - d.ax, by = d.by - d.ay, l = Math.hypot(bx, by);
  const ux = bx / l, uy = by / l;
  const x = (px - d.ax) * ux + (py - d.ay) * uy, y = Math.abs((py - d.ay) * ux - (px - d.ax) * uy);
  const s = (d.ra - d.rb) / l, c = Math.sqrt(1 - s * s); // direction n = (s, c) of the straight side
  const t = x * c - y * s;
  if (t < 0) return Math.hypot(x, y) - d.ra;
  if (t > c * l) return Math.hypot(x - l, y) - d.rb;
  return x * s + y * c - d.ra;
}

// Below zero where fluid can be; the size is the distance to the nearest wall (exact except near corners)
export function fluidDistance(v, x, y) {
  if (v.straight) return Math.abs(y) - v.halfHeight;
  let open = 1e9, island = 1e9;
  for (const shift of [-2, -1, 0, 1, 2]) {
    for (const d of v.outers) open = Math.min(open, dropDistance(d, x + shift * v.period, y));
    for (const d of v.islands) island = Math.min(island, dropDistance(d, x + shift * v.period, y));
  }
  return Math.max(open, -island);
}

// The same distance in WGSL. `drops`: islands then outers, each vec4(ax, ay, ra, 0), vec4(bx, by, rb, 0).
export const WGSL_VALVE = (v) => {
  const f = (n) => { const t = String(+n.toFixed(7)); return /[.e]/.test(t) ? t : t + '.0'; };
  if (v.straight) return `const PERIOD = ${f(v.period)};\nfn fluidDistance(p: vec2f) -> f32 { return abs(p.y) - ${f(v.halfHeight)}; }\n`;
  const list = (ds, name) => ds.map((d) => [-1, 0, 1, 2].map((k) => `  ${name} = min(${name}, dropDistance(q, vec2f(${f(d.ax + (k - 1) * v.period)}, ${f(d.ay)}), ${f(d.ra)}, vec2f(${f(d.bx - d.ax)}, ${f(d.by - d.ay)}), ${f(d.rb)}));`).join('\n')).join('\n');
  return /* wgsl */`
const PERIOD = ${f(v.period)};
fn dropDistance(p: vec2f, a: vec2f, ra: f32, ab: vec2f, rb: f32) -> f32 {
  let l = length(ab); let u = ab / l; let w = p - a;
  let q = vec2f(dot(w, u), abs(w.y * u.x - w.x * u.y));
  let s = (ra - rb) / l; let c = sqrt(1.0 - s * s);
  let t = q.x * c - q.y * s;
  if (t < 0.0) { return length(q) - ra; }
  if (t > c * l) { return length(q - vec2f(l, 0.0)) - rb; }
  return q.x * s + q.y * c - ra;
}
fn fluidDistance(p: vec2f) -> f32 {
  let q = vec2f(p.x - floor(p.x / PERIOD) * PERIOD, p.y);
  var open = 1e9; var island = 1e9;
${list(v.outers, 'open')}
${list(v.islands, 'island')}
  return max(open, -island);
}
`;
};
