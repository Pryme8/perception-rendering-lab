// Smoke that shapes can push, swirl and block.
//
// The kit's smoke is a formula, not a simulation, so nothing could touch it. This keeps the formula and bends the
// space it is read in. A 64 x 32 x 64 grid holds
//   - the air's velocity, as the difference from the drift the formula already has, and
//   - where the smoke at each place would have been without the shapes, and how much of it is left.
// Shapes set the air moving through their support function (the farthest point of the shape in a direction), so
// any convex shape works, and so does a blend between two of them. With no shapes near, both are zero and the
// smoke is exactly the formula again.
//
//   const flow = await SmokeFlow.create(device, { boundsMin, boundsMax });
//   bitVol.connectFlow(flow);
//   each frame, before bitVol.stepLighting(): flow.setShapes(shapes, dt); flow.step(encoder, { dt, time, presetId });
//
// A shape is { center, axes: [x, y, z], halfExtents, kind, blendTo, blend, round }. Kinds are in SHAPE_KINDS.
// Walls of the scene do not stop the air.

export const SHAPE_KINDS = { ellipsoid: 0, box: 1, capsule: 2, cylinder: 3, cone: 4, octahedron: 5 };
export const FLOW_DIM = [64, 32, 64];
const MAX_SHAPES = 16;

function supportOf(kind, e, n) {
  const sg = v => (v >= 0 ? 1 : -1);
  switch (kind) {
    case 0: { const m = [e[0] * n[0], e[1] * n[1], e[2] * n[2]], l = Math.hypot(...m) || 1; return [e[0] * m[0] / l, e[1] * m[1] / l, e[2] * m[2] / l]; }
    case 1: return [sg(n[0]) * e[0], sg(n[1]) * e[1], sg(n[2]) * e[2]];
    case 2: return [n[0] * e[0], n[1] * e[0] + sg(n[1]) * Math.max(e[1] - e[0], 0), n[2] * e[0]];
    case 3: { const l = Math.hypot(n[0], n[2]) || 1; return [e[0] * n[0] / l, sg(n[1]) * e[1], e[0] * n[2] / l]; }
    case 4: { const l = Math.hypot(n[0], n[2]) || 1, side = e[0] * l - e[1] * n[1]; return side > e[1] * n[1] ? [e[0] * n[0] / l, -e[1], e[0] * n[2] / l] : [0, e[1], 0]; }
    default: { const a = n.map((v, i) => Math.abs(v) * e[i]), k = a.indexOf(Math.max(...a)), s = [0, 0, 0]; s[k] = sg(n[k]) * e[k]; return s; }
  }
}

/** Farthest point of a shape in direction n, both in the shape's own axes. */
export function supportPoint(shape, n) {
  const a = supportOf(SHAPE_KINDS[shape.kind || 'box'], shape.halfExtents, n);
  const t = shape.blend || 0, r = shape.round || 0;
  const b = t > 0 ? supportOf(SHAPE_KINDS[shape.blendTo || shape.kind], shape.halfExtents, n) : a;
  return [0, 1, 2].map(i => a[i] + (b[i] - a[i]) * t + n[i] * r);
}

const COMMON = /* wgsl */`
struct Shape { c: vec4f, x: vec4f, y: vec4f, z: vec4f, vel: vec4f, spin: vec4f, more: vec4f };
// c.w kind; x, y, z: axes with half sizes; vel.w rounding; spin.w blend; more.x kind to blend to, more.y largest reach
struct FU { lo: vec4f, hi: vec4f, cfg: vec4f, cfg2: vec4f, shapes: array<Shape, ${MAX_SHAPES}> };
// lo.w time step; hi.w number of shapes; cfg: which smoke, time, seconds to heal, swirl; cfg2: seconds the air keeps moving, 1 = start empty
@group(0) @binding(0) var<uniform> U: FU;
const DIM = vec3i(${FLOW_DIM.join(', ')});
fn cellSize() -> vec3f { return (U.hi.xyz - U.lo.xyz) / vec3f(DIM); }
fn placeOf(c: vec3i) -> vec3f { return U.lo.xyz + (vec3f(c) + vec3f(0.5)) * cellSize(); }
fn uvwOf(p: vec3f) -> vec3f { return (p - U.lo.xyz) / (U.hi.xyz - U.lo.xyz); }

// How the smoke formulas drift by themselves, in metres a second (see SHADER_VOL_GENERATE).
fn drift(p: vec3f) -> vec3f {
  let unit = (U.hi.xyz - U.lo.xyz) / vec3f(64.0, 32.0, 64.0);
  let q = (p - U.lo.xyz) / unit - vec3f(32.0, 0.0, 32.0);
  let kind = u32(U.cfg.x + 0.5);
  if (kind == 1u) { return vec3f(0.85, 0.0, 0.32) * unit; }
  if (kind == 3u) { return vec3f(0.95, -0.10, 0.45) * unit; }
  let ash = kind == 2u;
  let h = clamp((q.y - 2.0) / 25.0, 0.0, 1.2);
  let c = select(vec2f(2.6, 1.2), vec2f(2.0, 1.6), ash) * h * h;
  let r = q.xz - c;
  let wide = select(4.5, 7.0, ash) + h * 7.0;
  let inside = 1.0 - smoothstep(0.7, 1.5, length(r) / wide);
  let turn = select(0.72, 0.60, ash);
  return vec3f(-r.y * turn, select(3.1, 2.4, ash), r.x * turn) * inside * unit;
}

fn sgn(v: vec3f) -> vec3f { return select(vec3f(-1.0), vec3f(1.0), v >= vec3f(0.0)); }
fn supportKind(kind: u32, e: vec3f, n: vec3f) -> vec3f {
  let l = max(length(n.xz), 1e-6);
  switch (kind) {
    case 0u: { let m = e * n; return e * m / max(length(m), 1e-6); }
    case 1u: { return sgn(n) * e; }
    case 2u: { return n * e.x + vec3f(0.0, sgn(n).y * max(e.y - e.x, 0.0), 0.0); }
    case 3u: { return vec3f(e.x * n.x / l, sgn(n).y * e.y, e.x * n.z / l); }
    case 4u: { if (e.x * l - e.y * n.y > e.y * n.y) { return vec3f(e.x * n.x / l, -e.y, e.x * n.z / l); } return vec3f(0.0, e.y, 0.0); }
    default: {
      let a = abs(n) * e;
      if (a.x >= a.y && a.x >= a.z) { return vec3f(sgn(n).x * e.x, 0.0, 0.0); }
      if (a.y >= a.z) { return vec3f(0.0, sgn(n).y * e.y, 0.0); }
      return vec3f(0.0, 0.0, sgn(n).z * e.z);
    }
  }
}
// Distance to a convex shape from its support function: the largest gap to a tangent plane over all directions,
// found by climbing from the direction away from the centre.
fn gap(s: Shape, p: vec3f) -> f32 {
  let r = p - s.c.xyz;
  let q = vec3f(dot(r, s.x.xyz), dot(r, s.y.xyz), dot(r, s.z.xyz));
  let e = vec3f(s.x.w, s.y.w, s.z.w);
  let far = length(q);
  if (far > s.more.y + 1.5) { return far - s.more.y; }
  var n = select(vec3f(0.0, 1.0, 0.0), q / max(far, 1e-6), far > 1e-4);
  var best = -1e6;
  for (var i = 0; i < 8; i++) {
    let sp = mix(supportKind(u32(s.c.w + 0.5), e, n), supportKind(u32(s.more.x + 0.5), e, n), s.spin.w);
    let g = q - sp;
    let d = dot(n, g);
    best = max(best, d);
    n = normalize(n + (g - n * d) * (0.8 / (far + s.more.y)));
  }
  return best - s.vel.w;
}
// xyz: velocity of whatever solid fills this place, w: how much of it is filled
fn solidAt(p: vec3f) -> vec4f {
  let h = cellSize().x;
  var v = vec3f(0.0);
  var full = 0.0;
  for (var i = 0u; i < u32(U.hi.w + 0.5); i++) {
    let s = U.shapes[i];
    let f = clamp(0.5 - gap(s, p) / h, 0.0, 1.0);
    if (f > full) { full = f; v = s.vel.xyz + cross(s.spin.xyz, p - s.c.xyz); }
  }
  return vec4f(v, full);
}
`;

// Air: carried along by itself, spun up again where the grid has smoothed its swirls away, pushed by the shapes.
const MOVE_AIR = COMMON + /* wgsl */`
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var velOut: texture_storage_3d<rgba16float, write>;
fn at(c: vec3i) -> vec3f { return textureLoad(velIn, clamp(c, vec3i(0), DIM - vec3i(1)), 0).xyz; }
fn curl(c: vec3i) -> vec3f {
  let h = 0.5 / cellSize();
  let x = (at(c + vec3i(1, 0, 0)) - at(c - vec3i(1, 0, 0))) * h.x;
  let y = (at(c + vec3i(0, 1, 0)) - at(c - vec3i(0, 1, 0))) * h.y;
  let z = (at(c + vec3i(0, 0, 1)) - at(c - vec3i(0, 0, 1))) * h.z;
  return vec3f(y.z - z.y, z.x - x.z, x.y - y.x);
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec3i(g);
  let dt = U.lo.w;
  if (U.cfg2.y > 0.5) { textureStore(velOut, c, vec4f(0.0)); return; }
  let p = placeOf(c);
  let base = drift(p);
  var v = textureSampleLevel(velIn, samp, uvwOf(p - (at(c) + base) * dt), 0.0).xyz * exp(-dt / U.cfg2.x);
  if (U.cfg.w > 0.0) {
    let w = curl(c);
    let g3 = vec3f(
      length(curl(c + vec3i(1, 0, 0))) - length(curl(c - vec3i(1, 0, 0))),
      length(curl(c + vec3i(0, 1, 0))) - length(curl(c - vec3i(0, 1, 0))),
      length(curl(c + vec3i(0, 0, 1))) - length(curl(c - vec3i(0, 0, 1))));
    let l = length(g3);
    if (l > 1e-4) { v += cross(g3 / l, w) * (U.cfg.w * cellSize().x * dt); }
  }
  let s = solidAt(p);
  v = mix(v, s.xyz - base, s.w);
  if (c.y == 0) { v.y = max(v.y, 0.0); }
  let speed = length(v);
  textureStore(velOut, c, vec4f(v * min(1.0, 12.0 / max(speed, 1e-4)), s.w));
}`;

const DIVERGENCE = COMMON + /* wgsl */`
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var divOut: texture_storage_3d<r32float, write>;
fn at(c: vec3i) -> vec3f { return textureLoad(velIn, clamp(c, vec3i(0), DIM - vec3i(1)), 0).xyz; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec3i(g);
  let h = 0.5 * cellSize().x / cellSize();
  let floorV = select(at(c - vec3i(0, 1, 0)).y, 0.0, c.y == 0);
  let d = (at(c + vec3i(1, 0, 0)).x - at(c - vec3i(1, 0, 0)).x) * h.x
        + (at(c + vec3i(0, 1, 0)).y - floorV) * h.y
        + (at(c + vec3i(0, 0, 1)).z - at(c - vec3i(0, 0, 1)).z) * h.z;
  textureStore(divOut, c, vec4f(d, 0.0, 0.0, 0.0));
}`;

const PRESSURE = COMMON + /* wgsl */`
@group(0) @binding(1) var pIn: texture_3d<f32>;
@group(0) @binding(2) var divIn: texture_3d<f32>;
@group(0) @binding(3) var pOut: texture_storage_3d<r32float, write>;
fn at(c: vec3i) -> f32 { // open to the sides and above, a floor below
  if (any(c.xz < vec2i(0)) || any(c >= DIM)) { return 0.0; }
  return textureLoad(pIn, max(c, vec3i(0)), 0).r;
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec3i(g);
  let s = at(c + vec3i(1, 0, 0)) + at(c - vec3i(1, 0, 0)) + at(c + vec3i(0, 1, 0)) + at(c - vec3i(0, 1, 0)) + at(c + vec3i(0, 0, 1)) + at(c - vec3i(0, 0, 1));
  let p = select((s - textureLoad(divIn, c, 0).r) / 6.0, 0.0, U.cfg2.y > 0.5);
  textureStore(pOut, c, vec4f(p, 0.0, 0.0, 0.0));
}`;

const PROJECT = COMMON + /* wgsl */`
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var pIn: texture_3d<f32>;
@group(0) @binding(3) var velOut: texture_storage_3d<rgba16float, write>;
fn at(c: vec3i) -> f32 {
  if (any(c.xz < vec2i(0)) || any(c >= DIM)) { return 0.0; }
  return textureLoad(pIn, max(c, vec3i(0)), 0).r;
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec3i(g);
  let v = textureLoad(velIn, c, 0);
  let grad = vec3f(at(c + vec3i(1, 0, 0)) - at(c - vec3i(1, 0, 0)), at(c + vec3i(0, 1, 0)) - at(c - vec3i(0, 1, 0)), at(c + vec3i(0, 0, 1)) - at(c - vec3i(0, 0, 1)));
  // solids keep their own velocity
  textureStore(velOut, c, vec4f(v.xyz - grad * 0.5 * (cellSize().x / cellSize()) * (1.0 - v.w), v.w));
}`;

// Where the smoke here would have been (xyz) and the share of it taken away by solids (w).
const MOVE_SMOKE = COMMON + /* wgsl */`
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var bendIn: texture_3d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var bendOut: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec3i(g);
  let dt = U.lo.w;
  if (U.cfg2.y > 0.5) { textureStore(bendOut, c, vec4f(0.0)); return; }
  let p = placeOf(c);
  let v = textureLoad(velIn, c, 0);
  let base = drift(p);
  let b = textureSampleLevel(bendIn, samp, uvwOf(p - (v.xyz + base) * dt), 0.0);
  let heal = exp(-dt / U.cfg.z);
  var d = (b.xyz + (drift(p + b.xyz) - base - v.xyz) * dt) * heal;
  d *= min(1.0, 4.0 / max(length(d), 1e-4));
  textureStore(bendOut, c, vec4f(d, max(b.w * heal, v.w)));
}`;

export class SmokeFlow {
  static async create(device, { boundsMin, boundsMax, pressureRounds = 12 }) {
    const f = new SmokeFlow();
    f.device = device; f.lo = boundsMin.slice(); f.hi = boundsMax.slice(); f.rounds = pressureRounds & ~1;
    const pipe = code => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    [f.pAir, f.pDiv, f.pPres, f.pProj, f.pSmoke] = await Promise.all([MOVE_AIR, DIVERGENCE, PRESSURE, PROJECT, MOVE_SMOKE].map(pipe));
    const tex = format => { const t = device.createTexture({ size: FLOW_DIM, dimension: '3d', format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }); return Object.assign(t.createView(), { tex: t }); };
    const v = [tex('rgba16float'), tex('rgba16float')], p = [tex('r32float'), tex('r32float')], div = tex('r32float');
    f.bend = [tex('rgba16float'), tex('rgba16float')];
    f.velocity = v[0];
    f.bytes = 64 * 32 * 64 * (4 * 8 + 3 * 4);
    f.uBuf = device.createBuffer({ size: (4 + MAX_SHAPES * 7) * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const samp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const bg = (pl, ...r) => device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ buffer: f.uBuf }, ...r].map((resource, binding) => ({ binding, resource })) });
    f.gAir = bg(f.pAir, v[0], samp, v[1]);
    f.gDiv = bg(f.pDiv, v[1], div);
    f.gPres = [bg(f.pPres, p[0], div, p[1]), bg(f.pPres, p[1], div, p[0])];
    f.gProj = bg(f.pProj, v[1], p[0], v[0]);
    f.gSmoke = [bg(f.pSmoke, v[0], f.bend[0], samp, f.bend[1]), bg(f.pSmoke, v[0], f.bend[1], samp, f.bend[0])];
    f.turn = 0; f.shapes = []; f.last = new Map(); f.quiet = Infinity; f.fresh = true;
    return f;
  }

  /** The bend the smoke formula is read through: xyz in metres, w the share of smoke taken away. */
  get view() { return this.bend[this.turn]; }
  /** False while no shape has moved the smoke for a while: the formula is then untouched. */
  get active() { return this.quiet < 12; }

  /** Shapes in the air this frame. Their speed and spin come from where they were last time (match by id or order). */
  setShapes(shapes, dt) {
    const seen = new Map();
    this.shapes = shapes.slice(0, MAX_SHAPES).map((s, i) => {
      const id = s.id ?? i, old = this.last.get(id);
      let vel = [0, 0, 0], spin = [0, 0, 0];
      if (old && dt > 1e-4) {
        vel = s.center.map((x, a) => (x - old.center[a]) / dt);
        if (Math.hypot(...vel) > 25) vel = [0, 0, 0]; // it was put somewhere else, not moved
        for (let k = 0; k < 3; k++) {
          const a = old.axes[k], b = s.axes[k];
          spin[0] += (a[1] * b[2] - a[2] * b[1]) * 0.5 / dt; spin[1] += (a[2] * b[0] - a[0] * b[2]) * 0.5 / dt; spin[2] += (a[0] * b[1] - a[1] * b[0]) * 0.5 / dt;
        }
      }
      if (dt <= 1e-4 && old) { vel = old.vel; spin = old.spin; }
      seen.set(id, { center: s.center.slice(), axes: s.axes.map(a => a.slice()), vel, spin });
      return { ...s, vel, spin };
    });
    this.last = seen;
  }

  step(enc, { dt, time, presetId, heal = 3, swirl = 1.5, calm = 1.5, timestampWrites } = {}) {
    if (this.preset !== presetId) { this.fresh = true; this.preset = presetId; }
    this.quiet = this.shapes.length ? 0 : this.quiet + dt;
    if (!this.active || dt <= 0) { if (!this.active) this.fresh = true; return false; }
    const u = new Float32Array((4 + MAX_SHAPES * 7) * 4);
    u.set([...this.lo, Math.min(dt, 1 / 20), ...this.hi, this.shapes.length, presetId, time, heal, swirl, calm, this.fresh ? 1 : 0]);
    this.shapes.forEach((s, i) => {
      const e = s.halfExtents, kind = SHAPE_KINDS[s.kind || 'box'];
      u.set([...s.center, kind, ...s.axes[0], e[0], ...s.axes[1], e[1], ...s.axes[2], e[2],
        ...s.vel, s.round || 0, ...s.spin, s.blend || 0, SHAPE_KINDS[s.blendTo || s.kind || 'box'], Math.hypot(...e) + (s.round || 0)], 16 + i * 28);
    });
    this.device.queue.writeBuffer(this.uBuf, 0, u);
    const pass = enc.beginComputePass(timestampWrites ? { timestampWrites } : {});
    const run = (pl, g) => { pass.setPipeline(pl); pass.setBindGroup(0, g); pass.dispatchWorkgroups(16, 8, 16); };
    run(this.pAir, this.gAir);
    run(this.pDiv, this.gDiv);
    for (let i = 0; i < this.rounds; i++) run(this.pPres, this.gPres[i & 1]);
    run(this.pProj, this.gProj);
    run(this.pSmoke, this.gSmoke[this.turn]);
    pass.end();
    this.turn ^= 1;
    this.fresh = false;
    return true;
  }
}
