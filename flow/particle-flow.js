// Flow through closed channels on particles alone: smoothed particle hydrodynamics in the transport-velocity form
// of Adami, Hu and Adams (J. Comput. Phys. 241, 2013), with their wall treatment (particles inside the walls that
// carry the pressure and the mirrored velocity of the fluid beside them). An established method; nothing here is new.
//
// There is no grid for the fluid. Neighbours are found through a hash of the cell a particle is in; the cells
// are not stored and have no outer bounds. The walls are given by a distance function (valve-shape.js).
//
// Units: channel width 1, mean speed in the channel 1, density 1. So viscosity = 1 / Re.
// The channel repeats along x. A uniform push along x is set each step so that the flow rate stays fixed; that
// push, averaged, is the pressure drop per unit length.

const TABLE = 1 << 15, BLOCK = 256;
const lit = (n) => { const t = String(+n.toPrecision(9)); return /[.e]/.test(t) ? t : t + '.0'; };

export class ParticleFlow {
  // shape: { period, halfHeight }, distance(x, y) < 0 in the fluid, wgsl: text with fluidDistance(vec2f)
  static async create(device, opts) { const f = new ParticleFlow(); await f._init(device, opts); return f; }

  async _init(device, { period, halfHeight, distance, perWidth = 32, depth = 0, Re = 100, sound = 15, direction = 1, schmidt = 1, inlet = '', seed = 1, lowestRe = Re }) {
    Object.assign(this, { device, period, halfHeight, perWidth, depth, Re, sound, direction, distance });
    const dim = depth > 0 ? 3 : 2;
    const nx = Math.round(period * perWidth), sx = period / nx, h = 1 / perWidth;
    const nz = dim === 3 ? Math.round(depth * perWidth) : 1, sz = dim === 3 ? depth / nz : 1;
    const layers = 3.2 * h, ny = Math.ceil((halfHeight + layers) / h);
    // ---- particles: a lattice; inside the walls only as deep as the fluid can feel
    const fluid = [], wall = [];
    let r = seed; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647 - 0.5;
    const zPad = dim === 3 ? 3 : 0;
    for (let j = -ny; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x = (i + 0.5) * sx, y = (j + 0.5) * h, d = distance(x, y);
      if (d > layers) continue;
      for (let k = -zPad; k < nz + zPad; k++) {
        const z = dim === 3 ? (k + 0.5) * sz - depth / 2 : 0;
        if (d < 0 && k >= 0 && k < nz) fluid.push(x + 0.02 * h * rnd(), y + 0.02 * h * rnd(), dim === 3 ? z + 0.02 * h * rnd() : 0, 0);
        else wall.push(x, y, z, 0);
      }
    }
    const N = this.count = fluid.length / 4, M = this.wallCount = wall.length / 4;
    const volume = sx * h * sz;
    this.volumeFluid = N * volume;
    const crossed = dim === 3 ? depth : 1;
    // flow rate Q = width * depth * 1, so the mean of vx over all fluid is Q * period / volume
    const meanV = this.meanV = direction * crossed * period / this.volumeFluid;
    const cellsX = Math.floor(period / (3 * h)), cell = 3 * h;
    // The hash is linear, so that the cells around one cell can never share a slot; checked here
    let A = 0, B = 0;
    const clash = (a, b) => {
      const seen = new Set();
      for (let dz = dim === 3 ? -1 : 0; dz <= (dim === 3 ? 1 : 0); dz++) for (let dy = -1; dy <= 1; dy++) for (const dx of [0, 1, 2, cellsX - 1, cellsX - 2]) {
        const v = ((dx + dy * a + dz * b) % TABLE + TABLE) % TABLE; if (seen.has(v)) return true; seen.add(v);
      }
      return false;
    };
    for (A = cellsX + 3; ; A++) { B = A * 67 + 1; if (!clash(A, B)) break; }
    this.dt = Math.min(0.25 * h / (sound + 2.5), 0.125 * h * h * lowestRe);
    const c2 = sound * sound;
    this.live = { Re, schmidt, inlet: 0 };
    const norm = dim === 3 ? 1 / (120 * Math.PI * h ** 3) : 7 / (478 * Math.PI * h * h);

    const COMMON = /* wgsl */`
const N = ${N}u; const M = ${M}u; const TABLE = ${TABLE}u; const LX = ${lit(period)}; const H = ${lit(h)};
const DT = ${lit(this.dt)}; const MASS = ${lit(volume)}; const C2 = ${lit(c2)};
struct Live { nu: f32, spread: f32, inlet: f32, time: f32 };
struct Ctl { push: f32, smooth_push: f32, sum: f32, steps: f32, mean: f32, target_mean: f32, fast: f32, spare: f32 };
fn cellOf(p: vec3f) -> vec3i { return vec3i(min(i32(p.x * ${lit(cellsX / period)}), ${cellsX - 1}), vec2i(floor(p.yz * ${lit(1 / cell)}))); }
fn slot(c: vec3i) -> u32 { return bitcast<u32>(c.x + c.y * ${A} + c.z * ${B}) & (TABLE - 1u); }
fn wrapX(x: i32) -> i32 { return select(select(x, x - ${cellsX}, x >= ${cellsX}), x + ${cellsX}, x < 0); }
fn nearest(d: vec3f) -> vec3f { return vec3f(d.x - LX * round(d.x / LX), d.y, d.z); }
fn W(r: f32) -> f32 { // quintic spline
  let q = r * ${lit(1 / h)}; let a = max(3.0 - q, 0.0); let b = max(2.0 - q, 0.0); let c = max(1.0 - q, 0.0);
  return ${lit(norm)} * (a*a*a*a*a - 6.0 * b*b*b*b*b + 15.0 * c*c*c*c*c);
}
fn dW(r: f32) -> f32 {
  let q = r * ${lit(1 / h)}; let a = max(3.0 - q, 0.0); let b = max(2.0 - q, 0.0); let c = max(1.0 - q, 0.0);
  return ${lit(-5 * norm / h)} * (a*a*a*a - 6.0 * b*b*b*b + 15.0 * c*c*c*c);
}
`;
    const around = (starts, body) => /* wgsl */`
  { let c0 = cellOf(pi);
  for (var cz = ${dim === 3 ? -1 : 0}; cz <= ${dim === 3 ? 1 : 0}; cz++) { for (var cy = -1; cy <= 1; cy++) { for (var cx = -1; cx <= 1; cx++) {
    let s = slot(vec3i(wrapX(c0.x + cx), c0.y + cy, c0.z + cz));
    let e = ${starts}[s + 1u];
    for (var j = ${starts}[s]; j < e; j++) { ${body} }
  } } } }`;
    const R = (b, name, type = 'vec4f') => `@group(0) @binding(${b}) var<storage, read> ${name}: array<${type}>;\n`;
    const RW = (b, name, type = 'vec4f') => `@group(0) @binding(${b}) var<storage, read_write> ${name}: array<${type}>;\n`;

    const src = {
      // 1. New speed, new place, count particles per slot
      move: COMMON + RW(0, 'P') + RW(1, 'V') + RW(2, 'T') + R(3, 'F') + R(4, 'G') + RW(5, 'cnt', 'atomic<u32>') + `@group(0) @binding(6) var<storage, read> ctl: Ctl;\n` + RW(7, 'key', 'u32') + `@group(0) @binding(15) var<uniform> live: Live;\n` + (inlet || 'fn inletDye(p: vec3f) -> vec2f { return vec2f(0.0); }') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  var v = V[i].xyz + DT * F[i].xyz; v.x += ctl.push;
  let t = v + 0.5 * DT * G[i].xyz;
  var p = P[i].xyz + DT * t;
  var dye = vec2f(P[i].w + DT * F[i].w, V[i].w + DT * T[i].w);
  if (p.x < 0.0) { p.x += LX; dye = inletDye(p); }
  if (p.x >= LX) { p.x -= LX; dye = inletDye(p); }
  P[i] = vec4f(p, dye.x); V[i] = vec4f(v, dye.y); T[i] = vec4f(t, G[i].w);
  let k = slot(cellOf(p)); key[i] = k; atomicAdd(&cnt[k], 1u);
}`,
      // 2. Where each slot begins: running sums in blocks, then over the blocks
      scanA: RW(0, 'cnt', 'u32') + RW(1, 'start', 'u32') + RW(2, 'blocks', 'u32') + /* wgsl */`
var<workgroup> a: array<u32, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  a[l] = cnt[g.x * 256u + l]; workgroupBarrier();
  for (var s = 1u; s < 256u; s <<= 1u) { if ((l & s) != 0u) { a[l] += a[((l >> firstTrailingBit(s)) << firstTrailingBit(s)) - 1u]; } workgroupBarrier(); }
  start[g.x * 256u + l] = a[l] - cnt[g.x * 256u + l];
  if (l == 255u) { blocks[g.x] = a[255]; }
}`,
      scanB: RW(0, 'blocks', 'u32') + /* wgsl */`
var<workgroup> a: array<u32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) l: u32) {
  let n = ${TABLE / BLOCK}u; let own = select(0u, blocks[l], l < n);
  a[l] = own; workgroupBarrier();
  for (var s = 1u; s < 256u; s <<= 1u) { if ((l & s) != 0u) { a[l] += a[((l >> firstTrailingBit(s)) << firstTrailingBit(s)) - 1u]; } workgroupBarrier(); }
  if (l < n) { blocks[l] = a[l] - own; }
}`,
      scanC: RW(0, 'start', 'u32') + R(1, 'blocks', 'u32') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  start[id.x] += blocks[id.x >> 8u];
  if (id.x == ${TABLE - 1}u) { start[${TABLE}] = ${N}u; }
}`,
      // 3. Put particles in slot order (this also empties the counters again)
      sort: COMMON + R(0, 'P') + R(1, 'V') + R(2, 'T') + RW(3, 'P2') + RW(4, 'V2') + RW(5, 'T2') + RW(6, 'cnt', 'atomic<u32>') + R(7, 'start', 'u32') + R(8, 'key', 'u32') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let k = key[i]; let o = start[k] + atomicSub(&cnt[k], 1u) - 1u;
  P2[o] = P[i]; V2[o] = V[i]; T2[o] = T[i];
}`,
      // 4. Volume and pressure of each particle, from how crowded it is
      crowd: COMMON + R(0, 'P') + R(1, 'start', 'u32') + R(2, 'Q') + R(3, 'wstart', 'u32') + RW(4, 'S', 'vec2f') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let pi = P[i].xyz; var sum = 0.0;
  ${around('start', 'let d = nearest(pi - P[j].xyz); let r2 = dot(d, d); if (r2 < 9.0 * H * H) { sum += W(sqrt(r2)); }')}
  ${around('wstart', 'let d = nearest(pi - Q[j].xyz); let r2 = dot(d, d); if (r2 < 9.0 * H * H) { sum += W(sqrt(r2)); }')}
  S[i] = vec2f(1.0 / sum, C2 * (MASS * sum - 1.0));
}`,
      // 5. The wall particles take on the pressure and the opposite speed of the fluid beside them
      walls: COMMON + R(0, 'P') + R(1, 'V') + R(2, 'S', 'vec2f') + R(3, 'start', 'u32') + R(4, 'Q') + RW(5, 'U') + `@group(0) @binding(6) var<storage, read> ctl: Ctl;\n` + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= M) { return; }
  let pi = Q[i].xyz; var w = 0.0; var v = vec3f(0.0); var pr = 0.0;
  ${around('start', `let d = nearest(pi - P[j].xyz); let r2 = dot(d, d); if (r2 < 9.0 * H * H) { let k = W(sqrt(r2)); w += k; v += k * V[j].xyz; pr += k * (S[j].y + ctl.smooth_push * d.x * MASS / S[j].x); }`)}
  if (w > 1e-6) { U[i] = vec4f(-v / w, pr / w); } else { U[i] = vec4f(0.0); }
}`,
      // 6. Forces: pressure, viscosity, the correction for moving with the smoothed speed, and dye spreading
      force: COMMON + R(0, 'P') + R(1, 'V') + RW(2, 'T') + R(3, 'S', 'vec2f') + R(4, 'start', 'u32') + R(5, 'Q') + R(6, 'U') + R(7, 'wstart', 'u32') + RW(8, 'F') + RW(9, 'G') + `@group(0) @binding(15) var<uniform> live: Live;\n` + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let pi = P[i].xyz; let vi = V[i].xyz; let si = S[i]; let vol = si.x * si.x; let rho = MASS / si.x;
  let Ai = rho * vi; let ai = T[i].xyz - vi;
  var f = vec3f(0.0); var g = vec3f(0.0); var spin = 0.0; var dye = vec2f(0.0);
  ${around('start', `if (j == i) { continue; }
      let d = nearest(pi - P[j].xyz); let r2 = dot(d, d); if (r2 >= 9.0 * H * H || r2 == 0.0) { continue; }
      let r = sqrt(r2); let k = dW(r); let e = d / r; let sj = S[j]; let rj = MASS / sj.x; let vj = V[j].xyz;
      let m = vol + sj.x * sj.x;
      let pr = (rj * si.y + rho * sj.y) / (rho + rj);
      let aj = T[j].xyz - vj;
      f += m * k * (-pr * e + 0.5 * (Ai * dot(ai, e) + rj * vj * dot(aj, e)) + live.nu * (vi - vj) / r);
      g -= m * k * e;
      let dv = vj - vi; spin += sj.x * k * (dv.y * e.x - dv.x * e.y);
      dye += 2.0 * live.spread * sj.x * k / r * (vec2f(P[i].w, V[i].w) - vec2f(P[j].w, V[j].w));`)}
  ${around('wstart', `let d = nearest(pi - Q[j].xyz); let r2 = dot(d, d); if (r2 >= 9.0 * H * H || r2 == 0.0) { continue; }
      let r = sqrt(r2); let k = dW(r); let e = d / r; let u = U[j]; let rj = u.w / C2 + 1.0; let vw = MASS / rj;
      let m = vol + vw * vw;
      let pr = (rj * si.y + rho * u.w) / (rho + rj);
      f += m * k * (-pr * e + 0.5 * Ai * dot(ai, e) + live.nu * (vi - u.xyz) / r);
      g -= m * k * e;
      let dv = u.xyz - vi; spin += vw * k * (dv.y * e.x - dv.x * e.y);`)}
  F[i] = vec4f(f / MASS, dye.x); G[i] = vec4f(g * C2 / MASS, spin); T[i].w = dye.y;
}`,
      // 7. The push that keeps the flow rate
      sumA: COMMON + R(0, 'V') + R(1, 'F') + RW(2, 'part', 'vec2f') + /* wgsl */`
var<workgroup> a: array<vec2f, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = g.x * 256u + l; var x = vec2f(0.0);
  if (i < N) { x = vec2f(V[i].x + DT * F[i].x, length(V[i].xyz)); }
  a[l] = x; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (l < s) { a[l] = vec2f(a[l].x + a[l + s].x, max(a[l].y, a[l + s].y)); } workgroupBarrier(); }
  if (l == 0u) { part[g.x] = a[0]; }
}`,
      sumB: COMMON + R(0, 'part', 'vec2f') + `@group(0) @binding(1) var<storage, read_write> ctl: Ctl;\n` + /* wgsl */`
@compute @workgroup_size(1) fn main() {
  var x = vec2f(0.0);
  for (var i = 0u; i < ${Math.ceil(N / 256)}u; i++) { x = vec2f(x.x + part[i].x, max(x.y, part[i].y)); }
  let mean = x.x / ${lit(N)};
  ctl.push = clamp(ctl.target_mean - mean, -DT * ${lit(1 + 60 / lowestRe)}, DT * ${lit(1 + 60 / lowestRe)}); ctl.mean = mean;
  let g = ctl.push / DT; // the push has a limit, so a change of direction takes a moment
  ctl.smooth_push = mix(ctl.smooth_push, clamp(g, -50.0, 50.0), 0.01);
  ctl.sum += g; ctl.steps += 1.0; ctl.fast = max(ctl.fast, x.y);
}`,
    };

    const S = GPUBufferUsage, usage = S.STORAGE | S.COPY_SRC | S.COPY_DST;
    const buf = (size, data) => { const b = device.createBuffer({ size: Math.max(16, size), usage }); if (data) device.queue.writeBuffer(b, 0, data); return b; };
    const v4 = 16 * N;
    this.P = [buf(v4), buf(v4)]; this.V = [buf(v4), buf(v4)]; this.T = [buf(v4), buf(v4)];
    this.F = buf(v4); this.G = buf(v4); this.S = buf(8 * N);
    const cnt = buf(4 * TABLE), start = this.start = buf(4 * TABLE + 4), blocks = buf(4 * BLOCK), key = buf(4 * N), part = buf(8 * Math.ceil(N / 256));
    this.ctl = buf(32); this._read = device.createBuffer({ size: 32, usage: S.COPY_DST | S.MAP_READ });
    // walls never move: sorted once, here
    const slotOf = (x, y, z) => ((Math.min(Math.floor(x * cellsX / period), cellsX - 1) + Math.floor(y / cell) * A + Math.floor(z / cell) * B) % TABLE + TABLE) % TABLE;
    const ws = new Uint32Array(TABLE + 1), wk = new Uint32Array(M), wp = new Float32Array(4 * M);
    for (let i = 0; i < M; i++) { wk[i] = slotOf(wall[4 * i], wall[4 * i + 1], wall[4 * i + 2]); ws[wk[i] + 1]++; }
    for (let i = 0; i < TABLE; i++) ws[i + 1] += ws[i];
    const at = ws.slice();
    for (let i = 0; i < M; i++) wp.set(wall.slice(4 * i, 4 * i + 4), 4 * at[wk[i]]++);
    const Q = this.Q = buf(16 * M, wp), wstart = buf(4 * TABLE + 4, ws), U = buf(16 * M);
    this.bytes = 6 * v4 + 2 * v4 + 8 * N + 12 * TABLE + 4 * N + 32 * M;
    device.queue.writeBuffer(this.P[0], 0, new Float32Array(fluid));
    const v0 = new Float32Array(4 * N); for (let i = 0; i < N; i++) v0[4 * i] = meanV;
    device.queue.writeBuffer(this.V[0], 0, v0); device.queue.writeBuffer(this.T[0], 0, v0);
    device.queue.writeBuffer(this.ctl, 0, new Float32Array([0, 0, 0, 0, 0, meanV, 0, 0]));

    const pipes = {};
    await Promise.all(Object.entries(src).map(async ([k, code]) => {
      pipes[k] = await device.createComputePipelineAsync({ label: 'flow ' + k, layout: 'auto', compute: { module: device.createShaderModule({ label: 'flow ' + k, code }), entryPoint: 'main' } });
    }));
    this._live = device.createBuffer({ size: 16, usage: S.UNIFORM | S.COPY_DST }); this.set({});
    const bind = (k, list) => device.createBindGroup({ layout: pipes[k].getBindGroupLayout(0), entries: [...list.map((b, i) => ({ binding: i, resource: { buffer: b } })), ...(k === 'force' || (k === 'move' && inlet.includes('live')) ? [{ binding: 15, resource: { buffer: this._live } }] : [])] });
    const n = Math.ceil(N / 256), m = Math.ceil(M / 256), t = TABLE / 256;
    this._step = [0, 1].map((a) => {
      const b = 1 - a, { P, V, T, F, G, S: St, ctl } = this;
      return [
        ['move', bind('move', [P[a], V[a], T[a], F, G, cnt, ctl, key]), n],
        ['scanA', bind('scanA', [cnt, start, blocks]), t], ['scanB', bind('scanB', [blocks]), 1], ['scanC', bind('scanC', [start, blocks]), t],
        ['sort', bind('sort', [P[a], V[a], T[a], P[b], V[b], T[b], cnt, start, key]), n],
        ['crowd', bind('crowd', [P[b], start, Q, wstart, St]), n],
        ['walls', bind('walls', [P[b], V[b], St, start, Q, U, ctl]), m],
        ['force', bind('force', [P[b], V[b], T[b], St, start, Q, U, wstart, F, G]), n],
        ['sumA', bind('sumA', [V[b], F, part]), n], ['sumB', bind('sumB', [part, ctl]), 1],
      ].map(([k, g, c]) => [pipes[k], g, c]);
    });
    this.turn = 0; this.time = 0; this.steps = 0;
  }

  // Change speed, dye and direction while it runs. Re may not go below the lowestRe it was made with.
  set({ Re, schmidt, inlet, direction }) {
    const l = this.live;
    if (Re !== undefined) l.Re = this.Re = Re; if (schmidt !== undefined) l.schmidt = schmidt; if (inlet !== undefined) l.inlet = inlet;
    this.device.queue.writeBuffer(this._live, 0, new Float32Array([1 / l.Re, 1 / (l.Re * l.schmidt), l.inlet, this.time || 0]));
    if (direction !== undefined && direction !== this.direction) { this.direction = direction; this.meanV = -this.meanV; this.device.queue.writeBuffer(this.ctl, 20, new Float32Array([this.meanV])); }
  }

  // buffers that hold the present state
  get pos() { return this.P[this.turn]; }
  get vel() { return this.V[this.turn]; }

  encode(enc, count = 1, timestampWrites) {
    const pass = enc.beginComputePass({ timestampWrites });
    for (let s = 0; s < count; s++) {
      for (const [p, g, c] of this._step[this.turn]) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(c); }
      this.turn ^= 1;
    }
    pass.end(); this.steps += count; this.time += count * this.dt;
  }

  clearDye() {
    const d = this.device, code = `@group(0) @binding(0) var<storage, read_write> a: array<vec4f>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < arrayLength(&a)) { a[id.x].w = 0.0; } }`;
    this._wipe ??= d.createComputePipeline({ layout: 'auto', compute: { module: d.createShaderModule({ code }) } });
    const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(this._wipe);
    for (const buffer of [this.pos, this.vel, this.T[this.turn], this.F]) { p.setBindGroup(0, d.createBindGroup({ layout: this._wipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }] })); p.dispatchWorkgroups(Math.ceil(this.count / 256)); }
    p.end(); d.queue.submit([e.finish()]);
  }

  // Mean push since the last call (pressure drop per length), and the fastest particle seen
  async drop() {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.ctl, 0, this._read, 0, 32); this.device.queue.submit([enc.finish()]);
    await this._read.mapAsync(GPUMapMode.READ);
    const [, , sum, steps, mean, , fast] = new Float32Array(this._read.getMappedRange()); this._read.unmap();
    this.device.queue.writeBuffer(this.ctl, 8, new Float32Array([0, 0])); this.device.queue.writeBuffer(this.ctl, 24, new Float32Array([0]));
    return { push: sum / Math.max(steps, 1), mean, fast };
  }

  async run(time, batch = 64) {
    const end = this.time + time;
    while (this.time < end) {
      for (let k = 0; k < 4 && this.time < end; k++) { const e = this.device.createCommandEncoder(); this.encode(e, batch); this.device.queue.submit([e.finish()]); }
      await this.device.queue.onSubmittedWorkDone();
    }
  }

  async read(buffer) {
    const b = this.device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = this.device.createCommandEncoder(); e.copyBufferToBuffer(buffer, 0, b, 0, buffer.size); this.device.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ); const a = new Float32Array(b.getMappedRange().slice(0)); b.destroy(); return a;
  }

  destroy() { for (const b of [...this.P, ...this.V, ...this.T, this.F, this.G, this.S, this.ctl, this.Q, this.start, this._live, this._read]) b.destroy(); }
}
