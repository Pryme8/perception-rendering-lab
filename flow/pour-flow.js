// Water with a free surface, on particles alone. Weakly compressible smoothed particle hydrodynamics with density
// diffusion (Molteni and Colagrossi 2009, in the form of Fourtakas et al. 2019), tension control and particle shifting
// after Sun et al. (2017), and walls after Adami, Hu and Adams (2012). Established methods; nothing here is new.
//
// Density follows the motion instead of being counted, because at a surface half of the neighbours are missing.
// No grid for the water: neighbours come from a hash of the cell a particle is in. Air is left out.
//
// Units: channel width 1, gravity 1, density 1. Speed is then in sqrt(g w), time in sqrt(w / g), and
// Re = sqrt(g w) w / viscosity.
import { sceneDistance, gateDistance, WGSL_SCENE } from './pour-scene.js';

const TABLE = 1 << 15, BLOCK = 256;
const lit = (n) => { const t = String(+n.toPrecision(9)); return /[.e]/.test(t) ? t : t + '.0'; };

export class PourFlow {
  static async create(device, opts) { const f = new PourFlow(); await f._init(device, opts); return f; }

  async _init(device, { scene, perWidth = 24, Re = 300, sound = 34, support = 3, delta = 0.1, shift = 0.5, cfl = 0.3, lowestRe = Math.min(Re, 30), fill = scene.fill, dye = () => 0, start = () => [0, 0], gravity = 1, lean = 0.5, tension = 1, sigma = 0.1, bend = 0.18, calm = 0.015, dry = 1, inner = 1.4 }) {
    Object.assign(this, { device, scene, perWidth, sound, gravity });
    const dx = 1 / perWidth, R = support * dx, h = R / 2, [x0, y0, x1, y1] = scene.bounds;
    const fluid = [], speed = [], wall = [];
    let r = 1; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647 - 0.5;
    const i0 = Math.floor(x0 / dx) - 5, i1 = Math.ceil(x1 / dx) + 5, j0 = Math.floor(y0 / dx) - 5, j1 = Math.ceil(y1 / dx) + 5;
    for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++) {
      const x = (i + 0.5) * dx, y = (j + 0.5) * dx, d = sceneDistance(scene, x, y);
      if (d >= 0) { if (d < 1.05 * R) wall.push(x, y, 0, 0); continue; }
      if (scene.gates.length && gateDistance(scene, x, y) < 0) { wall.push(x, y, 0, 1); continue; }
      if (fill(x, y)) { fluid.push(x + 0.02 * dx * rnd(), y + 0.02 * dx * rnd(), 1, dye(x, y)); speed.push(...start(x, y), 0, 0); }
    }
    const N = this.count = fluid.length / 4, M = this.wallCount = wall.length / 4;
    this.first = new Float32Array(fluid); this.firstV = new Float32Array(speed);
    const c2 = sound * sound, cell = R;
    this.dt = Math.min(cfl * h / sound, 0.125 * h * h * lowestRe);
    this.sigma = sigma;
    this.live = { Re, gate: scene.gates.length ? 0 : 1, lean, tension, bend, calm, dry, inner };
    const A = 181; // cells beside one another never share a slot, and nothing in the scenes here reaches 181 cells across
    const norm = 7 / (4 * Math.PI * h * h);

    const COMMON = /* wgsl */`
const N = ${N}u; const M = ${M}u; const TABLE = ${TABLE}u; const DX = ${lit(dx)}; const R = ${lit(R)}; const H = ${lit(h)};
const DT = ${lit(this.dt)}; const MASS = ${lit(dx * dx)}; const C = ${lit(sound)}; const C2 = ${lit(c2)}; const GRAV = ${lit(gravity)};
fn cellOf(p: vec2f) -> vec2i { return vec2i(floor(p * ${lit(1 / cell)})); }
fn slot(c: vec2i) -> u32 { return bitcast<u32>(c.x + c.y * ${A}) & (TABLE - 1u); }
fn W(r: f32) -> f32 { let q = r / H; let a = max(1.0 - 0.5 * q, 0.0); return ${lit(norm)} * a * a * a * a * (1.0 + 2.0 * q); } // Wendland C2
fn dW(r: f32) -> f32 { let q = r / H; let a = max(1.0 - 0.5 * q, 0.0); return ${lit(-5 * norm / h)} * q * a * a * a; }
fn press(rho: f32, full: f32) -> f32 { return max(C2 * (rho - 1.0), select(-live.tension, 0.0, full < 1.5)); } // water apart from other water has no tension, and inside it can bear only a little before it opens
fn unit(n: vec2f) -> vec2f { return n / max(length(n), 1e-6); }
fn onSkin(n: vec2f) -> f32 { return smoothstep(0.15, 0.45, length(n) * H); } // how clearly a particle lies at the surface
`;
    const around = (starts, body) => /* wgsl */`
  for (var cy = -1; cy <= 1; cy++) { let s = slot(cellOf(pi) + vec2i(-1, cy));
    for (var cx = 0u; cx < 3u; cx++) { let k = (s + cx) & (TABLE - 1u); let e = ${starts}[k + 1u];
      for (var j = ${starts}[k]; j < e; j++) { ${body} } } }`;
    const RO = (b, name, type = 'vec4f') => `@group(0) @binding(${b}) var<storage, read> ${name}: array<${type}>;\n`;
    const RW = (b, name, type = 'vec4f') => `@group(0) @binding(${b}) var<storage, read_write> ${name}: array<${type}>;\n`;
    const LIVE = `struct Live { nu: f32, gate: f32, lean: f32, tension: f32, bend: f32, calm: f32, dry: f32, inner: f32 };\n@group(0) @binding(15) var<uniform> live: Live;\n`;
    const pair = (q) => `let d = pi - ${q}[j].xy; let r2 = dot(d, d); if (r2 >= R * R || r2 == 0.0) { continue; } let r = sqrt(r2);`;
    const gate = 'if (Q[j].w > 0.5 && live.gate > 0.5) { continue; }';
    const sideOf = scene.sides ? 'select(0u, 1u, p.x > 0.0)' : '0u';

    // P: place, density, dye. V: velocity, how filled its surroundings are (2 inside, less at a surface), bend of the surface.
    const src = {
      // 1. New speed and place; the shapes themselves have the last word on where a particle may be
      move: LIVE + COMMON + WGSL_SCENE(scene) + RW(0, 'P') + RW(1, 'V') + RO(2, 'F') + RW(3, 'cnt', 'atomic<u32>') + RW(4, 'key', 'u32') + RW(5, 'stat', 'atomic<i32>') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let was = P[i].xy; var v = V[i].xy + DT * F[i].xy;
  let s = length(v); if (s > 0.5 * C) { v *= 0.5 * C / s; atomicAdd(&stat[2], 1); }
  var p = was + DT * v + F[i].zw;
  let d = sceneDistance(p, live.gate);
  if (d > -0.25 * DX) {
    let e = 0.02 * DX; var n = vec2f(sceneDistance(p + vec2f(e, 0.0), live.gate) - sceneDistance(p - vec2f(e, 0.0), live.gate), sceneDistance(p + vec2f(0.0, e), live.gate) - sceneDistance(p - vec2f(0.0, e), live.gate));
    n = n / max(length(n), 1e-6); p -= n * min(d + 0.25 * DX, DX); v -= n * max(dot(v, n), 0.0); atomicAdd(&stat[3], 1);
  }
  if (!(abs(p.x) + abs(p.y) + abs(v.x) + abs(v.y) < 1e6)) { p = was; v = vec2f(0.0); atomicAdd(&stat[4], 1); }
  let side = ${sideOf};
  if (was.y >= ${lit(scene.meter ?? -1e6)} && p.y < ${lit(scene.meter ?? -1e6)}) { atomicAdd(&stat[side], 1); }
  if (was.y < ${lit(scene.meter ?? -1e6)} && p.y >= ${lit(scene.meter ?? -1e6)}) { atomicAdd(&stat[side], -1); }
  atomicMax(&stat[5], i32(min(s, 1e5) * 1000.0));
  if (p.y < ${lit(scene.drainAt ?? -1e6)}) { p.y += ${lit(scene.lift || 0)}; }
  P[i] = vec4f(p, P[i].zw); V[i] = vec4f(v, V[i].zw);
  let k = slot(cellOf(p)); key[i] = k; atomicAdd(&cnt[k], 1u);
}`,
      // 2. Where each slot begins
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
      scanC: RW(0, 'start', 'u32') + RO(1, 'blocks', 'u32') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  start[id.x] += blocks[id.x >> 8u];
  if (id.x == ${TABLE - 1}u) { start[${TABLE}] = ${N}u; }
}`,
      // 3. Put particles in slot order
      sort: LIVE + COMMON + RO(0, 'P') + RO(1, 'V') + RW(2, 'P2') + RW(3, 'V2') + RW(4, 'cnt', 'atomic<u32>') + RO(5, 'start', 'u32') + RO(6, 'key', 'u32') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let k = key[i]; let o = start[k] + atomicSub(&cnt[k], 1u) - 1u; P2[o] = P[i]; V2[o] = V[i];
}`,
      // 4. Density from how the neighbours come nearer or part, evened out between neighbours; pressure; surface
      density: LIVE + COMMON + RO(0, 'P') + RO(1, 'V') + RO(2, 'start', 'u32') + RO(3, 'Q') + RO(4, 'wstart', 'u32') + RW(5, 'S') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let pi = P[i].xy; let vi = V[i].xy; let rho = P[i].z; var rate = 0.0; var even = 0.0; var full = 0.0; var sum = MASS * W(0.0); var lop = vec2f(0.0); var wet = 0.0;
  ${around('start', `${pair('P')} let k = dW(r); let vol = MASS / P[j].z;
        rate += vol * k * dot(vi - V[j].xy, d) / r; full -= vol * k * r; sum += MASS * W(r); lop += vol * k * d / r;
        even -= 2.0 * vol * k / r * (P[j].z - rho - GRAV / C2 * d.y) * smoothstep(live.inner, live.inner + 0.25, min(V[i].z, V[j].z));`)}
  ${around('wstart', `${gate} ${pair('Q')} let k = dW(r); rate += MASS * k * dot(vi, d) / r; full -= MASS * k * r; sum += MASS * W(r); lop += MASS * k * d / r; wet += MASS * W(r);`)}
  var now = rho + DT * (rho * rate + ${lit(delta * h * sound)} * even);
  // Followed density drifts over long times; counted density is right only where neighbours are all round. There, and
  // where the count says water is thinner than followed, lean slowly on the count, so that volume is kept.
  let sure = smoothstep(1.7, 1.9, full); now += DT * live.lean * sure * (sum - now);
  let froth = 1.0 - smoothstep(0.12, 0.3, length(lop) * H); now -= DT * live.lean * 10.0 * froth * max(now - max(sum, 0.5) - 0.03, 0.0);
  now = clamp(now, 0.2, 1.2);
  if (live.dry > 0.5) { lop *= 1.0 - smoothstep(0.0, 0.1, wet); } // no tension where a wall is within reach
  S[i] = vec4f(now, full, lop);
}`,
      // 5. The wall particles take on the pressure and the opposite speed of the water beside them
      walls: LIVE + COMMON + RO(0, 'P') + RO(1, 'V') + RO(2, 'S') + RO(3, 'start', 'u32') + RO(4, 'Q') + RW(5, 'U') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= M) { return; }
  let pi = Q[i].xy; var w = 0.0; var v = vec2f(0.0); var pr = 0.0;
  ${around('start', `${pair('P')} let k = W(r); w += k; v += k * V[j].xy; pr += k * (press(S[j].x, S[j].y) - GRAV * S[j].x * d.y);`)}
  if (w > 1e-6) { U[i] = vec4f(-v / w, max(pr / w, 0.0), 0.0); } else { U[i] = vec4f(0.0); }
}`,
      // 6. Forces, and a small sideways step that keeps particles evenly spread away from the surface
      force: LIVE + COMMON + RW(0, 'P') + RW(1, 'V') + RO(2, 'S') + RO(3, 'start', 'u32') + RO(4, 'Q') + RO(5, 'U') + RO(6, 'wstart', 'u32') + RW(7, 'F') + /* wgsl */`
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= N) { return; }
  let pi = P[i].xy; let vi = V[i].xy; let si = S[i]; let mine = press(si.x, si.y); let own = select(-mine, mine, mine >= 0.0 || si.y < 1.5);
  let m = unit(si.zw); let here = onSkin(si.zw); var bend = 0.0; var even = here * MASS * W(0.0) * V[i].w; var near = here * MASS * W(0.0);
  var f = vec2f(0.0); var g = vec2f(0.0); var least = si.y;
  ${around('start', `${pair('P')} let k = dW(r); let vol = MASS / S[j].x; let e = d / r;
        f += vol * k * (-(press(S[j].x, S[j].y) + own) + 8.0 * (live.nu + live.calm * here * onSkin(S[j].zw)) * dot(vi - V[j].xy, e) / r) * e;
        let skin = vol * onSkin(S[j].zw); bend += skin * k * dot(unit(S[j].zw) - m, e); near += skin * W(r); even += skin * W(r) * V[j].w;
        let c = W(r) * ${lit(1 / (norm * (1 - 1 / support) ** 4 * (1 + 4 / support)))}; g += vol * k * (1.0 + 0.2 * c * c * c * c) * e; least = min(least, S[j].y);`)}
  ${around('wstart', `${gate} ${pair('Q')} let k = dW(r); let e = d / r;
        f += MASS * k * (-(U[j].z + own) * e + 2.0 * live.nu * (vi - U[j].xy) / r);
        g += MASS * k * e;`)}
  // Surface tension: along the surface's normal, as strong as the surface is bent. The factor would be 2 if every
  // surface particle counted fully; 2.34 makes swinging drops keep the exact period (pour-check.html). None for specks.
  // Each particle's own bend is noisy, so the mean over its neighbours is used, from the values of the step before.
  f -= ${lit(2.34 * sigma)} * here * smoothstep(0.55, 0.85, si.y) * even / max(near, 0.05) * si.zw;
  var step = -${lit(shift)} * max(length(vi) - 0.15, 0.0) * DT * H * g * smoothstep(1.4, 1.7, least);
  let l = length(step); if (l > 0.03 * DX) { step *= 0.03 * DX / l; }
  F[i] = vec4f(f / si.x + vec2f(0.0, -GRAV), step); P[i].z = si.x; V[i].z = si.y; V[i].w = clamp(bend / max(near, 0.05), -live.bend / DX, live.bend / DX);
}`,
    };
    // force writes only its own density, surface value and pressure back, but reads neighbours' speeds and places from the
    // same buffers: those are written back unchanged.

    const B = GPUBufferUsage, usage = B.STORAGE | B.COPY_SRC | B.COPY_DST;
    const buf = (size, data) => { const b = device.createBuffer({ size: Math.max(16, size), usage }); if (data) device.queue.writeBuffer(b, 0, data); return b; };
    const v4 = 16 * N;
    this.P = [buf(v4), buf(v4)]; this.V = [buf(v4), buf(v4)]; this.F = buf(v4); this.S = buf(v4);
    const cnt = buf(4 * TABLE), startB = buf(4 * TABLE + 4), blocks = buf(4 * BLOCK), key = buf(4 * N);
    this.stat = buf(32); this._read = device.createBuffer({ size: 32, usage: B.COPY_DST | B.MAP_READ });
    const slotOf = (x, y) => ((Math.floor(x / cell) + Math.floor(y / cell) * A) % TABLE + TABLE) % TABLE;
    const ws = new Uint32Array(TABLE + 1), wk = new Uint32Array(M), wp = new Float32Array(4 * M);
    for (let i = 0; i < M; i++) { wk[i] = slotOf(wall[4 * i], wall[4 * i + 1]); ws[wk[i] + 1]++; }
    for (let i = 0; i < TABLE; i++) ws[i + 1] += ws[i];
    const at = ws.slice(); for (let i = 0; i < M; i++) wp.set(wall.slice(4 * i, 4 * i + 4), 4 * at[wk[i]]++);
    const Q = this.Q = buf(16 * M, wp), wstart = buf(4 * TABLE + 4, ws), U = this.U = buf(16 * M);
    this._all = [...this.P, ...this.V, this.F, this.S, cnt, startB, blocks, key, this.stat, this._read, Q, wstart, U];
    this.bytes = this._all.reduce((a, b) => a + b.size, 0);
    this._live = device.createBuffer({ size: 32, usage: B.UNIFORM | B.COPY_DST });
    const pipes = {};
    await Promise.all(Object.entries(src).map(async ([k, code]) => {
      pipes[k] = await device.createComputePipelineAsync({ label: 'pour ' + k, layout: 'auto', compute: { module: device.createShaderModule({ label: 'pour ' + k, code }), entryPoint: 'main' } });
    }));
    const bind = (k, list) => device.createBindGroup({ layout: pipes[k].getBindGroupLayout(0), entries: [...list.map((buffer, binding) => ({ binding, resource: { buffer } })), ...(['move', 'density', 'walls', 'force'].includes(k) ? [{ binding: 15, resource: { buffer: this._live } }] : [])] });
    const n = Math.ceil(N / 256), m = Math.ceil(M / 256), t = TABLE / 256;
    this._step = [0, 1].map((a) => {
      const b = 1 - a, { P, V, F, S } = this;
      return [
        ['move', [P[a], V[a], F, cnt, key, this.stat], n], ['scanA', [cnt, startB, blocks], t], ['scanB', [blocks], 1], ['scanC', [startB, blocks], t],
        ['sort', [P[a], V[a], P[b], V[b], cnt, startB, key], n], ['density', [P[b], V[b], startB, Q, wstart, S], n],
        ['walls', [P[b], V[b], S, startB, Q, U], m], ['force', [P[b], V[b], S, startB, Q, U, wstart, F], n],
      ].map(([k, list, c]) => [pipes[k], bind(k, list), c]);
    });
    this.reset();
  }

  reset() { // everything back in the tanks, gates shut
    const q = this.device.queue; this.turn = 0; this.time = 0; this.steps = 0;
    q.writeBuffer(this.P[0], 0, this.first); q.writeBuffer(this.V[0], 0, this.firstV); q.writeBuffer(this.F, 0, new Float32Array(4 * this.count)); q.writeBuffer(this.stat, 0, new Int32Array(8));
    this.set({ gate: this.scene.gates.length ? 0 : 1 });
  }
  set({ Re, gate }) {
    if (Re !== undefined) this.live.Re = Re; if (gate !== undefined) this.live.gate = gate;
    this.device.queue.writeBuffer(this._live, 0, new Float32Array([1 / this.live.Re, this.live.gate, this.live.lean, this.live.tension, this.live.bend, this.live.calm, this.live.dry, this.live.inner]));
  }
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

  // Water through the valves so far (area, per side), and what went wrong
  async gauge() {
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(this.stat, 0, this._read, 0, 32); this.device.queue.submit([enc.finish()]);
    const time = this.time; await this._read.mapAsync(GPUMapMode.READ); const a = new Int32Array(this._read.getMappedRange().slice(0)); this._read.unmap();
    this.device.queue.writeBuffer(this.stat, 20, new Int32Array([0]));
    const each = 1 / this.perWidth ** 2; return { time, through: [a[0] * each, a[1] * each], tooFast: a[2], touched: a[3], broken: a[4], fast: a[5] / 1000 };
  }
  async run(time, batch = 64) {
    const end = this.time + time;
    while (this.time < end - 1e-9) {
      for (let k = 0; k < 4 && this.time < end - 1e-9; k++) { const e = this.device.createCommandEncoder(); this.encode(e, Math.min(batch, Math.max(1, Math.round((end - this.time) / this.dt)))); this.device.queue.submit([e.finish()]); }
      await this.device.queue.onSubmittedWorkDone();
    }
  }
  async read(buffer) {
    const b = this.device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = this.device.createCommandEncoder(); e.copyBufferToBuffer(buffer, 0, b, 0, buffer.size); this.device.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ); const a = new Float32Array(b.getMappedRange().slice(0)); b.destroy(); return a;
  }
  // Places and speeds as arrays; the fourth number of V is turned into pressure
  async state() { const P = await this.read(this.pos), V = await this.read(this.vel), c2 = this.sound ** 2; for (let i = 0; i < this.count; i++) V[4 * i + 3] = Math.max(c2 * (P[4 * i + 2] - 1), V[4 * i + 2] < 1.5 ? 0 : -this.live.tension); return [P, V]; }
  destroy() { for (const b of [...this._all, this._live]) b.destroy(); }
}
