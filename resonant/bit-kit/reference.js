// Slow, exact light for the kit's courtyard, to score the two modules against.
// Paths bounce off the scene's real triangles and scatter at random inside the same smoke texture
// (delta tracking), with no light grid, cones or probes. Diffuse surfaces in their mesh colours.
//   'smoke'   : light arriving from the smoke in front of each pixel (scattered light and flames)
//   'surface' : bounced light on each visible surface, as irradiance / pi. Direct sun and light straight from
//               the flames are left out, because the kit adds those separately.

function buildBvh(P, count) {
  // P: 9 floats a triangle. Binned surface-area splits, up to 4 triangles in a leaf.
  const cen = new Float32Array(count * 3), lo = new Float32Array(count * 3), hi = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) for (let a = 0; a < 3; a++) {
    const x = P[i * 9 + a], y = P[i * 9 + 3 + a], z = P[i * 9 + 6 + a];
    lo[i * 3 + a] = Math.min(x, y, z); hi[i * 3 + a] = Math.max(x, y, z);
    cen[i * 3 + a] = 0.5 * (lo[i * 3 + a] + hi[i * 3 + a]);
  }
  const order = Uint32Array.from({ length: count }, (_, i) => i);
  const nodes = []; // lo, first or left, hi, count (0 = inner; children are left and left + 1)
  const area = (l, h) => { const x = h[0] - l[0], y = h[1] - l[1], z = h[2] - l[2]; return x * y + y * z + z * x; };
  const box = () => [[Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]];
  const grow = (b, i) => { for (let a = 0; a < 3; a++) { b[0][a] = Math.min(b[0][a], lo[i * 3 + a]); b[1][a] = Math.max(b[1][a], hi[i * 3 + a]); } };
  const join = (b, c) => { for (let a = 0; a < 3; a++) { b[0][a] = Math.min(b[0][a], c[0][a]); b[1][a] = Math.max(b[1][a], c[1][a]); } };
  nodes.push(null);
  const work = [[0, 0, count]];
  while (work.length) {
    const [id, s, e] = work.pop();
    const b = box(); for (let i = s; i < e; i++) grow(b, order[i]);
    let best = Infinity, bA = -1, bS = 0, cl = 0, cs = 0;
    if (e - s > 4) for (let a = 0; a < 3; a++) {
      let l = Infinity, h = -Infinity;
      for (let i = s; i < e; i++) { const c = cen[order[i] * 3 + a]; l = Math.min(l, c); h = Math.max(h, c); }
      if (h - l < 1e-6) continue;
      const K = 16, bins = Array.from({ length: K }, () => ({ b: box(), n: 0 })), sc = K * 0.9999 / (h - l);
      for (let i = s; i < e; i++) { const q = bins[((cen[order[i] * 3 + a] - l) * sc) | 0]; q.n++; grow(q.b, order[i]); }
      const right = []; let r = box(), n = 0;
      for (let k = K - 1; k > 0; k--) { join(r, bins[k].b); n += bins[k].n; right[k] = n ? area(r[0], r[1]) * n : 0; }
      r = box(); n = 0;
      for (let k = 0; k < K - 1; k++) {
        join(r, bins[k].b); n += bins[k].n;
        if (!n || n === e - s) continue;
        const c = area(r[0], r[1]) * n + right[k + 1];
        if (c < best) { best = c; bA = a; bS = k + 1; cl = l; cs = sc; }
      }
    }
    if (bA < 0) { nodes[id] = [...b[0], s, ...b[1], e - s]; continue; }
    let i = s, j = e - 1;
    while (i <= j) { if ((((cen[order[i] * 3 + bA] - cl) * cs) | 0) < bS) i++; else { const t = order[i]; order[i] = order[j]; order[j] = t; j--; } }
    const left = nodes.length; nodes.push(null, null);
    nodes[id] = [...b[0], left, ...b[1], 0];
    work.push([left, s, i], [left + 1, i, e]);
  }
  return { nodes: new Float32Array(nodes.flat()), order };
}

const WGSL = /* wgsl */`
struct RU {
  cam: vec4f, fwd: vec4f, right: vec4f, up: vec4f,   // fwd.w: tan(half fov), right.w: aspect
  sun: vec4f, sunCol: vec4f,                         // sun.w: densest smoke, sunCol.w: g of the phase function
  skyTop: vec4f, skyBot: vec4f, bMin: vec4f, bMax: vec4f, // bMin.w: 1 = smoke on
  cfg: vec4u,                                        // width, height, pass, paths per pixel per pass
  cfg2: vec4u,                                       // mode, holes, longest path, parts (bits: 1 sun, 2 sky, 4 flames, 8 more than one scatter)
  holes: array<vec4f, 8>,
};
struct Tri { a: vec4f, e1: vec4f, e2: vec4f, col: vec4f, emit: vec4f }; // a.w: 1 = cannot be holed
@group(0) @binding(0) var<uniform> U: RU;
@group(0) @binding(1) var<storage, read> nodes: array<vec4f>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var vol: texture_3d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var<storage, read_write> acc: array<vec4f>;
@group(0) @binding(6) var<storage, read> points: array<vec4f>; // mode 2: position, normal of each point to light
const PI = 3.14159265359;

var<private> rs: u32;
fn rnd() -> f32 {
  rs = rs * 747796405u + 2891336453u;
  var x = ((rs >> ((rs >> 28u) + 4u)) ^ rs) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x >> 8u) * (1.0 / 16777216.0);
}
// The same flame colours and sky as the modules. Sky, sun and glow colours are irradiance (pi times radiance), as in the kit.
fn flame(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.65, 0.055, 0.005); let c1 = vec3f(1.30, 0.28, 0.022);
  let c2 = vec3f(1.70, 0.80, 0.14);   let c3 = vec3f(2.15, 1.72, 1.05);
  if (t < 0.35) { return mix(c0, c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, c3, (t - 0.72) / 0.28);
}
fn furnace() -> bool { return (U.cfg2.w & 16u) != 0u; } // test: sky of 1 everywhere, nothing absorbs, so every answer must be 1
fn sky(d: vec3f) -> vec3f {
  if (furnace()) { return vec3f(1.0); }
  let up = mix(U.skyBot.rgb * 1.15 + U.skyTop.rgb * 0.35, U.skyTop.rgb, pow(clamp(d.y, 0.0, 1.0), 0.55));
  if (d.y < 0.0) { return mix(up, U.skyBot.rgb * 0.65, clamp(-d.y * 3.0, 0.0, 1.0)) / PI; }
  return (up + U.sunCol.rgb * (pow(max(dot(d, U.sun.xyz), 0.0), 16.0) * 0.18)) / PI;
}
fn holed(p: vec3f) -> bool {
  let jag = 0.24 * sin(p.x * 2.9 + p.y * 3.7) * cos(p.z * 2.5 - p.y * 2.1);
  for (var i = 0u; i < U.cfg2.y; i++) {
    let d = p - U.holes[i].xyz; let r = max(0.0, U.holes[i].w + jag);
    if (dot(d, d) < r * r) { return true; }
  }
  return false;
}
struct Hit { t: f32, id: i32 };
fn shoot(ro: vec3f, rd: vec3f, far: f32, anyHit: bool) -> Hit {
  let inv = 1.0 / select(rd, vec3f(1e-9), abs(rd) < vec3f(1e-9));
  var best = Hit(far, -1);
  var stack: array<u32, 40>;
  var sp = 1; stack[0] = 0u;
  while (sp > 0) {
    sp--;
    let n = stack[sp];
    let l = nodes[n * 2u]; let h = nodes[n * 2u + 1u];
    let t0 = (l.xyz - ro) * inv; let t1 = (h.xyz - ro) * inv;
    let a = min(t0, t1); let b = max(t0, t1);
    if (max(max(a.x, a.y), max(a.z, 0.0)) > min(min(b.x, b.y), min(b.z, best.t))) { continue; }
    let first = u32(l.w); let cnt = u32(h.w);
    if (cnt == 0u) { stack[sp] = first; stack[sp + 1] = first + 1u; sp += 2; continue; }
    for (var i = first; i < first + cnt; i++) {
      let T = tris[i];
      let pv = cross(rd, T.e2.xyz); let det = dot(T.e1.xyz, pv);
      if (abs(det) < 1e-12) { continue; }
      let s = ro - T.a.xyz; let u = dot(s, pv) / det;
      let q = cross(s, T.e1.xyz); let v = dot(rd, q) / det;
      let t = dot(T.e2.xyz, q) / det;
      if (u < 0.0 || v < 0.0 || u + v > 1.0 || t < 1e-4 || t >= best.t) { continue; }
      if (T.a.w < 0.5 && holed(ro + rd * t)) { continue; }
      best = Hit(t, i32(i));
      if (anyHit) { return best; }
    }
  }
  return best;
}
fn span(ro: vec3f, rd: vec3f) -> vec2f {
  let inv = 1.0 / select(rd, vec3f(1e-9), abs(rd) < vec3f(1e-9));
  let a = (U.bMin.xyz - ro) * inv; let b = (U.bMax.xyz - ro) * inv;
  let l = min(a, b); let h = max(a, b);
  return vec2f(max(max(l.x, l.y), max(l.z, 0.0)), min(h.x, min(h.y, h.z)));
}
fn smoke(p: vec3f) -> vec4f { return textureSampleLevel(vol, samp, (p - U.bMin.xyz) / (U.bMax.xyz - U.bMin.xyz), 0.0); }

fn sunAt(p: vec3f) -> f32 {
  if ((U.cfg2.w & 1u) == 0u) { return 0.0; }
  if (shoot(p, U.sun.xyz, 100.0, true).id >= 0) { return 0.0; }
  if (U.bMin.w < 0.5) { return 1.0; }
  let s = span(p, U.sun.xyz);
  var T = 1.0; var t = s.x;
  for (var i = 0; i < 4000; i++) { // ratio tracking
    t -= log(1.0 - rnd()) / U.sun.w;
    if (t >= s.y) { break; }
    T *= 1.0 - smoke(p + U.sun.xyz * t).r / U.sun.w;
    if (T < 0.02) { if (rnd() < 0.5) { return 0.0; } T *= 2.0; }
  }
  return T;
}
fn frame(n: vec3f, v: vec3f) -> vec3f {
  let r = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
  let x = normalize(cross(n, r));
  return x * v.x + cross(n, x) * v.y + n * v.z;
}
fn phase(c: f32) -> f32 { let g = U.sunCol.w; let d = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (4.0 * PI * d * sqrt(d)); }

// first: 0 = everything; 1 = no flames on the first stretch; 2 = only what the smoke before the first surface sends
fn path(ro0: vec3f, rd0: vec3f, first: u32) -> vec3f {
  var ro = ro0; var rd = rd0;
  var L = vec3f(0.0); var thr = vec3f(1.0);
  var scattered = false;
  for (var k = 0u; k < U.cfg2.z; k++) {
    let h = shoot(ro, rd, 200.0, false);
    var hitSmoke = false;
    if (U.bMin.w > 0.5) {
      let s = span(ro, rd);
      let end = min(s.y, h.t);
      var t = s.x;
      for (var i = 0; i < 4000; i++) { // delta tracking
        t -= log(1.0 - rnd()) / U.sun.w;
        if (t >= end) { break; }
        let p = ro + rd * t;
        let v = smoke(p);
        if (v.a > 1e-4 && (U.cfg2.w & 4u) != 0u && !(k == 0u && first == 1u)) { L += thr * flame(v.b) * (v.a / U.sun.w); }
        if (rnd() < v.r / U.sun.w) {
          if (!furnace()) { thr *= v.g; }
          L += thr * U.sunCol.rgb * (phase(dot(U.sun.xyz, rd)) * sunAt(p));
          let g = U.sunCol.w; let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * rnd());
          let c = clamp((1.0 + g * g - q * q) / (2.0 * g), -1.0, 1.0);
          let f = 2.0 * PI * rnd(); let sn = sqrt(max(0.0, 1.0 - c * c));
          rd = normalize(frame(rd, vec3f(sn * cos(f), sn * sin(f), c)));
          ro = p; hitSmoke = true; scattered = true;
          break;
        }
      }
    }
    if (hitSmoke) { if ((U.cfg2.w & 8u) == 0u) { break; } }
    else {
      if (first == 2u && !scattered) { break; }
      if (h.id < 0) { if ((U.cfg2.w & 2u) != 0u) { L += thr * sky(rd); } break; }
      let T = tris[h.id];
      var n = normalize(cross(T.e1.xyz, T.e2.xyz));
      if (dot(n, rd) > 0.0) { n = -n; }
      let p = ro + rd * h.t + n * 0.002;
      if (!furnace()) { L += thr * T.emit.rgb / PI; thr *= T.col.rgb; }
      let nl = dot(n, U.sun.xyz);
      if (nl > 0.0) { L += thr * U.sunCol.rgb * (nl / PI * sunAt(p)); }
      let r = sqrt(rnd()); let f = 2.0 * PI * rnd();
      rd = normalize(frame(n, vec3f(r * cos(f), r * sin(f), sqrt(max(0.0, 1.0 - r * r)))));
      ro = p;
    }
    if (k > 3u) { let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 0.95); if (rnd() > q) { break; } thr /= q; }
  }
  return L;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.cfg.x || g.y >= U.cfg.y) { return; }
  let id = g.y * U.cfg.x + g.x;
  rs = id * 1973u + U.cfg.z * 26699u + 9277u; rnd(); rs ^= id * 2654435761u; rnd();
  let ndc = vec2f((f32(g.x) + 0.5) / f32(U.cfg.x) * 2.0 - 1.0, 1.0 - (f32(g.y) + 0.5) / f32(U.cfg.y) * 2.0);
  let rd = normalize(U.fwd.xyz + U.right.xyz * (ndc.x * U.right.w * U.fwd.w) + U.up.xyz * (ndc.y * U.fwd.w));
  var sum = vec3f(0.0);
  var on = 1.0;
  if (U.cfg2.x == 0u) {
    for (var i = 0u; i < U.cfg.w; i++) { sum += path(U.cam.xyz, rd, 2u); }
  } else {
    var n: vec3f; var p: vec3f;
    if (U.cfg2.x == 2u) {
      if (id * 2u + 1u >= arrayLength(&points)) { return; }
      n = points[id * 2u + 1u].xyz; p = points[id * 2u].xyz + n * 0.002;
      // inside something: the first thing seen along the normal is the back of a surface
      let h = shoot(p, n, 200.0, false);
      if (h.id >= 0 && dot(cross(tris[h.id].e1.xyz, tris[h.id].e2.xyz), n) > 0.0) { on = 0.0; }
    } else {
      let h = shoot(U.cam.xyz, rd, 200.0, false);
      if (h.id < 0) { on = 0.0; }
      else {
        let T = tris[h.id];
        n = normalize(cross(T.e1.xyz, T.e2.xyz));
        if (dot(n, rd) > 0.0) { n = -n; }
        p = U.cam.xyz + rd * h.t + n * 0.002;
      }
    }
    if (on > 0.5) {
      for (var i = 0u; i < U.cfg.w; i++) {
        let r = sqrt(rnd()); let f = 2.0 * PI * rnd();
        sum += path(p, normalize(frame(n, vec3f(r * cos(f), r * sin(f), sqrt(max(0.0, 1.0 - r * r))))), 1u);
      }
    }
  }
  acc[id] += vec4f(sum / f32(U.cfg.w), on);
}
`;
const WGSL_MAX = /* wgsl */`
@group(0) @binding(0) var vol: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> m: atomic<u32>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) g: vec3u) {
  atomicMax(&m, u32(ceil(textureLoad(vol, g, 0).r * 1000.0)));
}`;
const WGSL_READ = /* wgsl */`
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let d = textureDimensions(t); if (all(g.xy < d)) { o[g.y * d.x + g.x] = textureLoad(t, g.xy, 0); }
}`;

export class KitReference {
  constructor(device, mesh) { this.device = device; this.mesh = mesh; }

  async init() {
    const mk = async (code) => this.device.createComputePipelineAsync({ layout: 'auto', compute: { module: this.device.createShaderModule({ code }), entryPoint: 'main' } });
    [this.pipe, this.pipeMax, this.pipeRead] = await Promise.all([mk(WGSL), mk(WGSL_MAX), mk(WGSL_READ)]);
    return this;
  }

  async _read(buf, bytes) {
    const d = this.device;
    const r = d.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = d.createCommandEncoder(); e.copyBufferToBuffer(buf, 0, r, 0, bytes); d.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ); const out = r.getMappedRange().slice(0); r.destroy();
    return out;
  }

  /** Copies an rgba16float texture back as floats. */
  async readTexture(view, w, h) {
    const d = this.device;
    const b = d.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const e = d.createCommandEncoder(); const p = e.beginComputePass();
    p.setPipeline(this.pipeRead);
    p.setBindGroup(0, d.createBindGroup({ layout: this.pipeRead.getBindGroupLayout(0), entries: [{ binding: 0, resource: view }, { binding: 1, resource: { buffer: b } }] }));
    p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); p.end(); d.queue.submit([e.finish()]);
    const out = new Float32Array(await this._read(b, w * h * 16)); b.destroy();
    return out;
  }

  /** Copies floats back from a buffer made with COPY_SRC. */
  async readBuffer(buf) { return new Float32Array(await this._read(buf, buf.size)); }

  /**
   * mode 'smoke', 'surface' or 'points' (w * h points as position, 0, normal, 0; alpha 0 marks one inside a solid). Returns { mean, half: [A, B] } as rgba floats; the two halves use separate
   * random numbers, so half their difference is the noise left in the mean.
   */
  async render({ mode, w, h, cam, sun, crates, holes, medium, g = 0.65, boundsMin, boundsMax, smokeOn = true, paths = 1024, perPass = 4, parts = 15, maxLen = 64, points = null }) {
    const d = this.device, M = this.mesh;
    // triangles: the static mesh plus the crates where they are now
    const P = [], C = [], E = [], fixed = [];
    for (let i = 0; i < M.indices.length; i += 3) {
      for (let k = 0; k < 3; k++) { const v = M.indices[i + k] * 3; P.push(M.positions[v], M.positions[v + 1], M.positions[v + 2]); }
      const v = M.indices[i] * 3; C.push(M.colors[v], M.colors[v + 1], M.colors[v + 2]); E.push(0, 0, 0); fixed.push(0);
    }
    for (const b of crates) {
      const pt = s => [0, 1, 2].map(a => b.center[a] + b.axes[0][a] * s[0] * b.halfExtents[0] + b.axes[1][a] * s[1] * b.halfExtents[1] + b.axes[2][a] * s[2] * b.halfExtents[2]);
      for (let a = 0; a < 3; a++) for (const sg of [-1, 1]) {
        const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => { const s = [0, 0, 0]; s[a] = sg; s[(a + 1) % 3] = u; s[(a + 2) % 3] = v; return pt(s); });
        for (const t of [[0, 1, 2], [0, 2, 3]]) { for (const k of t) P.push(...q[k]); C.push(...b.color); E.push(...(b.emissive || [0, 0, 0])); fixed.push(1); }
      }
    }
    const n = fixed.length, bvh = buildBvh(P, n);
    const T = new Float32Array(n * 20);
    for (let i = 0; i < n; i++) {
      const s = bvh.order[i];
      for (let a = 0; a < 3; a++) {
        T[i * 20 + a] = P[s * 9 + a]; T[i * 20 + 4 + a] = P[s * 9 + 3 + a] - P[s * 9 + a]; T[i * 20 + 8 + a] = P[s * 9 + 6 + a] - P[s * 9 + a];
        T[i * 20 + 12 + a] = C[s * 3 + a]; T[i * 20 + 16 + a] = E[s * 3 + a];
      }
      T[i * 20 + 3] = fixed[s];
    }
    const mkBuf = (data, usage) => { const b = d.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(b, 0, data); return b; };
    const nb = mkBuf(bvh.nodes, GPUBufferUsage.STORAGE), tb = mkBuf(T, GPUBufferUsage.STORAGE);
    // densest smoke
    const mb = d.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    { const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(this.pipeMax);
      p.setBindGroup(0, d.createBindGroup({ layout: this.pipeMax.getBindGroupLayout(0), entries: [{ binding: 0, resource: medium.volFieldView }, { binding: 1, resource: { buffer: mb } }] }));
      p.dispatchWorkgroups(32, 16, 32); p.end(); d.queue.submit([e.finish()]); }
    const densest = Math.max(new Uint32Array(await this._read(mb, 4))[0] / 1000 * 1.001, 0.4); // at least one test every 2.5 m, for flames without smoke
    const U = new ArrayBuffer(12 * 16 + 8 * 16), uf = new Float32Array(U), uu = new Uint32Array(U);
    uf.set([...cam.position, 0, ...cam.forward, Math.tan(cam.fovY / 2), ...cam.right, cam.aspect, ...cam.up, 0,
      ...sun.sunDir, densest, ...sun.sunColor, g, ...sun.skyColor, 0, ...sun.skyBottom, 0, ...boundsMin, smokeOn ? 1 : 0, ...boundsMax, 0]);
    uu.set([w, h, 0, perPass, mode === 'smoke' ? 0 : mode === 'points' ? 2 : 1, holes.length, maxLen, parts], 40);
    holes.forEach((b, i) => uf.set([...b.center, b.radius], 48 + i * 4));
    const ub = d.createBuffer({ size: U.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const pb = mkBuf(points || new Float32Array(8), GPUBufferUsage.STORAGE);
    const half = [];
    const passes = Math.ceil(paths / perPass / 2);
    for (let part = 0; part < 2; part++) {
      const ab = d.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const bg = d.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: ub } }, { binding: 1, resource: { buffer: nb } }, { binding: 2, resource: { buffer: tb } },
        { binding: 3, resource: medium.volFieldView }, { binding: 4, resource: medium.sampler }, { binding: 5, resource: { buffer: ab } },
        { binding: 6, resource: { buffer: pb } }] });
      for (let k = 0; k < passes; k++) {
        uu[42] = part * passes + k; d.queue.writeBuffer(ub, 0, U);
        const e = d.createCommandEncoder(), p = e.beginComputePass();
        p.setPipeline(this.pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); p.end();
        d.queue.submit([e.finish()]);
        await d.queue.onSubmittedWorkDone();
      }
      const a = new Float32Array(await this._read(ab, w * h * 16)); ab.destroy();
      for (let i = 0; i < a.length; i++) a[i] /= passes;
      half.push(a);
    }
    for (const b of [nb, tb, mb, ub, pb]) b.destroy();
    return { half, mean: half[0].map((x, i) => 0.5 * (x + half[1][i])), densest, tris: n };
  }
}
