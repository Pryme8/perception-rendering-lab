// Every pass of the shared-cells room. Light rays, smoke and water read the surface from the same two buffers, head and slots.
import { gridWGSL, traceWGSL } from './shared-cells.js';

/** Resource kinds: name -> [WGSL declaration, layout entry]. */
const ro = t => [`var<storage, read> $: ${t};`, { buffer: { type: 'read-only-storage' } }], rw = t => [`var<storage, read_write> $: ${t};`, { buffer: { type: 'storage' } }];
export const RES = {
  U: ['var<uniform> $: Un;', { buffer: { type: 'uniform' } }], head: ro('array<u32>'), slots: ro('array<vec2u>'), headP: ro('array<u32>'), vox: rw('array<u32>'), voxR: ro('array<u32>'), tris: ro('array<Tri>'),
  radOld: ro('array<vec4u>'), radCarry: rw('array<vec4u>'), radIn: ro('array<vec4u>'), radNew: rw('array<vec4u>'), rad: ro('array<vec4u>'), face: rw('array<u32>'), open: ro('array<u32>'),
  velIn: ro('array<vec4f>'), velOut: rw('array<vec4f>'), div: rw('array<f32>'), divR: ro('array<f32>'), pr: rw('array<f32>'), prR: ro('array<f32>'), dIn: ro('array<f32>'), dOut: rw('array<f32>'),
  acc: rw('array<atomic<i32>>'), accR: ro('array<i32>'), cnt: rw('array<atomic<u32>>'), cntR: ro('array<u32>'), pos: rw('array<vec4f>'), pvel: rw('array<vec4f>'), posR: ro('array<vec4f>'), pvelR: ro('array<vec4f>'), velOld: ro('array<vec4f>'),
  boxes: ro('array<Box>'), pts: ro('array<vec4f>'), res: rw('array<vec4f>'),
  smp: ['var $: sampler;', { sampler: {} }], airT: ['var $: texture_3d<f32>;', { texture: { viewDimension: '3d' } }], ambT: ['var $: texture_3d<f32>;', { texture: { viewDimension: '3d' } }],
  airO: ['var $: texture_storage_3d<rgba16float, write>;', { storageTexture: { format: 'rgba16float', viewDimension: '3d' } }], ambO: ['var $: texture_storage_3d<rgba16float, write>;', { storageTexture: { format: 'rgba16float', viewDimension: '3d' } }],
  ...Object.fromEntries(['gCol', 'gNrm', 'irrT', 'hdrT', 'wRaw', 'wSm'].map(k => [k, ['var $: texture_2d<f32>;', { texture: { sampleType: 'unfilterable-float' } }]])),
  ...Object.fromEntries(['irrO', 'hdrO'].map(k => [k, ['var $: texture_storage_2d<rgba16float, write>;', { storageTexture: { format: 'rgba16float' } }]])), wO: ['var $: texture_storage_2d<rgba16float, write>;', { storageTexture: { format: 'rgba16float' } }],
};
const COMMON = g => gridWGSL(g) + /* wgsl */`
struct Un { cam: vec4f, right: vec4f, up: vec4f, fwd: vec4f, sun: vec4f, sunE: vec4f, sky: vec4f, src: vec4f, size: vec4f, opt: vec4f, sim: vec4f, view: vec4f };
// cam.w focal scale, right.w aspect, sun.w frame, sunE.w blend limit, sky.w exposure, src.w smoke rate, size: w h particles maxVoxels, opt: smoke water mode count, sim: dt gravity lift ext, view: hidden walls
struct Tri { a: vec4f, b: vec4f, c: vec4f }; struct Box { c: vec4f, x: vec4f, y: vec4f, z: vec4f, col: vec4f };
const PI = 3.14159265; var<private> seed: u32;
fn rnd() -> f32 { seed = seed * 747796405u + 2891336453u; let w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u; return f32((w >> 22u) ^ w) / 4294967296.0; }
fn seedOf(a: u32, b: u32) { seed = a * 1973u + b * 9277u + 26699u; seed = (seed ^ 61u) ^ (seed >> 16u); seed *= 9u; seed = seed ^ (seed >> 4u); seed *= 0x27d4eb2du; seed = seed ^ (seed >> 15u); }
fn cosDir(n: vec3f) -> vec3f { let z = 1.0 - 2.0 * rnd(); let a = 2.0 * PI * rnd(); let r = sqrt(max(0.0, 1.0 - z * z)); return normalize(n * 1.0001 + vec3f(r * cos(a), r * sin(a), z)); }
fn sphDir() -> vec3f { let z = 1.0 - 2.0 * rnd(); let a = 2.0 * PI * rnd(); let r = sqrt(max(0.0, 1.0 - z * z)); return vec3f(r * cos(a), r * sin(a), z); }
fn packL(c0: vec3f) -> u32 { let c = clamp(c0, vec3f(0.0), vec3f(65000.0)); let m = max(c.x, max(c.y, max(c.z, 1.6e-5))); let e = max(-15.0, floor(log2(m))) + 16.0; let s = exp2(e - 24.0); let q = min(vec3u(floor(c / s + 0.5)), vec3u(511u)); return q.x | (q.y << 9u) | (q.z << 18u) | (u32(e) << 27u); }
fn unpackL(p: u32) -> vec3f { return vec3f(vec3u(p, p >> 9u, p >> 18u) & vec3u(511u)) * exp2(f32(p >> 27u) - 24.0); }
fn ci(c: vec3i) -> u32 { return u32((c.z * GD.y + c.y) * GD.x + c.x); }
fn unVox(v: u32) -> vec3i { return vec3i(vec3u(v, v >> 10u, v >> 20u) & vec3u(1023u)); }
fn gridUv(p: vec3f) -> vec3f { return (p - GMIN) / (vec3f(GD) * VS); }
fn E(a: u32) -> vec3i { return select(select(vec3i(0, 0, 1), vec3i(0, 1, 0), a == 1u), vec3i(1, 0, 0), a == 0u); }
fn colOf(w: u32) -> vec3f { let c = vec3f(vec3u(w, w >> 8u, w >> 16u) & vec3u(255u)) / 255.0; return c * c; }
fn midOf(w: u32) -> vec3f { var m = vec3f(0.0); var n = 0.0; for (var o = 0u; o < 8u; o++) { if (((w >> (24u + o)) & 1u) != 0u) { m += vec3f(f32(o & 1u), f32((o >> 1u) & 1u), f32(o >> 2u)) - 0.5; n += 1.0; } } let p = pieceOf(w); let q = m / max(n, 1.0) * 0.5 * VS; return q - p.xyz * (dot(p.xyz, q) - p.w); }
`;
const SKY = `fn skyL(d: vec3f) -> vec3f { return U.sky.xyz * (0.55 + 0.45 * max(d.y, 0.0)) * select(0.25, 1.0, d.y > -0.02); }\n`;
// light at a surface point from the pieces round it that lie in the same plane
const IRR = /* wgsl */`fn irr(p: vec3f, n: vec3f) -> vec3f { let c = vec3i(floor((p - GMIN) * IVS)); var s = vec3f(0.0); var ws = 0.0;
  for (var z = -1; z < 2; z++) { for (var y = -1; y < 2; y++) { for (var x = -1; x < 2; x++) { let v = c + vec3i(x, y, z); if (!inGrid(v)) { continue; } let r = rankOf(v); if (r < 0) { continue; } let cc = centreOf(v);
    for (var k = 0u; k < 4u; k++) { let i = u32(r) * 4u + k; let w = slots[i].x; if (w == 0u) { break; } let e = rad[i]; if ((e.w >> 31u) == 1u) { continue; } let q = pieceOf(w); let d = dot(q.xyz, n); if (d < 0.85 || abs(dot(p - cc, q.xyz) - q.w) > 0.35 * CL) { continue; }
      let o = (p - cc - midOf(w)) * IVS; let u = max(vec3f(0.0), 1.45 - abs(o)); let ww = u.x * u.y * u.z * d + 1e-5; s += ww * unpackL(e.x); ws += ww; } } } }
  return s / max(ws, 1e-9); }\n`;

/** The list of passes: [resources, code, workgroup size or null]. Names are the entry points. */
export function kernels(g, { cubes = false } = {}) {
  const T = traceWGSL('head', 'slots', cubes), bias = cubes ? '1.02 * VS.x' : '0.006', tMin = cubes ? '0.0' : '0.004', K = {};
  K.list = [['head', 'vox', 'U'], T.split('fn octTouch')[0] + `@compute @workgroup_size(64) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
    let c = vec3i(w * 4u + vec3u(l & 3u, (l >> 2u) & 3u, l >> 4u)); let r = rankOf(c); if (r >= 0 && r < i32(U.size.w)) { vox[r] = u32(c.x) | (u32(c.y) << 10u) | (u32(c.z) << 20u); } }`];
  // last frame's light, found again by place and plane
  K.carry = [['head', 'slots', 'headP', 'voxR', 'radOld', 'radCarry', 'U'], T.split('fn octTouch')[0].replace('struct Hit { t: f32, slot: i32, front: bool, n: vec3f };', '').replaceAll('head[', 'headP[').replace('rankOf', 'rankP') + `
  fn find(c: vec3i, at: vec3i, me: vec4f, far: f32) -> vec2f { var best = vec2f(-1.0, 1e9); if (!inGrid(c)) { return best; } let r = rankP(c); if (r < 0) { return best; } let sh = vec3f(at - c) * VS;
    for (var k = 0u; k < 4u; k++) { let e = radOld[u32(r) * 4u + k]; if (e.z == 0u) { break; } let p = pieceOf(e.z); let d = dot(p.xyz, me.xyz); let h = abs(p.w - dot(sh, me.xyz) - me.w); if (d > 0.9 && h < 0.5 * CL && (e.w >> 31u) == 0u) { let s = h / CL + 4.0 * (1.0 - d) + far; if (s < best.y) { best = vec2f(f32(u32(r) * 4u + k), s); } } } return best; }
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x >= arrayLength(&voxR)) { return; } let c = unVox(voxR[id.x]);
    for (var k = 0u; k < 4u; k++) { let i = id.x * 4u + k; let w = slots[i].x; if (w == 0u) { radCarry[i] = vec4u(0u); continue; } let me = pieceOf(w); var b = find(c, c, me, 0.0); let own = b.x >= 0.0;
      if (!own) { for (var q = 0; q < 27; q++) { let o = vec3i(q % 3, (q / 3) % 3, q / 9) - 1; let t = find(c + o, c, me, length(vec3f(o))); if (t.y < b.y) { b = t; } } }
      if (b.x < 0.0) { radCarry[i] = vec4u(0u, 0u, w, 0u); } else { let e = radOld[u32(b.x)]; radCarry[i] = vec4u(e.x, e.y, w, select(min(e.w, 3u), e.w, own)); } } }`];
  K.light = [['head', 'slots', 'voxR', 'radIn', 'radNew', 'U', 'ambT', 'smp'], SKY + T + `const RAYS = 8;
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x >= arrayLength(&voxR)) { return; } let cc = centreOf(unVox(voxR[id.x]));
    for (var k = 0u; k < 4u; k++) { let i = id.x * 4u + k; let w = slots[i]; let old = radIn[i]; if (w.x == 0u) { radNew[i] = vec4u(0u); continue; } let n = pieceOf(w.x).xyz; let p = cc + midOf(w.x); seedOf(i, u32(U.sun.w)); var L = vec3f(0.0); var back = 0;
      for (var r = 0; r < RAYS; r++) { let d = cosDir(n); let h = trace(p + n * ${bias}, d, ${tMin}, 40.0); if (h.slot < 0) { L += skyL(d); } else if (h.front) { L += unpackL(radIn[h.slot].y); } else { back++; } }
      let num = f32(old.w & 0xffffu); let a = max(1.0 / (num + 1.0), U.sunE.w); let G = mix(unpackL(old.x), L / f32(RAYS), a); let nl = dot(n, U.sun.xyz); var s = 0.0;
      if (nl > 0.0) { for (var q = 0; q < 2; q++) { let j = (vec3f(rnd(), rnd(), rnd()) - 0.5) * 0.8 * VS; if (trace(p + n * ${bias} + (j - n * dot(n, j)), U.sun.xyz, ${tMin}, 40.0).slot < 0) { s += 0.5; } } s *= nl * textureSampleLevel(ambT, smp, gridUv(p + n * 0.1), 0.0).a; }
      let prev = unpackL(old.y); let now = colOf(w.y) * (G + U.sunE.xyz * s / PI); radNew[i] = vec4u(packL(G), packL(mix(prev, now, max(a, 0.35))), w.x, u32(min(num + 1.0, 4000.0)) | select(0u, 0x80000000u, back == RAYS)); } }`];
  // how much of each cell face is open: 16 short segments between neighbouring cell centres
  K.face = [['head', 'slots', 'face', 'U'], T + `@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let rc = rankOf(c); var out = 0u;
    for (var a = 0u; a < 3u; a++) { let b = c - E(a); if (!inGrid(b)) { out |= 255u << (a * 8u); continue; } let rb = rankOf(b); if (rc < 0 && rb < 0) { out |= 255u << (a * 8u); continue; }
      let d = vec3f(E(a)); let e1 = vec3f(E((a + 1u) % 3u)) * VS; let e2 = vec3f(E((a + 2u) % 3u)) * VS; let o = centreOf(b); let l = dot(VS, d); var n = 0u; var solid = 0u;
      for (var s = 0u; s < 16u; s++) { let q = o + e1 * ((f32(s & 3u) + 0.5) / 4.0 - 0.5) + e2 * ((f32(s >> 2u) + 0.5) / 4.0 - 0.5);
        if (rb >= 0 && hitVoxel(b, rb, q, d + 1e-5, 0.0, l).slot >= 0) { continue; } if (rc >= 0 && hitVoxel(c, rc, q, d + 1e-5, 0.0, l).slot >= 0) { continue; }
        let h = trace(q + d * (0.5 * l), normalize(vec3f(0.31, 0.87, 0.38)), 0.0, 6.0); if (h.slot >= 0 && !h.front) { solid++; continue; } n++; }
      out |= ((n * 255u) / 16u) << (a * 8u); if (solid > 8u) { out |= 1u << (24u + a); } }
    face[ci(c)] = out; }`];
  if (cubes) K.face[1] = T.split('fn octTouch')[0] + `@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let s = rankOf(c) >= 0; var out = 0u; for (var a = 0u; a < 3u; a++) { let b = c - E(a); if (!inGrid(b) || (!s && rankOf(b) < 0)) { out |= 255u << (a * 8u); } } face[ci(c)] = out; }`;
  const OPEN = `fn A(c: vec3i, a: u32) -> f32 { if (c[a] < 0 || c[a] > GD[a]) { return 1.0; } var q = c; if (c[a] == GD[a]) { return 1.0; } return f32((open[ci(q)] >> (a * 8u)) & 255u) / 255.0; }\n`;
  const SAMP = (v, valid) => `fn samp(p: vec3f, a: u32) -> f32 { var q = p - 0.5; q[a] += 0.5; let b = vec3i(floor(q)); let f = q - floor(q); var s = 0.0; var w = 0.0;
    for (var i = 0; i < 8; i++) { let o = vec3i(i & 1, (i >> 1u) & 1, i >> 2u); let c = clamp(b + o, vec3i(0), GD - 1); let ww = mix(1.0 - f, f, vec3f(o)); let k = ww.x * ww.y * ww.z; let e = ci(c); ${valid ? `if (((u32(velOld[e].w) >> a) & 1u) == 0u) { continue; } ` : ''}s += k * ${v}[e][a]; w += k; } ${valid ? 'return select(0.0, s / w, w > 1e-4);' : 'return s;'} }\n`;
  K.airMove = [['velIn', 'velOut', 'open', 'dIn', 'U'], OPEN + SAMP('velIn') + `fn vat(p: vec3f) -> vec3f { return vec3f(samp(p, 0u), samp(p, 1u), samp(p, 2u)); }
  @compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let h = U.sim.x * IVS.x; var v = vec3f(0.0); let i = ci(c); seedOf(i, u32(U.sun.w));
    for (var a = 0u; a < 3u; a++) { if (A(c, a) == 0.0) { continue; } var p = vec3f(c) + 0.5; p[a] -= 0.5; let m = p - 0.5 * h * vat(p); v[a] = samp(p - h * vat(m), a) * 0.9985; let b = c - E(a); if (!inGrid(b)) { continue; } let d = 0.5 * (dIn[i] + dIn[ci(b)]);
      if (a == 1u) { v.y += U.sim.x * U.sim.z * d; } v[a] += (rnd() - 0.5) * min(d, 1.0) * 0.12; }
    velOut[i] = vec4f(clamp(v, vec3f(-1.9), vec3f(1.9)), 0.0); }`];
  const project = (liquid, P) => {
    const L = liquid ? 'cntR[ci(c)] > 0u' : 'true', R = liquid ? ['cntR'] : [];
    K[P + 'Div'] = [['velIn', 'open', 'div', 'U', ...R], OPEN + `fn V(c: vec3i, a: u32) -> f32 { if (c[a] >= GD[a]) { var q = c; q[a] = GD[a] - 1; return velIn[ci(q)][a]; } return velIn[ci(c)][a]; }
    @compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); var d = 0.0; if (${L}) { for (var a = 0u; a < 3u; a++) { let e = c + E(a); d += A(e, a) * V(e, a) - A(c, a) * V(c, a); } ${liquid ? 'd -= 0.12 * VS.x / U.sim.x * clamp(f32(cntR[ci(c)]) / 8.0 - 1.5, 0.0, 1.0);' : ''} } div[ci(c)] = d; }`];
    for (const col of [0, 1]) K[P + 'Relax' + col] = [['divR', 'open', 'pr', 'U', ...R], OPEN + `@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); if (((c.x + c.y + c.z) & 1) != ${col}) { return; } let i = ci(c); if (!(${L})) { pr[i] = 0.0; return; } var s = 0.0; var w = 0.0;
      for (var a = 0u; a < 3u; a++) { let e = E(a); let A0 = A(c, a); let A1 = A(c + e, a); w += A0 + A1; if (A0 > 0.0 && c[a] > 0) { s += A0 * pr[ci(c - e)]; } if (A1 > 0.0 && c[a] + 1 < GD[a]) { s += A1 * pr[ci(c + e)]; } }
      if (w > 0.0) { pr[i] = mix(pr[i], (s - divR[i]) / w, 1.75); } else { pr[i] = 0.0; } }`];
    K[P + 'Proj'] = [['velOut', 'open', 'prR', 'U', ...R], OPEN + `fn wet(c: vec3i) -> bool { return inGrid(c) && ${L}; } @compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let i = ci(c); var v = velOut[i];
      for (var a = 0u; a < 3u; a++) { let b = c - E(a); if (A(c, a) == 0.0) { v[a] = 0.0; continue; } if (!wet(c) && !wet(b)) { continue; } var q = 0.0; if (inGrid(b)) { q = prR[ci(b)]; } v[a] -= prR[i] - q; }
      velOut[i] = ${liquid ? 'v' : 'vec4f(clamp(v.xyz, vec3f(-1.9), vec3f(1.9)), 0.0)'}; }`];
  };
  project(false, 'air'); project(true, 'wat');
  // smoke moves by what crosses each face, so nothing passes a closed face and nothing is lost inside
  K.smoke = [['velIn', 'open', 'dIn', 'dOut', 'U'], OPEN + `fn D(c: vec3i) -> f32 { if (!inGrid(c)) { return 0.0; } return dIn[ci(c)]; }
  fn flux(c: vec3i, a: u32) -> f32 { let o = A(c, a); if (o == 0.0) { return 0.0; } let e = E(a); var u = 0.0; if (c[a] < GD[a]) { u = velIn[ci(c)][a]; } else { u = velIn[ci(c - e)][a]; } let k = u * U.sim.x * IVS.x; let dl = D(c - e); let dr = D(c); let j = dr - dl; var q = 0.0;
    if (k >= 0.0) { let s = dl - D(c - 2 * e); q = dl; if (s * j > 0.0) { q += (1.0 - k) * s * j / (s + j); } } else { let s = D(c + e) - dr; q = dr; if (s * j > 0.0) { q -= (1.0 + k) * s * j / (s + j); } } return o * k * q; }
  @compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let i = ci(c); var d = dIn[i]; for (var a = 0u; a < 3u; a++) { d += flux(c, a) - flux(c + E(a), a); }
    let r = length((centreOf(c) - U.src.xyz) / vec3f(0.24, 0.12, 0.24)); d += U.src.w * U.sim.x * max(0.0, 1.0 - r * r); dOut[i] = max(d, 0.0) * (1.0 - 0.1 * U.sim.x); }`];
  // light in the air: sun through the cells and the smoke, and one ray a cell for the rest
  K.air = [['head', 'slots', 'rad', 'dIn', 'U', 'ambT', 'smp', 'airO', 'ambO'], SKY + T + `@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let p = centreOf(c); seedOf(ci(c), u32(U.sun.w)); let dens = dIn[ci(c)];
    var tr = 0.0; let j = (vec3f(rnd(), rnd(), rnd()) - 0.5) * 0.9 * VS; if (trace(p, U.sun.xyz, 0.0, 40.0).slot < 0) { tr = 1.0; } var od = 0.0; for (var i = 0; i < 20; i++) { let q = vec3i(floor((p + U.sun.xyz * (0.1 + 0.2 * f32(i)) + j - GMIN) * IVS)); if (!inGrid(q)) { break; } od += dIn[ci(q)] * 0.2; } let smoke = exp(-od * U.sim.w);
    let d = sphDir(); let h = trace(p, d, 0.0, 40.0); var L = vec3f(0.0); if (h.slot < 0) { L = skyL(d); } else if (h.front) { L = unpackL(rad[h.slot].y); } let old = textureLoad(ambT, c, 0); let a = max(U.sunE.w * 1.5, 0.03); let amb = select(mix(old.rgb, L, a), L, U.sun.w < 2.0); let st = mix(old.a, smoke, 0.3);
    textureStore(ambO, c, vec4f(amb, select(st, smoke, U.sun.w < 2.0))); textureStore(airO, c, vec4f(amb + U.sunE.xyz * tr * smoke / (4.0 * PI) * 1.3, dens)); }`];
  // water: particles to grid, pressure, grid to particles; walls come from the same pieces
  K.toGrid = [['posR', 'pvelR', 'acc', 'cnt', 'U'], `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x >= u32(U.size.z)) { return; } let p = (posR[id.x].xyz - GMIN) * IVS; let v = pvelR[id.x].xyz; let h = vec3i(floor(p)); if (!inGrid(h)) { return; } atomicAdd(&cnt[ci(h)], 1u);
    for (var a = 0u; a < 3u; a++) { var q = p - 0.5; q[a] += 0.5; let b = vec3i(floor(q)); let f = q - floor(q); for (var i = 0; i < 8; i++) { let o = vec3i(i & 1, (i >> 1u) & 1, i >> 2u); let c = b + o; if (!inGrid(c)) { continue; } let w3 = mix(1.0 - f, f, vec3f(o)); let w = w3.x * w3.y * w3.z; let s = ci(c) * 6u + a * 2u; atomicAdd(&acc[s], i32(w * 65536.0)); atomicAdd(&acc[s + 1u], i32(w * v[a] * 65536.0)); } } }`];
  K.watGrid = [['accR', 'open', 'velOut', 'dOut4', 'U'], OPEN + `@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let i = ci(c); var v = vec3f(0.0); var ok = 0u; for (var a = 0u; a < 3u; a++) { let m = accR[i * 6u + a * 2u]; if (m > 32 && ((open[i] >> (24u + a)) & 1u) == 0u) { v[a] = f32(accR[i * 6u + a * 2u + 1u]) / f32(m); ok |= 1u << a; } }
    dOut4[i] = vec4f(v, f32(ok)); v.y -= U.sim.x * U.sim.y * f32((ok >> 1u) & 1u); for (var a = 0u; a < 3u; a++) { if (A(c, a) == 0.0) { v[a] = 0.0; } } velOut[i] = vec4f(v, f32(ok)); }`];
  K.toParticles = [['head', 'slots', 'velIn', 'velOld', 'pos', 'pvel', 'U'], T.replace(/fn trace\([\s\S]*$/, '') + SAMP('velIn', true) + SAMP('velOld', true).replace('fn samp', 'fn sampO') + `const R = 0.018;
  /** Nearest piece crossed on the way from a to b. */
  fn way(a: vec3f, d: vec3f, l: f32) -> Hit { var best = Hit(l, -1, true, vec3f(0.0)); let lo = vec3i(floor((min(a, a + d * l) - GMIN) * IVS - 0.02)); let hi = vec3i(floor((max(a, a + d * l) - GMIN) * IVS + 0.02));
    for (var z = lo.z; z <= hi.z; z++) { for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) { let c = vec3i(x, y, z); if (!inGrid(c)) { continue; } let r = rankOf(c); if (r < 0) { continue; } let h = hitVoxel(c, r, a, d, -1e-4, best.t); if (h.slot >= 0 && h.front) { best = h; } } } } return best; }
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { let i = id.x; if (i >= u32(U.size.z)) { return; } var p = pos[i].xyz; let g = (p - GMIN) * IVS; let dt = U.sim.x; let nv = vec3f(samp(g, 0u), samp(g, 1u), samp(g, 2u)); let ov = vec3f(sampO(g, 0u), sampO(g, 1u), sampO(g, 2u)); var v = pvel[i].xyz; let was = v;
    v = mix(nv, v + nv - ov, 0.96); let s = length(v); if (s > 5.5) { v *= 5.5 / s; } var left = dt; var mv = mix(nv, v, 0.15); if (length(mv) > 5.5) { mv *= 5.5 / length(mv); }
    for (var b = 0; b < 4 && left > 1e-5; b++) { let l = length(mv) * left; if (l < 1e-6) { break; } let d = mv / length(mv); let h = way(p, d + 1e-6, l + R); if (h.slot < 0) { p += d * l; break; } let go = max(0.0, h.t - R / max(0.15, abs(dot(d, h.n)))); let t = min(go, l); p += d * t; left -= t / max(length(mv), 1e-6); if (go >= l) { break; } mv -= h.n * min(0.0, dot(mv, h.n)); v -= h.n * min(0.0, dot(v, h.n)); }
    // a surface that has moved over the particle, or sits closer than its radius, pushes it back out in front
    for (var q = 0; q < 2; q++) { let c = vec3i(floor((p - GMIN) * IVS)); var push = vec3f(0.0); var bd = 0.09; var near = 1.0; for (var z = -1; z < 2; z++) { for (var y = -1; y < 2; y++) { for (var x = -1; x < 2; x++) { let e = c + vec3i(x, y, z); if (!inGrid(e)) { continue; } let r = rankOf(e); if (r < 0) { continue; } let cc = centreOf(e);
      for (var k = 0u; k < 4u; k++) { let w = slots[u32(r) * 4u + k].x; if (w == 0u) { break; } let n = pieceOf(w); let h = dot(p - cc, n.xyz) - n.w; let near2 = abs(h) - 0.004 * n.y; if (near2 >= bd) { continue; } let f = p - cc - n.xyz * h; if (any(abs(f) > 0.5 * VS + 1e-3) || !onPiece(u32(r) * 4u, k, f)) { continue; } bd = near2; push = n.xyz * (R - h); near = h; } } } }      // the nearest surface decides, so the back of a thin sheet cannot pull a drop through it; between two touching faces the one facing up wins
      if (bd >= 0.09 || near >= R - 1e-5) { break; } let pl = length(push); let n = push / pl; let sh = way(p, n + 1e-6, pl); if (sh.slot >= 0) { p += n * max(0.0, sh.t - 0.006); } else { p += push; } v -= n * min(0.0, dot(v, n)); }
    p = clamp(p, GMIN + 0.01, GMIN + vec3f(GD) * VS - 0.01); let foam = clamp(pos[i].w * 0.985 + 0.02 * max(0.0, length(v - was) - 0.5), 0.0, 1.0); pos[i] = vec4f(p, foam); pvel[i] = vec4f(v, 0.0); }`];
  // pictures
  const RAY = `fn rayOf(px: vec2f) -> vec3f { let q = (px / U.size.xy * 2.0 - 1.0) * vec2f(U.right.w, -1.0) / U.cam.w; return U.fwd.xyz + q.x * U.right.xyz + q.y * U.up.xyz; }\n`;
  K.irr = [['head', 'slots', 'rad', 'gNrm', 'irrO', 'U'], T.split('fn octTouch')[0] + IRR + RAY + `@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) { let q = id.xy * 2u + vec2u(u32(U.sun.w) & 1u, (u32(U.sun.w) >> 1u) & 1u) * 0u; let g = textureLoad(gNrm, q, 0); if (g.w <= 0.0) { textureStore(irrO, id.xy, vec4f(0.0)); return; } let p = U.cam.xyz + rayOf(vec2f(q) + 0.5) * g.w; textureStore(irrO, id.xy, vec4f(irr(p, g.xyz), g.w)); }`];
  K.shade = [['head', 'slots', 'gCol', 'gNrm', 'irrT', 'hdrO', 'U', 'ambT', 'smp'], SKY + T + RAY + `@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) { let q = id.xy; if (any(vec2f(q) >= U.size.xy)) { return; } let g = textureLoad(gNrm, q, 0); let rd = rayOf(vec2f(q) + 0.5); if (g.w <= 0.0) { textureStore(hdrO, q, vec4f(skyL(normalize(rd)) * 0.55, 1e5)); return; }
    let p = U.cam.xyz + rd * g.w; let n = g.xyz; let h = vec2f(q) * 0.5; let b = vec2i(floor(h)); let f = fract(h); var s = vec3f(0.0); var w = 0.0; let lim = vec2i(textureDimensions(irrT)) - 1;
    for (var i = 0; i < 4; i++) { let o = vec2i(i & 1, i >> 1u); let c = min(b + o, lim); let e = textureLoad(irrT, c, 0); let gn = textureLoad(gNrm, min(vec2u(c) * 2u, vec2u(U.size.xy) - 1u), 0); let ww = mix(1.0 - f, f, vec2f(o)); let k = (ww.x * ww.y + 1e-3) * select(0.0, 1.0, dot(gn.xyz, n) > 0.9) * exp(-abs(e.w - g.w) * 12.0) + 1e-7; s += k * e.rgb; w += k; }
    let nl = dot(n, U.sun.xyz); var vis = 0.0; if (nl > 0.0) { if (trace(p + n * 0.012, U.sun.xyz, 0.004, 40.0).slot < 0) { vis = nl * textureSampleLevel(ambT, smp, gridUv(p + n * 0.1), 0.0).a; } }
    let alb = textureLoad(gCol, q, 0).rgb; let m = U.opt.z; let G = s / w; var c = alb * (G + U.sunE.xyz * vis / PI); if (m == 1.0) { c = 0.6 * (G + U.sunE.xyz * vis / PI); }
    if (m == 0.0 && (any(p < vec3f(0.299)) || p.x > 9.301 || p.z > 4.501 || p.y > 3.701)) { c = alb * (0.75 + 0.35 * n.y); }      // outside and cut faces of the shell: flat tone
    if (m == 2.0) { let h2 = trace(U.cam.xyz + rd * max(0.0, g.w - 0.4), normalize(rd), 0.0, 40.0); if (h2.slot >= 0) { let u = u32(h2.slot); let k = f32((u * 2654435761u) >> 24u) / 255.0; c = (0.5 + 0.5 * h2.n) * (0.35 + 0.65 * k) * 1.2; } }
    textureStore(hdrO, q, vec4f(c, g.w)); }`];
  for (const [k, dir, src] of [['smoothX', 'vec2i(1, 0)', 'wRaw'], ['smoothY', 'vec2i(0, 1)', 'wRaw']]) K[k] = [[src, 'wO', 'U'], `@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) { let q = vec2i(id.xy); let c = textureLoad(wRaw, q, 0); if (c.x <= 0.0) { textureStore(wO, q, c); return; } let px = clamp(0.085 * U.cam.w * 0.5 * U.size.y / c.x, 2.0, 22.0); let st = max(1.0, px / 7.0); var s = vec2f(0.0); var w = 0.0;
    for (var i = -7; i <= 7; i++) { let o = q + ${dir} * i32(round(f32(i) * st)); if (any(o < vec2i(0)) || any(vec2f(o) >= U.size.xy)) { continue; } let e = textureLoad(wRaw, o, 0); if (e.x <= 0.0) { continue; } let d = (e.x - c.x) / 0.09; let k = exp(-f32(i * i) / 18.0 - d * d); s += k * e.xy; w += k; } textureStore(wO, q, vec4f(s / w, 0.0, 0.0)); }`];
  // reference: paths among the exact boxes, no cells
  K.reference = [['boxes', 'pts', 'res', 'U'], SKY + `struct BH { t: f32, i: i32, n: vec3f };
  fn castBox(ro: vec3f, rd: vec3f) -> BH { var b = BH(1e9, -1, vec3f(0.0)); for (var i = 0; i < i32(U.opt.w); i++) { let q = boxes[i]; let o = ro - q.c.xyz; let O = vec3f(dot(o, q.x.xyz), dot(o, q.y.xyz), dot(o, q.z.xyz)); let D = vec3f(dot(rd, q.x.xyz), dot(rd, q.y.xyz), dot(rd, q.z.xyz)); let H = vec3f(q.x.w, q.y.w, q.z.w); let iv = 1.0 / select(D, vec3f(1e-9), abs(D) < vec3f(1e-9)); let a = (-H - O) * iv; let c = (H - O) * iv; let lo = min(a, c); let hi = max(a, c); let t0 = max(lo.x, max(lo.y, lo.z)); let t1 = min(hi.x, min(hi.y, hi.z));
      if (t0 < t1 && t0 > 0.0 && t0 < b.t) { b.t = t0; b.i = i; if (t0 == lo.x) { b.n = -sign(D.x) * q.x.xyz; } else if (t0 == lo.y) { b.n = -sign(D.y) * q.y.xyz; } else { b.n = -sign(D.z) * q.z.xyz; } } } return b; }
  fn sunAt(p: vec3f, n: vec3f) -> vec3f { let nl = dot(n, U.sun.xyz); if (nl <= 0.0) { return vec3f(0.0); } if (castBox(p + n * 1e-4, U.sun.xyz).i >= 0) { return vec3f(0.0); } return U.sunE.xyz * nl / PI; }
  @compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x >= arrayLength(&pts) / 2u) { return; } let p0 = pts[id.x * 2u].xyz; let n0 = pts[id.x * 2u + 1u].xyz; seedOf(id.x, u32(U.sun.w)); var s = vec3f(0.0); const N = 16;
    for (var k = 0; k < N; k++) { var p = p0; var n = n0; var T = vec3f(1.0); for (var b = 0; b < 16; b++) { let d = cosDir(n); let h = castBox(p + n * 1e-4, d); if (h.i < 0) { s += T * skyL(d); break; } p = p + n * 1e-4 + d * h.t; n = h.n; T *= boxes[h.i].col.xyz; s += T * sunAt(p, n); } }
    res[id.x * 2u] += vec4f(s / f32(N), 1.0); res[id.x * 2u + 1u] = vec4f(sunAt(p0, n0), 0.0); }`];
  // what the renderer shows at the same points
  K.probe = [['head', 'slots', 'rad', 'pts', 'res', 'U'], SKY + T + IRR + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x >= arrayLength(&pts) / 2u) { return; } let p = pts[id.x * 2u].xyz; let n = pts[id.x * 2u + 1u].xyz; var v = 0.0; let nl = dot(n, U.sun.xyz); if (nl > 0.0) { if (trace(p + n * ${cubes ? '1.02 * VS.x' : '0.012'}, U.sun.xyz, ${tMin}, 40.0).slot < 0) { v = nl; } } res[id.x * 2u] += vec4f(irr(p, n), 1.0); res[id.x * 2u + 1u] = vec4f(U.sunE.xyz * v / PI, 0.0); }`];
  RES.dOut4 = rw('array<vec4f>');
  const out = {}; for (const [k, [res, code]] of Object.entries(K)) out[k] = { res, code: COMMON(g) + res.map((r, i) => `@group(0) @binding(${i}) ${RES[r][0].replace('$', r)}`).join('\n') + '\n' + code }; return out;
}

export function drawShaders(g) { return {
  solid: { res: ['tris', 'U'], code: `struct VO { @builtin(position) p: vec4f, @location(0) c: vec3f, @location(1) n: vec3f, @location(2) z: f32 };
  @vertex fn vs(@builtin(vertex_index) i: u32) -> VO { let t = tris[i / 3u]; let k = i % 3u; let p = select(select(t.c.xyz, t.b.xyz, k == 1u), t.a.xyz, k == 0u); var o: VO; let d = p - U.cam.xyz; let z = dot(d, U.fwd.xyz); let hide = (u32(U.view.x) >> u32(t.c.w)) & 1u;
    o.p = vec4f(dot(d, U.right.xyz) * U.cam.w / U.right.w, dot(d, U.up.xyz) * U.cam.w, z * 0.9995 - 0.05, z); if (hide == 1u && t.c.w > 0.5) { o.p = vec4f(2.0, 2.0, 2.0, 1.0); } o.c = colOf(bitcast<u32>(t.a.w)); o.n = normalize(cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz)); o.z = z; return o; }
  struct FO { @location(0) c: vec4f, @location(1) n: vec4f }; @fragment fn fs(v: VO) -> FO { return FO(vec4f(v.c, 1.0), vec4f(normalize(v.n), v.z)); }` },
  drops: { res: ['posR', 'pvelR', 'U'], code: `struct VO { @builtin(position) p: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) z: f32, @location(2) @interpolate(flat) f: f32 }; const RAD = 0.062;
  @vertex fn vs(@builtin(vertex_index) i: u32) -> VO { let p = posR[i / 6u]; let q = array(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[i % 6u]; let d = p.xyz - U.cam.xyz; let z = dot(d, U.fwd.xyz); let x = vec2f(dot(d, U.right.xyz), dot(d, U.up.xyz)) + q * RAD; var o: VO; o.p = vec4f(x * U.cam.w / vec2f(U.right.w, 1.0), z * 0.9995 - 0.05, z); o.q = q; o.z = z; o.f = p.w; return o; }
  struct FO { @location(0) c: vec4f, @builtin(frag_depth) d: f32 }; @fragment fn fs(v: VO) -> FO { let r = dot(v.q, v.q); if (r > 1.0) { discard; } let z = v.z - RAD * sqrt(1.0 - r); return FO(vec4f(z, v.f, 0.0, 0.0), (z * 0.9995 - 0.05) / z); }` },
  final: { res: ['head', 'slots', 'rad', 'hdrT', 'wSm', 'airT', 'ambT', 'smp', 'U'], code: SKY + traceWGSL() + `fn rayOf(px: vec2f) -> vec3f { let q = (px / U.size.xy * 2.0 - 1.0) * vec2f(U.right.w, -1.0) / U.cam.w; return U.fwd.xyz + q.x * U.right.xyz + q.y * U.up.xyz; }
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
  fn wz(q: vec2i, z: f32) -> f32 { let e = textureLoad(wSm, clamp(q, vec2i(0), vec2i(U.size.xy) - 1), 0).x; return select(z, e, e > 0.0 && abs(e - z) < 0.15); }
  @fragment fn fs(@builtin(position) fp: vec4f) -> @location(0) vec4f { let q = vec2i(fp.xy); let rd = rayOf(fp.xy); let s = textureLoad(hdrT, q, 0); var c = s.rgb; var zEnd = s.w; let w = textureLoad(wSm, q, 0);
    if (U.opt.y > 0.0 && w.x > 0.0 && w.x < s.w + 0.03) { let z = w.x; let P = U.cam.xyz + rd * z; let zr = wz(q + vec2i(1, 0), z); let zl = wz(q - vec2i(1, 0), z); let zd = wz(q + vec2i(0, 1), z); let zu = wz(q - vec2i(0, 1), z);
      let dx = select(rd * z - rayOf(fp.xy - vec2f(1.0, 0.0)) * zl, rayOf(fp.xy + vec2f(1.0, 0.0)) * zr - rd * z, abs(zr - z) < abs(zl - z)); let dy = select(rd * z - rayOf(fp.xy - vec2f(0.0, 1.0)) * zu, rayOf(fp.xy + vec2f(0.0, 1.0)) * zd - rd * z, abs(zd - z) < abs(zu - z)); var n = normalize(cross(dy, dx)); let v = normalize(-rd); if (dot(n, v) < 0.0) { n = -n; }
      let off = vec2i((vec2f(dot(n, U.right.xyz), -dot(n, U.up.xyz))) * clamp((s.w - z) * 40.0, 0.0, 28.0)); let b2 = textureLoad(hdrT, clamp(q + off, vec2i(0), vec2i(U.size.xy) - 1), 0); let b = select(b2, s, b2.w < z); let deep = clamp((min(b.w, 60.0) - z) * length(rd), 0.0, 3.0);
      let air = textureSampleLevel(airT, smp, gridUv(P + n * 0.08), 0.0).rgb; let T = exp(-deep * vec3f(1.5, 0.42, 0.3)); let body = air * vec3f(0.16, 0.42, 0.44) * (1.0 - exp(-deep * 1.2)); let F = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0); let r = reflect(-v, n); let h = trace(P + n * 0.05, r, 0.0, 40.0); var L = vec3f(0.0); if (h.slot < 0) { L = skyL(r) + U.sunE.xyz * 14.0 * pow(max(dot(r, U.sun.xyz), 0.0), 900.0); } else if (h.front) { L = unpackL(rad[h.slot].y); }
      let foam = smoothstep(0.12, 0.6, w.y); c = mix(b.rgb * T + body, L, F); c = mix(c, air * 1.5, foam * 0.75); zEnd = z; }
    if (U.opt.x > 0.0) { let g0 = (GMIN - U.cam.xyz) / rd; let g1 = (GMIN + vec3f(GD) * VS - U.cam.xyz) / rd; let lo = min(g0, g1); let hi = max(g0, g1); let a = max(max(lo.x, lo.y), max(lo.z, 0.0)); let e = min(min(hi.x, hi.y), min(hi.z, zEnd)); if (e > a) { let N = 40.0; let st = (e - a) / N; let j = fract(52.9829189 * fract(dot(fp.xy, vec2f(0.06711056, 0.00583715)))); var T = 1.0; var S = vec3f(0.0); let len = length(rd) * st;
      for (var i = 0.0; i < N; i += 1.0) { let m = textureSampleLevel(airT, smp, gridUv(U.cam.xyz + rd * (a + (i + j) * st)), 0.0); let k = exp(-(m.a * U.sim.w + 0.006) * len); S += T * (1.0 - k) * m.rgb * 0.92; T *= k; } c = c * T + S; } }
    c *= U.sky.w; let t = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14); return vec4f(pow(clamp(t, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0); }` },
  }; }
export function drawCode(g, d) { return COMMON(g) + d.res.map((r, i) => `@group(0) @binding(${i}) ${RES[r][0].replace('$', r)}`).join('\n') + '\n' + d.code; }
