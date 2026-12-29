// The night sky: a simulated volume of clouds, drawn into one map of the whole sky.
//
// 1. Air flow: velocity on a 96 x 48 x 96 grid. Warm air rises from a ring of sources, pressure keeps the flow free of divergence,
//    turbulence is a curl force. Cloud water and heat (192 x 96 x 192) are carried by that flow, form over the sources and evaporate.
// 2. Moonlight: how much moon reaches every cell of the volume, marched through the same detailed clouds that are drawn.
// 3. The sky map: rays from the viewer through the volume, stored for every direction above the horizon (hemi-octahedral).
//    One map takes CYCLE frames, a band of rows each frame, all from one frozen state of the clouds; the picture fades from the last
//    finished map to the newest one. So there is no noise and no visible update pattern, and the river mirror reads the same map.
// Units: kilometres and seconds. The clouds are far away, so moving the canoe does not shift them.
const DOM = [12, 6, 12], VN = [96, 48, 96], DN = [192, 96, 192], NOISE = 128, CYCLE = 16, ITER = 24, MAXE = 24;

const COMMON = /* wgsl */`
struct U { step: vec4f, map: vec4f, moon: vec4f, shape: vec4f, flow: vec4f, wind: vec4f, em: array<vec4f, ${MAXE * 2}> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var wrap: sampler;          // repeats in x and z, clamps in y
const DOM = vec3f(${DOM.map(v => v.toFixed(1)).join(', ')});
fn uvw(p: vec3f) -> vec3f { return vec3f(p.x / DOM.x + 0.5, p.y / DOM.y, p.z / DOM.z + 0.5); }
fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }`;

// shape of the clouds: the simulated water gives the columns, rounded noise gives the cauliflower lobes on their surface
const SHAPE = /* wgsl */`
@group(0) @binding(2) var water: texture_3d<f32>;
@group(0) @binding(3) var noise: texture_3d<f32>;
@group(0) @binding(4) var tile: sampler;
fn surface(p: vec3f, e: f32, T: f32, fine: f32) -> f32 {   // above 0 inside the cloud; the lobes boil upwards with the columns
  let q = p - vec3f(u.wind.x * T, u.wind.w * T, u.wind.z * T);
  let a = textureSampleLevel(noise, tile, q / 3.1, 0.0).r;
  var s = e * 1.25 - 0.20 - u.shape.x * (1.0 - a) * smoothstep(0.0, 0.55, e);
  if (fine > 0.0) { let b = textureSampleLevel(noise, tile, q.zyx / 1.27 + vec3f(0.31, 0.0, 0.17), 0.0).g; s -= u.shape.y * fine * (1.0 - b) * smoothstep(0.1, 0.5, e); }
  return s - 0.05 - 0.12 * (1.0 - smoothstep(0.05, 0.45, p.y));
}
fn waterAt(p: vec3f) -> f32 { return textureSampleLevel(water, wrap, uvw(p), 0.0).r; }`;

const NOISE_CS = /* wgsl */`
@group(0) @binding(0) var dst: texture_storage_3d<rgba8unorm, write>;
fn hash(c: vec3i, n: i32, s: u32) -> vec3f { let w = vec3u(((c % n) + n) % n); var h = (w.x * 73856093u) ^ (w.y * 19349663u) ^ (w.z * 83492791u) ^ (s * 2654435761u); var o = vec3f(0.0);
  for (var i = 0; i < 3; i++) { h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u; o[i] = f32(h & 0xffffffu) / 16777215.0; h += 0x9e3779b9u; } return o; }
fn billow(p: vec3f, n: i32, s: u32) -> f32 { let q = p * f32(n); let c = vec3i(floor(q)); var m = 9.0; for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let g = c + vec3i(x, y, z); let d = vec3f(g) + 0.12 + 0.76 * hash(g, n, s) - q; m = min(m, dot(d, d)); } } } return clamp(1.0 - m * 1.15, 0.0, 1.0); }
fn value(p: vec3f, n: i32, s: u32) -> f32 { let q = p * f32(n); let c = vec3i(floor(q)); let f = fract(q); let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); var r = 0.0; for (var i = 0; i < 8; i++) { let o = vec3i(i & 1, (i >> 1) & 1, (i >> 2) & 1); let k = mix(1.0 - w, w, vec3f(o)); r += k.x * k.y * k.z * hash(c + o, n, s).x; } return r; }
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let p = (vec3f(id) + 0.5) / ${NOISE}.0;
  let r = billow(p, 4, 1u) * 0.62 + billow(p, 8, 2u) * 0.26 + billow(p, 16, 3u) * 0.12; let g = billow(p, 7, 4u) * 0.6 + billow(p, 14, 5u) * 0.4;
  let b = value(p, 4, 6u) * 0.65 + value(p, 9, 7u) * 0.35; let a = value(p, 4, 8u) * 0.65 + value(p, 9, 9u) * 0.35; textureStore(dst, id, vec4f(r, g, b, a)); }`;

const FLOW_CS = COMMON + /* wgsl */`
@group(0) @binding(2) var vel: texture_3d<f32>; @group(0) @binding(3) var water: texture_3d<f32>; @group(0) @binding(4) var noise: texture_3d<f32>; @group(0) @binding(5) var tile: sampler; @group(0) @binding(6) var dst: texture_storage_3d<rgba16float, write>;
fn pot(p: vec3f) -> vec3f { let a = textureSampleLevel(noise, tile, p, 0.0).ba; let b = textureSampleLevel(noise, tile, p.yzx + 0.37, 0.0).b; return vec3f(a, b); }
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let dt = u.step.x; let uv = (vec3f(id) + 0.5) / vec3f(${VN.join(', ')}); let v0 = textureSampleLevel(vel, wrap, uv, 0.0).xyz;
  var v = textureSampleLevel(vel, wrap, uv - v0 * dt / DOM, 0.0).xyz; let q = textureSampleLevel(water, wrap, uv, 0.0); let y = uv.y * DOM.y;
  v.y += dt * u.flow.x * q.g;                                                                             // warm air rises
  let s = uv * vec3f(3.0, 1.5, 3.0) + vec3f(0.0, -u.step.y * 0.0035, u.step.y * 0.0011); let e = 0.012;   // turbulence, strongest inside the clouds
  let dx = pot(s + vec3f(e, 0, 0)) - pot(s - vec3f(e, 0, 0)); let dy = pot(s + vec3f(0, e, 0)) - pot(s - vec3f(0, e, 0)); let dz = pot(s + vec3f(0, 0, e)) - pot(s - vec3f(0, 0, e));
  v += dt * u.flow.y * vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) / (2.0 * e) * (0.25 + q.r);
  v *= exp(-dt * u.flow.z); let w = u.wind.xz * (0.4 + 0.25 * y); v = vec3f(mix(v.xz, w, 1.0 - exp(-dt * 0.004)), v.y).xzy;
  let sp = length(v); v *= min(1.0, 0.12 / max(sp, 1e-5)); if (id.y == 0u || id.y == ${VN[1] - 1}u) { v.y = 0.0; }
  textureStore(dst, id, vec4f(v, 0.0)); }`;

const NEAR = /* wgsl */`fn at(c: vec3i) -> vec3i { return vec3i((c.x + ${VN[0]}) % ${VN[0]}, clamp(c.y, 0, ${VN[1] - 1}), (c.z + ${VN[2]}) % ${VN[2]}); }
const X = vec3i(1, 0, 0); const Y = vec3i(0, 1, 0); const Z = vec3i(0, 0, 1); const H = ${(DOM[0] / VN[0]).toFixed(4)};`;
const DIV_CS = NEAR + /* wgsl */`@group(0) @binding(0) var vel: texture_3d<f32>; @group(0) @binding(1) var dst: texture_storage_3d<r32float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let d = textureLoad(vel, at(c + X), 0).x - textureLoad(vel, at(c - X), 0).x + textureLoad(vel, at(c + Y), 0).y - textureLoad(vel, at(c - Y), 0).y + textureLoad(vel, at(c + Z), 0).z - textureLoad(vel, at(c - Z), 0).z; textureStore(dst, id, vec4f(d / (2.0 * H))); }`;
const PRES_CS = NEAR + /* wgsl */`@group(0) @binding(0) var p: texture_3d<f32>; @group(0) @binding(1) var dv: texture_3d<f32>; @group(0) @binding(2) var dst: texture_storage_3d<r32float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let s = textureLoad(p, at(c + X), 0).x + textureLoad(p, at(c - X), 0).x + textureLoad(p, at(c + Y), 0).x + textureLoad(p, at(c - Y), 0).x + textureLoad(p, at(c + Z), 0).x + textureLoad(p, at(c - Z), 0).x; textureStore(dst, id, vec4f((s - H * H * textureLoad(dv, c, 0).x) / 6.0)); }`;
const PROJ_CS = NEAR + /* wgsl */`@group(0) @binding(0) var p: texture_3d<f32>; @group(0) @binding(1) var vel: texture_3d<f32>; @group(0) @binding(2) var dst: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) { let c = vec3i(id); let g = vec3f(textureLoad(p, at(c + X), 0).x - textureLoad(p, at(c - X), 0).x, textureLoad(p, at(c + Y), 0).x - textureLoad(p, at(c - Y), 0).x, textureLoad(p, at(c + Z), 0).x - textureLoad(p, at(c - Z), 0).x) / (2.0 * H); var v = textureLoad(vel, c, 0).xyz - g; if (c.y == 0 || c.y == ${VN[1] - 1}) { v.y = 0.0; } textureStore(dst, id, vec4f(v, 0.0)); }`;

const WATER_CS = COMMON + /* wgsl */`
@group(0) @binding(2) var vel: texture_3d<f32>; @group(0) @binding(3) var water: texture_3d<f32>; @group(0) @binding(4) var dst: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let dt = u.step.x; let uv = (vec3f(id) + 0.5) / vec3f(${DN.join(', ')}); let v = textureSampleLevel(vel, wrap, uv, 0.0).xyz; var q = textureSampleLevel(water, wrap, uv - v * dt / DOM, 0.0).rg;
  let p = vec3f((uv.x - 0.5) * DOM.x, uv.y * DOM.y, (uv.z - 0.5) * DOM.z); var src = 0.0; let n = i32(u.step.w);
  for (var i = 0; i < n; i++) { let e = u.em[i * 2]; let f = u.em[i * 2 + 1]; var d = p.xz - e.xy; d -= round(d / DOM.xz) * DOM.xz; let h = (p.y - 0.45) / 0.40; src += f.x * exp(-dot(d, d) / (e.z * e.z) - h * h); }
  let k = 1.0 - exp(-dt * 0.05 * src); q = mix(q, vec2f(max(q.r, 1.0), max(q.g, 1.0)), min(k, 1.0));
  q.g -= v.y * dt * mix(0.03, 0.75, smoothstep(4.0, 5.5, p.y));                                            // rising air cools; a lid near 5 km flattens the tops
  let L = normalize(p - vec3f(0.0, 0.2, 0.0)); let gap = smoothstep(0.955, 0.992, dot(L, u.moon.xyz));     // a window in the clouds round the moon
  let dry = u.flow.w * (1.0 + 60.0 * max(-v.y, 0.0) + 3.0 * smoothstep(4.6, 5.8, p.y) + 5.0 * gap); q.r *= exp(-dt * dry); q.g *= exp(-dt * 0.0045);
  if (p.y < 0.12) { q *= exp(-dt * 0.05); }
  textureStore(dst, id, vec4f(clamp(q, vec2f(0.0, -0.6), vec2f(1.0)), 0.0, 0.0)); }`;

// r: moon that arrives directly, g: moon that arrives after bouncing about, b: open sky above
const LIGHT_CS = COMMON + SHAPE + /* wgsl */`
@group(0) @binding(5) var dst: texture_storage_3d<rgba16float, write>;
fn dens(p: vec3f) -> f32 { let e = waterAt(p); if (e < 0.04 || p.y > DOM.y) { return 0.0; } return smoothstep(0.0, 0.16, surface(p, e, u.map.w, 0.0)); }
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = vec3u(id0.xy, id0.z + u32(u.map.z)); let uv = (vec3f(id) + 0.5) / vec3f(${DN.join(', ')}); let p = vec3f((uv.x - 0.5) * DOM.x, uv.y * DOM.y, (uv.z - 0.5) * DOM.z);
  var a = 0.0; var t = 0.05; var ds = 0.07; for (var i = 0; i < 14; i++) { a += dens(p + u.moon.xyz * t) * ds; t += ds; ds *= 1.17; }
  var b = 0.0; t = 0.1; ds = 0.16; for (var i = 0; i < 5; i++) { b += dens(p + vec3f(0.0, t, 0.0)) * ds; t += ds; ds *= 1.4; }
  textureStore(dst, id, vec4f(exp(-a * 7.0), exp(-a * 1.5), exp(-b * 1.6), 1.0)); }`;

const MAP_CS = COMMON + SHAPE + /* wgsl */`
@group(0) @binding(5) var light: texture_3d<f32>; @group(0) @binding(6) var dst: texture_storage_2d<rgba16float, write>;
fn air(d: vec3f) -> vec3f {                       // clear sky, in the colours measured from the painting
  let m = dot(d, u.moon.xyz); var c = mix(vec3f(0.30, 0.40, 0.53), vec3f(0.17, 0.235, 0.36), smoothstep(0.05, 0.85, d.y));
  c = mix(c, vec3f(0.44, 0.57, 0.70), 0.75 * exp(-(1.0 - m) * 7.0)); c = mix(c, vec3f(0.74, 0.88, 0.96), exp(-(1.0 - m) * 34.0));
  let low = exp(-max(d.y, 0.0) * 7.0); let warm = low * smoothstep(-0.2, 0.95, dot(normalize(d.xz + 1e-5), vec2f(0.12, 0.99)));
  c = mix(c, vec3f(0.22, 0.31, 0.40), low * 0.55); return mix(c, vec3f(0.47, 0.36, 0.37), warm * 0.55); }
fn paint(x: f32) -> vec3f {                       // soft painted tones from darkest cloud to moonlit rim
  let s = sat(x) * 5.0; let i = floor(s); let k = i + mix(fract(s), smoothstep(0.25, 0.75, fract(s)), 0.6);
  var c = mix(vec3f(0.105, 0.150, 0.265), vec3f(0.155, 0.205, 0.330), sat(k)); c = mix(c, vec3f(0.225, 0.300, 0.440), sat(k - 1.0)); c = mix(c, vec3f(0.325, 0.430, 0.570), sat(k - 2.0));
  c = mix(c, vec3f(0.480, 0.600, 0.725), sat(k - 3.0)); return mix(c, vec3f(0.740, 0.850, 0.930), sat(k - 4.0)); }
fn dens(p: vec3f, e: f32) -> f32 { return surface(p, e, u.step.z, 1.0); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = vec2u(id0.x, id0.y + u32(u.map.y)); let c = (vec2f(id) + 0.5) / u.map.x * 2.0 - 1.0; let q = vec2f(c.x + c.y, c.x - c.y) * 0.5; let d = normalize(vec3f(q.x, max(1.0 - abs(q.x) - abs(q.y), 0.0), q.y));
  let sky = air(d); var col = vec3f(0.0); var T = 1.0; let up = max(d.y, 0.012); var t = max(0.9, 0.05 / up); let end = min(5.9 / up, 26.0); var inside = false; let m = max(dot(d, u.moon.xyz), 0.0);
  var N = vec3f(0.0, 1.0, 0.0); let key = normalize(u.moon.xyz + vec3f(0.0, 0.7, 0.0) - d * 0.15);   // the painter's light: from the moon and from above
  for (var i = 0; i < 150; i++) {
    if (t > end || T < 0.015) { break; }
    var ds = 0.045 + t * 0.0125; var p = d * t; let e = waterAt(p);
    if (e < 0.05) { t += ds; inside = false; continue; }
    var s = dens(p, e); if (s <= 0.0) { t += ds * 0.7; inside = false; continue; }
    if (!inside) { var a = t - ds; var b = t; for (var j = 0; j < 4; j++) { let h = 0.5 * (a + b); let r = d * h; if (dens(r, waterAt(r)) > 0.0) { b = h; } else { a = h; } } t = b; p = d * t; s = max(dens(p, waterAt(p)), 0.0); inside = true;
      let w = 0.085 + t * 0.005; let ex = vec3f(w, 0.0, 0.0); let ey = vec3f(0.0, w, 0.0); let ez = vec3f(0.0, 0.0, w);
      N = -normalize(vec3f(dens(p + ex, waterAt(p + ex)) - dens(p - ex, waterAt(p - ex)), dens(p + ey, waterAt(p + ey)) - dens(p - ey, waterAt(p - ey)), dens(p + ez, waterAt(p + ez)) - dens(p - ez, waterAt(p - ez))) + 1e-6); }
    ds = min(ds, 0.05 + t * 0.004); let mid = p + d * ds * 0.5; let em = waterAt(mid); s = max(s, dens(mid, em)); let k = 1.0 - exp(-u.shape.z * smoothstep(0.0, 0.14, s) * ds);
    let L = textureSampleLevel(light, wrap, uvw(p + N * 0.06), 0.0); let face = dot(N, key); let turnAway = 1.0 - sat(-dot(N, d));
    let body = smoothstep(-0.35, 0.95, face); let fill = pow(sat(0.5 + 0.5 * N.y), 1.5); let bump = textureSampleLevel(noise, tile, (p - vec3f(u.wind.x, u.wind.w, u.wind.z) * u.step.z) / 3.1, 0.0).r; let crescent = smoothstep(0.42, 0.80, turnAway) * smoothstep(0.10, 0.65, face); let glow = pow(m, 5.0);
    var x = 0.015 + 0.30 * fill * (0.45 + 0.55 * L.b) + 0.22 * (bump - 0.55) + body * (0.10 + 0.24 * L.g) + crescent * (0.15 + 0.20 * L.g + 0.45 * glow * L.g) + L.r * (0.03 + 0.17 * body * body + 0.16 * crescent + 0.45 * glow);
    var cc = paint(x); let far = 1.0 - exp(-max(t - 2.0, 0.0) / 15.0); cc = mix(cc, sky, far);
    col += T * k * cc; T *= 1.0 - k; t += ds; }
  textureStore(dst, id, vec4f(col + T * sky, 1.0 - T)); }`;

// az (degrees to the right of straight up the river), distance, radius, strength
const SOURCES = [[-3, 4.3, .72, 1], [14, 5.2, .7, .9], [29, 3.7, .85, 1], [44, 5.3, 1, 1], [-50, 3.9, .9, 1], [-68, 5.5, 1, .9], [76, 3.5, .8, 1], [101, 4.9, 1, 1], [128, 3.3, .8, .9], [152, 5.3, 1, 1], [179, 4.1, .9, 1], [-150, 5.4, 1, 1], [-124, 3.5, .8, .9], [-96, 4.8, 1, 1], [62, 2.1, .45, .5], [-165, 2.4, .5, .5], [16, 2.5, .4, .4], [-88, 2.5, .45, .45]];

export async function createSky(B, scene, o = {}) {
  const engine = scene.getEngine(), dev = engine._device, size = o.size ?? 2048, moon = new B.Vector3(...(o.moon ?? [-.33, .70, .63])).normalize(), speed = o.speed ?? 1;
  const P = { lobes: .60, fine: .10, sigma: 16, lift: .0034, turbulence: .00030, drag: .035, dry: .0050, wind: [.0030, 0, .0012], boil: .012, ...o.look };
  const SB = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, t3 = (n, format) => dev.createTexture({ size: n, dimension: '3d', format, usage: SB }), pair = f => [f(), f()];
  const vel = pair(() => t3(VN, 'rgba16float')), pres = pair(() => t3(VN, 'r32float')), div = t3(VN, 'r32float'), water = pair(() => t3(DN, 'rgba16float')), light = pair(() => t3(DN, 'rgba16float')), noise = t3([NOISE, NOISE, NOISE], 'rgba8unorm');
  const maps = [0, 1, 2].map(() => dev.createTexture({ size: [size, size], format: 'rgba16float', usage: SB | GPUTextureUsage.COPY_SRC }));
  const wrap = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge', addressModeW: 'repeat' }), tile = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });
  const data = new Float32Array(24 + MAXE * 8), ub = dev.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  dev.pushErrorScope('validation');
  const pipe = Object.fromEntries(await Promise.all(Object.entries({ noise: NOISE_CS, flow: FLOW_CS, div: DIV_CS, pres: PRES_CS, proj: PROJ_CS, water: WATER_CS, light: LIGHT_CS, map: MAP_CS }).map(async ([k, code]) => { const module = dev.createShaderModule({ code, label: 'sky ' + k }); for (const w of (await module.getCompilationInfo()).messages) if (w.type === 'error') console.error(`sky ${k}: ${w.message} | ${code.split('\n')[w.lineNum - 1]?.slice(Math.max(0, w.linePos - 60), w.linePos + 60)}`); return [k, await dev.createComputePipelineAsync({ label: 'sky ' + k, layout: 'auto', compute: { module, entryPoint: 'main' } })]; })));
  const cache = new Map(), ids = new Map(), idOf = r => { if (!ids.has(r)) ids.set(r, ids.size); return ids.get(r); };
  const bind = (k, list) => { const key = k + list.map(idOf); if (!cache.has(key)) cache.set(key, dev.createBindGroup({ layout: pipe[k].getBindGroupLayout(0), entries: list.map((r, binding) => ({ binding, resource: r instanceof GPUTexture ? r.createView() : r instanceof GPUBuffer ? { buffer: r } : r })) })); return cache.get(key); };
  const run = (p, k, list, x, y, z = 1) => { p.setPipeline(pipe[k]); p.setBindGroup(0, bind(k, list)); p.dispatchWorkgroups(x, y, z); }, V4 = VN.map(n => n / 4), D4 = DN.map(n => n / 4);

  let T = 0, cur = 0, shown = [0, 1], next = 2, frame = 0, dt = 1, since = 0; // cur: the cloud state that is being drawn; 1 - cur: the one being made
  const uniforms = (row, slab) => { data.set([dt, T, T, SOURCES.length, size, row, slab, T + dt, moon.x, moon.y, moon.z, 0, P.lobes, P.fine, P.sigma, 0, P.lift, P.turbulence, P.drag, P.dry, ...P.wind, P.boil]);
    SOURCES.forEach(([az, d, r, s], i) => { const a = az * Math.PI / 180 + .03 * Math.sin(T * .0021 + i * 2.4), k = s * (.62 + .38 * Math.sin(T * .0085 * (1 + .13 * (i % 5)) + i * 1.9)); data.set([Math.sin(a) * d, Math.cos(a) * d, r, 0, k, 0, 0, 0], 24 + i * 8); }); dev.queue.writeBuffer(ub, 0, data); };
  const flow = p => { const n = 1 - cur; run(p, 'flow', [ub, wrap, vel[0], water[cur], noise, tile, vel[1]], ...V4); run(p, 'div', [vel[1], div], ...V4); for (let i = 0; i < ITER; i++) run(p, 'pres', [pres[i % 2], div, pres[1 - i % 2]], ...V4); run(p, 'proj', [pres[0], vel[1], vel[0]], ...V4); run(p, 'water', [ub, wrap, vel[0], water[cur], water[n]], ...D4); };
  const lit = (p, n, slabs) => run(p, 'light', [ub, wrap, water[n], noise, tile, light[n]], D4[0], D4[1], slabs), draw = (p, rows) => run(p, 'map', [ub, wrap, water[cur], noise, tile, light[cur], maps[next]], size / 8, rows / 8);
  const once = f => { const e = dev.createCommandEncoder(), p = e.beginComputePass(); f(p); p.end(); dev.queue.submit([e.finish()]); };

  // GPU time of the sky alone, when the device was made with timestamps
  const timed = dev.features.has('timestamp-query'), qs = timed && dev.createQuerySet({ type: 'timestamp', count: 2 }), qb = timed && dev.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), rb = timed && dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), times = []; let busy = false;

  // let the weather develop before anything is shown
  once(p => run(p, 'noise', [noise], NOISE / 4, NOISE / 4, NOISE / 4));
  const develop = async (steps, h) => { for (let i = 0; i < steps; i++) { dt = h; uniforms(0, 0); once(flow); T += dt; cur = 1 - cur; if (i % 40 === 39) await dev.queue.onSubmittedWorkDone(); } };
  const redraw = () => { const keep = T; T -= dt; uniforms(0, 0); once(p => lit(p, cur, D4[2])); T = keep; for (const n of [0, 1]) { next = n; uniforms(0, 0); once(p => draw(p, size)); } next = 2; shown = [0, 1]; frame = 0; since = 0; };
  await develop(o.steps ?? 420, 1.6); redraw(); await dev.queue.onSubmittedWorkDone();
  const err = await dev.popErrorScope(); if (err) console.error('sky: ' + err.message);

  // the dome: a large sphere round the viewer that looks its colour up in the map
  const tex = maps.map((m, i) => { const w = engine.wrapWebGPUTexture(m, false); w._hardwareTexture.createView({ format: 'rgba16float', dimension: '2d', mipLevelCount: 1, arrayLayerCount: 1 }); const t = new B.BaseTexture(scene, w); t.name = 'sky map ' + i; t.wrapU = t.wrapV = 0; t.updateSamplingMode?.(2); engine.updateTextureSamplingMode(2, t.getInternalTexture()); return t; });
  const mesh = B.MeshBuilder.CreateSphere('sky', { diameter: 400, segments: 24, sideOrientation: 1 }, scene); mesh.infiniteDistance = true; mesh.isPickable = false; mesh.alwaysSelectAsActiveMesh = true; mesh.applyFog = false;
  const m = new B.ShaderMaterial('sky', scene, { vertexSource: `attribute position: vec3<f32>; uniform world: mat4x4<f32>; uniform viewProjection: mat4x4<f32>; varying vD: vec3<f32>;
@vertex fn main(input: VertexInputs) -> FragmentInputs { vertexOutputs.position = uniforms.viewProjection * (uniforms.world * vec4f(vertexInputs.position, 1.0)); vertexOutputs.vD = vertexInputs.position; }`,
    fragmentSource: `varying vD: vec3<f32>; uniform mixK: f32; uniform haze: vec3<f32>; uniform grade: vec3<f32>; var skyASampler: sampler; var skyA: texture_2d<f32>; var skyBSampler: sampler; var skyB: texture_2d<f32>;
@fragment fn main(input: FragmentInputs) -> FragmentOutputs { let d = normalize(input.vD); let h = normalize(vec3f(d.x, max(d.y, 0.003), d.z)); let q = h / (abs(h.x) + h.y + abs(h.z)); let uv = vec2f(q.x + q.z, q.x - q.z) * 0.5 + 0.5;
  var c = mix(textureSampleLevel(skyA, skyASampler, uv, 0.0).rgb, textureSampleLevel(skyB, skyBSampler, uv, 0.0).rgb, uniforms.mixK) * uniforms.grade; c = mix(c, uniforms.haze, smoothstep(0.06, -0.06, d.y));
  let g = fract(52.9829189 * fract(dot(floor(fragmentInputs.position.xy), vec2f(0.06711056, 0.00583715)))); fragmentOutputs.color = vec4f(c + (g - 0.5) / 255.0, 1.0); }` },
    { attributes: ['position'], uniforms: ['world', 'viewProjection', 'mixK', 'haze', 'grade'], samplers: ['skyA', 'skyB'], shaderLanguage: B.ShaderLanguage.WGSL }); m.backFaceCulling = false; m.disableDepthWrite = true; mesh.material = m;
  let api = { grade: new B.Vector3(...(o.grade ?? [1, 1, 1])) };
  const show = () => { m.setTexture('skyA', tex[shown[0]]); m.setTexture('skyB', tex[shown[1]]); m.setFloat('mixK', frame / CYCLE); m.setColor3('haze', scene.fogColor); m.setVector3('grade', api.grade); }; show();

  Object.assign(api, { mesh, moon, params: P, times, paused: false, develop: async (steps, h = 1.6) => { api.paused = true; await develop(steps, h); redraw(); show(); await dev.queue.onSubmittedWorkDone(); api.paused = false; }, redraw: () => { redraw(); show(); }, async read() { const n = size / 8, b = dev.createBuffer({ size: size * size * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = dev.createCommandEncoder(); e.copyTextureToBuffer({ texture: maps[shown[1]] }, { buffer: b, bytesPerRow: size * 8 }, [size, size]); dev.queue.submit([e.finish()]); await b.mapAsync(GPUMapMode.READ); const h = new Uint16Array(b.getMappedRange()), f = v => { const x = v >> 10 & 31, m = v & 1023; return (v >> 15 ? -1 : 1) * (x ? 2 ** (x - 15) * (1 + m / 1024) : m * 2 ** -24); }, out = new Float32Array(n * n * 4); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let c = 0; c < 4; c++) out[(y * n + x) * 4 + c] = f(h[(y * 8 * size + x * 8) * 4 + c]); b.destroy(); return out; }, // every eighth texel maps, water, dev, size, shown: () => shown,
    step() { if (api.paused) return; since += engine.getDeltaTime() / 1000; if (frame === 0) dt = Math.min(Math.max(api.last ?? .27, .05), 1) * speed;
      const e = dev.createCommandEncoder(), slab = DN[2] / 12, rows = size / CYCLE, ts = timed && !busy, p = e.beginComputePass(ts ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
      uniforms(frame * rows, frame > 1 && frame < 14 ? (frame - 2) * slab : 0); if (frame === 0) flow(p); if (frame > 1 && frame < 14) lit(p, 1 - cur, slab / 4); draw(p, rows); p.end();
      if (ts) { e.resolveQuerySet(qs, 0, 2, qb, 0); e.copyBufferToBuffer(qb, 0, rb, 0, 16); } dev.queue.submit([e.finish()]);
      if (ts) { busy = true; const f = frame; rb.mapAsync(GPUMapMode.READ).then(() => { const v = new BigUint64Array(rb.getMappedRange()); times.push([f, Number(v[1] - v[0]) / 1e6]); rb.unmap(); busy = false; if (times.length > 960) times.splice(0, 480); }); }
      if (++frame === CYCLE) { frame = 0; T += dt; cur = 1 - cur; const old = shown[0]; shown = [shown[1], next]; next = old; api.last = since; since = 0; } show(); } }); Object.defineProperty(api, 'time', { get: () => T });
  scene.onBeforeRenderObservable.add(() => api.step()); return api;
}
