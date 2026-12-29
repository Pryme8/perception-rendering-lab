// The light of the scene, all of it driven by our own systems:
//   the moon: one depth picture taken from the moon after everything is placed. Rocks, plants and the mist (air.js) look in the same picture, so a
//   shadow on the ground and the dark gap between two shafts of light in the air are the same shadow.
//   everything else: our light grid (resonant/bit-kit/bit-surfel-gi.js) over the whole valley: sky, moonlight thrown back by rocks and moss, the fires
//   and the glowing mushrooms, traced through 64-bit bricks of occupancy a few times and blended over frames.
//   close to a mushroom the grid (cells of two thirds of a metre) is too coarse, so the last metre of its glow is worked out per pixel.
// Mushrooms are gathered into patches; each patch breathes with its own slow rhythm, and the light it throws follows.
import { BitSurfelGI } from '../resonant/bit-kit/bit-surfel-gi.js';
const LO = [-32, -1, -26], HI = [32, 31, 54], f = x => { const t = String(+(+x).toPrecision(8)); return /[.e]/.test(t) ? t : t + '.0'; }, v3 = a => `vec3f(${a.map(f).join(', ')})`;
export const PATCHES = 24;
const WIDE = 64; // columns of the little picture that carries the numbers

// light from inside a mushroom, seen through its flesh: how thick the flesh is under every point, looked up once by a ray straight inwards
export function flesh(B, mesh, wide = 0) { const P = mesh.getVerticesData('position'), N = mesh.getVerticesData('normal'), I = mesh.getIndices(), n = P.length / 3, T = new Float32Array(n), C = new Float32Array(4 * n); let lo = 1e9, hi = -1e9; for (let i = 1; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); } const size = hi - lo;
  if (wide) for (let i = 0; i < n; i++) T[i] = .55 * Math.max(0, 1 - Math.hypot(P[3 * i], P[3 * i + 2]) / wide); // a plain cap: thick in the middle, nothing at the rim
  else { const m = I.length / 3, G = 24, cells = new Map(), cell = size / G, key = (a, b, c) => a + 1000 * (b + 1000 * c), box = (t, k) => { const v = [0, 1, 2].map(j => P[3 * I[3 * t + j] + k]); return [Math.floor(Math.min(...v) / cell) + 400, Math.floor(Math.max(...v) / cell) + 400]; };
    for (let t = 0; t < m; t++) { const [a, b, c] = [0, 1, 2].map(k => box(t, k)); for (let x = a[0]; x <= a[1]; x++) for (let y = b[0]; y <= b[1]; y++) for (let z = c[0]; z <= c[1]; z++) { const h = key(x, y, z); (cells.get(h) ?? cells.set(h, []).get(h)).push(t); } }
    const hit = (o, d, t) => { const a = 3 * I[3 * t], b = 3 * I[3 * t + 1], c = 3 * I[3 * t + 2], e = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]], g = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]], h = [d[1] * g[2] - d[2] * g[1], d[2] * g[0] - d[0] * g[2], d[0] * g[1] - d[1] * g[0]], q = e[0] * h[0] + e[1] * h[1] + e[2] * h[2]; if (Math.abs(q) < 1e-14) return 1e9; const s = [o[0] - P[a], o[1] - P[a + 1], o[2] - P[a + 2]], u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / q; if (u < 0 || u > 1) return 1e9; const r = [s[1] * e[2] - s[2] * e[1], s[2] * e[0] - s[0] * e[2], s[0] * e[1] - s[1] * e[0]], v = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) / q; if (v < 0 || u + v > 1) return 1e9; const w = (g[0] * r[0] + g[1] * r[1] + g[2] * r[2]) / q; return w > .004 * size ? w : 1e9; };
    for (let i = 0; i < n; i++) { const d = [-N[3 * i], -N[3 * i + 1], -N[3 * i + 2]], o = [P[3 * i], P[3 * i + 1], P[3 * i + 2]]; let best = 1e9; for (let s = 0; s < G * 2 && best > 1e8; s++) { const w = (s + .5) * cell * .5, h = key(...[0, 1, 2].map(k => Math.floor((o[k] + d[k] * w) / cell) + 400)); for (const t of cells.get(h) ?? []) best = Math.min(best, hit(o, d, t)); } T[i] = Math.min(best / size, .5); } }
  for (let i = 0; i < n; i++) C.set([.22 + .98 * Math.exp(-T[i] * 9), .58 + .52 * Math.exp(-T[i] * 5), .70 + .36 * Math.exp(-T[i] * 4), 1].map((v, k) => k < 3 && !wide ? v * (.12 + .88 * Math.min(1, (P[3 * i + 1] - lo) / (.16 * size)) ** 1.3) : v), 4 * i); mesh.setVerticesData('color', C); mesh.hasVertexAlpha = false; return T; }

export function gather(spots, reach = 1.3) { // mushrooms closer together than this breathe as one
  const G = []; for (const [p, s] of spots) { let g = G.find(q => Math.hypot(q.p[0] - p.x, q.p[1] - p.y, q.p[2] - p.z) < reach); if (!g) G.push(g = { p: [p.x, p.y, p.z], w: 0, r: 0 }); const w = s * s, k = w / (g.w + w); [p.x, p.y, p.z].forEach((v, i) => g.p[i] += (v - g.p[i]) * k); g.w += w; }
  G.sort((a, b) => Math.hypot(...a.p) - Math.hypot(...b.p)); if (G.length > PATCHES) console.warn('light: only the nearest ' + PATCHES + ' of ' + G.length + ' mushroom patches glow'); G.length = Math.min(G.length, PATCHES);
  G.forEach((g, i) => { const a = (i * .618) % 1, b = (i * .377 + .2) % 1; g.size = Math.sqrt(g.w); g.beat = [2 * Math.PI / (3.1 + 2.6 * a), 2 * Math.PI / (7.3 + 5.5 * b), 2 * Math.PI / (1.35 + .7 * b)]; g.phase = [6.28 * a, 6.28 * b, 6.28 * ((a + b) % 1)]; }); return G;
}
// how much of the moon a point sees: eight looks into the moon's depth picture. moonThrough also gives what is left of its light after the metres of leaf in between
export const MOON_AT = `fn moonAt(p: vec3f, spread: f32) -> f32 { let M = mat4x4f(textureLoad(nums, vec2i(0, 2), 0), textureLoad(nums, vec2i(1, 2), 0), textureLoad(nums, vec2i(2, 2), 0), textureLoad(nums, vec2i(3, 2), 0)); let c = M * vec4f(p, 1.0); let u = vec2f(c.x * 0.5 + 0.5, c.y * 0.5 + 0.5) * f32(textureDimensions(moonMap).x); if (any(u < vec2f(2.0)) || any(u > vec2f(f32(textureDimensions(moonMap).x) - 3.0))) { return 1.0; }
  if (spread <= 0.0) { return select(1.0, 0.0, textureLoad(moonMap, vec2i(u), 0).r < c.z); } var s = 0.0; for (var i = 0; i < 8; i++) { let a = f32(i) * 2.39996; let q = u + vec2f(cos(a), sin(a)) * sqrt((f32(i) + 0.5) / 8.0) * spread; let d = textureLoad(moonMap, vec2i(q), 0).r; s += select(1.0, 0.0, d < c.z); } return s / 8.0; }
fn moonThrough(p: vec3f, reach: f32) -> vec2f { let M = mat4x4f(textureLoad(nums, vec2i(0, 2), 0), textureLoad(nums, vec2i(1, 2), 0), textureLoad(nums, vec2i(2, 2), 0), textureLoad(nums, vec2i(3, 2), 0)); let c = M * vec4f(p, 1.0); let u = vec2f(c.x * 0.5 + 0.5, c.y * 0.5 + 0.5) * f32(textureDimensions(moonMap).x); if (any(u < vec2f(4.0)) || any(u > vec2f(f32(textureDimensions(moonMap).x) - 5.0))) { return vec2f(1.0); }
  let deep = 1.0 / max(length(vec3f(M[0].z, M[1].z, M[2].z)), 1e-6); var s = vec2f(0.0); for (var i = 0; i < 8; i++) { let a = f32(i) * 2.39996; let q = u + vec2f(cos(a), sin(a)) * sqrt((f32(i) + 0.5) / 8.0) * 2.6; let d = textureLoad(moonMap, vec2i(q), 0).r; s += vec2f(select(1.0, 0.0, d < c.z), exp(-max(c.z - d, 0.0) * deep / reach)); } return s / 8.0; }
fn moonRay(p: vec3f) -> f32 { return moonAt(p, 0.0); }
`;
const pulse = (g, t) => { const s = i => .5 + .5 * Math.sin(g.beat[i] * t + g.phase[i]), slow = s(0) ** 1.6; return .48 + .75 * slow * (.45 + .55 * s(1)) + .10 * s(2) * slow; }; // a slow breath, its depth swelling and fading over a longer one, with a faint flutter at the top

// triangles of the solid things, in world space, with a rough paint colour each
export function solids(meshes) {
  const P = [], K = [], paint = n => /^(slab|rock|ledge|pillar|block|boulder|stone)/.test(n) ? [.16, .21, .26] : /^(log|trunk|stump|giant|leaning)/.test(n) ? [.13, .11, .08] : /^(clump|bush|cliff tree)/.test(n) ? [.05, .11, .045] : /^temple|wall|carved|shrine|idol/.test(n) ? [.22, .24, .21] : [.09, .13, .06];
  for (const m of meshes) { const W = m.computeWorldMatrix(true).m, p = m.getVerticesData('position'), I = m.getIndices(), k = paint(m.name); if (!p || !I) continue; const at = i => { const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2]; P.push(x * W[0] + y * W[4] + z * W[8] + W[12], x * W[1] + y * W[5] + z * W[9] + W[13], x * W[2] + y * W[6] + z * W[10] + W[14]); }; for (let t = 0; t < I.length; t += 3) { at(I[t]); at(I[t + 1]); at(I[t + 2]); K.push(k); } }
  return { P: new Float32Array(P), K };
}

export async function createLight(B, scene, { clock, tris, spots, fires, toMoon, swarms = [], shadow = 3072 }) {
  const engine = scene.getEngine(), dev = engine._device, L = toMoon.clone().normalize(), patches = gather(spots), T0 = performance.now();
  const gi = await BitSurfelGI.create(dev, { boundsMin: LO, boundsMax: HI, gridDim: [160, 80, 200], probeDim: [96, 48, 120], maxSurfels: 24576, raysPerSurfel: 8 });
  const built = gi.setStaticMesh(tris.P, null, (p, n, i) => { const k = tris.K[i] ?? [.1, .12, .1], moss = Math.max(0, n[1]) ** 2 * .6; return [k[0] + (.07 - k[0]) * moss, k[1] + (.13 - k[1]) * moss, k[2] + (.05 - k[2]) * moss]; });
  const wrap = (t, three) => { const w = engine.wrapWebGPUTexture(t, false); if (three) { w.is3D = true; w.depth = t.depthOrArrayLayers; w._hardwareTexture.createView({ format: 'rgba16float', dimension: '3d', mipLevelCount: 1, arrayLayerCount: 1 }); } const q = new B.BaseTexture(scene, w); q.wrapU = q.wrapV = q.wrapR = 0; engine.updateTextureSamplingMode(2, w); return q; }, probes = wrap(gi.probeTex, true);
  // numbers that change every frame travel in a small picture, so frozen materials need no new uniforms. Row 0: place and reach; row 1: colour now; row 2: the moon's matrix, then strengths; row 3: fireflies, place and brightness; row 4: their colour
  const data = new Float32Array(WIDE * 5 * 4), nums = B.RawTexture.CreateRGBATexture(data, WIDE, 5, scene, false, false, 1, 1); patches.forEach((g, i) => data.set([...g.p, g.size], 4 * i));

  // fireflies: each wanders round its own spot on slow waves, carried a little by the wind, and lights up and goes dark in its own time
  let seed = 77; const rnd = (a, b) => { seed = (seed * 16807) % 2147483647; return a + (b - a) * seed / 2147483647; }, flies = swarms.flatMap(([lo, hi, n]) => Array.from({ length: n }, () => ({ c: [0, 1, 2].map(k => rnd(lo[k], hi[k])), r: rnd(.5, 1.5), w: [rnd(.25, .5), rnd(.2, .45), rnd(.7, 1.3), rnd(.9, 1.7)], f: [0, 1, 2, 3].map(() => rnd(0, 6.283)), k: rnd(0, 1) }))).slice(0, WIDE);
  flies.forEach((q, i) => data.set([1 - .35 * q.k, .80 + .2 * q.k, .22 + .06 * q.k, 0], 4 * (4 * WIDE + i)));

  // the moon's picture
  const moon = new B.DirectionalLight('moon', L.scale(-1), scene); moon.intensity = 0; moon.position = new B.Vector3(0, 8, 12).add(L.scale(60)); moon.includedOnlyMeshes = [new B.Mesh('no moon', scene)];
  const sg = new B.ShadowGenerator(shadow, moon, true, null, true); sg.filter = 0; sg.bias = 0; sg.normalBias = 0; sg.transparencyShadow = false; const map = sg.getShadowMap(); map.refreshRate = 0;
  const api = { gi, patches, probes, nums, map, toMoon: L, built, on: true, sky: [.20, .31, .42], ground: [.02, .035, .04], moon: [.62, .86, 1.0], strength: { gi: 32, moon: 1.6, glow: 2.4, flyMist: .02, flySurface: .02, flyCore: 3, moonThru: 1.5, gridThru: .8, glowThru: .8 }, flies, every: 2, ms: 0 };

  // squash: open sky is thirty times brighter than the forest floor, and a painter would bring the two closer. (No comments inside this text: Babylon splits it at semicolons.)
  const CODE = `
var giProbe: texture_3d<f32>; var giProbeSampler: sampler; var moonMap: texture_2d<f32>; var nums: texture_2d<f32>;
${MOON_AT}fn gridLight(p0: vec3f, n: vec3f) -> vec3f { let S = ${v3(HI.map((h, i) => h - LO[i]))}; let cell = S / vec3f(96.0, 48.0, 120.0); let u = clamp((p0 + n * 0.75 * length(n * cell) - ${v3(LO)}) / S, vec3f(0.0), vec3f(1.0)); let z = clamp(u.z, 0.5 / 120.0, 1.0 - 0.5 / 120.0);
  let x = textureSampleLevel(giProbe, giProbeSampler, vec3f(u.xy, (select(1.0, 0.0, n.x >= 0.0) + z) / 6.0), 0.0).rgb; let y = textureSampleLevel(giProbe, giProbeSampler, vec3f(u.xy, (select(3.0, 2.0, n.y >= 0.0) + z) / 6.0), 0.0).rgb; let w = textureSampleLevel(giProbe, giProbeSampler, vec3f(u.xy, (select(5.0, 4.0, n.z >= 0.0) + z) / 6.0), 0.0).rgb; let q = n * n; return x * q.x + y * q.y + w * q.z; }
fn nums4(i: i32) -> vec4f { return textureLoad(nums, vec2i(i, 2), 0); }
fn squash(c: vec3f) -> vec3f { return c / (1.0 + 0.75 * max(c.x, max(c.y, c.z))); }
fn glowAt(p: vec3f, n: vec3f) -> vec3f { var s = vec3f(0.0); for (var i = 0; i < ${patches.length}; i++) { let a = textureLoad(nums, vec2i(i, 0), 0); let d = a.xyz + vec3f(0.0, a.w * 0.6, 0.0) - p; let r2 = dot(d, d); if (r2 > 9.0) { continue; } let r = sqrt(r2); let face = max(dot(n, d / max(r, 1e-4)) * 0.75 + 0.25, 0.0); let fade = 1.0 - r2 / 9.0; s += textureLoad(nums, vec2i(i, 1), 0).rgb * face * fade * fade * a.w * a.w / (r2 + 0.35 * a.w * a.w + 0.004); } let K = textureLoad(nums, vec2i(5, 2), 0); for (var i = 0; i < ${flies.length}; i++) { let a = textureLoad(nums, vec2i(i, 3), 0); let d = a.xyz - p; let r2 = dot(d, d); if (r2 > 2.2 || a.w < 0.02) { continue; } let fade = 1.0 - r2 / 2.2; s += textureLoad(nums, vec2i(i, 4), 0).rgb * (a.w * K.y * fade * fade * max(dot(n, d) / sqrt(r2 + 1e-5) * 0.8 + 0.2, 0.0) / (r2 + 0.02)); } return s; }
fn beatAt(p: vec3f) -> f32 { var best = 1e9; var w = 1.0; for (var i = 0; i < ${patches.length}; i++) { let d = distance(textureLoad(nums, vec2i(i, 0), 0).xyz, p); if (d < best) { best = d; w = textureLoad(nums, vec2i(i, 1), 0).w; } } return w; }
`;
  api.code = CODE;
  class Lit extends B.MaterialPluginBase {
    constructor(m, kind) { super(m, 'Lit', 200, { LIT: false, LITLEAF: false, LITBUSH: false, LITGLOW: false }); this.kind = kind; this._enable(true); }
    isCompatible(l) { return l === B.ShaderLanguage.WGSL; } getClassName() { return 'Lit'; }
    prepareDefines(d) { d.LIT = true; d.LITLEAF = this.kind === 'leaf'; d.LITBUSH = this.kind === 'bush'; d.LITGLOW = this.kind === 'glow'; }
    getSamplers(s) { s.push('giProbe', 'moonMap', 'nums'); } isReadyForSubMesh() { return map.isReady(); }
    bindForSubMesh(u) { u.setTexture('giProbe', probes); u.setTexture('moonMap', map); u.setTexture('nums', nums); }
    getCustomCode(type) { return type !== 'fragment' ? null : { CUSTOM_FRAGMENT_DEFINITIONS: CODE, '!#ifdef EMISSIVEASILLUMINATION\\nvar finalDiffuse': `{ let pw = fragmentInputs.vPositionW; let k = textureLoad(nums, vec2i(4, 2), 0); let L = ${v3([L.x, L.y, L.z])};
let look = normalize(pw - scene.vEyePosition.xyz);
#ifdef LITLEAF
let nv = select(normalW, -normalW, dot(normalW, look) > 0.0); let nl = dot(nv, L); let lam = max(nl, 0.0) * 0.8 + 0.12; let off = L * 0.12; let leafy = 0.85; let back = 0.25 + 0.75 * max(-nl, 0.0); let reach = 0.30;
#elif defined(LITBUSH)
let nv = normalW; let nl = dot(normalW, L); let lam = max(nl, 0.0); let off = normalW * 0.07 + L * 0.05; let leafy = smoothstep(0.0, 0.05, baseColor.g - max(baseColor.r * 0.95, baseColor.b)); let back = 0.55 - 0.45 * nl; let reach = 0.55;
#elif defined(LITGLOW)
let nv = normalW; let nl = dot(normalW, L); let lam = max(nl, 0.0); let off = L * 0.03; let leafy = 0.6; let back = 0.5 - 0.5 * nl; let reach = 0.10;
#else
let nv = normalW; let nl = dot(normalW, L); let lam = max(nl, 0.0); let off = normalW * 0.07 + L * 0.05;
#endif
var sh = 0.0;
#if defined(LITLEAF) || defined(LITBUSH) || defined(LITGLOW)
let thru = nums4(6); let ahead = 0.5 + 0.5 * dot(look, L); let m2 = moonThrough(pw + off, reach); sh = m2.x;
let behind = ${v3(api.moon)} * (m2.y * back * (0.3 + 0.9 * ahead * ahead) * k.y * thru.x) + squash(gridLight(pw, -nv) * k.x) * thru.y + glowAt(pw, -nv) * (k.z * thru.z);
#ifdef LITGLOW
diffuseBase += behind * leafy;
#else
diffuseBase += behind * leafy * vec3f(1.10, 1.30, 0.42);
#endif
#else
if (lam > 0.0) { sh = moonAt(pw + off, 2.6); }
#endif
diffuseBase += ${v3(api.moon)} * (lam * sh * k.y) + squash(gridLight(pw, nv) * k.x) + glowAt(pw, nv) * k.z;
#ifdef LITGLOW
emissiveColor *= beatAt(pw);
#endif
}
#ifdef EMISSIVEASILLUMINATION

var finalDiffuse` }; }
  }
  api.attach = () => { let n = 0; for (const m of scene.materials) if (m instanceof B.StandardMaterial && !m.disableLighting && !/^(far|around)/.test(m.name)) { const N = m.name; new Lit(m, /^(cap|stem|mushrooms)/.test(N) ? 'glow' : /^(bush|cliff-tree|giant-tree)/.test(N) ? 'bush' : /head/.test(N) ? 'solid' : /^(blade|plants|leaf|clump|vines|ivy|moss|hanging|ferns|broad|pads|cattail)/.test(N) ? 'leaf' : 'solid'); n++; } return n; };
  api.shoot = async list => { map.renderList = list; sg.getTransformMatrix(); for (let i = 0; i < 200 && !map.isReadyForRendering(); i++) await new Promise(r => setTimeout(r, 25)); map.render(); sg.getTransformMatrix().toArray(data, 4 * 2 * WIDE); moon.setEnabled(false); };

  // per frame
  const boxes = patches.slice(0, 12 - fires.length); let tick = 0;
  api.advance = () => { const t = clock.t, S = api.strength; for (const [i, g] of patches.entries()) { g.now = pulse(g, t); data.set([.10 * 9 * g.now, .80 * 9 * g.now, .86 * 9 * g.now, g.now], 4 * (WIDE + i)); } data.set([S.gi, S.moon, S.glow * .16, 0], 4 * (2 * WIDE + 4)); data.set([S.flyMist, S.flySurface, S.flyCore, 0], 4 * (2 * WIDE + 5)); data.set([S.moonThru, S.gridThru, S.glowThru, 0], 4 * (2 * WIDE + 6));
    for (const [i, q] of flies.entries()) { const s = (a, b) => Math.sin(q.w[a] * t + q.f[b]), v = scene.wind?.at(...q.c) ?? [0, 0], on = .5 + .5 * Math.sin(q.w[3] * t + q.f[3]); data.set([q.c[0] + q.r * (s(0, 0) + .35 * s(2, 1)) + .12 * v[0], Math.max(.25, q.c[1] + .45 * q.r * (s(1, 2) + .4 * s(2, 0))), q.c[2] + q.r * (s(1, 1) + .35 * s(0, 2)) + .12 * v[1], on * on * (3 - 2 * on)], 4 * (3 * WIDE + i)); }
    nums.update(data);
    if (tick++ % api.every) return; gi.setDynamicBoxes([...fires.map((q, i) => { const w = q.r * (1 + .10 * Math.sin(t * 9 + i * 2) + .07 * Math.sin(t * 15.7 + i)); return { center: [q.p.x, q.p.y + .8 * q.r, q.p.z], halfExtents: [.45 * q.r, .6 * q.r, .45 * q.r], color: [0, 0, 0], emissive: [26 * w, 9.5 * w, 2.2 * w] }; }), ...boxes.map(g => { const h = Math.max(.13, g.size * .5); return { center: [g.p[0], g.p[1] + h, g.p[2]], halfExtents: [h, h, h], color: [0, 0, 0], emissive: [.15 * 5 * g.now, 1.05 * 5 * g.now, 1.15 * 5 * g.now] }; })]);
    const e = dev.createCommandEncoder(); gi.step(e, { sunDir: [L.x, L.y, L.z], sunColor: api.moon.map(v => v * 1.1), skyColor: api.sky, skyBottom: api.ground, bounceGain: 1, emaAlpha: .035, relightTurns: 4 }); dev.queue.submit([e.finish()]); };
  api.ms = Math.round(performance.now() - T0); return api;
}
