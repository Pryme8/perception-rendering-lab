// One wind for the whole scene, a function of place and time only: gust fronts that travel downwind, plus two sizes of swirling
// turbulence (the curl of a noise field, so the air flows round itself instead of bunching up). The same field is written twice,
// (every plant takes its wind at its root, carried in a second pair of texture coordinates, so its parts stay together)
// for the graphics card (WIND) and for the few things the processor moves (createWind().at).
// How far a vertex gives way is carried in the length of its normal, which every pass already reads: 1 + f for things that stand,
// 6 + f for things that hang, f in metres for a full gust. So the picture, the mirror and the depth and blend pass all bend alike.
export const WIND = `
fn wh(i: vec2f) -> f32 { var n = (u32(i32(i.x)) * 1597334677u) ^ (u32(i32(i.y)) * 3812015801u); n = (n ^ (n >> 15u)) * 2246822519u; n = (n ^ (n >> 13u)) * 3266489917u; return f32((n ^ (n >> 16u)) >> 8u) / 16777216.0; }
fn wn(p: vec2f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f); return mix(mix(wh(i), wh(i + vec2f(1, 0)), u.x), mix(wh(i + vec2f(0, 1)), wh(i + vec2f(1, 1)), u.x), u.y); }
fn windGust(p: vec2f, t: f32) -> f32 { let q = p - vec2f(WDX, WDZ) * t * 3.4; return 0.22 + 0.78 * smoothstep(0.34, 0.8, wn(q * vec2f(0.085, 0.085)) * 0.72 + wn(q * 0.21 + 9.0) * 0.28); }
fn windCurl(q: vec2f) -> vec2f { let a = wn(q); return vec2f(wn(q + vec2f(0.0, 0.2)) - a, a - wn(q + vec2f(0.2, 0.0))) * 5.0; }
fn windAt(p: vec3f, t: f32) -> vec2f { let d = vec2f(WDX, WDZ); let g = windGust(p.xz, t); let q = p.xz - d * t * 2.3; let h = vec2f(p.y * 0.4, 0.0);
  let c = windCurl(q * 0.42 + h) * 0.30 + windCurl(q * 1.15 + h + vec2f(t * 0.5, 17.0)) * 0.13; return (d * (0.62 * g - 0.12) + c * (0.35 + 0.65 * g)) * (0.6 + 0.4 * smoothstep(0.0, 7.0, p.y)); }`;
const BEND = `
fn windRoot(u: vec2f) -> vec3f { return vec3f(floor(u.x) / 32.0 - 90.0, fract(u.x) * 64.0 - 2.0, u.y); }
fn windBend(p: vec3f, o: vec3f, up: vec3f, n: f32, t: f32, amount: f32) -> vec3f { if (n < 1.004) { return p; } let hang = n > 5.0; let f = select(n - 1.0, n - 6.0, hang) * length(up); if (f < 0.0005) { return p; }
  let w = windAt(o, t - 0.45 * min(f, 0.8)); let tw = 6.2832 * wn(o.xz * 0.8); let g = length(w);
  var d = w + vec2f(sin(t * 2.3 + tw), cos(t * 1.9 + tw)) * 0.10 * (0.25 + g) + vec2f(sin(t * 7.1 + o.x * 5.0 + tw - f * 5.0), sin(t * 6.3 + o.z * 5.0 - f * 5.0)) * 0.035 * g; // the push, the plant swinging back, and a flutter
  d *= amount * 1.4; let l2 = dot(d, d); let y = 0.5 * l2 * f; return p + vec3f(d.x * f, select(-y, y, hang), d.y * f); } // the tip follows an arc: down for grass, up for moss
`;
export function createWind(B, scene, { dir = [.93, .37], amount = 1 } = {}) {
  const L = Math.hypot(...dir), dx = dir[0] / L, dz = dir[1] / L, put = s => s.replaceAll('WDX', dx.toFixed(4)).replaceAll('WDZ', dz.toFixed(4)), code = put(WIND), S = B.ShaderStore.ShadersStoreWGSL;
  for (const [n, flag] of [['defaultVertexShader', 'NORMAL'], ['geometryVertexShader', 'HAS_NORMAL_ATTRIBUTE']]) { const s = S[n], re = /var worldPos\s*:\s*vec4f\s*=[^;]*;/; if (!re.test(s) || !s.includes('@vertex')) throw Error('wind: ' + n + ' has changed');
    S[n] = s.replace(re, m => m + `\n#ifdef ${flag}\nvar windO = worldPos.xyz;\n#ifdef UV2\nwindO = windRoot(vertexInputs.uv2);\n#else\n#ifdef INSTANCES\nwindO = finalWorld[3].xyz;\n#endif\n#endif\nworldPos = vec4f(windBend(worldPos.xyz, windO, finalWorld[1].xyz, length(vertexInputs.normal), scene.taaJitter.x, scene.taaJitter.y), 1.0);\n#endif\n`).replace('@vertex', code + BEND + '@vertex');
    if (n === 'geometryVertexShader') { const own = /vertexOutputs\.position\s*=\s*scene\.viewProjection\s*\*\s*finalWorld\s*\*\s*vec4f\(positionUpdated,\s*1\.0\)\s*;/; if (!own.test(S[n])) throw Error('wind: ' + n + ' has changed'); S[n] = S[n].replace(own, 'vertexOutputs.position = scene.viewProjection * worldPos;'); } } // this pass draws from the unbent point unless told otherwise, and then effects are cut out where the plant used to be
  // time and strength travel in a field of the shared scene data that only temporal anti-aliasing uses, and this scene has none
  const base = B.Scene.prototype.finalizeSceneUbo; scene.finalizeSceneUbo = function () { const u = this.getSceneUniformBuffer(), own = Object.getOwnPropertyDescriptor(u, 'update'); u.update = () => {}; try { base.call(this); } finally { if (own) Object.defineProperty(u, 'update', own); else delete u.update; } u.updateFloat2('taaJitter', w.t, w.amount); u.update(); return u; }; // one upload with everything in it: with a second one, the first mesh of every pass is drawn without wind
  const hash = (x, y) => { let n = (Math.imul(x | 0, 1597334677) ^ Math.imul(y | 0, 3812015801)) >>> 0; n = Math.imul(n ^ (n >>> 15), 2246822519) >>> 0; n = Math.imul(n ^ (n >>> 13), 3266489917) >>> 0; return ((n ^ (n >>> 16)) >>> 8) / 16777216; };
  const noise = (x, y) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g), a = hash(i, j), b = hash(i + 1, j), c = hash(i, j + 1), d = hash(i + 1, j + 1); return (a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v; };
  const step = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); }, curl = (x, y) => { const a = noise(x, y); return [(noise(x, y + .2) - a) * 5, (a - noise(x + .2, y)) * 5]; };
  const gust = (x, z, t) => { const a = x - dx * t * 3.4, b = z - dz * t * 3.4; return .22 + .78 * step(.34, .8, noise(a * .085, b * .085) * .72 + noise(a * .21 + 9, b * .21 + 9) * .28); };
  const at = (x, y, z, t = w.t) => { const g = gust(x, z, t), a = x - dx * t * 2.3, b = z - dz * t * 2.3, h = y * .4, c = curl(a * .42 + h, b * .42), e = curl(a * 1.15 + h + t * .5, b * 1.15 + 17), k = .35 + .65 * g, s = (.6 + .4 * step(0, 7, y)) * w.amount; return [(dx * (.62 * g - .12) + (c[0] * .3 + e[0] * .13) * k) * s, (dz * (.62 * g - .12) + (c[1] * .3 + e[1] * .13) * k) * s]; };
  const w = { t: 0, amount, drift: 0, code, at, gust, tick(t) { const dt = Math.min(Math.max(t - w.t, 0), .2); w.t = t; w.drift += dt * (.25 + 1.5 * gust(0, 10, t)) * w.amount; } }; return w;
}
// the root of a plant, packed for windRoot: x to 3 cm and height to 12 cm in one number, z in the other
export const rootOf = (x, y, z) => [Math.round((x + 90) * 32) + Math.min(Math.max(Math.round((y + 2) * 8), 0), 511) / 512, z];
// Give a mesh its flex: fn(x, y, z, i) in metres of the mesh's own size
export function limber(B, mesh, fn, hang = false) { const p = mesh.getVerticesData('position'), n = Float32Array.from(mesh.getVerticesData('normal')); for (let i = 0; i < n.length; i += 3) { const f = Math.max(0, fn(p[i], p[i + 1], p[i + 2], i / 3)), k = (f > 0 ? (hang ? 6 : 1) + f : 1) / (Math.hypot(n[i], n[i + 1], n[i + 2]) || 1); n[i] *= k; n[i + 1] *= k; n[i + 2] *= k; } mesh.setVerticesData('normal', n); return mesh; }
