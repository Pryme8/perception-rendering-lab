// Water, waterfall, mist and flame for the rough scene, in WGSL. Stand-ins until our own smoke, fire and light systems go in.
const NOISE = `
fn h2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn vn(p: vec2f) -> f32 { let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2f(1, 0)), u.x), mix(h2(i + vec2f(0, 1)), h2(i + vec2f(1, 1)), u.x), u.y); }
fn fbm(p: vec2f) -> f32 { return vn(p) * 0.55 + vn(p * 2.1 + 7.3) * 0.28 + vn(p * 4.3 + 3.1) * 0.17; }`;
const VERT = `attribute position: vec3<f32>; attribute uv: vec2<f32>; uniform world: mat4x4<f32>; uniform viewProjection: mat4x4<f32>; varying vUV: vec2<f32>; varying vW: vec3<f32>; varying vC: vec4<f32>;
@vertex fn main(input: VertexInputs) -> FragmentInputs { let w = uniforms.world * vec4f(vertexInputs.position, 1.0); vertexOutputs.position = uniforms.viewProjection * w; vertexOutputs.vC = vertexOutputs.position; vertexOutputs.vW = w.xyz; vertexOutputs.vUV = vertexInputs.uv; }`;
const HEAD = `varying vUV: vec2<f32>; varying vW: vec3<f32>; varying vC: vec4<f32>; uniform time: f32; uniform eye: vec3<f32>; uniform fogC: vec3<f32>; uniform fogD: f32;`;
const FOG = `fn fogK(w: vec3f) -> f32 { let d = distance(w, uniforms.eye) * uniforms.fogD; return clamp(exp(-d * d), 0.0, 1.0); }`;
function make(B, scene, name, decl, body, o = {}, uniforms = [], samplers = [], textures = []) {
  const W = scene.wind, wind = W?.code ?? '', bent = o.sway && W ? VERT.replace('@vertex', 'uniform time: f32; uniform gale: f32;' + wind + '\n@vertex').replace('let w =', 'var w =').replace('vertexOutputs.position =', `let b = windAt(w.xyz, uniforms.time) * uniforms.gale * ${o.sway.toFixed(2)} * vertexInputs.uv.y * vertexInputs.uv.y; w = vec4f(w.x + b.x, w.y - 0.3 * length(b), w.z + b.y, 1.0); vertexOutputs.position =`) : VERT;
  const m = new B.ShaderMaterial(name, scene, { vertexSource: bent, fragmentSource: HEAD + 'uniform drift: f32; uniform gale: f32;' + wind + '\n' + decl + NOISE + FOG + `@fragment fn main(input: FragmentInputs) -> FragmentOutputs { ${body} }` }, { attributes: ['position', 'uv'], uniforms: ['world', 'viewProjection', 'time', 'eye', 'fogC', 'fogD', 'drift', 'gale', ...uniforms], samplers, textures, needAlphaBlending: !!o.alpha, shaderLanguage: B.ShaderLanguage.WGSL });
  m.backFaceCulling = false; if (o.alpha) m.disableDepthWrite = true;
  m.onBindObservable.add(() => { const e = m.getEffect(); e.setFloat('time', (scene.metadata?.t ?? 0) + (o.phase ?? 0)); e.setFloat('drift', W?.drift ?? scene.metadata?.t ?? 0); e.setFloat('gale', W?.amount ?? 0); e.setVector3('eye', scene.activeCamera.globalPosition); e.setColor3('fogC', scene.fogColor); e.setFloat('fogD', scene.fogDensity); }); return m;
}
// The river: what the mirror sees, bent by the waves, over water you can look into. Light from below is swallowed with depth; fireflies are mirrored one by one.
export function waterMaterial(B, scene, mirror, flies = 0) {
  const m = make(B, scene, 'water', 'var mirSampler: sampler; var mir: texture_2d<f32>; var rippleSampler: sampler; var ripple: texture_2d<f32>; var bed: texture_2d<f32>; var nums: texture_2d<f32>;', `
  let p = input.vW.xz; let t = uniforms.time; let d = distance(input.vW, uniforms.eye);
  let q = p * vec2f(0.55, 2.1); let e = 0.08; let a = fbm(q + vec2f(t * 0.05, t * 0.16)); let bx = fbm(q + vec2f(e + t * 0.05, t * 0.16)) - a; let bz = fbm(q + vec2f(t * 0.05, e + t * 0.16)) - a;
  let s = vec2f(input.vC.x, input.vC.y) / input.vC.w * 0.5 + 0.5; let k = 0.55 / (1.0 + d * 0.06)${scene.wind ? ' * mix(1.0, 0.55 + 1.1 * windGust(p, t), uniforms.gale)' : ''};
  let ru = (p - vec2f(0.0, 10.0)) / 64.0 + 0.5; let rp = textureSampleLevel(ripple, rippleSampler, ru, 0.0); let wave = clamp(rp.yz * 2.2, vec2f(-0.35), vec2f(0.35)); // waves and foam made by the falls: falls.js
  let r = textureSampleLevel(mir, mirSampler, clamp(vec2f(s.x + (bx * k * 0.5 + wave.x * 0.4), s.y + bz * k + wave.y * 0.6), vec2f(0.002), vec2f(0.998)), 0.0).rgb;
  let v = normalize(uniforms.eye - input.vW); let fr = 0.09 + 0.91 * pow(1.0 - clamp(v.y, 0.0, 1.0), 3.0);
  let under = textureLoad(bed, vec2i(input.position.xy), 0).r; let far = select(max(under - input.vC.w, 0.0) * d / input.vC.w, 40.0, under <= 0.01);
  let clear = exp(-far * vec3f(0.95, 0.42, 0.52)); let through = clear.g * (1.0 - fr * 0.92); var c = r * fr * 0.92 + vec3f(0.012, 0.05, 0.065) * (1.0 - fr * 0.92) * (1.0 - clear.g); var solid = 1.0 - through;
  { let n = normalize(vec3f(-bx * k * 1.4 - wave.x, 1.0, -bz * k * 1.4 - wave.y)); let m = reflect(-v, n); let K = textureLoad(nums, vec2i(5, 2), 0); for (var i = 0; i < FLIES; i++) { let a = textureLoad(nums, vec2i(i, 3), 0); if (a.w < 0.02) { continue; } let o = a.xyz - input.vW; let b = dot(o, m); if (b < 0.0) { continue; } let h2 = max(dot(o, o) - b * b, 0.0); if (h2 > 1.0) { continue; } let g = max(0.03, (b + d) * 0.0022); c += textureLoad(nums, vec2i(i, 4), 0).rgb * (a.w * (0.35 + fr) * (0.55 * K.z * exp(-h2 / (g * g)) + 0.05 * exp(-h2 * 9.0))); } }
  let line = smoothstep(0.69, 0.73, fbm(vec2f(p.x * 0.5, p.y * 3.4) + vec2f(t * 0.03, -t * 0.12))) * smoothstep(2.0, 9.0, d) * 0.22; c += line * (r * 1.4 + vec3f(0.03, 0.09, 0.1));
  c += vec3f(0.10, 0.17, 0.20) * smoothstep(0.03, 0.06, wave.y - wave.x) ; // the lit side of a wave
  let froth = rp.w * 1.25 - fbm(p * 2.6 + vec2f(t * 0.05, t * 0.35)) * 0.75 - vn(p * 9.0 + vec2f(0.0, t * 0.35)) * 0.25; let day = vec3f(0.42, 0.60, 0.67) + r * 0.35; let f1 = smoothstep(0.02, 0.07, froth) * 0.8; let f2 = smoothstep(0.26, 0.32, froth); c = mix(mix(c, day * 0.62, f1), day * 1.05, f2); solid = max(solid, max(f1 * 0.75, f2));
  let haze = fogK(input.vW); fragmentOutputs.color = vec4f(mix(uniforms.fogC, c, haze), mix(1.0, solid, haze));`.replace('FLIES', flies), { alpha: true }, [], ['mir'], ['ripple', 'bed', 'nums']); m.alphaMode = 7; m.disableDepthWrite = false; m.forceDepthWrite = true; const none = B.RawTexture.CreateRGBATexture(new Float32Array(4), 1, 1, scene, false, false, 1, 1); m.setTexture('bed', none); m.setTexture('nums', none); m.setTexture('ripple', B.RawTexture.CreateRGBATexture(new Uint8Array(4), 1, 1, scene, false, false, 1)); m.setTexture('mir', mirror); return m;
}
export const fallMaterial = (B, scene) => make(B, scene, 'fall', '', `
  let u = input.vUV; let t = uniforms.time; let y = pow(u.y, 0.7);
  let n = fbm(vec2f(u.x * 13.0, y * 2.2 - t * 1.1)); let f = fbm(vec2f(u.x * 30.0 + 5.0, y * 3.6 - t * 1.9));
  let k = n * 0.6 + f * 0.4; var c = mix(vec3f(0.13, 0.28, 0.36), vec3f(0.27, 0.46, 0.55), smoothstep(0.38, 0.46, k)); c = mix(c, vec3f(0.55, 0.72, 0.8), smoothstep(0.55, 0.6, k));
  let edge = 1.0 - smoothstep(0.32, 0.5, abs(u.x - 0.5) + (n - 0.5) * 0.3); let a = edge * mix(0.95, 0.3, smoothstep(0.75, 1.0, u.y)) * smoothstep(0.0, 0.07, u.y + (n - 0.5) * 0.05);
  fragmentOutputs.color = vec4f(mix(uniforms.fogC, c, fogK(input.vW)), a);`, { alpha: 1 });
export function mistMaterial(B, scene, color, alpha, phase = 0, wisps = 1) {
  const m = make(B, scene, 'mist', 'uniform tint: vec3<f32>; uniform amount: f32; uniform wisps: f32; uniform reach: f32; var zbuf: texture_2d<f32>;', `
  let u = input.vUV; let t = uniforms.time; let r = length((u - 0.5) * 2.0); let n = fbm(vec2f(u.x * 3.4 - uniforms.drift * 0.09 + uniforms.time * 0.01, u.y * 4.0 - t * 0.03));
  var a = pow(clamp(1.0 - r, 0.0, 1.0), 1.5) * mix(1.0, smoothstep(0.2, 0.75, n) * 1.6, uniforms.wisps) * uniforms.amount; let z = textureLoad(zbuf, vec2i(fragmentInputs.position.xy), 0).r; let solid = z > 0.01 && uniforms.reach > 0.0;
  a *= select(1.0, smoothstep(0.0, uniforms.reach, z - input.vC.w), solid) * smoothstep(1.0, 6.0, input.vC.w); // fades where it nears something solid, so no sheet ends in a hard line
  fragmentOutputs.color = vec4f(uniforms.tint, clamp(a, 0.0, 1.0));`, { alpha: 1, phase }, ['tint', 'amount', 'wisps', 'reach'], [], ['zbuf']);
  const blank = scene.blankDepth ??= B.RawTexture.CreateRTexture(new Float32Array([0]), 1, 1, scene, false, false, 1, 1); m.setTexture('zbuf', blank); m.onBindObservable.add(() => m.getEffect().setFloat('reach', scene._mirroredCameraPosition ? 0 : 4)); // the depth picture belongs to the main view only
  m.setColor3('tint', new B.Color3(...color)); m.setFloat('amount', alpha); m.setFloat('wisps', wisps); return m;
}
export function flameMaterial(B, scene, frames) {
  const n = frames.length, m = make(B, scene, 'flame', frames.map((_, i) => `var f${i}Sampler: sampler; var f${i}: texture_2d<f32>;`).join(''), `
  let t = uniforms.time + dot(floor(input.vW.zz * 0.11), vec2f(1.7, 0.9)); let u = input.vUV + vec2f((fbm(vec2f(input.vUV.x * 3.0, input.vUV.y * 3.0 - t * 2.4)) - 0.5) * 0.2 * input.vUV.y, 0.0);
  let k = i32(floor(t * 9.0)) % ${n}; ${frames.map((_, i) => `let c${i} = textureSampleLevel(f${i}, f${i}Sampler, u, 0.0);`).join('')} var c = c0; ${frames.slice(1).map((_, i) => `if (k == ${i + 1}) { c = c${i + 1}; }`).join(' ')}
  fragmentOutputs.color = vec4f(c.rgb * 1.7, c.a * step(0.0, u.x) * step(u.x, 1.0));`, { alpha: 1, sway: .95 }, [], frames.map((_, i) => 'f' + i));
  frames.forEach((f, i) => { f.wrapU = f.wrapV = 0; m.setTexture('f' + i, f); }); return m;
}
