// Bounced light for the kilometre grid, traced at one point per block of pixels.
//   1. trace     : one representative pixel per scale x scale block, `rays` rays
//   2. filter    : two edge-aware passes on that small grid, weighted by plane distance and normal
//   3. upsample  : each pixel mixes the nearby small-grid points that lie on its own surface;
//                  pixels with no such point (thin parts, outlines) can trace a few rays themselves
// The full-resolution path in clipmap-world-shaders.js is not touched by this file.
import { COMMON_WGSL, BIT_DDA_WGSL } from './clipmap-world-shaders.js';

const helpers = (scale) => /* wgsl */ `
const SCALE: i32 = ${scale};
fn fullSize() -> vec2i { return vec2i(params.screenSplit.xy); }
fn lowSize() -> vec2i { return (fullSize() + vec2i(SCALE - 1)) / SCALE; }
fn repPixel(c: vec2i) -> vec2i { return min(c * SCALE + vec2i(SCALE / 2), fullSize() - vec2i(1)); }
fn viewDir(p: vec2i) -> vec3f {
  let uv = (vec2f(p) + 0.5) / params.screenSplit.xy;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanFov = params.camFwdFov.w;
  return normalize(params.camFwdFov.xyz + params.camRightAspect.xyz * (ndc.x * tanFov * params.camRightAspect.w)
    + params.camUpExpo.xyz * (ndc.y * tanFov));
}
`;

const GATHER = /* wgsl */ `
fn gather(hitPos: vec3f, n: vec3f, seed: vec2u, numRays: i32) -> vec4f {
  let sunDir = params.sunDirBreach.xyz;
  let minC = params.misc0.y;
  let maxC = params.misc0.z;
  let cInfo = pointCascadeInfo(hitPos, minC, maxC);
  let baseCasc = u32(cInfo.x);
  if (baseCasc > maxC) {
    return vec4f(evalSkyRadiance(normalize(vec3f(n.x * 0.5, max(0.18, n.y * 0.75 + 0.25), n.z * 0.5)), sunDir, false), 1.0);
  }
  var rng = hashU32(seed.x * 1973u + seed.y * 9277u + params.misc0.x * 26699u + 1337u);
  let rot = rand01(&rng);
  var sum = vec3f(0.0);
  mayLeaveSolid = true;
  for (var r = 0; r < numRays; r++) {
    let u1 = (f32(r) + rand01(&rng)) / f32(numRays);
    let u2 = fract(rot + f32(r) * 0.61803398875 + rand01(&rng) * 0.125);
    let dir = cosineSampleHemisphere(u1, u2, n);
    var c = baseCasc;
    if (cInfo.y > 0.001 && baseCasc < maxC && (f32(r) + 0.5) / f32(numRays) < cInfo.y) { c = baseCasc + 1u; }
    let vSz = params.cascVoxSize[c].xyz;
    let bias = max(vSz.x, vSz.y) * select(1.48, 1.28, c == 0u);
    sum += traceGiBitDDA(hitPos + n * bias + dir * (bias * 0.25), dir, c, maxC, sunDir).radiance;
  }
  return vec4f(sum / f32(numRays), clamp((f32(baseCasc) + cInfo.y) * 0.25, 0.0, 1.0));
}
`;

export const makeLowTrace = (scale, rays) => /* wgsl */ `
${COMMON_WGSL}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> occBricks: array<vec2u>;
@group(0) @binding(2) var<storage, read> radCache: array<u32>;
@group(0) @binding(3) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(4) var giOutTex: texture_storage_2d<rgba16float, write>;
${BIT_DDA_WGSL}
${helpers(scale)}
${GATHER}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (any(c >= lowSize())) { return; }
  let p = repPixel(c);
  let nd = textureLoad(gNormDepthTex, p, 0);
  if (nd.w < 0.0) { textureStore(giOutTex, c, vec4f(0.0, 0.0, 0.0, 1.0)); return; }
  let hitPos = params.camPosTime.xyz + viewDir(p) * nd.w;
  textureStore(giOutTex, c, gather(hitPos, normalize(nd.xyz), gid.xy, ${rays}));
}
`;

export const makeLowFilter = (scale) => /* wgsl */ `
${COMMON_WGSL}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var giInTex: texture_2d<f32>;
@group(0) @binding(2) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(3) var giOutTex: texture_storage_2d<rgba16float, write>;
${helpers(scale)}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let lo = lowSize();
  if (any(c >= lo)) { return; }
  let p = repPixel(c);
  let nd = textureLoad(gNormDepthTex, p, 0);
  let g0 = textureLoad(giInTex, c, 0);
  if (nd.w < 0.0) { textureStore(giOutTex, c, g0); return; }
  let n0 = normalize(nd.xyz);
  let p0 = viewDir(p) * nd.w;
  let invPlane = 1.0 / (0.012 * nd.w + 0.03);
  let invReach = 1.0 / (0.10 * nd.w + 0.25);
  let stepSz = i32(max(1u, params.misc1.z));
  var kW = array<f32, 3>(1.0, 0.65, 0.25);
  var sum = g0.rgb;
  var sumW = 1.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let q = c + vec2i(dx, dy) * stepSz;
      if (any(q < vec2i(0)) || any(q >= lo)) { continue; }
      let qp = repPixel(q);
      let qn = textureLoad(gNormDepthTex, qp, 0);
      if (qn.w < 0.0) { continue; }
      let d = viewDir(qp) * qn.w - p0;
      let wt = kW[abs(dx)] * kW[abs(dy)] * pow(max(dot(n0, normalize(qn.xyz)), 0.0), 24.0)
        * exp(-abs(dot(n0, d)) * invPlane - length(d) * invReach);
      if (wt > 1e-4) { sum += textureLoad(giInTex, q, 0).rgb * wt; sumW += wt; }
    }
  }
  textureStore(giOutTex, c, vec4f(sum / sumW, g0.a));
}
`;

// fillRays = 0: pixels without a matching point take the closest match instead of tracing
export const makeLowUpsample = (scale, fillRays) => /* wgsl */ `
${COMMON_WGSL}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> occBricks: array<vec2u>;
@group(0) @binding(2) var<storage, read> radCache: array<u32>;
@group(0) @binding(3) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(4) var giLowTex: texture_2d<f32>;
@group(0) @binding(5) var giOutTex: texture_storage_2d<rgba16float, write>;
${BIT_DDA_WGSL}
${helpers(scale)}
${GATHER}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let p = vec2i(gid.xy);
  if (any(p >= fullSize())) { return; }
  let nd = textureLoad(gNormDepthTex, p, 0);
  if (nd.w < 0.0) { textureStore(giOutTex, p, vec4f(0.0, 0.0, 0.0, 1.0)); return; }
  let n0 = normalize(nd.xyz);
  let p0 = viewDir(p) * nd.w;
  let invPlane = 1.0 / (0.012 * nd.w + 0.03);
  let lo = lowSize();
  let f = (vec2f(p) - f32(SCALE / 2)) / f32(SCALE);
  let base = vec2i(floor(f));
  let fr = f - floor(f);
  var sum = vec4f(0.0);
  var sumW = 0.0;
  // the four surrounding points, then a ring around them if they do not match this surface
  for (var ring = 0; ring < 2; ring++) {
    for (var j = -ring; j <= 1 + ring; j++) {
      for (var i = -ring; i <= 1 + ring; i++) {
        if (ring == 1 && i >= 0 && i <= 1 && j >= 0 && j <= 1) { continue; }
        let q = base + vec2i(i, j);
        if (any(q < vec2i(0)) || any(q >= lo)) { continue; }
        let qp = repPixel(q);
        let qn = textureLoad(gNormDepthTex, qp, 0);
        if (qn.w < 0.0) { continue; }
        let d = viewDir(qp) * qn.w - p0;
        let tent = max(vec2f(0.02), 1.0 - abs(vec2f(f32(i), f32(j)) - fr));
        let nd0 = max(dot(n0, normalize(qn.xyz)), 0.0);
        // the small second term lets a pixel on a corner borrow from both faces that meet there
        let wt = tent.x * tent.y * (pow(nd0, 12.0) + 0.05 * nd0 * nd0) * exp(-abs(dot(n0, d)) * invPlane);
        sum += textureLoad(giLowTex, q, 0) * wt;
        sumW += wt;
      }
    }
    if (sumW > 0.04) { break; }
  }
  if (sumW > ${fillRays > 0 ? '0.002' : '1e-12'}) { textureStore(giOutTex, p, vec4f(sum.rgb / sumW, min(sum.a / sumW, 1.0))); return; }
  // .a = 2 marks a pixel that traced for itself (counted by the study)
  let g = gather(params.camPosTime.xyz + p0, n0, gid.xy, ${Math.max(fillRays, 1)});
  textureStore(giOutTex, p, vec4f(g.rgb, 2.0));
}
`;

// Blend over time on the small grid: find where each traced point was on screen last frame, keep that light if it
// lay on the same surface, and hold it inside the range of the new samples around it so changes come through.
// History is stored before filtering. .a of the light = number of frames blended.
export const makeLowTemporal = (scale) => /* wgsl */ `
${COMMON_WGSL}
struct Prev { pos: vec4f, fwd: vec4f, right: vec4f, up: vec4f }; // pos.w = 1 when history may be used
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> prev: Prev;
@group(0) @binding(2) var giInTex: texture_2d<f32>;
@group(0) @binding(3) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(4) var oldGi: texture_2d<f32>;
@group(0) @binding(5) var oldPos: texture_2d<f32>;
@group(0) @binding(6) var newGi: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var newPos: texture_storage_2d<rgba32float, write>;
${helpers(scale)}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let lo = lowSize();
  if (any(c >= lo)) { return; }
  let p = repPixel(c);
  let nd = textureLoad(gNormDepthTex, p, 0);
  let now = textureLoad(giInTex, c, 0).rgb;
  if (nd.w < 0.0) {
    textureStore(newGi, c, vec4f(0.0)); textureStore(newPos, c, vec4f(0.0)); return;
  }
  let n = normalize(nd.xyz);
  let wp = params.camPosTime.xyz + viewDir(p) * nd.w;
  textureStore(newPos, c, vec4f(wp, 1.0));
  var age = 1.0;
  var col = now;
  let rel = wp - prev.pos.xyz;
  let z = dot(rel, prev.fwd.xyz);
  if (prev.pos.w > 0.5 && z > 0.05) {
    let tanFov = params.camFwdFov.w;
    let ndc = vec2f(dot(rel, prev.right.xyz) / (z * tanFov * params.camRightAspect.w), dot(rel, prev.up.xyz) / (z * tanFov));
    let px = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * params.screenSplit.xy - 0.5;
    let f = (px - f32(SCALE / 2)) / f32(SCALE);
    let b = vec2i(floor(f));
    let fr = f - floor(f);
    var sum = vec4f(0.0);
    var sumW = 0.0;
    for (var k = 0; k < 4; k++) {
      let o = vec2i(k & 1, k >> 1u);
      let q = b + o;
      if (any(q < vec2i(0)) || any(q >= lo)) { continue; }
      let hp = textureLoad(oldPos, q, 0);
      if (hp.w < 0.5) { continue; }
      let d = hp.xyz - wp;
      let t = mix(1.0 - fr, fr, vec2f(o));
      let w = t.x * t.y * exp(-abs(dot(n, d)) / (0.006 * nd.w + 0.015)) * step(length(d), 0.05 * nd.w + 0.2);
      sum += textureLoad(oldGi, q, 0) * w;
      sumW += w;
    }
    if (sumW > 0.05) {
      // range of this frame's samples nearby
      var m1 = now; var m2 = now * now; var cnt = 1.0;
      for (var j = -2; j <= 2; j++) { for (var i = -2; i <= 2; i++) {
        let q = c + vec2i(i, j);
        if ((i == 0 && j == 0) || any(q < vec2i(0)) || any(q >= lo)) { continue; }
        let qn = textureLoad(gNormDepthTex, repPixel(q), 0);
        if (qn.w < 0.0 || dot(qn.xyz, n) < 0.9 || abs(qn.w - nd.w) > 0.15 * nd.w + 0.2) { continue; }
        let s = textureLoad(giInTex, q, 0).rgb;
        m1 += s; m2 += s * s; cnt += 1.0;
      } }
      m1 /= cnt; m2 /= cnt;
      let sd = sqrt(max(m2 - m1 * m1, vec3f(0.0))) + 0.02 * m1;
      let old = sum / sumW;
      age = min(old.a, 15.0) + 1.0;
      col = mix(clamp(old.rgb, m1 - 1.25 * sd, m1 + 1.25 * sd), now, 1.0 / age);
    }
  }
  textureStore(newGi, c, vec4f(col, age));
}
`;
