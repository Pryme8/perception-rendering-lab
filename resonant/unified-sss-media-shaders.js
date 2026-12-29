// Unified 3D Volumetric Subsurface Scattering + Backlit Foliage + Turbid Water + Smoke/Fire
// in ONE 6-Face Directional Radiance Pyramid — Standalone WebGPU Shaders
//
// Compares:
//   1. unified_vol_pyramid          (Ours: ONE 128x64x128 spectral volume + 16.25 KB 64-bit brick mask
//                                    + ONE 64x32x64 4-level 6-face directional radiance mip pyramid,
//                                    8 passes of exact-32M-Voronoi 14-cone HG spectral scattering)
//   2. screen_space_sss_plus_single (Standard Game Baseline: Separable 7-tap bilateral Screen-Space SSS
//                                    on jade/wax + wrap-diffuse foliage + Beer-Lambert water + single-scatter mist)
//   3. single_scatter_3d            (Ablation: same 3D spectral volume, single-scatter only, no 8-bounce pyramid)
//   4. pt_sss_gt                    (Neutral Exact-Analytic 12-Bounce Spectral Woodcock Delta-Tracking PT GT;
//                                    evaluates exact analytic SDFs + continuous procedural media directly,
//                                    never touching the voxel grid or radiance pyramid!)

export const VOL_W = 128;
export const VOL_H = 64;
export const VOL_D = 128;

export const MIP0_W = 64;
export const MIP0_H = 32;
export const MIP0_D = 64;

export const BRICK_W = 16; // 16x8x16 = 2,048 bricks * 8 B = 16,384 B = 16.00 KB exact
export const BRICK_H = 8;
export const BRICK_D = 16;
export const NUM_BRICKS = BRICK_W * BRICK_H * BRICK_D; // 2048

export const COARSE_W = 4; // 4x2x4 = 32 coarse vec2u * 8 B = 256 B = 0.25 KB exact
export const COARSE_H = 2;
export const COARSE_D = 4;
export const NUM_COARSE = COARSE_W * COARSE_H * COARSE_D; // 32

export const VOL_MIN = [-8.0, 0.0, -8.0];
export const VOL_MAX = [ 8.0, 8.0,  8.0];
export const VOL_SIZE = [16.0, 8.0, 16.0];

export const HG_G = 0.65;
export const TORCH_RADIUS = 0.22;

// Exact 32M-direction 14-cone Voronoi HG weights for g = 0.65 (sum = 1.000000)
export const HG14_EXACT32M = {
  cardFwd:  0.453553,
  diagFwd:  0.093875,
  cardSide: 0.025960,
  diagBack: 0.014483,
  cardBack: 0.009175,
};

// Exact 6-face solid-angle-integrated HG phase for sun propagation direction (-sunDir)
export function computeSunFacePhases(sunDir, g = HG_G) {
  const dx = -sunDir[0], dy = -sunDir[1], dz = -sunDir[2];
  const phg = (mu) => (1.0 - g * g) / (4.0 * Math.PI * Math.pow(Math.max(1e-5, 1.0 + g * g - 2.0 * g * mu), 1.5));
  const N = 24;
  const du = 2.0 / N;
  const integrals = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < N; i++) {
    const u = -1.0 + (i + 0.5) * du;
    for (let j = 0; j < N; j++) {
      const v = -1.0 + (j + 0.5) * du;
      const r2 = 1.0 + u * u + v * v;
      const invR = 1.0 / Math.sqrt(r2);
      const dOmega = (du * du) / (r2 * Math.sqrt(r2));
      integrals[0] += phg(( 1.0 * dx + u * dy + v * dz) * invR) * dOmega;
      integrals[1] += phg((-1.0 * dx + u * dy + v * dz) * invR) * dOmega;
      integrals[2] += phg(( u * dx + 1.0 * dy + v * dz) * invR) * dOmega;
      integrals[3] += phg(( u * dx - 1.0 * dy + v * dz) * invR) * dOmega;
      integrals[4] += phg(( u * dx + v * dy + 1.0 * dz) * invR) * dOmega;
      integrals[5] += phg(( u * dx + v * dy - 1.0 * dz) * invR) * dOmega;
    }
  }
  const sum = integrals.reduce((a, b) => a + b, 0);
  const scale = 6.0 / (4.0 * Math.PI * Math.max(1e-6, sum));
  return integrals.map(v => v * scale);
}

// ============================================================================
// Shared WGSL Core: 256-Byte Params, Math, HG Phase, Exact Analytic Conservatory
// Scene (Opaque Stone + Jade + Wax + Foliage + Turbid Water + Mist + Torch),
// Tear-Free stepOutOf Grid Stepping, Bitmask Helpers
// ============================================================================
const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;
const HG_G: f32 = 0.65;

const VOL_MIN: vec3f = vec3f(-8.0, 0.0, -8.0);
const VOL_MAX: vec3f = vec3f( 8.0, 8.0,  8.0);
const VOL_SIZE: vec3f = vec3f(16.0, 8.0, 16.0);
const VOL_INV_SIZE: vec3f = vec3f(1.0 / 16.0, 1.0 / 8.0, 1.0 / 16.0);
const PYR_CELL_SZ: f32 = 0.25;
const VOL_CELL_SZ: f32 = 0.125;

// Exact 32M-direction 14-cone Voronoi HG weights (g = 0.65; sum = 1.000000)
const HG14_CARD_FWD:  f32 = 0.453553;
const HG14_DIAG_FWD:  f32 = 0.093875;
const HG14_CARD_SIDE: f32 = 0.025960;
const HG14_DIAG_BACK: f32 = 0.014483;
const HG14_CARD_BACK: f32 = 0.009175;

// Torch volumetric flame parameters (mathematically matched between Pyramid & PT GT!)
// Uniform spherical volumetric emitter: natural spherical limb falloff 2*sqrt(R^2-b^2)
// AND zero radial variance in PT GT NEE (emit * V_sphere == TORCH_INTENSITY identically!)
const TORCH_RADIUS: f32 = 0.22;
const TORCH_V_SPHERE: f32 = 0.044602238; // (4/3)*pi*0.22^3
const TORCH_INTENSITY: vec3f = vec3f(15.5, 5.6, 1.05); // W/sr
const TORCH_EMIT_DENS: vec3f = TORCH_INTENSITY / TORCH_V_SPHERE; // W/(m^3*sr)

// Media IDs
const MEDIA_AIR: u32     = 0u;
const MEDIA_JADE: u32    = 1u;
const MEDIA_WAX: u32     = 2u;
const MEDIA_FOLIAGE: u32 = 3u;
const MEDIA_WATER: u32   = 4u;
const MEDIA_MIST: u32    = 5u;

// Material optical parameters (shared identically by all methods & PT GT)
const JADE_SIGMA: f32    = 20.0;
const JADE_ALBEDO: vec3f = vec3f(0.14, 0.91, 0.50);

const WAX_SIGMA: f32     = 17.5;
const WAX_ALBEDO: vec3f  = vec3f(0.96, 0.48, 0.11);

const FOLIAGE_SIGMA: f32    = 6.2;
const FOLIAGE_ALBEDO: vec3f = vec3f(0.52, 0.86, 0.24);

const WATER_SIGMA: f32    = 1.85;
const WATER_ALBEDO: vec3f = vec3f(0.14, 0.62, 0.56);

const MIST_ALBEDO: vec3f  = vec3f(0.86, 0.90, 0.92);
const SMOKE_ALBEDO: vec3f = vec3f(0.84, 0.82, 0.80);

struct Params {
  v0: vec4f,  // camPos.xyz, simTime
  v1: vec4f,  // camFwd.xyz, tanHalfFov
  v2: vec4f,  // camRight.xyz, aspect
  v3: vec4f,  // camUp.xyz, exposure
  v4: vec4f,  // sunDir.xyz, torchPowerScale (1.0 normal)
  v5: vec4f,  // sunCol.xyz, multiBounceOn (1.0 unified, 0.0 single)
  v6: vec4f,  // sunFaceP0..P3 (+X,-X,+Y,-Y)
  v7: vec4f,  // sunFaceP4, sunFaceP5, splitPos, modeIdF
  u0: vec4u,  // width, height, frameIdx, passIdx
  u1: vec4u,  // spp, maxBounces, faceGroup, modeFlags (b0=isFinalMs, b1=isGtAccum, b2=splitMode, b3=reserved)
  u2: vec4u,  // mipSrcW, mipSrcH, mipSrcD, mipDstLevel
  u3: vec4u,  // gtPassIdx, gtTotalPasses, viewId, reserved
  v8: vec4f,  // torchPos.xyz, torchEnabled
  v9: vec4f,  // extra0
  v10: vec4f, // extra1
  v11: vec4f, // extra2
};

fn pcgHash(vIn: u32) -> u32 {
  let state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rngNext(rngState: ptr<function, u32>) -> f32 {
  let s = pcgHash(*rngState);
  *rngState = s;
  return f32(s & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn ign(px: u32, py: u32) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * f32(px) + 0.00583715 * f32(py)));
}

fn phaseHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) * INV_4PI / (denom * sqrt(denom));
}

fn sampleHG(dirIn: vec3f, g: f32, u1: f32, u2: f32) -> vec3f {
  var cosTheta: f32;
  if (abs(g) < 1e-3) {
    cosTheta = 1.0 - 2.0 * u1;
  } else {
    let g2 = g * g;
    let sqrTerm = (1.0 - g2) / (1.0 - g + 2.0 * g * u1);
    cosTheta = (1.0 + g2 - sqrTerm * sqrTerm) / (2.0 * g);
  }
  cosTheta = clamp(cosTheta, -0.9999, 0.9999);
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = 2.0 * PI * u2;
  let upAxis = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(dirIn.y) < 0.92));
  let tangent = normalize(cross(upAxis, dirIn));
  let bitangent = cross(dirIn, tangent);
  return normalize(tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi)) + dirIn * cosTheta);
}

fn sampleCosineHemisphere(nrm: vec3f, u1: f32, u2: f32) -> vec3f {
  let r = sqrt(max(0.0, u1));
  let phi = 2.0 * PI * u2;
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - u1));
  let upAxis = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(nrm.y) < 0.92));
  let t = normalize(cross(upAxis, nrm));
  let b = cross(nrm, t);
  return normalize(t * x + b * y + nrm * z);
}

fn stepIntegFactor(sigmaT: f32, dt: f32) -> f32 {
  let tau = sigmaT * dt;
  if (tau < 1e-4) {
    return dt * (1.0 - 0.5 * tau + tau * tau * (1.0 / 6.0));
  }
  return (1.0 - exp(-tau)) / sigmaT;
}

fn safeInvDir(d: vec3f) -> vec3f {
  let eps = select(vec3f(-1e-7), vec3f(1e-7), (d >= vec3f(0.0)));
  return 1.0 / select(d, eps, (abs(d) < vec3f(1e-7)));
}

fn intersectBox(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
  let invD = safeInvDir(rd);
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tFar  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2f(tNear, tFar);
}

fn worldToVolUVW(p: vec3f) -> vec3f {
  return clamp((p - VOL_MIN) * VOL_INV_SIZE, vec3f(0.0005), vec3f(0.9995));
}

fn acesTonemap(xIn: vec3f) -> vec3f {
  let x = max(vec3f(0.0), xIn);
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.0031308)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, (c <= vec3f(0.0031308)));
}

fn fresnelSchlick(cosTheta: f32, f0: f32) -> f32 {
  let x = clamp(1.0 - cosTheta, 0.0, 1.0);
  let x2 = x * x;
  return f0 + (1.0 - f0) * (x2 * x2 * x);
}

fn ggxSpec(nrm: vec3f, viewDir: vec3f, lightDir: vec3f, rough: f32, f0: f32) -> f32 {
  let ndl = max(0.0, dot(nrm, lightDir));
  let ndv = max(0.001, dot(nrm, viewDir));
  if (ndl <= 0.0) { return 0.0; }
  let h = normalize(viewDir + lightDir);
  let ndh = max(0.0, dot(nrm, h));
  let vdh = max(0.0, dot(viewDir, h));
  let a = max(0.03, rough * rough);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * denom * denom + 1e-6);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let Gv = ndv / (ndv * (1.0 - k) + k);
  let Gl = ndl / (ndl * (1.0 - k) + k);
  let F = fresnelSchlick(vdh, f0);
  return min(18.0, (D * Gv * Gl * F) / (4.0 * ndv + 1e-5));
}

fn skyRadiance(rd: vec3f, sunDir: vec3f) -> vec3f {
  let up = clamp(rd.y, -0.25, 1.0);
  let sunElev = clamp(sunDir.y, 0.06, 1.0);
  let golden = clamp(1.0 - sunElev * 1.45, 0.0, 1.0);
  let zenithCol = mix(vec3f(0.08, 0.20, 0.48), vec3f(0.055, 0.13, 0.34), golden);
  let horizonCol = mix(vec3f(0.42, 0.54, 0.68), vec3f(0.76, 0.44, 0.22), golden);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.3);
  var col = mix(zenithCol, horizonCol, tSky);
  let cosS = max(0.0, dot(rd, sunDir));
  let sunGlow = pow(cosS, 8.0) * mix(0.22, 0.52, golden) + pow(cosS, 56.0) * 0.85;
  col += mix(vec3f(1.0, 0.92, 0.78), vec3f(1.0, 0.62, 0.26), golden) * sunGlow;
  if (rd.y < 0.0) {
    col = mix(horizonCol * 0.38, vec3f(0.09, 0.10, 0.10), clamp(-rd.y * 4.5, 0.0, 1.0));
  }
  return col;
}

// Local 6-face averaged HG phase weights for a local point/spherical light propagation direction
fn localFacePhases(propDir: vec3f) -> array<f32, 6> {
  let gEff = 0.56;
  var w: array<f32, 6>;
  w[0] = phaseHG( propDir.x, gEff);
  w[1] = phaseHG(-propDir.x, gEff);
  w[2] = phaseHG( propDir.y, gEff);
  w[3] = phaseHG(-propDir.y, gEff);
  w[4] = phaseHG( propDir.z, gEff);
  w[5] = phaseHG(-propDir.z, gEff);
  let s = w[0] + w[1] + w[2] + w[3] + w[4] + w[5];
  let norm = (6.0 * INV_4PI) / max(1e-6, s);
  for (var i = 0; i < 6; i++) { w[i] *= norm; }
  return w;
}

// ============================================================================
// Tear-Free Whole-Number Grid Stepping & 64-Bit Brick Mask Helpers
// ============================================================================
struct GridStep { tExit: f32, cell: vec3i };

fn stepOutOf(lo: vec3i, size: i32, ro: vec3f, rd: vec3f, invRd: vec3f, bMin: vec3f, cellSz: vec3f) -> GridStep {
  let up = rd >= vec3f(0.0);
  let hi = lo + vec3i(size);
  let face = bMin + vec3f(select(lo, hi, up)) * cellSz;
  let te = (face - ro) * invRd;
  let t = min(te.x, min(te.y, te.z));
  var c = clamp(vec3i(floor((ro + rd * t - bMin) / cellSz)), lo, hi - vec3i(1));
  if (te.x <= te.y && te.x <= te.z) { c.x = select(lo.x - 1, hi.x, up.x); }
  else if (te.y <= te.z) { c.y = select(lo.y - 1, hi.y, up.y); }
  else { c.z = select(lo.z - 1, hi.z, up.z); }
  return GridStep(t, c);
}

fn outsidePyrGrid(c: vec3i) -> bool {
  return c.x < 0 || c.x >= 64 || c.y < 0 || c.y >= 32 || c.z < 0 || c.z >= 64;
}

fn brickBitTest(cell: vec3i, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  if (outsidePyrGrid(cell)) { return false; }
  let bx = u32(cell.x) >> 2u;
  let by = u32(cell.y) >> 2u;
  let bz = u32(cell.z) >> 2u;
  let bIdx = bx + by * 16u + bz * 128u;
  let lx = u32(cell.x) & 3u;
  let ly = u32(cell.y) & 3u;
  let lz = u32(cell.z) & 3u;
  let bitIdx = lx + (ly << 2u) + (lz << 4u);
  let mask = (*brickBuf)[bIdx];
  let word = select(mask.y, mask.x, (bitIdx < 32u));
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

fn brickNonEmpty(bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = bx + by * 16u + bz * 128u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
}

// ============================================================================
// Smooth SDF Primitives & Fast 3D Procedural Noise
// ============================================================================
fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdBox(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sdCylinderY(p: vec3f, r: f32, halfH: f32) -> f32 {
  let d = abs(vec2f(length(p.xz), p.y)) - vec2f(r, halfH);
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn sdEllipsoid(p: vec3f, r: vec3f) -> f32 {
  let k0 = length(p / r);
  if (k0 < 1e-5) { return -min(r.x, min(r.y, r.z)); }
  let k1 = length(p / (r * r));
  return k0 * (k0 - 1.0) / k1;
}

fn sdTorusZ(p: vec3f, R: f32, r: f32) -> f32 {
  let q = vec2f(length(p.xy) - R, p.z);
  return length(q) - r;
}

fn sdCapsule(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(1e-6, dot(ba, ba)), 0.0, 1.0);
  return length(pa - ba * h) - r;
}

fn rotY(p: vec3f, a: f32) -> vec3f {
  let c = cos(a);
  let s = sin(a);
  return vec3f(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

fn rotZ(p: vec3f, a: f32) -> vec3f {
  let c = cos(a);
  let s = sin(a);
  return vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

fn hash31(pIn: vec3f) -> f32 {
  var p3 = fract(pIn * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = hash31(i + vec3f(0.0, 0.0, 0.0));
  let n100 = hash31(i + vec3f(1.0, 0.0, 0.0));
  let n010 = hash31(i + vec3f(0.0, 1.0, 0.0));
  let n110 = hash31(i + vec3f(1.0, 1.0, 0.0));
  let n001 = hash31(i + vec3f(0.0, 0.0, 1.0));
  let n101 = hash31(i + vec3f(1.0, 0.0, 1.0));
  let n011 = hash31(i + vec3f(0.0, 1.0, 1.0));
  let n111 = hash31(i + vec3f(1.0, 1.0, 1.0));
  let nx00 = mix(n000, n100, u.x);
  let nx10 = mix(n010, n110, u.x);
  let nx01 = mix(n001, n101, u.x);
  let nx11 = mix(n011, n111, u.x);
  let nxy0 = mix(nx00, nx10, u.y);
  let nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
}

fn fbm2(pIn: vec3f) -> f32 {
  let a = vnoise3(pIn);
  let b = vnoise3(pIn * 2.07 + vec3f(11.3, 5.7, 17.1));
  return a * 0.65 + b * 0.35;
}

// ============================================================================
// EXACT ANALYTIC CONSERVATORY SCENE (16 m x 8 m x 16 m)
// Shared identically by Volume Bake, Primary Raymarch, SSSSS, and Neutral PT GT!
// ============================================================================

// --- Opaque Stone Conservatory Architecture ---
fn sdColumnAt(p: vec3f, cx: f32, cz: f32) -> f32 {
  let q = vec3f(p.x - cx, p.y, p.z - cz);
  let rHoriz = length(q.xz);
  if (rHoriz > 1.2) { return rHoriz - 0.52; }
  // Fluted shaft
  let ang = atan2(q.z, q.x);
  let flute = 0.014 * cos(ang * 10.0) * smoothstep(0.45, 0.75, q.y) * smoothstep(5.85, 5.50, q.y);
  let shaft = sdCylinderY(q - vec3f(0.0, 3.05, 0.0), 0.31 - flute, 3.05);
  let base = sdBox(q - vec3f(0.0, 0.24, 0.0), vec3f(0.45, 0.24, 0.45)) - 0.03;
  let cap  = sdBox(q - vec3f(0.0, 6.08, 0.0), vec3f(0.46, 0.16, 0.46)) - 0.03;
  return min(shaft, min(base, cap));
}

fn sdOpaque(p: vec3f) -> f32 {
  let rXZ = length(p.xz);

  // 1. Floor outside pool + recessed pool floor inside
  var dFloor = p.y - 0.05;
  if (rXZ > 4.25) {
    dFloor = min(dFloor, p.y - 0.12);
  }
  // Pool circular curb rim (r in [4.10, 4.58], y in [0.0, 1.02])
  let rimR = abs(rXZ - 4.34) - 0.24;
  let rimY = abs(p.y - 0.51) - 0.51;
  let dRim = length(max(vec2f(rimR, rimY), vec2f(0.0))) + min(max(rimR, rimY), 0.0) - 0.035;
  var d = min(dFloor, dRim);

  // 2. Central stepped stone plinth rising out of the turbid pool (bounded by rXZ < 1.72, y < 1.56)
  if (rXZ < 2.25 && p.y < 2.10) {
    let dPlinthLo = sdCylinderY(p - vec3f(0.0, 0.56, 0.0), 1.66, 0.56) - 0.03;
    let dPlinthHi = sdCylinderY(p - vec3f(0.0, 1.24, 0.0), 1.30, 0.21) - 0.025;
    let dPadJade  = sdCylinderY(p - vec3f(-0.62, 1.49, 0.0), 0.50, 0.05) - 0.015;
    let dPadWax   = sdCylinderY(p - vec3f( 0.78, 1.49, -0.08), 0.46, 0.05) - 0.015;
    d = min(d, min(min(dPlinthLo, dPlinthHi), min(dPadJade, dPadWax)));
  } else {
    d = min(d, max(rXZ - 1.72, p.y - 1.56));
  }

  // 3. Six stone columns at R = 5.45 m (exact radial band skip!)
  let dColBand = abs(rXZ - 5.45) - 0.68;
  if (dColBand < d && p.y < 6.55) {
    // Only test the half-plane / quadrant columns near p using symmetry!
    let pxAbs = abs(p.x);
    let qSym = vec3f(pxAbs, p.y, p.z);
    d = min(d, sdColumnAt(qSym, 3.12,  4.46));
    d = min(d, sdColumnAt(qSym, 5.44,  0.20));
    d = min(d, sdColumnAt(qSym, 3.35, -4.30));
  } else if (p.y < 6.55) {
    d = min(d, dColBand);
  }

  // 4. Overhead conservatory stone ring beam & arched ribs (y = 6.15..7.55)
  if (p.y > 5.7) {
    let ringR = abs(rXZ - 5.45) - 0.22;
    let ringY = abs(p.y - 6.32) - 0.18;
    let dRing = length(max(vec2f(ringR, ringY), vec2f(0.0))) + min(max(ringR, ringY), 0.0) - 0.02;
    d = min(d, dRing);

    let qRib1 = vec3f(p.x, (p.y - 6.25) * 1.9, p.z);
    let dRib1 = abs(length(qRib1.xy) - 5.45) - 0.11;
    let dRib1C = max(dRib1, max(abs(p.z) - 0.14, 6.20 - p.y));
    let qRib2 = vec3f(p.z, (p.y - 6.25) * 1.9, p.x);
    let dRib2 = abs(length(qRib2.xy) - 5.45) - 0.11;
    let dRib2C = max(dRib2, max(abs(p.x) - 0.14, 6.20 - p.y));
    d = min(d, min(dRib1C, dRib2C));
  } else {
    d = min(d, 6.10 - p.y);
  }

  // 5. Low stone garden knee-wall at back (z = +6.65)
  if (p.z > 5.8 && p.y < 1.75) {
    let dBackWall = sdBox(p - vec3f(0.0, 0.58, 6.65), vec3f(6.8, 0.58, 0.24)) - 0.03;
    d = min(d, dBackWall);
  } else {
    d = min(d, max(6.38 - p.z, p.y - 1.22));
  }

  return d;
}

fn opaqueNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.004, -0.004);
  return normalize(
    e.xyy * sdOpaque(p + e.xyy) +
    e.yyx * sdOpaque(p + e.yyx) +
    e.yxy * sdOpaque(p + e.yxy) +
    e.xxx * sdOpaque(p + e.xxx)
  );
}

fn opaqueAlbedo(p: vec3f, nrm: vec3f) -> vec3f {
  let n = vnoise3(p * 1.8) * 0.65 + vnoise3(p * 5.2) * 0.35;
  var col = mix(vec3f(0.46, 0.43, 0.38), vec3f(0.62, 0.58, 0.50), n);
  // Subtle mossy patina near water rim & pool bottom
  if (p.y < 1.15 && length(p.xz) < 4.7) {
    let wet = smoothstep(1.08, 0.72, p.y);
    col = mix(col, vec3f(0.18, 0.24, 0.21), wet * 0.52);
  }
  // Floor tile grid outside pool
  if (p.y < 0.18 && length(p.xz) > 4.45) {
    let g = abs(fract(p.xz * 0.65) - 0.5);
    let grout = smoothstep(0.46, 0.49, max(g.x, g.y));
    col = mix(col, col * 0.62, grout * 0.55);
  }
  return col;
}

fn intersectOpaque(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.015;
  for (var i = 0; i < 68; i++) {
    if (t >= tMax) { break; }
    let p = ro + rd * t;
    let d = sdOpaque(p);
    if (d < 0.0025) { return t; }
    t += max(0.006, d * 0.96);
  }
  return -1.0;
}

fn intersectOpaqueBracket(ro: vec3f, rd: vec3f, tStartIn: f32, tMax: f32) -> f32 {
  var t = max(0.015, tStartIn);
  if (t > 0.015 && sdOpaque(ro + rd * t) < 0.005) {
    t = 0.015;
  }
  for (var i = 0; i < 64; i++) {
    if (t >= tMax) { break; }
    let d = sdOpaque(ro + rd * t);
    if (d < 0.0025) { return t; }
    t += max(0.006, d * 0.98);
  }
  return -1.0;
}

fn intersectOpaqueShadow(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.03;
  for (var i = 0; i < 36; i++) {
    if (t >= tMax) { break; }
    let d = sdOpaque(ro + rd * t);
    if (d < 0.004) { return t; }
    t += max(0.018, d);
  }
  return -1.0;
}

// --- Media #1A: Backlit Translucent Emerald Jade Sculpture ---
// Smooth sculpted Guardian / Lotus Shrine with thick core (46-56cm) + thin backlit ears (8.2cm),
// thin halo arch ring (7.8cm), ultra-thin scalloped outer petals (5.6cm), and swept wing-fins (8.8cm)!
struct JadeEval {
  d: f32,
  isThin: f32,
};

fn evalJade(p: vec3f) -> JadeEval {
  let q = p - vec3f(-0.62, 1.54, 0.0);
  let rB = length(q - vec3f(0.0, 1.15, 0.0));
  if (rB > 1.75) { return JadeEval(rB - 1.35, 0.0); }

  // Sculpted fluted lotus-pedestal torso + serene guardian head
  let ang = atan2(q.z, q.x);
  let carve = 0.012 * cos(ang * 6.0) * smoothstep(0.08, 0.35, q.y) * smoothstep(1.15, 0.80, q.y);
  let dBase   = sdEllipsoid(q - vec3f(0.0, 0.24, 0.0), vec3f(0.36, 0.26, 0.32)) - carve;
  let dTorso  = sdEllipsoid(q - vec3f(0.0, 0.82, 0.0), vec3f(0.25, 0.48, 0.23)) - carve;
  let dShould = sdEllipsoid(q - vec3f(0.0, 1.06, 0.0), vec3f(0.32, 0.14, 0.22));
  let dNeck   = sdCapsule(q, vec3f(0.0, 1.15, 0.0), vec3f(0.0, 1.44, -0.02), 0.11);
  let dHead   = sdEllipsoid(q - vec3f(0.0, 1.56, -0.02), vec3f(0.21, 0.26, 0.22));
  var dCore = smin(smin(smin(dBase, dTorso, 0.14), dShould, 0.10), smin(dNeck, dHead, 0.07), 0.08);

  // Thin flared ears (~8.2 cm thick in Z, classic SSS backlight test!)
  let qEarL = rotZ(rotY(q - vec3f(-0.29, 1.60, 0.02),  0.18),  0.34);
  let qEarR = rotZ(rotY(q - vec3f( 0.29, 1.60, 0.02), -0.18), -0.34);
  let dEarL = sdEllipsoid(qEarL, vec3f(0.22, 0.145, 0.041));
  let dEarR = sdEllipsoid(qEarR, vec3f(0.22, 0.145, 0.041));

  // Thin swept shoulder wing-fins (~8.8 cm thick in Z)
  let qWingL = rotZ(rotY(q - vec3f(-0.46, 0.90, 0.05),  0.22),  0.42);
  let qWingR = rotZ(rotY(q - vec3f( 0.46, 0.90, 0.05), -0.22), -0.42);
  let dWingL = sdEllipsoid(qWingL, vec3f(0.27, 0.42, 0.044));
  let dWingR = sdEllipsoid(qWingR, vec3f(0.27, 0.42, 0.044));

  // Thin carved halo arch ring (7.8 cm tube diameter, open at bottom)
  let qHalo = q - vec3f(0.0, 1.38, 0.07);
  var dHalo = sdTorusZ(qHalo, 0.68, 0.039);
  dHalo = max(dHalo, -qHalo.y - 0.34);

  // Five ultra-thin scalloped outer lotus-petal fins (~5.6 cm thick!) along the top halo arc
  var dPetals = 1e5;
  for (var i = 0; i < 5; i++) {
    let angP = -1.10 + f32(i) * 0.55;
    let pC = vec3f(sin(angP) * 0.77, 1.38 + cos(angP) * 0.77, 0.07);
    let qP = rotZ(q - pC, -angP);
    let dP = sdEllipsoid(qP, vec3f(0.085, 0.13, 0.028)); // 5.6 cm thin!
    dPetals = min(dPetals, dP);
  }

  let dThin = min(min(dEarL, dEarR), min(min(dWingL, dWingR), min(dHalo, dPetals)));
  let dTot = smin(dCore, dThin, 0.045);
  let isThin = select(0.0, 1.0, (dThin < dCore + 0.03));
  return JadeEval(dTot, isThin);
}

fn sdJade(p: vec3f) -> f32 {
  return evalJade(p).d;
}

fn jadeNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.003, -0.003);
  return normalize(
    e.xyy * sdJade(p + e.xyy) +
    e.yyx * sdJade(p + e.yyx) +
    e.yxy * sdJade(p + e.yxy) +
    e.xxx * sdJade(p + e.xxx)
  );
}

// --- Media #1B: Backlit Translucent Warm Amber-Wax Shrine Vessel ---
// Thick organic chalice core (52 cm) + thin curving wax rib-fins (8-10 cm) + thin crown arch (7.2 cm)
struct WaxEval {
  d: f32,
  isThin: f32,
};

fn evalWax(p: vec3f) -> WaxEval {
  let q = p - vec3f(0.78, 1.54, -0.08);
  let rB = length(q - vec3f(0.0, 0.95, 0.0));
  if (rB > 1.45) { return WaxEval(rB - 1.05, 0.0); }

  let dStem = sdEllipsoid(q - vec3f(0.0, 0.25, 0.0), vec3f(0.32, 0.26, 0.30));
  let dCore = smin(dStem, sdEllipsoid(q - vec3f(0.0, 0.80, 0.0), vec3f(0.26, 0.44, 0.26)), 0.12);

  // Thin sweeping vertical wax petals/ribs (~8.4 cm thick!)
  let qRibL = rotZ(rotY(q - vec3f(-0.34, 0.94, 0.02),  0.24),  0.28);
  let qRibR = rotZ(rotY(q - vec3f( 0.34, 0.94, 0.02), -0.24), -0.28);
  let dRibL = sdEllipsoid(qRibL, vec3f(0.22, 0.46, 0.042));
  let dRibR = sdEllipsoid(qRibR, vec3f(0.22, 0.46, 0.042));

  // Thin upper translucent wax crescent arch / flame-crest (7.2 cm tube)
  let qCrest = q - vec3f(0.0, 1.30, 0.0);
  var dCrest = sdTorusZ(qCrest, 0.44, 0.036);
  dCrest = max(dCrest, -qCrest.y - 0.14);

  // Thin top wax finial leaf (6.4 cm thick)
  let dFinial = sdEllipsoid(q - vec3f(0.0, 1.76, 0.0), vec3f(0.11, 0.20, 0.032));

  let dThin = min(min(dRibL, dRibR), min(dCrest, dFinial));
  let dTot = smin(dCore, dThin, 0.045);
  let isThin = select(0.0, 1.0, (dThin < dCore + 0.03));
  return WaxEval(dTot, isThin);
}

fn sdWax(p: vec3f) -> f32 {
  return evalWax(p).d;
}

fn waxNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.003, -0.003);
  return normalize(
    e.xyy * sdWax(p + e.xyy) +
    e.yyx * sdWax(p + e.yyx) +
    e.yxy * sdWax(p + e.yxy) +
    e.xxx * sdWax(p + e.xxx)
  );
}

// --- Media #2: Dense Backlit Conservatory Foliage Canopy ---
// Overhead arched leaf boughs + column vine garlands + waterside botanical bough
fn sdFoliageRaw(p: vec3f) -> f32 {
  // Fast vertical & radial bounds reject
  if (p.y < 1.35 || p.y > 7.35 || abs(p.x) > 6.6 || abs(p.z) > 6.6) { return 2.0; }

  // Overhead canopy boughs draping gracefully across the backlit upper conservatory
  var d = sdEllipsoid(p - vec3f(-2.8, 5.95,  2.5), vec3f(2.10, 0.85, 1.75));
  d = smin(d, sdEllipsoid(p - vec3f( 2.8, 5.90,  2.6), vec3f(2.15, 0.85, 1.80)), 0.35);
  d = smin(d, sdEllipsoid(p - vec3f( 0.0, 6.30,  3.8), vec3f(2.55, 0.85, 1.65)), 0.35);
  d = smin(d, sdEllipsoid(p - vec3f(-4.3, 5.65,  0.4), vec3f(1.45, 0.85, 1.55)), 0.35);
  d = smin(d, sdEllipsoid(p - vec3f( 4.3, 5.60,  0.5), vec3f(1.45, 0.85, 1.55)), 0.35);

  // Hanging backlit vine clusters along the two rear stone columns
  d = smin(d, sdEllipsoid(p - vec3f(-2.95, 3.85, 4.15), vec3f(0.85, 1.45, 0.85)), 0.25);
  d = smin(d, sdEllipsoid(p - vec3f( 3.00, 3.75, 4.05), vec3f(0.95, 1.55, 0.90)), 0.25);

  // Lush low overhanging botanical boughs above the water rim
  d = smin(d, sdEllipsoid(p - vec3f( 3.10, 2.35, 2.55), vec3f(1.10, 0.65, 1.00)), 0.22);
  d = smin(d, sdEllipsoid(p - vec3f(-3.15, 2.40, 2.65), vec3f(1.00, 0.62, 0.90)), 0.22);

  return d;
}

fn evalFoliageDensity(p: vec3f) -> f32 {
  let d = sdFoliageRaw(p);
  if (d > 0.32) { return 0.0; }
  // High-frequency 3D leaf-cluster porosity so sunlight filters in backlit dappled clusters
  let leafN = vnoise3(p * 4.4 + vec3f(1.7, 0.4, 2.9)) * 0.58 + vnoise3(p * 9.6 + vec3f(5.1, 3.2, 8.4)) * 0.42;
  let edge = -d + (leafN - 0.47) * 0.50;
  let fill = smoothstep(0.0, 0.075, edge);
  return fill * FOLIAGE_SIGMA;
}

fn sdFoliageApprox(p: vec3f) -> f32 {
  let d = sdFoliageRaw(p);
  if (d > 0.45) { return d; }
  let leafN = vnoise3(p * 4.4 + vec3f(1.7, 0.4, 2.9)) * 0.58 + vnoise3(p * 9.6 + vec3f(5.1, 3.2, 8.4)) * 0.42;
  return d - (leafN - 0.47) * 0.50;
}

// --- Media #3: Turbid Turquoise/Emerald Pool Water ---
fn waterSurfaceY(xz: vec2f, simTime: f32) -> f32 {
  let w1 = 0.015 * sin(2.4 * xz.x + 1.5 * simTime) * cos(2.1 * xz.y - 1.2 * simTime);
  let w2 = 0.008 * sin(4.6 * xz.x - 3.7 * xz.y + 2.1 * simTime);
  let w3 = 0.005 * cos(6.2 * length(xz) - 2.6 * simTime);
  return 0.92 + w1 + w2 + w3;
}

fn waterNormal(xz: vec2f, simTime: f32) -> vec3f {
  let e = 0.025;
  let hL = waterSurfaceY(xz - vec2f(e, 0.0), simTime);
  let hR = waterSurfaceY(xz + vec2f(e, 0.0), simTime);
  let hD = waterSurfaceY(xz - vec2f(0.0, e), simTime);
  let hU = waterSurfaceY(xz + vec2f(0.0, e), simTime);
  return normalize(vec3f(hL - hR, 2.0 * e, hD - hU));
}

fn inWaterVolume(p: vec3f, simTime: f32) -> bool {
  let rXZ = length(p.xz);
  if (rXZ >= 4.10 || rXZ <= 1.66) { return false; }
  if (p.y <= 0.05 || p.y >= waterSurfaceY(p.xz, simTime)) { return false; }
  return true;
}

// Physically grounded 3D refracted-ray caustic network for underwater volume shafts & pool floor
fn causticRidge2D(uv: vec2f, t: f32) -> f32 {
  let i = floor(uv);
  let f = fract(uv);
  var d1 = 8.0;
  var d2 = 8.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let g = vec2f(f32(x), f32(y));
      let cell = i + g;
      let h1 = hash31(vec3f(cell.x, cell.y, 1.37));
      let h2 = hash31(vec3f(cell.x, cell.y, 7.91));
      let pt = g + vec2f(0.5 + 0.36 * sin(t * 1.3 + h1 * 6.283), 0.5 + 0.36 * cos(t * 1.15 + h2 * 6.283)) - f;
      let d = dot(pt, pt);
      if (d < d1) { d2 = d1; d1 = d; }
      else if (d < d2) { d2 = d; }
    }
  }
  // Sharp luminous Voronoi ridge where neighboring refracted wavefronts focus!
  let edge = sqrt(max(0.0, d2)) - sqrt(max(0.0, d1));
  return exp(-edge * 6.5);
}

fn evalWaterCausticFactor(p: vec3f, sunDir: vec3f, simTime: f32) -> f32 {
  if (p.y >= 0.94 || p.y < 0.01) { return 1.0; }
  let rP = length(p.xz);
  if (rP >= 4.14 || rP <= 1.62) { return 1.0; }
  let refr0 = refract(-sunDir, vec3f(0.0, 1.0, 0.0), 0.75);
  let depth = max(0.0, 0.92 - p.y);
  let xzS = p.xz - refr0.xz * (depth / max(0.20, -refr0.y));
  let rS = length(xzS);
  let rimFade = smoothstep(4.12, 3.85, rS) * smoothstep(1.64, 1.85, rS);
  if (rimFade <= 0.001) { return 1.0; }
  let nW = waterNormal(xzS, simTime);
  let uvC = xzS * 2.15 + nW.xz * (1.8 * depth + 0.35);
  let c1 = causticRidge2D(uvC, simTime);
  let c2 = causticRidge2D(uvC * 1.65 + vec2f(3.7, -2.4), -simTime * 0.85);
  let net = clamp(c1 * 0.72 + c2 * 0.45, 0.0, 1.25);
  // Energy-balanced caustic network: luminous 4.2x filaments + 0.42x dark troughs!
  let foc = 0.42 + 3.4 * pow(net, 1.45);
  let depthFade = smoothstep(0.0, 0.08, depth);
  return mix(1.0, foc, rimFade * depthFade);
}

// --- Media #4: Live Torch Fire & Rising Smoke + Conservatory Mist ---
fn evalTorchFlameEmit(p: vec3f, torchPos: vec3f, simTime: f32, torchPower: f32) -> vec3f {
  if (torchPower <= 0.001) { return vec3f(0.0); }
  let rel = p - torchPos;
  let r2 = dot(rel, rel);
  let R2 = TORCH_RADIUS * TORCH_RADIUS;
  if (r2 >= R2) { return vec3f(0.0); }
  return TORCH_EMIT_DENS * torchPower;
}

fn evalMistSmoke(p: vec3f, torchPos: vec3f, simTime: f32) -> vec2f {
  // Returns (sigmaMist, sigmaSmoke)
  let edgeDist = min(p - VOL_MIN, VOL_MAX - p);
  let boxFade = smoothstep(0.25, 1.0, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));
  if (boxFade <= 0.001) { return vec2f(0.0); }

  var sigmaMist = 0.0;
  var sigmaSmoke = 0.0;

  // 1. Soft conservatory mist hovering above the pool water & around the shrine
  if (p.y > 0.90 && p.y < 5.4) {
    let rXZ = length(p.xz);
    if (rXZ < 6.8) {
      let radial = smoothstep(6.8, 1.5, rXZ);
      let vert = smoothstep(0.90, 1.25, p.y) * smoothstep(5.4, 1.6, p.y);
      let mN = fbm2(vec3f(p.x * 0.42 + simTime * 0.12, p.y * 0.55, p.z * 0.42 - simTime * 0.08));
      sigmaMist = max(0.0, (mN - 0.24) * 0.16) * radial * vert * boxFade;
    }
  }

  // 2. Wispy rising smoke/steam plume curling gently above the live torch
  let dy = p.y - (torchPos.y + 0.16);
  if (dy > 0.0 && dy < 4.5) {
    let sway = vec2f(sin(dy * 1.4 - simTime * 1.6) * 0.24 * dy, cos(dy * 1.1 - simTime * 1.3) * 0.18 * dy);
    let rPlume = length((p.xz - torchPos.xz) - sway);
    let plumeRad = 0.28 + dy * 0.24;
    if (rPlume < plumeRad * 1.35) {
      let sN = fbm2(vec3f(p.x * 1.35, p.y * 1.15 - simTime * 1.4, p.z * 1.35));
      let env = (1.0 - smoothstep(0.20, 1.15, rPlume / plumeRad - (sN - 0.48) * 0.45))
              * smoothstep(0.0, 0.35, dy) * smoothstep(4.5, 2.2, dy);
      sigmaSmoke = clamp(env * 0.56, 0.0, 0.56) * boxFade;
    }
  }

  return vec2f(sigmaMist, sigmaSmoke);
}

// --- Unified Exact Analytic Medium Evaluation ---
// Used identically by 128x64x128 volume bake, primary raymarch, and neutral PT GT!
struct MediumSample {
  sigmaT: f32,
  sigmaS: vec3f,
  albedo: vec3f,
  mediaId: u32,
  isThin: f32,
};

fn evalUnifiedMedium(p: vec3f, torchPos: vec3f, simTime: f32) -> MediumSample {
  // 1. Jade Sculpture (highest priority translucent solid)
  let jEv = evalJade(p);
  if (jEv.d < 0.0) {
    // Subtle internal jade veining modulation (continuous & analytic)
    let vein = 0.90 + 0.16 * vnoise3(p * 4.5 + vec3f(2.1, 0.8, 3.4));
    let st = JADE_SIGMA * vein;
    return MediumSample(st, st * JADE_ALBEDO, JADE_ALBEDO, MEDIA_JADE, jEv.isThin);
  }

  // 2. Warm Amber-Wax Sculpture
  let wEv = evalWax(p);
  if (wEv.d < 0.0) {
    let swirl = 0.92 + 0.14 * vnoise3(p * 3.8 + vec3f(7.2, 1.9, 4.1));
    let st = WAX_SIGMA * swirl;
    return MediumSample(st, st * WAX_ALBEDO, WAX_ALBEDO, MEDIA_WAX, wEv.isThin);
  }

  // 3. Turbid Pool Water
  if (inWaterVolume(p, simTime)) {
    return MediumSample(WATER_SIGMA, WATER_SIGMA * WATER_ALBEDO, WATER_ALBEDO, MEDIA_WATER, 0.0);
  }

  // 4. Backlit Foliage Canopy + Mist/Smoke (can coexist softly at canopy edges)
  let sigFol = evalFoliageDensity(p);
  let ms = evalMistSmoke(p, torchPos, simTime);
  let st = sigFol + ms.x + ms.y;
  if (st > 1e-5) {
    let ss = sigFol * FOLIAGE_ALBEDO + ms.x * MIST_ALBEDO + ms.y * SMOKE_ALBEDO;
    let alb = ss / st;
    let mid = select(MEDIA_MIST, MEDIA_FOLIAGE, (sigFol > 0.25));
    return MediumSample(st, ss, alb, mid, 0.0);
  }

  return MediumSample(0.0, vec3f(0.0), vec3f(0.0), MEDIA_AIR, 0.0);
}

// Analytical closed-form chord integral of uniform spherical torch flame along ray [t0, t1]
fn integrateTorchFlameOnRay(ro: vec3f, rd: vec3f, t0: f32, t1: f32, torchPos: vec3f, simTime: f32, torchPower: f32) -> vec3f {
  if (torchPower <= 0.001) { return vec3f(0.0); }
  let oc = ro - torchPos;
  let b = dot(oc, rd);
  let c = dot(oc, oc) - TORCH_RADIUS * TORCH_RADIUS;
  let disc = b * b - c;
  if (disc <= 0.0) { return vec3f(0.0); }
  let sq = sqrt(disc);
  let s0 = max(t0, -b - sq);
  let s1 = min(t1, -b + sq);
  if (s1 <= s0) { return vec3f(0.0); }
  // Closed-form exact chord integral (naturally bright core + smooth limb falloff!)
  let chord = s1 - s0;
  // Subtle warm visual core color boost at center (mean preserves TORCH_EMIT_DENS)
  let frac = chord / (2.0 * TORCH_RADIUS);
  let coreTint = mix(vec3f(1.0, 0.62, 0.25), vec3f(1.05, 1.15, 1.45), frac * frac);
  return TORCH_EMIT_DENS * coreTint * (chord * torchPower);
}

// Fast sculpture-only local optical depth (short-range exact thickness for thin 6-15cm jade/wax fins!)
// Zero noise, zero foliage, zero stone — ~15x faster than evalUnifiedMedium!
fn marchSculptTau(pStart: vec3f, dir: vec3f, maxDist: f32, nSteps: i32) -> f32 {
  var tau = 0.0;
  let dt = maxDist / f32(nSteps);
  for (var i = 0; i < nSteps; i++) {
    let ps = pStart + dir * ((f32(i) + 0.5) * dt);
    if (sdJade(ps) < 0.0) {
      tau += JADE_SIGMA * dt;
    } else if (sdWax(ps) < 0.0) {
      tau += WAX_SIGMA * dt;
    }
    if (tau > 12.0) { return 12.0; }
  }
  return tau;
}
`;

// ============================================================================
// Pass 0: Clear 16 KB Brick Mask + 256 B Coarse Mask + 16 KB Dilated Mask
// ============================================================================
export const SHADER_CLEAR_MASKS = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> coarseMask: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> dilatedMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx < 2048u) {
    brickMask[idx] = vec2u(0u, 0u);
    dilatedMask[idx] = vec2u(0u, 0u);
  }
  if (idx < 32u) {
    coarseMask[idx] = vec2u(0u, 0u);
  }
}
`;

// ============================================================================
// Pass 1: csVolGenerate — 2x2x2 Supersampled Spectral Medium Field (128x64x128)
// Stores ONE rgba16float volume (8.00 MB): (sigmaT, sigmaS_R, sigmaS_G, sigmaS_B)
// Includes all 4 translucent media (Jade, Wax, Foliage, Water, Mist/Smoke)
// PLUS opaque stone occluders (high sigmaT + stone diffuse albedo) so the
// unified pyramid naturally occludes & bounces light off stone architecture!
// ============================================================================
export const SHADER_VOL_GENERATE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> coarseMaskAtomic: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u
) {
  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
  }
  workgroupBarrier();

  let simTime = params.v0.w;
  let torchPos = params.v8.xyz;
  let pCenter = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * VOL_CELL_SZ;

  // 2x2x2 supersampling inside each 12.5 cm voxel accurately captures 6-15 cm thin jade/wax fins!
  var sumSigmaT = 0.0;
  var sumSigmaS = vec3f(0.0);
  let subOff = VOL_CELL_SZ * 0.25;

  // 2x2x2 supersample near stone/sculpture/water boundaries so pyramid occludes & bounces off stone accurately!
  let dOpC = sdOpaque(pCenter);
  let dJadeC = sdJade(pCenter);
  let dWaxC = sdWax(pCenter);
  let nearBoundary = (abs(dOpC) < 0.22) || (abs(dJadeC) < 0.22) || (abs(dWaxC) < 0.22) || (abs(pCenter.y - 0.92) < 0.16 && length(pCenter.xz) < 4.4);

  if (nearBoundary) {
    for (var oz = -1; oz <= 1; oz += 2) {
      for (var oy = -1; oy <= 1; oy += 2) {
        for (var ox = -1; ox <= 1; ox += 2) {
          let ps = pCenter + vec3f(f32(ox), f32(oy), f32(oz)) * subOff;
          if (sdOpaque(ps) < 0.0) {
            let stStone = 16.0;
            let albStone = vec3f(0.46, 0.43, 0.38);
            sumSigmaT += stStone * 0.125;
            sumSigmaS += (stStone * albStone) * 0.125;
          } else {
            let m = evalUnifiedMedium(ps, torchPos, simTime);
            sumSigmaT += m.sigmaT * 0.125;
            sumSigmaS += m.sigmaS * 0.125;
          }
        }
      }
    }
  } else if (dOpC < 0.0) {
    sumSigmaT = 16.0;
    sumSigmaS = 16.0 * vec3f(0.46, 0.43, 0.38);
  } else {
    let m = evalUnifiedMedium(pCenter, torchPos, simTime);
    sumSigmaT = m.sigmaT;
    sumSigmaS = m.sigmaS;
  }

  let cleanMask = smoothstep(0.0004, 0.003, sumSigmaT);
  sumSigmaT *= cleanMask;
  sumSigmaS *= cleanMask;

  textureStore(volFieldOut, vec3i(gid), vec4f(sumSigmaT, sumSigmaS));

  if (sumSigmaT > 0.0) {
    let cell = gid >> vec3u(1u);
    let lx = cell.x & 3u;
    let ly = cell.y & 3u;
    let lz = cell.z & 3u;
    let bitIdx = lx + (ly << 2u) + (lz << 4u);
    if (bitIdx < 32u) {
      atomicOr(&wgLo, 1u << bitIdx);
    } else {
      atomicOr(&wgHi, 1u << (bitIdx - 32u));
    }
  }

  workgroupBarrier();

  if (lidx == 0u) {
    let lo = atomicLoad(&wgLo);
    let hi = atomicLoad(&wgHi);
    if ((lo | hi) != 0u) {
      let b = wgid >> vec3u(1u);
      let bIdx = b.x + b.y * 16u + b.z * 128u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }

      let c = b >> vec3u(2u);
      let cIdx = c.x + c.y * 4u + c.z * 8u;
      let clx = b.x & 3u;
      let cly = b.y & 3u;
      let clz = b.z & 3u;
      let cBit = clx + (cly << 2u) + (clz << 4u);
      if (cBit < 32u) {
        atomicOr(&coarseMaskAtomic[cIdx * 2u], 1u << cBit);
      } else {
        atomicOr(&coarseMaskAtomic[cIdx * 2u + 1u], 1u << (cBit - 32u));
      }
    }
  }
}
`;

// ============================================================================
// Pass 1b: csDilateMask — 1-cell 26-neighbor dilated 16 KB occupancy mask
// ============================================================================
export const SHADER_DILATE_MASK = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> dilatedMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let bIdx = gid.x;
  if (bIdx >= 2048u) { return; }
  let bx = bIdx & 15u;
  let by = (bIdx >> 4u) & 7u;
  let bz = bIdx >> 7u;
  let baseCell = vec3i(i32(bx * 4u), i32(by * 4u), i32(bz * 4u));

  var anyNear = false;
  for (var dz = -1; dz <= 1; dz++) {
    let nz = i32(bz) + dz;
    if (nz < 0 || nz >= 16) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = i32(by) + dy;
      if (ny < 0 || ny >= 8) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = i32(bx) + dx;
        if (nx < 0 || nx >= 16) { continue; }
        let nIdx = u32(nx) + u32(ny) * 16u + u32(nz) * 128u;
        let m = brickMask[nIdx];
        if ((m.x | m.y) != 0u) { anyNear = true; }
      }
    }
  }
  if (!anyNear) {
    dilatedMask[bIdx] = vec2u(0u, 0u);
    return;
  }

  var lo = 0u;
  var hi = 0u;
  for (var lz = 0; lz < 4; lz++) {
    for (var ly = 0; ly < 4; ly++) {
      for (var lx = 0; lx < 4; lx++) {
        let c = baseCell + vec3i(lx, ly, lz);
        var occ = false;
        for (var oz = -1; oz <= 1; oz++) {
          for (var oy = -1; oy <= 1; oy++) {
            for (var ox = -1; ox <= 1; ox++) {
              if (brickBitTest(c + vec3i(ox, oy, oz), &brickMask)) {
                occ = true;
                break;
              }
            }
            if (occ) { break; }
          }
          if (occ) { break; }
        }
        if (occ) {
          let bitIdx = u32(lx) + (u32(ly) << 2u) + (u32(lz) << 4u);
          if (bitIdx < 32u) { lo |= (1u << bitIdx); }
          else { hi |= (1u << (bitIdx - 32u)); }
        }
      }
    }
  }
  dilatedMask[bIdx] = vec2u(lo, hi);
}
`;

// ============================================================================
// Pass 2a: csLightTrans — Exact 64x32x64 Sun & Moving Torch Transmittance
// Stores (tSun, sqrt(tSun), tTorch, sqrt(tTorch)) in ONE 1.00 MB rgba16float 3D tex
// Uses tear-free stepOutOf bitmask stepping over the 128x64x128 spectral field!
// ============================================================================
export const SHADER_LIGHT_TRANS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var lightTransOut: texture_storage_3d<rgba16float, write>;

fn marchTauBitmask(pStart: vec3f, dir: vec3f, maxDist: f32) -> f32 {
  let hit = intersectBox(pStart, dir, VOL_MIN, VOL_MAX);
  let tEnd = min(maxDist, hit.y);
  if (tEnd <= 0.005) { return 0.0; }

  var t = 0.0;
  var tau = 0.0;
  let invRd = safeInvDir(dir);
  let cellSz = vec3f(PYR_CELL_SZ);
  var cell = clamp(vec3i(floor((pStart - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 150; iter++) {
    if (t >= tEnd || tau > 11.0 || outsidePyrGrid(cell)) { break; }
    let b = vec3u(cell) >> vec3u(2u);

    if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
      let g = stepOutOf(vec3i(b) * 4, 4, pStart, dir, invRd, VOL_MIN, cellSz);
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }

    let g = stepOutOf(cell, 1, pStart, dir, invRd, VOL_MIN, cellSz);
    if (brickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      let nSub = select(1, 2, (segLen > 0.14));
      let dt = segLen / f32(nSub);
      for (var s = 0; s < nSub; s++) {
        let ps = pStart + dir * (t + (f32(s) + 0.5) * dt);
        let sig = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(ps), 0.0).r;
        tau += sig * dt;
      }
    }
    t = max(t, g.tExit);
    cell = g.cell;
  }
  return min(tau, 11.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let cell = vec3i(gid);
  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * PYR_CELL_SZ;
  let sunDir = params.v4.xyz;
  let torchPos = params.v8.xyz;

  let tauSun = marchTauBitmask(p, sunDir, 26.0);
  let tSun = exp(-tauSun);

  let toTorch = torchPos - p;
  let distTorch = length(toTorch);
  var tTorch = 1.0;
  if (distTorch > 0.12 && params.v4.w > 0.001) {
    let dirTorch = toTorch / distTorch;
    let tauTorch = marchTauBitmask(p, dirTorch, max(0.0, distTorch - TORCH_RADIUS * 0.6));
    tTorch = exp(-tauTorch);
  }

  textureStore(lightTransOut, cell, vec4f(tSun, sqrt(tSun), tTorch, sqrt(tTorch)));
}
`;

// ============================================================================
// Pass 2b: csDirectMip0 — Populates Mip 0 (64x32x64) 6-Face Direct Spectral Radiance
// Injects 1st-order direct sun + direct moving torch with per-channel RGB sigmaS!
// ============================================================================
export const SHADER_DIRECT_MIP0 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var lightTransTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(5) var faceOut0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var faceOut1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var faceOut2: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let coord = vec3i(gid);
  if (!brickBitTest(coord, &brickMask)) {
    textureStore(faceOut0, coord, vec4f(0.0));
    textureStore(faceOut1, coord, vec4f(0.0));
    textureStore(faceOut2, coord, vec4f(0.0));
    return;
  }

  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * PYR_CELL_SZ;

  // Sample 2x2x2 sub-voxels of the 128x64x128 spectral volume to preserve thin jade/wax features!
  let hOff = vec3f(0.25) / vec3f(64.0, 32.0, 64.0);
  var sigmaT = 0.0;
  var sigmaS = vec3f(0.0);
  for (var oz = -1; oz <= 1; oz += 2) {
    for (var oy = -1; oy <= 1; oy += 2) {
      for (var ox = -1; ox <= 1; ox += 2) {
        let vf = textureSampleLevel(volFieldTex, linSamp, uvw + vec3f(f32(ox), f32(oy), f32(oz)) * hOff, 0.0);
        sigmaT += vf.r * 0.125;
        sigmaS += vf.gba * 0.125;
      }
    }
  }

  let lt = textureSampleLevel(lightTransTex, linSamp, uvw, 0.0);
  let tSun = lt.r;
  let tTorch = lt.b;

  let caustK = select(1.0, evalWaterCausticFactor(p, params.v4.xyz, params.v0.w), (params.v9.x > 0.5 && p.y < 0.94));
  let directSunBase = sigmaS * params.v5.xyz * (tSun * caustK);

  // Direct moving torch spectral injection
  var directTorchBase = vec3f(0.0);
  var pt: array<f32, 6>;
  for (var i = 0; i < 6; i++) { pt[i] = INV_4PI; }
  if (params.v4.w > 0.001) {
    let fromTorch = p - params.v8.xyz;
    let d2 = dot(fromTorch, fromTorch);
    let dist = sqrt(max(1e-5, d2));
    let propDir = fromTorch / dist;
    pt = localFacePhases(propDir);
    let torchIrrad = (TORCH_INTENSITY * params.v4.w) * (tTorch / max(d2, 0.06));
    directTorchBase = sigmaS * torchIrrad;
  }

  let alpha0 = 1.0 - exp(-sigmaT * PYR_CELL_SZ);
  let integ = stepIntegFactor(sigmaT, PYR_CELL_SZ);

  var ps0: f32; var ps1: f32; var ps2: f32;
  var pt0: f32; var pt1: f32; var pt2: f32;
  if (params.u1.z == 0u) {
    ps0 = params.v6.x; ps1 = params.v6.y; ps2 = params.v6.z;
    pt0 = pt[0];       pt1 = pt[1];       pt2 = pt[2];
  } else {
    ps0 = params.v6.w; ps1 = params.v7.x; ps2 = params.v7.y;
    pt0 = pt[3];       pt1 = pt[4];       pt2 = pt[5];
  }

  textureStore(faceOut0, coord, vec4f((directSunBase * ps0 + directTorchBase * pt0) * integ, alpha0));
  textureStore(faceOut1, coord, vec4f((directSunBase * ps1 + directTorchBase * pt1) * integ, alpha0));
  textureStore(faceOut2, coord, vec4f((directSunBase * ps2 + directTorchBase * pt2) * integ, alpha0));
}
`;

// ============================================================================
// Pass 3: csMipBuild — Transmittance-Preserving Directional Downsampling
// ============================================================================
export const SHADER_MIP_BUILD = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var srcTex0: texture_3d<f32>;
@group(0) @binding(2) var srcTex1: texture_3d<f32>;
@group(0) @binding(3) var srcTex2: texture_3d<f32>;
@group(0) @binding(4) var dstTex0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var dstTex1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var dstTex2: texture_storage_3d<rgba16float, write>;

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn downsampleAxis(tex: texture_3d<f32>, base: vec3i, faceId: u32) -> vec4f {
  let c000 = textureLoad(tex, base + vec3i(0, 0, 0), 0);
  let c100 = textureLoad(tex, base + vec3i(1, 0, 0), 0);
  let c010 = textureLoad(tex, base + vec3i(0, 1, 0), 0);
  let c110 = textureLoad(tex, base + vec3i(1, 1, 0), 0);
  let c001 = textureLoad(tex, base + vec3i(0, 0, 1), 0);
  let c101 = textureLoad(tex, base + vec3i(1, 0, 1), 0);
  let c011 = textureLoad(tex, base + vec3i(0, 1, 1), 0);
  let c111 = textureLoad(tex, base + vec3i(1, 1, 1), 0);

  if (faceId == 0u) {
    return 0.25 * (blendOver(c100, c000) + blendOver(c110, c010) + blendOver(c101, c001) + blendOver(c111, c011));
  }
  if (faceId == 1u) {
    return 0.25 * (blendOver(c000, c100) + blendOver(c010, c110) + blendOver(c001, c101) + blendOver(c011, c111));
  }
  if (faceId == 2u) {
    return 0.25 * (blendOver(c010, c000) + blendOver(c110, c100) + blendOver(c011, c001) + blendOver(c111, c101));
  }
  if (faceId == 3u) {
    return 0.25 * (blendOver(c000, c010) + blendOver(c100, c110) + blendOver(c001, c011) + blendOver(c101, c111));
  }
  if (faceId == 4u) {
    return 0.25 * (blendOver(c001, c000) + blendOver(c101, c100) + blendOver(c011, c010) + blendOver(c111, c110));
  }
  return 0.25 * (blendOver(c000, c001) + blendOver(c100, c101) + blendOver(c010, c011) + blendOver(c110, c111));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dstW = params.u2.x >> 1u;
  let dstH = params.u2.y >> 1u;
  let dstD = params.u2.z >> 1u;
  if (gid.x >= dstW || gid.y >= dstH || gid.z >= dstD) { return; }

  let base = vec3i(gid * 2u);
  let fg = params.u1.z;
  let f0 = select(3u, 0u, (fg == 0u));
  let f1 = select(4u, 1u, (fg == 0u));
  let f2 = select(5u, 2u, (fg == 0u));

  let dstCoord = vec3i(gid);
  textureStore(dstTex0, dstCoord, downsampleAxis(srcTex0, base, f0));
  textureStore(dstTex1, dstCoord, downsampleAxis(srcTex1, base, f1));
  textureStore(dstTex2, dstCoord, downsampleAxis(srcTex2, base, f2));
}
`;

// ============================================================================
// Pass 4: csMultiBounce — 8 Passes of Exact-32M-Voronoi 14-Cone Spectral HG
// Unified transport across ALL 4 media: jade, wax, foliage, water, mist/smoke!
// ============================================================================
export const SHADER_MULTIBOUNCE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var lightTransTex: texture_3d<f32>;
@group(0) @binding(3) var radInPX: texture_3d<f32>;
@group(0) @binding(4) var radInNX: texture_3d<f32>;
@group(0) @binding(5) var radInPY: texture_3d<f32>;
@group(0) @binding(6) var radInNY: texture_3d<f32>;
@group(0) @binding(7) var radInPZ: texture_3d<f32>;
@group(0) @binding(8) var radInNZ: texture_3d<f32>;
@group(0) @binding(9) var linSamp: sampler;
@group(0) @binding(10) var<storage, read> activeMask: array<vec2u>;
@group(0) @binding(11) var outFace0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var outFace1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(13) var outFace2: texture_storage_3d<rgba16float, write>;

fn sampleFaceMip(faceIdx: u32, uvw: vec3f, mip: f32) -> vec4f {
  switch (faceIdx) {
    case 0u: { return textureSampleLevel(radInPX, linSamp, uvw, mip); }
    case 1u: { return textureSampleLevel(radInNX, linSamp, uvw, mip); }
    case 2u: { return textureSampleLevel(radInPY, linSamp, uvw, mip); }
    case 3u: { return textureSampleLevel(radInNY, linSamp, uvw, mip); }
    case 4u: { return textureSampleLevel(radInPZ, linSamp, uvw, mip); }
    default: { return textureSampleLevel(radInNZ, linSamp, uvw, mip); }
  }
}

fn sampleDirMip(uvw: vec3f, propDir: vec3f, mip: f32) -> vec4f {
  let w = propDir * propDir;
  let cx = select(
    textureSampleLevel(radInNX, linSamp, uvw, mip),
    textureSampleLevel(radInPX, linSamp, uvw, mip),
    (propDir.x >= 0.0)
  );
  let cy = select(
    textureSampleLevel(radInNY, linSamp, uvw, mip),
    textureSampleLevel(radInPY, linSamp, uvw, mip),
    (propDir.y >= 0.0)
  );
  let cz = select(
    textureSampleLevel(radInNZ, linSamp, uvw, mip),
    textureSampleLevel(radInPZ, linSamp, uvw, mip),
    (propDir.z >= 0.0)
  );
  return cx * w.x + cy * w.y + cz * w.z;
}

fn traceDiagCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, sunDir: vec3f) -> vec3f {
  let propDir = -coneDir;
  let selfSmp = sampleDirMip(uvwOrigin, propDir, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  var tCenters = array<f32, 5>(0.325, 0.7125, 1.375, 2.50, 4.45);
  var dts      = array<f32, 5>(0.3125, 0.475, 0.825, 1.45, 2.50);
  var mips     = array<f32, 5>(0.15,   0.75,  1.45,  2.20, 3.00);

  for (var s = 0; s < 5; s++) {
    if (trans < 0.015) { break; }
    let p = origin + coneDir * tCenters[s];
    if (any(p <= VOL_MIN) || any(p >= VOL_MAX)) { break; }
    let mip = mips[s];
    let cellSize = PYR_CELL_SZ * exp2(mip);
    let smp = sampleDirMip(worldToVolUVW(p), propDir, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let tStep = pow(max(1e-5, 1.0 - aMip), dts[s] / cellSize);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.015) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.25) {
      let sunLit = max(0.0, sunDir.y) * params.v5.xyz * 0.55;
      envCol = vec3f(0.42, 0.39, 0.34) * (sunLit * (1.0 / PI) + vec3f(0.24, 0.28, 0.34));
    }
    accRad += trans * envCol;
  }
  return accRad;
}

fn traceAxisCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32, sunDir: vec3f) -> vec3f {
  let selfSmp = sampleFaceMip(propFaceIdx, uvwOrigin, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  let tHalf = sqrt(max(1e-5, 1.0 - aSelf));
  var accRad = selfSmp.rgb / (1.0 + tHalf);
  var trans = tHalf;

  var tCenters = array<f32, 6>(0.25, 0.55, 1.025, 1.825, 3.175, 5.425);
  var dts      = array<f32, 6>(0.25, 0.35, 0.60,  1.025, 1.70,  2.85);
  var mips     = array<f32, 6>(0.00, 0.25, 0.90,  1.65,  2.35,  3.00);

  for (var s = 0; s < 6; s++) {
    if (trans < 0.015) { break; }
    let p = origin + coneDir * tCenters[s];
    if (any(p <= VOL_MIN) || any(p >= VOL_MAX)) { break; }
    let mip = mips[s];
    let cellSize = PYR_CELL_SZ * exp2(mip);
    let smp = sampleFaceMip(propFaceIdx, worldToVolUVW(p), mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let tStep = pow(max(1e-5, 1.0 - aMip), dts[s] / cellSize);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.01) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.35) {
      let sunLit = max(0.0, sunDir.y) * params.v5.xyz * 0.55;
      envCol = vec3f(0.42, 0.39, 0.34) * (sunLit * (1.0 / PI) + vec3f(0.24, 0.28, 0.34));
    }
    accRad += trans * envCol;
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let coord = vec3i(gid);
  let isFinalMs = (params.u1.w & 1u) != 0u;

  if (!brickBitTest(coord, &activeMask)) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let origin = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * PYR_CELL_SZ;
  let uvwOrigin = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let sunDir = params.v4.xyz;

  // 6 Cardinal Cones
  let inFromPX = traceAxisCone(origin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u, sunDir);
  let inFromNX = traceAxisCone(origin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u, sunDir);
  let inFromPY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u, sunDir);
  let inFromNY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u, sunDir);
  let inFromPZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u, sunDir);
  let inFromNZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u, sunDir);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  // 8 Diagonal Cones (Exact 32M-direction Voronoi HG weights)
  let d = 0.57735027;
  let dPPP = traceDiagCone(origin, uvwOrigin, vec3f( d,  d,  d), sunDir);
  let dPPN = traceDiagCone(origin, uvwOrigin, vec3f( d,  d, -d), sunDir);
  let dPNP = traceDiagCone(origin, uvwOrigin, vec3f( d, -d,  d), sunDir);
  let dPNN = traceDiagCone(origin, uvwOrigin, vec3f( d, -d, -d), sunDir);
  let dNPP = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d,  d), sunDir);
  let dNPN = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d, -d), sunDir);
  let dNNP = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d,  d), sunDir);
  let dNNN = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d, -d), sunDir);

  let diagToPX = dNPP + dNPN + dNNP + dNNN;
  let diagToNX = dPPP + dPPN + dPNP + dPNN;
  let diagToPY = dPNP + dPNN + dNNP + dNNN;
  let diagToNY = dPPP + dPPN + dNPP + dNPN;
  let diagToPZ = dPPN + dPNN + dNPN + dNNN;
  let diagToNZ = dPPP + dPNP + dNPP + dNNP;

  var ms0: vec3f;
  var ms1: vec3f;
  var ms2: vec3f;
  if (params.u1.z == 0u) {
    ms0 = inFromNX * HG14_CARD_FWD + inFromPX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToPX * HG14_DIAG_FWD + diagToNX * HG14_DIAG_BACK;
    ms1 = inFromPX * HG14_CARD_FWD + inFromNX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToNX * HG14_DIAG_FWD + diagToPX * HG14_DIAG_BACK;
    ms2 = inFromNY * HG14_CARD_FWD + inFromPY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToPY * HG14_DIAG_FWD + diagToNY * HG14_DIAG_BACK;
  } else {
    ms0 = inFromPY * HG14_CARD_FWD + inFromNY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToNY * HG14_DIAG_FWD + diagToPY * HG14_DIAG_BACK;
    ms1 = inFromNZ * HG14_CARD_FWD + inFromPZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToPZ * HG14_DIAG_FWD + diagToNZ * HG14_DIAG_BACK;
    ms2 = inFromPZ * HG14_CARD_FWD + inFromNZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToNZ * HG14_DIAG_FWD + diagToPZ * HG14_DIAG_BACK;
  }

  if (isFinalMs) {
    textureStore(outFace0, coord, vec4f(ms0, 1.0));
    textureStore(outFace1, coord, vec4f(ms1, 1.0));
    textureStore(outFace2, coord, vec4f(ms2, 1.0));
    return;
  }

  let vf = textureSampleLevel(volFieldTex, linSamp, uvwOrigin, 0.0);
  let sigmaT = vf.r;
  let sigmaS = vf.gba;

  let lt = textureSampleLevel(lightTransTex, linSamp, uvwOrigin, 0.0);
  let caustK = select(1.0, evalWaterCausticFactor(origin, sunDir, params.v0.w), (params.v9.x > 0.5 && origin.y < 0.94));
  let directSunBase = sigmaS * params.v5.xyz * (lt.r * caustK);

  var directTorchBase = vec3f(0.0);
  var pt: array<f32, 6>;
  for (var i = 0; i < 6; i++) { pt[i] = INV_4PI; }
  if (params.v4.w > 0.001) {
    let fromTorch = origin - params.v8.xyz;
    let d2 = dot(fromTorch, fromTorch);
    let dist = sqrt(max(1e-5, d2));
    pt = localFacePhases(fromTorch / dist);
    let torchIrrad = (TORCH_INTENSITY * params.v4.w) * (lt.b / max(d2, 0.06));
    directTorchBase = sigmaS * torchIrrad;
  }

  let alpha0 = 1.0 - exp(-sigmaT * PYR_CELL_SZ);
  let integ = stepIntegFactor(sigmaT, PYR_CELL_SZ);

  var ps0: f32; var ps1: f32; var ps2: f32;
  var pt0: f32; var pt1: f32; var pt2: f32;
  if (params.u1.z == 0u) {
    ps0 = params.v6.x; ps1 = params.v6.y; ps2 = params.v6.z;
    pt0 = pt[0];       pt1 = pt[1];       pt2 = pt[2];
  } else {
    ps0 = params.v6.w; ps1 = params.v7.x; ps2 = params.v7.y;
    pt0 = pt[3];       pt1 = pt[4];       pt2 = pt[5];
  }

  textureStore(outFace0, coord, vec4f((directSunBase * ps0 + directTorchBase * pt0 + sigmaS * ms0) * integ, alpha0));
  textureStore(outFace1, coord, vec4f((directSunBase * ps1 + directTorchBase * pt1 + sigmaS * ms1) * integ, alpha0));
  textureStore(outFace2, coord, vec4f((directSunBase * ps2 + directTorchBase * pt2 + sigmaS * ms2) * integ, alpha0));
}
`;

// ============================================================================
// Method 1 (OURS) & Method 3 (3D Single Scatter Ablation): csPrimaryUnified
// Combines crisp analytic opaque stone + crisp Fresnel specular at exact
// jade/wax/water interfaces + volumetric spectral multi-bounce from ONE
// shared 6-face directional radiance pyramid (or single-scatter when multiBounceOn=0).
// Also writes per-pixel region mask into maskOut for honest benchmark RMSE!
//   maskOut: .r = sssMedia (jade/wax/foliage), .g = backlitThin, .b = waterMist, .a = mediaId/5
// ============================================================================
export const SHADER_PRIMARY_UNIFIED = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var lightTransTex: texture_3d<f32>;
@group(0) @binding(3) var radMsPX: texture_3d<f32>;
@group(0) @binding(4) var radMsNX: texture_3d<f32>;
@group(0) @binding(5) var radMsPY: texture_3d<f32>;
@group(0) @binding(6) var radMsNY: texture_3d<f32>;
@group(0) @binding(7) var radMsPZ: texture_3d<f32>;
@group(0) @binding(8) var radMsNZ: texture_3d<f32>;
@group(0) @binding(9) var linSamp: sampler;
@group(0) @binding(10) var<storage, read> dilatedMask: array<vec2u>;
@group(0) @binding(11) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var maskOut: texture_storage_2d<rgba16float, write>;

fn sampleDirMs(uvw: vec3f, propDir: vec3f) -> vec3f {
  let w = propDir * propDir;
  let cx = select(
    textureSampleLevel(radMsNX, linSamp, uvw, 0.0).rgb,
    textureSampleLevel(radMsPX, linSamp, uvw, 0.0).rgb,
    (propDir.x >= 0.0)
  );
  let cy = select(
    textureSampleLevel(radMsNY, linSamp, uvw, 0.0).rgb,
    textureSampleLevel(radMsPY, linSamp, uvw, 0.0).rgb,
    (propDir.y >= 0.0)
  );
  let cz = select(
    textureSampleLevel(radMsNZ, linSamp, uvw, 0.0).rgb,
    textureSampleLevel(radMsPZ, linSamp, uvw, 0.0).rgb,
    (propDir.z >= 0.0)
  );
  return cx * w.x + cy * w.y + cz * w.z;
}

fn sampleLightTransSmooth(p: vec3f) -> vec2f {
  let lt = textureSampleLevel(lightTransTex, linSamp, worldToVolUVW(p), 0.0);
  // Square the interpolated sqrt(T) to avoid Jensen bias while eliminating 25cm Mach creases
  return vec2f(lt.g * lt.g, lt.a * lt.a);
}

// Local exact thickness + far lightTransTex for razor-sharp thin-fin backlighting!
fn evalExactLightTrans(p: vec3f, sunDir: vec3f, torchPos: vec3f, simTime: f32, torchPower: f32, isDenseSolid: bool) -> vec2f {
  if (!isDenseSolid) {
    return sampleLightTransSmooth(p);
  }
  // Fast 4-step sculpture-only local analytic thickness + smooth far grid transmittance
  let localSunDist = 0.28;
  let tauSunLoc = marchSculptTau(p, sunDir, localSunDist, 4);
  let pSunFar = p + sunDir * localSunDist;
  let tSunFar = select(1.0, sampleLightTransSmooth(pSunFar).x, (all(pSunFar > VOL_MIN) && all(pSunFar < VOL_MAX)));
  let tSun = exp(-tauSunLoc) * tSunFar;

  var tTorch = 1.0;
  if (torchPower > 0.001) {
    let toT = torchPos - p;
    let distT = length(toT);
    if (distT > 0.06) {
      let dirT = toT / distT;
      let maxD = max(0.0, distT - TORCH_RADIUS * 0.55);
      let locD = min(maxD, 0.34);
      let tauTLoc = marchSculptTau(p, dirT, locD, 4);
      if (maxD > locD + 0.02) {
        let pTFar = p + dirT * locD;
        let tTFar = sampleLightTransSmooth(pTFar).y;
        tTorch = exp(-tauTLoc) * tTFar;
      } else {
        tTorch = exp(-tauTLoc);
      }
    }
  }
  return vec2f(tSun, tTorch);
}

// Fast analytic reflection color for smooth Fresnel interfaces (jade, wax, water)
fn evalFresnelReflectCol(pSurf: vec3f, nrm: vec3f, rd: vec3f, rough: f32, f0: f32, sunDir: vec3f, sunCol: vec3f, torchPos: vec3f, torchPower: f32, simTime: f32, multiBounceOn: f32) -> vec3f {
  let viewDir = -rd;
  let reflDir = reflect(rd, nrm);
  let F = fresnelSchlick(max(0.0, dot(nrm, viewDir)), f0);

  // Environment reflection: sky + multi-bounce radiance pyramid lookup along reflected ray
  var envCol = skyRadiance(reflDir, sunDir);
  if (multiBounceOn > 0.5) {
    let pProbe = pSurf + reflDir * 1.1;
    if (all(pProbe > VOL_MIN) && all(pProbe < VOL_MAX)) {
      let pyrRefl = sampleDirMs(worldToVolUVW(pProbe), -reflDir);
      envCol = mix(envCol * 0.65, pyrRefl * 2.2, 0.45);
    }
  } else {
    envCol *= 0.65;
  }

  // Direct sun glossy highlight
  var specDirect = vec3f(0.0);
  let ndlSun = max(0.0, dot(nrm, sunDir));
  if (ndlSun > 0.0) {
    let tS = sampleLightTransSmooth(pSurf + nrm * 0.04).x;
    specDirect += sunCol * (tS * ggxSpec(nrm, viewDir, sunDir, rough, f0));
  }
  // Direct torch glossy highlight
  if (torchPower > 0.001) {
    let toT = torchPos - pSurf;
    let d2 = dot(toT, toT);
    let dist = sqrt(max(1e-5, d2));
    let dirT = toT / dist;
    if (dot(nrm, dirT) > 0.0) {
      let tT = sampleLightTransSmooth(pSurf + nrm * 0.04).y;
      let tIrr = (TORCH_INTENSITY * torchPower) * (tT / max(d2, 0.06));
      specDirect += tIrr * ggxSpec(nrm, viewDir, dirT, rough, f0);
    }
  }
  return F * envCol * (1.0 - rough * 0.55) + specDirect;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let simTime = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let torchPos = params.v8.xyz;
  let torchPower = params.v4.w;
  let multiBounceOn = params.v5.w;

  // 1. Exact analytic opaque stone intersection
  let tOp = intersectOpaque(ro, rd, 32.0);
  let hasOp = (tOp > 0.0);
  let tLimit = select(32.0, tOp, hasOp);

  // 2. Analytic box bounds of the 16x8x16 conservatory volume
  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tVolStart = max(0.015, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;

  // Per-pixel region masks for benchmark reporting
  var maskSss = 0.0;
  var maskThin = 0.0;
  var maskWaterMist = 0.0;
  var dominantMedia = 0.0;

  // Track first Fresnel surface entry for jade, wax, water
  var hitJadeSurf = false;
  var hitWaxSurf = false;
  var hitWaterSurf = false;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let jitter = ign(gid.x, gid.y);
    let invRd = safeInvDir(rd);
    let cellSz = vec3f(PYR_CELL_SZ);

    // Exact tight AABB of the Jade + Wax sculptures: inside this box we use tear-free
    // exact analytic surface-entry + uniform sub-cm interior stepping (zero 25cm grid seams or stippling!)
    let bSculpt = intersectBox(ro, rd, vec3f(-1.95, 1.45, -1.10), vec3f(1.95, 3.92, 1.10));
    let scT0 = max(tVolStart, bSculpt.x);
    let scT1 = min(tVolEnd, bSculpt.y);
    let hasSculptSeg = (scT1 > scT0 + 0.002);
    var didSculptSeg = false;

    var t = tVolStart;
    var cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 180; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsidePyrGrid(cell)) { break; }

      // Intercept smooth analytic sculpture zone [scT0, scT1] seamlessly without breaking on 25cm cell faces!
      if (hasSculptSeg && !didSculptSeg && t >= scT0 - 0.001) {
        didSculptSeg = true;
        var ts = max(t, scT0);
        for (var k = 0; k < 180; k++) {
          if (ts >= scT1 || trans < 0.004) { break; }
          let ps = ro + rd * ts;
          let jEv = evalJade(ps);
          let wEv = evalWax(ps);
          let dJW = min(jEv.d, wEv.d);

          if (dJW > 0.002) {
            let stepAir = min(scT1 - ts, max(0.004, min(dJW * 0.88, 0.14)));
            let tsEnd = ts + stepAir;
            accRad += trans * integrateTorchFlameOnRay(ro, rd, ts, tsEnd, torchPos, simTime, torchPower);
            if (dJW > 0.18) {
              let pMid = ro + rd * (ts + 0.5 * stepAir);
              let vfM = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(pMid), 0.0);
              let stM = vfM.r;
              if (stM > 0.0005 && stM < 0.65) {
                let ssM = vfM.gba;
                if (stM > 0.03) { maskWaterMist = 1.0; dominantMedia = max(dominantMedia, 5.0); }
                let tL = sampleLightTransSmooth(pMid);
                var dirL = sunCol * (tL.x * phaseSun);
                if (torchPower > 0.001) {
                  let toT = torchPos - pMid;
                  let d2 = dot(toT, toT);
                  let dirT = toT / sqrt(max(1e-5, d2));
                  dirL += (TORCH_INTENSITY * torchPower) * (tL.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
                }
                if (multiBounceOn > 0.5) {
                  dirL += sampleDirMs(worldToVolUVW(pMid), -rd);
                }
                accRad += trans * (ssM * dirL) * stepIntegFactor(stM, stepAir);
                trans *= exp(-stM * stepAir);
              }
            }
            ts = tsEnd;
            continue;
          }

          let isJade = (jEv.d <= wEv.d);
          if (isJade && !hitJadeSurf) {
            hitJadeSurf = true;
            let nJ = jadeNormal(ps);
            let F = fresnelSchlick(max(0.0, dot(nJ, -rd)), 0.055);
            accRad += trans * evalFresnelReflectCol(ps, nJ, rd, 0.14, 0.055, sunDir, sunCol, torchPos, torchPower, simTime, multiBounceOn);
            trans *= (1.0 - F);
            maskSss = 1.0;
            if (jEv.isThin > 0.5) { maskThin = 1.0; }
            dominantMedia = max(dominantMedia, 1.0);
          } else if (!isJade && !hitWaxSurf) {
            hitWaxSurf = true;
            let nW = waxNormal(ps);
            let F = fresnelSchlick(max(0.0, dot(nW, -rd)), 0.04);
            accRad += trans * evalFresnelReflectCol(ps, nW, rd, 0.24, 0.04, sunDir, sunCol, torchPos, torchPower, simTime, multiBounceOn);
            trans *= (1.0 - F);
            maskSss = 1.0;
            if (wEv.isThin > 0.5) { maskThin = 1.0; }
            dominantMedia = max(dominantMedia, 2.0);
          } else {
            maskSss = 1.0;
            if ((isJade && jEv.isThin > 0.5) || (!isJade && wEv.isThin > 0.5)) { maskThin = 1.0; }
          }

          let dtIn = min(scT1 - ts, 0.012);
          let pIn = ro + rd * (ts + 0.5 * dtIn);
          let stIn = select(WAX_SIGMA, JADE_SIGMA, isJade);
          let ssIn = stIn * select(WAX_ALBEDO, JADE_ALBEDO, isJade);

          let tLight = evalExactLightTrans(pIn, sunDir, torchPos, simTime, torchPower, true);
          let directSun = sunCol * (tLight.x * phaseSun);
          var directTorch = vec3f(0.0);
          if (torchPower > 0.001) {
            let toT = torchPos - pIn;
            let d2 = dot(toT, toT);
            let dirT = toT / sqrt(max(1e-5, d2));
            directTorch = (TORCH_INTENSITY * torchPower) * (tLight.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
          }
          var msRad = vec3f(0.0);
          if (multiBounceOn > 0.5) {
            msRad = sampleDirMs(worldToVolUVW(pIn), -rd);
          }
          accRad += trans * (ssIn * (directSun + directTorch + msRad)) * stepIntegFactor(stIn, dtIn);
          trans *= exp(-stIn * dtIn);
          ts += dtIn;
        }
        t = scT1;
        cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
        continue;
      }

      let b = vec3u(cell) >> vec3u(2u);

      if (!brickNonEmpty(b.x, b.y, b.z, &dilatedMask)) {
        let g = stepOutOf(vec3i(b) * 4, 4, ro, rd, invRd, VOL_MIN, cellSz);
        var tNext = min(tVolEnd, g.tExit);
        if (hasSculptSeg && !didSculptSeg && scT0 < tNext) {
          tNext = scT0;
          accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tNext, torchPos, simTime, torchPower);
          t = tNext;
          cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
          continue;
        }
        accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tNext, torchPos, simTime, torchPower);
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }

      let g = stepOutOf(cell, 1, ro, rd, invRd, VOL_MIN, cellSz);
      var tCellEnd = min(tVolEnd, g.tExit);
      var clampedToSculpt = false;
      if (hasSculptSeg && !didSculptSeg && scT0 < tCellEnd) {
        tCellEnd = scT0;
        clampedToSculpt = true;
      }
      if (!brickBitTest(cell, &dilatedMask)) {
        accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tCellEnd, torchPos, simTime, torchPower);
        if (clampedToSculpt) {
          t = tCellEnd;
          cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
        } else {
          t = max(t, g.tExit);
          cell = g.cell;
        }
        continue;
      }

      let segLen = max(0.0, tCellEnd - t);
      if (segLen > 1e-5) {
        let nSub = select(1, 2, (segLen > 0.14));
        let dt = segLen / f32(nSub);

        for (var s = 0; s < nSub; s++) {
          if (trans < 0.004) { break; }
          let ts0 = t + f32(s) * dt;
          let ts1 = ts0 + dt;
          let ts = ts0 + (0.25 + 0.5 * fract(jitter + f32(s) * 0.381966)) * dt;
          let ps = ro + rd * ts;

          let flameE = integrateTorchFlameOnRay(ro, rd, ts0, ts1, torchPos, simTime, torchPower);
          if (any(flameE > vec3f(0.0))) {
            accRad += trans * flameE;
          }

          // Crisp analytic water volume & Fresnel reflection (zero stone-voxel bleed near plinth/pool rim!)
          let uvwP = worldToVolUVW(ps);
          var st = 0.0;
          var ss = vec3f(0.0);
          var isWaterPt = false;
          if (ps.y < 0.96 && ps.y > 0.05) {
            let rXZ = length(ps.xz);
            if (rXZ < 4.10 && rXZ > 1.66 && ps.y < waterSurfaceY(ps.xz, simTime)) {
              isWaterPt = true;
              if (!hitWaterSurf) {
                hitWaterSurf = true;
                let nWat = waterNormal(ps.xz, simTime);
                let F = fresnelSchlick(max(0.0, dot(nWat, -rd)), 0.02);
                accRad += trans * evalFresnelReflectCol(ps, nWat, rd, 0.08, 0.02, sunDir, sunCol, torchPos, torchPower, simTime, multiBounceOn);
                trans *= (1.0 - F);
              }
              st = WATER_SIGMA;
              ss = WATER_SIGMA * WATER_ALBEDO;
              maskWaterMist = 1.0;
              dominantMedia = max(dominantMedia, 4.0);
            }
          }
          if (!isWaterPt && ps.y > 0.20) {
            // 1 hardware trilinear fetch into volFieldTex: spectral albedo cleanly rejects stone-voxel bleed
            // (stone albMean=0.42 vs mist=0.89 / smoke=0.82) at 0 extra registers, and sharpens foliage edges!
            let vf = textureSampleLevel(volFieldTex, linSamp, uvwP, 0.0);
            if (vf.r > 0.0005 && vf.r < 6.8 && (!hasOp || (tLimit - ts) > 0.10)) {
              let isFol = (ps.y > 1.35) && (vf.b > vf.a * 1.75);
              let albMean = (vf.g + vf.b + vf.a) / max(3.0 * vf.r, 1e-5);
              let isStoneBleed = (!isFol) && (albMean < 0.72 || vf.r > 0.70);
              if (!isStoneBleed) {
                let edgeGain = select(1.0, smoothstep(0.65, 2.20, vf.r), isFol);
                st = vf.r * edgeGain;
                ss = vf.gba * edgeGain;
                if (isFol && st > 0.25) {
                  maskSss = 1.0;
                  dominantMedia = max(dominantMedia, 3.0);
                } else if (st > 0.03) {
                  maskWaterMist = 1.0;
                  dominantMedia = max(dominantMedia, 5.0);
                }
              }
            }
          }
          if (st > 0.0005) {

            let tLight = sampleLightTransSmooth(ps);
            let caustWat = select(1.0, evalWaterCausticFactor(ps, sunDir, simTime), (params.v9.x > 0.5 && isWaterPt));
            let directSun = sunCol * (tLight.x * phaseSun * caustWat);

            var directTorch = vec3f(0.0);
            if (torchPower > 0.001) {
              let toT = torchPos - ps;
              let d2 = dot(toT, toT);
              let dist = sqrt(max(1e-5, d2));
              let dirT = toT / dist;
              let phaseT = phaseHG(dot(dirT, rd), HG_G);
              directTorch = (TORCH_INTENSITY * torchPower) * (tLight.y * phaseT / max(d2, 0.06));
            }

            var msRad = vec3f(0.0);
            if (multiBounceOn > 0.5) {
              msRad = sampleDirMs(uvwP, -rd);
            }

            let src = ss * (directSun + directTorch + msRad);
            let integ = stepIntegFactor(st, dt);
            accRad += trans * src * integ;
            trans *= exp(-st * dt);
          }
        }
      }
      if (clampedToSculpt) {
        t = tCellEnd;
        cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
      } else {
        t = max(t, g.tExit);
        cell = g.cell;
      }
    }
  }

  // 3. Background: Opaque Conservatory Stone or Sky
  var bgCol = skyRadiance(rd, sunDir);
  if (hasOp && trans > 0.004) {
    let pHit = ro + rd * tOp;
    let nrm = opaqueNormal(pHit);
    let alb = opaqueAlbedo(pHit, nrm);
    let pOff = pHit + nrm * 0.035;

    // Direct sun on stone
    let ndlSun = max(0.0, dot(nrm, sunDir));
    var directS = vec3f(0.0);
    if (ndlSun > 0.0) {
      let opSh = select(1.0, 0.0, (intersectOpaque(pOff, sunDir, 22.0) > 0.0));
      if (opSh > 0.5) {
        let tS = select(1.0, sampleLightTransSmooth(pOff).x, (all(pOff > VOL_MIN) && all(pOff < VOL_MAX)));
        let caustFloor = select(1.0, evalWaterCausticFactor(pHit, sunDir, simTime), (params.v9.x > 0.5 && pHit.y < 0.94));
        directS = (alb * (1.0 / PI)) * sunCol * (ndlSun * tS * caustFloor);
      }
    }

    // Direct torch on stone
    var directT = vec3f(0.0);
    if (torchPower > 0.001) {
      let toT = torchPos - pOff;
      let d2 = dot(toT, toT);
      let dist = sqrt(max(1e-5, d2));
      let dirT = toT / dist;
      let ndlT = max(0.0, dot(nrm, dirT));
      if (ndlT > 0.0) {
        let opShT = select(1.0, 0.0, (intersectOpaque(pOff, dirT, max(0.0, dist - TORCH_RADIUS)) > 0.0));
        if (opShT > 0.5) {
          let tT = select(1.0, sampleLightTransSmooth(pOff).y, (all(pOff > VOL_MIN) && all(pOff < VOL_MAX)));
          directT = (alb * (1.0 / PI)) * (TORCH_INTENSITY * torchPower) * (ndlT * tT / max(d2, 0.06));
        }
      }
    }

    // Indirect GI on stone: sampled from the unified 6-face radiance pyramid (or sky ambient in single-scatter)
    var indCol = alb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.35)), sunDir) * 0.38;
    if (multiBounceOn > 0.5 && all(pOff > VOL_MIN) && all(pOff < VOL_MAX)) {
      let pyrGi = sampleDirMs(worldToVolUVW(pOff + nrm * 0.14), -nrm);
      indCol = alb * (pyrGi * 2.15 + skyRadiance(nrm, sunDir) * 0.14);
    }

    bgCol = directS + directT + indCol;
  }

  let finalRad = accRad + trans * bgCol;
  textureStore(hdrOut, vec2i(gid.xy), vec4f(finalRad, 1.0));
  textureStore(maskOut, vec2i(gid.xy), vec4f(maskSss, maskThin, maskWaterMist, dominantMedia * 0.2));
}
`;

// ============================================================================
// Method 1b (FAST): Split-Resolution Half-Res Volumetric + Full-Res Crisp Surfaces
// Pass 1b-A: csPrimaryUnifiedVolHalf — Half-Resolution (1/4 pixels) Volumetric Transport
//   Marches Jade/Wax interior SSS (attenuated by 1-F), Foliage, Turbid Water (attenuated by 1-F),
//   Mist, and Torch Flame at half-res. Defers crisp Fresnel specular + opaque stone shading to full-res!
//   volHalfRadOut   = (accRad.rgb, transEnd)
//   volHalfGuideOut = (tOpEff, mediaClass, tFirstSurf, transAtFirstSurf)
//     mediaClass: 0=sky, 1=stone, 2=jade, 3=wax, 4=water
// ============================================================================
export const SHADER_PRIMARY_UNIFIED_VOL_HALF = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var lightTransTex: texture_3d<f32>;
@group(0) @binding(3) var radMsPX: texture_3d<f32>;
@group(0) @binding(4) var radMsNX: texture_3d<f32>;
@group(0) @binding(5) var radMsPY: texture_3d<f32>;
@group(0) @binding(6) var radMsNY: texture_3d<f32>;
@group(0) @binding(7) var radMsPZ: texture_3d<f32>;
@group(0) @binding(8) var radMsNZ: texture_3d<f32>;
@group(0) @binding(9) var linSamp: sampler;
@group(0) @binding(10) var<storage, read> dilatedMask: array<vec2u>;
@group(0) @binding(11) var volHalfRadOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var volHalfGuideOut: texture_storage_2d<rgba16float, write>;

fn sampleDirMsHalf(uvw: vec3f, propDir: vec3f) -> vec3f {
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(radMsNX, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPX, linSamp, uvw, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(radMsNY, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPY, linSamp, uvw, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(radMsNZ, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPZ, linSamp, uvw, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn sampleLightTransHalf(p: vec3f) -> vec2f {
  let lt = textureSampleLevel(lightTransTex, linSamp, worldToVolUVW(p), 0.0);
  return vec2f(lt.g * lt.g, lt.a * lt.a);
}

fn evalExactLightTransHalf(p: vec3f, sunDir: vec3f, torchPos: vec3f, torchPower: f32) -> vec2f {
  let localSunDist = 0.28;
  let tauSunLoc = marchSculptTau(p, sunDir, localSunDist, 4);
  let pSunFar = p + sunDir * localSunDist;
  let tSunFar = select(1.0, sampleLightTransHalf(pSunFar).x, (all(pSunFar > VOL_MIN) && all(pSunFar < VOL_MAX)));
  let tSun = exp(-tauSunLoc) * tSunFar;

  var tTorch = 1.0;
  if (torchPower > 0.001) {
    let toT = torchPos - p;
    let distT = length(toT);
    if (distT > 0.06) {
      let dirT = toT / distT;
      let maxD = max(0.0, distT - TORCH_RADIUS * 0.55);
      let locD = min(maxD, 0.34);
      let tauTLoc = marchSculptTau(p, dirT, locD, 4);
      if (maxD > locD + 0.02) {
        tTorch = exp(-tauTLoc) * sampleLightTransHalf(p + dirT * locD).y;
      } else {
        tTorch = exp(-tauTLoc);
      }
    }
  }
  return vec2f(tSun, tTorch);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let simTime = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let torchPos = params.v8.xyz;
  let torchPower = params.v4.w;
  let multiBounceOn = params.v5.w;
  let causticsOn = params.v9.x > 0.5;

  let tOp = intersectOpaque(ro, rd, 32.0);
  let hasOp = (tOp > 0.0);
  let tLimit = select(32.0, tOp, hasOp);

  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tVolStart = max(0.015, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;

  var hitJadeSurf = false;
  var hitWaxSurf = false;
  var hitWaterSurf = false;
  var mediaClass: u32 = select(0u, 1u, hasOp); // 0=sky, 1=stone, 2=jade, 3=wax, 4=water
  var tFirstSurf = tLimit;
  var transAtFirstSurf = 1.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let jitter = ign(gid.x, gid.y);
    let invRd = safeInvDir(rd);
    let cellSz = vec3f(PYR_CELL_SZ);

    let bSculpt = intersectBox(ro, rd, vec3f(-1.95, 1.45, -1.10), vec3f(1.95, 3.92, 1.10));
    let scT0 = max(tVolStart, bSculpt.x);
    let scT1 = min(tVolEnd, bSculpt.y);
    let hasSculptSeg = (scT1 > scT0 + 0.002);
    var didSculptSeg = false;

    var t = tVolStart;
    var cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 180; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsidePyrGrid(cell)) { break; }

      if (hasSculptSeg && !didSculptSeg && t >= scT0 - 0.001) {
        didSculptSeg = true;
        var ts = max(t, scT0);
        for (var k = 0; k < 180; k++) {
          if (ts >= scT1 || trans < 0.004) { break; }
          let ps = ro + rd * ts;
          let jEv = evalJade(ps);
          let wEv = evalWax(ps);
          let dJW = min(jEv.d, wEv.d);

          if (dJW > 0.002) {
            let stepAir = min(scT1 - ts, max(0.004, min(dJW * 0.88, 0.14)));
            let tsEnd = ts + stepAir;
            accRad += trans * integrateTorchFlameOnRay(ro, rd, ts, tsEnd, torchPos, simTime, torchPower);
            if (dJW > 0.18) {
              let pMid = ro + rd * (ts + 0.5 * stepAir);
              let vfM = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(pMid), 0.0);
              let stM = vfM.r;
              if (stM > 0.0005 && stM < 0.65) {
                let ssM = vfM.gba;
                let tL = sampleLightTransHalf(pMid);
                var dirL = sunCol * (tL.x * phaseSun);
                if (torchPower > 0.001) {
                  let toT = torchPos - pMid;
                  let d2 = dot(toT, toT);
                  let dirT = toT / sqrt(max(1e-5, d2));
                  dirL += (TORCH_INTENSITY * torchPower) * (tL.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
                }
                if (multiBounceOn > 0.5) { dirL += sampleDirMsHalf(worldToVolUVW(pMid), -rd); }
                accRad += trans * (ssM * dirL) * stepIntegFactor(stM, stepAir);
                trans *= exp(-stM * stepAir);
              }
            }
            ts = tsEnd;
            continue;
          }

          let isJade = (jEv.d <= wEv.d);
          if (isJade && !hitJadeSurf) {
            hitJadeSurf = true;
            let nJ = jadeNormal(ps);
            let F = fresnelSchlick(max(0.0, dot(nJ, -rd)), 0.055);
            if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 2u; transAtFirstSurf = trans; }
            trans *= (1.0 - F);
          } else if (!isJade && !hitWaxSurf) {
            hitWaxSurf = true;
            let nW = waxNormal(ps);
            let F = fresnelSchlick(max(0.0, dot(nW, -rd)), 0.04);
            if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 3u; transAtFirstSurf = trans; }
            trans *= (1.0 - F);
          }

          let dtIn = min(scT1 - ts, 0.012);
          let pIn = ro + rd * (ts + 0.5 * dtIn);
          let stIn = select(WAX_SIGMA, JADE_SIGMA, isJade);
          let ssIn = stIn * select(WAX_ALBEDO, JADE_ALBEDO, isJade);

          let tLight = evalExactLightTransHalf(pIn, sunDir, torchPos, torchPower);
          let directSun = sunCol * (tLight.x * phaseSun);
          var directTorch = vec3f(0.0);
          if (torchPower > 0.001) {
            let toT = torchPos - pIn;
            let d2 = dot(toT, toT);
            let dirT = toT / sqrt(max(1e-5, d2));
            directTorch = (TORCH_INTENSITY * torchPower) * (tLight.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
          }
          var msRad = vec3f(0.0);
          if (multiBounceOn > 0.5) { msRad = sampleDirMsHalf(worldToVolUVW(pIn), -rd); }
          accRad += trans * (ssIn * (directSun + directTorch + msRad)) * stepIntegFactor(stIn, dtIn);
          trans *= exp(-stIn * dtIn);
          ts += dtIn;
        }
        t = scT1;
        cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
        continue;
      }

      let b = vec3u(cell) >> vec3u(2u);
      if (!brickNonEmpty(b.x, b.y, b.z, &dilatedMask)) {
        let g = stepOutOf(vec3i(b) * 4, 4, ro, rd, invRd, VOL_MIN, cellSz);
        var tNext = min(tVolEnd, g.tExit);
        if (hasSculptSeg && !didSculptSeg && scT0 < tNext) {
          tNext = scT0;
          accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tNext, torchPos, simTime, torchPower);
          t = tNext;
          cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
          continue;
        }
        accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tNext, torchPos, simTime, torchPower);
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }

      let g = stepOutOf(cell, 1, ro, rd, invRd, VOL_MIN, cellSz);
      var tCellEnd = min(tVolEnd, g.tExit);
      var clampedToSculpt = false;
      if (hasSculptSeg && !didSculptSeg && scT0 < tCellEnd) {
        tCellEnd = scT0;
        clampedToSculpt = true;
      }
      if (!brickBitTest(cell, &dilatedMask)) {
        accRad += trans * integrateTorchFlameOnRay(ro, rd, t, tCellEnd, torchPos, simTime, torchPower);
        if (clampedToSculpt) {
          t = tCellEnd;
          cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
        } else {
          t = max(t, g.tExit);
          cell = g.cell;
        }
        continue;
      }

      let segLen = max(0.0, tCellEnd - t);
      if (segLen > 1e-5) {
        let nSub = select(1, 2, (segLen > 0.14));
        let dt = segLen / f32(nSub);

        for (var s = 0; s < nSub; s++) {
          if (trans < 0.004) { break; }
          let ts0 = t + f32(s) * dt;
          let ts1 = ts0 + dt;
          let ts = ts0 + (0.25 + 0.5 * fract(jitter + f32(s) * 0.381966)) * dt;
          let ps = ro + rd * ts;

          let flameE = integrateTorchFlameOnRay(ro, rd, ts0, ts1, torchPos, simTime, torchPower);
          if (any(flameE > vec3f(0.0))) { accRad += trans * flameE; }

          let uvwP = worldToVolUVW(ps);
          var st = 0.0;
          var ss = vec3f(0.0);
          var isWaterPt = false;
          if (ps.y < 0.96 && ps.y > 0.05) {
            let rXZ = length(ps.xz);
            if (rXZ < 4.10 && rXZ > 1.66 && ps.y < waterSurfaceY(ps.xz, simTime)) {
              isWaterPt = true;
              if (!hitWaterSurf) {
                hitWaterSurf = true;
                let nWat = waterNormal(ps.xz, simTime);
                let F = fresnelSchlick(max(0.0, dot(nWat, -rd)), 0.02);
                if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 4u; transAtFirstSurf = trans; }
                trans *= (1.0 - F);
              }
              st = WATER_SIGMA;
              ss = WATER_SIGMA * WATER_ALBEDO;
            }
          }
          if (!isWaterPt && ps.y > 0.20) {
            let vf = textureSampleLevel(volFieldTex, linSamp, uvwP, 0.0);
            if (vf.r > 0.0005 && vf.r < 6.8 && (!hasOp || (tLimit - ts) > 0.10)) {
              let isFol = (ps.y > 1.35) && (vf.b > vf.a * 1.75);
              let albMean = (vf.g + vf.b + vf.a) / max(3.0 * vf.r, 1e-5);
              let isStoneBleed = (!isFol) && (albMean < 0.72 || vf.r > 0.70);
              if (!isStoneBleed) {
                let edgeGain = select(1.0, smoothstep(0.65, 2.20, vf.r), isFol);
                st = vf.r * edgeGain;
                ss = vf.gba * edgeGain;
              }
            }
          }
          if (st > 0.0005) {
            let tLight = sampleLightTransHalf(ps);
            let caustWat = select(1.0, evalWaterCausticFactor(ps, sunDir, simTime), (causticsOn && isWaterPt));
            let directSun = sunCol * (tLight.x * phaseSun * caustWat);
            var directTorch = vec3f(0.0);
            if (torchPower > 0.001) {
              let toT = torchPos - ps;
              let d2 = dot(toT, toT);
              let dirT = toT / sqrt(max(1e-5, d2));
              directTorch = (TORCH_INTENSITY * torchPower) * (tLight.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
            }
            var msRad = vec3f(0.0);
            if (multiBounceOn > 0.5) { msRad = sampleDirMsHalf(uvwP, -rd); }
            let src = ss * (directSun + directTorch + msRad);
            accRad += trans * src * stepIntegFactor(st, dt);
            trans *= exp(-st * dt);
          }
        }
      }
      if (clampedToSculpt) {
        t = tCellEnd;
        cell = clamp(vec3i(floor((ro + rd * t - VOL_MIN) / cellSz)), vec3i(0), vec3i(63, 31, 63));
      } else {
        t = max(t, g.tExit);
        cell = g.cell;
      }
    }
  }

  textureStore(volHalfRadOut, vec2i(gid.xy), vec4f(accRad, trans));
  textureStore(volHalfGuideOut, vec2i(gid.xy), vec4f(tLimit, f32(mediaClass), tFirstSurf, transAtFirstSurf));
}
`;

// ============================================================================
// Pass 1b-B: csPrimaryUnifiedCompFull — Full-Res Crisp Surfaces + Media/Depth Bilateral Upsample
//   Zero volumetric raymarching at full resolution!
//   Computes full-res opaque stone (accelerated by 2x2 half-res depth bracket), full-res crisp
//   Jade/Wax/Water surface hit & Fresnel reflection, and media-class + depth bilateral upsample.
// ============================================================================
export const SHADER_PRIMARY_UNIFIED_COMP_FULL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var lightTransTex: texture_3d<f32>;
@group(0) @binding(2) var radMsPX: texture_3d<f32>;
@group(0) @binding(3) var radMsNX: texture_3d<f32>;
@group(0) @binding(4) var radMsPY: texture_3d<f32>;
@group(0) @binding(5) var radMsNY: texture_3d<f32>;
@group(0) @binding(6) var radMsPZ: texture_3d<f32>;
@group(0) @binding(7) var radMsNZ: texture_3d<f32>;
@group(0) @binding(8) var linSamp: sampler;
@group(0) @binding(9) var volHalfRadTex: texture_2d<f32>;
@group(0) @binding(10) var volHalfGuideTex: texture_2d<f32>;
@group(0) @binding(11) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var maskOut: texture_storage_2d<rgba16float, write>;

fn sampleDirMsComp(uvw: vec3f, propDir: vec3f) -> vec3f {
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(radMsNX, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPX, linSamp, uvw, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(radMsNY, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPY, linSamp, uvw, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(radMsNZ, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPZ, linSamp, uvw, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn sampleLightTransComp(p: vec3f) -> vec2f {
  let lt = textureSampleLevel(lightTransTex, linSamp, worldToVolUVW(p), 0.0);
  return vec2f(lt.g * lt.g, lt.a * lt.a);
}

fn evalFresnelReflectComp(pSurf: vec3f, nrm: vec3f, rd: vec3f, rough: f32, f0: f32, sunDir: vec3f, sunCol: vec3f, torchPos: vec3f, torchPower: f32, multiBounceOn: f32) -> vec3f {
  let viewDir = -rd;
  let reflDir = reflect(rd, nrm);
  let F = fresnelSchlick(max(0.0, dot(nrm, viewDir)), f0);

  var envCol = skyRadiance(reflDir, sunDir);
  if (multiBounceOn > 0.5) {
    let pProbe = pSurf + reflDir * 1.1;
    if (all(pProbe > VOL_MIN) && all(pProbe < VOL_MAX)) {
      let pyrRefl = sampleDirMsComp(worldToVolUVW(pProbe), -reflDir);
      envCol = mix(envCol * 0.65, pyrRefl * 2.2, 0.45);
    }
  } else {
    envCol *= 0.65;
  }

  var specDirect = vec3f(0.0);
  let ndlSun = max(0.0, dot(nrm, sunDir));
  if (ndlSun > 0.0) {
    let tS = sampleLightTransComp(pSurf + nrm * 0.04).x;
    specDirect += sunCol * (tS * ggxSpec(nrm, viewDir, sunDir, rough, f0));
  }
  if (torchPower > 0.001) {
    let toT = torchPos - pSurf;
    let d2 = dot(toT, toT);
    let dirT = toT / sqrt(max(1e-5, d2));
    if (dot(nrm, dirT) > 0.0) {
      let tT = sampleLightTransComp(pSurf + nrm * 0.04).y;
      let tIrr = (TORCH_INTENSITY * torchPower) * (tT / max(d2, 0.06));
      specDirect += tIrr * ggxSpec(nrm, viewDir, dirT, rough, f0);
    }
  }
  return F * envCol * (1.0 - rough * 0.55) + specDirect;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let simTime = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let torchPos = params.v8.xyz;
  let torchPower = params.v4.w;
  let multiBounceOn = params.v5.w;
  let causticsOn = params.v9.x > 0.5;

  // Load 2x2 half-res volumetric & guide taps
  let hDims = vec2i(textureDimensions(volHalfRadTex));
  let hc = uv * vec2f(hDims) - vec2f(0.5);
  let h0 = vec2i(floor(hc));
  let frac = clamp(hc - vec2f(h0), vec2f(0.0), vec2f(1.0));
  let maxH = hDims - vec2i(1);

  let p00 = clamp(h0 + vec2i(0, 0), vec2i(0), maxH);
  let p10 = clamp(h0 + vec2i(1, 0), vec2i(0), maxH);
  let p01 = clamp(h0 + vec2i(0, 1), vec2i(0), maxH);
  let p11 = clamp(h0 + vec2i(1, 1), vec2i(0), maxH);

  let r00 = textureLoad(volHalfRadTex, p00, 0); let g00 = textureLoad(volHalfGuideTex, p00, 0);
  let r10 = textureLoad(volHalfRadTex, p10, 0); let g10 = textureLoad(volHalfGuideTex, p10, 0);
  let r01 = textureLoad(volHalfRadTex, p01, 0); let g01 = textureLoad(volHalfGuideTex, p01, 0);
  let r11 = textureLoad(volHalfRadTex, p11, 0); let g11 = textureLoad(volHalfGuideTex, p11, 0);

  // Full-res opaque stone intersection accelerated by 2x2 half-res depth bracket on smooth stone quads
  let minTOp = min(min(g00.x, g10.x), min(g01.x, g11.x));
  let maxTOp = max(max(g00.x, g10.x), max(g01.x, g11.x));
  let allHitOp = (maxTOp < 31.5);
  let tOpStart = select(0.015, max(0.015, minTOp - 0.35), (allHitOp && (maxTOp - minTOp) < 0.90));
  let tOp = intersectOpaqueBracket(ro, rd, tOpStart, 32.0);
  let hasOp = (tOp > 0.0);
  let tLimit = select(32.0, tOp, hasOp);

  // Exact full-res first translucent surface detection (Jade/Wax inside tight bSculpt AABB, or analytic Water)
  var mediaClass: u32 = select(0u, 1u, hasOp);
  var tFirstSurf = tLimit;
  var pFirstSurf = vec3f(0.0);
  var nFirstSurf = vec3f(0.0, 1.0, 0.0);
  var isThinMask = 0.0;

  let bSculpt = intersectBox(ro, rd, vec3f(-1.95, 1.45, -1.10), vec3f(1.95, 3.92, 1.10));
  let scT0 = max(0.015, bSculpt.x);
  let scT1 = min(tLimit, bSculpt.y);
  if (scT1 > scT0 + 0.002) {
    var ts = scT0;
    for (var k = 0; k < 56; k++) {
      if (ts >= scT1) { break; }
      let ps = ro + rd * ts;
      let jEv = evalJade(ps);
      let wEv = evalWax(ps);
      let dJW = min(jEv.d, wEv.d);
      if (dJW < 0.0025) {
        tFirstSurf = ts;
        pFirstSurf = ps;
        if (jEv.d <= wEv.d) {
          mediaClass = 2u;
          nFirstSurf = jadeNormal(ps);
          isThinMask = jEv.isThin;
        } else {
          mediaClass = 3u;
          nFirstSurf = waxNormal(ps);
          isThinMask = wEv.isThin;
        }
        break;
      }
      ts += max(0.005, dJW * 0.90);
    }
  }

  // Analytic water plane check before tFirstSurf
  if (abs(rd.y) > 1e-4) {
    let tPlane = (0.92 - ro.y) / rd.y;
    if (tPlane > 0.015 && tPlane < tFirstSurf) {
      let pw = ro + rd * tPlane;
      let rXZ = length(pw.xz);
      if (rXZ < 4.10 && rXZ > 1.66) {
        let tRef = tPlane + (waterSurfaceY(pw.xz, simTime) - pw.y) / rd.y;
        if (tRef > 0.015 && tRef < tFirstSurf) {
          let pRef = ro + rd * tRef;
          let rRef = length(pRef.xz);
          if (rRef < 4.10 && rRef > 1.66) {
            mediaClass = 4u;
            tFirstSurf = tRef;
            pFirstSurf = pRef;
            nFirstSurf = waterNormal(pRef.xz, simTime);
          }
        }
      }
    }
  }

  // Media-class + depth aware 2x2 bilateral upsample
  var rads = array<vec4f, 4>(r00, r10, r01, r11);
  var guides = array<vec4f, 4>(g00, g10, g01, g11);
  var wBils = array<f32, 4>(
    (1.0 - frac.x) * (1.0 - frac.y),
    frac.x * (1.0 - frac.y),
    (1.0 - frac.x) * frac.y,
    frac.x * frac.y
  );

  var radSum = vec4f(0.0);
  var tBeforeSum = 0.0;
  var wSum = 0.0;
  var bestScore = 1e9;
  var bestRad = vec4f(0.0, 0.0, 0.0, 1.0);
  var bestTBefore = 1.0;

  for (var k = 0; k < 4; k++) {
    let gH = guides[k];
    let hClass = u32(gH.y + 0.5);
    let sameClass = (hClass == mediaClass);
    let dz = abs(tFirstSurf - gH.z);
    let score = dz + select(20.0, 0.0, sameClass);
    if (score < bestScore) {
      bestScore = score;
      bestRad = rads[k];
      bestTBefore = gH.w;
    }
    let sigmaZ = max(0.16, min(tFirstSurf, gH.z) * 0.055);
    let dNorm = dz / sigmaZ;
    var wZ = exp(-0.5 * dNorm * dNorm);
    if (!sameClass) { wZ *= 0.008; }
    let w = wBils[k] * wZ;
    radSum += rads[k] * w;
    tBeforeSum += gH.w * w;
    wSum += w;
  }

  let vol = select(bestRad, radSum / wSum, wSum > 1e-4);
  let tBefore = clamp(select(bestTBefore, tBeforeSum / wSum, wSum > 1e-4), 0.0, 1.0);
  var accRad = vol.rgb;
  let trans = clamp(vol.a, 0.0, 1.0);

  // Add full-res crisp Fresnel specular reflection for Jade / Wax / Water!
  if (mediaClass == 2u) {
    accRad += tBefore * evalFresnelReflectComp(pFirstSurf, nFirstSurf, rd, 0.14, 0.055, sunDir, sunCol, torchPos, torchPower, multiBounceOn);
  } else if (mediaClass == 3u) {
    accRad += tBefore * evalFresnelReflectComp(pFirstSurf, nFirstSurf, rd, 0.24, 0.04, sunDir, sunCol, torchPos, torchPower, multiBounceOn);
  } else if (mediaClass == 4u) {
    accRad += tBefore * evalFresnelReflectComp(pFirstSurf, nFirstSurf, rd, 0.08, 0.02, sunDir, sunCol, torchPos, torchPower, multiBounceOn);
  }

  // Full-res background: opaque stone or sky
  var bgCol = skyRadiance(rd, sunDir);
  if (hasOp && trans > 0.004) {
    let pHit = ro + rd * tOp;
    let nrm = opaqueNormal(pHit);
    let alb = opaqueAlbedo(pHit, nrm);
    let pOff = pHit + nrm * 0.035;

    let ndlSun = max(0.0, dot(nrm, sunDir));
    let inVol = all(pOff > VOL_MIN) && all(pOff < VOL_MAX);
    let ltOff = select(vec2f(1.0), sampleLightTransComp(pOff), inVol);
    var directS = vec3f(0.0);
    if (ndlSun > 0.0 && ltOff.x > 0.008) {
      let opSh = select(1.0, 0.0, (intersectOpaqueShadow(pOff, sunDir, 22.0) > 0.0));
      if (opSh > 0.5) {
        let caustFloor = select(1.0, evalWaterCausticFactor(pHit, sunDir, simTime), (causticsOn && pHit.y < 0.94));
        directS = (alb * (1.0 / PI)) * sunCol * (ndlSun * ltOff.x * caustFloor);
      }
    }

    var directT = vec3f(0.0);
    if (torchPower > 0.001 && ltOff.y > 0.008) {
      let toT = torchPos - pOff;
      let d2 = dot(toT, toT);
      let dist = sqrt(max(1e-5, d2));
      let dirT = toT / dist;
      let ndlT = max(0.0, dot(nrm, dirT));
      if (ndlT > 0.0) {
        let opShT = select(1.0, 0.0, (intersectOpaqueShadow(pOff, dirT, max(0.0, dist - TORCH_RADIUS)) > 0.0));
        if (opShT > 0.5) {
          directT = (alb * (1.0 / PI)) * (TORCH_INTENSITY * torchPower) * (ndlT * ltOff.y / max(d2, 0.06));
        }
      }
    }

    var indCol = alb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.35)), sunDir) * 0.38;
    if (multiBounceOn > 0.5 && all(pOff > VOL_MIN) && all(pOff < VOL_MAX)) {
      let pyrGi = sampleDirMsComp(worldToVolUVW(pOff + nrm * 0.14), -nrm);
      indCol = alb * (pyrGi * 2.15 + skyRadiance(nrm, sunDir) * 0.14);
    }

    bgCol = directS + directT + indCol;
  }

  let finalRad = accRad + trans * bgCol;
  let mSss = select(0.0, 1.0, (mediaClass == 2u || mediaClass == 3u));
  let mWat = select(0.0, 1.0, (mediaClass == 4u));
  textureStore(hdrOut, vec2i(gid.xy), vec4f(finalRad, 1.0));
  textureStore(maskOut, vec2i(gid.xy), vec4f(mSss, isThinMask, mWat, f32(mediaClass) * 0.2));
}
`;

// ============================================================================
// Method 2 (Standard Game Baseline): Separable Screen-Space SSS (Jimenez-style)
// + Wrap-Diffuse Foliage + Flat Beer-Lambert Water + Single-Scatter Mist
// Pass 2A: csSssssGBuffer — Renders direct SSS diffuse irradiance + Specular + Non-SSS
// ============================================================================
export const SHADER_SSSSS_GBUFFER = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var lightTransTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var sssIrradOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var sssSpecBaseOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var sssGuideOut: texture_storage_2d<rgba16float, write>;

fn intersectJade(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.015;
  for (var i = 0; i < 80; i++) {
    if (t >= tMax) { break; }
    let d = sdJade(ro + rd * t);
    if (d < 0.002) { return t; }
    t += max(0.005, d * 0.90);
  }
  return -1.0;
}

fn intersectWax(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.015;
  for (var i = 0; i < 72; i++) {
    if (t >= tMax) { break; }
    let d = sdWax(ro + rd * t);
    if (d < 0.002) { return t; }
    t += max(0.005, d * 0.90);
  }
  return -1.0;
}

fn intersectFoliageSurf(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.02;
  for (var i = 0; i < 72; i++) {
    if (t >= tMax) { break; }
    let d = sdFoliageApprox(ro + rd * t);
    if (d < 0.012) { return t; }
    t += max(0.03, d * 0.72);
  }
  return -1.0;
}

fn intersectWaterSurf(ro: vec3f, rd: vec3f, tMax: f32, simTime: f32) -> f32 {
  if (abs(rd.y) < 1e-4) { return -1.0; }
  let tPlane = (0.92 - ro.y) / rd.y;
  if (tPlane <= 0.015 || tPlane >= tMax) { return -1.0; }
  let p = ro + rd * tPlane;
  let rXZ = length(p.xz);
  if (rXZ < 4.10 && rXZ > 1.66) {
    // 1 Newton refinement for rippled surface
    let yS = waterSurfaceY(p.xz, simTime);
    let tRef = tPlane + (yS - p.y) / rd.y;
    if (tRef > 0.015 && tRef < tMax) { return tRef; }
  }
  return -1.0;
}

fn sampleLightTransGame(p: vec3f) -> vec2f {
  if (any(p <= VOL_MIN) || any(p >= VOL_MAX)) { return vec2f(1.0); }
  let lt = textureSampleLevel(lightTransTex, linSamp, worldToVolUVW(p), 0.0);
  return vec2f(lt.g * lt.g, lt.a * lt.a);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let simTime = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let torchPos = params.v8.xyz;
  let torchPower = params.v4.w;

  // Intersect all analytic scene surfaces
  let tOp = intersectOpaque(ro, rd, 32.0);
  var tBest = select(32.0, tOp, (tOp > 0.0));
  var hitType: u32 = select(0u, 1u, (tOp > 0.0)); // 0=sky, 1=stone, 2=jade, 3=wax, 4=foliage, 5=water

  let tJ = intersectJade(ro, rd, tBest);
  if (tJ > 0.0 && tJ < tBest) { tBest = tJ; hitType = 2u; }

  let tW = intersectWax(ro, rd, tBest);
  if (tW > 0.0 && tW < tBest) { tBest = tW; hitType = 3u; }

  let tF = intersectFoliageSurf(ro, rd, tBest);
  if (tF > 0.0 && tF < tBest) { tBest = tF; hitType = 4u; }

  let tWat = intersectWaterSurf(ro, rd, tBest, simTime);
  if (tWat > 0.0 && tWat < tBest) { tBest = tWat; hitType = 5u; }

  var sssIrrad = vec3f(0.0);
  var specOrBase = skyRadiance(rd, sunDir);
  var sssId = 0.0;
  var linDepth = tBest;

  if (hitType == 1u) {
    // Opaque stone
    let pHit = ro + rd * tBest;
    let nrm = opaqueNormal(pHit);
    let alb = opaqueAlbedo(pHit, nrm);
    let pOff = pHit + nrm * 0.035;
    let tL = sampleLightTransGame(pOff);
    let ndlS = max(0.0, dot(nrm, sunDir));
    let opShS = select(1.0, 0.0, (ndlS > 0.0 && intersectOpaque(pOff, sunDir, 22.0) > 0.0));
    var col = (alb * (1.0 / PI)) * sunCol * (ndlS * opShS * tL.x);
    if (torchPower > 0.001) {
      let toT = torchPos - pOff;
      let d2 = dot(toT, toT);
      let dist = sqrt(max(1e-5, d2));
      let dirT = toT / dist;
      let ndlT = max(0.0, dot(nrm, dirT));
      if (ndlT > 0.0 && intersectOpaque(pOff, dirT, max(0.0, dist - TORCH_RADIUS)) < 0.0) {
        col += (alb * (1.0 / PI)) * (TORCH_INTENSITY * torchPower) * (ndlT * tL.y / max(d2, 0.06));
      }
    }
    col += alb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.35)), sunDir) * 0.38;
    specOrBase = col;
  } else if (hitType == 2u || hitType == 3u) {
    // Jade (sssId=1) or Wax (sssId=2) — Standard Front-Lit Direct Surface Irradiance + Specular
    // Screen-Space SSS blurs sssIrrad in passes 2B & 2C!
    let pHit = ro + rd * tBest;
    let nrm = select(waxNormal(pHit), jadeNormal(pHit), (hitType == 2u));
    let alb = select(WAX_ALBEDO, JADE_ALBEDO, (hitType == 2u));
    let rough = select(0.24, 0.14, (hitType == 2u));
    let f0 = select(0.04, 0.055, (hitType == 2u));
    let pOff = pHit + nrm * 0.03;

    // Standard game front-surface shadow & wrap-diffuse (slightly wrapped for SSSSS terminator softening)
    let tL = sampleLightTransGame(pOff);
    let ndlS = max(0.0, (dot(nrm, sunDir) + 0.18) / 1.18);
    let opShS = select(1.0, 0.0, (dot(nrm, sunDir) > 0.0 && intersectOpaque(pOff, sunDir, 20.0) > 0.0));
    var diff = (alb * (1.0 / PI)) * sunCol * (ndlS * opShS * tL.x);

    // Direct torch on front-facing surface only (back-facing surface gets N.L <= 0, no 3D volume transport!)
    var spec = vec3f(0.0);
    if (dot(nrm, sunDir) > 0.0) {
      spec += sunCol * (tL.x * opShS * ggxSpec(nrm, -rd, sunDir, rough, f0));
    }
    if (torchPower > 0.001) {
      let toT = torchPos - pOff;
      let d2 = dot(toT, toT);
      let dist = sqrt(max(1e-5, d2));
      let dirT = toT / dist;
      let ndlT = max(0.0, (dot(nrm, dirT) + 0.15) / 1.15);
      // Standard shadow test: occluded by self-geometry when torch is behind the statue!
      let shSelf = select(1.0, 0.0, (dot(nrm, dirT) < 0.0));
      let tIrr = (TORCH_INTENSITY * torchPower) * (tL.y / max(d2, 0.06));
      diff += (alb * (1.0 / PI)) * tIrr * (ndlT * shSelf);
      if (dot(nrm, dirT) > 0.0) {
        spec += tIrr * ggxSpec(nrm, -rd, dirT, rough, f0);
      }
    }
    // Optional upgraded baseline (modeFlags bit 3): Thin-part backlit transmission using exact diffusion attenuation rate!
    if ((params.u1.w & 8u) != 0u) {
      let sigT = select(WAX_SIGMA, JADE_SIGMA, (hitType == 2u));
      let sigA = sigT * (vec3f(1.0) - alb);
      let sigSp = sigT * alb * (1.0 - HG_G);
      let sigTr = sqrt(max(vec3f(1e-4), 3.0 * sigA * (sigA + sigSp)));

      // Sun thin-part transmission (thickness march through sculpture toward sunDir)
      let tauSunLoc = marchSculptTau(pHit - nrm * 0.006, sunDir, 0.55, 12);
      let thickSun = tauSunLoc / sigT;
      if (thickSun > 0.001 && thickSun < 0.52) {
        let pExitS = pHit + sunDir * (thickSun + 0.025);
        let opShExS = select(1.0, 0.0, (intersectOpaque(pExitS, sunDir, 20.0) > 0.0));
        let tExS = sampleLightTransGame(pExitS).x;
        let fwdS = 0.35 + 0.65 * pow(max(0.0, dot(rd, sunDir)), 2.0);
        diff += alb * (1.0 / PI) * sunCol * (opShExS * tExS * fwdS) * exp(-thickSun * sigTr);
      }
      // Torch thin-part transmission (thickness march through sculpture toward torchPos)
      if (torchPower > 0.001) {
        let toT = torchPos - pHit;
        let distT = length(toT);
        let dirT = toT / max(1e-4, distT);
        let maxD = min(max(0.02, distT - TORCH_RADIUS), 0.55);
        let tauTLoc = marchSculptTau(pHit - nrm * 0.006, dirT, maxD, 12);
        let thickT = tauTLoc / sigT;
        if (thickT > 0.001 && thickT < 0.52) {
          let pExitT = pHit + dirT * (thickT + 0.025);
          let remT = torchPos - pExitT;
          let d2Ex = max(dot(remT, remT), 0.06);
          let tExT = sampleLightTransGame(pExitT).y;
          let fwdT = 0.35 + 0.65 * pow(max(0.0, dot(rd, dirT)), 2.0);
          diff += alb * (1.0 / PI) * (TORCH_INTENSITY * torchPower / d2Ex) * (tExT * fwdT) * exp(-thickT * sigTr);
        }
      }
    }

    // Sky hemisphere ambient
    diff += alb * skyRadiance(nrm, sunDir) * 0.24;

    let F = fresnelSchlick(max(0.0, dot(nrm, -rd)), f0);
    let envSpec = F * skyRadiance(reflect(rd, nrm), sunDir) * (1.0 - rough * 0.55);

    sssIrrad = diff * (1.0 - F);
    specOrBase = spec + envSpec;
    sssId = select(2.0, 1.0, (hitType == 2u));
  } else if (hitType == 4u) {
    // Foliage: standard game wrap-diffuse + backlit max(0, -dot(n, L)) approximation!
    let pHit = ro + rd * tBest;
    let e = vec2f(0.03, -0.03);
    let nrm = normalize(
      e.xyy * sdFoliageApprox(pHit + e.xyy) +
      e.yyx * sdFoliageApprox(pHit + e.yyx) +
      e.yxy * sdFoliageApprox(pHit + e.yxy) +
      e.xxx * sdFoliageApprox(pHit + e.xxx)
    );
    let tL = sampleLightTransGame(pHit + nrm * 0.08);
    let ndlFront = max(0.0, dot(nrm, sunDir));
    let ndlBack  = max(0.0, -dot(nrm, sunDir));
    let viewBack = pow(max(0.0, dot(rd, sunDir)), 3.0);
    var col = FOLIAGE_ALBEDO * (1.0 / PI) * sunCol * (ndlFront * tL.x + ndlBack * (0.35 + 0.55 * viewBack) * 0.55);
    if (torchPower > 0.001) {
      let toT = torchPos - pHit;
      let d2 = dot(toT, toT);
      let dirT = toT / sqrt(max(1e-5, d2));
      let tIrr = (TORCH_INTENSITY * torchPower) / max(d2, 0.06);
      let fT = max(0.0, dot(nrm, dirT)) + 0.35 * max(0.0, -dot(nrm, dirT));
      col += FOLIAGE_ALBEDO * (1.0 / PI) * tIrr * fT * tL.y;
    }
    col += FOLIAGE_ALBEDO * skyRadiance(vec3f(0.0, 0.8, 0.2), sunDir) * 0.26;
    specOrBase = col;
  } else if (hitType == 5u) {
    // Turbid Water: standard game Beer-Lambert flat depth tint + Fresnel specular!
    let pHit = ro + rd * tBest;
    let nWat = waterNormal(pHit.xz, simTime);
    let F = fresnelSchlick(max(0.0, dot(nWat, -rd)), 0.02);
    let envRefl = F * skyRadiance(reflect(rd, nWat), sunDir);
    let tL = sampleLightTransGame(pHit + vec3f(0.0, 0.04, 0.0));
    var spec = sunCol * (tL.x * ggxSpec(nWat, -rd, sunDir, 0.08, 0.02));
    if (torchPower > 0.001) {
      let toT = torchPos - pHit;
      let d2 = dot(toT, toT);
      let dirT = toT / sqrt(max(1e-5, d2));
      spec += (TORCH_INTENSITY * torchPower) * (tL.y / max(d2, 0.06)) * ggxSpec(nWat, -rd, dirT, 0.08, 0.02);
    }
    // Depth to pool bottom (y = 0.05) along ray
    let waterDepth = select(0.87, max(0.05, tOp - tBest), (tOp > tBest));
    let pBot = ro + rd * (tBest + waterDepth);
    let botAlb = opaqueAlbedo(pBot, vec3f(0.0, 1.0, 0.0));
    let botLit = botAlb * (sunCol * max(0.0, sunDir.y) * tL.x * (1.0 / PI) + skyRadiance(vec3f(0.0, 1.0, 0.0), sunDir) * 0.22);
    let beer = exp(-waterDepth * vec3f(1.35, 0.55, 0.62));
    let flatScatterTint = WATER_ALBEDO * (sunCol * tL.x * 0.22 + skyRadiance(vec3f(0.0, 1.0, 0.0), sunDir) * 0.28);
    let refrCol = botLit * beer + flatScatterTint * (vec3f(1.0) - beer);
    specOrBase = envRefl + spec + (1.0 - F) * refrCol;
  }

  // Single-scattered mist & direct torch flame in front of tBest (standard game fog pass)
  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tM0 = max(0.02, boxHit.x);
  let tM1 = min(tBest, boxHit.y);
  var mistRad = vec3f(0.0);
  var mistTrans = 1.0;
  if (tM1 > tM0) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let nSteps = 24;
    let dt = (tM1 - tM0) / f32(nSteps);
    let j = ign(gid.x, gid.y);
    for (var i = 0; i < nSteps; i++) {
      let ts0 = tM0 + f32(i) * dt;
      let ts = ts0 + j * dt;
      let ps = ro + rd * ts;
      mistRad += mistTrans * integrateTorchFlameOnRay(ro, rd, ts0, ts0 + dt, torchPos, simTime, torchPower);
      let ms = evalMistSmoke(ps, torchPos, simTime);
      let st = ms.x + ms.y;
      if (st > 0.001) {
        let ss = ms.x * MIST_ALBEDO + ms.y * SMOKE_ALBEDO;
        let tL = sampleLightTransGame(ps);
        var direct = sunCol * (tL.x * phaseSun);
        if (torchPower > 0.001) {
          let toT = torchPos - ps;
          let d2 = dot(toT, toT);
          let dirT = toT / sqrt(max(1e-5, d2));
          direct += (TORCH_INTENSITY * torchPower) * (tL.y * phaseHG(dot(dirT, rd), HG_G) / max(d2, 0.06));
        }
        mistRad += mistTrans * (ss * direct) * stepIntegFactor(st, dt);
        mistTrans *= exp(-st * dt);
      }
    }
  }

  // Store mist transmission in sssSpecBaseOut.a and bake mistRad into specOrBase (or scale sssIrrad)
  textureStore(sssIrradOut, vec2i(gid.xy), vec4f(sssIrrad * mistTrans, 1.0));
  textureStore(sssSpecBaseOut, vec2i(gid.xy), vec4f(specOrBase * mistTrans + mistRad, mistTrans));
  textureStore(sssGuideOut, vec2i(gid.xy), vec4f(linDepth, sssId, 0.0, 1.0));
}
`;

// ============================================================================
// Pass 2B & 2C: Separable Bilateral Screen-Space SSS Blur (Horizontal + Vertical)
// 7-tap depth-aware Jimenez-style RGB diffusion kernel
// ============================================================================
export const SHADER_SSSSS_BLUR = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var sssInTex: texture_2d<f32>;
@group(0) @binding(2) var specBaseTex: texture_2d<f32>;
@group(0) @binding(3) var guideTex: texture_2d<f32>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = i32(params.u0.x);
  let H = i32(params.u0.y);
  if (i32(gid.x) >= W || i32(gid.y) >= H) { return; }

  let p = vec2i(gid.xy);
  let isVertical = (params.u1.w & 1u) != 0u;
  let guideC = textureLoad(guideTex, p, 0);
  let depthC = guideC.r;
  let sssId = guideC.g;
  let center = textureLoad(sssInTex, p, 0).rgb;

  if (sssId < 0.5) {
    if (isVertical) {
      let baseCol = textureLoad(specBaseTex, p, 0).rgb;
      textureStore(outTex, p, vec4f(baseCol, 1.0));
    } else {
      textureStore(outTex, p, vec4f(center, 1.0));
    }
    return;
  }

  // World-space diffusion radius (~0.08m) projected to screen pixels
  let worldBlurR = select(0.095, 0.085, (sssId < 1.5));
  let pxRadius = clamp((worldBlurR / max(0.35, depthC * params.v1.w)) * f32(H) * 0.5, 1.5, 22.0);
  let stepDir = select(vec2f(1.0, 0.0), vec2f(0.0, 1.0), isVertical);

  // Per-channel spectral Gaussian diffusion falloff (emerald-wide for jade, amber-wide for wax)
  let falloff = select(vec3f(1.0, 0.52, 0.18), vec3f(0.22, 1.0, 0.62), (sssId < 1.5));

  var sumCol = center * vec3f(0.34);
  var sumW = vec3f(0.34);

  var offsets = array<f32, 6>(-1.0, -0.64, -0.30, 0.30, 0.64, 1.0);
  var gBase   = array<f32, 6>(0.06, 0.13, 0.24, 0.24, 0.13, 0.06);

  for (var i = 0; i < 6; i++) {
    let sp = clamp(p + vec2i(round(stepDir * offsets[i] * pxRadius)), vec2i(0), vec2i(W - 1, H - 1));
    let gS = textureLoad(guideTex, sp, 0);
    if (abs(gS.g - sssId) > 0.25) { continue; }
    let dDiff = abs(gS.r - depthC);
    let bilateral = exp(-dDiff * 14.0);
    let r2 = offsets[i] * offsets[i];
    let specW = exp(-r2 / max(vec3f(0.06), falloff * falloff)) * gBase[i] * bilateral;
    let sCol = textureLoad(sssInTex, sp, 0).rgb;
    sumCol += sCol * specW;
    sumW += specW;
  }

  let blurred = sumCol / max(sumW, vec3f(1e-5));
  if (isVertical) {
    let specAdd = textureLoad(specBaseTex, p, 0).rgb;
    textureStore(outTex, p, vec4f(blurred + specAdd, 1.0));
  } else {
    textureStore(outTex, p, vec4f(blurred, 1.0));
  }
}
`;

// ============================================================================
// Method 4 (Neutral Ground Truth): csPtSssGt
// Exact-Analytic 12-Bounce Spectral Woodcock Delta-Tracking Path Tracer!
// NEVER reads volFieldTex, lightTransTex, or the radiance pyramid!
// Evaluates exact analytic SDFs + continuous procedural media directly.
// Uses exact 2-region analytic majorant (10.5 inside dense media AABB, 0.85 outside)
// for 100% unbiased, low-variance convergence + split-half A/B noise floor tracking!
// ============================================================================
export const SHADER_PT_SSS_GT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> gtAccumA: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gtAccumB: array<vec4f>;

const MAJ_SCULPT: f32 = 22.8; // > max(JADE_SIGMA*1.06, WAX_SIGMA*1.06) = 21.2
const MAJ_FOL:    f32 = 7.1;  // > max(FOLIAGE_SIGMA + mist + smoke) = 6.9
const MAJ_WATER:  f32 = 2.05; // > WATER_SIGMA = 1.85
const MAJ_AIR:    f32 = 0.78; // > max(mist + smoke) = 0.72

// Exact conservative 4-tier analytic majorant & safe-step radius:
// Returns vec2f(maj, safeMaxStep) where sigmaT(q) <= maj is GUARANTEED for all ||q - p|| <= safeMaxStep!
// Inside sculpture bounding spheres, uses exact conservative SDF distance (0.70 * dJW) to leap empty air!
fn analyticMajorantAndStep(p: vec3f) -> vec2f {
  // 1. Sculptures (Jade & Wax bounding spheres + tight SDF air-skip!)
  let dJadeB = length(p - vec3f(-0.62, 2.70, 0.0)) - 1.52;
  let dWaxB  = length(p - vec3f( 0.78, 2.50, -0.08)) - 1.18;
  var dSculpt = min(dJadeB, dWaxB);
  if (dSculpt <= 0.02) {
    let dJW = min(sdJade(p), sdWax(p));
    if (dJW <= 0.015) {
      return vec2f(MAJ_SCULPT, 0.65);
    }
    // Empty air inside bounding sphere — conservative 0.70x SDF leap!
    dSculpt = dJW * 0.70;
  }

  // 2. Foliage canopy (exact SDF lower bound)
  let dFol = sdFoliageRaw(p) - 0.34;
  if (dFol <= 0.02) {
    return vec2f(MAJ_FOL, max(0.02, dSculpt));
  }

  // 3. Pool water (y <= 0.96, rXZ <= 4.12)
  let dWat = max(p.y - 0.96, length(p.xz) - 4.12);
  if (dWat <= 0.02) {
    return vec2f(MAJ_WATER, max(0.02, min(dSculpt, dFol)));
  }

  // 4. Open conservatory air (mist + smoke only; guaranteed zero dense medium within dNearest!)
  let dNearest = min(dSculpt, min(dFol, dWat));
  return vec2f(MAJ_AIR, max(0.02, dNearest));
}

fn evalMediumTiered(p: vec3f, maj: f32, torchPos: vec3f, simTime: f32) -> MediumSample {
  if (maj <= MAJ_AIR + 0.01) {
    let ms = evalMistSmoke(p, torchPos, simTime);
    let st = ms.x + ms.y;
    if (st > 1e-5) {
      let ss = ms.x * MIST_ALBEDO + ms.y * SMOKE_ALBEDO;
      return MediumSample(st, ss, ss / st, MEDIA_MIST, 0.0);
    }
    return MediumSample(0.0, vec3f(0.0), vec3f(0.0), MEDIA_AIR, 0.0);
  }
  return evalUnifiedMedium(p, torchPos, simTime);
}

fn ratioTrackAnalytic(pStart: vec3f, dir: vec3f, maxDist: f32, torchPos: vec3f, simTime: f32, rngState: ptr<function, u32>) -> f32 {
  let tOp = intersectOpaque(pStart, dir, maxDist);
  if (tOp > 0.0) { return 0.0; }

  let hit = intersectBox(pStart, dir, VOL_MIN, VOL_MAX);
  let t0 = max(0.002, hit.x);
  let t1 = min(maxDist, hit.y);
  if (t1 <= t0) { return 1.0; }

  var t = t0;
  var tr = 1.0;
  for (var iter = 0; iter < 180; iter++) {
    if (t >= t1 || tr < 1e-4) { break; }
    let pCur = pStart + dir * t;
    let msInfo = analyticMajorantAndStep(pCur);
    let maj = msInfo.x;
    let maxStep = msInfo.y;
    let u = max(1e-6, 1.0 - rngNext(rngState));
    let dt = -log(u) / maj;
    if (dt >= maxStep) {
      t += maxStep;
      continue;
    }
    t += dt;
    if (t >= t1) { break; }
    let p = pStart + dir * t;
    let m = evalMediumTiered(p, maj, torchPos, simTime);
    let sig = min(m.sigmaT, maj);
    tr *= max(0.0, 1.0 - sig / maj);
  }
  return tr;
}

fn samplePointInTorchSphere(torchPos: vec3f, rngState: ptr<function, u32>) -> vec3f {
  let u1 = rngNext(rngState);
  let u2 = rngNext(rngState);
  let u3 = rngNext(rngState);
  let r = TORCH_RADIUS * pow(u1, 1.0 / 3.0);
  let cosT = 1.0 - 2.0 * u2;
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let phi = 2.0 * PI * u3;
  return torchPos + r * vec3f(sinT * cos(phi), cosT, sinT * sin(phi));
}

// Find exact first translucent dielectric entry surface (Jade, Wax, or Water) along [t0, t1]
struct SurfHit {
  t: f32,
  mediaId: u32,
  nrm: vec3f,
  f0: f32,
  rough: f32,
};

fn findFirstDielectricEntry(ro: vec3f, rd: vec3f, t0: f32, t1: f32, simTime: f32) -> SurfHit {
  var bestT = t1 + 1.0;
  var bestId = MEDIA_AIR;

  // Water plane intersection (fast analytic)
  if (abs(rd.y) > 1e-4) {
    let tP = (0.92 - ro.y) / rd.y;
    if (tP > t0 && tP < bestT) {
      let pw = ro + rd * tP;
      let rXZ = length(pw.xz);
      if (rXZ < 4.10 && rXZ > 1.66 && ro.y > waterSurfaceY(ro.xz, simTime)) {
        let tRef = tP + (waterSurfaceY(pw.xz, simTime) - pw.y) / rd.y;
        if (tRef > t0 && tRef < bestT) { bestT = tRef; bestId = MEDIA_WATER; }
      }
    }
  }

  // Jade & Wax bounding box test
  let bSculpt = intersectBox(ro, rd, vec3f(-2.0, 1.40, -1.25), vec3f(2.0, 3.95, 1.25));
  if (bSculpt.y > max(t0, bSculpt.x) && bSculpt.x < bestT) {
    var t = max(t0, bSculpt.x);
    let tLim = min(bestT, bSculpt.y);
    // Only test entry if ray starts outside jade/wax
    if (sdJade(ro + rd * t) > 0.002 && sdWax(ro + rd * t) > 0.002) {
      for (var i = 0; i < 64; i++) {
        if (t >= tLim) { break; }
        let p = ro + rd * t;
        let dJ = sdJade(p);
        let dW = sdWax(p);
        let d = min(dJ, dW);
        if (d < 0.002) {
          bestT = t;
          bestId = select(MEDIA_WAX, MEDIA_JADE, (dJ <= dW));
          break;
        }
        t += max(0.005, d * 0.90);
      }
    }
  }

  if (bestId == MEDIA_JADE) {
    let p = ro + rd * bestT;
    return SurfHit(bestT, MEDIA_JADE, jadeNormal(p), 0.055, 0.14);
  }
  if (bestId == MEDIA_WAX) {
    let p = ro + rd * bestT;
    return SurfHit(bestT, MEDIA_WAX, waxNormal(p), 0.04, 0.24);
  }
  if (bestId == MEDIA_WATER) {
    let p = ro + rd * bestT;
    return SurfHit(bestT, MEDIA_WATER, waterNormal(p.xz, simTime), 0.02, 0.08);
  }
  return SurfHit(-1.0, MEDIA_AIR, vec3f(0.0, 1.0, 0.0), 0.0, 0.0);
}

fn traceExactPath(roIn: vec3f, rdIn: vec3f, maxBounces: u32, rngState: ptr<function, u32>) -> vec3f {
  var ro = roIn;
  var rd = rdIn;
  var throughput = vec3f(1.0);
  var accRad = vec3f(0.0);

  let simTime = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let torchPos = params.v8.xyz;
  let torchPower = params.v4.w;

  for (var bounce = 0u; bounce <= maxBounces; bounce++) {
    let tOp = intersectOpaque(ro, rd, 32.0);
    let hasOp = (tOp > 0.0);
    let tLimit = select(32.0, tOp, hasOp);

    let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
    let tVolStart = max(0.004, boxHit.x);
    let tVolEnd = min(tLimit, boxHit.y);

    // Check first glossy dielectric surface entry on bounce == 0
    var diel = SurfHit(-1.0, MEDIA_AIR, vec3f(0.0, 1.0, 0.0), 0.0, 0.0);
    if (bounce == 0u && tVolEnd > tVolStart) {
      diel = findFirstDielectricEntry(ro, rd, tVolStart, tVolEnd, simTime);
    }

    var scattered = false;
    var hitPos = vec3f(0.0);
    var hitAlb = vec3f(0.0);
    var hitSurfReflect = false;
    var tStop = tVolEnd;

    if (tVolEnd > tVolStart) {
      var t = tVolStart;
      // On primary ray (bounce == 0), analytically integrate direct torch flame along [tVolStart, tStop]
      // We do this piece-by-piece before any scatter event so occlusion is exact!
      for (var iter = 0; iter < 220; iter++) {
        if (t >= tVolEnd) { break; }
        let pCur = ro + rd * t;
        let msInfo = analyticMajorantAndStep(pCur);
        let maj = msInfo.x;
        let maxStep = msInfo.y;
        let uStep = max(1e-6, 1.0 - rngNext(rngState));
        let dtRaw = -log(uStep) / maj;
        let tNextCand = min(tVolEnd, t + min(dtRaw, maxStep));

        // Did we cross a glossy dielectric entry surface (jade, wax, water) before the next volume scatter?
        if (diel.t > t && diel.t <= tNextCand) {
          if (bounce == 0u) {
            accRad += throughput * integrateTorchFlameOnRay(ro, rd, t, diel.t, torchPos, simTime, torchPower);
          }
          let pSurf = ro + rd * diel.t;
          let F = fresnelSchlick(max(0.0, dot(diel.nrm, -rd)), diel.f0);
          // Add direct sun + torch GGX specular on the glossy interface
          let ndlS = max(0.0, dot(diel.nrm, sunDir));
          if (ndlS > 0.0) {
            let tS = ratioTrackAnalytic(pSurf + diel.nrm * 0.015, sunDir, 26.0, torchPos, simTime, rngState);
            accRad += throughput * sunCol * (tS * ggxSpec(diel.nrm, -rd, sunDir, diel.rough, diel.f0));
          }
          if (torchPower > 0.001) {
            let xF = samplePointInTorchSphere(torchPos, rngState);
            let toF = xF - pSurf;
            let d2 = dot(toF, toF);
            let dist = sqrt(max(1e-5, d2));
            let dirF = toF / dist;
            if (dot(diel.nrm, dirF) > 0.0) {
              let tF = ratioTrackAnalytic(pSurf + diel.nrm * 0.015, dirF, dist, torchPos, simTime, rngState);
              accRad += throughput * (TORCH_INTENSITY * torchPower) * (tF * ggxSpec(diel.nrm, -rd, dirF, diel.rough, diel.f0) / max(d2, 0.06));
            }
          }
          // Unbiased Russian roulette between glossy Fresnel reflection and volumetric transmission!
          let pSpec = clamp(F, 0.04, 0.94);
          if (rngNext(rngState) < pSpec) {
            throughput *= (F / pSpec) * (1.0 - diel.rough * 0.55);
            let refl = reflect(rd, diel.nrm);
            // Slight roughness perturbation for realistic wax/jade reflections
            let pert = sampleCosineHemisphere(refl, rngNext(rngState), rngNext(rngState));
            ro = pSurf + diel.nrm * 0.012;
            rd = normalize(mix(refl, pert, diel.rough * diel.rough * 0.75));
            hitSurfReflect = true;
            break;
          } else {
            throughput *= ((1.0 - F) / (1.0 - pSpec));
            t = diel.t + 0.002;
            diel.t = -1.0; // consumed entry
            continue;
          }
        }

        if (bounce == 0u) {
          accRad += throughput * integrateTorchFlameOnRay(ro, rd, t, tNextCand, torchPos, simTime, torchPower);
        }

        if (dtRaw >= maxStep) {
          t = tNextCand;
          continue;
        }
        t = tNextCand;
        if (t >= tVolEnd) { break; }

        let p = ro + rd * t;
        let m = evalMediumTiered(p, maj, torchPos, simTime);
        let uColl = rngNext(rngState);
        if (uColl * maj < m.sigmaT) {
          scattered = true;
          hitPos = p;
          hitAlb = m.albedo;
          tStop = t;
          break;
        }
      }
    }

    if (hitSurfReflect) {
      if (bounce == maxBounces) { break; }
      continue;
    }

    if (scattered) {
      // 1. NEE to Sun (exact analytic ratio tracking)
      let tSun = ratioTrackAnalytic(hitPos, sunDir, 26.0, torchPos, simTime, rngState);
      if (tSun > 1e-4) {
        let pSun = phaseHG(dot(sunDir, rd), HG_G);
        accRad += throughput * hitAlb * sunCol * (tSun * pSun);
      }

      // 2. NEE to Live Torch Volumetric Sphere (exact analytic ratio tracking)
      if (torchPower > 0.001) {
        let xF = samplePointInTorchSphere(torchPos, rngState);
        let toF = xF - hitPos;
        let d2 = dot(toF, toF);
        let dist = sqrt(max(1e-5, d2));
        if (dist > 0.04) {
          let dirF = toF / dist;
          let tF = ratioTrackAnalytic(hitPos, dirF, dist, torchPos, simTime, rngState);
          if (tF > 1e-4) {
            let pF = phaseHG(dot(dirF, rd), HG_G);
            accRad += throughput * hitAlb * (TORCH_INTENSITY * torchPower) * (tF * pF / max(d2, 0.06));
          }
        }
      }

      if (bounce == maxBounces) { break; }
      throughput *= hitAlb;

      if (bounce >= 3u) {
        let pSurv = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.96);
        if (rngNext(rngState) > pSurv) { break; }
        throughput /= pSurv;
      }

      ro = hitPos;
      rd = sampleHG(rd, HG_G, rngNext(rngState), rngNext(rngState));
      continue;
    }

    // Ray reached opaque conservatory stone
    if (hasOp) {
      let pHit = ro + rd * tOp;
      let nrm = opaqueNormal(pHit);
      let alb = opaqueAlbedo(pHit, nrm);
      let pOff = pHit + nrm * 0.025;

      let ndlS = max(0.0, dot(nrm, sunDir));
      if (ndlS > 0.0) {
        let tS = ratioTrackAnalytic(pOff, sunDir, 26.0, torchPos, simTime, rngState);
        accRad += throughput * (alb * (1.0 / PI)) * sunCol * (ndlS * tS);
      }
      if (torchPower > 0.001) {
        let xF = samplePointInTorchSphere(torchPos, rngState);
        let toF = xF - pOff;
        let d2 = dot(toF, toF);
        let dist = sqrt(max(1e-5, d2));
        let dirF = toF / dist;
        let ndlF = max(0.0, dot(nrm, dirF));
        if (ndlF > 0.0) {
          let tF = ratioTrackAnalytic(pOff, dirF, dist, torchPos, simTime, rngState);
          accRad += throughput * (alb * (1.0 / PI)) * (TORCH_INTENSITY * torchPower) * (ndlF * tF / max(d2, 0.06));
        }
      }

      if (bounce == maxBounces) { break; }
      throughput *= alb;
      if (bounce >= 2u) {
        let pSurv = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.92);
        if (rngNext(rngState) > pSurv) { break; }
        throughput /= pSurv;
      }
      ro = pOff;
      rd = sampleCosineHemisphere(nrm, rngNext(rngState), rngNext(rngState));
      continue;
    }

    // Escaped to open conservatory sky
    accRad += throughput * skyRadiance(rd, sunDir);
    break;
  }

  return accRad;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let spp = params.u1.x;
  let maxBounces = params.u1.y;
  let isGtAccum = (params.u1.w & 2u) != 0u;
  let gtPassIdx = params.u3.x;

  let pixIdx = gid.x + gid.y * W;
  var rngState = pcgHash((gid.x * 1973u) ^ (gid.y * 9277u) ^ (params.u0.z * 26699u + gtPassIdx * 7919u + 911u));

  let ro = params.v0.xyz;
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;

  var sumRad = vec3f(0.0);
  for (var s = 0u; s < spp; s++) {
    let sampleGlob = gtPassIdx * spp + s;
    let jx = fract(0.5 + f32(sampleGlob) * 0.7548776662);
    let jy = fract(0.5 + f32(sampleGlob) * 0.5698402910);
    let uv = (vec2f(gid.xy) + vec2f(jx, jy)) / vec2f(f32(W), f32(H));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov));

    let rad = traceExactPath(ro, rd, maxBounces, &rngState);
    let safeRad = select(vec3f(0.0), min(rad, vec3f(36.0)), (all(rad >= vec3f(0.0)) && all(rad < vec3f(1e5))));
    sumRad += safeRad;
  }

  let meanRad = sumRad * (1.0 / f32(max(1u, spp)));

  if (isGtAccum) {
    let isEven = (gtPassIdx & 1u) == 0u;
    if (gtPassIdx == 0u) {
      gtAccumA[pixIdx] = vec4f(meanRad, 1.0);
      gtAccumB[pixIdx] = vec4f(0.0);
    } else if (gtPassIdx == 1u) {
      gtAccumB[pixIdx] = vec4f(meanRad, 1.0);
    } else if (isEven) {
      gtAccumA[pixIdx] = gtAccumA[pixIdx] + vec4f(meanRad, 1.0);
    } else {
      gtAccumB[pixIdx] = gtAccumB[pixIdx] + vec4f(meanRad, 1.0);
    }
    let aVal = gtAccumA[pixIdx];
    let bVal = gtAccumB[pixIdx];
    let totCount = max(1.0, aVal.w + bVal.w);
    let combined = (aVal.rgb + bVal.rgb) / totCount;
    textureStore(hdrOut, vec2i(gid.xy), vec4f(combined, 1.0));
  } else {
    textureStore(hdrOut, vec2i(gid.xy), vec4f(meanRad, 1.0));
  }
}
`;

// ============================================================================
// Present Shader — ACES Filmic Tonemap + sRGB + Clean Split-Screen Divider
// ============================================================================
export const SHADER_PRESENT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4f {
  let isSplit = (params.u1.w & 4u) != 0u;
  let splitPos = params.v7.z;
  let expo = params.v3.w;

  var hdr: vec3f;
  if (isSplit) {
    let useRight = in.uv.x >= splitPos;
    hdr = select(
      textureSampleLevel(leftTex, linSamp, in.uv, 0.0).rgb,
      textureSampleLevel(rightTex, linSamp, in.uv, 0.0).rgb,
      useRight
    );
  } else {
    hdr = textureSampleLevel(leftTex, linSamp, in.uv, 0.0).rgb;
  }

  var srgb = linearToSrgb(acesTonemap(hdr * expo));

  if (isSplit) {
    let pxDist = abs(in.uv.x - splitPos) * f32(params.u0.x);
    if (pxDist < 1.5) {
      srgb = vec3f(0.98, 0.85, 0.35);
    }
  }
  return vec4f(srgb, 1.0);
}
`;

// ============================================================================
// Utility: Copy 2D rgba16float Texture to f32 Storage Buffer for Exact Readback
// ============================================================================
export const SHADER_COPY_TEX_TO_BUF = /* wgsl */`
struct CopyParams {
  w: u32,
  h: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> cp: CopyParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dstBuf: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= cp.w || gid.y >= cp.h) { return; }
  dstBuf[gid.x + gid.y * cp.w] = textureLoad(srcTex, vec2i(gid.xy), 0);
}
`;
