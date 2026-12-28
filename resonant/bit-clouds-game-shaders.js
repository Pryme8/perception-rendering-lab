// Volumetric Multi-Bounce vs Real-Time Cloud/Fog Baselines
// Compares 6 unhandicapped methods against converged 2048/4096-spp 12-bounce HG Path-Traced GT:
//   1. bit_vol_mip      (Ours: 16.25 KB 2-level 64-bit brick bitmask + 4-level 6-face rgba16float pyramid, 8x 14-cone HG passes)
//   2. beer_powder_std  (Published Wrenninge 2013 / Hillaire 2016 4-octave HG [a=b=c=0.5] + Schneider 2015 Beer-powder [1-exp(-2*tau)])
//   3. beer_powder_hg   (Our multi-octave Beer-powder [tuned]: dual-lobe HG + albedo-weighted octaves + powder ramp + sky ramp + analytic fire)
//   4. froxel_vol_fog   (Camera-frustum 160x90x64 exponential depth froxels [Hillaire 2015] + temporal reprojection + front-to-back integration)
//   5. vol_pt_8_denoise (8-spp Unbiased Multi-Bounce HG Volumetric PT + Temporal EMA + 3-Pass A-Trous Denoiser)
//   6. single_scatter   (Lower-bound 1st-order single-scattering raymarch)

export const VOL_W = 128;
export const VOL_H = 64;
export const VOL_D = 128;

export const MIP0_W = 64;
export const MIP0_H = 32;
export const MIP0_D = 64;

export const BRICK_W = 16; // 16x8x16 = 2,048 bricks * 8 B (vec2u) = 16,384 B = 16 KB exact
export const BRICK_H = 8;
export const BRICK_D = 16;
export const NUM_BRICKS = BRICK_W * BRICK_H * BRICK_D; // 2048

export const COARSE_W = 4; // 4x2x4 = 32 coarse vec2u = 256 B exact
export const COARSE_H = 2;
export const COARSE_D = 4;
export const NUM_COARSE = COARSE_W * COARSE_H * COARSE_D; // 32

// Camera-frustum froxel volumetric grid (Hillaire 2015): 160x90x64 = 921,600 froxels
export const FROX_W = 160;
export const FROX_H = 90;
export const FROX_D = 64;
export const FROX_Z_NEAR = 0.5;
export const FROX_Z_FAR = 110.0;

export const VOL_MIN = [-32.0, 0.0, -32.0];
export const VOL_MAX = [32.0, 32.0, 32.0];
export const HG_G = 0.65;
export const SIGMA_MAJ = 4.2;

// Exact cube-face solid-angle-integrated Henyey-Greenstein phase weights for g = 0.65
export const HG_W_FWD = 0.671710;
export const HG_W_SIDE = 0.075965;
export const HG_W_BACK = 0.024430;

// Original coarse-quadrature Voronoi HG weights for g = 0.65
// (default for paper figure reproducibility; 1.8% to 3.8% off exact 32M-direction Voronoi integral)
export const HG14_WEIGHTS_OLD = {
  cardFwd: 0.445364,
  diagFwd: 0.096635,
  cardSide: 0.024972,
  diagBack: 0.014840,
  cardBack: 0.008848,
};

// Exact 32M-direction Voronoi HG weights for g = 0.65
// (matches 5-dp 0.45355, 0.09388, 0.02596, 0.01448, 0.00918; sum = 1.000000)
export const HG14_WEIGHTS_EXACT32M = {
  cardFwd: 0.453553,
  diagFwd: 0.093875,
  cardSide: 0.025960,
  diagBack: 0.014483,
  cardBack: 0.009175,
};

// Exact 6-face averaged HG phase for sun propagation direction dSunProp = -sunDir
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
      const r = Math.sqrt(r2);
      const invR = 1.0 / r;
      const dOmega = (du * du) / (r2 * r);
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
// Shared WGSL Core: 256-Byte Params, Math, HG Phase, Blackbody, Sky, Terrain,
// Analytic Fire Core & Multi-Octave Beer-Powder HG Helpers
// ============================================================================
const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;
const HG_G: f32 = 0.65;
const SIGMA_MAJ: f32 = 4.2;

const VOL_MIN: vec3f = vec3f(-32.0, 0.0, -32.0);
const VOL_MAX: vec3f = vec3f( 32.0, 32.0, 32.0);
const VOL_SIZE: vec3f = vec3f(64.0, 32.0, 64.0);
const VOL_INV_SIZE: vec3f = vec3f(1.0 / 64.0, 1.0 / 32.0, 1.0 / 64.0);

const FROX_W: u32 = 160u;
const FROX_H: u32 = 90u;
const FROX_D: u32 = 64u;
const FROX_Z_NEAR: f32 = 0.5;
const FROX_Z_FAR: f32 = 110.0;
const FROX_LOG_RATIO: f32 = 5.39362755; // log(110.0 / 0.5) = log(220.0)

const HG_W_FWD: f32 = 0.671710;
const HG_W_SIDE: f32 = 0.075965;
const HG_W_BACK: f32 = 0.024430;

// Original coarse-quadrature Voronoi HG weights (default for paper figure reproducibility;
// 1.8% to 3.8% off exact 32M-direction Voronoi integral; g = 0.65):
// Sum = 0.445364 + 4*0.096635 + 4*0.024972 + 4*0.014840 + 0.008848 = 1.000000
const HG14_CARD_FWD:  f32 = 0.445364;
const HG14_DIAG_FWD:  f32 = 0.096635;
const HG14_CARD_SIDE: f32 = 0.024972;
const HG14_DIAG_BACK: f32 = 0.014840;
const HG14_CARD_BACK: f32 = 0.008848;

// Exact 32M-direction Voronoi HG weights (g = 0.65; opt-in via ?coneWeights=exact32m):
// Matches 5-dp 0.45355, 0.09388, 0.02596, 0.01448, 0.00918
// Sum = 0.453553 + 4*0.093875 + 4*0.025960 + 4*0.014483 + 0.009175 = 1.000000
const HG14_EXACT_CARD_FWD:  f32 = 0.453553;
const HG14_EXACT_DIAG_FWD:  f32 = 0.093875;
const HG14_EXACT_CARD_SIDE: f32 = 0.025960;
const HG14_EXACT_DIAG_BACK: f32 = 0.014483;
const HG14_EXACT_CARD_BACK: f32 = 0.009175;

struct Params {
  v0: vec4f,  // camPos.xyz, simTime
  v1: vec4f,  // camFwd.xyz, tanHalfFov
  v2: vec4f,  // camRight.xyz, aspect
  v3: vec4f,  // camUp.xyz, exposure
  v4: vec4f,  // sunDir.xyz, fireOn
  v5: vec4f,  // sunCol.xyz, multiBounceOn
  v6: vec4f,  // sunFaceP0..P3 (+X,-X,+Y,-Y)
  v7: vec4f,  // sunFaceP4, sunFaceP5, splitPos, emaAlpha
  u0: vec4u,  // width, height, frameIdx, passIdx
  u1: vec4u,  // spp, maxBounces, faceGroup, modeFlags (bits 0..3: flags, bits 4..5: regimeId)
  u2: vec4u,  // mipSrcW, mipSrcH, mipSrcD, mipDstLevel
  u3: vec4u,  // gtPassIdx, gtTotalPasses, ptUseEma, viewModeId
  v8: vec4f,  // prevCamPos.xyz, froxTemporalAlpha
  v9: vec4f,  // prevCamFwd.xyz, prevAspect
  v10: vec4f, // prevCamRight.xyz, froxUseTemporal (0/1)
  v11: vec4f, // prevCamUp.xyz, prevTanHalfFov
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

// Industry-standard dual-lobe Henyey-Greenstein (Schneider 2015 / Hillaire 2016):
// Forward silver-lining lobe g_f = 0.65 + back-scatter lobe g_b = -0.25 (normalized integral == 1.0)
fn phaseDualHG(cosTheta: f32, scaleG: f32) -> f32 {
  let pFwd = phaseHG(cosTheta, 0.65 * scaleG);
  let pBack = phaseHG(cosTheta, -0.25 * scaleG);
  return mix(pFwd, pBack, 0.25);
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

fn blackbodyRGB(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.55, 0.045, 0.004);
  let c1 = vec3f(1.15, 0.24,  0.018);
  let c2 = vec3f(1.55, 0.72,  0.11);
  let c3 = vec3f(1.95, 1.58,  0.92);
  if (t < 0.35) { return mix(c0, c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, c3, (t - 0.72) / 0.28);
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

fn skyRadiance(rd: vec3f, sunDir: vec3f) -> vec3f {
  let up = clamp(rd.y, -0.2, 1.0);
  let sunElev = clamp(sunDir.y, 0.05, 1.0);
  let twilight = clamp(1.0 - sunElev * 1.35, 0.0, 1.0);
  let zenithCol = mix(vec3f(0.11, 0.26, 0.62), vec3f(0.055, 0.11, 0.30), twilight);
  let horizonCol = mix(vec3f(0.55, 0.68, 0.88), vec3f(0.92, 0.44, 0.22), twilight);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.4);
  var col = mix(zenithCol, horizonCol, tSky);

  let cosS = max(0.0, dot(rd, sunDir));
  let mieGlow = pow(cosS, 8.0) * mix(0.28, 0.65, twilight) + pow(cosS, 42.0) * 0.42;
  let sunTint = mix(vec3f(1.0, 0.92, 0.80), vec3f(1.0, 0.56, 0.24), twilight);
  col += sunTint * mieGlow * (0.4 + 0.6 * tSky);

  if (rd.y < 0.0) {
    let groundTint = vec3f(0.09, 0.065, 0.055);
    col = mix(horizonCol * 0.42, groundTint, clamp(-rd.y * 4.5, 0.0, 1.0));
  }
  return col;
}

// ============================================================================
// Procedural Volcanic Canyon Terrain (shared identically by all 5 methods + GT)
// ============================================================================
fn hash21(pIn: vec2f) -> f32 {
  var p3 = fract(vec3f(pIn.x, pIn.y, pIn.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn noise2D(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i + vec2f(0.0, 0.0));
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn terrainHeight(xz: vec2f) -> f32 {
  let x = xz.x;
  let z = xz.y;
  let rCaldera = length(xz * vec2f(1.0, 0.92));
  let canyonCurve = sin(z * 0.045) * 4.2;
  let dx = abs(x - canyonCurve);

  let wallRamp = smoothstep(8.5, 29.0, dx);
  let backRidge = smoothstep(16.0, 44.0, z) * 4.2;
  let n1 = noise2D(xz * 0.055) * 3.8 + noise2D(xz * 0.14 + vec2f(7.3, 2.1)) * 1.4;
  let n2 = noise2D(xz * 0.32 + vec2f(13.7, 5.4)) * 0.45;

  let rawWall = wallRamp * (6.2 + n1) + backRidge;
  let terraced = floor(rawWall * 0.50) / 0.50 + smoothstep(0.10, 0.90, fract(rawWall * 0.50)) / 0.50;
  let wallH = mix(rawWall, terraced, 0.28);

  let rimRing = exp(-pow((rCaldera - 8.4) * 0.20, 2.0)) * 1.55;
  let ventBowl = -exp(-pow(rCaldera * 0.20, 2.0)) * 1.55;

  return -1.4 + wallH + rimRing + ventBowl + n2 * (0.4 + 0.6 * wallRamp);
}

fn terrainNormal(xz: vec2f) -> vec3f {
  let e = 0.22;
  let hL = terrainHeight(xz - vec2f(e, 0.0));
  let hR = terrainHeight(xz + vec2f(e, 0.0));
  let hD = terrainHeight(xz - vec2f(0.0, e));
  let hU = terrainHeight(xz + vec2f(0.0, e));
  return normalize(vec3f(hL - hR, 2.0 * e, hD - hU));
}

fn terrainMaterial(p: vec3f, nrm: vec3f, fireOn: f32) -> vec4f {
  let strata = sin(p.y * 2.1 + noise2D(p.xz * 0.16) * 2.4) * 0.5 + 0.5;
  let rockLow = vec3f(0.14, 0.12, 0.11);
  let rockMid = vec3f(0.36, 0.20, 0.13);
  let rockTop = vec3f(0.46, 0.32, 0.22);
  let hFactor = smoothstep(-0.5, 5.5, p.y);
  var alb = mix(rockLow, mix(rockMid, rockTop, strata), hFactor);
  let slope = clamp(1.0 - nrm.y, 0.0, 1.0);
  alb = mix(alb, vec3f(0.24, 0.15, 0.11), slope * 0.55);

  let rVent = length(p.xz);
  var lavaEmit = 0.0;
  if (fireOn > 0.5 && rVent < 7.0) {
    let crack = smoothstep(0.68, 0.90, noise2D(p.xz * 0.72 + vec2f(2.1, 4.7)));
    let radial = smoothstep(7.0, 1.2, rVent);
    lavaEmit = crack * radial * 2.4 + smoothstep(3.2, 0.4, rVent) * 1.4;
    alb = mix(alb, vec3f(0.07, 0.06, 0.06), radial * 0.75);
  }
  return vec4f(alb, lavaEmit);
}

fn intersectTerrain(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  if (ro.y > 20.0 && rd.y >= 0.0) { return -1.0; }
  var t = 0.12;
  if (ro.y > 19.0 && rd.y < -1e-4) {
    t = max(t, (19.0 - ro.y) / rd.y);
  }
  var prevT = t;
  for (var i = 0; i < 110; i++) {
    let p = ro + rd * t;
    let h = terrainHeight(p.xz);
    let diff = p.y - h;
    if (diff <= 0.015) {
      var lo = prevT;
      var hi = t;
      for (var j = 0; j < 6; j++) {
        let mid = 0.5 * (lo + hi);
        let pm = ro + rd * mid;
        if (pm.y - terrainHeight(pm.xz) <= 0.0) { hi = mid; } else { lo = mid; }
      }
      return 0.5 * (lo + hi);
    }
    prevT = t;
    let stepLen = clamp(diff * 0.30, 0.10, 1.45 + t * 0.018);
    t += stepLen;
    if (t > tMax || (p.y > 22.0 && rd.y > 0.0)) { break; }
  }
  return -1.0;
}

fn terrainSunSelfShadow(p: vec3f, sunDir: vec3f) -> f32 {
  var t = 0.25;
  var sh = 1.0;
  for (var i = 0; i < 22; i++) {
    let q = p + sunDir * t;
    if (q.y > 14.5) { break; }
    let dh = q.y - terrainHeight(q.xz);
    if (dh < 0.0) { return 0.0; }
    sh = min(sh, clamp(dh * 3.5 / t, 0.0, 1.0));
    t += clamp(dh * 0.60, 0.28, 3.0);
  }
  return sh;
}

fn worldToVolUVW(p: vec3f) -> vec3f {
  return (p - VOL_MIN) * VOL_INV_SIZE;
}

fn froxSliceToZ(sliceF: f32) -> f32 {
  return FROX_Z_NEAR * exp(FROX_LOG_RATIO * (sliceF / f32(FROX_D)));
}

fn froxZToW(zView: f32) -> f32 {
  return clamp(log(max(FROX_Z_NEAR, zView) / FROX_Z_NEAR) / FROX_LOG_RATIO, 0.0, 1.0);
}

// Dynamic fire-core world position & pulse matching csVolGenerate (for analytic point light)
fn fireCoreCenterAndPulse(simTime: f32) -> vec4f {
  let yCore = 4.4 + 0.55 * sin(simTime * 1.4);
  let ph = yCore / 19.5;
  let sx = 1.6 * ph * ph + sin(yCore * 0.24 - simTime * 1.1) * 0.75 * ph;
  let sz = 1.8 * ph * ph + cos(yCore * 0.21 - simTime * 0.9) * 0.65 * ph;
  let pulse = 0.84 + 0.24 * sin(simTime * 2.3 + yCore * 0.35);
  return vec4f(sx * 0.6, yCore, sz * 0.6, pulse);
}

fn brickBitTest(cell: vec3i, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) {
    return false;
  }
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
  let shift = bitIdx & 31u;
  return ((word >> shift) & 1u) != 0u;
}

// Conservative occupancy test for any power-of-2 pyramid scale (32x16x32, 64x32x64, 128x64x128) against the 64x32x64 bitmask
fn pyrCellActive(gid: vec3u, pyrW: u32, maskBuf: ptr<storage, array<vec2u>, read>) -> bool {
  if (pyrW == 64u) {
    return brickBitTest(vec3i(gid), maskBuf);
  }
  if (pyrW == 128u) {
    return brickBitTest(vec3i(gid >> vec3u(1u)), maskBuf);
  }
  let base = vec3i(gid * 2u);
  for (var oz = 0; oz < 2; oz++) {
    for (var oy = 0; oy < 2; oy++) {
      for (var ox = 0; ox < 2; ox++) {
        if (brickBitTest(base + vec3i(ox, oy, oz), maskBuf)) {
          return true;
        }
      }
    }
  }
  return false;
}

fn brickNonEmpty(bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = bx + by * 16u + bz * 128u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
}

// Grid walk for one ray. Keeps whole-number cell coordinates and always steps the axis whose
// face comes first, so a ray running along a grid plane cannot stall, go backwards or skip a cell.
struct GridStep { tExit: f32, cell: vec3i };

fn stepOutOf(lo: vec3i, size: i32, ro: vec3f, rd: vec3f, invRd: vec3f, bMin: vec3f, cellSz: vec3f) -> GridStep {
  let up = rd >= vec3f(0.0);
  let hi = lo + vec3i(size);
  let face = bMin + vec3f(select(lo, hi, up)) * cellSz;
  let te = (face - ro) * invRd;
  let t = min(te.x, min(te.y, te.z));
  // Where the ray leaves the block, kept inside it on the two axes it does not cross
  var c = clamp(vec3i(floor((ro + rd * t - bMin) / cellSz)), lo, hi - vec3i(1));
  if (te.x <= te.y && te.x <= te.z) { c.x = select(lo.x - 1, hi.x, up.x); }
  else if (te.y <= te.z) { c.y = select(lo.y - 1, hi.y, up.y); }
  else { c.z = select(lo.z - 1, hi.z, up.z); }
  return GridStep(t, c);
}

fn outsideGrid(c: vec3i) -> bool {
  return any(c < vec3i(0)) || any(c >= vec3i(64, 32, 64));
}

fn coarseBrickTest(bx: u32, by: u32, bz: u32, coarseBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let cx = bx >> 2u;
  let cy = by >> 2u;
  let cz = bz >> 2u;
  let cIdx = cx + cy * 4u + cz * 8u;
  let lx = bx & 3u;
  let ly = by & 3u;
  let lz = bz & 3u;
  let bitIdx = lx + (ly << 2u) + (lz << 4u);
  let mask = (*coarseBuf)[cIdx];
  let word = select(mask.y, mask.x, (bitIdx < 32u));
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

fn acesTonemap(xIn: vec3f) -> vec3f {
  let v = max(vec3f(0.0), xIn);
  let num = v * (2.51 * v + vec3f(0.03));
  let den = v * (2.43 * v + vec3f(0.59)) + vec3f(0.14);
  return clamp(num / den, vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}
`;

// ============================================================================
// Shared Real-Time Multi-Octave Beer-Powder HG + Analytic Fire Light Helper
// Used identically by beer_powder_hg AND froxel_vol_fog (unhandicapped AAA baseline!)
// ============================================================================
const WGSL_GAME_CLOUD_LIGHTING = /* wgsl */`
fn marchOpticalDepthGame(pStart: vec3f, dir: vec3f, tMaxDist: f32, nSteps: i32) -> f32 {
  let hit = intersectBox(pStart, dir, VOL_MIN, VOL_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = min(tMaxDist, hit.y);
  if (tEnd <= tStart + 0.05) { return 0.0; }
  let span = tEnd - tStart;
  var tau = 0.0;
  var prevS = 0.0;
  for (var i = 1; i <= nSteps; i++) {
    let frac = f32(i) / f32(nSteps);
    // Exponentially spaced steps over [tStart, tEnd] (Hillaire 2016 / Schneider 2015)
    let s = span * (frac * frac * 0.72 + frac * 0.28);
    let dt = s - prevS;
    let p = pStart + dir * (tStart + prevS + 0.5 * dt);
    let sig = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0).r;
    tau += sig * dt;
    prevS = s;
    if (tau > 14.0) { break; }
  }
  return tau;
}

fn evalBeerPowderMultiOctave(
  ps: vec3f,
  rd: vec3f,
  albedo: f32,
  sunDir: vec3f,
  sunCol: vec3f,
  fireOn: f32,
  simTime: f32,
  sunSteps: i32
) -> vec3f {
  // 1. 4-Octave Energy-Conserving Beer-Lambert + Powder-Sugar + Dual-Lobe HG (Wrenninge 2013 / Schneider 2015 / Hillaire 2016)
  // Exact parameters: a = 0.5, b = 0.5, c = 0.5, g_f = 0.65, g_b = -0.25, powder = 1 - exp(-2*tau)
  let tauSun = marchOpticalDepthGame(ps, sunDir, 68.0, sunSteps);
  let cosTheta = dot(sunDir, rd);
  let powder = 1.0 - exp(-2.0 * tauSun);
  // Subtle front-lit powder-sugar contrast without darkening thin backlit cloud tops
  let directPowder = mix(1.0, 0.72 + 0.28 * powder, clamp(-cosTheta * 0.5 + 0.25, 0.0, 1.0));

  var sunScat = vec3f(0.0);
  var aPow = 1.0;
  var bPow = 1.0;
  var cPow = 1.0;
  for (var oct = 0; oct < 4; oct++) {
    let beerOct = exp(-bPow * tauSun);
    let phaseOct = phaseDualHG(cosTheta, cPow);
    // Higher octaves (n >= 1) build with optical depth via powder term (Schneider/Hillaire energy balance)
    let octWeight = select(aPow * mix(0.40, 1.25, powder), aPow * directPowder, (oct == 0));
    sunScat += sunCol * (octWeight * beerOct * phaseOct);
    // Physically scale multi-bounce octave attenuation by local single-scatter albedo (bright cloud 0.96 vs dark ash 0.25..0.45)
    aPow *= 0.5 * (albedo / 0.96);
    bPow *= 0.5;
    cPow *= 0.5;
  }

  // 2. Multi-Bounce Ambient Sky-Height Ramp + Ground Bounce (Hillaire 2016)
  let tauSkyUp = marchOpticalDepthGame(ps, vec3f(0.0, 1.0, 0.0), 34.0, 5);
  let hFrac = clamp((ps.y - 9.5) / 19.0, 0.0, 1.0);
  let skyZen = skyRadiance(vec3f(0.0, 0.88, 0.0), sunDir);
  let skyHor = skyRadiance(normalize(vec3f(sunDir.x, 0.24, sunDir.z)), sunDir);
  let skyAvg = mix(skyHor, skyZen, 0.40 + 0.35 * hFrac);

  let albRel = albedo / 0.96;
  let skyMsAtten = exp(-tauSkyUp)
    + (0.50 * albRel) * exp(-0.50 * tauSkyUp)
    + (0.25 * albRel * albRel) * exp(-0.25 * tauSkyUp);
  // Lower-hemisphere canyon bounce
  let sunLitGround = max(0.0, sunDir.y) * sunCol * 0.45;
  let groundCol = vec3f(0.24, 0.16, 0.12) * (sunLitGround * (1.0 / PI) + vec3f(0.20, 0.24, 0.34));
  let tauDownApprox = clamp((ps.y - 8.0) * 0.10, 0.0, 2.2);
  let ambScat = skyAvg * (0.50 * skyMsAtten * mix(0.72, 1.0, hFrac))
              + groundCol * (0.45 * exp(-0.35 * tauDownApprox) * (0.65 + 0.35 * albRel));

  // 3. Direct Analytic Point-Light Approximation for the Internal Fire Core (standard real-time approximation)
  var fireScat = vec3f(0.0);
  if (fireOn > 0.5) {
    let fc = fireCoreCenterAndPulse(simTime);
    let toFire = fc.xyz - ps;
    let dist = length(toFire);
    if (dist > 0.25 && dist < 38.0) {
      let dirFire = toFire / dist;
      let tauFire = marchOpticalDepthGame(ps, dirFire, max(0.0, dist - 2.2), 4);
      let attFire = exp(-tauFire) + 0.50 * albRel * exp(-0.42 * tauFire);
      let coreFade = smoothstep(1.8, 4.8, dist);
      let fireIntensity = blackbodyRGB(0.68) * (155.0 * fc.w);
      let invSq = 1.0 / (dist * dist + 14.0);
      let phaseFire = phaseDualHG(dot(dirFire, rd), 0.75);
      fireScat = fireIntensity * (invSq * attFire * coreFade * phaseFire);
    }
  }

  return sunScat + ambScat + fireScat;
}

// Strictly published Wrenninge (2013) / Hillaire (2016) 4-octave multi-scattering (a = 0.5, b = 0.5, c = 0.5)
// + Schneider (2015) standard Beer-powder term (1.0 - exp(-2.0 * tau_sun)) with zero ad-hoc scaling.
fn evalBeerPowderStd(
  ps: vec3f,
  rd: vec3f,
  albedo: f32,
  sunDir: vec3f,
  sunCol: vec3f,
  fireOn: f32,
  simTime: f32,
  sunSteps: i32
) -> vec3f {
  // 1. Exact Wrenninge (2013) / Hillaire (2016) 4-octave sum:
  //    n = 0 (single scattering): exp(-tau_sun) * HG(cosTheta, g)
  //    n = 1..3 (multi-scattering): a^n * exp(-b^n * tau_sun) * (1 - exp(-2*tau_sun)) * HG(cosTheta, c^n * g)
  //    with exact a = 0.5, b = 0.5, c = 0.5 and zero ad-hoc 0.40..1.25 multi-octave or 0.72..1.0 direct-powder scaling.
  let tauSun = marchOpticalDepthGame(ps, sunDir, 68.0, sunSteps);
  let cosTheta = dot(sunDir, rd);
  let powder = 1.0 - exp(-2.0 * tauSun);

  var sunScat = vec3f(0.0);
  var aPow = 1.0;
  var bPow = 1.0;
  var cPow = 1.0;
  for (var oct = 0; oct < 4; oct++) {
    let beerOct = exp(-bPow * tauSun);
    let phaseOct = phaseHG(cosTheta, cPow * HG_G);
    let octWeight = select(aPow * powder, aPow, (oct == 0));
    sunScat += sunCol * (octWeight * beerOct * phaseOct);
    aPow *= 0.5;
    bPow *= 0.5;
    cPow *= 0.5;
  }

  // 2. Ambient sky-height ramp + ground bounce (identical structure to beer_powder_hg for clean formula parity)
  let tauSkyUp = marchOpticalDepthGame(ps, vec3f(0.0, 1.0, 0.0), 34.0, 5);
  let hFrac = clamp((ps.y - 9.5) / 19.0, 0.0, 1.0);
  let skyZen = skyRadiance(vec3f(0.0, 0.88, 0.0), sunDir);
  let skyHor = skyRadiance(normalize(vec3f(sunDir.x, 0.24, sunDir.z)), sunDir);
  let skyAvg = mix(skyHor, skyZen, 0.40 + 0.35 * hFrac);

  let albRel = albedo / 0.96;
  let skyMsAtten = exp(-tauSkyUp)
    + (0.50 * albRel) * exp(-0.50 * tauSkyUp)
    + (0.25 * albRel * albRel) * exp(-0.25 * tauSkyUp);
  let sunLitGround = max(0.0, sunDir.y) * sunCol * 0.45;
  let groundCol = vec3f(0.24, 0.16, 0.12) * (sunLitGround * (1.0 / PI) + vec3f(0.20, 0.24, 0.34));
  let tauDownApprox = clamp((ps.y - 8.0) * 0.10, 0.0, 2.2);
  let ambScat = skyAvg * (0.50 * skyMsAtten * mix(0.72, 1.0, hFrac))
              + groundCol * (0.45 * exp(-0.35 * tauDownApprox) * (0.65 + 0.35 * albRel));

  // 3. Direct analytic point-light approximation for the internal fire core
  var fireScat = vec3f(0.0);
  if (fireOn > 0.5) {
    let fc = fireCoreCenterAndPulse(simTime);
    let toFire = fc.xyz - ps;
    let dist = length(toFire);
    if (dist > 0.25 && dist < 38.0) {
      let dirFire = toFire / dist;
      let tauFire = marchOpticalDepthGame(ps, dirFire, max(0.0, dist - 2.2), 4);
      let attFire = exp(-tauFire) + 0.50 * albRel * exp(-0.42 * tauFire);
      let coreFade = smoothstep(1.8, 4.8, dist);
      let fireIntensity = blackbodyRGB(0.68) * (155.0 * fc.w);
      let invSq = 1.0 / (dist * dist + 14.0);
      let phaseFire = phaseHG(dot(dirFire, rd), 0.75 * HG_G);
      fireScat = fireIntensity * (invSq * attFire * coreFade * phaseFire);
    }
  }

  return sunScat + ambScat + fireScat;
}

fn shadeTerrainGame(pHit: vec3f, rd: vec3f, tTerr: f32, sunDir: vec3f, sunCol: vec3f, fireOn: f32, simTime: f32) -> vec3f {
  let nrm = terrainNormal(pHit.xz);
  let mat = terrainMaterial(pHit, nrm, fireOn);
  let ndl = max(0.0, dot(nrm, sunDir));
  var tSunTerr = 0.0;
  if (ndl > 0.0) {
    let tauVol = marchOpticalDepthGame(pHit + nrm * 0.12, sunDir, 68.0, 12);
    tSunTerr = terrainSunSelfShadow(pHit + nrm * 0.12, sunDir) * exp(-tauVol);
  }
  let directTerr = (mat.rgb * (1.0 / PI)) * sunCol * ndl * tSunTerr;
  // Standard game sky hemisphere ambient with coarse overhead cloud occlusion (unhandicapped open-sky energy)
  let tauOverhead = marchOpticalDepthGame(pHit + nrm * 0.15, vec3f(0.0, 1.0, 0.0), 34.0, 4);
  let skyOcc = mix(0.50, 1.0, exp(-0.35 * tauOverhead));
  let skyAmb = mat.rgb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.45)), sunDir) * skyOcc;

  // Analytic point light for fire core onto canyon floor
  var fireTerr = vec3f(0.0);
  if (fireOn > 0.5) {
    let fc = fireCoreCenterAndPulse(simTime);
    let toFire = fc.xyz - pHit;
    let dist = length(toFire);
    if (dist > 0.25 && dist < 40.0) {
      let dirFire = toFire / dist;
      let ndlF = max(0.0, dot(nrm, dirFire));
      if (ndlF > 0.0) {
        let tauF = marchOpticalDepthGame(pHit + nrm * 0.15, dirFire, max(0.0, dist - 2.0), 4);
        let fireInt = blackbodyRGB(0.68) * (135.0 * fc.w);
        fireTerr = (mat.rgb * (1.0 / PI)) * fireInt * (ndlF * exp(-0.55 * tauF) / (dist * dist + 14.0));
      }
    }
  }

  let emitTerr = select(vec3f(0.0), blackbodyRGB(0.68) * mat.a, (mat.a > 1e-4));
  let fogF = 1.0 - exp(-tTerr * 0.0042);
  let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.06, rd.y + 0.08), rd.z)), sunDir) * 0.72;
  return mix(directTerr + skyAmb + fireTerr + emitTerr, hazeCol, fogF);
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
// Pass 1: csVolGenerate — Live Animated 3D Heterogeneous Field for 3 Regimes
//   Regime 0 (sunlit_cumulus):      Pure towering sunlit cumulus bank (w0 = 0.96, tau = 8..25, Fire OFF)
//   Regime 1 (fire_ash_plume):      Dense dark soot (w0 = 0.25..0.45) + bright steam/cloud (0.96) + internal fire core
//   Regime 2 (canyon_cloud_bounce): Sunlit clouds + sharp ash plume + glowing fire core over canyon floor
// ============================================================================
export const SHADER_VOL_GENERATE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> coarseMaskAtomic: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;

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

fn fbm3(pIn: vec3f) -> f32 {
  var p = pIn;
  var acc = 0.0;
  var amp = 0.52;
  for (var i = 0; i < 4; i++) {
    acc += amp * vnoise3(p);
    p = p * 2.04 + vec3f(13.1, 7.7, 19.3);
    amp *= 0.49;
  }
  return acc;
}

fn billowWorleyApprox(p: vec3f) -> f32 {
  let a = 1.0 - abs(vnoise3(p) * 2.0 - 1.0);
  let b = 1.0 - abs(vnoise3(p * 2.13 + vec3f(5.2, 11.4, 3.7)) * 2.0 - 1.0);
  return a * 0.65 + b * 0.35;
}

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
  let fireOn = params.v4.w;
  let regimeId = (params.u1.w >> 4u) & 3u;

  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * 0.5;
  let edgeDist = min(p - VOL_MIN, VOL_MAX - p);
  let boxFade = smoothstep(0.5, 2.2, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));

  var sigmaCloud = 0.0;
  var sigmaSmoke = 0.0;
  var sootDarkness = 0.0;
  var fireTemp = 0.0;
  var fireEmit = 0.0;

  // ------------------------------------------------------------------
  // 1. Towering Sunlit Cumulus Cloud Bank (omega_0 = 0.96, deep tau = 8..25)
  // ------------------------------------------------------------------
  let cloudMinY = select(10.5, 8.2, (regimeId == 0u));
  if (p.y > cloudMinY && p.y < 30.8) {
    let drift = vec3f(simTime * 0.72, 0.0, simTime * 0.28);
    let q = p - drift;

    let c1 = length((p - vec3f(-14.5, 19.8,  5.5)) / vec3f(12.5, 8.8, 12.0));
    let c2 = length((p - vec3f( 14.0, 20.6,  4.0)) / vec3f(13.5, 9.2, 12.5));
    let c3 = length((p - vec3f(  0.5, 22.8, 10.0)) / vec3f(15.5, 7.6, 11.5));
    let c4 = length((p - vec3f( -1.0, 18.6, -2.5)) / vec3f(10.5, 5.2,  8.0));
    let c5 = length((p - vec3f( -7.0, 24.5,  2.5)) / vec3f( 8.5, 6.2,  8.0));
    let c6 = length((p - vec3f(  9.5, 24.8,  7.5)) / vec3f( 9.0, 6.4,  8.5));
    var minEll = min(min(min(c1, c2), min(c3, c4)), min(c5, c6));

    if (regimeId == 0u) {
      // Extra central cumulus anvil & mid-level sunlit cauliflower banks for Regime 1 (pure sunlit cumulus!)
      let c7 = length((p - vec3f( 0.5, 16.2, -5.5)) / vec3f(12.0, 6.8, 10.0));
      let c8 = length((p - vec3f(-9.5, 15.0, -7.0)) / vec3f( 9.5, 5.4,  8.5));
      let c9 = length((p - vec3f(10.5, 15.6, -6.0)) / vec3f(10.0, 5.8,  8.5));
      minEll = min(minEll, min(c7, min(c8, c9)));
    }

    let baseStart = select(11.4, 9.0, (regimeId == 0u));
    let baseCut = smoothstep(baseStart, baseStart + 2.6, p.y) * smoothstep(30.4, 26.5, p.y);
    let baseShape = (1.0 - smoothstep(0.40, 1.15, minEll)) * baseCut;
    if (baseShape > 0.01) {
      let nMacro = fbm3(q * 0.115 + vec3f(1.3, 0.4, 2.7));
      let nBillow = billowWorleyApprox(q * 0.28 - vec3f(0.0, simTime * 0.14, 0.0));
      let nFine = billowWorleyApprox(q * 0.56 + vec3f(4.2, 1.9, 6.1));
      let erode = nMacro * 0.42 + nBillow * 0.36 + nFine * 0.22;
      let dRaw = baseShape - (1.0 - erode) * 0.62;
      sigmaCloud = clamp(dRaw * 3.45, 0.0, 2.45) * boxFade;
    }
  }

  // ------------------------------------------------------------------
  // 2. Heterogeneous Dark Volcanic Ash / Rising Smoke Plume + Steam Mixing
  //    (Active in Regime 1: fire_ash_plume and Regime 2: canyon_cloud_bounce)
  // ------------------------------------------------------------------
  if (regimeId != 0u) {
    let plumeHeight = clamp(p.y / 19.5, 0.0, 1.2);
    let spineX = 1.6 * plumeHeight * plumeHeight + sin(p.y * 0.24 - simTime * 1.1) * 0.75 * plumeHeight;
    let spineZ = 1.8 * plumeHeight * plumeHeight + cos(p.y * 0.21 - simTime * 0.9) * 0.65 * plumeHeight;
    let relPlume = vec2f(p.x - spineX, p.z - spineZ);
    let rPlume = length(relPlume);

    let baseRadius = 4.6 + plumeHeight * 5.2 + smoothstep(0.55, 0.95, plumeHeight) * 4.2;
    if (p.y > 0.3 && p.y < 21.8 && rPlume < baseRadius + 4.5) {
      let swirlAng = p.y * 0.14 - simTime * 0.55;
      let cs = cos(swirlAng);
      let sn = sin(swirlAng);
      let rotXZ = vec2f(relPlume.x * cs - relPlume.y * sn, relPlume.x * sn + relPlume.y * cs);
      let advP = vec3f(rotXZ.x, p.y - simTime * 2.15, rotXZ.y);
      let curlA = fbm3(advP * 0.18 + vec3f(3.1, 0.0, 7.4));
      let curlB = billowWorleyApprox(advP * 0.34 + vec3f(9.2, -simTime * 0.7, 2.8));

      let vertEnv = smoothstep(0.4, 1.8, p.y) * smoothstep(21.2, 16.2, p.y);
      let radialDist = rPlume / baseRadius;
      let disp = (curlA - 0.5) * 0.52 + (curlB - 0.5) * 0.26;
      let dPlume = (1.0 - smoothstep(0.32, 1.05, radialDist - disp)) * vertEnv;
      sigmaSmoke = clamp(dPlume * 3.35, 0.0, 3.15) * boxFade;

      // Heterogeneous soot/steam mixing in Regime 1 (fire_ash_plume):
      // Dense dark soot pockets (w0 = 0.25..0.45) interleaved with bright steam plumes (w0 = 0.96)!
      if (regimeId == 1u && sigmaSmoke > 0.01) {
        let sootField = fbm3(advP * 0.22 + vec3f(17.4, 3.2, 9.8));
        sootDarkness = smoothstep(0.38, 0.70, sootField);
        // Bright condensed steam puffs billowing on the upper/outer shoulder of the ash column
        let steamMask = smoothstep(7.5, 14.5, p.y) * smoothstep(0.35, 0.78, 1.0 - sootField);
        let steamTransfer = sigmaSmoke * steamMask * 0.55;
        sigmaCloud = min(2.3, sigmaCloud + steamTransfer);
        sigmaSmoke = max(0.0, sigmaSmoke - steamTransfer);
      }

      // ------------------------------------------------------------------
      // 3. Glowing Fiery Thermal Core & Dynamic Pulsing Magma Pockets
      // ------------------------------------------------------------------
      if (fireOn > 0.5 && p.y < 14.8) {
        let pulse = 0.84 + 0.24 * sin(simTime * 2.3 + p.y * 0.35);
        let coreCenter = vec3f(spineX * 0.6, 4.4 + 0.55 * sin(simTime * 1.4), spineZ * 0.6);
        let dCore = length((p - coreCenter) / vec3f(4.6, 4.2, 4.6));
        let coreNoise = fbm3(vec3f(p.x, p.y - simTime * 3.4, p.z) * 0.28 + vec3f(11.3, 4.1, 8.9));
        let coreFissure = billowWorleyApprox(vec3f(p.x, p.y - simTime * 4.2, p.z) * 0.42);

        let coreField = (1.0 - smoothstep(0.18, 1.08, dCore - (coreNoise - 0.48) * 0.52));
        let throatGlow = smoothstep(10.8, 2.2, p.y) * (1.0 - smoothstep(0.25, 0.92, rPlume / (baseRadius * 0.72))) * smoothstep(0.44, 0.82, coreFissure);
        let emberPockets = smoothstep(13.8, 5.2, p.y) * smoothstep(1.0, 0.35, radialDist) * smoothstep(0.66, 0.88, coreNoise * 0.6 + coreFissure * 0.4) * 0.65;

        let rawFire = clamp(max(coreField * 1.15, max(throatGlow * 0.95, emberPockets)), 0.0, 1.0) * smoothstep(0.45, 1.4, p.y);
        if (rawFire > 0.02) {
          fireTemp = clamp(rawFire * 0.88 + coreFissure * 0.22 - p.y * 0.022, 0.05, 1.0);
          fireEmit = pow(rawFire, 1.35) * 14.5 * pulse * boxFade;
          sigmaSmoke = mix(sigmaSmoke, min(sigmaSmoke, 0.90), rawFire * 0.72);
        }
      }
    }
  }

  // Fade the thinnest smoke & fire to exact zero so any cell left out by the bordered mask is truly empty
  let sigmaRaw = clamp(sigmaCloud + sigmaSmoke, 0.0, 4.0);
  let sigmaT = sigmaRaw * smoothstep(0.0005, 0.005, sigmaRaw);
  let fireEmitClean = fireEmit * smoothstep(0.0005, 0.005, fireEmit);
  var albedo = 0.96;
  if (sigmaT > 1e-4) {
    let baseSootAlb = mix(0.45, 0.25, sootDarkness);
    let smokeAlb = mix(baseSootAlb, 0.60, clamp(fireTemp * 0.7, 0.0, 1.0));
    albedo = (sigmaCloud * 0.96 + sigmaSmoke * smokeAlb) / max(sigmaCloud + sigmaSmoke, 1e-6);
  }

  textureStore(volFieldOut, vec3i(gid), vec4f(sigmaT, albedo, fireTemp, fireEmitClean));

  let occupied = (sigmaT > 0.0) || (fireEmitClean > 0.0);
  if (occupied) {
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
// Pass 2a: csVolSunTrans — Exact 64x32x64 sun transmittance T_sun(x) via bitmask
// ============================================================================
export const SHADER_VOL_SUN_TRANS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read> coarseMask: array<vec2u>;
@group(0) @binding(5) var sunTransOut: texture_storage_3d<rgba16float, write>;

fn marchSunTauBitmask(pStart: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pStart, sunDir, VOL_MIN, VOL_MAX);
  let tEnd = hit.y;
  if (tEnd <= 0.01) { return 0.0; }

  var t = 0.0;
  var tau = 0.0;
  let invRd = safeInvDir(sunDir);
  var cell = clamp(vec3i(floor(pStart - VOL_MIN)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 170; iter++) {
    if (t >= tEnd || tau > 10.0 || outsideGrid(cell)) { break; }
    let b = vec3u(cell) >> vec3u(2u);

    if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
      let g = stepOutOf(vec3i(b) * 4, 4, pStart, sunDir, invRd, VOL_MIN, vec3f(1.0));
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }

    let g = stepOutOf(cell, 1, pStart, sunDir, invRd, VOL_MIN, vec3f(1.0));
    if (brickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      let nSub = select(1, 2, (segLen > 0.45));
      let dt = segLen / f32(nSub);
      for (var s = 0; s < nSub; s++) {
        let ps = pStart + sunDir * (t + (f32(s) + 0.5) * dt);
        let uvw = worldToVolUVW(ps);
        let sig = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r;
        tau += sig * dt;
      }
    }
    t = max(t, g.tExit);
    cell = g.cell;
  }
  return min(tau, 10.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let cell = vec3i(gid);
  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * 1.0;
  let sunDir = params.v4.xyz;
  let tauSun = marchSunTauBitmask(p, sunDir);
  let tSun = exp(-tauSun);
  // Store tSun in .r and gamma-compressed sqrt(tSun) in .g (reduces 1m exponential Mach-band creases without Jensen darkening!)
  textureStore(sunTransOut, cell, vec4f(tSun, sqrt(tSun), 0.0, 1.0));
}
`;

// ============================================================================
// Pass 2b: csVolDirectMip0 — Populates Mip 0 (64x32x64) 6-Face Direct Radiance
// ============================================================================
export const SHADER_VOL_DIRECT_MIP0 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var sunTransTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(5) var faceOut0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var faceOut1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var faceOut2: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let pyrW = select(params.u2.x, 64u, (params.u2.x == 0u));
  let pyrH = select(params.u2.y, 32u, (params.u2.y == 0u));
  let pyrD = select(params.u2.z, 64u, (params.u2.z == 0u));
  if (gid.x >= pyrW || gid.y >= pyrH || gid.z >= pyrD) { return; }
  let coord = vec3i(gid);
  if (!pyrCellActive(gid, pyrW, &brickMask)) {
    textureStore(faceOut0, coord, vec4f(0.0));
    textureStore(faceOut1, coord, vec4f(0.0));
    textureStore(faceOut2, coord, vec4f(0.0));
    return;
  }

  let pyrDimsF = vec3f(f32(pyrW), f32(pyrH), f32(pyrD));
  let voxelSize = 64.0 / f32(pyrW);
  let uvw = (vec3f(gid) + vec3f(0.5)) / pyrDimsF;

  var sigmaT = 0.0;
  var sigmaS = 0.0;
  var emitCol = vec3f(0.0);
  var directBase = vec3f(0.0);
  if (pyrW == 32u) {
    let hStep = vec3f(0.25) / pyrDimsF;
    for (var oz = -1; oz <= 1; oz += 2) {
      for (var oy = -1; oy <= 1; oy += 2) {
        for (var ox = -1; ox <= 1; ox += 2) {
          let sUvw = uvw + vec3f(f32(ox), f32(oy), f32(oz)) * hStep;
          let vfS = textureSampleLevel(volFieldTex, linSamp, sUvw, 0.0);
          let tSunS = textureSampleLevel(sunTransTex, linSamp, sUvw, 0.0).r;
          let stS = vfS.r;
          let ssS = stS * vfS.g;
          sigmaT += stS * 0.125;
          sigmaS += ssS * 0.125;
          if (vfS.a > 1e-4) {
            emitCol += blackbodyRGB(vfS.b) * (vfS.a * 0.125);
          }
          directBase += params.v5.xyz * (ssS * tSunS * 0.125);
        }
      }
    }
  } else {
    let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
    let tSun = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).r;
    sigmaT = vf.r;
    sigmaS = sigmaT * vf.g;
    emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
    directBase = sigmaS * params.v5.xyz * tSun;
  }

  let alpha0 = 1.0 - exp(-sigmaT * voxelSize);
  let integ = stepIntegFactor(sigmaT, voxelSize);

  var p0: f32;
  var p1: f32;
  var p2: f32;
  if (params.u1.z == 0u) {
    p0 = params.v6.x;
    p1 = params.v6.y;
    p2 = params.v6.z;
  } else {
    p0 = params.v6.w;
    p1 = params.v7.x;
    p2 = params.v7.y;
  }

  textureStore(faceOut0, coord, vec4f((emitCol + directBase * p0) * integ, alpha0));
  textureStore(faceOut1, coord, vec4f((emitCol + directBase * p1) * integ, alpha0));
  textureStore(faceOut2, coord, vec4f((emitCol + directBase * p2) * integ, alpha0));
}
`;

// ============================================================================
// Pass 3: csVolMipBuild — Transmittance-Preserving Directional Downsampling
// ============================================================================
export const SHADER_VOL_MIP_BUILD = /* wgsl */`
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
// Pass 4: csVolMultiBounce — 14-Cone Voronoi Directional HG Multi-Bounce
// ============================================================================
export const SHADER_VOL_MULTIBOUNCE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var sunTransTex: texture_3d<f32>;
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

fn traceDiagCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, sunDir: vec3f, pyrW: u32) -> vec3f {
  let voxelSize = 64.0 / f32(pyrW);
  let propDir = -coneDir;
  let selfSmp = sampleDirMip(uvwOrigin, propDir, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  if (pyrW == 32u) {
    var tCenters32 = array<f32, 4>(2.55, 5.40, 10.0, 18.0);
    var dts32      = array<f32, 4>(2.50, 3.20, 6.00, 10.0);
    var mips32     = array<f32, 4>(0.00, 0.55, 1.25, 2.00);
    for (var s = 0; s < 4; s++) {
      if (trans < 0.02) { break; }
      let p = origin + coneDir * tCenters32[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips32[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleDirMip(worldToVolUVW(p), propDir, mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts32[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  } else if (pyrW == 128u) {
    var tCenters128 = array<f32, 6>(0.65, 1.475, 2.85, 5.50, 10.0, 17.8);
    var dts128      = array<f32, 6>(0.65, 1.00,  1.75, 3.30, 5.80, 10.0);
    var mips128     = array<f32, 6>(0.15, 0.85,  1.75, 2.45, 3.20, 4.00);
    for (var s = 0; s < 6; s++) {
      if (trans < 0.02) { break; }
      let p = origin + coneDir * tCenters128[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips128[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleDirMip(worldToVolUVW(p), propDir, mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts128[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  } else {
    var tCenters = array<f32, 5>(1.30, 2.85, 5.50, 10.0, 17.8);
    var dts      = array<f32, 5>(1.25, 1.90, 3.30, 5.80, 10.0);
    var mips     = array<f32, 5>(0.15, 0.75, 1.45, 2.20, 3.0);
    for (var s = 0; s < 5; s++) {
      if (trans < 0.02) { break; }
      let p = origin + coneDir * tCenters[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleDirMip(worldToVolUVW(p), propDir, mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  }
  if (trans > 0.015) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.35) {
      let sunLit = max(0.0, sunDir.y) * params.v5.xyz * 0.45;
      envCol = vec3f(0.24, 0.16, 0.12) * (sunLit * (1.0 / PI) + vec3f(0.20, 0.24, 0.34));
    }
    accRad += trans * envCol;
  }
  return accRad;
}

fn traceAxisCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32, sunDir: vec3f, pyrW: u32) -> vec3f {
  let voxelSize = 64.0 / f32(pyrW);
  let selfSmp = sampleFaceMip(propFaceIdx, uvwOrigin, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  let tHalf = sqrt(max(1e-5, 1.0 - aSelf));
  var accRad = selfSmp.rgb / (1.0 + tHalf);
  var trans = tHalf;

  if (pyrW == 32u) {
    var tCenters32 = array<f32, 5>(2.00, 4.20, 7.60, 13.0, 22.0);
    var dts32      = array<f32, 5>(2.00, 2.40, 4.40, 6.40, 11.6);
    var mips32     = array<f32, 5>(0.00, 0.35, 1.05, 1.65, 2.00);
    for (var s = 0; s < 5; s++) {
      if (trans < 0.015) { break; }
      let p = origin + coneDir * tCenters32[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips32[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleFaceMip(propFaceIdx, worldToVolUVW(p), mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts32[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  } else if (pyrW == 128u) {
    var tCenters128 = array<f32, 7>(0.50, 1.125, 2.20, 4.10, 7.30, 12.7, 21.7);
    var dts128      = array<f32, 7>(0.50, 0.75,  1.40, 2.40, 4.10, 6.80, 11.4);
    var mips128     = array<f32, 7>(0.00, 0.60,  1.25, 1.90, 2.65, 3.35, 4.00);
    for (var s = 0; s < 7; s++) {
      if (trans < 0.015) { break; }
      let p = origin + coneDir * tCenters128[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips128[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleFaceMip(propFaceIdx, worldToVolUVW(p), mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts128[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  } else {
    var tCenters = array<f32, 6>(1.00, 2.20, 4.10, 7.30, 12.7, 21.7);
    var dts      = array<f32, 6>(1.00, 1.40, 2.40, 4.10, 6.80, 11.4);
    var mips     = array<f32, 6>(0.0,  0.25, 0.90, 1.65, 2.35, 3.0);
    for (var s = 0; s < 6; s++) {
      if (trans < 0.015) { break; }
      let p = origin + coneDir * tCenters[s];
      if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) { break; }
      let mip = mips[s];
      let cellSize = voxelSize * exp2(mip);
      let smp = sampleFaceMip(propFaceIdx, worldToVolUVW(p), mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let tStep = pow(max(1e-5, 1.0 - aMip), dts[s] / cellSize);
        accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
        trans *= tStep;
      }
    }
  }

  if (trans > 0.01) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.5) {
      let sunLit = max(0.0, sunDir.y) * params.v5.xyz * 0.45;
      envCol = vec3f(0.24, 0.16, 0.12) * (sunLit * (1.0 / PI) + vec3f(0.20, 0.24, 0.34));
    }
    accRad += trans * envCol;
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let pyrW = select(params.u2.x, 64u, (params.u2.x == 0u));
  let pyrH = select(params.u2.y, 32u, (params.u2.y == 0u));
  let pyrD = select(params.u2.z, 64u, (params.u2.z == 0u));
  if (gid.x >= pyrW || gid.y >= pyrH || gid.z >= pyrD) { return; }
  let coord = vec3i(gid);
  let isFinalMs = (params.u1.w & 1u) != 0u;
  let use6Cone = (params.u1.w & 2u) != 0u;
  let useExact32m = (params.u1.w & 8u) != 0u;

  if (!pyrCellActive(gid, pyrW, &activeMask)) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let pyrDimsF = vec3f(f32(pyrW), f32(pyrH), f32(pyrD));
  let voxelSize = 64.0 / f32(pyrW);
  let origin = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * voxelSize;
  let uvwOrigin = (vec3f(gid) + vec3f(0.5)) / pyrDimsF;
  let sunDir = params.v4.xyz;

  let inFromPX = traceAxisCone(origin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u, sunDir, pyrW);
  let inFromNX = traceAxisCone(origin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u, sunDir, pyrW);
  let inFromPY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u, sunDir, pyrW);
  let inFromNY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u, sunDir, pyrW);
  let inFromPZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u, sunDir, pyrW);
  let inFromNZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u, sunDir, pyrW);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  var ms0: vec3f;
  var ms1: vec3f;
  var ms2: vec3f;
  if (use6Cone) {
    if (params.u1.z == 0u) {
      ms0 = inFromNX * HG_W_FWD + inFromPX * HG_W_BACK + (sumY + sumZ) * HG_W_SIDE;
      ms1 = inFromPX * HG_W_FWD + inFromNX * HG_W_BACK + (sumY + sumZ) * HG_W_SIDE;
      ms2 = inFromNY * HG_W_FWD + inFromPY * HG_W_BACK + (sumX + sumZ) * HG_W_SIDE;
    } else {
      ms0 = inFromPY * HG_W_FWD + inFromNY * HG_W_BACK + (sumX + sumZ) * HG_W_SIDE;
      ms1 = inFromNZ * HG_W_FWD + inFromPZ * HG_W_BACK + (sumX + sumY) * HG_W_SIDE;
      ms2 = inFromPZ * HG_W_FWD + inFromNZ * HG_W_BACK + (sumX + sumY) * HG_W_SIDE;
    }
  } else {
    let d = 0.57735027;
    let dPPP = traceDiagCone(origin, uvwOrigin, vec3f( d,  d,  d), sunDir, pyrW);
    let dPPN = traceDiagCone(origin, uvwOrigin, vec3f( d,  d, -d), sunDir, pyrW);
    let dPNP = traceDiagCone(origin, uvwOrigin, vec3f( d, -d,  d), sunDir, pyrW);
    let dPNN = traceDiagCone(origin, uvwOrigin, vec3f( d, -d, -d), sunDir, pyrW);
    let dNPP = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d,  d), sunDir, pyrW);
    let dNPN = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d, -d), sunDir, pyrW);
    let dNNP = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d,  d), sunDir, pyrW);
    let dNNN = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d, -d), sunDir, pyrW);

    let diagToPX = dNPP + dNPN + dNNP + dNNN;
    let diagToNX = dPPP + dPPN + dPNP + dPNN;
    let diagToPY = dPNP + dPNN + dNNP + dNNN;
    let diagToNY = dPPP + dPPN + dNPP + dNPN;
    let diagToPZ = dPPN + dPNN + dNPN + dNNN;
    let diagToNZ = dPPP + dPNP + dNPP + dNNP;

    let wCardFwd  = select(HG14_CARD_FWD,  HG14_EXACT_CARD_FWD,  useExact32m);
    let wDiagFwd  = select(HG14_DIAG_FWD,  HG14_EXACT_DIAG_FWD,  useExact32m);
    let wCardSide = select(HG14_CARD_SIDE, HG14_EXACT_CARD_SIDE, useExact32m);
    let wDiagBack = select(HG14_DIAG_BACK, HG14_EXACT_DIAG_BACK, useExact32m);
    let wCardBack = select(HG14_CARD_BACK, HG14_EXACT_CARD_BACK, useExact32m);

    if (params.u1.z == 0u) {
      ms0 = inFromNX * wCardFwd + inFromPX * wCardBack + (sumY + sumZ) * wCardSide + diagToPX * wDiagFwd + diagToNX * wDiagBack;
      ms1 = inFromPX * wCardFwd + inFromNX * wCardBack + (sumY + sumZ) * wCardSide + diagToNX * wDiagFwd + diagToPX * wDiagBack;
      ms2 = inFromNY * wCardFwd + inFromPY * wCardBack + (sumX + sumZ) * wCardSide + diagToPY * wDiagFwd + diagToNY * wDiagBack;
    } else {
      ms0 = inFromPY * wCardFwd + inFromNY * wCardBack + (sumX + sumZ) * wCardSide + diagToNY * wDiagFwd + diagToPY * wDiagBack;
      ms1 = inFromNZ * wCardFwd + inFromPZ * wCardBack + (sumX + sumY) * wCardSide + diagToPZ * wDiagFwd + diagToNZ * wDiagBack;
      ms2 = inFromPZ * wCardFwd + inFromNZ * wCardBack + (sumX + sumY) * wCardSide + diagToNZ * wDiagFwd + diagToPZ * wDiagBack;
    }
  }

  if (isFinalMs) {
    textureStore(outFace0, coord, vec4f(ms0, 1.0));
    textureStore(outFace1, coord, vec4f(ms1, 1.0));
    textureStore(outFace2, coord, vec4f(ms2, 1.0));
    return;
  }

  var sigmaT = 0.0;
  var sigmaS = 0.0;
  var emitCol = vec3f(0.0);
  var directBase = vec3f(0.0);
  if (pyrW == 32u) {
    let hStep = vec3f(0.25) / pyrDimsF;
    for (var oz = -1; oz <= 1; oz += 2) {
      for (var oy = -1; oy <= 1; oy += 2) {
        for (var ox = -1; ox <= 1; ox += 2) {
          let sUvw = uvwOrigin + vec3f(f32(ox), f32(oy), f32(oz)) * hStep;
          let vfS = textureSampleLevel(volFieldTex, linSamp, sUvw, 0.0);
          let tSunS = textureSampleLevel(sunTransTex, linSamp, sUvw, 0.0).r;
          let stS = vfS.r;
          let ssS = stS * vfS.g;
          sigmaT += stS * 0.125;
          sigmaS += ssS * 0.125;
          if (vfS.a > 1e-4) {
            emitCol += blackbodyRGB(vfS.b) * (vfS.a * 0.125);
          }
          directBase += params.v5.xyz * (ssS * tSunS * 0.125);
        }
      }
    }
  } else {
    let vf = textureSampleLevel(volFieldTex, linSamp, uvwOrigin, 0.0);
    let tSun = textureSampleLevel(sunTransTex, linSamp, uvwOrigin, 0.0).r;
    sigmaT = vf.r;
    sigmaS = sigmaT * vf.g;
    emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
    directBase = sigmaS * params.v5.xyz * tSun;
  }

  let alpha0 = 1.0 - exp(-sigmaT * voxelSize);
  let integ = stepIntegFactor(sigmaT, voxelSize);

  var p0: f32;
  var p1: f32;
  var p2: f32;
  if (params.u1.z == 0u) {
    p0 = params.v6.x;
    p1 = params.v6.y;
    p2 = params.v6.z;
  } else {
    p0 = params.v6.w;
    p1 = params.v7.x;
    p2 = params.v7.y;
  }

  textureStore(outFace0, coord, vec4f((emitCol + directBase * p0 + sigmaS * ms0) * integ, alpha0));
  textureStore(outFace1, coord, vec4f((emitCol + directBase * p1 + sigmaS * ms1) * integ, alpha0));
  textureStore(outFace2, coord, vec4f((emitCol + directBase * p2 + sigmaS * ms2) * integ, alpha0));
}
`;

// ============================================================================
// Method 1 (OURS): csPrimaryBitMip — Bit-Mip Multi-Bounce Primary Raymarch
// ============================================================================
export const SHADER_PRIMARY_BIT_MIP = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var sunTransTex: texture_3d<f32>;
@group(0) @binding(3) var radMsPX: texture_3d<f32>;
@group(0) @binding(4) var radMsNX: texture_3d<f32>;
@group(0) @binding(5) var radMsPY: texture_3d<f32>;
@group(0) @binding(6) var radMsNY: texture_3d<f32>;
@group(0) @binding(7) var radMsPZ: texture_3d<f32>;
@group(0) @binding(8) var radMsNZ: texture_3d<f32>;
@group(0) @binding(9) var linSamp: sampler;
@group(0) @binding(10) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(11) var<storage, read> coarseMask: array<vec2u>;
@group(0) @binding(12) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var auxOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var radTotalNY: texture_3d<f32>;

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

fn terrainVolShadowBit(pHit: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pHit, sunDir, VOL_MIN, VOL_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.01) { return 1.0; }
  var t = tStart;
  var tau = 0.0;
  let invRd = safeInvDir(sunDir);
  var cell = clamp(vec3i(floor(pHit + sunDir * t - VOL_MIN)), vec3i(0), vec3i(63, 31, 63));
  for (var i = 0; i < 170; i++) {
    if (t >= tEnd || tau > 7.0 || outsideGrid(cell)) { break; }
    let b = vec3u(cell) >> vec3u(2u);
    if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
      let g = stepOutOf(vec3i(b) * 4, 4, pHit, sunDir, invRd, VOL_MIN, vec3f(1.0));
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pHit, sunDir, invRd, VOL_MIN, vec3f(1.0));
    if (brickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      if (segLen > 1e-4) {
        let uvw = worldToVolUVW(pHit + sunDir * (t + 0.5 * segLen));
        tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * segLen;
      }
    }
    t = max(t, g.tExit);
    cell = g.cell;
  }
  return exp(-tau);
}

fn traceTerrainCone(origin: vec3f, dir: vec3f, sunDir: vec3f) -> vec3f {
  let pyrW = select(params.u2.x, 64u, (params.u2.x == 0u));
  let maxMip = select(f32(params.u2.w), 3.0, (params.u2.x == 0u));
  let voxelSize = 64.0 / f32(pyrW);
  let mipShift = -log2(voxelSize);

  let hit = intersectBox(origin, dir, VOL_MIN, VOL_MAX);
  var accRad = vec3f(0.0);
  var trans = 1.0;
  if (hit.y > max(0.0, hit.x)) {
    let t0 = max(0.4, hit.x + 0.5);
    let tEnd = min(hit.y, t0 + 36.0);
    var tCenters = array<f32, 5>(1.2, 3.4, 7.2, 13.5, 23.0);
    var dts      = array<f32, 5>(1.8, 2.8, 4.8, 7.8, 12.0);
    var mips     = array<f32, 5>(0.8, 1.5, 2.2, 2.8, 3.0);
    for (var s = 0; s < 5; s++) {
      let ts = t0 + tCenters[s];
      if (ts >= tEnd || trans < 0.02) { break; }
      let p = origin + dir * ts;
      let uvw = worldToVolUVW(p);
      let mip = clamp(mips[s] + mipShift, 0.0, maxMip);
      let cellSize = voxelSize * exp2(mip);
      let smp = textureSampleLevel(radTotalNY, linSamp, uvw, mip);
      let aMip = clamp(smp.a, 0.0, 0.9995);
      if (aMip > 1e-4) {
        let kappa = dts[s] / cellSize;
        let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
        let aStep = 1.0 - tStep;
        accRad += trans * smp.rgb * (aStep / aMip);
        trans *= tStep;
      }
    }
  }
  accRad += trans * skyRadiance(dir, sunDir);
  return accRad;
}

fn terrainIndirectRadiance(pHit: vec3f, nrm: vec3f, sunDir: vec3f) -> vec3f {
  let upAxis = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(nrm.y) < 0.92));
  let t = normalize(cross(upAxis, nrm));
  let b = cross(nrm, t);
  let o = pHit + nrm * 0.25;

  let d0 = nrm;
  let d1 = normalize(nrm * 0.62 + t * 0.78);
  let d2 = normalize(nrm * 0.62 - t * 0.78);
  let d3 = normalize(nrm * 0.62 + b * 0.78);
  let d4 = normalize(nrm * 0.62 - b * 0.78);

  if (params.v5.w < 0.5) {
    return skyRadiance(d0, sunDir) * 0.32 + (skyRadiance(d1, sunDir) + skyRadiance(d2, sunDir) + skyRadiance(d3, sunDir) + skyRadiance(d4, sunDir)) * 0.17;
  }

  let c0 = traceTerrainCone(o, d0, sunDir);
  let c1 = traceTerrainCone(o, d1, sunDir);
  let c2 = traceTerrainCone(o, d2, sunDir);
  let c3 = traceTerrainCone(o, d3, sunDir);
  let c4 = traceTerrainCone(o, d4, sunDir);
  return c0 * 0.28 + (c1 + c2 + c3 + c4) * 0.18;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov));

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;
  let mbOn = params.v5.w;

  let tTerr = intersectTerrain(ro, rd, 180.0);
  let hasTerr = (tTerr > 0.0);
  let tLimit = select(180.0, tTerr, hasTerr);

  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tVolStart = max(0.005, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let invRd = safeInvDir(rd);
    let jitter = ign(gid.x, gid.y);
    var t = tVolStart;
    var cell = clamp(vec3i(floor(ro + rd * tVolStart - VOL_MIN)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 200; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsideGrid(cell)) { break; }
      let b = vec3u(cell) >> vec3u(2u);

      if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
        let g = stepOutOf(vec3i(b) * 4, 4, ro, rd, invRd, VOL_MIN, vec3f(1.0));
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }

      let g = stepOutOf(cell, 1, ro, rd, invRd, VOL_MIN, vec3f(1.0));
      let occupied = brickBitTest(cell, &brickMask);
      cell = g.cell;

      if (!occupied) {
        t = max(t, g.tExit);
        continue;
      }
      let tCellEnd = min(tVolEnd, g.tExit);

      let dtStride = 0.28;
      var tCur = t;
      for (var s = 0; s < 7; s++) {
        if (tCur >= tCellEnd || trans < 0.004) { break; }
        let dt = min(dtStride, tCellEnd - tCur);
        let ts = tCur + (0.20 + 0.60 * jitter) * dt;
        let ps = ro + rd * ts;
        let uvw = worldToVolUVW(ps);
        let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
        let sigmaT = vf.r;
        let emitPow = vf.a;

        if (sigmaT > 1e-4 || emitPow > 1e-4) {
          let sigmaS = sigmaT * vf.g;
          let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).g;
          let tSun = tSunSqrt * tSunSqrt;
          let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));

          var msRad = vec3f(0.0);
          if (mbOn > 0.5) {
            msRad = sampleDirMs(uvw, propDir);
          } else {
            msRad = skyRadiance(vec3f(0.0, 0.65, 0.0), sunDir) * 0.22;
          }

          let src = emitCol + sigmaS * (sunCol * tSun * phaseSun + msRad);
          let integ = stepIntegFactor(sigmaT, dt);
          accRad += trans * src * integ;
          if (emitPow > 1e-4) {
            directFireLum += trans * dot(emitCol, vec3f(0.299, 0.587, 0.114)) * integ;
          }
          let stepTau = sigmaT * dt;
          cumTau += stepTau;
          trans *= exp(-stepTau);
        }
        tCur += dt;
      }
      t = max(t, g.tExit);
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasTerr && trans > 0.004) {
    let pHit = ro + rd * tTerr;
    let nrm = terrainNormal(pHit.xz);
    let mat = terrainMaterial(pHit, nrm, fireOn);
    let alb = mat.rgb;
    let lavaEmit = mat.a;

    let ndl = max(0.0, dot(nrm, sunDir));
    var tSunTerr = 0.0;
    if (ndl > 0.0) {
      tSunTerr = terrainSunSelfShadow(pHit + nrm * 0.12, sunDir) * terrainVolShadowBit(pHit + nrm * 0.12, sunDir);
    }
    let directTerr = (alb * (1.0 / PI)) * sunCol * ndl * tSunTerr;
    let indirTerr = alb * terrainIndirectRadiance(pHit, nrm, sunDir);
    let emitTerr = select(vec3f(0.0), blackbodyRGB(0.68) * lavaEmit, (lavaEmit > 1e-4));
    let fogF = 1.0 - exp(-tTerr * 0.0042);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.06, rd.y + 0.08), rd.z)), sunDir) * 0.72;
    bgCol = mix(directTerr + indirTerr + emitTerr, hazeCol, fogF);
  }

  let finalRad = accRad + trans * bgCol;
  textureStore(hdrOut, vec2i(gid.xy), vec4f(finalRad, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, select(0.0, 1.0, hasTerr), trans));
}
`;

// ============================================================================
// Method 2a/2b: csBeerPowderHg — Multi-Octave Beer-Powder Cloud Shader
//   modeFlags bit 2 == 0 -> beer_powder_hg  (Our multi-octave Beer-powder, tuned)
//   modeFlags bit 2 != 0 -> beer_powder_std (Published Wrenninge 2013 / Schneider 2015 / Hillaire 2016 standard)
// ============================================================================
export const SHADER_BEER_POWDER_HG = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var hdrOut: texture_storage_2d<rgba16float, write>;

${WGSL_GAME_CLOUD_LIGHTING}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;
  let simTime = params.v0.w;
  let useStdFormula = (params.u1.w & 4u) != 0u;

  let tTerr = intersectTerrain(ro, rd, 180.0);
  let hasTerr = (tTerr > 0.0);
  let tLimit = select(180.0, tTerr, hasTerr);

  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tVolStart = max(0.02, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;

  if (tVolEnd > tVolStart) {
    let jitter = ign(gid.x, gid.y);
    // Standard coarse-to-fine stepping (1.35 m empty skip -> 0.36 m detail march)
    // zeroCount >= 5 ensures 4 * 0.36 = 1.44 > dtCoarse so backtracking never jumps past cloud/fire entries!
    let dtFine = 0.36;
    let dtCoarse = 1.35;
    var t = tVolStart + jitter * dtFine;
    var zeroCount = 5;

    for (var i = 0; i < 240; i++) {
      if (t >= tVolEnd || trans < 0.004) { break; }
      let isCoarse = (zeroCount >= 5);
      let dt = min(select(dtFine, dtCoarse, isCoarse), tVolEnd - t);
      let ps = ro + rd * (t + 0.5 * dt);
      let uvw = worldToVolUVW(ps);
      let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
      let sigmaT = vf.r;
      let emitPow = vf.a;

      if (sigmaT > 0.002 || emitPow > 0.002) {
        if (isCoarse) {
          // Backtrack half a coarse step (previous empty sample was at t - 0.5*dtCoarse) so 5 fine steps (1.80m > 1.35m) always cross entry cleanly
          t = max(tVolStart, t - 0.5 * dtCoarse);
          zeroCount = 0;
          continue;
        }
        zeroCount = 0;
        let sigmaS = sigmaT * vf.g;
        let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
        var inScatLight: vec3f;
        if (useStdFormula) {
          inScatLight = evalBeerPowderStd(ps, rd, vf.g, sunDir, sunCol, fireOn, simTime, 10);
        } else {
          inScatLight = evalBeerPowderMultiOctave(ps, rd, vf.g, sunDir, sunCol, fireOn, simTime, 10);
        }

        let src = emitCol + sigmaS * inScatLight;
        let integ = stepIntegFactor(sigmaT, dt);
        accRad += trans * src * integ;
        trans *= exp(-sigmaT * dt);
        t += dt;
      } else {
        zeroCount += 1;
        t += dt;
      }
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasTerr && trans > 0.004) {
    let pHit = ro + rd * tTerr;
    bgCol = shadeTerrainGame(pHit, rd, tTerr, sunDir, sunCol, fireOn, simTime);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
}
`;

// ============================================================================
// Method 3a: csFroxelInject — 160x90x64 Camera-Frustum Froxel Injection + Temporal Reprojection
// (Hillaire 2015 Camera-Frustum Volumetric Fog Architecture)
// ============================================================================
export const SHADER_FROXEL_INJECT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var froxHistTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var froxOutTex: texture_storage_3d<rgba16float, write>;

${WGSL_GAME_CLOUD_LIGHTING}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= FROX_W || gid.y >= FROX_H || gid.z >= FROX_D) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(FROX_W), f32(FROX_H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;
  let camPos = params.v0.xyz;
  let rayView = params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov);
  let rd = normalize(rayView);

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;
  let simTime = params.v0.w;

  let froxAlpha = params.v8.w;
  let useTemporal = params.v10.w > 0.5 && froxAlpha < 0.99;

  // Sub-slice temporal Halton/IGN jitter (anti-aliasing) with 2 stratified taps per froxel
  let jPhase = select(0.5, fract(ign(gid.x, gid.y) + f32(params.u0.z & 15u) * 0.61803399), useTemporal);
  let sliceA = f32(gid.z) + 0.25 + (jPhase - 0.5) * 0.36;
  let sliceB = f32(gid.z) + 0.75 + (jPhase - 0.5) * 0.36;
  let zA = froxSliceToZ(sliceA);
  let zB = froxSliceToZ(sliceB);

  var sumScatter = vec3f(0.0);
  var sumSigmaT = 0.0;

  for (var tap = 0; tap < 2; tap++) {
    let zTap = select(zB, zA, (tap == 0));
    let ps = camPos + rayView * zTap;
    if (ps.x > VOL_MIN.x && ps.x < VOL_MAX.x && ps.y > VOL_MIN.y && ps.y < VOL_MAX.y && ps.z > VOL_MIN.z && ps.z < VOL_MAX.z) {
      let vf = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(ps), 0.0);
      let sigmaT = vf.r;
      let emitPow = vf.a;
      if (sigmaT > 0.002 || emitPow > 0.002) {
        let sigmaS = sigmaT * vf.g;
        let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
        let inScatLight = evalBeerPowderMultiOctave(ps, rd, vf.g, sunDir, sunCol, fireOn, simTime, 10);
        sumScatter += emitCol + sigmaS * inScatLight;
        sumSigmaT += sigmaT;
      }
    }
  }

  var currVal = vec4f(sumScatter * 0.5, sumSigmaT * 0.5);

  // Temporal Reprojection & History Blend (world-space reprojection + velocity-clamped blend)
  if (useTemporal) {
    let zMid = froxSliceToZ(f32(gid.z) + 0.5);
    let pMid = camPos + rayView * zMid;
    let relPrev = pMid - params.v8.xyz;
    let prevZ = dot(relPrev, params.v9.xyz);
    let prevAspect = max(0.1, params.v9.w);
    let prevTan = max(0.05, params.v11.w);
    if (prevZ > FROX_Z_NEAR && prevZ < FROX_Z_FAR) {
      let prevNdcX = dot(relPrev, params.v10.xyz) / (prevZ * prevAspect * prevTan);
      let prevNdcY = dot(relPrev, params.v11.xyz) / (prevZ * prevTan);
      let prevU = prevNdcX * 0.5 + 0.5;
      let prevV = 0.5 - prevNdcY * 0.5;
      let prevW = froxZToW(prevZ);
      if (prevU > 0.001 && prevU < 0.999 && prevV > 0.001 && prevV < 0.999) {
        let histVal = textureSampleLevel(froxHistTex, linSamp, vec3f(prevU, prevV, prevW), 0.0);
        // Temporal blend (clamps extreme fire spikes to avoid runaway)
        let maxBound = max(currVal * 2.2 + vec4f(0.15, 0.15, 0.15, 0.25), vec4f(0.25));
        let clampedHist = clamp(histVal, vec4f(0.0), maxBound);
        currVal = mix(clampedHist, currVal, froxAlpha);
      }
    }
  }

  textureStore(froxOutTex, vec3i(gid), currVal);
}
`;

// ============================================================================
// Method 3b: csFroxelIntegrate — Front-to-Back Analytical Froxel Ray Integration
// ============================================================================
export const SHADER_FROXEL_INTEGRATE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var froxScatTex: texture_3d<f32>;
@group(0) @binding(2) var froxIntegOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= FROX_W || gid.y >= FROX_H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(FROX_W), f32(FROX_H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rayView = params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w);
  let rayLenPerZ = length(rayView);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var prevZ = FROX_Z_NEAR;

  for (var fz = 0u; fz < FROX_D; fz++) {
    let nextZ = froxSliceToZ(f32(fz + 1u));
    let ds = (nextZ - prevZ) * rayLenPerZ;
    prevZ = nextZ;

    let smp = textureLoad(froxScatTex, vec3i(i32(gid.x), i32(gid.y), i32(fz)), 0);
    let sigmaT = max(0.0, smp.a);
    let integ = stepIntegFactor(sigmaT, ds);
    accRad += trans * smp.rgb * integ;
    trans *= exp(-sigmaT * ds);

    textureStore(froxIntegOut, vec3i(i32(gid.x), i32(gid.y), i32(fz)), vec4f(accRad, trans));
  }
}
`;

// ============================================================================
// Method 3c: csFroxelComposite — Fullscreen Depth-Aware Froxel Lookup + Terrain
// ============================================================================
export const SHADER_FROXEL_COMPOSITE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var froxIntegTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var hdrOut: texture_storage_2d<rgba16float, write>;

${WGSL_GAME_CLOUD_LIGHTING}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;
  let simTime = params.v0.w;

  let tTerr = intersectTerrain(ro, rd, 180.0);
  let hasTerr = (tTerr > 0.0);

  var bgCol = skyRadiance(rd, sunDir);
  if (hasTerr) {
    let pHit = ro + rd * tTerr;
    bgCol = shadeTerrainGame(pHit, rd, tTerr, sunDir, sunCol, fireOn, simTime);
  }

  // Exact depth-aware froxel lookup aligned to slice end boundaries
  let cosView = max(0.1, dot(rd, params.v1.xyz));
  let zHit = select(FROX_Z_FAR, min(FROX_Z_FAR, tTerr * cosView), hasTerr);
  let wNorm = froxZToW(zHit);
  let sliceCoord = wNorm * f32(FROX_D);

  var froxVal = vec4f(0.0, 0.0, 0.0, 1.0);
  if (sliceCoord <= 1.0) {
    let firstSlice = textureSampleLevel(froxIntegTex, linSamp, vec3f(uv.x, uv.y, 0.5 / f32(FROX_D)), 0.0);
    froxVal = mix(vec4f(0.0, 0.0, 0.0, 1.0), firstSlice, clamp(sliceCoord, 0.0, 1.0));
  } else {
    let wTex = clamp((sliceCoord - 0.5) / f32(FROX_D), 0.5 / f32(FROX_D), (f32(FROX_D) - 0.5) / f32(FROX_D));
    froxVal = textureSampleLevel(froxIntegTex, linSamp, vec3f(uv.x, uv.y, wTex), 0.0);
  }

  let finalRad = froxVal.rgb + clamp(froxVal.a, 0.0, 1.0) * bgCol;
  textureStore(hdrOut, vec2i(gid.xy), vec4f(finalRad, 1.0));
}
`;

// ============================================================================
// Method 5: csSingleScatter — Lower-Bound 1st-Order Single-Scattering Raymarch
// ============================================================================
export const SHADER_SINGLE_SCATTER = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var hdrOut: texture_storage_2d<rgba16float, write>;

fn marchShadowInline(pStart: vec3f, dir: vec3f, nSteps: i32) -> f32 {
  let hit = intersectBox(pStart, dir, VOL_MIN, VOL_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.05) { return 1.0; }
  let span = tEnd - tStart;
  var tau = 0.0;
  var prevS = 0.0;
  for (var i = 1; i <= nSteps; i++) {
    let frac = f32(i) / f32(nSteps);
    let s = span * (frac * frac * 0.75 + frac * 0.25);
    let dt = s - prevS;
    let p = pStart + dir * (tStart + prevS + 0.5 * dt);
    let sig = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0).r;
    tau += sig * dt;
    prevS = s;
    if (tau > 8.0) { break; }
  }
  return exp(-tau);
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

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;

  let tTerr = intersectTerrain(ro, rd, 180.0);
  let hasTerr = (tTerr > 0.0);
  let tLimit = select(180.0, tTerr, hasTerr);

  let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
  let tVolStart = max(0.02, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let skyZenith = skyRadiance(vec3f(0.0, 0.85, 0.2), sunDir);
    let jitter = ign(gid.x, gid.y);
    let dt = 0.52;
    var t = tVolStart + jitter * dt;

    for (var i = 0; i < 192; i++) {
      if (t >= tVolEnd || trans < 0.004) { break; }
      let ps = ro + rd * t;
      let uvw = worldToVolUVW(ps);
      let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
      let sigmaT = vf.r;
      let emitPow = vf.a;

      if (sigmaT > 0.002 || emitPow > 0.002) {
        let sigmaS = sigmaT * vf.g;
        let tSun = marchShadowInline(ps, sunDir, 12);
        let tSkyUp = marchShadowInline(ps, vec3f(0.0, 1.0, 0.0), 5);
        let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));

        let src = emitCol + sigmaS * (sunCol * tSun * phaseSun + skyZenith * tSkyUp * 0.25);
        let integ = stepIntegFactor(sigmaT, dt);
        accRad += trans * src * integ;
        trans *= exp(-sigmaT * dt);
      }
      t += dt;
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasTerr && trans > 0.004) {
    let pHit = ro + rd * tTerr;
    let nrm = terrainNormal(pHit.xz);
    let mat = terrainMaterial(pHit, nrm, fireOn);
    let ndl = max(0.0, dot(nrm, sunDir));
    var tSunTerr = 0.0;
    if (ndl > 0.0) {
      tSunTerr = terrainSunSelfShadow(pHit + nrm * 0.12, sunDir) * marchShadowInline(pHit + nrm * 0.12, sunDir, 12);
    }
    let directTerr = (mat.rgb * (1.0 / PI)) * sunCol * ndl * tSunTerr;
    let skyAmb = mat.rgb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.4)), sunDir) * 0.55;
    let emitTerr = select(vec3f(0.0), blackbodyRGB(0.68) * mat.a, (mat.a > 1e-4));
    let fogF = 1.0 - exp(-tTerr * 0.0042);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.06, rd.y + 0.08), rd.z)), sunDir) * 0.72;
    bgCol = mix(directTerr + skyAmb + emitTerr, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
}
`;

// ============================================================================
// Method 4 & GT: csVolPathTrace — Unbiased Multi-Bounce HG Volumetric PT
// ============================================================================
export const SHADER_VOL_PT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> dilatedMask: array<vec2u>;
@group(0) @binding(4) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var guideOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> gtAccumA: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> gtAccumB: array<vec4f>;

fn ratioTrackSun(pStart: vec3f, sunDir: vec3f, rngState: ptr<function, u32>) -> f32 {
  let hit = intersectBox(pStart, sunDir, VOL_MIN, VOL_MAX);
  let tStart = max(0.005, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.01) { return 1.0; }

  var t = tStart;
  var tr = 1.0;
  let invRd = safeInvDir(sunDir);
  var cell = clamp(vec3i(floor(pStart + sunDir * t - VOL_MIN)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 320; iter++) {
    if (t >= tEnd || tr < 1e-4 || outsideGrid(cell)) { break; }
    let b = vec3u(cell) >> vec3u(2u);

    if (!brickNonEmpty(b.x, b.y, b.z, &dilatedMask)) {
      let g = stepOutOf(vec3i(b) * 4, 4, pStart, sunDir, invRd, VOL_MIN, vec3f(1.0));
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pStart, sunDir, invRd, VOL_MIN, vec3f(1.0));
    if (!brickBitTest(cell, &dilatedMask)) {
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }

    let u = max(1e-6, 1.0 - rngNext(rngState));
    let dt = -log(u) / SIGMA_MAJ;
    let tCellEnd = min(tEnd, g.tExit);

    if (t + dt >= tCellEnd) {
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    t += dt;
    let p = pStart + sunDir * t;
    let sig = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0).r;
    tr *= max(0.0, 1.0 - sig / SIGMA_MAJ);
  }
  return tr;
}

struct TraceResult {
  rad: vec3f,
  guideDepth: f32,
  guideTrans: f32,
  guideTerr: f32,
  guideFire: f32,
};

fn traceVolPath(roIn: vec3f, rdIn: vec3f, maxBounces: u32, rngState: ptr<function, u32>) -> TraceResult {
  var ro = roIn;
  var rd = rdIn;
  var throughput = vec3f(1.0);
  var accRad = vec3f(0.0);

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let fireOn = params.v4.w;

  var gDepth = 80.0;
  var gTrans = 1.0;
  var gTerr = 0.0;
  var gFire = 0.0;
  var recordedPrimary = false;

  for (var bounce = 0u; bounce <= maxBounces; bounce++) {
    let tTerr = intersectTerrain(ro, rd, 180.0);
    let hasTerr = (tTerr > 0.0);
    let tLimit = select(180.0, tTerr, hasTerr);

    let boxHit = intersectBox(ro, rd, VOL_MIN, VOL_MAX);
    let tVolStart = max(0.01, boxHit.x);
    let tVolEnd = min(tLimit, boxHit.y);

    var scattered = false;
    var hitPos = vec3f(0.0);
    var hitAlbedo = 0.0;

    if (tVolEnd > tVolStart) {
      let invRd = safeInvDir(rd);
      var t = tVolStart;
      var cell = clamp(vec3i(floor(ro + rd * tVolStart - VOL_MIN)), vec3i(0), vec3i(63, 31, 63));

      for (var iter = 0; iter < 512; iter++) {
        if (t >= tVolEnd || outsideGrid(cell)) { break; }
        let b = vec3u(cell) >> vec3u(2u);

        if (!brickNonEmpty(b.x, b.y, b.z, &dilatedMask)) {
          let g = stepOutOf(vec3i(b) * 4, 4, ro, rd, invRd, VOL_MIN, vec3f(1.0));
          t = max(t, g.tExit);
          cell = g.cell;
          continue;
        }
        let g = stepOutOf(cell, 1, ro, rd, invRd, VOL_MIN, vec3f(1.0));
        if (!brickBitTest(cell, &dilatedMask)) {
          t = max(t, g.tExit);
          cell = g.cell;
          continue;
        }

        let tCellEnd = min(tVolEnd, g.tExit);

        let uStep = max(1e-6, 1.0 - rngNext(rngState));
        let dt = -log(uStep) / SIGMA_MAJ;
        if (t + dt >= tCellEnd) {
          t = max(t, g.tExit);
          cell = g.cell;
          continue;
        }
        t += dt;
        let p = ro + rd * t;
        let vf = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0);

        if (vf.a > 1e-4) {
          let emitCol = blackbodyRGB(vf.b) * vf.a;
          accRad += throughput * (emitCol / SIGMA_MAJ);
          if (bounce == 0u) { gFire = 1.0; }
        }

        let uColl = rngNext(rngState);
        if (uColl * SIGMA_MAJ < vf.r) {
          scattered = true;
          hitPos = p;
          hitAlbedo = vf.g;
          if (!recordedPrimary) {
            gDepth = min(80.0, t);
            gTrans = 0.0;
            recordedPrimary = true;
          }
          break;
        }
      }
    }

    if (scattered) {
      let tSun = ratioTrackSun(hitPos, sunDir, rngState);
      if (tSun > 1e-4) {
        let pSun = phaseHG(dot(sunDir, rd), HG_G);
        accRad += throughput * hitAlbedo * sunCol * tSun * pSun;
      }

      if (bounce == maxBounces) { break; }
      throughput *= hitAlbedo;

      if (bounce >= 3u) {
        let pSurv = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.96);
        if (rngNext(rngState) > pSurv) { break; }
        throughput /= pSurv;
      }

      let u1 = rngNext(rngState);
      let u2 = rngNext(rngState);
      ro = hitPos;
      rd = sampleHG(rd, HG_G, u1, u2);
      continue;
    }

    if (hasTerr) {
      let pHit = ro + rd * tTerr;
      let nrm = terrainNormal(pHit.xz);
      let mat = terrainMaterial(pHit, nrm, fireOn);
      if (!recordedPrimary) {
        gDepth = min(80.0, tTerr);
        gTerr = 1.0;
        recordedPrimary = true;
      }

      let fogF = select(0.0, 1.0 - exp(-tTerr * 0.0042), (bounce == 0u));
      let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.06, rd.y + 0.08), rd.z)), sunDir) * 0.72;
      if (fogF > 0.0) {
        accRad += throughput * hazeCol * fogF;
        throughput *= (1.0 - fogF);
      }

      if (mat.a > 1e-4) {
        accRad += throughput * blackbodyRGB(0.68) * mat.a;
      }
      let ndl = max(0.0, dot(nrm, sunDir));
      if (ndl > 0.0) {
        let selfSh = terrainSunSelfShadow(pHit + nrm * 0.12, sunDir);
        if (selfSh > 1e-3) {
          let tSunT = selfSh * ratioTrackSun(pHit + nrm * 0.12, sunDir, rngState);
          accRad += throughput * (mat.rgb * (1.0 / PI)) * sunCol * ndl * tSunT;
        }
      }
      if (bounce == maxBounces) { break; }
      throughput *= mat.rgb;
      if (bounce >= 2u) {
        let pSurv = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.92);
        if (rngNext(rngState) > pSurv) { break; }
        throughput /= pSurv;
      }
      ro = pHit + nrm * 0.12;
      rd = sampleCosineHemisphere(nrm, rngNext(rngState), rngNext(rngState));
      continue;
    }

    accRad += throughput * skyRadiance(rd, sunDir);
    break;
  }

  return TraceResult(accRad, gDepth / 80.0, gTrans, gTerr, gFire);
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
  let seedBase = pcgHash((gid.x * 1973u) ^ (gid.y * 9277u) ^ (params.u0.z * 26699u + gtPassIdx * 7919u + 911u));
  var rngState = seedBase;

  let ro = params.v0.xyz;
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;

  var sumRad = vec3f(0.0);
  var sumGuide = vec4f(0.0);

  for (var s = 0u; s < spp; s++) {
    var jx = 0.5;
    var jy = 0.5;
    if (isGtAccum) {
      let sampleGlob = gtPassIdx * spp + s;
      jx = fract(0.5 + f32(sampleGlob) * 0.7548776662);
      jy = fract(0.5 + f32(sampleGlob) * 0.5698402910);
    } else {
      jx = rngNext(&rngState);
      jy = rngNext(&rngState);
    }
    let uv = (vec2f(gid.xy) + vec2f(jx, jy)) / vec2f(f32(W), f32(H));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov));

    let res = traceVolPath(ro, rd, maxBounces, &rngState);
    let safeRad = select(vec3f(0.0), res.rad, (all(res.rad >= vec3f(0.0)) && all(res.rad < vec3f(1e5))));
    sumRad += safeRad;
    sumGuide += vec4f(res.guideDepth, res.guideTrans, res.guideTerr, res.guideFire);
  }

  let invSpp = 1.0 / f32(max(1u, spp));
  let meanRad = sumRad * invSpp;
  let meanGuide = sumGuide * invSpp;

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
    textureStore(guideOut, vec2i(gid.xy), meanGuide);
  } else {
    textureStore(hdrOut, vec2i(gid.xy), vec4f(meanRad, 1.0));
    textureStore(guideOut, vec2i(gid.xy), meanGuide);
  }
}
`;

// ============================================================================
// Method 4b: csPtTemporalEma — Variance-Clamped Temporal EMA for Vol PT 8-spp
// ============================================================================
export const SHADER_PT_TEMPORAL_EMA = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var currTex: texture_2d<f32>;
@group(0) @binding(2) var prevTex: texture_2d<f32>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = i32(params.u0.x);
  let H = i32(params.u0.y);
  if (i32(gid.x) >= W || i32(gid.y) >= H) { return; }

  let p = vec2i(gid.xy);
  let curr = textureLoad(currTex, p, 0).rgb;
  let alpha = params.v7.w;

  if (alpha >= 0.99 || params.u3.z == 0u) {
    textureStore(outTex, p, vec4f(curr, 1.0));
    return;
  }

  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let q = clamp(p + vec2i(dx, dy), vec2i(0), vec2i(W - 1, H - 1));
      let c = textureLoad(currTex, q, 0).rgb;
      m1 += c;
      m2 += c * c;
    }
  }
  let mean = m1 * (1.0 / 9.0);
  let variance = max(vec3f(0.0), m2 * (1.0 / 9.0) - mean * mean);
  let sigma = sqrt(variance);
  let cMin = max(vec3f(0.0), mean - sigma * 1.45);
  let cMax = mean + sigma * 1.45;

  let prev = clamp(textureLoad(prevTex, p, 0).rgb, cMin, cMax);
  textureStore(outTex, p, vec4f(mix(prev, curr, alpha), 1.0));
}
`;

// ============================================================================
// Method 4c: csAtrousDenoise — 3-Pass Edge-Aware A-Trous Wavelet Denoiser
// ============================================================================
export const SHADER_ATROUS_DENOISE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var inTex: texture_2d<f32>;
@group(0) @binding(2) var guideTex: texture_2d<f32>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = i32(params.u0.x);
  let H = i32(params.u0.y);
  if (i32(gid.x) >= W || i32(gid.y) >= H) { return; }

  let p = vec2i(gid.xy);
  let stepSz = i32(params.u0.w);
  let c0 = textureLoad(inTex, p, 0).rgb;
  let g0 = textureLoad(guideTex, p, 0);
  let tm0 = acesTonemap(c0 * params.v3.w);

  var k = array<f32, 3>(0.375, 0.25, 0.0625);
  var sumCol = vec3f(0.0);
  var sumW = 0.0;

  var lumM1 = 0.0;
  var lumM2 = 0.0;
  for (var vy = -1; vy <= 1; vy++) {
    for (var vx = -1; vx <= 1; vx++) {
      let qv = clamp(p + vec2i(vx, vy), vec2i(0), vec2i(W - 1, H - 1));
      let lv = dot(acesTonemap(textureLoad(inTex, qv, 0).rgb * params.v3.w), vec3f(0.299, 0.587, 0.114));
      lumM1 += lv;
      lumM2 += lv * lv;
    }
  }
  let localVar = max(0.002, lumM2 / 9.0 - (lumM1 / 9.0) * (lumM1 / 9.0));
  let phiCol = max(0.08, sqrt(localVar) * 2.2);

  for (var dy = -2; dy <= 2; dy++) {
    let wy = k[abs(dy)];
    for (var dx = -2; dx <= 2; dx++) {
      let wx = k[abs(dx)];
      let q = clamp(p + vec2i(dx * stepSz, dy * stepSz), vec2i(0), vec2i(W - 1, H - 1));
      let cq = textureLoad(inTex, q, 0).rgb;
      let gq = textureLoad(guideTex, q, 0);
      let tmq = acesTonemap(cq * params.v3.w);

      let dCol = length(tm0 - tmq) / phiCol;
      let dDepth = abs(g0.x - gq.x) * 14.0;
      let dTrans = abs(g0.y - gq.y) * 5.0;
      let dTerr = abs(g0.z - gq.z) * 18.0;
      let dFire = abs(g0.w - gq.w) * 4.5;

      let w = wx * wy * exp(-(dCol * dCol * 0.65 + dDepth + dTrans + dTerr + dFire));
      sumCol += cq * w;
      sumW += w;
    }
  }
  textureStore(outTex, p, vec4f(sumCol / max(1e-5, sumW), 1.0));
}
`;

// ============================================================================
// Present Render Pass: ACES Filmic Tonemap + Split-Screen + Error Heatmap (x5)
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
  var outV: VSOut;
  outV.pos = vec4f(pts[vid], 0.0, 1.0);
  outV.uv = vec2f(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5);
  return outV;
}

fn turboHeat(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3f(0.06, 0.08, 0.24);
  let c1 = vec3f(0.08, 0.55, 0.85);
  let c2 = vec3f(0.28, 0.90, 0.42);
  let c3 = vec3f(0.98, 0.82, 0.12);
  let c4 = vec3f(0.95, 0.16, 0.08);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

@fragment
fn fsMain(inV: VSOut) -> @location(0) vec4f {
  let expo = params.v3.w;
  let splitX = params.v7.z;
  let mode = params.u3.w;

  let hdrL = textureSampleLevel(leftTex, linSamp, inV.uv, 0.0).rgb;
  let srgbL = linearToSrgb(acesTonemap(hdrL * expo));

  if (mode == 0u) {
    return vec4f(srgbL, 1.0);
  }

  let hdrR = textureSampleLevel(rightTex, linSamp, inV.uv, 0.0).rgb;
  let srgbR = linearToSrgb(acesTonemap(hdrR * expo));

  if (mode == 2u) {
    let diff = length(srgbL - srgbR) * (1.0 / 1.7320508);
    return vec4f(turboHeat(diff * 5.0), 1.0);
  }

  let pxDist = abs(inV.uv.x - splitX) * f32(params.u0.x);
  if (pxDist < 1.2) {
    return vec4f(0.95, 0.98, 0.96, 1.0);
  }
  return vec4f(select(srgbR, srgbL, (inV.uv.x < splitX)), 1.0);
}
`;

// ============================================================================
// Readback helper shader: Copy 2D rgba16float texture to storage buffer (vec4f)
// ============================================================================
export const SHADER_COPY_TEX_TO_BUF = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dstBuf: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(srcTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let idx = gid.x + gid.y * dims.x;
  dstBuf[idx] = textureLoad(srcTex, vec2i(gid.xy), 0);
}
`;
