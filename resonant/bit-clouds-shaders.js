// Frontier 2A: Real-Time Multi-Bounce Heterogeneous Volumetric Clouds, Smoke & Fire
// 16 KB 64-Bit Brick Occupancy Bitfield + 4-Level 6-Face rgba16float Directional Radiance Mip Pyramid
// Competing baselines: Single-Scattering Raymarch, 8-spp Vol PT, 8-spp Vol PT + 3-Pass A-Trous/EMA Denoise,
// 32-spp Vol PT, and 256-spp Converged Multi-Bounce Henyey-Greenstein Volumetric Path-Traced Ground Truth.

export const VOL_W = 128;
export const VOL_H = 64;
export const VOL_D = 128;

export const MIP0_W = 64;
export const MIP0_H = 32;
export const MIP0_D = 64;

export const BRICK_W = 16; // 16x8x16 = 2,048 bricks * 8 B (vec2u) = 16,384 B = 16 KB exact!
export const BRICK_H = 8;
export const BRICK_D = 16;
export const NUM_BRICKS = BRICK_W * BRICK_H * BRICK_D; // 2048

export const COARSE_W = 4; // 4x2x4 = 32 coarse vec2u = 256 B exact!
export const COARSE_H = 2;
export const COARSE_D = 4;
export const NUM_COARSE = COARSE_W * COARSE_H * COARSE_D; // 32

export const VOL_MIN = [-32.0, 0.0, -32.0];
export const VOL_MAX = [32.0, 32.0, 32.0];
export const HG_G = 0.65;
export const SIGMA_MAJ = 4.2;

// Exact cube-face solid-angle-integrated Henyey-Greenstein phase weights for g = 0.65:
// Sum = 0.671710 + 4 * 0.075965 + 0.024430 = 1.000000
export const HG_W_FWD = 0.671710;
export const HG_W_SIDE = 0.075965;
export const HG_W_BACK = 0.024430;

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
      // Faces: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
      integrals[0] += phg(( 1.0 * dx + u * dy + v * dz) * invR) * dOmega;
      integrals[1] += phg((-1.0 * dx + u * dy + v * dz) * invR) * dOmega;
      integrals[2] += phg(( u * dx + 1.0 * dy + v * dz) * invR) * dOmega;
      integrals[3] += phg(( u * dx - 1.0 * dy + v * dz) * invR) * dOmega;
      integrals[4] += phg(( u * dx + v * dy + 1.0 * dz) * invR) * dOmega;
      integrals[5] += phg(( u * dx + v * dy - 1.0 * dz) * invR) * dOmega;
    }
  }
  const sum = integrals.reduce((a, b) => a + b, 0);
  // Convert integrated solid-angle probability into average phase density (divide by 4pi/6)
  const scale = 6.0 / (4.0 * Math.PI * Math.max(1e-6, sum));
  return integrals.map(v => v * scale);
}

// ============================================================================
// Shared WGSL Core: Uniforms, Math, HG Phase, Blackbody, Sky, Canyon Terrain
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

const HG_W_FWD: f32 = 0.671710;
const HG_W_SIDE: f32 = 0.075965;
const HG_W_BACK: f32 = 0.024430;

// Exact Voronoi solid-angle-integrated 14-cone (6 cardinal + 8 diagonal) HG weights for g = 0.65:
// Sum = 0.445364 + 4*0.096635 + 4*0.024972 + 4*0.014840 + 0.008848 = 1.000000
const HG14_CARD_FWD:  f32 = 0.445364;
const HG14_DIAG_FWD:  f32 = 0.096635;
const HG14_CARD_SIDE: f32 = 0.024972;
const HG14_DIAG_BACK: f32 = 0.014840;
const HG14_CARD_BACK: f32 = 0.008848;

struct Params {
  v0: vec4f, // camPos.xyz, simTime
  v1: vec4f, // camFwd.xyz, tanHalfFov
  v2: vec4f, // camRight.xyz, aspect
  v3: vec4f, // camUp.xyz, exposure
  v4: vec4f, // sunDir.xyz, fireOn
  v5: vec4f, // sunCol.xyz, multiBounceOn
  v6: vec4f, // sunFaceP0..P3 (+X,-X,+Y,-Y)
  v7: vec4f, // sunFaceP4, sunFaceP5, splitPos, emaAlpha
  u0: vec4u, // width, height, frameIdx, passIdx
  u1: vec4u, // spp, maxBounces, faceGroup, modeFlags
  u2: vec4u, // mipSrcW, mipSrcH, mipSrcD, mipDstLevel
  u3: vec4u, // gtPassIdx, gtTotalPasses, ptUseEma, viewModeId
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

fn blackbodyRGB(temp: f32) -> vec3f {
  // Smooth physical blackbody-inspired volcanic magma & explosion fire ramp (T in [0,1])
  let t = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.55, 0.045, 0.004); // deep crimson ember
  let c1 = vec3f(1.15, 0.24,  0.018); // incandescent magma orange
  let c2 = vec3f(1.55, 0.72,  0.11);  // bright gold fire
  let c3 = vec3f(1.95, 1.58,  0.92);  // white-hot thermal core
  if (t < 0.35) {
    return mix(c0, c1, t / 0.35);
  }
  if (t < 0.72) {
    return mix(c1, c2, (t - 0.35) / 0.37);
  }
  return mix(c2, c3, (t - 0.72) / 0.28);
}

fn stepIntegFactor(sigmaT: f32, dt: f32) -> f32 {
  let tau = sigmaT * dt;
  if (tau < 1e-4) {
    return dt * (1.0 - 0.5 * tau + tau * tau * (1.0 / 6.0));
  }
  return (1.0 - exp(-tau)) / sigmaT;
}

fn intersectBox(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
  let invD = 1.0 / select(rd, vec3f(1e-7), (abs(rd) < vec3f(1e-7)));
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tFar  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2f(tNear, tFar);
}

fn skyRadiance(rd: vec3f, sunDir: vec3f) -> vec3f {
  // Twilight-sunlit volcanic canyon sky dome (continuous atmospheric sky; no delta sun disk)
  let up = clamp(rd.y, -0.2, 1.0);
  let sunElev = clamp(sunDir.y, 0.05, 1.0);
  let twilight = clamp(1.0 - sunElev * 1.35, 0.0, 1.0);
  let zenithCol = mix(vec3f(0.11, 0.26, 0.62), vec3f(0.055, 0.11, 0.30), twilight);
  let horizonCol = mix(vec3f(0.55, 0.68, 0.88), vec3f(0.92, 0.44, 0.22), twilight);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.4);
  var col = mix(zenithCol, horizonCol, tSky);

  // Subtle broad Mie atmospheric glow around sun (smooth, non-delta so NEE never double-counts)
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
// Procedural Volcanic Canyon Terrain (shared identically by all methods)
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
  // Dramatic volcanic canyon: central caldera valley around (0,0), terraced red-basalt mesas on flanks
  let x = xz.x;
  let z = xz.y;
  let rCaldera = length(xz * vec2f(1.0, 0.92));
  let canyonCurve = sin(z * 0.045) * 4.2;
  let dx = abs(x - canyonCurve);

  // Canyon walls rise away from central chasm
  let wallRamp = smoothstep(8.5, 29.0, dx);
  let backRidge = smoothstep(16.0, 44.0, z) * 4.2;
  let n1 = noise2D(xz * 0.055) * 3.8 + noise2D(xz * 0.14 + vec2f(7.3, 2.1)) * 1.4;
  let n2 = noise2D(xz * 0.32 + vec2f(13.7, 5.4)) * 0.45;

  // Terraced mesa steps
  let rawWall = wallRamp * (6.2 + n1) + backRidge;
  let terraced = floor(rawWall * 0.50) / 0.50 + smoothstep(0.10, 0.90, fract(rawWall * 0.50)) / 0.50;
  let wallH = mix(rawWall, terraced, 0.28);

  // Caldera crater rim & inner vent depression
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
  // Returns rgb = diffuse albedo, a = subtle caldera lava crack emission
  let strata = sin(p.y * 2.1 + noise2D(p.xz * 0.16) * 2.4) * 0.5 + 0.5;
  let rockLow = vec3f(0.14, 0.12, 0.11);   // dark volcanic basalt
  let rockMid = vec3f(0.36, 0.20, 0.13);   // iron-rich canyon ochre
  let rockTop = vec3f(0.46, 0.32, 0.22);   // dusty mesa sandstone
  let hFactor = smoothstep(-0.5, 5.5, p.y);
  var alb = mix(rockLow, mix(rockMid, rockTop, strata), hFactor);
  let slope = clamp(1.0 - nrm.y, 0.0, 1.0);
  alb = mix(alb, vec3f(0.24, 0.15, 0.11), slope * 0.55);

  // Glowing caldera vent magma cracks near (0,0) when fireOn > 0.5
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
  // Conservative heightfield raymarch for terraced canyon terrain (max height <= 18.0)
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

fn brickNonEmpty(bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = bx + by * 16u + bz * 128u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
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
// Pass 1: csVolGenerate — Live Animated 3D Heterogeneous Clouds + Ash Plume + Fire Core
// Writes 128x64x128 volFieldTex (rgba16float) + builds 16 KB 64-bit brickMask!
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
  // Fast crisp billow ridge noise (abs-folded multi-frequency 3D noise)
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

  // World position of voxel center in [-32,32] x [0,32] x [-32,32]
  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * 0.5;

  // Soft box-margin fade so volume cleanly reaches zero inside [VOL_MIN, VOL_MAX]
  let edgeDist = min(p - VOL_MIN, VOL_MAX - p);
  let boxFade = smoothstep(0.5, 2.2, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));

  var sigmaCloud = 0.0;
  var sigmaSmoke = 0.0;
  var fireTemp = 0.0;
  var fireEmit = 0.0;

  // ------------------------------------------------------------------
  // 1. Towering Sunlit Cumulus Cloud Bank (omega_0 = 0.96, deep tau = 8..25)
  // ------------------------------------------------------------------
  if (p.y > 10.5 && p.y < 30.8) {
    let drift = vec3f(simTime * 0.72, 0.0, simTime * 0.28);
    let q = p - drift;

    // Sculpted towering cumulus turrets & overhanging cloud deck above canyon & plume
    let c1 = length((p - vec3f(-14.5, 19.8,  5.5)) / vec3f(12.5, 8.8, 12.0));
    let c2 = length((p - vec3f( 14.0, 20.6,  4.0)) / vec3f(13.5, 9.2, 12.5));
    let c3 = length((p - vec3f(  0.5, 22.8, 10.0)) / vec3f(15.5, 7.6, 11.5));
    let c4 = length((p - vec3f( -1.0, 18.6, -2.5)) / vec3f(10.5, 5.2,  8.0)); // overhanging belly lit by fire!
    let c5 = length((p - vec3f( -7.0, 24.5,  2.5)) / vec3f( 8.5, 6.2,  8.0)); // high sunlit cumulus turret
    let c6 = length((p - vec3f(  9.5, 24.8,  7.5)) / vec3f( 9.0, 6.4,  8.5)); // second high turret
    let minEll = min(min(min(c1, c2), min(c3, c4)), min(c5, c6));

    // Flat cumulus base, billowing cauliflower tops
    let baseCut = smoothstep(11.4, 14.0, p.y) * smoothstep(30.4, 26.5, p.y);
    let baseShape = (1.0 - smoothstep(0.40, 1.15, minEll)) * baseCut;
    if (baseShape > 0.01) {
      let nMacro = fbm3(q * 0.105 + vec3f(1.3, 0.4, 2.7));
      let nBillow = billowWorleyApprox(q * 0.24 - vec3f(0.0, simTime * 0.14, 0.0));
      let nFine = billowWorleyApprox(q * 0.46 + vec3f(4.2, 1.9, 6.1));
      let erode = nMacro * 0.50 + nBillow * 0.34 + nFine * 0.16;
      let dRaw = baseShape - (1.0 - erode) * 0.60;
      sigmaCloud = clamp(dRaw * 3.10, 0.0, 2.15) * boxFade;
    }
  }

  // ------------------------------------------------------------------
  // 2. Billowing Dark Volcanic Ash / Rising Smoke Plume (omega_0 = 0.45)
  // ------------------------------------------------------------------
  let plumeHeight = clamp(p.y / 19.5, 0.0, 1.2);
  // Plume rises from (0, 0.5, 0) and bends gently downwind (+x, +z) into the cumulus underside
  let spineX = 1.6 * plumeHeight * plumeHeight + sin(p.y * 0.24 - simTime * 1.1) * 0.75 * plumeHeight;
  let spineZ = 1.8 * plumeHeight * plumeHeight + cos(p.y * 0.21 - simTime * 0.9) * 0.65 * plumeHeight;
  let relPlume = vec2f(p.x - spineX, p.z - spineZ);
  let rPlume = length(relPlume);

  // Expanding mushroom column + turbulent cap around y = 13..18
  let baseRadius = 4.6 + plumeHeight * 5.2 + smoothstep(0.55, 0.95, plumeHeight) * 4.2;
  if (p.y > 0.3 && p.y < 21.8 && rPlume < baseRadius + 4.5) {
    // Upward advection + curl-like swirl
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

    // ------------------------------------------------------------------
    // 3. Glowing Fiery Thermal Core & Dynamic Pulsing Magma Pockets
    // ------------------------------------------------------------------
    if (fireOn > 0.5 && p.y < 14.5) {
      let pulse = 0.84 + 0.24 * sin(simTime * 2.3 + p.y * 0.35);
      let coreCenter = vec3f(spineX * 0.6, 4.4 + 0.55 * sin(simTime * 1.4), spineZ * 0.6);
      let dCore = length((p - coreCenter) / vec3f(4.6, 4.2, 4.6));
      let coreNoise = fbm3(vec3f(p.x, p.y - simTime * 3.4, p.z) * 0.28 + vec3f(11.3, 4.1, 8.9));
      let coreFissure = billowWorleyApprox(vec3f(p.x, p.y - simTime * 4.2, p.z) * 0.42);

      // Hot glowing inner throat + incandescent fissures breaking through lower ash
      let coreField = (1.0 - smoothstep(0.18, 1.08, dCore - (coreNoise - 0.48) * 0.52));
      let throatGlow = smoothstep(10.8, 2.2, p.y) * (1.0 - smoothstep(0.25, 0.92, rPlume / (baseRadius * 0.72))) * smoothstep(0.44, 0.82, coreFissure);
      let emberPockets = smoothstep(13.8, 5.2, p.y) * smoothstep(1.0, 0.35, radialDist) * smoothstep(0.66, 0.88, coreNoise * 0.6 + coreFissure * 0.4) * 0.65;

      let rawFire = clamp(max(coreField * 1.15, max(throatGlow * 0.95, emberPockets)), 0.0, 1.0) * smoothstep(0.45, 1.4, p.y);
      if (rawFire > 0.02) {
        fireTemp = clamp(rawFire * 0.88 + coreFissure * 0.22 - p.y * 0.022, 0.05, 1.0);
        // Strong physical radiance emission so internal fire lights dark smoke AND clouds above!
        fireEmit = pow(rawFire, 1.35) * 14.5 * pulse * boxFade;
        // Keep fire core semi-translucent so its glow escapes strongly into surrounding ash & clouds
        sigmaSmoke = mix(sigmaSmoke, min(sigmaSmoke, 0.90), rawFire * 0.72);
      }
    }
  }

  let sigmaT = clamp(sigmaCloud + sigmaSmoke, 0.0, 4.0);
  var albedo = 0.96;
  if (sigmaT > 1e-4) {
    // Cloud: high albedo 0.96; Volcanic ash smoke: absorbing 0.45 (slightly warmer/higher in hot throat)
    let smokeAlb = mix(0.45, 0.62, clamp(fireTemp * 0.7, 0.0, 1.0));
    albedo = (sigmaCloud * 0.96 + sigmaSmoke * smokeAlb) / sigmaT;
  }

  textureStore(volFieldOut, vec3i(gid), vec4f(sigmaT, albedo, fireTemp, fireEmit));

  // Set occupancy bit in 16 KB 64-bit brickMask (16x8x16 vec2u covering 64x32x64 cells)
  // Workgroup (4,4,4) on 128x64x128 maps to a 2x2x2 sub-block inside ONE 4x4x4 brick!
  let occupied = (sigmaT > 0.002) || (fireEmit > 0.002);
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
      // Brick index in 16x8x16: wgid is in 32x16x32, so brick = wgid >> 1
      let b = wgid >> vec3u(1u);
      let bIdx = b.x + b.y * 16u + b.z * 128u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }

      // Also mark 256 B coarse mask (4x2x4 vec2u covering 16x8x16 bricks)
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
// Pass 1b: csDilateMask — Builds 1-cell 26-neighbor dilated 16 KB occupancy mask
// Guarantees 100% unbiased trilinear empty-space skipping for Vol PT AND
// eliminates dark boundary halos on final multi-bounce radiance interpolation!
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

  // Quick check: if this brick AND all 26 neighbor bricks are empty, skip immediately!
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
// Pass 2a: csVolSunTrans — Computes exact 64x32x64 sun transmittance T_sun(x)
// Marches through the 16 KB 64-bit brick occupancy bitmask, skipping empty sky!
// Uses rgba16float (guaranteed storage + hardware trilinear in core WebGPU, 1.0 MB)
// ============================================================================
export const SHADER_VOL_SUN_TRANS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read> coarseMask: array<vec2u>;
@group(0) @binding(5) var sunTransOut: texture_storage_3d<rgba16float, write>;

fn marchSunTransBitmask(pStart: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pStart, sunDir, VOL_MIN, VOL_MAX);
  let tEnd = hit.y;
  if (tEnd <= 0.05) { return 1.0; }

  // 3D DDA over 64x32x64 cells (1.0 world unit each) with 4x4x4 brick skip!
  var t = 0.05;
  var tau = 0.0;
  let invRd = 1.0 / select(sunDir, vec3f(1e-7), (abs(sunDir) < vec3f(1e-7)));

  for (var iter = 0; iter < 96; iter++) {
    if (t >= tEnd || tau > 9.5) { break; }
    let pos = pStart + sunDir * t;
    let rel = pos - VOL_MIN;
    let cell = vec3i(floor(rel));
    if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) {
      break;
    }
    let bx = u32(cell.x) >> 2u;
    let by = u32(cell.y) >> 2u;
    let bz = u32(cell.z) >> 2u;

    // 1-bit brick skip via 16 KB bitfield (4.0 world units at a time!)
    if (!coarseBrickTest(bx, by, bz, &coarseMask) || !brickNonEmpty(bx, by, bz, &brickMask)) {
      let bMin = VOL_MIN + vec3f(f32(bx * 4u), f32(by * 4u), f32(bz * 4u));
      let bMax = bMin + vec3f(4.0);
      let nextB = vec3f(
        select(bMin.x, bMax.x, (sunDir.x >= 0.0)),
        select(bMin.y, bMax.y, (sunDir.y >= 0.0)),
        select(bMin.z, bMax.z, (sunDir.z >= 0.0))
      );
      let tExitB = (nextB - pStart) * invRd;
      let tNext = min(tExitB.x, min(tExitB.y, tExitB.z));
      t = max(t + 0.15, tNext + 0.02);
      continue;
    }

    // 1-bit cell skip (1.0 world unit)
    let cMin = VOL_MIN + vec3f(cell);
    let cMax = cMin + vec3f(1.0);
    let nextC = vec3f(
      select(cMin.x, cMax.x, (sunDir.x >= 0.0)),
      select(cMin.y, cMax.y, (sunDir.y >= 0.0)),
      select(cMin.z, cMax.z, (sunDir.z >= 0.0))
    );
    let tExitC = (nextC - pStart) * invRd;
    let tCellEnd = min(tEnd, min(tExitC.x, min(tExitC.y, tExitC.z)));

    if (!brickBitTest(cell, &brickMask)) {
      t = max(t + 0.05, tCellEnd + 0.01);
      continue;
    }

    // Occupied 1x1x1 cell: integrate 2 sub-steps (0.5-unit resolution!)
    let segLen = max(0.0, tCellEnd - t);
    let nSub = select(1, 2, (segLen > 0.45));
    let dt = segLen / f32(nSub);
    for (var s = 0; s < nSub; s++) {
      let ps = pStart + sunDir * (t + (f32(s) + 0.5) * dt);
      let uvw = worldToVolUVW(ps);
      let sig = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r;
      tau += sig * dt;
    }
    t = tCellEnd + 0.01;
  }
  return exp(-tau);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  // Compute exact sun transmittance across ALL 64x32x64 cells (empty bricks skip in 1 bit-test!)
  // Eliminates 100% of trilinear shadow bleeding at cloud/smoke boundaries!
  let cell = vec3i(gid);
  let p = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * 1.0;
  let sunDir = params.v4.xyz;
  let tSun = marchSunTransBitmask(p, sunDir);
  textureStore(sunTransOut, cell, vec4f(tSun, 1.0, 0.0, 1.0));
}
`;

// ============================================================================
// Pass 2b: csVolDirectMip0 — Populates Mip 0 (64x32x64) 6-Face Direct Radiance
// Writes 3 faces per dispatch (faceGroup 0 = +X,-X,+Y; faceGroup 1 = -Y,+Z,-Z)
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
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let coord = vec3i(gid);
  if (!brickBitTest(coord, &brickMask)) {
    textureStore(faceOut0, coord, vec4f(0.0));
    textureStore(faceOut1, coord, vec4f(0.0));
    textureStore(faceOut2, coord, vec4f(0.0));
    return;
  }

  // Exact 2x2x2 average of 128x64x128 volume via hardware trilinear at cell center!
  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).r;

  let sigmaT = vf.r;
  let albedo = vf.g;
  let sigmaS = sigmaT * albedo;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));

  // Cell size at Mip 0 is ds = 1.0 world unit
  let alpha0 = 1.0 - exp(-sigmaT * 1.0);
  let integ = stepIntegFactor(sigmaT, 1.0);
  let directBase = sigmaS * params.v5.xyz * tSun;

  var p0: f32;
  var p1: f32;
  var p2: f32;
  if (params.u1.z == 0u) {
    p0 = params.v6.x; // +X
    p1 = params.v6.y; // -X
    p2 = params.v6.z; // +Y
  } else {
    p0 = params.v6.w; // -Y
    p1 = params.v7.x; // +Z
    p2 = params.v7.y; // -Z
  }

  let c0 = (emitCol + directBase * p0) * integ;
  let c1 = (emitCol + directBase * p1) * integ;
  let c2 = (emitCol + directBase * p2) * integ;

  textureStore(faceOut0, coord, vec4f(c0, alpha0));
  textureStore(faceOut1, coord, vec4f(c1, alpha0));
  textureStore(faceOut2, coord, vec4f(c2, alpha0));
}
`;

// ============================================================================
// Pass 3: csVolMipBuild — Transmittance-Preserving Directional Downsampling
// 3 faces per dispatch -> 6 tiny dispatches build Mips 1, 2, 3!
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
  // Exact front-to-back compositing along face propagation axis:
  // faceId: 0:+X (front x=1, back x=0), 1:-X (front x=0, back x=1),
  //         2:+Y (front y=1, back y=0), 3:-Y (front y=0, back y=1),
  //         4:+Z (front z=1, back z=0), 5:-Z (front z=0, back z=1)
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
// Pass 4: csVolMultiBounce — 6-Cone Directional HG Multi-Bounce Scattering
// Reads 6-face 4-level pyramid (sampled textures), skips empty bricks via 16 KB mask!
// modeFlags bit 0 == 0: writes total outgoing (direct + multi-bounce, alpha) for next bounce
// modeFlags bit 0 == 1: final pass — writes pure smooth L_ms_scatter over dilatedMask!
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

fn traceDiagCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, sunDir: vec3f) -> vec3f {
  // 5-step expanding diagonal cone with exact Beer-Lambert self-voxel half-slab attenuation!
  // Starting radius r0 = 0.65 -> tCenters cover [0.65, 25.0] cleanly with zero overlap!
  var tCenters = array<f32, 5>(1.30, 2.85, 5.50, 10.0, 17.8);
  var dts      = array<f32, 5>(1.25, 1.90, 3.30, 5.80, 10.0);
  var mips     = array<f32, 5>(0.15, 0.75, 1.45, 2.20, 3.0);

  let propDir = -coneDir;
  let selfSmp = sampleDirMip(uvwOrigin, propDir, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  for (var s = 0; s < 5; s++) {
    if (trans < 0.02) { break; }
    let p = origin + coneDir * tCenters[s];
    if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) {
      break;
    }
    let uvw = worldToVolUVW(p);
    let mip = mips[s];
    let cellSize = exp2(mip);
    let smp = sampleDirMip(uvw, propDir, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cellSize;
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      let aStep = 1.0 - tStep;
      accRad += trans * smp.rgb * (aStep / aMip);
      trans *= tStep;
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

fn traceAxisCone(origin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32, sunDir: vec3f) -> vec3f {
  // Trace an expanding cone along cardinal direction with exact Beer-Lambert self-voxel half-slab [0, 0.5]!
  // Exact identity: (1 - sqrt(1 - a)) / a == 1 / (1 + sqrt(1 - a)) -> white-furnace exact & zero div-by-zero!
  var tCenters = array<f32, 6>(1.00, 2.20, 4.10, 7.30, 12.7, 21.7);
  var dts      = array<f32, 6>(1.00, 1.40, 2.40, 4.10, 6.80, 11.4);
  var mips     = array<f32, 6>(0.0,  0.25, 0.90, 1.65, 2.35, 3.0);

  let selfSmp = sampleFaceMip(propFaceIdx, uvwOrigin, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  let tHalf = sqrt(max(1e-5, 1.0 - aSelf));
  var accRad = selfSmp.rgb / (1.0 + tHalf);
  var trans = tHalf;

  for (var s = 0; s < 6; s++) {
    if (trans < 0.015) { break; }
    let p = origin + coneDir * tCenters[s];
    if (p.x <= VOL_MIN.x || p.x >= VOL_MAX.x || p.y <= VOL_MIN.y || p.y >= VOL_MAX.y || p.z <= VOL_MIN.z || p.z >= VOL_MAX.z) {
      break;
    }
    let uvw = worldToVolUVW(p);
    let mip = mips[s];
    let cellSize = exp2(mip);
    let smp = sampleFaceMip(propFaceIdx, uvw, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);

    if (aMip > 1e-4) {
      let kappa = dts[s] / cellSize;
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      let aStep = 1.0 - tStep;
      let cStep = smp.rgb * (aStep / aMip);
      accRad += trans * cStep;
      trans *= tStep;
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
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let coord = vec3i(gid);
  let isFinalMs = (params.u1.w & 1u) != 0u;
  let use6Cone = (params.u1.w & 2u) != 0u;

  if (!brickBitTest(coord, &activeMask)) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let origin = VOL_MIN + (vec3f(gid) + vec3f(0.5)) * 1.0;
  let uvwOrigin = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let sunDir = params.v4.xyz;

  // 6 cardinal incoming cones
  let inFromPX = traceAxisCone(origin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u, sunDir); // travels -X
  let inFromNX = traceAxisCone(origin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u, sunDir); // travels +X
  let inFromPY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u, sunDir); // travels -Y
  let inFromNY = traceAxisCone(origin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u, sunDir); // travels +Y
  let inFromPZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u, sunDir); // travels -Z
  let inFromNZ = traceAxisCone(origin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u, sunDir); // travels +Z

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  var ms0: vec3f;
  var ms1: vec3f;
  var ms2: vec3f;
  if (use6Cone) {
    // Fast exact 6-face solid-angle-integrated HG convolution for high-order diffuse bounces (orders 5..11)!
    if (params.u1.z == 0u) {
      ms0 = inFromNX * HG_W_FWD + inFromPX * HG_W_BACK + (sumY + sumZ) * HG_W_SIDE; // +X
      ms1 = inFromPX * HG_W_FWD + inFromNX * HG_W_BACK + (sumY + sumZ) * HG_W_SIDE; // -X
      ms2 = inFromNY * HG_W_FWD + inFromPY * HG_W_BACK + (sumX + sumZ) * HG_W_SIDE; // +Y
    } else {
      ms0 = inFromPY * HG_W_FWD + inFromNY * HG_W_BACK + (sumX + sumZ) * HG_W_SIDE; // -Y
      ms1 = inFromNZ * HG_W_FWD + inFromPZ * HG_W_BACK + (sumX + sumY) * HG_W_SIDE; // +Z
      ms2 = inFromPZ * HG_W_FWD + inFromNZ * HG_W_BACK + (sumX + sumY) * HG_W_SIDE; // -Z
    }
  } else {
    // 8 diagonal incoming cones (eliminating all angular blind spots for early bounces & fire-to-cloud glow!)
    let d = 0.57735027;
    let dPPP = traceDiagCone(origin, uvwOrigin, vec3f( d,  d,  d), sunDir);
    let dPPN = traceDiagCone(origin, uvwOrigin, vec3f( d,  d, -d), sunDir);
    let dPNP = traceDiagCone(origin, uvwOrigin, vec3f( d, -d,  d), sunDir);
    let dPNN = traceDiagCone(origin, uvwOrigin, vec3f( d, -d, -d), sunDir);
    let dNPP = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d,  d), sunDir);
    let dNPN = traceDiagCone(origin, uvwOrigin, vec3f(-d,  d, -d), sunDir);
    let dNNP = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d,  d), sunDir);
    let dNNN = traceDiagCone(origin, uvwOrigin, vec3f(-d, -d, -d), sunDir);

    // Sums of the 4 diagonal cones grouped by incoming propagation sign:
    let diagToPX = dNPP + dNPN + dNNP + dNNN; // coneDir.x < 0 -> travels +X
    let diagToNX = dPPP + dPPN + dPNP + dPNN; // coneDir.x > 0 -> travels -X
    let diagToPY = dPNP + dPNN + dNNP + dNNN; // coneDir.y < 0 -> travels +Y
    let diagToNY = dPPP + dPPN + dNPP + dNPN; // coneDir.y > 0 -> travels -Y
    let diagToPZ = dPPN + dPNN + dNPN + dNNN; // coneDir.z < 0 -> travels +Z
    let diagToNZ = dPPP + dPNP + dNPP + dNNP; // coneDir.z > 0 -> travels -Z

    // Exact energy-conserving 14-cone Voronoi-integrated HG phase convolution:
    if (params.u1.z == 0u) {
      ms0 = inFromNX * HG14_CARD_FWD + inFromPX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToPX * HG14_DIAG_FWD + diagToNX * HG14_DIAG_BACK; // +X
      ms1 = inFromPX * HG14_CARD_FWD + inFromNX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToNX * HG14_DIAG_FWD + diagToPX * HG14_DIAG_BACK; // -X
      ms2 = inFromNY * HG14_CARD_FWD + inFromPY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToPY * HG14_DIAG_FWD + diagToNY * HG14_DIAG_BACK; // +Y
    } else {
      ms0 = inFromPY * HG14_CARD_FWD + inFromNY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToNY * HG14_DIAG_FWD + diagToPY * HG14_DIAG_BACK; // -Y
      ms1 = inFromNZ * HG14_CARD_FWD + inFromPZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToPZ * HG14_DIAG_FWD + diagToNZ * HG14_DIAG_BACK; // +Z
      ms2 = inFromPZ * HG14_CARD_FWD + inFromNZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToNZ * HG14_DIAG_FWD + diagToPZ * HG14_DIAG_BACK; // -Z
    }
  }

  if (isFinalMs) {
    // Final pass: store pure smooth multi-bounce scattered incoming radiance L_ms_scatter!
    // Primary raymarch multiplies by exact high-res 128x64x128 sigma_s(x)!
    textureStore(outFace0, coord, vec4f(ms0, 1.0));
    textureStore(outFace1, coord, vec4f(ms1, 1.0));
    textureStore(outFace2, coord, vec4f(ms2, 1.0));
    return;
  }

  // Intermediate bounce pass: combine Direct (1st-order sun + emission) + Multi-bounce -> outgoing (C, alpha)
  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).r;

  let sigmaT = vf.r;
  let sigmaS = sigmaT * vf.g;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
  let alpha0 = 1.0 - exp(-sigmaT * 1.0);
  let integ = stepIntegFactor(sigmaT, 1.0);
  let directBase = sigmaS * params.v5.xyz * tSun;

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

  let c0 = (emitCol + directBase * p0 + sigmaS * ms0) * integ;
  let c1 = (emitCol + directBase * p1 + sigmaS * ms1) * integ;
  let c2 = (emitCol + directBase * p2 + sigmaS * ms2) * integ;

  textureStore(outFace0, coord, vec4f(c0, alpha0));
  textureStore(outFace1, coord, vec4f(c1, alpha0));
  textureStore(outFace2, coord, vec4f(c2, alpha0));
}
`;

// ============================================================================
// Pass 5: csVolPrimaryMarch — Bit-Mip Multi-Bounce Primary Raymarch (OURS!)
// Exact 64-bit brick DDA skip + high-res 128x64x128 direct sun/emission +
// smooth 6-face directional multi-bounce pyramid + cloud-shadowed canyon terrain!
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
@group(0) @binding(13) var auxOut: texture_storage_2d<rgba16float, write>; // (tau, directFireLum, terrainFlag, primaryT)
@group(0) @binding(14) var radTotalNY: texture_3d<f32>; // 4-mip downward-propagating (C_total, alpha) for terrain hemisphere cones!

fn sampleDirMs(uvw: vec3f, propDir: vec3f) -> vec3f {
  // propDir = direction light travels toward camera = -rayDir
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
  if (hit.y <= max(0.0, hit.x)) { return 1.0; }
  var t = max(0.05, hit.x + 0.05);
  let tEnd = hit.y;
  var tau = 0.0;
  let invRd = 1.0 / select(sunDir, vec3f(1e-7), (abs(sunDir) < vec3f(1e-7)));
  for (var i = 0; i < 72; i++) {
    if (t >= tEnd || tau > 7.0) { break; }
    let pos = pHit + sunDir * t;
    let cell = vec3i(floor(pos - VOL_MIN));
    if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) { break; }
    let bx = u32(cell.x) >> 2u;
    let by = u32(cell.y) >> 2u;
    let bz = u32(cell.z) >> 2u;
    if (!coarseBrickTest(bx, by, bz, &coarseMask) || !brickNonEmpty(bx, by, bz, &brickMask)) {
      let bMin = VOL_MIN + vec3f(f32(bx * 4u), f32(by * 4u), f32(bz * 4u));
      let nextB = select(bMin, bMin + vec3f(4.0), (sunDir >= vec3f(0.0)));
      let tExit = (nextB - pHit) * invRd;
      t = max(t + 0.25, min(tExit.x, min(tExit.y, tExit.z)) + 0.02);
      continue;
    }
    let dt = 0.85;
    let uvw = worldToVolUVW(pHit + sunDir * (t + 0.5 * dt));
    tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * dt;
    t += dt;
  }
  return exp(-tau);
}

fn traceTerrainCone(origin: vec3f, dir: vec3f, sunDir: vec3f) -> vec3f {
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
      let mip = mips[s];
      let cellSize = exp2(mip);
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
  // 5-cone cosine-weighted hemisphere gather through 4-mip volumetric pyramid + sky dome!
  // Captures BOTH soft volumetric cloud sky-occlusion AND warm orange fire bounce on canyon walls!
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

  // Terrain intersection
  let tTerr = intersectTerrain(ro, rd, 180.0);
  let hasTerr = (tTerr > 0.0);
  let tLimit = select(180.0, tTerr, hasTerr);

  // Volume box intersection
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
    let invRd = 1.0 / select(rd, vec3f(1e-7), (abs(rd) < vec3f(1e-7)));
    let jitter = ign(gid.x, gid.y);
    var t = tVolStart;

    for (var iter = 0; iter < 200; iter++) {
      if (t >= tVolEnd || trans < 0.004) { break; }
      let pos = ro + rd * t;
      let cell = vec3i(floor(pos - VOL_MIN));
      if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) {
        t += 0.25;
        continue;
      }

      let bx = u32(cell.x) >> 2u;
      let by = u32(cell.y) >> 2u;
      let bz = u32(cell.z) >> 2u;

      // Exact 64-bit brick-AABB DDA skip! Skips empty sky 4.0 world units at a time!
      if (!coarseBrickTest(bx, by, bz, &coarseMask) || !brickNonEmpty(bx, by, bz, &brickMask)) {
        let bMin = VOL_MIN + vec3f(f32(bx * 4u), f32(by * 4u), f32(bz * 4u));
        let nextB = select(bMin, bMin + vec3f(4.0), (rd >= vec3f(0.0)));
        let tExitB = (nextB - ro) * invRd;
        let tNext = min(tExitB.x, min(tExitB.y, tExitB.z));
        t = max(t + 0.05, tNext + 0.001);
        continue;
      }

      let cMin = VOL_MIN + vec3f(cell);
      let nextC = select(cMin, cMin + vec3f(1.0), (rd >= vec3f(0.0)));
      let tExitC = (nextC - ro) * invRd;
      let tCellEnd = min(tVolEnd, min(tExitC.x, min(tExitC.y, tExitC.z)));

      // 1-bit cell skip inside partially occupied brick (1.0 world unit)
      if (!brickBitTest(cell, &brickMask)) {
        t = max(t + 0.01, tCellEnd + 0.0005);
        continue;
      }

      // Occupied 1x1x1 cell: smooth fixed-stride 128x64x128 Beer-Lambert integration (zero cell-boundary seams!)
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
          let tSun = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).r;
          let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));

          var msRad = vec3f(0.0);
          if (mbOn > 0.5) {
            msRad = sampleDirMs(uvw, propDir);
          } else {
            // If multi-bounce toggled OFF, fall back to simple sky ambient for comparison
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
      t = tCellEnd + 0.0002;
    }
  }

  // Background: canyon terrain (with volumetric cloud shadows + indirect fire/sky bounce) or sky dome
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
    // Subtle distance canyon aerial perspective haze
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
// Baseline 1: csSingleScatter — Standard Real-Time Single-Scattering Raymarch
// Same 128x64x128 volFieldTex, same sun/sky/terrain, same HG g = 0.65.
// Direct sun single-scattering + upward sky single-scatter + direct fire emission (NO multi-bounce!).
// ============================================================================
export const SHADER_SINGLE_SCATTER = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var hdrOut: texture_storage_2d<rgba16float, write>;

fn marchShadowInline(pStart: vec3f, dir: vec3f, nSteps: i32) -> f32 {
  let hit = intersectBox(pStart, dir, VOL_MIN, VOL_MAX);
  let tEnd = hit.y;
  if (tEnd <= 0.05) { return 1.0; }
  // Exponentially spaced shadow steps (standard real-time cloud raymarching)
  var tau = 0.0;
  var prevT = 0.0;
  for (var i = 1; i <= nSteps; i++) {
    let frac = f32(i) / f32(nSteps);
    let t = tEnd * (frac * frac * 0.75 + frac * 0.25);
    let dt = t - prevT;
    let p = pStart + dir * (prevT + 0.5 * dt);
    let sig = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0).r;
    tau += sig * dt;
    prevT = t;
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
        // Single-scattered direct sky ambient (upward transmittance only — NO multi-bounce!)
        let tSkyUp = marchShadowInline(ps, vec3f(0.0, 1.0, 0.0), 5);
        let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));

        // Physically exact 1st-order single-scattering: direct sun + direct upward sky + direct emission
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
// Baseline 2/3/GT: csVolPathTrace — Unbiased Multi-Bounce Henyey-Greenstein
// Delta Tracking + Ratio Tracking NEE + Exact Emission Estimator!
// Uses 1-cell dilated 16 KB bitmask for 100% mathematically unbiased empty-space skipping!
// Supports: vol_pt_8 (8 spp, 8 bounces), vol_pt_32 (32 spp, 8 bounces),
//           and gt_vol_pt_256 (multi-pass 256 spp, 12 bounces into split halves!).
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
  let tEnd = hit.y;
  if (tEnd <= 0.02) { return 1.0; }

  var t = max(0.01, hit.x + 0.005);
  var tr = 1.0;
  let invRd = 1.0 / select(sunDir, vec3f(1e-7), (abs(sunDir) < vec3f(1e-7)));

  for (var iter = 0; iter < 320; iter++) {
    if (t >= tEnd || tr < 1e-4) { break; }
    let pos = pStart + sunDir * t;
    let cell = vec3i(floor(pos - VOL_MIN));
    if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) { break; }

    let bx = u32(cell.x) >> 2u;
    let by = u32(cell.y) >> 2u;
    let bz = u32(cell.z) >> 2u;

    // 100% unbiased empty-space skip via 1-cell dilated occupancy mask (strictly sigma_t == 0 everywhere inside!)
    if (!brickNonEmpty(bx, by, bz, &dilatedMask)) {
      let bMin = VOL_MIN + vec3f(f32(bx * 4u), f32(by * 4u), f32(bz * 4u));
      let nextB = select(bMin, bMin + vec3f(4.0), (sunDir >= vec3f(0.0)));
      let tExit = (nextB - pStart) * invRd;
      t = max(t + 0.05, min(tExit.x, min(tExit.y, tExit.z)) + 0.004);
      continue;
    }
    if (!brickBitTest(cell, &dilatedMask)) {
      let cMin = VOL_MIN + vec3f(cell);
      let nextC = select(cMin, cMin + vec3f(1.0), (sunDir >= vec3f(0.0)));
      let tExit = (nextC - pStart) * invRd;
      t = max(t + 0.02, min(tExit.x, min(tExit.y, tExit.z)) + 0.004);
      continue;
    }

    let u = max(1e-6, 1.0 - rngNext(rngState));
    let dt = -log(u) / SIGMA_MAJ;
    let cMin = VOL_MIN + vec3f(cell);
    let nextC = select(cMin, cMin + vec3f(1.0), (sunDir >= vec3f(0.0)));
    let tExit = (nextC - pStart) * invRd;
    let tCellEnd = min(tEnd, min(tExit.x, min(tExit.y, tExit.z)));

    if (t + dt >= tCellEnd) {
      t = tCellEnd + 0.0002;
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
      let invRd = 1.0 / select(rd, vec3f(1e-7), (abs(rd) < vec3f(1e-7)));
      var t = tVolStart;

      // Unbiased Woodcock Delta Tracking inside 1-cell dilated occupied cells
      for (var iter = 0; iter < 512; iter++) {
        if (t >= tVolEnd) { break; }
        let pos = ro + rd * t;
        let cell = vec3i(floor(pos - VOL_MIN));
        if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) {
          t += 0.25;
          continue;
        }
        let bx = u32(cell.x) >> 2u;
        let by = u32(cell.y) >> 2u;
        let bz = u32(cell.z) >> 2u;

        if (!brickNonEmpty(bx, by, bz, &dilatedMask)) {
          let bMin = VOL_MIN + vec3f(f32(bx * 4u), f32(by * 4u), f32(bz * 4u));
          let nextB = select(bMin, bMin + vec3f(4.0), (rd >= vec3f(0.0)));
          let tExit = (nextB - ro) * invRd;
          t = max(t + 0.05, min(tExit.x, min(tExit.y, tExit.z)) + 0.004);
          continue;
        }
        if (!brickBitTest(cell, &dilatedMask)) {
          let cMin = VOL_MIN + vec3f(cell);
          let nextC = select(cMin, cMin + vec3f(1.0), (rd >= vec3f(0.0)));
          let tExit = (nextC - ro) * invRd;
          t = max(t + 0.02, min(tExit.x, min(tExit.y, tExit.z)) + 0.004);
          continue;
        }

        let cMin = VOL_MIN + vec3f(cell);
        let nextC = select(cMin, cMin + vec3f(1.0), (rd >= vec3f(0.0)));
        let tExit = (nextC - ro) * invRd;
        let tCellEnd = min(tVolEnd, min(tExit.x, min(tExit.y, tExit.z)));

        let uStep = max(1e-6, 1.0 - rngNext(rngState));
        let dt = -log(uStep) / SIGMA_MAJ;
        if (t + dt >= tCellEnd) {
          t = tCellEnd + 0.0005;
          continue;
        }
        t += dt;
        let p = ro + rd * t;
        let vf = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(p), 0.0);

        // Exact unbiased Poisson emission estimator at every tentative event (real or null)!
        if (vf.a > 1e-4) {
          let emitCol = blackbodyRGB(vf.b) * vf.a;
          accRad += throughput * (emitCol / SIGMA_MAJ);
          if (bounce == 0u) { gFire = 1.0; }
        }

        // Accept real collision with exact probability sigma_t / SIGMA_MAJ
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
      // Next-Event Estimation (NEE) toward sun with unbiased Ratio Tracking
      let tSun = ratioTrackSun(hitPos, sunDir, rngState);
      if (tSun > 1e-4) {
        let pSun = phaseHG(dot(sunDir, rd), HG_G);
        accRad += throughput * hitAlbedo * sunCol * tSun * pSun;
      }

      if (bounce == maxBounces) { break; }
      throughput *= hitAlbedo;

      // Unbiased Russian roulette after bounce 3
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

    // Ray escaped volume without scattering: hit terrain or sky!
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
      // Diffuse bounce off canyon terrain into volume/sky (captures cloud sky-occlusion + fire glow!)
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

    // Escaped to sky dome!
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
  let gtTotalPasses = max(1u, params.u3.y);

  let pixIdx = gid.x + gid.y * W;
  let seedBase = pcgHash((gid.x * 1973u) ^ (gid.y * 9277u) ^ (params.u0.z * 26699u + gtPassIdx * 7919u + 911u));
  var rngState = seedBase;

  let ro = params.v0.xyz;
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;

  var sumRad = vec3f(0.0);
  var sumGuide = vec4f(0.0);

  for (var s = 0u; s < spp; s++) {
    // Stratified subpixel jitter for GT; uniform jitter for interactive PT
    var jx = 0.5;
    var jy = 0.5;
    if (isGtAccum) {
      let sampleGlob = gtPassIdx * spp + s;
      // R2 low-discrepancy subpixel jitter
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
    // Guard against NaN/Inf only (no energy-biasing clamp!)
    let safeRad = select(vec3f(0.0), res.rad, (all(res.rad >= vec3f(0.0)) && all(res.rad < vec3f(1e5))));
    sumRad += safeRad;
    sumGuide += vec4f(res.guideDepth, res.guideTrans, res.guideTerr, res.guideFire);
  }

  let invSpp = 1.0 / f32(max(1u, spp));
  let meanRad = sumRad * invSpp;
  let meanGuide = sumGuide * invSpp;

  if (isGtAccum) {
    // Accumulate even passes into gtAccumA, odd passes into gtAccumB for exact split-half noise!
    let isEven = (gtPassIdx & 1u) == 0u;
    let halfPasses = max(1u, gtTotalPasses >> 1u);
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
// Baseline 2b: csPtTemporalEma — Variance-Clamped Temporal EMA for Vol PT 8-spp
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
  let alpha = params.v7.w; // 1.0 on frame 0 (reset), ~0.28 on subsequent frames

  if (alpha >= 0.99 || params.u3.z == 0u) {
    textureStore(outTex, p, vec4f(curr, 1.0));
    return;
  }

  // 3x3 variance-guided neighborhood clamping (Salvi/Karis style) to limit ghosting on moving smoke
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
  let blended = mix(prev, curr, alpha);
  textureStore(outTex, p, vec4f(blended, 1.0));
}
`;

// ============================================================================
// Baseline 2c: csAtrousDenoise — 3-Pass Edge-Aware A-Trous Wavelet Denoiser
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
  let stepSz = i32(params.u0.w); // 1, 2, 4
  let c0 = textureLoad(inTex, p, 0).rgb;
  let g0 = textureLoad(guideTex, p, 0);
  let tm0 = acesTonemap(c0 * params.v3.w);

  var k = array<f32, 3>(0.375, 0.25, 0.0625);
  var sumCol = vec3f(0.0);
  var sumW = 0.0;

  // Estimate local color variance in 3x3 for adaptive edge-stopping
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
  let mode = params.u3.w; // 0 = single (leftTex), 1 = split (left | right), 2 = error heatmap x5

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

  // Split-screen with crisp 2px divider line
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
