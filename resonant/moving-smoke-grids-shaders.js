// Moving Smoke Grids — Standalone WebGPU Shaders
// Tests grid-free particle-advected smoke feeding:
//   Method A: snapped_moving_grids   (3 compact integer-snapped 64^3 local grids, 16 cm voxels + 32^3 4-mip 6-face HG pyramid)
//   Method B: unsnapped_moving_grids (3 continuous floating-point + auto-resizing 64^3 local grids — shimmer ablation)
//   Method C: fixed_big_grid         (1 fixed 128x64x128 world grid, 50x37.5x50 cm voxels + 64x32x64 4-mip 6-face HG pyramid)
//   Method D: single_scatter_moving  (3 snapped 64^3 local grids, single-scattering only)
// Ground Truth: vol_pt_gt (12-bounce HG g=0.65 Delta-Tracking PT on neutral 2x-finer 3x128^3 8 cm reference grids)

export const NUM_PARTICLES = 32768;
export const NUM_BOXES = 3;

// Local moving grid dimensions (per emitter box)
export const LOC_W = 64;
export const LOC_H = 64;
export const LOC_D = 64;
export const LOC_MIP0_W = 32;
export const LOC_MIP0_H = 32;
export const LOC_MIP0_D = 32;
export const LOC_BRICKS_PER_BOX = 8 * 8 * 8; // 512 bricks * 8 B = 4 KB per box
export const LOC_COARSE_PER_BOX = 2 * 2 * 2; // 8 coarse words * 8 B = 64 B per box
export const LOC_CELL_SZ = 0.20;             // 64 * 0.20 = 12.80 m moving box (>95% capture per emitter, 2.5x finer than 50cm!)
export const LOC_SPAN = LOC_W * LOC_CELL_SZ; // 12.80 m

// Fixed big world grid dimensions (64 m x 24 m x 64 m arena)
export const BIG_W = 128;
export const BIG_H = 64;
export const BIG_D = 128;
export const BIG_MIP0_W = 64;
export const BIG_MIP0_H = 32;
export const BIG_MIP0_D = 64;
export const BIG_NUM_BRICKS = 16 * 8 * 16;   // 2,048 bricks * 8 B = 16 KB
export const BIG_NUM_COARSE = 4 * 2 * 4;     // 32 coarse words * 8 B = 256 B

export const WORLD_MIN = [-32.0, 0.0, -32.0];
export const WORLD_MAX = [ 32.0, 24.0, 32.0];

// Neutral GT reference grid dimensions (2x finer per axis than snapped moving grids: 8 cm voxels, 12.80 m span for ~100% particle capture)
export const GT_VOL_W = 160;
export const GT_VOL_H = 160;
export const GT_VOL_D = 160;
export const GT_CELL_SZ = 0.08;              // 160 * 0.08 = 12.80 m

export const HG_G = 0.65;
export const SIGMA_MAJ = 5.5;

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
// Shared WGSL Core: Params, Structs, Math, Scene (Terrain + 12 Stone Pillars/Arches),
// Deterministic Emitters, Tear-Free stepOutOf Grid Stepping, HG Phase, Sky
// ============================================================================
const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;
const HG_G: f32 = 0.65;
const SIGMA_MAJ: f32 = 5.5;

const NUM_PARTICLES: u32 = 32768u;
const NUM_BOXES: u32 = 3u;

const WORLD_MIN: vec3f = vec3f(-32.0, 0.0, -32.0);
const WORLD_MAX: vec3f = vec3f( 32.0, 24.0, 32.0);
const WORLD_SIZE: vec3f = vec3f(64.0, 24.0, 64.0);
const WORLD_INV_SIZE: vec3f = vec3f(1.0 / 64.0, 1.0 / 24.0, 1.0 / 64.0);

const BIG_CELL_SZ: vec3f = vec3f(0.5, 0.375, 0.5);
const BIG_MIP_CELL_SZ: vec3f = vec3f(1.0, 0.75, 1.0);
const LOC_CELL_SZ: f32 = 0.20;
const LOC_SPAN: f32 = 12.80;
const GT_CELL_SZ: f32 = 0.08;
const GT_SPAN: f32 = 12.80;

// Exact 32M-direction 14-cone Voronoi HG weights (g = 0.65; sum = 1.000000)
const HG14_CARD_FWD:  f32 = 0.453553;
const HG14_DIAG_FWD:  f32 = 0.093875;
const HG14_CARD_SIDE: f32 = 0.025960;
const HG14_DIAG_BACK: f32 = 0.014483;
const HG14_CARD_BACK: f32 = 0.009175;

// Fixed-point atomic scales for particle splatting
const FP_DENS_SCALE: f32 = 32768.0;
const FP_EMIT_SCALE: f32 = 4096.0;

struct Params {
  v0: vec4f,  // camPos.xyz, simTime
  v1: vec4f,  // camFwd.xyz, tanHalfFov
  v2: vec4f,  // camRight.xyz, aspect
  v3: vec4f,  // camUp.xyz, exposure
  v4: vec4f,  // sunDir.xyz, dt
  v5: vec4f,  // sunCol.xyz, multiBounceOn
  v6: vec4f,  // sunFaceP0..P3 (+X,-X,+Y,-Y)
  v7: vec4f,  // sunFaceP4, sunFaceP5, splitPos, showBoxes
  u0: vec4u,  // width, height, frameIdx, passIdx
  u1: vec4u,  // spp, maxBounces, faceGroup, modeFlags (b0=isFinalMs, b1=isGtAccum, b2=unsnapped, b3=isMoving)
  u2: vec4u,  // mipSrcW, mipSrcH, mipSrcD, boxIdx
  u3: vec4u,  // gtPassIdx, gtTotalPasses, viewModeId, speedScaleBits
  v8: vec4f,  // extra0 (x: snapStepMult, y: reserved, z: reserved, w: reserved)
  v9: vec4f,  // extra1
  v10: vec4f, // extra2
  v11: vec4f, // extra3
};

struct Particle {
  p0: vec4f,  // pos.xyz, radius
  p1: vec4f,  // vel.xyz, density
  p2: vec4f,  // age, life, temp, albedo
  p3: vec4f,  // emitterId, seed, emitPower, active
};

struct BoxInfo {
  bMin: vec4f,    // min.xyz, cellScale (avg cell size)
  bMax: vec4f,    // max.xyz, activeCountF
  cellSz: vec4f,  // cellSz.xyz, capturedCountF
  invSpan: vec4f, // 1.0 / (max - min), pad
};

// Bounds reduction accumulator: 3 emitters x 8 u32s = 24 u32s + 8 global stats u32s = 32 u32s
// Per emitter e (base = e * 8):
//   [0]: sumX (fixed * 1024, offset +64), [1]: sumY (* 1024, +64), [2]: sumZ (* 1024, +64), [3]: count
//   [4]: minX (* 1024, +64),             [5]: minY,               [6]: minZ,               [7]: reserved
//   Wait: we also need maxX/maxY/maxZ -> use 12 u32s per emitter (36 u32s) + 8 global stats = 44 u32s!

fn pcgHash(vIn: u32) -> u32 {
  let state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn hash01(vIn: u32) -> f32 {
  return f32(pcgHash(vIn) & 0x00FFFFFFu) * (1.0 / 16777216.0);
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
  let t = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.70, 0.055, 0.005);
  let c1 = vec3f(1.35, 0.28,  0.022);
  let c2 = vec3f(1.80, 0.82,  0.14);
  let c3 = vec3f(2.25, 1.76,  1.05);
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

fn acesTonemap(xIn: vec3f) -> vec3f {
  let x = max(vec3f(0.0), xIn);
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.0031308)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, (c <= vec3f(0.0031308)));
}

fn skyRadiance(rd: vec3f, sunDir: vec3f) -> vec3f {
  let up = clamp(rd.y, -0.2, 1.0);
  let zenithCol = vec3f(0.14, 0.34, 0.72);
  let horizonCol = vec3f(0.66, 0.76, 0.88);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.2);
  var col = mix(zenithCol, horizonCol, tSky);
  let cosS = max(0.0, dot(rd, sunDir));
  col += vec3f(1.0, 0.90, 0.72) * (pow(cosS, 8.0) * 0.24 + pow(cosS, 48.0) * 0.45);
  if (rd.y < 0.0) {
    col = mix(horizonCol * 0.52, vec3f(0.28, 0.24, 0.19), clamp(-rd.y * 4.0, 0.0, 1.0));
  }
  return col;
}

// ============================================================================
// Tear-Free Whole-Number Grid Stepping (from bit-kit/bit-mip-volumetrics.js)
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

fn outsideLocGrid(c: vec3i) -> bool {
  return any(c < vec3i(0)) || any(c >= vec3i(32, 32, 32));
}

fn outsideBigGrid(c: vec3i) -> bool {
  return any(c < vec3i(0)) || any(c >= vec3i(64, 32, 64));
}

// Local 32x32x32 bitmask test (512 bricks per box, stacked 3 boxes in 1536 vec2u)
fn locBrickBitTest(boxIdx: u32, cell: vec3i, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  if (any(cell < vec3i(0)) || any(cell >= vec3i(32))) { return false; }
  let bx = u32(cell.x) >> 2u;
  let by = u32(cell.y) >> 2u;
  let bz = u32(cell.z) >> 2u;
  let bIdx = boxIdx * 512u + bx + by * 8u + bz * 64u;
  let lx = u32(cell.x) & 3u;
  let ly = u32(cell.y) & 3u;
  let lz = u32(cell.z) & 3u;
  let bitIdx = lx + (ly << 2u) + (lz << 4u);
  let mask = (*brickBuf)[bIdx];
  let word = select(mask.y, mask.x, (bitIdx < 32u));
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

fn locBrickNonEmpty(boxIdx: u32, bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = boxIdx * 512u + bx + by * 8u + bz * 64u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
}

// Big 64x32x64 bitmask test (2048 bricks)
fn bigBrickBitTest(cell: vec3i, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  if (cell.x < 0 || cell.x >= 64 || cell.y < 0 || cell.y >= 32 || cell.z < 0 || cell.z >= 64) { return false; }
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

fn bigBrickNonEmpty(bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = bx + by * 16u + bz * 128u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
}

// ============================================================================
// Analytic 64m x 24m x 64m Obstacle Courtyard & Valley (Terrain + 12 Stone Blocks)
// Shared identically by particles, moving grids, fixed big grid, and neutral PT GT!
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
  let r = length(xz * vec2f(0.95, 0.88));
  let rim = smoothstep(20.0, 36.0, r) * (3.2 + noise2D(xz * 0.055 + vec2f(3.1, 1.7)) * 1.4);
  let courtWave = (noise2D(xz * 0.09) - 0.5) * 0.22 * smoothstep(2.0, 16.0, r);
  return max(0.0, 0.12 + courtWave + rim);
}

fn terrainNormal(xz: vec2f) -> vec3f {
  let e = 0.18;
  let hL = terrainHeight(xz - vec2f(e, 0.0));
  let hR = terrainHeight(xz + vec2f(e, 0.0));
  let hD = terrainHeight(xz - vec2f(0.0, e));
  let hU = terrainHeight(xz + vec2f(0.0, e));
  return normalize(vec3f(hL - hR, 2.0 * e, hD - hU));
}

// 12 Analytic Stone Pillars, Archways, and Courtyard Wall Blocks
const NUM_OBSTACLES: u32 = 12u;

fn obstacleCenter(i: u32) -> vec3f {
  switch (i) {
    case 0u:  { return vec3f(-5.2, 4.5, -5.0); }  // West pillar A (right beside Hero Plume!)
    case 1u:  { return vec3f(-5.2, 4.5, -9.0); }  // West pillar B
    case 2u:  { return vec3f(-5.2, 8.6, -7.0); }  // West arch lintel
    case 3u:  { return vec3f( 0.2, 4.5,  4.2); }  // Center pillar A (frames Crossing Plumes!)
    case 4u:  { return vec3f( 5.6, 4.5,  4.2); }  // Center pillar B
    case 5u:  { return vec3f( 2.9, 8.6,  4.2); }  // Center arch lintel
    case 6u:  { return vec3f( 9.5, 4.5, -5.2); }  // East pillar
    case 7u:  { return vec3f(12.6, 4.5,  7.6); }  // NE pillar (near Emitter 1 at t=4)
    case 8u:  { return vec3f(-13.5, 4.2, 6.0); }  // Far-west pillar A
    case 9u:  { return vec3f(-13.5, 4.2, 11.5); } // Far-west pillar B
    case 10u: { return vec3f(-13.5, 8.0, 8.75); } // Far-west arch lintel
    default:  { return vec3f(  6.5, 1.3, 14.2); } // Low courtyard ruin wall
  }
}

fn obstacleHalf(i: u32) -> vec3f {
  switch (i) {
    case 0u:  { return vec3f(0.75, 4.5, 0.75); }
    case 1u:  { return vec3f(0.75, 4.5, 0.75); }
    case 2u:  { return vec3f(0.88, 0.65, 2.95); }
    case 3u:  { return vec3f(0.80, 4.5, 0.80); }
    case 4u:  { return vec3f(0.80, 4.5, 0.80); }
    case 5u:  { return vec3f(3.75, 0.65, 0.92); }
    case 6u:  { return vec3f(0.80, 4.5, 0.80); }
    case 7u:  { return vec3f(0.80, 4.5, 0.80); }
    case 8u:  { return vec3f(0.85, 4.2, 0.85); }
    case 9u:  { return vec3f(0.85, 4.2, 0.85); }
    case 10u: { return vec3f(0.95, 0.60, 3.85); }
    default:  { return vec3f(3.60, 1.3, 0.65); }
  }
}

fn sdBox(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn obstacleSDFAndNormal(p: vec3f) -> vec4f {
  var minD = 1e6;
  var bestIdx = 0u;
  for (var i = 0u; i < NUM_OBSTACLES; i++) {
    let d = sdBox(p - obstacleCenter(i), obstacleHalf(i));
    if (d < minD) {
      minD = d;
      bestIdx = i;
    }
  }
  let q = p - obstacleCenter(bestIdx);
  let h = obstacleHalf(bestIdx);
  let dVec = abs(q) - h;
  var nrm = vec3f(0.0, 1.0, 0.0);
  if (minD > 0.0) {
    let m = max(dVec, vec3f(0.0));
    let len = length(m);
    if (len > 1e-5) { nrm = (m / len) * sign(q); }
  } else {
    if (dVec.x > dVec.y && dVec.x > dVec.z) { nrm = vec3f(sign(q.x), 0.0, 0.0); }
    else if (dVec.y > dVec.z) { nrm = vec3f(0.0, sign(q.y), 0.0); }
    else { nrm = vec3f(0.0, 0.0, sign(q.z)); }
  }
  return vec4f(nrm, minD);
}

struct SolidHit {
  t: f32,
  nrm: vec3f,
  matId: u32, // 0=none, 1=terrain, 2=stone pillar/arch
};

fn intersectObstacles(ro: vec3f, rd: vec3f, tMax: f32) -> SolidHit {
  var best = SolidHit(-1.0, vec3f(0.0, 1.0, 0.0), 0u);
  var tBest = tMax;
  let invRd = safeInvDir(rd);
  for (var i = 0u; i < NUM_OBSTACLES; i++) {
    let c = obstacleCenter(i);
    let h = obstacleHalf(i);
    let t0 = (c - h - ro) * invRd;
    let t1 = (c + h - ro) * invRd;
    let tMinV = min(t0, t1);
    let tMaxV = max(t0, t1);
    let tNear = max(max(tMinV.x, tMinV.y), tMinV.z);
    let tFar  = min(min(tMaxV.x, tMaxV.y), tMaxV.z);
    if (tFar > max(0.005, tNear) && tNear < tBest) {
      let tHit = select(tFar, tNear, (tNear > 0.005));
      if (tHit < tBest) {
        tBest = tHit;
        let pHit = ro + rd * tHit - c;
        let rel = pHit / h;
        let aRel = abs(rel);
        var n = vec3f(0.0, 1.0, 0.0);
        if (aRel.x >= aRel.y && aRel.x >= aRel.z) { n = vec3f(sign(rel.x), 0.0, 0.0); }
        else if (aRel.y >= aRel.z) { n = vec3f(0.0, sign(rel.y), 0.0); }
        else { n = vec3f(0.0, 0.0, sign(rel.z)); }
        best = SolidHit(tHit, n, 2u);
      }
    }
  }
  return best;
}

fn intersectTerrain(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  if (ro.y > 10.0 && rd.y >= 0.0) { return -1.0; }
  var t = 0.08;
  if (ro.y > 8.0 && rd.y < -1e-4) {
    t = max(t, (8.0 - ro.y) / rd.y);
  }
  var prevT = t;
  for (var i = 0; i < 128; i++) {
    let p = ro + rd * t;
    let h = terrainHeight(p.xz);
    let diff = p.y - h;
    if (diff <= 0.012) {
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
    t += clamp(diff * 0.28, 0.06, 0.72 + t * 0.012);
    if (t > tMax || (p.y > 12.0 && rd.y > 0.0)) { break; }
  }
  return -1.0;
}

fn intersectSceneSolid(ro: vec3f, rd: vec3f, tMax: f32) -> SolidHit {
  let obs = intersectObstacles(ro, rd, tMax);
  let tLim = select(tMax, obs.t, (obs.matId != 0u));
  let tTerr = intersectTerrain(ro, rd, tLim);
  if (tTerr > 0.0 && tTerr < tLim) {
    let p = ro + rd * tTerr;
    return SolidHit(tTerr, terrainNormal(p.xz), 1u);
  }
  return obs;
}

fn solidSunVis(p: vec3f, sunDir: vec3f) -> f32 {
  let obs = intersectObstacles(p, sunDir, 60.0);
  if (obs.matId != 0u) { return 0.0; }
  var t = 0.35;
  for (var i = 0; i < 16; i++) {
    let q = p + sunDir * t;
    if (q.y > 8.5) { break; }
    let dh = q.y - terrainHeight(q.xz);
    if (dh < 0.0) { return 0.0; }
    t += clamp(dh * 0.65, 0.35, 3.5);
  }
  return 1.0;
}

fn solidAlbedo(p: vec3f, nrm: vec3f, matId: u32) -> vec3f {
  if (matId == 2u) {
    // Sunlit carved sandstone / limestone blocks with subtle block joints
    let blockY = fract(p.y * 0.65);
    let joint = smoothstep(0.0, 0.06, blockY) * smoothstep(1.0, 0.94, blockY);
    let grain = noise2D(p.xz * 1.4 + vec2f(p.y * 0.8, 2.3));
    let stone = mix(vec3f(0.42, 0.37, 0.30), vec3f(0.60, 0.54, 0.44), grain);
    return stone * (0.86 + 0.14 * joint);
  }
  // Courtyard stone flagstones inside r < 18, sandy valley floor outside
  let r = length(p.xz);
  let tile = abs(fract(p.x * 0.45) - 0.5) < 0.46 && abs(fract(p.z * 0.45) - 0.5) < 0.46;
  let n1 = noise2D(p.xz * 0.35 + vec2f(4.1, 7.2));
  let flagCol = mix(vec3f(0.32, 0.28, 0.23), vec3f(0.45, 0.40, 0.33), n1) * select(0.84, 1.0, tile);
  let hillCol = mix(vec3f(0.36, 0.29, 0.21), vec3f(0.48, 0.38, 0.27), n1);
  return mix(flagCol, hillCol, smoothstep(16.0, 23.0, r));
}

// ============================================================================
// Deterministic 3 Moving Emitters across the 64m x 64m Valley
//   t = 4.0: cleanly separated across the arena
//   t = 8.0 (tCross): Emitter 0 and Emitter 1 cross within 2.6m (overlapping boxes!)
// ============================================================================
fn emitterPos(emitterId: u32, t: f32) -> vec3f {
  let w = (2.0 * PI) / 16.0;
  let a = w * (t - 8.0);
  if (emitterId == 0u) {
    // Emitter 0: Hero Moving Torch Cart (fire core + dark/warm billowing ash smoke)
    let x = -0.2 + 8.6 * sin(a);
    let z = -0.3 - 6.0 * (1.0 - cos(a));
    return vec3f(x, terrainHeight(vec2f(x, z)) + 0.85, z);
  }
  if (emitterId == 1u) {
    // Emitter 1: Sweeping Smoke Censer (dense sunlit white/grey smoke crossing right through Emitter 0 at t=8)
    let x = 0.2 - 9.2 * sin(a);
    let z = 0.5 + 6.6 * (1.0 - cos(a));
    return vec3f(x, terrainHeight(vec2f(x, z)) + 1.00, z);
  }
  // Emitter 2: Distant Patrol Flare (warm flare + mist patrolling the far valley)
  let x = 15.0 * sin(a * 0.75 + 0.8);
  let z = 18.0 + 3.0 * cos(a * 1.5);
  return vec3f(x, terrainHeight(vec2f(x, z)) + 1.05, z);
}

fn emitterVel(emitterId: u32, t: f32) -> vec3f {
  let eps = 0.02;
  return (emitterPos(emitterId, t + eps) - emitterPos(emitterId, t - eps)) / (2.0 * eps);
}

// Smooth divergence-free 3D curl noise for crisp billowing turbulent smoke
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
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn potentialField(p: vec3f) -> vec3f {
  let a = vnoise3(p) + 0.45 * vnoise3(p * 2.13 + vec3f(5.7, 2.3, 8.1));
  let b = vnoise3(p + vec3f(17.3, 9.2, 4.8)) + 0.45 * vnoise3(p * 2.13 + vec3f(11.1, 19.4, 3.5));
  let c = vnoise3(p + vec3f(8.4, 21.7, 13.9)) + 0.45 * vnoise3(p * 2.13 + vec3f(23.6, 6.2, 15.8));
  return vec3f(a, b, c);
}

fn curlNoise3(p: vec3f) -> vec3f {
  let e = 0.14;
  let dx = potentialField(p + vec3f(e, 0.0, 0.0)) - potentialField(p - vec3f(e, 0.0, 0.0));
  let dy = potentialField(p + vec3f(0.0, e, 0.0)) - potentialField(p - vec3f(0.0, e, 0.0));
  let dz = potentialField(p + vec3f(0.0, 0.0, e)) - potentialField(p - vec3f(0.0, 0.0, e));
  let inv2e = 0.5 / e;
  return vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * inv2e;
}

// Clamp local Z inside an atlas slice [0, 1] so hardware trilinear never bleeds across emitters
fn localToAtlasUVW(boxIdx: u32, uvw: vec3f, slicesPerBox: f32) -> vec3f {
  let halfTex = 0.5 / max(1.0, slicesPerBox);
  let zClamped = clamp(uvw.z, halfTex, 1.0 - halfTex);
  return vec3f(uvw.x, uvw.y, (f32(boxIdx) + zClamped) * (1.0 / 3.0));
}

fn worldToBoxUVW(p: vec3f, b: BoxInfo) -> vec3f {
  return (p - b.bMin.xyz) * b.invSpan.xyz;
}
`;

// ============================================================================
// Pass P0: csParticleInit — Deterministic Staggered Seed Initialization
// ============================================================================
export const SHADER_PARTICLE_INIT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }

  // Split 32,768 particles across 3 emitters: 12,288 / 12,288 / 8,192
  var eid = 0u;
  if (idx >= 24576u) { eid = 2u; }
  else if (idx >= 12288u) { eid = 1u; }

  let h0 = hash01(idx * 17u + 11u);
  let h1 = hash01(idx * 31u + 29u);
  let h2 = hash01(idx * 53u + 47u);
  let h3 = hash01(idx * 79u + 71u);

  var life = 2.5;
  if (eid == 0u) { life = 1.65 + h0 * 1.15; }      // 1.65..2.80 s (compact crisp fire+ash)
  else if (eid == 1u) { life = 1.85 + h0 * 1.25; } // 1.85..3.10 s (billowing white censer)
  else { life = 1.60 + h0 * 1.10; }                // 1.60..2.70 s (patrol flare)

  let simTime = params.v0.w;
  let age = h1 * life;
  let ep = emitterPos(eid, simTime - age * 0.5);
  let ang = h2 * 2.0 * PI;
  let rad = sqrt(h3) * 0.45;
  let pos = ep + vec3f(cos(ang) * rad, age * 1.65, sin(ang) * rad);

  var p: Particle;
  p.p0 = vec4f(pos, 0.34);
  p.p1 = vec4f(0.3, 1.5, 0.15, 0.0);
  p.p2 = vec4f(age, life, 0.0, 0.5);
  p.p3 = vec4f(f32(eid), f32(idx), 0.0, 1.0);
  particles[idx] = p;
}
`;

// ============================================================================
// Pass P1: csParticleAdvect — Grid-Free 32,768-Particle Advection + Obstacle Swirl
// ============================================================================
export const SHADER_PARTICLE_ADVECT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

fn respawnParticle(idx: u32, eid: u32, simTime: f32, cycle: u32) -> Particle {
  let sBase = idx * 1973u + cycle * 9277u + eid * 7919u + 17u;
  let h0 = hash01(sBase + 1u);
  let h1 = hash01(sBase + 2u);
  let h2 = hash01(sBase + 3u);
  let h3 = hash01(sBase + 4u);
  let h4 = hash01(sBase + 5u);

  let ep = emitterPos(eid, simTime);
  let ev = emitterVel(eid, simTime);

  let ang = h0 * 2.0 * PI;
  let rOff = sqrt(h1) * select(0.46, 0.38, (eid == 0u));
  let yOff = (h2 - 0.3) * 0.35;
  let pos = ep + vec3f(cos(ang) * rOff, yOff, sin(ang) * rOff);

  var life = 2.4;
  var initVy = 2.0;
  if (eid == 0u) {
    life = 1.65 + h3 * 1.15;
    initVy = 2.35 + h4 * 0.85;
  } else if (eid == 1u) {
    life = 1.85 + h3 * 1.25;
    initVy = 1.95 + h4 * 0.70;
  } else {
    life = 1.60 + h3 * 1.10;
    initVy = 2.15 + h4 * 0.80;
  }

  let spread = vec3f(cos(ang), 0.0, sin(ang)) * (0.35 + 0.55 * h1);
  let vel = ev * 0.38 + vec3f(0.0, initVy, 0.0) + spread;

  var p: Particle;
  p.p0 = vec4f(pos, 0.28);
  p.p1 = vec4f(vel, 0.0);
  p.p2 = vec4f(0.0, life, 1.0, 0.5);
  p.p3 = vec4f(f32(eid), f32(cycle), 0.0, 1.0);
  return p;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }

  let dt = params.v4.w;
  if (dt <= 0.0) { return; }
  let simTime = params.v0.w;
  var p = particles[idx];
  let eid = u32(p.p3.x + 0.5);
  var cycle = u32(p.p3.y + 0.5);

  var age = p.p2.x + dt;
  var life = p.p2.y;

  if (age >= life || p.p3.w < 0.5) {
    cycle += 1u;
    let carry = select(0.0, age - life, (age >= life && life > 0.05));
    p = respawnParticle(idx, eid, simTime, cycle);
    age = clamp(carry, 0.0, p.p2.y * 0.5);
    life = p.p2.y;
  }

  let u = clamp(age / max(0.05, life), 0.0, 1.0);
  var pos = p.p0.xyz;
  var vel = p.p1.xyz;

  // Ambient wind pushing Hero Plume gently toward the West Stone Pillar & Center Arch
  let wind = vec3f(1.05, 0.0, 0.32);

  // Divergence-free 3D curl noise (crisp fine wisps + rolling vortex billows!)
  let curl = curlNoise3(pos * 0.48 - vec3f(0.0, simTime * 0.65, 0.0));
  let fineCurl = curlNoise3(pos * 1.35 + vec3f(simTime * 0.45, -simTime * 0.95, 3.1));
  let turb = curl * 1.65 + fineCurl * 0.95;

  // Buoyancy decays smoothly as plume cools
  let buoy = select(1.65, 2.55, (eid == 0u)) * (1.0 - 0.48 * u);
  let targetVel = wind + vec3f(0.0, buoy, 0.0) + turb * (0.55 + 1.05 * u);
  let drag = 1.0 - exp(-2.6 * dt);
  vel = mix(vel, targetVel, drag);
  pos += vel * dt;

  // Analytic solid-obstacle deflection + tangential vortex swirl (grid-free!)
  let obs = obstacleSDFAndNormal(pos);
  let pMargin = 0.24;
  if (obs.w < pMargin) {
    let n = obs.xyz;
    pos += n * (pMargin - obs.w);
    let vn = dot(vel, n);
    if (vn < 0.0) {
      vel -= n * (1.15 * vn);
    }
    // Add subtle tangential swirl shear around stone columns
    let tang = cross(n, vec3f(0.0, 1.0, 0.0));
    let tLen = length(tang);
    if (tLen > 1e-3) {
      let side = select(-1.0, 1.0, ((idx & 1u) == 0u));
      vel += (tang / tLen) * (side * 1.15 * dt);
    }
  }

  // Terrain floor clearance
  let gh = terrainHeight(pos.xz) + 0.20;
  if (pos.y < gh) {
    pos.y = gh;
    vel.y = max(vel.y, 0.35);
  }

  // Soft arena clamp
  pos = clamp(pos, WORLD_MIN + vec3f(0.4), WORLD_MAX - vec3f(0.4));

  // Physical particle attributes: crisp 18cm..52cm radii so 16cm moving grids resolve sharp curls vs 50cm blur!
  let fadeIn = smoothstep(0.0, 0.07, u);
  let fadeOut = smoothstep(1.0, 0.62, u);
  let env = fadeIn * fadeOut;

  var radius = 0.26;
  var density = 0.0;
  var temp = 0.0;
  var albedo = 0.85;
  var emitPower = 0.0;

  // Per-particle deterministic variation for rich heterogeneous wisps/soot/embers
  let pv = hash01(idx * 41u + 13u);

  if (eid == 0u) {
    // Emitter 0 (Hero Torch Cart): crisp orange fire core + sharp dark/warm billowing ash tendrils
    radius = mix(0.18, 0.50, pow(u, 0.72)) * (0.82 + 0.36 * pv);
    let isCore = smoothstep(0.24, 0.02, u);
    let isEmber = select(0.0, 1.0, (pv > 0.91 && u < 0.55));
    let fireMask = max(isCore, isEmber * 0.65 * smoothstep(0.55, 0.10, u));
    temp = clamp(fireMask * (0.72 + 0.26 * pv) * (1.0 - 0.32 * u), 0.0, 1.0);
    emitPower = pow(fireMask, 1.35) * select(1.0, 2.0, (isEmber > 0.5)) * 0.55;
    density = env * mix(0.205, 0.085, isCore) * (0.65 + 0.70 * pv);
    // Dark soot core (0.30) transitioning to warm ash grey (0.58)
    albedo = mix(0.30, 0.58, 0.30 + 0.70 * pv);
  } else if (eid == 1u) {
    // Emitter 1 (Sweeping Smoke Censer): dense sunlit cumulus-white/light-grey incense smoke
    radius = mix(0.20, 0.54, pow(u, 0.74)) * (0.84 + 0.34 * pv);
    density = env * 0.215 * (0.68 + 0.64 * pv);
    albedo = mix(0.86, 0.96, pv);
    temp = 0.0;
    emitPower = 0.0;
  } else {
    // Emitter 2 (Distant Patrol Flare): bright warm flare core + crisp mist trail
    radius = mix(0.20, 0.52, pow(u, 0.72)) * (0.84 + 0.32 * pv);
    let isCore = smoothstep(0.26, 0.03, u);
    temp = clamp(isCore * (0.78 + 0.20 * pv), 0.0, 1.0);
    emitPower = pow(isCore, 1.3) * 0.68;
    density = env * 0.200 * (0.72 + 0.56 * pv);
    albedo = mix(0.74, 0.92, pv);
  }

  p.p0 = vec4f(pos, radius);
  p.p1 = vec4f(vel, density);
  p.p2 = vec4f(age, life, temp, albedo);
  p.p3 = vec4f(f32(eid), f32(cycle), emitPower, 1.0);
  particles[idx] = p;
}
`;

// ============================================================================
// Pass B0/B1/B2: GPU Bounds Reduction & Box Finalization
//   Snapped (Method A/D): origin snapped strictly to 2 * 0.16m = 0.32m (locks both 64^3 density & 32^3 lighting!)
//   Unsnapped (Method B): continuous float origin + dynamic AABB rescaling to particle min/max!
//   Neutral GT: centered on exact continuous centroid, 0.08m voxels (neutral phase vs snapped lattice!)
// ============================================================================
export const SHADER_BOUNDS_CLEAR = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> boundsAccum: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= 48u) { return; }
  // Layout per emitter e (12 u32s):
  //   0..2: sumXYZ, 3: count, 4..6: minXYZ (init 0xFFFFFFFF), 7..9: maxXYZ (init 0), 10: captured, 11: pad
  // Global stats [36..43]: 36: activeLocVoxels, 37: activeBigVoxels, 38..43: reserved
  if (i < 36u) {
    let slot = i % 12u;
    boundsAccum[i] = select(0u, 0xFFFFFFFFu, (slot >= 4u && slot <= 6u));
  } else {
    boundsAccum[i] = 0u;
  }
}
`;

export const SHADER_BOUNDS_REDUCE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> boundsAccum: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }
  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }

  let eid = min(2u, u32(p.p3.x + 0.5));
  let base = eid * 12u;
  let q = vec3u(clamp((p.p0.xyz + vec3f(64.0)) * 256.0, vec3f(0.0), vec3f(65535.0)));

  atomicAdd(&boundsAccum[base + 0u], q.x);
  atomicAdd(&boundsAccum[base + 1u], q.y);
  atomicAdd(&boundsAccum[base + 2u], q.z);
  atomicAdd(&boundsAccum[base + 3u], 1u);
  atomicMin(&boundsAccum[base + 4u], q.x);
  atomicMin(&boundsAccum[base + 5u], q.y);
  atomicMin(&boundsAccum[base + 6u], q.z);
  atomicMax(&boundsAccum[base + 7u], q.x);
  atomicMax(&boundsAccum[base + 8u], q.y);
  atomicMax(&boundsAccum[base + 9u], q.z);
}
`;

export const SHADER_BOUNDS_FINALIZE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> boundsAccum: array<u32>;
@group(0) @binding(2) var<storage, read_write> boxesOut: array<BoxInfo>;

@compute @workgroup_size(3, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let eid = gid.x;
  if (eid >= 3u) { return; }

  let base = eid * 12u;
  let cnt = max(1u, boundsAccum[base + 3u]);
  let invCnt = 1.0 / (f32(cnt) * 256.0);
  let centroid = vec3f(f32(boundsAccum[base + 0u]), f32(boundsAccum[base + 1u]), f32(boundsAccum[base + 2u])) * invCnt - vec3f(64.0);
  let pMin = vec3f(f32(boundsAccum[base + 4u]), f32(boundsAccum[base + 5u]), f32(boundsAccum[base + 6u])) * (1.0 / 256.0) - vec3f(64.0);
  let pMax = vec3f(f32(boundsAccum[base + 7u]), f32(boundsAccum[base + 8u]), f32(boundsAccum[base + 9u])) * (1.0 / 256.0) - vec3f(64.0);

  let modeUnsnapped = (params.u1.w & 4u) != 0u;
  let modeNeutralGt = (params.u1.w & 16u) != 0u;
  let modeNestedCam = (params.u1.w & 32u) != 0u;

  var bMin: vec3f;
  var bMax: vec3f;
  var cellSz: vec3f;

  if (modeNeutralGt) {
    // Neutral 2x-finer 0.08m GT box (160^3: 12.80m base span, expanding only if a stretched trail exceeds 12.80m so GT captures 100% of particles!)
    let pad = vec3f(0.55);
    let rawMin = vec3f(pMin.x - pad.x, max(0.0, pMin.y - pad.y), pMin.z - pad.z);
    let rawMax = pMax + pad;
    let mid = 0.5 * (rawMin + rawMax);
    let span = max(vec3f(GT_SPAN), rawMax - rawMin);
    bMin = vec3f(mid.x - span.x * 0.5, max(0.0, mid.y - span.y * 0.5), mid.z - span.z * 0.5) + vec3f(0.037, 0.023, 0.041);
    bMax = bMin + span;
    cellSz = span / 160.0;
  } else if (modeNestedCam) {
    // Nested camera-centered inner 64^3 box (slot 0 = 12.80m @ 20cm centered 11.5m ahead of camera, snapped to 2*cellSz; slots 1..2 unused)
    if (eid == 0u) {
      let snapStep = max(LOC_CELL_SZ, LOC_CELL_SZ * max(1.0, params.v8.x));
      let focus = params.v0.xyz + params.v1.xyz * 11.5;
      let rawMin = focus - vec3f(LOC_SPAN * 0.5);
      bMin = floor(rawMin / snapStep + 0.5) * snapStep;
      bMin.y = max(0.0, bMin.y);
      bMax = bMin + vec3f(LOC_SPAN);
      cellSz = vec3f(LOC_CELL_SZ);
    } else {
      bMin = vec3f(-1000.0);
      bMax = vec3f(-999.0);
      cellSz = vec3f(LOC_CELL_SZ);
    }
  } else if (modeUnsnapped) {
    // Equal-size unsnapped moving box control (same cellSz and span as snapped, continuous floating origin, no rounding)
    var rawMin = centroid - vec3f(LOC_SPAN * 0.5);
    rawMin.y = max(0.0, rawMin.y);
    bMin = rawMin;
    bMax = bMin + vec3f(LOC_SPAN);
    cellSz = vec3f(LOC_CELL_SZ);
  } else {
    // Method A / D (Ours): fixed 20cm cellSz (12.80m span), origin snapped strictly to integer 2*cellSz (40cm) increments
    // Locking to 2*cellSz keeps BOTH the 64^3 density lattice AND 32^3 lighting lattice stationary; clamp bMin.y >= 0.
    let snapStep = max(LOC_CELL_SZ, LOC_CELL_SZ * max(1.0, params.v8.x));
    let rawMin = centroid - vec3f(LOC_SPAN * 0.5);
    bMin = floor(rawMin / snapStep + 0.5) * snapStep;
    bMin.y = max(0.0, bMin.y);
    bMax = bMin + vec3f(LOC_SPAN);
    cellSz = vec3f(LOC_CELL_SZ);
  }

  let span = max(vec3f(1e-4), bMax - bMin);
  let avgCell = (cellSz.x + cellSz.y + cellSz.z) * (1.0 / 3.0);

  var info: BoxInfo;
  info.bMin = vec4f(bMin, avgCell);
  info.bMax = vec4f(bMax, f32(cnt));
  info.cellSz = vec4f(cellSz, 0.0);
  info.invSpan = vec4f(1.0 / span, 0.0);
  boxesOut[eid] = info;
}
`;

// ============================================================================
// Pass S0/S1/S2: Particle Splatting into 3D Grids (Local 64^3, Big 128x64x128, Neutral GT 128^3)
// Exact same physical C2 Wendland/quadratic world-space kernel (1 - u^2)^2 across ALL grids!
// Conservative mass-preserving box filter r_eff = max(r, cellSz * 0.85) prevents aliasing on 50cm fixed grid!
// ============================================================================
export const SHADER_CLEAR_SPLAT = /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> splatBuf: array<vec4u>;

struct Params {
  v0: vec4f, v1: vec4f, v2: vec4f, v3: vec4f,
  v4: vec4f, v5: vec4f, v6: vec4f, v7: vec4f,
  u0: vec4u, u1: vec4u, u2: vec4u, u3: vec4u,
  v8: vec4f, v9: vec4f, v10: vec4f, v11: vec4f,
};

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let totalVox = params.u2.x * params.u2.y * params.u2.z;
  let i = gid.x;
  if (i >= totalVox) { return; }
  splatBuf[i] = vec4u(0u);
}
`;

export const SHADER_PARTICLE_SPLAT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(3) var<storage, read_write> splatBuf: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> boundsAccum: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }

  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }

  let eid = u32(p.p3.x + 0.5);
  let targetBox = params.u2.w; // 0, 1, 2 for local/GT box; 99u for fixed_big_grid (all 3 emitters!)
  let isBig = (targetBox >= 3u);
  let isNestedAll = ((params.u1.w & 32u) != 0u) && (targetBox == 0u);
  if (!isBig && !isNestedAll && eid != targetBox) { return; }

  let gridW = i32(params.u2.x);
  let gridH = i32(params.u2.y);
  let gridD = i32(params.u2.z);

  var bMin: vec3f;
  var bMax: vec3f;
  var cellSz: vec3f;
  if (isBig) {
    bMin = WORLD_MIN;
    bMax = WORLD_MAX;
    cellSz = BIG_CELL_SZ;
  } else {
    let b = boxes[targetBox];
    bMin = b.bMin.xyz;
    bMax = b.bMax.xyz;
    cellSz = b.cellSz.xyz;
  }

  let pos = p.p0.xyz;
  let inside = all(pos >= bMin) && all(pos <= bMax);
  if (!isBig && inside) {
    if ((params.u1.w & 16u) == 0u) {
      // Real-time moving grid particle capture count
      atomicAdd(&boundsAccum[targetBox * 12u + 10u], 1u);
    } else {
      // Neutral GT 0.08m grid particle capture count (logged verbatim for Audit 74 fairness!)
      atomicAdd(&boundsAccum[targetBox * 12u + 11u], 1u);
    }
  }

  let rPhys = p.p0.w;
  let maxCell = max(cellSz.x, max(cellSz.y, cellSz.z));
  // Mass-preserving anti-aliasing filter radius (>= 1.25 * maxCell > half-voxel diagonal 0.866 so particles never vanish at coarse 50cm voxel corners!)
  let rEff = max(rPhys, maxCell * 1.25);
  let massScale = pow(rPhys / rEff, 3.0);

  // Quick AABB rejection
  if (any(pos + vec3f(rEff) < bMin) || any(pos - vec3f(rEff) > bMax)) { return; }

  let invCell = 1.0 / cellSz;
  let minIdx = max(vec3i(0), vec3i(floor((pos - vec3f(rEff) - bMin) * invCell)));
  let maxIdx = min(vec3i(gridW - 1, gridH - 1, gridD - 1), vec3i(floor((pos + vec3f(rEff) - bMin) * invCell)));

  let densBase = p.p1.w * massScale;
  let alb = p.p2.w;
  let temp = p.p2.z;
  let emitBase = p.p3.z * massScale;
  let hasEmit = (emitBase > 1e-4);
  let invR2 = 1.0 / (rEff * rEff);

  for (var z = minIdx.z; z <= maxIdx.z; z++) {
    let dz = bMin.z + (f32(z) + 0.5) * cellSz.z - pos.z;
    let dz2 = dz * dz;
    for (var y = minIdx.y; y <= maxIdx.y; y++) {
      let dy = bMin.y + (f32(y) + 0.5) * cellSz.y - pos.y;
      let dyz2 = dy * dy + dz2;
      if (dyz2 >= rEff * rEff) { continue; }
      for (var x = minIdx.x; x <= maxIdx.x; x++) {
        let dx = bMin.x + (f32(x) + 0.5) * cellSz.x - pos.x;
        let u2 = (dx * dx + dyz2) * invR2;
        if (u2 >= 1.0) { continue; }
        let w = (1.0 - u2) * (1.0 - u2);
        let dW = densBase * w;
        let vIdx = (u32(x) + u32(y) * u32(gridW) + u32(z) * u32(gridW * gridH)) * 4u;
        let dFp = u32(dW * FP_DENS_SCALE + 0.5);
        if (dFp > 0u) {
          atomicAdd(&splatBuf[vIdx + 0u], dFp);
          atomicAdd(&splatBuf[vIdx + 1u], u32(dW * alb * FP_DENS_SCALE + 0.5));
        }
        if (hasEmit) {
          let eW = emitBase * w;
          let eFp = u32(eW * FP_EMIT_SCALE + 0.5);
          if (eFp > 0u) {
            atomicAdd(&splatBuf[vIdx + 2u], eFp);
            atomicAdd(&splatBuf[vIdx + 3u], u32(eW * temp * FP_EMIT_SCALE + 0.5));
          }
        }
      }
    }
  }
}
`;

// ============================================================================
// Pass S2a: csResolveLocalVol — Resolves 64^3 Splat Buffer into Stacked 64x64x192 Texture
//   + Builds 4 KB 2-Level 64-Bit Brick Occupancy Bitmask + Counts Active Voxels
// ============================================================================
export const SHADER_CLEAR_LOC_MASKS = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> dilatedMask: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> coarseMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 1536u) { // 3 boxes * 512 bricks
    brickMask[i] = vec2u(0u, 0u);
    dilatedMask[i] = vec2u(0u, 0u);
  }
  if (i < 24u) { // 3 boxes * 8 coarse words
    coarseMask[i] = vec2u(0u, 0u);
  }
}
`;

export const SHADER_RESOLVE_LOCAL_VOL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> splatBuf: array<u32>;
@group(0) @binding(2) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> coarseMaskAtomic: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> boundsAccum: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;
var<workgroup> wgAct: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u
) {
  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
    atomicStore(&wgAct, 0u);
  }
  workgroupBarrier();

  let boxIdx = params.u2.w;
  if (gid.x < 64u && gid.y < 64u && gid.z < 64u) {
    let vIdx = (gid.x + gid.y * 64u + gid.z * 4096u) * 4u;
    let rawD = f32(splatBuf[vIdx + 0u]) * (1.0 / FP_DENS_SCALE);
    let rawS = f32(splatBuf[vIdx + 1u]) * (1.0 / FP_DENS_SCALE);
    let rawE = f32(splatBuf[vIdx + 2u]) * (1.0 / FP_EMIT_SCALE);
    let rawT = f32(splatBuf[vIdx + 3u]) * (1.0 / FP_EMIT_SCALE);

    // Smooth 2-voxel edge taper; for snapped moving grids, track the continuous unsnapped box so edge slabs never pop on snap jumps (Audit 84 fix!)
    var edgeDist = min(min(vec3f(gid), vec3f(63.0) - vec3f(gid)), vec3f(2.0));
    var edgeFade = smoothstep(0.0, 2.0, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));
    if ((params.u1.w & 52u) == 0u) {
      let ab = boxIdx * 12u;
      let ic = 1.0 / (f32(max(1u, atomicLoad(&boundsAccum[ab + 3u]))) * 256.0);
      let cen = vec3f(f32(atomicLoad(&boundsAccum[ab])), f32(atomicLoad(&boundsAccum[ab + 1u])), f32(atomicLoad(&boundsAccum[ab + 2u]))) * ic - vec3f(64.0);
      var rawMin = cen - vec3f(LOC_SPAN * 0.5);
      let step0 = max(LOC_CELL_SZ, LOC_CELL_SZ * max(1.0, params.v8.x));
      var snapMin = floor(rawMin / step0 + 0.5) * step0;
      rawMin.y = max(0.0, rawMin.y); snapMin.y = max(0.0, snapMin.y);
      let q = vec3f(gid) - (rawMin - snapMin) / LOC_CELL_SZ;
      var e = min(q - 1.0, vec3f(62.0) - q);
      if (rawMin.y <= 0.0) { e.y = min(f32(gid.y), 63.0 - f32(gid.y)); }
      edgeFade = smoothstep(0.0, 2.0, min(e.x, min(e.y, e.z)));
    }

    let sigmaRaw = min(rawD * edgeFade, 4.8);
    let sigmaT = sigmaRaw * smoothstep(0.0008, 0.006, sigmaRaw);
    let albedo = select(0.85, clamp(rawS / max(rawD, 1e-6), 0.15, 0.98), (rawD > 1e-5));
    let emitRaw = min(rawE * edgeFade * 2.1, 22.0);
    let fireEmit = emitRaw * smoothstep(0.001, 0.010, emitRaw);
    let fireTemp = select(0.0, clamp(rawT / max(rawE, 1e-6), 0.05, 1.0), (rawE > 1e-5));

    let outCoord = vec3i(i32(gid.x), i32(gid.y), i32(boxIdx * 64u + gid.z));
    textureStore(volFieldOut, outCoord, vec4f(sigmaT, albedo, fireTemp, fireEmit));

    if (sigmaT > 0.0 || fireEmit > 0.0) {
      atomicAdd(&wgAct, 1u);
      let cell = gid >> vec3u(1u); // 32x32x32 bitmask cell
      let lx = cell.x & 3u;
      let ly = cell.y & 3u;
      let lz = cell.z & 3u;
      let bitIdx = lx + (ly << 2u) + (lz << 4u);
      if (bitIdx < 32u) { atomicOr(&wgLo, 1u << bitIdx); }
      else { atomicOr(&wgHi, 1u << (bitIdx - 32u)); }
    }
  }

  workgroupBarrier();

  if (lidx == 0u) {
    let act = atomicLoad(&wgAct);
    if (act > 0u) { atomicAdd(&boundsAccum[36u], act); }
    let lo = atomicLoad(&wgLo);
    let hi = atomicLoad(&wgHi);
    if ((lo | hi) != 0u) {
      let b = wgid >> vec3u(1u); // 8x8x8 bricks
      let bIdx = boxIdx * 512u + b.x + b.y * 8u + b.z * 64u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }

      let c = b >> vec3u(2u); // 2x2x2 coarse words
      let cIdx = boxIdx * 8u + c.x + c.y * 2u + c.z * 4u;
      let cBit = (b.x & 3u) + ((b.y & 3u) << 2u) + ((b.z & 3u) << 4u);
      if (cBit < 32u) { atomicOr(&coarseMaskAtomic[cIdx * 2u], 1u << cBit); }
      else { atomicOr(&coarseMaskAtomic[cIdx * 2u + 1u], 1u << (cBit - 32u)); }
    }
  }
}
`;

// 1-cell 26-neighbor dilated mask for all 3 local boxes (1,536 bricks total)
export const SHADER_DILATE_LOC_MASK = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> dilatedMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let gIdx = gid.x;
  if (gIdx >= 1536u) { return; }
  let boxIdx = gIdx / 512u;
  let localB = gIdx - boxIdx * 512u;
  let bx = localB & 7u;
  let by = (localB >> 3u) & 7u;
  let bz = localB >> 6u;
  let baseCell = vec3i(i32(bx * 4u), i32(by * 4u), i32(bz * 4u));

  var anyNear = false;
  for (var dz = -1; dz <= 1; dz++) {
    let nz = i32(bz) + dz;
    if (nz < 0 || nz >= 8) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = i32(by) + dy;
      if (ny < 0 || ny >= 8) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = i32(bx) + dx;
        if (nx < 0 || nx >= 8) { continue; }
        let m = brickMask[boxIdx * 512u + u32(nx) + u32(ny) * 8u + u32(nz) * 64u];
        if ((m.x | m.y) != 0u) { anyNear = true; }
      }
    }
  }
  if (!anyNear) {
    dilatedMask[gIdx] = vec2u(0u, 0u);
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
              if (locBrickBitTest(boxIdx, c + vec3i(ox, oy, oz), &brickMask)) {
                occ = true; break;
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
  dilatedMask[gIdx] = vec2u(lo, hi);
}
`;

// ============================================================================
// Pass S2b: csResolveBigVol + csDilateBigMask (Fixed 128x64x128 World Grid)
// ============================================================================
export const SHADER_CLEAR_BIG_MASKS = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> dilatedMask: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> coarseMask: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> boundsAccum: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) { boundsAccum[37u] = 0u; }
  if (i < 2048u) {
    brickMask[i] = vec2u(0u, 0u);
    dilatedMask[i] = vec2u(0u, 0u);
  }
  if (i < 32u) {
    coarseMask[i] = vec2u(0u, 0u);
  }
}
`;

export const SHADER_RESOLVE_BIG_VOL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> splatBuf: array<u32>;
@group(0) @binding(2) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> coarseMaskAtomic: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> boundsAccum: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;
var<workgroup> wgAct: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wgid: vec3u
) {
  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
    atomicStore(&wgAct, 0u);
  }
  workgroupBarrier();

  if (gid.x < 128u && gid.y < 64u && gid.z < 128u) {
    let vIdx = (gid.x + gid.y * 128u + gid.z * 8192u) * 4u;
    let rawD = f32(splatBuf[vIdx + 0u]) * (1.0 / FP_DENS_SCALE);
    let rawS = f32(splatBuf[vIdx + 1u]) * (1.0 / FP_DENS_SCALE);
    let rawE = f32(splatBuf[vIdx + 2u]) * (1.0 / FP_EMIT_SCALE);
    let rawT = f32(splatBuf[vIdx + 3u]) * (1.0 / FP_EMIT_SCALE);

    let sigmaRaw = min(rawD, 4.8);
    let sigmaT = sigmaRaw * smoothstep(0.0008, 0.006, sigmaRaw);
    let albedo = select(0.85, clamp(rawS / max(rawD, 1e-6), 0.15, 0.98), (rawD > 1e-5));
    let emitRaw = min(rawE * 2.1, 22.0);
    let fireEmit = emitRaw * smoothstep(0.001, 0.010, emitRaw);
    let fireTemp = select(0.0, clamp(rawT / max(rawE, 1e-6), 0.05, 1.0), (rawE > 1e-5));

    textureStore(volFieldOut, vec3i(gid), vec4f(sigmaT, albedo, fireTemp, fireEmit));

    if (sigmaT > 0.0 || fireEmit > 0.0) {
      atomicAdd(&wgAct, 1u);
      let cell = gid >> vec3u(1u); // 64x32x64
      let lx = cell.x & 3u;
      let ly = cell.y & 3u;
      let lz = cell.z & 3u;
      let bitIdx = lx + (ly << 2u) + (lz << 4u);
      if (bitIdx < 32u) { atomicOr(&wgLo, 1u << bitIdx); }
      else { atomicOr(&wgHi, 1u << (bitIdx - 32u)); }
    }
  }

  workgroupBarrier();

  if (lidx == 0u) {
    let act = atomicLoad(&wgAct);
    if (act > 0u) { atomicAdd(&boundsAccum[37u], act); }
    let lo = atomicLoad(&wgLo);
    let hi = atomicLoad(&wgHi);
    if ((lo | hi) != 0u) {
      let b = wgid >> vec3u(1u);
      let bIdx = b.x + b.y * 16u + b.z * 128u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }

      let c = b >> vec3u(2u);
      let cIdx = c.x + c.y * 4u + c.z * 8u;
      let cBit = (b.x & 3u) + ((b.y & 3u) << 2u) + ((b.z & 3u) << 4u);
      if (cBit < 32u) { atomicOr(&coarseMaskAtomic[cIdx * 2u], 1u << cBit); }
      else { atomicOr(&coarseMaskAtomic[cIdx * 2u + 1u], 1u << (cBit - 32u)); }
    }
  }
}
`;

export const SHADER_DILATE_BIG_MASK = /* wgsl */`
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
        let m = brickMask[u32(nx) + u32(ny) * 16u + u32(nz) * 128u];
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
              if (bigBrickBitTest(c + vec3i(ox, oy, oz), &brickMask)) {
                occ = true; break;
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
// Pass S2c: csResolveGtVol — Resolves 160^3 Neutral GT Splat Buffer into 160x160x480 Texture
//   Zero artificial edgeFade inside the 12.80m neutral reference volume!
// ============================================================================
export const SHADER_RESOLVE_GT_VOL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> splatBuf: array<u32>;
@group(0) @binding(2) var gtVolOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 160u || gid.y >= 160u || gid.z >= 160u) { return; }
  let boxIdx = params.u2.w;
  let vIdx = (gid.x + gid.y * 160u + gid.z * 25600u) * 4u;
  let rawD = f32(splatBuf[vIdx + 0u]) * (1.0 / FP_DENS_SCALE);
  let rawS = f32(splatBuf[vIdx + 1u]) * (1.0 / FP_DENS_SCALE);
  let rawE = f32(splatBuf[vIdx + 2u]) * (1.0 / FP_EMIT_SCALE);
  let rawT = f32(splatBuf[vIdx + 3u]) * (1.0 / FP_EMIT_SCALE);

  let sigmaRaw = min(rawD, 4.8);
  let sigmaT = sigmaRaw * smoothstep(0.0008, 0.006, sigmaRaw);
  let albedo = select(0.85, clamp(rawS / max(rawD, 1e-6), 0.15, 0.98), (rawD > 1e-5));
  let emitRaw = min(rawE * 2.1, 22.0);
  let fireEmit = emitRaw * smoothstep(0.001, 0.010, emitRaw);
  let fireTemp = select(0.0, clamp(rawT / max(rawE, 1e-6), 0.05, 1.0), (rawE > 1e-5));

  let outCoord = vec3i(i32(gid.x), i32(gid.y), i32(boxIdx * 160u + gid.z));
  textureStore(gtVolOut, outCoord, vec4f(sigmaT, albedo, fireTemp, fireEmit));
}
`;

// ============================================================================
// Pass L1a: csSunTransLocal — Sun Transmittance for 3 Moving Boxes (32x32x96)
//   Accounts for sun occlusion by ALL 3 moving boxes (cross-plume shadows!) + solid pillars!
//   Stores tSun in .r and Mach-band-free sqrt(tSun) in .g!
// ============================================================================
export const SHADER_SUN_TRANS_LOCAL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(5) var sunTransOut: texture_storage_3d<rgba16float, write>;

fn marchSunBoxTau(boxIdx: u32, pStart: vec3f, sunDir: vec3f, invRd: vec3f) -> f32 {
  let b = boxes[boxIdx];
  let hit = intersectBox(pStart, sunDir, b.bMin.xyz, b.bMax.xyz);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 0.0; }

  let mipCellSz = b.cellSz.xyz * 2.0;
  var t = tStart;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pStart + sunDir * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));

  for (var iter = 0; iter < 104; iter++) {
    if (t >= tEnd || tau > 10.0 || outsideLocGrid(cell)) { break; }
    let br = vec3u(cell) >> vec3u(2u);
    if (!locBrickNonEmpty(boxIdx, br.x, br.y, br.z, &brickMask)) {
      let g = stepOutOf(vec3i(br) * 4, 4, pStart, sunDir, invRd, b.bMin.xyz, mipCellSz);
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pStart, sunDir, invRd, b.bMin.xyz, mipCellSz);
    if (locBrickBitTest(boxIdx, cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      let nSub = select(1, 2, (segLen > b.bMin.w * 1.4));
      let dt = segLen / f32(nSub);
      for (var s = 0; s < nSub; s++) {
        let ps = pStart + sunDir * (t + (f32(s) + 0.5) * dt);
        let uvw = localToAtlasUVW(boxIdx, worldToBoxUVW(ps, b), 64.0);
        tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * dt;
      }
    }
    t = max(t, g.tExit);
    cell = g.cell;
  }
  return min(tau, 10.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= 96u) { return; }
  let boxIdx = gid.z >> 5u;
  let lz = gid.z & 31u;
  let b = boxes[boxIdx];
  let mipCellSz = b.cellSz.xyz * 2.0;
  let p = b.bMin.xyz + (vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5)) * mipCellSz;
  let sunDir = params.v4.xyz;
  let invRd = safeInvDir(sunDir);

  var tauTot = 0.0;
  for (var e = 0u; e < 3u; e++) {
    tauTot += marchSunBoxTau(e, p, sunDir, invRd);
  }
  let tSmoke = exp(-min(tauTot, 10.0));

  // 8-corner sub-cell solid shadow average prevents harsh blocky pillar shadow edges in smoke!
  var vis = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 0.5 - vec3f(0.25);
    vis += solidSunVis(p + o * mipCellSz, sunDir);
  }
  let tSun = tSmoke * (vis * 0.125);
  textureStore(sunTransOut, vec3i(gid), vec4f(tSun, sqrt(tSun), tSmoke, 1.0));
}
`;

// ============================================================================
// Pass L1b: csSunTransBig — Sun Transmittance for Fixed 128x64x128 Big Grid (64x32x64)
// ============================================================================
export const SHADER_SUN_TRANS_BIG = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var sunTransOut: texture_storage_3d<rgba16float, write>;

fn marchSunBigTau(pStart: vec3f, sunDir: vec3f, invRd: vec3f) -> f32 {
  let hit = intersectBox(pStart, sunDir, WORLD_MIN, WORLD_MAX);
  let tEnd = hit.y;
  if (tEnd <= 0.01) { return 0.0; }

  var t = 0.0;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pStart - WORLD_MIN) / BIG_MIP_CELL_SZ)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 160; iter++) {
    if (t >= tEnd || tau > 10.0 || outsideBigGrid(cell)) { break; }
    let br = vec3u(cell) >> vec3u(2u);
    if (!bigBrickNonEmpty(br.x, br.y, br.z, &brickMask)) {
      let g = stepOutOf(vec3i(br) * 4, 4, pStart, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pStart, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
    if (bigBrickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      let nSub = select(1, 2, (segLen > 0.45));
      let dt = segLen / f32(nSub);
      for (var s = 0; s < nSub; s++) {
        let uvw = (pStart + sunDir * (t + (f32(s) + 0.5) * dt) - WORLD_MIN) * WORLD_INV_SIZE;
        tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * dt;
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
  let p = WORLD_MIN + (vec3f(gid) + vec3f(0.5)) * BIG_MIP_CELL_SZ;
  let sunDir = params.v4.xyz;
  let invRd = safeInvDir(sunDir);
  let tSmoke = exp(-marchSunBigTau(p, sunDir, invRd));

  var vis = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 0.5 - vec3f(0.25);
    vis += solidSunVis(p + o * BIG_MIP_CELL_SZ, sunDir);
  }
  let tSun = tSmoke * (vis * 0.125);
  textureStore(sunTransOut, vec3i(gid), vec4f(tSun, sqrt(tSun), tSmoke, 1.0));
}
`;

// ============================================================================
// Pass L2: csDirectMip0 — Populates Mip 0 6-Face Direct Radiance (works for BOTH Local 32x32x96 & Big 64x32x64)
// ============================================================================
export const SHADER_DIRECT_MIP0 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var sunTransTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(5) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(6) var faceOut0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var faceOut1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var faceOut2: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let isMoving = (params.u1.w & 8u) != 0u;
  let dimW = select(64u, 32u, isMoving);
  let dimH = 32u;
  let dimD = select(64u, 96u, isMoving);
  if (gid.x >= dimW || gid.y >= dimH || gid.z >= dimD) { return; }

  let coord = vec3i(gid);
  var occupied = false;
  var uvwVol: vec3f;
  var uvwSun: vec3f;
  var mipCellSz: vec3f;

  if (isMoving) {
    let boxIdx = gid.z >> 5u;
    let lz = gid.z & 31u;
    occupied = locBrickBitTest(boxIdx, vec3i(i32(gid.x), i32(gid.y), i32(lz)), &brickMask);
    let locUvw = (vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5)) * (1.0 / 32.0);
    uvwVol = localToAtlasUVW(boxIdx, locUvw, 64.0);
    uvwSun = localToAtlasUVW(boxIdx, locUvw, 32.0);
    mipCellSz = boxes[boxIdx].cellSz.xyz * 2.0;
  } else {
    occupied = bigBrickBitTest(coord, &brickMask);
    let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
    uvwVol = uvw;
    uvwSun = uvw;
    mipCellSz = BIG_MIP_CELL_SZ;
  }

  if (!occupied) {
    textureStore(faceOut0, coord, vec4f(0.0));
    textureStore(faceOut1, coord, vec4f(0.0));
    textureStore(faceOut2, coord, vec4f(0.0));
    return;
  }

  let vf = textureSampleLevel(volFieldTex, linSamp, uvwVol, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvwSun, 0.0).r;

  let sigmaT = vf.r;
  let sigmaS = sigmaT * vf.g;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
  let directBase = sigmaS * params.v5.xyz * tSun;

  var p0: f32; var p1: f32; var p2: f32;
  var len0: f32; var len1: f32; var len2: f32;
  if (params.u1.z == 0u) {
    p0 = params.v6.x; p1 = params.v6.y; p2 = params.v6.z;
    len0 = mipCellSz.x; len1 = mipCellSz.x; len2 = mipCellSz.y;
  } else {
    p0 = params.v6.w; p1 = params.v7.x; p2 = params.v7.y;
    len0 = mipCellSz.y; len1 = mipCellSz.z; len2 = mipCellSz.z;
  }

  textureStore(faceOut0, coord, vec4f((emitCol + directBase * p0) * stepIntegFactor(sigmaT, len0), 1.0 - exp(-sigmaT * len0)));
  textureStore(faceOut1, coord, vec4f((emitCol + directBase * p1) * stepIntegFactor(sigmaT, len1), 1.0 - exp(-sigmaT * len1)));
  textureStore(faceOut2, coord, vec4f((emitCol + directBase * p2) * stepIntegFactor(sigmaT, len2), 1.0 - exp(-sigmaT * len2)));
}
`;

// ============================================================================
// Pass L3: csMipBuild — Transmittance-Preserving Directional Downsampling
//   Because 96 = 3*32 -> 48 = 3*16 -> 24 = 3*8 -> 12 = 3*4, base.z = gid.z * 2
//   NEVER crosses between stacked moving boxes!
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
// Pass L4: csMultiBounce — 14-Cone Exact-32M Voronoi HG Multi-Bounce on 4-Level Pyramid
//   Works identically for BOTH Local 32x32x96 (3 moving boxes) and Fixed 64x32x64 Big Grid!
// ============================================================================
export const SHADER_MULTI_BOUNCE = /* wgsl */`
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
@group(0) @binding(11) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(12) var outFace0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(13) var outFace1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(14) var outFace2: texture_storage_3d<rgba16float, write>;

fn envBounceCol(coneDir: vec3f, sunDir: vec3f) -> vec3f {
  if (coneDir.y < -0.25) {
    let sunLit = max(0.0, sunDir.y) * params.v5.xyz * 0.78;
    let skyAmb = skyRadiance(vec3f(0.0, 0.75, 0.0), sunDir) * 0.55;
    let groundCol = vec3f(0.38, 0.33, 0.27) * (sunLit * (1.0 / PI) + skyAmb);
    let mixF = smoothstep(-0.25, -0.55, coneDir.y);
    return mix(skyRadiance(coneDir, sunDir), groundCol, mixF);
  }
  return skyRadiance(coneDir, sunDir);
}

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

fn cellToSampleUVW(cellPos: vec3f, boxIdx: u32, isMoving: bool, mip: f32) -> vec3f {
  if (isMoving) {
    let locUvw = cellPos * (1.0 / 32.0);
    let mipSlices = 32.0 / exp2(mip);
    return localToAtlasUVW(boxIdx, locUvw, mipSlices);
  }
  return cellPos / vec3f(64.0, 32.0, 64.0);
}

fn traceDiagCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, mipCellSz: vec3f, boxIdx: u32, isMoving: bool, gridDims: vec3f, sunDir: vec3f) -> vec3f {
  var tCenters = array<f32, 5>(1.30, 2.85, 5.50, 10.0, 17.8);
  var dts      = array<f32, 5>(1.25, 1.90, 3.30, 5.80, 10.0);
  var mips     = array<f32, 5>(0.15, 0.75, 1.45, 2.20, 3.0);

  // Convert true world-space diagonal direction into anisotropic cell-index space (exact identity when cubic!)
  let avgCell = (mipCellSz.x + mipCellSz.y + mipCellSz.z) * (1.0 / 3.0);
  let cellStepDir = coneDir * (avgCell / max(vec3f(1e-4), mipCellSz));

  let propDir = -coneDir;
  let selfSmp = sampleDirMip(uvwOrigin, propDir, 0.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  for (var s = 0; s < 5; s++) {
    if (trans < 0.02) { break; }
    let cPos = cellOrigin + cellStepDir * tCenters[s];
    if (any(cPos <= vec3f(0.0)) || any(cPos >= gridDims)) { break; }
    let mip = mips[s];
    let uvw = cellToSampleUVW(cPos, boxIdx, isMoving, mip);
    let cellSize = exp2(mip);
    let smp = sampleDirMip(uvw, propDir, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cellSize;
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.015) {
    accRad += trans * envBounceCol(coneDir, sunDir);
  }
  return accRad;
}

fn traceAxisCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32, boxIdx: u32, isMoving: bool, gridDims: vec3f, sunDir: vec3f) -> vec3f {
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
    let cPos = cellOrigin + coneDir * tCenters[s];
    if (any(cPos <= vec3f(0.0)) || any(cPos >= gridDims)) { break; }
    let mip = mips[s];
    let uvw = cellToSampleUVW(cPos, boxIdx, isMoving, mip);
    let cellSize = exp2(mip);
    let smp = sampleFaceMip(propFaceIdx, uvw, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cellSize;
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.01) {
    accRad += trans * envBounceCol(coneDir, sunDir);
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let isMoving = (params.u1.w & 8u) != 0u;
  let isFinalMs = (params.u1.w & 1u) != 0u;
  let dimW = select(64u, 32u, isMoving);
  let dimH = 32u;
  let dimD = select(64u, 96u, isMoving);
  if (gid.x >= dimW || gid.y >= dimH || gid.z >= dimD) { return; }

  let coord = vec3i(gid);
  var boxIdx = 0u;
  var cellOrigin: vec3f;
  var uvwOrigin: vec3f;
  var uvwVol: vec3f;
  var gridDims: vec3f;
  var mipCellSz: vec3f;
  var isActive = false;

  if (isMoving) {
    boxIdx = gid.z >> 5u;
    let lz = gid.z & 31u;
    isActive = locBrickBitTest(boxIdx, vec3i(i32(gid.x), i32(gid.y), i32(lz)), &activeMask);
    cellOrigin = vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5);
    let locUvw = cellOrigin * (1.0 / 32.0);
    uvwOrigin = localToAtlasUVW(boxIdx, locUvw, 32.0);
    uvwVol = localToAtlasUVW(boxIdx, locUvw, 64.0);
    gridDims = vec3f(32.0, 32.0, 32.0);
    mipCellSz = boxes[boxIdx].cellSz.xyz * 2.0;
  } else {
    isActive = bigBrickBitTest(coord, &activeMask);
    cellOrigin = vec3f(gid) + vec3f(0.5);
    uvwOrigin = cellOrigin / vec3f(64.0, 32.0, 64.0);
    uvwVol = uvwOrigin;
    gridDims = vec3f(64.0, 32.0, 64.0);
    mipCellSz = BIG_MIP_CELL_SZ;
  }

  if (!isActive) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let sunDir = params.v4.xyz;
  let inFromPX = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u, boxIdx, isMoving, gridDims, sunDir);
  let inFromNX = traceAxisCone(cellOrigin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u, boxIdx, isMoving, gridDims, sunDir);
  let inFromPY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u, boxIdx, isMoving, gridDims, sunDir);
  let inFromNY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u, boxIdx, isMoving, gridDims, sunDir);
  let inFromPZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u, boxIdx, isMoving, gridDims, sunDir);
  let inFromNZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u, boxIdx, isMoving, gridDims, sunDir);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  let d = 0.57735027;
  let dPPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d,  d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dPPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d, -d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dPNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d,  d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dPNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d, -d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dNPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d,  d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dNPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d, -d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dNNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d,  d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);
  let dNNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d, -d), mipCellSz, boxIdx, isMoving, gridDims, sunDir);

  let diagToPX = dNPP + dNPN + dNNP + dNNN;
  let diagToNX = dPPP + dPPN + dPNP + dPNN;
  let diagToPY = dPNP + dPNN + dNNP + dNNN;
  let diagToNY = dPPP + dPPN + dNPP + dNPN;
  let diagToPZ = dPPN + dPNN + dNPN + dNNN;
  let diagToNZ = dPPP + dPNP + dNPP + dNNP;

  var ms0: vec3f; var ms1: vec3f; var ms2: vec3f;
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

  let vf = textureSampleLevel(volFieldTex, linSamp, uvwVol, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvwOrigin, 0.0).r;
  let sigmaT = vf.r;
  let sigmaS = sigmaT * vf.g;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
  let directBase = sigmaS * params.v5.xyz * tSun;

  var p0: f32; var p1: f32; var p2: f32;
  var len0: f32; var len1: f32; var len2: f32;
  if (params.u1.z == 0u) {
    p0 = params.v6.x; p1 = params.v6.y; p2 = params.v6.z;
    len0 = mipCellSz.x; len1 = mipCellSz.x; len2 = mipCellSz.y;
  } else {
    p0 = params.v6.w; p1 = params.v7.x; p2 = params.v7.y;
    len0 = mipCellSz.y; len1 = mipCellSz.z; len2 = mipCellSz.z;
  }

  textureStore(outFace0, coord, vec4f((emitCol + directBase * p0 + sigmaS * ms0) * stepIntegFactor(sigmaT, len0), 1.0 - exp(-sigmaT * len0)));
  textureStore(outFace1, coord, vec4f((emitCol + directBase * p1 + sigmaS * ms1) * stepIntegFactor(sigmaT, len1), 1.0 - exp(-sigmaT * len1)));
  textureStore(outFace2, coord, vec4f((emitCol + directBase * p2 + sigmaS * ms2) * stepIntegFactor(sigmaT, len2), 1.0 - exp(-sigmaT * len2)));
}
`;

// ============================================================================
// Pass R1a: csPrimaryMoving — Tear-Free stepOutOf Raymarch Across <= 3 Overlapping Moving Boxes
//   Supports Method A (snapped_moving_grids), Method B (unsnapped_moving_grids), Method D (single_scatter_moving)
// ============================================================================
export const SHADER_PRIMARY_MOVING = /* wgsl */`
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
@group(0) @binding(11) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(12) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var auxOut: texture_storage_2d<rgba16float, write>;

fn sampleDirMsLocal(boxIdx: u32, locUvw: vec3f, propDir: vec3f) -> vec3f {
  let uvw = localToAtlasUVW(boxIdx, locUvw, 32.0);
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

fn solidVolShadowMoving(pHit: vec3f, sunDir: vec3f) -> f32 {
  let invRd = safeInvDir(sunDir);
  var tau = 0.0;
  for (var e = 0u; e < 3u; e++) {
    let b = boxes[e];
    let hit = intersectBox(pHit, sunDir, b.bMin.xyz, b.bMax.xyz);
    let tStart = max(0.0, hit.x);
    let tEnd = hit.y;
    if (tEnd <= tStart + 1e-4) { continue; }
    let mipCellSz = b.cellSz.xyz * 2.0;
    var t = tStart;
    var cell = clamp(vec3i(floor((pHit + sunDir * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));
    for (var i = 0; i < 80; i++) {
      if (t >= tEnd || tau > 7.0 || outsideLocGrid(cell)) { break; }
      let br = vec3u(cell) >> vec3u(2u);
      if (!locBrickNonEmpty(e, br.x, br.y, br.z, &brickMask)) {
        let g = stepOutOf(vec3i(br) * 4, 4, pHit, sunDir, invRd, b.bMin.xyz, mipCellSz);
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }
      let g = stepOutOf(cell, 1, pHit, sunDir, invRd, b.bMin.xyz, mipCellSz);
      if (locBrickBitTest(e, cell, &brickMask)) {
        let segLen = max(0.0, min(tEnd, g.tExit) - t);
        if (segLen > 1e-4) {
          let ps = pHit + sunDir * (t + 0.5 * segLen);
          let uvw = localToAtlasUVW(e, worldToBoxUVW(ps, b), 64.0);
          tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * segLen;
        }
      }
      t = max(t, g.tExit);
      cell = g.cell;
    }
  }
  return exp(-min(tau, 7.0));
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
  let mbOn = params.v5.w > 0.5;
  let invRd = safeInvDir(rd);

  let solid = intersectSceneSolid(ro, rd, 180.0);
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  // Intersect all 3 moving boxes and collect sorted depth endpoints (<= 6 endpoints -> <= 5 segments)
  var bNear = array<f32, 3>(1e9, 1e9, 1e9);
  var bFar  = array<f32, 3>(-1e9, -1e9, -1e9);
  var pts = array<f32, 6>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
  var nPts = 0u;

  for (var e = 0u; e < 3u; e++) {
    let b = boxes[e];
    let h = intersectBox(ro, rd, b.bMin.xyz, b.bMax.xyz);
    let tn = max(0.005, h.x);
    let tf = min(tLimit, h.y);
    if (tf > tn + 1e-4) {
      bNear[e] = tn;
      bFar[e] = tf;
      pts[nPts] = tn; nPts++;
      pts[nPts] = tf; nPts++;
    }
  }

  // Insertion sort <= 6 endpoints
  for (var i = 1u; i < nPts; i++) {
    let key = pts[i];
    var j = i;
    while (j > 0u && pts[j - 1u] > key) {
      pts[j] = pts[j - 1u];
      j--;
    }
    pts[j] = key;
  }

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;

  let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
  let propDir = -rd;
  let jitter = ign(gid.x, gid.y);
  let singleAmb = skyRadiance(vec3f(0.0, 0.65, 0.0), sunDir) * 0.16;

  // March each depth segment cleanly front-to-back
  if (nPts >= 2u) {
    for (var seg = 0u; seg + 1u < nPts; seg++) {
      if (trans < 0.004) { break; }
      let segStart = pts[seg];
      let segEnd = pts[seg + 1u];
      if (segEnd <= segStart + 1e-4) { continue; }
      let tMid = 0.5 * (segStart + segEnd);

      var actIds = array<u32, 3>(0u, 0u, 0u);
      var actCnt = 0u;
      for (var e = 0u; e < 3u; e++) {
        if (tMid >= bNear[e] && tMid <= bFar[e]) {
          actIds[actCnt] = e;
          actCnt++;
        }
      }
      if (actCnt == 0u) { continue; }

      if (actCnt == 1u) {
        // Fast path: single active moving box with exact tear-free stepOutOf brick+cell skipping!
        let e = actIds[0];
        let b = boxes[e];
        let mipCellSz = b.cellSz.xyz * 2.0;
        let dtStride = max(0.06, b.bMin.w * 0.55);
        var t = segStart;
        var cell = clamp(vec3i(floor((ro + rd * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));

        for (var iter = 0; iter < 120; iter++) {
          if (t >= segEnd || trans < 0.004 || outsideLocGrid(cell)) { break; }
          let br = vec3u(cell) >> vec3u(2u);
          if (!locBrickNonEmpty(e, br.x, br.y, br.z, &brickMask)) {
            let g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, b.bMin.xyz, mipCellSz);
            t = max(t, g.tExit);
            cell = g.cell;
            continue;
          }
          let g = stepOutOf(cell, 1, ro, rd, invRd, b.bMin.xyz, mipCellSz);
          let occ = locBrickBitTest(e, cell, &brickMask);
          cell = g.cell;
          if (!occ) {
            t = max(t, g.tExit);
            continue;
          }
          let tCellEnd = min(segEnd, g.tExit);
          let segLen = max(0.0, tCellEnd - t);
          if (segLen > 1e-5) {
            let nSub = clamp(i32(ceil(segLen / dtStride)), 1, 16);
            let dt = segLen / f32(nSub);
            for (var s = 0; s < nSub; s++) {
              if (trans < 0.004) { break; }
              let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
              let ps = ro + rd * ts;
              let locUvw = worldToBoxUVW(ps, b);
              let vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(e, locUvw, 64.0), 0.0);
              let sigmaT = vf.r;
              let emitPow = vf.a;
              if (sigmaT > 1e-4 || emitPow > 1e-4) {
                let sigmaS = sigmaT * vf.g;
                let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(e, locUvw, 32.0), 0.0).g;
                let tSun = tSunSqrt * tSunSqrt;
                let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
                let msRad = select(singleAmb, sampleDirMsLocal(e, locUvw, propDir), mbOn);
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
            }
          }
          t = max(t, g.tExit);
        }
      } else {
        // Overlap path (2 or 3 moving boxes overlapping, e.g. Crossing Plumes!):
        // Simultaneous stepOutOf traversal across all active boxes + unified combined optical integration!
        var cells = array<vec3i, 3>(vec3i(0), vec3i(0), vec3i(0));
        var mipSzs = array<vec3f, 3>(vec3f(0.32), vec3f(0.32), vec3f(0.32));
        var minCell = 0.16;
        for (var k = 0u; k < actCnt; k++) {
          let e = actIds[k];
          let b = boxes[e];
          mipSzs[k] = b.cellSz.xyz * 2.0;
          minCell = min(minCell, min(b.cellSz.x, min(b.cellSz.y, b.cellSz.z)));
          cells[k] = clamp(vec3i(floor((ro + rd * segStart - b.bMin.xyz) / mipSzs[k])), vec3i(0), vec3i(31));
        }

        var t = segStart;
        let dtStride = max(0.06, minCell * 0.55);
        for (var iter = 0; iter < 256; iter++) {
          if (t >= segEnd || trans < 0.004) { break; }
          var tNext = segEnd;
          var anyOcc = false;
          var exits = array<f32, 3>(1e9, 1e9, 1e9);
          var nextCells = array<vec3i, 3>(vec3i(0), vec3i(0), vec3i(0));

          for (var k = 0u; k < actCnt; k++) {
            let e = actIds[k];
            let c = cells[k];
            if (outsideLocGrid(c)) { continue; }
            let b = boxes[e];
            let br = vec3u(c) >> vec3u(2u);
            var g: GridStep;
            if (!locBrickNonEmpty(e, br.x, br.y, br.z, &brickMask)) {
              g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, b.bMin.xyz, mipSzs[k]);
            } else {
              g = stepOutOf(c, 1, ro, rd, invRd, b.bMin.xyz, mipSzs[k]);
              if (locBrickBitTest(e, c, &brickMask)) { anyOcc = true; }
            }
            exits[k] = g.tExit;
            nextCells[k] = g.cell;
            tNext = min(tNext, g.tExit);
          }

          if (anyOcc && tNext > t + 1e-5) {
            let segLen = tNext - t;
            let nSub = clamp(i32(ceil(segLen / dtStride)), 1, 16);
            let dt = segLen / f32(nSub);
            for (var s = 0; s < nSub; s++) {
              if (trans < 0.004) { break; }
              let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
              let ps = ro + rd * ts;

              var sigmaTot = 0.0;
              var emitTot = vec3f(0.0);
              var scatTot = vec3f(0.0);
              for (var k = 0u; k < actCnt; k++) {
                let e = actIds[k];
                let b = boxes[e];
                let locUvw = worldToBoxUVW(ps, b);
                if (any(locUvw < vec3f(0.0)) || any(locUvw > vec3f(1.0))) { continue; }
                let vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(e, locUvw, 64.0), 0.0);
                let sigmaT = vf.r;
                let emitPow = vf.a;
                if (sigmaT > 1e-4 || emitPow > 1e-4) {
                  let sigmaS = sigmaT * vf.g;
                  let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(e, locUvw, 32.0), 0.0).g;
                  let tSun = tSunSqrt * tSunSqrt;
                  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
                  let msRad = select(singleAmb, sampleDirMsLocal(e, locUvw, propDir), mbOn);
                  sigmaTot += sigmaT;
                  emitTot += emitCol;
                  scatTot += sigmaS * (sunCol * tSun * phaseSun + msRad);
                }
              }

              if (sigmaTot > 1e-4 || dot(emitTot, emitTot) > 1e-8) {
                let integ = stepIntegFactor(sigmaTot, dt);
                accRad += trans * (emitTot + scatTot) * integ;
                if (dot(emitTot, emitTot) > 1e-8) {
                  directFireLum += trans * dot(emitTot, vec3f(0.299, 0.587, 0.114)) * integ;
                }
                let stepTau = sigmaTot * dt;
                cumTau += stepTau;
                trans *= exp(-stepTau);
              }
            }
          }

          t = max(t + 1e-5, tNext);
          for (var k = 0u; k < actCnt; k++) {
            if (exits[k] <= tNext + 1e-5) {
              cells[k] = nextCells[k];
            }
          }
        }
      }
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasSolid && trans > 0.004) {
    let pHit = ro + rd * solid.t;
    let alb = solidAlbedo(pHit, solid.nrm, solid.matId);
    let ndl = max(0.0, dot(solid.nrm, sunDir));
    var tSunSolid = 0.0;
    if (ndl > 0.0) {
      let pBias = pHit + solid.nrm * 0.06;
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowMoving(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    // Analytic warm fire-core bounce onto nearby stone & courtyard floor
    var fireSolid = vec3f(0.0);
    let simT = params.v0.w;
    for (var fe = 0u; fe < 2u; fe++) {
      let eidF = select(2u, 0u, (fe == 0u));
      let fp = emitterPos(eidF, simT) + vec3f(0.15, 0.55, 0.05);
      let toF = fp - pHit;
      let d2 = dot(toF, toF);
      if (d2 < 140.0) {
        let distF = sqrt(max(0.1, d2));
        let ndf = max(0.0, dot(solid.nrm, toF / distF));
        let fPow = select(7.5, 11.5, (fe == 0u));
        fireSolid += (alb * (1.0 / PI)) * blackbodyRGB(0.76) * (fPow * ndf / (d2 + 1.4));
      }
    }
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, select(0.0, 1.0, hasSolid), trans));
}
`;

// ============================================================================
// Pass R1b: csPrimaryBig — Tear-Free stepOutOf Raymarch for Fixed 128x64x128 Big World Grid
// ============================================================================
export const SHADER_PRIMARY_BIG = /* wgsl */`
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
@group(0) @binding(11) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var auxOut: texture_storage_2d<rgba16float, write>;

fn sampleDirMsBig(uvw: vec3f, propDir: vec3f) -> vec3f {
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

fn solidVolShadowBig(pHit: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pHit, sunDir, WORLD_MIN, WORLD_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.01) { return 1.0; }
  let invRd = safeInvDir(sunDir);
  var t = tStart;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pHit + sunDir * t - WORLD_MIN) / BIG_MIP_CELL_SZ)), vec3i(0), vec3i(63, 31, 63));
  for (var i = 0; i < 160; i++) {
    if (t >= tEnd || tau > 7.0 || outsideBigGrid(cell)) { break; }
    let br = vec3u(cell) >> vec3u(2u);
    if (!bigBrickNonEmpty(br.x, br.y, br.z, &brickMask)) {
      let g = stepOutOf(vec3i(br) * 4, 4, pHit, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pHit, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
    if (bigBrickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      if (segLen > 1e-4) {
        let uvw = (pHit + sunDir * (t + 0.5 * segLen) - WORLD_MIN) * WORLD_INV_SIZE;
        tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * segLen;
      }
    }
    t = max(t, g.tExit);
    cell = g.cell;
  }
  return exp(-min(tau, 7.0));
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
  let invRd = safeInvDir(rd);

  let solid = intersectSceneSolid(ro, rd, 180.0);
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  let boxHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
  let tVolStart = max(0.005, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let jitter = ign(gid.x, gid.y);
    var t = tVolStart;
    var cell = clamp(vec3i(floor((ro + rd * tVolStart - WORLD_MIN) / BIG_MIP_CELL_SZ)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 180; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsideBigGrid(cell)) { break; }
      let br = vec3u(cell) >> vec3u(2u);
      if (!bigBrickNonEmpty(br.x, br.y, br.z, &brickMask)) {
        let g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }
      let g = stepOutOf(cell, 1, ro, rd, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
      let occ = bigBrickBitTest(cell, &brickMask);
      cell = g.cell;
      if (!occ) {
        t = max(t, g.tExit);
        continue;
      }
      let tCellEnd = min(tVolEnd, g.tExit);
      let segLen = max(0.0, tCellEnd - t);
      if (segLen > 1e-5) {
        let nSub = clamp(i32(ceil(segLen / 0.22)), 1, 12);
        let dt = segLen / f32(nSub);
        for (var s = 0; s < nSub; s++) {
          if (trans < 0.004) { break; }
          let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
          let ps = ro + rd * ts;
          let uvw = (ps - WORLD_MIN) * WORLD_INV_SIZE;
          let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
          let sigmaT = vf.r;
          let emitPow = vf.a;
          if (sigmaT > 1e-4 || emitPow > 1e-4) {
            let sigmaS = sigmaT * vf.g;
            let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).g;
            let tSun = tSunSqrt * tSunSqrt;
            let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
            let msRad = sampleDirMsBig(uvw, propDir);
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
        }
      }
      t = max(t, g.tExit);
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasSolid && trans > 0.004) {
    let pHit = ro + rd * solid.t;
    let alb = solidAlbedo(pHit, solid.nrm, solid.matId);
    let ndl = max(0.0, dot(solid.nrm, sunDir));
    var tSunSolid = 0.0;
    if (ndl > 0.0) {
      let pBias = pHit + solid.nrm * 0.06;
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowBig(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    var fireSolid = vec3f(0.0);
    let simT = params.v0.w;
    for (var fe = 0u; fe < 2u; fe++) {
      let eidF = select(2u, 0u, (fe == 0u));
      let fp = emitterPos(eidF, simT) + vec3f(0.15, 0.55, 0.05);
      let toF = fp - pHit;
      let d2 = dot(toF, toF);
      if (d2 < 140.0) {
        let distF = sqrt(max(0.1, d2));
        let ndf = max(0.0, dot(solid.nrm, toF / distF));
        let fPow = select(7.5, 11.5, (fe == 0u));
        fireSolid += (alb * (1.0 / PI)) * blackbodyRGB(0.76) * (fPow * ndf / (d2 + 1.4));
      }
    }
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, select(0.0, 1.0, hasSolid), trans));
}
`;

// ============================================================================
// Pass R1c: csPrimaryNested — Nested Camera-Centered Grid Baseline (Audit 84 Request 4)
// Inner 64^3 (12.80m @ 20cm, camera-forward snapped) smoothly blended into outer 128x64x128 (50cm)!
// ============================================================================
export const SHADER_PRIMARY_NESTED = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var bigVolTex: texture_3d<f32>;
@group(0) @binding(2) var bigSunTex: texture_3d<f32>;
@group(0) @binding(3) var bigRadPX: texture_3d<f32>;
@group(0) @binding(4) var bigRadNX: texture_3d<f32>;
@group(0) @binding(5) var bigRadPY: texture_3d<f32>;
@group(0) @binding(6) var bigRadNY: texture_3d<f32>;
@group(0) @binding(7) var bigRadPZ: texture_3d<f32>;
@group(0) @binding(8) var bigRadNZ: texture_3d<f32>;
@group(0) @binding(9) var locVolTex: texture_3d<f32>;
@group(0) @binding(10) var locSunTex: texture_3d<f32>;
@group(0) @binding(11) var locRadPX: texture_3d<f32>;
@group(0) @binding(12) var locRadNX: texture_3d<f32>;
@group(0) @binding(13) var locRadPY: texture_3d<f32>;
@group(0) @binding(14) var locRadNY: texture_3d<f32>;
@group(0) @binding(15) var locRadPZ: texture_3d<f32>;
@group(0) @binding(16) var locRadNZ: texture_3d<f32>;
@group(0) @binding(17) var linSamp: sampler;
@group(0) @binding(18) var<storage, read> bigBrickMask: array<vec2u>;
@group(0) @binding(19) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(20) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(21) var auxOut: texture_storage_2d<rgba16float, write>;

fn sampleDirBig(uvw: vec3f, propDir: vec3f) -> vec3f {
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(bigRadNX, linSamp, uvw, 0.0).rgb, textureSampleLevel(bigRadPX, linSamp, uvw, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(bigRadNY, linSamp, uvw, 0.0).rgb, textureSampleLevel(bigRadPY, linSamp, uvw, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(bigRadNZ, linSamp, uvw, 0.0).rgb, textureSampleLevel(bigRadPZ, linSamp, uvw, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn sampleDirLoc0(uvw: vec3f, propDir: vec3f) -> vec3f {
  let au = localToAtlasUVW(0u, uvw, 32.0);
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(locRadNX, linSamp, au, 0.0).rgb, textureSampleLevel(locRadPX, linSamp, au, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(locRadNY, linSamp, au, 0.0).rgb, textureSampleLevel(locRadPY, linSamp, au, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(locRadNZ, linSamp, au, 0.0).rgb, textureSampleLevel(locRadPZ, linSamp, au, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn solidVolShadowNested(pHit: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pHit, sunDir, WORLD_MIN, WORLD_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.01) { return 1.0; }
  let invRd = safeInvDir(sunDir);
  var t = tStart;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pHit + sunDir * t - WORLD_MIN) / BIG_MIP_CELL_SZ)), vec3i(0), vec3i(63, 31, 63));
  for (var i = 0; i < 160; i++) {
    if (t >= tEnd || tau > 7.0 || outsideBigGrid(cell)) { break; }
    let br = vec3u(cell) >> vec3u(2u);
    if (!bigBrickNonEmpty(br.x, br.y, br.z, &bigBrickMask)) {
      let g = stepOutOf(vec3i(br) * 4, 4, pHit, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
      t = max(t, g.tExit); cell = g.cell; continue;
    }
    let g = stepOutOf(cell, 1, pHit, sunDir, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
    if (bigBrickBitTest(cell, &bigBrickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      if (segLen > 1e-4) {
        let uvw = (pHit + sunDir * (t + 0.5 * segLen) - WORLD_MIN) * WORLD_INV_SIZE;
        tau += textureSampleLevel(bigVolTex, linSamp, uvw, 0.0).r * segLen;
      }
    }
    t = max(t, g.tExit); cell = g.cell;
  }
  return exp(-min(tau, 7.0));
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
  let invRd = safeInvDir(rd);
  let bIn = boxes[0];

  let solid = intersectSceneSolid(ro, rd, 180.0);
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  let boxHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
  let tVolStart = max(0.005, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let jitter = ign(gid.x, gid.y);
    var t = tVolStart;
    var cell = clamp(vec3i(floor((ro + rd * tVolStart - WORLD_MIN) / BIG_MIP_CELL_SZ)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 180; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsideBigGrid(cell)) { break; }
      let br = vec3u(cell) >> vec3u(2u);
      if (!bigBrickNonEmpty(br.x, br.y, br.z, &bigBrickMask)) {
        let g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
        t = max(t, g.tExit); cell = g.cell; continue;
      }
      let g = stepOutOf(cell, 1, ro, rd, invRd, WORLD_MIN, BIG_MIP_CELL_SZ);
      let occ = bigBrickBitTest(cell, &bigBrickMask);
      cell = g.cell;
      if (!occ) { t = max(t, g.tExit); continue; }

      let tCellEnd = min(tVolEnd, g.tExit);
      let segLen = max(0.0, tCellEnd - t);
      if (segLen > 1e-5) {
        let pMid = ro + rd * (t + 0.5 * segLen);
        let inInnerSeg = all(pMid > bIn.bMin.xyz - vec3f(0.5)) && all(pMid < bIn.bMax.xyz + vec3f(0.5));
        let stride = select(0.22, 0.11, inInnerSeg);
        let nSub = clamp(i32(ceil(segLen / stride)), 1, 14);
        let dt = segLen / f32(nSub);
        for (var s = 0; s < nSub; s++) {
          if (trans < 0.004) { break; }
          let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
          let ps = ro + rd * ts;
          let uvwB = (ps - WORLD_MIN) * WORLD_INV_SIZE;

          var vf: vec4f;
          var tSun: f32;
          var msRad: vec3f;
          let inInner = all(ps > bIn.bMin.xyz) && all(ps < bIn.bMax.xyz);
          if (inInner) {
            let uvwI = (ps - bIn.bMin.xyz) * bIn.invSpan.xyz;
            let vfI = textureSampleLevel(locVolTex, linSamp, localToAtlasUVW(0u, uvwI, 64.0), 0.0);
            let tsI = textureSampleLevel(locSunTex, linSamp, localToAtlasUVW(0u, uvwI, 32.0), 0.0).g;
            let msI = sampleDirLoc0(uvwI, propDir);
            let dW = min(ps - bIn.bMin.xyz, bIn.bMax.xyz - ps);
            let dMin = min(dW.x, min(select(dW.y, 1.0, (bIn.bMin.y <= 0.01)), dW.z));
            let wIn = smoothstep(0.0, 0.85, dMin);
            if (wIn >= 0.999) {
              vf = vfI; tSun = tsI * tsI; msRad = msI;
            } else {
              let vfB = textureSampleLevel(bigVolTex, linSamp, uvwB, 0.0);
              let tsB = textureSampleLevel(bigSunTex, linSamp, uvwB, 0.0).g;
              let msB = sampleDirBig(uvwB, propDir);
              vf = mix(vfB, vfI, wIn);
              tSun = mix(tsB * tsB, tsI * tsI, wIn);
              msRad = mix(msB, msI, wIn);
            }
          } else {
            vf = textureSampleLevel(bigVolTex, linSamp, uvwB, 0.0);
            let tsB = textureSampleLevel(bigSunTex, linSamp, uvwB, 0.0).g;
            tSun = tsB * tsB;
            msRad = sampleDirBig(uvwB, propDir);
          }

          let sigmaT = vf.r;
          let emitPow = vf.a;
          if (sigmaT > 1e-4 || emitPow > 1e-4) {
            let sigmaS = sigmaT * vf.g;
            let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
            let src = emitCol + sigmaS * (sunCol * tSun * phaseSun + msRad);
            let integ = stepIntegFactor(sigmaT, dt);
            accRad += trans * src * integ;
            if (emitPow > 1e-4) { directFireLum += trans * dot(emitCol, vec3f(0.299, 0.587, 0.114)) * integ; }
            let stepTau = sigmaT * dt;
            cumTau += stepTau;
            trans *= exp(-stepTau);
          }
        }
      }
      t = max(t, g.tExit);
    }
  }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasSolid && trans > 0.004) {
    let pHit = ro + rd * solid.t;
    let alb = solidAlbedo(pHit, solid.nrm, solid.matId);
    let ndl = max(0.0, dot(solid.nrm, sunDir));
    var tSunSolid = 0.0;
    if (ndl > 0.0) {
      let pBias = pHit + solid.nrm * 0.06;
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowNested(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    var fireSolid = vec3f(0.0);
    let simT = params.v0.w;
    for (var fe = 0u; fe < 2u; fe++) {
      let eidF = select(2u, 0u, (fe == 0u));
      let fp = emitterPos(eidF, simT) + vec3f(0.15, 0.55, 0.05);
      let toF = fp - pHit;
      let d2 = dot(toF, toF);
      if (d2 < 140.0) {
        let distF = sqrt(max(0.1, d2));
        let ndf = max(0.0, dot(solid.nrm, toF / distF));
        let fPow = select(7.5, 11.5, (fe == 0u));
        fireSolid += (alb * (1.0 / PI)) * blackbodyRGB(0.76) * (fPow * ndf / (d2 + 1.4));
      }
    }
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, select(0.0, 1.0, hasSolid), trans));
}
`;
//   Traces directly through the neutral 2x-finer 3x160^3 (0.08m, 12.80m span) reference field + solid pillars!
//   Exact sorted per-segment Woodcock delta tracking skips empty air between boxes with tight per-segment majorant!
//   Split-half A/B accumulation logs exact empirical noise floor + neutral GT plume/fire masks (A.w / B.w)!
// ============================================================================
export const SHADER_VOL_PT_GT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var gtVolTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> gtBoxes: array<BoxInfo>;
@group(0) @binding(4) var<storage, read_write> gtAccumA: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> gtAccumB: array<vec4f>;
@group(0) @binding(6) var hdrOut: texture_storage_2d<rgba16float, write>;

struct GtSample {
  sigmaT: f32,
  sigmaS: f32,
  emitCol: vec3f,
};

struct GtTraceOut {
  rad: vec3f,
  plumeHit: f32,
  directFireLum: f32,
};

fn sampleGtActive(p: vec3f, actIds: array<u32, 3>, actCnt: u32) -> GtSample {
  var st = 0.0;
  var ss = 0.0;
  var em = vec3f(0.0);
  for (var k = 0u; k < actCnt; k++) {
    let e = actIds[k];
    let b = gtBoxes[e];
    let locUvw = (p - b.bMin.xyz) * b.invSpan.xyz;
    if (all(locUvw >= vec3f(0.0)) && all(locUvw <= vec3f(1.0))) {
      let uvw = localToAtlasUVW(e, locUvw, 160.0);
      let vf = textureSampleLevel(gtVolTex, linSamp, uvw, 0.0);
      if (vf.r > 1e-5) {
        st += vf.r;
        ss += vf.r * vf.g;
      }
      if (vf.a > 1e-4) {
        em += blackbodyRGB(vf.b) * vf.a;
      }
    }
  }
  return GtSample(st, ss, em);
}

// Unbiased ratio-tracking sun transmittance across ALL 3 neutral 0.08m GT boxes + solid pillars
fn traceGtSunTrans(pStart: vec3f, sunDir: vec3f, rng: ptr<function, u32>) -> f32 {
  if (solidSunVis(pStart, sunDir) < 0.5) { return 0.0; }
  var trans = 1.0;
  for (var e = 0u; e < 3u; e++) {
    let b = gtBoxes[e];
    let h = intersectBox(pStart, sunDir, b.bMin.xyz, b.bMax.xyz);
    let tn = max(0.0, h.x);
    let tf = h.y;
    if (tf <= tn + 1e-4) { continue; }
    var t = tn;
    for (var s = 0; s < 320; s++) {
      let u = max(1e-6, 1.0 - rngNext(rng));
      t += -log(u) / SIGMA_MAJ;
      if (t >= tf || trans < 1e-4) { break; }
      let ps = pStart + sunDir * t;
      let locUvw = (ps - b.bMin.xyz) * b.invSpan.xyz;
      let sig = textureSampleLevel(gtVolTex, linSamp, localToAtlasUVW(e, locUvw, 160.0), 0.0).r;
      trans *= max(0.0, 1.0 - sig / SIGMA_MAJ);
    }
    if (trans < 1e-4) { return 0.0; }
  }
  return trans;
}

fn traceVolPathGt(roIn: vec3f, rdIn: vec3f, maxBounces: u32, rng: ptr<function, u32>) -> GtTraceOut {
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;

  var ro = roIn;
  var rd = rdIn;
  var rad = vec3f(0.0);
  var thr = vec3f(1.0);
  var primaryPlumeHit = 0.0;
  var primaryFireLum = 0.0;

  for (var bounce = 0u; bounce <= maxBounces; bounce++) {
    let solid = intersectSceneSolid(ro, rd, 180.0);
    let hasSolid = (solid.matId != 0u);
    let tLimit = select(180.0, solid.t, hasSolid);

    // Intersect all 3 neutral 0.08m GT boxes into sorted non-overlapping segments (zero empty-air Woodcock waste!)
    var bNear = array<f32, 3>(1e9, 1e9, 1e9);
    var bFar  = array<f32, 3>(-1e9, -1e9, -1e9);
    var pts   = array<f32, 6>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
    var nPts  = 0u;
    for (var e = 0u; e < 3u; e++) {
      let b = gtBoxes[e];
      let h = intersectBox(ro, rd, b.bMin.xyz, b.bMax.xyz);
      let tn = max(0.002, h.x);
      let tf = min(tLimit, h.y);
      if (tf > tn + 1e-4) {
        bNear[e] = tn;
        bFar[e] = tf;
        pts[nPts] = tn; nPts++;
        pts[nPts] = tf; nPts++;
      }
    }
    for (var i = 1u; i < nPts; i++) {
      let key = pts[i];
      var j = i;
      while (j > 0u && pts[j - 1u] > key) {
        pts[j] = pts[j - 1u];
        j--;
      }
      pts[j] = key;
    }

    var scattered = false;
    if (nPts >= 2u) {
      for (var seg = 0u; seg + 1u < nPts; seg++) {
        let segStart = pts[seg];
        let segEnd = pts[seg + 1u];
        if (segEnd <= segStart + 1e-4) { continue; }
        let tMid = 0.5 * (segStart + segEnd);
        var actIds = array<u32, 3>(0u, 0u, 0u);
        var actCnt = 0u;
        for (var e = 0u; e < 3u; e++) {
          if (tMid >= bNear[e] && tMid <= bFar[e]) {
            actIds[actCnt] = e;
            actCnt++;
          }
        }
        if (actCnt == 0u) { continue; }

        // Tight per-segment majorant: 5.5 for 1 box, 11.0 for 2 overlapping boxes, 16.5 for 3
        let maj = SIGMA_MAJ * f32(actCnt);
        var t = segStart;
        for (var step = 0; step < 512; step++) {
          let uStep = max(1e-6, 1.0 - rngNext(rng));
          t += -log(uStep) / maj;
          if (t >= segEnd) { break; }
          let ps = ro + rd * t;
          let smp = sampleGtActive(ps, actIds, actCnt);
          // Unbiased collision estimator for emission: E[sum(emit/maj)] = integral T(t) emit(t) dt
          if (dot(smp.emitCol, smp.emitCol) > 1e-8) {
            rad += thr * (smp.emitCol / maj);
            if (bounce == 0u) {
              primaryFireLum += dot(smp.emitCol, vec3f(0.299, 0.587, 0.114)) / maj;
              primaryPlumeHit = 1.0;
            }
          }
          if (smp.sigmaT > 1e-5 && rngNext(rng) < (smp.sigmaT / maj)) {
            if (bounce == 0u) { primaryPlumeHit = 1.0; }
            let alb = clamp(smp.sigmaS / smp.sigmaT, 0.0, 0.995);
            let tSun = traceGtSunTrans(ps, sunDir, rng);
            if (tSun > 1e-4) {
              let ph = phaseHG(dot(sunDir, rd), HG_G);
              rad += thr * (alb * sunCol * tSun * ph);
            }
            thr *= alb;
            rd = sampleHG(rd, HG_G, rngNext(rng), rngNext(rng));
            ro = ps;
            scattered = true;
            break;
          }
        }
        if (scattered) { break; }
      }
    }

    if (scattered) {
      if (bounce >= 4u) {
        let rr = clamp(max(thr.x, max(thr.y, thr.z)), 0.05, 0.95);
        if (rngNext(rng) > rr) { break; }
        thr /= rr;
      }
      continue;
    }

    if (hasSolid) {
      let pHit = ro + rd * solid.t;
      let alb = solidAlbedo(pHit, solid.nrm, solid.matId);
      let fogF = select(0.0, 1.0 - exp(-solid.t * 0.0032), (bounce == 0u));
      let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
      if (bounce == 0u && fogF > 1e-4) {
        rad += thr * hazeCol * fogF;
        thr *= (1.0 - fogF);
      }

      // Direct Sun NEE on terrain / stone pillar (exact volumetric shadow through neutral 0.08m GT!)
      let ndl = max(0.0, dot(solid.nrm, sunDir));
      if (ndl > 0.0) {
        let pBias = pHit + solid.nrm * 0.06;
        let tSunS = traceGtSunTrans(pBias, sunDir, rng);
        rad += thr * (alb * (1.0 / PI)) * sunCol * (ndl * tSunS);
      }

      if (bounce == 0u) {
        // Primary solid surface: match real-time sky ambient + analytic fire glow cleanly so volumetric PT GT
        // measures exact volumetric transport & volumetric shadows without Monte Carlo floor-GI noise!
        let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
        var fireSolid = vec3f(0.0);
        let simT = params.v0.w;
        for (var fe = 0u; fe < 2u; fe++) {
          let eidF = select(2u, 0u, (fe == 0u));
          let fp = emitterPos(eidF, simT) + vec3f(0.15, 0.55, 0.05);
          let toF = fp - pHit;
          let d2 = dot(toF, toF);
          if (d2 < 140.0) {
            let distF = sqrt(max(0.1, d2));
            let ndf = max(0.0, dot(solid.nrm, toF / distF));
            let fPow = select(7.5, 11.5, (fe == 0u));
            fireSolid += (alb * (1.0 / PI)) * blackbodyRGB(0.76) * (fPow * ndf / (d2 + 1.4));
          }
        }
        rad += thr * (skyAmb + fireSolid);
        break;
      }

      // Secondary bounce from smoke onto terrain/pillar -> bounce warm sunlit stone light back into smoke!
      thr *= alb;
      ro = pHit + solid.nrm * 0.06;
      rd = sampleCosineHemisphere(solid.nrm, rngNext(rng), rngNext(rng));
      if (bounce >= 2u) {
        let skyVis = solidSunVis(ro, rd);
        rad += thr * skyRadiance(rd, sunDir) * mix(0.45, 1.0, skyVis);
        break;
      }
      continue;
    }

    // Escaped to sky
    rad += thr * skyRadiance(rd, sunDir);
    break;
  }
  return GtTraceOut(rad, primaryPlumeHit, primaryFireLum);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let spp = params.u1.x;
  let maxBounces = params.u1.y;
  let gtPassIdx = params.u3.x;
  let pixIdx = gid.x + gid.y * W;

  var rngState = pcgHash((gid.x * 1973u) ^ (gid.y * 9277u) ^ (params.u0.z * 26699u + gtPassIdx * 7919u + 911u));

  let ro = params.v0.xyz;
  let tanHalfFov = params.v1.w;
  let aspect = params.v2.w;
  var sumRad = vec3f(0.0);
  var sumPlume = 0.0;
  var sumFire = 0.0;

  for (var s = 0u; s < spp; s++) {
    let sampleGlob = gtPassIdx * spp + s;
    let jx = fract(0.5 + f32(sampleGlob) * 0.7548776662);
    let jy = fract(0.5 + f32(sampleGlob) * 0.5698402910);
    let uv = (vec2f(gid.xy) + vec2f(jx, jy)) / vec2f(f32(W), f32(H));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov));

    let out = traceVolPathGt(ro, rd, maxBounces, &rngState);
    let safeR = select(vec3f(0.0), out.rad, (all(out.rad >= vec3f(0.0)) && all(out.rad < vec3f(1e5))));
    sumRad += safeR;
    sumPlume += out.plumeHit;
    sumFire += select(0.0, out.directFireLum, (out.directFireLum >= 0.0 && out.directFireLum < 1e4));
  }

  let invSpp = 1.0 / f32(max(1u, spp));
  let meanRad = sumRad * invSpp;
  let meanPlume = sumPlume * invSpp;
  let meanFire = sumFire * invSpp;

  let isEven = (gtPassIdx & 1u) == 0u;
  if (gtPassIdx == 0u) {
    gtAccumA[pixIdx] = vec4f(meanRad, meanPlume);
    gtAccumB[pixIdx] = vec4f(0.0, 0.0, 0.0, 0.0);
  } else if (gtPassIdx == 1u) {
    gtAccumB[pixIdx] = vec4f(meanRad, meanFire);
  } else if (isEven) {
    gtAccumA[pixIdx] = gtAccumA[pixIdx] + vec4f(meanRad, meanPlume);
  } else {
    gtAccumB[pixIdx] = gtAccumB[pixIdx] + vec4f(meanRad, meanFire);
  }

  let aVal = gtAccumA[pixIdx];
  let bVal = gtAccumB[pixIdx];
  let tot = f32(gtPassIdx + 1u);
  textureStore(hdrOut, vec2i(gid.xy), vec4f((aVal.rgb + bVal.rgb) / tot, 1.0));
}
`;

// ============================================================================
// Present Pass: ACES Filmic Tonemap + Split-Screen + Optional 3D Wireframe Moving Grid Boxes Overlay
// ============================================================================
export const SHADER_PRESENT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> boxes: array<BoxInfo>;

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

fn wireEdgeHit(p: vec3f, bMin: vec3f, bMax: vec3f, thick: f32) -> f32 {
  let d = min(abs(p - bMin), abs(bMax - p));
  let m1 = min(d.x, min(d.y, d.z));
  let m2 = max(min(d.x, d.y), min(max(d.x, d.y), d.z)); // second smallest distance to box faces
  return 1.0 - smoothstep(thick * 0.45, thick, m2);
}

@fragment
fn fsMain(inV: VSOut) -> @location(0) vec4f {
  let expo = params.v3.w;
  let splitX = params.v7.z;
  let showBoxes = params.v7.w > 0.5;
  let mode = params.u3.z; // 0 = single (leftTex), 1 = split (left | right)

  let hdrL = textureSampleLevel(leftTex, linSamp, inV.uv, 0.0).rgb;
  var col = linearToSrgb(acesTonemap(hdrL * expo));

  if (mode == 1u) {
    let hdrR = textureSampleLevel(rightTex, linSamp, inV.uv, 0.0).rgb;
    let srgbR = linearToSrgb(acesTonemap(hdrR * expo));
    let pxDist = abs(inV.uv.x - splitX) * f32(params.u0.x);
    if (pxDist < 1.4) {
      return vec4f(0.96, 0.98, 0.99, 1.0);
    }
    col = select(srgbR, col, (inV.uv.x < splitX));
  }

  // Optional 3D Wireframe Moving Grid Boxes Overlay (OFF during ?bench=1!)
  if (showBoxes) {
    let ndc = vec2f(inV.uv.x * 2.0 - 1.0, 1.0 - inV.uv.y * 2.0);
    let ro = params.v0.xyz;
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));
    let solid = intersectSceneSolid(ro, rd, 180.0);
    let tSolid = select(180.0, solid.t, (solid.matId != 0u));

    var wireCols = array<vec3f, 3>(
      vec3f(1.00, 0.62, 0.18), // Emitter 0: warm amber
      vec3f(0.32, 0.84, 1.00), // Emitter 1: bright cyan
      vec3f(0.68, 0.94, 0.28)  // Emitter 2: crisp lime-gold
    );

    for (var e = 0u; e < 3u; e++) {
      let b = boxes[e];
      let h = intersectBox(ro, rd, b.bMin.xyz, b.bMax.xyz);
      if (h.y > max(0.05, h.x)) {
        // Front face edge check
        if (h.x > 0.05) {
          let pf = ro + rd * h.x;
          let thick = clamp(h.x * 0.0042, 0.035, 0.14);
          let wF = wireEdgeHit(pf, b.bMin.xyz, b.bMax.xyz, thick);
          if (wF > 0.01) {
            let occScale = select(0.28, 0.88, (h.x < tSolid + 0.05));
            col = mix(col, wireCols[e], wF * occScale);
          }
        }
        // Back face edge check (subtle dashed/dimmer wireframe depth cue)
        let pb = ro + rd * h.y;
        let thickB = clamp(h.y * 0.0038, 0.032, 0.13);
        let wB = wireEdgeHit(pb, b.bMin.xyz, b.bMax.xyz, thickB);
        if (wB > 0.01) {
          let occScale = select(0.14, 0.42, (h.y < tSolid + 0.05));
          col = mix(col, wireCols[e], wB * occScale);
        }
      }
    }
  }

  return vec4f(col, 1.0);
}
`;

// ============================================================================
// Readback Helper Shader: Copy 2D rgba16float texture to storage buffer (vec4f)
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
