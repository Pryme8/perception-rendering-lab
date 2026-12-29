// Unified Sparse Hash Brick-Pool Multi-Bounce Volumetric Media System — WebGPU Shaders
// Zero Fixed OR Moving Boxes!
// Compares 4 real-time methods on the EXACT same 32,768 grid-free Lagrangian particles (6 moving emitters):
//   Method A: sparse_brick_pool          (Ours: unified spatial-hash 8^3 density + 4^3 6-face radiance brick pool, 16 cm unbounded)
//   Method B: snapped_moving_boxes_fixed (6x64^3 snapped 10.24m moving boxes + Fable's continuous unsnapped edgeFade fix)
//   Method C: nested_camera_clipmap      (2x64^3 nested camera-forward clipmap: inner 10.24m @ 16cm + outer 64x24x64m @ 1m)
//   Method D: single_scatter_sparse      (Same sparse brick pool, single-scatter only — isolates multi-bounce gain)
// Neutral Reference: vol_pt_gt (1024-spp 12-bounce HG g=0.65 Delta-Tracking PT on neutral phase-shifted 0.08m sparse field, 100% capture)

export const NUM_PARTICLES = 32768;
export const NUM_EMITTERS = 6;

// ============================================================================
// Method A/D: Unified Sparse Hash Brick Pool Dimensions
// ============================================================================
export const CELL_SZ = 0.16;             // 16 cm density voxels (8^3 per brick = 1.28 m)
export const RAD_CELL_SZ = 0.32;         // 32 cm mip0 radiance cells (4^3 per brick = 1.28 m)
export const BRICK_SPAN = 1.28;          // 8 * 0.16 m = 4 * 0.32 m
export const MAX_BRICKS = 2048;          // 2048 * 512 * 8B = 8.0 MB density; 2048 * 64 * 6 * 8B = 6.0 MB per radiance pool
export const HASH_SIZE = 16384;          // Open-addressed hash table: 16384 * 8B = 128 KB (keys + slots)

export const MAX_SUPER3 = 1024;          // 2.56 m super-bricks (mip3)
export const SUPER3_HASH_SIZE = 4096;
export const MAX_SUPER4 = 512;           // 5.12 m super-bricks (mip4)
export const SUPER4_HASH_SIZE = 2048;

export const MACRO_W = 32;               // 32 * 2.56 m = 81.92 m (-40.96 .. +40.96)
export const MACRO_H = 16;               // 16 * 2.56 m = 40.96 m (0 .. +40.96)
export const MACRO_D = 32;
export const MACRO_MIN = [-40.96, 0.0, -40.96];

// Packed buffer offsets (u32 indices) for hashTablesBuf (<= 7 storage buffers per stage)
export const HT_OFF_KEYS    = 0;                       // 16384 u32
export const HT_OFF_SLOTS   = 16384;                   // 16384 u32
export const HT_OFF_FLAGS   = 32768;                   // 16384 u32 (1u = core, 0u = halo)
export const HT_OFF_S3_KEYS = 49152;                   // 4096 u32
export const HT_OFF_S3_SLOTS = 53248;                  // 4096 u32
export const HT_OFF_S4_KEYS = 57344;                   // 2048 u32
export const HT_OFF_S4_SLOTS = 59392;                  // 2048 u32
export const HT_TOTAL_U32   = 61440;                   // 240 KB total

// Packed buffer offsets (u32 indices) for brickMetaBuf
export const BM_OFF_COUNTERS      = 0;                 // 16 u32
export const BM_OFF_ACTIVE_BRICKS = 16;                // 2048 * 4 = 8192 u32 (bx, by, bz, flags)
export const BM_OFF_NEIGHBORS     = 8208;              // 2048 * 27 = 55296 u32
export const BM_OFF_OCC_MASK      = 63504;             // 2048 * 2 = 4096 u32
export const BM_OFF_DILATED_MASK  = 67600;             // 2048 * 2 = 4096 u32
export const BM_OFF_MACRO_GRID    = 71696;             // 32*16*32 = 16384 u32
export const BM_OFF_SUPER_MACRO   = 88080;             // 64 u32 (16*8*16 = 2048 bits)
export const BM_OFF_SUPER3_COORDS = 88144;             // 1024 * 4 = 4096 u32
export const BM_OFF_SUPER4_COORDS = 92240;             // 512 * 4 = 2048 u32
export const BM_TOTAL_U32         = 94288;             // 368.3 KB total

// Packed buffer offsets (vec2u indices) for radMipsBuf
export const RM_OFF_MIP1 = 0;                          // 2048 * 8 * 6 = 98304 vec2u
export const RM_OFF_MIP2 = 98304;                      // 2048 * 1 * 6 = 12288 vec2u
export const RM_OFF_MIP3 = 110592;                     // 1024 * 1 * 6 = 6144 vec2u
export const RM_OFF_MIP4 = 116736;                     // 512 * 1 * 6 = 3072 vec2u
export const RM_TOTAL_VEC2U = 119808;                  // 936 KB total

// ============================================================================
// Method B: Snapped Moving Boxes (6x64^3 + Fable's continuous unsnapped edgeFade)
// ============================================================================
export const NUM_BOXES = 6;
export const LOC_W = 64;
export const LOC_H = 64;
export const LOC_D = 64;
export const LOC_MIP0_W = 32;
export const LOC_MIP0_H = 32;
export const LOC_MIP0_D = 32;
export const LOC_BRICKS_PER_BOX = 512;   // 8^3
export const LOC_CELL_SZ = 0.16;
export const LOC_SPAN = 10.24;

// ============================================================================
// Method C: Nested Camera Clipmap (2x64^3: Inner 10.24m @ 16cm + Outer 64x24x64m @ 1m)
// ============================================================================
export const CLIP_NUM_LEVELS = 2;
export const CLIP_W = 64;
export const CLIP_H = 64;
export const CLIP_D = 64;
export const CLIP_MIP0_W = 32;
export const CLIP_MIP0_H = 32;
export const CLIP_MIP0_D = 32;
export const CLIP_INNER_SPAN = 10.24;
export const CLIP_INNER_CELL = 0.16;
export const CLIP_FOCUS_DIST = 11.5;

export const WORLD_MIN = [-32.0, 0.0, -32.0];
export const WORLD_MAX = [ 32.0, 24.0, 32.0];

// ============================================================================
// Neutral GT: Phase-shifted 0.08m Sparse Brick Field (100% particle capture across entire valley!)
// ============================================================================
export const GT_CELL_SZ = 0.08;          // 8 cm (2x finer per axis than 16 cm sparse pool!)
export const GT_BRICK_SPAN = 0.64;       // 8^3 * 0.08 m = 0.64 m
export const MAX_GT_BRICKS = 10240;      // 10240 * 512 * 8B = 40 MB density, 80 MB splat (< 128 MB default limit)
export const GT_LUT_W = 128;             // 128 * 0.64 = 81.92 m (-40.96 .. +40.96)
export const GT_LUT_H = 48;              // 48 * 0.64 = 30.72 m (0 .. 30.72)
export const GT_LUT_D = 128;
export const GT_LUT_TOTAL = GT_LUT_W * GT_LUT_H * GT_LUT_D; // 786,432 slots (3.0 MB u32)
export const GT_COARSE_W = 32;           // 32 * 2.56 m = 81.92 m
export const GT_COARSE_H = 12;           // 12 * 2.56 m = 30.72 m
export const GT_COARSE_D = 32;
export const GT_COARSE_WORDS = (GT_COARSE_W * GT_COARSE_H * GT_COARSE_D) / 32; // 384 u32 = 1.5 KB
export const GT_ORIGIN_SHIFT = [0.037, 0.023, 0.041];

export const HG_G = 0.65;

// Exact 32M-direction 14-cone Voronoi HG weights for g = 0.65 (sum = 1.000000)
export const HG14_EXACT32M = {
  cardFwd:  0.453553,
  diagFwd:  0.093875,
  cardSide: 0.025960,
  diagBack: 0.014483,
  cardBack: 0.009175,
};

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
// Shared WGSL Core
// ============================================================================
const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;
const HG_G: f32 = 0.65;

const NUM_PARTICLES: u32 = 32768u;
const NUM_EMITTERS: u32 = 6u;
const NUM_BOXES: u32 = 6u;

const WORLD_MIN: vec3f = vec3f(-32.0, 0.0, -32.0);
const WORLD_MAX: vec3f = vec3f( 32.0, 24.0, 32.0);

// Sparse brick pool constants
const CELL_SZ: f32 = 0.16;
const INV_CELL_SZ: f32 = 6.25;
const RAD_CELL_SZ: f32 = 0.32;
const INV_RAD_CELL_SZ: f32 = 3.125;
const BRICK_SPAN: f32 = 1.28;
const INV_BRICK_SPAN: f32 = 0.78125;
const MAX_BRICKS: u32 = 2048u;
const HASH_SIZE: u32 = 16384u;
const HASH_MASK: u32 = 16383u;

const MAX_SUPER3: u32 = 1024u;
const S3_HASH_SIZE: u32 = 4096u;
const S3_HASH_MASK: u32 = 4095u;
const MAX_SUPER4: u32 = 512u;
const S4_HASH_SIZE: u32 = 2048u;
const S4_HASH_MASK: u32 = 2047u;

const MACRO_W: i32 = 32;
const MACRO_H: i32 = 16;
const MACRO_D: i32 = 32;
const MACRO_MIN: vec3f = vec3f(-40.96, 0.0, -40.96);
const MACRO_MAX: vec3f = vec3f( 40.96, 40.96, 40.96);
const MACRO_CELL_SZ: f32 = 2.56;
const SUPER_MACRO_SZ: f32 = 5.12;

const HT_OFF_KEYS: u32     = 0u;
const HT_OFF_SLOTS: u32    = 16384u;
const HT_OFF_FLAGS: u32    = 32768u;
const HT_OFF_S3_KEYS: u32  = 49152u;
const HT_OFF_S3_SLOTS: u32 = 53248u;
const HT_OFF_S4_KEYS: u32  = 57344u;
const HT_OFF_S4_SLOTS: u32 = 59392u;

const BM_OFF_COUNTERS: u32      = 0u;
const BM_OFF_ACTIVE_BRICKS: u32 = 16u;
const BM_OFF_NEIGHBORS: u32     = 8208u;
const BM_OFF_OCC_MASK: u32      = 63504u;
const BM_OFF_DILATED_MASK: u32  = 67600u;
const BM_OFF_MACRO_GRID: u32    = 71696u;
const BM_OFF_SUPER_MACRO: u32   = 88080u;
const BM_OFF_SUPER3_COORDS: u32 = 88144u;
const BM_OFF_SUPER4_COORDS: u32 = 92240u;

const RM_OFF_MIP1: u32 = 0u;
const RM_OFF_MIP2: u32 = 98304u;
const RM_OFF_MIP3: u32 = 110592u;
const RM_OFF_MIP4: u32 = 116736u;

const LOC_CELL_SZ: f32 = 0.16;
const LOC_SPAN: f32 = 10.24;

const CLIP_INNER_SPAN: f32 = 10.24;
const CLIP_INNER_CELL: f32 = 0.16;
const CLIP_FOCUS_DIST: f32 = 11.5;

const GT_CELL_SZ: f32 = 0.08;
const GT_BRICK_SPAN: f32 = 0.64;
const MAX_GT_BRICKS: u32 = 10240u;
const GT_LUT_W: i32 = 128;
const GT_LUT_H: i32 = 48;
const GT_LUT_D: i32 = 128;
const GT_ORIGIN: vec3f = vec3f(-40.96 + 0.037, 0.0 + 0.023, -40.96 + 0.041);
const GT_MAX: vec3f = vec3f(40.96 + 0.037, 30.72 + 0.023, 40.96 + 0.041);

const INVALID_SLOT: u32 = 0xFFFFFFFFu;

// Exact 32M-direction 14-cone Voronoi HG weights (g = 0.65; sum = 1.000000)
const HG14_CARD_FWD:  f32 = 0.453553;
const HG14_DIAG_FWD:  f32 = 0.093875;
const HG14_CARD_SIDE: f32 = 0.025960;
const HG14_DIAG_BACK: f32 = 0.014483;
const HG14_CARD_BACK: f32 = 0.009175;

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
  v7: vec4f,  // sunFaceP4, sunFaceP5, splitPos, showBricks
  u0: vec4u,  // width, height, frameIdx, passIdx
  u1: vec4u,  // spp, maxBounces, faceGroup, modeFlags (b0=isFinalMs, b1=isClipmap, b2=showMovingBoxesRight, b3=isMovingAtlas)
  u2: vec4u,  // dimW, dimH, dimD, boxIdx
  u3: vec4u,  // gtPassIdx, gtTotalPasses, viewModeId, overlayMode
  v8: vec4f,  // extra0
  v9: vec4f,  // extra1
  v10: vec4f, // extra2
  v11: vec4f, // extra3
};

struct Particle {
  p0: vec4f,  // pos.xyz, radius
  p1: vec4f,  // vel.xyz, density
  p2: vec4f,  // age, life, temp, albedo
  p3: vec4f,  // emitterId, cycle, emitPower, active
};

struct BoxInfo {
  bMin: vec4f,    // snapped min.xyz, avgCell
  bMax: vec4f,    // snapped max.xyz, activeCountF
  cellSz: vec4f,  // cellSz.xyz, capturedCountF
  invSpan: vec4f, // 1.0 / (max - min), pad
  contMin: vec4f, // continuous unsnapped min.xyz (for Fable's continuous edgeFade!), pad
};

fn packHalf4(v: vec4f) -> vec2u {
  let c = clamp(v, vec4f(-60000.0), vec4f(60000.0));
  return vec2u(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpackHalf4(p: vec2u) -> vec4f {
  return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));
}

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

fn packBrickKey(b: vec3i) -> u32 {
  let ux = u32(b.x + 512) & 1023u;
  let uy = u32(b.y + 512) & 1023u;
  let uz = u32(b.z + 512) & 1023u;
  return ux | (uy << 10u) | (uz << 20u) | 0x40000000u;
}

fn unpackBrickKey(key: u32) -> vec3i {
  let bx = i32(key & 1023u) - 512;
  let by = i32((key >> 10u) & 1023u) - 512;
  let bz = i32((key >> 20u) & 1023u) - 512;
  return vec3i(bx, by, bz);
}

fn hashKeyToSlot(key: u32, mask: u32) -> u32 {
  var h = key * 0x27d4eb2du;
  h = (h ^ (h >> 15u)) * 0x85ebca6bu;
  h = h ^ (h >> 13u);
  return h & mask;
}

fn voxToBrick(v: vec3i) -> vec3i {
  return vec3i(v.x >> 3u, v.y >> 3u, v.z >> 3u);
}

fn radToBrick(c: vec3i) -> vec3i {
  return vec3i(c.x >> 2u, c.y >> 2u, c.z >> 2u);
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
  let c0 = vec3f(0.75, 0.06,  0.005);
  let c1 = vec3f(1.45, 0.30,  0.022);
  let c2 = vec3f(1.95, 0.86,  0.14);
  let c3 = vec3f(2.40, 1.82,  1.05);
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
  let zenithCol = vec3f(0.13, 0.31, 0.68);
  let horizonCol = vec3f(0.62, 0.73, 0.86);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.2);
  var col = mix(zenithCol, horizonCol, tSky);
  let cosS = max(0.0, dot(rd, sunDir));
  col += vec3f(1.0, 0.89, 0.70) * (pow(cosS, 8.0) * 0.24 + pow(cosS, 48.0) * 0.45);
  if (rd.y < 0.0) {
    col = mix(horizonCol * 0.50, vec3f(0.26, 0.22, 0.18), clamp(-rd.y * 4.0, 0.0, 1.0));
  }
  return col;
}

fn envBounceCol(coneDir: vec3f, sunDir: vec3f, sunCol: vec3f) -> vec3f {
  if (coneDir.y < -0.25) {
    let sunLit = max(0.0, sunDir.y) * sunCol * 0.78;
    let skyAmb = skyRadiance(vec3f(0.0, 0.75, 0.0), sunDir) * 0.55;
    let groundCol = vec3f(0.38, 0.33, 0.27) * (sunLit * (1.0 / PI) + skyAmb);
    let mixF = smoothstep(-0.25, -0.55, coneDir.y);
    return mix(skyRadiance(coneDir, sunDir), groundCol, mixF);
  }
  return skyRadiance(coneDir, sunDir);
}

// ============================================================================
// Tear-Free Whole-Number Grid Stepping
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

fn outside32(c: vec3i) -> bool {
  return any(c < vec3i(0)) || any(c >= vec3i(32, 32, 32));
}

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

// ============================================================================
// Analytic 64m x 24m x 64m Obstacle Courtyard & Valley (Terrain + 12 Stone Blocks)
// Shared identically across all 4 real-time methods AND neutral PT GT!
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
  let rim = smoothstep(23.0, 38.0, r) * (3.2 + noise2D(xz * 0.055 + vec2f(3.1, 1.7)) * 1.4);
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

const NUM_OBSTACLES: u32 = 12u;

fn obstacleCenter(i: u32) -> vec3f {
  switch (i) {
    case 0u:  { return vec3f(-7.5, 4.5, -4.5); }
    case 1u:  { return vec3f(-7.5, 4.5, -8.5); }
    case 2u:  { return vec3f(-7.5, 8.6, -6.5); }
    case 3u:  { return vec3f(-0.8, 4.5,  5.2); }
    case 4u:  { return vec3f( 4.8, 4.5,  5.2); }
    case 5u:  { return vec3f( 2.0, 8.6,  5.2); }
    case 6u:  { return vec3f( 9.5, 4.5, -5.8); }
    case 7u:  { return vec3f(12.6, 4.5,  8.6); }
    case 8u:  { return vec3f(-13.5, 4.2, 6.0); }
    case 9u:  { return vec3f(-13.5, 4.2, 11.5); }
    case 10u: { return vec3f(-13.5, 8.0, 8.75); }
    default:  { return vec3f(  6.5, 1.3, 15.2); }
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
    if (d < minD) { minD = d; bestIdx = i; }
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
  matId: u32,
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
    let blockY = fract(p.y * 0.65);
    let joint = smoothstep(0.0, 0.06, blockY) * smoothstep(1.0, 0.94, blockY);
    let grain = noise2D(p.xz * 1.4 + vec2f(p.y * 0.8, 2.3));
    let stone = mix(vec3f(0.42, 0.37, 0.30), vec3f(0.60, 0.54, 0.44), grain);
    return stone * (0.86 + 0.14 * joint);
  }
  let r = length(p.xz);
  let tile = abs(fract(p.x * 0.45) - 0.5) < 0.46 && abs(fract(p.z * 0.45) - 0.5) < 0.46;
  let n1 = noise2D(p.xz * 0.35 + vec2f(4.1, 7.2));
  let flagCol = mix(vec3f(0.32, 0.28, 0.23), vec3f(0.45, 0.40, 0.33), n1) * select(0.84, 1.0, tile);
  let hillCol = mix(vec3f(0.36, 0.29, 0.21), vec3f(0.48, 0.38, 0.27), n1);
  return mix(flagCol, hillCol, smoothstep(18.0, 25.0, r));
}

// ============================================================================
// Deterministic 6 Moving Emitters Across the 64m x 24m x 64m Valley:
//   0: 25-meter wind-stretched smoke & ember trail (southern wind corridor)
//   1: Crossing intense fire brazier (bright orange fire core + hot embers)
//   2: Crossing dense white cumulus smoke plume (zero emission! passes right through Emitter 1 at t=6.0s!)
//   3: NW ruin torch plume
//   4: NE valley patrol flare
//   5: SE courtyard brazier
// ============================================================================
fn emitterPos(emitterId: u32, t: f32) -> vec3f {
  let aCross = (t - 6.0) * 0.42;
  switch (emitterId) {
    case 0u: {
      // 25m wind-stretched trail emitter on west end of southern wind corridor (z ~ -16.5, clear of central courtyard!)
      let x = -15.5 + 2.4 * sin(t * 0.45);
      let z = -16.5 + 1.2 * cos(t * 0.38);
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.85, z);
    }
    case 1u: {
      // Bright orange fire brazier crossing right beside Emitter 2 at t=6.0s!
      let x = -0.25 + 5.0 * sin(aCross);
      let z = -1.00 - 2.6 * (1.0 - cos(aCross));
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.85, z);
    }
    case 2u: {
      // Dense pure-white smoke censer sweeping right beside/through Emitter 1 at t=6.0s!
      let x = 1.25 - 5.2 * sin(aCross);
      let z = -0.35 + 2.6 * (1.0 - cos(aCross));
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.90, z);
    }
    case 3u: {
      // NW ruin torch
      let x = -17.5 + 3.2 * cos(t * 0.36);
      let z =  13.5 + 2.8 * sin(t * 0.36);
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.95, z);
    }
    case 4u: {
      // NE valley patrol flare
      let x =  17.2 + 3.0 * sin(t * 0.33 + 1.1);
      let z =  13.8 + 2.8 * cos(t * 0.33);
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.95, z);
    }
    default: {
      // SE courtyard brazier
      let x =  17.5 + 2.6 * cos(t * 0.39 + 2.2);
      let z =  -2.2 + 3.0 * sin(t * 0.39);
      return vec3f(x, terrainHeight(vec2f(x, z)) + 0.90, z);
    }
  }
}

fn emitterVel(emitterId: u32, t: f32) -> vec3f {
  let eps = 0.02;
  return (emitterPos(emitterId, t + eps) - emitterPos(emitterId, t - eps)) / (2.0 * eps);
}

fn valleyWind(pos: vec3f) -> vec3f {
  // Smooth jet-stream wind corridor in the southern valley (z < -11.5) stretches Emitter 0 into a 25m trail!
  let jet = smoothstep(-10.5, -14.2, pos.z);
  return mix(vec3f(0.58, 0.0, 0.14), vec3f(3.75, 0.0, 0.28), jet);
}

fn solidFireBounce(pHit: vec3f, nrm: vec3f, alb: vec3f, simT: f32) -> vec3f {
  var fireSolid = vec3f(0.0);
  // Analytic ground/pillar glow from the fire-bearing emitters (0, 1, 3, 4, 5; NOT 2 which is pure white smoke)
  var fEids = array<u32, 5>(0u, 1u, 3u, 4u, 5u);
  var fPows = array<f32, 5>(9.5, 16.5, 7.0, 7.5, 8.0);
  for (var k = 0u; k < 5u; k++) {
    let fp = emitterPos(fEids[k], simT) + vec3f(0.15, 0.70, 0.05);
    let toF = fp - pHit;
    let d2 = dot(toF, toF);
    if (d2 < 140.0) {
      let distF = sqrt(max(0.1, d2));
      let ndf = max(0.0, dot(nrm, toF / distF));
      fireSolid += (alb * (1.0 / PI)) * blackbodyRGB(0.78) * (fPows[k] * ndf / (d2 + 1.3));
    }
  }
  return fireSolid;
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
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
    u.z
  );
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

fn localToAtlasUVW(boxIdx: u32, uvw: vec3f, slicesPerBox: f32, numBoxes: f32) -> vec3f {
  let halfTex = 0.5 / max(1.0, slicesPerBox);
  let zClamped = clamp(uvw.z, halfTex, 1.0 - halfTex);
  return vec3f(uvw.x, uvw.y, (f32(boxIdx) + zClamped) / numBoxes);
}

fn worldToBoxUVW(p: vec3f, b: BoxInfo) -> vec3f {
  return (p - b.bMin.xyz) * b.invSpan.xyz;
}

// ============================================================================
// Sparse Hash Read Helpers (shared by sparse multi-bounce, sunTrans, primary, present)
// ============================================================================
fn hashLookupBrick(b: vec3i, ht: ptr<storage, array<u32>, read>) -> u32 {
  let key = packBrickKey(b);
  var h = hashKeyToSlot(key, HASH_MASK);
  for (var probe = 0u; probe < 32u; probe++) {
    let k = (*ht)[HT_OFF_KEYS + h];
    if (k == 0u) { return INVALID_SLOT; }
    if (k == key) { return (*ht)[HT_OFF_SLOTS + h]; }
    h = (h + 1u) & HASH_MASK;
  }
  return INVALID_SLOT;
}

fn hashLookupSuper3(sb: vec3i, ht: ptr<storage, array<u32>, read>) -> u32 {
  let key = packBrickKey(sb);
  var h = hashKeyToSlot(key, S3_HASH_MASK);
  for (var probe = 0u; probe < 24u; probe++) {
    let k = (*ht)[HT_OFF_S3_KEYS + h];
    if (k == 0u) { return INVALID_SLOT; }
    if (k == key) { return (*ht)[HT_OFF_S3_SLOTS + h]; }
    h = (h + 1u) & S3_HASH_MASK;
  }
  return INVALID_SLOT;
}

fn hashLookupSuper4(sb: vec3i, ht: ptr<storage, array<u32>, read>) -> u32 {
  let key = packBrickKey(sb);
  var h = hashKeyToSlot(key, S4_HASH_MASK);
  for (var probe = 0u; probe < 24u; probe++) {
    let k = (*ht)[HT_OFF_S4_KEYS + h];
    if (k == 0u) { return INVALID_SLOT; }
    if (k == key) { return (*ht)[HT_OFF_S4_SLOTS + h]; }
    h = (h + 1u) & S4_HASH_MASK;
  }
  return INVALID_SLOT;
}

fn superMacroOccupied(sm: vec3i, bm: ptr<storage, array<u32>, read>) -> bool {
  if (sm.x < 0 || sm.x >= 16 || sm.y < 0 || sm.y >= 8 || sm.z < 0 || sm.z >= 16) { return false; }
  let bitIdx = u32(sm.x + sm.y * 16 + sm.z * 128);
  return (((*bm)[BM_OFF_SUPER_MACRO + (bitIdx >> 5u)] >> (bitIdx & 31u)) & 1u) != 0u;
}

fn macroCellMask(mc: vec3i, bm: ptr<storage, array<u32>, read>) -> u32 {
  if (mc.x < 0 || mc.x >= MACRO_W || mc.y < 0 || mc.y >= MACRO_H || mc.z < 0 || mc.z >= MACRO_D) { return 0u; }
  return (*bm)[BM_OFF_MACRO_GRID + u32(mc.x + mc.y * MACRO_W + mc.z * (MACRO_W * MACRO_H))];
}

fn sparseOccBitTest(slot: u32, lc: vec3u, bm: ptr<storage, array<u32>, read>) -> bool {
  let bitIdx = lc.x + (lc.y << 2u) + (lc.z << 4u);
  let lo = (*bm)[BM_OFF_OCC_MASK + slot * 2u];
  let hi = (*bm)[BM_OFF_OCC_MASK + slot * 2u + 1u];
  let w = select(hi, lo, (bitIdx < 32u));
  return ((w >> (bitIdx & 31u)) & 1u) != 0u;
}

fn sparseDilatedBitTest(slot: u32, lc: vec3u, bm: ptr<storage, array<u32>, read>) -> bool {
  let bitIdx = lc.x + (lc.y << 2u) + (lc.z << 4u);
  let lo = (*bm)[BM_OFF_DILATED_MASK + slot * 2u];
  let hi = (*bm)[BM_OFF_DILATED_MASK + slot * 2u + 1u];
  let w = select(hi, lo, (bitIdx < 32u));
  return ((w >> (bitIdx & 31u)) & 1u) != 0u;
}

fn getNeighborSlot(slot: u32, db: vec3i, bm: ptr<storage, array<u32>, read>) -> u32 {
  let nIdx = u32((db.x + 1) + (db.y + 1) * 3 + (db.z + 1) * 9);
  return (*bm)[BM_OFF_NEIGHBORS + slot * 27u + nIdx];
}

fn brickTileOrigin(slot: u32) -> vec3i {
  // 16 x 16 x 8 tiles of 10^3 (1-voxel padded border around 8^3 interior) in 160x160x80 atlas -> returns interior (1,1,1) origin!
  return vec3i(
    i32((slot & 15u) * 10u + 1u),
    i32(((slot >> 4u) & 15u) * 10u + 1u),
    i32((slot >> 8u) * 10u + 1u)
  );
}

// 100% hardware-trilinear cross-brick density lookup via 1-voxel padded 10^3 bricks (0 neighbor lookups, 0 seams!)
fn sampleSparseDensityTrilinear(
  p: vec3f,
  centerSlot: u32,
  centerBrick: vec3i,
  brickDensityTex: texture_3d<f32>,
  linSamp: sampler,
  bm: ptr<storage, array<u32>, read>
) -> vec4f {
  let localF = clamp(p * INV_CELL_SZ - vec3f(centerBrick * 8), vec3f(-0.5), vec3f(8.5));
  let uvw = (vec3f(brickTileOrigin(centerSlot)) + localF) * vec3f(1.0 / 160.0, 1.0 / 160.0, 1.0 / 80.0);
  return textureSampleLevel(brickDensityTex, linSamp, uvw, 0.0);
}

// Seamless cross-brick trilinear sunTrans (sqrt(tSun) in .g) using brickNeighbors (0 hash lookups!)
fn sampleSparseSunSqrtTrilinear(
  p: vec3f,
  centerSlot: u32,
  centerBrick: vec3i,
  brickSun: ptr<storage, array<vec2u>, read>,
  bm: ptr<storage, array<u32>, read>
) -> f32 {
  let rf = p * INV_RAD_CELL_SZ - vec3f(centerBrick * 4) - vec3f(0.5);
  let c0 = vec3i(floor(rf));
  let f = rf - vec3f(c0);

  if (all(c0 >= vec3i(0)) && all(c0 < vec3i(3))) {
    let base = centerSlot * 64u + u32(c0.x) + u32(c0.y) * 4u + u32(c0.z) * 16u;
    let s000 = unpackHalf4((*brickSun)[base]).g;
    let s100 = unpackHalf4((*brickSun)[base + 1u]).g;
    let s010 = unpackHalf4((*brickSun)[base + 4u]).g;
    let s110 = unpackHalf4((*brickSun)[base + 5u]).g;
    let s001 = unpackHalf4((*brickSun)[base + 16u]).g;
    let s101 = unpackHalf4((*brickSun)[base + 17u]).g;
    let s011 = unpackHalf4((*brickSun)[base + 20u]).g;
    let s111 = unpackHalf4((*brickSun)[base + 21u]).g;
    let x00 = mix(s000, s100, f.x);
    let x10 = mix(s010, s110, f.x);
    let x01 = mix(s001, s101, f.x);
    let x11 = mix(s011, s111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
  }

  var acc = 0.0;
  for (var dz = 0; dz <= 1; dz++) {
    let wz = select(1.0 - f.z, f.z, (dz == 1));
    let cz = c0.z + dz;
    let dbz = cz >> 2u;
    let lz = u32(cz & 3);
    for (var dy = 0; dy <= 1; dy++) {
      let wyz = wz * select(1.0 - f.y, f.y, (dy == 1));
      let cy = c0.y + dy;
      let dby = cy >> 2u;
      let ly = u32(cy & 3);
      for (var dx = 0; dx <= 1; dx++) {
        let w = wyz * select(1.0 - f.x, f.x, (dx == 1));
        let cx = c0.x + dx;
        let dbx = cx >> 2u;
        let lx = u32(cx & 3);
        let nSlot = getNeighborSlot(centerSlot, vec3i(dbx, dby, dbz), bm);
        let val = select(1.0, unpackHalf4((*brickSun)[nSlot * 64u + lx + (ly << 2u) + (lz << 4u)]).g, (nSlot != INVALID_SLOT));
        acc += val * w;
      }
    }
  }
  return acc;
}

// Seamless cross-brick trilinear 6-face directional MS radiance lookup (0 hash lookups!)
fn sampleSparseRadDirTrilinear(
  p: vec3f,
  propDir: vec3f,
  centerSlot: u32,
  centerBrick: vec3i,
  brickRad: ptr<storage, array<vec2u>, read>,
  bm: ptr<storage, array<u32>, read>
) -> vec3f {
  let rf = p * INV_RAD_CELL_SZ - vec3f(centerBrick * 4) - vec3f(0.5);
  let c0 = vec3i(floor(rf));
  let f = rf - vec3f(c0);

  let fx = select(1u, 0u, (propDir.x >= 0.0));
  let fy = select(3u, 2u, (propDir.y >= 0.0));
  let fz = select(5u, 4u, (propDir.z >= 0.0));
  let pw = propDir * propDir;

  // Fast interior path: all 8 trilinear corners live inside centerSlot!
  if (all(c0 >= vec3i(0)) && all(c0 < vec3i(3))) {
    let baseC = centerSlot * 64u + u32(c0.x) + (u32(c0.y) << 2u) + (u32(c0.z) << 4u);
    let b000 = baseC * 6u;
    let b100 = (baseC + 1u) * 6u;
    let b010 = (baseC + 4u) * 6u;
    let b110 = (baseC + 5u) * 6u;
    let b001 = (baseC + 16u) * 6u;
    let b101 = (baseC + 17u) * 6u;
    let b011 = (baseC + 20u) * 6u;
    let b111 = (baseC + 21u) * 6u;
    let r000 = unpackHalf4((*brickRad)[b000 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b000 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b000 + fz]).rgb * pw.z;
    let r100 = unpackHalf4((*brickRad)[b100 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b100 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b100 + fz]).rgb * pw.z;
    let r010 = unpackHalf4((*brickRad)[b010 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b010 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b010 + fz]).rgb * pw.z;
    let r110 = unpackHalf4((*brickRad)[b110 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b110 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b110 + fz]).rgb * pw.z;
    let r001 = unpackHalf4((*brickRad)[b001 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b001 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b001 + fz]).rgb * pw.z;
    let r101 = unpackHalf4((*brickRad)[b101 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b101 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b101 + fz]).rgb * pw.z;
    let r011 = unpackHalf4((*brickRad)[b011 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b011 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b011 + fz]).rgb * pw.z;
    let r111 = unpackHalf4((*brickRad)[b111 + fx]).rgb * pw.x + unpackHalf4((*brickRad)[b111 + fy]).rgb * pw.y + unpackHalf4((*brickRad)[b111 + fz]).rgb * pw.z;
    let x00 = mix(r000, r100, f.x);
    let x10 = mix(r010, r110, f.x);
    let x01 = mix(r001, r101, f.x);
    let x11 = mix(r011, r111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
  }

  var acc = vec3f(0.0);
  for (var dz = 0; dz <= 1; dz++) {
    let wz = select(1.0 - f.z, f.z, (dz == 1));
    let cz = c0.z + dz;
    let dbz = cz >> 2u;
    let lz = u32(cz & 3);
    for (var dy = 0; dy <= 1; dy++) {
      let wyz = wz * select(1.0 - f.y, f.y, (dy == 1));
      let cy = c0.y + dy;
      let dby = cy >> 2u;
      let ly = u32(cy & 3);
      for (var dx = 0; dx <= 1; dx++) {
        let w = wyz * select(1.0 - f.x, f.x, (dx == 1));
        let cx = c0.x + dx;
        let dbx = cx >> 2u;
        let lx = u32(cx & 3);
        let nSlot = getNeighborSlot(centerSlot, vec3i(dbx, dby, dbz), bm);
        if (nSlot != INVALID_SLOT) {
          let cellBase = (nSlot * 64u + lx + (ly << 2u) + (lz << 4u)) * 6u;
          let rx = unpackHalf4((*brickRad)[cellBase + fx]).rgb;
          let ry = unpackHalf4((*brickRad)[cellBase + fy]).rgb;
          let rz = unpackHalf4((*brickRad)[cellBase + fz]).rgb;
          acc += (rx * pw.x + ry * pw.y + rz * pw.z) * w;
        }
      }
    }
  }
  return acc;
}
`;

// ============================================================================
// Pass P0: csParticleInit — Deterministic 32,768 Particles Across 6 Moving Emitters
// ============================================================================
export const SHADER_PARTICLE_INIT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

fn emitterFromIndex(idx: u32) -> u32 {
  // 0: 9216 (25m trail), 1: 5632 (crossing fire), 2: 6144 (crossing white smoke),
  // 3: 3968 (NW), 4: 3968 (NE), 5: 3840 (SE) => 32768 exact
  if (idx < 9216u)  { return 0u; }
  if (idx < 14848u) { return 1u; }
  if (idx < 20992u) { return 2u; }
  if (idx < 24960u) { return 3u; }
  if (idx < 28928u) { return 4u; }
  return 5u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }

  let eid = emitterFromIndex(idx);
  let h0 = hash01(idx * 17u + 11u);
  let h1 = hash01(idx * 31u + 29u);
  let h2 = hash01(idx * 53u + 47u);
  let h3 = hash01(idx * 79u + 71u);

  var life = 2.4;
  if (eid == 0u)      { life = 6.2 + h0 * 1.4; } // Long 25m wind-stretched trail!
  else if (eid == 1u) { life = 1.75 + h0 * 1.00; }
  else if (eid == 2u) { life = 2.05 + h0 * 1.15; }
  else                { life = 1.85 + h0 * 1.05; }

  let simTime = params.v0.w;
  let age = h1 * life;
  let ep = emitterPos(eid, simTime - age * 0.5);
  let ang = h2 * 2.0 * PI;
  let rad = sqrt(h3) * 0.42;
  let wOff = select(vec3f(0.4 * age, age * 1.5, 0.1 * age), vec3f(3.4 * age, age * 0.55, 0.28 * age), (eid == 0u));
  let pos = clamp(ep + vec3f(cos(ang) * rad, 0.0, sin(ang) * rad) + wOff, WORLD_MIN + vec3f(0.5), WORLD_MAX - vec3f(0.5));

  var p: Particle;
  p.p0 = vec4f(pos, 0.30);
  p.p1 = vec4f(0.5, 1.2, 0.1, 0.0);
  p.p2 = vec4f(age, life, 0.0, 0.5);
  p.p3 = vec4f(f32(eid), f32(idx), 0.0, 1.0);
  particles[idx] = p;
}
`;

// ============================================================================
// Pass P1: csParticleAdvect — Grid-Free 32,768-Particle Advection Across 64x24x64m Valley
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
  let rOff = sqrt(h1) * select(0.46, 0.36, (eid == 1u || eid == 0u));
  let yOff = (h2 - 0.3) * 0.35;
  let pos = ep + vec3f(cos(ang) * rOff, yOff, sin(ang) * rOff);

  var life = 2.4;
  var initVy = 2.0;
  if (eid == 0u) {
    life = 6.2 + h3 * 1.4;
    initVy = 1.65 + h4 * 0.55;
  } else if (eid == 1u) {
    life = 1.75 + h3 * 1.00;
    initVy = 2.55 + h4 * 0.85;
  } else if (eid == 2u) {
    life = 2.05 + h3 * 1.15;
    initVy = 2.05 + h4 * 0.70;
  } else {
    life = 1.85 + h3 * 1.05;
    initVy = 2.20 + h4 * 0.75;
  }

  let spread = vec3f(cos(ang), 0.0, sin(ang)) * (0.32 + 0.50 * h1);
  let vel = ev * 0.35 + vec3f(0.0, initVy, 0.0) + spread;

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

  let wind = valleyWind(pos);
  let curl = curlNoise3(pos * 0.46 - vec3f(0.0, simTime * 0.60, 0.0));
  let fineCurl = curlNoise3(pos * 1.30 + vec3f(simTime * 0.42, -simTime * 0.88, 3.1));
  let turb = curl * 1.45 + fineCurl * 0.85;

  var buoy = 1.95 * (1.0 - 0.50 * u);
  if (eid == 0u)      { buoy = 0.88 * (1.0 - 0.72 * u); } // Streams horizontally across 25m valley!
  else if (eid == 1u) { buoy = 2.65 * (1.0 - 0.46 * u); }
  else if (eid == 2u) { buoy = 1.80 * (1.0 - 0.44 * u); }

  let turbScale = select(0.55 + 0.95 * u, 0.38 + 0.52 * u, (eid == 0u));
  let targetVel = wind + vec3f(0.0, buoy, 0.0) + turb * turbScale;
  let drag = 1.0 - exp(-2.5 * dt);
  vel = mix(vel, targetVel, drag);
  pos += vel * dt;

  // Analytic obstacle deflection + swirl
  let obs = obstacleSDFAndNormal(pos);
  let pMargin = 0.24;
  if (obs.w < pMargin) {
    let n = obs.xyz;
    pos += n * (pMargin - obs.w);
    let vn = dot(vel, n);
    if (vn < 0.0) { vel -= n * (1.15 * vn); }
    let tang = cross(n, vec3f(0.0, 1.0, 0.0));
    let tLen = length(tang);
    if (tLen > 1e-3) {
      let side = select(-1.0, 1.0, ((idx & 1u) == 0u));
      vel += (tang / tLen) * (side * 1.15 * dt);
    }
  }

  let gh = terrainHeight(pos.xz) + 0.22;
  if (pos.y < gh) {
    pos.y = gh;
    vel.y = max(vel.y, 0.35);
  }
  pos = clamp(pos, WORLD_MIN + vec3f(0.5), WORLD_MAX - vec3f(0.5));

  let fadeIn = smoothstep(0.0, 0.06, u);
  let fadeOut = smoothstep(1.0, 0.72, u);
  let env = fadeIn * fadeOut;

  var radius = 0.28;
  var density = 0.0;
  var temp = 0.0;
  var albedo = 0.85;
  var emitPower = 0.0;
  let pv = hash01(idx * 41u + 13u);

  if (eid == 0u) {
    // 25m wind-stretched billowing smoke & ember ribbon (rich optical depth along entire 25m length!)
    radius = mix(0.22, 0.56, pow(u, 0.65)) * (0.85 + 0.30 * pv);
    let isCore = smoothstep(0.14, 0.01, u);
    let isEmber = select(0.0, 1.0, (pv > 0.90 && u < 0.36));
    let fireMask = max(isCore, isEmber * 0.72 * smoothstep(0.36, 0.05, u));
    temp = clamp(fireMask * (0.76 + 0.22 * pv), 0.0, 1.0);
    emitPower = pow(fireMask, 1.25) * select(0.95, 1.9, (isEmber > 0.5)) * 0.72;
    density = env * mix(0.23, 0.10, isCore) * (0.72 + 0.56 * pv);
    albedo = mix(0.55, 0.84, smoothstep(0.08, 0.60, u) * 0.65 + 0.35 * pv);
  } else if (eid == 1u) {
    // Crossing Intense Fire Plume: blazing orange-gold fire core + hot embers -> bounces into Emitter 2's white smoke!
    radius = mix(0.22, 0.50, pow(u, 0.68)) * (0.84 + 0.32 * pv);
    let isCore = smoothstep(0.48, 0.04, u);
    let isEmber = select(0.0, 1.0, (pv > 0.82 && u < 0.72));
    let fireMask = max(isCore, isEmber * 0.78 * smoothstep(0.72, 0.12, u));
    temp = clamp(fireMask * (0.74 + 0.25 * pv) * (1.0 - 0.16 * u), 0.0, 1.0);
    emitPower = pow(fireMask, 1.15) * select(2.35, 3.40, (isEmber > 0.5));
    density = env * mix(0.18, 0.075, isCore) * (0.68 + 0.64 * pv);
    albedo = mix(0.32, 0.62, 0.30 + 0.70 * pv);
  } else if (eid == 2u) {
    // Crossing Dense White Smoke Plume: ZERO self-emission, high scattering albedo (0.93..0.98) catches fire bounce!
    radius = mix(0.24, 0.58, pow(u, 0.72)) * (0.85 + 0.30 * pv);
    density = env * 0.34 * (0.72 + 0.56 * pv);
    albedo = mix(0.93, 0.98, pv);
    temp = 0.0;
    emitPower = 0.0;
  } else if (eid == 3u) {
    // NW ruin torch
    radius = mix(0.20, 0.50, pow(u, 0.72)) * (0.84 + 0.32 * pv);
    let isCore = smoothstep(0.26, 0.03, u);
    temp = clamp(isCore * (0.76 + 0.22 * pv), 0.0, 1.0);
    emitPower = pow(isCore, 1.3) * 0.80;
    density = env * 0.23 * (0.72 + 0.56 * pv);
    albedo = mix(0.45, 0.75, pv);
  } else if (eid == 4u) {
    // NE valley patrol flare
    radius = mix(0.20, 0.52, pow(u, 0.72)) * (0.84 + 0.32 * pv);
    let isCore = smoothstep(0.26, 0.03, u);
    temp = clamp(isCore * (0.82 + 0.16 * pv), 0.0, 1.0);
    emitPower = pow(isCore, 1.3) * 0.85;
    density = env * 0.24 * (0.72 + 0.56 * pv);
    albedo = mix(0.80, 0.95, pv);
  } else {
    // SE courtyard brazier
    radius = mix(0.20, 0.50, pow(u, 0.72)) * (0.84 + 0.32 * pv);
    let isCore = smoothstep(0.28, 0.03, u);
    temp = clamp(isCore * (0.78 + 0.20 * pv), 0.0, 1.0);
    emitPower = pow(isCore, 1.25) * 0.92;
    density = env * 0.22 * (0.72 + 0.56 * pv);
    albedo = mix(0.36, 0.66, pv);
  }

  p.p0 = vec4f(pos, radius);
  p.p1 = vec4f(vel, density);
  p.p2 = vec4f(age, life, temp, albedo);
  p.p3 = vec4f(f32(eid), f32(cycle), emitPower, 1.0);
  particles[idx] = p;
}
`;

// ============================================================================
// METHOD A / D: UNIFIED SPARSE HASH BRICK POOL PIPELINE
//   A0: csSparseClearTables    — clears hash tables, counters, macro grid
//   A1: csSparseMarkCore       — particles insert overlapped (bx,by,bz) bricks into open-addressed hash
//   A2: csSparseMarkHalo       — core bricks insert 26-neighbor halo bricks for seamless trilinear/cone lookups
//   A3: csSparseAssignSlots    — assigns dense brickSlot [0..nActive-1], builds macro-grid & super-brick hashes
//   A4: csSparseFinalizeAlloc  — assigns super-brick slots (mip3/mip4) + writes GPU indirect dispatch args
//   A5: csSparseBuildNeighbors — precomputes 27-neighbor slots per active brick (0 hash lookups in inner loops!)
//   A6: csSparseClearSplat     — clears ONLY nActive * 512 splat voxels via indirect dispatch
//   A7: csSparseSplat          — splats 32,768 particles directly into active 8^3 bricks (100% capture!)
//   A8: csSparseResolve        — resolves 8^3 density bricks + 64-bit 4^3 occupancy mask
//   A9: csSparseDilate         — 1-cell 26-neighbor cross-brick dilation into halo bricks
//   A10: csSparseSunTrans      — sun transmittance over nActive bricks (macro-grid + hash + pillars)
//   A11: csSparseDirectMip0    — direct sunlight + fire emission for 6 faces on nActive bricks
//   A12: csSparseBrickMip12    — 4^3 -> 2^3 (mip1) -> 1^3 (mip2) transmittance-preserving downsample in WG shared mem
//   A13: csSparseSuperMip3/4   — coarse super-brick mip3 (2.56m) & mip4 (5.12m) directional downsample
//   A14: csSparseMultiBounce   — 14-cone exact-32M Voronoi HG (g=0.65) multi-bounce (ALL 6 FACES in 1 pass!)
//   A15: csPrimarySparse       — tear-free stepOutOf macro+brick raymarch + O(1) brickNeighbors trilinear
// ============================================================================

export const SHADER_SPARSE_CLEAR_TABLES = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read_write> ht: array<u32>;
@group(0) @binding(1) var<storage, read_write> bm: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 61440u) {
    // Clear keys & flags to 0, slots to INVALID_SLOT
    let isSlot = (i >= HT_OFF_SLOTS && i < HT_OFF_FLAGS)
      || (i >= HT_OFF_S3_SLOTS && i < HT_OFF_S4_KEYS)
      || (i >= HT_OFF_S4_SLOTS);
    ht[i] = select(0u, INVALID_SLOT, isSlot);
  }
  if (i < 16u) {
    bm[BM_OFF_COUNTERS + i] = 0u;
  }
  if (i < 16384u) {
    bm[BM_OFF_MACRO_GRID + i] = 0u;
  }
  if (i < 64u) {
    bm[BM_OFF_SUPER_MACRO + i] = 0u;
  }
}
`;

export const SHADER_SPARSE_MARK_CORE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> htAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> bmAtomic: array<atomic<u32>>;

fn insertBrickKey(b: vec3i, markCore: bool) {
  let key = packBrickKey(b);
  var h = hashKeyToSlot(key, HASH_MASK);
  for (var probe = 0u; probe < 64u; probe++) {
    let cur = atomicLoad(&htAtomic[HT_OFF_KEYS + h]);
    if (cur == key) {
      if (markCore) { atomicStore(&htAtomic[HT_OFF_FLAGS + h], 1u); }
      return;
    }
    if (cur == 0u) {
      let res = atomicCompareExchangeWeak(&htAtomic[HT_OFF_KEYS + h], 0u, key);
      if (res.exchanged || res.old_value == key) {
        if (markCore) { atomicStore(&htAtomic[HT_OFF_FLAGS + h], 1u); }
        return;
      }
    }
    h = (h + 1u) & HASH_MASK;
  }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }
  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }

  atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 9u], 1u);

  let pos = p.p0.xyz;
  let rEff = max(p.p0.w, CELL_SZ * 1.25);
  let minVox = max(vec3i(-256, 0, -256), vec3i(floor((pos - vec3f(rEff)) * INV_CELL_SZ)));
  let maxVox = min(vec3i( 255, 255, 255), vec3i(floor((pos + vec3f(rEff)) * INV_CELL_SZ)));
  let bMin = voxToBrick(minVox);
  let bMax = voxToBrick(maxVox);

  // Tight 0.48m (1.5 radiance-cell) halo AABB guarantees 100% seamless trilinear & 1-cell dilation with ZERO wasted corner air bricks!
  let rHalo = rEff + 0.48;
  let hMinVox = max(vec3i(-256, 0, -256), vec3i(floor((pos - vec3f(rHalo)) * INV_CELL_SZ)));
  let hMaxVox = min(vec3i( 255, 255, 255), vec3i(floor((pos + vec3f(rHalo)) * INV_CELL_SZ)));
  let hbMin = voxToBrick(hMinVox);
  let hbMax = voxToBrick(hMaxVox);

  for (var bz = hbMin.z; bz <= hbMax.z; bz++) {
    for (var by = hbMin.y; by <= hbMax.y; by++) {
      for (var bx = hbMin.x; bx <= hbMax.x; bx++) {
        let isCore = (bx >= bMin.x && bx <= bMax.x && by >= bMin.y && by <= bMax.y && bz >= bMin.z && bz <= bMax.z);
        insertBrickKey(vec3i(bx, by, bz), isCore);
      }
    }
  }
}
`;

export const SHADER_SPARSE_MARK_HALO = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read_write> htAtomic: array<atomic<u32>>;

fn insertHaloKey(b: vec3i) {
  if (b.y < 0) { return; }
  let key = packBrickKey(b);
  var h = hashKeyToSlot(key, HASH_MASK);
  for (var probe = 0u; probe < 64u; probe++) {
    let cur = atomicLoad(&htAtomic[HT_OFF_KEYS + h]);
    if (cur == key) { return; }
    if (cur == 0u) {
      let res = atomicCompareExchangeWeak(&htAtomic[HT_OFF_KEYS + h], 0u, key);
      if (res.exchanged || res.old_value == key) { return; }
    }
    h = (h + 1u) & HASH_MASK;
  }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let h = gid.x;
  if (h >= HASH_SIZE) { return; }
  if (atomicLoad(&htAtomic[HT_OFF_FLAGS + h]) == 0u) { return; }
  let key = atomicLoad(&htAtomic[HT_OFF_KEYS + h]);
  if (key == 0u) { return; }
  let b = unpackBrickKey(key);

  // Allocate 1-brick 6-face + edge/corner halo (26 neighbors) for 100% seamless cross-brick trilinear & cones!
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0 && dz == 0) { continue; }
        insertHaloKey(b + vec3i(dx, dy, dz));
      }
    }
  }
}
`;

export const SHADER_SPARSE_ASSIGN_SLOTS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> htAtomic: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> bmAtomic: array<atomic<u32>>;

fn insertSuperKey(offKeys: u32, mask: u32, sb: vec3i) {
  let key = packBrickKey(sb);
  var h = hashKeyToSlot(key, mask);
  for (var probe = 0u; probe < 48u; probe++) {
    let cur = atomicLoad(&htAtomic[offKeys + h]);
    if (cur == key) { return; }
    if (cur == 0u) {
      let res = atomicCompareExchangeWeak(&htAtomic[offKeys + h], 0u, key);
      if (res.exchanged || res.old_value == key) { return; }
    }
    h = (h + 1u) & mask;
  }
}

// Pass 0 (passIdx=0): assign ALL core bricks first; Pass 1 (passIdx=1): assign halo bricks second!
// Guarantees halo bricks can NEVER evict a core particle-bearing brick!
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let h = gid.x;
  if (h >= HASH_SIZE) { return; }
  let key = atomicLoad(&htAtomic[HT_OFF_KEYS + h]);
  if (key == 0u) { return; }

  let isCore = atomicLoad(&htAtomic[HT_OFF_FLAGS + h]);
  let wantCore = (params.u0.w == 0u);
  if ((isCore != 0u) != wantCore) { return; }

  let slot = atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 0u], 1u);
  if (slot >= MAX_BRICKS) {
    atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 1u], 1u);
    atomicStore(&htAtomic[HT_OFF_SLOTS + h], INVALID_SLOT);
    return;
  }

  if (isCore != 0u) {
    atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 2u], 1u);
  }

  atomicStore(&htAtomic[HT_OFF_SLOTS + h], slot);
  let b = unpackBrickKey(key);
  let ab = BM_OFF_ACTIVE_BRICKS + slot * 4u;
  atomicStore(&bmAtomic[ab + 0u], bitcast<u32>(b.x));
  atomicStore(&bmAtomic[ab + 1u], bitcast<u32>(b.y));
  atomicStore(&bmAtomic[ab + 2u], bitcast<u32>(b.z));
  atomicStore(&bmAtomic[ab + 3u], isCore);

  // Clear per-brick masks for this allocated slot
  atomicStore(&bmAtomic[BM_OFF_OCC_MASK + slot * 2u], 0u);
  atomicStore(&bmAtomic[BM_OFF_OCC_MASK + slot * 2u + 1u], 0u);
  atomicStore(&bmAtomic[BM_OFF_DILATED_MASK + slot * 2u], 0u);
  atomicStore(&bmAtomic[BM_OFF_DILATED_MASK + slot * 2u + 1u], 0u);

  // Mark 32x16x32 macro-grid (each cell = 2x2x2 bricks = 2.56m) + 16x8x16 super-macro bitmask (5.12m)
  let shiftedB = b + vec3i(32, 0, 32); // MACRO_MIN = (-40.96, 0, -40.96) = brick (-32, 0, -32)
  if (shiftedB.x >= 0 && shiftedB.x < 64 && shiftedB.y >= 0 && shiftedB.y < 32 && shiftedB.z >= 0 && shiftedB.z < 64) {
    let mc = vec3u(shiftedB) >> vec3u(1u);
    let sub = vec3u(shiftedB) & vec3u(1u);
    let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
    let mcIdx = mc.x + mc.y * u32(MACRO_W) + mc.z * u32(MACRO_W * MACRO_H);
    atomicOr(&bmAtomic[BM_OFF_MACRO_GRID + mcIdx], subBit);

    let sm = mc >> vec3u(1u);
    let smBitIdx = sm.x + sm.y * 16u + sm.z * 128u;
    atomicOr(&bmAtomic[BM_OFF_SUPER_MACRO + (smBitIdx >> 5u)], 1u << (smBitIdx & 31u));
  }

  // Insert super-brick mip3 (2.56m) and mip4 (5.12m) keys into unbounded super-hashes
  let sb3 = vec3i(b.x >> 1u, b.y >> 1u, b.z >> 1u);
  let sb4 = vec3i(b.x >> 2u, b.y >> 2u, b.z >> 2u);
  insertSuperKey(HT_OFF_S3_KEYS, S3_HASH_MASK, sb3);
  insertSuperKey(HT_OFF_S4_KEYS, S4_HASH_MASK, sb4);
}
`;

export const SHADER_SPARSE_ASSIGN_SUPER = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read_write> htAtomic: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> bmAtomic: array<atomic<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let h = gid.x;
  if (h < S3_HASH_SIZE) {
    let k3 = atomicLoad(&htAtomic[HT_OFF_S3_KEYS + h]);
    if (k3 != 0u) {
      let s3 = atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 3u], 1u);
      if (s3 < MAX_SUPER3) {
        atomicStore(&htAtomic[HT_OFF_S3_SLOTS + h], s3);
        let c = unpackBrickKey(k3);
        let off = BM_OFF_SUPER3_COORDS + s3 * 4u;
        atomicStore(&bmAtomic[off + 0u], bitcast<u32>(c.x));
        atomicStore(&bmAtomic[off + 1u], bitcast<u32>(c.y));
        atomicStore(&bmAtomic[off + 2u], bitcast<u32>(c.z));
      } else {
        atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 4u], 1u);
      }
    }
  }
  if (h < S4_HASH_SIZE) {
    let k4 = atomicLoad(&htAtomic[HT_OFF_S4_KEYS + h]);
    if (k4 != 0u) {
      let s4 = atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 5u], 1u);
      if (s4 < MAX_SUPER4) {
        atomicStore(&htAtomic[HT_OFF_S4_SLOTS + h], s4);
        let c = unpackBrickKey(k4);
        let off = BM_OFF_SUPER4_COORDS + s4 * 4u;
        atomicStore(&bmAtomic[off + 0u], bitcast<u32>(c.x));
        atomicStore(&bmAtomic[off + 1u], bitcast<u32>(c.y));
        atomicStore(&bmAtomic[off + 2u], bitcast<u32>(c.z));
      } else {
        atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 6u], 1u);
      }
    }
  }
}
`;

export const SHADER_SPARSE_FINALIZE_ALLOC = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> bm: array<u32>;
@group(0) @binding(1) var<storage, read_write> indirectArgs: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let nAct = min(bm[BM_OFF_COUNTERS + 0u], MAX_BRICKS);
  let nS3  = min(bm[BM_OFF_COUNTERS + 3u], MAX_SUPER3);
  let nS4  = min(bm[BM_OFF_COUNTERS + 5u], MAX_SUPER4);

  // [0..2]: 1 workgroup (4x4x4) per active brick
  indirectArgs[0] = nAct;
  indirectArgs[1] = 1u;
  indirectArgs[2] = 1u;

  // [3..5]: clear splat pool (512 voxels / 64 threads = 8 workgroups per active brick)
  indirectArgs[3] = nAct * 8u;
  indirectArgs[4] = 1u;
  indirectArgs[5] = 1u;

  // [6..8]: mip3 super-bricks (64 threads/wg)
  indirectArgs[6] = (nS3 + 63u) >> 6u;
  indirectArgs[7] = 1u;
  indirectArgs[8] = 1u;

  // [9..11]: mip4 super-bricks (64 threads/wg)
  indirectArgs[9]  = (nS4 + 63u) >> 6u;
  indirectArgs[10] = 1u;
  indirectArgs[11] = 1u;
}
`;

export const SHADER_SPARSE_BUILD_NEIGHBORS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> ht: array<u32>;
@group(0) @binding(1) var<storage, read_write> bm: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.x;
  let nAct = min(bm[BM_OFF_COUNTERS + 0u], MAX_BRICKS);
  if (slot >= nAct) { return; }

  let ab = BM_OFF_ACTIVE_BRICKS + slot * 4u;
  let b = vec3i(bitcast<i32>(bm[ab + 0u]), bitcast<i32>(bm[ab + 1u]), bitcast<i32>(bm[ab + 2u]));
  let baseN = BM_OFF_NEIGHBORS + slot * 27u;

  var idx = 0u;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0 && dz == 0) {
          bm[baseN + idx] = slot;
        } else {
          bm[baseN + idx] = hashLookupBrick(b + vec3i(dx, dy, dz), &ht);
        }
        idx++;
      }
    }
  }
}
`;

export const SHADER_SPARSE_CLEAR_SPLAT = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> splatBuf: array<vec4u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  splatBuf[gid.x] = vec4u(0u);
}
`;

export const SHADER_SPARSE_SPLAT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> ht: array<u32>;
@group(0) @binding(3) var<storage, read_write> splatBuf: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> bmAtomic: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }
  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }

  let pos = p.p0.xyz;
  let rPhys = p.p0.w;
  let rEff = max(rPhys, CELL_SZ * 1.25);
  let massScale = pow(rPhys / rEff, 3.0);

  let centerBrick = voxToBrick(vec3i(floor(pos * INV_CELL_SZ)));
  if (hashLookupBrick(centerBrick, &ht) != INVALID_SLOT) {
    atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 8u], 1u);
  }

  let minVox = max(vec3i(-256, 0, -256), vec3i(floor((pos - vec3f(rEff)) * INV_CELL_SZ)));
  let maxVox = min(vec3i( 255, 255, 255), vec3i(floor((pos + vec3f(rEff)) * INV_CELL_SZ)));
  let bMin = voxToBrick(minVox);
  let bMax = voxToBrick(maxVox);

  let densBase = p.p1.w * massScale;
  let alb = p.p2.w;
  let temp = p.p2.z;
  let emitBase = p.p3.z * massScale;
  let hasEmit = (emitBase > 1e-4);
  let invR2 = 1.0 / (rEff * rEff);

  // Iterate brick-by-brick: 1 hash lookup per overlapped brick (instead of per voxel!)
  for (var bz = bMin.z; bz <= bMax.z; bz++) {
    for (var by = bMin.y; by <= bMax.y; by++) {
      for (var bx = bMin.x; bx <= bMax.x; bx++) {
        let slot = hashLookupBrick(vec3i(bx, by, bz), &ht);
        if (slot == INVALID_SLOT) { continue; }

        let bBaseVox = vec3i(bx * 8, by * 8, bz * 8);
        let lo = max(minVox, bBaseVox);
        let hi = min(maxVox, bBaseVox + vec3i(7));
        let slotBase = slot * 512u;

        for (var vz = lo.z; vz <= hi.z; vz++) {
          let dz = (f32(vz) + 0.5) * CELL_SZ - pos.z;
          let dz2 = dz * dz;
          let lz = u32(vz - bBaseVox.z) << 6u;
          for (var vy = lo.y; vy <= hi.y; vy++) {
            let dy = (f32(vy) + 0.5) * CELL_SZ - pos.y;
            let dyz2 = dy * dy + dz2;
            if (dyz2 >= rEff * rEff) { continue; }
            let lyz = (u32(vy - bBaseVox.y) << 3u) + lz;
            for (var vx = lo.x; vx <= hi.x; vx++) {
              let dx = (f32(vx) + 0.5) * CELL_SZ - pos.x;
              let u2 = (dx * dx + dyz2) * invR2;
              if (u2 >= 1.0) { continue; }
              let w = (1.0 - u2) * (1.0 - u2);
              let dW = densBase * w;
              let vIdx = (slotBase + u32(vx - bBaseVox.x) + lyz) * 4u;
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
    }
  }
}
`;

export const SHADER_SPARSE_RESOLVE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> splatBuf: array<u32>;
@group(0) @binding(1) var brickDensityOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> bmAtomic: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;
var<workgroup> wgAct: atomic<u32>;
var<workgroup> wgFlags: atomic<u32>;
var<workgroup> wgNeighbors: array<u32, 27>;

fn resolveSplatVoxel(lin: u32) -> vec4f {
  let vIdx = lin * 4u;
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
  return vec4f(sigmaT, albedo, fireTemp, fireEmit);
}

// Indirect dispatch: (nActive, 1, 1) with workgroup_size(4, 4, 4) — resolves 8^3 interior + 1-voxel 10^3 padded border!
@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let slot = wgid.x;
  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
    atomicStore(&wgAct, 0u);
    atomicStore(&wgFlags, 0u);
  }
  if (lidx < 27u) {
    wgNeighbors[lidx] = atomicLoad(&bmAtomic[BM_OFF_NEIGHBORS + slot * 27u + lidx]);
  }
  workgroupBarrier();

  let tileOrig = brickTileOrigin(slot);
  let baseV = lid * 2u;
  var cellOcc = false;
  var cellFire = false;
  var localAct = 0u;

  for (var oz = 0u; oz < 2u; oz++) {
    for (var oy = 0u; oy < 2u; oy++) {
      for (var ox = 0u; ox < 2u; ox++) {
        let v = baseV + vec3u(ox, oy, oz);
        let lin = slot * 512u + v.x + (v.y << 3u) + (v.z << 6u);
        let res = resolveSplatVoxel(lin);
        textureStore(brickDensityOut, tileOrig + vec3i(v), res);
        if (res.x > 0.0 || res.w > 0.0) {
          cellOcc = true;
          localAct++;
          if (res.w > 0.08) { cellFire = true; }
        }
      }
    }
  }

  // Fill 1-voxel padded border shell (10^3 - 8^3 = 488 border voxels) directly from neighbor splatBuf so primary march is 100% hardware trilinear!
  for (var idx = lidx; idx < 1000u; idx += 64u) {
    let px = i32(idx % 10u) - 1;
    let py = i32((idx / 10u) % 10u) - 1;
    let pz = i32(idx / 100u) - 1;
    if (px >= 0 && px < 8 && py >= 0 && py < 8 && pz >= 0 && pz < 8) { continue; }
    let dbx = select(0, -1, px < 0) + select(0, 1, px > 7);
    let dby = select(0, -1, py < 0) + select(0, 1, py > 7);
    let dbz = select(0, -1, pz < 0) + select(0, 1, pz > 7);
    let nIdx = u32((dbx + 1) + (dby + 1) * 3 + (dbz + 1) * 9);
    let nSlot = wgNeighbors[nIdx];
    var bVal = vec4f(0.0);
    if (nSlot != INVALID_SLOT) {
      let lx = u32(px - dbx * 8);
      let ly = u32(py - dby * 8);
      let lz = u32(pz - dbz * 8);
      let nLin = nSlot * 512u + lx + (ly << 3u) + (lz << 6u);
      bVal = resolveSplatVoxel(nLin);
    }
    textureStore(brickDensityOut, tileOrig + vec3i(px, py, pz), bVal);
  }

  if (localAct > 0u) { atomicAdd(&wgAct, localAct); }
  if (cellOcc) {
    let bitIdx = lid.x + (lid.y << 2u) + (lid.z << 4u);
    if (bitIdx < 32u) { atomicOr(&wgLo, 1u << bitIdx); }
    else { atomicOr(&wgHi, 1u << (bitIdx - 32u)); }
    atomicOr(&wgFlags, select(4u, 6u, cellFire));
  }
  workgroupBarrier();

  if (lidx == 0u) {
    let act = atomicLoad(&wgAct);
    if (act > 0u) { atomicAdd(&bmAtomic[BM_OFF_COUNTERS + 7u], act); }
    atomicStore(&bmAtomic[BM_OFF_OCC_MASK + slot * 2u], atomicLoad(&wgLo));
    atomicStore(&bmAtomic[BM_OFF_OCC_MASK + slot * 2u + 1u], atomicLoad(&wgHi));
    let fl = atomicLoad(&wgFlags);
    if (fl != 0u) {
      atomicOr(&bmAtomic[BM_OFF_ACTIVE_BRICKS + slot * 4u + 3u], fl);
    }
  }
}
`;

export const SHADER_SPARSE_DILATE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read_write> bm: array<u32>;

var<workgroup> wgNeighbors: array<u32, 27>;
var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let slot = wgid.x;
  if (lidx < 27u) {
    wgNeighbors[lidx] = bm[BM_OFF_NEIGHBORS + slot * 27u + lidx];
  }
  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
  }
  workgroupBarrier();

  let c = vec3i(lid);
  var occ = false;
  for (var dz = -1; dz <= 1; dz++) {
    let nz = c.z + dz;
    let dbz = (nz >> 2u) + 1;
    let lz = u32(nz & 3);
    for (var dy = -1; dy <= 1; dy++) {
      let ny = c.y + dy;
      let dby = (ny >> 2u) + 1;
      let ly = u32(ny & 3);
      for (var dx = -1; dx <= 1; dx++) {
        let nx = c.x + dx;
        let dbx = (nx >> 2u) + 1;
        let lx = u32(nx & 3);
        let nSlot = wgNeighbors[u32(dbx + dby * 3 + dbz * 9)];
        if (nSlot != INVALID_SLOT) {
          let bitIdx = lx + (ly << 2u) + (lz << 4u);
          let w = bm[BM_OFF_OCC_MASK + nSlot * 2u + select(1u, 0u, (bitIdx < 32u))];
          if (((w >> (bitIdx & 31u)) & 1u) != 0u) {
            occ = true; break;
          }
        }
      }
      if (occ) { break; }
    }
    if (occ) { break; }
  }

  if (occ) {
    let bitIdx = lid.x + (lid.y << 2u) + (lid.z << 4u);
    if (bitIdx < 32u) { atomicOr(&wgLo, 1u << bitIdx); }
    else { atomicOr(&wgHi, 1u << (bitIdx - 32u)); }
  }
  workgroupBarrier();

  if (lidx == 0u) {
    bm[BM_OFF_DILATED_MASK + slot * 2u] = atomicLoad(&wgLo);
    bm[BM_OFF_DILATED_MASK + slot * 2u + 1u] = atomicLoad(&wgHi);
  }
}
`;

export const SHADER_SPARSE_SUN_TRANS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickDensityTex: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> ht: array<u32>;
@group(0) @binding(3) var<storage, read> bm: array<u32>;
@group(0) @binding(4) var<storage, read_write> brickSunOut: array<vec2u>;

fn marchSunSparseTau(pStart: vec3f, sunDir: vec3f, invRd: vec3f) -> f32 {
  let hit = intersectBox(pStart, sunDir, MACRO_MIN, MACRO_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 0.0; }

  var t = tStart;
  var tau = 0.0;
  var bCell = clamp(vec3i(floor((pStart + sunDir * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 128; iter++) {
    if (t >= tEnd || tau > 10.0) { break; }
    if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }

    let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
    if (!superMacroOccupied(sm, &bm)) {
      let g = stepOutOf(sm * 4, 4, pStart, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }

    let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
    let mMask = macroCellMask(mc, &bm);
    if (mMask == 0u) {
      let g = stepOutOf(mc * 2, 2, pStart, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }

    let sub = vec3u(bCell) & vec3u(1u);
    let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
    let gB = stepOutOf(bCell, 1, pStart, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));

    if ((mMask & subBit) != 0u) {
      let worldB = bCell - vec3i(32, 0, 32);
      let slot = hashLookupBrick(worldB, &ht);
      if (slot != INVALID_SLOT) {
        let loOcc = bm[BM_OFF_OCC_MASK + slot * 2u];
        let hiOcc = bm[BM_OFF_OCC_MASK + slot * 2u + 1u];
        if ((loOcc | hiOcc) != 0u) {
          let tBEnd = min(tEnd, gB.tExit);
          let segLen = max(0.0, tBEnd - t);
          if (segLen > 1e-4) {
            let nSub = clamp(i32(ceil(segLen * 3.2)), 1, 8);
            let dt = segLen / f32(nSub);
            let bMinW = vec3f(worldB) * BRICK_SPAN;
            let tileOrig = brickTileOrigin(slot);
            for (var s = 0; s < nSub; s++) {
              let ps = pStart + sunDir * (t + (f32(s) + 0.5) * dt);
              let lv = clamp(vec3i(floor((ps - bMinW) * INV_CELL_SZ)), vec3i(0), vec3i(7));
              tau += textureLoad(brickDensityTex, tileOrig + lv, 0).r * dt;
            }
          }
        }
      }
    }
    t = max(t, gB.tExit);
    bCell = gB.cell;
  }
  return min(tau, 10.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let slot = wgid.x;
  let outIdx = slot * 64u + lid.x + (lid.y << 2u) + (lid.z << 4u);

  if (!sparseDilatedBitTest(slot, lid, &bm)) {
    brickSunOut[outIdx] = packHalf4(vec4f(1.0, 1.0, 1.0, 1.0));
    return;
  }

  let ab = BM_OFF_ACTIVE_BRICKS + slot * 4u;
  let b = vec3i(bitcast<i32>(bm[ab + 0u]), bitcast<i32>(bm[ab + 1u]), bitcast<i32>(bm[ab + 2u]));
  let p = vec3f(b) * BRICK_SPAN + (vec3f(lid) + vec3f(0.5)) * RAD_CELL_SZ;
  let sunDir = params.v4.xyz;
  let invRd = safeInvDir(sunDir);

  let tau = marchSunSparseTau(p, sunDir, invRd);
  let tSmoke = exp(-tau);

  // 8-corner sub-cell solid shadow average
  var vis = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 0.5 - vec3f(0.25);
    vis += solidSunVis(p + o * RAD_CELL_SZ, sunDir);
  }
  let tSun = tSmoke * (vis * 0.125);
  brickSunOut[outIdx] = packHalf4(vec4f(tSun, sqrt(tSun), tSmoke, 1.0));
}
`;

export const SHADER_SPARSE_DIRECT_MIP0 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickDensityTex: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(3) var<storage, read> bm: array<u32>;
@group(0) @binding(4) var<storage, read_write> brickRadOut: array<vec2u>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let slot = wgid.x;
  let cellIdx = lid.x + (lid.y << 2u) + (lid.z << 4u);
  let outBase = (slot * 64u + cellIdx) * 6u;

  if (!sparseOccBitTest(slot, lid, &bm)) {
    let z = vec2u(0u);
    for (var f = 0u; f < 6u; f++) { brickRadOut[outBase + f] = z; }
    return;
  }

  let tileOrig = brickTileOrigin(slot) + vec3i(lid * 2u);
  var sumSigma = 0.0;
  var sumScat = 0.0;
  var sumEmit = vec3f(0.0);
  for (var oz = 0; oz < 2; oz++) {
    for (var oy = 0; oy < 2; oy++) {
      for (var ox = 0; ox < 2; ox++) {
        let vf = textureLoad(brickDensityTex, tileOrig + vec3i(ox, oy, oz), 0);
        sumSigma += vf.r;
        sumScat += vf.r * vf.g;
        if (vf.a > 1e-4) {
          sumEmit += blackbodyRGB(vf.b) * vf.a;
        }
      }
    }
  }
  let sigmaT = sumSigma * 0.125;
  let sigmaS = sumScat * 0.125;
  let emitCol = sumEmit * 0.125;
  let tSun = unpackHalf4(brickSun[slot * 64u + cellIdx]).r;
  let directBase = sigmaS * params.v5.xyz * tSun;
  let integ = stepIntegFactor(sigmaT, RAD_CELL_SZ);
  let alpha = 1.0 - exp(-sigmaT * RAD_CELL_SZ);

  let phases = array<f32, 6>(
    params.v6.x, params.v6.y, params.v6.z,
    params.v6.w, params.v7.x, params.v7.y
  );
  for (var f = 0u; f < 6u; f++) {
    brickRadOut[outBase + f] = packHalf4(vec4f((emitCol + directBase * phases[f]) * integ, alpha));
  }
}
`;

export const SHADER_SPARSE_BRICK_MIP12 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> brickRadIn: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> radMips: array<vec2u>;

var<workgroup> wgMip1: array<vec4f, 48>; // 8 cells * 6 faces

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn combine8(
  c000: vec4f, c100: vec4f, c010: vec4f, c110: vec4f,
  c001: vec4f, c101: vec4f, c011: vec4f, c111: vec4f,
  faceId: u32
) -> vec4f {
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

fn loadMip0(slot: u32, x: u32, y: u32, z: u32, f: u32) -> vec4f {
  return unpackHalf4(brickRadIn[(slot * 64u + x + (y << 2u) + (z << 4u)) * 6u + f]);
}

// 1 workgroup (48 threads = 8 mip1 cells x 6 faces) per active brick: computes BOTH mip1 (2^3) and mip2 (1^3) in one pass!
@compute @workgroup_size(48, 1, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let slot = wgid.x;
  let m1Cell = lidx / 6u; // 0..7
  let faceId = lidx - m1Cell * 6u;
  let bx = (m1Cell & 1u) * 2u;
  let by = ((m1Cell >> 1u) & 1u) * 2u;
  let bz = (m1Cell >> 2u) * 2u;

  let v1 = combine8(
    loadMip0(slot, bx,     by,     bz,     faceId),
    loadMip0(slot, bx + 1u, by,     bz,     faceId),
    loadMip0(slot, bx,     by + 1u, bz,     faceId),
    loadMip0(slot, bx + 1u, by + 1u, bz,     faceId),
    loadMip0(slot, bx,     by,     bz + 1u, faceId),
    loadMip0(slot, bx + 1u, by,     bz + 1u, faceId),
    loadMip0(slot, bx,     by + 1u, bz + 1u, faceId),
    loadMip0(slot, bx + 1u, by + 1u, bz + 1u, faceId),
    faceId
  );
  wgMip1[lidx] = v1;
  radMips[RM_OFF_MIP1 + (slot * 8u + m1Cell) * 6u + faceId] = packHalf4(v1);

  workgroupBarrier();

  if (lidx < 6u) {
    let f = lidx;
    let v2 = combine8(
      wgMip1[0u * 6u + f], wgMip1[1u * 6u + f], wgMip1[2u * 6u + f], wgMip1[3u * 6u + f],
      wgMip1[4u * 6u + f], wgMip1[5u * 6u + f], wgMip1[6u * 6u + f], wgMip1[7u * 6u + f],
      f
    );
    radMips[RM_OFF_MIP2 + slot * 6u + f] = packHalf4(v2);
  }
}
`;

export const SHADER_SPARSE_SUPER_MIP3 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> ht: array<u32>;
@group(0) @binding(1) var<storage, read> bm: array<u32>;
@group(0) @binding(2) var<storage, read_write> radMips: array<vec2u>;

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn combine8(
  c000: vec4f, c100: vec4f, c010: vec4f, c110: vec4f,
  c001: vec4f, c101: vec4f, c011: vec4f, c111: vec4f,
  faceId: u32
) -> vec4f {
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

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let s3 = gid.x;
  let nS3 = min(bm[BM_OFF_COUNTERS + 3u], MAX_SUPER3);
  if (s3 >= nS3) { return; }

  let off = BM_OFF_SUPER3_COORDS + s3 * 4u;
  let sb = vec3i(bitcast<i32>(bm[off + 0u]), bitcast<i32>(bm[off + 1u]), bitcast<i32>(bm[off + 2u]));
  let baseB = sb * 2;

  var slots = array<u32, 8>(
    hashLookupBrick(baseB + vec3i(0, 0, 0), &ht),
    hashLookupBrick(baseB + vec3i(1, 0, 0), &ht),
    hashLookupBrick(baseB + vec3i(0, 1, 0), &ht),
    hashLookupBrick(baseB + vec3i(1, 1, 0), &ht),
    hashLookupBrick(baseB + vec3i(0, 0, 1), &ht),
    hashLookupBrick(baseB + vec3i(1, 0, 1), &ht),
    hashLookupBrick(baseB + vec3i(0, 1, 1), &ht),
    hashLookupBrick(baseB + vec3i(1, 1, 1), &ht)
  );

  for (var f = 0u; f < 6u; f++) {
    let c000 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[0] * 6u + f]), (slots[0] != INVALID_SLOT));
    let c100 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[1] * 6u + f]), (slots[1] != INVALID_SLOT));
    let c010 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[2] * 6u + f]), (slots[2] != INVALID_SLOT));
    let c110 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[3] * 6u + f]), (slots[3] != INVALID_SLOT));
    let c001 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[4] * 6u + f]), (slots[4] != INVALID_SLOT));
    let c101 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[5] * 6u + f]), (slots[5] != INVALID_SLOT));
    let c011 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[6] * 6u + f]), (slots[6] != INVALID_SLOT));
    let c111 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP2 + slots[7] * 6u + f]), (slots[7] != INVALID_SLOT));
    radMips[RM_OFF_MIP3 + s3 * 6u + f] = packHalf4(combine8(c000, c100, c010, c110, c001, c101, c011, c111, f));
  }
}
`;

export const SHADER_SPARSE_SUPER_MIP4 = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> ht: array<u32>;
@group(0) @binding(1) var<storage, read> bm: array<u32>;
@group(0) @binding(2) var<storage, read_write> radMips: array<vec2u>;

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn combine8(
  c000: vec4f, c100: vec4f, c010: vec4f, c110: vec4f,
  c001: vec4f, c101: vec4f, c011: vec4f, c111: vec4f,
  faceId: u32
) -> vec4f {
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

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let s4 = gid.x;
  let nS4 = min(bm[BM_OFF_COUNTERS + 5u], MAX_SUPER4);
  if (s4 >= nS4) { return; }

  let off = BM_OFF_SUPER4_COORDS + s4 * 4u;
  let sb = vec3i(bitcast<i32>(bm[off + 0u]), bitcast<i32>(bm[off + 1u]), bitcast<i32>(bm[off + 2u]));
  let base3 = sb * 2;

  var slots = array<u32, 8>(
    hashLookupSuper3(base3 + vec3i(0, 0, 0), &ht),
    hashLookupSuper3(base3 + vec3i(1, 0, 0), &ht),
    hashLookupSuper3(base3 + vec3i(0, 1, 0), &ht),
    hashLookupSuper3(base3 + vec3i(1, 1, 0), &ht),
    hashLookupSuper3(base3 + vec3i(0, 0, 1), &ht),
    hashLookupSuper3(base3 + vec3i(1, 0, 1), &ht),
    hashLookupSuper3(base3 + vec3i(0, 1, 1), &ht),
    hashLookupSuper3(base3 + vec3i(1, 1, 1), &ht)
  );

  for (var f = 0u; f < 6u; f++) {
    let c000 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[0] * 6u + f]), (slots[0] != INVALID_SLOT));
    let c100 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[1] * 6u + f]), (slots[1] != INVALID_SLOT));
    let c010 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[2] * 6u + f]), (slots[2] != INVALID_SLOT));
    let c110 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[3] * 6u + f]), (slots[3] != INVALID_SLOT));
    let c001 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[4] * 6u + f]), (slots[4] != INVALID_SLOT));
    let c101 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[5] * 6u + f]), (slots[5] != INVALID_SLOT));
    let c011 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[6] * 6u + f]), (slots[6] != INVALID_SLOT));
    let c111 = select(vec4f(0.0), unpackHalf4(radMips[RM_OFF_MIP3 + slots[7] * 6u + f]), (slots[7] != INVALID_SLOT));
    radMips[RM_OFF_MIP4 + s4 * 6u + f] = packHalf4(combine8(c000, c100, c010, c110, c001, c101, c011, c111, f));
  }
}
`;

// ============================================================================
// Pass A14: csSparseMultiBounce — 14-Cone Exact-32M Voronoi HG (g=0.65) Over ONLY nActive Bricks!
//   Computes ALL 6 FACES in ONE pass (half the cone work of 3D texture pipelines!).
//   Short steps use workgroup-cached 27-neighbor slots (0 hash lookups!);
//   Medium/long steps use unified spatial hash + coarse super-brick mip3/mip4 — automatically
//   bouncing firelight from Emitter 1 straight into Emitter 2's white smoke!
// ============================================================================
export const SHADER_SPARSE_MULTI_BOUNCE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickDensityTex: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(3) var<storage, read> brickRadIn: array<vec2u>;
@group(0) @binding(4) var<storage, read> radMips: array<vec2u>;
@group(0) @binding(5) var<storage, read> ht: array<u32>;
@group(0) @binding(6) var<storage, read> bm: array<u32>;
@group(0) @binding(7) var<storage, read_write> brickRadOut: array<vec2u>;

var<workgroup> wgNeighbors: array<u32, 27>;
var<workgroup> wgBrickCoord: vec3i;

fn lookupBrickFast(b: vec3i) -> u32 {
  let db = b - wgBrickCoord;
  if (all(db >= vec3i(-1)) && all(db <= vec3i(1))) {
    return wgNeighbors[u32((db.x + 1) + (db.y + 1) * 3 + (db.z + 1) * 9)];
  }
  return hashLookupBrick(b, &ht);
}

fn sampleSparseFaceLevel(cellPos: vec3f, faceIdx: u32, level: u32) -> vec4f {
  if (level == 0u) {
    let c = vec3i(floor(cellPos));
    let b = radToBrick(c);
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    let lc = vec3u(c & vec3i(3));
    return unpackHalf4(brickRadIn[(slot * 64u + lc.x + (lc.y << 2u) + (lc.z << 4u)) * 6u + faceIdx]);
  }
  if (level == 1u) {
    let c1 = vec3i(floor(cellPos * 0.5));
    let b = vec3i(c1.x >> 1u, c1.y >> 1u, c1.z >> 1u);
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    let lc = vec3u(c1 & vec3i(1));
    return unpackHalf4(radMips[RM_OFF_MIP1 + (slot * 8u + lc.x + (lc.y << 1u) + (lc.z << 2u)) * 6u + faceIdx]);
  }
  if (level == 2u) {
    let b = vec3i(floor(cellPos * 0.25));
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    return unpackHalf4(radMips[RM_OFF_MIP2 + slot * 6u + faceIdx]);
  }
  if (level == 3u) {
    let sb = vec3i(floor(cellPos * 0.125));
    let s3 = hashLookupSuper3(sb, &ht);
    if (s3 == INVALID_SLOT) { return vec4f(0.0); }
    return unpackHalf4(radMips[RM_OFF_MIP3 + s3 * 6u + faceIdx]);
  }
  let sb4 = vec3i(floor(cellPos * 0.0625));
  let s4 = hashLookupSuper4(sb4, &ht);
  if (s4 == INVALID_SLOT) { return vec4f(0.0); }
  return unpackHalf4(radMips[RM_OFF_MIP4 + s4 * 6u + faceIdx]);
}

fn sampleSparseDirLevel(cellPos: vec3f, fx: u32, fy: u32, fz: u32, level: u32) -> vec4f {
  // For diagonals propDir*propDir = (1/3, 1/3, 1/3)
  if (level == 0u) {
    let c = vec3i(floor(cellPos));
    let b = radToBrick(c);
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    let lc = vec3u(c & vec3i(3));
    let base = (slot * 64u + lc.x + (lc.y << 2u) + (lc.z << 4u)) * 6u;
    return (unpackHalf4(brickRadIn[base + fx]) + unpackHalf4(brickRadIn[base + fy]) + unpackHalf4(brickRadIn[base + fz])) * (1.0 / 3.0);
  }
  if (level == 1u) {
    let c1 = vec3i(floor(cellPos * 0.5));
    let b = vec3i(c1.x >> 1u, c1.y >> 1u, c1.z >> 1u);
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    let lc = vec3u(c1 & vec3i(1));
    let base = RM_OFF_MIP1 + (slot * 8u + lc.x + (lc.y << 1u) + (lc.z << 2u)) * 6u;
    return (unpackHalf4(radMips[base + fx]) + unpackHalf4(radMips[base + fy]) + unpackHalf4(radMips[base + fz])) * (1.0 / 3.0);
  }
  if (level == 2u) {
    let b = vec3i(floor(cellPos * 0.25));
    let slot = lookupBrickFast(b);
    if (slot == INVALID_SLOT) { return vec4f(0.0); }
    let base = RM_OFF_MIP2 + slot * 6u;
    return (unpackHalf4(radMips[base + fx]) + unpackHalf4(radMips[base + fy]) + unpackHalf4(radMips[base + fz])) * (1.0 / 3.0);
  }
  if (level == 3u) {
    let sb = vec3i(floor(cellPos * 0.125));
    let s3 = hashLookupSuper3(sb, &ht);
    if (s3 == INVALID_SLOT) { return vec4f(0.0); }
    let base = RM_OFF_MIP3 + s3 * 6u;
    return (unpackHalf4(radMips[base + fx]) + unpackHalf4(radMips[base + fy]) + unpackHalf4(radMips[base + fz])) * (1.0 / 3.0);
  }
  let sb4 = vec3i(floor(cellPos * 0.0625));
  let s4 = hashLookupSuper4(sb4, &ht);
  if (s4 == INVALID_SLOT) { return vec4f(0.0); }
  let base = RM_OFF_MIP4 + s4 * 6u;
  return (unpackHalf4(radMips[base + fx]) + unpackHalf4(radMips[base + fy]) + unpackHalf4(radMips[base + fz])) * (1.0 / 3.0);
}

fn traceSparseAxisCone(cellOrigin: vec3f, selfBase: u32, coneDir: vec3f, propFaceIdx: u32, sunDir: vec3f, sunCol: vec3f) -> vec3f {
  var tCenters = array<f32, 6>(1.00, 2.20, 4.10, 7.30, 12.7, 21.7);
  var dts      = array<f32, 6>(1.00, 1.40, 2.40, 4.10, 6.80, 11.4);
  var levels   = array<u32, 6>(0u,   0u,   1u,   2u,   3u,   3u);
  var cSizes   = array<f32, 6>(1.0,  1.0,  2.0,  4.0,  8.0,  8.0);

  let selfSmp = unpackHalf4(brickRadIn[selfBase + propFaceIdx]);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  let tHalf = sqrt(max(1e-5, 1.0 - aSelf));
  var accRad = selfSmp.rgb / (1.0 + tHalf);
  var trans = tHalf;

  for (var s = 0; s < 6; s++) {
    if (trans < 0.015) { break; }
    let cPos = cellOrigin + coneDir * tCenters[s];
    if (cPos.y < 0.0) { break; }
    let smp = sampleSparseFaceLevel(cPos, propFaceIdx, levels[s]);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cSizes[s];
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.01) {
    accRad += trans * envBounceCol(coneDir, sunDir, sunCol);
  }
  return accRad;
}

fn traceSparseDiagCone(cellOrigin: vec3f, selfBase: u32, coneDir: vec3f, sunDir: vec3f, sunCol: vec3f) -> vec3f {
  var tCenters = array<f32, 5>(1.30, 2.85, 5.50, 10.0, 17.8);
  var dts      = array<f32, 5>(1.25, 1.90, 3.30, 5.80, 10.0);
  var levels   = array<u32, 5>(0u,   1u,   2u,   2u,   3u);
  var cSizes   = array<f32, 5>(1.0,  2.0,  4.0,  4.0,  8.0);

  let propDir = -coneDir;
  let fx = select(1u, 0u, (propDir.x >= 0.0));
  let fy = select(3u, 2u, (propDir.y >= 0.0));
  let fz = select(5u, 4u, (propDir.z >= 0.0));

  let selfSmp = (unpackHalf4(brickRadIn[selfBase + fx]) + unpackHalf4(brickRadIn[selfBase + fy]) + unpackHalf4(brickRadIn[selfBase + fz])) * (1.0 / 3.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  for (var s = 0; s < 5; s++) {
    if (trans < 0.02) { break; }
    let cPos = cellOrigin + coneDir * tCenters[s];
    if (cPos.y < 0.0) { break; }
    let smp = sampleSparseDirLevel(cPos, fx, fy, fz, levels[s]);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cSizes[s];
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.015) {
    accRad += trans * envBounceCol(coneDir, sunDir, sunCol);
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let slot = wgid.x;
  if (lidx < 27u) {
    wgNeighbors[lidx] = bm[BM_OFF_NEIGHBORS + slot * 27u + lidx];
  }
  if (lidx == 0u) {
    let ab = BM_OFF_ACTIVE_BRICKS + slot * 4u;
    wgBrickCoord = vec3i(bitcast<i32>(bm[ab + 0u]), bitcast<i32>(bm[ab + 1u]), bitcast<i32>(bm[ab + 2u]));
  }
  workgroupBarrier();

  let cellIdx = lid.x + (lid.y << 2u) + (lid.z << 4u);
  let selfBase = (slot * 64u + cellIdx) * 6u;
  let isFinalMs = (params.u1.w & 1u) != 0u;

  // On intermediate bounce passes, only occupied cells emit/scatter; on final pass, dilated 1-cell halo gets smooth irradiance!
  let isCellActive = select(sparseOccBitTest(slot, lid, &bm), sparseDilatedBitTest(slot, lid, &bm), isFinalMs);
  if (!isCellActive) {
    let z = vec2u(0u);
    for (var f = 0u; f < 6u; f++) { brickRadOut[selfBase + f] = z; }
    return;
  }

  let cellOrigin = vec3f(wgBrickCoord * 4 + vec3i(lid)) + vec3f(0.5);
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;

  let inFromPX = traceSparseAxisCone(cellOrigin, selfBase, vec3f( 1.0,  0.0,  0.0), 1u, sunDir, sunCol);
  let inFromNX = traceSparseAxisCone(cellOrigin, selfBase, vec3f(-1.0,  0.0,  0.0), 0u, sunDir, sunCol);
  let inFromPY = traceSparseAxisCone(cellOrigin, selfBase, vec3f( 0.0,  1.0,  0.0), 3u, sunDir, sunCol);
  let inFromNY = traceSparseAxisCone(cellOrigin, selfBase, vec3f( 0.0, -1.0,  0.0), 2u, sunDir, sunCol);
  let inFromPZ = traceSparseAxisCone(cellOrigin, selfBase, vec3f( 0.0,  0.0,  1.0), 5u, sunDir, sunCol);
  let inFromNZ = traceSparseAxisCone(cellOrigin, selfBase, vec3f( 0.0,  0.0, -1.0), 4u, sunDir, sunCol);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  let d = 0.57735027;
  let dPPP = traceSparseDiagCone(cellOrigin, selfBase, vec3f( d,  d,  d), sunDir, sunCol);
  let dPPN = traceSparseDiagCone(cellOrigin, selfBase, vec3f( d,  d, -d), sunDir, sunCol);
  let dPNP = traceSparseDiagCone(cellOrigin, selfBase, vec3f( d, -d,  d), sunDir, sunCol);
  let dPNN = traceSparseDiagCone(cellOrigin, selfBase, vec3f( d, -d, -d), sunDir, sunCol);
  let dNPP = traceSparseDiagCone(cellOrigin, selfBase, vec3f(-d,  d,  d), sunDir, sunCol);
  let dNPN = traceSparseDiagCone(cellOrigin, selfBase, vec3f(-d,  d, -d), sunDir, sunCol);
  let dNNP = traceSparseDiagCone(cellOrigin, selfBase, vec3f(-d, -d,  d), sunDir, sunCol);
  let dNNN = traceSparseDiagCone(cellOrigin, selfBase, vec3f(-d, -d, -d), sunDir, sunCol);

  let diagToPX = dNPP + dNPN + dNNP + dNNN;
  let diagToNX = dPPP + dPPN + dPNP + dPNN;
  let diagToPY = dPNP + dPNN + dNNP + dNNN;
  let diagToNY = dPPP + dPPN + dNPP + dNPN;
  let diagToPZ = dPPN + dPNN + dNPN + dNNN;
  let diagToNZ = dPPP + dPNP + dNPP + dNNP;

  let ms = array<vec3f, 6>(
    inFromNX * HG14_CARD_FWD + inFromPX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToPX * HG14_DIAG_FWD + diagToNX * HG14_DIAG_BACK,
    inFromPX * HG14_CARD_FWD + inFromNX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToNX * HG14_DIAG_FWD + diagToPX * HG14_DIAG_BACK,
    inFromNY * HG14_CARD_FWD + inFromPY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToPY * HG14_DIAG_FWD + diagToNY * HG14_DIAG_BACK,
    inFromPY * HG14_CARD_FWD + inFromNY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToNY * HG14_DIAG_FWD + diagToPY * HG14_DIAG_BACK,
    inFromNZ * HG14_CARD_FWD + inFromPZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToPZ * HG14_DIAG_FWD + diagToNZ * HG14_DIAG_BACK,
    inFromPZ * HG14_CARD_FWD + inFromNZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToNZ * HG14_DIAG_FWD + diagToPZ * HG14_DIAG_BACK
  );

  if (isFinalMs) {
    for (var f = 0u; f < 6u; f++) {
      brickRadOut[selfBase + f] = packHalf4(vec4f(ms[f], 1.0));
    }
    return;
  }

  let tileOrig = brickTileOrigin(slot) + vec3i(lid * 2u);
  var sumSigma = 0.0;
  var sumScat = 0.0;
  var sumEmit = vec3f(0.0);
  for (var oz = 0; oz < 2; oz++) {
    for (var oy = 0; oy < 2; oy++) {
      for (var ox = 0; ox < 2; ox++) {
        let vf = textureLoad(brickDensityTex, tileOrig + vec3i(ox, oy, oz), 0);
        sumSigma += vf.r;
        sumScat += vf.r * vf.g;
        if (vf.a > 1e-4) { sumEmit += blackbodyRGB(vf.b) * vf.a; }
      }
    }
  }
  let sigmaT = sumSigma * 0.125;
  let sigmaS = sumScat * 0.125;
  let emitCol = sumEmit * 0.125;
  let tSun = unpackHalf4(brickSun[slot * 64u + cellIdx]).r;
  let directBase = sigmaS * sunCol * tSun;
  let integ = stepIntegFactor(sigmaT, RAD_CELL_SZ);
  let alpha = 1.0 - exp(-sigmaT * RAD_CELL_SZ);
  let phases = array<f32, 6>(params.v6.x, params.v6.y, params.v6.z, params.v6.w, params.v7.x, params.v7.y);

  for (var f = 0u; f < 6u; f++) {
    brickRadOut[selfBase + f] = packHalf4(vec4f((emitCol + directBase * phases[f] + sigmaS * ms[f]) * integ, alpha));
  }
}
`;

// ============================================================================
// Pass A15: csPrimarySparse — Tear-Free stepOutOf Raymarch Through Macro-Grid + Sparse Hash Bricks
//   Zero box boundaries, zero box-edge popping, O(1) neighbor trilinear!
// ============================================================================
export const SHADER_PRIMARY_SPARSE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickDensityTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(4) var<storage, read> brickRadFinal: array<vec2u>;
@group(0) @binding(5) var<storage, read> ht: array<u32>;
@group(0) @binding(6) var<storage, read> bm: array<u32>;
@group(0) @binding(7) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var auxOut: texture_storage_2d<rgba16float, write>;

fn solidVolShadowSparse(pHit: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pHit, sunDir, MACRO_MIN, MACRO_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 1.0; }
  let invRd = safeInvDir(sunDir);
  var t = tStart;
  var tau = 0.0;
  var bCell = clamp(vec3i(floor((pHit + sunDir * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 112; iter++) {
    if (t >= tEnd || tau > 7.0) { break; }
    if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }
    let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
    if (!superMacroOccupied(sm, &bm)) {
      let g = stepOutOf(sm * 4, 4, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }
    let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
    let mMask = macroCellMask(mc, &bm);
    if (mMask == 0u) {
      let g = stepOutOf(mc * 2, 2, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }
    let sub = vec3u(bCell) & vec3u(1u);
    let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
    let gB = stepOutOf(bCell, 1, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
    if ((mMask & subBit) != 0u) {
      let worldB = bCell - vec3i(32, 0, 32);
      let slot = hashLookupBrick(worldB, &ht);
      if (slot != INVALID_SLOT) {
        let loOcc = bm[BM_OFF_OCC_MASK + slot * 2u];
        let hiOcc = bm[BM_OFF_OCC_MASK + slot * 2u + 1u];
        if ((loOcc | hiOcc) != 0u) {
          let segLen = max(0.0, min(tEnd, gB.tExit) - t);
          if (segLen > 1e-4) {
            let nSub = clamp(i32(ceil(segLen * 3.0)), 1, 6);
            let dt = segLen / f32(nSub);
            let bMinW = vec3f(worldB) * BRICK_SPAN;
            let tileOrig = brickTileOrigin(slot);
            for (var s = 0; s < nSub; s++) {
              let ps = pHit + sunDir * (t + (f32(s) + 0.5) * dt);
              let lv = clamp(vec3i(floor((ps - bMinW) * INV_CELL_SZ)), vec3i(0), vec3i(7));
              tau += textureLoad(brickDensityTex, tileOrig + lv, 0).r * dt;
            }
          }
        }
      }
    }
    t = max(t, gB.tExit);
    bCell = gB.cell;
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

  let mHit = intersectBox(ro, rd, MACRO_MIN, MACRO_MAX);
  let tVolStart = max(0.005, mHit.x);
  let tVolEnd = min(tLimit, mHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let jitter = ign(gid.x, gid.y);
    let singleAmb = skyRadiance(vec3f(0.0, 0.65, 0.0), sunDir) * 0.16;

    var t = tVolStart;
    var bCell = clamp(vec3i(floor((ro + rd * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 160; iter++) {
      if (t >= tVolEnd || trans < 0.004) { break; }
      if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }

      // Level 2 skip: 5.12m super-macro bitmask (0 hash lookups!)
      let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
      if (!superMacroOccupied(sm, &bm)) {
        let g = stepOutOf(sm * 4, 4, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
        t = max(t, g.tExit);
        bCell = g.cell;
        continue;
      }

      // Level 1 skip: 2.56m macro-grid 8-bit child mask (0 hash lookups!)
      let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
      let mMask = macroCellMask(mc, &bm);
      if (mMask == 0u) {
        let g = stepOutOf(mc * 2, 2, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
        t = max(t, g.tExit);
        bCell = g.cell;
        continue;
      }

      let sub = vec3u(bCell) & vec3u(1u);
      let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
      let gB = stepOutOf(bCell, 1, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));

      if ((mMask & subBit) != 0u) {
        let worldB = bCell - vec3i(32, 0, 32);
        let slot = hashLookupBrick(worldB, &ht);
        if (slot != INVALID_SLOT) {
          let loDil = bm[BM_OFF_DILATED_MASK + slot * 2u];
          let hiDil = bm[BM_OFF_DILATED_MASK + slot * 2u + 1u];
          if ((loDil | hiDil) != 0u) {
            let tBEnd = min(tVolEnd, gB.tExit);
            let bMinW = vec3f(worldB) * BRICK_SPAN;
            var tc = t;
            var lc = clamp(vec3i(floor((ro + rd * tc - bMinW) * INV_RAD_CELL_SZ)), vec3i(0), vec3i(3));
            var hasPrevL = false;
            var prevSun = 1.0;
            var prevMs = singleAmb;
            for (var ci = 0; ci < 16; ci++) {
              if (tc >= tBEnd || trans < 0.004 || any(lc < vec3i(0)) || any(lc >= vec3i(4))) { break; }
              let gC = stepOutOf(lc, 1, ro, rd, invRd, bMinW, vec3f(RAD_CELL_SZ));
              let occ = sparseDilatedBitTest(slot, vec3u(lc), &bm);
              lc = gC.cell;
              if (!occ) {
                tc = max(tc, gC.tExit);
                hasPrevL = false;
                continue;
              }
              let tCEnd = min(tBEnd, gC.tExit);
              let segLen = max(0.0, tCEnd - tc);
              if (segLen > 1e-5) {
                // Continuous C0 endpoint-interpolated 0.32m lighting (1 trilinear eval per occupied 0.32m cell!)
                var sun0 = prevSun;
                var ms0 = prevMs;
                if (!hasPrevL) {
                  let p0 = ro + rd * tc;
                  sun0 = sampleSparseSunSqrtTrilinear(p0, slot, worldB, &brickSun, &bm);
                  ms0 = select(singleAmb, sampleSparseRadDirTrilinear(p0, propDir, slot, worldB, &brickRadFinal, &bm), mbOn);
                }
                let p1 = ro + rd * tCEnd;
                let sun1 = sampleSparseSunSqrtTrilinear(p1, slot, worldB, &brickSun, &bm);
                let ms1 = select(singleAmb, sampleSparseRadDirTrilinear(p1, propDir, slot, worldB, &brickRadFinal, &bm), mbOn);
                prevSun = sun1;
                prevMs = ms1;
                hasPrevL = true;

                let nSub = clamp(i32(ceil(segLen / 0.11)), 1, 8);
                let dt = segLen / f32(nSub);
                let invN = 1.0 / f32(nSub);
                for (var s = 0; s < nSub; s++) {
                  if (trans < 0.004) { break; }
                  let uCell = (f32(s) + 0.20 + 0.60 * jitter) * invN;
                  let ts = tc + uCell * segLen;
                  let ps = ro + rd * ts;
                  let vf = sampleSparseDensityTrilinear(ps, slot, worldB, brickDensityTex, linSamp, &bm);
                  let sigmaT = vf.r;
                  let emitPow = vf.a;
                  if (sigmaT > 1e-4 || emitPow > 1e-4) {
                    let sigmaS = sigmaT * vf.g;
                    let tSunSqrt = mix(sun0, sun1, uCell);
                    let tSun = tSunSqrt * tSunSqrt;
                    let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
                    let msRad = mix(ms0, ms1, uCell);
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
              tc = max(tc, gC.tExit);
            }
          }
        }
      }
      t = max(t, gB.tExit);
      bCell = gB.cell;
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
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowSparse(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    let fireSolid = solidFireBounce(pHit, solid.nrm, alb, params.v0.w);
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, f32(solid.matId), trans));
}
`;

// ============================================================================
// Pass A15b: csPrimarySparseVolHalf — Half-Resolution Volumetric March + Soft Smoke Shadows (1/4 pixels)
//   Outputs volHalfOut = (accRad.rgb, trans) and volHalfAuxOut = (tLimit, tSunVol, matId, cumTau)
// ============================================================================
export const SHADER_PRIMARY_SPARSE_VOL_HALF = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickDensityTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(4) var<storage, read> brickRadFinal: array<vec2u>;
@group(0) @binding(5) var<storage, read> ht: array<u32>;
@group(0) @binding(6) var<storage, read> bm: array<u32>;
@group(0) @binding(7) var volHalfOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var volHalfAuxOut: texture_storage_2d<rgba16float, write>;

fn solidVolShadowSparseHalf(pHit: vec3f, sunDir: vec3f) -> f32 {
  let hit = intersectBox(pHit, sunDir, MACRO_MIN, MACRO_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 1.0; }
  let invRd = safeInvDir(sunDir);
  var t = tStart;
  var tau = 0.0;
  var bCell = clamp(vec3i(floor((pHit + sunDir * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 112; iter++) {
    if (t >= tEnd || tau > 7.0) { break; }
    if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }
    let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
    if (!superMacroOccupied(sm, &bm)) {
      let g = stepOutOf(sm * 4, 4, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }
    let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
    let mMask = macroCellMask(mc, &bm);
    if (mMask == 0u) {
      let g = stepOutOf(mc * 2, 2, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
      t = max(t, g.tExit);
      bCell = g.cell;
      continue;
    }
    let sub = vec3u(bCell) & vec3u(1u);
    let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
    let gB = stepOutOf(bCell, 1, pHit, sunDir, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
    if ((mMask & subBit) != 0u) {
      let worldB = bCell - vec3i(32, 0, 32);
      let slot = hashLookupBrick(worldB, &ht);
      if (slot != INVALID_SLOT) {
        let loOcc = bm[BM_OFF_OCC_MASK + slot * 2u];
        let hiOcc = bm[BM_OFF_OCC_MASK + slot * 2u + 1u];
        if ((loOcc | hiOcc) != 0u) {
          let segLen = max(0.0, min(tEnd, gB.tExit) - t);
          if (segLen > 1e-4) {
            let nSub = clamp(i32(ceil(segLen * 3.0)), 1, 6);
            let dt = segLen / f32(nSub);
            let bMinW = vec3f(worldB) * BRICK_SPAN;
            let tileOrig = brickTileOrigin(slot);
            for (var s = 0; s < nSub; s++) {
              let ps = pHit + sunDir * (t + (f32(s) + 0.5) * dt);
              let lv = clamp(vec3i(floor((ps - bMinW) * INV_CELL_SZ)), vec3i(0), vec3i(7));
              tau += textureLoad(brickDensityTex, tileOrig + lv, 0).r * dt;
            }
          }
        }
      }
    }
    t = max(t, gB.tExit);
    bCell = gB.cell;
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

  let mHit = intersectBox(ro, rd, MACRO_MIN, MACRO_MAX);
  let tVolStart = max(0.005, mHit.x);
  let tVolEnd = min(tLimit, mHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let jitter = ign(gid.x, gid.y);
    let singleAmb = skyRadiance(vec3f(0.0, 0.65, 0.0), sunDir) * 0.16;

    var t = tVolStart;
    var bCell = clamp(vec3i(floor((ro + rd * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 160; iter++) {
      if (t >= tVolEnd || trans < 0.004) { break; }
      if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }

      let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
      if (!superMacroOccupied(sm, &bm)) {
        let g = stepOutOf(sm * 4, 4, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
        t = max(t, g.tExit);
        bCell = g.cell;
        continue;
      }

      let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
      let mMask = macroCellMask(mc, &bm);
      if (mMask == 0u) {
        let g = stepOutOf(mc * 2, 2, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
        t = max(t, g.tExit);
        bCell = g.cell;
        continue;
      }

      let sub = vec3u(bCell) & vec3u(1u);
      let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
      let gB = stepOutOf(bCell, 1, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));

      if ((mMask & subBit) != 0u) {
        let worldB = bCell - vec3i(32, 0, 32);
        let slot = hashLookupBrick(worldB, &ht);
        if (slot != INVALID_SLOT) {
          let loDil = bm[BM_OFF_DILATED_MASK + slot * 2u];
          let hiDil = bm[BM_OFF_DILATED_MASK + slot * 2u + 1u];
          if ((loDil | hiDil) != 0u) {
            let tBEnd = min(tVolEnd, gB.tExit);
            let bMinW = vec3f(worldB) * BRICK_SPAN;
            var tc = t;
            var lc = clamp(vec3i(floor((ro + rd * tc - bMinW) * INV_RAD_CELL_SZ)), vec3i(0), vec3i(3));
            var hasPrevL = false;
            var prevSun = 1.0;
            var prevMs = singleAmb;
            for (var ci = 0; ci < 16; ci++) {
              if (tc >= tBEnd || trans < 0.004 || any(lc < vec3i(0)) || any(lc >= vec3i(4))) { break; }
              let gC = stepOutOf(lc, 1, ro, rd, invRd, bMinW, vec3f(RAD_CELL_SZ));
              let occ = sparseDilatedBitTest(slot, vec3u(lc), &bm);
              lc = gC.cell;
              if (!occ) {
                tc = max(tc, gC.tExit);
                hasPrevL = false;
                continue;
              }
              let tCEnd = min(tBEnd, gC.tExit);
              let segLen = max(0.0, tCEnd - tc);
              if (segLen > 1e-5) {
                var sun0 = prevSun;
                var ms0 = prevMs;
                if (!hasPrevL) {
                  let p0 = ro + rd * tc;
                  sun0 = sampleSparseSunSqrtTrilinear(p0, slot, worldB, &brickSun, &bm);
                  ms0 = select(singleAmb, sampleSparseRadDirTrilinear(p0, propDir, slot, worldB, &brickRadFinal, &bm), mbOn);
                }
                let p1 = ro + rd * tCEnd;
                let sun1 = sampleSparseSunSqrtTrilinear(p1, slot, worldB, &brickSun, &bm);
                let ms1 = select(singleAmb, sampleSparseRadDirTrilinear(p1, propDir, slot, worldB, &brickRadFinal, &bm), mbOn);
                prevSun = sun1;
                prevMs = ms1;
                hasPrevL = true;

                let nSub = clamp(i32(ceil(segLen / 0.11)), 1, 8);
                let dt = segLen / f32(nSub);
                let invN = 1.0 / f32(nSub);
                for (var s = 0; s < nSub; s++) {
                  if (trans < 0.004) { break; }
                  let uCell = (f32(s) + 0.20 + 0.60 * jitter) * invN;
                  let ts = tc + uCell * segLen;
                  let ps = ro + rd * ts;
                  let vf = sampleSparseDensityTrilinear(ps, slot, worldB, brickDensityTex, linSamp, &bm);
                  let sigmaT = vf.r;
                  let emitPow = vf.a;
                  if (sigmaT > 1e-4 || emitPow > 1e-4) {
                    let sigmaS = sigmaT * vf.g;
                    let tSunSqrt = mix(sun0, sun1, uCell);
                    let tSun = tSunSqrt * tSunSqrt;
                    let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
                    let msRad = mix(ms0, ms1, uCell);
                    let src = emitCol + sigmaS * (sunCol * tSun * phaseSun + msRad);
                    let integ = stepIntegFactor(sigmaT, dt);
                    accRad += trans * src * integ;
                    let stepTau = sigmaT * dt;
                    cumTau += stepTau;
                    trans *= exp(-stepTau);
                  }
                }
              }
              tc = max(tc, gC.tExit);
            }
          }
        }
      }
      t = max(t, gB.tExit);
      bCell = gB.cell;
    }
  }

  var tSunVol = 1.0;
  if (hasSolid && trans > 0.004 && dot(solid.nrm, sunDir) > 0.0) {
    let pBias = ro + rd * solid.t + solid.nrm * 0.06;
    tSunVol = solidVolShadowSparseHalf(pBias, sunDir);
  }

  textureStore(volHalfOut, vec2i(gid.xy), vec4f(accRad, trans));
  textureStore(volHalfAuxOut, vec2i(gid.xy), vec4f(tLimit, tSunVol, f32(solid.matId), cumTau));
}
`;

// ============================================================================
// Pass A15c: csPrimarySparseCompFull — Full-Res Analytic Solids + Depth-Aware Bilateral Upsample
//   Zero 3D volume fetches, zero hash lookups, zero brick DDA at full resolution!
//   Reuses 2x2 half-res terrain depth bracket on smooth terrain quads to skip empty-air terrain stepping.
// ============================================================================
export const SHADER_PRIMARY_SPARSE_COMP_FULL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volHalfTex: texture_2d<f32>;
@group(0) @binding(2) var volHalfAuxTex: texture_2d<f32>;
@group(0) @binding(3) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var auxOut: texture_storage_2d<rgba16float, write>;

fn intersectTerrainBracket(ro: vec3f, rd: vec3f, tStartIn: f32, tMax: f32) -> f32 {
  if (ro.y > 10.0 && rd.y >= 0.0) { return -1.0; }
  var t = max(0.08, tStartIn);
  if (ro.y > 8.0 && rd.y < -1e-4) {
    t = max(t, (8.0 - ro.y) / rd.y);
  }
  // Safety check: if bracket started underground, fall back to standard start
  if (t > 0.08) {
    let p0 = ro + rd * t;
    if (p0.y <= terrainHeight(p0.xz) + 0.02) {
      t = 0.08;
      if (ro.y > 8.0 && rd.y < -1e-4) { t = max(t, (8.0 - ro.y) / rd.y); }
    }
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

  // Fetch the 2x2 half-res volumetric & depth taps first so smooth terrain quads skip empty-air stepping!
  let hDims = vec2i(textureDimensions(volHalfTex));
  let hc = uv * vec2f(hDims) - vec2f(0.5);
  let h0 = vec2i(floor(hc));
  let frac = clamp(hc - vec2f(h0), vec2f(0.0), vec2f(1.0));
  let maxH = hDims - vec2i(1);

  let p00 = clamp(h0 + vec2i(0, 0), vec2i(0), maxH);
  let p10 = clamp(h0 + vec2i(1, 0), vec2i(0), maxH);
  let p01 = clamp(h0 + vec2i(0, 1), vec2i(0), maxH);
  let p11 = clamp(h0 + vec2i(1, 1), vec2i(0), maxH);

  let v00 = textureLoad(volHalfTex, p00, 0); let a00 = textureLoad(volHalfAuxTex, p00, 0);
  let v10 = textureLoad(volHalfTex, p10, 0); let a10 = textureLoad(volHalfAuxTex, p10, 0);
  let v01 = textureLoad(volHalfTex, p01, 0); let a01 = textureLoad(volHalfAuxTex, p01, 0);
  let v11 = textureLoad(volHalfTex, p11, 0); let a11 = textureLoad(volHalfAuxTex, p11, 0);

  let allSky = (a00.z < 0.5 && a10.z < 0.5 && a01.z < 0.5 && a11.z < 0.5);
  let allTerrain = (abs(a00.z - 1.0) < 0.25 && abs(a10.z - 1.0) < 0.25 && abs(a01.z - 1.0) < 0.25 && abs(a11.z - 1.0) < 0.25);
  let minTH = min(min(a00.x, a10.x), min(a01.x, a11.x));
  let maxTH = max(max(a00.x, a10.x), max(a01.x, a11.x));

  var solid = SolidHit(-1.0, vec3f(0.0, 1.0, 0.0), 0u);
  if (allSky && rd.y > 0.04) {
    // Pure sky quad well above horizon: exact obstacle test only (fast 12-AABB check)
    solid = intersectObstacles(ro, rd, 180.0);
  } else {
    let obs = intersectObstacles(ro, rd, 180.0);
    let tLim = select(180.0, obs.t, (obs.matId != 0u));
    let tTerrStart = select(0.08, max(0.08, minTH - 1.8), (allTerrain && (maxTH - minTH) < 2.5));
    let tTerr = intersectTerrainBracket(ro, rd, tTerrStart, tLim);
    if (tTerr > 0.0 && tTerr < tLim) {
      let pT = ro + rd * tTerr;
      solid = SolidHit(tTerr, terrainNormal(pT.xz), 1u);
    } else {
      solid = obs;
    }
  }
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  // Depth-aware 2x2 bilateral upsample from the already-loaded half-res taps
  var vols = array<vec4f, 4>(v00, v10, v01, v11);
  var auxs = array<vec4f, 4>(a00, a10, a01, a11);
  var wBils = array<f32, 4>(
    (1.0 - frac.x) * (1.0 - frac.y),
    frac.x * (1.0 - frac.y),
    (1.0 - frac.x) * frac.y,
    frac.x * frac.y
  );

  var volSum = vec4f(0.0);
  var auxSum = vec4f(0.0);
  var wSum = 0.0;
  var bestDz = 1e9;
  var bestVol = vec4f(0.0, 0.0, 0.0, 1.0);
  var bestAux = vec4f(180.0, 1.0, 0.0, 0.0);

  for (var k = 0; k < 4; k++) {
    let vH = vols[k];
    let aH = auxs[k];
    let dz = abs(tLimit - aH.x);
    if (dz < bestDz) {
      bestDz = dz;
      bestVol = vH;
      bestAux = aH;
    }
    let sigmaZ = max(0.30, min(tLimit, aH.x) * 0.06);
    let dNorm = dz / sigmaZ;
    var wZ = exp(-0.5 * dNorm * dNorm);
    let sameKind = (hasSolid == (aH.z > 0.5));
    if (!sameKind) { wZ *= 0.02; }
    let w = wBils[k] * wZ;
    volSum += vH * w;
    auxSum += aH * w;
    wSum += w;
  }

  let vol = select(bestVol, volSum / wSum, wSum > 1e-4);
  let auxU = select(bestAux, auxSum / wSum, wSum > 1e-4);
  let accRad = vol.rgb;
  let trans = clamp(vol.a, 0.0, 1.0);

  var bgCol = skyRadiance(rd, sunDir);
  if (hasSolid && trans > 0.004) {
    let pHit = ro + rd * solid.t;
    let alb = solidAlbedo(pHit, solid.nrm, solid.matId);
    let ndl = max(0.0, dot(solid.nrm, sunDir));
    var tSunSolid = 0.0;
    if (ndl > 0.0) {
      let pBias = pHit + solid.nrm * 0.06;
      tSunSolid = solidSunVis(pBias, sunDir) * clamp(auxU.y, 0.0, 1.0);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    let fireSolid = solidFireBounce(pHit, solid.nrm, alb, params.v0.w);
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(auxU.w, 0.0, f32(solid.matId), trans));
}
`;

// ============================================================================
// METHOD B (6x64^3 Snapped Moving Boxes + Fable's Continuous Unsnapped edgeFade)
// & METHOD C (2x64^3 Nested Camera Clipmap: Inner 10.24m @ 16cm + Outer 64x24x64m @ 1m)
// ============================================================================
export const SHADER_BOX_BOUNDS_CLEAR = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> boundsAccum: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= 80u) { return; }
  // 6 emitters x 12 u32 = 72 u32 + 8 global stats = 80 u32
  if (i < 72u) {
    let slot = i % 12u;
    boundsAccum[i] = select(0u, 0xFFFFFFFFu, (slot >= 4u && slot <= 6u));
  } else {
    boundsAccum[i] = 0u;
  }
}
`;

export const SHADER_BOX_BOUNDS_REDUCE = /* wgsl */`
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

  let eid = min(5u, u32(p.p3.x + 0.5));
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

export const SHADER_BOX_BOUNDS_FINALIZE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> boundsAccum: array<u32>;
@group(0) @binding(2) var<storage, read_write> boxesOut: array<BoxInfo>;

@compute @workgroup_size(6, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let isClipmap = (params.u1.w & 2u) != 0u;
  let eid = gid.x;

  if (isClipmap) {
    if (eid >= 2u) { return; }
    var info: BoxInfo;
    if (eid == 0u) {
      // Inner camera-forward fine clipmap: 10.24m cube @ 16cm voxels, snapped to 0.32m
      let focus = params.v0.xyz + params.v1.xyz * CLIP_FOCUS_DIST;
      let snapStep = 0.32;
      let rawMin = focus - vec3f(CLIP_INNER_SPAN * 0.5);
      var bMin = floor(rawMin / snapStep + 0.5) * snapStep;
      bMin.y = max(0.0, bMin.y);
      let bMax = bMin + vec3f(CLIP_INNER_SPAN);
      info.bMin = vec4f(bMin, CLIP_INNER_CELL);
      info.bMax = vec4f(bMax, f32(NUM_PARTICLES));
      info.cellSz = vec4f(vec3f(CLIP_INNER_CELL), 0.0);
      info.invSpan = vec4f(vec3f(1.0 / CLIP_INNER_SPAN), 0.0);
      info.contMin = vec4f(rawMin, 0.0);
    } else {
      // Outer coarse clipmap covering the entire 64x24x64m valley (1.0 x 0.375 x 1.0 m voxels)
      let span = WORLD_MAX - WORLD_MIN;
      let cSz = span / 64.0;
      info.bMin = vec4f(WORLD_MIN, (cSz.x + cSz.y + cSz.z) * (1.0 / 3.0));
      info.bMax = vec4f(WORLD_MAX, f32(NUM_PARTICLES));
      info.cellSz = vec4f(cSz, 0.0);
      info.invSpan = vec4f(1.0 / span, 0.0);
      info.contMin = vec4f(WORLD_MIN, 0.0);
    }
    boxesOut[eid] = info;
    return;
  }

  if (eid >= 6u) { return; }
  let base = eid * 12u;
  let cnt = max(1u, boundsAccum[base + 3u]);
  let invCnt = 1.0 / (f32(cnt) * 256.0);
  let centroid = vec3f(f32(boundsAccum[base + 0u]), f32(boundsAccum[base + 1u]), f32(boundsAccum[base + 2u])) * invCnt - vec3f(64.0);

  let snapStep = 0.32; // 2 * LOC_CELL_SZ locks BOTH 64^3 density & 32^3 lighting!
  var contMin = centroid - vec3f(LOC_SPAN * 0.5);
  contMin.y = max(0.0, contMin.y);
  var bMin = floor(contMin / snapStep + 0.5) * snapStep;
  bMin.y = max(0.0, bMin.y);
  let bMax = bMin + vec3f(LOC_SPAN);

  var info: BoxInfo;
  info.bMin = vec4f(bMin, LOC_CELL_SZ);
  info.bMax = vec4f(bMax, f32(cnt));
  info.cellSz = vec4f(vec3f(LOC_CELL_SZ), 0.0);
  info.invSpan = vec4f(vec3f(1.0 / LOC_SPAN), 0.0);
  info.contMin = vec4f(contMin, 0.0); // Continuous unsnapped origin for Fable's edgeFade!
  boxesOut[eid] = info;
}
`;

export const SHADER_CLEAR_BOX_SPLAT = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> splatBuf: array<vec4u>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= 262144u) { return; } // 64^3
  splatBuf[i] = vec4u(0u);
}
`;

export const SHADER_BOX_SPLAT = /* wgsl */`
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

  let isClipmap = (params.u1.w & 2u) != 0u;
  let targetBox = params.u2.w;
  let eid = min(5u, u32(p.p3.x + 0.5));
  if (!isClipmap && eid != targetBox) { return; }

  let b = boxes[targetBox];
  let bMin = b.bMin.xyz;
  let bMax = b.bMax.xyz;
  let cellSz = b.cellSz.xyz;
  let pos = p.p0.xyz;

  if (!isClipmap) {
    // Count particles inside Fable's continuous unsnapped box [contMin, contMin + LOC_SPAN]
    if (all(pos >= bMin) && all(pos <= bMax)) {
      atomicAdd(&boundsAccum[targetBox * 12u + 10u], 1u);
    }
  } else if (targetBox == 1u) {
    if (all(pos >= bMin) && all(pos <= bMax)) {
      atomicAdd(&boundsAccum[74u], 1u);
    }
  }

  let rPhys = p.p0.w;
  let maxCell = max(cellSz.x, max(cellSz.y, cellSz.z));
  let rEff = max(rPhys, maxCell * 1.25);
  let massScale = pow(rPhys / rEff, 3.0);

  if (any(pos + vec3f(rEff) < bMin) || any(pos - vec3f(rEff) > bMax)) { return; }

  let invCell = 1.0 / cellSz;
  let minIdx = max(vec3i(0), vec3i(floor((pos - vec3f(rEff) - bMin) * invCell)));
  let maxIdx = min(vec3i(63), vec3i(floor((pos + vec3f(rEff) - bMin) * invCell)));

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
        let vIdx = (u32(x) + u32(y) * 64u + u32(z) * 4096u) * 4u;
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

export const SHADER_CLEAR_ATLAS_MASKS = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> brickMask: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> dilatedMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 3072u) { // up to 6 boxes * 512 bricks
    brickMask[i] = vec2u(0u, 0u);
    dilatedMask[i] = vec2u(0u, 0u);
  }
}
`;

export const SHADER_RESOLVE_ATLAS_VOL = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> splatBuf: array<u32>;
@group(0) @binding(2) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(3) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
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
  let isClipmap = (params.u1.w & 2u) != 0u;
  if (gid.x < 64u && gid.y < 64u && gid.z < 64u) {
    let vIdx = (gid.x + gid.y * 64u + gid.z * 4096u) * 4u;
    let rawD = f32(splatBuf[vIdx + 0u]) * (1.0 / FP_DENS_SCALE);
    let rawS = f32(splatBuf[vIdx + 1u]) * (1.0 / FP_DENS_SCALE);
    let rawE = f32(splatBuf[vIdx + 2u]) * (1.0 / FP_EMIT_SCALE);
    let rawT = f32(splatBuf[vIdx + 3u]) * (1.0 / FP_EMIT_SCALE);

    var edgeFade = 1.0;
    if (!isClipmap) {
      // FABLE'S AUDIT-84 FIX: Continuous unsnapped edgeFade anchored to continuous centroid box!
      // Eliminates the 0.32m snap jump of edgeFade when bMin snaps!
      let b = boxes[boxIdx];
      let pWorld = b.bMin.xyz + (vec3f(gid) + vec3f(0.5)) * b.cellSz.xyz;
      let fadeInset = 0.24; // >= 0.5*snapStep + 0.5*cellSz => guarantees zero density at snapped wall!
      let fadeWidth = 0.48;
      let cMin = b.contMin.xyz + vec3f(fadeInset);
      let cMax = b.contMin.xyz + vec3f(LOC_SPAN - fadeInset);
      let dMin = pWorld - cMin;
      let dMax = cMax - pWorld;
      let dYMin = select(dMin.y, fadeWidth, (b.bMin.y <= 0.01));
      let dEdge = min(min(dMin.x, dMax.x), min(min(dYMin, dMax.y), min(dMin.z, dMax.z)));
      edgeFade = smoothstep(0.0, fadeWidth, dEdge);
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
      let cell = gid >> vec3u(1u);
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
    if (act > 0u) {
      atomicAdd(&boundsAccum[select(72u, 73u, isClipmap)], act);
    }
    let lo = atomicLoad(&wgLo);
    let hi = atomicLoad(&wgHi);
    if ((lo | hi) != 0u) {
      let b = wgid >> vec3u(1u);
      let bIdx = boxIdx * 512u + b.x + b.y * 8u + b.z * 64u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }
    }
  }
}
`;

export const SHADER_DILATE_ATLAS_MASK = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> dilatedMask: array<vec2u>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let numBoxes = params.u2.x;
  let gIdx = gid.x;
  if (gIdx >= numBoxes * 512u) { return; }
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

export const SHADER_SUN_TRANS_ATLAS = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read> boxes: array<BoxInfo>;
@group(0) @binding(5) var sunTransOut: texture_storage_3d<rgba16float, write>;

fn marchSunBoxTau(boxIdx: u32, numBoxesF: f32, pStart: vec3f, sunDir: vec3f, invRd: vec3f) -> f32 {
  let b = boxes[boxIdx];
  let hit = intersectBox(pStart, sunDir, b.bMin.xyz, b.bMax.xyz);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 0.0; }

  let mipCellSz = b.cellSz.xyz * 2.0;
  var t = tStart;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pStart + sunDir * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));

  for (var iter = 0; iter < 96; iter++) {
    if (t >= tEnd || tau > 10.0 || outside32(cell)) { break; }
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
        let uvw = localToAtlasUVW(boxIdx, worldToBoxUVW(ps, b), 64.0, numBoxesF);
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
  let numBoxes = params.u2.x;
  let isClipmap = (params.u1.w & 2u) != 0u;
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= numBoxes * 32u) { return; }

  let boxIdx = gid.z >> 5u;
  let lz = gid.z & 31u;
  let b = boxes[boxIdx];
  let mipCellSz = b.cellSz.xyz * 2.0;
  let p = b.bMin.xyz + (vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5)) * mipCellSz;
  let sunDir = params.v4.xyz;
  let invRd = safeInvDir(sunDir);
  let numBoxesF = f32(numBoxes);

  var tauTot = 0.0;
  if (isClipmap) {
    // Clipmap: inner samples inner+outer without double counting (outer covers whole valley, inner is finer locally)
    tauTot = marchSunBoxTau(boxIdx, numBoxesF, p, sunDir, invRd);
  } else {
    for (var e = 0u; e < numBoxes; e++) {
      tauTot += marchSunBoxTau(e, numBoxesF, p, sunDir, invRd);
    }
  }
  let tSmoke = exp(-min(tauTot, 10.0));

  var vis = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 0.5 - vec3f(0.25);
    vis += solidSunVis(p + o * mipCellSz, sunDir);
  }
  let tSun = tSmoke * (vis * 0.125);
  textureStore(sunTransOut, vec3i(gid), vec4f(tSun, sqrt(tSun), tSmoke, 1.0));
}
`;

export const SHADER_DIRECT_MIP0_ATLAS = /* wgsl */`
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
  let numBoxes = params.u2.x;
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= numBoxes * 32u) { return; }

  let coord = vec3i(gid);
  let boxIdx = gid.z >> 5u;
  let lz = gid.z & 31u;
  if (!locBrickBitTest(boxIdx, vec3i(i32(gid.x), i32(gid.y), i32(lz)), &brickMask)) {
    textureStore(faceOut0, coord, vec4f(0.0));
    textureStore(faceOut1, coord, vec4f(0.0));
    textureStore(faceOut2, coord, vec4f(0.0));
    return;
  }

  let numBoxesF = f32(numBoxes);
  let locUvw = (vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5)) * (1.0 / 32.0);
  let vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(boxIdx, locUvw, 64.0, numBoxesF), 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(boxIdx, locUvw, 32.0, numBoxesF), 0.0).r;
  let mipCellSz = boxes[boxIdx].cellSz.xyz * 2.0;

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

export const SHADER_MIP_BUILD_ATLAS = /* wgsl */`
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

  if (faceId == 0u) { return 0.25 * (blendOver(c100, c000) + blendOver(c110, c010) + blendOver(c101, c001) + blendOver(c111, c011)); }
  if (faceId == 1u) { return 0.25 * (blendOver(c000, c100) + blendOver(c010, c110) + blendOver(c001, c101) + blendOver(c011, c111)); }
  if (faceId == 2u) { return 0.25 * (blendOver(c010, c000) + blendOver(c110, c100) + blendOver(c011, c001) + blendOver(c111, c101)); }
  if (faceId == 3u) { return 0.25 * (blendOver(c000, c010) + blendOver(c100, c110) + blendOver(c001, c011) + blendOver(c101, c111)); }
  if (faceId == 4u) { return 0.25 * (blendOver(c001, c000) + blendOver(c101, c100) + blendOver(c011, c010) + blendOver(c111, c110)); }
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

export const SHADER_MULTI_BOUNCE_ATLAS = /* wgsl */`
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
  let cx = select(textureSampleLevel(radInNX, linSamp, uvw, mip), textureSampleLevel(radInPX, linSamp, uvw, mip), (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(radInNY, linSamp, uvw, mip), textureSampleLevel(radInPY, linSamp, uvw, mip), (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(radInNZ, linSamp, uvw, mip), textureSampleLevel(radInPZ, linSamp, uvw, mip), (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn traceDiagCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, mipCellSz: vec3f, boxIdx: u32, numBoxesF: f32, sunDir: vec3f, sunCol: vec3f) -> vec3f {
  var tCenters = array<f32, 5>(1.30, 2.85, 5.50, 10.0, 17.8);
  var dts      = array<f32, 5>(1.25, 1.90, 3.30, 5.80, 10.0);
  var mips     = array<f32, 5>(0.15, 0.75, 1.45, 2.20, 3.0);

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
    if (any(cPos <= vec3f(0.0)) || any(cPos >= vec3f(32.0))) { break; }
    let mip = mips[s];
    let mipSlices = 32.0 / exp2(mip);
    let uvw = localToAtlasUVW(boxIdx, cPos * (1.0 / 32.0), mipSlices, numBoxesF);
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
  if (trans > 0.015) { accRad += trans * envBounceCol(coneDir, sunDir, sunCol); }
  return accRad;
}

fn traceAxisCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32, boxIdx: u32, numBoxesF: f32, sunDir: vec3f, sunCol: vec3f) -> vec3f {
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
    if (any(cPos <= vec3f(0.0)) || any(cPos >= vec3f(32.0))) { break; }
    let mip = mips[s];
    let mipSlices = 32.0 / exp2(mip);
    let uvw = localToAtlasUVW(boxIdx, cPos * (1.0 / 32.0), mipSlices, numBoxesF);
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
  if (trans > 0.01) { accRad += trans * envBounceCol(coneDir, sunDir, sunCol); }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let numBoxes = params.u2.x;
  let isFinalMs = (params.u1.w & 1u) != 0u;
  if (gid.x >= 32u || gid.y >= 32u || gid.z >= numBoxes * 32u) { return; }

  let coord = vec3i(gid);
  let boxIdx = gid.z >> 5u;
  let lz = gid.z & 31u;
  if (!locBrickBitTest(boxIdx, vec3i(i32(gid.x), i32(gid.y), i32(lz)), &activeMask)) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let numBoxesF = f32(numBoxes);
  let cellOrigin = vec3f(f32(gid.x), f32(gid.y), f32(lz)) + vec3f(0.5);
  let locUvw = cellOrigin * (1.0 / 32.0);
  let uvwOrigin = localToAtlasUVW(boxIdx, locUvw, 32.0, numBoxesF);
  let uvwVol = localToAtlasUVW(boxIdx, locUvw, 64.0, numBoxesF);
  let mipCellSz = boxes[boxIdx].cellSz.xyz * 2.0;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;

  let inFromPX = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u, boxIdx, numBoxesF, sunDir, sunCol);
  let inFromNX = traceAxisCone(cellOrigin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u, boxIdx, numBoxesF, sunDir, sunCol);
  let inFromPY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u, boxIdx, numBoxesF, sunDir, sunCol);
  let inFromNY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u, boxIdx, numBoxesF, sunDir, sunCol);
  let inFromPZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u, boxIdx, numBoxesF, sunDir, sunCol);
  let inFromNZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u, boxIdx, numBoxesF, sunDir, sunCol);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  let d = 0.57735027;
  let dPPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d,  d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dPPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d, -d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dPNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d,  d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dPNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d, -d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dNPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d,  d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dNPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d, -d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dNNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d,  d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);
  let dNNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d, -d), mipCellSz, boxIdx, numBoxesF, sunDir, sunCol);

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
  let directBase = sigmaS * sunCol * tSun;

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
// Pass R1b: csPrimaryMoving6 — Tear-Free stepOutOf Raymarch Across 6 Overlapping Moving Boxes
// ============================================================================
export const SHADER_PRIMARY_MOVING6 = /* wgsl */`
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
  let uvw = localToAtlasUVW(boxIdx, locUvw, 32.0, 6.0);
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(radMsNX, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPX, linSamp, uvw, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(radMsNY, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPY, linSamp, uvw, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(radMsNZ, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPZ, linSamp, uvw, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn solidVolShadowMoving6(pHit: vec3f, sunDir: vec3f) -> f32 {
  let invRd = safeInvDir(sunDir);
  var tau = 0.0;
  for (var e = 0u; e < 6u; e++) {
    let b = boxes[e];
    let hit = intersectBox(pHit, sunDir, b.bMin.xyz, b.bMax.xyz);
    let tStart = max(0.0, hit.x);
    let tEnd = hit.y;
    if (tEnd <= tStart + 1e-4) { continue; }
    let mipCellSz = b.cellSz.xyz * 2.0;
    var t = tStart;
    var cell = clamp(vec3i(floor((pHit + sunDir * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));
    for (var i = 0; i < 64; i++) {
      if (t >= tEnd || tau > 7.0 || outside32(cell)) { break; }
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
          let uvw = localToAtlasUVW(e, worldToBoxUVW(ps, b), 64.0, 6.0);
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
  let invRd = safeInvDir(rd);

  let solid = intersectSceneSolid(ro, rd, 180.0);
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  var bNear = array<f32, 6>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
  var bFar  = array<f32, 6>(-1e9, -1e9, -1e9, -1e9, -1e9, -1e9);
  var pts   = array<f32, 12>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
  var nPts  = 0u;

  for (var e = 0u; e < 6u; e++) {
    let b = boxes[e];
    let h = intersectBox(ro, rd, b.bMin.xyz, b.bMax.xyz);
    let tn = max(0.005, h.x);
    let tf = min(tLimit, h.y);
    if (tf > tn + 1e-4) {
      bNear[e] = tn; bFar[e] = tf;
      pts[nPts] = tn; nPts++;
      pts[nPts] = tf; nPts++;
    }
  }
  for (var i = 1u; i < nPts; i++) {
    let key = pts[i];
    var j = i;
    while (j > 0u && pts[j - 1u] > key) { pts[j] = pts[j - 1u]; j--; }
    pts[j] = key;
  }

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;
  let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
  let propDir = -rd;
  let jitter = ign(gid.x, gid.y);

  if (nPts >= 2u) {
    for (var seg = 0u; seg + 1u < nPts; seg++) {
      if (trans < 0.004) { break; }
      let segStart = pts[seg];
      let segEnd = pts[seg + 1u];
      if (segEnd <= segStart + 1e-4) { continue; }
      let tMid = 0.5 * (segStart + segEnd);

      var actIds = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
      var actCnt = 0u;
      for (var e = 0u; e < 6u; e++) {
        if (tMid >= bNear[e] && tMid <= bFar[e]) { actIds[actCnt] = e; actCnt++; }
      }
      if (actCnt == 0u) { continue; }

      if (actCnt == 1u) {
        let e = actIds[0];
        let b = boxes[e];
        let mipCellSz = b.cellSz.xyz * 2.0;
        var t = segStart;
        var cell = clamp(vec3i(floor((ro + rd * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));
        for (var iter = 0; iter < 112; iter++) {
          if (t >= segEnd || trans < 0.004 || outside32(cell)) { break; }
          let br = vec3u(cell) >> vec3u(2u);
          if (!locBrickNonEmpty(e, br.x, br.y, br.z, &brickMask)) {
            let g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, b.bMin.xyz, mipCellSz);
            t = max(t, g.tExit); cell = g.cell; continue;
          }
          let g = stepOutOf(cell, 1, ro, rd, invRd, b.bMin.xyz, mipCellSz);
          let occ = locBrickBitTest(e, cell, &brickMask);
          cell = g.cell;
          if (!occ) { t = max(t, g.tExit); continue; }
          let segLen = max(0.0, min(segEnd, g.tExit) - t);
          if (segLen > 1e-5) {
            let nSub = clamp(i32(ceil(segLen / 0.09)), 1, 12);
            let dt = segLen / f32(nSub);
            for (var s = 0; s < nSub; s++) {
              if (trans < 0.004) { break; }
              let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
              let ps = ro + rd * ts;
              let locUvw = worldToBoxUVW(ps, b);
              let vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(e, locUvw, 64.0, 6.0), 0.0);
              let sigmaT = vf.r;
              let emitPow = vf.a;
              if (sigmaT > 1e-4 || emitPow > 1e-4) {
                let sigmaS = sigmaT * vf.g;
                let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(e, locUvw, 32.0, 6.0), 0.0).g;
                let tSun = tSunSqrt * tSunSqrt;
                let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));
                let msRad = sampleDirMsLocal(e, locUvw, propDir);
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
      } else {
        // Overlapping moving boxes: simultaneous stepOutOf + additive optical properties (each box uses its OWN local MS pyramid!)
        var cells = array<vec3i, 6>(vec3i(0), vec3i(0), vec3i(0), vec3i(0), vec3i(0), vec3i(0));
        for (var k = 0u; k < actCnt; k++) {
          let e = actIds[k];
          let b = boxes[e];
          cells[k] = clamp(vec3i(floor((ro + rd * segStart - b.bMin.xyz) / (b.cellSz.xyz * 2.0))), vec3i(0), vec3i(31));
        }
        var t = segStart;
        for (var iter = 0; iter < 192; iter++) {
          if (t >= segEnd || trans < 0.004) { break; }
          var tNext = segEnd;
          var anyOcc = false;
          var exits = array<f32, 6>(1e9, 1e9, 1e9, 1e9, 1e9, 1e9);
          var nextCells = array<vec3i, 6>(vec3i(0), vec3i(0), vec3i(0), vec3i(0), vec3i(0), vec3i(0));
          for (var k = 0u; k < actCnt; k++) {
            let e = actIds[k];
            let c = cells[k];
            if (outside32(c)) { continue; }
            let b = boxes[e];
            let mipSz = b.cellSz.xyz * 2.0;
            let br = vec3u(c) >> vec3u(2u);
            var g: GridStep;
            if (!locBrickNonEmpty(e, br.x, br.y, br.z, &brickMask)) {
              g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, b.bMin.xyz, mipSz);
            } else {
              g = stepOutOf(c, 1, ro, rd, invRd, b.bMin.xyz, mipSz);
              if (locBrickBitTest(e, c, &brickMask)) { anyOcc = true; }
            }
            exits[k] = g.tExit; nextCells[k] = g.cell; tNext = min(tNext, g.tExit);
          }
          if (anyOcc && tNext > t + 1e-5) {
            let segLen = tNext - t;
            let nSub = clamp(i32(ceil(segLen / 0.09)), 1, 12);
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
                let vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(e, locUvw, 64.0, 6.0), 0.0);
                if (vf.r > 1e-4 || vf.a > 1e-4) {
                  let sigmaS = vf.r * vf.g;
                  let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(e, locUvw, 32.0, 6.0), 0.0).g;
                  let tSun = tSunSqrt * tSunSqrt;
                  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
                  let msRad = sampleDirMsLocal(e, locUvw, propDir);
                  sigmaTot += vf.r;
                  emitTot += emitCol;
                  scatTot += sigmaS * (sunCol * tSun * phaseSun + msRad);
                }
              }
              if (sigmaTot > 1e-4 || dot(emitTot, emitTot) > 1e-8) {
                let integ = stepIntegFactor(sigmaTot, dt);
                accRad += trans * (emitTot + scatTot) * integ;
                if (dot(emitTot, emitTot) > 1e-8) { directFireLum += trans * dot(emitTot, vec3f(0.299, 0.587, 0.114)) * integ; }
                let stepTau = sigmaTot * dt;
                cumTau += stepTau;
                trans *= exp(-stepTau);
              }
            }
          }
          t = max(t + 1e-5, tNext);
          for (var k = 0u; k < actCnt; k++) {
            if (exits[k] <= tNext + 1e-5) { cells[k] = nextCells[k]; }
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
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowMoving6(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    let fireSolid = solidFireBounce(pHit, solid.nrm, alb, params.v0.w);
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, f32(solid.matId), trans));
}
`;


// ============================================================================
// Pass R1c: csPrimaryClipmap — Nested Camera Clipmap (Inner 64^3 @ 16cm + Outer 64^3 @ 1m)
// ============================================================================
export const SHADER_PRIMARY_CLIPMAP = /* wgsl */`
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

fn sampleDirMsClip(lvl: u32, locUvw: vec3f, propDir: vec3f) -> vec3f {
  let uvw = localToAtlasUVW(lvl, locUvw, 32.0, 2.0);
  let w = propDir * propDir;
  let cx = select(textureSampleLevel(radMsNX, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPX, linSamp, uvw, 0.0).rgb, (propDir.x >= 0.0));
  let cy = select(textureSampleLevel(radMsNY, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPY, linSamp, uvw, 0.0).rgb, (propDir.y >= 0.0));
  let cz = select(textureSampleLevel(radMsNZ, linSamp, uvw, 0.0).rgb, textureSampleLevel(radMsPZ, linSamp, uvw, 0.0).rgb, (propDir.z >= 0.0));
  return cx * w.x + cy * w.y + cz * w.z;
}

fn solidVolShadowClip(pHit: vec3f, sunDir: vec3f) -> f32 {
  let b = boxes[1];
  let hit = intersectBox(pHit, sunDir, b.bMin.xyz, b.bMax.xyz);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 0.01) { return 1.0; }
  let invRd = safeInvDir(sunDir);
  let mipCellSz = b.cellSz.xyz * 2.0;
  var t = tStart;
  var tau = 0.0;
  var cell = clamp(vec3i(floor((pHit + sunDir * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));
  for (var i = 0; i < 96; i++) {
    if (t >= tEnd || tau > 7.0 || outside32(cell)) { break; }
    let br = vec3u(cell) >> vec3u(2u);
    if (!locBrickNonEmpty(1u, br.x, br.y, br.z, &brickMask)) {
      let g = stepOutOf(vec3i(br) * 4, 4, pHit, sunDir, invRd, b.bMin.xyz, mipCellSz);
      t = max(t, g.tExit); cell = g.cell; continue;
    }
    let g = stepOutOf(cell, 1, pHit, sunDir, invRd, b.bMin.xyz, mipCellSz);
    if (locBrickBitTest(1u, cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      if (segLen > 1e-4) {
        let ps = pHit + sunDir * (t + 0.5 * segLen);
        let uvw = localToAtlasUVW(1u, worldToBoxUVW(ps, b), 64.0, 2.0);
        tau += textureSampleLevel(volFieldTex, linSamp, uvw, 0.0).r * segLen;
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

  let solid = intersectSceneSolid(ro, rd, 180.0);
  let hasSolid = (solid.matId != 0u);
  let tLimit = select(180.0, solid.t, hasSolid);

  let bIn = boxes[0];
  let bOut = boxes[1];
  let hOut = intersectBox(ro, rd, bOut.bMin.xyz, bOut.bMax.xyz);
  let tStart = max(0.005, hOut.x);
  let tEnd = min(tLimit, hOut.y);

  let hIn = intersectBox(ro, rd, bIn.bMin.xyz, bIn.bMax.xyz);
  let hasIn = (min(tEnd, hIn.y) > max(tStart, hIn.x) + 1e-4);
  let tInStart = max(tStart, hIn.x);
  let tInEnd = min(tEnd, hIn.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var cumTau = 0.0;
  var directFireLum = 0.0;
  let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
  let propDir = -rd;
  let jitter = ign(gid.x, gid.y);

  // Split outer span into up to 3 segments: [before inner], [inner (blended at border)], [after inner]
  var segS = array<f32, 3>(tStart, 0.0, 0.0);
  var segE = array<f32, 3>(tEnd,   0.0, 0.0);
  var segIsIn = array<bool, 3>(false, false, false);
  var nSeg = 0u;
  if (tEnd > tStart + 1e-4) {
    if (!hasIn) {
      segS[0] = tStart; segE[0] = tEnd; segIsIn[0] = false; nSeg = 1u;
    } else {
      if (tInStart > tStart + 1e-4) {
        segS[nSeg] = tStart; segE[nSeg] = tInStart; segIsIn[nSeg] = false; nSeg++;
      }
      segS[nSeg] = tInStart; segE[nSeg] = tInEnd; segIsIn[nSeg] = true; nSeg++;
      if (tEnd > tInEnd + 1e-4) {
        segS[nSeg] = tInEnd; segE[nSeg] = tEnd; segIsIn[nSeg] = false; nSeg++;
      }
    }
  }

  for (var sg = 0u; sg < nSeg; sg++) {
    if (trans < 0.004) { break; }
    let sStart = segS[sg];
    let sEnd = segE[sg];
    let useIn = segIsIn[sg];
    var b = bOut;
    if (useIn) { b = bIn; }
    let lvl = select(1u, 0u, useIn);
    let mipCellSz = b.cellSz.xyz * 2.0;
    let dtStride = select(0.28, 0.09, useIn);

    var t = sStart;
    var cell = clamp(vec3i(floor((ro + rd * t - b.bMin.xyz) / mipCellSz)), vec3i(0), vec3i(31));

    for (var iter = 0; iter < 112; iter++) {
      if (t >= sEnd || trans < 0.004 || outside32(cell)) { break; }
      let br = vec3u(cell) >> vec3u(2u);
      if (!locBrickNonEmpty(lvl, br.x, br.y, br.z, &brickMask)) {
        let g = stepOutOf(vec3i(br) * 4, 4, ro, rd, invRd, b.bMin.xyz, mipCellSz);
        t = max(t, g.tExit); cell = g.cell; continue;
      }
      let g = stepOutOf(cell, 1, ro, rd, invRd, b.bMin.xyz, mipCellSz);
      let occ = locBrickBitTest(lvl, cell, &brickMask);
      cell = g.cell;
      if (!occ) { t = max(t, g.tExit); continue; }

      let segLen = max(0.0, min(sEnd, g.tExit) - t);
      if (segLen > 1e-5) {
        let nSub = clamp(i32(ceil(segLen / dtStride)), 1, 12);
        let dt = segLen / f32(nSub);
        for (var s = 0; s < nSub; s++) {
          if (trans < 0.004) { break; }
          let ts = t + (f32(s) + 0.20 + 0.60 * jitter) * dt;
          let ps = ro + rd * ts;
          var vf: vec4f;
          var tSun: f32;
          var msRad: vec3f;
          if (useIn) {
            let inUvw = worldToBoxUVW(ps, bIn);
            let vfIn = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(0u, inUvw, 64.0, 2.0), 0.0);
            let tsIn = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(0u, inUvw, 32.0, 2.0), 0.0).g;
            let msIn = sampleDirMsClip(0u, inUvw, propDir);
            // Smooth 0.64m blend zone into outer clipmap near inner boundary
            let dWall = min(min(ps - bIn.bMin.xyz, bIn.bMax.xyz - ps), vec3f(0.64));
            let dMinW = min(dWall.x, min(select(dWall.y, 0.64, (bIn.bMin.y <= 0.01)), dWall.z));
            let wIn = smoothstep(0.0, 0.64, dMinW);
            if (wIn >= 0.999) {
              vf = vfIn; tSun = tsIn * tsIn; msRad = msIn;
            } else {
              let outUvw = worldToBoxUVW(ps, bOut);
              let vfOut = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(1u, outUvw, 64.0, 2.0), 0.0);
              let tsOut = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(1u, outUvw, 32.0, 2.0), 0.0).g;
              let msOut = sampleDirMsClip(1u, outUvw, propDir);
              vf = mix(vfOut, vfIn, wIn);
              let tsMix = mix(tsOut, tsIn, wIn);
              tSun = tsMix * tsMix;
              msRad = mix(msOut, msIn, wIn);
            }
          } else {
            let outUvw = worldToBoxUVW(ps, bOut);
            vf = textureSampleLevel(volFieldTex, linSamp, localToAtlasUVW(1u, outUvw, 64.0, 2.0), 0.0);
            let tsOut = textureSampleLevel(sunTransTex, linSamp, localToAtlasUVW(1u, outUvw, 32.0, 2.0), 0.0).g;
            tSun = tsOut * tsOut;
            msRad = sampleDirMsClip(1u, outUvw, propDir);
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
      tSunSolid = solidSunVis(pBias, sunDir) * solidVolShadowClip(pBias, sunDir);
    }
    let directSolid = (alb * (1.0 / PI)) * sunCol * ndl * tSunSolid;
    let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
    let fireSolid = solidFireBounce(pHit, solid.nrm, alb, params.v0.w);
    let fogF = 1.0 - exp(-solid.t * 0.0032);
    let hazeCol = skyRadiance(normalize(vec3f(rd.x, max(0.05, rd.y + 0.06), rd.z)), sunDir) * 0.78;
    bgCol = mix(directSolid + skyAmb + fireSolid, hazeCol, fogF);
  }

  textureStore(hdrOut, vec2i(gid.xy), vec4f(accRad + trans * bgCol, 1.0));
  textureStore(auxOut, vec2i(gid.xy), vec4f(cumTau, directFireLum, f32(solid.matId), trans));
}
`;


// ============================================================================
// NEUTRAL 0.08m PHASE-SHIFTED SPARSE GT VOLUME + 12-BOUNCE HG DELTA-TRACKING PT
//   Covers 100.0% of all 32,768 particles across the ENTIRE 64x24x64m valley at uniform 0.08m!
//   Irrationally shifted origin (+0.037, +0.023, +0.041) -> zero grid phase bias vs any real-time method!
//   Per-brick tight local majorant + 2.56m coarse bitmask -> blazingly fast unbiased Woodcock PT!
// ============================================================================
export const SHADER_GT_CLEAR = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read_write> gtLut: array<u32>;
@group(0) @binding(1) var<storage, read_write> gtCoarse: array<u32>;
@group(0) @binding(2) var<storage, read_write> gtCounters: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 786432u) { gtLut[i] = INVALID_SLOT; }
  if (i < 384u) { gtCoarse[i] = 0u; }
  if (i < 16u) { gtCounters[i] = 0u; }
}
`;

export const SHADER_GT_ALLOC = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> gtLutAtomic: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> gtCoarseAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> gtCountersAtomic: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }
  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }
  atomicAdd(&gtCountersAtomic[2u], 1u);

  let pos = p.p0.xyz;
  let rEff = max(p.p0.w, GT_CELL_SZ * 1.25);
  let minB = max(vec3i(0), vec3i(floor((pos - vec3f(rEff) - GT_ORIGIN) / GT_BRICK_SPAN)));
  let maxB = min(vec3i(GT_LUT_W - 1, GT_LUT_H - 1, GT_LUT_D - 1), vec3i(floor((pos + vec3f(rEff) - GT_ORIGIN) / GT_BRICK_SPAN)));

  for (var bz = minB.z; bz <= maxB.z; bz++) {
    for (var by = minB.y; by <= maxB.y; by++) {
      for (var bx = minB.x; bx <= maxB.x; bx++) {
        let lutIdx = u32(bx + by * GT_LUT_W + bz * (GT_LUT_W * GT_LUT_H));
        if (atomicLoad(&gtLutAtomic[lutIdx]) == INVALID_SLOT) {
          let res = atomicCompareExchangeWeak(&gtLutAtomic[lutIdx], INVALID_SLOT, 0xFFFFFFFEu);
          if (res.exchanged) {
            let slot = atomicAdd(&gtCountersAtomic[0u], 1u);
            if (slot < MAX_GT_BRICKS) {
              atomicStore(&gtLutAtomic[lutIdx], slot);
              let cx = u32(bx) >> 2u;
              let cy = u32(by) >> 2u;
              let cz = u32(bz) >> 2u;
              let cBit = cx + cy * 32u + cz * 384u;
              atomicOr(&gtCoarseAtomic[cBit >> 5u], 1u << (cBit & 31u));
            } else {
              atomicAdd(&gtCountersAtomic[1u], 1u);
              atomicStore(&gtLutAtomic[lutIdx], INVALID_SLOT);
            }
          }
        }
      }
    }
  }
}
`;

export const SHADER_GT_FINALIZE_ALLOC = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> gtCounters: array<u32>;
@group(0) @binding(1) var<storage, read_write> gtIndirect: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let nGt = min(gtCounters[0], MAX_GT_BRICKS);
  // [0..2]: clear gt splat (512 voxels / 64 threads = 8 wg per brick)
  gtIndirect[0] = nGt * 8u;
  gtIndirect[1] = 1u;
  gtIndirect[2] = 1u;
  // [3..5]: resolve gt bricks (1 wg of 4x4x4 per brick)
  gtIndirect[3] = nGt;
  gtIndirect[4] = 1u;
  gtIndirect[5] = 1u;
}
`;

export const SHADER_GT_SPLAT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> gtLut: array<u32>;
@group(0) @binding(2) var<storage, read_write> gtSplat: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> gtCountersAtomic: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= NUM_PARTICLES) { return; }
  let p = particles[idx];
  if (p.p3.w < 0.5) { return; }

  let pos = p.p0.xyz;
  let rPhys = p.p0.w;
  let rEff = max(rPhys, GT_CELL_SZ * 1.25);
  let massScale = pow(rPhys / rEff, 3.0);

  let cb = vec3i(floor((pos - GT_ORIGIN) / GT_BRICK_SPAN));
  if (all(cb >= vec3i(0)) && all(cb < vec3i(GT_LUT_W, GT_LUT_H, GT_LUT_D))) {
    let cs = gtLut[u32(cb.x + cb.y * GT_LUT_W + cb.z * (GT_LUT_W * GT_LUT_H))];
    if (cs < MAX_GT_BRICKS) { atomicAdd(&gtCountersAtomic[3u], 1u); }
  }

  let minVox = max(vec3i(0), vec3i(floor((pos - vec3f(rEff) - GT_ORIGIN) / GT_CELL_SZ)));
  let maxVox = min(vec3i(GT_LUT_W * 8 - 1, GT_LUT_H * 8 - 1, GT_LUT_D * 8 - 1), vec3i(floor((pos + vec3f(rEff) - GT_ORIGIN) / GT_CELL_SZ)));
  let bMin = minVox >> vec3u(3u);
  let bMax = maxVox >> vec3u(3u);

  let densBase = p.p1.w * massScale;
  let alb = p.p2.w;
  let temp = p.p2.z;
  let emitBase = p.p3.z * massScale;
  let hasEmit = (emitBase > 1e-4);
  let invR2 = 1.0 / (rEff * rEff);

  for (var bz = bMin.z; bz <= bMax.z; bz++) {
    for (var by = bMin.y; by <= bMax.y; by++) {
      for (var bx = bMin.x; bx <= bMax.x; bx++) {
        let slot = gtLut[u32(bx + by * GT_LUT_W + bz * (GT_LUT_W * GT_LUT_H))];
        if (slot >= MAX_GT_BRICKS) { continue; }
        let bBaseVox = vec3i(bx * 8, by * 8, bz * 8);
        let lo = max(minVox, bBaseVox);
        let hi = min(maxVox, bBaseVox + vec3i(7));
        let slotBase = slot * 512u;

        for (var vz = lo.z; vz <= hi.z; vz++) {
          let dz = GT_ORIGIN.z + (f32(vz) + 0.5) * GT_CELL_SZ - pos.z;
          let dz2 = dz * dz;
          let lz = u32(vz - bBaseVox.z) << 6u;
          for (var vy = lo.y; vy <= hi.y; vy++) {
            let dy = GT_ORIGIN.y + (f32(vy) + 0.5) * GT_CELL_SZ - pos.y;
            let dyz2 = dy * dy + dz2;
            if (dyz2 >= rEff * rEff) { continue; }
            let lyz = (u32(vy - bBaseVox.y) << 3u) + lz;
            for (var vx = lo.x; vx <= hi.x; vx++) {
              let dx = GT_ORIGIN.x + (f32(vx) + 0.5) * GT_CELL_SZ - pos.x;
              let u2 = (dx * dx + dyz2) * invR2;
              if (u2 >= 1.0) { continue; }
              let w = (1.0 - u2) * (1.0 - u2);
              let dW = densBase * w;
              let vIdx = (slotBase + u32(vx - bBaseVox.x) + lyz) * 4u;
              let dFp = u32(dW * FP_DENS_SCALE + 0.5);
              if (dFp > 0u) {
                atomicAdd(&gtSplat[vIdx + 0u], dFp);
                atomicAdd(&gtSplat[vIdx + 1u], u32(dW * alb * FP_DENS_SCALE + 0.5));
              }
              if (hasEmit) {
                let eW = emitBase * w;
                let eFp = u32(eW * FP_EMIT_SCALE + 0.5);
                if (eFp > 0u) {
                  atomicAdd(&gtSplat[vIdx + 2u], eFp);
                  atomicAdd(&gtSplat[vIdx + 3u], u32(eW * temp * FP_EMIT_SCALE + 0.5));
                }
              }
            }
          }
        }
      }
    }
  }
}
`;

export const SHADER_GT_RESOLVE = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<storage, read> gtSplat: array<u32>;
@group(0) @binding(1) var<storage, read_write> gtDensity: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> gtBrickMaj: array<f32>;

var<workgroup> wgMaxSig: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let slot = wgid.x;
  if (lidx == 0u) { atomicStore(&wgMaxSig, 0u); }
  workgroupBarrier();

  let bv = lid * 2u;
  var localMax = 0.0;
  for (var oz = 0u; oz < 2u; oz++) {
    for (var oy = 0u; oy < 2u; oy++) {
      for (var ox = 0u; ox < 2u; ox++) {
        let v = bv + vec3u(ox, oy, oz);
        let lin = slot * 512u + v.x + (v.y << 3u) + (v.z << 6u);
        let vIdx = lin * 4u;
        let rawD = f32(gtSplat[vIdx + 0u]) * (1.0 / FP_DENS_SCALE);
        let rawS = f32(gtSplat[vIdx + 1u]) * (1.0 / FP_DENS_SCALE);
        let rawE = f32(gtSplat[vIdx + 2u]) * (1.0 / FP_EMIT_SCALE);
        let rawT = f32(gtSplat[vIdx + 3u]) * (1.0 / FP_EMIT_SCALE);

        let sigmaRaw = min(rawD, 4.8);
        let sigmaT = sigmaRaw * smoothstep(0.0008, 0.006, sigmaRaw);
        let albedo = select(0.85, clamp(rawS / max(rawD, 1e-6), 0.15, 0.98), (rawD > 1e-5));
        let emitRaw = min(rawE * 2.1, 22.0);
        let fireEmit = emitRaw * smoothstep(0.001, 0.010, emitRaw);
        let fireTemp = select(0.0, clamp(rawT / max(rawE, 1e-6), 0.05, 1.0), (rawE > 1e-5));

        gtDensity[lin] = packHalf4(vec4f(sigmaT, albedo, fireTemp, fireEmit));
        localMax = max(localMax, sigmaT);
      }
    }
  }
  atomicMax(&wgMaxSig, u32(ceil(localMax * 1000.0)));
  workgroupBarrier();

  if (lidx == 0u) {
    // Tight per-brick majorant (with 5% safety cushion + minimum 0.25 for emission-only bricks!)
    gtBrickMaj[slot] = max(0.35, f32(atomicLoad(&wgMaxSig)) * 0.00105 + 0.10);
  }
}
`;

export const SHADER_VOL_PT_GT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gtDensity: array<vec2u>;
@group(0) @binding(2) var<storage, read> gtLut: array<u32>;
@group(0) @binding(3) var<storage, read> gtCoarse: array<u32>;
@group(0) @binding(4) var<storage, read> gtBrickMaj: array<f32>;
@group(0) @binding(5) var<storage, read_write> gtAccumA: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> gtAccumB: array<vec4f>;
@group(0) @binding(7) var hdrOut: texture_storage_2d<rgba16float, write>;

fn gtCoarseOccupied(c: vec3i) -> bool {
  if (c.x < 0 || c.x >= 32 || c.y < 0 || c.y >= 12 || c.z < 0 || c.z >= 32) { return false; }
  let bit = u32(c.x + c.y * 32 + c.z * 384);
  return ((gtCoarse[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}

fn gtBrickSlotAt(b: vec3i) -> u32 {
  if (b.x < 0 || b.x >= GT_LUT_W || b.y < 0 || b.y >= GT_LUT_H || b.z < 0 || b.z >= GT_LUT_D) { return INVALID_SLOT; }
  return gtLut[u32(b.x + b.y * GT_LUT_W + b.z * (GT_LUT_W * GT_LUT_H))];
}

fn sampleGtVoxel(p: vec3f) -> vec4f {
  let vf = (p - GT_ORIGIN) * (1.0 / GT_CELL_SZ) - vec3f(0.5);
  let c0 = vec3i(floor(vf));
  let f = vf - vec3f(c0);

  let b0 = c0 >> vec3u(3u);
  let slot0 = gtBrickSlotAt(b0);
  if (slot0 < MAX_GT_BRICKS && all((c0 & vec3i(7)) < vec3i(7))) {
    let l = vec3u(c0 & vec3i(7));
    let base = slot0 * 512u + l.x + (l.y << 3u) + (l.z << 6u);
    let d000 = unpackHalf4(gtDensity[base]);
    let d100 = unpackHalf4(gtDensity[base + 1u]);
    let d010 = unpackHalf4(gtDensity[base + 8u]);
    let d110 = unpackHalf4(gtDensity[base + 9u]);
    let d001 = unpackHalf4(gtDensity[base + 64u]);
    let d101 = unpackHalf4(gtDensity[base + 65u]);
    let d011 = unpackHalf4(gtDensity[base + 72u]);
    let d111 = unpackHalf4(gtDensity[base + 73u]);
    let x00 = mix(d000, d100, f.x);
    let x10 = mix(d010, d110, f.x);
    let x01 = mix(d001, d101, f.x);
    let x11 = mix(d011, d111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
  }

  var acc = vec4f(0.0);
  for (var dz = 0; dz <= 1; dz++) {
    let wz = select(1.0 - f.z, f.z, (dz == 1));
    let vz = c0.z + dz;
    for (var dy = 0; dy <= 1; dy++) {
      let wyz = wz * select(1.0 - f.y, f.y, (dy == 1));
      let vy = c0.y + dy;
      for (var dx = 0; dx <= 1; dx++) {
        let w = wyz * select(1.0 - f.x, f.x, (dx == 1));
        let vx = c0.x + dx;
        let s = gtBrickSlotAt(vec3i(vx >> 3u, vy >> 3u, vz >> 3u));
        if (s < MAX_GT_BRICKS) {
          let l = vec3u(u32(vx & 7), u32(vy & 7), u32(vz & 7));
          acc += unpackHalf4(gtDensity[s * 512u + l.x + (l.y << 3u) + (l.z << 6u)]) * w;
        }
      }
    }
  }
  return acc;
}

// Unbiased ratio tracking through sparse 0.08m GT brick grid with coarse 2.56m empty-space skipping!
fn traceGtSunTrans(pStart: vec3f, sunDir: vec3f, rng: ptr<function, u32>) -> f32 {
  if (solidSunVis(pStart, sunDir) < 0.5) { return 0.0; }
  let hit = intersectBox(pStart, sunDir, GT_ORIGIN, GT_MAX);
  let tStart = max(0.0, hit.x);
  let tEnd = hit.y;
  if (tEnd <= tStart + 1e-4) { return 1.0; }

  let invRd = safeInvDir(sunDir);
  var t = tStart;
  var trans = 1.0;
  var bCell = clamp(vec3i(floor((pStart + sunDir * t - GT_ORIGIN) / GT_BRICK_SPAN)), vec3i(0), vec3i(GT_LUT_W - 1, GT_LUT_H - 1, GT_LUT_D - 1));

  for (var iter = 0; iter < 160; iter++) {
    if (t >= tEnd || trans < 1e-4) { break; }
    if (bCell.x < 0 || bCell.x >= GT_LUT_W || bCell.y < 0 || bCell.y >= GT_LUT_H || bCell.z < 0 || bCell.z >= GT_LUT_D) { break; }

    let cc = bCell >> vec3u(2u);
    if (!gtCoarseOccupied(cc)) {
      let g = stepOutOf(cc * 4, 4, pStart, sunDir, invRd, GT_ORIGIN, vec3f(GT_BRICK_SPAN));
      t = max(t, g.tExit); bCell = g.cell; continue;
    }

    let gB = stepOutOf(bCell, 1, pStart, sunDir, invRd, GT_ORIGIN, vec3f(GT_BRICK_SPAN));
    let slot = gtBrickSlotAt(bCell);
    if (slot < MAX_GT_BRICKS) {
      let tBEnd = min(tEnd, gB.tExit);
      let maj = gtBrickMaj[slot];
      var ts = t;
      for (var s = 0; s < 48; s++) {
        let u = max(1e-6, 1.0 - rngNext(rng));
        ts += -log(u) / maj;
        if (ts >= tBEnd || trans < 1e-4) { break; }
        let sig = sampleGtVoxel(pStart + sunDir * ts).r;
        trans *= max(0.0, 1.0 - sig / maj);
      }
    }
    t = max(t, gB.tExit);
    bCell = gB.cell;
  }
  return trans;
}

struct GtTraceOut {
  rad: vec3f,
  plumeHit: f32,
  directFireLum: f32,
};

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

    let invRd = safeInvDir(rd);
    let hit = intersectBox(ro, rd, GT_ORIGIN, GT_MAX);
    let tVolStart = max(0.002, hit.x);
    let tVolEnd = min(tLimit, hit.y);

    var scattered = false;
    if (tVolEnd > tVolStart + 1e-4) {
      var t = tVolStart;
      var bCell = clamp(vec3i(floor((ro + rd * t - GT_ORIGIN) / GT_BRICK_SPAN)), vec3i(0), vec3i(GT_LUT_W - 1, GT_LUT_H - 1, GT_LUT_D - 1));

      for (var iter = 0; iter < 180; iter++) {
        if (t >= tVolEnd || scattered) { break; }
        if (bCell.x < 0 || bCell.x >= GT_LUT_W || bCell.y < 0 || bCell.y >= GT_LUT_H || bCell.z < 0 || bCell.z >= GT_LUT_D) { break; }

        let cc = bCell >> vec3u(2u);
        if (!gtCoarseOccupied(cc)) {
          let g = stepOutOf(cc * 4, 4, ro, rd, invRd, GT_ORIGIN, vec3f(GT_BRICK_SPAN));
          t = max(t, g.tExit); bCell = g.cell; continue;
        }

        let gB = stepOutOf(bCell, 1, ro, rd, invRd, GT_ORIGIN, vec3f(GT_BRICK_SPAN));
        let slot = gtBrickSlotAt(bCell);
        if (slot < MAX_GT_BRICKS) {
          let tBEnd = min(tVolEnd, gB.tExit);
          let maj = gtBrickMaj[slot];
          var ts = t;
          for (var s = 0; s < 64; s++) {
            let u = max(1e-6, 1.0 - rngNext(rng));
            ts += -log(u) / maj;
            if (ts >= tBEnd) { break; }
            let ps = ro + rd * ts;
            let vf = sampleGtVoxel(ps);
            if (vf.a > 1e-4) {
              let em = blackbodyRGB(vf.b) * vf.a;
              rad += thr * (em / maj);
              if (bounce == 0u) {
                primaryFireLum += dot(em, vec3f(0.299, 0.587, 0.114)) / maj;
                primaryPlumeHit = 1.0;
              }
            }
            if (vf.r > 1e-5 && rngNext(rng) < (vf.r / maj)) {
              if (bounce == 0u) { primaryPlumeHit = 1.0; }
              let alb = clamp(vf.g, 0.0, 0.995);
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
        }
        t = max(t, gB.tExit);
        bCell = gB.cell;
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

      let ndl = max(0.0, dot(solid.nrm, sunDir));
      if (ndl > 0.0) {
        let pBias = pHit + solid.nrm * 0.06;
        let tSunS = traceGtSunTrans(pBias, sunDir, rng);
        rad += thr * (alb * (1.0 / PI)) * sunCol * (ndl * tSunS);
      }

      if (bounce == 0u) {
        let skyAmb = alb * mix(skyRadiance(vec3f(0.0, 0.72, 0.0), sunDir), skyRadiance(solid.nrm, sunDir), 0.40) * 0.88;
        let fireSolid = solidFireBounce(pHit, solid.nrm, alb, params.v0.w);
        rad += thr * (skyAmb + fireSolid);
        break;
      }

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
    gtAccumB[pixIdx] = vec4f(0.0);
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
// Present Pass: ACES Filmic Tonemap + Split-Screen + Active Sparse Brick Wireframe Overlay!
// ============================================================================
export const SHADER_PRESENT = /* wgsl */`
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> ht: array<u32>;
@group(0) @binding(5) var<storage, read> bm: array<u32>;
@group(0) @binding(6) var<storage, read> movingBoxes: array<BoxInfo>;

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
  let m2 = max(min(d.x, d.y), min(max(d.x, d.y), d.z));
  return 1.0 - smoothstep(thick * 0.42, thick, m2);
}

@fragment
fn fsMain(inV: VSOut) -> @location(0) vec4f {
  let expo = params.v3.w;
  let splitX = params.v7.z;
  let showBricks = params.v7.w > 0.5;
  let mode = params.u3.z;        // 0 = single, 1 = split
  let overlayMode = params.u3.w; // 0 = sparse bricks, 1 = moving boxes, 2 = split (sparse left | moving boxes right)

  let hdrL = textureSampleLevel(leftTex, linSamp, inV.uv, 0.0).rgb;
  var col = linearToSrgb(acesTonemap(hdrL * expo));

  if (mode == 1u) {
    let hdrR = textureSampleLevel(rightTex, linSamp, inV.uv, 0.0).rgb;
    let srgbR = linearToSrgb(acesTonemap(hdrR * expo));
    let pxDist = abs(inV.uv.x - splitX) * f32(params.u0.x);
    if (pxDist < 1.5) {
      return vec4f(0.96, 0.98, 1.00, 1.0);
    }
    col = select(srgbR, col, (inV.uv.x < splitX));
  }

  if (showBricks) {
    let ndc = vec2f(inV.uv.x * 2.0 - 1.0, 1.0 - inV.uv.y * 2.0);
    let ro = params.v0.xyz;
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));
    let invRd = safeInvDir(rd);
    let solid = intersectSceneSolid(ro, rd, 180.0);
    let tSolid = select(180.0, solid.t, (solid.matId != 0u));

    let drawSparse = (overlayMode == 0u) || (overlayMode == 2u && inV.uv.x < splitX);
    let drawMoving = (overlayMode == 1u) || (overlayMode == 2u && inV.uv.x >= splitX);

    if (drawSparse) {
      // Trace macro-grid and highlight ONLY occupied smoke-bearing 1.28m bricks!
      let mHit = intersectBox(ro, rd, MACRO_MIN, MACRO_MAX);
      let tStart = max(0.05, mHit.x);
      let tEnd = min(tSolid + 0.05, mHit.y);
      if (tEnd > tStart) {
        var t = tStart;
        var bCell = clamp(vec3i(floor((ro + rd * t - MACRO_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(63, 31, 63));
        var wireAcc = vec3f(0.0);
        var wireAlpha = 0.0;
        for (var iter = 0; iter < 128; iter++) {
          if (t >= tEnd || wireAlpha > 0.85) { break; }
          if (any(bCell < vec3i(0)) || any(bCell >= vec3i(64, 32, 64))) { break; }
          let sm = vec3i(bCell.x >> 2u, bCell.y >> 2u, bCell.z >> 2u);
          if (!superMacroOccupied(sm, &bm)) {
            let g = stepOutOf(sm * 4, 4, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
            t = max(t, g.tExit); bCell = g.cell; continue;
          }
          let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
          let mMask = macroCellMask(mc, &bm);
          if (mMask == 0u) {
            let g = stepOutOf(mc * 2, 2, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
            t = max(t, g.tExit); bCell = g.cell; continue;
          }
          let sub = vec3u(bCell) & vec3u(1u);
          let subBit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
          let gB = stepOutOf(bCell, 1, ro, rd, invRd, MACRO_MIN, vec3f(BRICK_SPAN));
          if ((mMask & subBit) != 0u) {
            let worldB = bCell - vec3i(32, 0, 32);
            let slot = hashLookupBrick(worldB, &ht);
            if (slot != INVALID_SLOT) {
              let flags = bm[BM_OFF_ACTIVE_BRICKS + slot * 4u + 3u];
              // Show core occupied bricks (bit 2 = non-zero density/fire)
              if ((flags & 4u) != 0u) {
                let bMinW = vec3f(worldB) * BRICK_SPAN;
                let bMaxW = bMinW + vec3f(BRICK_SPAN);
                let pf = ro + rd * t;
                let thick = clamp(t * 0.0028, 0.018, 0.075);
                let wF = wireEdgeHit(pf, bMinW, bMaxW, thick);
                let hasFire = (flags & 2u) != 0u;
                let bCol = select(vec3f(0.24, 0.86, 1.00), vec3f(1.00, 0.62, 0.16), hasFire);
                if (wF > 0.01) {
                  let a = wF * 0.58 * (1.0 - wireAlpha);
                  wireAcc += bCol * a;
                  wireAlpha += a;
                }
              }
            }
          }
          t = max(t, gB.tExit);
          bCell = gB.cell;
        }
        col = col * (1.0 - wireAlpha) + wireAcc;
      }
    }

    if (drawMoving) {
      let boxCol = vec3f(1.00, 0.42, 0.22);
      for (var e = 0u; e < 6u; e++) {
        let b = movingBoxes[e];
        let h = intersectBox(ro, rd, b.bMin.xyz, b.bMax.xyz);
        if (h.y > max(0.05, h.x)) {
          if (h.x > 0.05) {
            let pf = ro + rd * h.x;
            let wF = wireEdgeHit(pf, b.bMin.xyz, b.bMax.xyz, clamp(h.x * 0.0042, 0.035, 0.14));
            if (wF > 0.01) { col = mix(col, boxCol, wF * select(0.25, 0.85, (h.x < tSolid + 0.05))); }
          }
          let pb = ro + rd * h.y;
          let wB = wireEdgeHit(pb, b.bMin.xyz, b.bMax.xyz, clamp(h.y * 0.0038, 0.032, 0.13));
          if (wB > 0.01) { col = mix(col, boxCol, wB * select(0.12, 0.38, (h.y < tSolid + 0.05))); }
        }
      }
    }
  }

  return vec4f(col, 1.0);
}
`;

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
