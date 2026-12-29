// Coupled Fireball-Through-Fog + Macro-Bitmask-Gated Sparse Velocity & Two-Way GI — WGSL Shaders
// Standalone WebGPU experiment: resonant/coupled-fire-fog.html
//
// Core ideas tested:
//   1. Shared Sparse 4^3 Velocity/Pressure + Fog-Delta Brick Pool (0.375m cells, 1.5m bricks):
//      - Analytic incompressible potential-flow sphere dipole + thermal buoyancy + trailing swirl
//      - 4-pass sparse Jacobi pressure projection dispatched indirectly ONLY on velocity-active bricks
//      - Two-scale fog: quiescent distant fog is analytic (0 sim cost); active wake bricks advect
//        a sparse density-scale field (carved tunnel + pushed-aside turbulent rim + relaxation)
//   2. Macro-Bitmask-Gated Interaction (16x8x16 = 2,048 world bricks, 1.5m each, covering 24x12x24m):
//      - BIT_FOG(1), BIT_EMIT(2), BIT_VEL(4), BIT_COUPLED_SIM(8), BIT_COUPLED_LIGHT(16), BIT_GI_DIRTY(32)
//      - Distant fog banks outside fireball velocity & luminance cutoff pay 0 sim and 0 GI cycles
//   3. Unified 6-Face Directional Multi-Bounce Radiance Pyramid (stacked-Z 3D atlas, 64x32x384):
//      - 8-pass exact-32M-Voronoi 14-cone HG (g=0.62) across fireball plasma + carved/piled fog
//   4. Asymmetric Two-Way GI Bridge:
//      - GI -> Fog: single trilinear lookup into 32x16x32 6-face ambient cube (rc0Compact)
//      - Fire -> GI: compacted <=32 hot emissive bricks relight ONLY stone probes within cutoff radius
//      - Smoke -> Stone shadow: direct sun uses volumetric sunTrans transmittance
//   5. Primary Volume March: both full-res and half-res + depth-aware bilateral upsample

export const WORLD_MIN = [-12.0, 0.0, -12.0];
export const WORLD_MAX = [ 12.0, 12.0, 12.0];
export const WORLD_SPAN = [24.0, 12.0, 24.0];

// Brick lattice: 16 x 8 x 16 = 2,048 world bricks (each 1.50 m cube)
// Each brick holds 4 x 4 x 4 = 64 cells (cell size = 0.375 m) matching our 64 x 32 x 64 volume!
export const BX_N = 16;
export const BY_N = 8;
export const BZ_N = 16;
export const TOTAL_BRICKS = BX_N * BY_N * BZ_N; // 2,048 world bricks
export const MAX_ACTIVE_BRICKS = 2048;          // Up to all 2,048 bricks (for honest dense control; sparse uses ~150-350!)
export const HASH_SIZE = 4096;                  // Open-addressed brick -> active-slot table (16 KB)

export const VOL_X = 64;
export const VOL_Y = 32;
export const VOL_Z = 64;
export const CELL_SZ = 0.375;                   // 24 / 64 = 0.375 m

export const NUM_PARTICLES = 16384;             // GPU Lagrangian embers + swirling fog wisps
export const MAX_HOT_EMITTERS = 32;             // Compacted hot emissive bricks for GI injection

// Bitmask flags per 1.5m macro-brick (u32)
export const BIT_FOG           = 1;
export const BIT_EMIT          = 2;
export const BIT_VEL           = 4;
export const BIT_COUPLED_SIM   = 8;
export const BIT_COUPLED_LIGHT = 16;
export const BIT_GI_DIRTY      = 32;

// Uniform buffer layout (384 bytes = 24 vec4f):
//   v0: camPos.xyz, simTime
//   v1: camFwd.xyz, tanHalfFov
//   v2: camRight.xyz, aspect
//   v3: camUp.xyz, dt
//   v4: sunDir.xyz, exposure
//   v5: sunCol.xyz, breachOpen (0..1)
//   v6: fb0Pos.xyz, fb0Radius
//   v7: fb0Vel.xyz, fb0Power
//   v8: fb1Pos.xyz, fb1Radius
//   v9: fb1Vel.xyz, fb1Power
//  v10: width, height, fullW, fullH
//  v11: splitX, splitMode, overlayFlags (bit0=macroSim, bit1=macroLight, bit2=bricks), frameIdx
//  v12: coupledFlags (bit0=velCoupling, bit1=crossBounce, bit2=giBridge, bit3=denseSimControl),
//       fogDensityScale, fireCutoffRad, mbPassIdx
//  v13: giStep (0=all, 1=dirtyOnly), halfW, halfH, ptSampleIdx
//  v14..v15: reserved

export const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747154;
const HG_G: f32 = 0.62;

// Exact 32M-direction Voronoi 14-cone HG weights (from ## 81, g ~ 0.62-0.65)
const HG14_CARD_FWD:  f32 = 0.453553;
const HG14_CARD_BACK: f32 = 0.014483;
const HG14_CARD_SIDE: f32 = 0.025960;
const HG14_DIAG_FWD:  f32 = 0.093875;
const HG14_DIAG_BACK: f32 = 0.009175;

const WORLD_MIN: vec3f = vec3f(-12.0, 0.0, -12.0);
const WORLD_MAX: vec3f = vec3f( 12.0, 12.0, 12.0);
const WORLD_SPAN: vec3f = vec3f(24.0, 12.0, 24.0);
const CELL_SZ: f32 = 0.375;
const BRICK_SZ: f32 = 1.5;

const BX_N: u32 = 16u;
const BY_N: u32 = 8u;
const BZ_N: u32 = 16u;
const TOTAL_BRICKS: u32 = 2048u;
const MAX_ACTIVE_BRICKS: u32 = 2048u;
const INVALID_SLOT: u32 = 0xffffffffu;

const VOL_DIM: vec3i = vec3i(64, 32, 64);
const VOL_DIM_F: vec3f = vec3f(64.0, 32.0, 64.0);

const BIT_FOG:           u32 = 1u;
const BIT_EMIT:          u32 = 2u;
const BIT_VEL:           u32 = 4u;
const BIT_COUPLED_SIM:   u32 = 8u;
const BIT_COUPLED_LIGHT: u32 = 16u;
const BIT_GI_DIRTY:      u32 = 32u;

struct Params {
  v0: vec4f,
  v1: vec4f,
  v2: vec4f,
  v3: vec4f,
  v4: vec4f,
  v5: vec4f,
  v6: vec4f,
  v7: vec4f,
  v8: vec4f,
  v9: vec4f,
  v10: vec4f,
  v11: vec4f,
  v12: vec4f,
  v13: vec4f,
  v14: vec4f,
  v15: vec4f,
};

struct HotEmitter {
  posRad: vec4f,   // xyz = world pos, w = cutoff radius
  colPow: vec4f,   // rgb = radiance power, w = active flag
};

struct Particle {
  posLife: vec4f,  // xyz = pos, w = life 0..1
  velKind: vec4f,  // xyz = vel, w = kind (0=ember, 1=fogWisp)
};

// Counters buffer layout (16 u32):
//   [0] nActiveVelBricks
//   [1] nFogBricks
//   [2] nCoupledSimBricks
//   [3] nCoupledLightBricks
//   [4] nGiDirtyBricks
//   [5] nHotEmitters
//   [6] nTotalGiProbes
//   [7] nRelitGiProbes

fn brickLinear(b: vec3i) -> u32 {
  return u32(b.x) + u32(b.y) * BX_N + u32(b.z) * (BX_N * BY_N);
}

fn brickCoordFromLinear(idx: u32) -> vec3i {
  let bx = idx & 15u;
  let by = (idx >> 4u) & 7u;
  let bz = idx >> 7u;
  return vec3i(i32(bx), i32(by), i32(bz));
}

fn inBrickBounds(b: vec3i) -> bool {
  return b.x >= 0 && b.x < 16 && b.y >= 0 && b.y < 8 && b.z >= 0 && b.z < 16;
}

fn worldToVolUVW(p: vec3f) -> vec3f {
  return clamp((p - WORLD_MIN) / WORLD_SPAN, vec3f(0.001), vec3f(0.999));
}

fn cellToWorld(c: vec3i) -> vec3f {
  return WORLD_MIN + (vec3f(c) + vec3f(0.5)) * CELL_SZ;
}

// Convert brick slot (0..1023) + local cell (0..3)^3 to 3D atlas texel in 64x32x32 texture
// 16 x 8 x 8 = 1,024 bricks of 4^3 cells -> 64 x 32 x 32 texels!
fn slotToAtlasBase(slot: u32) -> vec3i {
  let sx = slot & 15u;
  let sy = (slot >> 4u) & 7u;
  let sz = slot >> 7u;
  return vec3i(i32(sx * 4u), i32(sy * 4u), i32(sz * 4u));
}

// Stacked-Z 6-face atlas UVW helper: face in 0..5, local uvw in [0,1]^3, depthD = Z slices per face
fn faceAtlasUVW(uvw: vec3f, face: u32, depthD: f32) -> vec3f {
  let halfT = 0.5 / depthD;
  let zc = clamp(uvw.z, halfT, 1.0 - halfT);
  return vec3f(clamp(uvw.x, 0.001, 0.999), clamp(uvw.y, 0.001, 0.999), (f32(face) + zc) / 6.0);
}

fn hash31(pIn: vec3f) -> f32 {
  var p3 = fract(pIn * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn pcgHash(vIn: u32) -> u32 {
  let state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

fn ign(x: u32, y: u32) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * f32(x) + 0.00583715 * f32(y)));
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

fn fbm3(p: vec3f) -> f32 {
  return 0.56 * vnoise3(p) + 0.30 * vnoise3(p * 2.07 + vec3f(4.3, 1.7, 9.1)) + 0.14 * vnoise3(p * 4.19 + vec3f(8.2, 5.4, 2.6));
}

fn phaseHG(cosT: f32, g: f32) -> f32 {
  let g2 = g * g;
  let d = max(1e-4, 1.0 + g2 - 2.0 * g * cosT);
  return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

fn stepIntegFactor(sigmaT: f32, ds: f32) -> f32 {
  let tau = sigmaT * ds;
  if (tau < 1e-3) { return ds * (1.0 - 0.5 * tau); }
  return (1.0 - exp(-tau)) / max(sigmaT, 1e-5);
}

fn acesTonemap(xIn: vec3f, exposure: f32) -> vec3f {
  let x = max(vec3f(0.0), xIn * exposure);
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  let mapped = clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
  return pow(mapped, vec3f(1.0 / 2.2));
}

fn skyRadiance(rd: vec3f, sunDir: vec3f, sunCol: vec3f) -> vec3f {
  let up = max(0.0, rd.y);
  let zenith = vec3f(0.11, 0.22, 0.44);
  let horizon = vec3f(0.42, 0.54, 0.68);
  var col = mix(horizon, zenith, pow(up, 0.55)) * 0.55;
  let mu = max(0.0, dot(rd, sunDir));
  col += sunCol * (0.04 * pow(mu, 8.0) + 0.35 * pow(mu, 96.0));
  return col;
}

fn blackbodyFire(tIn: f32) -> vec3f {
  // Exact sparse-brick-smoke blackbody palette: deep crimson -> fiery orange -> molten gold -> hot core
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3f(0.75, 0.06,  0.005);
  let c1 = vec3f(1.45, 0.30,  0.022);
  let c2 = vec3f(1.95, 0.86,  0.14);
  let c3 = vec3f(2.40, 1.82,  1.05);
  if (t < 0.35) { return mix(c0, c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, c3, (t - 0.72) / 0.28);
}

fn safeInvDir(d: vec3f) -> vec3f {
  return vec3f(
    select(1.0 / d.x, 1e9, abs(d.x) < 1e-7),
    select(1.0 / d.y, 1e9, abs(d.y) < 1e-7),
    select(1.0 / d.z, 1e9, abs(d.z) < 1e-7)
  );
}

fn intersectBox(ro: vec3f, rd: vec3f, bMin: vec3f, bMax: vec3f) -> vec2f {
  let invD = safeInvDir(rd);
  let t0 = (bMin - ro) * invD;
  let t1 = (bMax - ro) * invD;
  let tMin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tMax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2f(tMin, tMax);
}

// ============================================================================
// Analytic Scene Solid Geometry: Foggy Stone Sanctuary Corridor
// ============================================================================
struct SolidHit {
  t: f32,
  nor: vec3f,
  alb: vec3f,
  rough: f32,
  matId: u32,  // 0=miss, 1=wetFloor, 2=stonePillar/Wall, 3=archBeam
};

fn rayBoxHit(ro: vec3f, rd: vec3f, bMin: vec3f, bMax: vec3f, tBest: f32, outNor: ptr<function, vec3f>) -> f32 {
  let invD = safeInvDir(rd);
  let t0 = (bMin - ro) * invD;
  let t1 = (bMax - ro) * invD;
  let s0 = min(t0, t1);
  let s1 = max(t0, t1);
  let tNear = max(max(s0.x, s0.y), s0.z);
  let tFar = min(min(s1.x, s1.y), s1.z);
  if (tFar < max(tNear, 0.002) || tNear >= tBest || tNear < 0.002) {
    return -1.0;
  }
  var n = vec3f(0.0, 1.0, 0.0);
  if (s0.x >= s0.y && s0.x >= s0.z) {
    n = vec3f(select(1.0, -1.0, rd.x > 0.0), 0.0, 0.0);
  } else if (s0.y >= s0.z) {
    n = vec3f(0.0, select(1.0, -1.0, rd.y > 0.0), 0.0);
  } else {
    n = vec3f(0.0, 0.0, select(1.0, -1.0, rd.z > 0.0));
  }
  *outNor = n;
  return tNear;
}

fn isPointInSolid(p: vec3f, breachOpen: f32) -> bool {
  if (p.y <= 0.02) { return true; }
  // 8 Colonnade stone pillars along x = +/- 4.2, z = -6, -2, +2, +6
  let ax = abs(p.x);
  if (ax > 3.65 && ax < 4.75 && p.y < 6.4) {
    let rz = abs(fract((p.z + 8.0) * 0.25) - 0.5) * 4.0;
    if (p.z > -7.0 && p.z < 7.0 && rz < 0.55) { return true; }
  }
  // Overhead lintel beams running along z at x = +/- 4.2, y = 6.2..7.0
  if (ax > 3.55 && ax < 4.85 && p.y > 6.2 && p.y < 7.0 && abs(p.z) < 7.4) {
    return true;
  }
  // Cross arches at z = -6, -2, +2, +6 above y = 6.4..7.2
  if (ax < 4.85 && p.y > 6.35 && p.y < 7.15 && p.z > -7.0 && p.z < 7.0) {
    let rz = abs(fract((p.z + 8.0) * 0.25) - 0.5) * 4.0;
    if (rz < 0.45) { return true; }
  }
  // Back north sanctuary wall at z = +10.8 (with optional center breach!)
  if (p.z > 10.4 && p.z < 11.4 && p.y < 7.6 && ax < 10.8) {
    let inBreach = (breachOpen > 0.5) && (ax < 2.4 && p.y > 0.4 && p.y < 4.8);
    if (!inBreach) { return true; }
  }
  // Low courtyard side plinth walls at x = +/- 10.6
  if (ax > 10.2 && ax < 11.2 && p.y < 2.6 && abs(p.z) < 10.8) {
    return true;
  }
  return false;
}

fn intersectSceneSolid(ro: vec3f, rd: vec3f, tMaxIn: f32, breachOpen: f32) -> SolidHit {
  var hit: SolidHit;
  hit.t = tMaxIn;
  hit.nor = vec3f(0.0, 1.0, 0.0);
  hit.alb = vec3f(0.5);
  hit.rough = 0.6;
  hit.matId = 0u;

  // Floor plane y = 0
  if (rd.y < -1e-5 && ro.y > 0.001) {
    let tf = -ro.y / rd.y;
    if (tf > 0.002 && tf < hit.t) {
      let pf = ro + rd * tf;
      if (abs(pf.x) < 14.0 && abs(pf.z) < 14.0) {
        hit.t = tf;
        hit.nor = vec3f(0.0, 1.0, 0.0);
        let tile = abs(fract(pf.x * 0.5) - 0.5) < 0.47 && abs(fract(pf.z * 0.5) - 0.5) < 0.47;
        let seam = select(0.76, 1.0, tile);
        let inCorridor = abs(pf.x) < 4.0 && abs(pf.z) < 9.5;
        hit.alb = select(vec3f(0.32, 0.31, 0.29), vec3f(0.24, 0.26, 0.30), inCorridor) * seam;
        hit.rough = select(0.55, 0.14, inCorridor); // Wet reflective stone corridor floor!
        hit.matId = 1u;
      }
    }
  }

  var n = vec3f(0.0);
  // 8 Colonnade stone pillars: x = +/- 4.2, z = -6, -2, +2, +6
  let pzs = array<f32, 4>(-6.0, -2.0, 2.0, 6.0);
  for (var side = 0; side < 2; side++) {
    let sx = select(-4.2, 4.2, side == 1);
    for (var i = 0; i < 4; i++) {
      let pz = pzs[i];
      let tp = rayBoxHit(ro, rd, vec3f(sx - 0.52, 0.0, pz - 0.52), vec3f(sx + 0.52, 6.4, pz + 0.52), hit.t, &n);
      if (tp > 0.0) {
        hit.t = tp; hit.nor = n;
        hit.alb = vec3f(0.56, 0.52, 0.46);
        hit.rough = 0.72; hit.matId = 2u;
      }
    }
    // Lintel beam
    let tl = rayBoxHit(ro, rd, vec3f(sx - 0.62, 6.2, -7.2), vec3f(sx + 0.62, 7.0, 7.2), hit.t, &n);
    if (tl > 0.0) {
      hit.t = tl; hit.nor = n;
      hit.alb = vec3f(0.50, 0.47, 0.42);
      hit.rough = 0.75; hit.matId = 3u;
    }
  }
  // 4 Cross beams
  for (var i = 0; i < 4; i++) {
    let pz = pzs[i];
    let tb = rayBoxHit(ro, rd, vec3f(-4.75, 6.38, pz - 0.42), vec3f(4.75, 7.12, pz + 0.42), hit.t, &n);
    if (tb > 0.0) {
      hit.t = tb; hit.nor = n;
      hit.alb = vec3f(0.52, 0.49, 0.44);
      hit.rough = 0.75; hit.matId = 3u;
    }
  }
  // Back north wall (z = 10.4..11.2), split into 3 pieces if breachOpen > 0.5
  if (breachOpen > 0.5) {
    let wL = rayBoxHit(ro, rd, vec3f(-10.8, 0.0, 10.4), vec3f(-2.4, 7.6, 11.2), hit.t, &n);
    if (wL > 0.0) { hit.t = wL; hit.nor = n; hit.alb = vec3f(0.54, 0.50, 0.44); hit.rough = 0.78; hit.matId = 2u; }
    let wR = rayBoxHit(ro, rd, vec3f( 2.4, 0.0, 10.4), vec3f( 10.8, 7.6, 11.2), hit.t, &n);
    if (wR > 0.0) { hit.t = wR; hit.nor = n; hit.alb = vec3f(0.54, 0.50, 0.44); hit.rough = 0.78; hit.matId = 2u; }
    let wT = rayBoxHit(ro, rd, vec3f(-2.4, 4.8, 10.4), vec3f( 2.4, 7.6, 11.2), hit.t, &n);
    if (wT > 0.0) { hit.t = wT; hit.nor = n; hit.alb = vec3f(0.54, 0.50, 0.44); hit.rough = 0.78; hit.matId = 2u; }
  } else {
    let wA = rayBoxHit(ro, rd, vec3f(-10.8, 0.0, 10.4), vec3f(10.8, 7.6, 11.2), hit.t, &n);
    if (wA > 0.0) { hit.t = wA; hit.nor = n; hit.alb = vec3f(0.54, 0.50, 0.44); hit.rough = 0.78; hit.matId = 2u; }
  }
  // Low side walls x = +/- 10.6
  let sL = rayBoxHit(ro, rd, vec3f(-11.0, 0.0, -10.8), vec3f(-10.2, 2.5, 10.8), hit.t, &n);
  if (sL > 0.0) { hit.t = sL; hit.nor = n; hit.alb = vec3f(0.48, 0.46, 0.42); hit.rough = 0.80; hit.matId = 2u; }
  let sR = rayBoxHit(ro, rd, vec3f( 10.2, 0.0, -10.8), vec3f( 11.0, 2.5, 10.8), hit.t, &n);
  if (sR > 0.0) { hit.t = sR; hit.nor = n; hit.alb = vec3f(0.48, 0.46, 0.42); hit.rough = 0.80; hit.matId = 2u; }

  return hit;
}

fn shadowSolidVis(ro: vec3f, rd: vec3f, tMax: f32, breachOpen: f32) -> f32 {
  let h = intersectSceneSolid(ro, rd, tMax, breachOpen);
  return select(1.0, 0.0, h.matId != 0u);
}

// ============================================================================
// Analytic Ambient Fog Field (Two-Scale Separation!)
//   1. Central corridor fog bank (x in [-4.5, 4.5], z in [-8.5, 8.5], y in [0.1, 3.6])
//   2. Two distant isolated fog banks at x in [-10.0, -6.2] and [+6.2, +10.0]
//      (Outside fireball velocity & luminance radius -> proves zero wasted coupling cycles!)
// ============================================================================
fn evalBaseFogDensity(p: vec3f, simT: f32, densScale: f32) -> f32 {
  if (p.y < 0.05 || p.y > 4.6) { return 0.0; }
  let drift = vec3f(simT * 0.16, 0.0, -simT * 0.09);

  // Height stratification: ground-hugging rolling mist bank (y = 0.05..2.15 m) so the fireball
  // visibly carves a trench across the fog while blazing flames & rising dark smoke stay crisp above!
  let hFade = smoothstep(0.04, 0.28, p.y) * (1.0 - smoothstep(1.25, 2.25, p.y));
  if (hFade < 0.002) { return 0.0; }

  // Zone A: Central corridor fog bank (where the fireball flies!)
  let cX = 1.0 - smoothstep(3.0, 4.8, abs(p.x));
  let cZ = 1.0 - smoothstep(5.5, 8.2, abs(p.z));
  let zoneCenter = cX * cZ;

  // Zone B: Distant isolated flanking fog banks (x around +/- 8.2m, z around +/- 3m)
  let sideX = smoothstep(5.8, 6.9, abs(p.x)) * (1.0 - smoothstep(9.0, 10.2, abs(p.x)));
  let sideZ = 1.0 - smoothstep(5.5, 8.2, abs(p.z));
  let zoneSide = sideX * sideZ * 0.85;

  let zone = max(zoneCenter, zoneSide);
  if (zone < 0.005) { return 0.0; }

  let n = fbm3(p * 0.48 + drift);
  let billow = smoothstep(0.32, 0.82, n);
  return zone * hFade * (0.14 + 0.86 * billow) * 0.42 * densScale;
}

// ============================================================================
// Analytic Potential-Flow Sphere Dipole + Thermal Updraft + Swirl Wake
// Exact incompressible velocity around a sphere of radius R moving at vel V!
// ============================================================================
fn evalFireballDipole(p: vec3f, fbPos: vec3f, fbVel: vec3f, fbRad: f32, fbPow: f32) -> vec3f {
  if (fbPow <= 0.01) { return vec3f(0.0); }
  let rVec = p - fbPos;
  let dist = length(rVec);
  let speed = length(fbVel);
  let rMax = fbRad * 4.8;
  if (dist > rMax) { return vec3f(0.0); }

  let rHat = rVec / max(dist, 0.02);
  let R = fbRad * 1.25;
  let falloff = 1.0 - smoothstep(fbRad * 1.6, rMax, dist);

  var u = vec3f(0.0);
  if (speed > 0.05) {
    let vHat = fbVel / speed;
    if (dist < R) {
      // Inside sphere core: strong forward + outward radial push to clear fog immediately!
      let outPush = rHat * (speed * 1.45 + 3.8);
      u += fbVel * 1.15 + outPush;
    } else {
      // Classic 3D incompressible sphere potential-flow dipole:
      // u_dipole(r) = 0.5 * (R/r)^3 * (3 * (V . rHat) * rHat - V)
      let ratio = R / dist;
      let r3 = ratio * ratio * ratio;
      let dipole = 0.5 * r3 * (3.0 * dot(fbVel, rHat) * rHat - fbVel);
      // Extra outward blast rim right around the fireball shell
      let rim = exp(-pow((dist - R * 1.15) / (R * 0.65), 2.0));
      let perp = rHat - vHat * dot(rHat, vHat);
      let perpLen = length(perp);
      let perpDir = select(vec3f(0.0, 1.0, 0.0), perp / perpLen, perpLen > 1e-4);
      // Trailing ring vortex swirl behind the fireball!
      let behind = clamp(-dot(rHat, vHat), 0.0, 1.0);
      let swirl = (perpDir * (1.2 - 1.6 * behind) - vHat * (0.45 * behind)) * rim * speed * 0.85;
      u += (dipole * 2.2 + swirl) * falloff;
    }
  }
  // Thermal buoyancy plume rising off the hot plasma
  let heat = exp(-dist * dist / (R * R * 1.8));
  u += vec3f(0.0, 2.6 * heat, 0.0) * falloff;
  return u;
}

// Blazing turbulent fireball core right at fbPos (strictly non-reversed smoothstep!).
// The trailing flame & dark soot wake is NOT analytic — it is physically deposited into and advected
// by our sparse Eulerian velocity grid (fogSimTex.z = fireTemp, fogSimTex.w = sootDens)!
struct FireSample {
  emit: vec3f,
  sigmaT: f32,
  sigmaS: f32,
};

fn evalFireballCore(p: vec3f, fbPos: vec3f, fbRad: f32, fbPow: f32, simT: f32) -> FireSample {
  var out: FireSample;
  out.emit = vec3f(0.0);
  out.sigmaT = 0.0;
  out.sigmaS = 0.0;
  if (fbPow <= 0.01) { return out; }

  let rVec = p - fbPos;
  let maxR = fbRad * 1.95;
  if (dot(rVec, rVec) > maxR * maxR) { return out; }
  let dist = length(rVec);

  // Swirling high-frequency pyro turbulence on the blazing leading core
  let pN = p * 2.6 + vec3f(0.0, -simT * 3.8, 0.0);
  let warp = vec3f(
    fbm3(pN + vec3f(1.7, 3.1, 5.3)) - 0.5,
    fbm3(pN + vec3f(9.2, 2.4, 1.8)) - 0.5,
    fbm3(pN + vec3f(4.6, 8.1, 6.7)) - 0.5
  );
  let turb = fbm3(p * 3.4 + vec3f(0.0, -simT * 5.2, 0.0) + warp * 0.9);
  let coreDist = dist - (turb - 0.44) * (fbRad * 0.52);
  let temp = clamp(1.0 - smoothstep(fbRad * 0.14, fbRad * 1.05, coreDist), 0.0, 1.0);
  if (temp < 0.03) { return out; }

  // Hot glowing plasma core: deep crimson-orange licking edges -> molten gold center (never blown out!)
  let tNorm = clamp((temp - 0.03) / 0.97, 0.0, 1.0);
  out.emit = blackbodyFire(tNorm) * (pow(tNorm, 2.15) * 14.5 * fbPow);
  out.sigmaT = temp * 2.8;
  out.sigmaS = temp * 0.35;
  return out;
}

// Evaluate advected world-space trail (fireTemp, sootDens) stored in fogSimTex.zw with fine pyro curl detail!
fn evalAdvectedTrail(p: vec3f, advTemp: f32, advSoot: f32, simT: f32) -> FireSample {
  var out: FireSample;
  out.emit = vec3f(0.0);
  out.sigmaT = 0.0;
  out.sigmaS = 0.0;
  if (advTemp < 0.015 && advSoot < 0.02) { return out; }

  // Crisp billowing pyro noise modulates the advected grid fields so flames & smoke curls stay sharp!
  let pTurb = p * 2.4 + vec3f(0.0, -simT * 2.4, 0.0);
  let n1 = fbm3(pTurb);
  let n2 = vnoise3(pTurb * 2.5 + vec3f(3.7, -simT * 1.8, 6.1));
  let turb = n1 * 0.65 + n2 * 0.35;

  // Eroded temperature produces crisp orange-red licking flame tongues trailing behind!
  let tErode = clamp((advTemp - (1.0 - turb) * 0.34) * 1.45, 0.0, 1.0);
  if (tErode > 0.05) {
    let tNorm = clamp((tErode - 0.05) / 0.95, 0.0, 1.0);
    out.emit = blackbodyFire(tNorm * 0.88) * (pow(tNorm, 2.3) * 11.5);
  }

  // Rich billowing charcoal-grey soot rising above the fireball's curved wake!
  let sErode = max(0.0, advSoot * (0.40 + 1.15 * turb) - 0.08);
  out.sigmaT = sErode * 3.2 + tErode * 1.2;
  out.sigmaS = sErode * 3.2 * 0.28 + tErode * 0.30;
  return out;
}

fn evalFireballPlasma(p: vec3f, fbPos: vec3f, fbVel: vec3f, fbRad: f32, fbPow: f32, simT: f32) -> vec4f {
  let fs = evalFireballCore(p, fbPos, fbRad, fbPow, simT);
  return vec4f(fs.emit, fs.sigmaT);
}

// Lookup brick -> active sim slot via brickSlotMap (direct 2048-entry table, O(1) zero collisions!)
// Note: 2,048 * 4B = 8 KB direct LUT for our 16x8x16 world brick grid, plus hash-compatible slot indirection!
fn sampleSparseVel(
  c: vec3i,
  brickSlotMap: ptr<storage, array<u32>, read>,
  velTex: texture_3d<f32>
) -> vec4f {
  if (any(c < vec3i(0)) || any(c >= VOL_DIM)) { return vec4f(0.0); }
  let b = c >> vec3u(2u);
  let slot = (*brickSlotMap)[brickLinear(b)];
  if (slot == INVALID_SLOT) { return vec4f(0.0); }
  let base = slotToAtlasBase(slot);
  let lc = c & vec3i(3);
  return textureLoad(velTex, base + lc, 0);
}

fn sampleSparseFogScale(
  c: vec3i,
  brickSlotMap: ptr<storage, array<u32>, read>,
  fogTex: texture_3d<f32>
) -> vec4f {
  // Returns (fogScale, press, temp, wakeAge) — defaults to (1.0, 0, 0, 0) outside active sim bricks!
  if (any(c < vec3i(0)) || any(c >= VOL_DIM)) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  let b = c >> vec3u(2u);
  let slot = (*brickSlotMap)[brickLinear(b)];
  if (slot == INVALID_SLOT) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  let base = slotToAtlasBase(slot);
  let lc = c & vec3i(3);
  return textureLoad(fogTex, base + lc, 0);
}

fn sampleSparseFogSimTrilin(
  p: vec3f,
  brickSlotMap: ptr<storage, array<u32>, read>,
  fogTex: texture_3d<f32>
) -> vec4f {
  let fc = (p - WORLD_MIN) / CELL_SZ - vec3f(0.5);
  let c0 = vec3i(floor(fc));
  let f = fract(fc);
  let b0 = clamp(c0 >> vec3u(2u), vec3i(0), vec3i(15, 7, 15));
  let b1 = clamp((c0 + vec3i(1)) >> vec3u(2u), vec3i(0), vec3i(15, 7, 15));
  if ((*brickSlotMap)[brickLinear(b0)] == INVALID_SLOT && (*brickSlotMap)[brickLinear(b1)] == INVALID_SLOT) {
    return vec4f(1.0, 0.0, 0.0, 0.0);
  }
  let s000 = sampleSparseFogScale(c0 + vec3i(0,0,0), brickSlotMap, fogTex);
  let s100 = sampleSparseFogScale(c0 + vec3i(1,0,0), brickSlotMap, fogTex);
  let s010 = sampleSparseFogScale(c0 + vec3i(0,1,0), brickSlotMap, fogTex);
  let s110 = sampleSparseFogScale(c0 + vec3i(1,1,0), brickSlotMap, fogTex);
  let s001 = sampleSparseFogScale(c0 + vec3i(0,0,1), brickSlotMap, fogTex);
  let s101 = sampleSparseFogScale(c0 + vec3i(1,0,1), brickSlotMap, fogTex);
  let s011 = sampleSparseFogScale(c0 + vec3i(0,1,1), brickSlotMap, fogTex);
  let s111 = sampleSparseFogScale(c0 + vec3i(1,1,1), brickSlotMap, fogTex);
  let sx0 = mix(mix(s000, s100, f.x), mix(s010, s110, f.x), f.y);
  let sx1 = mix(mix(s001, s101, f.x), mix(s011, s111, f.x), f.y);
  return mix(sx0, sx1, f.z);
}

fn sampleSparseFogScaleTrilin(
  p: vec3f,
  brickSlotMap: ptr<storage, array<u32>, read>,
  fogTex: texture_3d<f32>
) -> f32 {
  return sampleSparseFogSimTrilin(p, brickSlotMap, fogTex).x;
}

// 6-Face Ambient Cube evaluation for GI (rc0Compact: 32x16x32x6 vec4f)
fn sampleAmbientCubeGI(
  p: vec3f,
  nor: vec3f,
  giAtlas: texture_3d<f32>,
  linSamp: sampler
) -> vec3f {
  let uvw = worldToVolUVW(p);
  let n2 = nor * nor;
  let fx = select(1u, 0u, nor.x >= 0.0);
  let fy = select(3u, 2u, nor.y >= 0.0);
  let fz = select(5u, 4u, nor.z >= 0.0);
  let cx = textureSampleLevel(giAtlas, linSamp, faceAtlasUVW(uvw, fx, 32.0), 0.0).rgb;
  let cy = textureSampleLevel(giAtlas, linSamp, faceAtlasUVW(uvw, fy, 32.0), 0.0).rgb;
  let cz = textureSampleLevel(giAtlas, linSamp, faceAtlasUVW(uvw, fz, 32.0), 0.0).rgb;
  return cx * n2.x + cy * n2.y + cz * n2.z;
}

// Sample 6-face stacked-Z directional multi-bounce radiance atlas (64x32x384)
fn sampleVolRadDir(
  uvw: vec3f,
  propDir: vec3f,
  radTex: texture_3d<f32>,
  linSamp: sampler
) -> vec3f {
  let w = propDir * propDir;
  let fx = select(1u, 0u, propDir.x >= 0.0);
  let fy = select(3u, 2u, propDir.y >= 0.0);
  let fz = select(5u, 4u, propDir.z >= 0.0);
  let cx = textureSampleLevel(radTex, linSamp, faceAtlasUVW(uvw, fx, 64.0), 0.0).rgb;
  let cy = textureSampleLevel(radTex, linSamp, faceAtlasUVW(uvw, fy, 64.0), 0.0).rgb;
  let cz = textureSampleLevel(radTex, linSamp, faceAtlasUVW(uvw, fz, 64.0), 0.0).rgb;
  return cx * w.x + cy * w.y + cz * w.z;
}
`;

// ============================================================================
// PASS 1A: Macro Bitmask Classification + Sparse Active-Brick Allocation
// Marks BIT_FOG, BIT_EMIT, BIT_VEL per 1.5m brick, dilates interaction masks,
// allocates persistent sparse slots ONLY for velocity-active/wake bricks, and
// compacts hot emissive bricks for GI relighting!
// ============================================================================
export const SHADER_MACRO_CLASSIFY = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> macroFlags: array<u32>;
@group(0) @binding(2) var<storage, read_write> brickSlotMap: array<u32>;
@group(0) @binding(3) var<storage, read_write> activeBrickList: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> hotEmitters: array<HotEmitter>;
@group(0) @binding(6) var velPrevTex: texture_3d<f32>;
@group(0) @binding(7) var fogPrevTex: texture_3d<f32>;

@compute @workgroup_size(64, 1, 1)
fn csClearCounters(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 16u) {
    atomicStore(&counters[gid.x], 0u);
  }
}

@compute @workgroup_size(64, 1, 1)
fn csClassifyMacro(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= TOTAL_BRICKS) { return; }

  let b = brickCoordFromLinear(idx);
  let pCen = WORLD_MIN + (vec3f(b) + vec3f(0.5)) * BRICK_SZ;
  let simT = params.v0.w;
  let densScale = params.v12.y;
  let cFlags = u32(params.v12.x + 0.5);
  let velOn = (cFlags & 1u) != 0u;
  let denseCtrl = (cFlags & 8u) != 0u;
  let fireCut = params.v12.z;

  var fl: u32 = 0u;

  // 1. Check if ambient fog occupies this 1.5m brick (sample center + 2 vertical offsets)
  let f0 = evalBaseFogDensity(pCen, simT, densScale);
  let f1 = evalBaseFogDensity(pCen + vec3f(0.0, -0.55, 0.0), simT, densScale);
  let f2 = evalBaseFogDensity(pCen + vec3f(0.0,  0.55, 0.0), simT, densScale);
  if (max(f0, max(f1, f2)) > 0.015) {
    fl |= BIT_FOG;
    atomicAdd(&counters[1], 1u);
  }

  // 2. Check fireball proximity for emission & velocity impulse
  let d0 = length(pCen - params.v6.xyz);
  let d1 = length(pCen - params.v8.xyz);
  let fb0Active = params.v7.w > 0.01;
  let fb1Active = params.v9.w > 0.01;

  let bMin = WORLD_MIN + vec3f(b) * BRICK_SZ;
  let bMax = bMin + vec3f(BRICK_SZ);
  let emitRad0 = params.v6.w * 3.0 + 1.2;
  let emitRad1 = params.v8.w * 3.0 + 1.2;
  let velRad0  = params.v6.w * 5.2 + 1.5;
  let velRad1  = params.v8.w * 5.2 + 1.5;

  let nearEmit = (fb0Active && d0 < emitRad0) || (fb1Active && d1 < emitRad1);
  if (nearEmit) {
    fl |= BIT_EMIT;
    // Evaluate plasma at closest point inside this 1.5m brick to each fireball so core never misses!
    let pC0 = clamp(params.v6.xyz, bMin, bMax);
    let pC1 = clamp(params.v8.xyz, bMin, bMax);
    let pl0 = evalFireballPlasma(pC0, params.v6.xyz, params.v7.xyz, params.v6.w, params.v7.w, simT);
    let pl1 = evalFireballPlasma(pC1, params.v8.xyz, params.v9.xyz, params.v8.w, params.v9.w, simT);
    let em = pl0.rgb + pl1.rgb;
    let lum = dot(em, vec3f(0.3, 0.6, 0.1));
    if (lum > 1.2) {
      let eIdx = atomicAdd(&counters[5], 1u);
      if (eIdx < 32u) {
        let ePos = select(pC1, pC0, dot(pl0.rgb, vec3f(1.0)) >= dot(pl1.rgb, vec3f(1.0)));
        hotEmitters[eIdx].posRad = vec4f(ePos, fireCut);
        hotEmitters[eIdx].colPow = vec4f(em * 0.24, 1.0);
      }
    }
  }

  // 3. Check if brick is velocity-active (near fireball OR has lingering wake / flame / soot trail!)
  let oldSlot = brickSlotMap[idx];
  var hasWake = false;
  if (oldSlot != INVALID_SLOT && velOn) {
    let base = slotToAtlasBase(oldSlot);
    var maxSpd = 0.0;
    var maxDisp = 0.0;
    var maxTrail = 0.0;
    // Check 8 interior sample points of the 4^3 brick
    for (var oz = 0; oz < 4; oz += 2) {
      for (var oy = 0; oy < 4; oy += 2) {
        for (var ox = 0; ox < 4; ox += 2) {
          let v = textureLoad(velPrevTex, base + vec3i(ox, oy, oz), 0).xyz;
          let fg = textureLoad(fogPrevTex, base + vec3i(ox, oy, oz), 0);
          maxSpd = max(maxSpd, length(v));
          maxDisp = max(maxDisp, abs(fg.x - 1.0));
          maxTrail = max(maxTrail, max(fg.z, fg.w));
        }
      }
    }
    if (maxSpd > 0.06 || maxDisp > 0.025 || maxTrail > 0.025) {
      hasWake = true;
    }
  }

  let nearVel = velOn && ((fb0Active && d0 < velRad0) || (fb1Active && d1 < velRad1) || hasWake);
  if (nearVel || denseCtrl) {
    fl |= BIT_VEL;
  }

  // 4. Gated light coupling: ONLY bricks within fireball luminance cutoff radius!
  let inLightCut = (fb0Active && d0 < fireCut) || (fb1Active && d1 < fireCut);
  if (inLightCut && ((fl & BIT_FOG) != 0u)) {
    fl |= BIT_COUPLED_LIGHT;
    atomicAdd(&counters[3], 1u);
  }
  if (inLightCut) {
    fl |= BIT_GI_DIRTY;
    atomicAdd(&counters[4], 1u);
  }

  if ((fl & BIT_VEL) != 0u) {
    if ((fl & BIT_FOG) != 0u) {
      fl |= BIT_COUPLED_SIM;
      atomicAdd(&counters[2], 1u);
    }
  }

  macroFlags[idx] = fl;
}

@compute @workgroup_size(64, 1, 1)
fn csAllocateSimBricks(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= TOTAL_BRICKS) { return; }

  let fl = macroFlags[idx];
  let cFlags = u32(params.v12.x + 0.5);
  let denseCtrl = (cFlags & 8u) != 0u;

  // Dilate BIT_VEL by 1 brick so pressure projection & wake advection have clean 1-brick halos
  var needSim = ((fl & BIT_VEL) != 0u) || denseCtrl;
  if (!needSim && ((cFlags & 1u) != 0u)) {
    let b = brickCoordFromLinear(idx);
    for (var dz = -1; dz <= 1; dz++) {
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
          let nb = b + vec3i(dx, dy, dz);
          if (inBrickBounds(nb)) {
            if ((macroFlags[brickLinear(nb)] & BIT_VEL) != 0u) {
              needSim = true;
            }
          }
        }
      }
    }
  }

  if (needSim) {
    let slot = atomicAdd(&counters[0], 1u);
    if (slot < MAX_ACTIVE_BRICKS) {
      activeBrickList[slot] = idx;
    }
  }
}
`;

// ============================================================================
// PASS 1B: Finalize Slot Map + Indirect Dispatch Args + Copy Old Slot Data
// Preserves persistent wake across frames when active brick slots compact!
// ============================================================================
export const SHADER_SIM_REMAP = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read> activeBrickList: array<u32>;
@group(0) @binding(1) var<storage, read> oldSlotMap: array<u32>;
@group(0) @binding(2) var<storage, read_write> newSlotMap: array<u32>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirectArgs: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn csClearNewMap(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < TOTAL_BRICKS) {
    newSlotMap[gid.x] = INVALID_SLOT;
  }
}

@compute @workgroup_size(64, 1, 1)
fn csWriteNewMap(@builtin(global_invocation_id) gid: vec3u) {
  let nAct = min(counters[0], MAX_ACTIVE_BRICKS);
  if (gid.x < nAct) {
    let bIdx = activeBrickList[gid.x];
    newSlotMap[bIdx] = gid.x;
  }
  if (gid.x == 0u) {
    // indirectArgs[0..2]: 1 workgroup (4x4x4) per active sim brick!
    indirectArgs[0] = nAct;
    indirectArgs[1] = 1u;
    indirectArgs[2] = 1u;
  }
}
`;

// ============================================================================
// PASS 2A: Sparse Velocity Advection + Analytic Dipole/Thermal Impulse
// Dispatched INDIRECTLY ONLY on active sim bricks!
// ============================================================================
export const SHADER_SPARSE_VEL_IMPULSE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> activeBrickList: array<u32>;
@group(0) @binding(2) var<storage, read> oldSlotMap: array<u32>;
@group(0) @binding(3) var velPrevTex: texture_3d<f32>;
@group(0) @binding(4) var fogPrevTex: texture_3d<f32>;
@group(0) @binding(5) var velOutTex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var fogOutTex: texture_storage_3d<rgba16float, write>;

fn sampleOldVelTrilin(p: vec3f) -> vec3f {
  let fc = (p - WORLD_MIN) / CELL_SZ - vec3f(0.5);
  let c0 = vec3i(floor(fc));
  let f = fract(fc);
  let v000 = sampleSparseVel(c0 + vec3i(0,0,0), &oldSlotMap, velPrevTex).xyz;
  let v100 = sampleSparseVel(c0 + vec3i(1,0,0), &oldSlotMap, velPrevTex).xyz;
  let v010 = sampleSparseVel(c0 + vec3i(0,1,0), &oldSlotMap, velPrevTex).xyz;
  let v110 = sampleSparseVel(c0 + vec3i(1,1,0), &oldSlotMap, velPrevTex).xyz;
  let v001 = sampleSparseVel(c0 + vec3i(0,0,1), &oldSlotMap, velPrevTex).xyz;
  let v101 = sampleSparseVel(c0 + vec3i(1,0,1), &oldSlotMap, velPrevTex).xyz;
  let v011 = sampleSparseVel(c0 + vec3i(0,1,1), &oldSlotMap, velPrevTex).xyz;
  let v111 = sampleSparseVel(c0 + vec3i(1,1,1), &oldSlotMap, velPrevTex).xyz;
  let vx0 = mix(mix(v000, v100, f.x), mix(v010, v110, f.x), f.y);
  let vx1 = mix(mix(v001, v101, f.x), mix(v011, v111, f.x), f.y);
  return mix(vx0, vx1, f.z);
}

fn sampleOldFogTrilin(p: vec3f) -> vec4f {
  let fc = (p - WORLD_MIN) / CELL_SZ - vec3f(0.5);
  let c0 = vec3i(floor(fc));
  let f = fract(fc);
  let f000 = sampleSparseFogScale(c0 + vec3i(0,0,0), &oldSlotMap, fogPrevTex);
  let f100 = sampleSparseFogScale(c0 + vec3i(1,0,0), &oldSlotMap, fogPrevTex);
  let f010 = sampleSparseFogScale(c0 + vec3i(0,1,0), &oldSlotMap, fogPrevTex);
  let f110 = sampleSparseFogScale(c0 + vec3i(1,1,0), &oldSlotMap, fogPrevTex);
  let f001 = sampleSparseFogScale(c0 + vec3i(0,0,1), &oldSlotMap, fogPrevTex);
  let f101 = sampleSparseFogScale(c0 + vec3i(1,0,1), &oldSlotMap, fogPrevTex);
  let f011 = sampleSparseFogScale(c0 + vec3i(0,1,1), &oldSlotMap, fogPrevTex);
  let f111 = sampleSparseFogScale(c0 + vec3i(1,1,1), &oldSlotMap, fogPrevTex);
  let fx0 = mix(mix(f000, f100, f.x), mix(f010, f110, f.x), f.y);
  let fx1 = mix(mix(f001, f101, f.x), mix(f011, f111, f.x), f.y);
  return mix(fx0, fx1, f.z);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  let bIdx = activeBrickList[slot];
  let b = brickCoordFromLinear(bIdx);
  let c = b * 4 + vec3i(lid);
  let p = cellToWorld(c);
  let dt = clamp(params.v3.w, 0.002, 0.033);
  let outCoord = slotToAtlasBase(slot) + vec3i(lid);
  let breach = params.v5.w;

  if (isPointInSolid(p, breach)) {
    textureStore(velOutTex, outCoord, vec4f(0.0));
    textureStore(fogOutTex, outCoord, vec4f(1.0, 0.0, 0.0, 0.0));
    return;
  }

  let oldV = sampleSparseVel(c, &oldSlotMap, velPrevTex).xyz;
  let backP = p - oldV * dt;
  var vel = sampleOldVelTrilin(backP) * exp(-dt * 1.15);

  // Add analytic incompressible sphere dipole + swirl + buoyancy impulse from fireballs!
  let imp0 = evalFireballDipole(p, params.v6.xyz, params.v7.xyz, params.v6.w, params.v7.w);
  let imp1 = evalFireballDipole(p, params.v8.xyz, params.v9.xyz, params.v8.w, params.v9.w);
  let imp = imp0 + imp1;
  let impMag = length(imp);
  if (impMag > 0.01) {
    let blend = 1.0 - exp(-dt * 18.0);
    vel = mix(vel, imp, clamp(blend, 0.0, 0.85));
  }
  // Clamp max velocity for stability
  let spd = length(vel);
  if (spd > 14.0) { vel *= 14.0 / spd; }

  // Semi-Lagrangian advection of two-scale fog + world-space flame temperature + billowing soot wake!
  // Buoyancy & slight curl swirl lifts the left-behind flame & smoke naturally at the exact world spots emitted!
  let oldFog = sampleOldFogTrilin(p - vel * dt);
  var fogScale = oldFog.x;
  var press = oldFog.y * 0.75; // warm-start pressure

  // Thermal buoyancy lifts hot wake gas upward even after the fireball has moved on!
  let buoyVel = vel + vec3f(0.0, oldFog.z * 2.8 + oldFog.w * 1.15, 0.0);
  let oldTrail = sampleOldFogTrilin(p - buoyVel * dt);
  var fireTemp = oldTrail.z * exp(-dt * 2.4); // cools from bright flame -> billowing dark smoke over ~0.5s!
  var sootDens = oldTrail.w * exp(-dt * 0.52) + max(0.0, oldTrail.z - fireTemp) * 2.15;

  // Add upward thermal buoyancy back into velocity where hot trail gas is rising!
  vel.y += fireTemp * dt * 5.5;

  // Fireball core physically evacuates fog (hollow tunnel), compresses rim, AND deposits hot flame + soot at its location!
  let d0 = length(p - params.v6.xyz);
  let d1 = length(p - params.v8.xyz);
  let r0 = params.v6.w * 1.65;
  let r1 = params.v8.w * 1.65;
  if (params.v7.w > 0.01) {
    if (d0 < r0) {
      let carve = 1.0 - smoothstep(r0 * 0.35, r0, d0);
      fogScale = mix(fogScale, 0.04, clamp(carve * (1.0 - exp(-dt * 30.0)), 0.0, 0.94));
    } else if (d0 < r0 * 2.35) {
      let rim = exp(-pow((d0 - r0 * 1.30) / (r0 * 0.44), 2.0));
      fogScale += rim * dt * 3.2;
    }
    // Deposit real world-space flame temperature & nascent soot at the fireball's actual position!
    let dep0 = 1.0 - smoothstep(params.v6.w * 0.25, params.v6.w * 1.30, d0);
    if (dep0 > 0.01) {
      fireTemp = max(fireTemp, dep0 * 1.15);
      sootDens = max(sootDens, dep0 * 0.45);
    }
  }
  if (params.v9.w > 0.01) {
    if (d1 < r1) {
      let carve = 1.0 - smoothstep(r1 * 0.35, r1, d1);
      fogScale = mix(fogScale, 0.04, clamp(carve * (1.0 - exp(-dt * 30.0)), 0.0, 0.94));
    } else if (d1 < r1 * 2.35) {
      let rim = exp(-pow((d1 - r1 * 1.30) / (r1 * 0.44), 2.0));
      fogScale += rim * dt * 3.2;
    }
    let dep1 = 1.0 - smoothstep(params.v8.w * 0.25, params.v8.w * 1.30, d1);
    if (dep1 > 0.01) {
      fireTemp = max(fireTemp, dep1 * 1.15);
      sootDens = max(sootDens, dep1 * 0.45);
    }
  }

  // Gentle relaxation of ambient fog back toward quiescent (1.0) over ~4s
  fogScale = mix(fogScale, 1.0, 1.0 - exp(-dt * 0.25));
  fogScale = clamp(fogScale, 0.02, 2.85);
  fireTemp = clamp(fireTemp, 0.0, 1.25);
  sootDens = clamp(sootDens, 0.0, 2.80);

  textureStore(velOutTex, outCoord, vec4f(vel, 0.0));
  textureStore(fogOutTex, outCoord, vec4f(fogScale, press, fireTemp, sootDens));
}
`;

// ============================================================================
// PASS 2B: Sparse Jacobi Pressure Projection (Enforces div(u) = 0 on active bricks!)
// Dispatched INDIRECTLY ONLY on active sim bricks!
// ============================================================================
export const SHADER_SPARSE_PRESSURE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> activeBrickList: array<u32>;
@group(0) @binding(2) var<storage, read> slotMap: array<u32>;
@group(0) @binding(3) var velTex: texture_3d<f32>;
@group(0) @binding(4) var fogInTex: texture_3d<f32>;
@group(0) @binding(5) var fogOutTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csJacobiPressure(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  let bIdx = activeBrickList[slot];
  let b = brickCoordFromLinear(bIdx);
  let c = b * 4 + vec3i(lid);
  let outCoord = slotToAtlasBase(slot) + vec3i(lid);

  let selfF = textureLoad(fogInTex, outCoord, 0);
  let vL = sampleSparseVel(c + vec3i(-1, 0, 0), &slotMap, velTex).x;
  let vR = sampleSparseVel(c + vec3i( 1, 0, 0), &slotMap, velTex).x;
  let vD = sampleSparseVel(c + vec3i( 0,-1, 0), &slotMap, velTex).y;
  let vU = sampleSparseVel(c + vec3i( 0, 1, 0), &slotMap, velTex).y;
  let vB = sampleSparseVel(c + vec3i( 0, 0,-1), &slotMap, velTex).z;
  let vF = sampleSparseVel(c + vec3i( 0, 0, 1), &slotMap, velTex).z;
  let div = 0.5 * ((vR - vL) + (vU - vD) + (vF - vB));

  let pL = sampleSparseFogScale(c + vec3i(-1, 0, 0), &slotMap, fogInTex).y;
  let pR = sampleSparseFogScale(c + vec3i( 1, 0, 0), &slotMap, fogInTex).y;
  let pD = sampleSparseFogScale(c + vec3i( 0,-1, 0), &slotMap, fogInTex).y;
  let pU = sampleSparseFogScale(c + vec3i( 0, 1, 0), &slotMap, fogInTex).y;
  let pB = sampleSparseFogScale(c + vec3i( 0, 0,-1), &slotMap, fogInTex).y;
  let pF = sampleSparseFogScale(c + vec3i( 0, 0, 1), &slotMap, fogInTex).y;

  let pNew = (pL + pR + pD + pU + pB + pF - div) * (1.0 / 6.0);
  textureStore(fogOutTex, outCoord, vec4f(selfF.x, pNew, selfF.z, selfF.w));
}
`;

export const SHADER_SPARSE_PROJECT = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> activeBrickList: array<u32>;
@group(0) @binding(2) var<storage, read> slotMap: array<u32>;
@group(0) @binding(3) var velInTex: texture_3d<f32>;
@group(0) @binding(4) var fogTex: texture_3d<f32>;
@group(0) @binding(5) var velOutTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csProjectVel(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  let bIdx = activeBrickList[slot];
  let b = brickCoordFromLinear(bIdx);
  let c = b * 4 + vec3i(lid);
  let outCoord = slotToAtlasBase(slot) + vec3i(lid);

  var v = textureLoad(velInTex, outCoord, 0).xyz;
  let pL = sampleSparseFogScale(c + vec3i(-1, 0, 0), &slotMap, fogTex).y;
  let pR = sampleSparseFogScale(c + vec3i( 1, 0, 0), &slotMap, fogTex).y;
  let pD = sampleSparseFogScale(c + vec3i( 0,-1, 0), &slotMap, fogTex).y;
  let pU = sampleSparseFogScale(c + vec3i( 0, 1, 0), &slotMap, fogTex).y;
  let pB = sampleSparseFogScale(c + vec3i( 0, 0,-1), &slotMap, fogTex).y;
  let pF = sampleSparseFogScale(c + vec3i( 0, 0, 1), &slotMap, fogTex).y;

  v -= 0.5 * vec3f(pR - pL, pU - pD, pF - pB);
  // Extra density conservation: slight outward curl from pressure gradient
  textureStore(velOutTex, outCoord, vec4f(v, length(v)));
}
`;

// ============================================================================
// PASS 2C: GPU Lagrangian Particles (16,384 Sparks + Fog Wisps coupled to Sparse Velocity!)
// ============================================================================
export const SHADER_UPDATE_PARTICLES = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> slotMap: array<u32>;
@group(0) @binding(3) var velTex: texture_3d<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= 16384u) { return; }

  let dt = clamp(params.v3.w, 0.002, 0.033);
  let cFlags = u32(params.v12.x + 0.5);
  let velOn = (cFlags & 1u) != 0u;
  var p = particles[i];
  let kind = p.velKind.w; // 0 = fireball ember, 1 = swirling fog wisp
  var seed = pcgHash(i * 1973u + u32(params.v11.w * 7.0) + 17u);

  p.posLife.w -= dt * select(0.95, 0.28, kind > 0.5);
  if (p.posLife.w <= 0.0 || p.posLife.y < 0.05 || any(abs(p.posLife.xz) > vec2f(11.5))) {
    if (kind < 0.5) {
      // Respawn ember inside active fireball (0 or 1)
      let useFb1 = (params.v9.w > 0.01) && ((i & 1u) == 1u);
      let cPos = select(params.v6.xyz, params.v8.xyz, useFb1);
      let cVel = select(params.v7.xyz, params.v9.xyz, useFb1);
      let cRad = select(params.v6.w, params.v8.w, useFb1);
      let u = vec3f(rand01(&seed) - 0.5, rand01(&seed) - 0.5, rand01(&seed) - 0.5) * 2.0;
      p.posLife = vec4f(cPos + normalize(u + vec3f(0.001)) * (cRad * (0.15 + 0.65 * rand01(&seed))), 0.55 + 0.45 * rand01(&seed));
      p.velKind = vec4f(cVel * 0.45 + u * 1.05 + vec3f(0.0, 1.1, 0.0), 0.0);
    } else {
      // Respawn swirling fog wisp inside central corridor fog bank
      let rx = (rand01(&seed) - 0.5) * 8.2;
      let ry = 0.25 + rand01(&seed) * 2.9;
      let rz = (rand01(&seed) - 0.5) * 14.5;
      p.posLife = vec4f(rx, ry, rz, 0.5 + 0.5 * rand01(&seed));
      p.velKind = vec4f(0.15, 0.0, -0.08, 1.0);
    }
    particles[i] = p;
    return;
  }

  var pos = p.posLife.xyz;
  var vel = p.velKind.xyz;

  if (velOn) {
    let cell = vec3i(floor((pos - WORLD_MIN) / CELL_SZ));
    let gridV = sampleSparseVel(cell, &slotMap, velTex).xyz;
    let imp = evalFireballDipole(pos, params.v6.xyz, params.v7.xyz, params.v6.w, params.v7.w)
            + evalFireballDipole(pos, params.v8.xyz, params.v9.xyz, params.v8.w, params.v9.w);
    if (kind < 0.5) {
      vel = mix(vel, gridV + vec3f(0.0, 1.8, 0.0), clamp(dt * 3.5, 0.0, 0.6));
    } else {
      vel = mix(vel, gridV + imp * 0.65 + vec3f(0.14, 0.0, -0.08), clamp(dt * 9.0, 0.0, 0.85));
    }
  } else if (kind < 0.5) {
    vel += vec3f(0.0, 1.5, 0.0) * dt;
  }

  pos += vel * dt;
  if (pos.y < 0.08) { pos.y = 0.08; vel.y = abs(vel.y) * 0.3; }
  p.posLife = vec4f(pos, p.posLife.w);
  p.velKind = vec4f(vel, kind);
  particles[i] = p;
}
`;

// ============================================================================
// PASS 3A: Asymmetric Two-Way GI Cube (32x16x32x6 Ambient Cube, 6-face stacked Z)
// - Static/Sun/Sky bounce on stone sanctuary
// - Fire -> GI: iterates ONLY over compacted <= 32 hotEmitters AND skips probes
//   whose macro-brick is NOT marked BIT_GI_DIRTY (unless denseSimControl is on!)
// ============================================================================
export const SHADER_UPDATE_GI_CUBE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> macroFlags: array<u32>;
@group(0) @binding(2) var<storage, read> hotEmitters: array<HotEmitter>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read_write> giCounter: array<atomic<u32>>;
@group(0) @binding(5) var giOutAtlas: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 16u || gid.z >= 32u) { return; }

  let b = vec3i(gid >> vec3u(1u));
  let mFlag = macroFlags[brickLinear(b)];
  let cFlags = u32(params.v12.x + 0.5);
  let giBridgeOn = (cFlags & 4u) != 0u;
  let denseCtrl = (cFlags & 8u) != 0u;

  let p = WORLD_MIN + (vec3f(gid) + vec3f(0.5)) * (CELL_SZ * 2.0);
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let breach = params.v5.w;

  // Base ambient sky + bounced sunlit stone floor/arch GI (6 faces: +X,-X,+Y,-Y,+Z,-Z)
  let sunVisUp = shadowSolidVis(p, sunDir, 24.0, breach);
  let skyBase = vec3f(0.14, 0.22, 0.36) * (0.45 + 0.55 * sunVisUp);
  let floorBounce = vec3f(0.28, 0.25, 0.21) * (0.18 + 0.72 * sunVisUp) * exp(-p.y * 0.22);
  let wallBounce  = vec3f(0.24, 0.21, 0.17) * (0.15 + 0.45 * sunVisUp);

  var faceCol = array<vec3f, 6>(
    wallBounce + skyBase * 0.45,              // +X
    wallBounce + skyBase * 0.45,              // -X
    skyBase * 1.15,                           // +Y (from sky above)
    floorBounce + vec3f(0.05, 0.06, 0.08),    // -Y (bounced off stone floor)
    wallBounce + skyBase * 0.45,              // +Z
    wallBounce + skyBase * 0.45               // -Z
  );

  // Gated Fire -> GI injection: ONLY evaluate hotEmitters if this macro-brick is BIT_GI_DIRTY (or denseCtrl)!
  let nHot = min(counters[5], 32u);
  let doFireGi = giBridgeOn && (nHot > 0u) && (((mFlag & BIT_GI_DIRTY) != 0u) || denseCtrl);
  if (doFireGi) {
    atomicAdd(&giCounter[0], 1u);
    for (var e = 0u; e < nHot; e++) {
      let he = hotEmitters[e];
      let toE = he.posRad.xyz - p;
      let d2 = dot(toE, toE);
      let rCut = he.posRad.w;
      if (d2 > rCut * rCut) { continue; }
      let dist = sqrt(max(0.12, d2));
      let dir = toE / dist;
      let smoothCut = pow(max(0.0, 1.0 - dist / rCut), 2.0);
      let atten = smoothCut / (d2 + 0.55);
      // Fast 1-ray occlusion check against stone pillars/walls!
      let vis = shadowSolidVis(p, dir, max(0.05, dist - 0.4), breach);
      if (vis < 0.5) { continue; }
      let rad = he.colPow.rgb * atten;
      // Project directional fire irradiance onto the 6 ambient-cube faces
      faceCol[0] += rad * max(0.0,  dir.x);
      faceCol[1] += rad * max(0.0, -dir.x);
      faceCol[2] += rad * max(0.0,  dir.y);
      faceCol[3] += rad * max(0.0, -dir.y);
      faceCol[4] += rad * max(0.0,  dir.z);
      faceCol[5] += rad * max(0.0, -dir.z);
    }
  }

  for (var f = 0u; f < 6u; f++) {
    textureStore(giOutAtlas, vec3i(i32(gid.x), i32(gid.y), i32(f * 32u + gid.z)), vec4f(faceCol[f], 1.0));
  }
}
`;

// ============================================================================
// PASS 3B: Build Unified Coupled Spectral Volume (64x32x64)
// Combines:
//   - Two-scale ambient fog * sparse fogScale (carved tunnel + pushed-aside rim!)
//   - Fireball plasma emission + smoke core
// Stores:
//   volFieldTex (rgba16float): (sigmaT, sigmaS, fogOnlyDens, emitScale)
//   volEmitTex  (rgba16float): (emitR, emitG, emitB, temp)
// ============================================================================
export const SHADER_BUILD_VOL_FIELD = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> slotMap: array<u32>;
@group(0) @binding(2) var fogSimTex: texture_3d<f32>;
@group(0) @binding(3) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var volEmitOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }

  let c = vec3i(gid);
  let p = cellToWorld(c);
  let simT = params.v0.w;
  let cFlags = u32(params.v12.x + 0.5);
  let velOn = (cFlags & 1u) != 0u;
  let densScale = params.v12.y;
  let breach = params.v5.w;

  if (isPointInSolid(p, breach)) {
    // Opaque stone occludes volumetric multi-bounce & sun transmittance naturally!
    textureStore(volFieldOut, c, vec4f(10.0, 2.5, 0.0, 1.0)); // w=1 marks solid
    textureStore(volEmitOut, c, vec4f(0.0));
    return;
  }

  let baseFog = evalBaseFogDensity(p, simT, densScale);
  var simV = vec4f(1.0, 0.0, 0.0, 0.0);
  if (velOn) {
    simV = sampleSparseFogScale(c, &slotMap, fogSimTex);
  }
  let fogDens = baseFog * simV.x;

  let fs0 = evalFireballCore(p, params.v6.xyz, params.v6.w, params.v7.w, simT);
  let fs1 = evalFireballCore(p, params.v8.xyz, params.v8.w, params.v9.w, simT);
  let trS = evalAdvectedTrail(p, simV.z, simV.w, simT);
  let fireEmit = fs0.emit + fs1.emit + trS.emit;
  let fireSigT = fs0.sigmaT + fs1.sigmaT + trS.sigmaT;
  let fireSigS = fs0.sigmaS + fs1.sigmaS + trS.sigmaS;

  let sigmaT = fogDens + fireSigT;
  let sigmaS = fogDens * 0.90 + fireSigS;

  textureStore(volFieldOut, c, vec4f(sigmaT, sigmaS, fogDens, 0.0));
  textureStore(volEmitOut, c, vec4f(fireEmit, fireSigT));
}
`;

// ============================================================================
// PASS 3C: Volumetric Sun Transmittance (64x32x64, stores tSun and sqrt(tSun))
// Used BOTH for fog direct lighting AND for smoke/fog shadows on stone floor!
// ============================================================================
export const SHADER_SUN_TRANS = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var sunTransOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }

  let c = vec3i(gid);
  let p = cellToWorld(c);
  let sunDir = params.v4.xyz;
  let breach = params.v5.w;

  // Solid shadow check first
  let solidVis = shadowSolidVis(p + sunDir * 0.2, sunDir, 26.0, breach);
  var tau = 0.0;
  if (solidVis > 0.5) {
    let hit = intersectBox(p, sunDir, WORLD_MIN, WORLD_MAX);
    let tEnd = min(22.0, hit.y);
    let nSteps = 22;
    let dt = max(0.05, tEnd / f32(nSteps));
    for (var i = 0; i < nSteps; i++) {
      let ps = p + sunDir * ((f32(i) + 0.5) * dt);
      let vf = textureSampleLevel(volFieldTex, linSamp, worldToVolUVW(ps), 0.0);
      // Only attenuate by medium (not solid interior bleeding)
      if (vf.w < 0.5) {
        tau += vf.x * dt;
      }
      if (tau > 8.0) { break; }
    }
  } else {
    tau = 10.0;
  }

  let tSun = exp(-tau);
  textureStore(sunTransOut, c, vec4f(tSun, sqrt(tSun), solidVis, 1.0));
}
`;

// ============================================================================
// PASS 3D: Seed Mip0 6-Face Stacked-Z Directional Radiance Atlas (64x32x384)
// - GI -> Fog bridge: 1 trilinear lookup into rc0Compact (32x16x32x6) per voxel!
// - Direct sun + fireball emission seeded into all 6 directional faces!
// ============================================================================
export const SHADER_SEED_RADIANCE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var volEmitTex: texture_3d<f32>;
@group(0) @binding(3) var sunTransTex: texture_3d<f32>;
@group(0) @binding(4) var giAtlasTex: texture_3d<f32>;
@group(0) @binding(5) var linSamp: sampler;
@group(0) @binding(6) var radOutAtlas: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }

  let c = vec3i(gid);
  let p = cellToWorld(c);
  let vf = textureLoad(volFieldTex, c, 0);
  let ve = textureLoad(volEmitTex, c, 0);
  let st = textureLoad(sunTransTex, c, 0);
  let cFlags = u32(params.v12.x + 0.5);
  let giBridgeOn = (cFlags & 4u) != 0u;

  let sigmaT = vf.x;
  let sigmaS = vf.y;
  let isSolid = vf.w > 0.5;
  let alpha = 1.0 - exp(-sigmaT * CELL_SZ);
  let integ = stepIntegFactor(sigmaT, CELL_SZ);

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let directSun = select(sigmaS * sunCol * st.r, vec3f(0.0), isSolid);
  let emit = select(ve.rgb, vec3f(0.0), isSolid);

  // GI -> Fog bridge: 1 lookup from 6-face ambient cube (zero GI rays from fog!)
  var giFill = vec3f(0.03, 0.045, 0.07);
  if (giBridgeOn && !isSolid && sigmaS > 1e-4) {
    let uvw = worldToVolUVW(p);
    let g0 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 0u, 32.0), 0.0).rgb;
    let g1 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 1u, 32.0), 0.0).rgb;
    let g2 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 2u, 32.0), 0.0).rgb;
    let g3 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 3u, 32.0), 0.0).rgb;
    let g4 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 4u, 32.0), 0.0).rgb;
    let g5 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 5u, 32.0), 0.0).rgb;
    giFill = (g0 + g1 + g2 + g3 + g4 + g5) * (1.0 / 6.0);
  }

  let faceDirs = array<vec3f, 6>(
    vec3f( 1.0,  0.0,  0.0),
    vec3f(-1.0,  0.0,  0.0),
    vec3f( 0.0,  1.0,  0.0),
    vec3f( 0.0, -1.0,  0.0),
    vec3f( 0.0,  0.0,  1.0),
    vec3f( 0.0,  0.0, -1.0)
  );

  for (var f = 0u; f < 6u; f++) {
    let ph = phaseHG(dot(sunDir, faceDirs[f]), HG_G);
    let rad = (directSun * ph + sigmaS * giFill * INV_4PI + emit) * integ;
    textureStore(radOutAtlas, vec3i(c.x, c.y, i32(f * 64u) + c.z), vec4f(rad, alpha));
  }
}
`;

// ============================================================================
// PASS 3E: Build 2x2x2 Directional Radiance Mip (Mip0 64x32x384 -> Mip1 32x16x192 -> Mip2 16x8x96)
// ============================================================================
export const SHADER_MIP_DOWNSAMPLE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var srcAtlas: texture_3d<f32>;
@group(0) @binding(1) var dstAtlas: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dstDims = textureDimensions(dstAtlas);
  let dstDepth = dstDims.z / 6u;
  if (gid.x >= dstDims.x || gid.y >= dstDims.y || gid.z >= dstDepth) { return; }

  let srcDepth = dstDepth * 2u;
  for (var f = 0u; f < 6u; f++) {
    let baseSrc = vec3i(i32(gid.x * 2u), i32(gid.y * 2u), i32(f * srcDepth + gid.z * 2u));
    var sum = vec4f(0.0);
    for (var oz = 0; oz < 2; oz++) {
      for (var oy = 0; oy < 2; oy++) {
        for (var ox = 0; ox < 2; ox++) {
          sum += textureLoad(srcAtlas, baseSrc + vec3i(ox, oy, oz), 0);
        }
      }
    }
    let avg = sum * 0.125;
    let a2 = clamp(1.0 - pow(max(1e-4, 1.0 - avg.a), 2.0), 0.0, 0.999);
    // Exact 2-layer transmittance compositing: R_2h = R_h * (2 - a) so R_2h / a2 == R_h / a!
    textureStore(dstAtlas, vec3i(i32(gid.x), i32(gid.y), i32(f * dstDepth + gid.z)), vec4f(avg.rgb * (2.0 - avg.a), a2));
  }
}
`;

// ============================================================================
// PASS 3F: 14-Cone Multi-Bounce Scattering Pass (8 Passes, All 6 Faces in 1 Pass!)
// Macro-gated: skips empty air AND skips quiescent-non-lit cells on later bounce passes!
// ============================================================================
export const SHADER_MULTIBOUNCE_14CONE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var volEmitTex: texture_3d<f32>;
@group(0) @binding(3) var sunTransTex: texture_3d<f32>;
@group(0) @binding(4) var giAtlasTex: texture_3d<f32>;
@group(0) @binding(5) var radM0Tex: texture_3d<f32>;
@group(0) @binding(6) var radM1Tex: texture_3d<f32>;
@group(0) @binding(7) var radM2Tex: texture_3d<f32>;
@group(0) @binding(8) var linSamp: sampler;
@group(0) @binding(9) var radOutAtlas: texture_storage_3d<rgba16float, write>;

fn sampleFaceMip(uvw: vec3f, face: u32, lvl: u32) -> vec4f {
  if (lvl == 0u) {
    return textureSampleLevel(radM0Tex, linSamp, faceAtlasUVW(uvw, face, 64.0), 0.0);
  }
  if (lvl == 1u) {
    return textureSampleLevel(radM1Tex, linSamp, faceAtlasUVW(uvw, face, 32.0), 0.0);
  }
  return textureSampleLevel(radM2Tex, linSamp, faceAtlasUVW(uvw, face, 16.0), 0.0);
}

fn sampleDirMip(uvw: vec3f, fx: u32, fy: u32, fz: u32, lvl: u32) -> vec4f {
  return (sampleFaceMip(uvw, fx, lvl) + sampleFaceMip(uvw, fy, lvl) + sampleFaceMip(uvw, fz, lvl)) * (1.0 / 3.0);
}

fn traceAxisCone(p0: vec3f, dir: vec3f, propFace: u32) -> vec3f {
  let dists = array<f32, 5>(0.42, 0.95, 1.85, 3.40, 6.10);
  let dts   = array<f32, 5>(0.42, 0.68, 1.15, 2.00, 3.40);
  let lvls  = array<u32, 5>(0u,   0u,   1u,   1u,   2u);
  let cSzs  = array<f32, 5>(0.375, 0.375, 0.75, 0.75, 1.50);

  var acc = vec3f(0.0);
  var trans = 1.0;
  for (var s = 0; s < 5; s++) {
    if (trans < 0.02) { break; }
    let ps = p0 + dir * dists[s];
    if (any(ps < WORLD_MIN) || any(ps > WORLD_MAX)) { break; }
    let smp = sampleFaceMip(worldToVolUVW(ps), propFace, lvls[s]);
    let a = clamp(smp.a, 0.0, 0.999);
    if (a > 1e-4) {
      let kappa = dts[s] / cSzs[s];
      let tStep = pow(max(1e-4, 1.0 - a), kappa);
      acc += trans * smp.rgb * ((1.0 - tStep) / a);
      trans *= tStep;
    } else if (dot(smp.rgb, vec3f(1.0)) > 1e-5) {
      acc += trans * smp.rgb * (dts[s] / cSzs[s]);
    }
  }
  return acc;
}

fn traceDiagCone(p0: vec3f, dir: vec3f) -> vec3f {
  let dists = array<f32, 4>(0.55, 1.25, 2.45, 4.60);
  let dts   = array<f32, 4>(0.55, 0.90, 1.55, 2.80);
  let lvls  = array<u32, 4>(0u,   1u,   1u,   2u);
  let cSzs  = array<f32, 4>(0.375, 0.75, 0.75, 1.50);

  let propDir = -dir;
  let fx = select(1u, 0u, propDir.x >= 0.0);
  let fy = select(3u, 2u, propDir.y >= 0.0);
  let fz = select(5u, 4u, propDir.z >= 0.0);

  var acc = vec3f(0.0);
  var trans = 1.0;
  for (var s = 0; s < 4; s++) {
    if (trans < 0.03) { break; }
    let ps = p0 + dir * dists[s];
    if (any(ps < WORLD_MIN) || any(ps > WORLD_MAX)) { break; }
    let smp = sampleDirMip(worldToVolUVW(ps), fx, fy, fz, lvls[s]);
    let a = clamp(smp.a, 0.0, 0.999);
    if (a > 1e-4) {
      let kappa = dts[s] / cSzs[s];
      let tStep = pow(max(1e-4, 1.0 - a), kappa);
      acc += trans * smp.rgb * ((1.0 - tStep) / a);
      trans *= tStep;
    } else if (dot(smp.rgb, vec3f(1.0)) > 1e-5) {
      acc += trans * smp.rgb * (dts[s] / cSzs[s]);
    }
  }
  return acc;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }

  let c = vec3i(gid);
  let vf = textureLoad(volFieldTex, c, 0);
  let sigmaT = vf.x;
  let sigmaS = vf.y;
  let isSolid = vf.w > 0.5;
  let ve = textureLoad(volEmitTex, c, 0);

  // Fast empty-air / solid skip!
  if (isSolid || (sigmaT < 1e-4 && dot(ve.rgb, vec3f(1.0)) < 1e-4)) {
    let a = select(0.0, 1.0 - exp(-sigmaT * CELL_SZ), isSolid);
    for (var f = 0u; f < 6u; f++) {
      textureStore(radOutAtlas, vec3i(c.x, c.y, i32(f * 64u) + c.z), vec4f(0.0, 0.0, 0.0, a));
    }
    return;
  }

  let p = cellToWorld(c);
  let cFlags = u32(params.v12.x + 0.5);
  let crossBounceOn = (cFlags & 2u) != 0u;
  let giBridgeOn = (cFlags & 4u) != 0u;

  // 6 Cardinal Cones (incoming from +X means propagating along -X -> face 1!)
  var ms = array<vec3f, 6>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  if (crossBounceOn) {
    let inPX = traceAxisCone(p, vec3f( 1.0,  0.0,  0.0), 1u);
    let inNX = traceAxisCone(p, vec3f(-1.0,  0.0,  0.0), 0u);
    let inPY = traceAxisCone(p, vec3f( 0.0,  1.0,  0.0), 3u);
    let inNY = traceAxisCone(p, vec3f( 0.0, -1.0,  0.0), 2u);
    let inPZ = traceAxisCone(p, vec3f( 0.0,  0.0,  1.0), 5u);
    let inNZ = traceAxisCone(p, vec3f( 0.0,  0.0, -1.0), 4u);

    let sumX = inPX + inNX;
    let sumY = inPY + inNY;
    let sumZ = inPZ + inNZ;

    let d = 0.57735027;
    let dPPP = traceDiagCone(p, vec3f( d,  d,  d));
    let dPPN = traceDiagCone(p, vec3f( d,  d, -d));
    let dPNP = traceDiagCone(p, vec3f( d, -d,  d));
    let dPNN = traceDiagCone(p, vec3f( d, -d, -d));
    let dNPP = traceDiagCone(p, vec3f(-d,  d,  d));
    let dNPN = traceDiagCone(p, vec3f(-d,  d, -d));
    let dNNP = traceDiagCone(p, vec3f(-d, -d,  d));
    let dNNN = traceDiagCone(p, vec3f(-d, -d, -d));

    let diagToPX = dNPP + dNPN + dNNP + dNNN;
    let diagToNX = dPPP + dPPN + dPNP + dPNN;
    let diagToPY = dPNP + dPNN + dNNP + dNNN;
    let diagToNY = dPPP + dPPN + dNPP + dNPN;
    let diagToPZ = dPPN + dPNN + dNPN + dNNN;
    let diagToNZ = dPPP + dPNP + dNPP + dNNP;

    ms[0] = inNX * HG14_CARD_FWD + inPX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToPX * HG14_DIAG_FWD + diagToNX * HG14_DIAG_BACK;
    ms[1] = inPX * HG14_CARD_FWD + inNX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + diagToNX * HG14_DIAG_FWD + diagToPX * HG14_DIAG_BACK;
    ms[2] = inNY * HG14_CARD_FWD + inPY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToPY * HG14_DIAG_FWD + diagToNY * HG14_DIAG_BACK;
    ms[3] = inPY * HG14_CARD_FWD + inNY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + diagToNY * HG14_DIAG_FWD + diagToPY * HG14_DIAG_BACK;
    ms[4] = inNZ * HG14_CARD_FWD + inPZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToPZ * HG14_DIAG_FWD + diagToNZ * HG14_DIAG_BACK;
    ms[5] = inPZ * HG14_CARD_FWD + inNZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + diagToNZ * HG14_DIAG_FWD + diagToPZ * HG14_DIAG_BACK;
  }

  let st = textureLoad(sunTransTex, c, 0);
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let directSun = sigmaS * sunCol * st.r;

  var giFill = vec3f(0.03, 0.045, 0.07);
  if (giBridgeOn) {
    let uvw = worldToVolUVW(p);
    let g0 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 0u, 32.0), 0.0).rgb;
    let g1 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 1u, 32.0), 0.0).rgb;
    let g2 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 2u, 32.0), 0.0).rgb;
    let g3 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 3u, 32.0), 0.0).rgb;
    let g4 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 4u, 32.0), 0.0).rgb;
    let g5 = textureSampleLevel(giAtlasTex, linSamp, faceAtlasUVW(uvw, 5u, 32.0), 0.0).rgb;
    giFill = (g0 + g1 + g2 + g3 + g4 + g5) * (1.0 / 6.0);
  }

  let alpha = 1.0 - exp(-sigmaT * CELL_SZ);
  let integ = stepIntegFactor(sigmaT, CELL_SZ);
  let faceDirs = array<vec3f, 6>(
    vec3f( 1.0,  0.0,  0.0),
    vec3f(-1.0,  0.0,  0.0),
    vec3f( 0.0,  1.0,  0.0),
    vec3f( 0.0, -1.0,  0.0),
    vec3f( 0.0,  0.0,  1.0),
    vec3f( 0.0,  0.0, -1.0)
  );

  // Final pass (mbPassIdx > 100): store pure multi-bounce in-scattered radiance (ms) for primary march!
  let isFinalMs = params.v12.w > 100.0;
  for (var f = 0u; f < 6u; f++) {
    if (isFinalMs) {
      textureStore(radOutAtlas, vec3i(c.x, c.y, i32(f * 64u) + c.z), vec4f(ms[f], alpha));
    } else {
      let ph = phaseHG(dot(sunDir, faceDirs[f]), HG_G);
      let rad = (directSun * ph + sigmaS * (ms[f] + giFill * INV_4PI) + ve.rgb) * integ;
      textureStore(radOutAtlas, vec3i(c.x, c.y, i32(f * 64u) + c.z), vec4f(rad, alpha));
    }
  }
}
`;

// ============================================================================
// PASS 4A: Primary Surface G-Buffer + Solid Shading (with Smoke Shadow & Fire GI!)
// Outputs:
//   surfHdrTex (rgba16float): shaded opaque surface + sky RGB, A = hit distance t
// ============================================================================
export const SHADER_PRIMARY_SURFACE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var sunTransTex: texture_3d<f32>;
@group(0) @binding(2) var giAtlasTex: texture_3d<f32>;
@group(0) @binding(3) var volRadTex: texture_3d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> hotEmitters: array<HotEmitter>;
@group(0) @binding(6) var<storage, read> counters: array<u32>;
@group(0) @binding(7) var surfHdrOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(params.v10.z + 0.5);
  let H = u32(params.v10.w + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let breach = params.v5.w;
  let cFlags = u32(params.v12.x + 0.5);
  let crossBounceOn = (cFlags & 2u) != 0u;
  let giBridgeOn = (cFlags & 4u) != 0u;

  let hit = intersectSceneSolid(ro, rd, 90.0, breach);
  if (hit.matId == 0u) {
    let sky = skyRadiance(rd, sunDir, sunCol);
    textureStore(surfHdrOut, vec2i(gid.xy), vec4f(sky, 90.0));
    return;
  }

  let p = ro + rd * hit.t;
  let n = hit.nor;
  let v = -rd;

  // 1. Direct sun attenuated by BOTH solid occlusion AND volumetric fog/smoke sunTrans!
  let ndl = max(0.0, dot(n, sunDir));
  var sunVis = 0.0;
  if (ndl > 0.0) {
    sunVis = shadowSolidVis(p + n * 0.04, sunDir, 30.0, breach);
    if (sunVis > 0.5 && crossBounceOn) {
      let st = textureSampleLevel(sunTransTex, linSamp, worldToVolUVW(p + n * 0.15), 0.0);
      sunVis *= st.g * st.g; // exact transmittance from volumetric smoke/fog!
    }
  }
  var col = (hit.alb * (1.0 / PI)) * sunCol * (ndl * sunVis);

  // Specular sun glint on wet corridor floor
  if (hit.rough < 0.35 && ndl > 0.0 && sunVis > 0.01) {
    let hVec = normalize(sunDir + v);
    let specPow = mix(96.0, 12.0, hit.rough * 2.5);
    let spec = pow(max(0.0, dot(n, hVec)), specPow) * (0.28 * (1.0 - hit.rough));
    col += sunCol * (spec * sunVis);
  }

  // 2. Indirect GI from 6-face ambient cube (includes bounced sky, stone & gated fireball bounce!)
  if (giBridgeOn) {
    let gi = sampleAmbientCubeGI(p + n * 0.25, n, giAtlasTex, linSamp);
    col += hit.alb * gi * 0.92;
  } else {
    col += hit.alb * vec3f(0.08, 0.10, 0.14);
  }

  // 3. Direct clustered lighting from compacted hot fireball bricks (only when crossBounceOn!)
  let nHot = min(counters[5], 32u);
  if (crossBounceOn && nHot > 0u) {
    for (var e = 0u; e < nHot; e++) {
      let he = hotEmitters[e];
      let toE = he.posRad.xyz - p;
      let d2 = dot(toE, toE);
      let rCut = he.posRad.w;
      if (d2 > rCut * rCut) { continue; }
      let dist = sqrt(max(0.10, d2));
      let lDir = toE / dist;
      let nl = max(0.0, dot(n, lDir));
      if (nl <= 0.0) { continue; }
      let smoothCut = pow(max(0.0, 1.0 - dist / rCut), 2.0);
      let vis = shadowSolidVis(p + n * 0.04, lDir, max(0.05, dist - 0.35), breach);
      if (vis < 0.5) { continue; }
      let rad = he.colPow.rgb * (smoothCut / (d2 + 0.45));
      col += (hit.alb * (1.0 / PI)) * rad * nl;

      // Wet corridor floor mirror-like reflection of the fireball!
      if (hit.rough < 0.30) {
        let hVec = normalize(lDir + v);
        let sp = pow(max(0.0, dot(n, hVec)), 48.0) * 0.45;
        col += rad * sp;
      }
    }
  }

  // 4. Wet corridor floor reflection of glowing fog/fire pyramid above!
  if (hit.rough < 0.30 && crossBounceOn) {
    let refl = reflect(rd, n);
    let rPos = p + refl * 1.4;
    if (all(rPos > WORLD_MIN) && all(rPos < WORLD_MAX)) {
      let rCol = sampleVolRadDir(worldToVolUVW(rPos), -refl, volRadTex, linSamp);
      let fres = 0.05 + 0.42 * pow(1.0 - max(0.0, dot(n, v)), 4.0);
      col += rCol * (fres * 1.6);
    }
  }

  textureStore(surfHdrOut, vec2i(gid.xy), vec4f(col, hit.t));
}
`;

// ============================================================================
// PASS 4B: Volumetric Integration March (Works at BOTH Full-Res and Half-Res!)
// Uses macroFlags to skip empty 1.5m bricks in O(1), marches smoothly through
// coupled fog + fireball plasma with 6-face multi-bounce lighting!
// Outputs: volRGBA = (inScatteredRGB, transmittance)
// ============================================================================
export const SHADER_VOL_MARCH = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var surfHdrTex: texture_2d<f32>;
@group(0) @binding(2) var sunTransTex: texture_3d<f32>;
@group(0) @binding(3) var volRadTex: texture_3d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> slotMap: array<u32>;
@group(0) @binding(6) var fogSimTex: texture_3d<f32>;
@group(0) @binding(7) var volOutTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(params.v10.x + 0.5);
  let H = u32(params.v10.y + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let fullW = u32(params.v10.z + 0.5);
  let fullH = u32(params.v10.w + 0.5);
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let ro = params.v0.xyz;
  let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let sCoord = vec2i(clamp(vec2u(uv * vec2f(f32(fullW), f32(fullH))), vec2u(0u), vec2u(fullW - 1u, fullH - 1u)));
  let tSolid = textureLoad(surfHdrTex, sCoord, 0).a;

  let bHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
  let tStart = max(0.05, bHit.x);
  let tEnd = min(tSolid, bHit.y);
  if (tEnd <= tStart + 0.01) {
    textureStore(volOutTex, vec2i(gid.xy), vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let simT = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let cFlags = u32(params.v12.x + 0.5);
  let velOn = (cFlags & 1u) != 0u;
  let crossBounceOn = (cFlags & 2u) != 0u;
  let densScale = params.v12.y;

  let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
  let propDir = -rd;
  let jitter = ign(gid.x, gid.y);

  var acc = vec3f(0.0);
  var trans = 1.0;
  let baseStep = 0.22;
  var t = tStart + jitter * baseStep;

  for (var iter = 0; iter < 160; iter++) {
    if (t >= tEnd || trans < 0.006) { break; }
    let pProbe = ro + rd * t;
    // Adaptive fine step (0.065m) inside fireball core OR active advected wake bricks!
    let dFb0 = length(pProbe - params.v6.xyz);
    let dFb1 = length(pProbe - params.v8.xyz);
    let bProbe = clamp(vec3i(floor((pProbe - WORLD_MIN) / BRICK_SZ)), vec3i(0), vec3i(15, 7, 15));
    let inWakeBrick = velOn && (slotMap[brickLinear(bProbe)] != INVALID_SLOT);
    let nearFire = (params.v7.w > 0.01 && dFb0 < params.v6.w * 2.2) || (params.v9.w > 0.01 && dFb1 < params.v8.w * 2.2);
    let curStep = select(select(baseStep, 0.11, inWakeBrick), 0.06, nearFire);
    let dt = min(curStep, tEnd - t);
    let ps = ro + rd * (t + 0.5 * dt);

    // Quick height skip above fog & fireballs!
    let fbMaxY = max(params.v6.y + params.v6.w * 3.8, params.v8.y + params.v8.w * 3.8);
    if (!nearFire && !inWakeBrick && ps.y > max(3.6, fbMaxY)) {
      t += baseStep * 2.0;
      continue;
    }

    // Fine analytic base fog * smooth trilinear sparse wake + advected world-space flame/soot trail!
    let baseFog = evalBaseFogDensity(ps, simT, densScale);
    var simV = vec4f(1.0, 0.0, 0.0, 0.0);
    if (velOn) {
      simV = sampleSparseFogSimTrilin(ps, &slotMap, fogSimTex);
    }
    let fogDens = baseFog * simV.x;

    let fs0 = evalFireballCore(ps, params.v6.xyz, params.v6.w, params.v7.w, simT);
    let fs1 = evalFireballCore(ps, params.v8.xyz, params.v8.w, params.v9.w, simT);
    let trS = evalAdvectedTrail(ps, simV.z, simV.w, simT);
    let fireEmit = fs0.emit + fs1.emit + trS.emit;
    let fireSigT = fs0.sigmaT + fs1.sigmaT + trS.sigmaT;
    let fireSigS = fs0.sigmaS + fs1.sigmaS + trS.sigmaS;

    let sigmaT = fogDens + fireSigT;
    let sigmaS = fogDens * 0.90 + fireSigS;

    if (sigmaT > 0.002 || dot(fireEmit, vec3f(1.0)) > 0.002) {
      let uvw = worldToVolUVW(ps);
      let st = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0);
      let tSun = st.g * st.g;

      var inScat = sunCol * (tSun * phaseSun);
      if (crossBounceOn) {
        let msRad = sampleVolRadDir(uvw, propDir, volRadTex, linSamp);
        inScat += msRad;
      } else {
        inScat += vec3f(0.03, 0.045, 0.07);
      }

      let stepRad = (sigmaS * inScat + fireEmit) * stepIntegFactor(sigmaT, dt);
      acc += trans * stepRad;
      trans *= exp(-sigmaT * dt);
    }
    t += dt;
  }

  textureStore(volOutTex, vec2i(gid.xy), vec4f(acc, trans));
}
`;

// ============================================================================
// PASS 4C: Depth-Aware Bilateral Composite (Full-Res OR Half-Res Upsample!)
// Plus glowing Lagrangian spark/ember particle point overlay & macro-bitmask viz
// ============================================================================
export const SHADER_COMPOSITE = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var surfHdrTex: texture_2d<f32>;
@group(0) @binding(2) var volTex: texture_2d<f32>;
@group(0) @binding(3) var compHdrOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(params.v10.z + 0.5);
  let H = u32(params.v10.w + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let surf = textureLoad(surfHdrTex, vec2i(gid.xy), 0);
  let volW = u32(params.v10.x + 0.5);
  let volH = u32(params.v10.y + 0.5);

  var vol = vec4f(0.0, 0.0, 0.0, 1.0);
  if (volW == W && volH == H) {
    vol = textureLoad(volTex, vec2i(gid.xy), 0);
  } else {
    // 2x2 depth-aware bilateral upsample from half-res volume integration!
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
    let vc = uv * vec2f(f32(volW), f32(volH)) - vec2f(0.5);
    let c0 = vec2i(floor(vc));
    let f = fract(vc);
    let dCenter = surf.a;

    var wSum = 0.0;
    var acc = vec4f(0.0);
    let bws = array<f32, 4>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    let offs = array<vec2i, 4>(vec2i(0,0), vec2i(1,0), vec2i(0,1), vec2i(1,1));
    for (var k = 0; k < 4; k++) {
      let cc = clamp(c0 + offs[k], vec2i(0), vec2i(i32(volW) - 1, i32(volH) - 1));
      let sC = clamp(cc * 2 + vec2i(1), vec2i(0), vec2i(i32(W) - 1, i32(H) - 1));
      let dTap = textureLoad(surfHdrTex, sC, 0).a;
      let dDiff = abs(dCenter - dTap) / max(1.0, dCenter);
      let dw = exp(-dDiff * 14.0);
      let w = bws[k] * (0.04 + dw);
      acc += textureLoad(volTex, cc, 0) * w;
      wSum += w;
    }
    vol = acc / max(wSum, 1e-4);
  }

  let finalHdr = surf.rgb * vol.a + vol.rgb;
  textureStore(compHdrOut, vec2i(gid.xy), vec4f(finalHdr, surf.a));
}
`;

// ============================================================================
// PASS 4D: Glowing Ember & Swirling Fog-Wisp Particle Additive Render Pass
// ============================================================================
export const SHADER_PARTICLES_RENDER = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var surfHdrTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) quadUv: vec2f,
  @location(1) col: vec4f,
  @location(2) depthT: f32,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  var out: VsOut;
  // Keep only 220 subtle crisp trailing embers (not 4,096 swarming sparks!) so the volumetric fire+soot shines!
  if (iid >= 220u) {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }
  let pt = particles[iid];
  let life = pt.posLife.w;
  let kind = pt.velKind.w;
  let wPos = pt.posLife.xyz;

  // Project into camera clip space
  let d = wPos - params.v0.xyz;
  let z = dot(d, params.v1.xyz);
  if (z < 0.25 || life <= 0.01) {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }
  let tanY = params.v1.w;
  let asp = params.v2.w;
  let x = dot(d, params.v2.xyz) / (z * tanY * asp);
  let y = dot(d, params.v3.xyz) / (z * tanY);

  let qx = select(-1.0, 1.0, (vid == 1u || vid == 2u || vid == 4u));
  let qy = select(-1.0, 1.0, (vid == 2u || vid == 4u || vid == 5u));
  let szWorld = 0.018 * (0.45 + 0.55 * life);
  let sx = szWorld / (z * tanY * asp);
  let sy = szWorld / (z * tanY);

  out.pos = vec4f(x + qx * sx, y + qy * sy, 0.0, 1.0);
  out.quadUv = vec2f(qx, qy);
  out.depthT = length(d);

  if (kind < 0.5) {
    // Crisp sparse hot ember sparks trailing the fireball wake
    out.col = vec4f(blackbodyFire(life * 0.92) * (5.5 * life), 0.9);
  } else {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    return out;
  }
  return out;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4f {
  let r2 = dot(in.quadUv, in.quadUv);
  if (r2 > 1.0) { discard; }
  let dims = vec2i(textureDimensions(surfHdrTex));
  let sc = clamp(vec2i(in.pos.xy), vec2i(0), dims - vec2i(1));
  let dSurf = textureLoad(surfHdrTex, sc, 0).a;
  if (in.depthT > dSurf + 0.05) { discard; }
  let fall = (1.0 - r2) * (1.0 - r2);
  return vec4f(in.col.rgb * fall * in.col.a, 0.0);
}
`;

// ============================================================================
// PASS 5: Neutral 8-Bounce Volumetric + Surface Path-Traced Reference (for ?bench=1)
// Exact delta-tracking through coupled fog + fireball + analytic stone sanctuary!
// ============================================================================
export const SHADER_PT_GT = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> slotMap: array<u32>;
@group(0) @binding(2) var fogSimTex: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> ptAccum: array<vec4f>;

fn sampleHemiCos(n: vec3f, seed: ptr<function, u32>) -> vec3f {
  let u1 = rand01(seed);
  let u2 = rand01(seed);
  let r = sqrt(u1);
  let phi = 2.0 * PI * u2;
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

fn sampleHGDir(wo: vec3f, g: f32, seed: ptr<function, u32>) -> vec3f {
  let u1 = rand01(seed);
  let u2 = rand01(seed);
  let sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
  let cosT = clamp((1.0 + g * g - sq * sq) / (2.0 * g), -1.0, 1.0);
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let phi = 2.0 * PI * u2;
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(wo.y) > 0.9);
  let t = normalize(cross(up, wo));
  let b = cross(wo, t);
  return normalize(t * (sinT * cos(phi)) + b * (sinT * sin(phi)) + wo * cosT);
}

fn evalExactMedium(p: vec3f, simT: f32, densScale: f32) -> vec4f {
  // Returns (sigmaT, sigmaS, 0, 0); emission computed separately
  let baseFog = evalBaseFogDensity(p, simT, densScale);
  let simV = sampleSparseFogSimTrilin(p, &slotMap, fogSimTex);
  let fogDens = baseFog * simV.x;
  let fs0 = evalFireballCore(p, params.v6.xyz, params.v6.w, params.v7.w, simT);
  let fs1 = evalFireballCore(p, params.v8.xyz, params.v8.w, params.v9.w, simT);
  let trS = evalAdvectedTrail(p, simV.z, simV.w, simT);
  return vec4f(
    fogDens + fs0.sigmaT + fs1.sigmaT + trS.sigmaT,
    fogDens * 0.90 + fs0.sigmaS + fs1.sigmaS + trS.sigmaS,
    0.0, 0.0
  );
}

fn evalExactEmit(p: vec3f, simT: f32) -> vec3f {
  let simV = sampleSparseFogSimTrilin(p, &slotMap, fogSimTex);
  let fs0 = evalFireballCore(p, params.v6.xyz, params.v6.w, params.v7.w, simT);
  let fs1 = evalFireballCore(p, params.v8.xyz, params.v8.w, params.v9.w, simT);
  let trS = evalAdvectedTrail(p, simV.z, simV.w, simT);
  return fs0.emit + fs1.emit + trS.emit;
}

fn traceSunTransPT(p0: vec3f, sunDir: vec3f, simT: f32, densScale: f32, breach: f32, seed: ptr<function, u32>) -> f32 {
  if (shadowSolidVis(p0, sunDir, 30.0, breach) < 0.5) { return 0.0; }
  let bHit = intersectBox(p0, sunDir, WORLD_MIN, WORLD_MAX);
  let tMax = min(24.0, bHit.y);
  let majorant = 2.6;
  var t = 0.02;
  var tr = 1.0;
  for (var k = 0; k < 32; k++) {
    t += -log(max(1e-5, rand01(seed))) / majorant;
    if (t >= tMax) { break; }
    let m = evalExactMedium(p0 + sunDir * t, simT, densScale);
    tr *= max(0.0, 1.0 - m.x / majorant);
    if (tr < 0.005) { return 0.0; }
  }
  return tr;
}

fn evalFireballNEE(p0: vec3f, fbPos: vec3f, fbRad: f32, fbPow: f32, simT: f32, densScale: f32, breach: f32, seed: ptr<function, u32>) -> vec4f {
  // Returns (irradianceRGB, cosL_unused) from direct sampling of fireball sphere with volumetric transmittance
  if (fbPow <= 0.01) { return vec4f(0.0); }
  let toFb = fbPos - p0;
  let dist = length(toFb);
  if (dist < fbRad * 0.9) { return vec4f(0.0); }
  let dir = toFb / dist;
  if (shadowSolidVis(p0, dir, max(0.05, dist - fbRad * 0.8), breach) < 0.5) { return vec4f(0.0); }
  // Volumetric transmittance along ray to fireball
  let majorant = 2.6;
  var t = 0.04;
  let tMax = max(0.05, dist - fbRad * 0.7);
  var tr = 1.0;
  for (var k = 0; k < 20; k++) {
    t += -log(max(1e-5, rand01(seed))) / majorant;
    if (t >= tMax) { break; }
    let m = evalExactMedium(p0 + dir * t, simT, densScale);
    tr *= max(0.0, 1.0 - m.x / majorant);
    if (tr < 0.005) { return vec4f(0.0); }
  }
  // Equivalent fireball integrated luminous power (matching 58.0 * blackbody core integral)
  let fireCol = vec3f(1.0, 0.50, 0.11) * (16.5 * fbPow * tr / (dist * dist + 0.45));
  return vec4f(fireCol, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(params.v10.x + 0.5);
  let H = u32(params.v10.y + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let sppIdx = u32(params.v13.w + 0.5);
  let pIdx = gid.y * W + gid.x;
  var seed = pcgHash(pIdx * 1664525u + sppIdx * 1013904223u + 7919u);

  let jx = rand01(&seed);
  let jy = rand01(&seed);
  let uv = (vec2f(gid.xy) + vec2f(jx, jy)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  var ro = params.v0.xyz;
  var rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));

  let simT = params.v0.w;
  let sunDir = params.v4.xyz;
  let sunCol = params.v5.xyz;
  let breach = params.v5.w;
  let densScale = params.v12.y;
  let majorant = 2.6;

  var rad = vec3f(0.0);
  var beta = vec3f(1.0);

  for (var bounce = 0; bounce < 8; bounce++) {
    let hit = intersectSceneSolid(ro, rd, 80.0, breach);
    let bHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
    let tVol0 = max(0.01, bHit.x);
    let tVol1 = min(hit.t, bHit.y);

    var hitMedium = false;
    var tMed = tVol0;
    if (tVol1 > tVol0 + 0.005) {
      for (var step = 0; step < 48; step++) {
        let ds = -log(max(1e-5, rand01(&seed))) / majorant;
        tMed += ds;
        if (tMed >= tVol1) { break; }
        let ps = ro + rd * tMed;
        let m = evalExactMedium(ps, simT, densScale);
        if (bounce == 0) {
          let em = evalExactEmit(ps, simT);
          if (dot(em, vec3f(1.0)) > 1e-4) {
            rad += beta * em * (1.0 / majorant);
          }
        }
        if (rand01(&seed) < m.x / majorant) {
          hitMedium = true;
          let alb = m.y / max(m.x, 1e-5);
          // Direct sun NEE + Direct fireball NEE inside medium!
          let tSun = traceSunTransPT(ps, sunDir, simT, densScale, breach, &seed);
          rad += beta * (alb * sunCol * tSun * phaseHG(dot(sunDir, -rd), HG_G));
          let fbN0 = evalFireballNEE(ps, params.v6.xyz, params.v6.w, params.v7.w, simT, densScale, breach, &seed);
          let dirFb = normalize(params.v6.xyz - ps + vec3f(1e-5));
          rad += beta * (alb * fbN0.rgb * phaseHG(dot(dirFb, -rd), HG_G));
          beta *= alb;
          ro = ps;
          rd = sampleHGDir(rd, HG_G, &seed);
          break;
        }
      }
    }
    if (hitMedium) { continue; }

    if (hit.matId == 0u) {
      rad += beta * skyRadiance(rd, sunDir, sunCol);
      break;
    }

    let pHit = ro + rd * hit.t;
    let n = hit.nor;
    let ndl = max(0.0, dot(n, sunDir));
    if (ndl > 0.0) {
      let tSun = traceSunTransPT(pHit + n * 0.04, sunDir, simT, densScale, breach, &seed);
      rad += beta * (hit.alb * (1.0 / PI)) * sunCol * (ndl * tSun);
    }
    // Direct fireball NEE on stone surfaces!
    let dirFbS = normalize(params.v6.xyz - pHit + vec3f(1e-5));
    let nlFb = max(0.0, dot(n, dirFbS));
    if (nlFb > 0.0) {
      let fbNS = evalFireballNEE(pHit + n * 0.04, params.v6.xyz, params.v6.w, params.v7.w, simT, densScale, breach, &seed);
      rad += beta * (hit.alb * (1.0 / PI)) * fbNS.rgb * nlFb;
    }
    beta *= hit.alb;
    ro = pHit + n * 0.03;
    rd = sampleHemiCos(n, &seed);
    if (max(beta.x, max(beta.y, beta.z)) < 0.01) { break; }
  }

  ptAccum[pIdx] = ptAccum[pIdx] + vec4f(min(rad, vec3f(30.0)), 1.0);
}
`;

// ============================================================================
// PASS 6: Present + Split Screen + Macro-Bitmask Wireframe Overlay!
// Shows:
//   - Cyan wireframe = BIT_COUPLED_SIM (active sparse velocity/wake bricks!)
//   - Orange wireframe = BIT_COUPLED_LIGHT (fire-lit fog bricks!)
//   - Dim grey wireframe = quiescent distant fog bricks (paying 0 sim/GI cycles!)
// ============================================================================
export const SHADER_PRESENT = WGSL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> macroFlags: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = select(-1.0, 3.0, vid == 1u);
  let y = select(-1.0, 3.0, vid == 2u);
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn wireEdge(p: vec3f, bMin: vec3f, bMax: vec3f, thick: f32) -> f32 {
  let d = min(p - bMin, bMax - p);
  let eXY = max(d.x, d.y);
  let eYZ = max(d.y, d.z);
  let eXZ = max(d.x, d.z);
  let m = min(eXY, min(eYZ, eXZ));
  return 1.0 - smoothstep(thick * 0.5, thick, m);
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4f {
  let splitX = params.v11.x;
  let splitOn = params.v11.y > 0.5;
  let ovFlags = u32(params.v11.z + 0.5);
  let W = params.v10.z;
  let H = params.v10.w;

  let isRight = splitOn && (in.uv.x > splitX);
  let hdr = select(
    textureSampleLevel(leftTex, linSamp, in.uv, 0.0).rgb,
    textureSampleLevel(rightTex, linSamp, in.uv, 0.0).rgb,
    isRight
  );
  var col = acesTonemap(hdr, params.v4.w);

  // Optional Macro-Bitmask Interaction Overlay (DDA through 16x8x16 1.5m world bricks!)
  if (ovFlags != 0u) {
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let ro = params.v0.xyz;
    let rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * params.v2.w * params.v1.w) + params.v3.xyz * (ndc.y * params.v1.w));
    let bHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
    if (bHit.y > max(0.05, bHit.x)) {
      var t = max(0.05, bHit.x) + 0.002;
      let tEnd = min(40.0, bHit.y);
      let invRd = safeInvDir(rd);
      var bCell = clamp(vec3i(floor((ro + rd * t - WORLD_MIN) / BRICK_SZ)), vec3i(0), vec3i(15, 7, 15));
      let stepD = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
      let tDelta = abs(invRd) * BRICK_SZ;
      let nextB = WORLD_MIN + vec3f(bCell + vec3i(select(0, 1, rd.x >= 0.0), select(0, 1, rd.y >= 0.0), select(0, 1, rd.z >= 0.0))) * BRICK_SZ;
      var tMaxV = (nextB - ro) * invRd;
      if (abs(rd.x) < 1e-6) { tMaxV.x = 1e9; }
      if (abs(rd.y) < 1e-6) { tMaxV.y = 1e9; }
      if (abs(rd.z) < 1e-6) { tMaxV.z = 1e9; }

      var wAcc = vec3f(0.0);
      var wAlpha = 0.0;
      for (var it = 0; it < 44; it++) {
        if (t >= tEnd || wAlpha > 0.72 || !inBrickBounds(bCell)) { break; }
        let fl = macroFlags[brickLinear(bCell)];
        let isSim = (fl & BIT_VEL) != 0u;
        let isLit = (fl & BIT_COUPLED_LIGHT) != 0u;
        let isFog = (fl & BIT_FOG) != 0u;
        let showSim = ((ovFlags & 1u) != 0u) && isSim;
        let showLit = ((ovFlags & 2u) != 0u) && isLit && !isSim;
        let showQuiescent = ((ovFlags & 4u) != 0u) && isFog && !isSim && !isLit;
        if (showSim || showLit || showQuiescent) {
          let bMinW = WORLD_MIN + vec3f(bCell) * BRICK_SZ;
          let bMaxW = bMinW + vec3f(BRICK_SZ);
          let w = wireEdge(ro + rd * t, bMinW, bMaxW, clamp(t * 0.004, 0.025, 0.09));
          if (w > 0.02) {
            let bCol = select(select(vec3f(0.45, 0.50, 0.58), vec3f(1.0, 0.58, 0.14), showLit), vec3f(0.18, 0.92, 1.0), showSim);
            let a = w * select(0.28, 0.55, showSim || showLit) * (1.0 - wAlpha);
            wAcc += bCol * a;
            wAlpha += a;
          }
        }
        if (tMaxV.x < tMaxV.y && tMaxV.x < tMaxV.z) {
          t = tMaxV.x; tMaxV.x += tDelta.x; bCell.x += stepD.x;
        } else if (tMaxV.y < tMaxV.z) {
          t = tMaxV.y; tMaxV.y += tDelta.y; bCell.y += stepD.y;
        } else {
          t = tMaxV.z; tMaxV.z += tDelta.z; bCell.z += stepD.z;
        }
      }
      col = col * (1.0 - wAlpha) + wAcc;
    }
  }

  // Crisp split divider line
  if (splitOn) {
    let dx = abs(in.uv.x - splitX) * W;
    if (dx < 1.25) {
      col = mix(col, vec3f(0.96, 0.98, 1.0), 0.85);
    }
  }
  return vec4f(col, 1.0);
}
`;
