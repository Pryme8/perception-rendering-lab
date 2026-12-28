// Unified Sparse Brick-Pool World: Dynamic Eulerian Fire+Fog Fluid + Translucent SSS (Jade/Wax/Foliage/Water)
// + 3D Underwater Caustics in ONE 10^3 Padded Spatial-Hash Sparse Brick Pool & ONE 6-Face Radiance Pyramid
//
// Zero separate fire/fog vs SSS lighting systems:
//   - Live Eulerian Navier-Stokes-like fire + smoke + fog simulation (64x32x64 velocity + pressure projection + buoyancy + curl)
//   - Composited alongside analytic Jade/Wax/Foliage/Water/Stone into ONE 10^3 padded sparse brick pool (1-tap hardware trilinear)
//   - ONE indirect-dispatched 8-pass 14-cone exact-32M-Voronoi HG (g=0.65) sparse 6-face radiance pyramid
//   - Half-res volumetric march + full-res crisp analytic surfaces & Fresnel reflections bilateral composite (< 2.5 ms @ 1080p)

export const SIM_W = 64;
export const SIM_H = 32;
export const SIM_D = 64;

export const CELL_SZ = 0.16;       // 16 cm sparse brick density voxel
export const RAD_CELL_SZ = 0.32;   // 32 cm radiance cell (4^3 per brick)
export const BRICK_SPAN = 1.28;    // 8 * 0.16 m per brick

export const GRID_BX = 16;         // 16 x 8 x 16 = 2,048 world brick cells covering [-10.24, 0, -10.24]..[+10.24, 10.24, +10.24]
export const GRID_BY = 8;
export const GRID_BZ = 16;
export const NUM_GRID_BRICKS = GRID_BX * GRID_BY * GRID_BZ; // 2048

export const MAX_BRICKS = 1536;    // Dense 16 x 12 x 8 atlas of 10^3 padded bricks -> 160 x 120 x 80 rgba16float
export const ATLAS_BX = 16;
export const ATLAS_BY = 12;
export const ATLAS_BZ = 8;
export const ATLAS_W = ATLAS_BX * 10; // 160
export const ATLAS_H = ATLAS_BY * 10; // 120
export const ATLAS_D = ATLAS_BZ * 10; // 80

export const HASH_SIZE = 4096;
export const HASH_MASK = HASH_SIZE - 1;
export const HG_G = 0.65;

// Meta buffer layout (u32):
// [0..15]           counters: nActive, overflow, activeVoxels, dynamicBricks, ...
// [16..2063]        gridSlotLut[2048] (INVALID_SLOT if empty, else dense slot 0..MAX_BRICKS-1)
// [2064..2319]      macroMask[256] (8x4x8 2.56m macro cells, low 8 bits = 2x2x2 child brick occupancy)
// [2320..3855]      slotToBrick[1536] (packed brick coord bx | (by<<5) | (bz<<10))
// [3856..6927]      occMask[1536 * 2] (64-bit 4^3 cell occupancy per active brick)
// [6928..9999]      dilMask[1536 * 2] (64-bit 1-cell dilated mask per active brick)
// [10000..51471]    neighbors27[1536 * 27] (precomputed 27-neighbor dense slots)
export const BM_OFF_COUNTERS = 0;
export const BM_OFF_LUT = 16;
export const BM_OFF_MACRO = 2064;
export const BM_OFF_SLOT2BRICK = 2320;
export const BM_OFF_OCC = 3856;
export const BM_OFF_DIL = 6928;
export const BM_OFF_N27 = 10000;
export const BM_TOTAL_U32 = BM_OFF_N27 + MAX_BRICKS * 27; // 51,472 u32 = 201 KB

// Coarse radiance mips buffer (vec2u = 8 B per entry, 6 faces per cell):
// Mip 1 (2^3 per brick): MAX_BRICKS * 8 * 6 = 73,728 vec2u
// Mip 2 (1^3 per brick): MAX_BRICKS * 1 * 6 =  9,216 vec2u
// Mip 3 (8x4x8 macro):   256 * 6            =  1,536 vec2u
// Mip 4 (4x2x4 super):    32 * 6            =    192 vec2u
export const RM_OFF_MIP1 = 0;
export const RM_OFF_MIP2 = MAX_BRICKS * 8 * 6;
export const RM_OFF_MIP3 = RM_OFF_MIP2 + MAX_BRICKS * 6;
export const RM_OFF_MIP4 = RM_OFF_MIP3 + 256 * 6;
export const RM_TOTAL_VEC2U = RM_OFF_MIP4 + 32 * 6; // 84,672 vec2u = 0.65 MB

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

const WGSL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;
const HG_G: f32 = 0.65;

const CELL_SZ: f32 = 0.16;
const INV_CELL_SZ: f32 = 1.0 / 0.16;
const RAD_CELL_SZ: f32 = 0.32;
const INV_RAD_CELL_SZ: f32 = 1.0 / 0.32;
const BRICK_SPAN: f32 = 1.28;
const INV_BRICK_SPAN: f32 = 1.0 / 1.28;

const WORLD_MIN: vec3f = vec3f(-10.24, 0.0, -10.24);
const WORLD_MAX: vec3f = vec3f( 10.24, 10.24, 10.24);
const SIM_MIN: vec3f   = vec3f(-8.0, 0.0, -8.0);
const SIM_MAX: vec3f   = vec3f( 8.0, 8.0,  8.0);
const SIM_INV_SIZE: vec3f = vec3f(1.0 / 16.0, 1.0 / 8.0, 1.0 / 16.0);

const GRID_BX: i32 = 16;
const GRID_BY: i32 = 8;
const GRID_BZ: i32 = 16;
const MAX_BRICKS: u32 = 1536u;
const INVALID_SLOT: u32 = 0xFFFFFFFFu;

const BM_OFF_COUNTERS: u32 = 0u;
const BM_OFF_LUT: u32 = 16u;
const BM_OFF_MACRO: u32 = 2064u;
const BM_OFF_SLOT2BRICK: u32 = 2320u;
const BM_OFF_OCC: u32 = 3856u;
const BM_OFF_DIL: u32 = 6928u;
const BM_OFF_N27: u32 = 10000u;

const RM_OFF_MIP1: u32 = 0u;
const RM_OFF_MIP2: u32 = 73728u;
const RM_OFF_MIP3: u32 = 82944u;
const RM_OFF_MIP4: u32 = 84480u;

const HG14_CARD_FWD:  f32 = 0.453553;
const HG14_DIAG_FWD:  f32 = 0.093875;
const HG14_CARD_SIDE: f32 = 0.025960;
const HG14_DIAG_BACK: f32 = 0.014483;
const HG14_CARD_BACK: f32 = 0.009175;

const JADE_SIGMA: f32    = 20.0;
const JADE_ALBEDO: vec3f = vec3f(0.14, 0.91, 0.50);
const WAX_SIGMA: f32     = 17.5;
const WAX_ALBEDO: vec3f  = vec3f(0.96, 0.48, 0.11);
const FOLIAGE_SIGMA: f32    = 5.8;
const FOLIAGE_ALBEDO: vec3f = vec3f(0.46, 0.85, 0.24);
const WATER_SIGMA: f32    = 1.65;
const WATER_ALBEDO: vec3f = vec3f(0.14, 0.64, 0.58);
const FOG_ALBEDO: vec3f   = vec3f(0.84, 0.88, 0.94);
const SMOKE_ALBEDO: vec3f = vec3f(0.76, 0.72, 0.68);

struct Params {
  v0: vec4f,  // camPos.xyz, simTime
  v1: vec4f,  // camFwd.xyz, tanHalfFov
  v2: vec4f,  // camRight.xyz, aspect
  v3: vec4f,  // camUp.xyz, exposure
  v4: vec4f,  // sunDir.xyz, dt
  v5: vec4f,  // sunCol.xyz, multiBounceOn
  v6: vec4f,  // sunFaceP0..P3
  v7: vec4f,  // sunFaceP4, sunFaceP5, splitPos, showBricks
  u0: vec4u,  // width, height, frameIdx, passIdx
  u1: vec4u,  // modeFlags (b0=isFinalMs, b1=fireOn, b2=fogOn, b3=causticsOn, b4=smokeShadowOn, b5=splitMode), aux1, aux2, aux3
  v8: vec4f,  // firePos.xyz, fireRadius
  v9: vec4f,  // fireVel.xyz, firePower
  v10: vec4f, // extra0
  v11: vec4f, // extra1
};

fn packHalf4(v: vec4f) -> vec2u {
  let c = clamp(v, vec4f(-60000.0), vec4f(60000.0));
  return vec2u(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpackHalf4(p: vec2u) -> vec4f {
  return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn ign(px: u32, py: u32) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * f32(px) + 0.00583715 * f32(py)));
}

fn phaseHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) * INV_4PI / (denom * sqrt(denom));
}

fn stepIntegFactor(sigmaT: f32, dt: f32) -> f32 {
  let tau = sigmaT * dt;
  if (tau < 1e-4) { return dt * (1.0 - 0.5 * tau + tau * tau * (1.0 / 6.0)); }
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
  return vec2f(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)),
               min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)));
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

fn blackbodyRGB(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.5);
  let c0 = vec3f(0.95, 0.08, 0.006);
  let c1 = vec3f(2.20, 0.45, 0.03);
  let c2 = vec3f(3.60, 1.55, 0.24);
  let c3 = vec3f(5.20, 3.90, 2.25);
  if (t < 0.35) { return mix(vec3f(0.0), c0, t / 0.35); }
  if (t < 0.70) { return mix(c0, c1, (t - 0.35) / 0.35); }
  if (t < 1.05) { return mix(c1, c2, (t - 0.70) / 0.35); }
  return mix(c2, c3, clamp((t - 1.05) / 0.45, 0.0, 1.0));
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
  let zenithCol = vec3f(0.045, 0.10, 0.26);
  let horizonCol = vec3f(0.32, 0.36, 0.48);
  let tSky = pow(1.0 - clamp(up, 0.0, 1.0), 2.3);
  var col = mix(zenithCol, horizonCol, tSky);
  let cosS = max(0.0, dot(rd, sunDir));
  col += vec3f(0.95, 0.78, 0.56) * (pow(cosS, 8.0) * 0.22 + pow(cosS, 56.0) * 0.65);
  if (rd.y < 0.0) {
    col = mix(horizonCol * 0.32, vec3f(0.06, 0.07, 0.08), clamp(-rd.y * 4.5, 0.0, 1.0));
  }
  return col;
}

// ============================================================================
// Sparse Brick Pool Indexing & Tear-Free Grid Stepping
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

fn brickGridIdx(b: vec3i) -> u32 {
  return u32(b.x) + u32(b.y) * 16u + u32(b.z) * 128u;
}

fn packBCoord(b: vec3i) -> u32 {
  return u32(b.x) | (u32(b.y) << 5u) | (u32(b.z) << 10u);
}

fn unpackBCoord(p: u32) -> vec3i {
  return vec3i(i32(p & 31u), i32((p >> 5u) & 31u), i32((p >> 10u) & 31u));
}

fn brickTileOrigin(slot: u32) -> vec3i {
  let tx = i32(slot & 15u);
  let ty = i32((slot >> 4u) % 12u);
  let tz = i32(slot / 192u);
  return vec3i(tx * 10 + 1, ty * 10 + 1, tz * 10 + 1); // +1 padded border!
}

fn lookupBrickSlot(b: vec3i, bm: ptr<storage, array<u32>, read>) -> u32 {
  if (any(b < vec3i(0)) || any(b >= vec3i(GRID_BX, GRID_BY, GRID_BZ))) { return INVALID_SLOT; }
  return (*bm)[BM_OFF_LUT + brickGridIdx(b)];
}

fn macroMaskAt(mc: vec3i, bm: ptr<storage, array<u32>, read>) -> u32 {
  if (any(mc < vec3i(0)) || any(mc >= vec3i(8, 4, 8))) { return 0u; }
  return (*bm)[BM_OFF_MACRO + u32(mc.x) + u32(mc.y) * 8u + u32(mc.z) * 32u];
}

fn brickBitTest64(baseOff: u32, slot: u32, lc: vec3u, bm: ptr<storage, array<u32>, read>) -> bool {
  let bitIdx = lc.x + (lc.y << 2u) + (lc.z << 4u);
  let word = (*bm)[baseOff + slot * 2u + (bitIdx >> 5u)];
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

// 1-tap hardware trilinear fetch inside a 10^3 padded sparse brick!
fn sampleSparseTexTrilinear(p: vec3f, slot: u32, bCell: vec3i, tex: texture_3d<f32>, smp: sampler) -> vec4f {
  let bMinW = WORLD_MIN + vec3f(bCell) * BRICK_SPAN;
  let localVox = clamp((p - bMinW) * INV_CELL_SZ, vec3f(-0.49), vec3f(8.49));
  let tileOrig = vec3f(brickTileOrigin(slot));
  let uvw = (tileOrig + localVox) / vec3f(160.0, 120.0, 80.0);
  return textureSampleLevel(tex, smp, uvw, 0.0);
}

// Neighbor-cached trilinear fetch from 4^3 per-brick radiance / sunTrans buffer
fn sampleSparseSunSqrt(p: vec3f, slot: u32, bCell: vec3i, brickSun: ptr<storage, array<vec2u>, read>, bm: ptr<storage, array<u32>, read>) -> f32 {
  let bMinW = WORLD_MIN + vec3f(bCell) * BRICK_SPAN;
  let fc = (p - bMinW) * INV_RAD_CELL_SZ - vec3f(0.5);
  let c0 = vec3i(floor(fc));
  let fr = fc - vec3f(c0);
  let nBase = BM_OFF_N27 + slot * 27u;
  var acc = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - fr.z, fr.z, dz == 1);
    let cz = c0.z + dz;
    let oz = select(0, select(1, -1, cz < 0), (cz < 0 || cz >= 4));
    let lz = u32((cz + 4) & 3);
    for (var dy = 0; dy < 2; dy++) {
      let wy = select(1.0 - fr.y, fr.y, dy == 1);
      let cy = c0.y + dy;
      let oy = select(0, select(1, -1, cy < 0), (cy < 0 || cy >= 4));
      let ly = u32((cy + 4) & 3);
      for (var dx = 0; dx < 2; dx++) {
        let wx = select(1.0 - fr.x, fr.x, dx == 1);
        let cx = c0.x + dx;
        let ox = select(0, select(1, -1, cx < 0), (cx < 0 || cx >= 4));
        let lx = u32((cx + 4) & 3);
        let nIdx = u32((ox + 1) + (oy + 1) * 3 + (oz + 1) * 9);
        let nSlot = (*bm)[nBase + nIdx];
        var val = 1.0;
        if (nSlot != INVALID_SLOT) {
          let cellIdx = nSlot * 64u + lx + (ly << 2u) + (lz << 4u);
          val = unpackHalf4((*brickSun)[cellIdx]).g;
        }
        acc += val * (wx * wy * wz);
      }
    }
  }
  return acc;
}

fn sampleSparseRadDir(p: vec3f, propDir: vec3f, slot: u32, bCell: vec3i, brickRad: ptr<storage, array<vec2u>, read>, bm: ptr<storage, array<u32>, read>) -> vec3f {
  let bMinW = WORLD_MIN + vec3f(bCell) * BRICK_SPAN;
  let fc = (p - bMinW) * INV_RAD_CELL_SZ - vec3f(0.5);
  let c0 = vec3i(floor(fc));
  let fr = fc - vec3f(c0);
  let nBase = BM_OFF_N27 + slot * 27u;
  let wAxis = propDir * propDir;
  let fx = select(1u, 0u, propDir.x >= 0.0);
  let fy = select(3u, 2u, propDir.y >= 0.0);
  let fz = select(5u, 4u, propDir.z >= 0.0);

  var acc = vec3f(0.0);
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - fr.z, fr.z, dz == 1);
    let cz = c0.z + dz;
    let oz = select(0, select(1, -1, cz < 0), (cz < 0 || cz >= 4));
    let lz = u32((cz + 4) & 3);
    for (var dy = 0; dy < 2; dy++) {
      let wy = select(1.0 - fr.y, fr.y, dy == 1);
      let cy = c0.y + dy;
      let oy = select(0, select(1, -1, cy < 0), (cy < 0 || cy >= 4));
      let ly = u32((cy + 4) & 3);
      for (var dx = 0; dx < 2; dx++) {
        let wx = select(1.0 - fr.x, fr.x, dx == 1);
        let cx = c0.x + dx;
        let ox = select(0, select(1, -1, cx < 0), (cx < 0 || cx >= 4));
        let lx = u32((cx + 4) & 3);
        let nIdx = u32((ox + 1) + (oy + 1) * 3 + (oz + 1) * 9);
        let nSlot = (*bm)[nBase + nIdx];
        if (nSlot != INVALID_SLOT) {
          let base6 = (nSlot * 64u + lx + (ly << 2u) + (lz << 4u)) * 6u;
          let rx = unpackHalf4((*brickRad)[base6 + fx]).rgb;
          let ry = unpackHalf4((*brickRad)[base6 + fy]).rgb;
          let rz = unpackHalf4((*brickRad)[base6 + fz]).rgb;
          acc += (rx * wAxis.x + ry * wAxis.y + rz * wAxis.z) * (wx * wy * wz);
        }
      }
    }
  }
  return acc;
}

// ============================================================================
// Analytic Scene Geometry & Translucent SSS Media (Shared Everywhere!)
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
  return length(vec2f(length(p.xy) - R, p.z)) - r;
}

fn sdCapsule(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(1e-6, dot(ba, ba)), 0.0, 1.0);
  return length(pa - ba * h) - r;
}

fn rotY(p: vec3f, a: f32) -> vec3f {
  let c = cos(a); let s = sin(a);
  return vec3f(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

fn rotZ(p: vec3f, a: f32) -> vec3f {
  let c = cos(a); let s = sin(a);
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
  let n00 = mix(hash31(i + vec3f(0,0,0)), hash31(i + vec3f(1,0,0)), u.x);
  let n10 = mix(hash31(i + vec3f(0,1,0)), hash31(i + vec3f(1,1,0)), u.x);
  let n01 = mix(hash31(i + vec3f(0,0,1)), hash31(i + vec3f(1,0,1)), u.x);
  let n11 = mix(hash31(i + vec3f(0,1,1)), hash31(i + vec3f(1,1,1)), u.x);
  return mix(mix(n00, n10, u.y), mix(n01, n11, u.y), u.z);
}

fn sdColumnAt(p: vec3f, cx: f32, cz: f32) -> f32 {
  let q = vec3f(p.x - cx, p.y, p.z - cz);
  let rH = length(q.xz);
  if (rH > 1.2) { return rH - 0.52; }
  let shaft = sdCylinderY(q - vec3f(0.0, 3.05, 0.0), 0.32, 3.05);
  let base = sdBox(q - vec3f(0.0, 0.24, 0.0), vec3f(0.46, 0.24, 0.46)) - 0.03;
  let cap  = sdBox(q - vec3f(0.0, 6.08, 0.0), vec3f(0.46, 0.16, 0.46)) - 0.03;
  return min(shaft, min(base, cap));
}

fn sdOpaque(p: vec3f) -> f32 {
  let rXZ = length(p.xz);
  var d = p.y - 0.06;
  if (rXZ > 4.35) { d = min(d, p.y - 0.14); }
  // Circular pool rim (r in [4.10, 4.58])
  let rimR = abs(rXZ - 4.34) - 0.24;
  let rimY = abs(p.y - 0.50) - 0.50;
  d = min(d, length(max(vec2f(rimR, rimY), vec2f(0.0))) + min(max(rimR, rimY), 0.0) - 0.035);
  // Central stepped shrine plinth
  if (rXZ < 2.3 && p.y < 2.1) {
    let dP1 = sdCylinderY(p - vec3f(0.0, 0.56, 0.0), 1.66, 0.56) - 0.03;
    let dP2 = sdCylinderY(p - vec3f(0.0, 1.24, 0.0), 1.30, 0.21) - 0.025;
    d = min(d, min(dP1, dP2));
  } else {
    d = min(d, max(rXZ - 1.72, p.y - 1.52));
  }
  // Six sanctuary columns at R = 5.45m
  let dColBand = abs(rXZ - 5.45) - 0.68;
  if (dColBand < d && p.y < 6.55) {
    let qSym = vec3f(abs(p.x), p.y, p.z);
    d = min(d, sdColumnAt(qSym, 3.12,  4.46));
    d = min(d, sdColumnAt(qSym, 5.44,  0.20));
    d = min(d, sdColumnAt(qSym, 3.35, -4.30));
  } else if (p.y < 6.55) {
    d = min(d, dColBand);
  }
  // Low stone back parapet wall behind the pool
  if (p.z > 4.6 && p.y < 2.3) {
    d = min(d, sdBox(p - vec3f(0.0, 0.90, 5.75), vec3f(4.6, 0.90, 0.28)) - 0.03);
  }
  return d;
}

fn opaqueNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.004, -0.004);
  return normalize(e.xyy * sdOpaque(p + e.xyy) + e.yyx * sdOpaque(p + e.yyx) + e.yxy * sdOpaque(p + e.yxy) + e.xxx * sdOpaque(p + e.xxx));
}

fn opaqueAlbedo(p: vec3f, nrm: vec3f) -> vec3f {
  let tile = smoothstep(0.03, 0.07, abs(fract(p.x * 0.85) - 0.5)) * smoothstep(0.03, 0.07, abs(fract(p.z * 0.85) - 0.5));
  let grain = vnoise3(p * 2.2) * 0.14;
  let base = mix(vec3f(0.42, 0.40, 0.36), vec3f(0.56, 0.53, 0.46), tile) + vec3f(grain);
  let wet = select(1.0, 0.72, (p.y < 0.98 && length(p.xz) < 4.55));
  return base * wet;
}

fn intersectOpaqueBracket(ro: vec3f, rd: vec3f, tStartIn: f32, tMax: f32) -> f32 {
  var t = max(0.015, tStartIn);
  if (t > 0.015 && sdOpaque(ro + rd * t) < 0.005) { t = 0.015; }
  for (var i = 0; i < 64; i++) {
    if (t >= tMax) { break; }
    let d = sdOpaque(ro + rd * t);
    if (d < 0.0025) { return t; }
    t += max(0.006, d * 0.98);
  }
  return -1.0;
}

fn intersectOpaqueShadow(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  var t = 0.035;
  for (var i = 0; i < 36; i++) {
    if (t >= tMax) { break; }
    let d = sdOpaque(ro + rd * t);
    if (d < 0.004) { return t; }
    t += max(0.02, d);
  }
  return -1.0;
}

// Translucent Emerald Jade Guardian (-0.65, 1.48, 0.0) & Warm Amber Wax Vessel (+0.78, 1.48, -0.05)
fn sdJade(p: vec3f) -> f32 {
  let q = p - vec3f(-0.65, 1.48, 0.0);
  let rB = length(q - vec3f(0.0, 1.15, 0.0));
  if (rB > 1.75) { return rB - 1.35; }
  let dBase = sdEllipsoid(q - vec3f(0.0, 0.25, 0.0), vec3f(0.36, 0.26, 0.32));
  let dTorso = sdEllipsoid(q - vec3f(0.0, 0.82, 0.0), vec3f(0.25, 0.48, 0.23));
  let dHead = sdEllipsoid(q - vec3f(0.0, 1.54, -0.02), vec3f(0.21, 0.26, 0.22));
  let dCore = smin(smin(dBase, dTorso, 0.14), dHead, 0.10);
  // Thin backlit ears, wing-fins, and halo arch!
  let dEarL = sdEllipsoid(rotZ(q - vec3f(-0.30, 1.58, 0.02),  0.34), vec3f(0.22, 0.14, 0.042));
  let dEarR = sdEllipsoid(rotZ(q - vec3f( 0.30, 1.58, 0.02), -0.34), vec3f(0.22, 0.14, 0.042));
  let dWingL = sdEllipsoid(rotZ(q - vec3f(-0.46, 0.90, 0.04),  0.42), vec3f(0.27, 0.42, 0.044));
  let dWingR = sdEllipsoid(rotZ(q - vec3f( 0.46, 0.90, 0.04), -0.42), vec3f(0.27, 0.42, 0.044));
  let qHalo = q - vec3f(0.0, 1.38, 0.06);
  let dHalo = max(sdTorusZ(qHalo, 0.68, 0.040), -qHalo.y - 0.32);
  let dThin = min(min(dEarL, dEarR), min(min(dWingL, dWingR), dHalo));
  return smin(dCore, dThin, 0.045);
}

fn jadeNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.003, -0.003);
  return normalize(e.xyy * sdJade(p + e.xyy) + e.yyx * sdJade(p + e.yyx) + e.yxy * sdJade(p + e.yxy) + e.xxx * sdJade(p + e.xxx));
}

fn sdWax(p: vec3f) -> f32 {
  let q = p - vec3f(0.78, 1.40, -0.05);
  let rB = length(q - vec3f(0.0, 0.95, 0.0));
  if (rB > 1.55) { return rB - 1.15; }
  let dBody = sdEllipsoid(q - vec3f(0.0, 0.62, 0.0), vec3f(0.32, 0.56, 0.30));
  let dFinL = sdEllipsoid(rotZ(q - vec3f(-0.36, 0.88, 0.02),  0.28), vec3f(0.20, 0.38, 0.045));
  let dFinR = sdEllipsoid(rotZ(q - vec3f( 0.36, 0.88, 0.02), -0.28), vec3f(0.20, 0.38, 0.045));
  let dCrown = max(sdTorusZ(q - vec3f(0.0, 1.12, 0.04), 0.44, 0.038), -(q.y - 0.95));
  return smin(dBody, min(min(dFinL, dFinR), dCrown), 0.045);
}

fn waxNormal(p: vec3f) -> vec3f {
  let e = vec2f(0.003, -0.003);
  return normalize(e.xyy * sdWax(p + e.xyy) + e.yyx * sdWax(p + e.yyx) + e.yxy * sdWax(p + e.yxy) + e.xxx * sdWax(p + e.xxx));
}

fn marchSculptTau(pStart: vec3f, dir: vec3f, maxDist: f32, nSteps: i32) -> f32 {
  var tau = 0.0;
  let dt = maxDist / f32(nSteps);
  for (var i = 0; i < nSteps; i++) {
    let ps = pStart + dir * ((f32(i) + 0.5) * dt);
    if (sdJade(ps) < 0.0) { tau += JADE_SIGMA * dt; }
    else if (sdWax(ps) < 0.0) { tau += WAX_SIGMA * dt; }
    if (tau > 12.0) { return 12.0; }
  }
  return tau;
}

fn evalFoliageDensity(p: vec3f) -> f32 {
  if (p.y < 1.9 || p.y > 7.4 || length(p.xz) > 6.8) { return 0.0; }
  var d = sdEllipsoid(p - vec3f(-2.6, 5.4, 2.2), vec3f(2.4, 1.1, 2.2));
  d = smin(d, sdEllipsoid(p - vec3f( 2.8, 5.2, 2.0), vec3f(2.4, 1.1, 2.2)), 0.35);
  d = smin(d, sdEllipsoid(p - vec3f( 0.0, 6.2, 1.6), vec3f(2.6, 0.9, 1.8)), 0.35);
  d = smin(d, sdEllipsoid(p - vec3f(-3.1, 3.1, 2.8), vec3f(1.0, 1.2, 1.0)), 0.25);
  d = smin(d, sdEllipsoid(p - vec3f( 3.2, 3.0, 2.6), vec3f(1.0, 1.2, 1.0)), 0.25);
  if (d > 0.35) { return 0.0; }
  let leafN = vnoise3(p * 4.5 + vec3f(1.7, 0.4, 2.9)) * 0.6 + vnoise3(p * 9.2 + vec3f(5.1, 3.2, 8.4)) * 0.4;
  return smoothstep(0.0, 0.08, -d + (leafN - 0.47) * 0.48) * FOLIAGE_SIGMA;
}

fn waterSurfaceY(xz: vec2f, simTime: f32) -> f32 {
  let w1 = 0.015 * sin(2.4 * xz.x + 1.6 * simTime) * cos(2.1 * xz.y - 1.3 * simTime);
  let w2 = 0.008 * sin(4.6 * xz.x - 3.7 * xz.y + 2.2 * simTime);
  return 0.92 + w1 + w2;
}

fn waterNormal(xz: vec2f, simTime: f32) -> vec3f {
  let e = 0.025;
  let hL = waterSurfaceY(xz - vec2f(e, 0.0), simTime);
  let hR = waterSurfaceY(xz + vec2f(e, 0.0), simTime);
  let hD = waterSurfaceY(xz - vec2f(0.0, e), simTime);
  let hU = waterSurfaceY(xz + vec2f(0.0, e), simTime);
  return normalize(vec3f(hL - hR, 2.0 * e, hD - hU));
}

fn causticRidge2D(uv: vec2f, t: f32) -> f32 {
  let i = floor(uv);
  let f = fract(uv);
  var d1 = 8.0; var d2 = 8.0;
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
  return exp(-(sqrt(max(0.0, d2)) - sqrt(max(0.0, d1))) * 6.5);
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
  let net = clamp(causticRidge2D(uvC, simTime) * 0.72 + causticRidge2D(uvC * 1.65 + vec2f(3.7, -2.4), -simTime * 0.85) * 0.45, 0.0, 1.25);
  return mix(1.0, 0.42 + 3.4 * pow(net, 1.45), rimFade * smoothstep(0.0, 0.08, depth));
}

fn simUVW(p: vec3f) -> vec3f {
  return clamp((p - SIM_MIN) * SIM_INV_SIZE, vec3f(0.001), vec3f(0.999));
}
`;

// ============================================================================
// STAGE 1: Eulerian Fire + Fog + Smoke Fluid Simulation (64x32x64 @ 0.25m)
// ============================================================================
export const SHADER_SIM_INIT = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var fieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var presOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let p = SIM_MIN + (vec3f(gid) + vec3f(0.5)) * 0.25;
  let rXZ = length(p.xz);
  // Low courtyard ground-hugging mist bank over the pool & plinth (y in [0.95..3.6])
  var fog = 0.0;
  if ((params.u1.x & 4u) != 0u && p.y > 0.92 && p.y < 3.6 && rXZ < 6.4) {
    let radF = smoothstep(6.4, 1.2, rXZ);
    let hF = smoothstep(0.92, 1.35, p.y) * smoothstep(3.6, 1.8, p.y);
    let n = vnoise3(p * 0.65 + vec3f(2.1, 0.4, 5.7));
    fog = clamp((n - 0.18) * 0.52, 0.0, 0.45) * radF * hF;
  }
  textureStore(velOut, vec3i(gid), vec4f(0.0));
  textureStore(fieldOut, vec3i(gid), vec4f(fog, 0.0, 0.0, 0.0));
  textureStore(presOut, vec3i(gid), vec4f(0.0));
}
`;

export const SHADER_SIM_VEL = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var fieldIn: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var velOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let dt = clamp(params.v4.w, 0.0, 0.05);
  let simTime = params.v0.w;
  let p = SIM_MIN + (vec3f(gid) + vec3f(0.5)) * 0.25;
  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);

  if (sdOpaque(p) < 0.06 || sdJade(p) < 0.04 || sdWax(p) < 0.04) {
    textureStore(velOut, vec3i(gid), vec4f(0.0));
    return;
  }

  let v0 = textureSampleLevel(velIn, linSamp, uvw, 0.0).xyz;
  let pBack = p - v0 * dt;
  var v = textureSampleLevel(velIn, linSamp, simUVW(pBack), 0.0).xyz;
  let f = textureSampleLevel(fieldIn, linSamp, uvw, 0.0); // fog, smoke, temp, fuel

  // Thermal buoyancy from fire temperature + gentle ambient breeze
  v.y += dt * (f.z * 3.8 - f.y * 0.15);
  // Curl-like turbulent swirl in heated wake
  let tW = p * 1.15 + vec3f(simTime * 0.4, -simTime * 0.9, simTime * 0.3);
  let curl = vec3f(sin(tW.y * 2.1 + tW.z), cos(tW.x * 1.9 - tW.z), sin(tW.x * 2.3 + tW.y));
  v += dt * curl * (0.28 + 1.85 * f.z + 0.55 * f.y);

  // Fireball momentum wake + radial displacement push that physically parts the fog!
  let fireOn = (params.u1.x & 2u) != 0u;
  if (fireOn && params.v9.w > 0.01) {
    let firePos = params.v8.xyz;
    let fireR = params.v8.w;
    let fireVel = params.v9.xyz;
    let rel = p - firePos;
    let dist = length(rel);
    let pushR = fireR * 3.4;
    if (dist < pushR) {
      let fall = (1.0 - dist / pushR);
      let radialDir = select(vec3f(0.0, 1.0, 0.0), rel / dist, dist > 1e-4);
      // Outward radial blast + forward wake drag + upward lift
      v += dt * fall * fall * (radialDir * 7.5 + fireVel * 2.6 + vec3f(0.0, 3.2, 0.0));
    }
  }

  // Gentle viscous damping + clamp max speed
  v *= exp(-dt * 1.35);
  let spd = length(v);
  if (spd > 6.5) { v *= 6.5 / spd; }
  if (gid.x == 0u || gid.x == 63u || gid.y == 0u || gid.y == 31u || gid.z == 0u || gid.z == 63u) { v = vec3f(0.0); }
  textureStore(velOut, vec3i(gid), vec4f(v, 0.0));
}
`;

export const SHADER_SIM_DIV = /* wgsl */`
@group(0) @binding(0) var velIn: texture_3d<f32>;
@group(0) @binding(1) var divOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let c = vec3i(gid);
  let mx = vec3i(63, 31, 63);
  let vxR = textureLoad(velIn, min(c + vec3i(1,0,0), mx), 0).x;
  let vxL = textureLoad(velIn, max(c - vec3i(1,0,0), vec3i(0)), 0).x;
  let vyU = textureLoad(velIn, min(c + vec3i(0,1,0), mx), 0).y;
  let vyD = textureLoad(velIn, max(c - vec3i(0,1,0), vec3i(0)), 0).y;
  let vzF = textureLoad(velIn, min(c + vec3i(0,0,1), mx), 0).z;
  let vzB = textureLoad(velIn, max(c - vec3i(0,0,1), vec3i(0)), 0).z;
  textureStore(divOut, c, vec4f(0.5 * ((vxR - vxL) + (vyU - vyD) + (vzF - vzB)), 0.0, 0.0, 0.0));
}
`;

export const SHADER_SIM_PRES = /* wgsl */`
@group(0) @binding(0) var presIn: texture_3d<f32>;
@group(0) @binding(1) var divIn: texture_3d<f32>;
@group(0) @binding(2) var presOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let c = vec3i(gid);
  let mx = vec3i(63, 31, 63);
  let s = textureLoad(presIn, min(c + vec3i(1,0,0), mx), 0).x
        + textureLoad(presIn, max(c - vec3i(1,0,0), vec3i(0)), 0).x
        + textureLoad(presIn, min(c + vec3i(0,1,0), mx), 0).x
        + textureLoad(presIn, max(c - vec3i(0,1,0), vec3i(0)), 0).x
        + textureLoad(presIn, min(c + vec3i(0,0,1), mx), 0).x
        + textureLoad(presIn, max(c - vec3i(0,0,1), vec3i(0)), 0).x;
  let d = textureLoad(divIn, c, 0).x;
  textureStore(presOut, c, vec4f((s - d) * (1.0 / 6.0), 0.0, 0.0, 0.0));
}
`;

export const SHADER_SIM_PROJ = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var presIn: texture_3d<f32>;
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var velOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let c = vec3i(gid);
  let p = SIM_MIN + (vec3f(gid) + vec3f(0.5)) * 0.25;
  if (sdOpaque(p) < 0.06 || sdJade(p) < 0.04 || sdWax(p) < 0.04) {
    textureStore(velOut, c, vec4f(0.0));
    return;
  }
  let mx = vec3i(63, 31, 63);
  let gx = 0.5 * (textureLoad(presIn, min(c + vec3i(1,0,0), mx), 0).x - textureLoad(presIn, max(c - vec3i(1,0,0), vec3i(0)), 0).x);
  let gy = 0.5 * (textureLoad(presIn, min(c + vec3i(0,1,0), mx), 0).x - textureLoad(presIn, max(c - vec3i(0,1,0), vec3i(0)), 0).x);
  let gz = 0.5 * (textureLoad(presIn, min(c + vec3i(0,0,1), mx), 0).x - textureLoad(presIn, max(c - vec3i(0,0,1), vec3i(0)), 0).x);
  let v = textureLoad(velIn, c, 0).xyz - vec3f(gx, gy, gz);
  textureStore(velOut, c, vec4f(v, 0.0));
}
`;

export const SHADER_SIM_FIELD = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var velIn: texture_3d<f32>;
@group(0) @binding(2) var fieldIn: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var fieldOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let dt = clamp(params.v4.w, 0.0, 0.05);
  let simTime = params.v0.w;
  let p = SIM_MIN + (vec3f(gid) + vec3f(0.5)) * 0.25;
  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);

  if (sdOpaque(p) < 0.02 || sdJade(p) < 0.01 || sdWax(p) < 0.01) {
    textureStore(fieldOut, vec3i(gid), vec4f(0.0));
    return;
  }

  // Semi-Lagrangian RK2 advection -> crisp curling trails that stay where they were emitted!
  let v0 = textureSampleLevel(velIn, linSamp, uvw, 0.0).xyz;
  let pMid = p - v0 * (0.5 * dt);
  let vMid = textureSampleLevel(velIn, linSamp, simUVW(pMid), 0.0).xyz;
  let pBack = p - vMid * dt;
  var q = textureSampleLevel(fieldIn, linSamp, simUVW(pBack), 0.0); // x=fog, y=smoke, z=temp, w=fuel

  // Gentle fog replenishment in courtyard mist band (parts cleanly where velocity pushed it away!)
  let fogOn = (params.u1.x & 4u) != 0u;
  if (fogOn) {
    let rXZ = length(p.xz);
    var targetFog = 0.0;
    if (p.y > 0.92 && p.y < 3.6 && rXZ < 6.4) {
      let radF = smoothstep(6.4, 1.2, rXZ);
      let hF = smoothstep(0.92, 1.35, p.y) * smoothstep(3.6, 1.8, p.y);
      let n = vnoise3(p * 0.65 + vec3f(2.1 + simTime * 0.08, 0.4, 5.7 - simTime * 0.06));
      targetFog = clamp((n - 0.18) * 0.52, 0.0, 0.45) * radF * hF;
    }
    // Slow recovery so the parted wake carved by the fireball stays dramatically visible!
    q.x = mix(q.x, targetFog, 1.0 - exp(-dt * 0.45));
    // Hot fire evaporates nearby fog slightly on direct contact
    q.x *= exp(-dt * q.z * 1.4);
  } else {
    q.x = 0.0;
  }

  // Combustion: cooling fire fuel turns into billowing smoke soot!
  let burn = min(q.w, dt * 1.65);
  q.w = max(0.0, q.w - burn);
  q.z = max(0.0, q.z * exp(-dt * 2.1) + burn * 1.35);
  q.y = max(0.0, q.y * exp(-dt * 0.52) + burn * 1.15);

  // Live Fireball injection (world-space location; leaves true Lagrangian/Eulerian trail behind!)
  let fireOn = (params.u1.x & 2u) != 0u;
  if (fireOn && params.v9.w > 0.01) {
    let firePos = params.v8.xyz;
    let fireR = params.v8.w;
    let dFire = length(p - firePos);
    if (dFire < fireR * 1.6) {
      let core = smoothstep(fireR * 1.45, fireR * 0.15, dFire);
      let flick = 0.85 + 0.30 * vnoise3(p * 3.8 - vec3f(0.0, simTime * 5.2, 0.0));
      q.z = max(q.z, core * 1.35 * flick * params.v9.w);
      q.w = max(q.w, core * 0.95 * params.v9.w);
      q.y = max(q.y, smoothstep(fireR * 1.6, fireR * 0.5, dFire) * 0.35);
    }
  } else {
    q.z = 0.0; q.w = 0.0; q.y = 0.0;
  }

  // Clean fade at domain boundary
  let bEdge = min(p - SIM_MIN, SIM_MAX - p);
  let fade = smoothstep(0.0, 0.45, min(bEdge.x, min(bEdge.y, bEdge.z)));
  q *= fade;
  textureStore(fieldOut, vec3i(gid), clamp(q, vec4f(0.0), vec4f(2.0, 2.5, 2.0, 2.0)));
}
`;

// ============================================================================
// STAGE 2: Sparse Brick Pool Allocation + Unified 10^3 Padded Composite
// ============================================================================
export const SHADER_SPARSE_CLEAR = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read_write> bm: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < 16u) { bm[i] = 0u; }
  if (i < 2048u) { bm[BM_OFF_LUT + i] = INVALID_SLOT; }
  if (i < 256u) { bm[BM_OFF_MACRO + i] = 0u; }
}
`;

export const SHADER_SPARSE_ALLOC = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var simFieldTex: texture_3d<f32>;
@group(0) @binding(1) var linSamp: sampler;
@group(0) @binding(2) var<storage, read_write> bm: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let bIdx = gid.x;
  if (bIdx >= 2048u) { return; }
  let bx = i32(bIdx & 15u);
  let by = i32((bIdx >> 4u) & 7u);
  let bz = i32(bIdx >> 7u);
  let bMin = WORLD_MIN + vec3f(f32(bx), f32(by), f32(bz)) * BRICK_SPAN;
  let bCenter = bMin + vec3f(0.5 * BRICK_SPAN);
  let halfDiag = 0.5 * BRICK_SPAN * 1.74;

  // Quick conservative occupancy test across ALL 5 media + stone occluders!
  var hasStatic = false;
  if (sdOpaque(bCenter) < halfDiag + 0.12) { hasStatic = true; }
  if (!hasStatic && (sdJade(bCenter) < halfDiag + 0.12 || sdWax(bCenter) < halfDiag + 0.12)) { hasStatic = true; }
  if (!hasStatic && bMin.y < 1.15 && length(bCenter.xz) < 5.3) { hasStatic = true; } // water pool
  if (!hasStatic && bCenter.y > 1.3 && bCenter.y < 8.1 && length(bCenter.xz) < 7.6) {
    // Check 8 sub-corners for foliage canopy
    for (var oz = 0; oz < 2; oz++) {
      for (var oy = 0; oy < 2; oy++) {
        for (var ox = 0; ox < 2; ox++) {
          let ps = bMin + vec3f(0.25 + 0.5 * f32(ox), 0.25 + 0.5 * f32(oy), 0.25 + 0.5 * f32(oz)) * BRICK_SPAN;
          if (evalFoliageDensity(ps) > 0.01) { hasStatic = true; }
        }
      }
    }
  }

  var hasDyn = false;
  if (all(bCenter > SIM_MIN - vec3f(0.7)) && all(bCenter < SIM_MAX + vec3f(0.7))) {
    for (var oz = 0; oz < 2; oz++) {
      for (var oy = 0; oy < 2; oy++) {
        for (var ox = 0; ox < 2; ox++) {
          let ps = bMin + vec3f(0.25 + 0.5 * f32(ox), 0.25 + 0.5 * f32(oy), 0.25 + 0.5 * f32(oz)) * BRICK_SPAN;
          if (all(ps >= SIM_MIN) && all(ps <= SIM_MAX)) {
            let q = textureSampleLevel(simFieldTex, linSamp, simUVW(ps), 0.0);
            if ((q.x + q.y + q.z) > 0.004) { hasDyn = true; }
          }
        }
      }
    }
  }

  if (!hasStatic && !hasDyn) { return; }

  let slot = atomicAdd(&bm[BM_OFF_COUNTERS + 0u], 1u);
  if (slot >= MAX_BRICKS) {
    atomicAdd(&bm[BM_OFF_COUNTERS + 1u], 1u);
    return;
  }
  if (hasDyn) { atomicAdd(&bm[BM_OFF_COUNTERS + 3u], 1u); }

  atomicStore(&bm[BM_OFF_LUT + bIdx], slot);
  atomicStore(&bm[BM_OFF_SLOT2BRICK + slot], packBCoord(vec3i(bx, by, bz)));

  let mc = vec3u(u32(bx) >> 1u, u32(by) >> 1u, u32(bz) >> 1u);
  let sub = vec3u(u32(bx) & 1u, u32(by) & 1u, u32(bz) & 1u);
  let bit = 1u << (sub.x + (sub.y << 1u) + (sub.z << 2u));
  atomicOr(&bm[BM_OFF_MACRO + mc.x + mc.y * 8u + mc.z * 32u], bit);
}
`;

export const SHADER_SPARSE_FINALIZE = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read_write> bm: array<u32>;
@group(0) @binding(1) var<storage, read_write> indirectArgs: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let nActive = min(bm[BM_OFF_COUNTERS + 0u], MAX_BRICKS);
  bm[BM_OFF_COUNTERS + 0u] = nActive;
  // Indirect 0: 1 workgroup per active brick
  indirectArgs[0] = max(1u, nActive);
  indirectArgs[1] = 1u;
  indirectArgs[2] = 1u;
}
`;

export const SHADER_SPARSE_NEIGHBORS = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read_write> bm: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.x;
  let nActive = bm[BM_OFF_COUNTERS + 0u];
  if (slot >= nActive) { return; }
  let b = unpackBCoord(bm[BM_OFF_SLOT2BRICK + slot]);
  let base = BM_OFF_N27 + slot * 27u;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let nb = b + vec3i(dx, dy, dz);
        var nSlot = INVALID_SLOT;
        if (all(nb >= vec3i(0)) && all(nb < vec3i(GRID_BX, GRID_BY, GRID_BZ))) {
          nSlot = bm[BM_OFF_LUT + brickGridIdx(nb)];
        }
        bm[base + u32((dx + 1) + (dy + 1) * 3 + (dz + 1) * 9)] = nSlot;
      }
    }
  }
}
`;

// Unified 10^3 Padded Brick Composite: writes BOTH static SSS/Water/Foliage/Stone AND dynamic Eulerian Fire+Fog+Smoke
// directly into 10^3 padded atlas slots (zero separate border-copy pass!) + builds 64-bit 4^3 occMask!
export const SHADER_SPARSE_COMPOSITE = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var simFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var brickOpticsOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var brickEmitOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<storage, read_write> bm: array<atomic<u32>>;

var<workgroup> wgLo: atomic<u32>;
var<workgroup> wgHi: atomic<u32>;

@compute @workgroup_size(5, 5, 5)
fn main(
  @builtin(workgroup_id) wgid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let nActive = atomicLoad(&bm[BM_OFF_COUNTERS + 0u]);
  let slot = wgid.x;
  let validSlot = (slot < nActive);

  if (lidx == 0u) {
    atomicStore(&wgLo, 0u);
    atomicStore(&wgHi, 0u);
  }
  workgroupBarrier();

  if (validSlot) {
    let b = unpackBCoord(atomicLoad(&bm[BM_OFF_SLOT2BRICK + slot]));
    let bMin = WORLD_MIN + vec3f(b) * BRICK_SPAN;
    let tileBase = brickTileOrigin(slot) - vec3i(1); // [0..9]^3 atlas corner
    let simTime = params.v0.w;
    let smokeShadowOn = (params.u1.x & 16u) != 0u;

    // Each of the 5x5x5 = 125 threads fills a 2x2x2 block -> exact 10x10x10 padded brick!
    for (var oz = 0; oz < 2; oz++) {
      for (var oy = 0; oy < 2; oy++) {
        for (var ox = 0; ox < 2; ox++) {
          let pIdx = vec3i(lid) * 2 + vec3i(ox, oy, oz); // 0..9
          let vIdx = pIdx - vec3i(1);                    // -1..8 (core is 0..7)
          let p = bMin + (vec3f(vIdx) + vec3f(0.5)) * CELL_SZ;

          var sigmaT = 0.0;
          var sigmaS = vec3f(0.0);
          var emitRgb = vec3f(0.0);
          var dynTag = 0.0;

          if (sdOpaque(p) < 0.0) {
            sigmaT = 16.0;
            sigmaS = 16.0 * vec3f(0.45, 0.42, 0.37);
          } else if (sdJade(p) < 0.0) {
            sigmaT = JADE_SIGMA;
            sigmaS = JADE_SIGMA * JADE_ALBEDO;
          } else if (sdWax(p) < 0.0) {
            sigmaT = WAX_SIGMA;
            sigmaS = WAX_SIGMA * WAX_ALBEDO;
          } else {
            let rXZ = length(p.xz);
            if (p.y > 0.05 && rXZ < 4.10 && rXZ > 1.66 && p.y < waterSurfaceY(p.xz, simTime)) {
              sigmaT = WATER_SIGMA;
              sigmaS = WATER_SIGMA * WATER_ALBEDO;
            } else {
              let sigFol = evalFoliageDensity(p);
              if (sigFol > 0.001) {
                sigmaT += sigFol;
                sigmaS += sigFol * FOLIAGE_ALBEDO;
              }
              if (all(p >= SIM_MIN) && all(p <= SIM_MAX)) {
                let q = textureSampleLevel(simFieldTex, linSamp, simUVW(p), 0.0); // fog, smoke, temp, fuel
                let sigFog = q.x * 0.65;
                let sigSmoke = select(0.0, q.y * 2.10, smokeShadowOn);
                let firePow = max(0.0, q.z - 0.14);
                sigmaT += sigFog + sigSmoke + firePow * 0.25;
                sigmaS += sigFog * FOG_ALBEDO + sigSmoke * SMOKE_ALBEDO;
                if (firePow > 0.01) {
                  emitRgb = blackbodyRGB(q.z) * (firePow * 14.0);
                }
                dynTag = clamp(sigFog + sigSmoke + firePow, 0.0, 1.0);
              }
            }
          }

          textureStore(brickOpticsOut, tileBase + pIdx, vec4f(sigmaT, sigmaS));
          textureStore(brickEmitOut, tileBase + pIdx, vec4f(emitRgb, dynTag));

          // Core voxels [0..7]^3 populate the 4^3 64-bit occupancy mask!
          if ((sigmaT > 0.002 || any(emitRgb > vec3f(0.01))) && all(vIdx >= vec3i(0)) && all(vIdx < vec3i(8))) {
            let rc = vec3u(vIdx) >> vec3u(1u);
            let bitIdx = rc.x + (rc.y << 2u) + (rc.z << 4u);
            if (bitIdx < 32u) { atomicOr(&wgLo, 1u << bitIdx); }
            else { atomicOr(&wgHi, 1u << (bitIdx - 32u)); }
          }
        }
      }
    }
  }

  workgroupBarrier();
  if (validSlot && lidx == 0u) {
    let lo = atomicLoad(&wgLo);
    let hi = atomicLoad(&wgHi);
    atomicStore(&bm[BM_OFF_OCC + slot * 2u], lo);
    atomicStore(&bm[BM_OFF_OCC + slot * 2u + 1u], hi);
    if ((lo | hi) != 0u) {
      atomicAdd(&bm[BM_OFF_COUNTERS + 2u], countOneBits(lo) + countOneBits(hi));
    }
  }
}
`;

export const SHADER_SPARSE_DILATE = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read_write> bm: array<u32>;

fn occTestNbr(nBase: u32, c: vec3i) -> bool {
  let ox = select(0, select(1, -1, c.x < 0), (c.x < 0 || c.x >= 4));
  let oy = select(0, select(1, -1, c.y < 0), (c.y < 0 || c.y >= 4));
  let oz = select(0, select(1, -1, c.z < 0), (c.z < 0 || c.z >= 4));
  let nSlot = bm[nBase + u32((ox + 1) + (oy + 1) * 3 + (oz + 1) * 9)];
  if (nSlot == INVALID_SLOT) { return false; }
  let lc = vec3u(u32((c.x + 4) & 3), u32((c.y + 4) & 3), u32((c.z + 4) & 3));
  let bitIdx = lc.x + (lc.y << 2u) + (lc.z << 4u);
  let word = bm[BM_OFF_OCC + nSlot * 2u + (bitIdx >> 5u)];
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let slot = gid.x;
  let nActive = bm[BM_OFF_COUNTERS + 0u];
  if (slot >= nActive) { return; }
  let nBase = BM_OFF_N27 + slot * 27u;
  var lo = 0u; var hi = 0u;
  for (var lz = 0; lz < 4; lz++) {
    for (var ly = 0; ly < 4; ly++) {
      for (var lx = 0; lx < 4; lx++) {
        var hit = false;
        for (var oz = -1; oz <= 1; oz++) {
          for (var oy = -1; oy <= 1; oy++) {
            for (var ox = -1; ox <= 1; ox++) {
              if (occTestNbr(nBase, vec3i(lx + ox, ly + oy, lz + oz))) { hit = true; break; }
            }
            if (hit) { break; }
          }
          if (hit) { break; }
        }
        if (hit) {
          let bitIdx = u32(lx) + (u32(ly) << 2u) + (u32(lz) << 4u);
          if (bitIdx < 32u) { lo |= (1u << bitIdx); } else { hi |= (1u << (bitIdx - 32u)); }
        }
      }
    }
  }
  bm[BM_OFF_DIL + slot * 2u] = lo;
  bm[BM_OFF_DIL + slot * 2u + 1u] = hi;
}
`;

// ============================================================================
// STAGE 3: Unified Sparse Sun Transmittance + 8-Pass 14-Cone Multi-Bounce Pyramid
// ============================================================================
export const SHADER_SPARSE_SUN_TRANS = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickOpticsTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> bm: array<u32>;
@group(0) @binding(4) var<storage, read_write> brickSunOut: array<vec2u>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  if (slot >= bm[BM_OFF_COUNTERS + 0u]) { return; }
  let b = unpackBCoord(bm[BM_OFF_SLOT2BRICK + slot]);
  let pStart = WORLD_MIN + vec3f(b) * BRICK_SPAN + (vec3f(lid) + vec3f(0.5)) * RAD_CELL_SZ;
  let sunDir = params.v4.xyz;

  let hit = intersectBox(pStart, sunDir, WORLD_MIN, WORLD_MAX);
  let tEnd = hit.y;
  var tau = 0.0;
  if (tEnd > 0.01) {
    let invRd = safeInvDir(sunDir);
    var t = 0.08;
    var bCell = clamp(vec3i(floor((pStart + sunDir * t - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));
    for (var iter = 0; iter < 48; iter++) {
      if (t >= tEnd || tau > 9.0 || any(bCell < vec3i(0)) || any(bCell >= vec3i(16, 8, 16))) { break; }
      let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
      let mMask = macroMaskAt(mc, &bm);
      if (mMask == 0u) {
        let g = stepOutOf(mc * 2, 2, pStart, sunDir, invRd, WORLD_MIN, vec3f(BRICK_SPAN));
        t = max(t, g.tExit); bCell = g.cell; continue;
      }
      let gB = stepOutOf(bCell, 1, pStart, sunDir, invRd, WORLD_MIN, vec3f(BRICK_SPAN));
      let sub = vec3u(bCell) & vec3u(1u);
      if ((mMask & (1u << (sub.x + (sub.y << 1u) + (sub.z << 2u)))) != 0u) {
        let s = lookupBrickSlot(bCell, &bm);
        if (s != INVALID_SLOT) {
          let segLen = max(0.0, min(tEnd, gB.tExit) - t);
          if (segLen > 1e-4) {
            let nSub = clamp(i32(ceil(segLen * 3.2)), 1, 5);
            let dt = segLen / f32(nSub);
            for (var k = 0; k < nSub; k++) {
              let ps = pStart + sunDir * (t + (f32(k) + 0.5) * dt);
              tau += sampleSparseTexTrilinear(ps, s, bCell, brickOpticsTex, linSamp).r * dt;
            }
          }
        }
      }
      t = max(t, gB.tExit);
      bCell = gB.cell;
    }
  }
  let tSun = exp(-min(tau, 9.0));
  let cellIdx = slot * 64u + lid.x + (lid.y << 2u) + (lid.z << 4u);
  brickSunOut[cellIdx] = packHalf4(vec4f(tSun, sqrt(tSun), 1.0, 1.0));
}
`;

export const SHADER_SPARSE_DIRECT_MIP0 = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickOpticsTex: texture_3d<f32>;
@group(0) @binding(2) var brickEmitTex: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(4) var<storage, read> bm: array<u32>;
@group(0) @binding(5) var<storage, read_write> brickRadOut: array<vec2u>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  if (slot >= bm[BM_OFF_COUNTERS + 0u]) { return; }
  let cellIdx = slot * 64u + lid.x + (lid.y << 2u) + (lid.z << 4u);
  let base6 = cellIdx * 6u;

  if (!brickBitTest64(BM_OFF_OCC, slot, lid, &bm)) {
    for (var f = 0u; f < 6u; f++) { brickRadOut[base6 + f] = vec2u(0u); }
    return;
  }

  let tileOrig = brickTileOrigin(slot);
  let vBase = tileOrig + vec3i(lid * 2u);
  var sigmaT = 0.0;
  var sigmaS = vec3f(0.0);
  var emitRgb = vec3f(0.0);
  for (var oz = 0; oz < 2; oz++) {
    for (var oy = 0; oy < 2; oy++) {
      for (var ox = 0; ox < 2; ox++) {
        let vc = vBase + vec3i(ox, oy, oz);
        let op = textureLoad(brickOpticsTex, vc, 0);
        let em = textureLoad(brickEmitTex, vc, 0);
        sigmaT += op.r * 0.125;
        sigmaS += op.gba * 0.125;
        emitRgb += em.rgb * 0.125;
      }
    }
  }

  let b = unpackBCoord(bm[BM_OFF_SLOT2BRICK + slot]);
  let p = WORLD_MIN + vec3f(b) * BRICK_SPAN + (vec3f(lid) + vec3f(0.5)) * RAD_CELL_SZ;
  let caustK = select(1.0, evalWaterCausticFactor(p, params.v4.xyz, params.v0.w), ((params.u1.x & 8u) != 0u && p.y < 0.94));
  let tSun = unpackHalf4(brickSun[cellIdx]).r;
  let sunBase = sigmaS * params.v5.xyz * (tSun * caustK);
  let alpha0 = 1.0 - exp(-sigmaT * RAD_CELL_SZ);
  let integ = stepIntegFactor(sigmaT, RAD_CELL_SZ);
  let phases = array<f32, 6>(params.v6.x, params.v6.y, params.v6.z, params.v6.w, params.v7.x, params.v7.y);

  for (var f = 0u; f < 6u; f++) {
    let rad = (emitRgb + sunBase * phases[f]) * integ;
    brickRadOut[base6 + f] = packHalf4(vec4f(rad, alpha0));
  }
}
`;

export const SHADER_SPARSE_MIP12 = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read> brickRadIn: array<vec2u>;
@group(0) @binding(1) var<storage, read> bm: array<u32>;
@group(0) @binding(2) var<storage, read_write> radMips: array<vec2u>;

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn down8(c000: vec4f, c100: vec4f, c010: vec4f, c110: vec4f, c001: vec4f, c101: vec4f, c011: vec4f, c111: vec4f, f: u32) -> vec4f {
  if (f == 0u) { return 0.25 * (blendOver(c100, c000) + blendOver(c110, c010) + blendOver(c101, c001) + blendOver(c111, c011)); }
  if (f == 1u) { return 0.25 * (blendOver(c000, c100) + blendOver(c010, c110) + blendOver(c001, c101) + blendOver(c011, c111)); }
  if (f == 2u) { return 0.25 * (blendOver(c010, c000) + blendOver(c110, c100) + blendOver(c011, c001) + blendOver(c111, c101)); }
  if (f == 3u) { return 0.25 * (blendOver(c000, c010) + blendOver(c100, c110) + blendOver(c001, c011) + blendOver(c101, c111)); }
  if (f == 4u) { return 0.25 * (blendOver(c001, c000) + blendOver(c101, c100) + blendOver(c011, c010) + blendOver(c111, c110)); }
  return 0.25 * (blendOver(c000, c001) + blendOver(c100, c101) + blendOver(c010, c011) + blendOver(c110, c111));
}

@compute @workgroup_size(6, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  if (slot >= bm[BM_OFF_COUNTERS + 0u]) { return; }
  let f = lid.x;
  var m1: array<vec4f, 8>;
  for (var mz = 0u; mz < 2u; mz++) {
    for (var my = 0u; my < 2u; my++) {
      for (var mx = 0u; mx < 2u; mx++) {
        let bx = mx * 2u; let by = my * 2u; let bz = mz * 2u;
        let idx = (slot * 64u);
        let c000 = unpackHalf4(brickRadIn[(idx + (bx+0u) + ((by+0u)<<2u) + ((bz+0u)<<4u)) * 6u + f]);
        let c100 = unpackHalf4(brickRadIn[(idx + (bx+1u) + ((by+0u)<<2u) + ((bz+0u)<<4u)) * 6u + f]);
        let c010 = unpackHalf4(brickRadIn[(idx + (bx+0u) + ((by+1u)<<2u) + ((bz+0u)<<4u)) * 6u + f]);
        let c110 = unpackHalf4(brickRadIn[(idx + (bx+1u) + ((by+1u)<<2u) + ((bz+0u)<<4u)) * 6u + f]);
        let c001 = unpackHalf4(brickRadIn[(idx + (bx+0u) + ((by+0u)<<2u) + ((bz+1u)<<4u)) * 6u + f]);
        let c101 = unpackHalf4(brickRadIn[(idx + (bx+1u) + ((by+0u)<<2u) + ((bz+1u)<<4u)) * 6u + f]);
        let c011 = unpackHalf4(brickRadIn[(idx + (bx+0u) + ((by+1u)<<2u) + ((bz+1u)<<4u)) * 6u + f]);
        let c111 = unpackHalf4(brickRadIn[(idx + (bx+1u) + ((by+1u)<<2u) + ((bz+1u)<<4u)) * 6u + f]);
        let v = down8(c000, c100, c010, c110, c001, c101, c011, c111, f);
        let mi = mx + (my << 1u) + (mz << 2u);
        m1[mi] = v;
        radMips[RM_OFF_MIP1 + (slot * 8u + mi) * 6u + f] = packHalf4(v);
      }
    }
  }
  let m2 = down8(m1[0], m1[1], m1[2], m1[3], m1[4], m1[5], m1[6], m1[7], f);
  radMips[RM_OFF_MIP2 + slot * 6u + f] = packHalf4(m2);
}
`;

export const SHADER_SPARSE_MIP34 = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<storage, read> bm: array<u32>;
@group(0) @binding(1) var<storage, read_write> radMips: array<vec2u>;

fn blendOver(front: vec4f, back: vec4f) -> vec4f {
  let tF = 1.0 - clamp(front.a, 0.0, 1.0);
  return vec4f(front.rgb + tF * back.rgb, clamp(front.a + tF * back.a, 0.0, 1.0));
}

fn down8(c000: vec4f, c100: vec4f, c010: vec4f, c110: vec4f, c001: vec4f, c101: vec4f, c011: vec4f, c111: vec4f, f: u32) -> vec4f {
  if (f == 0u) { return 0.25 * (blendOver(c100, c000) + blendOver(c110, c010) + blendOver(c101, c001) + blendOver(c111, c011)); }
  if (f == 1u) { return 0.25 * (blendOver(c000, c100) + blendOver(c010, c110) + blendOver(c001, c101) + blendOver(c011, c111)); }
  if (f == 2u) { return 0.25 * (blendOver(c010, c000) + blendOver(c110, c100) + blendOver(c011, c001) + blendOver(c111, c101)); }
  if (f == 3u) { return 0.25 * (blendOver(c000, c010) + blendOver(c100, c110) + blendOver(c001, c011) + blendOver(c101, c111)); }
  if (f == 4u) { return 0.25 * (blendOver(c001, c000) + blendOver(c101, c100) + blendOver(c011, c010) + blendOver(c111, c110)); }
  return 0.25 * (blendOver(c000, c001) + blendOver(c100, c101) + blendOver(c010, c011) + blendOver(c110, c111));
}

fn readM2(b: vec3i, f: u32) -> vec4f {
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return vec4f(0.0); }
  return unpackHalf4(radMips[RM_OFF_MIP2 + slot * 6u + f]);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= 256u) { return; }
  let mx = i32(idx & 7u); let my = i32((idx >> 3u) & 3u); let mz = i32(idx >> 5u);
  let b0 = vec3i(mx * 2, my * 2, mz * 2);
  for (var f = 0u; f < 6u; f++) {
    let v = down8(
      readM2(b0 + vec3i(0,0,0), f), readM2(b0 + vec3i(1,0,0), f),
      readM2(b0 + vec3i(0,1,0), f), readM2(b0 + vec3i(1,1,0), f),
      readM2(b0 + vec3i(0,0,1), f), readM2(b0 + vec3i(1,0,1), f),
      readM2(b0 + vec3i(0,1,1), f), readM2(b0 + vec3i(1,1,1), f), f);
    radMips[RM_OFF_MIP3 + idx * 6u + f] = packHalf4(v);
  }
}
`;

export const SHADER_SPARSE_MULTIBOUNCE = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickOpticsTex: texture_3d<f32>;
@group(0) @binding(2) var brickEmitTex: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(4) var<storage, read> brickRadIn: array<vec2u>;
@group(0) @binding(5) var<storage, read> radMips: array<vec2u>;
@group(0) @binding(6) var<storage, read> bm: array<u32>;
@group(0) @binding(7) var<storage, read_write> brickRadOut: array<vec2u>;

fn fetchMipFace(p: vec3f, face: u32, level: i32) -> vec4f {
  if (any(p <= WORLD_MIN) || any(p >= WORLD_MAX)) { return vec4f(0.0); }
  if (level >= 3) {
    let mc = clamp(vec3i(floor((p - WORLD_MIN) / 2.56)), vec3i(0), vec3i(7, 3, 7));
    let idx = u32(mc.x) + u32(mc.y) * 8u + u32(mc.z) * 32u;
    return unpackHalf4(radMips[RM_OFF_MIP3 + idx * 6u + face]);
  }
  let b = clamp(vec3i(floor((p - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return vec4f(0.0); }
  if (level == 2) { return unpackHalf4(radMips[RM_OFF_MIP2 + slot * 6u + face]); }
  let bMin = WORLD_MIN + vec3f(b) * BRICK_SPAN;
  if (level == 1) {
    let lc = clamp(vec3i(floor((p - bMin) / 0.64)), vec3i(0), vec3i(1));
    let mi = u32(lc.x) + (u32(lc.y) << 1u) + (u32(lc.z) << 2u);
    return unpackHalf4(radMips[RM_OFF_MIP1 + (slot * 8u + mi) * 6u + face]);
  }
  let lc = clamp(vec3i(floor((p - bMin) * INV_RAD_CELL_SZ)), vec3i(0), vec3i(3));
  let ci = slot * 64u + u32(lc.x) + (u32(lc.y) << 2u) + (u32(lc.z) << 4u);
  return unpackHalf4(brickRadIn[ci * 6u + face]);
}

fn fetchMipDir(p: vec3f, propDir: vec3f, level: i32) -> vec4f {
  let w = propDir * propDir;
  let fx = select(1u, 0u, propDir.x >= 0.0);
  let fy = select(3u, 2u, propDir.y >= 0.0);
  let fz = select(5u, 4u, propDir.z >= 0.0);
  return fetchMipFace(p, fx, level) * w.x + fetchMipFace(p, fy, level) * w.y + fetchMipFace(p, fz, level) * w.z;
}

fn traceAxisCone(origin: vec3f, selfIdx6: u32, coneDir: vec3f, propFace: u32, sunDir: vec3f) -> vec3f {
  let selfSmp = unpackHalf4(brickRadIn[selfIdx6 + propFace]);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  let tHalf = sqrt(max(1e-5, 1.0 - aSelf));
  var accRad = selfSmp.rgb / (1.0 + tHalf);
  var trans = tHalf;

  var tC = array<f32, 6>(0.32, 0.72, 1.38, 2.50, 4.45, 7.60);
  var dt = array<f32, 6>(0.32, 0.48, 0.80, 1.44, 2.50, 3.80);
  var lv = array<i32, 6>(0,    1,    1,    2,    3,    3);
  var cs = array<f32, 6>(0.32, 0.64, 0.64, 1.28, 2.56, 2.56);

  for (var s = 0; s < 6; s++) {
    if (trans < 0.015) { break; }
    let p = origin + coneDir * tC[s];
    if (any(p <= WORLD_MIN) || any(p >= WORLD_MAX)) { break; }
    let smp = fetchMipFace(p, propFace, lv[s]);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let tStep = pow(max(1e-5, 1.0 - aMip), dt[s] / cs[s]);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.015) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.30) { envCol = vec3f(0.16, 0.17, 0.16); }
    accRad += trans * envCol;
  }
  return accRad;
}

fn traceDiagCone(origin: vec3f, selfIdx6: u32, coneDir: vec3f, sunDir: vec3f) -> vec3f {
  let propDir = -coneDir;
  let fx = select(1u, 0u, propDir.x >= 0.0);
  let fy = select(3u, 2u, propDir.y >= 0.0);
  let fz = select(5u, 4u, propDir.z >= 0.0);
  let selfSmp = (unpackHalf4(brickRadIn[selfIdx6 + fx]) + unpackHalf4(brickRadIn[selfIdx6 + fy]) + unpackHalf4(brickRadIn[selfIdx6 + fz])) * (1.0 / 3.0);
  let aSelf = clamp(selfSmp.a, 0.0, 0.9995);
  var trans = pow(max(1e-5, 1.0 - aSelf), 0.65);
  var accRad = select(selfSmp.rgb * 0.65, selfSmp.rgb * ((1.0 - trans) / aSelf), (aSelf > 1e-4));

  var tC = array<f32, 5>(0.42, 0.96, 1.90, 3.55, 6.40);
  var dt = array<f32, 5>(0.42, 0.68, 1.20, 2.10, 3.60);
  var lv = array<i32, 5>(0,    1,    2,    3,    3);
  var cs = array<f32, 5>(0.32, 0.64, 1.28, 2.56, 2.56);

  for (var s = 0; s < 5; s++) {
    if (trans < 0.015) { break; }
    let p = origin + coneDir * tC[s];
    if (any(p <= WORLD_MIN) || any(p >= WORLD_MAX)) { break; }
    let smp = fetchMipDir(p, propDir, lv[s]);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let tStep = pow(max(1e-5, 1.0 - aMip), dt[s] / cs[s]);
      accRad += trans * smp.rgb * ((1.0 - tStep) / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.015) {
    var envCol = skyRadiance(coneDir, sunDir);
    if (coneDir.y < -0.30) { envCol = vec3f(0.16, 0.17, 0.16); }
    accRad += trans * envCol;
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let slot = wgid.x;
  if (slot >= bm[BM_OFF_COUNTERS + 0u]) { return; }
  let isFinalMs = (params.u1.x & 1u) != 0u;
  let cellIdx = slot * 64u + lid.x + (lid.y << 2u) + (lid.z << 4u);
  let base6 = cellIdx * 6u;

  let isActive = select(brickBitTest64(BM_OFF_OCC, slot, lid, &bm), brickBitTest64(BM_OFF_DIL, slot, lid, &bm), isFinalMs);
  if (!isActive) {
    for (var f = 0u; f < 6u; f++) { brickRadOut[base6 + f] = vec2u(0u); }
    return;
  }

  let b = unpackBCoord(bm[BM_OFF_SLOT2BRICK + slot]);
  let origin = WORLD_MIN + vec3f(b) * BRICK_SPAN + (vec3f(lid) + vec3f(0.5)) * RAD_CELL_SZ;
  let sunDir = params.v4.xyz;

  let inPX = traceAxisCone(origin, base6, vec3f( 1, 0, 0), 1u, sunDir);
  let inNX = traceAxisCone(origin, base6, vec3f(-1, 0, 0), 0u, sunDir);
  let inPY = traceAxisCone(origin, base6, vec3f( 0, 1, 0), 3u, sunDir);
  let inNY = traceAxisCone(origin, base6, vec3f( 0,-1, 0), 2u, sunDir);
  let inPZ = traceAxisCone(origin, base6, vec3f( 0, 0, 1), 5u, sunDir);
  let inNZ = traceAxisCone(origin, base6, vec3f( 0, 0,-1), 4u, sunDir);
  let sumX = inPX + inNX; let sumY = inPY + inNY; let sumZ = inPZ + inNZ;

  let d = 0.57735027;
  let dPPP = traceDiagCone(origin, base6, vec3f( d, d, d), sunDir);
  let dPPN = traceDiagCone(origin, base6, vec3f( d, d,-d), sunDir);
  let dPNP = traceDiagCone(origin, base6, vec3f( d,-d, d), sunDir);
  let dPNN = traceDiagCone(origin, base6, vec3f( d,-d,-d), sunDir);
  let dNPP = traceDiagCone(origin, base6, vec3f(-d, d, d), sunDir);
  let dNPN = traceDiagCone(origin, base6, vec3f(-d, d,-d), sunDir);
  let dNNP = traceDiagCone(origin, base6, vec3f(-d,-d, d), sunDir);
  let dNNN = traceDiagCone(origin, base6, vec3f(-d,-d,-d), sunDir);

  let dToPX = dNPP + dNPN + dNNP + dNNN;
  let dToNX = dPPP + dPPN + dPNP + dPNN;
  let dToPY = dPNP + dPNN + dNNP + dNNN;
  let dToNY = dPPP + dPPN + dNPP + dNPN;
  let dToPZ = dPPN + dPNN + dNPN + dNNN;
  let dToNZ = dPPP + dPNP + dNPP + dNNP;

  var ms = array<vec3f, 6>(
    inNX * HG14_CARD_FWD + inPX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + dToPX * HG14_DIAG_FWD + dToNX * HG14_DIAG_BACK,
    inPX * HG14_CARD_FWD + inNX * HG14_CARD_BACK + (sumY + sumZ) * HG14_CARD_SIDE + dToNX * HG14_DIAG_FWD + dToPX * HG14_DIAG_BACK,
    inNY * HG14_CARD_FWD + inPY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + dToPY * HG14_DIAG_FWD + dToNY * HG14_DIAG_BACK,
    inPY * HG14_CARD_FWD + inNY * HG14_CARD_BACK + (sumX + sumZ) * HG14_CARD_SIDE + dToNY * HG14_DIAG_FWD + dToPY * HG14_DIAG_BACK,
    inNZ * HG14_CARD_FWD + inPZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + dToPZ * HG14_DIAG_FWD + dToNZ * HG14_DIAG_BACK,
    inPZ * HG14_CARD_FWD + inNZ * HG14_CARD_BACK + (sumX + sumY) * HG14_CARD_SIDE + dToNZ * HG14_DIAG_FWD + dToPZ * HG14_DIAG_BACK
  );

  if (isFinalMs) {
    for (var f = 0u; f < 6u; f++) { brickRadOut[base6 + f] = packHalf4(vec4f(ms[f], 1.0)); }
    return;
  }

  let tileOrig = brickTileOrigin(slot);
  let vBase = tileOrig + vec3i(lid * 2u);
  var sigmaT = 0.0; var sigmaS = vec3f(0.0); var emitRgb = vec3f(0.0);
  for (var oz = 0; oz < 2; oz++) {
    for (var oy = 0; oy < 2; oy++) {
      for (var ox = 0; ox < 2; ox++) {
        let vc = vBase + vec3i(ox, oy, oz);
        let op = textureLoad(brickOpticsTex, vc, 0);
        let em = textureLoad(brickEmitTex, vc, 0);
        sigmaT += op.r * 0.125; sigmaS += op.gba * 0.125; emitRgb += em.rgb * 0.125;
      }
    }
  }
  let caustK = select(1.0, evalWaterCausticFactor(origin, sunDir, params.v0.w), ((params.u1.x & 8u) != 0u && origin.y < 0.94));
  let tSun = unpackHalf4(brickSun[cellIdx]).r;
  let sunBase = sigmaS * params.v5.xyz * (tSun * caustK);
  let alpha0 = 1.0 - exp(-sigmaT * RAD_CELL_SZ);
  let integ = stepIntegFactor(sigmaT, RAD_CELL_SZ);
  let phases = array<f32, 6>(params.v6.x, params.v6.y, params.v6.z, params.v6.w, params.v7.x, params.v7.y);

  for (var f = 0u; f < 6u; f++) {
    let rad = (emitRgb + sunBase * phases[f] + sigmaS * ms[f]) * integ;
    brickRadOut[base6 + f] = packHalf4(vec4f(rad, alpha0));
  }
}
`;

// ============================================================================
// STAGE 4A: Half-Res Sparse Volumetric March (Fire + Fog + Foliage + Water + Jade/Wax SSS)
// ============================================================================
export const SHADER_PRIMARY_HALF = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var brickOpticsTex: texture_3d<f32>;
@group(0) @binding(2) var brickEmitTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(5) var<storage, read> brickRadFinal: array<vec2u>;
@group(0) @binding(6) var<storage, read> bm: array<u32>;
@group(0) @binding(7) var volHalfRadOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var volHalfGuideOut: texture_storage_2d<rgba16float, write>;

fn sampleWorldSunSqrt(p: vec3f) -> f32 {
  let b = vec3i(floor((p - WORLD_MIN) * INV_BRICK_SPAN));
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return 1.0; }
  return sampleSparseSunSqrt(p, slot, b, &brickSun, &bm);
}

fn sampleWorldRad(p: vec3f, propDir: vec3f) -> vec3f {
  let b = vec3i(floor((p - WORLD_MIN) * INV_BRICK_SPAN));
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return vec3f(0.0); }
  return sampleSparseRadDir(p, propDir, slot, b, &brickRadFinal, &bm);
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
  let mbOn = params.v5.w > 0.5;
  let causticsOn = (params.u1.x & 8u) != 0u;
  let invRd = safeInvDir(rd);

  let tOp = intersectOpaqueBracket(ro, rd, 0.015, 34.0);
  let hasOp = (tOp > 0.0);
  let tLimit = select(34.0, tOp, hasOp);

  let boxHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
  let tVolStart = max(0.015, boxHit.x);
  let tVolEnd = min(tLimit, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;
  var mediaClass: u32 = select(0u, 1u, hasOp); // 0=sky, 1=stone, 2=jade, 3=wax, 4=water
  var tFirstSurf = tLimit;
  var transAtFirstSurf = 1.0;
  var hitJade = false;
  var hitWax = false;
  var hitWater = false;

  if (tVolEnd > tVolStart) {
    let phaseSun = phaseHG(dot(sunDir, rd), HG_G);
    let propDir = -rd;
    let jitter = ign(gid.x, gid.y);

    let bSculpt = intersectBox(ro, rd, vec3f(-1.95, 1.40, -1.05), vec3f(1.95, 3.85, 1.05));
    let scT0 = max(tVolStart, bSculpt.x);
    let scT1 = min(tVolEnd, bSculpt.y);
    let hasSculptSeg = (scT1 > scT0 + 0.002);
    var didSculptSeg = false;

    var t = tVolStart;
    var bCell = clamp(vec3i(floor((ro + rd * t - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));

    for (var iter = 0; iter < 80; iter++) {
      if (t >= tVolEnd || trans < 0.004 || any(bCell < vec3i(0)) || any(bCell >= vec3i(16, 8, 16))) { break; }

      if (hasSculptSeg && !didSculptSeg && t >= scT0 - 0.001) {
        didSculptSeg = true;
        var ts = max(t, scT0);
        var inStep = 0;
        var cachedMs = vec3f(0.0);
        var cachedTSFar = 1.0;
        for (var k = 0; k < 112; k++) {
          if (ts >= scT1 || trans < 0.005) { break; }
          let ps = ro + rd * ts;
          let dJ = sdJade(ps);
          let dW = sdWax(ps);
          let dJW = min(dJ, dW);
          if (dJW > 0.0025) {
            let stepAir = min(scT1 - ts, max(0.005, min(dJW * 0.88, 0.14)));
            if (dJW > 0.18) {
              let pMid = ro + rd * (ts + 0.5 * stepAir);
              let mb = vec3i(floor((pMid - WORLD_MIN) * INV_BRICK_SPAN));
              let ms = lookupBrickSlot(mb, &bm);
              if (ms != INVALID_SLOT) {
                let op = sampleSparseTexTrilinear(pMid, ms, mb, brickOpticsTex, linSamp);
                let em = sampleSparseTexTrilinear(pMid, ms, mb, brickEmitTex, linSamp);
                if ((op.r > 0.002 && op.r < 3.5) || any(em.rgb > vec3f(0.01))) {
                  let tS = sampleSparseSunSqrt(pMid, ms, mb, &brickSun, &bm);
                  let msR = select(vec3f(0.0), sampleSparseRadDir(pMid, propDir, ms, mb, &brickRadFinal, &bm), mbOn);
                  let src = em.rgb + op.gba * (sunCol * (tS * tS * phaseSun) + msR);
                  accRad += trans * src * stepIntegFactor(op.r, stepAir);
                  trans *= exp(-op.r * stepAir);
                }
              }
            }
            ts += stepAir;
            inStep = 0;
            continue;
          }
          let isJade = (dJ <= dW);
          if (isJade && !hitJade) {
            hitJade = true;
            let F = fresnelSchlick(max(0.0, dot(jadeNormal(ps), -rd)), 0.055);
            if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 2u; transAtFirstSurf = trans; }
            trans *= (1.0 - F);
          } else if (!isJade && !hitWax) {
            hitWax = true;
            let F = fresnelSchlick(max(0.0, dot(waxNormal(ps), -rd)), 0.04);
            if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 3u; transAtFirstSurf = trans; }
            trans *= (1.0 - F);
          }
          let dtIn = min(scT1 - ts, 0.022);
          let pIn = ro + rd * (ts + 0.5 * dtIn);
          let stIn = select(WAX_SIGMA, JADE_SIGMA, isJade);
          let ssIn = stIn * select(WAX_ALBEDO, JADE_ALBEDO, isJade);
          let tauLoc = marchSculptTau(pIn, sunDir, 0.28, 3);
          if ((inStep & 3) == 0) {
            cachedTSFar = sampleWorldSunSqrt(pIn + sunDir * 0.28);
            cachedMs = select(vec3f(0.0), sampleWorldRad(pIn, propDir), mbOn);
          }
          inStep++;
          let tSun = exp(-tauLoc) * (cachedTSFar * cachedTSFar);
          accRad += trans * (ssIn * (sunCol * (tSun * phaseSun) + cachedMs)) * stepIntegFactor(stIn, dtIn);
          trans *= exp(-stIn * dtIn);
          ts += dtIn;
        }
        t = scT1;
        bCell = clamp(vec3i(floor((ro + rd * t - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));
        continue;
      }

      let mc = vec3i(bCell.x >> 1u, bCell.y >> 1u, bCell.z >> 1u);
      let mMask = macroMaskAt(mc, &bm);
      if (mMask == 0u) {
        let g = stepOutOf(mc * 2, 2, ro, rd, invRd, WORLD_MIN, vec3f(BRICK_SPAN));
        if (hasSculptSeg && !didSculptSeg && scT0 < g.tExit) {
          t = scT0; bCell = clamp(vec3i(floor((ro + rd * t - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15)); continue;
        }
        t = max(t, g.tExit); bCell = g.cell; continue;
      }

      let gB = stepOutOf(bCell, 1, ro, rd, invRd, WORLD_MIN, vec3f(BRICK_SPAN));
      var tBEnd = min(tVolEnd, gB.tExit);
      var clampedToSculpt = false;
      if (hasSculptSeg && !didSculptSeg && scT0 < tBEnd) { tBEnd = scT0; clampedToSculpt = true; }

      let sub = vec3u(bCell) & vec3u(1u);
      if ((mMask & (1u << (sub.x + (sub.y << 1u) + (sub.z << 2u)))) != 0u) {
        let slot = lookupBrickSlot(bCell, &bm);
        if (slot != INVALID_SLOT) {
          let loD = bm[BM_OFF_DIL + slot * 2u];
          let hiD = bm[BM_OFF_DIL + slot * 2u + 1u];
          if ((loD | hiD) != 0u) {
            let bMinW = WORLD_MIN + vec3f(bCell) * BRICK_SPAN;
            var tc = t;
            var lc = clamp(vec3i(floor((ro + rd * tc - bMinW) * INV_RAD_CELL_SZ)), vec3i(0), vec3i(3));
            var hasPrevL = false;
            var prevSun = 1.0;
            var prevMs = vec3f(0.0);
            let fireEnabled = (params.u1.x & 2u) != 0u;
            for (var ci = 0; ci < 16; ci++) {
              if (tc >= tBEnd || trans < 0.005 || any(lc < vec3i(0)) || any(lc >= vec3i(4))) { break; }
              let gC = stepOutOf(lc, 1, ro, rd, invRd, bMinW, vec3f(RAD_CELL_SZ));
              let occ = brickBitTest64(BM_OFF_DIL, slot, vec3u(lc), &bm);
              lc = gC.cell;
              if (!occ) { tc = max(tc, gC.tExit); hasPrevL = false; continue; }
              let tCEnd = min(tBEnd, gC.tExit);
              let segLen = max(0.0, tCEnd - tc);
              if (segLen > 1e-5) {
                var sun0 = prevSun;
                var ms0 = prevMs;
                if (!hasPrevL) {
                  let p0 = ro + rd * tc;
                  sun0 = sampleSparseSunSqrt(p0, slot, bCell, &brickSun, &bm);
                  ms0 = select(vec3f(0.0), sampleSparseRadDir(p0, propDir, slot, bCell, &brickRadFinal, &bm), mbOn);
                }
                let p1 = ro + rd * tCEnd;
                let sun1 = sampleSparseSunSqrt(p1, slot, bCell, &brickSun, &bm);
                let ms1 = select(vec3f(0.0), sampleSparseRadDir(p1, propDir, slot, bCell, &brickRadFinal, &bm), mbOn);
                prevSun = sun1;
                prevMs = ms1;
                hasPrevL = true;

                let nSub = select(1, 2, segLen > 0.22);
                let dt = segLen / f32(nSub);
                let invN = 1.0 / f32(nSub);
                for (var s = 0; s < nSub; s++) {
                  if (trans < 0.005) { break; }
                  let uCell = (f32(s) + 0.42 + 0.16 * jitter) * invN;
                  let ts = tc + uCell * segLen;
                  let ps = ro + rd * ts;
                  var st = 0.0; var ss = vec3f(0.0); var em = vec3f(0.0);
                  var isWaterPt = false;
                  if (ps.y < 0.96 && ps.y > 0.05) {
                    let rXZ = length(ps.xz);
                    if (rXZ < 4.10 && rXZ > 1.66 && ps.y < waterSurfaceY(ps.xz, simTime)) {
                      isWaterPt = true;
                      if (!hitWater) {
                        hitWater = true;
                        let F = fresnelSchlick(max(0.0, dot(waterNormal(ps.xz, simTime), -rd)), 0.02);
                        if (ts < tFirstSurf) { tFirstSurf = ts; mediaClass = 4u; transAtFirstSurf = trans; }
                        trans *= (1.0 - F);
                      }
                      st = WATER_SIGMA;
                      ss = WATER_SIGMA * WATER_ALBEDO;
                    }
                  }
                  if (!isWaterPt && ps.y > 0.22 && (!hasOp || (tLimit - ts) > 0.12)) {
                    let op = sampleSparseTexTrilinear(ps, slot, bCell, brickOpticsTex, linSamp);
                    var dynTag = 0.0;
                    if (fireEnabled && all(ps >= SIM_MIN) && all(ps <= SIM_MAX)) {
                      let eS = sampleSparseTexTrilinear(ps, slot, bCell, brickEmitTex, linSamp);
                      em = eS.rgb;
                      dynTag = eS.a;
                    }
                    if (op.r > 0.002 && op.r < 6.5) {
                      let isFol = (ps.y > 1.85) && (op.b > op.a * 1.65) && (dynTag < 0.08);
                      let albMean = (op.g + op.b + op.a) / max(3.0 * op.r, 1e-5);
                      let isStoneBleed = (!isFol) && (dynTag < 0.02) && (albMean < 0.68 || op.r > 1.8);
                      if (!isStoneBleed) {
                        let gain = select(1.0, smoothstep(0.60, 2.10, op.r), isFol);
                        st = op.r * gain;
                        ss = op.gba * gain;
                      }
                    }
                  }
                  if (st > 0.001 || any(em > vec3f(0.005))) {
                    let tSunSq = mix(sun0, sun1, uCell);
                    let caustW = select(1.0, evalWaterCausticFactor(ps, sunDir, simTime), (causticsOn && isWaterPt));
                    let msR = mix(ms0, ms1, uCell);
                    let src = em + ss * (sunCol * (tSunSq * tSunSq * phaseSun * caustW) + msR);
                    accRad += trans * src * stepIntegFactor(st, dt);
                    trans *= exp(-st * dt);
                  }
                }
              }
              tc = max(tc, gC.tExit);
            }
          }
        }
      }
      if (clampedToSculpt) {
        t = tBEnd;
        bCell = clamp(vec3i(floor((ro + rd * t - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));
      } else {
        t = max(t, gB.tExit);
        bCell = gB.cell;
      }
    }
  }

  textureStore(volHalfRadOut, vec2i(gid.xy), vec4f(accRad, trans));
  textureStore(volHalfGuideOut, vec2i(gid.xy), vec4f(tLimit, f32(mediaClass), tFirstSurf, transAtFirstSurf));
}
`;

// ============================================================================
// STAGE 4B: Full-Res Crisp Analytic Surfaces + Sparse Pyramid GI + Bilateral Composite
// ============================================================================
export const SHADER_COMP_FULL = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> brickSun: array<vec2u>;
@group(0) @binding(2) var<storage, read> brickRadFinal: array<vec2u>;
@group(0) @binding(3) var<storage, read> bm: array<u32>;
@group(0) @binding(4) var volHalfRadTex: texture_2d<f32>;
@group(0) @binding(5) var volHalfGuideTex: texture_2d<f32>;
@group(0) @binding(6) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var maskOut: texture_storage_2d<rgba16float, write>;

fn sampleWorldSunComp(p: vec3f) -> f32 {
  let b = vec3i(floor((p - WORLD_MIN) * INV_BRICK_SPAN));
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return 1.0; }
  let s = sampleSparseSunSqrt(p, slot, b, &brickSun, &bm);
  return s * s;
}

fn sampleWorldRadComp(p: vec3f, propDir: vec3f) -> vec3f {
  let b = vec3i(floor((p - WORLD_MIN) * INV_BRICK_SPAN));
  let slot = lookupBrickSlot(b, &bm);
  if (slot == INVALID_SLOT) { return vec3f(0.0); }
  return sampleSparseRadDir(p, propDir, slot, b, &brickRadFinal, &bm);
}

fn evalFresnelComp(pSurf: vec3f, nrm: vec3f, rd: vec3f, rough: f32, f0: f32, sunDir: vec3f, sunCol: vec3f, mbOn: bool) -> vec3f {
  let viewDir = -rd;
  let reflDir = reflect(rd, nrm);
  let F = fresnelSchlick(max(0.0, dot(nrm, viewDir)), f0);
  var envCol = skyRadiance(reflDir, sunDir);
  if (mbOn) {
    let pProbe = pSurf + reflDir * 1.1;
    if (all(pProbe > WORLD_MIN) && all(pProbe < WORLD_MAX)) {
      envCol = mix(envCol * 0.60, sampleWorldRadComp(pProbe, -reflDir) * 2.4, 0.50);
    }
  }
  var specDirect = vec3f(0.0);
  if (dot(nrm, sunDir) > 0.0) {
    let tS = sampleWorldSunComp(pSurf + nrm * 0.05);
    specDirect += sunCol * (tS * ggxSpec(nrm, viewDir, sunDir, rough, f0));
  }
  // Fireball specular glint on glossy jade/wax/water!
  if ((params.u1.x & 2u) != 0u && params.v9.w > 0.01) {
    let toF = params.v8.xyz - pSurf;
    let d2 = dot(toF, toF);
    let dirF = toF / sqrt(max(1e-4, d2));
    if (dot(nrm, dirF) > 0.0) {
      let fIrr = vec3f(14.0, 5.2, 1.0) * (params.v9.w / max(d2, 0.15));
      specDirect += fIrr * ggxSpec(nrm, viewDir, dirF, rough, f0);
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
  let mbOn = params.v5.w > 0.5;
  let causticsOn = (params.u1.x & 8u) != 0u;

  let hDims = vec2i(textureDimensions(volHalfRadTex));
  let hc = uv * vec2f(hDims) - vec2f(0.5);
  let h0 = vec2i(floor(hc));
  let frac = clamp(hc - vec2f(h0), vec2f(0.0), vec2f(1.0));
  let maxH = hDims - vec2i(1);

  let p00 = clamp(h0 + vec2i(0,0), vec2i(0), maxH);
  let p10 = clamp(h0 + vec2i(1,0), vec2i(0), maxH);
  let p01 = clamp(h0 + vec2i(0,1), vec2i(0), maxH);
  let p11 = clamp(h0 + vec2i(1,1), vec2i(0), maxH);
  let r00 = textureLoad(volHalfRadTex, p00, 0); let g00 = textureLoad(volHalfGuideTex, p00, 0);
  let r10 = textureLoad(volHalfRadTex, p10, 0); let g10 = textureLoad(volHalfGuideTex, p10, 0);
  let r01 = textureLoad(volHalfRadTex, p01, 0); let g01 = textureLoad(volHalfGuideTex, p01, 0);
  let r11 = textureLoad(volHalfRadTex, p11, 0); let g11 = textureLoad(volHalfGuideTex, p11, 0);

  let minTOp = min(min(g00.x, g10.x), min(g01.x, g11.x));
  let maxTOp = max(max(g00.x, g10.x), max(g01.x, g11.x));
  let tOpStart = select(0.015, max(0.015, minTOp - 0.35), (maxTOp < 33.5 && (maxTOp - minTOp) < 0.90));
  let tOp = intersectOpaqueBracket(ro, rd, tOpStart, 34.0);
  let hasOp = (tOp > 0.0);
  let tLimit = select(34.0, tOp, hasOp);

  var mediaClass: u32 = select(0u, 1u, hasOp);
  var tFirstSurf = tLimit;
  var pFirstSurf = vec3f(0.0);
  var nFirstSurf = vec3f(0.0, 1.0, 0.0);

  let bSculpt = intersectBox(ro, rd, vec3f(-1.95, 1.40, -1.05), vec3f(1.95, 3.85, 1.05));
  let scT0 = max(0.015, bSculpt.x);
  let scT1 = min(tLimit, bSculpt.y);
  if (scT1 > scT0 + 0.002) {
    var ts = scT0;
    for (var k = 0; k < 56; k++) {
      if (ts >= scT1) { break; }
      let ps = ro + rd * ts;
      let dJ = sdJade(ps);
      let dW = sdWax(ps);
      let dJW = min(dJ, dW);
      if (dJW < 0.0025) {
        tFirstSurf = ts; pFirstSurf = ps;
        if (dJ <= dW) { mediaClass = 2u; nFirstSurf = jadeNormal(ps); }
        else { mediaClass = 3u; nFirstSurf = waxNormal(ps); }
        break;
      }
      ts += max(0.005, dJW * 0.90);
    }
  }

  if (abs(rd.y) > 1e-4) {
    let tPlane = (0.92 - ro.y) / rd.y;
    if (tPlane > 0.015 && tPlane < tFirstSurf) {
      let pw = ro + rd * tPlane;
      if (length(pw.xz) < 4.10 && length(pw.xz) > 1.66) {
        let tRef = tPlane + (waterSurfaceY(pw.xz, simTime) - pw.y) / rd.y;
        if (tRef > 0.015 && tRef < tFirstSurf) {
          let pRef = ro + rd * tRef;
          if (length(pRef.xz) < 4.10 && length(pRef.xz) > 1.66) {
            mediaClass = 4u; tFirstSurf = tRef; pFirstSurf = pRef; nFirstSurf = waterNormal(pRef.xz, simTime);
          }
        }
      }
    }
  }

  var rads = array<vec4f, 4>(r00, r10, r01, r11);
  var guides = array<vec4f, 4>(g00, g10, g01, g11);
  var wBils = array<f32, 4>((1.0 - frac.x) * (1.0 - frac.y), frac.x * (1.0 - frac.y), (1.0 - frac.x) * frac.y, frac.x * frac.y);

  var radSum = vec4f(0.0); var tBeforeSum = 0.0; var wSum = 0.0;
  var bestScore = 1e9; var bestRad = vec4f(0.0, 0.0, 0.0, 1.0); var bestTBefore = 1.0;
  for (var k = 0; k < 4; k++) {
    let gH = guides[k];
    let sameClass = (u32(gH.y + 0.5) == mediaClass);
    let dz = abs(tFirstSurf - gH.z);
    let score = dz + select(20.0, 0.0, sameClass);
    if (score < bestScore) { bestScore = score; bestRad = rads[k]; bestTBefore = gH.w; }
    let sigmaZ = max(0.16, min(tFirstSurf, gH.z) * 0.055);
    let dNorm = dz / sigmaZ;
    let wZ = exp(-0.5 * dNorm * dNorm) * select(0.008, 1.0, sameClass);
    let w = wBils[k] * wZ;
    radSum += rads[k] * w; tBeforeSum += gH.w * w; wSum += w;
  }
  let vol = select(bestRad, radSum / wSum, wSum > 1e-4);
  let tBefore = clamp(select(bestTBefore, tBeforeSum / wSum, wSum > 1e-4), 0.0, 1.0);
  var accRad = vol.rgb;
  let trans = clamp(vol.a, 0.0, 1.0);

  if (mediaClass == 2u) { accRad += tBefore * evalFresnelComp(pFirstSurf, nFirstSurf, rd, 0.14, 0.055, sunDir, sunCol, mbOn); }
  else if (mediaClass == 3u) { accRad += tBefore * evalFresnelComp(pFirstSurf, nFirstSurf, rd, 0.24, 0.04, sunDir, sunCol, mbOn); }
  else if (mediaClass == 4u) { accRad += tBefore * evalFresnelComp(pFirstSurf, nFirstSurf, rd, 0.08, 0.02, sunDir, sunCol, mbOn); }

  var bgCol = skyRadiance(rd, sunDir);
  if (hasOp && trans > 0.004) {
    let pHit = ro + rd * tOp;
    let nrm = opaqueNormal(pHit);
    let alb = opaqueAlbedo(pHit, nrm);
    let pOff = pHit + nrm * 0.04;

    let ndlSun = max(0.0, dot(nrm, sunDir));
    let tS = select(1.0, sampleWorldSunComp(pOff), (all(pOff > WORLD_MIN) && all(pOff < WORLD_MAX)));
    var directS = vec3f(0.0);
    if (ndlSun > 0.0 && tS > 0.008) {
      if (intersectOpaqueShadow(pOff, sunDir, 22.0) < 0.0) {
        let caustF = select(1.0, evalWaterCausticFactor(pHit, sunDir, simTime), (causticsOn && pHit.y < 0.94));
        directS = (alb * (1.0 / PI)) * sunCol * (ndlSun * tS * caustF);
      }
    }
    var indCol = alb * skyRadiance(normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.35)), sunDir) * 0.35;
    if (mbOn && all(pOff > WORLD_MIN) && all(pOff < WORLD_MAX)) {
      let pyrGi = sampleWorldRadComp(pOff + nrm * 0.18, -nrm);
      indCol = alb * (pyrGi * 2.25 + skyRadiance(nrm, sunDir) * 0.12);
    }
    bgCol = directS + indCol;
  }

  // Optional sparse brick wireframe overlay
  var finalRad = accRad + trans * bgCol;
  if (params.v7.w > 0.5) {
    let bHit = intersectBox(ro, rd, WORLD_MIN, WORLD_MAX);
    if (bHit.y > max(0.01, bHit.x)) {
      let tW = min(tLimit, bHit.x + 0.05);
      let invR = safeInvDir(rd);
      var tt = max(0.05, bHit.x);
      var bc = clamp(vec3i(floor((ro + rd * tt - WORLD_MIN) * INV_BRICK_SPAN)), vec3i(0), vec3i(15, 7, 15));
      for (var i = 0; i < 36; i++) {
        if (tt >= tLimit || any(bc < vec3i(0)) || any(bc >= vec3i(16, 8, 16))) { break; }
        let g = stepOutOf(bc, 1, ro, rd, invR, WORLD_MIN, vec3f(BRICK_SPAN));
        if (lookupBrickSlot(bc, &bm) != INVALID_SLOT) {
          let pE = ro + rd * g.tExit;
          let loc = fract((pE - WORLD_MIN) * INV_BRICK_SPAN);
          let edge = min(min(min(loc.x, 1.0 - loc.x), min(loc.y, 1.0 - loc.y)), min(loc.z, 1.0 - loc.z));
          if (edge < 0.025) { finalRad = mix(finalRad, vec3f(0.25, 0.95, 0.72), 0.38); break; }
        }
        tt = max(tt, g.tExit); bc = g.cell;
      }
    }
  }

  let mSss = select(0.0, 1.0, (mediaClass == 2u || mediaClass == 3u));
  let mWat = select(0.0, 1.0, (mediaClass == 4u));
  let mStone = select(0.0, 1.0, (mediaClass == 1u));
  textureStore(hdrOut, vec2i(gid.xy), vec4f(finalRad, 1.0));
  textureStore(maskOut, vec2i(gid.xy), vec4f(mSss, mWat, mStone, 1.0 - trans));
}
`;

export const SHADER_PRESENT = /* wgsl */`
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VsOut;
  o.pos = vec4f(p[vid], 0.0, 1.0);
  o.uv = vec2f(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
  return o;
}

@fragment fn fsMain(in: VsOut) -> @location(0) vec4f {
  let isSplit = (params.u1.x & 32u) != 0u;
  let splitX = params.v7.z;
  let hdr = select(
    textureSampleLevel(leftTex, linSamp, in.uv, 0.0).rgb,
    textureSampleLevel(rightTex, linSamp, in.uv, 0.0).rgb,
    (isSplit && in.uv.x > splitX)
  );
  var col = linearToSrgb(acesTonemap(hdr * params.v3.w));
  if (isSplit && abs(in.uv.x - splitX) < 0.0016) {
    col = vec3f(0.98, 0.84, 0.32);
  }
  return vec4f(col, 1.0);
}
`;

export const SHADER_COPY_TEX = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dstBuf: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(srcTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  dstBuf[gid.y * dims.x + gid.x] = textureLoad(srcTex, vec2i(gid.xy), 0);
}
`;
