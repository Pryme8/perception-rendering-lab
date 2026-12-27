// Shaders for resonant/levelset-fast.html — Frontier 1:
// Sub-1.5ms Hardware-Z-Bracketed + Surface-Band-Culled + 16KB 64-Bit Brick-Bitmask
// Unser C^2 Cubic B-Spline Implicit Zero-Level-Set (F(t) = 0) SPH Liquid with Live Crystal Refraction & RGB9E5 Surfel GI.
//
// Hard WebGPU constraints enforced in every stage:
//   - <= 8 storage buffers per stage
//   - Workgroup shared memory <= 16,384 B (max used: 4,096 B in csScore; 0 B in csLevelSetFast!)
//   - MRT <= 32 B/sample (rgba16float + rgba32float = 24 B/sample)
//   - Zero WGSL reserved keywords, parenthesized select(), strict WGSL uniformity, var arrays.

// ============================================================ 0. Crack-Free 256-Case Marching Cubes Tables
export const MC_CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1],
  [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1],
];
export const MC_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

export function buildMarchingCubesTables() {
  const FACES_OUT = [
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [3, 2, 6, 7], [0, 3, 7, 4], [1, 5, 6, 2],
  ];
  const edgeOf = (a, b) => MC_EDGES.findIndex(([u, v]) => (u === a && v === b) || (u === b && v === a));
  const edgeTable = new Uint32Array(256);
  const triTable = new Int32Array(256 * 16).fill(-1);
  const triCountTable = new Uint32Array(256);

  for (let mask = 0; mask < 256; mask++) {
    const nextEdge = new Map();
    for (let f = 0; f < 6; f++) {
      const fc = FACES_OUT[f];
      const bits = [
        (mask >> fc[0]) & 1, (mask >> fc[1]) & 1,
        (mask >> fc[2]) & 1, (mask >> fc[3]) & 1,
      ];
      const fe = [
        edgeOf(fc[0], fc[1]), edgeOf(fc[1], fc[2]),
        edgeOf(fc[2], fc[3]), edgeOf(fc[3], fc[0]),
      ];
      for (let i = 0; i < 4; i++) {
        if (bits[i] === 1 && bits[(i + 1) & 3] === 0) {
          let j = (i + 3) & 3;
          while (bits[j] === 1) j = (j + 3) & 3;
          nextEdge.set(fe[j], fe[i]);
        }
      }
    }
    const visited = new Set();
    const tris = [];
    for (const start of nextEdge.keys()) {
      if (visited.has(start)) continue;
      const loop = [];
      let cur = start;
      while (!visited.has(cur) && cur !== undefined) {
        visited.add(cur);
        loop.push(cur);
        cur = nextEdge.get(cur);
      }
      for (let k = 1; k < loop.length - 1; k++) {
        tris.push(loop[0], loop[k], loop[k + 1]);
      }
    }
    let eMask = 0;
    for (let k = 0; k < tris.length; k++) {
      eMask |= (1 << tris[k]);
      triTable[mask * 16 + k] = tris[k];
    }
    edgeTable[mask] = eMask;
    triCountTable[mask] = (tris.length / 3) | 0;
  }
  return { edgeTable, triTable, triCountTable };
}

// ============================================================ 1. Shared Utilities: Clear & 2-Level Exclusive Prefix Scan
export const SHADER_CLEAR_U32 = /* wgsl */`
struct ClearU { n: u32, val: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> cu: ClearU;
@group(0) @binding(1) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(64)
fn csClearU32(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < cu.n) { buf[i] = cu.val; }
}
`;

// Reusable 2-level exclusive prefix scan up to 1,048,576 elements (1024 blocks x 1024)
export const SHADER_SCAN = /* wgsl */`
struct ScanU { n: u32, nBlocks: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> su: ScanU;
@group(0) @binding(1) var<storage, read> countsIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellsOut: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> cursorsOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
var<workgroup> shS: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.n;
  let i0 = wid.x * 1024u + tid * 4u;
  var v0 = 0u; var v1 = 0u; var v2 = 0u; var v3 = 0u;
  if (i0 < N)      { v0 = countsIn[i0]; }
  if (i0 + 1u < N) { v1 = countsIn[i0 + 1u]; }
  if (i0 + 2u < N) { v2 = countsIn[i0 + 2u]; }
  if (i0 + 3u < N) { v3 = countsIn[i0 + 3u]; }
  shS[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shS[tid - off]; }
    workgroupBarrier();
    shS[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shS[tid - 1u]; }
  if (i0 < N)      { cellsOut[i0]      = vec2u(excl,                v0); cursorsOut[i0]      = excl; }
  if (i0 + 1u < N) { cellsOut[i0 + 1u] = vec2u(excl + v0,           v1); cursorsOut[i0 + 1u] = excl + v0; }
  if (i0 + 2u < N) { cellsOut[i0 + 2u] = vec2u(excl + v0 + v1,      v2); cursorsOut[i0 + 2u] = excl + v0 + v1; }
  if (i0 + 3u < N) { cellsOut[i0 + 3u] = vec2u(excl + v0 + v1 + v2, v3); cursorsOut[i0 + 3u] = excl + v0 + v1 + v2; }
  if (tid == 255u) { blockSums[wid.x] = shS[255]; }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = su.nBlocks;
  let b0 = tid * 4u;
  var s0 = 0u; var s1 = 0u; var s2 = 0u; var s3 = 0u;
  if (b0 < nb)      { s0 = blockSums[b0]; }
  if (b0 + 1u < nb) { s1 = blockSums[b0 + 1u]; }
  if (b0 + 2u < nb) { s2 = blockSums[b0 + 2u]; }
  if (b0 + 3u < nb) { s3 = blockSums[b0 + 3u]; }
  shS[tid] = s0 + s1 + s2 + s3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shS[tid - off]; }
    workgroupBarrier();
    shS[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shS[tid - 1u]; }
  if (b0 < nb)      { blockSums[b0]      = excl; }
  if (b0 + 1u < nb) { blockSums[b0 + 1u] = excl + s0; }
  if (b0 + 2u < nb) { blockSums[b0 + 2u] = excl + s0 + s1; }
  if (b0 + 3u < nb) { blockSums[b0 + 3u] = excl + s0 + s1 + s2; }
  if (tid == 255u)  { blockSums[1024u]   = shS[255]; }
}

@compute @workgroup_size(256)
fn csScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.n;
  let add = blockSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { cellsOut[i0].x      += add; cursorsOut[i0]      += add; }
  if (i0 + 1u < N) { cellsOut[i0 + 1u].x += add; cursorsOut[i0 + 1u] += add; }
  if (i0 + 2u < N) { cellsOut[i0 + 2u].x += add; cursorsOut[i0 + 2u] += add; }
  if (i0 + 3u < N) { cellsOut[i0 + 3u].x += add; cursorsOut[i0 + 3u] += add; }
}
`;

// ============================================================ 2. Common Liquid, 64x48x64 Brick Grid & RGB9E5 Helpers
const LIQUID_COMMON = /* wgsl */`
const CHAMBER_MIN: vec3f = vec3f(-2.8, 0.0, -2.8);
const CHAMBER_MAX: vec3f = vec3f( 2.8, 4.2,  2.8);
const GRID_X: i32 = 32;
const GRID_Y: i32 = 16;
const GRID_Z: i32 = 32;
const GRID_CELLS: u32 = 16384u;

// 128x64x128 Dynamic-AABB Unser-Prefiltered C^2 Cubic B-Spline Field + 64x32x64 Surface-Band/zPre/Color + 16KB 64-Bit Brick Mask!
// Covers ANY fluid height up to CHAMBER_MAX.y = 4.2m with zero clipping, while tightly wrapping the live SPH AABB for ~2x finer voxels!
const DENS_X: i32 = 128;
const DENS_Y: i32 = 64;
const DENS_Z: i32 = 128;
const DENS_VOX: u32 = 1048576u;

const FINE_X: i32 = 64;
const FINE_Y: i32 = 32;
const FINE_Z: i32 = 64;
const FINE_CELLS: u32 = 131072u;

const BRICK_X: i32 = 16;
const BRICK_Y: i32 = 8;
const BRICK_Z: i32 = 16;
const BRICK_COUNT: u32 = 2048u; // 2,048 x 8 B = 16 KB 64-bit bricks!

struct FluidGrid {
  bMin: vec4f,     // xyz: dynamic fluid AABB min, w: pad
  bMax: vec4f,     // xyz: dynamic fluid AABB max, w: pad
  invSpan: vec4f,  // xyz: 1.0 / (bMax - bMin), w: pad
  densCell: vec4f, // xyz: 128x64x128 voxel size (m), w: pad
  fineCell: vec4f, // xyz: 64x32x64 fine cell size (m), w: pad
};

struct LiqPkt {
  p_st: vec4f,    // xyz: world pos, w: live st
  n_sn: vec4f,    // xyz: smoothed density-grad normal, w: live sn
  col_mat: vec4f, // rgb: albedo, w: gloss
  misc: vec4f,    // x: rho, y: kind, z: heat, w: liqMix
};

struct SurfPkt {
  p: vec3f,
  col: u32,
};

struct GiSurfel {
  p_r: vec4f,
  n_em: vec4f,
  alb_m: vec4f,
};

struct SimU {
  p0: vec4f, // x: nPkts, y: dt, z: time, w: sloshPhase
  p1: vec4f, // x: H, y: invH, z: rho0, w: kPress
  p2: vec4f, // x: kNear, y: kCoh, z: visc, w: gravity
  p3: vec4f, // x: stLiq, y: heat, z: R_iso, w: isoVal
};

struct GiU {
  info: vec4f,       // x: nSurfels, y: frameIdx, z: giAlpha, w: shadowOn
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lanPos_int: vec4f,
  lanCol_att: vec4f,
};

struct LiqRenderU {
  vp: mat4x4f,
  camPos: vec4f,     // xyz: camPos, w: tanHalfFovY
  camRight: vec4f,   // xyz: right, w: aspect
  camUp: vec4f,      // xyz: up, w: time
  camFwd: vec4f,     // xyz: fwd, w: giBoost
  screen: vec4f,     // x: w, y: h, z: useZPre (1=fast, 0=ablation), w: matMode (0=molten, 1=crystal water)
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lanPos_int: vec4f,
  lanCol_att: vec4f,
  flags: vec4f,      // x: nPkts, y: shadowOn, z: writeGeom, w: rProxy
  isoP: vec4f,       // x: R_iso, y: invR2, z: isoVal, w: stripYStart (GT chunking)
};

fn hash11(uIn: u32) -> f32 {
  var x = uIn * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn gridCoord(p: vec3f) -> vec3i {
  let inv = vec3f(32.0 / 5.6, 16.0 / 4.2, 32.0 / 5.6);
  let c = vec3i(floor((p - CHAMBER_MIN) * inv));
  return clamp(c, vec3i(0), vec3i(GRID_X - 1, GRID_Y - 1, GRID_Z - 1));
}

fn gridIdx(c: vec3i) -> u32 {
  return u32((c.z * GRID_Y + c.y) * GRID_X + c.x);
}

fn densIdx(cx: i32, cy: i32, cz: i32) -> u32 {
  return u32((cz * DENS_Y + cy) * DENS_X + cx);
}

fn fineCoordDyn(p: vec3f, fg: FluidGrid) -> vec3i {
  let uvw = (p - fg.bMin.xyz) * fg.invSpan.xyz;
  let c = vec3i(floor(uvw * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z))));
  return clamp(c, vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
}

fn fineIdx(cx: i32, cy: i32, cz: i32) -> u32 {
  return u32((cz * FINE_Y + cy) * FINE_X + cx);
}

fn fineIdxV(c: vec3i) -> u32 {
  return u32((c.z * FINE_Y + c.y) * FINE_X + c.x);
}

fn brickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  return u32((bz * BRICK_Y + by) * BRICK_X + bx);
}

fn packRgb9e5(rgbIn: vec3f) -> u32 {
  let rgb = clamp(rgbIn, vec3f(0.0), vec3f(65000.0));
  let mx = max(rgb.r, max(rgb.g, rgb.b));
  if (mx < 1e-6) { return 0u; }
  let expS = clamp(i32(floor(log2(mx))) + 16, 0, 31);
  let scale = exp2(f32(expS - 15 - 9));
  let invS = 1.0 / max(scale, 1e-12);
  let r = min(u32(floor(rgb.r * invS + 0.5)), 511u);
  let g = min(u32(floor(rgb.g * invS + 0.5)), 511u);
  let b = min(u32(floor(rgb.b * invS + 0.5)), 511u);
  return r | (g << 9u) | (b << 18u) | (u32(expS) << 27u);
}

fn unpackRgb9e5(p: u32) -> vec3f {
  if (p == 0u) { return vec3f(0.0); }
  let r = f32(p & 511u);
  let g = f32((p >> 9u) & 511u);
  let b = f32((p >> 18u) & 511u);
  let expS = i32((p >> 27u) & 31u);
  let scale = exp2(f32(expS - 15 - 9));
  return vec3f(r, g, b) * scale;
}

fn skyRadianceLiq(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.1, 1.0);
  let horiz = vec3f(0.82, 0.76, 0.68);
  let zen   = vec3f(0.28, 0.52, 0.90);
  return mix(horiz, zen, pow(max(y, 0.0), 0.55)) * 0.88;
}

fn acesLiq(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn floorCheckerLiq(p: vec3f) -> vec3f {
  let tx = floor(p.x * 1.85);
  let tz = floor(p.z * 1.85);
  let fx = fract(p.x * 1.85);
  let fz = fract(p.z * 1.85);
  let grout = select(0.0, 1.0, (fx < 0.035 || fx > 0.965 || fz < 0.035 || fz > 0.965));
  let odd = (i32(tx) + i32(tz)) & 1;
  let tile = select(vec3f(0.145, 0.155, 0.175), vec3f(0.215, 0.225, 0.245), (odd != 0));
  return mix(tile, vec3f(0.075, 0.08, 0.09), grout);
}
`;

// ============================================================ 3. Shared Shading Helpers (Glossy Molten + Crystal Refractive Water!)
const LIQUID_SHADING_HELPERS = /* wgsl */`
fn giSampleProbeRgb9e5(p: vec3f, n: vec3f) -> vec3f {
  let inv = vec3f(32.0 / 5.6, 16.0 / 4.2, 32.0 / 5.6);
  let gDim = vec3i(GRID_X, GRID_Y, GRID_Z);
  let uvw = clamp((p - CHAMBER_MIN) * inv - vec3f(0.5), vec3f(0.0), vec3f(gDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), gDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, (n.x >= 0.0));
  let fy = select(3u, 2u, (n.y >= 0.0));
  let fz = select(5u, 4u, (n.z >= 0.0));
  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, (dz == 1));
    let cz = select(c0.z, c1.z, (dz == 1));
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, (dy == 1));
      let cy = select(c0.y, c1.y, (dy == 1));
      let row = (cz * GRID_Y + cy) * GRID_X;
      for (var dx = 0; dx < 2; dx++) {
        let w = wy * select(1.0 - f.x, f.x, (dx == 1));
        let cx = select(c0.x, c1.x, (dx == 1));
        let base = u32(row + cx) * 6u;
        let pxU = probeGrid[base + fx];
        let pyU = probeGrid[base + fy];
        let pzU = probeGrid[base + fz];
        if ((pxU | pyU | pzU) != 0u) {
          let px = unpackRgb9e5(pxU);
          let py = unpackRgb9e5(pyU);
          let pz = unpackRgb9e5(pzU);
          acc += w * (px * n2.x + py * n2.y + pz * n2.z);
          wSum += w;
        }
      }
    }
  }
  return acc / max(wSum, 1e-4);
}

fn sunShadowLiqPCF(wp: vec3f, n: vec3f, ru: LiqRenderU, shTex: texture_depth_2d, shSmp: sampler_comparison) -> f32 {
  if (ru.flags.y < 0.5) { return 1.0; }
  let rel = (wp + n * 0.025) - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let dz = clamp(sz - ru.sunCol_bias.w, 0.0, 1.0);
  let o = 1.0 / 1024.0;
  var acc = 0.0;
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-o, -o), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( o, -o), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-o,  o), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( o,  o), dz);
  return acc * 0.25;
}

struct ChamberHit {
  t: f32,
  n: vec3f,
  alb: vec3f,
  gloss: f32,
  isSky: u32,
};

fn intersectChamber(ro: vec3f, rd: vec3f) -> ChamberHit {
  var res = ChamberHit(1e9, vec3f(0.0, 1.0, 0.0), vec3f(0.1), 0.0, 1u);
  if (rd.y < -1e-5) {
    let t = (0.0 - ro.y) / rd.y;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (abs(p.x) <= 2.81 && abs(p.z) <= 2.81) {
        res = ChamberHit(t, vec3f(0.0, 1.0, 0.0), floorCheckerLiq(p), 0.35, 0u);
      }
    }
  }
  if (rd.y > 1e-5) {
    let t = (4.2 - ro.y) / rd.y;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (abs(p.x) <= 2.81 && abs(p.z) <= 2.81) {
        if (abs(p.x) < 1.35 && abs(p.z) < 1.35) {
          res = ChamberHit(t, vec3f(0.0, -1.0, 0.0), skyRadianceLiq(rd), 0.0, 1u);
        } else {
          let trim = select(0.0, 1.0, (abs(p.x) < 1.48 && abs(p.z) < 1.48));
          let cCol = mix(vec3f(0.76, 0.72, 0.65), vec3f(0.55, 0.50, 0.44), trim);
          res = ChamberHit(t, vec3f(0.0, -1.0, 0.0), cCol, 0.05, 0u);
        }
      }
    }
  }
  if (rd.x < -1e-5) {
    let t = (-2.8 - ro.x) / rd.x;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.z) <= 2.81) {
        let dado = select(0.0, 1.0, (p.y < 0.42));
        let col = mix(vec3f(0.84, 0.16, 0.14), vec3f(0.28, 0.12, 0.12), dado);
        res = ChamberHit(t, vec3f(1.0, 0.0, 0.0), col, 0.08, 0u);
      }
    }
  }
  if (rd.x > 1e-5) {
    let t = (2.8 - ro.x) / rd.x;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.z) <= 2.81) {
        let dado = select(0.0, 1.0, (p.y < 0.42));
        let col = mix(vec3f(0.10, 0.68, 0.66), vec3f(0.10, 0.26, 0.27), dado);
        res = ChamberHit(t, vec3f(-1.0, 0.0, 0.0), col, 0.08, 0u);
      }
    }
  }
  if (rd.z < -1e-5) {
    let t = (-2.8 - ro.z) / rd.z;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.x) <= 2.81) {
        let archBand = smoothstep(0.05, 0.0, abs(length(vec2f(p.x, p.y - 2.05)) - 1.85));
        let dado = select(0.0, 1.0, (p.y < 0.42));
        var col = mix(vec3f(0.76, 0.72, 0.66), vec3f(0.64, 0.60, 0.55), archBand * 0.5);
        col = mix(col, vec3f(0.24, 0.23, 0.22), dado);
        res = ChamberHit(t, vec3f(0.0, 0.0, 1.0), col, 0.06, 0u);
      }
    }
  }
  if (rd.z > 1e-5 && ro.z < 2.79) {
    let t = (2.8 - ro.z) / rd.z;
    if (t > 0.005 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.x) <= 2.81) {
        let dado = select(0.0, 1.0, (p.y < 0.42));
        let col = mix(vec3f(0.62, 0.60, 0.58), vec3f(0.20, 0.20, 0.22), dado);
        res = ChamberHit(t, vec3f(0.0, 0.0, -1.0), col, 0.06, 0u);
      }
    }
  }
  return res;
}

fn shadeLiquidPbrLin(
  wp: vec3f, n: vec3f, viewD: vec3f, alb: vec3f, gloss: f32, isLiquid: f32,
  ru: LiqRenderU, gi: vec3f, sunSh: f32
) -> vec3f {
  let sDir = ru.sunDir_int.xyz;
  let ndl = max(dot(n, sDir), 0.0);
  let ndv = max(dot(n, viewD), 0.02);

  let toL = ru.lanPos_int.xyz - wp;
  let d2 = dot(toL, toL);
  let lDir = toL / sqrt(max(d2, 0.04));
  let lNdl = max(dot(n, lDir), 0.0);
  let lIrr = ru.lanCol_att.rgb * (ru.lanPos_int.w / (0.35 + d2 * ru.lanCol_att.w));

  let rough = clamp(mix(0.55 - gloss * 0.32, 0.09, isLiquid), 0.07, 0.85);
  let f0 = mix(vec3f(0.04), alb, gloss * 0.72);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 5.0);

  let a2 = rough * rough * rough * rough;
  let hSun = normalize(sDir + viewD);
  let ndhS = max(dot(n, hSun), 0.0);
  let denS = ndhS * ndhS * (a2 - 1.0) + 1.0;
  let specS = (a2 / (3.14159 * denS * denS + 1e-4)) * fres * ndl * sunSh;

  let hLan = normalize(lDir + viewD);
  let ndhL = max(dot(n, hLan), 0.0);
  let denL = ndhL * ndhL * (a2 - 1.0) + 1.0;
  let specL = (a2 / (3.14159 * denL * denL + 1e-4)) * fres * lNdl;

  let rDir = reflect(-viewD, n);
  var envCol = mix(vec3f(0.24, 0.24, 0.27), skyRadianceLiq(rDir), smoothstep(0.15, 0.75, rDir.y));
  envCol = mix(envCol, vec3f(0.78, 0.15, 0.13), smoothstep(0.35, 0.9, -rDir.x) * 0.65);
  envCol = mix(envCol, vec3f(0.10, 0.66, 0.64), smoothstep(0.35, 0.9,  rDir.x) * 0.65);

  let diff = alb * (1.0 - gloss * 0.42);
  let direct = diff * (ru.sunCol_bias.rgb * (ru.sunDir_int.w * ndl * sunSh) + lIrr * lNdl)
             + ru.sunCol_bias.rgb * (ru.sunDir_int.w * specS * 0.45)
             + lIrr * (specL * 0.40);
  let indirect = diff * (gi * ru.camFwd.w) + envCol * fres * (0.28 + 0.85 * isLiquid);
  let goldness = clamp(alb.r * 0.9 + alb.g * 0.4 - alb.b * 0.8, 0.0, 1.0);
  let subGlow = alb * (isLiquid * (0.12 + 0.26 * goldness) * (0.4 + 0.6 * pow(1.0 - ndv, 2.0)));
  return direct + indirect + subGlow;
}

fn shadeLiquidPbr(
  wp: vec3f, n: vec3f, viewD: vec3f, alb: vec3f, gloss: f32, isLiquid: f32,
  ru: LiqRenderU, gi: vec3f, sunSh: f32
) -> vec3f {
  let lin = shadeLiquidPbrLin(wp, n, viewD, alb, gloss, isLiquid, ru, gi, sunSh);
  return pow(acesLiq(lin * 0.78), vec3f(1.0 / 2.2));
}

fn shadeChamberRayLin(ro: vec3f, rd: vec3f, ch: ChamberHit, ru: LiqRenderU, shTex: texture_depth_2d, shSmp: sampler_comparison) -> vec3f {
  var lin = vec3f(0.0);
  if (ch.isSky != 0u) {
    lin = skyRadianceLiq(rd) * 1.45;
  } else {
    let hp = ro + rd * ch.t;
    let sh = sunShadowLiqPCF(hp, ch.n, ru, shTex, shSmp);
    let gi = giSampleProbeRgb9e5(hp, ch.n);
    lin = shadeLiquidPbrLin(hp, ch.n, -rd, ch.alb, ch.gloss, 0.0, ru, gi, sh);
  }
  let toLan = ru.lanPos_int.xyz - ro;
  let tLan = dot(toLan, rd);
  if (tLan > 0.05 && tLan < ch.t) {
    let d2 = dot(toLan - rd * tLan, toLan - rd * tLan);
    if (d2 < 0.014) { lin = vec3f(5.5, 4.2, 2.2); }
    else if (d2 < 0.14) { lin += ru.lanCol_att.rgb * (exp(-d2 * 24.0) * 1.8); }
  }
  return lin;
}

// Mode B: Crystal-Clear Refractive Water (Fresnel Reflection + Snell's Law Chamber Refraction + Beer-Lambert Emerald Absorption + Surfel GI!)
fn shadeCrystalWater(
  wp: vec3f, n: vec3f, rd: vec3f, alb: vec3f,
  ru: LiqRenderU, gi: vec3f, sunSh: f32,
  shTex: texture_depth_2d, shSmp: sampler_comparison
) -> vec3f {
  let viewD = -rd;
  let ndv = max(dot(n, viewD), 0.001);
  let fresBase = 0.0204 + 0.9796 * pow(1.0 - ndv, 5.0);

  // 1. Sharp Fresnel reflection of the Cornell chamber, checkerboard floor, skylight & glowing lantern
  let rDir = reflect(rd, n);
  let rOri = wp + n * 0.012;
  let rCh = intersectChamber(rOri, rDir);
  let reflLin = shadeChamberRayLin(rOri, rDir, rCh, ru, shTex, shSmp);

  // 2. Snell's-law refraction (IOR 1.0 -> 1.333) + Beer-Lambert emerald/aqua depth absorption + floor caustics
  let tDirRaw = refract(rd, n, 1.0 / 1.333);
  let isTir = dot(tDirRaw, tDirRaw) < 0.001;
  var bodyLin = reflLin;
  var fres = select(fresBase, 1.0, isTir);
  if (!isTir) {
    let tDir = normalize(tDirRaw);
    let tOri = wp - n * 0.012;
    let tCh = intersectChamber(tOri, tDir);
    var refrLin = shadeChamberRayLin(tOri, tDir, tCh, ru, shTex, shSmp);
    // Subtle refractive floor caustics driven by the smooth analytical normal focusing skylight
    if (tCh.isSky == 0u && tCh.n.y > 0.5) {
      let focus = pow(max(dot(n, ru.sunDir_int.xyz), 0.0), 5.0);
      let caust = (0.35 + 1.45 * focus) * (0.4 + 0.6 * sunSh);
      refrLin *= (0.85 + 0.48 * caust);
    }
    let pathLen = clamp(tCh.t, 0.02, 2.2);
    // Pure crystal emerald-aqua water with gentle Beer-Lambert depth absorption
    let sigma = vec3f(1.18, 0.26, 0.19);
    let trans = exp(-sigma * pathLen);
    let inScatter = gi * vec3f(0.05, 0.18, 0.20) * (1.0 - trans.r) * 0.62;
    bodyLin = refrLin * trans + inScatter;
  }

  // 3. Razor-sharp GGX sun & lantern specular glints (rough = 0.036 -> instantly exposes normal faceting!)
  let rough = 0.036;
  let a2 = rough * rough * rough * rough;
  let sDir = ru.sunDir_int.xyz;
  let ndl = max(dot(n, sDir), 0.0);
  let hSun = normalize(sDir + viewD);
  let ndhS = max(dot(n, hSun), 0.0);
  let denS = ndhS * ndhS * (a2 - 1.0) + 1.0;
  let specS = (a2 / (3.14159 * denS * denS + 1e-5)) * fres * ndl * sunSh;

  let toL = ru.lanPos_int.xyz - wp;
  let d2 = dot(toL, toL);
  let lDir = toL / sqrt(max(d2, 0.04));
  let lNdl = max(dot(n, lDir), 0.0);
  let lIrr = ru.lanCol_att.rgb * (ru.lanPos_int.w / (0.35 + d2 * ru.lanCol_att.w));
  let hLan = normalize(lDir + viewD);
  let ndhL = max(dot(n, hLan), 0.0);
  let denL = ndhL * ndhL * (a2 - 1.0) + 1.0;
  let specL = (a2 / (3.14159 * denL * denL + 1e-5)) * fres * lNdl;

  let spec = ru.sunCol_bias.rgb * (ru.sunDir_int.w * min(specS, 14.0) * 0.55)
           + lIrr * (min(specL, 12.0) * 0.50);
  let lin = mix(bodyLin, reflLin, clamp(fres * 1.15, 0.0, 0.96)) + spec;
  return pow(acesLiq(lin * 0.80), vec3f(1.0 / 2.2));
}

fn shadeLiquidSurface(
  wp: vec3f, n: vec3f, rd: vec3f, alb: vec3f, gloss: f32,
  ru: LiqRenderU, gi: vec3f, sunSh: f32,
  shTex: texture_depth_2d, shSmp: sampler_comparison
) -> vec3f {
  if (ru.screen.w > 0.5) {
    return shadeCrystalWater(wp, n, rd, alb, ru, gi, sunSh, shTex, shSmp);
  }
  return shadeLiquidPbr(wp, n, -rd, alb, gloss, 1.0, ru, gi, sunSh);
}

fn addLanternGlow(rgbIn: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, ru: LiqRenderU) -> vec3f {
  let toLan = ru.lanPos_int.xyz - ro;
  let tLan = dot(toLan, rd);
  if (tLan > 0.1 && tLan < tSurf) {
    let dLan2 = dot(toLan - rd * tLan, toLan - rd * tLan);
    if (dLan2 < 0.011) { return vec3f(1.0, 0.92, 0.72); }
    if (dLan2 < 0.09) { return clamp(rgbIn + ru.lanCol_att.rgb * exp(-dLan2 * 38.0) * 0.45, vec3f(0.0), vec3f(1.0)); }
  }
  return rgbIn;
}
`;

// ============================================================ 4. Live 65,536-Particle SPH Simulation (Exact Parity)
export const SHADER_FLUID_COUNT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> velRho: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> posPred: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> partCell: array<u32>;
@group(0) @binding(5) var<storage, read_write> cellCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csFluidCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (i >= nPkts) { return; }
  let dt = clamp(su.p0.y, 0.001, 0.016);
  var p = livePkts[i].p_st.xyz;
  var v = velRho[i].xyz;

  v.y -= su.p2.w * dt;
  let slosh = sin(su.p0.w);
  let wavePulse = max(0.0, sin(su.p0.w * 1.35 - 0.4));
  let rXZ = length(p.xz);
  if (rXZ > 1.38) {
    let inward = (rXZ - 1.38) * 3.0;
    v.x -= (p.x / rXZ) * inward * dt;
    v.z -= (p.z / rXZ) * inward * dt;
  }
  if (p.y < 0.85) {
    v.x += slosh * 1.55 * dt;
    v.z += cos(su.p0.w * 0.77) * 0.92 * dt;
    if (wavePulse > 0.65 && rXZ < 0.85) {
      let boost = (wavePulse - 0.65) * 20.0 * (1.0 - rXZ / 0.85);
      v.y += boost * dt;
      v.x += (p.x / max(rXZ, 0.08)) * boost * 0.34 * dt;
      v.z += (p.z / max(rXZ, 0.08)) * boost * 0.34 * dt;
    }
  }
  v *= exp(-0.82 * dt);
  v = clamp(v, vec3f(-5.2), vec3f(5.2));
  p += v * dt;

  p.x = clamp(p.x, -2.56, 2.56);
  p.z = clamp(p.z, -2.56, 2.56);
  p.y = clamp(p.y, 0.030, 3.85);

  velRho[i] = vec4f(v, velRho[i].w);
  posPred[i] = vec4f(p, 0.0);
  let cid = gridIdx(gridCoord(p));
  partCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}
`;

export const SHADER_FLUID_BIN = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> posPred: array<vec4f>;
@group(0) @binding(2) var<storage, read> velRho: array<vec4f>;
@group(0) @binding(3) var<storage, read> partCell: array<u32>;
@group(0) @binding(4) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> sortedPos: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> sortedVel: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> sortedIdx: array<u32>;

@compute @workgroup_size(64)
fn csFluidBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (i >= nPkts) { return; }
  let cid = partCell[i];
  let dst = atomicAdd(&cellCursors[cid], 1u);
  if (dst < nPkts) {
    sortedPos[dst] = posPred[i];
    sortedVel[dst] = velRho[i];
    sortedIdx[dst] = i;
  }
}
`;

export const SHADER_FLUID_DENSITY = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> cells: array<vec2u>;
@group(0) @binding(2) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sortedDens: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> sortedGrad: array<vec4f>;

@compute @workgroup_size(64)
fn csFluidDensity(@builtin(global_invocation_id) id: vec3u) {
  let si = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (si >= nPkts) { return; }
  let pi = sortedPos[si].xyz;
  let H = su.p1.x;
  let invH = su.p1.y;
  let H2 = H * H;
  let cc = gridCoord(pi);

  var rho = 0.0;
  var rhoN = 0.0;
  var grad = vec3f(0.0);

  for (var dz = -1; dz <= 1; dz++) {
    let nz = cc.z + dz;
    if (nz < 0 || nz >= GRID_Z) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cc.y + dy;
      if (ny < 0 || ny >= GRID_Y) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = cc.x + dx;
        if (nx < 0 || nx >= GRID_X) { continue; }
        let cell = cells[gridIdx(vec3i(nx, ny, nz))];
        let cnt = cell.y;
        if (cnt == 0u) { continue; }
        let step = max(1u, (cnt + 23u) / 24u);
        let wScale = f32(step);
        let end = cell.x + cnt;
        for (var j = cell.x; j < end; j += step) {
          let d = pi - sortedPos[j].xyz;
          let d2 = dot(d, d);
          if (d2 < H2) {
            let r = sqrt(d2);
            let q = 1.0 - r * invH;
            let q2 = q * q;
            rho += q2 * wScale;
            rhoN += (q2 * q) * wScale;
            if (r > 1e-4) { grad += (d / r) * (q2 * wScale); }
          }
        }
      }
    }
  }

  let press = clamp(su.p1.w * (rho - su.p1.z), -3.5, 45.0);
  let pressN = min(su.p2.x * rhoN, 55.0);
  sortedDens[si] = vec4f(rho, rhoN, press, pressN);
  sortedGrad[si] = vec4f(grad, length(grad));
}
`;

export const SHADER_FLUID_INTEGRATE = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> cells: array<vec2u>;
@group(0) @binding(2) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> sortedVel: array<vec4f>;
@group(0) @binding(4) var<storage, read> sortedDens: array<vec4f>;
@group(0) @binding(5) var<storage, read> sortedGrad: array<vec4f>;
@group(0) @binding(6) var<storage, read> sortedIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> livePkts: array<LiqPkt>;
@group(0) @binding(8) var<storage, read_write> velRho: array<vec4f>;

@compute @workgroup_size(64)
fn csFluidIntegrate(@builtin(global_invocation_id) id: vec3u) {
  let si = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (si >= nPkts) { return; }

  let origIdx = sortedIdx[si];
  let pi = sortedPos[si].xyz;
  let vi = sortedVel[si].xyz;
  let di = sortedDens[si];
  let gi = sortedGrad[si];
  let dt = clamp(su.p0.y, 0.001, 0.016);
  let H = su.p1.x;
  let invH = su.p1.y;
  let H2 = H * H;
  let cc = gridCoord(pi);

  var disp = vec3f(0.0);
  var viscAcc = vec3f(0.0);
  var wVisc = 0.0;
  var smoothN = gi.xyz;

  for (var dz = -1; dz <= 1; dz++) {
    let nz = cc.z + dz;
    if (nz < 0 || nz >= GRID_Z) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cc.y + dy;
      if (ny < 0 || ny >= GRID_Y) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = cc.x + dx;
        if (nx < 0 || nx >= GRID_X) { continue; }
        let cell = cells[gridIdx(vec3i(nx, ny, nz))];
        let cnt = cell.y;
        if (cnt == 0u) { continue; }
        let step = max(1u, (cnt + 23u) / 24u);
        let wScale = f32(step);
        let end = cell.x + cnt;
        for (var j = cell.x; j < end; j += step) {
          if (j == si) { continue; }
          let d = pi - sortedPos[j].xyz;
          let d2 = dot(d, d);
          if (d2 > 1e-8 && d2 < H2) {
            let r = sqrt(d2);
            let q = 1.0 - r * invH;
            let q2 = q * q;
            let dir = d / r;
            let dj = sortedDens[j];
            let pAvg = 0.5 * (di.z + dj.z);
            let pnAvg = 0.5 * (di.w + dj.w);
            let fPress = (pAvg * q + pnAvg * q2) * dt * dt * wScale;
            let fCoh = su.p2.y * (q * (1.0 - q)) * dt * dt * wScale;
            disp += dir * clamp(fPress - fCoh, -0.008, 0.012);
            let wv = q2 * wScale;
            viscAcc += (sortedVel[j].xyz - vi) * wv;
            wVisc += wv;
            let gn = sortedGrad[j];
            if (gn.w > 0.05) { smoothN += gn.xyz * wv; }
          }
        }
      }
    }
  }

  disp = clamp(disp, vec3f(-0.024), vec3f(0.024));
  var pNew = pi + disp;
  let viscDelta = select(vec3f(0.0), (viscAcc / max(wVisc, 1.0)) * clamp(su.p2.z, 0.0, 0.35), (wVisc > 1e-4));
  var vNew = (vi + (disp / dt) * 0.60 + viscDelta) * exp(-0.88 * dt);

  if (pNew.y < 0.032) {
    pNew.y = 0.032;
    if (vNew.y < 0.0) { vNew.y = -vNew.y * 0.14; }
    vNew.x *= 0.92;
    vNew.z *= 0.92;
  }
  if (pNew.y > 3.85) { pNew.y = 3.85; vNew.y = -abs(vNew.y) * 0.2; }
  if (pNew.x < -2.56) { pNew.x = -2.56; vNew.x = abs(vNew.x) * 0.28; }
  if (pNew.x >  2.56) { pNew.x =  2.56; vNew.x = -abs(vNew.x) * 0.28; }
  if (pNew.z < -2.56) { pNew.z = -2.56; vNew.z = abs(vNew.z) * 0.28; }
  if (pNew.z >  2.56) { pNew.z =  2.56; vNew.z = -abs(vNew.z) * 0.28; }
  vNew = clamp(vNew, vec3f(-5.5), vec3f(5.5));

  var cur = livePkts[origIdx];
  var nTarget = cur.n_sn.xyz;
  let snLen = length(smoothN);
  if (snLen > 0.08) { nTarget = smoothN / snLen; }
  else if (pNew.y < 0.14) { nTarget = vec3f(0.0, 1.0, 0.0); }
  if (pNew.y < 0.08) {
    let nB = mix(nTarget, vec3f(0.0, 1.0, 0.0), 0.35);
    nTarget = select(vec3f(0.0, 1.0, 0.0), normalize(nB), (length(nB) > 1e-4));
  }
  let nMix = mix(cur.n_sn.xyz, nTarget, 0.42);
  let nFinal = select(nTarget, normalize(nMix), (length(nMix) > 1e-4));

  let densNorm = clamp(di.x / max(su.p1.z, 1.0), 0.0, 1.8);
  let stLiq = mix(su.p3.x * 0.82, su.p3.x * 1.24, clamp(densNorm * 0.75, 0.0, 1.0));
  let snLiq = stLiq * 0.42;

  livePkts[origIdx] = LiqPkt(
    vec4f(pNew, stLiq),
    vec4f(nFinal, snLiq),
    vec4f(cur.col_mat.rgb, 0.92),
    vec4f(di.x, 0.0, su.p3.y, 1.0)
  );
  velRho[origIdx] = vec4f(vNew, di.x);
}
`;

export const SHADER_FLUID_SYNC_COUNT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> partCell: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> sanityOut: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csFluidSyncCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (i >= nPkts) { return; }
  let p = livePkts[i].p_st.xyz;
  let isNan = (p.x != p.x) || (p.y != p.y) || (p.z != p.z);
  if (isNan) { atomicAdd(&sanityOut[0], 1u); }
  if (p.x < -2.81 || p.x > 2.81 || p.y < -0.01 || p.y > 4.21 || p.z < -2.81 || p.z > 2.81) {
    atomicAdd(&sanityOut[1], 1u);
  }
  let cid = gridIdx(gridCoord(p));
  partCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}
`;

export const SHADER_FLUID_SYNC_BIN = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read> partCell: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> sortedPos: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> sortedCol: array<vec4f>;

@compute @workgroup_size(64)
fn csFluidSyncBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (i >= nPkts) { return; }
  let cid = partCell[i];
  let dst = atomicAdd(&cellCursors[cid], 1u);
  if (dst < nPkts) {
    let pk = livePkts[i];
    sortedPos[dst] = vec4f(pk.p_st.xyz, 1.0);
    sortedCol[dst] = pk.col_mat;
  }
}
`;

// ============================================================ 5. Live Multi-Bounce RGB9E5 Surfel GI (Exact Parity)
export const SHADER_SURFEL_UPDATE = LIQUID_COMMON + /* wgsl */`
struct SurfU { nChamber: u32, nDyn: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var<uniform> su: SurfU;
@group(0) @binding(1) var<storage, read> chamberSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(3) var<storage, read_write> liveSurfels: array<GiSurfel>;
@group(0) @binding(4) var<storage, read_write> surfelCell: array<u32>;
@group(0) @binding(5) var<storage, read_write> cellCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csSurfelUpdate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let total = su.nChamber + su.nDyn;
  if (i >= total) { return; }

  var sf: GiSurfel;
  if (i < su.nChamber) {
    sf = chamberSurfels[i];
  } else {
    let di = i - su.nChamber;
    let pk = livePkts[di * su.stride];
    let goldness = clamp(pk.col_mat.r * 0.9 + pk.col_mat.g * 0.5 - pk.col_mat.b * 0.8, 0.0, 1.0);
    let em = pk.misc.z * (0.40 + 1.25 * goldness);
    sf = GiSurfel(
      vec4f(pk.p_st.xyz, clamp(pk.p_st.w * 2.5, 0.10, 0.22)),
      vec4f(pk.n_sn.xyz, em),
      vec4f(pk.col_mat.rgb, 1.0)
    );
  }
  liveSurfels[i] = sf;
  if (sf.p_r.w <= 0.0) {
    surfelCell[i] = 0xffffffffu;
    return;
  }
  let cid = gridIdx(gridCoord(sf.p_r.xyz));
  surfelCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}
`;

export const SHADER_SURFEL_BIN = /* wgsl */`
struct SurfU { nChamber: u32, nDyn: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var<uniform> su: SurfU;
@group(0) @binding(1) var<storage, read> surfelCell: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> giCellIdx: array<u32>;

@compute @workgroup_size(64)
fn csSurfelBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.nChamber + su.nDyn) { return; }
  let cid = surfelCell[i];
  if (cid == 0xffffffffu) { return; }
  let dst = atomicAdd(&cellCursors[cid], 1u);
  giCellIdx[dst] = i;
}
`;

export const SHADER_GI_SURFEL_BOUNCE = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> liveSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;

var<workgroup> shGi: array<vec3f, 32>;

fn giSunShadow(p: vec3f, n: vec3f) -> f32 {
  if (gu.info.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.035) - gu.shOrigin.xyz;
  let sx = dot(rel, gu.shRight.xyz) / gu.shOrigin.w;
  let sy = dot(rel, gu.shUp.xyz) / gu.shOrigin.w;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn giLantern(p: vec3f, n: vec3f) -> vec3f {
  let toL = gu.lanPos_int.xyz - p;
  let d2 = dot(toL, toL);
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  return gu.lanCol_att.rgb * (gu.lanPos_int.w * ndl / (0.35 + d2 * gu.lanCol_att.w));
}

fn traceSurfelGrid(ro: vec3f, rd: vec3f, tMax: f32) -> vec2f {
  let cellSz = vec3f(5.6 / 32.0, 4.2 / 16.0, 5.6 / 32.0);
  var bestT = tMax;
  var bestIdx = -1.0;

  var cell = gridCoord(ro);
  let stepI = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-6)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-6)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-6))
  );
  let nextBound = CHAMBER_MIN + (vec3f(cell) + vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);

  for (var st = 0; st < 28; st++) {
    if (cell.x < 0 || cell.x >= GRID_X || cell.y < 0 || cell.y >= GRID_Y || cell.z < 0 || cell.z >= GRID_Z) { break; }
    let cInfo = giCells[gridIdx(cell)];
    let cnt = min(cInfo.y, 12u);
    let end = cInfo.x + cnt;
    for (var k = cInfo.x; k < end; k++) {
      let sIdx = giCellIdx[k];
      let sf = liveSurfels[sIdx];
      let rad = sf.p_r.w;
      if (rad <= 0.0) { continue; }
      let sn = sf.n_em.xyz;
      let denom = dot(rd, sn);
      if (denom > -0.04) { continue; }
      let t = dot(sf.p_r.xyz - ro, sn) / denom;
      if (t > 0.04 && t < bestT) {
        let d = (ro + rd * t) - sf.p_r.xyz;
        if (dot(d, d) < rad * rad * 1.65) {
          bestT = t;
          bestIdx = f32(sIdx);
        }
      }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestT < tStep + 0.02) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
      cell.x += stepI.x; tNext.x += tDelta.x;
    } else if (tNext.y <= tNext.z) {
      cell.y += stepI.y; tNext.y += tDelta.y;
    } else {
      cell.z += stepI.z; tNext.z += tDelta.z;
    }
  }
  return vec2f(bestT, bestIdx);
}

@compute @workgroup_size(32)
fn csGiSurfelBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let nSurf = u32(gu.info.x + 0.5);
  if (i >= nSurf) { return; }
  let sf = liveSurfels[i];
  let alive = sf.p_r.w > 0.0;
  var contrib = vec3f(0.0);

  if (alive) {
    let kp = sf.p_r.xyz;
    let kn = sf.n_em.xyz;
    let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(kn.x) > 0.9));
    let ex = normalize(cross(kn, upRef));
    let ey = cross(kn, ex);

    let frame = u32(gu.info.y + 0.5);
    let h0 = hash11(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hash11(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sqrt(u1) + kn * sqrt(max(1.0 - u1, 0.0)));

    let hit = traceSurfelGrid(kp + kn * 0.04, dir, 9.5);
    if (hit.y < 0.0) {
      contrib = skyRadianceLiq(dir);
    } else {
      let hIdx = u32(hit.y + 0.5);
      let hsf = liveSurfels[hIdx];
      let hp = hsf.p_r.xyz;
      let hn = hsf.n_em.xyz;
      let alb = hsf.alb_m.rgb;
      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * giSunShadow(hp, hn);
      let dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit) + giLantern(hp, hn);
      let prevInd = giIrradPrev[hIdx].rgb;
      let emGlow = alb * hsf.n_em.w * 1.45;
      contrib = alb * (dirIrr * 0.42) + min(alb * 0.72, vec3f(0.68)) * prevInd + emGlow;
    }
  }

  shGi[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shGi[r] += shGi[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shGi[r] += shGi[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shGi[r] += shGi[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shGi[r] += shGi[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    if (!alive) { giIrradOut[i] = vec4f(0.0); }
    else {
      let sampleIrr = (shGi[0] + shGi[1]) * (1.0 / 32.0);
      giIrradOut[i] = vec4f(mix(giIrradPrev[i].rgb, sampleIrr, gu.info.z), 1.0);
    }
  }
}
`;

export const SHADER_GI_PROBE_BAKE_RGB9E5 = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read> liveSurfels: array<GiSurfel>;
@group(0) @binding(1) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(2) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(3) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> probeGrid: array<u32>;

@compute @workgroup_size(64)
fn csGiProbeBake(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= GRID_CELLS) { return; }
  let cz = i32(cid / u32(GRID_X * GRID_Y));
  let rem = cid - u32(cz * GRID_X * GRID_Y);
  let cy = i32(rem / u32(GRID_X));
  let cx = i32(rem - u32(cy * GRID_X));
  let cellSz = vec3f(5.6 / 32.0, 4.2 / 16.0, 5.6 / 32.0);
  let center = CHAMBER_MIN + (vec3f(f32(cx), f32(cy), f32(cz)) + vec3f(0.5)) * cellSz;

  var acc = array<vec3f, 6>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  var wgt = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var dirs = array<vec3f, 6>(
    vec3f( 1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f( 0.0, 1.0, 0.0), vec3f( 0.0,-1.0, 0.0),
    vec3f( 0.0, 0.0, 1.0), vec3f( 0.0, 0.0,-1.0)
  );

  for (var dz = -2; dz <= 2; dz++) {
    let nz = cz + dz;
    if (nz < 0 || nz >= GRID_Z) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cy + dy;
      if (ny < 0 || ny >= GRID_Y) { continue; }
      for (var dx = -2; dx <= 2; dx++) {
        let nx = cx + dx;
        if (nx < 0 || nx >= GRID_X) { continue; }
        let cInfo = giCells[gridIdx(vec3i(nx, ny, nz))];
        let cnt = min(cInfo.y, 10u);
        let end = cInfo.x + cnt;
        for (var k = cInfo.x; k < end; k++) {
          let sIdx = giCellIdx[k];
          let sf = liveSurfels[sIdx];
          if (sf.p_r.w <= 0.0) { continue; }
          let irr = giIrrad[sIdx];
          if (irr.w < 0.5) { continue; }
          let d = sf.p_r.xyz - center;
          let distW = 1.0 / (0.08 + dot(d, d) * 1.8);
          let sn = sf.n_em.xyz;
          for (var f = 0u; f < 6u; f++) {
            let w = distW * max(dot(sn, dirs[f]), 0.12);
            acc[f] += irr.rgb * w;
            wgt[f] += w;
          }
        }
      }
    }
  }

  let base = cid * 6u;
  for (var f = 0u; f < 6u; f++) {
    if (wgt[f] > 1e-4) {
      probeGrid[base + f] = packRgb9e5(acc[f] / wgt[f]);
    } else {
      probeGrid[base + f] = packRgb9e5(vec3f(0.18, 0.19, 0.21));
    }
  }
}
`;

// ============================================================ 6. FRONTIER 1: Dynamic Tight-AABB 128x64x128 Poly6 Splat + Unser B-Spline + 64x32x64 Surface-Band/zPre/Color + 16KB 64-Bit Brick Mask
export const SHADER_FLUID_BOUNDS = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> boundsAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> fluidGrid: FluidGrid;

var<workgroup> shMin: array<vec3f, 64>;
var<workgroup> shMax: array<vec3f, 64>;

fn floatToOrderedU32(f: f32) -> u32 {
  let u = bitcast<u32>(f);
  let mask = select(0x80000000u, 0xffffffffu, ((u & 0x80000000u) != 0u));
  return u ^ mask;
}

fn orderedU32ToFloat(u: u32) -> f32 {
  let mask = select(0x80000000u, 0xffffffffu, ((u & 0x80000000u) == 0u));
  return bitcast<f32>(u ^ mask);
}

@compute @workgroup_size(64)
fn csFluidBounds(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = id.x;
  let t = lid.x;
  let nPkts = u32(ru.flags.x + 0.5);
  var lo = vec3f( 1e9);
  var hi = vec3f(-1e9);
  if (i < nPkts) {
    let p = livePkts[i].p_st.xyz;
    if (p.x == p.x && p.y == p.y && p.z == p.z) {
      lo = p;
      hi = p;
    }
  }
  shMin[t] = lo;
  shMax[t] = hi;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (t < s) {
      shMin[t] = min(shMin[t], shMin[t + s]);
      shMax[t] = max(shMax[t], shMax[t + s]);
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let mn = shMin[0];
    let mx = shMax[0];
    if (mn.x <= mx.x) {
      atomicMin(&boundsAtomic[0], floatToOrderedU32(mn.x));
      atomicMin(&boundsAtomic[1], floatToOrderedU32(mn.y));
      atomicMin(&boundsAtomic[2], floatToOrderedU32(mn.z));
      atomicMax(&boundsAtomic[3], floatToOrderedU32(mx.x));
      atomicMax(&boundsAtomic[4], floatToOrderedU32(mx.y));
      atomicMax(&boundsAtomic[5], floatToOrderedU32(mx.z));
    }
  }
}

@compute @workgroup_size(1)
fn csFluidBoundsFinalize() {
  var mn = vec3f(
    orderedU32ToFloat(atomicLoad(&boundsAtomic[0])),
    orderedU32ToFloat(atomicLoad(&boundsAtomic[1])),
    orderedU32ToFloat(atomicLoad(&boundsAtomic[2]))
  );
  var mx = vec3f(
    orderedU32ToFloat(atomicLoad(&boundsAtomic[3])),
    orderedU32ToFloat(atomicLoad(&boundsAtomic[4])),
    orderedU32ToFloat(atomicLoad(&boundsAtomic[5]))
  );
  // Reset atomics for next frame
  atomicStore(&boundsAtomic[0], 0xffffffffu);
  atomicStore(&boundsAtomic[1], 0xffffffffu);
  atomicStore(&boundsAtomic[2], 0xffffffffu);
  atomicStore(&boundsAtomic[3], 0x00000000u);
  atomicStore(&boundsAtomic[4], 0x00000000u);
  atomicStore(&boundsAtomic[5], 0x00000000u);

  if (mn.x > mx.x) {
    mn = vec3f(-1.5, 0.0, -1.5);
    mx = vec3f( 1.5, 1.8,  1.5);
  }
  let pad = ru.isoP.x + 0.065;
  var bMin = mn - vec3f(pad);
  var bMax = mx + vec3f(pad);
  // Keep floor at y=0 when pool rests on chamber floor so bottom-layer interior culling stays exact
  if (bMin.y < 0.08) { bMin.y = 0.0; }
  bMin = max(bMin, CHAMBER_MIN - vec3f(0.10, 0.0, 0.10));
  bMax = min(bMax, CHAMBER_MAX + vec3f(0.10, 0.10, 0.10));

  // Keep voxel spacing >= 0.034m (fits R_iso=0.125m in <= 3.68 voxels -> ~0.22ms splat + ~1.75x denser cubic B-spline!)
  let minSpan = vec3f(f32(DENS_X), f32(DENS_Y), f32(DENS_Z)) * 0.034;
  let curSpan = bMax - bMin;
  let span = max(curSpan, minSpan);
  let ctr = 0.5 * (bMin + bMax);
  bMin = vec3f(ctr.x - 0.5 * span.x, bMin.y, ctr.z - 0.5 * span.z);
  bMax = bMin + span;

  let invSpan = vec3f(1.0) / span;
  let densCell = span / vec3f(f32(DENS_X), f32(DENS_Y), f32(DENS_Z));
  let fineCell = span / vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z));
  fluidGrid = FluidGrid(
    vec4f(bMin, 0.0),
    vec4f(bMax, 0.0),
    vec4f(invSpan, 0.0),
    vec4f(densCell, 0.0),
    vec4f(fineCell, 0.0)
  );
}
`;

export const SHADER_FINE_SPLAT_COUNT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(2) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(3) var<storage, read_write> partFineCell: array<u32>;
@group(0) @binding(4) var<storage, read_write> densU32: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> fineColU32: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csFineSplatCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }
  let pk = livePkts[i];
  let p = pk.p_st.xyz;
  let col = clamp(pk.col_mat.rgb, vec3f(0.0), vec3f(1.0));
  let fg = fluidGrid;
  let fc = fineCoordDyn(p, fg);
  partFineCell[i] = fineIdx(fc.x, fc.y, fc.z);

  let R = ru.isoP.x;
  let R2 = R * R;
  let invR2 = ru.isoP.y;
  let rel = p - fg.bMin.xyz;

  // 1) Exact Poly6-weighted RGB color splat into 64x32x64 (sphere-bounded, exact R_iso parity!)
  let invF = vec3f(1.0) / fg.fineCell.xyz;
  let fz0 = max(0, i32(floor((rel.z - R) * invF.z)));
  let fz1 = min(FINE_Z - 1, i32(floor((rel.z + R) * invF.z)));
  for (var vz = fz0; vz <= fz1; vz++) {
    let dz = (fg.bMin.z + (f32(vz) + 0.5) * fg.fineCell.z) - p.z;
    let remZ = R2 - dz * dz;
    if (remZ <= 0.0) { continue; }
    let rY = sqrt(remZ);
    let fy0 = max(0, i32(floor((rel.y - rY) * invF.y)));
    let fy1 = min(FINE_Y - 1, i32(floor((rel.y + rY) * invF.y)));
    for (var vy = fy0; vy <= fy1; vy++) {
      let dy = (fg.bMin.y + (f32(vy) + 0.5) * fg.fineCell.y) - p.y;
      let remYZ = remZ - dy * dy;
      if (remYZ <= 0.0) { continue; }
      let rX = sqrt(remYZ);
      let fx0 = max(0, i32(floor((rel.x - rX) * invF.x)));
      let fx1 = min(FINE_X - 1, i32(floor((rel.x + rX) * invF.x)));
      for (var vx = fx0; vx <= fx1; vx++) {
        let dx = (fg.bMin.x + (f32(vx) + 0.5) * fg.fineCell.x) - p.x;
        let q = (remYZ - dx * dx) * invR2;
        if (q > 0.0) {
          let wu = u32(q * q * q * 1024.0 + 0.5);
          if (wu > 0u) {
            let cb = fineIdx(vx, vy, vz) * 4u;
            atomicAdd(&fineColU32[cb + 0u], wu);
            atomicAdd(&fineColU32[cb + 1u], u32(f32(wu) * col.r));
            atomicAdd(&fineColU32[cb + 2u], u32(f32(wu) * col.g));
            atomicAdd(&fineColU32[cb + 3u], u32(f32(wu) * col.b));
          }
        }
      }
    }
  }

  // 2) Exact sphere-bounded scalar Poly6 density splat into dynamic-AABB 128x64x128 grid (zero wasted cube-corner iterations!)
  let invD = vec3f(1.0) / fg.densCell.xyz;
  let vz0 = max(0, i32(floor((rel.z - R) * invD.z)));
  let vz1 = min(DENS_Z - 1, i32(floor((rel.z + R) * invD.z)));
  for (var vz = vz0; vz <= vz1; vz++) {
    let dz = (fg.bMin.z + (f32(vz) + 0.5) * fg.densCell.z) - p.z;
    let remZ = R2 - dz * dz;
    if (remZ <= 0.0) { continue; }
    let rY = sqrt(remZ);
    let vy0 = max(0, i32(floor((rel.y - rY) * invD.y)));
    let vy1 = min(DENS_Y - 1, i32(floor((rel.y + rY) * invD.y)));
    for (var vy = vy0; vy <= vy1; vy++) {
      let dy = (fg.bMin.y + (f32(vy) + 0.5) * fg.densCell.y) - p.y;
      let remYZ = remZ - dy * dy;
      if (remYZ <= 0.0) { continue; }
      let rX = sqrt(remYZ);
      let vx0 = max(0, i32(floor((rel.x - rX) * invD.x)));
      let vx1 = min(DENS_X - 1, i32(floor((rel.x + rX) * invD.x)));
      for (var vx = vx0; vx <= vx1; vx++) {
        let dx = (fg.bMin.x + (f32(vx) + 0.5) * fg.densCell.x) - p.x;
        let q = (remYZ - dx * dx) * invR2;
        if (q > 0.0) {
          let wu = u32(q * q * q * 8192.0 + 0.5);
          if (wu > 0u) {
            atomicAdd(&densU32[densIdx(vx, vy, vz)], wu);
          }
        }
      }
    }
  }
}
`;

// 6b. Normalize 128x64x128 scalar density + 64x32x64 RGB 3D texture + 64x32x64 min/max + clear atomics
export const SHADER_FINE_NORM_TO_TEX = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> densU32: array<u32>;
@group(0) @binding(1) var<storage, read_write> fineColU32: array<u32>;
@group(0) @binding(2) var<storage, read_write> densRawF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> bspCoefF32: array<f32>;
@group(0) @binding(4) var<storage, read_write> fineMinMax: array<vec2f>;
@group(0) @binding(5) var colTex3D: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(64)
fn csFineNormToTex(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= FINE_CELLS) { return; }
  let fz = i32(cid / u32(FINE_X * FINE_Y));
  let rem = cid - u32(fz * FINE_X * FINE_Y);
  let fy = i32(rem / u32(FINE_X));
  let fx = i32(rem - u32(fy * FINE_X));

  let cb = cid * 4u;
  let cw = fineColU32[cb + 0u];
  var col = vec3f(0.85, 0.65, 0.25);
  if (cw != 0u) {
    let invW = 1.0 / f32(cw);
    col = vec3f(f32(fineColU32[cb + 1u]) * invW, f32(fineColU32[cb + 2u]) * invW, f32(fineColU32[cb + 3u]) * invW);
    fineColU32[cb + 0u] = 0u;
    fineColU32[cb + 1u] = 0u;
    fineColU32[cb + 2u] = 0u;
    fineColU32[cb + 3u] = 0u;
  }
  textureStore(colTex3D, vec3i(fx, fy, fz), vec4f(clamp(col, vec3f(0.0), vec3f(1.0)), 1.0));

  let x0 = fx * 2; let y0 = fy * 2; let z0 = fz * 2;
  var mn = 999.0;
  var mx = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    for (var dy = 0; dy < 2; dy++) {
      for (var dx = 0; dx < 2; dx++) {
        let vid = densIdx(x0 + dx, y0 + dy, z0 + dz);
        let du = densU32[vid];
        let d = f32(du) * (1.0 / 8192.0);
        if (du != 0u) { densU32[vid] = 0u; }
        densRawF32[vid] = d;
        bspCoefF32[vid] = d;
        mn = min(mn, d);
        mx = max(mx, d);
      }
    }
  }
  fineMinMax[cid] = vec2f(mn, mx);
}
`;

// 6b2. Exact Separable 3-Pass Unser (1999) Cubic B-Spline Prefilter on 128x64x128 (~0.025 ms!)
export const SHADER_BSPLINE_PREFILTER = LIQUID_COMMON + /* wgsl */`
const BSP_Z1: f32 = -0.2679491924311227;
const BSP_BWD_K: f32 = 0.2886751345948129;

@group(0) @binding(0) var<storage, read> densRawF32: array<f32>;
@group(0) @binding(1) var<storage, read_write> bspCoefF32: array<f32>;
@group(0) @binding(2) var densTex3D: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(64)
fn csBspX(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  if (row >= u32(DENS_Y * DENS_Z)) { return; }
  let base = row * u32(DENS_X);
  var line: array<f32, 128>;
  var anyNZ = false;
  for (var k = 0u; k < 128u; k++) {
    let v = bspCoefF32[base + k];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) { return; }

  var c0 = line[0];
  var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 128u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[127u] + BSP_Z1 * line[126u]);
  bspCoefF32[base + 127u] = 6.0 * cm;
  for (var k = 126; k >= 0; k--) {
    cm = BSP_Z1 * (cm - line[u32(k)]);
    bspCoefF32[base + u32(k)] = 6.0 * cm;
  }
}

@compute @workgroup_size(64)
fn csBspY(@builtin(global_invocation_id) id: vec3u) {
  let colId = id.x;
  if (colId >= u32(DENS_X * DENS_Z)) { return; }
  let cz = colId / u32(DENS_X);
  let cx = colId - cz * u32(DENS_X);
  let base = cz * u32(DENS_X * DENS_Y) + cx;
  let stride = u32(DENS_X);
  var line: array<f32, 64>;
  var anyNZ = false;
  for (var k = 0u; k < 64u; k++) {
    let v = bspCoefF32[base + k * stride];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) { return; }

  var c0 = line[0];
  var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 64u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[63u] + BSP_Z1 * line[62u]);
  bspCoefF32[base + 63u * stride] = 6.0 * cm;
  for (var k = 62; k >= 0; k--) {
    cm = BSP_Z1 * (cm - line[u32(k)]);
    bspCoefF32[base + u32(k) * stride] = 6.0 * cm;
  }
}

@compute @workgroup_size(64)
fn csBspZ(@builtin(global_invocation_id) id: vec3u) {
  let xyId = id.x;
  if (xyId >= u32(DENS_X * DENS_Y)) { return; }
  let cy = i32(xyId / u32(DENS_X));
  let cx = i32(xyId - u32(cy * DENS_X));
  let stride = u32(DENS_X * DENS_Y);
  var line: array<f32, 128>;
  var anyNZ = false;
  for (var k = 0u; k < 128u; k++) {
    let v = bspCoefF32[xyId + k * stride];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) {
    for (var k = 0; k < 128; k++) {
      textureStore(densTex3D, vec3i(cx, cy, k), vec4f(0.0));
    }
    return;
  }

  var c0 = line[0];
  var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 128u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[127u] + BSP_Z1 * line[126u]);
  var idx = xyId + 127u * stride;
  textureStore(densTex3D, vec3i(cx, cy, 127), vec4f(6.0 * cm, densRawF32[idx], 0.0, 0.0));
  for (var k = 126; k >= 0; k--) {
    cm = BSP_Z1 * (cm - line[u32(k)]);
    idx = xyId + u32(k) * stride;
    textureStore(densTex3D, vec3i(cx, cy, k), vec4f(6.0 * cm, densRawF32[idx], 0.0, 0.0));
  }
}
`;

// 6c. Tight 64x32x64 (0.082m) Surface-Band Classification + Tight Hardware zMin Cubes (~0.025 ms!) + 16KB 64-Bit Brick Mask!
export const SHADER_FINE_CLASSIFY_ZPRE = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read> fineMinMax: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> cellCulled: array<u32>;
@group(0) @binding(2) var<storage, read_write> zPreCubeCoords: array<u32>;
@group(0) @binding(3) var<storage, read_write> zPreCubeCnt: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> brickMask: array<atomic<u32>>; // 2,048 x 8 B = 16 KB!

@compute @workgroup_size(64)
fn csFineClassifyZPre(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= FINE_CELLS) { return; }
  let cz = i32(cid / u32(FINE_X * FINE_Y));
  let rem = cid - u32(cz * FINE_X * FINE_Y);
  let cy = i32(rem / u32(FINE_X));
  let cx = i32(rem - u32(cy * FINE_X));

  let own = fineMinMax[cid];
  if (own.y < 0.05) {
    cellCulled[cid] = 0u;
    return;
  }
  let brId = brickIdx(cx >> 2u, cy >> 2u, cz >> 2u);
  let bit = u32(cx & 3) | (u32(cy & 3) << 2u) | (u32(cz & 1) << 4u);
  let word = u32(cz & 3) >> 1u;
  atomicOr(&brickMask[brId * 2u + word], 1u << bit);

  var minD = own.x;
  var maxD = own.y;
  for (var dz = -1; dz <= 1; dz++) {
    let nz = cz + dz;
    if (nz < 0 || nz >= FINE_Z) { minD = 0.0; continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cy + dy;
      if (ny >= FINE_Y) { minD = 0.0; continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = cx + dx;
        if (nx < 0 || nx >= FINE_X) { minD = 0.0; continue; }
        if (ny < 0) {
          minD = min(minD, 99.0);
        } else {
          let mm = fineMinMax[fineIdx(nx, ny, nz)];
          minD = min(minD, mm.x);
          maxD = max(maxD, mm.y);
        }
      }
    }
  }
  // Surface-band culling: buried cells (minD >= 4.2 across entire 3x3x3 = 0.246m cube, strictly > iso=3.6) never touch F(x)=0!
  let deep = minD >= 4.2;
  cellCulled[cid] = select(0u, 1u, deep);
  // Tight conservative zMin cubes: emit ONLY surface-band cells whose 3x3x3 neighborhood reaches D >= 1.8 (well below iso=3.6!)
  if (!deep && maxD >= 1.8) {
    let slot = atomicAdd(&zPreCubeCnt[0], 1u);
    zPreCubeCoords[slot] = u32(cx) | (u32(cy) << 8u) | (u32(cz) << 16u);
  }
}
`;

// 6d. Surface-Band Active Particle Compaction (4 storage buffers)
export const SHADER_SURFACE_FILTER_COUNT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> partFineCell: array<u32>;
@group(0) @binding(2) var<storage, read> cellCulled: array<u32>;
@group(0) @binding(3) var<storage, read_write> activePktIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> activeCounter: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csSurfaceFilterCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }
  if (cellCulled[partFineCell[i]] != 0u) { return; }
  let slot = atomicAdd(&activeCounter[0], 1u);
  activePktIdx[slot] = i;
}
`;

export const SHADER_WRITE_SURF_INDIRECT = /* wgsl */`
@group(0) @binding(0) var<storage, read> activeCounter: array<u32>;
@group(0) @binding(1) var<storage, read> zPreCubeCnt: array<u32>;
@group(0) @binding(2) var<storage, read_write> surfDrawIndirect: array<u32>;
@group(0) @binding(3) var<storage, read_write> zPreDrawIndirect: array<u32>;

@compute @workgroup_size(1)
fn csWriteSurfIndirect() {
  surfDrawIndirect[0] = 6u;
  surfDrawIndirect[1] = activeCounter[0];
  surfDrawIndirect[2] = 0u;
  surfDrawIndirect[3] = 0u;
  zPreDrawIndirect[0] = 36u;
  zPreDrawIndirect[1] = zPreCubeCnt[0];
  zPreDrawIndirect[2] = 0u;
  zPreDrawIndirect[3] = 0u;
}
`;

// ============================================================ 7. Depth-Only Hardware 64x32x64 Surface-Block zMin Prepass (~0.025 ms!) & Sun Shadow Map
export const SHADER_SURF_ZPRE = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(2) var<storage, read> zPreCubeCoords: array<u32>;

@vertex
fn vsSurfZPre(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4f {
  let pk = zPreCubeCoords[iid];
  let cx = f32(pk & 255u);
  let cy = f32((pk >> 8u) & 255u);
  let cz = f32((pk >> 16u) & 255u);

  var verts = array<vec3f, 8>(
    vec3f(0.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(1.0, 1.0, 1.0), vec3f(0.0, 1.0, 1.0)
  );
  var idx = array<u32, 36>(
    0u, 2u, 1u,  0u, 3u, 2u,
    4u, 5u, 6u,  4u, 6u, 7u,
    0u, 1u, 5u,  0u, 5u, 4u,
    3u, 7u, 6u,  3u, 6u, 2u,
    0u, 4u, 7u,  0u, 7u, 3u,
    1u, 2u, 6u,  1u, 6u, 5u
  );
  let v = verts[idx[vid]] * 1.12 - vec3f(0.06);
  let wp = fluidGrid.bMin.xyz + (vec3f(cx, cy, cz) + v) * fluidGrid.fineCell.xyz;
  return ru.vp * vec4f(wp, 1.0);
}
`;

// Surface-Band Sun Shadow Map (1024^2 — only rasterizes active surface-band billboards!)
export const SHADER_LIQUID_SURF_SHADOW = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read> activePktIdx: array<u32>;

struct PktShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
};

@vertex
fn vsLiqSurfShadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> PktShOut {
  var o: PktShOut;
  let pIdx = activePktIdx[iid];
  let pk = livePkts[pIdx];
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0,  1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid];
  let rad = ru.isoP.x * 0.72;
  let wp = pk.p_st.xyz + ru.shRight.xyz * (c.x * rad) + ru.shUp.xyz * (c.y * rad);
  let rel = wp - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  o.pos = vec4f(sx, sy, sz, 1.0);
  o.local = c;
  return o;
}

@fragment
fn fsLiqSurfShadow(inp: PktShOut) {
  if (dot(inp.local, inp.local) > 1.0) { discard; }
}
`;

export const SHADER_LIQUID_PKT_SHADOW = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;

struct PktShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
};

@vertex
fn vsLiqPktShadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> PktShOut {
  var o: PktShOut;
  let pk = livePkts[iid];
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0,  1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid];
  let rad = ru.isoP.x * 0.72;
  let wp = pk.p_st.xyz + ru.shRight.xyz * (c.x * rad) + ru.shUp.xyz * (c.y * rad);
  let rel = wp - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  o.pos = vec4f(sx, sy, sz, 1.0);
  o.local = c;
  return o;
}

@fragment
fn fsLiqPktShadow(inp: PktShOut) {
  if (dot(inp.local, inp.local) > 1.0) { discard; }
}
`;

// ============================================================ 8. FRONTIER 1 RESOLVE: Hardware-Z + 16KB 64-Bit Brick/Cell DDA + Dynamic-AABB 128x64x128 Unser Cubic B-Spline F(t)=0!
// Storage buffers: 3 (fluidGrid, brickMask, probeGrid) | Shared memory: 0 B!
// Exact 64-bit brick & cell exit DDA (zero overshoot!) -> non-uniform grazing peak catch -> consistent B-spline bracketed secant -> exact analytical C^2 grad!
export const SHADER_LEVELSET_FAST = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(2) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(3) var<storage, read> probeGrid: array<u32>;
@group(0) @binding(4) var liqZMinTex: texture_depth_2d;
@group(0) @binding(5) var densTex3D: texture_3d<f32>;
@group(0) @binding(6) var colTex3D: texture_3d<f32>;
@group(0) @binding(7) var densSmp: sampler;
@group(0) @binding(8) var shadowTex: texture_depth_2d;
@group(0) @binding(9) var shadowSmp: sampler_comparison;
@group(0) @binding(10) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var geomOut: texture_storage_2d<rgba32float, write>;
` + LIQUID_SHADING_HELPERS + /* wgsl */`

const DENS_DIM_F: vec3f = vec3f(128.0, 64.0, 128.0);
const INV_DENS_DIM: vec3f = vec3f(1.0 / 128.0, 1.0 / 64.0, 1.0 / 128.0);

fn evalBsp3D(p: vec3f) -> f32 {
  let tc = (p - fluidGrid.bMin.xyz) * (fluidGrid.invSpan.xyz * DENS_DIM_F) - vec3f(0.5);
  let i = floor(tc);
  let f = tc - i;
  let om = vec3f(1.0) - f;
  let w0 = (1.0 / 6.0) * om * om * om;
  let w1 = vec3f(2.0 / 3.0) - 0.5 * f * f * (vec3f(2.0) - f);
  let w2 = vec3f(2.0 / 3.0) - 0.5 * om * om * (vec3f(2.0) - om);
  let w3 = (1.0 / 6.0) * f * f * f;

  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let h0 = (i - vec3f(0.5) + w1 / g0) * INV_DENS_DIM;
  let h1 = (i + vec3f(1.5) + w3 / g1) * INV_DENS_DIM;

  let s000 = textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h0.y, h0.z), 0.0).r;
  let s100 = textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h0.y, h0.z), 0.0).r;
  let s010 = textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h1.y, h0.z), 0.0).r;
  let s110 = textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h1.y, h0.z), 0.0).r;
  let s001 = textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h0.y, h1.z), 0.0).r;
  let s101 = textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h0.y, h1.z), 0.0).r;
  let s011 = textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h1.y, h1.z), 0.0).r;
  let s111 = textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h1.y, h1.z), 0.0).r;

  let c00 = mix(s100, s000, g0.x);
  let c10 = mix(s110, s010, g0.x);
  let c01 = mix(s101, s001, g0.x);
  let c11 = mix(s111, s011, g0.x);
  return mix(mix(c11, c01, g0.y), mix(c10, c00, g0.y), g0.z);
}

fn evalBspGradOut(p: vec3f) -> vec3f {
  let tc = (p - fluidGrid.bMin.xyz) * (fluidGrid.invSpan.xyz * DENS_DIM_F) - vec3f(0.5);
  let i = floor(tc);
  let f = tc - i;
  let om = vec3f(1.0) - f;
  let w0 = (1.0 / 6.0) * om * om * om;
  let w1 = vec3f(2.0 / 3.0) - 0.5 * f * f * (vec3f(2.0) - f);
  let w2 = vec3f(2.0 / 3.0) - 0.5 * om * om * (vec3f(2.0) - om);
  let w3 = (1.0 / 6.0) * f * f * f;
  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let h0 = (i - vec3f(0.5) + w1 / g0) * INV_DENS_DIM;
  let h1 = (i + vec3f(1.5) + w3 / g1) * INV_DENS_DIM;

  let dw0 = -0.5 * om * om;
  let dw1 =  0.5 * f * (3.0 * f - vec3f(4.0));
  let dw2 =  0.5 * om * (vec3f(4.0) - 3.0 * om);
  let dw3 =  0.5 * f * f;
  let dg0 = dw0 + dw1;
  let dg1 = dw2 + dw3;
  let dh0 = (i - vec3f(0.5) + dw1 / dg0) * INV_DENS_DIM;
  let dh1 = (i + vec3f(1.5) + dw3 / dg1) * INV_DENS_DIM;

  let gx00 = dg0.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh0.x, h0.y, h0.z), 0.0).r + dg1.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh1.x, h0.y, h0.z), 0.0).r;
  let gx10 = dg0.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh0.x, h1.y, h0.z), 0.0).r + dg1.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh1.x, h1.y, h0.z), 0.0).r;
  let gx01 = dg0.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh0.x, h0.y, h1.z), 0.0).r + dg1.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh1.x, h0.y, h1.z), 0.0).r;
  let gx11 = dg0.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh0.x, h1.y, h1.z), 0.0).r + dg1.x * textureSampleLevel(densTex3D, densSmp, vec3f(dh1.x, h1.y, h1.z), 0.0).r;
  let dDx = mix(mix(gx11, gx01, g0.y), mix(gx10, gx00, g0.y), g0.z);

  let gy00 = dg0.y * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, dh0.y, h0.z), 0.0).r + dg1.y * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, dh1.y, h0.z), 0.0).r;
  let gy10 = dg0.y * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, dh0.y, h0.z), 0.0).r + dg1.y * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, dh1.y, h0.z), 0.0).r;
  let gy01 = dg0.y * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, dh0.y, h1.z), 0.0).r + dg1.y * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, dh1.y, h1.z), 0.0).r;
  let gy11 = dg0.y * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, dh0.y, h1.z), 0.0).r + dg1.y * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, dh1.y, h1.z), 0.0).r;
  let dDy = mix(mix(gy11, gy01, g0.x), mix(gy10, gy00, g0.x), g0.z);

  let gz00 = dg0.z * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h0.y, dh0.z), 0.0).r + dg1.z * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h0.y, dh1.z), 0.0).r;
  let gz10 = dg0.z * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h0.y, dh0.z), 0.0).r + dg1.z * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h0.y, dh1.z), 0.0).r;
  let gz01 = dg0.z * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h1.y, dh0.z), 0.0).r + dg1.z * textureSampleLevel(densTex3D, densSmp, vec3f(h0.x, h1.y, dh1.z), 0.0).r;
  let gz11 = dg0.z * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h1.y, dh0.z), 0.0).r + dg1.z * textureSampleLevel(densTex3D, densSmp, vec3f(h1.x, h1.y, dh1.z), 0.0).r;
  let dDz = mix(mix(gz11, gz01, g0.x), mix(gz10, gz00, g0.x), g0.y);

  // Chain rule for anisotropic dynamic AABB: d/dx_world = d/dtc * (DENS_DIM / span)
  return vec3f(-dDx, -dDy, -dDz) * (fluidGrid.invSpan.xyz * DENS_DIM_F);
}

fn isFineCellOcc(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> bool {
  let uvw = (p - bMinG) * invSpanG;
  if (!all(uvw >= vec3f(0.0)) || !all(uvw <= vec3f(1.0))) { return false; }
  let fc = clamp(vec3i(floor(uvw * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z)))), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
  let bm = brickMask[brickIdx(fc.x >> 2u, fc.y >> 2u, fc.z >> 2u)];
  let bit = u32(fc.x & 3) | (u32(fc.y & 3) << 2u) | (u32(fc.z & 1) << 4u);
  let wv = select(bm.x, bm.y, ((fc.z & 2) != 0));
  return (wv & (1u << bit)) != 0u;
}

@compute @workgroup_size(8, 8)
fn csLevelSetFast(@builtin(global_invocation_id) id: vec3u) {
  let px = id.x;
  let py = id.y;
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  if (px >= W || py >= H) { return; }

  let sx = ((f32(px) + 0.5) / ru.screen.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / ru.screen.y) * 2.0;
  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (sx * tanX) + ru.camUp.xyz * (sy * tanY));

  let bMinG = fluidGrid.bMin.xyz;
  let bMaxG = fluidGrid.bMax.xyz;
  let invSpanG = fluidGrid.invSpan.xyz;
  let fineCellG = fluidGrid.fineCell.xyz;
  let ch = intersectChamber(ro, rd);
  let useZPre = ru.screen.z > 0.5;

  var hit = false;
  var hitFromBsp = false;
  var tHit = ch.t;
  var hitN = vec3f(0.0, 1.0, 0.0);
  var hitCol = vec3f(0.85, 0.65, 0.25);

  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-6)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-6)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-6))
  );
  let tBox0 = (bMinG - ro) * invD;
  let tBox1 = (bMaxG - ro) * invD;
  let tEntry = max(max(min(tBox0.x, tBox1.x), min(tBox0.y, tBox1.y)), max(min(tBox0.z, tBox1.z), 0.15));
  let tEnd   = min(min(max(tBox0.x, tBox1.x), max(tBox0.y, tBox1.y)), min(max(tBox0.z, tBox1.z), ch.t));

  var doMarch = tEntry < tEnd;
  var tStart = tEntry;

  if (useZPre && doMarch) {
    // O(1) warp-uniform check (2 L1-cached bit tests): if camera or near plane is inside ANY occupied cell / zPre cube,
    // bypass liqZMinTex so back-face culling of enclosing cubes never skips front liquid!
    let camNearFluid = isFineCellOcc(ro, bMinG, invSpanG) || isFineCellOcc(ro + ru.camFwd.xyz * 0.14, bMinG, invSpanG);
    if (!camNearFluid) {
      let ndcZ = textureLoad(liqZMinTex, vec2i(i32(px), i32(py)), 0);
      if (ndcZ >= 0.99999) {
        doMarch = false;
      } else {
        let aP = 30.0 / 29.92;
        let bP = -(30.0 * 0.08) / 29.92;
        let zView = bP / min(ndcZ - aP, -1e-6);
        let cosCam = max(dot(rd, ru.camFwd.xyz), 0.15);
        tStart = max(tEntry, zView / cosCam - 0.020);
        if (tStart >= tEnd) { doMarch = false; }
      }
    }
  }

  // PHASE 1: Pure 1-tap hardware trilinear march with exact 64-bit brick & cell exit DDA (zero overshoot!)
  let iso = ru.isoP.z;
  let brickSz = fineCellG * 4.0;
  let fineScale = invSpanG * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z));
  let posStep = rd >= vec3f(0.0);
  var tLo = tStart;
  var tHi = tStart;
  var dLo = 0.0;
  var dHi = 0.0;

  if (doMarch) {
    var t = tStart;
    var prevT = tStart;
    var prev2T = tStart;
    var prevD = 0.0;
    var prev2D = 0.0;

    for (var st = 0; st < 320; st++) {
      if (t > tEnd) { break; }
      let p = ro + rd * t;
      let dRaw = textureSampleLevel(densTex3D, densSmp, (p - bMinG) * invSpanG, 0.0).g;

      if (dRaw < 0.03 && prevD < 0.03) {
        prev2D = 0.0; prevD = 0.0; prev2T = t; prevT = t;
        if (useZPre) {
          let fc = clamp(vec3i(floor((p - bMinG) * fineScale)), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
          let br = vec3i(fc.x >> 2u, fc.y >> 2u, fc.z >> 2u);
          let bm = brickMask[brickIdx(br.x, br.y, br.z)];
          if ((bm.x | bm.y) == 0u) {
            let bMin = bMinG + vec3f(br) * brickSz;
            let bExitV = (select(bMin, bMin + brickSz, posStep) - ro) * invD;
            let tExit = min(bExitV.x, min(bExitV.y, bExitV.z));
            t = max(t + 0.015, tExit + 0.002);
            continue;
          }
          let bit = u32(fc.x & 3) | (u32(fc.y & 3) << 2u) | (u32(fc.z & 1) << 4u);
          let wv = select(bm.x, bm.y, ((fc.z & 2) != 0));
          if ((wv & (1u << bit)) == 0u) {
            let cMin = bMinG + vec3f(fc) * fineCellG;
            let cExitV = (select(cMin, cMin + fineCellG, posStep) - ro) * invD;
            let tExit = min(cExitV.x, min(cExitV.y, cExitV.z));
            t = max(t + 0.015, tExit + 0.002);
            continue;
          }
          t += 0.044;
        } else {
          t += 0.017;
        }
        continue;
      }

      if (dRaw >= iso) {
        tLo = prevT; dLo = prevD;
        tHi = t;     dHi = dRaw;
        hit = true;
        break;
      }

      // Exact non-uniform 3-point parabolic grazing peak catch (handles unequal step sizes after empty-space jumps!)
      if (prevD > prev2D && prevD > dRaw && prevD >= iso * 0.44 && prevT > prev2T + 1e-5) {
        let h1 = prevT - prev2T;
        let h2 = t - prevT;
        let s1 = (prevD - prev2D) / h1;
        let s2 = (dRaw - prevD) / max(h2, 1e-5);
        let a2 = (s2 - s1) / max(h1 + h2, 1e-5);
        if (a2 < -1e-4) {
          let c1 = (s1 * h2 + s2 * h1) / max(h1 + h2, 1e-5);
          var tP = clamp(prevT - c1 / (2.0 * a2), prev2T, t);
          var dP = evalBsp3D(ro + rd * tP);
          if (dP < iso) {
            let dpStep = 0.28 * min(h1, h2);
            let tP2 = clamp(tP + dpStep, prev2T, t);
            let dP2 = evalBsp3D(ro + rd * tP2);
            if (dP2 > dP) { tP = tP2; dP = dP2; }
            else {
              let tP3 = clamp(tP - dpStep, prev2T, t);
              let dP3 = evalBsp3D(ro + rd * tP3);
              if (dP3 > dP) { tP = tP3; dP = dP3; }
            }
          }
          if (dP >= iso) {
            tLo = prev2T; dLo = prev2D;
            tHi = tP;     dHi = dP;
            hit = true;
            hitFromBsp = true;
            break;
          }
        }
      }

      prev2D = prevD; prev2T = prevT;
      prevD = dRaw;   prevT = t;
      t += select(0.015, 0.022, (dRaw < 0.8));
    }
  }

  // PHASE 2 (100% Lockstep, 2-step B-spline secant + 1 exact C^2 analytical grad!)
  if (hit) {
    var a = max(tEntry, tLo - 0.010);
    var fa = iso - evalBsp3D(ro + rd * a);
    var b = tHi;
    var fb = iso - dHi;
    if (fa <= 0.0 && a > tEntry) {
      a = max(tEntry, a - 0.022);
      fa = iso - evalBsp3D(ro + rd * a);
    }
    if (fa <= 0.0) {
      tHit = a;
    } else {
      var tCur = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.1, 0.9);
      let f1 = iso - evalBsp3D(ro + rd * tCur);
      if (f1 > 0.0) { a = tCur; fa = f1; } else { b = tCur; fb = f1; }
      tCur = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.1, 0.9);
      let f2 = iso - evalBsp3D(ro + rd * tCur);
      if (f2 > 0.0) { a = tCur; fa = f2; } else { b = tCur; fb = f2; }
      tHit = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.1, 0.9);
    }
    let xHit = ro + rd * tHit;
    let g = evalBspGradOut(xHit);
    let gL = length(g);
    hitN = select(vec3f(0.0, 1.0, 0.0), g / gL, (gL > 1e-5));
    hitCol = textureSampleLevel(colTex3D, densSmp, (xHit - bMinG) * invSpanG, 0.0).rgb;
  }

  var finalRgb = vec3f(0.0);
  var outG = vec4f(0.0, 0.0, 0.0, -1.0);
  if (hit && tHit < ch.t) {
    let hp = ro + rd * tHit;
    var shadeN = hitN;
    if (dot(shadeN, rd) > 0.0) { shadeN = -shadeN; }
    let sh = sunShadowLiqPCF(hp, shadeN, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, shadeN);
    finalRgb = shadeLiquidSurface(hp, shadeN, rd, hitCol, 0.92, ru, gi, sh, shadowTex, shadowSmp);
    outG = vec4f(hitN, tHit);
  } else if (ch.isSky != 0u) {
    finalRgb = pow(acesLiq(skyRadianceLiq(rd) * 0.78), vec3f(1.0 / 2.2));
  } else {
    let hp = ro + rd * ch.t;
    let sh = sunShadowLiqPCF(hp, ch.n, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, ch.n);
    finalRgb = shadeLiquidPbr(hp, ch.n, -rd, ch.alb, ch.gloss, 0.0, ru, gi, sh);
  }
  finalRgb = addLanternGlow(finalRgb, ro, rd, select(ch.t, tHit, hit), ru);
  textureStore(colorOut, vec2u(px, py), vec4f(finalRgb, select(0.0, 1.0, (hit && tHit < ch.t))));
  if (ru.flags.z > 0.5) {
    textureStore(geomOut, vec2u(px, py), outG);
  }
}
`;

// ============================================================ 9. GPU Marching Cubes 64^3 & 96^3 Baselines (Exact Parity + Crystal Water Support!)
const MC_STRUCTS = /* wgsl */`
struct McU {
  dims: vec4u,   // x: nx, y: ny, z: nz, w: nPkts
  cells: vec4u,  // x: nx-1, y: ny-1, z: nz-1, w: maxTris
  grid: vec4f,   // xyz: dx, dy, dz, w: isoVal
  splat: vec4f,  // x: R, y: invR2, z: pad, w: stencilRad
};
`;

export const SHADER_MC_SPLAT = LIQUID_COMMON + MC_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> mcDensU32: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> mcColU32: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csMcSplat(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= mu.dims.w) { return; }
  let pk = livePkts[i];
  let p = pk.p_st.xyz;
  let col = clamp(pk.col_mat.rgb, vec3f(0.0), vec3f(1.0));
  let nx = i32(mu.dims.x); let ny = i32(mu.dims.y); let nz = i32(mu.dims.z);
  let dx = mu.grid.x; let dy = mu.grid.y; let dz = mu.grid.z;
  let invR2 = mu.splat.y;
  let sr = i32(mu.splat.w + 0.5);

  let rel = p - CHAMBER_MIN;
  let gx = i32(floor(rel.x / dx + 0.5));
  let gy = i32(floor(rel.y / dy + 0.5));
  let gz = i32(floor(rel.z / dz + 0.5));

  for (var oz = -sr; oz <= sr; oz++) {
    let vz = gz + oz;
    if (vz < 1 || vz >= nz - 1) { continue; }
    let pz = CHAMBER_MIN.z + f32(vz) * dz - p.z;
    for (var oy = -sr; oy <= sr; oy++) {
      let vy = gy + oy;
      if (vy < 1 || vy >= ny - 1) { continue; }
      let py = CHAMBER_MIN.y + f32(vy) * dy - p.y;
      for (var ox = -sr; ox <= sr; ox++) {
        let vx = gx + ox;
        if (vx < 1 || vx >= nx - 1) { continue; }
        let px = CHAMBER_MIN.x + f32(vx) * dx - p.x;
        let q = 1.0 - (px * px + py * py + pz * pz) * invR2;
        if (q > 0.0) {
          let w = q * q * q;
          let wu = u32(w * 2048.0 + 0.5);
          if (wu > 0u) {
            let vid = u32((vz * ny + vy) * nx + vx);
            atomicAdd(&mcDensU32[vid], wu);
            let cBase = vid * 3u;
            atomicAdd(&mcColU32[cBase + 0u], u32(f32(wu) * col.r));
            atomicAdd(&mcColU32[cBase + 1u], u32(f32(wu) * col.g));
            atomicAdd(&mcColU32[cBase + 2u], u32(f32(wu) * col.b));
          }
        }
      }
    }
  }
}
`;

export const SHADER_MC_NORMALIZE = MC_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read_write> mcDensU32: array<u32>;
@group(0) @binding(2) var<storage, read_write> mcColU32: array<u32>;
@group(0) @binding(3) var<storage, read_write> mcField: array<vec4f>;

@compute @workgroup_size(64)
fn csMcNormalize(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  let totalVox = mu.dims.x * mu.dims.y * mu.dims.z;
  if (vid >= totalVox) { return; }
  let du = mcDensU32[vid];
  let cBase = vid * 3u;
  if (du > 0u) {
    let invD = 1.0 / f32(du);
    mcField[vid] = vec4f(
      f32(mcColU32[cBase + 0u]) * invD,
      f32(mcColU32[cBase + 1u]) * invD,
      f32(mcColU32[cBase + 2u]) * invD,
      f32(du) * (1.0 / 2048.0)
    );
    mcDensU32[vid] = 0u;
    mcColU32[cBase + 0u] = 0u;
    mcColU32[cBase + 1u] = 0u;
    mcColU32[cBase + 2u] = 0u;
  } else {
    mcField[vid] = vec4f(0.85, 0.65, 0.25, 0.0);
  }
}
`;

export const SHADER_MC_COUNT = MC_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> mcField: array<vec4f>;
@group(0) @binding(2) var<storage, read> mcTriCountTbl: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellTriCounts: array<u32>;

@compute @workgroup_size(64)
fn csMcCount(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  let cnx = mu.cells.x; let cny = mu.cells.y; let cnz = mu.cells.z;
  if (cid >= cnx * cny * cnz) { return; }
  let cz = cid / (cnx * cny);
  let rem = cid - cz * cnx * cny;
  let cy = rem / cnx;
  let cx = rem - cy * cnx;
  let nx = mu.dims.x; let ny = mu.dims.y;
  let iso = mu.grid.w;
  let b0 = (cz * ny + cy) * nx + cx;
  let b1 = ((cz + 1u) * ny + cy) * nx + cx;
  let b2 = (cz * ny + (cy + 1u)) * nx + cx;
  let b3 = ((cz + 1u) * ny + (cy + 1u)) * nx + cx;
  var mask = 0u;
  if (mcField[b0].w >= iso)      { mask |= 1u; }
  if (mcField[b0 + 1u].w >= iso) { mask |= 2u; }
  if (mcField[b1 + 1u].w >= iso) { mask |= 4u; }
  if (mcField[b1].w >= iso)      { mask |= 8u; }
  if (mcField[b2].w >= iso)      { mask |= 16u; }
  if (mcField[b2 + 1u].w >= iso) { mask |= 32u; }
  if (mcField[b3 + 1u].w >= iso) { mask |= 64u; }
  if (mcField[b3].w >= iso)      { mask |= 128u; }
  cellTriCounts[cid] = mcTriCountTbl[mask];
}
`;

export const SHADER_MC_WRITE_INDIRECT = MC_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> scanBlockSums: array<u32>;
@group(0) @binding(2) var<storage, read_write> mcDrawIndirect: array<u32>;
@group(0) @binding(3) var<storage, read_write> mcStats: array<u32>;

@compute @workgroup_size(1)
fn csMcWriteIndirect() {
  let rawTris = scanBlockSums[1024u];
  let clamped = min(rawTris, mu.cells.w);
  mcDrawIndirect[0] = clamped * 3u;
  mcDrawIndirect[1] = 1u;
  mcDrawIndirect[2] = 0u;
  mcDrawIndirect[3] = 0u;
  mcStats[0] = clamped;
  mcStats[1] = rawTris;
  mcStats[2] = 0u;
  mcStats[3] = 0u;
}
`;

export const SHADER_MC_EMIT = LIQUID_COMMON + MC_STRUCTS + /* wgsl */`
struct McVert {
  p_pad: vec4f,
  n_pad: vec4f,
  c_pad: vec4f,
};

@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> mcField: array<vec4f>;
@group(0) @binding(2) var<storage, read> mcEdgeTbl: array<u32>;
@group(0) @binding(3) var<storage, read> mcTriTbl: array<i32>;
@group(0) @binding(4) var<storage, read> cellOffsets: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> mcTriVbo: array<McVert>;

fn sampleGrad(ix: u32, iy: u32, iz: u32) -> vec3f {
  let nx = mu.dims.x; let ny = mu.dims.y; let nz = mu.dims.z;
  let xm = select(0u, ix - 1u, (ix > 0u));
  let xp = min(ix + 1u, nx - 1u);
  let ym = select(0u, iy - 1u, (iy > 0u));
  let yp = min(iy + 1u, ny - 1u);
  let zm = select(0u, iz - 1u, (iz > 0u));
  let zp = min(iz + 1u, nz - 1u);
  let gx = (mcField[(iz * ny + iy) * nx + xp].w - mcField[(iz * ny + iy) * nx + xm].w) / mu.grid.x;
  let gy = (mcField[(iz * ny + yp) * nx + ix].w - mcField[(iz * ny + ym) * nx + ix].w) / mu.grid.y;
  let gz = (mcField[(zp * ny + iy) * nx + ix].w - mcField[(zm * ny + iy) * nx + ix].w) / mu.grid.z;
  let g = vec3f(-gx, -gy, -gz);
  let l = length(g);
  return select(vec3f(0.0, 1.0, 0.0), g / l, (l > 1e-5));
}

@compute @workgroup_size(64)
fn csMcEmit(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  let cnx = mu.cells.x; let cny = mu.cells.y; let cnz = mu.cells.z;
  if (cid >= cnx * cny * cnz) { return; }

  let offCnt = cellOffsets[cid];
  let nT = offCnt.y;
  if (nT == 0u) { return; }
  let baseTri = offCnt.x;
  if (baseTri >= mu.cells.w) { return; }

  let cz = cid / (cnx * cny);
  let rem = cid - cz * cnx * cny;
  let cy = rem / cnx;
  let cx = rem - cy * cnx;
  let nx = mu.dims.x; let ny = mu.dims.y;
  let iso = mu.grid.w;

  var cOff = array<vec3u, 8>(
    vec3u(0u,0u,0u), vec3u(1u,0u,0u), vec3u(1u,0u,1u), vec3u(0u,0u,1u),
    vec3u(0u,1u,0u), vec3u(1u,1u,0u), vec3u(1u,1u,1u), vec3u(0u,1u,1u)
  );
  var ePair = array<vec2u, 12>(
    vec2u(0u,1u), vec2u(1u,2u), vec2u(2u,3u), vec2u(3u,0u),
    vec2u(4u,5u), vec2u(5u,6u), vec2u(6u,7u), vec2u(7u,4u),
    vec2u(0u,4u), vec2u(1u,5u), vec2u(2u,6u), vec2u(3u,7u)
  );

  var cPos: array<vec3f, 8>;
  var cFld: array<vec4f, 8>;
  var cNrm: array<vec3f, 8>;
  var mask = 0u;
  for (var c = 0u; c < 8u; c++) {
    let ix = cx + cOff[c].x;
    let iy = cy + cOff[c].y;
    let iz = cz + cOff[c].z;
    let f = mcField[(iz * ny + iy) * nx + ix];
    cFld[c] = f;
    cPos[c] = CHAMBER_MIN + vec3f(f32(ix) * mu.grid.x, f32(iy) * mu.grid.y, f32(iz) * mu.grid.z);
    cNrm[c] = sampleGrad(ix, iy, iz);
    if (f.w >= iso) { mask |= (1u << c); }
  }

  let eMask = mcEdgeTbl[mask];
  var ePos: array<vec3f, 12>;
  var eNrm: array<vec3f, 12>;
  var eCol: array<vec3f, 12>;
  for (var e = 0u; e < 12u; e++) {
    if ((eMask & (1u << e)) != 0u) {
      let a = ePair[e].x;
      let b = ePair[e].y;
      let dA = cFld[a].w;
      let dB = cFld[b].w;
      let denom = dB - dA;
      let t = select(0.5, clamp((iso - dA) / denom, 0.0, 1.0), (abs(denom) > 1e-6));
      ePos[e] = mix(cPos[a], cPos[b], t);
      eNrm[e] = normalize(mix(cNrm[a], cNrm[b], t));
      eCol[e] = mix(cFld[a].rgb, cFld[b].rgb, t);
    }
  }

  let tblBase = mask * 16u;
  for (var tIdx = 0u; tIdx < nT; tIdx++) {
    let outTri = baseTri + tIdx;
    if (outTri >= mu.cells.w) { break; }
    let e0 = u32(mcTriTbl[tblBase + tIdx * 3u + 0u]);
    let e1 = u32(mcTriTbl[tblBase + tIdx * 3u + 1u]);
    let e2 = u32(mcTriTbl[tblBase + tIdx * 3u + 2u]);
    let vb = outTri * 3u;
    mcTriVbo[vb + 0u] = McVert(vec4f(ePos[e0], 1.0), vec4f(eNrm[e0], 0.0), vec4f(eCol[e0], 1.0));
    mcTriVbo[vb + 1u] = McVert(vec4f(ePos[e1], 1.0), vec4f(eNrm[e1], 0.0), vec4f(eCol[e1], 1.0));
    mcTriVbo[vb + 2u] = McVert(vec4f(ePos[e2], 1.0), vec4f(eNrm[e2], 0.0), vec4f(eCol[e2], 1.0));
  }
}
`;

export const SHADER_LIQUID_TRI_SHADOW = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
struct TriIn {
  @location(0) p_pad: vec4f,
  @location(1) n_pad: vec4f,
  @location(2) c_pad: vec4f,
};
@vertex
fn vsLiqTriShadow(inp: TriIn) -> @builtin(position) vec4f {
  let rel = inp.p_pad.xyz - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, sz, 1.0);
}
`;

export const SHADER_LIQUID_TRI_RENDER = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> probeGrid: array<u32>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSmp: sampler_comparison;
` + LIQUID_SHADING_HELPERS + /* wgsl */`

struct TriIn {
  @location(0) p_pad: vec4f,
  @location(1) n_pad: vec4f,
  @location(2) c_pad: vec4f, // w: 0=chamber wall, 1=MC liquid, 2=floor checker, 3=sky
};
struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) col_fl: vec4f,
};
struct McScoreOut {
  @location(0) color: vec4f,
  @location(1) geom: vec4f,
};

@vertex
fn vsMcPrimary(inp: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = ru.vp * vec4f(inp.p_pad.xyz, 1.0);
  o.wp = inp.p_pad.xyz;
  o.wn = inp.n_pad.xyz;
  o.col_fl = inp.c_pad;
  return o;
}

fn evalMcFrag(inp: TriOut) -> McScoreOut {
  var o: McScoreOut;
  let fl = i32(inp.col_fl.w + 0.5);
  let dv = inp.wp - ru.camPos.xyz;
  let tDist = length(dv);
  let rd = dv / max(tDist, 1e-6);
  let viewD = -rd;
  if (fl == 3) {
    var sc = pow(acesLiq(skyRadianceLiq(rd) * 0.78), vec3f(1.0 / 2.2));
    sc = addLanternGlow(sc, ru.camPos.xyz, rd, tDist, ru);
    o.color = vec4f(sc, 0.0);
    o.geom = vec4f(0.0, 0.0, 0.0, -1.0);
    return o;
  }
  let rawN = normalize(inp.wn);
  var n = rawN;
  if (dot(n, viewD) < 0.0) { n = -n; }
  var alb = inp.col_fl.rgb;
  var gloss = 0.08;
  var isLiq = 0.0;
  if (fl == 2) {
    alb = floorCheckerLiq(inp.wp);
    gloss = 0.35;
  } else if (fl == 1) {
    isLiq = 1.0;
    gloss = 0.92;
  } else {
    let p = inp.wp;
    if (rawN.y < -0.5) {
      let trim = select(0.0, 1.0, (abs(p.x) < 1.48 && abs(p.z) < 1.48));
      alb = mix(vec3f(0.76, 0.72, 0.65), vec3f(0.55, 0.50, 0.44), trim);
      gloss = 0.05;
    } else if (rawN.x > 0.5) {
      let dado = select(0.0, 1.0, (p.y < 0.42));
      alb = mix(vec3f(0.84, 0.16, 0.14), vec3f(0.28, 0.12, 0.12), dado);
      gloss = 0.08;
    } else if (rawN.x < -0.5) {
      let dado = select(0.0, 1.0, (p.y < 0.42));
      alb = mix(vec3f(0.10, 0.68, 0.66), vec3f(0.10, 0.26, 0.27), dado);
      gloss = 0.08;
    } else if (rawN.z > 0.5) {
      let archBand = smoothstep(0.05, 0.0, abs(length(vec2f(p.x, p.y - 2.05)) - 1.85));
      let dado = select(0.0, 1.0, (p.y < 0.42));
      alb = mix(vec3f(0.76, 0.72, 0.66), vec3f(0.64, 0.60, 0.55), archBand * 0.5);
      alb = mix(alb, vec3f(0.24, 0.23, 0.22), dado);
      gloss = 0.06;
    }
  }
  let sh = sunShadowLiqPCF(inp.wp, n, ru, shadowTex, shadowSmp);
  let gi = giSampleProbeRgb9e5(inp.wp, n);
  var rgb = vec3f(0.0);
  if (fl == 1) {
    rgb = shadeLiquidSurface(inp.wp, n, rd, alb, gloss, ru, gi, sh, shadowTex, shadowSmp);
  } else {
    rgb = shadeLiquidPbr(inp.wp, n, viewD, alb, gloss, 0.0, ru, gi, sh);
  }
  rgb = addLanternGlow(rgb, ru.camPos.xyz, rd, tDist, ru);
  o.color = vec4f(rgb, isLiq);
  o.geom = select(vec4f(0.0, 0.0, 0.0, -1.0), vec4f(rawN, tDist), (fl == 1));
  return o;
}

@fragment
fn fsMcMain(inp: TriOut) -> @location(0) vec4f {
  return evalMcFrag(inp).color;
}

@fragment
fn fsMcScore(inp: TriOut) -> McScoreOut {
  return evalMcFrag(inp);
}
`;

// ============================================================ 10. Exact Continuous C^2 Poly6 SPH Implicit Ground Truth
export const SHADER_CELL_NEAR_OCC = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read> fluidCells: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> cellNearOcc: array<u32>;

@compute @workgroup_size(64)
fn csCellNearOcc(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= GRID_CELLS) { return; }
  let cz = i32(cid / u32(GRID_X * GRID_Y));
  let rem = cid - u32(cz * GRID_X * GRID_Y);
  let cy = i32(rem / u32(GRID_X));
  let cx = i32(rem - u32(cy * GRID_X));
  var occ = 0u;
  for (var dz = -1; dz <= 1; dz++) {
    let nz = cz + dz;
    if (nz < 0 || nz >= GRID_Z) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cy + dy;
      if (ny < 0 || ny >= GRID_Y) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = cx + dx;
        if (nx < 0 || nx >= GRID_X) { continue; }
        occ += fluidCells[gridIdx(vec3i(nx, ny, nz))].y;
      }
    }
  }
  cellNearOcc[cid] = select(0u, 1u, (occ > 0u));
}
`;

export const SHADER_EXACT_LIQUID_GT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> fluidCells: array<vec2u>;
@group(0) @binding(2) var<storage, read> cellNearOcc: array<u32>;
@group(0) @binding(3) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(4) var<storage, read> sortedCol: array<vec4f>;
@group(0) @binding(5) var<storage, read> probeGrid: array<u32>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var geomOut: texture_storage_2d<rgba32float, write>;
` + LIQUID_SHADING_HELPERS + /* wgsl */`

struct GtField {
  dens: f32,
  grad: vec3f,
  col: vec3f,
};

fn evalExactFluidField(p: vec3f, invR2: f32, wantColor: bool) -> GtField {
  let cc = gridCoord(p);
  var dens = 0.0;
  var grad = vec3f(0.0);
  var cSum = vec3f(0.0);
  for (var dz = -1; dz <= 1; dz++) {
    let nz = cc.z + dz;
    if (nz < 0 || nz >= GRID_Z) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = cc.y + dy;
      if (ny < 0 || ny >= GRID_Y) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = cc.x + dx;
        if (nx < 0 || nx >= GRID_X) { continue; }
        let cell = fluidCells[gridIdx(vec3i(nx, ny, nz))];
        let end = cell.x + cell.y;
        for (var j = cell.x; j < end; j++) {
          let d = p - sortedPos[j].xyz;
          let q = 1.0 - dot(d, d) * invR2;
          if (q > 0.0) {
            let q2 = q * q;
            let w = q2 * q;
            dens += w;
            grad += d * (6.0 * invR2 * q2);
            if (wantColor) { cSum += sortedCol[j].rgb * w; }
          }
        }
      }
    }
  }
  return GtField(dens, grad, select(vec3f(0.85, 0.65, 0.25), cSum / max(dens, 1e-6), (wantColor && dens > 1e-6)));
}

@compute @workgroup_size(8, 8)
fn csExactLiquidGT(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  let py = id.y + u32(ru.isoP.w + 0.5);
  let px = id.x;
  if (px >= W || py >= H) { return; }

  let sx = ((f32(px) + 0.5) / ru.screen.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / ru.screen.y) * 2.0;
  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (sx * tanX) + ru.camUp.xyz * (sy * tanY));

  let ch = intersectChamber(ro, rd);
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-6)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-6)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-6))
  );
  let t0 = (CHAMBER_MIN - ro) * invD;
  let t1 = (CHAMBER_MAX - ro) * invD;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.15));
  let tFar  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), ch.t));

  var hit = false;
  var tHit = ch.t;
  var hitN = vec3f(0.0, 1.0, 0.0);
  var hitCol = vec3f(0.85, 0.65, 0.25);

  if (tNear < tFar) {
    let invR2 = ru.isoP.y;
    let iso = ru.isoP.z;
    let stepSz = 0.008;
    var t = tNear;
    var prevT = t;
    var prevD = 0.0;
    var prev2D = 0.0;
    for (var s = 0; s < 960; s++) {
      if (t > tFar) { break; }
      let p = ro + rd * t;
      let cid = gridIdx(gridCoord(p));
      if (cellNearOcc[cid] == 0u) {
        prev2D = 0.0;
        prevD = 0.0;
        prevT = t;
        t += 0.075;
        continue;
      }
      let ev = evalExactFluidField(p, invR2, false);
      var brLo = prevT;
      var brHi = t;
      var brFound = false;
      if (ev.dens >= iso) {
        brFound = true;
      } else if (prevD > prev2D && prevD > ev.dens && prevD > iso * 0.70) {
        let denom = prev2D - 2.0 * prevD + ev.dens;
        if (denom < -1e-5) {
          let sPeak = clamp(0.5 * (prev2D - ev.dens) / denom, -0.5, 0.5);
          let tPeak = prevT + sPeak * stepSz;
          let evP = evalExactFluidField(ro + rd * tPeak, invR2, false);
          if (evP.dens >= iso) {
            brLo = max(tNear, prevT - stepSz);
            brHi = tPeak;
            brFound = true;
          }
        }
      }
      if (brFound) {
        var lo = brLo;
        var hi = brHi;
        for (var b = 0; b < 10; b++) {
          let mid = 0.5 * (lo + hi);
          let mEv = evalExactFluidField(ro + rd * mid, invR2, false);
          if (mEv.dens >= iso) { hi = mid; } else { lo = mid; }
        }
        tHit = 0.5 * (lo + hi);
        let fin = evalExactFluidField(ro + rd * tHit, invR2, true);
        let gLen = length(fin.grad);
        hitN = select(vec3f(0.0, 1.0, 0.0), fin.grad / gLen, (gLen > 1e-5));
        hitCol = fin.col;
        hit = true;
        break;
      }
      prev2D = prevD;
      prevD = ev.dens;
      prevT = t;
      t += stepSz;
    }
  }

  var finalRgb = vec3f(0.0);
  var outG = vec4f(0.0, 0.0, 0.0, -1.0);
  if (hit) {
    let hp = ro + rd * tHit;
    var shadeN = hitN;
    if (dot(shadeN, rd) > 0.0) { shadeN = -shadeN; }
    let sh = sunShadowLiqPCF(hp, shadeN, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, shadeN);
    finalRgb = shadeLiquidSurface(hp, shadeN, rd, hitCol, 0.92, ru, gi, sh, shadowTex, shadowSmp);
    outG = vec4f(hitN, tHit);
  } else if (ch.isSky != 0u) {
    finalRgb = pow(acesLiq(skyRadianceLiq(rd) * 0.78), vec3f(1.0 / 2.2));
  } else {
    let hp = ro + rd * ch.t;
    let sh = sunShadowLiqPCF(hp, ch.n, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, ch.n);
    finalRgb = shadeLiquidPbr(hp, ch.n, -rd, ch.alb, ch.gloss, 0.0, ru, gi, sh);
  }
  finalRgb = addLanternGlow(finalRgb, ro, rd, select(ch.t, tHit, hit), ru);
  textureStore(colorOut, vec2u(px, py), vec4f(finalRgb, select(0.0, 1.0, hit)));
  textureStore(geomOut, vec2u(px, py), outG);
}
`;

// ============================================================ 11. Unified GPU Pixel-for-Pixel Scoring & Blit / Heatmap
export const SHADER_SCORE = /* wgsl */`
struct ScoreU {
  dims: vec4u, // x: W, y: H, z: tilesX, w: absNormalDot
  thr: vec4f,  // x: bgJumpThresh
};

struct TileScore {
  counts0: vec4u, // x: refHits, y: bothHits, z: holes, w: overhang
  counts1: vec4u, // x: bgJump, y: matchedHits, z: totalPx, w: unionHits
  sums0: vec4f,   // x: sumDepthSqMatched, y: sumDepthSqAll, z: sumNormDegMatched, w: sumNormDegAll
  sums1: vec4f,   // x: sumRgbSq, y: maxDepthErrMatched, z: pad, w: pad
};

@group(0) @binding(0) var<uniform> su: ScoreU;
@group(0) @binding(1) var refColTex: texture_2d<f32>;
@group(0) @binding(2) var refGeomTex: texture_2d<f32>;
@group(0) @binding(3) var candColTex: texture_2d<f32>;
@group(0) @binding(4) var candGeomTex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> tileScores: array<TileScore>;
@group(0) @binding(6) var<storage, read_write> normHist: array<atomic<u32>>;

var<workgroup> shC0: array<vec4u, 64>;
var<workgroup> shC1: array<vec4u, 64>;
var<workgroup> shS0: array<vec4f, 64>;
var<workgroup> shS1: array<vec4f, 64>;

@compute @workgroup_size(8, 8)
fn csScore(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 8u + lid2.x;
  let px = wid.x * 8u + lid2.x;
  let py = wid.y * 8u + lid2.y;
  let W = su.dims.x;
  let H = su.dims.y;
  let inBounds = px < W && py < H;

  var c0 = vec4u(0u);
  var c1 = vec4u(0u);
  var s0 = vec4f(0.0);
  var s1 = vec4f(0.0);

  if (inBounds) {
    let coord = vec2i(i32(px), i32(py));
    let rC = textureLoad(refColTex, coord, 0).rgb;
    let rG = textureLoad(refGeomTex, coord, 0);
    let cC = textureLoad(candColTex, coord, 0).rgb;
    let cG = textureLoad(candGeomTex, coord, 0);

    let rHit = rG.w > 0.05;
    let cHit = cG.w > 0.05;
    c1.z = 1u;

    let dRgb = cC - rC;
    s1.x = (dRgb.x * dRgb.x + dRgb.y * dRgb.y + dRgb.z * dRgb.z) / 3.0;

    if (rHit) { c0.x = 1u; }
    if (rHit || cHit) { c1.w = 1u; }
    if (rHit && !cHit) { c0.z = 1u; }
    if (!rHit && cHit) { c0.w = 1u; }

    if (rHit && cHit) {
      c0.y = 1u;
      let dz = abs(cG.w - rG.w);
      let dz2 = dz * dz;
      s0.y = dz2;

      var cosA = dot(normalize(rG.xyz), normalize(cG.xyz));
      if (su.dims.w != 0u) { cosA = abs(cosA); }
      let angDeg = acos(clamp(cosA, -1.0, 1.0)) * 57.2957795;
      s0.w = angDeg;

      if (su.thr.x > 0.0 && dz > su.thr.x) {
        c1.x = 1u;
      } else {
        c1.y = 1u;
        s0.x = dz2;
        s0.z = angDeg;
        s1.y = dz;
        let bin = min(u32(floor(angDeg * (2047.0 / 90.0))), 2047u);
        atomicAdd(&normHist[bin], 1u);
      }
    }
  }

  shC0[lid] = c0;
  shC1[lid] = c1;
  shS0[lid] = s0;
  shS1[lid] = s1;
  workgroupBarrier();

  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      shC0[lid] += shC0[lid + stride];
      shC1[lid] += shC1[lid + stride];
      shS0[lid] += shS0[lid + stride];
      let a = shS1[lid];
      let b = shS1[lid + stride];
      shS1[lid] = vec4f(a.x + b.x, max(a.y, b.y), 0.0, 0.0);
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let tid = wid.y * su.dims.z + wid.x;
    tileScores[tid] = TileScore(shC0[0], shC1[0], shS0[0], shS1[0]);
  }
}
`;

export const SHADER_BLIT = /* wgsl */`
struct BlitU {
  mode: f32,      // 0=singleA, 1=split A|B, 2=heatmap vs GT
  splitX: f32,
  hmScaleDeg: f32,
  bgJumpThr: f32,
};

@group(0) @binding(0) var<uniform> bu: BlitU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var refGeomTex: texture_2d<f32>;
@group(0) @binding(4) var candGeomTex: texture_2d<f32>;

@vertex
fn vsBlit(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vid], 0.0, 1.0);
}

fn turboColormap(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3f(0.08, 0.06, 0.22);
  let c1 = vec3f(0.10, 0.56, 0.84);
  let c2 = vec3f(0.28, 0.88, 0.42);
  let c3 = vec3f(0.98, 0.82, 0.16);
  let c4 = vec3f(0.92, 0.18, 0.12);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

@fragment
fn fsBlit(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(texA));
  let coord = clamp(vec2i(fragPos.xy), vec2i(0), dims - vec2i(1));
  let m = i32(bu.mode + 0.5);

  if (m == 1) {
    let uvX = fragPos.x / max(f32(dims.x), 1.0);
    if (abs(uvX - bu.splitX) < 0.0018) {
      return vec4f(0.96, 0.82, 0.50, 1.0);
    }
    let c = select(textureLoad(texB, coord, 0).rgb, textureLoad(texA, coord, 0).rgb, (uvX < bu.splitX));
    return vec4f(c, 1.0);
  }

  if (m == 2) {
    let rG = textureLoad(refGeomTex, coord, 0);
    let cG = textureLoad(candGeomTex, coord, 0);
    let rHit = rG.w > 0.05;
    let cHit = cG.w > 0.05;
    if (!rHit && !cHit) {
      return vec4f(0.05, 0.06, 0.09, 1.0);
    }
    if (rHit != cHit || (bu.bgJumpThr > 0.0 && abs(cG.w - rG.w) > bu.bgJumpThr)) {
      return vec4f(1.0, 0.12, 0.72, 1.0);
    }
    let cosA = clamp(abs(dot(normalize(rG.xyz), normalize(cG.xyz))), 0.0, 1.0);
    let deg = acos(cosA) * 57.2957795;
    return vec4f(turboColormap(sqrt(deg / max(bu.hmScaleDeg, 1.0))), 1.0);
  }

  return vec4f(textureLoad(texA, coord, 0).rgb, 1.0);
}
`;
