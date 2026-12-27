// Frontier 2B: Real-Time Tearing Soft-Body & Cloth via Bitmask-Coupled Support-Map + Wave-Packet Physics
// All WGSL compute & render shaders + shared scene constants.
// Hard WebGPU compliance: <= 8 storage buffers/stage, <= 3 storage textures/stage, MRT <= 32 B/sample,
// workgroup shared <= 16,384 B, zero WGSL reserved keywords, parenthesized select(), strict uniformity.

export const BANNER_COUNT = 4;
export const BANNER_W = 32;
export const BANNER_H = 48;
export const BANNER_NODES = BANNER_W * BANNER_H; // 1536

export const CANOPY_W = 32;
export const CANOPY_H = 24;
export const CANOPY_NODES = CANOPY_W * CANOPY_H; // 768

export const JELLY_COUNT = 2;
export const JELLY_N = 8;
export const JELLY_NODES = JELLY_N * JELLY_N * JELLY_N; // 512

export const TOTAL_NODES = BANNER_COUNT * BANNER_NODES + CANOPY_NODES + JELLY_COUNT * JELLY_NODES; // 7936
export const MAX_BLADES = 12;

// 64-bit brick occupancy grid: 32 * 16 * 24 = 12,288 bricks * 8 B = 98,304 B = 96.0 KB exact!
export const BRICK_NX = 32;
export const BRICK_NY = 16;
export const BRICK_NZ = 24;
export const BRICK_COUNT = BRICK_NX * BRICK_NY * BRICK_NZ; // 12288

export const GI_MIN = [-8.5, 0.0, -6.5];
export const GI_MAX = [8.5, 9.0, 6.5];

export const MAX_QUADS = 9216;       // actual 8893 quads
export const MAX_TRIS = 24576;       // dynamic triangle index buffer capacity
export const MAX_SPLIT_VERTS = 65536; // dynamic vertex-duplication pool for tri_xpbd_full

export const METRIC_GRID_W = 64;
export const METRIC_GRID_H = 40;
export const METRIC_SAMPLES = METRIC_GRID_W * METRIC_GRID_H; // 2560

// Shared WGSL header: structs, constants, quaternion & support-map helpers
const WGSL_COMMON = /* wgsl */ `
const BANNER_W: u32 = 32u;
const BANNER_H: u32 = 48u;
const BANNER_NODES: u32 = 1536u;
const CANOPY_OFFSET: u32 = 6144u;
const CANOPY_W: u32 = 32u;
const CANOPY_H: u32 = 24u;
const JELLY0_OFFSET: u32 = 6912u;
const JELLY1_OFFSET: u32 = 7424u;
const JELLY_N: u32 = 8u;
const TOTAL_NODES: u32 = 7936u;
const MAX_BLADES: u32 = 12u;

const BRICK_NX: u32 = 32u;
const BRICK_NY: u32 = 16u;
const BRICK_NZ: u32 = 24u;
const BRICK_COUNT: u32 = 12288u;

const GI_MIN: vec3<f32> = vec3<f32>(-8.5, 0.0, -6.5);
const GI_MAX: vec3<f32> = vec3<f32>(8.5, 9.0, 6.5);
const GI_EXT: vec3<f32> = vec3<f32>(17.0, 9.0, 13.0);

struct SimParams {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  sunViewProj: mat4x4<f32>,
  camPosTime: vec4<f32>,   // xyz = camPos, w = time
  sunDirDt: vec4<f32>,     // xyz = sunDir (toward sun), w = dt
  resSplitMode: vec4<f32>, // x = width, y = height, z = splitX, w = viewMode
  tearCfg: vec4<f32>,      // x = tearStretch, y = bladeCutScale, z = windAmp, w = iterIdx
  extraCfg: vec4<f32>,     // x = giEnabled, y = shadowEnabled, z = subSteps, w = simRunning
};

// 32 B live node state: pos + invMass, prevPos + neighborMask
struct NodeLive {
  posInvM: vec4<f32>,
  prevMask: vec4<f32>, // xyz = prevPos, w = bitcast<f32>(neighborMask)
};

// 32 B static node metadata
struct NodeMeta {
  restStep: vec4<f32>,  // xyz = restPos, w = baseGridStep
  gridInfo: vec4<u32>,  // x = gx, y = gy, z = gz, w = bodyId | (kind << 8u) | (initMask << 12u) -> initMask stored separately below
};

// 32 B auxiliary node state
struct NodeAux {
  velStrain: vec4<f32>, // xyz = smoothed velocity, w = peak bond strain
  nrmInit: vec4<f32>,   // xyz = smooth normal, w = bitcast<f32>(initMask)
};

// 96 B coupled wave-packet / support-capsule element (zero index buffer!)
struct NodePacket {
  p0: vec4<f32>, // xyz = center, w = bitcast<f32>(bodyId | (kind<<4) | (tearFlags<<8) | (visFlag<<16))
  p1: vec4<f32>, // xyz = uPos (or jelly xAxis), w = uMax (or jelly xPosExt)
  p2: vec4<f32>, // xyz = uNeg (or jelly yAxis), w = uMin (or jelly xNegExt)
  p3: vec4<f32>, // xyz = vPos (or jelly zAxis), w = vMax (or jelly yPosExt)
  p4: vec4<f32>, // xyz = vNeg (or jelly zPos/yNeg), w = vMin (or jelly zNegExt)
  p5: vec4<f32>, // xyz = normal, w = strain (or packed jelly mask + strain)
};

// 80 B tumbling sharp support-map projectile / blade
struct Blade {
  posRad: vec4<f32>,   // xyz = center, w = boundRadius
  velState: vec4<f32>, // xyz = vel, w = bitcast<f32>(liveFlag | (kind << 4u))
  quat: vec4<f32>,     // orientation quaternion
  angVel: vec4<f32>,   // xyz = angular velocity, w = cutRadius
  extents: vec4<f32>,  // xyz = local half extents, w = sharpness
};

// 32 B dynamic triangle vertex (shared by tri_xpbd_direct & tri_xpbd_full)
struct TriVert {
  posStrain: vec4<f32>, // xyz = pos, w = strain
  nrmMeta: vec4<f32>,   // xyz = normal, w = bitcast<f32>(bodyId | (kind<<4) | (uvPacked<<8))
};

// 16 B quad metadata for dynamic triangle builders
struct QuadMeta {
  n0: u32,
  n1: u32,
  n2: u32,
  n3: u32,
  info: vec4<u32>, // x = bodyId, y = kind, z = axisOrUv, w = bitFlags
};

struct SimStats {
  tornBonds: atomic<u32>,
  splitVerts: atomic<u32>,
  activeTris: atomic<u32>,
  tearEventsFrame: atomic<u32>,
};

fn qConj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn qRot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn qMul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

// Analytical Support-Map / SDF for our 3 sharp blade geometries (in local blade space)
// kind 0: Faceted Throwing Knife / Cleaver Blade (sharp diamond-bevel hull)
// kind 1: Faceted Quartz Crystal Shard (elongated octahedron/bipyramid)
// kind 2: Spinning 4-Point Glaive Star (crossed double-edge blades)
fn bladeLocalSdf(p: vec3<f32>, ext: vec3<f32>, kind: u32) -> f32 {
  let q = abs(p);
  if (kind == 0u) {
    // Sharp faceted knife blade: diamond cross-section in YZ, tapered tip along +X
    let taper = clamp(1.0 - max(p.x, 0.0) / max(ext.x, 0.01) * 0.65, 0.15, 1.0);
    let e = vec3<f32>(ext.x, ext.y * taper, ext.z * taper);
    let dBox = max(q.x - e.x, max(q.y / max(e.y, 0.01) + q.z / max(e.z, 0.01) - 1.0, 0.0) * min(e.y, e.z));
    // Exact polyhedral diamond-slab distance approximation
    let n1 = normalize(vec3<f32>(0.0, e.z, e.y));
    let dBevel = dot(vec3<f32>(0.0, q.y, q.z), n1) - (e.y * e.z) / max(length(vec2<f32>(e.y, e.z)), 0.001);
    let dTip = dot(vec3<f32>(q.x, q.y * 0.45, 0.0), normalize(vec3<f32>(0.42, 0.91, 0.0))) - ext.x * 0.46;
    return max(max(q.x - ext.x, dBevel), max(dTip, dBox * 0.25));
  } else if (kind == 1u) {
    // Faceted octahedral crystal shard
    let s = q / max(ext, vec3<f32>(0.01));
    let m = s.x + s.y + s.z - 1.0;
    let k = min(ext.x, min(ext.y, ext.z));
    return m * k * 0.57735;
  } else {
    // Spinning 4-point glaive star (union of two crossed sharp blades)
    let nA = normalize(vec3<f32>(0.0, ext.z, ext.y));
    let d1 = max(q.x - ext.x, dot(vec3<f32>(0.0, q.y, q.z), nA) - (ext.y * ext.z) / max(length(vec2<f32>(ext.y, ext.z)), 0.001));
    let d2 = max(q.z - ext.x, dot(vec3<f32>(q.x, q.y, 0.0), normalize(vec3<f32>(ext.y, ext.z, 0.0))) - (ext.y * ext.z) / max(length(vec2<f32>(ext.y, ext.z)), 0.001));
    return min(d1, d2);
  }
}

// Symmetric segment-vs-blade cut test: canonicalizes (a, b) so both endpoints execute bit-identical math!
fn bladeCutsSegment(a: vec3<f32>, b: vec3<f32>, bl: Blade, cutScale: f32) -> bool {
  let stateBits = bitcast<u32>(bl.velState.w);
  if ((stateBits & 1u) == 0u) { return false; }
  let swapAB = (a.x > b.x) || (a.x == b.x && ((a.y > b.y) || (a.y == b.y && a.z > b.z)));
  let pA = select(a, b, swapAB);
  let pB = select(b, a, swapAB);
  let mid = 0.5 * (pA + pB);
  let halfLen = 0.5 * length(pB - pA);
  let bound = bl.posRad.w * cutScale + halfLen + 0.04;
  if (length(mid - bl.posRad.xyz) > bound) { return false; }

  let iq = qConj(bl.quat);
  let la = qRot(iq, pA - bl.posRad.xyz);
  let lb = qRot(iq, pB - bl.posRad.xyz);
  let kind = (stateBits >> 4u) & 3u;
  let ext = bl.extents.xyz * cutScale;
  let pad = bl.angVel.w * cutScale;

  // Symmetric thin-blade segment cut test: checks whether segment (la, lb) intersects the sharp blade hull
  let thinExt = vec3<f32>(ext.x, ext.y * 0.72, max(ext.z * 0.55, 0.018));
  let p0 = 0.5 * (la + lb);
  let p1 = mix(la, lb, 0.25);
  let p2 = mix(la, lb, 0.75);
  let d0 = bladeLocalSdf(p0, thinExt, kind);
  let d1 = bladeLocalSdf(p1, thinExt, kind);
  let d2 = bladeLocalSdf(p2, thinExt, kind);
  return min(d0, min(d1, d2)) < pad;
}

fn clothOppBit(bitIdx: u32) -> u32 {
  switch (bitIdx) {
    case 0u: { return 1u; }
    case 1u: { return 0u; }
    case 2u: { return 3u; }
    case 3u: { return 2u; }
    case 4u: { return 7u; }
    case 5u: { return 6u; }
    case 6u: { return 5u; }
    case 7u: { return 4u; }
    case 8u: { return 9u; }
    case 9u: { return 8u; }
    case 10u: { return 11u; }
    default: { return 10u; }
  }
}

// Pack/unpack RGB9E5 shared-exponent HDR radiance (exact IEEE-like 32-bit format)
fn packRGB9E5(rgbIn: vec3<f32>) -> u32 {
  let c = clamp(rgbIn, vec3<f32>(0.0), vec3<f32>(65000.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC < 1e-6) { return 0u; }
  let expRaw = floor(log2(maxC)) + 16.0;
  let expClamped = clamp(i32(expRaw), 0, 31);
  let denom = exp2(f32(expClamped - 15 - 9));
  let r = u32(clamp(floor(c.r / denom + 0.5), 0.0, 511.0));
  let g = u32(clamp(floor(c.g / denom + 0.5), 0.0, 511.0));
  let b = u32(clamp(floor(c.b / denom + 0.5), 0.0, 511.0));
  return r | (g << 9u) | (b << 18u) | (u32(expClamped) << 27u);
}

fn unpackRGB9E5(p: u32) -> vec3<f32> {
  if (p == 0u) { return vec3<f32>(0.0); }
  let r = f32(p & 511u);
  let g = f32((p >> 9u) & 511u);
  let b = f32((p >> 18u) & 511u);
  let e = i32((p >> 27u) & 31u);
  let scale = exp2(f32(e - 15 - 9));
  return vec3<f32>(r, g, b) * scale;
}

fn worldToVoxel(p: vec3<f32>) -> vec3<i32> {
  let uvw = (p - GI_MIN) / GI_EXT;
  let dims = vec3<f32>(f32(BRICK_NX * 4u), f32(BRICK_NY * 4u), f32(BRICK_NZ * 4u));
  return vec3<i32>(floor(uvw * dims));
}

fn inVoxelBounds(v: vec3<i32>) -> bool {
  return v.x >= 0 && v.y >= 0 && v.z >= 0 &&
         v.x < i32(BRICK_NX * 4u) && v.y < i32(BRICK_NY * 4u) && v.z < i32(BRICK_NZ * 4u);
}

fn brickIdxFromCoord(bc: vec3<u32>) -> u32 {
  return (bc.z * BRICK_NY + bc.y) * BRICK_NX + bc.x;
}

// Shared rich woven silk / linen / translucent jelly surface color function (identical across all renderers!)
fn evalDeformableAlbedo(bodyId: u32, kind: u32, uv: vec2<f32>, strain: f32) -> vec3<f32> {
  if (kind == 0u) {
    // 4 richly colored hanging silk banners with woven gold border & subtle geometric motif
    var baseCol = vec3<f32>(0.78, 0.14, 0.12); // Crimson
    if (bodyId == 1u) { baseCol = vec3<f32>(0.13, 0.34, 0.78); }      // Royal Cobalt
    else if (bodyId == 2u) { baseCol = vec3<f32>(0.86, 0.56, 0.10); } // Imperial Saffron
    else if (bodyId == 3u) { baseCol = vec3<f32>(0.10, 0.58, 0.38); } // Emerald Jade

    let edgeX = min(uv.x, 1.0 - uv.x);
    let edgeY = min(uv.y, 1.0 - uv.y);
    let border = (edgeX > 0.045 && edgeX < 0.095) || (edgeY > 0.03 && edgeY < 0.065);
    let weave = 0.94 + 0.06 * sin(uv.x * 160.0) * sin(uv.y * 240.0);
    // Subtle center medallion diamond motif
    let dc = abs(uv - vec2<f32>(0.5, 0.45)) * vec2<f32>(1.0, 1.4);
    let diam = dc.x + dc.y;
    let ring = (diam > 0.22 && diam < 0.255);
    let gold = vec3<f32>(0.90, 0.74, 0.32);
    var col = baseCol * weave;
    if (border || ring) {
      col = mix(col, gold, 0.78);
    }
    // Slight lightening along strained fiber threads
    col = mix(col, vec3<f32>(0.96, 0.92, 0.86), clamp(strain * 0.22, 0.0, 0.20));
    return col;
  } else if (kind == 1u) {
    // Overhead taut cream linen canopy with subtle stitched ribs
    let rib = abs(fract(uv.x * 6.0) - 0.5) < 0.03 || abs(fract(uv.y * 4.0) - 0.5) < 0.03;
    let weave = 0.95 + 0.05 * sin(uv.x * 130.0) * sin(uv.y * 100.0);
    var col = vec3<f32>(0.88, 0.83, 0.73) * weave;
    if (rib) { col *= 0.84; }
    return col;
  } else {
    // 2 luminous volumetric jelly / foam soft-body blocks
    var col = vec3<f32>(0.88, 0.24, 0.36); // Ruby-coral gel
    if (bodyId == 6u) { col = vec3<f32>(0.14, 0.76, 0.68); } // Mint-cyan gel
    let cellShade = 0.92 + 0.08 * sin(uv.x * 22.0) * cos(uv.y * 22.0);
    return col * cellShade;
  }
}

fn bodyBaseOffset(bodyId: u32) -> u32 {
  if (bodyId < 4u) { return bodyId * BANNER_NODES; }
  if (bodyId == 4u) { return CANOPY_OFFSET; }
  if (bodyId == 5u) { return JELLY0_OFFSET; }
  return JELLY1_OFFSET;
}

fn clothNodeIdx(bodyId: u32, gx: i32, gy: i32) -> u32 {
  let base = bodyBaseOffset(bodyId);
  let w = select(CANOPY_W, BANNER_W, (bodyId < 4u));
  return base + u32(gy) * w + u32(gx);
}

fn jellyNodeIdx(bodyId: u32, gx: i32, gy: i32, gz: i32) -> u32 {
  let base = bodyBaseOffset(bodyId);
  return base + (u32(gz) * JELLY_N + u32(gy)) * JELLY_N + u32(gx);
}

fn clothDirOffset(bitIdx: u32) -> vec2<i32> {
  switch (bitIdx) {
    case 0u: { return vec2<i32>(1, 0); }
    case 1u: { return vec2<i32>(-1, 0); }
    case 2u: { return vec2<i32>(0, 1); }
    case 3u: { return vec2<i32>(0, -1); }
    case 4u: { return vec2<i32>(1, 1); }
    case 5u: { return vec2<i32>(-1, 1); }
    case 6u: { return vec2<i32>(1, -1); }
    case 7u: { return vec2<i32>(-1, -1); }
    case 8u: { return vec2<i32>(2, 0); }
    case 9u: { return vec2<i32>(-2, 0); }
    case 10u: { return vec2<i32>(0, 2); }
    default: { return vec2<i32>(0, -2); }
  }
}

fn jellyDirOffset(bitIdx: u32) -> vec3<i32> {
  switch (bitIdx) {
    case 0u: { return vec3<i32>(1, 0, 0); }
    case 1u: { return vec3<i32>(-1, 0, 0); }
    case 2u: { return vec3<i32>(0, 1, 0); }
    case 3u: { return vec3<i32>(0, -1, 0); }
    case 4u: { return vec3<i32>(0, 0, 1); }
    case 5u: { return vec3<i32>(0, 0, -1); }
    case 6u: { return vec3<i32>(1, 1, 0); }
    case 7u: { return vec3<i32>(-1, -1, 0); }
    case 8u: { return vec3<i32>(1, -1, 0); }
    case 9u: { return vec3<i32>(-1, 1, 0); }
    case 10u: { return vec3<i32>(1, 0, 1); }
    case 11u: { return vec3<i32>(-1, 0, -1); }
    case 12u: { return vec3<i32>(1, 0, -1); }
    case 13u: { return vec3<i32>(-1, 0, 1); }
    case 14u: { return vec3<i32>(0, 1, 1); }
    case 15u: { return vec3<i32>(0, -1, -1); }
    case 16u: { return vec3<i32>(0, 1, -1); }
    default: { return vec3<i32>(0, -1, 1); }
  }
}
`;

// ============================================================================
// 1. SHADER_XPBD_PREDICT: Integrate blades + XPBD predict step (5 storage bufs)
// ============================================================================
export const SHADER_XPBD_PREDICT = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read_write> nodes: array<NodeLive>;
@group(0) @binding(2) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(3) var<storage, read_write> aux: array<NodeAux>;
@group(0) @binding(4) var<storage, read_write> blades: array<Blade>;
@group(0) @binding(5) var<storage, read_write> stats: SimStats;

@compute @workgroup_size(64)
fn csStepBlades(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bi = gid.x;
  if (bi == 0u) {
    atomicStore(&stats.tearEventsFrame, 0u);
  }
  if (bi >= MAX_BLADES) { return; }
  if (sim.extraCfg.w < 0.5) { return; }

  var bl = blades[bi];
  let stateBits = bitcast<u32>(bl.velState.w);
  if ((stateBits & 1u) == 0u) { return; }

  let dt = clamp(sim.sunDirDt.w, 0.002, 0.022);
  var pos = bl.posRad.xyz;
  var vel = bl.velState.xyz;

  // Mild gravity on blades so trajectories arc naturally across the chamber
  vel.y -= 2.2 * dt;
  pos += vel * dt;

  // Spin quaternion by angular velocity
  let wVec = bl.angVel.xyz * dt * 0.5;
  let dq = vec4<f32>(wVec, 0.0);
  var q = bl.quat + qMul(dq, bl.quat);
  let ql = length(q);
  q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), q / ql, (ql > 1e-6));

  // Deactivate once blade passes well beyond chamber walls/floor
  var newState = stateBits;
  if (pos.y < 0.14) {
    pos.y = 0.14;
    vel.y = abs(vel.y) * 0.25;
    vel.x *= 0.72;
    vel.z *= 0.72;
    bl.angVel = vec4<f32>(bl.angVel.xyz * 0.7, bl.angVel.w);
    if (length(vel) < 0.45) { newState = newState & (~1u); }
  }
  if (abs(pos.x) > 8.6 || pos.z < -6.2 || pos.z > 7.4 || pos.y > 9.4) {
    newState = newState & (~1u);
  }

  bl.posRad = vec4<f32>(pos, bl.posRad.w);
  bl.velState = vec4<f32>(vel, bitcast<f32>(newState));
  bl.quat = q;
  blades[bi] = bl;
}

@compute @workgroup_size(64)
fn csPredictNodes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_NODES) { return; }
  if (sim.extraCfg.w < 0.5) { return; }

  var nd = nodes[i];
  let m = nodeInfo[i];
  var ax = aux[i];
  let invM = nd.posInvM.w;
  let dt = clamp(sim.sunDirDt.w, 0.002, 0.022);
  let bodyId = m.gridInfo.w & 15u;
  let kind = (m.gridInfo.w >> 4u) & 3u;

  if (invM <= 0.0) {
    nd.prevMask = vec4<f32>(nd.posInvM.xyz, nd.prevMask.w);
    nodes[i] = nd;
    return;
  }

  var pos = nd.posInvM.xyz;
  var vel = ax.velStrain.xyz;

  // Gravity + gentle sunlit breeze sweeping from the left windows (+X, -Z)
  let t = sim.camPosTime.w;
  let windAmp = sim.tearCfg.z;
  let grav = select(vec3<f32>(0.0, -7.8, 0.0), vec3<f32>(0.0, -8.5, 0.0), (kind == 2u));
  var extForce = grav;

  if (kind == 0u) {
    // Silk banners billow gently in sunlit draft from left windows
    let phase = pos.x * 0.75 + pos.y * 0.95 - t * 2.15;
    let gust = (0.55 + 0.45 * sin(t * 0.9 + f32(bodyId) * 1.4)) * windAmp;
    extForce += vec3<f32>(1.15 * gust, 0.15 * sin(phase), (0.85 * sin(phase) - 0.55 * cos(phase * 0.65)) * gust);
  } else if (kind == 1u) {
    // Canopy gentle breathing undulation
    let phase = pos.x * 0.55 + pos.z * 0.65 - t * 1.6;
    extForce += vec3<f32>(0.0, 4.2 + 0.85 * sin(phase) * windAmp, 0.0);
  }

  // Slight impulse when a tumbling blade passes right next to a node (physical slash kick!)
  for (var b: u32 = 0u; b < MAX_BLADES; b = b + 1u) {
    let bl = blades[b];
    let st = bitcast<u32>(bl.velState.w);
    if ((st & 1u) == 0u) { continue; }
    let dVec = pos - bl.posRad.xyz;
    let dist = length(dVec);
    let rInf = bl.posRad.w + 0.28;
    if (dist < rInf) {
      let falloff = 1.0 - dist / rInf;
      let sideDir = normalize(dVec + vec3<f32>(0.001, 0.002, 0.001));
      let bladeSpd = length(bl.velState.xyz);
      vel += (bl.velState.xyz * 0.14 + sideDir * (1.25 + bladeSpd * 0.16)) * falloff * dt * 16.0;
    }
  }

  let damp = select(0.986, 0.978, (kind == 2u));
  vel = vel * damp + extForce * dt;
  // Clamp velocity for unconditional stability during violent tear cascades
  let maxSpd = 12.0;
  let spd = length(vel);
  if (spd > maxSpd) { vel = vel * (maxSpd / spd); }

  let prevP = pos;
  pos += vel * dt;

  // Floor, walls & pedestal collision bounds
  let minY = select(0.03, 0.09, (kind == 2u));
  if (pos.y < minY) {
    pos.y = minY;
    vel.y = max(vel.y, 0.0);
    vel.x *= 0.85;
    vel.z *= 0.85;
  }
  // Two stone pedestals at (-2.3, 0..1.25, 1.6) and (+2.3, 0..1.25, 1.6), half-size (1.02, 1.25, 1.02)
  for (var pid: u32 = 0u; pid < 2u; pid = pid + 1u) {
    let pcx = select(2.3, -2.3, (pid == 0u));
    let pcz = 1.6;
    let dx = pos.x - pcx;
    let dz = pos.z - pcz;
    let pad = select(0.03, 0.085, (kind == 2u));
    let hx = 1.02 + pad;
    let hz = 1.02 + pad;
    let topY = 1.25 + pad;
    if (abs(dx) < hx && abs(dz) < hz && pos.y < topY) {
      let penTop = topY - pos.y;
      let penX = hx - abs(dx);
      let penZ = hz - abs(dz);
      if (penTop <= penX && penTop <= penZ && prevP.y >= 1.15) {
        pos.y = topY;
        vel.y = max(vel.y, 0.0);
        vel.x *= 0.84;
        vel.z *= 0.84;
      } else if (penX < penZ) {
        pos.x = pcx + select(-hx, hx, (dx >= 0.0));
      } else {
        pos.z = pcz + select(-hz, hz, (dz >= 0.0));
      }
    }
  }

  pos.x = clamp(pos.x, -8.1, 8.1);
  pos.y = clamp(pos.y, minY, 8.85);
  pos.z = clamp(pos.z, -5.6, 6.2);

  nd.posInvM = vec4<f32>(pos, invM);
  nd.prevMask = vec4<f32>(prevP, nd.prevMask.w);
  nodes[i] = nd;
  ax.velStrain = vec4<f32>(vel, ax.velStrain.w * 0.85);
  aux[i] = ax;
}
`;

// ============================================================================
// 2. SHADER_XPBD_CONSTRAINTS: Gather XPBD + 1-Bit Symmetric GPU Tearing (6 bufs)
// ============================================================================
export const SHADER_XPBD_CONSTRAINTS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> nodesIn: array<NodeLive>;
@group(0) @binding(2) var<storage, read_write> nodesOut: array<NodeLive>;
@group(0) @binding(3) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(4) var<storage, read_write> aux: array<NodeAux>;
@group(0) @binding(5) var<storage, read> blades: array<Blade>;
@group(0) @binding(6) var<storage, read_write> stats: SimStats;

@compute @workgroup_size(64)
fn csXpbdBitTear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_NODES) { return; }

  let nd = nodesIn[i];
  if (sim.extraCfg.w < 0.5) {
    nodesOut[i] = nd;
    return;
  }

  let m = nodeInfo[i];
  let bodyId = m.gridInfo.w & 15u;
  let kind = (m.gridInfo.w >> 4u) & 3u;
  let gx = i32(m.gridInfo.x);
  let gy = i32(m.gridInfo.y);
  let gz = i32(m.gridInfo.z);
  let invM = nd.posInvM.w;
  var pos = nd.posInvM.xyz;
  var mask = bitcast<u32>(nd.prevMask.w);
  let iterIdx = u32(sim.tearCfg.w + 0.5);
  let doTearTest = (iterIdx == 0u || iterIdx == 3u);
  let cutScale = sim.tearCfg.y;
  let tearStretch = sim.tearCfg.x;

  var corrSum = vec3<f32>(0.0);
  var wSum = 0.0;
  var peakStrain = 0.0;

  if (kind <= 1u) {
    // 2D cloth banner / canopy: 12 bits (4 axial, 4 diagonal shear, 4 2-hop bend)
    let stepX = m.restStep.w;
    let stepY = select(0.165, 0.1106, (kind == 0u));
    let diagLen = length(vec2<f32>(stepX, stepY));

    for (var b: u32 = 0u; b < 12u; b = b + 1u) {
      let bitVal = 1u << b;
      if ((mask & bitVal) == 0u) { continue; }
      let off = clothDirOffset(b);
      let j = clothNodeIdx(bodyId, gx + off.x, gy + off.y);
      let nb = nodesIn[j];
      let nbMask = bitcast<u32>(nb.prevMask.w);
      let oppBit = 1u << clothOppBit(b);
      if ((nbMask & oppBit) == 0u) {
        // Mirror opposite endpoint's already-severed bit without double-counting
        mask = mask & (~bitVal);
        continue;
      }
      let pJ = nb.posInvM.xyz;
      let invMJ = nb.posInvM.w;

      var restL = stepX;
      if (b == 2u || b == 3u) { restL = stepY; }
      else if (b >= 4u && b <= 7u) { restL = diagLen; }
      else if (b == 8u || b == 9u) { restL = 2.0 * stepX; }
      else if (b >= 10u) { restL = 2.0 * stepY; }

      let delta = pJ - pos;
      let dist = length(delta);
      let strain = max(0.0, dist / max(restL, 1e-4) - 1.0);
      if (b < 8u) { peakStrain = max(peakStrain, strain); }

      // Exact symmetric 1-bit GPU tearing check!
      var severed = false;
      if (doTearTest) {
        // Bending springs auto-sever symmetrically if EITHER half's intermediate axial bond is severed
        if (b >= 8u) {
          let axIdx = b - 8u;
          let axBit = 1u << axIdx;
          let oppAxBit = 1u << clothOppBit(axIdx);
          if (((mask & axBit) == 0u) || ((nbMask & oppAxBit) == 0u)) { severed = true; }
        }
        // Stretch tearing (axial & shear bonds)
        if (!severed && b < 8u && dist > restL * tearStretch) {
          severed = true;
        }
        // Exact analytical Support-Map blade cut test (canonicalized across (pos, pJ)!)
        if (!severed) {
          for (var bi: u32 = 0u; bi < MAX_BLADES; bi = bi + 1u) {
            if (bladeCutsSegment(pos, pJ, blades[bi], cutScale)) {
              severed = true;
              break;
            }
          }
        }
        if (severed) {
          mask = mask & (~bitVal);
          if (b < 8u && i < j) {
            atomicAdd(&stats.tornBonds, 1u);
            atomicAdd(&stats.tearEventsFrame, 1u);
          }
          continue;
        }
      }

      if (invM > 0.0 && dist > 1e-5) {
        let stiff = select(select(0.82, 0.55, (b >= 4u)), 0.25, (b >= 8u));
        let wTotal = invM + invMJ;
        let wShare = invM / max(wTotal, 1e-5);
        let c = (dist - restL) / dist;
        corrSum += delta * (c * wShare * stiff);
        wSum += stiff;
      }
    }
  } else {
    // 3D volumetric jelly block: 18 bits (6 axial + 12 face-diagonal shear)
    let step3 = m.restStep.w;
    let diag3 = step3 * 1.41421356;

    for (var b: u32 = 0u; b < 18u; b = b + 1u) {
      let bitVal = 1u << b;
      if ((mask & bitVal) == 0u) { continue; }
      let off = jellyDirOffset(b);
      let j = jellyNodeIdx(bodyId, gx + off.x, gy + off.y, gz + off.z);
      let nb = nodesIn[j];
      let nbMask = bitcast<u32>(nb.prevMask.w);
      let oppBit = 1u << (b ^ 1u);
      if ((nbMask & oppBit) == 0u) {
        mask = mask & (~bitVal);
        continue;
      }
      let pJ = nb.posInvM.xyz;
      let invMJ = nb.posInvM.w;
      let restL = select(diag3, step3, (b < 6u));

      let delta = pJ - pos;
      let dist = length(delta);
      let strain = max(0.0, dist / max(restL, 1e-4) - 1.0);
      peakStrain = max(peakStrain, strain);

      if (doTearTest) {
        var severed = (dist > restL * (tearStretch * 1.08));
        if (!severed) {
          for (var bi: u32 = 0u; bi < MAX_BLADES; bi = bi + 1u) {
            if (bladeCutsSegment(pos, pJ, blades[bi], cutScale)) {
              severed = true;
              break;
            }
          }
        }
        if (severed) {
          mask = mask & (~bitVal);
          if (i < j) {
            atomicAdd(&stats.tornBonds, 1u);
            atomicAdd(&stats.tearEventsFrame, 1u);
          }
          continue;
        }
      }

      if (invM > 0.0 && dist > 1e-5) {
        let stiff = select(0.58, 0.92, (b < 6u));
        let wTotal = invM + invMJ;
        let wShare = invM / max(wTotal, 1e-5);
        let c = (dist - restL) / dist;
        corrSum += delta * (c * wShare * stiff);
        wSum += stiff;
      }
    }
  }

  if (invM > 0.0 && wSum > 0.0) {
    // Relaxed Jacobi XPBD update (unconditionally stable, zero atomics!)
    let relax = select(0.68, 0.78, (kind == 2u));
    let stepCorr = corrSum * (relax / max(wSum * 0.35, 1.0));
    let maxStep = 0.09;
    let cLen = length(stepCorr);
    pos += select(stepCorr, stepCorr * (maxStep / cLen), (cLen > maxStep));

    // Re-enforce pedestal top & floor so XPBD doesn't push jelly into stone
    let minY = select(0.03, 0.09, (kind == 2u));
    if (pos.y < minY) { pos.y = minY; }
    for (var pid: u32 = 0u; pid < 2u; pid = pid + 1u) {
      let pcx = select(2.3, -2.3, (pid == 0u));
      let pad = select(0.03, 0.085, (kind == 2u));
      if (abs(pos.x - pcx) < 1.02 + pad && abs(pos.z - 1.6) < 1.02 + pad && pos.y < 1.25 + pad && nd.prevMask.y >= 1.15) {
        pos.y = 1.25 + pad;
      }
    }
  }

  nodesOut[i] = NodeLive(
    vec4<f32>(pos, invM),
    vec4<f32>(nd.prevMask.xyz, bitcast<f32>(mask))
  );

  // On final iteration, update velocity from XPBD position delta & store peak strain
  let lastIter = u32(max(sim.extraCfg.z - 1.0, 0.0) + 0.5);
  if (iterIdx >= lastIter) {
    let dt = clamp(sim.sunDirDt.w, 0.002, 0.022);
    var ax = aux[i];
    if (invM > 0.0) {
      let newVel = (pos - nd.prevMask.xyz) / dt;
      ax.velStrain = vec4<f32>(mix(ax.velStrain.xyz, newVel, 0.65), max(ax.velStrain.w, peakStrain));
    } else {
      ax.velStrain = vec4<f32>(0.0, 0.0, 0.0, max(ax.velStrain.w, peakStrain));
    }
    aux[i] = ax;
  }
}
`;

// ============================================================================
// 3. SHADER_BUILD_PACKETS: Bitmask-coupled Wave-Packet / Support-Capsule Update (4 bufs)
// ============================================================================
export const SHADER_BUILD_PACKETS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> nodes: array<NodeLive>;
@group(0) @binding(2) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(3) var<storage, read_write> aux: array<NodeAux>;
@group(0) @binding(4) var<storage, read_write> packets: array<NodePacket>;

@compute @workgroup_size(64)
fn csBuildPackets(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_NODES) { return; }

  let nd = nodes[i];
  let m = nodeInfo[i];
  var ax = aux[i];
  let pos = nd.posInvM.xyz;
  let mask = bitcast<u32>(nd.prevMask.w);
  let initMask = bitcast<u32>(ax.nrmInit.w);
  let bodyId = m.gridInfo.w & 15u;
  let kind = (m.gridInfo.w >> 4u) & 3u;
  let gx = i32(m.gridInfo.x);
  let gy = i32(m.gridInfo.y);
  let gz = i32(m.gridInfo.z);
  let strain = ax.velStrain.w;

  if (kind <= 1u) {
    let hasPX = (mask & 1u) != 0u;
    let hasNX = (mask & 2u) != 0u;
    let hasPY = (mask & 4u) != 0u;
    let hasNY = (mask & 8u) != 0u;

    let initAx = initMask & 15u;
    let curAx = mask & 15u;
    let tornAx = initAx & (~curAx); // bits that were originally intact and are now torn!

    let stepX = m.restStep.w;
    let stepY = select(0.165, 0.1106, (kind == 0u));

    var uPos = vec3<f32>(stepX, 0.0, 0.0);
    var uNeg = vec3<f32>(stepX, 0.0, 0.0);
    var vPos = select(vec3<f32>(0.0, 0.0, stepY), vec3<f32>(0.0, -stepY, 0.0), (kind == 0u));
    var vNeg = vPos;

    if (hasPX) { uPos = nodes[clothNodeIdx(bodyId, gx + 1, gy)].posInvM.xyz - pos; }
    if (hasNX) { uNeg = pos - nodes[clothNodeIdx(bodyId, gx - 1, gy)].posInvM.xyz; }
    if (hasPY) { vPos = nodes[clothNodeIdx(bodyId, gx, gy + 1)].posInvM.xyz - pos; }
    if (hasNY) { vNeg = pos - nodes[clothNodeIdx(bodyId, gx, gy - 1)].posInvM.xyz; }

    // Mirror intact opposite tangent when one side is torn so local frame stays razor-clean
    if (!hasPX && hasNX) { uPos = uNeg; }
    if (!hasNX && hasPX) { uNeg = uPos; }
    if (!hasPY && hasNY) { vPos = vNeg; }
    if (!hasNY && hasPY) { vNeg = vPos; }

    // Intact-neighbor-only surface normal (0 seam bleeding across torn gaps!)
    let tU = select(uPos + uNeg, select(uNeg, uPos, hasPX), (hasPX != hasNX));
    let tV = select(vPos + vNeg, select(vNeg, vPos, hasPY), (hasPY != hasNY));
    var nrm = cross(tU, tV);
    let nLen = length(nrm);
    if (nLen > 1e-6) {
      nrm = nrm / nLen;
    } else {
      nrm = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (kind == 0u));
    }
    if (kind == 0u && nrm.z < 0.0) { nrm = -nrm; }
    if (kind == 1u && nrm.y < 0.0) { nrm = -nrm; }

    // Bitmask-tightened tangent clip planes:
    // Intact neighbor -> +0.545 / -0.545 (watertight even on extreme sharp folds, G1-smooth normal!)
    // Torn neighbor   -> tightened cleanly to +0.09 / -0.09 (razor-crisp torn silk lip!)
    // Natural outer border (was never connected) -> +0.004 / -0.004 (flush with exact physics boundary!)
    let uMax = select(select(0.004, 0.09, ((tornAx & 1u) != 0u)), 0.545, hasPX);
    let uMin = select(select(-0.004, -0.09, ((tornAx & 2u) != 0u)), -0.545, hasNX);
    let vMax = select(select(0.004, 0.09, ((tornAx & 4u) != 0u)), 0.545, hasPY);
    let vMin = select(select(-0.004, -0.09, ((tornAx & 8u) != 0u)), -0.545, hasNY);

    // Pack UV grid coords + torn edge flags; hide detached 0-neighbor dust specks!
    let tornFlag = select(0u, 1u, (tornAx != 0u));
    let visFlag = select(0u, 1u, (curAx != 0u));
    let packedMeta = bodyId | (kind << 4u) | (tornAx << 8u) | (tornFlag << 12u) | (visFlag << 16u) | ((m.gridInfo.x & 63u) << 18u) | ((m.gridInfo.y & 63u) << 24u);

    packets[i] = NodePacket(
      vec4<f32>(pos, bitcast<f32>(packedMeta)),
      vec4<f32>(uPos, uMax),
      vec4<f32>(uNeg, uMin),
      vec4<f32>(vPos, vMax),
      vec4<f32>(vNeg, vMin),
      vec4<f32>(nrm, strain)
    );
    ax.nrmInit = vec4<f32>(nrm, ax.nrmInit.w);
    aux[i] = ax;
  } else {
    // Volumetric 3D jelly node: tight flush support-box driven by 6-bit axial neighbor mask!
    let axMask = mask & 63u;
    let initAx = initMask & 63u;
    let tornAx = initAx & (~axMask);
    // Visible if on exterior of block OR any interior axial bond was torn!
    let isExposed = (axMask != 63u);

    let step3 = m.restStep.w;
    var xAxis = vec3<f32>(step3, 0.0, 0.0);
    var yAxis = vec3<f32>(0.0, step3, 0.0);
    var zAxis = vec3<f32>(0.0, 0.0, step3);

    var xSum = vec3<f32>(0.0); var xc = 0.0;
    if ((axMask & 1u) != 0u) { xSum += nodes[jellyNodeIdx(bodyId, gx + 1, gy, gz)].posInvM.xyz - pos; xc += 1.0; }
    if ((axMask & 2u) != 0u) { xSum += pos - nodes[jellyNodeIdx(bodyId, gx - 1, gy, gz)].posInvM.xyz; xc += 1.0; }
    if (xc > 0.0) { xAxis = xSum / xc; }

    var ySum = vec3<f32>(0.0); var yc = 0.0;
    if ((axMask & 4u) != 0u) { ySum += nodes[jellyNodeIdx(bodyId, gx, gy + 1, gz)].posInvM.xyz - pos; yc += 1.0; }
    if ((axMask & 8u) != 0u) { ySum += pos - nodes[jellyNodeIdx(bodyId, gx, gy - 1, gz)].posInvM.xyz; yc += 1.0; }
    if (yc > 0.0) { yAxis = ySum / yc; }

    var zSum = vec3<f32>(0.0); var zc = 0.0;
    if ((axMask & 16u) != 0u) { zSum += nodes[jellyNodeIdx(bodyId, gx, gy, gz + 1)].posInvM.xyz - pos; zc += 1.0; }
    if ((axMask & 32u) != 0u) { zSum += pos - nodes[jellyNodeIdx(bodyId, gx, gy, gz - 1)].posInvM.xyz; zc += 1.0; }
    if (zc > 0.0) { zAxis = zSum / zc; }

    // Orthonormalize local frame for watertight flush support-box rendering
    let ex = normalize(select(vec3<f32>(1.0, 0.0, 0.0), xAxis, (length(xAxis) > 1e-4)));
    var ez = cross(ex, yAxis);
    if (length(ez) < 1e-4) { ez = normalize(select(vec3<f32>(0.0, 0.0, 1.0), zAxis, (length(zAxis) > 1e-4))); }
    else { ez = normalize(ez); }
    let ey = normalize(cross(ez, ex));

    // Per-side extents: intact sides fuse watertight under bending (0.565), exposed/cleaved faces sit flush (0.004) with physics lattice!
    let sX = clamp(length(xAxis), step3 * 0.55, step3 * 1.35);
    let sY = clamp(length(yAxis), step3 * 0.55, step3 * 1.35);
    let sZ = clamp(length(zAxis), step3 * 0.55, step3 * 1.35);
    let xp = sX * select(0.004, 0.565, ((axMask & 1u) != 0u));
    let xn = sX * select(0.004, 0.565, ((axMask & 2u) != 0u));
    let yp = sY * select(0.004, 0.565, ((axMask & 4u) != 0u));
    let yn = sY * select(0.004, 0.565, ((axMask & 8u) != 0u));
    let zp = sZ * select(0.004, 0.565, ((axMask & 16u) != 0u));
    let zn = sZ * select(0.004, 0.565, ((axMask & 32u) != 0u));

    let centerShift = ex * (0.5 * (xp - xn)) + ey * (0.5 * (yp - yn)) + ez * (0.5 * (zp - zn));
    let hx = 0.5 * (xp + xn);
    let hy = 0.5 * (yp + yn);
    let hz = 0.5 * (zp + zn);

    // Outward normal estimate from missing axial neighbors
    var outN = vec3<f32>(0.0);
    if ((axMask & 1u) == 0u) { outN += ex; }
    if ((axMask & 2u) == 0u) { outN -= ex; }
    if ((axMask & 4u) == 0u) { outN += ey; }
    if ((axMask & 8u) == 0u) { outN -= ey; }
    if ((axMask & 16u) == 0u) { outN += ez; }
    if ((axMask & 32u) == 0u) { outN -= ez; }
    outN = normalize(select(vec3<f32>(0.0, 1.0, 0.0), outN, (length(outN) > 1e-4)));

    let tornFlag = select(0u, 1u, (tornAx != 0u));
    let visFlag = select(0u, 1u, (isExposed && axMask != 0u));
    // Pack full 6-bit axMask in bits 6..11 so vertex shader culls intact interior faces directly!
    let packedMeta = bodyId | (kind << 4u) | (axMask << 6u) | (tornFlag << 12u) | (visFlag << 16u) | ((m.gridInfo.x & 15u) << 18u) | ((m.gridInfo.y & 15u) << 22u) | ((m.gridInfo.z & 15u) << 26u);

    packets[i] = NodePacket(
      vec4<f32>(pos + centerShift, bitcast<f32>(packedMeta)),
      vec4<f32>(ex, hx),
      vec4<f32>(ey, hy),
      vec4<f32>(ez, hz),
      vec4<f32>(pos, f32(tornAx)), // p4.xyz = physics node pos, w = tornAx bitmask
      vec4<f32>(outN, strain)
    );
    ax.nrmInit = vec4<f32>(outN, ax.nrmInit.w);
    aux[i] = ax;
  }
}
`;

// ============================================================================
// 4. SHADER_GI_UPDATE_OUR: Live 96 KB 64-Bit Brick Occupancy + RGB9E5 GI (5 bufs)
// ============================================================================
export const SHADER_GI_UPDATE_OUR = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> nodes: array<NodeLive>;
@group(0) @binding(2) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(3) var<storage, read_write> brickOcc: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> brickRad: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> blades: array<Blade>;

fn splatVoxel(p: vec3<f32>, radCol: vec3<f32>) {
  let vc = worldToVoxel(p);
  if (!inVoxelBounds(vc)) { return; }
  let uvc = vec3<u32>(vc);
  let bc = uvc >> vec3<u32>(2u, 2u, 2u);
  let lc = uvc & vec3<u32>(3u, 3u, 3u);
  let bIdx = brickIdxFromCoord(bc);
  let bitPos = (lc.z * 4u + lc.y) * 4u + lc.x;
  let wordOff = bIdx * 2u + (bitPos >> 5u);
  atomicOr(&brickOcc[wordOff], 1u << (bitPos & 31u));
  let packed = packRGB9E5(radCol);
  if (packed != 0u) {
    atomicMax(&brickRad[bIdx], packed);
  }
}

@compute @workgroup_size(64)
fn csGiSplatNodes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_NODES) { return; }

  let nd = nodes[i];
  let m = nodeInfo[i];
  let pos = nd.posInvM.xyz;
  let mask = bitcast<u32>(nd.prevMask.w);
  let bodyId = m.gridInfo.w & 15u;
  let kind = (m.gridInfo.w >> 4u) & 3u;
  let gx = i32(m.gridInfo.x);
  let gy = i32(m.gridInfo.y);
  let gz = i32(m.gridInfo.z);

  var uv = vec2<f32>(0.5);
  if (kind == 0u) { uv = vec2<f32>(f32(gx) / f32(BANNER_W - 1u), f32(gy) / f32(BANNER_H - 1u)); }
  else if (kind == 1u) { uv = vec2<f32>(f32(gx) / f32(CANOPY_W - 1u), f32(gy) / f32(CANOPY_H - 1u)); }
  else { uv = vec2<f32>(f32(gx) / 7.0, f32(gy) / 7.0); }

  // Sun-lit bounce radiance of this deformable element
  let alb = evalDeformableAlbedo(bodyId, kind, uv, 0.0);
  let sunLit = alb * vec3<f32>(1.75, 1.52, 1.24);

  splatVoxel(pos, sunLit);

  // Splat midpoints of intact +X / +Y (and +Z for jelly) bonds so intact banners are 100% opaque in the 64-bit brick field,
  // while torn bonds immediately stop splatting and open crisp GI light shafts!
  if (kind <= 1u) {
    if ((mask & 1u) != 0u) {
      let pX = nodes[clothNodeIdx(bodyId, gx + 1, gy)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pX), sunLit);
    }
    if ((mask & 4u) != 0u) {
      let pY = nodes[clothNodeIdx(bodyId, gx, gy + 1)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pY), sunLit);
    }
    if ((mask & 16u) != 0u) {
      let pXY = nodes[clothNodeIdx(bodyId, gx + 1, gy + 1)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pXY), sunLit);
    }
  } else {
    if ((mask & 1u) != 0u) {
      let pX = nodes[jellyNodeIdx(bodyId, gx + 1, gy, gz)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pX), sunLit * 1.15);
    }
    if ((mask & 4u) != 0u) {
      let pY = nodes[jellyNodeIdx(bodyId, gx, gy + 1, gz)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pY), sunLit * 1.15);
    }
    if ((mask & 16u) != 0u) {
      let pZ = nodes[jellyNodeIdx(bodyId, gx, gy, gz + 1)].posInvM.xyz;
      splatVoxel(0.5 * (pos + pZ), sunLit * 1.15);
    }
  }

  // First 12 threads also splat the tumbling support-map blades
  if (i < MAX_BLADES) {
    let bl = blades[i];
    if ((bitcast<u32>(bl.velState.w) & 1u) != 0u) {
      splatVoxel(bl.posRad.xyz, vec3<f32>(1.4, 1.45, 1.6));
    }
  }
}
`;

// ============================================================================
// 5. SHADER_TRI_DIRECT_UPDATE: Cheap Triangle Baseline (Vertex Normals + Index Cull)
// ============================================================================
export const SHADER_TRI_DIRECT_UPDATE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> nodes: array<NodeLive>;
@group(0) @binding(2) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(3) var<storage, read> aux: array<NodeAux>;
@group(0) @binding(4) var<storage, read_write> triVerts: array<TriVert>;
@group(0) @binding(5) var<storage, read> quads: array<QuadMeta>;
@group(0) @binding(6) var<storage, read_write> triIndices: array<u32>;
@group(0) @binding(7) var<storage, read_write> stats: SimStats;

fn packVertMeta(bodyId: u32, kind: u32, uv: vec2<f32>, tornEdge: u32) -> f32 {
  let uq = u32(clamp(uv.x, 0.0, 1.0) * 255.0 + 0.5);
  let vq = u32(clamp(uv.y, 0.0, 1.0) * 255.0 + 0.5);
  let bits = (bodyId & 15u) | ((kind & 3u) << 4u) | ((tornEdge & 1u) << 6u) | (uq << 8u) | (vq << 16u);
  return bitcast<f32>(bits);
}

@compute @workgroup_size(64)
fn csTriDirectVerts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_NODES) { return; }

  let nd = nodes[i];
  let m = nodeInfo[i];
  let ax = aux[i];
  let pos = nd.posInvM.xyz;
  let mask = bitcast<u32>(nd.prevMask.w);
  let initMask = bitcast<u32>(ax.nrmInit.w);
  let bodyId = m.gridInfo.w & 15u;
  let kind = (m.gridInfo.w >> 4u) & 3u;
  let gx = i32(m.gridInfo.x);
  let gy = i32(m.gridInfo.y);
  let gz = i32(m.gridInfo.z);

  var nrm = vec3<f32>(0.0, 0.0, 1.0);
  var uv = vec2<f32>(0.5);
  var tornEdge = 0u;

  if (kind <= 1u) {
    let wMax = select(f32(CANOPY_W - 1u), f32(BANNER_W - 1u), (kind == 0u));
    let hMax = select(f32(CANOPY_H - 1u), f32(BANNER_H - 1u), (kind == 0u));
    uv = vec2<f32>(f32(gx) / wMax, f32(gy) / hMax);
    let hasPX = (mask & 1u) != 0u;
    let hasNX = (mask & 2u) != 0u;
    let hasPY = (mask & 4u) != 0u;
    let hasNY = (mask & 8u) != 0u;
    tornEdge = select(0u, 1u, (((initMask & 15u) & (~(mask & 15u))) != 0u));

    var tU = vec3<f32>(1.0, 0.0, 0.0);
    var tV = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, -1.0, 0.0), (kind == 0u));
    if (hasPX && hasNX) { tU = nodes[clothNodeIdx(bodyId, gx + 1, gy)].posInvM.xyz - nodes[clothNodeIdx(bodyId, gx - 1, gy)].posInvM.xyz; }
    else if (hasPX) { tU = nodes[clothNodeIdx(bodyId, gx + 1, gy)].posInvM.xyz - pos; }
    else if (hasNX) { tU = pos - nodes[clothNodeIdx(bodyId, gx - 1, gy)].posInvM.xyz; }

    if (hasPY && hasNY) { tV = nodes[clothNodeIdx(bodyId, gx, gy + 1)].posInvM.xyz - nodes[clothNodeIdx(bodyId, gx, gy - 1)].posInvM.xyz; }
    else if (hasPY) { tV = nodes[clothNodeIdx(bodyId, gx, gy + 1)].posInvM.xyz - pos; }
    else if (hasNY) { tV = pos - nodes[clothNodeIdx(bodyId, gx, gy - 1)].posInvM.xyz; }

    let c = cross(tU, tV);
    nrm = select(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (kind == 0u)), normalize(c), (length(c) > 1e-6));
    if (kind == 0u && nrm.z < 0.0) { nrm = -nrm; }
    if (kind == 1u && nrm.y < 0.0) { nrm = -nrm; }
  } else {
    uv = vec2<f32>(f32(gx) / 7.0, f32(gy) / 7.0);
    let axM = mask & 63u;
    tornEdge = select(0u, 1u, (((initMask & 63u) & (~axM)) != 0u));
    var oN = vec3<f32>(0.0);
    if ((axM & 1u) == 0u) { oN.x += 1.0; }
    if ((axM & 2u) == 0u) { oN.x -= 1.0; }
    if ((axM & 4u) == 0u) { oN.y += 1.0; }
    if ((axM & 8u) == 0u) { oN.y -= 1.0; }
    if ((axM & 16u) == 0u) { oN.z += 1.0; }
    if ((axM & 32u) == 0u) { oN.z -= 1.0; }
    nrm = normalize(select(vec3<f32>(0.0, 1.0, 0.0), oN, (length(oN) > 1e-4)));
  }

  triVerts[i] = TriVert(
    vec4<f32>(pos, ax.velStrain.w),
    vec4<f32>(nrm, packVertMeta(bodyId, kind, uv, tornEdge))
  );
}

@compute @workgroup_size(64)
fn csTriDirectIndices(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qi = gid.x;
  let numQuads = u32(sim.extraCfg.z + 0.5); // passed via extraCfg.z during this dispatch
  if (qi == 0u) {
    atomicStore(&stats.activeTris, 0u);
  }
  if (qi >= numQuads) { return; }

  let q = quads[qi];
  let kind = q.info.y;
  let baseIdx = qi * 6u;

  let m0 = bitcast<u32>(nodes[q.n0].prevMask.w);
  let m1 = bitcast<u32>(nodes[q.n1].prevMask.w);
  let m2 = bitcast<u32>(nodes[q.n2].prevMask.w);
  let m3 = bitcast<u32>(nodes[q.n3].prevMask.w);

  if (kind <= 1u) {
    // Cheap standard triangle tear-culling: check quad edges (n0->n1 +X, n0->n2 +Y, n1->n3 +Y, n2->n3 +X, n0->n3 diag)
    let eTop = (m0 & 1u) != 0u;
    let eLeft = (m0 & 4u) != 0u;
    let eRight = (m1 & 4u) != 0u;
    let eBot = (m2 & 1u) != 0u;
    let eDiag = (m0 & 16u) != 0u;

    // Triangle A: (n0, n1, n3)
    if (eTop && eRight && eDiag) {
      triIndices[baseIdx + 0u] = q.n0;
      triIndices[baseIdx + 1u] = q.n1;
      triIndices[baseIdx + 2u] = q.n3;
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 0u] = 0u;
      triIndices[baseIdx + 1u] = 0u;
      triIndices[baseIdx + 2u] = 0u;
    }

    // Triangle B: (n0, n3, n2)
    if (eLeft && eBot && eDiag) {
      triIndices[baseIdx + 3u] = q.n0;
      triIndices[baseIdx + 4u] = q.n3;
      triIndices[baseIdx + 5u] = q.n2;
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 3u] = 0u;
      triIndices[baseIdx + 4u] = 0u;
      triIndices[baseIdx + 5u] = 0u;
    }
  } else {
    // Jelly face quad: visible only if all 4 in-plane bonds are intact AND face is exterior or cleaved open!
    let bitA = 1u << (q.info.z & 31u);         // edge n0->n1 & n2->n3
    let bitB = 1u << ((q.info.z >> 8u) & 31u); // edge n0->n2 & n1->n3
    let normPosBit = 1u << ((q.info.z >> 16u) & 31u);
    let normNegBit = 1u << ((q.info.z >> 24u) & 31u);

    let inPlaneA = ((m0 & bitA) != 0u) && ((m1 & bitB) != 0u);
    let inPlaneB = ((m0 & bitB) != 0u) && ((m2 & bitA) != 0u);
    let missPosA = ((m0 & normPosBit) == 0u) && ((m1 & normPosBit) == 0u) && ((m3 & normPosBit) == 0u);
    let missNegA = ((m0 & normNegBit) == 0u) && ((m1 & normNegBit) == 0u) && ((m3 & normNegBit) == 0u);
    let missPosB = ((m0 & normPosBit) == 0u) && ((m3 & normPosBit) == 0u) && ((m2 & normPosBit) == 0u);
    let missNegB = ((m0 & normNegBit) == 0u) && ((m3 & normNegBit) == 0u) && ((m2 & normNegBit) == 0u);

    if (inPlaneA && (missPosA || missNegA)) {
      if (missPosA) {
        triIndices[baseIdx + 0u] = q.n0; triIndices[baseIdx + 1u] = q.n1; triIndices[baseIdx + 2u] = q.n3;
      } else {
        triIndices[baseIdx + 0u] = q.n0; triIndices[baseIdx + 1u] = q.n3; triIndices[baseIdx + 2u] = q.n1;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 0u] = 0u; triIndices[baseIdx + 1u] = 0u; triIndices[baseIdx + 2u] = 0u;
    }

    if (inPlaneB && (missPosB || missNegB)) {
      if (missPosB) {
        triIndices[baseIdx + 3u] = q.n0; triIndices[baseIdx + 4u] = q.n3; triIndices[baseIdx + 5u] = q.n2;
      } else {
        triIndices[baseIdx + 3u] = q.n0; triIndices[baseIdx + 4u] = q.n2; triIndices[baseIdx + 5u] = q.n3;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 3u] = 0u; triIndices[baseIdx + 4u] = 0u; triIndices[baseIdx + 5u] = 0u;
    }
  }
}
`;

// ============================================================================
// 6. SHADER_TRI_FULL_SPLIT: Feature-Parity Dynamic Topology-Splitting + Triangle GI
// ============================================================================
export const SHADER_TRI_FULL_SPLIT = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> nodes: array<NodeLive>;
@group(0) @binding(2) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(3) var<storage, read> aux: array<NodeAux>;
@group(0) @binding(4) var<storage, read_write> triVerts: array<TriVert>;
@group(0) @binding(5) var<storage, read> quads: array<QuadMeta>;
@group(0) @binding(6) var<storage, read_write> triIndices: array<u32>;
@group(0) @binding(7) var<storage, read_write> stats: SimStats;

fn packVertMetaFull(bodyId: u32, kind: u32, uv: vec2<f32>, tornEdge: u32) -> f32 {
  let uq = u32(clamp(uv.x, 0.0, 1.0) * 255.0 + 0.5);
  let vq = u32(clamp(uv.y, 0.0, 1.0) * 255.0 + 0.5);
  let bits = (bodyId & 15u) | ((kind & 3u) << 4u) | ((tornEdge & 1u) << 6u) | (uq << 8u) | (vq << 16u);
  return bitcast<f32>(bits);
}

fn nodeUv(nIdx: u32) -> vec2<f32> {
  let m = nodeInfo[nIdx];
  let kind = (m.gridInfo.w >> 4u) & 3u;
  if (kind == 0u) { return vec2<f32>(f32(m.gridInfo.x) / f32(BANNER_W - 1u), f32(m.gridInfo.y) / f32(BANNER_H - 1u)); }
  if (kind == 1u) { return vec2<f32>(f32(m.gridInfo.x) / f32(CANOPY_W - 1u), f32(m.gridInfo.y) / f32(CANOPY_H - 1u)); }
  return vec2<f32>(f32(m.gridInfo.x) / 7.0, f32(m.gridInfo.y) / 7.0);
}

// Allocate a duplicated split seam vertex from the dynamic pool with exact face-isolated crisp normal
fn allocSplitVert(baseIdx: u32, pos: vec3<f32>, faceNrm: vec3<f32>, bodyId: u32, kind: u32) -> u32 {
  let slot = atomicAdd(&stats.splitVerts, 1u);
  if (slot >= 65536u) { return baseIdx; }
  let uv = nodeUv(baseIdx);
  let strain = aux[baseIdx].velStrain.w;
  triVerts[slot] = TriVert(
    vec4<f32>(pos, strain),
    vec4<f32>(faceNrm, packVertMetaFull(bodyId, kind, uv, 1u))
  );
  return slot;
}

@compute @workgroup_size(64)
fn csTriFullResetPool(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x == 0u) {
    atomicStore(&stats.splitVerts, TOTAL_NODES);
    atomicStore(&stats.activeTris, 0u);
  }
}

// Real dynamic topology-splitting: intact quads share base vertices; torn/seam-adjacent quads
// duplicate split vertices into the dynamic pool, compute seam-isolated normals, and patch indices!
@compute @workgroup_size(64)
fn csTriFullSplitPatch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qi = gid.x;
  let numQuads = u32(sim.extraCfg.z + 0.5);
  if (qi >= numQuads) { return; }

  let q = quads[qi];
  let bodyId = q.info.x;
  let kind = q.info.y;
  let baseIdx = qi * 6u;

  let p0 = nodes[q.n0].posInvM.xyz;
  let p1 = nodes[q.n1].posInvM.xyz;
  let p2 = nodes[q.n2].posInvM.xyz;
  let p3 = nodes[q.n3].posInvM.xyz;

  let m0 = bitcast<u32>(nodes[q.n0].prevMask.w);
  let m1 = bitcast<u32>(nodes[q.n1].prevMask.w);
  let m2 = bitcast<u32>(nodes[q.n2].prevMask.w);
  let m3 = bitcast<u32>(nodes[q.n3].prevMask.w);

  if (kind <= 1u) {
    let eTop = (m0 & 1u) != 0u;
    let eLeft = (m0 & 4u) != 0u;
    let eRight = (m1 & 4u) != 0u;
    let eBot = (m2 & 1u) != 0u;
    let eDiag1 = (m0 & 16u) != 0u; // n0 -> n3 (+1,+1)
    let eDiag2 = (m1 & 32u) != 0u; // n1 -> n2 (-1,+1)

    let i0 = bitcast<u32>(aux[q.n0].nrmInit.w) & 15u;
    let i1 = bitcast<u32>(aux[q.n1].nrmInit.w) & 15u;
    let i2 = bitcast<u32>(aux[q.n2].nrmInit.w) & 15u;
    let i3 = bitcast<u32>(aux[q.n3].nrmInit.w) & 15u;

    let seamQuad = (((m0 & 15u) != i0) || ((m1 & 15u) != i1) || ((m2 & 15u) != i2) || ((m3 & 15u) != i3));

    // Compute exact face normals for the two candidate triangles
    let rawA = cross(p1 - p0, p3 - p0);
    var nA = select(vec3<f32>(0.0, 0.0, 1.0), normalize(rawA), (length(rawA) > 1e-6));
    if (kind == 0u && nA.z < 0.0) { nA = -nA; }
    if (kind == 1u && nA.y < 0.0) { nA = -nA; }

    let rawB = cross(p3 - p0, p2 - p0);
    var nB = select(vec3<f32>(0.0, 0.0, 1.0), normalize(rawB), (length(rawB) > 1e-6));
    if (kind == 0u && nB.z < 0.0) { nB = -nB; }
    if (kind == 1u && nB.y < 0.0) { nB = -nB; }

    // Choose split diagonal dynamically to preserve intact half-quads along diagonal slashes!
    if (eTop && eRight && eDiag1) {
      if (seamQuad) {
        let v0 = allocSplitVert(q.n0, p0, nA, bodyId, kind);
        let v1 = allocSplitVert(q.n1, p1, nA, bodyId, kind);
        let v3 = allocSplitVert(q.n3, p3, nA, bodyId, kind);
        triIndices[baseIdx + 0u] = v0;
        triIndices[baseIdx + 1u] = v1;
        triIndices[baseIdx + 2u] = v3;
      } else {
        triIndices[baseIdx + 0u] = q.n0;
        triIndices[baseIdx + 1u] = q.n1;
        triIndices[baseIdx + 2u] = q.n3;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else if (eTop && eLeft && eDiag2) {
      // Alternate diagonal preserves upper-left triangle when main diagonal is cut!
      let rawAlt = cross(p1 - p0, p2 - p0);
      var nAlt = select(nA, normalize(rawAlt), (length(rawAlt) > 1e-6));
      if (kind == 0u && nAlt.z < 0.0) { nAlt = -nAlt; }
      if (kind == 1u && nAlt.y < 0.0) { nAlt = -nAlt; }
      let v0 = allocSplitVert(q.n0, p0, nAlt, bodyId, kind);
      let v1 = allocSplitVert(q.n1, p1, nAlt, bodyId, kind);
      let v2 = allocSplitVert(q.n2, p2, nAlt, bodyId, kind);
      triIndices[baseIdx + 0u] = v0;
      triIndices[baseIdx + 1u] = v1;
      triIndices[baseIdx + 2u] = v2;
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 0u] = 0u;
      triIndices[baseIdx + 1u] = 0u;
      triIndices[baseIdx + 2u] = 0u;
    }

    if (eLeft && eBot && eDiag1) {
      if (seamQuad) {
        let v0 = allocSplitVert(q.n0, p0, nB, bodyId, kind);
        let v3 = allocSplitVert(q.n3, p3, nB, bodyId, kind);
        let v2 = allocSplitVert(q.n2, p2, nB, bodyId, kind);
        triIndices[baseIdx + 3u] = v0;
        triIndices[baseIdx + 4u] = v3;
        triIndices[baseIdx + 5u] = v2;
      } else {
        triIndices[baseIdx + 3u] = q.n0;
        triIndices[baseIdx + 4u] = q.n3;
        triIndices[baseIdx + 5u] = q.n2;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else if (eRight && eBot && eDiag2) {
      let rawAlt2 = cross(p3 - p1, p2 - p1);
      var nAlt2 = select(nB, normalize(rawAlt2), (length(rawAlt2) > 1e-6));
      if (kind == 0u && nAlt2.z < 0.0) { nAlt2 = -nAlt2; }
      if (kind == 1u && nAlt2.y < 0.0) { nAlt2 = -nAlt2; }
      let v1 = allocSplitVert(q.n1, p1, nAlt2, bodyId, kind);
      let v3 = allocSplitVert(q.n3, p3, nAlt2, bodyId, kind);
      let v2 = allocSplitVert(q.n2, p2, nAlt2, bodyId, kind);
      triIndices[baseIdx + 3u] = v1;
      triIndices[baseIdx + 4u] = v3;
      triIndices[baseIdx + 5u] = v2;
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 3u] = 0u;
      triIndices[baseIdx + 4u] = 0u;
      triIndices[baseIdx + 5u] = 0u;
    }
  } else {
    // Volumetric jelly face with crisp split face normals on exposed exterior & cleaved interior triangles!
    let bitA = 1u << (q.info.z & 31u);
    let bitB = 1u << ((q.info.z >> 8u) & 31u);
    let normPosBit = 1u << ((q.info.z >> 16u) & 31u);
    let normNegBit = 1u << ((q.info.z >> 24u) & 31u);

    let inPlaneA = ((m0 & bitA) != 0u) && ((m1 & bitB) != 0u);
    let inPlaneB = ((m0 & bitB) != 0u) && ((m2 & bitA) != 0u);
    let missPosA = ((m0 & normPosBit) == 0u) && ((m1 & normPosBit) == 0u) && ((m3 & normPosBit) == 0u);
    let missNegA = ((m0 & normNegBit) == 0u) && ((m1 & normNegBit) == 0u) && ((m3 & normNegBit) == 0u);
    let missPosB = ((m0 & normPosBit) == 0u) && ((m3 & normPosBit) == 0u) && ((m2 & normPosBit) == 0u);
    let missNegB = ((m0 & normNegBit) == 0u) && ((m3 & normNegBit) == 0u) && ((m2 & normNegBit) == 0u);

    if (inPlaneA && (missPosA || missNegA)) {
      let rawNA = cross(p1 - p0, p3 - p0);
      var fNA = select(vec3<f32>(0.0, 1.0, 0.0), normalize(rawNA), (length(rawNA) > 1e-6));
      if (!missPosA) { fNA = -fNA; }
      let v0 = allocSplitVert(q.n0, p0, fNA, bodyId, kind);
      let v1 = allocSplitVert(q.n1, p1, fNA, bodyId, kind);
      let v3 = allocSplitVert(q.n3, p3, fNA, bodyId, kind);
      if (missPosA) {
        triIndices[baseIdx + 0u] = v0; triIndices[baseIdx + 1u] = v1; triIndices[baseIdx + 2u] = v3;
      } else {
        triIndices[baseIdx + 0u] = v0; triIndices[baseIdx + 1u] = v3; triIndices[baseIdx + 2u] = v1;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 0u] = 0u; triIndices[baseIdx + 1u] = 0u; triIndices[baseIdx + 2u] = 0u;
    }

    if (inPlaneB && (missPosB || missNegB)) {
      let rawNB = cross(p3 - p0, p2 - p0);
      var fNB = select(vec3<f32>(0.0, 1.0, 0.0), normalize(rawNB), (length(rawNB) > 1e-6));
      if (!missPosB) { fNB = -fNB; }
      let v0 = allocSplitVert(q.n0, p0, fNB, bodyId, kind);
      let v3 = allocSplitVert(q.n3, p3, fNB, bodyId, kind);
      let v2 = allocSplitVert(q.n2, p2, fNB, bodyId, kind);
      if (missPosB) {
        triIndices[baseIdx + 3u] = v0; triIndices[baseIdx + 4u] = v3; triIndices[baseIdx + 5u] = v2;
      } else {
        triIndices[baseIdx + 3u] = v0; triIndices[baseIdx + 4u] = v2; triIndices[baseIdx + 5u] = v3;
      }
      atomicAdd(&stats.activeTris, 1u);
    } else {
      triIndices[baseIdx + 3u] = 0u; triIndices[baseIdx + 4u] = 0u; triIndices[baseIdx + 5u] = 0u;
    }
  }
}
`;

// Separate module for tri_xpbd_full dynamic triangle-mesh GI voxelization (<= 5 storage bufs!)
export const SHADER_TRI_FULL_GI = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> triVerts: array<TriVert>;
@group(0) @binding(2) var<storage, read> triIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> brickOcc: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> brickRad: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> blades: array<Blade>;

fn splatTriVoxel(p: vec3<f32>, radCol: vec3<f32>) {
  let vc = worldToVoxel(p);
  if (!inVoxelBounds(vc)) { return; }
  let uvc = vec3<u32>(vc);
  let bc = uvc >> vec3<u32>(2u, 2u, 2u);
  let lc = uvc & vec3<u32>(3u, 3u, 3u);
  let bIdx = brickIdxFromCoord(bc);
  let bitPos = (lc.z * 4u + lc.y) * 4u + lc.x;
  let wordOff = bIdx * 2u + (bitPos >> 5u);
  atomicOr(&brickOcc[wordOff], 1u << (bitPos & 31u));
  let packed = packRGB9E5(radCol);
  if (packed != 0u) {
    atomicMax(&brickRad[bIdx], packed);
  }
}

@compute @workgroup_size(64)
fn csTriFullGiSplat(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ti = gid.x;
  let numTris = u32(sim.extraCfg.z + 0.5);
  if (ti >= numTris) { return; }

  let i0 = triIndices[ti * 3u + 0u];
  let i1 = triIndices[ti * 3u + 1u];
  let i2 = triIndices[ti * 3u + 2u];
  if (i0 == i1 && i1 == i2) { return; }

  let v0 = triVerts[i0];
  let v1 = triVerts[i1];
  let v2 = triVerts[i2];
  let p0 = v0.posStrain.xyz;
  let p1 = v1.posStrain.xyz;
  let p2 = v2.posStrain.xyz;

  let mBits = bitcast<u32>(v0.nrmMeta.w);
  let bodyId = mBits & 15u;
  let kind = (mBits >> 4u) & 3u;
  let uv = vec2<f32>(f32((mBits >> 8u) & 255u) / 255.0, f32((mBits >> 16u) & 255u) / 255.0);
  let alb = evalDeformableAlbedo(bodyId, kind, uv, 0.0);
  let rad = alb * vec3<f32>(1.75, 1.52, 1.24);

  // Splat triangle vertices + centroid + 3 edge midpoints into the live GI occupancy/radiance grid
  splatTriVoxel(p0, rad);
  splatTriVoxel(p1, rad);
  splatTriVoxel(p2, rad);
  splatTriVoxel((p0 + p1 + p2) * 0.333333, rad);
  splatTriVoxel(0.5 * (p0 + p1), rad);
  splatTriVoxel(0.5 * (p1 + p2), rad);
  splatTriVoxel(0.5 * (p2 + p0), rad);

  if (ti < MAX_BLADES) {
    let bl = blades[ti];
    if ((bitcast<u32>(bl.velState.w) & 1u) != 0u) {
      splatTriVoxel(bl.posRad.xyz, vec3<f32>(1.4, 1.45, 1.6));
    }
  }
}
`;

// ============================================================================
// 7. SHADER_STATIC_AND_BLADES: Chamber Architecture + Analytical Support-Map Blades
// ============================================================================
export const SHADER_STATIC_AND_BLADES = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> blades: array<Blade>;

struct GOut {
  @location(0) gNrm: vec4<f32>, // xyz = nrm*0.5+0.5, w = matId/255
  @location(1) gAlb: vec4<f32>, // rgb = albedo, a = roughness
  @location(2) gAux: vec4<f32>, // x = metallic, y = strain, z = sss/tornFlag, w = 1.0
};

struct StaticVertIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) colMat: vec4<f32>, // rgb = color, w = matCode (1=floor, 2=wall, 3=pedestal, 4=bronze)
};

struct StaticV2F {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) colMat: vec4<f32>,
};

@vertex
fn vsStatic(vi: StaticVertIn) -> StaticV2F {
  var o: StaticV2F;
  o.clipPos = sim.viewProj * vec4<f32>(vi.pos, 1.0);
  o.wPos = vi.pos;
  o.wNrm = vi.nrm;
  o.colMat = vi.colMat;
  return o;
}

@fragment
fn fsStatic(fi: StaticV2F) -> GOut {
  let matCode = u32(fi.colMat.w + 0.5);
  var col = fi.colMat.rgb;
  var rough = 0.78;
  var metal = 0.0;

  if (matCode == 1u) {
    // Limestone flagstones with subtle mortar lines
    let tile = fract(fi.wPos.xz * 0.5);
    let mortar = smoothstep(0.0, 0.025, min(tile.x, 1.0 - tile.x)) * smoothstep(0.0, 0.025, min(tile.y, 1.0 - tile.y));
    let varTone = 0.92 + 0.08 * sin(floor(fi.wPos.x * 0.5) * 1.7 + floor(fi.wPos.z * 0.5) * 2.3);
    col = col * varTone * mix(0.68, 1.0, mortar);
    rough = mix(0.92, 0.62, mortar);
  } else if (matCode == 2u) {
    // Dressed limestone ashlar wall blocks
    let row = floor(fi.wPos.y * 1.25);
    let uWall = (fi.wPos.x + fi.wPos.z) * 0.55 + (row * 0.5);
    let tx = fract(uWall);
    let ty = fract(fi.wPos.y * 1.25);
    let seam = smoothstep(0.0, 0.03, min(tx, 1.0 - tx)) * smoothstep(0.0, 0.03, min(ty, 1.0 - ty));
    let stoneVar = 0.93 + 0.07 * sin(floor(uWall) * 2.1 + row * 3.7);
    col = col * stoneVar * mix(0.76, 1.0, seam);
    rough = 0.84;
  } else if (matCode == 3u) {
    // Carved pedestal stone
    let bands = 0.94 + 0.06 * sin(fi.wPos.y * 14.0);
    col = col * bands;
    rough = 0.66;
  } else if (matCode == 4u) {
    // Dark antique bronze rods & window frames
    rough = 0.34;
    metal = 0.85;
  }

  let n = normalize(fi.wNrm);
  // Encode matId: 10..14 for static room (11 = floor, 12 = back/side wall -> used for ripGiLiftPct!)
  let matId = f32(10u + matCode) / 255.0;
  var o: GOut;
  o.gNrm = vec4<f32>(n * 0.5 + 0.5, matId);
  o.gAlb = vec4<f32>(col, rough);
  o.gAux = vec4<f32>(metal, 0.0, 0.0, 1.0);
  return o;
}

@vertex
fn vsStaticShadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return sim.sunViewProj * vec4<f32>(pos, 1.0);
}

// ---- Tumbling Analytical Support-Map Blades (instanced unit cube -> exact raymarch) ----
const CUBE_VERTS = array<vec3<f32>, 36>(
  vec3<f32>(-1,-1, 1), vec3<f32>( 1,-1, 1), vec3<f32>( 1, 1, 1), vec3<f32>(-1,-1, 1), vec3<f32>( 1, 1, 1), vec3<f32>(-1, 1, 1),
  vec3<f32>( 1,-1,-1), vec3<f32>(-1,-1,-1), vec3<f32>(-1, 1,-1), vec3<f32>( 1,-1,-1), vec3<f32>(-1, 1,-1), vec3<f32>( 1, 1,-1),
  vec3<f32>( 1,-1, 1), vec3<f32>( 1,-1,-1), vec3<f32>( 1, 1,-1), vec3<f32>( 1,-1, 1), vec3<f32>( 1, 1,-1), vec3<f32>( 1, 1, 1),
  vec3<f32>(-1,-1,-1), vec3<f32>(-1,-1, 1), vec3<f32>(-1, 1, 1), vec3<f32>(-1,-1,-1), vec3<f32>(-1, 1, 1), vec3<f32>(-1, 1,-1),
  vec3<f32>(-1, 1, 1), vec3<f32>( 1, 1, 1), vec3<f32>( 1, 1,-1), vec3<f32>(-1, 1, 1), vec3<f32>( 1, 1,-1), vec3<f32>(-1, 1,-1),
  vec3<f32>(-1,-1,-1), vec3<f32>( 1,-1,-1), vec3<f32>( 1,-1, 1), vec3<f32>(-1,-1,-1), vec3<f32>( 1,-1, 1), vec3<f32>(-1,-1, 1)
);

struct BladeV2F {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) @interpolate(flat) bladeIdx: u32,
};

struct BladeFragOut {
  @builtin(frag_depth) depth: f32,
  @location(0) gNrm: vec4<f32>,
  @location(1) gAlb: vec4<f32>,
  @location(2) gAux: vec4<f32>,
};

@vertex
fn vsBlades(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> BladeV2F {
  var o: BladeV2F;
  let bl = blades[bi];
  let st = bitcast<u32>(bl.velState.w);
  if ((st & 1u) == 0u) {
    o.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.wPos = vec3<f32>(0.0);
    o.bladeIdx = bi;
    return o;
  }
  let c = CUBE_VERTS[vi];
  let ext = bl.extents.xyz * 1.18 + vec3<f32>(0.03);
  let wp = bl.posRad.xyz + qRot(bl.quat, c * ext);
  o.clipPos = sim.viewProj * vec4<f32>(wp, 1.0);
  o.wPos = wp;
  o.bladeIdx = bi;
  return o;
}

@fragment
fn fsBlades(fi: BladeV2F) -> BladeFragOut {
  let bl = blades[fi.bladeIdx];
  let st = bitcast<u32>(bl.velState.w);
  let kind = (st >> 4u) & 3u;

  let ro = sim.camPosTime.xyz;
  let rd = normalize(fi.wPos - ro);
  let iq = qConj(bl.quat);
  let lro = qRot(iq, ro - bl.posRad.xyz);
  let lrd = normalize(qRot(iq, rd));

  // Intersect local bounding box to start raymarch tight
  let bExt = bl.extents.xyz * 1.18 + vec3<f32>(0.03);
  let invD = 1.0 / select(lrd, vec3<f32>(1e-6), (abs(lrd) < vec3<f32>(1e-6)));
  let t0 = (-bExt - lro) * invD;
  let t1 = ( bExt - lro) * invD;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.01));
  let tFar  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if (tNear > tFar) { discard; }

  var t = tNear;
  var hit = false;
  for (var s: u32 = 0u; s < 16u; s = s + 1u) {
    let lp = lro + lrd * t;
    let d = bladeLocalSdf(lp, bl.extents.xyz, kind);
    if (d < 0.0025) { hit = true; break; }
    t += max(d * 0.85, 0.004);
    if (t > tFar) { break; }
  }
  if (!hit) { discard; }

  let lp = lro + lrd * t;
  let eps = 0.003;
  let ln = normalize(vec3<f32>(
    bladeLocalSdf(lp + vec3<f32>(eps, 0.0, 0.0), bl.extents.xyz, kind) - bladeLocalSdf(lp - vec3<f32>(eps, 0.0, 0.0), bl.extents.xyz, kind),
    bladeLocalSdf(lp + vec3<f32>(0.0, eps, 0.0), bl.extents.xyz, kind) - bladeLocalSdf(lp - vec3<f32>(0.0, eps, 0.0), bl.extents.xyz, kind),
    bladeLocalSdf(lp + vec3<f32>(0.0, 0.0, eps), bl.extents.xyz, kind) - bladeLocalSdf(lp - vec3<f32>(0.0, 0.0, eps), bl.extents.xyz, kind)
  ));
  let wn = normalize(qRot(bl.quat, ln));
  let wp = ro + rd * t;
  let cp = sim.viewProj * vec4<f32>(wp, 1.0);
  let ndcZ = cp.z / cp.w;

  var alb = vec3<f32>(0.84, 0.87, 0.92); // Polished Damascus steel knife
  var rough = 0.16;
  var metal = 0.95;
  if (kind == 1u) {
    alb = vec3<f32>(0.72, 0.92, 1.0); // Faceted quartz crystal shard
    rough = 0.10;
    metal = 0.35;
  } else if (kind == 2u) {
    alb = vec3<f32>(0.94, 0.78, 0.42); // Gilded bronze spinning glaive star
    rough = 0.20;
    metal = 0.92;
  }

  var o: BladeFragOut;
  o.depth = clamp(ndcZ, 0.0, 1.0);
  o.gNrm = vec4<f32>(wn * 0.5 + 0.5, 20.0 / 255.0);
  o.gAlb = vec4<f32>(alb, rough);
  o.gAux = vec4<f32>(metal, 0.0, 0.0, 1.0);
  return o;
}
`;

// ============================================================================
// 8. SHADER_PACKET_RENDER: Support-Map + Wave-Packet Renderer (Ours, Zero Index Buffer!)
// Split into dedicated 6-vert cloth/canopy wave-packets + 36-vert intact-face-culled jelly support-boxes!
// Zero @builtin(frag_depth) -> full Hardware Early-Z, G1-smooth cloth normals, depth-only shadows!
// ============================================================================
export const SHADER_PACKET_RENDER = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> packets: array<NodePacket>;

const BOX_VERTS = array<vec3<f32>, 36>(
  vec3<f32>(-1,-1, 1), vec3<f32>( 1,-1, 1), vec3<f32>( 1, 1, 1), vec3<f32>(-1,-1, 1), vec3<f32>( 1, 1, 1), vec3<f32>(-1, 1, 1),
  vec3<f32>( 1,-1,-1), vec3<f32>(-1,-1,-1), vec3<f32>(-1, 1,-1), vec3<f32>( 1,-1,-1), vec3<f32>(-1, 1,-1), vec3<f32>( 1, 1,-1),
  vec3<f32>( 1,-1, 1), vec3<f32>( 1,-1,-1), vec3<f32>( 1, 1,-1), vec3<f32>( 1,-1, 1), vec3<f32>( 1, 1,-1), vec3<f32>( 1, 1, 1),
  vec3<f32>(-1,-1,-1), vec3<f32>(-1,-1, 1), vec3<f32>(-1, 1, 1), vec3<f32>(-1,-1,-1), vec3<f32>(-1, 1, 1), vec3<f32>(-1, 1,-1),
  vec3<f32>(-1, 1, 1), vec3<f32>( 1, 1, 1), vec3<f32>( 1, 1,-1), vec3<f32>(-1, 1, 1), vec3<f32>( 1, 1,-1), vec3<f32>(-1, 1,-1),
  vec3<f32>(-1,-1,-1), vec3<f32>( 1,-1,-1), vec3<f32>( 1,-1, 1), vec3<f32>(-1,-1,-1), vec3<f32>( 1,-1, 1), vec3<f32>(-1,-1, 1)
);

const QUAD_CORNERS = array<vec2<f32>, 6>(
  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0,  1.0), vec2<f32>(-1.0, 1.0)
);

struct ClothPktV2F {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) localUV: vec2<f32>,
  @location(2) @interpolate(flat) pktIdx: u32,
};

struct JellyPktV2F {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) @interpolate(flat) pktIdx: u32,
};

struct PktGOut {
  @location(0) gNrm: vec4<f32>,
  @location(1) gAlb: vec4<f32>,
  @location(2) gAux: vec4<f32>,
};

// ---- 1) Cloth & Canopy Wave-Packets: draw(6, 6912, 0, 0) ----
@vertex
fn vsClothPacket(@builtin(vertex_index) vi: u32, @builtin(instance_index) pi: u32) -> ClothPktV2F {
  var o: ClothPktV2F;
  let pkt = packets[pi];
  let metaBits = bitcast<u32>(pkt.p0.w);
  let visFlag = (metaBits >> 16u) & 1u;
  if (visFlag == 0u) {
    o.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.wPos = vec3<f32>(0.0);
    o.localUV = vec2<f32>(0.0);
    o.pktIdx = pi;
    return o;
  }
  let q2 = QUAD_CORNERS[vi];
  let u = select(pkt.p2.w, pkt.p1.w, (q2.x >= 0.0));
  let v = select(pkt.p4.w, pkt.p3.w, (q2.y >= 0.0));
  let dU = select(pkt.p2.xyz, pkt.p1.xyz, (u >= 0.0));
  let dV = select(pkt.p4.xyz, pkt.p3.xyz, (v >= 0.0));
  let wp = pkt.p0.xyz + dU * u + dV * v;
  o.clipPos = sim.viewProj * vec4<f32>(wp, 1.0);
  o.wPos = wp;
  o.localUV = vec2<f32>(u, v);
  o.pktIdx = pi;
  return o;
}

@fragment
fn fsClothPacket(fi: ClothPktV2F) -> PktGOut {
  let pkt = packets[fi.pktIdx];
  let metaBits = bitcast<u32>(pkt.p0.w);
  let bodyId = metaBits & 15u;
  let kind = (metaBits >> 4u) & 3u;
  let tornAx = (metaBits >> 8u) & 15u;
  let tornFlag = (metaBits >> 12u) & 1u;

  let u = fi.localUV.x;
  let v = fi.localUV.y;

  // Subtle woven silk thread fray ONLY along severed borders (intact interior packets never discard!)
  if (tornAx != 0u) {
    let phase = f32(fi.pktIdx & 255u) * 0.73;
    let frayU = 0.024 * (0.5 + 0.5 * sin(v * 34.0 + phase));
    let frayV = 0.024 * (0.5 + 0.5 * sin(u * 34.0 + phase));
    if (((tornAx & 1u) != 0u && u > pkt.p1.w - frayU) ||
        ((tornAx & 2u) != 0u && u < pkt.p2.w + frayU) ||
        ((tornAx & 4u) != 0u && v > pkt.p3.w - frayV) ||
        ((tornAx & 8u) != 0u && v < pkt.p4.w + frayV)) {
      discard;
    }
  }

  // Exact G1-continuous tangent normal across intact packet seams:
  // at u=+0.5, tu = uPos_i = uNeg_{i+1} = tu at u=-0.5 of neighbor! Zero quilt faceting, zero seam bleed!
  let tu = mix(pkt.p2.xyz, pkt.p1.xyz, clamp(u + 0.5, 0.0, 1.0));
  let tv = mix(pkt.p4.xyz, pkt.p3.xyz, clamp(v + 0.5, 0.0, 1.0));
  let rawN = cross(tu, tv);
  var hitNrm = select(pkt.p5.xyz, normalize(rawN), (length(rawN) > 1e-6));
  let viewD = sim.camPosTime.xyz - fi.wPos;
  if (dot(hitNrm, viewD) < 0.0) { hitNrm = -hitNrm; }

  let gx = f32((metaBits >> 18u) & 63u);
  let gy = f32((metaBits >> 24u) & 63u);
  let wMax = select(f32(CANOPY_W - 1u), f32(BANNER_W - 1u), (kind == 0u));
  let hMax = select(f32(CANOPY_H - 1u), f32(BANNER_H - 1u), (kind == 0u));
  let uv = clamp(vec2<f32>((gx + u) / wMax, (gy + v) / hMax), vec2<f32>(0.0), vec2<f32>(1.0));
  let strain = pkt.p5.w;
  let alb = evalDeformableAlbedo(bodyId, kind, uv, strain);
  let rough = select(0.76, 0.48, (kind == 0u));
  let sss = select(0.25, 0.35, (kind == 0u));

  let matId = f32(1u + bodyId) / 255.0;
  var o: PktGOut;
  o.gNrm = vec4<f32>(hitNrm * 0.5 + 0.5, matId);
  o.gAlb = vec4<f32>(alb, rough);
  o.gAux = vec4<f32>(0.0, clamp(strain, 0.0, 1.0), clamp(sss + f32(tornFlag) * 0.25, 0.0, 1.0), 1.0);
  return o;
}

// Pure depth-only shadow pass for cloth/canopy wave-packets (zero fragment shader!)
@vertex
fn vsClothPacketShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) pi: u32) -> @builtin(position) vec4<f32> {
  let pkt = packets[pi];
  let metaBits = bitcast<u32>(pkt.p0.w);
  if (((metaBits >> 16u) & 1u) == 0u) {
    return vec4<f32>(2.0, 2.0, 2.0, 1.0);
  }
  let q2 = QUAD_CORNERS[vi];
  let u = select(pkt.p2.w, pkt.p1.w, (q2.x >= 0.0));
  let v = select(pkt.p4.w, pkt.p3.w, (q2.y >= 0.0));
  let dU = select(pkt.p2.xyz, pkt.p1.xyz, (u >= 0.0));
  let dV = select(pkt.p4.xyz, pkt.p3.xyz, (v >= 0.0));
  let wp = pkt.p0.xyz + dU * u + dV * v;
  return sim.sunViewProj * vec4<f32>(wp, 1.0);
}

// ---- 2) Volumetric Jelly Support-Boxes: draw(36, 1024, 0, 0) with firstInstance = 0 ----
// Culls intact interior faces directly in vertex shader -> zero Lego seams, zero Z-fighting, zero raymarch!
fn jellyFaceBit(faceIdx: u32) -> u32 {
  switch (faceIdx) {
    case 0u: { return 16u; } // +Z
    case 1u: { return 32u; } // -Z
    case 2u: { return 1u; }  // +X
    case 3u: { return 2u; }  // -X
    case 4u: { return 4u; }  // +Y
    default: { return 8u; }  // -Y
  }
}

fn jellyFaceNormal(faceIdx: u32, ex: vec3<f32>, ey: vec3<f32>, ez: vec3<f32>) -> vec3<f32> {
  switch (faceIdx) {
    case 0u: { return ez; }
    case 1u: { return -ez; }
    case 2u: { return ex; }
    case 3u: { return -ex; }
    case 4u: { return ey; }
    default: { return -ey; }
  }
}

@vertex
fn vsJellyPacket(@builtin(vertex_index) vi: u32, @builtin(instance_index) pi: u32) -> JellyPktV2F {
  var o: JellyPktV2F;
  let pktIdx = JELLY0_OFFSET + pi;
  let pkt = packets[pktIdx];
  let metaBits = bitcast<u32>(pkt.p0.w);
  let visFlag = (metaBits >> 16u) & 1u;
  let axMask = (metaBits >> 6u) & 63u;
  let faceIdx = vi / 6u;
  let faceBit = jellyFaceBit(faceIdx);

  // Skip invisible interior nodes AND intact fused interior faces between adjacent jelly nodes!
  if (visFlag == 0u || (axMask & faceBit) != 0u) {
    o.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.wPos = vec3<f32>(0.0);
    o.wNrm = vec3<f32>(0.0, 1.0, 0.0);
    o.pktIdx = pktIdx;
    return o;
  }

  let c = BOX_VERTS[vi];
  let ex = pkt.p1.xyz; let hx = pkt.p1.w;
  let ey = pkt.p2.xyz; let hy = pkt.p2.w;
  let ez = pkt.p3.xyz; let hz = pkt.p3.w;
  let wp = pkt.p0.xyz + ex * (c.x * hx) + ey * (c.y * hy) + ez * (c.z * hz);
  o.clipPos = sim.viewProj * vec4<f32>(wp, 1.0);
  o.wPos = wp;
  o.wNrm = jellyFaceNormal(faceIdx, ex, ey, ez);
  o.pktIdx = pktIdx;
  return o;
}

@fragment
fn fsJellyPacket(fi: JellyPktV2F) -> PktGOut {
  let pkt = packets[fi.pktIdx];
  let metaBits = bitcast<u32>(pkt.p0.w);
  let bodyId = metaBits & 15u;
  let tornFlag = (metaBits >> 12u) & 1u;
  let gx = f32((metaBits >> 18u) & 15u);
  let gy = f32((metaBits >> 22u) & 15u);

  var n = normalize(fi.wNrm);
  let viewD = sim.camPosTime.xyz - fi.wPos;
  if (dot(n, viewD) < 0.0) { n = -n; }

  let uv = vec2<f32>(gx / 7.0, gy / 7.0);
  let strain = pkt.p5.w;
  let alb = evalDeformableAlbedo(bodyId, 2u, uv, strain);
  let matId = f32(1u + bodyId) / 255.0;

  var o: PktGOut;
  o.gNrm = vec4<f32>(n * 0.5 + 0.5, matId);
  o.gAlb = vec4<f32>(alb, 0.14);
  o.gAux = vec4<f32>(0.0, clamp(strain, 0.0, 1.0), clamp(0.72 + f32(tornFlag) * 0.25, 0.0, 1.0), 1.0);
  return o;
}

// Pure depth-only shadow pass for volumetric jelly support-boxes (zero fragment shader!)
@vertex
fn vsJellyPacketShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) pi: u32) -> @builtin(position) vec4<f32> {
  let pkt = packets[JELLY0_OFFSET + pi];
  let metaBits = bitcast<u32>(pkt.p0.w);
  let visFlag = (metaBits >> 16u) & 1u;
  let axMask = (metaBits >> 6u) & 63u;
  let faceBit = jellyFaceBit(vi / 6u);
  if (visFlag == 0u || (axMask & faceBit) != 0u) {
    return vec4<f32>(2.0, 2.0, 2.0, 1.0);
  }
  let c = BOX_VERTS[vi];
  let wp = pkt.p0.xyz + pkt.p1.xyz * (c.x * pkt.p1.w) + pkt.p2.xyz * (c.y * pkt.p2.w) + pkt.p3.xyz * (c.z * pkt.p3.w);
  return sim.sunViewProj * vec4<f32>(wp, 1.0);
}
`;

// ============================================================================
// 9. SHADER_TRI_RENDER: Hardware Triangle Rasterization for Both Baselines
// ============================================================================
export const SHADER_TRI_RENDER = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var<storage, read> triVerts: array<TriVert>;

struct TriV2F {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) uvStrain: vec3<f32>,
  @location(3) @interpolate(flat) bodyKindTorn: u32,
};

struct TriGOut {
  @location(0) gNrm: vec4<f32>,
  @location(1) gAlb: vec4<f32>,
  @location(2) gAux: vec4<f32>,
};

@vertex
fn vsTri(@builtin(vertex_index) vi: u32) -> TriV2F {
  let v = triVerts[vi];
  let bits = bitcast<u32>(v.nrmMeta.w);
  let uv = vec2<f32>(f32((bits >> 8u) & 255u) / 255.0, f32((bits >> 16u) & 255u) / 255.0);
  var o: TriV2F;
  o.clipPos = sim.viewProj * vec4<f32>(v.posStrain.xyz, 1.0);
  o.wPos = v.posStrain.xyz;
  o.wNrm = v.nrmMeta.xyz;
  o.uvStrain = vec3<f32>(uv, v.posStrain.w);
  o.bodyKindTorn = bits & 127u;
  return o;
}

@fragment
fn fsTri(fi: TriV2F) -> TriGOut {
  let bodyId = fi.bodyKindTorn & 15u;
  let kind = (fi.bodyKindTorn >> 4u) & 3u;
  let tornFlag = (fi.bodyKindTorn >> 6u) & 1u;

  var n = normalize(fi.wNrm);
  let viewD = sim.camPosTime.xyz - fi.wPos;
  if (dot(n, viewD) < 0.0) { n = -n; }

  let strain = fi.uvStrain.z;
  let alb = evalDeformableAlbedo(bodyId, kind, fi.uvStrain.xy, strain);
  var rough = 0.48;
  var sss = 0.35;
  if (kind == 1u) { rough = 0.76; sss = 0.25; }
  else if (kind == 2u) { rough = 0.14; sss = 0.72; }

  let matId = f32(1u + bodyId) / 255.0;
  var o: TriGOut;
  o.gNrm = vec4<f32>(n * 0.5 + 0.5, matId);
  o.gAlb = vec4<f32>(alb, rough);
  o.gAux = vec4<f32>(0.0, clamp(strain, 0.0, 1.0), clamp(sss + f32(tornFlag) * 0.25, 0.0, 1.0), 1.0);
  return o;
}

@vertex
fn vsTriShadow(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let v = triVerts[vi];
  return sim.sunViewProj * vec4<f32>(v.posStrain.xyz, 1.0);
}
`;

// ============================================================================
// 10. SHADER_DEFERRED_RESOLVE: PBR + 1024^2 Sun Shadow + 64-Bit Brick Multi-Bounce GI
// ============================================================================
export const SHADER_DEFERRED_RESOLVE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var gNrmTex: texture_2d<f32>;
@group(0) @binding(2) var gAlbTex: texture_2d<f32>;
@group(0) @binding(3) var gAuxTex: texture_2d<f32>;
@group(0) @binding(4) var gDepthTex: texture_depth_2d;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowCmp: sampler_comparison;
@group(0) @binding(7) var<storage, read> brickOcc: array<u32>;
@group(0) @binding(8) var<storage, read> brickRad: array<u32>;

struct ResolveOut {
  @location(0) directHdr: vec4<f32>,
  @location(1) giHdr: vec4<f32>,
};

@vertex
fn vsFullScreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0))[vi];
  return vec4<f32>(p, 0.0, 1.0);
}

fn reconstructWorldPos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let wp = sim.invViewProj * ndc;
  return wp.xyz / wp.w;
}

fn ign(pix: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pix, vec2<f32>(0.06711056, 0.00583715))));
}

// 9-tap rotated PCF soft sun shadow
fn sampleSunShadow(wPos: vec3<f32>, wNrm: vec3<f32>, pix: vec2<f32>) -> f32 {
  if (sim.extraCfg.y < 0.5) { return 1.0; }
  let biased = wPos + wNrm * 0.032 + normalize(sim.sunDirDt.xyz) * 0.025;
  let sc = sim.sunViewProj * vec4<f32>(biased, 1.0);
  let su = sc.x / sc.w * 0.5 + 0.5;
  let sv = 0.5 - sc.y / sc.w * 0.5;
  let sz = sc.z / sc.w;
  if (su <= 0.002 || su >= 0.998 || sv <= 0.002 || sv >= 0.998 || sz <= 0.0 || sz >= 1.0) {
    return 1.0;
  }
  let ang = ign(pix) * 6.283185;
  let cs = cos(ang); let sn = sin(ang);
  let r = 1.65 / 1024.0;
  let offsets = array<vec2<f32>, 9>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
    vec2<f32>(0.7, 0.7), vec2<f32>(-0.7, 0.7), vec2<f32>(0.7, -0.7), vec2<f32>(-0.7, -0.7)
  );
  var sum = 0.0;
  for (var k: u32 = 0u; k < 9u; k = k + 1u) {
    let o = offsets[k];
    let rotO = vec2<f32>(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * r;
    sum += textureSampleCompareLevel(shadowTex, shadowCmp, vec2<f32>(su, sv) + rotO, sz - 0.0012);
  }
  return sum / 9.0;
}

// Fast 64-bit brick occupancy DDA raymarch for live dynamic GI light-through-rip!
fn traceBrickGiRay(orig: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
  let dims = vec3<f32>(f32(BRICK_NX * 4u), f32(BRICK_NY * 4u), f32(BRICK_NZ * 4u));
  let invExt = 1.0 / GI_EXT;
  let p0 = (orig - GI_MIN) * invExt * dims;
  let vDir = dir * invExt * dims;
  let stepLen = 1.0 / max(length(vDir), 1e-5);
  let dNorm = vDir * stepLen;

  // March up to 34 steps with brick-level empty-space skipping!
  var t = 1.35;
  for (var s: u32 = 0u; s < 34u; s = s + 1u) {
    let vp = p0 + dNorm * t;
    let vi = vec3<i32>(floor(vp));
    if (!inVoxelBounds(vi)) {
      // Escaped chamber through sunlit left windows or overhead skylight!
      let sunAlign = max(dot(dir, normalize(sim.sunDirDt.xyz)), 0.0);
      let skyCol = mix(vec3<f32>(0.38, 0.56, 0.85), vec3<f32>(3.2, 2.35, 1.40), pow(sunAlign, 2.8));
      return skyCol * 1.15;
    }
    let uvi = vec3<u32>(vi);
    let bc = uvi >> vec3<u32>(2u, 2u, 2u);
    let bIdx = brickIdxFromCoord(bc);
    let w0 = brickOcc[bIdx * 2u];
    let w1 = brickOcc[bIdx * 2u + 1u];
    if ((w0 | w1) == 0u) {
      // Empty 4x4x4 brick -> leap forward 3.2 voxels in 1 step!
      t += 3.2;
      continue;
    }
    let lc = uvi & vec3<u32>(3u, 3u, 3u);
    let bitPos = (lc.z * 4u + lc.y) * 4u + lc.x;
    let word = select(w0, w1, (bitPos >= 32u));
    if ((word & (1u << (bitPos & 31u))) != 0u) {
      let rad = unpackRGB9E5(brickRad[bIdx]);
      // Distance attenuation + subtle interior bounce
      let att = 1.0 / (1.0 + t * 0.045);
      return max(rad, vec3<f32>(0.06, 0.055, 0.05)) * att;
    }
    t += 1.05;
  }
  return vec3<f32>(0.07, 0.075, 0.09);
}

fn evalLiveBrickGi(wPos: vec3<f32>, wNrm: vec3<f32>, pix: vec2<f32>) -> vec3<f32> {
  // Construct orthonormal tangent frame around normal
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), (abs(wNrm.y) < 0.92));
  let tX = normalize(cross(up, wNrm));
  let tY = cross(wNrm, tX);
  let jitter = ign(pix) * 6.283185;
  let sunDir = normalize(sim.sunDirDt.xyz);

  var acc = vec3<f32>(0.0);
  // 6 cosine-weighted hemisphere rays + 2 sun-window-biased importance rays (catches torn rip shafts cleanly!)
  for (var r: u32 = 0u; r < 6u; r = r + 1u) {
    let u1 = (f32(r) + 0.5) / 6.0;
    let phi = jitter + f32(r) * 2.399963;
    let sinT = sqrt(clamp(1.0 - u1 * 0.85, 0.05, 0.95));
    let cosT = sqrt(clamp(u1 * 0.85, 0.05, 0.98));
    let dir = normalize(tX * (cos(phi) * sinT) + tY * (sin(phi) * sinT) + wNrm * cosT);
    acc += traceBrickGiRay(wPos + wNrm * 0.12, dir);
  }
  // 2 guided indirect rays toward the sunlit left windows (passes directly through torn banner rips onto back wall!)
  for (var k: u32 = 0u; k < 2u; k = k + 1u) {
    let ang = jitter + f32(k) * 3.14159;
    let spread = (tX * cos(ang) + tY * sin(ang)) * 0.22;
    let guideDir = normalize(sunDir + spread);
    let ndl = max(dot(wNrm, guideDir), 0.0);
    if (ndl > 0.05) {
      acc += traceBrickGiRay(wPos + wNrm * 0.12, guideDir) * (ndl * 1.85);
    }
  }
  return acc * 0.088;
}

@fragment
fn fsResolve(@builtin(position) fragPos: vec4<f32>) -> ResolveOut {
  let pix = vec2<i32>(fragPos.xy);
  let dims = vec2<f32>(sim.resSplitMode.xy);
  let uv = fragPos.xy / dims;

  let depth = textureLoad(gDepthTex, pix, 0);
  if (depth >= 0.99999) {
    // Warm sunlit golden sky visible through windows & skylight
    let wp = reconstructWorldPos(uv, 0.999);
    let rd = normalize(wp - sim.camPosTime.xyz);
    let sunD = normalize(sim.sunDirDt.xyz);
    let sunGlow = pow(max(dot(rd, sunD), 0.0), 12.0);
    let sky = mix(vec3<f32>(0.42, 0.62, 0.88), vec3<f32>(1.05, 0.86, 0.62), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0)) + vec3<f32>(2.4, 1.85, 1.1) * sunGlow;
    return ResolveOut(vec4<f32>(sky, 1.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
  }

  let gN = textureLoad(gNrmTex, pix, 0);
  let gA = textureLoad(gAlbTex, pix, 0);
  let gX = textureLoad(gAuxTex, pix, 0);

  let wPos = reconstructWorldPos(uv, depth);
  let N = normalize(gN.xyz * 2.0 - 1.0);
  let matId = u32(gN.w * 255.0 + 0.5);
  let albedo = gA.rgb;
  let rough = clamp(gA.a, 0.06, 0.98);
  let metal = gX.x;
  let sss = gX.z;

  let V = normalize(sim.camPosTime.xyz - wPos);
  let L = normalize(sim.sunDirDt.xyz);
  let H = normalize(L + V);

  let shadow = sampleSunShadow(wPos, N, fragPos.xy);
  let sunCol = vec3<f32>(2.75, 2.22, 1.62);

  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.04);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);

  // GGX Cook-Torrance microfacet direct lighting
  let a2 = rough * rough * rough * rough;
  let dDen = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * dDen * dDen, 1e-4);
  let F0 = mix(vec3<f32>(0.04), albedo, metal);
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - vdh, 5.0);
  let kG = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (ndv / (ndv * (1.0 - kG) + kG)) * (ndl / (ndl * (1.0 - kG) + kG + 1e-4));
  let spec = (D * F * G) / max(4.0 * ndv * ndl, 0.05);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metal);

  var direct = (kD * albedo / 3.14159265 + spec) * sunCol * ndl * shadow;

    // Translucent back-lit silk & glowing jelly subsurface scattering!
  if (matId >= 1u && matId <= 7u) {
    let wrapL = clamp((dot(-N, L) + 0.35) / 1.35, 0.0, 1.0);
    let viewTrans = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0);
    let sssBoost = select(0.24, 0.48, (matId >= 6u));
    direct += albedo * sunCol * (wrapL * 0.28 + viewTrans * 0.24) * sss * sssBoost * (0.25 + 0.75 * shadow);
  }

  // Subtle rim reflection on blades & jelly
  let fres = pow(1.0 - ndv, 4.0);
  if (matId == 20u || matId == 6u || matId == 7u) {
    direct += vec3<f32>(0.55, 0.65, 0.80) * fres * (0.45 + 0.55 * metal);
  }

  // Indirect GI: Live 64-bit brick multi-bounce GI vs honest static ambient (tri_xpbd_direct)
  var giIrr = vec3<f32>(0.0);
  if (sim.extraCfg.x > 0.5) {
    giIrr = evalLiveBrickGi(wPos, N, fragPos.xy);
  } else {
    // Cheap direct triangle baseline: static hemisphere ambient only (NO live GI!)
    let hemi = N.y * 0.5 + 0.5;
    giIrr = mix(vec3<f32>(0.11, 0.10, 0.095), vec3<f32>(0.24, 0.25, 0.28), hemi);
  }

  // Modulate indirect irradiance by diffuse surface albedo (stored separately in giHdr for bilateral denoise & GI-only view!)
  let giRad = giIrr * albedo * (1.0 - metal * 0.65);

  return ResolveOut(vec4<f32>(direct, 1.0), vec4<f32>(giRad, 1.0));
}
`;

// ============================================================================
// 11. SHADER_COMPOSITE: Bilateral GI Denoise + ACES Filmic + Split-Screen + Strain/GI Modes
// ============================================================================
export const SHADER_COMPOSITE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var directTex: texture_2d<f32>;
@group(0) @binding(2) var giTex: texture_2d<f32>;
@group(0) @binding(3) var gNrmTex: texture_2d<f32>;
@group(0) @binding(4) var gAuxTex: texture_2d<f32>;
@group(0) @binding(5) var gDepthTex: texture_depth_2d;
@group(0) @binding(6) var splitLeftTex: texture_2d<f32>;

@vertex
fn vsComp(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0))[vi];
  return vec4<f32>(p, 0.0, 1.0);
}

fn acesFilm(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn denoiseGi(pix: vec2<i32>, maxP: vec2<i32>) -> vec3<f32> {
  let cN = normalize(textureLoad(gNrmTex, pix, 0).xyz * 2.0 - 1.0);
  let cD = textureLoad(gDepthTex, pix, 0);
  var sum = vec3<f32>(0.0);
  var wSum = 0.0;

  for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
    for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
      let sp = clamp(pix + vec2<i32>(dx * 2, dy * 2), vec2<i32>(0), maxP);
      let sN = normalize(textureLoad(gNrmTex, sp, 0).xyz * 2.0 - 1.0);
      let sD = textureLoad(gDepthTex, sp, 0);
      let wSpace = exp(-f32(dx * dx + dy * dy) * 0.25);
      let wNrm = pow(max(dot(cN, sN), 0.0), 6.0);
      let wDep = exp(-abs(cD - sD) * 140.0);
      let w = wSpace * wNrm * wDep + 1e-4;
      sum += textureLoad(giTex, sp, 0).rgb * w;
      wSum += w;
    }
  }
  return sum / max(wSum, 1e-4);
}

fn strainHeatmap(s: f32, tornHint: f32) -> vec3<f32> {
  let t = clamp(s * 2.4, 0.0, 1.0);
  var col = mix(vec3<f32>(0.06, 0.34, 0.42), vec3<f32>(0.18, 0.80, 0.56), smoothstep(0.0, 0.35, t));
  col = mix(col, vec3<f32>(0.98, 0.72, 0.12), smoothstep(0.35, 0.72, t));
  col = mix(col, vec3<f32>(0.98, 0.16, 0.38), smoothstep(0.72, 1.0, t));
  if (tornHint > 0.75) {
    col = mix(col, vec3<f32>(1.0, 0.96, 0.28), 0.78);
  }
  return col;
}

@fragment
fn fsComp(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let pix = vec2<i32>(fragPos.xy);
  let dims = vec2<f32>(sim.resSplitMode.xy);
  let maxP = vec2<i32>(dims) - vec2<i32>(1);
  let uv = fragPos.xy / dims;
  let splitX = sim.resSplitMode.z;
  let viewMode = u32(sim.resSplitMode.w + 0.5);
  let isSplitCombine = (viewMode == 3u || viewMode == 4u);

  if (isSplitCombine && uv.x < splitX) {
    var leftCol = textureLoad(splitLeftTex, pix, 0).rgb;
    if (abs(fragPos.x - splitX * dims.x) < 1.5) {
      leftCol = vec3<f32>(0.95, 0.97, 1.0);
    }
    return vec4<f32>(leftCol, 1.0);
  }

  let depth = textureLoad(gDepthTex, pix, 0);
  var hdr = vec3<f32>(0.0);

  if (viewMode == 5u) {
    // Bitmask Tear Strain View
    if (depth >= 0.99999) {
      hdr = vec3<f32>(0.04, 0.05, 0.07);
    } else {
      let gN = textureLoad(gNrmTex, pix, 0);
      let gX = textureLoad(gAuxTex, pix, 0);
      let matId = u32(gN.w * 255.0 + 0.5);
      let dirC = textureLoad(directTex, pix, 0).rgb;
      if (matId >= 1u && matId <= 7u) {
        let N = normalize(gN.xyz * 2.0 - 1.0);
        let shade = 0.45 + 0.55 * max(dot(N, normalize(sim.sunDirDt.xyz)), 0.0);
        let tornHint = select(0.0, 1.0, ((gX.z > 0.52 && matId <= 5u) || (gX.z > 0.88 && matId >= 6u)));
        hdr = strainHeatmap(gX.y, tornHint) * shade * 1.15;
      } else {
        let lum = dot(dirC, vec3<f32>(0.299, 0.587, 0.114));
        hdr = vec3<f32>(lum * 0.22 + 0.04);
      }
    }
  } else if (viewMode == 6u) {
    // GI Light-Through-Rip Only (denoised live indirect GI!)
    if (depth >= 0.99999) {
      hdr = vec3<f32>(0.02, 0.025, 0.035);
    } else {
      hdr = denoiseGi(pix, maxP) * 2.2;
    }
  } else {
    let dirC = textureLoad(directTex, pix, 0).rgb;
    if (depth >= 0.99999) {
      hdr = dirC;
    } else {
      // Honest direct baseline (sim.extraCfg.x < 0.5): skip 25-tap GI denoise when GI is OFF!
      let giC = select(textureLoad(giTex, pix, 0).rgb, denoiseGi(pix, maxP), (sim.extraCfg.x > 0.5));
      hdr = dirC + giC;
    }
  }

  var ldr = acesFilm(hdr * 0.66);
  ldr = pow(ldr, vec3<f32>(1.0 / 2.2));

  if (isSplitCombine && abs(fragPos.x - splitX * dims.x) < 1.5) {
    ldr = vec3<f32>(0.95, 0.97, 1.0);
  }
  return vec4<f32>(ldr, 1.0);
}
`;

// ============================================================================
// 12. SHADER_METRICS_SAMPLE: Exact Pixel-Center 64x40 Sampler + Full-Res Torn-Edge Evaluator
// ============================================================================
export const SHADER_METRICS_SAMPLE = /* wgsl */ `
${WGSL_COMMON}

struct MetricSample {
  worldMat: vec4<f32>, // xyz = worldPos (exact pixel center), w = matId
  giLum: vec4<f32>,    // rgb = linear indirect GI radiance, w = denoised final on-screen luminance
};

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var gNrmTex: texture_2d<f32>;
@group(0) @binding(2) var gDepthTex: texture_depth_2d;
@group(0) @binding(3) var compTex: texture_2d<f32>;
@group(0) @binding(4) var giTex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> samplesOut: array<MetricSample>;

@compute @workgroup_size(64)
fn csSampleMetrics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= 2560u) { return; }
  let sx = idx % 64u;
  let sy = idx / 64u;

  let dims = sim.resSplitMode.xy;
  let uvGrid = vec2<f32>((f32(sx) + 0.5) / 64.0, (f32(sy) + 0.5) / 40.0);
  let pix = clamp(vec2<i32>(uvGrid * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
  // Reconstruct at exact rasterized pixel center (eliminates 0.5-px bias!)
  let uvPix = (vec2<f32>(pix) + vec2<f32>(0.5)) / dims;

  let depth = textureLoad(gDepthTex, pix, 0);
  let gN = textureLoad(gNrmTex, pix, 0);
  let compRgb = textureLoad(compTex, pix, 0).rgb;
  let giC = textureLoad(giTex, pix, 0).rgb;

  var wPos = vec3<f32>(0.0);
  var matId = 0.0;
  if (depth < 0.99999) {
    let ndc = vec4<f32>(uvPix.x * 2.0 - 1.0, (1.0 - uvPix.y) * 2.0 - 1.0, depth, 1.0);
    let wp = sim.invViewProj * ndc;
    wPos = wp.xyz / wp.w;
    matId = floor(gN.w * 255.0 + 0.5);
  }
  let lum = dot(compRgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  samplesOut[idx] = MetricSample(vec4<f32>(wPos, matId), vec4<f32>(giC, lum));
}
`;

// Full-resolution GPU torn-edge gap & silhouette continuity evaluator (zero coarse grid aliasing!)
export const SHADER_TORN_EDGE_EVAL = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> sim: SimParams;
@group(0) @binding(1) var gNrmTex: texture_2d<f32>;
@group(0) @binding(2) var gDepthTex: texture_depth_2d;
@group(0) @binding(3) var<storage, read> nodes: array<NodeLive>;
@group(0) @binding(4) var<storage, read> nodeInfo: array<NodeMeta>;
@group(0) @binding(5) var<storage, read_write> edgeStats: array<atomic<u32>>;

fn reconstructAtPix(pix: vec2<i32>, dims: vec2<f32>, depth: f32) -> vec3<f32> {
  let uvPix = (vec2<f32>(pix) + vec2<f32>(0.5)) / dims;
  let ndc = vec4<f32>(uvPix.x * 2.0 - 1.0, (1.0 - uvPix.y) * 2.0 - 1.0, depth, 1.0);
  let wp = sim.invViewProj * ndc;
  return wp.xyz / wp.w;
}

@compute @workgroup_size(64)
fn csEvalTornEdges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= 6144u) { return; } // 4 hanging banners

  let m = nodeInfo[i];
  let gx = m.gridInfo.x;
  let gy = m.gridInfo.y;
  if (gx == 0u || gx >= BANNER_W - 1u || gy == 0u || gy >= BANNER_H - 1u) { return; }

  let bodyId = m.gridInfo.w & 15u;
  let wantMat = 1u + bodyId;
  let bStepX = m.restStep.w;
  let nd = nodes[i];
  let mask = bitcast<u32>(nd.prevMask.w);
  let p0 = nd.posInvM.xyz;
  let dims = sim.resSplitMode.xy;
  let maxP = vec2<i32>(dims) - vec2<i32>(1);

  for (var d: u32 = 0u; d < 2u; d = d + 1u) {
    let bitVal = select(4u, 1u, (d == 0u));
    if ((mask & bitVal) != 0u) { continue; } // intact bond
    let j = select(i + BANNER_W, i + 1u, (d == 0u));
    let p1 = nodes[j].posInvM.xyz;
    let sep = length(p1 - p0);
    if (sep < bStepX * 1.15) { continue; } // measure clearly opened rips

    // 1) Gap openness at bond midpoint in full-res G-Buffer
    let mid = 0.5 * (p0 + p1);
    let cm = sim.viewProj * vec4<f32>(mid, 1.0);
    if (cm.w > 0.1) {
      let um = (cm.x / cm.w) * 0.5 + 0.5;
      let vm = 0.5 - (cm.y / cm.w) * 0.5;
      if (um > 0.02 && um < 0.98 && vm > 0.02 && vm < 0.98) {
        let pm = clamp(vec2<i32>(vec2<f32>(um, vm) * dims), vec2<i32>(0), maxP);
        let hitMat = u32(textureLoad(gNrmTex, pm, 0).w * 255.0 + 0.5);
        atomicAdd(&edgeStats[3], 1u);
        if (hitMat != wantMat) {
          atomicAdd(&edgeStats[2], 1u);
        }
      }
    }

    // 2) Severed-edge intact margin accuracy at p0 (full-res +-14 px search!)
    let c0 = sim.viewProj * vec4<f32>(p0, 1.0);
    if (c0.w > 0.1) {
      let u0 = (c0.x / c0.w) * 0.5 + 0.5;
      let v0 = 0.5 - (c0.y / c0.w) * 0.5;
      if (u0 > 0.03 && u0 < 0.97 && v0 > 0.03 && v0 < 0.97) {
        let baseP = clamp(vec2<i32>(vec2<f32>(u0, v0) * dims), vec2<i32>(0), maxP);
        var bestDistM = bStepX * 1.25; // penalty if entire adjacent quad was culled away!
        for (var dy: i32 = -14; dy <= 14; dy = dy + 2) {
          for (var dx: i32 = -14; dx <= 14; dx = dx + 2) {
            let sp = clamp(baseP + vec2<i32>(dx, dy), vec2<i32>(0), maxP);
            let hMat = u32(textureLoad(gNrmTex, sp, 0).w * 255.0 + 0.5);
            if (hMat == wantMat) {
              let dep = textureLoad(gDepthTex, sp, 0);
              if (dep < 0.99999) {
                let wp = reconstructAtPix(sp, dims, dep);
                let dist = length(wp - p0);
                if (dist < bestDistM) { bestDistM = dist; }
              }
            }
          }
        }
        let errMm = bestDistM * 1000.0;
        atomicAdd(&edgeStats[0], u32(errMm * errMm + 0.5));
        atomicAdd(&edgeStats[1], 1u);
      }
    }
  }
}
`;
