// Pure-WebGPU WGSL shaders + 256-case crack-free Marching Cubes table + exact Monument SDF
// for resonant/matter-gi.html (Bet 2: Live Shattering, Melting & Merging Wave-Packet Matter
// WITH Live Multi-Bounce GI vs Real Per-Frame GPU Marching Cubes + Per-Frame GPU LBVH GI).
//
// Constraints enforced across every shader stage:
//   - <= 8 storage buffers per stage (well below WebGPU's 10-buffer limit)
//   - Zero WGSL reserved keywords
//   - Uniform workgroupBarrier() control flow (never early-return before barriers)
//   - Zero select() out-of-bounds reads
//   - Separate count/stats and drawIndirect buffers (zero read-write + indirect conflict)
//   - Note: WebGPU has no hardware RT (DXR/VK_KHR_ray_tracing); all BVH & surfel DDA traces are software compute.

// ============================================================ 0. Exact Analytical Monument SDF (JS + WGSL mirror)
// Chamber bounds: X in [-2.8, 2.8], Y in [0.0, 4.2], Z in [-2.8, 2.8]
// Monument: 2 fluted columns (x = +/-1.10) + semicircular arch (y >= 2.06) + stepped pedestal + sculpted 3-lobe golden torus

function sdBox3(px, py, pz, hx, hy, hz) {
  const qx = Math.abs(px) - hx, qy = Math.abs(py) - hy, qz = Math.abs(pz) - hz;
  const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
  return Math.hypot(ox, oy, oz) + Math.min(Math.max(qx, qy, qz), 0);
}

function sdFlutedCol(x, y, z, cx) {
  const dx = x - cx;
  const plinth = sdBox3(dx, y - 0.14, z, 0.31, 0.11, 0.31) - 0.03;
  const cap = sdBox3(dx, y - 2.04, z, 0.30, 0.075, 0.30) - 0.025;
  const rXZ = Math.hypot(dx, z);
  const ang = Math.atan2(z, dx);
  const fluteR = 0.255 - 0.020 * Math.cos(10.0 * ang);
  const dRad = rXZ - fluteR;
  const dY = Math.abs(y - 1.12) - 0.88;
  const shaft = Math.hypot(Math.max(dRad, 0), Math.max(dY, 0)) + Math.min(Math.max(dRad, dY), 0);
  return Math.min(plinth, cap, shaft);
}

function sdArch(x, y, z) {
  const dy = y - 2.06;
  const rXY = Math.hypot(x, dy);
  const qR = Math.abs(rXY - 1.10) - 0.20;
  const qZ = Math.abs(z) - 0.22;
  const qY = -dy; // y >= 2.06
  const ox = Math.max(qR, 0), oy = Math.max(qY, 0), oz = Math.max(qZ, 0);
  return Math.hypot(ox, oy, oz) + Math.min(Math.max(qR, qY, qZ), 0) - 0.035;
}

function sdPedestal(x, y, z) {
  const rXZ = Math.hypot(x, z);
  const d1 = Math.hypot(Math.max(rXZ - 0.42, 0), Math.max(Math.abs(y - 0.12) - 0.10, 0))
           + Math.min(Math.max(rXZ - 0.42, Math.abs(y - 0.12) - 0.10), 0) - 0.02;
  const d2 = Math.hypot(Math.max(rXZ - 0.31, 0), Math.max(Math.abs(y - 0.33) - 0.11, 0))
           + Math.min(Math.max(rXZ - 0.31, Math.abs(y - 0.33) - 0.11), 0) - 0.02;
  return Math.min(d1, d2);
}

function sdGoldTorus(x, y, z) {
  // Rotated 18 degrees around Y for strong 3D silhouette
  const c = 0.9510565163, s = 0.3090169944;
  const px = x * c + z * s;
  const pz = -x * s + z * c;
  const py = y - 1.18;
  const ang = Math.atan2(py, px);
  const majorR = 0.48 + 0.036 * Math.cos(3.0 * ang);
  const minorR = 0.165;
  return Math.hypot(Math.hypot(px, py) - majorR, pz) - minorR;
}

export function monumentPartDistances_JS(x, y, z) {
  const dColL = sdFlutedCol(x, y, z, -1.10);
  const dColR = sdFlutedCol(x, y, z,  1.10);
  const dArch = sdArch(x, y, z);
  const dPed  = sdPedestal(x, y, z);
  const dTor  = sdGoldTorus(x, y, z);
  return { dColL, dColR, dArch, dPed, dTor, dMin: Math.min(dColL, dColR, dArch, dPed, dTor) };
}

export function monumentSDF_JS(x, y, z) {
  return monumentPartDistances_JS(x, y, z).dMin;
}

export function monumentNormal_JS(x, y, z, eps = 0.001) {
  const dx = monumentSDF_JS(x + eps, y, z) - monumentSDF_JS(x - eps, y, z);
  const dy = monumentSDF_JS(x, y + eps, z) - monumentSDF_JS(x, y - eps, z);
  const dz = monumentSDF_JS(x, y, z + eps) - monumentSDF_JS(x, y, z - eps);
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-7) return [0, 1, 0];
  return [dx / len, dy / len, dz / len];
}

// ============================================================ 1. Crack-Free 256-Case Marching Cubes Lookup Table
// Uses the Montani-Scateni-Scopigno (1994) face-contour disambiguation rule:
// on any ambiguous face with diagonal + corners, always separate + corners (bridge - corners).
// Provably watertight (0 unmatched half-edges), manifold, and outward-wound for all 256 configurations.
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
    [0, 1, 2, 3], // -Y
    [4, 7, 6, 5], // +Y
    [0, 4, 5, 1], // -Z
    [3, 2, 6, 7], // +Z
    [0, 3, 7, 4], // -X
    [1, 5, 6, 2], // +X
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
        (mask >> fc[0]) & 1,
        (mask >> fc[1]) & 1,
        (mask >> fc[2]) & 1,
        (mask >> fc[3]) & 1,
      ];
      const fe = [
        edgeOf(fc[0], fc[1]),
        edgeOf(fc[1], fc[2]),
        edgeOf(fc[2], fc[3]),
        edgeOf(fc[3], fc[0]),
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

// ============================================================ 2. Shared WGSL Blocks
const COMMON_WGSL = /* wgsl */`
const CHAMBER_MIN: vec3f = vec3f(-2.8, 0.0, -2.8);
const CHAMBER_MAX: vec3f = vec3f( 2.8, 4.2,  2.8);
const GRID_X: i32 = 32;
const GRID_Y: i32 = 16;
const GRID_Z: i32 = 32;
const GRID_CELLS: u32 = 16384u;

struct RestPkt {
  p_st: vec4f,    // xyz: rest pos, w: rest st
  n_sn: vec4f,    // xyz: rest normal, w: rest sn
  col_mat: vec4f, // rgb: base albedo, w: shardId + 64*matKind
  tan_in: vec4f,  // xyz: tangent, w: 0=surface, 1=interior fracture core
};

struct MatterPkt {
  p_st: vec4f,    // xyz: world pos, w: live st (or mist radius)
  n_sn: vec4f,    // xyz: unit normal, w: live sn (or mist alpha)
  col_mat: vec4f, // rgb: live albedo, w: gloss/metallic (0..1)
  misc: vec4f,    // x: phase (0), y: kind (0=solid/liq, 1=vapor, -1=culled), z: heat (0..1), w: liqMix (0..1)
};

struct GiSurfel {
  p_r: vec4f,     // xyz: pos, w: radius (<=0 inactive)
  n_em: vec4f,    // xyz: unit normal, w: emissive boost
  alb_m: vec4f,   // rgb: albedo, w: isDynamic (0=chamber, 1=matter)
};

struct BvhTri {
  v0_nx: vec4f,
  e1_ny: vec4f,
  e2_nz: vec4f,
  col_fl: vec4f,  // rgb: color, w: flags (0=chamber, 1=dynamic matter)
};

struct BvhNode {
  bmin: vec3f,
  leftOrFirst: u32,
  bmax: vec3f,
  count: u32,
};

struct SimU {
  p0: vec4f, // x: nPkts, y: dt, z: time, w: phaseId (0=solid,1=shatter,2=melt,3=vapor)
  p1: vec4f, // x: meltBlend (0..1), y: vaporBlend (0..1), z: shatterAge, w: splashPhase
  p2: vec4f, // x: H, y: invH, z: rho0, w: kPress
  p3: vec4f, // x: kNear, y: kCoh, z: visc, w: gravity
  p4: vec4f, // x: reformBlend (0..1), y: heatGlobal, z: stSolid, w: stLiq
  p5: vec4f, // xyz: gridInv (32/5.6, 16/4.2, 32/5.6), w: pad
};

fn hash11(uIn: u32) -> f32 {
  var x = uIn * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn quatRot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quatMul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn gridCoord(p: vec3f) -> vec3i {
  let inv = vec3f(32.0 / 5.6, 16.0 / 4.2, 32.0 / 5.6);
  let c = vec3i(floor((p - CHAMBER_MIN) * inv));
  return clamp(c, vec3i(0), vec3i(GRID_X - 1, GRID_Y - 1, GRID_Z - 1));
}

fn gridIdx(c: vec3i) -> u32 {
  return u32((c.z * GRID_Y + c.y) * GRID_X + c.x);
}

fn skyRadiance(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.1, 1.0);
  let horiz = vec3f(0.82, 0.76, 0.68);
  let zen   = vec3f(0.28, 0.52, 0.90);
  return mix(horiz, zen, pow(max(y, 0.0), 0.55)) * 0.88;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn floorCheckerCol(p: vec3f) -> vec3f {
  let tx = floor(p.x * 1.85);
  let tz = floor(p.z * 1.85);
  let fx = fract(p.x * 1.85);
  let fz = fract(p.z * 1.85);
  let grout = select(0.0, 1.0, fx < 0.035 || fx > 0.965 || fz < 0.035 || fz > 0.965);
  let odd = (i32(tx) + i32(tz)) & 1;
  let tile = select(vec3f(0.145, 0.155, 0.175), vec3f(0.215, 0.225, 0.245), odd != 0);
  return mix(tile, vec3f(0.075, 0.08, 0.09), grout);
}
`;

// ============================================================ 3. Generic Buffer Clear & Reusable 2-Level Prefix Scan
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

// Reusable 2-level exclusive prefix scan for up to 262,144 u32 elements (256 blocks x 1024)
// Writes: offsets[i] = exclusive prefix sum, cursors[i] = exclusive prefix sum, totalBuf[0] = total sum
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
  var v = 0u;
  if (tid < nb) { v = blockSums[tid]; }
  shS[tid] = v;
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
  if (tid < nb) { blockSums[tid] = excl; }
  if (tid == 255u) { blockSums[256u] = shS[255]; } // total sum stored at slot 256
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

// ============================================================ 4. GPU 24-Shard Rigid Body Kinematics + Matter Transform
export const SHADER_SHARD_STEP = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> shardRest: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> shardPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> shardVel: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> shardQuat: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> shardAng: array<vec4f>;

var<workgroup> shShardPos: array<vec4f, 24>;

@compute @workgroup_size(32)
fn csShardStep(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let phase = i32(su.p0.w + 0.5);
  var p = vec3f(0.0);
  var v = vec3f(0.0);
  var q = vec4f(0.0, 0.0, 0.0, 1.0);
  var w = vec3f(0.0);
  var rad = 0.2;

  if (i < 24u) {
    let rest = shardRest[i];
    rad = rest.w;
    if (phase == 0) {
      p = rest.xyz;
    } else {
      let dt = clamp(su.p0.y, 0.001, 0.025);
      p = shardPos[i].xyz;
      v = shardVel[i].xyz;
      q = shardQuat[i];
      w = shardAng[i].xyz;

      // Gravity & gentle air damping
      v.y -= su.p3.w * dt;
      v *= exp(-0.18 * dt);
      w *= exp(-0.35 * dt);

      p += v * dt;

      // Integrate quaternion
      let wLen = length(w);
      if (wLen > 1e-4) {
        let ha = 0.5 * wLen * dt;
        let ax = w / wLen;
        let dq = vec4f(ax * sin(ha), cos(ha));
        q = normalize(quatMul(dq, q));
      }

      // Floor collision with bounce & rolling torque
      let floorY = rad * 0.72;
      if (p.y < floorY) {
        p.y = floorY;
        if (v.y < -0.15) {
          v.y = -v.y * 0.42;
          v.x *= 0.80;
          v.z *= 0.80;
          w = mix(w, vec3f(v.z, 0.0, -v.x) / max(rad, 0.15), 0.35);
        } else {
          v.y = 0.0;
          v.x *= 0.88;
          v.z *= 0.88;
          w *= 0.86;
        }
      }

      // Chamber wall collisions
      let limX = 2.66 - rad * 0.65;
      let limZ = 2.66 - rad * 0.65;
      if (p.x < -limX) { p.x = -limX; v.x = abs(v.x) * 0.52; w.z -= v.y * 0.4; }
      if (p.x >  limX) { p.x =  limX; v.x = -abs(v.x) * 0.52; w.z += v.y * 0.4; }
      if (p.z < -limZ) { p.z = -limZ; v.z = abs(v.z) * 0.52; w.x += v.y * 0.4; }
      if (p.z >  limZ) { p.z =  limZ; v.z = -abs(v.z) * 0.52; w.x -= v.y * 0.4; }
      if (p.y > 3.95 - rad) { p.y = 3.95 - rad; v.y = -abs(v.y) * 0.4; }
    }
    shShardPos[i] = vec4f(p, rad);
  }
  workgroupBarrier();

  if (i >= 24u) { return; }
  if (phase == 0) {
    shardPos[i] = vec4f(p, rad);
    shardVel[i] = vec4f(0.0);
    shardQuat[i] = vec4f(0.0, 0.0, 0.0, 1.0);
    shardAng[i] = vec4f(0.0);
    return;
  }

  // Pairwise soft shard-shard repulsion using synchronized workgroup snapshot (zero data race)
  for (var j = 0u; j < 24u; j++) {
    if (j == i) { continue; }
    let op = shShardPos[j];
    let diff = p - op.xyz;
    let dist = length(diff);
    let minD = (rad + op.w) * 0.78;
    if (dist > 1e-4 && dist < minD) {
      let n = diff / dist;
      let pen = (minD - dist);
      p += n * (pen * 0.32);
      let vn = dot(v, n);
      if (vn < 0.0) { v -= n * (vn * 0.72); }
    }
  }

  shardPos[i] = vec4f(p, rad);
  shardVel[i] = vec4f(v, su.p4.y);
  shardQuat[i] = q;
  shardAng[i] = vec4f(w, 0.0);
}
`;

// Transforms all 65,536 packets in Solid (phase 0), Shatter (phase 1), or Vapor (phase 3)
export const SHADER_MATTER_KINEMATIC = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> restPkts: array<RestPkt>;
@group(0) @binding(2) var<storage, read> shardRest: array<vec4f>;
@group(0) @binding(3) var<storage, read> shardPos: array<vec4f>;
@group(0) @binding(4) var<storage, read> shardQuat: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> livePkts: array<MatterPkt>;
@group(0) @binding(6) var<storage, read_write> velRho: array<vec4f>;

@compute @workgroup_size(64)
fn csMatterKinematic(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (i >= nPkts) { return; }

  let rp = restPkts[i];
  let pack = u32(rp.col_mat.w + 0.5);
  let sid = min(pack & 63u, 23u);
  let matKind = pack >> 6u;
  let isInterior = rp.tan_in.w > 0.5;
  let phase = i32(su.p0.w + 0.5);
  let reform = su.p4.x;
  let baseGloss = select(0.28, 0.88, matKind == 2u);

  if (phase == 0) {
    // Solid rest monument (or smooth reform back to rest monument)
    var p = rp.p_st.xyz;
    var n = normalize(rp.n_sn.xyz);
    var col = rp.col_mat.rgb;
    var st = rp.p_st.w;
    var sn = rp.n_sn.w;
    var kind = select(0.0, -1.0, isInterior);
    var gloss = baseGloss;
    if (reform > 0.001) {
      let cur = livePkts[i];
      p = mix(cur.p_st.xyz, p, clamp(reform, 0.0, 1.0));
      let nMix = mix(cur.n_sn.xyz, n, clamp(reform, 0.0, 1.0));
      n = select(n, normalize(nMix), length(nMix) > 1e-4);
      st = mix(cur.p_st.w, st, clamp(reform, 0.0, 1.0));
      kind = select(0.0, -1.0, isInterior && reform > 0.75);
    }
    livePkts[i] = MatterPkt(
      vec4f(p, st),
      vec4f(n, sn),
      vec4f(col, gloss),
      vec4f(0.0, kind, 0.0, 0.0)
    );
    velRho[i] = vec4f(0.0, 0.0, 0.0, 1.0);
    return;
  }

  if (phase == 1) {
    // Shatter: 100% of 65,536 packets + normals transformed by 24 live rigid shards
    let sRest = shardRest[sid].xyz;
    let sPos = shardPos[sid].xyz;
    let sQuat = shardQuat[sid];
    let localP = rp.p_st.xyz - sRest;
    var wp = sPos + quatRot(sQuat, localP);
    let wn = normalize(quatRot(sQuat, rp.n_sn.xyz));
    // Clamp slightly above floor so individual corners never clip under floor
    wp.y = max(wp.y, 0.014);
    let prevP = livePkts[i].p_st.xyz;
    let dt = max(su.p0.y, 0.004);
    let vEst = clamp((wp - prevP) / dt, vec3f(-9.0), vec3f(9.0));
    let heat = su.p4.y;
    let glowCol = mix(rp.col_mat.rgb, vec3f(1.0, 0.62, 0.18), heat * 0.35);
    livePkts[i] = MatterPkt(
      vec4f(wp, rp.p_st.w * 1.06),
      vec4f(wn, rp.n_sn.w * 1.1),
      vec4f(glowCol, baseGloss),
      vec4f(0.0, 0.0, heat, 0.0)
    );
    velRho[i] = vec4f(vEst, 1.0);
    return;
  }

  if (phase == 3) {
    // Vapor / Mist: buoyant convective curl-noise rising plumes illuminated by live multi-bounce GI
    let dt = clamp(su.p0.y, 0.001, 0.025);
    let t = su.p0.z;
    var cur = livePkts[i];
    var p = cur.p_st.xyz;
    var v = velRho[i].xyz;
    let h1 = hash11(i * 17u + 3u);
    let h2 = hash11(i * 53u + 11u);
    let h3 = hash11(i * 97u + 29u);

    // Swirling buoyant plume velocity field (tall sculpted thermal column rising toward skylight!)
    let rad = length(p.xz);
    let swirl = vec3f(-p.z, 0.0, p.x) * (0.75 / max(rad, 0.30));
    let pullIn = vec3f(-p.x, 0.0, -p.z) * (0.18 * smoothstep(1.1, 2.2, rad));
    let curl = vec3f(
      sin(p.y * 2.0 + t * 1.7 + p.z * 1.5 + h1 * 6.28),
      0.75 + 0.45 * sin(p.x * 1.8 - t * 1.2 + h2 * 6.28),
      cos(p.y * 1.9 - t * 1.5 + p.x * 1.5 + h3 * 6.28)
    );
    let targetV = vec3f(0.0, 0.92 + 0.65 * h1, 0.0) + swirl * 0.55 + pullIn + curl * 0.55;
    v = mix(v, targetV, clamp(dt * 2.6, 0.0, 1.0));
    p += v * dt;

    // Recycle near skylight ceiling back into the heated pool center so plumes continuously billow
    if (p.y > 3.95 || length(p.xz) > 2.35) {
      let ang = hash11(i * 31u + u32(t * 30.0)) * 6.2831853;
      let rr = sqrt(hash11(i * 71u + u32(t * 30.0))) * 1.25;
      p = vec3f(cos(ang) * rr, 0.05 + h2 * 0.22, sin(ang) * rr);
      v = vec3f(0.0, 0.75 + 0.55 * h3, 0.0);
    }
    p.x = clamp(p.x, -2.35, 2.35);
    p.z = clamp(p.z, -2.35, 2.35);
    p.y = max(p.y, 0.03);

    // Activate 1/6 as sculpted translucent volumetric mist plumes (~10,922 plumes) + small glowing embers near floor
    let isMist = (i % 6u) == 0u;
    let isPoolDrop = ((i % 12u) == 1u) && (p.y < 0.28);
    var kind = -1.0;
    var st = 0.024;
    var sn = 0.012;
    var col = rp.col_mat.rgb;
    if (isMist) {
      kind = 1.0;
      let hFrac = clamp(p.y / 3.8, 0.0, 1.0);
      st = mix(0.105, 0.195, hFrac);
      sn = mix(0.115, 0.036, hFrac) * (1.0 - smoothstep(0.80, 1.0, hFrac));
      // Warm golden-amber near heated base, airy tinted steam catching red/teal wall GI higher up
      col = mix(mix(rp.col_mat.rgb, vec3f(0.98, 0.70, 0.28), 0.55), vec3f(0.88, 0.87, 0.85), hFrac * 0.60);
    } else if (isPoolDrop) {
      kind = 0.0;
      st = 0.022;
      sn = 0.012;
      col = mix(rp.col_mat.rgb, vec3f(1.0, 0.76, 0.26), 0.65);
    }

    livePkts[i] = MatterPkt(
      vec4f(p, st),
      vec4f(normalize(vec3f(v.x, max(v.y, 0.2), v.z)), sn),
      vec4f(col, 0.85),
      vec4f(0.0, kind, 0.95, 0.6)
    );
    velRho[i] = vec4f(v, 0.4);
  }
}
`;

// ============================================================ 5. Live GPU SPH/PBF Fluid Sim (32x16x32 Hash Grid)
// Pass 5a: Predict positions & count particles per 32x16x32 hash cell (4 storage buffers)
export const SHADER_FLUID_COUNT = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> livePkts: array<MatterPkt>;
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
  let t = su.p0.z;
  var p = livePkts[i].p_st.xyz;
  var v = velRho[i].xyz;

  // Gravity + gentle wave-slosh & cohesive basin swirl so molten pool undulates, merges & splits droplets dynamically!
  v.y -= su.p3.w * dt;
  let slosh = sin(su.p1.w);
  let wavePulse = max(0.0, sin(su.p1.w * 1.4 - 0.5));
  let rXZ = length(p.xz);
  // Subtle basin pull near outer floor keeps molten pool lush, thick & centered instead of a thin flat sheet
  if (rXZ > 1.35) {
    let inward = (rXZ - 1.35) * 2.8;
    v.x -= (p.x / rXZ) * inward * dt;
    v.z -= (p.z / rXZ) * inward * dt;
  }
  if (p.y < 0.75) {
    v.x += slosh * 1.45 * dt;
    v.z += cos(su.p1.w * 0.73) * 0.85 * dt;
    if (wavePulse > 0.70 && rXZ < 0.82) {
      let boost = (wavePulse - 0.70) * 18.0 * (1.0 - rXZ / 0.82);
      v.y += boost * dt;
      v.x += (p.x / max(rXZ, 0.08)) * boost * 0.32 * dt;
      v.z += (p.z / max(rXZ, 0.08)) * boost * 0.32 * dt;
    }
  }
  v *= exp(-0.85 * dt);
  v = clamp(v, vec3f(-5.0), vec3f(5.0));
  p += v * dt;

  // Soft chamber containment before grid binning
  p.x = clamp(p.x, -2.58, 2.58);
  p.z = clamp(p.z, -2.58, 2.58);
  p.y = clamp(p.y, 0.025, 3.85);

  velRho[i] = vec4f(v, velRho[i].w);
  posPred[i] = vec4f(p, 0.0);
  let cid = gridIdx(gridCoord(p));
  partCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}
`;

// Pass 5b: Scatter particles into cell-contiguous sorted arrays (7 storage buffers)
export const SHADER_FLUID_BIN = COMMON_WGSL + /* wgsl */`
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

// Pass 5c: Double-density relaxation (Clavet 2005) + density-gradient normal estimation (4 storage buffers)
export const SHADER_FLUID_DENSITY = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> cells: array<vec2u>;
@group(0) @binding(2) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sortedDens: array<vec4f>; // x: rho, y: rhoNear, z: press, w: pressNear
@group(0) @binding(4) var<storage, read_write> sortedGrad: array<vec4f>; // xyz: outward normal grad, w: gradMag

@compute @workgroup_size(64)
fn csFluidDensity(@builtin(global_invocation_id) id: vec3u) {
  let si = id.x;
  let nPkts = u32(su.p0.x + 0.5);
  if (si >= nPkts) { return; }
  let pi = sortedPos[si].xyz;
  let H = su.p2.x;
  let invH = su.p2.y;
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
        // O(1)-bounded strided sampling keeps worst-case dense floor pooling fast & stable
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
            if (r > 1e-4) {
              // Density gradient points inward toward neighbors; outward normal is along (pi - pj)
              grad += (d / r) * (q2 * wScale);
            }
          }
        }
      }
    }
  }

  let press = clamp(su.p2.w * (rho - su.p2.z), -3.5, 45.0);
  let pressN = min(su.p3.x * rhoN, 55.0);
  sortedDens[si] = vec4f(rho, rhoN, press, pressN);
  sortedGrad[si] = vec4f(grad, length(grad));
}
`;

// Pass 5d: SPH pressure + cohesion/surface tension + XSPH viscosity + live wave-packet surface update (8 storage buffers)
export const SHADER_FLUID_INTEGRATE = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> cells: array<vec2u>;
@group(0) @binding(2) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> sortedVel: array<vec4f>;
@group(0) @binding(4) var<storage, read> sortedDens: array<vec4f>;
@group(0) @binding(5) var<storage, read> sortedGrad: array<vec4f>;
@group(0) @binding(6) var<storage, read> sortedIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> livePkts: array<MatterPkt>;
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
  let H = su.p2.x;
  let invH = su.p2.y;
  let H2 = H * H;
  let cc = gridCoord(pi);

  var disp = vec3f(0.0);
  var viscAcc = vec3f(0.0);
  var wVisc = 0.0;
  var smoothN = gi.xyz;
  var wN = max(gi.w, 1e-4);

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
            // Repulsive pressure (+dir) and medium-range surface-tension cohesion (-dir)
            let fPress = (pAvg * q + pnAvg * q2) * dt * dt * wScale;
            let fCoh = su.p3.y * (q * (1.0 - q)) * dt * dt * wScale;
            disp += dir * clamp(fPress - fCoh, -0.008, 0.012);
            // Normalized XSPH viscosity (unconditionally stable!)
            let wv = q2 * wScale;
            viscAcc += (sortedVel[j].xyz - vi) * wv;
            wVisc += wv;
            // Bilateral normal smoothing over neighbors
            let gn = sortedGrad[j];
            if (gn.w > 0.05) {
              smoothN += gn.xyz * wv;
              wN += wv * gn.w;
            }
          }
        }
      }
    }
  }

  disp = clamp(disp, vec3f(-0.024), vec3f(0.024));
  var pNew = pi + disp;
  let viscDelta = select(vec3f(0.0), (viscAcc / max(wVisc, 1.0)) * clamp(su.p3.z, 0.0, 0.35), wVisc > 1e-4);
  var vNew = (vi + (disp / dt) * 0.60 + viscDelta) * exp(-0.9 * dt);

  // Chamber floor & wall collisions with calm energy damping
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

  // Reconstruct continuous liquid normal & widened wave-packet footprint (st)
  var cur = livePkts[origIdx];
  var nTarget = cur.n_sn.xyz;
  let snLen = length(smoothN);
  if (snLen > 0.08) {
    nTarget = smoothN / snLen;
  } else if (pNew.y < 0.14) {
    nTarget = vec3f(0.0, 1.0, 0.0);
  }
  // Gently bias top pool surface upward when near floor so reflections stay calm & glossy
  if (pNew.y < 0.08) {
    let nB = mix(nTarget, vec3f(0.0, 1.0, 0.0), 0.35);
    nTarget = select(vec3f(0.0, 1.0, 0.0), normalize(nB), length(nB) > 1e-4);
  }
  let nMix = mix(cur.n_sn.xyz, nTarget, 0.42);
  let nFinal = select(nTarget, normalize(nMix), length(nMix) > 1e-4);

  // Packets dynamically widen st by local density so liquid seamlessly merges into a continuous pool & splits cleanly into drops
  let densNorm = clamp(di.x / max(su.p2.z, 1.0), 0.0, 1.8);
  let stLiq = mix(su.p4.w * 0.82, su.p4.w * 1.24, clamp(densNorm * 0.75, 0.0, 1.0));
  let snLiq = stLiq * 0.42;

  // Conservative deep interior culling so zero surface holes ever appear on the liquid pool!
  let isDeepCore = (di.x > su.p2.z * 2.25) && (gi.w < 0.18) && (pNew.y > 0.14);
  let kind = select(0.0, -1.0, isDeepCore);

  // Subtle molten shimmer color blend (preserve marble/terracotta/gold marbling as it swirls!)
  let liqMix = su.p1.x;
  let heat = su.p4.y;
  livePkts[origIdx] = MatterPkt(
    vec4f(pNew, stLiq),
    vec4f(nFinal, snLiq),
    vec4f(cur.col_mat.rgb, mix(cur.col_mat.w, 0.92, liqMix)),
    vec4f(0.0, kind, heat, liqMix)
  );
  velRho[origIdx] = vec4f(vNew, di.x);
}
`;

// ============================================================ 6. Live Multi-Bounce 32x16x32 Surfel GI
// 2,048 static chamber surfels + 4,096 live dynamic matter surfels (stride 16 over 65,536 packets) = 6,144 surfels
export const SHADER_SURFEL_UPDATE = COMMON_WGSL + /* wgsl */`
struct SurfU { nChamber: u32, nDyn: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var<uniform> su: SurfU;
@group(0) @binding(1) var<storage, read> chamberSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> livePkts: array<MatterPkt>;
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
    let alive = pk.misc.y > -0.5;
    let heat = pk.misc.z;
    // Molten golden/terracotta matter emits warm thermal glow so it visibly bounces gold light onto chamber walls!
    let goldness = clamp(pk.col_mat.r * 0.9 + pk.col_mat.g * 0.5 - pk.col_mat.b * 0.8, 0.0, 1.0);
    let em = heat * (0.45 + 1.35 * goldness) * select(0.55, 1.0, pk.misc.y < 0.5);
    let rad = select(0.0, clamp(pk.p_st.w * 2.6, 0.095, 0.24), alive);
    sf = GiSurfel(
      vec4f(pk.p_st.xyz, rad),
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

const GI_UNIFORM_WGSL = /* wgsl */`
struct GiU {
  info: vec4f,       // x: nSurfels, y: frameIdx, z: giAlpha, w: shadowOn
  sunDir_int: vec4f, // xyz: unit dir to sun, w: sun intensity
  sunCol_bias: vec4f,// rgb: sun color, w: shadow bias
  shOrigin: vec4f,   // xyz: ortho center, w: halfExtent
  shRight: vec4f,    // xyz: right, w: depthRange
  shUp: vec4f,       // xyz: up, w: pad
  shFwd: vec4f,      // xyz: forward, w: pad
  lanPos_int: vec4f, // xyz: swinging lantern pos, w: lantern intensity
  lanCol_att: vec4f, // rgb: lantern color, w: attenuation
};

fn giSunShadow(p: vec3f, n: vec3f, gu: GiU, shTex: texture_depth_2d, shSmp: sampler_comparison) -> f32 {
  if (gu.info.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.035) - gu.shOrigin.xyz;
  let sx = dot(rel, gu.shRight.xyz) / gu.shOrigin.w;
  let sy = dot(rel, gu.shUp.xyz) / gu.shOrigin.w;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shTex, shSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn giLanternAt(p: vec3f, n: vec3f, gu: GiU) -> vec3f {
  let toL = gu.lanPos_int.xyz - p;
  let d2 = dot(toL, toL);
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  return gu.lanCol_att.rgb * (gu.lanPos_int.w * ndl / (0.35 + d2 * gu.lanCol_att.w));
}
`;

const PROBE_SAMPLE_WGSL = /* wgsl */`
fn giSampleProbe(p: vec3f, n: vec3f) -> vec3f {
  let inv = vec3f(32.0 / 5.6, 16.0 / 4.2, 32.0 / 5.6);
  let gDim = vec3i(GRID_X, GRID_Y, GRID_Z);
  let uvw = clamp((p - CHAMBER_MIN) * inv - vec3f(0.5), vec3f(0.0), vec3f(gDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), gDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, n.x >= 0.0);
  let fy = select(3u, 2u, n.y >= 0.0);
  let fz = select(5u, 4u, n.z >= 0.0);
  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let cz = select(c0.z, c1.z, dz == 1);
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, dy == 1);
      let cy = select(c0.y, c1.y, dy == 1);
      let row = (cz * GRID_Y + cy) * GRID_X;
      for (var dx = 0; dx < 2; dx++) {
        let w = wy * select(1.0 - f.x, f.x, dx == 1);
        let cx = select(c0.x, c1.x, dx == 1);
        let base = u32(row + cx) * 6u;
        let px = probeGrid[base + fx];
        let py = probeGrid[base + fy];
        let pz = probeGrid[base + fz];
        let val = max(max(px.w, py.w), pz.w);
        if (val > 0.01) {
          acc += w * (px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z);
          wSum += w;
        }
      }
    }
  }
  return acc / max(wSum, 1e-4);
}
`;

// Wave-Packet Multi-Bounce Surfel GI: 32 stratified hemisphere rays/surfel through 32x16x32 Surfel Grid (ZERO BVH!)
// Storage buffers: 5 (liveSurfels, giCells, giCellIdx, giIrradPrev, giIrradOut)
export const SHADER_GI_SURFEL_BOUNCE = COMMON_WGSL + GI_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> liveSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;

var<workgroup> shGi: array<vec3f, 32>;

fn traceSurfelGrid(ro: vec3f, rd: vec3f, tMax: f32) -> vec2f {
  // Returns (bestT, bestIdx as f32; <0 if sky escape)
  let inv = vec3f(32.0 / 5.6, 16.0 / 4.2, 32.0 / 5.6);
  let cellSz = vec3f(5.6 / 32.0, 4.2 / 16.0, 5.6 / 32.0);
  var bestT = tMax;
  var bestIdx = -1.0;

  let p0 = ro;
  var cell = gridCoord(p0);
  let stepI = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let nextBound = CHAMBER_MIN + (vec3f(cell) + vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0))) * cellSz;
  var tNext = (nextBound - p0) * invD;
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
      if (denom > -0.04) { continue; } // front-facing discs only
      let t = dot(sf.p_r.xyz - ro, sn) / denom;
      if (t > 0.04 && t < bestT) {
        let hp = ro + rd * t;
        let d = hp - sf.p_r.xyz;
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
    let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(kn.x) > 0.9);
    let ex = normalize(cross(kn, upRef));
    let ey = cross(kn, ex);

    let frame = u32(gu.info.y + 0.5);
    let h0 = hash11(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hash11(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let sinT = sqrt(u1);
    let cosT = sqrt(max(1.0 - u1, 0.0));
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);

    let hit = traceSurfelGrid(kp + kn * 0.04, dir, 9.5);
    if (hit.y < 0.0) {
      // Check if escaped upward through skylight opening or open front
      contrib = skyRadiance(dir);
    } else {
      let hIdx = u32(hit.y + 0.5);
      let hsf = liveSurfels[hIdx];
      let hp = hsf.p_r.xyz;
      let hn = hsf.n_em.xyz;
      let alb = hsf.alb_m.rgb;
      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * giSunShadow(hp, hn, gu, shadowTex, shadowSmp);
      let dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit) + giLanternAt(hp, hn, gu);
      let prevInd = giIrradPrev[hIdx].rgb;
      let emGlow = alb * hsf.n_em.w * 1.45;
      // Energy-conserving diffuse bounce (spectral radius <= 0.68 -> rich color bleed, zero runaway whiteout)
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
    if (!alive) {
      giIrradOut[i] = vec4f(0.0);
    } else {
      let sampleIrr = (shGi[0] + shGi[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i].rgb;
      giIrradOut[i] = vec4f(mix(prev, sampleIrr, gu.info.z), 1.0);
    }
  }
}
`;

// Bake 6-face directional 32x16x32 irradiance probe grid from lit surfels (5 storage buffers)
export const SHADER_GI_PROBE_BAKE = COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read> liveSurfels: array<GiSurfel>;
@group(0) @binding(1) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(2) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(3) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> probeGrid: array<vec4f>;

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
  let dirs = array<vec3f, 6>(
    vec3f( 1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f( 0.0, 1.0, 0.0), vec3f( 0.0,-1.0, 0.0),
    vec3f( 0.0, 0.0, 1.0), vec3f( 0.0, 0.0,-1.0)
  );

  // Gather from 5x3x5 neighborhood so interior chamber air cells also carry smooth GI for vapor mist!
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
            let lobe = max(dot(sn, dirs[f]), 0.12);
            let w = distW * lobe;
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
      probeGrid[base + f] = vec4f(acc[f] / wgt[f], 1.0);
    } else {
      // Gentle warm-neutral chamber fill fallback for completely empty corners
      probeGrid[base + f] = vec4f(0.18, 0.19, 0.21, 0.2);
    }
  }
}
`;

// ============================================================ 7. Unified 16x16 Depth-Bucketed FP16 Wave-Packet Renderer
const RENDER_UNIFORM_WGSL = /* wgsl */`
struct RenderU {
  vp: mat4x4f,
  camPos: vec4f,     // xyz: cam pos, w: fovTanY
  camRight: vec4f,   // xyz: right, w: aspect
  camUp: vec4f,      // xyz: up, w: time
  camFwd: vec4f,     // xyz: fwd, w: giBoost
  screen: vec4f,     // x: width, y: height, z: tilesX, w: tilesY
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lanPos_int: vec4f,
  lanCol_att: vec4f,
  flags: vec4f,      // x: nPkts, y: shadowOn, z: gbufMode (0=full, 1=writeGbuf), w: splitX
};

struct ProjPkt {
  p_st: vec4f, // xyz: world pos (f32), w: st (f32)
  pk0: vec4u,  // x: f16(nx,ny), y: f16(nz,sn), z: f16(r,g), w: f16(b,gloss)
  pk1: vec4u,  // x: f16(kind,heat), y: f16(liqMix,zView), z: tx0|(tx1<<16), w: ty0|(ty1<<12)|(bucket<<24)|(valid<<28)
};

fn pbrShade(
  wp: vec3f, n: vec3f, viewD: vec3f, alb: vec3f, gloss: f32, liqMix: f32, heat: f32,
  ru: RenderU, gi: vec3f, sunSh: f32
) -> vec3f {
  let sDir = ru.sunDir_int.xyz;
  let ndl = max(dot(n, sDir), 0.0);
  let ndv = max(dot(n, viewD), 0.02);

  // Swinging overhead lantern
  let toL = ru.lanPos_int.xyz - wp;
  let d2 = dot(toL, toL);
  let lDir = toL / sqrt(max(d2, 0.04));
  let lNdl = max(dot(n, lDir), 0.0);
  let lIrr = ru.lanCol_att.rgb * (ru.lanPos_int.w / (0.35 + d2 * ru.lanCol_att.w));

  let rough = clamp(mix(0.55 - gloss * 0.32, 0.09, liqMix), 0.07, 0.85);
  let f0 = mix(vec3f(0.04), alb, gloss * 0.72);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 5.0);

  // GGX specular for sun + lantern
  let a2 = rough * rough * rough * rough;
  let hSun = normalize(sDir + viewD);
  let ndhS = max(dot(n, hSun), 0.0);
  let denS = ndhS * ndhS * (a2 - 1.0) + 1.0;
  let specS = (a2 / (3.14159 * denS * denS + 1e-4)) * fres * ndl * sunSh;

  let hLan = normalize(lDir + viewD);
  let ndhL = max(dot(n, hLan), 0.0);
  let denL = ndhL * ndhL * (a2 - 1.0) + 1.0;
  let specL = (a2 / (3.14159 * denL * denL + 1e-4)) * fres * lNdl;

  // Reflections of chamber walls + skylight in glossy / liquid surfaces
  let rDir = reflect(-viewD, n);
  var envCol = mix(vec3f(0.24, 0.24, 0.27), skyRadiance(rDir), smoothstep(0.15, 0.75, rDir.y));
  envCol = mix(envCol, vec3f(0.75, 0.14, 0.12), smoothstep(0.35, 0.9, -rDir.x) * 0.65);
  envCol = mix(envCol, vec3f(0.10, 0.62, 0.60), smoothstep(0.35, 0.9,  rDir.x) * 0.65);

  let diff = alb * (1.0 - gloss * 0.42);
  let direct = diff * (ru.sunCol_bias.rgb * (ru.sunDir_int.w * ndl * sunSh) + lIrr * lNdl)
             + ru.sunCol_bias.rgb * (ru.sunDir_int.w * specS * 0.45)
             + lIrr * (specL * 0.40);
  let indirect = diff * (gi * ru.camFwd.w) + envCol * fres * (0.28 + 0.85 * liqMix);
  // Subtle molten translucent internal glow on gold/hot liquid
  let goldness = clamp(alb.r * 0.9 + alb.g * 0.4 - alb.b * 0.8, 0.0, 1.0);
  let subGlow = alb * (heat * liqMix * (0.14 + 0.32 * goldness) * (0.4 + 0.6 * pow(1.0 - ndv, 2.0)));
  return direct + indirect + subGlow;
}

fn sunShadowPCF(wp: vec3f, n: vec3f, ru: RenderU, shTex: texture_depth_2d, shSmp: sampler_comparison) -> f32 {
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
`;

// Hardware 1024^2 wave-packet disc sun shadow map (ZERO triangles for dynamic matter!)
export const SHADER_PKT_SHADOW = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<MatterPkt>;

struct PktShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) @interpolate(flat) alpha: f32,
};

@vertex
fn vsPktShadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> PktShOut {
  var o: PktShOut;
  let pk = livePkts[iid];
  let kind = pk.misc.y;
  if (kind < -0.5) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    o.local = vec2f(0.0);
    o.alpha = 0.0;
    return o;
  }
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0,  1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid];
  // Vapor casts soft sparse shadow discs
  let rScale = select(1.45, 0.55, kind > 0.5);
  let rad = pk.p_st.w * rScale;
  let wp = pk.p_st.xyz + ru.shRight.xyz * (c.x * rad) + ru.shUp.xyz * (c.y * rad);
  let rel = wp - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  o.pos = vec4f(sx, sy, sz, 1.0);
  o.local = c;
  o.alpha = select(1.0, pk.n_sn.w * 2.5, kind > 0.5);
  return o;
}

@fragment
fn fsPktShadow(inp: PktShOut) {
  let r2 = dot(inp.local, inp.local);
  if (r2 > 1.0 || inp.alpha < 0.25) { discard; }
}
`;

// Project 65,536 live wave packets to 16x16 screen tiles x 8 depth buckets (FP16 packed ProjPkt)
// Storage buffers: 3 (livePkts, projPkts, tileCounts)
export const SHADER_PKT_PROJECT = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<MatterPkt>;
@group(0) @binding(2) var<storage, read_write> projPkts: array<ProjPkt>;
@group(0) @binding(3) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csPktProject(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }

  let pk = livePkts[i];
  let kind = pk.misc.y;
  if (kind < -0.5) {
    projPkts[i].pk1.w = 0u;
    return;
  }

  let wp = pk.p_st.xyz;
  let rel = wp - ru.camPos.xyz;
  let zView = dot(rel, ru.camFwd.xyz);
  if (zView < 0.22 || zView > 18.0) {
    projPkts[i].pk1.w = 0u;
    return;
  }
  // Backface-cull opaque packets facing strongly away from camera (keeps silhouettes solid & halves tile load!)
  if (kind < 0.5) {
    let viewD = -normalize(rel);
    let cullDot = select(-0.34, -0.58, pk.misc.w > 0.5);
    if (dot(pk.n_sn.xyz, viewD) < cullDot) {
      projPkts[i].pk1.w = 0u;
      return;
    }
  }

  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let xNdc = dot(rel, ru.camRight.xyz) / (zView * tanX);
  let yNdc = dot(rel, ru.camUp.xyz) / (zView * tanY);

  let rWorld = pk.p_st.w * select(2.35, 1.85, kind > 0.5);
  let rx = rWorld / (zView * tanX);
  let ry = rWorld / (zView * tanY);

  if (xNdc + rx < -1.0 || xNdc - rx > 1.0 || yNdc + ry < -1.0 || yNdc - ry > 1.0) {
    projPkts[i].pk1.w = 0u;
    return;
  }

  let W = ru.screen.x;
  let H = ru.screen.y;
  let tilesX = i32(ru.screen.z + 0.5);
  let tilesY = i32(ru.screen.w + 0.5);

  let px0 = (xNdc - rx) * 0.5 + 0.5;
  let px1 = (xNdc + rx) * 0.5 + 0.5;
  let py0 = 0.5 - (yNdc + ry) * 0.5;
  let py1 = 0.5 - (yNdc - ry) * 0.5;

  var tx0 = clamp(i32(floor(px0 * W / 16.0)), 0, tilesX - 1);
  var tx1 = clamp(i32(floor(px1 * W / 16.0)), 0, tilesX - 1);
  var ty0 = clamp(i32(floor(py0 * H / 16.0)), 0, tilesY - 1);
  var ty1 = clamp(i32(floor(py1 * H / 16.0)), 0, tilesY - 1);

  // Guard against extreme close-up tile explosion (cap to 7x7 tiles)
  if (tx1 - tx0 > 6) { let m = (tx0 + tx1) >> 1; tx0 = max(m - 3, 0); tx1 = min(m + 3, tilesX - 1); }
  if (ty1 - ty0 > 6) { let m = (ty0 + ty1) >> 1; ty0 = max(m - 3, 0); ty1 = min(m + 3, tilesY - 1); }

  // 8 coarse front-to-back depth buckets spanning z in [0.4, 10.4]
  let bucket = clamp(u32(floor((zView - 0.4) * (8.0 / 10.0))), 0u, 7u);

  var pp: ProjPkt;
  pp.p_st = pk.p_st;
  pp.pk0 = vec4u(
    pack2x16float(pk.n_sn.xy),
    pack2x16float(pk.n_sn.zw),
    pack2x16float(pk.col_mat.rg),
    pack2x16float(vec2f(pk.col_mat.b, pk.col_mat.w))
  );
  pp.pk1 = vec4u(
    pack2x16float(vec2f(kind, pk.misc.z)),
    pack2x16float(vec2f(pk.misc.w, zView)),
    u32(tx0) | (u32(tx1) << 16u),
    u32(ty0) | (u32(ty1) << 12u) | (bucket << 24u) | (1u << 28u)
  );
  projPkts[i] = pp;

  for (var ty = ty0; ty <= ty1; ty++) {
    let rowBase = u32(ty * tilesX);
    for (var tx = tx0; tx <= tx1; tx++) {
      let tb = (rowBase + u32(tx)) * 8u + bucket;
      atomicAdd(&tileCounts[tb], 1u);
    }
  }
}
`;

// Bin projected packets into tile x depth-bucket lists (3 storage buffers)
export const SHADER_PKT_BIN = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read_write> tileCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileIndices: array<u32>;

@compute @workgroup_size(64)
fn csPktBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }
  let w = projPkts[i].pk1.w;
  if ((w >> 28u) == 0u) { return; }

  let zPack = projPkts[i].pk1.z;
  let tx0 = i32(zPack & 0xffffu);
  let tx1 = i32(zPack >> 16u);
  let ty0 = i32(w & 0xfffu);
  let ty1 = i32((w >> 12u) & 0xfffu);
  let bucket = (w >> 24u) & 7u;
  let tilesX = i32(ru.screen.z + 0.5);
  let maxRefs = arrayLength(&tileIndices);

  for (var ty = ty0; ty <= ty1; ty++) {
    let rowBase = u32(ty * tilesX);
    for (var tx = tx0; tx <= tx1; tx++) {
      let tb = (rowBase + u32(tx)) * 8u + bucket;
      let dst = atomicAdd(&tileCursors[tb], 1u);
      if (dst < maxRefs) { tileIndices[dst] = i; }
    }
  }
}
`;

// Unified 16x16 Tile-Binned FP16 Wave-Packet Resolver (Complex Phase Interference + Liquid Fresnel + Volumetric Vapor + Chamber + GI)
// Storage buffers: 5 (projPkts, tileCells, tileIndices, probeGrid, gbufOut) + 1 storage texture + shadowTex/smp
export const SHADER_PKT_RESOLVE = COMMON_WGSL + GI_UNIFORM_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read> tileCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> tileIndices: array<u32>;
@group(0) @binding(4) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var<storage, read_write> gbufOut: array<vec4f>;
` + PROBE_SAMPLE_WGSL + /* wgsl */`

struct ChamberHit {
  t: f32,
  n: vec3f,
  alb: vec3f,
  gloss: f32,
  isSky: u32,
};

fn intersectChamber(ro: vec3f, rd: vec3f) -> ChamberHit {
  var res = ChamberHit(1e9, vec3f(0.0, 1.0, 0.0), vec3f(0.1), 0.0, 1u);
  // Floor y = 0.0
  if (rd.y < -1e-5) {
    let t = (0.0 - ro.y) / rd.y;
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (abs(p.x) <= 2.81 && abs(p.z) <= 2.81) {
        res = ChamberHit(t, vec3f(0.0, 1.0, 0.0), floorCheckerCol(p), 0.35, 0u);
      }
    }
  }
  // Ceiling y = 4.2 with central skylight cutout |x| < 1.35, |z| < 1.35
  if (rd.y > 1e-5) {
    let t = (4.2 - ro.y) / rd.y;
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (abs(p.x) <= 2.81 && abs(p.z) <= 2.81) {
        if (abs(p.x) < 1.35 && abs(p.z) < 1.35) {
          res = ChamberHit(t, vec3f(0.0, -1.0, 0.0), skyRadiance(rd), 0.0, 1u);
        } else {
          // Subtle travertine coffer ribs
          let trim = select(0.0, 1.0, abs(p.x) < 1.48 && abs(p.z) < 1.48);
          let cCol = mix(vec3f(0.76, 0.72, 0.65), vec3f(0.55, 0.50, 0.44), trim);
          res = ChamberHit(t, vec3f(0.0, -1.0, 0.0), cCol, 0.05, 0u);
        }
      }
    }
  }
  // Left wall x = -2.8 (vivid crimson red)
  if (rd.x < -1e-5) {
    let t = (-2.8 - ro.x) / rd.x;
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.z) <= 2.81) {
        let dado = select(0.0, 1.0, p.y < 0.42);
        let col = mix(vec3f(0.84, 0.16, 0.14), vec3f(0.28, 0.12, 0.12), dado);
        res = ChamberHit(t, vec3f(1.0, 0.0, 0.0), col, 0.08, 0u);
      }
    }
  }
  // Right wall x = +2.8 (vivid Mediterranean teal)
  if (rd.x > 1e-5) {
    let t = (2.8 - ro.x) / rd.x;
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.z) <= 2.81) {
        let dado = select(0.0, 1.0, p.y < 0.42);
        let col = mix(vec3f(0.10, 0.68, 0.66), vec3f(0.10, 0.26, 0.27), dado);
        res = ChamberHit(t, vec3f(-1.0, 0.0, 0.0), col, 0.08, 0u);
      }
    }
  }
  // Back wall z = -2.8 (warm limestone with subtle architectural arch relief)
  if (rd.z < -1e-5) {
    let t = (-2.8 - ro.z) / rd.z;
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (p.y >= -0.01 && p.y <= 4.21 && abs(p.x) <= 2.81) {
        let archBand = smoothstep(0.05, 0.0, abs(length(vec2f(p.x, p.y - 2.05)) - 1.85));
        let dado = select(0.0, 1.0, p.y < 0.42);
        var col = mix(vec3f(0.76, 0.72, 0.66), vec3f(0.64, 0.60, 0.55), archBand * 0.5);
        col = mix(col, vec3f(0.24, 0.23, 0.22), dado);
        res = ChamberHit(t, vec3f(0.0, 0.0, 1.0), col, 0.06, 0u);
      }
    }
  }
  return res;
}

@compute @workgroup_size(16, 16)
fn csPktResolve(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let px = (f32(gid.x) + 0.5) / f32(W);
  let py = (f32(gid.y) + 0.5) / f32(H);
  let nx = px * 2.0 - 1.0;
  let ny = 1.0 - py * 2.0;

  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (nx * tanX) + ru.camUp.xyz * (ny * tanY));

  let ch = intersectChamber(ro, rd);
  var tFront = ch.t;
  var hasSurf = false;

  // Resonant wave-packet front-surface complex interference accumulators
  var reAcc = 0.0;
  var imAcc = 0.0;
  var wAcc = 0.0;
  var kAcc = 0.0;
  var snAcc = 0.0;
  var nAcc = vec3f(0.0);
  var cAcc = vec3f(0.0);
  var gAcc = 0.0;
  var hAcc = 0.0;
  var lAcc = 0.0;

  // Volumetric vapor mist front-to-back accumulators
  var mistCol = vec3f(0.0);
  var mistTrans = 1.0;

  let tilesX = u32(ru.screen.z + 0.5);
  let tileId = wid.y * tilesX + wid.x;
  let bucketSpan = 10.0 / 8.0;

  for (var b = 0u; b < 8u; b++) {
    let bucketZMin = 0.4 + f32(b) * bucketSpan;
    // Depth-bucketed early exit once opaque front surface is locked!
    if (hasSurf && wAcc > 0.32 && bucketZMin > tFront + 0.16) { break; }

    let cell = tileCells[tileId * 8u + b];
    let cnt = min(cell.y, 768u);
    let end = min(cell.x + cnt, arrayLength(&tileIndices));

    for (var k = cell.x; k < end; k++) {
      let pidx = tileIndices[k];
      let pp = projPkts[pidx];
      let u0 = unpack2x16float(pp.pk0.x);
      let u1 = unpack2x16float(pp.pk0.y);
      let u4 = unpack2x16float(pp.pk1.x);
      let kind = u4.x;
      let wp = pp.p_st.xyz;
      let st = pp.p_st.w;

      if (kind > 0.5) {
        // Volumetric vapor/mist wave packet (soft Gaussian scattering with live multi-bounce GI)
        let toP = wp - ro;
        let tHit = dot(toP, rd);
        if (tHit > 0.15 && tHit < tFront && mistTrans > 0.08) {
          let perp = toP - rd * tHit;
          let r2 = dot(perp, perp);
          let invSt2 = 1.0 / max(st * st, 1e-4);
          let q2 = r2 * invSt2;
          if (q2 < 3.4) {
            let g = exp(-0.5 * q2);
            let a = clamp(g * u1.y * 0.24, 0.0, 0.16);
            if (a > 0.003) {
              let u2 = unpack2x16float(pp.pk0.z);
              let u3 = unpack2x16float(pp.pk0.w);
              let mAlb = vec3f(u2.x, u2.y, u3.x);
              let hp = ro + rd * tHit;
              let sh = sunShadowPCF(hp, vec3f(0.0, 1.0, 0.0), ru, shadowTex, shadowSmp);
              let mGi = giSampleProbe(hp, vec3f(0.0, 1.0, 0.0));
              let toL = ru.lanPos_int.xyz - hp;
              let lIrr = ru.lanCol_att.rgb * (ru.lanPos_int.w / (0.45 + dot(toL, toL) * ru.lanCol_att.w));
              let phaseHG = 0.55 + 0.45 * max(dot(rd, ru.sunDir_int.xyz), 0.0);
              let scatter = mAlb * (ru.sunCol_bias.rgb * (ru.sunDir_int.w * sh * phaseHG * 0.45) + lIrr * 0.42 + mGi * ru.camFwd.w * 0.85);
              mistCol += mistTrans * scatter * a;
              mistTrans *= (1.0 - a);
            }
          }
        }
        continue;
      }

      // Opaque / liquid resonant wave packet
      let n = vec3f(u0.x, u0.y, u1.x);
      let sn = max(u1.y, 0.005);
      let denom = dot(rd, n);
      let toP = wp - ro;
      let tClose = dot(toP, rd);
      if (tClose < 0.15) { continue; }

      let rCut = st * 2.40;
      var t0 = tClose;
      if (abs(denom) > 0.14) {
        t0 = dot(toP, n) / denom;
        // Allow full tangent-plane intersection across the entire disc radius rCut (prevents oblique pool tearing!)
        if (abs(t0 - tClose) > rCut) { t0 = tClose; }
      }
      if (t0 < 0.15 || t0 > ch.t + 0.06) { continue; }
      let effSn = max(sn, st * (1.0 - min(abs(denom), 1.0)) * 0.50);
      let band = max(3.2 * effSn, 0.036);
      // Only reject behind-surface packets once a genuine solid front surface (wAcc >= 0.24) is locked!
      if (hasSurf && wAcc >= 0.24 && t0 > tFront + band) { continue; }

      let q = (ro + rd * t0) - wp;
      let d2 = dot(q, q);
      if (d2 > rCut * rCut) { continue; }

      let g = exp(-0.5 * d2 / max(st * st, 1e-6));
      if (g < 0.045) { continue; }

      if (!hasSurf) {
        hasSurf = true;
        tFront = t0;
      } else if (t0 < tFront - band) {
        // Never allow a lone faint outer-tail packet to wipe out a locked solid surface
        if (wAcc >= 0.24 && g < 0.26) { continue; }
        tFront = t0;
        reAcc = 0.0; imAcc = 0.0; wAcc = 0.0; kAcc = 0.0; snAcc = 0.0;
        nAcc = vec3f(0.0); cAcc = vec3f(0.0); gAcc = 0.0; hAcc = 0.0; lAcc = 0.0;
      } else if (t0 > tFront + band) {
        // Front candidate was only a weak halo (wAcc < 0.24): allow a stronger real surface behind it to take over!
        if (g <= wAcc) { continue; }
        tFront = t0;
        reAcc = 0.0; imAcc = 0.0; wAcc = 0.0; kAcc = 0.0; snAcc = 0.0;
        nAcc = vec3f(0.0); cAcc = vec3f(0.0); gAcc = 0.0; hAcc = 0.0; lAcc = 0.0;
      }

      // Resonant complex wave-packet phase interference at reference depth tFront
      let s = dot((ro + rd * tFront) - wp, n);
      let envN = exp(-0.5 * (s * s) / max(5.2 * effSn * effSn, 1e-5));
      let w = g * envN;
      if (w < 0.01) { continue; }

      let K = 1.45 / effSn;
      let ks = clamp(K * s, -2.4, 2.4);
      reAcc += w * cos(ks);
      imAcc += w * sin(ks);
      wAcc += w;
      kAcc += w * K;
      snAcc += w * effSn;

      let u2 = unpack2x16float(pp.pk0.z);
      let u3 = unpack2x16float(pp.pk0.w);
      let u5 = unpack2x16float(pp.pk1.y);
      nAcc += w * n;
      cAcc += w * vec3f(u2.x, u2.y, u3.x);
      gAcc += w * u3.y;
      hAcc += w * u4.y;
      lAcc += w * u5.x;
    }
  }

  var finalCol = vec3f(0.0);
  var outGbuf = vec4f(0.0, 0.0, 0.0, -1.0);

  if (hasSurf && wAcc > 0.09) {
    let invW = 1.0 / wAcc;
    let surfN = normalize(nAcc);
    let avgK = kAcc * invW;
    let avgSn = snAcc * invW;
    let phaseShift = atan2(imAcc, reAcc) / max(avgK, 1.0);
    let rdn = dot(rd, surfN);
    let dtShift = select(0.0, clamp(-phaseShift / rdn, -1.8 * avgSn, 1.8 * avgSn), abs(rdn) > 0.18);
    let tSurf = tFront + dtShift;
    let hp = ro + rd * tSurf;
    var shadeN = surfN;
    if (dot(shadeN, rd) > 0.0) { shadeN = -shadeN; }

    let alb = cAcc * invW;
    let gloss = gAcc * invW;
    let heat = hAcc * invW;
    let liq = lAcc * invW;
    let sh = sunShadowPCF(hp, shadeN, ru, shadowTex, shadowSmp);
    let gi = giSampleProbe(hp, shadeN);
    finalCol = pbrShade(hp, shadeN, -rd, alb, gloss, liq, heat, ru, gi, sh);
    outGbuf = vec4f(surfN, tSurf);
  } else {
    if (ch.isSky != 0u) {
      finalCol = skyRadiance(rd);
    } else {
      let hp = ro + rd * ch.t;
      let sh = sunShadowPCF(hp, ch.n, ru, shadowTex, shadowSmp);
      let gi = giSampleProbe(hp, ch.n);
      finalCol = pbrShade(hp, ch.n, -rd, ch.alb, ch.gloss, 0.0, 0.0, ru, gi, sh);
    }
  }

  // Visible glowing overhead swinging lantern orb
  let toLan = ru.lanPos_int.xyz - ro;
  let tLan = dot(toLan, rd);
  if (tLan > 0.1 && tLan < select(ch.t, tFront, hasSurf && wAcc > 0.09)) {
    let dLan2 = dot(toLan - rd * tLan, toLan - rd * tLan);
    if (dLan2 < 0.011) {
      finalCol = ru.lanCol_att.rgb * 4.5;
    } else if (dLan2 < 0.09) {
      finalCol += ru.lanCol_att.rgb * exp(-dLan2 * 38.0) * 0.85;
    }
  }

  // Composite volumetric vapor mist in front of winning opaque surface
  finalCol = mistCol + finalCol * mistTrans;

  if (ru.flags.z > 0.5) {
    gbufOut[gid.y * W + gid.x] = outGbuf;
  }

  let mapped = pow(acesTonemap(finalCol * 0.78), vec3f(1.0 / 2.2));
  textureStore(outTex, vec2i(gid.xy), vec4f(mapped, 1.0));
}
`;

// ============================================================ 8. REAL Per-Frame GPU Marching Cubes Remeshing
// Splat 65,536 live particles -> 3D scalar density + color grid -> 256-case MC count -> scan -> emit -> drawIndirect
const MC_STRUCTS_WGSL = /* wgsl */`
struct McU {
  dims: vec4u,   // x: nx, y: ny, z: nz, w: nPkts
  cells: vec4u,  // x: cxMax (nx-1), y: cyMax (ny-1), z: czMax (nz-1), w: maxTris
  grid: vec4f,   // xyz: voxelSize (dx, dy, dz), w: isoLevel
  splat: vec4f,  // x: splatRad, y: invSplatRad2, z: nChamberTris, w: stencilRad (1 or 2)
};
`;

// Step 8a: Atomic fixed-point density & color splat of all 65,536 particles (3 storage buffers)
export const SHADER_MC_SPLAT = COMMON_WGSL + MC_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> livePkts: array<MatterPkt>;
@group(0) @binding(2) var<storage, read_write> mcDensU32: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> mcColU32: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csMcSplat(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= mu.dims.w) { return; }
  let pk = livePkts[i];
  let p = pk.p_st.xyz;
  let col = clamp(pk.col_mat.rgb, vec3f(0.0), vec3f(1.0));
  let nx = i32(mu.dims.x);
  let ny = i32(mu.dims.y);
  let nz = i32(mu.dims.z);
  let dx = mu.grid.x;
  let dy = mu.grid.y;
  let dz = mu.grid.z;
  let R = mu.splat.x;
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
        let d2 = px * px + py * py + pz * pz;
        let q = 1.0 - d2 * invR2;
        if (q > 0.0) {
          let w = q * q;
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

// Step 8b: Normalize fixed-point density & color into vec4f mcField and zero staging atomics (3 storage buffers)
export const SHADER_MC_NORMALIZE = MC_STRUCTS_WGSL + /* wgsl */`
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
    let r = f32(mcColU32[cBase + 0u]) * invD;
    let g = f32(mcColU32[cBase + 1u]) * invD;
    let b = f32(mcColU32[cBase + 2u]) * invD;
    mcField[vid] = vec4f(r, g, b, f32(du) * (1.0 / 2048.0));
    mcDensU32[vid] = 0u;
    mcColU32[cBase + 0u] = 0u;
    mcColU32[cBase + 1u] = 0u;
    mcColU32[cBase + 2u] = 0u;
  } else {
    mcField[vid] = vec4f(0.8, 0.78, 0.74, 0.0);
  }
}
`;

// Step 8c: Evaluate 8-bit Marching Cubes case per cell -> cellTriCounts (3 storage buffers)
export const SHADER_MC_COUNT = MC_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> mcField: array<vec4f>;
@group(0) @binding(2) var<storage, read> mcTriCountTbl: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellTriCounts: array<u32>;

@compute @workgroup_size(64)
fn csMcCount(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  let cnx = mu.cells.x;
  let cny = mu.cells.y;
  let cnz = mu.cells.z;
  let totalCells = cnx * cny * cnz;
  if (cid >= totalCells) { return; }

  let cz = cid / (cnx * cny);
  let rem = cid - cz * cnx * cny;
  let cy = rem / cnx;
  let cx = rem - cy * cnx;

  let nx = mu.dims.x;
  let ny = mu.dims.y;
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

// Step 8d: Write separate drawIndirect buffer + mcStats buffer from prefix scan total (3 storage buffers; NEVER aliased!)
export const SHADER_MC_WRITE_INDIRECT = MC_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> scanBlockSums: array<u32>;
@group(0) @binding(2) var<storage, read_write> mcDrawIndirect: array<u32>; // [vertexCount, instanceCount, firstVertex, firstInstance]
@group(0) @binding(3) var<storage, read_write> mcStats: array<u32>;        // [emittedTris, totalTrisWithChamber, rawTris, pad]

@compute @workgroup_size(1)
fn csMcWriteIndirect() {
  let rawTris = scanBlockSums[1024u];
  let clamped = min(rawTris, mu.cells.w);
  mcDrawIndirect[0] = clamped * 3u;
  mcDrawIndirect[1] = 1u;
  mcDrawIndirect[2] = 0u;
  mcDrawIndirect[3] = 0u;
  mcStats[0] = clamped;
  mcStats[1] = clamped + u32(mu.splat.z + 0.5);
  mcStats[2] = rawTris;
  mcStats[3] = 0u;
}
`;

// Step 8e: Full 256-case GPU Marching Cubes triangle emission with smooth gradient normals & vertex colors!
// Storage buffers: 7 (mcField, mcEdgeTbl, mcTriTbl, cellCells, mcTriVbo, mcBvhTris) -> 6!
export const SHADER_MC_EMIT = COMMON_WGSL + MC_STRUCTS_WGSL + /* wgsl */`
struct McVert {
  p_pad: vec4f, // xyz: world pos, w: pad
  n_pad: vec4f, // xyz: smooth gradient normal, w: pad
  c_pad: vec4f, // rgb: interpolated vertex color, w: 1.0 (dynamic matter)
};

@group(0) @binding(0) var<uniform> mu: McU;
@group(0) @binding(1) var<storage, read> mcField: array<vec4f>;
@group(0) @binding(2) var<storage, read> mcEdgeTbl: array<u32>;
@group(0) @binding(3) var<storage, read> mcTriTbl: array<i32>;
@group(0) @binding(4) var<storage, read> cellOffsets: array<vec2u>; // x: excl offset, y: tri count
@group(0) @binding(5) var<storage, read_write> mcTriVbo: array<McVert>;
@group(0) @binding(6) var<storage, read_write> mcBvhTris: array<BvhTri>;

fn sampleGrad(ix: u32, iy: u32, iz: u32) -> vec3f {
  let nx = mu.dims.x;
  let ny = mu.dims.y;
  let nz = mu.dims.z;
  let xm = select(0u, ix - 1u, ix > 0u);
  let xp = min(ix + 1u, nx - 1u);
  let ym = select(0u, iy - 1u, iy > 0u);
  let yp = min(iy + 1u, ny - 1u);
  let zm = select(0u, iz - 1u, iz > 0u);
  let zp = min(iz + 1u, nz - 1u);
  let gx = (mcField[(iz * ny + iy) * nx + xp].w - mcField[(iz * ny + iy) * nx + xm].w) / mu.grid.x;
  let gy = (mcField[(iz * ny + yp) * nx + ix].w - mcField[(iz * ny + ym) * nx + ix].w) / mu.grid.y;
  let gz = (mcField[(zp * ny + iy) * nx + ix].w - mcField[(zm * ny + iy) * nx + ix].w) / mu.grid.z;
  let g = vec3f(-gx, -gy, -gz);
  let l = length(g);
  return select(vec3f(0.0, 1.0, 0.0), g / l, l > 1e-5);
}

@compute @workgroup_size(64)
fn csMcEmit(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  let cnx = mu.cells.x;
  let cny = mu.cells.y;
  let cnz = mu.cells.z;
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
  let nx = mu.dims.x;
  let ny = mu.dims.y;
  let iso = mu.grid.w;

  let cOff = array<vec3u, 8>(
    vec3u(0u,0u,0u), vec3u(1u,0u,0u), vec3u(1u,0u,1u), vec3u(0u,0u,1u),
    vec3u(0u,1u,0u), vec3u(1u,1u,0u), vec3u(1u,1u,1u), vec3u(0u,1u,1u)
  );
  let ePair = array<vec2u, 12>(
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
      let t = select(0.5, clamp((iso - dA) / denom, 0.0, 1.0), abs(denom) > 1e-6);
      ePos[e] = mix(cPos[a], cPos[b], t);
      eNrm[e] = normalize(mix(cNrm[a], cNrm[b], t));
      eCol[e] = mix(cFld[a].rgb, cFld[b].rgb, t);
    }
  }

  let tblBase = mask * 16u;
  let chamberOff = u32(mu.splat.z + 0.5);
  for (var tIdx = 0u; tIdx < nT; tIdx++) {
    let outTri = baseTri + tIdx;
    if (outTri >= mu.cells.w) { break; }
    let e0 = u32(mcTriTbl[tblBase + tIdx * 3u + 0u]);
    let e1 = u32(mcTriTbl[tblBase + tIdx * 3u + 1u]);
    let e2 = u32(mcTriTbl[tblBase + tIdx * 3u + 2u]);

    let v0 = ePos[e0]; let v1 = ePos[e1]; let v2 = ePos[e2];
    let n0 = eNrm[e0]; let n1 = eNrm[e1]; let n2 = eNrm[e2];
    let c0 = eCol[e0]; let c1 = eCol[e1]; let c2 = eCol[e2];

    let vb = outTri * 3u;
    mcTriVbo[vb + 0u] = McVert(vec4f(v0, 1.0), vec4f(n0, 0.0), vec4f(c0, 1.0));
    mcTriVbo[vb + 1u] = McVert(vec4f(v1, 1.0), vec4f(n1, 0.0), vec4f(c1, 1.0));
    mcTriVbo[vb + 2u] = McVert(vec4f(v2, 1.0), vec4f(n2, 0.0), vec4f(c2, 1.0));

    let eA = v1 - v0;
    let eB = v2 - v0;
    let gnRaw = cross(eA, eB);
    let gnLen = length(gnRaw);
    let gn = select(normalize(n0 + n1 + n2), gnRaw / gnLen, gnLen > 1e-7);
    let avgC = (c0 + c1 + c2) * (1.0 / 3.0);
    mcBvhTris[chamberOff + outTri] = BvhTri(
      vec4f(v0, gn.x),
      vec4f(eA, gn.y),
      vec4f(eB, gn.z),
      vec4f(avgC, 1.0)
    );
  }
}
`;

// 2-level scan specifically supporting up to 655,360 MC cells (640 blocks x 1024; 96x64x96 = 571,935 cells!)
export const SHADER_MC_SCAN = /* wgsl */`
struct McScanU { n: u32, nBlocks: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> su: McScanU;
@group(0) @binding(1) var<storage, read> countsIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellsOut: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> blockSums: array<u32>;
var<workgroup> shM: array<u32, 256>;

@compute @workgroup_size(256)
fn csMcScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.n;
  let i0 = wid.x * 1024u + tid * 4u;
  var v0 = 0u; var v1 = 0u; var v2 = 0u; var v3 = 0u;
  if (i0 < N)      { v0 = countsIn[i0]; }
  if (i0 + 1u < N) { v1 = countsIn[i0 + 1u]; }
  if (i0 + 2u < N) { v2 = countsIn[i0 + 2u]; }
  if (i0 + 3u < N) { v3 = countsIn[i0 + 3u]; }
  shM[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shM[tid - off]; }
    workgroupBarrier();
    shM[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shM[tid - 1u]; }
  if (i0 < N)      { cellsOut[i0]      = vec2u(excl,                v0); }
  if (i0 + 1u < N) { cellsOut[i0 + 1u] = vec2u(excl + v0,           v1); }
  if (i0 + 2u < N) { cellsOut[i0 + 2u] = vec2u(excl + v0 + v1,      v2); }
  if (i0 + 3u < N) { cellsOut[i0 + 3u] = vec2u(excl + v0 + v1 + v2, v3); }
  if (tid == 255u) { blockSums[wid.x] = shM[255]; }
}

// Top scan handles up to 1024 blocks (4 elements per thread in 256-thread workgroup); stores grand total at blockSums[1024]
@compute @workgroup_size(256)
fn csMcScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = su.nBlocks;
  let b0 = tid * 4u;
  var s0 = 0u; var s1 = 0u; var s2 = 0u; var s3 = 0u;
  if (b0 < nb)      { s0 = blockSums[b0]; }
  if (b0 + 1u < nb) { s1 = blockSums[b0 + 1u]; }
  if (b0 + 2u < nb) { s2 = blockSums[b0 + 2u]; }
  if (b0 + 3u < nb) { s3 = blockSums[b0 + 3u]; }
  shM[tid] = s0 + s1 + s2 + s3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shM[tid - off]; }
    workgroupBarrier();
    shM[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shM[tid - 1u]; }
  if (b0 < nb)      { blockSums[b0]      = excl; }
  if (b0 + 1u < nb) { blockSums[b0 + 1u] = excl + s0; }
  if (b0 + 2u < nb) { blockSums[b0 + 2u] = excl + s0 + s1; }
  if (b0 + 3u < nb) { blockSums[b0 + 3u] = excl + s0 + s1 + s2; }
  if (tid == 255u)  { blockSums[1024u]   = shM[255]; }
}

@compute @workgroup_size(256)
fn csMcScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.n;
  let add = blockSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { cellsOut[i0].x      += add; }
  if (i0 + 1u < N) { cellsOut[i0 + 1u].x += add; }
  if (i0 + 2u < N) { cellsOut[i0 + 2u].x += add; }
  if (i0 + 3u < N) { cellsOut[i0 + 3u].x += add; }
}
`;



// ============================================================ 9. Per-Frame GPU Morton LBVH Rebuild + LBVH Multi-Bounce GI
export const SHADER_MC_MORTON = COMMON_WGSL + /* wgsl */`
struct LbvhU { nSlots: u32, nLeaves: u32, botLevel: u32, pad: u32 };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> mcBvhTris: array<BvhTri>;
@group(0) @binding(2) var<storage, read> mcStats: array<u32>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valsOut: array<u32>;

fn expandBits8(vIn: u32) -> u32 {
  var v = vIn & 255u;
  v = (v | (v << 8u)) & 0x0000f00fu;
  v = (v | (v << 4u)) & 0x000c30c3u;
  v = (v | (v << 2u)) & 0x00249249u;
  return v;
}

@compute @workgroup_size(64)
fn csMcMorton(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= lu.nSlots) { return; }
  valsOut[i] = i;
  let activeTris = mcStats[1];
  if (i >= activeTris) {
    keysOut[i] = 0x00ffffffu;
    return;
  }
  let tr = mcBvhTris[i];
  let v0 = tr.v0_nx.xyz;
  let cen = v0 + (tr.e1_ny.xyz + tr.e2_nz.xyz) * (1.0 / 3.0);
  let uvw = clamp((cen - CHAMBER_MIN) / (CHAMBER_MAX - CHAMBER_MIN), vec3f(0.0), vec3f(0.9999));
  let ix = u32(uvw.x * 255.0);
  let iy = u32(uvw.y * 255.0);
  let iz = u32(uvw.z * 255.0);
  keysOut[i] = expandBits8(ix) | (expandBits8(iy) << 1u) | (expandBits8(iz) << 2u);
}
`;

export const SHADER_RADIX_HIST = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockCounts: array<u32>;
var<workgroup> sh4: array<vec4u, 256>;

@compute @workgroup_size(256)
fn csRadixHist(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let gid = wid.x * 256u + t;
  var c = vec4u(0u);
  if (gid < ru.n) {
    let d = (keysIn[gid] >> ru.shift) & 3u;
    c = vec4u(u32(d == 0u), u32(d == 1u), u32(d == 2u), u32(d == 3u));
  }
  sh4[t] = c;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s) { sh4[t] += sh4[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let tot = sh4[0];
    let nb = ru.nBlocks;
    blockCounts[wid.x]           = tot.x;
    blockCounts[nb + wid.x]      = tot.y;
    blockCounts[2u * nb + wid.x] = tot.z;
    blockCounts[3u * nb + wid.x] = tot.w;
  }
}
`;

export const SHADER_RADIX_SCAN = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> histIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> histOff: array<u32>;
@group(0) @binding(3) var<storage, read_write> topSums: array<u32>;
var<workgroup> shR: array<u32, 256>;

@compute @workgroup_size(256)
fn csRadixScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = ru.nHist;
  let i0 = wid.x * 1024u + tid * 4u;
  var v0 = 0u; var v1 = 0u; var v2 = 0u; var v3 = 0u;
  if (i0 < N)      { v0 = histIn[i0]; }
  if (i0 + 1u < N) { v1 = histIn[i0 + 1u]; }
  if (i0 + 2u < N) { v2 = histIn[i0 + 2u]; }
  if (i0 + 3u < N) { v3 = histIn[i0 + 3u]; }
  shR[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shR[tid - off]; }
    workgroupBarrier();
    shR[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shR[tid - 1u]; }
  if (i0 < N)      { histOff[i0]      = excl; }
  if (i0 + 1u < N) { histOff[i0 + 1u] = excl + v0; }
  if (i0 + 2u < N) { histOff[i0 + 2u] = excl + v0 + v1; }
  if (i0 + 3u < N) { histOff[i0 + 3u] = excl + v0 + v1 + v2; }
  if (tid == 255u) { topSums[wid.x] = shR[255]; }
}

@compute @workgroup_size(256)
fn csRadixScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nScanBlocks = (ru.nHist + 1023u) / 1024u;
  var v = 0u;
  if (tid < nScanBlocks) { v = topSums[tid]; }
  shR[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shR[tid - off]; }
    workgroupBarrier();
    shR[tid] += val;
    workgroupBarrier();
  }
  var excl = 0u;
  if (tid > 0u) { excl = shR[tid - 1u]; }
  if (tid < nScanBlocks) { topSums[tid] = excl; }
}

@compute @workgroup_size(256)
fn csRadixScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = ru.nHist;
  let add = topSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { histOff[i0]      += add; }
  if (i0 + 1u < N) { histOff[i0 + 1u] += add; }
  if (i0 + 2u < N) { histOff[i0 + 2u] += add; }
  if (i0 + 3u < N) { histOff[i0 + 3u] += add; }
}
`;

export const SHADER_RADIX_SCATTER = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read> histOff: array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;
var<workgroup> sh4: array<vec4u, 256>;

@compute @workgroup_size(256)
fn csRadixScatter(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let gid = wid.x * 256u + t;
  let valid = gid < ru.n;
  var key = 0u;
  var val = 0u;
  var d = 0u;
  var c = vec4u(0u);
  if (valid) {
    key = keysIn[gid];
    val = valsIn[gid];
    d = (key >> ru.shift) & 3u;
    c = vec4u(u32(d == 0u), u32(d == 1u), u32(d == 2u), u32(d == 3u));
  }
  sh4[t] = c;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var prev = vec4u(0u);
    if (t >= off) { prev = sh4[t - off]; }
    workgroupBarrier();
    sh4[t] += prev;
    workgroupBarrier();
  }
  if (valid) {
    var excl = vec4u(0u);
    if (t > 0u) { excl = sh4[t - 1u]; }
    let rank = select(select(excl.z, excl.w, d == 3u), select(excl.x, excl.y, d == 1u), d < 2u);
    let dst = histOff[d * ru.nBlocks + wid.x] + rank;
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
`;

export const SHADER_LBVH_BUILD = COMMON_WGSL + /* wgsl */`
struct LbvhU { nSlots: u32, nLeaves: u32, botLevel: u32, pad: u32 };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> trisIn: array<BvhTri>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(3) var<storage, read> mcStats: array<u32>;
@group(0) @binding(4) var<storage, read_write> trisOut: array<BvhTri>;

@compute @workgroup_size(64)
fn csLbvhPermute(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= lu.nSlots) { return; }
  let activeTris = mcStats[1];
  let src = sortedVals[i];
  if (src >= activeTris) {
    trisOut[i] = BvhTri(vec4f(1e6, 1e6, 1e6, 0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  } else {
    trisOut[i] = trisIn[src];
  }
}
`;

export const SHADER_LBVH_LEAVES = COMMON_WGSL + /* wgsl */`
struct LbvhU { nSlots: u32, nLeaves: u32, botLevel: u32, pad: u32 };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(2) var<storage, read_write> bvhNodes: array<BvhNode>;

@compute @workgroup_size(64)
fn csLbvhLeaves(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let P = lu.nLeaves;
  if (i >= P) { return; }
  let q = lu.nSlots / P;
  let rem = lu.nSlots - q * P;
  let first = i * q + min(i, rem);
  let cnt = q + select(0u, 1u, i < rem);

  var bmin = vec3f(1e9);
  var bmax = vec3f(-1e9);
  let end = first + cnt;
  for (var k = first; k < end; k++) {
    let tr = bvhTris[k];
    let v0 = tr.v0_nx.xyz;
    if (abs(v0.x) > 1e5) { continue; }
    let v1 = v0 + tr.e1_ny.xyz;
    let v2 = v0 + tr.e2_nz.xyz;
    bmin = min(bmin, min(v0, min(v1, v2)));
    bmax = max(bmax, max(v0, max(v1, v2)));
  }
  let nid = (P - 1u) + i;
  bvhNodes[nid] = BvhNode(bmin, first, bmax, max(cnt, 1u));
}
`;

export const SHADER_LBVH_UP4 = COMMON_WGSL + /* wgsl */`
struct LbvhU { nSlots: u32, nLeaves: u32, botLevel: u32, pad: u32 };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read_write> bvhNodes: array<BvhNode>;
var<workgroup> shMin: array<vec3f, 16>;
var<workgroup> shMax: array<vec3f, 16>;

@compute @workgroup_size(16)
fn csLbvhUp4(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let bL = lu.botLevel;
  let base0 = ((1u << bL) - 1u) + wid.x * 16u;
  let nd = bvhNodes[base0 + t];
  shMin[t] = nd.bmin;
  shMax[t] = nd.bmax;
  workgroupBarrier();

  if (t < 8u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    bvhNodes[b1 + t] = BvhNode(lo, base0 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t < 4u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    bvhNodes[b2 + t] = BvhNode(lo, b1 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t < 2u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    bvhNodes[b3 + t] = BvhNode(lo, b2 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t == 0u) {
    let lo = min(shMin[0], shMin[1]);
    let hi = max(shMax[0], shMax[1]);
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    let b4 = ((1u << (bL - 4u)) - 1u) + wid.x;
    bvhNodes[b4] = BvhNode(lo, b3, hi, 0u);
  }
}

@compute @workgroup_size(64)
fn csLbvhUp1(@builtin(global_invocation_id) id: vec3u) {
  let bL = lu.botLevel;
  let parentCount = 1u << (bL - 1u);
  let i = id.x;
  if (i >= parentCount) { return; }
  let childBase = ((1u << bL) - 1u) + i * 2u;
  let nL = bvhNodes[childBase];
  let nR = bvhNodes[childBase + 1u];
  let parentIdx = ((1u << (bL - 1u)) - 1u) + i;
  bvhNodes[parentIdx] = BvhNode(min(nL.bmin, nR.bmin), childBase, max(nL.bmax, nR.bmax), 0u);
}
`;

// Dynamic Multi-Bounce LBVH GI (32 stratified hemisphere rays/surfel tracing the freshly built MC+Chamber LBVH!)
// Storage buffers: 6 (liveSurfels, bvhNodes, bvhTris, probeGridPrev, giIrradPrev, giIrradOut)
export const SHADER_GI_BVH_BOUNCE = COMMON_WGSL + GI_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> liveSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(5) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(7) var shadowTex: texture_depth_2d;
@group(0) @binding(8) var shadowSmp: sampler_comparison;
` + PROBE_SAMPLE_WGSL + /* wgsl */`

struct BvhHit { t: f32, triIdx: i32 };
var<workgroup> shBvh: array<vec3f, 32>;

fn slabHit(bmin: vec3f, bmax: vec3f, ro: vec3f, invD: vec3f, tMax: f32) -> f32 {
  if (bmin.x > bmax.x) { return 1e30; }
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tNear = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tFar  = min(min(thi.x, thi.y), min(thi.z, tMax));
  return select(1e30, tNear, tNear <= tFar);
}

fn traceLbvh(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32) -> BvhHit {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  var bestT = tMax;
  var bestIdx = -1i;
  var stk: array<u32, 32>;
  var sp = 0u;
  if (slabHit(bvhNodes[0].bmin, bvhNodes[0].bmax, ro, invD, bestT) < bestT) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = bvhNodes[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = bvhTris[k];
        let v0 = tr.v0_nx.xyz;
        if (abs(v0.x) > 1e5) { continue; }
        let e1 = tr.e1_ny.xyz;
        let e2 = tr.e2_nz.xyz;
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > tMin && t < bestT) {
          bestT = t;
          bestIdx = i32(k);
        }
      }
    } else {
      let lc = nd.leftOrFirst;
      let rc = lc + 1u;
      let tL = slabHit(bvhNodes[lc].bmin, bvhNodes[lc].bmax, ro, invD, bestT);
      let tR = slabHit(bvhNodes[rc].bmin, bvhNodes[rc].bmax, ro, invD, bestT);
      let hitL = tL < bestT;
      let hitR = tR < bestT;
      if (hitL && hitR) {
        if (tL < tR) {
          if (sp < 31u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; }
        } else {
          if (sp < 31u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; }
        }
      } else if (hitL && sp < 32u) { stk[sp] = lc; sp += 1u; }
      else if (hitR && sp < 32u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return BvhHit(bestT, bestIdx);
}

@compute @workgroup_size(32)
fn csGiBvhBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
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
    let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(kn.x) > 0.9);
    let ex = normalize(cross(kn, upRef));
    let ey = cross(kn, ex);

    let frame = u32(gu.info.y + 0.5);
    let h0 = hash11(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hash11(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let sinT = sqrt(u1);
    let cosT = sqrt(max(1.0 - u1, 0.0));
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);

    let hit = traceLbvh(kp + kn * 0.04, dir, 0.02, 10.0);
    if (hit.triIdx < 0) {
      contrib = skyRadiance(dir);
    } else {
      let tr = bvhTris[u32(hit.triIdx)];
      let hp = kp + kn * 0.04 + dir * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, dir) > 0.0) { hn = -hn; }
      let alb = tr.col_fl.rgb;
      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * giSunShadow(hp, hn, gu, shadowTex, shadowSmp);
      let dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit) + giLanternAt(hp, hn, gu);
      let prevInd = giSampleProbe(hp, hn);
      let isDyn = tr.col_fl.w > 0.5;
      let heat = gu.shUp.w;
      let goldness = clamp(alb.r * 0.9 + alb.g * 0.5 - alb.b * 0.8, 0.0, 1.0);
      let emGlow = select(vec3f(0.0), alb * (heat * (0.45 + 1.35 * goldness) * 1.45), isDyn);
      contrib = alb * (dirIrr * 0.42) + min(alb * 0.72, vec3f(0.68)) * prevInd + emGlow;
    }
  }

  shBvh[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shBvh[r] += shBvh[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shBvh[r] += shBvh[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shBvh[r] += shBvh[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shBvh[r] += shBvh[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    if (!alive) {
      giIrradOut[i] = vec4f(0.0);
    } else {
      let sampleIrr = (shBvh[0] + shBvh[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i].rgb;
      giIrradOut[i] = vec4f(mix(prev, sampleIrr, gu.info.z), 1.0);
    }
  }
}
`;

// ============================================================ 10. Hardware Triangle Raster (Chamber + Live MC Mesh)
export const SHADER_TRI_SHADOW = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
struct TriIn {
  @location(0) p_pad: vec4f,
  @location(1) n_pad: vec4f,
  @location(2) c_pad: vec4f,
};

@vertex
fn vsTriShadow(inp: TriIn) -> @builtin(position) vec4f {
  let rel = inp.p_pad.xyz - ru.shOrigin.xyz;
  let sx = dot(rel, ru.shRight.xyz) / ru.shOrigin.w;
  let sy = dot(rel, ru.shUp.xyz) / ru.shOrigin.w;
  let sz = (dot(rel, ru.shFwd.xyz) / ru.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, sz, 1.0);
}
`;

export const SHADER_TRI_PRIMARY = COMMON_WGSL + GI_UNIFORM_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSmp: sampler_comparison;
` + PROBE_SAMPLE_WGSL + /* wgsl */`

struct TriIn {
  @location(0) p_pad: vec4f,
  @location(1) n_pad: vec4f,
  @location(2) c_pad: vec4f, // w: 0=chamber, 1=MC matter, 2=floor checker, 3=sky
};
struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) col_fl: vec4f,
};

@vertex
fn vsTriPrimary(inp: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = ru.vp * vec4f(inp.p_pad.xyz, 1.0);
  o.wp = inp.p_pad.xyz;
  o.wn = inp.n_pad.xyz;
  o.col_fl = inp.c_pad;
  return o;
}

@fragment
fn fsTriPrimary(inp: TriOut) -> @location(0) vec4f {
  let fl = i32(inp.col_fl.w + 0.5);
  let viewD = normalize(ru.camPos.xyz - inp.wp);
  if (fl == 3) {
    let sc = pow(acesTonemap(skyRadiance(-viewD) * 0.78), vec3f(1.0 / 2.2));
    return vec4f(sc, 1.0);
  }
  var n = normalize(inp.wn);
  if (dot(n, viewD) < 0.0) { n = -n; }
  var alb = inp.col_fl.rgb;
  var gloss = 0.08;
  var liq = 0.0;
  var heat = 0.0;
  if (fl == 2) {
    alb = floorCheckerCol(inp.wp);
    gloss = 0.35;
  } else if (fl == 1) {
    // Dynamic Marching Cubes matter receives same liquid/gold sheen parameters packed in ru.shUp.w (liqMix) & ru.shFwd.w (heat)
    liq = ru.shUp.w;
    heat = ru.shFwd.w;
    let goldness = clamp(alb.r * 0.9 + alb.g * 0.4 - alb.b * 0.8, 0.0, 1.0);
    gloss = mix(0.28 + 0.58 * goldness, 0.92, liq);
  }
  let sh = sunShadowPCF(inp.wp, n, ru, shadowTex, shadowSmp);
  let gi = giSampleProbe(inp.wp, n);
  let col = pbrShade(inp.wp, n, viewD, alb, gloss, liq, heat, ru, gi, sh);
  let mapped = pow(acesTonemap(col * 0.78), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// G-buffer raster pass for Marching Cubes accuracy scoring (320x200, writes world normal + linear depth t)
export const SHADER_TRI_GBUF = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: RenderU;
struct TriIn {
  @location(0) p_pad: vec4f,
  @location(1) n_pad: vec4f,
  @location(2) c_pad: vec4f,
};
struct GOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
};

@vertex
fn vsTriGbuf(inp: TriIn) -> GOut {
  var o: GOut;
  o.pos = ru.vp * vec4f(inp.p_pad.xyz, 1.0);
  o.wp = inp.p_pad.xyz;
  o.wn = inp.n_pad.xyz;
  return o;
}

@fragment
fn fsTriGbuf(inp: GOut) -> @location(0) vec4f {
  let t = length(inp.wp - ru.camPos.xyz);
  return vec4f(normalize(inp.wn), t);
}
`;

// Fullscreen blit / split-screen compositor (Wave Packets left | Marching Cubes right)
export const SHADER_BLIT = /* wgsl */`
struct BlitU { splitX: f32, mode: f32, p2: f32, p3: f32 };
@group(0) @binding(0) var<uniform> bu: BlitU;
@group(0) @binding(1) var texWP: texture_2d<f32>;
@group(0) @binding(2) var texMC: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex
fn vsBlit(@builtin(vertex_index) vid: u32) -> VOut {
  let pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  let p = pts[vid];
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return o;
}

@fragment
fn fsBlit(inp: VOut) -> @location(0) vec4f {
  let m = i32(bu.mode + 0.5);
  let cWP = textureSampleLevel(texWP, smp, inp.uv, 0.0);
  let cMC = textureSampleLevel(texMC, smp, inp.uv, 0.0);
  if (m == 0) {
    return cWP;
  }
  if (m == 1 || m == 2) {
    return cMC;
  }
  // Mode 3: Split screen (Left = Wave Packets, Right = Marching Cubes)
  if (abs(inp.uv.x - bu.splitX) < 0.0018) {
    return vec4f(0.95, 0.78, 0.38, 1.0);
  }
  return select(cMC, cWP, inp.uv.x < bu.splitX);
}
`;

// ============================================================ 11. Exact Implicit-Field Ray-March Ground Truth (320x200)
// Phase 0 (Solid): exact analytical Monument SDF sphere-tracing
// Phase 2 (Melt/Liquid): exact continuous SPH metaball implicit field F(x) = sum W(|x - p_i|, R) - iso directly on 32x16x32 particle grid
// Storage buffers: 3 (fluidCells, sortedPos, gtOut)
export const SHADER_GROUND_TRUTH = COMMON_WGSL + RENDER_UNIFORM_WGSL + /* wgsl */`
struct GtU {
  mode: vec4f, // x: gtPhase (0=solidSDF, 2=fluidImplicit), y: R_gt, z: iso_gt, w: pad
};
@group(0) @binding(0) var<uniform> ru: RenderU;
@group(0) @binding(1) var<uniform> gtu: GtU;
@group(0) @binding(2) var<storage, read> fluidCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> gtOut: array<vec4f>;

fn sdBox3W(p: vec3f, h: vec3f) -> f32 {
  let q = abs(p) - h;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sdFlutedColW(p: vec3f, cx: f32) -> f32 {
  let dx = p.x - cx;
  let plinth = sdBox3W(vec3f(dx, p.y - 0.14, p.z), vec3f(0.31, 0.11, 0.31)) - 0.03;
  let cap = sdBox3W(vec3f(dx, p.y - 2.04, p.z), vec3f(0.30, 0.075, 0.30)) - 0.025;
  let rXZ = length(vec2f(dx, p.z));
  let ang = atan2(p.z, dx);
  let fluteR = 0.255 - 0.020 * cos(10.0 * ang);
  let dRad = rXZ - fluteR;
  let dY = abs(p.y - 1.12) - 0.88;
  let shaft = length(max(vec2f(dRad, dY), vec2f(0.0))) + min(max(dRad, dY), 0.0);
  return min(min(plinth, cap), shaft);
}

fn sdArchW(p: vec3f) -> f32 {
  let dy = p.y - 2.06;
  let rXY = length(vec2f(p.x, dy));
  let q = vec3f(abs(rXY - 1.10) - 0.20, -dy, abs(p.z) - 0.22);
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - 0.035;
}

fn sdPedestalW(p: vec3f) -> f32 {
  let rXZ = length(p.xz);
  let q1 = vec2f(rXZ - 0.42, abs(p.y - 0.12) - 0.10);
  let d1 = length(max(q1, vec2f(0.0))) + min(max(q1.x, q1.y), 0.0) - 0.02;
  let q2 = vec2f(rXZ - 0.31, abs(p.y - 0.33) - 0.11);
  let d2 = length(max(q2, vec2f(0.0))) + min(max(q2.x, q2.y), 0.0) - 0.02;
  return min(d1, d2);
}

fn sdGoldTorusW(p: vec3f) -> f32 {
  let c = 0.9510565163; let s = 0.3090169944;
  let px = p.x * c + p.z * s;
  let pz = -p.x * s + p.z * c;
  let py = p.y - 1.18;
  let ang = atan2(py, px);
  let majorR = 0.48 + 0.036 * cos(3.0 * ang);
  return length(vec2f(length(vec2f(px, py)) - majorR, pz)) - 0.165;
}

fn monumentSdfW(p: vec3f) -> f32 {
  let dL = sdFlutedColW(p, -1.10);
  let dR = sdFlutedColW(p,  1.10);
  let dA = sdArchW(p);
  let dP = sdPedestalW(p);
  let dT = sdGoldTorusW(p);
  return min(min(min(dL, dR), min(dA, dP)), dT);
}

fn monumentGradW(p: vec3f) -> vec3f {
  let e = 0.0008;
  let g = vec3f(
    monumentSdfW(p + vec3f(e, 0.0, 0.0)) - monumentSdfW(p - vec3f(e, 0.0, 0.0)),
    monumentSdfW(p + vec3f(0.0, e, 0.0)) - monumentSdfW(p - vec3f(0.0, e, 0.0)),
    monumentSdfW(p + vec3f(0.0, 0.0, e)) - monumentSdfW(p - vec3f(0.0, 0.0, e))
  );
  let gl = length(g);
  return select(vec3f(0.0, 1.0, 0.0), g / gl, gl > 1e-6);
}

// Continuous SPH metaball density F(p) and analytical gradient directly over the 32x16x32 GPU particle grid
fn fluidImplicitValGrad(p: vec3f, R: f32) -> vec4f {
  let invR2 = 1.0 / (R * R);
  let cc = gridCoord(p);
  var dens = 0.0;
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
        let cell = fluidCells[gridIdx(vec3i(nx, ny, nz))];
        let end = cell.x + cell.y;
        for (var j = cell.x; j < end; j++) {
          let d = p - sortedPos[j].xyz;
          let d2 = dot(d, d);
          let q = 1.0 - d2 * invR2;
          if (q > 0.0) {
            dens += q * q;
            // d/dp (1 - |p-pi|^2/R^2)^2 = -4/R^2 * q * (p-pi); outward normal is -grad(dens) => along (p-pi)
            grad += d * (4.0 * invR2 * q);
          }
        }
      }
    }
  }
  return vec4f(grad, dens);
}

@compute @workgroup_size(8, 8)
fn csGroundTruth(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let px = (f32(gid.x) + 0.5) / f32(W);
  let py = (f32(gid.y) + 0.5) / f32(H);
  let nx = px * 2.0 - 1.0;
  let ny = 1.0 - py * 2.0;
  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (nx * tanX) + ru.camUp.xyz * (ny * tanY));

  var res = vec4f(0.0, 0.0, 0.0, -1.0);
  let gtPhase = i32(gtu.mode.x + 0.5);

  if (gtPhase == 0) {
    // Exact analytical Monument SDF sphere-tracing
    var t = 0.2;
    for (var s = 0; s < 140; s++) {
      let p = ro + rd * t;
      let d = monumentSdfW(p);
      if (d < 0.0005) {
        let n = monumentGradW(p);
        res = vec4f(n, t);
        break;
      }
      t += max(d * 0.85, 0.002);
      if (t > 12.0) { break; }
    }
  } else {
    // Exact continuous SPH metaball implicit field ray-march inside chamber bounds
    let invD = vec3f(
      select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-6),
      select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-6),
      select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-6)
    );
    let t0 = (CHAMBER_MIN - ro) * invD;
    let t1 = (CHAMBER_MAX - ro) * invD;
    let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.15));
    let tFar  = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), 12.0));
    if (tNear < tFar) {
      let R = gtu.mode.y;
      let iso = gtu.mode.z;
      let stepSz = 0.022;
      var t = tNear;
      var prevF = -iso;
      var prevT = t;
      for (var s = 0; s < 320; s++) {
        if (t > tFar) { break; }
        let p = ro + rd * t;
        let cc = gridCoord(p);
        // Fast empty-cell skip: check 3x3x3 occupancy count before full metaball evaluation
        var occ = 0u;
        for (var dz = -1; dz <= 1; dz++) {
          let nz = cc.z + dz;
          if (nz < 0 || nz >= GRID_Z) { continue; }
          for (var dy = -1; dy <= 1; dy++) {
            let ny = cc.y + dy;
            if (ny < 0 || ny >= GRID_Y) { continue; }
            for (var dx = -1; dx <= 1; dx++) {
              let nx2 = cc.x + dx;
              if (nx2 < 0 || nx2 >= GRID_X) { continue; }
              occ += fluidCells[gridIdx(vec3i(nx2, ny, nz))].y;
            }
          }
        }
        if (occ == 0u) {
          prevT = t;
          prevF = -iso;
          t += 0.065;
          continue;
        }
        let vg = fluidImplicitValGrad(p, R);
        let fVal = vg.w - iso;
        if (fVal >= 0.0) {
          // 6-step bisection for sub-millimeter exact root
          var lo = prevT;
          var hi = t;
          for (var b = 0; b < 6; b++) {
            let mid = 0.5 * (lo + hi);
            let mVal = fluidImplicitValGrad(ro + rd * mid, R).w - iso;
            if (mVal >= 0.0) { hi = mid; } else { lo = mid; }
          }
          let tHit = 0.5 * (lo + hi);
          let gHit = fluidImplicitValGrad(ro + rd * tHit, R).xyz;
          let gLen = length(gHit);
          let n = select(vec3f(0.0, 1.0, 0.0), gHit / gLen, gLen > 1e-5);
          res = vec4f(n, tHit);
          break;
        }
        prevT = t;
        prevF = fVal;
        t += stepSz;
      }
    }
  }

  gtOut[gid.y * W + gid.x] = res;
}
`;
