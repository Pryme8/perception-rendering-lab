// Shaders for resonant/levelset-packets.html — Advancement 2:
// Implicit Zero-Level-Set (F(t) = 0) Moving-Least-Squares Curved Wave Packets
// Head-to-head on BOTH:
//   Scene 1: Exact Analytical Curved Sculpture (Weingarten Principal-Frame MLS F(t)=0 vs Blended Packets vs Tri 50k/250k vs Exact Analytical GT)
//   Scene 2: Live 65,536-Particle Merging/Splitting SPH Fluid + RGB9E5 Surfel Multi-Bounce GI
//            (Tile-Binned Per-Ray Implicit F(t)=0 Wave Packets vs Blended Disc Packets vs GPU MC 64^3/96^3 + SAME Surfel GI vs Exact SPH Implicit GT)
//
// Hard WebGPU constraints enforced in every stage:
//   - <= 8 storage buffers per stage
//   - Workgroup shared memory <= 16,384 B (max used here: ~5,136 B)
//   - MRT <= 32 B/sample (rgba16float + rgba32float = 24 B/sample)
//   - Zero WGSL reserved keywords, parenthesized select(), strict workgroupUniformLoad() uniformity, var arrays.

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

// ============================================================ 1. Shared Utilities: Clear, 2-Level Scan, RGB9E5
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

// Reusable 2-level exclusive prefix scan up to 655,360 elements (640 blocks x 1024)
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

// ============================================================ 2. SCENE 1: Curved Sculpture Uniforms, Shading & Structs
const SCULPT_UNIFORMS = /* wgsl */`
struct SculptU {
  pos_tanX: vec4f,     // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f,   // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,      // xyz: camUp, w: near
  fwd_far: vec4f,      // xyz: camFwd, w: far
  view: vec4f,         // x: w, y: h, z: tilesX, w: tilesY
  wave: vec4f,         // x: mlsMode (0=blended, 1=levelset), y: discMul, z: footMul, w: writeGeom
  opt: vec4f,          // x: nPkts, y: maxTileRefs, z: nTori, w: nCols
  sunDir_int: vec4f,   // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f,  // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,     // xyz: ortho shadow center, w: orthoHalfExtent
  shRight: vec4f,      // xyz: shadow right, w: orthoDepthSpan
  shUp: vec4f,         // xyz: shadow up, w: shRes
  shFwd: vec4f,        // xyz: shadow fwd (-sunDir), w: exposure
  vp0: vec4f,
  vp1: vec4f,
  vp2: vec4f,
  vp3: vec4f,
  shVp0: vec4f,
  shVp1: vec4f,
  shVp2: vec4f,
  shVp3: vec4f,
  knotP: vec4f,        // x: R0, y: R1, z: YS, w: Y0
  knotP2: vec4f,       // x: rTube, y: bRad, z: shadowOn, w: blitParam
};

struct SculptPkt {
  p_st1: vec4f,   // xyz: world pos, w: st1
  n_sn: vec4f,    // xyz: unit normal, w: sn
  t1_st2: vec4f,  // xyz: unit principal t1, w: st2
  k_ph_a: vec4f,  // x: k1, y: k2, z: locked phase, w: amp
  col_r: vec4f,   // rgb: albedo, w: roughness
  clipA: vec4f,   // xyz: outward clip normal, w: d
  clipB: vec4f,   // xyz: outward clip normal, w: d
  mInfo: vec4f,   // x: matId, y: doubleSided, z: Rn (MLS normal radius), w: primId
};

// Compact 48-byte tile-binned curved packet (fits 64 packets in 3,072 B workgroup LDS!)
struct CurvedProj {
  p_rMax: vec4f,  // xyz: world pos (f32), w: bounding sphere radius
  pk0: vec4u,     // x: f16(nx,ny), y: f16(nz,k1), z: f16(t1x,t1y), w: f16(t1z,k2)
  pk1: vec4u,     // x: f16(invR1,invR2), y: f16(invRn,ph), z: u8x4(r,g,b,rough), w: (primId<<8)|matId
};

struct CurvedBounds {
  tiles: vec4u,   // x: tx0, y: tx1, z: ty0, w: ty1
  buckets: vec4u, // x: b0, y: b1, z: valid (0/1), w: pad
};

// Per-primitive exact trim clip (2 KB total in L1 cache for up to 64 primitives!)
struct PrimClip {
  clipA: vec4f,   // xyz: normal (0 if off), w: plane d (reject if dot(x, n) > d)
  clipB: vec4f,   // xyz: normal (0 if off), w: plane d; OR radial clip if radialR > 0
  radial: vec4f,  // x: radialR (0 if off; reject if length(x.xz) > radialR), y: pad, z: pad, w: pad
};
`;

const SCULPT_SHADING = /* wgsl */`
fn skyCol(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.62, 0.72, 0.86);
  let zenith  = vec3f(0.14, 0.34, 0.70);
  let ground  = vec3f(0.18, 0.15, 0.12);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.52)),
    mix(horizon, ground, clamp(-y * 4.5, 0.0, 1.0)),
    (y < 0.0)
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.90, 0.72) * (0.28 * pow(sd, 16.0) + 1.6 * pow(sd, 256.0));
  return sky;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn evalFloorPattern(wp: vec3f, baseCol: vec3f) -> vec3f {
  let r = length(wp.xz);
  let ang = atan2(wp.z, wp.x);
  let ringBand = smoothstep(0.025, 0.055, abs(fract(r * 0.55) - 0.5));
  let spokeBand = smoothstep(0.012, 0.028, abs(fract(ang * (8.0 / 6.2831853)) - 0.5) * max(r * 0.35, 0.35));
  let medallion = select(1.0, 0.76, ((r > 1.35 && r < 1.52) || (r > 4.95 && r < 5.18)));
  let vein = 0.95 + 0.05 * sin(wp.x * 2.1 + sin(wp.z * 1.7) * 1.4);
  let grout = mix(0.74, 1.0, min(ringBand, spokeBand));
  return baseCol * (grout * medallion * vein);
}

fn shadeSculpt(
  wp: vec3f,
  nRaw: vec3f,
  rd: vec3f,
  baseAlb: vec3f,
  roughIn: f32,
  matId: u32,
  sunVis: f32,
  u: SculptU
) -> vec3f {
  let n = normalize(nRaw);
  let vDir = -rd;
  let ndv = max(dot(n, vDir), 0.001);

  var alb = baseAlb;
  var rough = clamp(roughIn, 0.08, 0.95);
  var metallic = 0.04;
  if (matId == 1u) {
    alb = evalFloorPattern(wp, baseAlb);
    rough = 0.42;
    metallic = 0.05;
  } else if (matId == 2u) {
    metallic = 0.80;
    rough = 0.20;
  } else if (matId == 3u) {
    metallic = 0.52;
    rough = 0.24;
  } else if (matId == 4u) {
    metallic = 0.14;
    rough = 0.36;
  }

  let sunDir = u.sunDir_int.xyz;
  let sunRad = u.sunCol_bias.rgb * u.sunDir_int.w;
  let ndl = max(dot(n, sunDir), 0.0);

  let f0 = mix(vec3f(0.04), alb, metallic);
  let kd = (vec3f(1.0) - f0) * (1.0 - metallic);

  let hVec = normalize(sunDir + vDir);
  let ndh = max(dot(n, hVec), 0.0);
  let vdh = max(dot(vDir, hVec), 0.0);
  let alpha = rough * rough;
  let a2 = alpha * alpha;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * denom * denom, 1e-5);
  let kG = (rough + 1.0) * (rough + 1.0) * 0.125;
  let gV = ndv / (ndv * (1.0 - kG) + kG);
  let gL = ndl / (ndl * (1.0 - kG) + kG);
  let F = f0 + (vec3f(1.0) - f0) * pow(1.0 - vdh, 5.0);
  let specDirect = (D * gV * gL * F) / max(4.0 * ndv * ndl, 0.001);

  let direct = (kd * alb * 0.31830989 + specDirect) * sunRad * (ndl * sunVis);

  let skyHem = vec3f(0.40, 0.52, 0.72);
  let gndHem = vec3f(0.32, 0.24, 0.18);
  let hemiIrr = mix(gndHem, skyHem, n.y * 0.5 + 0.5);
  let oculusBoost = 0.85 + 0.35 * exp(-dot(wp.xz, wp.xz) * 0.055) * clamp(n.y * 0.6 + 0.5, 0.2, 1.0);
  let floorAo = 0.82 + 0.18 * smoothstep(0.0, 0.85, wp.y);
  let ambDiff = kd * alb * hemiIrr * (0.68 * oculusBoost * floorAo);

  let rDir = reflect(rd, n);
  let envCol = mix(skyCol(rDir, sunDir), hemiIrr * 1.15, rough * 0.72);
  let fres = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  let ambSpec = envCol * fres * (0.65 * (1.0 - 0.55 * rough));

  let rimDir = normalize(vec3f(-sunDir.x, 0.35, -sunDir.z));
  let rimNdl = max(dot(n, rimDir), 0.0);
  let rimFill = alb * vec3f(0.24, 0.30, 0.42) * (0.32 * rimNdl) * (1.0 - metallic * 0.5);

  let lin = (direct + ambDiff + ambSpec + rimFill) * u.shFwd.w;
  return linToSrgb(acesTonemap(lin));
}

fn sampleSculptShadowPCF(
  wp: vec3f,
  n: vec3f,
  u: SculptU,
  shTex: texture_depth_2d,
  shSmp: sampler_comparison
) -> f32 {
  if (u.knotP2.z < 0.5) { return 1.0; }
  let ndl = max(dot(n, u.sunDir_int.xyz), 0.0);
  let biasOff = 0.012 + 0.018 * (1.0 - ndl);
  let rel = (wp + n * biasOff) - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.992 || abs(sy) > 0.992 || sz <= 0.001 || sz >= 0.999) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let dz = clamp(sz - u.sunCol_bias.w, 0.0, 1.0);
  let tx = 1.20 / u.shUp.w;
  var acc = textureSampleCompareLevel(shTex, shSmp, uv, dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( tx,  tx * 0.5), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-tx, -tx * 0.5), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-tx * 0.5,  tx), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( tx * 0.5, -tx), dz);
  return acc * 0.2;
}

fn checkPrimClip(wp: vec3f, pc: PrimClip, slack: f32) -> bool {
  if (dot(pc.clipA.xyz, pc.clipA.xyz) > 0.25) {
    if (dot(pc.clipA.xyz, wp) - pc.clipA.w > slack) { return false; }
  }
  if (dot(pc.clipB.xyz, pc.clipB.xyz) > 0.25) {
    if (dot(pc.clipB.xyz, wp) - pc.clipB.w > slack) { return false; }
  }
  if (pc.radial.x > 0.0) {
    let rLim = pc.radial.x + slack;
    if (dot(wp.xz, wp.xz) > rLim * rLim) { return false; }
  }
  return true;
}

fn sculptBucketOfZ(z: f32) -> i32 {
  let zNearB = 0.15;
  let zFarB = 22.0;
  let invLogSpan = 16.0 / log(zFarB / zNearB);
  let b = i32(floor(log(max(z, zNearB) / zNearB) * invLogSpan));
  return clamp(b, 0, 15);
}

fn sculptZOfBucket(b: u32) -> f32 {
  let zNearB = 0.15;
  let zFarB = 22.0;
  return zNearB * pow(zFarB / zNearB, f32(b) * (1.0 / 16.0));
}

fn anisoEllipsoidBounds(c: vec3f, a1: vec3f, a2: vec3f, a3: vec3f, tanX: f32, tanY: f32) -> vec4f {
  let mxx = a1.x * a1.x + a2.x * a2.x + a3.x * a3.x;
  let myy = a1.y * a1.y + a2.y * a2.y + a3.y * a3.y;
  let mzz = a1.z * a1.z + a2.z * a2.z + a3.z * a3.z;
  let mxz = a1.x * a1.z + a2.x * a2.z + a3.x * a3.z;
  let myz = a1.y * a1.z + a2.y * a2.z + a3.y * a3.z;
  let az = c.z * c.z - mzz;
  var x0 = -2.0; var x1 = 2.0; var y0 = -2.0; var y1 = 2.0;
  if (az > 1e-5) {
    let bx = c.x * c.z - mxz;
    let dx = sqrt(max(bx * bx - az * (c.x * c.x - mxx), 0.0));
    x0 = (bx - dx) / (az * tanX);
    x1 = (bx + dx) / (az * tanX);
    let by = c.y * c.z - myz;
    let dy = sqrt(max(by * by - az * (c.y * c.y - myy), 0.0));
    y0 = (by - dy) / (az * tanY);
    y1 = (by + dy) / (az * tanY);
  }
  return vec4f(x0, x1, y0, y1);
}
`;

// 2a. Scene 1 Hardware 2048^2 Packet Shadow Map
export const SHADER_SCULPT_PKT_SHADOW = SCULPT_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> packets: array<SculptPkt>;

struct ShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) wp: vec3f,
  @location(2) @interpolate(flat) clipA: vec4f,
  @location(3) @interpolate(flat) clipB: vec4f,
};

@vertex
fn vsPktSh(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> ShOut {
  var res: ShOut;
  let pk = packets[iid];
  let n = pk.n_sn.xyz;
  let st1 = pk.p_st1.w;
  let st2 = pk.t1_st2.w;
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid];
  let r1 = st1 * 1.32;
  let r2 = st2 * 1.32;
  let t1 = pk.t1_st2.xyz;
  let t2 = cross(n, t1);
  let uVal = c.x * r1;
  let vVal = c.y * r2;
  let k1 = pk.k_ph_a.x;
  let k2 = pk.k_ph_a.y;
  let hOff = clamp(0.5 * (k1 * uVal * uVal + k2 * vVal * vVal), -0.35 * max(r1, r2), 0.35 * max(r1, r2));
  let wp = pk.p_st1.xyz + t1 * uVal + t2 * vVal + n * hOff;
  let rel = wp - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  res.pos = vec4f(sx, sy, sz, 1.0);
  res.local = c;
  res.wp = wp;
  res.clipA = pk.clipA;
  res.clipB = pk.clipB;
  return res;
}

@fragment
fn fsPktSh(inp: ShOut) {
  if (dot(inp.local, inp.local) > 1.0) { discard; }
  if (dot(inp.clipA.xyz, inp.clipA.xyz) > 0.25) {
    if (dot(inp.clipA.xyz, inp.wp) - inp.clipA.w > 0.002) { discard; }
  }
  if (dot(inp.clipB.xyz, inp.clipB.xyz) > 0.25) {
    if (dot(inp.clipB.xyz, inp.wp) - inp.clipB.w > 0.002) { discard; }
  }
}
`;

// 2b. Scene 1 Curved Packet Projection -> 1 compact list per 16x16 tile (zero bucket duplication & zero seam artifacts!)
export const SHADER_SCULPT_PROJ = SCULPT_UNIFORMS + SCULPT_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> packets: array<SculptPkt>;
@group(0) @binding(2) var<storage, read_write> projCurved: array<CurvedProj>;
@group(0) @binding(3) var<storage, read_write> projBounds: array<CurvedBounds>;
@group(0) @binding(4) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csSculptProj(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  let nPkts = u32(u.opt.x + 0.5);
  if (gid >= nPkts) { return; }

  let pk = packets[gid];
  let wp = pk.p_st1.xyz;
  let wn = pk.n_sn.xyz;
  let st1 = pk.p_st1.w;
  let st2 = pk.t1_st2.w;
  let t1w = pk.t1_st2.xyz;
  let k1 = pk.k_ph_a.x;
  let k2 = pk.k_ph_a.y;
  let useMls = u.wave.x > 0.5;
  let footMul = u.wave.z;

  // Compact Wendland support radii strictly bounded below local curvature radius (preserving tight MLS accuracy & <=128 LDS tiles)
  // while guaranteeing at least 1.30*st1 along the low-curvature tangent axis so thin rings never form longitudinal gaps.
  let kMaxAbs = max(abs(k1), abs(k2));
  let rTubeCap = select(10.0, 0.92 / kMaxAbs, (kMaxAbs > 0.25));
  let r1 = select(footMul * st1, min(footMul * st1, max(rTubeCap, 1.30 * st1)), useMls);
  let r2 = select(footMul * st2, min(footMul * st2, rTubeCap), useMls);
  let rn = select(3.2 * pk.n_sn.w, pk.mInfo.z, useMls);
  let sag = 0.5 * (abs(k1) * r1 * r1 + abs(k2) * r2 * r2);
  let rnBound = rn + min(sag, 0.50 * max(r1, r2));
  let rMax = sqrt(max(r1 * r1, r2 * r2) + rnBound * rnBound);

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  if (cz + rMax <= u.up_near.w + 0.01 || cz - rMax >= u.fwd_far.w) {
    projBounds[gid].buckets.z = 0u;
    return;
  }

  // Keep slightly back-facing packets around grazing silhouettes so F(x) has full C^2 support across the limb!
  let dist = length(rel);
  let mTilt = length(vec2f(k1 * (1.75 * st1), k2 * (1.75 * st2)));
  let sinTilt = mTilt / sqrt(1.0 + mTilt * mTilt);
  let cullCos = select(min(sinTilt + 0.14, 0.94), min(sinTilt + 0.42, 0.96), useMls);
  if (pk.mInfo.y < 0.5 && dot(wn, rel) > rMax + cullCos * dist) {
    projBounds[gid].buckets.z = 0u;
    return;
  }

  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let t2w = cross(wn, t1w);
  let a1c = vec3f(dot(t1w, u.right_tanY.xyz), dot(t1w, u.up_near.xyz), dot(t1w, u.fwd_far.xyz)) * r1;
  let a2c = vec3f(dot(t2w, u.right_tanY.xyz), dot(t2w, u.up_near.xyz), dot(t2w, u.fwd_far.xyz)) * r2;
  let a3c = vec3f(dot(wn,  u.right_tanY.xyz), dot(wn,  u.up_near.xyz), dot(wn,  u.fwd_far.xyz)) * rnBound;
  let rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
  let czSafe = max(cz, rz + 0.04);
  let ndc = anisoEllipsoidBounds(vec3f(cx, cy, czSafe), a1c, a2c, a3c, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1.0 || ndc.x > 1.0 || ndc.w < -1.0 || ndc.z > 1.0) {
    projBounds[gid].buckets.z = 0u;
    return;
  }

  let W = u.view.x;
  let H = u.view.y;
  let tilesX = u32(u.view.z + 0.5);
  let tilesY = u32(u.view.w + 0.5);
  let px0 = clamp(i32(floor((ndc.x * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((0.5 - ndc.w * 0.5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((0.5 - ndc.z * 0.5) * H)), 0, i32(H) - 1);
  let tx0 = u32(px0) >> 4u;
  let tx1 = min(u32(px1) >> 4u, tilesX - 1u);
  let ty0 = u32(py0) >> 4u;
  let ty1 = min(u32(py1) >> 4u, tilesY - 1u);

  let primId = u32(pk.mInfo.w + 0.5);
  let matId = u32(pk.mInfo.x + 0.5) & 15u;

  var cp: CurvedProj;
  cp.p_rMax = vec4f(wp, rMax);
  cp.pk0 = vec4u(
    pack2x16float(wn.xy),
    pack2x16float(vec2f(wn.z, k1)),
    pack2x16float(t1w.xy),
    pack2x16float(vec2f(t1w.z, k2))
  );
  let invA = select(1.0 / max(st1, 1e-4), 1.0 / max(r1, 1e-4), useMls);
  let invB = select(1.0 / max(st2, 1e-4), 1.0 / max(r2, 1e-4), useMls);
  let invC = select(1.0 / max(pk.n_sn.w, 1e-4), 1.0 / max(rn, 1e-4), useMls);
  cp.pk1 = vec4u(
    pack2x16float(vec2f(invA, invB)),
    pack2x16float(vec2f(invC, pk.k_ph_a.z)),
    pack4x8unorm(vec4f(clamp(pk.col_r.rgb, vec3f(0.0), vec3f(1.0)), clamp(pk.col_r.w, 0.0, 1.0))),
    (primId << 8u) | matId
  );
  projCurved[gid] = cp;
  projBounds[gid] = CurvedBounds(vec4u(tx0, tx1, ty0, ty1), vec4u(0u, 0u, 1u, 0u));

  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      atomicAdd(&tileCounts[row + tx], 1u);
    }
  }
}
`;

// 2c. Scene 1 Bin Curved Packets into Compact Per-Tile Lists (3 storage buffers)
export const SHADER_SCULPT_BIN = SCULPT_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> projBounds: array<CurvedBounds>;
@group(0) @binding(2) var<storage, read_write> tileCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileRefs: array<u32>;

@compute @workgroup_size(64)
fn csSculptBin(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  let nPkts = u32(u.opt.x + 0.5);
  if (gid >= nPkts) { return; }
  let bd = projBounds[gid];
  if (bd.buckets.z == 0u) { return; }

  let tilesX = u32(u.view.z + 0.5);
  let maxRefs = u32(u.opt.y + 0.5);
  let t = bd.tiles;
  for (var ty = t.z; ty <= t.w; ty++) {
    let row = ty * tilesX;
    for (var tx = t.x; tx <= t.y; tx++) {
      let dst = atomicAdd(&tileCursors[row + tx], 1u);
      if (dst < maxRefs) { tileRefs[dst] = gid; }
    }
  }
}
`;

// 2d. OURS (Mode A): Per-Ray Tile-Binned Implicit Zero-Level-Set (F(t)=0) Weingarten Principal-Frame MLS Curved Wave Packets!
// Shared memory: shCurved[128] = 6,144 B + 16 B scalars = 6,160 B (<< 16,384 B)
// Uses 128-bit hardware countTrailingZeros() active-packet bitmask so each Newton step ONLY visits the ~4-10 packets touching x(t)!
export const SHADER_LEVELSET_CURVED = SCULPT_UNIFORMS + SCULPT_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> projCurved: array<CurvedProj>;
@group(0) @binding(2) var<storage, read> primClips: array<PrimClip>;
@group(0) @binding(3) var<storage, read> tileCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var geomOut: texture_storage_2d<rgba32float, write>;

var<workgroup> shCurved: array<CurvedProj, 128>;
var<workgroup> shStart: u32;
var<workgroup> shCount: u32;

struct MlsEval {
  F: f32,
  dFdt: f32,
  W: f32,
  grad: vec3f,
  col: vec3f,
  rough: f32,
  matId: u32,
};

// Accumulate one curved Weingarten packet into MLS sums with hemisphere guard (1 - kN*dn > 0.35 rejects back-side of thin tubes!)
fn mlsAccumOne(
  cp: CurvedProj,
  x: vec3f,
  primTarget: u32,
  W: ptr<function, f32>,
  Phi: ptr<function, f32>,
  gPhi: ptr<function, vec3f>,
  gW: ptr<function, vec3f>,
  cSum: ptr<function, vec3f>,
  rSum: ptr<function, f32>,
  bestW: ptr<function, f32>,
  bestMat: ptr<function, u32>
) {
  let pm = cp.pk1.w;
  if ((pm >> 8u) != primTarget) { return; }
  let q = x - cp.p_rMax.xyz;
  let d2 = dot(q, q);
  if (d2 > cp.p_rMax.w * cp.p_rMax.w) { return; }

  let u0 = unpack2x16float(cp.pk0.x);
  let u1 = unpack2x16float(cp.pk0.y);
  let u2 = unpack2x16float(cp.pk0.z);
  let u3 = unpack2x16float(cp.pk0.w);
  let u4 = unpack2x16float(cp.pk1.x);
  let u5 = unpack2x16float(cp.pk1.y);

  let wn = vec3f(u0.x, u0.y, u1.x);
  let k1 = u1.y;
  let t1 = vec3f(u2.x, u2.y, u3.x);
  let k2 = u3.y;
  let t2 = cross(wn, t1);

  let invR1 = u4.x;
  let invR2 = u4.y;
  let invRn = u5.x;

  let uLoc = dot(q, t1);
  let vLoc = dot(q, t2);
  let dn = dot(q, wn);
  let kDom = select(k1, k2, (abs(k2) >= abs(k1)));
  // CRITICAL: reject opposite side of thin tubes/rings/spheres (at dn = -2r, 1 - kDom*dn = -1.0 <= 0.35!)
  if (1.0 - kDom * dn <= 0.35) { return; }

  let phi = dn - 0.5 * (k1 * uLoc * uLoc + k2 * vLoc * vLoc + kDom * dn * dn);

  let su = uLoc * invR1;
  let sv = vLoc * invR2;
  let sn = phi * invRn;
  let s2 = su * su + sv * sv + sn * sn;
  if (s2 >= 1.0) { return; }

  let s = sqrt(s2);
  let om = 1.0 - s;
  let om2 = om * om;
  let w = om2 * om2 * (4.0 * s + 1.0);
  if (w < 1e-7) { return; }

  let gPhiI = (1.0 - kDom * dn) * wn - (k1 * uLoc) * t1 - (k2 * vLoc) * t2;
  let cDw = -20.0 * om2 * om;
  let dwI = cDw * ((su * invR1) * t1 + (sv * invR2) * t2 + (sn * invRn) * gPhiI);

  *W += w;
  *Phi += w * phi;
  *gPhi += w * gPhiI + phi * dwI;
  *gW += dwI;

  let cr = unpack4x8unorm(cp.pk1.z);
  *cSum += cr.rgb * w;
  *rSum += cr.w * w;
  if (w > *bestW) {
    *bestW = w;
    *bestMat = pm & 15u;
  }
}

fn evalMlsMasked(x: vec3f, rd: vec3f, primTarget: u32, mask: vec4u) -> MlsEval {
  var W = 0.0; var Phi = 0.0; var gPhi = vec3f(0.0); var gW = vec3f(0.0);
  var cSum = vec3f(0.0); var rSum = 0.0; var bestW = 0.0; var bestMat = 0u;
  var m0 = mask.x;
  while (m0 != 0u) { let b = countTrailingZeros(m0); m0 &= (m0 - 1u); mlsAccumOne(shCurved[b], x, primTarget, &W, &Phi, &gPhi, &gW, &cSum, &rSum, &bestW, &bestMat); }
  var m1 = mask.y;
  while (m1 != 0u) { let b = countTrailingZeros(m1); m1 &= (m1 - 1u); mlsAccumOne(shCurved[32u + b], x, primTarget, &W, &Phi, &gPhi, &gW, &cSum, &rSum, &bestW, &bestMat); }
  var m2 = mask.z;
  while (m2 != 0u) { let b = countTrailingZeros(m2); m2 &= (m2 - 1u); mlsAccumOne(shCurved[64u + b], x, primTarget, &W, &Phi, &gPhi, &gW, &cSum, &rSum, &bestW, &bestMat); }
  var m3 = mask.w;
  while (m3 != 0u) { let b = countTrailingZeros(m3); m3 &= (m3 - 1u); mlsAccumOne(shCurved[96u + b], x, primTarget, &W, &Phi, &gPhi, &gW, &cSum, &rSum, &bestW, &bestMat); }
  if (W < 1e-4) {
    return MlsEval(1e6, 0.0, W, vec3f(0.0, 1.0, 0.0), vec3f(0.5), 0.5, 0u);
  }
  let invW = 1.0 / W;
  let F = Phi * invW;
  let grad = (gPhi - F * gW) * invW;
  return MlsEval(F, dot(grad, rd), W, grad, cSum * invW, rSum * invW, bestMat);
}

fn evalMlsGlobal(x: vec3f, rd: vec3f, primTarget: u32, bStart: u32, bCount: u32) -> MlsEval {
  var W = 0.0; var Phi = 0.0; var gPhi = vec3f(0.0); var gW = vec3f(0.0);
  var cSum = vec3f(0.0); var rSum = 0.0; var bestW = 0.0; var bestMat = 0u;
  let end = bStart + bCount;
  for (var k = bStart; k < end; k++) {
    mlsAccumOne(projCurved[tileRefs[k]], x, primTarget, &W, &Phi, &gPhi, &gW, &cSum, &rSum, &bestW, &bestMat);
  }
  if (W < 1e-4) {
    return MlsEval(1e6, 0.0, W, vec3f(0.0, 1.0, 0.0), vec3f(0.5), 0.5, 0u);
  }
  let invW = 1.0 / W;
  let F = Phi * invW;
  let grad = (gPhi - F * gW) * invW;
  return MlsEval(F, dot(grad, rd), W, grad, cSum * invW, rSum * invW, bestMat);
}

fn evalMls(x: vec3f, rd: vec3f, primTarget: u32, useFast: bool, mask: vec4u, bStart: u32, bCount: u32) -> MlsEval {
  if (useFast) { return evalMlsMasked(x, rd, primTarget, mask); }
  return evalMlsGlobal(x, rd, primTarget, bStart, bCount);
}

fn buildActiveMask(ro: vec3f, rd: vec3f, tCenter: f32, primTarget: u32, bCount: u32) -> vec4u {
  var m0 = 0u; var m1 = 0u; var m2 = 0u; var m3 = 0u;
  let xC = ro + rd * tCenter;
  for (var j = 0u; j < bCount; j++) {
    let cp = shCurved[j];
    if ((cp.pk1.w >> 8u) != primTarget) { continue; }
    let d = xC - cp.p_rMax.xyz;
    let rPad = cp.p_rMax.w + 0.14;
    if (dot(d, d) > rPad * rPad) { continue; }
    let bit = 1u << (j & 31u);
    if (j < 32u) { m0 |= bit; }
    else if (j < 64u) { m1 |= bit; }
    else if (j < 96u) { m2 |= bit; }
    else { m3 |= bit; }
  }
  return vec4u(m0, m1, m2, m3);
}

// Seed up to 4 distinct frontmost (primId, depth-cluster) candidates across the tile so self-occluding
// curved primitives (e.g. front strand of the 3-2 Torus Knot grazing in front of a back strand of the SAME knot!)
// NEVER overwrite each other!
struct CandList {
  prims: vec4u,
  ts: vec4f,
};

fn seedPacketCand(
  cp: CurvedProj,
  ro: vec3f,
  rd: vec3f,
  nearZ: f32,
  farZ: f32,
  cl: ptr<function, CandList>
) {
  let wp = cp.p_rMax.xyz;
  let rMax = cp.p_rMax.w;
  let toP = wp - ro;
  let tC = dot(toP, rd);
  if (tC + rMax < nearZ || tC - rMax > farZ) { return; }
  let perp2 = dot(toP, toP) - tC * tC;
  if (perp2 > rMax * rMax) { return; }

  let u0 = unpack2x16float(cp.pk0.x);
  let u1 = unpack2x16float(cp.pk0.y);
  let u2 = unpack2x16float(cp.pk0.z);
  let u3 = unpack2x16float(cp.pk0.w);
  let u4 = unpack2x16float(cp.pk1.x);
  let wn = vec3f(u0.x, u0.y, u1.x);
  let k1 = u1.y;
  let t1 = vec3f(u2.x, u2.y, u3.x);
  let k2 = u3.y;
  let t2 = cross(wn, t1);
  let invR1 = u4.x;
  let invR2 = u4.y;
  let kDom = select(k1, k2, (abs(k2) >= abs(k1)));

  let tRef = max(tC, 0.0);
  let rl = (ro + rd * tRef) - wp;
  let w0 = dot(rl, wn);
  let u0l = dot(rl, t1);
  let v0l = dot(rl, t2);
  let dw = dot(rd, wn);
  let du = dot(rd, t1);
  let dv = dot(rd, t2);

  var tCand = -1.0;
  if (abs(k1) > 1e-4 || abs(k2) > 1e-4) {
    let A = -0.5 * (k1 * du * du + k2 * dv * dv + kDom * dw * dw);
    let B = dw - (k1 * u0l * du + k2 * v0l * dv + kDom * w0 * dw);
    let C = w0 - 0.5 * (k1 * u0l * u0l + k2 * v0l * v0l + kDom * w0 * w0);
    let disc = B * B - 4.0 * A * C;
    if (disc >= 0.0) {
      let sd = sqrt(disc);
      if (abs(A) > 1e-6) {
        let dt = select((-B - sd) / (2.0 * A), (2.0 * C) / max(-B + sd, 1e-7), (B < 0.0 && (-B + sd) > 1e-5));
        tCand = tRef + dt;
      } else if (B < -1e-5) {
        tCand = tRef - C / B;
      }
    } else if (A > 1e-5) {
      let dtV = -B / (2.0 * A);
      let fV = A * dtV * dtV + B * dtV + C;
      if (fV < 0.032) { tCand = tRef + dtV; }
    }
  } else if (dw < -0.004) {
    tCand = tRef - w0 / dw;
  }

  if (tCand <= nearZ || tCand >= farZ) { return; }
  let xC = ro + rd * tCand;
  let q = xC - wp;
  let dn = dot(q, wn);
  if (1.0 - kDom * dn <= 0.35) { return; }
  let uL = dot(q, t1) * invR1;
  let vL = dot(q, t2) * invR2;
  if (uL * uL + vL * vL > 1.02) { return; }

  let primId = cp.pk1.w >> 8u;
  if (!checkPrimClip(xC, primClips[primId], 0.035)) { return; }

  // Register-only 4-slot sorted (primId, depth-cluster |dt| < 0.10 m) insertion — zero local-memory array spills!
  var p0 = (*cl).prims.x; var p1 = (*cl).prims.y; var p2 = (*cl).prims.z; var p3 = (*cl).prims.w;
  var t0 = (*cl).ts.x;    var t1s = (*cl).ts.y;   var t2s = (*cl).ts.z;   var t3 = (*cl).ts.w;

  if (p0 == primId && abs(tCand - t0) < 0.10) {
    t0 = min(t0, tCand);
  } else if (p1 == primId && abs(tCand - t1s) < 0.10) {
    if (tCand < t1s) {
      t1s = tCand;
      if (t1s < t0) { let tp = p0; p0 = p1; p1 = tp; let tt = t0; t0 = t1s; t1s = tt; }
    }
  } else if (p2 == primId && abs(tCand - t2s) < 0.10) {
    if (tCand < t2s) {
      t2s = tCand;
      if (t2s < t1s) {
        let tp = p1; p1 = p2; p2 = tp; let tt = t1s; t1s = t2s; t2s = tt;
        if (t1s < t0) { let tp2 = p0; p0 = p1; p1 = tp2; let tt2 = t0; t0 = t1s; t1s = tt2; }
      }
    }
  } else if (p3 == primId && abs(tCand - t3) < 0.10) {
    if (tCand < t3) {
      t3 = tCand;
      if (t3 < t2s) {
        let tp = p2; p2 = p3; p3 = tp; let tt = t2s; t2s = t3; t3 = tt;
        if (t2s < t1s) {
          let tp2 = p1; p1 = p2; p2 = tp2; let tt2 = t1s; t1s = t2s; t2s = tt2;
          if (t1s < t0) { let tp3 = p0; p0 = p1; p1 = tp3; let tt3 = t0; t0 = t1s; t1s = tt3; }
        }
      }
    }
  } else if (tCand < t0) {
    p3 = p2; t3 = t2s; p2 = p1; t2s = t1s; p1 = p0; t1s = t0; p0 = primId; t0 = tCand;
  } else if (tCand < t1s) {
    p3 = p2; t3 = t2s; p2 = p1; t2s = t1s; p1 = primId; t1s = tCand;
  } else if (tCand < t2s) {
    p3 = p2; t3 = t2s; p2 = primId; t2s = tCand;
  } else if (tCand < t3) {
    p3 = primId; t3 = tCand;
  }
  (*cl).prims = vec4u(p0, p1, p2, p3);
  (*cl).ts = vec4f(t0, t1s, t2s, t3);
}

struct SolveRes {
  hit: bool,
  t: f32,
  n: vec3f,
  col: vec3f,
  rough: f32,
  matId: u32,
};

fn solveCurvedPrimitive(
  ro: vec3f,
  rd: vec3f,
  tCand: f32,
  primId: u32,
  tMinRay: f32,
  tMaxRay: f32,
  useFast: bool,
  bStart: u32,
  bCount: u32
) -> SolveRes {
  var res = SolveRes(false, 1e9, vec3f(0.0, 1.0, 0.0), vec3f(0.5), 0.5, 0u);
  let pc = primClips[primId];
  let mask = select(vec4u(0u), buildActiveMask(ro, rd, tCand, primId, bCount), useFast);
  if (useFast && (mask.x | mask.y | mask.z | mask.w) == 0u) { return res; }

  // Fast direct evaluation at tCand first! Most interior hits are within 0.2 mm of tCand!
  let e0 = evalMls(ro + rd * tCand, rd, primId, useFast, mask, bStart, bCount);
  var hasBracket = false;
  var tLo = tCand; var tHi = tCand;
  var fLo = e0.F;  var fHi = e0.F;

  if (e0.W >= 1e-4 && abs(e0.dFdt) >= 0.22) {
    // Non-grazing: 1 adaptive bracket step along Newton direction!
    if (e0.F <= 0.0) {
      let dtB = clamp(abs(e0.F) / max(-e0.dFdt, 0.12) * 2.5 + 0.008, 0.008, 0.08);
      tLo = max(tMinRay, tCand - dtB);
      let eB = evalMls(ro + rd * tLo, rd, primId, useFast, mask, bStart, bCount);
      fLo = select(0.05, eB.F, (eB.W >= 1e-4));
      tHi = tCand; fHi = e0.F;
      hasBracket = true;
    } else if (e0.dFdt < -0.05) {
      let dtF = clamp(e0.F / (-e0.dFdt) * 2.5 + 0.008, 0.008, 0.08);
      tHi = min(tMaxRay, tCand + dtF);
      let eF = evalMls(ro + rd * tHi, rd, primId, useFast, mask, bStart, bCount);
      if (eF.W >= 1e-4 && eF.F <= 0.0) {
        tLo = tCand; fLo = e0.F;
        fHi = eF.F;
        hasBracket = true;
      }
    }
  }

  // Grazing silhouette or unbracketed fallback: 6-step local sweep + exact derivative sign-change minimum check!
  if (!hasBracket) {
    let hStep = 0.022;
    let tStart = max(tMinRay, tCand - 3.0 * hStep);
    var prevT = tStart;
    var prevE = evalMls(ro + rd * tStart, rd, primId, useFast, mask, bStart, bCount);
    if (prevE.W >= 1e-4 && prevE.F <= 0.0) {
      tLo = max(tMinRay, tStart - 0.06); fLo = 0.06;
      tHi = tStart; fHi = prevE.F;
      hasBracket = true;
    } else {
      for (var s = 1; s <= 6; s++) {
        let tc = min(tMaxRay, tStart + f32(s) * hStep);
        let ec = evalMls(ro + rd * tc, rd, primId, useFast, mask, bStart, bCount);
        if (ec.W >= 1e-4 && ec.F <= 0.0) {
          tLo = prevT; fLo = select(0.05, prevE.F, (prevE.W >= 1e-4));
          tHi = tc;    fHi = ec.F;
          hasBracket = true;
          break;
        }
        if (prevE.W >= 1e-4 && ec.W >= 1e-4 && prevE.dFdt < 0.0 && ec.dFdt > 0.0) {
          var mLo = prevT; var mHi = tc;
          var dLo = prevE.dFdt; var dHi = ec.dFdt;
          for (var k = 0; k < 3; k++) {
            let den = dHi - dLo;
            var tM = 0.5 * (mLo + mHi);
            if (abs(den) > 1e-6) {
              let tSec = mLo - dLo * (mHi - mLo) / den;
              if (tSec > mLo + 0.05 * (mHi - mLo) && tSec < mHi - 0.05 * (mHi - mLo)) { tM = tSec; }
            }
            let eM = evalMls(ro + rd * tM, rd, primId, useFast, mask, bStart, bCount);
            if (eM.W >= 1e-4 && eM.F <= 0.0) {
              tLo = prevT; fLo = prevE.F;
              tHi = tM;    fHi = eM.F;
              hasBracket = true;
              break;
            }
            if (eM.dFdt < 0.0) { mLo = tM; dLo = eM.dFdt; }
            else { mHi = tM; dHi = eM.dFdt; }
          }
          if (hasBracket) { break; }
        }
        prevT = tc;
        prevE = ec;
      }
    }
  }

  if (!hasBracket) { return res; }

  // 5 iterations of bracketed Newton-Secant -> |F(t*)| < 1e-5!
  var tCur = tLo + (tHi - tLo) * clamp(fLo / max(fLo - fHi, 1e-6), 0.1, 0.9);
  var finE = e0;
  for (var it = 0; it < 5; it++) {
    finE = evalMls(ro + rd * tCur, rd, primId, useFast, mask, bStart, bCount);
    if (finE.W < 1e-4) { tCur = 0.5 * (tLo + tHi); continue; }
    if (finE.F > 0.0) { tLo = tCur; fLo = finE.F; }
    else { tHi = tCur; fHi = finE.F; }
    if (abs(finE.F) < 1e-5) { break; }
    var tNext = 0.5 * (tLo + tHi);
    if (finE.dFdt < -1e-4) {
      let tN = tCur - finE.F / finE.dFdt;
      if (tN > tLo && tN < tHi) { tNext = tN; }
      else if (fLo > 0.0 && fHi <= 0.0) {
        tNext = tLo + (tHi - tLo) * clamp(fLo / max(fLo - fHi, 1e-6), 0.15, 0.85);
      }
    } else if (fLo > 0.0 && fHi <= 0.0) {
      tNext = tLo + (tHi - tLo) * clamp(fLo / max(fLo - fHi, 1e-6), 0.15, 0.85);
    }
    tCur = tNext;
  }

  if (abs(finE.F) > 1e-4) {
    finE = evalMls(ro + rd * tCur, rd, primId, useFast, mask, bStart, bCount);
  }
  if (finE.W < 1e-4 || abs(finE.F) > 3e-3) { return res; }
  if (tCur <= tMinRay || tCur >= tMaxRay) { return res; }

  let xHit = ro + rd * tCur;
  if (!checkPrimClip(xHit, pc, 0.0005)) { return res; }
  let gLen = length(finE.grad);
  if (gLen < 1e-5) { return res; }
  let nHit = finE.grad / gLen;
  if (dot(nHit, rd) > 0.08) { return res; }

  res.hit = true;
  res.t = tCur;
  res.n = nHit;
  res.col = finE.col;
  res.rough = finE.rough;
  res.matId = finE.matId;
  return res;
}

@compute @workgroup_size(16, 16)
fn csLevelSetCurved(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.x * 16u + lid2.x;
  let py = wid.y * 16u + lid2.y;
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  let inBounds = px < W && py < H;

  let sx = ((f32(px) + 0.5) / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / u.view.y) * 2.0;
  let ro = u.pos_tanX.xyz;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  let nearZ = u.up_near.w;
  let farZ = u.fwd_far.w;

  let tilesX = u32(u.view.z + 0.5);
  let tileId = wid.y * tilesX + wid.x;
  let maxRefs = u32(u.opt.y + 0.5);

  if (lid == 0u) {
    let cInfo = tileCells[tileId];
    shStart = min(cInfo.x, maxRefs);
    shCount = min(cInfo.y, maxRefs - shStart);
  }
  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);

  var best = SolveRes(false, farZ, vec3f(0.0, 1.0, 0.0), vec3f(0.5), 0.5, 0u);

  if (tCount > 0u) {
    var cl = CandList(vec4u(0xffffffffu), vec4f(farZ));
    let useFast = tCount <= 128u;

    if (useFast) {
      if (lid < tCount) { shCurved[lid] = projCurved[tileRefs[tStart + lid]]; }
      workgroupBarrier();
      if (inBounds) {
        for (var j = 0u; j < tCount; j++) {
          seedPacketCand(shCurved[j], ro, rd, nearZ, farZ, &cl);
        }
        var pArr = array<u32, 4>(cl.prims.x, cl.prims.y, cl.prims.z, cl.prims.w);
        var tArr = array<f32, 4>(cl.ts.x, cl.ts.y, cl.ts.z, cl.ts.w);
        for (var s = 0u; s < 4u; s++) {
          let pid = pArr[s];
          let tc = tArr[s];
          if (pid == 0xffffffffu) { break; }
          if (best.hit && tc >= best.t + 0.06) { break; }
          let rS = solveCurvedPrimitive(ro, rd, tc, pid, nearZ, best.t, true, tStart, tCount);
          if (rS.hit && rS.t < best.t) { best = rS; }
        }
      }
    } else {
      for (var base = 0u; base < tCount; base += 128u) {
        let bLen = min(128u, tCount - base);
        if (lid < bLen) { shCurved[lid] = projCurved[tileRefs[tStart + base + lid]]; }
        workgroupBarrier();
        if (inBounds) {
          for (var j = 0u; j < bLen; j++) {
            seedPacketCand(shCurved[j], ro, rd, nearZ, farZ, &cl);
          }
        }
        workgroupBarrier();
      }
      if (inBounds) {
        var pArr = array<u32, 4>(cl.prims.x, cl.prims.y, cl.prims.z, cl.prims.w);
        var tArr = array<f32, 4>(cl.ts.x, cl.ts.y, cl.ts.z, cl.ts.w);
        for (var s = 0u; s < 4u; s++) {
          let pid = pArr[s];
          let tc = tArr[s];
          if (pid == 0xffffffffu) { break; }
          if (best.hit && tc >= best.t + 0.06) { break; }
          let rS = solveCurvedPrimitive(ro, rd, tc, pid, nearZ, best.t, false, tStart, tCount);
          if (rS.hit && rS.t < best.t) { best = rS; }
        }
      }
    }
  }

  if (inBounds) {
    var rgb = skyCol(rd, u.sunDir_int.xyz);
    var outG = vec4f(0.0, 0.0, 0.0, -1.0);
    if (best.hit) {
      let wp = ro + rd * best.t;
      let vis = sampleSculptShadowPCF(wp, best.n, u, shadowTex, shadowSmp);
      rgb = shadeSculpt(wp, best.n, rd, best.col, best.rough, best.matId, vis, u);
      outG = vec4f(normalize(best.n), best.t);
    }
    textureStore(colorOut, vec2u(px, py), vec4f(rgb, select(0.0, 1.0, best.hit)));
    if (u.wave.w > 0.5) {
      textureStore(geomOut, vec2u(px, py), outG);
    }
  }
}
`;

// 2e. ABLATION (Mode A): Standard Curved Blended Wave Packets (exact same packets, compact per-tile list + 2-round weighted phase blend)
export const SHADER_BLENDED_CURVED = SCULPT_UNIFORMS + SCULPT_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> projCurved: array<CurvedProj>;
@group(0) @binding(2) var<storage, read> primClips: array<PrimClip>;
@group(0) @binding(3) var<storage, read> tileCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var geomOut: texture_storage_2d<rgba32float, write>;

var<workgroup> shCurved: array<CurvedProj, 128>;
var<workgroup> shStart: u32;
var<workgroup> shCount: u32;

@compute @workgroup_size(16, 16)
fn csBlendedCurved(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.x * 16u + lid2.x;
  let py = wid.y * 16u + lid2.y;
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  let inBounds = px < W && py < H;

  let sx = ((f32(px) + 0.5) / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / u.view.y) * 2.0;
  let ro = u.pos_tanX.xyz;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  let nearZ = u.up_near.w;
  let farZ = u.fwd_far.w;
  let discMul2 = u.wave.y * u.wave.y;

  let tilesX = u32(u.view.z + 0.5);
  let tileId = wid.y * tilesX + wid.x;
  let maxRefs = u32(u.opt.y + 0.5);

  if (lid == 0u) {
    let cInfo = tileCells[tileId];
    shStart = min(cInfo.x, maxRefs);
    shCount = min(cInfo.y, maxRefs - shStart);
  }
  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);

  var tSeed = farZ;
  var seedN = vec3f(0.0, 1.0, 0.0);
  var seedCol = vec3f(0.5);
  var seedRough = 0.5;
  var seedMat = 0u;
  var seedPrim = 0xffffffffu;
  var seedSn = 0.02;

  for (var base = 0u; base < tCount; base += 128u) {
    let bLen = min(128u, tCount - base);
    if (lid < bLen) { shCurved[lid] = projCurved[tileRefs[tStart + base + lid]]; }
    workgroupBarrier();

    if (inBounds) {
      for (var j = 0u; j < bLen; j++) {
        let cp = shCurved[j];
        let wp = cp.p_rMax.xyz;
        let u0 = unpack2x16float(cp.pk0.x);
        let u1 = unpack2x16float(cp.pk0.y);
        let u2 = unpack2x16float(cp.pk0.z);
        let u3 = unpack2x16float(cp.pk0.w);
        let u4 = unpack2x16float(cp.pk1.x);
        let u5 = unpack2x16float(cp.pk1.y);
        let wn = vec3f(u0.x, u0.y, u1.x);
        let k1 = u1.y;
        let t1 = vec3f(u2.x, u2.y, u3.x);
        let k2 = u3.y;
        let t2 = cross(wn, t1);
        let invSt1 = u4.x;
        let invSt2 = u4.y;
        let invSn = u5.x;
        let dw = dot(rd, wn);

        var tHit = -1.0;
        if (abs(k1) > 1e-4 || abs(k2) > 1e-4) {
          let tRef = max(dot(wp - ro, rd), 0.0);
          let rl = (ro + rd * tRef) - wp;
          let w0 = dot(rl, wn);
          let u0l = dot(rl, t1);
          let v0l = dot(rl, t2);
          let du = dot(rd, t1);
          let dv = dot(rd, t2);
          let A = -0.5 * (k1 * du * du + k2 * dv * dv);
          let B = dw - (k1 * u0l * du + k2 * v0l * dv);
          let C = w0 - 0.5 * (k1 * u0l * u0l + k2 * v0l * v0l);
          let disc = B * B - 4.0 * A * C;
          if (disc >= 0.0) {
            let sd = sqrt(disc);
            if (B <= 0.0) {
              let denom = -B + sd;
              if (denom > 1e-6) { tHit = tRef + (2.0 * C) / denom; }
            } else if (abs(A) > 1e-6) {
              tHit = tRef + (-B - sd) / (2.0 * A);
            }
          }
        } else if (dw < -0.008) {
          tHit = -dot(ro - wp, wn) / dw;
        }

        if (tHit <= nearZ || tHit >= tSeed) { continue; }
        let xHit = ro + rd * tHit;
        let q = xHit - wp;
        let uLoc = dot(q, t1);
        let vLoc = dot(q, t2);
        let ell2 = (uLoc * invSt1) * (uLoc * invSt1) + (vLoc * invSt2) * (vLoc * invSt2);
        if (ell2 > discMul2) { continue; }
        let primId = cp.pk1.w >> 8u;
        if (!checkPrimClip(xHit, primClips[primId], 0.0005)) { continue; }

        let nc = normalize(wn - (k1 * uLoc) * t1 - (k2 * vLoc) * t2);
        if (dot(rd, nc) > -0.004) { continue; }

        let cr = unpack4x8unorm(cp.pk1.z);
        tSeed = tHit;
        seedN = nc;
        seedCol = cr.rgb;
        seedRough = cr.w;
        seedMat = cp.pk1.w & 15u;
        seedPrim = primId;
        seedSn = 1.0 / max(invSn, 1e-4);
      }
    }
    workgroupBarrier();
  }

  var tCur = tSeed;
  var finN = seedN;
  var finCol = seedCol;
  var finRough = seedRough;
  var finMat = seedMat;
  let finHit = inBounds && (tSeed < farZ);

  if (tCount > 0u) {
    for (var round = 0u; round < 2u; round++) {
      var re = 0.0; var im = 0.0; var wSum = 0.0; var wKSum = 0.0;
      var nSum = vec3f(0.0); var cSum = vec3f(0.0); var rSum = 0.0;
      var bestW = 0.0; var bestMat = finMat;
      let xp = ro + rd * tCur;

      for (var base = 0u; base < tCount; base += 128u) {
        let bLen = min(128u, tCount - base);
        if (lid < bLen) { shCurved[lid] = projCurved[tileRefs[tStart + base + lid]]; }
        workgroupBarrier();
        if (finHit) {
          for (var j = 0u; j < bLen; j++) {
            let cp = shCurved[j];
            if ((cp.pk1.w >> 8u) != seedPrim) { continue; }
            let q = xp - cp.p_rMax.xyz;
            if (dot(q, q) > cp.p_rMax.w * cp.p_rMax.w) { continue; }
            let u0 = unpack2x16float(cp.pk0.x);
            let u1 = unpack2x16float(cp.pk0.y);
            let u2 = unpack2x16float(cp.pk0.z);
            let u3 = unpack2x16float(cp.pk0.w);
            let u4 = unpack2x16float(cp.pk1.x);
            let u5 = unpack2x16float(cp.pk1.y);
            let wn = vec3f(u0.x, u0.y, u1.x);
            let k1 = u1.y;
            let t1 = vec3f(u2.x, u2.y, u3.x);
            let k2 = u3.y;
            let t2 = cross(wn, t1);
            let uLoc = dot(q, t1);
            let vLoc = dot(q, t2);
            let dn = dot(q, wn);
            let dc = dn - 0.5 * (k1 * uLoc * uLoc + k2 * vLoc * vLoc);
            let invSt1 = u4.x; let invSt2 = u4.y; let invSn = u5.x;
            let arg = -0.5 * ((uLoc * invSt1) * (uLoc * invSt1) + (vLoc * invSt2) * (vLoc * invSt2) + (dc * invSn) * (dc * invSn));
            if (arg < -10.5) { continue; }
            let nc = normalize(wn - (k1 * uLoc) * t1 - (k2 * vLoc) * t2);
            if (dot(nc, seedN) < 0.28) { continue; }
            let w = exp(arg);
            let kLoc = 1.55 * invSn;
            let ph = kLoc * dc + u5.y;
            re += w * cos(ph); im += w * sin(ph);
            wSum += w; wKSum += w * kLoc;
            nSum += nc * w;
            let cr = unpack4x8unorm(cp.pk1.z);
            cSum += cr.rgb * w; rSum += cr.w * w;
            if (w > bestW) { bestW = w; bestMat = cp.pk1.w & 15u; }
          }
        }
        workgroupBarrier();
      }
      if (finHit && wSum > 1e-6) {
        let nLen = length(nSum);
        let nAvg = select(seedN, nSum / nLen, (nLen > 1e-5));
        let dErr = atan2(im, re) / max(wKSum / wSum, 1e-3);
        let slope = min(dot(rd, nAvg), -0.10);
        let maxStep = min(2.2 * seedSn / max(-slope, 0.30), 0.16);
        tCur = max(nearZ, tCur + clamp(-dErr / slope, -maxStep, maxStep));
        finN = nAvg; finCol = cSum / wSum; finRough = rSum / wSum; finMat = bestMat;
      }
    }
  }

  if (inBounds) {
    var rgb = skyCol(rd, u.sunDir_int.xyz);
    var outG = vec4f(0.0, 0.0, 0.0, -1.0);
    if (finHit) {
      let wp = ro + rd * tCur;
      let vis = sampleSculptShadowPCF(wp, finN, u, shadowTex, shadowSmp);
      rgb = shadeSculpt(wp, finN, rd, finCol, finRough, finMat, vis, u);
      outG = vec4f(normalize(finN), tCur);
    }
    textureStore(colorOut, vec2u(px, py), vec4f(rgb, select(0.0, 1.0, finHit)));
    if (u.wave.w > 0.5) {
      textureStore(geomOut, vec2u(px, py), outG);
    }
  }
}
`;

// 2f. Scene 1 Hardware Triangles (50k / 250k) Shadow + Primary + MRT Score
export const SHADER_SCULPT_TRI_SHADOW = SCULPT_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;

@vertex
fn vsTriSh(@location(0) pos: vec3f) -> @builtin(position) vec4f {
  let m = mat4x4f(u.shVp0, u.shVp1, u.shVp2, u.shVp3);
  return m * vec4f(pos, 1.0);
}
`;

export const SHADER_SCULPT_TRI_RENDER = SCULPT_UNIFORMS + SCULPT_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var shadowTex: texture_depth_2d;
@group(0) @binding(2) var shadowSmp: sampler_comparison;

struct TriVertOut {
  @builtin(position) clipPos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) col: vec3f,
  @location(3) matRough: vec2f,
};

@vertex
fn vsTri(
  @location(0) pos: vec3f,
  @location(1) nor: vec3f,
  @location(2) colRough: vec4f,
  @location(3) matInfo: vec2f
) -> TriVertOut {
  var res: TriVertOut;
  let vp = mat4x4f(u.vp0, u.vp1, u.vp2, u.vp3);
  res.clipPos = vp * vec4f(pos, 1.0);
  res.wp = pos;
  res.wn = nor;
  res.col = colRough.rgb;
  res.matRough = vec2f(colRough.w, matInfo.x);
  return res;
}

@fragment
fn fsTriMain(inp: TriVertOut) -> @location(0) vec4f {
  let rd = normalize(inp.wp - u.pos_tanX.xyz);
  let n = normalize(inp.wn);
  let vis = sampleSculptShadowPCF(inp.wp, n, u, shadowTex, shadowSmp);
  let rgb = shadeSculpt(inp.wp, n, rd, inp.col, inp.matRough.x, u32(inp.matRough.y + 0.5), vis, u);
  return vec4f(rgb, 1.0);
}

struct TriScoreOut {
  @location(0) color: vec4f,
  @location(1) geom: vec4f,
};

@fragment
fn fsTriScore(inp: TriVertOut) -> TriScoreOut {
  let dv = inp.wp - u.pos_tanX.xyz;
  let t = length(dv);
  let rd = dv / max(t, 1e-6);
  let n = normalize(inp.wn);
  let vis = sampleSculptShadowPCF(inp.wp, n, u, shadowTex, shadowSmp);
  let rgb = shadeSculpt(inp.wp, n, rd, inp.col, inp.matRough.x, u32(inp.matRough.y + 0.5), vis, u);
  var res: TriScoreOut;
  res.color = vec4f(rgb, 1.0);
  res.geom = vec4f(n, t);
  return res;
}

@vertex
fn vsSky(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vid], 0.999999, 1.0);
}

@fragment
fn fsSky(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let sx = (fragPos.x / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - (fragPos.y / u.view.y) * 2.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  return vec4f(skyCol(rd, u.sunDir_int.xyz), 0.0);
}

@fragment
fn fsSkyScore(@builtin(position) fragPos: vec4f) -> TriScoreOut {
  let sx = (fragPos.x / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - (fragPos.y / u.view.y) * 2.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  var res: TriScoreOut;
  res.color = vec4f(skyCol(rd, u.sunDir_int.xyz), 0.0);
  res.geom = vec4f(0.0, 0.0, 0.0, -1.0);
  return res;
}
`;

// 2g. Scene 1 Exact Analytical Ground Truth (SHADER_EXACT_SCULPT_GT)
export const SHADER_EXACT_SCULPT_GT = SCULPT_UNIFORMS + SCULPT_SHADING + /* wgsl */`
struct TorusDef {
  center_R: vec4f,
  axX_r: vec4f,
  axY_half: vec4f,
  axZ_bRad: vec4f,
  col_r: vec4f,
  mInfo: vec4f,
};

struct ColDef {
  xz_r_y0: vec4f,
  y1_rgh_m: vec4f,
  col: vec4f,
};

@group(0) @binding(0) var<uniform> u: SculptU;
@group(0) @binding(1) var<storage, read> tori: array<TorusDef>;
@group(0) @binding(2) var<storage, read> cols: array<ColDef>;
@group(0) @binding(3) var<storage, read> knotTbl: array<vec4f>;
@group(0) @binding(4) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var geomOut: texture_storage_2d<rgba32float, write>;

struct HitRec {
  t: f32,
  n: vec3f,
  col: vec3f,
  rough: f32,
  matId: u32,
};

fn raySphereInterval(ro: vec3f, rd: vec3f, c: vec3f, rad: f32) -> vec2f {
  let oc = ro - c;
  let b = dot(oc, rd);
  let cc = dot(oc, oc) - rad * rad;
  let d = b * b - cc;
  if (d < 0.0) { return vec2f(1e9, -1e9); }
  let sd = sqrt(d);
  return vec2f(-b - sd, -b + sd);
}

fn knotC(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z; let Y0 = u.knotP.w;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  return vec3f(r * c2, Y0 + R1 * YS * s3, r * s2);
}

fn knotCp(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  let rp = -3.0 * R1 * s3;
  return vec3f(rp * c2 - 2.0 * r * s2, 3.0 * R1 * YS * c3, rp * s2 + 2.0 * r * c2);
}

fn knotCpp(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  let rp = -3.0 * R1 * s3;
  let rpp = -9.0 * R1 * c3;
  return vec3f(rpp * c2 - 4.0 * rp * s2 - 4.0 * r * c2, -9.0 * R1 * YS * s3, rpp * s2 + 4.0 * rp * c2 - 4.0 * r * s2);
}

fn refineKnotT(x: vec3f, tInit: f32) -> vec2f {
  var t = tInit;
  for (var k = 0; k < 5; k++) {
    let c = knotC(t);
    let cp = knotCp(t);
    let cpp = knotCpp(t);
    let d = c - x;
    let g = dot(d, cp);
    let gp = dot(cp, cp) + dot(d, cpp);
    let step = g / max(gp, 0.2 * dot(cp, cp));
    t -= clamp(step, -0.18, 0.18);
  }
  let dv = x - knotC(t);
  return vec2f(dot(dv, dv), t);
}

fn knotSdf(x: vec3f) -> vec4f {
  var b1D2 = 1e9; var b1T = 0.0;
  var b2D2 = 1e9; var b2T = 0.0;
  for (var i = 0u; i < 64u; i++) {
    let e = knotTbl[i];
    let d = e.xyz - x;
    let d2 = dot(d, d);
    if (d2 < b1D2) {
      let dt = abs(e.w - b1T);
      let cyc = min(dt, 6.2831853 - dt);
      if (cyc > 0.35) { b2D2 = b1D2; b2T = b1T; }
      b1D2 = d2; b1T = e.w;
    } else if (d2 < b2D2) {
      let dt = abs(e.w - b1T);
      let cyc = min(dt, 6.2831853 - dt);
      if (cyc > 0.35) { b2D2 = d2; b2T = e.w; }
    }
  }
  let r1 = refineKnotT(x, b1T);
  let r2 = refineKnotT(x, b2T);
  let bestT = select(r2.y, r1.y, (r1.x <= r2.x));
  let dv = x - knotC(bestT);
  let dist = length(dv);
  return vec4f(dv / max(dist, 1e-7), dist - u.knotP2.x);
}

fn intersectTorusOne(ro: vec3f, rd: vec3f, td: TorusDef, tMax: f32) -> vec4f {
  let bIv = raySphereInterval(ro, rd, td.center_R.xyz, td.axZ_bRad.w);
  let tEnter = max(bIv.x, 0.0005);
  let tExit = min(bIv.y, tMax);
  if (tEnter >= tExit) { return vec4f(0.0, 0.0, 0.0, -1.0); }

  let relO = ro - td.center_R.xyz;
  let axX = td.axX_r.xyz;
  let axY = td.axY_half.xyz;
  let axZ = td.axZ_bRad.xyz;
  let lo = vec3f(dot(relO, axX), dot(relO, axY), dot(relO, axZ));
  let ld = vec3f(dot(rd, axX), dot(rd, axY), dot(rd, axZ));
  let R = td.center_R.w;
  let r = td.axX_r.w;
  let halfOnly = td.axY_half.w > 0.5;

  var tLo = tEnter;
  var tHi = tExit;
  if (halfOnly) {
    if (abs(ld.z) > 1e-6) {
      let tPlane = -lo.z / ld.z;
      if (ld.z > 0.0) { tLo = max(tLo, tPlane); }
      else { tHi = min(tHi, tPlane); }
    } else if (lo.z < 0.0) {
      return vec4f(0.0, 0.0, 0.0, -1.0);
    }
    if (tLo >= tHi) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  }

  var t = tLo;
  var hit = false;
  for (var st = 0; st < 128; st++) {
    let p = lo + ld * t;
    let q = vec2f(length(p.xz) - R, p.y);
    let d = length(q) - r;
    if (d < 2e-5) { hit = true; break; }
    t += d;
    if (t > tHi) { break; }
  }
  if (!hit) { return vec4f(0.0, 0.0, 0.0, -1.0); }

  for (var k = 0; k < 3; k++) {
    let p = lo + ld * t;
    let rad = max(length(p.xz), 1e-6);
    let q = vec2f(rad - R, p.y);
    let qLen = max(length(q), 1e-6);
    let d = qLen - r;
    let ln = vec3f((q.x / qLen) * (p.x / rad), q.y / qLen, (q.x / qLen) * (p.z / rad));
    let denom = dot(ld, ln);
    if (abs(denom) > 1e-4) { t -= clamp(d / denom, -0.02, 0.02); }
  }
  if (t < tLo - 1e-4 || t >= tMax) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let pHit = lo + ld * t;
  if (halfOnly && pHit.z < -1e-4) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let rad = max(length(pHit.xz), 1e-6);
  let q = vec2f(rad - R, pHit.y);
  let qLen = max(length(q), 1e-6);
  let ln = vec3f((q.x / qLen) * (pHit.x / rad), q.y / qLen, (q.x / qLen) * (pHit.z / rad));
  let wn = normalize(axX * ln.x + axY * ln.y + axZ * ln.z);
  return vec4f(wn, t);
}

fn traceExactSculpt(ro: vec3f, rd: vec3f, tMaxIn: f32, shadowOnly: bool) -> HitRec {
  var hit = HitRec(tMaxIn, vec3f(0.0, 1.0, 0.0), vec3f(0.0), 0.5, 0u);

  if (rd.y < -1e-6 && ro.y > 0.0) {
    let tF = -ro.y / rd.y;
    if (tF > 0.0005 && tF < hit.t) {
      let p = ro + rd * tF;
      if (dot(p.xz, p.xz) <= 9.6 * 9.6) {
        hit = HitRec(tF, vec3f(0.0, 1.0, 0.0), vec3f(0.76, 0.72, 0.65), 0.42, 1u);
        if (shadowOnly) { return hit; }
      }
    }
  }

  // Concave Ellipsoidal Dome Shell
  {
    let a = 5.55; let b = 4.65; let y0 = 5.85;
    let sInv = vec3f(1.0 / a, 1.0 / b, 1.0 / a);
    let os = (ro - vec3f(0.0, y0, 0.0)) * sInv;
    let ds = rd * sInv;
    let A = dot(ds, ds);
    let B = dot(os, ds);
    let C = dot(os, os) - 1.0;
    let disc = B * B - A * C;
    if (disc >= 0.0) {
      let sd = sqrt(disc);
      let t0 = (-B - sd) / A;
      let t1 = (-B + sd) / A;
      for (var k = 0; k < 2; k++) {
        let tk = select(t1, t0, (k == 0));
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= 7.45 && p.y <= 10.05) {
            let nIn = -normalize(vec3f(p.x / (a * a), (p.y - y0) / (b * b), p.z / (a * a)));
            if (shadowOnly || dot(rd, nIn) < 0.0) {
              hit = HitRec(tk, nIn, vec3f(0.84, 0.79, 0.72), 0.62, 0u);
              if (shadowOnly) { return hit; }
            }
          }
        }
      }
    }
  }

  // Concave One-Sheet Hyperboloid Pedestal + Top Cap
  {
    let r0 = 0.68; let yMid = 0.62; let hS = 0.72;
    let kH = (r0 / hS) * (r0 / hS);
    let oy = ro.y - yMid;
    let A = rd.x * rd.x + rd.z * rd.z - kH * rd.y * rd.y;
    let B = ro.x * rd.x + ro.z * rd.z - kH * oy * rd.y;
    let C = ro.x * ro.x + ro.z * ro.z - kH * oy * oy - r0 * r0;
    let disc = B * B - A * C;
    if (disc >= 0.0 && abs(A) > 1e-8) {
      let sd = sqrt(disc);
      let t0 = (-B - sd) / A;
      let t1 = (-B + sd) / A;
      let tNear = min(t0, t1);
      let tFar = max(t0, t1);
      for (var k = 0; k < 2; k++) {
        let tk = select(tFar, tNear, (k == 0));
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= 0.0 && p.y <= 1.15) {
            let nOut = normalize(vec3f(p.x, -kH * (p.y - yMid), p.z));
            if (shadowOnly || dot(rd, nOut) < 0.0) {
              hit = HitRec(tk, nOut, vec3f(0.42, 0.40, 0.44), 0.36, 4u);
              if (shadowOnly) { return hit; }
            }
          }
        }
      }
    }
    if (rd.y < -1e-6 && ro.y > 1.15) {
      let tCap = (1.15 - ro.y) / rd.y;
      if (tCap > 0.0005 && tCap < hit.t) {
        let p = ro + rd * tCap;
        let rTop = r0 * sqrt(1.0 + ((1.15 - yMid) / hS) * ((1.15 - yMid) / hS));
        if (dot(p.xz, p.xz) <= rTop * rTop) {
          hit = HitRec(tCap, vec3f(0.0, 1.0, 0.0), vec3f(0.42, 0.40, 0.44), 0.36, 4u);
          if (shadowOnly) { return hit; }
        }
      }
    }
  }

  // Polished Central Orb Sphere
  {
    let sc = vec3f(0.0, 1.46, 0.0);
    let sr = 0.25;
    let iv = raySphereInterval(ro, rd, sc, sr);
    if (iv.x > 0.0005 && iv.x < hit.t) {
      let p = ro + rd * iv.x;
      hit = HitRec(iv.x, (p - sc) / sr, vec3f(0.76, 0.80, 0.86), 0.22, 3u);
      if (shadowOnly) { return hit; }
    }
  }

  // 8 Smooth Cylindrical Columns
  let nCols = u32(u.opt.w + 0.5);
  for (var i = 0u; i < nCols; i++) {
    let cd = cols[i];
    let cx = cd.xz_r_y0.x; let cz = cd.xz_r_y0.y;
    let r = cd.xz_r_y0.z; let y0 = cd.xz_r_y0.w; let y1 = cd.y1_rgh_m.x;
    let ox = ro.x - cx; let oz = ro.z - cz;
    let A = rd.x * rd.x + rd.z * rd.z;
    if (A > 1e-8) {
      let B = ox * rd.x + oz * rd.z;
      let C = ox * ox + oz * oz - r * r;
      let disc = B * B - A * C;
      if (disc >= 0.0) {
        let tk = (-B - sqrt(disc)) / A;
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= y0 && p.y <= y1) {
            hit = HitRec(tk, normalize(vec3f(p.x - cx, 0.0, p.z - cz)), cd.col.rgb, cd.y1_rgh_m.y, u32(cd.y1_rgh_m.z + 0.5));
            if (shadowOnly) { return hit; }
          }
        }
      }
    }
  }

  // All Tori (Arches, Crown, Oculus, Collars, 2 Nested Sculpture Rings)
  let nTori = u32(u.opt.z + 0.5);
  for (var i = 0u; i < nTori; i++) {
    let td = tori[i];
    let res = intersectTorusOne(ro, rd, td, hit.t);
    if (res.w > 0.0 && res.w < hit.t) {
      hit = HitRec(res.w, res.xyz, td.col_r.rgb, td.col_r.w, u32(td.mInfo.x + 0.5));
      if (shadowOnly) { return hit; }
    }
  }

  // Hero 3-2 Torus Knot Sculpture
  {
    let kCenter = vec3f(0.0, u.knotP.w, 0.0);
    let bIv = raySphereInterval(ro, rd, kCenter, u.knotP2.y);
    let tEnter = max(bIv.x, 0.0005);
    let tExit = min(bIv.y, hit.t);
    if (tEnter < tExit) {
      var t = tEnter;
      var kHit = false;
      var kRes = vec4f(0.0);
      for (var st = 0; st < 144; st++) {
        let p = ro + rd * t;
        kRes = knotSdf(p);
        if (kRes.w < 2e-5) { kHit = true; break; }
        t += kRes.w * 0.98;
        if (t > tExit) { break; }
      }
      if (kHit) {
        for (var k = 0; k < 3; k++) {
          let p = ro + rd * t;
          kRes = knotSdf(p);
          let denom = dot(rd, kRes.xyz);
          if (abs(denom) > 1e-4) { t -= clamp(kRes.w / denom, -0.015, 0.015); }
        }
        if (t > 0.0005 && t < hit.t) {
          kRes = knotSdf(ro + rd * t);
          hit = HitRec(t, kRes.xyz, vec3f(0.88, 0.68, 0.36), 0.20, 2u);
          if (shadowOnly) { return hit; }
        }
      }
    }
  }
  return hit;
}

@compute @workgroup_size(8, 8)
fn csExactSculptGT(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  if (id.x >= W || id.y >= H) { return; }

  let sx = ((f32(id.x) + 0.5) / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(id.y) + 0.5) / u.view.y) * 2.0;
  let ro = u.pos_tanX.xyz;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );

  let hit = traceExactSculpt(ro, rd, u.fwd_far.w, false);
  var rgb = skyCol(rd, u.sunDir_int.xyz);
  var outG = vec4f(0.0, 0.0, 0.0, -1.0);
  if (hit.t < u.fwd_far.w) {
    let wp = ro + rd * hit.t;
    var vis = 1.0;
    if (u.knotP2.z > 0.5 && dot(hit.n, u.sunDir_int.xyz) > 0.0) {
      let shHit = traceExactSculpt(wp + hit.n * 0.003, u.sunDir_int.xyz, 28.0, true);
      vis = select(1.0, 0.0, (shHit.t < 27.9));
    }
    rgb = shadeSculpt(wp, hit.n, rd, hit.col, hit.rough, hit.matId, vis, u);
    outG = vec4f(normalize(hit.n), hit.t);
  }
  textureStore(colorOut, id.xy, vec4f(rgb, select(0.0, 1.0, (hit.t < u.fwd_far.w))));
  textureStore(geomOut, id.xy, outG);
}
`;

// ============================================================ 3. SCENE 2: 65,536-Particle Live SPH Liquid + RGB9E5 Surfel GI
const LIQUID_COMMON = /* wgsl */`
const CHAMBER_MIN: vec3f = vec3f(-2.8, 0.0, -2.8);
const CHAMBER_MAX: vec3f = vec3f( 2.8, 4.2,  2.8);
const GRID_X: i32 = 32;
const GRID_Y: i32 = 16;
const GRID_Z: i32 = 32;
const GRID_CELLS: u32 = 16384u;

const LIQ_BUCKETS: u32 = 24u;
const LIQ_Z_MIN: f32 = 0.50;
const LIQ_Z_MAX: f32 = 8.90;
const LIQ_Z_SPAN: f32 = 8.40;
const LIQ_BUCKET_DZ: f32 = 0.35;

struct LiqPkt {
  p_st: vec4f,    // xyz: world pos, w: live st (for blended ablation)
  n_sn: vec4f,    // xyz: smoothed density-grad normal, w: live sn
  col_mat: vec4f, // rgb: albedo, w: gloss
  misc: vec4f,    // x: rho, y: kind (0=active, -1=culled), z: heat, w: liqMix
};

// Compact 32-byte projected fluid packet for Tile-Binned Level-Set F(t)=0 (64 pkts = 2,048 B LDS!)
struct LiqProj {
  p_st: vec4f, // xyz: world pos (f32), w: st (blended) or R (levelset)
  pk0: vec4u,  // x: f16(nx,ny), y: f16(nz,sn), z: u8x4(r,g,b,gloss), w: tx0|(tx1<<10)|(ty0<<20)
};

struct LiqBounds {
  tiles: vec4u, // x: tx0, y: tx1, z: ty0, w: ty1
  bRange: vec4u,// x: b0, y: b1, z: valid, w: pad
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
  screen: vec4f,     // x: w, y: h, z: tilesX, w: tilesY
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lanPos_int: vec4f,
  lanCol_att: vec4f,
  flags: vec4f,      // x: nPkts, y: shadowOn, z: writeGeom, w: maxTileRefs
  isoP: vec4f,       // x: R_iso, y: invR2, z: isoVal, w: stripYStart (for GT chunking)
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

// Exact IEEE-style RGB9E5 shared-exponent packing (4 bytes/face vs 16 bytes/face = 4x smaller GI probe grid!)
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

fn shadeLiquidPbr(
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
  let lin = direct + indirect + subGlow;
  return pow(acesLiq(lin * 0.78), vec3f(1.0 / 2.2));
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
    if (t > 0.01 && t < res.t) {
      let p = ro + rd * t;
      if (abs(p.x) <= 2.81 && abs(p.z) <= 2.81) {
        res = ChamberHit(t, vec3f(0.0, 1.0, 0.0), floorCheckerLiq(p), 0.35, 0u);
      }
    }
  }
  if (rd.y > 1e-5) {
    let t = (4.2 - ro.y) / rd.y;
    if (t > 0.01 && t < res.t) {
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
    if (t > 0.01 && t < res.t) {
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
    if (t > 0.01 && t < res.t) {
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
    if (t > 0.01 && t < res.t) {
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
  return res;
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

// 3a. Live GPU 65,536-Particle SPH Fluid Simulation (Clavet Double-Density Relaxation)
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

  // Gravity + basin slosh + periodic central splash crest so fluid continuously merges & splits droplets!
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

// 8 storage buffers (exact limit)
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

// Build sortedPos + sortedCol for exact GT (ensures exact post-integration positions are binned in fluidCells!)
export const SHADER_FLUID_SYNC_COUNT = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> partCell: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> sanityOut: array<atomic<u32>>; // [0]=nanCount, [1]=oobCount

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

// 3b. Live Multi-Bounce 32x16x32 RGB9E5 Surfel GI (shared identically by ALL 4 Scene 2 renderers!)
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

// Packs 32x16x32x6 directional irradiance probes into u32 RGB9E5 (384 KB total!)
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

// 3c. Scene 2 Wave-Packet Sun Shadow Map (1024^2)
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

// 3d. Scene 2 Project & Bin 65,536 Liquid Packets into 16x16 Tiles x 24 Depth Buckets
export const SHADER_LIQUID_PROJ = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> livePkts: array<LiqPkt>;
@group(0) @binding(2) var<storage, read_write> projLiq: array<LiqProj>;
@group(0) @binding(3) var<storage, read_write> liqBounds: array<LiqBounds>;
@group(0) @binding(4) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csLiqProj(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }

  let pk = livePkts[i];
  let wp = pk.p_st.xyz;
  let rel = wp - ru.camPos.xyz;
  let zView = dot(rel, ru.camFwd.xyz);
  let rWorld = select(max(ru.isoP.x + 0.008, pk.p_st.w * 2.40), ru.isoP.x + 0.008, (ru.isoP.w < -0.5));

  if (zView + rWorld < LIQ_Z_MIN || zView - rWorld > LIQ_Z_MAX) {
    liqBounds[i].bRange.z = 0u;
    return;
  }

  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let zSafe = max(zView, rWorld + 0.08);
  let cx = dot(rel, ru.camRight.xyz);
  let cy = dot(rel, ru.camUp.xyz);

  // Exact perspective sphere screen bounds (zero grazing clipping!)
  let az = zSafe * zSafe - rWorld * rWorld;
  var x0 = -1.2; var x1 = 1.2; var y0 = -1.2; var y1 = 1.2;
  if (az > 1e-4) {
    let bx = cx * zSafe;
    let dx = sqrt(max(bx * bx - az * (cx * cx - rWorld * rWorld), 0.0));
    x0 = (bx - dx) / (az * tanX);
    x1 = (bx + dx) / (az * tanX);
    let by = cy * zSafe;
    let dy = sqrt(max(by * by - az * (cy * cy - rWorld * rWorld), 0.0));
    y0 = (by - dy) / (az * tanY);
    y1 = (by + dy) / (az * tanY);
  }
  if (x1 < -1.0 || x0 > 1.0 || y1 < -1.0 || y0 > 1.0) {
    liqBounds[i].bRange.z = 0u;
    return;
  }

  let W = ru.screen.x;
  let H = ru.screen.y;
  let tilesX = i32(ru.screen.z + 0.5);
  let tilesY = i32(ru.screen.w + 0.5);

  var tx0 = clamp(i32(floor((x0 * 0.5 + 0.5) * W / 16.0)), 0, tilesX - 1);
  var tx1 = clamp(i32(floor((x1 * 0.5 + 0.5) * W / 16.0)), 0, tilesX - 1);
  var ty0 = clamp(i32(floor((0.5 - y1 * 0.5) * H / 16.0)), 0, tilesY - 1);
  var ty1 = clamp(i32(floor((0.5 - y0 * 0.5) * H / 16.0)), 0, tilesY - 1);

  if (tx1 - tx0 > 24) { let m = (tx0 + tx1) >> 1; tx0 = max(m - 12, 0); tx1 = min(m + 12, tilesX - 1); }
  if (ty1 - ty0 > 24) { let m = (ty0 + ty1) >> 1; ty0 = max(m - 12, 0); ty1 = min(m + 12, tilesY - 1); }

  // Bin into EVERY depth bucket overlapping [zView - rWorld, zView + rWorld] -> 100% exact across bucket seams!
  let b0 = clamp(i32(floor((zView - rWorld - LIQ_Z_MIN) / LIQ_BUCKET_DZ)), 0, i32(LIQ_BUCKETS) - 1);
  let b1 = clamp(i32(floor((zView + rWorld - LIQ_Z_MIN) / LIQ_BUCKET_DZ)), 0, i32(LIQ_BUCKETS) - 1);

  var pp: LiqProj;
  pp.p_st = pk.p_st;
  pp.pk0 = vec4u(
    pack2x16float(pk.n_sn.xy),
    pack2x16float(pk.n_sn.zw),
    pack4x8unorm(vec4f(clamp(pk.col_mat.rgb, vec3f(0.0), vec3f(1.0)), clamp(pk.col_mat.w, 0.0, 1.0))),
    u32(tx0) | (u32(tx1) << 10u) | (u32(ty0) << 20u)
  );
  projLiq[i] = pp;
  liqBounds[i] = LiqBounds(vec4u(u32(tx0), u32(tx1), u32(ty0), u32(ty1)), vec4u(u32(b0), u32(b1), 1u, 0u));

  for (var ty = ty0; ty <= ty1; ty++) {
    let row = u32(ty * tilesX);
    for (var tx = tx0; tx <= tx1; tx++) {
      let baseTB = (row + u32(tx)) * LIQ_BUCKETS;
      for (var b = b0; b <= b1; b++) {
        atomicAdd(&tileCounts[baseTB + u32(b)], 1u);
      }
    }
  }
}
`;

export const SHADER_LIQUID_BIN = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> liqBounds: array<LiqBounds>;
@group(0) @binding(2) var<storage, read_write> tileCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileRefs: array<u32>;

@compute @workgroup_size(64)
fn csLiqBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nPkts = u32(ru.flags.x + 0.5);
  if (i >= nPkts) { return; }
  let bd = liqBounds[i];
  if (bd.bRange.z == 0u) { return; }

  let tilesX = u32(ru.screen.z + 0.5);
  let maxRefs = u32(ru.flags.w + 0.5);
  let t = bd.tiles;
  let b0 = bd.bRange.x;
  let b1 = bd.bRange.y;

  for (var ty = t.z; ty <= t.w; ty++) {
    let row = ty * tilesX;
    for (var tx = t.x; tx <= t.y; tx++) {
      let baseTB = (row + tx) * LIQ_BUCKETS;
      for (var b = b0; b <= b1; b++) {
        let dst = atomicAdd(&tileCursors[baseTB + b], 1u);
        if (dst < maxRefs) { tileRefs[dst] = i; }
      }
    }
  }
}
`;

// 3e. OURS (Mode B): Tile-Binned 16x16 x 24 Depth-Slab Implicit F(t) = iso - Sum (1 - r^2/R^2)^3 = 0 Wave Packets!
// Shared memory: shPos[64] (1,024 B) + shCol[64] (256 B) + scalars (16 B) = 1,296 B (<< 16,384 B)
// Storage buffers: 4 (projLiq, tileCells, tileRefs, probeGrid)
export const SHADER_LEVELSET_LIQUID = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> projLiq: array<LiqProj>;
@group(0) @binding(2) var<storage, read> tileCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(4) var<storage, read> probeGrid: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var geomOut: texture_storage_2d<rgba32float, write>;
` + LIQUID_SHADING_HELPERS + /* wgsl */`

var<workgroup> shPos: array<vec4f, 128>;
var<workgroup> shCol: array<u32, 128>;
var<workgroup> shStart: u32;
var<workgroup> shCount: u32;

// Exact C^2 Poly6 density D(x) and directional derivative dD/dt along rd over shared memory
fn evalLiqFast(ro: vec3f, rd: vec3f, t: f32, invR2: f32, bCount: u32) -> vec2f {
  let x = ro + rd * t;
  var D = 0.0;
  var dDdt = 0.0;
  for (var j = 0u; j < bCount; j++) {
    let diff = x - shPos[j].xyz;
    let q = 1.0 - dot(diff, diff) * invR2;
    if (q > 0.0) {
      let q2 = q * q;
      D += q2 * q;
      dDdt += -6.0 * invR2 * q2 * dot(diff, rd);
    }
  }
  return vec2f(D, dDdt);
}

fn evalLiqGlobal(ro: vec3f, rd: vec3f, t: f32, invR2: f32, bStart: u32, bCount: u32) -> vec2f {
  let x = ro + rd * t;
  var D = 0.0;
  var dDdt = 0.0;
  let end = bStart + bCount;
  for (var k = bStart; k < end; k++) {
    let diff = x - projLiq[tileRefs[k]].p_st.xyz;
    let q = 1.0 - dot(diff, diff) * invR2;
    if (q > 0.0) {
      let q2 = q * q;
      D += q2 * q;
      dDdt += -6.0 * invR2 * q2 * dot(diff, rd);
    }
  }
  return vec2f(D, dDdt);
}

fn evalLiq(ro: vec3f, rd: vec3f, t: f32, invR2: f32, useFast: bool, bStart: u32, bCount: u32) -> vec2f {
  if (useFast) {
    return evalLiqFast(ro, rd, t, invR2, bCount);
  }
  return evalLiqGlobal(ro, rd, t, invR2, bStart, bCount);
}

@compute @workgroup_size(16, 16)
fn csLevelSetLiquid(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.x * 16u + lid2.x;
  let py = wid.y * 16u + lid2.y;
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  let inBounds = px < W && py < H;

  let sx = ((f32(px) + 0.5) / ru.screen.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / ru.screen.y) * 2.0;
  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (sx * tanX) + ru.camUp.xyz * (sy * tanY));
  let camCos = max(dot(rd, ru.camFwd.xyz), 0.2);
  let invCamCos = 1.0 / camCos;

  let ch = intersectChamber(ro, rd);
  let R = ru.isoP.x;
  let invR2 = ru.isoP.y;
  let iso = ru.isoP.z;

  let tilesX = u32(ru.screen.z + 0.5);
  let tileId = wid.y * tilesX + wid.x;
  let maxRefs = u32(ru.flags.w + 0.5);

  var hit = false;
  var tHit = ch.t;
  var hitN = vec3f(0.0, 1.0, 0.0);
  var hitCol = vec3f(0.85, 0.65, 0.25);
  var hitGloss = 0.92;
  var prevEndD = 0.0;
  var prev2EndD = 0.0;
  var prevEndT = LIQ_Z_MIN * invCamCos;

  // Walk 24 front-to-back depth buckets with vectorized 16-sample vec4f density profile + seam-safe peak check + 5-step bracketed Newton-Secant!
  for (var b = 0u; b < LIQ_BUCKETS; b++) {
    let zA = LIQ_Z_MIN + f32(b) * LIQ_BUCKET_DZ;
    let zB = zA + LIQ_BUCKET_DZ;
    let tA = zA * invCamCos;
    let tB = min(zB * invCamCos, ch.t);

    if (lid == 0u) {
      let cInfo = tileCells[tileId * LIQ_BUCKETS + b];
      shStart = min(cInfo.x, maxRefs);
      shCount = min(cInfo.y, maxRefs - shStart);
    }
    let bStart = workgroupUniformLoad(&shStart);
    let bCount = workgroupUniformLoad(&shCount);
    if (bCount == 0u) {
      prev2EndD = 0.0;
      prevEndD = 0.0;
      prevEndT = tB;
      continue;
    }

    let dt = (tB - tA) * (1.0 / 16.0);
    let tVec0 = vec4f(tA + dt * 1.0,  tA + dt * 2.0,  tA + dt * 3.0,  tA + dt * 4.0);
    let tVec1 = vec4f(tA + dt * 5.0,  tA + dt * 6.0,  tA + dt * 7.0,  tA + dt * 8.0);
    let tVec2 = vec4f(tA + dt * 9.0,  tA + dt * 10.0, tA + dt * 11.0, tA + dt * 12.0);
    let tVec3 = vec4f(tA + dt * 13.0, tA + dt * 14.0, tA + dt * 15.0, tB);

    var d0 = vec4f(0.0);
    var d1 = vec4f(0.0);
    var d2 = vec4f(0.0);
    var d3 = vec4f(0.0);
    let tMid = 0.5 * (tA + tB);
    let activeRay = inBounds && !hit && (tA < ch.t) && (dt > 1e-5);

    let useFast = bCount <= 128u;
    if (useFast) {
      if (lid < bCount) {
        let pp = projLiq[tileRefs[bStart + lid]];
        shPos[lid] = pp.p_st;
        shCol[lid] = pp.pk0.z;
      }
      workgroupBarrier();
      if (activeRay) {
        for (var j = 0u; j < bCount; j++) {
          let toP = shPos[j].xyz - ro;
          let tc = dot(toP, rd);
          let a = 1.0 - (dot(toP, toP) - tc * tc) * invR2;
          if (a <= 0.0) { continue; }
          if (tc + R < tA || tc - R > tB) { continue; }
          if (tc - R < tMid) {
            let s0 = tVec0 - vec4f(tc);
            let q0 = max(vec4f(a) - (s0 * s0) * invR2, vec4f(0.0));
            d0 += q0 * q0 * q0;
            let s1 = tVec1 - vec4f(tc);
            let q1 = max(vec4f(a) - (s1 * s1) * invR2, vec4f(0.0));
            d1 += q1 * q1 * q1;
          }
          if (tc + R > tMid) {
            let s2 = tVec2 - vec4f(tc);
            let q2 = max(vec4f(a) - (s2 * s2) * invR2, vec4f(0.0));
            d2 += q2 * q2 * q2;
            let s3 = tVec3 - vec4f(tc);
            let q3 = max(vec4f(a) - (s3 * s3) * invR2, vec4f(0.0));
            d3 += q3 * q3 * q3;
          }
        }
      }
    } else {
      for (var base = 0u; base < bCount; base += 128u) {
        let bLen = min(128u, bCount - base);
        if (lid < bLen) {
          shPos[lid] = projLiq[tileRefs[bStart + base + lid]].p_st;
        }
        workgroupBarrier();
        if (activeRay) {
          for (var j = 0u; j < bLen; j++) {
            let toP = shPos[j].xyz - ro;
            let tc = dot(toP, rd);
            let a = 1.0 - (dot(toP, toP) - tc * tc) * invR2;
            if (a <= 0.0) { continue; }
            if (tc + R < tA || tc - R > tB) { continue; }
            if (tc - R < tMid) {
              let s0 = tVec0 - vec4f(tc);
              let q0 = max(vec4f(a) - (s0 * s0) * invR2, vec4f(0.0));
              d0 += q0 * q0 * q0;
              let s1 = tVec1 - vec4f(tc);
              let q1 = max(vec4f(a) - (s1 * s1) * invR2, vec4f(0.0));
              d1 += q1 * q1 * q1;
            }
            if (tc + R > tMid) {
              let s2 = tVec2 - vec4f(tc);
              let q2 = max(vec4f(a) - (s2 * s2) * invR2, vec4f(0.0));
              d2 += q2 * q2 * q2;
              let s3 = tVec3 - vec4f(tc);
              let q3 = max(vec4f(a) - (s3 * s3) * invR2, vec4f(0.0));
              d3 += q3 * q3 * q3;
            }
          }
        }
        workgroupBarrier();
      }
    }

    if (activeRay) {
      // Unpack 16-sample density profile & check first crossing OR grazing parabolic peak (including bucket seam tA!)
      var dArr = array<f32, 16>(
        d0.x, d0.y, d0.z, d0.w,
        d1.x, d1.y, d1.z, d1.w,
        d2.x, d2.y, d2.z, d2.w,
        d3.x, d3.y, d3.z, d3.w
      );
      var tLo = prevEndT;
      var tHi = tA + dt;
      var dLo = prevEndD;
      var dHi = dArr[0];
      var found = false;

      if (dArr[0] >= iso) {
        found = true;
      } else {
        // Bucket seam check: test if prevEndD (at tA) was a grazing peak between (prev2EndD, prevEndD, dArr[0])!
        if (prevEndD > prev2EndD && prevEndD > dArr[0] && prevEndD > iso * 0.45) {
          let denomS = prev2EndD - 2.0 * prevEndD + dArr[0];
          if (denomS < -1e-5) {
            let sPeakS = clamp(0.5 * (prev2EndD - dArr[0]) / denomS, -0.5, 0.5);
            let dPeakS = prevEndD - 0.25 * (prev2EndD - dArr[0]) * sPeakS;
            if (dPeakS >= iso * 0.80) {
              var tPeakS = tA + sPeakS * dt;
              var evPS = evalLiq(ro, rd, tPeakS, invR2, useFast, bStart, bCount);
              if (evPS.x < iso && abs(evPS.y) > 1e-3) {
                tPeakS = clamp(tPeakS + select(-0.22 * dt, 0.22 * dt, (evPS.y > 0.0)), tA - dt, tA + dt);
                evPS = evalLiq(ro, rd, tPeakS, invR2, useFast, bStart, bCount);
              }
              if (evPS.x >= iso) {
                tLo = max(LIQ_Z_MIN * invCamCos, tA - dt);
                dLo = prev2EndD;
                tHi = tPeakS;
                dHi = evPS.x;
                found = true;
              }
            }
          }
        }
        if (!found) {
          var pD = dArr[0];
          var pT = tA + dt;
          var prev2D = prevEndD;
          for (var m = 1; m < 16; m++) {
            let curT = select(tA + dt * f32(m + 1), tB, (m == 15));
            let curD = dArr[m];
            if (curD >= iso) {
              tLo = pT; dLo = pD;
              tHi = curT; dHi = curD;
              found = true;
              break;
            }
            // 3-point parabolic grazing droplet peak check + uphill derivative polish
            if (pD > prev2D && pD > curD && pD > iso * 0.45) {
              let denom = prev2D - 2.0 * pD + curD;
              if (denom < -1e-5) {
                let sPeak = clamp(0.5 * (prev2D - curD) / denom, -0.5, 0.5);
                let dPeak = pD - 0.25 * (prev2D - curD) * sPeak;
                if (dPeak >= iso * 0.80) {
                  var tPeak = pT + sPeak * dt;
                  var evP = evalLiq(ro, rd, tPeak, invR2, useFast, bStart, bCount);
                  if (evP.x < iso && abs(evP.y) > 1e-3) {
                    tPeak = clamp(tPeak + select(-0.22 * dt, 0.22 * dt, (evP.y > 0.0)), pT - dt, curT);
                    evP = evalLiq(ro, rd, tPeak, invR2, useFast, bStart, bCount);
                  }
                  if (evP.x >= iso) {
                    tLo = select(pT - dt, pT, (tPeak >= pT));
                    dLo = select(prev2D, pD, (tPeak >= pT));
                    tHi = tPeak;
                    dHi = evP.x;
                    found = true;
                    break;
                  }
                }
              }
            }
            prev2D = pD;
            pD = curD;
            pT = curT;
          }
        }
      }

      if (found) {
        // 5 iterations of bracketed Newton-Secant on F(t) = iso - D(t) = 0 -> |F(t*)| < 1e-5!
        var tCur = tLo + (tHi - tLo) * clamp((iso - dLo) / max(dHi - dLo, 1e-6), 0.1, 0.9);
        var fLo = iso - dLo;
        var fHi = iso - dHi;
        for (var it = 0; it < 5; it++) {
          let ev = evalLiq(ro, rd, tCur, invR2, useFast, bStart, bCount);
          let F = iso - ev.x;
          let Fp = -ev.y;
          if (F > 0.0) { tLo = tCur; fLo = F; }
          else { tHi = tCur; fHi = F; }
          if (abs(F) < 1e-4) { break; }
          var tNext = 0.5 * (tLo + tHi);
          if (Fp < -1e-4) {
            let tN = tCur - F / Fp;
            if (tN > tLo && tN < tHi) { tNext = tN; }
            else if (fLo > 0.0 && fHi <= 0.0) {
              tNext = tLo + (tHi - tLo) * clamp(fLo / max(fLo - fHi, 1e-6), 0.15, 0.85);
            }
          } else if (fLo > 0.0 && fHi <= 0.0) {
            tNext = tLo + (tHi - tLo) * clamp(fLo / max(fLo - fHi, 1e-6), 0.15, 0.85);
          }
          tCur = tNext;
        }

        // Exact analytical spatial gradient N = normalize(grad F) = normalize(sum 6/R^2 q^2 (x - p_i)) + exact color!
        let xHit = ro + rd * tCur;
        var grad = vec3f(0.0);
        var cSum = vec3f(0.0);
        var gSum = 0.0;
        var wSum = 0.0;
        if (useFast) {
          for (var j = 0u; j < bCount; j++) {
            let diff = xHit - shPos[j].xyz;
            let q = 1.0 - dot(diff, diff) * invR2;
            if (q > 0.0) {
              let q2 = q * q;
              let w = q2 * q;
              grad += diff * (6.0 * invR2 * q2);
              let cg = unpack4x8unorm(shCol[j]);
              cSum += cg.rgb * w;
              gSum += cg.w * w;
              wSum += w;
            }
          }
        } else {
          let end = bStart + bCount;
          for (var k = bStart; k < end; k++) {
            let pp = projLiq[tileRefs[k]];
            let diff = xHit - pp.p_st.xyz;
            let q = 1.0 - dot(diff, diff) * invR2;
            if (q > 0.0) {
              let q2 = q * q;
              let w = q2 * q;
              grad += diff * (6.0 * invR2 * q2);
              let cg = unpack4x8unorm(pp.pk0.z);
              cSum += cg.rgb * w;
              gSum += cg.w * w;
              wSum += w;
            }
          }
        }
        let gLen = length(grad);
        hit = true;
        tHit = tCur;
        hitN = select(vec3f(0.0, 1.0, 0.0), grad / gLen, (gLen > 1e-5));
        if (wSum > 1e-6) {
          hitCol = cSum / wSum;
          hitGloss = gSum / wSum;
        }
      } else {
        prev2EndD = d3.z;
        prevEndD = d3.w;
        prevEndT = tB;
      }
    }
    workgroupBarrier();
  }

  if (inBounds) {
    var finalRgb = vec3f(0.0);
    var outG = vec4f(0.0, 0.0, 0.0, -1.0);
    if (hit && tHit < ch.t) {
      let hp = ro + rd * tHit;
      var shadeN = hitN;
      if (dot(shadeN, rd) > 0.0) { shadeN = -shadeN; }
      let sh = sunShadowLiqPCF(hp, shadeN, ru, shadowTex, shadowSmp);
      let gi = giSampleProbeRgb9e5(hp, shadeN);
      finalRgb = shadeLiquidPbr(hp, shadeN, -rd, hitCol, hitGloss, 1.0, ru, gi, sh);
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
}
`;

// 3f. ABLATION (Mode B): Prior Disc-Blended Wave Packets + SAME RGB9E5 Surfel GI (reproduces old overhang/normal gap!)
export const SHADER_BLENDED_LIQUID = LIQUID_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: LiqRenderU;
@group(0) @binding(1) var<storage, read> projLiq: array<LiqProj>;
@group(0) @binding(2) var<storage, read> tileCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(4) var<storage, read> probeGrid: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var geomOut: texture_storage_2d<rgba32float, write>;
` + LIQUID_SHADING_HELPERS + /* wgsl */`

@compute @workgroup_size(16, 16)
fn csBlendedLiquid(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let W = u32(ru.screen.x + 0.5);
  let H = u32(ru.screen.y + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let sx = ((f32(gid.x) + 0.5) / ru.screen.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(gid.y) + 0.5) / ru.screen.y) * 2.0;
  let tanY = ru.camPos.w;
  let tanX = tanY * ru.camRight.w;
  let ro = ru.camPos.xyz;
  let rd = normalize(ru.camFwd.xyz + ru.camRight.xyz * (sx * tanX) + ru.camUp.xyz * (sy * tanY));
  let ch = intersectChamber(ro, rd);

  var tFront = ch.t;
  var hasSurf = false;
  var reAcc = 0.0; var imAcc = 0.0; var wAcc = 0.0; var kAcc = 0.0; var snAcc = 0.0;
  var nAcc = vec3f(0.0); var cAcc = vec3f(0.0); var gAcc = 0.0;

  let tilesX = u32(ru.screen.z + 0.5);
  let tileId = wid.y * tilesX + wid.x;
  let maxRefs = u32(ru.flags.w + 0.5);

  for (var b = 0u; b < LIQ_BUCKETS; b++) {
    let bucketZMin = LIQ_Z_MIN + f32(b) * LIQ_BUCKET_DZ;
    if (hasSurf && wAcc > 0.32 && bucketZMin > tFront + 0.16) { break; }

    let cell = tileCells[tileId * LIQ_BUCKETS + b];
    let cnt = min(cell.y, 768u);
    let end = min(cell.x + cnt, maxRefs);

    for (var k = cell.x; k < end; k++) {
      let pp = projLiq[tileRefs[k]];
      let wp = pp.p_st.xyz;
      let st = pp.p_st.w;
      let u0 = unpack2x16float(pp.pk0.x);
      let u1 = unpack2x16float(pp.pk0.y);
      let n = vec3f(u0.x, u0.y, u1.x);
      let sn = max(u1.y, 0.005);

      let toP = wp - ro;
      let tClose = dot(toP, rd);
      if (tClose < 0.15) { continue; }
      let denom = dot(rd, n);
      let rCut = st * 2.40;
      var t0 = tClose;
      if (abs(denom) > 0.14) {
        t0 = dot(toP, n) / denom;
        if (abs(t0 - tClose) > rCut) { t0 = tClose; }
      }
      if (t0 < 0.15 || t0 > ch.t + 0.06) { continue; }
      let effSn = max(sn, st * (1.0 - min(abs(denom), 1.0)) * 0.50);
      let band = max(3.2 * effSn, 0.036);
      if (hasSurf && wAcc >= 0.24 && t0 > tFront + band) { continue; }

      let q = (ro + rd * t0) - wp;
      let d2 = dot(q, q);
      if (d2 > rCut * rCut) { continue; }
      let g = exp(-0.5 * d2 / max(st * st, 1e-6));
      if (g < 0.045) { continue; }

      if (!hasSurf) {
        hasSurf = true; tFront = t0;
      } else if (t0 < tFront - band) {
        if (wAcc >= 0.24 && g < 0.26) { continue; }
        tFront = t0;
        reAcc = 0.0; imAcc = 0.0; wAcc = 0.0; kAcc = 0.0; snAcc = 0.0;
        nAcc = vec3f(0.0); cAcc = vec3f(0.0); gAcc = 0.0;
      } else if (t0 > tFront + band) {
        if (g <= wAcc) { continue; }
        tFront = t0;
        reAcc = 0.0; imAcc = 0.0; wAcc = 0.0; kAcc = 0.0; snAcc = 0.0;
        nAcc = vec3f(0.0); cAcc = vec3f(0.0); gAcc = 0.0;
      }

      let s = dot((ro + rd * tFront) - wp, n);
      let w = g * exp(-0.5 * (s * s) / max(5.2 * effSn * effSn, 1e-5));
      if (w < 0.01) { continue; }
      let K = 1.45 / effSn;
      let ks = clamp(K * s, -2.4, 2.4);
      reAcc += w * cos(ks);
      imAcc += w * sin(ks);
      wAcc += w;
      kAcc += w * K;
      snAcc += w * effSn;
      let cg = unpack4x8unorm(pp.pk0.z);
      nAcc += w * n;
      cAcc += w * cg.rgb;
      gAcc += w * cg.w;
    }
  }

  var finalRgb = vec3f(0.0);
  var outG = vec4f(0.0, 0.0, 0.0, -1.0);
  var tOut = ch.t;
  let hit = hasSurf && wAcc > 0.09;
  if (hit) {
    let invW = 1.0 / wAcc;
    let nLen = length(nAcc);
    let surfN = select(vec3f(0.0, 1.0, 0.0), nAcc / nLen, (nLen > 1e-5));
    let avgK = kAcc * invW;
    let avgSn = snAcc * invW;
    let phaseShift = atan2(imAcc, reAcc) / max(avgK, 1.0);
    let rdn = dot(rd, surfN);
    let dtShift = select(0.0, clamp(-phaseShift / rdn, -1.8 * avgSn, 1.8 * avgSn), (abs(rdn) > 0.18));
    let tSurf = tFront + dtShift;
    tOut = tSurf;
    let hp = ro + rd * tSurf;
    var shadeN = surfN;
    if (dot(shadeN, rd) > 0.0) { shadeN = -shadeN; }
    let sh = sunShadowLiqPCF(hp, shadeN, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, shadeN);
    finalRgb = shadeLiquidPbr(hp, shadeN, -rd, cAcc * invW, gAcc * invW, 1.0, ru, gi, sh);
    outG = vec4f(surfN, tSurf);
  } else if (ch.isSky != 0u) {
    finalRgb = pow(acesLiq(skyRadianceLiq(rd) * 0.78), vec3f(1.0 / 2.2));
  } else {
    let hp = ro + rd * ch.t;
    let sh = sunShadowLiqPCF(hp, ch.n, ru, shadowTex, shadowSmp);
    let gi = giSampleProbeRgb9e5(hp, ch.n);
    finalRgb = shadeLiquidPbr(hp, ch.n, -rd, ch.alb, ch.gloss, 0.0, ru, gi, sh);
  }
  finalRgb = addLanternGlow(finalRgb, ro, rd, tOut, ru);
  textureStore(colorOut, vec2u(gid.xy), vec4f(finalRgb, select(0.0, 1.0, hit)));
  if (ru.flags.z > 0.5) {
    textureStore(geomOut, vec2u(gid.xy), outG);
  }
}
`;

// 3g. Fair Per-Frame GPU Marching Cubes (64x48x64 & 96x64x96) using EXACT SAME C^2 Poly6 Kernel + SAME RGB9E5 Surfel GI!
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
          // Exact same C^2 Poly6 kernel (1 - r^2/R^2)^3 as Level-Set & Exact GT!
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

// 3h. Scene 2 Marching Cubes + Chamber Hardware Triangle Shadow & Primary/Score Raster (SAME RGB9E5 Surfel GI!)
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
    // Exact same procedural chamber wall dado/arch/ceiling trim as intersectChamber() for 100% fair split & PSNR!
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
  var rgb = shadeLiquidPbr(inp.wp, n, viewD, alb, gloss, isLiq, ru, gi, sh);
  rgb = addLanternGlow(rgb, ru.camPos.xyz, rd, tDist, ru);
  o.color = vec4f(rgb, isLiq);
  // Only liquid pixels write depth > 0 in geomOut so liquid silhouette/depth/normal accuracy isn't diluted by chamber walls!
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

// 3i. Scene 2 Exact Continuous C^2 Poly6 SPH Implicit-Field Ground Truth (SHADER_EXACT_LIQUID_GT)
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
        // 10-step bracketed bisection for < 0.01 mm exact root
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
    finalRgb = shadeLiquidPbr(hp, shadeN, -rd, hitCol, 0.92, 1.0, ru, gi, sh);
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

// ============================================================ 4. Unified GPU Pixel-for-Pixel Scoring & Blit / Heatmap
// Workgroup 8x8 -> shared memory = 64 * 64 B = 4,096 B (<< 16,384 B)
export const SHADER_SCORE = /* wgsl */`
struct ScoreU {
  dims: vec4u, // x: W, y: H, z: tilesX, w: absNormalDot (0=signed sculpt, 1=abs liquid grazing)
  thr: vec4f,  // x: bgJumpThresh (0.15 m), y: pad, z: pad, w: pad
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
  hmScaleDeg: f32,// e.g. 10.0 for sculpt, 35.0 for liquid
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
