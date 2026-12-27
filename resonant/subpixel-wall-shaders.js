// Shaders for resonant/subpixel-wall.html — Wall 1: Sub-Pixel Geometric Complexity Benchmark
// Hierarchical Pre-Filtered Wave Packets (4-level Toksvig normal-variance + Beer-Lambert coverage)
// vs Hardware Triangle Rasterization (Tri Raw 1x, Tri Raw 4x MSAA, Fair 4-Level Tri LOD 1x,
// Fair 4-Level Tri LOD 4x MSAA) and Flat Unfiltered Leaf Wave Packets,
// scored against 16x Supersampled Ground Truth (static RGB/edge RMSE + 10-step temporal shimmer RMS).

const COMMON_STRUCTS = /* wgsl */`
struct CamU {
  pos_tanX: vec4f,     // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f,   // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,      // xyz: camUp, w: near
  fwd_far: vec4f,      // xyz: camFwd, w: far
  view: vec4f,         // x: w, y: h, z: tilesX, w: tilesY
  lodOpt: vec4f,       // x: projThreshPx, y: focalPx, z: forceLeaf (0/1), w: heatmapMode (0/1)
  sceneOpt: vec4f,     // x: nInst, y: maxActivePkts, z: maxTileRefs, w: windTime
  windOpt: vec4f,      // x: windAmp, y: shadowOn, z: exposure, w: splitX
  sunDir_int: vec4f,   // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f,  // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,     // xyz: ortho shadow center, w: orthoHalfExtent
  shRight: vec4f,      // xyz: shadow right axis, w: orthoDepthSpan
  shUp: vec4f,         // xyz: shadow up axis, w: shRes
  shFwd: vec4f,        // xyz: shadow forward (-sunDir), w: triForceL0 (0/1)
  vp0: vec4f,          // camera VP col 0 (includes optional SSAA jitter)
  vp1: vec4f,          // camera VP col 1
  vp2: vec4f,          // camera VP col 2
  vp3: vec4f,          // camera VP col 3
  shVp0: vec4f,        // shadow ortho VP col 0
  shVp1: vec4f,        // shadow ortho VP col 1
  shVp2: vec4f,        // shadow ortho VP col 2
  shVp3: vec4f,        // shadow ortho VP col 3
  frust0: vec4f,       // 6 normalized inward frustum planes: dot(p, n) + d >= -r
  frust1: vec4f,
  frust2: vec4f,
  frust3: vec4f,
  frust4: vec4f,
  frust5: vec4f,
  extra: vec4f,        // x: ssaaStep, y: ssaaTotal, z: scoreMode, w: blitMode
};

struct InstanceData {
  pos_scale: vec4f,    // xyz: world pos, w: uniform scale
  rot_rad: vec4f,      // x: cosYaw, y: sinYaw, z: world boundRad, w: windPhase
  tint: vec3f,         // rgb: color tint multiplier
  archId: u32,         // archetype index (0..15 veg/rock, 16..79 terrain chunks)
};

struct ArchInfo {
  pktStart: vec4u,     // global start in pktNodes for L0..L3
  pktCount: vec4u,     // count in pktNodes for L0..L3
  minErrR: vec4f,      // min local errR for L0..L3
  maxParErrR: vec4f,   // max local parent errR for L0..L3 (L3 = 1e9)
  triIdxStart: vec4u,  // firstIndex in triIdxBuf for L0..L3
  triIdxCount: vec4u,  // indexCount in triIdxBuf for L0..L3
  triBaseVert: vec4u,  // baseVertex for L0..L3
  triInstBase: vec4u,  // start offset in visInstIds for (arch, L0..L3)
  triErrR: vec4f,      // representative local errR for fair triangle LOD L0..L3
};

struct PktNode {
  pos_st: vec4f,       // xyz: local centroid, w: local tangent radius st
  norm_err: vec4f,     // xyz: local normal, w: local bounding sphere errR
  alb_rough: vec4f,    // rgb: linear albedo, w: Toksvig rough_eff
  cov_rlen_w: vec3f,   // x: alpha_cov, y: r_len, z: windW
  nodeMeta: u32,       // bits 0..15: parentLocalIdx (0xFFFF=root), 16..17: level, 18..19: matId
};

struct ProjPkt {
  scr: vec4f,          // x: sx (px), y: sy (px), z: viewZ, w: sRadDraw (px)
  wp_cov: vec4f,       // xyz: world pos, w: effAlphaCov
  packed: vec4u,       // x: pack2x16snorm(nx,ny), y: pack2x16snorm(nz,rough),
                       // z: pack4x8unorm(sqrt(alb), rLen), w: matId | (level << 4)
};

struct WorkItem {
  instIdx: u32,
  nodeStart: u32,
  nodeCount: u32,
  archBase: u32,
};

struct Counters {
  workItemCount: atomic<u32>,
  activePkts: atomic<u32>,
  overflowPkts: atomic<u32>,
  overflowRefs: atomic<u32>,
  lvlCount0: atomic<u32>,
  lvlCount1: atomic<u32>,
  lvlCount2: atomic<u32>,
  lvlCount3: atomic<u32>,
};

struct CountersRO {
  workItemCount: u32,
  activePkts: u32,
  overflowPkts: u32,
  overflowRefs: u32,
  lvlCount0: u32,
  lvlCount1: u32,
  lvlCount2: u32,
  lvlCount3: u32,
};

struct IndirectDisp {
  nodeDispX: atomic<u32>,
  nodeDispY: u32,
  nodeDispZ: u32,
  pad0: u32,
  binDispX: u32,
  binDispY: u32,
  binDispZ: u32,
  pad1: u32,
};
`;

const COMMON_HELPERS = /* wgsl */`
fn xformPos(localP: vec3f, inst: InstanceData, windW: f32, u: CamU) -> vec3f {
  let c = inst.rot_rad.x;
  let s = inst.rot_rad.y;
  let sc = inst.pos_scale.w;
  var rp = vec3f(
    (localP.x * c - localP.z * s) * sc,
    localP.y * sc,
    (localP.x * s + localP.z * c) * sc
  );
  if (u.windOpt.x > 0.0001 && windW > 0.0001) {
    let ph = u.sceneOpt.w * 1.95 + inst.rot_rad.w + rp.y * 0.45;
    let sway = (sin(ph) + 0.35 * sin(ph * 2.13 + 1.1)) * u.windOpt.x * windW * sc;
    rp.x += sway;
    rp.z += sway * 0.42;
  }
  return inst.pos_scale.xyz + rp;
}

fn xformDir(localD: vec3f, inst: InstanceData) -> vec3f {
  let c = inst.rot_rad.x;
  let s = inst.rot_rad.y;
  return normalize(vec3f(
    localD.x * c - localD.z * s,
    localD.y,
    localD.x * s + localD.z * c
  ));
}

fn sphereInFrustum(center: vec3f, radius: f32, u: CamU) -> bool {
  if (dot(center, u.frust0.xyz) + u.frust0.w < -radius) { return false; }
  if (dot(center, u.frust1.xyz) + u.frust1.w < -radius) { return false; }
  if (dot(center, u.frust2.xyz) + u.frust2.w < -radius) { return false; }
  if (dot(center, u.frust3.xyz) + u.frust3.w < -radius) { return false; }
  if (dot(center, u.frust4.xyz) + u.frust4.w < -radius) { return false; }
  if (dot(center, u.frust5.xyz) + u.frust5.w < -radius) { return false; }
  return true;
}

fn evalNodeProj(worldP: vec3f, worldSt: f32, worldBoundR: f32, u: CamU) -> f32 {
  let vz = dot(worldP - u.pos_tanX.xyz, u.fwd_far.xyz);
  let zEff = max(vz - worldBoundR, u.up_near.w);
  return worldSt * u.lodOpt.y / zEff;
}
`;

const COMMON_SHADING = /* wgsl */`
fn skyCol(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.66, 0.78, 0.92);
  let zenith  = vec3f(0.14, 0.36, 0.76);
  let ground  = vec3f(0.18, 0.21, 0.14);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.50)),
    mix(horizon, ground, clamp(-y * 4.5, 0.0, 1.0)),
    y < 0.0
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.91, 0.74) * (0.26 * pow(sd, 14.0) + 1.8 * pow(sd, 240.0));
  return sky;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn sampleShadowPCF(
  wp: vec3f,
  n: vec3f,
  shTex: texture_depth_2d,
  shSamp: sampler_comparison,
  u: CamU
) -> f32 {
  if (u.windOpt.y < 0.5) { return 1.0; }
  let ndl = max(dot(n, u.sunDir_int.xyz), 0.0);
  let pBias = wp + n * (0.08 + 0.16 * (1.0 - ndl));
  let q = pBias - u.shOrigin.xyz;
  let sx = dot(q, u.shRight.xyz) / u.shOrigin.w;
  let sy = dot(q, u.shUp.xyz) / u.shOrigin.w;
  let sz = (dot(q, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let dz = sz - u.sunCol_bias.w;
  let invRes = 1.0 / u.shUp.w;
  var vis = 0.0;
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f(-0.75, -0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f( 0.75, -0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f(-0.75,  0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f( 0.75,  0.75) * invRes, dz);
  return vis * 0.25;
}

fn shadeAlpineSurface(
  wp: vec3f,
  nRaw: vec3f,
  rd: vec3f,
  baseAlb: vec3f,
  roughIn: f32,
  rLen: f32,
  matId: u32,
  sunVis: f32,
  u: CamU
) -> vec3f {
  var n = normalize(nRaw);
  let vDir = -rd;
  let isFoliage = (matId > 0u);
  if (isFoliage && dot(n, vDir) < 0.0) {
    n = -n;
  }
  let ndv = max(dot(n, vDir), 0.02);
  let sunDir = u.sunDir_int.xyz;
  let sunRad = u.sunCol_bias.rgb * u.sunDir_int.w;
  let rough = clamp(roughIn, 0.12, 0.96);

  // Direct directional N.L and vMF isotropic foliage wrap (exact hemisphere average)
  let ndlDir = max(dot(n, sunDir), 0.0);
  let backDir = max(dot(-n, sunDir), 0.0);
  let vdl = dot(vDir, sunDir);
  let sinVL = sqrt(max(1.0 - vdl * vdl, 0.0));
  let ndlIso = 0.25 + 0.25 * vdl + 0.068 * sinVL;
  let backIso = 0.25 - 0.25 * vdl + 0.068 * sinVL;
  let isoW = select(0.0, clamp(1.0 - rLen, 0.0, 1.0), isFoliage);
  let ndl = mix(ndlDir, ndlIso, isoW);
  let backL = mix(backDir, backIso, isoW);

  // Specular GGX with Toksvig pre-filtered roughness
  let f0 = select(vec3f(0.032), vec3f(0.048), matId == 1u);
  let kd = vec3f(1.0) - f0;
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
  let specDirect = (D * gV * gL * F) / max(4.0 * ndv * max(ndl, 0.04), 0.01);

  // Subtle waxy translucency on backlit pine needles / grass blades
  let transW = select(0.0, 0.28, isFoliage);
  let directDiff = kd * baseAlb * 0.31830989 * (ndl + transW * backL);
  let direct = (directDiff + specDirect * ndl) * sunRad * sunVis;

  // Alpine sky + sunlit meadow ground hemisphere ambient
  let skyHem = vec3f(0.36, 0.54, 0.86);
  let gndHem = vec3f(0.24, 0.25, 0.15);
  let upMix = mix(n.y * 0.5 + 0.5, 0.54, isoW * 0.75);
  let hemiIrr = mix(gndHem, skyHem, upMix);
  let ambDiff = kd * baseAlb * hemiIrr * 0.72;

  let rDir = reflect(rd, n);
  let envCol = mix(skyCol(rDir, sunDir), hemiIrr, clamp(rough * 0.85, 0.0, 1.0));
  let fres = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  let ambSpec = envCol * fres * (0.35 * (1.0 - 0.6 * rough));

  var col = direct + ambDiff + ambSpec;

  // Atmospheric aerial perspective toward sunlit alpine horizon
  let dist = length(wp - u.pos_tanX.xyz);
  let fogT = 1.0 - exp(-dist * 0.0020);
  let fogCol = mix(skyCol(rd, sunDir), vec3f(0.62, 0.74, 0.88), 0.35);
  col = mix(col, fogCol, clamp(fogT, 0.0, 0.58));
  return col;
}

fn lodHeatmapColor(lvl: u32) -> vec3f {
  if (lvl == 0u) { return vec3f(0.10, 0.75, 0.96); } // L0: Cyan (finest micro-leaves)
  if (lvl == 1u) { return vec3f(0.22, 0.86, 0.38); } // L1: Emerald
  if (lvl == 2u) { return vec3f(0.96, 0.72, 0.14); } // L2: Amber
  return vec3f(0.94, 0.24, 0.52);                    // L3: Magenta (coarsest pre-filtered)
}
`;

// ============================================================
// 1. FAIR TRIANGLE GPU FRUSTUM CULL & 4-LEVEL LOD SELECTOR
// ============================================================
export const SHADER_TRI_LOD_SELECT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

struct DrawIndexedIndirect {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> archInfos: array<ArchInfo>;
@group(0) @binding(3) var<storage, read_write> visInstIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> drawArgs: array<DrawIndexedIndirect>;

@compute @workgroup_size(64)
fn csTriLodSelect(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nInst = u32(u.sceneOpt.x);
  if (idx >= nInst) { return; }

  let inst = instances[idx];
  let arch = archInfos[inst.archId];
  let center = inst.pos_scale.xyz;
  let rad = inst.rot_rad.z;

  if (!sphereInFrustum(center, rad, u)) { return; }

  var lod = 0u;
  if (u.shFwd.w < 0.5) {
    // Fair 4-level triangle LOD aligned to the EXACT same L1/L2/L3 screen thresholds as Hier WP
    let sc = inst.pos_scale.w;
    let thresh = u.lodOpt.x;
    let vz = dot(center - u.pos_tanX.xyz, u.fwd_far.xyz);
    let zEff = max(vz - rad * 0.65, u.up_near.w);
    let focal = u.lodOpt.y;
    let p1 = (arch.triErrR.y * sc) * focal / zEff;
    let p2 = (arch.triErrR.z * sc) * focal / zEff;
    let p3 = (arch.triErrR.w * sc) * focal / zEff;
    if (p1 >= thresh) {
      lod = 0u;
    } else if (p2 >= thresh) {
      lod = 1u;
    } else if (p3 >= thresh) {
      lod = 2u;
    } else {
      lod = 3u;
    }
  }

  let cmdIdx = inst.archId * 4u + lod;
  let slot = atomicAdd(&drawArgs[cmdIdx].instanceCount, 1u);
  let baseOff = select(
    select(arch.triInstBase.z, arch.triInstBase.w, lod == 3u),
    select(arch.triInstBase.x, arch.triInstBase.y, lod == 1u),
    lod < 2u
  );
  visInstIds[baseOff + slot] = idx;
}
`;

// ============================================================
// 2. TRIANGLE SHADOW PASS (2048x2048 ortho depth32float, 24 B compact vertex)
// ============================================================
export const SHADER_TRI_SHADOW = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

struct VIn {
  @location(0) pos: vec3f,
  @location(1) normWindPack: u32,
  @location(2) albRoughPack: u32,
  @location(3) matId: u32,
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> visInstIds: array<u32>;
@group(0) @binding(3) var<storage, read> archInfos: array<ArchInfo>;

@vertex
fn vsTriShadow(v: VIn, @builtin(instance_index) instSlot: u32) -> @builtin(position) vec4f {
  let cmdIdx = v.matId >> 4u;
  let arch = archInfos[cmdIdx >> 2u];
  let lod = cmdIdx & 3u;
  let baseOff = select(
    select(arch.triInstBase.z, arch.triInstBase.w, lod == 3u),
    select(arch.triInstBase.x, arch.triInstBase.y, lod == 1u),
    lod < 2u
  );
  let instIdx = visInstIds[baseOff + instSlot];
  let inst = instances[instIdx];
  let nw = unpack4x8snorm(v.normWindPack);
  let wp = xformPos(v.pos, inst, max(nw.w, 0.0), u);
  let shVp = mat4x4f(u.shVp0, u.shVp1, u.shVp2, u.shVp3);
  return shVp * vec4f(wp, 1.0);
}
`;

// ============================================================
// 3. TRIANGLE MAIN RENDER PASS (1x and 4x MSAA, 24 B compact vertex, linear HDR out)
// ============================================================
export const SHADER_TRI_RENDER = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

struct VIn {
  @location(0) pos: vec3f,
  @location(1) normWindPack: u32,
  @location(2) albRoughPack: u32,
  @location(3) matId: u32,
};

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) alb: vec3f,
  @location(3) rough_mat: vec2f,
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> visInstIds: array<u32>;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSamp: sampler_comparison;
@group(0) @binding(5) var<storage, read> archInfos: array<ArchInfo>;

@vertex
fn vsTriRender(v: VIn, @builtin(instance_index) instSlot: u32) -> VOut {
  let cmdIdx = v.matId >> 4u;
  let matOnly = v.matId & 0xFu;
  let arch = archInfos[cmdIdx >> 2u];
  let lod = cmdIdx & 3u;
  let baseOff = select(
    select(arch.triInstBase.z, arch.triInstBase.w, lod == 3u),
    select(arch.triInstBase.x, arch.triInstBase.y, lod == 1u),
    lod < 2u
  );
  let instIdx = visInstIds[baseOff + instSlot];
  let inst = instances[instIdx];
  let nw = unpack4x8snorm(v.normWindPack);
  let ar = unpack4x8unorm(v.albRoughPack);
  let wp = xformPos(v.pos, inst, max(nw.w, 0.0), u);
  let wn = xformDir(nw.xyz, inst);
  let vp = mat4x4f(u.vp0, u.vp1, u.vp2, u.vp3);
  var vo: VOut;
  vo.clip = vp * vec4f(wp, 1.0);
  vo.wp = wp;
  vo.wn = wn;
  let linAlb = ar.rgb * ar.rgb;
  vo.alb = clamp(linAlb * inst.tint, vec3f(0.0), vec3f(1.0));
  vo.rough_mat = vec2f(ar.w, f32(matOnly));
  return vo;
}

@fragment
fn fsTriRender(fi: VOut) -> @location(0) vec4f {
  let rd = normalize(fi.wp - u.pos_tanX.xyz);
  let wn = normalize(fi.wn);
  let matId = u32(fi.rough_mat.y + 0.5);
  let sunVis = sampleShadowPCF(fi.wp, wn, shadowTex, shadowSamp, u);
  let col = shadeAlpineSurface(fi.wp, wn, rd, fi.alb, fi.rough_mat.x, 1.0, matId, sunVis, u);
  return vec4f(col, 1.0);
}
`;

// ============================================================
// 4. SKY BACKGROUND PASS (for Triangle passes before geometry)
// ============================================================
export const SHADER_SKY_BG = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_SHADING}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@group(0) @binding(0) var<uniform> u: CamU;

@vertex
fn vsSkyBg(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.999999, 1.0);
  vo.uv = pts[vid] * 0.5 + 0.5;
  return vo;
}

@fragment
fn fsSkyBg(fi: VOut) -> @location(0) vec4f {
  let ndcX = fi.uv.x * 2.0 - 1.0;
  let ndcY = fi.uv.y * 2.0 - 1.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (ndcX * u.pos_tanX.w) +
    u.up_near.xyz * (ndcY * u.right_tanY.w)
  );
  return vec4f(skyCol(rd, u.sunDir_int.xyz), 1.0);
}
`;

// ============================================================
// 5. WAVE-PACKET SHADOW PASS (Instanced Discs into 2048^2 Depth)
// ============================================================
export const SHADER_WP_SHADOW = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

struct ShadowDisc {
  instIdx: u32,
  nodeIdx: u32,
};

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) localXY: vec2f,
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> pktNodes: array<PktNode>;
@group(0) @binding(3) var<storage, read> shDiscs: array<ShadowDisc>;

@vertex
fn vsWpShadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let cxy = corners[vid];
  let sd = shDiscs[iid];
  let inst = instances[sd.instIdx];
  let nd = pktNodes[sd.nodeIdx];
  let wp = xformPos(nd.pos_st.xyz, inst, nd.cov_rlen_w.z, u);
  let covScale = sqrt(clamp(nd.cov_rlen_w.x, 0.15, 1.0));
  let matId = (nd.nodeMeta >> 18u) & 3u;
  let radW = nd.pos_st.w * inst.pos_scale.w * covScale * select(1.05, 0.95, matId == 0u);
  var pWorld: vec3f;
  if (matId == 0u) {
    // Orient solid discs (terrain, trunks, boulders) on their surface tangent plane + small bias along light ray
    // so terrain never sticks up into the air and self-shadows the valley floor!
    let wn = xformDir(nd.norm_err.xyz, inst);
    let refU = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(wn.y) > 0.9);
    let t1 = normalize(cross(refU, wn));
    let t2 = cross(wn, t1);
    pWorld = wp + t1 * (cxy.x * radW) + t2 * (cxy.y * radW) + u.shFwd.xyz * 0.35;
  } else {
    pWorld = wp + u.shRight.xyz * (cxy.x * radW) + u.shUp.xyz * (cxy.y * radW) + u.shFwd.xyz * 0.12;
  }
  let shVp = mat4x4f(u.shVp0, u.shVp1, u.shVp2, u.shVp3);
  var vo: VOut;
  vo.clip = shVp * vec4f(pWorld, 1.0);
  vo.localXY = cxy;
  return vo;
}

@fragment
fn fsWpShadow(fi: VOut) {
  if (dot(fi.localXY, fi.localXY) > 1.0) { discard; }
}
`;

// ============================================================
// 6. WAVE-PACKET STAGE 1: INSTANCE FRUSTUM CULL & LEVEL DISPATCH
// ============================================================
export const SHADER_WP_INST_CUT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> archInfos: array<ArchInfo>;
@group(0) @binding(3) var<storage, read_write> workItems: array<WorkItem>;
@group(0) @binding(4) var<storage, read_write> counters: Counters;
@group(0) @binding(5) var<storage, read_write> indirectDisp: IndirectDisp;

fn emitLevelBatches(instIdx: u32, startNode: u32, countNode: u32, archBase: u32, maxItems: u32) {
  if (countNode == 0u) { return; }
  let nGroups = (countNode + 255u) / 256u;
  let baseSlot = atomicAdd(&counters.workItemCount, nGroups);
  let effGroups = select(0u, min(nGroups, maxItems - baseSlot), baseSlot < maxItems);
  if (effGroups > 0u) {
    atomicAdd(&indirectDisp.nodeDispX, effGroups);
  }
  for (var g = 0u; g < effGroups; g = g + 1u) {
    let off = g * 256u;
    let cnt = min(256u, countNode - off);
    workItems[baseSlot + g] = WorkItem(instIdx, startNode + off, cnt, archBase);
  }
}

@compute @workgroup_size(64)
fn csWpInstCut(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nInst = u32(u.sceneOpt.x);
  if (idx >= nInst) { return; }

  let inst = instances[idx];
  let center = inst.pos_scale.xyz;
  let rad = inst.rot_rad.z;
  if (!sphereInFrustum(center, rad, u)) { return; }

  let arch = archInfos[inst.archId];
  let archBase = arch.pktStart.x;
  let maxItems = 65535u;

  if (u.lodOpt.z > 0.5) {
    // Ablation mode: unfiltered flat leaf packets (L0 only)
    emitLevelBatches(idx, arch.pktStart.x, arch.pktCount.x, archBase, maxItems);
    return;
  }

  let sc = inst.pos_scale.w;
  let thresh = u.lodOpt.x;
  let focal = u.lodOpt.y;
  let vz = dot(center - u.pos_tanX.xyz, u.fwd_far.xyz);
  let zMin = max(vz - rad * 1.15, u.up_near.w);
  let zMax = max(vz + rad * 1.15, u.up_near.w);

  // Conservative superset per level (100% exact: never drops an active cut node!)
  var starts = array<u32, 4>(arch.pktStart.x, arch.pktStart.y, arch.pktStart.z, arch.pktStart.w);
  var counts = array<u32, 4>(arch.pktCount.x, arch.pktCount.y, arch.pktCount.z, arch.pktCount.w);
  var minE = array<f32, 4>(arch.minErrR.x, arch.minErrR.y, arch.minErrR.z, arch.minErrR.w);
  var maxPE = array<f32, 4>(arch.maxParErrR.x, arch.maxParErrR.y, arch.maxParErrR.z, arch.maxParErrR.w);

  for (var lvl = 0u; lvl < 4u; lvl = lvl + 1u) {
    let parCanFail = (lvl == 3u) || ((maxPE[lvl] * sc * focal / zMin) >= thresh * 0.96);
    let selfCanPass = (lvl == 0u) || ((minE[lvl] * sc * focal / zMax) < thresh * 1.04);
    if (parCanFail && selfCanPass) {
      emitLevelBatches(idx, starts[lvl], counts[lvl], archBase, maxItems);
    }
  }
}
`;

// ============================================================
// 7. WAVE-PACKET STAGE 2: EXACT BRANCHLESS HIERARCHY CUT + PROJECTION
// ============================================================
export const SHADER_WP_NODE_CUT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var<storage, read> pktNodes: array<PktNode>;
@group(0) @binding(3) var<storage, read> workItems: array<WorkItem>;
@group(0) @binding(4) var<storage, read_write> projPkts: array<ProjPkt>;
@group(0) @binding(5) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> counters: Counters;

@compute @workgroup_size(256)
fn csWpNodeCut(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let wi = workItems[wid.x];
  if (lid.x >= wi.nodeCount) { return; }

  let nodeIdx = wi.nodeStart + lid.x;
  let inst = instances[wi.instIdx];
  let nd = pktNodes[nodeIdx];
  let sc = inst.pos_scale.w;
  let lvl = (nd.nodeMeta >> 16u) & 3u;
  let matId = (nd.nodeMeta >> 18u) & 3u;
  let parLocal = nd.nodeMeta & 0xFFFFu;

  let wp = xformPos(nd.pos_st.xyz, inst, nd.cov_rlen_w.z, u);
  let stW = nd.pos_st.w * sc;
  let boundW = nd.norm_err.w * sc;

  if (u.lodOpt.z < 0.5) {
    // Exact monotonic cut test:
    //   parentProj >= thresh && selfProj < thresh
    // Guaranteed zero holes & zero double-counting because parent sphere encloses child sphere
    // (zEff_parent <= zEff_child) and st_parent > st_child strictly.
    let thresh = u.lodOpt.x;
    let selfProj = evalNodeProj(wp, stW, boundW, u);
    let selfPass = (lvl == 0u) || (selfProj < thresh);
    if (!selfPass) { return; }

    var parentPass = (lvl == 3u) || (parLocal == 0xFFFFu);
    if (!parentPass) {
      let parNd = pktNodes[wi.archBase + parLocal];
      let parWp = xformPos(parNd.pos_st.xyz, inst, parNd.cov_rlen_w.z, u);
      let parStW = parNd.pos_st.w * sc;
      let parBoundW = parNd.norm_err.w * sc;
      let parProj = evalNodeProj(parWp, parStW, parBoundW, u);
      parentPass = (parProj >= thresh);
    }
    if (!parentPass) { return; }
  }

  // Camera projection
  let rel = wp - u.pos_tanX.xyz;
  let vz = dot(rel, u.fwd_far.xyz);
  if (vz <= u.up_near.w || vz >= u.fwd_far.w) { return; }

  let vx = dot(rel, u.right_tanY.xyz);
  let vy = dot(rel, u.up_near.xyz);
  let w = u.view.x;
  let h = u.view.y;
  let ndcX = vx / (vz * u.pos_tanX.w);
  let ndcY = vy / (vz * u.right_tanY.w);
  let sx = (ndcX * 0.5 + 0.5) * w;
  let sy = (0.5 - ndcY * 0.5) * h;

  let sRadRaw = stW * u.lodOpt.y / vz;

  // Sub-pixel analytic area-preserving pre-filtering clamp (zero sub-pixel popping!)
  let isSolid = (matId == 0u);
  let minDrawRad = select(0.82, 0.72, u.lodOpt.z > 0.5);
  let maxDrawRad = select(48.0, 180.0, isSolid);
  let sRadDraw = clamp(max(sRadRaw, minDrawRad), minDrawRad, maxDrawRad);
  let areaRatio = min(1.0, (sRadRaw / sRadDraw) * (sRadRaw / sRadDraw));
  let effCov = select(
    clamp(nd.cov_rlen_w.x * areaRatio, 0.0, 0.99),
    clamp(nd.cov_rlen_w.x * min(1.0, areaRatio * 1.45), 0.05, 1.0),
    isSolid
  );
  if (effCov < 0.008) { return; }

  if (sx + sRadDraw < 0.0 || sx - sRadDraw >= w || sy + sRadDraw < 0.0 || sy - sRadDraw >= h) {
    return;
  }

  let maxActive = u32(u.sceneOpt.y);
  let outIdx = atomicAdd(&counters.activePkts, 1u);
  if (outIdx >= maxActive) {
    atomicAdd(&counters.overflowPkts, 1u);
    return;
  }

  // Per-level telemetry counters
  if (lvl == 0u) { atomicAdd(&counters.lvlCount0, 1u); }
  else if (lvl == 1u) { atomicAdd(&counters.lvlCount1, 1u); }
  else if (lvl == 2u) { atomicAdd(&counters.lvlCount2, 1u); }
  else { atomicAdd(&counters.lvlCount3, 1u); }

  let wn = xformDir(nd.norm_err.xyz, inst);
  let alb = clamp(nd.alb_rough.rgb * inst.tint, vec3f(0.0), vec3f(1.0));
  let albEnc = sqrt(alb);

  projPkts[outIdx] = ProjPkt(
    vec4f(sx, sy, vz, sRadDraw),
    vec4f(wp, effCov),
    vec4u(
      pack2x16snorm(vec2f(wn.x, wn.y)),
      pack2x16snorm(vec2f(wn.z, clamp(nd.alb_rough.w, 0.0, 1.0))),
      pack4x8unorm(vec4f(albEnc.r, albEnc.g, albEnc.b, clamp(nd.cov_rlen_w.y, 0.0, 1.0))),
      matId | (lvl << 4u)
    )
  );

  // Count overlapping 16x16 tiles
  let tilesX = i32(u.view.z);
  let tilesY = i32(u.view.w);
  let tx0 = clamp(i32(floor((sx - sRadDraw) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + sRadDraw) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - sRadDraw) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + sRadDraw) * 0.0625)), 0, tilesY - 1);
  for (var ty = ty0; ty <= ty1; ty = ty + 1) {
    let rowBase = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx = tx + 1) {
      atomicAdd(&tileCounts[u32(rowBase + tx)], 1u);
    }
  }
}
`;

// ============================================================
// 8. WAVE-PACKET STAGE 3: SINGLE-WORKGROUP PREFIX SUM OVER TILES
// ============================================================
export const SHADER_WP_PREFIX = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursor: array<u32>;
@group(0) @binding(4) var<storage, read> counters: CountersRO;
@group(0) @binding(5) var<storage, read_write> indirectDisp: IndirectDisp;

var<workgroup> shSums: array<u32, 256>;
var<workgroup> shNumTiles: u32;

@compute @workgroup_size(256)
fn csWpPrefix(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid == 0u) {
    shNumTiles = u32(u.view.z) * u32(u.view.w);
    let activeN = min(counters.activePkts, u32(u.sceneOpt.y));
    indirectDisp.binDispX = max((activeN + 255u) / 256u, 1u);
    indirectDisp.binDispY = 1u;
    indirectDisp.binDispZ = 1u;
  }
  workgroupBarrier();
  let nTiles = workgroupUniformLoad(&shNumTiles);
  let perT = (nTiles + 255u) / 256u;
  let startI = tid * perT;
  let endI = min(startI + perT, nTiles);

  var localSum = 0u;
  for (var i = startI; i < endI; i = i + 1u) {
    localSum += tileCounts[i];
  }
  shSums[tid] = localSum;
  workgroupBarrier();

  // Inclusive Hillis-Steele scan in shared memory (256 threads, uniform)
  for (var stride = 1u; stride < 256u; stride = stride << 1u) {
    var addVal = 0u;
    if (tid >= stride) {
      addVal = shSums[tid - stride];
    }
    workgroupBarrier();
    shSums[tid] += addVal;
    workgroupBarrier();
  }

  let prevIdx = select(0u, tid - 1u, tid > 0u);
  let baseOff = select(0u, shSums[prevIdx], tid > 0u);
  var cur = baseOff;
  for (var i = startI; i < endI; i = i + 1u) {
    tileOffsets[i] = cur;
    tileCursor[i] = cur;
    cur += tileCounts[i];
  }
}
`;

// ============================================================
// 9. WAVE-PACKET STAGE 4: TILE SCATTER BINNING
// ============================================================
export const SHADER_WP_BIN = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read_write> tileCursor: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileRefs: array<u32>;
@group(0) @binding(4) var<storage, read> counters: CountersRO;

@compute @workgroup_size(256)
fn csWpBin(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let activeN = min(counters.activePkts, u32(u.sceneOpt.y));
  if (idx >= activeN) { return; }

  let p = projPkts[idx].scr;
  let sx = p.x;
  let sy = p.y;
  let r = p.w;
  let tilesX = i32(u.view.z);
  let tilesY = i32(u.view.w);
  let tx0 = clamp(i32(floor((sx - r) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + r) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - r) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + r) * 0.0625)), 0, tilesY - 1);
  let maxRefs = u32(u.sceneOpt.z);

  for (var ty = ty0; ty <= ty1; ty = ty + 1) {
    let rowBase = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx = tx + 1) {
      let slot = atomicAdd(&tileCursor[u32(rowBase + tx)], 1u);
      if (slot < maxRefs) {
        tileRefs[slot] = idx;
      }
    }
  }
}
`;

// ============================================================
// 10. WAVE-PACKET STAGE 5: FRONT-TO-BACK ANALYTIC COVERAGE TILE RESOLVE
// ============================================================
export const SHADER_WP_RESOLVE = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSamp: sampler_comparison;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba16float, write>;

var<workgroup> shStart: u32;
var<workgroup> shCount: u32;
var<workgroup> shBatchN: u32;
var<workgroup> shSlabTotal: u32;
var<workgroup> shAnyAlive: atomic<u32>;
var<workgroup> shKeys: array<u32, 256>;
var<workgroup> shVals: array<u32, 256>;
var<workgroup> shPkts: array<ProjPkt, 256>;

fn depthToU16(vz: f32, nearZ: f32, farZ: f32) -> u32 {
  let t = clamp(log(max(vz, nearZ) / nearZ) / log(farZ / nearZ), 0.0, 1.0);
  return u32(t * 65534.0 + 0.5);
}

@compute @workgroup_size(16, 16)
fn csWpResolve(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.y * 16u + lid.x;
  let tilesX = u32(u.view.z);
  let tileIdx = wid.y * tilesX + wid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  let inBounds = (px < w) && (py < h);

  if (tid == 0u) {
    shStart = tileOffsets[tileIdx];
    shCount = tileCounts[tileIdx];
  }
  workgroupBarrier();
  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);

  let pxf = f32(px) + 0.5;
  let pyf = f32(py) + 0.5;
  let ndcX = (pxf / u.view.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (pyf / u.view.y) * 2.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (ndcX * u.pos_tanX.w) +
    u.up_near.xyz * (ndcY * u.right_tanY.w)
  );
  let bgSky = skyCol(rd, u.sunDir_int.xyz);

  if (tCount == 0u) {
    if (inBounds) {
      textureStore(outTex, vec2u(px, py), vec4f(bgSky, 1.0));
    }
    return;
  }

  let maxRefs = u32(u.sceneOpt.z);
  let nearZ = u.up_near.w;
  let farZ = u.fwd_far.w;
  let logRatio = log(farZ / nearZ);
  let isHeatmap = (u.lodOpt.w > 0.5);

  var folCol = vec3f(0.0);
  var T = 1.0;

  // Solid surface layer accumulator (terrain, trunks, boulders — pinhole-free tangent-plane splatting)
  // Flushes cleanly into (folCol, T) whenever a deeper surface layer starts, eliminating sky halos!
  var solidZ = 1e9;
  var solidColSum = vec3f(0.0);
  var solidWSum = 0.0;

  // 1 slab if tile fits in 256 (95%+ of hierarchical tiles); 16 logarithmic depth slabs with sub-batching if larger
  let nSlabs = select(16u, 1u, tCount <= 256u);
  let scanCap = min(tCount, 4096u);

  for (var slab = 0u; slab < nSlabs; slab = slab + 1u) {
    if (tid == 0u) {
      atomicStore(&shAnyAlive, 0u);
      shSlabTotal = 0u;
    }
    workgroupBarrier();

    if (inBounds && T > 0.02) {
      atomicStore(&shAnyAlive, 1u);
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&shAnyAlive) == 0u) {
      break;
    }

    let zLo = select(nearZ * exp(logRatio * (f32(slab) / f32(nSlabs))), 0.0, nSlabs == 1u);
    let zHi = select(nearZ * exp(logRatio * (f32(slab + 1u) / f32(nSlabs))), 1e9, nSlabs == 1u);

    // Determine how many 256-entry sub-batches this slab needs (1 for fast path; exact draining for dense tiles)
    var nSub = 1u;
    if (nSlabs > 1u) {
      if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
      workgroupBarrier();
      for (var base = 0u; base < scanCap; base = base + 256u) {
        let i = base + tid;
        if (i < scanCap && (tStart + i) < maxRefs) {
          let pktId = tileRefs[tStart + i];
          let vz = projPkts[pktId].scr.z;
          if (vz >= zLo && vz < zHi) {
            atomicAdd(&shAnyAlive, 1u);
          }
        }
      }
      workgroupBarrier();
      if (tid == 0u) {
        shSlabTotal = min(atomicLoad(&shAnyAlive), 2048u);
      }
      workgroupBarrier();
      let slabTot = workgroupUniformLoad(&shSlabTotal);
      if (slabTot == 0u) { continue; }
      nSub = (slabTot + 255u) / 256u;
    }

    for (var sub = 0u; sub < nSub; sub = sub + 1u) {
      if (sub > 0u) {
        if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
        workgroupBarrier();
        if (inBounds && T > 0.02) { atomicStore(&shAnyAlive, 1u); }
        workgroupBarrier();
        if (workgroupUniformLoad(&shAnyAlive) == 0u) { break; }
      }

      if (nSlabs == 1u) {
        if (tid < tCount && (tStart + tid) < maxRefs) {
          let pktId = tileRefs[tStart + tid];
          let vz = projPkts[pktId].scr.z;
          shKeys[tid] = (depthToU16(vz, nearZ, farZ) << 16u) | tid;
          shVals[tid] = pktId;
        } else {
          shKeys[tid] = 0xFFFFFFFFu;
          shVals[tid] = 0u;
        }
        if (tid == 0u) { shBatchN = min(tCount, 256u); }
        workgroupBarrier();
      } else {
        shKeys[tid] = 0xFFFFFFFFu;
        shVals[tid] = 0u;
        if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
        workgroupBarrier();

        let subLo = sub * 256u;
        let subHi = subLo + 256u;
        for (var base = 0u; base < scanCap; base = base + 256u) {
          let i = base + tid;
          if (i < scanCap && (tStart + i) < maxRefs) {
            let pktId = tileRefs[tStart + i];
            let vz = projPkts[pktId].scr.z;
            if (vz >= zLo && vz < zHi) {
              let matchIdx = atomicAdd(&shAnyAlive, 1u);
              if (matchIdx >= subLo && matchIdx < subHi) {
                let slot = matchIdx - subLo;
                shKeys[slot] = (depthToU16(vz, nearZ, farZ) << 16u) | slot;
                shVals[slot] = pktId;
              }
            }
          }
        }
        workgroupBarrier();
        if (tid == 0u) {
          let tot = atomicLoad(&shAnyAlive);
          shBatchN = select(0u, min(tot - subLo, 256u), tot > subLo);
        }
        workgroupBarrier();
      }

      let batchN = workgroupUniformLoad(&shBatchN);
      if (batchN == 0u) { continue; }

      // Parallel 256-element Bitonic sort by front-to-back depth in shared memory
      for (var k = 2u; k <= 256u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
          let ixj = tid ^ j;
          if (ixj > tid) {
            let aK = shKeys[tid];
            let bK = shKeys[ixj];
            let asc = (tid & k) == 0u;
            let doSwap = select((aK < bK), (aK > bK), asc);
            if (doSwap) {
              shKeys[tid] = bK;
              shKeys[ixj] = aK;
              let aV = shVals[tid];
              shVals[tid] = shVals[ixj];
              shVals[ixj] = aV;
            }
          }
          workgroupBarrier();
        }
      }

      // Coalesced load of sorted ProjPkt structs into shared memory
      if (tid < batchN) {
        shPkts[tid] = projPkts[shVals[tid]];
      }
      workgroupBarrier();

      // Front-to-back pixel compositing with tangent-plane solid splatting & layer flushing
      if (inBounds && T > 0.02) {
        for (var i = 0u; i < batchN; i = i + 1u) {
          let pkt = shPkts[i];
          let vz = pkt.scr.z;

          // Flush completed foreground solid surface layer before compositing anything deeper
          if (solidWSum > 0.0001) {
            let epsSolid = max(0.06 * solidZ, 0.28);
            if (vz > solidZ + epsSolid) {
              let sAlpha = smoothstep(0.02, 0.28, solidWSum);
              let sCol = solidColSum / solidWSum;
              folCol += T * sAlpha * sCol;
              T *= (1.0 - sAlpha);
              solidColSum = vec3f(0.0);
              solidWSum = 0.0;
              solidZ = 1e9;
              if (T < 0.02) { break; }
            }
          }

          let dx = pxf - pkt.scr.x;
          let dy = pyf - pkt.scr.y;
          let r = pkt.scr.w;
          var r2 = (dx * dx + dy * dy) / (r * r);
          if (r2 >= 1.0) { continue; }

          let pktMeta = pkt.packed.w;
          let matId = pktMeta & 0xFu;
          let lvl = (pktMeta >> 4u) & 3u;
          let isSolid = (matId == 0u);

          let nxy = unpack2x16snorm(pkt.packed.x);
          let nzr = unpack2x16snorm(pkt.packed.y);
          let arl = unpack4x8unorm(pkt.packed.z);
          let wn = normalize(vec3f(nxy.x, nxy.y, nzr.x));
          let rough = clamp(nzr.y, 0.12, 0.96);
          let alb = arl.rgb * arl.rgb;
          let rLen = arl.w;

          // Ray-plane tangent-disc evaluation for solid surfaces (exact perspective foreshortening + per-pixel shadows!)
          var evalWp = pkt.wp_cov.xyz;
          var hitZ = vz;
          if (isSolid) {
            let denom = dot(rd, wn);
            if (abs(denom) > 0.12) {
              let tHit = dot(pkt.wp_cov.xyz - u.pos_tanX.xyz, wn) / denom;
              if (tHit > u.up_near.w) {
                let hp = u.pos_tanX.xyz + rd * tHit;
                let off = hp - pkt.wp_cov.xyz;
                let stW = max(r * vz / u.lodOpt.y, 1e-4);
                let r2Plane = dot(off, off) / (stW * stW);
                let graze = smoothstep(0.12, 0.28, abs(denom));
                r2 = mix(r2, r2Plane, graze);
                if (r2 >= 1.0) { continue; }
                evalWp = mix(pkt.wp_cov.xyz, hp, graze);
                hitZ = mix(vz, dot(hp - u.pos_tanX.xyz, u.fwd_far.xyz), graze);
              }
            }
          }

          // Smooth C1 radial wave-packet kernel: integral over unit disc = pi/3 (matches Beer-Lambert alphaCov)
          let kRad = (1.0 - r2);
          let kernel = kRad * kRad;

          var shaded: vec3f;
          if (isHeatmap) {
            shaded = lodHeatmapColor(lvl);
          } else {
            let sunVis = sampleShadowPCF(evalWp, wn, shadowTex, shadowSamp, u);
            shaded = shadeAlpineSurface(evalWp, wn, rd, alb, rough, rLen, matId, sunVis, u);
          }

          if (isSolid) {
            let epsS = max(0.06 * min(solidZ, hitZ), 0.28);
            if (solidWSum > 0.0001 && hitZ > solidZ + epsS) {
              let sAlpha = smoothstep(0.02, 0.28, solidWSum);
              let sCol = solidColSum / solidWSum;
              folCol += T * sAlpha * sCol;
              T *= (1.0 - sAlpha);
              solidColSum = vec3f(0.0);
              solidWSum = 0.0;
              solidZ = 1e9;
              if (T < 0.02) { break; }
            }
            if (solidWSum <= 0.0001) {
              solidZ = hitZ;
            }
            let sw = kernel * pkt.wp_cov.w;
            solidColSum += shaded * sw;
            solidWSum += sw;
            if (hitZ < solidZ) { solidZ = hitZ; }
          } else {
            let cov = clamp(pkt.wp_cov.w * kernel, 0.0, 0.98);
            folCol += T * cov * shaded;
            T *= (1.0 - cov);
            if (T < 0.02) { break; }
          }
        }
      }
      workgroupBarrier();
    }
  }

  if (inBounds) {
    var finalCol = folCol;
    if (solidWSum > 0.0001 && T > 0.005) {
      let solidAlpha = smoothstep(0.02, 0.28, solidWSum);
      let solidCol = solidColSum / solidWSum;
      finalCol += T * solidAlpha * solidCol;
      T *= (1.0 - solidAlpha);
    }
    finalCol += T * bgSky;
    textureStore(outTex, vec2u(px, py), vec4f(finalCol, 1.0));
  }
}
`;

// ============================================================
// 11. 16x SSAA ACCUMULATOR + LINEAR-TO-SRGB ACES TONEMAP
// ============================================================
export const SHADER_ACCUM_SSAA = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> accumBuf: array<vec4f>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csAccumSsaa(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let idx = gid.y * w + gid.x;
  let cur = textureLoad(srcTex, vec2u(gid.x, gid.y), 0);
  let stepI = u32(u.extra.x + 0.5);
  let totalF = max(u.extra.y, 1.0);
  var sum = select(accumBuf[idx] + cur, cur, stepI == 0u);
  accumBuf[idx] = sum;
  if (stepI + 1u >= u32(totalF + 0.5)) {
    textureStore(outTex, vec2u(gid.x, gid.y), vec4f(sum.rgb / totalF, 1.0));
  }
}
`;

export const SHADER_TONEMAP = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var srgbOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csTonemap(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let lin = textureLoad(hdrTex, vec2u(gid.x, gid.y), 0).rgb;
  var outRgb: vec3f;
  if (u.lodOpt.w > 0.5) {
    outRgb = clamp(lin, vec3f(0.0), vec3f(1.0));
  } else {
    outRgb = linToSrgb(acesTonemap(lin * u.windOpt.z));
  }
  textureStore(srgbOut, vec2u(gid.x, gid.y), vec4f(outRgb, 1.0));
}
`;

// ============================================================
// 12. GPU ACCURACY & TEMPORAL SHIMMER SCORER (Exact f32 workgroup reduction)
// ============================================================
// Writes 1 vec4f per 16x16 tile into wgScoreBuf:
//   scoreMode == 0 (static):  (sumSqRgb, totalPx, sumSqEdgeRgb, edgePx)
//   scoreMode == 1 (shimmer): (sumSqDeltaLum, edgePx, sumAbsDeltaLum, sumSqAllDeltaLum)
export const SHADER_SCORE = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var texGT: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> wgScoreBuf: array<vec4f>;

var<workgroup> shSum: array<vec4f, 256>;

fn luma(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(16, 16)
fn csScore(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.y * 16u + lid.x;
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  let inB = (gid.x > 1u && gid.x + 2u < w && gid.y > 1u && gid.y + 2u < h);
  let scoreMode = u32(u.extra.z + 0.5);

  var acc = vec4f(0.0);
  if (inB) {
    let p = vec2u(gid.x, gid.y);
    let gtC = textureLoad(texGT, p, 0).rgb;
    let gtL = textureLoad(texGT, vec2u(gid.x - 1u, gid.y), 0).rgb;
    let gtR = textureLoad(texGT, vec2u(gid.x + 1u, gid.y), 0).rgb;
    let gtU = textureLoad(texGT, vec2u(gid.x, gid.y - 1u), 0).rgb;
    let gtD = textureLoad(texGT, vec2u(gid.x, gid.y + 1u), 0).rgb;
    let grad = length(gtR - gtL) + length(gtD - gtU);
    let isEdge = (grad > 0.11);

    if (scoreMode == 0u) {
      let a = textureLoad(texA, p, 0).rgb;
      let d = a - gtC;
      let sq = dot(d, d) / 3.0;
      acc.x = sq;
      acc.y = 1.0;
      if (isEdge) {
        acc.z = sq;
        acc.w = 1.0;
      }
    } else {
      let la = luma(textureLoad(texA, p, 0).rgb);
      let lb = luma(textureLoad(texB, p, 0).rgb);
      let dl = abs(la - lb);
      acc.w = dl * dl;
      if (isEdge) {
        acc.x = dl * dl;
        acc.y = 1.0;
        acc.z = dl;
      }
    }
  }
  shSum[tid] = acc;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      shSum[tid] += shSum[tid + stride];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let tilesX = u32(u.view.z);
    wgScoreBuf[wid.y * tilesX + wid.x] = shSum[0];
  }
}
`;

// ============================================================
// 13. FULLSCREEN BLIT / SPLIT-SCREEN COMPOSITOR TO CANVAS
// ============================================================
export const SHADER_BLIT = /* wgsl */`
${COMMON_STRUCTS}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

@vertex
fn vsBlit(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.0, 1.0);
  vo.uv = vec2f(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5);
  return vo;
}

@fragment
fn fsBlit(fi: VOut) -> @location(0) vec4f {
  let cA = textureSampleLevel(texA, linSamp, fi.uv, 0.0).rgb;
  if (u.extra.w < 0.5) {
    return vec4f(cA, 1.0);
  }
  let cB = textureSampleLevel(texB, linSamp, fi.uv, 0.0).rgb;
  let sx = u.windOpt.w;
  var col = select(cB, cA, fi.uv.x < sx);
  let dxPx = abs(fi.uv.x - sx) * u.view.x;
  if (dxPx < 1.5) {
    col = vec3f(0.96, 0.78, 0.42);
  }
  return vec4f(col, 1.0);
}
`;
