// BitMipVolumetrics — Standalone, Zero-Dependency WebGPU ES Module
// 16.25 KB 2-level 64-bit brick occupancy bitmask + 4-level 6-face directional radiance mip pyramid
// Multi-bounce clouds, smoke, mist, and fire compositing directly over ANY standard triangle scene's colorTex + depthTex.
// Hard WebGPU invariants: <= 3 storage buffers/stage, <= 3 storage textures/stage, <= 8 B shared mem.

const PRESET_MAP = {
  torch_smoke_plume: 0,
  sunlit_clouds: 1,
  volcanic_fire_ash: 2,
  courtyard_mist: 3,
};

function normalize3(v, fallback = [0, 1, 0]) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : fallback.slice();
}

function phaseHGJS(mu, g) {
  const g2 = g * g;
  const denom = Math.max(1e-5, 1.0 + g2 - 2.0 * g * mu);
  return (1.0 - g2) / (4.0 * Math.PI * denom * Math.sqrt(denom));
}

// Exact solid-angle-integrated 6-face HG phases for sun propagation direction (-sunDir)
function computeSunFacePhases(sunDir, g) {
  const dx = -sunDir[0], dy = -sunDir[1], dz = -sunDir[2];
  const N = 16;
  const du = 2.0 / N;
  const integrals = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < N; i++) {
    const u = -1.0 + (i + 0.5) * du;
    for (let j = 0; j < N; j++) {
      const v = -1.0 + (j + 0.5) * du;
      const r2 = 1.0 + u * u + v * v;
      const invR = 1.0 / Math.sqrt(r2);
      const dOmega = (du * du) / (r2 * Math.sqrt(r2));
      integrals[0] += phaseHGJS(( 1.0 * dx + u * dy + v * dz) * invR, g) * dOmega;
      integrals[1] += phaseHGJS((-1.0 * dx + u * dy + v * dz) * invR, g) * dOmega;
      integrals[2] += phaseHGJS(( u * dx + 1.0 * dy + v * dz) * invR, g) * dOmega;
      integrals[3] += phaseHGJS(( u * dx - 1.0 * dy + v * dz) * invR, g) * dOmega;
      integrals[4] += phaseHGJS(( u * dx + v * dy + 1.0 * dz) * invR, g) * dOmega;
      integrals[5] += phaseHGJS(( u * dx + v * dy - 1.0 * dz) * invR, g) * dOmega;
    }
  }
  const sum = integrals.reduce((a, b) => a + b, 0);
  const scale = 6.0 / (4.0 * Math.PI * Math.max(1e-6, sum));
  return integrals.map(v => v * scale);
}

// Exact Voronoi 14-cone (6 cardinal + 8 diagonal) solid-angle-integrated HG weights for any g
function computeVoronoi14Weights(g) {
  const d = 1 / Math.sqrt(3);
  const dirs = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [d, d, d], [d, d, -d], [d, -d, d], [d, -d, -d],
    [-d, d, d], [-d, d, -d], [-d, -d, d], [-d, -d, -d],
  ];
  const sums = new Float64Array(14);
  const N = 24;
  const du = 2.0 / N;
  const faces = [
    (u, v) => [1, u, v], (u, v) => [-1, u, v],
    (u, v) => [u, 1, v], (u, v) => [u, -1, v],
    (u, v) => [u, v, 1], (u, v) => [u, v, -1],
  ];
  for (let f = 0; f < 6; f++) {
    for (let i = 0; i < N; i++) {
      const u = -1.0 + (i + 0.5) * du;
      for (let j = 0; j < N; j++) {
        const v = -1.0 + (j + 0.5) * du;
        const p = faces[f](u, v);
        const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        const invR = 1.0 / Math.sqrt(r2);
        const rx = p[0] * invR, ry = p[1] * invR, rz = p[2] * invR;
        const dOmega = (du * du) / (r2 * Math.sqrt(r2));
        // Closest cone among the 14 directions
        let best = 0, bestDot = -2;
        for (let k = 0; k < 14; k++) {
          const dt = rx * dirs[k][0] + ry * dirs[k][1] + rz * dirs[k][2];
          if (dt > bestDot) { bestDot = dt; best = k; }
        }
        // Incoming direction is +X (forward into +X face => propagation direction is +X, i.e., mu = rx)
        sums[best] += phaseHGJS(rx, g) * dOmega;
      }
    }
  }
  const total = Array.from(sums).reduce((a, b) => a + b, 0) || 1;
  const cardFwd = sums[0] / total;
  const cardBack = sums[1] / total;
  const cardSide = (sums[2] + sums[3] + sums[4] + sums[5]) / (4 * total);
  const diagFwd = (sums[6] + sums[7] + sums[8] + sums[9]) / (4 * total);
  const diagBack = (sums[10] + sums[11] + sums[12] + sums[13]) / (4 * total);
  return { cardFwd, diagFwd, cardSide, diagBack, cardBack };
}

// ============================================================================
// Shared WGSL Core
// ============================================================================
const WGSL_VOL_COMMON = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.07957747155;

struct VolParams {
  v0: vec4f,    // camPos.xyz, time
  v1: vec4f,    // camFwd.xyz, tanHalfFov
  v2: vec4f,    // camRight.xyz, aspect
  v3: vec4f,    // camUp.xyz, nearZ
  v4: vec4f,    // sunDir.xyz, farZ
  v5: vec4f,    // sunColor.xyz, hgG
  v6: vec4f,    // skyColor.xyz, fireIntensity
  v7: vec4f,    // boundsMin.xyz, cloudDensity
  v8: vec4f,    // boundsMax.xyz, smokeAlbedo
  v9: vec4f,    // boundsInvSize.xyz, cellScale
  v10: vec4f,   // sunFaceP0..P3
  v11: vec4f,   // sunFaceP4, sunFaceP5, multiBounceOn, splitX
  v12: vec4f,   // hg14: cardFwd, diagFwd, cardSide, diagBack
  v13: vec4f,   // hg14CardBack, hasInvVP, viewMode (0=comp, 1=volOnly, 2=split), mipCellSzX
  u0: vec4u,    // width, height, presetId, faceGroup
  u1: vec4u,    // mipSrcW, mipSrcH, mipSrcD, flags (bit0=isFinalMs)
  invVP: mat4x4f,
  sunVP: mat4x4f, // world -> the scene's sun shadow map
  link: vec4f,    // x: 1 = scene shadow map bound, y: its depth bias, z: 1 = light from surfaces bound, w: 1 = smoke bent by SmokeFlow
};

fn ign(px: u32, py: u32) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * f32(px) + 0.00583715 * f32(py)));
}

fn phaseHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) * INV_4PI / (denom * sqrt(denom));
}

fn blackbodyRGB(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.0);
  let c0 = vec3f(0.65, 0.055, 0.005);
  let c1 = vec3f(1.30, 0.28,  0.022);
  let c2 = vec3f(1.70, 0.80,  0.14);
  let c3 = vec3f(2.15, 1.72,  1.05);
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

fn skyEnvCol(rd: vec3f, sunDir: vec3f, skyCol: vec3f, sunCol: vec3f) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let day = min(dot(skyCol, vec3f(0.6, 1.2, 0.2)), 1.0); // haze and ground fade with a dark sky
  let horizon = mix(skyCol * 1.35, vec3f(0.95, 0.90, 0.82) * day, 0.42);
  var col = mix(horizon, skyCol * 0.95, pow(up, 0.60));
  let cosS = max(0.0, dot(rd, sunDir));
  col += sunCol * (pow(cosS, 8.0) * 0.10 + pow(cosS, 42.0) * 0.16);
  if (rd.y < 0.0) {
    // Warm sunlit limestone courtyard ground bounce under clouds!
    col = mix(horizon * 0.65, vec3f(0.42, 0.36, 0.28) * day, clamp(-rd.y * 3.0, 0.0, 1.0));
  }
  return col;
}

fn worldToVolUVW(p: vec3f, vp: VolParams) -> vec3f {
  return (p - vp.v7.xyz) * vp.v9.xyz;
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
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

fn brickNonEmpty(bx: u32, by: u32, bz: u32, brickBuf: ptr<storage, array<vec2u>, read>) -> bool {
  let bIdx = bx + by * 16u + bz * 128u;
  let mask = (*brickBuf)[bIdx];
  return (mask.x | mask.y) != 0u;
}

// Grid walk for one ray. The walk keeps whole-number cell coordinates and always steps the axis whose
// face comes first, so a ray running along a grid plane cannot stall, go backwards or skip a cell.
struct GridStep { tExit: f32, cell: vec3i };

fn stepOutOf(lo: vec3i, size: i32, ro: vec3f, rd: vec3f, invRd: vec3f, bMin: vec3f, cellSz: vec3f) -> GridStep {
  let up = rd >= vec3f(0.0);
  let hi = lo + vec3i(size);
  let face = bMin + vec3f(select(lo, hi, up)) * cellSz;
  let te = (face - ro) * invRd;
  let t = min(te.x, min(te.y, te.z));
  // Where the ray leaves the block, kept inside it on the two axes it does not cross
  var c = clamp(vec3i(floor((ro + rd * t - bMin) / cellSz)), lo, hi - vec3i(1));
  if (te.x <= te.y && te.x <= te.z) { c.x = select(lo.x - 1, hi.x, up.x); }
  else if (te.y <= te.z) { c.y = select(lo.y - 1, hi.y, up.y); }
  else { c.z = select(lo.z - 1, hi.z, up.z); }
  return GridStep(t, c);
}

fn outsideGrid(c: vec3i) -> bool {
  return any(c < vec3i(0)) || any(c >= vec3i(64, 32, 64));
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
`;

// The scene's own sun shadow map, so walls and boxes cut shafts through the smoke.
const wgslSceneSun = (tex, samp) => /* wgsl */`
@group(0) @binding(${tex}) var sceneShadowTex: texture_depth_2d;
@group(0) @binding(${samp}) var sceneShadowSamp: sampler_comparison;
fn sceneSunVis(p: vec3f) -> f32 {
  if (params.link.x < 0.5) { return 1.0; }
  let h = params.sunVP * vec4f(p, 1.0);
  let q = h.xyz / h.w;
  let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || q.z <= 0.0 || q.z >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(sceneShadowTex, sceneShadowSamp, uv, q.z - params.link.y);
}
`;

// Pass 0: Clear 16 KB brickMask + 256 B coarseMask + 16 KB dilatedMask
const SHADER_CLEAR_MASKS = /* wgsl */`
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

// Pass 1: csVolGenerate — 4 Built-In Artist Presets + 16.25 KB 2-Level 64-Bit Occupancy Bitmask
const SHADER_VOL_GENERATE = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
@group(0) @binding(1) var volFieldOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> brickMaskAtomic: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> coarseMaskAtomic: array<atomic<u32>>;
@group(0) @binding(4) var bendTex: texture_3d<f32>; // from SmokeFlow: how shapes have pushed the smoke about
@group(0) @binding(5) var bendSamp: sampler;
fn bendAt(u: vec3f) -> vec3f { return textureSampleLevel(bendTex, bendSamp, u, 0.0).xyz; }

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

fn billow3(p: vec3f) -> f32 {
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
  let fireInt = params.v6.w;
  let densScale = params.v7.w;
  let smokeAlbBase = params.v8.w;
  let cellScale = params.v9.w;
  let preset = params.u0.z;

  // Normalized volume coordinates u in [0, 1]^3 -> canonical 64x32x64 artistic design space
  let u = (vec3f(gid) + vec3f(0.5)) / vec3f(128.0, 64.0, 128.0);
  var p = vec3f((u.x - 0.5) * 64.0, u.y * 32.0, (u.z - 0.5) * 64.0);
  var left = 1.0;
  if (params.link.w > 0.5) {
    let bend = textureSampleLevel(bendTex, bendSamp, u, 0.0);
    p += bend.xyz * params.v9.xyz * vec3f(64.0, 32.0, 64.0);
    left = 1.0 - smoothstep(0.05, 0.85, bend.w);
    // Smoke spread over more room gets thinner: scale by the volume it came from, or bending would make more of it.
    let cell = vec3f(1.0 / 64.0, 1.0 / 32.0, 1.0 / 64.0);
    let per = 0.5 * params.v9.xyz / cell;
    let ex = vec3f(cell.x, 0.0, 0.0);
    let ey = vec3f(0.0, cell.y, 0.0);
    let ez = vec3f(0.0, 0.0, cell.z);
    let jx = vec3f(1.0, 0.0, 0.0) + per.x * (bendAt(u + ex) - bendAt(u - ex));
    let jy = vec3f(0.0, 1.0, 0.0) + per.y * (bendAt(u + ey) - bendAt(u - ey));
    let jz = vec3f(0.0, 0.0, 1.0) + per.z * (bendAt(u + ez) - bendAt(u - ez));
    left *= clamp(dot(jx, cross(jy, jz)), 0.0, 2.0);
  }
  let edgeU = min(u, vec3f(1.0) - u);
  let boxFade = smoothstep(0.015, 0.065, min(edgeU.x, min(edgeU.y, edgeU.z)));

  // Normalize extinction to world scale so optical depth is invariant to boundsMin..boundsMax size
  let invScale = 1.0 / max(cellScale, 0.05);

  var sigmaCloud = 0.0;
  var sigmaSmoke = 0.0;
  var sootDark = 0.0;
  var fireTemp = 0.0;
  var fireEmit = 0.0;

  if (preset == 0u) {
    // Preset 0: Torch Smoke & Fire Plume (rises from courtyard brazier at center!)
    let h = clamp((p.y - 2.0) / 25.5, 0.0, 1.2);
    let spineX = 2.6 * h * h + sin(p.y * 0.28 - simTime * 1.45) * 1.25 * h;
    let spineZ = 1.2 * h * h + cos(p.y * 0.24 - simTime * 1.20) * 1.05 * h;
    let rel = vec2f(p.x - spineX, p.z - spineZ);
    let r = length(rel);
    let rad = 2.6 + h * 6.8 + smoothstep(0.50, 1.0, h) * 4.8;
    if (p.y > 1.8 && p.y < 29.8 && r < rad + 4.5) {
      let ang = p.y * 0.18 - simTime * 0.72;
      let cs = cos(ang); let sn = sin(ang);
      let rotXZ = vec2f(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);
      let adv = vec3f(rotXZ.x, p.y - simTime * 3.1, rotXZ.y);
      let nA = fbm3(adv * 0.24 + vec3f(2.7, 0.0, 6.1));
      let nB = billow3(adv * 0.44 + vec3f(8.4, -simTime * 0.9, 1.9));
      let nC = billow3(adv * 0.85 + vec3f(14.1, 3.3, 5.2));
      let vertEnv = smoothstep(2.0, 3.6, p.y) * smoothstep(29.2, 22.5, p.y);
      let disp = (nA - 0.5) * 0.52 + (nB - 0.5) * 0.30 + (nC - 0.5) * 0.14;
      let dPlume = (1.0 - smoothstep(0.24, 1.04, (r / rad) - disp)) * vertEnv;
      sigmaSmoke = clamp(dPlume * 2.25, 0.0, 2.5) * boxFade;

      if (fireInt > 0.01 && p.y < 14.5) {
        let pulse = 0.85 + 0.22 * sin(simTime * 3.2 + p.y * 0.45);
        let coreC = vec3f(spineX * 0.45, 4.4 + 0.40 * sin(simTime * 2.1), spineZ * 0.45);
        let dCore = length((p - coreC) / vec3f(2.9, 3.5, 2.9));
        let fN = fbm3(vec3f(p.x, p.y - simTime * 5.2, p.z) * 0.36 + vec3f(11.3, 4.1, 8.9));
        let fB = billow3(vec3f(p.x, p.y - simTime * 6.4, p.z) * 0.54);
        let coreF = 1.0 - smoothstep(0.14, 1.04, dCore - (fN - 0.46) * 0.58);
        let tongues = smoothstep(12.5, 2.6, p.y) * (1.0 - smoothstep(0.14, 0.82, r / (rad * 0.62))) * smoothstep(0.45, 0.84, fB);
        let rawFire = clamp(max(coreF * 1.15, tongues * 0.95), 0.0, 1.0) * smoothstep(1.9, 3.0, p.y);
        if (rawFire > 0.02) {
          fireTemp = clamp(rawFire * 0.90 + fB * 0.22 - (p.y - 2.0) * 0.030, 0.06, 1.0);
          fireEmit = pow(rawFire, 1.32) * 15.5 * fireInt * pulse * boxFade;
          sigmaSmoke = mix(sigmaSmoke, min(sigmaSmoke, 0.65), rawFire * 0.72);
        }
      }
    }
  } else if (preset == 1u) {
    // Preset 1: Sunlit Cumulus Overhead (crisp sculpted cauliflower cumulus towers above the courtyard!)
    if (p.y > 15.0 && p.y < 31.4) {
      let drift = vec3f(simTime * 0.85, 0.0, simTime * 0.32);
      let q = p - drift;
      // Asymmetric cluster of flat-bottomed cumulus towers with tall convective turrets
      let c1 = length((p - vec3f(-16.0, 22.2,  6.5)) / vec3f(12.0, 5.8, 10.0));
      let c1t = length((p - vec3f(-13.5, 26.8,  5.5)) / vec3f( 6.8, 5.2,  6.5));
      let c2 = length((p - vec3f( 14.5, 22.5,  3.5)) / vec3f(12.5, 6.2, 10.5));
      let c2t = length((p - vec3f( 11.5, 27.4,  4.5)) / vec3f( 7.2, 5.4,  6.8));
      let c3 = length((p - vec3f( -1.0, 23.8, 11.0)) / vec3f(11.5, 5.8,  8.5));
      let c4 = length((p - vec3f( -3.5, 21.5, -8.5)) / vec3f( 9.5, 4.4,  7.5));
      let c5 = length((p - vec3f(  2.0, 27.6,  9.5)) / vec3f( 6.5, 4.8,  6.0));
      let minEll = min(min(min(c1, c1t), min(c2, c2t)), min(min(c3, c4), c5));
      // Flat cumulus condensation base + billowy upper taper
      let baseCut = smoothstep(16.0, 17.6, p.y) * smoothstep(31.2, 27.2, p.y);
      let baseShape = (1.0 - smoothstep(0.18, 1.04, minEll)) * baseCut;
      if (baseShape > 0.01) {
        let warp = vec3f(
          fbm3(q * 0.14 + vec3f(2.1, 0.5, 7.3)) - 0.5,
          fbm3(q * 0.14 + vec3f(9.4, 3.1, 1.2)) - 0.5,
          fbm3(q * 0.14 + vec3f(5.7, 8.2, 4.6)) - 0.5
        ) * 3.8;
        let qw = q + warp;
        let nM = fbm3(qw * 0.18 + vec3f(1.3, 0.4, 2.7));
        let nB = pow(billow3(qw * 0.34 - vec3f(0.0, simTime * 0.12, 0.0)), 1.25);
        let nF = billow3(qw * 0.72 + vec3f(4.2, 1.9, 6.1));
        let erode = nM * 0.30 + nB * 0.44 + nF * 0.26;
        let dRaw = baseShape - (1.0 - erode) * 0.80;
        sigmaCloud = clamp(dRaw * 4.4, 0.0, 2.35) * boxFade;
      }
    }
  } else if (preset == 2u) {
    // Preset 2: Volcanic Fire & Ash (dense dark soot + bright steam billows + roaring magma throat!)
    let h = clamp((p.y - 1.5) / 23.0, 0.0, 1.2);
    let spineX = 2.0 * h * h + sin(p.y * 0.22 - simTime * 1.2) * 1.1 * h;
    let spineZ = 1.6 * h * h + cos(p.y * 0.20 - simTime * 1.0) * 0.9 * h;
    let rel = vec2f(p.x - spineX, p.z - spineZ);
    let r = length(rel);
    let rad = 5.0 + h * 6.5 + smoothstep(0.55, 0.95, h) * 8.5;
    if (p.y > 1.2 && p.y < 30.2 && r < rad + 5.5) {
      let ang = p.y * 0.13 - simTime * 0.6;
      let cs = cos(ang); let sn = sin(ang);
      let rotXZ = vec2f(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);
      let adv = vec3f(rotXZ.x, p.y - simTime * 2.4, rotXZ.y);
      let nA = fbm3(adv * 0.20 + vec3f(3.1, 0.0, 7.4));
      let nB = billow3(adv * 0.38 + vec3f(9.2, -simTime * 0.7, 2.8));
      let vertEnv = smoothstep(1.4, 3.0, p.y) * smoothstep(29.8, 24.5, p.y);
      let disp = (nA - 0.5) * 0.52 + (nB - 0.5) * 0.28;
      let dPlume = (1.0 - smoothstep(0.30, 1.06, (r / rad) - disp)) * vertEnv;
      sigmaSmoke = clamp(dPlume * 3.1, 0.0, 3.0) * boxFade;

      if (sigmaSmoke > 0.01) {
        let sootF = fbm3(adv * 0.24 + vec3f(17.4, 3.2, 9.8));
        sootDark = smoothstep(0.35, 0.68, sootF);
        let steamMask = smoothstep(10.0, 18.5, p.y) * smoothstep(0.35, 0.76, 1.0 - sootF);
        let steamXfer = sigmaSmoke * steamMask * 0.52;
        sigmaCloud = min(2.3, sigmaCloud + steamXfer);
        sigmaSmoke = max(0.0, sigmaSmoke - steamXfer);
      }

      if (fireInt > 0.01 && p.y < 18.0) {
        let pulse = 0.84 + 0.24 * sin(simTime * 2.5 + p.y * 0.35);
        let coreC = vec3f(spineX * 0.5, 5.4 + 0.55 * sin(simTime * 1.5), spineZ * 0.5);
        let dCore = length((p - coreC) / vec3f(5.2, 5.0, 5.2));
        let fN = fbm3(vec3f(p.x, p.y - simTime * 3.8, p.z) * 0.30 + vec3f(11.3, 4.1, 8.9));
        let fB = billow3(vec3f(p.x, p.y - simTime * 4.5, p.z) * 0.46);
        let coreF = 1.0 - smoothstep(0.16, 1.08, dCore - (fN - 0.48) * 0.52);
        let ember = smoothstep(16.5, 5.5, p.y) * smoothstep(1.0, 0.32, r / rad) * smoothstep(0.62, 0.86, fN * 0.6 + fB * 0.4) * 0.75;
        let rawFire = clamp(max(coreF * 1.25, ember), 0.0, 1.0) * smoothstep(1.4, 2.8, p.y);
        if (rawFire > 0.02) {
          fireTemp = clamp(rawFire * 0.90 + fB * 0.22 - p.y * 0.020, 0.06, 1.0);
          fireEmit = pow(rawFire, 1.32) * 18.0 * fireInt * pulse * boxFade;
          sigmaSmoke = mix(sigmaSmoke, min(sigmaSmoke, 0.82), rawFire * 0.72);
        }
      }
    }
  } else {
    // Preset 3: Courtyard Mist (delicate wispy sunlit ground mist drifting through the arches!)
    if (p.y > 0.4 && p.y < 12.5) {
      let drift = vec3f(simTime * 0.95, -simTime * 0.10, simTime * 0.45);
      let q = p - drift;
      let n1 = fbm3(q * 0.14 + vec3f(4.2, 1.1, 7.8));
      let n2 = billow3(q * 0.30 + vec3f(11.5, 2.3, 3.1));
      let heightFade = smoothstep(0.5, 2.2, p.y) * smoothstep(11.8, 3.2, p.y);
      let radialFade = smoothstep(30.5, 14.0, length(p.xz));
      let wisps = smoothstep(0.42, 0.84, n1 * 0.58 + n2 * 0.42);
      sigmaCloud = clamp(wisps * heightFade * radialFade * 0.24, 0.0, 0.26) * boxFade;
    }
  }

  // Convert normalized canonical densities into world-space extinction coefficients
  let sigmaCloudW = sigmaCloud * densScale * invScale * 0.72 * left;
  let sigmaSmokeW = sigmaSmoke * densScale * invScale * 0.72 * left;
  // Fade the thinnest smoke to exactly zero, so that a cell the mask leaves out is really empty
  let sigmaRaw = clamp(sigmaCloudW + sigmaSmokeW, 0.0, 10.0 * invScale);
  let sigmaT = sigmaRaw * smoothstep(0.0005, 0.005, sigmaRaw * cellScale);
  let fireRaw = fireEmit * invScale * 0.72 * left;
  let fireEmitW = fireRaw * smoothstep(0.0005, 0.005, fireRaw * cellScale);

  var albedo = 0.96;
  if (sigmaT > 1e-4) {
    let baseSootAlb = mix(smokeAlbBase, max(0.20, smokeAlbBase * 0.48), sootDark);
    let smokeAlb = mix(baseSootAlb, 0.68, clamp(fireTemp * 0.65, 0.0, 1.0));
    albedo = (sigmaCloudW * 0.96 + sigmaSmokeW * smokeAlb) / max(sigmaCloudW + sigmaSmokeW, 1e-6);
  }

  textureStore(volFieldOut, vec3i(gid), vec4f(sigmaT, albedo, fireTemp, fireEmitW));

  let occupied = (sigmaT > 0.0) || (fireEmitW > 0.0);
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
      let b = wgid >> vec3u(1u);
      let bIdx = b.x + b.y * 16u + b.z * 128u;
      if (lo != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u], lo); }
      if (hi != 0u) { atomicOr(&brickMaskAtomic[bIdx * 2u + 1u], hi); }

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

// Pass 1b: csDilateMask — 1-cell 26-neighbor dilated 16 KB mask
const SHADER_DILATE_MASK = WGSL_VOL_COMMON + /* wgsl */`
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

// Pass 2a: csVolSunTrans — Bitmask-Accelerated Sun Transmittance (stores tSun in .r and sqrt(tSun) in .g)
const SHADER_VOL_SUN_TRANS = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(5) var sunTransOut: texture_storage_3d<rgba16float, write>;
${wgslSceneSun(6, 7)}
fn marchSunTauBitmask(pStart: vec3f, sunDir: vec3f) -> f32 {
  let bMin = params.v7.xyz;
  let bMax = params.v8.xyz;
  let mipCellSz = (bMax - bMin) / vec3f(64.0, 32.0, 64.0);
  let hit = intersectBox(pStart, sunDir, bMin, bMax);
  let tEnd = hit.y;
  if (tEnd <= 0.01) { return 0.0; }

  let cellScale = params.v9.w;
  var t = 0.0;
  var tau = 0.0;
  let invRd = safeInvDir(sunDir);
  var cell = clamp(vec3i(floor((pStart - bMin) / mipCellSz)), vec3i(0), vec3i(63, 31, 63));

  for (var iter = 0; iter < 170; iter++) {
    if (t >= tEnd || tau > 10.0 || outsideGrid(cell)) { break; }
    let b = vec3u(cell) >> vec3u(2u);
    if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
      let g = stepOutOf(vec3i(b) * 4, 4, pStart, sunDir, invRd, bMin, mipCellSz);
      t = max(t, g.tExit);
      cell = g.cell;
      continue;
    }
    let g = stepOutOf(cell, 1, pStart, sunDir, invRd, bMin, mipCellSz);
    if (brickBitTest(cell, &brickMask)) {
      let segLen = max(0.0, min(tEnd, g.tExit) - t);
      let nSub = select(1, 2, (segLen > cellScale * 0.45));
      let dt = segLen / f32(nSub);
      for (var s = 0; s < nSub; s++) {
        let uvw = worldToVolUVW(pStart + sunDir * (t + (f32(s) + 0.5) * dt), params);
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
  let mipCellSz = (params.v8.xyz - params.v7.xyz) / vec3f(64.0, 32.0, 64.0);
  let p = params.v7.xyz + (vec3f(gid) + vec3f(0.5)) * mipCellSz;
  let tauSun = marchSunTauBitmask(p, params.v4.xyz);
  let tSun = exp(-tauSun);
  // r: sun reaching this cell through smoke and past walls (feeds scattering), g: sqrt of the smoke part alone
  var vis = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 0.5 - vec3f(0.25);
    vis += sceneSunVis(p + o * mipCellSz);
  }
  textureStore(sunTransOut, vec3i(gid), vec4f(tSun * vis * 0.125, sqrt(tSun), 0.0, 1.0));
}
`;

// Pass 2b: csVolDirectMip0 — 6-Face Direct Radiance at Mip 0 (64x32x64)
const SHADER_VOL_DIRECT_MIP0 = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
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

  let uvw = (vec3f(gid) + vec3f(0.5)) / vec3f(64.0, 32.0, 64.0);
  let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).r;

  let cellScale = params.v9.w;
  let sigmaT = vf.r;
  let sigmaS = sigmaT * vf.g;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));

  let alpha0 = 1.0 - exp(-sigmaT * cellScale);
  let integ = stepIntegFactor(sigmaT, cellScale);
  let directBase = sigmaS * params.v5.xyz * tSun;

  var p0: f32; var p1: f32; var p2: f32;
  if (params.u0.w == 0u) {
    p0 = params.v10.x; p1 = params.v10.y; p2 = params.v10.z;
  } else {
    p0 = params.v10.w; p1 = params.v11.x; p2 = params.v11.y;
  }

  textureStore(faceOut0, coord, vec4f((emitCol + directBase * p0) * integ, alpha0));
  textureStore(faceOut1, coord, vec4f((emitCol + directBase * p1) * integ, alpha0));
  textureStore(faceOut2, coord, vec4f((emitCol + directBase * p2) * integ, alpha0));
}
`;

// Pass 3: csVolMipBuild — Transmittance-Preserving Directional Downsampling
const SHADER_VOL_MIP_BUILD = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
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
  let dstW = params.u1.x >> 1u;
  let dstH = params.u1.y >> 1u;
  let dstD = params.u1.z >> 1u;
  if (gid.x >= dstW || gid.y >= dstH || gid.z >= dstD) { return; }

  let base = vec3i(gid * 2u);
  let fg = params.u0.w;
  let f0 = select(3u, 0u, (fg == 0u));
  let f1 = select(4u, 1u, (fg == 0u));
  let f2 = select(5u, 2u, (fg == 0u));

  let dstCoord = vec3i(gid);
  textureStore(dstTex0, dstCoord, downsampleAxis(srcTex0, base, f0));
  textureStore(dstTex1, dstCoord, downsampleAxis(srcTex1, base, f1));
  textureStore(dstTex2, dstCoord, downsampleAxis(srcTex2, base, f2));
}
`;

// Pass 4: csVolMultiBounce — 14-Cone Voronoi Directional HG Multi-Bounce on 4-Level Pyramid
const SHADER_VOL_MULTIBOUNCE = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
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
@group(0) @binding(14) var airTex: texture_3d<f32>; // from BitSurfelGI: light from surfaces and sky, 6 directions

var<private> airFace: array<vec4f, 6>;

// What a cone sees behind the smoke: with a scene connected, its lit surfaces and its sky; alone, this module's sky.
fn envLight(dir: vec3f) -> vec3f {
  if (params.link.z < 0.5) { return skyEnvCol(dir, params.v4.xyz, params.v6.xyz, params.v5.xyz); }
  let w = dir * dir;
  let a = airFace[select(1u, 0u, dir.x >= 0.0)] * w.x + airFace[select(3u, 2u, dir.y >= 0.0)] * w.y + airFace[select(5u, 4u, dir.z >= 0.0)] * w.z;
  return a.rgb;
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

fn traceDiagCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f) -> vec3f {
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
    let cPos = cellOrigin + coneDir * tCenters[s];
    if (cPos.x <= 0.0 || cPos.x >= 64.0 || cPos.y <= 0.0 || cPos.y >= 32.0 || cPos.z <= 0.0 || cPos.z >= 64.0) {
      break;
    }
    let uvw = cPos / vec3f(64.0, 32.0, 64.0);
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
    let envCol = envLight(coneDir);
    accRad += trans * envCol;
  }
  return accRad;
}

fn traceAxisCone(cellOrigin: vec3f, uvwOrigin: vec3f, coneDir: vec3f, propFaceIdx: u32) -> vec3f {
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
    if (cPos.x <= 0.0 || cPos.x >= 64.0 || cPos.y <= 0.0 || cPos.y >= 32.0 || cPos.z <= 0.0 || cPos.z >= 64.0) {
      break;
    }
    let uvw = cPos / vec3f(64.0, 32.0, 64.0);
    let mip = mips[s];
    let cellSize = exp2(mip);
    let smp = sampleFaceMip(propFaceIdx, uvw, mip);
    let aMip = clamp(smp.a, 0.0, 0.9995);
    if (aMip > 1e-4) {
      let kappa = dts[s] / cellSize;
      let tStep = pow(max(1e-5, 1.0 - aMip), kappa);
      let aStep = 1.0 - tStep;
      accRad += trans * smp.rgb * (aStep / aMip);
      trans *= tStep;
    }
  }
  if (trans > 0.01) {
    let envCol = envLight(coneDir);
    accRad += trans * envCol;
  }
  return accRad;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 64u || gid.y >= 32u || gid.z >= 64u) { return; }
  let coord = vec3i(gid);
  let isFinalMs = (params.u1.w & 1u) != 0u;

  if (!brickBitTest(coord, &activeMask)) {
    textureStore(outFace0, coord, vec4f(0.0));
    textureStore(outFace1, coord, vec4f(0.0));
    textureStore(outFace2, coord, vec4f(0.0));
    return;
  }

  let cellOrigin = vec3f(gid) + vec3f(0.5);
  let uvwOrigin = cellOrigin / vec3f(64.0, 32.0, 64.0);

  if (params.link.z > 0.5) {
    let hz = 0.5 / 32.0;
    let zc = clamp(uvwOrigin.z, hz, 1.0 - hz);
    for (var f = 0u; f < 6u; f++) {
      airFace[f] = textureSampleLevel(airTex, linSamp, vec3f(uvwOrigin.xy, (f32(f) + zc) / 6.0), 0.0);
    }
  }

  let inFromPX = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 1.0,  0.0,  0.0), 1u);
  let inFromNX = traceAxisCone(cellOrigin, uvwOrigin, vec3f(-1.0,  0.0,  0.0), 0u);
  let inFromPY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  1.0,  0.0), 3u);
  let inFromNY = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0, -1.0,  0.0), 2u);
  let inFromPZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0,  1.0), 5u);
  let inFromNZ = traceAxisCone(cellOrigin, uvwOrigin, vec3f( 0.0,  0.0, -1.0), 4u);

  let sumX = inFromPX + inFromNX;
  let sumY = inFromPY + inFromNY;
  let sumZ = inFromPZ + inFromNZ;

  let d = 0.57735027;
  let dPPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d,  d));
  let dPPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d,  d, -d));
  let dPNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d,  d));
  let dPNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f( d, -d, -d));
  let dNPP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d,  d));
  let dNPN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d,  d, -d));
  let dNNP = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d,  d));
  let dNNN = traceDiagCone(cellOrigin, uvwOrigin, vec3f(-d, -d, -d));

  let diagToPX = dNPP + dNPN + dNNP + dNNN;
  let diagToNX = dPPP + dPPN + dPNP + dPNN;
  let diagToPY = dPNP + dPNN + dNNP + dNNN;
  let diagToNY = dPPP + dPPN + dNPP + dNPN;
  let diagToPZ = dPPN + dPNN + dNPN + dNNN;
  let diagToNZ = dPPP + dPNP + dNPP + dNNP;

  let wCF = params.v12.x;
  let wDF = params.v12.y;
  let wCS = params.v12.z;
  let wDB = params.v12.w;
  let wCB = params.v13.x;

  var ms0: vec3f; var ms1: vec3f; var ms2: vec3f;
  if (params.u0.w == 0u) {
    ms0 = inFromNX * wCF + inFromPX * wCB + (sumY + sumZ) * wCS + diagToPX * wDF + diagToNX * wDB;
    ms1 = inFromPX * wCF + inFromNX * wCB + (sumY + sumZ) * wCS + diagToNX * wDF + diagToPX * wDB;
    ms2 = inFromNY * wCF + inFromPY * wCB + (sumX + sumZ) * wCS + diagToPY * wDF + diagToNY * wDB;
  } else {
    ms0 = inFromPY * wCF + inFromNY * wCB + (sumX + sumZ) * wCS + diagToNY * wDF + diagToPY * wDB;
    ms1 = inFromNZ * wCF + inFromPZ * wCB + (sumX + sumY) * wCS + diagToPZ * wDF + diagToNZ * wDB;
    ms2 = inFromPZ * wCF + inFromNZ * wCB + (sumX + sumY) * wCS + diagToNZ * wDF + diagToPZ * wDB;
  }

  if (isFinalMs) {
    textureStore(outFace0, coord, vec4f(ms0, 1.0));
    textureStore(outFace1, coord, vec4f(ms1, 1.0));
    textureStore(outFace2, coord, vec4f(ms2, 1.0));
    return;
  }

  let vf = textureSampleLevel(volFieldTex, linSamp, uvwOrigin, 0.0);
  let tSun = textureSampleLevel(sunTransTex, linSamp, uvwOrigin, 0.0).r;

  let cellScale = params.v9.w;
  let sigmaT = vf.r;
  let sigmaS = sigmaT * vf.g;
  let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * vf.a, (vf.a > 1e-4));
  let alpha0 = 1.0 - exp(-sigmaT * cellScale);
  let integ = stepIntegFactor(sigmaT, cellScale);
  let directBase = sigmaS * params.v5.xyz * tSun;

  var p0: f32; var p1: f32; var p2: f32;
  if (params.u0.w == 0u) {
    p0 = params.v10.x; p1 = params.v10.y; p2 = params.v10.z;
  } else {
    p0 = params.v10.w; p1 = params.v11.x; p2 = params.v11.y;
  }

  textureStore(outFace0, coord, vec4f((emitCol + directBase * p0 + sigmaS * ms0) * integ, alpha0));
  textureStore(outFace1, coord, vec4f((emitCol + directBase * p1 + sigmaS * ms1) * integ, alpha0));
  textureStore(outFace2, coord, vec4f((emitCol + directBase * p2 + sigmaS * ms2) * integ, alpha0));
}
`;

// Pass 5: csVolPrimaryComposite — Depth-Aware Bitmask-Skipping Raymarch + Seamless Scene Composite
const SHADER_VOL_COMPOSITE = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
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
@group(0) @binding(11) var sceneColorTex: texture_2d<f32>;
@group(0) @binding(12) var sceneDepthTex: texture_depth_2d;
@group(0) @binding(13) var outputColorTex: texture_storage_2d<rgba16float, write>;
${wgslSceneSun(14, 15)}
fn sampleDirMs(uvw: vec3f, propDir: vec3f) -> vec3f {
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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = params.u0.x;
  let H = params.u0.y;
  if (gid.x >= W || gid.y >= H) { return; }

  let pix = vec2i(gid.xy);
  let sceneCol = textureLoad(sceneColorTex, pix, 0).rgb;
  let depthVal = textureLoad(sceneDepthTex, pix, 0);

  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(f32(W), f32(H));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

  let ro = params.v0.xyz;
  var rd: vec3f;
  var tScene = 1e6;

  if (params.v13.y > 0.5) {
    let farH = params.invVP * vec4f(ndc.x, ndc.y, 1.0, 1.0);
    let farP = farH.xyz / farH.w;
    rd = normalize(farP - ro);
    if (depthVal < 0.99998) {
      let worldH = params.invVP * vec4f(ndc.x, ndc.y, depthVal, 1.0);
      let worldP = worldH.xyz / worldH.w;
      tScene = length(worldP - ro);
    }
  } else {
    let tanHalfFov = params.v1.w;
    let aspect = params.v2.w;
    rd = normalize(params.v1.xyz + params.v2.xyz * (ndc.x * aspect * tanHalfFov) + params.v3.xyz * (ndc.y * tanHalfFov));
    if (depthVal < 0.99998) {
      let zNear = params.v3.w;
      let zFar = params.v4.w;
      let zView = (zNear * zFar) / max(zFar - depthVal * (zFar - zNear), 1e-6);
      tScene = zView / max(dot(rd, params.v1.xyz), 1e-4);
    }
  }

  let bMin = params.v7.xyz;
  let bMax = params.v8.xyz;
  let mipCellSz = (bMax - bMin) / vec3f(64.0, 32.0, 64.0);
  let cellScale = params.v9.w;
  let boxHit = intersectBox(ro, rd, bMin, bMax);
  let tVolStart = max(0.01, boxHit.x);
  let tVolEnd = min(tScene, boxHit.y);

  var accRad = vec3f(0.0);
  var trans = 1.0;

  if (tVolEnd > tVolStart) {
    let sunDir = params.v4.xyz;
    let sunCol = params.v5.xyz;
    let hgG = params.v5.w;
    let mbOn = params.v11.z;
    let phaseSun = phaseHG(dot(sunDir, rd), hgG);
    let propDir = -rd;
    let invRd = safeInvDir(rd);
    let jitter = ign(gid.x, gid.y);
    var t = tVolStart;
    var cell = clamp(vec3i(floor((ro + rd * tVolStart - bMin) / mipCellSz)), vec3i(0), vec3i(63, 31, 63));

    for (var iter = 0; iter < 200; iter++) {
      if (t >= tVolEnd || trans < 0.004 || outsideGrid(cell)) { break; }
      let b = vec3u(cell) >> vec3u(2u);
      if (!brickNonEmpty(b.x, b.y, b.z, &brickMask)) {
        let g = stepOutOf(vec3i(b) * 4, 4, ro, rd, invRd, bMin, mipCellSz);
        t = max(t, g.tExit);
        cell = g.cell;
        continue;
      }

      let g = stepOutOf(cell, 1, ro, rd, invRd, bMin, mipCellSz);
      let occupied = brickBitTest(cell, &brickMask);
      cell = g.cell;
      if (!occupied) {
        t = max(t, g.tExit);
        continue;
      }
      let tCellEnd = min(tVolEnd, g.tExit);

      let dtStride = cellScale * 0.30;
      let nSub = clamp(i32(ceil((tCellEnd - t) / max(dtStride, 1e-4))), 1, 16);
      var tCur = t;
      for (var s = 0; s < nSub; s++) {
        if (tCur >= tCellEnd || trans < 0.004) { break; }
        let dt = min(dtStride, tCellEnd - tCur);
        let ts = tCur + (0.20 + 0.60 * jitter) * dt;
        let ps = ro + rd * ts;
        let uvw = worldToVolUVW(ps, params);
        let vf = textureSampleLevel(volFieldTex, linSamp, uvw, 0.0);
        let sigmaT = vf.r;
        let emitPow = vf.a;

        if (sigmaT > 1e-4 || emitPow > 1e-4) {
          let sigmaS = sigmaT * vf.g;
          // Mach-band-free sqrt(tSun) lookup
          let tSunSqrt = textureSampleLevel(sunTransTex, linSamp, uvw, 0.0).g;
          let tSun = tSunSqrt * tSunSqrt * sceneSunVis(ps);
          let emitCol = select(vec3f(0.0), blackbodyRGB(vf.b) * emitPow, (emitPow > 1e-4));

          var msRad = vec3f(0.0);
          if (mbOn > 0.5) {
            msRad = sampleDirMs(uvw, propDir);
          } else {
            msRad = skyEnvCol(vec3f(0.0, 0.65, 0.0), sunDir, params.v6.xyz, sunCol) * 0.16;
          }

          // Soft depth feather within 0.25 * cellScale of solid geometry
          let depthSoft = smoothstep(0.0, cellScale * 0.25, max(0.0, tScene - ts));
          let src = (emitCol + sigmaS * (sunCol * tSun * phaseSun + msRad)) * depthSoft;
          let integ = stepIntegFactor(sigmaT * depthSoft, dt);
          accRad += trans * src * integ;
          trans *= exp(-sigmaT * depthSoft * dt);
        }
        tCur += dt;
      }
      t = max(t, g.tExit);
    }
  }

  let viewMode = u32(params.v13.z + 0.5);
  var outCol = accRad + trans * sceneCol;
  if (viewMode == 1u) {
    // Volumetric-only inspection view
    outCol = accRad + trans * vec3f(0.03, 0.04, 0.06);
  }
  textureStore(outputColorTex, pix, vec4f(outCol, 1.0 - trans));
}
`;

// Where the fire is, and how large it is, measured from the volume itself every frame.
// BitSurfelGI then looks at the flames from every point of a coarse grid.
// Pass 6: emitted power, its centre and its spread for each layer of voxels in each 4x4x4 brick.
// Summed voxel by voxel: the hottest spots are also the brightest, and averaging a cell first loses a sixth.
const SHADER_FIRE_BRICKS = WGSL_VOL_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> params: VolParams;
@group(0) @binding(1) var volFieldTex: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> brickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> brickFire: array<array<vec4f, 2>, 16384>; // [brick * 8 + layer]
var<workgroup> wPow: array<array<vec4f, 2>, 64>;
var<workgroup> wPos: array<array<vec4f, 2>, 64>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let voxSz = (params.v8.xyz - params.v7.xyz) / vec3f(128.0, 64.0, 128.0);
  let on = brickBitTest(vec3i(gid), &brickMask);
  for (var h = 0u; h < 2u; h++) {
    var a = vec4f(0.0);
    var b = vec4f(0.0);
    if (on) {
      for (var q = 0u; q < 4u; q++) {
        let c = gid * 2u + vec3u(q & 1u, h, q >> 1u);
        let vf = textureLoad(volFieldTex, c, 0);
        if (vf.a <= 1e-4) { continue; }
        let e = blackbodyRGB(vf.b) * vf.a * (voxSz.x * voxSz.y * voxSz.z);
        let lum = dot(e, vec3f(0.299, 0.587, 0.114));
        let x = params.v7.xyz + (vec3f(c) + vec3f(0.5)) * voxSz;
        a += vec4f(e, dot(x, x) * lum);
        b += vec4f(x * lum, lum);
      }
    }
    wPow[li][h] = a;
    wPos[li][h] = b;
  }
  workgroupBarrier();
  if (li < 8u) {
    let y = li >> 1u;
    var a = vec4f(0.0);
    var b = vec4f(0.0);
    for (var z = 0u; z < 4u; z++) { for (var q = 0u; q < 4u; q++) { let i = z * 16u + y * 4u + q; a += wPow[i][li & 1u]; b += wPos[i][li & 1u]; } }
    let id = (wid.x + wid.y * 16u + wid.z * 128u) * 8u + li;
    brickFire[id][0] = a;
    brickFire[id][1] = b;
  }
}
`;

// Pass 7: the same summed over each of the 64 height layers.
const SHADER_FIRE_LAYERS = /* wgsl */`
@group(0) @binding(0) var<storage, read> brickFire: array<array<vec4f, 2>, 16384>;
@group(0) @binding(1) var<storage, read_write> layerFire: array<array<vec4f, 2>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) y: u32) {
  var a = vec4f(0.0);
  var b = vec4f(0.0);
  for (var z = 0u; z < 16u; z++) {
    for (var x = 0u; x < 16u; x++) {
      let id = (x + (y >> 3u) * 16u + z * 128u) * 8u + (y & 7u);
      a += brickFire[id][0];
      b += brickFire[id][1];
    }
  }
  layerFire[y][0] = a;
  layerFire[y][1] = b;
}
`;

// Pass 8: middle, half width and half height of the flames, leaving out the faintest 1% above and below.
const SHADER_FIRE_LIGHTS = /* wgsl */`
struct Medium { bounds_on: vec4f, invSize: vec4f, cfg: vec4f, fire: vec4f, fireSize: vec4f }; // fire: middle, w > 0 while it burns; fireSize: half width, half height
@group(0) @binding(0) var<storage, read> layerFire: array<array<vec4f, 2>, 64>;
@group(0) @binding(1) var<storage, read_write> medium: Medium;

@compute @workgroup_size(1)
fn main() {
  var a = vec4f(0.0);
  var b = vec4f(0.0);
  var yy = 0.0;
  for (var i = 0u; i < 64u; i++) {
    let l = layerFire[i][1];
    a += layerFire[i][0];
    b += l;
    if (l.w > 0.0) { yy += l.y * l.y / l.w; }
  }
  if (b.w <= 1e-5) {
    medium.fire = vec4f(0.0);
    return;
  }
  let m = b.xyz / b.w;
  let wide = max((a.w - yy) / b.w - m.x * m.x - m.z * m.z, 0.0) * 0.5; // variance along one sideways axis
  let step = 1.0 / (medium.invSize.y * 64.0);
  var lo = 0.0;
  var hi = 0.0;
  var sum = 0.0;
  for (var i = 0u; i < 64u; i++) {
    let next = sum + layerFire[i][1].w / b.w;
    if (sum < 0.01 && next >= 0.01) { lo = f32(i) + (0.01 - sum) / max(next - sum, 1e-6); }
    if (sum < 0.99 && next >= 0.99) { hi = f32(i) + (0.99 - sum) / max(next - sum, 1e-6); }
    sum = next;
  }
  medium.fire = vec4f(m.x, medium.bounds_on.y + 0.5 * (lo + hi) * step, m.z, b.w);
  medium.fireSize = vec4f(3.5 * sqrt(wide) + 0.13, 0.6 * (hi - lo) * step + 0.12, 0.0, 0.0); // generous: the faint outer flames are the ones seen
}
`;

// ============================================================================
// Public Class: BitMipVolumetrics
// ============================================================================
export class BitMipVolumetrics {
  static async create(device, options = {}) {
    const inst = new BitMipVolumetrics(device, options);
    await inst._initPipelines();
    return inst;
  }

  constructor(device, options = {}) {
    this.device = device;
    this.boundsMin = (options.boundsMin || [-12, 0, -12]).slice(0, 3);
    this.boundsMax = (options.boundsMax || [12, 12, 12]).slice(0, 3);
    if (options.volDim && (options.volDim[0] !== 128 || options.volDim[1] !== 64 || options.volDim[2] !== 128)) {
      console.warn(`[BitMipVolumetrics] Fixed 128x64x128 volume / 16.25 KB bitmask grid is used; requested volDim=[${options.volDim}] will be mapped onto boundsMin..boundsMax.`);
    }
    this.volDim = [128, 64, 128];
    this.mipDim = [64, 32, 64];
    this.hgG = Math.max(-0.85, Math.min(0.88, options.hgG ?? 0.65));
    // Rounds of scattering per frame. Each frame carries on from the light of the last one, so light goes on
    // bouncing however few rounds there are. That needs an odd number: the light then ends where it began.
    this.bounces = Math.max(1, Math.min(13, (options.bounces ?? 3) | 0)) | 1;
    this._warm = false;
    this._presetName = 'torch_smoke_plume';
    this._presetId = PRESET_MAP[this._presetName];
    this._voronoi14 = computeVoronoi14Weights(this.hgG);

    this._buffers = [];
    this._textures = [];
    this._compositeBGCache = null;
    this._vram = {
      bitmaskBytes: 2048 * 8 + 32 * 8, // 16,640 B = 16.25 KB exact
      dilatedMaskBytes: 2048 * 8,      // 16 KB
      volFieldBytes: 0,
      pyramidBytes: 0,
      uniformBytes: 0,
    };

    this._allocResources();
  }

  _allocResources() {
    const d = this.device;

    // 256-byte aligned parameter ring buffer for per-pass Uniform updates in a single command encoder
    // Passes needing distinct u0.w / u1 values:
    //  0: generate + sunTrans
    //  1..2: directMip0 (fg 0, 1)
    //  3..8: mipBuild (3 levels x 2 fg)
    //  9..10: multiBounce intermediate (fg 0, 1)
    //  11..12: multiBounce finalMs (fg 0, 1)
    //  13: composite
    this._paramStride = 512; // 400 B struct padded to 512 B (>= minUniformBufferOffsetAlignment 256)
    this._numSlots = 14;
    const uBytes = this._paramStride * this._numSlots;
    this._paramBuf = d.createBuffer({
      label: 'BitMipVolumetrics.params',
      size: uBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._buffers.push(this._paramBuf);
    this._vram.uniformBytes = uBytes;

    // 16.25 KB 2-level 64-bit occupancy bitmask + 16 KB dilated mask
    const mkStorage = (label, size) => {
      const b = d.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this._buffers.push(b);
      return b;
    };
    this._brickMaskBuf = mkStorage('BitMipVolumetrics.brickMask', 2048 * 8);
    this._coarseMaskBuf = mkStorage('BitMipVolumetrics.coarseMask', 32 * 8);
    this._dilatedMaskBuf = mkStorage('BitMipVolumetrics.dilatedMask', 2048 * 8);

    // 128x64x128 volFieldTex (8 MB) + 64x32x64 sunTransTex (1 MB)
    this._volFieldTex = d.createTexture({
      label: 'BitMipVolumetrics.volFieldTex',
      size: [128, 64, 128],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this._sunTransTex = d.createTexture({
      label: 'BitMipVolumetrics.sunTransTex',
      size: [64, 32, 64],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this._textures.push(this._volFieldTex, this._sunTransTex);
    this._volFieldView = this._volFieldTex.createView();
    this._sunTransView = this._sunTransTex.createView();
    this._vram.volFieldBytes = (128 * 64 * 128 + 64 * 32 * 64) * 8;

    // 2 ping-pong sets of 6-face 4-level directional radiance pyramids (64x32x64 -> 8x4x8)
    this._radSets = [[], []];
    this._radViewsFull = [[], []];
    this._radViewsMip = [[], []];
    let pyrBytes = 0;
    for (let s = 0; s < 2; s++) {
      for (let f = 0; f < 6; f++) {
        const tex = d.createTexture({
          label: `BitMipVolumetrics.radSet${s}.face${f}`,
          size: [64, 32, 64],
          mipLevelCount: 4,
          dimension: '3d',
          format: 'rgba16float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
        });
        this._textures.push(tex);
        this._radSets[s].push(tex);
        this._radViewsFull[s].push(tex.createView());
        const mips = [];
        for (let m = 0; m < 4; m++) {
          mips.push(tex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
          pyrBytes += (64 >> m) * (32 >> m) * (64 >> m) * 8;
        }
        this._radViewsMip[s].push(mips);
      }
    }
    this._vram.pyramidBytes = pyrBytes;

    // Links to the scene: the fire's lights and the volume's bounds, and stand-ins until a scene is connected
    this._scene = { shadowMap: null, airView: null };
    this._msSet = 0;
    this._mediumBuf = d.createBuffer({ label: 'BitMipVolumetrics.medium', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this._brickFireBuf = d.createBuffer({ label: 'BitMipVolumetrics.brickFire', size: 16384 * 32, usage: GPUBufferUsage.STORAGE });
    this._layerFireBuf = d.createBuffer({ label: 'BitMipVolumetrics.layerFire', size: 64 * 32, usage: GPUBufferUsage.STORAGE });
    this._buffers.push(this._mediumBuf, this._brickFireBuf, this._layerFireBuf);
    this._vram.uniformBytes = (this._vram.uniformBytes || 0) + 80 + 16384 * 32 + 64 * 32;
    const noShadow = d.createTexture({ size: [1, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const noAir = d.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this._textures.push(noShadow, noAir);
    this._noShadowView = noShadow.createView();
    this._noAirView = noAir.createView();
    this._cmpSamp = d.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });

    this._linSamp = d.createSampler({
      label: 'BitMipVolumetrics.linSamp',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
  }

  async _initPipelines() {
    const d = this.device;
    const mkPipe = async (label, code) => {
      const mod = d.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter(m => m.type === 'error');
      if (errs.length) {
        throw new Error(`[BitMipVolumetrics] WGSL error in ${label}: ${errs.map(e => `L${e.lineNum}:${e.message}`).join(' | ')}`);
      }
      return d.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });
    };

    [
      this._pipeClear,
      this._pipeGenerate,
      this._pipeDilate,
      this._pipeSunTrans,
      this._pipeDirectMip0,
      this._pipeMipBuild,
      this._pipeMultiBounce,
      this._pipeComposite,
      this._pipeFireBricks,
      this._pipeFireLayers,
      this._pipeFireLights,
    ] = await Promise.all([
      mkPipe('BitMipVolumetrics.clear', SHADER_CLEAR_MASKS),
      mkPipe('BitMipVolumetrics.generate', SHADER_VOL_GENERATE),
      mkPipe('BitMipVolumetrics.dilate', SHADER_DILATE_MASK),
      mkPipe('BitMipVolumetrics.sunTrans', SHADER_VOL_SUN_TRANS),
      mkPipe('BitMipVolumetrics.directMip0', SHADER_VOL_DIRECT_MIP0),
      mkPipe('BitMipVolumetrics.mipBuild', SHADER_VOL_MIP_BUILD),
      mkPipe('BitMipVolumetrics.multiBounce', SHADER_VOL_MULTIBOUNCE),
      mkPipe('BitMipVolumetrics.composite', SHADER_VOL_COMPOSITE),
      mkPipe('BitMipVolumetrics.fireBricks', SHADER_FIRE_BRICKS),
      mkPipe('BitMipVolumetrics.fireLayers', SHADER_FIRE_LAYERS),
      mkPipe('BitMipVolumetrics.fireLights', SHADER_FIRE_LIGHTS),
    ]);

    this._buildStaticBindGroups();
  }

  _paramBinding(slot) {
    return { buffer: this._paramBuf, offset: slot * this._paramStride, size: 400 };
  }

  _buildStaticBindGroups() {
    const d = this.device;
    this._bgClear = d.createBindGroup({
      layout: this._pipeClear.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._brickMaskBuf } },
        { binding: 1, resource: { buffer: this._coarseMaskBuf } },
        { binding: 2, resource: { buffer: this._dilatedMaskBuf } },
      ],
    });
    this._bgGenerate = (this._flow ? this._flow.bend : [this._sunTransView]).map(bend => d.createBindGroup({
      layout: this._pipeGenerate.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._paramBinding(0) },
        { binding: 1, resource: this._volFieldView },
        { binding: 2, resource: { buffer: this._brickMaskBuf } },
        { binding: 3, resource: { buffer: this._coarseMaskBuf } },
        { binding: 4, resource: bend },
        { binding: 5, resource: this._linSamp },
      ],
    }));
    this._bgDilate = d.createBindGroup({
      layout: this._pipeDilate.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._brickMaskBuf } },
        { binding: 1, resource: { buffer: this._dilatedMaskBuf } },
      ],
    });
    this._bgSunTrans = d.createBindGroup({
      layout: this._pipeSunTrans.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._paramBinding(0) },
        { binding: 1, resource: this._volFieldView },
        { binding: 2, resource: this._linSamp },
        { binding: 3, resource: { buffer: this._dilatedMaskBuf } },
        { binding: 5, resource: this._sunTransView },
        { binding: 6, resource: this._scene.shadowMap || this._noShadowView },
        { binding: 7, resource: this._cmpSamp },
      ],
    });
    this._bgFireBricks = d.createBindGroup({
      layout: this._pipeFireBricks.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._paramBinding(0) },
        { binding: 1, resource: this._volFieldView },
        { binding: 3, resource: { buffer: this._brickMaskBuf } },
        { binding: 4, resource: { buffer: this._brickFireBuf } },
      ],
    });
    this._bgFireLayers = d.createBindGroup({
      layout: this._pipeFireLayers.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._brickFireBuf } },
        { binding: 1, resource: { buffer: this._layerFireBuf } },
      ],
    });
    this._bgFireLights = d.createBindGroup({
      layout: this._pipeFireLights.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._layerFireBuf } },
        { binding: 1, resource: { buffer: this._mediumBuf } },
      ],
    });

    // DirectMip0 -> writes set 0 mip 0 (fg 0 = faces 0..2, fg 1 = faces 3..5)
    this._bgDirectMip0 = [0, 1].map(fg => d.createBindGroup({
      layout: this._pipeDirectMip0.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._paramBinding(1 + fg) },
        { binding: 1, resource: this._volFieldView },
        { binding: 2, resource: this._sunTransView },
        { binding: 3, resource: this._linSamp },
        { binding: 4, resource: { buffer: this._brickMaskBuf } },
        { binding: 5, resource: this._radViewsMip[0][fg * 3 + 0][0] },
        { binding: 6, resource: this._radViewsMip[0][fg * 3 + 1][0] },
        { binding: 7, resource: this._radViewsMip[0][fg * 3 + 2][0] },
      ],
    }));

    // MipBuild: [set 0|1][level 0..2 (src mip 0->1, 1->2, 2->3)][fg 0|1]
    this._bgMipBuild = [0, 1].map(setIdx =>
      [0, 1, 2].map(lvl =>
        [0, 1].map(fg => d.createBindGroup({
          layout: this._pipeMipBuild.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: this._paramBinding(3 + lvl * 2 + fg) },
            { binding: 1, resource: this._radViewsMip[setIdx][fg * 3 + 0][lvl] },
            { binding: 2, resource: this._radViewsMip[setIdx][fg * 3 + 1][lvl] },
            { binding: 3, resource: this._radViewsMip[setIdx][fg * 3 + 2][lvl] },
            { binding: 4, resource: this._radViewsMip[setIdx][fg * 3 + 0][lvl + 1] },
            { binding: 5, resource: this._radViewsMip[setIdx][fg * 3 + 1][lvl + 1] },
            { binding: 6, resource: this._radViewsMip[setIdx][fg * 3 + 2][lvl + 1] },
          ],
        }))
      )
    );

    // MultiBounce: [srcSet 0|1][isFinal 0|1][fg 0|1]
    this._bgMultiBounce = [0, 1].map(srcSet => {
      const dstSet = 1 - srcSet;
      return [0, 1].map(isFinal =>
        [0, 1].map(fg => d.createBindGroup({
          layout: this._pipeMultiBounce.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: this._paramBinding(9 + isFinal * 2 + fg) },
            { binding: 1, resource: this._volFieldView },
            { binding: 2, resource: this._sunTransView },
            { binding: 3, resource: this._radViewsFull[srcSet][0] },
            { binding: 4, resource: this._radViewsFull[srcSet][1] },
            { binding: 5, resource: this._radViewsFull[srcSet][2] },
            { binding: 6, resource: this._radViewsFull[srcSet][3] },
            { binding: 7, resource: this._radViewsFull[srcSet][4] },
            { binding: 8, resource: this._radViewsFull[srcSet][5] },
            { binding: 9, resource: this._linSamp },
            { binding: 10, resource: { buffer: isFinal ? this._dilatedMaskBuf : this._brickMaskBuf } },
            { binding: 11, resource: this._radViewsMip[dstSet][fg * 3 + 0][0] },
            { binding: 12, resource: this._radViewsMip[dstSet][fg * 3 + 1][0] },
            { binding: 13, resource: this._radViewsMip[dstSet][fg * 3 + 2][0] },
            { binding: 14, resource: this._scene.airView || this._noAirView },
          ],
        }))
      );
    });
  }

  /**
   * Switch active volumetric preset:
   *   'torch_smoke_plume' | 'sunlit_clouds' | 'volcanic_fire_ash' | 'courtyard_mist'
   */
  setPreset(name) {
    if (Object.prototype.hasOwnProperty.call(PRESET_MAP, name)) {
      if (name !== this._presetName) this._warm = false;
      this._presetName = name;
      this._presetId = PRESET_MAP[name];
    } else {
      throw new Error(`[BitMipVolumetrics] Unknown preset "${name}". Valid: ${Object.keys(PRESET_MAP).join(', ')}`);
    }
  }

  _getCompositeBG(msSet, sceneColorTex, sceneDepthTex, outputColorTex) {
    const c = this._compositeBGCache;
    if (c && c.msSet === msSet && c.sc === sceneColorTex && c.sd === sceneDepthTex && c.out === outputColorTex) {
      return c.bg;
    }
    const scView = typeof sceneColorTex.createView === 'function' ? sceneColorTex.createView() : sceneColorTex;
    let sdView = sceneDepthTex;
    if (typeof sceneDepthTex.createView === 'function') {
      const hasStencil = typeof sceneDepthTex.format === 'string' && sceneDepthTex.format.includes('stencil');
      sdView = hasStencil ? sceneDepthTex.createView({ aspect: 'depth-only' }) : sceneDepthTex.createView();
    }
    const outView = typeof outputColorTex.createView === 'function' ? outputColorTex.createView() : outputColorTex;

    const bg = this.device.createBindGroup({
      layout: this._pipeComposite.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this._paramBinding(13) },
        { binding: 1, resource: this._volFieldView },
        { binding: 2, resource: this._sunTransView },
        { binding: 3, resource: this._radViewsFull[msSet][0] },
        { binding: 4, resource: this._radViewsFull[msSet][1] },
        { binding: 5, resource: this._radViewsFull[msSet][2] },
        { binding: 6, resource: this._radViewsFull[msSet][3] },
        { binding: 7, resource: this._radViewsFull[msSet][4] },
        { binding: 8, resource: this._radViewsFull[msSet][5] },
        { binding: 9, resource: this._linSamp },
        // The mask with its one-cell border: smoothed smoke reaches half a voxel past the cells that hold it
        { binding: 10, resource: { buffer: this._dilatedMaskBuf } },
        { binding: 11, resource: scView },
        { binding: 12, resource: sdView },
        { binding: 13, resource: outView },
        { binding: 14, resource: this._scene.shadowMap || this._noShadowView },
        { binding: 15, resource: this._cmpSamp },
      ],
    });
    this._compositeBGCache = { msSet, sc: sceneColorTex, sd: sceneDepthTex, out: outputColorTex, bg };
    return bg;
  }

  /**
   * Whole pipeline in one call, for smoke that is lit on its own. To let smoke and scene light each other, call
   * stepLighting() after the shadow map and before BitSurfelGI.step(), and composite() after the scene is drawn.
   */
  stepAndComposite(commandEncoder, opts) {
    const i = opts.timestampStartIndex ?? 0;
    this.stepLighting(commandEncoder, { ...opts, timestampStartIndex: i, timestampEndIndex: -1 });
    this.composite(commandEncoder, { ...opts, timestampStartIndex: -1, timestampEndIndex: i + 1 });
  }

  /**
   * Connects the scene. shadowMap: view of the sun's depth texture. airView: BitSurfelGI's `airView`.
   */
  connectScene({ shadowMap = null, airView = null } = {}) {
    this._scene = { shadowMap, airView };
    this._compositeBGCache = null;
    this._buildStaticBindGroups();
  }

  /** What BitSurfelGI.connectMedium() and the surface shader need. */
  getMedium() {
    return {
      buffer: this._mediumBuf,
      volFieldView: this._volFieldView,
      sunTransView: this._sunTransView,
      scatterViews: this._radViewsFull[this.bounces % 2],
      sampler: this._linSamp,
    };
  }

  /** Lets shapes push the smoke about. Pass a SmokeFlow (smoke-flow.js), or null. */
  connectFlow(flow) {
    this._flow = flow;
    this._buildStaticBindGroups();
  }
  get presetId() { return this._presetId; }
  /** Call when no smoke is stepped this frame, so surfaces stop seeing the last one. */
  clearMedium() {
    this.device.queue.writeBuffer(this._mediumBuf, 12, new Float32Array([0]));
  }

  /**
   * Smoke density, sun, scattering and the fire's lights. Takes the same options as stepAndComposite(), plus
   * sunShadowMatrix (world to shadow-map clip space), sunShadowBias, surfaceLight and lightScene.
   */
  stepLighting(commandEncoder, opts) {
    const width = opts.width | 0;
    const height = opts.height | 0;
    const cam = opts.camera || {};
    const camPos = cam.position || [0, 4, -10];
    const camFwd = normalize3(cam.forward || [0, 0, 1], [0, 0, 1]);
    const camRight = normalize3(cam.right || [1, 0, 0], [1, 0, 0]);
    const camUp = normalize3(cam.up || [0, 1, 0], [0, 1, 0]);
    const tanHalfFov = Math.tan(((cam.fovY ?? (Math.PI / 3)) * 0.5));
    const aspect = width / Math.max(1, height);
    const nearZ = cam.near ?? 0.1;
    const farZ = cam.far ?? 150.0;
    const invVP = cam.invViewProj || null;

    const sunDir = normalize3(opts.sunDir || [0.55, 0.72, 0.42], [0, 1, 0]);
    const sunColor = opts.sunColor || [3.8, 3.4, 2.7];
    const skyColor = opts.skyColor || [0.42, 0.64, 1.05];
    const time = opts.time ?? 0.0;
    const fireIntensity = opts.fireIntensity ?? 1.0;
    const cloudDensity = opts.cloudDensity ?? 1.0;
    const smokeAlbedo = opts.smokeAlbedo ?? 0.52;
    const multiBounceOn = opts.multiBounceOn ?? true;
    const viewMode = opts.viewMode ?? 0; // 0 = composite, 1 = volOnly
    const splitX = opts.splitX ?? 0.5;
    const tsSet = opts.timestampQuerySet || null;
    const tsIdx = opts.timestampStartIndex ?? 0;

    const sunVP = this._scene.shadowMap && opts.sunShadowMatrix ? opts.sunShadowMatrix : null;
    const shadowBias = opts.sunShadowBias ?? 0.002;
    const surfaceLight = !!this._scene.airView && opts.surfaceLight !== false;

    const span = [
      Math.max(this.boundsMax[0] - this.boundsMin[0], 1e-3),
      Math.max(this.boundsMax[1] - this.boundsMin[1], 1e-3),
      Math.max(this.boundsMax[2] - this.boundsMin[2], 1e-3),
    ];
    const cellScale = (span[0] / 64 + span[1] / 32 + span[2] / 64) / 3.0;
    const sunFaces = computeSunFacePhases(sunDir, this.hgG);
    const v14 = this._voronoi14;

    // Pack all 14 uniform slots in one upload
    const allBuf = new ArrayBuffer(this._paramStride * this._numSlots);
    const writeSlot = (slot, fg, mipW, mipH, mipD, flags) => {
      const f = new Float32Array(allBuf, slot * this._paramStride, 100);
      const u = new Uint32Array(allBuf, slot * this._paramStride, 100);
      f[0] = camPos[0]; f[1] = camPos[1]; f[2] = camPos[2]; f[3] = time;
      f[4] = camFwd[0]; f[5] = camFwd[1]; f[6] = camFwd[2]; f[7] = tanHalfFov;
      f[8] = camRight[0]; f[9] = camRight[1]; f[10] = camRight[2]; f[11] = aspect;
      f[12] = camUp[0]; f[13] = camUp[1]; f[14] = camUp[2]; f[15] = nearZ;
      f[16] = sunDir[0]; f[17] = sunDir[1]; f[18] = sunDir[2]; f[19] = farZ;
      f[20] = sunColor[0]; f[21] = sunColor[1]; f[22] = sunColor[2]; f[23] = this.hgG;
      f[24] = skyColor[0]; f[25] = skyColor[1]; f[26] = skyColor[2]; f[27] = fireIntensity;
      f[28] = this.boundsMin[0]; f[29] = this.boundsMin[1]; f[30] = this.boundsMin[2]; f[31] = cloudDensity;
      f[32] = this.boundsMax[0]; f[33] = this.boundsMax[1]; f[34] = this.boundsMax[2]; f[35] = smokeAlbedo;
      f[36] = 1 / span[0]; f[37] = 1 / span[1]; f[38] = 1 / span[2]; f[39] = cellScale;
      f[40] = sunFaces[0]; f[41] = sunFaces[1]; f[42] = sunFaces[2]; f[43] = sunFaces[3];
      f[44] = sunFaces[4]; f[45] = sunFaces[5]; f[46] = multiBounceOn ? 1.0 : 0.0; f[47] = splitX;
      f[48] = v14.cardFwd; f[49] = v14.diagFwd; f[50] = v14.cardSide; f[51] = v14.diagBack;
      f[52] = v14.cardBack; f[53] = invVP ? 1.0 : 0.0; f[54] = viewMode; f[55] = span[0] / 64;
      u[56] = width; u[57] = height; u[58] = this._presetId; u[59] = fg;
      u[60] = mipW; u[61] = mipH; u[62] = mipD; u[63] = flags;
      if (invVP) {
        for (let k = 0; k < 16; k++) f[64 + k] = invVP[k];
      }
      if (sunVP) for (let k = 0; k < 16; k++) f[80 + k] = sunVP[k];
      f[96] = sunVP ? 1 : 0; f[97] = shadowBias; f[98] = surfaceLight ? 1 : 0; f[99] = this._flow && this._flow.active && opts.bendSmoke !== false ? 1 : 0;
    };

    writeSlot(0, 0, 64, 32, 64, 0);
    writeSlot(1, 0, 64, 32, 64, 0);
    writeSlot(2, 1, 64, 32, 64, 0);
    writeSlot(3, 0, 64, 32, 64, 0);
    writeSlot(4, 1, 64, 32, 64, 0);
    writeSlot(5, 0, 32, 16, 32, 0);
    writeSlot(6, 1, 32, 16, 32, 0);
    writeSlot(7, 0, 16, 8, 16, 0);
    writeSlot(8, 1, 16, 8, 16, 0);
    writeSlot(9, 0, 64, 32, 64, 0);
    writeSlot(10, 1, 64, 32, 64, 0);
    writeSlot(11, 0, 64, 32, 64, 1);
    writeSlot(12, 1, 64, 32, 64, 1);
    writeSlot(13, 0, 64, 32, 64, 0);
    this.device.queue.writeBuffer(this._paramBuf, 0, allBuf);
    this.device.queue.writeBuffer(this._mediumBuf, 0, new Float32Array([
      ...this.boundsMin, opts.lightScene === false ? 0 : 1,
      1 / span[0], 1 / span[1], 1 / span[2], 0,
      this.hgG, multiBounceOn ? 1 : 0, 0, 0,
    ]));

    const passDescStart = tsSet ? { timestampWrites: { querySet: tsSet, beginningOfPassWriteIndex: tsIdx } } : {};
    const tsEnd = opts.timestampEndIndex ?? tsIdx + 1;
    const passDescEnd = tsSet && tsEnd >= 0 ? { timestampWrites: { querySet: tsSet, endOfPassWriteIndex: tsEnd } } : {};

    // Pass 0: Clear masks -> Pass 1: Volume generate -> Pass 1b: Dilate mask -> Pass 2a: Sun transmittance
    {
      const pass = commandEncoder.beginComputePass(passDescStart);
      pass.setPipeline(this._pipeClear);
      pass.setBindGroup(0, this._bgClear);
      pass.dispatchWorkgroups(32);
      pass.end();
    }
    {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeGenerate);
      pass.setBindGroup(0, this._bgGenerate[this._flow ? this._flow.turn : 0]);
      pass.dispatchWorkgroups(32, 16, 32);
      pass.end();
    }
    {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeDilate);
      pass.setBindGroup(0, this._bgDilate);
      pass.dispatchWorkgroups(32);
      pass.end();
    }
    {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeSunTrans);
      pass.setBindGroup(0, this._bgSunTrans);
      pass.dispatchWorkgroups(16, 8, 16);
      pass.end();
    }

    const buildMips = (setIdx) => {
      const dims = [[8, 4, 8], [4, 2, 4], [2, 1, 2]];
      for (let lvl = 0; lvl < 3; lvl++) {
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this._pipeMipBuild);
        for (let fg = 0; fg < 2; fg++) {
          pass.setBindGroup(0, this._bgMipBuild[setIdx][lvl][fg]);
          pass.dispatchWorkgroups(dims[lvl][0], dims[lvl][1], dims[lvl][2]);
        }
        pass.end();
      }
    };

    let msSet = 0;
    if (multiBounceOn) {
      // Pass 2b: Direct Mip0 -> set 0, only when there is no earlier light to carry on from
      if (!this._warm) {
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this._pipeDirectMip0);
        for (let fg = 0; fg < 2; fg++) {
          pass.setBindGroup(0, this._bgDirectMip0[fg]);
          pass.dispatchWorkgroups(16, 8, 16);
        }
        pass.end();
        buildMips(0);
      }
      this._warm = opts.carryLight !== false;

      // Pass 4: N x 14-cone Voronoi HG multi-bounce iterations
      let curSet = 0;
      const nIter = this.bounces;
      for (let b = 0; b < nIter; b++) {
        const isFinal = (b === nIter - 1) ? 1 : 0;
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this._pipeMultiBounce);
        for (let fg = 0; fg < 2; fg++) {
          pass.setBindGroup(0, this._bgMultiBounce[curSet][isFinal][fg]);
          pass.dispatchWorkgroups(16, 8, 16);
        }
        pass.end();
        curSet = 1 - curSet;
        if (!isFinal) buildMips(curSet);
      }
      msSet = curSet;
    } else {
      this._warm = false;
    }
    this._msSet = msSet;

    // Pass 6 to 8: where the fire is, for the scene
    {
      const pass = commandEncoder.beginComputePass(passDescEnd);
      pass.setPipeline(this._pipeFireBricks);
      pass.setBindGroup(0, this._bgFireBricks);
      pass.dispatchWorkgroups(16, 8, 16);
      pass.setPipeline(this._pipeFireLayers);
      pass.setBindGroup(0, this._bgFireLayers);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(this._pipeFireLights);
      pass.setBindGroup(0, this._bgFireLights);
      pass.dispatchWorkgroups(1);
      pass.end();
    }
  }

  /** Draws the smoke lit by the last stepLighting() over sceneColorTex + sceneDepthTex into outputColorTex. */
  composite(commandEncoder, opts) {
    const width = opts.width | 0;
    const height = opts.height | 0;
    const msSet = this._msSet;
    const tsSet = opts.timestampQuerySet || null;
    const tsA = opts.timestampStartIndex ?? 0;
    const tsB = opts.timestampEndIndex ?? tsA + 1;
    const passDescEnd = tsSet ? { timestampWrites: { querySet: tsSet, ...(tsA >= 0 ? { beginningOfPassWriteIndex: tsA } : {}), endOfPassWriteIndex: tsB } } : {};
    {
      const bgComp = this._getCompositeBG(msSet, opts.sceneColorTex, opts.sceneDepthTex, opts.outputColorTex);
      const pass = commandEncoder.beginComputePass(passDescEnd);
      pass.setPipeline(this._pipeComposite);
      pass.setBindGroup(0, bgComp);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
    }
  }

  /**
   * Exact tracked VRAM breakdown.
   */
  getStats() {
    const MB = 1024 * 1024;
    const totalBytes =
      this._vram.bitmaskBytes +
      this._vram.dilatedMaskBytes +
      this._vram.volFieldBytes +
      this._vram.pyramidBytes +
      this._vram.uniformBytes;
    return {
      bitmaskKB: +(this._vram.bitmaskBytes / 1024).toFixed(2),
      dilatedMaskKB: +(this._vram.dilatedMaskBytes / 1024).toFixed(2),
      volFieldMB: +(this._vram.volFieldBytes / MB).toFixed(3),
      pyramidMB: +(this._vram.pyramidBytes / MB).toFixed(3),
      totalVramMB: +(totalBytes / MB).toFixed(3),
      preset: this._presetName,
      bounces: this.bounces,
      hgG: this.hgG,
    };
  }

  destroy() {
    for (const b of this._buffers) b.destroy();
    for (const t of this._textures) t.destroy();
    this._buffers.length = 0;
    this._textures.length = 0;
    this._compositeBGCache = null;
  }
}
