// Wave B1 — Open-World 4-Cascade Toroidal 64-Bit Clipmap GI + Clouds (WebGPU WGSL)
// 4 nested camera-centered toroidal clipmaps: 128 × 48 × 128 1-bit occupancy per cascade
// = 32 × 12 × 32 bricks × 8 bytes (vec2u) = 98,304 B = 96 KB/cascade -> 384 KB total!
// Paired 6-face RGB9E5 toroidal radiance cache: 64 × 24 × 64 × 6 × 4 B = 2.25 MB/cascade -> 9.0 MB total!

export const NUM_CASCADES = 4;
export const DIM_X = 128;
export const DIM_Y = 48;
export const DIM_Z = 128;
export const BRICK_X = 32; // DIM_X / 4
export const BRICK_Y = 12; // DIM_Y / 4
export const BRICK_Z = 32; // DIM_Z / 4
export const BRICKS_PER_CASCADE = BRICK_X * BRICK_Y * BRICK_Z; // 12,288
export const TOTAL_BRICKS = NUM_CASCADES * BRICKS_PER_CASCADE;  // 49,152
export const OCC_BYTES_PER_CASCADE = BRICKS_PER_CASCADE * 8;    // 98,304 B = 96 KB
export const OCC_TOTAL_BYTES = TOTAL_BRICKS * 8;                // 393,216 B = 384 KB

export const RAD_X = 64; // DIM_X / 2
export const RAD_Y = 24; // DIM_Y / 2
export const RAD_Z = 64; // DIM_Z / 2
export const RAD_CELLS_PER_CASCADE = RAD_X * RAD_Y * RAD_Z;     // 98,304
export const TOTAL_RAD_CELLS = NUM_CASCADES * RAD_CELLS_PER_CASCADE; // 393,216
export const RAD_BYTES_TOTAL = TOTAL_RAD_CELLS * 6 * 4;         // 9,437,184 B = 9.0 MB
export const SURF_BYTES_TOTAL = TOTAL_RAD_CELLS * 8;            // 3,145,728 B = 3.0 MB

// External published-family baseline: 4-Cascade Majercik-style DDGI Probe Grid (16x8x16 per cascade)
export const DDGI_PX = 16;
export const DDGI_PY = 8;
export const DDGI_PZ = 16;
export const DDGI_PROBES_PER_CASCADE = DDGI_PX * DDGI_PY * DDGI_PZ; // 2,048
export const DDGI_TOTAL_PROBES = NUM_CASCADES * DDGI_PROBES_PER_CASCADE; // 8,192
export const DDGI_IRR_BYTES = DDGI_TOTAL_PROBES * 6 * 4;  // 196,608 B = 192 KB (6-face RGB9E5)
export const DDGI_DIST_BYTES = DDGI_TOTAL_PROBES * 6 * 8; // 393,216 B = 384 KB (6-face Chebyshev E[d], E[d^2])
export const DDGI_TOTAL_BYTES = DDGI_IRR_BYTES + DDGI_DIST_BYTES; // 589,824 B = 576 KB

export const SLOT_STRIDE = 512; // Multiple of 256 for dynamic uniform offsets
export const MAX_SLAB_JOBS = 32;

// World spans:
// L0:   16 m ×   8 m ×   16 m (0.125 m × 0.167 m × 0.125 m voxels)
// L1:   64 m ×  32 m ×   64 m (0.500 m × 0.667 m × 0.500 m voxels)
// L2:  256 m × 128 m ×  256 m (2.000 m × 2.667 m × 2.000 m voxels)
// L3: 1024 m × 256 m × 1024 m (8.000 m × 5.333 m × 8.000 m voxels)
export const CASCADE_VOXEL_SIZES = [
  [0.125, 8.0 / 48.0, 0.125],
  [0.500, 32.0 / 48.0, 0.500],
  [2.000, 128.0 / 48.0, 2.000],
  [8.000, 256.0 / 48.0, 8.000],
];

export const COMMON_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const NUM_CASCADES: u32 = 4u;
const DIM_X: i32 = 128;
const DIM_Y: i32 = 48;
const DIM_Z: i32 = 128;
const BRICK_X: i32 = 32;
const BRICK_Y: i32 = 12;
const BRICK_Z: i32 = 32;
const BRICKS_PER_CASC: u32 = 12288u;
const RAD_X: i32 = 64;
const RAD_Y: i32 = 24;
const RAD_Z: i32 = 64;
const RAD_PER_CASC: u32 = 98304u;

const MAT_SKY: u32 = 0u;
const MAT_TERRAIN: u32 = 1u;
const MAT_STONE: u32 = 2u;
const MAT_FLOOR: u32 = 3u;
const MAT_BANNER_RED: u32 = 4u;
const MAT_BANNER_BLUE: u32 = 5u;
const MAT_ROOF: u32 = 6u;
const MAT_TIMBER: u32 = 7u;
const MAT_WATER: u32 = 8u;
const MAT_CITADEL: u32 = 9u;
const MAT_CLOUD: u32 = 10u;

struct Params {
  camPosTime: vec4f,      // xyz = camPos, w = cloudTime
  camFwdFov: vec4f,       // xyz = camFwd, w = tanHalfFov
  camRightAspect: vec4f,  // xyz = camRight, w = aspect
  camUpExpo: vec4f,       // xyz = camUp, w = exposure
  sunDirBreach: vec4f,    // xyz = sunDir, w = breachOpen (0 or 1)
  screenSplit: vec4f,     // x = width, y = height, z = splitPos, w = giStrength
  misc0: vec4u,           // x = frameIdx, y = minCascade, z = maxCascade, w = viewModeId
  misc1: vec4u,           // x = numSlabJobs, y = totalSlabBricks, z = atrousStep, w = gtPassIdx
  misc2: vec4u,           // x = gtSppPerPass, y = gtTotalPasses, z = flags, w = relightBounceOn
  cascOrigin: array<vec4i, 4>,
  cascVoxSize: array<vec4f, 4>,
  cascInvVox: array<vec4f, 4>,
  breachCenterRad: vec4f, // xyz = breach world center, w = radius
};

struct SlabJob {
  originAndCasc: vec4i,   // x,y,z = startBrick (world brick coord), w = cascadeIdx
  sizeAndOff: vec4u,      // x,y,z = size in bricks, w = prefix brick offset
};

fn wrapMod(v: i32, m: i32) -> u32 {
  let r = v % m;
  return u32(select(r, r + m, (r < 0)));
}

fn brickLinearIdx(casc: u32, bx: i32, by: i32, bz: i32) -> u32 {
  let wx = u32(bx & 31);
  let wy = wrapMod(by, 12);
  let wz = u32(bz & 31);
  return casc * BRICKS_PER_CASC + (wy * 32u + wz) * 32u + wx;
}

fn radLinearIdx(casc: u32, rx: i32, ry: i32, rz: i32) -> u32 {
  let wx = u32(rx & 63);
  let wy = wrapMod(ry, 24);
  let wz = u32(rz & 63);
  return casc * RAD_PER_CASC + (wy * 64u + wz) * 64u + wx;
}

// ============================================================ Compact Packing (RGB9E5, RGBA8, OctNormal)
fn packRgb9e5(rgbIn: vec3f) -> u32 {
  let c = clamp(rgbIn, vec3f(0.0), vec3f(65000.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC < 1e-6) { return 0u; }
  let expRaw = i32(floor(log2(maxC))) + 16;
  let expClamped = clamp(expRaw, 0, 31);
  let scale = exp2(f32(expClamped - 24));
  let invScale = 1.0 / max(scale, 1e-12);
  let r = min(511u, u32(floor(c.r * invScale + 0.5)));
  let g = min(511u, u32(floor(c.g * invScale + 0.5)));
  let b = min(511u, u32(floor(c.b * invScale + 0.5)));
  return r | (g << 9u) | (b << 18u) | (u32(expClamped) << 27u);
}

fn unpackRgb9e5(packed: u32) -> vec3f {
  if (packed == 0u) { return vec3f(0.0); }
  let r = f32(packed & 511u);
  let g = f32((packed >> 9u) & 511u);
  let b = f32((packed >> 18u) & 511u);
  let e = i32((packed >> 27u) & 31u);
  let scale = exp2(f32(e - 24));
  return vec3f(r, g, b) * scale;
}

fn packRgba8(rgb: vec3f, aByte: u32) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(1.0));
  let r = u32(floor(c.r * 255.0 + 0.5));
  let g = u32(floor(c.g * 255.0 + 0.5));
  let b = u32(floor(c.b * 255.0 + 0.5));
  return r | (g << 8u) | (b << 16u) | ((aByte & 255u) << 24u);
}

fn unpackRgb8(packed: u32) -> vec3f {
  return vec3f(
    f32(packed & 255u),
    f32((packed >> 8u) & 255u),
    f32((packed >> 16u) & 255u)
  ) * (1.0 / 255.0);
}

fn packOctNorm(nIn: vec3f) -> u32 {
  let n = normalize(nIn + vec3f(1e-7));
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xz / max(l1, 1e-6);
  if (n.y < 0.0) {
    let sx = select(-1.0, 1.0, (p.x >= 0.0));
    let sz = select(-1.0, 1.0, (p.y >= 0.0));
    p = vec2f((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sz);
  }
  let u = u32(clamp(floor((p.x * 0.5 + 0.5) * 65535.0 + 0.5), 0.0, 65535.0));
  let v = u32(clamp(floor((p.y * 0.5 + 0.5) * 65535.0 + 0.5), 0.0, 65535.0));
  return u | (v << 16u);
}

fn unpackOctNorm(packed: u32) -> vec3f {
  let u = f32(packed & 65535u) * (2.0 / 65535.0) - 1.0;
  let v = f32((packed >> 16u) & 65535u) * (2.0 / 65535.0) - 1.0;
  var n = vec3f(u, 1.0 - abs(u) - abs(v), v);
  if (n.y < 0.0) {
    let sx = select(-1.0, 1.0, (n.x >= 0.0));
    let sz = select(-1.0, 1.0, (n.z >= 0.0));
    let nx = (1.0 - abs(n.z)) * sx;
    let nz = (1.0 - abs(n.x)) * sz;
    n.x = nx;
    n.z = nz;
  }
  return normalize(n);
}

// ============================================================ RNG & Orthonormal Basis
fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x = x ^ (x >> 17u);
  x = x * 0xed5ad4bbu;
  x = x ^ (x >> 11u);
  x = x * 0xac4c1b51u;
  x = x ^ (x >> 15u);
  x = x * 0x31848babu;
  x = x ^ (x >> 14u);
  return x;
}

fn rand01(state: ptr<function, u32>) -> f32 {
  let s = hashU32(*state + 0x9e3779b9u);
  *state = s;
  return f32(s & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn buildONB(n: vec3f) -> mat3x3<f32> {
  let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.y) < 0.92));
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

fn cosineSampleHemisphere(u1: f32, u2: f32, n: vec3f) -> vec3f {
  let r = sqrt(max(0.0, u1));
  let phi = 2.0 * PI * u2;
  let localDir = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
  let basis = buildONB(n);
  return normalize(basis * localDir);
}

// ============================================================ 1 km × 1 km Sunlit Alpine Ruin Valley
fn sdBox(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sdCylinderY(p: vec3f, rad: f32, halfH: f32) -> f32 {
  let d = vec2f(length(p.xz) - rad, abs(p.y) - halfH);
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

fn riverCenterX(z: f32) -> f32 {
  return -26.0 + 30.0 * sin(z * 0.0075) + 8.0 * cos(z * 0.0155);
}

fn evalTerrainH(x: f32, z: f32) -> f32 {
  let rx = riverCenterX(z);
  let dRiv = abs(x - rx);
  let valleyBase = smoothstep(8.5, 36.0, dRiv) * 14.0 - (1.0 - smoothstep(0.0, 10.5, dRiv)) * 2.8;

  // Surrounding 1 km alpine amphitheater
  let qx = x * 1.12;
  let qz = (z - 115.0) * 0.72;
  let rAmp = sqrt(qx * qx + qz * qz);
  let mtnSlope = smoothstep(78.0, 410.0, rAmp);
  let mtnRise = mtnSlope * mtnSlope * 168.0;

  let r1 = 1.0 - abs(sin(x * 0.016 + z * 0.011));
  let r2 = 1.0 - abs(cos(x * 0.037 - z * 0.027 + 0.8));
  let r3 = sin(x * 0.078 + 0.5) * cos(z * 0.071 - 0.3);
  let ridgeMask = smoothstep(28.0, 155.0, rAmp);
  let ridges = (r1 * 21.0 + r2 * 8.5 + r3 * 2.4) * ridgeMask;

  // Gently rolling alpine terraces on mid-slopes
  let meadowRoll = (sin(x * 0.045) * cos(z * 0.041) * 2.2) * smoothstep(14.0, 48.0, dRiv);
  var h = valleyBase + mtnRise + ridges + meadowRoll;

  // Flat courtyard terrace plateau at (0, 0), y = 12.0 m
  let dCourt = max(abs(x), abs(z));
  let wCourt = 1.0 - smoothstep(11.5, 22.0, dCourt);
  h = mix(h, 12.0, wCourt);

  // Hilltop citadel plateau at (42, 310), y = 66.0 m
  let dCit = length(vec2f(x - 42.0, z - 310.0));
  let wCit = 1.0 - smoothstep(28.0, 74.0, dCit);
  h = mix(h, 66.0, wCit);

  return h;
}

// Drifting L2/L3 Cumulus Cloud Deck (y in [132, 188])
fn cloudNoise2D(p: vec2f) -> f32 {
  let a = sin(p.x * 1.0 + sin(p.y * 0.85)) * cos(p.y * 1.07 - cos(p.x * 0.73));
  let b = sin(p.x * 2.13 - p.y * 1.71 + 1.2) * cos(p.y * 2.27 + p.x * 1.39);
  let c = sin(p.x * 4.31 + p.y * 3.89 - 0.7) * 0.5;
  return a * 0.55 + b * 0.30 + c * 0.15;
}

fn evalCloudDensity(p: vec3f, cloudTime: f32) -> f32 {
  if (p.y < 130.0 || p.y > 192.0) { return 0.0; }
  let yNorm = (p.y - 132.0) / 56.0;
  let yEnv = smoothstep(0.0, 0.22, yNorm) * (1.0 - smoothstep(0.55, 1.0, yNorm));
  if (yEnv <= 0.001) { return 0.0; }
  let adv = p.xz * 0.0115 - vec2f(cloudTime * 0.095, cloudTime * 0.042);
  let nBase = cloudNoise2D(adv);
  let nDetail = cloudNoise2D(adv * 2.35 + vec2f(4.1, -2.7) + vec2f(yNorm * 1.4, -yNorm * 0.9));
  let billow = nBase * 0.72 + nDetail * 0.28 + 0.10;
  return clamp((billow - 0.18) * 1.95 * yEnv, 0.0, 1.0);
}

fn evalCloudShadow(p: vec3f, sunDir: vec3f, cloudTime: f32) -> f32 {
  let sy = max(sunDir.y, 0.12);
  let t1 = (152.0 - p.y) / sy;
  if (t1 <= 0.0) { return 1.0; }
  let p1 = p + sunDir * t1;
  let d1 = evalCloudDensity(p1, cloudTime);
  let p2 = p + sunDir * ((168.0 - p.y) / sy);
  let d2 = evalCloudDensity(p2, cloudTime);
  return exp(-(d1 * 1.35 + d2 * 0.95));
}

struct SceneHit {
  dist: f32,
  mat: u32,
};

fn minHit(a: SceneHit, b: SceneHit) -> SceneHit {
  if (b.dist < a.dist) { return b; }
  return a;
}

// Hero L0 Courtyard Pavilion & Destructible East Wall (x in [-4.98, 4.98], z in [-4.98, 4.98], y in [11, 18.3])
// Sized so 100% of West Wall + Crimson Banner + Pillars + Beams + Roof + North Colonnade + East Breach sit inside L0 (16x8x16 m)!
fn sdCourtyard(p: vec3f, breachOpen: f32) -> SceneHit {
  var best = SceneHit(1e5, MAT_STONE);

  // Stone terrace plinth (top face at y = 12.18 m, cleanly above terrain plateau y = 12.0 m)
  let dPlinth = sdBox(p - vec3f(0.0, 11.23, 0.0), vec3f(8.6, 0.95, 8.2));
  best = minHit(best, SceneHit(dPlinth, MAT_FLOOR));

  // Roof slab (y in [17.30, 18.00] — fits completely inside L0 vertical span!)
  let dRoof = sdBox(p - vec3f(0.0, 17.65, 0.0), vec3f(5.0, 0.35, 5.0));
  best = minHit(best, SceneHit(dRoof, MAT_STONE));

  // Parapet rim on roof (top at y = 18.30 m)
  let dParaOut = sdBox(p - vec3f(0.0, 18.12, 0.0), vec3f(5.0, 0.18, 5.0));
  let dParaIn  = sdBox(p - vec3f(0.0, 18.18, 0.0), vec3f(4.45, 0.32, 4.45));
  best = minHit(best, SceneHit(max(dParaOut, -dParaIn), MAT_STONE));

  // Exposed interior ceiling timber beams (exact Lipschitz-1 repetition: clamp integer index BEFORE multiplying!)
  let bz = p.z - clamp(round(p.z / 2.2), -1.0, 1.0) * 2.2;
  let dBeams = sdBox(vec3f(p.x, p.y - 17.12, bz), vec3f(4.45, 0.22, 0.18));
  best = minHit(best, SceneHit(dBeams, MAT_TIMBER));

  // West solid limestone wall (x = -4.6)
  let dWestWall = sdBox(p - vec3f(-4.6, 14.75, 0.0), vec3f(0.38, 2.75, 4.8));
  best = minHit(best, SceneHit(dWestWall, MAT_STONE));

  // Vivid Crimson Tapestry Banner hanging on West interior wall (visible inside courtyard for warm red color bleed!)
  let waveW = sin(p.y * 2.6 + p.z * 1.4) * 0.03;
  let dRedBanner = sdBox(p - vec3f(-4.15 + waveW, 14.7, 1.2), vec3f(0.08, 1.85, 1.45));
  best = minHit(best, SceneHit(dRedBanner, MAT_BANNER_RED));

  // East wall (x = +4.6) — DESTRUCTIBLE 4.4 m × 4.2 m BREACH!
  var dEastWall = sdBox(p - vec3f(4.6, 14.75, 0.0), vec3f(0.38, 2.75, 4.8));
  if (breachOpen > 0.5) {
    // Ragged arched breach opening at z in [-2.2, 2.2], y in [12.2, 16.4]
    let jag = sin(p.y * 4.2 + p.z * 3.5) * 0.16 + cos(p.z * 6.8) * 0.09;
    let dHoleRect = sdBox(p - vec3f(4.6, 13.95, 0.0), vec3f(1.2, 1.75, 2.15)) + jag;
    let dHoleArch = length(vec2f(p.z, p.y - 14.65)) - (2.15 - jag * 0.40);
    let dBreach = min(dHoleRect, max(dHoleArch, abs(p.x - 4.6) - 1.2));
    dEastWall = max(dEastWall, -dBreach);

    // Fallen rubble blocks just inside the breach
    let dRub1 = sdBox(p - vec3f(3.55, 12.34, -1.0), vec3f(0.42, 0.34, 0.40));
    let dRub2 = sdBox(p - vec3f(2.95, 12.26,  1.1), vec3f(0.36, 0.26, 0.42));
    best = minHit(best, SceneHit(min(dRub1, dRub2), MAT_STONE));
  }
  best = minHit(best, SceneHit(dEastWall, MAT_STONE));

  // North Arched Colonnade (z = +4.6, facing the river, aqueduct & citadel!)
  let dNorthHeader = sdBox(p - vec3f(0.0, 16.65, 4.6), vec3f(4.8, 0.72, 0.36));
  let nxArch = p.x - clamp(round(p.x / 2.8), -1.0, 1.0) * 2.8;
  let dNorthCut = max(length(vec2f(nxArch, p.y - 15.55)) - 1.12, abs(p.z - 4.6) - 0.8);
  let dNorthWall = max(dNorthHeader, -dNorthCut);
  best = minHit(best, SceneHit(dNorthWall, MAT_STONE));

  // 4 North Colonnade Pillars at x = -4.2, -1.4, +1.4, +4.2
  let npx = abs(p.x);
  let pColX = select(npx - 4.2, npx - 1.4, (npx < 2.8));
  let dNorthPillars = sdBox(vec3f(pColX, p.y - 14.70, p.z - 4.6), vec3f(0.28, 2.70, 0.28));
  best = minHit(best, SceneHit(dNorthPillars, MAT_STONE));

  // 2 Interior Courtyard Pillars at x = ±1.7, z = 0.7 (crisp L0 detail!)
  let dIntPillars = sdBox(vec3f(abs(p.x) - 1.7, p.y - 14.70, p.z - 0.7), vec3f(0.26, 2.70, 0.26));
  best = minHit(best, SceneHit(dIntPillars, MAT_STONE));

  // Vivid Azure/Gold Banner hanging on North-West interior pier (x = -1.4, z = 4.24)
  let dBlueBanner = sdBox(p - vec3f(-1.4, 14.85, 4.24), vec3f(0.40, 1.35, 0.07));
  best = minHit(best, SceneHit(dBlueBanner, MAT_BANNER_BLUE));

  // South Entrance Balustrade & Flanking Pillars (z = -4.6)
  let dSouthPillars = sdBox(vec3f(abs(p.x) - 3.9, p.y - 14.70, p.z + 4.6), vec3f(0.32, 2.70, 0.32));
  let dBalust = sdBox(vec3f(abs(p.x) - 4.4, p.y - 12.50, p.z + 4.6), vec3f(0.75, 0.48, 0.24));
  let dSouthHeader = sdBox(p - vec3f(0.0, 16.92, -4.6), vec3f(4.8, 0.46, 0.34));
  best = minHit(best, SceneHit(min(dSouthPillars, min(dBalust, dSouthHeader)), MAT_STONE));

  // Central Courtyard Stone Fountain Pedestal (crisp sunlit bounce target in L0!)
  let dPed = sdBox(p - vec3f(0.35, 12.48, 0.9), vec3f(0.82, 0.46, 0.82));
  best = minHit(best, SceneHit(dPed, MAT_FLOOR));

  return best;
}

// Optional dynamic 4 m breach carve for ANY nearby watchtower wall or aqueduct bridge
fn applyExtraBreach(hit: SceneHit, p: vec3f, extraBreach: vec4f) -> SceneHit {
  if (extraBreach.w <= 0.1) { return hit; }
  let q = p - extraBreach.xyz;
  let jag = sin(q.x * 3.1 + q.y * 3.8) * 0.18 + cos(q.z * 3.4 - q.y * 2.5) * 0.12;
  let dCarve = length(q) - (extraBreach.w + jag);
  return SceneHit(max(hit.dist, -dCarve), hit.mat);
}

// L1 Grand Multi-Arch Stone Aqueduct spanning the valley at z = 52 m
fn sdAqueduct(p: vec3f) -> SceneHit {
  let az = p.z - 52.0;
  let dDeck = sdBox(vec3f(p.x, p.y - 29.5, az), vec3f(122.0, 2.2, 2.6));
  // Repeated 16 m arch bays along X
  let repX = p.x - clamp(round(p.x / 16.0) * 16.0, -112.0, 112.0);
  let dWall = sdBox(vec3f(repX, p.y - 14.0, az), vec3f(8.0, 16.0, 2.1));
  let dArchCyl = max(length(vec2f(repX, p.y - 21.0)) - 5.6, abs(az) - 3.2);
  let dArchRect = sdBox(vec3f(repX, p.y - 10.5, az), vec3f(5.6, 10.5, 3.2));
  let dBay = max(dWall, -min(dArchCyl, dArchRect));
  // Upper parapet crenellations
  let dPara = sdBox(vec3f(p.x, p.y - 32.3, abs(az) - 2.15), vec3f(122.0, 0.8, 0.42));
  return SceneHit(min(min(dDeck, dBay), dPara), MAT_STONE);
}

// Single Village Watchtower helper (base at (cx, cy, cz))
fn sdWatchtower(p: vec3f, basePos: vec3f, halfW: f32, tall: f32) -> SceneHit {
  let q = p - basePos;
  let dBody = sdBox(q - vec3f(0.0, tall * 0.5, 0.0), vec3f(halfW, tall * 0.5, halfW));
  let dRoof = sdBox(q - vec3f(0.0, tall + 0.9, 0.0), vec3f(halfW + 0.55, 0.9, halfW + 0.55));
  let dPeak = sdBox(q - vec3f(0.0, tall + 2.1, 0.0), vec3f(halfW * 0.62, 0.75, halfW * 0.62));
  let rDist = min(dRoof, dPeak);
  if (rDist < dBody) { return SceneHit(rDist, MAT_ROOF); }
  return SceneHit(dBody, MAT_STONE);
}

// L2/L3 Massive Distant Hilltop Citadel at (42, 66, 310)
fn sdCitadel(p: vec3f) -> SceneHit {
  let q = p - vec3f(42.0, 66.0, 310.0);
  // Central Keep
  let dKeep = sdBox(q - vec3f(0.0, 24.0, 0.0), vec3f(17.0, 25.0, 17.0));
  let dSpire = sdBox(q - vec3f(0.0, 54.0, 0.0), vec3f(10.5, 8.0, 10.5));
  // 4 Bastion Corner Towers
  let tq = vec3f(abs(q.x) - 22.0, q.y - 29.0, abs(q.z) - 22.0);
  let dTowers = sdBox(tq, vec3f(6.2, 30.0, 6.2));
  let dCaps = sdBox(vec3f(abs(q.x) - 22.0, q.y - 61.5, abs(q.z) - 22.0), vec3f(7.2, 3.2, 7.2));
  // Curtain Walls
  let dCurtOut = sdBox(q - vec3f(0.0, 12.0, 0.0), vec3f(25.0, 13.0, 25.0));
  let dCurtIn  = sdBox(q - vec3f(0.0, 16.0, 0.0), vec3f(20.5, 16.0, 20.5));
  let dCurt = max(dCurtOut, -dCurtIn);
  let dStone = min(min(dKeep, dTowers), dCurt);
  let dRoof  = min(dSpire, dCaps);
  if (dRoof < dStone) { return SceneHit(dRoof, MAT_ROOF); }
  return SceneHit(dStone, MAT_CITADEL);
}

// Full 1 km × 1 km Scene SDF with CONSERVATIVE AABB bounds (zero raymarch over-stepping!)
fn nearer(a: SceneHit, b: SceneHit, bound: ptr<function, bool>) -> SceneHit {
  if (b.dist < a.dist) { *bound = false; return b; }
  return a;
}

// bound is set when the distance returned is only to a bounding box, not to anything in the scene
fn sceneSdf(p: vec3f, breachOpen: f32) -> SceneHit {
  var bound = false;
  return sceneSdfBound(p, breachOpen, &bound);
}

fn sceneSdfBound(p: vec3f, breachOpen: f32, bound: ptr<function, bool>) -> SceneHit {
  let th = evalTerrainH(p.x, p.z);
  var best = SceneHit((p.y - th) * 0.50, MAT_TERRAIN);

  // Winding Alpine River Water Plane at y = 0.0
  let dWater = p.y;
  if (dWater < best.dist) {
    best = SceneHit(dWater, MAT_WATER);
  }

  // L0 Courtyard Pavilion (conservative AABB!)
  let dCourtBox = sdBox(p - vec3f(0.0, 14.4, 0.0), vec3f(9.0, 4.6, 8.6));
  if (dCourtBox < best.dist) {
    if (dCourtBox < 1.2) {
      best = nearer(best, sdCourtyard(p, breachOpen), bound);
    } else {
      best.dist = dCourtBox; *bound = true;
    }
  }

  // L1 Multi-Arch Stone Aqueduct (z = 52 m, conservative AABB!)
  let dAqBox = sdBox(p - vec3f(0.0, 16.5, 52.0), vec3f(124.0, 18.0, 3.6));
  if (dAqBox < best.dist) {
    if (dAqBox < 1.5) {
      best = nearer(best, sdAqueduct(p), bound);
    } else {
      best.dist = dAqBox; *bound = true;
    }
  }

  // L1 Cliffside Village Towers & Valley Monoliths (conservative group + per-tower AABBs!)
  let dVilBox = sdBox(p - vec3f(0.0, 22.0, 30.0), vec3f(62.0, 26.0, 68.0));
  if (dVilBox < best.dist) {
    if (dVilBox < 2.0) {
      best = nearer(best, sdWatchtower(p, vec3f( 28.0, 12.5,  22.0), 4.2, 13.5), bound);
      best = nearer(best, sdWatchtower(p, vec3f(-34.0,  9.0,  16.0), 4.8, 16.0), bound);
      best = nearer(best, sdWatchtower(p, vec3f( 46.0, 15.0,  76.0), 5.6, 14.0), bound);
      best = nearer(best, sdWatchtower(p, vec3f(-48.0, 14.0,  84.0), 5.0, 18.0), bound);
      best = nearer(best, sdWatchtower(p, vec3f( 36.0, 13.5, -28.0), 4.0, 12.0), bound);
      let dMono = sdBox(p - vec3f(-6.0, 11.0, 28.0), vec3f(1.3, 9.5, 1.3));
      best = nearer(best, SceneHit(dMono, MAT_STONE), bound);
    } else {
      best.dist = dVilBox; *bound = true;
    }
  }

  // L2/L3 Distant Hilltop Citadel at (42, 66, 310) (conservative AABB!)
  let dCitBox = sdBox(p - vec3f(42.0, 99.0, 310.0), vec3f(33.0, 35.0, 33.0));
  if (dCitBox < best.dist) {
    if (dCitBox < 2.5) {
      best = nearer(best, sdCitadel(p), bound);
    } else {
      best.dist = dCitBox; *bound = true;
    }
  }

  // Single unified dynamic 4 m breach carve for any blasted watchtower or aqueduct bridge (zero register bloat!)
  let extraBr = params.breachCenterRad;
  if (extraBr.w > 0.1 && best.mat != MAT_TERRAIN && best.mat != MAT_WATER) {
    best = applyExtraBreach(best, p, extraBr);
  }

  return best;
}

fn calcSceneNormal(p: vec3f, eps: f32, breachOpen: f32) -> vec3f {
  let e = vec2f(eps, -eps);
  let g = (
    e.xyy * sceneSdf(p + e.xyy, breachOpen).dist +
    e.yyx * sceneSdf(p + e.yyx, breachOpen).dist +
    e.yxy * sceneSdf(p + e.yxy, breachOpen).dist +
    e.xxx * sceneSdf(p + e.xxx, breachOpen).dist
  );
  let l2 = dot(g, g);
  return select(vec3f(0.0, 1.0, 0.0), g * inverseSqrt(max(l2, 1e-24)), l2 > 1e-20); // where faces cancel out
}

fn evalMaterialAlbedo(p: vec3f, n: vec3f, mat: u32) -> vec3f {
  if (mat == MAT_TERRAIN) {
    let snow = smoothstep(78.0, 125.0, p.y) * smoothstep(0.45, 0.80, n.y);
    let rock = smoothstep(0.84, 0.56, n.y) + smoothstep(42.0, 88.0, p.y) * 0.55;
    let grass = vec3f(0.24, 0.36, 0.16) * (0.88 + 0.24 * sin(p.x * 0.17) * cos(p.z * 0.15));
    let cliff = vec3f(0.36, 0.34, 0.31) * (0.85 + 0.18 * sin(p.y * 0.45 + p.x * 0.08));
    let snowCol = vec3f(0.84, 0.88, 0.93);
    let col = mix(grass, cliff, clamp(rock, 0.0, 1.0));
    return mix(col, snowCol, clamp(snow, 0.0, 1.0));
  }
  if (mat == MAT_STONE) {
    let brickPat = sin(p.x * 3.1) * sin(p.y * 4.7) * sin(p.z * 3.1);
    let mortar = smoothstep(0.88, 0.98, abs(sin(p.y * 3.8)));
    return vec3f(0.76, 0.70, 0.60) * (0.92 + 0.08 * brickPat) * (1.0 - 0.14 * mortar);
  }
  if (mat == MAT_FLOOR) {
    let tile = (sin(p.x * 2.2) * sin(p.z * 2.2));
    let checkMask = select(0.92, 1.06, (tile > 0.0));
    return vec3f(0.74, 0.58, 0.40) * checkMask;
  }
  if (mat == MAT_BANNER_RED) {
    let stripe = smoothstep(0.65, 0.85, abs(sin(p.y * 2.2)));
    return mix(vec3f(0.86, 0.14, 0.10), vec3f(0.94, 0.72, 0.18), stripe * 0.35);
  }
  if (mat == MAT_BANNER_BLUE) {
    let gold = smoothstep(0.70, 0.90, abs(sin(p.y * 2.8)));
    return mix(vec3f(0.11, 0.34, 0.82), vec3f(0.95, 0.76, 0.20), gold * 0.4);
  }
  if (mat == MAT_ROOF) {
    let rib = 0.90 + 0.10 * sin(p.x * 4.0 + p.z * 4.0);
    return vec3f(0.68, 0.26, 0.16) * rib;
  }
  if (mat == MAT_TIMBER) {
    let grain = 0.92 + 0.08 * sin(p.x * 2.4 + p.z * 1.2);
    return vec3f(0.42, 0.27, 0.15) * grain;
  }
  if (mat == MAT_WATER) {
    return vec3f(0.10, 0.34, 0.42);
  }
  if (mat == MAT_CITADEL) {
    return vec3f(0.82, 0.78, 0.70) * (0.93 + 0.07 * sin(p.y * 0.9));
  }
  if (mat == MAT_CLOUD) {
    return vec3f(0.94, 0.95, 0.97);
  }
  return vec3f(0.6);
}

// Physical Sun & Sky Radiance (identical across Primary, Clipmap Sky Escape & 256-spp GT!)
fn evalSkyRadiance(rd: vec3f, sunDir: vec3f, includeSunDisk: bool) -> vec3f {
  let y = max(rd.y, 0.0);
  let horizon = vec3f(0.68, 0.80, 0.94);
  let zenith  = vec3f(0.16, 0.38, 0.78);
  var sky = mix(horizon, zenith, pow(y, 0.55));
  // Ground bounce tint below horizon
  if (rd.y < 0.0) {
    sky = mix(horizon * 0.65, vec3f(0.24, 0.26, 0.22), clamp(-rd.y * 3.0, 0.0, 1.0));
  }
  let sunCos = max(dot(rd, sunDir), 0.0);
  // Warm Mie horizon glow around sun
  sky += vec3f(1.0, 0.72, 0.42) * pow(sunCos, 8.0) * 0.42;
  if (includeSunDisk) {
    sky += vec3f(12.0, 9.5, 6.8) * smoothstep(0.9985, 0.9996, sunCos);
  }
  return sky;
}

const SUN_RADIANCE: vec3f = vec3f(5.8, 5.0, 3.9);

// Volumetric Cloud Raymarch along sky ray (used for primary sky & aerial beauty)
fn marchSkyClouds(ro: vec3f, rd: vec3f, maxDist: f32, sunDir: vec3f, cloudTime: f32) -> vec4f {
  if (rd.y < 0.025) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let tEnter = max(0.0, (132.0 - ro.y) / rd.y);
  let tExit  = min(maxDist, (190.0 - ro.y) / rd.y);
  if (tExit <= tEnter || tEnter > 1400.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }

  let steps = 10;
  let dt = (tExit - tEnter) / f32(steps);
  let sunCos = dot(rd, sunDir);
  let hg = 0.5 + 0.55 * pow(max(sunCos, 0.0), 4.0);
  var accum = vec3f(0.0);
  var trans = 1.0;

  for (var i = 0; i < steps; i++) {
    let t = tEnter + (f32(i) + 0.5) * dt;
    let p = ro + rd * t;
    let d = evalCloudDensity(p, cloudTime);
    if (d > 0.01) {
      let dSun = evalCloudDensity(p + sunDir * 14.0, cloudTime);
      let lightTrans = exp(-dSun * 2.4);
      let col = SUN_RADIANCE * 0.45 * lightTrans * hg + vec3f(0.32, 0.42, 0.58) * (0.55 + 0.45 * (p.y - 132.0) / 56.0);
      let alpha = 1.0 - exp(-d * dt * 0.042);
      accum += trans * col * alpha;
      trans *= (1.0 - alpha);
      if (trans < 0.04) { break; }
    }
  }
  return vec4f(accum, trans);
}

// Fast Analytic Raymarcher (used identically by Primary Ray & 256-spp GT!)
struct RayResult {
  hit: bool,
  t: f32,
  mat: u32,
};

fn marchSceneAnalytic(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32, breachOpen: f32, maxSteps: i32) -> RayResult {
  var t = tMin;
  for (var i = 0; i < maxSteps; i++) {
    let p = ro + rd * t;
    // Fast sky escape if ray is well above mountains and ascending
    if (p.y > 210.0 && rd.y > 0.0) {
      return RayResult(false, tMax, MAT_SKY);
    }
    let h = sceneSdf(p, breachOpen);
    let tol = max(0.004, t * 0.00085);
    if (h.dist < tol) {
      return RayResult(true, t, h.mat);
    }
    t += max(h.dist, tol * 1.15);
    if (t >= tMax) { break; }
  }
  return RayResult(false, tMax, MAT_SKY);
}

// What a camera ray sees (used by the picture and the reference alike). The march stops anywhere inside
// its tolerance, which put terraces into the sun shadow and let rays that only graze an edge count as hits.
// So: step onto the surface itself, and if there is none, carry on past the edge.
fn seeScene(ro: vec3f, rd: vec3f, breachOpen: f32) -> RayResult {
  var t0 = 0.05;
  var res = RayResult(false, 1100.0, MAT_SKY);
  for (var k = 0; k < 3; k++) {
    res = marchSceneAnalytic(ro, rd, t0, 1100.0, breachOpen, 145);
    if (!res.hit) { return res; }
    let tol = max(0.004, res.t * 0.00085);
    var t = res.t;
    var d = 0.0;
    for (var i = 0; i < 4; i++) { d = sceneSdf(ro + rd * t, breachOpen).dist; t += d; }
    if (d < tol * 0.1) { res.t = t; return res; }
    t0 = t + tol * 2.0;
  }
  return res;
}

// Analytic sun shadow (the picture and the reference use the same one). The edge is about half a degree wide, like
// the real sun's; it used to be about 7 degrees and one-sided, which took sunlight away wherever something was near.
fn marchSunShadowAnalytic(ro: vec3f, sunDir: vec3f, breachOpen: f32, cloudTime: f32) -> f32 {
  var t = 0.05;
  var vis = 1.0;
  for (var i = 0; i < 48; i++) {
    let p = ro + sunDir * t;
    if (p.y > 205.0) { break; }
    var bound = false;
    let h = sceneSdfBound(p, breachOpen, &bound).dist;
    if (h < 0.004) { return 0.0; }
    if (!bound) { vis = min(vis, clamp(100.0 * h / t, 0.0, 1.0)); } // a bounding box casts no shadow
    t += clamp(h, 0.025, 16.0);
    if (t > 460.0) { break; }
  }
  return vis * evalCloudShadow(ro, sunDir, cloudTime);
}

// ============================================================ Cascade Containment & Border Blend Helpers
fn pointCascadeInfo(p: vec3f, minCasc: u32, maxCasc: u32) -> vec2f {
  // Returns (cascadeIdx as f32, borderBlendToNext in [0..1])
  for (var c = minCasc; c <= maxCasc; c++) {
    let origVox = vec3f(params.cascOrigin[c].xyz * 4);
    let rel = (p * params.cascInvVox[c].xyz) - origVox;
    let margin = vec3f(3.0, 2.0, 3.0);
    let hi = vec3f(f32(DIM_X), f32(DIM_Y), f32(DIM_Z)) - margin;
    if (all(rel >= margin) && all(rel <= hi)) {
      if (c == maxCasc) {
        return vec2f(f32(c), 0.0);
      }
      // Blend into the next cascade over the outer 8 voxels (2 in height: the grid is only 48 high, and a wider
      // blend put floors and ceilings on the next cascade's four times larger cells)
      let distLo = min(min(rel.x - margin.x, rel.z - margin.z), (rel.y - margin.y) * 4.0);
      let distHi = min(min(hi.x - rel.x, hi.z - rel.z), (hi.y - rel.y) * 4.0);
      let minDist = min(distLo, distHi);
      let blend = 1.0 - smoothstep(0.0, 8.0, minDist);
      return vec2f(f32(c), blend);
    }
  }
  return vec2f(f32(maxCasc + 1u), 0.0);
}
`;

// ============================================================ 1. Toroidal Slab Occupancy Voxelizer
// Dispatches 1 workgroup (4x4x4 = 64 threads) per newly exposed brick across ALL 4 cascades!
export const SHADER_TOROIDAL_SLAB_OCC = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> slabJobs: array<SlabJob>;
@group(0) @binding(2) var<storage, read_write> occBricks: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> surfCells: array<vec2u>;

var<workgroup> wgMaskLo: atomic<u32>;
var<workgroup> wgMaskHi: atomic<u32>;
var<workgroup> wgCellAlbedoR: array<atomic<u32>, 8>;
var<workgroup> wgCellAlbedoG: array<atomic<u32>, 8>;
var<workgroup> wgCellAlbedoB: array<atomic<u32>, 8>;
var<workgroup> wgCellCount:   array<atomic<u32>, 8>;
var<workgroup> wgCellNormX:   array<atomic<i32>, 8>;
var<workgroup> wgCellNormY:   array<atomic<i32>, 8>;
var<workgroup> wgCellNormZ:   array<atomic<i32>, 8>;
var<workgroup> wgCellMat:     array<atomic<u32>, 8>;

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wgId: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32
) {
  let linearBrick = wgId.x;
  let totalBricks = params.misc1.y;
  if (linearBrick >= totalBricks) { return; }

  // Find owning SlabJob
  let numJobs = params.misc1.x;
  var jobIdx = 0u;
  for (var j = 0u; j < numJobs; j++) {
    let off = slabJobs[j].sizeAndOff.w;
    let cnt = slabJobs[j].sizeAndOff.x * slabJobs[j].sizeAndOff.y * slabJobs[j].sizeAndOff.z;
    if (linearBrick >= off && linearBrick < off + cnt) {
      jobIdx = j;
      break;
    }
  }
  let job = slabJobs[jobIdx];
  let localB = linearBrick - job.sizeAndOff.w;
  let sx = job.sizeAndOff.x;
  let sz = job.sizeAndOff.z;
  let lbX = i32(localB % sx);
  let lbZ = i32((localB / sx) % sz);
  let lbY = i32(localB / (sx * sz));

  let bx = job.originAndCasc.x + lbX;
  let by = job.originAndCasc.y + lbY;
  let bz = job.originAndCasc.z + lbZ;
  let casc = u32(job.originAndCasc.w);

  if (lidx == 0u) {
    atomicStore(&wgMaskLo, 0u);
    atomicStore(&wgMaskHi, 0u);
  }
  if (lidx < 8u) {
    atomicStore(&wgCellAlbedoR[lidx], 0u);
    atomicStore(&wgCellAlbedoG[lidx], 0u);
    atomicStore(&wgCellAlbedoB[lidx], 0u);
    atomicStore(&wgCellCount[lidx], 0u);
    atomicStore(&wgCellNormX[lidx], 0);
    atomicStore(&wgCellNormY[lidx], 0);
    atomicStore(&wgCellNormZ[lidx], 0);
    atomicStore(&wgCellMat[lidx], 0u);
  }
  workgroupBarrier();

  let vx = bx * 4 + i32(lid.x);
  let vy = by * 4 + i32(lid.y);
  let vz = bz * 4 + i32(lid.z);
  let vSize = params.cascVoxSize[casc].xyz;
  let pWorld = (vec3f(f32(vx), f32(vy), f32(vz)) + vec3f(0.5)) * vSize;

  let breachOpen = params.sunDirBreach.w;
  let cloudTime = params.camPosTime.w;
  let halfDiag = length(vSize) * 0.56;

  let hit = sceneSdf(pWorld, breachOpen);
  // Undo the 0.50 conservative raymarch Lipschitz scale on MAT_TERRAIN so L1/L2/L3 terrain is never bloated 2x upward!
  let effDist = select(hit.dist, hit.dist * 2.0, (hit.mat == MAT_TERRAIN));
  // Tight surface fit: preserve thin banners in L0 (0.55*halfDiag), stay strictly tight on coarse L1..L3 (0.25*halfDiag)
  let occThresh = select(halfDiag * 0.25, halfDiag * 0.55, (casc == 0u));
  var occupied = (effDist <= occThresh);
  var isShell = (effDist >= -halfDiag * 1.15 && effDist <= occThresh);
  var matId = hit.mat;

  // In L2/L3, also voxelize the drifting cumulus cloud deck directly into the 64-bit clipmap!
  if (!occupied && casc >= 2u && pWorld.y > 131.0 && pWorld.y < 190.0) {
    let cd = evalCloudDensity(pWorld, cloudTime);
    if (cd > 0.22) {
      occupied = true;
      isShell = true;
      matId = MAT_CLOUD;
    }
  }

  if (occupied) {
    let bitIdx = lid.x | (lid.y << 2u) | (lid.z << 4u);
    if (bitIdx < 32u) {
      atomicOr(&wgMaskLo, 1u << bitIdx);
    } else {
      atomicOr(&wgMaskHi, 1u << (bitIdx - 32u));
    }

    // Accumulate surface albedo & normal ONLY from surface-shell voxels so normals/albedos are never polluted by deep interior!
    if (isShell) {
      let subIdx = (lid.x >> 1u) | ((lid.z >> 1u) << 1u) | ((lid.y >> 1u) << 2u);
      var n = vec3f(0.0, 1.0, 0.0);
      if (matId != MAT_CLOUD) {
        n = calcSceneNormal(pWorld, max(0.03, vSize.x * 0.30), breachOpen);
      }
      let alb = evalMaterialAlbedo(pWorld, n, matId);
      atomicAdd(&wgCellAlbedoR[subIdx], u32(clamp(alb.r * 255.0, 0.0, 255.0)));
      atomicAdd(&wgCellAlbedoG[subIdx], u32(clamp(alb.g * 255.0, 0.0, 255.0)));
      atomicAdd(&wgCellAlbedoB[subIdx], u32(clamp(alb.b * 255.0, 0.0, 255.0)));
      atomicAdd(&wgCellCount[subIdx], 1u);
      atomicAdd(&wgCellNormX[subIdx], i32(n.x * 256.0));
      atomicAdd(&wgCellNormY[subIdx], i32(n.y * 256.0));
      atomicAdd(&wgCellNormZ[subIdx], i32(n.z * 256.0));
      atomicMax(&wgCellMat[subIdx], matId);
    }
  }
  workgroupBarrier();

  if (lidx == 0u) {
    let bIdx = brickLinearIdx(casc, bx, by, bz);
    occBricks[bIdx] = vec2u(atomicLoad(&wgMaskLo), atomicLoad(&wgMaskHi));
  }

  if (lidx < 8u) {
    let cx = bx * 2 + i32(lidx & 1u);
    let cz = bz * 2 + i32((lidx >> 1u) & 1u);
    let cy = by * 2 + i32((lidx >> 2u) & 1u);
    let rIdx = radLinearIdx(casc, cx, cy, cz);
    let cnt = atomicLoad(&wgCellCount[lidx]);
    if (cnt == 0u) {
      surfCells[rIdx] = vec2u(0u, 0u);
    } else {
      let invC = 1.0 / (f32(cnt) * 255.0);
      let alb = vec3f(
        f32(atomicLoad(&wgCellAlbedoR[lidx])) * invC,
        f32(atomicLoad(&wgCellAlbedoG[lidx])) * invC,
        f32(atomicLoad(&wgCellAlbedoB[lidx])) * invC
      );
      let nRaw = vec3f(
        f32(atomicLoad(&wgCellNormX[lidx])),
        f32(atomicLoad(&wgCellNormY[lidx])),
        f32(atomicLoad(&wgCellNormZ[lidx]))
      );
      let n = select(vec3f(0.0, 1.0, 0.0), normalize(nRaw), (dot(nRaw, nRaw) > 1e-4));
      let mId = atomicLoad(&wgCellMat[lidx]);
      surfCells[rIdx] = vec2u(packRgba8(alb, mId), packOctNorm(n));
    }
  }
}
`;

// ============================================================ Shared 4-Cascade Bit-DDA Tracer
export const BIT_DDA_WGSL = /* wgsl */ `
// Set by the per-pixel gathers. Where two surfaces meet, a ray often starts inside a voxel of the other surface.
// Such a ray may walk up to 3 voxels to get out (finest cascade only: coarser voxels are as thick as the walls);
// if it does not get out it takes the brightest light stored on the way. Without this the corners go black.
var<private> mayLeaveSolid: bool = false;

fn readOccBrick(casc: u32, bx: i32, by: i32, bz: i32) -> vec2u {
  return occBricks[brickLinearIdx(casc, bx, by, bz)];
}

fn testOccBit(brick: vec2u, lx: u32, ly: u32, lz: u32) -> bool {
  let bitIdx = lx | (ly << 2u) | (lz << 4u);
  let word = select(brick.x, brick.y, (bitIdx >= 32u));
  return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

fn sampleDirectionalRadiance(casc: u32, vx: i32, vy: i32, vz: i32, viewDir: vec3f) -> vec3f {
  // viewDir points FROM hit voxel TOWARD ray origin (-rd)
  let rx = vx >> 1;
  let ry = vy >> 1;
  let rz = vz >> 1;
  let base = radLinearIdx(casc, rx, ry, rz) * 6u;

  let fx = select(1u, 0u, (viewDir.x >= 0.0));
  let fy = select(3u, 2u, (viewDir.y >= 0.0));
  let fz = select(5u, 4u, (viewDir.z >= 0.0));
  let w = viewDir * viewDir;
  let rxCol = unpackRgb9e5(radCache[base + fx]);
  let ryCol = unpackRgb9e5(radCache[base + fy]);
  let rzCol = unpackRgb9e5(radCache[base + fz]);
  // Mean over the directions that have a surface: a matte surface looks equally bright from every side it can be
  // seen from. Seen from behind, or almost edge-on, it fades to black.
  let lit = vec3f(vec3<bool>(any(rxCol > vec3f(0.0)), any(ryCol > vec3f(0.0)), any(rzCol > vec3f(0.0))));
  return (rxCol * w.x + ryCol * w.y + rzCol * w.z) / max(dot(w, lit), 0.04);
}

// Fast 4-Cascade Bit-DDA Shadow Ray (returns 0.0 if occluded, 1.0 if unoccluded)
fn traceShadowBitDDA(ro: vec3f, rd: vec3f, startCasc: u32, maxCasc: u32, maxDist: f32) -> f32 {
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invRd = 1.0 / safeRd;
  let stepSign = vec3i(
    select(-1, 1, (safeRd.x >= 0.0)),
    select(-1, 1, (safeRd.y >= 0.0)),
    select(-1, 1, (safeRd.z >= 0.0))
  );

  var t = 0.0;
  for (var c = startCasc; c <= maxCasc; c++) {
    let vSize = params.cascVoxSize[c].xyz;
    let invV = params.cascInvVox[c].xyz;
    let minV = params.cascOrigin[c].xyz * 4;
    let maxV = minV + vec3i(DIM_X, DIM_Y, DIM_Z);

    let pCur = ro + safeRd * t;
    let gPos = pCur * invV;
    var cell = vec3i(floor(gPos));
    if (any(cell < minV) || any(cell >= maxV)) {
      continue;
    }

    let tDelta = abs(vSize * invRd);
    let nextBound = (vec3f(cell) + vec3f(select(0.0, 1.0, (safeRd.x >= 0.0)), select(0.0, 1.0, (safeRd.y >= 0.0)), select(0.0, 1.0, (safeRd.z >= 0.0)))) * vSize;
    var tMax = (nextBound - ro) * invRd;

    var curBrickCoord = vec3i(-999999);
    var curBrick = vec2u(0u, 0u);
    let maxSteps = select(36, 48, (c == startCasc));

    for (var s = 0; s < maxSteps; s++) {
      if (any(cell < minV) || any(cell >= maxV)) { break; }
      // Stop opaque shadow test below semi-transparent cloud deck (y=131m) so evalCloudShadow isn't double-counted!
      if (c >= 2u && (f32(cell.y) * vSize.y) >= 129.0) { return 1.0; }
      let bc = vec3i(cell.x >> 2, cell.y >> 2, cell.z >> 2);
      if (any(bc != curBrickCoord)) {
        curBrickCoord = bc;
        curBrick = readOccBrick(c, bc.x, bc.y, bc.z);
      }

      // 2-Level 4x4x4 Empty Brick Skip!
      if (curBrick.x == 0u && curBrick.y == 0u) {
        let bEdge = vec3f(
          select(f32(bc.x * 4), f32((bc.x + 1) * 4), (stepSign.x > 0)),
          select(f32(bc.y * 4), f32((bc.y + 1) * 4), (stepSign.y > 0)),
          select(f32(bc.z * 4), f32((bc.z + 1) * 4), (stepSign.z > 0))
        ) * vSize;
        let bt = (bEdge - ro) * invRd;
        let tSkip = min(bt.x, min(bt.y, bt.z));
        let nudge = max(1e-4, vSize.x * 0.002);
        t = max(t + nudge, tSkip + nudge);
        if (t >= maxDist) { return 1.0; }
        let pSkip = ro + safeRd * t;
        cell = vec3i(floor(pSkip * invV));
        let nb2 = (vec3f(cell) + vec3f(select(0.0, 1.0, (safeRd.x >= 0.0)), select(0.0, 1.0, (safeRd.y >= 0.0)), select(0.0, 1.0, (safeRd.z >= 0.0)))) * vSize;
        tMax = (nb2 - ro) * invRd;
        continue;
      }

      if (testOccBit(curBrick, u32(cell.x & 3), u32(cell.y & 3), u32(cell.z & 3))) {
        return 0.0;
      }

      if (tMax.x < tMax.y && tMax.x < tMax.z) {
        t = tMax.x;
        tMax.x += tDelta.x;
        cell.x += stepSign.x;
      } else if (tMax.y < tMax.z) {
        t = tMax.y;
        tMax.y += tDelta.y;
        cell.y += stepSign.y;
      } else {
        t = tMax.z;
        tMax.z += tDelta.z;
        cell.z += stepSign.z;
      }
      if (t >= maxDist) { return 1.0; }
    }
    t += vSize.x * 0.35;
  }
  return 1.0;
}

struct GiTraceHit {
  radiance: vec3f,
  hit: bool,
  hitCasc: u32,
  t: f32,
};

// Full 4-Cascade Seamless Bit-DDA GI Ray (L0 -> L1 -> L2 -> L3 -> Sky/Cloud Dome!)
fn traceGiBitDDA(ro: vec3f, rd: vec3f, startCasc: u32, maxCasc: u32, sunDir: vec3f) -> GiTraceHit {
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invRd = 1.0 / safeRd;
  let stepSign = vec3i(
    select(-1, 1, (safeRd.x >= 0.0)),
    select(-1, 1, (safeRd.y >= 0.0)),
    select(-1, 1, (safeRd.z >= 0.0))
  );

  var t = 0.0;
  if (mayLeaveSolid && startCasc == 0u) {
    let vSize = params.cascVoxSize[0].xyz;
    let minV = params.cascOrigin[0].xyz * 4;
    let maxV = minV + vec3i(DIM_X, DIM_Y, DIM_Z);
    var cell = vec3i(floor(ro * params.cascInvVox[0].xyz));
    var tMax = ((vec3f(cell) + vec3f(stepSign > vec3i(0))) * vSize - ro) * invRd;
    let tDelta = abs(vSize * invRd);
    var startRad = vec3f(0.0);
    for (var s = 0; s < 10; s++) {
      if (any(cell < minV) || any(cell >= maxV)) { break; }
      let brick = readOccBrick(0u, cell.x >> 2u, cell.y >> 2u, cell.z >> 2u);
      if (!testOccBit(brick, u32(cell.x & 3), u32(cell.y & 3), u32(cell.z & 3))) { break; }
      startRad = max(startRad, sampleDirectionalRadiance(0u, cell.x, cell.y, cell.z, -safeRd));
      if (t >= vSize.x * 3.0) { return GiTraceHit(startRad, true, 0u, t); }
      if (tMax.x < tMax.y && tMax.x < tMax.z) { t = tMax.x; tMax.x += tDelta.x; cell.x += stepSign.x; }
      else if (tMax.y < tMax.z) { t = tMax.y; tMax.y += tDelta.y; cell.y += stepSign.y; }
      else { t = tMax.z; tMax.z += tDelta.z; cell.z += stepSign.z; }
    }
    if (t > 0.0) { t += vSize.x * 0.002; }
  }
  for (var c = startCasc; c <= maxCasc; c++) {
    let vSize = params.cascVoxSize[c].xyz;
    let invV = params.cascInvVox[c].xyz;
    let minV = params.cascOrigin[c].xyz * 4;
    let maxV = minV + vec3i(DIM_X, DIM_Y, DIM_Z);

    let pCur = ro + safeRd * t;
    var cell = vec3i(floor(pCur * invV));
    if (any(cell < minV) || any(cell >= maxV)) {
      continue;
    }

    let tDelta = abs(vSize * invRd);
    let nextBound = (vec3f(cell) + vec3f(select(0.0, 1.0, (safeRd.x >= 0.0)), select(0.0, 1.0, (safeRd.y >= 0.0)), select(0.0, 1.0, (safeRd.z >= 0.0)))) * vSize;
    var tMax = (nextBound - ro) * invRd;

    var curBrickCoord = vec3i(-999999);
    var curBrick = vec2u(0u, 0u);
    let maxSteps = select(34, 48, (c == startCasc));

    for (var s = 0; s < maxSteps; s++) {
      if (any(cell < minV) || any(cell >= maxV)) { break; }
      let bc = vec3i(cell.x >> 2, cell.y >> 2, cell.z >> 2);
      if (any(bc != curBrickCoord)) {
        curBrickCoord = bc;
        curBrick = readOccBrick(c, bc.x, bc.y, bc.z);
      }

      // 2-Level Empty 4x4x4 Brick Skip
      if (curBrick.x == 0u && curBrick.y == 0u) {
        let bEdge = vec3f(
          select(f32(bc.x * 4), f32((bc.x + 1) * 4), (stepSign.x > 0)),
          select(f32(bc.y * 4), f32((bc.y + 1) * 4), (stepSign.y > 0)),
          select(f32(bc.z * 4), f32((bc.z + 1) * 4), (stepSign.z > 0))
        ) * vSize;
        let bt = (bEdge - ro) * invRd;
        let tSkip = min(bt.x, min(bt.y, bt.z));
        let nudge = max(1e-4, vSize.x * 0.002);
        t = max(t + nudge, tSkip + nudge);
        let pSkip = ro + safeRd * t;
        cell = vec3i(floor(pSkip * invV));
        let nb2 = (vec3f(cell) + vec3f(select(0.0, 1.0, (safeRd.x >= 0.0)), select(0.0, 1.0, (safeRd.y >= 0.0)), select(0.0, 1.0, (safeRd.z >= 0.0)))) * vSize;
        tMax = (nb2 - ro) * invRd;
        continue;
      }

      if (testOccBit(curBrick, u32(cell.x & 3), u32(cell.y & 3), u32(cell.z & 3))) {
        let rad = sampleDirectionalRadiance(c, cell.x, cell.y, cell.z, -safeRd);
        return GiTraceHit(rad, true, c, t);
      }

      if (tMax.x < tMax.y && tMax.x < tMax.z) {
        t = tMax.x;
        tMax.x += tDelta.x;
        cell.x += stepSign.x;
      } else if (tMax.y < tMax.z) {
        t = tMax.y;
        tMax.y += tDelta.y;
        cell.y += stepSign.y;
      } else {
        t = tMax.z;
        tMax.z += tDelta.z;
        cell.z += stepSign.z;
      }
    }
    // Seamless cascade handoff margin into c+1
    t += vSize.x * 0.25;
  }

  // Escaped all active cascades -> evaluate physical sky dome!
  return GiTraceHit(evalSkyRadiance(safeRd, sunDir, false), false, maxCasc + 1u, 1000.0);
}
`;

// ============================================================ 2. Toroidal Slab Radiance Injection & Multi-Bounce
// Dispatches 1 workgroup (8 threads = 2x2x2 radiance cells) per newly exposed brick!
export const SHADER_TOROIDAL_SLAB_RELIGHT = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> slabJobs: array<SlabJob>;
@group(0) @binding(2) var<storage, read> occBricks: array<vec2u>;
@group(0) @binding(3) var<storage, read> surfCells: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> radCache: array<u32>;

${BIT_DDA_WGSL}

// Directions +x -x +y -y +z -z in which some solid voxel of the 2x2x2 cell at v has air next to it
fn openFaces(casc: u32, v: vec3i) -> u32 {
  var solid: array<bool, 64>; // the 4x4x4 voxels around and including the cell
  for (var i = 0; i < 64; i++) {
    let o = vec3i(i & 3, (i >> 2u) & 3, i >> 4u);
    if (dot(vec3i(o == vec3i(0)) + vec3i(o == vec3i(3)), vec3i(1)) > 1) { continue; } // edges and corners are not needed
    let p = v + o - vec3i(1);
    solid[i] = testOccBit(readOccBrick(casc, p.x >> 2u, p.y >> 2u, p.z >> 2u), u32(p.x & 3), u32(p.y & 3), u32(p.z & 3));
  }
  var faces = 0u;
  for (var k = 0; k < 8; k++) {
    let i = 21 + (k & 1) + ((k >> 1u) & 1) * 4 + (k >> 2u) * 16;
    if (!solid[i]) { continue; }
    faces |= select(0u, 1u, !solid[i + 1]) | select(0u, 2u, !solid[i - 1]) | select(0u, 4u, !solid[i + 4])
      | select(0u, 8u, !solid[i - 4]) | select(0u, 16u, !solid[i + 16]) | select(0u, 32u, !solid[i - 16]);
  }
  return faces;
}

// Light arriving at a cell's surface with normal n, as outgoing light for albedo 1
fn cellLight(cellCenter: vec3f, n: vec3f, bias: f32, casc: u32, maxC: u32, sunDir: vec3f, cloudTime: f32) -> vec3f {
  let ndl = max(dot(n, sunDir), 0.0);
  var sunVis = 0.0;
  if (ndl > 0.001) {
    sunVis = traceShadowBitDDA(cellCenter + n * bias + sunDir * (bias * 0.30), sunDir, casc, maxC, 460.0) * evalCloudShadow(cellCenter, sunDir, cloudTime);
  }
  // Five cosine-distributed rays, different in every cell and the same each time the cell is lit
  let upOrigin = cellCenter + n * bias;
  let doBounce = (params.misc2.w != 0u);
  let ci = vec3i(floor(cellCenter * params.cascInvVox[casc].xyz * 0.5));
  var rng = hashU32((u32(ci.x) * 73856093u) ^ (u32(ci.y) * 19349663u) ^ (u32(ci.z) * 83492791u) ^ casc);
  let rot = rand01(&rng);
  var indirectSum = vec3f(0.0);
  for (var k = 0; k < 5; k++) {
    let d = cosineSampleHemisphere((f32(k) + rand01(&rng)) / 5.0, fract(rot + f32(k) * 0.61803398875), n);
    if (doBounce) {
      indirectSum += traceGiBitDDA(upOrigin, d, casc, maxC, sunDir).radiance;
    } else {
      let sv = traceShadowBitDDA(upOrigin, d, casc, maxC, 140.0);
      let clS = evalCloudShadow(upOrigin, d, cloudTime);
      indirectSum += evalSkyRadiance(d, sunDir, false) * sv * mix(0.65, 1.0, clS);
    }
  }
  // Physically exact diffuse outgoing radiance L_o = alb * (E_sun / PI + mean(L_i_hemisphere))
  return SUN_RADIANCE * ndl * sunVis * INV_PI + indirectSum * (1.0 / 5.0);
}

@compute @workgroup_size(8, 1, 1)
fn main(
  @builtin(workgroup_id) wgId: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let linearBrick = wgId.x;
  let totalBricks = params.misc1.y;
  if (linearBrick >= totalBricks) { return; }

  let numJobs = params.misc1.x;
  var jobIdx = 0u;
  for (var j = 0u; j < numJobs; j++) {
    let off = slabJobs[j].sizeAndOff.w;
    let cnt = slabJobs[j].sizeAndOff.x * slabJobs[j].sizeAndOff.y * slabJobs[j].sizeAndOff.z;
    if (linearBrick >= off && linearBrick < off + cnt) {
      jobIdx = j;
      break;
    }
  }
  let job = slabJobs[jobIdx];
  let localB = linearBrick - job.sizeAndOff.w;
  let sx = job.sizeAndOff.x;
  let sz = job.sizeAndOff.z;
  let lbX = i32(localB % sx);
  let lbZ = i32((localB / sx) % sz);
  let lbY = i32(localB / (sx * sz));

  let bx = job.originAndCasc.x + lbX;
  let by = job.originAndCasc.y + lbY;
  let bz = job.originAndCasc.z + lbZ;
  let casc = u32(job.originAndCasc.w);

  let sub = lid.x;
  let cx = bx * 2 + i32(sub & 1u);
  let cz = bz * 2 + i32((sub >> 1u) & 1u);
  let cy = by * 2 + i32((sub >> 2u) & 1u);
  let rIdx = radLinearIdx(casc, cx, cy, cz);
  let surf = surfCells[rIdx];
  let matId = (surf.x >> 24u) & 255u;

  let radBase = rIdx * 6u;
  if (matId == 0u) {
    for (var f = 0u; f < 6u; f++) {
      radCache[radBase + f] = 0u;
    }
    return;
  }

  let alb = unpackRgb8(surf.x);
  let n = unpackOctNorm(surf.y);
  let vSize = params.cascVoxSize[casc].xyz;
  let cellCenter = (vec3f(f32(cx), f32(cy), f32(cz)) + vec3f(0.5)) * (vSize * 2.0);
  let sunDir = params.sunDirBreach.xyz;
  let cloudTime = params.camPosTime.w;
  let maxC = params.misc0.z;

  // Special handling for L2/L3 volumetric cloud cells:
  // Store physically consistent directional sky-attenuated cloud radiance per face so bottom (-Y) & sides
  // match GT's cloud-darkened sky (evalSkyRadiance * mix(0.65, 1.0, clS)) instead of over-brightening L0..L2!
  if (matId == MAT_CLOUD) {
    var cFaceDirs = array<vec3f, 6>(
      vec3f( 1.0,  0.0,  0.0),
      vec3f(-1.0,  0.0,  0.0),
      vec3f( 0.0,  1.0,  0.0),
      vec3f( 0.0, -1.0,  0.0),
      vec3f( 0.0,  0.0,  1.0),
      vec3f( 0.0,  0.0, -1.0)
    );
    for (var f = 0u; f < 6u; f++) {
      var cRad = vec3f(0.0);
      if (f == 2u) {
        // +Y sunlit cloud top (only visible from above the cloud deck y > 190 m)
        let hFrac = clamp((cellCenter.y - 132.0) / 56.0, 0.0, 1.0);
        cRad = (SUN_RADIANCE * 0.14 * (0.40 + 0.60 * hFrac) + vec3f(0.24, 0.36, 0.56)) * alb;
      } else {
        // Ray hitting face f with outward normal cFaceDirs[f] travels along rayDir = -cFaceDirs[f]
        let rayDir = select(
          normalize(vec3f(-cFaceDirs[f].x, 0.38, -cFaceDirs[f].z)),
          normalize(vec3f(sunDir.x * 0.32, 0.88, sunDir.z * 0.32)),
          (f == 3u)
        );
        let clS = evalCloudShadow(vec3f(cellCenter.x, 120.0, cellCenter.z), rayDir, cloudTime);
        cRad = evalSkyRadiance(rayDir, sunDir, false) * mix(0.68, 1.0, clS);
      }
      radCache[radBase + f] = packRgb9e5(cRad);
    }
    return;
  }

  // Cascade-aware bias: L0 clears 2x2x2 surface cell without punching through 0.76m walls; L1..L3 clears sloped terrain cleanly!
  let bias = max(vSize.x, vSize.y) * select(2.05, 1.65, (casc == 0u));
  var faceDirs = array<vec3f, 6>(
    vec3f( 1.0,  0.0,  0.0),
    vec3f(-1.0,  0.0,  0.0),
    vec3f( 0.0,  1.0,  0.0),
    vec3f( 0.0, -1.0,  0.0),
    vec3f( 0.0,  0.0,  1.0),
    vec3f( 0.0,  0.0, -1.0)
  );
  // A cell can hold several surfaces (both sides of a wall, a roof and the ceiling under it). The mean normal
  // lights the directions it faces; every other direction in which the cell is open
  // to air is lit on its own.
  let open = openFaces(casc, vec3i(cx, cy, cz) * 2);
  let meanLight = alb * cellLight(cellCenter, n, bias, casc, maxC, sunDir, cloudTime);
  for (var f = 0u; f < 6u; f++) {
    var L = vec3f(0.0);
    if (((open >> f) & 1u) == 0u) { L = vec3f(0.0); }
    else if (dot(n, faceDirs[f]) > 0.1) { L = meanLight; }
    else { L = alb * cellLight(cellCenter, faceDirs[f], bias, casc, maxC, sunDir, cloudTime); }
    radCache[radBase + f] = packRgb9e5(L);
  }
}
`;

// ============================================================ 3. Primary Analytic Scene + Sky + Clouds
export const SHADER_PRIMARY_RAY = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var gAlbedoTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var gNormDepthTex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var directTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.screenSplit.x);
  let h = u32(params.screenSplit.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanFov = params.camFwdFov.w;
  let aspect = params.camRightAspect.w;
  let ro = params.camPosTime.xyz;
  let rd = normalize(
    params.camFwdFov.xyz +
    params.camRightAspect.xyz * (ndc.x * tanFov * aspect) +
    params.camUpExpo.xyz * (ndc.y * tanFov)
  );

  let sunDir = params.sunDirBreach.xyz;
  let breachOpen = params.sunDirBreach.w;
  let cloudTime = params.camPosTime.w;

  let res = seeScene(ro, rd, breachOpen);
  if (!res.hit) {
    let sky = evalSkyRadiance(rd, sunDir, true);
    let cl = marchSkyClouds(ro, rd, 1300.0, sunDir, cloudTime);
    let col = sky * cl.a + cl.rgb;
    textureStore(gAlbedoTex, gid.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(gNormDepthTex, gid.xy, vec4f(0.0, 1.0, 0.0, -1.0));
    textureStore(directTex, gid.xy, vec4f(col, 1.0));
    return;
  }

  let hitPos = ro + rd * res.t;
  let eps = max(0.002, res.t * 0.0004); // well under a pixel, so corners keep their faces
  var n = calcSceneNormal(hitPos, eps, breachOpen);
  if (res.mat == MAT_WATER) {
    let rip = sin(hitPos.x * 1.4 + cloudTime * 2.2) * cos(hitPos.z * 1.6 - cloudTime * 1.8) * 0.025;
    n = normalize(vec3f(rip, 1.0, -rip * 0.8));
  }

  let alb = evalMaterialAlbedo(hitPos, n, res.mat);
  let ndl = max(dot(n, sunDir), 0.0);
  var sunVis = 0.0;
  if (ndl > 0.001) {
    sunVis = marchSunShadowAnalytic(hitPos + n * max(0.04, res.t * 0.0015), sunDir, breachOpen, cloudTime);
  }

  var directCol = alb * INV_PI * SUN_RADIANCE * ndl * sunVis;

  // Water Fresnel reflection + sun glints
  if (res.mat == MAT_WATER) {
    let refl = reflect(rd, n);
    let fres = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    let skyR = evalSkyRadiance(refl, sunDir, false);
    let spec = pow(max(dot(refl, sunDir), 0.0), 96.0) * sunVis * 2.2;
    directCol = mix(directCol, skyR, fres * 0.72) + vec3f(1.0, 0.92, 0.76) * spec;
  }

  // Store albedo (.a < 0.5 indicates valid surface hit), exact world normal + linear depth t
  textureStore(gAlbedoTex, gid.xy, vec4f(alb, 0.0));
  textureStore(gNormDepthTex, gid.xy, vec4f(n, res.t));
  textureStore(directTex, gid.xy, vec4f(directCol, 1.0));
}
`;

// ============================================================ 4. 4-Cascade Bit-DDA Indirect GI Trace (8 rays/px)
export const SHADER_GI_TRACE = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> occBricks: array<vec2u>;
@group(0) @binding(2) var<storage, read> radCache: array<u32>;
@group(0) @binding(3) var gAlbedoTex: texture_2d<f32>;
@group(0) @binding(4) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(5) var giOutTex: texture_storage_2d<rgba16float, write>;

${BIT_DDA_WGSL}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.screenSplit.x);
  let h = u32(params.screenSplit.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let nd = textureLoad(gNormDepthTex, vec2i(gid.xy), 0);
  if (nd.w < 0.0) {
    textureStore(giOutTex, gid.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanFov = params.camFwdFov.w;
  let aspect = params.camRightAspect.w;
  let roCam = params.camPosTime.xyz;
  let viewRd = normalize(
    params.camFwdFov.xyz +
    params.camRightAspect.xyz * (ndc.x * tanFov * aspect) +
    params.camUpExpo.xyz * (ndc.y * tanFov)
  );

  let hitPos = roCam + viewRd * nd.w;
  let n = normalize(nd.xyz);
  let sunDir = params.sunDirBreach.xyz;
  let minC = params.misc0.y;
  let maxC = params.misc0.z;

  let cInfo = pointCascadeInfo(hitPos, minC, maxC);
  let baseCasc = u32(cInfo.x);
  let borderBlend = cInfo.y;

  // Outside all active cascades (e.g. single_grid_fine past 16 m!) -> blind, unoccluded sky fallback!
  if (baseCasc > maxC) {
    let skyFallback = evalSkyRadiance(normalize(vec3f(n.x * 0.5, max(0.18, n.y * 0.75 + 0.25), n.z * 0.5)), sunDir, false);
    textureStore(giOutTex, gid.xy, vec4f(skyFallback, 1.0));
    return;
  }

  // Stratified 8-ray cosine-weighted hemisphere gather through 4-cascade toroidal bit-DDA!
  var rng = hashU32(gid.x * 1973u + gid.y * 9277u + params.misc0.x * 26699u + 1337u);
  let rotOffset = rand01(&rng);

  var irrSum = vec3f(0.0);
  let numRays = 8;
  mayLeaveSolid = true;
  for (var r = 0; r < numRays; r++) {
    // Stratified R2 / Hammersley-like sequence with per-pixel rotation
    let u1 = (f32(r) + rand01(&rng)) * (1.0 / f32(numRays));
    let u2 = fract(rotOffset + f32(r) * 0.61803398875 + rand01(&rng) * 0.125);
    let dir = cosineSampleHemisphere(u1, u2, n);

    // Smooth border-skirt stochastic cascade blend eliminates L0->L1 and L1->L2 popping/seams!
    var rayCasc = baseCasc;
    if (borderBlend > 0.001 && baseCasc < maxC) {
      let bProb = (f32(r) + 0.5) * (1.0 / f32(numRays));
      if (bProb < borderBlend) {
        rayCasc = baseCasc + 1u;
      }
    }

    let vSz = params.cascVoxSize[rayCasc].xyz;
    let biasMult = select(1.48, 1.28, (rayCasc == 0u));
    let bias = max(vSz.x, vSz.y) * biasMult;
    let rayStart = hitPos + n * bias + dir * (bias * 0.25);

    let gh = traceGiBitDDA(rayStart, dir, rayCasc, maxC, sunDir);
    irrSum += gh.radiance;
  }

  // Cosine-weighted hemisphere estimator: E(p) = PI * mean(L_i) -> outgoing L_o = (albedo/PI) * E(p) = albedo * mean(L_i)!
  // So storing mean(L_i) directly lets composite multiply by albedo cleanly!
  let giMean = irrSum * (1.0 / f32(numRays));
  // Encode smooth blended cascade ID in .a for Cascade ID Overlay & seam diagnostics
  let cascVisNorm = clamp((f32(baseCasc) + borderBlend) * 0.25, 0.0, 1.0);
  textureStore(giOutTex, gid.xy, vec4f(giMean, cascVisNorm));
}
`;

// ============================================================ 5. Edge-Aware À-Trous GI Filter (2 Passes)
export const SHADER_GI_ATROUS = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var giInTex: texture_2d<f32>;
@group(0) @binding(2) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(3) var gAlbedoTex: texture_2d<f32>;
@group(0) @binding(4) var giOutTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = i32(params.screenSplit.x);
  let h = i32(params.screenSplit.y);
  let p = vec2i(gid.xy);
  if (p.x >= w || p.y >= h) { return; }

  let centerNd = textureLoad(gNormDepthTex, p, 0);
  let centerGi = textureLoad(giInTex, p, 0);
  if (centerNd.w < 0.0) {
    textureStore(giOutTex, gid.xy, centerGi);
    return;
  }

  let stepSz = i32(max(1u, params.misc1.z));
  let n0 = normalize(centerNd.xyz);
  let d0 = centerNd.w;
  let invDepthSigma = 1.0 / (0.045 * d0 + 0.12);

  var kW = array<f32, 3>(1.0, 0.65, 0.25);
  var sumRgb = centerGi.rgb;
  var sumW = 1.0;

  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let q = clamp(p + vec2i(dx * stepSz, dy * stepSz), vec2i(0), vec2i(w - 1, h - 1));
      let qNd = textureLoad(gNormDepthTex, q, 0);
      if (qNd.w < 0.0) { continue; }

      let nDot = max(dot(n0, normalize(qNd.xyz)), 0.0);
      let wNorm = pow(nDot, 24.0);
      let wDepth = exp(-abs(d0 - qNd.w) * invDepthSigma);
      let wKern = kW[abs(dx)] * kW[abs(dy)];
      let wt = wKern * wNorm * wDepth;

      if (wt > 1e-4) {
        let qGi = textureLoad(giInTex, q, 0);
        sumRgb += qGi.rgb * wt;
        sumW += wt;
      }
    }
  }

  textureStore(giOutTex, gid.xy, vec4f(sumRgb / sumW, centerGi.a));
}
`;

// ============================================================ 6. Composite + Aerial Perspective + Debug Overlays
export const SHADER_COMPOSITE = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var directTex: texture_2d<f32>;
@group(0) @binding(2) var giFiltTex: texture_2d<f32>;
@group(0) @binding(3) var gAlbedoTex: texture_2d<f32>;
@group(0) @binding(4) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(5) var finalHdrTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.screenSplit.x);
  let h = u32(params.screenSplit.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let p = vec2i(gid.xy);
  let direct = textureLoad(directTex, p, 0).rgb;
  let giData = textureLoad(giFiltTex, p, 0);
  let albData = textureLoad(gAlbedoTex, p, 0);
  let nd = textureLoad(gNormDepthTex, p, 0);

  let modeFlag = params.misc0.w; // 0 = lit, 1 = cascade overlay, 2 = GI bounce only

  if (nd.w < 0.0) {
    if (modeFlag == 2u) {
      textureStore(finalHdrTex, gid.xy, vec4f(0.02, 0.03, 0.05, 1.0));
    } else {
      textureStore(finalHdrTex, gid.xy, vec4f(direct, 1.0));
    }
    return;
  }

  let giIrr = giData.rgb * params.screenSplit.w;
  var lit = direct + albData.rgb * giIrr;

  // Distance aerial perspective (matches GT identically!)
  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanFov = params.camFwdFov.w;
  let aspect = params.camRightAspect.w;
  let rd = normalize(
    params.camFwdFov.xyz +
    params.camRightAspect.xyz * (ndc.x * tanFov * aspect) +
    params.camUpExpo.xyz * (ndc.y * tanFov)
  );
  let fogAmt = 1.0 - exp(-nd.w * 0.00145);
  let fogCol = evalSkyRadiance(normalize(vec3f(rd.x, max(rd.y, 0.04), rd.z)), params.sunDirBreach.xyz, false);
  lit = mix(lit, fogCol, fogAmt * 0.78);

  if (modeFlag == 2u) {
    // GI Bounce Only view
    textureStore(finalHdrTex, gid.xy, vec4f(giIrr, 1.0));
    return;
  }

  if (modeFlag == 1u) {
    // Cascade ID Overlay (L0 = Emerald, L1 = Amber, L2 = Magenta/Violet, L3 = Sky Blue) + crisp boundary rings!
    let hitPos = params.camPosTime.xyz + rd * nd.w;
    let cInfo = pointCascadeInfo(hitPos, 0u, 3u);
    let cid = u32(cInfo.x);
    var cCols = array<vec3f, 5>(
      vec3f(0.10, 0.92, 0.56), // L0: 16 m (12.5 cm voxels)
      vec3f(0.98, 0.72, 0.14), // L1: 64 m (0.50 m voxels)
      vec3f(0.82, 0.28, 0.95), // L2: 256 m (2.0 m voxels)
      vec3f(0.22, 0.64, 0.98), // L3: 1024 m (8.0 m voxels)
      vec3f(0.95, 0.22, 0.22)  // Out of bounds
    );
    let tint = cCols[min(cid, 4u)];
    let edgeRing = smoothstep(0.75, 0.96, cInfo.y);
    let overlay = mix(lit * 0.55 + tint * 0.48, vec3f(1.0, 1.0, 1.0), edgeRing * 0.75);
    textureStore(finalHdrTex, gid.xy, vec4f(overlay, 1.0));
    return;
  }

  textureStore(finalHdrTex, gid.xy, vec4f(lit, 1.0));
}
`;

// ============================================================ 7. 256-spp Analytic Multi-Bounce Ground Truth Path Tracer
export const SHADER_GT_PATHTRACE = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gtAccum: array<vec4f>;
@group(0) @binding(2) var gtHdrTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.screenSplit.x);
  let h = u32(params.screenSplit.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let idx = gid.y * w + gid.x;
  let passIdx = params.misc1.w;
  let sppPass = max(1u, params.misc2.x);

  let ro = params.camPosTime.xyz;
  let sunDir = params.sunDirBreach.xyz;
  let breachOpen = params.sunDirBreach.w;
  let cloudTime = params.camPosTime.w;
  let tanFov = params.camFwdFov.w;
  let aspect = params.camRightAspect.w;

  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let primaryRd = normalize(
    params.camFwdFov.xyz +
    params.camRightAspect.xyz * (ndc.x * tanFov * aspect) +
    params.camUpExpo.xyz * (ndc.y * tanFov)
  );

  let res0 = seeScene(ro, primaryRd, breachOpen);
  if (!res0.hit) {
    let sky = evalSkyRadiance(primaryRd, sunDir, true);
    let cl = marchSkyClouds(ro, primaryRd, 1300.0, sunDir, cloudTime);
    let col = sky * cl.a + cl.rgb;
    if (passIdx == 0u) {
      gtAccum[idx] = vec4f(col, 1.0);
    }
    textureStore(gtHdrTex, gid.xy, vec4f(col, 1.0));
    return;
  }

  let hitPos0 = ro + primaryRd * res0.t;
  let eps0 = max(0.002, res0.t * 0.0004);
  var n0 = calcSceneNormal(hitPos0, eps0, breachOpen);
  if (res0.mat == MAT_WATER) {
    let rip = sin(hitPos0.x * 1.4 + cloudTime * 2.2) * cos(hitPos0.z * 1.6 - cloudTime * 1.8) * 0.025;
    n0 = normalize(vec3f(rip, 1.0, -rip * 0.8));
  }
  let alb0 = evalMaterialAlbedo(hitPos0, n0, res0.mat);

  // Direct sun at primary hit (deterministic analytic NEE)
  let ndl0 = max(dot(n0, sunDir), 0.0);
  var sunVis0 = 0.0;
  if (ndl0 > 0.001) {
    sunVis0 = marchSunShadowAnalytic(hitPos0 + n0 * max(0.04, res0.t * 0.0015), sunDir, breachOpen, cloudTime);
  }
  var direct0 = alb0 * INV_PI * SUN_RADIANCE * ndl0 * sunVis0;
  if (res0.mat == MAT_WATER) {
    let refl = reflect(primaryRd, n0);
    let fres = 0.04 + 0.96 * pow(1.0 - max(dot(-primaryRd, n0), 0.0), 5.0);
    let skyR = evalSkyRadiance(refl, sunDir, false);
    let spec = pow(max(dot(refl, sunDir), 0.0), 96.0) * sunVis0 * 2.2;
    direct0 = mix(direct0, skyR, fres * 0.72) + vec3f(1.0, 0.92, 0.76) * spec;
  }

  // Bounced light by path tracing, with as many bounces as a path survives
  var rng = hashU32(idx * 747796405u + passIdx * 2891336453u + 1234567u);
  var giPassSum = vec3f(0.0);

  for (var s = 0u; s < sppPass; s++) {
    var throughput = alb0;
    var curPos = hitPos0 + n0 * max(0.05, res0.t * 0.002);
    var curN = n0;
    var pathRad = vec3f(0.0);

    for (var bounce = 0; bounce < 24; bounce++) {
      let u1 = rand01(&rng);
      let u2 = rand01(&rng);
      let bDir = cosineSampleHemisphere(u1, u2, curN);
      // a ray that runs out of steps counts as sky, so indoors it needs plenty (64 let false sky light in)
      let bRes = marchSceneAnalytic(curPos, bDir, 0.04, 650.0, breachOpen, 256);

      if (!bRes.hit) {
        let skyR = evalSkyRadiance(bDir, sunDir, false);
        // Include cloud darkening if looking up through cloud deck
        let clS = evalCloudShadow(curPos, bDir, cloudTime);
        pathRad += throughput * skyR * mix(0.65, 1.0, clS);
        break;
      }

      let bPos = curPos + bDir * bRes.t;
      let bN = calcSceneNormal(bPos, max(0.02, bRes.t * 0.0025), breachOpen);
      let bAlb = evalMaterialAlbedo(bPos, bN, bRes.mat);
      let bNdl = max(dot(bN, sunDir), 0.0);
      if (bNdl > 0.001) {
        let bSunVis = marchSunShadowAnalytic(bPos + bN * max(0.06, bRes.t * 0.003), sunDir, breachOpen, cloudTime);
        pathRad += throughput * bAlb * INV_PI * SUN_RADIANCE * bNdl * bSunVis;
      }

      throughput *= bAlb;
      // from the second bounce on, continue with the probability of the surface's albedo (unbiased)
      if (bounce >= 1) {
        let q = clamp(max(bAlb.x, max(bAlb.y, bAlb.z)), 0.05, 0.95);
        if (rand01(&rng) >= q) { break; }
        throughput /= q;
      }
      curPos = bPos + bN * max(0.06, bRes.t * 0.003);
      curN = bN;
    }

    giPassSum += pathRad;
  }

  let giAvg = giPassSum * (1.0 / f32(sppPass));
  let fogAmt = 1.0 - exp(-res0.t * 0.00145);
  let fogCol = evalSkyRadiance(normalize(vec3f(primaryRd.x, max(primaryRd.y, 0.04), primaryRd.z)), sunDir, false);
  let sampleFinal = mix(direct0 + giAvg * params.screenSplit.w, fogCol, fogAmt * 0.78);

  var prev = vec4f(0.0);
  if (passIdx > 0u) {
    prev = gtAccum[idx];
  }
  let nextAccum = vec4f(prev.rgb + sampleFinal, prev.a + 1.0);
  gtAccum[idx] = nextAccum;
  let meanCol = nextAccum.rgb / max(nextAccum.a, 1.0);
  textureStore(gtHdrTex, gid.xy, vec4f(meanCol, 1.0));
}
`;

// ============================================================ 8. Present Pass (ACES Tonemap + Split Screen)
export const SHADER_PRESENT = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var leftTex: texture_2d<f32>;
@group(0) @binding(2) var rightTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  let xy = p[vid];
  var out: VsOut;
  out.pos = vec4f(xy, 0.0, 1.0);
  out.uv = vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
  return out;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4f {
  let modeId = params.misc0.w; // 0 = left only, 1 = split L|R
  let splitX = params.screenSplit.z;
  let expo = params.camUpExpo.w;

  let colL = textureSampleLevel(leftTex, linSamp, in.uv, 0.0).rgb;
  let colR = textureSampleLevel(rightTex, linSamp, in.uv, 0.0).rgb;

  var hdr = colL;
  if (modeId == 1u) {
    hdr = select(colR, colL, (in.uv.x < splitX));
  }

  var ldr = acesTonemap(max(hdr * expo, vec3f(0.0)));
  ldr = pow(ldr, vec3f(1.0 / 2.2));

  if (modeId == 1u && abs(in.uv.x - splitX) < 0.0016) {
    ldr = vec3f(0.92, 0.98, 0.95);
  }

  return vec4f(ldr, 1.0);
}
`;

// ============================================================ 9. Texture-to-Buffer Copy (for Exact GPU Readback)
export const SHADER_COPY_TEX_TO_BUF = /* wgsl */ `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dstBuf: array<vec4f>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(srcTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let val = textureLoad(srcTex, vec2i(gid.xy), 0);
  dstBuf[gid.y * dims.x + gid.x] = val;
}
`;

// ============================================================ 10. External Baseline: 4-Cascade DDGI Probe Update (16x8x16 / cascade)
// Majercik-style 6-face directional irradiance + 6-face Chebyshev visibility moments (E[d], E[d^2])
// Dispatches 1 workgroup (64 threads = 64 Fibonacci-sphere rays) per probe across all 8,192 probes!
export const SHADER_DDGI_UPDATE = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> occBricks: array<vec2u>;
@group(0) @binding(2) var<storage, read> radCache: array<u32>;
@group(0) @binding(3) var<storage, read_write> ddgiIrr: array<u32>;
@group(0) @binding(4) var<storage, read_write> ddgiDist: array<vec2f>;

${BIT_DDA_WGSL}

const DDGI_PX: u32 = 16u;
const DDGI_PY: u32 = 8u;
const DDGI_PZ: u32 = 16u;
const DDGI_PER_CASC: u32 = 2048u;

var<workgroup> wgRad: array<vec3f, 64>;
var<workgroup> wgDir: array<vec3f, 64>;
var<workgroup> wgDist: array<f32, 64>;

fn fibonacciSphereDir(idx: u32, total: u32, rotRad: f32) -> vec3f {
  let i = f32(idx) + 0.5;
  let y = 1.0 - (2.0 * i) / f32(total);
  let r = sqrt(max(0.0, 1.0 - y * y));
  let phi = 2.3999632297 * i + rotRad;
  return vec3f(cos(phi) * r, y, sin(phi) * r);
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wgId: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let probeIdx = wgId.x;
  if (probeIdx >= 8192u) { return; }

  let casc = probeIdx / DDGI_PER_CASC;
  let localP = probeIdx - casc * DDGI_PER_CASC;
  let px = localP & 15u;
  let pz = (localP >> 4u) & 15u;
  let py = localP >> 8u;

  let vSize = params.cascVoxSize[casc].xyz;
  let minW = vec3f(params.cascOrigin[casc].xyz * 4) * vSize;
  let pStep = vSize * vec3f(8.0, 6.0, 8.0);
  let probePos = minW + (vec3f(f32(px), f32(py), f32(pz)) + vec3f(0.5)) * pStep;
  let maxDist = length(pStep) * 1.55;

  let sunDir = params.sunDirBreach.xyz;
  let passIdx = params.misc1.w;
  let nRays = select(64u, 32u, (params.misc2.x == 32u));
  let rotRad = f32(passIdx) * 1.61803398875 * 2.0 * PI + f32(hashU32(probeIdx * 7919u + 13u) & 1023u) * (2.0 * PI / 1024.0);
  if (lid.x < nRays) {
    let d = fibonacciSphereDir(lid.x, nRays, rotRad);
    let startOff = max(vSize.x, vSize.y) * 0.45;
    let rayStart = probePos + d * startOff;
    let gh = traceGiBitDDA(rayStart, d, casc, 3u, sunDir);

    wgRad[lid.x] = gh.radiance;
    wgDir[lid.x] = d;
    wgDist[lid.x] = select(maxDist, min(gh.t + startOff, maxDist), gh.hit);
  }
  workgroupBarrier();

  // First 6 threads reduce the nRays rays into the 6 directional faces (irradiance + Chebyshev moments)
  if (lid.x < 6u) {
    var faceDirs = array<vec3f, 6>(
      vec3f( 1.0,  0.0,  0.0),
      vec3f(-1.0,  0.0,  0.0),
      vec3f( 0.0,  1.0,  0.0),
      vec3f( 0.0, -1.0,  0.0),
      vec3f( 0.0,  0.0,  1.0),
      vec3f( 0.0,  0.0, -1.0)
    );
    let fd = faceDirs[lid.x];
    var irrNum = vec3f(0.0);
    var irrDen = 0.0;
    var dSum = 0.0;
    var d2Sum = 0.0;
    var dDen = 0.0;

    for (var r = 0u; r < nRays; r++) {
      let rd = wgDir[r];
      let cosW = max(dot(rd, fd), 0.0);
      if (cosW > 0.001) {
        irrNum += wgRad[r] * cosW;
        irrDen += cosW;
        let dw = cosW * cosW * cosW * cosW;
        let dist = wgDist[r];
        dSum += dist * dw;
        d2Sum += dist * dist * dw;
        dDen += dw;
      }
    }

    let newIrr = irrNum / max(irrDen, 1e-4);
    let newMom = vec2f(dSum / max(dDen, 1e-4), d2Sum / max(dDen, 1e-4));
    let outIdx = probeIdx * 6u + lid.x;

    if (passIdx == 0u) {
      ddgiIrr[outIdx] = packRgb9e5(newIrr);
      ddgiDist[outIdx] = newMom;
    } else {
      let alpha = 1.0 / f32(passIdx + 1u);
      let prevIrr = unpackRgb9e5(ddgiIrr[outIdx]);
      let prevMom = ddgiDist[outIdx];
      ddgiIrr[outIdx] = packRgb9e5(mix(prevIrr, newIrr, alpha));
      ddgiDist[outIdx] = mix(prevMom, newMom, alpha);
    }
  }
}
`;

// ============================================================ 11. External Baseline: 4-Cascade DDGI Trilinear + Chebyshev Sample
export const SHADER_DDGI_SAMPLE = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(2) var<storage, read> ddgiDist: array<vec2f>;
@group(0) @binding(3) var gNormDepthTex: texture_2d<f32>;
@group(0) @binding(4) var giOutTex: texture_storage_2d<rgba16float, write>;

const DDGI_PER_CASC: u32 = 2048u;

fn sampleProbeIrr6(probeIdx: u32, dir: vec3f) -> vec3f {
  let base = probeIdx * 6u;
  let fx = select(1u, 0u, (dir.x >= 0.0));
  let fy = select(3u, 2u, (dir.y >= 0.0));
  let fz = select(5u, 4u, (dir.z >= 0.0));
  let w = dir * dir;
  let wSum = max(w.x + w.y + w.z, 1e-5);
  return (unpackRgb9e5(ddgiIrr[base + fx]) * w.x +
          unpackRgb9e5(ddgiIrr[base + fy]) * w.y +
          unpackRgb9e5(ddgiIrr[base + fz]) * w.z) / wSum;
}

fn sampleProbeDist6(probeIdx: u32, dir: vec3f) -> vec2f {
  let base = probeIdx * 6u;
  let fx = select(1u, 0u, (dir.x >= 0.0));
  let fy = select(3u, 2u, (dir.y >= 0.0));
  let fz = select(5u, 4u, (dir.z >= 0.0));
  let w = dir * dir;
  let wSum = max(w.x + w.y + w.z, 1e-5);
  return (ddgiDist[base + fx] * w.x +
          ddgiDist[base + fy] * w.y +
          ddgiDist[base + fz] * w.z) / wSum;
}

fn evalDdgiCascade(casc: u32, hitPos: vec3f, n: vec3f, viewRd: vec3f) -> vec3f {
  let vSize = params.cascVoxSize[casc].xyz;
  let minW = vec3f(params.cascOrigin[casc].xyz * 4) * vSize;
  let pStep = vSize * vec3f(8.0, 6.0, 8.0);
  let selfBias = max(pStep.x, pStep.y) * 0.22;
  let biasPos = hitPos + (n * 0.25 - viewRd * 0.75) * selfBias;

  let gridCoord = (biasPos - minW) / pStep - vec3f(0.5);
  let baseP = clamp(vec3i(floor(gridCoord)), vec3i(0, 0, 0), vec3i(14, 6, 14));
  let f = clamp(gridCoord - vec3f(baseP), vec3f(0.0), vec3f(1.0));

  var sumIrr = vec3f(0.0);
  var sumW = 0.0;

  for (var oy = 0; oy < 2; oy++) {
    for (var oz = 0; oz < 2; oz++) {
      for (var ox = 0; ox < 2; ox++) {
        let pc = baseP + vec3i(ox, oy, oz);
        let probePos = minW + (vec3f(pc) + vec3f(0.5)) * pStep;
        let tr = vec3f(
          select(1.0 - f.x, f.x, (ox == 1)),
          select(1.0 - f.y, f.y, (oy == 1)),
          select(1.0 - f.z, f.z, (oz == 1))
        );
        let wTri = max(tr.x * tr.y * tr.z, 0.001);

        // Majercik smooth backface weight
        let toProbe = probePos - hitPos;
        let distP = length(toProbe);
        let dirToProbe = toProbe / max(distP, 1e-4);
        let wBack = pow(max(0.0001, (dot(dirToProbe, n) + 1.0) * 0.5), 2.0) + 0.02;

        // Chebyshev visibility test from probe toward biased surface point
        let probeToBias = biasPos - probePos;
        let bDist = length(probeToBias);
        let bDir = probeToBias / max(bDist, 1e-4);
        let probeIdx = casc * DDGI_PER_CASC + (u32(pc.y) * 16u + u32(pc.z)) * 16u + u32(pc.x);
        let mom = sampleProbeDist6(probeIdx, bDir);
        var wCheb = 1.0;
        if (bDist > mom.x) {
          let variance = max(0.001, mom.y - mom.x * mom.x);
          let diff = bDist - mom.x;
          wCheb = clamp(variance / (variance + diff * diff), 0.0, 1.0);
          wCheb = max(0.05, wCheb * wCheb * wCheb);
        }

        let wt = wTri * wBack * wCheb;
        sumIrr += sampleProbeIrr6(probeIdx, n) * wt;
        sumW += wt;
      }
    }
  }
  return sumIrr / max(sumW, 1e-5);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(params.screenSplit.x);
  let h = u32(params.screenSplit.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let nd = textureLoad(gNormDepthTex, vec2i(gid.xy), 0);
  if (nd.w < 0.0) {
    textureStore(giOutTex, gid.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanFov = params.camFwdFov.w;
  let aspect = params.camRightAspect.w;
  let roCam = params.camPosTime.xyz;
  let viewRd = normalize(
    params.camFwdFov.xyz +
    params.camRightAspect.xyz * (ndc.x * tanFov * aspect) +
    params.camUpExpo.xyz * (ndc.y * tanFov)
  );
  let hitPos = roCam + viewRd * nd.w;
  let n = normalize(nd.xyz);
  let sunDir = params.sunDirBreach.xyz;

  let cInfo = pointCascadeInfo(hitPos, 0u, 3u);
  let baseCasc = u32(cInfo.x);
  let borderBlend = cInfo.y;
  if (baseCasc > 3u) {
    let skyFallback = evalSkyRadiance(normalize(vec3f(n.x * 0.5, max(0.18, n.y * 0.75 + 0.25), n.z * 0.5)), sunDir, false);
    textureStore(giOutTex, gid.xy, vec4f(skyFallback, 1.0));
    return;
  }

  var irr = evalDdgiCascade(baseCasc, hitPos, n, viewRd);
  if (borderBlend > 0.001 && baseCasc < 3u) {
    let irrNext = evalDdgiCascade(baseCasc + 1u, hitPos, n, viewRd);
    irr = mix(irr, irrNext, borderBlend);
  }
  textureStore(giOutTex, gid.xy, vec4f(irr, clamp((f32(baseCasc) + borderBlend) * 0.25, 0.0, 1.0)));
}
`;
