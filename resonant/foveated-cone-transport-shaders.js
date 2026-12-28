// Perception-Inspired Foveated Ray-Core + Peripheral Zero-Flicker Cone-Pyramid Rendering
// Pure-WebGPU WGSL shaders & deterministic scene generator for resonant/foveated-cone-transport.html.
//
// Strict WebGPU hygiene:
//   - <= 8 storage buffers per shader stage
//   - Zero WGSL reserved keywords
//   - Uniform control flow before every workgroupBarrier()
//   - textureSampleLevel() in compute shaders (never textureSample)
//   - Separate atomic count buffer and indirect dispatch buffers

export const NUM_GLOSSY_SOLIDS = 2048;
export const NUM_EMITTERS = 256;
export const NUM_TOTAL_SOLIDS = NUM_GLOSSY_SOLIDS + NUM_EMITTERS; // 2,304 dynamic convex solids

export const GRID_X = 32;
export const GRID_Y = 12;
export const GRID_Z = 32;
export const GRID_CELLS = GRID_X * GRID_Y * GRID_Z; // 12,288 cells (1.0m each)
export const MAX_CELL_ITEMS = 65536;

export const VOX_X = 64;
export const VOX_Y = 24;
export const VOX_Z = 64; // 0.50m voxels, 4 mip levels: 64x24x64 -> 32x12x32 -> 16x6x16 -> 8x3x8

export const WORLD_MIN = [-16.0, 0.0, -16.0];
export const WORLD_MAX = [ 16.0, 12.0,  16.0];

// Deterministic PRNG (Mulberry32) so scene choreography is 100% reproducible across runs
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Pack roughness [0.05..0.55] and metallic [0..1] into a single f32 safely via two 12-bit ints
function packRoughMetal(rough, metal) {
  const r = Math.max(0, Math.min(4095, Math.round(rough * 4095)));
  const m = Math.max(0, Math.min(4095, Math.round(metal * 4095)));
  return r + m * 4096.0;
}

// Generate 2,048 moving, rotating, smoothly morphing glossy & diffuse convex solids + 256 glowing emitters
// Layout per solid: 16 floats (64 bytes) matching SolidInit in WGSL:
//   orbitA:  (anchorX, anchorY, anchorZ, orbitSpeed)
//   orbitB:  (phase, bobAmp, orbitRad, packedKindEmit)
//   baseExt: (hx, hy, hz, morphAmp)
//   matCol:  (r, g, b, packedRoughMetal)
export function generateSolidInitBuffer() {
  const rng = mulberry32(0xF0FE47ED);
  const data = new Float32Array(NUM_TOTAL_SOLIDS * 16);

  // Rich curated palettes: chrome/gold/copper/cobalt/jade/porcelain/obsidian
  const glossyPalette = [
    [0.94, 0.86, 0.68], // champagne gold
    [0.90, 0.92, 0.96], // polished chrome
    [0.88, 0.44, 0.24], // burnished copper
    [0.18, 0.48, 0.88], // cobalt lacquer
    [0.16, 0.72, 0.56], // jade ceramic
    [0.86, 0.22, 0.28], // crimson glaze
    [0.82, 0.78, 0.72], // warm travertine ceramic
    [0.24, 0.26, 0.34], // dark obsidian glass
  ];

  const emitterPalette = [
    [1.00, 0.62, 0.16], // warm amber lantern
    [0.22, 0.86, 1.00], // cyan arc
    [1.00, 0.26, 0.58], // coral-magenta plasma
    [0.32, 1.00, 0.56], // emerald phosphor
    [1.00, 0.88, 0.52], // sunlit gold orb
  ];

  const writeSolid = (idx, ax, ay, az, spd, ph, bob, orad, kind, isEmit, hx, hy, hz, morph, col, rough, metal) => {
    const o = idx * 16;
    data[o + 0] = ax;
    data[o + 1] = ay;
    data[o + 2] = az;
    data[o + 3] = spd;
    data[o + 4] = ph;
    data[o + 5] = bob;
    data[o + 6] = orad;
    data[o + 7] = kind + (isEmit ? 16.0 : 0.0);
    data[o + 8] = hx;
    data[o + 9] = hy;
    data[o + 10] = hz;
    data[o + 11] = morph;
    data[o + 12] = col[0];
    data[o + 13] = col[1];
    data[o + 14] = col[2];
    data[o + 15] = packRoughMetal(rough, metal);
  };

  // --- Tier 0 (0..95): 96 Hero Mirror & Ceramic Convex Solids (Central Kinetic Sculpture + Mid-Gallery Arches) ---
  for (let i = 0; i < 96; i++) {
    const ring = i % 3;
    const ang = (i / 96) * Math.PI * 2 * (ring + 1) + rng() * 0.35;
    let ax = 0.0, ay = 2.4, az = -1.8, orad = 1.2;
    if (ring === 0) {
      // Crisp central mirror sculpture hovering cleanly above the obsidian-brass plinth (center_mirror_cluster!)
      ax = (rng() - 0.5) * 1.1;
      ay = 1.35 + (i % 7) * 0.38 + rng() * 0.18;
      az = -1.8 + (rng() - 0.5) * 1.1;
      orad = 0.45 + rng() * 1.05;
    } else if (ring === 1) {
      // Mid-gallery swirling rings flanking the nave near the colonnades
      ax = (i & 1 ? 1 : -1) * (3.6 + rng() * 2.2);
      ay = 1.4 + rng() * 3.8;
      az = -6.5 + rng() * 7.5;
      orad = 0.55 + rng() * 1.15;
    } else {
      // Grazing wet-floor hero mirrors near the right/left colonnade arches (grazing_wet_arch!)
      ax = (i % 6 < 4 ? 1 : -1) * (2.2 + rng() * 4.2);
      ay = 0.95 + rng() * 1.85;
      az = -8.5 + rng() * 8.0;
      orad = 0.45 + rng() * 0.85;
    }
    const kind = i % 3; // 0 = ellipsoid, 1 = capsule, 2 = oriented box
    const baseS = ring === 0 ? (0.22 + rng() * 0.20) : (0.18 + rng() * 0.16);
    const hx = baseS * (kind === 1 ? 0.52 : (0.76 + rng() * 0.48));
    const hy = baseS * (kind === 1 ? 1.42 : (0.68 + rng() * 0.52));
    const hz = baseS * (kind === 1 ? 0.52 : (0.76 + rng() * 0.48));
    const col = glossyPalette[i % glossyPalette.length];
    const isMetal = (i % 3 !== 2);
    const rough = isMetal ? (0.05 + rng() * 0.12) : (0.14 + rng() * 0.30);
    const metal = isMetal ? (0.80 + rng() * 0.18) : (0.04 + rng() * 0.14);
    const spd = (rng() > 0.5 ? 1 : -1) * (0.45 + rng() * 0.72);
    writeSolid(i, ax, ay, az, spd, ang, 0.16 + rng() * 0.26, orad, kind, false, hx, hy, hz, 0.13 + rng() * 0.12, col, rough, metal);
  }

  // --- Tier 1 (96..2047): 1,952 Orbiting, Rotating, Smoothly Morphing Glossy & Diffuse Convex Solids ---
  // Choreographed across the full 32x12x32 gallery while keeping the camera entry corridor (|x|<4.5, z>4.0) open!
  for (let i = 96; i < NUM_GLOSSY_SOLIDS; i++) {
    const u = (i - 96) / (NUM_GLOSSY_SOLIDS - 96);
    const zone = i % 5;
    let ax, ay, az, orad;
    if (zone === 0 || zone === 1) {
      // Left & right colonnade ribbons (peripheral motion stress-test!)
      const side = (zone === 0) ? -1 : 1;
      ax = side * (4.8 + rng() * 8.2);
      ay = 0.75 + rng() * 7.6;
      az = -12.5 + rng() * 21.5;
      orad = 0.45 + rng() * 1.15;
    } else if (zone === 2) {
      // Upper vaulted skylight flock (visible above & reflected in wet marble floor!)
      ax = (rng() - 0.5) * 23.0;
      ay = 5.4 + rng() * 4.4;
      az = -12.5 + rng() * 20.5;
      orad = 0.55 + rng() * 1.35;
    } else if (zone === 3) {
      // Low wet-floor skimmers (kept behind z = 3.2 so floor vista stays clean & readable!)
      ax = (rng() - 0.5) * 22.0;
      ay = 0.55 + rng() * 2.1;
      az = -12.5 + rng() * 15.2;
      orad = 0.40 + rng() * 0.95;
    } else {
      // Mid-gallery helix ribbons weaving around the central sculpture (behind z = 2.6)
      const theta = u * Math.PI * 16.0;
      const rad = 2.4 + rng() * 4.8;
      ax = Math.cos(theta) * rad;
      ay = 1.1 + rng() * 5.8;
      az = -11.5 + rng() * 13.8;
      orad = 0.42 + rng() * 0.95;
    }

    const kind = i % 3;
    const sc = 0.085 + rng() * 0.095;
    const hx = sc * (kind === 1 ? 0.54 : (0.74 + rng() * 0.52));
    const hy = sc * (kind === 1 ? 1.38 : (0.70 + rng() * 0.52));
    const hz = sc * (kind === 1 ? 0.54 : (0.74 + rng() * 0.52));
    const col = glossyPalette[(i * 7 + (zone * 3)) % glossyPalette.length];
    const rough = 0.05 + rng() * 0.50; // exact requested 0.05..0.55 range
    const metal = (rng() < 0.48) ? (0.65 + rng() * 0.32) : (0.0 + rng() * 0.14);
    const spd = (rng() > 0.5 ? 1 : -1) * (0.55 + rng() * 1.25);
    const ph = rng() * Math.PI * 2;
    const bob = 0.12 + rng() * 0.32;
    writeSolid(i, ax, ay, az, spd, ph, bob, orad, kind, false, hx, hy, hz, 0.12 + rng() * 0.14, col, rough, metal);
  }

  // --- Tier 2 (2048..2303): 256 Glowing Moving Emitters ---
  for (let e = 0; e < NUM_EMITTERS; e++) {
    const idx = NUM_GLOSSY_SOLIDS + e;
    const band = e % 4;
    let ax, ay, az, orad;
    if (band === 0) {
      // Off-center left swirling emitter stream (offcenter_moving_emitters gaze target!)
      ax = -4.6 + (rng() - 0.5) * 3.0;
      ay = 1.6 + rng() * 3.6;
      az = -2.8 + (rng() - 0.5) * 5.8;
      orad = 0.55 + rng() * 1.15;
    } else if (band === 1) {
      // Right colonnade moving emitters (saccade target & peripheral stress!)
      ax = 4.6 + (rng() - 0.5) * 3.4;
      ay = 1.5 + rng() * 3.8;
      az = -3.2 + (rng() - 0.5) * 6.8;
      orad = 0.55 + rng() * 1.25;
    } else if (band === 2) {
      // Low wet-floor skimming firefly emitters (crisp reflections on wet marble!)
      ax = (rng() - 0.5) * 18.0;
      ay = 0.65 + rng() * 1.45;
      az = -11.5 + rng() * 14.5;
      orad = 0.48 + rng() * 1.05;
    } else {
      // Upper vaulted glowing lanterns
      ax = (rng() - 0.5) * 23.0;
      ay = 3.2 + rng() * 5.6;
      az = -12.5 + rng() * 18.0;
      orad = 0.65 + rng() * 1.35;
    }
    const kind = (e % 3 === 0) ? 1 : 0; // glowing capsules & smooth orbs
    const sc = 0.10 + rng() * 0.08;
    const hx = sc * (kind === 1 ? 0.56 : 1.0);
    const hy = sc * (kind === 1 ? 1.52 : 0.92);
    const hz = sc * (kind === 1 ? 0.56 : 1.0);
    const baseC = emitterPalette[e % emitterPalette.length];
    const intensity = 2.4 + rng() * 1.8; // vibrant glow without extreme 1-spp firefly blowout
    const col = [baseC[0] * intensity, baseC[1] * intensity, baseC[2] * intensity];
    const spd = (rng() > 0.5 ? 1 : -1) * (0.75 + rng() * 1.30);
    writeSolid(idx, ax, ay, az, spd, rng() * Math.PI * 2, 0.18 + rng() * 0.34, orad, kind, true, hx, hy, hz, 0.10, col, 0.08, 0.0);
  }

  return data;
}

// ============================================================ Shared WGSL Core: Uniforms, Geometry, Grid DDA, Lighting
export const SHARED_SCENE_WGSL = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const WORLD_MIN: vec3f = vec3f(-16.0, 0.0, -16.0);
const WORLD_MAX: vec3f = vec3f( 16.0, 12.0,  16.0);
const GRID_DIM: vec3i = vec3i(32, 12, 32);
const VOX_DIM: vec3i = vec3i(64, 24, 64);
const VOX_SIZE: f32 = 0.5;
const NUM_SOLIDS: u32 = 2304u;
const MAX_CELL_ITEMS: u32 = 65536u;

struct SceneU {
  camPos: vec4f,       // xyz=pos, w=time
  camRight: vec4f,     // xyz=right, w=tanHalfFovX
  camUp: vec4f,        // xyz=up, w=tanHalfFovY
  camFwd: vec4f,       // xyz=fwd, w=aspect
  prevCamPos: vec4f,   // xyz=prevPos, w=prevTime
  prevCamRight: vec4f, // xyz=prevRight, w=prevTanX
  prevCamUp: vec4f,    // xyz=prevUp, w=prevTanY
  prevCamFwd: vec4f,   // xyz=prevFwd, w=frameIdx
  sunDir: vec4f,       // xyz=sunDir, w=exposure
  gazeParams: vec4f,   // x=gazeU, y=gazeV, z=cosFovea, w=cosPara
  gazeAngles: vec4f,   // x=foveaRad, y=paraRad, z=screenW, w=screenH
  gazeDir: vec4f,      // xyz=worldGazeRayDir, w=ringsOn
  flags: vec4f,        // x=modeId, y=splitX, z=taaAlpha, w=jitterSeed
  extra: vec4f,        // x=numSolids, y=sppOverride, z=sampleOffset, w=zoomFovea
  pad0: vec4f,
  pad1: vec4f,
};

struct DynSolid {
  posRad: vec4f,     // xyz=center, w=boundRadius
  quat: vec4f,       // xyzw=unit quat
  halfKind: vec4f,   // xyz=halfExt, w=shapeKind (0=ellipsoid,1=capsule,2=box)
  albRough: vec4f,   // rgb=albedo, w=roughness
  emisMetal: vec4f,  // rgb=emissive, w=metallic
  prevPos: vec4f,    // xyz=prevCenter, w=boundRadius
  prevQuat: vec4f,   // xyzw=prevQuat
  prevHalf: vec4f,   // xyz=prevHalfExt, w=shapeKind
};

struct HitInfo {
  t: f32,
  pos: vec3f,
  nor: vec3f,
  alb: vec3f,
  rough: f32,
  metal: f32,
  emis: vec3f,
  solidId: i32, // -1 = sky, -2 = static architecture, >= 0 = DynSolid index
};

fn qRot(q: vec4f, v: vec3f) -> vec3f {
  let u = q.xyz;
  let s = q.w;
  return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

fn qInvRot(q: vec4f, v: vec3f) -> vec3f {
  return qRot(vec4f(-q.xyz, q.w), v);
}

fn pcgHash(vIn: u32) -> u32 {
  var state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn hash21(p: vec2u, seed: u32) -> f32 {
  let h = pcgHash((p.x * 1973u) ^ (p.y * 9277u) ^ (seed * 26699u));
  return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn hash22(p: vec2u, seed: u32) -> vec2f {
  let h1 = pcgHash((p.x * 1973u) ^ (p.y * 9277u) ^ (seed * 26699u));
  let h2 = pcgHash(h1 ^ 0x9e3779b9u);
  return vec2f(f32(h1 & 0x00ffffffu), f32(h2 & 0x00ffffffu)) * (1.0 / 16777216.0);
}

// Exact jittered stratified 2D sampling (eliminates low-SPP clumping, 100% unbiased!)
fn stratSample(idx: u32, totalSpp: u32, px: vec2u, frameSeed: u32) -> vec2f {
  let jitter = hash22(px, frameSeed ^ (idx * 7919u));
  if (totalSpp == 1u) {
    return jitter;
  }
  var nx = 4u;
  var ny = 3u;
  if (totalSpp == 2u) { nx = 2u; ny = 1u; }
  else if (totalSpp == 4u) { nx = 2u; ny = 2u; }
  else if (totalSpp == 8u) { nx = 4u; ny = 2u; }
  else if (totalSpp == 12u) { nx = 4u; ny = 3u; }
  else { nx = 4u; ny = 4u; }
  let local = idx % (nx * ny);
  let sx = local % nx;
  let sy = local / nx;
  return vec2f((f32(sx) + jitter.x) / f32(nx), (f32(sy) + jitter.y) / f32(ny));
}

// Low-discrepancy R2 quasi-random sequence shifted by Cranley-Patterson pixel hash
fn r2Sample(idx: u32, px: vec2u, frameSeed: u32) -> vec2f {
  let jitter = hash22(px, frameSeed);
  let fi = f32(idx) + 0.5;
  let u = fract(jitter.x + fi * 0.7548776662466927);
  let v = fract(jitter.y + fi * 0.5698402909980532);
  return vec2f(u, v);
}

fn buildONB(n: vec3f) -> mat3x3f {
  let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.y) < 0.99);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3f(t, b, n);
}

fn sampleCosineHemisphere(n: vec3f, u: vec2f) -> vec3f {
  let phi = 2.0 * PI * u.x;
  let r = sqrt(max(u.y, 1e-6));
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - u.y));
  let basis = buildONB(n);
  return normalize(basis * vec3f(x, y, z));
}

fn sampleGGXDir(n: vec3f, v: vec3f, rough: f32, u: vec2f) -> vec3f {
  let a = max(rough * rough, 0.0025);
  let a2 = a * a;
  let phi = 2.0 * PI * u.x;
  let cosT = sqrt(max(0.0, (1.0 - u.y) / max(1.0 + (a2 - 1.0) * u.y, 1e-5)));
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let basis = buildONB(n);
  let h = normalize(basis * vec3f(sinT * cos(phi), sinT * sin(phi), cosT));
  return reflect(-v, h);
}

fn fresnelSchlick(cosTheta: f32, f0: vec3f) -> vec3f {
  let m = clamp(1.0 - cosTheta, 0.0, 1.0);
  let m2 = m * m;
  return f0 + (vec3f(1.0) - f0) * (m2 * m2 * m);
}

fn skyRadiance(rd: vec3f, sunDir: vec3f) -> vec3f {
  let up = clamp(rd.y, 0.0, 1.0);
  let horizon = vec3f(0.76, 0.84, 0.94);
  let zenith = vec3f(0.20, 0.42, 0.82);
  var col = mix(horizon, zenith, pow(up, 0.58));
  let sunCos = max(dot(rd, sunDir), 0.0);
  col += vec3f(1.0, 0.82, 0.56) * pow(sunCos, 10.0) * 0.70;
  col += vec3f(1.0, 0.94, 0.80) * pow(sunCos, 220.0) * 3.8;
  return col * 0.92;
}

fn sunRadiance() -> vec3f {
  return vec3f(3.6, 3.15, 2.55);
}

// Compute camera primary ray direction for pixel uv in [0..1]
fn camRayDir(su: SceneU, uv: vec2f) -> vec3f {
  var ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  // Optional 2.4x fovea zoom inspection mode for side-by-side visual checks
  if (su.extra.w > 0.5) {
    let gNdc = vec2f(su.gazeParams.x * 2.0 - 1.0, 1.0 - su.gazeParams.y * 2.0);
    ndc = gNdc + (ndc - gNdc) * 0.42;
  }
  return normalize(su.camFwd.xyz + su.camRight.xyz * (ndc.x * su.camRight.w) + su.camUp.xyz * (ndc.y * su.camUp.w));
}

// Exact angular eccentricity theta (radians) from gaze ray
fn pixelEccentricityRad(su: SceneU, uv: vec2f) -> f32 {
  let rd = camRayDir(su, uv);
  return acos(clamp(dot(rd, su.gazeDir.xyz), -1.0, 1.0));
}

// Smooth C2 quintic feather: 1.0 inside fovea, 0.0 outside parafovea
fn foveaRayWeight(theta: f32, foveaRad: f32, paraRad: f32) -> f32 {
  let t = clamp((paraRad - theta) / max(paraRad - foveaRad, 1e-4), 0.0, 1.0);
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// ============================================================ Exact Analytic Gallery Architecture
// Sunlit colonnade gallery: wet marble floor, central mirror plinth, 12 colonnade pillars + arches,
// clerestory sunlit side walls, back alcove wall, louvered skylight roof.
fn intersectBox(ro: vec3f, invRd: vec3f, bMin: vec3f, bMax: vec3f, tMaxIn: f32, outN: ptr<function, vec3f>) -> f32 {
  let t0 = (bMin - ro) * invRd;
  let t1 = (bMax - ro) * invRd;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  let tNear = max(max(tmin.x, tmin.y), tmin.z);
  let tFar = min(min(tmax.x, tmax.y), tmax.z);
  if (tFar < max(tNear, 0.0005) || tNear >= tMaxIn) { return -1.0; }
  let tHit = select(tFar, tNear, tNear > 0.0005);
  if (tHit >= tMaxIn) { return -1.0; }
  let p = ro + (vec3f(1.0) / invRd) * tHit;
  let c = 0.5 * (bMin + bMax);
  let h = max(0.5 * (bMax - bMin), vec3f(1e-4));
  let d = (p - c) / h;
  let ad = abs(d);
  var n = vec3f(0.0, 1.0, 0.0);
  if (ad.x > ad.y && ad.x > ad.z) { n = vec3f(sign(d.x), 0.0, 0.0); }
  else if (ad.y > ad.z) { n = vec3f(0.0, sign(d.y), 0.0); }
  else { n = vec3f(0.0, 0.0, sign(d.z)); }
  if (tNear <= 0.0005) { n = -n; }
  *outN = n;
  return tHit;
}

fn evalFloorMat(p: vec3f) -> vec4f {
  // Wet polished marble floor tiles with subtle puddle specular variation
  let tx = floor(p.x * 0.5);
  let tz = floor(p.z * 0.5);
  let fx = fract(p.x * 0.5);
  let fz = fract(p.z * 0.5);
  let grout = smoothstep(0.015, 0.035, min(min(fx, 1.0 - fx), min(fz, 1.0 - fz)));
  let checker = ((i32(tx) + i32(tz)) & 1) == 0;
  let vein = 0.5 + 0.5 * sin(p.x * 1.7 + sin(p.z * 1.3) * 1.4);
  var alb = select(vec3f(0.14, 0.15, 0.18), vec3f(0.28, 0.27, 0.25), checker);
  alb = mix(alb * 0.82, alb * 1.12, vein) * mix(0.45, 1.0, grout);
  // Subtle wet puddles across central nave for razor-sharp mirror reflections
  let puddle = 0.5 + 0.5 * sin(p.x * 0.35 + 0.4) * cos(p.z * 0.32 - 0.6);
  let rough = mix(0.055, 0.135, clamp(puddle * 0.75 + (1.0 - grout) * 0.55, 0.0, 1.0));
  return vec4f(alb, rough);
}

fn evalWallMat(p: vec3f) -> vec4f {
  let band = 0.5 + 0.5 * sin(p.y * 2.2);
  let stone = mix(vec3f(0.64, 0.58, 0.49), vec3f(0.74, 0.67, 0.57), band);
  // Subtle warm terracotta dado band along lower wall
  let dado = smoothstep(1.35, 1.55, p.y);
  let col = mix(vec3f(0.48, 0.30, 0.24), stone, dado);
  return vec4f(col, 0.46);
}

fn intersectGalleryArch(ro: vec3f, rd: vec3f, tMaxIn: f32) -> HitInfo {
  var hit: HitInfo;
  hit.t = tMaxIn;
  hit.solidId = -1;
  hit.alb = vec3f(0.0);
  hit.rough = 0.5;
  hit.metal = 0.0;
  hit.emis = vec3f(0.0);
  hit.nor = vec3f(0.0, 1.0, 0.0);
  hit.pos = ro;

  let invRd = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );

  // 1. Wet Reflective Floor (y = 0)
  if (rd.y < -1e-6 && ro.y > 0.0002) {
    let tf = -ro.y / rd.y;
    if (tf > 0.0005 && tf < hit.t) {
      let pf = ro + rd * tf;
      if (abs(pf.x) <= 15.6 && abs(pf.z) <= 15.6) {
        let fm = evalFloorMat(pf);
        hit.t = tf;
        hit.pos = pf;
        hit.nor = vec3f(0.0, 1.0, 0.0);
        hit.alb = fm.rgb;
        hit.rough = fm.w;
        hit.metal = 0.06;
        hit.solidId = -2;
      }
    }
  }

  // 2. Overhead Louvered Skylight Ceiling (y = 11.2, solid beams leaving sunlit skylight bays!)
  if (abs(rd.y) > 1e-6) {
    let tc = (11.2 - ro.y) / rd.y;
    if (tc > 0.0005 && tc < hit.t) {
      let pc = ro + rd * tc;
      if (abs(pc.x) <= 15.6 && abs(pc.z) <= 15.6) {
        let inSkylightX = abs(pc.x) < 6.8;
        let beamZ = abs(fract((pc.z + 1.0) * 0.25) - 0.5) < 0.14;
        let isSolidRoof = (!inSkylightX) || beamZ || (abs(pc.z) > 12.6);
        if (isSolidRoof) {
          hit.t = tc;
          hit.pos = pc;
          hit.nor = vec3f(0.0, select(1.0, -1.0, rd.y > 0.0), 0.0);
          hit.alb = vec3f(0.56, 0.51, 0.45);
          hit.rough = 0.52;
          hit.metal = 0.0;
          hit.solidId = -2;
        }
      }
    }
  }

  // 3. Outer Gallery Walls (x = +/-15.0, z = +/-15.0) with sunlit clerestory arch windows on x = -15 and z = -15
  if (abs(rd.x) > 1e-6) {
    for (var side = 0; side < 2; side++) {
      let wx = select(-15.0, 15.0, side == 1);
      let tw = (wx - ro.x) / rd.x;
      if (tw > 0.0005 && tw < hit.t) {
        let pw = ro + rd * tw;
        if (pw.y >= 0.0 && pw.y <= 11.2 && abs(pw.z) <= 15.05) {
          // Sunlit arched clerestory windows on left wall (side == 0) & upper bays on right wall
          let bayZ = fract((pw.z + 12.0) * 0.25) * 4.0 - 2.0;
          let inWindow = (pw.y > 4.2 && pw.y < 8.6 && abs(bayZ) < 1.15 && abs(pw.z) < 11.8);
          let archTop = pw.y > 7.45 && (bayZ * bayZ + (pw.y - 7.45) * (pw.y - 7.45) > 1.15 * 1.15);
          if (!(inWindow && !archTop)) {
            let wm = evalWallMat(pw);
            hit.t = tw;
            hit.pos = pw;
            hit.nor = vec3f(select(1.0, -1.0, side == 1), 0.0, 0.0);
            hit.alb = wm.rgb;
            hit.rough = wm.w;
            hit.metal = 0.0;
            hit.solidId = -2;
          }
        }
      }
    }
  }

  if (abs(rd.z) > 1e-6) {
    for (var side = 0; side < 2; side++) {
      let wz = select(-15.0, 15.0, side == 1);
      let tw = (wz - ro.z) / rd.z;
      if (tw > 0.0005 && tw < hit.t) {
        let pw = ro + rd * tw;
        if (pw.y >= 0.0 && pw.y <= 11.2 && abs(pw.x) <= 15.05) {
          // Grand central rose/arch window in back wall (z = -15)
          var cut = false;
          if (side == 0) {
            let dx = pw.x;
            let dy = pw.y - 5.6;
            if (pw.y > 2.2 && pw.y < 5.6 && abs(dx) < 2.6) { cut = true; }
            if (pw.y >= 5.6 && (dx * dx + dy * dy < 2.6 * 2.6)) { cut = true; }
          }
          if (!cut) {
            let wm = evalWallMat(pw);
            hit.t = tw;
            hit.pos = pw;
            hit.nor = vec3f(0.0, 0.0, select(1.0, -1.0, side == 1));
            hit.alb = wm.rgb;
            hit.rough = wm.w;
            hit.metal = 0.0;
            hit.solidId = -2;
          }
        }
      }
    }
  }

  // 4. Central Obsidian-Brass Mirror Plinth (under central kinetic cluster: razor-sharp mirror target!)
  var nBox = vec3f(0.0, 1.0, 0.0);
  let tPlinth = intersectBox(ro, invRd, vec3f(-2.1, 0.0, -3.4), vec3f(2.1, 0.58, 0.4), hit.t, &nBox);
  if (tPlinth > 0.0) {
    hit.t = tPlinth;
    hit.pos = ro + rd * tPlinth;
    hit.nor = nBox;
    let isTop = nBox.y > 0.5;
    hit.alb = select(vec3f(0.58, 0.45, 0.24), vec3f(0.18, 0.20, 0.24), isTop);
    hit.rough = select(0.18, 0.055, isTop);
    hit.metal = select(0.78, 0.88, isTop);
    hit.solidId = -2;
  }

  // 5. Left & Right Arched Colonnades (x = +/-7.8, pillars at z = -10, -6, -2, 2, 6, 10)
  for (var side = 0; side < 2; side++) {
    let cx = select(-7.8, 7.8, side == 1);
    // Quick colonnade corridor AABB cull
    var nTmp = vec3f(0.0);
    let tStrip = intersectBox(ro, invRd, vec3f(cx - 0.82, 0.0, -12.6), vec3f(cx + 0.82, 10.6, 12.6), hit.t, &nTmp);
    if (tStrip > 0.0 || (abs(ro.x - cx) <= 0.82 && ro.y <= 10.6 && abs(ro.z) <= 12.6)) {
      // Upper arch spandrel wall (y in [6.8, 10.6]) with semicircular arch cutouts between pillars
      let tArchBox = intersectBox(ro, invRd, vec3f(cx - 0.48, 6.8, -12.2), vec3f(cx + 0.48, 10.6, 12.2), hit.t, &nBox);
      if (tArchBox > 0.0) {
        let pa = ro + rd * tArchBox;
        let bay = fract((pa.z + 10.0) * 0.25) * 4.0 - 2.0; // bay center at z = -8, -4, 0, 4, 8
        let dy = pa.y - 6.8;
        let inCut = (abs(pa.z) < 10.0) && (bay * bay + dy * dy < 1.52 * 1.52);
        if (!inCut) {
          hit.t = tArchBox;
          hit.pos = pa;
          hit.nor = nBox;
          hit.alb = vec3f(0.72, 0.65, 0.55);
          hit.rough = 0.42;
          hit.metal = 0.0;
          hit.solidId = -2;
        }
      }
      // 6 cylindrical stone columns + plinths per side
      for (var k = 0; k < 6; k++) {
        let cz = -10.0 + f32(k) * 4.0;
        // Plinth
        let tP = intersectBox(ro, invRd, vec3f(cx - 0.72, 0.0, cz - 0.72), vec3f(cx + 0.72, 0.65, cz + 0.72), hit.t, &nBox);
        if (tP > 0.0) {
          hit.t = tP;
          hit.pos = ro + rd * tP;
          hit.nor = nBox;
          hit.alb = vec3f(0.58, 0.52, 0.45);
          hit.rough = 0.34;
          hit.metal = 0.02;
          hit.solidId = -2;
        }
        // Column shaft (exact cylinder y in [0.65, 6.8], r = 0.50)
        let oc = vec2f(ro.x - cx, ro.z - cz);
        let rdxz = vec2f(rd.x, rd.z);
        let a = dot(rdxz, rdxz);
        if (a > 1e-8) {
          let b = dot(oc, rdxz);
          let c = dot(oc, oc) - 0.25; // r^2 = 0.5^2
          let disc = b * b - a * c;
          if (disc > 0.0) {
            let tc = (-b - sqrt(disc)) / a;
            if (tc > 0.0005 && tc < hit.t) {
              let pc = ro + rd * tc;
              if (pc.y >= 0.65 && pc.y <= 6.8) {
                hit.t = tc;
                hit.pos = pc;
                hit.nor = normalize(vec3f(pc.x - cx, 0.0, pc.z - cz));
                hit.alb = vec3f(0.75, 0.69, 0.59);
                hit.rough = 0.36;
                hit.metal = 0.02;
                hit.solidId = -2;
              }
            }
          }
        }
      }
    }
  }

  return hit;
}

// ============================================================ Exact Analytic Ray vs Convex Solid
// Shapes: 0 = oriented ellipsoid, 1 = oriented capsule, 2 = oriented convex box
fn intersectDynSolid(ro: vec3f, rd: vec3f, s: DynSolid, tMax: f32, outN: ptr<function, vec3f>) -> f32 {
  let oc = ro - s.posRad.xyz;
  let rB = s.posRad.w;
  // Fast bounding-sphere rejection
  let bSph = dot(oc, rd);
  let cSph = dot(oc, oc) - rB * rB;
  if (cSph > 0.0 && bSph > 0.0) { return -1.0; }
  let discSph = bSph * bSph - cSph;
  if (discSph < 0.0) { return -1.0; }
  let tSphNear = -bSph - sqrt(discSph);
  if (tSphNear >= tMax) { return -1.0; }

  // Transform ray to solid local frame
  let lro = qInvRot(s.quat, oc);
  let lrd = qInvRot(s.quat, rd);
  let h = s.halfKind.xyz;
  let kind = i32(s.halfKind.w + 0.5);

  if (kind == 0) {
    // Exact oriented ellipsoid
    let invH = vec3f(1.0) / max(h, vec3f(0.02));
    let qro = lro * invH;
    let qrd = lrd * invH;
    let a = dot(qrd, qrd);
    let b = dot(qro, qrd);
    let c = dot(qro, qro) - 1.0;
    let disc = b * b - a * c;
    if (disc < 0.0) { return -1.0; }
    let t = (-b - sqrt(disc)) / a;
    if (t <= 0.0005 || t >= tMax) { return -1.0; }
    let lp = lro + lrd * t;
    let ln = normalize(lp * invH * invH);
    *outN = normalize(qRot(s.quat, ln));
    return t;
  } else if (kind == 1) {
    // Exact oriented capsule along local Y: segment [-seg, +seg], radius r = h.x
    let r = max(h.x, 0.02);
    let seg = max(h.y - r, 0.01);
    var bestT = tMax;
    var bestLN = vec3f(0.0, 1.0, 0.0);
    // Cylinder body
    let a = lrd.x * lrd.x + lrd.z * lrd.z;
    if (a > 1e-8) {
      let b = lro.x * lrd.x + lro.z * lrd.z;
      let c = lro.x * lro.x + lro.z * lro.z - r * r;
      let d = b * b - a * c;
      if (d >= 0.0) {
        let tc = (-b - sqrt(d)) / a;
        if (tc > 0.0005 && tc < bestT) {
          let py = lro.y + lrd.y * tc;
          if (abs(py) <= seg) {
            bestT = tc;
            let lp = lro + lrd * tc;
            bestLN = normalize(vec3f(lp.x, 0.0, lp.z));
          }
        }
      }
    }
    // Endcap spheres
    for (var cap = 0; cap < 2; cap++) {
      let cy = select(-seg, seg, cap == 1);
      let soc = lro - vec3f(0.0, cy, 0.0);
      let bs = dot(soc, lrd);
      let cs = dot(soc, soc) - r * r;
      let ds = bs * bs - cs;
      if (ds >= 0.0) {
        let ts = -bs - sqrt(ds);
        if (ts > 0.0005 && ts < bestT) {
          bestT = ts;
          bestLN = normalize(soc + lrd * ts);
        }
      }
    }
    if (bestT >= tMax) { return -1.0; }
    *outN = normalize(qRot(s.quat, bestLN));
    return bestT;
  } else {
    // Exact oriented convex box with smoothly beveled specular normal near edges
    let invLrd = vec3f(
      select(1.0 / lrd.x, 1e9, abs(lrd.x) < 1e-7),
      select(1.0 / lrd.y, 1e9, abs(lrd.y) < 1e-7),
      select(1.0 / lrd.z, 1e9, abs(lrd.z) < 1e-7)
    );
    var ln = vec3f(0.0, 1.0, 0.0);
    let tb = intersectBox(lro, invLrd, -h, h, tMax, &ln);
    if (tb <= 0.0) { return -1.0; }
    *outN = normalize(qRot(s.quat, ln));
    return tb;
  }
}

// ============================================================ Exact 3D DDA Scene Ray Tracer (Grid + Gallery)
fn traceSceneRay(
  ro: vec3f,
  rd: vec3f,
  tMaxIn: f32,
  solids: ptr<storage, array<DynSolid>, read>,
  cellOffset: ptr<storage, array<u32>, read>,
  cellCount: ptr<storage, array<u32>, read>,
  cellItems: ptr<storage, array<u32>, read>
) -> HitInfo {
  var best = intersectGalleryArch(ro, rd, tMaxIn);

  // Intersect ray with world grid AABB [-16,0,-16]..[16,12,16]
  let invRd = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  let t0 = (WORLD_MIN - ro) * invRd;
  let t1 = (WORLD_MAX - ro) * invRd;
  let tNear = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  let tStart = max(tNear, 0.0005);
  let tEnd = min(tFar, best.t);
  if (tEnd <= tStart) { return best; }

  let pStart = ro + rd * (tStart + 0.0005);
  var cell = clamp(vec3i(floor(pStart - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  let ddaStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let tDelta = abs(invRd);

  let nextBound = WORLD_MIN + vec3f(cell + vec3i(select(0, 1, rd.x >= 0.0), select(0, 1, rd.y >= 0.0), select(0, 1, rd.z >= 0.0)));
  var tMaxV = (nextBound - ro) * invRd;
  if (abs(rd.x) < 1e-7) { tMaxV.x = 1e9; }
  if (abs(rd.y) < 1e-7) { tMaxV.y = 1e9; }
  if (abs(rd.z) < 1e-7) { tMaxV.z = 1e9; }

  var curT = tStart;
  for (var iter = 0; iter < 56; iter++) {
    if (curT >= best.t || curT >= tEnd) { break; }
    let cIdx = u32((cell.y * GRID_DIM.z + cell.z) * GRID_DIM.x + cell.x);
    let cnt = (*cellCount)[cIdx];
    if (cnt > 0u) {
      let base = (*cellOffset)[cIdx];
      let lim = min(cnt, 48u);
      for (var j = 0u; j < lim; j++) {
        let sid = (*cellItems)[base + j];
        let s = (*solids)[sid];
        var sn = vec3f(0.0, 1.0, 0.0);
        let ts = intersectDynSolid(ro, rd, s, best.t, &sn);
        if (ts > 0.0 && ts < best.t) {
          best.t = ts;
          best.pos = ro + rd * ts;
          best.nor = sn;
          best.alb = s.albRough.rgb;
          best.rough = s.albRough.w;
          best.metal = s.emisMetal.w;
          best.emis = s.emisMetal.rgb;
          best.solidId = i32(sid);
        }
      }
    }

    // Advance DDA to next grid cell
    if (tMaxV.x < tMaxV.y) {
      if (tMaxV.x < tMaxV.z) {
        curT = tMaxV.x;
        tMaxV.x += tDelta.x;
        cell.x += ddaStep.x;
        if (cell.x < 0 || cell.x >= GRID_DIM.x) { break; }
      } else {
        curT = tMaxV.z;
        tMaxV.z += tDelta.z;
        cell.z += ddaStep.z;
        if (cell.z < 0 || cell.z >= GRID_DIM.z) { break; }
      }
    } else {
      if (tMaxV.y < tMaxV.z) {
        curT = tMaxV.y;
        tMaxV.y += tDelta.y;
        cell.y += ddaStep.y;
        if (cell.y < 0 || cell.y >= GRID_DIM.y) { break; }
      } else {
        curT = tMaxV.z;
        tMaxV.z += tDelta.z;
        cell.z += ddaStep.z;
        if (cell.z < 0 || cell.z >= GRID_DIM.z) { break; }
      }
    }
  }
  return best;
}

// Fast binary shadow ray (early-out on first hit!)
fn traceShadowVis(
  ro: vec3f,
  rd: vec3f,
  tMaxIn: f32,
  solids: ptr<storage, array<DynSolid>, read>,
  cellOffset: ptr<storage, array<u32>, read>,
  cellCount: ptr<storage, array<u32>, read>,
  cellItems: ptr<storage, array<u32>, read>
) -> f32 {
  let arch = intersectGalleryArch(ro, rd, tMaxIn);
  if (arch.solidId != -1) { return 0.0; }

  let invRd = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  let t0 = (WORLD_MIN - ro) * invRd;
  let t1 = (WORLD_MAX - ro) * invRd;
  let tStart = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), 0.002);
  let tEnd = min(min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)), tMaxIn);
  if (tEnd <= tStart) { return 1.0; }

  let pStart = ro + rd * (tStart + 0.001);
  var cell = clamp(vec3i(floor(pStart - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  let ddaStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let tDelta = abs(invRd);
  let nextBound = WORLD_MIN + vec3f(cell + vec3i(select(0, 1, rd.x >= 0.0), select(0, 1, rd.y >= 0.0), select(0, 1, rd.z >= 0.0)));
  var tMaxV = (nextBound - ro) * invRd;
  if (abs(rd.x) < 1e-7) { tMaxV.x = 1e9; }
  if (abs(rd.y) < 1e-7) { tMaxV.y = 1e9; }
  if (abs(rd.z) < 1e-7) { tMaxV.z = 1e9; }

  var curT = tStart;
  for (var iter = 0; iter < 42; iter++) {
    if (curT >= tEnd) { break; }
    let cIdx = u32((cell.y * GRID_DIM.z + cell.z) * GRID_DIM.x + cell.x);
    let cnt = (*cellCount)[cIdx];
    if (cnt > 0u) {
      let base = (*cellOffset)[cIdx];
      let lim = min(cnt, 36u);
      for (var j = 0u; j < lim; j++) {
        let s = (*solids)[(*cellItems)[base + j]];
        var sn = vec3f(0.0);
        if (intersectDynSolid(ro, rd, s, tEnd, &sn) > 0.0) { return 0.0; }
      }
    }
    if (tMaxV.x < tMaxV.y) {
      if (tMaxV.x < tMaxV.z) {
        curT = tMaxV.x; tMaxV.x += tDelta.x; cell.x += ddaStep.x;
        if (cell.x < 0 || cell.x >= GRID_DIM.x) { break; }
      } else {
        curT = tMaxV.z; tMaxV.z += tDelta.z; cell.z += ddaStep.z;
        if (cell.z < 0 || cell.z >= GRID_DIM.z) { break; }
      }
    } else {
      if (tMaxV.y < tMaxV.z) {
        curT = tMaxV.y; tMaxV.y += tDelta.y; cell.y += ddaStep.y;
        if (cell.y < 0 || cell.y >= GRID_DIM.y) { break; }
      } else {
        curT = tMaxV.z; tMaxV.z += tDelta.z; cell.z += ddaStep.z;
        if (cell.z < 0 || cell.z >= GRID_DIM.z) { break; }
      }
    }
  }
  return 1.0;
}

// Shared GGX direct sun BRDF evaluation
fn evalDirectSunBRDF(n: vec3f, v: vec3f, l: vec3f, alb: vec3f, rough: f32, metal: f32) -> vec3f {
  let ndl = max(dot(n, l), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let ndv = max(dot(n, v), 0.001);
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let f0 = mix(vec3f(0.04), alb, metal);
  let F = fresnelSchlick(vdh, f0);
  let a = max(rough * rough, 0.015);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(PI * denom * denom, 1e-5);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
  let kd = (vec3f(1.0) - F) * (1.0 - metal);
  return (kd * alb * INV_PI + spec) * sunRadiance() * ndl;
}

// Shared secondary-hit exitant radiance (matched identically by both exact rays & 6-face cone voxelizer!)
fn shadeSecondaryHit(
  hit: HitInfo,
  viewDir: vec3f,
  sunDir: vec3f,
  solids: ptr<storage, array<DynSolid>, read>,
  cellOffset: ptr<storage, array<u32>, read>,
  cellCount: ptr<storage, array<u32>, read>,
  cellItems: ptr<storage, array<u32>, read>
) -> vec3f {
  if (hit.solidId == -1) {
    return skyRadiance(-viewDir, sunDir);
  }
  if (dot(hit.emis, vec3f(1.0)) > 0.01) {
    return hit.emis;
  }
  let ndl = max(dot(hit.nor, sunDir), 0.0);
  var sunVis = 0.0;
  if (ndl > 0.0) {
    sunVis = traceShadowVis(hit.pos + hit.nor * 0.025, sunDir, 28.0, solids, cellOffset, cellCount, cellItems);
  }
  let direct = evalDirectSunBRDF(hit.nor, viewDir, sunDir, hit.alb, hit.rough, hit.metal) * sunVis;
  // Subtle deterministic skylight fill + warm floor bounce for 2nd-order energy parity
  let skyFill = mix(vec3f(0.08, 0.075, 0.07), vec3f(0.16, 0.21, 0.28), clamp(hit.nor.y * 0.5 + 0.5, 0.0, 1.0));
  let diffCol = hit.alb * (1.0 - hit.metal * 0.72) * skyFill;
  let specEnv = mix(vec3f(0.04), hit.alb, hit.metal) * skyRadiance(reflect(-viewDir, hit.nor), sunDir) * (0.28 * (1.0 - hit.rough));
  return direct + diffCol + specEnv;
}

// Shared combination of direct + indirect glossy + indirect diffuse into linear HDR radiance
fn combineSurfaceLighting(
  directPlusEmis: vec3f,
  alb: vec3f,
  rough: f32,
  metal: f32,
  n: vec3f,
  v: vec3f,
  indDiff: vec3f,
  indSpec: vec3f
) -> vec3f {
  let ndv = max(dot(n, v), 0.001);
  let f0 = mix(vec3f(0.04), alb, metal);
  // Roughness-attenuated Fresnel (energy-conserving split between specular and diffuse indirect)
  let F = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
  let kd = (vec3f(1.0) - F) * (1.0 - metal);
  return directPlusEmis + kd * alb * indDiff + F * indSpec;
}

// ACES Filmic Tone Mapping + exact sRGB encode (shared across all 5 methods & GT!)
fn acesTonemap(xIn: vec3f, exposure: f32) -> vec3f {
  let x = max(xIn * exposure, vec3f(0.0));
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  let mapped = clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
  // Standard sRGB OETF
  let lo = mapped * 12.92;
  let hi = 1.055 * pow(mapped, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, mapped <= vec3f(0.0031308));
}
`;

// ============================================================ Shared 6-Face Directional Radiance Cone Tracer (Group 1)
export const VCT_SAMPLE_GROUP1_WGSL = /* wgsl */`
@group(1) @binding(0) var voxSmp: sampler;
@group(1) @binding(1) var voxPx: texture_3d<f32>;
@group(1) @binding(2) var voxNx: texture_3d<f32>;
@group(1) @binding(3) var voxPy: texture_3d<f32>;
@group(1) @binding(4) var voxNy: texture_3d<f32>;
@group(1) @binding(5) var voxPz: texture_3d<f32>;
@group(1) @binding(6) var voxNz: texture_3d<f32>;

fn sampleVctDir(p: vec3f, rd: vec3f, mip: f32) -> vec4f {
  let uvw = (p - WORLD_MIN) / (WORLD_MAX - WORLD_MIN);
  if (any(uvw <= vec3f(0.001)) || any(uvw >= vec3f(0.999))) { return vec4f(0.0); }
  let w = rd * rd;
  var sx = vec4f(0.0);
  var sy = vec4f(0.0);
  var sz = vec4f(0.0);
  if (w.x > 1e-4) {
    sx = select(textureSampleLevel(voxNx, voxSmp, uvw, mip), textureSampleLevel(voxPx, voxSmp, uvw, mip), (rd.x < 0.0));
  }
  if (w.y > 1e-4) {
    sy = select(textureSampleLevel(voxNy, voxSmp, uvw, mip), textureSampleLevel(voxPy, voxSmp, uvw, mip), (rd.y < 0.0));
  }
  if (w.z > 1e-4) {
    sz = select(textureSampleLevel(voxNz, voxSmp, uvw, mip), textureSampleLevel(voxPz, voxSmp, uvw, mip), (rd.z < 0.0));
  }
  return sx * w.x + sy * w.y + sz * w.z;
}

// Analytic boundary enclosure radiance when a cone reaches gallery bounds (prevents phantom sky leak through solid stone walls/ceiling!)
fn evalGalleryBoundaryFallback(ro: vec3f, rd: vec3f, sunDir: vec3f) -> vec3f {
  let hit = intersectGalleryArch(ro, rd, 40.0);
  if (hit.solidId == -1) {
    return skyRadiance(rd, sunDir);
  }
  let ndl = max(dot(hit.nor, sunDir), 0.0);
  // Approximate sun transmittance for enclosure bounce (walls/floor/ceiling)
  let sunApprox = select(0.15, 0.55, hit.pos.y < 0.2 || abs(hit.pos.x) > 14.2);
  let skyFill = mix(vec3f(0.08, 0.075, 0.07), vec3f(0.16, 0.21, 0.28), clamp(hit.nor.y * 0.5 + 0.5, 0.0, 1.0));
  return hit.alb * (INV_PI * sunRadiance() * ndl * sunApprox + skyFill);
}

// Deterministic O(log t) anisotropic 6-face directional radiance cone trace (zero RNG!)
fn traceVctCone(ro: vec3f, rd: vec3f, tanHalf: f32, maxDist: f32, sunDir: vec3f, maxSteps: i32, skipFloorSelf: bool) -> vec3f {
  var t = VOX_SIZE * 0.85;
  var rad = vec3f(0.0);
  var trans = 1.0;
  for (var s = 0; s < maxSteps; s++) {
    if (trans < 0.025 || t > maxDist) { break; }
    let p = ro + rd * t;
    let uvw = (p - WORLD_MIN) / (WORLD_MAX - WORLD_MIN);
    if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { break; }
    let diam = max(VOX_SIZE, 2.0 * t * tanHalf);
    let stepLen = max(VOX_SIZE * 0.58, diam * 0.55);
    // Avoid grazing floor cones self-intersecting the 0.5m-thick floor voxel row (iy == 0)
    if (skipFloorSelf && p.y < VOX_SIZE * 1.05 && rd.y >= -0.02) {
      t += stepLen;
      continue;
    }
    let mip = clamp(log2(diam / VOX_SIZE), 0.0, 3.0);
    let smp = sampleVctDir(p, rd, mip);
    if (smp.a > 0.002) {
      let ratio = clamp(stepLen / max(diam, VOX_SIZE * 0.65), 0.25, 2.0);
      let aCorr = 1.0 - pow(max(1.0 - clamp(smp.a, 0.0, 0.999), 0.0), ratio);
      let col = smp.rgb * (aCorr / max(smp.a, 1e-4));
      rad += trans * col;
      trans *= (1.0 - aCorr);
    }
    t += stepLen;
  }
  if (trans > 0.005) {
    rad += trans * evalGalleryBoundaryFallback(ro, rd, sunDir);
  }
  return rad;
}

// 5-cone deterministic diffuse hemisphere GI + 1 specular glossy cone from 6-face pyramid
fn evalVctIndirect(p: vec3f, n: vec3f, v: vec3f, rough: f32, sunDir: vec3f) -> array<vec3f, 2> {
  let basis = buildONB(n);
  let onFloor = (p.y < 0.20 && n.y > 0.85);
  let orig = p + n * (VOX_SIZE * 0.68);

  // 5 hemisphere cones (1 zenith + 4 at 60 deg azimuths) — zero RNG, rock-solid temporal stability!
  let c0 = traceVctCone(orig, n, 0.577, 16.0, sunDir, 10, onFloor);
  let d1 = normalize(basis * vec3f( 0.866025, 0.0, 0.5));
  let d2 = normalize(basis * vec3f(-0.866025, 0.0, 0.5));
  let d3 = normalize(basis * vec3f( 0.0,  0.866025, 0.5));
  let d4 = normalize(basis * vec3f( 0.0, -0.866025, 0.5));
  let c1 = traceVctCone(orig, d1, 0.577, 15.0, sunDir, 9, onFloor);
  let c2 = traceVctCone(orig, d2, 0.577, 15.0, sunDir, 9, onFloor);
  let c3 = traceVctCone(orig, d3, 0.577, 15.0, sunDir, 9, onFloor);
  let c4 = traceVctCone(orig, d4, 0.577, 15.0, sunDir, 9, onFloor);
  let indDiff = c0 * 0.28 + (c1 + c2 + c3 + c4) * 0.18;

  // Glossy specular cone (matched aperture to GGX roughness)
  let rDir = reflect(-v, n);
  let tanSpec = clamp(rough * rough * 1.25 + 0.020, 0.020, 0.65);
  let specOrig = p + n * select(VOX_SIZE * 0.52, VOX_SIZE * 0.25, onFloor);
  let indSpec = traceVctCone(specOrig, rDir, tanSpec, 24.0, sunDir, 16, onFloor);

  var outArr: array<vec3f, 2>;
  outArr[0] = indDiff;
  outArr[1] = indSpec;
  return outArr;
}
`;

// ============================================================ 1. Live GPU Solid Update & Uniform Grid Builder
export const SHADER_UPDATE_SOLIDS = SHARED_SCENE_WGSL + /* wgsl */`
struct SolidInit {
  orbitA: vec4f,
  orbitB: vec4f,
  baseExt: vec4f,
  matCol: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> initBuf: array<SolidInit>;
@group(0) @binding(2) var<storage, read_write> solids: array<DynSolid>;

fn quatFromEuler(yaw: f32, pitch: f32, roll: f32) -> vec4f {
  let cy = cos(yaw * 0.5);   let sy = sin(yaw * 0.5);
  let cp = cos(pitch * 0.5); let sp = sin(pitch * 0.5);
  let cr = cos(roll * 0.5);  let sr = sin(roll * 0.5);
  return normalize(vec4f(
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
    cr * cp * cy + sr * sp * sy
  ));
}

fn evalSolidAt(si: SolidInit, t: f32, outPos: ptr<function, vec3f>, outQ: ptr<function, vec4f>, outHalf: ptr<function, vec3f>) {
  let spd = si.orbitA.w;
  let ph = si.orbitB.x;
  let bob = si.orbitB.y;
  let orad = si.orbitB.z;
  let ang = ph + t * spd;

  var p = vec3f(
    si.orbitA.x + cos(ang) * orad,
    si.orbitA.y + sin(ang * 1.35 + ph) * bob,
    si.orbitA.z + sin(ang) * orad
  );
  // Keep strictly inside gallery bounds & clear of floor
  p.x = clamp(p.x, -14.1, 14.1);
  p.y = clamp(p.y, 0.42, 10.4);
  p.z = clamp(p.z, -14.1, 14.1);

  // Smooth periodic morphing of convex solid aspect ratios
  let mAmp = si.baseExt.w;
  let m1 = 1.0 + mAmp * sin(t * 1.8 + ph * 2.1);
  let m2 = 1.0 + mAmp * cos(t * 1.5 + ph * 1.7);
  let m3 = 1.0 / sqrt(max(m1 * m2, 0.4));
  let h = si.baseExt.xyz * vec3f(m1, m2, m3);

  let q = quatFromEuler(ph + t * spd * 1.25, ph * 0.7 + t * spd * 0.85, t * spd * 0.55);
  *outPos = p;
  *outQ = q;
  *outHalf = h;
}

@compute @workgroup_size(64)
fn csUpdateSolids(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= NUM_SOLIDS) { return; }
  let si = initBuf[i];
  let tNow = su.camPos.w;
  let tPrev = su.prevCamPos.w;

  var pos = vec3f(0.0); var q = vec4f(0.0, 0.0, 0.0, 1.0); var h = vec3f(0.2);
  var pPos = vec3f(0.0); var pQ = vec4f(0.0, 0.0, 0.0, 1.0); var pH = vec3f(0.2);
  evalSolidAt(si, tNow, &pos, &q, &h);
  evalSolidAt(si, tPrev, &pPos, &pQ, &pH);

  let rawKind = u32(si.orbitB.w + 0.5);
  let kind = f32(rawKind & 15u);
  let kindU = rawKind & 15u;
  let isEmit = (rawKind >= 16u);
  var boundR = length(h) + 0.02;
  if (kindU == 0u) {
    boundR = max(max(h.x, h.y), h.z) + 0.02;
  } else if (kindU == 1u) {
    boundR = max(h.y, h.x + 0.01) + 0.02;
  }

  let packedRM = si.matCol.w;
  let mInt = floor(packedRM / 4096.0);
  let rInt = packedRM - mInt * 4096.0;
  let rough = clamp(rInt / 4095.0, 0.04, 0.95);
  let metal = clamp(mInt / 4095.0, 0.0, 1.0);

  var ds: DynSolid;
  ds.posRad = vec4f(pos, boundR);
  ds.quat = q;
  ds.halfKind = vec4f(h, kind);
  ds.albRough = vec4f(select(si.matCol.rgb, vec3f(1.0), isEmit), rough);
  ds.emisMetal = vec4f(select(vec3f(0.0), si.matCol.rgb, isEmit), metal);
  ds.prevPos = vec4f(pPos, boundR);
  ds.prevQuat = pQ;
  ds.prevHalf = vec4f(pH, kind);
  solids[i] = ds;
}
`;

export const SHADER_GRID_BUILD = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(1) var<storage, read_write> cellCount: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellCursor: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> cellItems: array<u32>;
@group(0) @binding(5) var<storage, read_write> blockTotals: array<u32>;

@compute @workgroup_size(64)
fn csGridClear(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= 12288u) { return; }
  atomicStore(&cellCount[i], 0u);
}

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= NUM_SOLIDS) { return; }
  let pr = solids[i].posRad;
  let r = pr.w + 0.03;
  let cMin = clamp(vec3i(floor(pr.xyz - vec3f(r) - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  let cMax = clamp(vec3i(floor(pr.xyz + vec3f(r) - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  for (var y = cMin.y; y <= cMax.y; y++) {
    for (var z = cMin.z; z <= cMax.z; z++) {
      for (var x = cMin.x; x <= cMax.x; x++) {
        let cIdx = u32((y * GRID_DIM.z + z) * GRID_DIM.x + x);
        atomicAdd(&cellCount[cIdx], 1u);
      }
    }
  }
}

var<workgroup> wgScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let gi = wid.x * 256u + lid.x;
  let val = select(0u, atomicLoad(&cellCount[gi]), gi < 12288u);
  wgScan[lid.x] = val;
  workgroupBarrier();

  // Hillis-Steele inclusive scan (strictly uniform barriers)
  for (var off = 1u; off < 256u; off = off << 1u) {
    let addV = select(0u, wgScan[lid.x - off], lid.x >= off);
    workgroupBarrier();
    wgScan[lid.x] += addV;
    workgroupBarrier();
  }
  let incl = wgScan[lid.x];
  if (gi < 12288u) {
    cellOffset[gi] = incl - val; // exclusive offset inside block
  }
  if (lid.x == 255u) {
    blockTotals[wid.x] = incl;
  }
}

var<workgroup> wgBlocks: array<u32, 64>;

@compute @workgroup_size(64)
fn csScanBlockTotals(@builtin(local_invocation_id) lid: vec3u) {
  let val = select(0u, blockTotals[lid.x], lid.x < 48u);
  wgBlocks[lid.x] = val;
  workgroupBarrier();
  for (var off = 1u; off < 64u; off = off << 1u) {
    let addV = select(0u, wgBlocks[lid.x - off], lid.x >= off);
    workgroupBarrier();
    wgBlocks[lid.x] += addV;
    workgroupBarrier();
  }
  if (lid.x < 48u) {
    blockTotals[lid.x] = wgBlocks[lid.x] - val;
  }
}

@compute @workgroup_size(256)
fn csAddBlockOffsets(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let gi = wid.x * 256u + lid.x;
  if (gi >= 12288u) { return; }
  let off = cellOffset[gi] + blockTotals[wid.x];
  cellOffset[gi] = off;
  atomicStore(&cellCursor[gi], off);
}

@compute @workgroup_size(64)
fn csGridScatter(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= NUM_SOLIDS) { return; }
  let pr = solids[i].posRad;
  let r = pr.w + 0.03;
  let cMin = clamp(vec3i(floor(pr.xyz - vec3f(r) - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  let cMax = clamp(vec3i(floor(pr.xyz + vec3f(r) - WORLD_MIN)), vec3i(0), GRID_DIM - vec3i(1));
  for (var y = cMin.y; y <= cMax.y; y++) {
    for (var z = cMin.z; z <= cMax.z; z++) {
      for (var x = cMin.x; x <= cMax.x; x++) {
        let cIdx = u32((y * GRID_DIM.z + z) * GRID_DIM.x + x);
        let slot = atomicAdd(&cellCursor[cIdx], 1u);
        if (slot < MAX_CELL_ITEMS) {
          cellItems[slot] = i;
        }
      }
    }
  }
}
`;

// ============================================================ 2. Live 6-Face Directional Radiance Cone Pyramid (64x24x64, 4 Mips)
const VOXELIZE_CORE_WGSL = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;

// Evaluate exact gallery architecture occupancy inside voxel centered at p
fn evalArchVoxel(p: vec3f, outAlb: ptr<function, vec3f>, outNor: ptr<function, vec3f>, outRough: ptr<function, f32>, outMetal: ptr<function, f32>) -> f32 {
  let halfV = VOX_SIZE * 0.5;
  // Floor
  if (p.y < VOX_SIZE * 0.85) {
    let fm = evalFloorMat(vec3f(p.x, 0.0, p.z));
    *outAlb = fm.rgb; *outNor = vec3f(0.0, 1.0, 0.0); *outRough = fm.w; *outMetal = 0.06;
    return 1.0;
  }
  // Ceiling beams / solid roof
  if (p.y > 11.2 - halfV) {
    let inSkylightX = abs(p.x) < 6.8;
    let beamZ = abs(fract((p.z + 1.0) * 0.25) - 0.5) < 0.14;
    if ((!inSkylightX) || beamZ || abs(p.z) > 12.6) {
      *outAlb = vec3f(0.56, 0.51, 0.45); *outNor = vec3f(0.0, -1.0, 0.0); *outRough = 0.52; *outMetal = 0.0;
      return 0.95;
    }
  }
  // Outer walls X
  if (abs(p.x) > 14.65) {
    let bayZ = fract((p.z + 12.0) * 0.25) * 4.0 - 2.0;
    let inWin = (p.y > 4.2 && p.y < 8.6 && abs(bayZ) < 1.15 && abs(p.z) < 11.8);
    let archTop = p.y > 7.45 && (bayZ * bayZ + (p.y - 7.45) * (p.y - 7.45) > 1.15 * 1.15);
    if (!(inWin && !archTop)) {
      let wm = evalWallMat(p);
      *outAlb = wm.rgb; *outNor = vec3f(-sign(p.x), 0.0, 0.0); *outRough = wm.w; *outMetal = 0.0;
      return 1.0;
    }
  }
  // Outer walls Z
  if (abs(p.z) > 14.65) {
    var cut = false;
    if (p.z < 0.0) {
      let dy = p.y - 5.6;
      if (p.y > 2.2 && p.y < 5.6 && abs(p.x) < 2.6) { cut = true; }
      if (p.y >= 5.6 && (p.x * p.x + dy * dy < 2.6 * 2.6)) { cut = true; }
    }
    if (!cut) {
      let wm = evalWallMat(p);
      *outAlb = wm.rgb; *outNor = vec3f(0.0, 0.0, -sign(p.z)); *outRough = wm.w; *outMetal = 0.0;
      return 1.0;
    }
  }
  // Central plinth
  if (abs(p.x) < 2.15 && p.y < 0.75 && p.z > -3.45 && p.z < 0.45) {
    *outAlb = vec3f(0.24, 0.24, 0.26); *outNor = vec3f(0.0, 1.0, 0.0); *outRough = 0.08; *outMetal = 0.85;
    return 0.92;
  }
  // Left & Right Colonnade pillars & upper arches
  let ax = abs(p.x);
  if (abs(ax - 7.8) < 0.82 && abs(p.z) < 12.4 && p.y < 10.65) {
    if (p.y >= 6.75 && abs(ax - 7.8) < 0.58) {
      let bay = fract((p.z + 10.0) * 0.25) * 4.0 - 2.0;
      let dy = p.y - 6.8;
      let inCut = (abs(p.z) < 10.0) && (bay * bay + dy * dy < 1.52 * 1.52);
      if (!inCut) {
        *outAlb = vec3f(0.72, 0.65, 0.55); *outNor = vec3f(-sign(p.x), 0.0, 0.0); *outRough = 0.42; *outMetal = 0.0;
        return 0.92;
      }
    }
    if (p.y < 6.85) {
      let iz = clamp(round((p.z + 10.0) * 0.25), 0.0, 5.0);
      let cz = -10.0 + iz * 4.0;
      let dCol = length(vec2f(ax - 7.8, p.z - cz));
      if (dCol < 0.68) {
        *outAlb = vec3f(0.75, 0.69, 0.59);
        *outNor = normalize(vec3f(sign(p.x) * (ax - 7.8), 0.05, p.z - cz));
        *outRough = 0.36; *outMetal = 0.02;
        return clamp((0.72 - dCol) * 3.0, 0.0, 0.95);
      }
    }
  }
  return 0.0;
}

fn evalVoxel6Faces(id: vec3u) -> array<vec4f, 6> {
  let p = WORLD_MIN + (vec3f(id) + vec3f(0.5)) * VOX_SIZE;
  let sunDir = su.sunDir.xyz;

  // Accumulate premultiplied radiance & alpha into 6 directional faces (+X, -X, +Y, -Y, +Z, -Z)
  var fPx = vec4f(0.0); var fNx = vec4f(0.0);
  var fPy = vec4f(0.0); var fNy = vec4f(0.0);
  var fPz = vec4f(0.0); var fNz = vec4f(0.0);

  // 1. Static gallery architecture at this voxel (EXACT premultiplied alpha!)
  var aAlb = vec3f(0.0); var aNor = vec3f(0.0, 1.0, 0.0); var aRough = 0.5; var aMetal = 0.0;
  let aCov = evalArchVoxel(p, &aAlb, &aNor, &aRough, &aMetal);
  if (aCov > 0.005) {
    let ndl = max(dot(aNor, sunDir), 0.0);
    var sunVis = 0.0;
    if (ndl > 0.0) {
      sunVis = traceShadowVis(p + aNor * 0.30, sunDir, 28.0, &solids, &cellOffset, &cellCount, &cellItems);
    }
    let skyFill = mix(vec3f(0.08, 0.075, 0.07), vec3f(0.16, 0.21, 0.28), clamp(aNor.y * 0.5 + 0.5, 0.0, 1.0));
    let baseRad = (aAlb * INV_PI * sunRadiance() * ndl * sunVis + aAlb * skyFill);
    let aPx = aCov * clamp(max( aNor.x, 0.28), 0.0, 1.0);
    let aNx = aCov * clamp(max(-aNor.x, 0.28), 0.0, 1.0);
    let aPy = aCov * clamp(max( aNor.y, 0.28), 0.0, 1.0);
    let aNy = aCov * clamp(max(-aNor.y, 0.28), 0.0, 1.0);
    let aPz = aCov * clamp(max( aNor.z, 0.28), 0.0, 1.0);
    let aNz = aCov * clamp(max(-aNor.z, 0.28), 0.0, 1.0);
    fPx = vec4f(baseRad * aPx, aPx);
    fNx = vec4f(baseRad * aNx, aNx);
    fPy = vec4f(baseRad * aPy, aPy);
    fNy = vec4f(baseRad * aNy, aNy);
    fPz = vec4f(baseRad * aPz, aPz);
    fNz = vec4f(baseRad * aNz, aNz);
  }

  // 2. Dynamic solids & emitters residing in the corresponding 32x12x32 uniform grid cell (ZERO atomics, ZERO races!)
  let cell = vec3i(id) >> vec3u(1u);
  let cIdx = u32((cell.y * GRID_DIM.z + cell.z) * GRID_DIM.x + cell.x);
  let cnt = cellCount[cIdx];
  if (cnt > 0u) {
    let base = cellOffset[cIdx];
    let lim = min(cnt, 48u);
    for (var j = 0u; j < lim; j++) {
      let s = solids[cellItems[base + j]];
      let d = length(p - s.posRad.xyz);
      let rEff = s.posRad.w + VOX_SIZE * 0.38;
      if (d < rEff) {
        let cov = clamp((rEff - d) / (VOX_SIZE * 0.65), 0.0, 1.0);
        let areaFrac = clamp((PI * s.posRad.w * s.posRad.w) / (VOX_SIZE * VOX_SIZE), 0.08, 0.92);
        let smoothCov = cov * cov * (3.0 - 2.0 * cov) * areaFrac;
        let isEmit = dot(s.emisMetal.rgb, vec3f(1.0)) > 0.01;
        if (isEmit) {
          let emitA = clamp(smoothCov * 0.85, 0.0, 0.92);
          let premul = s.emisMetal.rgb * emitA;
          fPx = vec4f(fPx.rgb + premul * (1.0 - fPx.a), clamp(fPx.a + emitA * (1.0 - fPx.a), 0.0, 1.0));
          fNx = vec4f(fNx.rgb + premul * (1.0 - fNx.a), clamp(fNx.a + emitA * (1.0 - fNx.a), 0.0, 1.0));
          fPy = vec4f(fPy.rgb + premul * (1.0 - fPy.a), clamp(fPy.a + emitA * (1.0 - fPy.a), 0.0, 1.0));
          fNy = vec4f(fNy.rgb + premul * (1.0 - fNy.a), clamp(fNy.a + emitA * (1.0 - fNy.a), 0.0, 1.0));
          fPz = vec4f(fPz.rgb + premul * (1.0 - fPz.a), clamp(fPz.a + emitA * (1.0 - fPz.a), 0.0, 1.0));
          fNz = vec4f(fNz.rgb + premul * (1.0 - fNz.a), clamp(fNz.a + emitA * (1.0 - fNz.a), 0.0, 1.0));
        } else {
          let alb = s.albRough.rgb;
          let metal = s.emisMetal.w;
          let rough = s.albRough.w;
          let skyTop = vec3f(0.16, 0.21, 0.28);
          let skyBot = vec3f(0.08, 0.075, 0.07);
          let sunLit = sunRadiance() * INV_PI * 0.68;
          let specBoost = mix(vec3f(0.04), alb, metal) * (0.28 * (1.0 - rough));
          let diffBase = alb * (1.0 - metal * 0.72);

          let rPx = diffBase * (sunLit * max( sunDir.x, 0.0) + 0.5 * (skyTop + skyBot)) + specBoost * skyRadiance(vec3f( 1.0, 0.25, 0.0), sunDir);
          let rNx = diffBase * (sunLit * max(-sunDir.x, 0.0) + 0.5 * (skyTop + skyBot)) + specBoost * skyRadiance(vec3f(-1.0, 0.25, 0.0), sunDir);
          let rPy = diffBase * (sunLit * max( sunDir.y, 0.0) + skyTop) + specBoost * skyRadiance(vec3f(0.0, 1.0, 0.0), sunDir);
          let rNy = diffBase * (sunLit * max(-sunDir.y, 0.0) + skyBot) + specBoost * vec3f(0.14, 0.13, 0.12);
          let rPz = diffBase * (sunLit * max( sunDir.z, 0.0) + 0.5 * (skyTop + skyBot)) + specBoost * skyRadiance(vec3f(0.0, 0.25,  1.0), sunDir);
          let rNz = diffBase * (sunLit * max(-sunDir.z, 0.0) + 0.5 * (skyTop + skyBot)) + specBoost * skyRadiance(vec3f(0.0, 0.25, -1.0), sunDir);

          fPx = vec4f(fPx.rgb + rPx * smoothCov * (1.0 - fPx.a), clamp(fPx.a + smoothCov * (1.0 - fPx.a), 0.0, 1.0));
          fNx = vec4f(fNx.rgb + rNx * smoothCov * (1.0 - fNx.a), clamp(fNx.a + smoothCov * (1.0 - fNx.a), 0.0, 1.0));
          fPy = vec4f(fPy.rgb + rPy * smoothCov * (1.0 - fPy.a), clamp(fPy.a + smoothCov * (1.0 - fPy.a), 0.0, 1.0));
          fNy = vec4f(fNy.rgb + rNy * smoothCov * (1.0 - fNy.a), clamp(fNy.a + smoothCov * (1.0 - fNy.a), 0.0, 1.0));
          fPz = vec4f(fPz.rgb + rPz * smoothCov * (1.0 - fPz.a), clamp(fPz.a + smoothCov * (1.0 - fPz.a), 0.0, 1.0));
          fNz = vec4f(fNz.rgb + rNz * smoothCov * (1.0 - fNz.a), clamp(fNz.a + smoothCov * (1.0 - fNz.a), 0.0, 1.0));
        }
      }
    }
  }

  var outArr: array<vec4f, 6>;
  outArr[0] = fPx; outArr[1] = fNx;
  outArr[2] = fPy; outArr[3] = fNy;
  outArr[4] = fPz; outArr[5] = fNz;
  return outArr;
}
`;

// Single-pass 6-face voxelizer (used when adapter supports maxStorageTexturesPerShaderStage >= 6)
export const SHADER_VOXELIZE_PYRAMID = VOXELIZE_CORE_WGSL + /* wgsl */`
@group(1) @binding(0) var outPx: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var outNx: texture_storage_3d<rgba16float, write>;
@group(1) @binding(2) var outPy: texture_storage_3d<rgba16float, write>;
@group(1) @binding(3) var outNy: texture_storage_3d<rgba16float, write>;
@group(1) @binding(4) var outPz: texture_storage_3d<rgba16float, write>;
@group(1) @binding(5) var outNz: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csVoxelizeBase(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(VOX_DIM.x) || id.y >= u32(VOX_DIM.y) || id.z >= u32(VOX_DIM.z)) { return; }
  let faces = evalVoxel6Faces(id);
  let coord = vec3i(id);
  textureStore(outPx, coord, faces[0]);
  textureStore(outNx, coord, faces[1]);
  textureStore(outPy, coord, faces[2]);
  textureStore(outNy, coord, faces[3]);
  textureStore(outPz, coord, faces[4]);
  textureStore(outNz, coord, faces[5]);
}
`;

// Universal 3-storage-texture fallback (guaranteed WebGPU minimum limit = 4 storage textures/stage!)
export const SHADER_VOXELIZE_PYRAMID_SPLIT = VOXELIZE_CORE_WGSL + /* wgsl */`
@group(1) @binding(0) var outA: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var outB: texture_storage_3d<rgba16float, write>;
@group(1) @binding(2) var outC: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csVoxelizeBaseA(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(VOX_DIM.x) || id.y >= u32(VOX_DIM.y) || id.z >= u32(VOX_DIM.z)) { return; }
  let faces = evalVoxel6Faces(id);
  let coord = vec3i(id);
  textureStore(outA, coord, faces[0]);
  textureStore(outB, coord, faces[1]);
  textureStore(outC, coord, faces[2]);
}

@compute @workgroup_size(4, 4, 4)
fn csVoxelizeBaseB(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(VOX_DIM.x) || id.y >= u32(VOX_DIM.y) || id.z >= u32(VOX_DIM.z)) { return; }
  let faces = evalVoxel6Faces(id);
  let coord = vec3i(id);
  textureStore(outA, coord, faces[3]);
  textureStore(outB, coord, faces[4]);
  textureStore(outC, coord, faces[5]);
}
`;

export const SHADER_VCT_MIP = /* wgsl */`
struct MipCfg { dstX: u32, dstY: u32, dstZ: u32, faceIdx: u32 };
@group(0) @binding(0) var<uniform> mc: MipCfg;
@group(0) @binding(1) var srcTex: texture_3d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_3d<rgba16float, write>;

fn overPair(front: vec4f, back: vec4f) -> vec4f {
  let tr = max(0.0, 1.0 - front.a);
  return vec4f(front.rgb + tr * back.rgb, front.a + tr * back.a);
}

@compute @workgroup_size(4, 2, 4)
fn csVctMipFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= mc.dstX || id.y >= mc.dstY || id.z >= mc.dstZ) { return; }
  let p = vec3i(id) * 2;
  let c000 = textureLoad(srcTex, p + vec3i(0, 0, 0), 0);
  let c100 = textureLoad(srcTex, p + vec3i(1, 0, 0), 0);
  let c010 = textureLoad(srcTex, p + vec3i(0, 1, 0), 0);
  let c110 = textureLoad(srcTex, p + vec3i(1, 1, 0), 0);
  let c001 = textureLoad(srcTex, p + vec3i(0, 0, 1), 0);
  let c101 = textureLoad(srcTex, p + vec3i(1, 0, 1), 0);
  let c011 = textureLoad(srcTex, p + vec3i(0, 1, 1), 0);
  let c111 = textureLoad(srcTex, p + vec3i(1, 1, 1), 0);

  var acc = vec4f(0.0);
  let f = mc.faceIdx;
  if (f == 0u) {
    acc = 0.25 * (overPair(c100, c000) + overPair(c110, c010) + overPair(c101, c001) + overPair(c111, c011));
  } else if (f == 1u) {
    acc = 0.25 * (overPair(c000, c100) + overPair(c010, c110) + overPair(c001, c101) + overPair(c011, c111));
  } else if (f == 2u) {
    acc = 0.25 * (overPair(c010, c000) + overPair(c110, c100) + overPair(c011, c001) + overPair(c111, c101));
  } else if (f == 3u) {
    acc = 0.25 * (overPair(c000, c010) + overPair(c100, c110) + overPair(c001, c011) + overPair(c101, c111));
  } else if (f == 4u) {
    acc = 0.25 * (overPair(c001, c000) + overPair(c101, c100) + overPair(c011, c010) + overPair(c111, c110));
  } else {
    acc = 0.25 * (overPair(c000, c001) + overPair(c100, c101) + overPair(c010, c011) + overPair(c110, c111));
  }
  textureStore(dstTex, vec3i(id), acc);
}
`;

// ============================================================ 3. Shared Primary G-Buffer + Exact Direct Sun + Exact Motion Vectors
export const SHADER_PRIMARY_GBUFFER = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;

@group(1) @binding(0) var gbDirect: texture_storage_2d<rgba16float, write>; // rgb=direct+emis, a=hitT (-1=sky)
@group(1) @binding(1) var gbNormRough: texture_storage_2d<rgba16float, write>; // xyz=normal, w=rough
@group(1) @binding(2) var gbAlbMetal: texture_storage_2d<rgba8unorm, write>;   // rgb=albedo, a=metal
@group(1) @binding(3) var gbMotion: texture_storage_2d<rgba16float, write>;    // xy=prevUV - curUV

fn projectPrevUV(su: SceneU, worldP: vec3f) -> vec2f {
  let d = worldP - su.prevCamPos.xyz;
  let z = dot(d, su.prevCamFwd.xyz);
  if (z <= 0.01) { return vec2f(-2.0, -2.0); }
  let x = dot(d, su.prevCamRight.xyz) / (z * su.prevCamRight.w);
  let y = dot(d, su.prevCamUp.xyz) / (z * su.prevCamUp.w);
  return vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
}

@compute @workgroup_size(8, 8)
fn csPrimaryGBuffer(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (id.x >= w || id.y >= h) { return; }

  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let rd = camRayDir(su, uv);
  let ro = su.camPos.xyz;
  let hit = traceSceneRay(ro, rd, 64.0, &solids, &cellOffset, &cellCount, &cellItems);

  let coord = vec2i(id.xy);
  if (hit.solidId == -1) {
    let sky = skyRadiance(rd, su.sunDir.xyz);
    textureStore(gbDirect, coord, vec4f(sky, -1.0));
    textureStore(gbNormRough, coord, vec4f(0.0, 1.0, 0.0, 1.0));
    textureStore(gbAlbMetal, coord, vec4f(0.0, 0.0, 0.0, 0.0));
    let prevUv = projectPrevUV(su, ro + rd * 50.0);
    textureStore(gbMotion, coord, vec4f(prevUv - uv, 0.0, 0.0));
    return;
  }

  let isEmit = dot(hit.emis, vec3f(1.0)) > 0.01;
  var direct = hit.emis;
  if (!isEmit) {
    let ndl = max(dot(hit.nor, su.sunDir.xyz), 0.0);
    var sunVis = 0.0;
    if (ndl > 0.0) {
      sunVis = traceShadowVis(hit.pos + hit.nor * 0.02, su.sunDir.xyz, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
    }
    direct = evalDirectSunBRDF(hit.nor, -rd, su.sunDir.xyz, hit.alb, hit.rough, hit.metal) * sunVis;
  }

  // Exact world-space previous position for moving solids (exact motion vector for TAA baselines!)
  var prevWorld = hit.pos;
  if (hit.solidId >= 0) {
    let s = solids[u32(hit.solidId)];
    let localP = qInvRot(s.quat, hit.pos - s.posRad.xyz);
    let ratio = s.prevHalf.xyz / max(s.halfKind.xyz, vec3f(0.01));
    prevWorld = s.prevPos.xyz + qRot(s.prevQuat, localP * ratio);
  }
  let prevUv = projectPrevUV(su, prevWorld);

  textureStore(gbDirect, coord, vec4f(direct, select(hit.t, -2.0, isEmit)));
  textureStore(gbNormRough, coord, vec4f(hit.nor, hit.rough));
  textureStore(gbAlbMetal, coord, vec4f(clamp(hit.alb, vec3f(0.0), vec3f(1.0)), hit.metal));
  textureStore(gbMotion, coord, vec4f(prevUv - uv, 0.0, 0.0));
}
`;

// ============================================================ 4. GPU Work-Compaction: Active Foveal / Parafoveal / Peripheral Tile Lists
export const SHADER_TILE_COMPACT = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read_write> tileCounts: array<atomic<u32>>; // [0]=fovea, [1]=para, [2]=periph
@group(0) @binding(2) var<storage, read_write> foveaTiles: array<u32>;
@group(0) @binding(3) var<storage, read_write> paraTiles: array<u32>;
@group(0) @binding(4) var<storage, read_write> periphTiles: array<u32>;

@compute @workgroup_size(64)
fn csTileClear(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < 4u) {
    atomicStore(&tileCounts[id.x], 0u);
  }
}

@compute @workgroup_size(8, 8)
fn csClassifyFovealTiles(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  let tilesX = (w + 7u) >> 3u;
  let tilesY = (h + 7u) >> 3u;
  if (id.x >= tilesX || id.y >= tilesY) { return; }

  // Find minimum AND maximum angular eccentricity over the 4 corners + closest point of this 8x8 tile
  let x0 = f32(id.x * 8u);
  let y0 = f32(id.y * 8u);
  let x1 = min(x0 + 8.0, f32(w));
  let y1 = min(y0 + 8.0, f32(h));
  let gxPx = su.gazeParams.x * f32(w);
  let gyPx = su.gazeParams.y * f32(h);
  let cx = clamp(gxPx, x0, x1);
  let cy = clamp(gyPx, y0, y1);
  let invSz = vec2f(1.0 / f32(w), 1.0 / f32(h));

  let tC  = pixelEccentricityRad(su, vec2f(cx, cy) * invSz);
  let t00 = pixelEccentricityRad(su, vec2f(x0 + 0.5, y0 + 0.5) * invSz);
  let t10 = pixelEccentricityRad(su, vec2f(x1 - 0.5, y0 + 0.5) * invSz);
  let t01 = pixelEccentricityRad(su, vec2f(x0 + 0.5, y1 - 0.5) * invSz);
  let t11 = pixelEccentricityRad(su, vec2f(x1 - 0.5, y1 - 0.5) * invSz);
  let minTheta = min(tC, min(min(t00, t10), min(t01, t11)));
  let maxTheta = max(tC, max(max(t00, t10), max(t01, t11)));

  let basePacked = ((id.y & 0xfffu) << 12u) | (id.x & 0xfffu);
  let foveaRad = su.gazeAngles.x;
  let paraRad = su.gazeAngles.y;

  // Exact seam-free 3-tier work compaction:
  //   Pure Fovea tiles (maxTheta <= foveaRad): EVERY pixel has wRay==1.0 -> pure 8-spp sample-parallel rays, ZERO VCT registers!
  //   Parafovea/Boundary tiles (minTheta <= paraRad):
  //     tier=2 (straddling foveaRad): 8-spp rays smoothly C2-feathered into 6-face cones right at theta=5.5 deg (zero tile step!)
  //     tier=1 (inner parafovea): 4-spp rays smoothly C2-feathered into 6-face cones!
  //     tier=0 (outer parafovea): 2-spp rays smoothly C2-feathered into 6-face cones!
  //   Periphery tiles (minTheta > paraRad): 100% pure deterministic 6-face cones, ZERO ray tracing, ZERO RNG!
  if (maxTheta <= foveaRad) {
    let slot = atomicAdd(&tileCounts[0u], 1u);
    foveaTiles[slot] = basePacked;
  } else if (minTheta <= paraRad) {
    let tileCenterUv = vec2f(0.5 * (x0 + x1), 0.5 * (y0 + y1)) * invSz;
    let tileW = foveaRayWeight(pixelEccentricityRad(su, tileCenterUv), foveaRad, paraRad);
    let tier = select(select(0u, 1u, tileW > 0.35), 2u, minTheta <= foveaRad);
    let slot = atomicAdd(&tileCounts[1u], 1u);
    paraTiles[slot] = (tier << 24u) | basePacked;
  } else {
    let slot = atomicAdd(&tileCounts[2u], 1u);
    periphTiles[slot] = basePacked;
  }
}
`;

// Dedicated tiny pass writing indirect dispatch args (all 5 entries in one 80-byte buffer at offsets 0,16,32,48,64):
//   [0..2]   indFovea    = [foveaCount, 4, 1]  (4x4x4 sample-parallel workgroups -> 4x occupancy!)
//   [4..6]   indPara     = [paraCount,  4, 1]  (4x4x2 sample-parallel workgroups -> 2x occupancy!)
//   [8..10]  indPeriph   = [periphCount,1, 1]  (8x8 workgroups)
//   [12..14] indFovea8x8 = [foveaCount, 1, 1]  (8x8 workgroups for foveal spatial polish & VRS overlay)
//   [16..18] indPara8x8  = [paraCount,  1, 1]  (8x8 workgroups for parafoveal spatial polish & VRS overlay)
export const SHADER_BUILD_INDIRECT = /* wgsl */`
@group(0) @binding(0) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(1) var<storage, read_write> indArgs: array<u32>;

@compute @workgroup_size(1)
fn csBuildIndirectArgs() {
  let nF = tileCounts[0];
  let nP = tileCounts[1];
  let nO = tileCounts[2];
  indArgs[0]  = nF; indArgs[1]  = 4u; indArgs[2]  = 1u; indArgs[3]  = 0u;
  indArgs[4]  = nP; indArgs[5]  = 4u; indArgs[6]  = 1u; indArgs[7]  = 0u;
  indArgs[8]  = nO; indArgs[9]  = 1u; indArgs[10] = 1u; indArgs[11] = 0u;
  indArgs[12] = nF; indArgs[13] = 1u; indArgs[14] = 1u; indArgs[15] = 0u;
  indArgs[16] = nP; indArgs[17] = 1u; indArgs[18] = 1u; indArgs[19] = 0u;
}
`;

// ============================================================ 5. Method 1: Foveated Ray-Core + Peripheral Cone Pyramid (3 Compacted Passes + Compacted Foveal Spatial Polish)
// Pass 5a: Pure Fovea Tiles (sample-parallel 4x4x4 workgroups, unbiased material-adaptive 16 rays/px = 8-spp equivalent, ZERO VCT registers!)
// Pass 5b: Parafovea/Boundary Tiles (sample-parallel 4x4x2 workgroups, 8-spp straddle / 4->2 spp parafovea smoothly C2-feathered into 6-face cones!)
// Pass 5c: Periphery Tiles (pure deterministic 6-face cone pyramid, ZERO ray tracing, ZERO RNG!)
export const SHADER_FOVEATED_SHADE = SHARED_SCENE_WGSL + VCT_SAMPLE_GROUP1_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;
@group(0) @binding(5) var<storage, read> tileList: array<u32>;

@group(2) @binding(0) var gbDirect: texture_2d<f32>;
@group(2) @binding(1) var gbNormRough: texture_2d<f32>;
@group(2) @binding(2) var gbAlbMetal: texture_2d<f32>;
@group(2) @binding(3) var outHdr: texture_storage_2d<rgba16float, write>;

// Unbiased material-adaptive ray split (returns vec2u(nDiff, nSpec) summing to totalRays, both multiples of grpStride!)
fn chooseAdaptiveRaySplit(alb: vec3f, rough: f32, metal: f32, n: vec3f, v: vec3f, totalRays: u32, grpStride: u32) -> vec2u {
  let ndv = max(dot(n, v), 0.001);
  let f0 = mix(vec3f(0.04), alb, metal);
  let F = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
  let kd = (vec3f(1.0) - F) * (1.0 - metal);
  let specW = max(F.r, max(F.g, F.b));
  let diffW = max(kd.r * alb.r, max(kd.g * alb.g, kd.b * alb.b));
  let units = totalRays / grpStride; // e.g. 4 units for 16 rays / stride 4, or 4 units for 8 rays / stride 2
  var dUnits = units >> 1u;
  if (diffW < 0.008) {
    dUnits = 0u; // mirror/metallic: 100% of secondary rays go into specular!
  } else if (diffW < specW * 0.45) {
    dUnits = max(1u, units >> 2u);
  } else if (specW < diffW * 0.28) {
    dUnits = max(1u, units - max(1u, units >> 2u));
  }
  let nDiff = dUnits * grpStride;
  let nSpec = totalRays - nDiff;
  return vec2u(nDiff, nSpec);
}

var<workgroup> wgFovDiff: array<vec3f, 64>;
var<workgroup> wgFovSpec: array<vec3f, 64>;

// Pure-fovea sample-parallel shader: 4x4 pixels x 4 cooperating sample threads = 64 threads (4x GPU occupancy, ZERO VCT registers!)
@compute @workgroup_size(4, 4, 4)
fn csShadeFovea(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let packed = tileList[wid.x];
  let tx = packed & 0xfffu;
  let ty = (packed >> 12u) & 0xfffu;
  let subX = (wid.y & 1u) * 4u;
  let subY = (wid.y >> 1u) * 4u;
  let px = vec2u(tx * 8u + subX + lid.x, ty * 8u + subY + lid.y);
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  let inBounds = (px.x < w && px.y < h);
  let coord = vec2i(min(px, vec2u(w - 1u, h - 1u)));
  let gd = textureLoad(gbDirect, coord, 0);
  let valid = inBounds && (gd.a > 0.0);

  let pIdx = lid.y * 4u + lid.x;
  let flatIdx = pIdx * 4u + lid.z;

  var myDiff = vec3f(0.0);
  var mySpec = vec3f(0.0);
  var nDiff = 8u;
  var nSpec = 8u;
  var n = vec3f(0.0, 1.0, 0.0);
  var v = vec3f(0.0, 0.0, 1.0);
  var rough = 0.5;
  var am = vec4f(0.0);

  if (valid) {
    let uv = (vec2f(px) + vec2f(0.5)) / vec2f(f32(w), f32(h));
    let rd = camRayDir(su, uv);
    let p = su.camPos.xyz + rd * gd.a;
    let nr = textureLoad(gbNormRough, coord, 0);
    am = textureLoad(gbAlbMetal, coord, 0);
    n = normalize(nr.xyz);
    rough = nr.w;
    v = -rd;
    let orig = p + n * 0.025;
    let frameSeed = u32(su.flags.w + 0.5);

    let split = chooseAdaptiveRaySplit(am.rgb, rough, am.a, n, v, 16u, 4u);
    nDiff = split.x;
    nSpec = split.y;
    let dPerT = nDiff >> 2u;
    let sPerT = nSpec >> 2u;

    for (var k = 0u; k < dPerT; k++) {
      let sIdx = lid.z + k * 4u;
      let uD = stratSample(sIdx, nDiff, px, frameSeed);
      let dDir = sampleCosineHemisphere(n, uD);
      let hD = traceSceneRay(orig, dDir, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
      myDiff += shadeSecondaryHit(hD, -dDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
    }
    for (var k = 0u; k < sPerT; k++) {
      let sIdx = lid.z + k * 4u;
      let uS = stratSample(sIdx, nSpec, px, frameSeed ^ 0x51a7u);
      var sDir = sampleGGXDir(n, v, rough, uS);
      if (dot(sDir, n) <= 0.001) { sDir = reflect(-v, n); }
      let hS = traceSceneRay(orig, sDir, 36.0, &solids, &cellOffset, &cellCount, &cellItems);
      mySpec += shadeSecondaryHit(hS, -sDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
    }
  }

  wgFovDiff[flatIdx] = myDiff;
  wgFovSpec[flatIdx] = mySpec;
  workgroupBarrier();

  if (lid.z == 0u && inBounds) {
    if (!valid) {
      textureStore(outHdr, coord, vec4f(gd.rgb, 1.0));
    } else {
      let base = pIdx * 4u;
      let sumD = wgFovDiff[base] + wgFovDiff[base + 1u] + wgFovDiff[base + 2u] + wgFovDiff[base + 3u];
      let sumS = wgFovSpec[base] + wgFovSpec[base + 1u] + wgFovSpec[base + 2u] + wgFovSpec[base + 3u];
      let indDiff = select(vec3f(0.0), sumD / f32(nDiff), nDiff > 0u);
      let indSpec = sumS / f32(max(nSpec, 1u));
      let col = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, indDiff, indSpec);
      textureStore(outHdr, coord, vec4f(col, 1.0));
    }
  }
}

var<workgroup> wgParaDiff: array<vec3f, 64>;
var<workgroup> wgParaSpec: array<vec3f, 64>;
var<workgroup> wgParaConeD: array<vec3f, 64>;
var<workgroup> wgParaConeS: array<vec3f, 16>;

// Parafovea/Boundary sample-parallel shader: 4x4 pixels x 4 cooperating threads = 64 threads (4x occupancy!),
// tier=2 (straddling 5.5 deg): 8-spp (4 rays/t), tier=1 (inner para): 4-spp (2 rays/t), tier=0 (outer para): 2-spp (1 ray/t),
// with 6-face cone traces split cleanly across all 4 threads and smoothly C2-feathered!
@compute @workgroup_size(4, 4, 4)
fn csShadePara(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let packed = tileList[wid.x];
  let tx = packed & 0xfffu;
  let ty = (packed >> 12u) & 0xfffu;
  let tier = (packed >> 24u) & 3u;
  let subX = (wid.y & 1u) * 4u;
  let subY = (wid.y >> 1u) * 4u;
  let px = vec2u(tx * 8u + subX + lid.x, ty * 8u + subY + lid.y);
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  let inBounds = (px.x < w && px.y < h);
  let coord = vec2i(min(px, vec2u(w - 1u, h - 1u)));
  let gd = textureLoad(gbDirect, coord, 0);
  let valid = inBounds && (gd.a > 0.0);

  let pIdx = lid.y * 4u + lid.x;
  let flatIdx = pIdx * 4u + lid.z;

  var myDiff = vec3f(0.0);
  var mySpec = vec3f(0.0);
  var myConeD = vec3f(0.0);
  var myConeS = vec3f(0.0);
  var nDiff = 2u;
  var nSpec = 2u;
  var wRay = 0.0;
  var n = vec3f(0.0, 1.0, 0.0);
  var v = vec3f(0.0, 0.0, 1.0);
  var rough = 0.5;
  var am = vec4f(0.0);

  if (valid) {
    let invSz = vec2f(1.0 / f32(w), 1.0 / f32(h));
    let uv = (vec2f(px) + vec2f(0.5)) * invSz;
    let rd = camRayDir(su, uv);
    let p = su.camPos.xyz + rd * gd.a;
    let nr = textureLoad(gbNormRough, coord, 0);
    am = textureLoad(gbAlbMetal, coord, 0);
    n = normalize(nr.xyz);
    rough = nr.w;
    v = -rd;
    let orig = p + n * 0.025;
    let frameSeed = u32(su.flags.w + 0.5);

    let theta = pixelEccentricityRad(su, uv);
    wRay = foveaRayWeight(theta, su.gazeAngles.x, su.gazeAngles.y);

    // Split all 6 cone traces across the 4 threads (skip cones completely when strictly inside fovea!)
    if (wRay < 0.995) {
      let basis = buildONB(n);
      let onFloor = (p.y < 0.20 && n.y > 0.85);
      let cOrig = p + n * (VOX_SIZE * 0.68);
      if (lid.z == 0u) {
        let c0 = traceVctCone(cOrig, n, 0.577, 16.0, su.sunDir.xyz, 10, onFloor);
        let d1 = normalize(basis * vec3f( 0.866025, 0.0, 0.5));
        let c1 = traceVctCone(cOrig, d1, 0.577, 15.0, su.sunDir.xyz, 9, onFloor);
        myConeD = c0 * 0.28 + c1 * 0.18;
      } else if (lid.z == 1u) {
        let d2 = normalize(basis * vec3f(-0.866025, 0.0, 0.5));
        let d3 = normalize(basis * vec3f( 0.0,  0.866025, 0.5));
        let c2 = traceVctCone(cOrig, d2, 0.577, 15.0, su.sunDir.xyz, 9, onFloor);
        let c3 = traceVctCone(cOrig, d3, 0.577, 15.0, su.sunDir.xyz, 9, onFloor);
        myConeD = (c2 + c3) * 0.18;
      } else if (lid.z == 2u) {
        let d4 = normalize(basis * vec3f( 0.0, -0.866025, 0.5));
        let c4 = traceVctCone(cOrig, d4, 0.577, 15.0, su.sunDir.xyz, 9, onFloor);
        myConeD = c4 * 0.18;
      } else {
        let rDir = reflect(-v, n);
        let tanSpec = clamp(rough * rough * 1.25 + 0.020, 0.020, 0.65);
        let specOrig = p + n * select(VOX_SIZE * 0.52, VOX_SIZE * 0.25, onFloor);
        myConeS = traceVctCone(specOrig, rDir, tanSpec, 24.0, su.sunDir.xyz, 16, onFloor);
      }
    }

    if (wRay > 0.005) {
      let totalRays = select(select(4u, 8u, tier == 1u), 16u, tier == 2u);
      let split = chooseAdaptiveRaySplit(am.rgb, rough, am.a, n, v, totalRays, 2u);
      nDiff = split.x;
      nSpec = split.y;
      for (var r = lid.z; r < totalRays; r += 4u) {
        if (r < nDiff) {
          let uD = stratSample(r, nDiff, px, frameSeed);
          let dDir = sampleCosineHemisphere(n, uD);
          let hD = traceSceneRay(orig, dDir, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
          myDiff += shadeSecondaryHit(hD, -dDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
        } else {
          let sIdx = r - nDiff;
          let uS = stratSample(sIdx, nSpec, px, frameSeed ^ 0x51a7u);
          var sDir = sampleGGXDir(n, v, rough, uS);
          if (dot(sDir, n) <= 0.001) { sDir = reflect(-v, n); }
          let hS = traceSceneRay(orig, sDir, 36.0, &solids, &cellOffset, &cellCount, &cellItems);
          mySpec += shadeSecondaryHit(hS, -sDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
        }
      }
    }
  }

  wgParaDiff[flatIdx] = myDiff;
  wgParaSpec[flatIdx] = mySpec;
  wgParaConeD[flatIdx] = myConeD;
  if (lid.z == 3u) { wgParaConeS[pIdx] = myConeS; }
  workgroupBarrier();

  if (lid.z == 0u && inBounds) {
    if (!valid) {
      textureStore(outHdr, coord, vec4f(gd.rgb, 1.0));
    } else {
      let base = pIdx * 4u;
      let coneDiff = wgParaConeD[base] + wgParaConeD[base + 1u] + wgParaConeD[base + 2u];
      let coneSpec = wgParaConeS[pIdx];
      var indDiff = coneDiff;
      var indSpec = coneSpec;
      if (wRay > 0.005) {
        let sumD = wgParaDiff[base] + wgParaDiff[base + 1u] + wgParaDiff[base + 2u] + wgParaDiff[base + 3u];
        let sumS = wgParaSpec[base] + wgParaSpec[base + 1u] + wgParaSpec[base + 2u] + wgParaSpec[base + 3u];
        let rayDiff = select(vec3f(0.0), sumD / f32(nDiff), nDiff > 0u);
        let raySpec = sumS / f32(max(nSpec, 1u));
        indDiff = mix(coneDiff, rayDiff, wRay);
        indSpec = mix(coneSpec, raySpec, wRay);
      }
      let col = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, indDiff, indSpec);
      textureStore(outHdr, coord, vec4f(col, 1.0));
    }
  }
}

@compute @workgroup_size(8, 8)
fn csShadePeriph(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let packed = tileList[wid.x];
  let tx = packed & 0xfffu;
  let ty = (packed >> 12u) & 0xfffu;
  let px = vec2u(tx * 8u + lid.x, ty * 8u + lid.y);
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (px.x >= w || px.y >= h) { return; }

  let coord = vec2i(px);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) {
    textureStore(outHdr, coord, vec4f(gd.rgb, 1.0));
    return;
  }

  let uv = (vec2f(px) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let rd = camRayDir(su, uv);
  let p = su.camPos.xyz + rd * gd.a;
  let nr = textureLoad(gbNormRough, coord, 0);
  let am = textureLoad(gbAlbMetal, coord, 0);
  let n = normalize(nr.xyz);
  let rough = nr.w;
  let v = -rd;

  // Pure deterministic 6-face directional radiance cone pyramid (zero RNG, zero rays!)
  let coneInd = evalVctIndirect(p, n, v, rough, su.sunDir.xyz);
  let col = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, coneInd[0], coneInd[1]);
  textureStore(outHdr, coord, vec4f(col, 1.0));
}
`;

// Compacted Fovea+Parafovea-Only Edge-Stopping Spatial Polish (ZERO temporal history -> ZERO TAA lag, Frame-1 saccade settle!)
// Dispatched strictly on active fovea + parafovea tiles (~7% of screen -> ~0.04 ms!).
// Pass 0 (step=1): reads hdrMain -> writes hdrAtrousA.
// Pass 1 (step=2): reads hdrAtrousA (skipping neighbors > paraRad so every read is guaranteed written by Pass 0) -> writes hdrMain.
export const SHADER_FOVEA_POLISH = SHARED_SCENE_WGSL + /* wgsl */`
struct PolishU { w: u32, h: u32, stepSize: i32, passIdx: u32 };
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> pu: PolishU;
@group(0) @binding(2) var<storage, read> tileList: array<u32>;
@group(0) @binding(3) var srcHdr: texture_2d<f32>;
@group(0) @binding(4) var gbDirect: texture_2d<f32>;
@group(0) @binding(5) var gbNormRough: texture_2d<f32>;
@group(0) @binding(6) var gbAlbMetal: texture_2d<f32>;
@group(0) @binding(7) var dstHdr: texture_storage_2d<rgba16float, write>;

fn lumaF(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn csFoveaPolish(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let packed = tileList[wid.x];
  let tx = packed & 0xfffu;
  let ty = (packed >> 12u) & 0xfffu;
  let px = vec2u(tx * 8u + lid.x, ty * 8u + lid.y);
  if (px.x >= pu.w || px.y >= pu.h) { return; }

  let coord = vec2i(px);
  let c0 = textureLoad(srcHdr, coord, 0).rgb;
  let g0 = textureLoad(gbDirect, coord, 0);
  if (g0.a <= 0.0) {
    textureStore(dstHdr, coord, vec4f(c0, 1.0));
    return;
  }

  let invSz = vec2f(1.0 / f32(pu.w), 1.0 / f32(pu.h));
  let uv0 = (vec2f(px) + vec2f(0.5)) * invSz;
  let theta0 = pixelEccentricityRad(su, uv0);
  let wRay0 = foveaRayWeight(theta0, su.gazeAngles.x, su.gazeAngles.y);
  // Smooth fade so outer parafovea seamlessly equals pure cones with zero discontinuity
  let zoneGain = smoothstep(0.01, 0.25, wRay0);
  if (zoneGain <= 0.001) {
    textureStore(dstHdr, coord, vec4f(c0, 1.0));
    return;
  }

  let nr0 = textureLoad(gbNormRough, coord, 0);
  let am0 = textureLoad(gbAlbMetal, coord, 0);
  let n0 = normalize(nr0.xyz);
  let rough0 = nr0.w;
  let metal0 = am0.a;
  let t0 = g0.a;
  let l0 = lumaF(c0);

  // Mirror-preserving roughness gate: ultra-sharp mirrors keep razor-sharp reflections (light pass-0 firefly suppression only),
  // while mid-rough & diffuse surfaces get full 2-pass edge-stopping spatial polish (albedo + normal + depth preserved)!
  let isMirror = (metal0 > 0.55 && rough0 < 0.09);
  let strength = select(1.0, select(0.15, 0.45, pu.passIdx == 0u), isMirror) * zoneGain;
  if (strength <= 0.001) {
    textureStore(dstHdr, coord, vec4f(c0, 1.0));
    return;
  }

  let phiC = mix(0.32, 1.35, clamp((rough0 - 0.04) / 0.42, 0.0, 1.0));
  let kW = array<f32, 3>(1.0, 0.6667, 0.25);

  var acc = c0;
  var wSum = 1.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let sc = clamp(coord + vec2i(dx * pu.stepSize, dy * pu.stepSize), vec2i(0), vec2i(i32(pu.w) - 1, i32(pu.h) - 1));
      if (pu.passIdx == 1u) {
        let uv1 = (vec2f(sc) + vec2f(0.5)) * invSz;
        if (pixelEccentricityRad(su, uv1) > su.gazeAngles.y) { continue; }
      }
      let g1 = textureLoad(gbDirect, sc, 0);
      if (g1.a <= 0.0) { continue; }

      let c1 = textureLoad(srcHdr, sc, 0).rgb;
      let nr1 = textureLoad(gbNormRough, sc, 0);
      let am1 = textureLoad(gbAlbMetal, sc, 0);
      let n1 = normalize(nr1.xyz);
      let wNorm = pow(max(dot(n0, n1), 0.0), 40.0);
      let wDepth = exp(-abs(t0 - g1.a) / max(0.18 + 0.03 * t0, 0.08));
      let wAlb = exp(-length(am0.rgb - am1.rgb) * 14.0);
      let wRough = exp(-abs(rough0 - nr1.w) * 10.0);
      let wLuma = exp(-abs(l0 - lumaF(c1)) / max(phiC * (0.22 + l0 * 0.45), 0.07));
      let wKern = kW[abs(dx)] * kW[abs(dy)];
      let wt = wNorm * wDepth * wAlb * wRough * wLuma * wKern;
      acc += c1 * wt;
      wSum += wt;
    }
  }
  let filtered = acc / wSum;
  textureStore(dstHdr, coord, vec4f(mix(c0, filtered, strength), 1.0));
}
`;

// ============================================================ 6. Uniform Baselines: Cones Only, Uniform 1-spp / 8-spp / GT, Quarter-Res VRS Periphery
export const SHADER_UNIFORM_CONES = SHARED_SCENE_WGSL + VCT_SAMPLE_GROUP1_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;

@group(2) @binding(0) var gbDirect: texture_2d<f32>;
@group(2) @binding(1) var gbNormRough: texture_2d<f32>;
@group(2) @binding(2) var gbAlbMetal: texture_2d<f32>;
@group(2) @binding(3) var outHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csUniformCones(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (id.x >= w || id.y >= h) { return; }
  let coord = vec2i(id.xy);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) {
    textureStore(outHdr, coord, vec4f(gd.rgb, 1.0));
    return;
  }
  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let rd = camRayDir(su, uv);
  let p = su.camPos.xyz + rd * gd.a;
  let nr = textureLoad(gbNormRough, coord, 0);
  let am = textureLoad(gbAlbMetal, coord, 0);
  let coneInd = evalVctIndirect(p, normalize(nr.xyz), -rd, nr.w, su.sunDir.xyz);
  let col = combineSurfaceLighting(gd.rgb, am.rgb, nr.w, am.a, normalize(nr.xyz), -rd, coneInd[0], coneInd[1]);
  textureStore(outHdr, coord, vec4f(col, 1.0));
}
`;

// Uniform N-spp ray tracer (used for 1-spp baseline, 8-spp uniform ref, AND 256-spp exact GT via accumulation!)
export const SHADER_UNIFORM_RAYS = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;

@group(1) @binding(0) var gbDirect: texture_2d<f32>;
@group(1) @binding(1) var gbNormRough: texture_2d<f32>;
@group(1) @binding(2) var gbAlbMetal: texture_2d<f32>;
@group(1) @binding(3) var outHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csUniformRays(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (id.x >= w || id.y >= h) { return; }
  let coord = vec2i(id.xy);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) {
    textureStore(outHdr, coord, vec4f(gd.rgb, 1.0));
    return;
  }

  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let rd = camRayDir(su, uv);
  let p = su.camPos.xyz + rd * gd.a;
  let nr = textureLoad(gbNormRough, coord, 0);
  let am = textureLoad(gbAlbMetal, coord, 0);
  let n = normalize(nr.xyz);
  let rough = nr.w;
  let v = -rd;
  let orig = p + n * 0.025;

  let spp = max(u32(su.extra.y + 0.5), 1u);
  let baseOff = u32(su.extra.z + 0.5);
  let frameSeed = u32(su.flags.w + 0.5);

  var accDiff = vec3f(0.0);
  var accSpec = vec3f(0.0);
  for (var s = 0u; s < spp; s++) {
    let si = baseOff + s;
    let uD = select(r2Sample(si * 2u, id.xy, frameSeed), stratSample(s, spp, id.xy, frameSeed), baseOff == 0u && spp <= 12u);
    let dDir = sampleCosineHemisphere(n, uD);
    let hD = traceSceneRay(orig, dDir, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
    accDiff += shadeSecondaryHit(hD, -dDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);

    let uS = select(r2Sample(si * 2u + 1u, id.xy, frameSeed ^ 0x51a7u), stratSample(s, spp, id.xy, frameSeed ^ 0x51a7u), baseOff == 0u && spp <= 12u);
    var sDir = sampleGGXDir(n, v, rough, uS);
    if (dot(sDir, n) <= 0.001) { sDir = reflect(-v, n); }
    let hS = traceSceneRay(orig, sDir, 36.0, &solids, &cellOffset, &cellCount, &cellItems);
    accSpec += shadeSecondaryHit(hS, -sDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
  }
  let invS = 1.0 / f32(spp);
  let col = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, accDiff * invS, accSpec * invS);
  textureStore(outHdr, coord, vec4f(col, 1.0));
}
`;

// Multi-pass accumulator for exact 256-spp / 128-spp GT (stores running HDR sum in float buffer)
export const SHADER_GT_ACCUM = /* wgsl */`
struct AccumU { w: u32, h: u32, passIdx: u32, totalPasses: u32 };
@group(0) @binding(0) var<uniform> au: AccumU;
@group(0) @binding(1) var srcHdr: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> accumBuf: array<vec4f>;
@group(0) @binding(3) var outHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csGtAccum(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= au.w || id.y >= au.h) { return; }
  let idx = id.y * au.w + id.x;
  let cur = textureLoad(srcHdr, vec2i(id.xy), 0);
  let sum = select(accumBuf[idx] + cur, cur, au.passIdx == 0u);
  accumBuf[idx] = sum;
  if (au.passIdx + 1u >= au.totalPasses) {
    textureStore(outHdr, vec2i(id.xy), sum / f32(au.totalPasses));
  }
}
`;

// ============================================================ 7. Method 4: Foveated VRS MC Baseline (Quarter-Res 1-spp Periphery + Full-Res 8-spp Fovea)
export const SHADER_VRS_QUARTER = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;

@group(1) @binding(0) var gbDirect: texture_2d<f32>;
@group(1) @binding(1) var gbNormRough: texture_2d<f32>;
@group(1) @binding(2) var gbAlbMetal: texture_2d<f32>;
@group(1) @binding(3) var outQtrHdr: texture_storage_2d<rgba16float, write>;

// Quarter-resolution (W/2 x H/2) 1-spp ray trace for VRS periphery
@compute @workgroup_size(8, 8)
fn csVrsQuarterRays(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  let qw = (w + 1u) >> 1u;
  let qh = (h + 1u) >> 1u;
  if (id.x >= qw || id.y >= qh) { return; }

  // Rotating 2x2 sub-quad sample offset per frame so TAA can resolve quarter-res detail
  let frameSeed = u32(su.flags.w + 0.5);
  let subIdx = frameSeed & 3u;
  let sx = subIdx & 1u;
  let sy = (subIdx >> 1u) & 1u;
  let fullPx = min(vec2u(id.x * 2u + sx, id.y * 2u + sy), vec2u(w - 1u, h - 1u));
  let coord = vec2i(fullPx);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) {
    textureStore(outQtrHdr, vec2i(id.xy), vec4f(gd.rgb, 1.0));
    return;
  }

  let uv = (vec2f(fullPx) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let rd = camRayDir(su, uv);
  let p = su.camPos.xyz + rd * gd.a;
  let nr = textureLoad(gbNormRough, coord, 0);
  let am = textureLoad(gbAlbMetal, coord, 0);
  let n = normalize(nr.xyz);
  let rough = nr.w;
  let v = -rd;
  let orig = p + n * 0.025;

  let uD = r2Sample(0u, fullPx, frameSeed);
  let dDir = sampleCosineHemisphere(n, uD);
  let hD = traceSceneRay(orig, dDir, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
  let indDiff = shadeSecondaryHit(hD, -dDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);

  let uS = r2Sample(1u, fullPx, frameSeed ^ 0x51a7u);
  var sDir = sampleGGXDir(n, v, rough, uS);
  if (dot(sDir, n) <= 0.001) { sDir = reflect(-v, n); }
  let hS = traceSceneRay(orig, sDir, 36.0, &solids, &cellOffset, &cellCount, &cellItems);
  let indSpec = shadeSecondaryHit(hS, -sDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);

  let col = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, indDiff, indSpec);
  textureStore(outQtrHdr, vec2i(id.xy), vec4f(col, 1.0));
}
`;

// Joint-bilateral upsample of quarter-res VRS periphery to full-res before TAA + À-Trous
export const SHADER_VRS_UPSAMPLE = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var qtrHdr: texture_2d<f32>;
@group(0) @binding(2) var gbDirect: texture_2d<f32>;
@group(0) @binding(3) var gbNormRough: texture_2d<f32>;
@group(0) @binding(4) var outFullHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csVrsUpsample(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (id.x >= w || id.y >= h) { return; }
  let coord = vec2i(id.xy);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) {
    textureStore(outFullHdr, coord, vec4f(gd.rgb, 1.0));
    return;
  }
  let nr = textureLoad(gbNormRough, coord, 0);
  let n0 = normalize(nr.xyz);
  let t0 = gd.a;

  let qw = i32((w + 1u) >> 1u);
  let qh = i32((h + 1u) >> 1u);
  let qBase = vec2i(id.xy >> vec2u(1u));
  // Match exact rotating 2x2 sub-quad sample offset used by csVrsQuarterRays!
  let frameSeed = u32(su.flags.w + 0.5);
  let subIdx = frameSeed & 3u;
  let subOff = vec2i(i32(subIdx & 1u), i32((subIdx >> 1u) & 1u));

  var sumC = vec3f(0.0);
  var sumW = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let qc = clamp(qBase + vec2i(dx, dy), vec2i(0), vec2i(qw - 1, qh - 1));
      let fRef = clamp(qc * 2 + subOff, vec2i(0), vec2i(i32(w) - 1, i32(h) - 1));
      let g2 = textureLoad(gbDirect, fRef, 0);
      if (g2.a <= 0.0) { continue; }
      let n2 = normalize(textureLoad(gbNormRough, fRef, 0).xyz);
      let wn = pow(max(dot(n0, n2), 0.0), 12.0);
      let wd = exp(-abs(t0 - g2.a) * 1.4);
      let ws = select(0.5, 1.0, dx == 0 && dy == 0);
      let wt = wn * wd * ws + 1e-4;
      sumC += textureLoad(qtrHdr, qc, 0).rgb * wt;
      sumW += wt;
    }
  }
  let col = select(textureLoad(qtrHdr, qBase, 0).rgb, sumC / sumW, sumW > 1e-4);
  textureStore(outFullHdr, coord, vec4f(col, 1.0));
}
`;

// Composite Foveated VRS: sharp 8-spp fovea (from foveaTiles/paraTiles) smoothly blended with denoised VRS periphery!
export const SHADER_VRS_COMPOSITE = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> solids: array<DynSolid>;
@group(0) @binding(2) var<storage, read> cellOffset: array<u32>;
@group(0) @binding(3) var<storage, read> cellCount: array<u32>;
@group(0) @binding(4) var<storage, read> cellItems: array<u32>;
@group(0) @binding(5) var<storage, read> tileList: array<u32>;

@group(1) @binding(0) var gbDirect: texture_2d<f32>;
@group(1) @binding(1) var gbNormRough: texture_2d<f32>;
@group(1) @binding(2) var gbAlbMetal: texture_2d<f32>;
@group(1) @binding(3) var periphDenoised: texture_2d<f32>;
@group(1) @binding(4) var outHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csVrsFoveaOverlay(@builtin(global_invocation_id) _gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let packed = tileList[wid.x];
  let tx = packed & 0xfffu;
  let ty = (packed >> 12u) & 0xfffu;
  let px = vec2u(tx * 8u + lid.x, ty * 8u + lid.y);
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (px.x >= w || px.y >= h) { return; }

  let coord = vec2i(px);
  let gd = textureLoad(gbDirect, coord, 0);
  if (gd.a <= 0.0) { return; }

  let uv = (vec2f(px) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let theta = pixelEccentricityRad(su, uv);
  let wRay = foveaRayWeight(theta, su.gazeAngles.x, su.gazeAngles.y);
  if (wRay <= 0.005) { return; }

  let rd = camRayDir(su, uv);
  let p = su.camPos.xyz + rd * gd.a;
  let nr = textureLoad(gbNormRough, coord, 0);
  let am = textureLoad(gbAlbMetal, coord, 0);
  let n = normalize(nr.xyz);
  let rough = nr.w;
  let v = -rd;
  let orig = p + n * 0.025;
  let frameSeed = u32(su.flags.w + 0.5);
  let spp = select(select(2u, 4u, wRay > 0.45), 8u, theta <= su.gazeAngles.x);

  var accDiff = vec3f(0.0);
  var accSpec = vec3f(0.0);
  for (var s = 0u; s < spp; s++) {
    let uD = stratSample(s, spp, px, frameSeed);
    let dDir = sampleCosineHemisphere(n, uD);
    let hD = traceSceneRay(orig, dDir, 32.0, &solids, &cellOffset, &cellCount, &cellItems);
    accDiff += shadeSecondaryHit(hD, -dDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);

    let uS = stratSample(s, spp, px, frameSeed ^ 0x51a7u);
    var sDir = sampleGGXDir(n, v, rough, uS);
    if (dot(sDir, n) <= 0.001) { sDir = reflect(-v, n); }
    let hS = traceSceneRay(orig, sDir, 36.0, &solids, &cellOffset, &cellCount, &cellItems);
    accSpec += shadeSecondaryHit(hS, -sDir, su.sunDir.xyz, &solids, &cellOffset, &cellCount, &cellItems);
  }
  let invS = 1.0 / f32(spp);
  let rayCol = combineSurfaceLighting(gd.rgb, am.rgb, rough, am.a, n, v, accDiff * invS, accSpec * invS);
  let perCol = textureLoad(periphDenoised, coord, 0).rgb;
  textureStore(outHdr, coord, vec4f(mix(perCol, rayCol, wRay), 1.0));
}
`;

// ============================================================ 8. 3x3 Variance-Clamped Motion-Reprojected TAA (gamma = 1.0) + 3-Pass Edge-Stopping À-Trous
export const SHADER_TAA_CLAMP = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var curHdr: texture_2d<f32>;
@group(0) @binding(2) var histHdr: texture_2d<f32>;
@group(0) @binding(3) var gbMotion: texture_2d<f32>;
@group(0) @binding(4) var linSmp: sampler;
@group(0) @binding(5) var outHdr: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csTaaClamp(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.gazeAngles.z + 0.5);
  let h = u32(su.gazeAngles.w + 0.5);
  if (id.x >= w || id.y >= h) { return; }

  let coord = vec2i(id.xy);
  let cur = textureLoad(curHdr, coord, 0).rgb;
  let alpha = su.flags.z; // 1.0 on reset frame, ~0.12 steady-state
  if (alpha >= 0.99) {
    textureStore(outHdr, coord, vec4f(cur, 1.0));
    return;
  }

  // 3x3 neighborhood mean & standard deviation (variance clamp gamma = 1.0, matching audited ## 75!)
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let sc = clamp(coord + vec2i(dx, dy), vec2i(0), vec2i(i32(w) - 1, i32(h) - 1));
      let c = textureLoad(curHdr, sc, 0).rgb;
      m1 += c;
      m2 += c * c;
    }
  }
  let mean = m1 * (1.0 / 9.0);
  let variance = max(m2 * (1.0 / 9.0) - mean * mean, vec3f(0.0));
  let sigma = sqrt(variance);
  let gamma = 1.0;
  let cMin = max(mean - sigma * gamma, vec3f(0.0));
  let cMax = mean + sigma * gamma;

  let uv = (vec2f(id.xy) + vec2f(0.5)) / vec2f(f32(w), f32(h));
  let mv = textureLoad(gbMotion, coord, 0).xy;
  let prevUv = uv + mv;

  if (any(prevUv < vec2f(0.0)) || any(prevUv > vec2f(1.0))) {
    textureStore(outHdr, coord, vec4f(cur, 1.0));
    return;
  }

  let hist = textureSampleLevel(histHdr, linSmp, prevUv, 0.0).rgb;
  let clampedHist = clamp(hist, cMin, cMax);
  let blended = mix(clampedHist, cur, alpha);
  textureStore(outHdr, coord, vec4f(blended, 1.0));
}
`;

export const SHADER_ATROUS = /* wgsl */`
struct AtrousU { w: u32, h: u32, stepSize: i32, pad: u32 };
@group(0) @binding(0) var<uniform> au: AtrousU;
@group(0) @binding(1) var srcHdr: texture_2d<f32>;
@group(0) @binding(2) var gbDirect: texture_2d<f32>;
@group(0) @binding(3) var gbNormRough: texture_2d<f32>;
@group(0) @binding(4) var dstHdr: texture_storage_2d<rgba16float, write>;

fn luma(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn csAtrous(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= au.w || id.y >= au.h) { return; }
  let coord = vec2i(id.xy);
  let c0 = textureLoad(srcHdr, coord, 0).rgb;
  let g0 = textureLoad(gbDirect, coord, 0);
  if (g0.a <= 0.0) {
    textureStore(dstHdr, coord, vec4f(c0, 1.0));
    return;
  }
  let nr0 = textureLoad(gbNormRough, coord, 0);
  let n0 = normalize(nr0.xyz);
  let rough0 = nr0.w;
  let t0 = g0.a;
  let l0 = luma(c0);

  // Tighter luminance/normal stopping on mirror-smooth surfaces so reflections aren't wiped out
  let phiC = mix(0.28, 0.95, rough0);
  let kW = array<f32, 3>(1.0, 0.6667, 0.25);

  var acc = c0;
  var wSum = 1.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let sc = clamp(coord + vec2i(dx * au.stepSize, dy * au.stepSize), vec2i(0), vec2i(i32(au.w) - 1, i32(au.h) - 1));
      let g1 = textureLoad(gbDirect, sc, 0);
      if (g1.a <= 0.0) { continue; }
      let c1 = textureLoad(srcHdr, sc, 0).rgb;
      let nr1 = textureLoad(gbNormRough, sc, 0);
      let n1 = normalize(nr1.xyz);
      let wNorm = pow(max(dot(n0, n1), 0.0), 32.0);
      let wDepth = exp(-abs(t0 - g1.a) / max(0.22 + 0.04 * t0, 0.1));
      let wLuma = exp(-abs(l0 - luma(c1)) / max(phiC * (0.25 + l0 * 0.5), 0.08));
      let wRough = exp(-abs(rough0 - nr1.w) * 8.0);
      let wKern = kW[abs(dx)] * kW[abs(dy)];
      let wt = wNorm * wDepth * wLuma * wRough * wKern;
      acc += c1 * wt;
      wSum += wt;
    }
  }
  textureStore(dstHdr, coord, vec4f(acc / wSum, 1.0));
}
`;

// ============================================================ 9. ACES sRGB Present / Split-Screen / Optional Gaze Rings Overlay
export const SHADER_PRESENT = SHARED_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var leftHdr: texture_2d<f32>;
@group(0) @binding(2) var rightHdr: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsQuad(@builtin(vertex_index) vi: u32) -> VsOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VsOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
  return o;
}

@fragment
fn fsPresent(vin: VsOut) -> @location(0) vec4f {
  let w = i32(su.gazeAngles.z + 0.5);
  let h = i32(su.gazeAngles.w + 0.5);
  let coord = clamp(vec2i(vin.uv * vec2f(f32(w), f32(h))), vec2i(0), vec2i(w - 1, h - 1));
  let splitMode = su.flags.y; // > 0 means split at x = splitMode

  var hdr = textureLoad(leftHdr, coord, 0).rgb;
  if (splitMode > 0.001 && vin.uv.x > splitMode) {
    hdr = textureLoad(rightHdr, coord, 0).rgb;
  }

  var srgb = acesTonemap(hdr, su.sunDir.w);

  // Crisp 2px split divider line
  if (splitMode > 0.001) {
    let dxPx = abs(vin.uv.x - splitMode) * f32(w);
    if (dxPx < 1.25) {
      srgb = mix(srgb, vec3f(0.95, 0.97, 1.0), 0.85);
    }
  }

  // Optional Gaze Reticle & Eccentricity Rings Overlay (OFF during ?bench=1!)
  if (su.gazeDir.w > 0.5) {
    let theta = pixelEccentricityRad(su, vin.uv);
    let foveaRad = su.gazeAngles.x;
    let paraRad = su.gazeAngles.y;

    // Angular width of ~1.5 pixels (respecting optional zoom mode)
    let zoomScale = select(1.0, 0.42, su.extra.w > 0.5);
    let pxRad = (2.0 * atan(su.camUp.w) * zoomScale) / f32(h);
    let ang = atan2(vin.uv.y - su.gazeParams.y, (vin.uv.x - su.gazeParams.x) * su.camFwd.w);
    let dash1 = smoothstep(-0.15, 0.15, sin(ang * 24.0));
    let dash2 = smoothstep(-0.15, 0.15, sin(ang * 36.0));

    // Inner Fovea Ring (5.5 deg): crisp cyan-white hairline
    let dFov = abs(theta - foveaRad);
    if (dFov < pxRad * 1.45) {
      let a = (1.0 - dFov / (pxRad * 1.45)) * (0.45 + 0.45 * dash1);
      srgb = mix(srgb, vec3f(0.30, 0.95, 1.00), a * 0.82);
    }

    // Outer Parafovea Ring (12.0 deg): subtle warm amber hairline
    let dPara = abs(theta - paraRad);
    if (dPara < pxRad * 1.35) {
      let a = (1.0 - dPara / (pxRad * 1.35)) * (0.35 + 0.45 * dash2);
      srgb = mix(srgb, vec3f(1.00, 0.78, 0.32), a * 0.62);
    }

    // Tiny subtle gaze center crosshair
    let gPx = vec2f(su.gazeParams.x * f32(w), su.gazeParams.y * f32(h));
    let curPx = vin.uv * vec2f(f32(w), f32(h));
    let dp = abs(curPx - gPx);
    let crossHit = ((dp.x < 1.0 && dp.y > 3.0 && dp.y < 9.0) || (dp.y < 1.0 && dp.x > 3.0 && dp.x < 9.0));
    if (crossHit) {
      srgb = mix(srgb, vec3f(0.95, 0.99, 1.0), 0.72);
    }
  }

  return vec4f(srgb, 1.0);
}
`;
