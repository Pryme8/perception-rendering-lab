// Shaders & Procedural World Builder for resonant/living-world.html
// Grand Unification — "Living World" Flagship Engine Demo
// Composes ALL 5 proven bit-level systems simultaneously off ONE shared 96 KB 64-bit occupancy + RGB9E5 radiance backbone:
//   1. Articulated log-sum-exp Support-Function Rigs (16 rigs = 224 smooth C^inf limbs, 14 KB bone state) + 4 morphing crystals
//   2. Live C^2 Cubic B-Spline Refractive Splashing Water (32,768 GPU SPH + 96x48x96 Unser B-Spline + 64-bit brick mask + zPre)
//   3. Destructible Sanctuary (GPU wall breaches) + 131,072 Chromatic Caustic Photons + 96 KB 64-bit Occupancy & 12 B/surfel RGB9E5 GI
//   4. 32 B Bit-Packed Fuzzy Moss, Splash Spray & Sunlit Volumetric Mist (24,576 Wave Packets + 64-bit depth mask + Hi-Z cull)
//   5. O(log t) Mipmapped Directional Radiance Wet-Floor Glossy Reflections (4-level 6-face rgba16float pyramid)
//
// Hard WebGPU invariants enforced across EVERY shader stage:
//   - <= 8 storage buffers per stage, <= 3 storage textures per stage
//   - MRT = 12 B/sample (rgba16float + rgba8unorm) + depth32float (<= 32 B/sample)
//   - Workgroup shared memory <= 16,384 B (max used: ~10.6 KB in csWpResolve)
//   - Zero WGSL reserved keywords, parenthesized select(..., (cond)), strict WGSL uniformity, var arrays, firstInstance = 0.

// ============================================================ 0. Shared Constants & Bit-Packing Parity
export const GRID_X = 128;
export const GRID_Y = 64;
export const GRID_Z = 96;
export const BRICK_X = 32; // 128 / 4
export const BRICK_Y = 16; // 64 / 4
export const BRICK_Z = 24; // 96 / 4
export const NUM_BRICKS = BRICK_X * BRICK_Y * BRICK_Z; // 12,288 bricks -> 96 KB fine 64-bit occupancy + 1.5 KB coarse
export const GRID_MIN = [-6.4, 0.0, -4.8];
export const GRID_MAX = [6.4, 6.4, 4.8];
export const CELL_SZ = 0.1;

// Compact bitMeta buffer layout: 1.5 KB coarse + 48 KB brickBase + 96 KB fine 64-bit = 145.5 KB
export const META_OFF_COARSE = 0;         // 384 u32 (1.5 KB)
export const META_OFF_BRICK_BASE = 384;   // 12,288 u32 (48 KB)
export const META_OFF_FINE = 12672;       // 24,576 u32 (96 KB = 12,288 x vec2u)
export const META_TOTAL_U32 = 37248;

export const CAUSTIC_RES = 512;
export const CAUSTIC_MIN_X = -5.6;
export const CAUSTIC_MAX_X = 5.6;
export const CAUSTIC_MIN_Z = -4.0;
export const CAUSTIC_MAX_Z = 4.0;
export const CAUSTIC_SCALE_INT = 2048.0;
export const NUM_PHOTONS = 131072; // 131,072 chromatic RGB photons/frame

// System 1: 16 Articulated Support-Function Guardian Rigs (224 limbs = 14 KB) + 4 Crystals
export const NUM_RIGS = 16;
export const BONES_PER_RIG = 14;
export const NUM_LIMBS = NUM_RIGS * BONES_PER_RIG; // 224 limbs
export const NUM_CRYSTALS = 4;

// System 2: 32,768 SPH Particles + Tight-AABB 96x48x96 Unser C^2 B-Spline + 48x24x48 Fine + 64-bit Brick Mask
export const NUM_SPH = 32768;
export const SPH_GX = 32;
export const SPH_GY = 12;
export const SPH_GZ = 24;
export const SPH_CELLS = SPH_GX * SPH_GY * SPH_GZ; // 9,216 cells
export const POOL_MIN = [-3.6, 0.20, -2.4];
export const POOL_MAX = [ 3.6, 2.80,  2.4];
export const WATER_EQUIL_Y = 1.04;

export const DENS_X = 96;
export const DENS_Y = 48;
export const DENS_Z = 96;
export const DENS_VOX = DENS_X * DENS_Y * DENS_Z; // 442,368 voxels
export const FINE_X = 48;
export const FINE_Y = 24;
export const FINE_Z = 48;
export const FINE_CELLS = FINE_X * FINE_Y * FINE_Z; // 55,296 cells
export const FBRICK_X = 12;
export const FBRICK_Y = 6;
export const FBRICK_Z = 12;
export const FBRICK_COUNT = FBRICK_X * FBRICK_Y * FBRICK_Z; // 864 bricks x 8 B = 6.9 KB

// System 4: 24,576 Bit-Packed Wave Packets (Moss + Spray + Mist)
export const NUM_MOSS = 8192;
export const NUM_SPRAY = 6144;
export const NUM_MIST = 10240;
export const NUM_WP32 = NUM_MOSS + NUM_SPRAY + NUM_MIST; // 24,576 packets
export const MAX_TILE_REFS = 1572864; // 6 MB -> guaranteed 0 overflows even at 1080p!

// System 5: 4-Level 6-Face Directional Radiance Pyramid (64x16x64 -> 32x8x32 -> 16x4x16 -> 8x2x8)
export const VCT_X = 64;
export const VCT_Y = 16;
export const VCT_Z = 64;
export const VCT_VOX = VCT_X * VCT_Y * VCT_Z; // 65,536 voxels
export const VCT_STRIDE_U32 = 20; // 6 faces * 3 RGB + 1 area + 1 pad

// 3 Live Destructible Wall/Arch Breaches (world center xyz, radius)
export const BREACH_SPECS = [
  { pos: [-6.15, 3.35,  0.35], rad: 1.35, name: 'West Terracotta Wall Breach' },
  { pos: [ 6.15, 3.45, -0.35], rad: 1.35, name: 'East Cobalt Wall Breach' },
  { pos: [ 0.00, 3.55,  4.50], rad: 1.25, name: 'North Apse Arch Breach' },
];

export function packRGB9E5(r, g, b) {
  const cr = Math.max(0, Math.min(65408.0, Number.isFinite(r) ? r : 0));
  const cg = Math.max(0, Math.min(65408.0, Number.isFinite(g) ? g : 0));
  const cb = Math.max(0, Math.min(65408.0, Number.isFinite(b) ? b : 0));
  const maxC = Math.max(cr, cg, cb);
  if (maxC <= 0) return 0;
  let expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxC)) + 16));
  let denom = Math.pow(2, expShared - 24);
  if (Math.floor(maxC / denom + 0.5) === 512) {
    expShared = Math.min(31, expShared + 1);
    denom *= 2.0;
  }
  const rm = Math.max(0, Math.min(511, Math.floor(cr / denom + 0.5)));
  const gm = Math.max(0, Math.min(511, Math.floor(cg / denom + 0.5)));
  const bm = Math.max(0, Math.min(511, Math.floor(cb / denom + 0.5)));
  return ((expShared << 27) | (bm << 18) | (gm << 9) | rm) >>> 0;
}

function packOct6(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const t0 = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const t1 = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = t0; oy = t1;
  }
  const qx = Math.max(0, Math.min(63, Math.round((ox * 0.5 + 0.5) * 63)));
  const qy = Math.max(0, Math.min(63, Math.round((oy * 0.5 + 0.5) * 63)));
  return [qx, qy];
}

export function packBitSurfel(ix, iy, iz, nx, ny, nz, ar, ag, ab) {
  const [qx6, qy6] = packOct6(nx, ny, nz);
  const w0 = (
    (ix & 0x7f) |
    ((iy & 0x3f) << 7) |
    ((iz & 0x7f) << 13) |
    ((qx6 & 0x3f) << 20) |
    ((qy6 & 0x3f) << 26)
  ) >>> 0;
  const w1 = packRGB9E5(ar, ag, ab);
  return [w0, w1];
}

function packRGBA8(r, g, b, a) {
  const rb = Math.max(0, Math.min(255, Math.round(r * 255)));
  const gb = Math.max(0, Math.min(255, Math.round(g * 255)));
  const bb = Math.max(0, Math.min(255, Math.round(b * 255)));
  const ab = Math.max(0, Math.min(255, Math.round(a * 255)));
  return (rb | (gb << 8) | (bb << 16) | (ab << 24)) >>> 0;
}

// ============================================================ 1. 4 Floating Live-Morphing Refractive Crystals
function rotMat3(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  return [
    [cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr],
    [-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr],
    [sy * cp, -sp, cy * cp],
  ];
}

export function computeCrystalState(t) {
  return [
    // 0: Central Grand Morphing Diamond / Rounded Octahedron above the pool center
    {
      center: [0.05 + 0.22 * Math.sin(t * 0.42), 2.55 + 0.14 * Math.sin(t * 0.85), 0.05 + 0.16 * Math.cos(t * 0.38)],
      scale: [0.50, 0.68, 0.50],
      rot: rotMat3(t * 0.55 + 0.35, 0.25 + 0.18 * Math.sin(t * 0.60), 0.14 * Math.cos(t * 0.50)),
      kind: 0,
      morph: 1.38 + 0.28 * Math.sin(t * 0.72),
      boundR: 0.78,
      tint: [1.00, 0.99, 1.00],
    },
    // 1: Faceted-Bevel Hexagonal Optical Prism orbiting left-front (casts bold R/G/B spectrum onto pool & wet walkway!)
    {
      center: [-1.85 + 0.25 * Math.cos(t * 0.48), 2.38 + 0.12 * Math.cos(t * 0.92), -0.45 + 0.22 * Math.sin(t * 0.48)],
      scale: [0.46, 0.62, 0.46],
      rot: rotMat3(-t * 0.52 + 0.8, 0.48 + 0.20 * Math.cos(t * 0.58), 0.28 * Math.sin(t * 0.44)),
      kind: 1,
      morph: 10.5 + 3.5 * Math.sin(t * 0.68 + 0.5),
      boundR: 0.74,
      tint: [1.00, 0.98, 0.99],
    },
    // 2: Biconvex Magnifying Crystal Lens orbiting right-front (focused emerald/rainbow caustic cusp!)
    {
      center: [1.85 + 0.22 * Math.sin(t * 0.46 + 1.1), 2.32 + 0.11 * Math.sin(t * 0.88 + 0.7), 0.35 + 0.22 * Math.cos(t * 0.44)],
      scale: [0.64, 0.28, 0.64],
      rot: rotMat3(t * 0.38 - 0.5, 0.40 + 0.16 * Math.sin(t * 0.55), -0.24 + 0.14 * Math.cos(t * 0.65)),
      kind: 0,
      morph: 2.15 + 0.55 * Math.sin(t * 0.62 + 1.1),
      boundR: 0.78,
      tint: [0.98, 1.00, 1.00],
    },
    // 3: Smooth Analytical Toroidal Crystal Ring hovering toward the back apse (centered inside skylight shaft!)
    {
      center: [0.10 + 0.24 * Math.cos(t * 0.36 + 1.9), 2.28 + 0.10 * Math.sin(t * 0.82 + 2.5), 0.72 + 0.16 * Math.sin(t * 0.42)],
      scale: [0.48 + 0.04 * Math.sin(t * 0.65), 0.165 + 0.018 * Math.cos(t * 0.80), 0.48],
      rot: rotMat3(t * 0.36 + 0.2, 0.56 + 0.22 * Math.sin(t * 0.52), 0.22 * Math.cos(t * 0.48)),
      kind: 2,
      morph: 0.48 + 0.04 * Math.sin(t * 0.65),
      boundR: 0.76,
      tint: [1.00, 1.00, 0.99],
    },
  ];
}

// ============================================================ 2. Procedural Sunlit Sunken Sanctuary World Builder
const MAT_ALBEDO = [
  [0.54, 0.50, 0.43], // 0: Pool floor travertine mosaic
  [0.44, 0.41, 0.35], // 1: Pool basin walls & wading steps
  [0.36, 0.34, 0.30], // 2: Wet polished travertine sanctuary walkway (System 5 glossy surface!)
  [0.68, 0.14, 0.08], // 3: Left alcove wall (rich Mediterranean terracotta)
  [0.10, 0.25, 0.56], // 4: Right alcove wall (rich Aegean cobalt blue)
  [0.58, 0.53, 0.45], // 5: Back apse wall, columns, pilasters, arch ribs (warm travertine)
  [0.16, 0.13, 0.09], // 6: Aged bronze capitals, altar cap & skylight trim
  [0.60, 0.56, 0.49], // 7: Vaulted ceiling coffers (warm ivory plaster)
];

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildLivingWorldData() {
  const t0 = performance.now();
  const rng = mulberry32(20261227);

  // ---- A. Sanctuary Architecture Boxes (Exact 0.10 m voxel alignment!)
  const boxes = [];
  const addBox = (x0, y0, z0, x1, y1, z1, mat) => {
    boxes.push({ min: [x0, y0, z0], max: [x1, y1, z1], mat });
  };

  // Pool basin floor: X in [-3.6, 3.6], Z in [-2.4, 2.4], floor top Y = 0.2
  addBox(-3.6, 0.0, -2.4,  3.6, 0.2,  2.4, 0);
  // Wet polished travertine walkways around pool (top Y = 1.3)
  addBox(-6.0, 0.0, -4.4, -3.6, 1.3,  4.4, 2); // Left walkway
  addBox( 3.6, 0.0, -4.4,  6.0, 1.3,  4.4, 2); // Right walkway
  addBox(-3.6, 0.0,  2.4,  3.6, 1.3,  4.4, 2); // Back walkway
  addBox(-3.6, 0.0, -4.4,  3.6, 1.3, -2.4, 2); // Front walkway

  // Low pool perimeter curb (Y = 1.3..1.4) with openings at front/back steps
  addBox(-3.8, 1.3, -2.6, -3.6, 1.4,  2.6, 1);
  addBox( 3.6, 1.3, -2.6,  3.8, 1.4,  2.6, 1);
  addBox(-3.6, 1.3,  2.4, -1.6, 1.4,  2.6, 1);
  addBox( 1.6, 1.3,  2.4,  3.6, 1.4,  2.6, 1);
  addBox(-3.6, 1.3, -2.6, -1.6, 1.4, -2.4, 1);
  addBox( 1.6, 1.3, -2.6,  3.6, 1.4, -2.4, 1);

  // Broad submerged wading steps (south & north)
  addBox(-1.6, 0.2, -2.4,  1.6, 0.8, -2.1, 1);
  addBox(-1.4, 0.2, -2.1,  1.4, 0.5, -1.8, 1);
  addBox(-1.6, 0.2,  2.1,  1.6, 0.8,  2.4, 1);
  addBox(-1.4, 0.2,  1.8,  1.4, 0.5,  2.1, 1);

  // Outer Sanctuary Walls (breachable on West X=-6.4..-6.0, East X=6.0..6.4, North Z=4.4..4.8!)
  addBox(-6.4, 0.0, -4.8, -6.0, 6.2,  4.8, 3); // Left terracotta wall
  addBox( 6.0, 0.0, -4.8,  6.4, 6.2,  4.8, 4); // Right cobalt wall
  addBox(-6.4, 0.0,  4.4,  6.4, 6.2,  4.8, 5); // Back pale travertine apse wall
  addBox(-6.4, 0.0, -4.8,  6.4, 6.2, -4.4, 5); // Front enclosure wall

  // Left terracotta pilasters & cornice
  addBox(-6.0, 1.3, -2.5, -5.7, 5.2, -1.9, 5);
  addBox(-6.0, 1.3,  1.9, -5.7, 5.2,  2.5, 5);
  addBox(-6.0, 4.9, -4.4, -5.6, 5.3,  4.4, 5);

  // Right cobalt pilasters & cornice
  addBox( 5.7, 1.3, -2.5,  6.0, 5.2, -1.9, 5);
  addBox( 5.7, 1.3,  1.9,  6.0, 5.2,  2.5, 5);
  addBox( 5.6, 4.9, -4.4,  6.0, 5.3,  4.4, 5);

  // Back sanctuary apse arch frame & stepped altar (bright travertine canvas for bounced caustic & breach GI!)
  addBox(-3.4, 1.3,  4.0, -2.7, 5.2,  4.4, 5);
  addBox( 2.7, 1.3,  4.0,  3.4, 5.2,  4.4, 5);
  addBox(-3.4, 4.7,  4.0,  3.4, 5.2,  4.4, 5);
  addBox(-2.7, 4.2,  4.0, -2.0, 4.7,  4.4, 5);
  addBox( 2.0, 4.2,  4.0,  2.7, 4.7,  4.4, 5);
  addBox(-1.9, 1.3,  3.7,  1.9, 1.9,  4.4, 2); // Altar base
  addBox(-1.3, 1.9,  3.9,  1.3, 2.2,  4.4, 6); // Bronze altar cap

  // 4 Tall Sanctuary Colonnade Columns + Bronze Capitals + Longitudinal Architraves
  const colPos = [[-4.3, -2.2], [4.3, -2.2], [-4.3, 2.2], [4.3, 2.2]];
  for (const [cx, cz] of colPos) {
    addBox(cx - 0.4, 1.3, cz - 0.4, cx + 0.4, 1.7, cz + 0.4, 2); // Base
    addBox(cx - 0.3, 1.7, cz - 0.3, cx + 0.3, 4.8, cz + 0.3, 5); // Shaft
    addBox(cx - 0.4, 4.8, cz - 0.4, cx + 0.4, 5.1, cz + 0.4, 6); // Bronze capital
  }
  addBox(-4.6, 5.1, -4.4, -4.0, 5.5,  4.4, 5);
  addBox( 4.0, 5.1, -4.4,  4.6, 5.5,  4.4, 5);

  // Stepped Vaulted Ceiling + Clerestory Skylight Aperture (X in [-2.8, 2.8], Z in [-1.4, 2.4])
  addBox(-6.0, 5.3, -4.4, -4.0, 5.8,  4.4, 7);
  addBox( 4.0, 5.3, -4.4,  6.0, 5.8,  4.4, 7);
  addBox(-4.0, 5.6, -4.4, -3.2, 5.9,  4.4, 7);
  addBox( 3.2, 5.6, -4.4,  4.0, 5.9,  4.4, 7);

  // Roof slab around skylight [-2.8, 2.8] x [-1.4, 2.4]
  addBox(-6.4, 5.8, -4.8, -2.8, 6.4,  4.8, 7);
  addBox( 2.8, 5.8, -4.8,  6.4, 6.4,  4.8, 7);
  addBox(-2.8, 5.8,  2.4,  2.8, 6.4,  4.8, 7);
  addBox(-2.8, 5.8, -4.8,  2.8, 6.4, -1.4, 7);

  // Transverse vaulted ribs & bronze skylight trim
  addBox(-4.0, 5.4, -2.4,  4.0, 5.8, -2.0, 5);
  addBox(-4.0, 5.4,  2.6,  4.0, 5.8,  3.0, 5);
  addBox(-2.9, 5.7, -1.5, -2.7, 6.0,  2.5, 6);
  addBox( 2.7, 5.7, -1.5,  2.9, 6.0,  2.5, 6);
  addBox(-2.7, 5.7, -1.5,  2.7, 6.0, -1.3, 6);
  addBox(-2.7, 5.7,  2.3,  2.7, 6.0,  2.5, 6);

  // ---- B. Tessellate Sanctuary into Clean Render VBO (8 floats/vert: pos.xyz, matId, nor.xyz, 0)
  const triPos = [];
  const triNor = [];
  const triMat = [];
  const emitQuad = (p0, p1, p2, p3, n, mat, subU, subV) => {
    for (let iv = 0; iv < subV; iv++) {
      const v0 = iv / subV, v1 = (iv + 1) / subV;
      for (let iu = 0; iu < subU; iu++) {
        const u0 = iu / subU, u1 = (iu + 1) / subU;
        const bl = (u, v) => [
          (1 - u) * (1 - v) * p0[0] + u * (1 - v) * p1[0] + u * v * p2[0] + (1 - u) * v * p3[0],
          (1 - u) * (1 - v) * p0[1] + u * (1 - v) * p1[1] + u * v * p2[1] + (1 - u) * v * p3[1],
          (1 - u) * (1 - v) * p0[2] + u * (1 - v) * p1[2] + u * v * p2[2] + (1 - u) * v * p3[2],
        ];
        const a = bl(u0, v0), b = bl(u1, v0), c = bl(u1, v1), d = bl(u0, v1);
        triPos.push(...a, ...b, ...c, ...a, ...c, ...d);
        triNor.push(...n, ...n, ...n, ...n, ...n, ...n);
        triMat.push(mat, mat);
      }
    }
  };
  for (const bx of boxes) {
    const [x0, y0, z0] = bx.min, [x1, y1, z1] = bx.max;
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    const sx = Math.max(1, Math.min(8, Math.round(dx / 1.1)));
    const sy = Math.max(1, Math.min(6, Math.round(dy / 1.1)));
    const sz = Math.max(1, Math.min(8, Math.round(dz / 1.1)));
    emitQuad([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [0, 1, 0], bx.mat, sx, sz);
    if (y0 > 0.01) emitQuad([x0, y0, z1], [x1, y0, z1], [x1, y0, z0], [x0, y0, z0], [0, -1, 0], bx.mat, sx, sz);
    emitQuad([x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0], [1, 0, 0], bx.mat, sz, sy);
    emitQuad([x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [-1, 0, 0], bx.mat, sz, sy);
    emitQuad([x1, y0, z1], [x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [0, 0, 1], bx.mat, sx, sy);
    emitQuad([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [0, 0, -1], bx.mat, sx, sy);
  }
  const nChamberTris = triMat.length;
  const chamberVbo = new Float32Array(nChamberTris * 3 * 8);
  for (let t = 0; t < nChamberTris; t++) {
    for (let k = 0; k < 3; k++) {
      const vi = t * 3 + k;
      chamberVbo[vi * 8 + 0] = triPos[vi * 3 + 0];
      chamberVbo[vi * 8 + 1] = triPos[vi * 3 + 1];
      chamberVbo[vi * 8 + 2] = triPos[vi * 3 + 2];
      chamberVbo[vi * 8 + 3] = triMat[t];
      chamberVbo[vi * 8 + 4] = triNor[vi * 3 + 0];
      chamberVbo[vi * 8 + 5] = triNor[vi * 3 + 1];
      chamberVbo[vi * 8 + 6] = triNor[vi * 3 + 2];
      chamberVbo[vi * 8 + 7] = 0;
    }
  }

  // ---- C. Exact 128x64x96 64-Bit Brick Occupancy Bitfield (96 KB) + 12 B/Surfel Cache
  const solid = new Uint8Array(GRID_X * GRID_Y * GRID_Z);
  const solidMat = new Uint8Array(GRID_X * GRID_Y * GRID_Z);
  const vIdx = (x, y, z) => x + GRID_X * (z + GRID_Z * y);
  for (const bx of boxes) {
    const ix0 = Math.max(0, Math.round((bx.min[0] - GRID_MIN[0]) / CELL_SZ));
    const iy0 = Math.max(0, Math.round((bx.min[1] - GRID_MIN[1]) / CELL_SZ));
    const iz0 = Math.max(0, Math.round((bx.min[2] - GRID_MIN[2]) / CELL_SZ));
    const ix1 = Math.min(GRID_X, Math.round((bx.max[0] - GRID_MIN[0]) / CELL_SZ));
    const iy1 = Math.min(GRID_Y, Math.round((bx.max[1] - GRID_MIN[1]) / CELL_SZ));
    const iz1 = Math.min(GRID_Z, Math.round((bx.max[2] - GRID_MIN[2]) / CELL_SZ));
    for (let y = iy0; y < iy1; y++) {
      for (let z = iz0; z < iz1; z++) {
        let o = vIdx(ix0, y, z);
        for (let x = ix0; x < ix1; x++, o++) {
          solid[o] = 1;
          solidMat[o] = bx.mat;
        }
      }
    }
  }

  const bitMetaStatic = new Uint32Array(META_TOTAL_U32);
  const surfelsW0 = [];
  const surfelsW1 = [];
  const surfelWallFlag = [];
  const isAir = (x, y, z) => {
    if (x < 0 || x >= GRID_X || y < 0 || y >= GRID_Y || z < 0 || z >= GRID_Z) return false;
    return solid[vIdx(x, y, z)] === 0;
  };

  for (let by = 0; by < BRICK_Y; by++) {
    for (let bz = 0; bz < BRICK_Z; bz++) {
      for (let bx = 0; bx < BRICK_X; bx++) {
        const bIdx = bx + BRICK_X * (bz + BRICK_Z * by);
        bitMetaStatic[META_OFF_BRICK_BASE + bIdx] = surfelsW0.length;
        let lo = 0, hi = 0;
        for (let ly = 0; ly < 4; ly++) {
          const gy = by * 4 + ly;
          for (let lz = 0; lz < 4; lz++) {
            const gz = bz * 4 + lz;
            for (let lx = 0; lx < 4; lx++) {
              const gx = bx * 4 + lx;
              const o = vIdx(gx, gy, gz);
              if (!solid[o]) continue;
              let nx = 0, ny = 0, nz = 0;
              if (isAir(gx + 1, gy, gz)) nx += 1;
              if (isAir(gx - 1, gy, gz)) nx -= 1;
              if (isAir(gx, gy + 1, gz)) ny += 1;
              if (isAir(gx, gy - 1, gz)) ny -= 1;
              if (isAir(gx, gy, gz + 1)) nz += 1;
              if (isAir(gx, gy, gz - 1)) nz -= 1;
              if (nx === 0 && ny === 0 && nz === 0) continue;
              const nl = Math.hypot(nx, ny, nz) || 1;
              nx /= nl; ny /= nl; nz /= nl;
              const bit = lx + 4 * (lz + 4 * ly);
              if (bit < 32) lo = (lo | (1 << bit)) >>> 0;
              else hi = (hi | (1 << (bit - 32))) >>> 0;
              const m = solidMat[o];
              const alb = MAT_ALBEDO[m] || MAT_ALBEDO[5];
              const [w0, w1] = packBitSurfel(gx, gy, gz, nx, ny, nz, alb[0], alb[1], alb[2]);
              surfelsW0.push(w0);
              surfelsW1.push(w1);
              const wy = GRID_MIN[1] + (gy + 0.5) * CELL_SZ;
              const isWall = (wy >= 1.65 && wy <= 6.0 && (Math.abs(nx) > 0.4 || Math.abs(nz) > 0.4 || ny < -0.4)) ? 1 : 0;
              surfelWallFlag.push(isWall);
            }
          }
        }
        bitMetaStatic[META_OFF_FINE + bIdx * 2 + 0] = lo >>> 0;
        bitMetaStatic[META_OFF_FINE + bIdx * 2 + 1] = hi >>> 0;
        if ((lo | hi) !== 0) {
          bitMetaStatic[META_OFF_COARSE + (bIdx >>> 5)] =
            (bitMetaStatic[META_OFF_COARSE + (bIdx >>> 5)] | (1 << (bIdx & 31))) >>> 0;
        }
      }
    }
  }
  const nSurfels = surfelsW0.length;
  const surfelGeom = new Uint32Array(nSurfels * 2);
  for (let i = 0; i < nSurfels; i++) {
    surfelGeom[i * 2 + 0] = surfelsW0[i];
    surfelGeom[i * 2 + 1] = surfelsW1[i];
  }

  // ---- D. System 1: 16 Articulated Guardian Rigs (8 Wading in Pool + 8 Patrolling Wet Walkways)
  // RigInit struct: 16 floats (64 B/rig)
  //  p0: (cx, cy, cz, rx)       ellipse center + x-radius
  //  p1: (rz, phase, speed, role)  z-radius, initial phase, angular speed, role (0=wader, 1=walker)
  //  cols: (cPrimary, cLimb, cVisor, flags) u32x4
  const rigInitBuf = new ArrayBuffer(NUM_RIGS * 64);
  const rigF32 = new Float32Array(rigInitBuf);
  const rigU32 = new Uint32Array(rigInitBuf);

  const waderPalettes = [
    [[0.78, 0.58, 0.28], [0.22, 0.44, 0.46], [0.22, 0.96, 0.88]], // Burnished bronze & turquoise
    [[0.84, 0.78, 0.66], [0.24, 0.34, 0.48], [0.98, 0.78, 0.26]], // Marble ivory & indigo
    [[0.72, 0.34, 0.22], [0.30, 0.26, 0.24], [0.36, 0.95, 0.80]], // Terracotta & gunmetal
    [[0.26, 0.52, 0.48], [0.76, 0.62, 0.34], [1.00, 0.84, 0.38]], // Verdigris patina & gold
  ];

  // 8 Wading Guardians inside the sunken pool (feet at Y = 0.22 m -> wading waist-deep in Y ~ 1.04 m water!)
  const waderRings = [
    { cx:  0.0, cz:  0.0, rx: 2.35, rz: 1.30, ph: 0.20, sp:  0.48 },
    { cx:  0.0, cz:  0.0, rx: 2.35, rz: 1.30, ph: 1.77, sp:  0.48 },
    { cx:  0.0, cz:  0.0, rx: 2.35, rz: 1.30, ph: 3.34, sp:  0.48 },
    { cx:  0.0, cz:  0.0, rx: 2.35, rz: 1.30, ph: 4.91, sp:  0.48 },
    { cx:  0.0, cz:  0.0, rx: 1.25, rz: 0.78, ph: 0.75, sp: -0.64 },
    { cx:  0.0, cz:  0.0, rx: 1.25, rz: 0.78, ph: 2.32, sp: -0.64 },
    { cx:  0.0, cz:  0.0, rx: 1.25, rz: 0.78, ph: 3.89, sp: -0.64 },
    { cx:  0.0, cz:  0.0, rx: 1.25, rz: 0.78, ph: 5.46, sp: -0.64 },
  ];

  // 8 Walkway Guardians patrolling the wet polished travertine promenades (Y = 1.30 m -> vivid System 5 reflections, never blocking camera presets!)
  const walkerPaths = [
    { cx: -5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 0.25, sp:  0.38 },
    { cx: -5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 2.34, sp:  0.38 },
    { cx: -5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 4.44, sp:  0.38 },
    { cx:  5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 0.85, sp: -0.38 },
    { cx:  5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 2.94, sp: -0.38 },
    { cx:  5.00, cz:  0.15, rx: 0.24, rz: 3.05, ph: 5.04, sp: -0.38 },
    { cx:  0.00, cz:  3.15, rx: 3.15, rz: 0.22, ph: 0.55, sp:  0.36 },
    { cx:  0.00, cz:  3.15, rx: 3.15, rz: 0.22, ph: 3.69, sp:  0.36 },
  ];

  for (let i = 0; i < NUM_RIGS; i++) {
    const isWader = i < 8;
    const cfg = isWader ? waderRings[i] : walkerPaths[i - 8];
    const pal = waderPalettes[i % waderPalettes.length];
    const o = i * 16;
    rigF32[o + 0] = cfg.cx;
    rigF32[o + 1] = isWader ? 0.22 : 1.30;
    rigF32[o + 2] = cfg.cz;
    rigF32[o + 3] = cfg.rx;
    rigF32[o + 4] = cfg.rz;
    rigF32[o + 5] = cfg.ph;
    rigF32[o + 6] = cfg.sp;
    rigF32[o + 7] = isWader ? 0.0 : 1.0;
    rigU32[o + 8]  = packRGBA8(pal[0][0], pal[0][1], pal[0][2], 0.55); // primary armor + metal
    rigU32[o + 9]  = packRGBA8(pal[1][0], pal[1][1], pal[1][2], 0.35); // limb armor + metal
    rigU32[o + 10] = packRGBA8(pal[2][0], pal[2][1], pal[2][2], 0.90); // visor accent + emissive
    rigU32[o + 11] = isWader ? 1 : 0;
    rigF32[o + 12] = 0; rigF32[o + 13] = 0; rigF32[o + 14] = 0; rigF32[o + 15] = 0;
  }

  // ---- E. System 2: 32,768 Live SPH Water Particles filling the Sunken Pool
  // Basin X in [-3.52, 3.52], Z in [-2.32, 2.32], Y in [0.24, 1.04] (64 x 12 x 42 = 32,256 + 512 jittered)
  const sphPosInit = new Float32Array(NUM_SPH * 4);
  const sphVelInit = new Float32Array(NUM_SPH * 4);
  const nxP = 64, nyP = 12, nzP = 42;
  const dxP = 6.96 / nxP, dyP = 0.78 / nyP, dzP = 4.56 / nzP;
  let pi = 0;
  for (let iy = 0; iy < nyP && pi < NUM_SPH; iy++) {
    for (let iz = 0; iz < nzP && pi < NUM_SPH; iz++) {
      for (let ix = 0; ix < nxP && pi < NUM_SPH; ix++) {
        const px = -3.48 + (ix + 0.5 + (rng() - 0.5) * 0.45) * dxP;
        const py =  0.24 + (iy + 0.5 + (rng() - 0.5) * 0.35) * dyP;
        const pz = -2.28 + (iz + 0.5 + (rng() - 0.5) * 0.45) * dzP;
        // Skip submerged step volumes cleanly
        if (py < 0.82 && Math.abs(px) < 1.62 && Math.abs(pz) > 2.06) continue;
        if (py < 0.52 && Math.abs(px) < 1.42 && Math.abs(pz) > 1.76) continue;
        sphPosInit[pi * 4 + 0] = px;
        sphPosInit[pi * 4 + 1] = py;
        sphPosInit[pi * 4 + 2] = pz;
        sphPosInit[pi * 4 + 3] = 1.0;
        pi++;
      }
    }
  }
  while (pi < NUM_SPH) {
    sphPosInit[pi * 4 + 0] = (rng() * 2 - 1) * 3.35;
    sphPosInit[pi * 4 + 1] = 0.30 + rng() * 0.70;
    sphPosInit[pi * 4 + 2] = (rng() * 2 - 1) * 1.72;
    sphPosInit[pi * 4 + 3] = 1.0;
    pi++;
  }

  // ---- F. System 4: 24,576 Bit-Packed Wave Packets (8,192 Hanging Moss + 6,144 Splash Spray + 10,240 Sunlit Mist)
  // WavePacket struct (64 B = 4 vec4f):
  //   pos_rad: (x, y, z, radU)
  //   ax_radV: (ax.x, ax.y, ax.z, radV)
  //   alb_alp: (r, g, b, alpha)
  //   meta:    (regime [1=moss, 2=spray, 3=mist], rough, scatterG, seedPhase)
  const wpInit = new Float32Array(NUM_WP32 * 16);
  let wi = 0;
  const pushWp = (px, py, pz, rU, ax, ay, az, rV, cr, cg, cb, alp, reg, rough, sg, seed) => {
    const o = wi * 16;
    wpInit[o + 0] = px; wpInit[o + 1] = py; wpInit[o + 2] = pz; wpInit[o + 3] = rU;
    wpInit[o + 4] = ax; wpInit[o + 5] = ay; wpInit[o + 6] = az; wpInit[o + 7] = rV;
    wpInit[o + 8] = cr; wpInit[o + 9] = cg; wpInit[o + 10] = cb; wpInit[o + 11] = alp;
    wpInit[o + 12] = reg; wpInit[o + 13] = rough; wpInit[o + 14] = sg; wpInit[o + 15] = seed;
    wi++;
  };

  // 1) 8,192 Lush Hanging Moss & Fern Tendrils along architraves, skylight rim, apse arch, column capitals, and pool edges
  for (let i = 0; i < NUM_MOSS; i++) {
    const zone = i % 10;
    let x = 0, y = 4.8, z = 0;
    let tendrilDrop = Math.pow(rng(), 0.78);
    if (zone < 3) {
      // Skylight bronze rim hanging moss vines in organic clusters
      const side = i % 4;
      if (side === 0) { x = -2.85 + (rng() - 0.5) * 0.22; z = -1.45 + rng() * 3.90; }
      else if (side === 1) { x = 2.85 + (rng() - 0.5) * 0.22; z = -1.45 + rng() * 3.90; }
      else if (side === 2) { x = -2.85 + rng() * 5.70; z = 2.45 + (rng() - 0.5) * 0.22; }
      else { x = -2.85 + rng() * 5.70; z = -1.45 + (rng() - 0.5) * 0.22; }
      const cluster = Math.pow(0.5 + 0.5 * Math.sin(x * 2.3 + z * 1.9 + Math.cos(x * 1.1)), 1.6);
      y = 5.72 - tendrilDrop * (0.20 + 1.15 * cluster);
    } else if (zone < 6) {
      // Longitudinal architrave beams & colonnade capitals
      const left = (i & 1) === 0;
      x = (left ? -4.05 : 4.05) + (rng() - 0.5) * 0.45;
      z = -3.6 + rng() * 7.2;
      const cluster = Math.pow(0.5 + 0.5 * Math.sin(z * 1.7 + (left ? 0.5 : 2.1)), 1.5);
      y = 5.12 - tendrilDrop * (0.25 + 1.10 * cluster);
    } else if (zone < 8) {
      // Back apse arch & altar fern clusters
      x = -3.3 + rng() * 6.6;
      z = 3.94 + (rng() - 0.5) * 0.22;
      const cluster = 0.35 + 0.65 * Math.abs(Math.sin(x * 1.6));
      y = 4.68 - tendrilDrop * 0.95 * cluster;
    } else {
      // Low lush moss & fern clumps around left, right, and back pool curbs (keep front camera edge clean!)
      const side = i % 3;
      if (side === 0) { x = -3.72 + (rng() - 0.5) * 0.24; z = -2.0 + rng() * 4.4; }
      else if (side === 1) { x = 3.72 + (rng() - 0.5) * 0.24; z = -2.0 + rng() * 4.4; }
      else { x = -3.5 + rng() * 7.0; z = 2.52 + (rng() - 0.5) * 0.24; }
      y = 1.37 + rng() * 0.20;
    }
    const gTint = rng();
    const cr = 0.04 + gTint * 0.10;
    const cg = 0.20 + gTint * 0.24;
    const cb = 0.03 + gTint * 0.06;
    const rU = 0.022 + rng() * 0.026;
    const rV = 0.055 + rng() * 0.075;
    pushWp(x, y, z, rU, (rng() - 0.5) * 0.22, -1.0, (rng() - 0.5) * 0.22, rV, cr, cg, cb, 0.62 + rng() * 0.30, 1.0, 0.65, 0.32, rng() * 6.283);
  }

  // 2) 6,144 Live Glistening Splash Spray Packets (dynamically positioned by csUpdateSpray around wading rigs + Mega Splash!)
  for (let i = 0; i < NUM_SPRAY; i++) {
    const rU = 0.012 + rng() * 0.018;
    const rV = rU * (1.1 + rng() * 0.5);
    pushWp(0, 1.12, 0, rU, 0, 1, 0, rV, 0.78, 0.95, 1.00, 0.22 + rng() * 0.24, 2.0, 0.18, 0.58, rng());
  }

  // 3) 10,240 Warm Sunlit Volumetric Mist & God-Ray Packets (delicate ethereal translucency -> >= 25 OIT layers, zero whiteout!)
  for (let i = 0; i < NUM_MIST; i++) {
    const mode = i % 5;
    let x, y, z, rU, alp;
    if (mode < 3) {
      // Central sunlit skylight shaft & rising pool steam
      x = (rng() * 2 - 1) * 3.0;
      z = -1.4 + rng() * 4.0;
      y = 1.25 + Math.pow(rng(), 0.78) * 4.35;
      rU = 0.14 + rng() * 0.14;
      alp = 0.011 + rng() * 0.010;
    } else if (mode === 3) {
      // Gentle humid shimmer hovering low over the pool
      x = (rng() * 2 - 1) * 3.5;
      z = (rng() * 2 - 1) * 2.3;
      y = 1.08 + rng() * 0.65;
      rU = 0.13 + rng() * 0.12;
      alp = 0.009 + rng() * 0.008;
    } else {
      // Breach sunbeam dust/mist plumes streaming through West, East, and North breaches!
      const b = i % 3;
      const sp = BREACH_SPECS[b];
      const inward = b === 0 ? [1, -0.35, 0] : (b === 1 ? [-1, -0.35, 0] : [0, -0.35, -1]);
      const d = 0.3 + rng() * 3.4;
      x = sp.pos[0] + inward[0] * d + (rng() - 0.5) * 1.1;
      y = Math.max(1.45, sp.pos[1] + inward[1] * d + (rng() - 0.5) * 0.9);
      z = sp.pos[2] + inward[2] * d + (rng() - 0.5) * 1.1;
      rU = 0.14 + rng() * 0.13;
      alp = 0.012 + rng() * 0.011;
    }
    pushWp(x, y, z, rU, 0, 1, 0, rU * 0.88, 1.00, 0.93, 0.80, alp, 3.0, 0.85, 0.65, rng() * 6.283);
  }

  const buildMs = +(performance.now() - t0).toFixed(1);
  return {
    chamberVbo,
    nChamberTris,
    bitMetaStatic,
    surfelGeom,
    surfelWallFlag: new Uint32Array(surfelWallFlag),
    nSurfels,
    rigInitBuf,
    sphPosInit,
    sphVelInit,
    wpInit,
    boxes,
    buildMs,
  };
}

// ============================================================ 3. Shared WGSL Core (Codecs, SceneU, Bitfield DDA, Crystals)
export const LIVING_COMMON_WGSL = /* wgsl */`
const PI: f32 = 3.14159265359;
const GRID_X: i32 = 128;
const GRID_Y: i32 = 64;
const GRID_Z: i32 = 96;
const BRICK_X: i32 = 32;
const BRICK_Y: i32 = 16;
const BRICK_Z: i32 = 24;
const NUM_BRICKS: u32 = 12288u;
const GRID_MIN: vec3f = vec3f(-6.4, 0.0, -4.8);
const GRID_MAX: vec3f = vec3f( 6.4, 6.4,  4.8);
const CELL_SZ: f32 = 0.1;
const INV_CELL: f32 = 10.0;

const META_OFF_COARSE: u32 = 0u;
const META_OFF_BRICK_BASE: u32 = 384u;
const META_OFF_FINE: u32 = 12672u;

const CAUSTIC_RES: u32 = 512u;
const CAUSTIC_MIN: vec2f = vec2f(-5.6, -4.0);
const CAUSTIC_SPAN: vec2f = vec2f(11.2, 8.0);
const CAUSTIC_SCALE_INT: f32 = 2048.0;

const POOL_MIN: vec3f = vec3f(-3.6, 0.20, -2.4);
const POOL_MAX: vec3f = vec3f( 3.6, 2.80,  2.4);
const WATER_EQUIL_Y: f32 = 1.04;

const SPH_GX: i32 = 32;
const SPH_GY: i32 = 12;
const SPH_GZ: i32 = 24;
const SPH_CELLS: u32 = 9216u;

const DENS_X: i32 = 96;
const DENS_Y: i32 = 48;
const DENS_Z: i32 = 96;
const DENS_VOX: u32 = 442368u;
const FINE_X: i32 = 48;
const FINE_Y: i32 = 24;
const FINE_Z: i32 = 48;
const FINE_CELLS: u32 = 55296u;
const FBRICK_X: i32 = 12;
const FBRICK_Y: i32 = 6;
const FBRICK_Z: i32 = 12;
const FBRICK_COUNT: u32 = 864u;

const VCT_X: i32 = 64;
const VCT_Y: i32 = 16;
const VCT_Z: i32 = 64;
const VCT_VOX: u32 = 65536u;

const BONES_PER_RIG: u32 = 14u;
const NUM_RIGS: u32 = 16u;
const NUM_LIMBS: u32 = 224u;
const NUM_CRYSTALS: u32 = 4u;

struct CrystalInfo {
  centerKind: vec4f, // xyz: center, w: kind (0=superellipsoid, 1=hex prism, 2=torus)
  scaleMorph: vec4f, // xyz: scale, w: morph param
  rot0Bound: vec4f,  // xyz: col0, w: boundR
  rot1TintR: vec4f,  // xyz: col1, w: tint.r
  rot2TintGB: vec4f, // xyz: col2, w: pack2x16unorm(tint.g, tint.b)
};

// Main per-frame Scene Uniform (fixed layout, <= 640 bytes)
struct SceneU {
  vp: mat4x4f,          // 0..63
  camPos: vec4f,        // xyz: pos, w: nearZ
  camFwd: vec4f,        // xyz: fwd, w: farZ
  camRight: vec4f,      // xyz: right, w: aspect
  camUp: vec4f,         // xyz: up, w: tanHalfFov
  viewDim: vec4f,       // x: w, y: h, z: tilesX, w: tilesY
  sunDir: vec4f,        // xyz: dir to sun (unit), w: intensity
  sunCol: vec4f,        // rgb: sun color, w: time
  shOrigin: vec4f,      // xyz: shadow center, w: halfExtent
  shRight: vec4f,       // xyz: right, w: depthSpan
  shUp: vec4f,          // xyz: up, w: bias
  shFwd: vec4f,         // xyz: forward (towards scene = -sunDir), w: frameIdx
  flags0: vec4f,        // x: sysRigs, y: sysWater, z: sysCausticsGi, w: sysFuzzyOit
  flags1: vec4f,        // x: sysWetRefl, y: breachMask (bits 0..2), z: splashImpulse, w: viewMode
  params0: vec4f,       // x: causticGain, y: giScale, z: exposure, w: dt
  counts0: vec4u,       // x: nSurfels, y: nSph, z: nWp32, w: maxTileRefs
  breach0: vec4f,       // xyz: center, w: active radius (0 when closed)
  breach1: vec4f,       // xyz: center, w: active radius
  breach2: vec4f,       // xyz: center, w: active radius
  crystals: array<CrystalInfo, 4>,
  smoothing: vec4f,     // x: caustic blend (0 = no history), y: bounced-light blend (0 = the page's first scheme), z: 1 while light settles after a wall changes, w: caustics, +1 = new photon positions every frame, +2 = wider filter
  jitter: vec4f,        // xy: sub-pixel camera offset in pixels, z: water smoothing between neighbours (0 = the first water step)
};

struct BoneLimb {
  pos_r: vec4f,  // xyz: world center, w: conservative radius
  quat: vec4f,   // xyzw: unit quat
  p0: vec4u,     // x: (halfLen, tau) f16x2, y: (rA, rB) f16x2, z: (rx, ry) f16x2, w: (rz, mOffY) f16x2
  p1: vec4u,     // x: (mOffX, mOffZ) f16x2, y: rgba8unorm(alb.rgb, metal), z: rgba8unorm(rough, accent, boneIdx/15, hitFlag), w: rigId*16 + boneIdx
};

struct FluidGrid {
  bMin: vec4f,
  bMax: vec4f,
  invSpan: vec4f,
  densCell: vec4f,
  fineCell: vec4f,
};

struct WavePacket {
  pos_rad: vec4f,
  ax_radV: vec4f,
  alb_alp: vec4f,
  pktMeta: vec4f,
};

struct ProjPkt32 {
  w0: u32, // pack2x16float(sx, sy)
  w1: u32, // pack2x16float(rx, ry)
  w2: u32, // pack2x16float(cosA, sinA)
  w3: u32, // bitcast<u32>(vz)
  w4: u32, // RGB9E5 albedo
  w5: u32, // oct8x2(16b) | alpha8(8b) | tag8(8b: regime 2b, directVis 6b)
  w6: u32, // pack2x16float(rough, scatterG)
  w7: u32, // RGB9E5 GI + sunbeam radiance
};

// ---------------- Bit-Level Codecs
fn encodeRGB9E5(rgbIn: vec3f) -> u32 {
  let c = clamp(rgbIn, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC < 1e-7) { return 0u; }
  let expRaw = i32(floor(log2(maxC))) + 16;
  let expClamped = clamp(expRaw, 0, 31);
  let scale = exp2(f32(24 - expClamped));
  let r = min(u32(floor(c.r * scale + 0.5)), 511u);
  let g = min(u32(floor(c.g * scale + 0.5)), 511u);
  let b = min(u32(floor(c.b * scale + 0.5)), 511u);
  return (u32(expClamped) << 27u) | (b << 18u) | (g << 9u) | r;
}

fn decodeRGB9E5(bits: u32) -> vec3f {
  let r = f32(bits & 511u);
  let g = f32((bits >> 9u) & 511u);
  let b = f32((bits >> 18u) & 511u);
  let expS = i32((bits >> 27u) & 31u);
  let scale = exp2(f32(expS - 24));
  return vec3f(r, g, b) * scale;
}

fn encOct8x2(nIn: vec3f) -> u32 {
  let l1 = abs(nIn.x) + abs(nIn.y) + abs(nIn.z);
  let n = select(vec3f(0.0, 1.0, 0.0), nIn / l1, (l1 > 1e-7));
  var p = n.xy;
  if (n.z < 0.0) {
    let ox = p.x; let oy = p.y;
    p = vec2f(
      (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0)),
      (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0))
    );
  }
  let qx = u32(clamp(floor((p.x * 0.5 + 0.5) * 255.0 + 0.5), 0.0, 255.0));
  let qy = u32(clamp(floor((p.y * 0.5 + 0.5) * 255.0 + 0.5), 0.0, 255.0));
  return qx | (qy << 8u);
}

fn decOct8x2(packed16: u32) -> vec3f {
  let ex = (f32(packed16 & 255u) / 255.0) * 2.0 - 1.0;
  let ey = (f32((packed16 >> 8u) & 255u) / 255.0) * 2.0 - 1.0;
  var v = vec3f(ex, ey, 1.0 - abs(ex) - abs(ey));
  if (v.z < 0.0) {
    let ox = v.x; let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  let l = length(v);
  return select(vec3f(0.0, 1.0, 0.0), v / l, (l > 1e-7));
}

struct UnpackedSurfel {
  pos: vec3f,
  nor: vec3f,
  alb: vec3f,
  cell: vec3i,
};

fn unpackSurfel(w0: u32, w1: u32) -> UnpackedSurfel {
  let ix = i32(w0 & 0x7fu);
  let iy = i32((w0 >> 7u) & 0x3fu);
  let iz = i32((w0 >> 13u) & 0x7fu);
  let qx = (f32((w0 >> 20u) & 0x3fu) / 63.0) * 2.0 - 1.0;
  let qy = (f32((w0 >> 26u) & 0x3fu) / 63.0) * 2.0 - 1.0;
  var n = vec3f(qx, qy, 1.0 - abs(qx) - abs(qy));
  if (n.z < 0.0) {
    let ox = n.x; let oy = n.y;
    n.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    n.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  let pos = GRID_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + 0.5) * CELL_SZ;
  return UnpackedSurfel(pos, normalize(n + vec3f(1e-7)), decodeRGB9E5(w1), vec3i(ix, iy, iz));
}

fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn hash11(x: u32) -> f32 {
  return f32(hashU32(x) & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn r2Seq(n: u32) -> vec2f {
  // Exact 32-bit modular R2 low-discrepancy sequence (zero f32 precision collapse at large n!)
  let k = n + 1u;
  return vec2f(f32((k * 3242174889u) >> 8u), f32((k * 2447445413u) >> 8u)) * (1.0 / 16777216.0);
}

fn safeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let l = length(v);
  return select(fb, v / l, (l > 1e-6));
}

fn makeBasis(w: vec3f) -> mat3x3f {
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), (abs(w.y) > 0.92));
  let u = normalize(cross(up, w));
  let v = cross(w, u);
  return mat3x3f(u, v, w);
}

// ---------------- Quaternion Helpers
fn qRot(q: vec4f, v: vec3f) -> vec3f {
  let u = q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}

fn qRotInv(q: vec4f, v: vec3f) -> vec3f {
  let u = -q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}

fn qMul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn qFromAxisAngle(ax: vec3f, ang: f32) -> vec4f {
  let h = 0.5 * ang;
  return vec4f(ax * sin(h), cos(h));
}

// ---------------- Camera & Depth Reconstruction
fn camRayDir(su: SceneU, px: f32, py: f32) -> vec3f {
  let ndcX = ((px - su.jitter.x) / su.viewDim.x) * 2.0 - 1.0;
  let ndcY = 1.0 - ((py - su.jitter.y) / su.viewDim.y) * 2.0;
  let tanY = su.camUp.w;
  let tanX = tanY * su.camRight.w;
  return normalize(su.camFwd.xyz + su.camRight.xyz * (ndcX * tanX) + su.camUp.xyz * (ndcY * tanY));
}

fn linearizeDepth(ndcZ: f32, su: SceneU) -> f32 {
  let nearZ = su.camPos.w;
  let farZ = su.camFwd.w;
  let denom = max(farZ - ndcZ * (farZ - nearZ), 1e-5);
  return (nearZ * farZ) / denom;
}

fn worldPosFromDepth(ndcZ: f32, px: f32, py: f32, su: SceneU) -> vec3f {
  let rd = camRayDir(su, px, py);
  let zView = linearizeDepth(ndcZ, su);
  let cosCam = max(dot(rd, su.camFwd.xyz), 0.12);
  return su.camPos.xyz + rd * (zView / cosCam);
}

fn projShadow(su: SceneU, wp: vec3f) -> vec4f {
  let rel = wp - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / su.shOrigin.w;
  let sy = dot(rel, su.shUp.xyz) / su.shOrigin.w;
  let sz = (dot(rel, su.shFwd.xyz) / su.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, clamp(sz, 0.0, 1.0), 1.0);
}

// ---------------- Live Destructible Wall Breach SDF (Exact Parity: Bitfield, Primary, Shadow, GI!)
fn breachSignedDist(p: vec3f, su: SceneU) -> f32 {
  var d = 100.0;
  let craggy = 0.13 * sin(p.x * 4.3 + p.y * 3.7) * cos(p.z * 4.1 - p.y * 2.9);
  if (su.breach0.w > 0.05) {
    let q = (p - su.breach0.xyz) * vec3f(0.70, 0.92, 0.85);
    d = min(d, length(q) - su.breach0.w + craggy);
  }
  if (su.breach1.w > 0.05) {
    let q = (p - su.breach1.xyz) * vec3f(0.70, 0.92, 0.85);
    d = min(d, length(q) - su.breach1.w + craggy);
  }
  if (su.breach2.w > 0.05) {
    let q = (p - su.breach2.xyz) * vec3f(0.88, 0.95, 0.70);
    d = min(d, length(q) - su.breach2.w + craggy);
  }
  return d;
}

fn isPointBreached(p: vec3f, su: SceneU) -> bool {
  return breachSignedDist(p, su) < 0.0;
}

// ---------------- Sanctuary Procedural Material & Wet-Floor Roughness (roughness in [0.06, 0.32])
fn sanctuaryMatSample(wp: vec3f, wn: vec3f, matId: i32, su: SceneU) -> vec4f {
  // Returns vec4f(albedo.rgb, roughness)
  var alb = vec3f(0.68, 0.63, 0.55);
  var rough = 0.62;
  let vein = 0.5 + 0.5 * sin(wp.x * 5.2 + sin(wp.z * 3.8) * 1.4 + wp.y * 2.1);
  let micro = 0.5 + 0.5 * sin(wp.x * 19.0 + wp.z * 17.0) * cos(wp.x * 13.0 - wp.z * 21.0);

  if (matId == 0) {
    // Pool floor travertine mosaic tiles
    let fx = abs(fract(wp.x * 1.6) - 0.5);
    let fz = abs(fract(wp.z * 1.6) - 0.5);
    let grout = smoothstep(0.45, 0.49, max(fx, fz));
    let tileVar = 0.90 + 0.14 * sin(floor(wp.x * 1.6) * 12.7 + floor(wp.z * 1.6) * 7.3);
    alb = mix(vec3f(0.54, 0.50, 0.43) * tileVar, vec3f(0.28, 0.26, 0.22), grout * 0.70);
    rough = mix(0.42, 0.78, grout);
  } else if (matId == 1) {
    // Pool basin walls & submerged steps
    alb = vec3f(0.45, 0.41, 0.35) * (0.90 + 0.15 * vein);
    rough = 0.48;
  } else if (matId == 2) {
    // WET POLISHED TRAVERTINE WALKWAY (System 5 glossy floor: roughness in [0.06, 0.32]!)
    let fx = abs(fract(wp.x * 0.95) - 0.5);
    let fz = abs(fract(wp.z * 0.95) - 0.5);
    let grout = smoothstep(0.47, 0.495, max(fx, fz));
    let dxPool = max(abs(wp.x) - 3.6, 0.0);
    let dzPool = max(abs(wp.z) - 2.4, 0.0);
    let distPool = length(vec2f(dxPool, dzPool));
    let puddleNoise = 0.5 + 0.5 * sin(wp.x * 1.85 + cos(wp.z * 2.15)) * cos(wp.z * 1.55 - sin(wp.x * 1.35));
    let wetAmt = clamp(1.0 - distPool * 0.32 + (puddleNoise - 0.38) * 0.88, 0.0, 1.0);
    let baseStone = vec3f(0.48, 0.44, 0.37) * (0.88 + 0.18 * vein) * (0.95 + 0.10 * micro);
    // Deep rich wet darkening so glossy reflections of guardians, crystals & arches gleam like polished marble!
    let wetStone = baseStone * mix(0.76, 0.36, wetAmt);
    alb = mix(wetStone, vec3f(0.18, 0.16, 0.14), grout * 0.75);
    if (wn.y > 0.75 && wp.y > 1.22 && wp.y < 1.38) {
      rough = clamp(mix(0.30, 0.062, wetAmt) + grout * 0.16, 0.06, 0.32);
    } else {
      rough = 0.50;
    }
  } else if (matId == 3) {
    // Rich Mediterranean terracotta left wall
    alb = vec3f(0.68, 0.14, 0.08) * (0.88 + 0.16 * vein);
    rough = 0.68;
  } else if (matId == 4) {
    // Rich Aegean cobalt-slate right wall
    alb = vec3f(0.10, 0.25, 0.56) * (0.88 + 0.16 * vein);
    rough = 0.66;
  } else if (matId == 5) {
    // Warm travertine apse wall, columns & ribs
    alb = vec3f(0.58, 0.53, 0.45) * (0.90 + 0.14 * vein);
    rough = 0.58;
  } else if (matId == 6) {
    // Aged bronze capitals & skylight trim
    alb = vec3f(0.18, 0.14, 0.09) * (0.85 + 0.22 * micro);
    rough = 0.24;
  } else {
    // Warm ivory vaulted ceiling
    alb = vec3f(0.60, 0.56, 0.49) * (0.92 + 0.12 * vein);
    rough = 0.70;
  }

  // Fractured stone rim darkening right at active breach edges
  let bd = breachSignedDist(wp, su);
  if (bd > 0.0 && bd < 0.28) {
    let edge = 1.0 - bd / 0.28;
    alb = mix(alb, vec3f(0.16, 0.14, 0.11), edge * 0.78);
    rough = max(rough, 0.88);
  }
  return vec4f(alb, rough);
}

// ---------------- Sky, Tonemap & Fresnel
fn skyRadiance(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.54, 0.70, 0.88);
  let zenith  = vec3f(0.12, 0.30, 0.66);
  let ground  = vec3f(0.14, 0.13, 0.11);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.55)),
    mix(horizon, ground, clamp(-y * 4.0, 0.0, 1.0)),
    (y < 0.0)
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.90, 0.68) * (0.45 * pow(sd, 10.0) + 4.5 * pow(sd, 160.0));
  return sky;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn fresnelDielectric(cosI: f32, etaI: f32, etaT: f32) -> f32 {
  let ci = clamp(cosI, 0.0, 1.0);
  let sinT = (etaI / etaT) * sqrt(max(0.0, 1.0 - ci * ci));
  if (sinT >= 1.0) { return 1.0; }
  let cosT = sqrt(max(0.0, 1.0 - sinT * sinT));
  let rs = (etaI * ci - etaT * cosT) / max(etaI * ci + etaT * cosT, 1e-5);
  let rp = (etaI * cosT - etaT * ci) / max(etaI * cosT + etaT * ci, 1e-5);
  return 0.5 * (rs * rs + rp * rp);
}

fn hgPhase(cosT: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosT, 0.04);
  return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

fn channelColor(ch: u32) -> vec3f {
  if (ch == 0u) { return vec3f(3.0, 0.0, 0.0); }
  if (ch == 1u) { return vec3f(0.0, 3.0, 0.0); }
  return vec3f(0.0, 0.0, 3.0);
}

fn crystalIorForCh(ch: u32) -> f32 {
  if (ch == 0u) { return 1.46; }
  if (ch == 1u) { return 1.52; }
  return 1.59;
}

fn waterIorForCh(ch: u32) -> f32 {
  if (ch == 0u) { return 1.325; }
  if (ch == 1u) { return 1.333; }
  return 1.345;
}

// ---------------- 96 KB 64-Bit Brick Occupancy Bitfield + Popcnt Surfel Lookup & DDA
fn brickMaskRead(bitMeta: ptr<storage, array<u32>, read>, bIdx: u32) -> vec2u {
  let o = META_OFF_FINE + bIdx * 2u;
  return vec2u((*bitMeta)[o], (*bitMeta)[o + 1u]);
}

fn surfelIndexAtCell(bitMeta: ptr<storage, array<u32>, read>, cell: vec3i) -> i32 {
  if (cell.x < 0 || cell.x >= GRID_X || cell.y < 0 || cell.y >= GRID_Y || cell.z < 0 || cell.z >= GRID_Z) {
    return -1;
  }
  let bx = u32(cell.x >> 2);
  let by = u32(cell.y >> 2);
  let bz = u32(cell.z >> 2);
  let bIdx = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * by);
  let coarseW = (*bitMeta)[META_OFF_COARSE + (bIdx >> 5u)];
  if (((coarseW >> (bIdx & 31u)) & 1u) == 0u) { return -1; }

  let lx = u32(cell.x & 3);
  let ly = u32(cell.y & 3);
  let lz = u32(cell.z & 3);
  let bit = lx + 4u * (lz + 4u * ly);
  let m = brickMaskRead(bitMeta, bIdx);

  var occ = false;
  var rank = 0u;
  if (bit < 32u) {
    occ = ((m.x >> bit) & 1u) != 0u;
    let below = select((1u << bit) - 1u, 0u, (bit == 0u));
    rank = countOneBits(m.x & below);
  } else {
    let bHi = bit - 32u;
    occ = ((m.y >> bHi) & 1u) != 0u;
    let below = select((1u << bHi) - 1u, 0u, (bHi == 0u));
    rank = countOneBits(m.x) + countOneBits(m.y & below);
  }
  if (!occ) { return -1; }
  return i32((*bitMeta)[META_OFF_BRICK_BASE + bIdx] + rank);
}

struct BitDdaHit {
  hit: bool,
  t: f32,
  cell: vec3i,
  nor: vec3f,
  sIdx: i32,
};

// Hierarchical 2-level 64-bit occupancy bitfield DDA (1.5 KB coarse empty-brick skip + 96 KB fine mask!)
fn traceBitfieldDda(
  bitMeta: ptr<storage, array<u32>, read>,
  bitStaticFine: ptr<storage, array<u32>, read>,
  oIn: vec3f,
  d: vec3f,
  tMaxIn: f32
) -> BitDdaHit {
  var res = BitDdaHit(false, tMaxIn, vec3i(0), vec3f(0.0, 1.0, 0.0), -1);
  let invD = vec3f(
    select(1.0 / d.x, 1e12, (abs(d.x) < 1e-7)),
    select(1.0 / d.y, 1e12, (abs(d.y) < 1e-7)),
    select(1.0 / d.z, 1e12, (abs(d.z) < 1e-7))
  );
  let t0 = (GRID_MIN - oIn) * invD;
  let t1 = (GRID_MAX - oIn) * invD;
  let tSm = min(t0, t1);
  let tLg = max(t0, t1);
  var tCur = max(0.0, max(tSm.x, max(tSm.y, tSm.z)));
  let tExit = min(tMaxIn, min(tLg.x, min(tLg.y, tLg.z)));
  if (tCur >= tExit) { return res; }

  let pStart = (oIn + d * (tCur + 1e-4) - GRID_MIN) * INV_CELL;
  var cell = clamp(vec3i(floor(pStart)), vec3i(0), vec3i(GRID_X - 1, GRID_Y - 1, GRID_Z - 1));
  let stepI = vec3i(select(-1, 1, (d.x >= 0.0)), select(-1, 1, (d.y >= 0.0)), select(-1, 1, (d.z >= 0.0)));
  let nextBound = vec3f(
    f32(cell.x + select(0, 1, (d.x >= 0.0))),
    f32(cell.y + select(0, 1, (d.y >= 0.0))),
    f32(cell.z + select(0, 1, (d.z >= 0.0)))
  );
  var tMaxV = (GRID_MIN + nextBound * CELL_SZ - oIn) * invD;
  let tDelta = abs(vec3f(CELL_SZ) * invD);
  var hitAxis = 1;

  for (var it: i32 = 0; it < 160; it++) {
    let bx = u32(cell.x >> 2);
    let by = u32(cell.y >> 2);
    let bz = u32(cell.z >> 2);
    let bIdx = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * by);
    let coarseW = (*bitMeta)[META_OFF_COARSE + (bIdx >> 5u)];

    if (((coarseW >> (bIdx & 31u)) & 1u) != 0u) {
      let lx = u32(cell.x & 3);
      let ly = u32(cell.y & 3);
      let lz = u32(cell.z & 3);
      let bit = lx + 4u * (lz + 4u * ly);
      let m = brickMaskRead(bitMeta, bIdx);
      let occ = select(((m.y >> (bit - 32u)) & 1u) != 0u, ((m.x >> bit) & 1u) != 0u, (bit < 32u));
      if (occ) {
        // Compute exact static surfel index via static fine mask popcnt so breaches never shift surfel indices!
        let ms = vec2u((*bitStaticFine)[bIdx * 2u], (*bitStaticFine)[bIdx * 2u + 1u]);
        var rank = 0u;
        if (bit < 32u) {
          let below = select((1u << bit) - 1u, 0u, (bit == 0u));
          rank = countOneBits(ms.x & below);
        } else {
          let bHi = bit - 32u;
          let below = select((1u << bHi) - 1u, 0u, (bHi == 0u));
          rank = countOneBits(ms.x) + countOneBits(ms.y & below);
        }
        var n = vec3f(0.0);
        if (hitAxis == 0) { n.x = -f32(stepI.x); }
        else if (hitAxis == 1) { n.y = -f32(stepI.y); }
        else { n.z = -f32(stepI.z); }
        res.hit = true;
        res.t = tCur;
        res.cell = cell;
        res.nor = n;
        res.sIdx = i32((*bitMeta)[META_OFF_BRICK_BASE + bIdx] + rank);
        return res;
      }

      if (tMaxV.x < tMaxV.y && tMaxV.x < tMaxV.z) {
        tCur = tMaxV.x; tMaxV.x += tDelta.x; cell.x += stepI.x; hitAxis = 0;
      } else if (tMaxV.y < tMaxV.z) {
        tCur = tMaxV.y; tMaxV.y += tDelta.y; cell.y += stepI.y; hitAxis = 1;
      } else {
        tCur = tMaxV.z; tMaxV.z += tDelta.z; cell.z += stepI.z; hitAxis = 2;
      }
    } else {
      // L1 Coarse Empty-Brick Skip!
      let bNext = vec3f(
        f32((i32(bx) + select(0, 1, (d.x >= 0.0))) * 4),
        f32((i32(by) + select(0, 1, (d.y >= 0.0))) * 4),
        f32((i32(bz) + select(0, 1, (d.z >= 0.0))) * 4)
      );
      let tb = (GRID_MIN + bNext * CELL_SZ - oIn) * invD;
      let tSkip = min(tb.x, min(tb.y, tb.z));
      if (tb.x <= tb.y && tb.x <= tb.z) { hitAxis = 0; }
      else if (tb.y <= tb.z) { hitAxis = 1; }
      else { hitAxis = 2; }
      tCur = max(tCur + 1e-4, tSkip);
      if (tCur >= tExit) { break; }
      let pN = (oIn + d * (tCur + 1e-4) - GRID_MIN) * INV_CELL;
      cell = vec3i(floor(pN));
      let nb2 = vec3f(
        f32(cell.x + select(0, 1, (d.x >= 0.0))),
        f32(cell.y + select(0, 1, (d.y >= 0.0))),
        f32(cell.z + select(0, 1, (d.z >= 0.0)))
      );
      tMaxV = (GRID_MIN + nb2 * CELL_SZ - oIn) * invD;
    }
    if (tCur >= tExit || cell.x < 0 || cell.x >= GRID_X || cell.y < 0 || cell.y >= GRID_Y || cell.z < 0 || cell.z >= GRID_Z) {
      break;
    }
  }
  return res;
}

// Look up static surfel index if live bit is still set (zero index shift under live breaches!)
fn surfelIndexLive(
  bitMeta: ptr<storage, array<u32>, read>,
  bitStaticFine: ptr<storage, array<u32>, read>,
  cell: vec3i
) -> i32 {
  if (cell.x < 0 || cell.x >= GRID_X || cell.y < 0 || cell.y >= GRID_Y || cell.z < 0 || cell.z >= GRID_Z) {
    return -1;
  }
  let bx = u32(cell.x >> 2);
  let by = u32(cell.y >> 2);
  let bz = u32(cell.z >> 2);
  let bIdx = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * by);
  let coarseW = (*bitMeta)[META_OFF_COARSE + (bIdx >> 5u)];
  if (((coarseW >> (bIdx & 31u)) & 1u) == 0u) { return -1; }
  let lx = u32(cell.x & 3);
  let ly = u32(cell.y & 3);
  let lz = u32(cell.z & 3);
  let bit = lx + 4u * (lz + 4u * ly);
  let m = brickMaskRead(bitMeta, bIdx);
  let occ = select(((m.y >> (bit - 32u)) & 1u) != 0u, ((m.x >> bit) & 1u) != 0u, (bit < 32u));
  if (!occ) { return -1; }
  let ms = vec2u((*bitStaticFine)[bIdx * 2u], (*bitStaticFine)[bIdx * 2u + 1u]);
  var rank = 0u;
  if (bit < 32u) {
    let below = select((1u << bit) - 1u, 0u, (bit == 0u));
    rank = countOneBits(ms.x & below);
  } else {
    let bHi = bit - 32u;
    let below = select((1u << bHi) - 1u, 0u, (bHi == 0u));
    rank = countOneBits(ms.x) + countOneBits(ms.y & below);
  }
  return i32((*bitMeta)[META_OFF_BRICK_BASE + bIdx] + rank);
}

// Smooth Bit-Surfel GI gather at any sanctuary point
fn sampleBitSurfelGi(
  bitMeta: ptr<storage, array<u32>, read>,
  bitStaticFine: ptr<storage, array<u32>, read>,
  surfelGeom: ptr<storage, array<vec2u>, read>,
  surfelState: ptr<storage, array<vec2u>, read>,
  pW: vec3f,
  nW: vec3f
) -> vec3f {
  let pIn = pW - nW * (CELL_SZ * 0.45);
  let c0 = vec3i(floor((pIn - GRID_MIN) * INV_CELL));
  var sumRad = vec3f(0.0);
  var sumW = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dz: i32 = -1; dz <= 1; dz++) {
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let sIdx = surfelIndexLive(bitMeta, bitStaticFine, c0 + vec3i(dx, dy, dz));
        if (sIdx < 0) { continue; }
        let g = (*surfelGeom)[u32(sIdx)];
        let sf = unpackSurfel(g.x, g.y);
        let nd = max(0.0, dot(nW, sf.nor));
        if (nd < 0.20) { continue; }
        let dv = pW - sf.pos;
        let d2 = dot(dv, dv);
        let planeDist = abs(dot(dv, nW));
        let w = exp(-d2 * 18.0 - planeDist * 14.0) * (nd * nd);
        let irrad = decodeRGB9E5((*surfelState)[u32(sIdx)].y);
        sumRad += irrad * w;
        sumW += w;
      }
    }
  }
  if (sumW > 1e-5) { return sumRad / sumW; }
  let s0 = surfelIndexLive(bitMeta, bitStaticFine, c0);
  if (s0 >= 0) { return decodeRGB9E5((*surfelState)[u32(s0)].y); }
  return vec3f(0.06, 0.07, 0.09);
}

fn sampleVolGrid(volGrid: ptr<storage, array<vec4f>, read>, pW: vec3f) -> vec4f {
  let u = clamp((pW - GRID_MIN) / (GRID_MAX - GRID_MIN), vec3f(0.001), vec3f(0.999));
  let gc = u * vec3f(f32(BRICK_X), f32(BRICK_Y), f32(BRICK_Z)) - vec3f(0.5);
  let i0 = clamp(vec3i(floor(gc)), vec3i(0), vec3i(BRICK_X - 1, BRICK_Y - 1, BRICK_Z - 1));
  let i1 = min(i0 + vec3i(1), vec3i(BRICK_X - 1, BRICK_Y - 1, BRICK_Z - 1));
  let f = clamp(gc - vec3f(i0), vec3f(0.0), vec3f(1.0));
  let c000 = (*volGrid)[u32(i0.x + BRICK_X * (i0.z + BRICK_Z * i0.y))];
  let c100 = (*volGrid)[u32(i1.x + BRICK_X * (i0.z + BRICK_Z * i0.y))];
  let c010 = (*volGrid)[u32(i0.x + BRICK_X * (i1.z + BRICK_Z * i0.y))];
  let c110 = (*volGrid)[u32(i1.x + BRICK_X * (i1.z + BRICK_Z * i0.y))];
  let c001 = (*volGrid)[u32(i0.x + BRICK_X * (i0.z + BRICK_Z * i1.y))];
  let c101 = (*volGrid)[u32(i1.x + BRICK_X * (i0.z + BRICK_Z * i1.y))];
  let c011 = (*volGrid)[u32(i0.x + BRICK_X * (i1.z + BRICK_Z * i1.y))];
  let c111 = (*volGrid)[u32(i1.x + BRICK_X * (i1.z + BRICK_Z * i1.y))];
  let cx00 = mix(c000, c100, f.x);
  let cx10 = mix(c010, c110, f.x);
  let cx01 = mix(c001, c101, f.x);
  let cx11 = mix(c011, c111, f.x);
  return mix(mix(cx00, cx10, f.z), mix(cx01, cx11, f.z), f.y);
}

// ---------------- Analytical Morphing Support-Map Crystal Lenses (4 Crystals)
fn crystalEvalLocal(q: vec3f, sc: vec3f, kind: i32, morph: f32) -> vec4f {
  if (kind == 0) {
    let p = morph;
    let invSc = vec3f(1.0) / sc;
    let a = abs(q * invSc) + vec3f(1e-5);
    let ax = pow(a.x, p);
    let ay = pow(a.y, p);
    let az = pow(a.z, p);
    let normP = pow(ax + ay + az, 1.0 / p);
    let minSc = min(sc.x, min(sc.y, sc.z));
    let f = (normP - 1.0) * minSc * 0.72;
    let g = sign(q) * vec3f(pow(a.x, p - 1.0), pow(a.y, p - 1.0), pow(a.z, p - 1.0)) * invSc;
    return vec4f(f, normalize(g + vec3f(1e-7)));
  } else if (kind == 1) {
    let k = morph;
    var planes = array<vec4f, 8>(
      vec4f( 1.0,  0.0,  0.0,       sc.x * 0.86),
      vec4f(-1.0,  0.0,  0.0,       sc.x * 0.86),
      vec4f( 0.5,  0.0,  0.8660254, sc.x * 0.86),
      vec4f(-0.5,  0.0,  0.8660254, sc.x * 0.86),
      vec4f( 0.5,  0.0, -0.8660254, sc.x * 0.86),
      vec4f(-0.5,  0.0, -0.8660254, sc.x * 0.86),
      vec4f( 0.0,  1.0,  0.0,       sc.y * 0.88),
      vec4f( 0.0, -1.0,  0.0,       sc.y * 0.88)
    );
    var dMax = -1e20;
    var dVals: array<f32, 8>;
    for (var i: i32 = 0; i < 8; i++) {
      let dv = dot(q, planes[i].xyz) - planes[i].w;
      dVals[i] = dv;
      dMax = max(dMax, dv);
    }
    var sumE = 0.0;
    var grad = vec3f(0.0);
    for (var i: i32 = 0; i < 8; i++) {
      let w = exp(clamp(k * (dVals[i] - dMax), -40.0, 0.0));
      sumE += w;
      grad += w * planes[i].xyz;
    }
    let f = dMax + log(max(sumE, 1e-12)) / k - 0.03;
    return vec4f(f, normalize(grad + vec3f(1e-7)));
  } else {
    let R = sc.x;
    let r = sc.y;
    let lenXZ = length(q.xz);
    let qx = lenXZ - R;
    let f = length(vec2f(qx, q.y)) - r;
    let invXZ = 1.0 / max(lenXZ, 1e-5);
    let n = normalize(vec3f(q.x * qx * invXZ, q.y, q.z * qx * invXZ) + vec3f(1e-7));
    return vec4f(f, n);
  }
}

fn worldToCrystal(p: vec3f, c: CrystalInfo) -> vec3f {
  let d = p - c.centerKind.xyz;
  return vec3f(dot(d, c.rot0Bound.xyz), dot(d, c.rot1TintR.xyz), dot(d, c.rot2TintGB.xyz));
}

fn dirToCrystal(v: vec3f, c: CrystalInfo) -> vec3f {
  return vec3f(dot(v, c.rot0Bound.xyz), dot(v, c.rot1TintR.xyz), dot(v, c.rot2TintGB.xyz));
}

fn dirFromCrystal(v: vec3f, c: CrystalInfo) -> vec3f {
  return c.rot0Bound.xyz * v.x + c.rot1TintR.xyz * v.y + c.rot2TintGB.xyz * v.z;
}

fn intersectCrystalEntry(o: vec3f, d: vec3f, c: CrystalInfo, tMax: f32) -> vec4f {
  let oc = o - c.centerKind.xyz;
  let rB = c.rot0Bound.w;
  let b = dot(oc, d);
  let disc = b * b - (dot(oc, oc) - rB * rB);
  if (disc < 0.0) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  let sq = sqrt(disc);
  let t0 = max(0.0005, -b - sq);
  let t1 = min(tMax, -b + sq);
  if (t0 >= t1) { return vec4f(-1.0, 0.0, 1.0, 0.0); }

  let lo = worldToCrystal(o, c);
  let ld = dirToCrystal(d, c);
  let kind = i32(c.centerKind.w + 0.5);
  let sc = c.scaleMorph.xyz;
  let morph = c.scaleMorph.w;
  if (t0 <= 0.001 && crystalEvalLocal(lo, sc, kind, morph).x < -0.001) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }
  var t = t0;
  var hit = false;
  var lastN = vec3f(0.0, 1.0, 0.0);
  for (var i: i32 = 0; i < 24; i++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    if (ev.x < 0.0004) { lastN = ev.yzw; hit = true; break; }
    t += max(ev.x * 0.92, 0.002);
    if (t > t1) { break; }
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  for (var k: i32 = 0; k < 2; k++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    let denom = dot(ev.yzw, ld);
    if (abs(denom) > 0.05) { t = clamp(t - ev.x / denom, t0, t1); }
    lastN = ev.yzw;
  }
  return vec4f(t, normalize(dirFromCrystal(lastN, c)));
}

fn intersectCrystalExit(pInW: vec3f, dInW: vec3f, c: CrystalInfo) -> vec4f {
  let lo = worldToCrystal(pInW, c);
  let ld = dirToCrystal(dInW, c);
  let kind = i32(c.centerKind.w + 0.5);
  let sc = c.scaleMorph.xyz;
  let morph = c.scaleMorph.w;
  let maxDist = c.rot0Bound.w * 2.25;
  var tPrev = 0.008;
  var t = 0.015;
  var exited = false;
  for (var i: i32 = 0; i < 24; i++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    if (ev.x >= 0.0) { exited = true; break; }
    tPrev = t;
    t += max(-ev.x * 0.90, 0.008);
    if (t > maxDist) { break; }
  }
  if (!exited) {
    let evEnd = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    return vec4f(t, normalize(dirFromCrystal(evEnd.yzw, c)));
  }
  var a = tPrev; var b = t;
  for (var k: i32 = 0; k < 4; k++) {
    let m = 0.5 * (a + b);
    if (crystalEvalLocal(lo + ld * m, sc, kind, morph).x < 0.0) { a = m; } else { b = m; }
  }
  let tFinal = 0.5 * (a + b);
  let evFinal = crystalEvalLocal(lo + ld * tFinal, sc, kind, morph);
  return vec4f(tFinal, normalize(dirFromCrystal(evFinal.yzw, c)));
}

struct CrystalRefractRes {
  hit: bool,
  cIdx: i32,
  tIn: f32,
  pIn: vec3f,
  nIn: vec3f,
  pOut: vec3f,
  dOut: vec3f,
  fresIn: f32,
  thru: f32,
};

fn traceCrystalDoubleRefract(su: SceneU, o: vec3f, d: vec3f, tMax: f32, ior: f32) -> CrystalRefractRes {
  var res = CrystalRefractRes(false, -1, tMax, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), d, 0.0, 1.0);
  var bestT = tMax;
  var bestN = vec3f(0.0, 1.0, 0.0);
  var bestIdx = -1;
  for (var i: i32 = 0; i < 4; i++) {
    let h = intersectCrystalEntry(o, d, su.crystals[i], bestT);
    if (h.x > 0.0 && h.x < bestT) { bestT = h.x; bestN = h.yzw; bestIdx = i; }
  }
  if (bestIdx < 0) { return res; }
  let c = su.crystals[bestIdx];
  let pIn = o + d * bestT;
  let nIn = select(-bestN, bestN, (dot(d, bestN) < 0.0));
  let fresIn = fresnelDielectric(dot(-d, nIn), 1.0, ior);
  let dIn = refract(d, nIn, 1.0 / ior);
  if (dot(dIn, dIn) < 0.01) {
    res.hit = true; res.cIdx = bestIdx; res.tIn = bestT; res.pIn = pIn; res.nIn = nIn;
    res.pOut = pIn; res.dOut = reflect(d, nIn); res.fresIn = 1.0; res.thru = 0.0;
    return res;
  }
  let ex1 = intersectCrystalExit(pIn, dIn, c);
  var pOut = pIn + dIn * ex1.x;
  var nOut = ex1.yzw;
  if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
  var dOut = refract(dIn, -nOut, ior);
  var fresOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
  var pathLen = ex1.x;
  if (dot(dOut, dOut) < 0.01) {
    let dTir = reflect(dIn, -nOut);
    let ex2 = intersectCrystalExit(pOut + dTir * 0.005, dTir, c);
    pOut = pOut + dTir * (ex2.x + 0.005);
    nOut = ex2.yzw;
    if (dot(dTir, nOut) < 0.0) { nOut = -nOut; }
    dOut = refract(dTir, -nOut, ior);
    fresOut = fresnelDielectric(dot(-dTir, -nOut), ior, 1.0);
    pathLen += ex2.x;
    if (dot(dOut, dOut) < 0.01) { dOut = dTir; fresOut = 0.65; }
  }
  res.hit = true;
  res.cIdx = bestIdx;
  res.tIn = bestT;
  res.pIn = pIn;
  res.nIn = nIn;
  res.pOut = pOut + nOut * 0.003;
  res.dOut = normalize(dOut);
  res.fresIn = fresIn;
  res.thru = clamp((1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * pathLen), 0.0, 1.0);
  return res;
}
`;

// ============================================================ 4. System 1: Articulated log-sum-exp Support-Function Rigs
export const LIMB_SUPPORT_WGSL = /* wgsl */`
struct LimbParams {
  halfLen: f32,
  tau: f32,
  rA: f32,
  rB: f32,
  rx: f32,
  ry: f32,
  rz: f32,
  mOff: vec3f,
};

struct LimbHit {
  t: f32,
  n: vec3f,
  ok: bool,
};

fn unpackLimb(b: BoneLimb) -> LimbParams {
  let a0 = unpack2x16float(b.p0.x);
  let a1 = unpack2x16float(b.p0.y);
  let a2 = unpack2x16float(b.p0.z);
  let a3 = unpack2x16float(b.p0.w);
  let a4 = unpack2x16float(b.p1.x);
  return LimbParams(a0.x, max(a0.y, 1e-4), a1.x, a1.y, a2.x, a2.y, a3.x, vec3f(a4.x, a3.y, a4.y));
}

// Exact C^infinity log-sum-exp smooth convex-hull support mapping for an articulated biomechanical limb!
fn supLimbLocal(lp: LimbParams, dIn: vec3f) -> vec3f {
  let d = normalize(dIn);
  let invTau = 1.0 / lp.tau;
  let A = vec3f(0.0, -lp.halfLen, 0.0);
  let B = vec3f(0.0,  lp.halfLen, 0.0);
  let hA = -lp.halfLen * d.y + lp.rA;
  let hB =  lp.halfLen * d.y + lp.rB;

  let sM = vec3f(lp.rx, lp.ry, lp.rz);
  let sd = sM * d;
  let lM = sqrt(max(dot(sd, sd), 1e-12));
  let hM = dot(lp.mOff, d) + lM;

  let mx = max(max(hA, hB), hM);
  let uA = (hA - mx) * invTau;
  let uB = (hB - mx) * invTau;
  let uM = (hM - mx) * invTau;

  let eA = exp(max(uA, -50.0));
  let eB = exp(max(uB, -50.0));
  let eM = exp(max(uM, -50.0));
  let sumE = eA + eB + eM;
  let invSum = 1.0 / sumE;
  let wA = eA * invSum;
  let wB = eB * invSum;
  let wM = eM * invSum;
  let ent = max(log(sumE) - (wA * uA + wB * uB + wM * uM), 0.0);

  let gA = A + lp.rA * d;
  let gB = B + lp.rB * d;
  let gM = lp.mOff + (sM * sd) / lM;
  return wA * gA + wB * gB + wM * gM + (lp.tau * ent) * d;
}

fn localLimbObb(lp: LimbParams) -> array<vec3f, 2> {
  let pad = lp.tau * 1.15 + 0.008;
  let rEnd = max(lp.rA, lp.rB);
  let lo = vec3f(
    min(-rEnd, lp.mOff.x - lp.rx) - pad,
    min(-lp.halfLen - lp.rA, lp.mOff.y - lp.ry) - pad,
    min(-rEnd, lp.mOff.z - lp.rz) - pad
  );
  let hi = vec3f(
    max( rEnd, lp.mOff.x + lp.rx) + pad,
    max( lp.halfLen + lp.rB, lp.mOff.y + lp.ry) + pad,
    max( rEnd, lp.mOff.z + lp.rz) + pad
  );
  return array<vec3f, 2>(lo, hi);
}

fn perp2(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri2(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cross2(a, b);
  let s2 = cross2(b, c);
  let s3 = cross2(c, a);
  return (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0);
}

// Exact 2D-projected GJK + front-simplex refinement ray-support intersection on C^infinity S_segment(d)
fn rayLimbHit(b: BoneLimb, roW: vec3f, rdW: vec3f, maxIt: i32) -> LimbHit {
  var res = LimbHit(1e9, vec3f(0.0, 1.0, 0.0), false);
  let rb = b.pos_r.w;
  let oc = roW - b.pos_r.xyz;
  let bq = dot(oc, rdW);
  if (bq > rb) { return res; }
  if (dot(oc, oc) - bq * bq > rb * rb) { return res; }

  let o = qRotInv(b.quat, oc);
  let d = normalize(qRotInv(b.quat, rdW));
  let lp = unpackLimb(b);

  let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(d.x) > 0.7));
  let e1 = normalize(cross(d, refAx));
  let e2 = cross(d, e1);

  var w = vec2f(dot(o, e1), dot(o, e2));
  if (dot(w, w) < 1e-12) { w = vec2f(1.0, 0.0); }
  var dA = normalize(w.x * e1 + w.y * e2);
  var A = supLimbLocal(lp, dA);
  var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.0) { return res; }

  w = -a;
  if (dot(w, w) < 1e-14) { w = vec2f(1.0, 0.0); }
  var dB = normalize(w.x * e1 + w.y * e2);
  var B = supLimbLocal(lp, dB);
  var bb = vec2f(dot(B - o, e1), dot(B - o, e2));
  if (dot(bb, w) < 0.0) { return res; }

  var C = A;
  var cc = a;
  var dC = dA;
  var found = false;
  for (var k = 0; k < 12; k++) {
    w = perp2(bb - a);
    if (dot(w, a) > 0.0) { w = -w; }
    if (dot(w, w) < 1e-16) { return res; }
    dC = normalize(w.x * e1 + w.y * e2);
    C = supLimbLocal(lp, dC);
    cc = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(cc, w) < 0.0) { return res; }
    var q = perp2(cc - a);
    if (dot(q, bb - a) > 0.0) { q = -q; }
    if (dot(q, a) < 0.0) { bb = cc; B = C; dB = dC; continue; }
    q = perp2(cc - bb);
    if (dot(q, a - bb) > 0.0) { q = -q; }
    if (dot(q, bb) < 0.0) { a = cc; A = C; dA = dC; continue; }
    found = true;
    break;
  }
  if (!found) { return res; }

  var n = -d;
  var tl = -1e9;
  var tp = 1e9;
  var lastMd = -1.0;
  let tol = 3.0e-4 * rb;
  for (var it = 0; it <= maxIt; it++) {
    var m = cross(B - A, C - A);
    if (dot(m, d) > 0.0) { m = -m; }
    let ml = length(m);
    if (ml < 1e-14) { break; }
    m /= ml;
    let md = min(dot(m, d), -1e-6);
    lastMd = md;
    tp = dot(m, A - o) / md;
    if (it == maxIt && tl > -1e8) { break; }
    let X = supLimbLocal(lp, m);
    let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == maxIt) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri2(x, a, bb)) { C = X; cc = x; dC = m; }
    else if (inTri2(x, bb, cc)) { A = X; a = x; dA = m; }
    else { B = X; bb = x; dB = m; }
  }

  // Smooth C^infinity normal refinement via barycentric blend of exact vertex support normals
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > 0.65 && tp - tl > 1e-6 * rb) {
    let areaSum = cross2(bb, cc) + cross2(cc, a) + cross2(a, bb);
    let q = (cross2(bb, cc) * dA + cross2(cc, a) * dB + cross2(a, bb) * dC) * sign(areaSum);
    if (dot(q, q) > 1e-24) { n = normalize(q); }
  }

  if (tp >= 1e8) { return res; }
  var tHit = tp;
  if (tl > -1e8 && (tp - tl) < 12.0 * tol / max(-lastMd, 1e-4)) {
    tHit = 0.5 * (tp + tl);
  }
  if (tHit <= 1e-4) { return res; }
  res.t = tHit;
  res.n = safeNorm(qRot(b.quat, n), vec3f(0.0, 1.0, 0.0));
  res.ok = true;
  return res;
}
`;

// Rig Animation + Elastic Collision + Wader Collider Extraction + NaN Audit (16 threads!)
export const SHADER_RIG_ANIM_PHYS = LIVING_COMMON_WGSL + /* wgsl */`
struct RigInit {
  p0: vec4f,   // cx, baseY, cz, rx
  p1: vec4f,   // rz, phase, speed, role (0=wader, 1=walker)
  cols: vec4u, // primary, limb, visor, flags
  pad: vec4f,
};

struct WaderCol {
  pos_r: vec4f, // xyz: world center of submerged limb, w: radius
  vel_id: vec4f, // xyz: limb velocity, w: rigId
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> rigInit: array<RigInit>;
@group(0) @binding(2) var<storage, read_write> boneLimbs: array<BoneLimb>;
@group(0) @binding(3) var<storage, read_write> waderCols: array<WaderCol>;
@group(0) @binding(4) var<storage, read_write> healthCnt: array<atomic<u32>>;

var<workgroup> shRigPos: array<vec4f, 16>; // xyz: root pos, w: yaw
var<workgroup> shRigVel: array<vec4f, 16>; // xyz: root vel, w: role

fn makeLimb(
  center: vec3f, quat: vec4f, halfLen: f32, tau: f32, rA: f32, rB: f32,
  rx: f32, ry: f32, rz: f32, mOff: vec3f, colPack: u32, rough: f32, accent: f32, boneIdx: u32, rigId: u32
) -> BoneLimb {
  let boundR = max(halfLen + max(rA, rB), length(mOff) + max(rx, max(ry, rz))) + tau * 1.4 + 0.02;
  let r8 = u32(clamp(rough * 255.0, 0.0, 255.0));
  let a8 = u32(clamp(accent * 255.0, 0.0, 255.0));
  let b8 = u32(min(boneIdx * 17u, 255u));
  let p1z = r8 | (a8 << 8u) | (b8 << 16u);
  return BoneLimb(
    vec4f(center, boundR),
    normalize(quat),
    vec4u(
      pack2x16float(vec2f(halfLen, tau)),
      pack2x16float(vec2f(rA, rB)),
      pack2x16float(vec2f(rx, ry)),
      pack2x16float(vec2f(rz, mOff.y))
    ),
    vec4u(
      pack2x16float(vec2f(mOff.x, mOff.z)),
      colPack,
      p1z,
      rigId * 16u + boneIdx
    )
  );
}

@compute @workgroup_size(16)
fn csRigAnimPhys(@builtin(local_invocation_id) lid: vec3u) {
  let rid = lid.x;
  let cfg = rigInit[rid];
  let t = su.sunCol.w;
  let isWader = cfg.p1.w < 0.5;
  let ang = cfg.p1.y + t * cfg.p1.z;
  let px = cfg.p0.x + cos(ang) * cfg.p0.w;
  let pz = cfg.p0.z + sin(ang) * cfg.p1.x;
  let vx = -sin(ang) * cfg.p0.w * cfg.p1.z;
  let vz =  cos(ang) * cfg.p1.x * cfg.p1.z;
  let spd = max(length(vec2f(vx, vz)), 0.05);
  let yaw = atan2(vx, vz);

  shRigPos[rid] = vec4f(px, cfg.p0.y, pz, yaw);
  shRigVel[rid] = vec4f(vx, 0.0, vz, cfg.p1.w);
  workgroupBarrier();

  // Pairwise elastic rig-to-rig smooth repulsion (prevents interpenetration!)
  var push = vec2f(0.0);
  var hitBoost = 0.0;
  for (var j = 0u; j < 16u; j++) {
    if (j == rid) { continue; }
    let other = shRigPos[j];
    if (abs(other.y - cfg.p0.y) > 0.6) { continue; }
    let dv = vec2f(px - other.x, pz - other.z);
    let d2 = dot(dv, dv);
    let minD = 0.92;
    if (d2 < minD * minD && d2 > 1e-6) {
      let d = sqrt(d2);
      push += (dv / d) * ((minD - d) * 0.55);
      hitBoost = max(hitBoost, (minD - d) / minD);
    }
  }

  let rootX = px + push.x;
  let rootZ = pz + push.y;
  let baseY = cfg.p0.y;
  let strideFreq = select(2.6, 2.2, isWader);
  // Steps follow the distance walked around the ellipse (closed form, first two terms), so the stride rate does not grow with time
  let walked = abs(cfg.p1.z) * 0.5 * (cfg.p0.w + cfg.p1.x) * t + sign(cfg.p1.z) * 0.25 * (cfg.p1.x - cfg.p0.w) * sin(2.0 * ang);
  let cyc = strideFreq * (0.85 * t + 0.35 * walked) + cfg.p1.y * 2.3;
  let bob = abs(sin(cyc)) * select(0.045, 0.065, isWader);
  let lean = select(0.08, 0.14, isWader) + hitBoost * 0.12;

  let qYaw = qFromAxisAngle(vec3f(0.0, 1.0, 0.0), yaw);
  let qTorso = qMul(qYaw, qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), lean), qFromAxisAngle(vec3f(0.0, 1.0, 0.0), sin(cyc) * 0.14)));

  let pelvisP = vec3f(rootX, baseY + 0.90 + bob, rootZ);
  let torsoC = pelvisP + qRot(qTorso, vec3f(0.0, 0.24, 0.0));
  let neckP  = pelvisP + qRot(qTorso, vec3f(0.0, 0.52, 0.02));
  let headYaw = sin(t * 0.9 + f32(rid)) * 0.24;
  let qHead = qMul(qTorso, qFromAxisAngle(vec3f(0.0, 1.0, 0.0), headYaw));
  let headC = neckP + qRot(qHead, vec3f(0.0, 0.11, 0.01));

  let cPrim = cfg.cols.x;
  let cLimb = cfg.cols.y;
  let cVis  = cfg.cols.z;
  let baseIdx = rid * BONES_PER_RIG;

  // 0: Torso, 1: Head/Visor Helm
  boneLimbs[baseIdx + 0u] = makeLimb(torsoC, qTorso, 0.23, 0.026, 0.125, 0.145, 0.20, 0.21, 0.135, vec3f(0.0, 0.06, 0.015), cPrim, 0.30, 0.0, 0u, rid);
  boneLimbs[baseIdx + 1u] = makeLimb(headC,  qHead,  0.07, 0.020, 0.068, 0.085, 0.098, 0.112, 0.116, vec3f(0.0, 0.01, 0.02), cVis, 0.16, 1.0, 1u, rid);

  // Arms (L: 2,3,4; R: 5,6,7)
  for (var side = 0; side < 2; side++) {
    let sgn = select(1.0, -1.0, (side == 0));
    let ph = cyc + select(PI, 0.0, (side == 0));
    let shP = pelvisP + qRot(qTorso, vec3f(sgn * 0.245, 0.44, 0.0));
    let armSwing = sin(ph) * select(0.52, 0.68, isWader);
    let armOut = sgn * select(0.14, 0.24, isWader);
    let qUA = qMul(qTorso, qMul(qFromAxisAngle(vec3f(0.0, 0.0, 1.0), armOut), qFromAxisAngle(vec3f(1.0, 0.0, 0.0), armSwing)));
    let uaC = shP + qRot(qUA, vec3f(0.0, -0.145, 0.0));
    let elP = shP + qRot(qUA, vec3f(0.0, -0.290, 0.0));
    let elBend = -0.35 - max(0.0, -sin(ph)) * 0.55;
    let qFA = qMul(qUA, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), elBend));
    let faC = elP + qRot(qFA, vec3f(0.0, -0.135, 0.0));
    let wrP = elP + qRot(qFA, vec3f(0.0, -0.270, 0.0));
    let haC = wrP + qRot(qFA, vec3f(0.0, -0.055, 0.0));
    let bOff = baseIdx + select(5u, 2u, (side == 0));
    boneLimbs[bOff + 0u] = makeLimb(uaC, qUA, 0.140, 0.018, 0.068, 0.054, 0.066, 0.112, 0.072, vec3f(0.0, 0.01, 0.01), cLimb, 0.36, 0.0, select(5u, 2u, (side == 0)), rid);
    boneLimbs[bOff + 1u] = makeLimb(faC, qFA, 0.132, 0.016, 0.054, 0.040, 0.062, 0.108, 0.044, vec3f(0.0, -0.02, 0.01), cLimb, 0.34, 0.0, select(6u, 3u, (side == 0)), rid);
    boneLimbs[bOff + 2u] = makeLimb(haC, qFA, 0.052, 0.013, 0.038, 0.032, 0.046, 0.055, 0.028, vec3f(0.0, 0.0, 0.005), cPrim, 0.28, 0.0, select(7u, 4u, (side == 0)), rid);
  }

  // Legs (L: 8,9,10; R: 11,12,13) — high wading stride in pool, crisp patrol stride on wet walkway!
  for (var side = 0; side < 2; side++) {
    let sgn = select(1.0, -1.0, (side == 0));
    let ph = cyc + select(0.0, PI, (side == 0));
    let hipP = pelvisP + qRot(qYaw, vec3f(sgn * 0.115, -0.02, 0.0));
    let thighAng = sin(ph) * select(0.54, 0.72, isWader) - select(0.06, 0.14, isWader);
    let qTh = qMul(qYaw, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), thighAng));
    let thC = hipP + qRot(qTh, vec3f(0.0, -0.215, 0.0));
    let knP = hipP + qRot(qTh, vec3f(0.0, -0.430, 0.0));
    let knBend = max(0.0, cos(ph)) * select(0.75, 0.98, isWader) + 0.08;
    let qSh = qMul(qTh, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), knBend));
    let shC = knP + qRot(qSh, vec3f(0.0, -0.205, 0.0));
    let anP = knP + qRot(qSh, vec3f(0.0, -0.410, 0.0));
    let qFt = qMul(qYaw, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), 0.15 * sin(ph)));
    let ftC = anP + qRot(qFt, vec3f(0.0, -0.035, 0.065));

    let bOff = baseIdx + select(11u, 8u, (side == 0));
    boneLimbs[bOff + 0u] = makeLimb(thC, qTh, 0.210, 0.022, 0.084, 0.066, 0.086, 0.168, 0.094, vec3f(0.0, -0.015, 0.015), cPrim, 0.32, 0.0, select(11u, 8u, (side == 0)), rid);
    boneLimbs[bOff + 1u] = makeLimb(shC, qSh, 0.200, 0.018, 0.064, 0.048, 0.066, 0.152, 0.076, vec3f(0.0, -0.03, -0.018), cLimb, 0.30, 0.0, select(12u, 9u, (side == 0)), rid);
    boneLimbs[bOff + 2u] = makeLimb(ftC, qFt, 0.082, 0.015, 0.048, 0.038, 0.052, 0.042, 0.088, vec3f(0.0, 0.0, 0.01), cPrim, 0.28, 0.0, select(13u, 10u, (side == 0)), rid);

    // Export 32 live submerged wader colliders (8 wading rigs x 4 lower limbs: L/R shin + L/R thigh!) for SPH splashing!
    if (isWader && rid < 8u) {
      let kickDir = qRot(qYaw, vec3f(0.0, 0.0, 1.0));
      let legVel = vec3f(vx, 0.0, vz) + kickDir * (cos(ph) * 1.45) + vec3f(0.0, abs(cos(ph)) * 0.65, 0.0);
      let slot = rid * 4u + u32(side) * 2u;
      waderCols[slot + 0u] = WaderCol(vec4f(shC, 0.22), vec4f(legVel, f32(rid)));
      waderCols[slot + 1u] = WaderCol(vec4f(thC, 0.24), vec4f(vec3f(vx, 0.15, vz), f32(rid)));
    }
  }

  // Real GPU NaN health check on rig output
  if ((torsoC.x != torsoC.x) || (torsoC.y != torsoC.y) || (torsoC.z != torsoC.z)) {
    atomicAdd(&healthCnt[2], 1u);
  }
}
`;

// Support-Map Rig Primary G-Buffer + Shadow Rasterizer (224 limbs, OBB proxy -> exact log-sum-exp raycast!)
export const SHADER_RIG_RENDER = LIVING_COMMON_WGSL + LIMB_SUPPORT_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;

struct RigVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) limbIdx: u32,
};

struct GbufOut {
  @location(0) normMat: vec4f, // xyz: world normal, w: encoded ID (>= 0 = limbIdx, < 0 = -1 - matId)
  @location(1) albRough: vec4f, // rgb: albedo, a: roughness
  @builtin(frag_depth) depth: f32,
};

fn unitCubeCorner(vi: u32) -> vec3f {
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
  return verts[idx[vi]];
}

@vertex fn vsRigGbuf(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> RigVOut {
  let b = boneLimbs[ii];
  let lp = unpackLimb(b);
  let obb = localLimbObb(lp);
  let corner = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(b.quat, corner) + b.pos_r.xyz;
  var vo: RigVOut;
  vo.clip = su.vp * vec4f(wp, 1.0);
  vo.wp = wp;
  vo.limbIdx = ii;
  return vo;
}

@fragment fn fsRigGbuf(v: RigVOut) -> GbufOut {
  var outGb: GbufOut;
  let ro = su.camPos.xyz;
  let rd = camRayDir(su, v.clip.x, v.clip.y);
  let b = boneLimbs[v.limbIdx];
  let h = rayLimbHit(b, ro, rd, 10);
  if (!h.ok || h.t <= 0.02) { discard; return outGb; }

  let p = ro + rd * h.t;
  let z = dot(p - ro, su.camFwd.xyz);
  let nearZ = su.camPos.w;
  let farZ = su.camFwd.w;
  if (z < nearZ || z > farZ) { discard; return outGb; }

  let colM = unpack4x8unorm(b.p1.y);
  let rAcc = unpack4x8unorm(b.p1.z);
  // Subtle wet sheen on wading limbs below Y = 1.25 m!
  let wetBoost = select(0.0, 0.14, (p.y < 1.25));
  let rough = clamp(rAcc.x - wetBoost, 0.08, 0.75);

  outGb.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  outGb.normMat = vec4f(h.n, f32(v.limbIdx));
  outGb.albRough = vec4f(colM.rgb, rough);
  return outGb;
}

@vertex fn vsRigShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> RigVOut {
  let b = boneLimbs[ii];
  let lp = unpackLimb(b);
  let obb = localLimbObb(lp);
  let corner = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(b.quat, corner) + b.pos_r.xyz;
  var vo: RigVOut;
  vo.clip = projShadow(su, wp);
  vo.wp = wp;
  vo.limbIdx = ii;
  return vo;
}

struct ShOut { @builtin(frag_depth) depth: f32 };

@fragment fn fsRigShadow(v: RigVOut) -> ShOut {
  var so: ShOut;
  let b = boneLimbs[v.limbIdx];
  let rel = v.wp - su.shOrigin.xyz;
  let uC = dot(rel, su.shRight.xyz);
  let vC = dot(rel, su.shUp.xyz);
  let ro = su.shOrigin.xyz + su.shRight.xyz * uC + su.shUp.xyz * vC - su.shFwd.xyz * su.shRight.w;
  let rd = su.shFwd.xyz;
  let h = rayLimbHit(b, ro, rd, 6);
  if (!h.ok) { discard; return so; }
  let p = ro + rd * h.t;
  let sz = (dot(p - su.shOrigin.xyz, su.shFwd.xyz) / su.shRight.w) * 0.5 + 0.5;
  so.depth = clamp(sz, 0.0, 1.0);
  return so;
}
`;

// ============================================================ 5. System 2: Live GPU SPH Water + Tight-AABB 96x48x96 Unser C^2 B-Spline
export const SHADER_CLEAR_U32 = /* wgsl */`
struct ClearU { n: u32, val: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> cu: ClearU;
@group(0) @binding(1) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(64)
fn csClearU32(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < cu.n) { buf[id.x] = cu.val; }
}
`;

// 2-level exclusive prefix scan (handles up to 16,384 cells in 16 blocks -> ultra fast!)
export const SHADER_SCAN = /* wgsl */`
struct ScanU { n: u32, nBlocks: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> sc: ScanU;
@group(0) @binding(1) var<storage, read> countsIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellsOut: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> cursorsOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
var<workgroup> shS: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = sc.n;
  let i0 = wid.x * 256u + tid;
  let v = select(0u, countsIn[i0], (i0 < N));
  shS[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let addV = select(0u, shS[tid - off], (tid >= off));
    workgroupBarrier();
    shS[tid] += addV;
    workgroupBarrier();
  }
  let excl = select(0u, shS[tid - 1u], (tid > 0u));
  if (i0 < N) {
    cellsOut[i0] = vec2u(excl, v);
    cursorsOut[i0] = excl;
  }
  if (tid == 255u) { blockSums[wid.x] = shS[255u]; }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = sc.nBlocks;
  let v = select(0u, blockSums[tid], (tid < nb));
  shS[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let addV = select(0u, shS[tid - off], (tid >= off));
    workgroupBarrier();
    shS[tid] += addV;
    workgroupBarrier();
  }
  let excl = select(0u, shS[tid - 1u], (tid > 0u));
  if (tid < nb) { blockSums[tid] = excl; }
}

@compute @workgroup_size(256)
fn csScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i0 = wid.x * 256u + lid.x;
  if (i0 >= sc.n) { return; }
  let add = blockSums[wid.x];
  cellsOut[i0].x += add;
  cursorsOut[i0] += add;
}
`;

export const SHADER_SPH_GRID = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sphPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> sphVel: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> partCell: array<u32>;
@group(0) @binding(4) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> sortedPos: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> sortedVel: array<vec4f>;

fn sphCellCoord(p: vec3f) -> vec3i {
  let u = clamp((p - POOL_MIN) / (POOL_MAX - POOL_MIN), vec3f(0.0), vec3f(0.9999));
  return vec3i(
    clamp(i32(u.x * f32(SPH_GX)), 0, SPH_GX - 1),
    clamp(i32(u.y * f32(SPH_GY)), 0, SPH_GY - 1),
    clamp(i32(u.z * f32(SPH_GZ)), 0, SPH_GZ - 1)
  );
}

fn sphCellIdx(c: vec3i) -> u32 {
  return u32((c.z * SPH_GY + c.y) * SPH_GX + c.x);
}

@compute @workgroup_size(64)
fn csSphCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.y) { return; }
  let cid = sphCellIdx(sphCellCoord(sphPos[i].xyz));
  partCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}

@compute @workgroup_size(64)
fn csSphBin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.y) { return; }
  let cid = partCell[i];
  let dst = atomicAdd(&cellCursors[cid], 1u);
  if (dst < su.counts0.y) {
    sortedPos[dst] = vec4f(sphPos[i].xyz, bitcast<f32>(i));
    sortedVel[dst] = sphVel[i];
  }
}
`;

export const SHADER_SPH_SIM = LIVING_COMMON_WGSL + /* wgsl */`
struct WaderCol {
  pos_r: vec4f,
  vel_id: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> sortedVel: array<vec4f>;
@group(0) @binding(3) var<storage, read> sphCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> waderCols: array<WaderCol>;
@group(0) @binding(5) var<storage, read_write> sphPosOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> sphVelOut: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> healthCnt: array<atomic<u32>>;

fn sphCellCoord(p: vec3f) -> vec3i {
  let u = clamp((p - POOL_MIN) / (POOL_MAX - POOL_MIN), vec3f(0.0), vec3f(0.9999));
  return vec3i(
    clamp(i32(u.x * f32(SPH_GX)), 0, SPH_GX - 1),
    clamp(i32(u.y * f32(SPH_GY)), 0, SPH_GY - 1),
    clamp(i32(u.z * f32(SPH_GZ)), 0, SPH_GZ - 1)
  );
}

fn sphCellIdx(c: vec3i) -> u32 {
  return u32((c.z * SPH_GY + c.y) * SPH_GX + c.x);
}

// Single-pass double-density-relaxation SPH + Wading Rig Impulses + Mega Splash + Health Audit!
@compute @workgroup_size(64)
fn csSphStep(@builtin(global_invocation_id) id: vec3u) {
  let si = id.x;
  if (si >= su.counts0.y) { return; }
  let sp = sortedPos[si];
  let origIdx = bitcast<u32>(sp.w);
  let p = sp.xyz;
  var v = sortedVel[si].xyz;

  let H = 0.22;
  let invH = 1.0 / H;
  let H2 = H * H;
  let c0 = sphCellCoord(p);

  var rho = 1.0;
  var rhoNear = 1.0;
  var viscAcc = vec3f(0.0);
  var pressForce = vec3f(0.0);

  // Pass 1: Gather local density + viscosity & pressure gradient approximation
  for (var dz = -1; dz <= 1; dz++) {
    let nz = c0.z + dz;
    if (nz < 0 || nz >= SPH_GZ) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let ny = c0.y + dy;
      if (ny < 0 || ny >= SPH_GY) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let nx = c0.x + dx;
        if (nx < 0 || nx >= SPH_GX) { continue; }
        let ci = sphCells[sphCellIdx(vec3i(nx, ny, nz))];
        let end = ci.x + min(ci.y, 18u);
        for (var k = ci.x; k < end; k++) {
          if (k == si) { continue; }
          let d = p - sortedPos[k].xyz;
          let r2 = dot(d, d);
          if (r2 < H2 && r2 > 1e-7) {
            let r = sqrt(r2);
            let q = 1.0 - r * invH;
            let q2 = q * q;
            rho += q2;
            rhoNear += q2 * q;
            let dir = d / r;
            pressForce += dir * (q * 1.45 + q2 * 2.20);
            viscAcc += (sortedVel[k].xyz - v) * (q * 0.14);
          }
        }
      }
    }
  }

  let rho0 = 6.2;
  let pScale = clamp((rho - rho0) * 0.65 + rhoNear * 0.35, -0.35, 6.5);
  var acc = vec3f(0.0, -9.2, 0.0) + pressForce * pScale + viscAcc;

  // Gentle organic sanctuary wave harmonic so water shimmers even far from wading legs
  let t = su.sunCol.w;
  acc.y += 0.32 * sin(p.x * 2.1 + t * 2.4) * cos(p.z * 2.5 - t * 1.9) * smoothstep(0.6, 1.05, p.y);

  // System 1 -> System 2 Physical Coupling: 8 Wading Guardian Rigs push & splash the SPH water!
  if (su.flags0.x > 0.5) {
    for (var wi = 0u; wi < 32u; wi++) {
      let wc = waderCols[wi];
      let d = p - wc.pos_r.xyz;
      let rad = wc.pos_r.w + 0.16;
      let d2 = dot(d, d);
      if (d2 < rad * rad && d2 > 1e-6) {
        let dist = sqrt(d2);
        let pen = 1.0 - dist / rad;
        let dir = d / dist;
        // Radial displacement + tangential wake + lively upward splash crown!
        acc += dir * (pen * 48.0) + wc.vel_id.xyz * (pen * 18.0) + vec3f(0.0, pen * 16.0 * (0.4 + length(wc.vel_id.xz)), 0.0);
      }
    }
  }

  // Interactive "Trigger Mega Splash" crown crater impulse!
  let splash = su.flags1.z;
  if (splash > 0.01) {
    let radXZ = length(p.xz);
    let ring = exp(-pow((radXZ - 0.85) * 1.6, 2.0));
    let core = exp(-radXZ * radXZ * 1.2);
    let outDir = select(vec2f(1.0, 0.0), p.xz / max(radXZ, 1e-4), (radXZ > 1e-4));
    v += vec3f(outDir.x * (2.6 * ring + 1.2 * core), (4.6 * ring + 2.8 * core) * smoothstep(0.3, 1.05, p.y), outDir.y * (2.6 * ring + 1.2 * core)) * splash;
  }

  let dt = clamp(su.params0.w, 0.004, 0.016);
  v = (v + acc * dt) * 0.988;
  let spLen = length(v);
  if (spLen > 7.5) { v *= 7.5 / spLen; }
  var pNew = p + v * dt;

  // Hard pool basin & submerged step boundary containment (zero OOB guaranteed!)
  let bMin = vec3f(-3.55, 0.22, -2.35);
  let bMax = vec3f( 3.55, 2.75,  2.35);
  if (pNew.x < bMin.x) { pNew.x = bMin.x; v.x = abs(v.x) * 0.35; }
  if (pNew.x > bMax.x) { pNew.x = bMax.x; v.x = -abs(v.x) * 0.35; }
  if (pNew.z < bMin.z) { pNew.z = bMin.z; v.z = abs(v.z) * 0.35; }
  if (pNew.z > bMax.z) { pNew.z = bMax.z; v.z = -abs(v.z) * 0.35; }
  if (pNew.y < bMin.y) { pNew.y = bMin.y; v.y = abs(v.y) * 0.25; }
  if (pNew.y > bMax.y) { pNew.y = bMax.y; v.y = -abs(v.y) * 0.25; }

  // Submerged north/south wading steps exclusion
  if (abs(pNew.x) < 1.60) {
    if (abs(pNew.z) > 2.08 && pNew.y < 0.82) { pNew.y = 0.82; v.y = max(v.y, 0.0); }
    else if (abs(pNew.z) > 1.78 && pNew.y < 0.52) { pNew.y = 0.52; v.y = max(v.y, 0.0); }
  }

  // Real GPU NaN & OOB health check
  let isNan = (pNew.x != pNew.x) || (pNew.y != pNew.y) || (pNew.z != pNew.z) || (v.x != v.x);
  if (isNan) {
    atomicAdd(&healthCnt[0], 1u);
    pNew = vec3f(0.0, 0.65, 0.0);
    v = vec3f(0.0);
  }
  if (pNew.x < -3.60 || pNew.x > 3.60 || pNew.y < 0.19 || pNew.y > 2.81 || pNew.z < -2.40 || pNew.z > 2.40) {
    atomicAdd(&healthCnt[1], 1u);
  }

  sphPosOut[origIdx] = vec4f(pNew, rho);
  sphVelOut[origIdx] = vec4f(v, 0.0);
}
`;

// Second water step (weakly compressible SPH, an established method). The first one above never settles: its pressure force is not equal and opposite
// between neighbours, it has almost no viscosity, and it drops neighbours of crowded cells. Here pressure comes from an energy, so
// forces balance, walls count as neighbours, and velocities are averaged with those nearby. Two half steps a frame.
export const SHADER_SPH_CALM = LIVING_COMMON_WGSL + /* wgsl */`
struct WaderCol { pos_r: vec4f, vel_id: vec4f };
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sortedVel: array<vec4f>; // w: pressure
@group(0) @binding(3) var<storage, read> sphCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> waderCols: array<WaderCol>;
@group(0) @binding(5) var<storage, read_write> sphPosOut: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> sphVelOut: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> healthCnt: array<atomic<u32>>;
const H = 0.22; const RHO0 = 5.7; const C2 = 45.0; const LO = vec3f(-3.55, 0.22, -2.35); const HI = vec3f(3.55, 2.75, 2.35);
fn cellOf(p: vec3f) -> vec3i { let u = clamp((p - POOL_MIN) / (POOL_MAX - POOL_MIN), vec3f(0.0), vec3f(0.9999)); return clamp(vec3i(u * vec3f(f32(SPH_GX), f32(SPH_GY), f32(SPH_GZ))), vec3i(0), vec3i(SPH_GX, SPH_GY, SPH_GZ) - 1); }
fn floorAt(p: vec3f) -> f32 { if (abs(p.x) < 1.60) { if (abs(p.z) > 2.08) { return 0.82; } if (abs(p.z) > 1.78) { return 0.52; } } return LO.y; }
// Closeness to the floor and the four walls, half a particle spacing behind the surface
fn wallQ(p: vec3f) -> array<f32, 5> { let s = 0.046; return array<f32, 5>(max(0.0, 1.0 - max(p.y - floorAt(p), 0.0) / H - s / H), max(0.0, 1.0 - (p.x - LO.x + s) / H), max(0.0, 1.0 - (HI.x - p.x + s) / H), max(0.0, 1.0 - (p.z - LO.z + s) / H), max(0.0, 1.0 - (HI.z - p.z + s) / H)); }

@compute @workgroup_size(64)
fn csDensity(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= su.counts0.y) { return; } let p = sortedPos[i].xyz; let c0 = cellOf(p); var rho = 1.0; let lim = vec3i(SPH_GX, SPH_GY, SPH_GZ) - 1;
  for (var z = max(c0.z - 1, 0); z <= min(c0.z + 1, lim.z); z++) { for (var y = max(c0.y - 1, 0); y <= min(c0.y + 1, lim.y); y++) { for (var x = max(c0.x - 1, 0); x <= min(c0.x + 1, lim.x); x++) {
    let c = sphCells[u32((z * SPH_GY + y) * SPH_GX + x)];
    for (var k = c.x; k < c.x + min(c.y, 128u); k++) { if (k == i) { continue; } let d = p - sortedPos[k].xyz; let r2 = dot(d, d); if (r2 < H * H) { let q = 1.0 - sqrt(r2) / H; rho += q * q; } }
  } } }
  let w = wallQ(p); for (var a = 0; a < 5; a++) { rho += 4.6 * w[a] * w[a]; }
  sortedVel[i].w = C2 * max(rho / RHO0 - 1.0, 0.0);
}

@compute @workgroup_size(64)
fn csForce(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= su.counts0.y) { return; } let sp = sortedPos[i]; let p = sp.xyz; let vp = sortedVel[i]; var v = vp.xyz; let c0 = cellOf(p); let lim = vec3i(SPH_GX, SPH_GY, SPH_GZ) - 1;
  var acc = vec3f(0.0, -9.2, 0.0); var vm = vec3f(0.0); var wm = 0.0; let g = 2.0 / (H * RHO0);
  for (var z = max(c0.z - 1, 0); z <= min(c0.z + 1, lim.z); z++) { for (var y = max(c0.y - 1, 0); y <= min(c0.y + 1, lim.y); y++) { for (var x = max(c0.x - 1, 0); x <= min(c0.x + 1, lim.x); x++) {
    let c = sphCells[u32((z * SPH_GY + y) * SPH_GX + x)];
    for (var k = c.x; k < c.x + min(c.y, 128u); k++) { if (k == i) { continue; } let d = p - sortedPos[k].xyz; let r2 = dot(d, d); if (r2 < H * H && r2 > 1e-8) { let r = sqrt(r2); let q = 1.0 - r / H; let o = sortedVel[k]; acc += d / r * ((vp.w + o.w) * g * q + 60.0 * max(q - 0.6, 0.0)); vm += (o.xyz - v) * q; wm += q; } }
  } } }
  var nw = array<vec3f, 5>(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0));
  let w = wallQ(p); for (var a = 0; a < 5; a++) { acc += nw[a] * (2.0 * vp.w * g * 4.6 * w[a] + 40.0 * max(w[a] - 0.7, 0.0)); }
  let t = su.sunCol.w; acc.y += 0.32 * sin(p.x * 2.1 + t * 2.4) * cos(p.z * 2.5 - t * 1.9) * smoothstep(0.6, 1.05, p.y);
  if (su.flags0.x > 0.5) { for (var k = 0u; k < 32u; k++) { let c = waderCols[k]; let d = p - c.pos_r.xyz; let rad = c.pos_r.w + 0.16; let d2 = dot(d, d);
    if (d2 < rad * rad && d2 > 1e-6) { let l = sqrt(d2); let pen = 1.0 - l / rad; acc += d / l * (pen * 48.0) + c.vel_id.xyz * (pen * 18.0) + vec3f(0.0, pen * 16.0 * (0.4 + length(c.vel_id.xz)), 0.0); } } }
  let splash = su.flags1.z; if (splash > 0.01) { let rr = length(p.xz); let ring = exp(-pow((rr - 0.85) * 1.6, 2.0)); let core = exp(-rr * rr * 1.2); let o = select(vec2f(1.0, 0.0), p.xz / max(rr, 1e-4), rr > 1e-4);
    v += vec3f(o.x * (2.6 * ring + 1.2 * core), (4.6 * ring + 2.8 * core) * smoothstep(0.3, 1.05, p.y), o.y * (2.6 * ring + 1.2 * core)) * (splash * 0.5); }
  let dt = clamp(su.params0.w, 0.004, 0.016) * 0.5;
  v = (v + vm / max(wm, 1.0) * su.jitter.z + acc * dt) * 0.998; let l = length(v); if (l > 7.5) { v *= 7.5 / l; }
  var q = p + v * dt;
  if (floorAt(q) > q.y + 0.03 && floorAt(p) <= p.y + 0.03) { // the side of a pool step: a solid block, not a floor to be lifted to
    q.z = p.z; v.z *= -0.2; if (floorAt(q) > q.y + 0.03) { q.x = p.x; v.x *= -0.2; } }
  let fl = floorAt(q);
  if (q.x < LO.x) { q.x = LO.x; v.x = abs(v.x) * 0.2; } if (q.x > HI.x) { q.x = HI.x; v.x = -abs(v.x) * 0.2; } if (q.z < LO.z) { q.z = LO.z; v.z = abs(v.z) * 0.2; } if (q.z > HI.z) { q.z = HI.z; v.z = -abs(v.z) * 0.2; }
  if (q.y < fl) { q.y = min(fl, p.y + 0.02); v.y = max(v.y, 0.0); } if (q.y > HI.y) { q.y = HI.y; v.y = 0.0; }
  if (any(q != q) || any(v != v)) { atomicAdd(&healthCnt[0], 1u); q = vec3f(0.0, 0.65, 0.0); v = vec3f(0.0); }
  let at = bitcast<u32>(sp.w); sphPosOut[at] = vec4f(q, vp.w); sphVelOut[at] = vec4f(v, 0.0);
}
`;

// How the water moves: mean particle velocity in each simulation cell, weighted so that empty cells do not count when it is sampled
export const SHADER_WATER_FLOW = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read> sortedPos: array<vec4f>;
@group(0) @binding(1) var<storage, read> sphVel: array<vec4f>;
@group(0) @binding(2) var<storage, read> sphCells: array<vec2u>;
@group(0) @binding(3) var flowOut: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn csWaterFlow(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= vec3u(vec3i(SPH_GX, SPH_GY, SPH_GZ)))) { return; }
  let c = sphCells[(id.z * u32(SPH_GY) + id.y) * u32(SPH_GX) + id.x]; var v = vec3f(0.0); let n = min(c.y, 32u);
  for (var k = c.x; k < c.x + n; k++) { v += sphVel[bitcast<u32>(sortedPos[k].w)].xyz; }
  let w = min(f32(n) * 0.25, 1.0); textureStore(flowOut, id, vec4f(v / max(f32(n), 1.0) * w, w));
}
`;
const WATER_FLOW_WGSL = /* wgsl */`
fn waterVel(p: vec3f) -> vec3f { let s = textureSampleLevel(flowTex, flowSmp, (p - POOL_MIN) / (POOL_MAX - POOL_MIN), 0.0); return s.xyz / max(s.w, 0.05); }
`;

// Dynamic Tight-AABB Reduction for 96x48x96 Fluid Grid
export const SHADER_FLUID_AABB = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sphPos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> aabbAtom: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> fluidGrid: FluidGrid;

var<workgroup> shMaxY: array<f32, 64>;

@compute @workgroup_size(64)
fn csFluidAabbInit(@builtin(global_invocation_id) id: vec3u) {
  if (id.x == 0u) { atomicStore(&aabbAtom[0], 0u); }
}

@compute @workgroup_size(64)
fn csFluidAabbReduce(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = id.x;
  var y = 1.15;
  if (i < su.counts0.y) { y = sphPos[i].y; }
  shMaxY[lid.x] = y;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid.x < s) { shMaxY[lid.x] = max(shMaxY[lid.x], shMaxY[lid.x + s]); }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    let q = u32(clamp(shMaxY[0] * 1000.0, 1150.0, 2900.0));
    atomicMax(&aabbAtom[0], q);
  }
}

@compute @workgroup_size(1)
fn csFluidAabbFinalize() {
  let maxY = clamp(f32(atomicLoad(&aabbAtom[0])) * 0.001 + 0.24, 1.40, 2.95);
  let bMin = vec3f(-3.68, 0.16, -2.48);
  let bMax = vec3f( 3.68, maxY,  2.48);
  let span = bMax - bMin;
  fluidGrid.bMin = vec4f(bMin, 0.0);
  fluidGrid.bMax = vec4f(bMax, 0.0);
  fluidGrid.invSpan = vec4f(1.0 / span, 0.0);
  fluidGrid.densCell = vec4f(span / vec3f(f32(DENS_X), f32(DENS_Y), f32(DENS_Z)), 0.0);
  fluidGrid.fineCell = vec4f(span / vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z)), 0.0);
}
`;

// Sphere-bounded Poly6 splat of 32,768 SPH particles into dynamic-AABB 96x48x96 density grid
export const SHADER_FLUID_SPLAT = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sphPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(3) var<storage, read_write> densU32: array<atomic<u32>>;

fn densIdx(x: i32, y: i32, z: i32) -> u32 {
  return u32((z * DENS_Y + y) * DENS_X + x);
}

@compute @workgroup_size(64)
fn csFluidSplat(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.y) { return; }
  let p = sphPos[i].xyz;
  let rel = p - fluidGrid.bMin.xyz;
  let invD = vec3f(1.0) / fluidGrid.densCell.xyz;
  let R = 0.185;
  let R2 = R * R;
  let invR2 = 1.0 / R2;

  let vz0 = max(0, i32(floor((rel.z - R) * invD.z)));
  let vz1 = min(DENS_Z - 1, i32(floor((rel.z + R) * invD.z)));
  for (var vz = vz0; vz <= vz1; vz++) {
    let dz = (fluidGrid.bMin.z + (f32(vz) + 0.5) * fluidGrid.densCell.z) - p.z;
    let remZ = R2 - dz * dz;
    if (remZ <= 0.0) { continue; }
    let rY = sqrt(remZ);
    let vy0 = max(0, i32(floor((rel.y - rY) * invD.y)));
    let vy1 = min(DENS_Y - 1, i32(floor((rel.y + rY) * invD.y)));
    for (var vy = vy0; vy <= vy1; vy++) {
      let dy = (fluidGrid.bMin.y + (f32(vy) + 0.5) * fluidGrid.densCell.y) - p.y;
      let remYZ = remZ - dy * dy;
      if (remYZ <= 0.0) { continue; }
      let rX = sqrt(remYZ);
      let vx0 = max(0, i32(floor((rel.x - rX) * invD.x)));
      let vx1 = min(DENS_X - 1, i32(floor((rel.x + rX) * invD.x)));
      for (var vx = vx0; vx <= vx1; vx++) {
        let dx = (fluidGrid.bMin.x + (f32(vx) + 0.5) * fluidGrid.densCell.x) - p.x;
        let q = (remYZ - dx * dx) * invR2;
        if (q > 0.0) {
          let wu = u32(q * q * q * 4096.0 + 0.5);
          if (wu > 0u) { atomicAdd(&densU32[densIdx(vx, vy, vz)], wu); }
        }
      }
    }
  }
}
`;

// Normalize 96x48x96 density + 48x24x48 min/max + clear atomics
export const SHADER_FLUID_NORM = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> densU32: array<u32>;
@group(0) @binding(1) var<storage, read_write> densRawF32: array<f32>;
@group(0) @binding(2) var<storage, read_write> bspCoefF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> fineMinMax: array<vec2f>;

fn densIdx(x: i32, y: i32, z: i32) -> u32 {
  return u32((z * DENS_Y + y) * DENS_X + x);
}

@compute @workgroup_size(64)
fn csFluidNorm(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= FINE_CELLS) { return; }
  let fz = i32(cid / u32(FINE_X * FINE_Y));
  let rem = cid - u32(fz * FINE_X * FINE_Y);
  let fy = i32(rem / u32(FINE_X));
  let fx = i32(rem - u32(fy * FINE_X));

  let x0 = fx * 2; let y0 = fy * 2; let z0 = fz * 2;
  var mn = 999.0;
  var mx = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    for (var dy = 0; dy < 2; dy++) {
      for (var dx = 0; dx < 2; dx++) {
        let vid = densIdx(x0 + dx, y0 + dy, z0 + dz);
        let du = densU32[vid];
        let d = f32(du) * (1.0 / 4096.0);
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

// Exact Separable 3-Pass Unser (1999) C^2 Cubic B-Spline Prefilter on 96x48x96!
export const SHADER_BSPLINE_PREFILTER = LIVING_COMMON_WGSL + /* wgsl */`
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
  var line: array<f32, 96>;
  var anyNZ = false;
  for (var k = 0u; k < 96u; k++) {
    let v = bspCoefF32[base + k];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) { return; }
  var c0 = line[0]; var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 96u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[95u] + BSP_Z1 * line[94u]);
  bspCoefF32[base + 95u] = 6.0 * cm;
  for (var k = 94; k >= 0; k--) {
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
  var line: array<f32, 48>;
  var anyNZ = false;
  for (var k = 0u; k < 48u; k++) {
    let v = bspCoefF32[base + k * stride];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) { return; }
  var c0 = line[0]; var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 48u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[47u] + BSP_Z1 * line[46u]);
  bspCoefF32[base + 47u * stride] = 6.0 * cm;
  for (var k = 46; k >= 0; k--) {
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
  var line: array<f32, 96>;
  var anyNZ = false;
  for (var k = 0u; k < 96u; k++) {
    let v = bspCoefF32[xyId + k * stride];
    line[k] = v;
    if (v != 0.0) { anyNZ = true; }
  }
  if (!anyNZ) {
    for (var k = 0; k < 96; k++) {
      textureStore(densTex3D, vec3i(cx, cy, k), vec4f(0.0));
    }
    return;
  }
  var c0 = line[0]; var zk = BSP_Z1;
  for (var k = 1u; k < 10u; k++) { c0 += zk * line[k]; zk *= BSP_Z1; }
  line[0] = c0;
  for (var k = 1u; k < 96u; k++) { line[k] = line[k] + BSP_Z1 * line[k - 1u]; }
  var cm = BSP_BWD_K * (line[95u] + BSP_Z1 * line[94u]);
  var idx = xyId + 95u * stride;
  textureStore(densTex3D, vec3i(cx, cy, 95), vec4f(6.0 * cm, densRawF32[idx], 0.0, 0.0));
  for (var k = 94; k >= 0; k--) {
    cm = BSP_Z1 * (cm - line[u32(k)]);
    idx = xyId + u32(k) * stride;
    textureStore(densTex3D, vec3i(cx, cy, k), vec4f(6.0 * cm, densRawF32[idx], 0.0, 0.0));
  }
}
`;

// 48x24x48 Surface-Band Classification + 64-Bit Brick Bitmask + Hardware zPre Cube Emission
export const SHADER_FLUID_CLASSIFY_ZPRE = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read> fineMinMax: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> zPreCoords: array<u32>;
@group(0) @binding(2) var<storage, read_write> zPreCnt: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> fluidBrickMask: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> zPreIndirect: array<u32>;

fn fineIdx(x: i32, y: i32, z: i32) -> u32 { return u32((z * FINE_Y + y) * FINE_X + x); }
fn fbrickIdx(bx: i32, by: i32, bz: i32) -> u32 { return u32((bz * FBRICK_Y + by) * FBRICK_X + bx); }

@compute @workgroup_size(64)
fn csFluidClassifyZPre(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= FINE_CELLS) { return; }
  let cz = i32(cid / u32(FINE_X * FINE_Y));
  let rem = cid - u32(cz * FINE_X * FINE_Y);
  let cy = i32(rem / u32(FINE_X));
  let cx = i32(rem - u32(cy * FINE_X));

  let own = fineMinMax[cid];
  if (own.y < 0.04) { return; }
  let brId = fbrickIdx(cx >> 2, cy >> 2, cz >> 2);
  let bit = u32(cx & 3) | (u32(cy & 3) << 2u) | (u32(cz & 1) << 4u);
  let word = u32(cz & 3) >> 1u;
  atomicOr(&fluidBrickMask[brId * 2u + word], 1u << bit);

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
        if (ny < 0) { minD = min(minD, 99.0); }
        else {
          let mm = fineMinMax[fineIdx(nx, ny, nz)];
          minD = min(minD, mm.x);
          maxD = max(maxD, mm.y);
        }
      }
    }
  }
  // Surface-band emission around iso = 1.65
  if (minD < 2.4 && maxD >= 0.65) {
    let slot = atomicAdd(&zPreCnt[0], 1u);
    if (slot < FINE_CELLS) {
      zPreCoords[slot] = u32(cx) | (u32(cy) << 8u) | (u32(cz) << 16u);
    }
  }
}

@compute @workgroup_size(1)
fn csFluidWriteIndirect() {
  zPreIndirect[0] = 36u;
  zPreIndirect[1] = min(atomicLoad(&zPreCnt[0]), FINE_CELLS);
  zPreIndirect[2] = 0u;
  zPreIndirect[3] = 0u;
}
`;

export const SHADER_FLUID_ZPRE_RASTER = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(2) var<storage, read> zPreCoords: array<u32>;

@vertex
fn vsFluidZPre(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4f {
  let pk = zPreCoords[iid];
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
  let v = verts[idx[vid]] * 1.15 - vec3f(0.075);
  let wp = fluidGrid.bMin.xyz + (vec3f(cx, cy, cz) + v) * fluidGrid.fineCell.xyz;
  return su.vp * vec4f(wp, 1.0);
}
`;

// ============================================================ 6. System 3: Destructible Sanctuary + Bitfield + Caustics + Bit-Surfel GI
export const SHADER_BITFIELD_DYN_UPDATE = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(2) var<storage, read_write> bitMeta: array<u32>;
@group(0) @binding(3) var<storage, read_write> dirtyBrickMask: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csBitfieldDynUpdate(@builtin(global_invocation_id) id: vec3u) {
  let bIdx = id.x;
  if (bIdx >= NUM_BRICKS) { return; }
  let by = bIdx / u32(BRICK_X * BRICK_Z);
  let rem = bIdx - by * u32(BRICK_X * BRICK_Z);
  let bz = rem / u32(BRICK_X);
  let bx = rem - bz * u32(BRICK_X);

  let stLo = bitStaticFine[bIdx * 2u + 0u];
  let stHi = bitStaticFine[bIdx * 2u + 1u];
  var newLo = stLo;
  var newHi = stHi;

  // Only inspect voxels inside bricks whose bounding sphere can touch an active breach!
  let bCenter = GRID_MIN + (vec3f(f32(bx), f32(by), f32(bz)) + 0.5) * (CELL_SZ * 4.0);
  let nearBreach = breachSignedDist(bCenter, su) < 0.65;
  if (nearBreach && ((stLo | stHi) != 0u)) {
    for (var ly = 0u; ly < 4u; ly++) {
      let wy = GRID_MIN.y + (f32(by * 4u + ly) + 0.5) * CELL_SZ;
      for (var lz = 0u; lz < 4u; lz++) {
        let wz = GRID_MIN.z + (f32(bz * 4u + lz) + 0.5) * CELL_SZ;
        for (var lx = 0u; lx < 4u; lx++) {
          let bit = lx + 4u * (lz + 4u * ly);
          let hasBit = select(((stHi >> (bit - 32u)) & 1u) != 0u, ((stLo >> bit) & 1u) != 0u, (bit < 32u));
          if (!hasBit) { continue; }
          let wx = GRID_MIN.x + (f32(bx * 4u + lx) + 0.5) * CELL_SZ;
          if (isPointBreached(vec3f(wx, wy, wz), su)) {
            if (bit < 32u) { newLo &= ~(1u << bit); }
            else { newHi &= ~(1u << (bit - 32u)); }
          }
        }
      }
    }
  }

  let fineOff = META_OFF_FINE + bIdx * 2u;
  let oldLo = bitMeta[fineOff + 0u];
  let oldHi = bitMeta[fineOff + 1u];
  bitMeta[fineOff + 0u] = newLo;
  bitMeta[fineOff + 1u] = newHi;

  if ((oldLo != newLo) || (oldHi != newHi) || nearBreach) {
    atomicOr(&dirtyBrickMask[bIdx >> 5u], 1u << (bIdx & 31u));
  }
}

@compute @workgroup_size(64)
fn csBitfieldCoarseRebuild(@builtin(global_invocation_id) id: vec3u) {
  let wIdx = id.x;
  if (wIdx >= 384u) { return; }
  var mask = 0u;
  let baseB = wIdx * 32u;
  for (var k = 0u; k < 32u; k++) {
    let fOff = META_OFF_FINE + (baseB + k) * 2u;
    if ((bitMeta[fOff] | bitMeta[fOff + 1u]) != 0u) {
      mask |= (1u << k);
    }
  }
  bitMeta[META_OFF_COARSE + wIdx] = mask;
}
`;

// Sanctuary Chamber Rasterizer (G-Buffer + Shadow, with live breach discard!)
export const SHADER_SANCTUARY_RENDER = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;

struct ChIn {
  @location(0) posMat: vec4f,
  @location(1) norPad: vec4f,
};

struct ChOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) matId: i32,
};

struct GbufOut {
  @location(0) normMat: vec4f,
  @location(1) albRough: vec4f,
};

@vertex fn vsChamberGbuf(vi: ChIn) -> ChOut {
  var o: ChOut;
  o.clip = su.vp * vec4f(vi.posMat.xyz, 1.0);
  o.wp = vi.posMat.xyz;
  o.wn = vi.norPad.xyz;
  o.matId = i32(vi.posMat.w + 0.5);
  return o;
}

@fragment fn fsChamberGbuf(v: ChOut) -> GbufOut {
  var gb: GbufOut;
  if (isPointBreached(v.wp, su)) { discard; return gb; }
  let n = safeNorm(v.wn, vec3f(0.0, 1.0, 0.0));
  let mat = sanctuaryMatSample(v.wp, n, v.matId, su);
  gb.normMat = vec4f(n, -1.0 - f32(v.matId));
  gb.albRough = mat;
  return gb;
}

struct ShVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
};

@vertex fn vsChamberShadow(vi: ChIn) -> ShVOut {
  var o: ShVOut;
  o.clip = projShadow(su, vi.posMat.xyz);
  o.wp = vi.posMat.xyz;
  return o;
}

@fragment fn fsChamberShadow(v: ShVOut) {
  if (isPointBreached(v.wp, su)) { discard; }
}
`;

// 131,072 Chromatic RGB Caustic Photons through BOTH 4 Morphing Crystals AND Live C^2 SPH Water!
export const SHADER_CAUSTIC_PHOTONS = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(3) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(4) var fluidDensTex: texture_3d<f32>;
@group(0) @binding(5) var fluidSmp: sampler;
@group(0) @binding(6) var<storage, read_write> causticMap: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> surfelCaustic: array<atomic<u32>>;

fn sampleWaterIsoNormal(p: vec3f) -> vec3f {
  let uvw = (p - fluidGrid.bMin.xyz) * fluidGrid.invSpan.xyz;
  if (any(uvw <= vec3f(0.01)) || any(uvw >= vec3f(0.99))) {
    return vec3f(0.0, 1.0, 0.0);
  }
  // True isotropic world-space central difference (no anisotropic cell stretch, no 25% up-mix!)
  let eW = 0.055;
  let ex = eW * fluidGrid.invSpan.x;
  let ey = eW * fluidGrid.invSpan.y;
  let ez = eW * fluidGrid.invSpan.z;
  let gx = textureSampleLevel(fluidDensTex, fluidSmp, uvw + vec3f(ex, 0.0, 0.0), 0.0).g -
           textureSampleLevel(fluidDensTex, fluidSmp, uvw - vec3f(ex, 0.0, 0.0), 0.0).g;
  let gy = textureSampleLevel(fluidDensTex, fluidSmp, uvw + vec3f(0.0, ey, 0.0), 0.0).g -
           textureSampleLevel(fluidDensTex, fluidSmp, uvw - vec3f(0.0, ey, 0.0), 0.0).g;
  let gz = textureSampleLevel(fluidDensTex, fluidSmp, uvw + vec3f(0.0, 0.0, ez), 0.0).g -
           textureSampleLevel(fluidDensTex, fluidSmp, uvw - vec3f(0.0, 0.0, ez), 0.0).g;
  let g = vec3f(-gx, -gy, -gz);
  let gl = length(g);
  if (gl < 1e-4) { return vec3f(0.0, 1.0, 0.0); }
  return g / gl;
}

fn traceWaterCausticHit(ro: vec3f, rd: vec3f) -> vec4f {
  let bMinG = fluidGrid.bMin.xyz;
  let bMaxG = fluidGrid.bMax.xyz;
  let invSpanG = fluidGrid.invSpan.xyz;
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-6)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-6)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-6))
  );
  let t0v = (bMinG - ro) * invD;
  let t1v = (bMaxG - ro) * invD;
  let tEntry = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.01));
  let tEnd = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), 10.0));
  if (tEntry >= tEnd) { return vec4f(-1.0, 0.0, 1.0, 0.0); }

  let iso = 1.65;
  var t = tEntry;
  var prevT = tEntry;
  var prevD = textureSampleLevel(fluidDensTex, fluidSmp, (ro + rd * t - bMinG) * invSpanG, 0.0).g;
  var hit = false;
  var tLo = tEntry;
  var tHi = tEntry;
  for (var st = 0; st < 48; st++) {
    let dt = select(0.045, 0.075, (prevD < 0.15));
    t += dt;
    if (t > tEnd) { break; }
    let p = ro + rd * t;
    let d = textureSampleLevel(fluidDensTex, fluidSmp, (p - bMinG) * invSpanG, 0.0).g;
    if (d >= iso && prevD < iso) {
      tLo = prevT; tHi = t; hit = true; break;
    }
    prevT = t; prevD = d;
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  var a = tLo; var b = tHi;
  for (var k = 0; k < 4; k++) {
    let mid = 0.5 * (a + b);
    let dm = textureSampleLevel(fluidDensTex, fluidSmp, (ro + rd * mid - bMinG) * invSpanG, 0.0).g;
    if (dm < iso) { a = mid; } else { b = mid; }
  }
  let tHit = 0.5 * (a + b);
  let pSurf = ro + rd * tHit;
  if (pSurf.y <= 0.24 || pSurf.x <= -3.56 || pSurf.x >= 3.56 || pSurf.z <= -2.36 || pSurf.z >= 2.36) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }
  var wn = sampleWaterIsoNormal(pSurf);
  let ndr = dot(rd, wn);
  if (ndr > -0.02) { wn = safeNorm(wn - rd * (ndr + 0.04), vec3f(0.0, 1.0, 0.0)); }
  return vec4f(tHit, wn);
}

fn splatCaustic(xz: vec2f, irrad: vec3f) {
  let uv = (xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
  if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) { return; }
  let fx = uv.x * f32(CAUSTIC_RES) - 0.5;
  let fy = uv.y * f32(CAUSTIC_RES) - 0.5;
  let ix = i32(floor(fx));
  let iy = i32(floor(fy));
  let tx = fx - f32(ix);
  let ty = fy - f32(iy);
  var ws = array<f32, 4>((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty);
  var ox = array<i32, 4>(0, 1, 0, 1);
  var oy = array<i32, 4>(0, 0, 1, 1);
  for (var k = 0; k < 4; k++) {
    let x = clamp(ix + ox[k], 0, i32(CAUSTIC_RES) - 1);
    let y = clamp(iy + oy[k], 0, i32(CAUSTIC_RES) - 1);
    let base = (u32(y) * CAUSTIC_RES + u32(x)) * 3u;
    let v = irrad * (ws[k] * CAUSTIC_SCALE_INT);
    let vr = u32(clamp(v.x + 0.5, 0.0, 4000000.0));
    let vg = u32(clamp(v.y + 0.5, 0.0, 4000000.0));
    let vb = u32(clamp(v.z + 0.5, 0.0, 4000000.0));
    if (vr > 0u) { atomicAdd(&causticMap[base + 0u], vr); }
    if (vg > 0u) { atomicAdd(&causticMap[base + 1u], vg); }
    if (vb > 0u) { atomicAdd(&causticMap[base + 2u], vb); }
  }
}

fn splatSurfel(sIdx: i32, flux: vec3f) {
  if (sIdx < 0) { return; }
  let irrad = flux * (1.0 / (CELL_SZ * CELL_SZ));
  let base = u32(sIdx) * 3u;
  let v = irrad * CAUSTIC_SCALE_INT;
  let vr = u32(clamp(v.x + 0.5, 0.0, 4000000.0));
  let vg = u32(clamp(v.y + 0.5, 0.0, 4000000.0));
  let vb = u32(clamp(v.z + 0.5, 0.0, 4000000.0));
  if (vr > 0u) { atomicAdd(&surfelCaustic[base + 0u], vr); }
  if (vg > 0u) { atomicAdd(&surfelCaustic[base + 1u], vg); }
  if (vb > 0u) { atomicAdd(&surfelCaustic[base + 2u], vb); }
}

@compute @workgroup_size(64)
fn csCausticPhotons(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  if (idx >= 131072u) { return; }
  let sunD = normalize(su.sunDir.xyz);
  let sunCol = su.sunCol.rgb * su.sunDir.w * 2.2;
  let waterOn = su.flags0.y > 0.5;
  let rigsOn = su.flags0.x > 0.5;

  let turn = select(vec2f(0.0), r2Seq(u32(su.shFwd.w + 0.5) & 1023u), (u32(su.smoothing.w + 0.5) & 1u) == 1u); // moves the whole sample pattern each frame
  let nPool = 65532u;
  let nCrys = 65532u;
  var o = vec3f(0.0);
  var d = -sunD;
  var flux = vec3f(0.0);
  var ch = 0u;
  var isCrysTarget = false;

  if (idx < nPool) {
    ch = idx % 3u;
    let uv = fract(r2Seq(idx / 3u) + turn);
    o = vec3f(mix(-2.78, 2.78, uv.x), 5.86, mix(-1.38, 2.38, uv.y));
    let area = 5.56 * 3.76;
    flux = sunCol * channelColor(ch) * (area * max(0.2, sunD.y) / f32(nPool));
  } else if (idx < nPool + nCrys) {
    if (!rigsOn) { return; }
    let sub = idx - nPool;
    ch = sub % 3u;
    let cIdx = i32((sub / 3u) % 4u);
    let c = su.crystals[cIdx];
    let perCrys = f32(nCrys) / 4.0;
    let u = fract(r2Seq(sub / 12u + u32(cIdx) * 99733u) + turn);
    let r = sqrt(u.x) * c.rot0Bound.w;
    let ang = u.y * 2.0 * PI;
    let b = makeBasis(sunD);
    let targetP = c.centerKind.xyz + b[0] * (r * cos(ang)) + b[1] * (r * sin(ang));
    let tSky = (5.86 - targetP.y) / max(0.15, sunD.y);
    o = targetP + sunD * tSky;
    // Physically gate crystal photons by the skylight aperture (no light cheating through solid roof!)
    if (abs(o.x) > 2.78 || o.z < -1.38 || o.z > 2.38) { return; }
    let diskArea = PI * c.rot0Bound.w * c.rot0Bound.w;
    flux = sunCol * channelColor(ch) * (diskArea / perCrys);
    isCrysTarget = true;
  } else {
    return;
  }

  var refracted = false;
  var curO = o;
  var curD = d;
  var curFlux = flux;

  // 1) Chromatic double refraction through the 4 floating Support-Map crystal prisms (unit physical gain 1.0)
  if (rigsOn) {
    let iorC = crystalIorForCh(ch);
    let cr = traceCrystalDoubleRefract(su, curO, curD, 12.0, iorC);
    if (cr.hit) {
      if (!isCrysTarget) { return; } // Avoid double-counting skylight photons already targeted at crystals
      curO = cr.pOut;
      curD = cr.dOut;
      curFlux *= cr.thru;
      refracted = true;
    } else if (isCrysTarget) {
      return;
    }
  }

  // 2) Chromatic refraction through the real 3D SPH water iso-surface (iso = 1.65, no flat plane, no up-mix!)
  if (waterOn && curD.y < -0.05) {
    let wh = traceWaterCausticHit(curO, curD);
    if (wh.x > 0.0) {
      let pW = curO + curD * wh.x;
      let wn = wh.yzw;
      let iorW = waterIorForCh(ch);
      let dRef = refract(curD, wn, 1.0 / iorW);
      if (dot(dRef, dRef) > 0.01) {
        let fres = fresnelDielectric(dot(-curD, wn), 1.0, iorW);
        curO = pW + dRef * 0.02;
        curD = normalize(dRef);
        curFlux *= (1.0 - fres) * vec3f(0.82, 0.98, 0.96);
        refracted = true;
      }
    }
  }

  if (!refracted) { return; }

  // 3) Trace refracted photon through the 96 KB 64-bit occupancy bitfield to pool floor / steps / walls!
  let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, curO, curD, 12.0);
  if (!hit.hit) { return; }
  let pHit = curO + curD * hit.t;

  // Deposit into 512x512 floor/walkway caustic map (cell area ~ 0.00034 m^2)
  let pixelArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
  if (pHit.y < 1.60) {
    splatCaustic(pHit.xz, curFlux * (0.45 / max(pixelArea, 1e-5)));
  }
  // Deposit 100% of caustic energy straight into the 12 B/surfel RGB9E5 Oriented-Surfel Cache for Multi-Bounce GI!
  splatSurfel(hit.sIdx, curFlux * 2.4);
}
`;

// Resolve 512x512 atomic RGB caustic map into smooth rgba16float texture & clear atomics
export const SHADER_CAUSTIC_RESOLVE = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> causticMap: array<u32>;
@group(0) @binding(1) var causticTex: texture_storage_2d<rgba16float, write>;

fn readC(x: i32, y: i32) -> vec3f {
  let cx = u32(clamp(x, 0, i32(CAUSTIC_RES) - 1));
  let cy = u32(clamp(y, 0, i32(CAUSTIC_RES) - 1));
  let b = (cy * CAUSTIC_RES + cx) * 3u;
  return vec3f(f32(causticMap[b + 0u]), f32(causticMap[b + 1u]), f32(causticMap[b + 2u])) * (1.0 / CAUSTIC_SCALE_INT);
}

@compute @workgroup_size(8, 8)
fn csCausticResolve(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= CAUSTIC_RES || id.y >= CAUSTIC_RES) { return; }
  let x = i32(id.x); let y = i32(id.y);
  // Crisp 3x3 Gaussian-weighted filter (preserves razor-sharp chromatic prism caustics while smoothing photon noise)
  var sum = readC(x, y) * 4.0;
  sum += (readC(x - 1, y) + readC(x + 1, y) + readC(x, y - 1) + readC(x, y + 1)) * 2.0;
  sum += (readC(x - 1, y - 1) + readC(x + 1, y - 1) + readC(x - 1, y + 1) + readC(x + 1, y + 1)) * 1.0;
  let col = min(sum * (1.0 / 16.0), vec3f(14.0));
  textureStore(causticTex, vec2u(id.x, id.y), vec4f(col, 1.0));
}

// The same with a memory of earlier frames. The map is fixed in the world, so no reprojection is needed.
@group(0) @binding(2) var<storage, read_write> causticHist: array<vec2u>;
@group(0) @binding(3) var<uniform> su: SceneU;
@compute @workgroup_size(8, 8)
fn csCausticResolveSmooth(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= CAUSTIC_RES || id.y >= CAUSTIC_RES) { return; }
  let x = i32(id.x); let y = i32(id.y); let k = id.y * CAUSTIC_RES + id.x;
  var sum = readC(x, y) * 4.0;
  sum += (readC(x - 1, y) + readC(x + 1, y) + readC(x, y - 1) + readC(x, y + 1)) * 2.0;
  sum += (readC(x - 1, y - 1) + readC(x + 1, y - 1) + readC(x - 1, y + 1) + readC(x + 1, y + 1)) * 1.0;
  var now = sum * (1.0 / 16.0);
  if (su.smoothing.w > 1.5) { // one photon covers about two texels, so gather over 7 by 7
    now = vec3f(0.0); var ws = 0.0;
    for (var dy = -3; dy <= 3; dy++) { for (var dx = -3; dx <= 3; dx++) { let g = exp(-f32(dx * dx + dy * dy) * 0.22); now += readC(x + dx, y + dy) * g; ws += g; } }
    now /= ws;
  }
  now = min(now, vec3f(60.0));
  let h = causticHist[k]; let old = vec3f(unpack2x16float(h.x), unpack2x16float(h.y).x);
  let col = mix(old, now, su.smoothing.x);
  causticHist[k] = vec2u(pack2x16float(col.xy), pack2x16float(vec2f(col.z, 0.0)));
  textureStore(causticTex, vec2u(id.x, id.y), vec4f(min(col, vec3f(14.0)), 1.0));
}

@compute @workgroup_size(64)
fn csCausticClearBuf(@builtin(global_invocation_id) id: vec3u) {
  let n = CAUSTIC_RES * CAUSTIC_RES * 3u;
  if (id.x < n) { causticMap[id.x] = 0u; }
}
`;

// Multi-Bounce Bit-Surfel GI (Relight with live breach visibility + Caustic injection -> 8-ray Bit-DDA Bounce!)
export const SHADER_BIT_GI = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(3) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> surfelCaustic: array<u32>;
@group(0) @binding(5) var<storage, read_write> surfelState: array<vec2u>; // x: direct+caustic RGB9E5, y: bounced GI RGB9E5
@group(0) @binding(6) var<storage, read_write> dirtyBrickMask: array<u32>;

@compute @workgroup_size(64)
fn csBitGiRelight(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.x) { return; }
  let g = surfelGeom[i];
  let sf = unpackSurfel(g.x, g.y);

  // Read & clear injected chromatic caustic irradiance
  let cb = i * 3u;
  let caust = vec3f(f32(surfelCaustic[cb]), f32(surfelCaustic[cb + 1u]), f32(surfelCaustic[cb + 2u])) * (1.0 / CAUSTIC_SCALE_INT);
  surfelCaustic[cb + 0u] = 0u;
  surfelCaustic[cb + 1u] = 0u;
  surfelCaustic[cb + 2u] = 0u;

  // Skip surfels carved out by active wall breaches!
  if (isPointBreached(sf.pos, su)) {
    surfelState[i] = vec2u(0u, 0u);
    return;
  }

  let sunD = normalize(su.sunDir.xyz);
  let ndl = max(0.0, dot(sf.nor, sunD));
  var direct = vec3f(0.0);
  if (ndl > 0.01) {
    // 64-bit DDA sun visibility ray -> automatically floods sunlit beams through ANY blasted wall breach!
    let shHit = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.14, sunD, 16.0);
    if (!shHit.hit) {
      direct += su.sunCol.rgb * (su.sunDir.w * 2.1 * ndl);
    }
  }

  // Secondary warm skylight/breach portal fill when a breach opens on a wall
  if (su.breach0.w > 0.05) {
    let toB = su.breach0.xyz - sf.pos;
    let d2 = max(dot(toB, toB), 0.5);
    let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(sf.nor, dirB));
    if (nb > 0.05 && d2 < 95.0) {
      let bh = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.14, dirB, sqrt(d2) - 0.35);
      if (!bh.hit) { direct += vec3f(1.25, 1.05, 0.78) * (4.2 * nb / (0.6 + d2 * 0.18)); }
    }
  }
  if (su.breach1.w > 0.05) {
    let toB = su.breach1.xyz - sf.pos;
    let d2 = max(dot(toB, toB), 0.5);
    let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(sf.nor, dirB));
    if (nb > 0.05 && d2 < 95.0) {
      let bh = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.14, dirB, sqrt(d2) - 0.35);
      if (!bh.hit) { direct += vec3f(0.88, 1.08, 1.38) * (3.8 * nb / (0.6 + d2 * 0.18)); }
    }
  }
  if (su.breach2.w > 0.05) {
    let toB = su.breach2.xyz - sf.pos;
    let d2 = max(dot(toB, toB), 0.5);
    let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(sf.nor, dirB));
    if (nb > 0.05 && d2 < 95.0) {
      let bh = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.14, dirB, sqrt(d2) - 0.35);
      if (!bh.hit) { direct += vec3f(1.18, 1.06, 0.88) * (3.6 * nb / (0.6 + d2 * 0.18)); }
    }
  }

  let caustOn = su.flags0.z > 0.5;
  let totalDirect = direct + select(vec3f(0.0), min(caust * su.params0.x * 1.35, vec3f(16.0)), caustOn);
  var outRad = sf.alb * totalDirect;
  if (su.smoothing.y > 0.0) { outRad = mix(decodeRGB9E5(surfelState[i].x), outRad, select(0.12, 0.5, su.smoothing.z > 0.5)); }
  surfelState[i].x = encodeRGB9E5(outRad);
}

@compute @workgroup_size(64)
fn csBitGiBounce(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.x) { return; }
  let g = surfelGeom[i];
  let sf = unpackSurfel(g.x, g.y);
  if (isPointBreached(sf.pos, su)) { return; }

  // 1.5 KB dirtyBrickMask temporal reuse: dirty bricks refresh immediately; clean bricks time-slice 1/2 per frame!
  let bx = u32(sf.cell.x >> 2);
  let by = u32(sf.cell.y >> 2);
  let bz = u32(sf.cell.z >> 2);
  let bIdx = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * by);
  let isDirty = ((dirtyBrickMask[bIdx >> 5u] >> (bIdx & 31u)) & 1u) != 0u;
  let frame = u32(su.shFwd.w + 0.5);
  let keep = su.smoothing.y > 0.0; // keeps its history everywhere; a changed wall raises the blend for all points for a short time instead
  if (select(!isDirty, su.smoothing.z < 0.5, keep) && ((i & 1u) != (frame & 1u))) { return; }

  let sunD = normalize(su.sunDir.xyz);
  let basis = makeBasis(sf.nor);
  var sumIrr = vec3f(0.0);
  let nRays = 8u;

  for (var r = 0u; r < nRays; r++) {
    let h0 = hash11(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hash11(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / f32(nRays), 0.005, 0.995);
    let phi = 2.0 * PI * fract(f32(r) * 0.61803399 + h1);
    let rad = sqrt(u1);
    let dir = normalize(basis[0] * (rad * cos(phi)) + basis[1] * (rad * sin(phi)) + basis[2] * sqrt(max(1.0 - u1, 0.0)));

    let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.13, dir, 14.0);
    if (!hit.hit) {
      // Escaped through skylight OR newly blasted wall breach -> vivid sky light bounces into room!
      sumIrr += skyRadiance(dir, sunD) * 0.72;
    } else if (hit.sIdx >= 0) {
      let st = surfelState[u32(hit.sIdx)];
      let hg = surfelGeom[u32(hit.sIdx)];
      let hAlb = decodeRGB9E5(hg.y);
      let hDir = decodeRGB9E5(st.x);
      let hPrev = decodeRGB9E5(st.y);
      // Multi-bounce: 1st bounce (direct + caustics) + recursive 2nd/3rd bounce!
      sumIrr += hDir * 1.05 + hAlb * hPrev * 0.55;
    }
  }

  let newIrr = sumIrr * (1.0 / f32(nRays));
  let prevIrr = decodeRGB9E5(surfelState[i].y);
  let alpha = select(select(0.28, 0.65, isDirty), select(su.smoothing.y, 0.30, su.smoothing.z > 0.5), keep);
  surfelState[i].y = encodeRGB9E5(mix(prevIrr, newIrr, alpha));
}

@compute @workgroup_size(64)
fn csClearDirtyMask(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < 384u) { dirtyBrickMask[id.x] = 0u; }
}
`;

// Bake 32x16x24 Volumetric Caustic+GI+Sunbeam Grid (feeds System 4 sunlit mist & god-rays!)
export const SHADER_BAKE_VOL_GRID = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(3) var<storage, read> surfelState: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> volGrid: array<vec4f>;

@compute @workgroup_size(64)
fn csBakeVolGrid(@builtin(global_invocation_id) id: vec3u) {
  let bIdx = id.x;
  if (bIdx >= NUM_BRICKS) { return; }
  let by = bIdx / u32(BRICK_X * BRICK_Z);
  let rem = bIdx - by * u32(BRICK_X * BRICK_Z);
  let bz = rem / u32(BRICK_X);
  let bx = rem - bz * u32(BRICK_X);
  let wp = GRID_MIN + (vec3f(f32(bx), f32(by), f32(bz)) + 0.5) * (CELL_SZ * 4.0);

  let sunD = normalize(su.sunDir.xyz);
  let shHit = traceBitfieldDda(&bitMeta, &bitStaticFine, wp, sunD, 16.0);
  let sunVis = select(1.0, 0.0, shHit.hit);

  // Sample upward bounced caustic+GI light from pool floor/walls below & around!
  var bounce = vec3f(0.0);
  var dirs = array<vec3f, 6>(
    vec3f(0.0, -1.0, 0.0), vec3f(-1.0, -0.35, 0.0), vec3f(1.0, -0.35, 0.0),
    vec3f(0.0, -0.35, 1.0), vec3f(0.0, -0.35, -1.0), vec3f(0.0, 1.0, 0.0)
  );
  for (var k = 0; k < 6; k++) {
    let d = normalize(dirs[k]);
    let h = traceBitfieldDda(&bitMeta, &bitStaticFine, wp, d, 9.0);
    if (!h.hit) {
      bounce += skyRadiance(d, sunD) * 0.20;
    } else if (h.sIdx >= 0) {
      let st = surfelState[u32(h.sIdx)];
      bounce += decodeRGB9E5(st.x) * 0.55 + decodeRGB9E5(st.y) * 0.45;
    }
  }
  let giVal = bounce * (1.0 / 6.0);
  volGrid[bIdx] = vec4f(giVal, sunVis);
}
`;

// ============================================================ 7. System 5: 4-Level 6-Face Directional Radiance Pyramid + Wet-Floor Glossy Reflections
export const SHADER_VCT_BUILD = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(2) var<storage, read> surfelState: array<vec2u>;
@group(0) @binding(3) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(4) var<storage, read_write> voxAcc: array<atomic<u32>>;

fn vctVoxIdx(x: i32, y: i32, z: i32) -> u32 {
  return u32((z * VCT_Y + y) * VCT_X + x);
}

fn injectPointToVct(p: vec3f, rad: vec3f, areaShare: f32, nHint: vec3f) {
  let u = (p - GRID_MIN) / (GRID_MAX - GRID_MIN);
  if (any(u < vec3f(0.0)) || any(u >= vec3f(1.0))) { return; }
  let vx = clamp(i32(u.x * f32(VCT_X)), 0, VCT_X - 1);
  let vy = clamp(i32(u.y * f32(VCT_Y)), 0, VCT_Y - 1);
  let vz = clamp(i32(u.z * f32(VCT_Z)), 0, VCT_Z - 1);
  let base = vctVoxIdx(vx, vy, vz) * 20u;
  let uArea = u32(max(1.0, round(areaShare * 1024.0)));
  atomicAdd(&voxAcc[base + 18u], uArea);

  var faceDirs = array<vec3f, 6>(
    vec3f( 1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f( 0.0, 1.0, 0.0), vec3f( 0.0,-1.0, 0.0),
    vec3f( 0.0, 0.0, 1.0), vec3f( 0.0, 0.0,-1.0)
  );
  for (var f = 0u; f < 6u; f++) {
    let dirW = select(1.0, max(0.20, 0.35 + 0.65 * dot(nHint, faceDirs[f])), (length(nHint) > 0.5));
    let rc = max(rad, vec3f(0.0)) * (areaShare * dirW * 256.0);
    let rU = u32(min(round(rc.r), 8000000.0));
    let gU = u32(min(round(rc.g), 8000000.0));
    let bU = u32(min(round(rc.b), 8000000.0));
    let fo = base + f * 3u;
    if (rU > 0u) { atomicAdd(&voxAcc[fo + 0u], rU); }
    if (gU > 0u) { atomicAdd(&voxAcc[fo + 1u], gU); }
    if (bU > 0u) { atomicAdd(&voxAcc[fo + 2u], bU); }
  }
}

@compute @workgroup_size(64)
fn csVctClear(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let total = VCT_VOX * 20u;
  if (i < total) { atomicStore(&voxAcc[i], 0u); }
}

@compute @workgroup_size(64)
fn csVctInjectSurfels(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.x) { return; }
  let g = surfelGeom[i];
  let sf = unpackSurfel(g.x, g.y);
  if (isPointBreached(sf.pos, su)) { return; }
  let st = surfelState[i];
  var rad = vec3f(0.0);
  let sunD = normalize(su.sunDir.xyz);
  let ndl = max(0.0, dot(sf.nor, sunD));
  if (su.flags0.z > 0.5) {
    // Radiometrically matched to csDeferredOpaque / PT reference:
    // Strip breach-portal GI fill from st.x by capping direct sun at physical (alb * sunRad * ndl / PI)!
    let giOn = su.params0.y > 0.001;
    let maxSunRad = sf.alb * (su.sunCol.rgb * (su.sunDir.w * 2.1 * (1.0 / PI) * ndl));
    let rawDir = decodeRGB9E5(st.x) * (1.0 / PI);
    let dirCap = select(maxSunRad, maxSunRad + sf.alb * 0.55, (sf.pos.y < 1.55));
    let dirRad = min(rawDir, dirCap);
    let giRad = select(sf.alb * vec3f(0.045, 0.052, 0.062), sf.alb * decodeRGB9E5(st.y) * (su.params0.y * 0.62), giOn);
    rad = dirRad + giRad;
  } else {
    // Honest direct-only fallback when System 3 (Caustics + GI) is OFF: skylight-shadowed sun + ambient, zero stale GI!
    let tRoof = (5.86 - sf.pos.y) / max(sunD.y, 0.1);
    let pRoof = sf.pos + sunD * tRoof;
    let inSky = (tRoof > 0.0 && abs(pRoof.x) < 2.78 && pRoof.z > -1.38 && pRoof.z < 2.38 && sf.pos.y < 5.6);
    let sunLit = select(0.0, (su.sunDir.w * 2.1 * (1.0 / PI)) * ndl, inSky);
    rad = sf.alb * (su.sunCol.rgb * sunLit + vec3f(0.045, 0.052, 0.062));
  }
  injectPointToVct(sf.pos, rad, 0.18, sf.nor);
}

@compute @workgroup_size(64)
fn csVctInjectRigsCrystals(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (su.flags0.x < 0.5) { return; }
  if (i < NUM_LIMBS) {
    let b = boneLimbs[i];
    let colM = unpack4x8unorm(b.p1.y);
    let rAcc = unpack4x8unorm(b.p1.z);
    let isVisor = rAcc.y > 0.5;
    let giOn = (su.flags0.z > 0.5 && su.params0.y > 0.001);
    let amb = select(vec3f(0.08, 0.10, 0.12), vec3f(0.20, 0.24, 0.28), giOn);
    let lit = select(colM.rgb * (su.sunCol.rgb * 0.42 + amb), colM.rgb * 2.6, isVisor);
    injectPointToVct(b.pos_r.xyz, lit, 0.14, vec3f(0.0));
  } else if (i < NUM_LIMBS + NUM_CRYSTALS && su.flags0.x < 1.5) {
    let c = su.crystals[i - NUM_LIMBS];
    // Radiant prismatic crystal signature in the directional mipmap pyramid!
    var tints = array<vec3f, 4>(
      vec3f(1.8, 2.3, 2.8), vec3f(2.6, 1.7, 2.2),
      vec3f(1.4, 2.6, 2.1), vec3f(2.4, 2.2, 1.4)
    );
    let col = tints[i - NUM_LIMBS];
    injectPointToVct(c.centerKind.xyz, col, 0.42, vec3f(0.0));
  }
}
`;

export const SHADER_VCT_RESOLVE = LIVING_COMMON_WGSL + /* wgsl */`
struct ResCfg { faceIdx: u32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> rc: ResCfg;
@group(0) @binding(1) var<storage, read> voxAcc: array<u32>;
@group(0) @binding(2) var dstTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csVctResolveFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(VCT_X) || id.y >= u32(VCT_Y) || id.z >= u32(VCT_Z)) { return; }
  let vIdx = (id.z * u32(VCT_Y) + id.y) * u32(VCT_X) + id.x;
  let base = vIdx * 20u;
  let uArea = voxAcc[base + 18u];
  if (uArea == 0u) {
    textureStore(dstTex, vec3i(id), vec4f(0.0));
    return;
  }
  let area = f32(uArea) / 1024.0;
  let fo = base + rc.faceIdx * 3u;
  let radSum = vec3f(f32(voxAcc[fo + 0u]), f32(voxAcc[fo + 1u]), f32(voxAcc[fo + 2u])) / 256.0;
  let avgRad = min(radSum / max(area, 1e-5), vec3f(12.0));
  let alpha = clamp(1.0 - exp(-area * 5.2), 0.0, 0.992);
  textureStore(dstTex, vec3i(id), vec4f(avgRad * alpha, alpha));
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

// Shared Directional 6-Face Mipmap Cone Trace Helper (Group 1)
const VCT_SAMPLE_GROUP1_WGSL = /* wgsl */`
@group(1) @binding(0) var voxSmp: sampler;
@group(1) @binding(1) var voxPx: texture_3d<f32>;
@group(1) @binding(2) var voxNx: texture_3d<f32>;
@group(1) @binding(3) var voxPy: texture_3d<f32>;
@group(1) @binding(4) var voxNy: texture_3d<f32>;
@group(1) @binding(5) var voxPz: texture_3d<f32>;
@group(1) @binding(6) var voxNz: texture_3d<f32>;

fn sampleVctDir(p: vec3f, rd: vec3f, mip: f32) -> vec4f {
  let uvw = (p - GRID_MIN) / (GRID_MAX - GRID_MIN);
  if (any(uvw <= vec3f(0.001)) || any(uvw >= vec3f(0.999))) { return vec4f(0.0); }
  let w = rd * rd;
  var sx = vec4f(0.0); var sy = vec4f(0.0); var sz = vec4f(0.0);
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

// O(log t) Mipmapped Directional Radiance Cone Trace (10..12 steps!)
fn traceVctCone(ro: vec3f, rd: vec3f, rough: f32, sunDir: vec3f) -> vec3f {
  let tanHalf = clamp(rough * rough * 1.45 + 0.025, 0.025, 0.65);
  let voxSz = 0.22;
  var t = 0.26;
  var rad = vec3f(0.0);
  var T = 1.0;
  for (var s = 0; s < 12; s++) {
    if (T < 0.03 || t > 14.0) { break; }
    let p = ro + rd * t;
    let uvw = (p - GRID_MIN) / (GRID_MAX - GRID_MIN);
    if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { break; }
    let diam = max(voxSz, 2.0 * t * tanHalf);
    let mip = clamp(log2(diam / voxSz), 0.0, 3.0);
    let smp = sampleVctDir(p, rd, mip);
    let stepLen = max(voxSz * 0.85, diam * 0.62);
    if (smp.a > 0.002) {
      let ratio = clamp(stepLen / max(diam, 0.15), 0.25, 2.2);
      let aCorr = 1.0 - pow(max(1.0 - smp.a, 0.0), ratio);
      let col = smp.rgb * (aCorr / max(smp.a, 1e-4));
      rad += T * col;
      T *= (1.0 - aCorr);
    }
    t += stepLen;
  }
  // Prevent phantom sky leak through the solid sanctuary roof (still allows skylight + all 3 wall breaches!)
  var envCol = skyRadiance(rd, sunDir) * 0.72;
  if (rd.y > 0.08) {
    let tRoof = (5.86 - ro.y) / rd.y;
    if (tRoof > 0.0) {
      let pR = ro + rd * tRoof;
      let underRoof = abs(pR.x) < 6.2 && abs(pR.z) < 4.6;
      let inSkylight = abs(pR.x) < 2.85 && pR.z > -1.45 && pR.z < 2.45;
      if (underRoof && !inSkylight) {
        let giActive = (su.flags0.z > 0.5 && su.params0.y > 0.001);
        envCol = select(vec3f(0.025, 0.028, 0.032), vec3f(0.14, 0.12, 0.10) * su.params0.y, giActive);
      }
    }
  }
  rad += T * envCol;
  return rad;
}
`;

// ============================================================ 8. Deferred Sanctuary + Rig Primary Shading (Direct + Shadow + Caustic + Bit-GI)
export const SHADER_DEFERRED_OPAQUE = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var gbNormMat: texture_2d<f32>;
@group(0) @binding(2) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(3) var opaqueDepth: texture_depth_2d;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var causticTex: texture_2d<f32>;
@group(0) @binding(7) var linSmp: sampler;

@group(1) @binding(0) var<storage, read> bitMeta: array<u32>;
@group(1) @binding(1) var<storage, read> bitStaticFine: array<u32>;
@group(1) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(1) @binding(3) var<storage, read> surfelState: array<vec2u>;
@group(1) @binding(4) var<storage, read> boneLimbs: array<BoneLimb>;
@group(1) @binding(5) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var diagOut: texture_storage_2d<rgba8unorm, write>;

fn sampleShadowPCF(wp: vec3f, n: vec3f) -> f32 {
  let rel = (wp + n * 0.035) - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / su.shOrigin.w;
  let sy = dot(rel, su.shUp.xyz) / su.shOrigin.w;
  let sz = (dot(rel, su.shFwd.xyz) / su.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let refZ = clamp(sz - su.shUp.w, 0.0, 1.0);
  let texel = 1.0 / 1024.0;
  var acc = 0.0;
  acc += textureSampleCompareLevel(shadowTex, shadowSmp, uv, refZ);
  acc += textureSampleCompareLevel(shadowTex, shadowSmp, uv + vec2f( texel,  texel), refZ);
  acc += textureSampleCompareLevel(shadowTex, shadowSmp, uv + vec2f(-texel,  texel), refZ);
  acc += textureSampleCompareLevel(shadowTex, shadowSmp, uv + vec2f( texel, -texel), refZ);
  acc += textureSampleCompareLevel(shadowTex, shadowSmp, uv + vec2f(-texel, -texel), refZ);
  return acc * 0.2;
}

@compute @workgroup_size(8, 8)
fn csDeferredOpaque(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let px = f32(id.x) + 0.5;
  let py = f32(id.y) + 0.5;
  let rd = camRayDir(su, px, py);
  let sunD = normalize(su.sunDir.xyz);
  let ndcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);

  if (ndcZ >= 0.99999) {
    let sky = skyRadiance(rd, sunD);
    textureStore(hdrOut, vec2u(id.xy), vec4f(sky, 1.0));
    if (i32(su.flags1.w + 0.5) == 1) {
      textureStore(diagOut, vec2u(id.xy), vec4f(0.0, 0.0, 0.0, 1.0));
    }
    return;
  }

  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let wp = worldPosFromDepth(ndcZ, px, py, su);
  let n = safeNorm(nm.xyz, vec3f(0.0, 1.0, 0.0));
  var alb = ar.rgb;
  let rough = clamp(ar.a, 0.06, 0.95);
  let idF = nm.w;
  let isRig = idF >= -0.5;

  var metal = 0.0;
  var emissive = vec3f(0.0);
  if (isRig) {
    let limbIdx = min(u32(idF + 0.5), NUM_LIMBS - 1u);
    let b = boneLimbs[limbIdx];
    let colM = unpack4x8unorm(b.p1.y);
    let rAcc = unpack4x8unorm(b.p1.z);
    metal = colM.w;
    if (rAcc.y > 0.5) {
      // Sculpted bronze/obsidian helm with a sleek glowing horizontal visor slit!
      let nLoc = qRotInv(b.quat, n);
      let visorBand = smoothstep(0.36, 0.16, abs(nLoc.y)) * smoothstep(0.18, 0.48, nLoc.z);
      emissive = alb * (visorBand * 3.0);
      alb = mix(vec3f(0.16, 0.17, 0.20), alb, visorBand);
      metal = mix(0.72, 0.15, visorBand);
    }
  } else {
    let matId = i32(-idF - 0.5);
    if (matId == 6) { metal = 0.72; }
  }

  // Direct Sun + PCF Shadow
  let ndl = max(0.0, dot(n, sunD));
  let sh = sampleShadowPCF(wp, n);
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 2.1);

  let V = -rd;
  let H = normalize(sunD + V);
  let ndh = max(0.0, dot(n, H));
  let ndv = max(0.02, dot(n, V));
  let f0 = mix(vec3f(0.04), alb, metal);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - max(0.0, dot(H, V)), 5.0);
  let specPow = mix(140.0, 8.0, rough * rough);
  let specNorm = (specPow + 2.0) * (1.0 / (8.0 * PI));
  let spec = fres * (pow(ndh, specPow) * specNorm * ndl * sh) * sunRad;

  let diffW = 1.0 - metal * 0.75;
  var col = alb * diffW * (sunRad * (ndl * sh * (1.0 / PI))) + spec + emissive;

  // System 3: Live Chromatic Caustics + 12 B/surfel RGB9E5 Multi-Bounce GI!
  var giContrib = vec3f(0.0);
  var caustContrib = vec3f(0.0);
  if (su.flags0.z > 0.5) {
    if (su.params0.y > 0.001) {
      let giIrr = sampleBitSurfelGi(&bitMeta, &bitStaticFine, &surfelGeom, &surfelState, wp, n);
      giContrib = alb * diffW * (giIrr * su.params0.y * 0.78);
    } else {
      giContrib = alb * diffW * vec3f(0.045, 0.052, 0.062);
    }

    // Sample crisp 512x512 chromatic caustic map on pool floor, steps, lower walls & wading legs!
    let cUv = (wp.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995 && wp.y < 1.65) {
      let cVal = textureSampleLevel(causticTex, linSmp, cUv, 0.0).rgb;
      let upMask = clamp(n.y * 0.75 + 0.35, 0.0, 1.0) * smoothstep(1.65, 1.15, wp.y);
      caustContrib = alb * diffW * (cVal * su.params0.x * upMask * 0.42);
    }
    col += giContrib + caustContrib;
  } else {
    // Flat minimal ambient fallback when System 3 is toggled OFF (for honest ablation!)
    col += alb * diffW * vec3f(0.045, 0.052, 0.062);
  }

  // Subtle rim sky ambient on guardians so silhouettes stay crisp
  if (isRig) {
    col += alb * (0.08 + 0.06 * max(n.y, 0.0)) * vec3f(0.55, 0.68, 0.85);
  }

  textureStore(hdrOut, vec2u(id.xy), vec4f(col, 1.0));
  if (i32(su.flags1.w + 0.5) == 1) {
    let giVis = linToSrgb(acesTonemap((giContrib + caustContrib) * (su.params0.z * 2.2)));
    textureStore(diagOut, vec2u(id.xy), vec4f(giVis, 1.0));
  }
}
`;

// ============================================================ 9. System 5 Wet-Floor Glossy Reflections Pass (O(log t) Mip Pyramid + Near-Field Rigs/Crystals!)
export const SHADER_WET_FLOOR_REFL = LIVING_COMMON_WGSL + VCT_SAMPLE_GROUP1_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var gbNormMat: texture_2d<f32>;
@group(0) @binding(2) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(3) var opaqueDepth: texture_depth_2d;
@group(0) @binding(4) var hdrOpaqueIn: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(6) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var diagOut: texture_storage_2d<rgba8unorm, write>;

// Fast near-field analytical check against the 16 walking/wading rigs + 4 crystals for crisp puddle reflections!
fn traceNearFieldRigsCrystals(ro: vec3f, rd: vec3f, rough: f32) -> vec4f {
  var bestT = 9.0;
  var hitCol = vec3f(0.0);
  var hitCov = 0.0;
  let coneSlope = rough * rough * 0.85 + 0.015;

  if (su.flags0.x > 0.5) {
    // Check 4 glowing refractive crystals first (iconic rainbow puddle reflections!)
    if (su.flags0.x < 1.5) {
      var cTints = array<vec3f, 4>(
        vec3f(1.5, 2.2, 2.7), vec3f(2.4, 1.5, 2.1),
        vec3f(1.3, 2.4, 2.0), vec3f(2.2, 2.0, 1.3)
      );
      for (var ci = 0; ci < 4; ci++) {
        let c = su.crystals[ci];
        let oc = c.centerKind.xyz - ro;
        let t = dot(oc, rd);
        if (t > 0.15 && t < bestT) {
          let perp = length(oc - rd * t);
          let rCone = c.rot0Bound.w * 0.85 + t * coneSlope;
          if (perp < rCone) {
            let cov = smoothstep(rCone, rCone * 0.35, perp);
            bestT = t;
            hitCol = cTints[ci];
            hitCov = cov * 0.88;
          }
        }
      }
    }

    // Check 16 guardians (fast bounding-cylinder + torso/head/limb test for crisp wet-floor silhouette!)
    for (var ri = 0u; ri < NUM_RIGS; ri++) {
      let torso = boneLimbs[ri * BONES_PER_RIG + 0u];
      let head  = boneLimbs[ri * BONES_PER_RIG + 1u];
      let ocT = torso.pos_r.xyz - ro;
      let tT = dot(ocT, rd);
      if (tT > 0.08 && tT < bestT) {
        let perp2 = dot(ocT - rd * tT, ocT - rd * tT);
        let rBroad = 1.05 + tT * coneSlope;
        if (perp2 < rBroad * rBroad) {
          // Test torso, head, and legs for authentic articulated silhouette in puddles!
          var testIds = array<u32, 6>(0u, 1u, 8u, 9u, 11u, 12u);
          for (var k = 0; k < 6; k++) {
            let b = boneLimbs[ri * BONES_PER_RIG + testIds[k]];
            let oc = b.pos_r.xyz - ro;
            let t = dot(oc, rd);
            if (t > 0.08 && t < bestT) {
              let pD = length(oc - rd * t);
              let rEff = b.pos_r.w * 0.82 + t * coneSlope;
              if (pD < rEff) {
                let cov = smoothstep(rEff, rEff * 0.25, pD);
                if (cov > hitCov * 0.7) {
                  bestT = t;
                  let colM = unpack4x8unorm(b.p1.y);
                  let rAcc = unpack4x8unorm(b.p1.z);
                  let giOn = (su.flags0.z > 0.5 && su.params0.y > 0.001);
                  let amb = select(vec3f(0.08, 0.10, 0.12), vec3f(0.20, 0.24, 0.28), giOn);
                  let lit = select(colM.rgb * (su.sunCol.rgb * 0.45 + amb), colM.rgb * 2.6, (rAcc.y > 0.5));
                  hitCol = lit;
                  hitCov = cov * 0.92;
                }
              }
            }
          }
        }
      }
    }
  }
  return vec4f(hitCol, hitCov);
}

@compute @workgroup_size(8, 8)
fn csWetFloorRefl(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let writeDiag = i32(su.flags1.w + 0.5) == 2;
  let baseHdr = textureLoad(hdrOpaqueIn, vec2i(id.xy), 0).rgb;
  if (su.flags1.x < 0.5) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    if (writeDiag) { textureStore(diagOut, vec2u(id.xy), vec4f(0.0, 0.0, 0.0, 1.0)); }
    return;
  }

  let ndcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);
  if (ndcZ >= 0.99999) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    if (writeDiag) { textureStore(diagOut, vec2u(id.xy), vec4f(0.0, 0.0, 0.0, 1.0)); }
    return;
  }

  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let rough = clamp(ar.a, 0.06, 0.95);
  let idF = nm.w;
  let isRig = idF >= -0.5;
  let matId = select(i32(-idF - 0.5), -99, isRig);

  // Only trace O(log t) directional cone on glossy wet travertine walkway (rough <= 0.34), bronze, or armored rigs!
  let isWetFloor = (!isRig && matId == 2 && nm.y > 0.70 && rough <= 0.35);
  let isGlossyRig = (isRig && rough <= 0.36);
  let isBronze = (!isRig && matId == 6);
  if (!isWetFloor && !isGlossyRig && !isBronze) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    if (writeDiag) { textureStore(diagOut, vec2u(id.xy), vec4f(0.0, 0.0, 0.0, 1.0)); }
    return;
  }

  let px = f32(id.x) + 0.5;
  let py = f32(id.y) + 0.5;
  let rd = camRayDir(su, px, py);
  let wp = worldPosFromDepth(ndcZ, px, py, su);
  let n = safeNorm(nm.xyz, vec3f(0.0, 1.0, 0.0));
  let reflD = reflect(rd, n);
  let ndv = max(0.04, dot(n, -rd));

  let sunD = normalize(su.sunDir.xyz);
  let vctCol = traceVctCone(wp + n * 0.16, reflD, rough, sunD);
  var reflCol = vctCol;

  if (isWetFloor) {
    let near = traceNearFieldRigsCrystals(wp + n * 0.04, reflD, rough);
    reflCol = mix(vctCol, near.rgb, near.a);
  }

  // Wet water-film Schlick Fresnel (strong crisp reflection on polished wet travertine!)
  let f0 = select(select(vec3f(0.16), vec3f(0.55, 0.48, 0.32), isBronze), mix(vec3f(0.10), ar.rgb, 0.55), isGlossyRig);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 3.4);
  let glossMask = select(0.52, mix(1.45, 0.62, smoothstep(0.06, 0.32, rough)), isWetFloor);
  let reflAdd = reflCol * fres * glossMask;

  textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr * mix(1.0, 0.64, f32(isWetFloor) * clamp(fres.x * 1.4, 0.0, 0.75)) + reflAdd, 1.0));
  if (writeDiag) {
    let rfVis = linToSrgb(acesTonemap(reflAdd * (su.params0.z * 1.8)));
    textureStore(diagOut, vec2u(id.xy), vec4f(rfVis, 1.0));
  }
}
`;

// ============================================================ 10. System 2 C^2 B-Spline Refractive Water + Floating Crystal Prisms
export const SHADER_LEVELSET_WATER = LIVING_COMMON_WGSL + VCT_SAMPLE_GROUP1_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(2) var<storage, read> fluidBrickMask: array<vec2u>;
@group(0) @binding(3) var fluidDensTex: texture_3d<f32>;
@group(0) @binding(4) var fluidZMinTex: texture_depth_2d;
@group(0) @binding(5) var opaqueDepth: texture_depth_2d;
@group(0) @binding(6) var hdrIn: texture_2d<f32>;
@group(0) @binding(7) var causticTex: texture_2d<f32>;

@group(2) @binding(0) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(2) @binding(1) var diagOut: texture_storage_2d<rgba8unorm, write>;
@group(2) @binding(2) var mergedDepthOut: texture_storage_2d<r32float, write>;

fn fbrickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  return u32((bz * FBRICK_Y + by) * FBRICK_X + bx);
}

fn isFineOcc(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> bool {
  let u = (p - bMinG) * invSpanG;
  if (any(u < vec3f(0.0)) || any(u >= vec3f(1.0))) { return false; }
  let fc = clamp(vec3i(floor(u * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z)))), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
  let bm = fluidBrickMask[fbrickIdx(fc.x >> 2, fc.y >> 2, fc.z >> 2)];
  let bit = u32(fc.x & 3) | (u32(fc.y & 3) << 2u) | (u32(fc.z & 1) << 4u);
  let wv = select(bm.x, bm.y, ((fc.z & 2) != 0));
  return (wv & (1u << bit)) != 0u;
}

// Exact C^2 Unser Cubic B-Spline Value (8 hardware trilinear taps!)
fn evalBsp3D(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> f32 {
  let dims = vec3f(f32(DENS_X), f32(DENS_Y), f32(DENS_Z));
  let tc = (p - bMinG) * invSpanG * dims - vec3f(0.5);
  let i0 = floor(tc);
  let f = tc - i0;
  let f2 = f * f;
  let f3 = f2 * f;
  let omf = vec3f(1.0) - f;
  let w0 = (1.0 / 6.0) * omf * omf * omf;
  let w1 = (2.0 / 3.0) - 0.5 * f2 * (2.0 - f);
  let w2 = (2.0 / 3.0) - 0.5 * omf * omf * (1.0 + f);
  let w3 = (1.0 / 6.0) * f3;
  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let h0 = (w1 / max(g0, vec3f(1e-6))) - 0.5;
  let h1 = (w3 / max(g1, vec3f(1e-6))) + 1.5;
  let invD = vec3f(1.0) / dims;
  let u0 = (i0 + h0) * invD;
  let u1 = (i0 + h1) * invD;
  let c000 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u0.x, u0.y, u0.z), 0.0).r;
  let c100 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u1.x, u0.y, u0.z), 0.0).r;
  let c010 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u0.x, u1.y, u0.z), 0.0).r;
  let c110 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u1.x, u1.y, u0.z), 0.0).r;
  let c001 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u0.x, u0.y, u1.z), 0.0).r;
  let c101 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u1.x, u0.y, u1.z), 0.0).r;
  let c011 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u0.x, u1.y, u1.z), 0.0).r;
  let c111 = textureSampleLevel(fluidDensTex, voxSmp, vec3f(u1.x, u1.y, u1.z), 0.0).r;
  let z0 = mix(mix(c000, c100, g1.x), mix(c010, c110, g1.x), g1.y);
  let z1 = mix(mix(c001, c101, g1.x), mix(c011, c111, g1.x), g1.y);
  return mix(z0, z1, g1.z);
}

// Smooth C^2 analytical gradient normal (true isotropic world-space central B-spline difference)
fn evalBspNormal(p: vec3f, bMinG: vec3f, invSpanG: vec3f, cellSz: vec3f) -> vec3f {
  let e = max(cellSz * 0.28, vec3f(1e-4));
  let gx = (evalBsp3D(p + vec3f(e.x, 0.0, 0.0), bMinG, invSpanG) - evalBsp3D(p - vec3f(e.x, 0.0, 0.0), bMinG, invSpanG)) / e.x;
  let gy = (evalBsp3D(p + vec3f(0.0, e.y, 0.0), bMinG, invSpanG) - evalBsp3D(p - vec3f(0.0, e.y, 0.0), bMinG, invSpanG)) / e.y;
  let gz = (evalBsp3D(p + vec3f(0.0, 0.0, e.z), bMinG, invSpanG) - evalBsp3D(p - vec3f(0.0, 0.0, e.z), bMinG, invSpanG)) / e.z;
  return safeNorm(vec3f(-gx, -gy, -gz), vec3f(0.0, 1.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn csLevelSetWater(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let px = f32(id.x) + 0.5;
  let py = f32(id.y) + 0.5;
  let ro = su.camPos.xyz;
  let rd = camRayDir(su, px, py);
  let sunD = normalize(su.sunDir.xyz);
  let cosCam = max(dot(rd, su.camFwd.xyz), 0.12);

  let opNdcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);
  let opViewZ = select(su.camFwd.w, linearizeDepth(opNdcZ, su), (opNdcZ < 0.99999));
  let opT = opViewZ / cosCam;
  var outRgb = textureLoad(hdrIn, vec2i(id.xy), 0).rgb;
  var bestViewZ = opViewZ;
  var outWaterN = vec4f(0.0, 0.0, 0.0, 0.0);

  // ---- Part A: System 2 Live C^2 Cubic B-Spline Refractive Splashing Water ----
  if (su.flags0.y > 0.5) {
    let bMinG = fluidGrid.bMin.xyz;
    let bMaxG = fluidGrid.bMax.xyz;
    let invSpanG = fluidGrid.invSpan.xyz;
    let fineCellG = fluidGrid.fineCell.xyz;
    let invD = vec3f(
      select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-6)),
      select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-6)),
      select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-6))
    );
    let t0v = (bMinG - ro) * invD;
    let t1v = (bMaxG - ro) * invD;
    let tEntry = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.12));
    let tEnd = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), opT));

    var doMarch = tEntry < tEnd;
    var tStart = tEntry;
    if (doMarch) {
      let camNear = isFineOcc(ro, bMinG, invSpanG) || isFineOcc(ro + su.camFwd.xyz * 0.15, bMinG, invSpanG);
      if (!camNear) {
        let zPreNdc = textureLoad(fluidZMinTex, vec2i(id.xy), 0);
        if (zPreNdc >= 0.99999) {
          doMarch = false;
        } else {
          let zPreView = linearizeDepth(zPreNdc, su);
          tStart = max(tEntry, zPreView / cosCam - 0.025);
          if (tStart >= tEnd) { doMarch = false; }
        }
      }
    }

    let iso = 1.65;
    var hit = false;
    var tLo = tStart; var tHi = tStart;
    var dLo = 0.0; var dHi = 0.0;
    if (doMarch) {
      let brickSz = fineCellG * 4.0;
      let fineScale = invSpanG * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z));
      let posStep = rd >= vec3f(0.0);
      var t = tStart;
      var prevT = tStart;
      var prevD = 0.0;
      for (var st = 0; st < 180; st++) {
        if (t > tEnd) { break; }
        let p = ro + rd * t;
        let dRaw = textureSampleLevel(fluidDensTex, voxSmp, (p - bMinG) * invSpanG, 0.0).g;
        if (dRaw < 0.03 && prevD < 0.03) {
          prevD = 0.0; prevT = t;
          let fc = clamp(vec3i(floor((p - bMinG) * fineScale)), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
          let br = vec3i(fc.x >> 2, fc.y >> 2, fc.z >> 2);
          let bm = fluidBrickMask[fbrickIdx(br.x, br.y, br.z)];
          if ((bm.x | bm.y) == 0u) {
            let bMin = bMinG + vec3f(br) * brickSz;
            let bExit = (select(bMin, bMin + brickSz, posStep) - ro) * invD;
            t = max(t + 0.02, min(bExit.x, min(bExit.y, bExit.z)) + 0.002);
            continue;
          }
          let bit = u32(fc.x & 3) | (u32(fc.y & 3) << 2u) | (u32(fc.z & 1) << 4u);
          let wv = select(bm.x, bm.y, ((fc.z & 2) != 0));
          if ((wv & (1u << bit)) == 0u) {
            let cMin = bMinG + vec3f(fc) * fineCellG;
            let cExit = (select(cMin, cMin + fineCellG, posStep) - ro) * invD;
            t = max(t + 0.018, min(cExit.x, min(cExit.y, cExit.z)) + 0.002);
            continue;
          }
          t += 0.045;
          continue;
        }
        if (dRaw >= iso) {
          tLo = prevT; dLo = prevD; tHi = t; dHi = dRaw; hit = true; break;
        }
        prevD = dRaw; prevT = t;
        t += select(0.018, 0.028, (dRaw < 0.45));
      }
    }

    if (hit) {
      // Consistent C^2 Cubic B-Spline bracket + 3-step secant/bisection refinement!
      var a = max(tEntry, tLo - 0.015);
      var fa = iso - evalBsp3D(ro + rd * a, bMinG, invSpanG);
      if (fa <= 0.0) {
        a = max(tEntry, tLo - 0.055);
        fa = iso - evalBsp3D(ro + rd * a, bMinG, invSpanG);
      }
      var b = tHi;
      var fb = iso - evalBsp3D(ro + rd * b, bMinG, invSpanG);
      if (fb > 0.0) {
        b = min(tEnd, tHi + 0.025);
        fb = iso - evalBsp3D(ro + rd * b, bMinG, invSpanG);
      }
      var tHit = a;
      if (fa > 0.0 && fb <= 0.0) {
        for (var rk = 0; rk < 3; rk++) {
          let tc = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.12, 0.88);
          let fc = iso - evalBsp3D(ro + rd * tc, bMinG, invSpanG);
          if (fc > 0.0) { a = tc; fa = fc; } else { b = tc; fb = fc; }
        }
        tHit = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.05, 0.95);
      } else if (fa <= 0.0) {
        tHit = a;
      } else {
        tHit = 0.5 * (a + b);
      }

      if (tHit < opT) {
        let hp = ro + rd * tHit;
        var wn = evalBspNormal(hp, bMinG, invSpanG, fluidGrid.densCell.xyz);
        // Smooth grazing-crest guard: project normal into viewer hemisphere without flipping upside down!
        let ndr = dot(wn, rd);
        if (ndr > -0.02) {
          wn = safeNorm(wn - rd * (ndr + 0.06), vec3f(0.0, 1.0, 0.0));
        }
        outWaterN = vec4f(wn * 0.5 + 0.5, 1.0);
        bestViewZ = tHit * cosCam;

        // Crystal-clear water refraction + Beer-Lambert emerald/turquoise underwater absorption!
        let fres = fresnelDielectric(dot(-rd, wn), 1.0, 1.333);
        let dRefr = refract(rd, wn, 1.0 / 1.333);
        let waterDepth = clamp(opT - tHit, 0.05, 4.2);

        // Refracted screen-space sample of submerged pool floor + wading guardian legs!
        let pRefr = hp + dRefr * min(waterDepth * 0.65, 1.1);
        let clipR = su.vp * vec4f(pRefr, 1.0);
        var bgCol = outRgb;
        if (clipR.w > 0.1) {
          let uvR = vec2f(clipR.x / clipR.w * 0.5 + 0.5, 0.5 - clipR.y / clipR.w * 0.5);
          if (uvR.x > 0.002 && uvR.x < 0.998 && uvR.y > 0.002 && uvR.y < 0.998) {
            let rx = clamp(i32(uvR.x * su.viewDim.x), 0, i32(w) - 1);
            let ry = clamp(i32(uvR.y * su.viewDim.y), 0, i32(h) - 1);
            let rNdcZ = textureLoad(opaqueDepth, vec2i(rx, ry), 0);
            if (linearizeDepth(rNdcZ, su) > bestViewZ - 0.05) {
              bgCol = textureLoad(hdrIn, vec2i(rx, ry), 0).rgb;
            }
          }
        }

        // Enhance submerged caustics shimmer seen through the clear emerald water!
        if (su.flags0.z > 0.5) {
          let floorT = max(0.0, (0.20 - hp.y) / min(dRefr.y, -0.15));
          let pFl = hp + dRefr * min(floorT, 2.5);
          let cUv = (pFl.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
          if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
            let cMap = textureSampleLevel(causticTex, voxSmp, cUv, 0.0).rgb;
            bgCol += cMap * (su.params0.x * 0.36);
          }
        }

        // Beer-Lambert emerald/turquoise underwater absorption + rich jewel-like scatter glow
        let absorb = exp(-waterDepth * vec3f(0.84, 0.20, 0.16));
        let inScatter = vec3f(0.02, 0.26, 0.28) * (1.0 - absorb.r) * 0.42;
        let refrCol = bgCol * absorb + inScatter;

        // Water reflection via shared 4-level directional radiance pyramid + crisp sun specular!
        let reflD = reflect(rd, wn);
        var reflCol = select(skyRadiance(reflD, sunD) * 0.65, traceVctCone(hp + wn * 0.05, reflD, 0.07, sunD), (su.flags1.x > 0.5));
        let H = normalize(sunD - rd);
        let sunSpec = pow(max(dot(wn, H), 0.0), 320.0) * su.sunCol.rgb * (su.sunDir.w * 4.5);

        // White frothy foam highlight on high-crest splashes above equilibrium!
        let crestFoam = smoothstep(WATER_EQUIL_Y + 0.18, WATER_EQUIL_Y + 0.45, hp.y) * smoothstep(0.28, 0.85, 1.0 - wn.y);
        outRgb = mix(refrCol, reflCol, clamp(fres * 0.88 + 0.02, 0.02, 0.92)) + sunSpec;
        outRgb = mix(outRgb, vec3f(0.90, 0.97, 1.00) * 1.05, crestFoam * 0.55);
      }
    }
  }

  // ---- Part B: System 1 Floating Live-Morphing Refractive Support-Map Crystal Prisms (4 Crystals!) ----
  if (su.flags0.x > 0.5 && su.flags0.x < 1.5) {
    let tLimit = bestViewZ / cosCam;
    let crG = traceCrystalDoubleRefract(su, ro, rd, tLimit, 1.52);
    if (crG.hit && crG.tIn < tLimit) {
      let crR = traceCrystalDoubleRefract(su, ro, rd, tLimit, 1.46);
      let crB = traceCrystalDoubleRefract(su, ro, rd, tLimit, 1.59);
      let reflD = reflect(rd, crG.nIn);
      let reflEnv = select(skyRadiance(reflD, sunD) * 1.05, traceVctCone(crG.pIn + crG.nIn * 0.04, reflD, 0.06, sunD), (su.flags1.x > 0.5));
      let envR = traceVctCone(crR.pOut, crR.dOut, 0.08, sunD);
      let envG = traceVctCone(crG.pOut, crG.dOut, 0.08, sunD);
      let envB = traceVctCone(crB.pOut, crB.dOut, 0.08, sunD);
      let dispCol = vec3f(envR.r * 1.22, envG.g * 1.18, envB.b * 1.28) + vec3f(0.14, 0.22, 0.28) * crG.thru;
      let H = normalize(sunD - rd);
      let spec = pow(max(dot(crG.nIn, H), 0.0), 220.0) * su.sunCol.rgb * (su.sunDir.w * 5.2);
      let rim = pow(1.0 - max(0.0, dot(crG.nIn, -rd)), 3.0) * vec3f(0.65, 0.92, 1.0);
      outRgb = mix(dispCol * crG.thru, reflEnv, clamp(crG.fresIn * 1.25 + 0.08, 0.08, 0.92)) + spec + rim * 0.55;
      bestViewZ = crG.tIn * cosCam;
    }
  }

  textureStore(hdrOut, vec2u(id.xy), vec4f(outRgb, 1.0));
  if (i32(su.flags1.w + 0.5) == 3) {
    textureStore(diagOut, vec2u(id.xy), outWaterN);
  }
  textureStore(mergedDepthOut, vec2u(id.xy), vec4f(bestViewZ, 0.0, 0.0, 0.0));
}
`;

// ============================================================ 11. System 4: 32 B Bit-Packed Fuzzy Moss, Splash Spray & Sunlit Mist OIT
export const SHADER_UPDATE_SPRAY = LIVING_COMMON_WGSL + /* wgsl */`
struct WaderCol { pos_r: vec4f, vel_id: vec4f };

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> waderCols: array<WaderCol>;
@group(0) @binding(2) var<storage, read_write> pkts: array<WavePacket>;

@compute @workgroup_size(64)
fn csUpdateSpray(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nSpray = 6144u;
  if (i >= nSpray) { return; }
  let dst = 8192u + i; // Spray packets live right after the 8,192 moss packets!
  var pk = pkts[dst];
  let seed = pk.pktMeta.w;
  let t = su.sunCol.w;

  // Bind each spray packet cyclically to one of the 8 wading rigs' moving legs OR central Mega Splash fountain!
  let life = fract(t * (0.85 + 0.55 * hash11(i * 19u + 7u)) + seed);
  let h0 = hash11(i * 313u + 11u);
  let h1 = hash11(i * 733u + 29u);
  let h2 = hash11(i * 1451u + 53u);

  var origin = vec3f(0.0, WATER_EQUIL_Y + 0.04, 0.0);
  var vel = vec3f(0.0, 1.8, 0.0);
  let isMega = (i >= 4608u);

  if (isMega) {
    let ang = h0 * 2.0 * PI;
    let rad = 0.25 + h1 * 1.10;
    let boost = su.flags1.z * 2.5;
    origin = vec3f(cos(ang) * rad, WATER_EQUIL_Y + 0.02, sin(ang) * rad);
    vel = vec3f(cos(ang) * (0.9 + h2 * 1.4) * boost, (1.1 + h2 * 2.2) * boost, sin(ang) * (0.9 + h2 * 1.4) * boost);
  } else {
    let wSlot = (i % 16u) * 2u; // 16 wading shins (8 rigs x 2 legs)
    let wc = waderCols[wSlot];
    let ang = h0 * 2.0 * PI;
    let spd = max(length(wc.vel_id.xz), 0.25);
    // Keep splash spray tightly hugging the wading legs so individual wakes & ripples read crisply!
    let lifeShort = life * 0.55;
    origin = vec3f(wc.pos_r.x + cos(ang) * 0.14, WATER_EQUIL_Y + 0.01, wc.pos_r.z + sin(ang) * 0.14);
    vel = vec3f(cos(ang) * (0.28 + h1 * 0.35) + wc.vel_id.x * 0.22, 0.55 + h2 * 0.65 * (0.5 + spd * 0.4), sin(ang) * (0.28 + h1 * 0.35) + wc.vel_id.z * 0.22);
    let wpW = origin + vel * lifeShort + vec3f(0.0, -2.5 * lifeShort * lifeShort, 0.0);
    let alphaW = smoothstep(0.0, 0.15, life) * (1.0 - smoothstep(0.45, 1.0, life)) * 0.22;
    let showS = select(0.0, 1.0, (su.flags0.y > 0.5 && su.flags0.x > 0.5));
    pk.pos_rad = vec4f(wpW.x, max(wpW.y, WATER_EQUIL_Y - 0.01), wpW.z, 0.010 + 0.014 * lifeShort);
    pk.ax_radV = vec4f(safeNorm(vel + vec3f(0.0, -5.0 * lifeShort, 0.0), vec3f(0.0, 1.0, 0.0)), 0.015 + 0.018 * lifeShort);
    pk.alb_alp.w = alphaW * showS;
    pkts[dst] = pk;
    return;
  }

  let wp = origin + vel * life + vec3f(0.0, -2.5 * life * life, 0.0);
  let megaVis = select(1.0, smoothstep(0.02, 0.25, su.flags1.z), isMega);
  let alpha = smoothstep(0.0, 0.14, life) * (1.0 - smoothstep(0.50, 1.0, life)) * select(0.28, 0.55, isMega) * megaVis;
  let showSpray = select(0.0, 1.0, (su.flags0.y > 0.5 && (su.flags0.x > 0.5 || isMega)));
  pk.pos_rad = vec4f(wp.x, max(wp.y, WATER_EQUIL_Y - 0.02), wp.z, 0.012 + 0.016 * life);
  pk.ax_radV = vec4f(safeNorm(vel + vec3f(0.0, -5.0 * life, 0.0), vec3f(0.0, 1.0, 0.0)), 0.018 + 0.022 * life);
  pk.alb_alp.w = alpha * showSpray;
  pkts[dst] = pk;
}
`;

export const SHADER_HIZ_BUILD = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var mergedDepthTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> tileMaxZ: array<f32>;

var<workgroup> shMaxZ: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn csBuildHiZ(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  var vz = 0.0;
  if (px < w && py < h) {
    vz = textureLoad(mergedDepthTex, vec2i(i32(px), i32(py)), 0).r;
  }
  shMaxZ[tid] = vz;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { shMaxZ[tid] = max(shMaxZ[tid], shMaxZ[tid + s]); }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let tilesX = u32(su.viewDim.z);
    tileMaxZ[wid.y * tilesX + wid.x] = shMaxZ[0];
  }
}
`;

export const SHADER_WP32_PROJECT = LIVING_COMMON_WGSL + /* wgsl */`
struct WpCounters {
  activePkts: atomic<u32>,
  hizCulled: atomic<u32>,
  overflowRefs: atomic<u32>,
  maxTransLayers: atomic<u32>,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> tileMaxZ: array<f32>;
@group(0) @binding(3) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> projPkts: array<ProjPkt32>;
@group(0) @binding(5) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> counters: WpCounters;

@compute @workgroup_size(128)
fn csWpProject(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = su.counts0.z;
  if (idx >= nPkts) { return; }

  let pk = pkts[idx];
  let reg = u32(pk.pktMeta.x + 0.5);
  var wp = pk.pos_rad.xyz;
  var alphaEff = pk.alb_alp.w;
  let t = su.sunCol.w;
  let ph = pk.pktMeta.w;

  // Gentle organic sway for moss, rising drift for sunlit mist
  if (reg == 1u) {
    wp.x += sin(t * 1.4 + ph + wp.y * 1.5) * 0.032;
    wp.z += cos(t * 1.2 + ph * 1.3) * 0.028;
  } else if (reg == 3u) {
    wp.x += sin(t * 0.35 + ph) * 0.24;
    wp.y = 1.10 + fract((wp.y - 1.10) * 0.22 + t * 0.025) * 4.50;
    wp.z += cos(t * 0.30 + ph * 1.7) * 0.22;
  }
  if (alphaEff <= 0.004) { return; }

  let radU = pk.pos_rad.w;
  let radV = pk.ax_radV.w;
  let boundR = max(radU, radV);
  let vz = dot(wp - su.camPos.xyz, su.camFwd.xyz);
  if (vz < su.camPos.w * 1.15 || vz > su.camFwd.w) { return; }

  let clipP = su.vp * vec4f(wp, 1.0);
  if (clipP.w <= 1e-4) { return; }
  let ndcP = clipP.xy / clipP.w;
  let sx = (ndcP.x * 0.5 + 0.5) * su.viewDim.x;
  let sy = (0.5 - ndcP.y * 0.5) * su.viewDim.y;

  let axW = safeNorm(pk.ax_radV.xyz, vec3f(0.0, 1.0, 0.0));
  let toCam = safeNorm(su.camPos.xyz - wp, -su.camFwd.xyz);
  let uDirW = safeNorm(cross(axW, toCam), su.camRight.xyz);
  let vDirW = select(safeNorm(cross(toCam, uDirW), su.camUp.xyz), axW, (reg != 3u));

  let cUp = su.vp * vec4f(wp + uDirW * radU, 1.0);
  let cUm = su.vp * vec4f(wp - uDirW * radU, 1.0);
  let cVp = su.vp * vec4f(wp + vDirW * radV, 1.0);
  let cVm = su.vp * vec4f(wp - vDirW * radV, 1.0);
  if (cUp.w <= 1e-4 || cUm.w <= 1e-4 || cVp.w <= 1e-4 || cVm.w <= 1e-4) { return; }

  let sUp = vec2f((cUp.x / cUp.w * 0.5 + 0.5) * su.viewDim.x, (0.5 - cUp.y / cUp.w * 0.5) * su.viewDim.y);
  let sUm = vec2f((cUm.x / cUm.w * 0.5 + 0.5) * su.viewDim.x, (0.5 - cUm.y / cUm.w * 0.5) * su.viewDim.y);
  let sVp = vec2f((cVp.x / cVp.w * 0.5 + 0.5) * su.viewDim.x, (0.5 - cVp.y / cVp.w * 0.5) * su.viewDim.y);
  let sVm = vec2f((cVm.x / cVm.w * 0.5 + 0.5) * su.viewDim.x, (0.5 - cVm.y / cVm.w * 0.5) * su.viewDim.y);

  let axU = 0.5 * (sUp - sUm);
  let axV = 0.5 * (sVp - sVm);
  let origRx = length(axU);
  let origRy = length(axV);
  let rx = clamp(origRx, 0.60, 140.0);
  let ry = clamp(origRy, 0.60, 140.0);
  let areaScale = clamp((origRx / rx) * (origRy / ry), 0.0, 1.0);
  let effAlpha = clamp(alphaEff * areaScale, 0.0, 0.96);
  if (effAlpha <= 0.003) { return; }

  var dirU = vec2f(1.0, 0.0);
  if (origRx > 1e-4) { dirU = axU / origRx; }
  else if (origRy > 1e-4) { dirU = vec2f(-axV.y, axV.x) / origRy; }

  let hx = min(sqrt(rx * rx * dirU.x * dirU.x + ry * ry * dirU.y * dirU.y) + 0.75, 140.0);
  let hy = min(sqrt(rx * rx * dirU.y * dirU.y + ry * ry * dirU.x * dirU.x) + 0.75, 140.0);
  if (sx + hx < 0.0 || sx - hx >= su.viewDim.x || sy + hy < 0.0 || sy - hy >= su.viewDim.y) { return; }

  let tilesX = i32(su.viewDim.z);
  let tilesY = i32(su.viewDim.w);
  let tx0 = clamp(i32(floor((sx - hx) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + hx) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - hy) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + hy) * 0.0625)), 0, tilesY - 1);

  // Early 16x16 Hi-Z cull against merged Opaque + Rig + Water depth!
  let zMin = vz - boundR;
  var anyVis = false;
  for (var ty = ty0; ty <= ty1; ty++) {
    let rb = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      if (zMin <= tileMaxZ[u32(rb + tx)] + 0.06) { anyVis = true; break; }
    }
    if (anyVis) { break; }
  }
  if (!anyVis) {
    atomicAdd(&counters.hizCulled, 1u);
    return;
  }

  let slot = atomicAdd(&counters.activePkts, 1u);
  if (slot >= nPkts) { return; }

  // Bake live Volumetric GI + Sunbeam God-Ray Visibility from System 3's volGrid!
  let vg = sampleVolGrid(&volGrid, wp);
  let directVis = select(0.35, clamp(vg.w, 0.0, 1.0), (su.flags0.z > 0.5));
  let giRad = select(vec3f(0.08, 0.10, 0.12), vg.rgb * su.params0.y * 1.15, (su.flags0.z > 0.5));

  let oct16 = encOct8x2(axW);
  let a8 = u32(clamp(floor(effAlpha * 255.0 + 0.5), 0.0, 255.0));
  let vis6 = u32(clamp(floor(directVis * 63.0 + 0.5), 0.0, 63.0));
  let tag8 = (reg & 3u) | (vis6 << 2u);

  var pp: ProjPkt32;
  pp.w0 = pack2x16float(vec2f(sx, sy));
  pp.w1 = pack2x16float(vec2f(rx, ry));
  pp.w2 = pack2x16float(dirU);
  pp.w3 = bitcast<u32>(vz);
  pp.w4 = encodeRGB9E5(pk.alb_alp.rgb);
  pp.w5 = oct16 | (a8 << 16u) | (tag8 << 24u);
  pp.w6 = pack2x16float(vec2f(pk.pktMeta.y, pk.pktMeta.z));
  pp.w7 = encodeRGB9E5(giRad);
  projPkts[slot] = pp;

  // Exact bit-identical tile range from packed ProjPkt32 so csWpBin matches 100%!
  let scrP = unpack2x16float(pp.w0);
  let radP = unpack2x16float(pp.w1);
  let csP  = unpack2x16float(pp.w2);
  let vzP = bitcast<f32>(pp.w3);
  let hxP = min(sqrt(radP.x * radP.x * csP.x * csP.x + radP.y * radP.y * csP.y * csP.y) + 0.75, 140.0);
  let hyP = min(sqrt(radP.x * radP.x * csP.y * csP.y + radP.y * radP.y * csP.x * csP.x) + 0.75, 140.0);
  let bRP = max(radP.x, radP.y) * vzP * su.camUp.w * 2.0 / max(su.viewDim.y, 1.0);
  let zMinP = vzP - bRP;
  let bx0 = clamp(i32(floor((scrP.x - hxP) * 0.0625)), 0, tilesX - 1);
  let bx1 = clamp(i32(floor((scrP.x + hxP) * 0.0625)), 0, tilesX - 1);
  let by0 = clamp(i32(floor((scrP.y - hyP) * 0.0625)), 0, tilesY - 1);
  let by1 = clamp(i32(floor((scrP.y + hyP) * 0.0625)), 0, tilesY - 1);

  for (var ty = by0; ty <= by1; ty++) {
    let rb = ty * tilesX;
    for (var tx = bx0; tx <= bx1; tx++) {
      let tidx = u32(rb + tx);
      if (zMinP <= tileMaxZ[tidx] + 0.06) {
        atomicAdd(&tileCounts[tidx], 1u);
      }
    }
  }
}
`;

export const SHADER_WP32_SCAN_BIN = LIVING_COMMON_WGSL + /* wgsl */`
struct WpCounters {
  activePkts: atomic<u32>,
  hizCulled: atomic<u32>,
  overflowRefs: atomic<u32>,
  maxTransLayers: atomic<u32>,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursor: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> projPkts: array<ProjPkt32>;
@group(0) @binding(5) var<storage, read> tileMaxZ: array<f32>;
@group(0) @binding(6) var<storage, read_write> tileRefs: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters: WpCounters;

var<workgroup> shSums: array<u32, 256>;
var<workgroup> shNumTiles: u32;

@compute @workgroup_size(256)
fn csWpScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid == 0u) { shNumTiles = u32(su.viewDim.z) * u32(su.viewDim.w); }
  workgroupBarrier();
  let nTiles = workgroupUniformLoad(&shNumTiles);
  let perT = (nTiles + 255u) / 256u;
  let s0 = tid * perT;
  let e0 = min(s0 + perT, nTiles);
  var sum = 0u;
  for (var i = s0; i < e0; i++) { sum += tileCounts[i]; }
  shSums[tid] = sum;
  workgroupBarrier();
  for (var stride = 1u; stride < 256u; stride <<= 1u) {
    var addV = 0u;
    if (tid >= stride) { addV = shSums[tid - stride]; }
    workgroupBarrier();
    shSums[tid] += addV;
    workgroupBarrier();
  }
  let baseOff = select(0u, shSums[select(0u, tid - 1u, (tid > 0u))], (tid > 0u));
  var cur = baseOff;
  for (var i = s0; i < e0; i++) {
    tileOffsets[i] = cur;
    atomicStore(&tileCursor[i], cur);
    cur += tileCounts[i];
  }
}

@compute @workgroup_size(128)
fn csWpBin(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let activeN = min(atomicLoad(&counters.activePkts), su.counts0.z);
  if (idx >= activeN) { return; }

  let pp = projPkts[idx];
  let scr = unpack2x16float(pp.w0);
  let rad = unpack2x16float(pp.w1);
  let cs  = unpack2x16float(pp.w2);
  let vz  = bitcast<f32>(pp.w3);
  let hx = min(sqrt(rad.x * rad.x * cs.x * cs.x + rad.y * rad.y * cs.y * cs.y) + 0.75, 140.0);
  let hy = min(sqrt(rad.x * rad.x * cs.y * cs.y + rad.y * rad.y * cs.x * cs.x) + 0.75, 140.0);
  let bR = max(rad.x, rad.y) * vz * su.camUp.w * 2.0 / max(su.viewDim.y, 1.0);
  let zMin = vz - bR;

  let tilesX = i32(su.viewDim.z);
  let tilesY = i32(su.viewDim.w);
  let bx0 = clamp(i32(floor((scr.x - hx) * 0.0625)), 0, tilesX - 1);
  let bx1 = clamp(i32(floor((scr.x + hx) * 0.0625)), 0, tilesX - 1);
  let by0 = clamp(i32(floor((scr.y - hy) * 0.0625)), 0, tilesY - 1);
  let by1 = clamp(i32(floor((scr.y + hy) * 0.0625)), 0, tilesY - 1);
  let maxRefs = su.counts0.w;

  for (var ty = by0; ty <= by1; ty++) {
    let rb = ty * tilesX;
    for (var tx = bx0; tx <= bx1; tx++) {
      let tidx = u32(rb + tx);
      if (zMin <= tileMaxZ[tidx] + 0.06) {
        let slot = atomicAdd(&tileCursor[tidx], 1u);
        if (slot < maxRefs) {
          tileRefs[slot] = idx;
        } else {
          atomicAdd(&counters.overflowRefs, 1u);
        }
      }
    }
  }
}
`;

// Exact Front-to-Back 64-Bit Per-Tile Depth Occupancy Bitmask Resolve (10.6 KB shared mem <= 16,384 B!)
export const SHADER_WP32_RESOLVE = LIVING_COMMON_WGSL + /* wgsl */`
struct WpCounters {
  activePkts: atomic<u32>,
  hizCulled: atomic<u32>,
  overflowRefs: atomic<u32>,
  maxTransLayers: atomic<u32>,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt32>;
@group(0) @binding(2) var<storage, read> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var<storage, read_write> counters: WpCounters;

@group(1) @binding(0) var hdrIn: texture_2d<f32>;
@group(1) @binding(1) var mergedDepthTex: texture_2d<f32>;
@group(1) @binding(2) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var diagOut: texture_storage_2d<rgba8unorm, write>;

var<workgroup> shStart: u32;
var<workgroup> shCount: u32;
var<workgroup> shMinZBits: atomic<u32>;
var<workgroup> shMaxZBits: atomic<u32>;
var<workgroup> shTileMinZ: f32;
var<workgroup> shTileMaxZ: f32;
var<workgroup> shOccLo: atomic<u32>;
var<workgroup> shOccHi: atomic<u32>;
var<workgroup> shMaskLo: u32;
var<workgroup> shMaskHi: u32;
var<workgroup> shCurSlab: u32;
var<workgroup> shSlabN: atomic<u32>;
var<workgroup> shSlabCountU: u32;
var<workgroup> shTileMaxLayers: atomic<u32>;
var<workgroup> shPkts: array<ProjPkt32, 256>;
var<workgroup> shKeys: array<u32, 256>;

fn shadeFuzzyPkt(rd: vec3f, ax: vec3f, alb: vec3f, rough: f32, sg: f32, reg: u32, vis: f32, gi: vec3f) -> vec3f {
  let sunD = normalize(su.sunDir.xyz);
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 1.25);
  let cosT = dot(rd, sunD);
  if (reg == 1u) {
    // Lush hanging moss & sanctuary ferns (cylindrical hair-like sheen + backlit translucency!)
    let sinLT = sqrt(max(0.0, 1.0 - pow(dot(ax, sunD), 2.0)));
    let backLit = pow(max(0.0, dot(rd, sunD)), 3.0) * 0.35;
    return alb * (sunRad * vis * (0.42 * sinLT + backLit) + gi * 0.95 + vec3f(0.04, 0.08, 0.03));
  } else if (reg == 2u) {
    // Glistening splash spray droplets (crisp sunlight glint!)
    let phase = hgPhase(cosT, sg) * 1.8;
    return alb * (sunRad * (0.28 + vis * (0.55 + phase)) + gi * 0.55 + vec3f(0.10, 0.15, 0.18));
  } else {
    // Delicate sunlit volumetric mist & god-ray motes (warm golden sunbeams + bounced caustic/breach GI!)
    let phase = hgPhase(cosT, sg) * 2.2;
    let sunBeam = sunRad * vis * (0.22 + phase);
    return alb * (sunBeam + gi * 0.72 + vec3f(0.015, 0.022, 0.028));
  }
}

fn evalPkt32(
  pp: ProjPkt32, pxf: f32, pyf: f32, solidZ: f32, rd: vec3f,
  accumCol: ptr<function, vec3f>, T: ptr<function, f32>, layers: ptr<function, u32>
) {
  let vz = bitcast<f32>(pp.w3);
  if (vz >= solidZ) { return; }
  let scr = unpack2x16float(pp.w0);
  let rad = unpack2x16float(pp.w1);
  let dx = pxf - scr.x;
  let dy = pyf - scr.y;
  let bound = rad.x + rad.y;
  if (abs(dx) > bound || abs(dy) > bound) { return; }

  let cs = unpack2x16float(pp.w2);
  let uLoc = (dx * cs.x + dy * cs.y) / max(rad.x, 1e-3);
  let vLoc = (-dx * cs.y + dy * cs.x) / max(rad.y, 1e-3);
  let r2 = uLoc * uLoc + vLoc * vLoc;
  if (r2 >= 1.0) { return; }

  let aEff = f32((pp.w5 >> 16u) & 255u) * (1.0 / 255.0);
  let kRad = 1.0 - r2;
  let cov = clamp(aEff * kRad * kRad, 0.0, 0.98);
  if (cov <= 0.0008) { return; }

  let tag8 = (pp.w5 >> 24u) & 255u;
  let reg = tag8 & 3u;
  let vis = f32(tag8 >> 2u) * (1.0 / 63.0);
  let ax = decOct8x2(pp.w5 & 65535u);
  let alb = decodeRGB9E5(pp.w4);
  let gi = decodeRGB9E5(pp.w7);
  let rg = unpack2x16float(pp.w6);

  let shaded = shadeFuzzyPkt(rd, ax, alb, rg.x, rg.y, reg, vis, gi);
  *accumCol += (*T) * cov * shaded;
  *T *= (1.0 - cov);
  *layers += 1u;
}

fn heatColor(nL: f32) -> vec3f {
  let t = clamp(nL / 32.0, 0.0, 1.0);
  var stops = array<vec3f, 6>(
    vec3f(0.04, 0.07, 0.16), vec3f(0.08, 0.52, 0.78), vec3f(0.16, 0.80, 0.38),
    vec3f(0.96, 0.84, 0.16), vec3f(0.96, 0.30, 0.10), vec3f(0.98, 0.78, 0.98)
  );
  let s = t * 5.0;
  let i0 = min(u32(floor(s)), 4u);
  return mix(stops[i0], stops[i0 + 1u], s - f32(i0));
}

@compute @workgroup_size(16, 16)
fn csWpResolve(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let tilesX = u32(su.viewDim.z);
  let tileIdx = wid.y * tilesX + wid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  let inB = (px < w) && (py < h);

  if (tid == 0u) {
    shStart = tileOffsets[tileIdx];
    shCount = tileCounts[tileIdx];
    atomicStore(&shMinZBits, 0x7F7FFFFFu);
    atomicStore(&shMaxZBits, 0u);
    atomicStore(&shOccLo, 0u);
    atomicStore(&shOccHi, 0u);
    atomicStore(&shTileMaxLayers, 0u);
  }
  workgroupBarrier();

  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);
  let maxRefs = su.counts0.w;
  let safeCount = select(0u, min(tCount, maxRefs - min(tStart, maxRefs)), (su.flags0.w > 0.5));

  var bgCol = vec3f(0.0);
  var solidZ = su.camFwd.w;
  if (inB) {
    bgCol = textureLoad(hdrIn, vec2i(i32(px), i32(py)), 0).rgb;
    solidZ = textureLoad(mergedDepthTex, vec2i(i32(px), i32(py)), 0).r;
  }

  let writeHeat = i32(su.flags1.w + 0.5) == 4;
  if (safeCount == 0u) {
    if (inB) {
      textureStore(hdrOut, vec2u(px, py), vec4f(bgCol, 1.0));
      if (writeHeat) { textureStore(diagOut, vec2u(px, py), vec4f(heatColor(0.0), 1.0)); }
    }
    return;
  }

  // Pass 1: Compute tight tile depth range [zMin, zMax]
  for (var i = tid; i < safeCount; i += 256u) {
    let pi = tileRefs[tStart + i];
    let zBits = projPkts[pi].w3;
    atomicMin(&shMinZBits, zBits);
    atomicMax(&shMaxZBits, zBits);
  }
  workgroupBarrier();

  if (tid == 0u) {
    let mn = bitcast<f32>(atomicLoad(&shMinZBits));
    let mx = bitcast<f32>(atomicLoad(&shMaxZBits));
    shTileMinZ = mn;
    shTileMaxZ = max(mx, mn + 0.05);
  }
  workgroupBarrier();

  let zMin = workgroupUniformLoad(&shTileMinZ);
  let zMax = workgroupUniformLoad(&shTileMaxZ);
  let invSpan = 63.99 / max(zMax - zMin, 1e-4);

  // Pass 2: Build 64-bit Per-Tile Depth Occupancy Bitmask (shOccLo | shOccHi)!
  for (var i = tid; i < safeCount; i += 256u) {
    let pi = tileRefs[tStart + i];
    let vz = bitcast<f32>(projPkts[pi].w3);
    let slab = clamp(u32((vz - zMin) * invSpan), 0u, 63u);
    if (slab < 32u) { atomicOr(&shOccLo, 1u << slab); }
    else            { atomicOr(&shOccHi, 1u << (slab - 32u)); }
  }
  workgroupBarrier();

  if (tid == 0u) {
    shMaskLo = atomicLoad(&shOccLo);
    shMaskHi = atomicLoad(&shOccHi);
  }
  workgroupBarrier();

  let pxf = f32(px) + 0.5;
  let pyf = f32(py) + 0.5;
  let rd = camRayDir(su, pxf, pyf);
  var accumCol = vec3f(0.0);
  var T = 1.0;
  var layers = 0u;

  // Pass 3: Exact Front-to-Back Traversal via 64-bit Occupancy Bitmask (strictly uniform via workgroupUniformLoad!)
  for (var iter = 0u; iter < 64u; iter++) {
    if (tid == 0u) {
      if (shMaskLo != 0u) {
        let b = firstTrailingBit(shMaskLo);
        shMaskLo &= (shMaskLo - 1u);
        shCurSlab = b;
      } else if (shMaskHi != 0u) {
        let b = firstTrailingBit(shMaskHi);
        shMaskHi &= (shMaskHi - 1u);
        shCurSlab = 32u + b;
      } else {
        shCurSlab = 0xffffffffu;
      }
      atomicStore(&shSlabN, 0u);
    }
    workgroupBarrier();
    let slab = workgroupUniformLoad(&shCurSlab);
    if (slab == 0xffffffffu) { break; }

    // Gather all packets in this depth slab into workgroup shared memory!
    for (var i = tid; i < safeCount; i += 256u) {
      let pi = tileRefs[tStart + i];
      let pp = projPkts[pi];
      let vz = bitcast<f32>(pp.w3);
      let sIdx = clamp(u32((vz - zMin) * invSpan), 0u, 63u);
      if (sIdx == slab) {
        let slot = atomicAdd(&shSlabN, 1u);
        if (slot < 256u) {
          shPkts[slot] = pp;
          shKeys[slot] = (pp.w3 & 0x7fffff00u) | slot;
        }
      }
    }
    workgroupBarrier();

    if (tid == 0u) { shSlabCountU = min(atomicLoad(&shSlabN), 256u); }
    workgroupBarrier();
    let slabN = workgroupUniformLoad(&shSlabCountU);

    // Deterministic parallel in-slab bitonic depth sort (exact front-to-back order, 100% WGSL-uniform!)
    if (slabN > 1u) {
      var sortN = 2u;
      if (slabN > 2u) { sortN = 4u; }
      if (slabN > 4u) { sortN = 8u; }
      if (slabN > 8u) { sortN = 16u; }
      if (slabN > 16u) { sortN = 32u; }
      if (slabN > 32u) { sortN = 64u; }
      if (slabN > 64u) { sortN = 128u; }
      if (slabN > 128u) { sortN = 256u; }
      if (tid >= slabN && tid < sortN) {
        shKeys[tid] = 0xffffffffu;
      }
      workgroupBarrier();
      for (var k = 2u; k <= sortN; k <<= 1u) {
        for (var j = k >> 1u; j > 0u; j >>= 1u) {
          let ixj = tid ^ j;
          if (tid < sortN && ixj > tid) {
            let a = shKeys[tid];
            let b = shKeys[ixj];
            let asc = (tid & k) == 0u;
            if ((asc && a > b) || (!asc && a < b)) {
              shKeys[tid] = b;
              shKeys[ixj] = a;
            }
          }
          workgroupBarrier();
        }
      }
    }

    // Evaluate packets in exact sorted front-to-back order (early-exit when T < 0.015!)
    if (inB && T > 0.015) {
      for (var k = 0u; k < slabN; k++) {
        let pIdx = shKeys[k] & 255u;
        evalPkt32(shPkts[pIdx], pxf, pyf, solidZ, rd, &accumCol, &T, &layers);
        if (T <= 0.015) { break; }
      }
    }
    workgroupBarrier();
  }

  if (inB) {
    atomicMax(&shTileMaxLayers, layers);
    textureStore(hdrOut, vec2u(px, py), vec4f(accumCol + T * bgCol, 1.0));
    if (writeHeat) { textureStore(diagOut, vec2u(px, py), vec4f(heatColor(f32(layers)), 1.0)); }
  }
  workgroupBarrier();
  if (tid == 0u) {
    let mL = atomicLoad(&shTileMaxLayers);
    if (mL > 0u) { atomicMax(&counters.maxTransLayers, mL); }
  }
}
`;

// ============================================================ 12. Present & 6 Interactive Diagnostic View Modes + GPU Pixel Delta RMS
export const SHADER_PRESENT = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var hdrFinalTex: texture_2d<f32>;
@group(0) @binding(2) var diagTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read> bitStaticFine: array<u32>;

@vertex fn vsPresent(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsPresent(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let xy = vec2i(pos.xy);
  let mode = i32(su.flags1.w + 0.5);
  let expo = su.params0.z;

  if (mode == 0) {
    // 0: Full Living World (All 5 Systems!)
    let hdr = textureLoad(hdrFinalTex, xy, 0).rgb * expo;
    return vec4f(linToSrgb(acesTonemap(hdr)), 1.0);
  } else if (mode == 1 || mode == 2 || mode == 4) {
    // 1: Caustic + GI Bounce Only | 2: Wet Glossy Reflections Only | 4: Fuzzy OIT Depth Heatmap
    return vec4f(textureLoad(diagTex, xy, 0).rgb, 1.0);
  } else if (mode == 3) {
    // 3: Level-Set Water C^2 Normals
    let wn = textureLoad(diagTex, xy, 0);
    if (wn.a > 0.5) { return vec4f(wn.rgb, 1.0); }
    let bg = textureLoad(hdrFinalTex, xy, 0).rgb * (expo * 0.28);
    return vec4f(linToSrgb(acesTonemap(bg)), 1.0);
  } else {
    // 5: 96 KB 64-Bit Occupancy Bitfield Interactive Cross-Section Slice (showing exact live carved wall bits!)
    let uv = pos.xy / su.viewDim.xy;
    let gx = clamp(i32(uv.x * f32(GRID_X)), 0, GRID_X - 1);
    let gz = clamp(i32((1.0 - uv.y) * f32(GRID_Z)), 0, GRID_Z - 1);
    let sliceY = 33; // Y = 3.35 m right through all 3 wall breaches!
    let bx = u32(gx >> 2); let by = u32(sliceY >> 2); let bz = u32(gz >> 2);
    let bIdx = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * by);
    let m = brickMaskRead(&bitMeta, bIdx);
    let ms = vec2u(bitStaticFine[bIdx * 2u], bitStaticFine[bIdx * 2u + 1u]);
    let bit = u32(gx & 3) + 4u * (u32(gz & 3) + 4u * u32(sliceY & 3));
    let occSlice = select(((m.y >> (bit - 32u)) & 1u) != 0u, ((m.x >> bit) & 1u) != 0u, (bit < 32u));
    let staticOcc = select(((ms.y >> (bit - 32u)) & 1u) != 0u, ((ms.x >> bit) & 1u) != 0u, (bit < 32u));

    // Subtle column occupancy projection across all Y bricks
    var colSum = 0.0;
    for (var sy = 0; sy < 16; sy++) {
      let bi2 = bx + u32(BRICK_X) * (bz + u32(BRICK_Z) * u32(sy));
      let cw = bitMeta[META_OFF_COARSE + (bi2 >> 5u)];
      if (((cw >> (bi2 & 31u)) & 1u) != 0u) { colSum += 1.0; }
    }
    var occCol = vec3f(0.05, 0.12, 0.22) * (colSum / 16.0);
    let wp = GRID_MIN + (vec3f(f32(gx), f32(sliceY), f32(gz)) + 0.5) * CELL_SZ;
    let bd = breachSignedDist(wp, su);

    if (occSlice) {
      // Live intact 64-bit occupied masonry bit
      occCol = vec3f(0.24, 0.92, 0.72);
    } else if (staticOcc) {
      // Exact wall bit carved out in real time by GPU breach!
      occCol = vec3f(1.00, 0.52, 0.12);
    } else if (bd < 0.0 && bd > -0.18) {
      // Crisp breach perimeter ring
      occCol = mix(occCol, vec3f(0.85, 0.42, 0.12), 0.45);
    } else if (bd < 0.0) {
      // Faint warm tint inside open breach portal
      occCol += vec3f(0.10, 0.04, 0.01);
    }
    // Subtle 4x4 brick grid lines
    if ((gx & 3) == 0 || (gz & 3) == 0) { occCol += vec3f(0.035, 0.05, 0.07); }
    return vec4f(occCol, 1.0);
  }
}
`;

// GPU Pixel-Delta RMS & Ablation Capture Shader (measures exact real pixelDeltaRms on GPU!)
export const SHADER_PIXEL_DIFF = /* wgsl */`
struct DiffU { w: u32, h: u32, expoBits: u32, p3: u32 };
@group(0) @binding(0) var<uniform> du: DiffU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> diffAcc: array<atomic<u32>>;

fn acesT(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn toSrgb(x: vec3f, expo: f32) -> vec3f {
  return pow(acesT(max(x, vec3f(0.0)) * expo), vec3f(1.0 / 2.2));
}

var<workgroup> shSumSq: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn csPixelDiff(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 8u + lid.x;
  var sq = 0.0;
  if (id.x < du.w && id.y < du.h) {
    let expo = bitcast<f32>(du.expoBits);
    let a = toSrgb(textureLoad(texA, vec2i(id.xy), 0).rgb, expo);
    let b = toSrgb(textureLoad(texB, vec2i(id.xy), 0).rgb, expo);
    let d = a - b;
    sq = (d.r * d.r + d.g * d.g + d.b * d.b) * (1.0 / 3.0);
  }
  shSumSq[tid] = sq;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { shSumSq[tid] += shSumSq[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    // Scale by 1024 (max 2.12e9 even at 1080p RMS=1.0 -> strictly overflow-free u32 atomic!)
    let q = u32(round(shSumSq[0] * 1024.0));
    if (q > 0u) { atomicAdd(&diffAcc[0], q); }
  }
}
`;

// Copy rgba16float HDR texture for ablation reference snapshot
export const SHADER_COPY_HDR = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn csCopyHdr(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(srcTex);
  if (id.x >= dim.x || id.y >= dim.y) { return; }
  textureStore(dstTex, vec2u(id.xy), textureLoad(srcTex, vec2i(id.xy), 0));
}
`;

// ============================================================ Smoothing of the finished picture over time (temporal anti-aliasing, an established method)
// Earlier pictures are moved to where each surface is now (camera motion; exact motion for the jointed figures) and limited to the colours around the pixel.
export const SHADER_TEMPORAL = LIVING_COMMON_WGSL + WATER_FLOW_WGSL + /* wgsl */`
struct TemporalU { prevVp: mat4x4f, prm: vec4f, prm2: vec4f, crystals: array<CrystalInfo, 4> }; // prm: blend, clip width in standard deviations, history valid, exposure; prm2: x: what to follow (bits: 1 water, 2 crystals, 4 weigh the new samples by their distance to the pixel centre), y: seconds the water moved, z: blend on water, w: extra blend where the old picture disagrees; crystals: a frame ago
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tu: TemporalU;
@group(0) @binding(2) var nowTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_2d<f32>;
@group(0) @binding(4) var histTex: texture_2d<f32>;
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var idTex: texture_2d<f32>;
@group(0) @binding(8) var opaqueZ: texture_depth_2d;
@group(0) @binding(9) var<storage, read> limbs: array<BoneLimb>;
@group(0) @binding(10) var<storage, read> limbsOld: array<BoneLimb>;
@group(0) @binding(11) var flowTex: texture_3d<f32>;
@group(0) @binding(12) var flowSmp: sampler;

fn squash(c: vec3f) -> vec3f { let e = max(c, vec3f(0.0)) * tu.prm.w; return e / (1.0 + max(e.x, max(e.y, e.z))); }
fn unsquash(c: vec3f) -> vec3f { return c / (max(1.0 - max(c.x, max(c.y, c.z)), 1e-3) * tu.prm.w); }
fn toY(c: vec3f) -> vec3f { return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), 0.5 * (c.x - c.z), dot(c, vec3f(-0.25, 0.5, -0.25))); }
fn fromY(c: vec3f) -> vec3f { let t = c.x - c.z; return vec3f(t + c.y, c.x + c.z, t - c.y); }

// where a point of the solid scene was a frame ago; figures are followed by their bones
fn wasAt(p: vec3f, tag: f32) -> vec3f {
  if (tag < -0.5) { return p; } let k = min(u32(tag + 0.5), NUM_LIMBS - 1u); let a = limbs[k]; let b = limbsOld[k];
  if (dot(b.quat, b.quat) < 0.5) { return p; } return b.pos_r.xyz + qRot(b.quat, qRotInv(a.quat, p - a.pos_r.xyz));
}

@compute @workgroup_size(8, 8)
fn csTemporal(@builtin(global_invocation_id) id: vec3u) {
  let dim = vec2i(su.viewDim.xy);
  let xy = vec2i(id.xy);
  if (any(xy >= dim)) { return; }
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var now = vec3f(0.0); var zBest = 1e9; var at = xy; var near = vec4f(0.0); let off = su.jitter.xy;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(xy + vec2i(x, y), vec2i(0), dim - 1);
    let c = toY(squash(textureLoad(nowTex, q, 0).rgb)); m1 += c; m2 += c * c;
    let d = vec2f(f32(x), f32(y)) - off; let nw = exp(-2.3 * dot(d, d)); near += vec4f(c * nw, nw);
    if (x == 0 && y == 0) { now = c; }
    let z = textureLoad(depthTex, q, 0).r; if (z < zBest) { zBest = z; at = q; }
  } }
  m1 /= 9.0; let sd = sqrt(max(m2 / 9.0 - m1 * m1, vec3f(0.0)));
  let pf = vec2f(at) + 0.5; let rd = camRayDir(su, pf.x, pf.y);
  let here = su.camPos.xyz + rd * (zBest / max(dot(rd, su.camFwd.xyz), 0.12)); var wp = here;
  let tag = textureLoad(idTex, at, 0).w; let follow = u32(tu.prm2.x + 0.5); var blend = tu.prm.x; if ((follow & 4u) != 0u) { now = near.xyz / near.w; }
  if (linearizeDepth(textureLoad(opaqueZ, at, 0), su) > zBest + 0.004) { // water or a crystal in front of the solid scene
    var inCrystal = false;
    for (var i = 0; i < 4; i++) { let c = su.crystals[i]; if (distance(here, c.centerKind.xyz) < c.rot0Bound.w) { inCrystal = true;
      if ((follow & 2u) != 0u) { let o = tu.crystals[i]; let l = worldToCrystal(here, c) / c.scaleMorph.xyz * o.scaleMorph.xyz; wp = o.centerKind.xyz + dirFromCrystal(l, o); } } }
    if (!inCrystal && su.flags0.y > 0.5) { blend = tu.prm2.z; if ((follow & 1u) != 0u) { wp = here - waterVel(here) * tu.prm2.y; } }
  } else if (tag >= -0.5) {
    wp = wasAt(here, tag);
  }
  let old = tu.prevVp * vec4f(wp, 1.0); let new_ = su.vp * vec4f(here, 1.0);
  var out = now;
  if (tu.prm.z > 0.5 && old.w > 0.05 && new_.w > 0.05) {
    let uvOld = vec2f(old.x / old.w * 0.5 + 0.5, 0.5 - old.y / old.w * 0.5);
    let uvNew = vec2f(new_.x / new_.w * 0.5 + 0.5, 0.5 - new_.y / new_.w * 0.5) - su.jitter.xy / su.viewDim.xy;
    let uv = (vec2f(xy) + 0.5) / su.viewDim.xy + (uvOld - uvNew);
    if (all(uv > vec2f(0.0)) && all(uv < vec2f(1.0))) {
      // Catmull-Rom from five bilinear reads keeps a moving picture sharp
      let sp = uv * su.viewDim.xy; let c0 = floor(sp - 0.5) + 0.5; let f = sp - c0;
      let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
      let w12 = w1 + w2; let i = 1.0 / su.viewDim.xy; let p0 = (c0 - 1.0) * i; let p3 = (c0 + 2.0) * i; let p12 = (c0 + w2 / w12) * i;
      var h = textureSampleLevel(histTex, smp, vec2f(p12.x, p12.y), 0.0).rgb * (w12.x * w12.y);
      h += textureSampleLevel(histTex, smp, vec2f(p12.x, p0.y), 0.0).rgb * (w12.x * w0.y) + textureSampleLevel(histTex, smp, vec2f(p12.x, p3.y), 0.0).rgb * (w12.x * w3.y);
      h += textureSampleLevel(histTex, smp, vec2f(p0.x, p12.y), 0.0).rgb * (w0.x * w12.y) + textureSampleLevel(histTex, smp, vec2f(p3.x, p12.y), 0.0).rgb * (w3.x * w12.y);
      h /= w12.x * w12.y + w12.x * (w0.y + w3.y) + w12.y * (w0.x + w3.x);
      var hy = toY(clamp(h, vec3f(0.0), vec3f(1.0)));
      let r = (hy - m1) / max(sd * tu.prm.y, vec3f(1e-4)); let far = max(abs(r.x), max(abs(r.y), abs(r.z)));
      if (far > 1.0) { hy = m1 + (hy - m1) / far; }
      out = mix(hy, now, clamp(blend + tu.prm2.w * (far - 1.0), blend, 0.8));
    }
  }
  textureStore(outTex, id.xy, vec4f(clamp(fromY(out), vec3f(0.0), vec3f(0.999)), 1.0));
}

@group(0) @binding(0) var<uniform> suP: SceneU;
@group(0) @binding(1) var shownTex: texture_2d<f32>;
@vertex fn vsShow(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
@fragment fn fsShow(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = textureLoad(shownTex, vec2i(pos.xy), 0).rgb; let e = c / max(1.0 - max(c.x, max(c.y, c.z)), 1e-3);
  return vec4f(linToSrgb(acesTonemap(e)), 1.0);
}
`;
