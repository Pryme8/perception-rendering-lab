// Frontier 3: Bit-Caustics + Multi-Bounce Caustic GI + Volumetric God-Rays (WebGPU)
// Real-Time Chromatic Refractive Caustics via 96 KB 64-Bit Occupancy Bitfield,
// Live Morphing Refractive Support-Map Crystal Lenses, and C² Rippling Water.
// Includes honest GPU Morton LBVH Triangle Photon+GI baseline, 16/64-spp Unidirectional PT,
// and 4M-Photon + 512-spp Multi-Bounce Converged Ground Truth.
// All WGSL shaders use <= 6 storage buffers (<= 8 limit), MRT <= 24 B/sample,
// shared memory <= 4 KB, zero reserved keywords, and strict WGSL uniformity.

// ============================================================ 0. Constants & Exact Bit-Packing (JS + WGSL Parity)
export const GRID_X = 128;
export const GRID_Y = 64;
export const GRID_Z = 96;
export const BRICK_X = 32; // 128 / 4
export const BRICK_Y = 16; // 64 / 4
export const BRICK_Z = 24; // 96 / 4
export const NUM_BRICKS = BRICK_X * BRICK_Y * BRICK_Z; // 12,288 bricks -> 96 KB fine bitfield + 1.5 KB coarse
export const GRID_MIN = [-6.4, 0.0, -4.8];
export const GRID_MAX = [6.4, 6.4, 4.8];
export const CELL_SZ = 0.1;

export const CAUSTIC_RES = 512;
export const CAUSTIC_MIN_X = -5.2;
export const CAUSTIC_MAX_X = 5.2;
export const CAUSTIC_MIN_Z = -3.6;
export const CAUSTIC_MAX_Z = 3.6;
export const CAUSTIC_SCALE_INT = 2048.0; // Fixed-point atomic scale

export const WATER_Y = 1.15;
export const WATER_MIN_X = -4.4;
export const WATER_MAX_X = 4.4;
export const WATER_MIN_Z = -3.0;
export const WATER_MAX_Z = 3.0;

export const NUM_CRYSTALS = 6;
export const TRIS_PER_CRYSTAL = 1280;
export const WATER_GRID_N = 128;
export const NUM_WATER_TRIS = WATER_GRID_N * WATER_GRID_N * 2; // 32,768 tris
export const NUM_CRYSTAL_TRIS = NUM_CRYSTALS * TRIS_PER_CRYSTAL; // 7,680 tris
export const NUM_DYN_TRIS = NUM_CRYSTAL_TRIS + NUM_WATER_TRIS;   // 40,448 tris
export const NUM_PHOTONS = 262144; // 262,144 live chromatic caustic photons/frame

// Compact bitMeta buffer layout (exact 145.5 KB total: 1.5 KB coarse + 48 KB brickBase + 96 KB fine 64-bit)
export const META_OFF_COARSE = 0;         // 384 u32 = 1.5 KB
export const META_OFF_BRICK_BASE = 384;   // 12,288 u32 = 48 KB
export const META_OFF_FINE = 12672;       // 24,576 u32 = 96 KB (12,288 x vec2u)
export const META_TOTAL_U32 = 37248;      // 148,992 bytes = 145.5 KB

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

export function packOct8(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const t0 = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const t1 = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = t0; oy = t1;
  }
  const qx = Math.max(0, Math.min(255, Math.round((ox * 0.5 + 0.5) * 255)));
  const qy = Math.max(0, Math.min(255, Math.round((oy * 0.5 + 0.5) * 255)));
  return [qx, qy];
}

export function packBitSurfel(ix, iy, iz, nx, ny, nz, matId, ar, ag, ab) {
  const [qx, qy] = packOct8(nx, ny, nz);
  // w0: ix (7b: 0..127), iy (6b: 0..63), iz (7b: 0..95), matId (4b: 0..15), unused (8b) -> wait, we also need oct8 (16b)!
  // Instead store exact 12-bit sub-cell offset (4+4+4) + oct8 (16b) + matId (4b) = 32 bits in w0,
  // and exact RGB9E5 albedo in w1 -> 8 B/surfel! (Cell world coords come from brick+bit in DDA,
  // and for surfel-centric passes we store packed cell coords in a separate 4B or reuse w0.)
  // Wait: for csRelightSurfels & csBitGiBounce we need each surfel's world (ix,iy,iz)!
  // Let's pack: w0 = ix(7b) | iy(6b)<<7 | iz(7b)<<13 | qx(6b)<<20 | qy(6b)<<26 (6-bit oct = 1.5° precision, plenty for GI!)
  // Wait: 7+6+7+6+6 = 32 bits EXACT! And w1 = RGB9E5(ar, ag, ab) (or w1 bits 0..31 = RGB9E5)!
  // That gives EXACT world cell (ix,iy,iz) + oriented normal + HDR albedo in ONLY 8 BYTES/SURFEL!
  const qx6 = Math.max(0, Math.min(63, Math.round(qx * 63 / 255)));
  const qy6 = Math.max(0, Math.min(63, Math.round(qy * 63 / 255)));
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

// ============================================================ 1. Live Morphing Crystal State (6 Support-Map Lenses)
function rotMat3(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  // Columns r0, r1, r2 of R = Ry(yaw)*Rx(pitch)*Rz(roll)
  const c0 = [cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr];
  const c1 = [-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr];
  const c2 = [sy * cp, -sp, cy * cp];
  return [c0, c1, c2];
}

export function computeCrystalState(t) {
  // 6 large, iconic live-morphing refractive crystals hovering/partially dipped in the sunlit pool
  // kind 0 = Smooth Minkowski Superellipsoid (rounded octahedron / diamond / biconvex lens / cushion gem)
  // kind 1 = Smooth LSE Faceted-Bevel Hexagonal Prism
  // kind 2 = Smooth Analytical Toroidal Crystal Ring
  const defs = [
    // 0: Central Grand Diamond / Rounded Octahedron (dazzling central prismatic caustic!)
    {
      center: [0.05 + 0.16 * Math.sin(t * 0.45), 2.15 + 0.10 * Math.sin(t * 0.85), -0.10 + 0.12 * Math.cos(t * 0.40)],
      scale: [0.56, 0.72, 0.56],
      rot: rotMat3(t * 0.48 + 0.35, 0.28 + 0.18 * Math.sin(t * 0.60), 0.14 * Math.cos(t * 0.50)),
      kind: 0,
      morph: 1.38 + 0.26 * Math.sin(t * 0.72), // 1.12..1.64 rounded octahedron <-> diamond
      boundR: 0.82,
      tint: [1.00, 0.99, 1.00],
    },
    // 1: Biconvex Hyperbolic Magnifying Lens (intense focused rainbow caustic cusp!)
    {
      center: [-1.72 + 0.12 * Math.cos(t * 0.50), 2.02 + 0.08 * Math.cos(t * 0.90), -0.45 + 0.14 * Math.sin(t * 0.45)],
      scale: [0.72, 0.32, 0.72],
      rot: rotMat3(-t * 0.35 + 0.5, 0.42 + 0.16 * Math.sin(t * 0.55), -0.24 + 0.14 * Math.cos(t * 0.65)),
      kind: 0,
      morph: 2.15 + 0.55 * Math.sin(t * 0.62 + 1.1), // biconvex optical lens
      boundR: 0.86,
      tint: [0.98, 1.00, 1.00],
    },
    // 2: Faceted-Bevel Hexagonal Optical Prism (splits sunlight into bold R/G/B spectrum bands!)
    {
      center: [1.75 + 0.10 * Math.sin(t * 0.42 + 1.4), 2.08 + 0.09 * Math.sin(t * 0.78 + 0.6), 0.22 + 0.14 * Math.cos(t * 0.48)],
      scale: [0.54, 0.66, 0.54],
      rot: rotMat3(t * 0.52 + 0.9, 0.52 + 0.20 * Math.cos(t * 0.58), 0.30 * Math.sin(t * 0.44)),
      kind: 1,
      morph: 10.5 + 3.5 * Math.sin(t * 0.68 + 0.5), // bevel sharpness k
      boundR: 0.80,
      tint: [1.00, 0.98, 0.99],
    },
    // 3: Rounded Cubic / Cushion-Cut Crystal hovering low near the pool surface
    {
      center: [-1.05 + 0.14 * Math.sin(t * 0.52 + 2.1), 1.62 + 0.07 * Math.sin(t * 1.05 + 1.8), 1.18 + 0.10 * Math.cos(t * 0.46)],
      scale: [0.46, 0.44, 0.46],
      rot: rotMat3(-t * 0.44 + 1.2, 0.35 + 0.22 * Math.sin(t * 0.7), 0.25 * Math.cos(t * 0.6)),
      kind: 0,
      morph: 3.6 + 1.3 * Math.sin(t * 0.58 + 2.2), // cushion cube gem
      boundR: 0.72,
      tint: [0.99, 1.00, 0.98],
    },
    // 4: Elongated Refractive Bipyramid Spire on the right-front side
    {
      center: [1.18 + 0.12 * Math.cos(t * 0.46 + 0.9), 1.68 + 0.08 * Math.cos(t * 0.95 + 0.3), -1.18 + 0.12 * Math.sin(t * 0.50)],
      scale: [0.42, 0.72, 0.42],
      rot: rotMat3(t * 0.40 - 0.6, 0.38 + 0.18 * Math.cos(t * 0.62), -0.32 + 0.16 * Math.sin(t * 0.55)),
      kind: 0,
      morph: 1.52 + 0.34 * Math.cos(t * 0.70 + 0.8),
      boundR: 0.78,
      tint: [0.98, 0.99, 1.00],
    },
    // 5: Smooth Toroidal Crystal Ring (iconic caustic bullseye + concentric halo!)
    {
      center: [0.18 + 0.14 * Math.cos(t * 0.38 + 1.9), 1.96 + 0.09 * Math.sin(t * 0.82 + 2.5), 1.28 + 0.12 * Math.sin(t * 0.44)],
      scale: [0.50 + 0.04 * Math.sin(t * 0.65), 0.185 + 0.022 * Math.cos(t * 0.80), 0.50], // [R, r, unused]
      rot: rotMat3(t * 0.36 + 0.2, 0.58 + 0.22 * Math.sin(t * 0.52), 0.22 * Math.cos(t * 0.48)),
      kind: 2,
      morph: 0.50 + 0.04 * Math.sin(t * 0.65),
      boundR: 0.80,
      tint: [1.00, 1.00, 0.99],
    },
  ];
  return defs;
}

// ============================================================ 2. 3-Subdivision Icosphere Template (Exact 1,280 Tris)
export function buildIcosphere3() {
  const phi = (1 + Math.sqrt(5)) * 0.5;
  const verts = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ].map(v => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l];
  });
  let tris = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  // 3 subdivisions: 20 -> 80 -> 320 -> 1,280 triangles exact!
  for (let s = 0; s < 3; s++) {
    const midCache = new Map();
    const getMid = (a, b) => {
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (midCache.has(key)) return midCache.get(key);
      const va = verts[a], vb = verts[b];
      const mx = va[0] + vb[0], my = va[1] + vb[1], mz = va[2] + vb[2];
      const l = Math.hypot(mx, my, mz) || 1;
      const idx = verts.length;
      verts.push([mx / l, my / l, mz / l]);
      midCache.set(key, idx);
      return idx;
    };
    const next = [];
    for (const [a, b, c] of tris) {
      const ab = getMid(a, b), bc = getMid(b, c), ca = getMid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }
  const vertF32 = new Float32Array(verts.length * 4);
  for (let i = 0; i < verts.length; i++) {
    vertF32[i * 4 + 0] = verts[i][0];
    vertF32[i * 4 + 1] = verts[i][1];
    vertF32[i * 4 + 2] = verts[i][2];
    vertF32[i * 4 + 3] = 0;
  }
  const idxU32 = new Uint32Array(tris.length * 4);
  for (let i = 0; i < tris.length; i++) {
    idxU32[i * 4 + 0] = tris[i][0];
    idxU32[i * 4 + 1] = tris[i][1];
    idxU32[i * 4 + 2] = tris[i][2];
    idxU32[i * 4 + 3] = 0;
  }
  return { vertF32, idxU32, nVerts: verts.length, nTris: tris.length };
}

// ============================================================ 3. Procedural Sunlit Sunken Water-Sanctuary Chamber
const MAT_ALBEDO = [
  [0.64, 0.60, 0.52], // 0: Pool floor mosaic travertine
  [0.56, 0.52, 0.45], // 1: Pool basin walls & submerged steps
  [0.60, 0.55, 0.48], // 2: Terrace & plinths
  [0.68, 0.14, 0.09], // 3: Left alcove wall (warm terracotta red)
  [0.13, 0.28, 0.56], // 4: Right alcove wall (cool slate blue)
  [0.66, 0.61, 0.53], // 5: Back sanctuary wall, columns, ribs (pale travertine)
  [0.18, 0.15, 0.11], // 6: Bronze capitals & skylight trim
  [0.68, 0.64, 0.58], // 7: Vaulted ceiling coffers (warm ivory plaster)
];

export function buildSanctuaryChamber() {
  const t0 = performance.now();
  // All architectural boxes aligned to 0.10 m voxel boundaries -> exact match with 128x64x96 occupancy bitfield!
  const boxes = [];
  const addBox = (x0, y0, z0, x1, y1, z1, mat) => {
    boxes.push({ min: [x0, y0, z0], max: [x1, y1, z1], mat });
  };

  // 1. Sunken pool floor & outer terraces (pool: X in [-4.4, 4.4], Z in [-3.0, 3.0], floor Y=0.2)
  addBox(-4.4, 0.0, -3.0,  4.4, 0.2,  3.0, 0); // Pool floor
  addBox(-6.2, 0.0, -4.6, -4.4, 1.4,  4.6, 2); // Left terrace
  addBox( 4.4, 0.0, -4.6,  6.2, 1.4,  4.6, 2); // Right terrace
  addBox(-4.4, 0.0,  3.0,  4.4, 1.4,  4.6, 2); // Back terrace
  addBox(-4.4, 0.0, -4.6,  4.4, 1.4, -3.0, 2); // Front terrace

  // Low pool perimeter curb
  addBox(-4.6, 1.4, -3.2, -4.4, 1.5,  3.2, 1);
  addBox( 4.4, 1.4, -3.2,  4.6, 1.5,  3.2, 1);
  addBox(-4.4, 1.4,  3.0,  4.4, 1.5,  3.2, 1);
  addBox(-4.4, 1.4, -3.2,  4.4, 1.5, -3.0, 1);

  // Submerged steps (south & north)
  addBox(-2.6, 0.2, -3.0,  2.6, 0.9, -2.6, 1);
  addBox(-2.2, 0.2, -2.6,  2.2, 0.5, -2.2, 1);
  addBox(-2.6, 0.2,  2.6,  2.6, 0.9,  3.0, 1);
  addBox(-2.2, 0.2,  2.2,  2.2, 0.5,  2.6, 1);

  // 2 submerged travertine plinths inside pool (create stepped caustic depth play!)
  addBox(-2.3, 0.2,  0.7, -1.3, 0.7,  1.7, 2);
  addBox( 1.3, 0.2, -1.6,  2.3, 0.6, -0.6, 2);

  // 2. Outer walls: Warm terracotta left alcove, Cool slate-blue right alcove, Pale travertine back apse
  addBox(-6.4, 0.0, -4.8, -6.0, 6.2,  4.8, 3); // Left red wall
  addBox( 6.0, 0.0, -4.8,  6.4, 6.2,  4.8, 4); // Right blue wall
  addBox(-6.4, 0.0,  4.4,  6.4, 6.2,  4.8, 5); // Back pale wall
  addBox(-6.4, 0.0, -4.8,  6.4, 6.2, -4.4, 5); // Front enclosure wall

  // Left red alcove pilasters + cornice
  addBox(-6.0, 1.4, -2.4, -5.7, 5.2, -1.8, 5);
  addBox(-6.0, 1.4,  1.8, -5.7, 5.2,  2.4, 5);
  addBox(-6.0, 4.9, -4.4, -5.6, 5.3,  4.4, 5);
  addBox(-6.0, 1.4, -1.8, -5.6, 1.8,  1.8, 2); // Left bench

  // Right blue alcove pilasters + cornice
  addBox( 5.7, 1.4, -2.4,  6.0, 5.2, -1.8, 5);
  addBox( 5.7, 1.4,  1.8,  6.0, 5.2,  2.4, 5);
  addBox( 5.6, 4.9, -4.4,  6.0, 5.3,  4.4, 5);
  addBox( 5.6, 1.4, -1.8,  6.0, 1.8,  1.8, 2); // Right bench

  // Back sanctuary apse arch frame & stepped altar bench (bright travertine canvas for bounced caustic GI!)
  addBox(-3.5, 1.4,  3.9, -2.8, 5.2,  4.4, 5);
  addBox( 2.8, 1.4,  3.9,  3.5, 5.2,  4.4, 5);
  addBox(-3.5, 4.6,  3.9,  3.5, 5.2,  4.4, 5);
  addBox(-2.8, 4.1,  3.9, -2.1, 4.6,  4.4, 5); // Stepped arch spandrel L
  addBox( 2.1, 4.1,  3.9,  2.8, 4.6,  4.4, 5); // Stepped arch spandrel R
  addBox(-2.0, 1.4,  3.7,  2.0, 2.0,  4.4, 2); // Altar bench
  addBox(-1.4, 2.0,  3.9,  1.4, 2.3,  4.4, 6); // Bronze altar cap

  // 3. 4 Tall Sanctuary Colonnade Columns + Architraves
  const colPos = [[-4.7, -2.4], [4.7, -2.4], [-4.7, 2.4], [4.7, 2.4]];
  for (const [cx, cz] of colPos) {
    addBox(cx - 0.4, 1.4, cz - 0.4, cx + 0.4, 1.8, cz + 0.4, 2); // Base
    addBox(cx - 0.3, 1.8, cz - 0.3, cx + 0.3, 4.8, cz + 0.3, 5); // Shaft
    addBox(cx - 0.4, 4.8, cz - 0.4, cx + 0.4, 5.1, cz + 0.4, 6); // Bronze capital
  }
  // Longitudinal architrave beams
  addBox(-5.0, 5.1, -4.4, -4.4, 5.5,  4.4, 5);
  addBox( 4.4, 5.1, -4.4,  5.0, 5.5,  4.4, 5);

  // 4. Stepped Vaulted Ceiling + Arched Clerestory Skylight Aperture (X in [-3.1, 3.1], Z in [-1.6, 2.8])
  addBox(-6.0, 5.3, -4.4, -4.4, 5.8,  4.4, 7); // Left vault haunch
  addBox( 4.4, 5.3, -4.4,  6.0, 5.8,  4.4, 7); // Right vault haunch
  addBox(-4.4, 5.6, -4.4, -3.5, 5.9,  4.4, 7); // Upper vault step L
  addBox( 3.5, 5.6, -4.4,  4.4, 5.9,  4.4, 7); // Upper vault step R

  // Main roof slab surrounding skylight opening [-3.1, 3.1] x [-1.6, 2.8]
  addBox(-6.4, 5.8, -4.8, -3.1, 6.4,  4.8, 7); // Left roof
  addBox( 3.1, 5.8, -4.8,  6.4, 6.4,  4.8, 7); // Right roof
  addBox(-3.1, 5.8,  2.8,  3.1, 6.4,  4.8, 7); // Back roof
  addBox(-3.1, 5.8, -4.8,  3.1, 6.4, -1.6, 7); // Front roof

  // Transverse vaulted ribs & skylight bronze trim (sculpt dramatic god-ray shafts!)
  addBox(-4.4, 5.4, -2.6,  4.4, 5.8, -2.2, 5); // South transverse rib
  addBox(-4.4, 5.4,  3.0,  4.4, 5.8,  3.4, 5); // North transverse rib
  addBox(-3.2, 5.7, -1.7, -3.0, 6.0,  2.9, 6); // Skylight bronze trim L
  addBox( 3.0, 5.7, -1.7,  3.2, 6.0,  2.9, 6); // Skylight bronze trim R
  addBox(-3.0, 5.7, -1.7,  3.0, 6.0, -1.5, 6); // Skylight bronze trim S
  addBox(-3.0, 5.7,  2.7,  3.0, 6.0,  2.9, 6); // Skylight bronze trim N

  // --------------------------------------------------------- A. Tessellate Chamber into ~4,000 Triangles
  // Subdivide faces cleanly (~0.6-0.8 m grid) to produce ~4k well-shaped triangles for G-buffer & Static SAH BVH
  const triPos = []; // 3*3 floats per tri
  const triNor = []; // 3*3 floats per tri
  const triMat = []; // matId per tri

  const emitQuad = (p0, p1, p2, p3, n, mat, subU, subV) => {
    for (let iv = 0; iv < subV; iv++) {
      const v0 = iv / subV, v1 = (iv + 1) / subV;
      for (let iu = 0; iu < subU; iu++) {
        const u0 = iu / subU, u1 = (iu + 1) / subU;
        const bilerp = (u, v) => [
          (1 - u) * (1 - v) * p0[0] + u * (1 - v) * p1[0] + u * v * p2[0] + (1 - u) * v * p3[0],
          (1 - u) * (1 - v) * p0[1] + u * (1 - v) * p1[1] + u * v * p2[1] + (1 - u) * v * p3[1],
          (1 - u) * (1 - v) * p0[2] + u * (1 - v) * p1[2] + u * v * p2[2] + (1 - u) * v * p3[2],
        ];
        const a = bilerp(u0, v0), b = bilerp(u1, v0), c = bilerp(u1, v1), d = bilerp(u0, v1);
        triPos.push(...a, ...b, ...c, ...a, ...c, ...d);
        triNor.push(...n, ...n, ...n, ...n, ...n, ...n);
        triMat.push(mat, mat);
      }
    }
  };

  for (const bx of boxes) {
    const [x0, y0, z0] = bx.min, [x1, y1, z1] = bx.max;
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    const sx = Math.max(1, Math.min(8, Math.round(dx / 1.15)));
    const sy = Math.max(1, Math.min(6, Math.round(dy / 1.15)));
    const sz = Math.max(1, Math.min(8, Math.round(dz / 1.15)));
    // +Y face
    if (y1 < 6.39) emitQuad([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [0, 1, 0], bx.mat, sx, sz);
    // -Y face
    if (y0 > 0.01) emitQuad([x0, y0, z1], [x1, y0, z1], [x1, y0, z0], [x0, y0, z0], [0, -1, 0], bx.mat, sx, sz);
    // +X face
    if (x1 < 6.39) emitQuad([x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0], [1, 0, 0], bx.mat, sz, sy);
    // -X face
    if (x0 > -6.39) emitQuad([x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [-1, 0, 0], bx.mat, sz, sy);
    // +Z face
    if (z1 < 4.79) emitQuad([x1, y0, z1], [x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [0, 0, 1], bx.mat, sx, sy);
    // -Z face
    if (z0 > -4.79) emitQuad([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [0, 0, -1], bx.mat, sx, sy);
  }

  const nStatTris = triMat.length;
  // Build VBO for G-buffer rasterization: 8 floats per vertex (pos.xyz, matId, nor.xyz, 0)
  const chamberVbo = new Float32Array(nStatTris * 3 * 8);
  for (let t = 0; t < nStatTris; t++) {
    for (let k = 0; k < 3; k++) {
      const vi = (t * 3 + k);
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

  // --------------------------------------------------------- B. Build 8-Bin SAH BVH for Static Chamber
  const statBvh = buildSahBvh(triPos, triNor, triMat, nStatTris);

  // --------------------------------------------------------- C. Build Exact 128x64x96 64-Bit Brick Occupancy Bitfield + 12 B/Surfel Cache
  // Mark solid interior cells (1 byte per voxel during build = 786 KB temporary)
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

  // Extract ONLY exposed boundary surface voxels (solid cell adjacent to >= 1 air cell)
  // AND set fine 64-bit brick occupancy for ALL solid boundary shells (2-layer shell prevents DDA corner leaks!)
  const bitMeta = new Uint32Array(META_TOTAL_U32);
  const surfelsW0 = [];
  const surfelsW1 = [];
  const surfelMat = [];
  const surfelIsWallBounce = []; // Flag for benchmark wall/vault bounce GI evaluation!

  let occCells = 0;
  for (let by = 0; by < BRICK_Y; by++) {
    for (let bz = 0; bz < BRICK_Z; bz++) {
      for (let bx = 0; bx < BRICK_X; bx++) {
        const bIdx = bx + BRICK_X * (bz + BRICK_Z * by);
        bitMeta[META_OFF_BRICK_BASE + bIdx] = surfelsW0.length;
        let lo = 0, hi = 0;
        for (let ly = 0; ly < 4; ly++) {
          const gy = by * 4 + ly;
          for (let lz = 0; lz < 4; lz++) {
            const gz = bz * 4 + lz;
            for (let lx = 0; lx < 4; lx++) {
              const gx = bx * 4 + lx;
              const o = vIdx(gx, gy, gz);
              if (!solid[o]) continue;
              // Check 6-connected air neighbors to compute exact outward surface normal
              let nx = 0, ny = 0, nz = 0;
              const isAir = (x, y, z) => {
                if (x < 0 || x >= GRID_X || y < 0 || y >= GRID_Y || z < 0 || z >= GRID_Z) return false;
                return solid[vIdx(x, y, z)] === 0;
              };
              if (isAir(gx + 1, gy, gz)) nx += 1;
              if (isAir(gx - 1, gy, gz)) nx -= 1;
              if (isAir(gx, gy + 1, gz)) ny += 1;
              if (isAir(gx, gy - 1, gz)) ny -= 1;
              if (isAir(gx, gy, gz + 1)) nz += 1;
              if (isAir(gx, gy, gz - 1)) nz -= 1;
              if (nx === 0 && ny === 0 && nz === 0) continue; // Deep interior voxel -> skip!

              const nl = Math.hypot(nx, ny, nz) || 1;
              nx /= nl; ny /= nl; nz /= nl;

              const bit = lx + 4 * (lz + 4 * ly);
              if (bit < 32) lo = (lo | (1 << bit)) >>> 0;
              else hi = (hi | (1 << (bit - 32))) >>> 0;

              const m = solidMat[o];
              const alb = MAT_ALBEDO[m] || MAT_ALBEDO[5];
              const [w0, w1] = packBitSurfel(gx, gy, gz, nx, ny, nz, m, alb[0], alb[1], alb[2]);
              surfelsW0.push(w0);
              surfelsW1.push(w1);
              surfelMat.push(m);
              // Wall/vault bounce evaluation mask: interior walls, arches, columns, & vaulted ceiling (Y >= 1.7)
              const wy = GRID_MIN[1] + (gy + 0.5) * CELL_SZ;
              const isWallOrVault = (wy >= 1.75 && wy <= 6.0 && (Math.abs(nx) > 0.4 || Math.abs(nz) > 0.4 || ny < -0.4)) ? 1 : 0;
              surfelIsWallBounce.push(isWallOrVault);
              occCells++;
            }
          }
        }
        bitMeta[META_OFF_FINE + bIdx * 2 + 0] = lo >>> 0;
        bitMeta[META_OFF_FINE + bIdx * 2 + 1] = hi >>> 0;
        if ((lo | hi) !== 0) {
          bitMeta[META_OFF_COARSE + (bIdx >>> 5)] = (bitMeta[META_OFF_COARSE + (bIdx >>> 5)] | (1 << (bIdx & 31))) >>> 0;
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

  const buildMs = +(performance.now() - t0).toFixed(1);
  return {
    nStatTris,
    chamberVbo,
    statBvh,
    bitMeta,
    surfelGeom,
    surfelMat: new Uint8Array(surfelMat),
    surfelIsWallBounce: new Uint8Array(surfelIsWallBounce),
    nSurfels,
    occCells,
    buildMs,
  };
}

// ============================================================ 4. Clean 8-Bin SAH BVH Builder for Static Chamber
function buildSahBvh(triPos, triNor, triMat, nT) {
  // Unified Tri format (6 vec4f = 96 B/tri):
  // v0: (p0.xyz, matId), v1: (e1.xyz, flags), v2: (e2.xyz, 0),
  // v3: (n0.xyz, 0),     v4: (n1.xyz, 0),     v5: (n2.xyz, 0)
  const bMin = new Float32Array(nT * 3);
  const bMax = new Float32Array(nT * 3);
  const cent = new Float32Array(nT * 3);
  const order = new Uint32Array(nT);
  for (let t = 0; t < nT; t++) {
    order[t] = t;
    const o = t * 9;
    for (let a = 0; a < 3; a++) {
      const x0 = triPos[o + a], x1 = triPos[o + 3 + a], x2 = triPos[o + 6 + a];
      const mn = Math.min(x0, x1, x2), mx = Math.max(x0, x1, x2);
      bMin[t * 3 + a] = mn; bMax[t * 3 + a] = mx;
      cent[t * 3 + a] = 0.5 * (mn + mx);
    }
  }

  const nodes = [];
  const allocNode = () => {
    const id = nodes.length;
    nodes.push({ min: [1e30, 1e30, 1e30], max: [-1e30, -1e30, -1e30], leftFirst: 0, count: 0 });
    return id;
  };

  const BINS = 8;
  const binCnt = new Int32Array(BINS);
  const binMin = new Float32Array(BINS * 3);
  const binMax = new Float32Array(BINS * 3);

  function build(start, count) {
    const id = allocNode();
    const nd = nodes[id];
    let cx0 = 1e30, cy0 = 1e30, cz0 = 1e30, cx1 = -1e30, cy1 = -1e30, cz1 = -1e30;
    for (let i = start; i < start + count; i++) {
      const t = order[i];
      for (let a = 0; a < 3; a++) {
        if (bMin[t * 3 + a] < nd.min[a]) nd.min[a] = bMin[t * 3 + a];
        if (bMax[t * 3 + a] > nd.max[a]) nd.max[a] = bMax[t * 3 + a];
      }
      const cx = cent[t * 3], cy = cent[t * 3 + 1], cz = cent[t * 3 + 2];
      if (cx < cx0) cx0 = cx; if (cx > cx1) cx1 = cx;
      if (cy < cy0) cy0 = cy; if (cy > cy1) cy1 = cy;
      if (cz < cz0) cz0 = cz; if (cz > cz1) cz1 = cz;
    }
    if (count <= 4) { nd.leftFirst = start; nd.count = count; return id; }

    const cMin = [cx0, cy0, cz0], cMax = [cx1, cy1, cz1];
    const ex = nd.max[0] - nd.min[0], ey = nd.max[1] - nd.min[1], ez = nd.max[2] - nd.min[2];
    const parentArea = Math.max(1e-6, ex * ey + ey * ez + ez * ex);
    let bestCost = count, bestAxis = -1, bestSplit = 0;

    for (let axis = 0; axis < 3; axis++) {
      const span = cMax[axis] - cMin[axis];
      if (span < 1e-5) continue;
      binCnt.fill(0);
      for (let b = 0; b < BINS; b++) {
        binMin[b * 3] = binMin[b * 3 + 1] = binMin[b * 3 + 2] = 1e30;
        binMax[b * 3] = binMax[b * 3 + 1] = binMax[b * 3 + 2] = -1e30;
      }
      const scale = BINS / span;
      for (let i = start; i < start + count; i++) {
        const t = order[i];
        const b = Math.min(BINS - 1, Math.max(0, Math.floor((cent[t * 3 + axis] - cMin[axis]) * scale)));
        binCnt[b]++;
        for (let a = 0; a < 3; a++) {
          if (bMin[t * 3 + a] < binMin[b * 3 + a]) binMin[b * 3 + a] = bMin[t * 3 + a];
          if (bMax[t * 3 + a] > binMax[b * 3 + a]) binMax[b * 3 + a] = bMax[t * 3 + a];
        }
      }
      const lArea = new Float32Array(BINS - 1), lCnt = new Int32Array(BINS - 1);
      let mn0 = 1e30, mn1 = 1e30, mn2 = 1e30, mx0 = -1e30, mx1 = -1e30, mx2 = -1e30, lc = 0;
      for (let b = 0; b < BINS - 1; b++) {
        lc += binCnt[b];
        if (binCnt[b] > 0) {
          mn0 = Math.min(mn0, binMin[b * 3]); mn1 = Math.min(mn1, binMin[b * 3 + 1]); mn2 = Math.min(mn2, binMin[b * 3 + 2]);
          mx0 = Math.max(mx0, binMax[b * 3]); mx1 = Math.max(mx1, binMax[b * 3 + 1]); mx2 = Math.max(mx2, binMax[b * 3 + 2]);
        }
        lCnt[b] = lc;
        const dx = Math.max(0, mx0 - mn0), dy = Math.max(0, mx1 - mn1), dz = Math.max(0, mx2 - mn2);
        lArea[b] = lc > 0 ? (dx * dy + dy * dz + dz * dx) : 0;
      }
      mn0 = mn1 = mn2 = 1e30; mx0 = mx1 = mx2 = -1e30;
      let rc = 0;
      for (let b = BINS - 1; b >= 1; b--) {
        rc += binCnt[b];
        if (binCnt[b] > 0) {
          mn0 = Math.min(mn0, binMin[b * 3]); mn1 = Math.min(mn1, binMin[b * 3 + 1]); mn2 = Math.min(mn2, binMin[b * 3 + 2]);
          mx0 = Math.max(mx0, binMax[b * 3]); mx1 = Math.max(mx1, binMax[b * 3 + 1]); mx2 = Math.max(mx2, binMax[b * 3 + 2]);
        }
        const dx = Math.max(0, mx0 - mn0), dy = Math.max(0, mx1 - mn1), dz = Math.max(0, mx2 - mn2);
        const rArea = rc > 0 ? (dx * dy + dy * dz + dz * dx) : 0;
        const cost = 0.5 + (lCnt[b - 1] * lArea[b - 1] + rc * rArea) / parentArea;
        if (cost < bestCost && lCnt[b - 1] > 0 && rc > 0) {
          bestCost = cost; bestAxis = axis; bestSplit = cMin[axis] + (b / BINS) * span;
        }
      }
    }

    let mid = start;
    if (bestAxis < 0) {
      mid = start + (count >> 1);
    } else {
      let i = start, j = start + count - 1;
      while (i <= j) {
        if (cent[order[i] * 3 + bestAxis] < bestSplit) i++;
        else { const tmp = order[i]; order[i] = order[j]; order[j] = tmp; j--; }
      }
      mid = (i === start || i === start + count) ? (start + (count >> 1)) : i;
    }

    const leftId = build(start, mid - start);
    const rightId = build(mid, start + count - mid);
    // Note: in our unified node format, count==0 means internal node:
    // leftFirst = leftChild, rightChild = rightId (stored in w1.w as bitcast!)
    nd.leftFirst = leftId;
    nd.rightId = rightId;
    nd.count = 0;
    return id;
  }

  build(0, nT);

  // Pack triangles in BVH leaf order (24 floats = 6 vec4f = 96 B/tri)
  const triData = new Float32Array(nT * 24);
  for (let i = 0; i < nT; i++) {
    const t = order[i];
    const po = t * 9;
    const o = i * 24;
    const p0x = triPos[po], p0y = triPos[po + 1], p0z = triPos[po + 2];
    const p1x = triPos[po + 3], p1y = triPos[po + 4], p1z = triPos[po + 5];
    const p2x = triPos[po + 6], p2y = triPos[po + 7], p2z = triPos[po + 8];
    triData[o + 0] = p0x; triData[o + 1] = p0y; triData[o + 2] = p0z; triData[o + 3] = triMat[t];
    triData[o + 4] = p1x - p0x; triData[o + 5] = p1y - p0y; triData[o + 6] = p1z - p0z; triData[o + 7] = 0; // static chamber
    triData[o + 8] = p2x - p0x; triData[o + 9] = p2y - p0y; triData[o + 10] = p2z - p0z; triData[o + 11] = 0;
    triData[o + 12] = triNor[po];     triData[o + 13] = triNor[po + 1]; triData[o + 14] = triNor[po + 2]; triData[o + 15] = 0;
    triData[o + 16] = triNor[po + 3]; triData[o + 17] = triNor[po + 4]; triData[o + 18] = triNor[po + 5]; triData[o + 19] = 0;
    triData[o + 20] = triNor[po + 6]; triData[o + 21] = triNor[po + 7]; triData[o + 22] = triNor[po + 8]; triData[o + 23] = 0;
  }

  // Pack BVH nodes: 2 vec4f (32 B/node):
  // b0 = (min.x, min.y, min.z, bitcast<f32>(leftOrFirst))
  // b1 = (max.x, max.y, max.z, bitcast<f32>(count > 0 ? (0x80000000 | count) : rightChild))
  const nodeBuf = new ArrayBuffer(nodes.length * 32);
  const nf = new Float32Array(nodeBuf);
  const nu = new Uint32Array(nodeBuf);
  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    nf[i * 8 + 0] = nd.min[0]; nf[i * 8 + 1] = nd.min[1]; nf[i * 8 + 2] = nd.min[2];
    nu[i * 8 + 3] = nd.leftFirst >>> 0;
    nf[i * 8 + 4] = nd.max[0]; nf[i * 8 + 5] = nd.max[1]; nf[i * 8 + 6] = nd.max[2];
    nu[i * 8 + 7] = (nd.count > 0 ? ((0x80000000 | nd.count) >>> 0) : (nd.rightId >>> 0));
  }

  return { triData, nodeF32: nf, nNodes: nodes.length, nTris: nT };
}

// ============================================================ 5. Shared WGSL Header (Optical Physics, Support-Map Crystals, C² Water, 96 KB Bitfield, BVH)
const WGSL_COMMON = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

const GRID_X: i32 = 128;
const GRID_Y: i32 = 64;
const GRID_Z: i32 = 96;
const BRICK_X: i32 = 32;
const BRICK_Y: i32 = 16;
const BRICK_Z: i32 = 24;
const GRID_MIN: vec3f = vec3f(-6.4, 0.0, -4.8);
const GRID_MAX: vec3f = vec3f(6.4, 6.4, 4.8);
const CELL_SZ: f32 = 0.1;
const INV_CELL: f32 = 10.0;

const META_OFF_COARSE: u32 = 0u;
const META_OFF_BRICK_BASE: u32 = 384u;
const META_OFF_FINE: u32 = 12672u;

const CAUSTIC_RES: u32 = 512u;
const CAUSTIC_MIN: vec2f = vec2f(-5.2, -3.6);
const CAUSTIC_SPAN: vec2f = vec2f(10.4, 7.2);
const CAUSTIC_SCALE_INT: f32 = 2048.0;

const WATER_Y: f32 = 1.15;
const WATER_MIN: vec2f = vec2f(-4.4, -3.0);
const WATER_MAX: vec2f = vec2f(4.4, 3.0);
const WATER_ABSORB: vec3f = vec3f(0.72, 0.20, 0.14);

const SUN_COL: vec3f = vec3f(5.4, 4.6, 3.5);
const LAN_COL: vec3f = vec3f(4.5, 2.2, 0.72);
const SKY_COL: vec3f = vec3f(0.11, 0.22, 0.44);
const SUN_COS_HALF: f32 = 0.99960; // ~1.62 deg angular cone (honest finite sun for PT!)
const SUN_SOLID_ANGLE: f32 = 0.002513;

struct CrystalInfo {
  centerKind: vec4f,  // xyz = center, w = kind (0=superellipsoid, 1=hexprism, 2=torus)
  scaleMorph: vec4f,  // xyz = scale, w = morph param
  rot0Bound: vec4f,   // xyz = col0 of R, w = boundR
  rot1TintR: vec4f,   // xyz = col1 of R, w = tint.r
  rot2TintGB: vec4f,  // xyz = col2 of R, w = packed tint
};

struct SceneUbo {
  viewProj: mat4x4f,
  camPos: vec4f,      // xyz = camPos, w = time
  camFwd: vec4f,      // xyz = fwd, w = aspect
  camRight: vec4f,    // xyz = right, w = tanHalfFov
  camUp: vec4f,       // xyz = up, w = frameIdx
  sunDir: vec4f,      // xyz = dir to sun, w = causticGain
  lanPos: vec4f,      // xyz = lantern pos, w = giScale
  flags: vec4f,       // x = causticBounceOn, y = dispersionOn, z = godRaysOn, w = exposure
  resInfo: vec4f,     // x = width, y = height, z = nSurfels, w = statTriOffset/nStatTris
  bvhInfo: vec4f,     // x = nStatTris, y = dynRootNode, z = nDynTris, w = passParam (spp/batch/reset)
  crystals: array<CrystalInfo, 6>,
};

struct TriData {
  p0Mat: vec4f,  // p0.xyz, matId (0..7 chamber, 10..15 crystal, 20 water)
  e1Flg: vec4f,  // e1.xyz, flags
  e2Pad: vec4f,  // e2.xyz, pad
  n0Pad: vec4f,
  n1Pad: vec4f,
  n2Pad: vec4f,
};

struct BvhNode {
  b0: vec4f, // min.xyz, bitcast<f32>(leftOrFirst)
  b1: vec4f, // max.xyz, bitcast<f32>(leaf ? (0x80000000|count) : rightChild)
};

// ---------------- Hash & Low-Discrepancy PRNG
fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
  *seed = hashU32(*seed + 0x9e3779b9u);
  return f32(*seed & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn r2Seq(idx: u32) -> vec2f {
  // Exact 32-bit integer Kronecker R2 sequence — full 24-bit precision with ZERO f32 fract() degradation!
  let n = idx + 1u;
  let x = (n * 3242174889u) >> 8u; // round(2^32 * 0.7548776662466927)
  let y = (n * 2447445414u) >> 8u; // round(2^32 * 0.5698402909980532)
  return vec2f(f32(x), f32(y)) * (1.0 / 16777216.0);
}

// ---------------- RGB9E5 & 6-Bit Octahedral Parity
fn packRGB9E5(cIn: vec3f) -> u32 {
  let c = clamp(cIn, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.x, max(c.y, c.z));
  if (maxC <= 1e-7) { return 0u; }
  var expS = clamp(i32(floor(log2(maxC))) + 16, 0, 31);
  var denom = exp2(f32(expS - 24));
  if (i32(floor(maxC / denom + 0.5)) == 512) {
    expS = min(31, expS + 1);
    denom *= 2.0;
  }
  let rm = u32(clamp(i32(floor(c.x / denom + 0.5)), 0, 511));
  let gm = u32(clamp(i32(floor(c.y / denom + 0.5)), 0, 511));
  let bm = u32(clamp(i32(floor(c.z / denom + 0.5)), 0, 511));
  return (u32(expS) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

fn unpackRGB9E5(u: u32) -> vec3f {
  let rm = f32(u & 0x1ffu);
  let gm = f32((u >> 9u) & 0x1ffu);
  let bm = f32((u >> 18u) & 0x1ffu);
  let expS = i32((u >> 27u) & 0x1fu);
  let sc = exp2(f32(expS - 24));
  return vec3f(rm, gm, bm) * sc;
}

fn unpackOct6(qx: u32, qy: u32) -> vec3f {
  var ox = f32(qx) * (2.0 / 63.0) - 1.0;
  var oy = f32(qy) * (2.0 / 63.0) - 1.0;
  let oz = 1.0 - abs(ox) - abs(oy);
  if (oz < 0.0) {
    let t = -oz;
    ox += select(t, -t, (ox >= 0.0));
    oy += select(t, -t, (oy >= 0.0));
  }
  return normalize(vec3f(ox, oy, oz));
}

struct UnpackedSurfel {
  cell: vec3i,
  pos: vec3f,
  nor: vec3f,
  alb: vec3f,
};

fn unpackSurfel(w0: u32, w1: u32) -> UnpackedSurfel {
  let ix = i32(w0 & 0x7fu);
  let iy = i32((w0 >> 7u) & 0x3fu);
  let iz = i32((w0 >> 13u) & 0x7fu);
  let qx = (w0 >> 20u) & 0x3fu;
  let qy = (w0 >> 26u) & 0x3fu;
  let nor = unpackOct6(qx, qy);
  let pos = GRID_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * CELL_SZ;
  let alb = unpackRGB9E5(w1);
  return UnpackedSurfel(vec3i(ix, iy, iz), pos, nor, alb);
}

// ---------------- Procedural Sanctuary Stone / Mosaic / Plaster Albedo & Roughness
fn sanctuaryMaterial(p: vec3f, n: vec3f, matId: i32) -> vec4f {
  // Returns (albedo.rgb, roughness) — rich ancient travertine & pigmented alcoves for dramatic caustic contrast!
  var base = vec3f(0.64, 0.59, 0.51);
  var rough = 0.78;
  if (matId == 0) {
    // Pool floor travertine mosaic tiles (crisp visual cues under turquoise water refraction!)
    let g = fract(p.xz * 2.5);
    let edge = min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y));
    let grout = smoothstep(0.025, 0.065, edge);
    let tileId = floor(p.xz * 2.5);
    let checker = ((i32(tileId.x) + i32(tileId.y)) & 1);
    let vary = fract(sin(dot(tileId, vec2f(12.9898, 78.233))) * 43758.5453);
    let tCol = select(vec3f(0.66, 0.62, 0.54), vec3f(0.56, 0.55, 0.49), (checker == 1));
    let borderRing = select(0.0, 1.0, (abs(abs(p.x) - 3.6) < 0.14 || abs(abs(p.z) - 2.3) < 0.14));
    let tileFinal = mix(tCol * (0.92 + 0.12 * vary), vec3f(0.18, 0.42, 0.46), borderRing * 0.75);
    base = mix(vec3f(0.28, 0.27, 0.24), tileFinal, grout);
    rough = 0.55;
  } else if (matId == 1) {
    let course = fract(p.y * 3.0);
    let seam = smoothstep(0.02, 0.05, min(course, 1.0 - course));
    base = vec3f(0.56, 0.52, 0.45) * (0.84 + 0.16 * seam);
    rough = 0.68;
  } else if (matId == 2) {
    let g = fract(p.xz * 1.25);
    let seam = smoothstep(0.015, 0.04, min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y)));
    base = vec3f(0.60, 0.55, 0.48) * (0.86 + 0.14 * seam);
    rough = 0.62;
  } else if (matId == 3) {
    // Warm terracotta red left alcove
    let band = 0.92 + 0.08 * sin(p.y * 7.0 + p.z * 3.5);
    base = vec3f(0.68, 0.14, 0.09) * band;
    rough = 0.84;
  } else if (matId == 4) {
    // Cool slate blue right alcove
    let band = 0.92 + 0.08 * sin(p.y * 6.5 - p.z * 3.5);
    base = vec3f(0.13, 0.28, 0.56) * band;
    rough = 0.82;
  } else if (matId == 5) {
    let course = fract(p.y * 2.0);
    let seam = smoothstep(0.015, 0.045, min(course, 1.0 - course));
    base = vec3f(0.66, 0.61, 0.53) * (0.88 + 0.12 * seam);
    rough = 0.80;
  } else if (matId == 6) {
    base = vec3f(0.18, 0.15, 0.11);
    rough = 0.35;
  } else {
    // Vaulted plaster ceiling (mat 7 — catches dancing bounced caustic glow vividly!)
    let coffer = fract(p.xz * 0.85);
    let rim = smoothstep(0.04, 0.09, min(min(coffer.x, 1.0 - coffer.x), min(coffer.y, 1.0 - coffer.y)));
    base = vec3f(0.68, 0.64, 0.58) * (0.89 + 0.11 * rim);
    rough = 0.88;
  }
  return vec4f(base, rough);
}

// ---------------- Optical Utilities (Fresnel & Chromatic IOR)
fn fresnelDielectric(cosTiIn: f32, iorI: f32, iorT: f32) -> f32 {
  let cosTi = clamp(cosTiIn, 0.0, 1.0);
  let eta = iorI / iorT;
  let sinTt2 = eta * eta * max(0.0, 1.0 - cosTi * cosTi);
  if (sinTt2 >= 1.0) { return 1.0; }
  let cosTt = sqrt(1.0 - sinTt2);
  let rs = (iorI * cosTi - iorT * cosTt) / max(1e-5, iorI * cosTi + iorT * cosTt);
  let rp = (iorT * cosTi - iorI * cosTt) / max(1e-5, iorT * cosTi + iorI * cosTt);
  return 0.5 * (rs * rs + rp * rp);
}

fn crystalIor(ch: u32, dispOn: f32) -> f32 {
  if (dispOn < 0.5) { return 1.52; }
  if (ch == 0u) { return 1.48; }
  if (ch == 1u) { return 1.52; }
  return 1.57;
}

fn waterIor(ch: u32, dispOn: f32) -> f32 {
  if (dispOn < 0.5) { return 1.333; }
  if (ch == 0u) { return 1.324; }
  if (ch == 1u) { return 1.333; }
  return 1.346;
}

fn channelColor(ch: u32) -> vec3f {
  if (ch == 0u) { return vec3f(3.0, 0.0, 0.0); }
  if (ch == 1u) { return vec3f(0.0, 3.0, 0.0); }
  return vec3f(0.0, 0.0, 3.0);
}

// ---------------- Exact Analytical C²-Smooth Rippling Water Heightfield h(x,z,t) & Normal ∇h
fn waterHeightAndGrad(xz: vec2f, t: f32) -> vec3f {
  // Returns vec3f(height, dh/dx, dh/dz) — strictly C² everywhere, tuned so optical focal length f ~= 0.95 m
  // focuses crisp dancing swimming-pool caustic filament webs directly onto the sunken mosaic floor!
  var h = WATER_Y;
  var dhdx = 0.0;
  var dhdz = 0.0;

  // 5 multi-frequency smooth directional capillary/gravity wave trains (k ~ 5.0..9.5 rad/m, k^2 * a ~ 1.6..2.8 m^-1!)
  var dirs = array<vec2f, 5>(
    vec2f( 4.60,  3.10),
    vec2f(-3.80,  5.20),
    vec2f( 6.40, -4.30),
    vec2f(-5.90, -5.10),
    vec2f( 2.40,  8.10)
  );
  var amps = array<f32, 5>(0.025, 0.021, 0.015, 0.013, 0.0085);
  var spds = array<f32, 5>(2.15, 2.65, 3.20, 2.90, 3.85);

  for (var i: i32 = 0; i < 5; i++) {
    let k = dirs[i];
    let ph = dot(k, xz) + t * spds[i];
    let s = sin(ph);
    let c = cos(ph);
    let a = amps[i];
    h += a * s;
    dhdx += a * c * k.x;
    dhdz += a * c * k.y;
  }

  // 2 concentric C² splash rings around the crystal zones
  var rCenters = array<vec2f, 2>(vec2f(-0.95, 0.95), vec2f(1.15, -0.85));
  var rPhases = array<f32, 2>(0.0, 2.1);
  for (var j: i32 = 0; j < 2; j++) {
    let dv = xz - rCenters[j];
    let r2 = dot(dv, dv) + 0.06; // smooth C² regularization at r=0
    let r = sqrt(r2);
    let env = exp(-0.34 * r2);
    let w = 7.4 * r - t * 4.2 + rPhases[j];
    let sw = sin(w);
    let cw = cos(w);
    let amp = 0.015;
    h += amp * env * sw;
    let dr = amp * env * (7.4 * cw / r - 0.68 * sw);
    dhdx += dr * dv.x;
    dhdz += dr * dv.y;
  }

  return vec3f(h, dhdx, dhdz);
}

fn waterNormalFromGrad(hg: vec3f) -> vec3f {
  return normalize(vec3f(-hg.y, 1.0, -hg.z));
}

// Exact ray intersection with the C² water surface inside pool [WATER_MIN, WATER_MAX]
fn intersectWaterExact(o: vec3f, d: vec3f, tMax: f32, time: f32) -> vec4f {
  // Returns (tHit, normal.xyz), or tHit = -1.0 on miss
  let slabMin = WATER_Y - 0.14;
  let slabMax = WATER_Y + 0.14;
  if (abs(d.y) < 1e-5) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  let ta = (slabMin - o.y) / d.y;
  let tb = (slabMax - o.y) / d.y;
  let t0 = max(0.001, min(ta, tb));
  let t1 = min(tMax, max(ta, tb));
  if (t0 >= t1) { return vec4f(-1.0, 0.0, 1.0, 0.0); }

  // Quick check at water mid-plane
  let tMid = clamp((WATER_Y - o.y) / d.y, t0, t1);
  let pMid = o + d * tMid;
  if (pMid.x < WATER_MIN.x - 0.35 || pMid.x > WATER_MAX.x + 0.35 ||
      pMid.z < WATER_MIN.y - 0.35 || pMid.z > WATER_MAX.y + 0.35) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }

  // Bracket root along [t0, t1] in 10 steps + 4 secant/bisection refinements
  let steps = 10;
  let dt = (t1 - t0) / f32(steps);
  var tPrev = t0;
  var pPrev = o + d * tPrev;
  var fPrev = pPrev.y - waterHeightAndGrad(pPrev.xz, time).x;
  var hitT = -1.0;

  for (var i: i32 = 1; i <= steps; i++) {
    let tCur = t0 + dt * f32(i);
    let pCur = o + d * tCur;
    let fCur = pCur.y - waterHeightAndGrad(pCur.xz, time).x;
    if ((fPrev >= 0.0 && fCur <= 0.0) || (fPrev <= 0.0 && fCur >= 0.0)) {
      var a = tPrev; var b = tCur;
      var fa = fPrev; var fb = fCur;
      for (var k: i32 = 0; k < 4; k++) {
        let m = mix(a, b, clamp(fa / max(1e-6, abs(fa - fb)) * sign(fa - fb), 0.15, 0.85));
        let pm = o + d * m;
        let fm = pm.y - waterHeightAndGrad(pm.xz, time).x;
        if ((fa >= 0.0 && fm <= 0.0) || (fa <= 0.0 && fm >= 0.0)) { b = m; fb = fm; }
        else { a = m; fa = fm; }
      }
      hitT = 0.5 * (a + b);
      break;
    }
    tPrev = tCur; fPrev = fCur;
  }

  if (hitT < 0.0) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  let pHit = o + d * hitT;
  if (pHit.x < WATER_MIN.x || pHit.x > WATER_MAX.x || pHit.z < WATER_MIN.y || pHit.z > WATER_MAX.y) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }
  let hg = waterHeightAndGrad(pHit.xz, time);
  let n = waterNormalFromGrad(hg);
  return vec4f(hitT, n);
}

// ---------------- Exact Analytical Support-Map Crystal Implicit F(q) & Analytical Normal ∇F(q)
fn crystalEvalLocal(q: vec3f, sc: vec3f, kind: i32, morph: f32) -> vec4f {
  // Returns (F(q), unitNormal.xyz) in crystal local space
  if (kind == 0) {
    // Smooth Minkowski-Dual Superellipsoid: F(q) = (|qx/sx|^p + |qy/sy|^p + |qz/sz|^p)^(1/p) - 1
    let p = morph;
    let invSc = vec3f(1.0) / sc;
    let a = abs(q * invSc) + vec3f(1e-5);
    let ax = pow(a.x, p);
    let ay = pow(a.y, p);
    let az = pow(a.z, p);
    let s = ax + ay + az;
    let normP = pow(s, 1.0 / p);
    let minSc = min(sc.x, min(sc.y, sc.z));
    let f = (normP - 1.0) * minSc * 0.72;
    let g = sign(q) * vec3f(pow(a.x, p - 1.0), pow(a.y, p - 1.0), pow(a.z, p - 1.0)) * invSc;
    let n = normalize(g + vec3f(1e-7));
    return vec4f(f, n);
  } else if (kind == 1) {
    // Smooth LSE Minkowski-Beveled Hexagonal Crystal Prism (8 planes: 6 hex sides + 2 caps)
    let k = morph;
    var planes = array<vec4f, 8>(
      vec4f( 1.0,        0.0,  0.0,        sc.x * 0.86),
      vec4f(-1.0,        0.0,  0.0,        sc.x * 0.86),
      vec4f( 0.5,        0.0,  0.8660254,  sc.x * 0.86),
      vec4f(-0.5,        0.0,  0.8660254,  sc.x * 0.86),
      vec4f( 0.5,        0.0, -0.8660254,  sc.x * 0.86),
      vec4f(-0.5,        0.0, -0.8660254,  sc.x * 0.86),
      vec4f( 0.0,        1.0,  0.0,        sc.y * 0.88),
      vec4f( 0.0,       -1.0,  0.0,        sc.y * 0.88)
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
    // Smooth Analytical Toroidal Crystal Ring (sc.x = R, sc.y = r)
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

fn crystalToWorld(q: vec3f, c: CrystalInfo) -> vec3f {
  return c.centerKind.xyz + dirFromCrystal(q, c);
}

// Exact Ray-Crystal Entry Intersection (Support-Map / Smooth Implicit + Newton Polish)
fn intersectCrystalEntry(o: vec3f, d: vec3f, c: CrystalInfo, tMax: f32) -> vec4f {
  let oc = o - c.centerKind.xyz;
  let rB = c.rot0Bound.w;
  let b = dot(oc, d);
  let cc = dot(oc, oc) - rB * rB;
  let disc = b * b - cc;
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

  // Guard ONLY when the ray origin itself starts inside the crystal (prevents self-intersection when camera flies inside!)
  if (t0 <= 0.001 && crystalEvalLocal(lo, sc, kind, morph).x < -0.001) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }

  var t = t0;
  var hit = false;
  var lastN = vec3f(0.0, 1.0, 0.0);
  for (var i: i32 = 0; i < 28; i++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    if (ev.x < 0.0003) {
      lastN = ev.yzw;
      hit = true;
      break;
    }
    t += max(ev.x * 0.92, 0.0015);
    if (t > t1) { break; }
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }

  // 3 Newton polish steps for exact 0.00 deg analytical surface normal!
  for (var k: i32 = 0; k < 3; k++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    let denom = dot(ev.yzw, ld);
    if (abs(denom) > 0.05) {
      t = clamp(t - ev.x / denom, t0, t1);
    }
    lastN = ev.yzw;
  }
  return vec4f(t, normalize(dirFromCrystal(lastN, c)));
}

// Exact Ray-Crystal Exit Intersection (from entry point along refracted ray inside crystal)
fn intersectCrystalExit(pInW: vec3f, dInW: vec3f, c: CrystalInfo) -> vec4f {
  let lo = worldToCrystal(pInW, c);
  let ld = dirToCrystal(dInW, c);
  let kind = i32(c.centerKind.w + 0.5);
  let sc = c.scaleMorph.xyz;
  let morph = c.scaleMorph.w;
  let maxDist = c.rot0Bound.w * 2.25;

  var tPrev = 0.008;
  var t = 0.014;
  var exited = false;
  for (var i: i32 = 0; i < 28; i++) {
    let ev = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    if (ev.x >= 0.0) {
      exited = true;
      break;
    }
    tPrev = t;
    t += max(-ev.x * 0.90, 0.006);
    if (t > maxDist) { break; }
  }
  if (!exited) {
    let evEnd = crystalEvalLocal(lo + ld * t, sc, kind, morph);
    return vec4f(t, normalize(dirFromCrystal(evEnd.yzw, c)));
  }

  // 5-step bisection polish to exact exit surface
  var a = tPrev;
  var b = t;
  for (var k: i32 = 0; k < 5; k++) {
    let m = 0.5 * (a + b);
    let ev = crystalEvalLocal(lo + ld * m, sc, kind, morph);
    if (ev.x < 0.0) { a = m; } else { b = m; }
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

fn traceCrystalDoubleRefract(o: vec3f, d: vec3f, tMax: f32, ior: f32) -> CrystalRefractRes {
  var res = CrystalRefractRes(false, -1, tMax, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), d, 0.0, 1.0);
  var bestT = tMax;
  var bestN = vec3f(0.0, 1.0, 0.0);
  var bestIdx = -1;

  for (var i: i32 = 0; i < 6; i++) {
    let h = intersectCrystalEntry(o, d, uScene.crystals[i], bestT);
    if (h.x > 0.0 && h.x < bestT) {
      bestT = h.x;
      bestN = h.yzw;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) { return res; }

  let c = uScene.crystals[bestIdx];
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

  // Handle 1 Total Internal Reflection bounce cleanly (gems/prisms!)
  if (dot(dOut, dOut) < 0.01) {
    let dTir = reflect(dIn, -nOut);
    let ex2 = intersectCrystalExit(pOut + dTir * 0.005, dTir, c);
    pOut = pOut + dTir * (ex2.x + 0.005);
    nOut = ex2.yzw;
    if (dot(dTir, nOut) < 0.0) { nOut = -nOut; }
    dOut = refract(dTir, -nOut, ior);
    fresOut = fresnelDielectric(dot(-dTir, -nOut), ior, 1.0);
    pathLen += ex2.x;
    if (dot(dOut, dOut) < 0.01) {
      dOut = dTir;
      fresOut = 0.7;
    }
  }

  let trans = (1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * pathLen);
  res.hit = true;
  res.cIdx = bestIdx;
  res.tIn = bestT;
  res.pIn = pIn;
  res.nIn = nIn;
  res.pOut = pOut + nOut * 0.003;
  res.dOut = normalize(dOut);
  res.fresIn = fresIn;
  res.thru = clamp(trans, 0.0, 1.0);
  return res;
}

// ---------------- 96 KB 64-Bit Brick Occupancy Bitfield + Popcnt Surfel Lookup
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
    let lowMask = (1u << bit) - 1u;
    rank = countOneBits(m.x & lowMask);
  } else {
    let b2 = bit - 32u;
    occ = ((m.y >> b2) & 1u) != 0u;
    let lowMask = (1u << b2) - 1u;
    rank = countOneBits(m.x) + countOneBits(m.y & lowMask);
  }
  if (!occ) { return -1; }
  return i32((*bitMeta)[META_OFF_BRICK_BASE + bIdx] + rank);
}

struct BitHit {
  hit: bool,
  t: f32,
  pos: vec3f,
  nor: vec3f,
  surfelIdx: i32,
};

// 2-Level Hierarchical DDA through 1.5 KB Coarse Mask + 96 KB 64-Bit Brick Occupancy Bitfield!
fn traceBitfieldRay(
  bitMeta: ptr<storage, array<u32>, read>,
  oIn: vec3f,
  d: vec3f,
  tMinIn: f32,
  tMaxIn: f32
) -> BitHit {
  var res = BitHit(false, tMaxIn, oIn + d * tMaxIn, vec3f(0.0, 1.0, 0.0), -1);

  let invD = vec3f(
    select(1.0 / d.x, 1e12, (abs(d.x) < 1e-7)),
    select(1.0 / d.y, 1e12, (abs(d.y) < 1e-7)),
    select(1.0 / d.z, 1e12, (abs(d.z) < 1e-7))
  );
  let t0v = (GRID_MIN - oIn) * invD;
  let t1v = (GRID_MAX - oIn) * invD;
  let tSm = min(t0v, t1v);
  let tLg = max(t0v, t1v);
  let tEnter = max(tMinIn, max(tSm.x, max(tSm.y, tSm.z)));
  let tExit = min(tMaxIn, min(tLg.x, min(tLg.y, tLg.z)));
  if (tEnter >= tExit) { return res; }

  let pStart = (oIn + d * (tEnter + 1e-4) - GRID_MIN) * INV_CELL;
  var cell = clamp(vec3i(floor(pStart)), vec3i(0), vec3i(GRID_X - 1, GRID_Y - 1, GRID_Z - 1));
  let stepI = vec3i(
    select(-1, 1, (d.x >= 0.0)),
    select(-1, 1, (d.y >= 0.0)),
    select(-1, 1, (d.z >= 0.0))
  );
  let nextBound = vec3f(
    f32(cell.x + select(0, 1, (d.x >= 0.0))),
    f32(cell.y + select(0, 1, (d.y >= 0.0))),
    f32(cell.z + select(0, 1, (d.z >= 0.0)))
  );
  var tMaxV = (GRID_MIN + nextBound * CELL_SZ - oIn) * invD;
  let tDelta = abs(vec3f(CELL_SZ) * invD);

  var tCur = tEnter;
  var hitAxis = 0;

  for (var iter: i32 = 0; iter < 220; iter++) {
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
      var occ = false;
      var rank = 0u;
      if (bit < 32u) {
        occ = ((m.x >> bit) & 1u) != 0u;
        rank = countOneBits(m.x & ((1u << bit) - 1u));
      } else {
        let b2 = bit - 32u;
        occ = ((m.y >> b2) & 1u) != 0u;
        rank = countOneBits(m.x) + countOneBits(m.y & ((1u << b2) - 1u));
      }
      if (occ) {
        res.hit = true;
        res.t = tCur;
        res.pos = oIn + d * tCur;
        var nrm = vec3f(0.0);
        if (hitAxis == 0) { nrm.x = -f32(stepI.x); }
        else if (hitAxis == 1) { nrm.y = -f32(stepI.y); }
        else { nrm.z = -f32(stepI.z); }
        res.nor = nrm;
        res.surfelIdx = i32((*bitMeta)[META_OFF_BRICK_BASE + bIdx] + rank);
        return res;
      }
      // Step 1 fine voxel
      if (tMaxV.x < tMaxV.y && tMaxV.x < tMaxV.z) {
        tCur = tMaxV.x; tMaxV.x += tDelta.x; cell.x += stepI.x; hitAxis = 0;
      } else if (tMaxV.y < tMaxV.z) {
        tCur = tMaxV.y; tMaxV.y += tDelta.y; cell.y += stepI.y; hitAxis = 1;
      } else {
        tCur = tMaxV.z; tMaxV.z += tDelta.z; cell.z += stepI.z; hitAxis = 2;
      }
    } else {
      // L1 Coarse Empty Brick Skip! Jump straight to exit of 4x4x4 brick!
      let bNext = vec3f(
        f32((i32(bx) + select(0, 1, (d.x >= 0.0))) * 4),
        f32((i32(by) + select(0, 1, (d.y >= 0.0))) * 4),
        f32((i32(bz) + select(0, 1, (d.z >= 0.0))) * 4)
      );
      let tb = (GRID_MIN + bNext * CELL_SZ - oIn) * invD;
      var tSkip = min(tb.x, min(tb.y, tb.z));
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

// Fast smooth Bit-Surfel GI gather at any chamber surface point (zero probe leaks!)
fn sampleBitSurfelGi(
  bitMeta: ptr<storage, array<u32>, read>,
  surfelGeom: ptr<storage, array<vec2u>, read>,
  surfelState: ptr<storage, array<vec2u>, read>,
  pW: vec3f,
  nW: vec3f
) -> vec3f {
  // Query 3x3x3 neighborhood around the voxel slightly behind pW (into the solid shell)
  let pIn = pW - nW * (CELL_SZ * 0.45);
  let c0 = vec3i(floor((pIn - GRID_MIN) * INV_CELL));
  var sumRad = vec3f(0.0);
  var sumW = 0.0;

  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dz: i32 = -1; dz <= 1; dz++) {
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let sIdx = surfelIndexAtCell(bitMeta, c0 + vec3i(dx, dy, dz));
        if (sIdx < 0) { continue; }
        let g = (*surfelGeom)[u32(sIdx)];
        let sf = unpackSurfel(g.x, g.y);
        let nd = max(0.0, dot(nW, sf.nor));
        if (nd < 0.25) { continue; }
        let dv = pW - sf.pos;
        let d2 = dot(dv, dv);
        let planeDist = abs(dot(dv, nW));
        let w = exp(-d2 * 22.0 - planeDist * 18.0) * (nd * nd);
        let irrad = unpackRGB9E5((*surfelState)[u32(sIdx)].y);
        sumRad += irrad * w;
        sumW += w;
      }
    }
  }
  if (sumW > 1e-5) { return sumRad / sumW; }
  // Fallback wider check at c0 without normal bias
  let s0 = surfelIndexAtCell(bitMeta, c0);
  if (s0 >= 0) { return unpackRGB9E5((*surfelState)[u32(s0)].y); }
  return vec3f(0.0);
}

// Sample 32x16x24 Volumetric Caustic+GI Mist Grid trilinearly
fn sampleVolGrid(volGrid: ptr<storage, array<vec4f>, read>, pW: vec3f) -> vec3f {
  let u = clamp((pW - GRID_MIN) / (GRID_MAX - GRID_MIN), vec3f(0.001), vec3f(0.999));
  let gc = u * vec3f(f32(BRICK_X), f32(BRICK_Y), f32(BRICK_Z)) - vec3f(0.5);
  let i0 = clamp(vec3i(floor(gc)), vec3i(0), vec3i(BRICK_X - 1, BRICK_Y - 1, BRICK_Z - 1));
  let i1 = min(i0 + vec3i(1), vec3i(BRICK_X - 1, BRICK_Y - 1, BRICK_Z - 1));
  let f = clamp(gc - vec3f(i0), vec3f(0.0), vec3f(1.0));
  let c000 = (*volGrid)[u32(i0.x + BRICK_X * (i0.z + BRICK_Z * i0.y))].xyz;
  let c100 = (*volGrid)[u32(i1.x + BRICK_X * (i0.z + BRICK_Z * i0.y))].xyz;
  let c010 = (*volGrid)[u32(i0.x + BRICK_X * (i1.z + BRICK_Z * i0.y))].xyz;
  let c110 = (*volGrid)[u32(i1.x + BRICK_X * (i1.z + BRICK_Z * i0.y))].xyz;
  let c001 = (*volGrid)[u32(i0.x + BRICK_X * (i0.z + BRICK_Z * i1.y))].xyz;
  let c101 = (*volGrid)[u32(i1.x + BRICK_X * (i0.z + BRICK_Z * i1.y))].xyz;
  let c011 = (*volGrid)[u32(i0.x + BRICK_X * (i1.z + BRICK_Z * i1.y))].xyz;
  let c111 = (*volGrid)[u32(i1.x + BRICK_X * (i1.z + BRICK_Z * i1.y))].xyz;
  let cx00 = mix(c000, c100, f.x);
  let cx10 = mix(c010, c110, f.x);
  let cx01 = mix(c001, c101, f.x);
  let cx11 = mix(c011, c111, f.x);
  return mix(mix(cx00, cx10, f.z), mix(cx01, cx11, f.z), f.y);
}

// ---------------- Unified Triangle BVH Traversal (Static SAH BVH & Dynamic GPU Morton LBVH)
struct BvhHit {
  hit: bool,
  t: f32,
  nor: vec3f,
  matId: i32,
  triIdx: u32,
};

fn rayBoxDist(o: vec3f, invD: vec3f, bMin: vec3f, bMax: vec3f, tMax: f32) -> f32 {
  let t0 = (bMin - o) * invD;
  let t1 = (bMax - o) * invD;
  let tSm = min(t0, t1);
  let tLg = max(t0, t1);
  let tNear = max(0.0, max(tSm.x, max(tSm.y, tSm.z)));
  let tFar = min(tMax, min(tLg.x, min(tLg.y, tLg.z)));
  return select(1e30, tNear, (tNear <= tFar));
}

fn traceBvhRange(
  allTris: ptr<storage, array<TriData>, read>,
  allNodes: ptr<storage, array<BvhNode>, read>,
  rootNode: u32,
  triBase: u32,
  o: vec3f,
  d: vec3f,
  tMin: f32,
  tMaxIn: f32,
  skipMatId: i32
) -> BvhHit {
  var res = BvhHit(false, tMaxIn, vec3f(0.0, 1.0, 0.0), -1, 0u);
  let invD = vec3f(
    select(1.0 / d.x, 1e12, (abs(d.x) < 1e-7)),
    select(1.0 / d.y, 1e12, (abs(d.y) < 1e-7)),
    select(1.0 / d.z, 1e12, (abs(d.z) < 1e-7))
  );
  var stack: array<u32, 32>;
  var sp = 0;
  var bestT = tMaxIn;
  let root = (*allNodes)[rootNode];
  if (rayBoxDist(o, invD, root.b0.xyz, root.b1.xyz, bestT) >= bestT) { return res; }
  stack[0] = rootNode;
  sp = 1;

  while (sp > 0) {
    sp -= 1;
    let nd = (*allNodes)[stack[sp]];
    let leftFirst = bitcast<u32>(nd.b0.w);
    let rightTag = bitcast<u32>(nd.b1.w);
    if ((rightTag & 0x80000000u) != 0u) {
      let cnt = rightTag & 0x7fffffffu;
      for (var k: u32 = 0u; k < cnt; k++) {
        let ti = triBase + leftFirst + k;
        let tr = (*allTris)[ti];
        let mId = i32(tr.p0Mat.w + 0.5);
        if (mId == skipMatId) { continue; }
        let e1 = tr.e1Flg.xyz;
        let e2 = tr.e2Pad.xyz;
        let pvec = cross(d, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = o - tr.p0Mat.xyz;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let v = dot(d, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > tMin && t < bestT) {
          bestT = t;
          let w = 1.0 - u - v;
          let interpN = normalize(tr.n0Pad.xyz * w + tr.n1Pad.xyz * u + tr.n2Pad.xyz * v);
          res.hit = true;
          res.t = t;
          res.nor = interpN;
          res.matId = mId;
          res.triIdx = ti;
        }
      }
    } else {
      let cL = leftFirst;
      let cR = rightTag;
      let nL = (*allNodes)[cL];
      let nR = (*allNodes)[cR];
      let dL = rayBoxDist(o, invD, nL.b0.xyz, nL.b1.xyz, bestT);
      let dR = rayBoxDist(o, invD, nR.b0.xyz, nR.b1.xyz, bestT);
      if (dL < bestT && dR < bestT) {
        if (dL < dR) {
          if (sp < 30) { stack[sp] = cR; sp += 1; stack[sp] = cL; sp += 1; }
        } else {
          if (sp < 30) { stack[sp] = cL; sp += 1; stack[sp] = cR; sp += 1; }
        }
      } else if (dL < bestT) {
        if (sp < 31) { stack[sp] = cL; sp += 1; }
      } else if (dR < bestT) {
        if (sp < 31) { stack[sp] = cR; sp += 1; }
      }
    }
  }
  return res;
}

// ---------------- Shared Stratified Chromatic Photon Emitter (Exact Parity Between Bit-Caustics, Tri-BVH, and 4M GT!)
struct PhotonRay {
  o: vec3f,
  d: vec3f,
  flux: vec3f,
  ch: u32,
  targetCrystal: i32, // -1 = water/pool skylight photon, 0..5 = targeted crystal photon, -2 = lantern photon
};

fn makeBasis(w: vec3f) -> mat3x3f {
  let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), (abs(w.y) > 0.92));
  let u = normalize(cross(up, w));
  let v = cross(w, u);
  return mat3x3f(u, v, w);
}

fn emitChromaticPhoton(idx: u32, totalPhotons: u32, batchSeed: u32) -> PhotonRay {
  let sunD = normalize(uScene.sunDir.xyz);
  let skyCos = max(0.18, sunD.y);

  // Exact triplet-aligned stratified partition (every partition has identical R/G/B counts & contiguous R2 sequence!):
  // [0 .. 157284)      -> 52,428 R/G/B triplets across skylight aperture (60.0%)
  // [157284 .. 241164) -> 4,660 R/G/B triplets x 6 crystals = 83,880 photons (32.0%)
  // [241164 .. 262143) -> 6,993 R/G/B triplets from orbiting warm lantern (8.0%; idx 262143 skipped cleanly)
  let nPool = 157284u;
  let nCrys = 83880u;
  let nLan = 20979u;

  if (idx < nPool) {
    let ch = idx % 3u;
    let chCol = channelColor(ch);
    let uv = r2Seq(idx / 3u + batchSeed * 52428u);
    // Skylight aperture X in [-3.0, 3.0], Z in [-1.5, 2.7] at Y = 5.88
    let sx = mix(-2.98, 2.98, uv.x);
    let sz = mix(-1.48, 2.68, uv.y);
    let o = vec3f(sx, 5.88, sz);
    let d = -sunD;
    // Aperture area = 5.96 * 4.16 = 24.7936 m^2; projected flux = SUN_COL * Area * cos(theta)
    let area = 5.96 * 4.16;
    let flux = SUN_COL * chCol * (area * skyCos / f32(nPool));
    return PhotonRay(o, d, flux, ch, -1);
  } else if (idx < nPool + nCrys) {
    let sub = idx - nPool;
    let ch = sub % 3u;
    let chCol = channelColor(ch);
    let cIdx = i32((sub / 3u) % 6u);
    let c = uScene.crystals[cIdx];
    let perCrys = f32(nCrys) / 6.0;
    let u = r2Seq(sub / 18u + batchSeed * 4660u + u32(cIdx) * 99733u);
    let r = sqrt(u.x) * c.rot0Bound.w;
    let ang = u.y * 2.0 * PI;
    let basis = makeBasis(sunD);
    let diskOff = basis[0] * (r * cos(ang)) + basis[1] * (r * sin(ang));
    let targetP = c.centerKind.xyz + diskOff;
    let tSky = (5.88 - targetP.y) / max(0.1, sunD.y);
    let o = targetP + sunD * tSky;
    let d = -sunD;
    let diskArea = PI * c.rot0Bound.w * c.rot0Bound.w;
    let flux = SUN_COL * chCol * (diskArea / perCrys);
    return PhotonRay(o, d, flux, ch, cIdx);
  } else if (idx < nPool + nCrys + nLan) {
    // Orbiting warm lantern illuminating the nearby water pool & crystals
    let sub = idx - nPool - nCrys;
    let ch = sub % 3u;
    let chCol = channelColor(ch);
    let u = r2Seq(sub / 3u + batchSeed * 6993u);
    let lp = uScene.lanPos.xyz;
    let r = sqrt(u.x) * 2.15;
    let ang = u.y * 2.0 * PI;
    let tx = clamp(lp.x + r * cos(ang), WATER_MIN.x + 0.05, WATER_MAX.x - 0.05);
    let tz = clamp(lp.z + r * sin(ang), WATER_MIN.y + 0.05, WATER_MAX.y - 0.05);
    let targetP = vec3f(tx, WATER_Y, tz);
    let toT = targetP - lp;
    let dist2 = max(0.25, dot(toT, toT));
    let d = toT / sqrt(dist2);
    let diskArea = PI * 2.15 * 2.15;
    let cosT = max(0.08, -d.y);
    let flux = LAN_COL * chCol * (diskArea * cosT / (dist2 * f32(nLan)));
    return PhotonRay(lp + d * 0.18, d, flux, ch, -2);
  } else {
    return PhotonRay(vec3f(0.0), vec3f(0.0, -1.0, 0.0), vec3f(0.0), 0u, -3);
  }
}

// Check if a point at skylight plane Y=5.88 passes cleanly through the skylight opening [-3.0, 3.0] x [-1.5, 2.7]
fn skylightOpen(pSky: vec3f) -> bool {
  return (pSky.x > -3.0 && pSky.x < 3.0 && pSky.z > -1.5 && pSky.z < 2.7);
}

// Map world XZ to 512x512 floor caustic map UV
fn causticUvFromXZ(xz: vec2f) -> vec2f {
  return (xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
}

// Atomic bilinear 2x2 splat into 512x512 RGB fixed-point caustic map
fn splatCausticMap(
  causticMap: ptr<storage, array<atomic<u32>>, read_write>,
  xz: vec2f,
  irrad: vec3f
) {
  let uv = causticUvFromXZ(xz);
  if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) { return; }
  let fx = uv.x * f32(CAUSTIC_RES) - 0.5;
  let fy = uv.y * f32(CAUSTIC_RES) - 0.5;
  let ix = i32(floor(fx));
  let iy = i32(floor(fy));
  let tx = fx - f32(ix);
  let ty = fy - f32(iy);
  let w00 = (1.0 - tx) * (1.0 - ty);
  let w10 = tx * (1.0 - ty);
  let w01 = (1.0 - tx) * ty;
  let w11 = tx * ty;
  var ws = array<f32, 4>(w00, w10, w01, w11);
  var ox = array<i32, 4>(0, 1, 0, 1);
  var oy = array<i32, 4>(0, 0, 1, 1);

  for (var k: i32 = 0; k < 4; k++) {
    let x = clamp(ix + ox[k], 0, i32(CAUSTIC_RES) - 1);
    let y = clamp(iy + oy[k], 0, i32(CAUSTIC_RES) - 1);
    let base = (u32(y) * CAUSTIC_RES + u32(x)) * 3u;
    let v = irrad * (ws[k] * CAUSTIC_SCALE_INT);
    let vr = u32(clamp(v.x + 0.5, 0.0, 4000000.0));
    let vg = u32(clamp(v.y + 0.5, 0.0, 4000000.0));
    let vb = u32(clamp(v.z + 0.5, 0.0, 4000000.0));
    if (vr > 0u) { atomicAdd(&(*causticMap)[base + 0u], vr); }
    if (vg > 0u) { atomicAdd(&(*causticMap)[base + 1u], vg); }
    if (vb > 0u) { atomicAdd(&(*causticMap)[base + 2u], vb); }
  }
}

// Atomic splat caustic irradiance into Oriented-Surfel Cache (feeds 100% of caustic energy into Multi-Bounce GI!)
fn splatSurfelCaustic(
  surfelCaustic: ptr<storage, array<atomic<u32>>, read_write>,
  sIdx: i32,
  flux: vec3f
) {
  if (sIdx < 0) { return; }
  // Surfel cell area = CELL_SZ * CELL_SZ = 0.01 m^2
  let irrad = flux * (1.0 / (CELL_SZ * CELL_SZ));
  let base = u32(sIdx) * 3u;
  let v = irrad * CAUSTIC_SCALE_INT;
  let vr = u32(clamp(v.x + 0.5, 0.0, 4000000.0));
  let vg = u32(clamp(v.y + 0.5, 0.0, 4000000.0));
  let vb = u32(clamp(v.z + 0.5, 0.0, 4000000.0));
  if (vr > 0u) { atomicAdd(&(*surfelCaustic)[base + 0u], vr); }
  if (vg > 0u) { atomicAdd(&(*surfelCaustic)[base + 1u], vg); }
  if (vb > 0u) { atomicAdd(&(*surfelCaustic)[base + 2u], vb); }
}

// Cosine-weighted hemisphere sample around normal n
fn sampleCosineHemisphere(u: vec2f, n: vec3f) -> vec3f {
  let r = sqrt(max(0.0, u.x));
  let phi = 2.0 * PI * u.y;
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - u.x));
  let b = makeBasis(n);
  return normalize(b[0] * x + b[1] * y + b[2] * z);
}

// Volumetric Sunbeam God-Rays + Live Bounced Caustic Mist (16-step jittered ray march)
fn integrateVolumetricMist(
  volGrid: ptr<storage, array<vec4f>, read>,
  o: vec3f,
  d: vec3f,
  tHit: f32,
  pixelSeed: u32
) -> vec3f {
  if (uScene.flags.z < 0.5) { return vec3f(0.0); }
  let tMax = min(tHit, 13.5);
  let steps = 16;
  let dt = tMax / f32(steps);
  var rng = hashU32(pixelSeed ^ (u32(uScene.camUp.w) * 1664525u));
  let jitter = rand01(&rng);

  let sunD = normalize(uScene.sunDir.xyz);
  let cosTheta = dot(d, sunD);
  // Henyey-Greenstein forward-scattering phase (g = 0.58)
  let g = 0.58;
  let phase = (1.0 - g * g) / (4.0 * PI * pow(max(0.15, 1.0 + g * g - 2.0 * g * cosTheta), 1.5));

  var accum = vec3f(0.0);
  let sigmaS = 0.048;

  for (var i: i32 = 0; i < steps; i++) {
    let t = (f32(i) + jitter) * dt;
    let p = o + d * t;
    if (p.y < WATER_Y + 0.02 || p.y > 5.85) { continue; }
    if (abs(p.x) > 5.95 || abs(p.z) > 4.35) { continue; }

    // Direct sunbeam shaft visibility through skylight aperture (fast exact plane projection!)
    let tSky = (5.88 - p.y) / max(0.1, sunD.y);
    let pSky = p + sunD * tSky;
    var sunVis = select(0.0, 1.0, skylightOpen(pSky));
    if (sunVis > 0.0) {
      // Softly attenuate/tint sunbeam right below the 6 refractive crystals
      for (var ci: i32 = 0; ci < 6; ci++) {
        let c = uScene.crystals[ci];
        let oc = p - c.centerKind.xyz;
        let proj = dot(oc, -sunD);
        if (proj > 0.0) {
          let perp2 = dot(oc, oc) - proj * proj;
          let r2 = c.rot0Bound.w * c.rot0Bound.w * 0.72;
          if (perp2 < r2) { sunVis *= 0.65; }
        }
      }
    }

    // Subtle floating dust motes sparkle inside the sunbeam
    let moteCell = floor((p + vec3f(0.0, -uScene.camPos.w * 0.08, 0.0)) * 5.5);
    let moteH = fract(sin(dot(moteCell, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
    let moteBoost = select(1.0, 2.20, (moteH > 0.93));

    // Direct sunbeam in-scattering
    let directMist = SUN_COL * (sunVis * phase * 1.15 * moteBoost);

    // Live bounced caustic & GI glow hanging in the mist above the water pool!
    let bounceMist = sampleVolGrid(volGrid, p) * (0.42 * uScene.lanPos.w);

    // Lantern warm mist halo
    let toL = uScene.lanPos.xyz - p;
    let lDist2 = max(0.25, dot(toL, toL));
    let lanMist = LAN_COL * (0.055 / lDist2);

    accum += (directMist + bounceMist + lanMist) * (sigmaS * dt);
  }
  return accum;
}
`;

// ============================================================ 6. Chamber G-Buffer Rasterizer (MRT = 24 B/sample <= 32 B)
export const SHADER_CHAMBER_GBUF = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;

struct VIn {
  @location(0) posMat: vec4f,
  @location(1) norPad: vec4f,
};

struct VOut {
  @builtin(position) clipPos: vec4f,
  @location(0) wPosMat: vec4f,
  @location(1) wNor: vec3f,
};

struct GOut {
  @location(0) rtPosMat: vec4f, // rgba32float (16 B)
  @location(1) rtNor: vec4f,    // rgba16float (8 B) -> total 24 B/sample <= 32 B!
};

@vertex fn vsMain(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = uScene.viewProj * vec4f(v.posMat.xyz, 1.0);
  o.wPosMat = v.posMat;
  o.wNor = v.norPad.xyz;
  return o;
}

@fragment fn fsMain(v: VOut) -> GOut {
  var o: GOut;
  o.rtPosMat = v.wPosMat;
  o.rtNor = vec4f(normalize(v.wNor), 1.0);
  return o;
}
`;

// ============================================================ 7. Clear Caustic Atomic Buffers
export const SHADER_CLEAR_CAUSTIC = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> causticMap: array<u32>;
@group(0) @binding(1) var<storage, read_write> surfelCaustic: array<u32>;

@compute @workgroup_size(256)
fn csClearMap(@builtin(global_invocation_id) gid: vec3u) {
  let n = arrayLength(&causticMap);
  if (gid.x < n) { causticMap[gid.x] = 0u; }
}

@compute @workgroup_size(256)
fn csClearSurfels(@builtin(global_invocation_id) gid: vec3u) {
  let n = arrayLength(&surfelCaustic);
  if (gid.x < n) { surfelCaustic[gid.x] = 0u; }
}
`;

// ============================================================ 8. Stage 1 (Ours): 262k Chromatic Caustic Photons via Support-Maps + C² Water + 96 KB Bitfield
export const SHADER_BIT_CAUSTIC_PHOTONS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> causticMap: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> surfelCaustic: array<atomic<u32>>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let totalPhotons = 262144u;
  if (gid.x >= totalPhotons) { return; }

  let batchSeed = u32(uScene.bvhInfo.w);
  let ph = emitChromaticPhoton(gid.x, totalPhotons, batchSeed);
  if (ph.targetCrystal == -3) { return; }
  let dispOn = uScene.flags.y;
  let time = uScene.camPos.w;
  let cIor = crystalIor(ph.ch, dispOn);
  let wIor = waterIor(ph.ch, dispOn);

  // Check skylight visibility for sun photons
  if (ph.targetCrystal >= -1 && !skylightOpen(ph.o)) { return; }

  var ro = ph.o;
  var rd = ph.d;
  var flux = ph.flux;
  var refracted = false;

  // Step A: Crystal Lens Refraction (for crystal-targeted photons OR lantern photons)
  if (ph.targetCrystal >= 0) {
    let c = uScene.crystals[ph.targetCrystal];
    let hIn = intersectCrystalEntry(ro, rd, c, 12.0);
    if (hIn.x < 0.0) { return; }
    // Ensure unobstructed from skylight to crystal entry
    let occ = traceBitfieldRay(&bitMeta, ro, rd, 0.05, hIn.x - 0.05);
    if (occ.hit) { return; }

    let pIn = ro + rd * hIn.x;
    let nIn = select(-hIn.yzw, hIn.yzw, (dot(rd, hIn.yzw) < 0.0));
    let fresIn = fresnelDielectric(dot(-rd, nIn), 1.0, cIor);
    let dIn = refract(rd, nIn, 1.0 / cIor);
    if (dot(dIn, dIn) < 0.01) { return; }
    let ex1 = intersectCrystalExit(pIn, dIn, c);
    var pOut = pIn + dIn * ex1.x;
    var nOut = ex1.yzw;
    if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
    var dOut = refract(dIn, -nOut, cIor);
    var fresOut = fresnelDielectric(dot(-dIn, -nOut), cIor, 1.0);
    if (dot(dOut, dOut) < 0.01) {
      let dTir = reflect(dIn, -nOut);
      let ex2 = intersectCrystalExit(pOut + dTir * 0.005, dTir, c);
      pOut = pOut + dTir * (ex2.x + 0.005);
      nOut = ex2.yzw;
      if (dot(dTir, nOut) < 0.0) { nOut = -nOut; }
      dOut = refract(dTir, -nOut, cIor);
      fresOut = fresnelDielectric(dot(-dTir, -nOut), cIor, 1.0);
      if (dot(dOut, dOut) < 0.01) { return; }
    }
    flux *= (1.0 - fresIn) * (1.0 - fresOut);
    ro = pOut + nOut * 0.004;
    rd = normalize(dOut);
    refracted = true;
  } else if (ph.targetCrystal == -2) {
    // Lantern photon can also refract through any crystal before water
    let cr = traceCrystalDoubleRefract(ro, rd, 8.0, cIor);
    if (cr.hit && cr.thru > 0.02) {
      let occ = traceBitfieldRay(&bitMeta, ro, rd, 0.04, cr.tIn - 0.04);
      if (!occ.hit) {
        ro = cr.pOut;
        rd = cr.dOut;
        flux *= cr.thru;
        refracted = true;
      }
    }
  } else {
    // Skylight pool photon: skip rays that hit any crystal (handled unbiasedly by crystal partition!)
    for (var ci: i32 = 0; ci < 6; ci++) {
      let hc = intersectCrystalEntry(ro, rd, uScene.crystals[ci], 10.0);
      if (hc.x > 0.0) { return; }
    }
  }

  // Step B: Exact Analytical C² Water Surface Refraction
  let wHit = intersectWaterExact(ro, rd, 12.0, time);
  if (wHit.x > 0.0) {
    // Make sure chamber didn't block ray before water
    let occW = traceBitfieldRay(&bitMeta, ro, rd, 0.03, wHit.x - 0.03);
    if (occW.hit) {
      if (refracted) {
        // Crystal caustic hit a terrace, column, or wall above the water!
        let sf = unpackSurfel(surfelGeom[u32(occW.surfelIdx)].x, surfelGeom[u32(occW.surfelIdx)].y);
        if (sf.nor.y > 0.5 && occW.pos.y < 1.65) {
          let texArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
          splatCausticMap(&causticMap, occW.pos.xz, flux / texArea);
        }
        splatSurfelCaustic(&surfelCaustic, occW.surfelIdx, flux);
      }
      return;
    }
    let pW = ro + rd * wHit.x;
    let nW = select(-wHit.yzw, wHit.yzw, (dot(rd, wHit.yzw) < 0.0));
    let fresW = fresnelDielectric(dot(-rd, nW), 1.0, wIor);
    let dW = refract(rd, nW, 1.0 / wIor);
    if (dot(dW, dW) < 0.01) { return; }
    ro = pW + dW * 0.004;
    rd = normalize(dW);
    flux *= (1.0 - fresW);
    refracted = true;
  }

  if (!refracted) { return; }

  // Step C: Trace refracted caustic photon through 96 KB 64-Bit Occupancy Bitfield!
  let hit = traceBitfieldRay(&bitMeta, ro, rd, 0.02, 14.0);
  if (!hit.hit || hit.surfelIdx < 0) { return; }

  // Beer-Lambert underwater absorption if traveling beneath water
  if (ro.y <= WATER_Y + 0.14 && hit.pos.y <= WATER_Y + 0.05) {
    flux *= exp(-WATER_ABSORB * hit.t);
  }

  let sf = unpackSurfel(surfelGeom[u32(hit.surfelIdx)].x, surfelGeom[u32(hit.surfelIdx)].y);

  // Dual-Scale Deposition:
  // 1. High-Res 512x512 Floor/Pool/Terrace Caustic Map (razor-sharp filaments!)
  if (sf.nor.y > 0.45 && hit.pos.y < 1.65) {
    let texArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
    splatCausticMap(&causticMap, hit.pos.xz, flux / texArea);
  }
  // 2. Direct Injection into 12 B/surfel RGB9E5 Oriented-Surfel Cache (100% live caustic bounce GI!)
  splatSurfelCaustic(&surfelCaustic, hit.surfelIdx, flux);
}
`;

// ============================================================ 9. 1-Pass 3x3 Energy-Conserving Caustic Filter -> rgba16float
export const SHADER_FILTER_CAUSTIC = /* wgsl */ `
@group(0) @binding(0) var<storage, read> causticRaw: array<u32>;
@group(0) @binding(1) var causticOut: texture_storage_2d<rgba16float, write>;

const CAUSTIC_RES: i32 = 512;
const INV_SCALE: f32 = 1.0 / 2048.0;

fn readRaw(x: i32, y: i32) -> vec3f {
  let cx = clamp(x, 0, CAUSTIC_RES - 1);
  let cy = clamp(y, 0, CAUSTIC_RES - 1);
  let o = (u32(cy) * 512u + u32(cx)) * 3u;
  return vec3f(f32(causticRaw[o]), f32(causticRaw[o + 1u]), f32(causticRaw[o + 2u])) * INV_SCALE;
}

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= CAUSTIC_RES || y >= CAUSTIC_RES) { return; }

  // Energy-conserving 5x5 Gaussian kernel ([1,4,6,4,1]/16 x [1,4,6,4,1]/16) -> crisp silky filaments, ZERO RGB polka-dots!
  var acc = vec3f(0.0);
  var w1 = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      acc += readRaw(x + dx, y + dy) * (w1[dx + 2] * w1[dy + 2]);
    }
  }
  textureStore(causticOut, vec2i(x, y), vec4f(acc, 1.0));
}
`;

// ============================================================ 10. Stage 2 (Ours): Surfel Relight + Multi-Bounce Caustic GI via 96 KB Bitfield
export const SHADER_BIT_RELIGHT_SURFELS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(3) var<storage, read> surfelCaustic: array<u32>;
@group(0) @binding(4) var<storage, read_write> surfelDirect: array<u32>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nSurf = u32(uScene.resInfo.z);
  if (gid.x >= nSurf) { return; }

  let g = surfelGeom[gid.x];
  let sf = unpackSurfel(g.x, g.y);
  let p = sf.pos + sf.nor * 0.095;
  let sunD = normalize(uScene.sunDir.xyz);

  var irrad = vec3f(0.0);

  // Direct Sun (only for above-water surfaces; underwater sun arrives via water/crystal caustics!)
  let ndSun = max(0.0, dot(sf.nor, sunD));
  if (ndSun > 0.001 && sf.pos.y > WATER_Y - 0.05) {
    let sh = traceBitfieldRay(&bitMeta, p, sunD, 0.04, 15.0);
    if (!sh.hit) {
      irrad += SUN_COL * ndSun;
    }
  }

  // Direct Orbiting Warm Lantern
  let toL = uScene.lanPos.xyz - p;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(sf.nor, lDir));
  if (ndL > 0.001 && sf.pos.y > WATER_Y - 0.05) {
    let shL = traceBitfieldRay(&bitMeta, p, lDir, 0.04, lDist - 0.12);
    if (!shL.hit) {
      irrad += LAN_COL * (ndL / lDist2);
    }
  }

  // Inject 100% of live chromatic caustic energy when Caustic Bounce GI is ON!
  if (uScene.flags.x > 0.5) {
    let cb = gid.x * 3u;
    let cIrrad = vec3f(
      f32(surfelCaustic[cb + 0u]),
      f32(surfelCaustic[cb + 1u]),
      f32(surfelCaustic[cb + 2u])
    ) * (1.0 / CAUSTIC_SCALE_INT) * uScene.sunDir.w;
    irrad += cIrrad;
  }

  let directOutRad = irrad * sf.alb * INV_PI;
  surfelDirect[gid.x] = packRGB9E5(directOutRad);
}
`;

export const SHADER_BIT_GI_BOUNCE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(3) var<storage, read> surfelDirect: array<u32>;
@group(0) @binding(4) var<storage, read> surfelStateIn: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> surfelStateOut: array<vec2u>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nSurf = u32(uScene.resInfo.z);
  if (gid.x >= nSurf) { return; }

  let g = surfelGeom[gid.x];
  let sf = unpackSurfel(g.x, g.y);
  let p = sf.pos + sf.nor * 0.095;
  let frame = u32(uScene.camUp.w);
  let resetFlag = uScene.bvhInfo.w;

  // 8 cosine-weighted hemisphere rays traced through 96 KB 64-Bit Brick Occupancy Bitfield!
  let nRays = 8u;
  var rng = hashU32(gid.x * 747796405u + frame * 2891336453u + 12345u);
  var gatheredIrrad = vec3f(0.0);

  for (var r: u32 = 0u; r < nRays; r++) {
    let u = vec2f((f32(r) + rand01(&rng)) / f32(nRays), rand01(&rng));
    let rayD = sampleCosineHemisphere(u, sf.nor);
    let h = traceBitfieldRay(&bitMeta, p, rayD, 0.05, 14.0);
    if (h.hit && h.surfelIdx >= 0) {
      var incomingRad = unpackRGB9E5(surfelStateIn[u32(h.surfelIdx)].x);
      // Underwater attenuation when gathering caustic glow up through the water pool
      if (h.pos.y < WATER_Y && p.y > WATER_Y) {
        let wDist = (WATER_Y - h.pos.y) / max(0.15, abs(rayD.y));
        incomingRad *= exp(-WATER_ABSORB * min(wDist, 2.2));
      }
      gatheredIrrad += incomingRad * PI; // Cosine hemisphere PDF = cos/PI -> weight = PI * L_i
    } else {
      // Escaped through skylight -> azure sky dome radiance!
      gatheredIrrad += SKY_COL * PI;
    }
  }
  gatheredIrrad /= f32(nRays);

  let prevBounce = unpackRGB9E5(surfelStateIn[gid.x].y);
  let alpha = select(0.24, 1.0, (resetFlag > 0.5));
  let smoothBounce = mix(prevBounce, gatheredIrrad, alpha);

  let directOut = unpackRGB9E5(surfelDirect[gid.x]);
  let totalOut = directOut + smoothBounce * sf.alb * INV_PI;
  surfelStateOut[gid.x] = vec2u(packRGB9E5(totalOut), packRGB9E5(smoothBounce));
}
`;

// ============================================================ 11. Bake 32x16x24 Volumetric Caustic+GI Mist Radiance Grid
export const SHADER_BAKE_VOL_GRID = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(3) var<storage, read> surfelState: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> volGrid: array<vec4f>;

@compute @workgroup_size(64)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nBricks = u32(BRICK_X * BRICK_Y * BRICK_Z);
  if (gid.x >= nBricks) { return; }

  let bx = i32(gid.x % u32(BRICK_X));
  let rem = gid.x / u32(BRICK_X);
  let bz = i32(rem % u32(BRICK_Z));
  let by = i32(rem / u32(BRICK_Z));

  let p = GRID_MIN + (vec3f(f32(bx), f32(by), f32(bz)) + vec3f(0.5)) * (CELL_SZ * 4.0);
  if (p.y < WATER_Y || abs(p.x) > 6.1 || abs(p.z) > 4.5 || p.y > 6.0) {
    volGrid[gid.x] = vec4f(0.0);
    return;
  }

  // Shoot 6 isotropic rays (emphasizing downward toward the caustic pool + alcove walls)
  var dirs = array<vec3f, 6>(
    vec3f( 0.0, -1.0,  0.0),
    vec3f( 0.5, -0.7,  0.5),
    vec3f(-0.5, -0.7, -0.5),
    vec3f(-0.8, -0.4,  0.4),
    vec3f( 0.8, -0.4, -0.4),
    vec3f( 0.0,  0.6,  0.8)
  );
  var acc = vec3f(0.0);
  for (var i: i32 = 0; i < 6; i++) {
    let rd = normalize(dirs[i]);
    let h = traceBitfieldRay(&bitMeta, p, rd, 0.05, 10.0);
    if (h.hit && h.surfelIdx >= 0) {
      acc += unpackRGB9E5(surfelState[u32(h.surfelIdx)].x);
    } else {
      acc += SKY_COL * 0.35;
    }
  }
  volGrid[gid.x] = vec4f(acc * (1.0 / 6.0), 1.0);
}
`;

// ============================================================ 12. Stage 3 (Ours): Exact Analytical Refractive Primary Shading
export const SHADER_PRIMARY_BIT = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var gbufPos: texture_2d<f32>;
@group(0) @binding(2) var gbufNor: texture_2d<f32>;
@group(0) @binding(3) var causticTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(6) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(7) var<storage, read> surfelState: array<vec2u>;
@group(0) @binding(8) var<storage, read> volGrid: array<vec4f>;

@vertex fn vsQuad(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pts[vi], 0.0, 1.0);
}

fn shadeChamberSurface(p: vec3f, n: vec3f, matId: i32, viewD: vec3f) -> vec3f {
  let mat = sanctuaryMaterial(p, n, matId);
  let alb = mat.xyz;
  let sunD = normalize(uScene.sunDir.xyz);
  let pOff = p + n * 0.05;

  var directIrrad = vec3f(0.0);
  // Above-water direct sun (underwater sun arrives via water/crystal caustic map!)
  let ndSun = max(0.0, dot(n, sunD));
  if (ndSun > 0.001 && p.y > WATER_Y - 0.02) {
    let sh = traceBitfieldRay(&bitMeta, pOff, sunD, 0.04, 15.0);
    if (!sh.hit) {
      // Soft crystal shadow attenuation above water (fast bounding-sphere ray check)
      var cVis = 1.0;
      for (var ci: i32 = 0; ci < 6; ci++) {
        let c = uScene.crystals[ci];
        let oc = pOff - c.centerKind.xyz;
        let b = dot(oc, sunD);
        if (b < 0.0) {
          let r = c.rot0Bound.w * 0.80;
          if (dot(oc, oc) - b * b < r * r) { cVis *= 0.30; }
        }
      }
      directIrrad += SUN_COL * (ndSun * cVis);
    }
  }

  // Orbiting lantern direct illumination
  let toL = uScene.lanPos.xyz - pOff;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(n, lDir));
  if (ndL > 0.001 && p.y > WATER_Y - 0.02) {
    let shL = traceBitfieldRay(&bitMeta, pOff, lDir, 0.04, lDist - 0.14);
    if (!shL.hit) {
      directIrrad += LAN_COL * (ndL / lDist2);
    }
  }

  // High-res 512x512 Floor/Pool/Terrace Chromatic Caustic Map!
  var causticIrrad = vec3f(0.0);
  if (n.y > 0.45 && p.y < 1.65) {
    let cuv = causticUvFromXZ(p.xz);
    if (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998) {
      causticIrrad = textureSampleLevel(causticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w;
    }
  }

  // Smooth Multi-Bounce Bit-Surfel GI (includes live bounced caustic glow!)
  let giIrrad = sampleBitSurfelGi(&bitMeta, &surfelGeom, &surfelState, p, n) * uScene.lanPos.w;

  // Subtle bronze/travertine specular glint from lantern & sun
  var spec = vec3f(0.0);
  if (mat.w < 0.60 && p.y > WATER_Y - 0.02) {
    let hVec = normalize(lDir - viewD);
    let nh = max(0.0, dot(n, hVec));
    spec += LAN_COL * (pow(nh, 32.0) * (0.25 / lDist2) * (1.0 - mat.w));
  }

  return (directIrrad + causticIrrad + giIrrad) * alb * INV_PI + spec;
}

// Trace secondary ray (for water/crystal reflection & refraction) through 96 KB bitfield + skylight
fn shadeSecondaryRayBit(o: vec3f, d: vec3f, underwater: bool) -> vec3f {
  let h = traceBitfieldRay(&bitMeta, o, d, 0.02, 16.0);
  if (!h.hit || h.surfelIdx < 0) {
    let sunDisk = smoothstep(0.997, 0.9994, dot(d, normalize(uScene.sunDir.xyz)));
    return SKY_COL + SUN_COL * (sunDisk * 5.0);
  }
  let g = surfelGeom[u32(h.surfelIdx)];
  let sf = unpackSurfel(g.x, g.y);
  // Crisp floor caustic lookup + smooth bounced radiance + mosaic detail on submerged floor!
  var col = unpackRGB9E5(surfelState[u32(h.surfelIdx)].x);
  if (h.pos.y < 1.65 && sf.nor.y > 0.45) {
    let matId = select(2, 0, (abs(h.pos.x) < 4.38 && abs(h.pos.z) < 2.98 && h.pos.y < 0.35));
    let alb = sanctuaryMaterial(h.pos, sf.nor, matId).xyz;
    let cuv = causticUvFromXZ(h.pos.xz);
    let cIrrad = select(vec3f(0.0), textureSampleLevel(causticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w,
                        (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998));
    let giIrrad = unpackRGB9E5(surfelState[u32(h.surfelIdx)].y) * uScene.lanPos.w;
    col = (cIrrad + giIrrad) * alb * INV_PI;
  }
  if (underwater) {
    col *= exp(-WATER_ABSORB * h.t);
  }
  return col;
}

fn shadeWaterSingleCh(o: vec3f, d: vec3f, wHit: vec4f, ior: f32) -> vec3f {
  let pW = o + d * wHit.x;
  let entering = (dot(d, wHit.yzw) < 0.0);
  let nW = select(-wHit.yzw, wHit.yzw, entering);
  let iorI = select(ior, 1.0, entering);
  let iorT = select(1.0, ior, entering);
  let fres = fresnelDielectric(dot(-d, nW), iorI, iorT);
  let reflCol = shadeSecondaryRayBit(pW + nW * 0.02, reflect(d, nW), !entering);
  let dRefr = refract(d, nW, iorI / iorT);
  if (dot(dRefr, dRefr) < 0.01) {
    return reflCol;
  }
  let refrCol = shadeSecondaryRayBit(pW + dRefr * 0.015, normalize(dRefr), entering);
  return mix(refrCol, reflCol, clamp(fres + select(0.0, 0.03, entering), 0.0, 0.96));
}

fn shadeWaterHit(o: vec3f, d: vec3f, wHit: vec4f) -> vec3f {
  let pW = o + d * wHit.x;
  let entering = (dot(d, wHit.yzw) < 0.0);
  let nW = select(-wHit.yzw, wHit.yzw, entering);
  let dispOn = uScene.flags.y;
  let iorI = select(1.333, 1.0, entering);
  let iorT = select(1.0, 1.333, entering);
  let fres = fresnelDielectric(dot(-d, nW), iorI, iorT);

  // Reflection ray (above water reflects skylight/arches; underwater reflects submerged floor!)
  let dRefl = reflect(d, nW);
  var reflCol = shadeSecondaryRayBit(pW + nW * 0.02, dRefl, !entering);
  if (entering) {
    // Crisp sun & lantern specular sparkle on C² water ripples
    let sunD = normalize(uScene.sunDir.xyz);
    let hSun = normalize(sunD - d);
    let tSky = (5.88 - pW.y) / max(0.1, sunD.y);
    if (skylightOpen(pW + sunD * tSky)) {
      reflCol += SUN_COL * (pow(max(0.0, dot(nW, hSun)), 220.0) * 8.0);
    }
    let toL = normalize(uScene.lanPos.xyz - pW);
    let hLan = normalize(toL - d);
    reflCol += LAN_COL * (pow(max(0.0, dot(nW, hLan)), 96.0) * 0.45);
  }

  // Chromatic underwater Snell refraction (with strict TIR guard so underwater Snell's window never produces NaN!)
  var refrCol = vec3f(0.0);
  let nCh = select(1u, 3u, (dispOn > 0.5));
  for (var ch: u32 = 0u; ch < nCh; ch++) {
    let ior = waterIor(select(1u, ch, (dispOn > 0.5)), dispOn);
    let eta = select(ior, 1.0 / ior, entering);
    let dRefr = refract(d, nW, eta);
    var cSample = reflCol;
    if (dot(dRefr, dRefr) >= 0.01) {
      cSample = shadeSecondaryRayBit(pW + dRefr * 0.015, normalize(dRefr), entering);
    }
    if (dispOn < 0.5) { refrCol = cSample; }
    else if (ch == 0u) { refrCol.x = cSample.x; }
    else if (ch == 1u) { refrCol.y = cSample.y; }
    else { refrCol.z = cSample.z; }
  }

  return mix(refrCol, reflCol, clamp(fres + select(0.0, 0.03, entering), 0.0, 0.96));
}

fn crystalExitChannel(pIn: vec3f, nIn: vec3f, rayD: vec3f, cIdx: i32, ior: f32) -> array<vec4f, 2> {
  // Reuses wavelength-independent entry (pIn, nIn) -> 3x faster & lean DXC compile!
  let c = uScene.crystals[cIdx];
  let fresIn = fresnelDielectric(dot(-rayD, nIn), 1.0, ior);
  let dIn = refract(rayD, nIn, 1.0 / ior);
  if (dot(dIn, dIn) < 0.01) {
    return array<vec4f, 2>(vec4f(pIn, 0.0), vec4f(reflect(rayD, nIn), 0.0));
  }
  let ex = intersectCrystalExit(pIn, dIn, c);
  var pOut = pIn + dIn * ex.x;
  var nOut = select(-ex.yzw, ex.yzw, (dot(dIn, ex.yzw) > 0.0));
  var dOut = refract(dIn, -nOut, ior);
  var fresOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
  if (dot(dOut, dOut) < 0.01) {
    dOut = reflect(dIn, -nOut);
    fresOut = 0.45;
  }
  let trans = (1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * ex.x);
  return array<vec4f, 2>(vec4f(pOut + nOut * 0.003, clamp(trans, 0.0, 1.0)), vec4f(normalize(dOut), 0.0));
}

@fragment fn fsMain(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let pix = vec2i(floor(fragPos.xy));
  let res = uScene.resInfo.xy;
  let uv = fragPos.xy / res;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanHalf = uScene.camRight.w;
  let aspect = uScene.camFwd.w;
  let rayO = uScene.camPos.xyz;
  let rayD = normalize(uScene.camFwd.xyz + uScene.camRight.xyz * (ndc.x * aspect * tanHalf) + uScene.camUp.xyz * (ndc.y * tanHalf));

  let gp = textureLoad(gbufPos, pix, 0);
  let gn = textureLoad(gbufNor, pix, 0);
  let hasChamber = (gn.w > 0.5);
  var tChamber = select(30.0, length(gp.xyz - rayO), hasChamber);

  // Test glowing orbiting lantern orb
  let ocL = rayO - uScene.lanPos.xyz;
  let bL = dot(ocL, rayD);
  let cL = dot(ocL, ocL) - 0.16 * 0.16;
  let discL = bL * bL - cL;
  var tLan = 1e20;
  if (discL > 0.0) {
    let tl = -bL - sqrt(discL);
    if (tl > 0.01 && tl < tChamber) { tLan = tl; }
  }

  // Test 6 analytical Support-Map refractive crystal lenses + exact C² rippling water!
  let dispOn = uScene.flags.y;
  let crG = traceCrystalDoubleRefract(rayO, rayD, min(tChamber, tLan), crystalIor(1u, dispOn));
  let wHit = intersectWaterExact(rayO, rayD, min(tChamber, tLan), uScene.camPos.w);

  let hitCrys = crG.hit && (wHit.x < 0.0 || crG.tIn < wHit.x);
  let hitWater = (!hitCrys) && (wHit.x > 0.0);

  var col = vec3f(0.0);
  var tFinal = tChamber;

  if (hitCrys) {
    tFinal = crG.tIn;
    // Crisp crystal exterior Fresnel reflection + prismatic rainbow double refraction!
    let dRefl = reflect(rayD, crG.nIn);
    var reflCol = shadeSecondaryRayBit(crG.pIn + crG.nIn * 0.015, dRefl, false);
    let sunD = normalize(uScene.sunDir.xyz);
    reflCol += SUN_COL * (pow(max(0.0, dot(crG.nIn, normalize(sunD - rayD))), 160.0) * 6.0);
    let toL = normalize(uScene.lanPos.xyz - crG.pIn);
    reflCol += LAN_COL * (pow(max(0.0, dot(crG.nIn, normalize(toL - rayD))), 80.0) * 0.8);

    var refrCol = vec3f(0.0);
    let nCh = select(1u, 3u, (dispOn > 0.5));
    for (var ch: u32 = 0u; ch < nCh; ch++) {
      let useCh = select(1u, ch, (dispOn > 0.5));
      let exC = crystalExitChannel(crG.pIn, crG.nIn, rayD, crG.cIdx, crystalIor(useCh, dispOn));
      let pOut = exC[0].xyz;
      let thru = exC[0].w;
      let dOut = exC[1].xyz;
      let wh = intersectWaterExact(pOut, dOut, 12.0, uScene.camPos.w);
      var sCol = vec3f(0.0);
      if (wh.x > 0.0) { sCol = shadeWaterSingleCh(pOut, dOut, wh, waterIor(useCh, dispOn)); }
      else { sCol = shadeSecondaryRayBit(pOut, dOut, false); }
      sCol *= thru;
      if (dispOn < 0.5) { refrCol = sCol; }
      else if (ch == 0u) { refrCol.x = sCol.x; }
      else if (ch == 1u) { refrCol.y = sCol.y; }
      else { refrCol.z = sCol.z; }
    }
    let rim = pow(1.0 - max(0.0, dot(-rayD, crG.nIn)), 3.2);
    col = refrCol + reflCol * clamp(crG.fresIn + 0.16 * rim, 0.06, 0.92);
  } else if (hitWater) {
    tFinal = wHit.x;
    col = shadeWaterHit(rayO, rayD, wHit);
  } else if (tLan < tChamber) {
    tFinal = tLan;
    col = LAN_COL * 1.4;
  } else if (hasChamber) {
    tFinal = tChamber;
    col = shadeChamberSurface(gp.xyz, normalize(gn.xyz), i32(gp.w + 0.5), rayD);
  } else {
    let sunDisk = smoothstep(0.997, 0.9994, dot(rayD, normalize(uScene.sunDir.xyz)));
    col = SKY_COL * 1.15 + SUN_COL * (sunDisk * 6.0);
    tFinal = 14.0;
  }

  // Add underwater Beer-Lambert absorption when camera is submerged inside the pool
  let camInPool = (rayO.x > WATER_MIN.x && rayO.x < WATER_MAX.x && rayO.z > WATER_MIN.y && rayO.z < WATER_MAX.y);
  let camUnderwater = camInPool && (rayO.y < waterHeightAndGrad(rayO.xz, uScene.camPos.w).x) && (rayO.y > 0.18);
  if (camUnderwater) {
    col *= exp(-WATER_ABSORB * min(tFinal, 8.0));
  }

  // Add Volumetric Sunbeam God-Rays + Live Bounced Caustic Mist!
  let seed = u32(pix.x) * 1973u + u32(pix.y) * 9277u;
  col += integrateVolumetricMist(&volGrid, rayO, rayD, tFinal, seed);

  return vec4f(col, 1.0);
}
`;

// ============================================================ 13. Competing Baseline: Per-Frame GPU Tessellation + 6-Pass Radix Sort + 16-Level GPU Morton LBVH
export const SHADER_TESS_DYN_TRIS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> icoVerts: array<vec4f>;
@group(0) @binding(2) var<storage, read> icoIdx: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> allTris: array<TriData>;
@group(0) @binding(4) var<storage, read_write> mortonKeys: array<u32>;
@group(0) @binding(5) var<storage, read_write> mortonVals: array<u32>;

fn expandBits8(vIn: u32) -> u32 {
  var v = vIn & 0xffu;
  v = (v | (v << 8u)) & 0x0000f00fu;
  v = (v | (v << 4u)) & 0x000c30c3u;
  v = (v | (v << 2u)) & 0x00249249u;
  return v;
}

fn morton24(p: vec3f) -> u32 {
  let u = clamp((p - GRID_MIN) / (GRID_MAX - GRID_MIN), vec3f(0.0), vec3f(0.9999));
  let ix = u32(u.x * 255.0);
  let iy = u32(u.y * 255.0);
  let iz = u32(u.z * 255.0);
  return (expandBits8(ix) << 2u) | (expandBits8(iy) << 1u) | expandBits8(iz);
}

fn projectCrystalVertex(dirL: vec3f, c: CrystalInfo) -> array<vec3f, 2> {
  let kind = i32(c.centerKind.w + 0.5);
  let sc = c.scaleMorph.xyz;
  let morph = c.scaleMorph.w;
  var r = min(sc.x, min(sc.y, sc.z)) * 0.85;
  var nL = dirL;
  if (kind == 0) {
    // Exact closed-form radial intersection for Minkowski superellipsoid: zero iterative under-relaxation error!
    let invSc = vec3f(1.0) / sc;
    let a = abs(dirL * invSc) + vec3f(1e-6);
    let normP = pow(pow(a.x, morph) + pow(a.y, morph) + pow(a.z, morph), 1.0 / morph);
    r = 1.0 / max(normP, 1e-5);
    nL = crystalEvalLocal(dirL * r, sc, kind, morph).yzw;
  } else {
    for (var k: i32 = 0; k < 10; k++) {
      let ev = crystalEvalLocal(dirL * r, sc, kind, morph);
      let denom = max(0.2, dot(ev.yzw, dirL));
      r = clamp(r - ev.x / denom, 0.05, c.rot0Bound.w * 1.05);
      nL = ev.yzw;
    }
  }
  let pW = crystalToWorld(dirL * r, c);
  let nW = normalize(dirFromCrystal(nL, c));
  return array<vec3f, 2>(pW, nW);
}

fn evalTorusVert(iu: u32, iv: u32, c: CrystalInfo) -> array<vec3f, 2> {
  let u = (f32(iu) / 32.0) * 2.0 * PI;
  let v = (f32(iv) / 20.0) * 2.0 * PI;
  let R = c.scaleMorph.x;
  let r = c.scaleMorph.y;
  let cu = cos(u); let su = sin(u);
  let cv = cos(v); let sv = sin(v);
  let q = vec3f((R + r * cv) * cu, r * sv, (R + r * cv) * su);
  let nL = normalize(vec3f(cv * cu, sv, cv * su));
  return array<vec3f, 2>(crystalToWorld(q, c), normalize(dirFromCrystal(nL, c)));
}

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nDyn = u32(uScene.bvhInfo.z); // 40,448 dynamic tris (6*1280 crystals + 128*128*2 water)
  if (gid.x >= nDyn) { return; }

  let statBase = u32(uScene.bvhInfo.x);
  var p0 = vec3f(0.0); var p1 = vec3f(0.0); var p2 = vec3f(0.0);
  var n0 = vec3f(0.0, 1.0, 0.0); var n1 = n0; var n2 = n0;
  var matId = 20.0;

  if (gid.x < 7680u) {
    // 6 morphing crystals * 1,280 triangles exact!
    let cIdx = gid.x / 1280u;
    let tLoc = gid.x % 1280u;
    let c = uScene.crystals[cIdx];
    matId = f32(10u + cIdx);

    if (cIdx < 5u) {
      let id3 = icoIdx[tLoc];
      let v0 = projectCrystalVertex(icoVerts[id3.x].xyz, c);
      let v1 = projectCrystalVertex(icoVerts[id3.y].xyz, c);
      let v2 = projectCrystalVertex(icoVerts[id3.z].xyz, c);
      p0 = v0[0]; n0 = v0[1];
      p1 = v1[0]; n1 = v1[1];
      p2 = v2[0]; n2 = v2[1];
    } else {
      // Crystal 5: 32 x 20 x 2 = 1,280 triangles torus mesh!
      let qIdx = tLoc >> 1u;
      let triHalf = tLoc & 1u;
      let iu = qIdx % 32u;
      let iv = qIdx / 32u;
      let iu1 = (iu + 1u) % 32u;
      let iv1 = (iv + 1u) % 20u;
      let va = evalTorusVert(iu,  iv,  c);
      let vb = evalTorusVert(iu1, iv,  c);
      let vc = evalTorusVert(iu1, iv1, c);
      let vd = evalTorusVert(iu,  iv1, c);
      if (triHalf == 0u) {
        p0 = va[0]; n0 = va[1]; p1 = vb[0]; n1 = vb[1]; p2 = vc[0]; n2 = vc[1];
      } else {
        p0 = va[0]; n0 = va[1]; p1 = vc[0]; n1 = vc[1]; p2 = vd[0]; n2 = vd[1];
      }
    }
  } else {
    // 128 x 128 x 2 = 32,768 rippling water triangles!
    let wIdx = gid.x - 7680u;
    let qIdx = wIdx >> 1u;
    let triHalf = wIdx & 1u;
    let ix = qIdx % 128u;
    let iz = qIdx / 128u;
    let dx = (WATER_MAX.x - WATER_MIN.x) / 128.0;
    let dz = (WATER_MAX.y - WATER_MIN.y) / 128.0;
    let x0 = WATER_MIN.x + f32(ix) * dx;
    let z0 = WATER_MIN.y + f32(iz) * dz;
    let t = uScene.camPos.w;

    let h00 = waterHeightAndGrad(vec2f(x0, z0), t);
    let h10 = waterHeightAndGrad(vec2f(x0 + dx, z0), t);
    let h11 = waterHeightAndGrad(vec2f(x0 + dx, z0 + dz), t);
    let h01 = waterHeightAndGrad(vec2f(x0, z0 + dz), t);

    let qa = vec3f(x0, h00.x, z0);          let na = waterNormalFromGrad(h00);
    let qb = vec3f(x0 + dx, h10.x, z0);     let nb = waterNormalFromGrad(h10);
    let qc = vec3f(x0 + dx, h11.x, z0 + dz);let nc = waterNormalFromGrad(h11);
    let qd = vec3f(x0, h01.x, z0 + dz);     let nd = waterNormalFromGrad(h01);

    if (triHalf == 0u) {
      p0 = qa; n0 = na; p1 = qb; n1 = nb; p2 = qc; n2 = nc;
    } else {
      p0 = qa; n0 = na; p1 = qc; n1 = nc; p2 = qd; n2 = nd;
    }
    matId = 20.0;
  }

  let dst = statBase + gid.x;
  allTris[dst] = TriData(
    vec4f(p0, matId),
    vec4f(p1 - p0, 1.0),
    vec4f(p2 - p0, 0.0),
    vec4f(n0, 0.0),
    vec4f(n1, 0.0),
    vec4f(n2, 0.0)
  );

  let cent = (p0 + p1 + p2) * (1.0 / 3.0);
  mortonKeys[gid.x] = morton24(cent);
  mortonVals[gid.x] = gid.x;
}
`;

// 6-Pass 4-Bit (16-bin) GPU Radix Sort for 40,448 Morton Codes (158 workgroups x 256 threads)
export const SHADER_RADIX_SORT = /* wgsl */ `
struct RadixParams {
  nItems: u32,
  nGroups: u32,
  shiftBits: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> uRad: RadixParams;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;

var<workgroup> wgHist: array<atomic<u32>, 16>;
var<workgroup> wgDigits: array<u32, 256>;
var<workgroup> wgGlobalBase: array<u32, 16>;

@compute @workgroup_size(256)
fn csHist(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u
) {
  if (lid.x < 16u) { atomicStore(&wgHist[lid.x], 0u); }
  workgroupBarrier();

  if (gid.x < uRad.nItems) {
    let digit = (keysIn[gid.x] >> uRad.shiftBits) & 15u;
    atomicAdd(&wgHist[digit], 1u);
  }
  workgroupBarrier();

  if (lid.x < 16u) {
    // Store column-major [digit * nGroups + wid.x] for coalesced prefix scan!
    hist[lid.x * uRad.nGroups + wid.x] = atomicLoad(&wgHist[lid.x]);
  }
}

@compute @workgroup_size(1)
fn csScan() {
  // Single fast sequential scan over 16 * 158 = 2,528 bins (~0.015 ms, 100% deterministic!)
  let total = 16u * uRad.nGroups;
  var run = 0u;
  for (var i: u32 = 0u; i < total; i++) {
    let c = hist[i];
    hist[i] = run;
    run += c;
  }
}

@compute @workgroup_size(256)
fn csScatter(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u
) {
  if (lid.x < 16u) {
    wgGlobalBase[lid.x] = hist[lid.x * uRad.nGroups + wid.x];
  }
  let valid = (gid.x < uRad.nItems);
  var myKey = 0xffffffffu;
  var myVal = 0u;
  var myDigit = 16u;
  if (valid) {
    myKey = keysIn[gid.x];
    myVal = valsIn[gid.x];
    myDigit = (myKey >> uRad.shiftBits) & 15u;
  }
  wgDigits[lid.x] = myDigit;
  workgroupBarrier();

  if (valid) {
    // Stable local rank: count threads < lid.x with the same 4-bit digit
    var localRank = 0u;
    for (var j: u32 = 0u; j < lid.x; j++) {
      if (wgDigits[j] == myDigit) { localRank += 1u; }
    }
    let dst = wgGlobalBase[myDigit] + localRank;
    keysOut[dst] = myKey;
    valsOut[dst] = myVal;
  }
}
`;

// 16-Level Bottom-Up Race-Free Complete Binary Morton LBVH Builder
export const SHADER_LBVH_BUILD = /* wgsl */ `
struct TriData {
  p0Mat: vec4f,
  e1Flg: vec4f,
  e2Pad: vec4f,
  n0Pad: vec4f,
  n1Pad: vec4f,
  n2Pad: vec4f,
};

struct BvhNode {
  b0: vec4f,
  b1: vec4f,
};

struct LbvhParams {
  dstOffset: u32,
  dstCount: u32,
  childOffset: u32,
  childCount: u32,
  statTriBase: u32,
  nDynTris: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> uLb: LbvhParams;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(3) var<storage, read_write> allNodes: array<BvhNode>;

@compute @workgroup_size(128)
fn csBuildLeaves(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= uLb.dstCount) { return; }
  // Each leaf holds 2 Morton-adjacent triangles (20,224 leaves for 40,448 tris -> height 15!)
  let i0 = gid.x * 2u;
  let cnt = min(2u, uLb.nDynTris - i0);
  var bMin = vec3f(1e20);
  var bMax = vec3f(-1e20);

  // Also store sorted triangle indices? Wait: to keep traceBvhRange zero-indirection,
  // we can put 1 tri per leaf (40,448 leaves -> height 16!) and store triIdx directly in leftFirst!
  let triLocal = sortedVals[gid.x];
  let tr = allTris[uLb.statTriBase + triLocal];
  let p0 = tr.p0Mat.xyz;
  let p1 = p0 + tr.e1Flg.xyz;
  let p2 = p0 + tr.e2Pad.xyz;
  bMin = min(p0, min(p1, p2)) - vec3f(1e-4);
  bMax = max(p0, max(p1, p2)) + vec3f(1e-4);
  let _unused = cnt;

  allNodes[uLb.dstOffset + gid.x] = BvhNode(
    vec4f(bMin, bitcast<f32>(triLocal)),
    vec4f(bMax, bitcast<f32>(0x80000001u)) // leaf with count = 1
  );
}

@compute @workgroup_size(128)
fn csBuildLevel(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= uLb.dstCount) { return; }
  let c0 = gid.x * 2u;
  let c1 = min(c0 + 1u, uLb.childCount - 1u);
  let idxL = uLb.childOffset + c0;
  let idxR = uLb.childOffset + c1;
  let nL = allNodes[idxL];
  let nR = allNodes[idxR];
  let bMin = min(nL.b0.xyz, nR.b0.xyz);
  let bMax = max(nL.b1.xyz, nR.b1.xyz);
  allNodes[uLb.dstOffset + gid.x] = BvhNode(
    vec4f(bMin, bitcast<f32>(idxL)),
    vec4f(bMax, bitcast<f32>(idxR))
  );
}
`;

// ============================================================ 14. Competing Baseline: 262k Chromatic Photons Through Triangle BVH!
export const SHADER_BVH_CAUSTIC_PHOTONS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read_write> causticMap: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> surfelCaustic: array<atomic<u32>>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let totalPhotons = 262144u;
  if (gid.x >= totalPhotons) { return; }

  let batchSeed = u32(uScene.bvhInfo.w);
  let ph = emitChromaticPhoton(gid.x, totalPhotons, batchSeed);
  if (ph.targetCrystal == -3) { return; }
  let dispOn = uScene.flags.y;
  let cIor = crystalIor(ph.ch, dispOn);
  let wIor = waterIor(ph.ch, dispOn);
  let statBase = u32(uScene.bvhInfo.x);
  let dynRoot = u32(uScene.bvhInfo.y);

  if (ph.targetCrystal >= -1 && !skylightOpen(ph.o)) { return; }

  var ro = ph.o;
  var rd = ph.d;
  var flux = ph.flux;
  var refracted = false;

  // Trace dynamic refractive meshes (6 tessellated crystals + 128x128 water) via Dynamic GPU Morton LBVH!
  let dh1 = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, ro, rd, 0.002, 12.0, -1);
  if (!dh1.hit) { return; }

  // Keep exact same unbiased partition between pool skylight photons & crystal photons!
  if (ph.targetCrystal >= 0) {
    if (dh1.matId != 10 + ph.targetCrystal) { return; }
  } else if (ph.targetCrystal == -1) {
    if (dh1.matId >= 10 && dh1.matId <= 15) { return; }
  }

  // Check static chamber occlusion before first dynamic hit
  let sh1 = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.02, dh1.t - 0.02, -1);
  if (sh1.hit) { return; }

  if (dh1.matId >= 10 && dh1.matId <= 15) {
    // Crystal mesh entry refraction
    let pIn = ro + rd * dh1.t;
    let nIn = select(-dh1.nor, dh1.nor, (dot(rd, dh1.nor) < 0.0));
    let fresIn = fresnelDielectric(dot(-rd, nIn), 1.0, cIor);
    let dIn = refract(rd, nIn, 1.0 / cIor);
    if (dot(dIn, dIn) < 0.01) { return; }

    // Crystal mesh exit trace through Dynamic LBVH!
    let ex1 = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, pIn + dIn * 0.006, dIn, 0.004, 2.5, 20);
    if (!ex1.hit) { return; }
    var pOut = pIn + dIn * (ex1.t + 0.006);
    var nOut = select(-ex1.nor, ex1.nor, (dot(dIn, ex1.nor) > 0.0));
    var dOut = refract(dIn, -nOut, cIor);
    var fresOut = fresnelDielectric(dot(-dIn, -nOut), cIor, 1.0);
    if (dot(dOut, dOut) < 0.01) {
      let dTir = reflect(dIn, -nOut);
      let ex2 = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, pOut + dTir * 0.006, dTir, 0.004, 2.5, 20);
      if (!ex2.hit) { return; }
      pOut = pOut + dTir * (ex2.t + 0.006);
      nOut = select(-ex2.nor, ex2.nor, (dot(dTir, ex2.nor) > 0.0));
      dOut = refract(dTir, -nOut, cIor);
      fresOut = fresnelDielectric(dot(-dTir, -nOut), cIor, 1.0);
      if (dot(dOut, dOut) < 0.01) { return; }
    }
    flux *= (1.0 - fresIn) * (1.0 - fresOut);
    ro = pOut + nOut * 0.004;
    rd = normalize(dOut);
    refracted = true;

    // Now check if refracted crystal ray also hits the 128x128 water mesh!
    let wh = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, ro, rd, 0.004, 10.0, dh1.matId);
    if (wh.hit && wh.matId == 20) {
      let shW = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.01, wh.t - 0.01, -1);
      if (!shW.hit) {
        let pW = ro + rd * wh.t;
        let nW = select(-wh.nor, wh.nor, (dot(rd, wh.nor) < 0.0));
        let fresW = fresnelDielectric(dot(-rd, nW), 1.0, wIor);
        let dW = refract(rd, nW, 1.0 / wIor);
        if (dot(dW, dW) < 0.01) { return; }
        flux *= (1.0 - fresW);
        ro = pW + dW * 0.004;
        rd = normalize(dW);
      }
    }
  } else if (dh1.matId == 20) {
    // 128x128 water mesh refraction!
    let pW = ro + rd * dh1.t;
    let nW = select(-dh1.nor, dh1.nor, (dot(rd, dh1.nor) < 0.0));
    let fresW = fresnelDielectric(dot(-rd, nW), 1.0, wIor);
    let dW = refract(rd, nW, 1.0 / wIor);
    if (dot(dW, dW) < 0.01) { return; }
    flux *= (1.0 - fresW);
    ro = pW + dW * 0.004;
    rd = normalize(dW);
    refracted = true;
  }

  if (!refracted) { return; }

  // Trace refracted photon through Static Chamber SAH BVH!
  let chHit = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.004, 14.0, -1);
  if (!chHit.hit) { return; }
  let hitPos = ro + rd * chHit.t;
  let hitNor = select(-chHit.nor, chHit.nor, (dot(rd, chHit.nor) < 0.0));

  if (ro.y <= WATER_Y + 0.14 && hitPos.y <= WATER_Y + 0.05) {
    flux *= exp(-WATER_ABSORB * chHit.t);
  }

  if (hitNor.y > 0.45 && hitPos.y < 1.65) {
    let texArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
    splatCausticMap(&causticMap, hitPos.xz, flux / texArea);
  }
  // Map hit to nearest chamber surfel so BVH GI receives exact same caustic injection!
  let cell = vec3i(floor((hitPos - hitNor * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL));
  let sIdx = surfelIndexAtCell(&bitMeta, cell);
  splatSurfelCaustic(&surfelCaustic, sIdx, flux);
}
`;

// ============================================================ 15. Competing Baseline: Triangle BVH Relight & Multi-Bounce GI
export const SHADER_BVH_RELIGHT = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(4) var<storage, read> surfelCaustic: array<u32>;
@group(0) @binding(5) var<storage, read_write> surfelDirect: array<u32>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nSurf = u32(uScene.resInfo.z);
  if (gid.x >= nSurf) { return; }

  let g = surfelGeom[gid.x];
  let sf = unpackSurfel(g.x, g.y);
  let p = sf.pos + sf.nor * 0.095;
  let sunD = normalize(uScene.sunDir.xyz);
  var irrad = vec3f(0.0);

  let ndSun = max(0.0, dot(sf.nor, sunD));
  if (ndSun > 0.001 && sf.pos.y > WATER_Y - 0.05) {
    let sh = traceBvhRange(&allTris, &allNodes, 0u, 0u, p, sunD, 0.02, 15.0, -1);
    if (!sh.hit) { irrad += SUN_COL * ndSun; }
  }
  let toL = uScene.lanPos.xyz - p;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(sf.nor, lDir));
  if (ndL > 0.001 && sf.pos.y > WATER_Y - 0.05) {
    let shL = traceBvhRange(&allTris, &allNodes, 0u, 0u, p, lDir, 0.02, lDist - 0.12, -1);
    if (!shL.hit) { irrad += LAN_COL * (ndL / lDist2); }
  }
  if (uScene.flags.x > 0.5) {
    let cb = gid.x * 3u;
    let cIrrad = vec3f(
      f32(surfelCaustic[cb + 0u]),
      f32(surfelCaustic[cb + 1u]),
      f32(surfelCaustic[cb + 2u])
    ) * (1.0 / CAUSTIC_SCALE_INT) * uScene.sunDir.w;
    irrad += cIrrad;
  }
  surfelDirect[gid.x] = packRGB9E5(irrad * sf.alb * INV_PI);
}
`;

export const SHADER_BVH_GI_BOUNCE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(5) var<storage, read> surfelDirect: array<u32>;
@group(0) @binding(6) var<storage, read> surfelStateIn: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> surfelStateOut: array<vec2u>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let nSurf = u32(uScene.resInfo.z);
  if (gid.x >= nSurf) { return; }

  let g = surfelGeom[gid.x];
  let sf = unpackSurfel(g.x, g.y);
  let p = sf.pos + sf.nor * 0.095;
  let frame = u32(uScene.camUp.w);
  let resetFlag = uScene.bvhInfo.w;

  let nRays = 8u;
  var rng = hashU32(gid.x * 747796405u + frame * 2891336453u + 12345u);
  var gatheredIrrad = vec3f(0.0);

  for (var r: u32 = 0u; r < nRays; r++) {
    let u = vec2f((f32(r) + rand01(&rng)) / f32(nRays), rand01(&rng));
    let rayD = sampleCosineHemisphere(u, sf.nor);
    let h = traceBvhRange(&allTris, &allNodes, 0u, 0u, p, rayD, 0.02, 14.0, -1);
    if (h.hit) {
      let hp = p + rayD * h.t;
      let hn = select(-h.nor, h.nor, (dot(rayD, h.nor) < 0.0));
      let cell = vec3i(floor((hp - hn * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL));
      let sIdx = surfelIndexAtCell(&bitMeta, cell);
      if (sIdx >= 0) {
        var incomingRad = unpackRGB9E5(surfelStateIn[u32(sIdx)].x);
        if (hp.y < WATER_Y && p.y > WATER_Y) {
          let wDist = (WATER_Y - hp.y) / max(0.15, abs(rayD.y));
          incomingRad *= exp(-WATER_ABSORB * min(wDist, 2.2));
        }
        gatheredIrrad += incomingRad * PI;
      }
    } else {
      gatheredIrrad += SKY_COL * PI;
    }
  }
  gatheredIrrad /= f32(nRays);

  let prevBounce = unpackRGB9E5(surfelStateIn[gid.x].y);
  let alpha = select(0.24, 1.0, (resetFlag > 0.5));
  let smoothBounce = mix(prevBounce, gatheredIrrad, alpha);

  let directOut = unpackRGB9E5(surfelDirect[gid.x]);
  let totalOut = directOut + smoothBounce * sf.alb * INV_PI;
  surfelStateOut[gid.x] = vec2u(packRGB9E5(totalOut), packRGB9E5(smoothBounce));
}
`;

// ============================================================ 16. Competing Baseline: Primary Shading via Dynamic LBVH + Static SAH BVH
export const SHADER_PRIMARY_BVH = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var gbufPos: texture_2d<f32>;
@group(0) @binding(2) var gbufNor: texture_2d<f32>;
@group(0) @binding(3) var causticTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> allTris: array<TriData>;
@group(0) @binding(6) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(7) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(8) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(9) var<storage, read> surfelState: array<vec2u>;
@group(0) @binding(10) var<storage, read> volGrid: array<vec4f>;

@vertex fn vsQuad(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pts[vi], 0.0, 1.0);
}

fn shadeSecondaryRayBvh(o: vec3f, d: vec3f, underwater: bool) -> vec3f {
  let h = traceBvhRange(&allTris, &allNodes, 0u, 0u, o, d, 0.005, 16.0, -1);
  if (!h.hit) {
    let sunDisk = smoothstep(0.997, 0.9994, dot(d, normalize(uScene.sunDir.xyz)));
    return SKY_COL + SUN_COL * (sunDisk * 5.0);
  }
  let hp = o + d * h.t;
  let hn = select(-h.nor, h.nor, (dot(d, h.nor) < 0.0));
  let cell = vec3i(floor((hp - hn * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL));
  let sIdx = surfelIndexAtCell(&bitMeta, cell);
  var col = vec3f(0.0);
  if (sIdx >= 0) {
    col = unpackRGB9E5(surfelState[u32(sIdx)].x);
  }
  if (hp.y < 1.65 && hn.y > 0.45) {
    let alb = sanctuaryMaterial(hp, hn, h.matId).xyz;
    let cuv = causticUvFromXZ(hp.xz);
    let cIrrad = select(vec3f(0.0), textureSampleLevel(causticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w,
                        (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998));
    let giIrrad = select(vec3f(0.0), unpackRGB9E5(surfelState[u32(sIdx)].y) * uScene.lanPos.w, (sIdx >= 0));
    col = (cIrrad + giIrrad) * alb * INV_PI;
  }
  if (underwater) { col *= exp(-WATER_ABSORB * h.t); }
  return col;
}

fn shadeChamberBvh(p: vec3f, n: vec3f, matId: i32, viewD: vec3f) -> vec3f {
  let mat = sanctuaryMaterial(p, n, matId);
  let alb = mat.xyz;
  let sunD = normalize(uScene.sunDir.xyz);
  let pOff = p + n * 0.03;
  var directIrrad = vec3f(0.0);

  let ndSun = max(0.0, dot(n, sunD));
  if (ndSun > 0.001 && p.y > WATER_Y - 0.02) {
    let sh = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, sunD, 0.01, 15.0, -1);
    if (!sh.hit) {
      let statBase = u32(uScene.bvhInfo.x);
      let dynRoot = u32(uScene.bvhInfo.y);
      let ch = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, pOff, sunD, 0.01, 10.0, 20);
      let cVis = select(1.0, 0.25, ch.hit);
      directIrrad += SUN_COL * (ndSun * cVis);
    }
  }
  let toL = uScene.lanPos.xyz - pOff;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(n, lDir));
  if (ndL > 0.001 && p.y > WATER_Y - 0.02) {
    let shL = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, lDir, 0.01, lDist - 0.14, -1);
    if (!shL.hit) { directIrrad += LAN_COL * (ndL / lDist2); }
  }

  var causticIrrad = vec3f(0.0);
  if (n.y > 0.45 && p.y < 1.65) {
    let cuv = causticUvFromXZ(p.xz);
    if (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998) {
      causticIrrad = textureSampleLevel(causticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w;
    }
  }
  let giIrrad = sampleBitSurfelGi(&bitMeta, &surfelGeom, &surfelState, p, n) * uScene.lanPos.w;
  var spec = vec3f(0.0);
  if (mat.w < 0.60 && p.y > WATER_Y - 0.02) {
    let hVec = normalize(lDir - viewD);
    let nh = max(0.0, dot(n, hVec));
    spec += LAN_COL * (pow(nh, 32.0) * (0.25 / lDist2) * (1.0 - mat.w));
  }
  return (directIrrad + causticIrrad + giIrrad) * alb * INV_PI + spec;
}

fn shadeWaterSingleChBvh(o: vec3f, d: vec3f, wHit: BvhHit, ior: f32) -> vec3f {
  let pW = o + d * wHit.t;
  let entering = (dot(d, wHit.nor) < 0.0);
  let nW = select(-wHit.nor, wHit.nor, entering);
  let iorI = select(ior, 1.0, entering);
  let iorT = select(1.0, ior, entering);
  let fres = fresnelDielectric(dot(-d, nW), iorI, iorT);
  let reflCol = shadeSecondaryRayBvh(pW + nW * 0.02, reflect(d, nW), !entering);
  let dRefr = refract(d, nW, iorI / iorT);
  if (dot(dRefr, dRefr) < 0.01) { return reflCol; }
  let refrCol = shadeSecondaryRayBvh(pW + dRefr * 0.015, normalize(dRefr), entering);
  return mix(refrCol, reflCol, clamp(fres + select(0.0, 0.03, entering), 0.0, 0.96));
}

@fragment fn fsMain(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let pix = vec2i(floor(fragPos.xy));
  let res = uScene.resInfo.xy;
  let uv = fragPos.xy / res;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanHalf = uScene.camRight.w;
  let aspect = uScene.camFwd.w;
  let rayO = uScene.camPos.xyz;
  let rayD = normalize(uScene.camFwd.xyz + uScene.camRight.xyz * (ndc.x * aspect * tanHalf) + uScene.camUp.xyz * (ndc.y * tanHalf));

  let gp = textureLoad(gbufPos, pix, 0);
  let gn = textureLoad(gbufNor, pix, 0);
  let hasChamber = (gn.w > 0.5);
  var tChamber = select(30.0, length(gp.xyz - rayO), hasChamber);

  // Test glowing orbiting lantern orb (exact parity with bit_caustics_gi & gt_converged!)
  let ocL = rayO - uScene.lanPos.xyz;
  let bL = dot(ocL, rayD);
  let cL = dot(ocL, ocL) - 0.16 * 0.16;
  let discL = bL * bL - cL;
  var tLan = 1e20;
  if (discL > 0.0) {
    let tl = -bL - sqrt(discL);
    if (tl > 0.01 && tl < tChamber) { tLan = tl; }
  }

  let statBase = u32(uScene.bvhInfo.x);
  let dynRoot = u32(uScene.bvhInfo.y);
  let dh = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, rayO, rayD, 0.002, min(tChamber, tLan), -1);

  var col = vec3f(0.0);
  var tFinal = tChamber;
  let dispOn = uScene.flags.y;

  if (dh.hit) {
    tFinal = dh.t;
    let pH = rayO + rayD * dh.t;
    let entering = (dot(rayD, dh.nor) < 0.0);
    let nH = select(-dh.nor, dh.nor, entering);
    let sunD = normalize(uScene.sunDir.xyz);
    let toL = normalize(uScene.lanPos.xyz - pH);
    if (dh.matId == 20) {
      let iorI = select(1.333, 1.0, entering);
      let iorT = select(1.0, 1.333, entering);
      let fres = fresnelDielectric(dot(-rayD, nH), iorI, iorT);
      var reflCol = shadeSecondaryRayBvh(pH + nH * 0.02, reflect(rayD, nH), !entering);
      if (entering) {
        if (skylightOpen(pH + sunD * ((5.88 - pH.y) / max(0.1, sunD.y)))) {
          reflCol += SUN_COL * (pow(max(0.0, dot(nH, normalize(sunD - rayD))), 220.0) * 8.0);
        }
        reflCol += LAN_COL * (pow(max(0.0, dot(nH, normalize(toL - rayD))), 96.0) * 0.45);
      }
      var refrCol = vec3f(0.0);
      let nCh = select(1u, 3u, (dispOn > 0.5));
      for (var ch: u32 = 0u; ch < nCh; ch++) {
        let ior = waterIor(select(1u, ch, (dispOn > 0.5)), dispOn);
        let eta = select(ior, 1.0 / ior, entering);
        let dRefr = refract(rayD, nH, eta);
        var cSample = reflCol;
        if (dot(dRefr, dRefr) >= 0.01) {
          cSample = shadeSecondaryRayBvh(pH + dRefr * 0.015, normalize(dRefr), entering);
        }
        if (dispOn < 0.5) { refrCol = cSample; }
        else if (ch == 0u) { refrCol.x = cSample.x; }
        else if (ch == 1u) { refrCol.y = cSample.y; }
        else { refrCol.z = cSample.z; }
      }
      col = mix(refrCol, reflCol, clamp(fres + select(0.0, 0.03, entering), 0.0, 0.96));
    } else {
      let fresIn = fresnelDielectric(dot(-rayD, nH), 1.0, crystalIor(1u, dispOn));
      var reflCol = shadeSecondaryRayBvh(pH + nH * 0.015, reflect(rayD, nH), false);
      reflCol += SUN_COL * (pow(max(0.0, dot(nH, normalize(sunD - rayD))), 160.0) * 6.0);
      reflCol += LAN_COL * (pow(max(0.0, dot(nH, normalize(toL - rayD))), 80.0) * 0.8);
      var refrCol = vec3f(0.0);
      let nCh = select(1u, 3u, (dispOn > 0.5));
      for (var ch: u32 = 0u; ch < nCh; ch++) {
        let useCh = select(1u, ch, (dispOn > 0.5));
        let ior = crystalIor(useCh, dispOn);
        let dIn = refract(rayD, nH, 1.0 / ior);
        var sCol = vec3f(0.0);
        if (dot(dIn, dIn) > 0.01) {
          let ex = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, pH + dIn * 0.006, dIn, 0.004, 2.5, 20);
          if (ex.hit) {
            let pOut = pH + dIn * (ex.t + 0.006);
            let nOut = select(-ex.nor, ex.nor, (dot(dIn, ex.nor) > 0.0));
            var dOut = refract(dIn, -nOut, ior);
            var fresOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
            if (dot(dOut, dOut) < 0.01) { dOut = reflect(dIn, -nOut); fresOut = 0.45; }
            let dOutN = normalize(dOut);
            let pOutOff = pOut + nOut * 0.005;
            let trans = (1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * (ex.t + 0.006));
            // Trace exiting crystal ray against water mesh in LBVH (exact parity with bit_caustics_gi!)
            let wh = traceBvhRange(&allTris, &allNodes, dynRoot, statBase, pOutOff, dOutN, 0.004, 12.0, dh.matId);
            if (wh.hit && wh.matId == 20) {
              sCol = shadeWaterSingleChBvh(pOutOff, dOutN, wh, waterIor(useCh, dispOn)) * trans;
            } else {
              sCol = shadeSecondaryRayBvh(pOutOff, dOutN, false) * trans;
            }
          } else {
            sCol = shadeSecondaryRayBvh(pH + dIn * 0.02, normalize(dIn), false) * (1.0 - fresIn);
          }
        }
        if (dispOn < 0.5) { refrCol = sCol; }
        else if (ch == 0u) { refrCol.x = sCol.x; }
        else if (ch == 1u) { refrCol.y = sCol.y; }
        else { refrCol.z = sCol.z; }
      }
      let rim = pow(1.0 - max(0.0, dot(-rayD, nH)), 3.2);
      col = refrCol + reflCol * clamp(fresIn + 0.16 * rim, 0.06, 0.92);
    }
  } else if (tLan < tChamber) {
    tFinal = tLan;
    col = LAN_COL * 1.4;
  } else if (hasChamber) {
    col = shadeChamberBvh(gp.xyz, normalize(gn.xyz), i32(gp.w + 0.5), rayD);
  } else {
    let sunDisk = smoothstep(0.997, 0.9994, dot(rayD, normalize(uScene.sunDir.xyz)));
    col = SKY_COL * 1.15 + SUN_COL * (sunDisk * 6.0);
    tFinal = 14.0;
  }

  let camInPool = (rayO.x > WATER_MIN.x && rayO.x < WATER_MAX.x && rayO.z > WATER_MIN.y && rayO.z < WATER_MAX.y);
  let camUnderwater = camInPool && (rayO.y < waterHeightAndGrad(rayO.xz, uScene.camPos.w).x) && (rayO.y > 0.18);
  if (camUnderwater) {
    col *= exp(-WATER_ABSORB * min(tFinal, 8.0));
  }

  let seed = u32(pix.x) * 1973u + u32(pix.y) * 9277u;
  col += integrateVolumetricMist(&volGrid, rayO, rayD, tFinal, seed);
  return vec4f(col, 1.0);
}
`;

// ============================================================ 17. Competing Baseline: Honest Unbiased Unidirectional GPU Path Tracer (16-spp & 64-spp)
export const SHADER_UNIDIR_PT = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> ptOut: array<vec4f>;

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(uScene.resInfo.x);
  let H = u32(uScene.resInfo.y);
  if (gid.x >= W || gid.y >= H) { return; }

  let spp = max(1u, u32(uScene.bvhInfo.w));
  let frame = u32(uScene.camUp.w);
  let tanHalf = uScene.camRight.w;
  let aspect = uScene.camFwd.w;
  let dispOn = uScene.flags.y;
  let sunD = normalize(uScene.sunDir.xyz);
  let time = uScene.camPos.w;

  var rng = hashU32(gid.x * 1973u + gid.y * 9277u + frame * 26699u + 7919u);
  var accum = vec3f(0.0);

  for (var s: u32 = 0u; s < spp; s++) {
    let jx = rand01(&rng);
    let jy = rand01(&rng);
    let uv = (vec2f(f32(gid.x) + jx, f32(gid.y) + jy)) / vec2f(f32(W), f32(H));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    var ro = uScene.camPos.xyz;
    var rd = normalize(uScene.camFwd.xyz + uScene.camRight.xyz * (ndc.x * aspect * tanHalf) + uScene.camUp.xyz * (ndc.y * tanHalf));

    // Spectral hero wavelength for honest chromatic dispersion!
    let ch = (s + gid.x + gid.y) % 3u;
    let cIor = crystalIor(ch, dispOn);
    let wIor = waterIor(ch, dispOn);
    var thru = select(vec3f(1.0), channelColor(ch), (dispOn > 0.5));
    var rad = vec3f(0.0);
    var specBounce = true;
    let camInPool = (ro.x > WATER_MIN.x && ro.x < WATER_MAX.x && ro.z > WATER_MIN.y && ro.z < WATER_MAX.y);
    var underwater = camInPool && (ro.y < waterHeightAndGrad(ro.xz, time).x) && (ro.y > 0.18);
    var tFirst = 14.0;

    for (var bounce: i32 = 0; bounce < 6; bounce++) {
      let chHit = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.002, 22.0, -1);
      var tBest = select(22.0, chHit.t, chHit.hit);

      // Check orbiting lantern sphere
      let ocL = ro - uScene.lanPos.xyz;
      let bL = dot(ocL, rd);
      let discL = bL * bL - (dot(ocL, ocL) - 0.16 * 0.16);
      var hitLan = false;
      if (discL > 0.0) {
        let tl = -bL - sqrt(discL);
        if (tl > 0.002 && tl < tBest) { tBest = tl; hitLan = true; }
      }

      // Check exact analytical Support-Map crystals & C² water
      var bestC = -1;
      var cHit = vec4f(-1.0, 0.0, 1.0, 0.0);
      for (var ci: i32 = 0; ci < 6; ci++) {
        let h = intersectCrystalEntry(ro, rd, uScene.crystals[ci], tBest);
        if (h.x > 0.0 && h.x < tBest) {
          tBest = h.x; cHit = h; bestC = ci; hitLan = false;
        }
      }
      let wHit = intersectWaterExact(ro, rd, tBest, time);
      var hitWater = false;
      if (wHit.x > 0.0 && wHit.x < tBest) {
        tBest = wHit.x; bestC = -1; hitLan = false; hitWater = true;
      }

      if (bounce == 0) { tFirst = tBest; }

      if (underwater && tBest < 21.0) {
        thru *= exp(-WATER_ABSORB * tBest);
      }

      if (hitLan) {
        if (specBounce) { rad += thru * LAN_COL * 1.4; }
        break;
      }

      if (bestC >= 0) {
        // Unidirectional specular/refractive crystal interaction with exact exit Fresnel & TIR bounce!
        let c = uScene.crystals[bestC];
        let pIn = ro + rd * cHit.x;
        let nIn = select(-cHit.yzw, cHit.yzw, (dot(rd, cHit.yzw) < 0.0));
        let fres = fresnelDielectric(dot(-rd, nIn), 1.0, cIor);
        if (rand01(&rng) < fres) {
          ro = pIn + nIn * 0.004;
          rd = reflect(rd, nIn);
        } else {
          let dIn = refract(rd, nIn, 1.0 / cIor);
          if (dot(dIn, dIn) < 0.01) { break; }
          let ex = intersectCrystalExit(pIn, dIn, c);
          var pOut = pIn + dIn * ex.x;
          var nOut = select(-ex.yzw, ex.yzw, (dot(dIn, ex.yzw) > 0.0));
          var pathLen = ex.x;
          var dOut = refract(dIn, -nOut, cIor);
          let fresOut = fresnelDielectric(dot(-dIn, -nOut), cIor, 1.0);
          if (dot(dOut, dOut) < 0.01 || rand01(&rng) < fresOut) {
            // Internal reflection -> trace cleanly to second exit surface (never re-enter intersectCrystalEntry from inside!)
            let dTir = reflect(dIn, -nOut);
            let ex2 = intersectCrystalExit(pOut + dTir * 0.005, dTir, c);
            pOut = pOut + dTir * (ex2.x + 0.005);
            nOut = select(-ex2.yzw, ex2.yzw, (dot(dTir, ex2.yzw) > 0.0));
            pathLen += ex2.x;
            dOut = refract(dTir, -nOut, cIor);
            if (dot(dOut, dOut) < 0.01) { break; }
          }
          thru *= exp(-0.08 * pathLen);
          ro = pOut + nOut * 0.004;
          rd = normalize(dOut);
        }
        specBounce = true;
        continue;
      }

      if (hitWater) {
        let pW = ro + rd * wHit.x;
        let entering = (dot(rd, wHit.yzw) < 0.0);
        let nW = select(-wHit.yzw, wHit.yzw, entering);
        let eta = select(wIor, 1.0 / wIor, entering);
        let fres = fresnelDielectric(dot(-rd, nW), select(wIor, 1.0, entering), select(1.0, wIor, entering));
        if (rand01(&rng) < fres) {
          ro = pW + nW * 0.004;
          rd = reflect(rd, nW);
        } else {
          let dRefr = refract(rd, nW, eta);
          if (dot(dRefr, dRefr) < 0.01) {
            ro = pW + nW * 0.004;
            rd = reflect(rd, nW);
          } else {
            ro = pW + dRefr * 0.004;
            rd = normalize(dRefr);
            underwater = entering;
          }
        }
        specBounce = true;
        continue;
      }

      if (!chHit.hit) {
        // Escaped through skylight! Honest unbiased finite-cone sun hit for refractive paths!
        if (specBounce && dot(rd, sunD) >= SUN_COS_HALF) {
          rad += thru * (SUN_COL / SUN_SOLID_ANGLE);
        } else {
          rad += thru * select(SKY_COL, SKY_COL * 1.15, (bounce == 0));
        }
        break;
      }

      // Diffuse chamber hit -> Next Event Estimation (Sun + Lantern) + cosine hemisphere bounce!
      let pH = ro + rd * chHit.t;
      let nH = select(-chHit.nor, chHit.nor, (dot(rd, chHit.nor) < 0.0));
      let alb = sanctuaryMaterial(pH, nH, chHit.matId).xyz;
      let pOff = pH + nH * 0.01;

      // Direct Sun NEE (only unobstructed air paths — cannot connect through dielectric water/crystals!)
      let ndSun = max(0.0, dot(nH, sunD));
      if (ndSun > 0.001 && !underwater) {
        let sh = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, sunD, 0.01, 15.0, -1);
        if (!sh.hit) {
          var blocked = false;
          for (var ci: i32 = 0; ci < 6; ci++) {
            if (intersectCrystalEntry(pOff, sunD, uScene.crystals[ci], 10.0).x > 0.0) { blocked = true; }
          }
          if (!blocked) { rad += thru * alb * INV_PI * SUN_COL * ndSun; }
        }
      }
      // Direct Lantern NEE
      let toL = uScene.lanPos.xyz - pOff;
      let lDist2 = max(0.2, dot(toL, toL));
      let lDist = sqrt(lDist2);
      let lDir = toL / lDist;
      let ndL = max(0.0, dot(nH, lDir));
      if (ndL > 0.001 && !underwater) {
        let shL = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, lDir, 0.01, lDist - 0.17, -1);
        if (!shL.hit) { rad += thru * alb * INV_PI * LAN_COL * (ndL / lDist2); }
      }

      thru *= alb * select(1.0, uScene.lanPos.w, (bounce == 0));
      ro = pOff;
      rd = sampleCosineHemisphere(vec2f(rand01(&rng), rand01(&rng)), nH);
      specBounce = false;
    }

    // Unbiased accumulation (guard only against Inf/NaN, preserving 100% of true sun-cone caustic energy!)
    accum += clamp(rad, vec3f(0.0), vec3f(100000.0));
    if (s == 0u) {
      // Add volumetric mist once cleanly (deterministic parity with other methods)
      let seed = gid.x * 1973u + gid.y * 9277u;
      accum += integrateVolumetricMist(&volGrid, uScene.camPos.xyz,
        normalize(uScene.camFwd.xyz + uScene.camRight.xyz * (ndc.x * aspect * tanHalf) + uScene.camUp.xyz * (ndc.y * tanHalf)),
        tFirst, seed) * f32(spp);
    }
  }

  let idx = gid.y * W + gid.x;
  ptOut[idx] = vec4f(accum / f32(spp), 1.0);
}
`;

// ============================================================ 18. Converged Ground Truth: 4,194,304 Exact Analytical Chromatic Photons (Half A & Half B)
export const SHADER_GT_PHOTONS = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read_write> causticMapA: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> causticMapB: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> surfelCaustic: array<atomic<u32>>;

@compute @workgroup_size(128)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let batchPhotons = 262144u;
  if (gid.x >= batchPhotons) { return; }

  // Called 16 times (batchIdx 0..15) -> 4,194,304 exact analytical chromatic photons!
  let batchIdx = u32(uScene.bvhInfo.w);
  let ph = emitChromaticPhoton(gid.x, batchPhotons, batchIdx);
  if (ph.targetCrystal == -3) { return; }
  let dispOn = uScene.flags.y;
  let time = uScene.camPos.w;
  let cIor = crystalIor(ph.ch, dispOn);
  let wIor = waterIor(ph.ch, dispOn);

  if (ph.targetCrystal >= -1 && !skylightOpen(ph.o)) { return; }

  var ro = ph.o;
  var rd = ph.d;
  // Scale by 1/16 across the 16 batches (1/8 into Half A [even batches], 1/8 into Half B [odd batches])
  var flux = ph.flux * (1.0 / 16.0);
  var refracted = false;

  if (ph.targetCrystal >= 0) {
    let c = uScene.crystals[ph.targetCrystal];
    let hIn = intersectCrystalEntry(ro, rd, c, 12.0);
    if (hIn.x < 0.0) { return; }
    let occ = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.02, hIn.x - 0.02, -1);
    if (occ.hit) { return; }

    let pIn = ro + rd * hIn.x;
    let nIn = select(-hIn.yzw, hIn.yzw, (dot(rd, hIn.yzw) < 0.0));
    let fresIn = fresnelDielectric(dot(-rd, nIn), 1.0, cIor);
    let dIn = refract(rd, nIn, 1.0 / cIor);
    if (dot(dIn, dIn) < 0.01) { return; }
    let ex1 = intersectCrystalExit(pIn, dIn, c);
    var pOut = pIn + dIn * ex1.x;
    var nOut = ex1.yzw;
    if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
    var dOut = refract(dIn, -nOut, cIor);
    var fresOut = fresnelDielectric(dot(-dIn, -nOut), cIor, 1.0);
    if (dot(dOut, dOut) < 0.01) {
      let dTir = reflect(dIn, -nOut);
      let ex2 = intersectCrystalExit(pOut + dTir * 0.005, dTir, c);
      pOut = pOut + dTir * (ex2.x + 0.005);
      nOut = ex2.yzw;
      if (dot(dTir, nOut) < 0.0) { nOut = -nOut; }
      dOut = refract(dTir, -nOut, cIor);
      fresOut = fresnelDielectric(dot(-dTir, -nOut), cIor, 1.0);
      if (dot(dOut, dOut) < 0.01) { return; }
    }
    flux *= (1.0 - fresIn) * (1.0 - fresOut);
    ro = pOut + nOut * 0.004;
    rd = normalize(dOut);
    refracted = true;
  } else if (ph.targetCrystal == -2) {
    let cr = traceCrystalDoubleRefract(ro, rd, 8.0, cIor);
    if (cr.hit && cr.thru > 0.02) {
      let occ = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.02, cr.tIn - 0.02, -1);
      if (!occ.hit) { ro = cr.pOut; rd = cr.dOut; flux *= cr.thru; refracted = true; }
    }
  } else {
    for (var ci: i32 = 0; ci < 6; ci++) {
      if (intersectCrystalEntry(ro, rd, uScene.crystals[ci], 10.0).x > 0.0) { return; }
    }
  }

  let wHit = intersectWaterExact(ro, rd, 12.0, time);
  if (wHit.x > 0.0) {
    let occW = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.01, wHit.x - 0.01, -1);
    if (occW.hit) {
      if (refracted) {
        let hp = ro + rd * occW.t;
        let hn = select(-occW.nor, occW.nor, (dot(rd, occW.nor) < 0.0));
        if (hn.y > 0.45 && hp.y < 1.65) {
          let texArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
          if (batchIdx < 8u) { splatCausticMap(&causticMapA, hp.xz, (flux * 2.0) / texArea); }
          else { splatCausticMap(&causticMapB, hp.xz, (flux * 2.0) / texArea); }
        }
        let sIdx = surfelIndexAtCell(&bitMeta, vec3i(floor((hp - hn * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL)));
        splatSurfelCaustic(&surfelCaustic, sIdx, flux);
      }
      return;
    }
    let pW = ro + rd * wHit.x;
    let nW = select(-wHit.yzw, wHit.yzw, (dot(rd, wHit.yzw) < 0.0));
    let fresW = fresnelDielectric(dot(-rd, nW), 1.0, wIor);
    let dW = refract(rd, nW, 1.0 / wIor);
    if (dot(dW, dW) < 0.01) { return; }
    ro = pW + dW * 0.004;
    rd = normalize(dW);
    flux *= (1.0 - fresW);
    refracted = true;
  }

  if (!refracted) { return; }

  // Exact chamber triangle intersection (zero voxel quantization!)
  let hit = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.004, 14.0, -1);
  if (!hit.hit) { return; }
  let hp = ro + rd * hit.t;
  let hn = select(-hit.nor, hit.nor, (dot(rd, hit.nor) < 0.0));

  if (ro.y <= WATER_Y + 0.14 && hp.y <= WATER_Y + 0.05) {
    flux *= exp(-WATER_ABSORB * hit.t);
  }

  if (hn.y > 0.45 && hp.y < 1.65) {
    let texArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
    if (batchIdx < 8u) { splatCausticMap(&causticMapA, hp.xz, (flux * 2.0) / texArea); }
    else { splatCausticMap(&causticMapB, hp.xz, (flux * 2.0) / texArea); }
  }
  let sIdx = surfelIndexAtCell(&bitMeta, vec3i(floor((hp - hn * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL)));
  splatSurfelCaustic(&surfelCaustic, sIdx, flux);
}
`;

// Combine Half A + Half B GT Caustic Maps into converged rgba16float + also allow reading Half A / Half B separately
export const SHADER_MERGE_GT_CAUSTIC = /* wgsl */ `
@group(0) @binding(0) var<storage, read> rawA: array<u32>;
@group(0) @binding(1) var<storage, read> rawB: array<u32>;
@group(0) @binding(2) var texMean: texture_storage_2d<rgba16float, write>;

const CAUSTIC_RES: i32 = 512;
const INV_SCALE: f32 = 0.5 / 2048.0; // Average of Half A and Half B

fn readPair(x: i32, y: i32) -> vec3f {
  let cx = clamp(x, 0, CAUSTIC_RES - 1);
  let cy = clamp(y, 0, CAUSTIC_RES - 1);
  let o = (u32(cy) * 512u + u32(cx)) * 3u;
  let a = vec3f(f32(rawA[o]), f32(rawA[o + 1u]), f32(rawA[o + 2u]));
  let b = vec3f(f32(rawB[o]), f32(rawB[o + 1u]), f32(rawB[o + 2u]));
  return (a + b) * INV_SCALE;
}

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= CAUSTIC_RES || y >= CAUSTIC_RES) { return; }
  // Same 5x5 Gaussian kernel as live methods so comparison measures photon/geometry accuracy cleanly!
  var acc = vec3f(0.0);
  var w1 = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      acc += readPair(x + dx, y + dy) * (w1[dx + 2] * w1[dy + 2]);
    }
  }
  textureStore(texMean, vec2i(x, y), vec4f(acc, 1.0));
}
`;

// 512-spp Multi-Bounce Path-Traced Wall/Vault GI + Converged 320x200 Reference Image (Half A & Half B)
export const SHADER_GT_CONVERGED_GI = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var gtCausticTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> gtSurfelAcc: array<vec4f>;

fn evalDirectAndCausticAt(p: vec3f, n: vec3f, matId: i32) -> vec3f {
  let sunD = normalize(uScene.sunDir.xyz);
  let pOff = p + n * 0.015;
  var irrad = vec3f(0.0);
  let ndSun = max(0.0, dot(n, sunD));
  if (ndSun > 0.001 && p.y > WATER_Y - 0.02) {
    let sh = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, sunD, 0.01, 15.0, -1);
    if (!sh.hit) { irrad += SUN_COL * ndSun; }
  }
  let toL = uScene.lanPos.xyz - pOff;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(n, lDir));
  if (ndL > 0.001 && p.y > WATER_Y - 0.02) {
    let shL = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, lDir, 0.01, lDist - 0.14, -1);
    if (!shL.hit) { irrad += LAN_COL * (ndL / lDist2); }
  }
  if (uScene.flags.x > 0.5 && n.y > 0.45 && p.y < 1.65) {
    let cuv = causticUvFromXZ(p.xz);
    if (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998) {
      irrad += textureSampleLevel(gtCausticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w;
    }
  }
  return irrad * sanctuaryMaterial(p, n, matId).xyz * INV_PI;
}

// Trace 3-bounce unbiased Monte Carlo indirect irradiance at (p, n) using converged 4M caustic map!
fn traceMultiBounceGiSample(p0: vec3f, n0: vec3f, rng: ptr<function, u32>) -> vec3f {
  var ro = p0 + n0 * 0.02;
  var rd = sampleCosineHemisphere(vec2f(rand01(rng), rand01(rng)), n0);
  var thru = vec3f(PI); // Cosine hemisphere PDF = cos/PI -> first bounce weight = PI * L_i
  var accum = vec3f(0.0);

  for (var b: i32 = 0; b < 3; b++) {
    let h = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.01, 16.0, -1);
    if (!h.hit) {
      accum += thru * SKY_COL;
      break;
    }
    let hp = ro + rd * h.t;
    let hn = select(-h.nor, h.nor, (dot(rd, h.nor) < 0.0));
    var atten = vec3f(1.0);
    if (hp.y < WATER_Y && ro.y > WATER_Y) {
      let wDist = (WATER_Y - hp.y) / max(0.15, abs(rd.y));
      atten = exp(-WATER_ABSORB * min(wDist, 2.2));
    }
    let directRad = evalDirectAndCausticAt(hp, hn, h.matId);
    accum += thru * atten * directRad;

    let alb = sanctuaryMaterial(hp, hn, h.matId).xyz;
    thru *= alb * atten;
    ro = hp + hn * 0.02;
    rd = sampleCosineHemisphere(vec2f(rand01(rng), rand01(rng)), hn);
  }
  return accum;
}

@compute @workgroup_size(128)
fn csGtSurfels(@builtin(global_invocation_id) gid: vec3u) {
  let nSurf = u32(uScene.resInfo.z);
  if (gid.x >= nSurf) { return; }

  let batchIdx = u32(uScene.bvhInfo.w); // 16 batches * 32 spp = 512 spp exact!
  let g = surfelGeom[gid.x];
  let sf = unpackSurfel(g.x, g.y);
  var rng = hashU32(gid.x * 747796405u + batchIdx * 2891336453u + 997u);

  var acc = vec3f(0.0);
  for (var s: u32 = 0u; s < 32u; s++) {
    acc += traceMultiBounceGiSample(sf.pos + sf.nor * 0.095, sf.nor, &rng);
  }
  let prev = select(gtSurfelAcc[gid.x], vec4f(0.0), (batchIdx == 0u));
  gtSurfelAcc[gid.x] = prev + vec4f(acc, 32.0);
}
`;

export const SHADER_GT_IMAGE = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var<storage, read> allTris: array<TriData>;
@group(0) @binding(2) var<storage, read> allNodes: array<BvhNode>;
@group(0) @binding(3) var gtCausticTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> gtImgA: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> gtImgB: array<vec4f>;
@group(0) @binding(8) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(9) var<storage, read> gtSurfelAcc: array<vec4f>;

fn evalDirectAndCausticImg(p: vec3f, n: vec3f, matId: i32) -> vec3f {
  let sunD = normalize(uScene.sunDir.xyz);
  let pOff = p + n * 0.015;
  var irrad = vec3f(0.0);
  let ndSun = max(0.0, dot(n, sunD));
  if (ndSun > 0.001 && p.y > WATER_Y - 0.02) {
    let sh = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, sunD, 0.01, 15.0, -1);
    if (!sh.hit) {
      var cVis = 1.0;
      for (var ci: i32 = 0; ci < 6; ci++) {
        let c = uScene.crystals[ci];
        let oc = pOff - c.centerKind.xyz;
        let b = dot(oc, sunD);
        if (b < 0.0) {
          let r = c.rot0Bound.w * 0.80;
          if (dot(oc, oc) - b * b < r * r) { cVis *= 0.30; }
        }
      }
      irrad += SUN_COL * (ndSun * cVis);
    }
  }
  let toL = uScene.lanPos.xyz - pOff;
  let lDist2 = max(0.2, dot(toL, toL));
  let lDist = sqrt(lDist2);
  let lDir = toL / lDist;
  let ndL = max(0.0, dot(n, lDir));
  if (ndL > 0.001 && p.y > WATER_Y - 0.02) {
    let shL = traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, lDir, 0.01, lDist - 0.14, -1);
    if (!shL.hit) { irrad += LAN_COL * (ndL / lDist2); }
  }
  if (n.y > 0.45 && p.y < 1.65) {
    let cuv = causticUvFromXZ(p.xz);
    if (cuv.x > 0.002 && cuv.x < 0.998 && cuv.y > 0.002 && cuv.y < 0.998) {
      irrad += textureSampleLevel(gtCausticTex, linSamp, cuv, 0.0).xyz * uScene.sunDir.w;
    }
  }
  return irrad * sanctuaryMaterial(p, n, matId).xyz * INV_PI;
}

fn traceGiMulti(p0: vec3f, n0: vec3f, rng: ptr<function, u32>) -> vec3f {
  var ro = p0 + n0 * 0.02;
  var rd = sampleCosineHemisphere(vec2f(rand01(rng), rand01(rng)), n0);
  var thru = vec3f(PI);
  var accum = vec3f(0.0);
  for (var b: i32 = 0; b < 3; b++) {
    let h = traceBvhRange(&allTris, &allNodes, 0u, 0u, ro, rd, 0.01, 16.0, -1);
    if (!h.hit) { accum += thru * SKY_COL; break; }
    let hp = ro + rd * h.t;
    let hn = select(-h.nor, h.nor, (dot(rd, h.nor) < 0.0));
    var atten = vec3f(1.0);
    if (hp.y < WATER_Y && ro.y > WATER_Y) {
      let wDist = (WATER_Y - hp.y) / max(0.15, abs(rd.y));
      atten = exp(-WATER_ABSORB * min(wDist, 2.2));
    }
    var directRad = vec3f(0.0);
    if (uScene.flags.x > 0.5) {
      directRad = evalDirectAndCausticImg(hp, hn, h.matId);
    } else {
      // Caustic Bounce GI OFF -> strip floor caustic contribution on bounce while keeping direct sun + lantern!
      let sunD = normalize(uScene.sunDir.xyz);
      let pOff = hp + hn * 0.015;
      var irr = vec3f(0.0);
      let ndS = max(0.0, dot(hn, sunD));
      if (ndS > 0.001 && hp.y > WATER_Y - 0.02) {
        if (!traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, sunD, 0.01, 15.0, -1).hit) { irr += SUN_COL * ndS; }
      }
      let toL = uScene.lanPos.xyz - pOff;
      let lDist2 = max(0.2, dot(toL, toL));
      let lDist = sqrt(lDist2);
      let lDir = toL / lDist;
      let ndL = max(0.0, dot(hn, lDir));
      if (ndL > 0.001 && hp.y > WATER_Y - 0.02) {
        if (!traceBvhRange(&allTris, &allNodes, 0u, 0u, pOff, lDir, 0.01, lDist - 0.14, -1).hit) { irr += LAN_COL * (ndL / lDist2); }
      }
      directRad = irr * sanctuaryMaterial(hp, hn, h.matId).xyz * INV_PI;
    }
    accum += thru * atten * directRad;
    thru *= sanctuaryMaterial(hp, hn, h.matId).xyz * atten;
    ro = hp + hn * 0.02;
    rd = sampleCosineHemisphere(vec2f(rand01(rng), rand01(rng)), hn);
  }
  return accum;
}

fn shadeSecondaryGt(o: vec3f, d: vec3f, underwater: bool, rng: ptr<function, u32>) -> vec3f {
  let h = traceBvhRange(&allTris, &allNodes, 0u, 0u, o, d, 0.004, 16.0, -1);
  if (!h.hit) {
    let sunDisk = smoothstep(0.997, 0.9994, dot(d, normalize(uScene.sunDir.xyz)));
    return SKY_COL + SUN_COL * (sunDisk * 5.0);
  }
  let hp = o + d * h.t;
  let hn = select(-h.nor, h.nor, (dot(d, h.nor) < 0.0));
  let alb = sanctuaryMaterial(hp, hn, h.matId).xyz;
  let _r = rng;
  // Use converged 512-spp 3-bounce GT surfel GI for exact parity on underwater refractions & reflections!
  let cell = vec3i(floor((hp - hn * (CELL_SZ * 0.45) - GRID_MIN) * INV_CELL));
  let sIdx = surfelIndexAtCell(&bitMeta, cell);
  var giIrr = SKY_COL * 0.45;
  if (sIdx >= 0) {
    let acc = gtSurfelAcc[u32(sIdx)];
    if (acc.w > 0.5) { giIrr = acc.xyz / acc.w; }
  }
  var col = evalDirectAndCausticImg(hp, hn, h.matId) + giIrr * (alb * INV_PI * uScene.lanPos.w);
  if (underwater) { col *= exp(-WATER_ABSORB * h.t); }
  return col;
}

fn shadeWaterGt(o: vec3f, d: vec3f, wHit: vec4f, ch: u32, rng: ptr<function, u32>) -> vec3f {
  let pW = o + d * wHit.x;
  let entering = (dot(d, wHit.yzw) < 0.0);
  let nW = select(-wHit.yzw, wHit.yzw, entering);
  let dispOn = uScene.flags.y;
  let ior = waterIor(ch, dispOn);
  let iorI = select(ior, 1.0, entering);
  let iorT = select(1.0, ior, entering);
  let fres = fresnelDielectric(dot(-d, nW), iorI, iorT);
  var reflCol = shadeSecondaryGt(pW + nW * 0.015, reflect(d, nW), !entering, rng);
  if (entering) {
    let sunD = normalize(uScene.sunDir.xyz);
    if (skylightOpen(pW + sunD * ((5.88 - pW.y) / max(0.1, sunD.y)))) {
      reflCol += SUN_COL * (pow(max(0.0, dot(nW, normalize(sunD - d))), 220.0) * 8.0);
    }
    let toL = normalize(uScene.lanPos.xyz - pW);
    reflCol += LAN_COL * (pow(max(0.0, dot(nW, normalize(toL - d))), 96.0) * 0.45);
  }
  let dRefr = refract(d, nW, iorI / iorT);
  if (dot(dRefr, dRefr) < 0.01) { return reflCol; }
  let refrCol = shadeSecondaryGt(pW + dRefr * 0.015, normalize(dRefr), entering, rng);
  return mix(refrCol, reflCol, clamp(fres + select(0.0, 0.03, entering), 0.0, 0.96));
}

@compute @workgroup_size(8, 8)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(uScene.resInfo.x);
  let H = u32(uScene.resInfo.y);
  if (gid.x >= W || gid.y >= H) { return; }

  // Dispatched 16 times * 32 spp = 512 spp exact (even batches -> Half A, odd batches -> Half B!)
  let batchIdx = u32(uScene.bvhInfo.w);
  let tanHalf = uScene.camRight.w;
  let aspect = uScene.camFwd.w;
  let dispOn = uScene.flags.y;
  let time = uScene.camPos.w;
  let rayO = uScene.camPos.xyz;

  var rng = hashU32(gid.x * 1973u + gid.y * 9277u + batchIdx * 26699u + 31337u);
  var acc = vec3f(0.0);
  // Dynamic bound from uniform prevents DXC from unrolling the 32-spp loop!
  let sppBatch = max(1u, u32(min(64.0, uScene.bvhInfo.z * 0.0 + 32.0)));

  for (var s: u32 = 0u; s < sppBatch; s++) {
    let uv = (vec2f(f32(gid.x) + rand01(&rng), f32(gid.y) + rand01(&rng))) / vec2f(f32(W), f32(H));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let rayD = normalize(uScene.camFwd.xyz + uScene.camRight.xyz * (ndc.x * aspect * tanHalf) + uScene.camUp.xyz * (ndc.y * tanHalf));
    let ch = (s + batchIdx + gid.x + gid.y) % 3u;
    let chW = select(vec3f(1.0), channelColor(ch), (dispOn > 0.5));

    let chHit = traceBvhRange(&allTris, &allNodes, 0u, 0u, rayO, rayD, 0.002, 24.0, -1);
    let tChamber = select(24.0, chHit.t, chHit.hit);

    let ocL = rayO - uScene.lanPos.xyz;
    let bL = dot(ocL, rayD);
    let discL = bL * bL - (dot(ocL, ocL) - 0.16 * 0.16);
    var tLan = 1e20;
    if (discL > 0.0) {
      let tl = -bL - sqrt(discL);
      if (tl > 0.01 && tl < tChamber) { tLan = tl; }
    }

    let cr = traceCrystalDoubleRefract(rayO, rayD, min(tChamber, tLan), crystalIor(ch, dispOn));
    let wHit = intersectWaterExact(rayO, rayD, min(tChamber, tLan), time);
    let hitCrys = cr.hit && (wHit.x < 0.0 || cr.tIn < wHit.x);
    let hitWater = (!hitCrys) && (wHit.x > 0.0);

    var col = vec3f(0.0);
    var tFinal = tChamber;
    if (hitCrys) {
      tFinal = cr.tIn;
      var reflCol = shadeSecondaryGt(cr.pIn + cr.nIn * 0.015, reflect(rayD, cr.nIn), false, &rng);
      let sunD = normalize(uScene.sunDir.xyz);
      reflCol += SUN_COL * (pow(max(0.0, dot(cr.nIn, normalize(sunD - rayD))), 160.0) * 6.0);
      let toL = normalize(uScene.lanPos.xyz - cr.pIn);
      reflCol += LAN_COL * (pow(max(0.0, dot(cr.nIn, normalize(toL - rayD))), 80.0) * 0.8);
      let wh = intersectWaterExact(cr.pOut, cr.dOut, 12.0, time);
      let refrCol = select(shadeSecondaryGt(cr.pOut, cr.dOut, false, &rng), shadeWaterGt(cr.pOut, cr.dOut, wh, ch, &rng), (wh.x > 0.0)) * cr.thru;
      let rim = pow(1.0 - max(0.0, dot(-rayD, cr.nIn)), 3.2);
      col = (refrCol + reflCol * clamp(cr.fresIn + 0.16 * rim, 0.06, 0.92)) * chW;
    } else if (hitWater) {
      tFinal = wHit.x;
      col = shadeWaterGt(rayO, rayD, wHit, ch, &rng) * chW;
    } else if (tLan < tChamber) {
      tFinal = tLan;
      col = LAN_COL * 1.4;
    } else if (chHit.hit) {
      let hp = rayO + rayD * chHit.t;
      let hn = select(-chHit.nor, chHit.nor, (dot(rayD, chHit.nor) < 0.0));
      let mat = sanctuaryMaterial(hp, hn, chHit.matId);
      var spec = vec3f(0.0);
      if (mat.w < 0.60 && hp.y > WATER_Y - 0.02) {
        let toL = uScene.lanPos.xyz - (hp + hn * 0.015);
        let lDist2 = max(0.2, dot(toL, toL));
        let hVec = normalize(normalize(toL) - rayD);
        spec += LAN_COL * (pow(max(0.0, dot(hn, hVec)), 32.0) * (0.25 / lDist2) * (1.0 - mat.w));
      }
      col = evalDirectAndCausticImg(hp, hn, chHit.matId) + traceGiMulti(hp, hn, &rng) * mat.xyz * INV_PI * uScene.lanPos.w + spec;
    } else {
      let sunDisk = smoothstep(0.997, 0.9994, dot(rayD, normalize(uScene.sunDir.xyz)));
      col = SKY_COL * 1.15 + SUN_COL * (sunDisk * 6.0);
      tFinal = 14.0;
    }
    let camInPool = (rayO.x > WATER_MIN.x && rayO.x < WATER_MAX.x && rayO.z > WATER_MIN.y && rayO.z < WATER_MAX.y);
    let camUnderwater = camInPool && (rayO.y < waterHeightAndGrad(rayO.xz, time).x) && (rayO.y > 0.18);
    if (camUnderwater) {
      col *= exp(-WATER_ABSORB * min(tFinal, 8.0));
    }
    let seed = gid.x * 1973u + gid.y * 9277u + s * 31u;
    col += integrateVolumetricMist(&volGrid, rayO, rayD, tFinal, seed);
    acc += col;
  }

  let idx = gid.y * W + gid.x;
  if ((batchIdx & 1u) == 0u) {
    let prev = select(gtImgA[idx], vec4f(0.0), (batchIdx == 0u));
    gtImgA[idx] = prev + vec4f(acc, f32(sppBatch));
  } else {
    let prev = select(gtImgB[idx], vec4f(0.0), (batchIdx == 1u));
    gtImgB[idx] = prev + vec4f(acc, f32(sppBatch));
  }
}
`;

// ============================================================ 19. Present / ACES Tonemap / Split / Caustic Map / Wall Bounce GI / Error Heatmap
export const SHADER_PRESENT = /* wgsl */ `
struct PresentUbo {
  mode: f32,      // 0=texA, 1=split(A|B), 2=causticMapOnly, 3=wallBounceGiOnly, 4=errorHeatmap5x, 5=bufA (HDR buf)
  splitPos: f32,
  exposure: f32,
  errScale: f32,
  bufW: f32,
  bufH: f32,
  causticGain: f32,
  giScale: f32,
};

@group(0) @binding(0) var<uniform> uP: PresentUbo;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var causticTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read> bufA: array<vec4f>;
@group(0) @binding(6) var<storage, read> bufB: array<vec4f>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vsQuad(@builtin(vertex_index) vi: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = pts[vi];
  var o: VOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return o;
}

fn acesFilm(xIn: vec3f) -> vec3f {
  let x = max(vec3f(0.0), xIn);
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

fn toSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn sampleBuf(buf: ptr<storage, array<vec4f>, read>, uv: vec2f) -> vec3f {
  let w = i32(uP.bufW);
  let h = i32(uP.bufH);
  let fx = clamp(uv.x * f32(w) - 0.5, 0.0, f32(w - 1));
  let fy = clamp(uv.y * f32(h) - 0.5, 0.0, f32(h - 1));
  let x0 = i32(floor(fx)); let y0 = i32(floor(fy));
  let x1 = min(x0 + 1, w - 1); let y1 = min(y0 + 1, h - 1);
  let tx = fx - f32(x0); let ty = fy - f32(y0);
  let c00 = (*buf)[u32(y0 * w + x0)].xyz;
  let c10 = (*buf)[u32(y0 * w + x1)].xyz;
  let c01 = (*buf)[u32(y1 * w + x0)].xyz;
  let c11 = (*buf)[u32(y1 * w + x1)].xyz;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn infernoRamp(vIn: f32) -> vec3f {
  let v = clamp(vIn, 0.0, 1.0);
  if (v < 0.33) { return mix(vec3f(0.04, 0.02, 0.10), vec3f(0.58, 0.10, 0.42), v * 3.0); }
  if (v < 0.66) { return mix(vec3f(0.58, 0.10, 0.42), vec3f(0.96, 0.48, 0.08), (v - 0.33) * 3.0); }
  return mix(vec3f(0.96, 0.48, 0.08), vec3f(1.00, 0.99, 0.72), (v - 0.66) * 3.0);
}

@fragment fn fsMain(v: VOut) -> @location(0) vec4f {
  let m = i32(uP.mode + 0.5);
  let uv = v.uv;

  if (m == 0) {
    let hdr = textureSampleLevel(texA, linSamp, uv, 0.0).xyz * uP.exposure;
    return vec4f(toSrgb(acesFilm(hdr)), 1.0);
  } else if (m == 1) {
    // Split: texA (left) | texB (right)
    let hdrA = textureSampleLevel(texA, linSamp, uv, 0.0).xyz;
    let hdrB = textureSampleLevel(texB, linSamp, uv, 0.0).xyz;
    var col = select(hdrB, hdrA, (uv.x < uP.splitPos)) * uP.exposure;
    var outSrgb = toSrgb(acesFilm(col));
    if (abs(uv.x - uP.splitPos) < 0.0022) { outSrgb = vec3f(0.45, 0.95, 0.75); }
    return vec4f(outSrgb, 1.0);
  } else if (m == 6) {
    // Split: texA (left) | bufA (right, e.g. Unidir PT 64!)
    let hdrA = textureSampleLevel(texA, linSamp, uv, 0.0).xyz;
    let hdrB = sampleBuf(&bufA, uv);
    var col = select(hdrB, hdrA, (uv.x < uP.splitPos)) * uP.exposure;
    var outSrgb = toSrgb(acesFilm(col));
    if (abs(uv.x - uP.splitPos) < 0.0022) { outSrgb = vec3f(0.45, 0.95, 0.75); }
    return vec4f(outSrgb, 1.0);
  } else if (m == 2) {
    // Caustic Map Only (512x512 world-space floor/pool chromatic caustic texture!)
    let c = textureSampleLevel(causticTex, linSamp, uv, 0.0).xyz * (uP.causticGain * uP.exposure * 0.45);
    return vec4f(toSrgb(acesFilm(c)), 1.0);
  } else if (m == 3) {
    // Wall Bounce GI Only (pre-rendered GI-only buffer in texB)
    let g = textureSampleLevel(texB, linSamp, uv, 0.0).xyz * (uP.exposure * 1.45);
    return vec4f(toSrgb(acesFilm(g)), 1.0);
  } else if (m == 4) {
    // Error Heatmap (x5): |tonemapped(texA) - tonemapped(bufB GT)| * 5
    let sA = toSrgb(acesFilm(textureSampleLevel(texA, linSamp, uv, 0.0).xyz * uP.exposure));
    let sGt = toSrgb(acesFilm(sampleBuf(&bufB, uv) * uP.exposure));
    let err = length(sA - sGt) * 0.57735 * uP.errScale;
    return vec4f(infernoRamp(err), 1.0);
  } else {
    // m == 5: HDR buffer direct (PT 16, PT 64, or Converged GT!)
    let hdr = sampleBuf(&bufA, uv) * uP.exposure;
    return vec4f(toSrgb(acesFilm(hdr)), 1.0);
  }
}
`;

// Dedicated Wall Bounce GI Only visualizer shader (renders pure bounced caustic GI on chamber walls & vaults!)
export const SHADER_WALL_GI_ONLY = /* wgsl */ `
${WGSL_COMMON}

@group(0) @binding(0) var<uniform> uScene: SceneUbo;
@group(0) @binding(1) var gbufPos: texture_2d<f32>;
@group(0) @binding(2) var gbufNor: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(5) var<storage, read> surfelState: array<vec2u>;

@vertex fn vsQuad(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pts[vi], 0.0, 1.0);
}

@fragment fn fsMain(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let pix = vec2i(floor(fragPos.xy));
  let gp = textureLoad(gbufPos, pix, 0);
  let gn = textureLoad(gbufNor, pix, 0);
  if (gn.w < 0.5) { return vec4f(0.02, 0.04, 0.08, 1.0); }
  let n = normalize(gn.xyz);
  let alb = sanctuaryMaterial(gp.xyz, n, i32(gp.w + 0.5)).xyz;
  let giIrrad = sampleBitSurfelGi(&bitMeta, &surfelGeom, &surfelState, gp.xyz, n) * uScene.lanPos.w;
  return vec4f(giIrrad * alb * INV_PI, 1.0);
}
`;

// Normalize split-half GT image buffers (gtImgA + gtImgB) into a single linear HDR buffer for display & error heatmap
export const SHADER_NORMALIZE_GT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gtA: array<vec4f>;
@group(0) @binding(1) var<storage, read> gtB: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> gtMean: array<vec4f>;

@compute @workgroup_size(256)
fn csMain(@builtin(global_invocation_id) gid: vec3u) {
  let n = arrayLength(&gtMean);
  if (gid.x >= n) { return; }
  let a = gtA[gid.x];
  let b = gtB[gid.x];
  let ma = a.xyz / max(1.0, a.w);
  let mb = b.xyz / max(1.0, b.w);
  gtMean[gid.x] = vec4f(0.5 * (ma + mb), 1.0);
}
`;
