// Shaders, Scene Builder & Bitfield Baker for resonant/rc3d-bitfield.html
// Experiment: 64-Bit-Bitfield-Accelerated 3D Radiance Cascades (Zero-Noise, 1-Frame-Settle GI)
//
// World: 24 m x 12 m x 24 m Dynamic Sunlit Courtyard & Vaulted Colonnade
//   Bounds: [-12, 0, -12] to [+12, 12, +12]
//   96 KB 2-Level 64-Bit Occupancy Bitfield:
//     Fine grid: 128 x 64 x 96 = 786,432 voxels (cellSz = 0.1875 x 0.1875 x 0.25 m)
//     Bricks:    32 x 16 x 24 = 12,288 bricks of 4x4x4 voxels (64 bits/brick = 96.0 KB)
//     Coarse:    384 u32 = 1.5 KB
//   4-Cascade 3D Radiance Cascades (penumbra-invariant 2x spatial / 4x angular):
//     C0 [0.00,  1.55 m]: 32 x 16 x 32 probes (16,384) x   8 equal-area octant dirs = 131,072 rays
//     C1 [1.50,  4.55 m]: 16 x  8 x 16 probes ( 2,048) x  32 equal-area octant dirs =  65,536 rays
//     C2 [4.50, 13.55 m]:  8 x  4 x  8 probes (   256) x 128 equal-area octant dirs =  32,768 rays
//     C3 [13.50, 42.0 m]:  4 x  2 x  4 probes (    32) x 512 equal-area octant dirs =  16,384 rays
//     Total: 245,760 deterministic rays/frame, 1.875 MB cascade buffer + 512 KB compact C0
//
// Strict WebGPU invariants enforced:
//   - <= 8 storage buffers/compute stage, <= 4 storage buffers/fragment stage
//   - Workgroup shared memory <= 16,384 B, uniform barriers only
//   - Parenthesized select(f, t, (cond)), zero reserved WGSL keywords, firstInstance = 0

export const WORLD_MIN = [-12.0, 0.0, -12.0];
export const WORLD_MAX = [12.0, 12.0, 12.0];
export const WORLD_SPAN = [24.0, 12.0, 24.0];

export const FINE_DIM = [128, 64, 96];
export const COARSE_DIM = [32, 16, 24];
export const NUM_BRICKS = 32 * 16 * 24; // 12,288
export const COARSE_U32 = NUM_BRICKS / 32; // 384

export const MAX_DYN_BOXES = 8; // 0: breachable shutter, 1..6: 6 moving colored slabs
export const DYN_MICRO_PER_BOX = 96; // 6 faces * 4x4
export const TOTAL_DYN_MICRO = MAX_DYN_BOXES * DYN_MICRO_PER_BOX; // 768

// Bitfield metadata layout inside bitGridMeta (single u32 storage buffer)
export const OFF_COARSE = 0;
export const OFF_BRICK_BASE = OFF_COARSE + COARSE_U32; // 384
export const OFF_DYN_BRICK = OFF_BRICK_BASE + NUM_BRICKS; // 12,672
export const OFF_FINE_LIVE = OFF_DYN_BRICK + NUM_BRICKS; // 24,960 (2 u32/brick = 96 KB)
export const OFF_FINE_STATIC = OFF_FINE_LIVE + NUM_BRICKS * 2; // 49,536 (2 u32/brick = 96 KB, surface surfels)
export const OFF_FINE_SOLID = OFF_FINE_STATIC + NUM_BRICKS * 2; // 74,112 (2 u32/brick = 96 KB, true solid interiors)
export const OFF_DYN_RAD = OFF_FINE_SOLID + NUM_BRICKS * 2; // 98,688
export const META_TOTAL_U32 = OFF_DYN_RAD + TOTAL_DYN_MICRO; // 99,456 (~397.8 KB)

// 3D Radiance Cascades layout (exact 2x spatial down, 4x angular up -> rays halve per cascade)
// Parallax-safe interval overlap (>= max child-to-parent shift) eliminates thin-wall tunneling leaks!
export const RC_CASCADES = [
  { level: 0, dim: [32, 16, 32], nProbes: 16384, angN: 1, nDirs: 8,   offset: 0,      tStart: 0.00, tEnd: 2.25 },
  { level: 1, dim: [16,  8, 16], nProbes:  2048, angN: 2, nDirs: 32,  offset: 131072, tStart: 1.15, tEnd: 6.10 },
  { level: 2, dim: [ 8,  4,  8], nProbes:   256, angN: 4, nDirs: 128, offset: 196608, tStart: 3.80, tEnd: 16.00 },
  { level: 3, dim: [ 4,  2,  4], nProbes:    32, angN: 8, nDirs: 512, offset: 229376, tStart: 11.50, tEnd: 44.00 },
];
export const RC_TOTAL_ENTRIES = 131072 + 65536 + 32768 + 16384; // 245,760 entries (1.875 MB as vec2u)
export const RC_PROBE_OFFSETS = [0, 16384, 16384 + 2048, 16384 + 2048 + 256];
export const RC_TOTAL_PROBES = 16384 + 2048 + 256 + 32; // 18,720 probes across C0..C3

// DDGI baseline layout (16x8x16 = 2,048 probes, 32 rays/probe, 8x8 irrad + 16x16 Chebyshev depth)
export const DDGI_DIM = [16, 8, 16];
export const DDGI_PROBES = 16 * 8 * 16; // 2,048
export const DDGI_RAYS = 32;
export const DDGI_IRRAD_RES = 8; // 8x8 = 64 vec2u / probe -> 131,072 vec2u = 1.0 MB
export const DDGI_DEPTH_RES = 16; // 16x16 = 256 u32 / probe -> 524,288 u32 = 2.0 MB
export const DDGI_IRRAD_U32 = DDGI_PROBES * DDGI_IRRAD_RES * DDGI_IRRAD_RES * 2; // 262,144 u32
export const DDGI_DEPTH_U32 = DDGI_PROBES * DDGI_DEPTH_RES * DDGI_DEPTH_RES; // 524,288 u32
export const DDGI_ATLAS_U32 = DDGI_IRRAD_U32 + DDGI_DEPTH_U32; // 786,432 u32 = 3.0 MB

// Bit-Surfel EMA baseline probe texture dimensions
export const BIT_PROBE_DIM = [32, 16, 32];

// Sealed dark alcove interior bounds (for exact lightLeakRmse measurement!)
// Thin 0.38 m sunlit East wall (x = 2.20..2.58) & sunlit roof (y = 4.20..4.58)
export const ALCOVE_MIN = [-3.2, 0.05, -11.25];
export const ALCOVE_MAX = [2.15, 4.18, -7.25];

// ============================================================================
// 1. CPU Packing & Deterministic Courtyard / Colonnade Scene Construction
// ============================================================================
export function packRGB9E5(r, g, b) {
  const cr = Math.max(0, Math.min(65408.0, Number.isFinite(r) ? r : 0));
  const cg = Math.max(0, Math.min(65408.0, Number.isFinite(g) ? g : 0));
  const cb = Math.max(0, Math.min(65408.0, Number.isFinite(b) ? b : 0));
  const maxC = Math.max(cr, cg, cb);
  if (maxC <= 1e-7) return 0;
  let expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxC)) + 16));
  let denom = Math.pow(2, expShared - 24);
  if (Math.floor(maxC / denom + 0.5) >= 512 && expShared < 31) {
    expShared += 1;
    denom *= 2.0;
  }
  const rm = Math.max(0, Math.min(511, Math.floor(cr / denom + 0.5)));
  const gm = Math.max(0, Math.min(511, Math.floor(cg / denom + 0.5)));
  const bm = Math.max(0, Math.min(511, Math.floor(cb / denom + 0.5)));
  return ((expShared << 27) | (bm << 18) | (gm << 9) | rm) >>> 0;
}

function packOct8(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const t0 = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const t1 = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = t0; oy = t1;
  }
  return [
    Math.max(0, Math.min(255, Math.round((ox * 0.5 + 0.5) * 255))),
    Math.max(0, Math.min(255, Math.round((oy * 0.5 + 0.5) * 255))),
  ];
}

function packBitSurfel(lx4, ly4, lz4, nx, ny, nz, ds, axis, ext, ar, ag, ab) {
  const [qx, qy] = packOct8(nx, ny, nz);
  const w0 = (
    (lx4 & 15) |
    ((ly4 & 15) << 4) |
    ((lz4 & 15) << 8) |
    ((qx & 255) << 12) |
    ((qy & 255) << 20) |
    ((ds ? 1 : 0) << 28) |
    ((axis & 7) << 29)
  ) >>> 0;
  const c = (v, m) => Math.round(Math.sqrt(Math.max(0, Math.min(1, v))) * m);
  const w1 = (
    c(ar, 31) |
    (c(ag, 63) << 5) |
    (c(ab, 31) << 11) |
    ((ext[0] & 15) << 16) |
    ((ext[1] & 15) << 20) |
    ((ext[2] & 15) << 24) |
    ((ext[3] & 15) << 28)
  ) >>> 0;
  return [w0, w1];
}

// Deterministic world-space procedural stone / terracotta / cobalt modulation (100% matched in WGSL!)
export function evalProceduralAlbedoCpu(px, py, pz, base, matId) {
  const m = Math.round(matId);
  let k = 1.0;
  if (m === 0) {
    // Courtyard limestone flagstones
    const tx = Math.abs((px * 0.75) - Math.floor(px * 0.75) - 0.5);
    const tz = Math.abs((pz * 0.75) - Math.floor(pz * 0.75) - 0.5);
    const mortar = (tx > 0.465 || tz > 0.465) ? 0.80 : 1.0;
    const h = Math.sin(Math.floor(px * 0.75) * 12.9898 + Math.floor(pz * 0.75) * 78.233) * 43758.5453;
    const tileVar = 0.93 + 0.13 * (h - Math.floor(h));
    k = mortar * tileVar;
  } else if (m === 1 || m === 2 || m === 3) {
    // Dressed masonry ashlar courses on walls & colonnade
    const row = Math.floor(py * 1.35);
    const u = (px + pz) * 0.62 + (row & 1) * 0.5;
    const fy = (py * 1.35) - row;
    const fu = u - Math.floor(u);
    const seam = (fy < 0.055 || fu < 0.04) ? 0.84 : 1.0;
    const h = Math.sin(Math.floor(u) * 23.14 + row * 51.7) * 19432.2;
    k = seam * (0.94 + 0.11 * (h - Math.floor(h)));
  }
  return [
    Math.max(0.02, Math.min(0.95, base[0] * k)),
    Math.max(0.02, Math.min(0.95, base[1] * k)),
    Math.max(0.02, Math.min(0.95, base[2] * k)),
  ];
}

export function buildCourtyardScene() {
  // Static architectural boxes: { min:[x,y,z], max:[x,y,z], alb:[r,g,b], matId }
  const boxes = [];
  const addBox = (x0, y0, z0, x1, y1, z1, alb, matId = 3) => {
    boxes.push({
      min: [Math.min(x0, x1), Math.min(y0, y1), Math.min(z0, z1)],
      max: [Math.max(x0, x1), Math.max(y0, y1), Math.max(z0, z1)],
      alb: [...alb],
      matId,
    });
  };

  const LIMESTONE = [0.71, 0.66, 0.57];
  const FLOOR_STONE = [0.64, 0.59, 0.51];
  const DARK_STONE = [0.46, 0.43, 0.39];
  const TERRACOTTA = [0.82, 0.27, 0.13];
  const COBALT = [0.14, 0.37, 0.82];
  const OCHRE = [0.80, 0.62, 0.26];
  const ALCOVE_STONE = [0.58, 0.54, 0.49];

  // 1. Courtyard & Colonnade Floor
  addBox(-12.0, 0.0, -12.0, 12.0, 0.24, 12.0, FLOOR_STONE, 0);

  // 2. Perimeter Walls
  // West Terracotta Bounce Wall (blasted by East-North sun -> strong warm orange-red bounce!)
  addBox(-12.0, 0.24, -12.0, -11.2, 8.8, 12.0, TERRACOTTA, 1);
  // West wall top limestone coping + 3 architectural pilasters
  addBox(-12.0, 8.8, -12.0, -11.0, 9.4, 12.0, LIMESTONE, 3);
  for (const pz of [-6.0, 0.0, 6.0]) {
    addBox(-11.2, 0.24, pz - 0.55, -10.55, 8.8, pz + 0.55, TERRACOTTA, 1);
    addBox(-11.2, 0.24, pz - 0.72, -10.40, 0.85, pz + 0.72, DARK_STONE, 3);
  }

  // South Wall: Sunlit Cobalt Bounce Panel + Limestone cornice!
  addBox(-11.2, 0.24, 11.2, 12.0, 6.8, 12.0, COBALT, 2);
  addBox(-11.2, 6.8, 11.0, 12.0, 9.4, 12.0, LIMESTONE, 3);
  // Decorative cobalt pilasters on South wall
  for (const px of [-6.5, -1.5, 3.5]) {
    addBox(px - 0.45, 0.24, 10.65, px + 0.45, 6.8, 11.2, COBALT, 2);
  }

  // North Limestone Wall
  addBox(-11.2, 0.24, -12.0, 12.0, 9.4, -11.2, LIMESTONE, 3);

  // 3. East Colonnade Outer Wall WITH Breachable 4.8 m x 4.0 m Opening (z in [-2.4, 2.4], y in [0.85, 4.85])
  addBox(11.2, 0.24, -11.2, 12.0, 9.4, -2.4, LIMESTONE, 3); // North solid section
  addBox(11.2, 0.24,   2.4, 12.0, 9.4, 11.2, LIMESTONE, 3); // South solid section
  addBox(11.2, 0.24,  -2.4, 12.0, 0.85, 2.4, LIMESTONE, 3); // Sill under breachable opening
  addBox(11.2, 4.85,  -2.4, 12.0, 9.4,  2.4, LIMESTONE, 3); // Lintel over breachable opening
  // Interior terracotta wainscoting band along East colonnade wall (below opening / along bays)
  addBox(10.95, 0.24, -11.2, 11.2, 1.5, -2.4, OCHRE, 3);
  addBox(10.95, 0.24,   2.4, 11.2, 1.5, 11.2, OCHRE, 3);

  // 4. East Colonnade Vaulted Roof, Ribs & Upper Gallery Parapet (x in [3.4, 11.2])
  addBox(3.4, 5.55, -11.2, 11.2, 6.15, 11.2, LIMESTONE, 3); // Roof cornice slab
  addBox(3.44, 6.13, -11.2, 3.92, 7.55, 11.2, LIMESTONE, 3); // Upper gallery parapet (4cm step-back + 2cm tuck into roof eliminates y=6.15 edge seam!)
  // Longitudinal arcade entablature beam above arches
  addBox(3.45, 4.75, -11.2, 4.35, 5.55, 11.2, LIMESTONE, 3);

  // 5. East Colonnade Columns, Vaulted Ceiling Ribs & Segmented Stone Arches (6 columns -> 5 arched bays)
  const colZ = [-10.0, -6.0, -2.0, 2.0, 6.0, 10.0];
  for (let i = 0; i < colZ.length; i++) {
    const cz = colZ[i];
    // Column plinth, shaft, capital
    addBox(3.45, 0.24, cz - 0.52, 4.35, 0.68, cz + 0.52, DARK_STONE, 3);
    addBox(3.56, 0.68, cz - 0.38, 4.24, 4.10, cz + 0.38, LIMESTONE, 3);
    addBox(3.44, 4.10, cz - 0.50, 4.36, 4.42, cz + 0.50, OCHRE, 3);
    // Transverse vaulted ceiling rib inside colonnade
    addBox(4.35, 5.05, cz - 0.30, 11.2, 5.55, cz + 0.30, DARK_STONE, 3);
    // Upper parapet merlon pier
    addBox(3.38, 7.55, cz - 0.42, 3.98, 8.20, cz + 0.42, OCHRE, 3);
  }
  // Segmented arches between each adjacent pair of columns (2 stepped haunch blocks per bay -> crisp arch!)
  for (let i = 0; i < colZ.length - 1; i++) {
    const zA = colZ[i], zB = colZ[i + 1];
    const zMid = 0.5 * (zA + zB);
    // Lower spandrel haunches
    addBox(3.54, 4.12, zA + 0.38, 4.26, 4.75, zA + 0.96, LIMESTONE, 3);
    addBox(3.54, 4.12, zB - 0.96, 4.26, 4.75, zB - 0.38, LIMESTONE, 3);
    // Upper arch shoulders
    addBox(3.54, 4.46, zA + 0.96, 4.26, 4.75, zMid - 0.48, LIMESTONE, 3);
    addBox(3.54, 4.46, zMid + 0.48, 4.26, 4.75, zB - 0.96, LIMESTONE, 3);
  }

  // 6. Sealed Dark Thin-Walled Alcove (Light-Leak Torture Test!)
  // Located in North Courtyard: x in [-3.4, 2.2], y in [0.24, 4.2], z in [-11.2, -7.2]
  // East wall (x = 2.20..2.58, 0.38 m thin!) and Roof (y = 4.20..4.58, 0.38 m thin!) receive BLAZING DIRECT SUN!
  // Narrow shadowed South entrance (x in [-2.6, -0.6], y in [0.24, 2.75]) lets cameras see straight into the dark interior!
  addBox(-3.78, 0.24, -11.2, -3.40, 4.58, -6.82, ALCOVE_STONE, 3); // West wall
  addBox( 2.20, 0.24, -11.2,  2.58, 4.58, -6.82, ALCOVE_STONE, 3); // Thin 0.38m sunlit East wall!
  addBox(-3.78, 4.20, -11.2,  2.58, 4.58, -6.82, ALCOVE_STONE, 3); // Thin 0.38m sunlit Roof!
  // South partition wall with shadowed doorway at x in [-2.5, -0.5], y in [0.24, 2.75]
  addBox(-3.40, 0.24, -7.20, -2.50, 4.20, -6.82, ALCOVE_STONE, 3); // Left of doorway
  addBox(-0.50, 0.24, -7.20,  2.20, 4.20, -6.82, ALCOVE_STONE, 3); // Right of doorway (blocks sun!)
  addBox(-2.50, 2.75, -7.20, -0.50, 4.20, -6.82, ALCOVE_STONE, 3); // Lintel over doorway

  // 7. Central Courtyard Fountain Plinth & Terracotta/Cobalt Sculpture Accent
  addBox(-5.6, 0.24, 1.2, -3.0, 0.92, 3.8, DARK_STONE, 3);
  addBox(-4.8, 0.92, 2.0, -3.8, 2.35, 3.0, TERRACOTTA, 1);

  // Build compact SAH/median BVH over static boxes
  const bvh = buildBoxBvh(boxes);

  // Emit exact triangle mesh for static boxes (pos3, norm3, alb3, matId1 -> 10 floats/vtx)
  const verts = [];
  const indices = [];
  const pushFace = (p0, p1, p2, p3, n, alb, matId) => {
    const base = verts.length / 10;
    for (const p of [p0, p1, p2, p3]) {
      verts.push(p[0], p[1], p[2], n[0], n[1], n[2], alb[0], alb[1], alb[2], matId);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };
  for (const b of boxes) {
    const [x0, y0, z0] = b.min, [x1, y1, z1] = b.max;
    pushFace([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [ 1, 0, 0], b.alb, b.matId);
    pushFace([x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0], [-1, 0, 0], b.alb, b.matId);
    pushFace([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [ 0, 1, 0], b.alb, b.matId);
    pushFace([x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [ 0,-1, 0], b.alb, b.matId);
    pushFace([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [ 0, 0, 1], b.alb, b.matId);
    pushFace([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [ 0, 0,-1], b.alb, b.matId);
  }

  // Pack static boxes + BVH into a single GPU storage buffer (for exact PT GT, DDGI, & exact lantern shadow)
  // Header: [nNodes, nBoxes, 0, 0] (4 u32 = 16 B)
  // Nodes:  nNodes * 8 f32 (min.xyz, leftOrFirst, max.xyz, countOrRight)
  // Boxes:  nBoxes * 12 f32 (min.xyz, matId, max.xyz, 0, alb.rgb, 0)
  const staticSceneBuf = packStaticSceneBuffer(bvh.nodes, bvh.orderedBoxes);

  // Build exact 96 KB 128x64x96 2-level 64-bit brick occupancy bitfield + sub-voxel surfel cache
  const bitfield = buildBitfieldFromBoxes(boxes);
  // Compute normal-offset probe positions (nudges wall-clipping probes into open air, flags deeply buried probes invalid!)
  const rcProbePos = buildRcProbePositions(boxes);

  return {
    boxes,
    bvh,
    staticSceneBuf,
    staticVerts: new Float32Array(verts),
    staticIndices: new Uint32Array(indices),
    bitfield,
    rcProbePos,
  };
}

// Push probes that fall inside static solid boxes out along the shortest exit axis into open air.
// If a probe is deeply buried (requires shifting > maxShift = 0.48 * h), flag valid = 0 so it is
// excluded from tracing, merging, and shading (prevents dark holes & hollow-wall leaks!).
function buildRcProbePositions(boxes) {
  const out = new Float32Array(RC_TOTAL_PROBES * 4);
  const margin = 0.05;
  const pushClear = 0.10;

  const isInsideAny = (px, py, pz, pad) => {
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (px > b.min[0] - pad && px < b.max[0] + pad &&
          py > b.min[1] - pad && py < b.max[1] + pad &&
          pz > b.min[2] - pad && pz < b.max[2] + pad) {
        return i;
      }
    }
    return -1;
  };

  for (let lvl = 0; lvl < RC_CASCADES.length; lvl++) {
    const c = RC_CASCADES[lvl];
    const [PX, PY, PZ] = c.dim;
    const h = 0.75 * Math.pow(2, lvl);
    const maxShift = 0.48 * h;
    const baseOff = RC_PROBE_OFFSETS[lvl];

    for (let pz = 0; pz < PZ; pz++) {
      for (let py = 0; py < PY; py++) {
        for (let px = 0; px < PX; px++) {
          const pIdx = (pz * PY + py) * PX + px;
          const x0 = WORLD_MIN[0] + (px + 0.5) * h;
          const y0 = WORLD_MIN[1] + (py + 0.5) * h;
          const z0 = WORLD_MIN[2] + (pz + 0.5) * h;

          let x = x0, y = y0, z = z0;
          let valid = 1.0;

          if (isInsideAny(x, y, z, margin) >= 0) {
            for (let iter = 0; iter < 4; iter++) {
              const bi = isInsideAny(x, y, z, margin);
              if (bi < 0) break;
              const b = boxes[bi];
              const cands = [
                { axis: 0, val: b.min[0] - pushClear, d: Math.abs(x - (b.min[0] - pushClear)) },
                { axis: 0, val: b.max[0] + pushClear, d: Math.abs((b.max[0] + pushClear) - x) },
                { axis: 1, val: b.min[1] - pushClear, d: Math.abs(y - (b.min[1] - pushClear)) },
                { axis: 1, val: b.max[1] + pushClear, d: Math.abs((b.max[1] + pushClear) - y) },
                { axis: 2, val: b.min[2] - pushClear, d: Math.abs(z - (b.min[2] - pushClear)) },
                { axis: 2, val: b.max[2] + pushClear, d: Math.abs((b.max[2] + pushClear) - z) },
              ];
              cands.sort((a, k) => a.d - k.d);
              let moved = false;
              for (const cd of cands) {
                const nx = cd.axis === 0 ? cd.val : x;
                const ny = cd.axis === 1 ? cd.val : y;
                const nz = cd.axis === 2 ? cd.val : z;
                if (nx < WORLD_MIN[0] + 0.08 || nx > WORLD_MAX[0] - 0.08 ||
                    ny < WORLD_MIN[1] + 0.08 || ny > WORLD_MAX[1] - 0.08 ||
                    nz < WORLD_MIN[2] + 0.08 || nz > WORLD_MAX[2] - 0.08) continue;
                x = nx; y = ny; z = nz;
                moved = true;
                break;
              }
              if (!moved) { valid = 0.0; break; }
            }
            const shift = Math.hypot(x - x0, y - y0, z - z0);
            if (shift > maxShift || isInsideAny(x, y, z, 0.01) >= 0) {
              x = x0; y = y0; z = z0;
              valid = 0.0;
            }
          }

          const o = (baseOff + pIdx) * 4;
          out[o + 0] = x;
          out[o + 1] = y;
          out[o + 2] = z;
          out[o + 3] = valid;
        }
      }
    }
  }
  return out;
}

function buildBoxBvh(boxes) {
  const idx = boxes.map((_, i) => i);
  const nodes = [];
  const orderedBoxes = [];

  function rec(start, end) {
    const nodeIdx = nodes.length;
    nodes.push(null);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = start; i < end; i++) {
      const b = boxes[idx[i]];
      if (b.min[0] < minX) minX = b.min[0];
      if (b.min[1] < minY) minY = b.min[1];
      if (b.min[2] < minZ) minZ = b.min[2];
      if (b.max[0] > maxX) maxX = b.max[0];
      if (b.max[1] > maxY) maxY = b.max[1];
      if (b.max[2] > maxZ) maxZ = b.max[2];
    }
    const count = end - start;
    if (count <= 2) {
      const first = orderedBoxes.length;
      for (let i = start; i < end; i++) orderedBoxes.push(boxes[idx[i]]);
      nodes[nodeIdx] = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], a: first, b: count, leaf: true };
      return nodeIdx;
    }
    const ex = maxX - minX, ey = maxY - minY, ez = maxZ - minZ;
    const axis = ex >= ey && ex >= ez ? 0 : (ey >= ez ? 1 : 2);
    const slice = idx.slice(start, end);
    slice.sort((ia, ib) => (boxes[ia].min[axis] + boxes[ia].max[axis]) - (boxes[ib].min[axis] + boxes[ib].max[axis]));
    for (let i = 0; i < slice.length; i++) idx[start + i] = slice[i];
    const mid = start + (count >> 1);
    const left = rec(start, mid);
    const right = rec(mid, end);
    nodes[nodeIdx] = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], a: left, b: right, leaf: false };
    return nodeIdx;
  }
  rec(0, boxes.length);
  return { nodes, orderedBoxes };
}

function packStaticSceneBuffer(nodes, orderedBoxes) {
  const nNodes = nodes.length;
  const nBoxes = orderedBoxes.length;
  const totalU32 = 4 + nNodes * 8 + nBoxes * 12;
  const ab = new ArrayBuffer(totalU32 * 4);
  const u32 = new Uint32Array(ab);
  const f32 = new Float32Array(ab);
  u32[0] = nNodes;
  u32[1] = nBoxes;
  u32[2] = 4; // node offset in u32
  u32[3] = 4 + nNodes * 8; // box offset in u32
  let o = 4;
  for (const n of nodes) {
    f32[o + 0] = n.min[0]; f32[o + 1] = n.min[1]; f32[o + 2] = n.min[2];
    u32[o + 3] = n.leaf ? (0x80000000 | n.a) : n.a;
    f32[o + 4] = n.max[0]; f32[o + 5] = n.max[1]; f32[o + 6] = n.max[2];
    u32[o + 7] = n.b;
    o += 8;
  }
  for (const b of orderedBoxes) {
    f32[o + 0] = b.min[0]; f32[o + 1] = b.min[1]; f32[o + 2] = b.min[2]; f32[o + 3] = b.matId;
    f32[o + 4] = b.max[0]; f32[o + 5] = b.max[1]; f32[o + 6] = b.max[2]; f32[o + 7] = 0;
    f32[o + 8] = b.alb[0]; f32[o + 9] = b.alb[1]; f32[o + 10] = b.alb[2]; f32[o + 11] = 0;
    o += 12;
  }
  return u32;
}

// Check if a point just outside a face lies buried inside another static box
function isPointInsideAnyBox(boxes, selfIdx, px, py, pz) {
  for (let i = 0; i < boxes.length; i++) {
    if (i === selfIdx) continue;
    const b = boxes[i];
    if (px > b.min[0] + 1e-4 && px < b.max[0] - 1e-4 &&
        py > b.min[1] + 1e-4 && py < b.max[1] - 1e-4 &&
        pz > b.min[2] + 1e-4 && pz < b.max[2] - 1e-4) {
      return true;
    }
  }
  return false;
}

// Voxelize all static box faces into the 96 KB 128x64x96 2-level 64-bit brick bitfield + sub-voxel surfels
// Also generates evalSurfels + coarse spatial index for the bit_surfel_ema baseline
function buildBitfieldFromBoxes(boxes) {
  const [FX, FY, FZ] = FINE_DIM;
  const [CX, CY, CZ] = COARSE_DIM;
  const cellSz = [WORLD_SPAN[0] / FX, WORLD_SPAN[1] / FY, WORLD_SPAN[2] / FZ];
  const fInv = [FX / WORLD_SPAN[0], FY / WORLD_SPAN[1], FZ / WORLD_SPAN[2]];

  const cellMap = new Map(); // fineCellIdx -> array of surfel records (capped at 6/cell)
  const clampI = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const faces = [
    { axis: 0, sgn:  1, n: [ 1, 0, 0] },
    { axis: 0, sgn: -1, n: [-1, 0, 0] },
    { axis: 1, sgn:  1, n: [ 0, 1, 0] },
    { axis: 1, sgn: -1, n: [ 0,-1, 0] },
    { axis: 2, sgn:  1, n: [ 0, 0, 1] },
    { axis: 2, sgn: -1, n: [ 0, 0,-1] },
  ];

  for (let bi = 0; bi < boxes.length; bi++) {
    const b = boxes[bi];
    for (const f of faces) {
      const a = f.axis;
      const u = (a + 1) % 3;
      const v = (a + 2) % 3;
      const planeVal = f.sgn > 0 ? b.max[a] : b.min[a];
      // Skip exterior world faces that point out of bounds (can never be seen inside the courtyard!)
      if (f.sgn > 0 && planeVal >= WORLD_MAX[a] - 1e-3) continue;
      if (f.sgn < 0 && planeVal <= WORLD_MIN[a] + 1e-3) continue;

      const planeCellF = (planeVal - WORLD_MIN[a]) * fInv[a];
      const ca = clampI(Math.floor(planeCellF + (f.sgn > 0 ? -1e-4 : 1e-4)), 0, FINE_DIM[a] - 1);
      const u0 = clampI(Math.floor((b.min[u] - WORLD_MIN[u]) * fInv[u]), 0, FINE_DIM[u] - 1);
      const u1 = clampI(Math.floor((b.max[u] - WORLD_MIN[u] - 1e-4) * fInv[u]), 0, FINE_DIM[u] - 1);
      const v0 = clampI(Math.floor((b.min[v] - WORLD_MIN[v]) * fInv[v]), 0, FINE_DIM[v] - 1);
      const v1 = clampI(Math.floor((b.max[v] - WORLD_MIN[v] - 1e-4) * fInv[v]), 0, FINE_DIM[v] - 1);

      for (let cv = v0; cv <= v1; cv++) {
        const cvLo = Math.max(b.min[v], WORLD_MIN[v] + cv * cellSz[v]);
        const cvHi = Math.min(b.max[v], WORLD_MIN[v] + (cv + 1) * cellSz[v]);
        if (cvHi - cvLo < 1e-4) continue;
        for (let cu = u0; cu <= u1; cu++) {
          const cuLo = Math.max(b.min[u], WORLD_MIN[u] + cu * cellSz[u]);
          const cuHi = Math.min(b.max[u], WORLD_MIN[u] + (cu + 1) * cellSz[u]);
          if (cuHi - cuLo < 1e-4) continue;

          const p = [0, 0, 0];
          p[a] = planeVal;
          p[u] = 0.5 * (cuLo + cuHi);
          p[v] = 0.5 * (cvLo + cvHi);
          // Skip faces buried inside another adjacent static box
          if (isPointInsideAnyBox(boxes, bi, p[0] + f.n[0] * 0.02, p[1] + f.n[1] * 0.02, p[2] + f.n[2] * 0.02)) {
            continue;
          }

          const c = [0, 0, 0];
          c[a] = ca; c[u] = cu; c[v] = cv;
          const fx = c[0], fy = c[1], fz = c[2];
          const lx = clampI(Math.floor(((p[0] - (WORLD_MIN[0] + fx * cellSz[0])) * fInv[0]) * 16), 0, 15);
          const ly = clampI(Math.floor(((p[1] - (WORLD_MIN[1] + fy * cellSz[1])) * fInv[1]) * 16), 0, 15);
          const lz = clampI(Math.floor(((p[2] - (WORLD_MIN[2] + fz * cellSz[2])) * fInv[2]) * 16), 0, 15);

          // In-cell surface extent in 4-bit fractions along (u, v)
          const eu0 = clampI(Math.floor(((cuLo - (WORLD_MIN[u] + cu * cellSz[u])) * fInv[u]) * 16), 0, 15);
          const eu1 = clampI(Math.ceil(((cuHi - (WORLD_MIN[u] + cu * cellSz[u])) * fInv[u]) * 16) - 1, eu0, 15);
          const ev0 = clampI(Math.floor(((cvLo - (WORLD_MIN[v] + cv * cellSz[v])) * fInv[v]) * 16), 0, 15);
          const ev1 = clampI(Math.ceil(((cvHi - (WORLD_MIN[v] + cv * cellSz[v])) * fInv[v]) * 16) - 1, ev0, 15);

          const alb = evalProceduralAlbedoCpu(p[0], p[1], p[2], b.alb, b.matId);
          const [w0, w1] = packBitSurfel(lx, ly, lz, f.n[0], f.n[1], f.n[2], false, a, [eu0, eu1, ev0, ev1], alb[0], alb[1], alb[2]);

          const cellKey = (fz * FY + fy) * FX + fx;
          let arr = cellMap.get(cellKey);
          if (!arr) { arr = []; cellMap.set(cellKey, arr); }
          // Merge same-normal surfels in the same voxel if present, else push (up to 6/voxel)
          let merged = false;
          for (const rec of arr) {
            if (rec.nx === f.n[0] && rec.ny === f.n[1] && rec.nz === f.n[2]) {
              merged = true;
              break;
            }
          }
          if (!merged && arr.length < 6) {
            arr.push({ fx, fy, fz, w0, w1, px: p[0], py: p[1], pz: p[2], nx: f.n[0], ny: f.n[1], nz: f.n[2], alb });
          }
        }
      }
    }
  }

  // Pack into 2-level 64-bit brick bitfield + popcnt-indexed occCellRange + flat surfel arrays
  const meta = new Uint32Array(META_TOTAL_U32);
  const brickCells = Array.from({ length: NUM_BRICKS }, () => []);

  for (const [cellKey, arr] of cellMap.entries()) {
    const fx = cellKey % FX;
    const rem = (cellKey - fx) / FX;
    const fy = rem % FY;
    const fz = (rem - fy) / FY;
    const bx = fx >> 2, by = fy >> 2, bz = fz >> 2;
    const bId = (bz * CY + by) * CX + bx;
    const bit = ((fz & 3) << 4) | ((fy & 3) << 2) | (fx & 3);
    brickCells[bId].push({ bit, arr });
  }

  let totalOccCells = 0;
  let totalSurfels = 0;
  for (let bId = 0; bId < NUM_BRICKS; bId++) {
    const list = brickCells[bId];
    if (list.length === 0) continue;
    list.sort((a, b) => a.bit - b.bit);
    meta[OFF_BRICK_BASE + bId] = totalOccCells;
    let lo = 0, hi = 0;
    for (const item of list) {
      if (item.bit < 32) lo |= (1 << item.bit);
      else hi |= (1 << (item.bit - 32));
      totalOccCells++;
      totalSurfels += item.arr.length;
    }
    meta[OFF_FINE_STATIC + bId * 2] = lo >>> 0;
    meta[OFF_FINE_STATIC + bId * 2 + 1] = hi >>> 0;
    meta[OFF_COARSE + (bId >> 5)] |= (1 << (bId & 31)) >>> 0;
  }

  // Bake true solid-interior occupancy into OFF_FINE_SOLID & OFF_FINE_LIVE (voxel center strictly inside any static box!)
  // Ensures every thin wall (0.38 m = 2 solid voxels) and thick wall blocks bitSegmentClear cleanly without air-side bloat!
  for (const b of boxes) {
    const x0 = clampI(Math.floor((b.min[0] - WORLD_MIN[0]) * fInv[0]), 0, FX - 1);
    const x1 = clampI(Math.floor((b.max[0] - WORLD_MIN[0]) * fInv[0]), 0, FX - 1);
    const y0 = clampI(Math.floor((b.min[1] - WORLD_MIN[1]) * fInv[1]), 0, FY - 1);
    const y1 = clampI(Math.floor((b.max[1] - WORLD_MIN[1]) * fInv[1]), 0, FY - 1);
    const z0 = clampI(Math.floor((b.min[2] - WORLD_MIN[2]) * fInv[2]), 0, FZ - 1);
    const z1 = clampI(Math.floor((b.max[2] - WORLD_MIN[2]) * fInv[2]), 0, FZ - 1);
    for (let fz = z0; fz <= z1; fz++) {
      const cz = WORLD_MIN[2] + (fz + 0.5) * cellSz[2];
      if (cz <= b.min[2] + 1e-4 || cz >= b.max[2] - 1e-4) continue;
      for (let fy = y0; fy <= y1; fy++) {
        const cy = WORLD_MIN[1] + (fy + 0.5) * cellSz[1];
        if (cy <= b.min[1] + 1e-4 || cy >= b.max[1] - 1e-4) continue;
        for (let fx = x0; fx <= x1; fx++) {
          const cx = WORLD_MIN[0] + (fx + 0.5) * cellSz[0];
          if (cx <= b.min[0] + 1e-4 || cx >= b.max[0] - 1e-4) continue;
          const bId = ((fz >> 2) * CY + (fy >> 2)) * CX + (fx >> 2);
          const bit = ((fz & 3) << 4) | ((fy & 3) << 2) | (fx & 3);
          const wOff = bit < 32 ? 0 : 1;
          const mask = (1 << (bit & 31)) >>> 0;
          meta[OFF_FINE_SOLID + bId * 2 + wOff] |= mask;
          meta[OFF_FINE_LIVE + bId * 2 + wOff] |= mask;
          meta[OFF_COARSE + (bId >> 5)] |= (1 << (bId & 31)) >>> 0;
        }
      }
    }
  }

  const occCellRange = new Uint32Array(Math.max(1, totalOccCells));
  const bitSurfCell = new Uint32Array(Math.max(1, totalSurfels));
  const bitSurfGeom = new Uint32Array(Math.max(1, totalSurfels) * 2);

  let occCur = 0;
  let surfCur = 0;
  const evalList = [];

  for (let bId = 0; bId < NUM_BRICKS; bId++) {
    const list = brickCells[bId];
    if (list.length === 0) continue;
    for (const item of list) {
      const start = surfCur;
      const cnt = item.arr.length;
      occCellRange[occCur++] = ((start << 4) | (cnt & 15)) >>> 0;
      for (const s of item.arr) {
        bitSurfCell[surfCur] = (s.fx | (s.fy << 8) | (s.fz << 16) | (item.bit << 24)) >>> 0;
        bitSurfGeom[surfCur * 2] = s.w0;
        bitSurfGeom[surfCur * 2 + 1] = s.w1;
        // Subsample ~1/3 of cache surfels uniformly across EVERY wall, floor, and ceiling (independent of grid parity!)
        if ((surfCur % 3) === 0) {
          evalList.push(s);
        }
        surfCur++;
      }
    }
  }

  // Build coarse brick spatial index for evalSurfels (for bit_surfel_ema probe bake)
  const nEval = evalList.length;
  const evalSurfels = new Float32Array(Math.max(1, nEval) * 12); // 3 vec4f/surfel
  const brickEvalLists = Array.from({ length: NUM_BRICKS }, () => []);
  for (let i = 0; i < nEval; i++) {
    const s = evalList[i];
    evalSurfels[i * 12 + 0] = s.px;
    evalSurfels[i * 12 + 1] = s.py;
    evalSurfels[i * 12 + 2] = s.pz;
    evalSurfels[i * 12 + 3] = 0.45;
    evalSurfels[i * 12 + 4] = s.nx;
    evalSurfels[i * 12 + 5] = s.ny;
    evalSurfels[i * 12 + 6] = s.nz;
    evalSurfels[i * 12 + 7] = 0.0;
    evalSurfels[i * 12 + 8] = s.alb[0];
    evalSurfels[i * 12 + 9] = s.alb[1];
    evalSurfels[i * 12 + 10] = s.alb[2];
    evalSurfels[i * 12 + 11] = 0.0;
    const bx = s.fx >> 2, by = s.fy >> 2, bz = s.fz >> 2;
    brickEvalLists[(bz * CY + by) * CX + bx].push(i);
  }
  const giCells = new Uint32Array(NUM_BRICKS * 2);
  const giCellIdx = new Uint32Array(Math.max(1, nEval));
  let giOff = 0;
  for (let bId = 0; bId < NUM_BRICKS; bId++) {
    const bl = brickEvalLists[bId];
    giCells[bId * 2] = giOff;
    giCells[bId * 2 + 1] = bl.length;
    for (const idx of bl) giCellIdx[giOff++] = idx;
  }

  return {
    meta,
    occCellRange,
    bitSurfCell,
    bitSurfGeom,
    nSurfels: totalSurfels,
    nOccCells: totalOccCells,
    evalSurfels,
    nEval,
    giCells,
    giCellIdx,
  };
}

// ============================================================================
// 2. Dynamic Scene State (Breachable Shutter + 6 Moving Colored Slabs + Lantern)
// ============================================================================
function rotY(yaw) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [[c, 0, -s], [0, 1, 0], [s, 0, c]];
}

export function computeDynamicState({
  shutterOpen = false,
  animTime = 0.0,
  lanternMode = 'default', // 'default' | 'posA' | 'posB' | 'sweep'
  lanternSweepFrame = 0,
  showSlabs = true,
} = {}) {
  const boxes = [];
  const pushBox = (center, halfExt, yaw, alb, active = true) => {
    const [ax, ay, az] = rotY(yaw);
    const ex = Math.abs(ax[0]) * halfExt[0] + Math.abs(ay[0]) * halfExt[1] + Math.abs(az[0]) * halfExt[2];
    const ey = Math.abs(ax[1]) * halfExt[0] + Math.abs(ay[1]) * halfExt[1] + Math.abs(az[1]) * halfExt[2];
    const ez = Math.abs(ax[2]) * halfExt[0] + Math.abs(ay[2]) * halfExt[1] + Math.abs(az[2]) * halfExt[2];
    boxes.push({
      center, halfExt, ax, ay, az, alb, active,
      aabbMin: [center[0] - ex, center[1] - ey, center[2] - ez],
      aabbMax: [center[0] + ex, center[1] + ey, center[2] + ez],
    });
  };

  // Dynamic Box #0: Breachable East Wall Shutter (4.8 m x 4.0 m)
  pushBox([11.55, 2.85, 0.0], [0.36, 2.02, 2.42], 0.0, [0.54, 0.37, 0.24], !shutterOpen);

  // Dynamic Boxes #1..#6: 6 Moving Colored Bounce Slabs
  const t = animTime;
  pushBox([-5.2 + 2.2 * Math.sin(t * 1.05),       1.75 + 0.35 * Math.cos(t * 1.4), -2.2 + 1.4 * Math.cos(t * 0.85)], [0.22, 1.35, 1.15], 0.35 * Math.sin(t * 0.7), [0.88, 0.14, 0.16], showSlabs); // Crimson
  pushBox([-0.4 + 1.8 * Math.cos(t * 0.90),       1.65 + 0.30 * Math.sin(t * 1.3),  3.4 + 1.5 * Math.sin(t * 0.75)], [1.10, 1.25, 0.22], 0.30 * Math.cos(t * 0.6), [0.14, 0.80, 0.28], showSlabs); // Emerald
  pushBox([ 0.8 + 1.5 * Math.sin(t * 0.82 + 1.1), 2.15 + 0.40 * Math.sin(t * 1.2), -2.8 + 1.2 * Math.cos(t * 0.95)], [0.24, 1.35, 1.05], 0.40 * Math.sin(t * 0.5), [0.94, 0.72, 0.12], showSlabs); // Saffron
  pushBox([-2.8 + 1.9 * Math.cos(t * 0.78 + 2.0), 2.05 + 0.30 * Math.cos(t * 1.1),  6.6 + 1.2 * Math.sin(t * 0.88)], [1.05, 1.20, 0.24], 0.25 * Math.sin(t * 0.8), [0.12, 0.70, 0.90], showSlabs); // Cyan
  pushBox([ 6.6 + 0.9 * Math.sin(t * 1.15),       1.65 + 0.25 * Math.sin(t * 1.5),  4.8 + 1.6 * Math.cos(t * 0.80)], [0.22, 1.25, 0.95], 0.28 * Math.cos(t * 0.7), [0.84, 0.18, 0.68], showSlabs); // Magenta (in colonnade)
  pushBox([-0.6 + 1.6 * Math.sin(t * 0.70 + 0.6), 4.65 + 0.35 * Math.cos(t * 1.0),  0.4 + 1.8 * Math.cos(t * 0.65)], [1.15, 0.22, 1.35], 0.22 * Math.sin(t * 0.4), [0.90, 0.84, 0.72], showSlabs); // Floating Ivory Canopy

  // Lantern position
  let lanternPos = [7.8, 2.75, -1.6];
  if (lanternMode === 'posA') lanternPos = [7.8, 2.75, -4.6];
  else if (lanternMode === 'posB') lanternPos = [7.8, 2.75, 4.2];
  else if (lanternMode === 'sweep') lanternPos = [7.6, 2.75, -2.0 + 0.25 * lanternSweepFrame];

  return {
    boxes,
    lanternPos,
    lanternColor: [1.0, 0.56, 0.22],
    lanternIntensity: 28.0,
    lanternRadius: 0.32,
  };
}

// Pack DynU uniform buffer (exact layout matching WGSL DynU)
export function packDynUniform(dynState, frameIdx) {
  // Header: 6 vec4 = 24 floats; Boxes: 8 * 8 vec4 = 256 floats -> 280 floats = 1,120 bytes
  const ab = new ArrayBuffer(280 * 4);
  const f = new Float32Array(ab);
  const u = new Uint32Array(ab);
  let activeMask = 0;
  for (let i = 0; i < dynState.boxes.length && i < MAX_DYN_BOXES; i++) {
    if (dynState.boxes[i].active) activeMask |= (1 << i);
  }
  f[0] = dynState.boxes.length;
  u[1] = activeMask >>> 0;
  f[2] = frameIdx;
  f[3] = dynState.lanternRadius;

  f[4] = WORLD_MIN[0]; f[5] = WORLD_MIN[1]; f[6] = WORLD_MIN[2]; f[7] = 0;
  f[8] = FINE_DIM[0] / WORLD_SPAN[0]; f[9] = FINE_DIM[1] / WORLD_SPAN[1]; f[10] = FINE_DIM[2] / WORLD_SPAN[2]; f[11] = NUM_BRICKS;
  f[12] = WORLD_SPAN[0] / FINE_DIM[0]; f[13] = WORLD_SPAN[1] / FINE_DIM[1]; f[14] = WORLD_SPAN[2] / FINE_DIM[2]; f[15] = COARSE_U32;
  u[16] = COARSE_DIM[0]; u[17] = COARSE_DIM[1]; u[18] = COARSE_DIM[2]; u[19] = NUM_BRICKS;
  f[20] = dynState.lanternPos[0]; f[21] = dynState.lanternPos[1]; f[22] = dynState.lanternPos[2]; f[23] = dynState.lanternIntensity;

  for (let i = 0; i < MAX_DYN_BOXES; i++) {
    const o = 24 + i * 32;
    const b = dynState.boxes[i];
    if (!b) continue;
    f[o +  0] = b.center[0]; f[o +  1] = b.center[1]; f[o +  2] = b.center[2]; f[o +  3] = b.halfExt[0];
    f[o +  4] = b.ax[0];     f[o +  5] = b.ax[1];     f[o +  6] = b.ax[2];     f[o +  7] = b.halfExt[1];
    f[o +  8] = b.ay[0];     f[o +  9] = b.ay[1];     f[o + 10] = b.ay[2];     f[o + 11] = b.halfExt[2];
    f[o + 12] = b.az[0];     f[o + 13] = b.az[1];     f[o + 14] = b.az[2];     f[o + 15] = b.active ? 1.0 : 0.0;
    f[o + 16] = b.alb[0];    f[o + 17] = b.alb[1];    f[o + 18] = b.alb[2];    f[o + 19] = 0.0;
    f[o + 20] = b.aabbMin[0]; f[o + 21] = b.aabbMin[1]; f[o + 22] = b.aabbMin[2]; f[o + 23] = 0.0;
    f[o + 24] = b.aabbMax[0]; f[o + 25] = b.aabbMax[1]; f[o + 26] = b.aabbMax[2]; f[o + 27] = 0.0;
    f[o + 28] = dynState.lanternColor[0]; f[o + 29] = dynState.lanternColor[1]; f[o + 30] = dynState.lanternColor[2]; f[o + 31] = 0.0;
  }
  return new Uint8Array(ab);
}

// ============================================================================
// 3. Shared WGSL Math, Packing, Sky, Procedural Albedo, Exact Scene & Bitfield
// ============================================================================
const WGSL_CONSTS = /* wgsl */`
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const WORLD_MIN: vec3f = vec3f(-12.0, 0.0, -12.0);
const WORLD_MAX: vec3f = vec3f( 12.0, 12.0,  12.0);
const WORLD_SPAN: vec3f = vec3f(24.0, 12.0, 24.0);
const WORLD_SPAN_INV: vec3f = vec3f(1.0 / 24.0, 1.0 / 12.0, 1.0 / 24.0);
const FINE_DIM_I: vec3i = vec3i(128, 64, 96);
const FINE_DIM_F: vec3f = vec3f(128.0, 64.0, 96.0);
const COARSE_DIM_I: vec3i = vec3i(32, 16, 24);
const COARSE_DIM_F: vec3f = vec3f(32.0, 16.0, 24.0);
const CELL_SZ: vec3f = vec3f(24.0 / 128.0, 12.0 / 64.0, 24.0 / 96.0);
const FINE_INV: vec3f = vec3f(128.0 / 24.0, 64.0 / 12.0, 96.0 / 24.0);
const COARSE_INV: vec3f = vec3f(32.0 / 24.0, 16.0 / 12.0, 24.0 / 24.0);
const MIN_CELL: f32 = 0.1875;

const OFF_COARSE: u32 = ${OFF_COARSE}u;
const OFF_BRICK_BASE: u32 = ${OFF_BRICK_BASE}u;
const OFF_DYN_BRICK: u32 = ${OFF_DYN_BRICK}u;
const OFF_FINE_LIVE: u32 = ${OFF_FINE_LIVE}u;
const OFF_FINE_STATIC: u32 = ${OFF_FINE_STATIC}u;
const OFF_FINE_SOLID: u32 = ${OFF_FINE_SOLID}u;
const OFF_DYN_RAD: u32 = ${OFF_DYN_RAD}u;

const DDGI_DIM_I: vec3i = vec3i(16, 8, 16);
const DDGI_DIM_F: vec3f = vec3f(16.0, 8.0, 16.0);
const DDGI_IRRAD_U32: u32 = ${DDGI_IRRAD_U32}u;

const RC_C0_DIM: vec3i = vec3i(32, 16, 32);
const RC_C0_H: f32 = 0.75;
`;

const WGSL_PACK = /* wgsl */`
fn packRGB9E5(rgbIn: vec3f) -> u32 {
  let c = clamp(rgbIn, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC <= 1e-7) { return 0u; }
  var expShared = clamp(i32(floor(log2(maxC))) + 16, 0, 31);
  var scale = exp2(f32(24 - expShared));
  if (u32(floor(maxC * scale + 0.5)) >= 512u && expShared < 31) {
    expShared += 1;
    scale *= 0.5;
  }
  let rm = min(u32(floor(c.r * scale + 0.5)), 511u);
  let gm = min(u32(floor(c.g * scale + 0.5)), 511u);
  let bm = min(u32(floor(c.b * scale + 0.5)), 511u);
  return (u32(expShared) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

fn unpackRGB9E5(u: u32) -> vec3f {
  let rm = f32(u & 0x1ffu);
  let gm = f32((u >> 9u) & 0x1ffu);
  let bm = f32((u >> 18u) & 0x1ffu);
  let expShared = i32((u >> 27u) & 0x1fu);
  let sc = exp2(f32(expShared - 24));
  return vec3f(rm, gm, bm) * sc;
}

fn packHalf4(v: vec4f) -> vec2u {
  let c = clamp(v, vec4f(0.0), vec4f(65000.0));
  return vec2u(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpackHalf4(p: vec2u) -> vec4f {
  let a = unpack2x16float(p.x);
  let b = unpack2x16float(p.y);
  return vec4f(a.x, a.y, b.x, b.y);
}

fn unpackOct8(qx: u32, qy: u32) -> vec3f {
  var ox = f32(qx) * (2.0 / 255.0) - 1.0;
  var oy = f32(qy) * (2.0 / 255.0) - 1.0;
  let oz = 1.0 - abs(ox) - abs(oy);
  if (oz < 0.0) {
    let t = -oz;
    ox += select(t, -t, (ox >= 0.0));
    oy += select(t, -t, (oy >= 0.0));
  }
  return normalize(vec3f(ox, oy, oz));
}

struct UnpackedBitSurf {
  localFrac: vec3f,
  nor: vec3f,
  alb: vec3f,
  lo: vec3f,
  hi: vec3f,
  ds: f32,
};

fn unpackBitSurf(g: vec2u) -> UnpackedBitSurf {
  let w0 = g.x;
  let w1 = g.y;
  var r: UnpackedBitSurf;
  r.localFrac = (vec3f(vec3u(w0, w0 >> 4u, w0 >> 8u) & vec3u(15u)) + vec3f(0.5)) * 0.0625;
  r.nor = unpackOct8((w0 >> 12u) & 255u, (w0 >> 20u) & 255u);
  r.ds = f32((w0 >> 28u) & 1u);
  let c = vec3f(f32(w1 & 31u), f32((w1 >> 5u) & 63u), f32((w1 >> 11u) & 31u)) / vec3f(31.0, 63.0, 31.0);
  r.alb = c * c;
  let e = vec4f((vec4u(w1) >> vec4u(16u, 20u, 24u, 28u)) & vec4u(15u));
  let a = vec2f(e.x, e.z) * 0.0625 - vec2f(0.02);
  let b = (vec2f(e.y, e.w) + vec2f(1.0)) * 0.0625 + vec2f(0.02);
  switch (w0 >> 29u) {
    case 0u: { r.lo = vec3f(-0.15, a.x, a.y); r.hi = vec3f(1.15, b.x, b.y); }
    case 1u: { r.lo = vec3f(a.y, -0.15, a.x); r.hi = vec3f(b.y, 1.15, b.x); }
    default: { r.lo = vec3f(a.x, a.y, -0.15); r.hi = vec3f(b.x, b.y, 1.15); }
  }
  return r;
}

fn bitRank64(mLo: u32, mHi: u32, bit: u32) -> u32 {
  if (bit < 32u) {
    let mask = (1u << bit) - 1u;
    return countOneBits(mLo & mask);
  }
  let mask = (1u << (bit - 32u)) - 1u;
  return countOneBits(mLo) + countOneBits(mHi & mask);
}

fn hashU32(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn evalProceduralAlbedo(p: vec3f, base: vec3f, matId: f32) -> vec3f {
  let m = i32(floor(matId + 0.5));
  var k = 1.0;
  if (m == 0) {
    let tx = abs(fract(p.x * 0.75) - 0.5);
    let tz = abs(fract(p.z * 0.75) - 0.5);
    let mortar = select(1.0, 0.80, (tx > 0.465 || tz > 0.465));
    let h = fract(sin(floor(p.x * 0.75) * 12.9898 + floor(p.z * 0.75) * 78.233) * 43758.5453);
    k = mortar * (0.93 + 0.13 * h);
  } else if (m == 1 || m == 2 || m == 3) {
    let row = floor(p.y * 1.35);
    let u = (p.x + p.z) * 0.62 + select(0.0, 0.5, ((i32(row) & 1) != 0));
    let fy = fract(p.y * 1.35);
    let fu = fract(u);
    let seam = select(1.0, 0.84, (fy < 0.055 || fu < 0.04));
    let h = fract(sin(floor(u) * 23.14 + row * 51.7) * 19432.2);
    k = seam * (0.94 + 0.11 * h);
  }
  return clamp(base * k, vec3f(0.02), vec3f(0.95));
}
`;

const WGSL_STRUCTS = /* wgsl */`
struct SceneU {
  sunDir_int: vec4f,    // xyz: sunDir, w: sunIntensity
  sunCol_expo: vec4f,   // rgb: sunColor, w: exposure
  skyTop_gi: vec4f,     // rgb: skyTop, w: giStrength
  skyBot_mb: vec4f,     // rgb: skyBot, w: multiBounceGain
  lanPos_int: vec4f,    // xyz: lanternPos, w: lanternIntensity
  lanCol_rad: vec4f,    // rgb: lanternColor, w: lanternRadius
  counts: vec4f,        // x: nSurfels, y: nEval, z: frameIdx, w: modeCode
  flags: vec4f,         // x: splitPos, y: giOnlyFlag, z: emaAlpha, w: ddgiAlpha
};

struct DynBox {
  center_hx: vec4f,
  ax_hy: vec4f,
  ay_hz: vec4f,
  az_act: vec4f,        // xyz: az, w: active (>0.5)
  alb_pad: vec4f,
  aabbMin_pad: vec4f,
  aabbMax_pad: vec4f,
  lanCol_pad: vec4f,
};

struct DynU {
  cfg: vec4f,           // x: nBoxes, y: bitcast activeMask, z: frameIdx, w: lanternRad
  gMin_pad: vec4f,
  fInv_nb: vec4f,
  cSz_cu: vec4f,
  cDim_u: vec4u,
  lanPos_int: vec4f,
  boxes: array<DynBox, 8>,
};

struct ObbHit {
  hit: bool,
  t: f32,
  face: u32,
  fu: f32,
  fv: f32,
  nor: vec3f,
};

fn evalSkyEnv(d: vec3f, su: SceneU) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = mix(su.skyBot_mb.rgb, su.skyTop_gi.rgb, 0.32) * 1.15;
  let zenith = su.skyTop_gi.rgb;
  let ground = su.skyBot_mb.rgb * 0.45;
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.55)),
    mix(horizon, ground, clamp(-y * 3.5, 0.0, 1.0)),
    (y < 0.0)
  );
  let sd = max(dot(d, su.sunDir_int.xyz), 0.0);
  sky += su.sunCol_expo.rgb * (0.16 * pow(sd, 14.0));
  return sky;
}

fn intersectDynObb(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32, bx: DynBox) -> ObbHit {
  var res: ObbHit;
  res.hit = false; res.t = tMax; res.face = 0u; res.fu = 0.5; res.fv = 0.5; res.nor = vec3f(0.0, 1.0, 0.0);
  if (bx.az_act.w < 0.5) { return res; }
  let rel = ro - bx.center_hx.xyz;
  let he = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w);
  let lo = vec3f(dot(rel, bx.ax_hy.xyz), dot(rel, bx.ay_hz.xyz), dot(rel, bx.az_act.xyz));
  let ld = vec3f(dot(rd, bx.ax_hy.xyz), dot(rd, bx.ay_hz.xyz), dot(rd, bx.az_act.xyz));
  let invL = vec3f(
    select(1.0 / ld.x, 1e9, (abs(ld.x) < 1e-7)),
    select(1.0 / ld.y, 1e9, (abs(ld.y) < 1e-7)),
    select(1.0 / ld.z, 1e9, (abs(ld.z) < 1e-7))
  );
  let t0 = (-he - lo) * invL;
  let t1 = ( he - lo) * invL;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tEnter = max(tlo.x, max(tlo.y, tlo.z));
  let tExit = min(thi.x, min(thi.y, thi.z));
  if (tEnter > tExit || tExit <= tMin || tEnter >= tMax) { return res; }
  let tHit = select(tExit, tEnter, (tEnter > tMin));
  if (tHit <= tMin || tHit >= tMax) { return res; }

  let lp = lo + ld * tHit;
  let u3 = clamp(lp / max(he, vec3f(1e-4)), vec3f(-1.0), vec3f(1.0));
  var face = 0u; var fu = 0.5; var fv = 0.5; var wn = bx.ax_hy.xyz;
  if (tEnter > tMin) {
    if (tlo.x >= tlo.y && tlo.x >= tlo.z) {
      let sgn = select(1.0, -1.0, (ld.x > 0.0));
      face = select(1u, 0u, (sgn > 0.0));
      wn = bx.ax_hy.xyz * sgn;
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (tlo.y >= tlo.z) {
      let sgn = select(1.0, -1.0, (ld.y > 0.0));
      face = select(3u, 2u, (sgn > 0.0));
      wn = bx.ay_hz.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      let sgn = select(1.0, -1.0, (ld.z > 0.0));
      face = select(5u, 4u, (sgn > 0.0));
      wn = bx.az_act.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  } else {
    let au = abs(u3);
    if (au.x >= au.y && au.x >= au.z) {
      face = select(1u, 0u, (u3.x >= 0.0));
      wn = bx.ax_hy.xyz * select(-1.0, 1.0, (u3.x >= 0.0));
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (au.y >= au.z) {
      face = select(3u, 2u, (u3.y >= 0.0));
      wn = bx.ay_hz.xyz * select(-1.0, 1.0, (u3.y >= 0.0));
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      face = select(5u, 4u, (u3.z >= 0.0));
      wn = bx.az_act.xyz * select(-1.0, 1.0, (u3.z >= 0.0));
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  }
  res.hit = true; res.t = tHit; res.face = face; res.fu = fu; res.fv = fv; res.nor = wn;
  return res;
}

// 8-Octant Equal-Area Spherical Quadtree Direction Mapping (exact 4:1 cascade hierarchy!)
// Every bin at every cascade has identical solid angle 4*PI / (8 * N^2).
fn rcOctantDir(oct: u32, iu: u32, iv: u32, angN: u32) -> vec3f {
  let sx = select(-1.0, 1.0, ((oct & 4u) != 0u));
  let sy = select(-1.0, 1.0, ((oct & 2u) != 0u));
  let sz = select(-1.0, 1.0, ((oct & 1u) != 0u));
  let invN = 1.0 / f32(angN);
  let u = (f32(iu) + 0.5) * invN; // cos(theta) in (0, 1)
  let v = (f32(iv) + 0.5) * invN; // azimuth frac in (0, 1)
  let rXZ = sqrt(max(1.0 - u * u, 0.0));
  let phi = v * (PI * 0.5);
  return normalize(vec3f(sx * rXZ * cos(phi), sy * u, sz * rXZ * sin(phi)));
}

fn rcC0Dir(oct: u32) -> vec3f {
  let sx = select(-1.0, 1.0, ((oct & 4u) != 0u));
  let sy = select(-1.0, 1.0, ((oct & 2u) != 0u));
  let sz = select(-1.0, 1.0, ((oct & 1u) != 0u));
  // Equal-area octant center: u = 0.5 -> rXZ = 0.8660254, phi = PI/4 -> cos=sin=0.7071068
  return vec3f(sx * 0.61237244, sy * 0.5, sz * 0.61237244);
}
`;

// Exact static BVH + dynamic boxes intersection (used by PT GT, DDGI, and exact lantern shadow!)
const WGSL_EXACT_SCENE = /* wgsl */`
struct ExactHit {
  hit: bool,
  t: f32,
  nor: vec3f,
  alb: vec3f,
  emissive: vec3f,
  isLantern: bool,
};

fn rayAabbSlabs(ro: vec3f, invD: vec3f, bMin: vec3f, bMax: vec3f, tMin: f32, tMax: f32) -> vec2f {
  let t0 = (bMin - ro) * invD;
  let t1 = (bMax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tn = max(max(tlo.x, tlo.y), max(tlo.z, tMin));
  let tf = min(min(thi.x, thi.y), min(thi.z, tMax));
  return vec2f(tn, tf);
}

fn traceExactScene(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32, includeLantern: bool,
  su: SceneU, du: DynU,
  staticScene: ptr<storage, array<u32>, read>
) -> ExactHit {
  var best: ExactHit;
  best.hit = false; best.t = tMax; best.nor = vec3f(0.0, 1.0, 0.0);
  best.alb = vec3f(0.0); best.emissive = vec3f(0.0); best.isLantern = false;

  let safeRd = vec3f(
    select(rd.x, select(-1e-7, 1e-7, (rd.x >= 0.0)), (abs(rd.x) < 1e-7)),
    select(rd.y, select(-1e-7, 1e-7, (rd.y >= 0.0)), (abs(rd.y) < 1e-7)),
    select(rd.z, select(-1e-7, 1e-7, (rd.z >= 0.0)), (abs(rd.z) < 1e-7))
  );
  let invD = 1.0 / safeRd;

  // 1. Traverse compact Static Box BVH
  let nodeOff = (*staticScene)[2u];
  let boxOff = (*staticScene)[3u];
  var stack: array<u32, 24>;
  var sp: i32 = 0;
  stack[0] = 0u;
  sp = 1;

  while (sp > 0) {
    sp -= 1;
    let ni = stack[sp];
    let o = nodeOff + ni * 8u;
    let nMin = vec3f(bitcast<f32>((*staticScene)[o]), bitcast<f32>((*staticScene)[o + 1u]), bitcast<f32>((*staticScene)[o + 2u]));
    let nMax = vec3f(bitcast<f32>((*staticScene)[o + 4u]), bitcast<f32>((*staticScene)[o + 5u]), bitcast<f32>((*staticScene)[o + 6u]));
    let nf = rayAabbSlabs(ro, invD, nMin, nMax, tMin, best.t);
    if (nf.x > nf.y) { continue; }
    let a = (*staticScene)[o + 3u];
    let b = (*staticScene)[o + 7u];
    if ((a & 0x80000000u) != 0u) {
      let first = a & 0x7fffffffu;
      for (var bi = 0u; bi < b; bi++) {
        let bo = boxOff + (first + bi) * 12u;
        let bMin = vec3f(bitcast<f32>((*staticScene)[bo]), bitcast<f32>((*staticScene)[bo + 1u]), bitcast<f32>((*staticScene)[bo + 2u]));
        let bMax = vec3f(bitcast<f32>((*staticScene)[bo + 4u]), bitcast<f32>((*staticScene)[bo + 5u]), bitcast<f32>((*staticScene)[bo + 6u]));
        let t0 = (bMin - ro) * invD;
        let t1 = (bMax - ro) * invD;
        let tlo = min(t0, t1);
        let thi = max(t0, t1);
        let tEnter = max(tlo.x, max(tlo.y, tlo.z));
        let tExit = min(thi.x, min(thi.y, thi.z));
        if (tEnter <= tExit && tExit > tMin && tEnter < best.t) {
          let tHit = select(tExit, tEnter, (tEnter > tMin));
          if (tHit > tMin && tHit < best.t) {
            best.hit = true;
            best.t = tHit;
            let hp = ro + rd * tHit;
            var wn = vec3f(0.0, 1.0, 0.0);
            if (tEnter > tMin) {
              if (tlo.x >= tlo.y && tlo.x >= tlo.z) { wn = vec3f(select(1.0, -1.0, (rd.x > 0.0)), 0.0, 0.0); }
              else if (tlo.y >= tlo.z) { wn = vec3f(0.0, select(1.0, -1.0, (rd.y > 0.0)), 0.0); }
              else { wn = vec3f(0.0, 0.0, select(1.0, -1.0, (rd.z > 0.0))); }
            } else {
              let ctr = 0.5 * (bMin + bMax);
              let hs = max(0.5 * (bMax - bMin), vec3f(1e-4));
              let rel = (hp - ctr) / hs;
              let ar = abs(rel);
              if (ar.x >= ar.y && ar.x >= ar.z) { wn = vec3f(select(-1.0, 1.0, (rel.x >= 0.0)), 0.0, 0.0); }
              else if (ar.y >= ar.z) { wn = vec3f(0.0, select(-1.0, 1.0, (rel.y >= 0.0)), 0.0); }
              else { wn = vec3f(0.0, 0.0, select(-1.0, 1.0, (rel.z >= 0.0))); }
            }
            best.nor = wn;
            let baseAlb = vec3f(bitcast<f32>((*staticScene)[bo + 8u]), bitcast<f32>((*staticScene)[bo + 9u]), bitcast<f32>((*staticScene)[bo + 10u]));
            let matId = bitcast<f32>((*staticScene)[bo + 3u]);
            best.alb = evalProceduralAlbedo(hp, baseAlb, matId);
          }
        }
      }
    } else {
      if (sp + 2 <= 24) {
        stack[sp] = b; sp += 1;
        stack[sp] = a; sp += 1;
      }
    }
  }

  // 2. Dynamic Boxes (shutter + 6 moving slabs)
  let nb = u32(du.cfg.x + 0.5);
  for (var di = 0u; di < 8u; di++) {
    if (di >= nb) { break; }
    let oh = intersectDynObb(ro, rd, tMin, best.t, du.boxes[di]);
    if (oh.hit && oh.t < best.t) {
      best.hit = true;
      best.t = oh.t;
      best.nor = oh.nor;
      best.alb = du.boxes[di].alb_pad.rgb;
      best.emissive = vec3f(0.0);
      best.isLantern = false;
    }
  }

  // 3. Emissive Lantern Sphere (only for primary camera visibility, not double-counted with NEE!)
  if (includeLantern) {
    let oc = ro - su.lanPos_int.xyz;
    let rad = su.lanCol_rad.w;
    let bq = dot(oc, rd);
    let cq = dot(oc, oc) - rad * rad;
    let disc = bq * bq - cq;
    if (disc > 0.0) {
      let tS = -bq - sqrt(disc);
      if (tS > tMin && tS < best.t) {
        best.hit = true;
        best.t = tS;
        best.nor = normalize(ro + rd * tS - su.lanPos_int.xyz);
        best.alb = vec3f(0.0);
        best.emissive = su.lanCol_rad.rgb * 14.0;
        best.isLantern = true;
      }
    }
  }

  return best;
}

fn traceExactAnyHit(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32,
  du: DynU,
  staticScene: ptr<storage, array<u32>, read>
) -> bool {
  let safeRd = vec3f(
    select(rd.x, select(-1e-7, 1e-7, (rd.x >= 0.0)), (abs(rd.x) < 1e-7)),
    select(rd.y, select(-1e-7, 1e-7, (rd.y >= 0.0)), (abs(rd.y) < 1e-7)),
    select(rd.z, select(-1e-7, 1e-7, (rd.z >= 0.0)), (abs(rd.z) < 1e-7))
  );
  let invD = 1.0 / safeRd;

  let nb = u32(du.cfg.x + 0.5);
  for (var di = 0u; di < 8u; di++) {
    if (di >= nb) { break; }
    let oh = intersectDynObb(ro, rd, tMin, tMax, du.boxes[di]);
    if (oh.hit) { return true; }
  }

  let nodeOff = (*staticScene)[2u];
  let boxOff = (*staticScene)[3u];
  var stack: array<u32, 24>;
  var sp: i32 = 1;
  stack[0] = 0u;
  while (sp > 0) {
    sp -= 1;
    let ni = stack[sp];
    let o = nodeOff + ni * 8u;
    let nMin = vec3f(bitcast<f32>((*staticScene)[o]), bitcast<f32>((*staticScene)[o + 1u]), bitcast<f32>((*staticScene)[o + 2u]));
    let nMax = vec3f(bitcast<f32>((*staticScene)[o + 4u]), bitcast<f32>((*staticScene)[o + 5u]), bitcast<f32>((*staticScene)[o + 6u]));
    let nf = rayAabbSlabs(ro, invD, nMin, nMax, tMin, tMax);
    if (nf.x > nf.y) { continue; }
    let a = (*staticScene)[o + 3u];
    let b = (*staticScene)[o + 7u];
    if ((a & 0x80000000u) != 0u) {
      let first = a & 0x7fffffffu;
      for (var bi = 0u; bi < b; bi++) {
        let bo = boxOff + (first + bi) * 12u;
        let bMin = vec3f(bitcast<f32>((*staticScene)[bo]), bitcast<f32>((*staticScene)[bo + 1u]), bitcast<f32>((*staticScene)[bo + 2u]));
        let bMax = vec3f(bitcast<f32>((*staticScene)[bo + 4u]), bitcast<f32>((*staticScene)[bo + 5u]), bitcast<f32>((*staticScene)[bo + 6u]));
        let bf = rayAabbSlabs(ro, invD, bMin, bMax, tMin, tMax);
        if (bf.x <= bf.y) { return true; }
      }
    } else if (sp + 2 <= 24) {
      stack[sp] = b; sp += 1;
      stack[sp] = a; sp += 1;
    }
  }
  return false;
}
`;

// Fast Bitfield Helper: voxel solid query + short segment clear test (for light-leak-free trilinear weighting!)
const WGSL_BIT_SEG = /* wgsl */`
fn isVoxelOccBit(cell: vec3i, bitGridMeta: ptr<storage, array<u32>, read>) -> bool {
  if (any(cell < vec3i(0)) || any(cell >= FINE_DIM_I)) { return false; }
  let bc = cell >> vec3u(2u);
  let bId = u32((bc.z * COARSE_DIM_I.y + bc.y) * COARSE_DIM_I.x + bc.x);
  let cWord = (*bitGridMeta)[OFF_COARSE + (bId >> 5u)];
  if (((cWord >> (bId & 31u)) & 1u) == 0u) { return false; }
  let lc = cell & vec3i(3);
  let bit = u32((lc.z << 4) | (lc.y << 2) | lc.x);
  let mWord = (*bitGridMeta)[OFF_FINE_LIVE + bId * 2u + (bit >> 5u)];
  return ((mWord >> (bit & 31u)) & 1u) != 0u;
}

fn isPointInSolidBit(p: vec3f, bitGridMeta: ptr<storage, array<u32>, read>) -> bool {
  let c = vec3i(floor((p - WORLD_MIN) * FINE_INV));
  return isVoxelOccBit(c, bitGridMeta);
}

// Exact 3D fine-voxel DDA line-of-sight test on the 96 KB 2-level TRUE SOLID occupancy bitfield (OFF_FINE_LIVE).
// Because OFF_FINE_LIVE marks only true solid interiors (never air-side surface shells), we check EVERY voxel
// along [0.01, dist - 0.01] with zero start/end skips so 0.38 m thin walls ALWAYS block leaks cleanly!
fn bitSegmentClear(p0: vec3f, p1: vec3f, maxSteps: i32, bitGridMeta: ptr<storage, array<u32>, read>) -> bool {
  let d = p1 - p0;
  let dist = length(d);
  if (dist < 0.04) { return true; }
  let rd = d / dist;
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;
  let stepSign = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)));
  let tDelta = abs(CELL_SZ * invD);

  let tStart = min(0.015, dist * 0.05);
  let tMax = max(dist - 0.015, tStart);
  if (tStart >= tMax) { return true; }

  var cell = vec3i(floor((p0 + rd * tStart - WORLD_MIN) * FINE_INV));
  var tNext = (WORLD_MIN + (vec3f(cell) + stepOff) * CELL_SZ - p0) * invD;

  for (var s = 0; s < maxSteps; s++) {
    if (isVoxelOccBit(cell, bitGridMeta)) {
      return false;
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (tStep >= tMax) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += stepSign.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += stepSign.y; tNext.y += tDelta.y; }
    else { cell.z += stepSign.z; tNext.z += tDelta.z; }
    if (any(cell < vec3i(0)) || any(cell >= FINE_DIM_I)) { break; }
  }
  return true;
}

// Fast 6-face Ambient-Cube lookup from the 512 KB compact merged RC3D C0 buffer (8 u32/probe: 6 RGB9E5 faces + packed offset/valid!),
// with normal-offset probe awareness + true-solid bitfield DDA visibility gating (zero thin-wall leaks, zero black crevices!)
fn sampleRc3dIrradOverPi(
  p: vec3f, n: vec3f,
  bitGridMeta: ptr<storage, array<u32>, read>,
  rc0Compact: ptr<storage, array<u32>, read>
) -> vec3f {
  let pOff = p + n * 0.14;
  let q = (pOff - WORLD_MIN) / RC_C0_H - vec3f(0.5);
  let base = vec3i(floor(q));
  let fr = clamp(q - vec3f(base), vec3f(0.0), vec3f(1.0));

  let fx = select(1u, 0u, (n.x >= 0.0));
  let fy = select(3u, 2u, (n.y >= 0.0));
  let fz = select(5u, 4u, (n.z >= 0.0));
  let n2 = n * n;

  var acc = vec3f(0.0);
  var wSum = 0.0;
  var fbAcc = vec3f(0.0);
  var fbWSum = 0.0;

  let pVisStart = p + n * 0.08;

  for (var oz = 0; oz < 2; oz++) {
    let wz = select(1.0 - fr.z, fr.z, (oz == 1));
    let iz = clamp(base.z + oz, 0, RC_C0_DIM.z - 1);
    for (var oy = 0; oy < 2; oy++) {
      let wy = select(1.0 - fr.y, fr.y, (oy == 1));
      let iy = clamp(base.y + oy, 0, RC_C0_DIM.y - 1);
      for (var ox = 0; ox < 2; ox++) {
        let wx = select(1.0 - fr.x, fr.x, (ox == 1));
        let ix = clamp(base.x + ox, 0, RC_C0_DIM.x - 1);
        let triW = wx * wy * wz;
        if (triW < 1e-4) { continue; }

        let pIdx = u32((iz * RC_C0_DIM.y + iy) * RC_C0_DIM.x + ix) * 8u;
        let pMeta = unpack4x8snorm((*rc0Compact)[pIdx + 6u]);
        if (pMeta.w < 0.0) { continue; } // Buried probe inside thick solid wall -> skip!

        let gridPos = WORLD_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * RC_C0_H;
        let probePos = gridPos + pMeta.xyz * RC_C0_H;
        let toP = probePos - p;
        let distP = max(length(toP), 1e-4);
        let ndp = dot(toP / distP, n);
        let frontW = smoothstep(-0.02, 0.22, ndp);
        if (frontW <= 0.005) { continue; }

        let c = unpackRGB9E5((*rc0Compact)[pIdx + fx]) * n2.x
              + unpackRGB9E5((*rc0Compact)[pIdx + fy]) * n2.y
              + unpackRGB9E5((*rc0Compact)[pIdx + fz]) * n2.z;

        // Front-side fallback (only valid non-buried probes on front side of wall plane)
        let fbw = triW * frontW;
        fbAcc += c * fbw;
        fbWSum += fbw;

        if (bitSegmentClear(pVisStart, probePos, 14, bitGridMeta)) {
          let w = triW * frontW;
          acc += c * w;
          wSum += w;
        }
      }
    }
  }

  if (wSum > 1e-4) {
    return acc / wSum;
  }
  if (fbWSum > 1e-5) {
    return fbAcc / fbWSum;
  }
  // Last-resort valid neighbor search (checks pMeta.w >= 0 so buried corner probes NEVER return black specks!)
  let cIdx = clamp(vec3i(floor((pOff - WORLD_MIN) / RC_C0_H)), vec3i(0), RC_C0_DIM - vec3i(1));
  var bestD2 = 1e9;
  var bestCol = vec3f(0.0);
  for (var dz = -1; dz <= 1; dz++) {
    let iz = clamp(cIdx.z + dz, 0, RC_C0_DIM.z - 1);
    for (var dy = -1; dy <= 1; dy++) {
      let iy = clamp(cIdx.y + dy, 0, RC_C0_DIM.y - 1);
      for (var dx = -1; dx <= 1; dx++) {
        let ix = clamp(cIdx.x + dx, 0, RC_C0_DIM.x - 1);
        let idxN = u32((iz * RC_C0_DIM.y + iy) * RC_C0_DIM.x + ix) * 8u;
        let pm = unpack4x8snorm((*rc0Compact)[idxN + 6u]);
        if (pm.w < 0.0) { continue; }
        let gp = WORLD_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * RC_C0_H + pm.xyz * RC_C0_H;
        let d2 = dot(gp - pOff, gp - pOff);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestCol = unpackRGB9E5((*rc0Compact)[idxN + fx]) * n2.x
                  + unpackRGB9E5((*rc0Compact)[idxN + fy]) * n2.y
                  + unpackRGB9E5((*rc0Compact)[idxN + fz]) * n2.z;
        }
      }
    }
  }
  return bestCol;
}
`;

// Shared 2-Level 64-Bit Bitfield Ray Tracer (Sub-Voxel Surfels + Fable mayLeaveSolid + 0.85-cell Cut Tolerance!)
const WGSL_BIT_TRACE = /* wgsl */`
struct BitRayHit {
  rad: vec3f,
  vis: f32, // 1.0 if interval unoccluded (escaped without hit), 0.0 if hit a surface
  t: f32,
};

// Sub-voxel bitfield visibility ray (for surfel relighting against Sun & Lantern)
fn traceBitVisRay(
  ro: vec3f, rd: vec3f, tMax: f32, skipDynIdx: i32,
  du: DynU,
  bitGridMeta: ptr<storage, array<u32>, read>,
  occCellRange: ptr<storage, array<u32>, read>,
  bitSurfGeom: ptr<storage, array<vec2u>, read>
) -> f32 {
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;
  let t0v = (WORLD_MIN - ro) * invD;
  let t1v = (WORLD_MAX - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return 1.0; }

  let stepSign = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)));
  let cCellSz = CELL_SZ * 4.0;
  let pStart = ro + rd * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - WORLD_MIN) * COARSE_INV)), vec3i(0), COARSE_DIM_I - vec3i(1));
  var cTNext = (WORLD_MIN + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(CELL_SZ * invD);

  var tCur = tEnter;
  var testedDyn = select(0u, (1u << u32(skipDynIdx)), (skipDynIdx >= 0));
  let maxCoarse = COARSE_DIM_I.x + COARSE_DIM_I.y + COARSE_DIM_I.z + 2;

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
    let bId = u32((cCell.z * COARSE_DIM_I.y + cCell.y) * COARSE_DIM_I.x + cCell.x);

    let cWord = (*bitGridMeta)[OFF_COARSE + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = (*bitGridMeta)[OFF_DYN_BRICK + bId];
      var dm = (dRaw & 0xffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(ro, rd, 0.02, tExit, du.boxes[k]);
        if (oh.hit) { return 0.0; }
      }
      let sLo = (*bitGridMeta)[OFF_FINE_STATIC + bId * 2u];
      let sHi = (*bitGridMeta)[OFF_FINE_STATIC + bId * 2u + 1u];
      if ((sLo | sHi) != 0u) {
        let bBase = (*bitGridMeta)[OFF_BRICK_BASE + bId];
        let pF = ro + rd * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - WORLD_MIN) * FINE_INV)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (WORLD_MIN + (vec3f(fBase + lCell) + stepOff) * CELL_SZ - ro) * invD;
        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(sHi, sLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            let voxelMin = WORLD_MIN + vec3f(fBase + lCell) * CELL_SZ;
            let range = (*occCellRange)[bBase + bitRank64(sLo, sHi, bit)];
            let start = range >> 4u;
            let end = start + (range & 15u);
            for (var q = start; q < end; q++) {
              let us = unpackBitSurf((*bitSurfGeom)[q]);
              let dn = dot(rd, us.nor);
              if (abs(dn) < 1e-4) { continue; }
              let t = dot(voxelMin + us.localFrac * CELL_SZ - ro, us.nor) / dn;
              if (t <= 0.03 || t >= tExit) { continue; }
              let hp = ro + rd * t;
              let at = (hp - voxelMin) * FINE_INV;
              if (all(at >= us.lo) && all(at <= us.hi)) { return 0.0; }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (tFNext >= tCellExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
          else if (fTNext.y <= fTNext.z) { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
          else { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
    }
    if (tCellExit >= tExit) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
    else if (cTNext.y <= cTNext.z) { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
    else { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
    if (any(cCell < vec3i(0)) || any(cCell >= COARSE_DIM_I)) { break; }
  }
  return 1.0;
}

// Interval Radiance Trace on the 96 KB 2-Level 64-Bit Bitfield:
//   - Fable's mayLeaveSolid up to 3 voxels (prevents black corners when a C0 probe starts inside a wall voxel!)
//   - 0.85-cell sub-voxel cut tolerance (prevents fat walls and self-blocking backfaces!)
//   - Exact dynamic OBB intersection & 4x4 micro-surfel radiance lookup
fn traceBitInterval(
  origin: vec3f, rd: vec3f, tStart: f32, tEnd: f32,
  mayLeaveSolid: bool, refPt: vec3f, refNor: vec3f, useRefCut: bool, isSkyCascade: bool,
  su: SceneU, du: DynU,
  bitGridMeta: ptr<storage, array<u32>, read>,
  occCellRange: ptr<storage, array<u32>, read>,
  bitSurfGeom: ptr<storage, array<vec2u>, read>,
  bitSurfRad: ptr<storage, array<u32>, read>
) -> BitRayHit {
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;
  let stepSign = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)));
  let fTDelta = abs(CELL_SZ * invD);

  var tMinRay = tStart;
  // Sub-voxel Fable mayLeaveSolid: when a C0 probe starts inside an occupied voxel, allow skipping
  // BACKFACES up to 3 voxels (<= 3 * MIN_CELL) to escape solid corners, while NEVER skipping
  // front-facing walls/ceilings (so thin roofs/walls near a probe never leak sky!).
  let startedInOcc = mayLeaveSolid && tStart < 1e-4 && isVoxelOccBit(vec3i(floor((origin - WORLD_MIN) * FINE_INV)), bitGridMeta);
  let backfaceCut = select(MIN_CELL * 0.85, MIN_CELL * 3.0, startedInOcc);

  let t0v = (WORLD_MIN - origin) * invD;
  let t1v = (WORLD_MAX - origin) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, tMinRay));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tEnd));

  if (tEnter >= tExit) {
    let sky = select(vec3f(0.0), evalSkyEnv(rd, su), isSkyCascade);
    return BitRayHit(sky, select(1.0, 0.0, isSkyCascade), -1.0);
  }

  let cCellSz = CELL_SZ * 4.0;
  let pStart = origin + rd * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - WORLD_MIN) * COARSE_INV)), vec3i(0), COARSE_DIM_I - vec3i(1));
  var cTNext = (WORLD_MIN + (vec3f(cCell) + stepOff) * cCellSz - origin) * invD;
  let cTDelta = abs(cCellSz * invD);

  var tCur = tEnter;
  var bestT = tExit;
  var bestRad = vec3f(0.0);
  var hasHit = false;
  var testedDyn = 0u;
  let maxCoarse = COARSE_DIM_I.x + COARSE_DIM_I.y + COARSE_DIM_I.z + 2;

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
    let bId = u32((cCell.z * COARSE_DIM_I.y + cCell.y) * COARSE_DIM_I.x + cCell.x);

    let cWord = (*bitGridMeta)[OFF_COARSE + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = (*bitGridMeta)[OFF_DYN_BRICK + bId];
      var dm = (dRaw & 0xffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(origin, rd, max(tMinRay, 0.02), bestT, du.boxes[k]);
        if (oh.hit && oh.t < bestT) {
          bestT = oh.t;
          hasHit = true;
          if (dot(rd, oh.nor) > 0.0) {
            bestRad = vec3f(0.0);
          } else {
            let iu = u32(clamp(floor(oh.fu * 4.0), 0.0, 3.0));
            let iv = u32(clamp(floor(oh.fv * 4.0), 0.0, 3.0));
            let dynIdx = (k * 6u + oh.face) * 16u + iv * 4u + iu;
            bestRad = unpackRGB9E5((*bitGridMeta)[OFF_DYN_RAD + dynIdx]);
          }
        }
      }

      let sLo = (*bitGridMeta)[OFF_FINE_STATIC + bId * 2u];
      let sHi = (*bitGridMeta)[OFF_FINE_STATIC + bId * 2u + 1u];
      if ((sLo | sHi) != 0u) {
        let bBase = (*bitGridMeta)[OFF_BRICK_BASE + bId];
        let pF = origin + rd * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - WORLD_MIN) * FINE_INV)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (WORLD_MIN + (vec3f(fBase + lCell) + stepOff) * CELL_SZ - origin) * invD;
        let tInnerExit = min(tCellExit, bestT);

        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(sHi, sLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            let fCell = fBase + lCell;
            let voxelMin = WORLD_MIN + vec3f(fCell) * CELL_SZ;
            let packed = (*occCellRange)[bBase + bitRank64(sLo, sHi, bit)];
            let start = packed >> 4u;
            let end = start + (packed & 15u);
            for (var q = start; q < end; q++) {
              let us = unpackBitSurf((*bitSurfGeom)[q]);
              let sn = us.nor;
              let dn = dot(rd, sn);
              if (abs(dn) < 1e-4) { continue; }
              let sp = voxelMin + us.localFrac * CELL_SZ;
              let t = dot(sp - origin, sn) / dn;
              if (t <= max(tMinRay, 0.02) || t >= bestT) { continue; }
              // 0.85-cell cut tolerance (+ up to 3-voxel backface escape when C0 probe starts in solid voxel!)
              if (useRefCut) {
                if (dn > 0.0 && dot(sp - refPt, refNor) < MIN_CELL * 0.85 && dot(sn, refNor) > 0.45) { continue; }
              } else {
                if (dn > 0.0 && t < tMinRay + backfaceCut) { continue; }
              }
              let hp = origin + rd * t;
              let at = (hp - voxelMin) * FINE_INV;
              if (all(at >= us.lo) && all(at <= us.hi)) {
                bestT = t;
                hasHit = true;
                bestRad = select(unpackRGB9E5((*bitSurfRad)[q]), vec3f(0.0), (dn > 0.0));
              }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005) { break; }
          if (tFNext >= tInnerExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
          else if (fTNext.y <= fTNext.z) { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
          else { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
      if (hasHit && bestT <= tCellExit + 0.002) { break; }
    }

    if (tCellExit >= bestT) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
    else if (cTNext.y <= cTNext.z) { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
    else { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
    if (any(cCell < vec3i(0)) || any(cCell >= COARSE_DIM_I)) { break; }
  }

  if (!hasHit) {
    let sky = select(vec3f(0.0), evalSkyEnv(rd, su), isSkyCascade);
    return BitRayHit(sky, select(1.0, 0.0, isSkyCascade), -1.0);
  }
  return BitRayHit(bestRad, 0.0, bestT);
}
`;

// ============================================================================
// 4. Pass 1: Live GPU 96 KB 2-Level 64-Bit Dynamic Occupancy Bitfield Updater
// ============================================================================
export const SHADER_BIT_UPDATE_DYN = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read_write> bitGridMeta: array<u32>;

var<workgroup> shOcc: array<u32, 32>;

fn aabbOverlap(aMin: vec3f, aMax: vec3f, bMin: vec3f, bMax: vec3f) -> bool {
  return all(aMin <= bMax) && all(bMin <= aMax);
}

@compute @workgroup_size(32)
fn csBitUpdateDyn(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let bId = wid.x * 32u + lid.x;
  let numBricks = du.cDim_u.w;
  var occBit = 0u;

  if (bId < numBricks) {
    let CX = du.cDim_u.x;
    let CY = du.cDim_u.y;
    let slice = CX * CY;
    let cz = bId / slice;
    let rem = bId - cz * slice;
    let cy = rem / CX;
    let cx = rem - cy * CX;

    let brickSz = CELL_SZ * 4.0;
    let bMin = WORLD_MIN + vec3f(f32(cx), f32(cy), f32(cz)) * brickSz;
    let bMax = bMin + brickSz;

    let statLo = bitGridMeta[OFF_FINE_STATIC + bId * 2u];
    let statHi = bitGridMeta[OFF_FINE_STATIC + bId * 2u + 1u];
    var liveLo = bitGridMeta[OFF_FINE_SOLID + bId * 2u];
    var liveHi = bitGridMeta[OFF_FINE_SOLID + bId * 2u + 1u];

    var dMask = 0u;
    let nb = u32(du.cfg.x + 0.5);
    for (var si = 0u; si < 8u; si++) {
      if (si >= nb) { break; }
      let bx = du.boxes[si];
      if (bx.az_act.w < 0.5) { continue; }
      if (!aabbOverlap(bMin, bMax, bx.aabbMin_pad.xyz, bx.aabbMax_pad.xyz)) { continue; }
      dMask |= (1u << si);
      // True solid interior containment (+1.5 cm skin so 0.44 m slabs stay solid without bloating into floors!)
      let hePad = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w) + vec3f(0.015);
      for (var bit = 0u; bit < 64u; bit++) {
        let lx = bit & 3u;
        let ly = (bit >> 2u) & 3u;
        let lz = (bit >> 4u) & 3u;
        let vc = bMin + (vec3f(f32(lx), f32(ly), f32(lz)) + vec3f(0.5)) * CELL_SZ;
        let rel = vc - bx.center_hx.xyz;
        let loc = vec3f(dot(rel, bx.ax_hy.xyz), dot(rel, bx.ay_hz.xyz), dot(rel, bx.az_act.xyz));
        if (all(abs(loc) <= hePad)) {
          if (bit < 32u) { liveLo |= (1u << bit); }
          else { liveHi |= (1u << (bit - 32u)); }
        }
      }
    }

    bitGridMeta[OFF_FINE_LIVE + bId * 2u] = liveLo;
    bitGridMeta[OFF_FINE_LIVE + bId * 2u + 1u] = liveHi;
    bitGridMeta[OFF_DYN_BRICK + bId] = dMask;

    if ((liveLo | liveHi | statLo | statHi) != 0u || dMask != 0u) {
      occBit = 1u << lid.x;
    }
  }

  shOcc[lid.x] = occBit;
  workgroupBarrier();
  if (lid.x < 16u) { shOcc[lid.x] |= shOcc[lid.x + 16u]; }
  workgroupBarrier();
  if (lid.x < 8u)  { shOcc[lid.x] |= shOcc[lid.x + 8u];  }
  workgroupBarrier();
  if (lid.x < 4u)  { shOcc[lid.x] |= shOcc[lid.x + 4u];  }
  workgroupBarrier();
  if (lid.x < 2u)  { shOcc[lid.x] |= shOcc[lid.x + 2u];  }
  workgroupBarrier();
  if (lid.x == 0u && wid.x < u32(du.cSz_cu.w + 0.5)) {
    bitGridMeta[OFF_COARSE + wid.x] = shOcc[0] | shOcc[1];
  }
}
`;

// ============================================================================
// 5. Pass 2: Static Cache Surfel & Dynamic Micro-Surfel Relight (Sun + Lantern + Multi-Bounce)
// ============================================================================
export const SHADER_BIT_RELIGHT = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_BIT_SEG + WGSL_BIT_TRACE + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(3) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(4) var<storage, read> bitSurfCell: array<u32>;
@group(0) @binding(5) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> bitSurfRad: array<u32>;
@group(0) @binding(7) var<storage, read> rc0Compact: array<u32>;
@group(0) @binding(8) var bitProbeTex: texture_3d<f32>;
@group(0) @binding(9) var probeSamp: sampler;

fn sampleBitProbeTex(p: vec3f, n: vec3f) -> vec3f {
  let cellSz = WORLD_SPAN / vec3f(32.0, 16.0, 32.0);
  let pOff = p + n * (0.30 * length(n * cellSz));
  let uvw = clamp((pOff - WORLD_MIN) * WORLD_SPAN_INV, vec3f(0.0), vec3f(1.0));
  let halfZ = 0.5 / 32.0;
  let zc = clamp(uvw.z, halfZ, 1.0 - halfZ);
  let fx = select(1.0, 0.0, (n.x >= 0.0));
  let fy = select(3.0, 2.0, (n.y >= 0.0));
  let fz = select(5.0, 4.0, (n.z >= 0.0));
  let cx = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fx + zc) / 6.0), 0.0).rgb;
  let cy = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fy + zc) / 6.0), 0.0).rgb;
  let cz = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fz + zc) / 6.0), 0.0).rgb;
  let n2 = n * n;
  return cx * n2.x + cy * n2.y + cz * n2.z;
}

@compute @workgroup_size(64)
fn csBitRelight(@builtin(global_invocation_id) id: vec3u) {
  let q = id.x;
  let nSurf = u32(su.counts.x + 0.5);
  if (q >= nSurf) { return; }

  let coord = bitSurfCell[q];
  let fx = coord & 255u;
  let fy = (coord >> 8u) & 255u;
  let fz = (coord >> 16u) & 255u;

  let us = unpackBitSurf(bitSurfGeom[q]);
  let p = WORLD_MIN + (vec3f(f32(fx), f32(fy), f32(fz)) + us.localFrac) * CELL_SZ;
  let n = us.nor;
  let alb = us.alb;
  let ro = p + n * 0.05;

  // 1. Direct Sun (exact bitfield sub-voxel shadow ray!)
  let sunDir = su.sunDir_int.xyz;
  let ndl = max(dot(n, sunDir), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndl > 0.0) {
    let vis = traceBitVisRay(ro, sunDir, 48.0, -1, du, &bitGridMeta, &occCellRange, &bitSurfGeom);
    dirIrr += su.sunCol_expo.rgb * (su.sunDir_int.w * ndl * vis);
  }

  // 2. Direct Lantern Point Light (exact bitfield shadow ray!)
  let toL = su.lanPos_int.xyz - p;
  let distL2 = dot(toL, toL);
  let distL = sqrt(max(distL2, 1e-6));
  let lDir = toL / distL;
  let ndLan = max(dot(n, lDir), 0.0);
  if (ndLan > 0.0 && distL < 22.0) {
    let visL = traceBitVisRay(ro, lDir, max(distL - 0.15, 0.05), -1, du, &bitGridMeta, &occCellRange, &bitSurfGeom);
    let atten = 1.0 / (distL2 + 0.40);
    dirIrr += su.lanCol_rad.rgb * (su.lanPos_int.w * atten * ndLan * visL);
  }

  // 3. Multi-bounce indirect irradiance / PI
  var indOverPi = vec3f(0.0);
  let mb = su.skyBot_mb.w;
  if (mb > 0.01) {
    // Only modeCode == 1 (Bit-Surfel EMA) uses bitProbeTex; RC3D (0) & Split RC3D|DDGI (5) use rc0Compact!
    if (abs(su.counts.w - 1.0) > 0.5) {
      indOverPi = sampleRc3dIrradOverPi(p, n, &bitGridMeta, &rc0Compact) * mb;
    } else {
      indOverPi = sampleBitProbeTex(p, n) * mb;
    }
  }

  // Store true outgoing radiance L_out = (alb / PI) * dirIrr + alb * indOverPi
  let rad = alb * (dirIrr * INV_PI) + min(alb, vec3f(0.92)) * indOverPi;
  bitSurfRad[q] = packRGB9E5(rad);
}
`;

export const SHADER_BIT_RELIGHT_DYN = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_BIT_SEG + WGSL_BIT_TRACE + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read_write> bitGridMeta: array<u32>;
@group(0) @binding(3) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(4) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(5) var<storage, read> rc0Compact: array<u32>;
@group(0) @binding(6) var bitProbeTex: texture_3d<f32>;
@group(0) @binding(7) var probeSamp: sampler;

// Local read-only shadow trace for dynamic box micro-surfels (avoids read_write ptr mismatch)
fn traceBitVisDyn(ro: vec3f, rd: vec3f, tMax: f32, skipDynIdx: u32) -> f32 {
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;
  let t0v = (WORLD_MIN - ro) * invD;
  let t1v = (WORLD_MAX - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return 1.0; }

  let stepSign = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)));
  let cCellSz = CELL_SZ * 4.0;
  let pStart = ro + rd * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - WORLD_MIN) * COARSE_INV)), vec3i(0), COARSE_DIM_I - vec3i(1));
  var cTNext = (WORLD_MIN + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(CELL_SZ * invD);
  var tCur = tEnter;
  var testedDyn = (1u << skipDynIdx);
  let maxCoarse = COARSE_DIM_I.x + COARSE_DIM_I.y + COARSE_DIM_I.z + 2;

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
    let bId = u32((cCell.z * COARSE_DIM_I.y + cCell.y) * COARSE_DIM_I.x + cCell.x);
    let cWord = bitGridMeta[OFF_COARSE + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = bitGridMeta[OFF_DYN_BRICK + bId];
      var dm = (dRaw & 0xffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(ro, rd, 0.02, tExit, du.boxes[k]);
        if (oh.hit) { return 0.0; }
      }
      let sLo = bitGridMeta[OFF_FINE_STATIC + bId * 2u];
      let sHi = bitGridMeta[OFF_FINE_STATIC + bId * 2u + 1u];
      if ((sLo | sHi) != 0u) {
        let bBase = bitGridMeta[OFF_BRICK_BASE + bId];
        let pF = ro + rd * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - WORLD_MIN) * FINE_INV)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (WORLD_MIN + (vec3f(fBase + lCell) + stepOff) * CELL_SZ - ro) * invD;
        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(sHi, sLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            let voxelMin = WORLD_MIN + vec3f(fBase + lCell) * CELL_SZ;
            let range = occCellRange[bBase + bitRank64(sLo, sHi, bit)];
            let start = range >> 4u;
            let end = start + (range & 15u);
            for (var q = start; q < end; q++) {
              let us = unpackBitSurf(bitSurfGeom[q]);
              let dn = dot(rd, us.nor);
              if (abs(dn) < 1e-4) { continue; }
              let t = dot(voxelMin + us.localFrac * CELL_SZ - ro, us.nor) / dn;
              if (t <= 0.03 || t >= tExit) { continue; }
              let hp = ro + rd * t;
              let at = (hp - voxelMin) * FINE_INV;
              if (all(at >= us.lo) && all(at <= us.hi)) { return 0.0; }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (tFNext >= tCellExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
          else if (fTNext.y <= fTNext.z) { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
          else { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
    }
    if (tCellExit >= tExit) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
    else if (cTNext.y <= cTNext.z) { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
    else { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
    if (any(cCell < vec3i(0)) || any(cCell >= COARSE_DIM_I)) { break; }
  }
  return 1.0;
}

fn sampleRc3dSimple(p: vec3f, n: vec3f) -> vec3f {
  let pOff = p + n * 0.22;
  let q = (pOff - WORLD_MIN) / RC_C0_H - vec3f(0.5);
  let base = clamp(vec3i(floor(q + vec3f(0.5))), vec3i(0), RC_C0_DIM - vec3i(1));
  let pIdx = u32((base.z * RC_C0_DIM.y + base.y) * RC_C0_DIM.x + base.x) * 8u;
  let fx = select(1u, 0u, (n.x >= 0.0));
  let fy = select(3u, 2u, (n.y >= 0.0));
  let fz = select(5u, 4u, (n.z >= 0.0));
  let n2 = n * n;
  return unpackRGB9E5(rc0Compact[pIdx + fx]) * n2.x
       + unpackRGB9E5(rc0Compact[pIdx + fy]) * n2.y
       + unpackRGB9E5(rc0Compact[pIdx + fz]) * n2.z;
}

fn sampleBitProbeDyn(p: vec3f, n: vec3f) -> vec3f {
  let cellSz = WORLD_SPAN / vec3f(32.0, 16.0, 32.0);
  let pOff = p + n * (0.30 * length(n * cellSz));
  let uvw = clamp((pOff - WORLD_MIN) * WORLD_SPAN_INV, vec3f(0.0), vec3f(1.0));
  let halfZ = 0.5 / 32.0;
  let zc = clamp(uvw.z, halfZ, 1.0 - halfZ);
  let fx = select(1.0, 0.0, (n.x >= 0.0));
  let fy = select(3.0, 2.0, (n.y >= 0.0));
  let fz = select(5.0, 4.0, (n.z >= 0.0));
  let cx = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fx + zc) / 6.0), 0.0).rgb;
  let cy = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fy + zc) / 6.0), 0.0).rgb;
  let cz = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fz + zc) / 6.0), 0.0).rgb;
  let n2 = n * n;
  return cx * n2.x + cy * n2.y + cz * n2.z;
}

@compute @workgroup_size(64)
fn csBitRelightDyn(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= ${TOTAL_DYN_MICRO}u) { return; }
  let sIdx = gid / 96u;
  if (sIdx >= u32(du.cfg.x + 0.5)) {
    bitGridMeta[OFF_DYN_RAD + gid] = 0u;
    return;
  }
  let bx = du.boxes[sIdx];
  if (bx.az_act.w < 0.5) {
    bitGridMeta[OFF_DYN_RAD + gid] = 0u;
    return;
  }
  let rem = gid - sIdx * 96u;
  let face = rem / 16u;
  let cell = rem - face * 16u;
  let iu = cell & 3u;
  let iv = cell >> 2u;
  let fu = (f32(iu) + 0.5) * 0.5 - 1.0;
  let fv = (f32(iv) + 0.5) * 0.5 - 1.0;

  let he = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w);
  let ax = bx.ax_hy.xyz; let ay = bx.ay_hz.xyz; let az = bx.az_act.xyz;
  var p = bx.center_hx.xyz;
  var n = ax;
  if (face == 0u)      { p +=  ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n =  ax; }
  else if (face == 1u) { p += -ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n = -ax; }
  else if (face == 2u) { p +=  ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n =  ay; }
  else if (face == 3u) { p += -ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n = -ay; }
  else if (face == 4u) { p +=  az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n =  az; }
  else                 { p += -az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n = -az; }

  let alb = bx.alb_pad.rgb;
  let ro = p + n * 0.08;
  var dirIrr = vec3f(0.0);
  let sunDir = su.sunDir_int.xyz;
  let ndl = max(dot(n, sunDir), 0.0);
  if (ndl > 0.0) {
    let vis = traceBitVisDyn(ro, sunDir, 48.0, sIdx);
    dirIrr += su.sunCol_expo.rgb * (su.sunDir_int.w * ndl * vis);
  }
  let toL = su.lanPos_int.xyz - p;
  let distL2 = dot(toL, toL);
  let distL = sqrt(max(distL2, 1e-6));
  let lDir = toL / distL;
  let ndLan = max(dot(n, lDir), 0.0);
  if (ndLan > 0.0 && distL < 22.0) {
    let visL = traceBitVisDyn(ro, lDir, max(distL - 0.15, 0.05), sIdx);
    dirIrr += su.lanCol_rad.rgb * (su.lanPos_int.w * (1.0 / (distL2 + 0.40)) * ndLan * visL);
  }

  var indOverPi = vec3f(0.0);
  let mb = su.skyBot_mb.w;
  if (mb > 0.01) {
    indOverPi = select(sampleBitProbeDyn(p, n), sampleRc3dSimple(p, n), (abs(su.counts.w - 1.0) > 0.5)) * mb;
  }

  let rad = alb * (dirIrr * INV_PI) + min(alb, vec3f(0.92)) * indOverPi;
  bitGridMeta[OFF_DYN_RAD + gid] = packRGB9E5(rad);
}
`;

// ============================================================================
// 6. Method 1 (Ours): 4-Cascade 3D Radiance Cascades on the 96 KB 64-Bit Bitfield
// ============================================================================
export const SHADER_RC3D_TRACE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_BIT_SEG + WGSL_BIT_TRACE + /* wgsl */`
struct RcCascU {
  dim_angN: vec4u,      // xyz: probeDim (PX, PY, PZ), w: angN (1, 2, 4, 8)
  off_nDirs: vec4u,     // x: baseOffset, y: nDirs (8, 32, 128, 512), z: level (0..3), w: totalRays
  tRange_h: vec4f,      // x: tStart, y: tEnd, z: probeSpacing h, w: isSkyCascade (1 for C3)
  parentDim_off: vec4u, // xyz: parent probeDim, w: parent baseOffset
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<uniform> cu: RcCascU;
@group(0) @binding(3) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(4) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(5) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(6) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(7) var<storage, read_write> rcCascBuf: array<vec2u>;
@group(0) @binding(8) var<storage, read> rcProbePos: array<vec4f>;

fn rcProbeBase(lvl: u32) -> u32 {
  if (lvl == 0u) { return 0u; }
  if (lvl == 1u) { return 16384u; }
  if (lvl == 2u) { return 18432u; }
  return 18688u;
}

@compute @workgroup_size(64)
fn csRcTrace(@builtin(global_invocation_id) id: vec3u) {
  let rayIdx = id.x;
  if (rayIdx >= cu.off_nDirs.w) { return; }

  let nDirs = cu.off_nDirs.y;
  let probeIdx = rayIdx / nDirs;
  let dirIdx = rayIdx - probeIdx * nDirs;

  let pInfo = rcProbePos[rcProbeBase(cu.off_nDirs.z) + probeIdx];
  if (pInfo.w < 0.5) {
    rcCascBuf[cu.off_nDirs.x + rayIdx] = vec2u(0u, 0u);
    return;
  }
  let probePos = pInfo.xyz;

  let angN = cu.dim_angN.w;
  let perOct = angN * angN;
  let oct = dirIdx / perOct;
  let oRem = dirIdx - oct * perOct;
  let iv = oRem / angN;
  let iu = oRem - iv * angN;
  let rd = rcOctantDir(oct, iu, iv, angN);

  let isC0 = (cu.off_nDirs.z == 0u);
  let isSky = (cu.tRange_h.w > 0.5);

  let hit = traceBitInterval(
    probePos, rd, cu.tRange_h.x, cu.tRange_h.y,
    isC0, probePos, rd, false, isSky,
    su, du, &bitGridMeta, &occCellRange, &bitSurfGeom, &bitSurfRad
  );

  rcCascBuf[cu.off_nDirs.x + rayIdx] = packHalf4(vec4f(hit.rad, hit.vis));
}
`;

// Visibility-Gated Bottom-Up 3D RC Merge (C3 -> C2 -> C1 -> C0 + Cosine-Weighted Compact 512 KB C0 Bake!)
// Computes 8 parent-probe bitfield visibility weights ONCE per probe in parallel across threads!
export const SHADER_RC3D_MERGE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_BIT_SEG + /* wgsl */`
struct RcCascU {
  dim_angN: vec4u,      // xyz: child probeDim, w: child angN (1, 2, 4)
  off_nDirs: vec4u,     // x: child offset, y: child nDirs (8, 32, 128), z: child level (0, 1, 2), w: child nProbes
  tRange_h: vec4f,      // x: tStart, y: tEnd, z: child h, w: parent h
  parentDim_off: vec4u, // xyz: parent probeDim, w: parent offset
};

@group(0) @binding(0) var<uniform> cu: RcCascU;
@group(0) @binding(1) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(2) var<storage, read_write> rcCascBuf: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> rc0Compact: array<u32>;
@group(0) @binding(4) var<storage, read> rcProbePos: array<vec4f>;

fn rcProbeBase(lvl: u32) -> u32 {
  if (lvl == 0u) { return 0u; }
  if (lvl == 1u) { return 16384u; }
  if (lvl == 2u) { return 18432u; }
  return 18688u;
}

// Shared memory: parent indices/weights (768 B) + cosine-weighted C0 octant projections (3,072 B) = 3,840 B total!
var<workgroup> shPIdx: array<u32, 64>;
var<workgroup> shPW: array<f32, 64>;
var<workgroup> shFbW: array<f32, 64>;
var<workgroup> shC0X: array<vec3f, 64>;
var<workgroup> shC0Y: array<vec3f, 64>;
var<workgroup> shC0Z: array<vec3f, 64>;

@compute @workgroup_size(64)
fn csRcMerge(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let nDirs = cu.off_nDirs.y;
  let probesPerWg = select(1u, 8u, (nDirs == 8u));
  let threadsPerProbe = select(64u, 8u, (nDirs == 8u));
  let localProbe = lid.x / threadsPerProbe;
  let lane = lid.x - localProbe * threadsPerProbe;
  let probeIdx = wid.x * probesPerWg + localProbe;
  let inRange = probeIdx < cu.off_nDirs.w;
  let isC0 = (cu.off_nDirs.z == 0u);
  let childBase = rcProbeBase(cu.off_nDirs.z);
  let parentBase = rcProbeBase(cu.off_nDirs.z + 1u);

  var cInfo = vec4f(0.0, 0.0, 0.0, 0.0);
  if (inRange) {
    cInfo = rcProbePos[childBase + probeIdx];
  }
  let validProbe = inRange && (cInfo.w > 0.5);

  // Step 1: First 8 lanes of each probe compute the 8 parent-probe visibility-gated trilinear weights in parallel!
  if (lane < 8u) {
    var pIdxOut = 0u;
    var wOut = 0.0;
    var fbOut = 0.0;
    if (validProbe) {
      let childPos = cInfo.xyz;
      let pH = cu.tRange_h.w;
      let q = (childPos - WORLD_MIN) / pH - vec3f(0.5);
      let base = vec3i(floor(q));
      let fr = clamp(q - vec3f(base), vec3f(0.0), vec3f(1.0));

      let ox = i32(lane & 1u);
      let oy = i32((lane >> 1u) & 1u);
      let oz = i32((lane >> 2u) & 1u);
      let wx = select(1.0 - fr.x, fr.x, (ox == 1));
      let wy = select(1.0 - fr.y, fr.y, (oy == 1));
      let wz = select(1.0 - fr.z, fr.z, (oz == 1));
      let triW = wx * wy * wz;

      let pDim = vec3i(cu.parentDim_off.xyz);
      let ix = clamp(base.x + ox, 0, pDim.x - 1);
      let iy = clamp(base.y + oy, 0, pDim.y - 1);
      let iz = clamp(base.z + oz, 0, pDim.z - 1);
      pIdxOut = u32((iz * pDim.y + iy) * pDim.x + ix);

      let pInfo = rcProbePos[parentBase + pIdxOut];
      if (pInfo.w > 0.5) {
        fbOut = triW;
        // Exact true-solid fine-voxel DDA visibility check (up to 56 steps for C2->C3!)
        let clear = bitSegmentClear(childPos, pInfo.xyz, 56, &bitGridMeta);
        wOut = select(0.0, triW, clear);
      }
    }
    let slot = localProbe * 8u + lane;
    shPIdx[slot] = pIdxOut;
    shPW[slot] = wOut;
    shFbW[slot] = fbOut;
  }

  workgroupBarrier();

  let slotBase = localProbe * 8u;
  var wSum = 0.0;
  var fbSum = 0.0;
  if (validProbe) {
    for (var m = 0u; m < 8u; m++) {
      wSum += shPW[slotBase + m];
      fbSum += shFbW[slotBase + m];
    }
  }
  let useVis = wSum > 1e-4;
  let hasAnyParent = (wSum > 1e-4) || (fbSum > 1e-4);
  let invW = select(1.0 / max(fbSum, 1e-5), 1.0 / max(wSum, 1e-5), useVis);

  let angN = cu.dim_angN.w;
  let perOct = angN * angN;
  let pAngN = angN * 2u;
  let pPerOct = pAngN * pAngN;
  let pNDirs = nDirs * 4u;
  let pOff = cu.parentDim_off.w;
  let cOff = cu.off_nDirs.x + probeIdx * nDirs;

  var c0X = vec3f(0.0);
  var c0Y = vec3f(0.0);
  var c0Z = vec3f(0.0);

  if (validProbe) {
    for (var d = lane; d < nDirs; d += threadsPerProbe) {
      let cur = unpackHalf4(rcCascBuf[cOff + d]);
      var mergedRad = cur.rgb;
      var mergedVis = cur.a;

      if (cur.a > 1e-4 && hasAnyParent) {
        let oct = d / perOct;
        let oRem = d - oct * perOct;
        let iv = oRem / angN;
        let iu = oRem - iv * angN;
        let pBaseDir = oct * pPerOct + (iv * 2u) * pAngN + (iu * 2u);

        var far00 = vec3f(0.0);
        var far10 = vec3f(0.0);
        var far01 = vec3f(0.0);
        var far11 = vec3f(0.0);
        var farVis = 0.0;

        for (var m = 0u; m < 8u; m++) {
          let w = select(shFbW[slotBase + m], shPW[slotBase + m], useVis) * invW;
          if (w < 1e-5) { continue; }
          let pProbeBase = pOff + shPIdx[slotBase + m] * pNDirs;
          let s00 = unpackHalf4(rcCascBuf[pProbeBase + pBaseDir]);
          let s10 = unpackHalf4(rcCascBuf[pProbeBase + pBaseDir + 1u]);
          let s01 = unpackHalf4(rcCascBuf[pProbeBase + pBaseDir + pAngN]);
          let s11 = unpackHalf4(rcCascBuf[pProbeBase + pBaseDir + pAngN + 1u]);
          far00 += s00.rgb * w;
          far10 += s10.rgb * w;
          far01 += s01.rgb * w;
          far11 += s11.rgb * w;
          farVis += ((s00.a + s10.a + s01.a + s11.a) * 0.25) * w;
        }
        let farAvg = (far00 + far10 + far01 + far11) * 0.25;
        mergedRad += cur.a * farAvg;
        mergedVis *= farVis;

        if (isC0) {
          let r00 = cur.rgb + cur.a * far00;
          let r10 = cur.rgb + cur.a * far10;
          let r01 = cur.rgb + cur.a * far01;
          let r11 = cur.rgb + cur.a * far11;
          // Exact normalized Lambertian cosine weights over the 4 equal-area C1 sub-bins per octant!
          c0X = r00 * 0.420114 + r10 * 0.286993 + r01 * 0.174017 + r11 * 0.118876;
          c0Y = r00 * 0.125000 + r10 * 0.375000 + r01 * 0.125000 + r11 * 0.375000;
          c0Z = r00 * 0.174017 + r10 * 0.118876 + r01 * 0.420114 + r11 * 0.286993;
        }
      } else if (isC0) {
        c0X = cur.rgb;
        c0Y = cur.rgb;
        c0Z = cur.rgb;
      }

      rcCascBuf[cOff + d] = packHalf4(vec4f(mergedRad, mergedVis));
    }
  }

  // Project merged C0's 32 cosine-weighted sub-directions directly into 6-face Ambient Cube (+X,-X,+Y,-Y,+Z,-Z) + packed offset/valid!
  shC0X[lid.x] = c0X;
  shC0Y[lid.x] = c0Y;
  shC0Z[lid.x] = c0Z;
  workgroupBarrier();

  if (isC0 && inRange) {
    let dst = probeIdx * 8u;
    if (lane < 6u) {
      if (validProbe) {
        let b = localProbe * 8u;
        var faceRad = vec3f(0.0);
        if (lane == 0u)      { faceRad = 0.25 * (shC0X[b + 4u] + shC0X[b + 5u] + shC0X[b + 6u] + shC0X[b + 7u]); } // +X
        else if (lane == 1u) { faceRad = 0.25 * (shC0X[b + 0u] + shC0X[b + 1u] + shC0X[b + 2u] + shC0X[b + 3u]); } // -X
        else if (lane == 2u) { faceRad = 0.25 * (shC0Y[b + 2u] + shC0Y[b + 3u] + shC0Y[b + 6u] + shC0Y[b + 7u]); } // +Y
        else if (lane == 3u) { faceRad = 0.25 * (shC0Y[b + 0u] + shC0Y[b + 1u] + shC0Y[b + 4u] + shC0Y[b + 5u]); } // -Y
        else if (lane == 4u) { faceRad = 0.25 * (shC0Z[b + 1u] + shC0Z[b + 3u] + shC0Z[b + 5u] + shC0Z[b + 7u]); } // +Z
        else                 { faceRad = 0.25 * (shC0Z[b + 0u] + shC0Z[b + 2u] + shC0Z[b + 4u] + shC0Z[b + 6u]); } // -Z
        rc0Compact[dst + lane] = packRGB9E5(faceRad);
      } else {
        rc0Compact[dst + lane] = 0u;
      }
    } else if (lane == 6u) {
      let PX = cu.dim_angN.x;
      let PY = cu.dim_angN.y;
      let slice = PX * PY;
      let pz = probeIdx / slice;
      let rem = probeIdx - pz * slice;
      let py = rem / PX;
      let px = rem - py * PX;
      let gridPos = WORLD_MIN + (vec3f(f32(px), f32(py), f32(pz)) + vec3f(0.5)) * RC_C0_H;
      let relOff = clamp((cInfo.xyz - gridPos) / RC_C0_H, vec3f(-1.0), vec3f(1.0));
      let validS = select(-1.0, 1.0, validProbe);
      rc0Compact[dst + 6u] = pack4x8snorm(vec4f(relOff, validS));
    } else if (lane == 7u) {
      rc0Compact[dst + 7u] = 0u;
    }
  }
}
`;

// ============================================================================
// 7. Method 2 (Baseline): Bit-Surfel GI (8 rays/surfel, EMA alpha = 0.14 always-blend)
// ============================================================================
export const SHADER_BIT_SURFEL_EMA = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_BIT_SEG + WGSL_BIT_TRACE + /* wgsl */`
struct EvalSurfel {
  p_r: vec4f,
  n_ds: vec4f,
  alb_p: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> evalSurfels: array<EvalSurfel>;
@group(0) @binding(3) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(4) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(5) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(6) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(7) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giIrradOut: array<vec4f>;

var<workgroup> shSum: array<vec3f, 32>;

fn sampleHemiCos(n: vec3f, u1: f32, phi: f32) -> vec3f {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.9));
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  let sinT = sqrt(clamp(u1, 0.0, 1.0));
  let cosT = sqrt(max(1.0 - u1, 0.0));
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

@compute @workgroup_size(32)
fn csBitGiTrace(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 3u; // 0..3 (4 surfels per 32-thread workgroup)
  let r = lid.x & 7u;    // 0..7 (8 cosine-weighted rays/surfel)
  let i = wid.x * 4u + sub;
  let nEval = u32(su.counts.y + 0.5);
  var contrib = vec3f(0.0);

  if (i < nEval) {
    let s = evalSurfels[i];
    let frame = u32(su.counts.z + 0.5);
    let gx = r & 3u;
    let gy = r >> 2u;
    let seed = i * 9781u + frame * 6271u + r * 3571u + 17u;
    let u1 = clamp((f32(gy) + hashU32(seed)) * 0.5, 0.001, 0.999);
    let u2 = (f32(gx) + hashU32(seed ^ 0x9e3779b9u)) * 0.25;
    let rd = sampleHemiCos(s.n_ds.xyz, u1, u2 * 2.0 * PI);
    let ro = s.p_r.xyz + s.n_ds.xyz * (MIN_CELL * 0.45);
    let hit = traceBitInterval(
      ro, rd, 0.0, 42.0,
      false, s.p_r.xyz, s.n_ds.xyz, true, true,
      su, du, &bitGridMeta, &occCellRange, &bitSurfGeom, &bitSurfRad
    );
    contrib = hit.rad;
  }

  shSum[lid.x] = contrib;
  workgroupBarrier();
  if (r < 4u) { shSum[lid.x] += shSum[lid.x + 4u]; }
  workgroupBarrier();
  if (r < 2u) { shSum[lid.x] += shSum[lid.x + 2u]; }
  workgroupBarrier();
  if (r == 0u && i < nEval) {
    let cur = (shSum[lid.x] + shSum[lid.x + 1u]) * 0.125;
    let prev = giIrradPrev[i];
    let alpha = clamp(su.flags.z, 0.01, 1.0); // 0.14 always-blend default (1.0 on frame 0)
    let blended = select(mix(prev.rgb, cur, alpha), cur, (prev.w < 0.5));
    giIrradOut[i] = vec4f(blended, 1.0);
  }
}
`;

export const SHADER_BIT_PROBE_BAKE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + /* wgsl */`
struct EvalSurfel {
  p_r: vec4f,
  n_ds: vec4f,
  alb_p: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> evalSurfels: array<EvalSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var probeTexOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csBitProbeBake(@builtin(global_invocation_id) gid: vec3u) {
  let pDim = vec3u(32u, 16u, 32u);
  if (any(gid >= pDim)) { return; }
  let cCtr = WORLD_MIN + (vec3f(gid) + vec3f(0.5)) * (WORLD_SPAN / vec3f(pDim));
  let sc = clamp(vec3i(floor((cCtr - WORLD_MIN) * COARSE_INV)), vec3i(0), COARSE_DIM_I - vec3i(1));
  let lo = max(sc - vec3i(3), vec3i(0));
  let hi = min(sc + vec3i(3), COARSE_DIM_I - vec3i(1));

  var fSum: array<vec3f, 6>;
  var fW: array<f32, 6>;
  var allSum = vec3f(0.0);
  var allW = 0.0;
  for (var f = 0u; f < 6u; f++) { fSum[f] = vec3f(0.0); fW[f] = 0.0; }

  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let row = (z * COARSE_DIM_I.y + y) * COARSE_DIM_I.x;
      for (var x = lo.x; x <= hi.x; x++) {
        let cell = giCells[u32(row + x)];
        let st = cell.x;
        let en = st + cell.y;
        for (var k = st; k < en; k++) {
          let si = giCellIdx[k];
          let s = evalSurfels[si];
          let d = cCtr - s.p_r.xyz;
          let d2 = dot(d, d);
          if (d2 > 9.5) { continue; }
          let sn = s.n_ds.xyz;
          let side = dot(d, sn);
          // Backside rejection reduces wall leaks
          if (side < -0.22) { continue; }
          let w = 1.0 / (d2 + 0.08);
          let irr = giIrrad[si].rgb;
          allSum += irr * w;
          allW += w;
          if (sn.x >  0.25) { let wf = w * sn.x; fSum[0] += irr * wf; fW[0] += wf; }
          if (sn.x < -0.25) { let wf = w * (-sn.x); fSum[1] += irr * wf; fW[1] += wf; }
          if (sn.y >  0.25) { let wf = w * sn.y; fSum[2] += irr * wf; fW[2] += wf; }
          if (sn.y < -0.25) { let wf = w * (-sn.y); fSum[3] += irr * wf; fW[3] += wf; }
          if (sn.z >  0.25) { let wf = w * sn.z; fSum[4] += irr * wf; fW[4] += wf; }
          if (sn.z < -0.25) { let wf = w * (-sn.z); fSum[5] += irr * wf; fW[5] += wf; }
        }
      }
    }
  }
  let skyFb = evalSkyEnv(vec3f(0.0, 0.65, 0.0), su) * 0.55;
  let fb = select(skyFb, allSum / max(allW, 1e-5), (allW > 1e-5));
  for (var f = 0u; f < 6u; f++) {
    let val = select(fb, fSum[f] / max(fW[f], 1e-5), (fW[f] > 1e-5));
    textureStore(probeTexOut, vec3u(gid.x, gid.y, f * 32u + gid.z), vec4f(val, 1.0));
  }
}
`;

// ============================================================================
// 8. Method 3 (Baseline): Standard 3D DDGI Probe Grid (16x8x16, 32 rays/probe + Chebyshev + EMA 0.10)
// ============================================================================
const WGSL_DDGI_COMMON = /* wgsl */`
fn octEncode(nIn: vec3f) -> vec2f {
  let n = nIn / max(abs(nIn.x) + abs(nIn.y) + abs(nIn.z), 1e-6);
  var p = n.xy;
  if (n.z < 0.0) {
    p = vec2f(
      (1.0 - abs(n.y)) * select(-1.0, 1.0, (n.x >= 0.0)),
      (1.0 - abs(n.x)) * select(-1.0, 1.0, (n.y >= 0.0))
    );
  }
  return p * 0.5 + vec2f(0.5);
}

fn octDecode(uv: vec2f) -> vec3f {
  let f = uv * 2.0 - vec2f(1.0);
  var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  if (n.z < 0.0) {
    let ox = n.x; let oy = n.y;
    n.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    n.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  return normalize(n);
}

fn sampleDdgiIrradOct(pIdx: u32, dir: vec3f, ddgiAtlas: ptr<storage, array<u32>, read>) -> vec3f {
  let uv = clamp(octEncode(dir), vec2f(0.0), vec2f(0.9999)) * 8.0 - vec2f(0.5);
  let base = vec2i(floor(uv));
  let fr = clamp(uv - vec2f(base), vec2f(0.0), vec2f(1.0));
  var sum = vec3f(0.0);
  let pOff = pIdx * 64u * 2u;
  for (var dy = 0; dy < 2; dy++) {
    let wy = select(1.0 - fr.y, fr.y, (dy == 1));
    let iy = u32(clamp(base.y + dy, 0, 7));
    for (var dx = 0; dx < 2; dx++) {
      let wx = select(1.0 - fr.x, fr.x, (dx == 1));
      let ix = u32(clamp(base.x + dx, 0, 7));
      let idx = pOff + (iy * 8u + ix) * 2u;
      let c = unpackHalf4(vec2u((*ddgiAtlas)[idx], (*ddgiAtlas)[idx + 1u])).rgb;
      sum += c * (wx * wy);
    }
  }
  return sum;
}

fn sampleDdgiDepthOct(pIdx: u32, dir: vec3f, ddgiAtlas: ptr<storage, array<u32>, read>) -> vec2f {
  let uv = clamp(octEncode(dir), vec2f(0.0), vec2f(0.9999)) * 16.0 - vec2f(0.5);
  let base = vec2i(floor(uv));
  let fr = clamp(uv - vec2f(base), vec2f(0.0), vec2f(1.0));
  var sum = vec2f(0.0);
  let pOff = DDGI_IRRAD_U32 + pIdx * 256u;
  for (var dy = 0; dy < 2; dy++) {
    let wy = select(1.0 - fr.y, fr.y, (dy == 1));
    let iy = u32(clamp(base.y + dy, 0, 15));
    for (var dx = 0; dx < 2; dx++) {
      let wx = select(1.0 - fr.x, fr.x, (dx == 1));
      let ix = u32(clamp(base.x + dx, 0, 15));
      let m = unpack2x16float((*ddgiAtlas)[pOff + iy * 16u + ix]);
      sum += m * (wx * wy);
    }
  }
  return sum;
}

fn sampleDdgiIrradOverPi(p: vec3f, n: vec3f, viewDir: vec3f, ddgiAtlas: ptr<storage, array<u32>, read>) -> vec3f {
  let spacing = WORLD_SPAN / DDGI_DIM_F; // (1.5, 1.5, 1.5)
  let pBias = p + n * 0.14 + viewDir * 0.08;
  let q = (pBias - WORLD_MIN) / spacing - vec3f(0.5);
  let base = vec3i(floor(q));
  let fr = clamp(q - vec3f(base), vec3f(0.0), vec3f(1.0));

  var sum = vec3f(0.0);
  var wSum = 0.0;

  for (var oz = 0; oz < 2; oz++) {
    let wz = select(1.0 - fr.z, fr.z, (oz == 1));
    let iz = clamp(base.z + oz, 0, DDGI_DIM_I.z - 1);
    for (var oy = 0; oy < 2; oy++) {
      let wy = select(1.0 - fr.y, fr.y, (oy == 1));
      let iy = clamp(base.y + oy, 0, DDGI_DIM_I.y - 1);
      for (var ox = 0; ox < 2; ox++) {
        let wx = select(1.0 - fr.x, fr.x, (ox == 1));
        let ix = clamp(base.x + ox, 0, DDGI_DIM_I.x - 1);
        let probePos = WORLD_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * spacing;
        let toProbe = probePos - p;
        let dist = max(length(toProbe), 1e-4);
        let dirToProbe = toProbe / dist;

        // Smooth backface weight (standard DDGI)
        let bf = (dot(dirToProbe, n) + 1.0) * 0.5;
        var w = wx * wy * wz * (bf * bf + 0.04);

        // Chebyshev variance visibility test
        let pIdx = u32((iz * DDGI_DIM_I.y + iy) * DDGI_DIM_I.x + ix);
        let mom = sampleDdgiDepthOct(pIdx, -dirToProbe, ddgiAtlas);
        let meanD = mom.x;
        if (dist > meanD) {
          let variance = max(abs(mom.y - meanD * meanD), 0.002);
          let diff = dist - meanD;
          var cheb = variance / (variance + diff * diff);
          cheb = max(cheb * cheb * cheb, 0.0005);
          w *= cheb;
        }
        w = max(w, 1e-6);
        let irr = sampleDdgiIrradOct(pIdx, n, ddgiAtlas);
        sum += irr * w;
        wSum += w;
      }
    }
  }
  return sum / max(wSum, 1e-5);
}

fn fibSphereDir(idx: u32, total: u32, frame: u32) -> vec3f {
  let fi = f32(idx);
  let n = f32(total);
  let y = 1.0 - (fi + 0.5) * (2.0 / n);
  let r = sqrt(max(1.0 - y * y, 0.0));
  let phi = fi * 2.399963229728653;
  let v = vec3f(cos(phi) * r, y, sin(phi) * r);
  // Deterministic per-frame random 3D rotation via Rodrigues formula
  let a = hashU32(frame * 7919u + 13u) * 2.0 * PI;
  let b = hashU32(frame * 104729u + 29u) * 2.0 - 1.0;
  let c = hashU32(frame * 31337u + 53u) * 2.0 * PI;
  let ra = sqrt(max(1.0 - b * b, 0.0));
  let axis = normalize(vec3f(cos(c) * ra, b, sin(c) * ra));
  let ca = cos(a); let sa = sin(a);
  return normalize(v * ca + cross(axis, v) * sa + axis * (dot(axis, v) * (1.0 - ca)));
}
`;

export const SHADER_DDGI_TRACE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_EXACT_SCENE + WGSL_DDGI_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> staticScene: array<u32>;
@group(0) @binding(3) var<storage, read> ddgiAtlas: array<u32>;
@group(0) @binding(4) var<storage, read_write> ddgiRays: array<vec4f>;

@compute @workgroup_size(64)
fn csDdgiTrace(@builtin(global_invocation_id) id: vec3u) {
  let rayId = id.x;
  let total = ${DDGI_PROBES * DDGI_RAYS}u;
  if (rayId >= total) { return; }

  let pIdx = rayId / ${DDGI_RAYS}u;
  let r = rayId - pIdx * ${DDGI_RAYS}u;
  let pz = pIdx / 128u;
  let rem = pIdx - pz * 128u;
  let py = rem / 16u;
  let px = rem - py * 16u;

  let spacing = WORLD_SPAN / DDGI_DIM_F;
  let probePos = WORLD_MIN + (vec3f(f32(px), f32(py), f32(pz)) + vec3f(0.5)) * spacing;
  let rd = fibSphereDir(r, ${DDGI_RAYS}u, u32(su.counts.z + 0.5));

  let hit = traceExactScene(probePos, rd, 0.02, 42.0, false, su, du, &staticScene);
  if (!hit.hit) {
    ddgiRays[rayId] = vec4f(evalSkyEnv(rd, su), 40.0);
    return;
  }

  let hp = probePos + rd * hit.t;
  let hn = hit.nor;
  if (dot(rd, hn) > 0.0) {
    // Hit backface (probe inside solid): encode negative distance for DDGI backface handling
    ddgiRays[rayId] = vec4f(0.0, 0.0, 0.0, -hit.t * 0.2);
    return;
  }

  let ro = hp + hn * 0.03;
  var dirIrr = vec3f(0.0);
  let sunDir = su.sunDir_int.xyz;
  let ndl = max(dot(hn, sunDir), 0.0);
  if (ndl > 0.0) {
    let occ = traceExactAnyHit(ro, sunDir, 0.02, 48.0, du, &staticScene);
    if (!occ) { dirIrr += su.sunCol_expo.rgb * (su.sunDir_int.w * ndl); }
  }
  let toL = su.lanPos_int.xyz - hp;
  let d2 = dot(toL, toL);
  let dL = sqrt(max(d2, 1e-6));
  let lDir = toL / dL;
  let ndLan = max(dot(hn, lDir), 0.0);
  if (ndLan > 0.0 && dL < 22.0) {
    let occL = traceExactAnyHit(ro, lDir, 0.02, max(dL - 0.12, 0.03), du, &staticScene);
    if (!occL) { dirIrr += su.lanCol_rad.rgb * (su.lanPos_int.w * (1.0 / (d2 + 0.40)) * ndLan); }
  }

  var indOverPi = vec3f(0.0);
  if (su.skyBot_mb.w > 0.01) {
    indOverPi = sampleDdgiIrradOverPi(hp, hn, -rd, &ddgiAtlas) * su.skyBot_mb.w;
  }
  let rad = hit.alb * (dirIrr * INV_PI) + min(hit.alb, vec3f(0.92)) * indOverPi;
  ddgiRays[rayId] = vec4f(rad, hit.t);
}
`;

export const SHADER_DDGI_UPDATE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_DDGI_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> ddgiRays: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> ddgiAtlas: array<u32>;

var<workgroup> shRad: array<vec4f, 32>;
var<workgroup> shDir: array<vec3f, 32>;

@compute @workgroup_size(64)
fn csDdgiUpdateIrrad(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let pIdx = wid.x;
  let valid = pIdx < ${DDGI_PROBES}u;
  if (lid.x < 32u && valid) {
    shRad[lid.x] = ddgiRays[pIdx * 32u + lid.x];
    shDir[lid.x] = fibSphereDir(lid.x, 32u, u32(su.counts.z + 0.5));
  }
  workgroupBarrier();
  if (!valid) { return; }

  let tx = lid.x & 7u;
  let ty = lid.x >> 3u;
  let texDir = octDecode((vec2f(f32(tx), f32(ty)) + vec2f(0.5)) / 8.0);

  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var r = 0u; r < 32u; r++) {
    let w = max(dot(texDir, shDir[r]), 0.0);
    if (w > 1e-4) {
      acc += shRad[r].rgb * w;
      wSum += w;
    }
  }
  let cur = select(vec3f(0.0), acc / max(wSum, 1e-4), (wSum > 1e-4));
  let idx = (pIdx * 64u + lid.x) * 2u;
  let prev = unpackHalf4(vec2u(ddgiAtlas[idx], ddgiAtlas[idx + 1u]));
  let alpha = clamp(su.flags.w, 0.01, 1.0); // 0.10 default (1.0 on frame 0)
  let blended = select(mix(prev.rgb, cur, alpha), cur, (prev.a < 0.5));
  let pk = packHalf4(vec4f(blended, 1.0));
  ddgiAtlas[idx] = pk.x;
  ddgiAtlas[idx + 1u] = pk.y;
}

@compute @workgroup_size(64)
fn csDdgiUpdateDepth(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let pIdx = wid.x;
  let valid = pIdx < ${DDGI_PROBES}u;
  if (lid.x < 32u && valid) {
    shRad[lid.x] = ddgiRays[pIdx * 32u + lid.x];
    shDir[lid.x] = fibSphereDir(lid.x, 32u, u32(su.counts.z + 0.5));
  }
  workgroupBarrier();
  if (!valid) { return; }

  let maxD = 6.0;
  let alpha = clamp(su.flags.w, 0.01, 1.0);
  let pOff = DDGI_IRRAD_U32 + pIdx * 256u;

  for (var t = lid.x; t < 256u; t += 64u) {
    let tx = t & 15u;
    let ty = t >> 4u;
    let texDir = octDecode((vec2f(f32(tx), f32(ty)) + vec2f(0.5)) / 16.0);
    var sumD = 0.0;
    var sumD2 = 0.0;
    var wSum = 0.0;
    for (var r = 0u; r < 32u; r++) {
      let c = max(dot(texDir, shDir[r]), 0.0);
      if (c > 1e-4) {
        let w = pow(c, 16.0);
        let d = clamp(shRad[r].w, 0.0, maxD);
        sumD += d * w;
        sumD2 += d * d * w;
        wSum += w;
      }
    }
    let cur = select(vec2f(maxD, maxD * maxD), vec2f(sumD, sumD2) / max(wSum, 1e-5), (wSum > 1e-5));
    let prev = unpack2x16float(ddgiAtlas[pOff + t]);
    let isInit = prev.x < 1e-4 && prev.y < 1e-4;
    let blended = select(mix(prev, cur, alpha), cur, isInit);
    ddgiAtlas[pOff + t] = pack2x16float(clamp(blended, vec2f(0.0), vec2f(65000.0)));
  }
}
`;

// ============================================================================
// 9. Reference: Converged Exact Analytic 4-Bounce Path Tracer (Split-Half Noise Floor!)
// ============================================================================
export const SHADER_PT_GT = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_EXACT_SCENE + /* wgsl */`
struct PtCamU {
  camPos_tan: vec4f,    // xyz: camPos, w: tanHalfFov
  camFwd_asp: vec4f,    // xyz: fwd, w: aspect
  camRight_w: vec4f,    // xyz: right, w: width
  camUp_h: vec4f,       // xyz: up, w: height
  ptCfg: vec4u,         // x: sampleOffset, y: samplesPerPass, z: giOnlyFlag, w: frameSeed
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<uniform> pc: PtCamU;
@group(0) @binding(3) var<storage, read> staticScene: array<u32>;
@group(0) @binding(4) var<storage, read_write> ptEven: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> ptOdd: array<vec4f>;

fn ptRand(state: ptr<function, u32>) -> f32 {
  var x = (*state) * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  *state = x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn ptSampleHemiCos(n: vec3f, u1: f32, u2: f32) -> vec3f {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.9));
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  let sinT = sqrt(clamp(u1, 0.0, 1.0));
  let cosT = sqrt(max(1.0 - u1, 0.0));
  let phi = u2 * 2.0 * PI;
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

@compute @workgroup_size(8, 8)
fn csPtGt(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(pc.camRight_w.w + 0.5);
  let H = u32(pc.camUp_h.w + 0.5);
  if (gid.x >= W || gid.y >= H) { return; }

  let pxIdx = gid.y * W + gid.x;
  let sampStart = pc.ptCfg.x;
  let spp = pc.ptCfg.y;
  let giOnly = (pc.ptCfg.z != 0u);

  var sumEven = select(ptEven[pxIdx], vec4f(0.0), (sampStart == 0u));
  var sumOdd = select(ptOdd[pxIdx], vec4f(0.0), (sampStart == 0u));

  for (var s = 0u; s < spp; s++) {
    let sIdx = sampStart + s;
    var rng = (pxIdx * 1973u + sIdx * 9277u + pc.ptCfg.w * 26699u) | 1u;
    let jx = ptRand(&rng);
    let jy = ptRand(&rng);
    let ndcX = ((f32(gid.x) + jx) / f32(W)) * 2.0 - 1.0;
    let ndcY = 1.0 - ((f32(gid.y) + jy) / f32(H)) * 2.0;

    var ro = pc.camPos_tan.xyz;
    var rd = normalize(
      pc.camFwd_asp.xyz +
      pc.camRight_w.xyz * (ndcX * pc.camPos_tan.w * pc.camFwd_asp.w) +
      pc.camUp_h.xyz * (ndcY * pc.camPos_tan.w)
    );

    var L = vec3f(0.0);
    var beta = vec3f(1.0);
    var isShadowSurf = 0.0;
    var alcoveMask = 0.0;

    // 4-bounce physically exact analytic path tracing with Next Event Estimation (Sun + Lantern)
    for (var bounce = 0u; bounce <= 4u; bounce++) {
      let hit = traceExactScene(ro, rd, 0.002, 120.0, (bounce == 0u), su, du, &staticScene);
      if (!hit.hit) {
        if (!giOnly || bounce > 0u) {
          L += beta * evalSkyEnv(rd, su);
        }
        break;
      }
      if (hit.isLantern) {
        if (!giOnly) { L += beta * hit.emissive; }
        break;
      }

      let hp = ro + rd * hit.t;
      let hn = select(hit.nor, -hit.nor, (dot(rd, hit.nor) > 0.0));
      let nRo = hp + hn * 0.004;

      // Record primary surface pixel classification (excludes sky & lantern!)
      if (bounce == 0u) {
        let sunOcc0 = traceExactAnyHit(nRo, su.sunDir_int.xyz, 0.004, 60.0, du, &staticScene);
        isShadowSurf = select(0.0, 1.0, (sunOcc0 || dot(hn, su.sunDir_int.xyz) <= 0.0));
        let inAlc = all(hp >= vec3f(${ALCOVE_MIN[0]}, ${ALCOVE_MIN[1]}, ${ALCOVE_MIN[2]})) &&
                    all(hp <= vec3f(${ALCOVE_MAX[0]}, ${ALCOVE_MAX[1]}, ${ALCOVE_MAX[2]}));
        alcoveMask = select(0.0, 1.0, inAlc);
      }

      // Direct illumination via NEE (skipped on bounce 0 if giOnly)
      if (!giOnly || bounce > 0u) {
        let sunDir = su.sunDir_int.xyz;
        let ndl = max(dot(hn, sunDir), 0.0);
        if (ndl > 0.0) {
          if (!traceExactAnyHit(nRo, sunDir, 0.004, 60.0, du, &staticScene)) {
            L += beta * hit.alb * (su.sunCol_expo.rgb * (su.sunDir_int.w * ndl * INV_PI));
          }
        }
        let toL = su.lanPos_int.xyz - hp;
        let d2 = dot(toL, toL);
        let dL = sqrt(max(d2, 1e-6));
        let lDir = toL / dL;
        let ndLan = max(dot(hn, lDir), 0.0);
        if (ndLan > 0.0) {
          if (!traceExactAnyHit(nRo, lDir, 0.004, max(dL - 0.05, 0.005), du, &staticScene)) {
            L += beta * hit.alb * (su.lanCol_rad.rgb * (su.lanPos_int.w * (1.0 / (d2 + 0.40)) * ndLan * INV_PI));
          }
        }
      }

      if (bounce == 4u) { break; }
      // Strictly physical energy conservation: NO artificial multiBounceGain damping on Ground Truth!
      beta *= hit.alb;
      if (bounce == 0u) { beta *= su.skyTop_gi.w; }

      let u1 = ptRand(&rng);
      let u2 = ptRand(&rng);
      ro = nRo;
      rd = ptSampleHemiCos(hn, u1, u2);
    }

    // Pack primary surface mask in w: 0=sky/lantern/sunlit, 1=sun-shadowed surface, 3=sun-shadowed inside dark alcove
    let maskVal = isShadowSurf + select(0.0, 2.0, (alcoveMask > 0.5));
    if ((sIdx & 1u) == 0u) {
      sumEven += vec4f(L, maskVal);
    } else {
      sumOdd += vec4f(L, maskVal);
    }
  }

  ptEven[pxIdx] = sumEven;
  ptOdd[pxIdx] = sumOdd;
}
`;

// Fullscreen present shader for interactive Exact PT GT preview (bilinearly upscaled across full viewport!)
export const SHADER_PT_PRESENT = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + /* wgsl */`
struct PresentU {
  dim_spp: vec4f, // x: W, y: H, z: halfSpp, w: exposure
};

@group(0) @binding(0) var<uniform> pu: PresentU;
@group(0) @binding(1) var<storage, read> ptEven: array<vec4f>;
@group(0) @binding(2) var<storage, read> ptOdd: array<vec4f>;

struct PtVOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsFull(@builtin(vertex_index) vi: u32) -> PtVOut {
  var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var uv = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var o: PtVOut;
  o.clip = vec4f(pos[vi], 0.0, 1.0);
  o.uv = uv[vi];
  return o;
}

@fragment
fn fsPresent(v: PtVOut) -> @location(0) vec4f {
  let W = i32(pu.dim_spp.x + 0.5);
  let H = i32(pu.dim_spp.y + 0.5);
  let fc = clamp(v.uv, vec2f(0.0), vec2f(1.0)) * vec2f(f32(W), f32(H)) - vec2f(0.5);
  let p0 = vec2i(floor(fc));
  let fr = clamp(fc - vec2f(p0), vec2f(0.0), vec2f(1.0));
  let x0 = u32(clamp(p0.x, 0, W - 1));
  let x1 = u32(clamp(p0.x + 1, 0, W - 1));
  let y0 = u32(clamp(p0.y, 0, H - 1));
  let y1 = u32(clamp(p0.y + 1, 0, H - 1));
  let uw = u32(W);

  let c00 = ptEven[y0 * uw + x0].rgb + ptOdd[y0 * uw + x0].rgb;
  let c10 = ptEven[y0 * uw + x1].rgb + ptOdd[y0 * uw + x1].rgb;
  let c01 = ptEven[y1 * uw + x0].rgb + ptOdd[y1 * uw + x0].rgb;
  let c11 = ptEven[y1 * uw + x1].rgb + ptOdd[y1 * uw + x1].rgb;
  let sum = mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);

  let invS = 0.5 / max(pu.dim_spp.z, 1.0);
  let lin = sum * invS;
  let col = linToSrgb(acesTonemap(lin * pu.dim_spp.w));
  return vec4f(col, 1.0);
}
`;

// ============================================================================
// 10. Hardware Raster Shadow Map + Forward Primary+Shade Shader (<= 4 Storage Buffers!)
// ============================================================================
export const SHADER_SHADOW_MAP = /* wgsl */`
struct ShU {
  lightVP: mat4x4f,
};
@group(0) @binding(0) var<uniform> shu: ShU;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) nor: vec3f,
  @location(2) alb: vec3f,
  @location(3) matId: f32,
};

@vertex
fn vsShadow(v: VIn) -> @builtin(position) vec4f {
  return shu.lightVP * vec4f(v.pos, 1.0);
}
`;

// Forward Primary + GI Shading + Sky + Lantern Shader (EXACTLY 4 storage buffers in fragment!)
export const SHADER_PRIMARY_SHADE = WGSL_CONSTS + WGSL_PACK + WGSL_STRUCTS + WGSL_EXACT_SCENE + WGSL_BIT_SEG + WGSL_DDGI_COMMON + /* wgsl */`
struct CamU {
  viewProj: mat4x4f,
  lightVP: mat4x4f,
  camPos_w: vec4f,      // xyz: camPos, w: viewportWidth
  camFwd_h: vec4f,      // xyz: camFwd, w: viewportHeight
  camRight_tan: vec4f,  // xyz: camRight, w: tanHalfFov
  camUp_asp: vec4f,     // xyz: camUp, w: aspect
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<uniform> cam: CamU;
@group(0) @binding(3) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(4) var<storage, read> rc0Compact: array<u32>;
@group(0) @binding(5) var<storage, read> ddgiAtlas: array<u32>;
@group(0) @binding(6) var<storage, read> staticScene: array<u32>;
@group(0) @binding(7) var bitProbeTex: texture_3d<f32>;
@group(0) @binding(8) var probeSamp: sampler;
@group(0) @binding(9) var shadowMap: texture_depth_2d;
@group(0) @binding(10) var shadowSamp: sampler_comparison;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) nor: vec3f,
  @location(2) alb: vec3f,
  @location(3) matId: f32,
};

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) wPos: vec3f,
  @location(1) wNor: vec3f,
  @location(2) alb: vec3f,
  @location(3) matId: f32,
};

@vertex
fn vsPrimary(v: VIn) -> VOut {
  var o: VOut;
  o.clip = cam.viewProj * vec4f(v.pos, 1.0);
  o.wPos = v.pos;
  o.wNor = v.nor;
  o.alb = v.alb;
  o.matId = v.matId;
  return o;
}

@vertex
fn vsSky(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pos[vi], 0.99999, 1.0);
}

@fragment
fn fsSky(@builtin(position) fp: vec4f) -> @location(0) vec4f {
  if (su.flags.y > 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let ndcX = (fp.x / max(cam.camPos_w.w, 1.0)) * 2.0 - 1.0;
  let ndcY = 1.0 - (fp.y / max(cam.camFwd_h.w, 1.0)) * 2.0;
  let rd = normalize(
    cam.camFwd_h.xyz +
    cam.camRight_tan.xyz * (ndcX * cam.camRight_tan.w * cam.camUp_asp.w) +
    cam.camUp_asp.xyz * (ndcY * cam.camRight_tan.w)
  );
  var col = linToSrgb(acesTonemap(evalSkyEnv(rd, su) * su.sunCol_expo.w));
  let mode = u32(su.counts.w + 0.5);
  if (mode == 4u || mode == 5u) {
    let sx = fp.x / max(cam.camPos_w.w, 1.0);
    if (abs(sx - su.flags.x) < (1.5 / max(cam.camPos_w.w, 1.0))) {
      col = vec3f(0.45, 0.95, 0.78);
    }
  }
  return vec4f(col, 1.0);
}

fn sampleSunShadow(p: vec3f, n: vec3f) -> f32 {
  let lp = cam.lightVP * vec4f(p + n * 0.045, 1.0);
  let ndc = lp.xyz / max(lp.w, 1e-5);
  let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inBounds = all(uv >= vec2f(0.002)) && all(uv <= vec2f(0.998)) && ndc.z >= 0.0 && ndc.z <= 1.0;
  let depth = ndc.z - 0.00045;
  let texel = 1.0 / 2048.0;
  var vis = 0.0;
  vis += textureSampleCompareLevel(shadowMap, shadowSamp, uv + vec2f(-texel, -texel), depth);
  vis += textureSampleCompareLevel(shadowMap, shadowSamp, uv + vec2f( texel, -texel), depth);
  vis += textureSampleCompareLevel(shadowMap, shadowSamp, uv + vec2f(-texel,  texel), depth);
  vis += textureSampleCompareLevel(shadowMap, shadowSamp, uv + vec2f( texel,  texel), depth);
  return select(1.0, vis * 0.25, inBounds);
}

fn sampleBitProbeMain(p: vec3f, n: vec3f) -> vec3f {
  let cellSz = WORLD_SPAN / vec3f(32.0, 16.0, 32.0);
  let pOff = p + n * (0.30 * length(n * cellSz));
  let uvw = clamp((pOff - WORLD_MIN) * WORLD_SPAN_INV, vec3f(0.0), vec3f(1.0));
  let halfZ = 0.5 / 32.0;
  let zc = clamp(uvw.z, halfZ, 1.0 - halfZ);
  let fx = select(1.0, 0.0, (n.x >= 0.0));
  let fy = select(3.0, 2.0, (n.y >= 0.0));
  let fz = select(5.0, 4.0, (n.z >= 0.0));
  let cx = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fx + zc) / 6.0), 0.0).rgb;
  let cy = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fy + zc) / 6.0), 0.0).rgb;
  let cz = textureSampleLevel(bitProbeTex, probeSamp, vec3f(uvw.x, uvw.y, (fz + zc) / 6.0), 0.0).rgb;
  let n2 = n * n;
  return cx * n2.x + cy * n2.y + cz * n2.z;
}

@fragment
fn fsPrimary(v: VOut) -> @location(0) vec4f {
  // Emissive lantern marker (matId >= 9.5)
  if (v.matId > 9.5) {
    if (su.flags.y > 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let col = linToSrgb(acesTonemap(su.lanCol_rad.rgb * 14.0 * su.sunCol_expo.w));
    return vec4f(col, 1.0);
  }

  let p = v.wPos;
  let n = normalize(v.wNor);
  let viewDir = normalize(cam.camPos_w.xyz - p);
  if (dot(n, viewDir) < -0.02) { discard; }
  let alb = select(evalProceduralAlbedo(p, v.alb, v.matId), v.alb, (v.matId > 3.5));

  // Direct illumination (exact sun shadow map + exact BVH/OBB lantern shadow!)
  var direct = vec3f(0.0);
  if (su.flags.y < 0.5) {
    let sunDir = su.sunDir_int.xyz;
    let ndl = max(dot(n, sunDir), 0.0);
    if (ndl > 0.0) {
      let sVis = sampleSunShadow(p, n);
      direct += alb * (su.sunCol_expo.rgb * (su.sunDir_int.w * ndl * sVis * INV_PI));
    }
    let toL = su.lanPos_int.xyz - p;
    let d2 = dot(toL, toL);
    let dL = sqrt(max(d2, 1e-6));
    let lDir = toL / dL;
    let ndLan = max(dot(n, lDir), 0.0);
    if (ndLan > 0.0) {
      let occL = traceExactAnyHit(p + n * 0.015, lDir, 0.01, max(dL - 0.06, 0.01), du, &staticScene);
      if (!occL) {
        direct += alb * (su.lanCol_rad.rgb * (su.lanPos_int.w * (1.0 / (d2 + 0.40)) * ndLan * INV_PI));
      }
    }
  }

  // Select GI method (0=RC3D, 1=Bit-Surfel EMA, 2=DDGI, 4=Split RC3D|BitSurfel, 5=Split RC3D|DDGI)
  let mode = u32(su.counts.w + 0.5);
  let sx = v.clip.x / max(cam.camPos_w.w, 1.0);
  var effMode = mode;
  var onDivider = false;
  if (mode == 4u || mode == 5u) {
    onDivider = abs(sx - su.flags.x) < (1.5 / max(cam.camPos_w.w, 1.0));
    if (sx < su.flags.x) { effMode = 0u; }
    else { effMode = select(2u, 1u, (mode == 4u)); }
  }

  var giOverPi = vec3f(0.0);
  if (effMode == 0u) {
    giOverPi = sampleRc3dIrradOverPi(p, n, &bitGridMeta, &rc0Compact);
  } else if (effMode == 1u) {
    giOverPi = sampleBitProbeMain(p, n);
  } else {
    giOverPi = sampleDdgiIrradOverPi(p, n, viewDir, &ddgiAtlas);
  }

  let lin = direct + alb * giOverPi * su.skyTop_gi.w;
  var col = linToSrgb(acesTonemap(lin * su.sunCol_expo.w));
  if (onDivider) { col = vec3f(0.45, 0.95, 0.78); }
  return vec4f(col, 1.0);
}
`;
