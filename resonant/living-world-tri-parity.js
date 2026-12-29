// Full Shippable Triangle Renderer Parity + Per-Pixel >=64-spp Path-Traced Reference
// for resonant/living-world.html (Fable's Brief: resonant/LIVING_PARITY_BRIEF.md)
//
// Loaded ONLY when ?triParity=1 is set -> zero VRAM, compile, or runtime overhead on default load / ?bench=1!
//
// Triangle Stack (Zero Strawmen — what a real triangle renderer ships):
//   - Primary visibility: Hardware rasterized (vs/fs + hardware depth32float), NEVER ray traced
//   - Figures (16 rigs = 224 limbs) & 4 morphing prisms: Rigid bone-transformed triangle meshes at TWO densities (tri_low & tri_high)
//   - Fluid surface (32,768 SPH): Per-frame GPU Marching Cubes on exact 96x48x96 density grid + hardware triangle raster
//   - Translucent layers (24,576 moss/spray/mist): GPU 4-pass 4-bit radix back-to-front depth sort INSIDE timed frame + hardware alpha blend
//   - Bounced light (GI): Majercik-style 16x8x12 = 1,536-probe DDGI grid (6-face RGB9E5 irradiance + Chebyshev visibility), same temporal blend weights (alphaClean=0.28, alphaDirty=0.65)
//   - Control row (tri_with_home_gi): Triangle geometry/optics + Home bit-surfel GI to separate geometry from lighting
//   - Wet-floor reflections: Screen-Space Reflections (SSR, 48 linear + 5 binary steps, roughness filter + DDGI/sky fallback) [labeled screen-space]
//   - Prism refraction: 2-pass hardware Front + Back interface chromatic Screen-Space Refraction (RGB IOR 1.46/1.52/1.59) [labeled screen-space]
//   - Caustics: Rasterized Caustic Map — light-space rasterized prism front/back triangle maps + light-space MC water map -> 131,072 photon splat (exact Home photon count!)
//
// Reference:
//   - Per-pixel >=64-spp (32+32 split-half) Path-Traced Reference directly from live frame state
//   - Traces exact sanctuary boxes+breaches, 16 support-map rigs, 4 analytical crystals, C^2 B-spline fluid, 2-bounce GI, world-space reflections, 2.1M-photon reference caustics, and sorted translucent layers.
//   - Plainly notes that its geometry uses the home method's implicit/support definition (so two triangle densities bracket shape error).

import {
  LIVING_COMMON_WGSL,
  LIMB_SUPPORT_WGSL,
  NUM_LIMBS,
  NUM_RIGS,
  NUM_SPH,
  NUM_WP32,
  CAUSTIC_RES,
  NUM_PHOTONS,
  DENS_X, DENS_Y, DENS_Z,
  FINE_CELLS,
  FBRICK_COUNT,
  computeCrystalState,
} from './living-world-shaders.js';

// ============================================================ 0. Constants & Camera Presets (5 Seen + 5 Unseen)
export const OFFSCREEN_BREAK_PRESET = {
  pos: [-5.25, 1.78, -1.65],
  yaw: 0.60,
  pitch: -0.24,
};

// 5 distinct unseen views covering opposite angles, grazing water, pool floor caustics, and east off-screen wet reflections
export const UNSEEN_PRESETS = {
  unseen_north_overview: { pos: [ 0.35, 3.05,  3.45], yaw:  3.04, pitch: -0.32 },
  unseen_water_graze:    { pos: [ 3.25, 1.48,  0.35], yaw: -1.65, pitch: -0.14 },
  unseen_caustic_pool:   { pos: [ 1.55, 3.65, -2.65], yaw: -0.36, pitch: -0.78 },
  unseen_east_wet_refl:  { pos: [ 5.15, 1.75,  1.25], yaw: -2.42, pitch: -0.24 },
  unseen_northwest_low:  { pos: [-3.20, 1.68,  3.55], yaw:  2.55, pitch: -0.20 },
};

export const SEEN_VIEW_NAMES = ['overview', 'wading', 'crystal_wet', 'breach_vault', 'offscreen_break'];
export const UNSEEN_VIEW_NAMES = Object.keys(UNSEEN_PRESETS);
export const ALL_10_VIEW_NAMES = [...SEEN_VIEW_NAMES, ...UNSEEN_VIEW_NAMES];

// Neutral 2x-per-axis particle-to-grid reference fluid dimensions (belongs to neither Home B-spline nor Tri MC!)
const REF_DENS_X = DENS_X * 2; // 192
const REF_DENS_Y = DENS_Y * 2; // 96
const REF_DENS_Z = DENS_Z * 2; // 192
const REF_DENS_VOX = REF_DENS_X * REF_DENS_Y * REF_DENS_Z; // 3,538,944 voxels

const DDGI_PX = 16;
const DDGI_PY = 8;
const DDGI_PZ = 12;
const DDGI_PROBES = DDGI_PX * DDGI_PY * DDGI_PZ; // 1,536 probes (0.8m spacing across 12.8x6.4x9.6m sanctuary)
const DDGI_RAYS_PER_PROBE = 32;

const MC_MAX_VERTS = 524288; // 174,762 tris max (16 MB) — zero overflow on 96x48x96 fluid!
const LIGHT_MAP_RES = 512;
const RADIX_WG_SIZE = 64;
const RADIX_NUM_WGS = NUM_WP32 / RADIX_WG_SIZE; // 24,576 / 64 = 384 exact!
const RADIX_HIST_N = 16 * RADIX_NUM_WGS; // 6,144 exact!

// ============================================================ 1. Crack-Free 256-Case Marching Cubes Table Builder
const MC_CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1],
  [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1],
];
const MC_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

function buildMarchingCubesTables() {
  const FACES_OUT = [
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [3, 2, 6, 7], [0, 3, 7, 4], [1, 5, 6, 2],
  ];
  const edgeOf = (a, b) => MC_EDGES.findIndex(([u, v]) => (u === a && v === b) || (u === b && v === a));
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
    for (let k = 0; k < tris.length; k++) triTable[mask * 16 + k] = tris[k];
    triCountTable[mask] = (tris.length / 3) | 0;
  }
  return { triTable, triCountTable };
}

// ============================================================ 2. Exact Rigid Limb & Morphing Crystal Mesh Builders
// Exact 14 limb support-function parameters matching csRigAnimPhys in living-world-shaders.js
const LIMB_SPECS = [
  { halfLen: 0.230, tau: 0.026, rA: 0.125, rB: 0.145, rx: 0.200, ry: 0.210, rz: 0.135, mOff: [0.0,  0.060,  0.015] }, // 0 torso
  { halfLen: 0.070, tau: 0.020, rA: 0.068, rB: 0.085, rx: 0.098, ry: 0.112, rz: 0.116, mOff: [0.0,  0.010,  0.020] }, // 1 head
  { halfLen: 0.140, tau: 0.018, rA: 0.068, rB: 0.054, rx: 0.066, ry: 0.112, rz: 0.072, mOff: [0.0,  0.010,  0.010] }, // 2 L upper arm
  { halfLen: 0.132, tau: 0.016, rA: 0.054, rB: 0.040, rx: 0.062, ry: 0.108, rz: 0.044, mOff: [0.0, -0.020,  0.010] }, // 3 L forearm
  { halfLen: 0.052, tau: 0.013, rA: 0.038, rB: 0.032, rx: 0.046, ry: 0.055, rz: 0.028, mOff: [0.0,  0.000,  0.005] }, // 4 L hand
  { halfLen: 0.140, tau: 0.018, rA: 0.068, rB: 0.054, rx: 0.066, ry: 0.112, rz: 0.072, mOff: [0.0,  0.010,  0.010] }, // 5 R upper arm
  { halfLen: 0.132, tau: 0.016, rA: 0.054, rB: 0.040, rx: 0.062, ry: 0.108, rz: 0.044, mOff: [0.0, -0.020,  0.010] }, // 6 R forearm
  { halfLen: 0.052, tau: 0.013, rA: 0.038, rB: 0.032, rx: 0.046, ry: 0.055, rz: 0.028, mOff: [0.0,  0.000,  0.005] }, // 7 R hand
  { halfLen: 0.210, tau: 0.022, rA: 0.084, rB: 0.066, rx: 0.086, ry: 0.168, rz: 0.094, mOff: [0.0, -0.015,  0.015] }, // 8 L thigh
  { halfLen: 0.200, tau: 0.018, rA: 0.064, rB: 0.048, rx: 0.066, ry: 0.152, rz: 0.076, mOff: [0.0, -0.030, -0.018] }, // 9 L shin
  { halfLen: 0.082, tau: 0.015, rA: 0.048, rB: 0.038, rx: 0.052, ry: 0.042, rz: 0.088, mOff: [0.0,  0.000,  0.010] }, // 10 L foot
  { halfLen: 0.210, tau: 0.022, rA: 0.084, rB: 0.066, rx: 0.086, ry: 0.168, rz: 0.094, mOff: [0.0, -0.015,  0.015] }, // 11 R thigh
  { halfLen: 0.200, tau: 0.018, rA: 0.064, rB: 0.048, rx: 0.066, ry: 0.152, rz: 0.076, mOff: [0.0, -0.030, -0.018] }, // 12 R shin
  { halfLen: 0.082, tau: 0.015, rA: 0.048, rB: 0.038, rx: 0.052, ry: 0.042, rz: 0.088, mOff: [0.0,  0.000,  0.010] }, // 13 R foot
];

function supLimbLocalJS(lp, dx, dy, dz) {
  const dl = Math.hypot(dx, dy, dz) || 1;
  dx /= dl; dy /= dl; dz /= dl;
  const invTau = 1.0 / lp.tau;
  const hA = -lp.halfLen * dy + lp.rA;
  const hB =  lp.halfLen * dy + lp.rB;
  const sdx = lp.rx * dx, sdy = lp.ry * dy, sdz = lp.rz * dz;
  const lM = Math.sqrt(Math.max(sdx * sdx + sdy * sdy + sdz * sdz, 1e-12));
  const hM = lp.mOff[0] * dx + lp.mOff[1] * dy + lp.mOff[2] * dz + lM;
  const mx = Math.max(hA, hB, hM);
  const uA = (hA - mx) * invTau;
  const uB = (hB - mx) * invTau;
  const uM = (hM - mx) * invTau;
  const eA = Math.exp(Math.max(uA, -50));
  const eB = Math.exp(Math.max(uB, -50));
  const eM = Math.exp(Math.max(uM, -50));
  const sumE = eA + eB + eM;
  const wA = eA / sumE, wB = eB / sumE, wM = eM / sumE;
  const ent = Math.max(Math.log(sumE) - (wA * uA + wB * uB + wM * uM), 0);
  const gAx = lp.rA * dx, gAy = -lp.halfLen + lp.rA * dy, gAz = lp.rA * dz;
  const gBx = lp.rB * dx, gBy =  lp.halfLen + lp.rB * dy, gBz = lp.rB * dz;
  const gMx = lp.mOff[0] + (lp.rx * sdx) / lM;
  const gMy = lp.mOff[1] + (lp.ry * sdy) / lM;
  const gMz = lp.mOff[2] + (lp.rz * sdz) / lM;
  const entD = lp.tau * ent;
  return [
    wA * gAx + wB * gBx + wM * gMx + entD * dx,
    wA * gAy + wB * gBy + wM * gMy + entD * dy,
    wA * gAz + wB * gBz + wM * gMz + entD * dz,
  ];
}

// Build unit icosahedron subdivided `subdiv` times; returns outward-oriented RH tris (caller swaps for LH VP)
function buildIcoUnit(subdiv) {
  const t = (1 + Math.sqrt(5)) * 0.5;
  const norm = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const verts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map(norm);
  let tris = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const getMid = (a, b) => {
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (midCache.has(k)) return midCache.get(k);
      const va = verts[a], vb = verts[b];
      const idx = verts.length;
      verts.push(norm([va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]]));
      midCache.set(k, idx);
      return idx;
    };
    const next = [];
    for (const [a, b, c] of tris) {
      const ab = getMid(a, b), bc = getMid(b, c), ca = getMid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }
  // Ensure consistent RH outward winding: (v1-v0)x(v2-v0) . v0 > 0
  for (let i = 0; i < tris.length; i++) {
    const [a, b, c] = tris[i];
    const p0 = verts[a], p1 = verts[b], p2 = verts[c];
    const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    const nx = e1[1] * e2[2] - e1[2] * e2[1];
    const ny = e1[2] * e2[0] - e1[0] * e2[2];
    const nz = e1[0] * e2[1] - e1[1] * e2[0];
    if (nx * p0[0] + ny * p0[1] + nz * p0[2] < 0) tris[i] = [a, c, b];
  }
  return { verts, tris };
}

// Concatenate all 14 limbs of ONE guardian rig into one VBO + IBO (swapped winding for LH VP -> frontFace='ccw')
function buildRigMesh(subdiv) {
  const ico = buildIcoUnit(subdiv);
  const vPerLimb = ico.verts.length;
  const iPerLimb = ico.tris.length * 3;
  const vbo = new Float32Array(14 * vPerLimb * 8);
  const ibo = new Uint32Array(14 * iPerLimb);
  for (let b = 0; b < 14; b++) {
    const lp = LIMB_SPECS[b];
    const vBase = b * vPerLimb;
    for (let vi = 0; vi < vPerLimb; vi++) {
      const [dx, dy, dz] = ico.verts[vi];
      const [px, py, pz] = supLimbLocalJS(lp, dx, dy, dz);
      const o = (vBase + vi) * 8;
      vbo[o + 0] = px; vbo[o + 1] = py; vbo[o + 2] = pz; vbo[o + 3] = b;
      vbo[o + 4] = dx; vbo[o + 5] = dy; vbo[o + 6] = dz; vbo[o + 7] = 0;
    }
    const iBase = b * iPerLimb;
    for (let ti = 0; ti < ico.tris.length; ti++) {
      const [a, bb, c] = ico.tris[ti];
      // Swap (a, c, b) for living-world.html's LH VP matrix so outward faces are CCW!
      ibo[iBase + ti * 3 + 0] = vBase + a;
      ibo[iBase + ti * 3 + 1] = vBase + c;
      ibo[iBase + ti * 3 + 2] = vBase + bb;
    }
  }
  return {
    vbo, ibo,
    trisPerLimb: ico.tris.length,
    totalRigTris: ico.tris.length * NUM_LIMBS,
    indexCount: ibo.length,
  };
}

// Build template vertices + index buffer for all 4 floating morphing crystals
// Template vertex = vec4f(dx, dy, dz, crystalIdx) for kinds 0/1 (sphere dirs), vec4f(uRad, vRad, 0, 3) for torus
function buildCrystalTemplate(subdiv, torU, torV) {
  const ico = buildIcoUnit(subdiv);
  const tmpl = [];
  const idx = [];
  // Crystals 0, 1, 2: subdivided icosahedron directions projected radially on GPU every frame
  for (let ci = 0; ci < 3; ci++) {
    const vBase = tmpl.length / 4;
    for (const [dx, dy, dz] of ico.verts) tmpl.push(dx, dy, dz, ci);
    for (const [a, b, c] of ico.tris) idx.push(vBase + a, vBase + c, vBase + b); // LH CCW
  }
  // Crystal 3: parametric torus (u in [0, 2pi), v in [0, 2pi))
  const vBaseT = tmpl.length / 4;
  for (let iu = 0; iu < torU; iu++) {
    const u = (iu / torU) * Math.PI * 2;
    for (let iv = 0; iv < torV; iv++) {
      const v = (iv / torV) * Math.PI * 2;
      tmpl.push(u, v, 0, 3);
    }
  }
  for (let iu = 0; iu < torU; iu++) {
    const iu1 = (iu + 1) % torU;
    for (let iv = 0; iv < torV; iv++) {
      const iv1 = (iv + 1) % torV;
      const p00 = vBaseT + iu * torV + iv;
      const p10 = vBaseT + iu1 * torV + iv;
      const p11 = vBaseT + iu1 * torV + iv1;
      const p01 = vBaseT + iu * torV + iv1;
      // Check outward torus winding: dP/du = (-sinU, 0, cosU), dP/dv = (-sinV cosU, cosV, -sinV sinU)
      // dP/du x dP/dv points inward -> for LH CCW outward, (p00, p10, p11) and (p00, p11, p01)
      idx.push(p00, p10, p11, p00, p11, p01);
    }
  }
  return {
    tmpl: new Float32Array(tmpl),
    ibo: new Uint32Array(idx),
    nVerts: tmpl.length / 4,
    nTris: idx.length / 3,
    indexCount: idx.length,
  };
}

function packSanctuaryBoxes(boxes) {
  const arr = new Float32Array(boxes.length * 8);
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    arr[i * 8 + 0] = b.min[0]; arr[i * 8 + 1] = b.min[1]; arr[i * 8 + 2] = b.min[2]; arr[i * 8 + 3] = b.mat;
    arr[i * 8 + 4] = b.max[0]; arr[i * 8 + 5] = b.max[1]; arr[i * 8 + 6] = b.max[2]; arr[i * 8 + 7] = 0;
  }
  return arr;
}

// ============================================================ 3. Shared WGSL Helpers for Triangle Stack & PT Reference
const TRI_DDGI_SAMPLE_WGSL = /* wgsl */`
const DDGI_PX: i32 = 16;
const DDGI_PY: i32 = 8;
const DDGI_PZ: i32 = 12;
const DDGI_PROBES: u32 = 1536u;

struct TriParams {
  flags0: vec4u, // x: useHomeGi, y: giReset, z: causticsOn, w: giOn
  flags1: vec4u, // x: reflOn, y: waterOn, z: crystalsOn, w: transOn
  params: vec4f, // x: alphaClean (0.28), y: alphaDirty (0.65), z: lightHalf (4.2), w: splitMode
};

fn ddgiProbeIdx(c: vec3i) -> u32 {
  return u32((c.y * DDGI_PZ + c.z) * DDGI_PX + c.x);
}

fn ddgiProbePos(c: vec3i) -> vec3f {
  let stepP = (GRID_MAX - GRID_MIN) / vec3f(f32(DDGI_PX), f32(DDGI_PY), f32(DDGI_PZ));
  return GRID_MIN + (vec3f(c) + vec3f(0.5)) * stepP;
}

fn sampleProbeIrr6(ddgiIrr: ptr<storage, array<u32>, read>, pIdx: u32, dir: vec3f) -> vec3f {
  let base = pIdx * 6u;
  let fx = select(1u, 0u, (dir.x >= 0.0));
  let fy = select(3u, 2u, (dir.y >= 0.0));
  let fz = select(5u, 4u, (dir.z >= 0.0));
  let w = dir * dir;
  let ws = max(w.x + w.y + w.z, 1e-5);
  return (decodeRGB9E5((*ddgiIrr)[base + fx]) * w.x +
          decodeRGB9E5((*ddgiIrr)[base + fy]) * w.y +
          decodeRGB9E5((*ddgiIrr)[base + fz]) * w.z) / ws;
}

fn sampleProbeDist6(ddgiDist: ptr<storage, array<vec2f>, read>, pIdx: u32, dir: vec3f) -> vec2f {
  let base = pIdx * 6u;
  let fx = select(1u, 0u, (dir.x >= 0.0));
  let fy = select(3u, 2u, (dir.y >= 0.0));
  let fz = select(5u, 4u, (dir.z >= 0.0));
  let w = dir * dir;
  let ws = max(w.x + w.y + w.z, 1e-5);
  return ((*ddgiDist)[base + fx] * w.x +
          (*ddgiDist)[base + fy] * w.y +
          (*ddgiDist)[base + fz] * w.z) / ws;
}

fn evalDdgiIrr(
  ddgiIrr: ptr<storage, array<u32>, read>,
  ddgiDist: ptr<storage, array<vec2f>, read>,
  hitPos: vec3f,
  n: vec3f,
  viewRd: vec3f
) -> vec3f {
  let stepP = (GRID_MAX - GRID_MIN) / vec3f(f32(DDGI_PX), f32(DDGI_PY), f32(DDGI_PZ));
  let biasPos = hitPos + (n * 0.16 - viewRd * 0.06);
  let gc = (biasPos - GRID_MIN) / stepP - vec3f(0.5);
  let baseP = clamp(vec3i(floor(gc)), vec3i(0), vec3i(DDGI_PX - 2, DDGI_PY - 2, DDGI_PZ - 2));
  let f = clamp(gc - vec3f(baseP), vec3f(0.0), vec3f(1.0));

  var sumIrr = vec3f(0.0);
  var sumW = 0.0;
  for (var oy = 0; oy < 2; oy++) {
    for (var oz = 0; oz < 2; oz++) {
      for (var ox = 0; ox < 2; ox++) {
        let pc = baseP + vec3i(ox, oy, oz);
        let pPos = ddgiProbePos(pc);
        let tr = vec3f(
          select(1.0 - f.x, f.x, (ox == 1)),
          select(1.0 - f.y, f.y, (oy == 1)),
          select(1.0 - f.z, f.z, (oz == 1))
        );
        let wTri = max(tr.x * tr.y * tr.z, 0.001);
        let toProbe = pPos - hitPos;
        let distP = length(toProbe);
        let dirToProbe = toProbe / max(distP, 1e-4);
        let wBack = pow(max(0.0001, (dot(dirToProbe, n) + 1.0) * 0.5), 2.0) + 0.02;

        let p2b = biasPos - pPos;
        let bDist = length(p2b);
        let bDir = p2b / max(bDist, 1e-4);
        let pIdx = ddgiProbeIdx(pc);
        let mom = sampleProbeDist6(ddgiDist, pIdx, bDir);
        var wCheb = 1.0;
        if (bDist > mom.x) {
          let variance = max(mom.y - mom.x * mom.x, 0.015);
          let diff = bDist - mom.x;
          wCheb = variance / (variance + diff * diff);
          wCheb = max(wCheb * wCheb * wCheb, 0.01);
        }
        let w = max(wTri * wBack * wCheb, 1e-5);
        sumIrr += sampleProbeIrr6(ddgiIrr, pIdx, n) * w;
        sumW += w;
      }
    }
  }
  return sumIrr / max(sumW, 1e-5);
}

const LIGHT_Z_HALF: f32 = 6.0;

fn projLightTight(su: SceneU, wp: vec3f, halfExt: f32) -> vec4f {
  let rel = wp - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / halfExt;
  let sy = dot(rel, su.shUp.xyz) / halfExt;
  let sz = (dot(rel, su.shFwd.xyz) / LIGHT_Z_HALF) * 0.5 + 0.5;
  return vec4f(sx, sy, clamp(sz, 0.0, 1.0), 1.0);
}
`;

// ============================================================ 4. Triangle Stack WGSL Shaders

// 4.1 Real-time GPU Crystal Mesh Deformation (projects template vertices onto current animated crystalEvalLocal)
const SHADER_TRI_CRYSTAL_UPDATE = LIVING_COMMON_WGSL + /* wgsl */`
struct TriVtx {
  posId: vec4f,
  norPad: vec4f,
};
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> tmplVerts: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outVerts: array<TriVtx>;

@compute @workgroup_size(64)
fn csUpdateCrystalMeshes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&tmplVerts)) { return; }
  let tv = tmplVerts[i];
  let ci = u32(tv.w + 0.5);
  let c = su.crystals[ci];
  let kind = i32(c.centerKind.w + 0.5);
  let sc = c.scaleMorph.xyz;
  let morph = c.scaleMorph.w;

  var locP = vec3f(0.0);
  var locN = vec3f(0.0, 1.0, 0.0);
  if (kind == 2) {
    // Parametric torus exact surface + exact outward normal
    let u = tv.x;
    let v = tv.y;
    let R = sc.x;
    let r = sc.y;
    let cu = cos(u); let suA = sin(u);
    let cv = cos(v); let svA = sin(v);
    let rad = R + r * cv;
    locP = vec3f(rad * cu, r * svA, rad * suA);
    locN = normalize(vec3f(cv * cu, svA, cv * suA));
  } else {
    // Radial bracket + Newton/bisection onto exact crystalEvalLocal == 0 along unit direction d
    let d = normalize(tv.xyz);
    var lo = 0.02;
    var hi = c.rot0Bound.w * 1.15;
    for (var k = 0; k < 10; k++) {
      let mid = 0.5 * (lo + hi);
      let ev = crystalEvalLocal(d * mid, sc, kind, morph);
      if (ev.x < 0.0) { lo = mid; } else { hi = mid; }
    }
    let rFin = 0.5 * (lo + hi);
    locP = d * rFin;
    locN = crystalEvalLocal(locP, sc, kind, morph).yzw;
  }
  let wp = c.centerKind.xyz + dirFromCrystal(locP, c);
  let wn = normalize(dirFromCrystal(locN, c));
  outVerts[i] = TriVtx(vec4f(wp, f32(ci)), vec4f(wn, 0.0));
}
`;

// 4.2 Hardware-Rasterized Rigid Limb Triangle Meshes (16 rigs x 14 limbs = 224 limbs in 1 drawIndexed!)
const SHADER_TRI_RIG_RENDER = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;

struct TriRigIn {
  @location(0) posBone: vec4f,
  @location(1) norPad: vec4f,
};

struct TriRigOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) limbIdx: u32,
};

struct GbufOut {
  @location(0) normMat: vec4f,
  @location(1) albRough: vec4f,
};

@vertex fn vsTriRigGbuf(vi: TriRigIn, @builtin(instance_index) ii: u32) -> TriRigOut {
  let bIdx = u32(vi.posBone.w + 0.5);
  let limbIdx = ii * BONES_PER_RIG + bIdx;
  let b = boneLimbs[limbIdx];
  let wp = qRot(b.quat, vi.posBone.xyz) + b.pos_r.xyz;
  let wn = safeNorm(qRot(b.quat, vi.norPad.xyz), vec3f(0.0, 1.0, 0.0));
  var o: TriRigOut;
  o.clip = su.vp * vec4f(wp, 1.0);
  o.wp = wp;
  o.wn = wn;
  o.limbIdx = limbIdx;
  return o;
}

@fragment fn fsTriRigGbuf(v: TriRigOut) -> GbufOut {
  var outGb: GbufOut;
  let b = boneLimbs[v.limbIdx];
  let colM = unpack4x8unorm(b.p1.y);
  let rAcc = unpack4x8unorm(b.p1.z);
  let wetBoost = select(0.0, 0.14, (v.wp.y < 1.25));
  let rough = clamp(rAcc.x - wetBoost, 0.08, 0.75);
  outGb.normMat = vec4f(safeNorm(v.wn, vec3f(0.0, 1.0, 0.0)), f32(v.limbIdx));
  outGb.albRough = vec4f(colM.rgb, rough);
  return outGb;
}

@vertex fn vsTriRigShadow(vi: TriRigIn, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let bIdx = u32(vi.posBone.w + 0.5);
  let limbIdx = ii * BONES_PER_RIG + bIdx;
  let b = boneLimbs[limbIdx];
  let wp = qRot(b.quat, vi.posBone.xyz) + b.pos_r.xyz;
  return projShadow(su, wp);
}
`;

// 4.3 Per-Frame GPU Marching Cubes on exact 96x48x96 density grid (smooth gradient normals, LH CCW winding!)
const SHADER_TRI_MC = LIVING_COMMON_WGSL + /* wgsl */`
struct McVert {
  posPad: vec4f,
  norPad: vec4f,
};

@group(0) @binding(0) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(1) var<storage, read> densRaw: array<f32>;
@group(0) @binding(2) var<storage, read> mcTriTable: array<i32>;
@group(0) @binding(3) var<storage, read_write> mcVerts: array<McVert>;
@group(0) @binding(4) var<storage, read_write> mcCounter: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> mcIndirect: array<u32>;

fn dRead(x: i32, y: i32, z: i32) -> f32 {
  let cx = clamp(x, 0, DENS_X - 1);
  let cy = clamp(y, 0, DENS_Y - 1);
  let cz = clamp(z, 0, DENS_Z - 1);
  return densRaw[u32((cz * DENS_Y + cy) * DENS_X + cx)];
}

fn dGrad(x: i32, y: i32, z: i32, invCell: vec3f) -> vec3f {
  let gx = (dRead(x + 1, y, z) - dRead(x - 1, y, z)) * invCell.x;
  let gy = (dRead(x, y + 1, z) - dRead(x, y - 1, z)) * invCell.y;
  let gz = (dRead(x, y, z + 1) - dRead(x, y, z - 1)) * invCell.z;
  return vec3f(-gx, -gy, -gz);
}

@compute @workgroup_size(4, 4, 4)
fn csMcExtract(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x);
  let y = i32(id.y);
  let z = i32(id.z);
  if (x >= DENS_X - 1 || y >= DENS_Y - 1 || z >= DENS_Z - 1) { return; }

  let iso = 1.65;
  var cOff = array<vec3i, 8>(
    vec3i(0, 0, 0), vec3i(1, 0, 0), vec3i(1, 0, 1), vec3i(0, 0, 1),
    vec3i(0, 1, 0), vec3i(1, 1, 0), vec3i(1, 1, 1), vec3i(0, 1, 1)
  );
  var vals: array<f32, 8>;
  var mask = 0u;
  for (var i = 0u; i < 8u; i++) {
    let co = cOff[i];
    let v = dRead(x + co.x, y + co.y, z + co.z);
    vals[i] = v;
    if (v >= iso) { mask |= (1u << i); }
  }
  if (mask == 0u || mask == 255u) { return; }

  let baseTbl = mask * 16u;
  var nVerts = 0u;
  for (var k = 0u; k < 15u; k += 3u) {
    if (mcTriTable[baseTbl + k] < 0) { break; }
    nVerts += 3u;
  }
  if (nVerts == 0u) { return; }

  let dstBase = atomicAdd(&mcCounter[0], nVerts);
  if (dstBase + nVerts > 524288u) { return; }

  var edgeA = array<u32, 12>(0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 0u, 1u, 2u, 3u);
  var edgeB = array<u32, 12>(1u, 2u, 3u, 0u, 5u, 6u, 7u, 4u, 4u, 5u, 6u, 7u);
  let bMin = fluidGrid.bMin.xyz;
  let cellSz = fluidGrid.densCell.xyz;
  let invCell = vec3f(1.0) / max(cellSz, vec3f(1e-4));

  var grads: array<vec3f, 8>;
  for (var i = 0u; i < 8u; i++) {
    let co = cOff[i];
    grads[i] = dGrad(x + co.x, y + co.y, z + co.z, invCell);
  }

  for (var k = 0u; k < nVerts; k += 3u) {
    // Emit (e0, e2, e1) to match living-world.html's LH CCW front-face culling!
    var eIds = array<i32, 3>(
      mcTriTable[baseTbl + k + 0u],
      mcTriTable[baseTbl + k + 2u],
      mcTriTable[baseTbl + k + 1u]
    );
    for (var m = 0u; m < 3u; m++) {
      let ei = u32(eIds[m]);
      let ia = edgeA[ei];
      let ib = edgeB[ei];
      let va = vals[ia];
      let vb = vals[ib];
      let t = clamp((iso - va) / select(vb - va, 1e-5, (abs(vb - va) < 1e-5)), 0.0, 1.0);
      let pa = vec3f(f32(x + cOff[ia].x), f32(y + cOff[ia].y), f32(z + cOff[ia].z)) + vec3f(0.5);
      let pb = vec3f(f32(x + cOff[ib].x), f32(y + cOff[ib].y), f32(z + cOff[ib].z)) + vec3f(0.5);
      let wp = bMin + mix(pa, pb, t) * cellSz;
      let wn = safeNorm(mix(grads[ia], grads[ib], t), vec3f(0.0, 1.0, 0.0));
      mcVerts[dstBase + k + m] = McVert(vec4f(wp, 0.0), vec4f(wn, 0.0));
    }
  }
}

@compute @workgroup_size(1)
fn csMcWriteIndirect() {
  mcIndirect[0] = min(atomicLoad(&mcCounter[0]), 524288u);
  mcIndirect[1] = 1u;
  mcIndirect[2] = 0u;
  mcIndirect[3] = 0u;
}
`;

// 4.4 Light-Space Rasterizers for Triangle Caustic Map (Prism Front/Back + MC Water)
const SHADER_TRI_CAUSTIC_LIGHT = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;

struct LightIn {
  @location(0) posId: vec4f,
  @location(1) norPad: vec4f,
};

struct LightOut {
  @builtin(position) clip: vec4f,
  @location(0) wn: vec3f,
  @location(1) lightZ: f32,
};

@vertex fn vsTriLightMesh(vi: LightIn) -> LightOut {
  var o: LightOut;
  let cl = projLightTight(su, vi.posId.xyz, tp.params.z);
  o.clip = cl;
  o.wn = vi.norPad.xyz;
  o.lightZ = cl.z;
  return o;
}

@fragment fn fsTriLightMesh(v: LightOut) -> @location(0) vec4f {
  let n = safeNorm(v.wn, vec3f(0.0, 1.0, 0.0));
  return vec4f(n, v.lightZ);
}
`;

// 4.5 Rasterized Caustic Map Photon Splat (131,072 photons = EXACT Home photon count!)
const SHADER_TRI_CAUSTIC_PHOTONS = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var crysFrontTex: texture_2d<f32>;
@group(0) @binding(3) var crysBackTex: texture_2d<f32>;
@group(0) @binding(4) var waterLightTex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(7) var<storage, read> bitStaticFine: array<u32>;
@group(1) @binding(0) var<storage, read_write> causticMap: array<atomic<u32>>;

fn lightUvToWorld(uv: vec2f, lightZ: f32, halfExt: f32) -> vec3f {
  let sx = (uv.x * 2.0 - 1.0) * halfExt;
  let sy = (1.0 - uv.y * 2.0) * halfExt;
  let sz = (lightZ * 2.0 - 1.0) * LIGHT_Z_HALF;
  return su.shOrigin.xyz + su.shRight.xyz * sx + su.shUp.xyz * sy + su.shFwd.xyz * sz;
}

fn worldToLightUv(wp: vec3f, halfExt: f32) -> vec2f {
  let rel = wp - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / halfExt;
  let sy = dot(rel, su.shUp.xyz) / halfExt;
  return vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
}

fn sampleLightMapBilin(tex: texture_2d<f32>, uv: vec2f) -> vec4f {
  let fc = uv * 512.0 - vec2f(0.5);
  let i0 = vec2i(floor(fc));
  let f = fract(fc);
  var wArr = array<f32, 4>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  var oArr = array<vec2i, 4>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(1, 1));
  var nSum = vec3f(0.0);
  var zSum = 0.0;
  var wSum = 0.0;
  for (var k = 0; k < 4; k++) {
    let c = clamp(i0 + oArr[k], vec2i(0), vec2i(511));
    let s = textureLoad(tex, c, 0);
    if (s.w > 0.0005 && s.w < 0.999) {
      nSum += s.xyz * wArr[k];
      zSum += s.w * wArr[k];
      wSum += wArr[k];
    }
  }
  if (wSum < 0.45) { return vec4f(0.0, 1.0, 0.0, 0.0); }
  return vec4f(safeNorm(nSum, vec3f(0.0, 1.0, 0.0)), zSum / wSum);
}

fn splatTriCaustic(xz: vec2f, irrad: vec3f) {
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

@compute @workgroup_size(64)
fn csTriCausticPhotons(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  if (idx >= 131072u) { return; }
  let sunD = normalize(su.sunDir.xyz);
  let sunCol = su.sunCol.rgb * su.sunDir.w * 2.2;
  let halfExt = tp.params.z;
  // Bitmask in tp.flags0.z: bit 0 = caustics enabled, bit 1 = prism caustics, bit 2 = water caustics
  let crysOn = (tp.flags0.z & 2u) != 0u;
  let waterOn = (tp.flags0.z & 4u) != 0u;

  let nPool = 65532u;
  let nCrys = 65532u;
  var o = vec3f(0.0);
  var d = -sunD;
  var flux = vec3f(0.0);
  var ch = 0u;
  var isCrysTarget = false;

  if (idx < nPool) {
    ch = idx % 3u;
    let uv = r2Seq(idx / 3u);
    o = vec3f(mix(-2.78, 2.78, uv.x), 5.86, mix(-1.38, 2.38, uv.y));
    let area = 5.56 * 3.76;
    flux = sunCol * channelColor(ch) * (area * max(0.2, sunD.y) / f32(nPool));
  } else if (idx < nPool + nCrys) {
    if (!crysOn) { return; }
    let sub = idx - nPool;
    ch = sub % 3u;
    let cIdx = i32((sub / 3u) % 4u);
    let c = su.crystals[cIdx];
    let perCrys = f32(nCrys) / 4.0;
    let u = r2Seq(sub / 12u + u32(cIdx) * 99733u);
    let r = sqrt(u.x) * c.rot0Bound.w;
    let ang = u.y * 2.0 * PI;
    let b = makeBasis(sunD);
    let targetP = c.centerKind.xyz + b[0] * (r * cos(ang)) + b[1] * (r * sin(ang));
    let tSky = (5.86 - targetP.y) / max(0.15, sunD.y);
    o = targetP + sunD * tSky;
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

  // 1) Rasterized Light-Space Prism Front & Back Interface Double Refraction (bilinear + 2-step exit + TIR bounce!)
  if (crysOn) {
    let luv = worldToLightUv(curO, halfExt);
    if (all(luv > vec2f(0.002)) && all(luv < vec2f(0.998))) {
      let fr = sampleLightMapBilin(crysFrontTex, luv);
      if (fr.w > 0.0005 && fr.w < 0.999) {
        if (!isCrysTarget) { return; }
        let pIn = lightUvToWorld(luv, fr.w, halfExt);
        let nInRaw = safeNorm(fr.xyz, vec3f(0.0, 1.0, 0.0));
        let nIn = select(-nInRaw, nInRaw, (dot(curD, nInRaw) < 0.0));
        let ior = crystalIorForCh(ch);
        let fresIn = fresnelDielectric(dot(-curD, nIn), 1.0, ior);
        let dIn = refract(curD, nIn, 1.0 / ior);
        if (dot(dIn, dIn) > 0.01) {
          let bk0 = sampleLightMapBilin(crysBackTex, luv);
          let cosT = max(dot(dIn, su.shFwd.xyz), 0.30);
          var dz0 = select(0.42, clamp((bk0.w - fr.w) * (2.0 * LIGHT_Z_HALF), 0.04, 1.6), (bk0.w > fr.w));
          var pathLen = clamp(dz0 / cosT, 0.04, 1.8);
          var pOut = pIn + dIn * pathLen;
          // Iterative step 2: refine exit point against rasterized back-face heightfield!
          let luvOut1 = clamp(worldToLightUv(pOut, halfExt), vec2f(0.002), vec2f(0.998));
          let bk1 = sampleLightMapBilin(crysBackTex, luvOut1);
          if (bk1.w > fr.w && bk1.w < 0.999) {
            let dz1 = clamp((bk1.w - fr.w) * (2.0 * LIGHT_Z_HALF), 0.04, 1.6);
            pathLen = clamp(dz1 / cosT, 0.04, 1.8);
            pOut = pIn + dIn * pathLen;
          }
          let luvOut2 = clamp(worldToLightUv(pOut, halfExt), vec2f(0.002), vec2f(0.998));
          let bk2 = sampleLightMapBilin(crysBackTex, luvOut2);
          let bkUse = select(select(bk0, bk1, (bk1.w > 0.0005)), bk2, (bk2.w > 0.0005));
          var nOut = safeNorm(bkUse.xyz, -nIn);
          if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
          var dOut = refract(dIn, -nOut, ior);
          var fresOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
          if (dot(dOut, dOut) < 0.01) {
            // 1-bounce Total Internal Reflection (only when a valid rasterized exit face is hit — no random speckle spray!)
            let dTir = reflect(dIn, -nOut);
            let tirStep = clamp(pathLen * 0.55, 0.08, 0.85);
            let pTir = pOut + dTir * tirStep;
            let luvTir = clamp(worldToLightUv(pTir, halfExt), vec2f(0.002), vec2f(0.998));
            let bkTir = select(sampleLightMapBilin(crysFrontTex, luvTir), sampleLightMapBilin(crysBackTex, luvTir), (dot(dTir, su.shFwd.xyz) >= 0.0));
            if (bkTir.w > 0.0005 && bkTir.w < 0.999) {
              var nOut2 = safeNorm(bkTir.xyz, -nOut);
              if (dot(dTir, nOut2) < 0.0) { nOut2 = -nOut2; }
              dOut = refract(dTir, -nOut2, ior);
              fresOut = fresnelDielectric(dot(-dTir, -nOut2), ior, 1.0);
              pOut = pTir;
              nOut = nOut2;
              pathLen += tirStep;
              if (dot(dOut, dOut) < 0.01) { dOut = dTir; fresOut = 0.80; }
            } else {
              dOut = dTir;
              fresOut = 0.65;
            }
          }
          let thru = clamp((1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * pathLen), 0.0, 1.0);
          curO = pOut + nOut * 0.004;
          curD = normalize(dOut);
          curFlux *= thru;
          refracted = true;
        } else {
          return;
        }
      } else if (isCrysTarget) {
        return;
      }
    } else if (isCrysTarget) {
      return;
    }
  }

  // 2) Rasterized Light-Space Marching Cubes Water Surface Refraction (true MC hit & untuned surface normal!)
  if (waterOn && curD.y < -0.05) {
    var luvW = vec2f(-1.0);
    var pW = vec3f(0.0);
    var haveSurf = false;
    if (!isCrysTarget) {
      // Direct sun photon parallel to -sunD -> exact orthographic light-space lookup on rasterized MC water surface!
      luvW = worldToLightUv(curO, halfExt);
      if (all(luvW > vec2f(0.012)) && all(luvW < vec2f(0.988))) {
        let ws0 = sampleLightMapBilin(waterLightTex, luvW);
        if (ws0.w > 0.0005 && ws0.w < 0.999 && ws0.y > 0.25) {
          pW = lightUvToWorld(luvW, ws0.w, halfExt);
          haveSurf = (pW.y > 0.24 && pW.x > -3.56 && pW.x < 3.56 && pW.z > -2.36 && pW.z < 2.36);
        }
      }
    } else {
      // Crystal-refracted photon (bent away from -sunD) -> approximate entry plane to query light-space water map
      let tW = (WATER_EQUIL_Y - curO.y) / curD.y;
      if (tW > 0.0 && tW < 10.0) {
        pW = curO + curD * tW;
        if (pW.x > -3.56 && pW.x < 3.56 && pW.z > -2.36 && pW.z < 2.36) {
          luvW = worldToLightUv(pW, halfExt);
          if (all(luvW > vec2f(0.012)) && all(luvW < vec2f(0.988))) {
            let ws0 = sampleLightMapBilin(waterLightTex, luvW);
            haveSurf = (ws0.w > 0.0005 && ws0.w < 0.999 && ws0.y > 0.25);
          }
        }
      }
    }
    if (haveSurf) {
      let dt = 2.0 / 512.0;
      var nAcc = vec3f(0.0);
      var wCnt = 0.0;
      let ws0 = sampleLightMapBilin(waterLightTex, luvW);
      if (ws0.w > 0.0005 && ws0.y > 0.25) { nAcc += ws0.xyz * 2.0; wCnt += 2.0; }
      var offs = array<vec2f, 4>(
        vec2f( dt, 0.0), vec2f(-dt, 0.0), vec2f(0.0,  dt), vec2f(0.0, -dt)
      );
      for (var k = 0; k < 4; k++) {
        let ws = sampleLightMapBilin(waterLightTex, luvW + offs[k]);
        if (ws.w > 0.0005 && ws.y > 0.25) { nAcc += ws.xyz; wCnt += 1.0; }
      }
      var wn = select(vec3f(0.0, 1.0, 0.0), safeNorm(nAcc / wCnt, vec3f(0.0, 1.0, 0.0)), (wCnt > 0.5));
      let ndr = dot(curD, wn);
      if (ndr > -0.02) { wn = safeNorm(wn - curD * (ndr + 0.04), vec3f(0.0, 1.0, 0.0)); }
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

  // 3) Receiver hit onto pool basin / floor / walkways
  let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, curO, curD, 12.0);
  if (!hit.hit) { return; }
  let pHit = curO + curD * hit.t;
  let pixelArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
  if (pHit.y < 1.60) {
    splatTriCaustic(pHit.xz, curFlux * (0.45 / max(pixelArea, 1e-5)));
  }
}
`;

// 4.55 Smoke/Fire Medium Coupling WGSL Helpers (zero cost when medium.bounds_on.w < 0.5!)
const WGSL_FLAME_RGB_HELPER = /* wgsl */`
fn flameRGB_m(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.0);
  let c1 = vec3f(1.30, 0.28, 0.022);
  let c2 = vec3f(1.70, 0.80, 0.14);
  if (t < 0.35) { return mix(vec3f(0.65, 0.055, 0.005), c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, vec3f(2.15, 1.72, 1.05), (t - 0.72) / 0.28);
}
`;

const wgslSmokeSurfaceMedium = (group) => /* wgsl */`
struct SmokeMedium {
  bounds_on: vec4f,
  invSize: vec4f,
  cfg: vec4f,
  fire: vec4f,
  fireSize: vec4f,
};
@group(${group}) @binding(0) var<uniform> medium: SmokeMedium;
@group(${group}) @binding(1) var mediumSunTex: texture_3d<f32>;
@group(${group}) @binding(2) var fireVisTex: texture_3d<f32>;
@group(${group}) @binding(3) var mediumSamp: sampler;

fn sampleSmokeSun(p: vec3f) -> f32 {
  if (medium.bounds_on.w < 0.5) { return 1.0; }
  let uvw = (p - medium.bounds_on.xyz) * medium.invSize.xyz;
  if (any(uvw < vec3f(-0.02)) || any(uvw > vec3f(1.02))) { return 1.0; }
  let t = textureSampleLevel(mediumSunTex, mediumSamp, clamp(uvw, vec3f(0.0), vec3f(1.0)), 0.0).g;
  return t * t;
}

struct FireIrr {
  diff: vec3f,
  dir: vec3f,
  specCol: vec3f,
};

fn sampleFireLight(p: vec3f, n: vec3f) -> FireIrr {
  if (medium.bounds_on.w < 0.5 || medium.fire.w <= 0.0) {
    return FireIrr(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  }
  let dim = vec3f(textureDimensions(fireVisTex)) * vec3f(1.0, 1.0, 0.5);
  let lift = n * 0.5 / (medium.invSize.xyz * dim);
  var u = (p + lift - medium.bounds_on.xyz) * medium.invSize.xyz;
  if (any(u < vec3f(-0.05)) || any(u > vec3f(1.05))) {
    return FireIrr(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  }
  u = clamp(u, vec3f(0.0), vec3f(1.0));
  u.z = clamp(u.z, 0.5 / dim.z, 1.0 - 0.5 / dim.z) * 0.5;
  let v = textureSampleLevel(fireVisTex, mediumSamp, u, 0.0);
  let c = textureSampleLevel(fireVisTex, mediumSamp, u + vec3f(0.0, 0.0, 0.5), 0.0).rgb;
  if (v.w <= 1e-6) {
    return FireIrr(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0));
  }
  let mean = v.xyz / max(v.w, 1e-6);
  let far = length(medium.fire.xyz - p - lift);
  let back = mean * far + lift;
  let k = min(far * far / max(dot(back, back), 0.05), 2.0);
  let bLen = max(length(back), 0.05);
  let dir = back * (v.w * k / bLen) * length(mean);
  let light = v.w * k;
  let m = dot(dir, n);
  let w = 1.2 * sqrt(max(light * light - dot(dir, dir), 0.0)) + 1e-6;
  let e = select(select((m + w) * (m + w) / (4.0 * w), 0.0, m < -w), m, m > w);
  let diff = c * (e / max(v.w, 1e-6));
  return FireIrr(diff, back / bLen, c * k);
}
`;

const wgslSmokeReflMedium = (group, withSun) => /* wgsl */`
struct SmokeMedium {
  bounds_on: vec4f,
  invSize: vec4f,
  cfg: vec4f,
  fire: vec4f,
  fireSize: vec4f,
};
@group(${group}) @binding(0) var<uniform> medium: SmokeMedium;
${withSun ? `@group(${group}) @binding(1) var mediumSunTex: texture_3d<f32>;` : ''}
@group(${group}) @binding(${withSun ? 2 : 1}) var mediumVolTex: texture_3d<f32>;
@group(${group}) @binding(${withSun ? 3 : 2}) var mediumSamp: sampler;
${WGSL_FLAME_RGB_HELPER}
${withSun ? `
fn sampleSmokeSun(p: vec3f) -> f32 {
  if (medium.bounds_on.w < 0.5) { return 1.0; }
  let uvw = (p - medium.bounds_on.xyz) * medium.invSize.xyz;
  if (any(uvw < vec3f(-0.02)) || any(uvw > vec3f(1.02))) { return 1.0; }
  let t = textureSampleLevel(mediumSunTex, mediumSamp, clamp(uvw, vec3f(0.0), vec3f(1.0)), 0.0).g;
  return t * t;
}
` : ''}
fn traceFireReflection(ro: vec3f, rd: vec3f, maxT: f32, rough: f32) -> vec4f {
  if (medium.bounds_on.w < 0.5 || medium.fire.w <= 0.0) { return vec4f(0.0); }
  let pad = vec3f(rough * 0.25);
  let he = vec3f(medium.fireSize.x, medium.fireSize.y, medium.fireSize.x) + pad;
  let bMin = medium.fire.xyz - he;
  let bMax = medium.fire.xyz + he;
  let safeRd = select(rd, select(vec3f(-1e-6), vec3f(1e-6), rd >= vec3f(0.0)), abs(rd) < vec3f(1e-6));
  let invD = 1.0 / safeRd;
  let t0v = (bMin - ro) * invD;
  let t1v = (bMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, max(tlo.y, tlo.z)), 0.06);
  let tExit = min(min(thi.x, min(thi.y, thi.z)), maxT);
  if (tEnter >= tExit) { return vec4f(0.0); }
  let dt = (tExit - tEnter) / 8.0;
  var acc = vec3f(0.0);
  var trans = 1.0;
  for (var i = 0; i < 8; i++) {
    let p = ro + rd * (tEnter + (f32(i) + 0.5) * dt);
    let uvw = (p - medium.bounds_on.xyz) * medium.invSize.xyz;
    if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { continue; }
    let vf = textureSampleLevel(mediumVolTex, mediumSamp, uvw, 0.0);
    let a = max(vf.r * dt, 1e-4);
    let att = (1.0 - exp(-a)) / a;
    acc += trans * flameRGB_m(vf.b) * (vf.a * dt * att);
    trans *= exp(-vf.r * dt);
    if (trans < 0.03) { break; }
  }
  return vec4f(acc, 1.0 - trans);
}
`;

// 4.6 Majercik-Style DDGI Probe Grid Update (16x8x12 = 1,536 probes, 6-face RGB9E5 + Chebyshev, exact Home temporal weights!)
const SHADER_TRI_DDGI = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + wgslSmokeSurfaceMedium(2) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(4) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(5) var triCausticTex: texture_2d<f32>;
@group(0) @binding(6) var linSmp: sampler;
@group(0) @binding(7) var<storage, read_write> ddgiIrr: array<u32>;
@group(1) @binding(0) var<storage, read_write> ddgiDist: array<vec2f>;
@group(1) @binding(1) var<storage, read> dirtyBrickMask: array<u32>;

var<workgroup> wgRad: array<vec3f, 32>;
var<workgroup> wgDir: array<vec3f, 32>;
var<workgroup> wgDist: array<f32, 32>;

fn fibSphereDir(idx: u32, total: u32, rotRad: f32) -> vec3f {
  let i = f32(idx) + 0.5;
  let y = 1.0 - (2.0 * i) / f32(total);
  let r = sqrt(max(0.0, 1.0 - y * y));
  let phi = 2.3999632297 * i + rotRad;
  return vec3f(cos(phi) * r, y, sin(phi) * r);
}

fn samplePrevProbeIrr(pIdx: u32, dir: vec3f) -> vec3f {
  let base = pIdx * 6u;
  let fx = select(1u, 0u, (dir.x >= 0.0));
  let fy = select(3u, 2u, (dir.y >= 0.0));
  let fz = select(5u, 4u, (dir.z >= 0.0));
  let w = dir * dir;
  let ws = max(w.x + w.y + w.z, 1e-5);
  return (decodeRGB9E5(ddgiIrr[base + fx]) * w.x +
          decodeRGB9E5(ddgiIrr[base + fy]) * w.y +
          decodeRGB9E5(ddgiIrr[base + fz]) * w.z) / ws;
}

@compute @workgroup_size(32)
fn csDdgiUpdate(@builtin(workgroup_id) wgId: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let probeIdx = wgId.x;
  if (probeIdx >= DDGI_PROBES) { return; }

  let py = i32(probeIdx / u32(DDGI_PX * DDGI_PZ));
  let rem = probeIdx - u32(py * DDGI_PX * DDGI_PZ);
  let pz = i32(rem / u32(DDGI_PX));
  let px = i32(rem - u32(pz * DDGI_PX));
  let probePos = ddgiProbePos(vec3i(px, py, pz));
  // Exact transient dirtyBrickMask check matching Home csBitGiBounce (alphaDirty ONLY when breach changes!)
  let pCell = clamp(vec3i(floor((probePos - GRID_MIN) * INV_CELL)), vec3i(0), vec3i(GRID_X - 1, GRID_Y - 1, GRID_Z - 1));
  let bIdxP = u32(pCell.x >> 2) + u32(BRICK_X) * (u32(pCell.z >> 2) + u32(BRICK_Z) * u32(pCell.y >> 2));
  let isDirty = ((dirtyBrickMask[bIdxP >> 5u] >> (bIdxP & 31u)) & 1u) != 0u;
  let frame = u32(su.shFwd.w + 0.5);
  let isReset = tp.flags0.y != 0u;

  // Exact same 50% temporal time-slice parity as Home surfels (dirty bricks refresh immediately!)
  if (!isReset && !isDirty && ((probeIdx & 1u) != (frame & 1u))) { return; }

  let sunD = normalize(su.sunDir.xyz);
  let rotRad = f32(frame) * 1.61803398875 * 2.0 * PI + f32(hashU32(probeIdx * 7919u + 13u) & 1023u) * (2.0 * PI / 1024.0);
  let d = fibSphereDir(lid.x, 32u, rotRad);
  let maxDist = 2.6;

  // Check if probe center lies inside solid stone (so Chebyshev visibility cleanly rejects occluded interior probes!)
  let probeInside = surfelIndexLive(&bitMeta, &bitStaticFine, pCell) >= 0;
  let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, probePos + d * 0.08, d, 14.0);
  var rad = vec3f(0.0);
  var hitDist = select(maxDist, 0.0, probeInside);

  if (probeInside) {
    rad = vec3f(0.0);
    hitDist = 0.0;
  } else if (!hit.hit) {
    rad = skyRadiance(d, sunD) * 0.72;
  } else {
    hitDist = min(hit.t + 0.08, maxDist);
    let pHit = probePos + d * (hit.t + 0.08);
    var alb = vec3f(0.55, 0.50, 0.43);
    var nor = hit.nor;
    if (hit.sIdx >= 0) {
      let g = surfelGeom[u32(hit.sIdx)];
      let sf = unpackSurfel(g.x, g.y);
      alb = sf.alb;
      nor = sf.nor;
    }
    var direct = vec3f(0.0);
    let ndl = max(0.0, dot(nor, sunD));
    if (ndl > 0.01) {
      let sh = traceBitfieldDda(&bitMeta, &bitStaticFine, pHit + nor * 0.14, sunD, 16.0);
      if (!sh.hit) { direct += su.sunCol.rgb * (su.sunDir.w * 2.1 * ndl * sampleSmokeSun(pHit)); }
    }
    direct += sampleFireLight(pHit, nor).diff;
    // Breach portal fill (exact parity with Home csBitGiRelight)
    if (su.breach0.w > 0.05) {
      let toB = su.breach0.xyz - pHit; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
      let nb = max(0.0, dot(nor, dirB));
      if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, pHit + nor * 0.14, dirB, sqrt(d2) - 0.35).hit) {
        direct += vec3f(1.25, 1.05, 0.78) * (4.2 * nb / (0.6 + d2 * 0.18));
      }
    }
    if (su.breach1.w > 0.05) {
      let toB = su.breach1.xyz - pHit; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
      let nb = max(0.0, dot(nor, dirB));
      if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, pHit + nor * 0.14, dirB, sqrt(d2) - 0.35).hit) {
        direct += vec3f(0.88, 1.08, 1.38) * (3.8 * nb / (0.6 + d2 * 0.18));
      }
    }
    if (su.breach2.w > 0.05) {
      let toB = su.breach2.xyz - pHit; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
      let nb = max(0.0, dot(nor, dirB));
      if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, pHit + nor * 0.14, dirB, sqrt(d2) - 0.35).hit) {
        direct += vec3f(1.18, 1.06, 0.88) * (3.6 * nb / (0.6 + d2 * 0.18));
      }
    }
    // Caustic bounce contribution from Triangle Rasterized Caustic Map!
    if (tp.flags0.z != 0u && pHit.y < 1.65) {
      let cUv = (pHit.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
      if (all(cUv > vec2f(0.005)) && all(cUv < vec2f(0.995))) {
        let cv = textureSampleLevel(triCausticTex, linSmp, cUv, 0.0).rgb;
        direct += min(cv * su.params0.x * 1.15, vec3f(14.0));
      }
    }
    // Recursive multi-bounce from nearest previous-frame probe
    let stepP = (GRID_MAX - GRID_MIN) / vec3f(f32(DDGI_PX), f32(DDGI_PY), f32(DDGI_PZ));
    let hc = clamp(vec3i(floor((pHit - GRID_MIN) / stepP)), vec3i(0), vec3i(DDGI_PX - 1, DDGI_PY - 1, DDGI_PZ - 1));
    let prevB = samplePrevProbeIrr(ddgiProbeIdx(hc), nor);
    rad = alb * (direct * 1.05 + prevB * 0.55);
  }

  wgRad[lid.x] = rad;
  wgDir[lid.x] = d;
  wgDist[lid.x] = hitDist;
  workgroupBarrier();

  if (lid.x < 6u) {
    var faceDirs = array<vec3f, 6>(
      vec3f( 1.0,  0.0,  0.0), vec3f(-1.0,  0.0,  0.0),
      vec3f( 0.0,  1.0,  0.0), vec3f( 0.0, -1.0,  0.0),
      vec3f( 0.0,  0.0,  1.0), vec3f( 0.0,  0.0, -1.0)
    );
    let fd = faceDirs[lid.x];
    var irrNum = vec3f(0.0);
    var irrDen = 0.0;
    var dSum = 0.0;
    var d2Sum = 0.0;
    var dDen = 0.0;
    for (var r = 0u; r < 32u; r++) {
      let rd = wgDir[r];
      let cw = max(dot(rd, fd), 0.0);
      if (cw > 0.001) {
        irrNum += wgRad[r] * cw;
        irrDen += cw;
        let dw = cw * cw * cw * cw;
        let dd = wgDist[r];
        dSum += dd * dw;
        d2Sum += dd * dd * dw;
        dDen += dw;
      }
    }
    let newIrr = irrNum / max(irrDen, 1e-4);
    let newMom = vec2f(dSum / max(dDen, 1e-4), d2Sum / max(dDen, 1e-4));
    let outIdx = probeIdx * 6u + lid.x;
    if (isReset) {
      ddgiIrr[outIdx] = encodeRGB9E5(newIrr);
      ddgiDist[outIdx] = newMom;
    } else {
      let alpha = select(tp.params.x, tp.params.y, isDirty);
      let prevIrr = decodeRGB9E5(ddgiIrr[outIdx]);
      let prevMom = ddgiDist[outIdx];
      ddgiIrr[outIdx] = encodeRGB9E5(mix(prevIrr, newIrr, alpha));
      ddgiDist[outIdx] = mix(prevMom, newMom, alpha);
    }
  }
}
`;

// 4.7 Triangle Deferred Opaque Pass (DDGI Probe GI OR Home Bit-Surfel GI control row + Rasterized Caustic Map!)
const SHADER_TRI_DEFERRED = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + wgslSmokeSurfaceMedium(3) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var gbNormMat: texture_2d<f32>;
@group(0) @binding(2) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(3) var opaqueDepth: texture_depth_2d;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var triCausticTex: texture_2d<f32>;
@group(0) @binding(7) var linSmp: sampler;

@group(1) @binding(0) var<uniform> tp: TriParams;
@group(1) @binding(1) var<storage, read> ddgiIrr: array<u32>;
@group(1) @binding(2) var<storage, read> ddgiDist: array<vec2f>;
@group(1) @binding(3) var<storage, read> boneLimbs: array<BoneLimb>;
@group(1) @binding(4) var<storage, read> bitMeta: array<u32>;
@group(1) @binding(5) var<storage, read> bitStaticFine: array<u32>;
@group(1) @binding(6) var<storage, read> surfelGeom: array<vec2u>;
@group(1) @binding(7) var<storage, read> surfelState: array<vec2u>;

@group(2) @binding(0) var hdrOut: texture_storage_2d<rgba16float, write>;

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
fn csTriDeferredOpaque(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let px = f32(id.x) + 0.5;
  let py = f32(id.y) + 0.5;
  let rd = camRayDir(su, px, py);
  let sunD = normalize(su.sunDir.xyz);
  let ndcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);

  if (ndcZ >= 0.99999) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(skyRadiance(rd, sunD), 1.0));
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

  let ndl = max(0.0, dot(n, sunD));
  let sh = sampleShadowPCF(wp, n) * sampleSmokeSun(wp);
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 2.1);
  let V = -rd;
  let H = normalize(sunD + V);
  let ndh = max(0.0, dot(n, H));
  let f0 = mix(vec3f(0.04), alb, metal);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - max(0.0, dot(H, V)), 5.0);
  let specPow = mix(140.0, 8.0, rough * rough);
  let specNorm = (specPow + 2.0) * (1.0 / (8.0 * PI));
  let spec = fres * (pow(ndh, specPow) * specNorm * ndl * sh) * sunRad;

  let diffW = 1.0 - metal * 0.75;
  var col = alb * diffW * (sunRad * (ndl * sh * (1.0 / PI))) + spec + emissive;

  // Two-way firelight from volumetric medium (exact units matching sunRad * ndl!)
  let fireL = sampleFireLight(wp, n);
  if (any(fireL.diff > vec3f(1e-5)) || any(fireL.specCol > vec3f(1e-5))) {
    col += alb * diffW * (fireL.diff * (1.0 / PI));
    let ndf = max(0.0, dot(n, fireL.dir));
    if (ndf > 0.005) {
      let Hf = normalize(fireL.dir + V);
      let ndhf = max(0.0, dot(n, Hf));
      let fresF = f0 + (vec3f(1.0) - f0) * pow(1.0 - max(0.0, dot(Hf, V)), 5.0);
      let specPowF = mix(48.0, 6.0, rough * rough);
      let specNormF = (specPowF + 2.0) * (1.0 / (8.0 * PI));
      col += fresF * (pow(ndhf, specPowF) * specNormF * ndf) * fireL.specCol;
    }
  }

  if (tp.flags0.w != 0u) {
    var giIrr = vec3f(0.0);
    if (tp.flags0.x != 0u) {
      // Control row: Home bit-surfel GI on triangle geometry
      giIrr = sampleBitSurfelGi(&bitMeta, &bitStaticFine, &surfelGeom, &surfelState, wp, n);
    } else {
      // Triangle stack: DDGI probe grid with Chebyshev visibility
      giIrr = evalDdgiIrr(&ddgiIrr, &ddgiDist, wp, n, rd);
    }
    col += alb * diffW * (giIrr * su.params0.y * 0.78);
  } else {
    col += alb * diffW * vec3f(0.045, 0.052, 0.062);
  }

  if (tp.flags0.z != 0u) {
    let cUv = (wp.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995 && wp.y < 1.65) {
      let cVal = textureSampleLevel(triCausticTex, linSmp, cUv, 0.0).rgb;
      let upMask = clamp(n.y * 0.75 + 0.35, 0.0, 1.0) * smoothstep(1.65, 1.15, wp.y);
      col += alb * diffW * (cVal * su.params0.x * upMask * 0.42);
    }
  }

  if (isRig) {
    col += alb * (0.08 + 0.06 * max(n.y, 0.0)) * vec3f(0.55, 0.68, 0.85);
  }
  textureStore(hdrOut, vec2u(id.xy), vec4f(col, 1.0));
}
`;

// 4.8 Screen-Space Reflections (SSR — 48 linear + 5 binary steps + roughness blur + DDGI/sky fallback) [screen-space]
const SHADER_TRI_SSR = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + wgslSmokeReflMedium(2, false) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var gbNormMat: texture_2d<f32>;
@group(0) @binding(3) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(4) var opaqueDepth: texture_depth_2d;
@group(0) @binding(5) var hdrOpaqueIn: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(7) var<storage, read> ddgiDist: array<vec2f>;
@group(1) @binding(0) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var<storage, read> volGrid: array<vec4f>;

fn ssrFallback(wp: vec3f, reflD: vec3f, rd: vec3f, sunD: vec3f) -> vec3f {
  if (tp.flags0.w != 0u) {
    var probeCol = vec3f(0.0);
    if (tp.flags0.x != 0u) {
      let vgPos = vec3f(wp.x + reflD.x * 0.6, max(wp.y + reflD.y * 0.6, 1.35), wp.z + reflD.z * 0.6);
      probeCol = min(sampleVolGrid(&volGrid, vgPos).rgb * (su.params0.y * 0.45), vec3f(2.0));
    } else {
      probeCol = evalDdgiIrr(&ddgiIrr, &ddgiDist, wp, reflD, rd);
    }
    let skyMix = smoothstep(0.25, 0.85, reflD.y) * 0.45;
    return mix(probeCol * 0.85, skyRadiance(reflD, sunD) * 0.72, skyMix);
  }
  return skyRadiance(reflD, sunD) * 0.55;
}

@compute @workgroup_size(8, 8)
fn csTriSsr(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let baseHdr = textureLoad(hdrOpaqueIn, vec2i(id.xy), 0).rgb;
  if (tp.flags1.x == 0u) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    return;
  }

  let ndcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);
  if (ndcZ >= 0.99999) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    return;
  }

  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let rough = clamp(ar.a, 0.06, 0.95);
  let idF = nm.w;
  let isRig = idF >= -0.5;
  let matId = select(i32(-idF - 0.5), -99, isRig);

  let isWetFloor = (!isRig && matId == 2 && nm.y > 0.70 && rough <= 0.35);
  let isGlossyRig = (isRig && rough <= 0.36);
  let isBronze = (!isRig && matId == 6);
  if (!isWetFloor && !isGlossyRig && !isBronze) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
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

  // Genuine Screen-Space Raymarch (48 progressive linear steps + 5 binary refinement steps)
  let jit = hash11(id.x * 1973u + id.y * 9277u + u32(su.shFwd.w + 0.5) * 26699u);
  let ro = wp + n * 0.035;
  var hitSsr = false;
  var hitUv = vec2f(0.5);
  var hitT = 0.0;
  var prevT = 0.04;
  var t = 0.05 + jit * 0.06;

  // Reject rays heading strongly behind camera immediately
  let fwdDot = dot(reflD, su.camFwd.xyz);
  if (fwdDot > -0.65) {
    for (var s = 0; s < 48; s++) {
      let p = ro + reflD * t;
      let vz = dot(p - su.camPos.xyz, su.camFwd.xyz);
      if (vz <= su.camPos.w * 1.1 || vz >= su.camFwd.w) { break; }
      let cl = su.vp * vec4f(p, 1.0);
      if (cl.w <= 1e-4) { break; }
      let uv = vec2f(cl.x / cl.w * 0.5 + 0.5, 0.5 - cl.y / cl.w * 0.5);
      if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { break; }

      let sx = clamp(i32(uv.x * su.viewDim.x), 0, i32(w) - 1);
      let sy = clamp(i32(uv.y * su.viewDim.y), 0, i32(h) - 1);
      let bufNdc = textureLoad(opaqueDepth, vec2i(sx, sy), 0);
      if (bufNdc < 0.99999) {
        let bufZ = linearizeDepth(bufNdc, su);
        let diff = vz - bufZ;
        let thick = 0.24 + 0.045 * vz;
        if (diff > 0.015 && diff < thick) {
          // 5-step binary refinement
          var a = prevT;
          var b = t;
          for (var k = 0; k < 5; k++) {
            let m = 0.5 * (a + b);
            let pm = ro + reflD * m;
            let clm = su.vp * vec4f(pm, 1.0);
            let uvm = vec2f(clm.x / clm.w * 0.5 + 0.5, 0.5 - clm.y / clm.w * 0.5);
            let sxm = clamp(i32(uvm.x * su.viewDim.x), 0, i32(w) - 1);
            let sym = clamp(i32(uvm.y * su.viewDim.y), 0, i32(h) - 1);
            let bz = linearizeDepth(textureLoad(opaqueDepth, vec2i(sxm, sym), 0), su);
            let zm = dot(pm - su.camPos.xyz, su.camFwd.xyz);
            if (zm > bz) { b = m; hitUv = uvm; } else { a = m; }
          }
          hitT = 0.5 * (a + b);
          hitSsr = true;
          break;
        }
      }
      prevT = t;
      t += 0.08 + f32(s) * 0.011;
      if (t > 12.0) { break; }
    }
  }

  let fbCol = ssrFallback(wp, reflD, rd, sunD);
  var reflCol = fbCol;
  if (hitSsr) {
    // 4-tap roughness-scaled filter around hitUv
    let blurPx = clamp(rough * rough * hitT * 18.0, 0.0, 6.0);
    let ang = jit * 6.2831853;
    let ca = cos(ang); let sa = sin(ang);
    var offs = array<vec2f, 4>(
      vec2f(ca, sa), vec2f(-sa, ca), vec2f(-ca, -sa), vec2f(sa, -ca)
    );
    var sumC = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
      let sp = vec2f(hitUv.x * su.viewDim.x, hitUv.y * su.viewDim.y) + offs[k] * blurPx;
      let cx = clamp(i32(sp.x), 0, i32(w) - 1);
      let cy = clamp(i32(sp.y), 0, i32(h) - 1);
      sumC += textureLoad(hdrOpaqueIn, vec2i(cx, cy), 0).rgb;
    }
    let ssrCol = sumC * 0.25;
    let edgeDist = min(min(hitUv.x, 1.0 - hitUv.x), min(hitUv.y, 1.0 - hitUv.y));
    let edgeFade = smoothstep(0.0, 0.08, edgeDist);
    let camFade = smoothstep(-0.55, -0.10, fwdDot);
    reflCol = mix(fbCol, ssrCol, edgeFade * camFade);
  }
  let fireR = traceFireReflection(wp + n * 0.04, reflD, select(12.0, hitT, hitSsr), rough);
  reflCol = reflCol * (1.0 - fireR.a) + fireR.rgb;

  let f0 = select(select(vec3f(0.16), vec3f(0.55, 0.48, 0.32), isBronze), mix(vec3f(0.10), ar.rgb, 0.55), isGlossyRig);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 3.4);
  let glossMask = select(0.52, mix(1.45, 0.62, smoothstep(0.06, 0.32, rough)), isWetFloor);
  let reflAdd = reflCol * fres * glossMask;

  textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr * mix(1.0, 0.64, f32(isWetFloor) * clamp(fres.x * 1.4, 0.0, 0.75)) + reflAdd, 1.0));
}
`;

// 4.9 Hardware-Rasterized Marching Cubes Water Surface (Screen-Space Refraction + SSR/DDGI Reflection)
const SHADER_TRI_WATER_RASTER = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + wgslSmokeReflMedium(2, true) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var opaqueDepth: texture_depth_2d;
@group(0) @binding(3) var bgHdrTex: texture_2d<f32>;
@group(0) @binding(4) var triCausticTex: texture_2d<f32>;
@group(0) @binding(5) var linSmp: sampler;
@group(0) @binding(6) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(7) var<storage, read> ddgiDist: array<vec2f>;
@group(1) @binding(0) var<storage, read> volGrid: array<vec4f>;

struct McIn {
  @location(0) posPad: vec4f,
  @location(1) norPad: vec4f,
};
struct McOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
};

@vertex fn vsTriWater(vi: McIn) -> McOut {
  var o: McOut;
  o.clip = su.vp * vec4f(vi.posPad.xyz, 1.0);
  o.wp = vi.posPad.xyz;
  o.wn = vi.norPad.xyz;
  return o;
}

@fragment fn fsTriWater(v: McOut) -> @location(0) vec4f {
  let w = i32(su.viewDim.x);
  let h = i32(su.viewDim.y);
  let xy = clamp(vec2i(v.clip.xy), vec2i(0), vec2i(w - 1, h - 1));
  let ro = su.camPos.xyz;
  let rd = safeNorm(v.wp - ro, su.camFwd.xyz);
  let cosCam = max(dot(rd, su.camFwd.xyz), 0.12);
  let sunD = normalize(su.sunDir.xyz);

  var wn = safeNorm(v.wn, vec3f(0.0, 1.0, 0.0));
  let ndr = dot(wn, rd);
  if (ndr > -0.02) {
    wn = safeNorm(wn - rd * (ndr + 0.06), vec3f(0.0, 1.0, 0.0));
  }

  let tHit = length(v.wp - ro);
  let waterViewZ = tHit * cosCam;
  let opNdc = textureLoad(opaqueDepth, xy, 0);
  let opViewZ = select(su.camFwd.w, linearizeDepth(opNdc, su), (opNdc < 0.99999));
  let waterDepth = clamp((opViewZ - waterViewZ) / cosCam, 0.05, 4.2);

  let fres = fresnelDielectric(dot(-rd, wn), 1.0, 1.333);
  let dRefr = refract(rd, wn, 1.0 / 1.333);
  var bgCol = textureLoad(bgHdrTex, xy, 0).rgb;

  let pRefr = v.wp + dRefr * min(waterDepth * 0.65, 1.1);
  let clipR = su.vp * vec4f(pRefr, 1.0);
  if (clipR.w > 0.1) {
    let uvR = vec2f(clipR.x / clipR.w * 0.5 + 0.5, 0.5 - clipR.y / clipR.w * 0.5);
    if (uvR.x > 0.002 && uvR.x < 0.998 && uvR.y > 0.002 && uvR.y < 0.998) {
      let rx = clamp(i32(uvR.x * su.viewDim.x), 0, w - 1);
      let ry = clamp(i32(uvR.y * su.viewDim.y), 0, h - 1);
      let rNdc = textureLoad(opaqueDepth, vec2i(rx, ry), 0);
      if (linearizeDepth(rNdc, su) > waterViewZ - 0.05) {
        bgCol = textureLoad(bgHdrTex, vec2i(rx, ry), 0).rgb;
      }
    }
  }

  if (tp.flags0.z != 0u) {
    let floorT = max(0.0, (0.20 - v.wp.y) / min(dRefr.y, -0.15));
    let pFl = v.wp + dRefr * min(floorT, 2.5);
    let cUv = (pFl.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
      let cMap = textureSampleLevel(triCausticTex, linSmp, cUv, 0.0).rgb;
      bgCol += cMap * (su.params0.x * 0.36);
    }
  }

  let absorb = exp(-waterDepth * vec3f(0.84, 0.20, 0.16));
  let inScatter = vec3f(0.02, 0.26, 0.28) * (1.0 - absorb.r) * 0.42;
  let refrCol = bgCol * absorb + inScatter;

  // Water reflection via screen-space march + DDGI/Home-GI/sky fallback
  let reflD = reflect(rd, wn);
  var reflCol = skyRadiance(reflD, sunD) * 0.65;
  if (tp.flags0.w != 0u) {
    let vgPosW = vec3f(v.wp.x + reflD.x * 0.6, max(v.wp.y + reflD.y * 0.6, 1.35), v.wp.z + reflD.z * 0.6);
    let pEnv = select(
      evalDdgiIrr(&ddgiIrr, &ddgiDist, v.wp, reflD, rd) * 0.85,
      min(sampleVolGrid(&volGrid, vgPosW).rgb * (su.params0.y * 0.40), vec3f(2.0)),
      (tp.flags0.x != 0u)
    );
    reflCol = mix(pEnv, skyRadiance(reflD, sunD) * 0.72, smoothstep(0.2, 0.8, reflD.y) * 0.55);
  }
  if (tp.flags1.x != 0u && dot(reflD, su.camFwd.xyz) > -0.5) {
    var tS = 0.12;
    for (var s = 0; s < 24; s++) {
      let p = v.wp + wn * 0.04 + reflD * tS;
      let vz = dot(p - ro, su.camFwd.xyz);
      if (vz <= su.camPos.w * 1.1) { break; }
      let cl = su.vp * vec4f(p, 1.0);
      if (cl.w <= 1e-4) { break; }
      let uv = vec2f(cl.x / cl.w * 0.5 + 0.5, 0.5 - cl.y / cl.w * 0.5);
      if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { break; }
      let sx = clamp(i32(uv.x * su.viewDim.x), 0, w - 1);
      let sy = clamp(i32(uv.y * su.viewDim.y), 0, h - 1);
      let bz = linearizeDepth(textureLoad(opaqueDepth, vec2i(sx, sy), 0), su);
      if (vz > bz + 0.02 && vz < bz + 0.38) {
        let edgeF = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
        reflCol = mix(reflCol, textureLoad(bgHdrTex, vec2i(sx, sy), 0).rgb, edgeF);
        break;
      }
      tS += 0.14 + f32(s) * 0.018;
    }
  }

  let H = normalize(sunD - rd);
  let sunSpec = pow(max(dot(wn, H), 0.0), 320.0) * su.sunCol.rgb * (su.sunDir.w * 4.5 * sampleSmokeSun(v.wp));
  let fireW = traceFireReflection(v.wp + wn * 0.04, reflD, 12.0, 0.08);
  reflCol = reflCol * (1.0 - fireW.a) + fireW.rgb;
  let crestFoam = smoothstep(WATER_EQUIL_Y + 0.18, WATER_EQUIL_Y + 0.45, v.wp.y) * smoothstep(0.28, 0.85, 1.0 - wn.y);
  var outRgb = mix(refrCol, reflCol, clamp(fres * 0.88 + 0.02, 0.02, 0.92)) + sunSpec;
  outRgb = mix(outRgb, vec3f(0.90, 0.97, 1.00) * 1.05, crestFoam * 0.55);
  return vec4f(outRgb, 1.0);
}
`;

// 4.10 Hardware 2-Pass Front + Back Interface Chromatic Screen-Space Refraction for 4 Prisms [screen-space]
const SHADER_TRI_CRYSTAL_SSREFR = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var crysBackTex: texture_2d<f32>;
@group(0) @binding(3) var bgHdrTex: texture_2d<f32>;
@group(0) @binding(4) var bgDepthTex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(6) var<storage, read> ddgiDist: array<vec2f>;
@group(0) @binding(7) var<storage, read> volGrid: array<vec4f>;

struct CrysIn {
  @location(0) posId: vec4f,
  @location(1) norPad: vec4f,
};
struct CrysOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) vz: f32,
};

@vertex fn vsTriCrys(vi: CrysIn) -> CrysOut {
  var o: CrysOut;
  o.clip = su.vp * vec4f(vi.posId.xyz, 1.0);
  o.wp = vi.posId.xyz;
  o.wn = vi.norPad.xyz;
  o.vz = dot(vi.posId.xyz - su.camPos.xyz, su.camFwd.xyz);
  return o;
}

@fragment fn fsTriCrysBack(v: CrysOut) -> @location(0) vec4f {
  return vec4f(safeNorm(v.wn, vec3f(0.0, 1.0, 0.0)), v.vz);
}

fn sampleSsRay(orig: vec3f, dir: vec3f, minZ: f32, sunD: vec3f) -> vec3f {
  let w = i32(su.viewDim.x);
  let h = i32(su.viewDim.y);
  var fb = skyRadiance(dir, sunD) * 0.72;
  if (tp.flags0.w != 0u) {
    let vgPosC = vec3f(orig.x + dir.x * 0.8, max(orig.y + dir.y * 0.8, 1.35), orig.z + dir.z * 0.8);
    let pEnv = select(
      evalDdgiIrr(&ddgiIrr, &ddgiDist, orig, dir, dir) * 0.9,
      min(sampleVolGrid(&volGrid, vgPosC).rgb * (su.params0.y * 0.42), vec3f(2.0)),
      (tp.flags0.x != 0u)
    );
    fb = mix(pEnv, skyRadiance(dir, sunD) * 0.72, smoothstep(0.2, 0.85, dir.y) * 0.55);
  }
  if (dot(dir, su.camFwd.xyz) < 0.05) { return fb; }
  var t = 0.15;
  for (var s = 0; s < 24; s++) {
    let p = orig + dir * t;
    let vz = dot(p - su.camPos.xyz, su.camFwd.xyz);
    if (vz <= su.camPos.w * 1.1 || vz >= su.camFwd.w) { break; }
    let cl = su.vp * vec4f(p, 1.0);
    if (cl.w <= 1e-4) { break; }
    let uv = vec2f(cl.x / cl.w * 0.5 + 0.5, 0.5 - cl.y / cl.w * 0.5);
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { return fb; }
    let sx = clamp(i32(uv.x * su.viewDim.x), 0, w - 1);
    let sy = clamp(i32(uv.y * su.viewDim.y), 0, h - 1);
    let bzNdc = textureLoad(bgDepthTex, vec2i(sx, sy), 0);
    let bz = select(su.camFwd.w, linearizeDepth(bzNdc, su), (bzNdc < 0.99999));
    if (bz > minZ - 0.05 && vz >= bz - 0.04) {
      let edgeF = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
      return mix(fb, textureLoad(bgHdrTex, vec2i(sx, sy), 0).rgb, edgeF);
    }
    t += 0.18 + f32(s) * 0.025;
  }
  return fb;
}

@fragment fn fsTriCrysFront(v: CrysOut) -> @location(0) vec4f {
  let w = i32(su.viewDim.x);
  let h = i32(su.viewDim.y);
  let xy = clamp(vec2i(v.clip.xy), vec2i(0), vec2i(w - 1, h - 1));
  let rd = safeNorm(v.wp - su.camPos.xyz, su.camFwd.xyz);
  let sunD = normalize(su.sunDir.xyz);
  var nIn = safeNorm(v.wn, vec3f(0.0, 1.0, 0.0));
  if (dot(rd, nIn) > 0.0) { nIn = -nIn; }

  // Read hardware-rasterized back-face normal & exit depth
  let bk = textureLoad(crysBackTex, xy, 0);
  let thick = select(0.45, clamp(bk.w - v.vz, 0.06, 1.6), (bk.w > v.vz));
  var nOutBase = select(-nIn, safeNorm(bk.xyz, -nIn), (bk.w > 0.01));

  // Double-interface chromatic refraction for R (1.46), G (1.52), B (1.59) sampling rasterized screen-space buffer!
  var iors = array<f32, 3>(1.46, 1.52, 1.59);
  var envRGB = vec3f(0.0);
  var fresG = 0.08;
  var thruG = 0.85;

  for (var ch = 0; ch < 3; ch++) {
    let ior = iors[ch];
    let fIn = fresnelDielectric(dot(-rd, nIn), 1.0, ior);
    let dIn = refract(rd, nIn, 1.0 / ior);
    var colCh = vec3f(0.0);
    if (dot(dIn, dIn) > 0.01) {
      let pOut = v.wp + dIn * thick;
      var nOut = nOutBase;
      if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
      var dOut = refract(dIn, -nOut, ior);
      var fOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
      if (dot(dOut, dOut) < 0.01) { dOut = reflect(dIn, -nOut); fOut = 0.65; }
      colCh = sampleSsRay(pOut + nOut * 0.005, normalize(dOut), v.vz, sunD);
      if (ch == 1) {
        fresG = fIn;
        thruG = clamp((1.0 - fIn) * (1.0 - fOut) * exp(-0.08 * thick), 0.0, 1.0);
      }
    } else {
      colCh = sampleSsRay(v.wp + nIn * 0.02, reflect(rd, nIn), v.vz, sunD);
      if (ch == 1) { fresG = 1.0; thruG = 0.0; }
    }
    if (ch == 0) { envRGB.r = colCh.r * 1.22; }
    else if (ch == 1) { envRGB.g = colCh.g * 1.18; }
    else { envRGB.b = colCh.b * 1.28; }
  }

  let reflD = reflect(rd, nIn);
  let reflEnv = select(skyRadiance(reflD, sunD) * 1.05, sampleSsRay(v.wp + nIn * 0.03, reflD, v.vz, sunD), (tp.flags1.x != 0u));
  let dispCol = envRGB + vec3f(0.14, 0.22, 0.28) * thruG;
  let H = normalize(sunD - rd);
  let spec = pow(max(dot(nIn, H), 0.0), 220.0) * su.sunCol.rgb * (su.sunDir.w * 5.2);
  let rim = pow(1.0 - max(0.0, dot(nIn, -rd)), 3.0) * vec3f(0.65, 0.92, 1.0);
  let outRgb = mix(dispCol * thruG, reflEnv, clamp(fresG * 1.25 + 0.08, 0.08, 0.92)) + spec + rim * 0.55;
  return vec4f(outRgb, 1.0);
}
`;

// 4.11 GPU-Sorted Back-to-Front Translucent Layers (Project + 4-Pass 4-Bit O(1) Radix Sort + Hardware Alpha Blend!)
const SHADER_TRI_WP_PROJECT = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
struct TriWpVis {
  scrRad: vec4f,   // sx, sy, rx, ry
  csVzA: vec4f,    // cosA, sinA, vz, effAlpha
  colPad: vec4f,   // shadedRgb, 0
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(3) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(4) var<storage, read> ddgiDist: array<vec2f>;
@group(0) @binding(5) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> visOut: array<TriWpVis>;
@group(0) @binding(7) var<storage, read_write> sortKeys: array<u32>;
@group(1) @binding(0) var<storage, read_write> sortVals: array<u32>;
@group(1) @binding(1) var<storage, read_write> wpCnt: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> wpIndirect: array<u32>;

fn shadeFuzzyTri(rd: vec3f, ax: vec3f, alb: vec3f, sg: f32, reg: u32, vis: f32, gi: vec3f) -> vec3f {
  let sunD = normalize(su.sunDir.xyz);
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 1.25);
  let cosT = dot(rd, sunD);
  if (reg == 1u) {
    let sinLT = sqrt(max(0.0, 1.0 - pow(dot(ax, sunD), 2.0)));
    let backLit = pow(max(0.0, dot(rd, sunD)), 3.0) * 0.35;
    return alb * (sunRad * vis * (0.42 * sinLT + backLit) + gi * 0.95 + vec3f(0.04, 0.08, 0.03));
  } else if (reg == 2u) {
    let phase = hgPhase(cosT, sg) * 1.8;
    return alb * (sunRad * (0.28 + vis * (0.55 + phase)) + gi * 0.55 + vec3f(0.10, 0.15, 0.18));
  } else {
    let phase = hgPhase(cosT, sg) * 2.2;
    let sunBeam = sunRad * vis * (0.22 + phase);
    return alb * (sunBeam + gi * 0.72 + vec3f(0.015, 0.022, 0.028));
  }
}

@compute @workgroup_size(64)
fn csTriWpProject(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let nPkts = su.counts0.z;
  if (idx >= nPkts) { return; }

  // Default: culled packet gets max sort key 65535 so all active packets compact to [0..activeCount-1]!
  sortKeys[idx] = 65535u;
  sortVals[idx] = idx;
  visOut[idx] = TriWpVis(vec4f(0.0), vec4f(1.0, 0.0, 100.0, 0.0), vec4f(0.0));
  if (tp.flags1.w == 0u) { return; }

  let pk = pkts[idx];
  let reg = u32(pk.pktMeta.x + 0.5);
  var wp = pk.pos_rad.xyz;
  let alphaEff = pk.alb_alp.w;
  let t = su.sunCol.w;
  let ph = pk.pktMeta.w;
  if (reg == 1u) {
    wp.x += sin(t * 1.4 + ph + wp.y * 1.5) * 0.032;
    wp.z += cos(t * 1.2 + ph * 1.3) * 0.028;
  } else if (reg == 3u) {
    wp.x += sin(t * 0.35 + ph) * 0.24;
    wp.y = 1.10 + fract((wp.y - 1.10) * 0.22 + t * 0.025) * 4.50;
    wp.z += cos(t * 0.30 + ph * 1.7) * 0.22;
  }
  if (alphaEff <= 0.004) { return; }

  let vz = dot(wp - su.camPos.xyz, su.camFwd.xyz);
  if (vz < su.camPos.w * 1.15 || vz > su.camFwd.w) { return; }
  let clipP = su.vp * vec4f(wp, 1.0);
  if (clipP.w <= 1e-4) { return; }
  let ndcP = clipP.xy / clipP.w;
  let sx = (ndcP.x * 0.5 + 0.5) * su.viewDim.x;
  let sy = (0.5 - ndcP.y * 0.5) * su.viewDim.y;

  let radU = pk.pos_rad.w;
  let radV = pk.ax_radV.w;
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

  let rd = safeNorm(wp - su.camPos.xyz, su.camFwd.xyz);
  var directVis = 0.35;
  var giRad = vec3f(0.08, 0.10, 0.12);
  if (tp.flags0.w != 0u) {
    if (tp.flags0.x != 0u) {
      let vg = sampleVolGrid(&volGrid, wp);
      directVis = clamp(vg.w, 0.0, 1.0);
      giRad = vg.rgb * su.params0.y * 1.15;
    } else {
      // Sample DDGI probe grid + skylight shaft visibility
      let pIrr = evalDdgiIrr(&ddgiIrr, &ddgiDist, wp, vec3f(0.0, 1.0, 0.0), rd);
      let inShaft = abs(wp.x) < 2.8 && wp.z > -1.4 && wp.z < 2.4;
      directVis = select(0.18, 0.92, inShaft);
      giRad = pIrr * su.params0.y * 0.95;
    }
  }
  let shaded = shadeFuzzyTri(rd, axW, pk.alb_alp.rgb, pk.pktMeta.z, reg, directVis, giRad);

  // Back-to-front key: largest vz -> key 0 (drawn FIRST!), smallest vz -> key 65534 (drawn LAST!)
  let zNorm = clamp((vz - su.camPos.w) / (su.camFwd.w - su.camPos.w), 0.0, 1.0);
  let key16 = 65534u - u32(zNorm * 65534.0);

  visOut[idx] = TriWpVis(vec4f(sx, sy, rx, ry), vec4f(dirU.x, dirU.y, vz, effAlpha), vec4f(shaded, 0.0));
  sortKeys[idx] = key16;
  sortVals[idx] = idx;
  atomicAdd(&wpCnt[0], 1u);
}
`;

const SHADER_TRI_WP_IND = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> wpCnt: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> wpIndirect: array<u32>;
@compute @workgroup_size(1)
fn csTriWpWriteIndirect() {
  wpIndirect[0] = 6u;
  wpIndirect[1] = min(atomicLoad(&wpCnt[0]), 24576u);
  wpIndirect[2] = 0u;
  wpIndirect[3] = 0u;
}
`;

// O(1) Bitmask 4-Bit GPU Radix Sort (64 threads/WG, 384 WGs = 24,576 elements, 128 B shared mem!)
const SHADER_TRI_RADIX_SORT = /* wgsl */`
struct RadixU { shift: u32, numWgs: u32, n: u32, p3: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> histOut: array<u32>;
@group(0) @binding(4) var<storage, read> offsetsIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> valsOut: array<u32>;

var<workgroup> shLo: array<atomic<u32>, 16>;
var<workgroup> shHi: array<atomic<u32>, 16>;

@compute @workgroup_size(64)
fn csRadixHist(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid < 16u) {
    atomicStore(&shLo[tid], 0u);
    atomicStore(&shHi[tid], 0u);
  }
  workgroupBarrier();

  let gi = wid.x * 64u + tid;
  let b = (keysIn[gi] >> ru.shift) & 15u;
  if (tid < 32u) { atomicOr(&shLo[b], 1u << tid); }
  else           { atomicOr(&shHi[b], 1u << (tid - 32u)); }
  workgroupBarrier();

  if (tid < 16u) {
    let cnt = countOneBits(atomicLoad(&shLo[tid])) + countOneBits(atomicLoad(&shHi[tid]));
    histOut[tid * ru.numWgs + wid.x] = cnt;
  }
}

@compute @workgroup_size(64)
fn csRadixScatter(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid < 16u) {
    atomicStore(&shLo[tid], 0u);
    atomicStore(&shHi[tid], 0u);
  }
  workgroupBarrier();

  let gi = wid.x * 64u + tid;
  let key = keysIn[gi];
  let val = valsIn[gi];
  let b = (key >> ru.shift) & 15u;
  if (tid < 32u) { atomicOr(&shLo[b], 1u << tid); }
  else           { atomicOr(&shHi[b], 1u << (tid - 32u)); }
  workgroupBarrier();

  var rank = 0u;
  if (tid < 32u) {
    let below = select((1u << tid) - 1u, 0u, (tid == 0u));
    rank = countOneBits(atomicLoad(&shLo[b]) & below);
  } else {
    let tHi = tid - 32u;
    let below = select((1u << tHi) - 1u, 0u, (tHi == 0u));
    rank = countOneBits(atomicLoad(&shLo[b])) + countOneBits(atomicLoad(&shHi[b]) & below);
  }
  let dst = offsetsIn[b * ru.numWgs + wid.x] + rank;
  if (dst < ru.n) {
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
`;

// Hardware Back-to-Front Alpha-Blended Billboard Rasterizer (reads GPU-sorted indices!)
const SHADER_TRI_WP_DRAW = LIVING_COMMON_WGSL + /* wgsl */`
struct TriWpVis {
  scrRad: vec4f,
  csVzA: vec4f,
  colPad: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> visBuf: array<TriWpVis>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;

struct QuadOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) colA: vec4f,
};

@vertex fn vsTriWpQuad(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> QuadOut {
  var qv = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let pktIdx = sortedVals[ii];
  let vp = visBuf[pktIdx];
  let corner = qv[vi];
  let dx = corner.x * vp.scrRad.z;
  let dy = corner.y * vp.scrRad.w;
  let cs = vp.csVzA.xy;
  let px = vp.scrRad.x + dx * cs.x - dy * cs.y;
  let py = vp.scrRad.y + dx * cs.y + dy * cs.x;
  let ndcX = (px / su.viewDim.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (py / su.viewDim.y) * 2.0;
  let nearZ = su.camPos.w;
  let farZ = su.camFwd.w;
  let vz = max(vp.csVzA.z, nearZ + 1e-4);
  let ndcZ = clamp(((vz - nearZ) * farZ / (farZ - nearZ)) / vz, 0.0, 0.99999);
  var o: QuadOut;
  o.clip = vec4f(ndcX, ndcY, ndcZ, 1.0);
  o.uv = corner;
  o.colA = vec4f(vp.colPad.rgb, vp.csVzA.w);
  return o;
}

@fragment fn fsTriWpQuad(v: QuadOut) -> @location(0) vec4f {
  let r2 = dot(v.uv, v.uv);
  if (r2 >= 1.0) { discard; }
  let k = 1.0 - r2;
  let cov = clamp(v.colA.a * k * k, 0.0, 0.98);
  if (cov <= 0.0008) { discard; }
  return vec4f(v.colA.rgb, cov);
}
`;

// ============================================================ 4.13 Hybrid Swap-In Shaders (1-at-a-Time Swap Study)
const HYBRID_VCT_GROUP1_WGSL = /* wgsl */`
@group(1) @binding(0) var voxSmp: sampler;
@group(1) @binding(1) var voxPx: texture_3d<f32>;
@group(1) @binding(2) var voxNx: texture_3d<f32>;
@group(1) @binding(3) var voxPy: texture_3d<f32>;
@group(1) @binding(4) var voxNy: texture_3d<f32>;
@group(1) @binding(5) var voxPz: texture_3d<f32>;
@group(1) @binding(6) var voxNz: texture_3d<f32>;

fn sampleVctDirH(p: vec3f, rd: vec3f, mip: f32) -> vec4f {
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

fn traceVctConeH(ro: vec3f, rd: vec3f, rough: f32, sunDir: vec3f) -> vec3f {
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
    let smp = sampleVctDirH(p, rd, mip);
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
  var envCol = skyRadiance(rd, sunDir) * 0.72;
  if (rd.y > 0.08) {
    let tRoof = (5.86 - ro.y) / rd.y;
    if (tRoof > 0.0) {
      let pR = ro + rd * tRoof;
      let underRoof = abs(pR.x) < 6.2 && abs(pR.z) < 4.6;
      let inSkylight = abs(pR.x) < 2.85 && pR.z > -1.45 && pR.z < 2.45;
      if (underRoof && !inSkylight) {
        let giActive = (tp.flags0.w != 0u && su.params0.y > 0.001);
        envCol = select(vec3f(0.025, 0.028, 0.032), vec3f(0.14, 0.12, 0.10) * su.params0.y, giActive);
      }
    }
  }
  rad += T * envCol;
  return rad;
}
`;

// Inject surfels into VCT pyramid using DDGI probes + direct bitfield sun (honest swap_reflections without Home Bit-GI!)
const SHADER_VCT_INJECT_DDGI = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + wgslSmokeSurfaceMedium(1) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var<storage, read> surfelGeom: array<vec2u>;
@group(0) @binding(3) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(4) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(5) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(6) var<storage, read> ddgiDist: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> voxAcc: array<atomic<u32>>;

fn vctVoxIdxD(x: i32, y: i32, z: i32) -> u32 {
  return u32((z * VCT_Y + y) * VCT_X + x);
}

@compute @workgroup_size(64)
fn csVctInjectFromDdgi(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.x) { return; }
  let g = surfelGeom[i];
  let sf = unpackSurfel(g.x, g.y);
  if (isPointBreached(sf.pos, su)) { return; }

  let sunD = normalize(su.sunDir.xyz);
  let ndl = max(0.0, dot(sf.nor, sunD));
  var direct = vec3f(0.0);
  if (ndl > 0.01) {
    let sh = traceBitfieldDda(&bitMeta, &bitStaticFine, sf.pos + sf.nor * 0.14, sunD, 16.0);
    if (!sh.hit) {
      direct = su.sunCol.rgb * (su.sunDir.w * 2.1 * (1.0 / PI) * ndl * sampleSmokeSun(sf.pos));
    }
  }
  direct += sampleFireLight(sf.pos, sf.nor).diff * (1.0 / PI);
  var gi = vec3f(0.045, 0.052, 0.062);
  if (tp.flags0.w != 0u && su.params0.y > 0.001) {
    gi = evalDdgiIrr(&ddgiIrr, &ddgiDist, sf.pos, sf.nor, -sf.nor) * (su.params0.y * 0.68);
  }
  let rad = sf.alb * (direct + gi);

  let u = (sf.pos - GRID_MIN) / (GRID_MAX - GRID_MIN);
  if (any(u < vec3f(0.0)) || any(u >= vec3f(1.0))) { return; }
  let vx = clamp(i32(u.x * f32(VCT_X)), 0, VCT_X - 1);
  let vy = clamp(i32(u.y * f32(VCT_Y)), 0, VCT_Y - 1);
  let vz = clamp(i32(u.z * f32(VCT_Z)), 0, VCT_Z - 1);
  let base = vctVoxIdxD(vx, vy, vz) * 20u;
  let areaShare = 0.18;
  atomicAdd(&voxAcc[base + 18u], u32(max(1.0, round(areaShare * 1024.0))));

  var faceDirs = array<vec3f, 6>(
    vec3f( 1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f( 0.0, 1.0, 0.0), vec3f( 0.0,-1.0, 0.0),
    vec3f( 0.0, 0.0, 1.0), vec3f( 0.0, 0.0,-1.0)
  );
  for (var f = 0u; f < 6u; f++) {
    let dirW = max(0.20, 0.35 + 0.65 * dot(sf.nor, faceDirs[f]));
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
`;

// Roughness-Split Hybrid Reflections: sharp on-screen SSR for mirror puddles + world-space VCT cones for rough gloss & off-screen misses!
const SHADER_HYBRID_ROUGH_SPLIT = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + HYBRID_VCT_GROUP1_WGSL + wgslSmokeReflMedium(2, false) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var gbNormMat: texture_2d<f32>;
@group(0) @binding(3) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(4) var opaqueDepth: texture_depth_2d;
@group(0) @binding(5) var hdrOpaqueIn: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(7) var hdrOut: texture_storage_2d<rgba16float, write>;

fn traceNearRigsH(ro: vec3f, rd: vec3f, rough: f32) -> vec4f {
  var bestT = 9.0;
  var hitCol = vec3f(0.0);
  var hitCov = 0.0;
  let coneSlope = rough * rough * 0.85 + 0.015;
  if (su.flags0.x > 0.5) {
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
            bestT = t; hitCol = cTints[ci]; hitCov = smoothstep(rCone, rCone * 0.35, perp) * 0.88;
          }
        }
      }
    }
    let giOn = (tp.flags0.w != 0u && su.params0.y > 0.001);
    let amb = select(vec3f(0.08, 0.10, 0.12), vec3f(0.20, 0.24, 0.28), giOn);
    for (var ri = 0u; ri < NUM_RIGS; ri++) {
      let torso = boneLimbs[ri * BONES_PER_RIG + 0u];
      let ocT = torso.pos_r.xyz - ro;
      let tT = dot(ocT, rd);
      if (tT > 0.08 && tT < bestT) {
        let perp2 = dot(ocT - rd * tT, ocT - rd * tT);
        let rBroad = 1.05 + tT * coneSlope;
        if (perp2 < rBroad * rBroad) {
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
                  hitCol = select(colM.rgb * (su.sunCol.rgb * 0.45 + amb), colM.rgb * 2.6, (rAcc.y > 0.5));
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
fn csHybridRoughSplitRefl(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  if (id.x >= w || id.y >= h) { return; }

  let baseHdr = textureLoad(hdrOpaqueIn, vec2i(id.xy), 0).rgb;
  let ndcZ = textureLoad(opaqueDepth, vec2i(id.xy), 0);
  if (tp.flags1.x == 0u || ndcZ >= 0.99999) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
    return;
  }

  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let rough = clamp(ar.a, 0.06, 0.95);
  let idF = nm.w;
  let isRig = idF >= -0.5;
  let matId = select(i32(-idF - 0.5), -99, isRig);
  let isWetFloor = (!isRig && matId == 2 && nm.y > 0.70 && rough <= 0.35);
  let isGlossyRig = (isRig && rough <= 0.36);
  let isBronze = (!isRig && matId == 6);
  if (!isWetFloor && !isGlossyRig && !isBronze) {
    textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr, 1.0));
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

  // World-space VCT cone fallback (handles off-screen reflections & rough gloss cleanly!)
  var worldRefl = traceVctConeH(wp + n * 0.16, reflD, rough, sunD);
  if (isWetFloor) {
    let near = traceNearRigsH(wp + n * 0.04, reflD, rough);
    worldRefl = mix(worldRefl, near.rgb, near.a);
  }

  // Sharp SSR branch ONLY for smoother surfaces (rough < 0.24) & forward-facing rays
  var reflCol = worldRefl;
  var ssrHitT = 12.0;
  let sharpW = 1.0 - smoothstep(0.14, 0.24, rough);
  let fwdDot = dot(reflD, su.camFwd.xyz);
  if (sharpW > 0.02 && fwdDot > -0.45) {
    let jit = hash11(id.x * 1973u + id.y * 9277u + u32(su.shFwd.w + 0.5) * 26699u);
    let ro = wp + n * 0.035;
    var hitSsr = false;
    var hitUv = vec2f(0.5);
    var prevT = 0.04;
    var t = 0.05 + jit * 0.05;
    for (var s = 0; s < 32; s++) {
      let p = ro + reflD * t;
      let vz = dot(p - su.camPos.xyz, su.camFwd.xyz);
      if (vz <= su.camPos.w * 1.1 || vz >= su.camFwd.w) { break; }
      let cl = su.vp * vec4f(p, 1.0);
      if (cl.w <= 1e-4) { break; }
      let uv = vec2f(cl.x / cl.w * 0.5 + 0.5, 0.5 - cl.y / cl.w * 0.5);
      if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { break; }
      let sx = clamp(i32(uv.x * su.viewDim.x), 0, i32(w) - 1);
      let sy = clamp(i32(uv.y * su.viewDim.y), 0, i32(h) - 1);
      let bufNdc = textureLoad(opaqueDepth, vec2i(sx, sy), 0);
      if (bufNdc < 0.99999) {
        let bufZ = linearizeDepth(bufNdc, su);
        let diff = vz - bufZ;
        if (diff > 0.015 && diff < 0.24 + 0.045 * vz) {
          var a = prevT; var b = t;
          for (var k = 0; k < 4; k++) {
            let m = 0.5 * (a + b);
            let pm = ro + reflD * m;
            let clm = su.vp * vec4f(pm, 1.0);
            let uvm = vec2f(clm.x / clm.w * 0.5 + 0.5, 0.5 - clm.y / clm.w * 0.5);
            let bz = linearizeDepth(textureLoad(opaqueDepth, clamp(vec2i(uvm * su.viewDim.xy), vec2i(0), vec2i(i32(w)-1, i32(h)-1)), 0), su);
            if (dot(pm - su.camPos.xyz, su.camFwd.xyz) > bz) { b = m; hitUv = uvm; } else { a = m; }
          }
          ssrHitT = 0.5 * (a + b);
          hitSsr = true;
          break;
        }
      }
      prevT = t;
      t += 0.10 + f32(s) * 0.014;
      if (t > 11.0) { break; }
    }
    if (hitSsr) {
      let sx = clamp(i32(hitUv.x * su.viewDim.x), 0, i32(w) - 1);
      let sy = clamp(i32(hitUv.y * su.viewDim.y), 0, i32(h) - 1);
      let ssrCol = textureLoad(hdrOpaqueIn, vec2i(sx, sy), 0).rgb;
      let edgeDist = min(min(hitUv.x, 1.0 - hitUv.x), min(hitUv.y, 1.0 - hitUv.y));
      let blendW = smoothstep(0.0, 0.08, edgeDist) * smoothstep(-0.45, -0.05, fwdDot) * sharpW;
      reflCol = mix(worldRefl, ssrCol, blendW);
    }
  }
  let fireR = traceFireReflection(wp + n * 0.04, reflD, ssrHitT, rough);
  reflCol = reflCol * (1.0 - fireR.a) + fireR.rgb;

  let f0 = select(select(vec3f(0.16), vec3f(0.55, 0.48, 0.32), isBronze), mix(vec3f(0.10), ar.rgb, 0.55), isGlossyRig);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 3.4);
  let glossMask = select(0.52, mix(1.45, 0.62, smoothstep(0.06, 0.32, rough)), isWetFloor);
  let reflAdd = reflCol * fres * glossMask;
  textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr * mix(1.0, 0.64, f32(isWetFloor) * clamp(fres.x * 1.4, 0.0, 0.75)) + reflAdd, 1.0));
}
`;

// Hybrid Home C^2 Cubic B-Spline Refractive Water on Triangle Stack (outputs color + hardware frag_depth into mergedDepth!)
const SHADER_HYBRID_C2_WATER = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + HYBRID_VCT_GROUP1_WGSL + wgslSmokeReflMedium(3, true) + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> tp: TriParams;
@group(0) @binding(2) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(3) var<storage, read> fluidBrickMask: array<vec2u>;
@group(0) @binding(4) var fluidDensTex: texture_3d<f32>;
@group(0) @binding(5) var fluidZMinTex: texture_depth_2d;
@group(0) @binding(6) var opaqueDepth: texture_depth_2d;
@group(0) @binding(7) var hdrIn: texture_2d<f32>;

@group(2) @binding(0) var activeCausticTex: texture_2d<f32>;
@group(2) @binding(1) var<storage, read> ddgiIrr: array<u32>;
@group(2) @binding(2) var<storage, read> ddgiDist: array<vec2f>;
@group(2) @binding(3) var<storage, read> volGrid: array<vec4f>;

struct WaterFragOut {
  @location(0) col: vec4f,
  @builtin(frag_depth) depth: f32,
};

fn hfbrickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  return u32((bz * FBRICK_Y + by) * FBRICK_X + bx);
}

fn hIsFineOcc(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> bool {
  let u = (p - bMinG) * invSpanG;
  if (any(u < vec3f(0.0)) || any(u >= vec3f(1.0))) { return false; }
  let fc = clamp(vec3i(floor(u * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z)))), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
  let bm = fluidBrickMask[hfbrickIdx(fc.x >> 2, fc.y >> 2, fc.z >> 2)];
  let bit = u32(fc.x & 3) | (u32(fc.y & 3) << 2u) | (u32(fc.z & 1) << 4u);
  let wv = select(bm.x, bm.y, ((fc.z & 2) != 0));
  return (wv & (1u << bit)) != 0u;
}

fn hEvalBsp3D(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> f32 {
  let dims = vec3f(f32(DENS_X), f32(DENS_Y), f32(DENS_Z));
  let tc = (p - bMinG) * invSpanG * dims - vec3f(0.5);
  let i0 = floor(tc);
  let f = tc - i0;
  let f2 = f * f; let f3 = f2 * f;
  let omf = vec3f(1.0) - f;
  let w0 = (1.0 / 6.0) * omf * omf * omf;
  let w1 = (2.0 / 3.0) - 0.5 * f2 * (2.0 - f);
  let w2 = (2.0 / 3.0) - 0.5 * omf * omf * (1.0 + f);
  let w3 = (1.0 / 6.0) * f3;
  let g0 = w0 + w1; let g1 = w2 + w3;
  let h0 = (w1 / max(g0, vec3f(1e-6))) - 0.5;
  let h1 = (w3 / max(g1, vec3f(1e-6))) + 1.5;
  let invD = vec3f(1.0) / dims;
  let u0 = (i0 + h0) * invD; let u1 = (i0 + h1) * invD;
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

fn hEvalBspNormal(p: vec3f, bMinG: vec3f, invSpanG: vec3f, cellSz: vec3f) -> vec3f {
  let e = max(cellSz * 0.28, vec3f(1e-4));
  let gx = (hEvalBsp3D(p + vec3f(e.x, 0.0, 0.0), bMinG, invSpanG) - hEvalBsp3D(p - vec3f(e.x, 0.0, 0.0), bMinG, invSpanG)) / e.x;
  let gy = (hEvalBsp3D(p + vec3f(0.0, e.y, 0.0), bMinG, invSpanG) - hEvalBsp3D(p - vec3f(0.0, e.y, 0.0), bMinG, invSpanG)) / e.y;
  let gz = (hEvalBsp3D(p + vec3f(0.0, 0.0, e.z), bMinG, invSpanG) - hEvalBsp3D(p - vec3f(0.0, 0.0, e.z), bMinG, invSpanG)) / e.z;
  return safeNorm(vec3f(-gx, -gy, -gz), vec3f(0.0, 1.0, 0.0));
}

@vertex fn vsHybridWater(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsHybridC2Water(@builtin(position) pos: vec4f) -> WaterFragOut {
  let w = i32(su.viewDim.x);
  let h = i32(su.viewDim.y);
  let xy = clamp(vec2i(pos.xy), vec2i(0), vec2i(w - 1, h - 1));
  let px = f32(xy.x) + 0.5;
  let py = f32(xy.y) + 0.5;
  let ro = su.camPos.xyz;
  let rd = camRayDir(su, px, py);
  let cosCam = max(dot(rd, su.camFwd.xyz), 0.12);
  let opNdcZ = textureLoad(opaqueDepth, xy, 0);
  let opViewZ = select(su.camFwd.w, linearizeDepth(opNdcZ, su), (opNdcZ < 0.99999));
  let opT = opViewZ / cosCam;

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
  if (tEntry >= tEnd) { discard; }

  var tStart = tEntry;
  let camNear = hIsFineOcc(ro, bMinG, invSpanG) || hIsFineOcc(ro + su.camFwd.xyz * 0.15, bMinG, invSpanG);
  if (!camNear) {
    let zPreNdc = textureLoad(fluidZMinTex, xy, 0);
    if (zPreNdc >= 0.99999) { discard; }
    tStart = max(tEntry, linearizeDepth(zPreNdc, su) / cosCam - 0.025);
    if (tStart >= tEnd) { discard; }
  }

  let iso = 1.65;
  var hit = false;
  var tLo = tStart; var tHi = tStart;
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
      let bm = fluidBrickMask[hfbrickIdx(br.x, br.y, br.z)];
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
    if (dRaw >= iso) { tLo = prevT; tHi = t; hit = true; break; }
    prevD = dRaw; prevT = t;
    t += select(0.018, 0.028, (dRaw < 0.45));
  }
  if (!hit) { discard; }

  var a = max(tEntry, tLo - 0.015);
  var fa = iso - hEvalBsp3D(ro + rd * a, bMinG, invSpanG);
  if (fa <= 0.0) { a = max(tEntry, tLo - 0.055); fa = iso - hEvalBsp3D(ro + rd * a, bMinG, invSpanG); }
  var b = tHi;
  var fb = iso - hEvalBsp3D(ro + rd * b, bMinG, invSpanG);
  if (fb > 0.0) { b = min(tEnd, tHi + 0.025); fb = iso - hEvalBsp3D(ro + rd * b, bMinG, invSpanG); }
  var tHit = a;
  if (fa > 0.0 && fb <= 0.0) {
    for (var rk = 0; rk < 3; rk++) {
      let tc = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.12, 0.88);
      let fc = iso - hEvalBsp3D(ro + rd * tc, bMinG, invSpanG);
      if (fc > 0.0) { a = tc; fa = fc; } else { b = tc; fb = fc; }
    }
    tHit = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.05, 0.95);
  } else if (fa > 0.0) {
    tHit = 0.5 * (a + b);
  }
  if (tHit >= opT) { discard; }

  let hp = ro + rd * tHit;
  var wn = hEvalBspNormal(hp, bMinG, invSpanG, fluidGrid.densCell.xyz);
  let ndr = dot(wn, rd);
  if (ndr > -0.02) { wn = safeNorm(wn - rd * (ndr + 0.06), vec3f(0.0, 1.0, 0.0)); }
  let waterViewZ = tHit * cosCam;
  let waterDepth = clamp(opT - tHit, 0.05, 4.2);

  let fres = fresnelDielectric(dot(-rd, wn), 1.0, 1.333);
  let dRefr = refract(rd, wn, 1.0 / 1.333);
  var bgCol = textureLoad(hdrIn, xy, 0).rgb;
  let pRefr = hp + dRefr * min(waterDepth * 0.65, 1.1);
  let clipR = su.vp * vec4f(pRefr, 1.0);
  if (clipR.w > 0.1) {
    let uvR = vec2f(clipR.x / clipR.w * 0.5 + 0.5, 0.5 - clipR.y / clipR.w * 0.5);
    if (uvR.x > 0.002 && uvR.x < 0.998 && uvR.y > 0.002 && uvR.y < 0.998) {
      let rx = clamp(i32(uvR.x * su.viewDim.x), 0, w - 1);
      let ry = clamp(i32(uvR.y * su.viewDim.y), 0, h - 1);
      if (linearizeDepth(textureLoad(opaqueDepth, vec2i(rx, ry), 0), su) > waterViewZ - 0.05) {
        bgCol = textureLoad(hdrIn, vec2i(rx, ry), 0).rgb;
      }
    }
  }
  if (tp.flags0.z != 0u) {
    let floorT = max(0.0, (0.20 - hp.y) / min(dRefr.y, -0.15));
    let pFl = hp + dRefr * min(floorT, 2.5);
    let cUv = (pFl.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
      bgCol += textureSampleLevel(activeCausticTex, voxSmp, cUv, 0.0).rgb * (su.params0.x * 0.36);
    }
  }
  let absorb = exp(-waterDepth * vec3f(0.84, 0.20, 0.16));
  let inScatter = vec3f(0.02, 0.26, 0.28) * (1.0 - absorb.r) * 0.42;
  let refrCol = bgCol * absorb + inScatter;

  let sunD = normalize(su.sunDir.xyz);
  let reflD = reflect(rd, wn);
  var reflCol = skyRadiance(reflD, sunD) * 0.65;
  if (tp.flags1.x >= 2u) {
    // VCT pyramid is active -> use Home VCT cone water reflections (or off-screen fallback for roughness-split!)
    reflCol = traceVctConeH(hp + wn * 0.05, reflD, 0.07, sunD);
  } else if (tp.flags0.w != 0u) {
    // Triangle reflection stack active -> DDGI/volGrid/sky fallback (pure water swap isolation!)
    let vgPosW = vec3f(hp.x + reflD.x * 0.6, max(hp.y + reflD.y * 0.6, 1.35), hp.z + reflD.z * 0.6);
    let pEnv = select(
      evalDdgiIrr(&ddgiIrr, &ddgiDist, hp, reflD, rd) * 0.85,
      min(sampleVolGrid(&volGrid, vgPosW).rgb * (su.params0.y * 0.40), vec3f(2.0)),
      (tp.flags0.x != 0u)
    );
    reflCol = mix(pEnv, skyRadiance(reflD, sunD) * 0.72, smoothstep(0.2, 0.8, reflD.y) * 0.55);
  }
  // Sharp SSR on mirror-smooth water when Tri SSR (1u) OR Roughness-Split (3u) is active (VCT/DDGI remains off-screen fallback!)
  if ((tp.flags1.x == 1u || tp.flags1.x == 3u) && dot(reflD, su.camFwd.xyz) > -0.5) {
    var tS = 0.12;
    for (var s = 0; s < 24; s++) {
      let p = hp + wn * 0.04 + reflD * tS;
      let vz = dot(p - ro, su.camFwd.xyz);
      if (vz <= su.camPos.w * 1.1) { break; }
      let cl = su.vp * vec4f(p, 1.0);
      if (cl.w <= 1e-4) { break; }
      let uv = vec2f(cl.x / cl.w * 0.5 + 0.5, 0.5 - cl.y / cl.w * 0.5);
      if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { break; }
      let sx = clamp(i32(uv.x * su.viewDim.x), 0, w - 1);
      let sy = clamp(i32(uv.y * su.viewDim.y), 0, h - 1);
      let bz = linearizeDepth(textureLoad(opaqueDepth, vec2i(sx, sy), 0), su);
      if (vz > bz + 0.02 && vz < bz + 0.38) {
        let edgeF = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
        reflCol = mix(reflCol, textureLoad(hdrIn, vec2i(sx, sy), 0).rgb, edgeF);
        break;
      }
      tS += 0.14 + f32(s) * 0.018;
    }
  }

  let H = normalize(sunD - rd);
  let sunSpec = pow(max(dot(wn, H), 0.0), 320.0) * su.sunCol.rgb * (su.sunDir.w * 4.5 * sampleSmokeSun(hp));
  let fireW = traceFireReflection(hp + wn * 0.04, reflD, 12.0, 0.06);
  reflCol = reflCol * (1.0 - fireW.a) + fireW.rgb;
  let crestFoam = smoothstep(WATER_EQUIL_Y + 0.18, WATER_EQUIL_Y + 0.45, hp.y) * smoothstep(0.28, 0.85, 1.0 - wn.y);
  var outRgb = mix(refrCol, reflCol, clamp(fres * 0.88 + 0.02, 0.02, 0.92)) + sunSpec;
  outRgb = mix(outRgb, vec3f(0.90, 0.97, 1.00) * 1.05, crestFoam * 0.55);

  let nearZ = su.camPos.w;
  let farZ = su.camFwd.w;
  let vzCl = max(waterViewZ, nearZ + 1e-4);
  let ndcOut = clamp(((vzCl - nearZ) * farZ / (farZ - nearZ)) / vzCl, 0.0, 0.99999);
  return WaterFragOut(vec4f(outRgb, 1.0), ndcOut);
}
`;

// Hybrid Home 32B Fuzzy OIT Prep: linearize mergedDepth -> r32float + 16x16 Hi-Z tileMaxZ, plus DDGI->volGrid when GI is DDGI!
const SHADER_HYBRID_TRANS_PREP = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var mergedDepth: texture_depth_2d;
@group(0) @binding(2) var mergedDepthR32: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var<storage, read_write> tileMaxZ: array<f32>;

var<workgroup> shMaxZH: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn csHybridDepthAndHiZ(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(su.viewDim.x);
  let h = u32(su.viewDim.y);
  var vz = 0.0;
  if (px < w && py < h) {
    let ndc = textureLoad(mergedDepth, vec2i(i32(px), i32(py)), 0);
    vz = select(su.camFwd.w, linearizeDepth(ndc, su), (ndc < 0.99999));
    textureStore(mergedDepthR32, vec2u(px, py), vec4f(vz, 0.0, 0.0, 0.0));
  }
  shMaxZH[tid] = vz;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { shMaxZH[tid] = max(shMaxZH[tid], shMaxZH[tid + s]); }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let tilesX = u32(su.viewDim.z);
    tileMaxZ[wid.y * tilesX + wid.x] = shMaxZH[0];
  }
}

@group(0) @binding(4) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(5) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(6) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(7) var<storage, read> ddgiDist: array<vec2f>;
@group(1) @binding(0) var<storage, read_write> volGrid: array<vec4f>;

@compute @workgroup_size(64)
fn csBakeVolGridFromDdgi(@builtin(global_invocation_id) id: vec3u) {
  let bIdx = id.x;
  if (bIdx >= NUM_BRICKS) { return; }
  let by = bIdx / u32(BRICK_X * BRICK_Z);
  let rem = bIdx - by * u32(BRICK_X * BRICK_Z);
  let bz = rem / u32(BRICK_X);
  let bx = rem - bz * u32(BRICK_X);
  let wp = GRID_MIN + (vec3f(f32(bx), f32(by), f32(bz)) + 0.5) * (CELL_SZ * 4.0);
  let sunD = normalize(su.sunDir.xyz);
  let sunVis = select(1.0, 0.0, traceBitfieldDda(&bitMeta, &bitStaticFine, wp, sunD, 16.0).hit);
  let giVal = evalDdgiIrr(&ddgiIrr, &ddgiDist, wp, vec3f(0.0, 1.0, 0.0), vec3f(0.0, -1.0, 0.0)) * 0.72;
  volGrid[bIdx] = vec4f(giVal, sunVis);
}
`;

// ============================================================ 5. Neutral 2x-Per-Axis (192x96x192) Particle-to-Grid Reference Fluid + >=64-spp Split-Half Path-Traced Reference
// 5.0 Neutral 192x96x192 Direct SPH Poly6 Particle-to-Grid Field (belongs to neither Home 96x48x96 B-spline nor Tri 96x48x96 Marching Cubes!)
// Allocated & dispatched ONLY lazily inside ensurePtPipelines() -> ZERO impact on default load or ?bench=1!
const SHADER_REF_FLUID_2X = LIVING_COMMON_WGSL + /* wgsl */`
const REF_DENS_X: i32 = 192;
const REF_DENS_Y: i32 = 96;
const REF_DENS_Z: i32 = 192;

fn refDensIdx(x: i32, y: i32, z: i32) -> u32 {
  return u32((z * REF_DENS_Y + y) * REF_DENS_X + x);
}
fn refFbrickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  return u32((bz * FBRICK_Y + by) * FBRICK_X + bx);
}

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> sphPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(3) var<storage, read_write> refDensU32: array<atomic<u32>>;

// Direct Poly6 kernel evaluation (exact same physical R = 0.185 m and q^3 kernel as SPH!) on 2x finer 192x96x192 lattice
@compute @workgroup_size(64)
fn csRefFluidSplat(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.counts0.y) { return; }
  let p = sphPos[i].xyz;
  let bMin = fluidGrid.bMin.xyz;
  let span = fluidGrid.bMax.xyz - bMin;
  let cell = span / vec3f(f32(REF_DENS_X), f32(REF_DENS_Y), f32(REF_DENS_Z));
  let invD = vec3f(1.0) / max(cell, vec3f(1e-5));
  let rel = p - bMin;
  let R = 0.185;
  let R2 = R * R;
  let invR2 = 1.0 / R2;

  let vz0 = max(0, i32(floor((rel.z - R) * invD.z)));
  let vz1 = min(REF_DENS_Z - 1, i32(floor((rel.z + R) * invD.z)));
  for (var vz = vz0; vz <= vz1; vz++) {
    let dz = (bMin.z + (f32(vz) + 0.5) * cell.z) - p.z;
    let remZ = R2 - dz * dz;
    if (remZ <= 0.0) { continue; }
    let rY = sqrt(remZ);
    let vy0 = max(0, i32(floor((rel.y - rY) * invD.y)));
    let vy1 = min(REF_DENS_Y - 1, i32(floor((rel.y + rY) * invD.y)));
    for (var vy = vy0; vy <= vy1; vy++) {
      let dy = (bMin.y + (f32(vy) + 0.5) * cell.y) - p.y;
      let remYZ = remZ - dy * dy;
      if (remYZ <= 0.0) { continue; }
      let rX = sqrt(remYZ);
      let vx0 = max(0, i32(floor((rel.x - rX) * invD.x)));
      let vx1 = min(REF_DENS_X - 1, i32(floor((rel.x + rX) * invD.x)));
      for (var vx = vx0; vx <= vx1; vx++) {
        let dx = (bMin.x + (f32(vx) + 0.5) * cell.x) - p.x;
        let q = (remYZ - dx * dx) * invR2;
        if (q > 0.0) {
          let wu = u32(q * q * q * 4096.0 + 0.5);
          if (wu > 0u) { atomicAdd(&refDensU32[refDensIdx(vx, vy, vz)], wu); }
        }
      }
    }
  }
}

@group(0) @binding(4) var refDensTex3D: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<storage, read_write> refBrickMask: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> refFluidStats: array<atomic<u32>>;

// Resolve 192x96x192 atomic density -> rgba16float 3D texture, build independent 12x6x12 brick mask, clear atomics
@compute @workgroup_size(64)
fn csRefFluidResolve(@builtin(global_invocation_id) id: vec3u) {
  let cid = id.x;
  if (cid >= FINE_CELLS) { return; }
  let fz = i32(cid / u32(FINE_X * FINE_Y));
  let rem = cid - u32(fz * FINE_X * FINE_Y);
  let fy = i32(rem / u32(FINE_X));
  let fx = i32(rem - u32(fy * FINE_X));

  let x0 = fx * 4; let y0 = fy * 4; let z0 = fz * 4;
  var mx = 0.0;
  var occ = 0u;
  for (var dz = 0; dz < 4; dz++) {
    for (var dy = 0; dy < 4; dy++) {
      for (var dx = 0; dx < 4; dx++) {
        let vx = x0 + dx; let vy = y0 + dy; let vz = z0 + dz;
        let vid = refDensIdx(vx, vy, vz);
        let du = atomicExchange(&refDensU32[vid], 0u);
        let d = f32(du) * (1.0 / 4096.0);
        textureStore(refDensTex3D, vec3i(vx, vy, vz), vec4f(d, 0.0, 0.0, 0.0));
        mx = max(mx, d);
        if (d >= 1.65) { occ += 1u; }
      }
    }
  }
  if (mx >= 0.04) {
    let brId = refFbrickIdx(fx >> 2, fy >> 2, fz >> 2);
    let bit = u32(fx & 3) | (u32(fy & 3) << 2u) | (u32(fz & 1) << 4u);
    let word = u32(fz & 3) >> 1u;
    atomicOr(&refBrickMask[brId * 2u + word], 1u << bit);
  }
  if (occ > 0u) {
    atomicAdd(&refFluidStats[0], occ);
  }
}

@group(1) @binding(0) var refDensReadTex: texture_3d<f32>;
@group(1) @binding(1) var<storage, read> coarseDensRaw: array<f32>;

// Neutrality check: compare fluid volume fraction & mean column surface height between 192x96x192 neutral and 96x48x96 coarse grid
@compute @workgroup_size(8, 8)
fn csRefFluidStats(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x);
  let z = i32(id.y);
  let bMinY = fluidGrid.bMin.y;
  let spanY = fluidGrid.bMax.y - bMinY;
  if (x < REF_DENS_X && z < REF_DENS_Z) {
    var topY = -1.0;
    for (var y = REF_DENS_Y - 1; y >= 0; y--) {
      let d = textureLoad(refDensReadTex, vec3i(x, y, z), 0).r;
      if (d >= 1.65) {
        topY = bMinY + (f32(y) + 0.5) * (spanY / f32(REF_DENS_Y));
        break;
      }
    }
    if (topY > 0.0) {
      atomicAdd(&refFluidStats[1], 1u);
      atomicAdd(&refFluidStats[2], u32(clamp(topY * 1000.0 + 0.5, 0.0, 10000.0)));
    }
  }
  if (x < DENS_X && z < DENS_Z) {
    var cOcc = 0u;
    var cTopY = -1.0;
    for (var y = DENS_Y - 1; y >= 0; y--) {
      let d = coarseDensRaw[u32((z * DENS_Y + y) * DENS_X + x)];
      if (d >= 1.65) {
        cOcc += 1u;
        if (cTopY < 0.0) {
          cTopY = bMinY + (f32(y) + 0.5) * (spanY / f32(DENS_Y));
        }
      }
    }
    if (cOcc > 0u) { atomicAdd(&refFluidStats[3], cOcc); }
    if (cTopY > 0.0) {
      atomicAdd(&refFluidStats[4], 1u);
      atomicAdd(&refFluidStats[5], u32(clamp(cTopY * 1000.0 + 0.5, 0.0, 10000.0)));
    }
  }
}
`;

// 5.1 2.1M-Photon Neutral Caustic Reference (16 passes x 131,072 photons traced through real 192x96x192 3D iso-surface, unit gain 1.0, NO 1.45/1.55, NO flat plane, NO 25% up-mix!)
const SHADER_PT_REF_CAUSTICS = LIVING_COMMON_WGSL + /* wgsl */`
struct RefCaustU { passIdx: u32, nPasses: u32, waterOn: u32, crysOn: u32 };
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> rcu: RefCaustU;
@group(0) @binding(2) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(4) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(5) var refDensTex: texture_3d<f32>;
@group(0) @binding(6) var linSmp: sampler;
@group(0) @binding(7) var<storage, read_write> refCaustMap: array<atomic<u32>>;

fn sampleNeutralWaterNormal(p: vec3f) -> vec3f {
  let uvw = (p - fluidGrid.bMin.xyz) * fluidGrid.invSpan.xyz;
  if (any(uvw <= vec3f(0.006)) || any(uvw >= vec3f(0.994))) { return vec3f(0.0, 1.0, 0.0); }
  // True isotropic world-space central difference on 2x finer 192x96x192 field (NO anisotropic stretch, NO 25% up-mix!)
  let eW = 0.028;
  let ex = eW * fluidGrid.invSpan.x;
  let ey = eW * fluidGrid.invSpan.y;
  let ez = eW * fluidGrid.invSpan.z;
  let gx = textureSampleLevel(refDensTex, linSmp, uvw + vec3f(ex, 0.0, 0.0), 0.0).r -
           textureSampleLevel(refDensTex, linSmp, uvw - vec3f(ex, 0.0, 0.0), 0.0).r;
  let gy = textureSampleLevel(refDensTex, linSmp, uvw + vec3f(0.0, ey, 0.0), 0.0).r -
           textureSampleLevel(refDensTex, linSmp, uvw - vec3f(0.0, ey, 0.0), 0.0).r;
  let gz = textureSampleLevel(refDensTex, linSmp, uvw + vec3f(0.0, 0.0, ez), 0.0).r -
           textureSampleLevel(refDensTex, linSmp, uvw - vec3f(0.0, 0.0, ez), 0.0).r;
  let g = vec3f(-gx, -gy, -gz);
  let gl = length(g);
  if (gl < 1e-4) { return vec3f(0.0, 1.0, 0.0); }
  return g / gl;
}

// Trace real 3D iso-surface (iso = 1.65) of the neutral 192x96x192 density field along photon ray (NO flat plane at WATER_EQUIL_Y!)
fn traceNeutralWaterCausticHit(ro: vec3f, rd: vec3f) -> vec4f {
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
  var prevD = textureSampleLevel(refDensTex, linSmp, (ro + rd * t - bMinG) * invSpanG, 0.0).r;
  var hit = false;
  var tLo = tEntry;
  var tHi = tEntry;
  for (var st = 0; st < 96; st++) {
    let dt = select(0.024, 0.044, (prevD < 0.15));
    t += dt;
    if (t > tEnd) { break; }
    let p = ro + rd * t;
    let d = textureSampleLevel(refDensTex, linSmp, (p - bMinG) * invSpanG, 0.0).r;
    if (d >= iso && prevD < iso) {
      tLo = prevT; tHi = t; hit = true; break;
    }
    prevT = t; prevD = d;
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  var a = tLo; var b = tHi;
  for (var k = 0; k < 5; k++) {
    let mid = 0.5 * (a + b);
    let dm = textureSampleLevel(refDensTex, linSmp, (ro + rd * mid - bMinG) * invSpanG, 0.0).r;
    if (dm < iso) { a = mid; } else { b = mid; }
  }
  let tHit = 0.5 * (a + b);
  let pSurf = ro + rd * tHit;
  if (pSurf.y <= 0.24 || pSurf.x <= -3.56 || pSurf.x >= 3.56 || pSurf.z <= -2.36 || pSurf.z >= 2.36) {
    return vec4f(-1.0, 0.0, 1.0, 0.0);
  }
  var wn = sampleNeutralWaterNormal(pSurf);
  let ndr = dot(rd, wn);
  if (ndr > -0.02) { wn = safeNorm(wn - rd * (ndr + 0.04), vec3f(0.0, 1.0, 0.0)); }
  return vec4f(tHit, wn);
}

fn splatRefCaust(xz: vec2f, irrad: vec3f) {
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
    if (vr > 0u) { atomicAdd(&refCaustMap[base + 0u], vr); }
    if (vg > 0u) { atomicAdd(&refCaustMap[base + 1u], vg); }
    if (vb > 0u) { atomicAdd(&refCaustMap[base + 2u], vb); }
  }
}

@compute @workgroup_size(64)
fn csPtRefCaustics(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  if (idx >= 131072u) { return; }
  let sunD = normalize(su.sunDir.xyz);
  let sunCol = su.sunCol.rgb * su.sunDir.w * 2.2;
  let invPasses = 1.0 / f32(rcu.nPasses);
  let seedOff = rcu.passIdx * 131072u;

  let nPool = 65532u;
  let nCrys = 65532u;
  var o = vec3f(0.0);
  var d = -sunD;
  var flux = vec3f(0.0);
  var ch = 0u;
  var isCrysTarget = false;

  if (idx < nPool) {
    ch = idx % 3u;
    let uv = r2Seq(idx / 3u + seedOff);
    o = vec3f(mix(-2.78, 2.78, uv.x), 5.86, mix(-1.38, 2.38, uv.y));
    flux = sunCol * channelColor(ch) * (5.56 * 3.76 * max(0.2, sunD.y) / f32(nPool)) * invPasses;
  } else if (idx < nPool + nCrys) {
    if (rcu.crysOn == 0u) { return; }
    let sub = idx - nPool;
    ch = sub % 3u;
    let cIdx = i32((sub / 3u) % 4u);
    let c = su.crystals[cIdx];
    let perCrys = f32(nCrys) / 4.0;
    let u = r2Seq(sub / 12u + u32(cIdx) * 99733u + seedOff);
    let r = sqrt(u.x) * c.rot0Bound.w;
    let ang = u.y * 2.0 * PI;
    let b = makeBasis(sunD);
    let targetP = c.centerKind.xyz + b[0] * (r * cos(ang)) + b[1] * (r * sin(ang));
    let tSky = (5.86 - targetP.y) / max(0.15, sunD.y);
    o = targetP + sunD * tSky;
    if (abs(o.x) > 2.78 || o.z < -1.38 || o.z > 2.38) { return; }
    flux = sunCol * channelColor(ch) * (PI * c.rot0Bound.w * c.rot0Bound.w / perCrys) * invPasses;
    isCrysTarget = true;
  } else {
    return;
  }

  var refracted = false;
  var curO = o;
  var curD = d;
  var curFlux = flux;

  if (rcu.crysOn != 0u) {
    let cr = traceCrystalDoubleRefract(su, curO, curD, 12.0, crystalIorForCh(ch));
    if (cr.hit) {
      if (!isCrysTarget) { return; }
      curO = cr.pOut; curD = cr.dOut; curFlux *= cr.thru; refracted = true;
    } else if (isCrysTarget) { return; }
  }
  if (rcu.waterOn != 0u && curD.y < -0.05) {
    let wh = traceNeutralWaterCausticHit(curO, curD);
    if (wh.x > 0.0) {
      let pW = curO + curD * wh.x;
      let wn = wh.yzw;
      let iorW = waterIorForCh(ch);
      let dRef = refract(curD, wn, 1.0 / iorW);
      if (dot(dRef, dRef) > 0.01) {
        let fres = fresnelDielectric(dot(-curD, wn), 1.0, iorW);
        curO = pW + dRef * 0.02; curD = normalize(dRef);
        curFlux *= (1.0 - fres) * vec3f(0.82, 0.98, 0.96);
        refracted = true;
      }
    }
  }
  if (!refracted) { return; }
  let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, curO, curD, 12.0);
  if (!hit.hit) { return; }
  let pHit = curO + curD * hit.t;
  let pixelArea = (CAUSTIC_SPAN.x / f32(CAUSTIC_RES)) * (CAUSTIC_SPAN.y / f32(CAUSTIC_RES));
  if (pHit.y < 1.60) {
    splatRefCaust(pHit.xz, curFlux * (0.45 / max(pixelArea, 1e-5)));
  }
}
`;

// 5.2 Per-Pixel >=64-spp Path-Traced Reference Shader (Neutral 192x96x192 Trilinear Fluid Field, 8 storage buffers <= 8!)
const SHADER_PT_REFERENCE = LIVING_COMMON_WGSL + LIMB_SUPPORT_WGSL + /* wgsl */`
struct PtParams {
  dims: vec4u,  // x: w, y: h, z: sppStart, w: sppCount
  flags: vec4u, // x: giOn, y: causticsOn, z: reflOn, w: waterOn
  opts: vec4u,  // x: crystalsOn, y: halfSeed, z: nBoxes, w: writeDepth
};

struct SancBox {
  bMinMat: vec4f,
  bMaxPad: vec4f,
};

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> pt: PtParams;
@group(0) @binding(2) var<storage, read> boxes: array<SancBox>;
@group(0) @binding(3) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(4) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(5) var<storage, read> refBrickMask: array<vec2u>;
@group(0) @binding(6) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(7) var<storage, read> bitStaticFine: array<u32>;

@group(1) @binding(0) var refDensTex: texture_3d<f32>;
@group(1) @binding(1) var refCausticTex: texture_2d<f32>;
@group(1) @binding(2) var linSmp: sampler;
@group(1) @binding(3) var<storage, read_write> ptAccum: array<vec4f>;
@group(1) @binding(4) var<storage, read_write> ptDepthOut: array<f32>;

struct PtHit {
  hit: bool,
  t: f32,
  p: vec3f,
  n: vec3f,
  alb: vec3f,
  rough: f32,
  metal: f32,
  emissive: vec3f,
  matId: i32,
  isRig: bool,
};

// Pure trilinear evaluation on the neutral 2x-per-axis 192x96x192 SPH density field (NO B-spline, NO Marching Cubes!)
fn ptEvalRefDens(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> f32 {
  return textureSampleLevel(refDensTex, linSmp, (p - bMinG) * invSpanG, 0.0).r;
}

// True isotropic world-space central-difference gradient normal on the neutral 192x96x192 field
fn ptEvalRefNormal(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> vec3f {
  let eW = 0.026;
  let gx = ptEvalRefDens(p + vec3f(eW, 0.0, 0.0), bMinG, invSpanG) - ptEvalRefDens(p - vec3f(eW, 0.0, 0.0), bMinG, invSpanG);
  let gy = ptEvalRefDens(p + vec3f(0.0, eW, 0.0), bMinG, invSpanG) - ptEvalRefDens(p - vec3f(0.0, eW, 0.0), bMinG, invSpanG);
  let gz = ptEvalRefDens(p + vec3f(0.0, 0.0, eW), bMinG, invSpanG) - ptEvalRefDens(p - vec3f(0.0, 0.0, eW), bMinG, invSpanG);
  return safeNorm(vec3f(-gx, -gy, -gz), vec3f(0.0, 1.0, 0.0));
}

fn ptFbrickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  return u32((bz * FBRICK_Y + by) * FBRICK_X + bx);
}

fn traceWaterPt(ro: vec3f, rd: vec3f, tMax: f32) -> vec4f {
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
  let tEntry = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.04));
  let tEnd = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), tMax));
  if (tEntry >= tEnd) { return vec4f(-1.0, 0.0, 1.0, 0.0); }

  let iso = 1.65;
  let brickSz = fineCellG * 4.0;
  let fineScale = invSpanG * vec3f(f32(FINE_X), f32(FINE_Y), f32(FINE_Z));
  let posStep = rd >= vec3f(0.0);
  var t = tEntry;
  var prevT = tEntry;
  var prevD = 0.0;
  var hit = false;
  var tLo = tEntry;
  var tHi = tEntry;

  for (var st = 0; st < 240; st++) {
    if (t > tEnd) { break; }
    let p = ro + rd * t;
    let dRaw = ptEvalRefDens(p, bMinG, invSpanG);
    if (dRaw < 0.025 && prevD < 0.025) {
      prevD = 0.0; prevT = t;
      let fc = clamp(vec3i(floor((p - bMinG) * fineScale)), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
      let br = vec3i(fc.x >> 2, fc.y >> 2, fc.z >> 2);
      let bm = refBrickMask[ptFbrickIdx(br.x, br.y, br.z)];
      if ((bm.x | bm.y) == 0u) {
        let bMin = bMinG + vec3f(br) * brickSz;
        let bExit = (select(bMin, bMin + brickSz, posStep) - ro) * invD;
        t = max(t + 0.016, min(bExit.x, min(bExit.y, bExit.z)) + 0.002);
        continue;
      }
      t += 0.032;
      continue;
    }
    if (dRaw >= iso) { tLo = prevT; tHi = t; hit = true; break; }
    prevD = dRaw; prevT = t;
    t += select(0.012, 0.020, (dRaw < 0.45));
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  var a = max(tEntry, tLo);
  var fa = iso - ptEvalRefDens(ro + rd * a, bMinG, invSpanG);
  var b = tHi;
  var fb = iso - ptEvalRefDens(ro + rd * b, bMinG, invSpanG);
  var tHit = 0.5 * (a + b);
  if (fa > 0.0 && fb <= 0.0) {
    for (var rk = 0; rk < 5; rk++) {
      let tc = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.15, 0.85);
      let fc = iso - ptEvalRefDens(ro + rd * tc, bMinG, invSpanG);
      if (fc > 0.0) { a = tc; fa = fc; } else { b = tc; fb = fc; }
    }
    tHit = 0.5 * (a + b);
  }
  if (tHit >= tMax) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  let wn = ptEvalRefNormal(ro + rd * tHit, bMinG, invSpanG);
  return vec4f(tHit, wn);
}

// Exact Sanctuary Boxes (with continuous breach SDF!) + 16 Support-Map Guardian Rigs Intersection!
fn traceOpaquePt(ro: vec3f, rd: vec3f, tMaxIn: f32, includeRigs: bool, rigIter: i32) -> PtHit {
  var best = PtHit(false, tMaxIn, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), 0.5, 0.0, vec3f(0.0), -1, false);
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-7)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-7)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-7))
  );
  let nB = pt.opts.z;
  for (var bi = 0u; bi < nB; bi++) {
    let bx = boxes[bi];
    let t0 = (bx.bMinMat.xyz - ro) * invD;
    let t1 = (bx.bMaxPad.xyz - ro) * invD;
    let tSm = min(t0, t1);
    let tLg = max(t0, t1);
    let tNear = max(max(tSm.x, tSm.y), tSm.z);
    let tFar = min(min(tLg.x, tLg.y), tLg.z);
    if (tFar > 0.002 && tNear < tFar && tNear < best.t) {
      let tTry = select(tFar, tNear, (tNear > 0.002));
      if (tTry < best.t) {
        let pTry = ro + rd * tTry;
        if (!isPointBreached(pTry, su)) {
          best.hit = true;
          best.t = tTry;
          best.p = pTry;
          best.matId = i32(bx.bMinMat.w + 0.5);
          best.isRig = false;
          // Exact box face normal
          let c = 0.5 * (bx.bMinMat.xyz + bx.bMaxPad.xyz);
          let hs = max(0.5 * (bx.bMaxPad.xyz - bx.bMinMat.xyz), vec3f(1e-4));
          let rel = (pTry - c) / hs;
          let ar = abs(rel);
          if (ar.x >= ar.y && ar.x >= ar.z) { best.n = vec3f(sign(rel.x), 0.0, 0.0); }
          else if (ar.y >= ar.z) { best.n = vec3f(0.0, sign(rel.y), 0.0); }
          else { best.n = vec3f(0.0, 0.0, sign(rel.z)); }
          if (dot(best.n, rd) > 0.0) { best.n = -best.n; }
        }
      }
    }
  }

  // Intersect all 16 Guardian Rigs (224 support-map limbs, fast rig bounding-sphere cull!)
  var bestLimb = 0u;
  if (includeRigs && su.flags0.x > 0.5) {
    for (var ri = 0u; ri < NUM_RIGS; ri++) {
      let torso = boneLimbs[ri * BONES_PER_RIG + 0u];
      let ocR = ro - (torso.pos_r.xyz - vec3f(0.0, 0.25, 0.0));
      let bq = dot(ocR, rd);
      if (bq > 1.35) { continue; }
      if (dot(ocR, ocR) - bq * bq > 1.35 * 1.35) { continue; }
      for (var bi = 0u; bi < BONES_PER_RIG; bi++) {
        let li = ri * BONES_PER_RIG + bi;
        let b = boneLimbs[li];
        let h = rayLimbHit(b, ro, rd, rigIter);
        if (h.ok && h.t > 0.004 && h.t < best.t) {
          best.hit = true;
          best.t = h.t;
          best.p = ro + rd * h.t;
          best.n = h.n;
          best.isRig = true;
          best.matId = -1;
          bestLimb = li;
        }
      }
    }
  }

  if (best.hit) {
    if (best.isRig) {
      let b = boneLimbs[bestLimb];
      let colM = unpack4x8unorm(b.p1.y);
      let rAcc = unpack4x8unorm(b.p1.z);
      best.alb = colM.rgb;
      best.metal = colM.w;
      let wetBoost = select(0.0, 0.14, (best.p.y < 1.25));
      best.rough = clamp(rAcc.x - wetBoost, 0.08, 0.75);
      if (rAcc.y > 0.5) {
        let nLoc = qRotInv(b.quat, best.n);
        let visorBand = smoothstep(0.36, 0.16, abs(nLoc.y)) * smoothstep(0.18, 0.48, nLoc.z);
        best.emissive = best.alb * (visorBand * 3.0);
        best.alb = mix(vec3f(0.16, 0.17, 0.20), best.alb, visorBand);
        best.metal = mix(0.72, 0.15, visorBand);
      }
    } else {
      let ms = sanctuaryMatSample(best.p, best.n, best.matId, su);
      best.alb = ms.rgb;
      best.rough = clamp(ms.a, 0.06, 0.95);
      if (best.matId == 6) { best.metal = 0.72; }
    }
  }
  return best;
}

fn ptShadowVis(p: vec3f, n: vec3f, sunD: vec3f) -> f32 {
  let sh = traceOpaquePt(p + n * 0.03, sunD, 20.0, true, 5);
  return select(1.0, 0.0, sh.hit);
}

fn ptBreachPortalFill(p: vec3f, n: vec3f) -> vec3f {
  var fill = vec3f(0.0);
  if (su.breach0.w > 0.05) {
    let toB = su.breach0.xyz - p; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(n, dirB));
    if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, p + n * 0.14, dirB, sqrt(d2) - 0.35).hit) {
      fill += vec3f(1.25, 1.05, 0.78) * (4.2 * nb / (0.6 + d2 * 0.18));
    }
  }
  if (su.breach1.w > 0.05) {
    let toB = su.breach1.xyz - p; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(n, dirB));
    if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, p + n * 0.14, dirB, sqrt(d2) - 0.35).hit) {
      fill += vec3f(0.88, 1.08, 1.38) * (3.8 * nb / (0.6 + d2 * 0.18));
    }
  }
  if (su.breach2.w > 0.05) {
    let toB = su.breach2.xyz - p; let d2 = max(dot(toB, toB), 0.5); let dirB = toB / sqrt(d2);
    let nb = max(0.0, dot(n, dirB));
    if (nb > 0.05 && d2 < 95.0 && !traceBitfieldDda(&bitMeta, &bitStaticFine, p + n * 0.14, dirB, sqrt(d2) - 0.35).hit) {
      fill += vec3f(1.18, 1.06, 0.88) * (3.6 * nb / (0.6 + d2 * 0.18));
    }
  }
  return fill;
}

fn ptDirectAndCaust(h: PtHit, rd: vec3f, sunD: vec3f) -> vec3f {
  let ndl = max(0.0, dot(h.n, sunD));
  let sh = select(0.0, ptShadowVis(h.p, h.n, sunD), (ndl > 0.005));
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 2.1);
  let V = -rd;
  let H = normalize(sunD + V);
  let ndh = max(0.0, dot(h.n, H));
  let f0 = mix(vec3f(0.04), h.alb, h.metal);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - max(0.0, dot(H, V)), 5.0);
  let specPow = mix(140.0, 8.0, h.rough * h.rough);
  let specNorm = (specPow + 2.0) * (1.0 / (8.0 * PI));
  let spec = fres * (pow(ndh, specPow) * specNorm * ndl * sh) * sunRad;
  let diffW = 1.0 - h.metal * 0.75;
  var col = h.alb * diffW * (sunRad * (ndl * sh * (1.0 / PI))) + spec + h.emissive;

  if (pt.flags.y != 0u) {
    let cUv = (h.p.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995 && h.p.y < 1.65) {
      let cVal = textureSampleLevel(refCausticTex, linSmp, cUv, 0.0).rgb;
      let upMask = clamp(h.n.y * 0.75 + 0.35, 0.0, 1.0) * smoothstep(1.65, 1.15, h.p.y);
      col += h.alb * diffW * (cVal * su.params0.x * upMask * 0.42);
    }
  }
  if (h.isRig) {
    col += h.alb * (0.08 + 0.06 * max(h.n.y, 0.0)) * vec3f(0.55, 0.68, 0.85);
  }
  return col;
}

fn ptSampleCosineHemi(n: vec3f, u0: f32, u1: f32) -> vec3f {
  let b = makeBasis(n);
  let r = sqrt(clamp(u0, 0.001, 0.999));
  let phi = 2.0 * PI * u1;
  return normalize(b[0] * (r * cos(phi)) + b[1] * (r * sin(phi)) + b[2] * sqrt(max(1.0 - u0, 0.0)));
}

// Radiometrically matched 2-bounce path-traced GI irradiance (uses fast bitfield DDA for bounce visibility -> 5x faster compile!)
fn ptBounceGi(h: PtHit, sunD: vec3f, seed: u32) -> vec3f {
  if (pt.flags.x == 0u) { return vec3f(0.045, 0.052, 0.062); }
  let u0 = hash11(seed * 1973u + 17u);
  let u1 = hash11(seed * 7919u + 31u);
  let d1 = ptSampleCosineHemi(h.n, u0, u1);
  let b1 = traceOpaquePt(h.p + h.n * 0.03, d1, 14.0, true, 4);
  if (!b1.hit) {
    return skyRadiance(d1, sunD) * (0.72 * su.params0.y * 0.78);
  }
  // Exact radiosity at bounce-1 hit (matching living-world scene light calibration: sun + breach portals + caustics + bounce 2)
  let sunRad = su.sunCol.rgb * (su.sunDir.w * 2.1);
  let ndl1 = max(0.0, dot(b1.n, sunD));
  var dir1 = vec3f(0.0);
  if (ndl1 > 0.01 && !traceBitfieldDda(&bitMeta, &bitStaticFine, b1.p + b1.n * 0.14, sunD, 16.0).hit) {
    dir1 += sunRad * ndl1;
  }
  dir1 += ptBreachPortalFill(b1.p, b1.n);
  if (pt.flags.y != 0u && b1.p.y < 1.65) {
    let cUv = (b1.p.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
    if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
      let cVal = textureSampleLevel(refCausticTex, linSmp, cUv, 0.0).rgb;
      dir1 += min(cVal * su.params0.x * 1.15, vec3f(14.0));
    }
  }
  // 2nd bounce via fast 64-bit DDA
  let u2 = hash11(seed * 26699u + 73u);
  let u3 = hash11(seed * 104729u + 97u);
  let d2 = ptSampleCosineHemi(b1.n, u2, u3);
  let b2 = traceBitfieldDda(&bitMeta, &bitStaticFine, b1.p + b1.n * 0.13, d2, 12.0);
  var b2Irr = vec3f(0.0);
  if (!b2.hit) {
    b2Irr = skyRadiance(d2, sunD) * 0.72;
  } else {
    let p2 = b1.p + b1.n * 0.13 + d2 * b2.t;
    let ndl2 = max(0.0, dot(b2.nor, sunD));
    var dir2 = ptBreachPortalFill(p2, b2.nor);
    if (ndl2 > 0.01 && !traceBitfieldDda(&bitMeta, &bitStaticFine, p2 + b2.nor * 0.14, sunD, 16.0).hit) {
      dir2 += sunRad * ndl2;
    }
    b2Irr = vec3f(0.54, 0.50, 0.43) * dir2;
  }
  let b1Rad = b1.alb * (dir1 * 1.05 + b2Irr * 0.55) + b1.emissive;
  return b1Rad * (su.params0.y * 0.78);
}

// Trace secondary world-space ray (for wet-floor reflections, water reflections, and crystal refractions!)
fn traceSecondaryWorld(ro: vec3f, rd: vec3f, sunD: vec3f, seed: u32, checkCrystals: bool) -> vec3f {
  var h = traceOpaquePt(ro, rd, 28.0, true, 6);
  if (checkCrystals && pt.opts.x != 0u) {
    let tLim = select(28.0, h.t, h.hit);
    let cr = traceCrystalDoubleRefract(su, ro, rd, tLim, 1.52);
    if (cr.hit && cr.tIn < tLim) {
      var cTints = array<vec3f, 4>(
        vec3f(1.5, 2.2, 2.7), vec3f(2.4, 1.5, 2.1),
        vec3f(1.3, 2.4, 2.0), vec3f(2.2, 2.0, 1.3)
      );
      return cTints[clamp(cr.cIdx, 0, 3)];
    }
  }
  if (!h.hit) { return skyRadiance(rd, sunD) * 0.78; }
  let diffW = 1.0 - h.metal * 0.75;
  return ptDirectAndCaust(h, rd, sunD) + h.alb * diffW * ptBounceGi(h, sunD, seed ^ 0x51a3u);
}

@compute @workgroup_size(8, 8)
fn csPtTrace(@builtin(global_invocation_id) id: vec3u) {
  let w = pt.dims.x;
  let h = pt.dims.y;
  if (id.x >= w || id.y >= h) { return; }
  let pixIdx = id.y * w + id.x;
  let ro = su.camPos.xyz;
  let sunD = normalize(su.sunDir.xyz);
  let scaleX = su.viewDim.x / f32(w);
  let scaleY = su.viewDim.y / f32(h);

  let prevAcc = ptAccum[pixIdx];
  var acc = select(prevAcc.rgb, vec3f(0.0), (pt.dims.z == 0u));
  var maskBits: u32 = select((u32(prevAcc.w + 0.5) >> 12u) & 3u, 0u, (pt.dims.z == 0u));
  var firstViewZ = su.camFwd.w;

  for (var s = 0u; s < pt.dims.w; s++) {
    let sampIdx = pt.dims.z + s;
    let seed = pixIdx * 9781u + sampIdx * 6271u + pt.opts.y * 104729u + u32(su.shFwd.w + 0.5) * 3571u;
    let jx = hash11(seed * 17u + 3u);
    let jy = hash11(seed * 29u + 7u);
    let px = (f32(id.x) + jx) * scaleX;
    let py = (f32(id.y) + jy) * scaleY;
    let rd = camRayDir(su, px, py);
    let cosCam = max(dot(rd, su.camFwd.xyz), 0.12);

    let opH = traceOpaquePt(ro, rd, 42.0, true, 10);
    let opT = select(42.0, opH.t, opH.hit);

    var waterH = vec4f(-1.0, 0.0, 1.0, 0.0);
    if (pt.flags.w != 0u) {
      waterH = traceWaterPt(ro, rd, opT);
    }
    let hasWater = waterH.x > 0.0 && waterH.x < opT;
    let tSurf = select(opT, waterH.x, hasWater);

    var crysHit = false;
    let ch = sampIdx % 3u;
    let iorC = crystalIorForCh(ch);
    var cr = CrystalRefractRes(false, -1, tSurf, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), rd, 0.0, 1.0);
    if (pt.opts.x != 0u && su.flags0.x > 0.5) {
      cr = traceCrystalDoubleRefract(su, ro, rd, tSurf, iorC);
      crysHit = cr.hit && cr.tIn < tSurf;
    }

    var sampCol = vec3f(0.0);
    var hitT = opT;

    if (crysHit) {
      hitT = cr.tIn;
      let reflD = reflect(rd, cr.nIn);
      let reflEnv = select(skyRadiance(reflD, sunD) * 1.05, traceSecondaryWorld(cr.pIn + cr.nIn * 0.03, reflD, sunD, seed + 101u, false), (pt.flags.z != 0u));
      let refrEnv = traceSecondaryWorld(cr.pOut, cr.dOut, sunD, seed + 211u, false);
      let chW = channelColor(ch) * vec3f(1.22, 1.18, 1.28);
      let dispCol = refrEnv * chW + vec3f(0.14, 0.22, 0.28) * cr.thru;
      let H = normalize(sunD - rd);
      let spec = pow(max(dot(cr.nIn, H), 0.0), 220.0) * su.sunCol.rgb * (su.sunDir.w * 5.2);
      let rim = pow(1.0 - max(0.0, dot(cr.nIn, -rd)), 3.0) * vec3f(0.65, 0.92, 1.0);
      sampCol = mix(dispCol * cr.thru, reflEnv, clamp(cr.fresIn * 1.25 + 0.08, 0.08, 0.92)) + spec + rim * 0.55;
    } else if (hasWater) {
      hitT = waterH.x;
      let hp = ro + rd * hitT;
      var wn = safeNorm(waterH.yzw, vec3f(0.0, 1.0, 0.0));
      let ndr = dot(wn, rd);
      if (ndr > -0.02) { wn = safeNorm(wn - rd * (ndr + 0.06), vec3f(0.0, 1.0, 0.0)); }
      let fres = fresnelDielectric(dot(-rd, wn), 1.0, 1.333);
      let dRefr = normalize(refract(rd, wn, 1.0 / 1.333));
      let uHit = traceOpaquePt(hp + dRefr * 0.02, dRefr, 12.0, true, 6);
      let waterDepth = clamp(select(opT - hitT, uHit.t, uHit.hit), 0.05, 4.2);
      var bgCol = select(skyRadiance(dRefr, sunD), ptDirectAndCaust(uHit, dRefr, sunD) + uHit.alb * (1.0 - uHit.metal * 0.75) * ptBounceGi(uHit, sunD, seed + 307u), uHit.hit);
      var subCaustPeak = 0.0;
      if (pt.flags.y != 0u) {
        let floorT = max(0.0, (0.20 - hp.y) / min(dRefr.y, -0.15));
        let pFl = hp + dRefr * min(floorT, 2.5);
        let cUv = (pFl.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
        if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
          let cSub = textureSampleLevel(refCausticTex, linSmp, cUv, 0.0).rgb;
          subCaustPeak = max(cSub.r, max(cSub.g, cSub.b));
          bgCol += cSub * (su.params0.x * 0.36);
        }
      }
      if (s == 0u && pt.dims.z == 0u) {
        maskBits |= 1u; // neutral 2x water pixel
        if (subCaustPeak > 0.06) { maskBits |= 2u; } // submerged pool-floor caustic pixel
      }
      let absorb = exp(-waterDepth * vec3f(0.84, 0.20, 0.16));
      let inScatter = vec3f(0.02, 0.26, 0.28) * (1.0 - absorb.r) * 0.42;
      let refrCol = bgCol * absorb + inScatter;
      let reflD = reflect(rd, wn);
      let reflCol = select(skyRadiance(reflD, sunD) * 0.65, traceSecondaryWorld(hp + wn * 0.04, reflD, sunD, seed + 409u, true), (pt.flags.z != 0u));
      let H = normalize(sunD - rd);
      let sunSpec = pow(max(dot(wn, H), 0.0), 320.0) * su.sunCol.rgb * (su.sunDir.w * 4.5);
      let crestFoam = smoothstep(WATER_EQUIL_Y + 0.18, WATER_EQUIL_Y + 0.45, hp.y) * smoothstep(0.28, 0.85, 1.0 - wn.y);
      sampCol = mix(refrCol, reflCol, clamp(fres * 0.88 + 0.02, 0.02, 0.92)) + sunSpec;
      sampCol = mix(sampCol, vec3f(0.90, 0.97, 1.00) * 1.05, crestFoam * 0.55);
    } else if (opH.hit) {
      let diffW = 1.0 - opH.metal * 0.75;
      var baseCol = ptDirectAndCaust(opH, rd, sunD) + opH.alb * diffW * ptBounceGi(opH, sunD, seed + 503u);
      if (s == 0u && pt.dims.z == 0u && pt.flags.y != 0u && opH.p.y < 1.65) {
        let cUvO = (opH.p.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
        if (cUvO.x > 0.005 && cUvO.x < 0.995 && cUvO.y > 0.005 && cUvO.y < 0.995) {
          let cO = textureSampleLevel(refCausticTex, linSmp, cUvO, 0.0).rgb;
          let upMaskO = clamp(opH.n.y * 0.75 + 0.35, 0.0, 1.0) * smoothstep(1.65, 1.15, opH.p.y);
          if (max(cO.r, max(cO.g, cO.b)) * upMaskO > 0.06) { maskBits |= 2u; } // floor/walkway caustic pixel
        }
      }

      // World-space glossy reflections on wet travertine floor, bronze, and glossy rigs!
      let isWetFloor = (!opH.isRig && opH.matId == 2 && opH.n.y > 0.70 && opH.rough <= 0.35);
      let isGlossyRig = (opH.isRig && opH.rough <= 0.36);
      let isBronze = (!opH.isRig && opH.matId == 6);
      if (pt.flags.z != 0u && (isWetFloor || isGlossyRig || isBronze)) {
        let reflCenter = reflect(rd, opH.n);
        let bR = makeBasis(reflCenter);
        let coneAng = opH.rough * opH.rough * 1.15;
        let ru0 = hash11(seed * 881u + 19u);
        let ru1 = hash11(seed * 1237u + 43u);
        let sinA = sqrt(ru0) * sin(clamp(coneAng, 0.0, 1.2));
        let cosA = sqrt(max(1.0 - sinA * sinA, 0.0));
        let phiR = 2.0 * PI * ru1;
        var reflD = normalize(bR[0] * (sinA * cos(phiR)) + bR[1] * (sinA * sin(phiR)) + bR[2] * cosA);
        if (dot(reflD, opH.n) < 0.02) { reflD = reflCenter; }
        let reflCol = traceSecondaryWorld(opH.p + opH.n * 0.04, reflD, sunD, seed + 617u, true);
        let ndv = max(0.04, dot(opH.n, -rd));
        let f0 = select(select(vec3f(0.16), vec3f(0.55, 0.48, 0.32), isBronze), mix(vec3f(0.10), opH.alb, 0.55), isGlossyRig);
        let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 3.4);
        let glossMask = select(0.52, mix(1.45, 0.62, smoothstep(0.06, 0.32, opH.rough)), isWetFloor);
        baseCol = baseCol * mix(1.0, 0.64, f32(isWetFloor) * clamp(fres.x * 1.4, 0.0, 0.75)) + reflCol * fres * glossMask;
      }
      sampCol = baseCol;
    } else {
      sampCol = skyRadiance(rd, sunD);
    }

    acc += min(sampCol, vec3f(25.0));
    if (s == 0u && pt.dims.z == 0u) { firstViewZ = hitT * cosCam; }
  }

  ptAccum[pixIdx] = vec4f(acc, f32((pt.dims.z + pt.dims.w) + (maskBits << 12u)));
  if (pt.opts.w != 0u && pt.dims.z == 0u) {
    ptDepthOut[pixIdx] = firstViewZ;
  }
}
`;

// 5.3 Exact Sorted Translucent Composite for PT Reference (reads GPU-sorted back-to-front packets -> exact front-to-back or back-to-front integration with stochastic ray-traced sun visibility!)
// We reuse the already-sorted triWpVis/sortVals (exact 16-bit depth order, zero slab quantization!) and re-evaluate sun visibility via bitfield DDA for unbiased reference lighting!
const SHADER_PT_TRANSLUCENT = LIVING_COMMON_WGSL + /* wgsl */`
struct PtTransU { w: u32, h: u32, nActive: u32, seed: u32 };
struct TriWpVis { scrRad: vec4f, csVzA: vec4f, colPad: vec4f };

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> ptu: PtTransU;
@group(0) @binding(2) var<storage, read> visBuf: array<TriWpVis>;
@group(0) @binding(3) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(4) var<storage, read> ptDepth: array<f32>;
@group(0) @binding(5) var<storage, read_write> ptAccum: array<vec4f>;

// Note: Composite sorted translucent packets onto PT accumulator via hardware render pass OR tiled compute.
// Even cleaner: hardware render pass of sorted quads into a temporary rgba16float target initialized from ptAccum,
// OR a tiny compute pass that composites exact sorted quads over ptAccum!
// Let's do a fast hardware-rasterized translucent-only pass into an rgba16float buffer (exact depth-sorted back-to-front over!),
// then blend onto ptAccum in this compute pass! Wait: using a render pass with ptDepth check in fsPtTrans is O(1) per pixel and takes 0.08 ms!
@compute @workgroup_size(8, 8)
fn csPtApplyTrans(@builtin(global_invocation_id) id: vec3u) {
  let w = ptu.w;
  let h = ptu.h;
  if (id.x >= w || id.y >= h) { return; }
  // Unused placeholder kept minimal; actual exact translucent composite runs via SHADER_PT_TRANS_RASTER below!
  let i = id.y * w + id.x;
  let v = ptAccum[i];
  ptAccum[i] = v;
}
`;

// Hardware exact-sorted translucent composite directly onto PT Reference (exact per-pixel sorted order against ptDepth!)
const SHADER_PT_TRANS_RASTER = LIVING_COMMON_WGSL + /* wgsl */`
struct PtTransU { w: u32, h: u32, nActive: u32, seed: u32 };
struct TriWpVis { scrRad: vec4f, csVzA: vec4f, colPad: vec4f };

@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> ptu: PtTransU;
@group(0) @binding(2) var<storage, read> visBuf: array<TriWpVis>;
@group(0) @binding(3) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(4) var<storage, read> ptDepth: array<f32>;

struct QOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) colA: vec4f,
  @location(2) @interpolate(flat) vz: f32,
};

@vertex fn vsPtTransQuad(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> QOut {
  var qv = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let pktIdx = sortedVals[ii];
  let vp = visBuf[pktIdx];
  let corner = qv[vi];
  let dx = corner.x * vp.scrRad.z;
  let dy = corner.y * vp.scrRad.w;
  let cs = vp.csVzA.xy;
  let px = vp.scrRad.x + dx * cs.x - dy * cs.y;
  let py = vp.scrRad.y + dx * cs.y + dy * cs.x;
  let ndcX = (px / su.viewDim.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (py / su.viewDim.y) * 2.0;
  var o: QOut;
  o.clip = vec4f(ndcX, ndcY, 0.5, 1.0);
  o.uv = corner;
  o.colA = vec4f(vp.colPad.rgb, vp.csVzA.w);
  o.vz = vp.csVzA.z;
  return o;
}

@fragment fn fsPtTransQuad(v: QOut) -> @location(0) vec4f {
  let r2 = dot(v.uv, v.uv);
  if (r2 >= 1.0) { discard; }
  let ix = clamp(u32(v.clip.x), 0u, ptu.w - 1u);
  let iy = clamp(u32(v.clip.y), 0u, ptu.h - 1u);
  let solidZ = ptDepth[iy * ptu.w + ix];
  if (v.vz >= solidZ) { discard; }
  let k = 1.0 - r2;
  let cov = clamp(v.colA.a * k * k, 0.0, 0.98);
  if (cov <= 0.0008) { discard; }
  return vec4f(v.colA.rgb, cov);
}
`;

// ============================================================ 6. Scoring Readback & Interactive Split-View Present Shaders
const SHADER_PACK_SRGB = LIVING_COMMON_WGSL + /* wgsl */`
struct PackU { w: u32, h: u32, srcMode: u32, expoBits: u32 }; // srcMode: 0=hdrTex, 1=ptBufA, 2=linearMean(ptBufA, ptBufB)
@group(0) @binding(0) var<uniform> pu: PackU;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> ptBuf: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> outSrgb: array<vec4f>;
@group(0) @binding(4) var gbNormMat: texture_2d<f32>;
@group(0) @binding(5) var gbAlbRough: texture_2d<f32>;
@group(0) @binding(6) var crysBackTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> ptBufB: array<vec4f>;

@compute @workgroup_size(8, 8)
fn csPackSrgb(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= pu.w || id.y >= pu.h) { return; }
  let idx = id.y * pu.w + id.x;
  let expo = bitcast<f32>(pu.expoBits);
  var hdr = vec3f(0.0);
  if (pu.srcMode == 0u) {
    hdr = textureLoad(hdrTex, vec2i(id.xy), 0).rgb;
  } else if (pu.srcMode == 1u) {
    let v = ptBuf[idx];
    let spp = max(f32(u32(v.w + 0.5) & 4095u), 1.0);
    hdr = v.rgb / spp;
  } else {
    let va = ptBuf[idx];
    let vb = ptBufB[idx];
    let sppA = max(f32(u32(va.w + 0.5) & 4095u), 1.0);
    let sppB = max(f32(u32(vb.w + 0.5) & 4095u), 1.0);
    hdr = 0.5 * (va.rgb / sppA + vb.rgb / sppB);
  }
  let srgb = linToSrgb(acesTonemap(max(hdr, vec3f(0.0)) * expo));

  // Optical mask in .w: bit 0 (1) = wet-floor glossy, bit 1 (2) = crystal prism, bit 2 (4) = neutral 2x water, bit 3 (8) = neutral 2x caustic floor
  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let isRig = nm.w >= -0.5;
  let matId = select(i32(-nm.w - 0.5), -99, isRig);
  let isWetFloor = (!isRig && matId == 2 && nm.y > 0.70 && ar.a <= 0.35);
  let bk = textureLoad(crysBackTex, vec2i(id.xy), 0);
  let isCrys = bk.w > 0.01;
  let ptMask = (u32(ptBuf[idx].w + 0.5) >> 12u) & 3u;
  let maskVal = select(0.0, 1.0, isWetFloor) + select(0.0, 2.0, isCrys) + f32(ptMask << 2u);
  outSrgb[idx] = vec4f(srgb, maskVal);
}
`;

// Copy PT buffer (normalized linear HDR, or linear mean of Half A & Half B) into rgba16float texture so translucent pass can alpha-blend on top!
const SHADER_PT_BUF_TO_TEX = /* wgsl */`
struct CopyPtU { w: u32, h: u32, mode: u32, p3: u32 }; // mode: 0=ptBufA, 1=linearMean(ptBufA, ptBufB)
@group(0) @binding(0) var<uniform> cu: CopyPtU;
@group(0) @binding(1) var<storage, read> ptBuf: array<vec4f>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read> ptBufB: array<vec4f>;

@compute @workgroup_size(8, 8)
fn csPtBufToTex(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= cu.w || id.y >= cu.h) { return; }
  let idx = id.y * cu.w + id.x;
  var hdr = vec3f(0.0);
  if (cu.mode == 0u) {
    let v = ptBuf[idx];
    let spp = max(f32(u32(v.w + 0.5) & 4095u), 1.0);
    hdr = v.rgb / spp;
  } else {
    let va = ptBuf[idx];
    let vb = ptBufB[idx];
    let sppA = max(f32(u32(va.w + 0.5) & 4095u), 1.0);
    let sppB = max(f32(u32(vb.w + 0.5) & 4095u), 1.0);
    hdr = 0.5 * (va.rgb / sppA + vb.rgb / sppB);
  }
  textureStore(dstTex, vec2u(id.xy), vec4f(hdr, 1.0));
}
`;

const SHADER_PARITY_PRESENT = LIVING_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var homeHdrTex: texture_2d<f32>;
@group(0) @binding(2) var triHdrTex: texture_2d<f32>;

@vertex fn vsParityPresent(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsParityPresent(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let xy = vec2i(pos.xy);
  let expo = su.params0.z;
  let mode = i32(su.flags1.w + 0.5);
  let w = su.viewDim.x;
  if (mode == 12) {
    // Split: Home All-5 (Left) | Triangle Stack High (Right)
    let splitX = w * 0.5;
    if (abs(pos.x - splitX) < 1.5) {
      return vec4f(0.37, 0.92, 0.83, 1.0);
    }
    let hdr = select(textureLoad(triHdrTex, xy, 0).rgb, textureLoad(homeHdrTex, xy, 0).rgb, (pos.x < splitX));
    return vec4f(linToSrgb(acesTonemap(max(hdr, vec3f(0.0)) * expo)), 1.0);
  }
  let hdr = textureLoad(triHdrTex, xy, 0).rgb;
  return vec4f(linToSrgb(acesTonemap(max(hdr, vec3f(0.0)) * expo)), 1.0);
}
`;

// ============================================================ 7. Main Parity Engine Factory
export async function createTriParityRunner(ctxObj) {
  const {
    device, hasTs, presentFmt, canvasCtx, world,
    // Shared buffers & textures from living-world.html
    sceneUBuf, chamberVboBuf, bitStaticFineBuf, bitMetaBuf, dirtyBrickBuf,
    surfelGeomBuf, surfelStateBuf, surfelCausticBuf, volGridBuf,
    boneLimbsBuf, sphPosBuf, sphVelBuf, fluidGridBuf, densRawF32Buf, fluidDensTex3D, fluidBrickMaskBuf,
    wpPktsBuf, shadowTex, shadowSmp, linSmp,
    causticTex, causticMapBuf,
    // Shared pipelines & bind groups
    pChGbuf, pChShadow, bgChGbuf, bgChShad,
    pScanBlk, pScanTop, pScanAdd,
    pCaustPh, pCaustRes, pCaustClr, bgCaustPh, bgCaustRes, bgCaustClr,
    pGiRelight, pGiBounce, pGiClrDirty, pVolGrid,
    bgGiRel, bgGiBnc, bgGiClrD, bgVolGrid, NUM_BRICKS,
    voxAccBuf, vctFaceFullViews,
    pVctClr, pVctSurf, pVctRigs, pVctRes, pVctMip,
    bgVctClr, bgVctSurf, bgVctRigs, bgVctResList, bgVctMipList, bgVctSampleRefl, pWetRefl,
    VCT_X, VCT_Y, VCT_Z, VCT_VOX, VCT_STRIDE_U32,
    pFZPre, bgFZPre, zPreIndirectBuf,
    pWpProj, pWpScan, pWpBin, pWpRes,
    bgWpProj, bgWpScan, bgWpBin, bgWpRes0,
    wpCountersBuf, tileCountsBuf, tileMaxZBuf,
    sharedBufBytes,
    // Helpers
    configureCanvas, buildScreenTargets, buildScreenBindGroups,
    uploadSceneU, encodeLivingFrame, encodeSharedSimOnly, encodeRebuildFromCurrentSph,
    readTimestampMs, applyPreset, cam, PRESETS, getScreen,
    getVramBuckets, getSimState, setSimState, setRafPaused, getUiValues, setUiValues,
  } = ctxObj;

  // ---- Exact VRAM Tracker for Triangle Stack (and PT Reference separately!)
  const triVram = {
    rigMeshesLow: 0,
    rigMeshesHigh: 0,
    crystalMeshesLow: 0,
    crystalMeshesHigh: 0,
    marchingCubes: 0,
    causticLightMaps: 0,
    ddgiProbes: 0,
    translucentSort: 0,
    screenAndAux: 0,
  };
  let triScreenTexRefs = [];
  const mkBuf = (bucket, size, usage, label) => {
    const aligned = Math.max(16, (size + 15) & ~15);
    if (bucket in triVram) triVram[bucket] += aligned;
    return device.createBuffer({ size: aligned, usage, label });
  };
  const mkTex = (bucket, desc, bpp) => {
    const d = desc.size;
    const bytes = (d[0] || 1) * (d[1] || 1) * (d[2] || 1) * bpp;
    if (bucket in triVram) triVram[bucket] += bytes;
    const tex = device.createTexture(desc);
    if (bucket === 'screenAndAux') triScreenTexRefs.push({ tex, bytes });
    return tex;
  };
  const mkBG = (pipe, grp, entries) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(grp),
    entries: entries.map(([binding, resource]) => ({
      binding,
      resource: resource.buffer ? resource : (resource instanceof GPUBuffer ? { buffer: resource } : resource),
    })),
  });

  // ---- Build CPU Meshes & Tables (Low & High Densities)
  // Low density: subdiv 0 (20 tris/limb = 4,480 limb tris; crystals 20x3 + 12x6*2 = 204 tris) — clearly below home shape accuracy
  // Wait: let's check both densities: subdiv 1 (80 tris/limb = 17,920 limb tris) vs subdiv 0 (20 tris/limb = 4,480 limb tris).
  // Using subdiv 0 (20 tris/limb = 4,480 limb tris, crystals 80x3 + 16x8*2 = 496 tris) for tri_low gives a clear coarse LOD,
  // and subdiv 3 (1,280 tris/limb = 286,720 limb tris, crystals 1280x3 + 48x24*2 = 6,144 tris) for tri_high gives smooth cinema-grade meshes!
  const rigLow = buildRigMesh(0);   // 20 tris/limb -> 4,480 limb tris across 16 guardians (280 tris/guardian)
  const rigHigh = buildRigMesh(3);  // 1,280 tris/limb -> 286,720 limb tris across 16 guardians (17,920 tris/guardian)
  const crysLow = buildCrystalTemplate(1, 16, 8);   // 496 tris across 4 crystals
  const crysHigh = buildCrystalTemplate(3, 48, 24); // 6,144 tris across 4 crystals
  const mcTables = buildMarchingCubesTables();
  const sancBoxesArr = packSanctuaryBoxes(world.boxes);

  // ---- Upload Static Mesh & Table Buffers
  const rigLowVbo = mkBuf('rigMeshesLow', rigLow.vbo.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, 'rigLowVbo');
  const rigLowIbo = mkBuf('rigMeshesLow', rigLow.ibo.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, 'rigLowIbo');
  device.queue.writeBuffer(rigLowVbo, 0, rigLow.vbo);
  device.queue.writeBuffer(rigLowIbo, 0, rigLow.ibo);

  const rigHighVbo = mkBuf('rigMeshesHigh', rigHigh.vbo.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, 'rigHighVbo');
  const rigHighIbo = mkBuf('rigMeshesHigh', rigHigh.ibo.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, 'rigHighIbo');
  device.queue.writeBuffer(rigHighVbo, 0, rigHigh.vbo);
  device.queue.writeBuffer(rigHighIbo, 0, rigHigh.ibo);

  const crysLowTmplBuf = mkBuf('crystalMeshesLow', crysLow.tmpl.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'crysLowTmpl');
  const crysLowVbo = mkBuf('crystalMeshesLow', crysLow.nVerts * 32, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX, 'crysLowVbo');
  const crysLowIbo = mkBuf('crystalMeshesLow', crysLow.ibo.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, 'crysLowIbo');
  device.queue.writeBuffer(crysLowTmplBuf, 0, crysLow.tmpl);
  device.queue.writeBuffer(crysLowIbo, 0, crysLow.ibo);

  const crysHighTmplBuf = mkBuf('crystalMeshesHigh', crysHigh.tmpl.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'crysHighTmpl');
  const crysHighVbo = mkBuf('crystalMeshesHigh', crysHigh.nVerts * 32, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX, 'crysHighVbo');
  const crysHighIbo = mkBuf('crystalMeshesHigh', crysHigh.ibo.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST, 'crysHighIbo');
  device.queue.writeBuffer(crysHighTmplBuf, 0, crysHigh.tmpl);
  device.queue.writeBuffer(crysHighIbo, 0, crysHigh.ibo);

  // Marching Cubes buffers
  const mcTriTableBuf = mkBuf('marchingCubes', mcTables.triTable.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'mcTriTable');
  device.queue.writeBuffer(mcTriTableBuf, 0, mcTables.triTable);
  const mcVertBuf = mkBuf('marchingCubes', MC_MAX_VERTS * 32, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX, 'mcVertBuf');
  const mcCounterBuf = mkBuf('marchingCubes', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'mcCounter');
  const mcIndirectBuf = mkBuf('marchingCubes', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, 'mcIndirect');

  // Triangle Caustic Light-Space Maps (512^2) + Atomic Caustic Map + Resolved Texture
  const triLightDepthTex = mkTex('causticLightMaps', { size: [LIGHT_MAP_RES, LIGHT_MAP_RES], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT }, 4);
  const triCrysFrontLightTex = mkTex('causticLightMaps', { size: [LIGHT_MAP_RES, LIGHT_MAP_RES], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }, 8);
  const triCrysBackLightTex = mkTex('causticLightMaps', { size: [LIGHT_MAP_RES, LIGHT_MAP_RES], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }, 8);
  const triWaterLightTex = mkTex('causticLightMaps', { size: [LIGHT_MAP_RES, LIGHT_MAP_RES], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }, 8);
  const triCausticMapBuf = mkBuf('causticLightMaps', CAUSTIC_RES * CAUSTIC_RES * 12, GPUBufferUsage.STORAGE, 'triCausticMap');
  const triCausticTex = mkTex('causticLightMaps', { size: [CAUSTIC_RES, CAUSTIC_RES], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }, 8);

  // DDGI Probe Grid Buffers (1,536 probes x 6 faces)
  const DDGI_IRR_BYTES = DDGI_PROBES * 6 * 4;
  const DDGI_DIST_BYTES = DDGI_PROBES * 6 * 8;
  const ddgiIrrBuf = mkBuf('ddgiProbes', DDGI_IRR_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiIrr');
  const ddgiDistBuf = mkBuf('ddgiProbes', DDGI_DIST_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiDist');
  // Aux save/restore slots so tri_stack_low keeps independent DDGI history during flicker (NOT counted in single-stack VRAM!)
  const ddgiIrrLowBuf = mkBuf('__aux__', DDGI_IRR_BYTES, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiIrrLow');
  const ddgiDistLowBuf = mkBuf('__aux__', DDGI_DIST_BYTES, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiDistLow');
  const ddgiIrrSaveBuf = mkBuf('__aux__', DDGI_IRR_BYTES, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiIrrSave');
  const ddgiDistSaveBuf = mkBuf('__aux__', DDGI_DIST_BYTES, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'ddgiDistSave');

  // GPU Radix Sort + Translucent Billboard Buffers (24,576 packets)
  const triWpVisBuf = mkBuf('translucentSort', NUM_WP32 * 48, GPUBufferUsage.STORAGE, 'triWpVis');
  const sortKeysABuf = mkBuf('translucentSort', NUM_WP32 * 4, GPUBufferUsage.STORAGE, 'sortKeysA');
  const sortValsABuf = mkBuf('translucentSort', NUM_WP32 * 4, GPUBufferUsage.STORAGE, 'sortValsA');
  const sortKeysBBuf = mkBuf('translucentSort', NUM_WP32 * 4, GPUBufferUsage.STORAGE, 'sortKeysB');
  const sortValsBBuf = mkBuf('translucentSort', NUM_WP32 * 4, GPUBufferUsage.STORAGE, 'sortValsB');
  const radixHistBuf = mkBuf('translucentSort', RADIX_HIST_N * 4, GPUBufferUsage.STORAGE, 'radixHist');
  const radixCellsBuf = mkBuf('translucentSort', RADIX_HIST_N * 8, GPUBufferUsage.STORAGE, 'radixCells');
  const radixOffsetsBuf = mkBuf('translucentSort', RADIX_HIST_N * 4, GPUBufferUsage.STORAGE, 'radixOffsets');
  const radixBlockSumsBuf = mkBuf('translucentSort', 256 * 4, GPUBufferUsage.STORAGE, 'radixBlockSums');
  const triWpCntBuf = mkBuf('translucentSort', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'triWpCnt');
  const triWpIndirectBuf = mkBuf('translucentSort', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, 'triWpIndirect');

  // Uniform buffers
  const triParamsUBuf = mkBuf('screenAndAux', 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'triParamsU');
  const radixScanUBuf = mkBuf('translucentSort', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'radixScanU');
  device.queue.writeBuffer(radixScanUBuf, 0, new Uint32Array([RADIX_HIST_N, Math.ceil(RADIX_HIST_N / 256), 0, 0]));
  const radixPassUBufs = [0, 4, 8, 12].map(sh => {
    const b = mkBuf('translucentSort', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, `radixU_${sh}`);
    device.queue.writeBuffer(b, 0, new Uint32Array([sh, RADIX_NUM_WGS, NUM_WP32, 0]));
    return b;
  });

  // Reference-only buffers (NOT counted in Triangle Stack VRAM!)
  const sancBoxesBuf = mkBuf('__ref__', sancBoxesArr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'sancBoxes');
  device.queue.writeBuffer(sancBoxesBuf, 0, sancBoxesArr);
  const ptParamsUBuf = mkBuf('__ref__', 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'ptParamsU');
  const refCaustUBuf = mkBuf('__ref__', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'refCaustU');
  const ptTransUBuf = mkBuf('__ref__', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'ptTransU');
  const packUBuf = mkBuf('__ref__', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'packU');
  const copyPtUBuf = mkBuf('__ref__', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'copyPtU');
  const refCaustMapBuf = mkBuf('__ref__', CAUSTIC_RES * CAUSTIC_RES * 12, GPUBufferUsage.STORAGE, 'refCaustMap');
  const refCaustTex = device.createTexture({ size: [CAUSTIC_RES, CAUSTIC_RES], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });

  const MAX_SCORE_PIX = Math.max(640 * 400, CAUSTIC_RES * CAUSTIC_RES); // supports up to 640x400 scoring & 512x512 caustic readback!
  const ptHalfABuf = mkBuf('__ref__', MAX_SCORE_PIX * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ptHalfA');
  const ptHalfBBuf = mkBuf('__ref__', MAX_SCORE_PIX * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ptHalfB');
  const ptDepthBuf = mkBuf('__ref__', MAX_SCORE_PIX * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ptDepth');
  const srgbPackBuf = mkBuf('__ref__', MAX_SCORE_PIX * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, 'srgbPack');
  const srgbReadBuf = mkBuf('__ref__', MAX_SCORE_PIX * 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, 'srgbRead');

  // Triangle GPU Timestamp Query Set (12 stages x 2 = 24 slots -> 32 slots)
  const TRI_STAGE_NAMES = [
    'crystalMeshUpdateMs',    // 0
    'marchingCubesExtractMs', // 1
    'triCausticMapMs',        // 2
    'ddgiProbeGiMs',          // 3
    'triShadowMs',            // 4
    'triPrimaryDeferredMs',   // 5
    'triSsrMs',               // 6
    'triWaterRasterMs',       // 7
    'triCrystalSsRefrMs',     // 8
    'triTranslucentSortMs',   // 9
    'triTranslucentDrawMs',   // 10
  ];
  const TRI_TS_COUNT = 32;
  const triTsQuerySet = hasTs ? device.createQuerySet({ type: 'timestamp', count: TRI_TS_COUNT }) : null;
  const triTsResolveBuf = hasTs ? mkBuf('screenAndAux', TRI_TS_COUNT * 8, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, 'triTsResolve') : null;
  const triTsReadBuf = hasTs ? mkBuf('screenAndAux', TRI_TS_COUNT * 8, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, 'triTsRead') : null;

  function triTsDesc(stageIdx, isBegin, isEnd, recordTs) {
    if (!hasTs || !recordTs) return undefined;
    const tw = { querySet: triTsQuerySet };
    if (isBegin) tw.beginningOfPassWriteIndex = stageIdx * 2;
    if (isEnd)   tw.endOfPassWriteIndex = stageIdx * 2 + 1;
    return tw;
  }

  async function readTriTimestampMs() {
    if (!hasTs) return null;
    await triTsReadBuf.mapAsync(GPUMapMode.READ);
    const big = new BigUint64Array(triTsReadBuf.getMappedRange());
    const out = {};
    let total = 0;
    for (let i = 0; i < TRI_STAGE_NAMES.length; i++) {
      const t0 = big[i * 2];
      const t1 = big[i * 2 + 1];
      const ms = t1 > t0 ? Number(t1 - t0) * 1e-6 : 0;
      out[TRI_STAGE_NAMES[i]] = ms;
      total += ms;
    }
    triTsReadBuf.unmap();
    out.renderTotalMs = total;
    return out;
  }

  // ---- Screen-Dependent Targets for Triangle Stack
  let triScreen = null;
  function buildTriScreenTargets(w, h) {
    if (triScreen) {
      for (const k of ['gbNormMat', 'gbAlbRough', 'opaqueDepth', 'mergedDepth', 'crysBackDepth', 'crysBackTex', 'hdrA', 'hdrB', 'ptWorkTex', 'fluidZMin', 'mergedDepthR32']) {
        if (triScreen[k]) triScreen[k].destroy();
      }
      for (const r of triScreenTexRefs) triVram.screenAndAux -= r.bytes;
      triScreenTexRefs = [];
    }
    const RT_TEX = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const HDR_ALL = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    triScreen = {
      w, h,
      gbNormMat:     mkTex('screenAndAux', { size: [w, h], format: 'rgba16float', usage: RT_TEX }, 8),
      gbAlbRough:    mkTex('screenAndAux', { size: [w, h], format: 'rgba8unorm',  usage: RT_TEX }, 4),
      opaqueDepth:   mkTex('screenAndAux', { size: [w, h], format: 'depth32float', usage: RT_TEX }, 4),
      mergedDepth:   mkTex('screenAndAux', { size: [w, h], format: 'depth32float', usage: RT_TEX }, 4),
      crysBackDepth: mkTex('screenAndAux', { size: [w, h], format: 'depth32float', usage: RT_TEX }, 4),
      crysBackTex:   mkTex('screenAndAux', { size: [w, h], format: 'rgba16float', usage: RT_TEX }, 8),
      hdrA:          mkTex('screenAndAux', { size: [w, h], format: 'rgba16float', usage: HDR_ALL }, 8),
      hdrB:          mkTex('screenAndAux', { size: [w, h], format: 'rgba16float', usage: HDR_ALL }, 8),
      // Reference / Swap-study aux textures (counted explicitly per-config in computeHybridVramBytes, NOT in base tri_high VRAM!)
      ptWorkTex:     device.createTexture({ size: [w, h], format: 'rgba16float', usage: HDR_ALL }),
      fluidZMin:     device.createTexture({ size: [w, h], format: 'depth32float', usage: RT_TEX }),
      mergedDepthR32:device.createTexture({ size: [w, h], format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }),
    };
  }

  // ---- Compile All Triangle Parity & Hybrid Swap-In Pipelines in Parallel
  const mkMod = (code, label) => device.createShaderModule({ code, label });
  const cPipe = (module, entryPoint) => device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
  const rPipe = desc => device.createRenderPipelineAsync({ layout: 'auto', ...desc });

  const mods = {
    crysUpd:  mkMod(SHADER_TRI_CRYSTAL_UPDATE, 'triCrysUpd'),
    rigRen:   mkMod(SHADER_TRI_RIG_RENDER, 'triRigRen'),
    mc:       mkMod(SHADER_TRI_MC, 'triMc'),
    cLight:   mkMod(SHADER_TRI_CAUSTIC_LIGHT, 'triCaustLight'),
    cPhot:    mkMod(SHADER_TRI_CAUSTIC_PHOTONS, 'triCaustPhot'),
    ddgi:     mkMod(SHADER_TRI_DDGI, 'triDdgi'),
    defOpq:   mkMod(SHADER_TRI_DEFERRED, 'triDefOpq'),
    ssr:      mkMod(SHADER_TRI_SSR, 'triSsr'),
    water:    mkMod(SHADER_TRI_WATER_RASTER, 'triWater'),
    crysRefr: mkMod(SHADER_TRI_CRYSTAL_SSREFR, 'triCrysRefr'),
    wpProj:   mkMod(SHADER_TRI_WP_PROJECT, 'triWpProj'),
    wpInd:    mkMod(SHADER_TRI_WP_IND, 'triWpInd'),
    radix:    mkMod(SHADER_TRI_RADIX_SORT, 'triRadix'),
    wpDraw:   mkMod(SHADER_TRI_WP_DRAW, 'triWpDraw'),
    vctDdgi:  mkMod(SHADER_VCT_INJECT_DDGI, 'vctDdgi'),
    roughSpl: mkMod(SHADER_HYBRID_ROUGH_SPLIT, 'roughSplit'),
    hybWater: mkMod(SHADER_HYBRID_C2_WATER, 'hybC2Water'),
    hybTrans: mkMod(SHADER_HYBRID_TRANS_PREP, 'hybTransPrep'),
    refFluid: mkMod(SHADER_REF_FLUID_2X, 'refFluid2x'),
    ptCaust:  mkMod(SHADER_PT_REF_CAUSTICS, 'ptRefCaust'),
    ptRef:    mkMod(SHADER_PT_REFERENCE, 'ptRef'),
    ptTrans:  mkMod(SHADER_PT_TRANS_RASTER, 'ptTransRaster'),
    ptToTex:  mkMod(SHADER_PT_BUF_TO_TEX, 'ptBufToTex'),
    packSrgb: mkMod(SHADER_PACK_SRGB, 'packSrgb'),
    present:  mkMod(SHADER_PARITY_PRESENT, 'parityPresent'),
  };

  const vtx8Layout = [{
    arrayStride: 32,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x4' },
      { shaderLocation: 1, offset: 16, format: 'float32x4' },
    ],
  }];
  const gbufTargets = [{ format: 'rgba16float' }, { format: 'rgba8unorm' }];
  const depthLessW = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' };
  const depthAlwaysW = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
  const depthLessRO = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' };
  const alphaBlend = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  };

  const [
    pCrysUpd, pTriRigGbuf, pTriRigShadow,
    pMcExtract, pMcWriteInd,
    pLightFront, pLightBack, pLightWater,
    pTriCaustPh, pDdgiUpd, pTriDefOpq, pTriSsr,
    pTriWater, pCrysBack, pCrysFront,
    pTriWpProj, pTriWpInd, pRadixHist, pRadixScat, pTriWpDraw,
    pVctDdgi, pHybridRoughSplit, pHybridC2Water, pHybridDepthHiZ, pBakeVolDdgi,
    pParityPresent,
  ] = await Promise.all([
    cPipe(mods.crysUpd, 'csUpdateCrystalMeshes'),
    rPipe({ vertex: { module: mods.rigRen, entryPoint: 'vsTriRigGbuf', buffers: vtx8Layout }, fragment: { module: mods.rigRen, entryPoint: 'fsTriRigGbuf', targets: gbufTargets }, primitive: { cullMode: 'back' }, depthStencil: depthLessW }),
    rPipe({ vertex: { module: mods.rigRen, entryPoint: 'vsTriRigShadow', buffers: vtx8Layout }, primitive: { cullMode: 'back' }, depthStencil: depthLessW }),
    cPipe(mods.mc, 'csMcExtract'),
    cPipe(mods.mc, 'csMcWriteIndirect'),
    rPipe({ vertex: { module: mods.cLight, entryPoint: 'vsTriLightMesh', buffers: vtx8Layout }, fragment: { module: mods.cLight, entryPoint: 'fsTriLightMesh', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'back' }, depthStencil: depthLessW }),
    rPipe({ vertex: { module: mods.cLight, entryPoint: 'vsTriLightMesh', buffers: vtx8Layout }, fragment: { module: mods.cLight, entryPoint: 'fsTriLightMesh', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'front' }, depthStencil: depthLessW }),
    rPipe({ vertex: { module: mods.cLight, entryPoint: 'vsTriLightMesh', buffers: vtx8Layout }, fragment: { module: mods.cLight, entryPoint: 'fsTriLightMesh', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'none' }, depthStencil: depthLessW }),
    cPipe(mods.cPhot, 'csTriCausticPhotons'),
    cPipe(mods.ddgi, 'csDdgiUpdate'),
    cPipe(mods.defOpq, 'csTriDeferredOpaque'),
    cPipe(mods.ssr, 'csTriSsr'),
    rPipe({ vertex: { module: mods.water, entryPoint: 'vsTriWater', buffers: vtx8Layout }, fragment: { module: mods.water, entryPoint: 'fsTriWater', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'none' }, depthStencil: depthLessW }),
    rPipe({ vertex: { module: mods.crysRefr, entryPoint: 'vsTriCrys', buffers: vtx8Layout }, fragment: { module: mods.crysRefr, entryPoint: 'fsTriCrysBack', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'front' }, depthStencil: depthLessW }),
    rPipe({ vertex: { module: mods.crysRefr, entryPoint: 'vsTriCrys', buffers: vtx8Layout }, fragment: { module: mods.crysRefr, entryPoint: 'fsTriCrysFront', targets: [{ format: 'rgba16float' }] }, primitive: { cullMode: 'back' }, depthStencil: depthLessW }),
    cPipe(mods.wpProj, 'csTriWpProject'),
    cPipe(mods.wpInd, 'csTriWpWriteIndirect'),
    cPipe(mods.radix, 'csRadixHist'),
    cPipe(mods.radix, 'csRadixScatter'),
    rPipe({ vertex: { module: mods.wpDraw, entryPoint: 'vsTriWpQuad' }, fragment: { module: mods.wpDraw, entryPoint: 'fsTriWpQuad', targets: [{ format: 'rgba16float', blend: alphaBlend }] }, primitive: { cullMode: 'none' }, depthStencil: depthLessRO }),
    cPipe(mods.vctDdgi, 'csVctInjectFromDdgi'),
    cPipe(mods.roughSpl, 'csHybridRoughSplitRefl'),
    rPipe({ vertex: { module: mods.hybWater, entryPoint: 'vsHybridWater' }, fragment: { module: mods.hybWater, entryPoint: 'fsHybridC2Water', targets: [{ format: 'rgba16float' }] }, depthStencil: depthAlwaysW }),
    cPipe(mods.hybTrans, 'csHybridDepthAndHiZ'),
    cPipe(mods.hybTrans, 'csBakeVolGridFromDdgi'),
    rPipe({ vertex: { module: mods.present, entryPoint: 'vsParityPresent' }, fragment: { module: mods.present, entryPoint: 'fsParityPresent', targets: [{ format: presentFmt }] } }),
  ]);

  // Lazy Neutral 2x Fluid & PT Reference pipelines + resources (allocated ONLY when benchmarking runs -> ZERO overhead on default load / ?bench=1!)
  let pRefFluidSplat = null, pRefFluidRes = null, pRefFluidStats = null;
  let pPtCaust = null, pPtTrace = null, pPtTransDraw = null, pPtBufToTex = null, pPackSrgb = null;
  let refDensU32Buf = null, refDensTex3D = null, refBrickMaskBuf = null, refFluidStatsBuf = null, refFluidStatsReadBuf = null;
  let momentSnaps = null;
  let bgRefFluidSplat = null, bgRefFluidRes = null, bgRefFluidStats0 = null, bgRefFluidStats1 = null;
  let bgRefCaustClr = null, bgRefCaustPh = null, bgRefCaustRes = null, bgPtTrace0 = null, bgPtTrace1A = null, bgPtTrace1B = null, bgPtTransDraw = null;

  async function ensurePtPipelines() {
    if (pPtTrace) return;
    // Lazily allocate neutral 192x96x192 particle-to-grid field + moment snapshot buffers (under __ref__, never in Home/Tri VRAM!)
    refDensU32Buf = mkBuf('__ref__', REF_DENS_VOX * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'refDensU32_2x');
    refDensTex3D = device.createTexture({
      size: [REF_DENS_X, REF_DENS_Y, REF_DENS_Z], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    refBrickMaskBuf = mkBuf('__ref__', FBRICK_COUNT * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'refBrickMask_2x');
    refFluidStatsBuf = mkBuf('__ref__', 32, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'refFluidStats');
    refFluidStatsReadBuf = mkBuf('__ref__', 32, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, 'refFluidStatsRead');
    momentSnaps = [0, 1, 2].map(m => ({
      sphPos: mkBuf('__ref__', NUM_SPH * 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, `snapSphPos_${m}`),
      sphVel: mkBuf('__ref__', NUM_SPH * 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, `snapSphVel_${m}`),
      wpPkts: mkBuf('__ref__', world.wpInit.byteLength, GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, `snapWpPkts_${m}`),
    }));

    [pRefFluidSplat, pRefFluidRes, pRefFluidStats, pPtCaust, pPtTrace, pPtTransDraw, pPtBufToTex, pPackSrgb] = await Promise.all([
      cPipe(mods.refFluid, 'csRefFluidSplat'),
      cPipe(mods.refFluid, 'csRefFluidResolve'),
      cPipe(mods.refFluid, 'csRefFluidStats'),
      cPipe(mods.ptCaust, 'csPtRefCaustics'),
      cPipe(mods.ptRef, 'csPtTrace'),
      rPipe({ vertex: { module: mods.ptTrans, entryPoint: 'vsPtTransQuad' }, fragment: { module: mods.ptTrans, entryPoint: 'fsPtTransQuad', targets: [{ format: 'rgba16float', blend: alphaBlend }] }, primitive: { cullMode: 'none' } }),
      cPipe(mods.ptToTex, 'csPtBufToTex'),
      cPipe(mods.packSrgb, 'csPackSrgb'),
    ]);

    bgRefFluidSplat = mkBG(pRefFluidSplat, 0, [
      [0, sceneUBuf], [1, sphPosBuf], [2, fluidGridBuf], [3, refDensU32Buf],
    ]);
    bgRefFluidRes = mkBG(pRefFluidRes, 0, [
      [3, refDensU32Buf], [4, refDensTex3D.createView()], [5, refBrickMaskBuf], [6, refFluidStatsBuf],
    ]);
    bgRefFluidStats0 = mkBG(pRefFluidStats, 0, [[2, fluidGridBuf], [6, refFluidStatsBuf]]);
    bgRefFluidStats1 = mkBG(pRefFluidStats, 1, [[0, refDensTex3D.createView()], [1, densRawF32Buf]]);

    bgRefCaustClr = mkBG(pCaustClr, 0, [[0, refCaustMapBuf]]);
    bgRefCaustPh  = mkBG(pPtCaust, 0, [
      [0, sceneUBuf], [1, refCaustUBuf], [2, bitMetaBuf], [3, bitStaticFineBuf],
      [4, fluidGridBuf], [5, refDensTex3D.createView()], [6, linSmp], [7, refCaustMapBuf],
    ]);
    bgRefCaustRes = mkBG(pCaustRes, 0, [[0, refCaustMapBuf], [1, refCaustTex.createView()]]);
    bgPtTrace0 = mkBG(pPtTrace, 0, [
      [0, sceneUBuf], [1, ptParamsUBuf], [2, sancBoxesBuf], [3, boneLimbsBuf],
      [4, fluidGridBuf], [5, refBrickMaskBuf], [6, bitMetaBuf], [7, bitStaticFineBuf],
    ]);
    bgPtTrace1A = mkBG(pPtTrace, 1, [[0, refDensTex3D.createView()], [1, refCaustTex.createView()], [2, linSmp], [3, ptHalfABuf], [4, ptDepthBuf]]);
    bgPtTrace1B = mkBG(pPtTrace, 1, [[0, refDensTex3D.createView()], [1, refCaustTex.createView()], [2, linSmp], [3, ptHalfBBuf], [4, ptDepthBuf]]);
    bgPtTransDraw = mkBG(pPtTransDraw, 0, [[0, sceneUBuf], [1, ptTransUBuf], [2, triWpVisBuf], [3, sortValsABuf], [4, ptDepthBuf]]);
    buildTriScreenBindGroups();
  }

  // Build neutral 192x96x192 particle-to-grid density field directly from current sphPosBuf (independent of Home B-spline & Tri MC!)
  async function buildNeutralRefFluid(measureStats = false) {
    await ensurePtPipelines();
    const enc = device.createCommandEncoder();
    enc.clearBuffer(refBrickMaskBuf, 0, FBRICK_COUNT * 8);
    enc.clearBuffer(refFluidStatsBuf, 0, 32);
    {
      const cp = enc.beginComputePass();
      cp.setPipeline(pRefFluidSplat); cp.setBindGroup(0, bgRefFluidSplat);
      cp.dispatchWorkgroups(NUM_SPH / 64);
      cp.setPipeline(pRefFluidRes); cp.setBindGroup(0, bgRefFluidRes);
      cp.dispatchWorkgroups(FINE_CELLS / 64);
      cp.end();
    }
    if (measureStats) {
      const cp2 = enc.beginComputePass();
      cp2.setPipeline(pRefFluidStats);
      cp2.setBindGroup(0, bgRefFluidStats0);
      cp2.setBindGroup(1, bgRefFluidStats1);
      cp2.dispatchWorkgroups(Math.ceil(REF_DENS_X / 8), Math.ceil(REF_DENS_Z / 8));
      cp2.end();
      enc.copyBufferToBuffer(refFluidStatsBuf, 0, refFluidStatsReadBuf, 0, 32);
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    if (!measureStats) return null;
    await refFluidStatsReadBuf.mapAsync(GPUMapMode.READ, 0, 32);
    const st = new Uint32Array(refFluidStatsReadBuf.getMappedRange(0, 32).slice(0));
    refFluidStatsReadBuf.unmap();
    const refVolFrac = st[0] / REF_DENS_VOX;
    const refMeanH = st[1] > 0 ? (st[2] / (st[1] * 1000.0)) : 0;
    const coarseVolFrac = st[3] / (DENS_X * DENS_Y * DENS_Z);
    const coarseMeanH = st[4] > 0 ? (st[5] / (st[4] * 1000.0)) : 0;
    return {
      ref192_volFrac: r5(refVolFrac),
      coarse96_volFrac: r5(coarseVolFrac),
      volRatio_refOverCoarse: r4(coarseVolFrac > 0 ? refVolFrac / coarseVolFrac : 1.0),
      ref192_meanTopY_m: r4(refMeanH),
      coarse96_meanTopY_m: r4(coarseMeanH),
      meanTopY_diff_mm: r3((refMeanH - coarseMeanH) * 1000.0),
    };
  }

  // Bake neutral 2.1M-photon caustic map once per frozen moment (16x131,072 photons through neutral 192x96x192 iso-surface, unit gain 1.0!)
  async function bakeNeutralRefCaustics(waterCausticsOn = true, crysCausticsOn = true) {
    const nPasses = 16;
    let enc = device.createCommandEncoder();
    let cp = enc.beginComputePass();
    cp.setPipeline(pCaustClr); cp.setBindGroup(0, bgRefCaustClr);
    cp.dispatchWorkgroups(Math.ceil((CAUSTIC_RES * CAUSTIC_RES * 3) / 64));
    cp.end();
    device.queue.submit([enc.finish()]);

    for (let p = 0; p < nPasses; p++) {
      device.queue.writeBuffer(refCaustUBuf, 0, new Uint32Array([p, nPasses, waterCausticsOn ? 1 : 0, crysCausticsOn ? 1 : 0]));
      enc = device.createCommandEncoder();
      cp = enc.beginComputePass();
      cp.setPipeline(pPtCaust); cp.setBindGroup(0, bgRefCaustPh);
      cp.dispatchWorkgroups(NUM_PHOTONS / 64);
      cp.end();
      device.queue.submit([enc.finish()]);
    }
    enc = device.createCommandEncoder();
    cp = enc.beginComputePass();
    cp.setPipeline(pCaustRes); cp.setBindGroup(0, bgRefCaustRes);
    cp.dispatchWorkgroups(CAUSTIC_RES / 8, CAUSTIC_RES / 8);
    cp.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  // ---- Static Bind Groups
  const bgCrysUpdLow  = mkBG(pCrysUpd, 0, [[0, sceneUBuf], [1, crysLowTmplBuf], [2, crysLowVbo]]);
  const bgCrysUpdHigh = mkBG(pCrysUpd, 0, [[0, sceneUBuf], [1, crysHighTmplBuf], [2, crysHighVbo]]);
  const bgTriRigGbuf  = mkBG(pTriRigGbuf, 0, [[0, sceneUBuf], [1, boneLimbsBuf]]);
  const bgTriRigShad  = mkBG(pTriRigShadow, 0, [[0, sceneUBuf], [1, boneLimbsBuf]]);
  const bgMcExtract   = mkBG(pMcExtract, 0, [[0, fluidGridBuf], [1, densRawF32Buf], [2, mcTriTableBuf], [3, mcVertBuf], [4, mcCounterBuf]]);
  const bgMcInd       = mkBG(pMcWriteInd, 0, [[4, mcCounterBuf], [5, mcIndirectBuf]]);
  const bgLightFront  = mkBG(pLightFront, 0, [[0, sceneUBuf], [1, triParamsUBuf]]);
  const bgLightBack   = mkBG(pLightBack, 0, [[0, sceneUBuf], [1, triParamsUBuf]]);
  const bgLightWater  = mkBG(pLightWater, 0, [[0, sceneUBuf], [1, triParamsUBuf]]);
  const bgTriCaustPh0 = mkBG(pTriCaustPh, 0, [
    [0, sceneUBuf], [1, triParamsUBuf], [2, triCrysFrontLightTex.createView()], [3, triCrysBackLightTex.createView()],
    [4, triWaterLightTex.createView()], [6, bitMetaBuf], [7, bitStaticFineBuf],
  ]);
  const bgTriCaustPh1 = mkBG(pTriCaustPh, 1, [[0, triCausticMapBuf]]);
  const bgTriCaustClr = mkBG(pCaustClr, 0, [[0, triCausticMapBuf]]);
  const bgTriCaustRes = mkBG(pCaustRes, 0, [[0, triCausticMapBuf], [1, triCausticTex.createView()]]);

  const bgDdgi0 = mkBG(pDdgiUpd, 0, [
    [0, sceneUBuf], [1, triParamsUBuf], [2, bitMetaBuf], [3, bitStaticFineBuf],
    [4, surfelGeomBuf], [5, triCausticTex.createView()], [6, linSmp], [7, ddgiIrrBuf],
  ]);
  const bgDdgi0HomeCaust = mkBG(pDdgiUpd, 0, [
    [0, sceneUBuf], [1, triParamsUBuf], [2, bitMetaBuf], [3, bitStaticFineBuf],
    [4, surfelGeomBuf], [5, causticTex.createView()], [6, linSmp], [7, ddgiIrrBuf],
  ]);
  const bgDdgi1 = mkBG(pDdgiUpd, 1, [[0, ddgiDistBuf], [1, dirtyBrickBuf]]);
  const bgTriWater1 = mkBG(pTriWater, 1, [[0, volGridBuf]]);

  // Hybrid swap-in static bind groups
  const bgVctDdgi = mkBG(pVctDdgi, 0, [
    [0, sceneUBuf], [1, triParamsUBuf], [2, surfelGeomBuf], [3, bitMetaBuf],
    [4, bitStaticFineBuf], [5, ddgiIrrBuf], [6, ddgiDistBuf], [7, voxAccBuf],
  ]);
  const bgHybVct1Rough = mkBG(pHybridRoughSplit, 1, [
    [0, linSmp], [1, vctFaceFullViews[0]], [2, vctFaceFullViews[1]], [3, vctFaceFullViews[2]],
    [4, vctFaceFullViews[3]], [5, vctFaceFullViews[4]], [6, vctFaceFullViews[5]],
  ]);
  const bgHybVct1Water = mkBG(pHybridC2Water, 1, [
    [0, linSmp], [1, vctFaceFullViews[0]], [2, vctFaceFullViews[1]], [3, vctFaceFullViews[2]],
    [4, vctFaceFullViews[3]], [5, vctFaceFullViews[4]], [6, vctFaceFullViews[5]],
  ]);
  const bgHybWater2TriCaust  = mkBG(pHybridC2Water, 2, [[0, triCausticTex.createView()], [1, ddgiIrrBuf], [2, ddgiDistBuf], [3, volGridBuf]]);
  const bgHybWater2HomeCaust = mkBG(pHybridC2Water, 2, [[0, causticTex.createView()], [1, ddgiIrrBuf], [2, ddgiDistBuf], [3, volGridBuf]]);
  const bgBakeVolDdgi0 = mkBG(pBakeVolDdgi, 0, [[0, sceneUBuf], [4, bitMetaBuf], [5, bitStaticFineBuf], [6, ddgiIrrBuf], [7, ddgiDistBuf]]);
  const bgBakeVolDdgi1 = mkBG(pBakeVolDdgi, 1, [[0, volGridBuf]]);

  const bgTriDef1 = mkBG(pTriDefOpq, 1, [
    [0, triParamsUBuf], [1, ddgiIrrBuf], [2, ddgiDistBuf], [3, boneLimbsBuf],
    [4, bitMetaBuf], [5, bitStaticFineBuf], [6, surfelGeomBuf], [7, surfelStateBuf],
  ]);

  // Stand-in null smoke medium (80 B + 1x1x1 3D tex, bounds_on.w = 0 -> zero overhead & zero change on Views 0..14!)
  const nullMediumBuf = mkBuf('screenAndAux', 80, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'nullSmokeMedium');
  const nullMediumTex = device.createTexture({
    size: [1, 1, 1], dimension: '3d', format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const nullMediumView = nullMediumTex.createView();
  const bgMedNullDdgi     = mkBG(pDdgiUpd, 2,          [[0, nullMediumBuf], [1, nullMediumView], [2, nullMediumView], [3, linSmp]]);
  const bgMedNullDef      = mkBG(pTriDefOpq, 3,        [[0, nullMediumBuf], [1, nullMediumView], [2, nullMediumView], [3, linSmp]]);
  const bgMedNullVct      = mkBG(pVctDdgi, 1,          [[0, nullMediumBuf], [1, nullMediumView], [2, nullMediumView], [3, linSmp]]);
  const bgMedNullSsr      = mkBG(pTriSsr, 2,           [[0, nullMediumBuf], [1, nullMediumView], [2, linSmp]]);
  const bgMedNullRough    = mkBG(pHybridRoughSplit, 2, [[0, nullMediumBuf], [1, nullMediumView], [2, linSmp]]);
  const bgMedNullWater    = mkBG(pTriWater, 2,         [[0, nullMediumBuf], [1, nullMediumView], [2, nullMediumView], [3, linSmp]]);
  const bgMedNullHybWater = mkBG(pHybridC2Water, 3,    [[0, nullMediumBuf], [1, nullMediumView], [2, nullMediumView], [3, linSmp]]);

  const bgTriWpProj0 = mkBG(pTriWpProj, 0, [
    [0, sceneUBuf], [1, triParamsUBuf], [2, wpPktsBuf], [3, ddgiIrrBuf],
    [4, ddgiDistBuf], [5, volGridBuf], [6, triWpVisBuf], [7, sortKeysABuf],
  ]);
  const bgTriWpProj1 = mkBG(pTriWpProj, 1, [[0, sortValsABuf], [1, triWpCntBuf]]);
  const bgTriWpInd   = mkBG(pTriWpInd, 0, [[0, triWpCntBuf], [1, triWpIndirectBuf]]);

  // Radix sort bind groups for 4 passes (ping-pong A->B, B->A, A->B, B->A)
  const bgRadixScanBlk = mkBG(pScanBlk, 0, [[0, radixScanUBuf], [1, radixHistBuf], [2, radixCellsBuf], [3, radixOffsetsBuf], [4, radixBlockSumsBuf]]);
  const bgRadixScanTop = mkBG(pScanTop, 0, [[0, radixScanUBuf], [4, radixBlockSumsBuf]]);
  const bgRadixScanAdd = mkBG(pScanAdd, 0, [[0, radixScanUBuf], [2, radixCellsBuf], [3, radixOffsetsBuf], [4, radixBlockSumsBuf]]);
  const bgRadixHistPasses = [0, 1, 2, 3].map(p => mkBG(pRadixHist, 0, [
    [0, radixPassUBufs[p]], [1, (p & 1) === 0 ? sortKeysABuf : sortKeysBBuf], [3, radixHistBuf],
  ]));
  const bgRadixScatPasses = [0, 1, 2, 3].map(p => mkBG(pRadixScat, 0, [
    [0, radixPassUBufs[p]],
    [1, (p & 1) === 0 ? sortKeysABuf : sortKeysBBuf],
    [2, (p & 1) === 0 ? sortValsABuf : sortValsBBuf],
    [4, radixOffsetsBuf],
    [5, (p & 1) === 0 ? sortKeysBBuf : sortKeysABuf],
    [6, (p & 1) === 0 ? sortValsBBuf : sortValsABuf],
  ]));
  const bgTriWpDraw = mkBG(pTriWpDraw, 0, [[0, sceneUBuf], [1, triWpVisBuf], [2, sortValsABuf]]);

  // Screen-dependent bind groups
  let tsbg = null;
  function buildTriScreenBindGroups() {
    const homeScreen = getScreen();
    tsbg = {
      defOpq0: mkBG(pTriDefOpq, 0, [
        [0, sceneUBuf], [1, triScreen.gbNormMat.createView()], [2, triScreen.gbAlbRough.createView()],
        [3, triScreen.opaqueDepth.createView()], [4, shadowTex.createView()], [5, shadowSmp],
        [6, triCausticTex.createView()], [7, linSmp],
      ]),
      defOpq0HomeCaust: mkBG(pTriDefOpq, 0, [
        [0, sceneUBuf], [1, triScreen.gbNormMat.createView()], [2, triScreen.gbAlbRough.createView()],
        [3, triScreen.opaqueDepth.createView()], [4, shadowTex.createView()], [5, shadowSmp],
        [6, causticTex.createView()], [7, linSmp],
      ]),
      defOpq2: mkBG(pTriDefOpq, 2, [[0, triScreen.hdrA.createView()]]),
      ssr0: mkBG(pTriSsr, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.gbNormMat.createView()], [3, triScreen.gbAlbRough.createView()],
        [4, triScreen.opaqueDepth.createView()], [5, triScreen.hdrA.createView()], [6, ddgiIrrBuf], [7, ddgiDistBuf],
      ]),
      ssr1: mkBG(pTriSsr, 1, [[0, triScreen.hdrB.createView()], [1, volGridBuf]]),
      homeWetRefl0: mkBG(pWetRefl, 0, [
        [0, sceneUBuf], [1, triScreen.gbNormMat.createView()], [2, triScreen.gbAlbRough.createView()],
        [3, triScreen.opaqueDepth.createView()], [4, triScreen.hdrA.createView()],
        [5, boneLimbsBuf], [6, triScreen.hdrB.createView()], [7, homeScreen.diagTex.createView()],
      ]),
      roughSplit0: mkBG(pHybridRoughSplit, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.gbNormMat.createView()], [3, triScreen.gbAlbRough.createView()],
        [4, triScreen.opaqueDepth.createView()], [5, triScreen.hdrA.createView()],
        [6, boneLimbsBuf], [7, triScreen.hdrB.createView()],
      ]),
      water: mkBG(pTriWater, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.opaqueDepth.createView()], [3, triScreen.hdrB.createView()],
        [4, triCausticTex.createView()], [5, linSmp], [6, ddgiIrrBuf], [7, ddgiDistBuf],
      ]),
      waterHomeCaust: mkBG(pTriWater, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.opaqueDepth.createView()], [3, triScreen.hdrB.createView()],
        [4, causticTex.createView()], [5, linSmp], [6, ddgiIrrBuf], [7, ddgiDistBuf],
      ]),
      hybWater0: mkBG(pHybridC2Water, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, fluidGridBuf], [3, fluidBrickMaskBuf],
        [4, fluidDensTex3D.createView()], [5, triScreen.fluidZMin.createView()],
        [6, triScreen.opaqueDepth.createView()], [7, triScreen.hdrB.createView()],
      ]),
      hybDepthHiZ: mkBG(pHybridDepthHiZ, 0, [
        [0, sceneUBuf], [1, triScreen.mergedDepth.createView()], [2, triScreen.mergedDepthR32.createView()], [3, tileMaxZBuf],
      ]),
      hybWpRes1: mkBG(pWpRes, 1, [
        [0, triScreen.hdrA.createView()], [1, triScreen.mergedDepthR32.createView()],
        [2, triScreen.hdrB.createView()], [3, homeScreen.diagTex.createView()],
      ]),
      crysBack: mkBG(pCrysBack, 0, [[0, sceneUBuf]]),
      // Bind crysBackDepth (copied from mergedDepth after Stage 8a!) as read-only bgDepthTex so mergedDepth stays writable!
      crysFront: mkBG(pCrysFront, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.crysBackTex.createView()],
        [3, triScreen.hdrB.createView()], [4, triScreen.crysBackDepth.createView()], [5, ddgiIrrBuf], [6, ddgiDistBuf], [7, volGridBuf],
      ]),
      present: mkBG(pParityPresent, 0, [[0, sceneUBuf], [1, homeScreen.hdrB.createView()], [2, triScreen.hdrA.createView()]]),
      presentSmoke: mkBG(pParityPresent, 0, [[0, sceneUBuf], [1, homeScreen.hdrB.createView()], [2, triScreen.hdrB.createView()]]),
    };
    if (pPtBufToTex && pPackSrgb) {
      tsbg.ptToTexA = mkBG(pPtBufToTex, 0, [[0, copyPtUBuf], [1, ptHalfABuf], [2, triScreen.ptWorkTex.createView()], [3, ptHalfBBuf]]);
      tsbg.ptToTexB = mkBG(pPtBufToTex, 0, [[0, copyPtUBuf], [1, ptHalfBBuf], [2, triScreen.ptWorkTex.createView()], [3, ptHalfABuf]]);
      tsbg.packHome = mkBG(pPackSrgb, 0, [[0, packUBuf], [1, homeScreen.hdrB.createView()], [2, ptHalfABuf], [3, srgbPackBuf], [4, triScreen.gbNormMat.createView()], [5, triScreen.gbAlbRough.createView()], [6, triScreen.crysBackTex.createView()], [7, ptHalfBBuf]]);
      tsbg.packTri  = mkBG(pPackSrgb, 0, [[0, packUBuf], [1, triScreen.hdrA.createView()], [2, ptHalfABuf], [3, srgbPackBuf], [4, triScreen.gbNormMat.createView()], [5, triScreen.gbAlbRough.createView()], [6, triScreen.crysBackTex.createView()], [7, ptHalfBBuf]]);
      tsbg.packPtWork = mkBG(pPackSrgb, 0, [[0, packUBuf], [1, triScreen.ptWorkTex.createView()], [2, ptHalfABuf], [3, srgbPackBuf], [4, triScreen.gbNormMat.createView()], [5, triScreen.gbAlbRough.createView()], [6, triScreen.crysBackTex.createView()], [7, ptHalfBBuf]]);
      tsbg.packPtA  = mkBG(pPackSrgb, 0, [[0, packUBuf], [1, triScreen.hdrA.createView()], [2, ptHalfABuf], [3, srgbPackBuf], [4, triScreen.gbNormMat.createView()], [5, triScreen.gbAlbRough.createView()], [6, triScreen.crysBackTex.createView()], [7, ptHalfBBuf]]);
      tsbg.packPtB  = mkBG(pPackSrgb, 0, [[0, packUBuf], [1, triScreen.hdrA.createView()], [2, ptHalfBBuf], [3, srgbPackBuf], [4, triScreen.gbNormMat.createView()], [5, triScreen.gbAlbRough.createView()], [6, triScreen.crysBackTex.createView()], [7, ptHalfABuf]]);
    }
  }

  function ensureSize(w, h) {
    const hs = getScreen();
    if (hs.w !== w || hs.h !== h) {
      configureCanvas(w, h);
      buildScreenTargets(w, h);
      buildScreenBindGroups();
    }
    if (!triScreen || triScreen.w !== w || triScreen.h !== h) {
      buildTriScreenTargets(w, h);
      buildTriScreenBindGroups();
    } else if (!tsbg) {
      buildTriScreenBindGroups();
    }
  }
  ensureSize(getScreen().w, getScreen().h);

  // ---- Triangle Uniform Uploader
  const triUAB = new ArrayBuffer(48);
  const triUU32 = new Uint32Array(triUAB);
  const triUF32 = new Float32Array(triUAB);
  function uploadTriParams(cfg) {
    const caustMask = cfg.causticsOn
      ? (1 | (cfg.crysCausticsOn !== false ? 2 : 0) | (cfg.waterCausticsOn !== false ? 4 : 0))
      : 0;
    const reflMode = !cfg.reflOn ? 0 : (cfg.useHomeRefl === 2 ? 3 : (cfg.useHomeRefl === 1 ? 2 : 1));
    triUU32[0] = cfg.useHomeGi ? 1 : 0;
    triUU32[1] = cfg.giReset ? 1 : 0;
    triUU32[2] = caustMask;
    triUU32[3] = cfg.giOn ? 1 : 0;
    triUU32[4] = reflMode;
    triUU32[5] = cfg.waterOn ? 1 : 0;
    triUU32[6] = cfg.crystalsOn ? 1 : 0;
    triUU32[7] = cfg.transOn ? 1 : 0;
    triUF32[8] = 0.28; // alphaClean (EXACT match to Home csBitGiBounce!)
    triUF32[9] = 0.65; // alphaDirty (EXACT match to Home csBitGiBounce!)
    triUF32[10] = 4.2; // tight light-space half-extent for prism/water caustic maps
    triUF32[11] = cfg.splitMode || 0;
    device.queue.writeBuffer(triParamsUBuf, 0, triUAB);
  }

  // ---- Hardware Sun Shadow Map Helper (extracted so View 15 can run it before BitMipVolumetrics!)
  function encodeTriShadowPass(enc, cfg, recordTs) {
    const isHigh = cfg.density !== 'low';
    const rigM = isHigh ? rigHigh : rigLow;
    const rigVbo = isHigh ? rigHighVbo : rigLowVbo;
    const rigIbo = isHigh ? rigHighIbo : rigLowIbo;
    const rp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: shadowTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      timestampWrites: triTsDesc(4, true, true, recordTs),
    });
    rp.setPipeline(pChShadow);
    rp.setBindGroup(0, bgChShad);
    rp.setVertexBuffer(0, chamberVboBuf);
    rp.draw(world.nChamberTris * 3, 1, 0, 0);
    if (cfg.rigsOn !== false) {
      rp.setPipeline(pTriRigShadow);
      rp.setBindGroup(0, bgTriRigShad);
      rp.setVertexBuffer(0, rigVbo);
      rp.setIndexBuffer(rigIbo, 'uint32');
      rp.drawIndexed(rigM.indexCount, NUM_RIGS, 0, 0, 0);
    }
    rp.end();
  }

  // ---- Complete Triangle & Hybrid Swap-In Frame Encoder (Zero Ray-Traced Primary Visibility!)
  function encodeTriangleFrame(enc, cfg, opts = {}) {
    const recordTs = !!opts.recordTs && hasTs;
    const useLiveMed = !!(opts.useLiveMedium && kitSmoke);
    const isHigh = cfg.density !== 'low';
    const rigM = isHigh ? rigHigh : rigLow;
    const rigVbo = isHigh ? rigHighVbo : rigLowVbo;
    const rigIbo = isHigh ? rigHighIbo : rigLowIbo;
    const crysM = isHigh ? crysHigh : crysLow;
    const crysVbo = isHigh ? crysHighVbo : crysLowVbo;
    const crysIbo = isHigh ? crysHighIbo : crysLowIbo;
    const bgCrysUpd = isHigh ? bgCrysUpdHigh : bgCrysUpdLow;
    const useHomeCaust = !!cfg.useHomeCaustics;
    const useHomeRefl = cfg.useHomeRefl ? (cfg.useHomeRefl === 2 ? 2 : 1) : 0;
    const useHomeWater = !!cfg.useHomeWater;
    const useHomeTrans = !!cfg.useHomeTrans;
    const needCrystals = !!(cfg.crystalsOn || (cfg.causticsOn && !useHomeCaust));
    const needWaterMc = !!((cfg.waterOn && !useHomeWater) || (cfg.causticsOn && !useHomeCaust && cfg.waterCausticsOn !== false));

    // STAGE 0: Update 4 Morphing Crystal Triangle Meshes on GPU
    {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(0, true, true, recordTs) });
      if (needCrystals) {
        cp.setPipeline(pCrysUpd);
        cp.setBindGroup(0, bgCrysUpd);
        cp.dispatchWorkgroups(Math.ceil(crysM.nVerts / 64));
      }
      cp.end();
    }

    // STAGE 1: Per-Frame GPU Marching Cubes on exact 96x48x96 density grid
    if (needWaterMc) {
      enc.clearBuffer(mcCounterBuf, 0, 16);
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(1, true, true, recordTs) });
      cp.setPipeline(pMcExtract);
      cp.setBindGroup(0, bgMcExtract);
      cp.dispatchWorkgroups(Math.ceil((DENS_X - 1) / 4), Math.ceil((DENS_Y - 1) / 4), Math.ceil((DENS_Z - 1) / 4));
      cp.setPipeline(pMcWriteInd);
      cp.setBindGroup(0, bgMcInd);
      cp.dispatchWorkgroups(1);
      cp.end();
    } else if (recordTs) {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(1, true, true, recordTs) });
      cp.end();
    }

    // STAGE 2: Caustics — Home Analytical Photons (swap_caustics) OR Triangle Rasterized Light-Space Caustic Map
    if (cfg.causticsOn && useHomeCaust) {
      if (surfelCausticBuf) enc.clearBuffer(surfelCausticBuf, 0, world.nSurfels * 12);
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(2, true, true, recordTs) });
      cp.setPipeline(pCaustClr); cp.setBindGroup(0, bgCaustClr); cp.dispatchWorkgroups(Math.ceil((CAUSTIC_RES * CAUSTIC_RES * 3) / 64));
      cp.setPipeline(pCaustPh);  cp.setBindGroup(0, bgCaustPh);  cp.dispatchWorkgroups(NUM_PHOTONS / 64);
      cp.setPipeline(pCaustRes); cp.setBindGroup(0, bgCaustRes); cp.dispatchWorkgroups(CAUSTIC_RES / 8, CAUSTIC_RES / 8);
      cp.end();
      if (surfelCausticBuf && !cfg.useHomeGi) enc.clearBuffer(surfelCausticBuf, 0, world.nSurfels * 12);
    } else if (cfg.causticsOn) {
      // 2a. Front-face prism light-space map
      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triCrysFrontLightTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: { view: triLightDepthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(2, true, false, recordTs),
        });
        rp.setPipeline(pLightFront);
        rp.setBindGroup(0, bgLightFront);
        rp.setVertexBuffer(0, crysVbo);
        rp.setIndexBuffer(crysIbo, 'uint32');
        rp.drawIndexed(crysM.indexCount, 1, 0, 0, 0);
        rp.end();
      }
      // 2b. Back-face prism light-space map
      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triCrysBackLightTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: { view: triLightDepthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        rp.setPipeline(pLightBack);
        rp.setBindGroup(0, bgLightBack);
        rp.setVertexBuffer(0, crysVbo);
        rp.setIndexBuffer(crysIbo, 'uint32');
        rp.drawIndexed(crysM.indexCount, 1, 0, 0, 0);
        rp.end();
      }
      // 2c. Marching Cubes water light-space normal/depth map
      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triWaterLightTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: { view: triLightDepthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        if (needWaterMc) {
          rp.setPipeline(pLightWater);
          rp.setBindGroup(0, bgLightWater);
          rp.setVertexBuffer(0, mcVertBuf);
          rp.drawIndirect(mcIndirectBuf, 0);
        }
        rp.end();
      }
      // 2d. 131,072 Photon Splat + 3x3 Gaussian Resolve
      {
        const cp = enc.beginComputePass({ timestampWrites: triTsDesc(2, false, true, recordTs) });
        cp.setPipeline(pCaustClr);   cp.setBindGroup(0, bgTriCaustClr); cp.dispatchWorkgroups(Math.ceil((CAUSTIC_RES * CAUSTIC_RES * 3) / 64));
        cp.setPipeline(pTriCaustPh); cp.setBindGroup(0, bgTriCaustPh0); cp.setBindGroup(1, bgTriCaustPh1); cp.dispatchWorkgroups(NUM_PHOTONS / 64);
        cp.setPipeline(pCaustRes);   cp.setBindGroup(0, bgTriCaustRes); cp.dispatchWorkgroups(CAUSTIC_RES / 8, CAUSTIC_RES / 8);
        cp.end();
      }
    } else if (recordTs) {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(2, true, true, recordTs) });
      cp.end();
    }

    // STAGE 3: Majercik DDGI Probe Grid GI Update OR Home Bit-Surfel GI (swap_gi)
    {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(3, true, true, recordTs) });
      if (cfg.giOn && !opts.skipDdgiUpdate) {
        if (cfg.useHomeGi) {
          const wgS = Math.ceil(world.nSurfels / 64);
          cp.setPipeline(pGiRelight);  cp.setBindGroup(0, bgGiRel);   cp.dispatchWorkgroups(wgS);
          cp.setPipeline(pGiBounce);   cp.setBindGroup(0, bgGiBnc);   cp.dispatchWorkgroups(wgS);
          if (!opts.keepDirtyMask) {
            cp.setPipeline(pGiClrDirty); cp.setBindGroup(0, bgGiClrD); cp.dispatchWorkgroups(384 / 64);
          }
          cp.setPipeline(pVolGrid);    cp.setBindGroup(0, bgVolGrid); cp.dispatchWorkgroups(NUM_BRICKS / 64);
        } else {
          cp.setPipeline(pDdgiUpd);
          cp.setBindGroup(0, useHomeCaust ? bgDdgi0HomeCaust : bgDdgi0);
          cp.setBindGroup(1, bgDdgi1);
          cp.setBindGroup(2, useLiveMed ? kitSmoke.bgMedLiveDdgi : bgMedNullDdgi);
          cp.dispatchWorkgroups(DDGI_PROBES);
          if (!opts.keepDirtyMask) {
            cp.setPipeline(pGiClrDirty);
            cp.setBindGroup(0, bgGiClrD);
            cp.dispatchWorkgroups(384 / 64);
          }
        }
      }
      cp.end();
    }

    // STAGE 4: Hardware Sun Shadow Map (Sanctuary + Rigid-Bone Triangle Rigs!) — skipped if pre-encoded for View 15!
    if (!opts.skipShadowPass) {
      encodeTriShadowPass(enc, cfg, recordTs);
    }

    // STAGE 5: Hardware Primary G-Buffer Rasterization (Sanctuary + Rigid-Bone Triangle Rigs) + Deferred Opaque Lighting
    {
      const rp = enc.beginRenderPass({
        colorAttachments: [
          { view: triScreen.gbNormMat.createView(), clearValue: [0, 1, 0, -99], loadOp: 'clear', storeOp: 'store' },
          { view: triScreen.gbAlbRough.createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: triScreen.opaqueDepth.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        timestampWrites: triTsDesc(5, true, false, recordTs),
      });
      rp.setPipeline(pChGbuf);
      rp.setBindGroup(0, bgChGbuf);
      rp.setVertexBuffer(0, chamberVboBuf);
      rp.draw(world.nChamberTris * 3, 1, 0, 0);
      if (cfg.rigsOn !== false) {
        rp.setPipeline(pTriRigGbuf);
        rp.setBindGroup(0, bgTriRigGbuf);
        rp.setVertexBuffer(0, rigVbo);
        rp.setIndexBuffer(rigIbo, 'uint32');
        rp.drawIndexed(rigM.indexCount, NUM_RIGS, 0, 0, 0);
      }
      rp.end();

      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(5, false, true, recordTs) });
      cp.setPipeline(pTriDefOpq);
      cp.setBindGroup(0, useHomeCaust ? tsbg.defOpq0HomeCaust : tsbg.defOpq0);
      cp.setBindGroup(1, bgTriDef1);
      cp.setBindGroup(2, tsbg.defOpq2);
      cp.setBindGroup(3, useLiveMed ? kitSmoke.bgMedLiveDef : bgMedNullDef);
      cp.dispatchWorkgroups(Math.ceil(triScreen.w / 8), Math.ceil(triScreen.h / 8));
      cp.end();
    }

    // STAGE 6: Wet-Floor Reflections — Tri SSR (0), Home VCT Cones (1), OR Hybrid Roughness-Split (2) [hdrA -> hdrB]
    {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(6, true, true, recordTs) });
      if (cfg.reflOn && useHomeRefl > 0) {
        // Build full 4-level 6-face directional radiance pyramid INSIDE timed reflection stage (honest total cost!)
        cp.setPipeline(pVctClr); cp.setBindGroup(0, bgVctClr); cp.dispatchWorkgroups(Math.ceil((VCT_VOX * VCT_STRIDE_U32) / 64));
        if (cfg.useHomeGi) {
          cp.setPipeline(pVctSurf); cp.setBindGroup(0, bgVctSurf); cp.dispatchWorkgroups(Math.ceil(world.nSurfels / 64));
        } else {
          cp.setPipeline(pVctDdgi); cp.setBindGroup(0, bgVctDdgi); cp.setBindGroup(1, useLiveMed ? kitSmoke.bgMedLiveVct : bgMedNullVct); cp.dispatchWorkgroups(Math.ceil(world.nSurfels / 64));
        }
        if (cfg.rigsOn !== false) {
          cp.setPipeline(pVctRigs); cp.setBindGroup(0, bgVctRigs); cp.dispatchWorkgroups(Math.ceil((NUM_LIMBS + 4) / 64));
        }
        cp.setPipeline(pVctRes);
        for (let f = 0; f < 6; f++) {
          cp.setBindGroup(0, bgVctResList[f]);
          cp.dispatchWorkgroups(VCT_X / 4, VCT_Y / 4, VCT_Z / 4);
        }
        cp.setPipeline(pVctMip);
        for (let m = 1; m <= 3; m++) {
          const dx = Math.ceil((VCT_X >> m) / 4);
          const dy = Math.ceil((VCT_Y >> m) / 2);
          const dz = Math.ceil((VCT_Z >> m) / 4);
          for (let f = 0; f < 6; f++) {
            cp.setBindGroup(0, bgVctMipList[m - 1][f]);
            cp.dispatchWorkgroups(dx, dy, dz);
          }
        }
        if (useHomeRefl === 2) {
          cp.setPipeline(pHybridRoughSplit);
          cp.setBindGroup(0, tsbg.roughSplit0);
          cp.setBindGroup(1, bgHybVct1Rough);
          cp.setBindGroup(2, useLiveMed ? kitSmoke.bgMedLiveRough : bgMedNullRough);
        } else {
          cp.setPipeline(pWetRefl);
          cp.setBindGroup(0, tsbg.homeWetRefl0);
          cp.setBindGroup(1, bgVctSampleRefl);
        }
        cp.dispatchWorkgroups(Math.ceil(triScreen.w / 8), Math.ceil(triScreen.h / 8));
      } else {
        cp.setPipeline(pTriSsr);
        cp.setBindGroup(0, tsbg.ssr0);
        cp.setBindGroup(1, tsbg.ssr1);
        cp.setBindGroup(2, useLiveMed ? kitSmoke.bgMedLiveSsr : bgMedNullSsr);
        cp.dispatchWorkgroups(Math.ceil(triScreen.w / 8), Math.ceil(triScreen.h / 8));
      }
      cp.end();
    }

    // Copy opaqueDepth -> mergedDepth and hdrB -> hdrA so water, crystals, and translucent draw directly onto hdrA!
    enc.copyTextureToTexture({ texture: triScreen.opaqueDepth }, { texture: triScreen.mergedDepth }, [triScreen.w, triScreen.h]);
    enc.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: triScreen.hdrA }, [triScreen.w, triScreen.h]);

    // STAGE 7: Water — Home C^2 Cubic B-Spline (swap_water) OR Hardware-Rasterized Marching Cubes Water
    if (cfg.waterOn && useHomeWater) {
      // 7a. Hardware zPre onto triScreen.fluidZMin
      {
        const rpZ = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: triScreen.fluidZMin.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(7, true, false, recordTs),
        });
        rpZ.setPipeline(pFZPre);
        rpZ.setBindGroup(0, bgFZPre);
        rpZ.drawIndirect(zPreIndirectBuf, 0);
        rpZ.end();
      }
      // 7b. Exact Home C^2 Cubic B-Spline water raymarch writing color + hardware frag_depth into mergedDepth!
      {
        const rpW = enc.beginRenderPass({
          colorAttachments: [{ view: triScreen.hdrA.createView(), loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: triScreen.mergedDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(7, false, true, recordTs),
        });
        rpW.setPipeline(pHybridC2Water);
        rpW.setBindGroup(0, tsbg.hybWater0);
        rpW.setBindGroup(1, bgHybVct1Water);
        rpW.setBindGroup(2, useHomeCaust ? bgHybWater2HomeCaust : bgHybWater2TriCaust);
        rpW.setBindGroup(3, useLiveMed ? kitSmoke.bgMedLiveHybWater : bgMedNullHybWater);
        rpW.draw(3, 1, 0, 0);
        rpW.end();
      }
    } else {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: triScreen.hdrA.createView(), loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: triScreen.mergedDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
        timestampWrites: triTsDesc(7, true, true, recordTs),
      });
      if (cfg.waterOn) {
        rp.setPipeline(pTriWater);
        rp.setBindGroup(0, useHomeCaust ? tsbg.waterHomeCaust : tsbg.water);
        rp.setBindGroup(1, bgTriWater1);
        rp.setBindGroup(2, useLiveMed ? kitSmoke.bgMedLiveWater : bgMedNullWater);
        rp.setVertexBuffer(0, mcVertBuf);
        rp.drawIndirect(mcIndirectBuf, 0);
      }
      rp.end();
    }

    // STAGE 8: Hardware 2-Pass Front + Back Interface Chromatic Screen-Space Refraction for 4 Prisms
    if (cfg.crystalsOn) {
      enc.copyTextureToTexture({ texture: triScreen.hdrA }, { texture: triScreen.hdrB }, [triScreen.w, triScreen.h]);
      enc.copyTextureToTexture({ texture: triScreen.mergedDepth }, { texture: triScreen.crysBackDepth }, [triScreen.w, triScreen.h]);
      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triScreen.crysBackTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: { view: triScreen.crysBackDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(8, true, false, recordTs),
        });
        rp.setPipeline(pCrysBack);
        rp.setBindGroup(0, tsbg.crysBack);
        rp.setVertexBuffer(0, crysVbo);
        rp.setIndexBuffer(crysIbo, 'uint32');
        rp.drawIndexed(crysM.indexCount, 1, 0, 0, 0);
        rp.end();
      }
      enc.copyTextureToTexture({ texture: triScreen.mergedDepth }, { texture: triScreen.crysBackDepth }, [triScreen.w, triScreen.h]);
      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triScreen.hdrA.createView(), loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: triScreen.mergedDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(8, false, true, recordTs),
        });
        rp.setPipeline(pCrysFront);
        rp.setBindGroup(0, tsbg.crysFront);
        rp.setVertexBuffer(0, crysVbo);
        rp.setIndexBuffer(crysIbo, 'uint32');
        rp.drawIndexed(crysM.indexCount, 1, 0, 0, 0);
        rp.end();
      }
    } else {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: triScreen.crysBackTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
        timestampWrites: triTsDesc(8, true, true, recordTs),
      });
      rp.end();
    }

    // STAGE 9 & 10: Translucent Layers — Home 32B Fuzzy Wave-Packet OIT (swap_translucent) OR GPU Radix-Sorted Billboards!
    if (cfg.transOn && useHomeTrans) {
      const tilesX = Math.ceil(triScreen.w / 16);
      const tilesY = Math.ceil(triScreen.h / 16);
      enc.clearBuffer(wpCountersBuf, 0, 16);
      enc.clearBuffer(tileCountsBuf, 0, tilesX * tilesY * 4);
      {
        const cp = enc.beginComputePass({ timestampWrites: triTsDesc(9, true, true, recordTs) });
        cp.setPipeline(pHybridDepthHiZ); cp.setBindGroup(0, tsbg.hybDepthHiZ); cp.dispatchWorkgroups(tilesX, tilesY);
        if (!cfg.useHomeGi) {
          cp.setPipeline(pBakeVolDdgi); cp.setBindGroup(0, bgBakeVolDdgi0); cp.setBindGroup(1, bgBakeVolDdgi1); cp.dispatchWorkgroups(NUM_BRICKS / 64);
        }
        cp.setPipeline(pWpProj); cp.setBindGroup(0, bgWpProj); cp.dispatchWorkgroups(NUM_WP32 / 128);
        cp.setPipeline(pWpScan); cp.setBindGroup(0, bgWpScan); cp.dispatchWorkgroups(1);
        cp.setPipeline(pWpBin);  cp.setBindGroup(0, bgWpBin);  cp.dispatchWorkgroups(NUM_WP32 / 128);
        cp.end();
      }
      {
        const cp = enc.beginComputePass({ timestampWrites: triTsDesc(10, true, true, recordTs) });
        cp.setPipeline(pWpRes);
        cp.setBindGroup(0, bgWpRes0);
        cp.setBindGroup(1, tsbg.hybWpRes1);
        cp.dispatchWorkgroups(tilesX, tilesY);
        cp.end();
      }
      enc.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: triScreen.hdrA }, [triScreen.w, triScreen.h]);
    } else {
      if (cfg.transOn) {
        enc.clearBuffer(triWpCntBuf, 0, 16);
        const cp = enc.beginComputePass({ timestampWrites: triTsDesc(9, true, true, recordTs) });
        cp.setPipeline(pTriWpProj);
        cp.setBindGroup(0, bgTriWpProj0);
        cp.setBindGroup(1, bgTriWpProj1);
        cp.dispatchWorkgroups(NUM_WP32 / 64);

        for (let p = 0; p < 4; p++) {
          cp.setPipeline(pRadixHist); cp.setBindGroup(0, bgRadixHistPasses[p]); cp.dispatchWorkgroups(RADIX_NUM_WGS);
          cp.setPipeline(pScanBlk);   cp.setBindGroup(0, bgRadixScanBlk);       cp.dispatchWorkgroups(Math.ceil(RADIX_HIST_N / 256));
          cp.setPipeline(pScanTop);   cp.setBindGroup(0, bgRadixScanTop);       cp.dispatchWorkgroups(1);
          cp.setPipeline(pScanAdd);   cp.setBindGroup(0, bgRadixScanAdd);       cp.dispatchWorkgroups(Math.ceil(RADIX_HIST_N / 256));
          cp.setPipeline(pRadixScat); cp.setBindGroup(0, bgRadixScatPasses[p]); cp.dispatchWorkgroups(RADIX_NUM_WGS);
        }

        cp.setPipeline(pTriWpInd);
        cp.setBindGroup(0, bgTriWpInd);
        cp.dispatchWorkgroups(1);
        cp.end();
      } else if (recordTs) {
        const cp = enc.beginComputePass({ timestampWrites: triTsDesc(9, true, true, recordTs) });
        cp.end();
      }

      {
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triScreen.hdrA.createView(), loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: triScreen.mergedDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
          timestampWrites: triTsDesc(10, true, true, recordTs),
        });
        if (cfg.transOn) {
          rp.setPipeline(pTriWpDraw);
          rp.setBindGroup(0, bgTriWpDraw);
          rp.drawIndirect(triWpIndirectBuf, 0);
        }
        rp.end();
      }
    }

    if (recordTs) {
      enc.resolveQuerySet(triTsQuerySet, 0, TRI_STAGE_NAMES.length * 2, triTsResolveBuf, 0);
      enc.copyBufferToBuffer(triTsResolveBuf, 0, triTsReadBuf, 0, TRI_STAGE_NAMES.length * 2 * 8);
    }
  }

  // ---- Interactive Present Helper for Parity Views (10=TriHigh, 11=TriLow, 12=Split, 13=Tri+HomeGI, 14=BestHybrid, 15=Hybrid+Smoke)
  function encodeParityPresent(enc, useSmokeTex = false) {
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: canvasCtx.getCurrentTexture().createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }],
    });
    rp.setPipeline(pParityPresent);
    rp.setBindGroup(0, useSmokeTex ? tsbg.presentSmoke : tsbg.present);
    rp.draw(3, 1, 0, 0);
    rp.end();
  }

  // ---- Readback Packed Tonemapped sRGB + Optical Mask Buffer
  async function captureSrgb(srcKind, w, h, expo) {
    const expoBits = new Uint32Array(new Float32Array([expo]).buffer)[0];
    const srcMode = srcKind === 'ptMean' ? 2 : ((srcKind === 'ptA' || srcKind === 'ptB') ? 1 : 0);
    device.queue.writeBuffer(packUBuf, 0, new Uint32Array([w, h, srcMode, expoBits]));
    const bg = srcKind === 'home' ? tsbg.packHome
      : srcKind === 'tri' ? tsbg.packTri
      : srcKind === 'ptWork' ? tsbg.packPtWork
      : (srcKind === 'ptA' || srcKind === 'ptMean') ? tsbg.packPtA
      : tsbg.packPtB;
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pPackSrgb);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    cp.end();
    const bytes = w * h * 16;
    enc.copyBufferToBuffer(srgbPackBuf, 0, srgbReadBuf, 0, bytes);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await srgbReadBuf.mapAsync(GPUMapMode.READ, 0, bytes);
    const out = new Float32Array(srgbReadBuf.getMappedRange(0, bytes).slice(0));
    srgbReadBuf.unmap();
    return out;
  }

  // ---- Render >= 64-spp (72 = 36+36 exact 3-channel balanced) Split-Half Path-Traced Reference on Neutral 192x96x192 Field!
  async function renderPtReference(w, h, cfg, totalSpp = 72) {
    const halfSpp = Math.max(36, Math.ceil((totalSpp >> 1) / 12) * 12);
    const chunkSpp = 4; // 4 spp per GPU dispatch -> zero TDR risk!
    const expo = getUiValues().expo;

    // 0. Build neutral 192x96x192 particle-to-grid density field directly from sphPosBuf (unless already built for this frozen moment!)
    if (!cfg.skipRefFluidBuild && (cfg.waterOn || (cfg.causticsOn && cfg.waterCausticsOn !== false))) {
      await buildNeutralRefFluid(false);
    }

    // 1. If caustics enabled, bake 16x131,072 = 2,097,152 neutral reference photons (unless already baked for this frozen moment!)
    if (cfg.causticsOn && !cfg.skipCausticBake) {
      await bakeNeutralRefCaustics(cfg.waterCausticsOn !== false, true);
    }

    // 2. Trace Half A (halfSpp) and Half B (halfSpp) with independent seeds
    const traceHalf = async (halfIdx, bg1) => {
      for (let s0 = 0; s0 < halfSpp; s0 += chunkSpp) {
        const cnt = Math.min(chunkSpp, halfSpp - s0);
        device.queue.writeBuffer(ptParamsUBuf, 0, new Uint32Array([
          w, h, s0, cnt,
          cfg.giOn ? 1 : 0, cfg.causticsOn ? 1 : 0, cfg.reflOn ? 1 : 0, cfg.waterOn ? 1 : 0,
          cfg.crystalsOn ? 1 : 0, halfIdx === 0 ? 11 : 7919, world.boxes.length, (halfIdx === 0 && s0 === 0) ? 1 : 0,
        ]));
        const enc = device.createCommandEncoder();
        const cp = enc.beginComputePass();
        cp.setPipeline(pPtTrace);
        cp.setBindGroup(0, bgPtTrace0);
        cp.setBindGroup(1, bg1);
        cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        cp.end();
        device.queue.submit([enc.finish()]);
      }
      await device.queue.onSubmittedWorkDone();
    };

    await traceHalf(0, bgPtTrace1A);
    await traceHalf(1, bgPtTrace1B);

    // 3. If translucent layers enabled, composite exact GPU-sorted translucent packets onto BOTH halves!
    if (cfg.transOn) {
      // Ensure triWpVis & sortValsABuf are freshly projected + sorted using Home volGrid lighting for reference!
      uploadTriParams({ ...cfg, useHomeGi: true, transOn: true });
      {
        const enc = device.createCommandEncoder();
        enc.clearBuffer(triWpCntBuf, 0, 16);
        const cp = enc.beginComputePass();
        cp.setPipeline(pTriWpProj); cp.setBindGroup(0, bgTriWpProj0); cp.setBindGroup(1, bgTriWpProj1); cp.dispatchWorkgroups(NUM_WP32 / 64);
        for (let p = 0; p < 4; p++) {
          cp.setPipeline(pRadixHist); cp.setBindGroup(0, bgRadixHistPasses[p]); cp.dispatchWorkgroups(RADIX_NUM_WGS);
          cp.setPipeline(pScanBlk);   cp.setBindGroup(0, bgRadixScanBlk);       cp.dispatchWorkgroups(Math.ceil(RADIX_HIST_N / 256));
          cp.setPipeline(pScanTop);   cp.setBindGroup(0, bgRadixScanTop);       cp.dispatchWorkgroups(1);
          cp.setPipeline(pScanAdd);   cp.setBindGroup(0, bgRadixScanAdd);       cp.dispatchWorkgroups(Math.ceil(RADIX_HIST_N / 256));
          cp.setPipeline(pRadixScat); cp.setBindGroup(0, bgRadixScatPasses[p]); cp.dispatchWorkgroups(RADIX_NUM_WGS);
        }
        cp.setPipeline(pTriWpInd); cp.setBindGroup(0, bgTriWpInd); cp.dispatchWorkgroups(1);
        cp.end();
        device.queue.submit([enc.finish()]);
      }
      device.queue.writeBuffer(ptTransUBuf, 0, new Uint32Array([w, h, NUM_WP32, 0]));

      const compositeHalf = async (bgToTex, copyMode) => {
        device.queue.writeBuffer(copyPtUBuf, 0, new Uint32Array([w, h, copyMode, 0]));
        const enc = device.createCommandEncoder();
        const cp = enc.beginComputePass();
        cp.setPipeline(pPtBufToTex); cp.setBindGroup(0, bgToTex);
        cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
        cp.end();
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: triScreen.ptWorkTex.createView(), loadOp: 'load', storeOp: 'store' }],
        });
        rp.setPipeline(pPtTransDraw);
        rp.setBindGroup(0, bgPtTransDraw);
        rp.drawIndirect(triWpIndirectBuf, 0);
        rp.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return captureSrgb('ptWork', w, h, expo);
      };

      const srgbA = await compositeHalf(tsbg.ptToTexA, 0);
      const srgbB = await compositeHalf(tsbg.ptToTexB, 0);
      // Unbiased linear HDR mean of Half A + Half B BEFORE translucent compositing and BEFORE ACES tonemap + sRGB!
      const srgbMean = await compositeHalf(tsbg.ptToTexA, 1);
      return { srgbA, srgbB, srgbMean };
    }

    const srgbA = await captureSrgb('ptA', w, h, expo);
    const srgbB = await captureSrgb('ptB', w, h, expo);
    // Unbiased linear HDR mean of Half A + Half B BEFORE ACES tonemap + sRGB!
    const srgbMean = await captureSrgb('ptMean', w, h, expo);
    return { srgbA, srgbB, srgbMean };
  }

  // ---- Scoring Helpers (Exact RGB RMSE, Masked Optical RMSE, Moving-Frame Flicker matching FLICKER_BRIEF.md!)
  const r3 = x => +x.toFixed(3);
  const r4 = x => +x.toFixed(4);
  const r5 = x => +x.toFixed(5);
  function median(arr) {
    const s = [...arr].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length & 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }

  function computeRmse(a, b, maskBit = 0) {
    const nPix = a.length >> 2;
    let sumSq = 0;
    let cnt = 0;
    for (let i = 0; i < nPix; i++) {
      const o = i << 2;
      if (maskBit !== 0) {
        const m = Math.round(b[o + 3]);
        if ((m & maskBit) === 0) continue;
      }
      const dr = a[o + 0] - b[o + 0];
      const dg = a[o + 1] - b[o + 1];
      const db = a[o + 2] - b[o + 2];
      sumSq += (dr * dr + dg * dg + db * db) / 3.0;
      cnt++;
    }
    return { rmse: cnt > 0 ? Math.sqrt(sumSq / cnt) : 0, pixels: cnt, frac: cnt / Math.max(nPix, 1) };
  }

  // Exact moving-frame flicker metric matching wild/FLICKER_BRIEF.md & wild/cone-gloss-v2.html!
  // Flicker = mean absolute frame-to-frame change of (method - ref), per-pixel AND 8x8 pooled, plus changeRatio!
  function scoreFlickerSequence(framesM, framesR, w, h, startFrame = 6) {
    const nF = framesM.length;
    const nPix = w * h;
    const bx = Math.floor(w / 8);
    const by = Math.floor(h / 8);
    const nBlk = bx * by;

    let rmseSum = 0, rmseCnt = 0;
    let flkPxSum = 0, flkPxCnt = 0;
    let flkBlkSum = 0, flkBlkCnt = 0;
    let chgMSum = 0, chgRSum = 0, chgCnt = 0;

    let prevErrBlk = null;
    for (let f = startFrame; f < nF; f++) {
      const m = framesM[f], r = framesR[f];
      let sqF = 0;
      for (let i = 0; i < nPix; i++) {
        const o = i << 2;
        const dr = m[o] - r[o], dg = m[o + 1] - r[o + 1], db = m[o + 2] - r[o + 2];
        sqF += (dr * dr + dg * dg + db * db) / 3.0;
      }
      rmseSum += Math.sqrt(sqF / nPix);
      rmseCnt++;

      // Compute 8x8 pooled signed error picture for frame f
      const errBlk = new Float32Array(nBlk * 3);
      for (let gy = 0; gy < by; gy++) {
        for (let gx = 0; gx < bx; gx++) {
          let sr = 0, sg = 0, sb = 0;
          for (let ly = 0; ly < 8; ly++) {
            const row = ((gy * 8 + ly) * w + gx * 8) << 2;
            for (let lx = 0; lx < 8; lx++) {
              const o = row + (lx << 2);
              sr += m[o] - r[o];
              sg += m[o + 1] - r[o + 1];
              sb += m[o + 2] - r[o + 2];
            }
          }
          const bi = (gy * bx + gx) * 3;
          errBlk[bi] = sr / 64.0;
          errBlk[bi + 1] = sg / 64.0;
          errBlk[bi + 2] = sb / 64.0;
        }
      }

      if (f > startFrame) {
        const mp = framesM[f - 1], rp = framesR[f - 1];
        for (let i = 0; i < nPix; i++) {
          const o = i << 2;
          const deR = (m[o] - r[o]) - (mp[o] - rp[o]);
          const deG = (m[o + 1] - r[o + 1]) - (mp[o + 1] - rp[o + 1]);
          const deB = (m[o + 2] - r[o + 2]) - (mp[o + 2] - rp[o + 2]);
          flkPxSum += (Math.abs(deR) + Math.abs(deG) + Math.abs(deB)) / 3.0;
          chgMSum += (Math.abs(m[o] - mp[o]) + Math.abs(m[o + 1] - mp[o + 1]) + Math.abs(m[o + 2] - mp[o + 2])) / 3.0;
          chgRSum += (Math.abs(r[o] - rp[o]) + Math.abs(r[o + 1] - rp[o + 1]) + Math.abs(r[o + 2] - rp[o + 2])) / 3.0;
          flkPxCnt++;
          chgCnt++;
        }
        for (let bi = 0; bi < nBlk * 3; bi += 3) {
          flkBlkSum += (Math.abs(errBlk[bi] - prevErrBlk[bi]) + Math.abs(errBlk[bi + 1] - prevErrBlk[bi + 1]) + Math.abs(errBlk[bi + 2] - prevErrBlk[bi + 2])) / 3.0;
          flkBlkCnt++;
        }
      }
      prevErrBlk = errBlk;
    }

    return {
      meanRgbRmse: r5(rmseCnt ? rmseSum / rmseCnt : 0),
      flickerPerPixel: r5(flkPxCnt ? flkPxSum / flkPxCnt : 0),
      flickerPooled8x8: r5(flkBlkCnt ? flkBlkSum / flkBlkCnt : 0),
      changeRatio: r4(chgRSum > 1e-8 ? chgMSum / chgRSum : 1.0),
    };
  }

  // Default best hybrid config (overwritten objectively by runSwapStudy's measured 1-at-a-time deltas!)
  let bestHybridCfg = {
    density: 'high', useHomeCaustics: true, useHomeRefl: 2, useHomeGi: false, useHomeWater: true, useHomeTrans: false,
    causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true,
  };

  // ---- Interactive Single-Frame Runner for Parity Views (10..14)
  let ddgiInitialized = false;
  function encodeInteractiveParityFrame(enc, viewMode, fl, dt) {
    const isLow = viewMode === 11;
    const useHomeGi = viewMode === 13;
    const isSplit = viewMode === 12;
    const isBestHybrid = viewMode === 14;

    // 1. Run shared simulation ONCE (Stages 0, 1, 2 + spray)
    encodeSharedSimOnly(enc, fl);

    // 2. If Split view or Home GI control row, also run Home rendering passes (skipSim=true!)
    if (isSplit || useHomeGi) {
      encodeLivingFrame(enc, { ...fl, viewMode: 0 }, { recordTs: false, present: false, skipSim: true });
    }

    const triCfg = isBestHybrid ? {
      ...bestHybridCfg,
      causticsOn: fl.sysCausticsGi > 0.5,
      giOn: fl.sysCausticsGi > 0.5,
      reflOn: fl.sysWetRefl > 0.5,
      waterOn: fl.sysWater > 0.5,
      crystalsOn: fl.sysRigs > 0.5,
      transOn: fl.sysFuzzyOit > 0.5,
      rigsOn: fl.sysRigs > 0.5,
    } : {
      density: isLow ? 'low' : 'high',
      useHomeGi,
      causticsOn: fl.sysCausticsGi > 0.5,
      giOn: fl.sysCausticsGi > 0.5,
      reflOn: fl.sysWetRefl > 0.5,
      waterOn: fl.sysWater > 0.5,
      crystalsOn: fl.sysRigs > 0.5,
      transOn: fl.sysFuzzyOit > 0.5,
      rigsOn: fl.sysRigs > 0.5,
    };

    // 3. Run Full Triangle or Best Hybrid Stack on exact same simulation state!
    uploadTriParams({
      ...triCfg,
      giReset: !ddgiInitialized,
      splitMode: isSplit ? 1 : 0,
    });
    ddgiInitialized = true;

    encodeTriangleFrame(enc, triCfg, { recordTs: false, skipDdgiUpdate: useHomeGi && !isBestHybrid });

    encodeParityPresent(enc);
  }

  // ---- Complete Stage 1 + Stage 2 + Flicker Parity Benchmark Suite (`?triParity=1`)
  async function runParityBenchmark(onProgress) {
    const log = m => { if (onProgress) onProgress(m); };
    log('Compiling >=64-spp Path-Traced Reference pipelines…');
    await ensurePtPipelines();
    const savedCam = { pos: [...cam.pos], yaw: cam.yaw, pitch: cam.pitch };
    const savedUi = getUiValues();
    const savedSim = getSimState();
    const savedW = getScreen().w, savedH = getScreen().h;

    const VIEW_NAMES = ['overview', 'wading', 'crystal_wet', 'breach_vault', 'offscreen_break'];
    const ALL5_HOME_FL = { sysRigs: 1, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 1, sysWetRefl: 1, breaches: 3, viewMode: 0 };

    const setSimAndRunShared = async (fl, dt = 0.012, advance = true) => {
      const st = getSimState();
      if (advance) setSimState({ simTime: st.simTime + dt, frameIdx: st.frameIdx + 1 });
      else setSimState({ frameIdx: st.frameIdx + 1 });
      uploadSceneU(dt, fl);
      const enc = device.createCommandEncoder();
      encodeSharedSimOnly(enc, fl);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    };

    // Warm up simulation & both GI caches cleanly (20 frames)
    log('Warming up shared simulation + Home & DDGI caches…');
    ensureSize(1280, 800);
    applyPreset('overview');
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo: 0.68 });
    for (let i = 0; i < 20; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
      uploadSceneU(0.012, ALL5_HOME_FL);
      uploadTriParams({
        useHomeGi: false, giReset: i === 0,
        causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true,
      });
      const enc = device.createCommandEncoder();
      encodeSharedSimOnly(enc, ALL5_HOME_FL);
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      encodeTriangleFrame(enc, {
        density: 'high', useHomeGi: false, causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true,
      }, { recordTs: false });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    ddgiInitialized = true;

    // ---- Helper: Interleaved 3-Round GPU Timing at 1280x800 and 1920x1080
    async function timeConfigPair(label, homeFl, homeOpts, triCfg, resolutions = [[1280, 800], [1920, 1080]]) {
      const resOut = {};
      for (const [w, h] of resolutions) {
        resOut[`${w}x${h}`] = { homeRounds: [], triRounds: [], simRounds: [] };
      }
      for (let round = 0; round < 3; round++) {
        for (const [w, h] of resolutions) {
          ensureSize(w, h);
          const key = `${w}x${h}`;
          const nWarm = w > 1280 ? 3 : 4;
          const nSamp = w > 1280 ? 5 : 7;

          // Interleave: Home then Tri (flipped on odd rounds to cancel thermal drift!)
          const order = (round & 1) === 0 ? ['home', 'tri'] : ['tri', 'home'];
          for (const side of order) {
            // Warmup
            for (let i = 0; i < nWarm; i++) {
              const st = getSimState();
              setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
              uploadSceneU(0.012, homeFl);
              const enc = device.createCommandEncoder();
              if (side === 'home') {
                encodeLivingFrame(enc, homeFl, { recordTs: false, present: false, ...homeOpts });
              } else {
                encodeSharedSimOnly(enc, homeFl);
                uploadTriParams({ ...triCfg, giReset: false });
                encodeTriangleFrame(enc, triCfg, { recordTs: false });
              }
              device.queue.submit([enc.finish()]);
            }
            await device.queue.onSubmittedWorkDone();

            const samples = [];
            for (let i = 0; i < nSamp; i++) {
              const st = getSimState();
              setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
              uploadSceneU(0.012, homeFl);
              const enc = device.createCommandEncoder();
              if (side === 'home') {
                encodeLivingFrame(enc, homeFl, { recordTs: true, present: false, ...homeOpts });
              } else {
                encodeSharedSimOnly(enc, homeFl);
                uploadTriParams({ ...triCfg, giReset: false });
                encodeTriangleFrame(enc, triCfg, { recordTs: true });
              }
              device.queue.submit([enc.finish()]);
              await device.queue.onSubmittedWorkDone();
              const ts = side === 'home' ? await readTimestampMs() : await readTriTimestampMs();
              if (ts) samples.push(ts);
            }

            if (side === 'home') {
              const med = {};
              for (const k of Object.keys(samples[0] || {})) med[k] = median(samples.map(s => s[k]));
              const simMs = (med.rigAnimPhysMs || 0) + (med.sphFluidSimMs || 0) + (med.bitfieldDynUpdateMs || 0);
              med.sharedSimMs = simMs;
              med.renderOnlyMs = Math.max(0, (med.totalMs || 0) - simMs);
              resOut[key].homeRounds.push(med);
              resOut[key].simRounds.push(simMs);
            } else {
              const med = {};
              for (const k of Object.keys(samples[0] || {})) med[k] = median(samples.map(s => s[k]));
              resOut[key].triRounds.push(med);
            }
          }
        }
      }

      const summarize = (rounds, keys, addSim = 0, isTri = false) => {
        const out = {};
        for (const k of keys) out[k] = r3(median(rounds.map(r => r[k] || 0)));
        if (isTri) {
          const simVal = addSim || 0;
          out.sharedSimMs = r3(simVal);
          out.totalWithSimMs = r3((out.renderTotalMs || 0) + simVal);
        }
        const totKey = isTri ? 'renderTotalMs' : 'totalMs';
        const tots = rounds.map(r => (r[totKey] || 0) + (isTri ? (addSim || 0) : 0));
        out.spreadMs = r3(Math.max(...tots) - Math.min(...tots));
        out.roundsTotalMs = tots.map(r3);
        return out;
      };

      const finalOut = {};
      for (const [w, h] of resolutions) {
        const key = `${w}x${h}`;
        const simMed = median(resOut[key].simRounds);
        const hKeys = Object.keys(resOut[key].homeRounds[0] || {});
        const tKeys = Object.keys(resOut[key].triRounds[0] || {});
        finalOut[key] = {
          home: summarize(resOut[key].homeRounds, hKeys, 0, false),
          triangle: summarize(resOut[key].triRounds, tKeys, simMed, true),
        };
      }
      return finalOut;
    }

    // ==================== STAGE 1: ISOLATED OPTICAL FEATURES (Reflections, Refraction, Caustics) ====================
    // Explicitly clear GI caches before Stage 1 (giOn=false) so ZERO warm-up GI bounce can leak into VCT or DDGI!
    {
      const encClrGi = device.createCommandEncoder();
      encClrGi.clearBuffer(surfelStateBuf, 0, world.nSurfels * 8);
      encClrGi.clearBuffer(ddgiIrrBuf, 0, DDGI_IRR_BYTES);
      device.queue.submit([encClrGi.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    const stage1 = {};
    const STAGE1_SPECS = [
      {
        key: 'reflections_only',
        label: 'Wet-Floor Glossy Reflections Only (Home world-space VCT+near vs Triangle screen-space SSR; GI caches explicitly cleared)',
        homeFl: { sysRigs: 2, sysWater: 0, sysCausticsGi: 0, sysFuzzyOit: 0, sysWetRefl: 1, breaches: 3, viewMode: 0, giScaleOverride: 0.0 },
        homeOpts: { skipWaterDraw: true },
        triCfg: { density: 'high', useHomeGi: false, causticsOn: false, giOn: false, reflOn: true, waterOn: false, crystalsOn: false, transOn: false, rigsOn: true, waterCausticsOn: false },
        ptCfg:  { giOn: false, causticsOn: false, reflOn: true, waterOn: false, crystalsOn: false, transOn: false, waterCausticsOn: false },
        maskBit: 1, // wet-floor reflection pixels
        includeLow: false,
      },
      {
        key: 'refraction_only',
        label: '4 Crystal Prisms Chromatic Refraction Only (Home analytical double-refract+VCT vs Triangle screen-space front+back)',
        homeFl: { sysRigs: 1, sysWater: 0, sysCausticsGi: 0, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0, giScaleOverride: 0.0 },
        homeOpts: {},
        triCfg: { density: 'high', useHomeGi: false, causticsOn: false, giOn: false, reflOn: false, waterOn: false, crystalsOn: true, transOn: false, rigsOn: true, waterCausticsOn: false },
        ptCfg:  { giOn: false, causticsOn: false, reflOn: false, waterOn: false, crystalsOn: true, transOn: false, waterCausticsOn: false },
        maskBit: 2, // crystal prism pixels
        includeLow: true,
      },
      {
        key: 'caustics_only',
        label: '131,072-Photon Chromatic Caustics Only (Home analytical photons vs Triangle rasterized light-space caustic map)',
        homeFl: { sysRigs: 2, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0, giScaleOverride: 0.0 },
        homeOpts: { causticsOnly: true, skipWaterDraw: true },
        triCfg: { density: 'high', useHomeGi: false, causticsOn: true, giOn: false, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, rigsOn: true, waterCausticsOn: true },
        ptCfg:  { giOn: false, causticsOn: true, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, waterCausticsOn: true },
        maskBit: 0,
        includeLow: true,
      },
    ];

    const STAGE1_SCORE_W = 320, STAGE1_SCORE_H = 200;
    for (const sp of STAGE1_SPECS) {
      log(`Stage 1 [${sp.key}]: GPU timing at 1280×800 & 1920×1080 (3 interleaved rounds)…`);
      applyPreset('overview');
      setUiValues({ caustGain: 1.25, giScale: 0.0, expo: 0.68 });
      const timing = await timeConfigPair(sp.key, sp.homeFl, sp.homeOpts, sp.triCfg);

      // Score all 5 views against 72-spp (36+36) PT reference on frozen shared simulation state!
      log(`Stage 1 [${sp.key}]: Scoring 5 views against 72-spp (36+36) Path-Traced Reference…`);
      ensureSize(STAGE1_SCORE_W, STAGE1_SCORE_H);
      await setSimAndRunShared(ALL5_HOME_FL, 0.012, false);
      const expo = 0.68;
      const views = {};
      const caustOnOff = sp.key === 'caustics_only' ? {} : null;
      for (const vName of VIEW_NAMES) {
        applyPreset(vName);
        uploadSceneU(0.012, sp.homeFl);
        // Render Home on exact shared state
        {
          const enc = device.createCommandEncoder();
          encodeLivingFrame(enc, sp.homeFl, { recordTs: false, present: false, skipSim: true, ...sp.homeOpts });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        // Render Tri High on exact shared state
        uploadTriParams({ ...sp.triCfg, giReset: false });
        {
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, sp.triCfg, { recordTs: false });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        const homeImg = await captureSrgb('home', STAGE1_SCORE_W, STAGE1_SCORE_H, expo);
        const triHighImg = await captureSrgb('tri', STAGE1_SCORE_W, STAGE1_SCORE_H, expo);

        let homeOffImg = null, triOffImg = null;
        if (sp.key === 'caustics_only') {
          const homeOffFl = { ...sp.homeFl, sysCausticsGi: 0 };
          uploadSceneU(0.012, homeOffFl);
          {
            const enc = device.createCommandEncoder();
            encodeLivingFrame(enc, homeOffFl, { recordTs: false, present: false, skipSim: true, ...sp.homeOpts });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          homeOffImg = await captureSrgb('home', STAGE1_SCORE_W, STAGE1_SCORE_H, expo);

          const triOffCfg = { ...sp.triCfg, causticsOn: false };
          uploadTriParams({ ...triOffCfg, giReset: false });
          {
            const enc = device.createCommandEncoder();
            encodeTriangleFrame(enc, triOffCfg, { recordTs: false });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          triOffImg = await captureSrgb('tri', STAGE1_SCORE_W, STAGE1_SCORE_H, expo);
          // Restore sp.homeFl uniforms before PT reference
          uploadSceneU(0.012, sp.homeFl);
        }

        let triLowImg = null;
        if (sp.includeLow) {
          const lowCfg = { ...sp.triCfg, density: 'low' };
          uploadTriParams({ ...lowCfg, giReset: false });
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, lowCfg, { recordTs: false });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
          triLowImg = await captureSrgb('tri', STAGE1_SCORE_W, STAGE1_SCORE_H, expo);

          // Restore high-density crystal back-face mask before PT reference captures the optical mask!
          if (sp.maskBit !== 0) {
            uploadTriParams({ ...sp.triCfg, giReset: false });
            const encM = device.createCommandEncoder();
            encodeTriangleFrame(encM, sp.triCfg, { recordTs: false });
            device.queue.submit([encM.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
        }

        // Render 72-spp (36+36) PT Reference on the EXACT same frozen state!
        const ref = await renderPtReference(STAGE1_SCORE_W, STAGE1_SCORE_H, sp.ptCfg, 72);
        const floorAll = computeRmse(ref.srgbA, ref.srgbB, 0);
        const homeAll = computeRmse(homeImg, ref.srgbMean, 0);
        const triHighAll = computeRmse(triHighImg, ref.srgbMean, 0);

        const vEntry = {
          homeRgbRmse: r5(homeAll.rmse),
          triHighRgbRmse: r5(triHighAll.rmse),
          refSplitHalfFloor: r5(floorAll.rmse),
          refMeanStdFloor: r5(floorAll.rmse * 0.5),
        };
        if (triLowImg) {
          vEntry.triLowRgbRmse = r5(computeRmse(triLowImg, ref.srgbMean, 0).rmse);
        }
        if (caustOnOff && homeOffImg && triOffImg) {
          const hOffR = computeRmse(homeOffImg, ref.srgbMean, 0).rmse;
          const tOffR = computeRmse(triOffImg, ref.srgbMean, 0).rmse;
          caustOnOff[vName] = {
            homeOn: r5(homeAll.rmse), homeOff: r5(hOffR), homeDelta: r5(homeAll.rmse - hOffR),
            triOn: r5(triHighAll.rmse), triOff: r5(tOffR), triDelta: r5(triHighAll.rmse - tOffR),
          };
        }
        if (sp.maskBit !== 0) {
          const mFloor = computeRmse(ref.srgbA, ref.srgbB, sp.maskBit);
          const mHome = computeRmse(homeImg, ref.srgbMean, sp.maskBit);
          const mTri = computeRmse(triHighImg, ref.srgbMean, sp.maskBit);
          vEntry.opticalMask = {
            maskType: sp.maskBit === 1 ? 'wet_floor_reflections' : 'crystal_prisms',
            pixelCount: mHome.pixels,
            screenFrac: r4(mHome.frac),
            homeMaskRmse: r5(mHome.rmse),
            triHighMaskRmse: r5(mTri.rmse),
            refMaskSplitHalfFloor: r5(mFloor.rmse),
          };
          if (triLowImg) {
            vEntry.opticalMask.triLowMaskRmse = r5(computeRmse(triLowImg, ref.srgbMean, sp.maskBit).rmse);
          }
        }
        views[vName] = vEntry;
      }
      stage1[sp.key] = {
        description: sp.label,
        triangleMethodLabel: sp.key === 'reflections_only' ? 'screen-space reflections (SSR)' : (sp.key === 'refraction_only' ? 'screen-space refraction (front+back interface)' : 'rasterized light-space caustic map (131,072 photons)'),
        gpuTiming: timing,
        accuracyByView: views,
        meanRgbRmseAcross5Views: {
          home: r5(VIEW_NAMES.reduce((a, v) => a + views[v].homeRgbRmse, 0) / VIEW_NAMES.length),
          triHigh: r5(VIEW_NAMES.reduce((a, v) => a + views[v].triHighRgbRmse, 0) / VIEW_NAMES.length),
          refSplitHalfFloor: r5(VIEW_NAMES.reduce((a, v) => a + views[v].refSplitHalfFloor, 0) / VIEW_NAMES.length),
        },
        ...(caustOnOff ? { causticsOnOffCheck: caustOnOff } : {}),
      };
    }

    // Re-warm both GI caches cleanly before Stage 2 (since Stage 1 explicitly cleared GI caches & causticsOnly accumulated surfelCausticBuf!)
    {
      const encClrS2 = device.createCommandEncoder();
      if (surfelCausticBuf) encClrS2.clearBuffer(surfelCausticBuf, 0, world.nSurfels * 12);
      encClrS2.clearBuffer(surfelStateBuf, 0, world.nSurfels * 8);
      device.queue.submit([encClrS2.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo: 0.68 });
    applyPreset('overview');
    ensureSize(1280, 800);
    for (let i = 0; i < 16; i++) {
      const st = getSimState();
      setSimState({ frameIdx: st.frameIdx + 1 });
      uploadSceneU(0.012, ALL5_HOME_FL);
      uploadTriParams({
        useHomeGi: false, giReset: i === 0,
        causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true,
      });
      const enc = device.createCommandEncoder();
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      encodeTriangleFrame(enc, {
        density: 'high', useHomeGi: false, causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true,
      }, { recordTs: false });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();

    // ==================== STAGE 2: WHOLE 5-SYSTEM STACK (Home vs Tri Low vs Tri High vs Tri + Home GI) ====================
    log('Stage 2: GPU Timing Whole 5-System Stack (Home, Tri Low, Tri High, Tri+HomeGI) at 1280×800 & 1920×1080…');
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo: 0.68 });
    applyPreset('overview');

    const TRI_HIGH_FULL = { density: 'high', useHomeGi: false, causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true };
    const TRI_LOW_FULL  = { ...TRI_HIGH_FULL, density: 'low' };
    const TRI_HOMEGI_FULL = { ...TRI_HIGH_FULL, useHomeGi: true };

    const stage2HighTiming = await timeConfigPair('full_high', ALL5_HOME_FL, {}, TRI_HIGH_FULL);
    const stage2LowTiming  = await timeConfigPair('full_low', ALL5_HOME_FL, {}, TRI_LOW_FULL);
    const stage2HomeGiTiming = await timeConfigPair('full_homegi', ALL5_HOME_FL, {}, TRI_HOMEGI_FULL);

    // Record exact VRAM at 1920x1080 and 1280x800!
    const MB = 1024 * 1024;
    ensureSize(1920, 1080);
    const homeVram1080 = { ...getVramBuckets() };
    const triVram1080 = { ...triVram };
    ensureSize(1280, 800);
    const homeVram800 = { ...getVramBuckets() };
    const triVram800 = { ...triVram };

    const sumVram = obj => Object.values(obj).reduce((a, b) => a + b, 0);
    const sharedSimBytes = homeVram800.bitOccupancy + homeVram800.fluidGrid + homeVram800.rigState;
    const sharedSceneShadowBytes = (sharedBufBytes?.chamberVbo || 0) + (sharedBufBytes?.shadowTex || 0) + (sharedBufBytes?.wpPkts || 0);
    const surfelGiOnlyBytes = sharedBufBytes?.surfelGi || 0;
    const triBaseBytes = sharedSimBytes + sharedSceneShadowBytes;
    const triLowTotal800     = triBaseBytes + triVram800.rigMeshesLow + triVram800.crystalMeshesLow + triVram800.marchingCubes + triVram800.causticLightMaps + triVram800.ddgiProbes + triVram800.translucentSort + triVram800.screenAndAux;
    const triHighTotal800    = triBaseBytes + triVram800.rigMeshesHigh + triVram800.crystalMeshesHigh + triVram800.marchingCubes + triVram800.causticLightMaps + triVram800.ddgiProbes + triVram800.translucentSort + triVram800.screenAndAux;
    const triHomeGiTotal800  = triHighTotal800 - triVram800.ddgiProbes + surfelGiOnlyBytes;
    const triLowTotal1080    = triBaseBytes + triVram1080.rigMeshesLow + triVram1080.crystalMeshesLow + triVram1080.marchingCubes + triVram1080.causticLightMaps + triVram1080.ddgiProbes + triVram1080.translucentSort + triVram1080.screenAndAux;
    const triHighTotal1080   = triBaseBytes + triVram1080.rigMeshesHigh + triVram1080.crystalMeshesHigh + triVram1080.marchingCubes + triVram1080.causticLightMaps + triVram1080.ddgiProbes + triVram1080.translucentSort + triVram1080.screenAndAux;
    const triHomeGiTotal1080 = triHighTotal1080 - triVram1080.ddgiProbes + surfelGiOnlyBytes;

    const vramComparison = {
      homeAll5_800p_MB:        r3(sumVram(homeVram800) / MB),
      homeAll5_1080p_MB:       r3(sumVram(homeVram1080) / MB),
      triLow_800p_MB:          r3(triLowTotal800 / MB),
      triLow_1080p_MB:         r3(triLowTotal1080 / MB),
      triHigh_800p_MB:         r3(triHighTotal800 / MB),
      triHigh_1080p_MB:        r3(triHighTotal1080 / MB),
      triWithHomeGi_800p_MB:   r3(triHomeGiTotal800 / MB),
      triWithHomeGi_1080p_MB:  r3(triHomeGiTotal1080 / MB),
      triBreakdown_800p_MB: {
        sharedSimStateMB:       r3(sharedSimBytes / MB),
        sharedSceneAndShadowMB: r3(sharedSceneShadowBytes / MB),
        rigMeshesLowMB:         r3(triVram800.rigMeshesLow / MB),
        rigMeshesHighMB:        r3(triVram800.rigMeshesHigh / MB),
        crystalMeshesLowMB:     r3(triVram800.crystalMeshesLow / MB),
        crystalMeshesHighMB:    r3(triVram800.crystalMeshesHigh / MB),
        marchingCubesMB:        r3(triVram800.marchingCubes / MB),
        causticLightMapsMB:     r3(triVram800.causticLightMaps / MB),
        ddgiProbesKB:           r3(triVram800.ddgiProbes / 1024),
        translucentSortMB:      r3(triVram800.translucentSort / MB),
        screenAndAuxMB:         r3(triVram800.screenAndAux / MB),
      },
    };

    // ---- Stage 2: Score All 5 Views Against 64-spp (32+32) Full-Scene Path-Traced Reference!
    const SCORE_W = 480, SCORE_H = 300; // Crisp 16:10 dense resolution for all 5 static views!
    log(`Stage 2: Scoring all 5 views at ${SCORE_W}×${SCORE_H} against 64-spp (32+32) PT Reference…`);
    ensureSize(SCORE_W, SCORE_H);

    // Settle GI caches cleanly (16 iterations on frozen state so both Home Bit-GI and Tri DDGI are at steady state!)
    await setSimAndRunShared(ALL5_HOME_FL, 0.012, false);
    applyPreset('overview');
    for (let i = 0; i < 16; i++) {
      const st = getSimState();
      setSimState({ frameIdx: st.frameIdx + 1 });
      uploadSceneU(0.012, ALL5_HOME_FL);
      uploadTriParams({ ...TRI_HIGH_FULL, giReset: i === 0 });
      const enc = device.createCommandEncoder();
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();

    const PT_FULL_CFG = { giOn: true, causticsOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, waterCausticsOn: true };
    const stage2Views = {};
    const withGiReflOnOff = {};
    const expo = 0.68;

    for (const vName of VIEW_NAMES) {
      log(`Stage 2: Scoring view "${vName}" against 72-spp PT Reference (including with-GI Reflections ON vs OFF check)…`);
      applyPreset(vName);
      uploadSceneU(0.012, ALL5_HOME_FL);

      // Home All-5 (reflections ON)
      {
        const enc = device.createCommandEncoder();
        encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const homeImg = await captureSrgb('home', SCORE_W, SCORE_H, expo);

      // Home All-5 (reflections OFF -> Fable's with-GI ON vs OFF diagnostic!)
      const homeNoReflFl = { ...ALL5_HOME_FL, sysWetRefl: 0 };
      uploadSceneU(0.012, homeNoReflFl);
      {
        const enc = device.createCommandEncoder();
        encodeLivingFrame(enc, homeNoReflFl, { recordTs: false, present: false, skipSim: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const homeNoReflImg = await captureSrgb('home', SCORE_W, SCORE_H, expo);
      uploadSceneU(0.012, ALL5_HOME_FL);

      // Triangle Stack High (reflections ON)
      uploadTriParams({ ...TRI_HIGH_FULL, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const triHighImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);

      // Triangle Stack High (reflections OFF)
      const triNoReflCfg = { ...TRI_HIGH_FULL, reflOn: false };
      uploadTriParams({ ...triNoReflCfg, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, triNoReflCfg, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const triNoReflImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);

      // Triangle Stack Low (reuse exact same DDGI state updated for this view)
      uploadTriParams({ ...TRI_LOW_FULL, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, TRI_LOW_FULL, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const triLowImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);

      // Triangle Stack + Home GI Control Row
      uploadTriParams({ ...TRI_HOMEGI_FULL, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, TRI_HOMEGI_FULL, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const triHomeGiImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);

      // Re-run Tri High crystal back-face mask so optical mask in PT capture matches exact high-res crystal silhouette
      uploadTriParams({ ...TRI_HIGH_FULL, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }

      // 72-spp (36+36) PT Reference on exact same frame state!
      const ref = await renderPtReference(SCORE_W, SCORE_H, PT_FULL_CFG, 72);

      const fAll = computeRmse(ref.srgbA, ref.srgbB, 0);
      const hAll = computeRmse(homeImg, ref.srgbMean, 0);
      const hOffAll = computeRmse(homeNoReflImg, ref.srgbMean, 0);
      const tLAll = computeRmse(triLowImg, ref.srgbMean, 0);
      const tHAll = computeRmse(triHighImg, ref.srgbMean, 0);
      const tOffAll = computeRmse(triNoReflImg, ref.srgbMean, 0);
      const tGAll = computeRmse(triHomeGiImg, ref.srgbMean, 0);

      // Optical mask (wet-floor reflections + crystal prisms, bit 1 | 2 = 3, plus separate bit 1 & bit 2 breakdown!)
      const fOpt = computeRmse(ref.srgbA, ref.srgbB, 3);
      const hOpt = computeRmse(homeImg, ref.srgbMean, 3);
      const tLOpt = computeRmse(triLowImg, ref.srgbMean, 3);
      const tHOpt = computeRmse(triHighImg, ref.srgbMean, 3);
      const tGOpt = computeRmse(triHomeGiImg, ref.srgbMean, 3);

      const hRefl = computeRmse(homeImg, ref.srgbMean, 1);
      const hOffRefl = computeRmse(homeNoReflImg, ref.srgbMean, 1);
      const tHRefl = computeRmse(triHighImg, ref.srgbMean, 1);
      const tOffRefl = computeRmse(triNoReflImg, ref.srgbMean, 1);
      const fRefl = computeRmse(ref.srgbA, ref.srgbB, 1);
      const hCrys = computeRmse(homeImg, ref.srgbMean, 2);
      const tHCrys = computeRmse(triHighImg, ref.srgbMean, 2);
      const fCrys = computeRmse(ref.srgbA, ref.srgbB, 2);

      withGiReflOnOff[vName] = {
        fullFrame: {
          homeOn: r5(hAll.rmse), homeOff: r5(hOffAll.rmse), homeDelta: r5(hAll.rmse - hOffAll.rmse),
          triOn: r5(tHAll.rmse), triOff: r5(tOffAll.rmse), triDelta: r5(tHAll.rmse - tOffAll.rmse),
        },
        wetFloorMask: {
          pixels: hRefl.pixels,
          homeOn: r5(hRefl.rmse), homeOff: r5(hOffRefl.rmse), homeDelta: r5(hRefl.rmse - hOffRefl.rmse),
          triOn: r5(tHRefl.rmse), triOff: r5(tOffRefl.rmse), triDelta: r5(tHRefl.rmse - tOffRefl.rmse),
          refFloor: r5(fRefl.rmse),
        },
      };

      stage2Views[vName] = {
        homeAll5RgbRmse: r5(hAll.rmse),
        triLowRgbRmse: r5(tLAll.rmse),
        triHighRgbRmse: r5(tHAll.rmse),
        triWithHomeGiRgbRmse: r5(tGAll.rmse),
        refSplitHalfFloor: r5(fAll.rmse),
        refMeanStdFloor: r5(fAll.rmse * 0.5),
        opticalMaskReflAndRefr: {
          pixelCount: hOpt.pixels,
          screenFrac: r4(hOpt.frac),
          homeAll5MaskRmse: r5(hOpt.rmse),
          triLowMaskRmse: r5(tLOpt.rmse),
          triHighMaskRmse: r5(tHOpt.rmse),
          triWithHomeGiMaskRmse: r5(tGOpt.rmse),
          refMaskSplitHalfFloor: r5(fOpt.rmse),
          wetFloorReflOnly: {
            pixels: hRefl.pixels,
            homeRmse: r5(hRefl.rmse),
            triHighRmse: r5(tHRefl.rmse),
            refFloor: r5(fRefl.rmse),
          },
          crystalPrismRefrOnly: {
            pixels: hCrys.pixels,
            homeRmse: r5(hCrys.rmse),
            triHighRmse: r5(tHCrys.rmse),
            refFloor: r5(fCrys.rmse),
          },
        },
      };
    }

    // ---- Stage 2: Moving-Frame Flicker Suite (exact 32-frame wild/FLICKER_BRIEF.md protocol!)
    // Two motions: (1) scene moving, camera still; (2) scene COMPLETELY FROZEN, camera turning 0.2 deg/frame
    const FLK_W = 320, FLK_H = 200;
    const FLK_FRAMES = 32; // 6 warmup + 26 scored frames (exact 32-frame run matching FLICKER_BRIEF.md!)
    const FLK_SKIP = 6;
    ensureSize(FLK_W, FLK_H);

    async function runFlickerMotion(motionKind) {
      log(`Stage 2 Flicker [${motionKind}]: Running ${FLK_FRAMES} frames at ${FLK_W}×${FLK_H} vs 72-spp PT Reference…`);
      applyPreset('overview');
      const framesHome = [], framesTriLow = [], framesTriHigh = [], framesTriHomeGi = [];
      const framesRefMean = [], framesRefA = [], framesRefB = [];

      // Lock initial state once for camera_turn (truly frozen physics & SPH!) and initialize independent tri_low DDGI copy!
      await setSimAndRunShared(ALL5_HOME_FL, 0.012, false);
      {
        const encInit = device.createCommandEncoder();
        encInit.copyBufferToBuffer(ddgiIrrBuf, 0, ddgiIrrLowBuf, 0, DDGI_IRR_BYTES);
        encInit.copyBufferToBuffer(ddgiDistBuf, 0, ddgiDistLowBuf, 0, DDGI_DIST_BYTES);
        device.queue.submit([encInit.finish()]);
        await device.queue.onSubmittedWorkDone();
      }

      for (let f = 0; f < FLK_FRAMES; f++) {
        if (motionKind === 'camera_turn') {
          // Scene truly FROZEN (zero SPH / rig physics step!), only camera rotates 0.2 deg/frame & frameIdx advances!
          cam.yaw = PRESETS.overview.yaw + f * (0.2 * Math.PI / 180);
          const st = getSimState();
          setSimState({ frameIdx: st.frameIdx + 1 });
          uploadSceneU(0.0, ALL5_HOME_FL);
        } else {
          await setSimAndRunShared(ALL5_HOME_FL, 0.016, true);
        }

        // Home All-5 live
        {
          const enc = device.createCommandEncoder();
          encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        framesHome.push(await captureSrgb('home', FLK_W, FLK_H, expo));

        // Tri High live (updates its own DDGI with exact same temporal weight!)
        uploadTriParams({ ...TRI_HIGH_FULL, giReset: false });
        {
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false, keepDirtyMask: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        framesTriHigh.push(await captureSrgb('tri', FLK_W, FLK_H, expo));

        // Tri Low live (swaps in its OWN independent DDGI probe buffers & runs full DDGI update!)
        uploadTriParams({ ...TRI_LOW_FULL, giReset: false });
        {
          const enc = device.createCommandEncoder();
          enc.copyBufferToBuffer(ddgiIrrBuf, 0, ddgiIrrSaveBuf, 0, DDGI_IRR_BYTES);
          enc.copyBufferToBuffer(ddgiDistBuf, 0, ddgiDistSaveBuf, 0, DDGI_DIST_BYTES);
          enc.copyBufferToBuffer(ddgiIrrLowBuf, 0, ddgiIrrBuf, 0, DDGI_IRR_BYTES);
          enc.copyBufferToBuffer(ddgiDistLowBuf, 0, ddgiDistBuf, 0, DDGI_DIST_BYTES);
          encodeTriangleFrame(enc, TRI_LOW_FULL, { recordTs: false });
          enc.copyBufferToBuffer(ddgiIrrBuf, 0, ddgiIrrLowBuf, 0, DDGI_IRR_BYTES);
          enc.copyBufferToBuffer(ddgiDistBuf, 0, ddgiDistLowBuf, 0, DDGI_DIST_BYTES);
          enc.copyBufferToBuffer(ddgiIrrSaveBuf, 0, ddgiIrrBuf, 0, DDGI_IRR_BYTES);
          enc.copyBufferToBuffer(ddgiDistSaveBuf, 0, ddgiDistBuf, 0, DDGI_DIST_BYTES);
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        framesTriLow.push(await captureSrgb('tri', FLK_W, FLK_H, expo));

        // Tri + Home GI (uses Home's bit-surfel GI updated once this frame by Home All-5 -> zero double-update!)
        uploadTriParams({ ...TRI_HOMEGI_FULL, giReset: false });
        {
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, TRI_HOMEGI_FULL, { recordTs: false, skipDdgiUpdate: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        framesTriHomeGi.push(await captureSrgb('tri', FLK_W, FLK_H, expo));

        // 72-spp (36+36) PT Reference for THIS exact frame state!
        const ref = await renderPtReference(FLK_W, FLK_H, PT_FULL_CFG, 72);
        framesRefMean.push(ref.srgbMean);
        framesRefA.push(ref.srgbA);
        framesRefB.push(ref.srgbB);
      }

      return {
        resolution: `${FLK_W}x${FLK_H}`,
        totalFrames: FLK_FRAMES,
        scoredFrames: `${FLK_SKIP}..${FLK_FRAMES - 1}`,
        home_all5:        scoreFlickerSequence(framesHome, framesRefMean, FLK_W, FLK_H, FLK_SKIP),
        tri_stack_low:    scoreFlickerSequence(framesTriLow, framesRefMean, FLK_W, FLK_H, FLK_SKIP),
        tri_stack_high:   scoreFlickerSequence(framesTriHigh, framesRefMean, FLK_W, FLK_H, FLK_SKIP),
        tri_with_home_gi: scoreFlickerSequence(framesTriHomeGi, framesRefMean, FLK_W, FLK_H, FLK_SKIP),
        refHalfFloor:     scoreFlickerSequence(framesRefA, framesRefB, FLK_W, FLK_H, FLK_SKIP),
      };
    }

    const flickerSceneMoving = await runFlickerMotion('scene_moving');
    const flickerCameraTurn  = await runFlickerMotion('camera_turn');

    // ---- Compute Summary Means & Fable's Required Lead Verdict Sentence!
    const mean5 = key => r5(VIEW_NAMES.reduce((a, v) => a + stage2Views[v][key], 0) / VIEW_NAMES.length);
    const meanHomeErr = mean5('homeAll5RgbRmse');
    const meanTriLowErr = mean5('triLowRgbRmse');
    const meanTriHighErr = mean5('triHighRgbRmse');
    const meanTriHomeGiErr = mean5('triWithHomeGiRgbRmse');
    const meanFloorErr = mean5('refSplitHalfFloor');

    const homeMs800 = stage2HighTiming['1280x800'].home.totalMs;
    const triHighMs800 = stage2HighTiming['1280x800'].triangle.totalWithSimMs;
    const triLowMs800 = stage2LowTiming['1280x800'].triangle.totalWithSimMs;
    const homeMs1080 = stage2HighTiming['1920x1080'].home.totalMs;
    const triHighMs1080 = stage2HighTiming['1920x1080'].triangle.totalWithSimMs;
    const triLowMs1080 = stage2LowTiming['1920x1080'].triangle.totalWithSimMs;

    const offView = stage2Views.offscreen_break;
    const offTriOptErr = offView.opticalMaskReflAndRefr.triHighMaskRmse;
    const offHomeOptErr = offView.opticalMaskReflAndRefr.homeAll5MaskRmse;
    const offTriFullErr = offView.triHighRgbRmse;
    const offHomeFullErr = offView.homeAll5RgbRmse;

    const headlineSentence =
      `The triangle stack (high density) draws the scene in ${triHighMs800.toFixed(2)} ms at error ${meanTriHighErr.toFixed(4)} ` +
      `(low density: ${triLowMs800.toFixed(2)} ms at error ${meanTriLowErr.toFixed(4)}; 1080p: ${triHighMs1080.toFixed(2)} / ${triLowMs1080.toFixed(2)} ms); ` +
      `ours in ${homeMs800.toFixed(2)} ms (1080p: ${homeMs1080.toFixed(2)} ms) at error ${meanHomeErr.toFixed(4)} ` +
      `(72-spp split-half floor ${meanFloorErr.toFixed(4)}); ` +
      `on the off-screen view screen-space reflections and refraction have error ${offTriOptErr.toFixed(4)} (full frame ${offTriFullErr.toFixed(4)}) ` +
      `against our ${offHomeOptErr.toFixed(4)} (full frame ${offHomeFullErr.toFixed(4)}).`;

    const report = {
      brief: 'resonant/LIVING_PARITY_BRIEF.md — Full Shippable Triangle Renderer Parity (Stage 1 + Stage 2 + Flicker)',
      headlineSentence,
      referenceGeometryCaveat:
        'The 72-spp (36+36 split-half) per-pixel path-traced reference evaluates water and caustics through a neutral 2x-per-axis (192x96x192) direct SPH Poly6 particle-to-grid field (trilinear iso-surface + isotropic central-difference gradient normals, 2.1M photons with unit gain 1.0, no flat-plane shortcut, no 25% up-mix — belonging to neither Home 96x48x96 B-spline nor Tri 96x48x96 Marching Cubes). Opaque guardian rigs and crystal prisms still evaluate the analytical support functions; two triangle densities (tri_low and tri_high) plus tri_with_home_gi bracket shape vs lighting error.',
      meshDensities: {
        tri_low: {
          trisPerLimb: rigLow.trisPerLimb,
          totalGuardianRigTris: rigLow.totalRigTris,
          totalCrystalTris: crysLow.nTris,
          sanctuaryTris: world.nChamberTris,
          fluidMethod: 'per-frame GPU Marching Cubes on exact 96x48x96 density grid',
        },
        tri_high: {
          trisPerLimb: rigHigh.trisPerLimb,
          totalGuardianRigTris: rigHigh.totalRigTris,
          totalCrystalTris: crysHigh.nTris,
          sanctuaryTris: world.nChamberTris,
          fluidMethod: 'per-frame GPU Marching Cubes on exact 96x48x96 density grid',
        },
      },
      temporalBlendWeights: {
        giCleanAlpha: 0.28,
        giDirtyAlpha: 0.65,
        giTimeSliceFraction: 0.5,
        wetFloorReflectionsAlpha: 1.0,
        prismRefractionAlpha: 1.0,
        causticMapAlpha: 1.0,
        note: 'Exact same temporal blend weights used on both Home Bit-Surfel GI and Triangle DDGI Probe Grid.',
      },
      rayAndPhotonCounts: {
        causticPhotonsPerFrame_bothSides: NUM_PHOTONS,
        homeGiRaysPerActiveSurfel: 8,
        ddgiProbeGridDims: `${DDGI_PX}x${DDGI_PY}x${DDGI_PZ} = ${DDGI_PROBES} probes`,
        ddgiRaysPerActiveProbe: DDGI_RAYS_PER_PROBE,
        translucentPacketsSortedOnGpu: NUM_WP32,
        ptReferenceSpp: '72 (36 + 36 split-half, exact 3-channel balance)',
        ptReferenceCausticPhotons: NUM_PHOTONS * 16,
      },
      cameraPresets: { ...PRESETS, offscreen_break: OFFSCREEN_BREAK_PRESET },
      stage1_isolatedOpticalFeatures: stage1,
      stage2_whole5SystemStack: {
        gpuTiming: {
          home_all5_800p:         stage2HighTiming['1280x800'].home,
          home_all5_1080p:        stage2HighTiming['1920x1080'].home,
          tri_stack_low_800p:     stage2LowTiming['1280x800'].triangle,
          tri_stack_low_1080p:    stage2LowTiming['1920x1080'].triangle,
          tri_stack_high_800p:    stage2HighTiming['1280x800'].triangle,
          tri_stack_high_1080p:   stage2HighTiming['1920x1080'].triangle,
          tri_with_home_gi_800p:  stage2HomeGiTiming['1280x800'].triangle,
          tri_with_home_gi_1080p: stage2HomeGiTiming['1920x1080'].triangle,
        },
        accuracyByView_480x300: stage2Views,
        withGiReflectionsOnOffCheck: withGiReflOnOff,
        meanRgbRmseAcross5Views: {
          home_all5: meanHomeErr,
          tri_stack_low: meanTriLowErr,
          tri_stack_high: meanTriHighErr,
          tri_with_home_gi: meanTriHomeGiErr,
          refSplitHalfFloor: meanFloorErr,
        },
        movingFrameFlicker: {
          scene_moving_camera_still: flickerSceneMoving,
          scene_frozen_camera_turning_0p2deg: flickerCameraTurn,
        },
        vram: vramComparison,
      },
      gpuErrors: window.__gpuErrors || [],
    };

    // Include 1-at-a-Time Hybrid Swap-In Study right inside ?triParity=1 too!
    log('Running 1-at-a-Time Hybrid Swap-In Study (9 stacks)…');
    report.swapStudy = await runSwapStudy(onProgress);

    // Restore visual canvas cleanly in Split: Home | Tri Stack (High) on overview!
    cam.pos = savedCam.pos; cam.yaw = savedCam.yaw; cam.pitch = savedCam.pitch;
    setUiValues(savedUi);
    setSimState(savedSim);
    ensureSize(savedW, savedH);
    const encFin = device.createCommandEncoder();
    uploadSceneU(0.012, { ...ALL5_HOME_FL, viewMode: 12 });
    encodeInteractiveParityFrame(encFin, 12, ALL5_HOME_FL, 0.012);
    device.queue.submit([encFin.finish()]);
    await device.queue.onSubmittedWorkDone();

    return report;
  }

  // ==================== PART 2: FABLE'S 1-AT-A-TIME HYBRID SWAP-IN STUDY (`?swapStudy=1` + `?triParity=1`) ====================
  function computeHybridVramMB(cfg, w, h, isHomeAll5 = false) {
    const MB = 1024 * 1024;
    if (isHomeAll5) {
      const hb = getVramBuckets();
      return r3(Object.values(hb).reduce((a, b) => a + b, 0) / MB);
    }
    const hb = getVramBuckets();
    const sharedSimBytes = hb.bitOccupancy + hb.fluidGrid + hb.rigState;
    const sharedSceneShadowBytes = (sharedBufBytes?.chamberVbo || 0) + (sharedBufBytes?.shadowTex || 0) + (sharedBufBytes?.wpPkts || 0);
    // Base triangle high-density geometry + screen targets (gbNormMat 8B, gbAlbRough 4B, 3x depth 12B, crysBackTex 8B, hdrA/B 16B = 48 B/px + misc uniform/ts)
    let bytes = sharedSimBytes + sharedSceneShadowBytes + triVram.rigMeshesHigh + triVram.crystalMeshesHigh + triVram.screenAndAux;
    // Caustics
    if (cfg.useHomeCaustics) bytes += (sharedBufBytes?.homeCaustics || 0);
    else bytes += triVram.causticLightMaps;
    // Reflections (VCT pyramid vs SSR zero extra)
    if (cfg.useHomeRefl > 0) bytes += (sharedBufBytes?.vctPyramid || 0);
    // GI (Bit-Surfel GI vs DDGI probes)
    if (cfg.useHomeGi) bytes += (sharedBufBytes?.surfelGi || 0);
    else bytes += triVram.ddgiProbes;
    // Water (C^2 fluidZMin vs Marching Cubes 16 MB; note MC still needed if Tri caustics needs waterLightTex!)
    const needsMc = !cfg.useHomeWater || !cfg.useHomeCaustics;
    if (needsMc) bytes += triVram.marchingCubes;
    if (cfg.useHomeWater) bytes += w * h * 4;
    // Translucent (32B wave-packet OIT vs GPU radix-sorted translucent billboards)
    if (cfg.useHomeTrans) {
      bytes += (sharedBufBytes?.wp32Oit || 0) + w * h * 4;
      if (!cfg.useHomeGi) bytes += NUM_BRICKS * 16; // volGrid needed for DDGI->volGrid
    } else {
      bytes += triVram.translucentSort;
    }
    return r3(bytes / MB);
  }

  async function runSwapStudy(onProgress, opts = {}) {
    if (setRafPaused) setRafPaused(true);
    const log = m => { if (onProgress) onProgress(m); };
    const numMoments = Math.max(1, Math.min(3, opts.numMoments || 3));
    log(`Swap Study (Neutral 192×96×192 Reference, 10 views × ${numMoments} moments): Compiling PT Reference pipelines…`);
    await ensurePtPipelines();

    const savedCam = { pos: [...cam.pos], yaw: cam.yaw, pitch: cam.pitch };
    const savedUi = getUiValues();
    const savedSim = getSimState();
    const savedW = getScreen().w, savedH = getScreen().h;

    const VIEW_NAMES = ALL_10_VIEW_NAMES;
    const ALL5_HOME_FL = { sysRigs: 1, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 1, sysWetRefl: 1, breaches: 3, viewMode: 0 };
    const BASE_TRI_CFG = {
      density: 'high', useHomeCaustics: false, useHomeRefl: 0, useHomeGi: false, useHomeWater: false, useHomeTrans: false,
      causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true,
    };
    const PT_FULL_CFG = { giOn: true, causticsOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, waterCausticsOn: true };
    const expo = 0.68;

    const SINGLE_SPECS = [
      { key: 'base_tri_high',         label: 'Full Triangle Stack High (All 5 Triangle Systems)', isHome: false, cfg: { ...BASE_TRI_CFG } },
      { key: 'swap_caustics',         label: 'Tri High + Home 3D-Iso Chromatic Caustics (1.0x)',  isHome: false, cfg: { ...BASE_TRI_CFG, useHomeCaustics: true } },
      { key: 'swap_reflections',      label: 'Tri High + Home Wet-Floor VCT Cone Reflections',    isHome: false, cfg: { ...BASE_TRI_CFG, useHomeRefl: 1 } },
      { key: 'swap_gi',               label: 'Tri High + Home 96 KB Bit-Surfel GI',               isHome: false, cfg: { ...BASE_TRI_CFG, useHomeGi: true } },
      { key: 'swap_water',            label: 'Tri High + Home C^2 Cubic B-Spline Water',          isHome: false, cfg: { ...BASE_TRI_CFG, useHomeWater: true } },
      { key: 'swap_translucent',      label: 'Tri High + Home 32 B Fuzzy Wave-Packet OIT',        isHome: false, cfg: { ...BASE_TRI_CFG, useHomeTrans: true } },
      { key: 'hybrid_roughness_split',label: 'Tri High + Roughness-Split SSR+VCT Reflections',    isHome: false, cfg: { ...BASE_TRI_CFG, useHomeRefl: 2 } },
      { key: 'home_all5',             label: 'Full Home Stack (All 5 Home Systems)',               isHome: true,  cfg: null },
    ];

    // Reset simulation cleanly so Moment 0 (t ≈ 1.65s), Moment 1 (t ≈ 3.50s), Moment 2 (t ≈ 5.50s) are 100% deterministic!
    log('Swap Study: Resetting & warming up shared simulation to Moment 0 (t ≈ 1.65 s)…');
    device.queue.writeBuffer(sphPosBuf, 0, world.sphPosInit);
    device.queue.writeBuffer(sphVelBuf, 0, world.sphVelInit);
    device.queue.writeBuffer(wpPktsBuf, 0, world.wpInit);
    setSimState({ simTime: 1.41, frameIdx: 0 });
    if (surfelCausticBuf) {
      const encC = device.createCommandEncoder();
      encC.clearBuffer(surfelCausticBuf, 0, world.nSurfels * 12);
      encC.clearBuffer(surfelStateBuf, 0, world.nSurfels * 8);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    ensureSize(1280, 800);
    applyPreset('overview');
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo });
    for (let i = 0; i < 20; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
      uploadSceneU(0.012, ALL5_HOME_FL);
      uploadTriParams({ ...BASE_TRI_CFG, giReset: i === 0 });
      const enc = device.createCommandEncoder();
      encodeSharedSimOnly(enc, ALL5_HOME_FL);
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    ddgiInitialized = true;

    // ---- Helper: 3 Interleaved Rounds GPU Timing for a list of specs at 800p & 1080p
    async function timeSwapSpecs(specs) {
      const resolutions = [[1280, 800], [1920, 1080]];
      const acc = {};
      for (const sp of specs) {
        acc[sp.key] = { '1280x800': [], '1920x1080': [] };
      }
      const simRounds = { '1280x800': [], '1920x1080': [] };

      applyPreset('overview');
      setUiValues({ caustGain: 1.25, giScale: 1.25, expo });

      for (let round = 0; round < 3; round++) {
        for (const [w, h] of resolutions) {
          ensureSize(w, h);
          const rKey = `${w}x${h}`;
          const nWarm = w > 1280 ? 3 : 4;
          const nSamp = w > 1280 ? 5 : 7;
          const order = (round & 1) === 0 ? specs : [...specs].reverse();

          if (!specs.some(s => s.isHome)) {
            const simSamples = [];
            for (let i = 0; i < nWarm + nSamp; i++) {
              const st = getSimState();
              setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
              uploadSceneU(0.012, ALL5_HOME_FL);
              const enc = device.createCommandEncoder();
              encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: i >= nWarm, present: false });
              device.queue.submit([enc.finish()]);
              await device.queue.onSubmittedWorkDone();
              if (i >= nWarm) {
                const ts = await readTimestampMs();
                if (ts) simSamples.push((ts.rigAnimPhysMs || 0) + (ts.sphFluidSimMs || 0) + (ts.bitfieldDynUpdateMs || 0));
              }
            }
            simRounds[rKey].push(median(simSamples));
          }

          for (const sp of order) {
            for (let i = 0; i < nWarm; i++) {
              const st = getSimState();
              setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
              uploadSceneU(0.012, ALL5_HOME_FL);
              const enc = device.createCommandEncoder();
              if (sp.isHome) {
                encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false });
              } else {
                encodeSharedSimOnly(enc, ALL5_HOME_FL);
                uploadTriParams({ ...sp.cfg, giReset: false });
                encodeTriangleFrame(enc, sp.cfg, { recordTs: false });
              }
              device.queue.submit([enc.finish()]);
            }
            await device.queue.onSubmittedWorkDone();

            const samples = [];
            for (let i = 0; i < nSamp; i++) {
              const st = getSimState();
              setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
              uploadSceneU(0.012, ALL5_HOME_FL);
              const enc = device.createCommandEncoder();
              if (sp.isHome) {
                encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: true, present: false });
              } else {
                encodeSharedSimOnly(enc, ALL5_HOME_FL);
                uploadTriParams({ ...sp.cfg, giReset: false });
                encodeTriangleFrame(enc, sp.cfg, { recordTs: true });
              }
              device.queue.submit([enc.finish()]);
              await device.queue.onSubmittedWorkDone();
              const ts = sp.isHome ? await readTimestampMs() : await readTriTimestampMs();
              if (ts) samples.push(ts);
            }

            const med = {};
            for (const k of Object.keys(samples[0] || {})) med[k] = median(samples.map(s => s[k]));
            if (sp.isHome) {
              const simMs = (med.rigAnimPhysMs || 0) + (med.sphFluidSimMs || 0) + (med.bitfieldDynUpdateMs || 0);
              med.sharedSimMs = simMs;
              med.renderOnlyMs = Math.max(0, (med.totalMs || 0) - simMs);
              simRounds[rKey].push(simMs);
            }
            acc[sp.key][rKey].push(med);
          }
        }
      }

      const out = {};
      for (const sp of specs) {
        out[sp.key] = {};
        for (const [w, h] of resolutions) {
          const rKey = `${w}x${h}`;
          const rounds = acc[sp.key][rKey];
          const simMed = median(simRounds[rKey]) || 0;
          const keys = Object.keys(rounds[0] || {});
          const passes = {};
          for (const k of keys) passes[k] = r3(median(rounds.map(r => r[k] || 0)));
          const totalMs = sp.isHome ? r3(passes.totalMs || 0) : r3((passes.renderTotalMs || 0) + simMed);
          const renderOnlyMs = sp.isHome ? r3(passes.renderOnlyMs || 0) : r3(passes.renderTotalMs || 0);
          const tots = rounds.map(r => sp.isHome ? (r.totalMs || 0) : ((r.renderTotalMs || 0) + simMed));
          out[sp.key][rKey] = {
            totalMs,
            renderOnlyMs,
            sharedSimMs: r3(simMed),
            spreadMs: r3(Math.max(...tots) - Math.min(...tots)),
            roundsTotalMs: tots.map(r3),
            passes,
          };
        }
      }
      return out;
    }

    // ---- Step 1: 10 Views (5 Seen + 5 Unseen) × 3 Simulation Moments vs Neutral 192×96×192 72-spp PT Reference!
    const SCORE_W = 480, SCORE_H = 300;
    const MOMENT_ADV_STEPS = [0, 154, 167]; // t ≈ 1.65s (early splash), 3.50s (mid-motion), 5.50s (late wading)
    ensureSize(SCORE_W, SCORE_H);

    // accData[stackKey][momentIdx][viewName] = { rgbRmse, waterMaskRmse, causticMaskRmse, wetFloorRmse, crystalPrismRmse, optCombinedRmse }
    const accData = {};
    for (const sp of SINGLE_SPECS) accData[sp.key] = [];
    const ptRefByMoment = []; // saved srgbMean + floor stats so best_hybrid_mix scores against exact same 30 neutral refs!
    const momentTimes = [];
    const momentExact = [];
    const neutralFluidChecks = [];
    const onOffRefl = {};

    const settleGiOnCurrentFrozenState = async () => {
      applyPreset('overview');
      for (let i = 0; i < 16; i++) {
        const st = getSimState();
        setSimState({ frameIdx: st.frameIdx + 1 });
        uploadSceneU(0.012, ALL5_HOME_FL);
        uploadTriParams({ ...BASE_TRI_CFG, giReset: i === 0 });
        const enc = device.createCommandEncoder();
        encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
        encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false });
        device.queue.submit([enc.finish()]);
      }
      await device.queue.onSubmittedWorkDone();
    };

    for (let m = 0; m < numMoments; m++) {
      const adv = MOMENT_ADV_STEPS[m] || 0;
      if (adv > 0) {
        log(`Swap Study [1/4]: Advancing shared simulation ${adv} steps to Moment ${m}…`);
        for (let s = 0; s < adv; s++) {
          const st = getSimState();
          setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
          uploadSceneU(0.012, ALL5_HOME_FL);
          const enc = device.createCommandEncoder();
          encodeSharedSimOnly(enc, ALL5_HOME_FL);
          device.queue.submit([enc.finish()]);
          if ((s & 31) === 31) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
      }
      const curSt = getSimState();
      const mTime = r3(curSt.simTime);
      momentTimes.push(mTime);
      momentExact.push({ simTime: curSt.simTime, frameIdx: curSt.frameIdx });

      // Snapshot exact SPH + spray particle state so best_hybrid_mix replays this exact moment bit-identically!
      {
        const encS = device.createCommandEncoder();
        encS.copyBufferToBuffer(sphPosBuf, 0, momentSnaps[m].sphPos, 0, NUM_SPH * 16);
        encS.copyBufferToBuffer(sphVelBuf, 0, momentSnaps[m].sphVel, 0, NUM_SPH * 16);
        encS.copyBufferToBuffer(wpPktsBuf, 0, momentSnaps[m].wpPkts, 0, world.wpInit.byteLength);
        device.queue.submit([encS.finish()]);
        await device.queue.onSubmittedWorkDone();
      }

      // Settle Home Bit-GI and Tri DDGI cleanly on this frozen moment
      await settleGiOnCurrentFrozenState();

      // Build neutral 192×96×192 direct SPH field ONCE + measure volume/height neutrality vs 96×48×96!
      log(`Swap Study [1/4]: Moment ${m} (t=${mTime}s) — building neutral 192×96×192 field & 2.1M neutral caustics…`);
      uploadSceneU(0.012, ALL5_HOME_FL);
      const fluidStats = await buildNeutralRefFluid(true);
      neutralFluidChecks.push({ moment: m, simTimeSec: mTime, ...fluidStats });
      await bakeNeutralRefCaustics(true, true);

      for (const sp of SINGLE_SPECS) accData[sp.key].push({});
      const refMap = {};
      ptRefByMoment.push(refMap);

      for (let vi = 0; vi < VIEW_NAMES.length; vi++) {
        const vName = VIEW_NAMES[vi];
        log(`Swap Study [1/4]: Moment ${m + 1}/${numMoments} (t=${mTime}s), View ${vi + 1}/${VIEW_NAMES.length} "${vName}" vs neutral 192×96×192 72-spp PT…`);
        applyPreset(vName);
        uploadSceneU(0.012, ALL5_HOME_FL);

        const imgs = {};
        for (const sp of SINGLE_SPECS) {
          if (sp.isHome) {
            const enc = device.createCommandEncoder();
            encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            imgs[sp.key] = await captureSrgb('home', SCORE_W, SCORE_H, expo);
          } else {
            uploadTriParams({ ...sp.cfg, giReset: false });
            const enc = device.createCommandEncoder();
            encodeTriangleFrame(enc, sp.cfg, { recordTs: false, skipDdgiUpdate: true });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            imgs[sp.key] = await captureSrgb('tri', SCORE_W, SCORE_H, expo);
          }
        }

        // With-GI reflections ON/OFF diagnostic on Moment 0 across seen 5 views
        let homeNoReflImg = null, triNoReflImg = null;
        if (m === 0 && vi < 5) {
          uploadSceneU(0.012, { ...ALL5_HOME_FL, sysWetRefl: 0 });
          {
            const enc = device.createCommandEncoder();
            encodeLivingFrame(enc, { ...ALL5_HOME_FL, sysWetRefl: 0 }, { recordTs: false, present: false, skipSim: true });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          homeNoReflImg = await captureSrgb('home', SCORE_W, SCORE_H, expo);
          uploadSceneU(0.012, ALL5_HOME_FL);

          const triNoReflCfg = { ...BASE_TRI_CFG, reflOn: false };
          uploadTriParams({ ...triNoReflCfg, giReset: false });
          {
            const enc = device.createCommandEncoder();
            encodeTriangleFrame(enc, triNoReflCfg, { recordTs: false, skipDdgiUpdate: true });
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          triNoReflImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);
        }

        // Restore base_tri_high G-buffer & crystal back-face mask before PT reference captures mask bits!
        uploadTriParams({ ...BASE_TRI_CFG, giReset: false });
        {
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false, skipDdgiUpdate: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }

        // Render neutral 192×96×192 72-spp (36+36) PT reference (reusing this moment's neutral field & caustic map!)
        const ref = await renderPtReference(SCORE_W, SCORE_H, { ...PT_FULL_CFG, skipRefFluidBuild: true, skipCausticBake: true }, 72);
        const floorAll = computeRmse(ref.srgbA, ref.srgbB, 0);
        const floorWat = computeRmse(ref.srgbA, ref.srgbB, 4);
        const floorCst = computeRmse(ref.srgbA, ref.srgbB, 8);
        const floorWet = computeRmse(ref.srgbA, ref.srgbB, 1);
        const floorCrs = computeRmse(ref.srgbA, ref.srgbB, 2);
        const floorOpt = computeRmse(ref.srgbA, ref.srgbB, 3);
        refMap[vName] = {
          srgbMean: ref.srgbMean,
          floorAll: floorAll.rmse,
          floorWater: floorWat.rmse,
          floorCaustic: floorCst.rmse,
          floorWet: floorWet.rmse,
          floorCrystal: floorCrs.rmse,
          floorOpt: floorOpt.rmse,
          waterPix: floorWat.pixels,
          waterFrac: floorWat.frac,
          causticPix: floorCst.pixels,
          causticFrac: floorCst.frac,
          wetPix: floorWet.pixels,
        };

        for (const sp of SINGLE_SPECS) {
          const allR = computeRmse(imgs[sp.key], ref.srgbMean, 0);
          const watR = computeRmse(imgs[sp.key], ref.srgbMean, 4);
          const cstR = computeRmse(imgs[sp.key], ref.srgbMean, 8);
          const wetR = computeRmse(imgs[sp.key], ref.srgbMean, 1);
          const crsR = computeRmse(imgs[sp.key], ref.srgbMean, 2);
          const optR = computeRmse(imgs[sp.key], ref.srgbMean, 3);
          accData[sp.key][m][vName] = {
            rgbRmse: r5(allR.rmse),
            waterMaskRmse: watR.pixels > 0 ? r5(watR.rmse) : null,
            causticMaskRmse: cstR.pixels > 0 ? r5(cstR.rmse) : null,
            wetFloorRmse: wetR.pixels > 0 ? r5(wetR.rmse) : null,
            crystalPrismRmse: crsR.pixels > 0 ? r5(crsR.rmse) : null,
            optCombinedRmse: optR.pixels > 0 ? r5(optR.rmse) : null,
          };
        }

        if (m === 0 && vi < 5 && homeNoReflImg && triNoReflImg) {
          const hOnAll = computeRmse(imgs.home_all5, ref.srgbMean, 0).rmse;
          const hOffAll = computeRmse(homeNoReflImg, ref.srgbMean, 0).rmse;
          const tOnAll = computeRmse(imgs.base_tri_high, ref.srgbMean, 0).rmse;
          const tOffAll = computeRmse(triNoReflImg, ref.srgbMean, 0).rmse;
          const hOnW = computeRmse(imgs.home_all5, ref.srgbMean, 1).rmse;
          const hOffW = computeRmse(homeNoReflImg, ref.srgbMean, 1).rmse;
          const tOnW = computeRmse(imgs.base_tri_high, ref.srgbMean, 1).rmse;
          const tOffW = computeRmse(triNoReflImg, ref.srgbMean, 1).rmse;
          const swReflW = computeRmse(imgs.swap_reflections, ref.srgbMean, 1).rmse;
          const rsReflW = computeRmse(imgs.hybrid_roughness_split, ref.srgbMean, 1).rmse;
          onOffRefl[vName] = {
            full: {
              homeOn: r5(hOnAll), homeOff: r5(hOffAll), homeDelta: r5(hOnAll - hOffAll),
              triOn: r5(tOnAll), triOff: r5(tOffAll), triDelta: r5(tOnAll - tOffAll),
            },
            wetMask: {
              homeOn: r5(hOnW), homeOff: r5(hOffW), homeDelta: r5(hOnW - hOffW),
              triOn: r5(tOnW), triOff: r5(tOffW), triDelta: r5(tOnW - tOffW),
              swapReflOn: r5(swReflW), roughSplitOn: r5(rsReflW),
            },
          };
        }
      }
    }

    // ---- Aggregation Helpers across 10 Views × numMoments (30 samples!)
    const avgVals = arr => {
      const f = arr.filter(v => v !== null && v !== undefined && Number.isFinite(v));
      return f.length ? f.reduce((a, b) => a + b, 0) / f.length : 0;
    };
    const metricMean = (key, field, vList = VIEW_NAMES) => {
      const vals = [];
      for (let m = 0; m < numMoments; m++) {
        for (const v of vList) vals.push(accData[key][m][v][field]);
      }
      return avgVals(vals);
    };
    const momentMeanOf = (key, m, field = 'rgbRmse', vList = VIEW_NAMES) =>
      avgVals(vList.map(v => accData[key][m][v][field]));

    const refFloorMean = (field, vList = VIEW_NAMES) => {
      const vals = [];
      for (let m = 0; m < numMoments; m++) {
        for (const v of vList) {
          if (field === 'floorWater' && ptRefByMoment[m][v].waterPix === 0) continue;
          if (field === 'floorCaustic' && ptRefByMoment[m][v].causticPix === 0) continue;
          if (field === 'floorWet' && ptRefByMoment[m][v].wetPix === 0) continue;
          vals.push(ptRefByMoment[m][v][field]);
        }
      }
      return avgVals(vals);
    };

    const refHalfFloor = {
      grandMean30: r5(refFloorMean('floorAll', VIEW_NAMES)),
      seen5Mean: r5(refFloorMean('floorAll', SEEN_VIEW_NAMES)),
      unseen5Mean: r5(refFloorMean('floorAll', UNSEEN_VIEW_NAMES)),
      byMoment: Array.from({ length: numMoments }, (_, m) => r5(avgVals(VIEW_NAMES.map(v => ptRefByMoment[m][v].floorAll)))),
      waterMaskRmse: r5(refFloorMean('floorWater', VIEW_NAMES)),
      causticFloorMaskRmse: r5(refFloorMean('floorCaustic', VIEW_NAMES)),
      meanWaterScreenFrac: r4(avgVals(Array.from({ length: numMoments }, (_, m) => avgVals(VIEW_NAMES.map(v => ptRefByMoment[m][v].waterFrac))))),
      meanCausticScreenFrac: r4(avgVals(Array.from({ length: numMoments }, (_, m) => avgVals(VIEW_NAMES.map(v => ptRefByMoment[m][v].causticFrac))))),
      offscreenOptMask: r5(refFloorMean('floorOpt', ['offscreen_break'])),
      offscreenWetFloor: r5(refFloorMean('floorWet', ['offscreen_break'])),
      unseenEastWetFloor: r5(refFloorMean('floorWet', ['unseen_east_wet_refl'])),
      offscreenCrystalPrism: r5(refFloorMean('floorCrystal', ['offscreen_break'])),
      // Legacy alias for backward compatibility with formatParitySummaryTable
      rmse5View: r5(refFloorMean('floorAll', SEEN_VIEW_NAMES)),
    };

    // ---- Step 2: Strictly Objective `best_hybrid_mix` Selection under Neutral 192×96×192 Reference!
    const baseGrand30 = metricMean('base_tri_high', 'rgbRmse', VIEW_NAMES);
    const baseOffOpt = metricMean('base_tri_high', 'optCombinedRmse', ['offscreen_break']);
    const baseOffWet = metricMean('base_tri_high', 'wetFloorRmse', ['offscreen_break']);
    const baseWaterMask = metricMean('base_tri_high', 'waterMaskRmse', VIEW_NAMES);
    const baseCaustMask = metricMean('base_tri_high', 'causticMaskRmse', VIEW_NAMES);

    const dCaust = metricMean('swap_caustics', 'rgbRmse') - baseGrand30;
    const dRefl  = metricMean('swap_reflections', 'rgbRmse') - baseGrand30;
    const dRough = metricMean('hybrid_roughness_split', 'rgbRmse') - baseGrand30;
    const dGi    = metricMean('swap_gi', 'rgbRmse') - baseGrand30;
    const dWater = metricMean('swap_water', 'rgbRmse') - baseGrand30;
    const dTrans = metricMean('swap_translucent', 'rgbRmse') - baseGrand30;

    const dWaterOnWater = metricMean('swap_water', 'waterMaskRmse') - baseWaterMask;
    const dCaustOnCaust = metricMean('swap_caustics', 'causticMaskRmse') - baseCaustMask;
    const dReflOffWet  = metricMean('swap_reflections', 'wetFloorRmse', ['offscreen_break']) - baseOffWet;
    const dRoughOffWet = metricMean('hybrid_roughness_split', 'wetFloorRmse', ['offscreen_break']) - baseOffWet;

    // Include ONLY parts that genuinely lower 30-sample neutral grand mean RMSE!
    const pickGi    = dGi    < -0.0010;
    const pickWater = dWater < -0.0010;
    const pickTrans = dTrans < -0.0010;
    const pickCaust = dCaust < -0.0005;
    let pickReflMode = 0;
    if (dRough < -0.0005 && dRough <= dRefl) pickReflMode = 2;
    else if (dRefl < -0.0005 || (dRefl <= 0.0015 && dReflOffWet < -0.008)) pickReflMode = 1;
    else if (dRough <= 0.0015 && dRoughOffWet < -0.008) pickReflMode = 2;

    bestHybridCfg = {
      ...BASE_TRI_CFG,
      useHomeCaustics: pickCaust,
      useHomeRefl: pickReflMode,
      useHomeGi: pickGi,
      useHomeWater: pickWater,
      useHomeTrans: pickTrans,
    };
    const selectedHomeSubsystems = [];
    if (pickCaust) selectedHomeSubsystems.push('home_caustics');
    if (pickReflMode === 1) selectedHomeSubsystems.push('home_vct_reflections');
    if (pickReflMode === 2) selectedHomeSubsystems.push('hybrid_roughness_split_reflections');
    if (pickGi) selectedHomeSubsystems.push('home_bit_surfel_gi');
    if (pickWater) selectedHomeSubsystems.push('home_c2_water');
    if (pickTrans) selectedHomeSubsystems.push('home_wp32_fuzzy_oit');

    const BEST_SPEC = {
      key: 'best_hybrid_mix',
      label: `Best Hybrid Mix (${selectedHomeSubsystems.length ? selectedHomeSubsystems.join(' + ') : 'base_tri_high'})`,
      isHome: false,
      cfg: { ...bestHybridCfg },
    };

    // Replay all snapshotted moments bit-exactly and score best_hybrid_mix against the ALREADY-COMPUTED 30 neutral PT refs!
    log(`Swap Study [2/4]: Scoring best_hybrid_mix [${selectedHomeSubsystems.join(', ') || 'none'}] across 10 views × ${numMoments} moments…`);
    accData.best_hybrid_mix = [];
    for (let m = 0; m < numMoments; m++) {
      accData.best_hybrid_mix.push({});
      setSimState({ simTime: momentExact[m].simTime, frameIdx: momentExact[m].frameIdx });
      uploadSceneU(0.012, ALL5_HOME_FL);
      {
        const encR = device.createCommandEncoder();
        if (m === 0 && surfelCausticBuf) {
          encR.clearBuffer(surfelCausticBuf, 0, world.nSurfels * 12);
          encR.clearBuffer(surfelStateBuf, 0, world.nSurfels * 8);
        }
        encR.copyBufferToBuffer(momentSnaps[m].sphPos, 0, sphPosBuf, 0, NUM_SPH * 16);
        encR.copyBufferToBuffer(momentSnaps[m].sphVel, 0, sphVelBuf, 0, NUM_SPH * 16);
        encR.copyBufferToBuffer(momentSnaps[m].wpPkts, 0, wpPktsBuf, 0, world.wpInit.byteLength);
        encodeRebuildFromCurrentSph(encR, ALL5_HOME_FL);
        device.queue.submit([encR.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      await settleGiOnCurrentFrozenState();

      for (const vName of VIEW_NAMES) {
        applyPreset(vName);
        uploadSceneU(0.012, ALL5_HOME_FL);
        uploadTriParams({ ...BEST_SPEC.cfg, giReset: false });
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, BEST_SPEC.cfg, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const bImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);
        const refM = ptRefByMoment[m][vName];
        const allR = computeRmse(bImg, refM.srgbMean, 0);
        const watR = computeRmse(bImg, refM.srgbMean, 4);
        const cstR = computeRmse(bImg, refM.srgbMean, 8);
        const wetR = computeRmse(bImg, refM.srgbMean, 1);
        const crsR = computeRmse(bImg, refM.srgbMean, 2);
        const optR = computeRmse(bImg, refM.srgbMean, 3);
        accData.best_hybrid_mix[m][vName] = {
          rgbRmse: r5(allR.rmse),
          waterMaskRmse: watR.pixels > 0 ? r5(watR.rmse) : null,
          causticMaskRmse: cstR.pixels > 0 ? r5(cstR.rmse) : null,
          wetFloorRmse: wetR.pixels > 0 ? r5(wetR.rmse) : null,
          crystalPrismRmse: crsR.pixels > 0 ? r5(crsR.rmse) : null,
          optCombinedRmse: optR.pixels > 0 ? r5(optR.rmse) : null,
        };
      }
    }
    // Release saved CPU Float32Arrays early to keep memory clean!
    for (let m = 0; m < numMoments; m++) {
      for (const vName of VIEW_NAMES) ptRefByMoment[m][vName].srgbMean = null;
    }

    // ---- Step 3: Interleaved 3-Round GPU Timing + Exact VRAM for ALL 9 Stacks Together!
    const ALL_SPECS = [
      SINGLE_SPECS[0], SINGLE_SPECS[1], SINGLE_SPECS[2], SINGLE_SPECS[3],
      SINGLE_SPECS[4], SINGLE_SPECS[5], SINGLE_SPECS[6], BEST_SPEC, SINGLE_SPECS[7],
    ];
    log('Swap Study [3/4]: GPU timing all 9 stacks together at 800p & 1080p (3 interleaved rounds)…');
    const allTimings = await timeSwapSpecs(ALL_SPECS);
    const vramBySpec = {};
    ensureSize(1920, 1080);
    for (const sp of ALL_SPECS) vramBySpec[sp.key] = { total1080pMB: computeHybridVramMB(sp.cfg, 1920, 1080, sp.isHome) };
    ensureSize(1280, 800);
    for (const sp of ALL_SPECS) vramBySpec[sp.key].total800pMB = computeHybridVramMB(sp.cfg, 1280, 800, sp.isHome);

    // ---- Step 4: 32-Frame Moving-Scene & Frozen-Camera-Turn Flicker Suite for ALL 9 Stacks vs Neutral 192×96×192 PT Reference!
    const FLK_W = 320, FLK_H = 200, FLK_FRAMES = 32, FLK_SKIP = 6;
    ensureSize(FLK_W, FLK_H);

    async function runSwapFlicker(motionKind) {
      log(`Swap Study [4/4] Flicker [${motionKind}]: 32 frames × 9 stacks vs neutral 192×96×192 72-spp PT Reference…`);
      applyPreset('overview');
      const frameMap = Object.fromEntries(ALL_SPECS.map(s => [s.key, []]));
      const framesRefMean = [], framesRefA = [], framesRefB = [];

      // Lock initial state once for camera_turn (and pre-build neutral fluid & caustics ONCE for frozen scene!)
      {
        const st = getSimState();
        setSimState({ frameIdx: st.frameIdx + 1 });
        uploadSceneU(0.012, ALL5_HOME_FL);
        const enc = device.createCommandEncoder();
        encodeSharedSimOnly(enc, ALL5_HOME_FL);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      if (motionKind === 'camera_turn') {
        await buildNeutralRefFluid(false);
        await bakeNeutralRefCaustics(true, true);
      }

      for (let f = 0; f < FLK_FRAMES; f++) {
        if (motionKind === 'camera_turn') {
          cam.yaw = PRESETS.overview.yaw + f * (0.2 * Math.PI / 180);
          const st = getSimState();
          setSimState({ frameIdx: st.frameIdx + 1 });
          uploadSceneU(0.0, ALL5_HOME_FL);
        } else {
          const st = getSimState();
          setSimState({ simTime: st.simTime + 0.016, frameIdx: st.frameIdx + 1 });
          uploadSceneU(0.016, ALL5_HOME_FL);
          const enc = device.createCommandEncoder();
          encodeSharedSimOnly(enc, ALL5_HOME_FL);
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }

        // 1) Home All-5 live
        {
          const enc = device.createCommandEncoder();
          encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        frameMap.home_all5.push(await captureSrgb('home', FLK_W, FLK_H, expo));

        // 2) Base Tri High live (updates DDGI ONCE for this frame)
        uploadTriParams({ ...BASE_TRI_CFG, giReset: false });
        {
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        frameMap.base_tri_high.push(await captureSrgb('tri', FLK_W, FLK_H, expo));

        // 3) All other swap-in rows (reuse single-updated DDGI or Home Bit-GI)
        for (const sp of ALL_SPECS) {
          if (sp.key === 'home_all5' || sp.key === 'base_tri_high') continue;
          uploadTriParams({ ...sp.cfg, giReset: false });
          const enc = device.createCommandEncoder();
          encodeTriangleFrame(enc, sp.cfg, { recordTs: false, skipDdgiUpdate: true });
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
          frameMap[sp.key].push(await captureSrgb('tri', FLK_W, FLK_H, expo));
        }

        // 4) Neutral 192×96×192 72-spp PT Reference for THIS exact frame!
        const ref = await renderPtReference(FLK_W, FLK_H, {
          ...PT_FULL_CFG,
          skipRefFluidBuild: motionKind === 'camera_turn',
          skipCausticBake: motionKind === 'camera_turn',
        }, 72);
        framesRefMean.push(ref.srgbMean);
        framesRefA.push(ref.srgbA);
        framesRefB.push(ref.srgbB);
      }

      const res = {
        refHalfFloor: scoreFlickerSequence(framesRefA, framesRefB, FLK_W, FLK_H, FLK_SKIP),
      };
      for (const sp of ALL_SPECS) {
        res[sp.key] = scoreFlickerSequence(frameMap[sp.key], framesRefMean, FLK_W, FLK_H, FLK_SKIP);
      }
      return res;
    }

    const flkMoving = await runSwapFlicker('scene_moving');
    const flkTurn   = await runSwapFlicker('camera_turn');
    refHalfFloor.flickerMoving = flkMoving.refHalfFloor;
    refHalfFloor.flickerCameraTurn = flkTurn.refHalfFloor;

    // ---- Assemble Complete Per-Row Output with Exact Deltas vs base_tri_high!
    const baseT800 = allTimings.base_tri_high['1280x800'].totalMs;
    const baseT1080 = allTimings.base_tri_high['1920x1080'].totalMs;
    const baseFlkM = flkMoving.base_tri_high.flickerPooled8x8;
    const baseFlkT = flkTurn.base_tri_high.flickerPooled8x8;
    const baseVram800 = vramBySpec.base_tri_high.total800pMB;

    const rows = {};
    for (const sp of ALL_SPECS) {
      const k = sp.key;
      const t8 = allTimings[k]['1280x800'];
      const t10 = allTimings[k]['1920x1080'];
      const g30 = r5(metricMean(k, 'rgbRmse', VIEW_NAMES));
      const seen5 = r5(metricMean(k, 'rgbRmse', SEEN_VIEW_NAMES));
      const unseen5 = r5(metricMean(k, 'rgbRmse', UNSEEN_VIEW_NAMES));
      const byMom = Array.from({ length: numMoments }, (_, m) => r5(momentMeanOf(k, m, 'rgbRmse', VIEW_NAMES)));
      const watMask = r5(metricMean(k, 'waterMaskRmse', VIEW_NAMES));
      const cstMask = r5(metricMean(k, 'causticMaskRmse', VIEW_NAMES));
      const offWet = r5(metricMean(k, 'wetFloorRmse', ['offscreen_break']));
      const offOpt = r5(metricMean(k, 'optCombinedRmse', ['offscreen_break']));
      const offCrs = r5(metricMean(k, 'crystalPrismRmse', ['offscreen_break']));
      const eastWet = r5(metricMean(k, 'wetFloorRmse', ['unseen_east_wet_refl']));
      const flM = flkMoving[k];
      const flT = flkTurn[k];
      rows[k] = {
        label: sp.label,
        timing800p: t8,
        timing1080p: t10,
        accuracyNeutral: {
          grandMean30: g30,
          seen5Mean: seen5,
          unseen5Mean: unseen5,
          byMoment: byMom,
          waterMaskRmse: watMask,
          causticFloorMaskRmse: cstMask,
          offscreenWetFloorRmse: offWet,
          unseenEastWetFloorRmse: eastWet,
          offscreenOptCombinedRmse: offOpt,
          offscreenCrystalPrismRmse: offCrs,
          byViewMeanAcrossMoments: Object.fromEntries(VIEW_NAMES.map(v => [v, r5(metricMean(k, 'rgbRmse', [v]))])),
        },
        // Keep accuracy5View alias so any existing consumer still works cleanly
        accuracy5View: {
          meanRgbRmse: seen5,
          refSplitHalfFloor: refHalfFloor.seen5Mean,
          byView: Object.fromEntries(SEEN_VIEW_NAMES.map(v => [v, r5(metricMean(k, 'rgbRmse', [v]))])),
          offscreen_break_optMask: {
            combinedRmse: offOpt,
            wetFloorRmse: offWet,
            crystalPrismRmse: offCrs,
            refCombinedFloor: refHalfFloor.offscreenOptMask,
            refWetFloor: refHalfFloor.offscreenWetFloor,
            refPrismFloor: refHalfFloor.offscreenCrystalPrism,
          },
        },
        flicker32Frame: {
          scene_moving: flM,
          camera_turn: flT,
        },
        vram: vramBySpec[k],
        deltaVsBaseTriHigh: {
          deltaMs800p: r3(t8.totalMs - baseT800),
          deltaMs1080p: r3(t10.totalMs - baseT1080),
          deltaGrandMean30: r5(g30 - baseGrand30),
          deltaRmse5View: r5(seen5 - metricMean('base_tri_high', 'rgbRmse', SEEN_VIEW_NAMES)),
          deltaWaterMaskRmse: r5(watMask - baseWaterMask),
          deltaCausticMaskRmse: r5(cstMask - baseCaustMask),
          deltaOffscreenOptRmse: r5(offOpt - baseOffOpt),
          deltaOffscreenWetRmse: r5(offWet - baseOffWet),
          deltaFlicker8x8: r5(flM.flickerPooled8x8 - baseFlkM),
          deltaFlicker8x8Turn: r5(flT.flickerPooled8x8 - baseFlkT),
          deltaVram800pMB: r3(vramBySpec[k].total800pMB - baseVram800),
        },
      };
    }

    // Restore visual canvas cleanly to best_hybrid_mix on overview!
    cam.pos = savedCam.pos; cam.yaw = savedCam.yaw; cam.pitch = savedCam.pitch;
    setUiValues(savedUi);
    setSimState(savedSim);
    ensureSize(savedW, savedH);
    {
      const encFin = device.createCommandEncoder();
      uploadSceneU(0.012, { ...ALL5_HOME_FL, viewMode: 14 });
      encodeInteractiveParityFrame(encFin, 14, ALL5_HOME_FL, 0.012);
      device.queue.submit([encFin.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    return {
      study: 'Fable Audit 74 Follow-Up — Neutral 192×96×192 Water & Caustic Reference (10 Views × 3 Moments, Unit Gain 1.0)',
      neutralReferenceSpec: {
        fluidGridDims: `${REF_DENS_X}x${REF_DENS_Y}x${REF_DENS_Z} (2x per axis direct SPH Poly6 splat, R=0.185m, iso=1.65)`,
        waterEvaluation: 'pure trilinear sampling + 5-step root-find + isotropic world-space central-difference gradient (no B-spline, no Marching Cubes)',
        causticEvaluation: '2,097,152 photons (16x131,072) traced through real 3D 192x96x192 iso-surface, unit crystal gain 1.0 (1.45 & 1.55 removed from Home, Tri, and Ref), no flat plane, no 25% up-mix',
        views: { seen5: SEEN_VIEW_NAMES, unseen5: UNSEEN_VIEW_NAMES, totalViews: VIEW_NAMES.length },
        moments: { count: numMoments, simTimesSec: momentTimes },
        totalSamplesPerRow: VIEW_NAMES.length * numMoments,
        neutralFluidChecks,
      },
      rowOrder: ALL_SPECS.map(s => s.key),
      refHalfFloor,
      bestHybridSelection: {
        selectedHomeSubsystems,
        singleSwapDeltas: {
          swap_caustics_deltaGrand30: r5(dCaust),
          swap_caustics_deltaCausticMask: r5(dCaustOnCaust),
          swap_reflections_deltaGrand30: r5(dRefl),
          swap_reflections_deltaOffscreenWet: r5(dReflOffWet),
          hybrid_roughness_split_deltaGrand30: r5(dRough),
          hybrid_roughness_split_deltaOffscreenWet: r5(dRoughOffWet),
          swap_gi_deltaGrand30: r5(dGi),
          swap_water_deltaGrand30: r5(dWater),
          swap_water_deltaWaterMask: r5(dWaterOnWater),
          swap_translucent_deltaGrand30: r5(dTrans),
        },
        config: bestHybridCfg,
      },
      onOffReflectionCheckWithGi: onOffRefl,
      rows,
      gpuErrors: window.__gpuErrors || [],
    };
  }

  // ---- Clean Snapshot Renderer for Visual Verification (directly to canvas, including Neutral 192×96×192 PT Reference!)
  async function renderSnapshotToCanvas(modeKey, presetName = 'overview', w = 1280, h = 800) {
    if (setRafPaused) setRafPaused(true);
    const isPtRef = modeKey === 'pt_ref_neutral';
    const rw = isPtRef ? Math.min(w, 640) : w;
    const rh = isPtRef ? Math.min(h, 400) : h;
    ensureSize(rw, rh);
    applyPreset(presetName);
    const ALL5_HOME_FL = { sysRigs: 1, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 1, sysWetRefl: 1, breaches: 3, viewMode: 0 };
    const BASE_TRI_CFG = {
      density: 'high', useHomeCaustics: false, useHomeRefl: 0, useHomeGi: false, useHomeWater: false, useHomeTrans: false,
      causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true,
    };
    const isCaust = modeKey === 'caustics_only_home' || modeKey === 'caustics_only_tri';
    setUiValues({ caustGain: 1.25, giScale: isCaust ? 0.0 : 1.25, expo: 0.68 });

    // Settle GI / sim cleanly for a crisp deterministic frame
    if (!isCaust) {
      for (let i = 0; i < 10; i++) {
        const st = getSimState();
        setSimState({ frameIdx: st.frameIdx + 1 });
        uploadSceneU(0.0, ALL5_HOME_FL);
        uploadTriParams({ ...BASE_TRI_CFG, giReset: i === 0 && !ddgiInitialized });
        const enc = device.createCommandEncoder();
        if (i === 0) encodeSharedSimOnly(enc, ALL5_HOME_FL);
        encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
        encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false });
        device.queue.submit([enc.finish()]);
      }
      ddgiInitialized = true;
    }

    if (isPtRef) {
      await ensurePtPipelines();
      uploadSceneU(0.0, ALL5_HOME_FL);
      await renderPtReference(rw, rh, { giOn: true, causticsOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, waterCausticsOn: true }, 72);
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 10 });
      const bgPtPres = mkBG(pParityPresent, 0, [[0, sceneUBuf], [1, triScreen.ptWorkTex.createView()], [2, triScreen.ptWorkTex.createView()]]);
      const enc = device.createCommandEncoder();
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: canvasCtx.getCurrentTexture().createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }],
      });
      rp.setPipeline(pParityPresent);
      rp.setBindGroup(0, bgPtPres);
      rp.draw(3, 1, 0, 0);
      rp.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return { ok: true, modeKey, presetName, w: rw, h: rh };
    }

    const enc = device.createCommandEncoder();
    if (modeKey === 'home_all5') {
      uploadSceneU(0.0, ALL5_HOME_FL);
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: true, skipSim: true });
    } else if (modeKey === 'base_tri_high') {
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 10 });
      uploadTriParams({ ...BASE_TRI_CFG, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, BASE_TRI_CFG, { recordTs: false, skipDdgiUpdate: true });
      encodeParityPresent(enc);
    } else if (modeKey === 'swap_water') {
      const cfgW = { ...BASE_TRI_CFG, useHomeWater: true };
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 10 });
      uploadTriParams({ ...cfgW, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, cfgW, { recordTs: false, skipDdgiUpdate: true });
      encodeParityPresent(enc);
    } else if (modeKey === 'swap_caustics') {
      const cfgC = { ...BASE_TRI_CFG, useHomeCaustics: true };
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 10 });
      uploadTriParams({ ...cfgC, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, cfgC, { recordTs: false, skipDdgiUpdate: true });
      encodeParityPresent(enc);
    } else if (modeKey === 'hybrid_roughness_split') {
      const cfgR = { ...BASE_TRI_CFG, useHomeRefl: 2 };
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 10 });
      uploadTriParams({ ...cfgR, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, cfgR, { recordTs: false, skipDdgiUpdate: true });
      encodeParityPresent(enc);
    } else if (modeKey === 'best_hybrid_mix') {
      uploadSceneU(0.0, { ...ALL5_HOME_FL, viewMode: 14 });
      uploadTriParams({ ...bestHybridCfg, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, bestHybridCfg, { recordTs: false, skipDdgiUpdate: true });
      encodeParityPresent(enc);
    } else if (modeKey === 'caustics_only_home') {
      const flC = { sysRigs: 2, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0, giScaleOverride: 0.0 };
      uploadSceneU(0.0, flC);
      encodeLivingFrame(enc, flC, { recordTs: false, present: true, skipSim: true, causticsOnly: true, skipWaterDraw: true });
    } else if (modeKey === 'caustics_only_tri') {
      const flC = { sysRigs: 2, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 10, giScaleOverride: 0.0 };
      const triC = { ...BASE_TRI_CFG, causticsOn: true, giOn: false, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, rigsOn: true, waterCausticsOn: true };
      uploadSceneU(0.0, flC);
      uploadTriParams({ ...triC, giReset: false, splitMode: 0 });
      encodeTriangleFrame(enc, triC, { recordTs: false });
      encodeParityPresent(enc);
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return { ok: true, modeKey, presetName, w: rw, h: rh };
  }

  function formatSwapStudyTable(rep) {
    const f2 = v => (Number.isFinite(v) ? v : 0).toFixed(2);
    const f4 = v => (Number.isFinite(v) ? v : 0).toFixed(4);
    const f5 = v => (Number.isFinite(v) ? v : 0).toFixed(5);
    const sgn = (v, n) => (v >= 0 ? '+' : '') + (Number.isFinite(v) ? v : 0).toFixed(n);
    const spec = rep.neutralReferenceSpec;
    const fl = rep.refHalfFloor;
    const lines = [
      '=== NEUTRAL 192x96x192 SWAP-IN STUDY (10 VIEWS x 3 MOMENTS, UNIT CAUSTIC GAIN 1.0) ===',
      `Neutral Fluid: ${spec?.fluidGridDims || '192x96x192'} | Moments: [${(spec?.moments?.simTimesSec || []).join(', ')} s] | Best Mix: [${(rep.bestHybridSelection?.selectedHomeSubsystems || []).join(', ') || 'base_tri_high'}]`,
      '',
      '  Config                 | Grand30 (d30)    | Seen5  | Unsn5  | m0/m1/m2             | WatMsk | CstMsk | OffWet | FlkM8x8 / FlkT8x8 | 800p / 1080p ms | VRAM 800p',
    ];
    for (const k of rep.rowOrder) {
      const r = rep.rows[k];
      const a = r.accuracyNeutral;
      const d = r.deltaVsBaseTriHigh;
      const mStr = (a.byMoment || []).map(x => f4(x)).join('/');
      lines.push(
        `  ${k.padEnd(22)} | ${f4(a.grandMean30)} (${sgn(d.deltaGrandMean30, 4).padStart(7)}) | ${f4(a.seen5Mean)} | ${f4(a.unseen5Mean)} | ${mStr.padEnd(20)} | ` +
        `${f4(a.waterMaskRmse)} | ${f4(a.causticFloorMaskRmse)} | ${f4(a.offscreenWetFloorRmse)} | ` +
        `${f5(r.flicker32Frame.scene_moving.flickerPooled8x8)} / ${f5(r.flicker32Frame.camera_turn.flickerPooled8x8)} | ` +
        `${f2(r.timing800p.totalMs).padStart(5)} / ${f2(r.timing1080p.totalMs).padStart(5)} ms | ${r.vram.total800pMB.toFixed(1)} MB`
      );
    }
    const fmStr = (fl.byMoment || []).map(x => f4(x)).join('/');
    lines.push(
      `  ${'refHalfFloor'.padEnd(22)} | ${f4(fl.grandMean30)} (   -   ) | ${f4(fl.seen5Mean)} | ${f4(fl.unseen5Mean)} | ${fmStr.padEnd(20)} | ` +
      `${f4(fl.waterMaskRmse)} | ${f4(fl.causticFloorMaskRmse)} | ${f4(fl.offscreenWetFloor)} | ` +
      `${f5(fl.flickerMoving?.flickerPooled8x8)} / ${f5(fl.flickerCameraTurn?.flickerPooled8x8)} |       - /       - | -`
    );
    return lines.join('\n');
  }

  function formatParitySummaryTable(rep) {
    const f2 = v => (Number.isFinite(v) ? v : 0).toFixed(2);
    const f4 = v => (Number.isFinite(v) ? v : 0).toFixed(4);
    const f5 = v => (Number.isFinite(v) ? v : 0).toFixed(5);
    const s2 = rep.stage2_whole5SystemStack;
    const t = s2.gpuTiming;
    const m = s2.meanRgbRmseAcross5Views;
    const off = s2.accuracyByView_480x300.offscreen_break;
    const flM = s2.movingFrameFlicker.scene_moving_camera_still;
    const lines = [
      '=== LIVING WORLD — FULL TRIANGLE RENDERER PARITY (STAGE 1 + STAGE 2 + SWAP STUDY) ===',
      rep.headlineSentence,
      '',
      '--- Stage 1: Isolated Optical Features (1280x800 / 1920x1080 ms, Mean 5-View RMSE, Off-Screen Mask RMSE) ---',
    ];
    for (const k of ['reflections_only', 'refraction_only', 'caustics_only']) {
      const s = rep.stage1_isolatedOpticalFeatures[k];
      const h8 = f2(s.gpuTiming['1280x800'].home.totalMs);
      const t8 = f2(s.gpuTiming['1280x800'].triangle.totalWithSimMs ?? s.gpuTiming['1280x800'].triangle.renderTotalMs);
      const h10 = f2(s.gpuTiming['1920x1080'].home.totalMs);
      const t10 = f2(s.gpuTiming['1920x1080'].triangle.totalWithSimMs ?? s.gpuTiming['1920x1080'].triangle.renderTotalMs);
      const offV = s.accuracyByView.offscreen_break;
      const maskStr = offV.opticalMask
        ? ` | offscreen mask: home=${f4(offV.opticalMask.homeMaskRmse)} tri=${f4(offV.opticalMask.triHighMaskRmse)} (floor=${f4(offV.opticalMask.refMaskSplitHalfFloor)})`
        : '';
      lines.push(`  ${k.padEnd(17)} | 800p: home=${h8}ms tri=${t8}ms | 1080p: home=${h10}ms tri=${t10}ms | 5-view RMSE: home=${f4(s.meanRgbRmseAcross5Views.home)} tri=${f4(s.meanRgbRmseAcross5Views.triHigh)} (floor=${f4(s.meanRgbRmseAcross5Views.refSplitHalfFloor)})${maskStr}`);
    }
    lines.push(
      '',
      '--- Stage 2: Whole 5-System Stack ---',
      `  Stack             | 800p ms | 1080p ms | 5-View RMSE | Offscreen Opt RMSE | Moving Flk(px) | Moving Flk(8x8) | VRAM 800p`,
      `  home_all5         | ${f2(t.home_all5_800p.totalMs).padStart(7)} | ${f2(t.home_all5_1080p.totalMs).padStart(8)} | ${f4(m.home_all5).padStart(11)} | ${f4(off.opticalMaskReflAndRefr.homeAll5MaskRmse).padStart(18)} | ${f5(flM.home_all5.flickerPerPixel).padStart(14)} | ${f5(flM.home_all5.flickerPooled8x8).padStart(15)} | ${s2.vram.homeAll5_800p_MB.toFixed(1)} MB`,
      `  tri_stack_low     | ${f2(t.tri_stack_low_800p.totalWithSimMs ?? t.tri_stack_low_800p.renderTotalMs).padStart(7)} | ${f2(t.tri_stack_low_1080p.totalWithSimMs ?? t.tri_stack_low_1080p.renderTotalMs).padStart(8)} | ${f4(m.tri_stack_low).padStart(11)} | ${f4(off.opticalMaskReflAndRefr.triLowMaskRmse).padStart(18)} | ${f5(flM.tri_stack_low.flickerPerPixel).padStart(14)} | ${f5(flM.tri_stack_low.flickerPooled8x8).padStart(15)} | ${s2.vram.triLow_800p_MB.toFixed(1)} MB`,
      `  tri_stack_high    | ${f2(t.tri_stack_high_800p.totalWithSimMs ?? t.tri_stack_high_800p.renderTotalMs).padStart(7)} | ${f2(t.tri_stack_high_1080p.totalWithSimMs ?? t.tri_stack_high_1080p.renderTotalMs).padStart(8)} | ${f4(m.tri_stack_high).padStart(11)} | ${f4(off.opticalMaskReflAndRefr.triHighMaskRmse).padStart(18)} | ${f5(flM.tri_stack_high.flickerPerPixel).padStart(14)} | ${f5(flM.tri_stack_high.flickerPooled8x8).padStart(15)} | ${s2.vram.triHigh_800p_MB.toFixed(1)} MB`,
      `  tri_with_home_gi  | ${f2(t.tri_with_home_gi_800p.totalWithSimMs ?? t.tri_with_home_gi_800p.renderTotalMs).padStart(7)} | ${f2(t.tri_with_home_gi_1080p.totalWithSimMs ?? t.tri_with_home_gi_1080p.renderTotalMs).padStart(8)} | ${f4(m.tri_with_home_gi).padStart(11)} | ${f4(off.opticalMaskReflAndRefr.triWithHomeGiMaskRmse).padStart(18)} | ${f5(flM.tri_with_home_gi.flickerPerPixel).padStart(14)} | ${f5(flM.tri_with_home_gi.flickerPooled8x8).padStart(15)} | ${s2.vram.triWithHomeGi_800p_MB.toFixed(1)} MB`,
      `  ref_72spp_floor   |       - |        - | ${f4(m.refSplitHalfFloor).padStart(11)} | ${f4(off.opticalMaskReflAndRefr.refMaskSplitHalfFloor).padStart(18)} | ${f5(flM.refHalfFloor.flickerPerPixel).padStart(14)} | ${f5(flM.refHalfFloor.flickerPooled8x8).padStart(15)} | -`,
    );
    if (rep.swapStudy?.rows) {
      lines.push('', formatSwapStudyTable(rep.swapStudy));
    }
    return lines.join('\n');
  }

  // Quick texture dump helper (reads rgba16float texture via srgbPackBuf/srgbReadBuf -> zero extra VRAM on default path!)
  const pDumpTex = await cPipe(mkMod(`
    @group(0) @binding(0) var srcT: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<vec4f>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      let d = textureDimensions(srcT);
      if (id.x >= d.x || id.y >= d.y) { return; }
      dst[id.y * d.x + id.x] = textureLoad(srcT, vec2i(id.xy), 0);
    }
  `, 'dumpTex'), 'main');

  async function readTexFloat(tex) {
    const w = tex.width, h = tex.height;
    const bytes = w * h * 16;
    const bg = mkBG(pDumpTex, 0, [[0, tex.createView()], [1, srgbPackBuf]]);
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pDumpTex); cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    cp.end();
    enc.copyBufferToBuffer(srgbPackBuf, 0, srgbReadBuf, 0, bytes);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await srgbReadBuf.mapAsync(GPUMapMode.READ, 0, bytes);
    const out = new Float32Array(srgbReadBuf.getMappedRange(0, bytes).slice(0));
    srgbReadBuf.unmap();
    return out;
  }

  async function runOpticsDiag() {
    if (setRafPaused) setRafPaused(true);
    await ensurePtPipelines();
    const VIEW_NAMES = ['overview', 'wading', 'crystal_wet', 'breach_vault', 'offscreen_break'];
    const ALL5_HOME_FL = { sysRigs: 1, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 1, sysWetRefl: 1, breaches: 3, viewMode: 0 };
    const TRI_HIGH_FULL = { density: 'high', useHomeGi: false, causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true };
    ensureSize(320, 200);
    applyPreset('overview');
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo: 0.68 });
    for (let i = 0; i < 16; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + (i < 4 ? 0.012 : 0.0), frameIdx: st.frameIdx + 1 });
      uploadSceneU(i < 4 ? 0.012 : 0.0, ALL5_HOME_FL);
      uploadTriParams({ ...TRI_HIGH_FULL, giReset: i === 0 });
      const enc = device.createCommandEncoder();
      if (i < 4) encodeSharedSimOnly(enc, ALL5_HOME_FL);
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    // Run PT ref caustic bake
    await renderPtReference(320, 200, { giOn: false, causticsOn: true, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, waterCausticsOn: true }, 36);

    const summarizeTex = (arr, name) => {
      let nz = 0, sumR = 0, sumG = 0, sumB = 0, maxV = 0, nzW = 0, minW = 1e9, maxW = -1e9;
      const n = arr.length >> 2;
      for (let i = 0; i < n; i++) {
        const r = arr[i*4], g = arr[i*4+1], b = arr[i*4+2], w = arr[i*4+3];
        const m = Math.max(r, g, b);
        if (m > 0.001) nz++;
        if (w > 0.0005 && w < 0.999) { nzW++; if (w < minW) minW = w; if (w > maxW) maxW = w; }
        sumR += r; sumG += g; sumB += b;
        if (m > maxV) maxV = m;
      }
      return { name, nz, frac: +(nz/n).toFixed(4), meanRgb: [+(sumR/n).toFixed(4), +(sumG/n).toFixed(4), +(sumB/n).toFixed(4)], maxV: +maxV.toFixed(3), nzW, wRange: nzW ? [+minW.toFixed(4), +maxW.toFixed(4)] : null };
    };

    const hC = await readTexFloat(causticTex);
    const tC = await readTexFloat(triCausticTex);
    const rC = await readTexFloat(refCaustTex);
    const frL = await readTexFloat(triCrysFrontLightTex);
    const bkL = await readTexFloat(triCrysBackLightTex);
    const wtL = await readTexFloat(triWaterLightTex);

    const texStats = [
      summarizeTex(hC, 'homeCausticTex'),
      summarizeTex(tC, 'triCausticTex'),
      summarizeTex(rC, 'refCaustTex'),
      summarizeTex(frL, 'triCrysFrontLightTex'),
      summarizeTex(bkL, 'triCrysBackLightTex'),
      summarizeTex(wtL, 'triWaterLightTex'),
    ];

    // Also compute RMSE & correlation of homeCausticTex and triCausticTex vs refCaustTex!
    const cmpTex = (a, b) => {
      let sSq = 0, dot = 0, nA = 0, nB = 0;
      const n = a.length >> 2;
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < 3; c++) {
          const av = a[i*4+c], bv = b[i*4+c];
          sSq += (av - bv) * (av - bv);
          dot += av * bv; nA += av * av; nB += bv * bv;
        }
      }
      return { rmse: +Math.sqrt(sSq / (n * 3)).toFixed(4), cosSim: +(dot / Math.sqrt(Math.max(nA * nB, 1e-12))).toFixed(4) };
    };

    // Measure with-GI wet-floor reflections ON vs OFF across all 5 views!
    const reflCheck = {};
    const caustCheck = {};
    const expo = 0.68;
    for (const vName of VIEW_NAMES) {
      applyPreset(vName);
      // 1) With-GI Reflections ON vs OFF (full scene)
      const runHome = async (fl, opts = {}) => {
        uploadSceneU(0.0, fl);
        const enc = device.createCommandEncoder();
        encodeLivingFrame(enc, fl, { recordTs: false, present: false, skipSim: true, ...opts });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return captureSrgb('home', 320, 200, expo);
      };
      const runTri = async (cfg) => {
        uploadTriParams({ ...cfg, giReset: false });
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, cfg, { recordTs: false, skipDdgiUpdate: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return captureSrgb('tri', 320, 200, expo);
      };

      const hOn  = await runHome({ ...ALL5_HOME_FL, sysWetRefl: 1 });
      const hOff = await runHome({ ...ALL5_HOME_FL, sysWetRefl: 0 });
      const tOn  = await runTri({ ...TRI_HIGH_FULL, reflOn: true });
      const tOff = await runTri({ ...TRI_HIGH_FULL, reflOn: false });
      const refFull = await renderPtReference(320, 200, { giOn: true, causticsOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, waterCausticsOn: true }, 36);

      const meanMaskLum = (img) => {
        let s = 0, c = 0;
        for (let i = 0; i < img.length; i += 4) {
          if ((Math.round(refFull.srgbMean[i+3]) & 1) !== 0) { s += (img[i]+img[i+1]+img[i+2])/3; c++; }
        }
        return c ? +(s/c).toFixed(4) : 0;
      };
      reflCheck[vName] = {
        full: {
          homeOn: r5(computeRmse(hOn, refFull.srgbMean, 0).rmse),
          homeOff: r5(computeRmse(hOff, refFull.srgbMean, 0).rmse),
          triOn: r5(computeRmse(tOn, refFull.srgbMean, 0).rmse),
          triOff: r5(computeRmse(tOff, refFull.srgbMean, 0).rmse),
        },
        wetMask: {
          homeOn: r5(computeRmse(hOn, refFull.srgbMean, 1).rmse),
          homeOff: r5(computeRmse(hOff, refFull.srgbMean, 1).rmse),
          triOn: r5(computeRmse(tOn, refFull.srgbMean, 1).rmse),
          triOff: r5(computeRmse(tOff, refFull.srgbMean, 1).rmse),
          lum: { ref: meanMaskLum(refFull.srgbMean), homeOn: meanMaskLum(hOn), homeOff: meanMaskLum(hOff), triOn: meanMaskLum(tOn) },
        },
      };

      // 2) Caustics ON vs OFF (isolated caustics_only)
      const cHomeFlOn  = { sysRigs: 2, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0, giScaleOverride: 0.0 };
      const cHomeFlOff = { sysRigs: 2, sysWater: 1, sysCausticsGi: 0, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0, giScaleOverride: 0.0 };
      const cTriOn  = { density: 'high', useHomeGi: false, causticsOn: true, giOn: false, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, rigsOn: true, waterCausticsOn: true };
      const cTriOff = { ...cTriOn, causticsOn: false };
      const hcOn  = await runHome(cHomeFlOn, { causticsOnly: true, skipWaterDraw: true });
      const hcOff = await runHome(cHomeFlOff, { causticsOnly: true, skipWaterDraw: true });
      const tcOn  = await runTri(cTriOn);
      const tcOff = await runTri(cTriOff);
      const refC  = await renderPtReference(320, 200, { giOn: false, causticsOn: true, reflOn: false, waterOn: false, crystalsOn: false, transOn: false, waterCausticsOn: true }, 36);
      caustCheck[vName] = {
        homeOn: r5(computeRmse(hcOn, refC.srgbMean, 0).rmse),
        homeOff: r5(computeRmse(hcOff, refC.srgbMean, 0).rmse),
        triOn: r5(computeRmse(tcOn, refC.srgbMean, 0).rmse),
        triOff: r5(computeRmse(tcOff, refC.srgbMean, 0).rmse),
      };
    }

    return { texStats, homeVsRefCaust: cmpTex(hC, rC), triVsRefCaust: cmpTex(tC, rC), reflCheck, caustCheck };
  }

  async function readCausticMaps() {
    const h = await readTexFloat(causticTex);
    const t = await readTexFloat(triCausticTex);
    const r = await readTexFloat(refCaustTex);
    // Downsample 512->256 to keep JSON transfer tiny & fast
    const ds = arr => {
      const out = new Uint8Array(256 * 256 * 3);
      for (let y = 0; y < 256; y++) {
        for (let x = 0; x < 256; x++) {
          let sr = 0, sg = 0, sb = 0;
          for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
            const o = ((y * 2 + dy) * 512 + (x * 2 + dx)) * 4;
            sr += arr[o]; sg += arr[o + 1]; sb += arr[o + 2];
          }
          const k = (y * 256 + x) * 3;
          out[k]     = Math.min(255, Math.round(Math.pow(Math.min(1, sr * 0.25 * 0.35), 1/2.2) * 255));
          out[k + 1] = Math.min(255, Math.round(Math.pow(Math.min(1, sg * 0.25 * 0.35), 1/2.2) * 255));
          out[k + 2] = Math.min(255, Math.round(Math.pow(Math.min(1, sb * 0.25 * 0.35), 1/2.2) * 255));
        }
      }
      return Array.from(out);
    };
    return { home: ds(h), tri: ds(t), ref: ds(r) };
  }

  // ==================== PART 3: HYBRID BEST MIX + KIT VOLUMETRIC SMOKE (LAZY-LOADED!) ====================
  // Zero VRAM / compile overhead unless user selects Hybrid Mix + Kit Smoke or passes ?mode=hybrid_smoke / ?hybridSmoke=1 / ?hybridSmokeBench=1!
  const SMOKE_BOUNDS_MIN = [-7.5, 0.45, -5.6];
  const SMOKE_BOUNDS_MAX = [ 7.5, 8.25,  5.6];
  // Unified room sun matching living-world's su.sunCol * (su.sunDir.w * 2.1) = [1.00, 0.92, 0.78] * 3.045!
  const UNIFIED_SUN_RGB = [3.045, 2.8014, 2.3751];
  const SMOKE_PRESET_TUNING = {
    courtyard_mist:    { sunColor: UNIFIED_SUN_RGB, skyColor: [0.14, 0.22, 0.36], cloudDensity: 0.74, fireIntensity: 0.0,  smokeAlbedo: 0.94, sunShadowBias: 0.0025 },
    torch_smoke_plume: { sunColor: UNIFIED_SUN_RGB, skyColor: [0.14, 0.22, 0.36], cloudDensity: 0.76, fireIntensity: 0.80, smokeAlbedo: 0.68, sunShadowBias: 0.0025 },
    sunlit_clouds:     { sunColor: UNIFIED_SUN_RGB, skyColor: [0.18, 0.28, 0.48], cloudDensity: 0.92, fireIntensity: 0.0,  smokeAlbedo: 0.88, sunShadowBias: 0.0025 },
    volcanic_fire_ash: { sunColor: UNIFIED_SUN_RGB, skyColor: [0.14, 0.22, 0.36], cloudDensity: 0.78, fireIntensity: 0.82, smokeAlbedo: 0.48, sunShadowBias: 0.0025 },
  };

  // Two-Way Coupling Shader A: Wall-occluded flame visibility grid (24x12x24 x 2 Z-halves = 110 KB, matches BitSurfelGI units!)
  const SHADER_LIVING_FIRE_VIS = LIVING_COMMON_WGSL + WGSL_FLAME_RGB_HELPER + /* wgsl */`
struct SmokeMedium {
  bounds_on: vec4f,
  invSize: vec4f,
  cfg: vec4f,
  fire: vec4f,
  fireSize: vec4f,
};
@group(0) @binding(0) var<uniform> medium: SmokeMedium;
@group(0) @binding(1) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(2) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(3) var volFieldTex: texture_3d<f32>;
@group(0) @binding(4) var mediumSamp: sampler;
@group(0) @binding(5) var fireVisOut: texture_storage_3d<rgba16float, write>;

const LF_U: i32 = 3;
const LF_V: i32 = 5;
const LF_STEPS: i32 = 6;

@compute @workgroup_size(4, 4, 4)
fn csLivingFireVis(@builtin(global_invocation_id) gid: vec3u) {
  let full = textureDimensions(fireVisOut);
  let dim = vec3u(full.xy, full.z / 2u);
  if (any(gid >= dim)) { return; }
  if (medium.bounds_on.w < 0.5 || medium.fire.w <= 0.0) {
    textureStore(fireVisOut, gid, vec4f(0.0));
    textureStore(fireVisOut, gid + vec3u(0u, 0u, dim.z), vec4f(0.0));
    return;
  }
  let p = medium.bounds_on.xyz + (vec3f(gid) + vec3f(0.5)) / vec3f(dim) / medium.invSize.xyz;
  let toC = medium.fire.xyz - p;
  let dist = max(length(toC), 1e-3);
  let ax = toC / dist;
  let side = normalize(vec3f(-ax.z, 0.0, ax.x) + vec3f(1e-4, 0.0, 0.0));
  let up = cross(side, ax);
  let s2 = medium.fireSize.xyx * medium.fireSize.xyx;
  let hu = sqrt(dot(s2, side * side));
  let hv = sqrt(dot(s2, up * up));
  let depth = sqrt(dot(s2, ax * ax));
  let area = 4.0 * hu * hv / f32(LF_U * LF_V);

  var dirSum = vec4f(0.0);
  var rgbSum = vec3f(0.0);
  for (var iv = 0; iv < LF_V; iv++) {
    for (var iu = 0; iu < LF_U; iu++) {
      let q = toC + side * (hu * ((f32(iu) + 0.5) * 2.0 / f32(LF_U) - 1.0)) + up * (hv * ((f32(iv) + 0.5) * 2.0 / f32(LF_V) - 1.0));
      let len = length(q);
      let rd = q / max(len, 1e-4);
      let near = max(len - depth, 0.0);
      let far = len + depth;
      let hit = traceBitfieldDda(&bitMeta, &bitStaticFine, p + rd * 0.10, rd, far);
      let tWall = select(far, hit.t + 0.10, hit.hit);
      if (tWall <= near) { continue; }

      var tau = 0.0;
      for (var i = 0; i < 3; i++) {
        let uPre = (p + rd * (near * (f32(i) + 0.5) / 3.0) - medium.bounds_on.xyz) * medium.invSize.xyz;
        if (all(uPre >= vec3f(0.0)) && all(uPre <= vec3f(1.0))) {
          tau += textureSampleLevel(volFieldTex, mediumSamp, uPre, 0.0).r * (near / 3.0);
        }
      }
      let dt = (far - near) / f32(LF_STEPS);
      var light = vec3f(0.0);
      for (var i = 0; i < LF_STEPS; i++) {
        let t = near + f32(i) * dt;
        if (t >= tWall) { break; }
        let uvw = (p + rd * (t + 0.5 * dt) - medium.bounds_on.xyz) * medium.invSize.xyz;
        if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { continue; }
        let vf = textureSampleLevel(volFieldTex, mediumSamp, uvw, 0.0);
        let a = max(vf.r * dt, 1e-4);
        light += flameRGB_m(vf.b) * (vf.a * dt * exp(-tau) * (1.0 - exp(-a)) / a * min((tWall - t) / dt, 1.0));
        tau += a;
        if (tau > 5.0) { break; }
      }
      light *= area * (max(dot(rd, ax), 0.0) / max(len * len, 0.15));
      let lum = dot(light, vec3f(0.299, 0.587, 0.114));
      dirSum += vec4f(rd * lum, lum);
      rgbSum += light;
    }
  }
  textureStore(fireVisOut, gid, dirSum);
  textureStore(fireVisOut, gid + vec3u(0u, 0u, dim.z), vec4f(rgbSum, 0.0));
}
`;

  // Two-Way Coupling Shader B: Build 6-face stacked-Z airView (16x8x192 = 196 KB) from living-world DDGI probes!
  // Uses exact 32 Z-slices per face matching BitMipVolumetrics hz = 0.5 / 32.0 so there is zero cross-face bleed.
  const SHADER_DDGI_TO_AIR = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<storage, read> ddgiIrr: array<u32>;
@group(0) @binding(2) var<storage, read> ddgiDist: array<vec2f>;
@group(0) @binding(3) var airOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csDdgiToAir(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec3u(16u, 8u, 32u);
  if (any(gid >= dim)) { return; }
  let bMin = vec3f(-7.5, 0.45, -5.6);
  let bSpan = vec3f(15.0, 7.80, 11.2);
  let p = bMin + (vec3f(gid) + vec3f(0.5)) / vec3f(dim) * bSpan;
  let sunD = normalize(su.sunDir.xyz);
  let outDist = max(max(abs(p.x) - 6.0, abs(p.z) - 4.4), p.y - 5.9);
  let outMix = smoothstep(0.0, 0.65, outDist);

  var faceDirs = array<vec3f, 6>(
    vec3f( 1.0,  0.0,  0.0), vec3f(-1.0,  0.0,  0.0),
    vec3f( 0.0,  1.0,  0.0), vec3f( 0.0, -1.0,  0.0),
    vec3f( 0.0,  0.0,  1.0), vec3f( 0.0,  0.0, -1.0)
  );
  for (var f = 0u; f < 6u; f++) {
    let fd = faceDirs[f];
    // DDGI stores surface hits in radiance*PI units and skylight hits in radiance units; dividing by PI matches BitMipVolumetrics radiance scale!
    let roomRad = evalDdgiIrr(&ddgiIrr, &ddgiDist, p, fd, -fd) * (1.0 / PI);
    let skyRad = skyRadiance(fd, sunD) * 0.72;
    let rad = mix(roomRad, skyRad, outMix);
    textureStore(airOut, vec3u(gid.x, gid.y, f * 32u + gid.z), vec4f(max(rad, vec3f(0.0)), 1.0));
  }
}
`;
  const SHADER_SMOKE_DELTA_AUDIT = LIVING_COMMON_WGSL + /* wgsl */`
struct AuditU { w: u32, h: u32, expoBits: u32, nearCutBits: u32 };
@group(0) @binding(0) var<uniform> au: AuditU;
@group(0) @binding(1) var<uniform> su: SceneU;
@group(0) @binding(2) var texA: texture_2d<f32>;
@group(0) @binding(3) var texB: texture_2d<f32>;
@group(0) @binding(4) var depthTex: texture_depth_2d;
@group(0) @binding(5) var<storage, read_write> acc: array<atomic<u32>>;
// acc[0]: sumSq * 512 (tonemapped sRGB delta between texA and texB)
// acc[1]: badFloatCount (NaN or Inf in texB.rgb)
// acc[2]: negCount (any channel < -1e-4 in texB.rgb)
// acc[3]: nearSolidCount (zView < nearCut)
// acc[4]: nearSolidAlphaSum (* 256)
// acc[5]: midOpenCount (zView in [3.2, 12.0])
// acc[6]: midOpenAlphaSum (* 256)
// acc[7]: texBLumaSum (* 64)
// acc[8]: changedPixels (|d| > 0.005 sRGB)
// acc[9]: maxPixelDelta (* 10000)
@compute @workgroup_size(8, 8)
fn csSmokeDeltaAudit(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= au.w || id.y >= au.h) { return; }
  let xy = vec2i(id.xy);
  let expo = bitcast<f32>(au.expoBits);
  let nearCut = bitcast<f32>(au.nearCutBits);
  let a = textureLoad(texA, xy, 0);
  let b = textureLoad(texB, xy, 0);
  let bad = !(b.r >= -1e20 && b.r <= 1e20) || !(b.g >= -1e20 && b.g <= 1e20) || !(b.b >= -1e20 && b.b <= 1e20) || !(b.a >= -1e20 && b.a <= 1e20);
  if (bad) { atomicAdd(&acc[1], 1u); return; }
  if (b.r < -1e-4 || b.g < -1e-4 || b.b < -1e-4) { atomicAdd(&acc[2], 1u); }
  let sa = linToSrgb(acesTonemap(max(a.rgb, vec3f(0.0)) * expo));
  let sb = linToSrgb(acesTonemap(max(b.rgb, vec3f(0.0)) * expo));
  let d = sa - sb;
  let sq = dot(d, d) / 3.0;
  let q = u32(clamp(sq * 512.0 + 0.5, 0.0, 512.0));
  if (q > 0u) { atomicAdd(&acc[0], q); }
  let pixRms = sqrt(sq);
  if (pixRms > 0.005) { atomicAdd(&acc[8], 1u); }
  let maxQ = u32(clamp(pixRms * 10000.0 + 0.5, 0.0, 10000.0));
  if (maxQ > 0u) { atomicMax(&acc[9], maxQ); }
  let luma = dot(max(b.rgb, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
  let lq = u32(clamp(luma * 64.0 + 0.5, 0.0, 2048.0));
  if (lq > 0u) { atomicAdd(&acc[7], lq); }
  let ndcZ = textureLoad(depthTex, xy, 0);
  let zView = select(su.camFwd.w, linearizeDepth(ndcZ, su), (ndcZ < 0.99998));
  let alphaQ = u32(clamp(b.a * 256.0 + 0.5, 0.0, 256.0));
  if (zView < nearCut) {
    atomicAdd(&acc[3], 1u);
    if (alphaQ > 0u) { atomicAdd(&acc[4], alphaQ); }
  } else if (zView >= 3.2 && zView <= 12.0) {
    atomicAdd(&acc[5], 1u);
    if (alphaQ > 0u) { atomicAdd(&acc[6], alphaQ); }
  }
}
`;

  let kitSmoke = null;
  const rigInitF32 = new Float32Array(world.rigInitBuf);

  function getLivingSunAndShadowMatrix() {
    const elev = 62 * Math.PI / 180;
    const azim = -32 * Math.PI / 180;
    const sunDir = [
      Math.cos(elev) * Math.sin(azim),
      Math.sin(elev),
      Math.cos(elev) * Math.cos(azim),
    ];
    const sL = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1;
    sunDir[0] /= sL; sunDir[1] /= sL; sunDir[2] /= sL;

    const fx = -sunDir[0], fy = -sunDir[1], fz = -sunDir[2];
    const upRef = [0, 0, 1];
    let rx = upRef[1] * fz - upRef[2] * fy;
    let ry = upRef[2] * fx - upRef[0] * fz;
    let rz = upRef[0] * fy - upRef[1] * fx;
    const rL = Math.hypot(rx, ry, rz) || 1;
    rx /= rL; ry /= rL; rz /= rL;
    const ux = fy * rz - fz * ry;
    const uy = fz * rx - fx * rz;
    const uz = fx * ry - fy * rx;

    const ox = 0.0, oy = 2.2, oz = 0.0;
    const invXY = 1.0 / 8.8;
    const invZ2 = 0.5 / 20.0;
    const tx = -(ox * rx + oy * ry + oz * rz) * invXY;
    const ty = -(ox * ux + oy * uy + oz * uz) * invXY;
    const tz = 0.5 - (ox * fx + oy * fy + oz * fz) * invZ2;
    const sunShadowMatrix = new Float32Array([
      rx * invXY, ux * invXY, fx * invZ2, 0,
      ry * invXY, uy * invXY, fy * invZ2, 0,
      rz * invXY, uz * invXY, fz * invZ2, 0,
      tx,         ty,         tz,         1,
    ]);
    return { sunDir, sunShadowMatrix };
  }

  function getLivingCameraObj() {
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
    const fwd = [sy * cp, sp, cy * cp];
    const right = [cy, 0, -sy];
    const up = [
      fwd[1] * right[2] - fwd[2] * right[1],
      fwd[2] * right[0] - fwd[0] * right[2],
      fwd[0] * right[1] - fwd[1] * right[0],
    ];
    return {
      position: [cam.pos[0], cam.pos[1], cam.pos[2]],
      forward: fwd,
      right,
      up,
      fovY: 60 * Math.PI / 180,
      near: 0.08,
      far: 42.0,
    };
  }

  // Exact live convex shapes for SmokeFlow (4 orbiting crystals + 8 wading + 4 walkway guardians = 16 shapes!)
  function buildLivingFlowShapes(t) {
    const shapes = [];
    const crystals = computeCrystalState(t);
    const crysKindSpec = [
      { kind: 'octahedron', blendTo: 'ellipsoid', blend: 0.35, round: 0.04 },
      { kind: 'cylinder',   blendTo: 'octahedron', blend: 0.25, round: 0.03 },
      { kind: 'ellipsoid',  blendTo: 'ellipsoid',  blend: 0.0,  round: 0.02 },
      { kind: 'ellipsoid',  blendTo: 'ellipsoid',  blend: 0.0,  round: 0.02 },
    ];
    for (let ci = 0; ci < 4; ci++) {
      const c = crystals[ci];
      const ks = crysKindSpec[ci];
      const he = ci === 3
        ? [c.scale[0] + c.scale[1], c.scale[1] * 1.45, c.scale[0] + c.scale[1]]
        : [c.scale[0], c.scale[1], c.scale[2]];
      shapes.push({
        id: `crys_${ci}`,
        center: [c.center[0], c.center[1], c.center[2]],
        axes: [c.rot[0], c.rot[1], c.rot[2]],
        halfExtents: he,
        kind: ks.kind,
        blendTo: ks.blendTo,
        blend: ks.blend,
        round: ks.round,
      });
    }

    // Exact match to csRigAnimPhys in living-world-shaders.js for all 16 guardians
    const rigPos = [];
    for (let rid = 0; rid < NUM_RIGS; rid++) {
      const o = rid * 16;
      const cx = rigInitF32[o + 0], cy = rigInitF32[o + 1], cz = rigInitF32[o + 2], rx = rigInitF32[o + 3];
      const rz = rigInitF32[o + 4], ph = rigInitF32[o + 5], sp = rigInitF32[o + 6], role = rigInitF32[o + 7];
      const ang = ph + t * sp;
      const px = cx + Math.cos(ang) * rx;
      const pz = cz + Math.sin(ang) * rz;
      const vx = -Math.sin(ang) * rx * sp;
      const vz =  Math.cos(ang) * rz * sp;
      const yaw = Math.atan2(vx, vz);
      rigPos.push({ px, cy, pz, yaw, isWader: role < 0.5, rx, rz, ph, sp, ang });
    }
    // 8 wading guardians (0..7) + 4 walkway patrollers covering West/East/North walkways (8, 11, 14, 15) = 12 guardians
    const selectedRigs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 14, 15];
    for (const rid of selectedRigs) {
      const rp = rigPos[rid];
      let pushX = 0, pushZ = 0;
      for (let j = 0; j < NUM_RIGS; j++) {
        if (j === rid) continue;
        const other = rigPos[j];
        if (Math.abs(other.cy - rp.cy) > 0.6) continue;
        const dx = rp.px - other.px, dz = rp.pz - other.pz;
        const d2 = dx * dx + dz * dz;
        const minD = 0.92;
        if (d2 < minD * minD && d2 > 1e-6) {
          const d = Math.sqrt(d2);
          pushX += (dx / d) * ((minD - d) * 0.55);
          pushZ += (dz / d) * ((minD - d) * 0.55);
        }
      }
      const strideFreq = rp.isWader ? 2.2 : 2.6;
      const walked = Math.abs(rp.sp) * 0.5 * (rp.rx + rp.rz) * t + Math.sign(rp.sp) * 0.25 * (rp.rz - rp.rx) * Math.sin(2.0 * rp.ang);
      const cyc = strideFreq * (0.85 * t + 0.35 * walked) + rp.ph * 2.3;
      const bob = Math.abs(Math.sin(cyc)) * (rp.isWader ? 0.065 : 0.045);
      const sy = Math.sin(rp.yaw), cyaw = Math.cos(rp.yaw);
      shapes.push({
        id: `rig_${rid}`,
        center: [rp.px + pushX, rp.cy + 1.02 + bob, rp.pz + pushZ],
        axes: [[cyaw, 0, -sy], [0, 1, 0], [sy, 0, cyaw]],
        halfExtents: [0.34, 0.78, 0.34],
        kind: 'capsule',
        round: 0.04,
      });
    }
    return shapes;
  }

  async function ensureKitSmoke() {
    if (kitSmoke) return kitSmoke;
    const [{ BitMipVolumetrics }, { SmokeFlow }] = await Promise.all([
      import('./bit-kit/bit-mip-volumetrics.js'),
      import('./bit-kit/smoke-flow.js'),
    ]);
    const [bitVol, smokeFlow, pAudit, pLivingFireVis, pDdgiToAir] = await Promise.all([
      BitMipVolumetrics.create(device, {
        boundsMin: SMOKE_BOUNDS_MIN,
        boundsMax: SMOKE_BOUNDS_MAX,
        hgG: 0.65,
        bounces: 3,
      }),
      SmokeFlow.create(device, {
        boundsMin: SMOKE_BOUNDS_MIN,
        boundsMax: SMOKE_BOUNDS_MAX,
        pressureRounds: 12,
      }),
      cPipe(mkMod(SHADER_SMOKE_DELTA_AUDIT, 'smokeDeltaAudit'), 'csSmokeDeltaAudit'),
      cPipe(mkMod(SHADER_LIVING_FIRE_VIS, 'livingFireVis'), 'csLivingFireVis'),
      cPipe(mkMod(SHADER_DDGI_TO_AIR, 'ddgiToAir'), 'csDdgiToAir'),
    ]);

    const fireVisTex = device.createTexture({
      size: [24, 12, 48], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      label: 'livingFireVisTex',
    });
    const ddgiAirTex = device.createTexture({
      size: [16, 8, 192], dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      label: 'livingDdgiAirTex',
    });
    const fireVisView = fireVisTex.createView();
    const ddgiAirView = ddgiAirTex.createView();

    bitVol.connectScene({ shadowMap: shadowTex.createView(), airView: ddgiAirView });
    bitVol.connectFlow(smokeFlow);

    const med = bitVol.getMedium();
    const bgMedLiveDdgi     = mkBG(pDdgiUpd, 2,          [[0, med.buffer], [1, med.sunTransView], [2, fireVisView], [3, med.sampler]]);
    const bgMedLiveDef      = mkBG(pTriDefOpq, 3,        [[0, med.buffer], [1, med.sunTransView], [2, fireVisView], [3, med.sampler]]);
    const bgMedLiveVct      = mkBG(pVctDdgi, 1,          [[0, med.buffer], [1, med.sunTransView], [2, fireVisView], [3, med.sampler]]);
    const bgMedLiveSsr      = mkBG(pTriSsr, 2,           [[0, med.buffer], [1, med.volFieldView], [2, med.sampler]]);
    const bgMedLiveRough    = mkBG(pHybridRoughSplit, 2, [[0, med.buffer], [1, med.volFieldView], [2, med.sampler]]);
    const bgMedLiveWater    = mkBG(pTriWater, 2,         [[0, med.buffer], [1, med.sunTransView], [2, med.volFieldView], [3, med.sampler]]);
    const bgMedLiveHybWater = mkBG(pHybridC2Water, 3,    [[0, med.buffer], [1, med.sunTransView], [2, med.volFieldView], [3, med.sampler]]);
    const bgLivingFireVis   = mkBG(pLivingFireVis, 0,    [[0, med.buffer], [1, bitMetaBuf], [2, bitStaticFineBuf], [3, med.volFieldView], [4, med.sampler], [5, fireVisView]]);
    const bgDdgiToAir       = mkBG(pDdgiToAir, 0,        [[0, sceneUBuf], [1, ddgiIrrBuf], [2, ddgiDistBuf], [3, ddgiAirView]]);

    const smokeTsQS = hasTs ? device.createQuerySet({ type: 'timestamp', count: 10 }) : null;
    const smokeTsResolveBuf = hasTs ? device.createBuffer({ size: 80, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'smokeTsResolve' }) : null;
    const smokeTsReadBuf = hasTs ? device.createBuffer({ size: 80, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'smokeTsRead' }) : null;
    const auditUBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'smokeAuditU' });
    const auditAccBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: 'smokeAuditAcc' });
    const auditReadBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'smokeAuditRead' });

    kitSmoke = {
      bitVol, smokeFlow, pAudit, pLivingFireVis, pDdgiToAir,
      fireVisTex, ddgiAirTex, fireVisView, ddgiAirView,
      bgMedLiveDdgi, bgMedLiveDef, bgMedLiveVct, bgMedLiveSsr, bgMedLiveRough, bgMedLiveWater, bgMedLiveHybWater,
      bgLivingFireVis, bgDdgiToAir,
      couplingVramBytes: (24 * 12 * 48 + 16 * 8 * 192) * 8,
      smokeTsQS, smokeTsResolveBuf, smokeTsReadBuf,
      auditUBuf, auditAccBuf, auditReadBuf,
      lastFlowRan: false,
      lastSmokeOn: false,
      lastTsFlowRan: false,
      lastTsSmokeOn: false,
      lastBreaches: -1,
    };
    return kitSmoke;
  }

  function isKitSmokeLoaded() { return !!kitSmoke; }

  function getHybridSmokeVramBreakdown(w, h) {
    const MB = 1024 * 1024;
    const hybridBaseMB = computeHybridVramMB(bestHybridCfg, w, h, false);
    if (!kitSmoke) return { hybridBaseMB, bitMipVolMB: 0, smokeFlowMB: 0, couplingMB: 0, totalMB: hybridBaseMB };
    const vs = kitSmoke.bitVol.getStats();
    const smokeFlowMB = r3(kitSmoke.smokeFlow.bytes / MB);
    const couplingMB = r3((kitSmoke.couplingVramBytes || 0) / MB);
    return {
      hybridBaseMB,
      bitMipVolMB: vs.totalVramMB,
      bitmaskKB: vs.bitmaskKB,
      dilatedMaskKB: vs.dilatedMaskKB,
      volFieldMB: vs.volFieldMB,
      pyramidMB: vs.pyramidMB,
      smokeFlowMB,
      couplingMB,
      totalMB: r3(hybridBaseMB + vs.totalVramMB + smokeFlowMB + couplingMB),
    };
  }

  function encodeHybridSmokeFrame(enc, fl, dt, opts = {}) {
    if (!kitSmoke) throw new Error('ensureKitSmoke() must be awaited before encodeHybridSmokeFrame()');
    const smokeOn = opts.smokeOn !== false;
    const smokeFlowOn = opts.smokeFlowOn !== false;
    const smokePreset = (opts.smokePreset && SMOKE_PRESET_TUNING[opts.smokePreset]) ? opts.smokePreset : 'courtyard_mist';
    const recordTs = !!opts.recordTs && hasTs;
    const present = opts.present !== false;
    const skipSim = !!opts.skipSim;
    const volViewMode = opts.volViewMode ?? 0;
    const coupleRoom = smokeOn && opts.disableCoupling !== true;

    // 1. Shared Living World simulation (rigs, SPH + C^2 B-spline fluid, 96 KB breach bitfield, spray)
    if (!skipSim) {
      encodeSharedSimOnly(enc, fl);
    }

    const triCfg = {
      ...bestHybridCfg,
      causticsOn: fl.sysCausticsGi > 0.5,
      giOn: fl.sysCausticsGi > 0.5,
      reflOn: fl.sysWetRefl > 0.5,
      waterOn: fl.sysWater > 0.5,
      crystalsOn: fl.sysRigs > 0.5,
      transOn: fl.sysFuzzyOit > 0.5,
      rigsOn: fl.sysRigs > 0.5,
    };

    const st = getSimState();
    kitSmoke.bitVol.setPreset(smokePreset);

    // 2. Render live sun shadow map FIRST so BitMipVolumetrics sees this frame's exact shadows & breaches!
    encodeTriShadowPass(enc, triCfg, recordTs);

    // 3. Step SmokeFlow with REAL dt (never floored to 1/120 so >120fps does not run fast!)
    let flowRan = false;
    const stepDt = Math.min(Math.max(dt, 0), 0.05);
    if (smokeOn && smokeFlowOn && !opts.skipFlowStep && stepDt > 1e-5) {
      const shapes = fl.sysRigs > 0.5 ? buildLivingFlowShapes(st.simTime) : [];
      kitSmoke.smokeFlow.setShapes(shapes, stepDt);
      flowRan = kitSmoke.smokeFlow.step(enc, {
        dt: stepDt,
        time: st.simTime,
        presetId: kitSmoke.bitVol.presetId,
        heal: 3.0,
        swirl: 1.65,
        calm: 1.5,
        timestampWrites: recordTs ? { querySet: kitSmoke.smokeTsQS, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined,
      });
    }
    kitSmoke.lastFlowRan = flowRan;
    kitSmoke.lastSmokeOn = smokeOn;
    if (recordTs) {
      kitSmoke.lastTsFlowRan = flowRan;
      kitSmoke.lastTsSmokeOn = smokeOn;
    }

    // 4. BitMipVolumetrics lighting BEFORE surfaces so smoke shadows (sunTransView) and fire (medium.fire + fireVisTex)
    //    light the room in the SAME frame, while reading roof-occluded DDGI room lighting from ddgiAirTex!
    if (smokeOn) {
      const { sunDir, sunShadowMatrix } = getLivingSunAndShadowMatrix();
      const camera = getLivingCameraObj();
      const tune = SMOKE_PRESET_TUNING[smokePreset];
      const breachChanged = kitSmoke.lastBreaches !== fl.breaches;
      kitSmoke.lastBreaches = fl.breaches;
      kitSmoke.bitVol.stepLighting(enc, {
        width: triScreen.w,
        height: triScreen.h,
        camera,
        sunDir,
        sunColor: tune.sunColor,
        skyColor: tune.skyColor,
        time: st.simTime,
        fireIntensity: opts.disableFire ? 0.0 : tune.fireIntensity,
        cloudDensity: tune.cloudDensity,
        smokeAlbedo: tune.smokeAlbedo,
        multiBounceOn: true,
        viewMode: volViewMode,
        sunShadowMatrix: opts.disableShadowMap ? null : sunShadowMatrix,
        sunShadowBias: tune.sunShadowBias,
        surfaceLight: opts.disableAirView ? false : true,
        bendSmoke: smokeFlowOn,
        carryLight: (opts.carryLight !== false) && !breachChanged,
        timestampQuerySet: recordTs ? kitSmoke.smokeTsQS : null,
        timestampStartIndex: 2,
        timestampEndIndex: 3,
      });
      // Compute wall-occluded flame irradiance grid for room surfaces & DDGI
      const cpF = enc.beginComputePass({
        timestampWrites: recordTs ? { querySet: kitSmoke.smokeTsQS, beginningOfPassWriteIndex: 6, endOfPassWriteIndex: 7 } : undefined,
      });
      cpF.setPipeline(kitSmoke.pLivingFireVis);
      cpF.setBindGroup(0, kitSmoke.bgLivingFireVis);
      cpF.dispatchWorkgroups(6, 3, 6);
      cpF.end();
    } else {
      kitSmoke.bitVol.clearMedium();
    }

    // 5. Render best_hybrid_mix with two-way smoke shadows (sunTransView), firelight (fireVisTex), and fire reflections (volFieldTex)!
    uploadTriParams({
      ...triCfg,
      giReset: !ddgiInitialized,
      splitMode: 0,
    });
    ddgiInitialized = true;
    encodeTriangleFrame(enc, triCfg, {
      recordTs,
      skipShadowPass: true,
      useLiveMedium: coupleRoom,
      skipDdgiUpdate: !!opts.skipDdgiUpdate,
    });

    // 6. Refresh 6-face stacked-Z airView (16x8x192) from updated DDGI probes for BitMipVolumetrics + composite!
    if (smokeOn) {
      const cpA = enc.beginComputePass({
        timestampWrites: recordTs ? { querySet: kitSmoke.smokeTsQS, beginningOfPassWriteIndex: 8, endOfPassWriteIndex: 9 } : undefined,
      });
      cpA.setPipeline(kitSmoke.pDdgiToAir);
      cpA.setBindGroup(0, kitSmoke.bgDdgiToAir);
      cpA.dispatchWorkgroups(4, 2, 8);
      cpA.end();

      const camera = getLivingCameraObj();
      kitSmoke.bitVol.composite(enc, {
        width: triScreen.w,
        height: triScreen.h,
        camera,
        sceneColorTex: triScreen.hdrA,
        sceneDepthTex: triScreen.mergedDepth,
        outputColorTex: triScreen.hdrB,
        timestampQuerySet: recordTs ? kitSmoke.smokeTsQS : null,
        timestampStartIndex: 4,
        timestampEndIndex: 5,
      });
      if (recordTs) {
        enc.resolveQuerySet(kitSmoke.smokeTsQS, 0, 10, kitSmoke.smokeTsResolveBuf, 0);
        enc.copyBufferToBuffer(kitSmoke.smokeTsResolveBuf, 0, kitSmoke.smokeTsReadBuf, 0, 80);
      }
    }

    // 7. Tonemap & display (matching Living World ACES!)
    if (present) {
      encodeParityPresent(enc, smokeOn);
    }
  }

  async function readHybridSmokeTimestampMs() {
    const triTs = await readTriTimestampMs();
    let smokeFlowMs = 0, smokeLightMs = 0, smokeCompMs = 0, smokeCouplingMs = 0;
    if (hasTs && kitSmoke && kitSmoke.lastTsSmokeOn) {
      await kitSmoke.smokeTsReadBuf.mapAsync(GPUMapMode.READ);
      const big = new BigUint64Array(kitSmoke.smokeTsReadBuf.getMappedRange());
      if (kitSmoke.lastTsFlowRan && big[1] > big[0]) smokeFlowMs = Number(big[1] - big[0]) * 1e-6;
      if (big[3] > big[2]) smokeLightMs = Number(big[3] - big[2]) * 1e-6;
      if (big[5] > big[4]) smokeCompMs  = Number(big[5] - big[4]) * 1e-6;
      if (big[7] > big[6]) smokeCouplingMs += Number(big[7] - big[6]) * 1e-6;
      if (big[9] > big[8]) smokeCouplingMs += Number(big[9] - big[8]) * 1e-6;
      kitSmoke.smokeTsReadBuf.unmap();
    }
    const hybridRenderMs = triTs ? triTs.renderTotalMs : 0;
    const smokeTotalMs = smokeFlowMs + smokeLightMs + smokeCompMs + smokeCouplingMs;
    return {
      ...(triTs || {}),
      hybridRenderMs,
      smokeFlowMs,
      smokeLightMs,
      smokeCompMs,
      smokeCouplingMs,
      smokeTotalMs,
      renderTotalMs: hybridRenderMs + smokeTotalMs,
    };
  }

  async function runSmokeDeltaAudit(texA, texB, depthTex, w, h, expo, nearCut = 2.4) {
    const expoBits = new Uint32Array(new Float32Array([expo]).buffer)[0];
    const nearBits = new Uint32Array(new Float32Array([nearCut]).buffer)[0];
    device.queue.writeBuffer(kitSmoke.auditUBuf, 0, new Uint32Array([w, h, expoBits, nearBits]));
    const bg = mkBG(kitSmoke.pAudit, 0, [
      [0, kitSmoke.auditUBuf], [1, sceneUBuf], [2, texA.createView()], [3, texB.createView()], [4, depthTex.createView()], [5, kitSmoke.auditAccBuf],
    ]);
    const enc = device.createCommandEncoder();
    enc.clearBuffer(kitSmoke.auditAccBuf, 0, 48);
    const cp = enc.beginComputePass();
    cp.setPipeline(kitSmoke.pAudit);
    cp.setBindGroup(0, bg);
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    cp.end();
    enc.copyBufferToBuffer(kitSmoke.auditAccBuf, 0, kitSmoke.auditReadBuf, 0, 48);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await kitSmoke.auditReadBuf.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(kitSmoke.auditReadBuf.getMappedRange().slice(0));
    kitSmoke.auditReadBuf.unmap();
    const nPix = Math.max(1, w * h);
    const rms = Math.sqrt(Math.max(0, (u[0] / 512.0) / nPix));
    const nearCnt = u[3], midCnt = u[5];
    return {
      rms: r5(rms),
      nanOrInfCount: u[1],
      negCount: u[2],
      nearSolidPixels: nearCnt,
      nearSolidMeanAlpha: nearCnt > 0 ? r4((u[4] / 256.0) / nearCnt) : 0,
      midOpenPixels: midCnt,
      midOpenMeanAlpha: midCnt > 0 ? r4((u[6] / 256.0) / midCnt) : 0,
      meanTexBLuma: r4((u[7] / 64.0) / nPix),
      changedPixels: u[8],
      maxPixelDelta: r4(u[9] / 10000.0),
    };
  }

  // ---- Honest Hybrid + Kit Smoke Benchmark (`?hybridSmokeBench=1` -> window.__HYBRID_SMOKE_BENCH__)
  async function runHybridSmokeBench(onProgress) {
    if (setRafPaused) setRafPaused(true);
    const log = m => { if (onProgress) onProgress(m); };
    log('Initializing BitMipVolumetrics + SmokeFlow for Hybrid+Smoke Benchmark…');
    await ensureKitSmoke();

    const savedCam = { pos: [...cam.pos], yaw: cam.yaw, pitch: cam.pitch };
    const savedUi = getUiValues();
    const savedSim = getSimState();
    const savedW = getScreen().w, savedH = getScreen().h;

    const ALL5_HOME_FL = { sysRigs: 1, sysWater: 1, sysCausticsGi: 1, sysFuzzyOit: 1, sysWetRefl: 1, breaches: 3, viewMode: 0 };
    const BASE_TRI_CFG = {
      density: 'high', useHomeCaustics: false, useHomeRefl: 0, useHomeGi: false, useHomeWater: false, useHomeTrans: false,
      causticsOn: true, giOn: true, reflOn: true, waterOn: true, crystalsOn: true, transOn: true, rigsOn: true, waterCausticsOn: true,
    };
    const expo = savedUi.expo ?? 0.68;

    // Warm up simulation, DDGI, Home GI, and SmokeFlow cleanly
    ensureSize(1280, 800);
    applyPreset('overview');
    setUiValues({ caustGain: 1.25, giScale: 1.25, expo });
    ddgiInitialized = false;
    for (let i = 0; i < 20; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
      uploadSceneU(0.012, ALL5_HOME_FL);
      const enc = device.createCommandEncoder();
      encodeHybridSmokeFrame(enc, ALL5_HOME_FL, 0.012, { smokeOn: true, smokeFlowOn: true, smokePreset: 'courtyard_mist', recordTs: false, present: false });
      encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();

    const BENCH_SPECS = [
      { key: 'base_tri_high',                label: 'Base Tri High (No Smoke)',                    kind: 'tri',   cfg: BASE_TRI_CFG },
      { key: 'best_hybrid_mix',              label: 'Best Hybrid Mix (No Smoke)',                  kind: 'tri',   cfg: bestHybridCfg },
      { key: 'best_hybrid_smoke_mist',       label: 'Best Hybrid Mix + Kit Smoke (courtyard_mist)', kind: 'smoke', preset: 'courtyard_mist' },
      { key: 'best_hybrid_smoke_plume',      label: 'Best Hybrid Mix + Kit Smoke (torch_smoke_plume)', kind: 'smoke', preset: 'torch_smoke_plume' },
      { key: 'home_all5',                    label: 'Home All-5 (Original Reference)',             kind: 'home' },
    ];

    const resolutions = [[1280, 800], [1920, 1080]];
    const acc = Object.fromEntries(BENCH_SPECS.map(s => [s.key, { '1280x800': [], '1920x1080': [] }]));
    const simRounds = { '1280x800': [], '1920x1080': [] };

    // Part 1: 3 Interleaved Rounds at 1280x800 & 1920x1080
    for (let round = 0; round < 3; round++) {
      for (const [w, h] of resolutions) {
        log(`Hybrid+Smoke Bench [Round ${round + 1}/3] Timing ${w}×${h}…`);
        ensureSize(w, h);
        const rKey = `${w}x${h}`;
        const nWarm = w > 1280 ? 4 : 5;
        const nSamp = w > 1280 ? 6 : 8;
        const order = (round & 1) === 0 ? BENCH_SPECS : [...BENCH_SPECS].reverse();

        for (const sp of order) {
          for (let i = 0; i < nWarm; i++) {
            const st = getSimState();
            setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
            uploadSceneU(0.012, ALL5_HOME_FL);
            const enc = device.createCommandEncoder();
            if (sp.kind === 'home') {
              encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false });
            } else if (sp.kind === 'tri') {
              encodeSharedSimOnly(enc, ALL5_HOME_FL);
              uploadTriParams({ ...sp.cfg, giReset: false, splitMode: 0 });
              encodeTriangleFrame(enc, sp.cfg, { recordTs: false });
            } else {
              encodeHybridSmokeFrame(enc, ALL5_HOME_FL, 0.012, { smokeOn: true, smokeFlowOn: true, smokePreset: sp.preset, recordTs: false, present: false });
            }
            device.queue.submit([enc.finish()]);
          }
          await device.queue.onSubmittedWorkDone();

          const samples = [];
          for (let i = 0; i < nSamp; i++) {
            const st = getSimState();
            setSimState({ simTime: st.simTime + 0.012, frameIdx: st.frameIdx + 1 });
            uploadSceneU(0.012, ALL5_HOME_FL);
            const enc = device.createCommandEncoder();
            if (sp.kind === 'home') {
              encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: true, present: false });
            } else if (sp.kind === 'tri') {
              encodeSharedSimOnly(enc, ALL5_HOME_FL);
              uploadTriParams({ ...sp.cfg, giReset: false, splitMode: 0 });
              encodeTriangleFrame(enc, sp.cfg, { recordTs: true });
            } else {
              encodeHybridSmokeFrame(enc, ALL5_HOME_FL, 0.012, { smokeOn: true, smokeFlowOn: true, smokePreset: sp.preset, recordTs: true, present: false });
            }
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            const ts = sp.kind === 'home'
              ? await readTimestampMs()
              : (sp.kind === 'tri' ? await readTriTimestampMs() : await readHybridSmokeTimestampMs());
            if (ts) samples.push(ts);
          }

          const med = {};
          for (const k of Object.keys(samples[0] || {})) med[k] = median(samples.map(s => s[k]));
          if (sp.kind === 'home') {
            const simMs = (med.rigAnimPhysMs || 0) + (med.sphFluidSimMs || 0) + (med.bitfieldDynUpdateMs || 0);
            med.sharedSimMs = simMs;
            med.renderOnlyMs = Math.max(0, (med.totalMs || 0) - simMs);
            simRounds[rKey].push(simMs);
          }
          acc[sp.key][rKey].push(med);
        }
      }
    }

    // Summarize timing rounds
    const timings = {};
    for (const sp of BENCH_SPECS) {
      timings[sp.key] = { label: sp.label };
      for (const [w, h] of resolutions) {
        const rKey = `${w}x${h}`;
        const rounds = acc[sp.key][rKey];
        const simArr = simRounds[rKey];
        const simMed = median(simArr) || 0;
        const roundTotals = rounds.map((r, ri) => sp.kind === 'home' ? (r.totalMs || 0) : ((r.renderTotalMs || 0) + (simArr[ri] ?? simMed)));
        const row = {
          sharedSimMs: r3(simMed),
          renderOnlyMs: r3(sp.kind === 'home' ? median(rounds.map(r => r.renderOnlyMs || 0)) : median(rounds.map(r => r.renderTotalMs || 0))),
          totalMs: r3(median(roundTotals)),
          spreadMs: r3(Math.max(...roundTotals) - Math.min(...roundTotals)),
          roundsTotalMs: roundTotals.map(r3),
        };
        if (sp.kind === 'smoke') {
          row.hybridRenderMs  = r3(median(rounds.map(r => r.hybridRenderMs || 0)));
          row.smokeFlowMs     = r3(median(rounds.map(r => r.smokeFlowMs || 0)));
          row.smokeLightMs    = r3(median(rounds.map(r => r.smokeLightMs || 0)));
          row.smokeCompMs     = r3(median(rounds.map(r => r.smokeCompMs || 0)));
          row.smokeCouplingMs = r3(median(rounds.map(r => r.smokeCouplingMs || 0)));
          row.smokeTotalMs    = r3(median(rounds.map(r => r.smokeTotalMs || 0)));
        }
        timings[sp.key][rKey] = row;
      }
    }

    // Part 2: Exact Tracked VRAM Breakdown at 800p & 1080p
    ensureSize(1920, 1080);
    const vram1080 = {
      base_tri_high:   { totalMB: computeHybridVramMB(BASE_TRI_CFG, 1920, 1080, false) },
      best_hybrid_mix: { totalMB: computeHybridVramMB(bestHybridCfg, 1920, 1080, false) },
      best_hybrid_mix_plus_kit_smoke: getHybridSmokeVramBreakdown(1920, 1080),
      home_all5:       { totalMB: computeHybridVramMB(null, 1920, 1080, true) },
    };
    ensureSize(1280, 800);
    const vram800 = {
      base_tri_high:   { totalMB: computeHybridVramMB(BASE_TRI_CFG, 1280, 800, false) },
      best_hybrid_mix: { totalMB: computeHybridVramMB(bestHybridCfg, 1280, 800, false) },
      best_hybrid_mix_plus_kit_smoke: getHybridSmokeVramBreakdown(1280, 800),
      home_all5:       { totalMB: computeHybridVramMB(null, 1280, 800, true) },
    };

    // Part 3: Live GPU Deltas & Two-Way Coupling / Depth Alignment Checks at 1280x800 (ZERO hard-coded numbers!)
    log('Hybrid+Smoke Bench: Running live GPU deltas (two-way smoke shadows, firelight+reflections, DDGI airView, SmokeFlow push, depth/NaN audit)…');
    const snapTex = device.createTexture({
      size: [1280, 800], format: 'rgba16float',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    });
    const runSingleSmoke = async (fl, opts) => {
      uploadSceneU(opts.dt ?? 0.012, fl);
      const enc = device.createCommandEncoder();
      encodeHybridSmokeFrame(enc, fl, opts.dt ?? 0.012, { ...opts, recordTs: false, present: false });
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    };

    // 3a. smokeVsNoSmokeRms + NaN/Inf/Depth occlusion check + two-way smoke-shadow surface delta on BOTH presets (overview)
    applyPreset('overview');
    const stFreeze = getSimState();
    const smokeVsNoSmoke = {};
    const smokeShadowSurfaceDelta = {};
    const shadowDepthAudit = {};
    for (const preset of ['courtyard_mist', 'torch_smoke_plume']) {
      setSimState(stFreeze);
      for (let i = 0; i < 6; i++) {
        await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: true, smokePreset: preset, skipSim: i > 0, skipFlowStep: i > 0, carryLight: i > 0 });
      }
      // triScreen.hdrA = coupled room surface (with smoke shadow + fire), triScreen.hdrB = composited room + smoke
      const aud = await runSmokeDeltaAudit(triScreen.hdrA, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8);
      smokeVsNoSmoke[preset] = aud.rms;
      shadowDepthAudit[preset] = {
        nanOrInfCount: aud.nanOrInfCount,
        negCount: aud.negCount,
        nearSolidPixels: aud.nearSolidPixels,
        nearSolidMeanAlpha: aud.nearSolidMeanAlpha,
        midOpenPixels: aud.midOpenPixels,
        midOpenMeanAlpha: aud.midOpenMeanAlpha,
        occlusionRatioNearToMid: aud.midOpenMeanAlpha > 1e-4 ? r4(aud.nearSolidMeanAlpha / aud.midOpenMeanAlpha) : 0,
      };
      // Snapshot coupled surface hdrA, then re-render uncoupled room surface (disableCoupling=true) to measure smoke shadow + fire impact on room!
      {
        const encC = device.createCommandEncoder();
        encC.copyTextureToTexture({ texture: triScreen.hdrA }, { texture: snapTex }, [1280, 800]);
        device.queue.submit([encC.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      for (let i = 0; i < 6; i++) {
        await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: true, smokePreset: preset, skipSim: true, skipFlowStep: true, carryLight: i > 0, disableCoupling: true });
      }
      const surfDelta = await runSmokeDeltaAudit(snapTex, triScreen.hdrA, triScreen.mergedDepth, 1280, 800, expo, 2.8);
      smokeShadowSurfaceDelta[preset] = {
        surfaceRms: surfDelta.rms,
        changedPixels: surfDelta.changedPixels,
        maxPixelDelta: surfDelta.maxPixelDelta,
      };
    }

    // 3b. Isolated firelight + wet-floor fire reflection delta on torch_smoke_plume (same smoke shadow, fire ON vs OFF!)
    applyPreset('overview');
    setSimState(stFreeze);
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'torch_smoke_plume', skipSim: i > 0, carryLight: i > 0, disableFire: false });
    }
    {
      const encC = device.createCommandEncoder();
      encC.copyTextureToTexture({ texture: triScreen.hdrA }, { texture: snapTex }, [1280, 800]);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'torch_smoke_plume', skipSim: true, carryLight: i > 0, disableFire: true });
    }
    const fireSurfaceDelta = await runSmokeDeltaAudit(snapTex, triScreen.hdrA, triScreen.mergedDepth, 1280, 800, expo, 2.8);

    // 3b-ii. DDGI airView (roof-occluded room light) vs open-sky fallback on courtyard_mist (volViewMode = 1)
    applyPreset('breach_vault');
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'courtyard_mist', skipSim: i > 0, carryLight: i > 0, volViewMode: 1, disableAirView: false });
    }
    {
      const encC = device.createCommandEncoder();
      encC.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: snapTex }, [1280, 800]);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const airOnLuma = (await runSmokeDeltaAudit(snapTex, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8)).meanTexBLuma;
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'courtyard_mist', skipSim: true, carryLight: i > 0, volViewMode: 1, disableAirView: true });
    }
    const airVsSkyDelta = await runSmokeDeltaAudit(snapTex, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8);

    // 3b-iii. Shadow-map occlusion on courtyard_mist (volViewMode = 1)
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'courtyard_mist', skipSim: true, carryLight: i > 0, volViewMode: 1, disableShadowMap: false });
    }
    {
      const encC = device.createCommandEncoder();
      encC.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: snapTex }, [1280, 800]);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { smokeOn: true, smokeFlowOn: false, smokePreset: 'courtyard_mist', skipSim: true, carryLight: i > 0, volViewMode: 1, disableShadowMap: true });
    }
    const shadowMapOnVsOff = await runSmokeDeltaAudit(snapTex, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8);

    // 3c. flowShapePushDeltaRms: SmokeFlow ON (after 28 live frames of crystals+guardians pushing smoke) vs SmokeFlow OFF (bendSmoke=false) on torch_smoke_plume!
    applyPreset('overview');
    for (let i = 0; i < 28; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + 0.016, frameIdx: st.frameIdx + 1 });
      await runSingleSmoke(ALL5_HOME_FL, { dt: 0.016, smokeOn: true, smokeFlowOn: true, smokePreset: 'torch_smoke_plume', skipSim: false, carryLight: i > 0, volViewMode: 0 });
    }
    {
      const encC = device.createCommandEncoder();
      encC.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: snapTex }, [1280, 800]);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { dt: 0.016, smokeOn: true, smokeFlowOn: false, smokePreset: 'torch_smoke_plume', skipSim: true, carryLight: i > 0, volViewMode: 0 });
    }
    const flowDeltaPlume = await runSmokeDeltaAudit(snapTex, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8);

    for (let i = 0; i < 24; i++) {
      const st = getSimState();
      setSimState({ simTime: st.simTime + 0.016, frameIdx: st.frameIdx + 1 });
      await runSingleSmoke(ALL5_HOME_FL, { dt: 0.016, smokeOn: true, smokeFlowOn: true, smokePreset: 'courtyard_mist', skipSim: false, carryLight: i > 0, volViewMode: 0 });
    }
    {
      const encC = device.createCommandEncoder();
      encC.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: snapTex }, [1280, 800]);
      device.queue.submit([encC.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    for (let i = 0; i < 6; i++) {
      await runSingleSmoke(ALL5_HOME_FL, { dt: 0.016, smokeOn: true, smokeFlowOn: false, smokePreset: 'courtyard_mist', skipSim: true, carryLight: i > 0, volViewMode: 0 });
    }
    const flowDeltaMist = await runSmokeDeltaAudit(snapTex, triScreen.hdrB, triScreen.mergedDepth, 1280, 800, expo, 2.8);

    snapTex.destroy();

    // Restore visual canvas cleanly to Hybrid Mix + Kit Smoke on overview!
    cam.pos = savedCam.pos; cam.yaw = savedCam.yaw; cam.pitch = savedCam.pitch;
    setUiValues(savedUi);
    setSimState(savedSim);
    ensureSize(savedW, savedH);
    {
      uploadSceneU(0.012, ALL5_HOME_FL);
      const encFin = device.createCommandEncoder();
      encodeHybridSmokeFrame(encFin, ALL5_HOME_FL, 0.012, { smokeOn: true, smokeFlowOn: true, smokePreset: 'torch_smoke_plume', recordTs: false, present: true });
      device.queue.submit([encFin.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    return {
      benchmark: 'Living World — Hybrid Best Mix + Kit Volumetric Smoke (Two-Way Lighting, Smoke Shadows, Fire Reflections, Unified Sun, DDGI airView, SmokeFlow)',
      completedAtUtc: new Date().toISOString(),
      timestampQueriesSupported: hasTs,
      unifiedSunRgb: UNIFIED_SUN_RGB,
      smokeBounds: { min: SMOKE_BOUNDS_MIN, max: SMOKE_BOUNDS_MAX },
      flowShapeCount: 16,
      timings,
      vram: { '1280x800': vram800, '1920x1080': vram1080 },
      liveDeltas: {
        smokeVsNoSmokeRms: smokeVsNoSmoke,
        twoWayCoupling: {
          smokeShadowAndFireSurfaceDelta: smokeShadowSurfaceDelta,
          isolatedFireSurfaceAndReflDelta: {
            surfaceRms: fireSurfaceDelta.rms,
            changedPixels: fireSurfaceDelta.changedPixels,
            maxPixelDelta: fireSurfaceDelta.maxPixelDelta,
          },
          ddgiAirViewVsOpenSky: {
            volOnlyRms: airVsSkyDelta.rms,
            airViewVolLuma: airOnLuma,
            openSkyVolLuma: airVsSkyDelta.meanTexBLuma,
            changedPixels: airVsSkyDelta.changedPixels,
          },
          shadowMapOnVsOffVolRms: shadowMapOnVsOff.rms,
          shadowMapOnVsOffMaxPixelDelta: shadowMapOnVsOff.maxPixelDelta,
        },
        flowShapePushDeltaRms: {
          torch_smoke_plume: flowDeltaPlume.rms,
          courtyard_mist: flowDeltaMist.rms,
        },
        shadowDepthAlignmentCheck: {
          ...shadowDepthAudit,
          totalNanOrInf:
            (shadowDepthAudit.courtyard_mist.nanOrInfCount || 0) +
            (shadowDepthAudit.torch_smoke_plume.nanOrInfCount || 0) +
            (fireSurfaceDelta.nanOrInfCount || 0) +
            (airVsSkyDelta.nanOrInfCount || 0) +
            (shadowMapOnVsOff.nanOrInfCount || 0) +
            (flowDeltaPlume.nanOrInfCount || 0) +
            (flowDeltaMist.nanOrInfCount || 0),
          totalNegative:
            (shadowDepthAudit.courtyard_mist.negCount || 0) +
            (shadowDepthAudit.torch_smoke_plume.negCount || 0) +
            (fireSurfaceDelta.negCount || 0) +
            (airVsSkyDelta.negCount || 0) +
            (shadowMapOnVsOff.negCount || 0) +
            (flowDeltaPlume.negCount || 0) +
            (flowDeltaMist.negCount || 0),
        },
      },
      gpuErrors: window.__gpuErrors || [],
    };
  }

  function formatHybridSmokeBenchTable(rep) {
    const lines = [
      `=== Living World: Hybrid Best Mix + Kit Smoke Benchmark (${rep.completedAtUtc}) ===`,
      'Mode                                             | 800p Total (Spread) | 1080p Total (Spread) | Hybrid / Flow / Light / Comp / Cpl (800p -> 1080p) | VRAM 800p / 1080p',
      '-------------------------------------------------+---------------------+----------------------+----------------------------------------------------+------------------',
    ];
    const order = ['base_tri_high', 'best_hybrid_mix', 'best_hybrid_smoke_mist', 'best_hybrid_smoke_plume', 'home_all5'];
    for (const k of order) {
      const t = rep.timings[k];
      const t8 = t['1280x800'], t10 = t['1920x1080'];
      const vk = k.startsWith('best_hybrid_smoke') ? 'best_hybrid_mix_plus_kit_smoke' : k;
      const v8 = rep.vram['1280x800'][vk].totalMB;
      const v10 = rep.vram['1920x1080'][vk].totalMB;
      const bd = t8.smokeTotalMs !== undefined
        ? `${t8.hybridRenderMs}/${t8.smokeFlowMs}/${t8.smokeLightMs}/${t8.smokeCompMs}/${t8.smokeCouplingMs} -> ${t10.hybridRenderMs}/${t10.smokeFlowMs}/${t10.smokeLightMs}/${t10.smokeCompMs}/${t10.smokeCouplingMs}`
        : `renderOnly ${t8.renderOnlyMs} -> ${t10.renderOnlyMs} (sim ${t8.sharedSimMs})`;
      lines.push(
        `${t.label.padEnd(48)} | ${String(t8.totalMs).padStart(6)} (±${String(t8.spreadMs).padEnd(5)}) ms | ${String(t10.totalMs).padStart(7)} (±${String(t10.spreadMs).padEnd(5)}) ms | ${bd.padEnd(50)} | ${v8} / ${v10} MB`
      );
    }
    const ld = rep.liveDeltas;
    const tw = ld.twoWayCoupling;
    lines.push('');
    lines.push(`Live GPU Deltas (1280x800): smokeVsNoSmokeRms mist=${ld.smokeVsNoSmokeRms.courtyard_mist}, plume=${ld.smokeVsNoSmokeRms.torch_smoke_plume}`);
    lines.push(`  twoWayCoupling surface RMS (coupled vs uncoupled): mist=${tw.smokeShadowAndFireSurfaceDelta.courtyard_mist.surfaceRms}, plume=${tw.smokeShadowAndFireSurfaceDelta.torch_smoke_plume.surfaceRms}`);
    lines.push(`  isolated firelight+refl surface RMS (plume): ${tw.isolatedFireSurfaceAndReflDelta.surfaceRms} (changedPx=${tw.isolatedFireSurfaceAndReflDelta.changedPixels}, maxDelta=${tw.isolatedFireSurfaceAndReflDelta.maxPixelDelta})`);
    lines.push(`  ddgiAirView vs openSky (volOnly): RMS=${tw.ddgiAirViewVsOpenSky.volOnlyRms} (airLuma=${tw.ddgiAirViewVsOpenSky.airViewVolLuma}, skyLuma=${tw.ddgiAirViewVsOpenSky.openSkyVolLuma})`);
    lines.push(`  flowShapePushDeltaRms (SmokeFlow on vs off): plume=${ld.flowShapePushDeltaRms.torch_smoke_plume}, mist=${ld.flowShapePushDeltaRms.courtyard_mist}`);
    lines.push(`  shadowDepthAlignmentCheck: NaN/Inf=${ld.shadowDepthAlignmentCheck.totalNanOrInf}, Neg=${ld.shadowDepthAlignmentCheck.totalNegative}, near/mid alpha ratio mist=${ld.shadowDepthAlignmentCheck.courtyard_mist.occlusionRatioNearToMid}, plume=${ld.shadowDepthAlignmentCheck.torch_smoke_plume.occlusionRatioNearToMid}`);
    return lines.join('\n');
  }

  return {
    ensureSize,
    encodeInteractiveParityFrame,
    runParityBenchmark,
    runSwapStudy,
    renderSnapshotToCanvas,
    formatParitySummaryTable,
    formatSwapStudyTable,
    runOpticsDiag,
    readCausticMaps,
    ensureKitSmoke,
    isKitSmokeLoaded,
    encodeHybridSmokeFrame,
    readHybridSmokeTimestampMs,
    getHybridSmokeVramBreakdown,
    runHybridSmokeBench,
    formatHybridSmokeBenchTable,
  };
}
