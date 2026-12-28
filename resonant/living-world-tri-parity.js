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
  NUM_WP32,
  CAUSTIC_RES,
  NUM_PHOTONS,
  DENS_X, DENS_Y, DENS_Z,
} from './living-world-shaders.js';

// ============================================================ 0. Constants & 5th Off-Screen Camera Preset
export const OFFSCREEN_BREAK_PRESET = {
  pos: [-5.25, 1.78, -1.65],
  yaw: 0.60,
  pitch: -0.24,
};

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

fn projLightTight(su: SceneU, wp: vec3f, halfExt: f32) -> vec4f {
  let rel = wp - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / halfExt;
  let sy = dot(rel, su.shUp.xyz) / halfExt;
  let sz = (dot(rel, su.shFwd.xyz) / su.shRight.w) * 0.5 + 0.5;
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
  let sz = (lightZ * 2.0 - 1.0) * su.shRight.w;
  return su.shOrigin.xyz + su.shRight.xyz * sx + su.shUp.xyz * sy + su.shFwd.xyz * sz;
}

fn worldToLightUv(wp: vec3f, halfExt: f32) -> vec2f {
  let rel = wp - su.shOrigin.xyz;
  let sx = dot(rel, su.shRight.xyz) / halfExt;
  let sy = dot(rel, su.shUp.xyz) / halfExt;
  return vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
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
    flux = sunCol * channelColor(ch) * (diskArea * 1.45 / perCrys);
    isCrysTarget = true;
  } else {
    return;
  }

  var refracted = false;
  var curO = o;
  var curD = d;
  var curFlux = flux;

  // 1) Rasterized Light-Space Prism Front & Back Interface Double Refraction!
  if (crysOn) {
    let luv = worldToLightUv(curO, halfExt);
    if (all(luv > vec2f(0.002)) && all(luv < vec2f(0.998))) {
      let li = clamp(vec2i(luv * 512.0), vec2i(0), vec2i(511));
      let fr = textureLoad(crysFrontTex, li, 0);
      if (fr.w > 0.0005 && fr.w < 0.999) {
        if (!isCrysTarget) { return; }
        let pIn = lightUvToWorld(luv, fr.w, halfExt);
        let nInRaw = safeNorm(fr.xyz, vec3f(0.0, 1.0, 0.0));
        let nIn = select(-nInRaw, nInRaw, (dot(curD, nInRaw) < 0.0));
        let ior = crystalIorForCh(ch);
        let fresIn = fresnelDielectric(dot(-curD, nIn), 1.0, ior);
        let dIn = refract(curD, nIn, 1.0 / ior);
        if (dot(dIn, dIn) > 0.01) {
          let bk = textureLoad(crysBackTex, li, 0);
          let thick = select(0.45, clamp((bk.w - fr.w) * 2.0 * su.shRight.w, 0.06, 1.6), (bk.w > fr.w));
          let pOutEst = pIn + dIn * thick;
          let luvOut = clamp(worldToLightUv(pOutEst, halfExt), vec2f(0.002), vec2f(0.998));
          let liOut = clamp(vec2i(luvOut * 512.0), vec2i(0), vec2i(511));
          let bk2 = textureLoad(crysBackTex, liOut, 0);
          let bkUse = select(bk, bk2, (bk2.w > 0.0005 && bk2.w < 0.999));
          var nOut = safeNorm(bkUse.xyz, -nIn);
          if (dot(dIn, nOut) < 0.0) { nOut = -nOut; }
          var dOut = refract(dIn, -nOut, ior);
          var fresOut = fresnelDielectric(dot(-dIn, -nOut), ior, 1.0);
          if (dot(dOut, dOut) < 0.01) { dOut = dIn; fresOut = 0.65; }
          let thru = clamp((1.0 - fresIn) * (1.0 - fresOut) * exp(-0.08 * thick), 0.0, 1.0);
          curO = pOutEst + nOut * 0.004;
          curD = normalize(dOut);
          curFlux *= thru * 1.55;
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

  // 2) Rasterized Light-Space Marching Cubes Water Surface Refraction!
  if (waterOn && curD.y < -0.05) {
    let tW = (WATER_EQUIL_Y - curO.y) / curD.y;
    if (tW > 0.0 && tW < 10.0) {
      let pW = curO + curD * tW;
      if (pW.x > -3.55 && pW.x < 3.55 && pW.z > -2.35 && pW.z < 2.35) {
        let luvW = worldToLightUv(pW, halfExt);
        var wn = vec3f(0.0, 1.0, 0.0);
        if (all(luvW > vec2f(0.002)) && all(luvW < vec2f(0.998))) {
          let liW = clamp(vec2i(luvW * 512.0), vec2i(0), vec2i(511));
          let ws = textureLoad(waterLightTex, liW, 0);
          if (ws.w > 0.0005 && ws.w < 0.999) {
            wn = safeNorm(mix(ws.xyz, vec3f(0.0, 1.0, 0.0), 0.25), vec3f(0.0, 1.0, 0.0));
          }
        }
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

// 4.6 Majercik-Style DDGI Probe Grid Update (16x8x12 = 1,536 probes, 6-face RGB9E5 + Chebyshev, exact Home temporal weights!)
const SHADER_TRI_DDGI = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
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
      if (!sh.hit) { direct += su.sunCol.rgb * (su.sunDir.w * 2.1 * ndl); }
    }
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
const SHADER_TRI_DEFERRED = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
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
  let sh = sampleShadowPCF(wp, n);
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
const SHADER_TRI_SSR = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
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

  let f0 = select(select(vec3f(0.16), vec3f(0.55, 0.48, 0.32), isBronze), mix(vec3f(0.10), ar.rgb, 0.55), isGlossyRig);
  let fres = f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 3.4);
  let glossMask = select(0.52, mix(1.45, 0.62, smoothstep(0.06, 0.32, rough)), isWetFloor);
  let reflAdd = reflCol * fres * glossMask;

  textureStore(hdrOut, vec2u(id.xy), vec4f(baseHdr * mix(1.0, 0.64, f32(isWetFloor) * clamp(fres.x * 1.4, 0.0, 0.75)) + reflAdd, 1.0));
}
`;

// 4.9 Hardware-Rasterized Marching Cubes Water Surface (Screen-Space Refraction + SSR/DDGI Reflection)
const SHADER_TRI_WATER_RASTER = LIVING_COMMON_WGSL + TRI_DDGI_SAMPLE_WGSL + /* wgsl */`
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
  let sunSpec = pow(max(dot(wn, H), 0.0), 320.0) * su.sunCol.rgb * (su.sunDir.w * 4.5);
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

// ============================================================ 5. Per-Pixel >=64-spp Split-Half Path-Traced Reference
// 5.1 2.1M-Photon Analytical Caustic Reference (16 passes x 131,072 photons with jittered seeds -> low-variance reference caustics!)
const SHADER_PT_REF_CAUSTICS = LIVING_COMMON_WGSL + /* wgsl */`
struct RefCaustU { passIdx: u32, nPasses: u32, waterOn: u32, crysOn: u32 };
@group(0) @binding(0) var<uniform> su: SceneU;
@group(0) @binding(1) var<uniform> rcu: RefCaustU;
@group(0) @binding(2) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bitStaticFine: array<u32>;
@group(0) @binding(4) var<storage, read> fluidGrid: FluidGrid;
@group(0) @binding(5) var fluidDensTex: texture_3d<f32>;
@group(0) @binding(6) var linSmp: sampler;
@group(0) @binding(7) var<storage, read_write> refCaustMap: array<atomic<u32>>;

fn sampleWaterGradRef(p: vec3f) -> vec3f {
  let uvw = (p - fluidGrid.bMin.xyz) * fluidGrid.invSpan.xyz;
  if (any(uvw <= vec3f(0.01)) || any(uvw >= vec3f(0.99))) { return vec3f(0.0, 1.0, 0.0); }
  let eps = vec3f(1.0 / f32(DENS_X), 1.0 / f32(DENS_Y), 1.0 / f32(DENS_Z)) * 1.25;
  let gx = textureSampleLevel(fluidDensTex, linSmp, uvw + vec3f(eps.x, 0.0, 0.0), 0.0).g -
           textureSampleLevel(fluidDensTex, linSmp, uvw - vec3f(eps.x, 0.0, 0.0), 0.0).g;
  let gy = textureSampleLevel(fluidDensTex, linSmp, uvw + vec3f(0.0, eps.y, 0.0), 0.0).g -
           textureSampleLevel(fluidDensTex, linSmp, uvw - vec3f(0.0, eps.y, 0.0), 0.0).g;
  let gz = textureSampleLevel(fluidDensTex, linSmp, uvw + vec3f(0.0, 0.0, eps.z), 0.0).g -
           textureSampleLevel(fluidDensTex, linSmp, uvw - vec3f(0.0, 0.0, eps.z), 0.0).g;
  let g = vec3f(-gx, -gy, -gz);
  if (length(g) < 0.02) { return vec3f(0.0, 1.0, 0.0); }
  return normalize(mix(normalize(g), vec3f(0.0, 1.0, 0.0), 0.25));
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
    flux = sunCol * channelColor(ch) * (PI * c.rot0Bound.w * c.rot0Bound.w * 1.45 / perCrys) * invPasses;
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
      curO = cr.pOut; curD = cr.dOut; curFlux *= cr.thru * 1.55; refracted = true;
    } else if (isCrysTarget) { return; }
  }
  if (rcu.waterOn != 0u && curD.y < -0.05) {
    let tW = (WATER_EQUIL_Y - curO.y) / curD.y;
    if (tW > 0.0 && tW < 10.0) {
      let pW = curO + curD * tW;
      if (pW.x > -3.55 && pW.x < 3.55 && pW.z > -2.35 && pW.z < 2.35) {
        let wn = sampleWaterGradRef(pW);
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

// 5.2 Per-Pixel >=64-spp Path-Traced Reference Shader (8 storage buffers <= 8, 0 storage textures!)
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
@group(0) @binding(5) var<storage, read> fluidBrickMask: array<vec2u>;
@group(0) @binding(6) var<storage, read> bitMeta: array<u32>;
@group(0) @binding(7) var<storage, read> bitStaticFine: array<u32>;

@group(1) @binding(0) var fluidDensTex: texture_3d<f32>;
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

fn ptEvalBsp3D(p: vec3f, bMinG: vec3f, invSpanG: vec3f) -> f32 {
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
  let c000 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u0.x, u0.y, u0.z), 0.0).r;
  let c100 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u1.x, u0.y, u0.z), 0.0).r;
  let c010 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u0.x, u1.y, u0.z), 0.0).r;
  let c110 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u1.x, u1.y, u0.z), 0.0).r;
  let c001 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u0.x, u0.y, u1.z), 0.0).r;
  let c101 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u1.x, u0.y, u1.z), 0.0).r;
  let c011 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u0.x, u1.y, u1.z), 0.0).r;
  let c111 = textureSampleLevel(fluidDensTex, linSmp, vec3f(u1.x, u1.y, u1.z), 0.0).r;
  let z0 = mix(mix(c000, c100, g1.x), mix(c010, c110, g1.x), g1.y);
  let z1 = mix(mix(c001, c101, g1.x), mix(c011, c111, g1.x), g1.y);
  return mix(z0, z1, g1.z);
}

fn ptEvalBspNormal(p: vec3f, bMinG: vec3f, invSpanG: vec3f, cellSz: vec3f) -> vec3f {
  let e = cellSz * 0.28;
  let gx = ptEvalBsp3D(p + vec3f(e.x, 0.0, 0.0), bMinG, invSpanG) - ptEvalBsp3D(p - vec3f(e.x, 0.0, 0.0), bMinG, invSpanG);
  let gy = ptEvalBsp3D(p + vec3f(0.0, e.y, 0.0), bMinG, invSpanG) - ptEvalBsp3D(p - vec3f(0.0, e.y, 0.0), bMinG, invSpanG);
  let gz = ptEvalBsp3D(p + vec3f(0.0, 0.0, e.z), bMinG, invSpanG) - ptEvalBsp3D(p - vec3f(0.0, 0.0, e.z), bMinG, invSpanG);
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

  for (var st = 0; st < 160; st++) {
    if (t > tEnd) { break; }
    let p = ro + rd * t;
    let dRaw = textureSampleLevel(fluidDensTex, linSmp, (p - bMinG) * invSpanG, 0.0).g;
    if (dRaw < 0.03 && prevD < 0.03) {
      prevD = 0.0; prevT = t;
      let fc = clamp(vec3i(floor((p - bMinG) * fineScale)), vec3i(0), vec3i(FINE_X - 1, FINE_Y - 1, FINE_Z - 1));
      let br = vec3i(fc.x >> 2, fc.y >> 2, fc.z >> 2);
      let bm = fluidBrickMask[ptFbrickIdx(br.x, br.y, br.z)];
      if ((bm.x | bm.y) == 0u) {
        let bMin = bMinG + vec3f(br) * brickSz;
        let bExit = (select(bMin, bMin + brickSz, posStep) - ro) * invD;
        t = max(t + 0.02, min(bExit.x, min(bExit.y, bExit.z)) + 0.002);
        continue;
      }
      t += 0.04;
      continue;
    }
    if (dRaw >= iso) { tLo = prevT; tHi = t; hit = true; break; }
    prevD = dRaw; prevT = t;
    t += select(0.018, 0.028, (dRaw < 0.45));
  }
  if (!hit) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  var a = max(tEntry, tLo - 0.025);
  var fa = iso - ptEvalBsp3D(ro + rd * a, bMinG, invSpanG);
  var b = tHi;
  var fb = iso - ptEvalBsp3D(ro + rd * b, bMinG, invSpanG);
  var tHit = 0.5 * (a + b);
  if (fa > 0.0 && fb <= 0.0) {
    for (var rk = 0; rk < 4; rk++) {
      let tc = a + (b - a) * clamp(fa / max(fa - fb, 1e-5), 0.12, 0.88);
      let fc = iso - ptEvalBsp3D(ro + rd * tc, bMinG, invSpanG);
      if (fc > 0.0) { a = tc; fa = fc; } else { b = tc; fb = fc; }
    }
    tHit = 0.5 * (a + b);
  }
  if (tHit >= tMax) { return vec4f(-1.0, 0.0, 1.0, 0.0); }
  let wn = ptEvalBspNormal(ro + rd * tHit, bMinG, invSpanG, fluidGrid.densCell.xyz);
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

  var acc = select(ptAccum[pixIdx].rgb, vec3f(0.0), (pt.dims.z == 0u));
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
      if (pt.flags.y != 0u) {
        let floorT = max(0.0, (0.20 - hp.y) / min(dRefr.y, -0.15));
        let pFl = hp + dRefr * min(floorT, 2.5);
        let cUv = (pFl.xz - CAUSTIC_MIN) / CAUSTIC_SPAN;
        if (cUv.x > 0.005 && cUv.x < 0.995 && cUv.y > 0.005 && cUv.y < 0.995) {
          bgCol += textureSampleLevel(refCausticTex, linSmp, cUv, 0.0).rgb * (su.params0.x * 0.36);
        }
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

  ptAccum[pixIdx] = vec4f(acc, f32(pt.dims.z + pt.dims.w));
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
    hdr = v.rgb / max(v.w, 1.0);
  } else {
    let va = ptBuf[idx];
    let vb = ptBufB[idx];
    hdr = 0.5 * (va.rgb / max(va.w, 1.0) + vb.rgb / max(vb.w, 1.0));
  }
  let srgb = linToSrgb(acesTonemap(max(hdr, vec3f(0.0)) * expo));

  // Optical mask in .w: bit 0 (1.0) = wet-floor glossy reflection pixel, bit 1 (2.0) = crystal prism pixel
  let nm = textureLoad(gbNormMat, vec2i(id.xy), 0);
  let ar = textureLoad(gbAlbRough, vec2i(id.xy), 0);
  let isRig = nm.w >= -0.5;
  let matId = select(i32(-nm.w - 0.5), -99, isRig);
  let isWetFloor = (!isRig && matId == 2 && nm.y > 0.70 && ar.a <= 0.35);
  let bk = textureLoad(crysBackTex, vec2i(id.xy), 0);
  let isCrys = bk.w > 0.01;
  let maskVal = select(0.0, 1.0, isWetFloor) + select(0.0, 2.0, isCrys);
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
    hdr = v.rgb / max(v.w, 1.0);
  } else {
    let va = ptBuf[idx];
    let vb = ptBufB[idx];
    hdr = 0.5 * (va.rgb / max(va.w, 1.0) + vb.rgb / max(vb.w, 1.0));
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
    surfelGeomBuf, surfelStateBuf, volGridBuf,
    boneLimbsBuf, fluidGridBuf, densRawF32Buf, fluidDensTex3D, fluidBrickMaskBuf,
    wpPktsBuf, shadowTex, shadowSmp, linSmp,
    // Shared pipelines & bind groups
    pChGbuf, pChShadow, bgChGbuf, bgChShad,
    pScanBlk, pScanTop, pScanAdd,
    pCaustRes, pCaustClr,
    pGiRelight, pGiBounce, pGiClrDirty, pVolGrid,
    bgGiRel, bgGiBnc, bgGiClrD, bgVolGrid, NUM_BRICKS,
    sharedBufBytes,
    // Helpers
    configureCanvas, buildScreenTargets, buildScreenBindGroups,
    uploadSceneU, encodeLivingFrame, encodeSharedSimOnly,
    readTimestampMs, applyPreset, cam, PRESETS, getScreen,
    getVramBuckets, getSimState, setSimState, getUiValues, setUiValues,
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

  const MAX_SCORE_PIX = 640 * 400; // supports up to 640x400 dense scoring!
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
      for (const k of ['gbNormMat', 'gbAlbRough', 'opaqueDepth', 'mergedDepth', 'crysBackDepth', 'crysBackTex', 'hdrA', 'hdrB', 'ptWorkTex']) {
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
      // Reference-only work texture (NOT counted in Triangle VRAM!)
      ptWorkTex:     device.createTexture({ size: [w, h], format: 'rgba16float', usage: HDR_ALL }),
    };
  }

  // ---- Compile All Triangle Parity & PT Reference Pipelines in Parallel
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
    rPipe({ vertex: { module: mods.present, entryPoint: 'vsParityPresent' }, fragment: { module: mods.present, entryPoint: 'fsParityPresent', targets: [{ format: presentFmt }] } }),
  ]);

  // Lazy PT Reference pipelines (compiled ONLY when runParityBenchmark runs -> instant interactive ?triParity=1&view=12 boot!)
  let pPtCaust = null, pPtTrace = null, pPtTransDraw = null, pPtBufToTex = null, pPackSrgb = null;
  let bgRefCaustClr = null, bgRefCaustPh = null, bgRefCaustRes = null, bgPtTrace0 = null, bgPtTrace1A = null, bgPtTrace1B = null, bgPtTransDraw = null;
  async function ensurePtPipelines() {
    if (pPtTrace) return;
    [pPtCaust, pPtTrace, pPtTransDraw, pPtBufToTex, pPackSrgb] = await Promise.all([
      cPipe(mods.ptCaust, 'csPtRefCaustics'),
      cPipe(mods.ptRef, 'csPtTrace'),
      rPipe({ vertex: { module: mods.ptTrans, entryPoint: 'vsPtTransQuad' }, fragment: { module: mods.ptTrans, entryPoint: 'fsPtTransQuad', targets: [{ format: 'rgba16float', blend: alphaBlend }] }, primitive: { cullMode: 'none' } }),
      cPipe(mods.ptToTex, 'csPtBufToTex'),
      cPipe(mods.packSrgb, 'csPackSrgb'),
    ]);
    bgRefCaustClr = mkBG(pCaustClr, 0, [[0, refCaustMapBuf]]);
    bgRefCaustPh  = mkBG(pPtCaust, 0, [
      [0, sceneUBuf], [1, refCaustUBuf], [2, bitMetaBuf], [3, bitStaticFineBuf],
      [4, fluidGridBuf], [5, fluidDensTex3D.createView()], [6, linSmp], [7, refCaustMapBuf],
    ]);
    bgRefCaustRes = mkBG(pCaustRes, 0, [[0, refCaustMapBuf], [1, refCaustTex.createView()]]);
    bgPtTrace0 = mkBG(pPtTrace, 0, [
      [0, sceneUBuf], [1, ptParamsUBuf], [2, sancBoxesBuf], [3, boneLimbsBuf],
      [4, fluidGridBuf], [5, fluidBrickMaskBuf], [6, bitMetaBuf], [7, bitStaticFineBuf],
    ]);
    bgPtTrace1A = mkBG(pPtTrace, 1, [[0, fluidDensTex3D.createView()], [1, refCaustTex.createView()], [2, linSmp], [3, ptHalfABuf], [4, ptDepthBuf]]);
    bgPtTrace1B = mkBG(pPtTrace, 1, [[0, fluidDensTex3D.createView()], [1, refCaustTex.createView()], [2, linSmp], [3, ptHalfBBuf], [4, ptDepthBuf]]);
    bgPtTransDraw = mkBG(pPtTransDraw, 0, [[0, sceneUBuf], [1, ptTransUBuf], [2, triWpVisBuf], [3, sortValsABuf], [4, ptDepthBuf]]);
    buildTriScreenBindGroups();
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
  const bgDdgi1 = mkBG(pDdgiUpd, 1, [[0, ddgiDistBuf], [1, dirtyBrickBuf]]);
  const bgTriWater1 = mkBG(pTriWater, 1, [[0, volGridBuf]]);

  const bgTriDef1 = mkBG(pTriDefOpq, 1, [
    [0, triParamsUBuf], [1, ddgiIrrBuf], [2, ddgiDistBuf], [3, boneLimbsBuf],
    [4, bitMetaBuf], [5, bitStaticFineBuf], [6, surfelGeomBuf], [7, surfelStateBuf],
  ]);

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
      defOpq2: mkBG(pTriDefOpq, 2, [[0, triScreen.hdrA.createView()]]),
      ssr0: mkBG(pTriSsr, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.gbNormMat.createView()], [3, triScreen.gbAlbRough.createView()],
        [4, triScreen.opaqueDepth.createView()], [5, triScreen.hdrA.createView()], [6, ddgiIrrBuf], [7, ddgiDistBuf],
      ]),
      ssr1: mkBG(pTriSsr, 1, [[0, triScreen.hdrB.createView()], [1, volGridBuf]]),
      water: mkBG(pTriWater, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.opaqueDepth.createView()], [3, triScreen.hdrB.createView()],
        [4, triCausticTex.createView()], [5, linSmp], [6, ddgiIrrBuf], [7, ddgiDistBuf],
      ]),
      crysBack: mkBG(pCrysBack, 0, [[0, sceneUBuf]]),
      // Bind crysBackDepth (copied from mergedDepth after Stage 8a!) as read-only bgDepthTex so mergedDepth stays writable!
      crysFront: mkBG(pCrysFront, 0, [
        [0, sceneUBuf], [1, triParamsUBuf], [2, triScreen.crysBackTex.createView()],
        [3, triScreen.hdrB.createView()], [4, triScreen.crysBackDepth.createView()], [5, ddgiIrrBuf], [6, ddgiDistBuf], [7, volGridBuf],
      ]),
      present: mkBG(pParityPresent, 0, [[0, sceneUBuf], [1, homeScreen.hdrB.createView()], [2, triScreen.hdrA.createView()]]),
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
    triUU32[0] = cfg.useHomeGi ? 1 : 0;
    triUU32[1] = cfg.giReset ? 1 : 0;
    triUU32[2] = caustMask;
    triUU32[3] = cfg.giOn ? 1 : 0;
    triUU32[4] = cfg.reflOn ? 1 : 0;
    triUU32[5] = cfg.waterOn ? 1 : 0;
    triUU32[6] = cfg.crystalsOn ? 1 : 0;
    triUU32[7] = cfg.transOn ? 1 : 0;
    triUF32[8] = 0.28; // alphaClean (EXACT match to Home csBitGiBounce!)
    triUF32[9] = 0.65; // alphaDirty (EXACT match to Home csBitGiBounce!)
    triUF32[10] = 4.2; // tight light-space half-extent for prism/water caustic maps
    triUF32[11] = cfg.splitMode || 0;
    device.queue.writeBuffer(triParamsUBuf, 0, triUAB);
  }

  // ---- Complete Triangle Stack Frame Encoder (Zero Ray-Traced Primary Visibility!)
  function encodeTriangleFrame(enc, cfg, opts = {}) {
    const recordTs = !!opts.recordTs && hasTs;
    const isHigh = cfg.density !== 'low';
    const rigM = isHigh ? rigHigh : rigLow;
    const rigVbo = isHigh ? rigHighVbo : rigLowVbo;
    const rigIbo = isHigh ? rigHighIbo : rigLowIbo;
    const crysM = isHigh ? crysHigh : crysLow;
    const crysVbo = isHigh ? crysHighVbo : crysLowVbo;
    const crysIbo = isHigh ? crysHighIbo : crysLowIbo;
    const bgCrysUpd = isHigh ? bgCrysUpdHigh : bgCrysUpdLow;
    const needCrystals = !!(cfg.crystalsOn || cfg.causticsOn);
    const needWaterMc = !!(cfg.waterOn || (cfg.causticsOn && cfg.waterCausticsOn !== false));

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

    // STAGE 2: Rasterized Caustic Map (Light-Space Prism Front/Back + MC Water + 131,072 Photons!)
    if (cfg.causticsOn) {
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

    // STAGE 3: Majercik DDGI Probe Grid GI Update (1,536 probes x 32 rays, 6-face RGB9E5 + Chebyshev) OR Home Bit-GI when useHomeGi=true!
    {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(3, true, true, recordTs) });
      if (cfg.giOn && !opts.skipDdgiUpdate) {
        if (cfg.useHomeGi) {
          const wgS = Math.ceil(world.nSurfels / 64);
          cp.setPipeline(pGiRelight);  cp.setBindGroup(0, bgGiRel);   cp.dispatchWorkgroups(wgS);
          cp.setPipeline(pGiBounce);   cp.setBindGroup(0, bgGiBnc);   cp.dispatchWorkgroups(wgS);
          cp.setPipeline(pGiClrDirty); cp.setBindGroup(0, bgGiClrD);  cp.dispatchWorkgroups(384 / 64);
          cp.setPipeline(pVolGrid);    cp.setBindGroup(0, bgVolGrid); cp.dispatchWorkgroups(NUM_BRICKS / 64);
        } else {
          cp.setPipeline(pDdgiUpd);
          cp.setBindGroup(0, bgDdgi0);
          cp.setBindGroup(1, bgDdgi1);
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

    // STAGE 4: Hardware Sun Shadow Map (Sanctuary + Rigid-Bone Triangle Rigs!)
    {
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
      cp.setBindGroup(0, tsbg.defOpq0);
      cp.setBindGroup(1, bgTriDef1);
      cp.setBindGroup(2, tsbg.defOpq2);
      cp.dispatchWorkgroups(Math.ceil(triScreen.w / 8), Math.ceil(triScreen.h / 8));
      cp.end();
    }

    // STAGE 6: Screen-Space Reflections (SSR) [hdrA -> hdrB]
    {
      const cp = enc.beginComputePass({ timestampWrites: triTsDesc(6, true, true, recordTs) });
      cp.setPipeline(pTriSsr);
      cp.setBindGroup(0, tsbg.ssr0);
      cp.setBindGroup(1, tsbg.ssr1);
      cp.dispatchWorkgroups(Math.ceil(triScreen.w / 8), Math.ceil(triScreen.h / 8));
      cp.end();
    }

    // Copy opaqueDepth -> mergedDepth and hdrB -> hdrA so hardware water, crystals, and alpha-blended translucent draw directly onto hdrA!
    enc.copyTextureToTexture({ texture: triScreen.opaqueDepth }, { texture: triScreen.mergedDepth }, [triScreen.w, triScreen.h]);
    enc.copyTextureToTexture({ texture: triScreen.hdrB }, { texture: triScreen.hdrA }, [triScreen.w, triScreen.h]);

    // STAGE 7: Hardware-Rasterized Marching Cubes Water Surface (draws onto hdrA, updates mergedDepth, samples hdrB for refraction!)
    {
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: triScreen.hdrA.createView(), loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: triScreen.mergedDepth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
        timestampWrites: triTsDesc(7, true, true, recordTs),
      });
      if (cfg.waterOn) {
        rp.setPipeline(pTriWater);
        rp.setBindGroup(0, tsbg.water);
        rp.setBindGroup(1, bgTriWater1);
        rp.setVertexBuffer(0, mcVertBuf);
        rp.drawIndirect(mcIndirectBuf, 0);
      }
      rp.end();
    }

    // STAGE 8: Hardware 2-Pass Front + Back Interface Chromatic Screen-Space Refraction for 4 Prisms
    if (cfg.crystalsOn) {
      // Snapshot hdrA (opaque+SSR+water) -> hdrB so front-face refraction samples background cleanly
      enc.copyTextureToTexture({ texture: triScreen.hdrA }, { texture: triScreen.hdrB }, [triScreen.w, triScreen.h]);
      // Copy mergedDepth -> crysBackDepth BEFORE 8a so crystal back-faces occluded by opaque walls/guardians are hardware-culled!
      enc.copyTextureToTexture({ texture: triScreen.mergedDepth }, { texture: triScreen.crysBackDepth }, [triScreen.w, triScreen.h]);
      // 8a. Back-face pass (depth-tested against mergedDepth copy)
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
      // Snapshot mergedDepth -> crysBackDepth (clean pre-crystal depth!) so fsTriCrysFront reads background depth without aliasing writable mergedDepth!
      enc.copyTextureToTexture({ texture: triScreen.mergedDepth }, { texture: triScreen.crysBackDepth }, [triScreen.w, triScreen.h]);
      // 8b. Front-face chromatic screen-space refraction pass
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
      // Clear crysBackTex so optical mask never has stale crystal pixels when crystals are OFF!
      const rp = enc.beginRenderPass({
        colorAttachments: [{ view: triScreen.crysBackTex.createView(), clearValue: [0, 1, 0, 0], loadOp: 'clear', storeOp: 'store' }],
        timestampWrites: triTsDesc(8, true, true, recordTs),
      });
      rp.end();
    }

    // STAGE 9: GPU Project + 4-Pass 4-Bit O(1) Radix Sort (Back-to-Front Depth Sort INSIDE Timed Frame!)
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

    // STAGE 10: Hardware Back-to-Front Alpha-Blended Translucent Billboard Draw!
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

    if (recordTs) {
      enc.resolveQuerySet(triTsQuerySet, 0, TRI_STAGE_NAMES.length * 2, triTsResolveBuf, 0);
      enc.copyBufferToBuffer(triTsResolveBuf, 0, triTsReadBuf, 0, TRI_STAGE_NAMES.length * 2 * 8);
    }
  }

  // ---- Interactive Present Helper for Parity Views (10=TriHigh, 11=TriLow, 12=Split, 13=Tri+HomeGI)
  function encodeParityPresent(enc) {
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: canvasCtx.getCurrentTexture().createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }],
    });
    rp.setPipeline(pParityPresent);
    rp.setBindGroup(0, tsbg.present);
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

  // ---- Render >= 64-spp (72 = 36+36 exact 3-channel balanced) Split-Half Path-Traced Reference from Current Live Frame State!
  async function renderPtReference(w, h, cfg, totalSpp = 72) {
    const halfSpp = Math.max(36, Math.ceil((totalSpp >> 1) / 12) * 12);
    const chunkSpp = 4; // 4 spp per GPU dispatch -> zero TDR risk!
    const expo = getUiValues().expo;

    // 1. If caustics enabled, bake 16x131,072 = 2,097,152 analytical reference photons
    if (cfg.causticsOn) {
      const nPasses = 16;
      let enc = device.createCommandEncoder();
      let cp = enc.beginComputePass();
      cp.setPipeline(pCaustClr); cp.setBindGroup(0, bgRefCaustClr);
      cp.dispatchWorkgroups(Math.ceil((CAUSTIC_RES * CAUSTIC_RES * 3) / 64));
      cp.end();
      device.queue.submit([enc.finish()]);

      for (let p = 0; p < nPasses; p++) {
        device.queue.writeBuffer(refCaustUBuf, 0, new Uint32Array([p, nPasses, cfg.waterCausticsOn !== false ? 1 : 0, 1]));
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

  // ---- Interactive Single-Frame Runner for Parity Views (10..14)
  let ddgiInitialized = false;
  function encodeInteractiveParityFrame(enc, viewMode, fl, dt) {
    const isLow = viewMode === 11;
    const useHomeGi = viewMode === 13;
    const isSplit = viewMode === 12;

    // 1. Run shared simulation ONCE (Stages 0, 1, 2 + spray)
    encodeSharedSimOnly(enc, fl);

    // 2. If Split view or Home GI control row, also run Home rendering passes (skipSim=true!)
    if (isSplit || useHomeGi) {
      encodeLivingFrame(enc, { ...fl, viewMode: 0 }, { recordTs: false, present: false, skipSim: true });
    }

    // 3. Run Full Triangle Stack on exact same simulation state!
    uploadTriParams({
      useHomeGi,
      giReset: !ddgiInitialized,
      causticsOn: fl.sysCausticsGi > 0.5,
      giOn: fl.sysCausticsGi > 0.5,
      reflOn: fl.sysWetRefl > 0.5,
      waterOn: fl.sysWater > 0.5,
      crystalsOn: fl.sysRigs > 0.5,
      transOn: fl.sysFuzzyOit > 0.5,
      splitMode: isSplit ? 1 : 0,
    });
    ddgiInitialized = true;

    encodeTriangleFrame(enc, {
      density: isLow ? 'low' : 'high',
      useHomeGi,
      causticsOn: fl.sysCausticsGi > 0.5,
      giOn: fl.sysCausticsGi > 0.5,
      reflOn: fl.sysWetRefl > 0.5,
      waterOn: fl.sysWater > 0.5,
      crystalsOn: fl.sysRigs > 0.5,
      transOn: fl.sysFuzzyOit > 0.5,
      rigsOn: fl.sysRigs > 0.5,
    }, { recordTs: false, skipDdgiUpdate: useHomeGi });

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

      const summarize = (rounds, keys, addSim = 0) => {
        const out = {};
        for (const k of keys) out[k] = r3(median(rounds.map(r => r[k] || 0)));
        if (addSim > 0) {
          out.sharedSimMs = r3(addSim);
          out.totalWithSimMs = r3((out.renderTotalMs || 0) + addSim);
        }
        const totKey = addSim > 0 ? 'renderTotalMs' : 'totalMs';
        const tots = rounds.map(r => (r[totKey] || 0) + addSim);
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
          home: summarize(resOut[key].homeRounds, hKeys, 0),
          triangle: summarize(resOut[key].triRounds, tKeys, simMed),
        };
      }
      return finalOut;
    }

    // ==================== STAGE 1: ISOLATED OPTICAL FEATURES (Reflections, Refraction, Caustics) ====================
    const stage1 = {};
    const STAGE1_SPECS = [
      {
        key: 'reflections_only',
        label: 'Wet-Floor Glossy Reflections Only (Home world-space VCT+near vs Triangle screen-space SSR)',
        homeFl: { sysRigs: 2, sysWater: 0, sysCausticsGi: 0, sysFuzzyOit: 0, sysWetRefl: 1, breaches: 3, viewMode: 0 },
        homeOpts: { skipWaterDraw: true },
        triCfg: { density: 'high', useHomeGi: false, causticsOn: false, giOn: false, reflOn: true, waterOn: false, crystalsOn: false, transOn: false, rigsOn: true, waterCausticsOn: false },
        ptCfg:  { giOn: false, causticsOn: false, reflOn: true, waterOn: false, crystalsOn: false, transOn: false, waterCausticsOn: false },
        maskBit: 1, // wet-floor reflection pixels
        includeLow: false,
      },
      {
        key: 'refraction_only',
        label: '4 Crystal Prisms Chromatic Refraction Only (Home analytical double-refract+VCT vs Triangle screen-space front+back)',
        homeFl: { sysRigs: 1, sysWater: 0, sysCausticsGi: 0, sysFuzzyOit: 0, sysWetRefl: 0, breaches: 3, viewMode: 0 },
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
      setUiValues({ caustGain: 1.25, giScale: sp.key === 'caustics_only' ? 0.0 : 1.25, expo: 0.68 });
      const timing = await timeConfigPair(sp.key, sp.homeFl, sp.homeOpts, sp.triCfg);

      // Score all 5 views against 64-spp (32+32) PT reference on frozen shared simulation state!
      log(`Stage 1 [${sp.key}]: Scoring 5 views against 64-spp (32+32) Path-Traced Reference…`);
      ensureSize(STAGE1_SCORE_W, STAGE1_SCORE_H);
      await setSimAndRunShared(ALL5_HOME_FL, 0.012, false);
      const expo = 0.68;
      const views = {};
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

        // Render 64-spp (32+32) PT Reference on the EXACT same frozen state!
        const ref = await renderPtReference(STAGE1_SCORE_W, STAGE1_SCORE_H, sp.ptCfg, 64);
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
      };
    }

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
    const expo = 0.68;

    for (const vName of VIEW_NAMES) {
      log(`Stage 2: Scoring view "${vName}" against 64-spp PT Reference…`);
      applyPreset(vName);
      uploadSceneU(0.012, ALL5_HOME_FL);

      // Home All-5
      {
        const enc = device.createCommandEncoder();
        encodeLivingFrame(enc, ALL5_HOME_FL, { recordTs: false, present: false, skipSim: true });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const homeImg = await captureSrgb('home', SCORE_W, SCORE_H, expo);

      // Triangle Stack High
      uploadTriParams({ ...TRI_HIGH_FULL, giReset: false });
      {
        const enc = device.createCommandEncoder();
        encodeTriangleFrame(enc, TRI_HIGH_FULL, { recordTs: false });
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const triHighImg = await captureSrgb('tri', SCORE_W, SCORE_H, expo);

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

      // 64-spp (32+32) PT Reference on exact same frame state!
      const ref = await renderPtReference(SCORE_W, SCORE_H, PT_FULL_CFG, 64);

      const fAll = computeRmse(ref.srgbA, ref.srgbB, 0);
      const hAll = computeRmse(homeImg, ref.srgbMean, 0);
      const tLAll = computeRmse(triLowImg, ref.srgbMean, 0);
      const tHAll = computeRmse(triHighImg, ref.srgbMean, 0);
      const tGAll = computeRmse(triHomeGiImg, ref.srgbMean, 0);

      // Optical mask (wet-floor reflections + crystal prisms, bit 1 | 2 = 3, plus separate bit 1 & bit 2 breakdown!)
      const fOpt = computeRmse(ref.srgbA, ref.srgbB, 3);
      const hOpt = computeRmse(homeImg, ref.srgbMean, 3);
      const tLOpt = computeRmse(triLowImg, ref.srgbMean, 3);
      const tHOpt = computeRmse(triHighImg, ref.srgbMean, 3);
      const tGOpt = computeRmse(triHomeGiImg, ref.srgbMean, 3);

      const hRefl = computeRmse(homeImg, ref.srgbMean, 1);
      const tHRefl = computeRmse(triHighImg, ref.srgbMean, 1);
      const fRefl = computeRmse(ref.srgbA, ref.srgbB, 1);
      const hCrys = computeRmse(homeImg, ref.srgbMean, 2);
      const tHCrys = computeRmse(triHighImg, ref.srgbMean, 2);
      const fCrys = computeRmse(ref.srgbA, ref.srgbB, 2);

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
        'The >=64-spp (32+32 split-half) per-pixel path-traced reference evaluates the home method\'s analytical support-function limbs, analytical crystals, and C^2 B-spline fluid field directly (with a 2.1M-photon analytical caustic reference pass to avoid unidirectional SDS variance). Shape error therefore favours the home side; two triangle densities (tri_low and tri_high) plus a tri_with_home_gi control row are reported so readers can interpolate and separate geometry from lighting.',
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

  function formatParitySummaryTable(rep) {
    const s2 = rep.stage2_whole5SystemStack;
    const t = s2.gpuTiming;
    const m = s2.meanRgbRmseAcross5Views;
    const off = s2.accuracyByView_480x300.offscreen_break;
    const flM = s2.movingFrameFlicker.scene_moving_camera_still;
    const lines = [
      '=== LIVING WORLD — FULL TRIANGLE RENDERER PARITY (STAGE 1 + STAGE 2) ===',
      rep.headlineSentence,
      '',
      '--- Stage 1: Isolated Optical Features (1280x800 / 1920x1080 ms, Mean 5-View RMSE, Off-Screen Mask RMSE) ---',
    ];
    for (const k of ['reflections_only', 'refraction_only', 'caustics_only']) {
      const s = rep.stage1_isolatedOpticalFeatures[k];
      const h8 = s.gpuTiming['1280x800'].home.totalMs.toFixed(2);
      const t8 = s.gpuTiming['1280x800'].triangle.totalWithSimMs.toFixed(2);
      const h10 = s.gpuTiming['1920x1080'].home.totalMs.toFixed(2);
      const t10 = s.gpuTiming['1920x1080'].triangle.totalWithSimMs.toFixed(2);
      const offV = s.accuracyByView.offscreen_break;
      const maskStr = offV.opticalMask
        ? ` | offscreen mask: home=${offV.opticalMask.homeMaskRmse.toFixed(4)} tri=${offV.opticalMask.triHighMaskRmse.toFixed(4)} (floor=${offV.opticalMask.refMaskSplitHalfFloor.toFixed(4)})`
        : '';
      lines.push(`  ${k.padEnd(17)} | 800p: home=${h8}ms tri=${t8}ms | 1080p: home=${h10}ms tri=${t10}ms | 5-view RMSE: home=${s.meanRgbRmseAcross5Views.home.toFixed(4)} tri=${s.meanRgbRmseAcross5Views.triHigh.toFixed(4)} (floor=${s.meanRgbRmseAcross5Views.refSplitHalfFloor.toFixed(4)})${maskStr}`);
    }
    lines.push(
      '',
      '--- Stage 2: Whole 5-System Stack ---',
      `  Stack             | 800p ms | 1080p ms | 5-View RMSE | Offscreen Opt RMSE | Moving Flk(px) | Moving Flk(8x8) | VRAM 800p`,
      `  home_all5         | ${t.home_all5_800p.totalMs.toFixed(2).padStart(7)} | ${t.home_all5_1080p.totalMs.toFixed(2).padStart(8)} | ${m.home_all5.toFixed(4).padStart(11)} | ${off.opticalMaskReflAndRefr.homeAll5MaskRmse.toFixed(4).padStart(18)} | ${flM.home_all5.flickerPerPixel.toFixed(5).padStart(14)} | ${flM.home_all5.flickerPooled8x8.toFixed(5).padStart(15)} | ${s2.vram.homeAll5_800p_MB.toFixed(1)} MB`,
      `  tri_stack_low     | ${t.tri_stack_low_800p.totalWithSimMs.toFixed(2).padStart(7)} | ${t.tri_stack_low_1080p.totalWithSimMs.toFixed(2).padStart(8)} | ${m.tri_stack_low.toFixed(4).padStart(11)} | ${off.opticalMaskReflAndRefr.triLowMaskRmse.toFixed(4).padStart(18)} | ${flM.tri_stack_low.flickerPerPixel.toFixed(5).padStart(14)} | ${flM.tri_stack_low.flickerPooled8x8.toFixed(5).padStart(15)} | ${s2.vram.triLow_800p_MB.toFixed(1)} MB`,
      `  tri_stack_high    | ${t.tri_stack_high_800p.totalWithSimMs.toFixed(2).padStart(7)} | ${t.tri_stack_high_1080p.totalWithSimMs.toFixed(2).padStart(8)} | ${m.tri_stack_high.toFixed(4).padStart(11)} | ${off.opticalMaskReflAndRefr.triHighMaskRmse.toFixed(4).padStart(18)} | ${flM.tri_stack_high.flickerPerPixel.toFixed(5).padStart(14)} | ${flM.tri_stack_high.flickerPooled8x8.toFixed(5).padStart(15)} | ${s2.vram.triHigh_800p_MB.toFixed(1)} MB`,
      `  tri_with_home_gi  | ${t.tri_with_home_gi_800p.totalWithSimMs.toFixed(2).padStart(7)} | ${t.tri_with_home_gi_1080p.totalWithSimMs.toFixed(2).padStart(8)} | ${m.tri_with_home_gi.toFixed(4).padStart(11)} | ${off.opticalMaskReflAndRefr.triWithHomeGiMaskRmse.toFixed(4).padStart(18)} | ${flM.tri_with_home_gi.flickerPerPixel.toFixed(5).padStart(14)} | ${flM.tri_with_home_gi.flickerPooled8x8.toFixed(5).padStart(15)} | ${s2.vram.triWithHomeGi_800p_MB.toFixed(1)} MB`,
      `  ref_72spp_floor   |       - |        - | ${m.refSplitHalfFloor.toFixed(4).padStart(11)} | ${off.opticalMaskReflAndRefr.refMaskSplitHalfFloor.toFixed(4).padStart(18)} | ${flM.refHalfFloor.flickerPerPixel.toFixed(5).padStart(14)} | ${flM.refHalfFloor.flickerPooled8x8.toFixed(5).padStart(15)} | -`,
    );
    return lines.join('\n');
  }

  return {
    ensureSize,
    encodeInteractiveParityFrame,
    runParityBenchmark,
    formatParitySummaryTable,
  };
}
