// Shaders & math helpers for wild/cone-gloss.html:
// Bet 1 — Analytic Single-Cone Rough Glossy Reflections & 5-Cone Soft AO on Support Maps,
// benchmarked head-to-head against N-spp Monte Carlo GGX + Cosine-Hemisphere AO (1, 4, 16, 64, 256 spp)
// and 1-spp MC + 3-pass Edge-Aware À-Trous Spatial Denoiser on the exact same dynamic G-buffer & G^3 grid.

import { GPU_PHYS_WGSL } from './gpu-physics.js';

// ---- Pure-JS mirrors of the core Bet 1 math (used for Node unit tests & CPU verification) ----
export const PI_JS = Math.PI;

export function circleOverlapCoverageJS(d, rBody, rCone) {
  if (rBody <= 0) return 0;
  if (rCone <= 1e-6) return d <= rBody ? 1 : 0;
  if (d >= rCone + rBody) return 0;
  if (d + rCone <= rBody) return 1;
  if (d + rBody <= rCone) return (rBody * rBody) / (rCone * rCone);
  const r1_2 = rCone * rCone;
  const r2_2 = rBody * rBody;
  const d2 = d * d;
  const cosA = Math.min(1, Math.max(-1, (d2 + r1_2 - r2_2) / (2 * d * rCone)));
  const cosB = Math.min(1, Math.max(-1, (d2 + r2_2 - r1_2) / (2 * d * rBody)));
  const term = Math.max(0, (-d + rCone + rBody) * (d + rCone - rBody) * (d - rCone + rBody) * (d + rCone + rBody));
  const area = r1_2 * Math.acos(cosA) + r2_2 * Math.acos(cosB) - 0.5 * Math.sqrt(term);
  return Math.min(1, Math.max(0, area / (PI_JS * r1_2)));
}

export function ggxConeCoverageJS(dCenter, rBody, sRad) {
  const s = Math.max(sRad, 0.0025);
  const c1 = circleOverlapCoverageJS(dCenter, rBody, s * 0.62);
  const c2 = circleOverlapCoverageJS(dCenter, rBody, s * 1.45);
  const c3 = circleOverlapCoverageJS(dCenter, rBody, s * 3.60);
  return 0.32 * c1 + 0.44 * c2 + 0.24 * c3;
}

// Analytical Smith height-correlated GGX split-sum DFG reflectance (matches integral of F(vdh)*brdfW)
export function ggxEnvBRDFJS(F0, rough, ndv) {
  const a = rough * rough;
  const x = Math.min(1, Math.max(0, 1 - ndv));
  const x5 = x * x * x * x * x;
  const E = Math.min(1, Math.max(0.1, 1.0 - a * (0.28 + 0.3363 * x * x) / (ndv + 0.1462 + 1.3141 * a)));
  const B = x5 * Math.min(1, Math.max(0, 1.0 - a * (1.5453 + 0.9594 * x) / (ndv + 0.35 + a)));
  const A = Math.max(0, E - B);
  return [F0[0] * A + B, F0[1] * A + B, F0[2] * A + B];
}

// Exact 2-query perpendicular support interval [dMin, dMax] along unit uPerp
// for any convex support function `supFn(dir)` centered at `center` with rotation matrix `m0, m1, m2` (rows of world->local).
export function supportPerpExtentJS(supFn, m0, m1, m2, center, ro, rd) {
  const oc = [center[0] - ro[0], center[1] - ro[1], center[2] - ro[2]];
  const t = oc[0] * rd[0] + oc[1] * rd[1] + oc[2] * rd[2];
  const perp = [oc[0] - t * rd[0], oc[1] - t * rd[1], oc[2] - t * rd[2]];
  const perpDist = Math.hypot(perp[0], perp[1], perp[2]);
  let uPerp;
  if (perpDist > 1e-6) {
    uPerp = [perp[0] / perpDist, perp[1] / perpDist, perp[2] / perpDist];
  } else {
    const ax = Math.abs(rd[0]) > 0.7 ? [0, 1, 0] : [1, 0, 0];
    const cx = rd[1] * ax[2] - rd[2] * ax[1];
    const cy = rd[2] * ax[0] - rd[0] * ax[2];
    const cz = rd[0] * ax[1] - rd[1] * ax[0];
    const cl = Math.hypot(cx, cy, cz) || 1;
    uPerp = [cx / cl, cy / cl, cz / cl];
  }
  const uLoc = [
    m0[0] * uPerp[0] + m0[1] * uPerp[1] + m0[2] * uPerp[2],
    m1[0] * uPerp[0] + m1[1] * uPerp[1] + m1[2] * uPerp[2],
    m2[0] * uPerp[0] + m2[1] * uPerp[1] + m2[2] * uPerp[2],
  ];
  const ul = Math.hypot(uLoc[0], uLoc[1], uLoc[2]) || 1;
  uLoc[0] /= ul; uLoc[1] /= ul; uLoc[2] /= ul;
  const sPos = supFn(uLoc);
  const sNeg = supFn([-uLoc[0], -uLoc[1], -uLoc[2]]);
  const extPos = sPos[0] * uLoc[0] + sPos[1] * uLoc[1] + sPos[2] * uLoc[2];
  const extNeg = sNeg[0] * uLoc[0] + sNeg[1] * uLoc[1] + sNeg[2] * uLoc[2];
  const dMin = perpDist + extNeg;
  const dMax = perpDist + extPos;
  const rBody = Math.max(0.5 * (dMax - dMin), 1e-4);
  const dCenter = Math.abs(0.5 * (dMin + dMax));
  return { t, perpDist, uPerp, dMin, dMax, rBody, dCenter };
}

// ---- Physics Stir (keeps dynamic pile moving inside the gallery stage, leaving a clear foreground roughness apron) ----
export const SHADER_STIR = /* wgsl */`
struct StirU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  strength: f32, zFront: f32, pad1: f32, pad2: f32,
};
struct Body {
  pos_r: vec4f,
  quat: vec4f,
  vel_im: vec4f,
  ang_iI: vec4f,
  shape: vec4f,
  w_bnd: vec4f,
  col_pad: vec4f,
};
@group(0) @binding(0) var<uniform> u: StirU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;

@compute @workgroup_size(64)
fn csStir(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  b.col_pad.w = 0.;
  if (u.strength <= 0.) { bodies[i] = b; return; }

  let p = b.pos_r.xyz;
  let H = u.half;
  let zCtr = -H * 0.16;
  let px = p.x;
  let pz = p.z - zCtr;
  let r2 = px * px + pz * pz;
  let r = sqrt(max(r2, 1e-4));
  let invR = 1. / r;
  let tang = vec3f(-pz * invR, 0., px * invR);
  let radDir = vec3f(px * invR, 0., pz * invR);
  let ang = atan2(pz, px);
  let swirlSign = sin(u.time * 0.26);
  let wave = sin(ang * 2. - u.time * 1.35 + f32(i % 7u) * 0.17);
  let lowMask = clamp(1. - p.y / max(H * 0.5, 3.2), 0., 1.);
  let radialMask = clamp(r / (H * 0.8), 0.12, 1.);

  var acc = tang * (u.strength * (0.72 + 0.42 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
  let ringTarget = H * (0.42 + 0.18 * sin(u.time * 0.55 + f32(i % 13u)));
  acc += radDir * clamp((ringTarget - r) * 0.32, -1.5, 1.5) * lowMask;
  let lift = max(0., wave - 0.38) * u.strength * 0.78 * clamp(1. - p.y / max(H * 0.28, 2.0), 0., 1.);
  acc.y += lift;
  if (p.z > u.zFront - 1.2) {
    acc.z -= (p.z - (u.zFront - 1.2)) * 4.5;
  }

  var v = b.vel_im.xyz + acc * u.dt;
  let maxSpd = 5.8;
  let sp = length(v);
  if (sp > maxSpd) { v *= maxSpd / sp; }
  b.vel_im = vec4f(v, b.vel_im.w);
  bodies[i] = b;
}
`;

// ---- Physics Prep with live Minkowski morphing + workgroup-reduced maxR & maxY ----
export const SHADER_PREP = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>;

var<workgroup> shMaxR: array<f32, 64>;
var<workgroup> shMaxY: array<f32, 64>;

@compute @workgroup_size(64)
fn csPrep(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = id.x;
  let tid = lid.x;
  var locR = 0.;
  var locY = 0.;
  if (i < u32(u.nBodies)) {
    var b = bodies[i];
    let mm = i32(b.shape.z);
    if (mm == 0 && b.col_pad.w >= 1.) {
      locR = max(b.pos_r.w, 0.);
      locY = max(b.pos_r.y + b.pos_r.w, 0.);
    } else {
      b.vel_im.y -= u.gravity * u.dt;
      var wa = b.w_bnd.x;
      var wb = b.w_bnd.y;
      if (mm == 4) {
        let sVal = 0.5 + 0.5 * sin(u.time * 1.45 + b.shape.w);
        wa = 1. - sVal;
        wb = sVal;
      }
      b.pos_r.w = wa * b.w_bnd.z + wb * b.w_bnd.w;
      locR = max(b.pos_r.w, 0.);
      locY = max(b.pos_r.y + max(b.vel_im.y, 0.) * u.dt + b.pos_r.w, 0.);
      bodies[i] = b;
      parts[i] = writePartFromBody(b, wa, wb);
    }
  }
  shMaxR[tid] = locR;
  shMaxY[tid] = locY;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) {
    if (tid < st) {
      shMaxR[tid] = max(shMaxR[tid], shMaxR[tid + st]);
      shMaxY[tid] = max(shMaxY[tid], shMaxY[tid + st]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    atomicMax(&cnts[3], bitcast<u32>(shMaxR[0]));
    atomicMax(&cnts[4], bitcast<u32>(shMaxY[0]));
  }
}
`;

export const SHADER_INDIRECT = /* wgsl */`
struct IndCfg { maxPairs: u32, maxContacts: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> cnts: array<u32>;
@group(0) @binding(1) var<storage, read_write> ind: array<u32>;
@group(0) @binding(2) var<uniform> cfg: IndCfg;
@compute @workgroup_size(1)
fn csPrepInd() {
  let p = min(cnts[0], cfg.maxPairs);
  let e = min(cnts[1], cfg.maxPairs);
  let c = min(cnts[2], cfg.maxContacts);
  ind[0] = (p + 63u) / 64u; ind[1] = 1u; ind[2] = 1u;
  ind[3] = (e + 63u) / 64u; ind[4] = 1u; ind[5] = 1u;
  ind[6] = (c + 63u) / 64u; ind[7] = 1u; ind[8] = 1u;
}
`;

// ---- Generalized G^3 Spatial Grid (32^3 or 48^3) + 16^3 dilated coarse occupancy + fitted Y bounds + broad phase ----
export const SHADER_GRID = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, zFrontBits: u32 };
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(10) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> gridIdx: array<u32>;
@group(0) @binding(11) var<storage, read_write> gridPosR: array<vec4f>;
@group(0) @binding(12) var<uniform> gcfg: GridCfg;
@group(0) @binding(13) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(14) var<storage, read_write> coarseOcc: array<atomic<u32>, 128>;
@group(0) @binding(15) var<storage, read_write> gridMeta: array<vec4f, 2>;

fn smapBuf(layer: i32, n: vec3f) -> vec3f {
  ${useTex ? 'let x = octEnc(n) * f32(S - 1); return textureSampleLevel(maps, smp, (x + .5) / f32(S), layer, 0.).xyz;' : `
  let x = octEnc(n) * f32(S - 1); let i = min(vec2i(floor(x)), vec2i(S - 2)); let f = x - vec2f(i);
  let k = (layer * S + i.y) * S + i.x;
  return mix(mix(maps[k].xyz, maps[k + 1].xyz, f.x), mix(maps[k + S].xyz, maps[k + S + 1].xyz, f.x), f.y);`}
}
fn supPart(P: Part, n: vec3f) -> vec3f {
  if (P.a.y < 0.5 && P.w.y <= 0.) { return n * P.a.x; }
  var x = smapBuf(i32(P.a.y), n) * P.w.x;
  if (P.w.y > 0.) { x += smapBuf(i32(P.a.z), n) * P.w.y; }
  return x;
}
fn wsupPart(P: Part, origin: vec3f, d: vec3f) -> vec3f {
  let x = supPart(P, normalize(vec3f(dot(P.m0.xyz, d), dot(P.m1.xyz, d), dot(P.m2.xyz, d))));
  return P.m0.xyz * x.x + P.m1.xyz * x.y + P.m2.xyz * x.z + (vec3f(P.m0.w, P.m1.w, P.m2.w) - origin);
}
fn gridCellSizeXZ() -> f32 {
  let maxR = max(bitcast<f32>(atomicLoad(&cnts[3])), 0.38);
  return max(max(2. * maxR + MARGIN + 1e-3, (2. * u.half) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = max(bitcast<f32>(atomicLoad(&cnts[3])), 0.38);
  let maxY = max(bitcast<f32>(atomicLoad(&cnts[4])), 1.5);
  return max(max(2. * maxR + MARGIN + 1e-3, (maxY + 0.5) / f32(gcfg.gridG)), 0.5);
}
fn bodyCell(p: vec3f, csXZ: f32, csY: f32) -> vec3i {
  let o = vec3f(-u.half, 0., -u.half);
  return clamp(vec3i(floor((p - o) / vec3f(csXZ, csY, csXZ))), vec3i(0), vec3i(i32(gcfg.gridG) - 1));
}
fn cellFlat(c: vec3i) -> u32 {
  let G = i32(gcfg.gridG);
  return u32((c.z * G + c.y) * G + c.x);
}

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  let P = parts[i];
  let c = bodyCell(vec3f(P.m0.w, P.m1.w, P.m2.w), gridCellSizeXZ(), gridCellSizeY());
  atomicAdd(&gridCounts[cellFlat(c)], 1u);
}

var<workgroup> shScan: array<u32, 256>;
@compute @workgroup_size(256)
fn csScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let inB = idx < gcfg.nCells;
  let safeIdx = select(0u, idx, inB);
  let cnt = select(0u, atomicLoad(&gridCounts[safeIdx]), inB);
  shScan[tid] = cnt;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let srcIdx = select(0u, tid - off, tid >= off);
    let val = select(0u, shScan[srcIdx], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let prevIdx = select(0u, tid - 1u, tid > 0u);
  let excl = select(0u, shScan[prevIdx], tid > 0u);
  if (inB) {
    gridCells[idx] = vec2u(excl, cnt);
  }
  if (tid == 255u) {
    blockSums[wid.x] = shScan[255u];
  }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = gcfg.numBlocks;
  let lo = tid * 4u;
  var accS = 0u;
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) { accS += blockSums[bi]; }
  }
  shScan[tid] = accS;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let srcIdx = select(0u, tid - off, tid >= off);
    let val = select(0u, shScan[srcIdx], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let prevIdx = select(0u, tid - 1u, tid > 0u);
  var acc = select(0u, shScan[prevIdx], tid > 0u);
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) {
      let cur = blockSums[bi];
      blockSums[bi] = acc;
      acc += cur;
    }
  }
}

@compute @workgroup_size(256)
fn csScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = wid.x * 256u + lid.x;
  if (idx >= gcfg.nCells) { return; }
  let base = blockSums[wid.x];
  let gc = gridCells[idx];
  let start = gc.x + base;
  gridCells[idx] = vec2u(start, gc.y);
  atomicStore(&gridCursors[idx], start);
  if (gc.y > 0u) {
    let G = i32(gcfg.gridG);
    let coarseS = max((G + 15) / 16, 1);
    let CG = (G + coarseS - 1) / coarseS;
    let cx = i32(idx % u32(G));
    let tmp = idx / u32(G);
    let cy = i32(tmp % u32(G));
    let cz = i32(tmp / u32(G));
    let qx0 = max(cx - 1, 0) / coarseS; let qx1 = min(cx + 1, G - 1) / coarseS;
    let qy0 = max(cy - 1, 0) / coarseS; let qy1 = min(cy + 1, G - 1) / coarseS;
    let qz0 = max(cz - 1, 0) / coarseS; let qz1 = min(cz + 1, G - 1) / coarseS;
    for (var qz = qz0; qz <= qz1; qz++) {
      for (var qy = qy0; qy <= qy1; qy++) {
        for (var qx = qx0; qx <= qx1; qx++) {
          let qIdx = u32((qz * CG + qy) * CG + qx);
          atomicOr(&coarseOcc[qIdx >> 5u], 1u << (qIdx & 31u));
        }
      }
    }
  }
}

@compute @workgroup_size(64)
fn csGridFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let c = bodyCell(pi, gridCellSizeXZ(), gridCellSizeY());
  let slot = atomicAdd(&gridCursors[cellFlat(c)], 1u);
  gridIdx[slot] = i;
  gridPosR[slot] = vec4f(pi, select(P.a.x, -P.a.x, P.col.w > .5));
}

@compute @workgroup_size(1)
fn csGridMeta() {
  let G = i32(gcfg.gridG);
  let csXZ = gridCellSizeXZ();
  let csY = gridCellSizeY();
  let maxR = max(bitcast<f32>(atomicLoad(&cnts[3])), 0.38);
  let maxY = max(bitcast<f32>(atomicLoad(&cnts[4])), 1.5);
  let pileMaxY = min(f32(G) * csY, max(maxY + max(0.75, 2. * maxR), csY));
  let coarseS = f32(max((G + 15) / 16, 1));
  gridMeta[0] = vec4f(-u.half, 0., -u.half, csXZ);
  gridMeta[1] = vec4f(csY, pileMaxY, maxR, coarseS);
}

@compute @workgroup_size(64)
fn csGridBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(u.nBodies);
  if (i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let isBallI = P.a.y < 0.5 && P.w.y <= 0.;
  let asleepI = P.col.w > .5;
  let H = u.half;
  let zFront = bitcast<f32>(gcfg.zFrontBits);
  let maxC = u32(u.maxContacts);
  if (!asleepI) {
    var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
    var wD = array<f32, 5>(0., -H, -H, -H, -zFront);
    var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
    for (var wi = 0; wi < 5; wi++) {
      let wn = wN[wi]; let wd = wD[wi];
      if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
      if (isBallI) {
        let pt = pi - wn * ri;
        let depth = wd - dot(pt, wn);
        if (depth > -MARGIN) {
          let slot = atomicAdd(&cnts[2], 1u);
          if (slot < maxC) { contacts[slot] = Contact(-1, i32(i), depth, 0., vec4f(wn, 0.), vec4f(pt, 0.)); }
        }
        continue;
      }
      let down = -wn;
      let e1 = normalize(cross(down, select(vec3f(1.,0.,0.), vec3f(0.,1.,0.), abs(down.x) > .7)));
      let e2 = cross(down, e1);
      for (var ti = 0; ti < 4; ti++) {
        let dir = normalize(down + e1 * tilts[ti].x + e2 * tilts[ti].y);
        let pt = wsupPart(P, vec3f(0.), dir);
        let depth = wd - dot(pt, wn);
        if (depth > -MARGIN) {
          let slot = atomicAdd(&cnts[2], 1u);
          if (slot < maxC) { contacts[slot] = Contact(-1, i32(i), depth, 0., vec4f(wn, 0.), vec4f(pt, 0.)); }
        }
      }
    }
  }
  let c0 = bodyCell(pi, gridCellSizeXZ(), gridCellSizeY());
  let G = i32(gcfg.gridG);
  let maxP = u32(u.maxPairs);
  let x0 = max(c0.x - 1, 0); let x1 = min(c0.x + 1, G - 1);
  let y0 = max(c0.y - 1, 0); let y1 = min(c0.y + 1, G - 1);
  let z0 = max(c0.z - 1, 0); let z1 = min(c0.z + 1, G - 1);
  for (var cz = z0; cz <= z1; cz++) {
    for (var cy = y0; cy <= y1; cy++) {
      for (var cx = x0; cx <= x1; cx++) {
        let gc = gridCells[cellFlat(vec3i(cx, cy, cz))];
        let end = gc.x + gc.y;
        for (var t = gc.x; t < end; t++) {
          let j = gridIdx[t];
          if (j <= i) { continue; }
          let pr = gridPosR[t];
          if (asleepI && pr.w < 0.) { continue; }
          let dv = pr.xyz - pi;
          let rj = abs(pr.w);
          let rSum = ri + rj;
          let rLim = rSum + MARGIN;
          let d2 = dot(dv, dv);
          if (d2 <= rLim * rLim) {
            if (isBallI && (parts[j].a.y < 0.5 && parts[j].w.y <= 0.)) {
              let dist = sqrt(max(d2, 1e-12));
              let nv = select(vec3f(0., 1., 0.), dv / dist, dist > 1e-5);
              let depth = rSum - dist;
              let pt = pi + nv * (ri - 0.5 * depth);
              let slot = atomicAdd(&cnts[2], 1u);
              if (slot < maxC) { contacts[slot] = Contact(i32(i), i32(j), depth, 0., vec4f(nv, 0.), vec4f(pt, 0.)); }
            } else {
              let slot = atomicAdd(&cnts[0], 1u);
              if (slot < maxP) { pairs[slot] = vec2u(i, j); }
            }
          }
        }
      }
    }
  }
}
`;

// ---- 64^2 24-bit Shadow Tile Binner (direct sun soft shadows) ----
export const SHADER_SHADOW_BIN = /* wgsl */`
struct ShBinU {
  sun: vec4f,
  uAx: vec4f,
  vAx: vec4f,
  opt: vec4f,
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };

@group(0) @binding(0) var<uniform> sb: ShBinU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read_write> shTmp: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> shMeta: array<vec4f, 4>;
@group(0) @binding(4) var<storage, read_write> shCounts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> shCursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> shList: array<u32>;

var<workgroup> shR0: array<f32, 256>;
var<workgroup> shR1: array<f32, 256>;
var<workgroup> shR2: array<f32, 256>;
var<workgroup> shR3: array<f32, 256>;
var<workgroup> shR4: array<f32, 256>;
var<workgroup> shR5: array<f32, 256>;
var<workgroup> shScanU: array<u32, 256>;

@compute @workgroup_size(256)
fn csShBounds(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let n = u32(sb.uAx.w);
  let G = u32(sb.vAx.w);
  let nCells = G * G;
  for (var t = tid; t < nCells; t += 256u) { atomicStore(&shCounts[t], 0u); }

  var yMin = 0.;
  for (var i = tid; i < n; i += 256u) {
    let P = parts[i];
    yMin = min(yMin, P.m1.w - P.a.x);
  }
  shR0[tid] = yMin;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (tid < st) { shR0[tid] = min(shR0[tid], shR0[tid + st]); }
    workgroupBarrier();
  }
  let gYMin = shR0[0];

  var uMin = 1e9; var uMax = -1e9; var vMin = 1e9; var vMax = -1e9;
  var zMin = 1e9; var zMax = -1e9;
  let amp = sb.sun.w; let invLy = sb.opt.y;
  for (var i = tid; i < n; i += 256u) {
    let P = parts[i];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rw = P.a.x;
    let maxT = max(0., (c.y + rw - gYMin) * invLy) + rw;
    let r = rw + amp * maxT * 1.08 + 0.02;
    let cu = dot(c, sb.uAx.xyz);
    let cv = dot(c, sb.vAx.xyz);
    let zHi = dot(c, sb.sun.xyz) + rw + 1e-3;
    shTmp[i] = vec4f(cu, cv, r, zHi);
    uMin = min(uMin, cu - r); uMax = max(uMax, cu + r);
    vMin = min(vMin, cv - r); vMax = max(vMax, cv + r);
    zMin = min(zMin, zHi); zMax = max(zMax, zHi);
  }
  shR0[tid] = uMin; shR1[tid] = uMax; shR2[tid] = vMin; shR3[tid] = vMax;
  shR4[tid] = zMin; shR5[tid] = zMax;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (tid < st) {
      shR0[tid] = min(shR0[tid], shR0[tid + st]);
      shR1[tid] = max(shR1[tid], shR1[tid + st]);
      shR2[tid] = min(shR2[tid], shR2[tid + st]);
      shR3[tid] = max(shR3[tid], shR3[tid + st]);
      shR4[tid] = min(shR4[tid], shR4[tid + st]);
      shR5[tid] = max(shR5[tid], shR5[tid + st]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let invU = f32(G) / max(shR1[0] - shR0[0], 1e-3);
    let invV = f32(G) / max(shR3[0] - shR2[0], 1e-3);
    let zSpan = max(shR5[0] - shR4[0], 1e-3);
    shMeta[0] = vec4f(sb.uAx.xyz, shR0[0]);
    shMeta[1] = vec4f(sb.vAx.xyz, shR2[0]);
    shMeta[2] = vec4f(invU, invV, f32(G), sb.opt.z);
    shMeta[3] = vec4f(shR4[0], 255. / zSpan, shR5[0], 1.);
  }
}

@compute @workgroup_size(64)
fn csShCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(sb.uAx.w)) { return; }
  let t = shTmp[i];
  let m0 = shMeta[0]; let m1 = shMeta[1]; let m2 = shMeta[2];
  let G = i32(m2.z); let invU = m2.x; let invV = m2.y;
  let cellU = 1. / invU; let cellV = 1. / invV;
  let r = t.z; let r2 = r * r;
  let x0 = clamp(i32(floor((t.x - r - m0.w) * invU)), 0, G - 1);
  let x1 = clamp(i32(floor((t.x + r - m0.w) * invU)), 0, G - 1);
  let y0 = clamp(i32(floor((t.y - r - m1.w) * invV)), 0, G - 1);
  let y1 = clamp(i32(floor((t.y + r - m1.w) * invV)), 0, G - 1);
  for (var y = y0; y <= y1; y++) {
    let by0 = m1.w + f32(y) * cellV;
    let dy = t.y - clamp(t.y, by0, by0 + cellV);
    let dy2 = dy * dy;
    if (dy2 > r2) { continue; }
    let row = y * G;
    for (var x = x0; x <= x1; x++) {
      let bx0 = m0.w + f32(x) * cellU;
      let dx = t.x - clamp(t.x, bx0, bx0 + cellU);
      if (dx * dx + dy2 <= r2) { atomicAdd(&shCounts[u32(row + x)], 1u); }
    }
  }
}

@compute @workgroup_size(256)
fn csShScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let G = u32(sb.vAx.w);
  let nCells = G * G;
  let chunk = (nCells + 255u) / 256u;
  let lo = tid * chunk;
  let hi = min(lo + chunk, nCells);
  var sTot = 0u;
  for (var k = lo; k < hi; k++) { sTot += atomicLoad(&shCounts[k]); }
  shScanU[tid] = sTot;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let srcIdx = select(0u, tid - off, tid >= off);
    let val = select(0u, shScanU[srcIdx], tid >= off);
    workgroupBarrier();
    shScanU[tid] += val;
    workgroupBarrier();
  }
  let prevIdx = select(0u, tid - 1u, tid > 0u);
  var acc = select(0u, shScanU[prevIdx], tid > 0u);
  let maxRefs = u32(sb.opt.x);
  for (var k = lo; k < hi; k++) {
    let c = atomicLoad(&shCounts[k]);
    let start = min(acc, maxRefs);
    let avail = min(c, maxRefs - start);
    shGrid[k] = vec2u(start, avail);
    atomicStore(&shCursors[k], start);
    acc += c;
  }
}

@compute @workgroup_size(64)
fn csShFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(sb.uAx.w)) { return; }
  let t = shTmp[i];
  let m0 = shMeta[0]; let m1 = shMeta[1]; let m2 = shMeta[2]; let m3 = shMeta[3];
  let G = i32(m2.z); let invU = m2.x; let invV = m2.y;
  let cellU = 1. / invU; let cellV = 1. / invV;
  let r = t.z; let r2 = r * r;
  let zq = u32(clamp(floor((t.w - m3.x) * m3.y), 0., 255.));
  let packed = (zq << 24u) | (i & 0xffffffu);
  let x0 = clamp(i32(floor((t.x - r - m0.w) * invU)), 0, G - 1);
  let x1 = clamp(i32(floor((t.x + r - m0.w) * invU)), 0, G - 1);
  let y0 = clamp(i32(floor((t.y - r - m1.w) * invV)), 0, G - 1);
  let y1 = clamp(i32(floor((t.y + r - m1.w) * invV)), 0, G - 1);
  let maxRefs = u32(sb.opt.x);
  for (var y = y0; y <= y1; y++) {
    let by0 = m1.w + f32(y) * cellV;
    let dy = t.y - clamp(t.y, by0, by0 + cellV);
    let dy2 = dy * dy;
    if (dy2 > r2) { continue; }
    let row = y * G;
    for (var x = x0; x <= x1; x++) {
      let bx0 = m0.w + f32(x) * cellU;
      let dx = t.x - clamp(t.x, bx0, bx0 + cellU);
      if (dx * dx + dy2 <= r2) {
        let slot = atomicAdd(&shCursors[u32(row + x)], 1u);
        if (slot < maxRefs) { shList[slot] = packed; }
      }
    }
  }
}
`;

// ---- Shared WGSL Core: Uniforms, Support Maps, GGX BRDF, Studio Environment, 2-Query Cone Coverage, Grid Ray Tracer ----
export const COMMON_WGSL = (S, useTex) => /* wgsl */`
struct ConeU {
  pos: vec4f,      // camPos.xyz, panelShiftX
  right: vec4f,    // right.xyz, tan*aspect
  up: vec4f,       // up.xyz, tan
  fwd: vec4f,      // fwd.xyz, softAmp
  view: vec4f,     // w, h, nBodies, shadowOn
  sun: vec4f,      // sunDir.xyz, HALF
  shU: vec4f,
  shV: vec4f,
  shInfo: vec4f,   // invU, invV, G, enabled
  shZ: vec4f,      // zMin, zScale, zMax, useZ
  grid: vec4f,     // originX, originY, originZ, cellSizeXZ
  gridY: vec4f,    // cellSizeY, pileMaxY, maxR, coarseS
  params: vec4f,   // gridG, roughOverride (<0 = ramp), frameIdx, spp
  opt: vec4f,      // viewMode, splitX, sampleStart, totalSpp
  coarseOcc: array<vec4u, 32>,
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_met: vec4f, alb_rough: vec4f };
struct Hit  { t: f32, n: vec3f, ok: bool };
struct TraceRes { t: f32, n: vec3f, id: i32 };

const S_MAP = ${S};
const PI = 3.14159265359;
const AO_RANGE = 3.5;

@group(0) @binding(0) var<uniform> u: ConeU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(3) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}

fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
}
fn smap(layer: i32, n: vec3f) -> vec3f {
  let x = octEnc(n) * f32(S_MAP - 1);
  ${useTex ? 'return textureSampleLevel(maps, smp, (x + .5) / f32(S_MAP), layer, 0.).xyz;' : `
  let i = min(vec2i(floor(x)), vec2i(S_MAP - 2)); let f = x - vec2f(i);
  let k = (layer * S_MAP + i.y) * S_MAP + i.x;
  return mix(mix(maps[k].xyz, maps[k + 1].xyz, f.x), mix(maps[k + S_MAP].xyz, maps[k + S_MAP + 1].xyz, f.x), f.y);`}
}
fn isBall(P: Part) -> bool { return P.a.y < 0.5 && P.w.y <= 0.; }
fn sup(pi: i32, n: vec3f) -> vec3f {
  let P = parts[pi];
  if (isBall(P)) { return n * P.a.x; }
  var x = smap(i32(P.a.y), n) * P.w.x;
  if (P.w.y > 0.) { x += smap(i32(P.a.z), n) * P.w.y; }
  return x;
}
fn perp2d(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cr2d(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri2d(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cr2d(a, b); let s2 = cr2d(b, c); let s3 = cr2d(c, a);
  return (s1 >= 0. && s2 >= 0. && s3 >= 0.) || (s1 <= 0. && s2 <= 0. && s3 <= 0.);
}
fn segDist(a: vec3f, b: vec3f) -> f32 {
  let ab = b - a; let l2 = dot(ab, ab);
  return length(a + ab * select(0., clamp(-dot(a, ab) / max(l2, 1e-14), 0., 1.), l2 > 1e-14));
}

fn raySphere(ro: vec3f, rd: vec3f, c: vec3f, r: f32) -> Hit {
  let oc = ro - c;
  let b = dot(oc, rd);
  let disc = b * b - (dot(oc, oc) - r * r);
  if (disc < 0.) { return Hit(0., vec3f(0.), false); }
  let sq = sqrt(disc);
  var t = -b - sq;
  if (t <= 1e-4) {
    t = -b + sq;
    if (t <= 1e-4) { return Hit(0., vec3f(0.), false); }
  }
  let p = ro + t * rd;
  return Hit(t, normalize(p - c), true);
}

fn partHit(pi: i32, ro: vec3f, rd: vec3f) -> Hit {
  let P = parts[pi];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let rb = P.a.x;
  if (isBall(P)) { return raySphere(ro, rd, c, rb); }

  var r: Hit; r.ok = false; r.t = 1e9; r.n = vec3f(0., 1., 0.);
  let oc = ro - c;
  let o = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = normalize(vec3f(dot(P.m0.xyz, rd), dot(P.m1.xyz, rd), dot(P.m2.xyz, rd)));
  let bq = dot(o, d);
  if (bq > rb || dot(o, o) - bq * bq > rb * rb) { return r; }
  let e1 = normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7)));
  let e2 = cross(d, e1);
  var w = vec2f(dot(o, e1), dot(o, e2)); if (dot(w, w) < 1e-12) { w = vec2f(1., 0.); }
  var dA = normalize(w.x * e1 + w.y * e2); var A = sup(pi, dA); var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.) { return r; }
  w = -a; if (dot(w, w) < 1e-14) { w = vec2f(1., 0.); }
  var dB = normalize(w.x * e1 + w.y * e2); var B = sup(pi, dB); var b = vec2f(dot(B - o, e1), dot(B - o, e2));
  if (dot(b, w) < 0.) { return r; }
  var C = A; var cc = a; var dC = dA; var found = false;
  for (var k = 0; k < 12; k++) {
    w = perp2d(b - a); if (dot(w, a) > 0.) { w = -w; }
    if (dot(w, w) < 1e-16) { return r; }
    dC = normalize(w.x * e1 + w.y * e2); C = sup(pi, dC); cc = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(cc, w) < 0.) { return r; }
    var q = perp2d(cc - a); if (dot(q, b - a) > 0.) { q = -q; }
    if (dot(q, a) < 0.) { b = cc; B = C; dB = dC; continue; }
    q = perp2d(cc - b); if (dot(q, a - b) > 0.) { q = -q; }
    if (dot(q, b) < 0.) { a = cc; A = C; dA = dC; continue; }
    found = true; break;
  }
  if (!found) { return r; }
  var n = -d; var tl = -1e9; var tp = 1e9; var lastMd = -1.; let tol = 1e-4 * rb;
  for (var it = 0; it <= 24; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    m /= ml; let md = min(dot(m, d), -1e-6); lastMd = md; tp = dot(m, A - o) / md;
    if (it == 24 && tl > -1e8) { break; }
    let X = sup(pi, m); let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == 24) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri2d(x, a, b)) { C = X; cc = x; dC = m; } else if (inTri2d(x, b, cc)) { A = X; a = x; dA = m; } else { B = X; b = x; dB = m; }
  }
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > .97 && tp - tl > 2e-5 * rb) {
    let q = (cr2d(b, cc) * dA + cr2d(cc, a) * dB + cr2d(a, b) * dC) * sign(cr2d(b, cc) + cr2d(cc, a) + cr2d(a, b));
    if (dot(q, q) > 1e-30) { n = normalize(q); }
  }
  if (tp >= 1e8 || tp <= 1e-4) { return r; }
  var tHit = tp;
  if (tl > -1e8 && tp - tl < 8. * tol / -lastMd) { tHit = .5 * (tp + tl); }
  if (tHit <= 1e-4) { return r; }
  r.t = tHit;
  r.n = normalize(P.m0.xyz * n.x + P.m1.xyz * n.y + P.m2.xyz * n.z);
  r.ok = true;
  return r;
}

fn shadowPart(pi: i32, ro: vec3f, l: vec3f, amp: f32) -> f32 {
  let P = parts[pi];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let oc = ro - c;
  let b = dot(oc, l);
  let rb = P.a.x;
  let tc0 = -b;
  if (tc0 + rb <= 0.) { return 1.; }
  let penBound = amp * max(tc0 + rb, 0.);
  let perp2 = max(dot(oc, oc) - b * b, 0.);
  let rTot = rb + penBound;
  if (perp2 >= rTot * rTot) { return 1.; }
  if (isBall(P)) {
    if (amp <= 0.) { return 0.; }
    let dist = sqrt(perp2) - rb;
    let hw = amp * max(tc0, 0.);
    if (hw <= 1e-5) { return select(1., 0., dist <= 0.); }
    return smoothstep(-hw, hw, dist);
  }
  let rCore = 0.46 * rb - penBound;
  if (tc0 > rb && rCore > 0. && perp2 <= rCore * rCore) { return 0.; }
  if (amp <= 0.) { return select(1., 0., partHit(pi, ro, l).ok); }
  let ol = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = vec3f(dot(P.m0.xyz, l), dot(P.m1.xyz, l), dot(P.m2.xyz, l));
  let s0 = -ol - dot(-ol, d) * d;
  var e = select(normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))), normalize(s0), dot(s0, s0) > 1e-12);
  let A0 = sup(pi, e);
  var s = A0 - ol; var ta = dot(s, d); var fa = s - ta * d;
  var bestLo = dot(-fa, e);
  if (bestLo >= penBound) { return 1.; }
  let d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - ol; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e));
  if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 6; k++) {
    let ab = fb - fa; let ab2 = dot(ab, ab);
    let uu = select(0., clamp(dot(-fa, ab) / max(ab2, 1e-14), 0., 1.), ab2 > 1e-14);
    let cp = fa + uu * ab; let tc = mix(ta, tb, uu); let dUp = length(cp);
    tBest = tc;
    if (dUp <= 1e-6) { best = 0.; break; }
    e = -cp / dUp;
    s = sup(pi, e) - ol; let tcc = dot(s, d); let fc = s - tcc * d;
    let dLo = dot(-fc, e);
    bestLo = max(bestLo, dLo);
    if (bestLo >= penBound) { return 1.; }
    if (dUp - dLo < 4e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}

// ---- Studio Gallery Environment (exact + analytically cone-prefiltered) ----
fn envCol(d: vec3f) -> vec3f {
  let L = normalize(u.sun.xyz);
  let tY = clamp(d.y * 1.15 + 0.12, 0., 1.);
  var sky = mix(vec3f(0.16, 0.19, 0.25), vec3f(0.05, 0.08, 0.16), tY);
  // Warm overhead gallery softbox key aligned with sun
  let sunCos = max(dot(d, L), 0.);
  sky += vec3f(1.45, 1.32, 1.12) * smoothstep(0.93, 0.985, sunCos);
  sky += vec3f(0.32, 0.28, 0.24) * pow(sunCos, 10.);
  // Cool architectural side strip light
  let stripD = normalize(vec3f(-0.72, 0.56, -0.40));
  let stripCos = max(dot(d, stripD), 0.);
  sky += vec3f(0.45, 0.68, 1.05) * smoothstep(0.90, 0.97, stripCos);
  // Subtle horizon studio band
  let horiz = exp(-abs(d.y) * 9.0);
  sky += vec3f(0.10, 0.11, 0.14) * horiz;
  return sky;
}

fn envColCone(d: vec3f, rough: f32, ndv: f32) -> vec3f {
  let L = normalize(u.sun.xyz);
  let alpha = rough * rough;
  let sAng = clamp((0.95 + 1.0 * ndv) * alpha, 0.001, 0.85);
  let blurY = clamp(d.y * 1.15 + 0.12, 0., 1.);
  let skyBase = mix(vec3f(0.16, 0.19, 0.25), vec3f(0.05, 0.08, 0.16), blurY);
  var sky = mix(skyBase, vec3f(0.10, 0.13, 0.20), clamp(sAng * 0.40, 0., 0.50));

  // Softbox key: exact smoothstep(0.93, 0.985) as rough -> 0, analytically convolved via ggxConeCoverage when rough
  let sunCos = clamp(dot(d, L), -1., 1.);
  let sunAng = acos(sunCos);
  let kBlend = smoothstep(0.01, 0.08, sAng);
  let ke = mix(smoothstep(0.93, 0.985, sunCos), ggxConeCoverage(sunAng, 0.275, sAng), kBlend);
  sky += vec3f(1.45, 1.32, 1.12) * ke;
  let haloP = 10.0 / (1.0 + 18.0 * sAng * sAng);
  sky += vec3f(0.32, 0.28, 0.24) * pow(max(sunCos, 0.), haloP) * (haloP / 10.0);

  // Cool architectural side strip light: exact smoothstep(0.90, 0.97) as rough -> 0, cone-convolved when rough
  let stripD = normalize(vec3f(-0.72, 0.56, -0.40));
  let stCos = clamp(dot(d, stripD), -1., 1.);
  let stAng = acos(stCos);
  let ste = mix(smoothstep(0.90, 0.97, stCos), ggxConeCoverage(stAng, 0.350, sAng), kBlend);
  sky += vec3f(0.45, 0.68, 1.05) * ste;

  let horizK = 9.0 / (1.0 + 12.0 * sAng);
  sky += vec3f(0.10, 0.11, 0.14) * exp(-abs(d.y) * horizK) * (horizK / 9.0);
  return sky;
}

// ---- Gallery Brushed-Metal Variable-Roughness Floor ----
fn floorProps(p: vec3f) -> vec4f {
  // Returns rgb = albedo, w = roughness (left-to-right ramp 0.025 -> 0.45 across gallery arena!)
  let H = u.sun.w;
  let inGallery = max(abs(p.x), abs(p.z)) <= H * 1.32;
  let tx = clamp((p.x + H * 1.05) / (2.1 * H), 0., 1.);
  // Subtle gallery metal slab pattern + fine brushed streaks
  let gx = abs(fract(p.x * 0.25) - 0.5);
  let gz = abs(fract(p.z * 0.25) - 0.5);
  let seam = smoothstep(0.47, 0.495, max(gx, gz));
  let brush = 0.96 + 0.04 * sin(p.z * 38.0 + sin(p.x * 3.5) * 1.2);
  let tile = (floor(p.x * 0.25) + floor(p.z * 0.25)) - 2. * floor((floor(p.x * 0.25) + floor(p.z * 0.25)) * 0.5);
  var alb = mix(vec3f(0.44, 0.46, 0.50), vec3f(0.50, 0.52, 0.55), tile) * brush;
  alb = mix(alb, vec3f(0.18, 0.19, 0.22), seam * 0.7);
  var rough = mix(0.025, 0.45, tx);
  if (!inGallery) {
    alb = vec3f(0.14, 0.15, 0.18);
    rough = 0.45;
  }
  if (u.params.y >= 0.) {
    rough = clamp(u.params.y, 0.02, 0.45);
  }
  return vec4f(alb, rough);
}

fn floorMetallic(p: vec3f) -> f32 {
  let H = u.sun.w;
  return select(0.25, 0.86, max(abs(p.x), abs(p.z)) <= H * 1.32);
}

fn floorSecondaryCol(p: vec3f) -> vec3f {
  let fp = floorProps(p);
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let diffW = 1.0 - floorMetallic(p) * 0.78;
  return fp.rgb * diffW * (max(L.y, 0.) * sunCol * 0.65 + vec3f(0.14, 0.17, 0.24));
}

fn camRay(fragXY: vec2f) -> vec3f {
  let uv = (fragXY / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
}

fn gridG() -> i32 { return i32(u.params.x); }
fn gridCellSz() -> vec3f { return vec3f(u.grid.w, max(u.gridY.x, 0.5), u.grid.w); }
fn gridCellOf(p: vec3f) -> vec3i {
  return clamp(vec3i(floor((p - u.grid.xyz) / gridCellSz())), vec3i(0), vec3i(gridG() - 1));
}
fn gridFlat(c: vec3i) -> u32 {
  let G = gridG();
  return u32((c.z * G + c.y) * G + c.x);
}
fn coarseBit(q: vec3i, CG: i32) -> bool {
  let idx = u32((q.z * CG + q.y) * CG + q.x);
  let w = idx >> 5u;
  let v = u.coarseOcc[w >> 2u];
  return ((v[w & 3u] >> (idx & 31u)) & 1u) != 0u;
}
fn coarseBoxOccupied(qLo: vec3i, qHi: vec3i, CG: i32) -> bool {
  for (var qz = qLo.z; qz <= qHi.z; qz++) {
    for (var qy = qLo.y; qy <= qHi.y; qy++) {
      for (var qx = qLo.x; qx <= qHi.x; qx++) {
        if (coarseBit(vec3i(qx, qy, qz), CG)) { return true; }
      }
    }
  }
  return false;
}

// ---- PBR / GGX helpers (shared identically by Direct, Analytic Cone, and Monte Carlo) ----
fn fresnelSchlick(cosTheta: f32, F0: vec3f) -> vec3f {
  let x = clamp(1.0 - cosTheta, 0., 1.);
  let x2 = x * x;
  return F0 + (vec3f(1.0) - F0) * (x2 * x2 * x);
}

// Analytical Smith height-correlated GGX split-sum DFG reflectance (matches integral of F(vdh)*brdfW)
fn ggxEnvBRDF(F0: vec3f, rough: f32, ndv: f32) -> vec3f {
  let a = rough * rough;
  let x = clamp(1.0 - ndv, 0., 1.);
  let x2 = x * x;
  let x5 = x2 * x2 * x;
  let E = clamp(1.0 - a * (0.28 + 0.3363 * x2) / (ndv + 0.1462 + 1.3141 * a), 0.1, 1.0);
  let B = x5 * clamp(1.0 - a * (1.5453 + 0.9594 * x) / (ndv + 0.35 + a), 0.0, 1.0);
  let A = max(0.0, E - B);
  return F0 * A + vec3f(B);
}

fn ggxDominantDir(n: vec3f, v: vec3f, rough: f32) -> vec3f {
  let rDir = reflect(-v, n);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let alpha = rough * rough;
  let shift = min(0.42, alpha * alpha * (1.0 - ndv) * 2.4);
  return normalize(mix(rDir, n, shift));
}

fn aoFade(t: f32) -> f32 {
  return 1.0 - smoothstep(2.4, AO_RANGE, t);
}

// ---- Core Bet 1 Analytic Math: Circle Overlap & 3-Ring GGX Cone Coverage & 2-Query Perpendicular Support ----
fn circleOverlapCoverage(d: f32, rBody: f32, rCone: f32) -> f32 {
  if (rBody <= 0.) { return 0.; }
  if (rCone <= 1e-6) { return select(0., 1., d <= rBody); }
  if (d >= rCone + rBody) { return 0.; }
  if (d + rCone <= rBody) { return 1.; }
  if (d + rBody <= rCone) { return (rBody * rBody) / (rCone * rCone); }
  let r1_2 = rCone * rCone;
  let r2_2 = rBody * rBody;
  let d2 = d * d;
  let cosA = clamp((d2 + r1_2 - r2_2) / max(2. * d * rCone, 1e-8), -1., 1.);
  let cosB = clamp((d2 + r2_2 - r1_2) / max(2. * d * rBody, 1e-8), -1., 1.);
  let term = max(0., (-d + rCone + rBody) * (d + rCone - rBody) * (d - rCone + rBody) * (d + rCone + rBody));
  let area = r1_2 * acos(cosA) + r2_2 * acos(cosB) - 0.5 * sqrt(term);
  return clamp(area / (PI * r1_2), 0., 1.);
}

fn ggxConeCoverage(dCenter: f32, rBody: f32, sRad: f32) -> f32 {
  let s = max(sRad, 0.0025);
  let c1 = circleOverlapCoverage(dCenter, rBody, s * 0.62);
  let c2 = circleOverlapCoverage(dCenter, rBody, s * 1.45);
  let c3 = circleOverlapCoverage(dCenter, rBody, s * 3.60);
  return 0.32 * c1 + 0.44 * c2 + 0.24 * c3;
}

// Exact 2-query perpendicular support interval along unit uPerp -> vec2f(dCenter, rBody)
fn supportPerpWidth(j: i32, P: Part, perpDist: f32, uPerp: vec3f) -> vec2f {
  let rb = P.a.x;
  if (isBall(P)) {
    return vec2f(perpDist, rb);
  }
  let uLoc = normalize(vec3f(dot(P.m0.xyz, uPerp), dot(P.m1.xyz, uPerp), dot(P.m2.xyz, uPerp)));
  let sPos = sup(j, uLoc);
  let sNeg = sup(j, -uLoc);
  let extPos = dot(sPos, uLoc);
  let extNeg = dot(sNeg, uLoc);
  let dMin = perpDist + extNeg;
  let dMax = perpDist + extPos;
  let rBody = max(0.5 * (dMax - dMin), 1e-4);
  let dCenter = abs(0.5 * (dMin + dMax));
  return vec2f(dCenter, rBody);
}
`;

// ---- Shadow tile lookup helper ----
const SH_TILE_FN = /* wgsl */`
fn sunlightTiled(p: vec3f, l: vec3f, own: i32) -> f32 {
  let amp = u.fwd.w;
  if (u.shInfo.w > .5) {
    let G = i32(u.shInfo.z);
    let tx = i32(floor((dot(p, u.shU.xyz) - u.shU.w) * u.shInfo.x));
    let ty = i32(floor((dot(p, u.shV.xyz) - u.shV.w) * u.shInfo.y));
    if (tx < 0 || ty < 0 || tx >= G || ty >= G) { return 1.; }
    let useZ = u.shZ.w > .5;
    var pZq = 0u;
    if (useZ) {
      let pZ = dot(p, l);
      if (pZ > u.shZ.z) { return 1.; }
      pZq = u32(clamp(floor((pZ - u.shZ.x) * u.shZ.y), 0., 255.));
    }
    let tile = shGrid[u32(ty * G + tx)];
    let end = tile.x + tile.y;
    var vis = 1.;
    for (var t = tile.x; t < end; t++) {
      let ent = shList[t];
      if (useZ && (ent >> 24u) < pZq) { continue; }
      let i = i32(ent & 0xffffffu);
      if (i == own) { continue; }
      vis = min(vis, shadowPart(i, p, l, amp));
      if (vis <= 0.01) { return 0.; }
    }
    return vis;
  }
  return 1.;
}
`;

// ---- Exact G^3 Grid Ray Tracer (shared identically by MC Refl, MC AO, and 256-spp GT) ----
const GRID_RAY_TRACE_FN = /* wgsl */`
fn traceGridRay(ro: vec3f, rd: vec3f, own: i32, maxDist: f32) -> TraceRes {
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(u.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(
    select(1. / rd.x, 1e12, abs(rd.x) < 1e-8),
    select(1. / rd.y, 1e12, abs(rd.y) < 1e-8),
    select(1. / rd.z, 1e12, abs(rd.z) < 1e-8)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxDist, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  var best = TraceRes(maxDist, vec3f(0., 1., 0.), -1);
  if (tNear >= tFar) { return best; }

  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let coarseSz = cellSz * f32(coarseS);
  let invCoarseSz = invCellSz * (1. / f32(coarseS));
  let stepDir = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let posStep = max(stepDir, vec3i(0));
  let margin = min(vec3f(0.5), vec3f(max(u.gridY.z, 0.44)) * invCellSz + vec3f(1e-3));

  let pCStart = ro + rd * (tNear + min(1e-4, 0.5 * (tFar - tNear)));
  var q = clamp(vec3i(floor((pCStart - gMin) * invCoarseSz)), vec3i(0), vec3i(CG - 1));
  let nextCB = gMin + vec3f(q + posStep) * coarseSz;
  var tMaxC = vec3f(
    select((nextCB.x - ro.x) * invD.x, 1e12, abs(rd.x) < 1e-8),
    select((nextCB.y - ro.y) * invD.y, 1e12, abs(rd.y) < 1e-8),
    select((nextCB.z - ro.z) * invD.z, 1e12, abs(rd.z) < 1e-8)
  );
  let tDeltaC = abs(coarseSz * invD);
  let tDeltaF = abs(cellSz * invD);

  var tPrevC = tNear;
  var hasPrev = false;
  var prevLo = vec3i(0);
  var prevHi = vec3i(-1);
  let maxCSteps = CG * 3 + 4;
  for (var cit = 0; cit < maxCSteps; cit++) {
    var tNextC = 0.;
    var nextQ = q;
    if (tMaxC.x < tMaxC.y) {
      if (tMaxC.x < tMaxC.z) { tNextC = tMaxC.x; nextQ.x += stepDir.x; tMaxC.x += tDeltaC.x; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    } else {
      if (tMaxC.y < tMaxC.z) { tNextC = tMaxC.y; nextQ.y += stepDir.y; tMaxC.y += tDeltaC.y; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    }
    let tSegEnd = min(tNextC, tFar);

    if (coarseBit(q, CG) && tSegEnd > tPrevC) {
      let pFStart = ro + rd * (tPrevC + min(1e-4, 0.5 * (tSegEnd - tPrevC)));
      var cell = clamp(vec3i(floor((pFStart - gMin) * invCellSz)), vec3i(0), vec3i(G - 1));
      let nextFB = gMin + vec3f(cell + posStep) * cellSz;
      var tMaxF = vec3f(
        select((nextFB.x - ro.x) * invD.x, 1e12, abs(rd.x) < 1e-8),
        select((nextFB.y - ro.y) * invD.y, 1e12, abs(rd.y) < 1e-8),
        select((nextFB.z - ro.z) * invD.z, 1e12, abs(rd.z) < 1e-8)
      );
      var tPrevF = tPrevC;
      let maxFSteps = coarseS * 3 + 4;
      for (var fit = 0; fit < maxFSteps; fit++) {
        let tCurF = max(tPrevF, min(min(tMaxF.x, min(tMaxF.y, tMaxF.z)), tSegEnd));
        let p0 = ro + rd * tPrevF;
        let p1 = ro + rd * tCurF;
        let lo = clamp(vec3i(floor((min(p0, p1) - gMin) * invCellSz - margin)), vec3i(0), vec3i(G - 1));
        let hi = clamp(vec3i(floor((max(p0, p1) - gMin) * invCellSz + margin)), vec3i(0), vec3i(G - 1));
        for (var cz = lo.z; cz <= hi.z; cz++) {
          for (var cy = lo.y; cy <= hi.y; cy++) {
            for (var cx = lo.x; cx <= hi.x; cx++) {
              if (hasPrev && cx >= prevLo.x && cx <= prevHi.x && cy >= prevLo.y && cy <= prevHi.y && cz >= prevLo.z && cz <= prevHi.z) { continue; }
              let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
              let end = gc.x + gc.y;
              for (var k = gc.x; k < end; k++) {
                let j = i32(gridIdx[k]);
                if (j == own) { continue; }
                let pr = gridPosR[k]; let rj = abs(pr.w);
                let oc = ro - pr.xyz;
                let b = dot(oc, rd);
                let disc = b * b - (dot(oc, oc) - rj * rj);
                if (disc < 0.) { continue; }
                let sq = sqrt(disc);
                let tEnt = -b - sq;
                if (tEnt > best.t || -b + sq <= 1e-4) { continue; }
                let h = partHit(j, ro, rd);
                if (h.ok && h.t < best.t) { best = TraceRes(h.t, h.n, j); }
              }
            }
          }
        }
        hasPrev = true; prevLo = lo; prevHi = hi;
        var tNextF = 0.;
        if (tMaxF.x < tMaxF.y) {
          if (tMaxF.x < tMaxF.z) { tNextF = tMaxF.x; cell.x += stepDir.x; tMaxF.x += tDeltaF.x; }
          else { tNextF = tMaxF.z; cell.z += stepDir.z; tMaxF.z += tDeltaF.z; }
        } else {
          if (tMaxF.y < tMaxF.z) { tNextF = tMaxF.y; cell.y += stepDir.y; tMaxF.y += tDeltaF.y; }
          else { tNextF = tMaxF.z; cell.z += stepDir.z; tMaxF.z += tDeltaF.z; }
        }
        tPrevF = tNextF;
        if (best.id >= 0 && tCurF >= best.t) { return best; }
        if (tNextF >= tSegEnd || any(cell < vec3i(0)) || any(cell >= vec3i(G))) { break; }
      }
    }
    q = nextQ;
    tPrevC = tNextC;
    if (best.id >= 0 && tSegEnd >= best.t) { break; }
    if (tNextC >= tFar || any(q < vec3i(0)) || any(q >= vec3i(CG))) { break; }
  }
  return best;
}
`;

// ---- Shared Secondary Body Shading (identical between Analytic Cone and Monte Carlo!) ----
const SHADE_SECONDARY_FN = /* wgsl */`
fn shadeSecondaryBody(j: i32, nFace: vec3f, viewDir: vec3f) -> vec3f {
  let M = mats[j];
  if (M.emit_met.w < -0.5) {
    return M.emit_met.rgb;
  }
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let sunVis = bodyRad[j].w;
  let met = clamp(M.emit_met.w, 0., 1.);
  let diffW = 1.0 - met * 0.72;
  let ndl = max(dot(nFace, L), 0.);
  let amb = (0.16 + 0.14 * max(nFace.y, -0.3)) * vec3f(0.45, 0.54, 0.72);
  let hVec = normalize(L - viewDir);
  let specPow = mix(18., 80., met);
  let specK = mix(0.12, 0.55, met);
  let spec = pow(max(dot(nFace, hVec), 0.), specPow) * specK * sunVis;
  // Subtle sky reflection on metallic bodies seen inside secondary reflections
  let envTint = envCol(reflect(viewDir, nFace)) * met * 0.35 * M.alb_rough.rgb;
  return M.alb_rough.rgb * diffW * (ndl * sunVis * sunCol + amb) + spec * sunCol * mix(vec3f(1.), M.alb_rough.rgb, met) + envTint;
}
`;

// ---- Pass 0b: Precompute per-body sun visibility cache (used identically by Analytic Cone & MC secondary hits) ----
export const SHADER_BODY_RAD = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(6) var<storage, read> shList: array<u32>;
@group(0) @binding(7) var<storage, read_write> bodyRad: array<vec4f>;
` + SH_TILE_FN + /* wgsl */`

@compute @workgroup_size(64)
fn csBodyRad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  let P = parts[i];
  let M = mats[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let r = P.a.x;
  if (M.emit_met.w < -0.5) {
    bodyRad[i] = vec4f(M.emit_met.rgb, 1.);
    return;
  }
  let L = normalize(u.sun.xyz);
  var vis = 1.;
  if (u.view.w > .5) {
    vis = sunlightTiled(c + L * (r + 0.015), L, i32(i));
  }
  bodyRad[i] = vec4f(M.alb_rough.rgb, vis);
}
`;

// ---- Pass 1a: Gallery Floor G-Buffer Fill (writes exact depth so proxies depth-test cleanly on top!) ----
export const SHADER_FLOOR_GBUF = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
struct GOut {
  @location(0) posId: vec4f,
  @location(1) normMet: vec4f,
  @location(2) albRough: vec4f,
  @builtin(frag_depth) depth: f32,
};
@fragment fn fsFloorGbuf(@builtin(position) frag: vec4f) -> GOut {
  var o: GOut;
  let ro = u.pos.xyz;
  let rd = camRay(frag.xy);
  if (rd.y >= -1e-5) { discard; return o; }
  let t = -ro.y / rd.y;
  if (t <= 0.1 || t > 470.) { discard; return o; }
  let p = ro + rd * t;
  let z = dot(p - ro, u.fwd.xyz);
  if (z <= 0.1) { discard; return o; }
  let fp = floorProps(p);
  o.depth = (z - 0.1) * 480. / 479.9 / z;
  o.posId = vec4f(p, -1.0);
  o.normMet = vec4f(0., 1., 0., floorMetallic(p));
  o.albRough = fp;
  return o;
}
`;

// ---- Pass 1b: Instanced Support-Map Proxy G-Buffer ----
export const SHADER_GEOM = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> instIds: array<u32>;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;

fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 480. / 479.9, z);
}
struct V { @builtin(position) clip: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat) pi: u32 };
@vertex fn vsProxy(@location(0) local: vec3f, @builtin(instance_index) k: u32) -> V {
  let pi = instIds[k];
  let P = parts[pi];
  let wp = P.m0.xyz * local.x + P.m1.xyz * local.y + P.m2.xyz * local.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  var o: V; o.p = wp; o.clip = proj(wp); o.pi = pi; return o;
}
struct GOut {
  @location(0) posId: vec4f,
  @location(1) normMet: vec4f,
  @location(2) albRough: vec4f,
  @builtin(frag_depth) depth: f32,
};
@fragment fn fsGeom(v: V) -> GOut {
  var o: GOut;
  let ro = u.pos.xyz;
  let rd = normalize(v.p - ro);
  let pi = i32(v.pi);
  let h = partHit(pi, ro, rd);
  if (!h.ok || h.t <= 1e-3) { discard; return o; }
  let p = ro + h.t * rd;
  let z = dot(p - ro, u.fwd.xyz);
  if (z <= 0.1) { discard; return o; }
  let M = mats[pi];
  var rough = M.alb_rough.w;
  if (u.params.y >= 0. && M.emit_met.w >= -0.5) {
    rough = clamp(u.params.y, 0.02, 0.45);
  }
  o.depth = (z - .1) * 480. / 479.9 / z;
  o.posId = vec4f(p, f32(pi));
  o.normMet = vec4f(h.n, M.emit_met.w);
  o.albRough = vec4f(select(M.alb_rough.rgb, M.emit_met.rgb, M.emit_met.w < -0.5), rough);
  return o;
}
`;

// ---- Pass 2: Direct Sun + Soft Tiled Shadows + GGX Direct Specular (shared by ALL reflection/AO methods) ----
export const SHADER_DIRECT = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlbR: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(8) var<storage, read> shList: array<u32>;
` + SH_TILE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn ggxDirectSpec(n: vec3f, v: vec3f, l: vec3f, rough: f32, F0: vec3f) -> vec3f {
  let ndl = max(dot(n, l), 0.);
  let ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.) { return vec3f(0.); }
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.);
  let vdh = max(dot(v, h), 0.);
  let a = max(rough * rough, 0.002);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.) + 1.;
  let D = a2 / max(PI * denom * denom, 1e-6);
  let gV = ndl * sqrt(ndv * ndv * (1. - a2) + a2);
  let gL = ndv * sqrt(ndl * ndl * (1. - a2) + a2);
  let Vis = 0.5 / max(gV + gL, 1e-5);
  let F = fresnelSchlick(vdh, F0);
  return F * (D * Vis * ndl);
}

@fragment fn fsDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) {
    return vec4f(envCol(camRay(frag.xy)), 0.);
  }
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = gn.w;
  let v = normalize(u.pos.xyz - p);

  if (met < -0.5) {
    // Glowing emitter: self-emission only, alpha = 0 flags unshaded sky/emitter
    let ndv = max(dot(n, v), 0.);
    return vec4f(ga.rgb * (0.78 + 0.30 * ndv), 0.);
  }

  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  var sunVis = 1.;
  let ndl = max(dot(n, L), 0.);
  if (u.view.w > .5 && ndl > 0.) {
    sunVis = sunlightTiled(p + n * 6e-3, L, pi);
  }
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.02, 0.45);
  let F0 = mix(vec3f(0.04), alb, clamp(met, 0., 1.));
  let diffW = 1.0 - clamp(met, 0., 1.) * 0.85;
  let diff = alb * diffW * (ndl * sunVis * sunCol * 0.55);
  let spec = ggxDirectSpec(n, v, L, rough, F0) * sunVis * sunCol * 0.65;
  // Store direct + diffuse-ambient-base (ambient scaled by AO in composite; alpha = 1 marks lit surface)
  return vec4f(diff + spec, 1.);
}
`;

// ---- Pass 3a (BET 1): Analytic Single-Cone Rough Glossy Reflection (1 expanding cone/px, 2 support queries/body, ZERO noise!) ----
export const SHADER_ANALYTIC_REFL = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlbR: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> bodyRad: array<vec4f>;
` + SHADE_SECONDARY_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsAnalyticRefl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.); }
  let ga = textureLoad(gbAlbR, xy, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0., 1.);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.02, 0.45);
  let v = normalize(u.pos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);
  let F = ggxEnvBRDF(F0, rough, ndv);

  let rd = ggxDominantDir(n, v, rough);
  let ro = p + n * 0.015;
  let alpha = rough * rough;
  let sSlope = clamp((0.95 + 1.0 * ndv) * alpha, 0.002, 0.85);
  let tanOuter = min(sSlope * 2.8, 0.62);

  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let pileMaxY = max(u.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(u.gridY.z, 0.44);
  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;

  var tFloor = 1e6;
  if (pi >= 0 && rd.y < -1e-4) {
    tFloor = max(0.02, -ro.y / rd.y);
  }
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;
  let maxMarch = min(tFloor, max(2.2 * u.sun.w, 26.0));
  let maxRSearch = max(cellSz.x * 4.5, 4.5);

  // Disc half-extent projection onto XYZ axes per unit radius
  let axisProj = sqrt(max(vec3f(0.0), vec3f(1.0) - rd * rd));
  let fallbackU = normalize(cross(rd, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(rd.x) > 0.7)));

  var rad = vec3f(0.);
  var T = 1.0;
  var t0 = 0.0;

  // Front-to-back adaptive axial slab march: each body belongs to a UNIQUE slab via its axial distance t_j!
  for (var slab = 0; slab < 28; slab++) {
    if (t0 >= maxMarch || T < 0.02) { break; }
    let dt = clamp(max(cellSz.x * 0.55, max(0.50, t0 * 0.24)), 0.42, 2.0);
    let t1 = min(t0 + dt, maxMarch);
    let rOuter1 = max(0.01, t1 * tanOuter);
    let rSearch = min(rOuter1 + maxR, maxRSearch);

    let tStart = select(t0, -maxR, slab == 0);
    let p0 = ro + rd * tStart;
    let p1 = ro + rd * t1;
    let discExt = axisProj * rSearch;
    let bMin = min(p0, p1) - discExt;
    let bMax = max(p0, p1) + discExt;

    // Early break when cone permanently exits above pile height or outside arena
    if (rd.y >= 0. && bMin.y > pileMaxY + maxR) { break; }
    if (bMax.y < -maxR || bMax.x < gMin.x || bMin.x > gMaxX || bMax.z < gMin.z || bMin.z > gMaxZ) {
      t0 = t1;
      continue;
    }

    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let qLo = lo / coarseS;
    let qHi = hi / coarseS;

    if (coarseBoxOccupied(qLo, qHi, CG)) {
      var slabTrans = 1.0;
      var slabW = 0.0;
      var slabRad = vec3f(0.0);
      let acceptMin = select(t0, -maxR, slab == 0);

      for (var qz = qLo.z; qz <= qHi.z; qz++) {
        let cz0 = max(lo.z, qz * coarseS);
        let cz1 = min(hi.z, (qz + 1) * coarseS - 1);
        for (var qy = qLo.y; qy <= qHi.y; qy++) {
          let cy0 = max(lo.y, qy * coarseS);
          let cy1 = min(hi.y, (qy + 1) * coarseS - 1);
          for (var qx = qLo.x; qx <= qHi.x; qx++) {
            if (!coarseBit(vec3i(qx, qy, qz), CG)) { continue; }
            let cx0 = max(lo.x, qx * coarseS);
            let cx1 = min(hi.x, (qx + 1) * coarseS - 1);
            for (var cz = cz0; cz <= cz1; cz++) {
              for (var cy = cy0; cy <= cy1; cy++) {
                for (var cx = cx0; cx <= cx1; cx++) {
                  let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
                  let end = gc.x + gc.y;
                  for (var k = gc.x; k < end; k++) {
                    let j = i32(gridIdx[k]);
                    if (j == pi) { continue; }
                    let pr = gridPosR[k];
                    let rj = abs(pr.w);
                    let oc = pr.xyz - ro;
                    let t = dot(oc, rd);
                    // Strict unique-slab membership prevents ANY double-counting across slabs!
                    if (t < acceptMin || t >= t1) { continue; }
                    if (t + rj <= 0.015) { continue; }

                    let perpVec = oc - t * rd;
                    let perp2 = dot(perpVec, perpVec);
                    let tEval = max(t, 0.03);
                    let sRad = max(0.0025, tEval * sSlope);
                    let rLim = rj + sRad * 3.60;
                    if (perp2 >= rLim * rLim) { continue; }

                    let perpDist = sqrt(perp2);
                    let uPerp = select(fallbackU, perpVec / max(perpDist, 1e-6), perpDist > 1e-6);
                    let P = parts[j];
                    // Exact 2-query perpendicular support width (0 queries for spheres!)
                    let dc_rb = supportPerpWidth(j, P, perpDist, uPerp);
                    let cov = ggxConeCoverage(dc_rb.x, dc_rb.y, sRad);
                    if (cov <= 1e-4) { continue; }

                    // Exact sphere hit normal when cone is narrow, smoothly blending to hemisphere-lifted average when wide
                    let sharpK = clamp(dc_rb.y / (dc_rb.y + sRad * 2.0), 0., 1.);
                    let sinT = clamp(dc_rb.x / max(dc_rb.y, 1e-4), 0., 0.92) * sharpK;
                    let cosT = sqrt(max(0., 1. - sinT * sinT));
                    let nFace = normalize(-rd * cosT - uPerp * sinT + vec3f(0., (1. - sharpK) * 0.40, 0.));
                    let colJ = shadeSecondaryBody(j, nFace, rd);
                    // Front-weighting inside slab so foreground occluder dominates if two bodies share a slab
                    let wFront = 1.0 + 0.45 * clamp((t1 - t) / max(dt, 0.1), 0., 1.);
                    let cw = cov * wFront;
                    slabTrans *= (1.0 - clamp(cov, 0., 1.));
                    slabW += cw;
                    slabRad += colJ * cw;
                  }
                }
              }
            }
          }
        }
      }

      let sOcc = 1.0 - slabTrans;
      if (sOcc > 1e-4) {
        let avgCol = slabRad / max(slabW, 1e-5);
        rad += T * sOcc * avgCol;
        T *= slabTrans;
      }
    }
    t0 = t1;
  }

  // Remaining transmittance hits floor (if cone dips below horizon) and/or analytically convolved studio sky
  if (T > 1e-3) {
    let skyC = envColCone(rd, rough, ndv);
    if (pi >= 0) {
      let sinH = clamp(sSlope * 1.45, 0.01, 0.78);
      let floorFrac = smoothstep(sinH, -sinH, rd.y);
      let tFl = clamp(-ro.y / min(rd.y, -0.15), 0.1, 45.0);
      let flCol = floorSecondaryCol(vec3f(ro.x + rd.x * tFl, 0., ro.z + rd.z * tFl));
      rad += T * mix(skyC, flCol, floorFrac);
    } else {
      rad += T * skyC;
    }
  }

  return vec4f(rad * F, 1.0);
}
`;

// ---- Pass 3b (BET 1): Analytic 5-Cone Soft Ambient Occlusion (single local grid scan, 5 stratified wide cones, ZERO noise!) ----
export const SHADER_ANALYTIC_AO = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(8) var<storage, read> gridPosR: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsAnalyticAO(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(1., 1., 1., 1.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(1., 1., 1., 1.); }

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let ro = p + n * 0.015;

  // Tangent frame for 6 fixed stratified wide cones: 1 along N + 5 pentagonal ring tilted 56 deg, halfAngle = 34 deg
  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > 0.7)));
  let t2 = cross(n, t1);
  let sT = 0.829038; // sin(56 deg)
  let cT = 0.559193; // cos(56 deg)
  let halfAng = 0.593412; // 34 deg in radians
  let c72 = 0.309017; let s72 = 0.951057;
  let c144 = -0.809017; let s144 = 0.587785;
  var coneDirs = array<vec3f, 6>(
    n,
    normalize(n * cT + t1 * sT),
    normalize(n * cT + (t1 * c72 + t2 * s72) * sT),
    normalize(n * cT + (t1 * c144 + t2 * s144) * sT),
    normalize(n * cT + (t1 * c144 - t2 * s144) * sT),
    normalize(n * cT + (t1 * c72 - t2 * s72) * sT)
  );
  var coneW = array<f32, 6>(0.28, 0.144, 0.144, 0.144, 0.144, 0.144);

  // Order-independent multiplicative transmittance per cone (eliminates same-bin overlap double-counting!)
  var trans = array<f32, 6>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let pileMaxY = max(u.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(u.gridY.z, 0.44);
  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let cellRad = 0.67 * length(cellSz);

  let rBox = AO_RANGE + maxR;
  let bMin = ro - vec3f(rBox);
  let bMax = ro + vec3f(rBox);
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;

  if (bMax.x >= gMin.x && bMin.x <= gMaxX && bMax.z >= gMin.z && bMin.z <= gMaxZ && bMin.y <= pileMaxY + maxR) {
    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let qLo = lo / coarseS;
    let qHi = hi / coarseS;
    let fallbackPerp = t1;

    for (var qz = qLo.z; qz <= qHi.z; qz++) {
      let cz0 = max(lo.z, qz * coarseS);
      let cz1 = min(hi.z, (qz + 1) * coarseS - 1);
      for (var qy = qLo.y; qy <= qHi.y; qy++) {
        let cy0 = max(lo.y, qy * coarseS);
        let cy1 = min(hi.y, (qy + 1) * coarseS - 1);
        for (var qx = qLo.x; qx <= qHi.x; qx++) {
          if (!coarseBit(vec3i(qx, qy, qz), CG)) { continue; }
          let cx0 = max(lo.x, qx * coarseS);
          let cx1 = min(hi.x, (qx + 1) * coarseS - 1);
          for (var cz = cz0; cz <= cz1; cz++) {
            for (var cy = cy0; cy <= cy1; cy++) {
              for (var cx = cx0; cx <= cx1; cx++) {
                let cellCtr = gMin + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
                if (dot(cellCtr - ro, n) < -cellRad - maxR) { continue; }
                let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
                let end = gc.x + gc.y;
                for (var k = gc.x; k < end; k++) {
                  let j = i32(gridIdx[k]);
                  if (j == pi) { continue; }
                  let pr = gridPosR[k];
                  let rj = abs(pr.w);
                  let oc = pr.xyz - ro;
                  if (dot(oc, n) + rj <= 0.01) { continue; }
                  let d2 = dot(oc, oc);
                  let dLim = AO_RANGE + rj;
                  if (d2 >= dLim * dLim || d2 < 1e-6) { continue; }
                  let D = sqrt(d2);
                  let dFront = D - rj;
                  if (dFront >= AO_RANGE) { continue; }

                  let invD = 1.0 / D;
                  let dirJ = oc * invD;
                  let P = parts[j];
                  var rEff = rj;
                  if (!isBall(P)) {
                    // Exact 2-query perpendicular support width perpendicular to dirJ
                    let uTmp = cross(dirJ, n);
                    let uLen = length(uTmp);
                    let uPerp = select(fallbackPerp, uTmp / max(uLen, 1e-5), uLen > 1e-4);
                    let dc_rb = supportPerpWidth(j, P, 0.0, uPerp);
                    rEff = dc_rb.y;
                  }
                  let angR = asin(min(1.0, rEff * invD));
                  let fd = aoFade(max(D - rEff, 0.0));

                  for (var c = 0; c < 6; c++) {
                    let cosA = clamp(dot(dirJ, coneDirs[c]), -1., 1.);
                    let angD = acos(cosA);
                    if (angD >= angR + halfAng) { continue; }
                    let cov = clamp(circleOverlapCoverage(angD, angR, halfAng) * fd, 0., 1.);
                    trans[c] *= (1.0 - cov);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  var occTot = 0.0;
  for (var c = 0; c < 6; c++) {
    let T = trans[c];
    var occ = 1.0 - T;
    // Analytic floor occlusion for downward-pointing cones on elevated bodies
    if (pi >= 0 && ro.y < AO_RANGE && T > 0.01) {
      let cd = coneDirs[c];
      let elev = asin(clamp(cd.y, -1., 1.));
      let floorAng = -asin(clamp(ro.y / AO_RANGE, 0., 1.));
      let sd = clamp((elev - floorAng) / halfAng, -1., 1.);
      let floorCov = clamp(0.5 - (sd * sqrt(max(0., 1. - sd * sd)) + asin(sd)) / PI, 0., 1.);
      if (floorCov > 1e-3) {
        let tFl = clamp(ro.y / max(-cd.y, 0.25), 0., AO_RANGE);
        occ += T * floorCov * aoFade(tFl);
      }
    }
    occTot += coneW[c] * occ;
  }

  let ao = clamp(1.0 - occTot, 0.0, 1.0);
  return vec4f(ao, ao, ao, 1.0);
}
`;

// ---- Pass 4a: Exact GGX Importance-Sampled Monte Carlo Glossy Reflection (1, 4, 16, 64 spp!) ----
export const SHADER_MC_REFL = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlbR: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> bodyRad: array<vec4f>;
` + GRID_RAY_TRACE_FN + SHADE_SECONDARY_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn hash2u(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.0;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.0;
  return vec2f(u1, u2);
}

fn sampleGGXLocal(xi: vec2f, alpha: f32) -> vec3f {
  let phi = 2.0 * PI * xi.y;
  let a2 = alpha * alpha;
  let cosT = sqrt(clamp((1.0 - xi.x) / max(1.0 + (a2 - 1.0) * xi.x, 1e-6), 0., 1.));
  let sinT = sqrt(max(0., 1.0 - cosT * cosT));
  return vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}

@fragment fn fsMcRefl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.); }
  let ga = textureLoad(gbAlbR, xy, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0., 1.);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.02, 0.45);
  let alpha = max(rough * rough, 0.0015);
  let a2 = alpha * alpha;
  let v = normalize(u.pos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);

  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > 0.7)));
  let t2 = cross(n, t1);
  let ro = p + n * 0.015;

  let sppBatch = max(u32(u.params.w + 0.5), 1u);
  let sampleStart = u32(u.opt.z + 0.5);
  let totalSpp = max(u.opt.w, 1.0);
  let frameSeed = u32(u.params.z + 0.5) * 97u;
  let px = vec2u(u32(max(xy.x, 0)), u32(max(xy.y, 0)));
  let jitter = hash2u(px, frameSeed + 17u);

  var acc = vec3f(0.0);
  for (var s = 0u; s < sppBatch; s++) {
    let si = sampleStart + s;
    // Stratified R2 + per-pixel Cranley-Patterson jitter
    let xi = vec2f(
      fract(jitter.x + (f32(si) + 0.5) / totalSpp),
      fract(jitter.y + f32(si) * 0.6180339887)
    );
    let hLoc = sampleGGXLocal(xi, alpha);
    let H = normalize(t1 * hLoc.x + t2 * hLoc.y + n * hLoc.z);
    let vdh = dot(v, H);
    if (vdh <= 1e-4) { continue; }
    let L = normalize(2.0 * vdh * H - v);
    let ndl = dot(n, L);
    if (ndl <= 1e-4) { continue; }
    let ndh = max(dot(n, H), 1e-4);

    // Exact GGX Smith height-correlated importance weight (sans Fresnel)
    let gV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    let gL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    let brdfW = clamp((2.0 * ndl * vdh) / max(ndh * (gV + gL), 1e-5), 0., 4.0);
    let F = fresnelSchlick(vdh, F0);

    var maxT = 1e5;
    if (pi >= 0 && L.y < -1e-4) {
      maxT = max(0.02, -ro.y / L.y);
    }
    let hit = traceGridRay(ro, L, pi, maxT);
    var li = vec3f(0.0);
    if (hit.id >= 0) {
      li = shadeSecondaryBody(hit.id, hit.n, L);
    } else if (pi >= 0 && L.y < -1e-4) {
      let pFl = ro + L * maxT;
      li = floorSecondaryCol(pFl);
    } else {
      li = envCol(L);
    }
    acc += li * F * brdfW;
  }

  return vec4f(acc / totalSpp, 1.0);
}
`;

// ---- Pass 4b: Exact Cosine-Weighted Hemisphere Monte Carlo AO (1, 4, 16, 64 spp!) ----
export const SHADER_MC_AO = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(8) var<storage, read> gridPosR: array<vec4f>;
` + GRID_RAY_TRACE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn hash2uAO(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.0;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.0;
  return vec2f(u1, u2);
}

@fragment fn fsMcAO(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  let sppBatch = max(u32(u.params.w + 0.5), 1u);
  let totalSpp = max(u.opt.w, 1.0);
  let fracW = f32(sppBatch) / totalSpp;
  if (gp.w < -1.5) { return vec4f(fracW, fracW, fracW, 1.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(fracW, fracW, fracW, 1.); }

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let ro = p + n * 0.015;
  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > 0.7)));
  let t2 = cross(n, t1);

  let sampleStart = u32(u.opt.z + 0.5);
  let frameSeed = u32(u.params.z + 0.5) * 131u + 53u;
  let px = vec2u(u32(max(xy.x, 0)), u32(max(xy.y, 0)));
  let jitter = hash2uAO(px, frameSeed);

  var visSum = 0.0;
  for (var s = 0u; s < sppBatch; s++) {
    let si = sampleStart + s;
    let u1 = fract(jitter.x + (f32(si) + 0.5) / totalSpp);
    let u2 = fract(jitter.y + f32(si) * 0.754877666);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let dLoc = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0., 1.0 - u1)));
    let dir = normalize(t1 * dLoc.x + t2 * dLoc.y + n * dLoc.z);

    var maxT = AO_RANGE;
    var hitFloor = false;
    if (pi >= 0 && dir.y < -1e-4) {
      let tf = -ro.y / dir.y;
      if (tf > 1e-4 && tf < maxT) {
        maxT = tf;
        hitFloor = true;
      }
    }
    let hit = traceGridRay(ro, dir, pi, maxT);
    var occ = 0.0;
    if (hit.id >= 0) {
      occ = aoFade(hit.t);
    } else if (hitFloor) {
      occ = aoFade(maxT);
    }
    visSum += (1.0 - occ);
  }
  let v = visSum / totalSpp;
  return vec4f(v, v, v, 1.0);
}
`;

// ---- Pass 5: Edge-Aware À-Trous Spatial Denoiser (3-pass bilateral, step = 1, 2, 4, denoises 1-spp Refl + 1-spp AO!) ----
export const SHADER_ATROUS = /* wgsl */`
struct AtrousU { stepSize: f32, w: f32, h: f32, isFirst: f32 };
@group(0) @binding(0) var<uniform> au: AtrousU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbAlbR: texture_2d<f32>;
@group(0) @binding(4) var inRefl: texture_2d<f32>;
@group(0) @binding(5) var inAO: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsAtrous(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp0 = textureLoad(gbPos, xy, 0);
  let c0 = textureLoad(inRefl, xy, 0);
  let ao0 = select(c0.a, textureLoad(inAO, xy, 0).r, au.isFirst > 0.5);
  if (gp0.w < -1.5) { return vec4f(0., 0., 0., 1.); }
  let gn0 = textureLoad(gbNorm, xy, 0);
  if (gn0.w < -0.5) { return vec4f(0., 0., 0., 1.); }
  let ga0 = textureLoad(gbAlbR, xy, 0);

  let p0 = gp0.xyz;
  let pi0 = i32(round(gp0.w));
  let n0 = normalize(gn0.xyz);
  let r0 = ga0.w;
  let lum0 = dot(c0.rgb, vec3f(0.2126, 0.7152, 0.0722));

  let W = i32(au.w);
  let H = i32(au.h);
  let st = i32(au.stepSize + 0.5);
  var kW = array<f32, 3>(0.375, 0.25, 0.0625);

  // Rougher surfaces tolerate wider bilateral support; mirror surfaces keep tight stopping
  let sigmaR = 0.045 + 0.08 * r0;
  let sigmaL = 0.75 + 2.2 * r0 + lum0 * 0.55;

  var sumRgb = c0.rgb * (kW[0] * kW[0]);
  var sumAO = ao0 * (kW[0] * kW[0]);
  var wRgb = kW[0] * kW[0];
  var wAO = kW[0] * kW[0];

  for (var dy = -2; dy <= 2; dy++) {
    let sy = clamp(xy.y + dy * st, 0, H - 1);
    let wy = kW[abs(dy)];
    for (var dx = -2; dx <= 2; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let sx = clamp(xy.x + dx * st, 0, W - 1);
      let spW = wy * kW[abs(dx)];
      let sxy = vec2i(sx, sy);

      let gp1 = textureLoad(gbPos, sxy, 0);
      if (gp1.w < -1.5) { continue; }
      let pi1 = i32(round(gp1.w));
      if ((pi0 < 0) != (pi1 < 0)) { continue; }
      let gn1 = textureLoad(gbNorm, sxy, 0);
      if (gn1.w < -0.5) { continue; }
      let ga1 = textureLoad(gbAlbR, sxy, 0);

      let n1 = normalize(gn1.xyz);
      let wNorm = pow(max(dot(n0, n1), 0.), 32.0);
      if (wNorm < 1e-4) { continue; }
      let dp = gp1.xyz - p0;
      let planeD = abs(dot(dp, n0));
      let distW = exp(-planeD / 0.09 - dot(dp, dp) / (1.8 + f32(st) * 0.7));
      let roughW = exp(-abs(ga1.w - r0) / sigmaR);

      let c1 = textureLoad(inRefl, sxy, 0);
      let ao1 = select(c1.a, textureLoad(inAO, sxy, 0).r, au.isFirst > 0.5);
      let lum1 = dot(c1.rgb, vec3f(0.2126, 0.7152, 0.0722));
      let lumW = exp(-abs(lum1 - lum0) / sigmaL);

      let wGeom = spW * wNorm * distW;
      let wr = wGeom * roughW * lumW;
      sumRgb += c1.rgb * wr;
      wRgb += wr;
      sumAO += ao1 * wGeom;
      wAO += wGeom;
    }
  }
  return vec4f(sumRgb / max(wRgb, 1e-6), clamp(sumAO / max(wAO, 1e-6), 0., 1.));
}
`;

// ---- Pass 6: 256-spp Ground-Truth Compute Reference (with exact even/odd split-half accumulators!) ----
export const SHADER_GT_256 = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
struct GtU {
  sampleStart: u32, sampleCount: u32, totalSamples: u32, stride: u32,
  w: u32, h: u32, clearFlag: u32, pad: u32,
};
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlbR: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(12) var<uniform> gu: GtU;
@group(0) @binding(13) var<storage, read_write> gtHalves: array<vec4f>;
` + GRID_RAY_TRACE_FN + SHADE_SECONDARY_FN + /* wgsl */`

fn hash2Gt(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.0;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.0;
  return vec2f(u1, u2);
}

fn sampleGGXGt(xi: vec2f, alpha: f32) -> vec3f {
  let phi = 2.0 * PI * xi.y;
  let a2 = alpha * alpha;
  let cosT = sqrt(clamp((1.0 - xi.x) / max(1.0 + (a2 - 1.0) * xi.x, 1e-6), 0., 1.));
  let sinT = sqrt(max(0., 1.0 - cosT * cosT));
  return vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}

@compute @workgroup_size(8, 8)
fn csGroundTruth(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x;
  let gy = id.y;
  if (gx >= gu.w || gy >= gu.h) { return; }
  let nPix = gu.w * gu.h;
  let pix = gy * gu.w + gx;
  let pix1 = pix + nPix;
  let fullXY = vec2i(i32(gx * gu.stride + (gu.stride >> 1u)), i32(gy * gu.stride + (gu.stride >> 1u)));

  if (gu.clearFlag != 0u) {
    gtHalves[pix] = vec4f(0.);
    gtHalves[pix1] = vec4f(0.);
  }

  let gp = textureLoad(gbPos, fullXY, 0);
  if (gp.w < -1.5) {
    if (gu.clearFlag != 0u) {
      gtHalves[pix] = vec4f(0., 0., 0., 1.);
      gtHalves[pix1] = vec4f(0., 0., 0., 1.);
    }
    return;
  }
  let gn = textureLoad(gbNorm, fullXY, 0);
  if (gn.w < -0.5) {
    if (gu.clearFlag != 0u) {
      gtHalves[pix] = vec4f(0., 0., 0., 1.);
      gtHalves[pix1] = vec4f(0., 0., 0., 1.);
    }
    return;
  }
  let ga = textureLoad(gbAlbR, fullXY, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0., 1.);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.02, 0.45);
  let alpha = max(rough * rough, 0.0015);
  let a2 = alpha * alpha;
  let v = normalize(u.pos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);

  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > 0.7)));
  let t2 = cross(n, t1);
  let ro = p + n * 0.015;
  let halfN = max(f32(gu.totalSamples >> 1u), 1.0);

  let jitR0 = hash2Gt(vec2u(gx, gy), 11u);
  let jitR1 = hash2Gt(vec2u(gx, gy), 29u);
  let jitA0 = hash2Gt(vec2u(gx, gy), 47u);
  let jitA1 = hash2Gt(vec2u(gx, gy), 71u);

  var accR0 = vec3f(0.); var accA0 = 0.0;
  var accR1 = vec3f(0.); var accA1 = 0.0;

  for (var s = 0u; s < gu.sampleCount; s++) {
    let si = gu.sampleStart + s;
    let isOdd = (si & 1u) == 1u;
    let hi = f32(si >> 1u);
    let jitR = select(jitR0, jitR1, isOdd);
    let jitA = select(jitA0, jitA1, isOdd);

    // 1. Exact GGX glossy reflection sample
    let xiR = vec2f(
      fract(jitR.x + (hi + 0.5) / halfN),
      fract(jitR.y + hi * 0.6180339887)
    );
    let hLoc = sampleGGXGt(xiR, alpha);
    let H = normalize(t1 * hLoc.x + t2 * hLoc.y + n * hLoc.z);
    let vdh = dot(v, H);
    var rCol = vec3f(0.);
    if (vdh > 1e-4) {
      let L = normalize(2.0 * vdh * H - v);
      let ndl = dot(n, L);
      if (ndl > 1e-4) {
        let ndh = max(dot(n, H), 1e-4);
        let gV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
        let gL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
        let brdfW = clamp((2.0 * ndl * vdh) / max(ndh * (gV + gL), 1e-5), 0., 4.0);
        let F = fresnelSchlick(vdh, F0);
        var maxT = 1e5;
        if (pi >= 0 && L.y < -1e-4) { maxT = max(0.02, -ro.y / L.y); }
        let hit = traceGridRay(ro, L, pi, maxT);
        var li = vec3f(0.);
        if (hit.id >= 0) {
          li = shadeSecondaryBody(hit.id, hit.n, L);
        } else if (pi >= 0 && L.y < -1e-4) {
          li = floorSecondaryCol(ro + L * maxT);
        } else {
          li = envCol(L);
        }
        rCol = li * F * brdfW;
      }
    }

    // 2. Exact Cosine-Hemisphere AO sample
    let u1 = fract(jitA.x + (hi + 0.5) / halfN);
    let u2 = fract(jitA.y + hi * 0.754877666);
    let rr = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let dLoc = vec3f(rr * cos(phi), rr * sin(phi), sqrt(max(0., 1.0 - u1)));
    let dirA = normalize(t1 * dLoc.x + t2 * dLoc.y + n * dLoc.z);
    var maxTA = AO_RANGE;
    var hitFloor = false;
    if (pi >= 0 && dirA.y < -1e-4) {
      let tf = -ro.y / dirA.y;
      if (tf > 1e-4 && tf < maxTA) { maxTA = tf; hitFloor = true; }
    }
    let hitA = traceGridRay(ro, dirA, pi, maxTA);
    var occ = 0.0;
    if (hitA.id >= 0) { occ = aoFade(hitA.t); }
    else if (hitFloor) { occ = aoFade(maxTA); }
    let visA = 1.0 - occ;

    if (isOdd) { accR1 += rCol; accA1 += visA; }
    else       { accR0 += rCol; accA0 += visA; }
  }

  gtHalves[pix] += vec4f(accR0 / halfN, accA0 / halfN);
  gtHalves[pix1] += vec4f(accR1 / halfN, accA1 / halfN);
}
`;

// ---- Strided Sampler Compute (extracts strided G-buffer roughness + method outputs into compact readback buffer for ?bench=1) ----
export const SHADER_STRIDE_READ = /* wgsl */`
struct ReadU { w: u32, h: u32, stride: u32, packedAO: u32 };
@group(0) @binding(0) var<uniform> ru: ReadU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbAlbR: texture_2d<f32>;
@group(0) @binding(4) var texRefl: texture_2d<f32>;
@group(0) @binding(5) var texAO: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> outVals: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outMeta: array<vec4f>;

@compute @workgroup_size(8, 8)
fn csStrideRead(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x; let gy = id.y;
  if (gx >= ru.w || gy >= ru.h) { return; }
  let pix = gy * ru.w + gx;
  let xy = vec2i(i32(gx * ru.stride + (ru.stride >> 1u)), i32(gy * ru.stride + (ru.stride >> 1u)));
  let gp = textureLoad(gbPos, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let rC = textureLoad(texRefl, xy, 0);
  let aoVal = select(textureLoad(texAO, xy, 0).r, rC.a, ru.packedAO != 0u);
  outVals[pix] = vec4f(rC.rgb, aoVal);
  let isLit = select(0.0, 1.0, gp.w >= -1.5 && gn.w >= -0.5);
  outMeta[pix] = vec4f(isLit, ga.w, gn.w, gp.w);
}
`;

// ---- Pass 7: Interactive Composite & Visualization (all 8 view modes + ACES tonemap + error heatmap) ----
export const SHADER_COMPOSITE = /* wgsl */`
struct CompU {
  w: f32, h: f32, mode: f32, splitX: f32,
  gtW: f32, gtH: f32, gtStride: f32, gtReady: f32,
};
@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var texDirect: texture_2d<f32>;
@group(0) @binding(2) var texReflA: texture_2d<f32>;
@group(0) @binding(3) var texAoA: texture_2d<f32>;
@group(0) @binding(4) var texReflB: texture_2d<f32>;
@group(0) @binding(5) var texAoB: texture_2d<f32>;
@group(0) @binding(6) var gbNorm: texture_2d<f32>;
@group(0) @binding(7) var gbAlbR: texture_2d<f32>;
@group(0) @binding(8) var<storage, read> gtHalves: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn tonemap(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}

fn inferno(t0: f32) -> vec3f {
  let t = clamp(t0, 0., 1.);
  let c0 = vec3f(0.03, 0.03, 0.12);
  let c1 = vec3f(0.45, 0.10, 0.45);
  let c2 = vec3f(0.88, 0.34, 0.18);
  let c3 = vec3f(0.99, 0.94, 0.45);
  if (t < 0.33) { return mix(c0, c1, t * 3.); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) * 3.); }
  return mix(c2, c3, (t - 0.66) * 3.);
}

@fragment fn fsComposite(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let mode = i32(cu.mode + 0.5);
  let dir = textureLoad(texDirect, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let dither = (fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5) / 255.;

  // Mode 6: Analytic Soft AO visualization
  if (mode == 6) {
    if (dir.a < 0.5) { return vec4f(tonemap(dir.rgb) * 0.25 + dither, 1.); }
    let ao = textureLoad(texAoA, xy, 0).r;
    return vec4f(vec3f(pow(clamp(ao, 0., 1.), 1. / 2.2)) + dither, 1.);
  }

  // Mode 7: Error Heatmap vs 256-spp GT (4x scaled tonemapped RGB error)
  if (mode == 7) {
    if (dir.a < 0.5) { return vec4f(0.04, 0.05, 0.08, 1.); }
    if (cu.gtReady < 0.5) {
      let aR = textureLoad(texReflA, xy, 0).rgb;
      return vec4f(tonemap(dir.rgb + aR) + dither, 1.);
    }
    let st = max(u32(cu.gtStride + 0.5), 1u);
    let gw = max(u32(cu.gtW), 1u);
    let gh = max(u32(cu.gtH), 1u);
    let gx = min(u32(max(xy.x, 0)) / st, gw - 1u);
    let gy = min(u32(max(xy.y, 0)) / st, gh - 1u);
    let idx = gy * gw + gx;
    let gt = 0.5 * (gtHalves[idx] + gtHalves[idx + gw * gh]);
    let aR = textureLoad(texReflA, xy, 0).rgb;
    let err = length(tonemap(aR) - tonemap(gt.rgb)) / sqrt(3.0);
    return vec4f(inferno(err * 4.5) + dither, 1.);
  }

  // Sky or glowing emitter passes directly through tonemap
  if (dir.a < 0.5) {
    return vec4f(tonemap(dir.rgb) + dither, 1.);
  }

  let met = clamp(gn.w, 0., 1.);
  let diffW = 1.0 - met * 0.85;
  let ambBase = ga.rgb * diffW * ((0.18 + 0.14 * max(gn.y, 0.)) * vec3f(0.45, 0.54, 0.72));

  // Mode 5: Split view (Left: Analytic 1-Cone | Right: 16-spp MC)
  if (mode == 5) {
    let splitPx = cu.splitX * cu.w;
    if (abs(frag.x - splitPx) < 1.2) {
      return vec4f(0.55, 0.88, 0.82, 1.0);
    }
    let useRight = frag.x > splitPx;
    let rC = select(textureLoad(texReflA, xy, 0), textureLoad(texReflB, xy, 0), useRight);
    let ao = select(textureLoad(texAoA, xy, 0).r, textureLoad(texAoB, xy, 0).r, useRight);
    let col = dir.rgb + ambBase * ao + rC.rgb;
    return vec4f(tonemap(col) + dither, 1.);
  }

  // Mode 2: 1-spp MC + 3-pass Denoise (denoised texReflA has rgb = refl, a = ao!)
  if (mode == 2) {
    let rC = textureLoad(texReflA, xy, 0);
    let ao = rC.a;
    let col = dir.rgb + ambBase * ao + rC.rgb;
    return vec4f(tonemap(col) + dither, 1.);
  }

  // Modes 0 (Analytic), 1 (1-spp MC), 3 (16-spp MC), 4 (64-spp MC)
  let rC = textureLoad(texReflA, xy, 0);
  let ao = textureLoad(texAoA, xy, 0).r;
  let col = dir.rgb + ambBase * ao + rC.rgb;
  return vec4f(tonemap(col) + dither, 1.);
}
`;
