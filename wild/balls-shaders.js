// Shaders for wild/balls.html: scalable dynamic lit colliding bodies showcase (wild/BALLS_BRIEF.md + wild/SCALE_BRIEF.md).
// Generalized GxGxG uniform GPU spatial grid (G in {16, 32, 48, 64}) drives:
//   1. GPU rigid-body physics broad phase + 24-bit-index 64²/128² shadow tile binner (up to 16M bodies)
//   2. Two-tier grid light structure (per-cell near emitter lists + 8x8x8 coarse far super-grid) scaling to all-glowing scenes
//   3. Dynamic 1-bounce form-factor GI colour bleed + 1-to-2-bounce mirror reflections with emitter occlusion
//   4. Brute-force 64-ray Monte Carlo + exact ray-cast slow reference with 32/32 half-split noise floor.
// Every lighting and clustering technique here is published prior art; this is a scaling & integration demonstration.

import { GPU_PHYS_WGSL } from './gpu-physics.js';

export const SHADER_STIR = /* wgsl */`
struct StirU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  strength: f32, pad0: f32, pad1: f32, pad2: f32,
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
  let r2 = p.x * p.x + p.z * p.z;
  let r = sqrt(max(r2, 1e-4));
  let invR = 1. / r;
  let tang = vec3f(-p.z * invR, 0., p.x * invR);
  let radDir = vec3f(p.x * invR, 0., p.z * invR);
  let ang = atan2(p.z, p.x);
  let swirlSign = sin(u.time * 0.28);
  let wave = sin(ang * 2. - u.time * 1.45 + f32(i % 7u) * 0.15);
  let lowMask = clamp(1. - p.y / max(H * 0.55, 3.5), 0., 1.);
  let radialMask = clamp(r / (H * 0.85), 0.12, 1.);

  var acc = tang * (u.strength * (0.75 + 0.45 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
  let ringTarget = H * (0.48 + 0.18 * sin(u.time * 0.6 + f32(i % 13u)));
  acc += radDir * clamp((ringTarget - r) * 0.35, -1.6, 1.6) * lowMask;
  let lift = max(0., wave - 0.35) * u.strength * 0.85 * clamp(1. - p.y / max(H * 0.3, 2.2), 0., 1.);
  acc.y += lift;

  var v = b.vel_im.xyz + acc * u.dt;
  let maxSpd = 6.5;
  let sp = length(v);
  if (sp > maxSpd) { v *= maxSpd / sp; }
  b.vel_im = vec4f(v, b.vel_im.w);
  bodies[i] = b;
}
`;

// Physics prep with workgroup-reduced maxR (cnts[3]) and maxY (cnts[4] = max_i(pos.y + r))
// so the spatial grid fits Y tightly to the actual pile height each frame.
export const SHADER_BALLS_PREP = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>; // [pairCnt, epaCnt, contactCnt, maxRadBits, maxYBits]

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
      var wa = b.w_bnd.x; var wb = b.w_bnd.y;
      if (mm == 1 || mm == 2) {
        let phase = fract((u.time * .25 + b.shape.w) * .5) * 2.;
        let s = ease(abs(phase - 1.));
        wa = 1. - s; wb = s * select(1., .47, mm == 1);
      } else if (mm == 3) {
        let phase = fract((u.time * .3 + b.shape.w) * .5) * 2.;
        wa = 1.; wb = .03 + .24 * ease(abs(phase - 1.));
      } else if (mm == 4) {
        let s = .5 + .5 * sin(u.time * 1.4 + b.shape.w);
        wa = 1. - s; wb = s;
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
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) {
      shMaxR[tid] = max(shMaxR[tid], shMaxR[tid + s]);
      shMaxY[tid] = max(shMaxY[tid], shMaxY[tid + s]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    atomicMax(&cnts[3], bitcast<u32>(shMaxR[0]));
    atomicMax(&cnts[4], bitcast<u32>(shMaxY[0]));
  }
}
`;

// Clamped indirect dispatch prep: prevents workgroup overflow even when pair/contact counts saturate buffers,
// while leaving raw unclamped cnts[0..2] intact for exact overflow telemetry.
export const SHADER_SCALE_INDIRECT = /* wgsl */`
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

// Generalized GxGxG uniform GPU spatial grid (G in {16, 32, 48, 64}, G^3 <= 262,144 cells)
// with 2-level parallel prefix scan + broad phase + wall contacts.
export const SHADER_SCALE_GRID = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };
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
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2. * maxR + MARGIN + 1e-3, (2. * u.half) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  let maxY = bitcast<f32>(atomicLoad(&cnts[4]));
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
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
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
  let cnt = select(0u, atomicLoad(&gridCounts[idx]), inB);
  shScan[tid] = cnt;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shScan[tid - 1u], tid > 0u);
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
  // Each thread handles 4 blocks -> supports up to 1,024 blocks = 262,144 cells (64^3)
  let lo = tid * 4u;
  var s = 0u;
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) { s += blockSums[bi]; }
  }
  shScan[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shScan[tid - 1u], tid > 0u);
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
  // Build conservative +-1 fine-cell dilated 16^3 coarse occupancy bitmask (512 bytes)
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
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let c = bodyCell(pi, gridCellSizeXZ(), gridCellSizeY());
  let slot = atomicAdd(&gridCursors[cellFlat(c)], 1u);
  gridIdx[slot] = i;
  gridPosR[slot] = vec4f(pi, select(P.a.x, -P.a.x, P.col.w > .5));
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
  let maxC = u32(u.maxContacts);
  if (!asleepI) {
    var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
    var wD = array<f32, 5>(0., -H, -H, -H, -H);
    var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
    for (var wi = 0; wi < 5; wi++) {
      let wn = wN[wi]; let wd = wD[wi];
      if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
      if (P.a.y < 0.5 && P.w.y <= 0.) {
        // Exact single contact for spheres against flat arena walls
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
          let d = pr.xyz - pi;
          let rj = abs(pr.w);
          let rSum = ri + rj;
          let r = rSum + MARGIN;
          let d2 = dot(d, d);
          if (d2 <= r * r) {
            if (isBallI && (parts[j].a.y < 0.5 && parts[j].w.y <= 0.)) {
              let dist = sqrt(max(d2, 1e-12));
              let n = select(vec3f(0., 1., 0.), d / dist, dist > 1e-5);
              let depth = rSum - dist;
              let pt = pi + n * (ri - 0.5 * depth);
              let slot = atomicAdd(&cnts[2], 1u);
              if (slot < maxC) { contacts[slot] = Contact(i32(i), i32(j), depth, 0., vec4f(n, 0.), vec4f(pt, 0.)); }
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

// 24-bit body index shadow tile binner (supports up to 16.7M bodies, SH_G = 64 or 128).
// Packs (zHiQ8 << 24u) | (idx & 0xffffffu) into shList and records total ref count in shMeta[3].w (or shStats[0]).
export const SHADER_SCALE_SHADOW_BIN = /* wgsl */`
struct ShBinU {
  sun: vec4f,   // xyz: normalized sunDir, w: amp
  uAx: vec4f,   // xyz: shU axis, w: nBodies
  vAx: vec4f,   // xyz: shV axis, w: G (64 or 128)
  opt: vec4f,   // x: maxRefs, y: invLy, z: enabled, w: pad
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
@group(0) @binding(8) var<storage, read_write> shDiag: array<u32, 4>; // [totalRefs, maxRefs, overflowed, G]

var<workgroup> shRed0: array<f32, 256>;
var<workgroup> shRed1: array<f32, 256>;
var<workgroup> shRed2: array<f32, 256>;
var<workgroup> shRed3: array<f32, 256>;
var<workgroup> shRed4: array<f32, 256>;
var<workgroup> shRed5: array<f32, 256>;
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
  shRed0[tid] = yMin;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { shRed0[tid] = min(shRed0[tid], shRed0[tid + s]); }
    workgroupBarrier();
  }
  let gYMin = shRed0[0];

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
  shRed0[tid] = uMin; shRed1[tid] = uMax; shRed2[tid] = vMin; shRed3[tid] = vMax;
  shRed4[tid] = zMin; shRed5[tid] = zMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      shRed0[tid] = min(shRed0[tid], shRed0[tid + s]);
      shRed1[tid] = max(shRed1[tid], shRed1[tid + s]);
      shRed2[tid] = min(shRed2[tid], shRed2[tid + s]);
      shRed3[tid] = max(shRed3[tid], shRed3[tid + s]);
      shRed4[tid] = min(shRed4[tid], shRed4[tid + s]);
      shRed5[tid] = max(shRed5[tid], shRed5[tid + s]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let gF = sb.vAx.w;
    if (n == 0u || sb.opt.z < .5) {
      shMeta[0] = vec4f(sb.uAx.xyz, 0.);
      shMeta[1] = vec4f(sb.vAx.xyz, 0.);
      shMeta[2] = vec4f(1., 1., gF, 0.);
      shMeta[3] = vec4f(0., 0., 1e9, 0.);
    } else {
      let invU = gF / max(shRed1[0] - shRed0[0], 1e-3);
      let invV = gF / max(shRed3[0] - shRed2[0], 1e-3);
      let zScale = 255. / max(shRed5[0] - shRed4[0], 1e-3);
      shMeta[0] = vec4f(sb.uAx.xyz, shRed0[0]);
      shMeta[1] = vec4f(sb.vAx.xyz, shRed2[0]);
      shMeta[2] = vec4f(invU, invV, gF, 1.);
      shMeta[3] = vec4f(shRed4[0], zScale, shRed5[0], 1.);
    }
  }
}

@compute @workgroup_size(64)
fn csShCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(sb.uAx.w) || sb.opt.z < .5) { return; }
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
  let perT = (nCells + 255u) / 256u;
  let lo = tid * perT; let hi = min(lo + perT, nCells);
  var sum = 0u;
  for (var i = lo; i < hi; i++) { sum += atomicLoad(&shCounts[i]); }
  shScanU[tid] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScanU[tid - off], tid >= off);
    workgroupBarrier();
    shScanU[tid] += val;
    workgroupBarrier();
  }
  let total = shScanU[255u];
  let maxRefs = u32(sb.opt.x);
  if (tid == 0u) {
    shDiag[0] = total;
    shDiag[1] = maxRefs;
    shDiag[2] = select(0u, 1u, total > maxRefs);
    shDiag[3] = G;
    if (total > maxRefs) { shMeta[2].w = 0.; }
  }
  var acc = select(0u, shScanU[tid - 1u], tid > 0u);
  for (var i = lo; i < hi; i++) {
    let cnt = atomicLoad(&shCounts[i]);
    shGrid[i] = vec2u(acc, select(cnt, 0u, total > maxRefs));
    atomicStore(&shCursors[i], acc);
    acc += cnt;
  }
}

@compute @workgroup_size(64)
fn csShFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(sb.uAx.w) || shMeta[2].w < .5) { return; }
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

// Shared core WGSL for wild/balls.html: Part, Mat, Emit, CoarseLight, exact ray-sphere + support-map ray/shadow,
// 24-bit shadow tiles, and generalized GxGxG grid traversal + two-tier grid lights.
export const BALLS_COMMON_WGSL = (S, useTex) => /* wgsl */`
struct BallsU {
  pos: vec4f,    // camPos.xyz, panelShiftX
  right: vec4f,  // right.xyz, tan*aspect
  up: vec4f,     // up.xyz, tan
  fwd: vec4f,    // fwd.xyz, softAmp
  view: vec4f,   // w, h, nBodies, shadowOn
  sun: vec4f,    // sunDir.xyz, HALF
  shU: vec4f,
  shV: vec4f,
  shInfo: vec4f, // invU, invV, G, enabled
  shZ: vec4f,    // zMin, zScale (255/span), zMax, useZ
  grid: vec4f,   // originX, originY, originZ, cellSizeXZ
  feat: vec4f,   // nEmit, flagsBitmask (1=direct,2=emit,4=bounce,8=refl), emitScale, bounceScale
  scale: vec4f,  // gridG, maxNearSh, nearRad, emitGain
  gridY: vec4f,  // cellSizeY, pileMaxY, maxR, coarseS
  coarseOcc: array<vec4u, 32>, // 16^3 dilated occupancy bitmask (512 bytes in uniform constant cache)
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_mir: vec4f, alb_r: vec4f }; // emit.xyz, w: mirrorness (1=mirror, 0=matte, -1=emitter); alb.xyz, r
struct Emit { pos_r: vec4f, col_id: vec4f };   // xyz: world pos, w: radius; xyz: emit RGB, w: body id
struct CoarseLight { pos_r: vec4f, flux_box: vec4f }; // xyz: flux centroid, w: effR; rgb: sum(col*r^2), w: packed (cx | cz<<4 | cy<<8)
struct CoarseLightsU { hdr: vec4u, items: array<CoarseLight, 512> }; // hdr.x = activeCount, hdr.y = strideXZ (G/16), hdr.z = ySplit
struct Hit  { t: f32, n: vec3f, ok: bool };

const S_MAP = ${S};

@group(0) @binding(0) var<uniform> u: BallsU;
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
fn perp(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cr(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cr(a, b); let s2 = cr(b, c); let s3 = cr(c, a);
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
  let s = sqrt(disc);
  var t = -b - s;
  if (t <= 1e-4) {
    t = -b + s;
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
    w = perp(b - a); if (dot(w, a) > 0.) { w = -w; }
    if (dot(w, w) < 1e-16) { return r; }
    dC = normalize(w.x * e1 + w.y * e2); C = sup(pi, dC); cc = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(cc, w) < 0.) { return r; }
    var q = perp(cc - a); if (dot(q, b - a) > 0.) { q = -q; }
    if (dot(q, a) < 0.) { b = cc; B = C; dB = dC; continue; }
    q = perp(cc - b); if (dot(q, a - b) > 0.) { q = -q; }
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
    if (inTri(x, a, b)) { C = X; cc = x; dC = m; } else if (inTri(x, b, cc)) { A = X; a = x; dA = m; } else { B = X; b = x; dB = m; }
  }
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > .97 && tp - tl > 2e-5 * rb) {
    let q = (cr(b, cc) * dA + cr(cc, a) * dB + cr(a, b) * dC) * sign(cr(b, cc) + cr(cc, a) + cr(a, b));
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
  var d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - ol; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e));
  if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 8; k++) {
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
    if (dUp - dLo < 2e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}

fn shadowPartVis(pi: i32, P: Part, oc: vec3f, b: f32, perp2: f32, l: vec3f, amp: f32) -> f32 {
  let rb = P.a.x;
  let tc0 = -b;
  let penBound = amp * max(tc0 + rb, 0.);
  let rCore = 0.46 * rb - penBound;
  if (tc0 > rb && rCore > 0. && perp2 <= rCore * rCore) { return 0.; }
  let ol = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = vec3f(dot(P.m0.xyz, l), dot(P.m1.xyz, l), dot(P.m2.xyz, l));
  let s0 = -ol - dot(-ol, d) * d;
  var e = select(normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))), normalize(s0), dot(s0, s0) > 1e-12);
  var s = sup(pi, e) - ol; var ta = dot(s, d); var fa = s - ta * d;
  var bestLo = dot(-fa, e);
  if (bestLo >= penBound) { return 1.; }
  let d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - ol; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e));
  if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 4; k++) {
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
    if (dUp - dLo < 6e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}

fn skyCol(d: vec3f) -> vec3f {
  let t = clamp(d.y * 1.35 + .18, 0., 1.);
  return mix(vec3f(.14, .17, .24), vec3f(.04, .08, .18), t);
}
fn floorAlbedo(p: vec3f) -> vec3f {
  let ch = (floor(p.x * .5) + floor(p.z * .5)) - 2. * floor((floor(p.x * .5) + floor(p.z * .5)) * .5);
  var alb = mix(vec3f(.24, .25, .28), vec3f(.32, .33, .36), ch);
  if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= .42; }
  return alb;
}
fn camRay(fragXY: vec2f) -> vec3f {
  let uv = (fragXY / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
}
fn gridG() -> i32 { return i32(u.scale.x); }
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
`;

// 24-bit body-index shadow tile lookup (expects shGrid @b6/11, shList @b7/12)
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
    let tile = shGrid[u32(ty * G + tx)]; let end = tile.x + tile.y;
    var vis = 1.;
    for (var t = tile.x; t < end; t++) {
      let ent = shList[t];
      if (useZ && (ent >> 24u) < pZq) { continue; }
      let i = i32(ent & 0xffffffu); if (i == own) { continue; }
      vis = min(vis, shadowPart(i, p, l, amp));
      if (vis <= 0.01) { return 0.; }
    }
    return vis;
  }
  let np = i32(u.view.z);
  var vis = 1.;
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    vis = min(vis, shadowPart(i, p, l, amp));
    if (vis <= 0.01) { return 0.; }
  }
  return vis;
}
`;

// Generalized GxGxG anisotropic grid-DDA occlusion (fast 3/4-cell neighbor test matching HEAD at 16k + Y-neighbor when flattened at 262k)
const GRID_TRACE_FN = /* wgsl */`
fn gridSegmentVis(ro: vec3f, d: vec3f, maxT: f32, emitR: f32, own: i32, emitId: i32, exactShape: bool) -> f32 {
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(u.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(
    select(1. / d.x, 1e12, abs(d.x) < 1e-8),
    select(1. / d.y, 1e12, abs(d.y) < 1e-8),
    select(1. / d.z, 1e12, abs(d.z) < 1e-8)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxT, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  if (tNear >= tFar) { return 1.; }

  let pStart = ro + d * (tNear + min(1e-4, 0.5 * (tFar - tNear)));
  var cell = clamp(vec3i(floor((pStart - gMin) * invCellSz)), vec3i(0), vec3i(G - 1));
  let step = vec3i(select(-1, 1, d.x >= 0.), select(-1, 1, d.y >= 0.), select(-1, 1, d.z >= 0.));
  let nextB = gMin + vec3f(cell + max(step, vec3i(0))) * cellSz;
  var tMax = vec3f(
    select((nextB.x - ro.x) * invD.x, 1e12, abs(d.x) < 1e-8),
    select((nextB.y - ro.y) * invD.y, 1e12, abs(d.y) < 1e-8),
    select((nextB.z - ro.z) * invD.z, 1e12, abs(d.z) < 1e-8)
  );
  let tDelta = abs(cellSz * invD);
  let angR = clamp(emitR / max(maxT, 0.25), 0.015, 0.22);
  let flatY = cellSz.y < cellSz.x * 0.85;

  var vis = 1.;
  for (var it = 0; it < 20; it++) {
    let gc = gridCells[gridFlat(cell)];
    let end = gc.x + gc.y;
    for (var k = gc.x; k < end; k++) {
      let j = i32(gridIdx[k]);
      if (j == own || j == emitId) { continue; }
      let pr = gridPosR[k]; let rj = abs(pr.w);
      let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
      if (tc <= 0. || tc >= maxT) { continue; }
      let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
      if (perp2 >= rTot * rTot) { continue; }
      let P = parts[j];
      if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
      else if (!exactShape) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj * 0.78)); }
      else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
      if (vis <= 0.01) { return 0.; }
    }
    let pMid = ro + d * min(min(tMax.x, min(tMax.y, tMax.z)), tFar);
    let fPos = (pMid - gMin) * invCellSz - vec3f(cell);
    let ox = select(-1, 1, fPos.x > 0.5);
    let oz = select(-1, 1, fPos.z > 0.5);
    let nxCell = clamp(cell + vec3i(ox, 0, 0), vec3i(0), vec3i(G - 1));
    if (nxCell.x != cell.x) {
      let gc2 = gridCells[gridFlat(nxCell)];
      for (var k = gc2.x; k < gc2.x + gc2.y; k++) {
        let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        let P = parts[j];
        if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else if (!exactShape) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj * 0.78)); }
        else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
        if (vis <= 0.01) { return 0.; }
      }
    }
    let nzCell = clamp(cell + vec3i(0, 0, oz), vec3i(0), vec3i(G - 1));
    if (nzCell.z != cell.z) {
      let gc3 = gridCells[gridFlat(nzCell)];
      for (var k = gc3.x; k < gc3.x + gc3.y; k++) {
        let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        let P = parts[j];
        if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else if (!exactShape) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj * 0.78)); }
        else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
        if (vis <= 0.01) { return 0.; }
      }
    }
    if (flatY) {
      let oy = select(-1, 1, fPos.y > 0.5);
      let nyCell = clamp(cell + vec3i(0, oy, 0), vec3i(0), vec3i(G - 1));
      if (nyCell.y != cell.y) {
        let gc4 = gridCells[gridFlat(nyCell)];
        for (var k = gc4.x; k < gc4.x + gc4.y; k++) {
          let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
          let pr = gridPosR[k]; let rj = abs(pr.w);
          let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
          if (tc <= 0. || tc >= maxT) { continue; }
          let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
          if (perp2 >= rTot * rTot) { continue; }
          let P = parts[j];
          if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
          else if (!exactShape) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj * 0.78)); }
          else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
          if (vis <= 0.01) { return 0.; }
        }
      }
    }
    var tNext = 0.;
    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) { tNext = tMax.x; cell.x += step.x; tMax.x += tDelta.x; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    } else {
      if (tMax.y < tMax.z) { tNext = tMax.y; cell.y += step.y; tMax.y += tDelta.y; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    }
    if (tNext >= tFar || any(cell < vec3i(0)) || any(cell >= vec3i(G))) { break; }
  }
  return vis;
}

struct TraceRes { t: f32, n: vec3f, id: i32 };

fn traceGridRay(ro: vec3f, rd: vec3f, own: i32) -> TraceRes {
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
  let tFar  = min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z)));
  var best = TraceRes(1e9, vec3f(0., 1., 0.), -1);
  if (tNear >= tFar) { return best; }

  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let coarseSz = cellSz * f32(coarseS);
  let invCoarseSz = invCellSz * (1. / f32(coarseS));
  let step = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let posStep = max(step, vec3i(0));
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
      if (tMaxC.x < tMaxC.z) { tNextC = tMaxC.x; nextQ.x += step.x; tMaxC.x += tDeltaC.x; }
      else { tNextC = tMaxC.z; nextQ.z += step.z; tMaxC.z += tDeltaC.z; }
    } else {
      if (tMaxC.y < tMaxC.z) { tNextC = tMaxC.y; nextQ.y += step.y; tMaxC.y += tDeltaC.y; }
      else { tNextC = tMaxC.z; nextQ.z += step.z; tMaxC.z += tDeltaC.z; }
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
          if (tMaxF.x < tMaxF.z) { tNextF = tMaxF.x; cell.x += step.x; tMaxF.x += tDeltaF.x; }
          else { tNextF = tMaxF.z; cell.z += step.z; tMaxF.z += tDeltaF.z; }
        } else {
          if (tMaxF.y < tMaxF.z) { tNextF = tMaxF.y; cell.y += step.y; tMaxF.y += tDeltaF.y; }
          else { tNextF = tMaxF.z; cell.z += step.z; tMaxF.z += tDeltaF.z; }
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

// Two-tier grid emitter irradiance (O(1) per pixel from 32 lights to 65,536+ every-body-glowing!):
//   Tier 1 (near): individual emitters in [c0-nearR .. c0+nearR] fine cells of emitCells/emitGrid with grid-DDA occlusion
//                  (capped at maxSh shadowed rays/pixel; excess near emitters in ultra-dense all-glowing piles use local atten).
//   Tier 2 (far):  compact 16x2x16 coarse super-grid (coarseU) for coarse cells disjoint from the near fine box.
const EMIT_GRID_EVAL_FN = /* wgsl */`
fn evalEmitIrradGrid(p: vec3f, n: vec3f, own: i32, exactShape: bool, maxSh: u32) -> vec3f {
  let G = gridG();
  let cellSz = gridCellSz();
  let cellRad = 0.67 * length(cellSz);
  let c0 = gridCellOf(p);
  let nearR = i32(u.scale.z);
  let nearRY = clamp(i32(ceil(f32(nearR) * cellSz.x / cellSz.y - 0.15)), nearR, 6);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  let x0 = max(c0.x - nearR, 0); let x1 = min(c0.x + nearR, G - 1);
  let y0 = max(c0.y - nearRY, 0); let y1 = min(c0.y + nearRY, maxCY);
  let z0 = max(c0.z - nearR, 0); let z1 = min(c0.z + nearR, G - 1);
  let pOff = p + n * 0.008;
  let gain = u.scale.w;
  var irrad = vec3f(0.);
  var shUsed = 0u;

  for (var cz = z0; cz <= z1; cz++) {
    for (var cy = y0; cy <= y1; cy++) {
      for (var cx = x0; cx <= x1; cx++) {
        let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
        if (ec.y == 0u) { continue; }
        let cellCtr = u.grid.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
        if (dot(cellCtr - p, n) < -cellRad) { continue; }
        let end = ec.x + ec.y;
        for (var k = ec.x; k < end; k++) {
          let e = emitGrid[k];
          let eid = i32(e.col_id.w + .5);
          if (eid == own) { continue; }
          let v = e.pos_r.xyz - p;
          let d2 = dot(v, v);
          if (d2 >= 180.) { continue; }
          let d = sqrt(max(d2, 1e-6));
          let re = e.pos_r.w;
          let dir = v / d;
          let ndl = dot(n, dir);
          if (ndl * d + re <= 0.) { continue; }
          let sin2 = min(1., (re * re) / max(d2, re * re));
          let cosTerm = select(max(ndl, 0.), clamp((ndl * d + re) / (2. * re), 0., 1.) * 0.5, ndl < 0.05);
          let base = e.col_id.rgb * (gain * sin2 * cosTerm);
          if (dot(base, vec3f(1.)) < 0.008) { continue; }
          if (shUsed < maxSh) {
            shUsed += 1u;
            let vis = gridSegmentVis(pOff, dir, max(d - re, 0.01), re, own, eid, exactShape);
            irrad += base * vis;
          } else {
            // Smooth fallback attenuation when >maxSh emitters pack inside the same near cells (e.g. all-glowing mode)
            irrad += base * 0.28;
          }
        }
      }
    }
  }

  // Far tier: 16x2x16 coarse light aggregates for coarse cells strictly outside [x0..x1, y0..y1, z0..z1]
  let nCoarse = coarseU.hdr.x;
  let strideXZ = i32(coarseU.hdr.y);
  let ySplit = i32(coarseU.hdr.z);
  for (var ci = 0u; ci < nCoarse; ci++) {
    let cl = coarseU.items[ci];
    let packed = u32(cl.flux_box.w + 0.5);
    let ccx = i32(packed & 15u) * strideXZ;
    let ccz = i32((packed >> 4u) & 15u) * strideXZ;
    let ccyBit = i32((packed >> 8u) & 1u);
    let ccy0 = select(ySplit, 0, ccyBit == 0);
    let ccy1 = select(G - 1, ySplit - 1, ccyBit == 0);
    if (ccx + strideXZ - 1 >= x0 && ccx <= x1 &&
        ccy1 >= y0 && ccy0 <= y1 &&
        ccz + strideXZ - 1 >= z0 && ccz <= z1) { continue; }
    let v = cl.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 >= 260.) { continue; }
    let rEff = cl.pos_r.w;
    let d = sqrt(max(d2, 1e-4));
    let dir = v / d;
    let ndl = max(dot(n, dir), 0.);
    if (ndl <= 1e-3) { continue; }
    // Far-field pile transmittance (~0.22 average horizon visibility across distant packed bodies)
    irrad += cl.flux_box.rgb * (gain * ndl / max(d2, rEff * rEff) * 0.22);
  }
  return irrad * u.feat.z;
}
`;

// Build per-cell emitter grid + 8x8x8 coarse light aggregates + per-body diffuse radiance for 1-bounce GI.
export const SHADER_EMIT_GRID = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> emitIds: array<u32>;
@group(0) @binding(6) var<storage, read> physCnts: array<u32>;
@group(0) @binding(7) var<storage, read_write> gridMetaOut: array<vec4f, 2>;
@group(0) @binding(8) var<storage, read_write> emitCounts: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> emitCells: array<vec2u>;
@group(0) @binding(10) var<storage, read_write> emitCursors: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> emitGrid: array<Emit>;
@group(0) @binding(12) var<uniform> gcfg: GridCfg;
@group(0) @binding(13) var<storage, read_write> emitBlockSums: array<u32>;
@group(0) @binding(14) var<storage, read_write> coarseOut: CoarseLightsU;

fn curMaxR() -> f32 { return bitcast<f32>(physCnts[3]); }
fn curMaxY() -> f32 { return bitcast<f32>(physCnts[4]); }
fn curCellSizeXZ() -> f32 {
  let maxR = curMaxR();
  return max(max(2. * maxR + 0.013, (2. * u.sun.w) / f32(gcfg.gridG)), 0.5);
}
fn curCellSizeY() -> f32 {
  let maxR = curMaxR();
  let maxY = curMaxY();
  return max(max(2. * maxR + 0.013, (maxY + 0.5) / f32(gcfg.gridG)), 0.5);
}
fn emitCellOf(p: vec3f, csXZ: f32, csY: f32) -> vec3i {
  let o = vec3f(-u.sun.w, 0., -u.sun.w);
  return clamp(vec3i(floor((p - o) / vec3f(csXZ, csY, csXZ))), vec3i(0), vec3i(i32(gcfg.gridG) - 1));
}
fn eFlat(c: vec3i) -> u32 {
  let G = i32(gcfg.gridG);
  return u32((c.z * G + c.y) * G + c.x);
}

@compute @workgroup_size(64)
fn csEmitCount(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  let csXZ = curCellSizeXZ();
  let csY = curCellSizeY();
  if (k == 0u) {
    let G = i32(gcfg.gridG);
    let coarseS = max((G + 15) / 16, 1);
    let maxR = max(curMaxR(), 0.38);
    let pileMaxY = min(f32(G) * csY, max(curMaxY() + max(0.75, 2. * maxR), csY));
    gridMetaOut[0] = vec4f(-u.sun.w, 0., -u.sun.w, csXZ);
    gridMetaOut[1] = vec4f(csY, pileMaxY, maxR, f32(coarseS));
  }
  let ne = u32(u.feat.x);
  if (k >= ne) { return; }
  let bi = emitIds[k];
  let P = parts[bi];
  let c = emitCellOf(vec3f(P.m0.w, P.m1.w, P.m2.w), csXZ, csY);
  atomicAdd(&emitCounts[eFlat(c)], 1u);
}

var<workgroup> shEScan: array<u32, 256>;
@compute @workgroup_size(256)
fn csEmitScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let inB = idx < gcfg.nCells;
  let cnt = select(0u, atomicLoad(&emitCounts[idx]), inB);
  shEScan[tid] = cnt;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shEScan[tid - off], tid >= off);
    workgroupBarrier();
    shEScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shEScan[tid - 1u], tid > 0u);
  if (inB) { emitCells[idx] = vec2u(excl, cnt); }
  if (tid == 255u) { emitBlockSums[wid.x] = shEScan[255u]; }
}

@compute @workgroup_size(256)
fn csEmitScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = gcfg.numBlocks;
  let lo = tid * 4u;
  var s = 0u;
  for (var k = 0u; k < 4u; k++) { let bi = lo + k; if (bi < nb) { s += emitBlockSums[bi]; } }
  shEScan[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shEScan[tid - off], tid >= off);
    workgroupBarrier();
    shEScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shEScan[tid - 1u], tid > 0u);
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) { let cur = emitBlockSums[bi]; emitBlockSums[bi] = acc; acc += cur; }
  }
}

@compute @workgroup_size(256)
fn csEmitScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = wid.x * 256u + lid.x;
  if (idx >= gcfg.nCells) { return; }
  let base = emitBlockSums[wid.x];
  let ec = emitCells[idx];
  let start = ec.x + base;
  emitCells[idx] = vec2u(start, ec.y);
  atomicStore(&emitCursors[idx], start);
}

@compute @workgroup_size(64)
fn csEmitFill(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  let ne = u32(u.feat.x);
  if (k >= ne) { return; }
  let bi = emitIds[k];
  let P = parts[bi];
  let M = mats[bi];
  let csXZ = curCellSizeXZ();
  let csY = curCellSizeY();
  let pos = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let c = emitCellOf(pos, csXZ, csY);
  let slot = atomicAdd(&emitCursors[eFlat(c)], 1u);
  emitGrid[slot] = Emit(vec4f(pos, P.a.x), vec4f(M.emit_mir.rgb, f32(bi)));
}

// Aggregate 16x2x16 = 512 coarse cells in 1 workgroup of 256 threads (2 coarse cells per thread) and compact active ones.
var<workgroup> shCoarseCnt: atomic<u32>;
@compute @workgroup_size(256)
fn csCoarseBuild(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid == 0u) { atomicStore(&shCoarseCnt, 0u); }
  workgroupBarrier();
  let G = i32(gcfg.gridG);
  let strideXZ = max((G + 15) / 16, 1);
  let csXZ = curCellSizeXZ();
  let csY = curCellSizeY();
  let maxR = max(curMaxR(), 0.38);
  let pileMaxY = min(f32(G) * csY, max(curMaxY() + max(0.75, 2. * maxR), csY));
  let ySplit = clamp(i32(ceil(pileMaxY / (2. * csY))), 1, max(G - 1, 1));
  let effR = max(f32(strideXZ) * csXZ, f32(ySplit) * csY) * 0.65;
  for (var pIdx = 0u; pIdx < 2u; pIdx++) {
    let cid = tid + pIdx * 256u;
    let cx = i32(cid & 15u);
    let cz = i32((cid >> 4u) & 15u);
    let cy = i32((cid >> 8u) & 1u);
    let fx0 = cx * strideXZ; let fz0 = cz * strideXZ;
    let fx1 = min(fx0 + strideXZ, G); let fz1 = min(fz0 + strideXZ, G);
    let fy0 = select(ySplit, 0, cy == 0);
    let fy1 = select(G, ySplit, cy == 0);
    if (fx0 >= G || fz0 >= G || fy0 >= fy1) { continue; }
    var flux = vec3f(0.);
    var posSum = vec3f(0.);
    var wSum = 0.;
    for (var fz = fz0; fz < fz1; fz++) {
      for (var fy = fy0; fy < fy1; fy++) {
        for (var fx = fx0; fx < fx1; fx++) {
          let ec = emitCells[eFlat(vec3i(fx, fy, fz))];
          if (ec.y == 0u) { continue; }
          let end = ec.x + ec.y;
          for (var k = ec.x; k < end; k++) {
            let e = emitGrid[k];
            let r2 = e.pos_r.w * e.pos_r.w;
            let f = e.col_id.rgb * r2;
            let w = dot(f, vec3f(0.2126, 0.7152, 0.0722));
            flux += f;
            posSum += e.pos_r.xyz * w;
            wSum += w;
          }
        }
      }
    }
    if (wSum > 1e-4) {
      let slot = atomicAdd(&shCoarseCnt, 1u);
      if (slot < 512u) {
        let ctr = posSum / wSum;
        let packed = f32(u32(cx) | (u32(cz) << 4u) | (u32(cy) << 8u));
        coarseOut.items[slot] = CoarseLight(vec4f(ctr, effR), vec4f(flux, packed));
      }
    }
  }
  workgroupBarrier();
  if (tid == 0u) {
    coarseOut.hdr = vec4u(min(atomicLoad(&shCoarseCnt), 512u), u32(strideXZ), u32(ySplit), 0u);
  }
}
`;

// O(1) per-body diffuse outgoing radiance for 1-bounce GI (uses emitCells/emitGrid 3x3x3 + shadow tiles)
export const SHADER_BODY_RAD = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(10) var<storage, read_write> bodyRad: array<vec4f>;
` + SH_TILE_FN + /* wgsl */`

@compute @workgroup_size(64)
fn csBodyRad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  let P = parts[i];
  let M = mats[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let r = P.a.x;
  if (M.emit_mir.w < -0.5) {
    bodyRad[i] = vec4f(M.emit_mir.rgb * u.scale.w, r);
    return;
  }
  let L = normalize(u.sun.xyz);
  var vis = 1.;
  if (u.view.w > .5) { vis = sunlightTiled(c + L * (r + 0.015), L, i32(i)); }
  var rad = M.alb_r.rgb * (vis * 0.42 * vec3f(0.76, 0.72, 0.66) + vec3f(0.11, 0.14, 0.20));

  // O(1) local emitter boost from anisotropic near emitCells
  let G = gridG();
  let cellSz = gridCellSz();
  let c0 = gridCellOf(c);
  let dyRad = clamp(i32(ceil(cellSz.x / cellSz.y - 0.15)), 1, 3);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  var eIrr = vec3f(0.);
  let gain = u.scale.w;
  for (var dz = -1; dz <= 1; dz++) {
    let cz = c0.z + dz; if (cz < 0 || cz >= G) { continue; }
    for (var dy = -dyRad; dy <= dyRad; dy++) {
      let cy = c0.y + dy; if (cy < 0 || cy > maxCY) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let cx = c0.x + dx; if (cx < 0 || cx >= G) { continue; }
        let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
        let end = min(ec.x + ec.y, ec.x + 12u);
        for (var k = ec.x; k < end; k++) {
          let e = emitGrid[k];
          if (u32(e.col_id.w + .5) == i) { continue; }
          let dv = e.pos_r.xyz - c;
          let d2 = dot(dv, dv);
          if (d2 > 22.) { continue; }
          let re = e.pos_r.w;
          eIrr += e.col_id.rgb * (gain * re * re / max(d2, (r + re) * (r + re)));
        }
      }
    }
  }
  rad += M.alb_r.rgb * eIrr * 0.45 * u.feat.z;
  if (M.emit_mir.w > 0.5) { rad *= 0.25; }
  bodyRad[i] = vec4f(rad, r);
}
`;

// Pass 1a: G-Buffer proxy rasterization (far plane extended to 480 for 65k-131k arenas!)
export const SHADER_BALLS_GEOM = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> instIds: array<u32>;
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
struct GOut { @location(0) posId: vec4f, @location(1) norm: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fsGeom(v: V) -> GOut {
  var o: GOut;
  let ro = u.pos.xyz; let rd = normalize(v.p - ro); let pi = i32(v.pi);
  let h = partHit(pi, ro, rd);
  if (!h.ok || h.t <= 1e-3) { discard; return o; }
  let p = ro + h.t * rd; let z = dot(p - ro, u.fwd.xyz);
  o.depth = (z - .1) * 480. / 479.9 / z;
  o.posId = vec4f(p, f32(pi));
  o.norm = vec4f(h.n, 1.);
  return o;
}
`;

// Pass 1b: Direct sun + soft lamp shadows + sky ambient + direct emitter self-emission
export const SHADER_BALLS_DIRECT = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read> mats: array<Mat>;
` + SH_TILE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    let p = gp.xyz; let pi = i32(gp.w + .5);
    let n = normalize(gn.xyz);
    let rd = normalize(p - ro);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) {
      let ndv = max(dot(n, -rd), 0.);
      let selfGain = mix(0.45, 1.0, u.scale.w);
      return vec4f(M.emit_mir.rgb * selfGain * (0.72 + 0.38 * ndv), 1.);
    }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 5e-3, L, pi); }
    let isMir = M.emit_mir.w > 0.5;
    let diffW = select(1.0, 0.12, isMir);
    let specPow = select(28., 160., isMir);
    let specK = select(0.18, 0.9, isMir);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK;
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    let selfEmit = M.emit_mir.rgb * (mix(0.28, 0.65, u.scale.w) * (0.65 + 0.35 * max(dot(n, -rd), 0.)));
    let col = M.alb_r.rgb * diffW * (sun * sunCol + amb) + sun * spec * sunCol + selfEmit;
    return vec4f(col, 1.);
  }
  let rd = camRay(frag.xy);
  var col = skyCol(rd);
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 5e-3, L, -1); }
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 24.) * 0.06;
    let amb = 0.22 * vec3f(.38, .46, .62);
    col = alb * (sun * sunCol + amb) + sun * spec * sunCol;
  }
  return vec4f(col, 1.);
}
`;

// Pass 2: Dynamic light from N glowing bodies via two-tier GxGxG grid + 8x8x8 coarse far lights (7 storage buffers!)
export const SHADER_BALLS_EMITTED = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(12) var<uniform> coarseU: CoarseLightsU;
` + GRID_TRACE_FN + EMIT_GRID_EVAL_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsEmitted(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 2u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.); var pi = -1;
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.); }
    let diffW = select(1.0, 0.12, M.emit_mir.w > 0.5);
    alb = M.alb_r.rgb * diffW;
  } else {
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 6.0) { return vec4f(0.); }
    alb = floorAlbedo(p);
  }
  return vec4f(alb * evalEmitIrradGrid(p, n, pi, true, u32(u.scale.y)), 1.);
}
`;

// Pass 3: Dynamic 1-bounce GI colour bleed over 3x3x3 neighbourhood of GxGxG grid cells
export const SHADER_BALLS_BOUNCE = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsBounce(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 4u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.); var pi = -1;
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.); }
    let diffW = select(1.0, 0.12, M.emit_mir.w > 0.5);
    alb = M.alb_r.rgb * diffW;
  } else {
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 3.0) { return vec4f(0.); }
    alb = floorAlbedo(p);
  }

  let L = normalize(u.sun.xyz);
  let G = gridG();
  let cellSz = gridCellSz();
  let cellRad = 0.67 * length(cellSz);
  let c0 = gridCellOf(p);
  let rCut = cellSz.x * 1.9;
  let rCut2 = rCut * rCut;
  let dyRad = clamp(i32(ceil(rCut / cellSz.y)), 1, 3);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  var bIrr = vec3f(0.);
  var occSum = 0.;

  for (var dz = -1; dz <= 1; dz++) {
    let cz = c0.z + dz; if (cz < 0 || cz >= G) { continue; }
    for (var dy = -dyRad; dy <= dyRad; dy++) {
      let cy = c0.y + dy; if (cy < 0 || cy > maxCY) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let cx = c0.x + dx; if (cx < 0 || cx >= G) { continue; }
        let cellCtr = u.grid.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
        if (dot(cellCtr - p, n) < -cellRad) { continue; }
        let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
        let end = gc.x + gc.y;
        for (var k = gc.x; k < end; k++) {
          let j = i32(gridIdx[k]);
          if (j == pi) { continue; }
          let pr = gridPosR[k];
          let rj = abs(pr.w);
          let v = pr.xyz - p;
          let d2 = dot(v, v);
          if (d2 >= rCut2 || d2 < 1e-6) { continue; }
          let d = sqrt(d2);
          let dir = v / d;
          let nd = dot(n, dir);
          if (nd * d + rj <= 0.) { continue; }
          if (mats[j].emit_mir.w < -0.5) { continue; }
          let ff = (rj * rj / (d2 + rj * rj)) * max(nd, 0.1 * clamp((nd * d + rj) / (2. * rj), 0., 1.));
          let win = clamp(1. - d2 / rCut2, 0., 1.);
          let faceSun = 0.5 + 0.65 * max(dot(-dir, L), 0.);
          bIrr += bodyRad[j].rgb * (ff * win * faceSun);
          occSum += ff * win;
        }
      }
    }
  }
  if (pi >= 0 && n.y < 0. && p.y < 3.0) {
    let flF = clamp(-n.y, 0., 1.) * (1. / (1. + p.y * p.y * 1.2));
    bIrr += floorAlbedo(vec3f(p.x, 0., p.z)) * vec3f(0.55, 0.54, 0.52) * flF * 0.45;
  }
  let packAtten = 1. / (1. + occSum * 0.7);
  return vec4f(alb * bIrr * packAtten * u.feat.w, 1.);
}
`;

// Pass 4: Dynamic 1-to-2-bounce mirror reflections via GxGxG grid DDA + two-tier grid emitter lighting on reflected hits!
export const SHADER_BALLS_REFLECT = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(12) var<storage, read> shList: array<u32>;
@group(0) @binding(13) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(14) var<uniform> coarseU: CoarseLightsU;
` + SH_TILE_FN + GRID_TRACE_FN + EMIT_GRID_EVAL_FN + /* wgsl */`

fn shadeReflHit(ro: vec3f, rd: vec3f, h: TraceRes) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  let emitOn = (u32(u.feat.y) & 2u) != 0u;
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) {
      let selfGain = mix(0.45, 1.0, u.scale.w);
      return M.emit_mir.rgb * selfGain;
    }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 6e-3, L, h.id); }
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    let em = select(vec3f(0.), evalEmitIrradGrid(p, n, h.id, false, min(u32(u.scale.y), 4u)), emitOn);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18 * sun * sunCol;
    let selfEmit = M.emit_mir.rgb * mix(0.28, 0.65, u.scale.w);
    return M.alb_r.rgb * (sun * sunCol + amb + em) + spec + selfEmit;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 6e-3, L, -1); }
    let em = select(vec3f(0.), evalEmitIrradGrid(p, n, -1, false, min(u32(u.scale.y), 3u)), emitOn && max(abs(p.x), abs(p.z)) <= u.sun.w + 4.5);
    return alb * (sun * sunCol + 0.22 * vec3f(.38, .46, .62) + em);
  }
  return skyCol(rd);
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsReflect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 8u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w <= .5) { return vec4f(0.); }
  let gp = textureLoad(gbPos, xy, 0);
  let pi = i32(gp.w + .5);
  let M = mats[pi];
  if (M.emit_mir.w < 0.5) { return vec4f(0.); }

  let p = gp.xyz;
  let n = normalize(gn.xyz);
  let rd = normalize(p - u.pos.xyz);
  let rDir = reflect(rd, n);
  let rOrig = p + n * 0.008;
  let h1 = traceGridRay(rOrig, rDir, pi);

  var reflCol = vec3f(0.);
  if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
    let p2 = rOrig + rDir * h1.t;
    let rDir2 = reflect(rDir, h1.n);
    let h2 = traceGridRay(p2 + h1.n * 0.008, rDir2, h1.id);
    let c2 = shadeReflHit(p2 + h1.n * 0.008, rDir2, h2);
    let f2 = 0.72 + 0.28 * pow(1. - max(dot(-rDir, h1.n), 0.), 5.);
    reflCol = c2 * mats[h1.id].alb_r.rgb * f2 + shadeReflHit(rOrig, rDir, h1) * 0.12;
  } else {
    reflCol = shadeReflHit(rOrig, rDir, h1);
  }
  let fres = 0.75 + 0.25 * pow(1. - max(dot(-rd, n), 0.), 5.);
  return vec4f(reflCol * M.alb_r.rgb * fres, 1.);
}
`;

export const SHADER_BALLS_COMPOSITE = /* wgsl */`
@group(0) @binding(0) var texDirect: texture_2d<f32>;
@group(0) @binding(1) var texEmit: texture_2d<f32>;
@group(0) @binding(2) var texBounce: texture_2d<f32>;
@group(0) @binding(3) var texRefl: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
fn tonemap(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}
@fragment fn fsComposite(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let c = textureLoad(texDirect, xy, 0).rgb
        + textureLoad(texEmit, xy, 0).rgb
        + textureLoad(texBounce, xy, 0).rgb
        + textureLoad(texRefl, xy, 0).rgb;
  let d = fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(tonemap(c) + d / 255., 1.);
}
`;

// Slow brute-force reference compute shader (for frozen-frame image RMS + 32/32 MC noise half-split).
// Reads all N bodies & emitters directly (no grid, no light cutoff approximation) — exact ground truth!
export const SHADER_BALLS_SLOW_REF = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
struct RefU { sampleStart: u32, sampleCount: u32, totalSamples: u32, w: u32, h: u32, stride: u32, passFlags: u32, yOff: u32 };
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(8) var<uniform> ru: RefU;
@group(0) @binding(9) var<storage, read_write> accEB0: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> accEB1: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> accRefl: array<vec4f>;
@group(0) @binding(12) var<storage, read_write> accDirect: array<vec4f>;

fn hash2(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.;
  return vec2f(u1, u2);
}

fn exactSun(p: vec3f, L: vec3f, own: i32) -> f32 {
  if (u.view.w <= .5) { return 1.; }
  let np = i32(u.view.z);
  let amp = u.fwd.w;
  var vis = 1.;
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    vis = min(vis, shadowPart(i, p, L, amp));
    if (vis <= 0.01) { return 0.; }
  }
  return vis;
}

struct ExactHit { t: f32, n: vec3f, id: i32 };
fn exactTrace(ro: vec3f, rd: vec3f, own: i32) -> ExactHit {
  let np = i32(u.view.z);
  var best = ExactHit(1e9, vec3f(0., 1., 0.), -1);
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    let P = parts[i];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rb = P.a.x;
    let oc = ro - c;
    let b = dot(oc, rd);
    let disc = b * b - (dot(oc, oc) - rb * rb);
    if (disc < 0.) { continue; }
    let sq = sqrt(disc);
    if (-b - sq > best.t || -b + sq <= 1e-4) { continue; }
    let h = partHit(i, ro, rd);
    if (h.ok && h.t < best.t) { best = ExactHit(h.t, h.n, i); }
  }
  return best;
}

fn exactOccluded(ro: vec3f, rd: vec3f, maxT: f32, own: i32, targetId: i32) -> bool {
  let np = i32(u.view.z);
  for (var i = 0; i < np; i++) {
    if (i == own || i == targetId) { continue; }
    let P = parts[i];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rb = P.a.x;
    let oc = ro - c;
    let b = dot(oc, rd);
    let disc = b * b - (dot(oc, oc) - rb * rb);
    if (disc < 0.) { continue; }
    let sq = sqrt(disc);
    if (-b - sq >= maxT || -b + sq <= 1e-4) { continue; }
    let h = partHit(i, ro, rd);
    if (h.ok && h.t < maxT) { return true; }
  }
  return false;
}

fn exactEmitIrrad(p: vec3f, n: vec3f, own: i32) -> vec3f {
  let ne = u32(u.feat.x);
  let gain = u.scale.w;
  var irrad = vec3f(0.);
  let pOff = p + n * 0.008;
  for (var k = 0u; k < ne; k++) {
    let e = emitGrid[k];
    let eid = i32(e.col_id.w + .5);
    if (eid == own) { continue; }
    let v = e.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 >= 180.) { continue; }
    let d = sqrt(max(d2, 1e-6));
    let re = e.pos_r.w;
    let dir = v / d;
    let ndl = dot(n, dir);
    if (ndl * d + re <= 0.) { continue; }
    let sin2 = min(1., (re * re) / max(d2, re * re));
    let cosTerm = select(max(ndl, 0.), clamp((ndl * d + re) / (2. * re), 0., 1.) * 0.5, ndl < 0.05);
    let base = e.col_id.rgb * (gain * sin2 * cosTerm);
    if (dot(base, vec3f(1.)) < 0.005) { continue; }
    if (!exactOccluded(pOff, dir, max(d - re * 0.95, 0.01), own, eid)) {
      irrad += base;
    }
  }
  return irrad * u.feat.z;
}

fn shadeExactHit(ro: vec3f, rd: vec3f, h: ExactHit) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) { return M.emit_mir.rgb * mix(0.45, 1.0, u.scale.w); }
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= exactSun(p + n * 6e-3, L, h.id); }
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    let em = exactEmitIrrad(p, n, h.id);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18 * sun * sunCol;
    let selfEmit = M.emit_mir.rgb * mix(0.28, 0.65, u.scale.w);
    return M.alb_r.rgb * (sun * sunCol + amb + em) + spec + selfEmit;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= exactSun(p + n * 6e-3, L, -1); }
    let em = exactEmitIrrad(p, n, -1);
    return alb * (sun * sunCol + 0.22 * vec3f(.38, .46, .62) + em);
  }
  return skyCol(rd);
}

@compute @workgroup_size(8, 8)
fn csSlowRef(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x;
  let gy = id.y + ru.yOff;
  if (gx >= ru.w || gy >= ru.h) { return; }
  let pix = gy * ru.w + gx;
  let fullXY = vec2i(i32(gx * ru.stride), i32(gy * ru.stride));
  let gn = textureLoad(gbNorm, fullXY, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);

  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.);
  var pi = -1; var isMir = false; var isEmit = false; var isSky = false;

  if (gn.w > .5) {
    let gp = textureLoad(gbPos, fullXY, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    isEmit = M.emit_mir.w < -0.5;
    isMir = M.emit_mir.w > 0.5;
    alb = M.alb_r.rgb * select(1.0, 0.12, isMir);
  } else {
    let rd = camRay(vec2f(fullXY) + 0.5);
    if (rd.y < -1e-5) {
      p = ro - ro.y / rd.y * rd;
      alb = floorAlbedo(p);
    } else {
      isSky = true;
    }
  }

  if ((ru.passFlags & 1u) != 0u) {
    var dirCol = vec3f(0.);
    var refCol = vec3f(0.);
    if (isSky) {
      dirCol = skyCol(camRay(vec2f(fullXY) + 0.5));
    } else if (isEmit) {
      let rd = normalize(p - ro);
      dirCol = mats[pi].emit_mir.rgb * mix(0.45, 1.0, u.scale.w) * (0.72 + 0.38 * max(dot(n, -rd), 0.));
    } else {
      let rd = normalize(p - ro);
      var sun = max(dot(n, L), 0.);
      if (sun > 0.) { sun *= exactSun(p + n * 5e-3, L, pi); }
      let specPow = select(select(28., 160., isMir), 24., pi < 0);
      let specK = select(select(0.18, 0.9, isMir), 0.06, pi < 0);
      let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK;
      let amb = select((0.14 + 0.12 * n.y), 0.22, pi < 0) * vec3f(.38, .46, .62);
      dirCol = alb * (sun * sunCol + amb) + sun * spec * sunCol;
      if (isMir) {
        let rDir = reflect(rd, n);
        let rOrig = p + n * 0.008;
        let h1 = exactTrace(rOrig, rDir, pi);
        var rc = vec3f(0.);
        if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
          let p2 = rOrig + rDir * h1.t;
          let rDir2 = reflect(rDir, h1.n);
          let h2 = exactTrace(p2 + h1.n * 0.008, rDir2, h1.id);
          let c2 = shadeExactHit(p2 + h1.n * 0.008, rDir2, h2);
          let f2 = 0.72 + 0.28 * pow(1. - max(dot(-rDir, h1.n), 0.), 5.);
          rc = c2 * mats[h1.id].alb_r.rgb * f2 + shadeExactHit(rOrig, rDir, h1) * 0.12;
        } else {
          rc = shadeExactHit(rOrig, rDir, h1);
        }
        let fres = 0.75 + 0.25 * pow(1. - max(dot(-rd, n), 0.), 5.);
        refCol = rc * mats[pi].alb_r.rgb * fres;
      }
    }
    accDirect[pix] = vec4f(dirCol, 1.);
    accRefl[pix] = vec4f(refCol, 1.);
    accEB0[pix] = vec4f(0.);
    accEB1[pix] = vec4f(0.);
  }

  if ((ru.passFlags & 2u) == 0u || isSky || isEmit) { return; }
  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > .7)));
  let t2 = cross(n, t1);
  let pOff = p + n * 0.008;
  let halfN = max(f32(ru.totalSamples >> 1u), 1.);
  var sum0 = vec3f(0.);
  var sum1 = vec3f(0.);
  for (var s = 0u; s < ru.sampleCount; s++) {
    let si = ru.sampleStart + s;
    let xi = hash2(vec2u(gx, gy), si);
    let r = sqrt((f32(si) + xi.x) / f32(ru.totalSamples));
    let phi = 6.2831853 * fract(f32(si) * 0.6180339887 + xi.y);
    let dLocal = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0., 1. - r * r)));
    let dir = normalize(t1 * dLocal.x + t2 * dLocal.y + n * dLocal.z);
    let h = exactTrace(pOff, dir, pi);
    var sampleCol = vec3f(0.);
    if (h.id >= 0) {
      let Mh = mats[h.id];
      if (Mh.emit_mir.w < -0.5) {
        sampleCol = Mh.emit_mir.rgb * u.scale.w * u.feat.z;
      } else {
        let hp = pOff + dir * h.t;
        var hSun = max(dot(h.n, L), 0.);
        if (hSun > 0.) { hSun *= exactSun(hp + h.n * 6e-3, L, h.id); }
        let hAmb = (0.14 + 0.12 * h.n.y) * vec3f(.38, .46, .62);
        sampleCol = Mh.alb_r.rgb * (hSun * sunCol + hAmb) * u.feat.w;
      }
    } else if (dir.y < -1e-5 && pi >= 0) {
      let fp = pOff - pOff.y / dir.y * dir;
      if (max(abs(fp.x), abs(fp.z)) <= u.sun.w + 2.) {
        sampleCol = floorAlbedo(fp) * vec3f(0.55, 0.54, 0.52) * u.feat.w * 0.5;
      }
    }
    if ((si & 1u) == 0u) { sum0 += sampleCol; } else { sum1 += sampleCol; }
  }
  accEB0[pix] += vec4f(alb * sum0 / halfN, 0.);
  accEB1[pix] += vec4f(alb * sum1 / halfN, 0.);
}
`;

// Plain-lit triangle + shadow-map scale reference (extended far plane to 480 for huge arenas!)
export const SHADER_PLAIN_TRI = /* wgsl */`
struct TriU {
  pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f,
  view: vec4f, sun: vec4f,
  shU: vec4f, shV: vec4f, shL: vec4f, shOpt: vec4f,
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
@group(0) @binding(0) var<uniform> u: TriU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> basePos: array<vec4f>;
@group(0) @binding(3) var<storage, read> baseNor: array<vec4f>;
@group(0) @binding(4) var shTex: texture_depth_2d;

fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 480. / 479.9, z);
}
fn worldPN(bi: u32, vi: u32) -> array<vec3f, 2> {
  let P = parts[bi];
  let V = u32(u.shOpt.y);
  let iA = u32(P.a.y) * V + vi;
  var lp = basePos[iA].xyz * P.w.x;
  var ln = baseNor[iA].xyz * P.w.x;
  if (P.w.y > 0.) {
    let iB = u32(P.a.z) * V + vi;
    lp += basePos[iB].xyz * P.w.y;
    ln += baseNor[iB].xyz * P.w.y;
  }
  ln = normalize(ln + vec3f(1e-9));
  let wp = P.m0.xyz * lp.x + P.m1.xyz * lp.y + P.m2.xyz * lp.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  let wn = normalize(P.m0.xyz * ln.x + P.m1.xyz * ln.y + P.m2.xyz * ln.z);
  return array<vec3f, 2>(wp, wn);
}
@vertex fn vsShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let pn = worldPN(bi, vi);
  let rel = pn[0] - vec3f(0., u.shOpt.z, 0.);
  return vec4f(dot(rel, u.shU.xyz) * u.shU.w, dot(rel, u.shV.xyz) * u.shV.w, clamp(.5 - dot(rel, u.shL.xyz) * u.shL.w, 0., 1.), 1.);
}
fn sampleSh(p: vec3f, n: vec3f) -> f32 {
  let rel = (p + n * .02) - vec3f(0., u.shOpt.z, 0.);
  let lx = dot(rel, u.shU.xyz) * u.shU.w;
  let ly = dot(rel, u.shV.xyz) * u.shV.w;
  let lz = .5 - dot(rel, u.shL.xyz) * u.shL.w;
  if (abs(lx) >= .99 || abs(ly) >= .99 || lz <= 0. || lz >= 1.) { return 1.; }
  let res = i32(u.shOpt.w);
  let uv = vec2f(lx * .5 + .5, .5 - ly * .5) * f32(res);
  var vis = 0.;
  for (var i = 0; i < 9; i++) {
    let a = f32(i) * 2.39996;
    let r = sqrt((f32(i) + .5) / 9.) * 2.2;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * r)), vec2i(0), vec2i(res - 1));
    vis += select(0., 1., lz <= textureLoad(shTex, tc, 0) + 2.5e-3);
  }
  return vis / 9.;
}
struct VOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) @interpolate(flat) col: vec3f };
@vertex fn vsMain(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> VOut {
  let pn = worldPN(bi, vi);
  var o: VOut; o.clip = proj(pn[0]); o.wp = pn[0]; o.wn = pn[1]; o.col = parts[bi].col.rgb; return o;
}
@fragment fn fsMain(v: VOut) -> @location(0) vec4f {
  let n = normalize(v.wn); let L = normalize(u.sun.xyz); let rd = normalize(v.wp - u.pos.xyz);
  var sun = max(dot(n, L), 0.);
  if (sun > 0.) { sun *= sampleSh(v.wp, n); }
  let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18;
  let col = v.col * (sun * vec3f(0.76, .72, .66) + (.14 + .12 * n.y) * vec3f(.38, .46, .62)) + sun * spec;
  return vec4f(pow(clamp(col / (1. + .25 * col), vec3f(0.), vec3f(1.)), vec3f(1. / 2.2)), 1.);
}
@vertex fn vsFloor(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., .999999, 1.);
}
@fragment fn fsFloor(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let uv = (frag.xy / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  let ro = u.pos.xyz;
  let rd = normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
  var col = mix(vec3f(.14, .17, .24), vec3f(.04, .08, .18), clamp(rd.y * 1.35 + .18, 0., 1.));
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd; let n = vec3f(0., 1., 0.); let L = normalize(u.sun.xyz);
    let ch = (floor(p.x * .5) + floor(p.z * .5)) - 2. * floor((floor(p.x * .5) + floor(p.z * .5)) * .5);
    var alb = mix(vec3f(.24, .25, .28), vec3f(.32, .33, .36), ch);
    if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= .42; }
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= sampleSh(p, n); }
    col = alb * (sun * vec3f(0.76, .72, .66) + .22 * vec3f(.38, .46, .62));
  }
  return vec4f(pow(clamp(col / (1. + .25 * col), vec3f(0.), vec3f(1.)), vec3f(1. / 2.2)), 1.);
}
`;

// Minimal fullscreen blit for balls.showCompare(mode) (fast / ref / |diff|*8 / 3-way split on the visible WebGPU canvas)
export const SHADER_COMPARE_BLIT = /* wgsl */`
@group(0) @binding(0) var cmpTex: texture_2d<f32>;
@group(0) @binding(1) var cmpSmp: sampler;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vsBlit(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1.);
  var o: V; o.pos = vec4f(p, 0., 1.); o.uv = vec2f(p.x * .5 + .5, .5 - p.y * .5); return o;
}
@fragment fn fsBlit(v: V) -> @location(0) vec4f {
  return textureSample(cmpTex, cmpSmp, v.uv);
}
`;

// ============================================================ READ-ONLY WORK-COUNTER PROBES (?workCount=1)
// Dispatched ONLY inside balls.measureWork(); default pipelines & timings stay 100% untouched.
export const SHADER_BALLS_WORK_SUN = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read_write> outWork: array<vec4u>;

@compute @workgroup_size(8, 8)
fn csSunWork(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(u.view.x); let H = u32(u.view.y);
  let sw = (W + 1u) >> 1u; let sh = (H + 1u) >> 1u;
  if (id.x >= sw || id.y >= sh) { return; }
  let xy = vec2i(i32(id.x * 2u), i32(id.y * 2u));
  let idx = id.y * sw + id.x;

  let gn = textureLoad(gbNorm, xy, 0);
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var own = -1i; var hit = false;
  if (gn.w > 0.5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; n = normalize(gn.xyz); own = i32(gp.w + 0.5); hit = true;
  } else {
    let rd = camRay(vec2f(xy) + 0.5);
    if (rd.y < -1e-5) { p = u.pos.xyz - u.pos.y / rd.y * rd; hit = true; }
  }
  let L = normalize(u.sun.xyz);
  if (!hit || dot(n, L) <= 0. || u.shInfo.w <= 0.5) { outWork[idx] = vec4u(0u); return; }

  let pSh = p + n * 6e-3;
  let amp = u.fwd.w;
  let G = i32(u.shInfo.z);
  let tx = i32(floor((dot(pSh, u.shU.xyz) - u.shU.w) * u.shInfo.x));
  let ty = i32(floor((dot(pSh, u.shV.xyz) - u.shV.w) * u.shInfo.y));
  if (tx < 0 || ty < 0 || tx >= G || ty >= G) { outWork[idx] = vec4u(1u, 0u, 0u, 0u); return; }
  let useZ = u.shZ.w > .5;
  var pZq = 0u;
  if (useZ) {
    let pZ = dot(pSh, L);
    if (pZ > u.shZ.z) { outWork[idx] = vec4u(1u, 0u, 0u, 0u); return; }
    pZq = u32(clamp(floor((pZ - u.shZ.x) * u.shZ.y), 0., 255.));
  }
  let tile = shGrid[u32(ty * G + tx)]; let end = tile.x + tile.y;
  var vis = 1.;
  var tested = 0u;
  var zSkipped = 0u;
  for (var t = tile.x; t < end; t++) {
    let ent = shList[t];
    if (useZ && (ent >> 24u) < pZq) { zSkipped += 1u; continue; }
    let i = i32(ent & 0xffffffu); if (i == own) { continue; }
    tested += 1u;
    vis = min(vis, shadowPart(i, pSh, L, amp));
    if (vis <= 0.01) { break; }
  }
  outWork[idx] = vec4u(1u, tile.y, tested, zSkipped);
}
`;

export const SHADER_BALLS_WORK_EMIT = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(7) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(9) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(10) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(11) var<storage, read_write> outWork: array<vec4u>;

fn countSegVis(ro: vec3f, d: vec3f, maxT: f32, emitR: f32, own: i32, emitId: i32) -> vec3u {
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(u.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(select(1./d.x, 1e12, abs(d.x)<1e-8), select(1./d.y, 1e12, abs(d.y)<1e-8), select(1./d.z, 1e12, abs(d.z)<1e-8));
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxT, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  if (tNear >= tFar) { return vec3u(0u); }
  let pStart = ro + d * (tNear + min(1e-4, 0.5 * (tFar - tNear)));
  var cell = clamp(vec3i(floor((pStart - gMin) * invCellSz)), vec3i(0), vec3i(G - 1));
  let step = vec3i(select(-1, 1, d.x >= 0.), select(-1, 1, d.y >= 0.), select(-1, 1, d.z >= 0.));
  let nextB = gMin + vec3f(cell + max(step, vec3i(0))) * cellSz;
  var tMax = vec3f(select((nextB.x - ro.x)*invD.x, 1e12, abs(d.x)<1e-8), select((nextB.y - ro.y)*invD.y, 1e12, abs(d.y)<1e-8), select((nextB.z - ro.z)*invD.z, 1e12, abs(d.z)<1e-8));
  let tDelta = abs(cellSz * invD);
  let angR = clamp(emitR / max(maxT, 0.25), 0.015, 0.22);
  let flatY = cellSz.y < cellSz.x * 0.85;
  var vis = 1.; var cells = 0u; var bodies = 0u; var coneHits = 0u;
  for (var it = 0; it < 20; it++) {
    cells += 1u;
    let gc = gridCells[gridFlat(cell)];
    for (var k = gc.x; k < gc.x + gc.y; k++) {
      let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
      bodies += 1u;
      let pr = gridPosR[k]; let rj = abs(pr.w);
      let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
      if (tc <= 0. || tc >= maxT) { continue; }
      let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
      if (perp2 >= rTot * rTot) { continue; }
      coneHits += 1u;
      let P = parts[j];
      if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
      else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
      if (vis <= 0.01) { return vec3u(cells, bodies, coneHits); }
    }
    let pMid = ro + d * min(min(tMax.x, min(tMax.y, tMax.z)), tFar);
    let fPos = (pMid - gMin) * invCellSz - vec3f(cell);
    let ox = select(-1, 1, fPos.x > 0.5); let oz = select(-1, 1, fPos.z > 0.5);
    let nxCell = clamp(cell + vec3i(ox, 0, 0), vec3i(0), vec3i(G - 1));
    if (nxCell.x != cell.x) {
      cells += 1u;
      let gc2 = gridCells[gridFlat(nxCell)];
      for (var k = gc2.x; k < gc2.x + gc2.y; k++) {
        let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
        bodies += 1u;
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        coneHits += 1u;
        let P = parts[j];
        if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
        if (vis <= 0.01) { return vec3u(cells, bodies, coneHits); }
      }
    }
    let nzCell = clamp(cell + vec3i(0, 0, oz), vec3i(0), vec3i(G - 1));
    if (nzCell.z != cell.z) {
      cells += 1u;
      let gc3 = gridCells[gridFlat(nzCell)];
      for (var k = gc3.x; k < gc3.x + gc3.y; k++) {
        let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
        bodies += 1u;
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        coneHits += 1u;
        let P = parts[j];
        if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
        if (vis <= 0.01) { return vec3u(cells, bodies, coneHits); }
      }
    }
    if (flatY) {
      let oy = select(-1, 1, fPos.y > 0.5);
      let nyCell = clamp(cell + vec3i(0, oy, 0), vec3i(0), vec3i(G - 1));
      if (nyCell.y != cell.y) {
        cells += 1u;
        let gc4 = gridCells[gridFlat(nyCell)];
        for (var k = gc4.x; k < gc4.x + gc4.y; k++) {
          let j = i32(gridIdx[k]); if (j == own || j == emitId) { continue; }
          bodies += 1u;
          let pr = gridPosR[k]; let rj = abs(pr.w);
          let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
          if (tc <= 0. || tc >= maxT) { continue; }
          let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
          if (perp2 >= rTot * rTot) { continue; }
          coneHits += 1u;
          let P = parts[j];
          if (isBall(P)) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
          else { vis = min(vis, shadowPartVis(j, P, oc, b, perp2, d, angR)); }
          if (vis <= 0.01) { return vec3u(cells, bodies, coneHits); }
        }
      }
    }
    var tNext = 0.;
    if (tMax.x < tMax.y) { if (tMax.x < tMax.z) { tNext = tMax.x; cell.x += step.x; tMax.x += tDelta.x; } else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; } }
    else { if (tMax.y < tMax.z) { tNext = tMax.y; cell.y += step.y; tMax.y += tDelta.y; } else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; } }
    if (tNext >= tFar || any(cell < vec3i(0)) || any(cell >= vec3i(G))) { break; }
  }
  return vec3u(cells, bodies, coneHits);
}

@compute @workgroup_size(8, 8)
fn csEmitWork(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(u.view.x); let H = u32(u.view.y);
  let sw = (W + 1u) >> 1u; let sh = (H + 1u) >> 1u;
  if (id.x >= sw || id.y >= sh) { return; }
  let xy = vec2i(i32(id.x * 2u), i32(id.y * 2u));
  let idx = id.y * sw + id.x;

  let gn = textureLoad(gbNorm, xy, 0);
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var own = -1i; var hit = false;
  if (gn.w > 0.5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; n = normalize(gn.xyz); own = i32(gp.w + 0.5); hit = true;
  } else {
    let rd = camRay(vec2f(xy) + 0.5);
    if (rd.y < -1e-5) { p = u.pos.xyz - u.pos.y / rd.y * rd; if (max(abs(p.x), abs(p.z)) <= u.sun.w + 6.0) { hit = true; } }
  }
  if (!hit) { outWork[idx] = vec4u(0u); return; }

  let G = gridG(); let cellSz = gridCellSz(); let cellRad = 0.67 * length(cellSz);
  let c0 = gridCellOf(p); let nearR = i32(u.scale.z);
  let nearRY = clamp(i32(ceil(f32(nearR) * cellSz.x / cellSz.y - 0.15)), nearR, 6);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  let x0 = max(c0.x - nearR, 0); let x1 = min(c0.x + nearR, G - 1);
  let y0 = max(c0.y - nearRY, 0); let y1 = min(c0.y + nearRY, maxCY);
  let z0 = max(c0.z - nearR, 0); let z1 = min(c0.z + nearR, G - 1);
  let pOff = p + n * 0.008; let gain = u.scale.w; let maxSh = u32(u.scale.y);
  var rays = 0u; var cells = 0u; var bodies = 0u; var cones = 0u;
  for (var cz = z0; cz <= z1; cz++) {
    for (var cy = y0; cy <= y1; cy++) {
      for (var cx = x0; cx <= x1; cx++) {
        let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
        if (ec.y == 0u) { continue; }
        let cellCtr = u.grid.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
        if (dot(cellCtr - p, n) < -cellRad) { continue; }
        let end = ec.x + ec.y;
        for (var k = ec.x; k < end; k++) {
          let e = emitGrid[k]; let eid = i32(e.col_id.w + .5); if (eid == own) { continue; }
          let v = e.pos_r.xyz - p; let d2 = dot(v, v); if (d2 >= 180.) { continue; }
          let d = sqrt(max(d2, 1e-6)); let re = e.pos_r.w; let dir = v / d; let ndl = dot(n, dir);
          if (ndl * d + re <= 0.) { continue; }
          let sin2 = min(1., (re * re) / max(d2, re * re));
          let cosTerm = select(max(ndl, 0.), clamp((ndl * d + re) / (2. * re), 0., 1.) * 0.5, ndl < 0.05);
          let base = e.col_id.rgb * (gain * sin2 * cosTerm);
          if (dot(base, vec3f(1.)) < 0.008) { continue; }
          if (rays < maxSh) {
            rays += 1u;
            let w = countSegVis(pOff, dir, max(d - re, 0.01), re, own, eid);
            cells += w.x; bodies += w.y; cones += w.z;
          }
        }
      }
    }
  }
  outWork[idx] = vec4u(rays, cells, bodies, cones);
}
`;

export const SHADER_BALLS_WORK_REFL = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(9) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> outWork: array<vec4u>;

struct ReflCnt { t: f32, n: vec3f, id: i32, cells: u32, bodies: u32, hits: u32 };
fn countGridRay(ro: vec3f, rd: vec3f, own: i32) -> ReflCnt {
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(u.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(select(1./rd.x, 1e12, abs(rd.x)<1e-8), select(1./rd.y, 1e12, abs(rd.y)<1e-8), select(1./rd.z, 1e12, abs(rd.z)<1e-8));
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z)));
  var best = ReflCnt(1e9, vec3f(0., 1., 0.), -1, 0u, 0u, 0u);
  if (tNear >= tFar) { return best; }
  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let coarseSz = cellSz * f32(coarseS);
  let invCoarseSz = invCellSz * (1. / f32(coarseS));
  let step = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let posStep = max(step, vec3i(0));
  let margin = min(vec3f(0.5), vec3f(max(u.gridY.z, 0.44)) * invCellSz + vec3f(1e-3));

  let pCStart = ro + rd * (tNear + min(1e-4, 0.5 * (tFar - tNear)));
  var q = clamp(vec3i(floor((pCStart - gMin) * invCoarseSz)), vec3i(0), vec3i(CG - 1));
  let nextCB = gMin + vec3f(q + posStep) * coarseSz;
  var tMaxC = vec3f(select((nextCB.x - ro.x)*invD.x, 1e12, abs(rd.x)<1e-8), select((nextCB.y - ro.y)*invD.y, 1e12, abs(rd.y)<1e-8), select((nextCB.z - ro.z)*invD.z, 1e12, abs(rd.z)<1e-8));
  let tDeltaC = abs(coarseSz * invD);
  let tDeltaF = abs(cellSz * invD);

  var tPrevC = tNear; var hasPrev = false; var prevLo = vec3i(0); var prevHi = vec3i(-1);
  let maxCSteps = CG * 3 + 4;
  for (var cit = 0; cit < maxCSteps; cit++) {
    var tNextC = 0.; var nextQ = q;
    if (tMaxC.x < tMaxC.y) { if (tMaxC.x < tMaxC.z) { tNextC = tMaxC.x; nextQ.x += step.x; tMaxC.x += tDeltaC.x; } else { tNextC = tMaxC.z; nextQ.z += step.z; tMaxC.z += tDeltaC.z; } }
    else { if (tMaxC.y < tMaxC.z) { tNextC = tMaxC.y; nextQ.y += step.y; tMaxC.y += tDeltaC.y; } else { tNextC = tMaxC.z; nextQ.z += step.z; tMaxC.z += tDeltaC.z; } }
    let tSegEnd = min(tNextC, tFar);
    if (coarseBit(q, CG) && tSegEnd > tPrevC) {
      let pFStart = ro + rd * (tPrevC + min(1e-4, 0.5 * (tSegEnd - tPrevC)));
      var cell = clamp(vec3i(floor((pFStart - gMin) * invCellSz)), vec3i(0), vec3i(G - 1));
      let nextFB = gMin + vec3f(cell + posStep) * cellSz;
      var tMaxF = vec3f(select((nextFB.x - ro.x)*invD.x, 1e12, abs(rd.x)<1e-8), select((nextFB.y - ro.y)*invD.y, 1e12, abs(rd.y)<1e-8), select((nextFB.z - ro.z)*invD.z, 1e12, abs(rd.z)<1e-8));
      var tPrevF = tPrevC;
      let maxFSteps = coarseS * 3 + 4;
      for (var fit = 0; fit < maxFSteps; fit++) {
        let tCurF = max(tPrevF, min(min(tMaxF.x, min(tMaxF.y, tMaxF.z)), tSegEnd));
        let p0 = ro + rd * tPrevF; let p1 = ro + rd * tCurF;
        let lo = clamp(vec3i(floor((min(p0, p1) - gMin) * invCellSz - margin)), vec3i(0), vec3i(G - 1));
        let hi = clamp(vec3i(floor((max(p0, p1) - gMin) * invCellSz + margin)), vec3i(0), vec3i(G - 1));
        for (var cz = lo.z; cz <= hi.z; cz++) {
          for (var cy = lo.y; cy <= hi.y; cy++) {
            for (var cx = lo.x; cx <= hi.x; cx++) {
              if (hasPrev && cx >= prevLo.x && cx <= prevHi.x && cy >= prevLo.y && cy <= prevHi.y && cz >= prevLo.z && cz <= prevHi.z) { continue; }
              best.cells += 1u;
              let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
              let end = gc.x + gc.y;
              for (var k = gc.x; k < end; k++) {
                let j = i32(gridIdx[k]); if (j == own) { continue; }
                best.bodies += 1u;
                let pr = gridPosR[k]; let rj = abs(pr.w);
                let oc = ro - pr.xyz; let b = dot(oc, rd);
                let disc = b * b - (dot(oc, oc) - rj * rj);
                if (disc < 0.) { continue; }
                let sq = sqrt(disc); let tEnt = -b - sq;
                if (tEnt > best.t || -b + sq <= 1e-4) { continue; }
                best.hits += 1u;
                let h = partHit(j, ro, rd);
                if (h.ok && h.t < best.t) { best.t = h.t; best.n = h.n; best.id = j; }
              }
            }
          }
        }
        hasPrev = true; prevLo = lo; prevHi = hi;
        var tNextF = 0.;
        if (tMaxF.x < tMaxF.y) { if (tMaxF.x < tMaxF.z) { tNextF = tMaxF.x; cell.x += step.x; tMaxF.x += tDeltaF.x; } else { tNextF = tMaxF.z; cell.z += step.z; tMaxF.z += tDeltaF.z; } }
        else { if (tMaxF.y < tMaxF.z) { tNextF = tMaxF.y; cell.y += step.y; tMaxF.y += tDeltaF.y; } else { tNextF = tMaxF.z; cell.z += step.z; tMaxF.z += tDeltaF.z; } }
        tPrevF = tNextF;
        if (best.id >= 0 && tCurF >= best.t) { return best; }
        if (tNextF >= tSegEnd || any(cell < vec3i(0)) || any(cell >= vec3i(G))) { break; }
      }
    }
    q = nextQ; tPrevC = tNextC;
    if (best.id >= 0 && tSegEnd >= best.t) { break; }
    if (tNextC >= tFar || any(q < vec3i(0)) || any(q >= vec3i(CG))) { break; }
  }
  return best;
}

@compute @workgroup_size(8, 8)
fn csReflWork(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(u.view.x); let H = u32(u.view.y);
  let sw = (W + 1u) >> 1u; let sh = (H + 1u) >> 1u;
  if (id.x >= sw || id.y >= sh) { return; }
  let xy = vec2i(i32(id.x * 2u), i32(id.y * 2u));
  let idx = id.y * sw + id.x;

  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w <= 0.5) { outWork[idx] = vec4u(0u); return; }
  let gp = textureLoad(gbPos, xy, 0);
  let pi = i32(gp.w + 0.5);
  let M = mats[pi];
  if (M.emit_mir.w < 0.5) { outWork[idx] = vec4u(0u); return; }

  let p = gp.xyz; let n = normalize(gn.xyz);
  let rd = normalize(p - u.pos.xyz);
  let rDir = reflect(rd, n);
  let rOrig = p + n * 0.008;
  let h1 = countGridRay(rOrig, rDir, pi);
  var rays = 1u; var cells = h1.cells; var bodies = h1.bodies; var hits = h1.hits;
  if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
    let p2 = rOrig + rDir * h1.t;
    let rDir2 = reflect(rDir, h1.n);
    let h2 = countGridRay(p2 + h1.n * 0.008, rDir2, h1.id);
    rays += 1u; cells += h2.cells; bodies += h2.bodies; hits += h2.hits;
  }
  outWork[idx] = vec4u(rays, cells, bodies, hits);
}
`;
