// Shaders for wild/atrium.html: Dynamic Reflective Atrium / Hall of Mirrors (100% Exact Support-Map Solids).
// Zero triangles, zero BVH/TLAS rebuilds, zero reflection probes, zero baked lightmaps.
// Unified convex support-map representation drives:
//   1. Hybrid static-architecture + 32³ dynamic-grid GPU rigid-body physics (exact GJK/EPA + Jacobi solver)
//      for static fluted pillars, arches, mirror walls, central chrome obelisk + 512..4,096 colliding morphing solids
//   2. 128² GPU shadow tiles (24-bit body indices) for exact soft area shadows from all static + dynamic solids
//   3. Two-tier GPU emitter lighting (per-cell near glowing lanterns + 8³ coarse far grid) + 1-bounce GI colour bleed
//   4. Live 1-to-3-bounce recursive mirror reflections (mirror walls <-> chrome obelisk <-> chrome spheres <-> hall)
//      plus glossy Fresnel marble floor reflections via exact support-map ray marching.

import { GPU_PHYS_WGSL } from './gpu-physics.js';

export const SHADER_ATRIUM_PREP = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct AtriumPhysU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  nStatic: f32, stirStr: f32, morphMode: f32, pad0: f32,
};
@group(0) @binding(0) var<uniform> u: AtriumPhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csAtriumPrep(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  let isStatic = i < u32(u.nStatic) || b.vel_im.w <= 0.;
  if (isStatic) {
    // Static architecture stays rock-solid and does NOT inflate dynamic grid cellSize (cnts[3])
    b.col_pad.w = 1.;
    bodies[i] = b;
    parts[i] = writePartFromBody(b, b.w_bnd.x, b.w_bnd.y);
    return;
  }

  // Gentle hall swirl + levitating lantern drift + gravity
  let p = b.pos_r.xyz;
  let H = u.half;
  let isLantern = b.col_pad.w < -0.5;
  var acc = vec3f(0., -u.gravity, 0.);
  if (isLantern) {
    // Glowing lanterns float gracefully along curved figure-8 paths through the colonnade & nave
    let ang = atan2(p.z, p.x);
    let r = sqrt(max(p.x * p.x + p.z * p.z, 0.25));
    let tang = vec3f(-p.z / r, 0., p.x / r);
    let tgtY = 2.4 + 2.2 * (0.5 + 0.5 * sin(u.time * 0.75 + b.shape.w * 6.28));
    let tgtR = 3.2 + 4.4 * (0.5 + 0.5 * cos(u.time * 0.42 + b.shape.w * 4.1));
    acc = tang * (2.6 * u.stirStr) + vec3f(p.x / r, 0., p.z / r) * clamp((tgtR - r) * 0.85, -3.0, 3.0);
    acc.y = clamp((tgtY - p.y) * 2.4, -4.5, 4.5);
  } else if (u.stirStr > 0.) {
    let r = sqrt(max(p.x * p.x + p.z * p.z, 0.2));
    let tang = vec3f(-p.z / r, 0., p.x / r);
    let swirl = sin(u.time * 0.31) * 0.45 + 0.75;
    let low = clamp(1. - p.y / 4.2, 0., 1.);
    acc += tang * (u.stirStr * 2.4 * swirl * (0.35 + 0.65 * low));
    let tgtR = 4.2 + 3.2 * sin(u.time * 0.5 + f32(i % 11u));
    acc += vec3f(p.x / r, 0., p.z / r) * clamp((tgtR - r) * 0.35, -1.5, 1.5) * low;
    let wave = sin(atan2(p.z, p.x) * 3. - u.time * 1.6 + b.shape.w * 5.0);
    acc.y += max(0., wave - 0.3) * u.stirStr * 4.2 * clamp(1. - p.y / 2.6, 0., 1.);
  }

  var v = b.vel_im.xyz + acc * u.dt;
  let sp = length(v);
  let maxSpd = select(7.5, 4.8, isLantern);
  if (sp > maxSpd) { v *= maxSpd / sp; }
  b.vel_im = vec4f(v, b.vel_im.w);

  // Morphing weights
  var wa = b.w_bnd.x; var wb = b.w_bnd.y;
  let mm = i32(b.shape.z);
  let morphEnable = u.morphMode; // 0=off, 1=some, 2=all
  if (morphEnable > 0.5 && mm > 0 && (morphEnable > 1.5 || (i % 3u) == 0u)) {
    let s = 0.5 + 0.5 * sin(u.time * 1.15 + b.shape.w * 6.28318);
    let es = ease(s);
    wa = (1. - es) * b.w_bnd.x + es * 0.15 * b.w_bnd.x;
    wb = es * b.w_bnd.y + (1. - es) * 0.12 * b.w_bnd.y;
    let normW = max(wa + wb, 0.25);
    let targetW = max(b.w_bnd.x, b.w_bnd.y);
    wa *= targetW / normW;
    wb *= targetW / normW;
  }
  b.pos_r.w = wa * b.w_bnd.z + wb * b.w_bnd.w;
  atomicMax(&cnts[3], bitcast<u32>(max(b.pos_r.w, 0.15)));
  bodies[i] = b;
  parts[i] = writePartFromBody(b, wa, wb);
}
`;

export const SHADER_ATRIUM_INTEGRATE = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct AtriumPhysU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  nStatic: f32, stirStr: f32, morphMode: f32, pad0: f32,
};
@group(0) @binding(0) var<uniform> u: AtriumPhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;

@compute @workgroup_size(64)
fn csAtriumIntegrate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  if (i < u32(u.nStatic) || b.vel_im.w <= 0.) { return; }
  var v = b.vel_im.xyz * 0.994;
  var w = b.ang_iI.xyz * 0.990;
  let vl = length(v); if (vl > 14.) { v *= 14. / vl; }
  let wl = length(w); if (wl > 14.) { w *= 14. / wl; }
  var pos = b.pos_r.xyz + v * u.dt;
  let H = u.half - 0.18;
  pos.y = clamp(pos.y, 0.12, 8.2);
  pos.x = clamp(pos.x, -H, H);
  pos.z = clamp(pos.z, -H, H);
  let q = b.quat; let h = u.dt * 0.5;
  let nq = normalize(vec4f(
    q.x + h * ( w.x * q.w + w.y * q.z - w.z * q.y),
    q.y + h * (-w.x * q.z + w.y * q.w + w.z * q.x),
    q.z + h * ( w.x * q.y - w.y * q.x + w.z * q.w),
    q.w + h * (-w.x * q.x - w.y * q.y - w.z * q.z)
  ));
  b.pos_r = vec4f(pos, b.pos_r.w);
  b.vel_im = vec4f(v, b.vel_im.w);
  b.ang_iI = vec4f(w, b.ang_iI.w);
  b.quat = nq;
  bodies[i] = b;
  let oldW = parts[i].w;
  parts[i] = writePartFromBody(b, oldW.x, oldW.y);
}
`;

// Hybrid 32³ dynamic grid + static-architecture broad phase (static solids stay tight & never bloat grid cell size!)
export const SHADER_ATRIUM_GRID = (S, useTex = true) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct AtriumPhysU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  nStatic: f32, stirStr: f32, morphMode: f32, pad0: f32,
};
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };
@group(0) @binding(0) var<uniform> u: AtriumPhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> gridIdx: array<u32>;
@group(0) @binding(10) var smp: sampler;
@group(0) @binding(11) var<storage, read_write> gridPosR: array<vec4f>;
@group(0) @binding(12) var<uniform> gcfg: GridCfg;
@group(0) @binding(13) var<storage, read_write> blockSums: array<u32>;

fn smapBuf(layer: i32, n: vec3f) -> vec3f {
  let x = octEnc(n) * f32(S - 1);
  return textureSampleLevel(maps, smp, (x + .5) / f32(S), layer, 0.).xyz;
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
fn gridCellSize() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2. * maxR + MARGIN + 1e-3, (2. * u.half) / f32(gcfg.gridG)), 0.72);
}
fn bodyCell(p: vec3f, cs: f32) -> vec3i {
  let G = i32(gcfg.gridG);
  let o = vec3f(-u.half, 0., -u.half);
  return clamp(vec3i(floor((p - o) / cs)), vec3i(0), vec3i(G - 1));
}
fn cellFlat(c: vec3i) -> u32 {
  let G = i32(gcfg.gridG);
  return u32((c.z * G + c.y) * G + c.x);
}

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < u32(u.nStatic) || i >= u32(u.nBodies)) { return; }
  let P = parts[i];
  let cs = gridCellSize();
  atomicAdd(&gridCounts[cellFlat(bodyCell(vec3f(P.m0.w, P.m1.w, P.m2.w), cs))], 1u);
}

var<workgroup> shBlk: array<u32, 256>;
@compute @workgroup_size(256)
fn csGridScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let bi = wid.x;
  let cid = bi * 256u + tid;
  let valid = cid < gcfg.nCells;
  let v = select(0u, atomicLoad(&gridCounts[cid]), valid);
  shBlk[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var add = 0u;
    if (tid >= off) { add = shBlk[tid - off]; }
    workgroupBarrier();
    shBlk[tid] += add;
    workgroupBarrier();
  }
  if (valid) {
    let exc = shBlk[tid] - v;
    gridCells[cid] = vec2u(exc, v);
  }
  if (tid == 255u) { blockSums[bi] = shBlk[255]; }
}

var<workgroup> shTop: array<u32, 256>;
@compute @workgroup_size(256)
fn csGridScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = gcfg.numBlocks;
  let per = (nb + 255u) / 256u;
  let lo = tid * per;
  let hi = min(lo + per, nb);
  var s = 0u;
  for (var b = lo; b < hi; b++) { s += blockSums[b]; }
  shTop[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var add = 0u;
    if (tid >= off) { add = shTop[tid - off]; }
    workgroupBarrier();
    shTop[tid] += add;
    workgroupBarrier();
  }
  var acc = select(0u, shTop[tid - 1u], tid > 0u);
  for (var b = lo; b < hi; b++) {
    let bv = blockSums[b];
    blockSums[b] = acc;
    acc += bv;
  }
}

@compute @workgroup_size(256)
fn csGridScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let cid = wid.x * 256u + lid.x;
  if (cid >= gcfg.nCells) { return; }
  let base = blockSums[wid.x];
  let gc = gridCells[cid];
  let start = gc.x + base;
  gridCells[cid] = vec2u(start, gc.y);
  atomicStore(&gridCursors[cid], start);
}

@compute @workgroup_size(64)
fn csGridFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < u32(u.nStatic) || i >= u32(u.nBodies)) { return; }
  let P = parts[i];
  let p = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let cs = gridCellSize();
  let slot = atomicAdd(&gridCursors[cellFlat(bodyCell(p, cs))], 1u);
  gridIdx[slot] = i;
  gridPosR[slot] = vec4f(p, P.a.x);
}

@compute @workgroup_size(64)
fn csGridBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = u32(u.nBodies);
  let nSt = u32(u.nStatic);
  if (i < nSt || i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let H = u.half;
  let maxC = u32(u.maxContacts);
  let maxP = u32(u.maxPairs);

  // 1. Arena floor & boundary walls
  var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
  var wD = array<f32, 5>(0., -H, -H, -H, -H);
  var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
  for (var wi = 0; wi < 5; wi++) {
    let wn = wN[wi]; let wd = wD[wi];
    if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
    let down = -wn;
    let pt0 = wsupPart(P, vec3f(0.), down);
    if (wd - dot(pt0, wn) <= -MARGIN - .04) { continue; }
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

  // 2. Dynamic body vs static architectural solids (pillars, plinths, mirror walls, central chrome obelisk)
  for (var si = 0u; si < nSt; si++) {
    let S0 = parts[si];
    let ps = vec3f(S0.m0.w, S0.m1.w, S0.m2.w);
    let r = ri + S0.a.x + MARGIN;
    let d = pi - ps;
    if (dot(d, d) <= r * r) {
      let slot = atomicAdd(&cnts[0], 1u);
      if (slot < maxP) { pairs[slot] = vec2u(si, i); }
    }
  }

  // 3. Dynamic body vs dynamic bodies in 3x3x3 cells of the 32³ spatial grid
  let G = i32(gcfg.gridG);
  let cs = gridCellSize();
  let c0 = bodyCell(pi, cs);
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(G - 1));
  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * G + cy) * G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cell = gridCells[u32(row + cx)];
        let end = cell.x + cell.y;
        for (var t = cell.x; t < end; t++) {
          let j = gridIdx[t];
          if (j <= i) { continue; }
          let pr = gridPosR[t];
          let d = pi - pr.xyz;
          let r = ri + pr.w + MARGIN;
          if (dot(d, d) <= r * r) {
            let slot = atomicAdd(&cnts[0], 1u);
            if (slot < maxP) { pairs[slot] = vec2u(i, j); }
          }
        }
      }
    }
  }
}
`;

// ============================================================ RENDERING SHADERS (Deferred Support-Map G-Buffer + Soft Shadows + Two-Tier Lights + 1-Bounce GI + 3-Bounce Mirror Reflections)
export const ATRIUM_COMMON = (S) => /* wgsl */`
struct AtriumU {
  pos: vec4f,    // camPos.xyz, exposure
  right: vec4f,  // right.xyz, tan*aspect
  up: vec4f,     // up.xyz, tan
  fwd: vec4f,    // fwd.xyz, softAmp
  view: vec4f,   // w, h, nBodies, shadowOn
  sun: vec4f,    // sunDir.xyz, HALF
  shU: vec4f,
  shV: vec4f,
  shInfo: vec4f, // invU, invV, shG, enabled
  shZ: vec4f,    // zMin, zScale, zMax, useZ
  grid: vec4f,   // originX, originY, originZ, cellSize
  feat: vec4f,   // nStatic, flagsBitmask (1=direct,2=emit,4=bounce,8=refl), maxBounces, bounceScale
  scale: vec4f,  // gridG, maxNearSh, nearRad, floorGloss
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_mir: vec4f, alb_r: vec4f }; // emit.rgb, w: mirrorness (>0.5 mirror, 0 matte, -1 emitter); alb.rgb, r
struct Emit { pos_r: vec4f, col_id: vec4f };
struct CoarseLight { pos_r: vec4f, flux_box: vec4f };
struct CoarseLightsU { hdr: vec4u, items: array<CoarseLight, 512> };
struct Hit  { t: f32, n: vec3f, ok: bool };
struct TraceRes { t: f32, n: vec3f, id: i32 };

const S_MAP = ${S};

@group(0) @binding(0) var<uniform> u: AtriumU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
@group(0) @binding(3) var smp: sampler;

fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
}
fn smap(layer: i32, n: vec3f) -> vec3f {
  let x = octEnc(n) * f32(S_MAP - 1);
  return textureSampleLevel(maps, smp, (x + .5) / f32(S_MAP), layer, 0.).xyz;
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
  return Hit(t, normalize(ro + t * rd - c), true);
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

fn shadowPartVis(pi: i32, P: Part, oc: vec3f, b: f32, perp2: f32, l: vec3f, amp: f32) -> f32 {
  let rb = P.a.x;
  let tc0 = -b;
  let penBound = amp * max(tc0 + rb, 0.);
  if (isBall(P)) {
    if (amp <= 0.) { return 0.; }
    let dist = sqrt(perp2) - rb;
    let hw = amp * max(tc0, 0.);
    if (hw <= 1e-5) { return select(1., 0., dist <= 0.); }
    return smoothstep(-hw, hw, dist);
  }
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
  for (var k = 0; k < 5; k++) {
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
    if (dUp - dLo < 5e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}

fn skyCol(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  let horiz = vec3f(0.11, 0.13, 0.22);
  let zen = vec3f(0.015, 0.028, 0.085);
  let sunGlow = pow(max(dot(d, normalize(u.sun.xyz)), 0.), 32.) * vec3f(1.1, 0.68, 0.30);
  return mix(horiz, zen, pow(max(y, 0.), 0.55)) + sunGlow;
}

// Marble checkerboard floor with delicate golden inlay lines
fn floorAlbedo(p: vec3f) -> vec3f {
  let gx = floor(p.x * 0.5); let gz = floor(p.z * 0.5);
  let ch = (gx + gz) - 2. * floor((gx + gz) * 0.5);
  let fx = abs(fract(p.x * 0.5) - 0.5);
  let fz = abs(fract(p.z * 0.5) - 0.5);
  let grout = smoothstep(0.47, 0.495, max(fx, fz));
  let vein = 0.5 + 0.5 * sin(p.x * 2.1 + sin(p.z * 1.7 + p.x * 0.8) * 1.4);
  let darkM = mix(vec3f(0.04, 0.048, 0.07), vec3f(0.08, 0.09, 0.13), vein * 0.45);
  let lightM = mix(vec3f(0.32, 0.29, 0.25), vec3f(0.42, 0.38, 0.33), vein * 0.35);
  var alb = mix(darkM, lightM, ch);
  alb = mix(alb, vec3f(0.36, 0.28, 0.14), grout * 0.65);
  if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= 0.32; }
  return alb;
}

fn camRay(fragXY: vec2f) -> vec3f {
  let uv = (fragXY / u.view.xy * 2. - 1.) * vec2f(1., -1.);
  return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
}
fn gridG() -> i32 { return i32(u.scale.x); }
fn gridCellOf(p: vec3f) -> vec3i {
  return clamp(vec3i(floor((p - u.grid.xyz) / u.grid.w)), vec3i(0), vec3i(gridG() - 1));
}
fn gridFlat(c: vec3i) -> u32 {
  let G = gridG();
  return u32((c.z * G + c.y) * G + c.x);
}
`;

const ATRIUM_SH_TILE_FN = /* wgsl */`
fn sunlightTiled(p: vec3f, l: vec3f, own: i32) -> f32 {
  let amp = u.fwd.w;
  let G = i32(u.shInfo.z);
  let tx = clamp(i32(floor((dot(p, u.shU.xyz) - u.shU.w) * u.shInfo.x)), 0, G - 1);
  let ty = clamp(i32(floor((dot(p, u.shV.xyz) - u.shV.w) * u.shInfo.y)), 0, G - 1);
  let cell = shGrid[u32(ty * G + tx)];
  let end = cell.x + cell.y;
  let pz = dot(p, l);
  let useZ = u.shZ.w > .5;
  var vis = 1.;
  for (var k = cell.x; k < end; k++) {
    let packed = shList[k];
    let pi = i32(packed & 0xffffffu);
    if (pi == own) { continue; }
    if (useZ) {
      let zMax = u.shZ.x + f32((packed >> 24u) & 255u) * (u.shZ.z - u.shZ.x) / 255.;
      if (zMax < pz) { continue; }
    }
    let P = parts[pi];
    let oc = p - vec3f(P.m0.w, P.m1.w, P.m2.w);
    let b = dot(oc, l);
    let rb = P.a.x;
    if (-b + rb <= 0.) { continue; }
    let rTot = rb + amp * max(-b + rb, 0.);
    let perp2 = max(dot(oc, oc) - b * b, 0.);
    if (perp2 >= rTot * rTot) { continue; }
    vis = min(vis, shadowPartVis(pi, P, oc, b, perp2, l, amp));
    if (vis <= .01) { return 0.; }
  }
  return vis;
}
`;

// Hybrid exact ray trace: checks ~66 static architectural solids + 32³ dynamic grid DDA!
const ATRIUM_TRACE_FN = /* wgsl */`
fn traceAtriumRay(ro: vec3f, rd: vec3f, skipId: i32) -> TraceRes {
  var bestT = 80.0;
  var bestId = -1;
  var bestN = vec3f(0., 1., 0.);

  // 1. Static architectural pieces (pillars, plinths, arches, mirror walls, central obelisk)
  let nSt = i32(u.feat.x);
  for (var si = 0; si < nSt; si++) {
    if (si == skipId) { continue; }
    let P = parts[si];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rb = P.a.x;
    let oc = ro - c;
    let b = dot(oc, rd);
    if (b > rb) { continue; }
    if (dot(oc, oc) - b * b > rb * rb) { continue; }
    let tNear = max(0., -b - rb);
    if (tNear >= bestT) { continue; }
    let h = partHit(si, ro, rd);
    if (h.ok && h.t > 1e-3 && h.t < bestT) {
      bestT = h.t; bestId = si; bestN = h.n;
    }
  }

  // 2. Dynamic colliding/morphing solids via 32³ grid DDA
  let G = gridG();
  let cs = u.grid.w;
  let gMin = u.grid.xyz;
  let gMax = gMin + vec3f(f32(G) * cs);
  let invD = vec3f(
    select(1. / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1. / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1. / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.));
  let tExit = min(min(thi.x, thi.y), min(thi.z, bestT));
  if (tEnter < tExit) {
    let pS = ro + rd * (tEnter + 1e-4);
    var cell = clamp(vec3i(floor((pS - gMin) / cs)), vec3i(0), vec3i(G - 1));
    let gStep = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
    let nextB = gMin + (vec3f(cell) + vec3f(select(0., 1., rd.x >= 0.), select(0., 1., rd.y >= 0.), select(0., 1., rd.z >= 0.))) * cs;
    var tNext = (nextB - ro) * invD;
    let tDelta = abs(vec3f(cs) * invD);

    for (var s = 0; s < 36; s++) {
      let gc = gridCells[gridFlat(cell)];
      let end = gc.x + gc.y;
      for (var k = gc.x; k < end; k++) {
        let j = i32(gridIdx[k]);
        if (j == skipId) { continue; }
        let pr = gridPosR[k];
        let oc = ro - pr.xyz;
        let b = dot(oc, rd);
        let rb = pr.w;
        if (b > rb) { continue; }
        if (dot(oc, oc) - b * b > rb * rb) { continue; }
        let tNear = max(0., -b - rb);
        if (tNear >= bestT) { continue; }
        let h = partHit(j, ro, rd);
        if (h.ok && h.t > 1e-3 && h.t < bestT) {
          bestT = h.t; bestId = j; bestN = h.n;
        }
      }
      let tNextMin = min(tNext.x, min(tNext.y, tNext.z));
      if (bestId >= 0 && bestT <= tNextMin + cs * 0.5) { break; }
      if (tNextMin >= tExit) { break; }
      if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
      else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
      else { cell.z += gStep.z; tNext.z += tDelta.z; }
      if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= G || cell.y >= G || cell.z >= G) { break; }
    }
  }
  return TraceRes(bestT, bestN, bestId);
}

fn traceAnyHitDist(ro: vec3f, rd: vec3f, maxDist: f32, skipA: i32, skipB: i32) -> bool {
  let nSt = i32(u.feat.x);
  for (var si = 0; si < nSt; si++) {
    if (si == skipA || si == skipB) { continue; }
    let P = parts[si];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rb = P.a.x;
    let oc = ro - c;
    let b = dot(oc, rd);
    if (b > rb || -b - rb >= maxDist) { continue; }
    if (dot(oc, oc) - b * b > rb * rb) { continue; }
    let h = partHit(si, ro, rd);
    if (h.ok && h.t > 0.02 && h.t < maxDist) { return true; }
  }
  return false;
}
`;

// Build compact active emitter list + coarse 8x8x8 far emitter super-grid directly on GPU
export const SHADER_ATRIUM_EMIT_GRID = (S) => ATRIUM_COMMON(S) + /* wgsl */`
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read_write> emitCounts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> emitCells: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> emitCursors: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> emitGrid: array<Emit>;
@group(0) @binding(9) var<storage, read_write> coarseAcc: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> coarseOut: CoarseLightsU;

const E_FP = 256.0;
fn coarseCellOf(c: vec3i) -> u32 {
  let G = gridG();
  let sc = max(1, G / 8);
  let cc = clamp(c / sc, vec3i(0), vec3i(7));
  return u32((cc.z * 8 + cc.y) * 8 + cc.x);
}

@compute @workgroup_size(64)
fn csEmitCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  if (mats[i].emit_mir.w >= -0.5) { return; }
  let P = parts[i];
  let p = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let c = gridCellOf(p);
  atomicAdd(&emitCounts[gridFlat(c)], 1u);

  let M = mats[i];
  let r2 = P.a.x * P.a.x;
  let flux = M.emit_mir.rgb * r2;
  let fw = flux.r + flux.g + flux.b;
  let bi = coarseCellOf(c) * 8u;
  let q = max(1u, u32(fw * E_FP));
  atomicAdd(&coarseAcc[bi + 0u], u32(clamp((p.x + 64.) * f32(q), 0., 4e9)));
  atomicAdd(&coarseAcc[bi + 1u], u32(clamp((p.y + 64.) * f32(q), 0., 4e9)));
  atomicAdd(&coarseAcc[bi + 2u], u32(clamp((p.z + 64.) * f32(q), 0., 4e9)));
  atomicAdd(&coarseAcc[bi + 3u], q);
  atomicAdd(&coarseAcc[bi + 4u], u32(flux.r * E_FP));
  atomicAdd(&coarseAcc[bi + 5u], u32(flux.g * E_FP));
  atomicAdd(&coarseAcc[bi + 6u], u32(flux.b * E_FP));
  atomicAdd(&coarseAcc[bi + 7u], 1u);
}

var<workgroup> shE: array<u32, 256>;
@compute @workgroup_size(256)
fn csEmitScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let G = u32(gridG());
  let nCells = G * G * G;
  let per = (nCells + 255u) / 256u;
  let lo = tid * per; let hi = min(lo + per, nCells);
  var s = 0u;
  for (var c = lo; c < hi; c++) { s += atomicLoad(&emitCounts[c]); }
  shE[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var add = 0u;
    if (tid >= off) { add = shE[tid - off]; }
    workgroupBarrier();
    shE[tid] += add;
    workgroupBarrier();
  }
  var acc = select(0u, shE[tid - 1u], tid > 0u);
  for (var c = lo; c < hi; c++) {
    let cnt = atomicLoad(&emitCounts[c]);
    emitCells[c] = vec2u(acc, cnt);
    atomicStore(&emitCursors[c], acc);
    acc += cnt;
  }
}

@compute @workgroup_size(64)
fn csEmitFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  let M = mats[i];
  if (M.emit_mir.w >= -0.5) { return; }
  let P = parts[i];
  let p = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let slot = atomicAdd(&emitCursors[gridFlat(gridCellOf(p))], 1u);
  emitGrid[slot] = Emit(vec4f(p, P.a.x), vec4f(M.emit_mir.rgb, f32(i)));
}

@compute @workgroup_size(1)
fn csEmitCoarse() {
  var cnt = 0u;
  for (var ci = 0u; ci < 512u; ci++) {
    let bi = ci * 8u;
    let n = atomicLoad(&coarseAcc[bi + 7u]);
    if (n == 0u) { continue; }
    let q = max(f32(atomicLoad(&coarseAcc[bi + 3u])), 1.);
    let px = f32(atomicLoad(&coarseAcc[bi + 0u])) / q - 64.;
    let py = f32(atomicLoad(&coarseAcc[bi + 1u])) / q - 64.;
    let pz = f32(atomicLoad(&coarseAcc[bi + 2u])) / q - 64.;
    let fr = f32(atomicLoad(&coarseAcc[bi + 4u])) / E_FP;
    let fg = f32(atomicLoad(&coarseAcc[bi + 5u])) / E_FP;
    let fb = f32(atomicLoad(&coarseAcc[bi + 6u])) / E_FP;
    let cx = ci & 7u; let cy = (ci >> 3u) & 7u; let cz = ci >> 6u;
    coarseOut.items[cnt] = CoarseLight(vec4f(px, py, pz, 0.5), vec4f(fr, fg, fb, f32(cx | (cz << 4u) | (cy << 8u))));
    cnt++;
  }
  coarseOut.hdr = vec4u(cnt, max(1u, u32(gridG()) / 8u), 0u, 0u);
}
`;

// Pass 1: Support-Map Proxy G-Buffer (exact ray-vs-support-map intersection, zero triangles!)
export const SHADER_ATRIUM_GEOM = (S) => ATRIUM_COMMON(S) + /* wgsl */`
@group(0) @binding(4) var<storage, read> instIds: array<u32>;
fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w, dot(r, u.up.xyz) / u.up.w, (z - 0.1) * 180. / 179.9, z);
}
struct V { @builtin(position) clip: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat) pi: u32 };
@vertex fn vsProxy(@location(0) local: vec3f, @builtin(instance_index) k: u32) -> V {
  let pi = instIds[k];
  let P = parts[pi];
  let loc = local * (P.a.x * 1.05);
  let wp = P.m0.xyz * loc.x + P.m1.xyz * loc.y + P.m2.xyz * loc.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  var o: V; o.p = wp; o.clip = proj(wp); o.pi = pi; return o;
}
struct GOut { @location(0) posId: vec4f, @location(1) norm: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fsGeom(v: V) -> GOut {
  var o: GOut;
  let ro = u.pos.xyz; let rd = normalize(v.p - ro); let pi = i32(v.pi);
  let h = partHit(pi, ro, rd);
  if (!h.ok || h.t <= 1e-3) { discard; return o; }
  let p = ro + h.t * rd; let z = dot(p - ro, u.fwd.xyz);
  o.depth = (z - 0.1) * 180. / 179.9 / z;
  o.posId = vec4f(p, f32(pi));
  o.norm = vec4f(h.n, 1.);
  return o;
}
`;

// Pass 2: Direct sun + 128² exact soft area shadows + sky ambient + self-emitting lanterns
export const SHADER_ATRIUM_DIRECT = (S) => ATRIUM_COMMON(S) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read> mats: array<Mat>;
` + ATRIUM_SH_TILE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.74, 0.62, 0.46);
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    let p = gp.xyz; let pi = i32(gp.w + .5);
    let n = normalize(gn.xyz);
    let rd = normalize(p - ro);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) {
      let ndv = max(dot(n, -rd), 0.);
      return vec4f(M.emit_mir.rgb * (0.52 + 0.42 * ndv), 1.);
    }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 8e-3, L, pi); }
    let mir = clamp(M.emit_mir.w, 0., 1.);
    let diffW = 1. - 0.90 * mir;
    let specPow = mix(36., 180., mir);
    let specK = mix(0.24, 1.15, mir);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK;
    let amb = (0.06 + 0.07 * max(n.y, 0.)) * vec3f(0.30, 0.38, 0.62);
    let col = M.alb_r.rgb * diffW * (sun * sunCol + amb) + sun * spec * sunCol;
    return vec4f(col, 1.);
  }
  let rd = camRay(frag.xy);
  var col = skyCol(rd);
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 8e-3, L, -1); }
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 72.) * 0.32 * u.scale.w;
    let amb = 0.08 * vec3f(0.30, 0.38, 0.62);
    col = alb * (sun * sunCol + amb) + sun * spec * sunCol;
  }
  return vec4f(col, 1.);
}
`;

// Pass 3: Two-tier GPU lantern lighting (near grid cells with architectural shadows + 8³ coarse far grid) + local 1-bounce GI bleed
export const SHADER_ATRIUM_EMIT_GI = (S) => ATRIUM_COMMON(S) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(8) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(10) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(11) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(12) var<uniform> coarseU: CoarseLightsU;
` + ATRIUM_TRACE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsEmitGi(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let flags = u32(u.feat.y);
  let doEmit = (flags & 2u) != 0u;
  let doGi = (flags & 4u) != 0u;
  if (!doEmit && !doGi) { return vec4f(0.); }

  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.); var pi = -1; var mir = 0.;
  var rd = vec3f(0.);
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz); rd = normalize(p - ro);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.); }
    mir = clamp(M.emit_mir.w, 0., 1.);
    alb = M.alb_r.rgb * (1. - 0.88 * mir);
  } else {
    rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 5.0) { return vec4f(0.); }
    alb = floorAlbedo(p);
  }

  let G = gridG();
  let c0 = gridCellOf(p);
  var irrad = vec3f(0.);
  var specSum = vec3f(0.);

  if (doEmit) {
    // 1. Coarse 8x8x8 far glowing clusters (smooth full-hall coloured radiance)
    let cntC = coarseU.hdr.x;
    let sc = max(1, i32(coarseU.hdr.y));
    let myC = clamp(c0 / sc, vec3i(0), vec3i(7));
    for (var ci = 0u; ci < cntC; ci++) {
      let cl = coarseU.items[ci];
      let pk = u32(cl.flux_box.w + 0.5);
      let cx = i32(pk & 15u); let cz = i32((pk >> 4u) & 15u); let cy = i32((pk >> 8u) & 15u);
      if (abs(cx - myC.x) <= 1 && abs(cy - myC.y) <= 1 && abs(cz - myC.z) <= 1) { continue; }
      let v = cl.pos_r.xyz - p;
      let d2 = dot(v, v);
      if (d2 < 0.25) { continue; }
      let d = sqrt(d2);
      let ndl = max(dot(n, v / d), 0.);
      if (ndl <= 0.) { continue; }
      irrad += cl.flux_box.rgb * (ndl / (d2 + 1.8) * 1.45);
    }

    // 2. Near glowing lanterns in 3x3x3 fine cells (with architectural pillar/wall shadow test!)
    let nr = i32(u.scale.z);
    let lo = max(c0 - vec3i(nr), vec3i(0));
    let hi = min(c0 + vec3i(nr), vec3i(G - 1));
    var shLeft = i32(u.scale.y);
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
          let end = ec.x + ec.y;
          for (var k = ec.x; k < end; k++) {
            let em = emitGrid[k];
            let ej = i32(em.col_id.w + 0.5);
            if (ej == pi) { continue; }
            let v = em.pos_r.xyz - p;
            let d2 = dot(v, v);
            if (d2 < 1e-4) { continue; }
            let d = sqrt(d2);
            let L = v / d;
            let ndl = max(dot(n, L), 0.);
            if (ndl <= 0.) { continue; }
            var vis = 1.0;
            if (shLeft > 0 && d > 0.5) {
              shLeft--;
              if (traceAnyHitDist(p + n * 0.03, L, max(d - em.pos_r.w - 0.06, 0.05), pi, ej)) { vis = 0.08; }
            }
            let att = (em.pos_r.w * em.pos_r.w) / (d2 + 0.35) * 2.6 * vis;
            irrad += em.col_id.rgb * (ndl * att);
            let Hh = normalize(L - rd);
            specSum += em.col_id.rgb * (pow(max(dot(n, Hh), 0.), 42.) * att * 0.14);
          }
        }
      }
    }
  }

  // 3. Dynamic 1-bounce GI colour bleed from nearby sunlit solids
  if (doGi) {
    let Lsun = normalize(u.sun.xyz);
    let cs = u.grid.w;
    let rCut = cs * 2.0; let rCut2 = rCut * rCut;
    let lo = max(c0 - vec3i(1), vec3i(0));
    let hi = min(c0 + vec3i(1), vec3i(G - 1));
    var bIrr = vec3f(0.);
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
          let end = gc.x + gc.y;
          for (var k = gc.x; k < end; k++) {
            let j = i32(gridIdx[k]);
            if (j == pi) { continue; }
            let pr = gridPosR[k];
            let v = pr.xyz - p;
            let d2 = dot(v, v);
            if (d2 >= rCut2 || d2 < 1e-5) { continue; }
            let Mj = mats[j];
            if (Mj.emit_mir.w < -0.5) { continue; }
            let d = sqrt(d2); let dir = v / d;
            let nd = max(dot(n, dir), 0.);
            if (nd <= 0.) { continue; }
            let rj = pr.w;
            let ff = (rj * rj / (d2 + rj * rj)) * nd * (1. - d2 / rCut2);
            let faceSun = 0.45 + 0.65 * max(dot(-dir, Lsun), 0.);
            bIrr += Mj.alb_r.rgb * (ff * faceSun * u.feat.w);
          }
        }
      }
    }
    irrad += bIrr;
  }

  return vec4f(alb * irrad + specSum * mix(0.25, 1.0, mir), 1.);
}
`;

// Pass 4: Live 1-to-3-Bounce Recursive Mirror Reflections (Mirror Walls <-> Chrome Obelisk <-> Chrome Spheres <-> Hall + Polished Marble Floor!)
export const SHADER_ATRIUM_REFLECT = (S) => ATRIUM_COMMON(S) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(9) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(10) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(11) var<storage, read> shList: array<u32>;
@group(0) @binding(12) var<uniform> coarseU: CoarseLightsU;
` + ATRIUM_SH_TILE_FN + ATRIUM_TRACE_FN + /* wgsl */`

fn coarseEmitAt(p: vec3f, n: vec3f) -> vec3f {
  if ((u32(u.feat.y) & 2u) == 0u) { return vec3f(0.); }
  let cntC = coarseU.hdr.x;
  var sum = vec3f(0.);
  for (var ci = 0u; ci < cntC; ci++) {
    let cl = coarseU.items[ci];
    let v = cl.pos_r.xyz - p;
    let d2 = dot(v, v);
    let d = sqrt(max(d2, 0.25));
    let ndl = max(dot(n, v / d), 0.);
    if (ndl > 0.) { sum += cl.flux_box.rgb * (ndl / (d2 + 1.5) * 1.55); }
  }
  return sum;
}

fn shadeHit(ro: vec3f, rd: vec3f, h: TraceRes) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.74, 0.62, 0.46);
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) { return M.emit_mir.rgb * 0.92; }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 1e-2, L, h.id); }
    let amb = (0.06 + 0.07 * max(n.y, 0.)) * vec3f(0.30, 0.38, 0.62);
    let em = coarseEmitAt(p, n);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 36.) * 0.24 * sun * sunCol;
    return M.alb_r.rgb * (sun * sunCol + amb + em) + spec;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 1e-2, L, -1); }
    let em = coarseEmitAt(p, n);
    return alb * (sun * sunCol + 0.08 * vec3f(0.30, 0.38, 0.62) + em);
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
  let camP = u.pos.xyz;
  let maxB = clamp(i32(u.feat.z + 0.5), 1, 3);

  var rOrig = vec3f(0.); var rDir = vec3f(0.); var skipId = -1;
  var throughput = vec3f(0.);
  var isFloor = false;

  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    let pi = i32(gp.w + .5);
    let M = mats[pi];
    if (M.emit_mir.w < 0.45) { return vec4f(0.); }
    let p = gp.xyz; let n = normalize(gn.xyz);
    let rd = normalize(p - camP);
    let fres = mix(0.68, 0.96, M.emit_mir.w) + (1. - mix(0.68, 0.96, M.emit_mir.w)) * pow(1. - max(dot(-rd, n), 0.), 5.);
    rOrig = p + n * 0.012;
    rDir = reflect(rd, n);
    skipId = pi;
    throughput = M.alb_r.rgb * fres;
  } else {
    // Polished checkerboard marble floor Fresnel reflection (1 bounce, or 2 into mirrors!)
    if (u.scale.w <= 0.01) { return vec4f(0.); }
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    let p = camP - camP.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 2.0) { return vec4f(0.); }
    let n = vec3f(0., 1., 0.);
    let fres = (0.14 + 0.58 * pow(1. - max(dot(-rd, n), 0.), 4.)) * u.scale.w;
    rOrig = p + n * 0.012;
    rDir = reflect(rd, n);
    skipId = -1;
    throughput = vec3f(fres);
    isFloor = true;
  }

  var accum = vec3f(0.);
  let bLim = select(maxB, min(maxB, 2), isFloor);
  for (var b = 0; b < 3; b++) {
    if (b >= bLim) { break; }
    let h = traceAtriumRay(rOrig, rDir, skipId);
    let hitFloor = h.id < 0 && rDir.y < -1e-5;
    // Check if floor is closer than a distant hit
    var finalH = h;
    if (rDir.y < -1e-5) {
      let tFl = -rOrig.y / rDir.y;
      if (tFl > 1e-3 && (h.id < 0 || tFl < h.t)) {
        finalH = TraceRes(tFl, vec3f(0., 1., 0.), -1);
      }
    }
    if (finalH.id >= 0 && mats[finalH.id].emit_mir.w > 0.45 && b + 1 < bLim) {
      let Mh = mats[finalH.id];
      let pNext = rOrig + rDir * finalH.t;
      let fres = 0.78 + 0.22 * pow(1. - max(dot(-rDir, finalH.n), 0.), 5.);
      // Small diffuse/specular contribution from mirror frame + continue recursive bounce!
      accum += throughput * shadeHit(rOrig, rDir, finalH) * 0.10;
      throughput *= Mh.alb_r.rgb * fres;
      rOrig = pNext + finalH.n * 0.012;
      rDir = reflect(rDir, finalH.n);
      skipId = finalH.id;
    } else {
      accum += throughput * shadeHit(rOrig, rDir, finalH);
      break;
    }
  }
  return vec4f(accum, 1.);
}
`;

export const SHADER_ATRIUM_COMPOSITE = /* wgsl */`
struct CompU { expo: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var texDirect: texture_2d<f32>;
@group(0) @binding(1) var texEmitGi: texture_2d<f32>;
@group(0) @binding(2) var texRefl: texture_2d<f32>;
@group(0) @binding(3) var<uniform> cu: CompU;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
fn aces(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}
@fragment fn fsComposite(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let c = (textureLoad(texDirect, xy, 0).rgb
        + textureLoad(texEmitGi, xy, 0).rgb
        + textureLoad(texRefl, xy, 0).rgb) * cu.expo;
  let d = fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(aces(c) + d / 255., 1.);
}
`;


// ============================================================ REAL-BUFFER DEBUG VIEWS FOR FILM (Zero cost on default path!)
// Modes (passed in uDbg.mode): 1=depth (real gbPos + analytic floor), 2=normals (real gbNorm),
//                              3=ids (real gbPos.w), 4=shadowtiles (real 128² shGrid), 5=grid (real 32³ gridCells)
export const SHADER_ATRIUM_DEBUG = (S) => ATRIUM_COMMON(S) + /* wgsl */`
struct DbgU { mode: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(8) var<uniform> dbg: DbgU;

fn heatCol(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0., 1.);
  let c0 = vec3f(0.05, 0.08, 0.22);
  let c1 = vec3f(0.06, 0.58, 0.76);
  let c2 = vec3f(0.95, 0.84, 0.16);
  let c3 = vec3f(0.96, 0.18, 0.10);
  if (t < 0.33) { return mix(c0, c1, t * 3.0); }
  if (t < 0.67) { return mix(c1, c2, (t - 0.33) * 3.0); }
  return mix(c2, c3, (t - 0.67) * 3.0);
}
fn hashIdCol(id: u32) -> vec3f {
  let h = fract(f32(id) * 0.61803398875 + 0.17);
  let s = 0.72 + 0.22 * fract(f32(id) * 0.381966);
  let v = 0.78 + 0.20 * fract(f32(id) * 0.276393);
  let k = vec3f(1., 2./3., 1./3.);
  let p = abs(fract(vec3f(h) + k) * 6. - 3.);
  return v * mix(vec3f(1.), clamp(p - 1., vec3f(0.), vec3f(1.)), s);
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsDebug(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let mode = i32(dbg.mode + 0.5);
  let W = u.view.x; let H = u.view.y;
  let ro = u.pos.xyz;
  let gn = textureLoad(gbNorm, xy, 0);

  // 1: Linear depth (real gbPos + analytic floor plane)
  if (mode == 1) {
    var z = 1e9;
    if (gn.w > 0.5) {
      let p = textureLoad(gbPos, xy, 0).xyz;
      z = dot(p - ro, u.fwd.xyz);
    } else {
      let rd = camRay(frag.xy);
      if (rd.y < -1e-5) {
        let p = ro - ro.y / rd.y * rd;
        z = dot(p - ro, u.fwd.xyz);
      }
    }
    if (z > 1e8) { return vec4f(0.02, 0.025, 0.04, 1.); }
    let lin = clamp(1.0 - (z - 1.5) / 28.0, 0., 1.);
    return vec4f(vec3f(pow(lin, 1.3)), 1.);
  }

  // 2: World normals (real gbNorm + analytic floor normal)
  if (mode == 2) {
    if (gn.w > 0.5) { return vec4f(normalize(gn.xyz) * 0.5 + 0.5, 1.); }
    let rd = camRay(frag.xy);
    if (rd.y < -1e-5) { return vec4f(0.5, 1.0, 0.5, 1.); }
    return vec4f(0.02, 0.025, 0.04, 1.);
  }

  // 3: Body ID buffer (real gbPos.w hashed per solid!)
  if (mode == 3) {
    if (gn.w > 0.5) {
      let gp = textureLoad(gbPos, xy, 0);
      let id = u32(max(gp.w, 0.) + 0.5);
      let n = normalize(gn.xyz);
      let ndl = 0.55 + 0.45 * max(dot(n, normalize(u.sun.xyz)), 0.);
      return vec4f(hashIdCol(id) * ndl, 1.);
    }
    let rd = camRay(frag.xy);
    if (rd.y < -1e-5) { return vec4f(0.09, 0.10, 0.13, 1.); }
    return vec4f(0.02, 0.025, 0.04, 1.);
  }

  // 4: 128² Shadow Tile Counts (real shGrid!)
  if (mode == 4) {
    let side = min(W, H) * 0.94;
    let ox = (W - side) * 0.5; let oy = (H - side) * 0.5;
    let uv = (frag.xy - vec2f(ox, oy)) / side;
    if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) { return vec4f(0.04, 0.05, 0.07, 1.); }
    let G = max(i32(u.shInfo.z + 0.5), 1);
    let tx = clamp(i32(floor(uv.x * f32(G))), 0, G - 1);
    let ty = clamp(i32(floor(uv.y * f32(G))), 0, G - 1);
    let cnt = f32(shGrid[u32(ty * G + tx)].y);
    let fuv = fract(uv * f32(G));
    let line = min(fuv.x, fuv.y) < 0.06;
    var c = select(heatCol(log2(cnt + 1.0) / 5.0), vec3f(0.03, 0.04, 0.08), cnt < 0.5);
    if (line) { c *= 0.72; }
    return vec4f(c, 1.);
  }

  // 5: 32³ Neighbour Grid Occupancy (real gridCells in 3D camera DDA!)
  let rd = camRay(frag.xy);
  var bg = vec3f(0.02, 0.025, 0.04);
  var tMax = 45.0;
  if (gn.w > 0.5) {
    let gp = textureLoad(gbPos, xy, 0);
    let n = normalize(gn.xyz);
    bg = vec3f(0.08, 0.095, 0.12) * (0.45 + 0.55 * max(dot(n, normalize(u.sun.xyz)), 0.));
    tMax = length(gp.xyz - ro) + 0.35;
  } else if (rd.y < -1e-5) {
    let tFl = -ro.y / rd.y;
    tMax = min(tMax, tFl + 0.25);
    bg = vec3f(0.06, 0.07, 0.09);
  }
  let G = gridG();
  let cs = u.grid.w;
  let gMin = u.grid.xyz;
  let gMax = gMin + vec3f(f32(G) * cs);
  let invD = vec3f(
    select(1. / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1. / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1. / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v); let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  var accCol = vec3f(0.); var alpha = 0.0;
  if (tEnter < tExit) {
    let pS = ro + rd * (tEnter + 1e-4);
    var cell = clamp(vec3i(floor((pS - gMin) / cs)), vec3i(0), vec3i(G - 1));
    let gStep = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
    let nextB = gMin + (vec3f(cell) + vec3f(select(0., 1., rd.x >= 0.), select(0., 1., rd.y >= 0.), select(0., 1., rd.z >= 0.))) * cs;
    var tNext = (nextB - ro) * invD;
    let tDelta = abs(vec3f(cs) * invD);
    var tCur = tEnter;
    for (var s = 0; s < 52; s++) {
      let cnt = f32(gridCells[gridFlat(cell)].y);
      let tStep = min(min(tNext.x, min(tNext.y, tNext.z)), tExit);
      if (cnt > 0.5) {
        let midP = ro + rd * (0.5 * (tCur + tStep));
        let loc = fract((midP - gMin) / cs);
        let edge = min(min(min(loc.x, 1.-loc.x), min(loc.y, 1.-loc.y)), min(loc.z, 1.-loc.z)) < 0.06;
        let hc = heatCol(log2(cnt + 1.0) / 3.5);
        let cCol = select(hc, hc * 1.35 + vec3f(0.15), edge);
        let a = select(0.32, 0.65, edge);
        accCol += (1.0 - alpha) * a * cCol;
        alpha += (1.0 - alpha) * a;
        if (alpha > 0.94) { break; }
      }
      tCur = tStep;
      if (tStep >= tExit) { break; }
      if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
      else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
      else { cell.z += gStep.z; tNext.z += tDelta.z; }
      if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= G || cell.y >= G || cell.z >= G) { break; }
    }
  }
  return vec4f(accCol + (1.0 - alpha) * bg, 1.);
}
`;
