// Shaders for resonant/sponza-hybrid.html: 3-Way Hybrid WebGPU Renderer on Khronos Sponza.
// Combines the measured strength of each representation in ONE shared deferred G-Buffer + depth32float:
//   1. Traditional Triangles: razor-sharp primary visibility of 262k-tri Khronos Sponza + 512² UV textures + 2048² sun shadow map
//   2. Resonant Wave Packets: 8,192 progressive wave-packet surfels in a 32x16x24 DDA grid driving live multi-bounce GI
//      (sun + red/green banners + dynamic glowing support-map orbs) AND serving as a BVH-free architectural reflection proxy
//   3. Convex Support Maps: 512..2,048 dynamic colliding, morphing, chrome-mirror & glowing solids rendered directly into
//      the shared depth32float G-Buffer, colliding off Sponza's 12 stone columns via GPU GJK/EPA, casting 128² exact soft
//      area shadows onto Sponza's triangle floor/walls, and reflecting both each other and Sponza's arches.

import { GPU_PHYS_WGSL } from '../wild/gpu-physics.js';

// ============================================================ 1. SUPPORT-MAP GPU PHYSICS INSIDE SPONZA COURTYARD
export const SHADER_HYB_PREP = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct HybPhysU {
  dt: f32, time: f32, nBodies: f32, nStatic: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  stirStr: f32, morphMode: f32, floorY: f32, pad0: f32,
  boxMin: vec4f, // xyz: interior courtyard min (-10.0, 0.13, -4.35)
  boxMax: vec4f, // xyz: interior courtyard max (+9.2, 8.2, +3.85)
};
@group(0) @binding(0) var<uniform> u: HybPhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csHybPrep(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  if (i < u32(u.nStatic) || b.vel_im.w <= 0.) {
    b.col_pad.w = 1.;
    bodies[i] = b;
    parts[i] = writePartFromBody(b, b.w_bnd.x, b.w_bnd.y);
    return;
  }

  let p = b.pos_r.xyz;
  let isLantern = b.col_pad.w < -0.5;
  var acc = vec3f(0., -u.gravity, 0.);
  if (isLantern) {
    // Glowing lanterns glide gently down Sponza's nave & vaulted north/south colonnades
    let lane = i % 3u;
    let tgtZ = select(select(-3.45, 3.15, lane == 1u), -0.25 + 1.1 * sin(u.time * 0.4 + b.shape.w * 6.28), lane == 2u);
    let tgtX = -0.4 + 7.2 * sin(u.time * (0.28 + 0.14 * b.shape.w) + f32(i) * 0.73);
    let tgtY = select(1.8 + 1.3 * (0.5 + 0.5 * sin(u.time * 0.9 + b.shape.w * 5.0)), 4.6 + 1.8 * (0.5 + 0.5 * cos(u.time * 0.65 + b.shape.w * 4.0)), (i % 4u) == 0u);
    acc = vec3f(clamp((tgtX - p.x) * 1.4, -4., 4.), clamp((tgtY - p.y) * 2.2, -4., 4.), clamp((tgtZ - p.z) * 2.0, -4., 4.)) * u.stirStr;
  } else if (u.stirStr > 0.) {
    // Gentle courtyard breeze rolling & tumbling morphing gems/spheres down the nave
    let waveX = sin(p.z * 0.9 + u.time * 0.75 + b.shape.w * 3.14);
    let waveZ = cos(p.x * 0.45 - u.time * 0.65 + b.shape.w * 2.1);
    let low = clamp(1. - (p.y - u.floorY) / 2.2, 0., 1.);
    acc.x += waveX * u.stirStr * 2.4 * low;
    acc.z += waveZ * u.stirStr * 1.8 * low;
    let hop = max(0., sin(p.x * 0.6 - u.time * 1.8 + f32(i % 9u) * 0.7) - 0.55);
    acc.y += hop * u.stirStr * 7.5 * clamp(1. - (p.y - u.floorY) / 1.4, 0., 1.);
  }

  var v = b.vel_im.xyz + acc * u.dt;
  let sp = length(v);
  let maxSpd = select(6.8, 3.8, isLantern);
  if (sp > maxSpd) { v *= maxSpd / sp; }
  b.vel_im = vec4f(v, b.vel_im.w);

  // Smooth Minkowski morphing
  var wa = b.w_bnd.x; var wb = b.w_bnd.y;
  let mm = i32(b.shape.z);
  if (u.morphMode > 0.5 && mm > 0 && (u.morphMode > 1.5 || (i % 3u) == 0u)) {
    let s = 0.5 + 0.5 * sin(u.time * 1.2 + b.shape.w * 6.28318);
    let es = ease(s);
    wa = (1. - es) * b.w_bnd.x + es * 0.14 * b.w_bnd.x;
    wb = es * b.w_bnd.y + (1. - es) * 0.12 * b.w_bnd.y;
    let normW = max(wa + wb, 0.2);
    let tgtW = max(b.w_bnd.x, b.w_bnd.y);
    wa *= tgtW / normW;
    wb *= tgtW / normW;
  }
  b.pos_r.w = wa * b.w_bnd.z + wb * b.w_bnd.w;
  atomicMax(&cnts[3], bitcast<u32>(max(b.pos_r.w, 0.14)));
  bodies[i] = b;
  parts[i] = writePartFromBody(b, wa, wb);
}
`;

export const SHADER_HYB_INTEGRATE = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct HybPhysU {
  dt: f32, time: f32, nBodies: f32, nStatic: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  stirStr: f32, morphMode: f32, floorY: f32, pad0: f32,
  boxMin: vec4f,
  boxMax: vec4f,
};
@group(0) @binding(0) var<uniform> u: HybPhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;

@compute @workgroup_size(64)
fn csHybIntegrate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  if (i < u32(u.nStatic) || b.vel_im.w <= 0.) { return; }
  var v = b.vel_im.xyz * 0.992;
  var w = b.ang_iI.xyz * 0.988;
  let vl = length(v); if (vl > 12.) { v *= 12. / vl; }
  let wl = length(w); if (wl > 12.) { w *= 12. / wl; }
  var pos = b.pos_r.xyz + v * u.dt;
  pos = clamp(pos, u.boxMin.xyz + vec3f(0.15), u.boxMax.xyz - vec3f(0.15));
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

export const SHADER_HYB_GRID = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
struct HybPhysU {
  dt: f32, time: f32, nBodies: f32, nStatic: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
  stirStr: f32, morphMode: f32, floorY: f32, pad0: f32,
  boxMin: vec4f,
  boxMax: vec4f,
};
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };
@group(0) @binding(0) var<uniform> u: HybPhysU;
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
  let span = max(u.boxMax.x - u.boxMin.x, max(u.boxMax.y - u.boxMin.y, u.boxMax.z - u.boxMin.z));
  return max(max(2. * maxR + MARGIN + 1e-3, span / f32(gcfg.gridG)), 0.65);
}
fn bodyCell(p: vec3f, cs: f32) -> vec3i {
  let G = i32(gcfg.gridG);
  return clamp(vec3i(floor((p - u.boxMin.xyz) / cs)), vec3i(0), vec3i(G - 1));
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
  let tid = lid.x; let bi = wid.x; let cid = bi * 256u + tid;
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
  if (valid) { gridCells[cid] = vec2u(shBlk[tid] - v, v); }
  if (tid == 255u) { blockSums[bi] = shBlk[255]; }
}

var<workgroup> shTop: array<u32, 256>;
@compute @workgroup_size(256)
fn csGridScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x; let nb = gcfg.numBlocks; let per = (nb + 255u) / 256u;
  let lo = tid * per; let hi = min(lo + per, nb);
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
  for (var b = lo; b < hi; b++) { let bv = blockSums[b]; blockSums[b] = acc; acc += bv; }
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
  let n = u32(u.nBodies); let nSt = u32(u.nStatic);
  if (i < nSt || i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let maxC = u32(u.maxContacts); let maxP = u32(u.maxPairs);

  // 1. Sponza floor + interior corridor walls
  var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
  var wD = array<f32, 5>(u.boxMin.y, u.boxMin.x, -u.boxMax.x, u.boxMin.z, -u.boxMax.z);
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

  // 2. Dynamic body vs Sponza's 12 real stone column colliders (exact convex GJK/EPA!)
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

  // 3. Dynamic vs dynamic in 3x3x3 cells of 32³ grid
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

// ============================================================ 2. SHARED UNIFORMS, SUPPORT-MAP MATH, WAVE-PACKET GRID
const HYB_COMMON = (S) => /* wgsl */`
struct HybU {
  vp: mat4x4f,         // 0..64: exact shared view-projection matrix (Triangles & Support Maps!)
  camPos_expo: vec4f,  // xyz: camPos, w: exposure
  camRight_tx: vec4f,  // xyz: right, w: tanHalfFovX
  camUp_ty: vec4f,     // xyz: up, w: tanHalfFovY
  camFwd_soft: vec4f,  // xyz: fwd, w: softShadowAmp
  view_n: vec4f,       // x: w, y: h, z: nBodies, w: nStatic
  sunDir_int: vec4f,   // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f,  // rgb: sunColor, w: triShadowBias
  shOrigin: vec4f,     // xyz: ortho center, w: orthoHalfExtent
  shRight: vec4f,      // xyz: right, w: orthoDepthSpan
  shUp: vec4f,         // xyz: up, w: shRes
  shFwd: vec4f,        // xyz: fwd (-sunDir), w: flagsBitmask (1=gi,2=sup,4=supSh,8=emit,16=refl,32=triSh)
  supShU: vec4f,       // offset 240: GPU-filled shMeta[0]
  supShV: vec4f,       // offset 256: GPU-filled shMeta[1]
  supShInfo: vec4f,    // offset 272: GPU-filled shMeta[2]
  supShZ: vec4f,       // offset 288: GPU-filled shMeta[3]
  dynGrid: vec4f,      // xyz: boxMin, w: cellSize
  giMin: vec4f,        // xyz: wave-packet GI grid min, w: giStrength
  giInv: vec4f,        // xyz: 1/giCellSize, w: discR2
  giDim: vec4f,        // xyz: (GX,GY,GZ), w: viewMode (0=hybrid,1=tri+gi,2=triDirect,3=giOnly,4=layers)
  misc: vec4f,         // x: dynGridG, y: floorGloss, z: depthA (far/(far-near)), w: depthB (-far*near/(far-near))
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_mir: vec4f, alb_r: vec4f };
struct CoarseLight { pos_r: vec4f, flux_box: vec4f };
struct CoarseLightsU { hdr: vec4u, items: array<CoarseLight, 512> };
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct Hit { t: f32, n: vec3f, ok: bool };

const S_MAP = ${S};

fn skyCol(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  let horiz = vec3f(0.46, 0.58, 0.78);
  let zen = vec3f(0.11, 0.28, 0.66);
  let ground = vec3f(0.14, 0.12, 0.10);
  return select(mix(horiz, zen, pow(max(y, 0.), 0.55)), mix(horiz, ground, clamp(-y * 5., 0., 1.)), y < 0.);
}
fn aces(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}
fn camRay(fragXY: vec2f, u: HybU) -> vec3f {
  let uv = (fragXY / u.view_n.xy * 2. - 1.) * vec2f(1., -1.);
  return normalize(u.camFwd_soft.xyz + uv.x * u.camRight_tx.w * u.camRight_tx.xyz + uv.y * u.camUp_ty.w * u.camUp_ty.xyz);
}
fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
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
`;

// Support-map ray hit + exact soft shadow helpers (expects parts, maps, smp in scope)
const HYB_SUP_MATH = /* wgsl */`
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
fn raySphere(ro: vec3f, rd: vec3f, c: vec3f, r: f32) -> Hit {
  let oc = ro - c; let b = dot(oc, rd);
  let disc = b * b - (dot(oc, oc) - r * r);
  if (disc < 0.) { return Hit(0., vec3f(0.), false); }
  let s = sqrt(disc); var t = -b - s;
  if (t <= 1e-4) { t = -b + s; if (t <= 1e-4) { return Hit(0., vec3f(0.), false); } }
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
  for (var it = 0; it <= 22; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    m /= ml; let md = min(dot(m, d), -1e-6); lastMd = md; tp = dot(m, A - o) / md;
    if (it == 22 && tl > -1e8) { break; }
    let X = sup(pi, m); let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == 22) { break; }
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
  let rb = P.a.x; let tc0 = -b;
  let penBound = amp * max(tc0 + rb, 0.);
  if (isBall(P)) {
    if (amp <= 0.) { return 0.; }
    let dist = sqrt(perp2) - rb; let hw = amp * max(tc0, 0.);
    if (hw <= 1e-5) { return select(1., 0., dist <= 0.); }
    return smoothstep(-hw, hw, dist);
  }
  let ol = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = vec3f(dot(P.m0.xyz, l), dot(P.m1.xyz, l), dot(P.m2.xyz, l));
  let s0 = -ol - dot(-ol, d) * d;
  var e = select(normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))), normalize(s0), dot(s0, s0) > 1e-12);
  var s = sup(pi, e) - ol; var ta = dot(s, d); var fa = s - ta * d;
  var bestLo = dot(-fa, e); if (bestLo >= penBound) { return 1.; }
  let d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - ol; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e)); if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 4; k++) {
    let ab = fb - fa; let ab2 = dot(ab, ab);
    let uu = select(0., clamp(dot(-fa, ab) / max(ab2, 1e-14), 0., 1.), ab2 > 1e-14);
    let cp = fa + uu * ab; let tc = mix(ta, tb, uu); let dUp = length(cp);
    tBest = tc; if (dUp <= 1e-6) { best = 0.; break; }
    e = -cp / dUp;
    s = sup(pi, e) - ol; let tcc = dot(s, d); let fc = s - tcc * d;
    let dLo = dot(-fc, e); bestLo = max(bestLo, dLo); if (bestLo >= penBound) { return 1.; }
    if (dUp - dLo < 6e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}
`;

// 32x16x24 Wave-Packet Surfel Grid DDA (shared by live multi-bounce GI + cross-representation reflections!)
const HYB_WAVE_DDA = /* wgsl */`
struct WaveHit { id: i32, t: f32, back: bool };
fn traceWaveGrid(
  ro: vec3f, rd: vec3f, tMax: f32, skipIdx: i32,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32
) -> WaveHit {
  let gSize = vec3f(gDim) / gInv;
  let gMax = gMin + gSize;
  let invD = vec3f(
    select(1. / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1. / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1. / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v); let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return WaveHit(-1i, tMax, false); }

  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0., 1., rd.x >= 0.), select(0., 1., rd.y >= 0.), select(0., 1., rd.z >= 0.))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);

  var bestT = tExit; var bestHit = -1i; var bestBack = false;
  let gx = gDim.x; let gy = gDim.y;
  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gy + cell.y) * gx + cell.x);
    let cRange = giCells[cid];
    let cEnd = cRange.x + cRange.y;
    for (var q = cRange.x; q < cEnd; q++) {
      let j = giCellIdx[q];
      if (i32(j) == skipIdx) { continue; }
      let s = surfels[j];
      let dn = dot(rd, s.n_ds.xyz);
      if (abs(dn) < 0.04) { continue; }
      let t = dot(s.p_r.xyz - ro, s.n_ds.xyz) / dn;
      if (t <= 0.06 || t >= bestT) { continue; }
      let dv = ro + rd * t - s.p_r.xyz;
      let r2 = max(discR2, s.p_r.w * s.p_r.w);
      if (dot(dv, dv) <= r2) {
        bestT = t; bestHit = i32(j); bestBack = (dn > 0.) && (s.n_ds.w < 0.5);
      }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestHit >= 0 && bestT <= tStep + 0.15) { return WaveHit(bestHit, bestT, bestBack); }
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
    else { cell.z += gStep.z; tNext.z += tDelta.z; }
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= gDim.x || cell.y >= gDim.y || cell.z >= gDim.z) { break; }
  }
  return WaveHit(bestHit, bestT, bestBack);
}
`;

// ============================================================ 3. PASS 1a: TRIANGLES -> SHARED G-BUFFER + 2048² SUN SHADOW MAP
export const SHADER_HYB_TRI_GEOM = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;

struct TriIn { @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv_tex: vec3f };
struct TriOut { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) uv_tex: vec3f };
struct GOut { @location(0) posId: vec4f, @location(1) normMir: vec4f, @location(2) albTag: vec4f };

@vertex fn vsTriSh(in: TriIn) -> @builtin(position) vec4f {
  let rel = in.p - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  return vec4f(dot(rel, u.shRight.xyz) / halfE, dot(rel, u.shUp.xyz) / halfE, (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5, 1.);
}

@vertex fn vsTriGeom(in: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = u.vp * vec4f(in.p, 1.);
  o.wp = in.p; o.wn = in.n; o.uv_tex = in.uv_tex;
  return o;
}

@fragment fn fsTriGeom(in: TriOut) -> GOut {
  var o: GOut;
  let layer = i32(in.uv_tex.z + 0.5);
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex.xy, max(layer, 0));
  var alb = vec3f(0.75);
  if (layer >= 0) {
    if (texel.a < 0.42) { discard; }
    alb = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - u.camPos_expo.xyz);
  if (dot(n, rd) > 0.) { n = -n; }
  // Polished Sponza marble floor catches live reflections of tumbling support-map bodies!
  let isFloor = (n.y > 0.92) && (in.wp.y < 0.35);
  let mir = select(0.0, u.misc.y, isFloor);
  o.posId = vec4f(in.wp, -2.0);
  o.normMir = vec4f(n, mir);
  o.albTag = vec4f(alb, 1.0);
  return o;
}
`;

// ============================================================ 4. PASS 1b: DYNAMIC SUPPORT-MAP SOLIDS -> SAME G-BUFFER + DEPTH32FLOAT
export const SHADER_HYB_SUP_GEOM = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
` + HYB_SUP_MATH + /* wgsl */`

struct V { @builtin(position) clip: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat) pi: u32 };
struct GOut { @location(0) posId: vec4f, @location(1) normMir: vec4f, @location(2) albTag: vec4f, @builtin(frag_depth) depth: f32 };

@vertex fn vsSupProxy(@location(0) local: vec3f, @builtin(instance_index) k: u32) -> V {
  let pi = u32(u.view_n.w) + k; // skip invisible static column colliders!
  let P = parts[pi];
  let loc = local * (P.a.x * 1.05);
  let wp = P.m0.xyz * loc.x + P.m1.xyz * loc.y + P.m2.xyz * loc.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  var o: V; o.p = wp; o.clip = u.vp * vec4f(wp, 1.); o.pi = pi; return o;
}

@fragment fn fsSupGeom(v: V) -> GOut {
  var o: GOut;
  let ro = u.camPos_expo.xyz;
  let rd = normalize(v.p - ro);
  let pi = i32(v.pi);
  let h = partHit(pi, ro, rd);
  if (!h.ok || h.t <= 1e-3) { discard; return o; }
  let p = ro + h.t * rd;
  let z = dot(p - ro, u.camFwd_soft.xyz);
  if (z <= 0.08) { discard; return o; }
  o.depth = (z * u.misc.z + u.misc.w) / z;
  let M = mats[pi];
  o.posId = vec4f(p, f32(pi));
  o.normMir = vec4f(h.n, M.emit_mir.w);
  o.albTag = vec4f(select(M.alb_r.rgb, M.emit_mir.rgb, M.emit_mir.w < -0.5), 0.0);
  return o;
}
`;

// ============================================================ 5. COARSE 8³ GLOWING SUPPORT-MAP LANTERN SUPER-GRID
export const SHADER_HYB_COARSE_EMIT = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> mats: array<Mat>;
@group(0) @binding(3) var<storage, read_write> coarseAcc: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> coarseOut: CoarseLightsU;

const E_FP = 256.0;
@compute @workgroup_size(64)
fn csCoarseAcc(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < u32(u.view_n.w) || i >= u32(u.view_n.z)) { return; }
  let M = mats[i];
  if (M.emit_mir.w >= -0.5) { return; }
  let P = parts[i];
  let p = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let G = i32(u.misc.x);
  let c = clamp(vec3i(floor((p - u.dynGrid.xyz) / u.dynGrid.w)), vec3i(0), vec3i(G - 1));
  let sc = max(1, G / 8);
  let cc = clamp(c / sc, vec3i(0), vec3i(7));
  let bi = u32((cc.z * 8 + cc.y) * 8 + cc.x) * 8u;
  let r2 = P.a.x * P.a.x;
  let flux = M.emit_mir.rgb * r2;
  let fw = flux.r + flux.g + flux.b;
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

@compute @workgroup_size(1)
fn csCoarsePack() {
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
    coarseOut.items[cnt] = CoarseLight(vec4f(px, py, pz, 0.4), vec4f(fr, fg, fb, f32(cx | (cz << 4u) | (cy << 8u))));
    cnt++;
  }
  coarseOut.hdr = vec4u(cnt, max(1u, u32(u.misc.x) / 8u), 0u, 0u);
}
`;

// ============================================================ 6. WAVE-PACKET LIVE MULTI-BOUNCE GI (SUN + GLOWING SUPPORT-MAP ORBS!)
export const SHADER_HYB_GI = (S) => HYB_COMMON(S) + /* wgsl */`
struct GiU {
  info: vec4f,        // x: NK, y: frameIdx, z: discR2, w: skyBright
  cfg: vec4f,         // x: blendAlpha, y: injectDynamicOrbs (>0.5), z: shadowOn, w: multiBounce (>0.5)
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  gridMin: vec4f,
  gridInv: vec4f,
  gridDim: vec4f,
};
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<uniform> coarseU: CoarseLightsU;
@group(0) @binding(7) var<storage, read_write> giDirect: array<vec4f>;
` + HYB_WAVE_DDA + /* wgsl */`

fn sunShGi(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.z < 0.5) { return 1.0; }
  let rel = (p + n * 0.08) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

@compute @workgroup_size(64)
fn csGiDirect(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let p = s.p_r.xyz; let n = s.n_ds.xyz;
  var ndlSun = dot(n, gu.sunDir_int.xyz);
  if (s.n_ds.w > 0.5) { ndlSun = abs(ndlSun); }
  let sunLit = max(ndlSun, 0.0) * sunShGi(p, select(n, -n, dot(n, gu.sunDir_int.xyz) < 0.));
  var irrad = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);

  // Inject live glowing support-map bodies directly into Sponza's wave-packet GI!
  if (gu.cfg.y > 0.5) {
    let cntC = coarseU.hdr.x;
    let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
    for (var ci = 0u; ci < cntC; ci++) {
      let cl = coarseU.items[ci];
      let v = cl.pos_r.xyz - p;
      let d2 = dot(v, v);
      if (d2 > 144.0) { continue; }
      let d = sqrt(max(d2, 0.16));
      let L = v / d;
      let ndl = max(dot(n, L), 0.0);
      if (ndl <= 0.0) { continue; }
      var vis = 1.0;
      if (d > 1.2) {
        let wh = traceWaveGrid(p + n * 0.22, L, max(d - 0.5, 0.1), i32(i), gMin, gInv, gDim, gu.info.z * 0.72);
        if (wh.id >= 0) { vis = 0.08; }
      }
      irrad += cl.flux_box.rgb * (ndl * vis * 3.8 / (0.85 + d2));
    }
  }
  giDirect[i] = vec4f(s.alb_p.rgb * irrad, 1.0);
}
`;

export const SHADER_HYB_GI_BOUNCE = (S) => HYB_COMMON(S) + /* wgsl */`
struct GiU {
  info: vec4f, cfg: vec4f,
  sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giDirect: array<vec4f>;
@group(0) @binding(5) var<storage, read> giRadIn: array<vec4f>;
@group(0) @binding(6) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giRadOut: array<vec4f>;
` + HYB_WAVE_DDA + /* wgsl */`

var<workgroup> shSum: array<vec3f, 32>;
fn giHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(32)
fn csGiBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x; let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let kp = s.p_r.xyz; let kn = s.n_ds.xyz;
  let upRef = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(kn.x) > 0.9);
  let ex = normalize(cross(kn, upRef)); let ey = cross(kn, ex);
  let frame = u32(gu.info.y);
  let h0 = giHash(i * 1973u + frame * 9277u + r * 26699u);
  let h1 = giHash(i * 7919u + frame * 3571u + r * 104729u);
  let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
  let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
  let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sqrt(u1) + kn * sqrt(max(1.0 - u1, 0.0)));

  let wh = traceWaveGrid(kp + kn * 0.22, dir, 22.0, i32(i), gu.gridMin.xyz, gu.gridInv.xyz, vec3i(gu.gridDim.xyz), gu.info.z);
  var contrib = vec3f(0.);
  if (wh.id == -1i) {
    contrib = skyCol(dir) * gu.info.w;
  } else if (!wh.back) {
    contrib = select(giDirect[u32(wh.id)].rgb, giRadIn[u32(wh.id)].rgb, gu.cfg.w > 0.5);
  }
  shSum[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSum[r] += shSum[r + 16u]; }
  workgroupBarrier();
  if (r < 8u) { shSum[r] += shSum[r + 8u]; }
  workgroupBarrier();
  if (r < 4u) { shSum[r] += shSum[r + 4u]; }
  workgroupBarrier();
  if (r < 2u) { shSum[r] += shSum[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    let sampleIrr = (shSum[0] + shSum[1]) * (1.0 / 32.0);
    let irrad = mix(giIrradPrev[i].rgb, sampleIrr, gu.cfg.x);
    giIrradOut[i] = vec4f(irrad, 1.0);
    let bAlb = min(s.alb_p.rgb * 1.42, vec3f(0.94));
    giRadOut[i] = vec4f(giDirect[i].rgb + bAlb * irrad, 1.0);
  }
}
`;

// ============================================================ 7. PASS 4: DIRECT SUN + TRI SHADOWS + EXACT SUPPORT-MAP SOFT SHADOWS + LIVE WAVE-PACKET GI GATHER (7 storage buffers!)
export const SHADER_HYB_DIRECT_GI = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlb: texture_2d<f32>;
@group(0) @binding(7) var shadowTex: texture_depth_2d;
@group(0) @binding(8) var shadowSmp: sampler_comparison;
@group(0) @binding(9) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(10) var<storage, read> shList: array<u32>;
@group(0) @binding(11) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(12) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(14) var<storage, read> giIrrad: array<vec4f>;
` + HYB_SUP_MATH + /* wgsl */`

fn sampleTriShadow(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if ((u32(u.shFwd.w) & 32u) == 0u) { return 1.0; }
  let rel = (p + n * 0.04) - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(u.shUp.w, 512.0);
  let zRef = clamp(sz - u.sunCol_bias.w, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 1.8 * invRes;
  let offs = array<vec2f, 8>(
    vec2f(-0.707, -0.707), vec2f(0.707, -0.707), vec2f(-0.707, 0.707), vec2f(0.707, 0.707),
    vec2f(-0.35, 0.0), vec2f(0.35, 0.0), vec2f(0.0, -0.35), vec2f(0.0, 0.35)
  );
  var sum = textureSampleCompareLevel(shadowTex, shadowSmp, uv, zRef);
  for (var i = 0; i < 8; i++) {
    let o = offs[i];
    let rot = vec2f(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * rad;
    sum += textureSampleCompareLevel(shadowTex, shadowSmp, uv + rot, zRef);
  }
  return sum * (1.0 / 9.0);
}

// Exact analytical soft area shadow from all dynamic colliding/morphing support-map solids!
fn sampleSupSoftShadow(p: vec3f, l: vec3f, own: i32) -> f32 {
  if ((u32(u.shFwd.w) & 4u) == 0u || u.supShInfo.w < 0.5) { return 1.0; }
  let amp = u.camFwd_soft.w;
  let G = i32(u.supShInfo.z);
  let tx = clamp(i32(floor((dot(p, u.supShU.xyz) - u.supShU.w) * u.supShInfo.x)), 0, G - 1);
  let ty = clamp(i32(floor((dot(p, u.supShV.xyz) - u.supShV.w) * u.supShInfo.y)), 0, G - 1);
  let cell = shGrid[u32(ty * G + tx)];
  let end = cell.x + cell.y;
  let pz = dot(p, l);
  let nSt = i32(u.view_n.w);
  var vis = 1.0;
  for (var k = cell.x; k < end; k++) {
    let packed = shList[k];
    let pi = i32(packed & 0xffffffu);
    if (pi < nSt || pi == own) { continue; } // skip invisible static column colliders (triangles cast column shadows!)
    let zMax = u.supShZ.x + f32((packed >> 24u) & 255u) * (u.supShZ.z - u.supShZ.x) / 255.;
    if (zMax < pz) { continue; }
    let P = parts[pi];
    let oc = p - vec3f(P.m0.w, P.m1.w, P.m2.w);
    let b = dot(oc, l); let rb = P.a.x;
    if (-b + rb <= 0.) { continue; }
    let rTot = rb + amp * max(-b + rb, 0.);
    let perp2 = max(dot(oc, oc) - b * b, 0.);
    if (perp2 >= rTot * rTot) { continue; }
    vis = min(vis, shadowPartVis(pi, P, oc, b, perp2, l, amp));
    if (vis <= 0.02) { return 0.0; }
  }
  return vis;
}

// Smooth normal- & plane-aware wave-packet GI gather directly onto every G-Buffer pixel!
fn gatherWaveGi(wp: vec3f, wn: vec3f) -> vec3f {
  let gMin = u.giMin.xyz; let gInv = u.giInv.xyz; let gDim = vec3i(u.giDim.xyz);
  let c0 = clamp(vec3i(floor((wp - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), gDim - vec3i(1));
  var sum = vec3f(0.); var ws = 0.0;
  var sumL = vec3f(0.); var wsL = 0.0;
  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * gDim.y + cy) * gDim.x;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cell = giCells[u32(row + cx)];
        let end = cell.x + cell.y;
        for (var q = cell.x; q < end; q++) {
          let j = giCellIdx[q];
          let s = surfels[j];
          let d = s.p_r.xyz - wp;
          let d2 = dot(d, d);
          if (d2 > 3.6) { continue; }
          let nd = max(dot(wn, s.n_ds.xyz), 0.0);
          let wD = exp(-d2 * 0.72);
          let gV = giIrrad[j].rgb;
          if (nd > 0.15) {
            let pD = abs(dot(d, wn));
            let w = wD * exp(-pD * pD * 5.0) * nd * nd * nd;
            sum += w * gV; ws += w;
          }
          let wl = wD * (0.1 + nd);
          sumL += wl * gV; wsL += wl;
        }
      }
    }
  }
  return select(sumL / max(wsL, 1e-5), sum / max(ws, 1e-5), ws > 1e-4) * u.giMin.w;
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsDirectGi(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlb, xy, 0);
  let viewMode = i32(u.giDim.w + 0.5);
  let flags = u32(u.shFwd.w);

  if (gp.w < -0.5 && gp.w > -1.5) {
    // Sky pixel
    if (viewMode == 3) { return vec4f(0.02, 0.03, 0.05, 1.); }
    if (viewMode == 4) { return vec4f(0.08, 0.12, 0.20, 1.); }
    return vec4f(skyCol(camRay(frag.xy, u)) * 1.15, 1.);
  }

  let p = gp.xyz;
  let pi = i32(gp.w + select(-0.5, 0.5, gp.w >= 0.));
  let n = normalize(gn.xyz);
  let mir = gn.w;
  let alb = ga.rgb;
  let isTri = ga.w > 0.5;
  let rd = normalize(p - u.camPos_expo.xyz);

  // Layer ownership debug view (Blue=Triangles + Wave GI, Gold=Support-Map Solids, Cyan=Glowing Lanterns)
  if (viewMode == 4) {
    let ndl = 0.35 + 0.65 * max(dot(n, u.sunDir_int.xyz), 0.);
    if (isTri) {
      let giVis = gatherWaveGi(p, n);
      let giHeat = clamp((giVis.r + giVis.g + giVis.b) * 0.25, 0., 1.);
      return vec4f(mix(vec3f(0.16, 0.34, 0.72), vec3f(0.12, 0.85, 0.72), giHeat) * ndl, 1.);
    }
    if (mir < -0.5) { return vec4f(alb * 0.75, 1.); }
    if (mir > 0.45) { return vec4f(vec3f(0.95, 0.88, 0.98) * ndl, 1.); }
    return vec4f(vec3f(0.95, 0.62, 0.14) * ndl, 1.);
  }

  if (mir < -0.5) {
    let ndv = max(dot(n, -rd), 0.);
    return vec4f(alb * (0.58 + 0.52 * ndv), 1.);
  }

  let giOn = ((flags & 1u) != 0u) && (viewMode != 2);
  let giCol = select(vec3f(0.025, 0.028, 0.035), gatherWaveGi(p, n), giOn);

  if (viewMode == 3) {
    return vec4f(giCol * (0.45 + 0.55 * alb), 1.);
  }

  let L = u.sunDir_int.xyz;
  let ndl = max(dot(n, L), 0.0);
  var sunVis = 1.0;
  if (ndl > 0.0) {
    sunVis = sampleTriShadow(p, n, frag.xy);
    if (sunVis > 0.02) {
      sunVis *= sampleSupSoftShadow(p + n * 0.015, L, select(pi, -1, isTri));
    }
  }
  let mClamp = clamp(mir, 0., 1.);
  let diffW = 1. - 0.88 * mClamp;
  let specPow = mix(32., 160., mClamp);
  let specK = mix(0.12, 1.0, mClamp);
  let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK * ndl * sunVis;
  let lit = alb * diffW * (u.sunCol_bias.rgb * (u.sunDir_int.w * ndl * sunVis) + giCol) + u.sunCol_bias.rgb * spec;
  return vec4f(lit, 1.);
}
`;

// ============================================================ 8. PASS 5: GLOWING SUPPORT-MAP LIGHTS + CROSS-REP 2-BOUNCE REFLECTIONS (8 storage buffers!)
export const SHADER_HYB_EMIT_REFL = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlb: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(11) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(12) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(13) var<storage, read> giRad: array<vec4f>;
@group(0) @binding(14) var<uniform> coarseU: CoarseLightsU;
` + HYB_SUP_MATH + HYB_WAVE_DDA + /* wgsl */`

struct DynHit { id: i32, t: f32, n: vec3f };
fn traceDynGrid(ro: vec3f, rd: vec3f, maxT: f32, skipId: i32) -> DynHit {
  let G = i32(u.misc.x);
  let cs = u.dynGrid.w;
  let gMin = u.dynGrid.xyz;
  let gMax = gMin + vec3f(f32(G) * cs);
  let invD = vec3f(
    select(1. / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1. / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1. / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v); let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.));
  let tExit = min(min(thi.x, thi.y), min(thi.z, maxT));
  var bestT = tExit; var bestId = -1; var bestN = vec3f(0., 1., 0.);
  if (tEnter >= tExit) { return DynHit(-1, maxT, bestN); }

  let pS = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pS - gMin) / cs)), vec3i(0), vec3i(G - 1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let nextB = gMin + (vec3f(cell) + vec3f(select(0., 1., rd.x >= 0.), select(0., 1., rd.y >= 0.), select(0., 1., rd.z >= 0.))) * cs;
  var tNext = (nextB - ro) * invD;
  let tDelta = abs(vec3f(cs) * invD);

  for (var s = 0; s < 28; s++) {
    let gc = gridCells[u32((cell.z * G + cell.y) * G + cell.x)];
    let end = gc.x + gc.y;
    for (var k = gc.x; k < end; k++) {
      let j = i32(gridIdx[k]);
      if (j == skipId) { continue; }
      let P = parts[j];
      let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
      let rb = P.a.x;
      let oc = ro - c; let b = dot(oc, rd);
      if (b > rb || dot(oc, oc) - b * b > rb * rb) { continue; }
      if (max(0., -b - rb) >= bestT) { continue; }
      let h = partHit(j, ro, rd);
      if (h.ok && h.t > 1e-3 && h.t < bestT) { bestT = h.t; bestId = j; bestN = h.n; }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestId >= 0 && bestT <= tStep + cs * 0.5) { break; }
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
    else { cell.z += gStep.z; tNext.z += tDelta.z; }
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= G || cell.y >= G || cell.z >= G) { break; }
  }
  return DynHit(bestId, bestT, bestN);
}

fn evalGlowAt(p: vec3f, n: vec3f, rd: vec3f, own: i32, doNear: bool) -> vec3f {
  let G = i32(u.misc.x);
  let c0 = clamp(vec3i(floor((p - u.dynGrid.xyz) / u.dynGrid.w)), vec3i(0), vec3i(G - 1));
  let sc = max(1, i32(coarseU.hdr.y));
  let myC = clamp(c0 / sc, vec3i(0), vec3i(7));
  var irrad = vec3f(0.);
  let gMin = u.giMin.xyz; let gInv = u.giInv.xyz; let gDim = vec3i(u.giDim.xyz);

  // Far 8³ glowing clusters
  let cntC = coarseU.hdr.x;
  for (var ci = 0u; ci < cntC; ci++) {
    let cl = coarseU.items[ci];
    let pk = u32(cl.flux_box.w + 0.5);
    let cx = i32(pk & 15u); let cz = i32((pk >> 4u) & 15u); let cy = i32((pk >> 8u) & 15u);
    if (doNear && abs(cx - myC.x) <= 1 && abs(cy - myC.y) <= 1 && abs(cz - myC.z) <= 1) { continue; }
    let v = cl.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 > 144.0) { continue; }
    let d = sqrt(max(d2, 0.25));
    let L = v / d;
    let ndl = max(dot(n, L), 0.);
    if (ndl <= 0.) { continue; }
    var vis = 1.0;
    if (doNear && d > 1.8) {
      let wh = traceWaveGrid(p + n * 0.16, L, max(d - 0.5, 0.1), -1i, gMin, gInv, gDim, u.giInv.w * 0.7);
      if (wh.id >= 0) { vis = 0.08; }
    }
    irrad += cl.flux_box.rgb * (ndl * vis * 2.4 / (d2 + 1.2));
  }

  // Exact near glowing bodies in 3x3x3 fine cells of 32³ dynamic grid
  if (doNear) {
    let lo = max(c0 - vec3i(2), vec3i(0));
    let hi = min(c0 + vec3i(2), vec3i(G - 1));
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let gc = gridCells[u32((cz * G + cy) * G + cx)];
          let end = gc.x + gc.y;
          for (var k = gc.x; k < end; k++) {
            let j = i32(gridIdx[k]);
            if (j == own) { continue; }
            let Mj = mats[j];
            if (Mj.emit_mir.w >= -0.5) { continue; }
            let Pj = parts[j];
            let v = vec3f(Pj.m0.w, Pj.m1.w, Pj.m2.w) - p;
            let d2 = dot(v, v);
            if (d2 < 1e-4) { continue; }
            let d = sqrt(d2); let L = v / d;
            let ndl = max(dot(n, L), 0.);
            if (ndl <= 0.) { continue; }
            let att = (Pj.a.x * Pj.a.x) / (d2 + 0.25) * 3.2;
            irrad += Mj.emit_mir.rgb * (ndl * att);
          }
        }
      }
    }
  }
  return irrad;
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsEmitRefl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let viewMode = i32(u.giDim.w + 0.5);
  if (viewMode == 2 || viewMode == 3 || viewMode == 4) { return vec4f(0.); }
  let flags = u32(u.shFwd.w);
  let doEmit = (flags & 8u) != 0u;
  let doRefl = (flags & 16u) != 0u;
  let supOn  = (flags & 2u) != 0u;

  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -0.5 && gp.w > -1.5) { return vec4f(0.); }
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlb, xy, 0);
  let mir = gn.w;
  if (mir < -0.5) { return vec4f(0.); }

  let p = gp.xyz;
  let pi = i32(gp.w + select(-0.5, 0.5, gp.w >= 0.));
  let isTri = ga.w > 0.5;
  let n = normalize(gn.xyz);
  let rd = normalize(p - u.camPos_expo.xyz);
  let mClamp = clamp(mir, 0., 1.);
  var outCol = vec3f(0.);

  // 1. Live direct lighting from dynamic glowing support-map orbs onto Sponza triangles & solids
  if (doEmit && supOn) {
    let irr = evalGlowAt(p, n, rd, select(pi, -1, isTri), true);
    outCol += ga.rgb * (1. - 0.85 * mClamp) * irr;
  }

  // 2. Cross-representation 2-bounce reflections (Chrome Support-Map Solids + Glossy Sponza Marble Floor!)
  if (doRefl && mir > 0.12) {
    var rOrig = p + n * 0.025;
    var rDir = reflect(rd, n);
    var skipId = select(pi, -1, isTri);
    let fres = select(
      mir * (0.28 + 0.72 * pow(1. - max(dot(-rd, n), 0.), 4.)),
      mix(0.65, 0.96, mir) + (1. - mix(0.65, 0.96, mir)) * pow(1. - max(dot(-rd, n), 0.), 5.),
      mir > 0.45
    );
    var thru = select(vec3f(fres), ga.rgb * fres, mir > 0.45);
    let gMin = u.giMin.xyz; let gInv = u.giInv.xyz; let gDim = vec3i(u.giDim.xyz);
    let maxB = select(1, 2, mir > 0.45);

    for (var b = 0; b < 2; b++) {
      if (b >= maxB) { break; }
      // Trace BOTH dynamic support-map grid AND Sponza wave-packet surfel grid!
      let wh = traceWaveGrid(rOrig, rDir, 28.0, -1i, gMin, gInv, gDim, u.giInv.w * 1.15);
      let tLim = select(28.0, wh.t, wh.id >= 0);
      var dh = DynHit(-1, tLim, vec3f(0., 1., 0.));
      if (supOn) { dh = traceDynGrid(rOrig, rDir, tLim, skipId); }

      if (dh.id >= 0) {
        let Mh = mats[dh.id];
        let pHit = rOrig + rDir * dh.t;
        if (Mh.emit_mir.w < -0.5) {
          outCol += thru * Mh.emit_mir.rgb * 1.15;
          break;
        }
        if (Mh.emit_mir.w > 0.45 && b + 1 < maxB) {
          thru *= Mh.alb_r.rgb * 0.85;
          rOrig = pHit + dh.n * 0.02;
          rDir = reflect(rDir, dh.n);
          skipId = dh.id;
          continue;
        }
        let ndl = max(dot(dh.n, u.sunDir_int.xyz), 0.);
        let amb = vec3f(0.22, 0.24, 0.28);
        let em = evalGlowAt(pHit, dh.n, rDir, dh.id, false);
        outCol += thru * Mh.alb_r.rgb * (u.sunCol_bias.rgb * (u.sunDir_int.w * 0.55 * ndl) + amb + em);
        break;
      } else if (wh.id >= 0 && !wh.back) {
        // Reflected Sponza architecture lit by live multi-bounce wave-packet GI!
        outCol += thru * giRad[u32(wh.id)].rgb * 1.15;
        break;
      } else if (wh.id < 0) {
        outCol += thru * skyCol(rDir) * 1.1;
        break;
      } else {
        break;
      }
    }
  }
  return vec4f(outCol, 1.);
}
`;

// ============================================================ 9. PASS 6: COMPOSITE + ACES FILMIC TONEMAP
export const SHADER_HYB_COMP = /* wgsl */`
struct CompU { expo: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var tDirGi: texture_2d<f32>;
@group(0) @binding(1) var tEmRef: texture_2d<f32>;
@group(0) @binding(2) var<uniform> cu: CompU;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
fn aces(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}
@fragment fn fsComp(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let c = (textureLoad(tDirGi, xy, 0).rgb + textureLoad(tEmRef, xy, 0).rgb) * cu.expo;
  let d = fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(aces(c) + d / 255., 1.);
}
`;


// ============================================================ 10. REAL-BUFFER DEBUG VIEWS (Zero cost on default path!)
// Modes: 5=depth (real gbDepth), 6=shadowmap (real 2048² shadowTex), 7=normals (real gbNorm),
//        8=ids (real gbPos.w), 9=shadowtiles (real 128² shGrid), 10=grid (real 32³ gridCells), 11=surfels bg (32x16x24 grid edges)
export const SHADER_HYB_DEBUG = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbDepth: texture_depth_2d;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(6) var<storage, read> gridCells: array<vec2u>;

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
  let h = fract(f32(id) * 0.61803398875 + 0.13);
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
  let mode = i32(u.giDim.w + 0.5);
  let W = u.view_n.x; let H = u.view_n.y;

  // 5: Linear Depth (reads real hardware gbDepth!)
  if (mode == 5) {
    let d = textureLoad(gbDepth, xy, 0);
    if (d >= 0.99999) { return vec4f(0.02, 0.025, 0.04, 1.); }
    let z = -u.misc.w / max(u.misc.z - d, 1e-6);
    let lin = clamp(1.0 - (z - 0.25) / 22.0, 0., 1.);
    let g = pow(lin, 1.35);
    return vec4f(vec3f(g), 1.);
  }

  // 6: Sun Shadow Map (reads real 2048² shadowTex!)
  if (mode == 6) {
    let side = min(W, H) * 0.94;
    let ox = (W - side) * 0.5; let oy = (H - side) * 0.5;
    let uv = (frag.xy - vec2f(ox, oy)) / side;
    if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) { return vec4f(0.04, 0.05, 0.07, 1.); }
    let dims = vec2f(textureDimensions(shadowTex));
    let tc = clamp(vec2i(floor(uv * dims)), vec2i(0), vec2i(dims) - vec2i(1));
    let d = textureLoad(shadowTex, tc, 0);
    if (d >= 0.9999) { return vec4f(0.05, 0.07, 0.11, 1.); }
    let v = clamp(1.0 - (d - 0.18) / 0.62, 0., 1.);
    let border = min(min(uv.x, 1. - uv.x), min(uv.y, 1. - uv.y)) < 0.002;
    return vec4f(select(vec3f(v * 0.96, v * 0.92, v * 0.82), vec3f(0.55, 0.72, 0.85), border), 1.);
  }

  // 7: World Normals (reads real gbNorm!)
  if (mode == 7) {
    let gp = textureLoad(gbPos, xy, 0);
    if (gp.w < -0.5 && gp.w > -1.5) { return vec4f(0.02, 0.025, 0.04, 1.); }
    let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
    return vec4f(n * 0.5 + 0.5, 1.);
  }

  // 8: Body ID buffer (reads real gbPos.w!)
  if (mode == 8) {
    let gp = textureLoad(gbPos, xy, 0);
    if (gp.w < -0.5 && gp.w > -1.5) { return vec4f(0.02, 0.025, 0.04, 1.); }
    if (gp.w < -1.5) {
      let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
      let shade = 0.08 + 0.10 * max(dot(n, u.sunDir_int.xyz), 0.);
      return vec4f(vec3f(shade * 0.85, shade * 0.95, shade * 1.15), 1.);
    }
    let id = u32(gp.w + 0.5);
    let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
    let ndl = 0.55 + 0.45 * max(dot(n, u.sunDir_int.xyz), 0.);
    return vec4f(hashIdCol(id) * ndl, 1.);
  }

  // 9: 128² Shadow Tile Counts (reads real shGrid!)
  if (mode == 9) {
    let side = min(W, H) * 0.94;
    let ox = (W - side) * 0.5; let oy = (H - side) * 0.5;
    let uv = (frag.xy - vec2f(ox, oy)) / side;
    if (uv.x < 0. || uv.x > 1. || uv.y < 0. || uv.y > 1.) { return vec4f(0.04, 0.05, 0.07, 1.); }
    let G = max(i32(u.supShInfo.z + 0.5), 1);
    let tx = clamp(i32(floor(uv.x * f32(G))), 0, G - 1);
    let ty = clamp(i32(floor(uv.y * f32(G))), 0, G - 1);
    let cnt = f32(shGrid[u32(ty * G + tx)].y);
    let fuv = fract(uv * f32(G));
    let line = min(fuv.x, fuv.y) < 0.06;
    var c = select(heatCol(log2(cnt + 1.0) / 4.5), vec3f(0.03, 0.04, 0.08), cnt < 0.5);
    if (line) { c *= 0.72; }
    return vec4f(c, 1.);
  }

  // 10: 32³ Neighbour Grid Occupancy (reads real gridCells in 3D camera DDA!)
  if (mode == 10) {
    let gp = textureLoad(gbPos, xy, 0);
    let dBuf = textureLoad(gbDepth, xy, 0);
    let ro = u.camPos_expo.xyz;
    let rd = camRay(frag.xy, u);
    var bg = vec3f(0.02, 0.025, 0.04);
    var tMax = 40.0;
    if (dBuf < 0.99999) {
      let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
      bg = vec3f(0.07, 0.085, 0.11) * (0.45 + 0.55 * max(dot(n, u.sunDir_int.xyz), 0.));
      tMax = length(gp.xyz - ro) + 0.35;
    }
    let G = i32(u.misc.x);
    let cs = u.dynGrid.w;
    let gMin = u.dynGrid.xyz;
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
      for (var s = 0; s < 48; s++) {
        let cnt = f32(gridCells[u32((cell.z * G + cell.y) * G + cell.x)].y);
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

  // 11: Surfels background — faint 32x16x24 GI grid cell edges projected onto Sponza geometry!
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -0.5 && gp.w > -1.5) { return vec4f(0.03, 0.04, 0.07, 1.); }
  let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
  let base = vec3f(0.08, 0.09, 0.11) * (0.45 + 0.55 * max(dot(n, u.sunDir_int.xyz), 0.));
  let gc = fract((gp.xyz - u.giMin.xyz) * u.giInv.xyz);
  let dEdge = min(min(min(gc.x, 1.-gc.x), min(gc.y, 1.-gc.y)), min(gc.z, 1.-gc.z));
  let line = 1.0 - smoothstep(0.0, 0.032, dEdge);
  return vec4f(mix(base, vec3f(0.30, 0.46, 0.60), line * 0.72), 1.);
}
`;

// 11b: Hardware-rasterized 6,533 GI surfels as dots coloured by their REAL live held radiance (giRadA)!
export const SHADER_HYB_SURFEL_DOTS = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giRad: array<vec4f>;

struct SOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) col: vec3f,
};

@vertex fn vsSurfel(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> SOut {
  var o: SOut;
  let s = surfels[iid];
  let rad = giRad[iid].rgb;
  let corners = array<vec2f, 6>(vec2f(-1.,-1.), vec2f(1.,-1.), vec2f(1.,1.), vec2f(-1.,-1.), vec2f(1.,1.), vec2f(-1.,1.));
  let c = corners[vid];
  let r = 0.092; // Crisp visible dot radius in world meters at 1280x800
  // Lift 4cm along normal toward viewer so dots sit cleanly in front of triangle walls in depth32float
  let wp = s.p_r.xyz + s.n_ds.xyz * 0.04 + (u.camRight_tx.xyz * c.x + u.camUp_ty.xyz * c.y) * r;
  o.pos = u.vp * vec4f(wp, 1.);
  o.local = c;
  o.col = rad;
  return o;
}

@fragment fn fsSurfel(in: SOut) -> @location(0) vec4f {
  let d2 = dot(in.local, in.local);
  if (d2 > 1.0) { discard; }
  let rim = smoothstep(0.68, 0.94, d2);
  let lifted = max(in.col * 2.8 + vec3f(0.06, 0.075, 0.10), vec3f(0.08, 0.10, 0.13));
  let mapped = aces(lifted);
  return vec4f(mix(mapped, vec3f(0.86, 0.91, 0.98), rim * 0.45), 1.);
}
`;

// 12: Split composite — Left half = Triangles Direct Only, Right half = Main Mode, crisp 2px white divider
export const SHADER_HYB_SPLIT = (S) => HYB_COMMON(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: HybU;
@group(0) @binding(1) var tDirGi: texture_2d<f32>;
@group(0) @binding(2) var tEmRef: texture_2d<f32>;
@group(0) @binding(3) var gbPos: texture_2d<f32>;
@group(0) @binding(4) var gbNorm: texture_2d<f32>;
@group(0) @binding(5) var gbAlb: texture_2d<f32>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn triShSplit(p: vec3f, n: vec3f) -> f32 {
  let rel = (p + n * 0.04) - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - u.sunCol_bias.w, 0.0, 1.0));
}

@fragment fn fsSplit(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let mid = u.view_n.x * 0.5;
  if (abs(frag.x - mid) <= 1.0) { return vec4f(0.95, 0.96, 0.98, 1.); }
  if (frag.x < mid) {
    let gp = textureLoad(gbPos, xy, 0);
    if (gp.w < -0.5 && gp.w > -1.5) {
      return vec4f(aces(skyCol(camRay(frag.xy, u)) * 1.15 * 1.08), 1.);
    }
    let p = gp.xyz; let n = normalize(textureLoad(gbNorm, xy, 0).xyz);
    let alb = textureLoad(gbAlb, xy, 0).rgb;
    let ndl = max(dot(n, u.sunDir_int.xyz), 0.0);
    let vis = select(0.0, triShSplit(p, n), ndl > 0.0);
    let lit = alb * (u.sunCol_bias.rgb * (u.sunDir_int.w * ndl * vis) + vec3f(0.025, 0.028, 0.035));
    return vec4f(aces(lit * 1.08), 1.);
  }
  let c = (textureLoad(tDirGi, xy, 0).rgb + textureLoad(tEmRef, xy, 0).rgb) * 1.08;
  return vec4f(aces(c), 1.);
}
`;

// ============================================================ 11. SLOW 512-RAY GI ACCURACY REFERENCE (256 sampled surfels, 256/256 half-split noise floor!)
export const SHADER_HYB_GI_REF = (S) => HYB_COMMON(S) + /* wgsl */`
struct RefU {
  info: vec4f,     // x: NK, y: nSamples (256), z: discR2, w: skyBright
  gridMin: vec4f,
  gridInv: vec4f,
  gridDim: vec4f,
};
@group(0) @binding(0) var<uniform> ru: RefU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giRadIn: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> refOut: array<vec4f>; // [2*s] = 512-ray full, [2*s+1] = 256-ray halfA
` + HYB_WAVE_DDA + /* wgsl */`

var<workgroup> shA: array<vec3f, 64>;
var<workgroup> shB: array<vec3f, 64>;
fn refHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(64)
fn csGiRef(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let si = wid.x;
  let nS = u32(ru.info.y);
  if (si >= nS) { return; }
  let NK = u32(ru.info.x);
  let i = (si * NK) / nS;
  let s = surfels[i];
  let kp = s.p_r.xyz; let kn = s.n_ds.xyz;
  let upRef = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(kn.x) > 0.9);
  let ex = normalize(cross(kn, upRef)); let ey = cross(kn, ex);
  let gMin = ru.gridMin.xyz; let gInv = ru.gridInv.xyz; let gDim = vec3i(ru.gridDim.xyz);

  var accA = vec3f(0.); var accB = vec3f(0.);
  for (var k = 0u; k < 8u; k++) {
    let r = lid.x * 8u + k;
    let h0 = refHash(i * 1973u + r * 26699u + 17u);
    let h1 = refHash(i * 7919u + r * 104729u + 31u);
    let u1 = clamp((f32(r) + h0) / 512.0, 0.0005, 0.9995);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sqrt(u1) + kn * sqrt(max(1.0 - u1, 0.0)));
    let wh = traceWaveGrid(kp + kn * 0.22, dir, 22.0, i32(i), gMin, gInv, gDim, ru.info.z);
    var contrib = vec3f(0.);
    if (wh.id == -1i) { contrib = skyCol(dir) * ru.info.w; }
    else if (!wh.back) { contrib = giRadIn[u32(wh.id)].rgb; }
    if ((r & 1u) == 0u) { accA += contrib; } else { accB += contrib; }
  }
  shA[lid.x] = accA; shB[lid.x] = accB;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) {
    if (lid.x < st) { shA[lid.x] += shA[lid.x + st]; shB[lid.x] += shB[lid.x + st]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    refOut[si * 2u + 0u] = vec4f((shA[0] + shB[0]) * (1.0 / 512.0), f32(i));
    refOut[si * 2u + 1u] = vec4f(shA[0] * (1.0 / 256.0), 0.0);
  }
}
`;
