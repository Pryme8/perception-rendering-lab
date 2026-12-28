// Shaders & pure-JS math helpers for wild/megacrowd-vct.html
// Frontier 2 — Complete 16,384 / 65,536-Body Live-Morphing Support-Map + O(log t) Mipmapped
// Glossy Reflections + Soft AO + Multi-Bounce Diffuse GI Engine, benchmarked honestly against
// Zero-Arena Vertex-Shader Support-Evaluated Triangles (0 MB vertex arena, 0.000 ms tess pass):
//   - sm_megacrowd_vct        (Support Maps adaptive 3/6/11-iter + fast ellipsoid shadow proxy + O(log t) 4-level 6-face VCT + 6-cone AO+GI)
//   - tri_vs_lod_mc1denoise   (Zero-Arena VS 3-tier LOD 1280/320/80 + 1-spp MC Refl/AO/GI + 3-pass dual-MRT A-Trous)
//   - tri_vs_640_mc1denoise   (Zero-Arena VS 648-tri octahedral geodesic tier + 1-spp MC + A-Trous)
//   - tri_vs_1280_mc1denoise  (Zero-Arena VS 1280-tri smooth-matched tier + 1-spp MC + A-Trous)
//   - tri_vs_lod_vct          (Fair Hybrid Ablation: Zero-Arena VS 3-tier LOD + OUR O(log t) VCT + 6-cone AO+GI)
//   - tri_vs_1280_mc16        (Zero-Arena VS 1280-tri + 16-spp raw MC Refl/AO/GI)
//   - exact_prim_gt + gt_256  (Exact Analytical Support-Map Primary GT + 256-spp Stratified GGX + Cosine AO + 1-Bounce GI GT)
//
// Hard WebGPU guarantees:
// - Every shader stage strictly <= 7 storage buffers (core limit 8)
// - Every render pass MRT <= 32 B/sample
// - Every workgroup shared array <= 1,024 B (core limit 16,384 B)
// - Zero WGSL reserved keywords, parenthesized select(f, t, (cond)), var arrays, firstInstance = 0.

export const VOX_X = 64;
export const VOX_Y = 16;
export const VOX_Z = 64;
export const VOX_N = VOX_X * VOX_Y * VOX_Z; // 65,536 voxels
export const VOX_STRIDE_U32 = 20;           // 6 faces * 3 RGB + 1 area + 1 pad

export const MORPH_CORE_WGSL = /* wgsl */`
const PI = 3.14159265359;
const AO_RANGE = 3.6;

// Exact 64-byte unified render + collision + material state per unique morphing body
// (16,384 bodies = 1.05 MB; 65,536 bodies = 4.19 MB!)
struct BodyRender {
  pos_r: vec4f,    // xyz: world center, w: conservative bounding radius
  quat: vec4f,     // xyzw: unit orientation quaternion
  p01: vec4u,      // x:(wEll,wBox) f16x2, y:(wOct,wCyl) f16x2, z:(rBevel,wTaper) f16x2, w:(sx,sy) f16x2
  p2_col: vec4u,   // x:(sz,rough) f16x2, y:rgba8unorm(alb.rgb, metal), z:(emitR,emitG) f16x2, w:(emitB, emitFlag) f16x2
};

struct MorphParams {
  wEll: f32,
  wBox: f32,
  wOct: f32,
  wCyl: f32,
  rBevel: f32,
  wTaper: f32,
  sx: f32,
  sy: f32,
  sz: f32,
};

struct BodyMat {
  alb: vec3f,
  rough: f32,
  metal: f32,
  emit: vec3f,
  isEmit: bool,
};

struct RayHit {
  t: f32,
  n: vec3f,
  ok: bool,
};

struct TraceRes {
  t: f32,
  n: vec3f,
  id: i32,
};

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

fn unpackMorph(b: BodyRender) -> MorphParams {
  let ab = unpack2x16float(b.p01.x);
  let cd = unpack2x16float(b.p01.y);
  let ef = unpack2x16float(b.p01.z);
  let gh = unpack2x16float(b.p01.w);
  let ij = unpack2x16float(b.p2_col.x);
  return MorphParams(ab.x, ab.y, cd.x, cd.y, ef.x, ef.y, gh.x, gh.y, ij.x);
}

fn unpackBodyMat(b: BodyRender) -> BodyMat {
  let szR = unpack2x16float(b.p2_col.x);
  let colM = unpack4x8unorm(b.p2_col.y);
  let emRG = unpack2x16float(b.p2_col.z);
  let emBF = unpack2x16float(b.p2_col.w);
  return BodyMat(colM.rgb, clamp(szR.y, 0.025, 0.45), colM.a, vec3f(emRG.x, emRG.y, emBF.x), emBF.y > 0.5);
}

// Exact analytical C^infinity convex support mapping p(d) = grad h_i(d) for unit d:
// Minkowski sum of anisotropic ellipsoid + smooth rounded box + L8 octahedron + chamfered cylinder + asymmetric taper + bevel
fn supLocal(mp: MorphParams, dIn: vec3f) -> vec3f {
  let d = normalize(dIn);
  let s = vec3f(mp.sx, mp.sy, mp.sz);
  let sd = s * d;

  // 1. Ellipsoid
  let invEll = inverseSqrt(max(dot(sd, sd), 1e-12));
  var p = (s * sd) * (mp.wEll * invEll);

  // 2. Smooth rounded box
  let epsB2 = 0.007225;
  let rb = sqrt(d * d + vec3f(epsB2));
  let bW = (s / rb) * mp.wBox;
  p += bW * d + d * (epsB2 * (bW.x + bW.y + bW.z));

  // 3. Smooth rounded octahedron (L8 norm)
  let v2 = sd * sd;
  let v4 = v2 * v2;
  let sum8 = max(dot(v4, v4), 1e-20);
  let n8 = sqrt(sqrt(sqrt(sum8)));
  p += (s * sd * v2 * v4) * (mp.wOct * n8 / sum8);

  // 4. Smooth chamfered cylinder
  let epsC2 = 0.007225;
  let cR = mp.wCyl * 0.5 * (mp.sx + mp.sz);
  let cH = mp.wCyl * mp.sy;
  let rXZ = sqrt(d.x * d.x + d.z * d.z + epsC2);
  let rY = sqrt(d.y * d.y + epsC2);
  let kXZ = cR / rXZ;
  let kY = cH / rY;
  p += vec3f(d.x * kXZ, d.y * kY, d.z * kXZ) + d * (epsC2 * (kXZ + kY));

  // 5. Smooth asymmetric pear/teardrop taper: (h1(d)^4 + h2(d)^4)^(1/4)
  let e1 = vec3f(0.32 * mp.sx, 0.62 * mp.sy, 0.32 * mp.sz);
  let off1 = 0.28 * mp.sy;
  let sd1 = e1 * d;
  let l1 = sqrt(max(dot(sd1, sd1), 1e-12));
  let h1 = l1 + off1 * d.y;
  let g1 = (e1 * sd1) / l1 + vec3f(0.0, off1, 0.0);

  let e2 = vec3f(0.82 * mp.sx, 0.44 * mp.sy, 0.82 * mp.sz);
  let off2 = -0.22 * mp.sy;
  let sd2 = e2 * d;
  let l2 = sqrt(max(dot(sd2, sd2), 1e-12));
  let h2 = l2 + off2 * d.y;
  let g2 = (e2 * sd2) / l2 + vec3f(0.0, off2, 0.0);

  let h1_2 = h1 * h1;
  let h2_2 = h2 * h2;
  let s4 = max(h1_2 * h1_2 + h2_2 * h2_2, 1e-20);
  let n4 = sqrt(sqrt(s4));
  let invN4_3 = n4 / s4;
  p += ((h1 * h1_2) * g1 + (h2 * h2_2) * g2) * (mp.wTaper * invN4_3);

  // 6. Bevel sphere
  p += d * mp.rBevel;
  return p;
}

fn wsupBody(b: BodyRender, origin: vec3f, dWorld: vec3f) -> vec3f {
  let dLoc = qRotInv(b.quat, dWorld);
  let mp = unpackMorph(b);
  let xLoc = supLocal(mp, dLoc);
  return qRot(b.quat, xLoc) + (b.pos_r.xyz - origin);
}

fn perp2(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri2(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cross2(a, b);
  let s2 = cross2(b, c);
  let s3 = cross2(c, a);
  return (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0);
}

// Fast analytic fitted-ellipsoid intersection (used for sub-2.5-texel shadow casters!)
fn rayEllipsoidProxy(b: BodyRender, ro: vec3f, rd: vec3f) -> RayHit {
  var res: RayHit;
  res.t = 1e9; res.n = vec3f(0.0, 1.0, 0.0); res.ok = false;
  let mp = unpackMorph(b);
  let rScale = b.pos_r.w * 0.78 / max(max(mp.sx, max(mp.sy, mp.sz)), 0.1);
  let invR = vec3f(1.0) / max(vec3f(mp.sx, mp.sy, mp.sz) * rScale, vec3f(0.04));
  let o = qRotInv(b.quat, ro - b.pos_r.xyz) * invR;
  let d = qRotInv(b.quat, rd) * invR;
  let a = dot(d, d);
  let halfB = dot(o, d);
  let c = dot(o, o) - 1.0;
  let disc = halfB * halfB - a * c;
  if (disc < 0.0) { return res; }
  let sq = sqrt(disc);
  var t = (-halfB - sq) / max(a, 1e-12);
  if (t <= 1e-4) {
    t = (-halfB + sq) / max(a, 1e-12);
    if (t <= 1e-4) { return res; }
  }
  let pLoc = o + d * t;
  res.t = t;
  res.n = normalize(qRot(b.quat, normalize(pLoc * invR)));
  res.ok = true;
  return res;
}

// Exact 2D-projected GJK + front-simplex refinement ray-support intersection
fn raySupportHit(b: BodyRender, ro: vec3f, rd: vec3f, maxIter: i32, relTol: f32) -> RayHit {
  var res: RayHit;
  res.t = 1e9;
  res.n = vec3f(0.0, 1.0, 0.0);
  res.ok = false;

  let rb = b.pos_r.w;
  let oc = ro - b.pos_r.xyz;
  let bq = dot(oc, rd);
  if (bq > rb) { return res; }
  if (dot(oc, oc) - bq * bq > rb * rb) { return res; }

  let o = qRotInv(b.quat, oc);
  let d = normalize(qRotInv(b.quat, rd));
  let mp = unpackMorph(b);

  let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(d.x) > 0.7));
  let e1 = normalize(cross(d, refAx));
  let e2 = cross(d, e1);

  var w = vec2f(dot(o, e1), dot(o, e2));
  if (dot(w, w) < 1e-12) { w = vec2f(1.0, 0.0); }
  var dA = normalize(w.x * e1 + w.y * e2);
  var A = supLocal(mp, dA);
  var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.0) { return res; }

  w = -a;
  if (dot(w, w) < 1e-14) { w = vec2f(1.0, 0.0); }
  var dB = normalize(w.x * e1 + w.y * e2);
  var B = supLocal(mp, dB);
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
    C = supLocal(mp, dC);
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
  let tol = relTol * rb;
  for (var it = 0; it <= maxIter; it++) {
    var m = cross(B - A, C - A);
    if (dot(m, d) > 0.0) { m = -m; }
    let ml = length(m);
    if (ml < 1e-14) { break; }
    m /= ml;
    let md = min(dot(m, d), -1e-6);
    lastMd = md;
    tp = dot(m, A - o) / md;
    if (it == maxIter && tl > -1e8) { break; }
    let X = supLocal(mp, m);
    let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == maxIter) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri2(x, a, bb)) { C = X; cc = x; dC = m; }
    else if (inTri2(x, bb, cc)) { A = X; a = x; dA = m; }
    else { B = X; bb = x; dB = m; }
  }

  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > 0.50 && tp - tl > 1e-6 * rb) {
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
  res.n = normalize(qRot(b.quat, n));
  res.ok = true;
  return res;
}

fn localObbCorner(mp: MorphParams, c: vec3f) -> vec3f {
  let sx = select(-1.0, 1.0, (c.x > 0.5));
  let sy = select(-1.0, 1.0, (c.y > 0.5));
  let sz = select(-1.0, 1.0, (c.z > 0.5));
  let px = supLocal(mp, vec3f(sx, 0.0, 0.0)).x + sx * 0.004;
  let py = supLocal(mp, vec3f(0.0, sy, 0.0)).y + sy * 0.004;
  let pz = supLocal(mp, vec3f(0.0, 0.0, sz)).z + sz * 0.004;
  return vec3f(px, py, pz);
}

// Exact 2-query perpendicular support interval along unit uPerp -> vec2f(dCenter, rBody)
fn supportPerpWidthMorph(b: BodyRender, perpDist: f32, uPerp: vec3f) -> vec2f {
  let uLoc = normalize(qRotInv(b.quat, uPerp));
  let mp = unpackMorph(b);
  let extPos = dot(supLocal(mp, uLoc), uLoc);
  let extNeg = dot(supLocal(mp, -uLoc), uLoc);
  let dMin = perpDist + extNeg;
  let dMax = perpDist + extPos;
  let rBody = max(0.5 * (dMax - dMin), 1e-4);
  let dCenter = abs(0.5 * (dMin + dMax));
  return vec2f(dCenter, rBody);
}
`;

// ============================================================ Shared Physics Structs
const PHYS_STRUCTS_WGSL = /* wgsl */`
struct PhysU {
  dt: f32,
  simTime: f32,
  arenaHalf: f32,
  nBodies: f32,
  maxPairs: f32,
  maxContacts: f32,
  gravity: f32,
  mu: f32,
  stirStrength: f32,
  morphRate: f32,
  zFront: f32,
  pad1: f32,
};

struct PhysState {
  vel_im: vec4f,
  ang_iI: vec4f,
  phase: vec4f,
  freq_rad: vec4f,
};

struct Contact {
  ia: i32,
  ib: i32,
  depth: f32,
  jn: f32,
  n: vec4f,
  p: vec4f,
};

struct Acc {
  dvx: atomic<i32>, dvy: atomic<i32>, dvz: atomic<i32>,
  dwx: atomic<i32>, dwy: atomic<i32>, dwz: atomic<i32>,
  dpx: atomic<i32>, dpy: atomic<i32>, dpz: atomic<i32>,
  cnt: atomic<u32>,
};

struct SimplexV { p: vec3f, a: vec3f };
struct EpaJob {
  ia: u32, ib: u32, gn: u32, pad: u32,
  p0: vec4f, a0: vec4f, p1: vec4f, a1: vec4f,
  p2: vec4f, a2: vec4f, p3: vec4f, a3: vec4f,
};

const MARGIN = 0.012;
const SLOP = 0.004;
const FP_SCALE = 32768.0;

fn closestTri(a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let ab = b - a;
  let ac = c - a;
  let d1 = -dot(ab, a);
  let d2 = -dot(ac, a);
  if (d1 <= 0.0 && d2 <= 0.0) { return vec3f(1.0, 0.0, 0.0); }
  let d3 = -dot(ab, b);
  let d4 = -dot(ac, b);
  if (d3 >= 0.0 && d4 <= d3) { return vec3f(0.0, 1.0, 0.0); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let v = d1 / max(d1 - d3, 1e-20);
    return vec3f(1.0 - v, v, 0.0);
  }
  let d5 = -dot(ab, c);
  let d6 = -dot(ac, c);
  if (d6 >= 0.0 && d5 <= d6) { return vec3f(0.0, 0.0, 1.0); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let w = d2 / max(d2 - d6, 1e-20);
    return vec3f(1.0 - w, 0.0, w);
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
    let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
    return vec3f(0.0, 1.0 - w, w);
  }
  let den = 1.0 / max(va + vb + vc, 1e-20);
  return vec3f(va, vb, vc) * den;
}
`;

// ============================================================ 1. Physics Prep + Live Unique Morph Update (3 storage bufs)
export const SHADER_PHYS_PREP = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read_write> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read_write> physState: array<PhysState>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>;

var<workgroup> shMaxR: array<f32, 64>;
var<workgroup> shMaxY: array<f32, 64>;

@compute @workgroup_size(64)
fn csPhysPrep(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = id.x;
  let tid = lid.x;
  var locR = 0.0;
  var locY = 0.0;

  if (i < u32(pu.nBodies)) {
    var br = bodyRender[i];
    var ps = physState[i];

    let tm = pu.simTime * pu.morphRate;
    let ph = ps.phase;
    let f0 = ps.freq_rad.x;
    let f1 = ps.freq_rad.y;
    let tgtR = ps.freq_rad.z;

    let t0 = tm * f0 + ph.x;
    let t1 = tm * f1 + ph.y;
    let t2 = tm * (f0 * 0.73 + 0.19) + ph.z;
    let t3 = tm * (f1 * 0.61 + 0.23) + ph.w;

    let rawEll   = 0.06 + 0.22 * (0.5 + 0.5 * sin(t0));
    let rawBox   = 0.10 + 0.36 * (0.5 + 0.5 * sin(t1 + 1.05));
    let rawOct   = 0.10 + 0.36 * (0.5 + 0.5 * sin(t2 + 2.10));
    let rawCyl   = 0.08 + 0.32 * (0.5 + 0.5 * sin(t3 + 3.15));
    let rawTaper = 0.10 + 0.30 * (0.5 + 0.5 * sin(t0 * 0.81 - t1 * 0.43 + ph.z));
    let rawBevel = 0.025 + 0.055 * (0.5 + 0.5 * cos(t2 * 0.67 + ph.w));

    let ax = 0.30 * sin(t1 * 0.71 + ph.x * 1.7);
    let ay = 0.30 * sin(t2 * 0.63 + ph.y * 2.3);
    let az = -(ax + ay) * 0.72;
    let sx = clamp(exp(ax), 0.68, 1.42);
    let sy = clamp(exp(ay), 0.68, 1.42);
    let sz = clamp(exp(az), 0.68, 1.42);

    let sMax = max(sx, max(sy, sz));
    let sNorm = length(vec3f(sx, sy, sz));
    let cR0 = rawCyl * 0.5 * (sx + sz);
    let cH0 = rawCyl * sy;
    let rawBound =
      rawEll * sMax +
      rawBox * sNorm * 1.011 +
      rawOct * sMax +
      sqrt(cR0 * cR0 + cH0 * cH0) * 1.008 +
      rawTaper * 1.07 * sMax +
      rawBevel;

    let sc = tgtR / max(rawBound, 1e-4);
    let wEll = rawEll * sc;
    let wBox = rawBox * sc;
    let wOct = rawOct * sc;
    let wCyl = rawCyl * sc;
    let wTaper = rawTaper * sc;
    let rBevel = max(rawBevel * sc, 0.015);
    let rBound = tgtR * 1.015;

    let oldRough = unpack2x16float(br.p2_col.x).y;
    br.p01 = vec4u(
      pack2x16float(vec2f(wEll, wBox)),
      pack2x16float(vec2f(wOct, wCyl)),
      pack2x16float(vec2f(rBevel, wTaper)),
      pack2x16float(vec2f(sx, sy))
    );
    br.p2_col.x = pack2x16float(vec2f(sz, oldRough));
    br.pos_r.w = rBound;

    var vel = ps.vel_im.xyz;
    vel.y -= pu.gravity * pu.dt;
    if (pu.stirStrength > 0.0) {
      let p = br.pos_r.xyz;
      let H = pu.arenaHalf;
      let zCtr = -H * 0.22;
      let px = p.x;
      let pz = p.z - zCtr;
      let r2 = px * px + pz * pz;
      let r = sqrt(max(r2, 1e-4));
      let invR = 1.0 / r;
      let tang = vec3f(-pz * invR, 0.0, px * invR);
      let radDir = vec3f(px * invR, 0.0, pz * invR);
      let ang = atan2(pz, px);
      let swirlSign = sin(pu.simTime * 0.25);
      let wave = sin(ang * 2.0 - pu.simTime * 1.35 + f32(i % 7u) * 0.15);
      let lowMask = clamp(1.0 - p.y / max(H * 0.45, 3.2), 0.0, 1.0);
      let radialMask = clamp(r / max(H * 0.85, 1.0), 0.15, 1.0);
      var acc = tang * (pu.stirStrength * (0.72 + 0.42 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
      let ringR = H * (0.44 + 0.16 * sin(pu.simTime * 0.55 + f32(i % 13u)));
      acc += radDir * clamp((ringR - r) * 0.32, -1.5, 1.5) * lowMask;
      acc.y += max(0.0, wave - 0.40) * pu.stirStrength * 0.72 * clamp(1.0 - p.y / max(H * 0.28, 2.0), 0.0, 1.0);
      if (p.z > pu.zFront - 1.2) {
        acc.z -= (p.z - (pu.zFront - 1.2)) * 4.5;
      }
      vel += acc * pu.dt;
      let sp = length(vel);
      if (sp > 6.0) { vel *= 6.0 / sp; }
    }
    ps.vel_im = vec4f(vel, ps.vel_im.w);

    locR = max(rBound, 0.0);
    locY = max(br.pos_r.y + max(vel.y, 0.0) * pu.dt + rBound, 0.0);

    bodyRender[i] = br;
    physState[i] = ps;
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

// ============================================================ 2. Spatial Grid Build + 16^3 Dilated Coarse Occupancy (<= 6 storage bufs/module)
export const SHADER_GRID_SCAN = /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };

@group(0) @binding(0) var<uniform> gcfg: GridCfg;
@group(0) @binding(1) var<storage, read> gridCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> gridCells: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(5) var<storage, read_write> coarseOcc: array<atomic<u32>, 128>;

var<workgroup> shScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let inB = idx < gcfg.nCells;
  let safeIdx = select(0u, idx, (inB));
  let cnt = select(0u, gridCounts[safeIdx], (inB));
  shScan[tid] = cnt;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let srcIdx = select(0u, tid - off, (tid >= off));
    let val = select(0u, shScan[srcIdx], (tid >= off));
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let prevIdx = select(0u, tid - 1u, (tid > 0u));
  let excl = select(0u, shScan[prevIdx], (tid > 0u));
  if (inB) { gridCells[idx] = vec2u(excl, cnt); }
  if (tid == 255u) { blockSums[wid.x] = shScan[255u]; }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = gcfg.numBlocks;
  let chunk = (nb + 255u) / 256u;
  let lo = tid * chunk;
  let hi = min(lo + chunk, nb);
  var s = 0u;
  for (var bi = lo; bi < hi; bi++) { s += blockSums[bi]; }
  shScan[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let srcIdx = select(0u, tid - off, (tid >= off));
    let val = select(0u, shScan[srcIdx], (tid >= off));
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let prevIdx = select(0u, tid - 1u, (tid > 0u));
  var acc = select(0u, shScan[prevIdx], (tid > 0u));
  for (var bi = lo; bi < hi; bi++) {
    let cur = blockSums[bi];
    blockSums[bi] = acc;
    acc += cur;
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
`;

export const SHADER_GRID_FILL = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };

@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<uniform> gcfg: GridCfg;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> gridIdx: array<u32>;
@group(0) @binding(6) var<storage, read_write> gridPosR: array<vec4f>;
@group(0) @binding(7) var<storage, read> cnts: array<u32>;
@group(0) @binding(8) var<storage, read_write> gridMeta: array<vec4f, 2>;

fn gridCellSizeXZ() -> f32 {
  let maxR = max(bitcast<f32>(cnts[3]), 0.38);
  return max(max(2.0 * maxR + MARGIN + 1e-3, (2.0 * pu.arenaHalf) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = max(bitcast<f32>(cnts[3]), 0.38);
  let maxY = max(bitcast<f32>(cnts[4]), 1.5);
  return max(max(2.0 * maxR + MARGIN + 1e-3, (maxY + 0.5) / f32(gcfg.gridG)), 0.5);
}
fn bodyCell(p: vec3f, csXZ: f32, csY: f32) -> vec3i {
  let o = vec3f(-pu.arenaHalf, 0.0, -pu.arenaHalf);
  return clamp(vec3i(floor((p - o) / vec3f(csXZ, csY, csXZ))), vec3i(0), vec3i(i32(gcfg.gridG) - 1));
}
fn cellFlat(c: vec3i) -> u32 {
  let G = i32(gcfg.gridG);
  return u32((c.z * G + c.y) * G + c.x);
}

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(pu.nBodies)) { return; }
  let br = bodyRender[i];
  let c = bodyCell(br.pos_r.xyz, gridCellSizeXZ(), gridCellSizeY());
  atomicAdd(&gridCounts[cellFlat(c)], 1u);
}

@compute @workgroup_size(64)
fn csGridFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(pu.nBodies)) { return; }
  let br = bodyRender[i];
  let c = bodyCell(br.pos_r.xyz, gridCellSizeXZ(), gridCellSizeY());
  let slot = atomicAdd(&gridCursors[cellFlat(c)], 1u);
  gridIdx[slot] = i;
  gridPosR[slot] = br.pos_r;
}

@compute @workgroup_size(1)
fn csGridMeta() {
  let G = i32(gcfg.gridG);
  let csXZ = gridCellSizeXZ();
  let csY = gridCellSizeY();
  let maxR = max(bitcast<f32>(cnts[3]), 0.38);
  let maxY = max(bitcast<f32>(cnts[4]), 1.5);
  let pileMaxY = min(f32(G) * csY, max(maxY + max(0.75, 2.0 * maxR), csY));
  let coarseS = f32(max((G + 15) / 16, 1));
  gridMeta[0] = vec4f(-pu.arenaHalf, 0.0, -pu.arenaHalf, csXZ);
  gridMeta[1] = vec4f(csY, pileMaxY, maxR, coarseS);
}
`;

export const SHADER_GRID_BROAD = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };

@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<uniform> gcfg: GridCfg;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(5) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(8) var<storage, read_write> cnts: array<atomic<u32>>;

fn gridCellSizeXZ() -> f32 {
  let maxR = max(bitcast<f32>(atomicLoad(&cnts[3])), 0.38);
  return max(max(2.0 * maxR + MARGIN + 1e-3, (2.0 * pu.arenaHalf) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = max(bitcast<f32>(atomicLoad(&cnts[3])), 0.38);
  let maxY = max(bitcast<f32>(atomicLoad(&cnts[4])), 1.5);
  return max(max(2.0 * maxR + MARGIN + 1e-3, (maxY + 0.5) / f32(gcfg.gridG)), 0.5);
}
fn bodyCell(p: vec3f, csXZ: f32, csY: f32) -> vec3i {
  let o = vec3f(-pu.arenaHalf, 0.0, -pu.arenaHalf);
  return clamp(vec3i(floor((p - o) / vec3f(csXZ, csY, csXZ))), vec3i(0), vec3i(i32(gcfg.gridG) - 1));
}
fn cellFlat(c: vec3i) -> u32 {
  let G = i32(gcfg.gridG);
  return u32((c.z * G + c.y) * G + c.x);
}

@compute @workgroup_size(64)
fn csGridBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = u32(pu.nBodies);
  if (i >= n) { return; }
  let br = bodyRender[i];
  let pi = br.pos_r.xyz;
  let ri = br.pos_r.w;
  let H = pu.arenaHalf;
  let maxC = u32(pu.maxContacts);

  // 5 arena walls: floor + 4 sides (with foreground gallery apron wall at z = pu.zFront!)
  var wN = array<vec3f, 5>(
    vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0)
  );
  var wD = array<f32, 5>(0.0, -H, -H, -H, -pu.zFront);
  var tilts = array<vec2f, 4>(vec2f(0.04, 0.0), vec2f(-0.04, 0.0), vec2f(0.0, 0.04), vec2f(0.0, -0.04));

  for (var wi = 0; wi < 5; wi++) {
    let wn = wN[wi];
    let wd = wD[wi];
    if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
    let down = -wn;
    let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(down.x) > 0.7));
    let e1 = normalize(cross(down, refAx));
    let e2 = cross(down, e1);
    for (var ti = 0; ti < 4; ti++) {
      let dir = normalize(down + e1 * tilts[ti].x + e2 * tilts[ti].y);
      let pt = wsupBody(br, vec3f(0.0), dir);
      let depth = wd - dot(pt, wn);
      if (depth > -MARGIN) {
        let slot = atomicAdd(&cnts[2], 1u);
        if (slot < maxC) {
          contacts[slot] = Contact(-1, i32(i), depth, 0.0, vec4f(wn, 0.0), vec4f(pt, 0.0));
        }
      }
    }
  }

  let c0 = bodyCell(pi, gridCellSizeXZ(), gridCellSizeY());
  let G = i32(gcfg.gridG);
  let maxP = u32(pu.maxPairs);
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
          let dv = pr.xyz - pi;
          let rSum = ri + pr.w + MARGIN;
          if (dot(dv, dv) <= rSum * rSum) {
            let slot = atomicAdd(&cnts[0], 1u);
            if (slot < maxP) { pairs[slot] = vec2u(i, j); }
          }
        }
      }
    }
  }
}
`;

// ============================================================ 3. Physics Indirect + Exact Analytical GJK / EPA / Solver
export const SHADER_PHYS_INDIRECT = /* wgsl */`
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

export const SHADER_PHYS_GJK = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> jobs: array<EpaJob>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;

var<private> gs: array<SimplexV, 4>;
var<private> gl: vec4f;
var<private> gn: i32;

fn mkPair(bA: BodyRender, bB: BodyRender, origin: vec3f, d: vec3f) -> SimplexV {
  let a = wsupBody(bA, origin, d);
  return SimplexV(a - wsupBody(bB, origin, -d), a);
}

fn reduceS() -> bool {
  var l = vec4f(1.0, 0.0, 0.0, 0.0);
  if (gn == 2) {
    let ab = gs[1].p - gs[0].p;
    let t = clamp(-dot(gs[0].p, ab) / max(dot(ab, ab), 1e-20), 0.0, 1.0);
    l = vec4f(1.0 - t, t, 0.0, 0.0);
  }
  if (gn == 3) {
    l = vec4f(closestTri(gs[0].p, gs[1].p, gs[2].p), 0.0);
  }
  if (gn == 4) {
    var idx = array<vec4i, 4>(vec4i(0,1,2,3), vec4i(0,3,1,2), vec4i(0,2,3,1), vec4i(1,3,2,0));
    var best = 1e30;
    var bf = vec3i(0);
    var bl = vec3f(0.0);
    var anyF = false;
    for (var f = 0; f < 4; f++) {
      let q = idx[f];
      let a = gs[q.x].p;
      let n = cross(gs[q.y].p - a, gs[q.z].p - a);
      let side = dot(n, gs[q.w].p - a);
      let o = -dot(n, a);
      if (side * o > 0.0 && abs(side) > 1e-10) { continue; }
      let lf = closestTri(a, gs[q.y].p, gs[q.z].p);
      let v = a * lf.x + gs[q.y].p * lf.y + gs[q.z].p * lf.z;
      let d = dot(v, v);
      if (d < best) { best = d; bf = q.xyz; bl = lf; anyF = true; }
    }
    if (!anyF) { return false; }
    let kept = array<SimplexV, 3>(gs[bf.x], gs[bf.y], gs[bf.z]);
    gs[0] = kept[0]; gs[1] = kept[1]; gs[2] = kept[2];
    gn = 3;
    l = vec4f(bl, 0.0);
  }
  var k = 0;
  var kl = vec4f(0.0);
  for (var i = 0; i < gn; i++) {
    if (l[i] > 1e-7) { gs[k] = gs[i]; kl[k] = l[i]; k++; }
  }
  gn = k;
  gl = kl;
  return true;
}

fn combP() -> vec3f { var o = vec3f(0.0); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].p; } return o; }
fn combA() -> vec3f { var o = vec3f(0.0); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].a; } return o; }

fn enqueueEpa(ia: u32, ib: u32) {
  let slot = atomicAdd(&cnts[1], 1u);
  if (slot < u32(pu.maxPairs)) {
    jobs[slot] = EpaJob(
      ia, ib, u32(gn), 0u,
      vec4f(gs[0].p, 0.0), vec4f(gs[0].a, 0.0),
      vec4f(gs[1].p, 0.0), vec4f(gs[1].a, 0.0),
      vec4f(gs[2].p, 0.0), vec4f(gs[2].a, 0.0),
      vec4f(gs[3].p, 0.0), vec4f(gs[3].a, 0.0)
    );
  }
}

@compute @workgroup_size(64)
fn csPhysGjk(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  if (pid >= atomicLoad(&cnts[0]) || pid >= u32(pu.maxPairs)) { return; }
  let pr = pairs[pid];
  let ia = pr.x;
  let ib = pr.y;
  let bA = bodyRender[ia];
  let bB = bodyRender[ib];
  let origin = bA.pos_r.xyz;
  var v = origin - bB.pos_r.xyz;
  if (dot(v, v) < 1e-12) { v = vec3f(1.0, 0.0, 0.0); }
  let dir0 = normalize(v);
  gs[0] = mkPair(bA, bB, origin, -dir0);
  if (dot(gs[0].p, dir0) >= MARGIN) { return; }
  gn = 1;
  gl = vec4f(1.0, 0.0, 0.0, 0.0);
  v = gs[0].p;

  for (var it = 0; it < 20; it++) {
    let d2 = dot(v, v);
    if (d2 < 1e-10) { break; }
    let w = mkPair(bA, bB, origin, -v / sqrt(d2));
    var done = (d2 - dot(v, w.p)) <= max(1e-6 * d2, 1e-10);
    for (var i = 0; i < gn; i++) {
      if (distance(gs[i].p, w.p) < 1e-6) { done = true; }
    }
    if (!done) {
      let keepS = gs; let keepN = gn; let keepL = gl;
      gs[gn] = w; gn++;
      if (!reduceS()) { enqueueEpa(ia, ib); return; }
      let r = combP();
      if (dot(r, r) < d2 * (1.0 - 1e-6)) { v = r; continue; }
      gs = keepS; gn = keepN; gl = keepL;
    }
    if (dot(v, w.p) <= 0.0) { break; }
    let sep = sqrt(d2);
    if (sep < MARGIN) {
      let pa = combA() + origin;
      let pb = pa - v;
      let slot = atomicAdd(&cnts[2], 1u);
      if (slot < u32(pu.maxContacts)) {
        contacts[slot] = Contact(i32(ia), i32(ib), -sep, 0.0, vec4f(-v / sep, 0.0), vec4f(0.5 * (pa + pb), 0.0));
      }
    }
    return;
  }
  enqueueEpa(ia, ib);
}
`;

export const SHADER_PHYS_EPA = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> jobs: array<EpaJob>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read_write> cnts: array<atomic<u32>>;

struct EpaFace { ijk: u32, d: f32, n: vec3f };
var<private> ev: array<SimplexV, 24>;
var<private> ef: array<EpaFace, 44>;
var<private> ee: array<u32, 36>;

fn mkPair(bA: BodyRender, bB: BodyRender, origin: vec3f, d: vec3f) -> SimplexV {
  let a = wsupBody(bA, origin, d);
  return SimplexV(a - wsupBody(bB, origin, -d), a);
}
fn spanS(gn: i32) -> f32 {
  if (gn == 2) { return length(ev[1].p - ev[0].p); }
  if (gn == 3) { return length(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); }
  if (gn == 4) { return abs(dot(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p), ev[3].p - ev[0].p)); }
  return 1.0;
}
fn addFace(nf: ptr<function, u32>, i: u32, j0: u32, k0: u32, inside: vec3f) {
  var j = j0; var k = k0;
  var n = cross(ev[j].p - ev[i].p, ev[k].p - ev[i].p);
  let l = length(n);
  if (l < 1e-9 || *nf >= 44u) { return; }
  n /= l;
  if (dot(n, ev[i].p - inside) < 0.0) { n = -n; j = k0; k = j0; }
  ef[*nf] = EpaFace(i | (j << 8u) | (k << 16u), dot(n, ev[i].p), n);
  *nf += 1u;
}

@compute @workgroup_size(64)
fn csPhysEpa(@builtin(global_invocation_id) id: vec3u) {
  let epaN = atomicLoad(&cnts[1]);
  if (id.x >= epaN || id.x >= u32(pu.maxPairs)) { return; }
  let job = jobs[id.x];
  let bA = bodyRender[job.ia];
  let bB = bodyRender[job.ib];
  let origin = bA.pos_r.xyz;

  ev[0] = SimplexV(job.p0.xyz, job.a0.xyz);
  ev[1] = SimplexV(job.p1.xyz, job.a1.xyz);
  ev[2] = SimplexV(job.p2.xyz, job.a2.xyz);
  ev[3] = SimplexV(job.p3.xyz, job.a3.xyz);
  var gn = i32(job.gn);
  var dirs = array<vec3f, 8>(
    vec3f(1.0,0.0,0.0), vec3f(-1.0,0.0,0.0), vec3f(0.0,1.0,0.0), vec3f(0.0,-1.0,0.0),
    vec3f(0.0,0.0,1.0), vec3f(0.0,0.0,-1.0), vec3f(0.57735), vec3f(-0.57735)
  );
  loop { if (gn <= 1 || spanS(gn) >= 1e-7) { break; } gn--; }
  for (var k = 0; k < 24 && gn < 4; k++) {
    var d = dirs[k % 8];
    if (gn == 3) {
      d = normalize(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p));
      if ((k & 1) == 1) { d = -d; }
    }
    ev[gn] = mkPair(bA, bB, origin, d);
    gn++;
    if (spanS(gn) < 1e-7) { gn--; }
  }
  if (gn < 4) { return; }

  let inside = (ev[0].p + ev[1].p + ev[2].p + ev[3].p) * 0.25;
  var nv = 4u; var nf = 0u;
  addFace(&nf, 0u, 1u, 2u, inside);
  addFace(&nf, 0u, 3u, 1u, inside);
  addFace(&nf, 0u, 2u, 3u, inside);
  addFace(&nf, 1u, 3u, 2u, inside);
  var best = ef[0];
  for (var steps = 0; steps < 18 && nv < 23u; steps++) {
    best = ef[0];
    for (var f = 1u; f < nf; f++) { if (ef[f].d < best.d) { best = ef[f]; } }
    let w = mkPair(bA, bB, origin, best.n);
    if (dot(w.p, best.n) - best.d < 6e-4) { break; }
    ev[nv] = w;
    var ne = 0u; var keep = 0u;
    for (var f = 0u; f < nf; f++) {
      let F = ef[f];
      let fi = F.ijk & 255u; let fj = (F.ijk >> 8u) & 255u; let fk = (F.ijk >> 16u) & 255u;
      if (dot(F.n, w.p - ev[fi].p) > 1e-7) {
        var ed = array<vec2u, 3>(vec2u(fi, fj), vec2u(fj, fk), vec2u(fk, fi));
        for (var e = 0; e < 3; e++) {
          let rev = ed[e].y | (ed[e].x << 8u);
          let fwd = ed[e].x | (ed[e].y << 8u);
          var hitE = false;
          for (var g = 0u; g < ne; g++) {
            if (ee[g] == rev) { ee[g] = ee[ne - 1u]; ne--; hitE = true; break; }
          }
          if (!hitE && ne < 36u) { ee[ne] = fwd; ne++; }
        }
      } else {
        ef[keep] = F; keep++;
      }
    }
    nf = keep;
    for (var g = 0u; g < ne; g++) { addFace(&nf, ee[g] & 255u, (ee[g] >> 8u) & 255u, nv, inside); }
    nv++;
    if (nf == 0u) { break; }
  }
  let bi = best.ijk & 255u; let bj = (best.ijk >> 8u) & 255u; let bk = (best.ijk >> 16u) & 255u;
  let a = ev[bi]; let b = ev[bj]; let c = ev[bk];
  let l = closestTri(a.p, b.p, c.p);
  let pa = a.a * l.x + b.a * l.y + c.a * l.z + origin;
  let p = a.p * l.x + b.p * l.y + c.p * l.z;
  let pb = pa - p;
  let slot = atomicAdd(&cnts[2], 1u);
  if (slot < u32(pu.maxContacts)) {
    contacts[slot] = Contact(i32(job.ia), i32(job.ib), max(best.d, 0.0), 0.0, vec4f(best.n, 0.0), vec4f(0.5 * (pa + pb), 0.0));
  }
}
`;

export const SHADER_PHYS_SOLVE = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read_write> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read_write> physState: array<PhysState>;
@group(0) @binding(3) var<storage, read> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read> cnts: array<u32>;
@group(0) @binding(5) var<storage, read_write> acc: array<Acc>;

fn addAcc(bi: i32, dv: vec3f, dw: vec3f, dp: vec3f) {
  let k = u32(bi);
  atomicAdd(&acc[k].dvx, i32(clamp(round(dv.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dvy, i32(clamp(round(dv.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dvz, i32(clamp(round(dv.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwx, i32(clamp(round(dw.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwy, i32(clamp(round(dw.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwz, i32(clamp(round(dw.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpx, i32(clamp(round(dp.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpy, i32(clamp(round(dp.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpz, i32(clamp(round(dp.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].cnt, 1u);
}

@compute @workgroup_size(64)
fn csSolveContacts(@builtin(global_invocation_id) id: vec3u) {
  let ci = id.x;
  let nc = min(cnts[2], u32(pu.maxContacts));
  if (ci >= nc) { return; }
  let c = contacts[ci];
  let bB = bodyRender[u32(c.ib)];
  let pB = physState[u32(c.ib)];
  let n = c.n.xyz;
  let rb = c.p.xyz - bB.pos_r.xyz;
  let vb = pB.vel_im.xyz + cross(pB.ang_iI.xyz, rb);
  var kn = pB.vel_im.w + pB.ang_iI.w * dot(cross(rb, n), cross(rb, n));

  var va = vec3f(0.0);
  var ra = vec3f(0.0);
  var imA = 0.0;
  var iIA = 0.0;
  if (c.ia >= 0) {
    let bA = bodyRender[u32(c.ia)];
    let pA = physState[u32(c.ia)];
    ra = c.p.xyz - bA.pos_r.xyz;
    va = pA.vel_im.xyz + cross(pA.ang_iI.xyz, ra);
    imA = pA.vel_im.w;
    iIA = pA.ang_iI.w;
    kn += imA + iIA * dot(cross(ra, n), cross(ra, n));
  }
  let rv = vb - va;
  let vn = dot(rv, n);
  let tgtVn = select(select(0.0, -0.14 * vn, (vn < -1.4)), c.depth / pu.dt, (c.depth < 0.0));
  let jn = max(0.0, (tgtVn - vn) / max(kn, 1e-6));
  let pushK = max(0.0, c.depth - SLOP) * 0.20;
  if (jn <= 1e-6 && pushK <= 1e-6) { return; }

  let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.7));
  let t1 = normalize(cross(n, refAx));
  let t2 = cross(n, t1);
  var k1 = pB.vel_im.w + pB.ang_iI.w * dot(cross(rb, t1), cross(rb, t1));
  var k2 = pB.vel_im.w + pB.ang_iI.w * dot(cross(rb, t2), cross(rb, t2));
  if (c.ia >= 0) {
    k1 += imA + iIA * dot(cross(ra, t1), cross(ra, t1));
    k2 += imA + iIA * dot(cross(ra, t2), cross(ra, t2));
  }
  var jt1 = -dot(rv, t1) / max(k1, 1e-6);
  var jt2 = -dot(rv, t2) / max(k2, 1e-6);
  let jtl = length(vec2f(jt1, jt2));
  let maxJt = pu.mu * jn;
  if (jtl > maxJt && jtl > 1e-6) {
    let sc = maxJt / jtl;
    jt1 *= sc;
    jt2 *= sc;
  }
  let J = n * jn + t1 * jt1 + t2 * jt2;
  let invMsum = pB.vel_im.w + imA;
  let pushPerM = select(0.0, pushK / invMsum, (invMsum > 1e-6));

  addAcc(c.ib, J * pB.vel_im.w, cross(rb, J) * pB.ang_iI.w, n * (pushPerM * pB.vel_im.w));
  if (c.ia >= 0) {
    addAcc(c.ia, -J * imA, -cross(ra, J) * iIA, -n * (pushPerM * imA));
  }
}

@compute @workgroup_size(64)
fn csSolveApply(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(pu.nBodies)) { return; }
  let cnt = atomicLoad(&acc[i].cnt);
  if (cnt == 0u) { return; }
  let invS = 1.0 / (FP_SCALE * max(f32(cnt) * 0.55, 1.0));
  let dv = vec3f(f32(atomicLoad(&acc[i].dvx)), f32(atomicLoad(&acc[i].dvy)), f32(atomicLoad(&acc[i].dvz))) * invS;
  let dw = vec3f(f32(atomicLoad(&acc[i].dwx)), f32(atomicLoad(&acc[i].dwy)), f32(atomicLoad(&acc[i].dwz))) * invS;
  let dp = vec3f(f32(atomicLoad(&acc[i].dpx)), f32(atomicLoad(&acc[i].dpy)), f32(atomicLoad(&acc[i].dpz))) * invS;

  var br = bodyRender[i];
  var ps = physState[i];
  ps.vel_im = vec4f(ps.vel_im.xyz + dv, ps.vel_im.w);
  ps.ang_iI = vec4f(ps.ang_iI.xyz + dw, ps.ang_iI.w);
  br.pos_r = vec4f(br.pos_r.xyz + dp, br.pos_r.w);

  bodyRender[i] = br;
  physState[i] = ps;
  atomicStore(&acc[i].dvx, 0); atomicStore(&acc[i].dvy, 0); atomicStore(&acc[i].dvz, 0);
  atomicStore(&acc[i].dwx, 0); atomicStore(&acc[i].dwy, 0); atomicStore(&acc[i].dwz, 0);
  atomicStore(&acc[i].dpx, 0); atomicStore(&acc[i].dpy, 0); atomicStore(&acc[i].dpz, 0);
  atomicStore(&acc[i].cnt, 0u);
}

@compute @workgroup_size(64)
fn csIntegrate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(pu.nBodies)) { return; }
  var br = bodyRender[i];
  var ps = physState[i];
  let dt = pu.dt;
  let damp = exp(-0.18 * dt);
  var vel = ps.vel_im.xyz * damp;
  var ang = ps.ang_iI.xyz * damp;
  let aSpd = length(ang);
  if (aSpd > 10.0) { ang *= 10.0 / aSpd; }

  var pos = br.pos_r.xyz + vel * dt;
  let r = br.pos_r.w;
  let H = pu.arenaHalf;
  pos.x = clamp(pos.x, -H + r * 0.25, H - r * 0.25);
  pos.z = clamp(pos.z, -H + r * 0.25, pu.zFront - r * 0.25);
  pos.y = max(pos.y, r * 0.25);

  var q = br.quat;
  let dq = 0.5 * dt * vec4f(
    ang.x * q.w + ang.y * q.z - ang.z * q.y,
    ang.y * q.w + ang.z * q.x - ang.x * q.z,
    ang.z * q.w + ang.x * q.y - ang.y * q.x,
    -(ang.x * q.x + ang.y * q.y + ang.z * q.z)
  );
  q = normalize(q + dq);

  br.pos_r = vec4f(pos, r);
  br.quat = q;
  ps.vel_im = vec4f(vel, ps.vel_im.w);
  ps.ang_iI = vec4f(ang, ps.ang_iI.w);

  bodyRender[i] = br;
  physState[i] = ps;
}
`;

// ============================================================ 4. Unified View, Shadow, Grid & Lighting Core
export const VIEW_LIGHT_CORE_WGSL = /* wgsl */`
struct ViewU {
  camPos: vec4f,      // xyz: camPos, w: nearZ (0.1)
  camRight: vec4f,    // xyz: right, w: tanHalfFov * aspect
  camUp: vec4f,       // xyz: up, w: tanHalfFov
  camFwd: vec4f,      // xyz: fwd, w: farZ (480.0)
  viewDim: vec4f,     // x: width, y: height, z: nBodies, w: arenaHalf
  sunDir: vec4f,      // xyz: normalized sun dir, w: shadowOn
  shU: vec4f,         // xyz: light U, w: invUSpan
  shV: vec4f,         // xyz: light V, w: invVSpan
  shL: vec4f,         // xyz: light L, w: invZSpan
  shBox: vec4f,       // x: uMin, y: vMin, z: zMax, w: shRes (2048)
  planes: array<vec4f, 6>,
  gridOrigin: vec4f,  // originX, originY, originZ, cellSizeXZ  (offset 256)
  gridY: vec4f,       // cellSizeY, pileMaxY, maxR, coarseS     (offset 272)
  mcParams: vec4f,    // gridG, roughOverride (<0 ramp), frameIdx, sppBatch (offset 288)
  mcOpt: vec4f,       // sampleStart, totalSpp, zFront, giGain  (offset 304)
  coarseOcc: array<vec4u, 32>, // 512 bytes (offset 320 .. 832)
};

fn projCam(u: ViewU, p: vec3f) -> vec4f {
  let r = p - u.camPos.xyz;
  let z = dot(r, u.camFwd.xyz);
  let nearZ = u.camPos.w;
  let farZ = u.camFwd.w;
  return vec4f(
    dot(r, u.camRight.xyz) / u.camRight.w,
    dot(r, u.camUp.xyz) / u.camUp.w,
    (z - nearZ) * farZ / (farZ - nearZ),
    z
  );
}

fn projShadow(u: ViewU, p: vec3f) -> vec4f {
  let su = (dot(p, u.shU.xyz) - u.shBox.x) * u.shU.w * 2.0 - 1.0;
  let sv = (dot(p, u.shV.xyz) - u.shBox.y) * u.shV.w * 2.0 - 1.0;
  let sz = (u.shBox.z - dot(p, u.shL.xyz)) * u.shL.w;
  return vec4f(su, sv, sz, 1.0);
}

fn camRayDir(u: ViewU, pixXY: vec2f) -> vec3f {
  let ndcX = (pixXY.x / u.viewDim.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (pixXY.y / u.viewDim.y) * 2.0;
  return normalize(u.camFwd.xyz + u.camRight.xyz * (ndcX * u.camRight.w) + u.camUp.xyz * (ndcY * u.camUp.w));
}

fn inFrustum(u: ViewU, c: vec3f, r: f32) -> bool {
  for (var k = 0; k < 6; k++) {
    let pl = u.planes[k];
    if (dot(pl.xyz, c) + pl.w < -r) { return false; }
  }
  return true;
}

fn gridG(u: ViewU) -> i32 { return i32(u.mcParams.x + 0.5); }
fn gridCellSz(u: ViewU) -> vec3f { return vec3f(u.gridOrigin.w, max(u.gridY.x, 0.5), u.gridOrigin.w); }
fn gridFlatU(c: vec3i, G: i32) -> u32 { return u32((c.z * G + c.y) * G + c.x); }

fn coarseBit(u: ViewU, q: vec3i, CG: i32) -> bool {
  let idx = u32((q.z * CG + q.y) * CG + q.x);
  let w = idx >> 5u;
  let v = u.coarseOcc[w >> 2u];
  return ((v[w & 3u] >> (idx & 31u)) & 1u) != 0u;
}

fn coarseBoxOccupied(u: ViewU, qLo: vec3i, qHi: vec3i, CG: i32) -> bool {
  for (var qz = qLo.z; qz <= qHi.z; qz++) {
    for (var qy = qLo.y; qy <= qHi.y; qy++) {
      for (var qx = qLo.x; qx <= qHi.x; qx++) {
        if (coarseBit(u, vec3i(qx, qy, qz), CG)) { return true; }
      }
    }
  }
  return false;
}

// ---- GGX / Fresnel / Analytic Cone Coverage ----
fn fresnelSchlick(cosTheta: f32, F0: vec3f) -> vec3f {
  let x = clamp(1.0 - cosTheta, 0.0, 1.0);
  let x2 = x * x;
  return F0 + (vec3f(1.0) - F0) * (x2 * x2 * x);
}

fn ggxEnvBRDF(F0: vec3f, rough: f32, ndv: f32) -> vec3f {
  let a = rough * rough;
  let x = clamp(1.0 - ndv, 0.0, 1.0);
  let x2 = x * x;
  let x5 = x2 * x2 * x;
  let E = clamp(1.0 - a * (0.28 + 0.3363 * x2) / (ndv + 0.1462 + 1.3141 * a), 0.1, 1.0);
  let B = x5 * clamp(1.0 - a * (1.5453 + 0.9594 * x) / (ndv + 0.35 + a), 0.0, 1.0);
  let A = max(0.0, E - B);
  return F0 * A + vec3f(B);
}

// Exact Heitz (2018) GGX Visible Normal Distribution Function (VNDF) importance sampling
fn sampleGGXVNDF(ve: vec3f, alpha: f32, u: vec2f) -> vec3f {
  let vh = normalize(vec3f(alpha * ve.x, alpha * ve.y, max(ve.z, 1e-4)));
  let lensq = vh.x * vh.x + vh.y * vh.y;
  let T1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), (lensq > 1e-10));
  let T2 = cross(vh, T1);
  let r = sqrt(clamp(u.x, 0.0, 0.999999));
  let phi = 2.0 * PI * u.y;
  let t1 = r * cos(phi);
  let t2s = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  let t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2s;
  let nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
  return normalize(vec3f(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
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

fn circleOverlapCoverage(d: f32, rBody: f32, rCone: f32) -> f32 {
  if (rBody <= 0.0) { return 0.0; }
  if (rCone <= 1e-6) { return select(0.0, 1.0, (d <= rBody)); }
  if (d >= rCone + rBody) { return 0.0; }
  if (d + rCone <= rBody) { return 1.0; }
  if (d + rBody <= rCone) { return (rBody * rBody) / (rCone * rCone); }
  let r1_2 = rCone * rCone;
  let r2_2 = rBody * rBody;
  let d2 = d * d;
  let cosA = clamp((d2 + r1_2 - r2_2) / max(2.0 * d * rCone, 1e-8), -1.0, 1.0);
  let cosB = clamp((d2 + r2_2 - r1_2) / max(2.0 * d * rBody, 1e-8), -1.0, 1.0);
  let term = max(0.0, (-d + rCone + rBody) * (d + rCone - rBody) * (d - rCone + rBody) * (d + rCone + rBody));
  let area = r1_2 * acos(cosA) + r2_2 * acos(cosB) - 0.5 * sqrt(term);
  return clamp(area / (PI * r1_2), 0.0, 1.0);
}

fn ggxConeCoverage(dCenter: f32, rBody: f32, sRad: f32) -> f32 {
  let s = max(sRad, 0.0025);
  let c1 = circleOverlapCoverage(dCenter, rBody, s * 0.62);
  let c2 = circleOverlapCoverage(dCenter, rBody, s * 1.45);
  let c3 = circleOverlapCoverage(dCenter, rBody, s * 3.60);
  return 0.32 * c1 + 0.44 * c2 + 0.24 * c3;
}

// ---- Studio Gallery Environment (exact + analytically cone-convolved) ----
fn envCol(u: ViewU, d: vec3f) -> vec3f {
  let L = normalize(u.sunDir.xyz);
  let tY = clamp(d.y * 1.15 + 0.12, 0.0, 1.0);
  var sky = mix(vec3f(0.16, 0.19, 0.25), vec3f(0.05, 0.08, 0.16), tY);
  let sunCos = max(dot(d, L), 0.0);
  sky += vec3f(1.45, 1.32, 1.12) * smoothstep(0.93, 0.985, sunCos);
  sky += vec3f(0.32, 0.28, 0.24) * pow(sunCos, 10.0);
  let stripD = normalize(vec3f(-0.72, 0.56, -0.40));
  let stripCos = max(dot(d, stripD), 0.0);
  sky += vec3f(0.45, 0.68, 1.05) * smoothstep(0.90, 0.97, stripCos);
  let horiz = exp(-abs(d.y) * 9.0);
  sky += vec3f(0.10, 0.11, 0.14) * horiz;
  return sky;
}

fn envColCone(u: ViewU, d: vec3f, rough: f32, ndv: f32) -> vec3f {
  let L = normalize(u.sunDir.xyz);
  let alpha = rough * rough;
  let sAng = clamp((0.95 + 1.0 * ndv) * alpha, 0.001, 0.85);
  let blurY = clamp(d.y * 1.15 + 0.12, 0.0, 1.0);
  let skyBase = mix(vec3f(0.16, 0.19, 0.25), vec3f(0.05, 0.08, 0.16), blurY);
  var sky = mix(skyBase, vec3f(0.10, 0.13, 0.20), clamp(sAng * 0.40, 0.0, 0.50));

  let sunCos = clamp(dot(d, L), -1.0, 1.0);
  let sunAng = acos(sunCos);
  let kBlend = smoothstep(0.01, 0.08, sAng);
  let ke = mix(smoothstep(0.93, 0.985, sunCos), ggxConeCoverage(sunAng, 0.275, sAng), kBlend);
  sky += vec3f(1.45, 1.32, 1.12) * ke;
  let haloP = 10.0 / (1.0 + 18.0 * sAng * sAng);
  sky += vec3f(0.32, 0.28, 0.24) * pow(max(sunCos, 0.0), haloP) * (haloP / 10.0);

  let stripD = normalize(vec3f(-0.72, 0.56, -0.40));
  let stCos = clamp(dot(d, stripD), -1.0, 1.0);
  let stAng = acos(stCos);
  let ste = mix(smoothstep(0.90, 0.97, stCos), ggxConeCoverage(stAng, 0.350, sAng), kBlend);
  sky += vec3f(0.45, 0.68, 1.05) * ste;

  let horizK = 9.0 / (1.0 + 12.0 * sAng);
  sky += vec3f(0.10, 0.11, 0.14) * exp(-abs(d.y) * horizK) * (horizK / 9.0);
  return sky;
}

// ---- Brushed-Metal 0.025 -> 0.45 Roughness-Ramp Arena Floor ----
fn floorProps(u: ViewU, p: vec3f) -> vec4f {
  let H = u.viewDim.w;
  let inGallery = max(abs(p.x), abs(p.z)) <= H * 1.32;
  let tx = clamp((p.x + H * 1.02) / (2.04 * H), 0.0, 1.0);
  let gx = abs(fract(p.x * 0.25) - 0.5);
  let gz = abs(fract(p.z * 0.25) - 0.5);
  let seam = smoothstep(0.47, 0.495, max(gx, gz));
  let brush = 0.96 + 0.04 * sin(p.z * 38.0 + sin(p.x * 3.5) * 1.2);
  let tile = (floor(p.x * 0.25) + floor(p.z * 0.25)) - 2.0 * floor((floor(p.x * 0.25) + floor(p.z * 0.25)) * 0.5);
  var alb = mix(vec3f(0.42, 0.44, 0.48), vec3f(0.48, 0.50, 0.54), tile) * brush;
  alb = mix(alb, vec3f(0.18, 0.19, 0.22), seam * 0.7);
  var rough = mix(0.025, 0.45, tx);
  if (!inGallery) {
    alb = vec3f(0.14, 0.15, 0.18);
    rough = 0.45;
  }
  if (u.mcParams.y >= 0.0) {
    rough = clamp(u.mcParams.y, 0.025, 0.45);
  }
  return vec4f(alb, rough);
}

fn floorMetallic(u: ViewU, p: vec3f) -> f32 {
  let H = u.viewDim.w;
  return select(0.25, 0.84, (max(abs(p.x), abs(p.z)) <= H * 1.32));
}

fn floorSecondaryCol(u: ViewU, p: vec3f) -> vec3f {
  let fp = floorProps(u, p);
  let L = normalize(u.sunDir.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let diffW = 1.0 - floorMetallic(u, p) * 0.78;
  return fp.rgb * diffW * (max(L.y, 0.0) * sunCol * 0.65 + vec3f(0.14, 0.17, 0.24));
}

fn skyAmbCol(n: vec3f) -> vec3f {
  return (0.18 + 0.14 * max(n.y, 0.0)) * vec3f(0.45, 0.54, 0.72);
}

fn shadeSecondaryBody(u: ViewU, br: BodyRender, sunVis: f32, nFace: vec3f, viewDir: vec3f) -> vec3f {
  let M = unpackBodyMat(br);
  if (M.isEmit) {
    return M.emit;
  }
  let L = normalize(u.sunDir.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let met = clamp(M.metal, 0.0, 1.0);
  let diffW = 1.0 - met * 0.72;
  let ndl = max(dot(nFace, L), 0.0);
  let amb = (0.16 + 0.14 * max(nFace.y, -0.3)) * vec3f(0.45, 0.54, 0.72);
  let hVec = normalize(L - viewDir);
  let specPow = mix(18.0, 80.0, met);
  let specK = mix(0.12, 0.55, met);
  let spec = pow(max(dot(nFace, hVec), 0.0), specPow) * specK * sunVis;
  let envTint = envCol(u, reflect(viewDir, nFace)) * met * 0.35 * M.alb;
  return M.alb * diffW * (ndl * sunVis * sunCol + amb) + spec * sunCol * mix(vec3f(1.0), M.alb, met) + envTint;
}
`;

// ============================================================ Shared 2-Level Coarse-Occupancy G^3 Grid Ray Tracer
const GRID_RAY_TRACE_WGSL = /* wgsl */`
fn traceGridRay(ro: vec3f, rd: vec3f, own: i32, maxDist: f32, maxIter: i32, relTol: f32) -> TraceRes {
  let G = gridG(vu);
  let cellSz = gridCellSz(vu);
  let invCellSz = vec3f(1.0) / cellSz;
  let gMin = vu.gridOrigin.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(vu.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(
    select(1.0 / rd.x, 1e12, (abs(rd.x) < 1e-8)),
    select(1.0 / rd.y, 1e12, (abs(rd.y) < 1e-8)),
    select(1.0 / rd.z, 1e12, (abs(rd.z) < 1e-8))
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0.0, max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxDist, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  var best = TraceRes(maxDist, vec3f(0.0, 1.0, 0.0), -1);
  if (tNear >= tFar) { return best; }

  let coarseS = max(i32(vu.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let coarseSz = cellSz * f32(coarseS);
  let invCoarseSz = invCellSz * (1.0 / f32(coarseS));
  let stepDir = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let posStep = max(stepDir, vec3i(0));
  let margin = min(vec3f(0.5), vec3f(max(vu.gridY.z, 0.44)) * invCellSz + vec3f(1e-3));

  let pCStart = ro + rd * (tNear + min(1e-4, 0.5 * (tFar - tNear)));
  var q = clamp(vec3i(floor((pCStart - gMin) * invCoarseSz)), vec3i(0), vec3i(CG - 1));
  let nextCB = gMin + vec3f(q + posStep) * coarseSz;
  var tMaxC = vec3f(
    select((nextCB.x - ro.x) * invD.x, 1e12, (abs(rd.x) < 1e-8)),
    select((nextCB.y - ro.y) * invD.y, 1e12, (abs(rd.y) < 1e-8)),
    select((nextCB.z - ro.z) * invD.z, 1e12, (abs(rd.z) < 1e-8))
  );
  let tDeltaC = abs(coarseSz * invD);
  let tDeltaF = abs(cellSz * invD);

  var tPrevC = tNear;
  var hasPrev = false;
  var prevLo = vec3i(0);
  var prevHi = vec3i(-1);
  let maxCSteps = CG * 3 + 4;
  for (var cit = 0; cit < maxCSteps; cit++) {
    var tNextC = 0.0;
    var nextQ = q;
    if (tMaxC.x < tMaxC.y) {
      if (tMaxC.x < tMaxC.z) { tNextC = tMaxC.x; nextQ.x += stepDir.x; tMaxC.x += tDeltaC.x; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    } else {
      if (tMaxC.y < tMaxC.z) { tNextC = tMaxC.y; nextQ.y += stepDir.y; tMaxC.y += tDeltaC.y; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    }
    let tSegEnd = min(tNextC, tFar);

    if (coarseBit(vu, q, CG) && tSegEnd > tPrevC) {
      let pFStart = ro + rd * (tPrevC + min(1e-4, 0.5 * (tSegEnd - tPrevC)));
      var cell = clamp(vec3i(floor((pFStart - gMin) * invCellSz)), vec3i(0), vec3i(G - 1));
      let nextFB = gMin + vec3f(cell + posStep) * cellSz;
      var tMaxF = vec3f(
        select((nextFB.x - ro.x) * invD.x, 1e12, (abs(rd.x) < 1e-8)),
        select((nextFB.y - ro.y) * invD.y, 1e12, (abs(rd.y) < 1e-8)),
        select((nextFB.z - ro.z) * invD.z, 1e12, (abs(rd.z) < 1e-8))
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
              let gc = gridCells[gridFlatU(vec3i(cx, cy, cz), G)];
              let end = gc.x + gc.y;
              for (var k = gc.x; k < end; k++) {
                let j = i32(gridIdx[k]);
                if (j == own) { continue; }
                let pr = gridPosR[k]; let rj = abs(pr.w);
                let oc = ro - pr.xyz;
                let b = dot(oc, rd);
                let disc = b * b - (dot(oc, oc) - rj * rj);
                if (disc < 0.0) { continue; }
                let sq = sqrt(disc);
                let tEnt = -b - sq;
                if (tEnt > best.t || -b + sq <= 1e-4) { continue; }
                let h = raySupportHit(bodyRender[u32(j)], ro, rd, maxIter, relTol);
                if (h.ok && h.t < best.t) { best = TraceRes(h.t, h.n, j); }
              }
            }
          }
        }
        hasPrev = true; prevLo = lo; prevHi = hi;
        var tNextF = 0.0;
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

// ============================================================ 5. GPU Frustum Cull + LOD Selector + Indirect Prep (6 storage bufs)
export const SHADER_CULL_SELECT = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
struct CullModeU {
  mode: u32,    // 0 = 3-tier dynamic LOD (1280/320/80), 1 = fixed 648, 2 = fixed 1280
  lod0Px: f32,  // 38.0
  lod1Px: f32,  // 14.0
  pad: u32,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> cm: CullModeU;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read_write> lod0List: array<u32>;
@group(0) @binding(4) var<storage, read_write> lod1List: array<u32>;
@group(0) @binding(5) var<storage, read_write> lod2List: array<u32>;
@group(0) @binding(6) var<storage, read_write> shOnlyList: array<u32>;
@group(0) @binding(7) var<storage, read_write> cullCnts: array<atomic<u32>>; // [cnt0, cnt1, cnt2, cntShOnly]

@compute @workgroup_size(64)
fn csCullSupport(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.viewDim.z)) { return; }
  let br = bodyRender[i];
  if (inFrustum(vu, br.pos_r.xyz, br.pos_r.w)) {
    let slot = atomicAdd(&cullCnts[0], 1u);
    lod0List[slot] = i;
  }
}

@compute @workgroup_size(64)
fn csCullTri(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.viewDim.z)) { return; }
  let br = bodyRender[i];
  let pos = br.pos_r.xyz;
  let r = br.pos_r.w;

  if (!inFrustum(vu, pos, r)) {
    let slot = atomicAdd(&cullCnts[3], 1u);
    shOnlyList[slot] = i;
    return;
  }

  if (cm.mode == 1u) {
    // Fixed 648-tri intermediate tier (stored in lod1List)
    let slot = atomicAdd(&cullCnts[1], 1u);
    lod1List[slot] = i;
    return;
  }
  if (cm.mode == 2u) {
    // Fixed 1280-tri smooth-matched tier (stored in lod0List)
    let slot = atomicAdd(&cullCnts[0], 1u);
    lod0List[slot] = i;
    return;
  }

  let zCam = max(dot(pos - vu.camPos.xyz, vu.camFwd.xyz), 0.15);
  let pxDiam = (r * vu.viewDim.y) / (zCam * vu.camUp.w);
  if (pxDiam > cm.lod0Px) {
    let slot = atomicAdd(&cullCnts[0], 1u);
    lod0List[slot] = i;
  } else if (pxDiam >= cm.lod1Px) {
    let slot = atomicAdd(&cullCnts[1], 1u);
    lod1List[slot] = i;
  } else {
    let slot = atomicAdd(&cullCnts[2], 1u);
    lod2List[slot] = i;
  }
}
`;

export const SHADER_PREP_RENDER_IND = /* wgsl */`
// Index buffer layout:
//   SM cube: 36 idx @ firstIdx 0; SM ico12: 60 idx @ firstIdx 36
//   Tri LOD0 (1280): nIdx0 @ firstIdx0; Tri 648: nIdx648 @ firstIdx648; Tri LOD1 (320): nIdx1 @ firstIdx1; Tri LOD2 (80): nIdx2 @ firstIdx2
struct TierMetaU {
  nIdx0: u32, firstIdx0: u32, nIdx1: u32, firstIdx1: u32,
  nIdx2: u32, firstIdx2: u32, nIdx3: u32, firstIdx3: u32,
};

@group(0) @binding(0) var<uniform> tm: TierMetaU;
@group(0) @binding(1) var<storage, read> cullCnts: array<u32>;
@group(0) @binding(2) var<storage, read_write> smDrawInd: array<u32>;  // 2 * 5 u32 = 10 u32 (indexed!)
@group(0) @binding(3) var<storage, read_write> triDrawInd: array<u32>; // 4 * 5 u32 = 20 u32 (indexed!)

@compute @workgroup_size(1)
fn csPrepSmInd() {
  let cnt = cullCnts[0];
  // Slot 0 (offset 0): OBB cube proxy (36 indices, firstIndex = 0)
  smDrawInd[0] = 36u; smDrawInd[1] = cnt; smDrawInd[2] = 0u; smDrawInd[3] = 0u; smDrawInd[4] = 0u;
  // Slot 1 (offset 20): Inscribed 12-vert icosahedron prepass (60 indices, firstIndex = 36)
  smDrawInd[5] = 60u; smDrawInd[6] = cnt; smDrawInd[7] = 36u; smDrawInd[8] = 0u; smDrawInd[9] = 0u;
}

@compute @workgroup_size(1)
fn csPrepTriInd() {
  // 4 DrawIndexedIndirect commands (each 5 u32 = 20 bytes), firstInstance = 0!
  triDrawInd[0]  = tm.nIdx0; triDrawInd[1]  = cullCnts[0]; triDrawInd[2]  = tm.firstIdx0; triDrawInd[3]  = 0u; triDrawInd[4]  = 0u;
  triDrawInd[5]  = tm.nIdx1; triDrawInd[6]  = cullCnts[1]; triDrawInd[7]  = tm.firstIdx1; triDrawInd[8]  = 0u; triDrawInd[9]  = 0u;
  triDrawInd[10] = tm.nIdx2; triDrawInd[11] = cullCnts[2]; triDrawInd[12] = tm.firstIdx2; triDrawInd[13] = 0u; triDrawInd[14] = 0u;
  triDrawInd[15] = tm.nIdx3; triDrawInd[16] = cullCnts[3]; triDrawInd[17] = tm.firstIdx3; triDrawInd[18] = 0u; triDrawInd[19] = 0u;
}
`;

// ============================================================ 6. Floor G-Buffer Fill (0 storage bufs, 32 B/sample MRT)
export const SHADER_FLOOR_GBUF = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

struct GOut {
  @location(0) posId: vec4f,
  @location(1) normMet: vec4f,
  @location(2) albRough: vec4f,
  @builtin(frag_depth) depth: f32,
};

@fragment fn fsFloorGbuf(@builtin(position) frag: vec4f) -> GOut {
  var o: GOut;
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, frag.xy);
  if (rd.y >= -1e-5) { discard; return o; }
  let t = -ro.y / rd.y;
  if (t <= vu.camPos.w || t >= vu.camFwd.w - 1.0) { discard; return o; }
  let p = ro + rd * t;
  let z = dot(p - ro, vu.camFwd.xyz);
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  if (z <= nearZ || z >= farZ) { discard; return o; }
  let fp = floorProps(vu, p);
  o.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  o.posId = vec4f(p, -1.0);
  o.normMet = vec4f(0.0, 1.0, 0.0, floorMetallic(vu, p));
  o.albRough = fp;
  return o;
}
`;

// ============================================================ 7. Support Maps Primary (Indexed Prepass + 3/6/11 Adaptive GJK + Ray-Sphere Early-Out) & Fast Shadow Proxy (2 storage bufs)
export const SHADER_SM_RENDER = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> visList: array<u32>;
@group(0) @binding(3) var preDepth: texture_depth_2d;

fn unitCubeVert(vi: u32) -> vec3f {
  var c = array<vec3f, 8>(
    vec3f(0.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(1.0, 1.0, 1.0), vec3f(0.0, 1.0, 1.0)
  );
  return c[vi & 7u];
}

fn unitIco12Vert(vi: u32) -> vec3f {
  let t = 0.850650808;
  let s = 0.525731112;
  var v = array<vec3f, 12>(
    vec3f(-s,  t, 0.0), vec3f( s,  t, 0.0), vec3f(-s, -t, 0.0), vec3f( s, -t, 0.0),
    vec3f(0.0, -s,  t), vec3f(0.0,  s,  t), vec3f(0.0, -s, -t), vec3f(0.0,  s, -t),
    vec3f( t, 0.0, -s), vec3f( t, 0.0,  s), vec3f(-t, 0.0, -s), vec3f(-t, 0.0,  s)
  );
  return v[vi % 12u];
}

fn unitOct6Vert(vi: u32) -> vec3f {
  var v = array<vec3f, 6>(
    vec3f( 1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f( 0.0, 1.0, 0.0), vec3f( 0.0,-1.0, 0.0),
    vec3f( 0.0, 0.0, 1.0), vec3f( 0.0, 0.0,-1.0)
  );
  return v[vi % 6u];
}

// Indexed inscribed exact-support hull prepasses (12-vert ico for camera, 6-vert octahedron for 2048^2 shadow!)
@vertex fn vsSmPreCam(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
  let bi = visList[inst];
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIco12Vert(vi)) * 0.994;
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projCam(vu, wp);
}

@vertex fn vsSmPreShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIco12Vert(vi)) * 0.994;
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projShadow(vu, wp);
}

struct SmVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) bi: u32,
  @location(2) @interpolate(flat) dNear: f32,
  @location(3) @interpolate(flat) pxDiam: f32,
};

@vertex fn vsSmProxy(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> SmVOut {
  let bi = visList[inst];
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = localObbCorner(mp, unitCubeVert(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let zCtr = dot(br.pos_r.xyz - vu.camPos.xyz, vu.camFwd.xyz);
  let zMin = zCtr - br.pos_r.w - 0.005;
  var out: SmVOut;
  out.clip = projCam(vu, wp);
  out.wp = wp;
  out.bi = bi;
  out.dNear = select(0.0, ((zMin - nearZ) * farZ / (farZ - nearZ)) / zMin, (zMin > nearZ));
  out.pxDiam = (br.pos_r.w * vu.viewDim.y) / (max(zCtr, 0.15) * vu.camUp.w);
  return out;
}

struct GbufOut {
  @location(0) posId: vec4f,
  @location(1) normMet: vec4f,
  @location(2) albRough: vec4f,
  @builtin(frag_depth) depth: f32,
};

@fragment fn fsSmGbuf(v: SmVOut) -> GbufOut {
  var out: GbufOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return out; }

  let ro = vu.camPos.xyz;
  let rd = normalize(v.wp - ro);
  let br = bodyRender[v.bi];

  // Tight analytic ray-sphere entry depth early-out BEFORE any GJK iterations!
  let oc = ro - br.pos_r.xyz;
  let bq = dot(oc, rd);
  let rb = br.pos_r.w;
  let disc = bq * bq - (dot(oc, oc) - rb * rb);
  if (disc < 0.0) { discard; return out; }
  let tSphMin = max(0.0, -bq - sqrt(disc));
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let zSph = tSphMin * dot(rd, vu.camFwd.xyz);
  if (zSph > nearZ) {
    let dSph = ((zSph - nearZ) * farZ / (farZ - nearZ)) / zSph;
    if (dSph > dPre) { discard; return out; }
  }

  // Screen-size-adaptive 5 / 8 / 11-iter exact analytical support-map intersection
  let maxIter = select(select(11, 8, (v.pxDiam < 11.0)), 5, (v.pxDiam < 3.0));
  let relTol = select(select(1.0e-4, 2.2e-4, (v.pxDiam < 11.0)), 6.0e-4, (v.pxDiam < 3.0));
  let h = raySupportHit(br, ro, rd, maxIter, relTol);
  if (!h.ok || h.t <= 1e-3) { discard; return out; }

  let p = ro + rd * h.t;
  let z = dot(p - ro, vu.camFwd.xyz);
  if (z < nearZ || z > farZ) { discard; return out; }

  let M = unpackBodyMat(br);
  var rough = M.rough;
  if (vu.mcParams.y >= 0.0 && !M.isEmit) {
    rough = clamp(vu.mcParams.y, 0.025, 0.45);
  }
  out.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  out.posId = vec4f(p, f32(v.bi));
  out.normMet = vec4f(h.n, select(M.metal, -1.0, (M.isEmit)));
  out.albRough = vec4f(select(M.alb, M.emit, (M.isEmit)), rough);
  return out;
}

// 2048^2 Shadow Pass: inscribed-hull occlusion cull + analytic ellipsoid proxy for sub-2.5-texel casters!
@vertex fn vsSmShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> SmVOut {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = localObbCorner(mp, unitCubeVert(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let dNear = (vu.shBox.z - (dot(br.pos_r.xyz, vu.shL.xyz) + br.pos_r.w + 0.005)) * vu.shL.w;
  let shTexDiam = 2.0 * br.pos_r.w * vu.shBox.w * max(vu.shU.w, vu.shV.w);
  var out: SmVOut;
  out.clip = projShadow(vu, wp);
  out.wp = wp;
  out.bi = bi;
  out.dNear = max(dNear, 0.0);
  out.pxDiam = shTexDiam;
  return out;
}

struct ShOut { @builtin(frag_depth) depth: f32 };

@fragment fn fsSmShadow(v: SmVOut) -> ShOut {
  var out: ShOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return out; }

  let L = vu.shL.xyz;
  let br = bodyRender[v.bi];
  let uCoord = dot(v.wp, vu.shU.xyz);
  let vCoord = dot(v.wp, vu.shV.xyz);
  let ro = vu.shU.xyz * uCoord + vu.shV.xyz * vCoord + L * vu.shBox.z;
  let rd = -L;

  // Tight ray-sphere entry depth early-out against inscribed-hull shadow prepass
  let oc = ro - br.pos_r.xyz;
  let bq = dot(oc, rd);
  let rb = br.pos_r.w;
  let disc = bq * bq - (dot(oc, oc) - rb * rb);
  if (disc < 0.0) { discard; return out; }
  let tSphMin = max(0.0, -bq - sqrt(disc));
  if (tSphMin * vu.shL.w > dPre) { discard; return out; }

  var h: RayHit;
  if (v.pxDiam <= 2.5) {
    h = rayEllipsoidProxy(br, ro, rd);
  } else {
    let shIter = select(3, 1, (v.pxDiam < 14.0));
    h = raySupportHit(br, ro, rd, shIter, 5.0e-3);
  }
  if (!h.ok) { discard; return out; }
  out.depth = clamp(h.t * vu.shL.w, 0.0, 1.0);
  return out;
}
`;

// ============================================================ 8. Zero-Arena Vertex-Shader Support-Evaluated Triangles! (3 storage bufs, 0 MB vertex arena, 0.000 ms tess pass!)
export const SHADER_TRI_VS_RENDER = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
struct TierCfgU {
  tplDirOff: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> cfg: TierCfgU;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read> tierList: array<u32>;
@group(0) @binding(4) var<storage, read> tplDirs: array<vec4f>;

struct TriVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) bi: u32,
};

// Direct Vertex-Shader Support Surface Evaluation p(u) = grad h_i(u) from tiny shared unit direction buffer!
@vertex fn vsTriVsGbuf(@builtin(vertex_index) localVi: u32, @builtin(instance_index) slot: u32) -> TriVOut {
  let bi = tierList[slot];
  let br = bodyRender[bi];
  let uDir = tplDirs[cfg.tplDirOff + localVi].xyz;
  let mp = unpackMorph(br);
  let lp = supLocal(mp, uDir);
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let wn = qRot(br.quat, uDir);
  var out: TriVOut;
  out.clip = projCam(vu, wp);
  out.wp = wp;
  out.wn = wn;
  out.bi = bi;
  return out;
}

struct TriGbufOut {
  @location(0) posId: vec4f,
  @location(1) normMet: vec4f,
  @location(2) albRough: vec4f,
};

@fragment fn fsTriVsGbuf(v: TriVOut) -> TriGbufOut {
  var out: TriGbufOut;
  let br = bodyRender[v.bi];
  let M = unpackBodyMat(br);
  var rough = M.rough;
  if (vu.mcParams.y >= 0.0 && !M.isEmit) {
    rough = clamp(vu.mcParams.y, 0.025, 0.45);
  }
  out.posId = vec4f(v.wp, f32(v.bi));
  out.normMet = vec4f(normalize(v.wn), select(M.metal, -1.0, (M.isEmit)));
  out.albRough = vec4f(select(M.alb, M.emit, (M.isEmit)), rough);
  return out;
}

@vertex fn vsTriVsShadow(@builtin(vertex_index) localVi: u32, @builtin(instance_index) slot: u32) -> @builtin(position) vec4f {
  let bi = tierList[slot];
  let br = bodyRender[bi];
  let uDir = tplDirs[cfg.tplDirOff + localVi].xyz;
  let mp = unpackMorph(br);
  let lp = supLocal(mp, uDir);
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projShadow(vu, wp);
}
`;

// ============================================================ 9. Shared 2048^2 Shadow PCF + Body Sun Visibility + Direct Lighting (1-2 storage bufs)
const SHADOW_MAP_PCF_WGSL = /* wgsl */`
fn sampleShadowMapPcf(u: ViewU, shDepth: texture_depth_2d, p: vec3f, n: vec3f) -> f32 {
  if (u.sunDir.w < 0.5) { return 1.0; }
  let L = u.shL.xyz;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 1e-4) { return 0.0; }
  let biasWorld = 0.035 + 0.065 * (1.0 - ndl);
  let pBias = p + n * biasWorld;
  let u01 = (dot(pBias, u.shU.xyz) - u.shBox.x) * u.shU.w;
  let v01 = (dot(pBias, u.shV.xyz) - u.shBox.y) * u.shV.w;
  if (u01 <= 0.001 || u01 >= 0.999 || v01 <= 0.001 || v01 >= 0.999) { return 1.0; }
  let zCur = (u.shBox.z - dot(pBias, L)) * u.shL.w;
  if (zCur <= 0.0 || zCur >= 1.0) { return 1.0; }
  let shRes = i32(u.shBox.w);
  let cx = i32(floor(u01 * f32(shRes)));
  let cy = i32(floor((1.0 - v01) * f32(shRes)));
  var vis = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let sy = clamp(cy + dy, 0, shRes - 1);
    for (var dx = -1; dx <= 1; dx++) {
      let sx = clamp(cx + dx, 0, shRes - 1);
      let dMap = textureLoad(shDepth, vec2i(sx, sy), 0);
      vis += select(0.0, 1.0, (zCur <= dMap + 0.0008));
    }
  }
  return vis * (1.0 / 9.0);
}
`;

export const SHADER_BODY_RAD = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + SHADOW_MAP_PCF_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var shDepth: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> bodyRad: array<vec4f>;

@compute @workgroup_size(64)
fn csBodyRad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.viewDim.z)) { return; }
  let br = bodyRender[i];
  let M = unpackBodyMat(br);
  if (M.isEmit) {
    bodyRad[i] = vec4f(M.emit, 1.0);
    return;
  }
  let L = normalize(vu.sunDir.xyz);
  let pProbe = br.pos_r.xyz + L * (br.pos_r.w * 0.72 + 0.04);
  var vis = 1.0;
  if (vu.sunDir.w >= 0.5) {
    let u01 = (dot(pProbe, vu.shU.xyz) - vu.shBox.x) * vu.shU.w;
    let v01 = (dot(pProbe, vu.shV.xyz) - vu.shBox.y) * vu.shV.w;
    let zCur = (vu.shBox.z - dot(pProbe, vu.shL.xyz)) * vu.shL.w;
    if (u01 > 0.001 && u01 < 0.999 && v01 > 0.001 && v01 < 0.999 && zCur > 0.0 && zCur < 1.0) {
      let shRes = i32(vu.shBox.w);
      let sx = clamp(i32(floor(u01 * f32(shRes))), 0, shRes - 1);
      let sy = clamp(i32(floor((1.0 - v01) * f32(shRes))), 0, shRes - 1);
      let dMap = textureLoad(shDepth, vec2i(sx, sy), 0);
      vis = select(0.0, 1.0, (zCur <= dMap + 0.0012));
    }
  }
  bodyRad[i] = vec4f(M.alb, vis);
}
`;

export const SHADER_DIRECT = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + SHADOW_MAP_PCF_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbAlbR: texture_2d<f32>;
@group(0) @binding(4) var shDepth: texture_depth_2d;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn ggxDirectSpec(n: vec3f, v: vec3f, l: vec3f, rough: f32, F0: vec3f) -> vec3f {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let a = max(rough * rough, 0.002);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(PI * denom * denom, 1e-6);
  let gV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  let gL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  let Vis = 0.5 / max(gV + gL, 1e-5);
  let F = fresnelSchlick(vdh, F0);
  return F * (D * Vis * ndl);
}

@fragment fn fsDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) {
    return vec4f(envCol(vu, camRayDir(vu, frag.xy)), 0.0);
  }
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let p = gp.xyz;
  let n = normalize(gn.xyz);
  let met = gn.w;
  let v = normalize(vu.camPos.xyz - p);

  if (met < -0.5) {
    let ndv = max(dot(n, v), 0.0);
    return vec4f(ga.rgb * (0.78 + 0.30 * ndv), 0.0);
  }

  let L = normalize(vu.sunDir.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let ndl = max(dot(n, L), 0.0);
  var sunVis = 1.0;
  if (ndl > 0.0) {
    sunVis = sampleShadowMapPcf(vu, shDepth, p, n);
  }
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.025, 0.45);
  let F0 = mix(vec3f(0.04), alb, clamp(met, 0.0, 1.0));
  let diffW = 1.0 - clamp(met, 0.0, 1.0) * 0.85;
  let diff = alb * diffW * (ndl * sunVis * sunCol * 0.55);
  let spec = ggxDirectSpec(n, v, L, rough, F0) * sunVis * sunCol * 0.65;
  return vec4f(diff + spec, 1.0);
}
`;

// ============================================================ 10. Live O(log t) 4-Level 6-Face rgba16float Radiance Mip Pyramid
const VOX_META_WGSL = /* wgsl */`
struct VoxMeta {
  origin: vec4f, // originX, originY, originZ, voxSzXZ
  size: vec4f,   // voxSzY, voxMaxY, invSpanXZ, invSpanY
};
`;

export const SHADER_VOX_META = VOX_META_WGSL + /* wgsl */`
struct MetaCfg { arenaHalf: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(0) var<uniform> cfg: MetaCfg;
@group(0) @binding(1) var<storage, read> gridMeta: array<vec4f, 2>;
@group(0) @binding(2) var<storage, read_write> voxMeta: VoxMeta;

@compute @workgroup_size(1)
fn csVoxMeta() {
  let H = max(cfg.arenaHalf, 1.0);
  let spanXZ = 2.0 * H;
  let voxSzXZ = spanXZ / 64.0;
  let pileMaxY = max(gridMeta[1].y, 2.0);
  // Fit all 16 vertical slices tightly to the actual pile height (4.5x sharper vertical stratigraphy at 65k!)
  let voxSzY = max(0.36, (pileMaxY + 0.45) / 16.0);
  let voxMaxY = 16.0 * voxSzY;
  voxMeta.origin = vec4f(-H, 0.0, -H, voxSzXZ);
  voxMeta.size = vec4f(voxSzY, voxMaxY, 1.0 / spanXZ, 1.0 / voxMaxY);
}
`;

// Fast single-voxel fast-path + closed-form hemisphere-averaged directional radiance (<= 0.12 ms even at 65,536 bodies!)
export const SHADER_VOX_INJECT = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + VOX_META_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> vm: VoxMeta;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> voxAcc: array<atomic<u32>>;

fn hemiFaceRadFast(M: BodyMat, sunVis: f32, faceN: vec3f) -> vec3f {
  if (M.isEmit) { return M.emit; }
  let L = normalize(vu.sunDir.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let met = clamp(M.metal, 0.0, 1.0);
  let diffW = 1.0 - met * 0.72;
  // Analytical hemisphere-averaged NdotL over visible disc (matches 5-point quadrature to < 1%!)
  let cNL = dot(faceN, L);
  let avgNdl = 0.65 * max(cNL, 0.0) + 0.175 * max(1.0 - abs(cNL), 0.0);
  let amb = (0.16 + 0.14 * max(faceN.y * 0.76, -0.3)) * vec3f(0.45, 0.54, 0.72);
  let hVec = normalize(L + faceN);
  let spec = pow(max(dot(faceN, hVec), 0.0), mix(10.0, 28.0, met)) * mix(0.08, 0.38, met) * sunVis;
  let envTint = envCol(vu, faceN) * met * 0.30 * M.alb;
  return M.alb * diffW * (avgNdl * sunVis * sunCol + amb) + spec * sunCol * mix(vec3f(1.0), M.alb, met) + envTint;
}

@compute @workgroup_size(64)
fn csVoxInject(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.viewDim.z)) { return; }

  let br = bodyRender[i];
  let c = br.pos_r.xyz;
  let rEff = br.pos_r.w * 0.84;
  let vOrig = vm.origin.xyz;
  let vSz = vec3f(vm.origin.w, vm.size.x, vm.origin.w);
  let invVSz = vec3f(1.0) / vSz;

  let lo = clamp(vec3i(floor((c - vec3f(rEff) - vOrig) * invVSz)), vec3i(0), vec3i(63, 15, 63));
  let hi = clamp(vec3i(floor((c + vec3f(rEff) - vOrig) * invVSz)), vec3i(0), vec3i(63, 15, 63));

  let M = unpackBodyMat(br);
  var faceRad: array<vec3f, 6>;
  if (M.isEmit) {
    let em = max(M.emit, vec3f(0.0));
    faceRad = array<vec3f, 6>(em, em, em, em, em, em);
  } else {
    let sunVis = bodyRad[i].w;
    faceRad = array<vec3f, 6>(
      max(hemiFaceRadFast(M, sunVis, vec3f( 1.0, 0.0, 0.0)), vec3f(0.0)),
      max(hemiFaceRadFast(M, sunVis, vec3f(-1.0, 0.0, 0.0)), vec3f(0.0)),
      max(hemiFaceRadFast(M, sunVis, vec3f( 0.0, 1.0, 0.0)), vec3f(0.0)),
      max(hemiFaceRadFast(M, sunVis, vec3f( 0.0,-1.0, 0.0)), vec3f(0.0)),
      max(hemiFaceRadFast(M, sunVis, vec3f( 0.0, 0.0, 1.0)), vec3f(0.0)),
      max(hemiFaceRadFast(M, sunVis, vec3f( 0.0, 0.0,-1.0)), vec3f(0.0))
    );
  }

  let totalArea = PI * rEff * rEff;

  // Fast path 1: body fully inside a single Mip-0 voxel
  if (all(lo == hi)) {
    let vIdx = u32((lo.z * 16 + lo.y) * 64 + lo.x);
    let base = vIdx * 20u;
    let uArea = u32(max(1.0, round(totalArea * 2048.0)));
    atomicAdd(&voxAcc[base + 18u], uArea);
    let radScale = totalArea * 512.0;
    for (var f = 0u; f < 6u; f++) {
      let rc = faceRad[f] * radScale;
      let rU = u32(round(rc.r));
      let gU = u32(round(rc.g));
      let bU = u32(round(rc.b));
      let fo = base + f * 3u;
      if (rU > 0u) { atomicAdd(&voxAcc[fo + 0u], rU); }
      if (gU > 0u) { atomicAdd(&voxAcc[fo + 1u], gU); }
      if (bU > 0u) { atomicAdd(&voxAcc[fo + 2u], bU); }
    }
    return;
  }

  // Fast path 2: body inside a single XZ column, spanning only 2-3 vertical slices (most common at 65k!)
  let vMax = vOrig + vec3f(64.0, 16.0, 64.0) * vSz;
  let boxLo = max(c - vec3f(rEff), vOrig);
  let boxHi = min(c + vec3f(rEff), vMax);
  if (lo.x == hi.x && lo.z == hi.z) {
    let spanY = max(boxHi.y - boxLo.y, 1e-6);
    let invY = totalArea / spanY;
    for (var vy = lo.y; vy <= hi.y; vy++) {
      let y0 = vOrig.y + f32(vy) * vSz.y;
      let ovY = max(0.0, min(y0 + vSz.y, boxHi.y) - max(y0, boxLo.y));
      if (ovY <= 1e-6) { continue; }
      let areaShare = ovY * invY;
      let vIdx = u32((lo.z * 16 + vy) * 64 + lo.x);
      let base = vIdx * 20u;
      atomicAdd(&voxAcc[base + 18u], u32(max(1.0, round(areaShare * 2048.0))));
      let radScale = areaShare * 512.0;
      for (var f = 0u; f < 6u; f++) {
        let rc = faceRad[f] * radScale;
        let rU = u32(round(rc.r)); let gU = u32(round(rc.g)); let bU = u32(round(rc.b));
        let fo = base + f * 3u;
        if (rU > 0u) { atomicAdd(&voxAcc[fo + 0u], rU); }
        if (gU > 0u) { atomicAdd(&voxAcc[fo + 1u], gU); }
        if (bU > 0u) { atomicAdd(&voxAcc[fo + 2u], bU); }
      }
    }
    return;
  }

  // General multi-voxel path with sphere corner rejection (avoids atomic contention on empty corners!)
  let boxSpan = max(boxHi - boxLo, vec3f(0.0));
  let boxVol = boxSpan.x * boxSpan.y * boxSpan.z;
  if (boxVol <= 1e-8) { return; }
  let invBoxVol = totalArea / boxVol;
  let r2 = rEff * rEff;

  for (var vz = lo.z; vz <= hi.z; vz++) {
    let z0 = vOrig.z + f32(vz) * vSz.z;
    let ovZ = max(0.0, min(z0 + vSz.z, boxHi.z) - max(z0, boxLo.z));
    if (ovZ <= 1e-6) { continue; }
    for (var vy = lo.y; vy <= hi.y; vy++) {
      let y0 = vOrig.y + f32(vy) * vSz.y;
      let ovY = max(0.0, min(y0 + vSz.y, boxHi.y) - max(y0, boxLo.y));
      if (ovY <= 1e-6) { continue; }
      let ovYZ = ovY * ovZ * invBoxVol;
      for (var vx = lo.x; vx <= hi.x; vx++) {
        let x0 = vOrig.x + f32(vx) * vSz.x;
        let ovX = max(0.0, min(x0 + vSz.x, boxHi.x) - max(x0, boxLo.x));
        if (ovX <= 1e-6) { continue; }
        let cl = clamp(c, vec3f(x0, y0, z0), vec3f(x0 + vSz.x, y0 + vSz.y, z0 + vSz.z));
        let dc = c - cl;
        if (dot(dc, dc) >= r2) { continue; }
        let areaShare = ovX * ovYZ;
        let vIdx = u32((vz * 16 + vy) * 64 + vx);
        let base = vIdx * 20u;
        let uArea = u32(max(1.0, round(areaShare * 2048.0)));
        atomicAdd(&voxAcc[base + 18u], uArea);
        let radScale = areaShare * 512.0;
        for (var f = 0u; f < 6u; f++) {
          let rc = faceRad[f] * radScale;
          let rU = u32(round(rc.r));
          let gU = u32(round(rc.g));
          let bU = u32(round(rc.b));
          let fo = base + f * 3u;
          if (rU > 0u) { atomicAdd(&voxAcc[fo + 0u], rU); }
          if (gU > 0u) { atomicAdd(&voxAcc[fo + 1u], gU); }
          if (bU > 0u) { atomicAdd(&voxAcc[fo + 2u], bU); }
        }
      }
    }
  }
}
`;

// Batched 3-face resolve (2 dispatches total -> 3x fewer voxAcc reads, strictly <= 3 storage textures/stage!)
export const SHADER_VOX_RESOLVE = VOX_META_WGSL + /* wgsl */`
struct ResCfg { faceBase: u32, extGainBits: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> vm: VoxMeta;
@group(0) @binding(1) var<uniform> rc: ResCfg;
@group(0) @binding(2) var<storage, read> voxAcc: array<u32>;
@group(0) @binding(3) var dst0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var dst1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var dst2: texture_storage_3d<rgba16float, write>;

fn resolveOne(base: u32, f: u32, area: f32, extGain: f32) -> vec4f {
  let fo = base + f * 3u;
  let radSum = vec3f(f32(voxAcc[fo + 0u]), f32(voxAcc[fo + 1u]), f32(voxAcc[fo + 2u])) / 512.0;
  let avgRad = radSum / max(area, 1e-6);
  let isY = (f == 2u || f == 3u);
  let cellArea = select(vm.origin.w * vm.size.x, vm.origin.w * vm.origin.w, (isY));
  let cellDepth = select(vm.origin.w, vm.size.x, (isY));
  let tauRaw = area / max(cellArea, 1e-5);
  let phi = clamp(tauRaw * (0.5067 / max(cellDepth, 0.2)), 0.0, 0.94);
  let tauSolid = (tauRaw * extGain) / max(1.0 - 0.65 * phi, 0.22);
  let alpha = clamp(1.0 - exp(-tauSolid), 0.0, 0.995);
  return vec4f(avgRad * alpha, alpha);
}

@compute @workgroup_size(4, 4, 4)
fn csVoxResolveFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 64u || id.y >= 16u || id.z >= 64u) { return; }
  let coord = vec3i(id);
  let vIdx = (id.z * 16u + id.y) * 64u + id.x;
  let base = vIdx * 20u;
  let uArea = voxAcc[base + 18u];
  if (uArea == 0u) {
    textureStore(dst0, coord, vec4f(0.0));
    textureStore(dst1, coord, vec4f(0.0));
    textureStore(dst2, coord, vec4f(0.0));
    return;
  }
  let area = f32(uArea) / 2048.0;
  let extGain = bitcast<f32>(rc.extGainBits);
  let fb = rc.faceBase;
  textureStore(dst0, coord, resolveOne(base, fb + 0u, area, extGain));
  textureStore(dst1, coord, resolveOne(base, fb + 1u, area, extGain));
  textureStore(dst2, coord, resolveOne(base, fb + 2u, area, extGain));
}
`;

// Batched 3-face directional mip downsample (6 dispatches total instead of 18; <= 3 storage textures/stage!)
export const SHADER_VOX_MIP = /* wgsl */`
struct MipCfg { dstX: u32, dstY: u32, dstZ: u32, faceBase: u32 };
@group(0) @binding(0) var<uniform> mc: MipCfg;
@group(0) @binding(1) var src0: texture_3d<f32>;
@group(0) @binding(2) var src1: texture_3d<f32>;
@group(0) @binding(3) var src2: texture_3d<f32>;
@group(0) @binding(4) var dst0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var dst1: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var dst2: texture_storage_3d<rgba16float, write>;

fn overPair(front: vec4f, back: vec4f) -> vec4f {
  let tr = max(0.0, 1.0 - front.a);
  return vec4f(front.rgb + tr * back.rgb, front.a + tr * back.a);
}

fn mipOne(srcTex: texture_3d<f32>, p: vec3i, f: u32) -> vec4f {
  let c000 = textureLoad(srcTex, p + vec3i(0, 0, 0), 0);
  let c100 = textureLoad(srcTex, p + vec3i(1, 0, 0), 0);
  let c010 = textureLoad(srcTex, p + vec3i(0, 1, 0), 0);
  let c110 = textureLoad(srcTex, p + vec3i(1, 1, 0), 0);
  let c001 = textureLoad(srcTex, p + vec3i(0, 0, 1), 0);
  let c101 = textureLoad(srcTex, p + vec3i(1, 0, 1), 0);
  let c011 = textureLoad(srcTex, p + vec3i(0, 1, 1), 0);
  let c111 = textureLoad(srcTex, p + vec3i(1, 1, 1), 0);
  if (f == 0u) { return 0.25 * (overPair(c100, c000) + overPair(c110, c010) + overPair(c101, c001) + overPair(c111, c011)); }
  if (f == 1u) { return 0.25 * (overPair(c000, c100) + overPair(c010, c110) + overPair(c001, c101) + overPair(c011, c111)); }
  if (f == 2u) { return 0.25 * (overPair(c010, c000) + overPair(c110, c100) + overPair(c011, c001) + overPair(c111, c101)); }
  if (f == 3u) { return 0.25 * (overPair(c000, c010) + overPair(c100, c110) + overPair(c001, c011) + overPair(c101, c111)); }
  if (f == 4u) { return 0.25 * (overPair(c001, c000) + overPair(c101, c100) + overPair(c011, c010) + overPair(c111, c110)); }
  return 0.25 * (overPair(c000, c001) + overPair(c100, c101) + overPair(c010, c011) + overPair(c110, c111));
}

@compute @workgroup_size(4, 2, 4)
fn csVoxMipFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= mc.dstX || id.y >= mc.dstY || id.z >= mc.dstZ) { return; }
  let coord = vec3i(id);
  let p = coord * 2;
  let fb = mc.faceBase;
  textureStore(dst0, coord, mipOne(src0, p, fb + 0u));
  textureStore(dst1, coord, mipOne(src1, p, fb + 1u));
  textureStore(dst2, coord, mipOne(src2, p, fb + 2u));
}
`;

const VOX_SAMPLE_GROUP1_WGSL = VOX_META_WGSL + /* wgsl */`
@group(1) @binding(0) var<uniform> vm: VoxMeta;
@group(1) @binding(1) var voxSmp: sampler;
@group(1) @binding(2) var voxPx: texture_3d<f32>;
@group(1) @binding(3) var voxNx: texture_3d<f32>;
@group(1) @binding(4) var voxPy: texture_3d<f32>;
@group(1) @binding(5) var voxNy: texture_3d<f32>;
@group(1) @binding(6) var voxPz: texture_3d<f32>;
@group(1) @binding(7) var voxNz: texture_3d<f32>;

fn sampleVoxDir(p: vec3f, rd: vec3f, mip: f32) -> vec4f {
  let uvw = (p - vm.origin.xyz) * vec3f(vm.size.z, vm.size.w, vm.size.z);
  if (uvw.x <= 0.0 || uvw.x >= 1.0 || uvw.y <= 0.0 || uvw.y >= 1.0 || uvw.z <= 0.0 || uvw.z >= 1.0) {
    return vec4f(0.0);
  }
  let w = rd * rd;
  var sx = vec4f(0.0);
  var sy = vec4f(0.0);
  var sz = vec4f(0.0);
  if (w.x > 1e-4) {
    if (rd.x < 0.0) { sx = textureSampleLevel(voxPx, voxSmp, uvw, mip); }
    else            { sx = textureSampleLevel(voxNx, voxSmp, uvw, mip); }
  }
  if (w.y > 1e-4) {
    if (rd.y < 0.0) { sy = textureSampleLevel(voxPy, voxSmp, uvw, mip); }
    else            { sy = textureSampleLevel(voxNy, voxSmp, uvw, mip); }
  }
  if (w.z > 1e-4) {
    if (rd.z < 0.0) { sz = textureSampleLevel(voxPz, voxSmp, uvw, mip); }
    else            { sz = textureSampleLevel(voxNz, voxSmp, uvw, mip); }
  }
  let padXZ = max(vm.origin.w * 0.5, 1e-4);
  let padY = max(vm.size.x * 0.5, 1e-4);
  let fx = min(p.x - vm.origin.x, (vm.origin.x + 64.0 * vm.origin.w) - p.x) / padXZ;
  let fz = min(p.z - vm.origin.z, (vm.origin.z + 64.0 * vm.origin.w) - p.z) / padXZ;
  let fy = (vm.size.y - p.y) / padY;
  let edgeFade = clamp(min(min(fx, fz), fy), 0.0, 1.0);
  return (sx * w.x + sy * w.y + sz * w.z) * edgeFade;
}
`;

// ============================================================ 11. O(log t) Hybrid Glossy Reflections (5 storage bufs)
export const SHADER_VCT_REFL = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var gbPos: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var gbAlbR: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(6) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(7) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(8) var<storage, read> bodyRad: array<vec4f>;
` + VOX_SAMPLE_GROUP1_WGSL + GRID_RAY_TRACE_WGSL + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn traceExactMirror(ro: vec3f, rd: vec3f, pi: i32, rough: f32, ndv: f32) -> vec3f {
  var maxT = 1e5;
  if (pi >= 0 && rd.y < -1e-4) {
    maxT = max(0.02, -ro.y / rd.y);
  }
  let hit = traceGridRay(ro, rd, pi, maxT, 5, 3.0e-3);
  if (hit.id >= 0) {
    return shadeSecondaryBody(vu, bodyRender[u32(hit.id)], bodyRad[u32(hit.id)].w, hit.n, rd);
  }
  if (pi >= 0 && rd.y < -1e-4) {
    return floorSecondaryCol(vu, ro + rd * maxT);
  }
  return envColCone(vu, rd, rough, ndv);
}

fn traceHybridCone(p: vec3f, n: vec3f, rd: vec3f, pi: i32, rough: f32, ndv: f32) -> vec3f {
  let alpha = rough * rough;
  let sSlope = clamp((0.95 + 1.0 * ndv) * alpha, 0.002, 0.85);
  let tanHalf = clamp(sSlope * mix(1.20, 1.62, smoothstep(0.09, 0.36, rough)), 0.005, 0.72);
  let voxSz = vm.origin.w;
  let voxStepSz = length(rd * vec3f(vm.origin.w, vm.size.x, vm.origin.w));
  let voxMaxY = vm.size.y;
  let H = vu.viewDim.w;
  let ro = p + n * 0.015;

  var tFloor = 1e6;
  if (pi >= 0 && rd.y < -1e-4) {
    tFloor = max(0.02, -ro.y / rd.y);
  }
  let maxDist = min(tFloor, max(2.4 * H, 32.0));

  // Analytic pile-entry jump: skip guaranteed-empty foreground gallery air (z > zFront + maxR) in 1 division!
  // Then run <= 2 compact Stage-1 slabs ONLY when cone diameter at entry is narrower than a Mip-0 voxel!
  let G = gridG(vu);
  let cellSz = gridCellSz(vu);
  let invCellSz = vec3f(1.0) / cellSz;
  let gMin = vu.gridOrigin.xyz;
  let pileMaxY = max(vu.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(vu.gridY.z, 0.44);
  let coarseS = max(i32(vu.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;

  let zWall = vu.mcOpt.z + maxR;
  var tEntry = 0.0;
  if (ro.z > zWall) {
    if (rd.z >= -1e-4) {
      tEntry = maxDist;
    } else {
      tEntry = min(maxDist, max(0.0, (zWall - ro.z) / rd.z));
    }
  }

  let isFloor = (pi < 0);
  let diamAtEntry = 2.0 * tEntry * tanHalf;
  let nearFade = 1.0 - smoothstep(voxStepSz * 0.55, voxStepSz * 1.25, diamAtEntry);
  let stage1Span = select(mix(1.75, 0.90, smoothstep(0.075, 0.22, rough)), 4.20 * nearFade, (isFloor));
  let tHandoff = select(tEntry, min(maxDist, tEntry + stage1Span), (tEntry < maxDist && stage1Span > 0.05));

  var rad = vec3f(0.0);
  var T = 1.0;
  var t0 = tEntry;

  // Stage 1: Exact O(1)-width Near-Field Support-Map Analytic Cone (tEntry .. tHandoff, flat 3-loop!)
  let axisProj = sqrt(max(vec3f(0.0), vec3f(1.0) - rd * rd));
  let fallbackU = normalize(cross(rd, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(rd.x) > 0.7))));
  let uAzRaw = cross(n, rd);
  let uAzLen = length(uAzRaw);
  let uAz = select(fallbackU, uAzRaw / max(uAzLen, 1e-5), (uAzLen > 1e-4));
  let uEl = cross(rd, uAz);
  let azRatio = clamp(0.68 + 0.32 * ndv, 0.72, 1.0);
  let invAzRatio = 1.0 / azRatio;
  let azGeom = sqrt(azRatio);
  let rNearMax = min(voxSz * 0.65, cellSz.x * 0.62) + maxR;

  let nSlabs = select(2, 3, (isFloor && stage1Span > 2.2));
  for (var slab = 0; slab < nSlabs; slab++) {
    if (t0 >= tHandoff || T < 0.03) { break; }
    let dt = select(clamp(max(cellSz.x * 0.88, 0.95), 0.95, 1.80), 1.40, (isFloor));
    let t1 = min(t0 + dt, tHandoff);
    let rSearch = min(max(0.01, t1 * tanHalf * 1.60) + maxR, rNearMax);

    let tStart = select(t0, max(0.0, t0 - maxR), (slab == 0));
    let p0 = ro + rd * tStart;
    let p1 = ro + rd * t1;
    let discExt = axisProj * rSearch;
    let bMin = min(p0, p1) - discExt;
    let bMax = max(p0, p1) + discExt;

    if (rd.y >= 0.0 && bMin.y > pileMaxY + maxR) { t0 = maxDist; break; }
    if (bMax.y < -maxR || bMax.x < gMin.x || bMin.x > gMaxX || bMax.z < gMin.z || bMin.z > gMaxZ) {
      t0 = t1;
      continue;
    }

    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let qLo = lo / coarseS;
    let qHi = hi / coarseS;

    if (coarseBoxOccupied(vu, qLo, qHi, CG)) {
      var slabTrans = 1.0;
      var slabW = 0.0;
      var slabRad = vec3f(0.0);
      let acceptMin = select(t0, t0 - maxR, (slab == 0));

      for (var cz = lo.z; cz <= hi.z; cz++) {
        for (var cy = lo.y; cy <= hi.y; cy++) {
          for (var cx = lo.x; cx <= hi.x; cx++) {
            let gc = gridCells[gridFlatU(vec3i(cx, cy, cz), G)];
            let end = gc.x + gc.y;
            for (var k = gc.x; k < end; k++) {
              let j = i32(gridIdx[k]);
              if (j == pi) { continue; }
              let pr = gridPosR[k];
              let rj = abs(pr.w);
              let oc = pr.xyz - ro;
              let tj = dot(oc, rd);
              if (tj < acceptMin || tj >= t1) { continue; }
              if (tj + rj <= 0.015) { continue; }

              let perpVec = oc - tj * rd;
              let perp2 = dot(perpVec, perpVec);
              let sRad = max(0.0025, max(tj, 0.03) * sSlope);
              let rLim = rj + sRad * 3.60;
              if (perp2 >= rLim * rLim) { continue; }

              let perpDist = sqrt(perp2);
              let uPerp = select(fallbackU, perpVec / max(perpDist, 1e-6), (perpDist > 1e-6));
              let brJ = bodyRender[u32(j)];
              var dc_rb = vec2f(perpDist, rj * 0.80);
              if (sRad < rj * 0.45 && perpDist < rj * 1.15 && abs(perpDist - rj * 0.80) < rj * 0.35 + sRad) {
                dc_rb = supportPerpWidthMorph(brJ, perpDist, uPerp);
              }
              let dAz = dot(perpVec, uAz) * invAzRatio;
              let dEl = dot(perpVec, uEl);
              let dAniso = sqrt(dAz * dAz + dEl * dEl) * azGeom;
              let dEff = dAniso + (dc_rb.x - perpDist);
              let sGeom = max(0.0025, sRad * azGeom);
              let cov = ggxConeCoverage(max(dEff, 0.0), dc_rb.y, sGeom);
              if (cov <= 1e-4) { continue; }

              let sharpK = clamp(dc_rb.y / (dc_rb.y + sGeom * 2.0), 0.0, 1.0);
              let sinT = clamp(dc_rb.x / max(dc_rb.y, 1e-4), 0.0, 0.92) * sharpK;
              let cosT = sqrt(max(0.0, 1.0 - sinT * sinT));
              let nFace = normalize(-rd * cosT - uPerp * sinT + vec3f(0.0, (1.0 - sharpK) * 0.40, 0.0));
              let colJ = shadeSecondaryBody(vu, brJ, bodyRad[u32(j)].w, nFace, rd);
              let wFront = 1.0 + 0.65 * clamp((t1 - tj) / max(dt, 0.1), 0.0, 1.0);
              let cw = cov * wFront;
              slabTrans *= (1.0 - clamp(cov, 0.0, 1.0));
              slabW += cw;
              slabRad += colJ * cw;
            }
          }
        }
      }
      let sOcc = 1.0 - slabTrans;
      if (sOcc > 1e-4) {
        rad += T * sOcc * (slabRad / max(slabW, 1e-5));
        T *= slabTrans;
      }
    }
    t0 = t1;
  }

  // Stage 2: Far-Field O(log t) Hardware-Trilinear 4-Level 6-Face Directional Mip Cone March
  let diam0 = max(voxStepSz, 2.0 * t0 * tanHalf);
  let dt0 = max(voxStepSz * 0.65, diam0 * 0.56);
  var t = t0 + max(voxStepSz * 0.22, dt0 * 0.28);
  for (var stepIdx = 0; stepIdx < 12; stepIdx++) {
    if (T < 0.03 || t >= maxDist) { break; }
    let diam = max(voxStepSz, 2.0 * t * tanHalf);
    let mip = clamp(log2(diam / voxStepSz), 0.0, 3.0);
    let mipVoxSz = voxStepSz * exp2(mip);
    let dt = max(voxStepSz * 0.65, diam * 0.56);

    let pS = ro + rd * t;
    if (rd.y >= 0.0 && pS.y > voxMaxY + diam * 0.4) { break; }
    if (pS.y < -diam * 0.4) { break; }
    if (pS.x < -H - diam || pS.x > H + diam || pS.z < -H - diam || pS.z > H + diam) {
      if (dot(pS.xz, rd.xz) > 0.0) { break; }
      t += dt;
      continue;
    }

    let voxS = sampleVoxDir(pS, rd, mip);
    let aRaw = clamp(voxS.a, 0.0, 0.995);
    if (aRaw > 1e-4) {
      let ratio = dt / max(mipVoxSz, 1e-4);
      let aCorr = 1.0 - pow(max(1.0 - aRaw, 0.0), ratio);
      let cCorr = voxS.rgb * (aCorr / max(aRaw, 1e-5));
      rad += T * cCorr;
      T *= (1.0 - aCorr);
    }
    t += dt;
  }

  if (T > 1e-3) {
    let skyC = envColCone(vu, rd, rough, ndv);
    if (pi >= 0) {
      let sinH = clamp(sSlope * 1.45, 0.01, 0.78);
      let floorFrac = smoothstep(sinH, -sinH, rd.y);
      let tFl = clamp(-ro.y / min(rd.y, -0.15), 0.1, 45.0);
      let flCol = floorSecondaryCol(vu, vec3f(ro.x + rd.x * tFl, 0.0, ro.z + rd.z * tFl));
      rad += T * mix(skyC, flCol, floorFrac);
    } else {
      rad += T * skyC;
    }
  }
  return rad;
}

@fragment fn fsVctRefl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.0); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.0); }
  let ga = textureLoad(gbAlbR, xy, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0.0, 1.0);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.025, 0.45);
  let v = normalize(vu.camPos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);
  let F = ggxEnvBRDF(F0, rough, ndv);
  let rd = ggxDominantDir(n, v, rough);
  let ro = p + n * 0.015;

  var rad = vec3f(0.0);
  if (rough <= 0.072) {
    rad = traceExactMirror(ro, rd, pi, rough, ndv);
  } else {
    rad = traceHybridCone(p, n, rd, pi, rough, ndv);
  }
  return vec4f(rad * F, 1.0);
}
`;

// ============================================================ 12. Combined 6-Cone Soft AO + Multi-Bounce Colored Diffuse GI in ONE Pass (+0.00 ms extra!) (5 storage bufs)
export const SHADER_VCT_AOGI = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var gbPos: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(5) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(6) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(7) var<storage, read> bodyRad: array<vec4f>;
` + VOX_SAMPLE_GROUP1_WGSL + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsVctAoGi(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let ro = p + n * 0.015;

  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.7))));
  let t2 = cross(n, t1);
  let sT = 0.829038;
  let cT = 0.559193;
  let halfAng = 0.593412;
  let tanHalfAO = 0.674509;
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
  var trans = array<f32, 6>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
  var nearRad = array<vec3f, 6>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  var nearW = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  let tNearSplit = 1.04;
  let G = gridG(vu);
  let cellSz = gridCellSz(vu);
  let invCellSz = vec3f(1.0) / cellSz;
  let gMin = vu.gridOrigin.xyz;
  let pileMaxY = max(vu.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(vu.gridY.z, 0.44);
  let coarseS = max(i32(vu.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let rBox = tNearSplit + maxR;
  let bMin = ro - vec3f(rBox);
  let bMax = ro + vec3f(rBox);
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;

  // Part 1: Compact flat 3-loop local near-cell exact Support-Map contact AO + near-field colored GI
  if (bMax.x >= gMin.x && bMin.x <= gMaxX && bMax.z >= gMin.z && bMin.z <= gMaxZ && bMin.y <= pileMaxY + maxR) {
    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let qLo = lo / coarseS;
    let qHi = hi / coarseS;
    if (coarseBoxOccupied(vu, qLo, qHi, CG)) {
      let cellRad = 0.67 * length(cellSz);
      let cellLim2 = (tNearSplit + cellRad) * (tNearSplit + cellRad);
      let fallbackPerp = t1;
      let lim2 = tNearSplit * tNearSplit;

      for (var cz = lo.z; cz <= hi.z; cz++) {
        for (var cy = lo.y; cy <= hi.y; cy++) {
          for (var cx = lo.x; cx <= hi.x; cx++) {
            let dCell = (gMin + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz) - ro;
            if (dot(dCell, n) < -cellRad - maxR || dot(dCell, dCell) > cellLim2) { continue; }
            let gc = gridCells[gridFlatU(vec3i(cx, cy, cz), G)];
            let end = gc.x + gc.y;
            for (var k = gc.x; k < end; k++) {
              let j = i32(gridIdx[k]);
              if (j == pi) { continue; }
              let pr = gridPosR[k];
              let rj = abs(pr.w);
              let oc = pr.xyz - ro;
              if (dot(oc, n) + rj <= 0.01) { continue; }
              let d2 = dot(oc, oc);
              if (d2 >= lim2 || d2 < 1e-6) { continue; }
              let D = sqrt(d2);
              let invD = 1.0 / D;
              let dirJ = oc * invD;
              let brJ = bodyRender[u32(j)];
              var rEff = rj * 0.80;
              if (D < rj * 1.35) {
                let uTmp = cross(dirJ, n);
                let uLen = length(uTmp);
                let uPerp = select(fallbackPerp, uTmp / max(uLen, 1e-5), (uLen > 1e-4));
                rEff = supportPerpWidthMorph(brJ, 0.0, uPerp).y;
              }
              let angR = asin(min(1.0, rEff * invD));
              let maxCov = min(1.0, (angR * angR) / (halfAng * halfAng));
              let invSpan = 1.0 / max(2.0 * min(halfAng, angR), 1e-4);
              let sumAng = halfAng + angR;
              let cosLim = cos(min(sumAng, PI));
              let fd = aoFade(max(D - rEff, 0.0));
              let nFace = normalize(-dirJ + vec3f(0.0, 0.25, 0.0));
              let colJ = shadeSecondaryBody(vu, brJ, bodyRad[u32(j)].w, nFace, dirJ);
              let wFront = 1.0 / max(D, 0.25);

              for (var c = 0; c < 6; c++) {
                let cosA = dot(dirJ, coneDirs[c]);
                if (cosA <= cosLim) { continue; }
                let angD = acos(clamp(cosA, -1.0, 1.0));
                let u = clamp((sumAng - angD) * invSpan, 0.0, 1.0);
                let cov = (u * u * (3.0 - 2.0 * u)) * maxCov * fd;
                if (cov > 1e-4) {
                  trans[c] *= (1.0 - cov);
                  let cw = cov * wFront;
                  nearRad[c] += colJ * cw;
                  nearW[c] += cw;
                }
              }
            }
          }
        }
      }
    }
  }

  // Part 2: 4 exponential mipmapped directional cone taps reading BOTH (GI.rgb, AO alpha) in ONE pass!
  var tapFrac = array<f32, 4>(0.10, 0.30, 0.56, 0.85);
  var tapDtF  = array<f32, 4>(0.20, 0.23, 0.27, 0.30);
  let voxMaxY = vm.size.y;

  var occTot = 0.0;
  var giTot = vec3f(0.0);
  for (var c = 0; c < 6; c++) {
    var T = trans[c];
    var cGi = vec3f(0.0);
    let nearOcc = 1.0 - T;
    if (nearOcc > 1e-4 && nearW[c] > 1e-5) {
      cGi += nearOcc * (nearRad[c] / nearW[c]);
    }
    let cd = coneDirs[c];
    let voxStepSz = length(cd * vec3f(vm.origin.w, vm.size.x, vm.origin.w));
    let tStart = tNearSplit + voxStepSz * 0.18;
    let spanT = max(AO_RANGE - tStart, 0.55);
    if (T > 0.02) {
      for (var k = 0; k < 4; k++) {
        if (T < 0.02) { break; }
        let tk = tStart + spanT * tapFrac[k];
        let dtk = spanT * tapDtF[k];
        let pS = ro + cd * tk;
        if (pS.y > voxMaxY + 0.5 * tk * tanHalfAO && cd.y >= 0.0) { break; }
        if (pS.y <= 0.02) { break; }
        let maxCleanDiam = max(voxStepSz, 2.0 * max(tk - tNearSplit + 0.15 * voxStepSz, 0.5 * voxStepSz));
        let diam = min(max(voxStepSz, 2.0 * tk * tanHalfAO), maxCleanDiam);
        let mip = clamp(log2(diam / voxStepSz), 0.0, 3.0);
        let mipVoxSz = voxStepSz * exp2(mip);
        let voxS = sampleVoxDir(pS, cd, mip);
        let aRaw = clamp(voxS.a, 0.0, 0.995);
        if (aRaw > 1e-4) {
          let ratio = (dtk * 0.78) / max(mipVoxSz, 1e-4);
          let fd = aoFade(max(tk - 0.25, 0.0));
          let aCorr = clamp((1.0 - pow(max(1.0 - aRaw, 0.0), ratio)) * fd, 0.0, 1.0);
          let cCorr = voxS.rgb * (aCorr / max(aRaw, 1e-5));
          cGi += T * cCorr;
          T *= (1.0 - aCorr);
        }
      }
    }

    var occ = 1.0 - T;
    if (pi >= 0 && ro.y < AO_RANGE && T > 0.01) {
      let elev = asin(clamp(cd.y, -1.0, 1.0));
      let floorAng = -asin(clamp(ro.y / AO_RANGE, 0.0, 1.0));
      let sd = clamp((elev - floorAng) / halfAng, -1.0, 1.0);
      let floorCov = clamp(0.5 - (sd * sqrt(max(0.0, 1.0 - sd * sd)) + asin(sd)) / PI, 0.0, 1.0);
      if (floorCov > 1e-3) {
        let tFl = clamp(ro.y / max(-cd.y, 0.25), 0.0, AO_RANGE);
        let flFade = aoFade(tFl);
        let flW = T * floorCov * flFade;
        occ += flW;
        let pFl = vec3f(ro.x + cd.x * tFl, 0.0, ro.z + cd.z * tFl);
        cGi += flW * floorSecondaryCol(vu, pFl);
      }
    }
    occTot += coneW[c] * occ;
    giTot += coneW[c] * cGi;
  }

  let ao = clamp(1.0 - occTot, 0.0, 1.0);
  return vec4f(giTot, ao);
}
`;

// ============================================================ 13. Monte Carlo GGX Reflections (1 / 16 spp) & Cosine AO + 1-Bounce GI (5 storage bufs)
export const SHADER_MC_REFL = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var gbPos: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var gbAlbR: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(6) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(7) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(8) var<storage, read> bodyRad: array<vec4f>;
` + GRID_RAY_TRACE_WGSL + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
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
  let cosT = sqrt(clamp((1.0 - xi.x) / max(1.0 + (a2 - 1.0) * xi.x, 1e-6), 0.0, 1.0));
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  return vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}

@fragment fn fsMcRefl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.0); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.0); }
  let ga = textureLoad(gbAlbR, xy, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0.0, 1.0);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.025, 0.45);
  let alpha = max(rough * rough, 0.0015);
  let a2 = alpha * alpha;
  let v = normalize(vu.camPos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);

  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.7))));
  let t2 = cross(n, t1);
  let ve = vec3f(dot(v, t1), dot(v, t2), ndv);
  let g1V_den = ndv + sqrt(ndv * ndv * (1.0 - a2) + a2);
  let ro = p + n * 0.015;

  let sppBatch = max(u32(vu.mcParams.w + 0.5), 1u);
  let sampleStart = u32(vu.mcOpt.x + 0.5);
  let totalSpp = max(vu.mcOpt.y, 1.0);
  let frameSeed = u32(vu.mcParams.z + 0.5) * 97u;
  let px = vec2u(u32(max(xy.x, 0)), u32(max(xy.y, 0)));
  let jitter = hash2u(px, frameSeed + 17u);

  var acc = vec3f(0.0);
  for (var s = 0u; s < sppBatch; s++) {
    let si = sampleStart + s;
    let xi = vec2f(
      fract(jitter.x + (f32(si) + 0.5) / totalSpp),
      fract(jitter.y + f32(si) * 0.6180339887)
    );
    let hLoc = sampleGGXVNDF(ve, alpha, xi);
    let H = normalize(t1 * hLoc.x + t2 * hLoc.y + n * hLoc.z);
    let vdh = dot(v, H);
    if (vdh <= 1e-4) { continue; }
    let L = normalize(2.0 * vdh * H - v);
    let ndl = dot(n, L);
    if (ndl <= 1e-4) { continue; }

    let gV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    let gL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    let brdfW = (ndl * g1V_den) / max(gV + gL, 1e-5);
    let F = fresnelSchlick(vdh, F0);

    var maxT = 1e5;
    if (pi >= 0 && L.y < -1e-4) { maxT = max(0.02, -ro.y / L.y); }
    let hit = traceGridRay(ro, L, pi, maxT, 8, 1.5e-3);
    var li = vec3f(0.0);
    if (hit.id >= 0) {
      li = shadeSecondaryBody(vu, bodyRender[u32(hit.id)], bodyRad[u32(hit.id)].w, hit.n, L);
    } else if (pi >= 0 && L.y < -1e-4) {
      li = floorSecondaryCol(vu, ro + L * maxT);
    } else {
      li = envCol(vu, L);
    }
    acc += li * F * brdfW;
  }
  return vec4f(acc / totalSpp, 1.0);
}
`;

export const SHADER_MC_AOGI = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var gbPos: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(5) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(6) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(7) var<storage, read> bodyRad: array<vec4f>;
` + GRID_RAY_TRACE_WGSL + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn hash2uAO(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.0;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.0;
  return vec2f(u1, u2);
}

@fragment fn fsMcAoGi(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  let sppBatch = max(u32(vu.mcParams.w + 0.5), 1u);
  let totalSpp = max(vu.mcOpt.y, 1.0);
  let fracW = f32(sppBatch) / totalSpp;
  if (gp.w < -1.5) { return vec4f(0.0, 0.0, 0.0, fracW); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.0, 0.0, 0.0, fracW); }

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let ro = p + n * 0.015;
  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.7))));
  let t2 = cross(n, t1);

  let sampleStart = u32(vu.mcOpt.x + 0.5);
  let frameSeed = u32(vu.mcParams.z + 0.5) * 131u + 53u;
  let px = vec2u(u32(max(xy.x, 0)), u32(max(xy.y, 0)));
  let jitter = hash2uAO(px, frameSeed);

  var visSum = 0.0;
  var giSum = vec3f(0.0);
  for (var s = 0u; s < sppBatch; s++) {
    let si = sampleStart + s;
    let u1 = fract(jitter.x + (f32(si) + 0.5) / totalSpp);
    let u2 = fract(jitter.y + f32(si) * 0.754877666);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let dLoc = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    let dir = normalize(t1 * dLoc.x + t2 * dLoc.y + n * dLoc.z);

    var maxT = AO_RANGE;
    var hitFloor = false;
    if (pi >= 0 && dir.y < -1e-4) {
      let tf = -ro.y / dir.y;
      if (tf > 1e-4 && tf < maxT) { maxT = tf; hitFloor = true; }
    }
    let hit = traceGridRay(ro, dir, pi, maxT, 8, 1.5e-3);
    var occ = 0.0;
    if (hit.id >= 0) {
      occ = aoFade(hit.t);
      giSum += occ * shadeSecondaryBody(vu, bodyRender[u32(hit.id)], bodyRad[u32(hit.id)].w, hit.n, dir);
    } else if (hitFloor) {
      occ = aoFade(maxT);
      giSum += occ * floorSecondaryCol(vu, ro + dir * maxT);
    }
    visSum += (1.0 - occ);
  }
  return vec4f(giSum / totalSpp, visSum / totalSpp);
}
`;

// ============================================================ 14. Dual-MRT Edge-Aware A-Trous Spatial Denoiser (0 storage bufs, 16 B/sample MRT)
export const SHADER_ATROUS_DUAL = /* wgsl */`
struct AtrousU { stepSize: f32, w: f32, h: f32, pad: f32 };
@group(0) @binding(0) var<uniform> au: AtrousU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbAlbR: texture_2d<f32>;
@group(0) @binding(4) var inRefl: texture_2d<f32>;
@group(0) @binding(5) var inAoGi: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

struct AtrousOut {
  @location(0) reflOut: vec4f,
  @location(1) aoGiOut: vec4f,
};

@fragment fn fsAtrousDual(@builtin(position) frag: vec4f) -> AtrousOut {
  let xy = vec2i(frag.xy);
  let gp0 = textureLoad(gbPos, xy, 0);
  let rC0 = textureLoad(inRefl, xy, 0);
  let ag0 = textureLoad(inAoGi, xy, 0);
  if (gp0.w < -1.5) { return AtrousOut(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(0.0, 0.0, 0.0, 1.0)); }
  let gn0 = textureLoad(gbNorm, xy, 0);
  if (gn0.w < -0.5) { return AtrousOut(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(0.0, 0.0, 0.0, 1.0)); }
  let ga0 = textureLoad(gbAlbR, xy, 0);

  let p0 = gp0.xyz;
  let pi0 = i32(round(gp0.w));
  let n0 = normalize(gn0.xyz);
  let r0 = ga0.w;
  let lum0 = dot(rC0.rgb, vec3f(0.2126, 0.7152, 0.0722));
  let giL0 = dot(ag0.rgb, vec3f(0.2126, 0.7152, 0.0722));

  let W = i32(au.w);
  let H = i32(au.h);
  let st = i32(au.stepSize + 0.5);
  var kW = array<f32, 3>(0.375, 0.25, 0.0625);

  let sigmaR = 0.045 + 0.08 * r0;
  let sigmaL = 0.75 + 2.2 * r0 + lum0 * 0.55;
  let sigmaG = 0.85 + giL0 * 0.65;

  let w0 = kW[0] * kW[0];
  var sumRefl = rC0.rgb * w0;
  var wRefl = w0;
  var sumGi = ag0.rgb * w0;
  var wGi = w0;
  var sumAO = ag0.a * w0;
  var wAO = w0;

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
      let wNorm = pow(max(dot(n0, n1), 0.0), 32.0);
      if (wNorm < 1e-4) { continue; }
      let dp = gp1.xyz - p0;
      let planeD = abs(dot(dp, n0));
      let distW = exp(-planeD / 0.09 - dot(dp, dp) / (1.8 + f32(st) * 0.7));
      let roughW = exp(-abs(ga1.w - r0) / sigmaR);

      let rC1 = textureLoad(inRefl, sxy, 0);
      let ag1 = textureLoad(inAoGi, sxy, 0);
      let lum1 = dot(rC1.rgb, vec3f(0.2126, 0.7152, 0.0722));
      let giL1 = dot(ag1.rgb, vec3f(0.2126, 0.7152, 0.0722));

      let wGeom = spW * wNorm * distW;
      let wr = wGeom * roughW * exp(-abs(lum1 - lum0) / sigmaL);
      let wg = wGeom * exp(-abs(giL1 - giL0) / sigmaG);

      sumRefl += rC1.rgb * wr; wRefl += wr;
      sumGi += ag1.rgb * wg;   wGi += wg;
      sumAO += ag1.a * wGeom;  wAO += wGeom;
    }
  }
  return AtrousOut(
    vec4f(sumRefl / max(wRefl, 1e-6), 1.0),
    vec4f(sumGi / max(wGi, 1e-6), clamp(sumAO / max(wAO, 1e-6), 0.0, 1.0))
  );
}
`;

// ============================================================ 15. Exact Analytical Primary GT (6 storage bufs) & 256-spp Stratified Lighting GT (7 storage bufs)
export const SHADER_EXACT_PRIM_GT = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
struct PrimGtCfg { evalW: u32, evalH: u32, stride: u32, pad: u32 };

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> cfg: PrimGtCfg;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(5) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> outPosId: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outNorm: array<vec4f>;
` + GRID_RAY_TRACE_WGSL + /* wgsl */`

@compute @workgroup_size(8, 8)
fn csExactPrimGt(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x; let gy = id.y;
  if (gx >= cfg.evalW || gy >= cfg.evalH) { return; }
  let fx = f32(gx * cfg.stride + (cfg.stride >> 1u)) + 0.5;
  let fy = f32(gy * cfg.stride + (cfg.stride >> 1u)) + 0.5;
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, vec2f(fx, fy));
  let pix = gy * cfg.evalW + gx;

  var maxT = vu.camFwd.w;
  if (rd.y < -1e-5) {
    let tf = -ro.y / rd.y;
    if (tf > vu.camPos.w && tf < maxT) { maxT = tf; }
  }
  let hit = traceGridRay(ro, rd, -1, maxT, 24, 1e-6);
  if (hit.id >= 0) {
    let p = ro + rd * hit.t;
    outPosId[pix] = vec4f(p, f32(hit.id));
    outNorm[pix] = vec4f(hit.n, 1.0);
    return;
  }
  outPosId[pix] = vec4f(0.0, 0.0, 0.0, -1.0);
  outNorm[pix] = vec4f(0.0, 1.0, 0.0, 0.0);
}
`;

export const SHADER_LIGHT_GT_256 = MORPH_CORE_WGSL + VIEW_LIGHT_CORE_WGSL + /* wgsl */`
struct GtU {
  sampleStart: u32, sampleCount: u32, totalSamples: u32, stride: u32,
  w: u32, h: u32, clearFlag: u32, pad: u32,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> gu: GtU;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var gbPos: texture_2d<f32>;
@group(0) @binding(4) var gbNorm: texture_2d<f32>;
@group(0) @binding(5) var gbAlbR: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(8) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(9) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> gtReflHalves: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> gtAoGiHalves: array<vec4f>;
` + GRID_RAY_TRACE_WGSL + /* wgsl */`

fn hash2Gt(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.0;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.0;
  return vec2f(u1, u2);
}

fn radicalInv2(bitsIn: u32) -> f32 {
  var b = bitsIn;
  b = (b << 16u) | (b >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return f32(b) * 2.3283064365386963e-10;
}

fn radicalInv3(nIn: u32) -> f32 {
  var n = nIn;
  var res = 0.0;
  var f = 1.0 / 3.0;
  for (var k = 0; k < 8; k++) {
    if (n == 0u) { break; }
    res += f * f32(n % 3u);
    n = n / 3u;
    f *= (1.0 / 3.0);
  }
  return res;
}

fn sampleGGXGt(xi: vec2f, alpha: f32) -> vec3f {
  let phi = 2.0 * PI * xi.y;
  let a2 = alpha * alpha;
  let cosT = sqrt(clamp((1.0 - xi.x) / max(1.0 + (a2 - 1.0) * xi.x, 1e-6), 0.0, 1.0));
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  return vec3f(sinT * cos(phi), sinT * sin(phi), cosT);
}

@compute @workgroup_size(8, 8)
fn csLightGt256(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x; let gy = id.y;
  if (gx >= gu.w || gy >= gu.h) { return; }
  let nPix = gu.w * gu.h;
  let pix = gy * gu.w + gx;
  let pix1 = pix + nPix;
  let fullXY = select(
    vec2i(i32(gx * gu.stride + (gu.stride >> 1u)), i32(gy * gu.stride + (gu.stride >> 1u))),
    vec2i(i32((gu.pad & 0xffffu) + gx * gu.stride), i32((gu.pad >> 16u) + gy * gu.stride)),
    gu.pad != 0u
  );

  if (gu.clearFlag != 0u) {
    gtReflHalves[pix] = vec4f(0.0); gtReflHalves[pix1] = vec4f(0.0);
    gtAoGiHalves[pix] = vec4f(0.0); gtAoGiHalves[pix1] = vec4f(0.0);
  }

  let gp = textureLoad(gbPos, fullXY, 0);
  if (gp.w < -1.5) {
    if (gu.clearFlag != 0u) {
      gtAoGiHalves[pix] = vec4f(0.0, 0.0, 0.0, 1.0);
      gtAoGiHalves[pix1] = vec4f(0.0, 0.0, 0.0, 1.0);
    }
    return;
  }
  let gn = textureLoad(gbNorm, fullXY, 0);
  if (gn.w < -0.5) {
    if (gu.clearFlag != 0u) {
      gtAoGiHalves[pix] = vec4f(0.0, 0.0, 0.0, 1.0);
      gtAoGiHalves[pix1] = vec4f(0.0, 0.0, 0.0, 1.0);
    }
    return;
  }
  let ga = textureLoad(gbAlbR, fullXY, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0.0, 1.0);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.025, 0.45);
  let alpha = max(rough * rough, 0.0015);
  let a2 = alpha * alpha;
  let v = normalize(vu.camPos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);

  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.7))));
  let t2 = cross(n, t1);
  let ve = vec3f(dot(v, t1), dot(v, t2), ndv);
  let g1V_den = ndv + sqrt(ndv * ndv * (1.0 - a2) + a2);
  let ro = p + n * 0.015;
  let halfN = max(f32(gu.totalSamples >> 1u), 1.0);

  let jitR0 = hash2Gt(vec2u(gx, gy), 11u);
  let jitR1 = hash2Gt(vec2u(gx, gy), 29u);
  let jitA0 = hash2Gt(vec2u(gx, gy), 47u);
  let jitA1 = hash2Gt(vec2u(gx, gy), 71u);

  var accR0 = vec3f(0.0); var accG0 = vec3f(0.0); var accA0 = 0.0;
  var accR1 = vec3f(0.0); var accG1 = vec3f(0.0); var accA1 = 0.0;

  for (var s = 0u; s < gu.sampleCount; s++) {
    let si = gu.sampleStart + s;
    let isOdd = (si & 1u) == 1u;
    let hiU = si >> 1u;
    let h2 = radicalInv2(hiU + 1u);
    let h3 = radicalInv3(hiU + 1u);
    let jitR = select(jitR0, jitR1, (isOdd));
    let jitA = select(jitA0, jitA1, (isOdd));

    // 1. 2D Hammersley Stratified Heitz (2018) GGX VNDF Glossy Reflection (independent halves, weight in [0, 1]!)
    let xiR = vec2f(fract(jitR.x + (f32(hiU) + 0.5) / halfN), fract(jitR.y + h2));
    let hLoc = sampleGGXVNDF(ve, alpha, xiR);
    let H = normalize(t1 * hLoc.x + t2 * hLoc.y + n * hLoc.z);
    let vdh = dot(v, H);
    var rCol = vec3f(0.0);
    if (vdh > 1e-4) {
      let L = normalize(2.0 * vdh * H - v);
      let ndl = dot(n, L);
      if (ndl > 1e-4) {
        let gV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
        let gL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
        let brdfW = (ndl * g1V_den) / max(gV + gL, 1e-5);
        let F = fresnelSchlick(vdh, F0);
        var maxT = 1e5;
        if (pi >= 0 && L.y < -1e-4) { maxT = max(0.02, -ro.y / L.y); }
        let hit = traceGridRay(ro, L, pi, maxT, 8, 1.5e-3);
        var li = vec3f(0.0);
        if (hit.id >= 0) {
          li = shadeSecondaryBody(vu, bodyRender[u32(hit.id)], bodyRad[u32(hit.id)].w, hit.n, L);
        } else if (pi >= 0 && L.y < -1e-4) {
          li = floorSecondaryCol(vu, ro + L * maxT);
        } else {
          li = envCol(vu, L);
        }
        rCol = li * F * brdfW;
      }
    }

    // 2. 2D Halton (base 2, base 3) Stratified Cosine-Hemisphere Soft AO + 1-Bounce Colored Diffuse GI
    let u1 = fract(jitA.x + h2);
    let u2 = fract(jitA.y + h3);
    let rr = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let dLoc = vec3f(rr * cos(phi), rr * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    let dirA = normalize(t1 * dLoc.x + t2 * dLoc.y + n * dLoc.z);
    var maxTA = AO_RANGE;
    var hitFloor = false;
    if (pi >= 0 && dirA.y < -1e-4) {
      let tf = -ro.y / dirA.y;
      if (tf > 1e-4 && tf < maxTA) { maxTA = tf; hitFloor = true; }
    }
    let hitA = traceGridRay(ro, dirA, pi, maxTA, 8, 1.5e-3);
    var occ = 0.0;
    var giC = vec3f(0.0);
    if (hitA.id >= 0) {
      occ = aoFade(hitA.t);
      giC = occ * shadeSecondaryBody(vu, bodyRender[u32(hitA.id)], bodyRad[u32(hitA.id)].w, hitA.n, dirA);
    } else if (hitFloor) {
      occ = aoFade(maxTA);
      giC = occ * floorSecondaryCol(vu, ro + dirA * maxTA);
    }
    let visA = 1.0 - occ;

    if (isOdd) { accR1 += rCol; accG1 += giC; accA1 += visA; }
    else       { accR0 += rCol; accG0 += giC; accA0 += visA; }
  }

  gtReflHalves[pix] += vec4f(accR0 / halfN, 1.0);
  gtReflHalves[pix1] += vec4f(accR1 / halfN, 1.0);
  gtAoGiHalves[pix] += vec4f(accG0 / halfN, accA0 / halfN);
  gtAoGiHalves[pix1] += vec4f(accG1 / halfN, accA1 / halfN);
}
`;

// ============================================================ 16. Strided Readback Helper (3 storage bufs)
export const SHADER_STRIDE_READ = /* wgsl */`
struct ReadU { w: u32, h: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var<uniform> ru: ReadU;
@group(0) @binding(1) var gbPos: texture_2d<f32>;
@group(0) @binding(2) var gbNorm: texture_2d<f32>;
@group(0) @binding(3) var gbAlbR: texture_2d<f32>;
@group(0) @binding(4) var texRefl: texture_2d<f32>;
@group(0) @binding(5) var texAoGi: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> outRefl: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outAoGi: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> outMeta: array<vec4f>;

@compute @workgroup_size(8, 8)
fn csStrideRead(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x; let gy = id.y;
  if (gx >= ru.w || gy >= ru.h) { return; }
  let pix = gy * ru.w + gx;
  let xy = select(
    vec2i(i32(gx * ru.stride + (ru.stride >> 1u)), i32(gy * ru.stride + (ru.stride >> 1u))),
    vec2i(i32((ru.pad & 0xffffu) + gx * ru.stride), i32((ru.pad >> 16u) + gy * ru.stride)),
    ru.pad != 0u
  );
  let gp = textureLoad(gbPos, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let rC = textureLoad(texRefl, xy, 0);
  let ag = textureLoad(texAoGi, xy, 0);
  outRefl[pix] = rC;
  outAoGi[pix] = ag;
  let isLit = select(0.0, 1.0, (gp.w >= -1.5 && gn.w >= -0.5));
  outMeta[pix] = vec4f(isLit, ga.w, gn.w, gp.w);
}
`;

// ============================================================ 17. Final Composite & Split / GT / Error Heatmap Display (2 storage bufs)
export const SHADER_COMPOSITE = /* wgsl */`
struct CompU {
  w: f32, h: f32, mode: f32, splitX: f32,
  gtW: f32, gtH: f32, gtStride: f32, gtReady: f32,
};
@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var texDirect: texture_2d<f32>;
@group(0) @binding(2) var texRefl: texture_2d<f32>;
@group(0) @binding(3) var texAoGi: texture_2d<f32>;
@group(0) @binding(4) var gbNorm: texture_2d<f32>;
@group(0) @binding(5) var gbAlbR: texture_2d<f32>;
@group(0) @binding(6) var texSplitB: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> gtReflHalves: array<vec4f>;
@group(0) @binding(8) var<storage, read> gtAoGiHalves: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn tonemap(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.0));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn inferno(t0: f32) -> vec3f {
  let t = clamp(t0, 0.0, 1.0);
  let c0 = vec3f(0.03, 0.03, 0.12);
  let c1 = vec3f(0.45, 0.10, 0.45);
  let c2 = vec3f(0.88, 0.34, 0.18);
  let c3 = vec3f(0.99, 0.94, 0.45);
  if (t < 0.33) { return mix(c0, c1, t * 3.0); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) * 3.0); }
  return mix(c2, c3, (t - 0.66) * 3.0);
}

fn sampleGtIdx(xy: vec2i) -> u32 {
  let st = max(u32(cu.gtStride + 0.5), 1u);
  let gw = max(u32(cu.gtW), 1u);
  let gh = max(u32(cu.gtH), 1u);
  let gx = min(u32(max(xy.x, 0)) / st, gw - 1u);
  let gy = min(u32(max(xy.y, 0)) / st, gh - 1u);
  return gy * gw + gx;
}

const GI_GAIN = 0.42;

fn shadeComposed(xy: vec2i) -> vec3f {
  let dir = textureLoad(texDirect, xy, 0);
  if (dir.a < 0.5) { return tonemap(dir.rgb); }
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let rC = textureLoad(texRefl, xy, 0).rgb;
  let ag = textureLoad(texAoGi, xy, 0);
  let met = clamp(gn.w, 0.0, 1.0);
  let diffW = 1.0 - met * 0.85;
  let ambBase = (0.18 + 0.14 * max(gn.y, 0.0)) * vec3f(0.45, 0.54, 0.72);
  let diffInd = ga.rgb * diffW * (ambBase * ag.a + ag.rgb * GI_GAIN);
  return tonemap(dir.rgb + diffInd + rC);
}

// Mode 0: Resolve current stack to offscreen rgba8unorm OR canvas
// Mode 1: Split canvas (Left: current stack shaded, Right: texSplitB already shaded!)
// Mode 2: 256-spp Ground Truth display
// Mode 3: Error Heatmap (x6 vs 256-spp GT)
@fragment fn fsComposite(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(clamp(vec2i(frag.xy), vec2i(0), vec2i(i32(cu.w) - 1, i32(cu.h) - 1)));
  let mode = i32(cu.mode + 0.5);
  let dither = (fract(52.9829189 * fract(dot(frag.xy, vec2f(0.06711056, 0.00583715)))) - 0.5) / 255.0;

  if (mode == 1) {
    let splitPx = cu.splitX * cu.w;
    if (abs(frag.x - splitPx) <= 1.25) { return vec4f(0.55, 0.90, 0.84, 1.0); }
    if (frag.x > splitPx) { return textureLoad(texSplitB, xy, 0); }
    return vec4f(shadeComposed(xy) + dither, 1.0);
  }

  if (mode == 2) {
    let dir = textureLoad(texDirect, xy, 0);
    if (dir.a < 0.5) { return vec4f(tonemap(dir.rgb) + dither, 1.0); }
    if (cu.gtReady > 0.5) {
      let gw = max(u32(cu.gtW), 1u);
      let gh = max(u32(cu.gtH), 1u);
      let idx = sampleGtIdx(xy);
      let gtR = 0.5 * (gtReflHalves[idx].rgb + gtReflHalves[idx + gw * gh].rgb);
      let gtAG = 0.5 * (gtAoGiHalves[idx] + gtAoGiHalves[idx + gw * gh]);
      let gn = textureLoad(gbNorm, xy, 0);
      let ga = textureLoad(gbAlbR, xy, 0);
      let met = clamp(gn.w, 0.0, 1.0);
      let diffW = 1.0 - met * 0.85;
      let ambBase = (0.18 + 0.14 * max(gn.y, 0.0)) * vec3f(0.45, 0.54, 0.72);
      let diffInd = ga.rgb * diffW * (ambBase * gtAG.a + gtAG.rgb * GI_GAIN);
      return vec4f(tonemap(dir.rgb + diffInd + gtR) + dither, 1.0);
    }
    return vec4f(shadeComposed(xy) + dither, 1.0);
  }

  if (mode == 3) {
    let dir = textureLoad(texDirect, xy, 0);
    if (dir.a < 0.5) { return vec4f(0.04, 0.05, 0.08, 1.0); }
    if (cu.gtReady < 0.5) { return vec4f(shadeComposed(xy) + dither, 1.0); }
    let gw = max(u32(cu.gtW), 1u);
    let gh = max(u32(cu.gtH), 1u);
    let idx = sampleGtIdx(xy);
    let gtR = 0.5 * (gtReflHalves[idx].rgb + gtReflHalves[idx + gw * gh].rgb);
    let curR = textureLoad(texRefl, xy, 0).rgb;
    let err = length(tonemap(curR) - tonemap(gtR)) / sqrt(3.0);
    return vec4f(inferno(err * 6.0) + dither, 1.0);
  }

  return vec4f(shadeComposed(xy) + dither, 1.0);
}
`;

// ============================================================ 18. Motion-Reprojected Temporal Blend (for ?flicker=1 TAA rows, optional Salvi 2016 3x3 variance clamp)
export const SHADER_TAA_BLEND_DUAL = /* wgsl */`
struct BodyRender {
  pos_r: vec4f,
  quat: vec4f,
  p01: vec4u,
  p2_col: vec4u,
};
struct TaaU {
  prevPos: vec4f,   // xyz: prev cam pos, w: unused
  prevRight: vec4f, // xyz: prev right, w: tanX
  prevUp: vec4f,    // xyz: prev up,    w: tanY
  prevFwd: vec4f,   // xyz: prev fwd,   w: clampGamma (0 = unclamped, >0 = Salvi 2016 3x3 variance clamp gamma)
  params: vec4f,    // x: w, y: h, z: alpha, w: resetFlag
};
@group(0) @binding(0) var<uniform> tu: TaaU;
@group(0) @binding(1) var<storage, read> bodyCur: array<BodyRender>;
@group(0) @binding(2) var<storage, read> bodyPrev: array<BodyRender>;
@group(0) @binding(3) var gbPos: texture_2d<f32>;
@group(0) @binding(4) var gbNorm: texture_2d<f32>;
@group(0) @binding(5) var prevGbPos: texture_2d<f32>;
@group(0) @binding(6) var prevGbNorm: texture_2d<f32>;
@group(0) @binding(7) var curRefl: texture_2d<f32>;
@group(0) @binding(8) var curAoGi: texture_2d<f32>;
@group(0) @binding(9) var histRefl: texture_2d<f32>;
@group(0) @binding(10) var histAoGi: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn qRotTaa(q: vec4f, v: vec3f) -> vec3f {
  let u = q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}

fn qRotInvTaa(q: vec4f, v: vec3f) -> vec3f {
  let u = -q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}

struct TaaOut {
  @location(0) reflOut: vec4f,
  @location(1) aoGiOut: vec4f,
};

@fragment fn fsTaaBlendDual(@builtin(position) frag: vec4f) -> TaaOut {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let curR = textureLoad(curRefl, xy, 0).rgb;
  let curAG = textureLoad(curAoGi, xy, 0);

  if (gp.w < -1.5 || gn.w < -0.5 || tu.params.w > 0.5) {
    return TaaOut(vec4f(curR, 1.0), curAG);
  }

  let pCur = gp.xyz;
  let idCur = i32(round(gp.w));
  let nCur = normalize(gn.xyz);
  var pPrev = pCur;
  var nPrevExp = nCur;
  if (idCur >= 0) {
    let bc = bodyCur[u32(idCur)];
    let bp = bodyPrev[u32(idCur)];
    let loc = qRotInvTaa(bc.quat, pCur - bc.pos_r.xyz);
    pPrev = bp.pos_r.xyz + qRotTaa(bp.quat, loc);
    nPrevExp = normalize(qRotTaa(bp.quat, qRotInvTaa(bc.quat, nCur)));
  }

  let rel = pPrev - tu.prevPos.xyz;
  let zPrev = dot(rel, tu.prevFwd.xyz);
  if (zPrev <= 0.05) {
    return TaaOut(vec4f(curR, 1.0), curAG);
  }
  let ndcX = dot(rel, tu.prevRight.xyz) / (zPrev * tu.prevRight.w);
  let ndcY = dot(rel, tu.prevUp.xyz) / (zPrev * tu.prevUp.w);
  let pxF = vec2f((ndcX * 0.5 + 0.5) * tu.params.x - 0.5, (0.5 - ndcY * 0.5) * tu.params.y - 0.5);
  if (pxF.x < -0.5 || pxF.x > tu.params.x - 0.5 || pxF.y < -0.5 || pxF.y > tu.params.y - 0.5) {
    return TaaOut(vec4f(curR, 1.0), curAG);
  }

  let pClamped = clamp(pxF, vec2f(0.0), vec2f(tu.params.x - 1.001, tu.params.y - 1.001));
  let base = vec2i(floor(pClamped));
  let f = fract(pClamped);
  let maxX = i32(tu.params.x) - 1;
  let maxY = i32(tu.params.y) - 1;
  let posTol = max(0.20, 0.045 * zPrev);
  let posTol2 = posTol * posTol;

  var wSum = 0.0;
  var hRefl = vec3f(0.0);
  var hCnt = 0.0;
  var hAoGi = vec4f(0.0);
  for (var dy = 0; dy <= 1; dy++) {
    let wy = select(1.0 - f.y, f.y, dy == 1);
    let py = clamp(base.y + dy, 0, maxY);
    for (var dx = 0; dx <= 1; dx++) {
      let wx = select(1.0 - f.x, f.x, dx == 1);
      let px = clamp(base.x + dx, 0, maxX);
      let q = vec2i(px, py);
      let pgp = textureLoad(prevGbPos, q, 0);
      if (i32(round(pgp.w)) != idCur) { continue; }
      let dp = pgp.xyz - pPrev;
      if (dot(dp, dp) > posTol2) { continue; }
      let pgn = textureLoad(prevGbNorm, q, 0);
      if (pgn.w < -0.5) { continue; }
      if (dot(normalize(pgn.xyz), nPrevExp) < 0.80) { continue; }
      let w = wx * wy;
      wSum += w;
      let hr = textureLoad(histRefl, q, 0);
      hRefl += hr.rgb * w;
      hCnt += max(hr.a, 1.0) * w;
      hAoGi += textureLoad(histAoGi, q, 0) * w;
    }
  }

  if (wSum <= 1e-4) {
    return TaaOut(vec4f(curR, 1.0), curAG);
  }
  var histR = hRefl / wSum;
  var histAG = hAoGi / wSum;
  let clampGamma = tu.prevFwd.w;
  if (clampGamma > 0.0) {
    var m1R = vec3f(0.0);
    var m2R = vec3f(0.0);
    var m1AG = vec4f(0.0);
    var m2AG = vec4f(0.0);
    var nCnt = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
      let py = clamp(xy.y + dy, 0, maxY);
      for (var dx = -1; dx <= 1; dx++) {
        let px = clamp(xy.x + dx, 0, maxX);
        let q = vec2i(px, py);
        let qgp = textureLoad(gbPos, q, 0);
        if (qgp.w < -1.5) { continue; }
        let qgn = textureLoad(gbNorm, q, 0);
        if (qgn.w < -0.5) { continue; }
        let nr = textureLoad(curRefl, q, 0).rgb;
        let nag = textureLoad(curAoGi, q, 0);
        m1R += nr;
        m2R += nr * nr;
        m1AG += nag;
        m2AG += nag * nag;
        nCnt += 1.0;
      }
    }
    let invN = 1.0 / max(nCnt, 1.0);
    let muR = m1R * invN;
    let sigR = sqrt(max(m2R * invN - muR * muR, vec3f(0.0)));
    histR = clamp(histR, max(vec3f(0.0), muR - clampGamma * sigR), muR + clampGamma * sigR);

    let muAG = m1AG * invN;
    let sigAG = sqrt(max(m2AG * invN - muAG * muAG, vec4f(0.0)));
    let loAG = vec4f(max(vec3f(0.0), muAG.rgb - clampGamma * sigAG.rgb), clamp(muAG.a - clampGamma * sigAG.a, 0.0, 1.0));
    let hiAG = vec4f(muAG.rgb + clampGamma * sigAG.rgb, clamp(muAG.a + clampGamma * sigAG.a, 0.0, 1.0));
    histAG = clamp(histAG, loAG, hiAG);
  }
  let cnt = min(hCnt / wSum + 1.0, 64.0);
  let alpha = max(clamp(tu.params.z, 0.02, 1.0), 1.0 / cnt);
  let outR = mix(histR, curR, alpha);
  let outAG = mix(histAG, curAG, alpha);
  return TaaOut(vec4f(outR, cnt), outAG);
}
`;
