// Shaders for wild/unique-morph.html (Wall 3: Unique Non-Instanced Continuously Morphing Smooth Solids + Exact Physics)
// Compares Support Maps (64 B/body unified render + collider) vs Fair GPU-Morphed Unique Triangles:
//   - tri_unique_lod  (GPU frustum cull + 3-tier dynamic LOD: 1280 / 320 / 80 tris)
//   - tri_unique_320  (320 tris / visible body, coarse accuracy tier)
//   - tri_unique_1280 (1280 tris / visible body, smooth-matched accuracy tier, chunked inside <= 90 MB arena)
//   - exact_gt        (28-iter analytical support-map ray tracer via exact G^3 grid DDA)
// Every shader stage stays strictly <= 8 storage buffers, zero WGSL reserved keywords, firstInstance = 0.

export const MORPH_CORE_WGSL = /* wgsl */`
// Exact 64-byte live render + collision state per unique morphing body (65,536 bodies = 4.19 MB total!)
struct BodyRender {
  pos_r: vec4f,    // xyz: world center (f32), w: exact conservative bounding radius (f32)
  quat: vec4f,     // xyzw: unit orientation quaternion (f32)
  p01: vec4u,      // x: (wEll,wBox) f16x2, y: (wOct,wCyl) f16x2, z: (rBevel,wTaper) f16x2, w: (sx,sy) f16x2
  p2_col: vec4u,   // x: (sz,rough) f16x2, y: rgba8unorm (albedo.rgb, metal), z: seedId, w: flags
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

struct RayHit {
  t: f32,
  n: vec3f,
  ok: bool,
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

fn encOctNorm(nIn: vec3f) -> u32 {
  let n = normalize(nIn + vec3f(1e-9, 0.0, 0.0));
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) {
    let ox = p.x;
    let oy = p.y;
    p = vec2f(
      (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0)),
      (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0))
    );
  }
  return pack2x16snorm(clamp(p, vec2f(-1.0), vec2f(1.0)));
}

fn decOctNorm(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let ox = v.x;
    let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  return normalize(v);
}

// Exact analytical C^infinity convex support mapping p(d) = grad h_i(d) for unit d:
// Minkowski sum of:
//   1. Anisotropic ellipsoid
//   2. Smooth rounded box (exact sum of 3 orthogonal smooth rod norms)
//   3. Smooth rounded octahedron (L8 dual norm, 3 sqrts, zero pow)
//   4. Smooth chamfered cylinder (exact sum of smooth disk + vertical rod norms)
//   5. Smooth asymmetric pear/teardrop taper ((h1^4 + h2^4)^(1/4), Rockafellar convex composition)
//   6. Bevel / roundness sphere radius rBevel > 0
fn supLocal(mp: MorphParams, dIn: vec3f) -> vec3f {
  let d = normalize(dIn);
  let s = vec3f(mp.sx, mp.sy, mp.sz);
  let sd = s * d;

  // 1. Ellipsoid
  let invEll = inverseSqrt(max(dot(sd, sd), 1e-12));
  var p = (s * sd) * (mp.wEll * invEll);

  // 2. Smooth rounded box (epsB = 0.085, epsB2 = 0.007225)
  let epsB2 = 0.007225;
  let rb = sqrt(d * d + vec3f(epsB2));
  let bW = (s / rb) * mp.wBox;
  p += bW * d + d * (epsB2 * (bW.x + bW.y + bW.z));

  // 3. Smooth rounded octahedron (L8 norm -> dual q = 8/7 = 1.143)
  let v2 = sd * sd;
  let v4 = v2 * v2;
  let sum8 = max(dot(v4, v4), 1e-20);
  let n8 = sqrt(sqrt(sqrt(sum8)));
  p += (s * sd * v2 * v4) * (mp.wOct * n8 / sum8);

  // 4. Smooth chamfered cylinder (epsC = 0.085, epsC2 = 0.007225)
  let epsC2 = 0.007225;
  let cR = mp.wCyl * 0.5 * (mp.sx + mp.sz);
  let cH = mp.wCyl * mp.sy;
  let rXZ = sqrt(d.x * d.x + d.z * d.z + epsC2);
  let rY = sqrt(d.y * d.y + epsC2);
  let kXZ = cR / rXZ;
  let kY = cH / rY;
  p += vec3f(d.x * kXZ, d.y * kY, d.z * kXZ) + d * (epsC2 * (kXZ + kY));

  // 5. Smooth asymmetric taper / teardrop: (h1(d)^4 + h2(d)^4)^(1/4)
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

  // Smooth C^infinity normal refinement via barycentric interpolation of exact vertex support normals
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > 0.94 && tp - tl > 1e-6 * rb) {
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

// Compute tight local OBB min/max by probing 6 axial directions (exact for asymmetric taper!)
fn localObbBounds(mp: MorphParams) -> array<vec3f, 2> {
  let px = supLocal(mp, vec3f( 1.0, 0.0, 0.0)).x;
  let nx = supLocal(mp, vec3f(-1.0, 0.0, 0.0)).x;
  let py = supLocal(mp, vec3f( 0.0, 1.0, 0.0)).y;
  let ny = supLocal(mp, vec3f( 0.0,-1.0, 0.0)).y;
  let pz = supLocal(mp, vec3f( 0.0, 0.0, 1.0)).z;
  let nz = supLocal(mp, vec3f( 0.0, 0.0,-1.0)).z;
  let pad = vec3f(0.004);
  return array<vec3f, 2>(vec3f(nx, ny, nz) - pad, vec3f(px, py, pz) + pad);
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
  cacheMask: u32,
  narrowFlags: u32, // 0u = pure GJK+EPA on pairs[], 1u = Newton fallback on slowPairs[] + cachePut
};

// Physics-only kinematics + static morph identity (shared identically by Support Maps and all Triangle baselines)
struct PhysState {
  vel_im: vec4f,     // xyz: linear velocity, w: invMass
  ang_iI: vec4f,     // xyz: angular velocity, w: invInertia
  phase: vec4f,      // 4 unique phase offsets per body
  freq_rad: vec4f,   // x: freq0, y: freq1, z: targetRad, w: morphAmp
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
const NEWTON_TAU = 0.05;
const NEWTON_EPS = 0.01;
const NEWTON_MAXIT = 16;

fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// Deterministic, collision-checked 32-bit pair cache key:
// slot = h & cacheMask; tag12 in 1u..4095u (0u always means empty slot).
fn pairKey(a: u32, b: u32, mask: u32) -> vec2u {
  let h = hashU32((a * 0x9E3779B1u) ^ hashU32(b + 0x51ED270Bu));
  let h2 = hashU32(h ^ (b * 0x85EBCA6Bu));
  let tag12 = (h2 % 4095u) + 1u;
  return vec2u(h & mask, tag12);
}

fn octPack20(vIn: vec3f) -> u32 {
  let l1 = abs(vIn.x) + abs(vIn.y) + abs(vIn.z);
  let v = vIn / max(l1, 1e-20);
  var o = v.xy;
  if (v.z < 0.0) {
    o = vec2f(
      (1.0 - abs(v.y)) * select(-1.0, 1.0, (v.x >= 0.0)),
      (1.0 - abs(v.x)) * select(-1.0, 1.0, (v.y >= 0.0))
    );
  }
  let u = vec2u(clamp(round((o * 0.5 + 0.5) * 1023.0), vec2f(0.0), vec2f(1023.0)));
  return u.x | (u.y << 10u);
}

fn octUnpack20(u: u32) -> vec3f {
  let o = vec2f(f32(u & 1023u), f32((u >> 10u) & 1023u)) * (2.0 / 1023.0) - 1.0;
  var v = vec3f(o.x, o.y, 1.0 - abs(o.x) - abs(o.y));
  if (v.z < 0.0) {
    let ox = v.x;
    let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  return normalize(v);
}

// Column-major local-to-world rotation matrix: Ra * vLocal = vWorld, transpose(Ra) * vWorld = vLocal
fn qMat(q: vec4f) -> mat3x3<f32> {
  let a = qRot(q, vec3f(1.0, 0.0, 0.0));
  let b = qRot(q, vec3f(0.0, 1.0, 0.0));
  let c = cross(a, b);
  return mat3x3<f32>(a, b, c);
}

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
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>; // [pairs, epa, contacts, maxRBits, maxYBits]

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

    // Live 100% unique continuous 8-parameter Minkowski morphing for every single body i
    let tm = pu.simTime * pu.morphRate;
    let ph = ps.phase;
    let f0 = ps.freq_rad.x;
    let f1 = ps.freq_rad.y;
    let tgtR = ps.freq_rad.z;

    let t0 = tm * f0 + ph.x;
    let t1 = tm * f1 + ph.y;
    let t2 = tm * (f0 * 0.73 + 0.19) + ph.z;
    let t3 = tm * (f1 * 0.61 + 0.23) + ph.w;

    // Every body has strong non-spherical polyhedral + asymmetric character (ZERO analytic spheres!)
    let rawEll   = 0.06 + 0.22 * (0.5 + 0.5 * sin(t0));
    let rawBox   = 0.10 + 0.36 * (0.5 + 0.5 * sin(t1 + 1.05));
    let rawOct   = 0.10 + 0.36 * (0.5 + 0.5 * sin(t2 + 2.10));
    let rawCyl   = 0.08 + 0.32 * (0.5 + 0.5 * sin(t3 + 3.15));
    let rawTaper = 0.10 + 0.30 * (0.5 + 0.5 * sin(t0 * 0.81 - t1 * 0.43 + ph.z));
    let rawBevel = 0.025 + 0.055 * (0.5 + 0.5 * cos(t2 * 0.67 + ph.w));

    // Smooth volume-preserving anisotropic stretch (sx, sy, sz)
    let ax = 0.30 * sin(t1 * 0.71 + ph.x * 1.7);
    let ay = 0.30 * sin(t2 * 0.63 + ph.y * 2.3);
    let az = -(ax + ay) * 0.72;
    let sx = clamp(exp(ax), 0.68, 1.42);
    let sy = clamp(exp(ay), 0.68, 1.42);
    let sz = clamp(exp(az), 0.68, 1.42);

    // Exact provably conservative Minkowski upper bound on max ||p(d)||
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

    // Pack morph params back into the exact 64-byte BodyRender struct
    let oldRough = unpack2x16float(br.p2_col.x).y;
    br.p01 = vec4u(
      pack2x16float(vec2f(wEll, wBox)),
      pack2x16float(vec2f(wOct, wCyl)),
      pack2x16float(vec2f(rBevel, wTaper)),
      pack2x16float(vec2f(sx, sy))
    );
    br.p2_col.x = pack2x16float(vec2f(sz, oldRough));
    br.pos_r.w = rBound;

    // Gravity + continuous gentle arena stir (keeps unique solids actively tumbling & colliding)
    var vel = ps.vel_im.xyz;
    vel.y -= pu.gravity * pu.dt;
    if (pu.stirStrength > 0.0) {
      let p = br.pos_r.xyz;
      let H = pu.arenaHalf;
      let r2 = p.x * p.x + p.z * p.z;
      let r = sqrt(max(r2, 1e-4));
      let invR = 1.0 / r;
      let tang = vec3f(-p.z * invR, 0.0, p.x * invR);
      let radDir = vec3f(p.x * invR, 0.0, p.z * invR);
      let ang = atan2(p.z, p.x);
      let swirlSign = sin(pu.simTime * 0.25);
      let wave = sin(ang * 2.0 - pu.simTime * 1.35 + f32(i % 7u) * 0.15);
      let lowMask = clamp(1.0 - p.y / max(H * 0.5, 3.2), 0.0, 1.0);
      let radialMask = clamp(r / max(H * 0.85, 1.0), 0.15, 1.0);
      var acc = tang * (pu.stirStrength * (0.72 + 0.42 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
      let ringR = H * (0.46 + 0.16 * sin(pu.simTime * 0.55 + f32(i % 13u)));
      acc += radDir * clamp((ringR - r) * 0.32, -1.5, 1.5) * lowMask;
      acc.y += max(0.0, wave - 0.40) * pu.stirStrength * 0.72 * clamp(1.0 - p.y / max(H * 0.28, 2.0), 0.0, 1.0);
      vel += acc * pu.dt;
      let sp = length(vel);
      if (sp > 6.2) { vel *= 6.2 / sp; }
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

// ============================================================ 2. Generalized G^3 Spatial Grid + Broad Phase (<= 7 storage bufs)
export const SHADER_GRID = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
struct GridCfg { gridG: u32, nCells: u32, numBlocks: u32, pad: u32 };

@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<uniform> gcfg: GridCfg;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> gridCells: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> gridIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> gridPosR: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(9) var<storage, read_write> cnts: array<atomic<u32>>;

fn gridCellSizeXZ() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2.0 * maxR + MARGIN + 1e-3, (2.0 * pu.arenaHalf) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  let maxY = bitcast<f32>(atomicLoad(&cnts[4]));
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

var<workgroup> shScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let inB = idx < gcfg.nCells;
  let cnt = select(0u, atomicLoad(&gridCounts[idx]), (inB));
  shScan[tid] = cnt;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], (tid >= off));
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shScan[tid - 1u], (tid > 0u));
  if (inB) { gridCells[idx] = vec2u(excl, cnt); }
  if (tid == 255u) { blockSums[wid.x] = shScan[255u]; }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = gcfg.numBlocks;
  let lo = tid * 4u;
  var s = 0u;
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) { s += blockSums[bi]; }
  }
  shScan[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], (tid >= off));
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shScan[tid - 1u], (tid > 0u));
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
`;

// Separate module for broad phase so it has strictly 7 storage buffers (<= 8 limit!)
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
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2.0 * maxR + MARGIN + 1e-3, (2.0 * pu.arenaHalf) / f32(gcfg.gridG)), 0.5);
}
fn gridCellSizeY() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  let maxY = bitcast<f32>(atomicLoad(&cnts[4]));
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

  // 5 arena walls: floor + 4 sides (4 tilted exact support probes per close wall)
  var wN = array<vec3f, 5>(
    vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0)
  );
  var wD = array<f32, 5>(0.0, -H, -H, -H, -H);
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

  // Body-body bounding sphere broad phase (ZERO sphere shortcut: every body goes through exact GJK/EPA!)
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

// ============================================================ 3. Physics Indirect Prep + Exact Analytical GJK / EPA / Solver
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
  let s = min(cnts[5], cfg.maxPairs);
  ind[0] = (p + 63u) / 64u; ind[1] = 1u; ind[2] = 1u;
  ind[3] = (e + 63u) / 64u; ind[4] = 1u; ind[5] = 1u;
  ind[6] = (c + 63u) / 64u; ind[7] = 1u; ind[8] = 1u;
  ind[9] = (s + 63u) / 64u; ind[10] = 1u; ind[11] = 1u;
}
`;

// Cached-direction spherical Newton narrow phase (7 storage buffers <= 8 WebGPU core limit).
// Minimizes h_{A-B}(n) on S^2 starting from last step's cached world direction (32-bit atomicMax tag12+oct20).
// Unsettled pairs append to slowPairs[] for exact GJK + EPA fallback.
export const SHADER_PHYS_NARROW = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> cacheOld: array<u32>;
@group(0) @binding(6) var<storage, read_write> cacheNew: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> slowPairs: array<vec2u>;

var<private> nMpA: MorphParams;
var<private> nMpB: MorphParams;
var<private> nR: mat3x3<f32>;
var<private> nRt: mat3x3<f32>;
var<private> nC: vec3f;

fn cachePut(a: u32, b: u32, d: vec3f) {
  let k = pairKey(a, b, pu.cacheMask);
  let word = (k.y << 20u) | octPack20(d);
  atomicMax(&cacheNew[k.x], word);
}

fn cacheGet(a: u32, b: u32) -> vec4f {
  let k = pairKey(a, b, pu.cacheMask);
  let v = cacheOld[k.x];
  if ((v >> 20u) == k.y) {
    return vec4f(octUnpack20(v), 1.0);
  }
  return vec4f(0.0);
}

fn ev2(d: vec3f) -> SimplexV {
  let a = supLocal(nMpA, d);
  let p = a - (nR * supLocal(nMpB, nRt * (-d))) - nC;
  return SimplexV(p, a);
}

@compute @workgroup_size(64)
fn csPhysNarrow(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  if (pid >= atomicLoad(&cnts[0]) || pid >= u32(pu.maxPairs)) { return; }
  let pr = pairs[pid];
  let ia = pr.x;
  let ib = pr.y;
  let bA = bodyRender[ia];
  let bB = bodyRender[ib];
  nMpA = unpackMorph(bA);
  nMpB = unpackMorph(bB);

  let Ra = qMat(bA.quat);
  let RaT = transpose(Ra);
  let Rb = qMat(bB.quat);
  nR = RaT * Rb;
  nRt = transpose(nR);
  nC = RaT * (bB.pos_r.xyz - bA.pos_r.xyz);

  let hit = cacheGet(ia, ib);
  var nDir: vec3f;
  if (hit.w > 0.5) {
    nDir = normalize(RaT * hit.xyz);
  } else {
    let nc2 = dot(nC, nC);
    nDir = select(vec3f(1.0, 0.0, 0.0), nC * inverseSqrt(nc2), (nc2 > 1e-12));
  }

  var nPrev = nDir;
  var stepV = vec3f(0.0);
  var fPrev = 1e9;
  let E = NEWTON_EPS;
  let invE = 1.0 / E;

  for (var it = 0; it < NEWTON_MAXIT; it++) {
    var s = ev2(nDir);
    var f = dot(s.p, nDir);
    if (f < -MARGIN) {
      cachePut(ia, ib, Ra * nDir);
      return;
    }
    if (f > fPrev + 1e-5) {
      stepV *= 0.35;
      nDir = normalize(nPrev + stepV);
      continue;
    }

    let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(nDir.x) > 0.7));
    let e1 = normalize(cross(nDir, refAx));
    let e2 = cross(nDir, e1);

    var s1 = ev2(nDir + e1 * E);
    var s2 = ev2(nDir + e2 * E);
    s1.p = (s1.p - s.p) * invE;
    s1.a = (s1.a - s.a) * invE;
    s2.p = (s2.p - s.p) * invE;
    s2.a = (s2.a - s.a) * invE;

    let g = vec2f(dot(s.p, e1), dot(s.p, e2));
    var ha = dot(s1.p, e1) - f;
    var hc = dot(s2.p, e2) - f;
    let hb = 0.5 * (dot(s1.p, e2) + dot(s2.p, e1));
    let mu = 0.5 * (ha + hc) - sqrt(0.25 * (ha - hc) * (ha - hc) + hb * hb);
    let ok = mu > 0.02;
    if (!ok) {
      ha += 0.1 - mu;
      hc += 0.1 - mu;
    }
    let det = max(ha * hc - hb * hb, 1e-12);
    var x = -vec2f(hc * g.x - hb * g.y, ha * g.y - hb * g.x) / det;
    let xl = length(x);

    if (ok && xl < NEWTON_TAU) {
      nDir = normalize(nDir + e1 * x.x + e2 * x.y);
      s.p += s1.p * x.x + s2.p * x.y;
      s.a += s1.a * x.x + s2.a * x.y;
      f = dot(s.p, nDir);
      let w = Ra * nDir;
      cachePut(ia, ib, w);
      if (f > -MARGIN) {
        let slot = atomicAdd(&cnts[2], 1u);
        if (slot < u32(pu.maxContacts)) {
          contacts[slot] = Contact(i32(ia), i32(ib), f, 0.0, vec4f(w, 0.0), vec4f(bA.pos_r.xyz + Ra * (s.a - 0.5 * s.p), 0.0));
        }
      }
      return;
    }

    if (xl > 0.6) { x *= 0.6 / xl; }
    nPrev = nDir;
    fPrev = f;
    stepV = e1 * x.x + e2 * x.y;
    nDir = normalize(nDir + stepV);
  }

  let k = atomicAdd(&cnts[5], 1u);
  if (k < u32(pu.maxPairs)) {
    slowPairs[k] = pr;
  }
}
`;

export const SHADER_PHYS_GJK = MORPH_CORE_WGSL + PHYS_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> pu: PhysU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> jobs: array<EpaJob>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> cacheNew: array<atomic<u32>>;

var<private> gs: array<SimplexV, 4>;
var<private> gl: vec4f;
var<private> gn: i32;

fn cachePut(a: u32, b: u32, d: vec3f) {
  let k = pairKey(a, b, pu.cacheMask);
  let word = (k.y << 20u) | octPack20(d);
  atomicMax(&cacheNew[k.x], word);
}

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
  let useSlow = (pu.narrowFlags & 1u) != 0u;
  let nIn = select(atomicLoad(&cnts[0]), atomicLoad(&cnts[5]), useSlow);
  if (pid >= nIn || pid >= u32(pu.maxPairs)) { return; }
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
      let wn = -v / sep;
      let slot = atomicAdd(&cnts[2], 1u);
      if (slot < u32(pu.maxContacts)) {
        contacts[slot] = Contact(i32(ia), i32(ib), -sep, 0.0, vec4f(wn, 0.0), vec4f(0.5 * (pa + pb), 0.0));
      }
      if (useSlow) { cachePut(ia, ib, wn); }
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
@group(0) @binding(5) var<storage, read_write> cacheNew: array<atomic<u32>>;

struct EpaFace { ijk: u32, d: f32, n: vec3f };
var<private> ev: array<SimplexV, 24>;
var<private> ef: array<EpaFace, 44>;
var<private> ee: array<u32, 36>;

fn cachePut(a: u32, b: u32, d: vec3f) {
  let k = pairKey(a, b, pu.cacheMask);
  let word = (k.y << 20u) | octPack20(d);
  atomicMax(&cacheNew[k.x], word);
}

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
  if ((pu.narrowFlags & 1u) != 0u) { cachePut(job.ia, job.ib, best.n); }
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
  // Safety clamp inside arena
  pos.x = clamp(pos.x, -H + r * 0.25, H - r * 0.25);
  pos.z = clamp(pos.z, -H + r * 0.25, H - r * 0.25);
  pos.y = max(pos.y, r * 0.25);

  // Quaternion exponential integration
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

// ============================================================ 4. Shared Camera / Shadow Uniforms
export const VIEW_UNIFORM_WGSL = /* wgsl */`
struct ViewU {
  camPos: vec4f,   // xyz: camera pos, w: nearZ (0.1)
  camRight: vec4f, // xyz: right, w: tanHalfFov * aspect
  camUp: vec4f,    // xyz: up, w: tanHalfFov
  camFwd: vec4f,   // xyz: fwd, w: farZ (480.0)
  viewDim: vec4f,  // x: width, y: height, z: nBodies, w: arenaHalf
  sunDir: vec4f,   // xyz: normalized sun direction, w: shadowOn (1.0)
  shU: vec4f,      // xyz: light U axis, w: invUSpan
  shV: vec4f,      // xyz: light V axis, w: invVSpan
  shL: vec4f,      // xyz: light dir L,  w: invZSpan
  shBox: vec4f,    // x: uMin, y: vMin, z: zMax, w: shRes (2048)
  planes: array<vec4f, 6>, // 6 inward-pointing unit frustum planes (n.xyz, d: dot(n,p)+d >= -r)
  gridInfo: vec4f, // x: gridG, y: cellSizeXZ, z: cellSizeY, w: maxR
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
  // Light looks along -shL; zMax is closest to sun (depth 0), zMin is farthest (depth 1)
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
`;

// ============================================================ 5. GPU Frustum Cull + 3-Tier Dynamic LOD Selector (<= 6 storage bufs)
export const SHADER_CULL_SELECT = MORPH_CORE_WGSL + VIEW_UNIFORM_WGSL + /* wgsl */`
struct CullModeU {
  mode: u32,       // 0 = 3-tier dynamic LOD (1280/320/80), 1 = fixed 320, 2 = fixed 1280
  lod0Px: f32,     // 38.0
  lod1Px: f32,     // 14.0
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
  let n = u32(vu.viewDim.z);
  if (i >= n) { return; }
  let br = bodyRender[i];
  if (inFrustum(vu, br.pos_r.xyz, br.pos_r.w)) {
    let slot = atomicAdd(&cullCnts[0], 1u);
    lod0List[slot] = i;
  }
}

@compute @workgroup_size(64)
fn csCullTri(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = u32(vu.viewDim.z);
  if (i >= n) { return; }
  let br = bodyRender[i];
  let pos = br.pos_r.xyz;
  let r = br.pos_r.w;

  if (!inFrustum(vu, pos, r)) {
    // Off-screen shadow caster -> tessellated at LOD2 (80 tris) for 2048^2 shadow map only
    let slot = atomicAdd(&cullCnts[3], 1u);
    shOnlyList[slot] = i;
    return;
  }

  if (cm.mode == 1u) {
    let slot = atomicAdd(&cullCnts[1], 1u);
    lod1List[slot] = i;
    return;
  }
  if (cm.mode == 2u) {
    let slot = atomicAdd(&cullCnts[0], 1u);
    lod0List[slot] = i;
    return;
  }

  // Fair 3-tier screen-size dynamic LOD (matches Support Maps' smooth silhouettes close-up!)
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

// Prepare indirect dispatch & drawIndexedIndirect buffers cleanly (never aliased with draw/dispatch!)
export const SHADER_PREP_RENDER_IND = /* wgsl */`
struct ChunkCfg {
  tierSlot: u32,
  chunkStart: u32,
  maxChunkBodies: u32,
  nV: u32,
  nIdx: u32,
  firstIdx: u32,
  tplDirOff: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: ChunkCfg;
@group(0) @binding(1) var<storage, read> cullCnts: array<u32>;
@group(0) @binding(2) var<storage, read_write> smDrawInd: array<u32>;    // [36, visCnt, 0, 0]
@group(0) @binding(3) var<storage, read_write> triTessInd: array<u32>;   // [chunkCnt, wgY, 1]
@group(0) @binding(4) var<storage, read_write> triDrawInd: array<u32>;   // [nIdx, chunkCnt, firstIdx, 0, 0]

@compute @workgroup_size(1)
fn csPrepSmInd() {
  let cnt = cullCnts[0];
  smDrawInd[0] = 36u;
  smDrawInd[1] = cnt;
  smDrawInd[2] = 0u;
  smDrawInd[3] = 0u;
  smDrawInd[4] = 60u; // 20-tri inscribed exact-support hull prepass
  smDrawInd[5] = cnt;
  smDrawInd[6] = 0u;
  smDrawInd[7] = 0u;
}

@compute @workgroup_size(1)
fn csPrepTriChunkInd() {
  let total = cullCnts[cfg.tierSlot];
  var cnt = 0u;
  if (total > cfg.chunkStart) {
    cnt = min(total - cfg.chunkStart, cfg.maxChunkBodies);
  }
  let wgY = (cfg.nV + 63u) / 64u;
  triTessInd[0] = cnt;
  triTessInd[1] = select(0u, wgY, (cnt > 0u));
  triTessInd[2] = 1u;

  triDrawInd[0] = cfg.nIdx;
  triDrawInd[1] = cnt;
  triDrawInd[2] = cfg.firstIdx;
  triDrawInd[3] = 0u; // baseVertex = 0
  triDrawInd[4] = 0u; // firstInstance = 0 (100% WebGPU core portable!)
}
`;

// ============================================================ 6. Per-Frame GPU Unique Morph Tessellation (5 storage bufs)
export const SHADER_TRI_MORPH_TESS = MORPH_CORE_WGSL + /* wgsl */`
struct ChunkCfg {
  tierSlot: u32,
  chunkStart: u32,
  maxChunkBodies: u32,
  nV: u32,
  nIdx: u32,
  firstIdx: u32,
  tplDirOff: u32,
  pad: u32,
};

struct ArenaVert {
  px: f32,
  py: f32,
  pz: f32,
  norOct: u32,
};

@group(0) @binding(0) var<uniform> cfg: ChunkCfg;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> tierList: array<u32>;
@group(0) @binding(3) var<storage, read> cullCnts: array<u32>;
@group(0) @binding(4) var<storage, read> tplDirs: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> arenaVerts: array<ArenaVert>;

@compute @workgroup_size(64, 1, 1)
fn csMorphTessChunk(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let localSlot = wid.x;
  let vi = wid.y * 64u + lid.x;
  let globalSlot = cfg.chunkStart + localSlot;
  let totalCnt = cullCnts[cfg.tierSlot];
  if (globalSlot >= totalCnt || localSlot >= cfg.maxChunkBodies || vi >= cfg.nV) { return; }

  let bi = tierList[globalSlot];
  let br = bodyRender[bi];
  let uDir = tplDirs[cfg.tplDirOff + vi].xyz;
  let mp = unpackMorph(br);
  let lp = supLocal(mp, uDir);
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let wn = qRot(br.quat, uDir);
  arenaVerts[localSlot * cfg.nV + vi] = ArenaVert(wp.x, wp.y, wp.z, encOctNorm(wn));
}
`;

// ============================================================ 7. Support Maps Inscribed-Hull Depth Prepass + Deferred Proxy G-Buffer & 2048^2 Shadow Pass (2 storage bufs)
export const SHADER_SM_RENDER = MORPH_CORE_WGSL + VIEW_UNIFORM_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> visList: array<u32>;
@group(0) @binding(3) var preDepth: texture_depth_2d;

// Unit cube [0,1]^3 with CCW outward-facing triangles (36 verts).
// Rendered with cullMode = 'front' (back faces) so camera-near/inside OBB never clips!
fn unitCubeCorner(vi: u32) -> vec3f {
  var c = array<vec3f, 8>(
    vec3f(0.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(1.0, 1.0, 1.0), vec3f(0.0, 1.0, 1.0)
  );
  var idx = array<u32, 36>(
    // -Z face (outward -Z)
    0u, 2u, 1u,  0u, 3u, 2u,
    // +Z face (outward +Z)
    4u, 5u, 6u,  4u, 6u, 7u,
    // -X face (outward -X)
    0u, 4u, 7u,  0u, 7u, 3u,
    // +X face (outward +X)
    1u, 2u, 6u,  1u, 6u, 5u,
    // -Y face (outward -Y)
    0u, 1u, 5u,  0u, 5u, 4u,
    // +Y face (outward +Y)
    3u, 7u, 6u,  3u, 6u, 2u
  );
  return c[idx[vi]];
}

// Unit icosahedron (12 vertices, 20 CCW outward triangles = 60 verts).
// Evaluating supLocal(mp, u_k) at the 12 vertices forms an inscribed convex hull strictly inside K_i!
fn unitIcoDir(vi: u32) -> vec3f {
  let t = 0.850650808; // phi / sqrt(1 + phi^2)
  let s = 0.525731112; // 1 / sqrt(1 + phi^2)
  var v = array<vec3f, 12>(
    vec3f(-s,  t, 0.0), vec3f( s,  t, 0.0), vec3f(-s, -t, 0.0), vec3f( s, -t, 0.0),
    vec3f(0.0, -s,  t), vec3f(0.0,  s,  t), vec3f(0.0, -s, -t), vec3f(0.0,  s, -t),
    vec3f( t, 0.0, -s), vec3f( t, 0.0,  s), vec3f(-t, 0.0, -s), vec3f(-t, 0.0,  s)
  );
  var idx = array<u32, 60>(
    0u,11u, 5u,  0u, 5u, 1u,  0u, 1u, 7u,  0u, 7u,10u,  0u,10u,11u,
    1u, 5u, 9u,  5u,11u, 4u, 11u,10u, 2u, 10u, 7u, 6u,  7u, 1u, 8u,
    3u, 9u, 4u,  3u, 4u, 2u,  3u, 2u, 6u,  3u, 6u, 8u,  3u, 8u, 9u,
    4u, 9u, 5u,  2u, 4u,11u,  6u, 2u,10u,  8u, 6u, 7u,  9u, 8u, 1u
  );
  return v[idx[vi]];
}

// Ultra-fast inscribed-hull depth-only prepasses (hardware early-Z, 100% strictly inside K_i!)
@vertex fn vsSmPreCam(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
  let bi = visList[inst];
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIcoDir(vi)) * 0.995;
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projCam(vu, wp);
}

@vertex fn vsSmPreShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIcoDir(vi)) * 0.995;
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projShadow(vu, wp);
}

struct SmVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) bi: u32,
  @location(2) @interpolate(flat) dNear: f32,
};

@vertex fn vsSmProxy(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> SmVOut {
  let bi = visList[inst];
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let obb = localObbBounds(mp);
  let lp = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let zMin = dot(br.pos_r.xyz - vu.camPos.xyz, vu.camFwd.xyz) - br.pos_r.w - 0.005;
  var out: SmVOut;
  out.clip = projCam(vu, wp);
  out.wp = wp;
  out.bi = bi;
  out.dNear = select(0.0, ((zMin - nearZ) * farZ / (farZ - nearZ)) / zMin, (zMin > nearZ));
  return out;
}

struct GbufOut {
  @location(0) posId: vec4f,
  @location(1) norm: vec4f,
  @builtin(frag_depth) depth: f32,
};

@fragment fn fsSmGbuf(v: SmVOut) -> GbufOut {
  var out: GbufOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return out; }
  let ro = vu.camPos.xyz;
  let rd = normalize(v.wp - ro);
  let br = bodyRender[v.bi];
  let h = raySupportHit(br, ro, rd, 12, 1.5e-4);
  if (!h.ok || h.t <= 1e-3) { discard; return out; }
  let p = ro + rd * h.t;
  let z = dot(p - ro, vu.camFwd.xyz);
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  if (z < nearZ || z > farZ) { discard; return out; }
  out.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  out.posId = vec4f(p, f32(v.bi));
  out.norm = vec4f(h.n, 1.0);
  return out;
}

// 2048^2 Orthographic Support-Map Shadow Pass (exact ray-support depth + inscribed-hull occlusion cull!)
@vertex fn vsSmShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> SmVOut {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let obb = localObbBounds(mp);
  let lp = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let dNear = (vu.shBox.z - (dot(br.pos_r.xyz, vu.shL.xyz) + br.pos_r.w + 0.005)) * vu.shL.w;
  var out: SmVOut;
  out.clip = projShadow(vu, wp);
  out.wp = wp;
  out.bi = bi;
  out.dNear = max(dNear, 0.0);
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
  let h = raySupportHit(br, ro, rd, 5, 3e-3);
  if (!h.ok) { discard; return out; }
  out.depth = clamp(h.t * vu.shL.w, 0.0, 1.0);
  return out;
}
`;

// ============================================================ 8. GPU-Morphed Unique Triangle G-Buffer & 2048^2 Shadow Pass (2 storage bufs)
export const SHADER_TRI_RENDER = MORPH_CORE_WGSL + VIEW_UNIFORM_WGSL + /* wgsl */`
struct ChunkCfg {
  tierSlot: u32,
  chunkStart: u32,
  maxChunkBodies: u32,
  nV: u32,
  nIdx: u32,
  firstIdx: u32,
  tplDirOff: u32,
  pad: u32,
};

struct ArenaVert {
  px: f32,
  py: f32,
  pz: f32,
  norOct: u32,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> cfg: ChunkCfg;
@group(0) @binding(2) var<storage, read> tierList: array<u32>;
@group(0) @binding(3) var<storage, read> arenaVerts: array<ArenaVert>;

struct TriVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) bi: u32,
};

@vertex fn vsTriGbuf(@builtin(vertex_index) localVi: u32, @builtin(instance_index) localSlot: u32) -> TriVOut {
  let globalSlot = cfg.chunkStart + localSlot;
  let bi = tierList[globalSlot];
  let av = arenaVerts[localSlot * cfg.nV + localVi];
  let wp = vec3f(av.px, av.py, av.pz);
  let wn = decOctNorm(av.norOct);
  var out: TriVOut;
  out.clip = projCam(vu, wp);
  out.wp = wp;
  out.wn = wn;
  out.bi = bi;
  return out;
}

struct TriGbufOut {
  @location(0) posId: vec4f,
  @location(1) norm: vec4f,
};

@fragment fn fsTriGbuf(v: TriVOut) -> TriGbufOut {
  var out: TriGbufOut;
  out.posId = vec4f(v.wp, f32(v.bi));
  out.norm = vec4f(normalize(v.wn), 1.0);
  return out;
}

@vertex fn vsTriShadow(@builtin(vertex_index) localVi: u32, @builtin(instance_index) localSlot: u32) -> @builtin(position) vec4f {
  let av = arenaVerts[localSlot * cfg.nV + localVi];
  return projShadow(vu, vec3f(av.px, av.py, av.pz));
}
`;

// ============================================================ 9. Shared PBR Shading Core (Identical across SM, Triangles & GT!)
export const PBR_SHADING_WGSL = /* wgsl */`
fn floorAlbedo(p: vec3f, half: f32) -> vec3f {
  let c = (i32(floor(p.x * 0.5)) + i32(floor(p.z * 0.5))) & 1;
  let base = select(vec3f(0.24, 0.25, 0.28), vec3f(0.18, 0.19, 0.22), (c == 0));
  let edge = max(abs(p.x), abs(p.z));
  let line = smoothstep(half - 0.18, half, edge) * (1.0 - smoothstep(half, half + 0.25, edge));
  return mix(base, vec3f(0.42, 0.36, 0.26), line * 0.65);
}

fn skyColor(rd: vec3f, sunDir: vec3f) -> vec3f {
  let h = clamp(rd.y, 0.0, 1.0);
  var col = mix(vec3f(0.16, 0.20, 0.27), vec3f(0.05, 0.08, 0.14), pow(h, 0.65));
  let sDot = max(dot(rd, sunDir), 0.0);
  col += vec3f(1.0, 0.88, 0.68) * (pow(sDot, 48.0) * 0.35 + pow(sDot, 6.0) * 0.08);
  return col;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  let v = clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
  return pow(v, vec3f(1.0 / 2.2));
}

fn shadePbrSurface(
  p: vec3f, n: vec3f, rd: vec3f, alb: vec3f, rough: f32, metal: f32,
  sunDir: vec3f, shadowVis: f32, isFloor: bool
) -> vec3f {
  let V = -rd;
  let NdotL = max(dot(n, sunDir), 0.0);
  let NdotV = max(dot(n, V), 1e-4);
  let H = normalize(sunDir + V);
  let NdotH = max(dot(n, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let F0 = mix(vec3f(0.04), alb, metal);
  let fres = F0 + (vec3f(1.0) - F0) * pow(1.0 - VdotH, 5.0);

  let a = max(rough * rough, 0.04);
  let a2 = a * a;
  let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * denom * denom);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let Gv = NdotV / (NdotV * (1.0 - k) + k);
  let Gl = NdotL / (NdotL * (1.0 - k) + k);
  let spec = (D * Gv * Gl) * fres / max(4.0 * NdotV * NdotL, 1e-4);

  let kd = (vec3f(1.0) - fres) * (1.0 - metal);
  let sunCol = vec3f(2.65, 2.42, 2.10);
  let direct = (kd * alb / 3.14159265 + spec) * sunCol * (NdotL * shadowVis);

  // Smooth hemisphere sky + ground bounce ambient + Fresnel grazing sheen + contact AO near floor
  let skyMix = 0.5 + 0.5 * n.y;
  let hemi = mix(vec3f(0.11, 0.10, 0.11), vec3f(0.24, 0.30, 0.42), skyMix);
  let floorAo = select(clamp(0.45 + 0.55 * smoothstep(0.0, 0.85, p.y), 0.45, 1.0), 1.0, (isFloor));
  let rimFres = pow(1.0 - NdotV, 4.0);
  let envSpec = mix(vec3f(0.12, 0.15, 0.22), vec3f(0.32, 0.38, 0.48), skyMix) * (F0 + (vec3f(1.0) - F0) * rimFres) * (1.0 - rough * 0.72);
  let amb = (kd * alb * hemi + envSpec) * floorAo;

  return acesTonemap(direct + amb);
}
`;

// ============================================================ 10. Unified Deferred PBR Resolve Pass (1 storage buf)
export const SHADER_PBR_RESOLVE = MORPH_CORE_WGSL + VIEW_UNIFORM_WGSL + PBR_SHADING_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var gbPosId: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var shDepth: texture_depth_2d;

fn sampleShadowPcf(p: vec3f, n: vec3f) -> f32 {
  if (vu.sunDir.w < 0.5) { return 1.0; }
  let L = vu.shL.xyz;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 1e-4) { return 0.0; }
  let biasWorld = 0.028 + 0.055 * (1.0 - ndl);
  let pBias = p + n * biasWorld;
  let u01 = (dot(pBias, vu.shU.xyz) - vu.shBox.x) * vu.shU.w;
  let v01 = (dot(pBias, vu.shV.xyz) - vu.shBox.y) * vu.shV.w;
  if (u01 <= 0.001 || u01 >= 0.999 || v01 <= 0.001 || v01 >= 0.999) { return 1.0; }
  let zCur = (vu.shBox.z - dot(pBias, L)) * vu.shL.w;
  if (zCur <= 0.0 || zCur >= 1.0) { return 1.0; }

  let shRes = i32(vu.shBox.w);
  let cx = i32(floor(u01 * f32(shRes)));
  let cy = i32(floor((1.0 - v01) * f32(shRes)));
  var vis = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let sy = clamp(cy + dy, 0, shRes - 1);
    for (var dx = -1; dx <= 1; dx++) {
      let sx = clamp(cx + dx, 0, shRes - 1);
      let dMap = textureLoad(shDepth, vec2i(sx, sy), 0);
      vis += select(0.0, 1.0, (zCur <= dMap + 0.0005));
    }
  }
  return vis * (1.0 / 9.0);
}

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsPbrResolve(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = vu.camPos.xyz;
  let sunDir = normalize(vu.sunDir.xyz);

  if (gn.w > 0.5) {
    let gp = textureLoad(gbPosId, xy, 0);
    let p = gp.xyz;
    let bi = u32(max(gp.w + 0.5, 0.0));
    let n = normalize(gn.xyz);
    let rd = normalize(p - ro);
    let br = bodyRender[bi];
    let colPack = unpack4x8unorm(br.p2_col.y);
    let rough = clamp(unpack2x16float(br.p2_col.x).y, 0.08, 0.95);
    let vis = sampleShadowPcf(p, n);
    let rgb = shadePbrSurface(p, n, rd, colPack.rgb, rough, colPack.a, sunDir, vis, false);
    return vec4f(rgb, 1.0);
  }

  let rd = camRayDir(vu, frag.xy);
  if (rd.y < -1e-5) {
    let tFloor = -ro.y / rd.y;
    if (tFloor > 0.0 && tFloor < vu.camFwd.w) {
      let p = ro + rd * tFloor;
      let n = vec3f(0.0, 1.0, 0.0);
      let alb = floorAlbedo(p, vu.viewDim.w);
      let vis = sampleShadowPcf(p, n);
      let rgb = shadePbrSurface(p, n, rd, alb, 0.68, 0.0, sunDir, vis, true);
      return vec4f(rgb, 1.0);
    }
  }
  return vec4f(acesTonemap(skyColor(rd, sunDir)), 1.0);
}
`;

// ============================================================ 11. Exact Analytical Ray-Traced Ground Truth (8 storage bufs)
// Uses 28-iter exact ray-support intersection (tol = 1e-6 * r) accelerated by exact G^3 spatial grid DDA (3x3x3 cell test)
export const SHADER_EXACT_GT = MORPH_CORE_WGSL + VIEW_UNIFORM_WGSL + PBR_SHADING_WGSL + /* wgsl */`
struct GtCfg {
  evalW: u32,
  evalH: u32,
  stride: u32,
  exactShadow: u32, // 1 = analytical ray-traced sun shadow, 0 = shadow-map parity
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> gt: GtCfg;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(5) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> outPosId: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> outNorm: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> outRgba: array<vec4f>;
@group(0) @binding(9) var<storage, read> physCnts: array<u32>;

struct TraceHit {
  t: f32,
  n: vec3f,
  id: i32,
};

fn gtGridMetrics() -> vec3f {
  // Bit-exact match to SHADER_GRID's gridCellSizeXZ() / gridCellSizeY() (MARGIN = 0.012)
  let G = vu.gridInfo.x;
  let maxR = bitcast<f32>(physCnts[3]);
  let maxY = bitcast<f32>(physCnts[4]);
  let csXZ = max(max(2.0 * maxR + 0.012 + 1e-3, (2.0 * vu.viewDim.w) / G), 0.5);
  let csY = max(max(2.0 * maxR + 0.012 + 1e-3, (maxY + 0.5) / G), 0.5);
  return vec3f(csXZ, csY, max(maxR, 0.5));
}

fn gridFlatGt(c: vec3i, G: i32) -> u32 {
  return u32((c.z * G + c.y) * G + c.x);
}

fn rayAabb(ro: vec3f, invRd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
  let t0 = (bmin - ro) * invRd;
  let t1 = (bmax - ro) * invRd;
  let lo = min(t0, t1);
  let hi = max(t0, t1);
  let tEnter = max(max(lo.x, lo.y), lo.z);
  let tExit = min(min(hi.x, hi.y), hi.z);
  return vec2f(tEnter, tExit);
}

// Exact grid-accelerated primary ray trace (tests 3x3x3 cell neighborhood around each DDA cell -> 0 missed bodies!)
fn traceExactPrimary(ro: vec3f, rd: vec3f) -> TraceHit {
  var best = TraceHit(1e9, vec3f(0.0, 1.0, 0.0), -1);
  let G = i32(vu.gridInfo.x);
  let gm = gtGridMetrics();
  let csXZ = gm.x;
  let csY = gm.y;
  let maxR = gm.z;
  let cellSz = vec3f(csXZ, csY, csXZ);
  let gMin = vec3f(-vu.viewDim.w, 0.0, -vu.viewDim.w);
  let gMax = gMin + cellSz * f32(G);

  let safeRd = vec3f(
    select(rd.x, 1e-7, (abs(rd.x) < 1e-7)),
    select(rd.y, 1e-7, (abs(rd.y) < 1e-7)),
    select(rd.z, 1e-7, (abs(rd.z) < 1e-7))
  );
  let invRd = vec3f(1.0) / safeRd;
  let boxT = rayAabb(ro, invRd, gMin - vec3f(maxR), gMax + vec3f(maxR));
  if (boxT.y < max(boxT.x, 0.0)) { return best; }

  let tStart = max(boxT.x, 0.0);
  let tEnd = min(boxT.y, vu.camFwd.w);
  let p0 = ro + rd * tStart;
  // Unclamped cell in [-1 .. G] so rays entering the maxR apron never get negative tMax!
  var cell = clamp(vec3i(floor((p0 - gMin) / cellSz)), vec3i(-1), vec3i(G));
  let step = vec3i(
    select(-1, 1, (rd.x >= 0.0)),
    select(-1, 1, (rd.y >= 0.0)),
    select(-1, 1, (rd.z >= 0.0))
  );
  let nextB = gMin + (vec3f(cell) + vec3f(
    select(0.0, 1.0, (rd.x >= 0.0)),
    select(0.0, 1.0, (rd.y >= 0.0)),
    select(0.0, 1.0, (rd.z >= 0.0))
  )) * cellSz;
  var tMax = (nextB - ro) * invRd;
  let tDelta = abs(cellSz * invRd);

  var tCur = tStart;
  for (var iter = 0; iter < 256; iter++) {
    if (best.id >= 0 && tCur > best.t + maxR + 0.05) { break; }
    let x0 = max(cell.x - 1, 0); let x1 = min(cell.x + 1, G - 1);
    let y0 = max(cell.y - 1, 0); let y1 = min(cell.y + 1, G - 1);
    let z0 = max(cell.z - 1, 0); let z1 = min(cell.z + 1, G - 1);
    for (var cz = z0; cz <= z1; cz++) {
      for (var cy = y0; cy <= y1; cy++) {
        for (var cx = x0; cx <= x1; cx++) {
          let gc = gridCells[gridFlatGt(vec3i(cx, cy, cz), G)];
          let endK = gc.x + gc.y;
          for (var k = gc.x; k < endK; k++) {
            let pr = gridPosR[k];
            let oc = ro - pr.xyz;
            let bq = dot(oc, rd);
            if (bq > pr.w) { continue; }
            if (best.id >= 0 && (-bq - pr.w) > best.t) { continue; }
            let perp2 = dot(oc, oc) - bq * bq;
            if (perp2 > pr.w * pr.w) { continue; }
            let bi = gridIdx[k];
            let h = raySupportHit(bodyRender[bi], ro, rd, 28, 1e-6);
            if (h.ok && h.t < best.t) {
              let zHit = h.t * dot(rd, vu.camFwd.xyz);
              if (zHit >= vu.camPos.w && zHit <= vu.camFwd.w) {
                best.t = h.t;
                best.n = h.n;
                best.id = i32(bi);
              }
            }
          }
        }
      }
    }

    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) { tCur = tMax.x; cell.x += step.x; tMax.x += tDelta.x; }
      else { tCur = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    } else {
      if (tMax.y < tMax.z) { tCur = tMax.y; cell.y += step.y; tMax.y += tDelta.y; }
      else { tCur = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    }
    if (tCur > tEnd || any(cell < vec3i(-1)) || any(cell > vec3i(G))) { break; }
  }
  return best;
}

fn traceExactShadow(ro: vec3f, rd: vec3f, ownId: i32) -> f32 {
  if (vu.sunDir.w < 0.5) { return 1.0; }
  let G = i32(vu.gridInfo.x);
  let gm = gtGridMetrics();
  let csXZ = gm.x;
  let csY = gm.y;
  let maxR = gm.z;
  let cellSz = vec3f(csXZ, csY, csXZ);
  let gMin = vec3f(-vu.viewDim.w, 0.0, -vu.viewDim.w);
  let gMax = gMin + cellSz * f32(G);

  let safeRd = vec3f(
    select(rd.x, 1e-7, (abs(rd.x) < 1e-7)),
    select(rd.y, 1e-7, (abs(rd.y) < 1e-7)),
    select(rd.z, 1e-7, (abs(rd.z) < 1e-7))
  );
  let invRd = vec3f(1.0) / safeRd;
  let boxT = rayAabb(ro, invRd, gMin - vec3f(maxR), gMax + vec3f(maxR));
  if (boxT.y < max(boxT.x, 0.0)) { return 1.0; }

  let tStart = max(boxT.x, 0.0);
  let tEnd = boxT.y;
  let p0 = ro + rd * tStart;
  var cell = clamp(vec3i(floor((p0 - gMin) / cellSz)), vec3i(-1), vec3i(G));
  let step = vec3i(
    select(-1, 1, (rd.x >= 0.0)),
    select(-1, 1, (rd.y >= 0.0)),
    select(-1, 1, (rd.z >= 0.0))
  );
  let nextB = gMin + (vec3f(cell) + vec3f(
    select(0.0, 1.0, (rd.x >= 0.0)),
    select(0.0, 1.0, (rd.y >= 0.0)),
    select(0.0, 1.0, (rd.z >= 0.0))
  )) * cellSz;
  var tMax = (nextB - ro) * invRd;
  let tDelta = abs(cellSz * invRd);

  var tCur = tStart;
  for (var iter = 0; iter < 160; iter++) {
    let x0 = max(cell.x - 1, 0); let x1 = min(cell.x + 1, G - 1);
    let y0 = max(cell.y - 1, 0); let y1 = min(cell.y + 1, G - 1);
    let z0 = max(cell.z - 1, 0); let z1 = min(cell.z + 1, G - 1);
    for (var cz = z0; cz <= z1; cz++) {
      for (var cy = y0; cy <= y1; cy++) {
        for (var cx = x0; cx <= x1; cx++) {
          let gc = gridCells[gridFlatGt(vec3i(cx, cy, cz), G)];
          let endK = gc.x + gc.y;
          for (var k = gc.x; k < endK; k++) {
            let bi = i32(gridIdx[k]);
            if (bi == ownId) { continue; }
            let pr = gridPosR[k];
            let oc = ro - pr.xyz;
            let bq = dot(oc, rd);
            if (bq > pr.w) { continue; }
            if (dot(oc, oc) - bq * bq > pr.w * pr.w) { continue; }
            let h = raySupportHit(bodyRender[u32(bi)], ro, rd, 18, 5e-5);
            if (h.ok && h.t > 1e-3) { return 0.0; }
          }
        }
      }
    }
    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) { tCur = tMax.x; cell.x += step.x; tMax.x += tDelta.x; }
      else { tCur = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    } else {
      if (tMax.y < tMax.z) { tCur = tMax.y; cell.y += step.y; tMax.y += tDelta.y; }
      else { tCur = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    }
    if (tCur > tEnd || any(cell < vec3i(-1)) || any(cell > vec3i(G))) { break; }
  }
  return 1.0;
}

@compute @workgroup_size(8, 8)
fn csExactGt(@builtin(global_invocation_id) id: vec3u) {
  let gx = id.x;
  let gy = id.y;
  if (gx >= gt.evalW || gy >= gt.evalH) { return; }
  let fx = f32(gx * gt.stride) + 0.5;
  let fy = f32(gy * gt.stride) + 0.5;
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, vec2f(fx, fy));
  let sunDir = normalize(vu.sunDir.xyz);
  let pix = gy * gt.evalW + gx;

  let hit = traceExactPrimary(ro, rd);
  if (hit.id >= 0) {
    let p = ro + rd * hit.t;
    let br = bodyRender[u32(hit.id)];
    let colPack = unpack4x8unorm(br.p2_col.y);
    let rough = clamp(unpack2x16float(br.p2_col.x).y, 0.08, 0.95);
    let vis = select(1.0, traceExactShadow(p + hit.n * 0.008, sunDir, hit.id), (gt.exactShadow > 0u));
    let rgb = shadePbrSurface(p, hit.n, rd, colPack.rgb, rough, colPack.a, sunDir, vis, false);
    outPosId[pix] = vec4f(p, f32(hit.id));
    outNorm[pix] = vec4f(hit.n, 1.0);
    outRgba[pix] = vec4f(rgb, 1.0);
    return;
  }

  outPosId[pix] = vec4f(0.0, 0.0, 0.0, -1.0);
  outNorm[pix] = vec4f(0.0, 1.0, 0.0, 0.0);
  if (rd.y < -1e-5) {
    let tFloor = -ro.y / rd.y;
    if (tFloor > 0.0 && tFloor < vu.camFwd.w) {
      let p = ro + rd * tFloor;
      let n = vec3f(0.0, 1.0, 0.0);
      let alb = floorAlbedo(p, vu.viewDim.w);
      let vis = select(1.0, traceExactShadow(p + n * 0.008, sunDir, -1), (gt.exactShadow > 0u));
      outRgba[pix] = vec4f(shadePbrSurface(p, n, rd, alb, 0.68, 0.0, sunDir, vis, true), 1.0);
      return;
    }
  }
  outRgba[pix] = vec4f(acesTonemap(skyColor(rd, sunDir)), 1.0);
}
`;

// ============================================================ 12. Display Composite (Single / Split / Exact GT / Normal Error Heatmap)
export const SHADER_DISPLAY_COMPOSITE = /* wgsl */`
struct DispU {
  mode: u32,    // 0 = texA, 1 = split(texA | texB), 2 = exact GT (gtRgba buf), 3 = normal err heatmap (texA gbNorm vs gtNorm buf)
  splitX: f32,  // 0..1
  w: f32,
  h: f32,
  evalW: u32,
  evalH: u32,
  stride: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> du: DispU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> gtRgba: array<vec4f>;
@group(0) @binding(4) var<storage, read> gtNorm: array<vec4f>;

fn heatColor(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  // Dark blue -> cyan -> yellow -> bright red (0..18 deg normal error)
  let c0 = vec3f(0.06, 0.09, 0.20);
  let c1 = vec3f(0.08, 0.56, 0.72);
  let c2 = vec3f(0.96, 0.82, 0.18);
  let c3 = vec3f(0.96, 0.16, 0.12);
  if (t < 0.33) { return mix(c0, c1, t * 3.0); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) * 3.0); }
  return mix(c2, c3, (t - 0.66) * 3.0);
}

@vertex fn vsDisp(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsDisp(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(clamp(vec2i(frag.xy), vec2i(0), vec2i(i32(du.w) - 1, i32(du.h) - 1)));
  if (du.mode == 0u) {
    return textureLoad(texA, xy, 0);
  }
  if (du.mode == 1u) {
    let pxSplit = du.splitX * du.w;
    if (abs(frag.x - pxSplit) <= 1.25) {
      return vec4f(0.95, 0.96, 0.98, 1.0);
    }
    if (frag.x < pxSplit) {
      return textureLoad(texA, xy, 0);
    }
    return textureLoad(texB, xy, 0);
  }
  let gx = min(u32(xy.x) / max(du.stride, 1u), du.evalW - 1u);
  let gy = min(u32(xy.y) / max(du.stride, 1u), du.evalH - 1u);
  let pix = gy * du.evalW + gx;
  if (du.mode == 2u) {
    return gtRgba[pix];
  }
  // Mode 3: Normal error heatmap (texA = renderer gbNorm at exact eval pixel, gtNorm = analytical GT normal)
  let fx = min(i32(gx * du.stride), i32(du.w) - 1);
  let fy = min(i32(gy * du.stride), i32(du.h) - 1);
  let na = textureLoad(texA, vec2i(fx, fy), 0);
  let nb = gtNorm[pix];
  let hitA = na.w > 0.5;
  let hitB = nb.w > 0.5;
  if (!hitA && !hitB) { return vec4f(0.05, 0.06, 0.09, 1.0); }
  if (hitA != hitB) { return vec4f(1.0, 0.15, 0.85, 1.0); } // magenta = silhouette hole/overhang!
  let c = clamp(dot(normalize(na.xyz), normalize(nb.xyz)), -1.0, 1.0);
  let deg = acos(c) * 57.2957795;
  return vec4f(heatColor(deg / 18.0), 1.0);
}
`;
