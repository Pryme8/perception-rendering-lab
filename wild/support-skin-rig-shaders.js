// Shaders for wild/support-skin-rig.html
// Frontier 4: Exact log-sum-exp Smooth Support-Function Articulated Character / Mech Skinning
// + Exact Limb-to-Limb Ragdoll Collision vs Fair Hardware GPU-Skinned LBS & DQS Triangle Rigs.
//
// Hard WebGPU guarantees enforced across every stage:
//  - <= 8 storage buffers per stage
//  - MRT = 16 B/sample (1x rgba32uint + depth32float) <= 32 B/sample
//  - Workgroup shared memory <= 16,384 B
//  - Zero WGSL reserved keywords, parenthesized select(..., (cond)), strict uniformity,
//    var arrays for runtime indexing, no INDIRECT|STORAGE(read_write) aliasing, firstInstance = 0.

export const BONES_PER_RIG = 14;
export const GRID_X = 96;
export const GRID_Y = 4;
export const GRID_Z = 96;
export const GRID_CELLS = GRID_X * GRID_Y * GRID_Z; // 36,864 cells
export const CELL_CAP = 24;                         // 24 limbs/cell -> 3.54 MB

// Rest-pose 14-bone biomechanical / armored-synthoid rig definition (meters, ~1.84m athletic stature)
// Shared identically by CPU rest-mesh builder, CPU volume/collider metrics, and GPU WGSL FK.
export const REST_RIG_SPEC = [
  // 0: Torso (Pelvis -> Upper Chest)
  { name: 'torso', parent: -1, halfLen: 0.245, tau: 0.026, rA: 0.125, rB: 0.145, rx: 0.205, ry: 0.215, rz: 0.135, mOff: [0.0, 0.085, 0.015], jointRest: [0.0, 0.94, 0.0], dirRest: [0, 1, 0], matKind: 0 },
  // 1: Head / Visor Helm
  { name: 'head',  parent:  0, halfLen: 0.070, tau: 0.020, rA: 0.064, rB: 0.084, rx: 0.095, ry: 0.110, rz: 0.114, mOff: [0.0, 0.015, 0.018], jointRest: [0.0, 1.49, 0.01], dirRest: [0, 1, 0], matKind: 2 },
  // 2: Left Upper Arm (Shoulder -> Elbow)
  { name: 'lUpperArm', parent: 0, halfLen: 0.148, tau: 0.018, rA: 0.072, rB: 0.056, rx: 0.068, ry: 0.118, rz: 0.076, mOff: [0.0, 0.010, 0.014], jointRest: [-0.255, 1.375, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 3: Left Forearm (Elbow -> Wrist) - distinctly oval brachioradialis belly (rx=0.064 vs rz=0.043) so 140 deg twist is visually unmistakable
  { name: 'lForearm',  parent: 2, halfLen: 0.138, tau: 0.016, rA: 0.056, rB: 0.039, rx: 0.065, ry: 0.115, rz: 0.043, mOff: [0.0, -0.028, 0.008], jointRest: [-0.255, 1.079, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 4: Left Hand / Gauntlet
  { name: 'lHand',     parent: 3, halfLen: 0.055, tau: 0.013, rA: 0.038, rB: 0.032, rx: 0.048, ry: 0.058, rz: 0.028, mOff: [0.0, 0.005, 0.006], jointRest: [-0.255, 0.803, 0.0], dirRest: [0, -1, 0], matKind: 0 },
  // 5: Right Upper Arm
  { name: 'rUpperArm', parent: 0, halfLen: 0.148, tau: 0.018, rA: 0.072, rB: 0.056, rx: 0.068, ry: 0.118, rz: 0.076, mOff: [0.0, 0.010, 0.014], jointRest: [ 0.255, 1.375, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 6: Right Forearm
  { name: 'rForearm',  parent: 5, halfLen: 0.138, tau: 0.016, rA: 0.056, rB: 0.039, rx: 0.065, ry: 0.115, rz: 0.043, mOff: [0.0, -0.028, 0.008], jointRest: [ 0.255, 1.079, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 7: Right Hand
  { name: 'rHand',     parent: 6, halfLen: 0.055, tau: 0.013, rA: 0.038, rB: 0.032, rx: 0.048, ry: 0.058, rz: 0.028, mOff: [0.0, 0.005, 0.006], jointRest: [ 0.255, 0.803, 0.0], dirRest: [0, -1, 0], matKind: 0 },
  // 8: Left Thigh (Hip -> Knee)
  { name: 'lThigh',    parent: 0, halfLen: 0.215, tau: 0.022, rA: 0.084, rB: 0.066, rx: 0.086, ry: 0.170, rz: 0.096, mOff: [0.0, -0.015, 0.018], jointRest: [-0.115, 0.910, 0.0], dirRest: [0, -1, 0], matKind: 0 },
  // 9: Left Shin (Knee -> Ankle)
  { name: 'lShin',     parent: 8, halfLen: 0.205, tau: 0.018, rA: 0.064, rB: 0.046, rx: 0.066, ry: 0.155, rz: 0.078, mOff: [0.0, -0.035, -0.022], jointRest: [-0.115, 0.480, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 10: Left Foot / Boot (Ankle -> Toe)
  { name: 'lFoot',     parent: 9, halfLen: 0.088, tau: 0.015, rA: 0.048, rB: 0.038, rx: 0.052, ry: 0.085, rz: 0.042, mOff: [0.0, 0.010, -0.006], jointRest: [-0.115, 0.070, 0.0], dirRest: [0, 0, 1], matKind: 0 },
  // 11: Right Thigh
  { name: 'rThigh',    parent: 0, halfLen: 0.215, tau: 0.022, rA: 0.084, rB: 0.066, rx: 0.086, ry: 0.170, rz: 0.096, mOff: [0.0, -0.015, 0.018], jointRest: [ 0.115, 0.910, 0.0], dirRest: [0, -1, 0], matKind: 0 },
  // 12: Right Shin
  { name: 'rShin',     parent: 11, halfLen: 0.205, tau: 0.018, rA: 0.064, rB: 0.046, rx: 0.066, ry: 0.155, rz: 0.078, mOff: [0.0, -0.035, -0.022], jointRest: [ 0.115, 0.480, 0.0], dirRest: [0, -1, 0], matKind: 1 },
  // 13: Right Foot
  { name: 'rFoot',     parent: 12, halfLen: 0.088, tau: 0.015, rA: 0.048, rB: 0.038, rx: 0.052, ry: 0.085, rz: 0.042, mOff: [0.0, 0.010, -0.006], jointRest: [ 0.115, 0.070, 0.0], dirRest: [0, 0, 1], matKind: 0 },
];

// ============================================================ Shared Core WGSL
export const SKIN_RIG_CORE_WGSL = /* wgsl */`
const BONES_PER_RIG: u32 = 14u;

// Exact 64-byte live GPU bone state (14 * 64 = 896 B/rig -> 1.835 MB @ 2,048 rigs!)
// Used identically by Support-Map Rendering, Analytical Soft Shadows, Exact GT, and GJK/EPA Collision!
struct BoneLimb {
  pos_r: vec4f,   // xyz: limb world center C = 0.5*(A+B), w: exact conservative bound radius
  quat: vec4f,    // xyzw: unit orientation quaternion of limb & muscle belly
  p0: vec4u,      // x: (halfLen, tau) f16x2, y: (rA, rB) f16x2, z: (rx, ry) f16x2, w: (rz, mOffY) f16x2
  p1: vec4u,      // x: (mOffX, mOffZ) f16x2, y: rgba8unorm(albedo.rgb, metal), z: rgba8unorm(rough, accent, boneIdx/15, hitFlag), w: rigId*16 + boneIdx
};

// Skinning bone transform for hardware VS LBS (mat3x4) & DQS (dqReal, dqDual) — 80 B/bone
// Stores world-from-rest transform T_world * T_rest^-1 derived from the exact same live 14-bone skeleton.
struct SkinBone {
  m0: vec4f,      // row 0 of mat3x4 (LBS)
  m1: vec4f,      // row 1 of mat3x4 (LBS)
  m2: vec4f,      // row 2 of mat3x4 (LBS)
  dqReal: vec4f,  // unit rotation quaternion (DQS)
  dqDual: vec4f,  // dual translation quaternion (DQS)
};

// Per-rig root kinematics & visual palette (64 B/rig)
struct RigState {
  pos_yaw: vec4f,   // xyz: root xz + base y, w: facing yaw
  vel_ang: vec4f,   // xyz: root velocity, w: yaw rate
  anim: vec4f,      // x: phase, y: speed, z: role (0=hero, 1=crowd), w: impactEnergy
  cols: vec4u,      // x: primary armor rgba8, y: limb armor rgba8, z: helm/accent rgba8, w: flags
};

// Live elastic limb-to-limb collision deflection (32 B/limb)
struct LimbDeflect {
  disp_hit: vec4f,  // xyz: world deflection offset, w: recent contact impulse
  vel_pad: vec4f,   // xyz: deflection velocity, w: floorContact
};

struct LimbParams {
  halfLen: f32,
  tau: f32,
  rA: f32,
  rB: f32,
  rx: f32,
  ry: f32,
  rz: f32,
  mOff: vec3f,
};

struct RayHit {
  t: f32,
  n: vec3f,
  locP: vec3f,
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

fn qMul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn qConj(q: vec4f) -> vec4f {
  return vec4f(-q.xyz, q.w);
}

fn qFromAxisAngle(ax: vec3f, ang: f32) -> vec4f {
  let h = 0.5 * ang;
  return vec4f(ax * sin(h), cos(h));
}

fn dqFromRT(q: vec4f, tr: vec3f) -> array<vec4f, 2> {
  let qt = vec4f(tr.x, tr.y, tr.z, 0.0);
  let qd = 0.5 * qMul(qt, q);
  return array<vec4f, 2>(q, qd);
}

fn unpackLimb(b: BoneLimb) -> LimbParams {
  let a0 = unpack2x16float(b.p0.x);
  let a1 = unpack2x16float(b.p0.y);
  let a2 = unpack2x16float(b.p0.z);
  let a3 = unpack2x16float(b.p0.w);
  let a4 = unpack2x16float(b.p1.x);
  return LimbParams(a0.x, max(a0.y, 1e-4), a1.x, a1.y, a2.x, a2.y, a3.x, vec3f(a4.x, a3.y, a4.y));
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

// Exact perspective-homogenized C^infinity log-sum-exp smooth convex-hull support mapping:
//   S_segment(d) = tau*|d| * log(exp(hA/(tau*|d|)) + exp(hB/(tau*|d|)) + exp(hM/(tau*|d|)))
// For unit d:
//   hA = dot(A, d) + rA,  gA = A + rA*d
//   hB = dot(B, d) + rB,  gB = B + rB*d
//   hM = dot(M, d) + |sM*d|,  gM = M + (sM*sM*d)/|sM*d|
//   grad S_segment(d) = wA*gA + wB*gB + wM*gM + (tau * H(w)) * d
// Strictly convex, 1-homogeneous, Euler-exact (dot(d, grad S(d)) == S(d)), C^infinity everywhere!
fn supLimbLocal(lp: LimbParams, dIn: vec3f) -> vec3f {
  let d = normalize(dIn);
  let invTau = 1.0 / lp.tau;

  let A = vec3f(0.0, -lp.halfLen, 0.0);
  let B = vec3f(0.0,  lp.halfLen, 0.0);
  let hA = -lp.halfLen * d.y + lp.rA;
  let hB =  lp.halfLen * d.y + lp.rB;

  let sM = vec3f(lp.rx, lp.ry, lp.rz);
  let sd = sM * d;
  let lM = sqrt(max(dot(sd, sd), 1e-12));
  let hM = dot(lp.mOff, d) + lM;

  let mx = max(max(hA, hB), hM);
  let uA = (hA - mx) * invTau;
  let uB = (hB - mx) * invTau;
  let uM = (hM - mx) * invTau;

  let eA = exp(max(uA, -60.0));
  let eB = exp(max(uB, -60.0));
  let eM = exp(max(uM, -60.0));
  let sumE = eA + eB + eM;
  let invSum = 1.0 / sumE;
  let wA = eA * invSum;
  let wB = eB * invSum;
  let wM = eM * invSum;

  // Shannon entropy H(w) = log(sumE) - sum_k w_k * u_k >= 0 guarantees exact 1-homogeneity
  let ent = max(log(sumE) - (wA * uA + wB * uB + wM * uM), 0.0);

  let gA = A + lp.rA * d;
  let gB = B + lp.rB * d;
  let gM = lp.mOff + (sM * sd) / lM;

  return wA * gA + wB * gB + wM * gM + (lp.tau * ent) * d;
}

fn wsupLimb(b: BoneLimb, origin: vec3f, dWorld: vec3f) -> vec3f {
  let dLoc = qRotInv(b.quat, dWorld);
  let lp = unpackLimb(b);
  let xLoc = supLimbLocal(lp, dLoc);
  return qRot(b.quat, xLoc) + (b.pos_r.xyz - origin);
}

// Exact conservative local OBB of S_segment(d) in 6 closed-form scalar ops!
fn localLimbObb(lp: LimbParams) -> array<vec3f, 2> {
  let pad = lp.tau * 1.12 + 0.004;
  let rEnd = max(lp.rA, lp.rB);
  let xMin = min(-rEnd, lp.mOff.x - lp.rx) - pad;
  let xMax = max( rEnd, lp.mOff.x + lp.rx) + pad;
  let yMin = min(-lp.halfLen - lp.rA, lp.mOff.y - lp.ry) - pad;
  let yMax = max( lp.halfLen + lp.rB, lp.mOff.y + lp.ry) + pad;
  let zMin = min(-rEnd, lp.mOff.z - lp.rz) - pad;
  let zMax = max( rEnd, lp.mOff.z + lp.rz) + pad;
  return array<vec3f, 2>(vec3f(xMin, yMin, zMin), vec3f(xMax, yMax, zMax));
}

fn perp2(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri2(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cross2(a, b);
  let s2 = cross2(b, c);
  let s3 = cross2(c, a);
  return (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0);
}

// Exact 2D-projected GJK + front-simplex refinement ray-support intersection on S_segment(d)
fn raySupportLimbHit(b: BoneLimb, ro: vec3f, rd: vec3f, maxIter: i32, relTol: f32) -> RayHit {
  var res: RayHit;
  res.t = 1e9;
  res.n = vec3f(0.0, 1.0, 0.0);
  res.locP = vec3f(0.0);
  res.ok = false;

  let rb = b.pos_r.w;
  let oc = ro - b.pos_r.xyz;
  let bq = dot(oc, rd);
  if (bq > rb) { return res; }
  if (dot(oc, oc) - bq * bq > rb * rb) { return res; }

  let o = qRotInv(b.quat, oc);
  let d = normalize(qRotInv(b.quat, rd));
  let lp = unpackLimb(b);

  let refAx = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(d.x) > 0.7));
  let e1 = normalize(cross(d, refAx));
  let e2 = cross(d, e1);

  var w = vec2f(dot(o, e1), dot(o, e2));
  if (dot(w, w) < 1e-12) { w = vec2f(1.0, 0.0); }
  var dA = normalize(w.x * e1 + w.y * e2);
  var A = supLimbLocal(lp, dA);
  var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.0) { return res; }

  w = -a;
  if (dot(w, w) < 1e-14) { w = vec2f(1.0, 0.0); }
  var dB = normalize(w.x * e1 + w.y * e2);
  var B = supLimbLocal(lp, dB);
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
    C = supLimbLocal(lp, dC);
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
    let X = supLimbLocal(lp, m);
    let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == maxIter) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri2(x, a, bb)) { C = X; cc = x; dC = m; }
    else if (inTri2(x, bb, cc)) { A = X; a = x; dA = m; }
    else { B = X; bb = x; dB = m; }
  }

  // Smooth C^infinity normal refinement via barycentric blend of exact vertex support normals
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > 0.65 && tp - tl > 1e-6 * rb) {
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
  res.locP = o + d * tHit;
  res.ok = true;
  return res;
}
`;

// ============================================================ 1. GPU 14-Bone Skeletal Animation + Exact Floor Contact
// Storage buffers: 4 (rigStates rw, limbDeflect rw, boneLimbs rw, skinBones rw) <= 8
export const SHADER_ANIM_KINEMATICS = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct AnimU {
  dt: f32,
  simTime: f32,
  nRigs: u32,
  arenaHalf: f32,
  heroBendRad: f32,
  heroTwistRad: f32,
  runFlag: f32,
  camMode: u32,    // 0 = crowd_overview, 1 = joint_closeup
};

@group(0) @binding(0) var<uniform> au: AnimU;
@group(0) @binding(1) var<storage, read_write> rigStates: array<RigState>;
@group(0) @binding(2) var<storage, read_write> limbDeflect: array<LimbDeflect>;
@group(0) @binding(3) var<storage, read_write> boneLimbs: array<BoneLimb>;
@group(0) @binding(4) var<storage, read_write> skinBones: array<SkinBone>;

fn packLimbGeom(
  halfLen: f32, tau: f32, rA: f32, rB: f32,
  rx: f32, ry: f32, rz: f32, mOff: vec3f,
  colMat: u32, roughAcc: u32, rigId: u32, boneIdx: u32,
  centerW: vec3f, qW: vec4f
) -> BoneLimb {
  let rEndA = halfLen + rA;
  let rEndB = halfLen + rB;
  let rM = length(mOff) + max(rx, max(ry, rz));
  let boundR = max(max(rEndA, rEndB), rM) + tau * 1.12 + 0.005;
  var bl: BoneLimb;
  bl.pos_r = vec4f(centerW, boundR);
  bl.quat = normalize(qW);
  bl.p0 = vec4u(
    pack2x16float(vec2f(halfLen, tau)),
    pack2x16float(vec2f(rA, rB)),
    pack2x16float(vec2f(rx, ry)),
    pack2x16float(vec2f(rz, mOff.y))
  );
  bl.p1 = vec4u(
    pack2x16float(vec2f(mOff.x, mOff.z)),
    colMat,
    roughAcc,
    (rigId << 4u) | (boneIdx & 15u)
  );
  return bl;
}

// Compute SkinBone (LBS mat3x4 + DQS dqReal/dqDual) from world (qW, jointW) and rest (qRest, jointRest)
fn makeSkinBone(qW: vec4f, jointW: vec3f, qRest: vec4f, jointRest: vec3f) -> SkinBone {
  let qRel = normalize(qMul(qW, qConj(qRest)));
  let tRel = jointW - qRot(qRel, jointRest);
  let c0 = qRot(qRel, vec3f(1.0, 0.0, 0.0));
  let c1 = qRot(qRel, vec3f(0.0, 1.0, 0.0));
  let c2 = qRot(qRel, vec3f(0.0, 0.0, 1.0));
  let dq = dqFromRT(qRel, tRel);
  var sb: SkinBone;
  sb.m0 = vec4f(c0.x, c1.x, c2.x, tRel.x);
  sb.m1 = vec4f(c0.y, c1.y, c2.y, tRel.y);
  sb.m2 = vec4f(c0.z, c1.z, c2.z, tRel.z);
  sb.dqReal = dq[0];
  sb.dqDual = dq[1];
  return sb;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let rigId = gid.x;
  if (rigId >= au.nRigs) { return; }

  var rs = rigStates[rigId];
  let isHero = (rigId == 0u);
  let dt = au.dt * au.runFlag;

  // Integrate crowd rig locomotion & arena wall bounce (hero stays centered at origin)
  if (!isHero && dt > 0.0) {
    let phase = rs.anim.x + dt * rs.anim.y;
    rs.anim.x = phase;
    let speed = 1.15 + 0.45 * sin(f32(rigId) * 1.73);
    let steer = 0.35 * sin(au.simTime * 0.45 + f32(rigId) * 0.91);
    rs.pos_yaw.w += (steer + rs.vel_ang.w) * dt;
    rs.vel_ang.w *= exp(-3.5 * dt);

    let fwd = vec3f(sin(rs.pos_yaw.w), 0.0, cos(rs.pos_yaw.w));
    let targetVel = fwd * speed;
    rs.vel_ang = vec4f(mix(rs.vel_ang.xyz, targetVel, clamp(dt * 3.0, 0.0, 1.0)), rs.vel_ang.w);
    rs.pos_yaw = vec4f(rs.pos_yaw.xyz + rs.vel_ang.xyz * dt, rs.pos_yaw.w);

    // Keep hero showcase circle (r = 1.55m) clear of crowd rigs so closeup camera is unobstructed
    let dHero = length(rs.pos_yaw.xz);
    if (dHero < 1.55) {
      let nOut = select(vec2f(1.0, 0.0), rs.pos_yaw.xz / max(dHero, 1e-4), (dHero > 1e-4));
      rs.pos_yaw.x = nOut.x * 1.55;
      rs.pos_yaw.z = nOut.y * 1.55;
      rs.pos_yaw.w = atan2(nOut.x, nOut.y);
    }

    // Soft arena boundary steer-back
    let lim = au.arenaHalf - 1.0;
    if (abs(rs.pos_yaw.x) > lim) {
      rs.pos_yaw.x = clamp(rs.pos_yaw.x, -lim, lim);
      rs.pos_yaw.w = atan2(-rs.pos_yaw.x, -rs.pos_yaw.z) + 0.4 * sin(f32(rigId));
    }
    if (abs(rs.pos_yaw.z) > lim) {
      rs.pos_yaw.z = clamp(rs.pos_yaw.z, -lim, lim);
      rs.pos_yaw.w = atan2(-rs.pos_yaw.x, -rs.pos_yaw.z) + 0.4 * cos(f32(rigId));
    }
    rs.anim.w *= exp(-4.0 * dt);
    rigStates[rigId] = rs;
  } else if (isHero && dt > 0.0) {
    rs.anim.x += dt * 1.35;
    rs.pos_yaw = vec4f(0.0, 0.0, 0.0, 0.0);
    rigStates[rigId] = rs;
  }

  // Spring-damper decay on per-limb elastic collision deflections
  let baseIdx = rigId * BONES_PER_RIG;
  var defl: array<vec3f, 14>;
  for (var bi: u32 = 0u; bi < 14u; bi++) {
    var ld = limbDeflect[baseIdx + bi];
    if (dt > 0.0) {
      let kSpring = 42.0;
      let kDamp = 9.5;
      let acc = -kSpring * ld.disp_hit.xyz - kDamp * ld.vel_pad.xyz;
      ld.vel_pad = vec4f(ld.vel_pad.xyz + acc * dt, ld.vel_pad.w);
      ld.disp_hit = vec4f(clamp(ld.disp_hit.xyz + ld.vel_pad.xyz * dt, vec3f(-0.18), vec3f(0.18)), ld.disp_hit.w * exp(-5.0 * dt));
      limbDeflect[baseIdx + bi] = ld;
    }
    defl[bi] = ld.disp_hit.xyz;
  }

  // Kinematic angles for this rig
  let ph = rs.anim.x;
  let yawQ = qFromAxisAngle(vec3f(0.0, 1.0, 0.0), rs.pos_yaw.w);

  // Hero rig: dramatic symmetric martial power-flex showcase with exact au.heroBendRad (145 deg) & au.heroTwistRad (140 deg)
  // Crowd rigs: dynamic running / parkour / martial stride with high knee & elbow flex + forearm twist
  var pelvisY = 0.94;
  var torsoPitch = 0.0;
  var torsoRoll = 0.0;
  var headYaw = 0.0;
  var headPitch = 0.0;

  var lShPitch = 0.0; var lShRoll = 0.0; var lShYaw = 0.0;
  var rShPitch = 0.0; var rShRoll = 0.0; var rShYaw = 0.0;
  var lElbowBend = 0.0; var rElbowBend = 0.0;
  var lForeTwist = 0.0; var rForeTwist = 0.0;

  var lHipPitch = 0.0; var rHipPitch = 0.0;
  var lHipRoll = 0.0; var rHipRoll = 0.0;
  var lKneeBend = 0.0; var rKneeBend = 0.0;
  var lAnklePitch = 0.0; var rAnklePitch = 0.0;

  if (isHero) {
    // Symmetric extreme flex-and-twist showcase so split-screen at x=0.50 compares L & R arms simultaneously!
    let breath = select(0.0, 0.015 * sin(ph * 1.4), (au.runFlag > 0.5));
    let subtle = select(0.0, 0.06 * sin(ph * 0.9), (au.runFlag > 0.5));
    let bendNow = clamp(au.heroBendRad + subtle, 0.0, 2.75);
    let twistNow = clamp(au.heroTwistRad + subtle * 0.8, 0.0, 2.75);

    pelvisY = 0.88 + breath;
    torsoPitch = 0.06;
    headPitch = -0.04 + select(0.0, 0.02 * sin(ph), (au.runFlag > 0.5));
    // Arms lifted forward & slightly out so both 145 deg bent elbows & 140 deg twisted forearms are prominently framed!
    lShPitch = -0.92;
    rShPitch = -0.92;
    lShRoll  = -0.48;
    rShRoll  =  0.48;
    lShYaw   =  0.22;
    rShYaw   = -0.22;
    lElbowBend = bendNow;
    rElbowBend = bendNow;
    lForeTwist =  twistNow;
    rForeTwist = -twistNow;

    // Athletic martial stance with deeply flexed knees
    lHipPitch = -0.34;
    rHipPitch = -0.34;
    lHipRoll  = -0.14;
    rHipRoll  =  0.14;
    lKneeBend = min(bendNow * 0.48, 1.15);
    rKneeBend = min(bendNow * 0.48, 1.15);
    lAnklePitch = -0.32;
    rAnklePitch = -0.32;
  } else {
    let s1 = sin(ph);
    let c1 = cos(ph);
    let s2 = sin(ph * 2.0);
    let stride = 0.85 + 0.20 * sin(f32(rigId) * 0.77);
    let martial = select(0.0, 1.0, ((rigId % 3u) == 0u));

    pelvisY = 0.90 + 0.055 * abs(s1) - 0.04 * martial;
    torsoPitch = 0.14 + 0.06 * s2 + 0.08 * martial;
    torsoRoll = 0.08 * s1;
    headYaw = -0.14 * s1;
    headPitch = -0.08;

    lShPitch = -0.55 * s1 * stride - 0.55 * martial;
    rShPitch =  0.55 * s1 * stride - 0.55 * martial;
    lShRoll  = -0.22 - 0.18 * martial;
    rShRoll  =  0.22 + 0.18 * martial;

    // High elbow & knee bends + forearm twists throughout the crowd
    lElbowBend = 0.95 + 0.75 * max(0.0, s1) + 0.55 * martial;
    rElbowBend = 0.95 + 0.75 * max(0.0, -s1) + 0.55 * martial;
    lForeTwist = 1.45 * (0.5 + 0.5 * c1) + 0.65 * martial;
    rForeTwist = -1.45 * (0.5 - 0.5 * c1) - 0.65 * martial;

    lHipPitch = -0.78 * s1 * stride - 0.12;
    rHipPitch =  0.78 * s1 * stride - 0.12;
    lHipRoll  = -0.06;
    rHipRoll  =  0.06;
    lKneeBend = 0.35 + 1.55 * max(0.0, -c1);
    rKneeBend = 0.35 + 1.55 * max(0.0,  c1);
    lAnklePitch = -0.25 * s1;
    rAnklePitch =  0.25 * s1;
  }

  // Rest orientations for mapping bone-local +Y to rest direction:
  // Torso/Head: dir=(0,1,0) -> qRest = (0,0,0,1)
  // Arms/Legs:  dir=(0,-1,0) -> 180 deg around X: qRest = (1,0,0,0) -> maps +Y to -Y, +Z to -Z
  // Wait: let's define bone local +Y as pointing from proximal joint A to distal joint B!
  // For Torso/Head: A=bottom, B=top -> qRest = identity (0,0,0,1)
  // For Arms/Legs:  A=proximal(top), B=distal(bottom) -> qRest = qFromAxisAngle(vec3f(0,0,1), PI) = (0,0,1,0)?
  // Wait: rotating around Z by PI maps +Y->-Y, +X->-X, +Z->+Z! Keeping +Z forward is super clean!
  // Let's check: with qRestDown = (0, 0, 1, 0):
  //   qRot(qRestDown, (0, 1, 0)) = (0, -1, 0) (proximal->distal goes DOWN)
  //   qRot(qRestDown, (0, 0, 1)) = (0,  0, 1) (anterior +Z stays FORWARD!)
  //   qRot(qRestDown, (1, 0, 0)) = (-1, 0, 0)
  // For Feet: A=heel/ankle, B=toe (+Z forward) -> qRestFoot = qFromAxisAngle(vec3f(1,0,0), 0.5*PI):
  //   qRot(qRestFoot, (0, 1, 0)) = (0, 0, 1) (heel->toe goes FORWARD +Z)
  //   qRot(qRestFoot, (0, 0, 1)) = (0,-1, 0)
  //   qRot(qRestFoot, (1, 0, 0)) = (1, 0, 0)
  let qId = vec4f(0.0, 0.0, 0.0, 1.0);
  let qRestDown = vec4f(0.0, 0.0, 1.0, 0.0);
  let qRestFoot = vec4f(0.70710678, 0.0, 0.0, 0.70710678);

  // ---- Forward Kinematics (world space, then exact floor clamp via S_segment(0,-1,0)) ----
  let rootPos = vec3f(rs.pos_yaw.x, pelvisY, rs.pos_yaw.z);
  let qTorso = normalize(qMul(yawQ, qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), torsoPitch), qFromAxisAngle(vec3f(0.0, 0.0, 1.0), torsoRoll))));

  // Joint positions & bone orientations
  var jPos: array<vec3f, 14>;
  var qBone: array<vec4f, 14>;      // Visual / support-map orientation (forearm carries 0.5*twist for anatomical muscle belly)
  var qSkin: array<vec4f, 14>;      // Hardware skinning orientation (forearm untwisted at elbow; hand carries 1.0*twist -> pure axial twist blend!)

  // 0: Torso (A = pelvis at rootPos, B = neck base)
  jPos[0] = rootPos;
  qBone[0] = qTorso;
  qSkin[0] = qTorso;

  // 1: Head
  jPos[1] = jPos[0] + qRot(qTorso, vec3f(0.0, 0.55, 0.01));
  let qHead = normalize(qMul(qTorso, qMul(qFromAxisAngle(vec3f(0.0, 1.0, 0.0), headYaw), qFromAxisAngle(vec3f(1.0, 0.0, 0.0), headPitch))));
  qBone[1] = qHead;
  qSkin[1] = qHead;

  // 2: Left Upper Arm
  jPos[2] = jPos[0] + qRot(qTorso, vec3f(-0.255, 0.435, 0.0));
  let qLSh = qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), lShPitch), qMul(qFromAxisAngle(vec3f(0.0, 0.0, 1.0), lShRoll), qFromAxisAngle(vec3f(0.0, 1.0, 0.0), lShYaw)));
  let qLU = normalize(qMul(qTorso, qMul(qLSh, qRestDown)));
  qBone[2] = qLU;
  qSkin[2] = qLU;

  // 3: Left Forearm (elbow flexes forward: positive angle around local +X bends +Y toward +Z? Check: in qRestDown, +Y is -Y_world, +X is -X_world, +Z is +Z_world -> rotating by +ang around X maps +Y to cos*Y + sin*Z = forward! Wait: rotX(+a)*(0,1,0) = (0, cos a, sin a), so +a bends distal forearm FORWARD (+Z)!)
  jPos[3] = jPos[2] + qRot(qLU, vec3f(0.0, 0.296, 0.0));
  let qLF_base = normalize(qMul(qLU, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), lElbowBend)));
  qBone[3] = normalize(qMul(qLF_base, qFromAxisAngle(vec3f(0.0, 1.0, 0.0), lForeTwist * 0.5)));
  qSkin[3] = qLF_base;

  // 4: Left Hand (carries full 1.0 * twist around forearm Y axis)
  jPos[4] = jPos[3] + qRot(qLF_base, vec3f(0.0, 0.276, 0.0));
  let qLH = normalize(qMul(qLF_base, qFromAxisAngle(vec3f(0.0, 1.0, 0.0), lForeTwist)));
  qBone[4] = qLH;
  qSkin[4] = qLH;

  // 5: Right Upper Arm
  jPos[5] = jPos[0] + qRot(qTorso, vec3f(0.255, 0.435, 0.0));
  let qRSh = qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), rShPitch), qMul(qFromAxisAngle(vec3f(0.0, 0.0, 1.0), rShRoll), qFromAxisAngle(vec3f(0.0, 1.0, 0.0), rShYaw)));
  let qRU = normalize(qMul(qTorso, qMul(qRSh, qRestDown)));
  qBone[5] = qRU;
  qSkin[5] = qRU;

  // 6: Right Forearm
  jPos[6] = jPos[5] + qRot(qRU, vec3f(0.0, 0.296, 0.0));
  let qRF_base = normalize(qMul(qRU, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), rElbowBend)));
  qBone[6] = normalize(qMul(qRF_base, qFromAxisAngle(vec3f(0.0, 1.0, 0.0), rForeTwist * 0.5)));
  qSkin[6] = qRF_base;

  // 7: Right Hand
  jPos[7] = jPos[6] + qRot(qRF_base, vec3f(0.0, 0.276, 0.0));
  let qRH = normalize(qMul(qRF_base, qFromAxisAngle(vec3f(0.0, 1.0, 0.0), rForeTwist)));
  qBone[7] = qRH;
  qSkin[7] = qRH;

  // 8: Left Thigh
  jPos[8] = jPos[0] + qRot(qTorso, vec3f(-0.115, -0.030, 0.0));
  let qLTh = normalize(qMul(yawQ, qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), lHipPitch), qMul(qFromAxisAngle(vec3f(0.0, 0.0, 1.0), lHipRoll), qRestDown))));
  qBone[8] = qLTh;
  qSkin[8] = qLTh;

  // 9: Left Shin (knee bends backward: -lKneeBend around local +X)
  jPos[9] = jPos[8] + qRot(qLTh, vec3f(0.0, 0.430, 0.0));
  let qLShn = normalize(qMul(qLTh, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), -lKneeBend)));
  qBone[9] = qLShn;
  qSkin[9] = qLShn;

  // 10: Left Foot
  jPos[10] = jPos[9] + qRot(qLShn, vec3f(0.0, 0.410, 0.0));
  let qLFt = normalize(qMul(qLShn, qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), 1.5707963 + lAnklePitch), qId)));
  qBone[10] = qLFt;
  qSkin[10] = qLFt;

  // 11: Right Thigh
  jPos[11] = jPos[0] + qRot(qTorso, vec3f(0.115, -0.030, 0.0));
  let qRTh = normalize(qMul(yawQ, qMul(qFromAxisAngle(vec3f(1.0, 0.0, 0.0), rHipPitch), qMul(qFromAxisAngle(vec3f(0.0, 0.0, 1.0), rHipRoll), qRestDown))));
  qBone[11] = qRTh;
  qSkin[11] = qRTh;

  // 12: Right Shin
  jPos[12] = jPos[11] + qRot(qRTh, vec3f(0.0, 0.430, 0.0));
  let qRShn = normalize(qMul(qRTh, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), -rKneeBend)));
  qBone[12] = qRShn;
  qSkin[12] = qRShn;

  // 13: Right Foot
  jPos[13] = jPos[12] + qRot(qRShn, vec3f(0.0, 0.410, 0.0));
  let qRFt = normalize(qMul(qRShn, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), 1.5707963 + rAnklePitch)));
  qBone[13] = qRFt;
  qSkin[13] = qRFt;

  // Constant bone geometry tables (identical to REST_RIG_SPEC!)
  var halfLens = array<f32, 14>(0.245, 0.070, 0.148, 0.138, 0.055, 0.148, 0.138, 0.055, 0.215, 0.205, 0.088, 0.215, 0.205, 0.088);
  var taus     = array<f32, 14>(0.026, 0.020, 0.018, 0.016, 0.013, 0.018, 0.016, 0.013, 0.022, 0.018, 0.015, 0.022, 0.018, 0.015);
  var rAs      = array<f32, 14>(0.125, 0.064, 0.072, 0.056, 0.038, 0.072, 0.056, 0.038, 0.084, 0.064, 0.048, 0.084, 0.064, 0.048);
  var rBs      = array<f32, 14>(0.145, 0.084, 0.056, 0.039, 0.032, 0.056, 0.039, 0.032, 0.066, 0.046, 0.038, 0.066, 0.046, 0.038);
  var rxs      = array<f32, 14>(0.205, 0.095, 0.068, 0.065, 0.048, 0.068, 0.065, 0.048, 0.086, 0.066, 0.052, 0.086, 0.066, 0.052);
  var rys      = array<f32, 14>(0.215, 0.110, 0.118, 0.115, 0.058, 0.118, 0.115, 0.058, 0.170, 0.155, 0.085, 0.170, 0.155, 0.085);
  var rzs      = array<f32, 14>(0.135, 0.114, 0.076, 0.043, 0.028, 0.076, 0.043, 0.028, 0.096, 0.078, 0.042, 0.096, 0.078, 0.042);
  var mOffYs   = array<f32, 14>(0.085, 0.015, 0.010, -0.028, 0.005, 0.010, -0.028, 0.005, -0.015, -0.035, 0.010, -0.015, -0.035, 0.010);
  var mOffZs   = array<f32, 14>(0.015, 0.018, 0.014,  0.008, 0.006, 0.014,  0.008, 0.006,  0.018, -0.022, -0.006, 0.018, -0.022, -0.006);
  var matKinds = array<u32, 14>(0u, 2u, 1u, 1u, 0u, 1u, 1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u);

  var restJoints = array<vec3f, 14>(
    vec3f( 0.000, 0.940, 0.00), vec3f( 0.000, 1.490, 0.01),
    vec3f(-0.255, 1.375, 0.00), vec3f(-0.255, 1.079, 0.00), vec3f(-0.255, 0.803, 0.00),
    vec3f( 0.255, 1.375, 0.00), vec3f( 0.255, 1.079, 0.00), vec3f( 0.255, 0.803, 0.00),
    vec3f(-0.115, 0.910, 0.00), vec3f(-0.115, 0.480, 0.00), vec3f(-0.115, 0.070, 0.00),
    vec3f( 0.115, 0.910, 0.00), vec3f( 0.115, 0.480, 0.00), vec3f( 0.115, 0.070, 0.00)
  );
  // Note: foot rest orientation = qMul(qRestDown, rotX(+90 deg))
  let qRestFootDown = normalize(qMul(qRestDown, qFromAxisAngle(vec3f(1.0, 0.0, 0.0), 1.5707963)));
  var restQuats = array<vec4f, 14>(
    qId, qId,
    qRestDown, qRestDown, qRestDown,
    qRestDown, qRestDown, qRestDown,
    qRestDown, qRestDown, qRestFootDown,
    qRestDown, qRestDown, qRestFootDown
  );

  // Build temporary limbs and compute EXACT analytical lowest Y via S_segment(0, -1, 0) for 0.00 mm floor contact!
  var tmpLimbs: array<BoneLimb, 14>;
  var minFloorY = 1e9;
  for (var bi: u32 = 0u; bi < 14u; bi++) {
    let hl = halfLens[bi];
    let cW = jPos[bi] + qRot(qBone[bi], vec3f(0.0, hl, 0.0)) + defl[bi];
    let colMat = select(
      select(rs.cols.x, rs.cols.y, (matKinds[bi] == 1u)),
      rs.cols.z,
      (matKinds[bi] == 2u)
    );
    let rough = select(0.36, 0.24, (matKinds[bi] == 2u));
    let roughAcc = pack4x8unorm(vec4f(rough, select(0.25, 0.85, isHero), f32(bi) / 15.0, 1.0));
    let bl = packLimbGeom(
      hl, taus[bi], rAs[bi], rBs[bi],
      rxs[bi], rys[bi], rzs[bi],
      vec3f(0.0, mOffYs[bi], mOffZs[bi]),
      colMat, roughAcc, rigId, bi, cW, qBone[bi]
    );
    tmpLimbs[bi] = bl;
    let lowPt = wsupLimb(bl, vec3f(0.0), vec3f(0.0, -1.0, 0.0));
    minFloorY = min(minFloorY, lowPt.y);
  }

  // Exact analytical floor lift so lowest support point sits at y = 0.0000 m (0.00 mm gap/penetration!)
  let liftY = select(0.0, -minFloorY, (minFloorY < 0.0 || isHero));
  for (var bi: u32 = 0u; bi < 14u; bi++) {
    var bl = tmpLimbs[bi];
    bl.pos_r.y += liftY;
    boneLimbs[baseIdx + bi] = bl;

    let jWorld = jPos[bi] + vec3f(0.0, liftY, 0.0) + defl[bi];
    skinBones[baseIdx + bi] = makeSkinBone(qSkin[bi], jWorld, restQuats[bi], restJoints[bi]);
  }
}
`;

// ============================================================ 2. Spatial Hash Grid + Exact GJK/EPA Limb Collision
// Storage buffers: 4 (cellCounts rw, physCnts rw, limbAcc rw, rigAcc rw) <= 8
export const SHADER_GRID_CLEAR = /* wgsl */`
struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> physCnts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> limbAcc: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> rigAcc: array<atomic<i32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx == 0u) {
    atomicStore(&physCnts[0], 0u); // pairs
    atomicStore(&physCnts[1], 0u); // epaJobs
    atomicStore(&physCnts[2], 0u); // contacts
    atomicStore(&physCnts[3], 0u); // overflowFlags (bit0=pairs, bit1=cellCap, bit2=contacts)
  }
  if (idx < ${GRID_CELLS}u) {
    atomicStore(&cellCounts[idx], 0u);
  }
  if (idx < gu.nLimbs) {
    let o = idx * 4u;
    atomicStore(&limbAcc[o + 0u], 0);
    atomicStore(&limbAcc[o + 1u], 0);
    atomicStore(&limbAcc[o + 2u], 0);
    atomicStore(&limbAcc[o + 3u], 0);
  }
  if (idx < gu.nRigs) {
    let o = idx * 4u;
    atomicStore(&rigAcc[o + 0u], 0);
    atomicStore(&rigAcc[o + 1u], 0);
    atomicStore(&rigAcc[o + 2u], 0);
    atomicStore(&rigAcc[o + 3u], 0);
  }
}
`;

export const SHADER_GRID_INSERT = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cellItems: array<u32>;
@group(0) @binding(4) var<storage, read_write> physCnts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= gu.nLimbs) { return; }
  let b = boneLimbs[i];
  let p = b.pos_r.xyz;
  let r = b.pos_r.w;

  let invSpanXZ = 1.0 / (2.0 * gu.arenaHalf);
  let invSpanY  = 1.0 / gu.maxY;
  let gx0 = i32(clamp(floor((p.x - r + gu.arenaHalf) * invSpanXZ * f32(${GRID_X})), 0.0, f32(${GRID_X - 1})));
  let gx1 = i32(clamp(floor((p.x + r + gu.arenaHalf) * invSpanXZ * f32(${GRID_X})), 0.0, f32(${GRID_X - 1})));
  let gy0 = i32(clamp(floor((p.y - r) * invSpanY * f32(${GRID_Y})), 0.0, f32(${GRID_Y - 1})));
  let gy1 = i32(clamp(floor((p.y + r) * invSpanY * f32(${GRID_Y})), 0.0, f32(${GRID_Y - 1})));
  let gz0 = i32(clamp(floor((p.z - r + gu.arenaHalf) * invSpanXZ * f32(${GRID_Z})), 0.0, f32(${GRID_Z - 1})));
  let gz1 = i32(clamp(floor((p.z + r + gu.arenaHalf) * invSpanXZ * f32(${GRID_Z})), 0.0, f32(${GRID_Z - 1})));

  for (var gz = gz0; gz <= gz1; gz++) {
    for (var gy = gy0; gy <= gy1; gy++) {
      for (var gx = gx0; gx <= gx1; gx++) {
        let cell = u32((gz * ${GRID_Y} + gy) * ${GRID_X} + gx);
        let slot = atomicAdd(&cellCounts[cell], 1u);
        if (slot < ${CELL_CAP}u) {
          cellItems[cell * ${CELL_CAP}u + slot] = i;
        } else {
          atomicOr(&physCnts[3], 2u);
        }
      }
    }
  }
}
`;

export const SHADER_BROAD = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(3) var<storage, read> cellItems: array<u32>;
@group(0) @binding(4) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> physCnts: array<atomic<u32>>;

fn limbMinCell(b: BoneLimb, invSpanXZ: f32, invSpanY: f32) -> vec3i {
  let p = b.pos_r.xyz;
  let r = b.pos_r.w;
  return vec3i(
    i32(clamp(floor((p.x - r + gu.arenaHalf) * invSpanXZ * f32(${GRID_X})), 0.0, f32(${GRID_X - 1}))),
    i32(clamp(floor((p.y - r) * invSpanY * f32(${GRID_Y})), 0.0, f32(${GRID_Y - 1}))),
    i32(clamp(floor((p.z - r + gu.arenaHalf) * invSpanXZ * f32(${GRID_Z})), 0.0, f32(${GRID_Z - 1})))
  );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let cell = gid.x;
  if (cell >= ${GRID_CELLS}u) { return; }
  let cnt = min(cellCounts[cell], ${CELL_CAP}u);
  if (cnt < 2u) { return; }

  let invSpanXZ = 1.0 / (2.0 * gu.arenaHalf);
  let invSpanY  = 1.0 / gu.maxY;
  let base = cell * ${CELL_CAP}u;
  for (var a: u32 = 0u; a < cnt; a++) {
    let ia = cellItems[base + a];
    let ba = boneLimbs[ia];
    let rigA = ba.p1.w >> 4u;
    let minA = limbMinCell(ba, invSpanXZ, invSpanY);
    for (var bIdx: u32 = a + 1u; bIdx < cnt; bIdx++) {
      let ib = cellItems[base + bIdx];
      let bb = boneLimbs[ib];
      let rigB = bb.p1.w >> 4u;
      if (rigA == rigB) { continue; }
      let dp = bb.pos_r.xyz - ba.pos_r.xyz;
      let rSum = ba.pos_r.w + bb.pos_r.w;
      if (dot(dp, dp) >= rSum * rSum) { continue; }

      // Exact multi-cell pair deduplication: emit ONLY in the canonical lowest shared cell!
      let minB = limbMinCell(bb, invSpanXZ, invSpanY);
      let ox = max(minA.x, minB.x);
      let oy = max(minA.y, minB.y);
      let oz = max(minA.z, minB.z);
      let firstCell = u32((oz * ${GRID_Y} + oy) * ${GRID_X} + ox);
      if (cell != firstCell) { continue; }

      let lo = min(ia, ib);
      let hi = max(ia, ib);
      let pi = atomicAdd(&physCnts[0], 1u);
      if (pi < gu.maxPairs) {
        pairs[pi] = vec2u(lo, hi);
      } else {
        atomicOr(&physCnts[3], 1u);
      }
    }
  }
}
`;

// Dedicated indirect builder pass (never aliases INDIRECT | STORAGE(read_write) in same pass!)
export const SHADER_PHYS_INDIRECT = /* wgsl */`
struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> physCnts: array<u32>;
@group(0) @binding(2) var<storage, read_write> indArgs: array<u32>; // [0..2]=gjk, [3..5]=epa, [6..8]=solve

@compute @workgroup_size(1)
fn main() {
  let nPairs = min(physCnts[0], gu.maxPairs);
  let nEpa   = min(physCnts[1], gu.maxPairs);
  let nCont  = min(physCnts[2], gu.maxContacts);
  indArgs[0] = (nPairs + 63u) / 64u; indArgs[1] = 1u; indArgs[2] = 1u;
  indArgs[3] = (nEpa   + 63u) / 64u; indArgs[4] = 1u; indArgs[5] = 1u;
  indArgs[6] = (nCont  + 63u) / 64u; indArgs[7] = 1u; indArgs[8] = 1u;
}
`;

// Exact 3D GJK on the exact same S_segment(d) support function!
export const SHADER_PHYS_GJK = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
struct EpaJob {
  ia: u32,
  ib: u32,
  p0: vec4f,
  p1: vec4f,
  p2: vec4f,
  p3: vec4f,
};

@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> physCnts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> epaJobs: array<EpaJob>;

fn mdiff(ba: BoneLimb, bb: BoneLimb, d: vec3f) -> vec3f {
  let o = ba.pos_r.xyz;
  return wsupLimb(ba, o, d) - wsupLimb(bb, o, -d);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let pi = gid.x;
  let nPairs = min(atomicLoad(&physCnts[0]), gu.maxPairs);
  if (pi >= nPairs) { return; }

  let pr = pairs[pi];
  let ba = boneLimbs[pr.x];
  let bb = boneLimbs[pr.y];

  var d = ba.pos_r.xyz - bb.pos_r.xyz;
  if (dot(d, d) < 1e-10) { d = vec3f(1.0, 0.0, 0.0); }
  d = normalize(d);

  var s0 = mdiff(ba, bb, d);
  if (dot(s0, d) < 0.0) { return; }
  d = -s0;
  if (dot(d, d) < 1e-12) { d = vec3f(0.0, 1.0, 0.0); }

  var s1 = s0; var s2 = s0; var s3 = s0;
  var nS = 1i;

  for (var it = 0; it < 18; it++) {
    let dl = length(d);
    if (dl < 1e-8) { break; }
    let dn = d / dl;
    let a = mdiff(ba, bb, dn);
    if (dot(a, dn) < 0.0) { return; }

    if (nS == 1i) {
      s1 = s0; s0 = a; nS = 2i;
      let ab = s1 - s0;
      let ao = -s0;
      let c = cross(ab, ao);
      if (dot(c, c) < 1e-12) {
        let ax = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(ab.x) > 0.7));
        d = cross(ab, ax);
      } else {
        d = cross(c, ab);
      }
    } else if (nS == 2i) {
      s2 = s1; s1 = s0; s0 = a; nS = 3i;
      let ab = s1 - s0;
      let ac = s2 - s0;
      let ao = -s0;
      var abc = cross(ab, ac);
      if (dot(cross(abc, ac), ao) > 0.0) {
        s1 = s2; nS = 2i; d = cross(cross(ac, ao), ac);
      } else if (dot(cross(ab, abc), ao) > 0.0) {
        nS = 2i; d = cross(cross(ab, ao), ab);
      } else {
        if (dot(abc, ao) > 0.0) { d = abc; }
        else { let tmp = s1; s1 = s2; s2 = tmp; d = -abc; }
      }
    } else {
      s3 = s2; s2 = s1; s1 = s0; s0 = a; nS = 4i;
      let ab = s1 - s0;
      let ac = s2 - s0;
      let ad = s3 - s0;
      let ao = -s0;
      let abc = cross(ab, ac);
      let acd = cross(ac, ad);
      let adb = cross(ad, ab);
      if (dot(abc, ao) > 0.0) {
        s3 = s2; nS = 3i; d = abc;
      } else if (dot(acd, ao) > 0.0) {
        s1 = s2; s2 = s3; nS = 3i; d = acd;
      } else if (dot(adb, ao) > 0.0) {
        s2 = s1; s1 = s3; nS = 3i; d = adb;
      } else {
        // Origin strictly enclosed in tetrahedron -> exact intersection!
        let ei = atomicAdd(&physCnts[1], 1u);
        if (ei < gu.maxPairs) {
          epaJobs[ei] = EpaJob(pr.x, pr.y, vec4f(s0, 0.0), vec4f(s1, 0.0), vec4f(s2, 0.0), vec4f(s3, 0.0));
        }
        return;
      }
    }
  }
}
`;

// Exact 3D Convex Horizon-Edge EPA penetration depth & normal on S_segment(d)
export const SHADER_PHYS_EPA = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
struct EpaJob {
  ia: u32,
  ib: u32,
  p0: vec4f,
  p1: vec4f,
  p2: vec4f,
  p3: vec4f,
};
struct Contact {
  ia: u32,
  ib: u32,
  depth: f32,
  pad0: f32,
  norm: vec4f, // xyz: unit outward separation normal of (A - B), pushing A by -n and B by +n
};

@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read> epaJobs: array<EpaJob>;
@group(0) @binding(3) var<storage, read_write> physCnts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;

fn mdiff(ba: BoneLimb, bb: BoneLimb, d: vec3f) -> vec3f {
  let o = ba.pos_r.xyz;
  return wsupLimb(ba, o, d) - wsupLimb(bb, o, -d);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let ei = gid.x;
  let nEpa = min(atomicLoad(&physCnts[1]), gu.maxPairs);
  if (ei >= nEpa) { return; }

  let job = epaJobs[ei];
  let ba = boneLimbs[job.ia];
  let bb = boneLimbs[job.ib];

  var verts: array<vec3f, 24>;
  verts[0] = job.p0.xyz;
  verts[1] = job.p1.xyz;
  verts[2] = job.p2.xyz;
  verts[3] = job.p3.xyz;
  var nV = 4i;

  var faces: array<vec3i, 48>;
  faces[0] = vec3i(0, 1, 2);
  faces[1] = vec3i(0, 2, 3);
  faces[2] = vec3i(0, 3, 1);
  faces[3] = vec3i(1, 3, 2);
  var nF = 4i;

  // Ensure outward CCW orientation relative to tetrahedron centroid (which encloses origin)
  let c0 = 0.25 * (verts[0] + verts[1] + verts[2] + verts[3]);
  for (var fi = 0; fi < 4; fi++) {
    let f = faces[fi];
    let n = cross(verts[f.y] - verts[f.x], verts[f.z] - verts[f.x]);
    if (dot(n, verts[f.x] - c0) < 0.0) {
      faces[fi] = vec3i(f.x, f.z, f.y);
    }
  }

  var bestN = normalize(bb.pos_r.xyz - ba.pos_r.xyz + vec3f(1e-5, 0.0, 0.0));
  var bestD = 0.0;

  var edges: array<vec2i, 48>;
  for (var it = 0; it < 14; it++) {
    var minDist = 1e9;
    var minN = bestN;
    var foundFace = false;
    for (var fi = 0; fi < nF; fi++) {
      let f = faces[fi];
      let a = verts[f.x];
      let nRaw = cross(verts[f.y] - a, verts[f.z] - a);
      let nl = length(nRaw);
      if (nl < 1e-10) { continue; }
      let n = nRaw / nl;
      let dist = dot(n, a);
      if (dist >= -1e-5 && dist < minDist) {
        minDist = dist;
        minN = n;
        foundFace = true;
      }
    }
    if (!foundFace) { break; }
    bestN = minN;
    bestD = max(minDist, 0.0);

    let p = mdiff(ba, bb, minN);
    let dSup = dot(p, minN);
    if (dSup - minDist < 1.0e-3 || nV >= 23) {
      bestD = max(dSup, bestD);
      break;
    }

    // Convex horizon-edge expansion: remove ALL faces visible from p, collect unique boundary edges
    var nE = 0i;
    var keepF = 0i;
    for (var fi = 0; fi < nF; fi++) {
      let f = faces[fi];
      let a = verts[f.x];
      let nRaw = cross(verts[f.y] - a, verts[f.z] - a);
      if (dot(nRaw, p - a) > 1e-7) {
        // Visible face -> toggle its 3 directed edges against horizon edge list (cancels shared interior edges)
        var fe = array<vec2i, 3>(vec2i(f.x, f.y), vec2i(f.y, f.z), vec2i(f.z, f.x));
        for (var k = 0; k < 3; k++) {
          let e = fe[k];
          var matched = -1i;
          for (var j = 0; j < nE; j++) {
            if (edges[j].x == e.y && edges[j].y == e.x) {
              matched = j;
              break;
            }
          }
          if (matched >= 0) {
            edges[matched] = edges[nE - 1];
            nE -= 1i;
          } else if (nE < 48) {
            edges[nE] = e;
            nE += 1i;
          }
        }
      } else {
        faces[keepF] = f;
        keepF += 1i;
      }
    }

    if (nE == 0 || keepF + nE > 48) { break; }
    let newV = nV;
    verts[newV] = p;
    nV += 1i;
    nF = keepF;
    for (var j = 0; j < nE; j++) {
      faces[nF] = vec3i(edges[j].x, edges[j].y, newV);
      nF += 1i;
    }
  }

  let ci = atomicAdd(&physCnts[2], 1u);
  if (ci < gu.maxContacts) {
    // Outward normal of Minkowski difference (A - B) points strictly along minimum translation of B away from A!
    let nLen = length(bestN);
    let nOut = select(normalize(bb.pos_r.xyz - ba.pos_r.xyz + vec3f(1e-5, 0.0, 0.0)), bestN / max(nLen, 1e-8), (nLen > 0.5));
    contacts[ci] = Contact(job.ia, job.ib, min(bestD, 0.25), 0.0, vec4f(nOut, 0.0));
  } else {
    atomicOr(&physCnts[3], 4u);
  }
}
`;

// Race-Free Atomic Limb-to-Limb + Rig-to-Rig Contact Solver (Stage 1: Atomic fixed-point impulse accumulation)
// Storage buffers: 4 (physCnts r, contacts r, limbAcc rw, rigAcc rw) <= 8
export const SHADER_PHYS_SOLVE = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};
struct Contact {
  ia: u32,
  ib: u32,
  depth: f32,
  pad0: f32,
  norm: vec4f,
};

@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> physCnts: array<u32>;
@group(0) @binding(2) var<storage, read> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read_write> limbAcc: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> rigAcc: array<atomic<i32>>;

const FIXED_SCALE: f32 = 16384.0;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let ci = gid.x;
  let nCont = min(physCnts[2], gu.maxContacts);
  if (ci >= nCont) { return; }

  let c = contacts[ci];
  let rigA = c.ia / BONES_PER_RIG;
  let rigB = c.ib / BONES_PER_RIG;
  let n = c.norm.xyz;
  let push = c.depth * 0.48;
  let dp = n * push;
  let ix = i32(round(dp.x * FIXED_SCALE));
  let iy = i32(round(dp.y * FIXED_SCALE));
  let iz = i32(round(dp.z * FIXED_SCALE));
  let idp = i32(round(c.depth * FIXED_SCALE));

  if (rigA != 0u) {
    let lo = c.ia * 4u;
    atomicAdd(&limbAcc[lo + 0u], -ix);
    atomicAdd(&limbAcc[lo + 1u], -iy);
    atomicAdd(&limbAcc[lo + 2u], -iz);
    atomicAdd(&limbAcc[lo + 3u], idp);

    let ro = rigA * 4u;
    atomicAdd(&rigAcc[ro + 0u], -ix);
    atomicAdd(&rigAcc[ro + 1u], -iz);
    atomicAdd(&rigAcc[ro + 2u], idp);
    atomicAdd(&rigAcc[ro + 3u], 1);
  }
  if (rigB != 0u) {
    let lo = c.ib * 4u;
    atomicAdd(&limbAcc[lo + 0u], ix);
    atomicAdd(&limbAcc[lo + 1u], iy);
    atomicAdd(&limbAcc[lo + 2u], iz);
    atomicAdd(&limbAcc[lo + 3u], idp);

    let ro = rigB * 4u;
    atomicAdd(&rigAcc[ro + 0u], ix);
    atomicAdd(&rigAcc[ro + 1u], iz);
    atomicAdd(&rigAcc[ro + 2u], idp);
    atomicAdd(&rigAcc[ro + 3u], 1);
  }
}
`;

// Race-Free Atomic Contact Solver (Stage 2: Deterministic per-limb & per-rig apply)
// Storage buffers: 4 (limbAcc r, rigAcc r, limbDeflect rw, rigStates rw) <= 8
export const SHADER_PHYS_APPLY = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct GridU {
  nLimbs: u32,
  arenaHalf: f32,
  maxY: f32,
  maxPairs: u32,
  maxContacts: u32,
  nRigs: u32,
  dt: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> gu: GridU;
@group(0) @binding(1) var<storage, read> limbAcc: array<i32>;
@group(0) @binding(2) var<storage, read> rigAcc: array<i32>;
@group(0) @binding(3) var<storage, read_write> limbDeflect: array<LimbDeflect>;
@group(0) @binding(4) var<storage, read_write> rigStates: array<RigState>;

const INV_FIXED: f32 = 1.0 / 16384.0;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx < gu.nLimbs) {
    let lo = idx * 4u;
    let idp = limbAcc[lo + 3u];
    if (idp > 0) {
      let dp = vec3f(f32(limbAcc[lo + 0u]), f32(limbAcc[lo + 1u]), f32(limbAcc[lo + 2u])) * INV_FIXED;
      let dep = f32(idp) * INV_FIXED;
      var ld = limbDeflect[idx];
      ld.disp_hit = vec4f(clamp(ld.disp_hit.xyz + dp, vec3f(-0.16), vec3f(0.16)), min(1.0, ld.disp_hit.w + dep * 6.0));
      ld.vel_pad  = vec4f(clamp(ld.vel_pad.xyz + dp * 6.5, vec3f(-2.5), vec3f(2.5)), ld.vel_pad.w);
      limbDeflect[idx] = ld;
    }
  }
  if (idx < gu.nRigs && idx != 0u) {
    let ro = idx * 4u;
    let cnt = rigAcc[ro + 3u];
    if (cnt > 0) {
      let invC = 1.0 / max(f32(cnt), 1.0);
      let dx = f32(rigAcc[ro + 0u]) * INV_FIXED;
      let dz = f32(rigAcc[ro + 1u]) * INV_FIXED;
      let dep = f32(rigAcc[ro + 2u]) * INV_FIXED;
      var rs = rigStates[idx];
      // Resolve full average penetration cleanly and steer yaw away from impact so rigs deflect smoothly instead of clumping
      let stepXZ = clamp(vec2f(dx, dz) * (1.15 * invC), vec2f(-0.24), vec2f(0.24));
      rs.pos_yaw.x += stepXZ.x;
      rs.pos_yaw.z += stepXZ.y;
      let hasN = (dot(stepXZ, stepXZ) > 1e-10);
      let nXZ = select(vec2f(0.0), normalize(stepXZ), hasN);
      rs.vel_ang.x += nXZ.x * min(1.35, dep * 6.0);
      rs.vel_ang.z += nXZ.y * min(1.35, dep * 6.0);
      if (hasN) {
        let rightXZ = vec2f(cos(rs.pos_yaw.w), -sin(rs.pos_yaw.w));
        let turnSign = select(-1.0, 1.0, (dot(rightXZ, nXZ) >= 0.0));
        rs.vel_ang.w = clamp(rs.vel_ang.w + turnSign * 3.4, -4.5, 4.5);
      }
      rs.anim.w = min(1.0, rs.anim.w + dep * 4.0);
      rigStates[idx] = rs;
    }
  }
}
`;

// ============================================================ 3. Fair Shared GPU Frustum Culling (Primary + Shadow for Support Maps & All Triangle Rigs!)
// Storage buffers: 7 (rigStates r, boneLimbs r, visLimbs rw, visRigs rw, shVisLimbs rw, shVisRigs rw, drawInd rw) <= 8
export const SHADER_CULL_RIGS = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct CullU {
  planes: array<vec4f, 6>,
  shPlanes: array<vec4f, 6>,
  nRigs: u32,
  triIdxCount1280: u32,
  triIdxCount5120: u32,
  pad0: u32,
};

@group(0) @binding(0) var<uniform> cu: CullU;
@group(0) @binding(1) var<storage, read> rigStates: array<RigState>;
@group(0) @binding(2) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(3) var<storage, read_write> visLimbIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> visRigIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> shVisLimbIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> shVisRigIds: array<u32>;
@group(0) @binding(7) var<storage, read_write> drawInd: array<atomic<u32>>;
// drawInd layout (each DrawIndexedIndirect is 5 u32s, firstInstance ALWAYS 0!):
//   [0..4]   Support-Map primary OBBs:    indexCount=36,          instanceCount=visLimbs,   0, 0, 0
//   [5..9]   Tri 1280 primary instanced:  indexCount=triIdx1280,  instanceCount=visRigs,    0, 0, 0
//   [10..14] Tri 5120 primary instanced:  indexCount=triIdx5120,  instanceCount=visRigs,    0, 0, 0
//   [15..19] Support-Map shadow OBBs:     indexCount=36,          instanceCount=shVisLimbs, 0, 0, 0
//   [20..24] Tri 1280 shadow instanced:   indexCount=triIdx1280,  instanceCount=shVisRigs,  0, 0, 0
//   [25..29] Tri 5120 shadow instanced:   indexCount=triIdx5120,  instanceCount=shVisRigs,  0, 0, 0

@compute @workgroup_size(1)
fn clearInd() {
  atomicStore(&drawInd[0],  36u);                atomicStore(&drawInd[1],  0u); atomicStore(&drawInd[2],  0u); atomicStore(&drawInd[3],  0u); atomicStore(&drawInd[4],  0u);
  atomicStore(&drawInd[5],  cu.triIdxCount1280); atomicStore(&drawInd[6],  0u); atomicStore(&drawInd[7],  0u); atomicStore(&drawInd[8],  0u); atomicStore(&drawInd[9],  0u);
  atomicStore(&drawInd[10], cu.triIdxCount5120); atomicStore(&drawInd[11], 0u); atomicStore(&drawInd[12], 0u); atomicStore(&drawInd[13], 0u); atomicStore(&drawInd[14], 0u);
  atomicStore(&drawInd[15], 36u);                atomicStore(&drawInd[16], 0u); atomicStore(&drawInd[17], 0u); atomicStore(&drawInd[18], 0u); atomicStore(&drawInd[19], 0u);
  atomicStore(&drawInd[20], cu.triIdxCount1280); atomicStore(&drawInd[21], 0u); atomicStore(&drawInd[22], 0u); atomicStore(&drawInd[23], 0u); atomicStore(&drawInd[24], 0u);
  atomicStore(&drawInd[25], cu.triIdxCount5120); atomicStore(&drawInd[26], 0u); atomicStore(&drawInd[27], 0u); atomicStore(&drawInd[28], 0u); atomicStore(&drawInd[29], 0u);
}

fn inCameraFrustum(c: vec3f, r: f32) -> bool {
  for (var p = 0; p < 6; p++) {
    let pl = cu.planes[p];
    if (dot(pl.xyz, c) + pl.w < -r) { return false; }
  }
  return true;
}

fn inShadowFrustum(c: vec3f, r: f32) -> bool {
  for (var p = 0; p < 6; p++) {
    let pl = cu.shPlanes[p];
    if (dot(pl.xyz, c) + pl.w < -r) { return false; }
  }
  return true;
}

@compute @workgroup_size(64)
fn cullMain(@builtin(global_invocation_id) gid: vec3u) {
  let rigId = gid.x;
  if (rigId >= cu.nRigs) { return; }
  let rs = rigStates[rigId];
  let rigCenter = vec3f(rs.pos_yaw.x, 1.0, rs.pos_yaw.z);
  let base = rigId * BONES_PER_RIG;

  if (inCameraFrustum(rigCenter, 1.35)) {
    let rSlot = atomicAdd(&drawInd[6], 1u);
    atomicAdd(&drawInd[11], 1u);
    visRigIds[rSlot] = rigId;
    for (var bi: u32 = 0u; bi < BONES_PER_RIG; bi++) {
      let limbIdx = base + bi;
      let b = boneLimbs[limbIdx];
      if (inCameraFrustum(b.pos_r.xyz, b.pos_r.w)) {
        let lSlot = atomicAdd(&drawInd[1], 1u);
        visLimbIds[lSlot] = limbIdx;
      }
    }
  }

  if (inShadowFrustum(rigCenter, 1.35)) {
    let sSlot = atomicAdd(&drawInd[21], 1u);
    atomicAdd(&drawInd[26], 1u);
    shVisRigIds[sSlot] = rigId;
    for (var bi: u32 = 0u; bi < BONES_PER_RIG; bi++) {
      let limbIdx = base + bi;
      let b = boneLimbs[limbIdx];
      if (inShadowFrustum(b.pos_r.xyz, b.pos_r.w)) {
        let slSlot = atomicAdd(&drawInd[16], 1u);
        shVisLimbIds[slSlot] = limbIdx;
      }
    }
  }
}
`;

// ============================================================ 4. Support-Map Deferred Primary Renderer (+ Exact Analytical GT)
// Adaptive 4/8/11 iterations (modeFlag == 0) OR Exact 24-iter Analytical GT (modeFlag == 1)!
// Storage buffers: 2 (boneLimbs r, visLimbIds r) <= 8; MRT = 1x rgba32uint (16 B/sample) + depth32float!
export const SHADER_SM_RENDER = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct ViewU {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPos_focal: vec4f,   // xyz: camPos, w: focalPx
  sunDir_sh: vec4f,      // xyz: unit sunDir, w: shadowOn
  sunVP: mat4x4f,
  res_mode: vec4f,       // xy: viewport (w, h), z: gtFlag (0=adaptive 4/8/11, 1=exact 24-iter GT), w: simTime
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read> visLimbIds: array<u32>;

struct VsOut {
  @builtin(position) clipPos: vec4f,
  @location(0) @interpolate(flat) limbIdx: u32,
  @location(1) worldPos: vec3f,
};

@vertex
fn vsMain(@location(0) cubePos: vec3f, @builtin(instance_index) inst: u32) -> VsOut {
  let limbIdx = visLimbIds[inst];
  let b = boneLimbs[limbIdx];
  let lp = unpackLimb(b);
  let obb = localLimbObb(lp);
  let loc = mix(obb[0], obb[1], cubePos * 0.5 + vec3f(0.5));
  let wp = qRot(b.quat, loc) + b.pos_r.xyz;
  var o: VsOut;
  o.clipPos = vu.viewProj * vec4f(wp, 1.0);
  o.limbIdx = limbIdx;
  o.worldPos = wp;
  return o;
}

struct FsOut {
  @location(0) gbuf: vec4u,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fsMain(inp: VsOut) -> FsOut {
  let b = boneLimbs[inp.limbIdx];
  let ro = vu.camPos_focal.xyz;
  let rd = normalize(inp.worldPos - ro);

  let dist = length(b.pos_r.xyz - ro);
  let pxSize = (b.pos_r.w * vu.camPos_focal.w) / max(dist, 0.25);

  var maxIter = 4i;
  var relTol = 1.0e-3;
  if (vu.res_mode.z > 0.5) {
    // Exact Analytical GT: 24-iter tight tolerance
    maxIter = 24i;
    relTol = 1.0e-6;
  } else if (pxSize >= 32.0) {
    maxIter = 11i;
    relTol = 1.2e-4;
  } else if (pxSize >= 6.0) {
    maxIter = 8i;
    relTol = 3.5e-4;
  }

  let hit = raySupportLimbHit(b, ro, rd, maxIter, relTol);
  if (!hit.ok) { discard; }

  let hitW = ro + rd * hit.t;
  let clip = vu.viewProj * vec4f(hitW, 1.0);
  let ndcZ = clip.z / clip.w;
  if (ndcZ <= 0.0 || ndcZ >= 1.0) { discard; }

  // Subtle anatomical panel / visor / longitudinal twist-stripe accent encoded into albedo
  // (computed identically in local bone coords for both Support Maps and Triangle meshes!)
  var colMeta = unpack4x8unorm(b.p1.y);
  let metaZ = unpack4x8unorm(b.p1.z);
  let boneIdx = b.p1.w & 15u;
  let lp = unpackLimb(b);
  let ny = clamp(hit.locP.y / max(lp.halfLen + lp.rA, 0.05), -1.0, 1.0);

  if (boneIdx == 1u) {
    // Visor band on front of head (+Z)
    let visor = smoothstep(0.035, 0.055, hit.locP.z) * (1.0 - smoothstep(0.025, 0.048, abs(hit.locP.y - 0.015)));
    colMeta = mix(colMeta, vec4f(0.10, 0.88, 0.96, 0.85), visor);
  } else if (boneIdx == 3u || boneIdx == 6u) {
    // Subtle anodized longitudinal stripe on forearm so 140 deg twist flow is clearly readable!
    let ang = atan2(hit.locP.x, hit.locP.z);
    let stripe = smoothstep(0.86, 0.95, abs(cos(ang * 2.0))) * (1.0 - smoothstep(0.65, 0.92, abs(ny)));
    colMeta = vec4f(mix(colMeta.rgb, colMeta.rgb * 1.48 + vec3f(0.06), stripe * 0.55), colMeta.a);
  } else if (boneIdx == 0u) {
    // Chest armor seam accent
    let seam = smoothstep(0.03, 0.0, abs(hit.locP.y - 0.06)) * smoothstep(0.04, 0.08, hit.locP.z);
    colMeta = vec4f(mix(colMeta.rgb, vec3f(0.16, 0.78, 0.86), seam * 0.75), colMeta.a);
  }

  var o: FsOut;
  o.gbuf = vec4u(
    bitcast<u32>(hit.t),
    encOctNorm(hit.n),
    pack4x8unorm(clamp(colMeta, vec4f(0.0), vec4f(1.0))),
    b.p1.z
  );
  o.depth = ndcZ;
  return o;
}
`;

// ============================================================ 5. Exact Analytical Support-Limb Shadow Map (2048^2)
// Storage buffers: 2 (boneLimbs r, shVisLimbIds r) <= 8
export const SHADER_RIG_SHADOW = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct ShadowU {
  sunVP: mat4x4f,
  invSunVP: mat4x4f,
  sunDir: vec4f, // xyz: unit sunDir (pointing toward sun), w: orthoDepthSpan
};

@group(0) @binding(0) var<uniform> su: ShadowU;
@group(0) @binding(1) var<storage, read> boneLimbs: array<BoneLimb>;
@group(0) @binding(2) var<storage, read> shVisLimbIds: array<u32>;

struct VsOut {
  @builtin(position) clipPos: vec4f,
  @location(0) @interpolate(flat) limbIdx: u32,
  @location(1) worldPos: vec3f,
};

@vertex
fn vsMain(@location(0) cubePos: vec3f, @builtin(instance_index) inst: u32) -> VsOut {
  let limbIdx = shVisLimbIds[inst];
  let b = boneLimbs[limbIdx];
  let lp = unpackLimb(b);
  let obb = localLimbObb(lp);
  let loc = mix(obb[0], obb[1], cubePos * 0.5 + vec3f(0.5));
  let wp = qRot(b.quat, loc) + b.pos_r.xyz;
  var o: VsOut;
  o.clipPos = su.sunVP * vec4f(wp, 1.0);
  o.limbIdx = limbIdx;
  o.worldPos = wp;
  return o;
}

@fragment
fn fsMain(inp: VsOut) -> @builtin(frag_depth) f32 {
  let b = boneLimbs[inp.limbIdx];
  let rd = -su.sunDir.xyz;
  // Back off ray origin along -rd by 2 * boundR so orthographic ray always starts outside limb
  let ro = inp.worldPos - rd * (2.5 * b.pos_r.w + 0.25);
  let hit = raySupportLimbHit(b, ro, rd, 4i, 2.5e-3);
  if (!hit.ok) { discard; }
  let hitW = ro + rd * hit.t;
  let clip = su.sunVP * vec4f(hitW, 1.0);
  let ndcZ = clip.z / clip.w;
  if (ndcZ <= 0.0 || ndcZ >= 1.0) { discard; }
  return ndcZ;
}
`;

// ============================================================ 6. Fair Hardware GPU-Skinned Triangle Renderers (LBS & DQS)
// Both share identical rest-pose mesh VBO (exact rest surface of S_segment), identical 14-bone skeleton,
// identical GPU frustum culling, identical 16 B rgba32uint G-buffer, and identical PBR resolve!
// Storage buffers: 3 (skinBones r, visRigIds r, rigStates r) <= 8
const TRI_SKIN_COMMON_WGSL = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct ViewU {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPos_focal: vec4f,
  sunDir_sh: vec4f,
  sunVP: mat4x4f,
  res_mode: vec4f,
};

struct TriVertIn {
  @location(0) pos: vec3f,
  @location(1) norm: vec3f,
  @location(2) locP_bone: vec4f, // xyz: rest limb-local pos (for identical visor/stripe shading!), w: primary boneIdx
  @location(3) jIdx: vec4u,      // 4 bone indices
  @location(4) jWts: vec4f,      // 4 normalized skinning weights
};

fn skinLBS(baseBone: u32, pos: vec3f, nrm: vec3f, jIdx: vec4u, jWts: vec4f, sbPtr: ptr<storage, array<SkinBone>, read>) -> array<vec3f, 2> {
  var m0 = vec4f(0.0);
  var m1 = vec4f(0.0);
  var m2 = vec4f(0.0);
  if (jWts.x > 0.0) { let b = (*sbPtr)[baseBone + jIdx.x]; m0 += b.m0 * jWts.x; m1 += b.m1 * jWts.x; m2 += b.m2 * jWts.x; }
  if (jWts.y > 0.0) { let b = (*sbPtr)[baseBone + jIdx.y]; m0 += b.m0 * jWts.y; m1 += b.m1 * jWts.y; m2 += b.m2 * jWts.y; }
  if (jWts.z > 0.0) { let b = (*sbPtr)[baseBone + jIdx.z]; m0 += b.m0 * jWts.z; m1 += b.m1 * jWts.z; m2 += b.m2 * jWts.z; }
  if (jWts.w > 0.0) { let b = (*sbPtr)[baseBone + jIdx.w]; m0 += b.m0 * jWts.w; m1 += b.m1 * jWts.w; m2 += b.m2 * jWts.w; }

  let wp = vec3f(dot(m0.xyz, pos) + m0.w, dot(m1.xyz, pos) + m1.w, dot(m2.xyz, pos) + m2.w);
  let wnRaw = vec3f(dot(m0.xyz, nrm), dot(m1.xyz, nrm), dot(m2.xyz, nrm));
  let wn = normalize(wnRaw + vec3f(0.0, 1e-6, 0.0));
  return array<vec3f, 2>(wp, wn);
}

// Kavan et al. (2007) Dual-Quaternion Skinning with shortest-path hemisphere alignment
fn skinDQS(baseBone: u32, pos: vec3f, nrm: vec3f, jIdx: vec4u, jWts: vec4f, sbPtr: ptr<storage, array<SkinBone>, read>) -> array<vec3f, 2> {
  let b0 = (*sbPtr)[baseBone + jIdx.x];
  var qr = b0.dqReal * jWts.x;
  var qd = b0.dqDual * jWts.x;
  let refQ = b0.dqReal;

  if (jWts.y > 0.0) {
    let b = (*sbPtr)[baseBone + jIdx.y];
    let sg = select(1.0, -1.0, (dot(refQ, b.dqReal) < 0.0));
    qr += b.dqReal * (jWts.y * sg);
    qd += b.dqDual * (jWts.y * sg);
  }
  if (jWts.z > 0.0) {
    let b = (*sbPtr)[baseBone + jIdx.z];
    let sg = select(1.0, -1.0, (dot(refQ, b.dqReal) < 0.0));
    qr += b.dqReal * (jWts.z * sg);
    qd += b.dqDual * (jWts.z * sg);
  }
  if (jWts.w > 0.0) {
    let b = (*sbPtr)[baseBone + jIdx.w];
    let sg = select(1.0, -1.0, (dot(refQ, b.dqReal) < 0.0));
    qr += b.dqReal * (jWts.w * sg);
    qd += b.dqDual * (jWts.w * sg);
  }

  let invLen = inverseSqrt(max(dot(qr, qr), 1e-12));
  qr *= invLen;
  qd *= invLen;
  // Recover rigid translation: t = 2 * (qd.w*(-qr.xyz) + qr.w*qd.xyz + cross(qd.xyz, -qr.xyz))
  let tr = 2.0 * (qr.w * qd.xyz - qd.w * qr.xyz + cross(qr.xyz, qd.xyz));
  let wp = qRot(qr, pos) + tr;
  let wn = normalize(qRot(qr, nrm));
  return array<vec3f, 2>(wp, wn);
}
`;

function makeTriPrimaryShader(useDqs) {
  const skinCall = useDqs ? 'skinDQS' : 'skinLBS';
  return /* wgsl */`
${TRI_SKIN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> skinBones: array<SkinBone>;
@group(0) @binding(2) var<storage, read> visRigIds: array<u32>;
@group(0) @binding(3) var<storage, read> rigStates: array<RigState>;

struct VsOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNorm: vec3f,
  @location(2) locP: vec3f,
  @location(3) @interpolate(flat) boneIdx: u32,
  @location(4) @interpolate(flat) rigId: u32,
};

@vertex
fn vsMain(v: TriVertIn, @builtin(instance_index) inst: u32) -> VsOut {
  let rigId = visRigIds[inst];
  let baseBone = rigId * BONES_PER_RIG;
  let tr = ${skinCall}(baseBone, v.pos, v.norm, v.jIdx, v.jWts, &skinBones);
  var o: VsOut;
  o.clipPos = vu.viewProj * vec4f(tr[0], 1.0);
  o.worldPos = tr[0];
  o.worldNorm = tr[1];
  o.locP = v.locP_bone.xyz;
  o.boneIdx = u32(v.locP_bone.w + 0.5);
  o.rigId = rigId;
  return o;
}

@fragment
fn fsMain(inp: VsOut) -> @location(0) vec4u {
  let rs = rigStates[inp.rigId];
  let bi = inp.boneIdx;
  var matKinds = array<u32, 14>(0u, 2u, 1u, 1u, 0u, 1u, 1u, 0u, 0u, 1u, 0u, 0u, 1u, 0u);
  var halfLens = array<f32, 14>(0.245, 0.070, 0.148, 0.138, 0.055, 0.148, 0.138, 0.055, 0.215, 0.205, 0.088, 0.215, 0.205, 0.088);
  var rAs      = array<f32, 14>(0.125, 0.064, 0.072, 0.056, 0.038, 0.072, 0.056, 0.038, 0.084, 0.064, 0.048, 0.084, 0.064, 0.048);
  let mk = matKinds[min(bi, 13u)];
  let colU = select(select(rs.cols.x, rs.cols.y, (mk == 1u)), rs.cols.z, (mk == 2u));
  var colMeta = unpack4x8unorm(colU);

  let ny = clamp(inp.locP.y / max(halfLens[min(bi, 13u)] + rAs[min(bi, 13u)], 0.05), -1.0, 1.0);
  if (bi == 1u) {
    let visor = smoothstep(0.035, 0.055, inp.locP.z) * (1.0 - smoothstep(0.025, 0.048, abs(inp.locP.y - 0.015)));
    colMeta = mix(colMeta, vec4f(0.10, 0.88, 0.96, 0.85), visor);
  } else if (bi == 3u || bi == 6u) {
    let ang = atan2(inp.locP.x, inp.locP.z);
    let stripe = smoothstep(0.86, 0.95, abs(cos(ang * 2.0))) * (1.0 - smoothstep(0.65, 0.92, abs(ny)));
    colMeta = vec4f(mix(colMeta.rgb, colMeta.rgb * 1.48 + vec3f(0.06), stripe * 0.55), colMeta.a);
  } else if (bi == 0u) {
    let seam = smoothstep(0.03, 0.0, abs(inp.locP.y - 0.06)) * smoothstep(0.04, 0.08, inp.locP.z);
    colMeta = vec4f(mix(colMeta.rgb, vec3f(0.16, 0.78, 0.86), seam * 0.75), colMeta.a);
  }

  let tHit = length(inp.worldPos - vu.camPos_focal.xyz);
  let rough = select(0.36, 0.24, (mk == 2u));
  let isHero = (inp.rigId == 0u);
  let metaZ = pack4x8unorm(vec4f(rough, select(0.25, 0.85, isHero), f32(bi) / 15.0, 1.0));
  return vec4u(
    bitcast<u32>(tHit),
    encOctNorm(normalize(inp.worldNorm)),
    pack4x8unorm(clamp(colMeta, vec4f(0.0), vec4f(1.0))),
    metaZ
  );
}
`;
}

function makeTriShadowShader(useDqs) {
  const skinCall = useDqs ? 'skinDQS' : 'skinLBS';
  return /* wgsl */`
${TRI_SKIN_COMMON_WGSL}

struct ShadowU {
  sunVP: mat4x4f,
  invSunVP: mat4x4f,
  sunDir: vec4f,
};

@group(0) @binding(0) var<uniform> su: ShadowU;
@group(0) @binding(1) var<storage, read> skinBones: array<SkinBone>;
@group(0) @binding(2) var<storage, read> shVisRigIds: array<u32>;

@vertex
fn vsMain(v: TriVertIn, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
  let rigId = shVisRigIds[inst];
  let baseBone = rigId * BONES_PER_RIG;
  let tr = ${skinCall}(baseBone, v.pos, v.norm, v.jIdx, v.jWts, &skinBones);
  return su.sunVP * vec4f(tr[0], 1.0);
}
`;
}

export const SHADER_TRI_RENDER_LBS = makeTriPrimaryShader(false);
export const SHADER_TRI_RENDER_DQS = makeTriPrimaryShader(true);
export const SHADER_TRI_SHADOW_LBS = makeTriShadowShader(false);
export const SHADER_TRI_SHADOW_DQS = makeTriShadowShader(true);

// ============================================================ 7. Shared Deferred PBR Resolve (100% Identical Across All Methods!)
export const SHADER_PBR_RESOLVE = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct ViewU {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPos_focal: vec4f,
  sunDir_sh: vec4f,
  sunVP: mat4x4f,
  res_mode: vec4f,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var gbufTex: texture_2d<u32>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSamp: sampler_comparison;

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pos[vid], 0.0, 1.0);
}

// 9-tap rotated Vogel-disk soft shadow (uniform-safe textureSampleCompareLevel!)
fn sampleSoftShadow(wp: vec3f, nrm: vec3f, pix: vec2u) -> f32 {
  if (vu.sunDir_sh.w < 0.5) { return 1.0; }
  let biasP = wp + nrm * 0.018 + vu.sunDir_sh.xyz * 0.012;
  let sc = vu.sunVP * vec4f(biasP, 1.0);
  let ndc = sc.xyz / sc.w;
  let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inBox = (uv.x > 0.002 && uv.x < 0.998 && uv.y > 0.002 && uv.y < 0.998 && ndc.z > 0.001 && ndc.z < 0.999);
  let cUv = clamp(uv, vec2f(0.002), vec2f(0.998));
  let refZ = clamp(ndc.z - 0.0006, 0.0, 1.0);

  let rot = fract(sin(f32(pix.x) * 12.9898 + f32(pix.y) * 78.233) * 43758.5453) * 6.2831853;
  let cs = cos(rot);
  let sn = sin(rot);
  let rad = 2.4 / 2048.0;

  var vogel = array<vec2f, 9>(
    vec2f( 0.000,  0.000),
    vec2f( 0.354,  0.000),
    vec2f(-0.369,  0.340),
    vec2f( 0.053, -0.609),
    vec2f( 0.531,  0.483),
    vec2f(-0.779, -0.175),
    vec2f( 0.578, -0.640),
    vec2f(-0.025,  0.922),
    vec2f(-0.717, -0.697)
  );
  var acc = 0.0;
  for (var k = 0; k < 9; k++) {
    let o = vogel[k];
    let rO = vec2f(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * rad;
    acc += textureSampleCompareLevel(shadowTex, shadowSamp, cUv + rO, refZ);
  }
  return select(1.0, acc / 9.0, inBox);
}

fn evalStudioSky(rd: vec3f) -> vec3f {
  let h = clamp(rd.y, 0.0, 1.0);
  let low = vec3f(0.11, 0.14, 0.19);
  let mid = vec3f(0.18, 0.24, 0.33);
  let top = vec3f(0.08, 0.13, 0.22);
  var col = mix(low, mid, smoothstep(0.0, 0.28, h));
  col = mix(col, top, smoothstep(0.28, 0.9, h));
  let sunAmt = max(dot(rd, vu.sunDir_sh.xyz), 0.0);
  col += vec3f(1.0, 0.92, 0.78) * pow(sunAmt, 48.0) * 0.45;
  return col;
}

fn pbrShade(wp: vec3f, N: vec3f, V: vec3f, albedo: vec3f, metal: f32, rough: f32, sh: f32) -> vec3f {
  let L = vu.sunDir_sh.xyz;
  let H = normalize(L + V);
  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);

  let F0 = mix(vec3f(0.04), albedo, metal);
  let F = F0 + (vec3f(1.0) - F0) * pow(1.0 - vdh, 5.0);
  let a = max(rough * rough, 0.02);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * denom * denom);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
  let kD = (vec3f(1.0) - F) * (1.0 - metal);

  let sunCol = vec3f(2.65, 2.52, 2.34);
  let direct = (kD * albedo / 3.14159265 + spec) * sunCol * ndl * sh;

  // Crisp studio fill + cool sky / warm floor bounce + subtle Fresnel rim
  let skyFill = mix(vec3f(0.14, 0.12, 0.11), vec3f(0.24, 0.30, 0.40), N.y * 0.5 + 0.5);
  let rim = pow(1.0 - ndv, 3.2) * (0.28 + 0.35 * metal) * vec3f(0.55, 0.72, 0.92);
  let backL = normalize(vec3f(-L.x, 0.35, -L.z));
  let backDiff = max(dot(N, backL), 0.0) * 0.28 * vec3f(0.55, 0.70, 0.95);
  let contactAo = clamp(0.45 + 0.55 * smoothstep(0.0, 0.32, wp.y), 0.45, 1.0);
  let ambient = (albedo * (1.0 - 0.55 * metal) * (skyFill + backDiff) + F0 * skyFill * 0.85) * contactAo + rim;

  return direct + ambient;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fsMain(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let pix = vec2u(fragPos.xy);
  let uv = fragPos.xy / vu.res_mode.xy;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let pFar = vu.invViewProj * vec4f(ndc, 1.0, 1.0);
  let ro = vu.camPos_focal.xyz;
  let rd = normalize(pFar.xyz / pFar.w - ro);

  let gb = textureLoad(gbufTex, vec2i(pix), 0);
  let metaZ = unpack4x8unorm(gb.w);
  let hasHit = (metaZ.w > 0.5);

  // Analytical studio arena floor y = 0
  let floorT = select(1e9, -ro.y / rd.y, (rd.y < -1e-5 && ro.y > 0.0));
  let geomT = select(1e9, bitcast<f32>(gb.x), hasHit);

  var col = evalStudioSky(rd);

  // Sample shadow & screen-space derivatives in uniform control flow!
  let hitGeom = hasHit && (geomT < floorT);
  let hitFloor = !hitGeom && (floorT < 240.0);
  let evalT = select(select(10.0, floorT, hitFloor), geomT, hitGeom);
  let wp = ro + rd * evalT;
  let fwXZ = max(fwidth(wp.xz), vec2f(1e-4));
  let fwXZ5 = max(fwidth(wp.xz * 0.2), vec2f(1e-4));
  let gN = select(vec3f(0.0, 1.0, 0.0), decOctNorm(gb.y), hitGeom);
  let sh = sampleSoftShadow(wp, gN, pix);

  if (hitGeom) {
    let colMat = unpack4x8unorm(gb.z);
    col = pbrShade(wp, gN, -rd, colMat.rgb, colMat.a, max(metaZ.x, 0.14), sh);
    let fog = 1.0 - exp(-geomT * 0.0045);
    col = mix(col, evalStudioSky(rd), fog * 0.55);
  } else if (hitFloor) {
    // Calibrated architectural studio grid (1m minor, 5m major)
    let g1 = abs(fract(wp.xz - 0.5) - 0.5) / fwXZ;
    let g5 = abs(fract(wp.xz * 0.2 - 0.5) - 0.5) / fwXZ5;
    let line1 = 1.0 - min(min(g1.x, g1.y), 1.0);
    let line5 = 1.0 - min(min(g5.x, g5.y), 1.0);
    let distFade = exp(-length(wp.xz - ro.xz) * 0.018);
    // Hero circle highlight at r = 1.55m
    let heroRing = smoothstep(0.045, 0.0, abs(length(wp.xz) - 1.55)) * 0.45;
    var flCol = vec3f(0.24, 0.26, 0.30);
    flCol = mix(flCol, vec3f(0.32, 0.35, 0.40), line1 * 0.35 * distFade);
    flCol = mix(flCol, vec3f(0.42, 0.50, 0.56), line5 * 0.55 * distFade);
    flCol = mix(flCol, vec3f(0.35, 0.72, 0.78), heroRing);
    col = pbrShade(wp, vec3f(0.0, 1.0, 0.0), -rd, flCol, 0.04, 0.62, sh);
    let fog = 1.0 - exp(-floorT * 0.0075);
    col = mix(col, evalStudioSky(rd), clamp(fog, 0.0, 0.92));
  }

  let mapped = pow(acesTonemap(col), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// ============================================================ 8. Display Composite (Single / Split-Screen / Normal Error Heatmap)
export const SHADER_COMPOSITE = /* wgsl */`
${SKIN_RIG_CORE_WGSL}

struct CompU {
  mode: u32,      // 0 = single A, 1 = split A|B, 2 = normal error heatmap (A vs GT)
  splitX: f32,
  width: f32,
  height: f32,
};

@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var gbufA: texture_2d<u32>;
@group(0) @binding(4) var gbufGT: texture_2d<u32>;

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pos[vid], 0.0, 1.0);
}

fn heatRamp(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  if (t < 0.33) { return mix(vec3f(0.06, 0.16, 0.55), vec3f(0.05, 0.72, 0.85), t * 3.0); }
  if (t < 0.66) { return mix(vec3f(0.05, 0.72, 0.85), vec3f(0.98, 0.86, 0.15), (t - 0.33) * 3.0); }
  return mix(vec3f(0.98, 0.86, 0.15), vec3f(0.95, 0.12, 0.10), (t - 0.66) * 3.0);
}

@fragment
fn fsMain(@builtin(position) fp: vec4f) -> @location(0) vec4f {
  let pix = vec2i(fp.xy);
  let colA = textureLoad(texA, pix, 0);
  if (cu.mode == 0u) {
    return colA;
  }
  if (cu.mode == 1u) {
    let colB = textureLoad(texB, pix, 0);
    let u = fp.x / max(cu.width, 1.0);
    let distPx = abs(fp.x - cu.splitX * cu.width);
    if (distPx < 1.5) {
      return vec4f(0.88, 0.96, 0.98, 1.0);
    }
    return select(colB, colA, (u < cu.splitX));
  }

  // Mode 2: Normal Error Heatmap (Tri LBS 1280 vs Exact Analytical GT)
  let ga = textureLoad(gbufA, pix, 0);
  let gg = textureLoad(gbufGT, pix, 0);
  let hitA = (unpack4x8unorm(ga.w).w > 0.5);
  let hitG = (unpack4x8unorm(gg.w).w > 0.5);
  if (!hitA && !hitG) {
    return vec4f(colA.rgb * 0.25, 1.0);
  }
  if (hitA != hitG || abs(bitcast<f32>(ga.x) - bitcast<f32>(gg.x)) > 0.35) {
    // Magenta = silhouette / occlusion mismatch (LBS candy-wrapper collapse & elbow pinch exposed!)
    return vec4f(0.96, 0.16, 0.82, 1.0);
  }
  let na = decOctNorm(ga.y);
  let ng = decOctNorm(gg.y);
  let deg = acos(clamp(dot(na, ng), -1.0, 1.0)) * 57.2957795;
  return vec4f(heatRamp(deg / 20.0), 1.0);
}
`;
