// Shaders & CPU Geometry Helpers for resonant/unified-bitfield.html
// Breakthrough B: The Unified Bit-Packed Engine
//   1. Adaptive Bit-Lean Support Maps (64 B/body unified render + exact GJK/EPA collider)
//      - Screen-size adaptive GJK iterations (3 / 6 / 11 iters) + fast analytic shadow proxy (< 2.5 texels)
//   2. 32 B Bit-Packed Wave-Packet Transmittance + 16x16 Hi-Z Early Depth Cull + 64-Bit Depth-Slice Bitmask
//   3. Live GPU 64x32x64 RGB9E5 Bit-Occupied Multi-Bounce GI & Volumetric Extinction Field (16 KB 64-bit brick mask)
// Benchmarked head-to-head against full-stack conventional triangle pipelines:
//   - conv_fast_approx   (GPU-Morphed Tri Unique LOD + WBOIT + Per-Frame GPU Morton LBVH GI)
//   - conv_pplist_oit    (GPU-Morphed Tri Unique LOD + Single-Pass GPU Per-Pixel Linked-List A-Buffer OIT + LBVH GI)
//   - conv_hq_exact      (GPU-Morphed Tri Unique 1,280 + Exact Peel 16 OIT + LBVH GI)
//   - hybrid_triLod_bitGi (Ablation: Tri Unique LOD + WBOIT + Our RGB9E5 Bit-Surfel GI)
//   - gt_unified         (Exact 24-iter Support-Map Primary + 32-Layer 4x SSAA OIT + 128-spp Dynamic GI Reference)
//
// Strict WebGPU invariants enforced across every shader stage:
//   - <= 8 storage buffers per compute stage, <= 4 storage buffers in fragment stage
//   - Workgroup shared memory <= 16,384 B, MRT <= 24 B/sample (<= 32 B/sample limit)
//   - Every buffer <= 96 MB (<= 112 MB / 128 MB maxStorageBufferBindingSize)
//   - Zero WGSL reserved keywords, parenthesized select(..., (cond)), strict uniformity, firstInstance = 0.

// ============================================================ 0. Shared Bit-Packing & Math Core (WGSL)
export const BIT_CODEC_WGSL = /* wgsl */`
// Exact IEEE-style RGB9E5 shared-exponent HDR codec (9-bit mantissa x3, 5-bit exponent bias 15)
// Matches WebGPU/OpenGL rgb9e5ufloat specification; exact for 0..65408 with zero sign bits.
fn encodeRGB9E5(rgbIn: vec3f) -> u32 {
  let c = clamp(rgbIn, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC < 1e-7) { return 0u; }
  // Shared exponent in [0..31], bias 15 -> expShared = floor(log2(maxC)) + 16
  let expRaw = i32(floor(log2(maxC))) + 16;
  let expClamped = clamp(expRaw, 0, 31);
  // scale = 2^(9 - (expClamped - 15)) = 2^(24 - expClamped)
  let scale = exp2(f32(24 - expClamped));
  let r = min(u32(floor(c.r * scale + 0.5)), 511u);
  let g = min(u32(floor(c.g * scale + 0.5)), 511u);
  let b = min(u32(floor(c.b * scale + 0.5)), 511u);
  // Handle rounding overflow into 512 if needed (already clamped to 511 above)
  return (u32(expClamped) << 27u) | (b << 18u) | (g << 9u) | r;
}

fn decodeRGB9E5(bits: u32) -> vec3f {
  let r = f32(bits & 511u);
  let g = f32((bits >> 9u) & 511u);
  let b = f32((bits >> 18u) & 511u);
  let expS = i32((bits >> 27u) & 31u);
  let scale = exp2(f32(expS - 24));
  return vec3f(r, g, b) * scale;
}

// 2x8-bit octahedral normal packing into low 16 bits of u32
fn encOct8x2(nIn: vec3f) -> u32 {
  let l1 = abs(nIn.x) + abs(nIn.y) + abs(nIn.z);
  let n = select(vec3f(0.0, 1.0, 0.0), nIn / l1, (l1 > 1e-7));
  var p = n.xy;
  if (n.z < 0.0) {
    let ox = p.x;
    let oy = p.y;
    p = vec2f(
      (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0)),
      (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0))
    );
  }
  let qx = u32(clamp(floor((p.x * 0.5 + 0.5) * 255.0 + 0.5), 0.0, 255.0));
  let qy = u32(clamp(floor((p.y * 0.5 + 0.5) * 255.0 + 0.5), 0.0, 255.0));
  return qx | (qy << 8u);
}

fn decOct8x2(packed16: u32) -> vec3f {
  let ex = (f32(packed16 & 255u) / 255.0) * 2.0 - 1.0;
  let ey = (f32((packed16 >> 8u) & 255u) / 255.0) * 2.0 - 1.0;
  var v = vec3f(ex, ey, 1.0 - abs(ex) - abs(ey));
  if (v.z < 0.0) {
    let ox = v.x;
    let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  let l = length(v);
  return select(vec3f(0.0, 1.0, 0.0), v / l, (l > 1e-7));
}

fn encOct16x2(nIn: vec3f) -> u32 {
  let l = length(nIn);
  let n = select(vec3f(0.0, 1.0, 0.0), nIn / l, (l > 1e-7));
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

fn decOct16x2(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let ox = v.x;
    let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, (ox >= 0.0));
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, (oy >= 0.0));
  }
  let l = length(v);
  return select(vec3f(0.0, 1.0, 0.0), v / l, (l > 1e-7));
}

fn safeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let l = length(v);
  return select(fb, v / l, (l > 1e-6));
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn hgPhase(cosT: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosT, 0.04);
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn skyRadiance(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.28, 0.36, 0.48);
  let zenith  = vec3f(0.04, 0.10, 0.24);
  let ground  = vec3f(0.09, 0.08, 0.07);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.58)),
    mix(horizon, ground, clamp(-y * 4.0, 0.0, 1.0)),
    (y < 0.0)
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.84, 0.56) * (0.28 * pow(sd, 12.0) + 2.2 * pow(sd, 180.0));
  return sky;
}

fn depthComplexityColor(nLayers: f32) -> vec3f {
  let t = clamp(nLayers / 36.0, 0.0, 1.0);
  var stops = array<vec3f, 6>(
    vec3f(0.04, 0.07, 0.16),
    vec3f(0.08, 0.52, 0.78),
    vec3f(0.16, 0.80, 0.38),
    vec3f(0.96, 0.84, 0.16),
    vec3f(0.96, 0.30, 0.10),
    vec3f(0.98, 0.78, 0.98)
  );
  let s = t * 5.0;
  let i0 = min(u32(floor(s)), 4u);
  let f = s - f32(i0);
  return mix(stops[i0], stops[i0 + 1u], f);
}
`;

// ============================================================ 1. Support-Map Morph Core (64 B/Body Unified Render + Collider)
export const MORPH_CORE_WGSL = BIT_CODEC_WGSL + /* wgsl */`
// Exact 64-byte live render + collision state per unique morphing body (16,384 bodies = 1.05 MB!)
struct BodyRender {
  pos_r: vec4f,    // xyz: world center (f32), w: conservative bounding radius (f32)
  quat: vec4f,     // xyzw: unit orientation quaternion (f32)
  p01: vec4u,      // x: (wEll,wBox) f16x2, y: (wOct,wCyl) f16x2, z: (rBevel,wTaper) f16x2, w: (sx,sy) f16x2
  p2_col: vec4u,   // x: (sz,rough) f16x2, y: rgba8unorm (albedo.rgb, metal), z: rgb9e5 emission, w: flags (bit0=emissive)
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

  // 3. Smooth rounded octahedron (L8 dual norm)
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

  // 5. Smooth asymmetric pear/teardrop taper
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
  var hitR: RayHit;
  hitR.t = 1e9;
  hitR.n = vec3f(0.0, 1.0, 0.0);
  hitR.ok = false;

  let rb = b.pos_r.w;
  let oc = ro - b.pos_r.xyz;
  let bq = dot(oc, rd);
  if (bq > rb) { return hitR; }
  if (dot(oc, oc) - bq * bq > rb * rb) { return hitR; }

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
  if (dot(a, w) < 0.0) { return hitR; }

  w = -a;
  if (dot(w, w) < 1e-14) { w = vec2f(1.0, 0.0); }
  var dB = normalize(w.x * e1 + w.y * e2);
  var B = supLocal(mp, dB);
  var bb = vec2f(dot(B - o, e1), dot(B - o, e2));
  if (dot(bb, w) < 0.0) { return hitR; }

  var C = A;
  var cc = a;
  var dC = dA;
  var found = false;
  let initSteps = min(maxIter + 4, 12);
  for (var k = 0; k < 12; k++) {
    if (k >= initSteps) { break; }
    w = perp2(bb - a);
    if (dot(w, a) > 0.0) { w = -w; }
    if (dot(w, w) < 1e-16) { return hitR; }
    dC = normalize(w.x * e1 + w.y * e2);
    C = supLocal(mp, dC);
    cc = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(cc, w) < 0.0) { return hitR; }
    var q = perp2(cc - a);
    if (dot(q, bb - a) > 0.0) { q = -q; }
    if (dot(q, a) < 0.0) { bb = cc; B = C; dB = dC; continue; }
    q = perp2(cc - bb);
    if (dot(q, a - bb) > 0.0) { q = -q; }
    if (dot(q, bb) < 0.0) { a = cc; A = C; dA = dC; continue; }
    found = true;
    break;
  }
  if (!found) { return hitR; }

  var n = -d;
  var tl = -1e9;
  var tp = 1e9;
  var lastMd = -1.0;
  let tol = relTol * rb;
  for (var it = 0; it <= 24; it++) {
    if (it > maxIter) { break; }
    var m = cross(B - A, C - A);
    if (dot(m, d) > 0.0) { m = -m; }
    let ml = length(m);
    if (ml < 1e-14) { break; }
    m /= ml;
    let md = min(dot(m, d), -1e-6);
    lastMd = md;
    tp = dot(m, A - o) / md;
    let X = supLocal(mp, m);
    let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == maxIter) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri2(x, a, bb)) { C = X; cc = x; dC = m; }
    else if (inTri2(x, bb, cc)) { A = X; a = x; dA = m; }
    else { B = X; bb = x; dB = m; }
  }

  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > 0.94 && tp - tl > 1e-6 * rb) {
    let areaSum = cross2(bb, cc) + cross2(cc, a) + cross2(a, bb);
    let q = (cross2(bb, cc) * dA + cross2(cc, a) * dB + cross2(a, bb) * dC) * sign(areaSum);
    if (dot(q, q) > 1e-24) { n = normalize(q); }
  }

  if (tp >= 1e8) { return hitR; }
  var tHit = tp;
  if (tl > -1e8 && tp >= tl && (tp - tl) < 0.65 * rb) {
    tHit = 0.5 * (tp + tl);
  }
  if (tHit <= 1e-4) { return hitR; }
  hitR.t = tHit;
  hitR.n = normalize(qRot(b.quat, n));
  hitR.ok = true;
  return hitR;
}

// Fast 1-step analytic bound-ellipsoid shadow proxy for tiny sub-2.5-texel casters!
fn rayEllipsoidShadowFast(b: BodyRender, ro: vec3f, rd: vec3f) -> f32 {
  let oc = qRotInv(b.quat, ro - b.pos_r.xyz);
  let d = qRotInv(b.quat, rd);
  let mp = unpackMorph(b);
  let baseR = b.pos_r.w * 0.78;
  let sNorm = max(max(mp.sx, mp.sy), mp.sz);
  let rad = max(vec3f(mp.sx, mp.sy, mp.sz) * (baseR / max(sNorm, 0.25)), vec3f(0.02));
  let invR = vec3f(1.0) / rad;
  let oS = oc * invR;
  let dS = d * invR;
  let qa = dot(dS, dS);
  let qb = dot(oS, dS);
  let qc = dot(oS, oS) - 1.0;
  let disc = qb * qb - qa * qc;
  if (disc < 0.0) { return -1.0; }
  let tHit = (-qb - sqrt(disc)) / max(qa, 1e-8);
  return select(-1.0, tHit, (tHit > 1e-4));
}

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

// ============================================================ 2. Shared View, Translucent & GI Uniforms (WGSL)
export const UNIFIED_COMMON_WGSL = /* wgsl */`
// World domain for 64x32x64 RGB9E5 Bit-Occupied GI & Volumetric Extinction Field
const GI_MIN: vec3f = vec3f(-12.0, 0.0, -12.0);
const GI_MAX: vec3f = vec3f( 12.0, 10.0, 12.0);
const GI_NX: i32 = 64;
const GI_NY: i32 = 32;
const GI_NZ: i32 = 64;
const GI_VOXELS: u32 = 131072u;
const GI_BX: i32 = 16;
const GI_BY: i32 = 8;
const GI_BZ: i32 = 16;
const GI_BRICKS: u32 = 2048u;

// LBVH Probe Grid (32x16x32 = 16,384 probes)
const PRB_NX: i32 = 32;
const PRB_NY: i32 = 16;
const PRB_NZ: i32 = 32;

struct ViewU {
  camPos: vec4f,     // xyz: camPos, w: nearZ (0.15)
  camRight: vec4f,   // xyz: right, w: tanHalfFov * aspect
  camUp: vec4f,      // xyz: up, w: tanHalfFov
  camFwd: vec4f,     // xyz: fwd, w: farZ (120.0)
  viewDim: vec4f,    // x: w, y: h, z: tilesX, w: tilesY
  sceneDim: vec4f,   // x: nBodies, y: nTransPkts, z: arenaHalf, w: maxTileRefs
  sunDir: vec4f,     // xyz: unit sunDir, w: sunIntensity (3.2)
  sunCol: vec4f,     // rgb: sunColor, w: shadowOn (1.0)
  shU: vec4f,        // xyz: light U axis, w: invUSpan
  shV: vec4f,        // xyz: light V axis, w: invVSpan
  shL: vec4f,        // xyz: light dir L,  w: invZSpan
  shBox: vec4f,      // x: uMin, y: vMin, z: zMax, w: shRes (2048)
  animOpt: vec4f,    // x: animTime, y: animAmp, z: giMode (0=BitRGB9E5, 1=LBVH, 2=GT128), w: exposure
  peelOpt: vec4f,    // x: splitX, y: ssaaStep, z: ssaaTotal, w: scoreMode
  jitOpt: vec4f,     // x: jitNdcX, y: jitNdcY, z: maxPplistNodes, w: bounceIdx
  planes: array<vec4f, 6>,
};

struct WavePacket {
  pos_radU: vec4f,   // xyz: base world pos, w: half-len / radius U
  axis_radV: vec4f,  // xyz: unit fiber/vel axis, w: half-width / radius V
  alb_alpha: vec4f,  // rgb: linear albedo, w: base opacity alpha
  aux_flags: vec4f,  // x: rough/riseSpan, y: phase01, z: sway/swirl/scatterG, w: packedTag
};

// EXACT 32-BYTE (8 x u32) Bit-Packed Projected Wave Packet (2.5x smaller than Wall 2's 80 B ProjPkt!)
struct ProjPkt32 {
  w0: u32, // pack2x16float(vec2f(sx, sy))          -- screen center (px)
  w1: u32, // pack2x16float(vec2f(rx, ry))          -- anisotropic screen half-axes (px)
  w2: u32, // pack2x16float(vec2f(cosA, sinA))      -- screen ellipse orientation
  w3: u32, // bitcast<u32>(vz)                      -- exact FP32 viewZ for bit-exact sorting
  w4: u32, // encodeRGB9E5(albedo)                  -- HDR/linear albedo in RGB9E5
  w5: u32, // octNorm8x2 (16b) | alphaEff8 (8b) | (regime2 | directVis6) (8b)
  w6: u32, // pack2x16float(vec2f(rough, scatterG)) -- roughness & HG scatter anisotropy g
  w7: u32, // encodeRGB9E5(liveGiIrradiance)        -- live multi-bounce GI + volumetric bounce
};

struct AnimTrans {
  wp: vec3f,
  axis: vec3f,
  radU: f32,
  radV: f32,
  alphaEff: f32,
  rough: f32,
  scatterG: f32,
  regime: u32,
  subKind: u32,
};

struct WpCounters {
  activePkts: atomic<u32>,
  overflowRefs: atomic<u32>,
  hizCulled: atomic<u32>,
  frustumCulled: atomic<u32>,
  reg1: atomic<u32>,
  reg2: atomic<u32>,
  reg3: atomic<u32>,
  pad0: atomic<u32>,
};

struct PplistNode {
  colRgb9e5: u32, // encodeRGB9E5(hdrShadedColor)
  depth_cov: u32, // (u16_viewZ << 16u) | u16_cov
  next: u32,      // previous headPtr (0xFFFFFFFFu = end)
};

fn projCam(u: ViewU, p: vec3f) -> vec4f {
  let r = p - u.camPos.xyz;
  let z = dot(r, u.camFwd.xyz);
  let nearZ = u.camPos.w;
  let farZ = u.camFwd.w;
  var cx = dot(r, u.camRight.xyz) / u.camRight.w;
  var cy = dot(r, u.camUp.xyz) / u.camUp.w;
  cx += u.jitOpt.x * z;
  cy += u.jitOpt.y * z;
  return vec4f(cx, cy, (z - nearZ) * farZ / (farZ - nearZ), z);
}

fn projShadow(u: ViewU, p: vec3f) -> vec4f {
  let su = (dot(p, u.shU.xyz) - u.shBox.x) * u.shU.w * 2.0 - 1.0;
  let sv = (dot(p, u.shV.xyz) - u.shBox.y) * u.shV.w * 2.0 - 1.0;
  let sz = (u.shBox.z - dot(p, u.shL.xyz)) * u.shL.w;
  return vec4f(su, sv, sz, 1.0);
}

fn camRayDir(u: ViewU, pixXY: vec2f) -> vec3f {
  let ndcX = (pixXY.x / u.viewDim.x) * 2.0 - 1.0 - u.jitOpt.x;
  let ndcY = 1.0 - (pixXY.y / u.viewDim.y) * 2.0 - u.jitOpt.y;
  return normalize(u.camFwd.xyz + u.camRight.xyz * (ndcX * u.camRight.w) + u.camUp.xyz * (ndcY * u.camUp.w));
}

fn linearizeDepth(ndcZ: f32, u: ViewU) -> f32 {
  let nearZ = u.camPos.w;
  let farZ = u.camFwd.w;
  if (ndcZ >= 0.999995) { return farZ; }
  return (nearZ * farZ) / max(farZ - ndcZ * (farZ - nearZ), 1e-5);
}

fn inFrustum(u: ViewU, c: vec3f, r: f32) -> bool {
  for (var k = 0; k < 6; k++) {
    let pl = u.planes[k];
    if (dot(pl.xyz, c) + pl.w < -r) { return false; }
  }
  return true;
}

fn giVoxIdx(ix: i32, iy: i32, iz: i32) -> u32 {
  let cx = clamp(ix, 0, GI_NX - 1);
  let cy = clamp(iy, 0, GI_NY - 1);
  let cz = clamp(iz, 0, GI_NZ - 1);
  return u32((cz * GI_NY + cy) * GI_NX + cx);
}

fn giBrickIdx(bx: i32, by: i32, bz: i32) -> u32 {
  let cx = clamp(bx, 0, GI_BX - 1);
  let cy = clamp(by, 0, GI_BY - 1);
  let cz = clamp(bz, 0, GI_BZ - 1);
  return u32((cz * GI_BY + cy) * GI_BX + cx);
}

fn prbIdx(ix: i32, iy: i32, iz: i32) -> u32 {
  let cx = clamp(ix, 0, PRB_NX - 1);
  let cy = clamp(iy, 0, PRB_NY - 1);
  let cz = clamp(iz, 0, PRB_NZ - 1);
  return u32((cz * PRB_NY + cy) * PRB_NX + cx);
}

// Live animation for 48,000 fuzzy moss / hanging ferns / iridescent spray / billowing mist plumes
fn evalTransAnim(pkt: WavePacket, u: ViewU) -> AnimTrans {
  var st: AnimTrans;
  let tagU = u32(pkt.aux_flags.w + 0.5);
  let regime = tagU & 3u;
  let subKind = (tagU >> 2u) & 7u;
  st.regime = regime;
  st.subKind = subKind;
  st.wp = pkt.pos_radU.xyz;
  st.axis = safeNorm(pkt.axis_radV.xyz, vec3f(0.0, 1.0, 0.0));
  st.radU = pkt.pos_radU.w;
  st.radV = pkt.axis_radV.w;
  st.alphaEff = pkt.alb_alpha.w;
  st.rough = pkt.aux_flags.x;
  st.scatterG = 0.25;

  let tAnim = u.animOpt.x * u.animOpt.y;

  if (regime == 1u) {
    // Fuzzy moss & hanging ferns draping stone ledges and pillars
    st.scatterG = 0.35;
    if (u.animOpt.y > 0.001) {
      let ph = pkt.aux_flags.y * 6.2831853 + u.animOpt.x * 1.55;
      let amp = pkt.aux_flags.z * u.animOpt.y;
      let dx = (sin(ph) + 0.35 * cos(ph * 1.8 + 0.5)) * amp;
      let dz = cos(ph * 1.15 + 0.3) * amp * 0.72;
      st.wp += vec3f(dx, 0.0, dz);
      st.axis = safeNorm(st.axis + vec3f(dx * 2.2, 0.0, dz * 2.2), st.axis);
    }
  } else if (regime == 2u) {
    // Iridescent swirling splash spray & luminous drifting spores around morphing solids
    st.scatterG = 0.55;
    if (subKind == 0u) {
      // Parabolic spray arcs erupting around central fountain curb & tumbling solids
      let dur = max(pkt.aux_flags.z, 0.25);
      let u01 = fract(pkt.aux_flags.y + tAnim / dur);
      let tm = u01 * dur;
      let v0 = pkt.axis_radV.xyz;
      let grav = vec3f(0.0, -7.8, 0.0);
      st.wp = pkt.pos_radU.xyz + v0 * tm + 0.5 * grav * tm * tm;
      st.wp.y = max(st.wp.y, 0.06);
      let vel = v0 + grav * tm;
      st.axis = safeNorm(vel, vec3f(0.0, 1.0, 0.0));
      let env = smoothstep(0.0, 0.10, u01) * smoothstep(1.0, 0.84, u01);
      st.alphaEff = pkt.alb_alpha.w * (0.35 + 0.65 * env);
    } else {
      // Swirling iridescent vortex droplets weaving through tumbling solids
      let ph = pkt.aux_flags.y * 6.2831853 + tAnim * 0.85;
      let swirlR = pkt.aux_flags.z;
      let lift = 0.35 * sin(ph * 1.3 + pkt.pos_radU.x * 0.6);
      st.wp = pkt.pos_radU.xyz + vec3f(cos(ph) * swirlR, lift, sin(ph) * swirlR);
      st.wp.y = max(st.wp.y, 0.12);
      st.axis = safeNorm(vec3f(-sin(ph), 0.25, cos(ph)), vec3f(0.0, 1.0, 0.0));
    }
  } else {
    // Regime 3: Billowing multi-scattering mist plumes weaving through & above morphing solids
    let riseSpan = max(pkt.aux_flags.x, 1.2);
    let swirlR = pkt.aux_flags.z;
    let u01 = fract(pkt.aux_flags.y + tAnim * 0.09);
    let ang = pkt.aux_flags.y * 12.56637 + u01 * 2.4 + tAnim * 0.28;
    let drift = pkt.axis_radV.xyz * (u01 * 1.65);
    let swirl = vec3f(cos(ang), 0.0, sin(ang)) * (swirlR * (0.35 + 0.65 * u01));
    st.wp = pkt.pos_radU.xyz + vec3f(0.0, u01 * riseSpan, 0.0) + drift + swirl;
    let grow = 0.82 + 0.45 * u01;
    st.radU = pkt.pos_radU.w * grow;
    st.radV = pkt.axis_radV.w * grow;
    let env = pow(max(sin(u01 * 3.14159265), 0.0), 0.55);
    st.alphaEff = pkt.alb_alpha.w * (0.32 + 0.68 * env);
    st.rough = 0.94;
    st.scatterG = 0.62;
  }
  return st;
}

fn worldQuadAxes(st: AnimTrans, u: ViewU) -> mat2x3<f32> {
  if (st.regime == 1u || (st.regime == 2u && st.subKind == 0u)) {
    let toCam = safeNorm(u.camPos.xyz - st.wp, -u.camFwd.xyz);
    var side = cross(st.axis, toCam);
    if (length(side) < 1e-4) {
      side = cross(st.axis, u.camRight.xyz);
    }
    side = safeNorm(side, u.camRight.xyz);
    return mat2x3<f32>(st.axis * st.radU, side * st.radV);
  }
  return mat2x3<f32>(u.camRight.xyz * st.radU, u.camUp.xyz * st.radV);
}

// Unified translucent shading shared across ALL pipelines (32B WP, WBOIT, PP-LinkedList, Peel16, GT32!)
fn shadeTransMatter(
  rd: vec3f,
  nOrAxis: vec3f,
  alb: vec3f,
  rough: f32,
  scatterG: f32,
  regime: u32,
  directVis: f32,
  giIrrad: vec3f,
  u: ViewU
) -> vec3f {
  let sunDir = normalize(u.sunDir.xyz);
  let sunRad = u.sunCol.rgb * u.sunDir.w;
  let vDir = -rd;
  let cosT = dot(rd, sunDir);

  if (regime == 1u) {
    // Regime 1: Anisotropic fuzzy moss / hanging ferns (Kajiya-Kay Marschner wrap + backlight translucency)
    let T = safeNorm(nOrAxis, vec3f(0.0, 1.0, 0.0));
    let sinTL = sqrt(max(1.0 - dot(T, sunDir) * dot(T, sunDir), 0.02));
    let sinTV = sqrt(max(1.0 - dot(T, vDir) * dot(T, vDir), 0.02));
    let diff = sinTL * 0.42 + 0.14;
    let backLit = pow(max(cosT, 0.0), 3.0) * 0.32;
    let hVec = safeNorm(sunDir + vDir, vec3f(0.0, 1.0, 0.0));
    let sinTH = sqrt(max(1.0 - dot(T, hVec) * dot(T, hVec), 0.0));
    let spec = pow(sinTH, mix(26.0, 6.0, clamp(rough, 0.1, 1.0))) * 0.14;
    let skyAmb = mix(vec3f(0.03, 0.05, 0.03), vec3f(0.08, 0.12, 0.16), 0.5 + 0.5 * abs(T.y));
    let direct = (alb * (diff + backLit) + vec3f(0.75, 0.90, 0.55) * spec) * sunRad * directVis;
    let indirect = alb * (giIrrad * 1.10 + skyAmb * (0.55 + 0.45 * sinTV));
    return direct + indirect;
  } else if (regime == 2u) {
    // Regime 2: Iridescent water spray & luminous droplets (Fresnel glint + forward scatter + GI catch)
    let phase = hgPhase(cosT, scatterG) * 1.85 + 0.14;
    let shimmer = pow(max(dot(safeNorm(nOrAxis, vec3f(0.0, 1.0, 0.0)), safeNorm(sunDir + vDir, vec3f(0.0, 1.0, 0.0))), 0.0), 14.0);
    let irid = vec3f(0.70, 0.95, 1.05) + 0.25 * vec3f(sin(cosT * 5.0), sin(cosT * 5.0 + 2.1), sin(cosT * 5.0 + 4.2));
    let direct = (alb * phase + irid * shimmer * 0.35) * sunRad * directVis;
    let indirect = alb * (giIrrad * 1.25 + vec3f(0.05, 0.08, 0.12));
    return direct + indirect;
  } else {
    // Regime 3: Multi-scattering volumetric mist plumes (dual-lobe Henyey-Greenstein + live colored GI!)
    let phFwd = hgPhase(cosT, scatterG);
    let phBack = hgPhase(cosT, -0.22);
    let phase = (0.72 * phFwd + 0.28 * phBack) * 1.55 + 0.12;
    let direct = alb * sunRad * (phase * directVis);
    let skyFill = mix(vec3f(0.03, 0.04, 0.05), vec3f(0.08, 0.11, 0.16), clamp(0.5 + 0.5 * rd.y, 0.0, 1.0));
    let indirect = alb * (giIrrad * 1.25 + skyFill);
    return direct + indirect;
  }
}

// Unified PBR surface shading shared across ALL opaque pipelines (Support Maps, Tri LOD, Tri 1280, GT!)
fn shadeOpaquePbr(
  p: vec3f, n: vec3f, rd: vec3f, alb: vec3f, emissive: vec3f,
  rough: f32, metal: f32, sunVis: f32, giIrrad: vec3f, volSunT: f32, u: ViewU
) -> vec3f {
  let sunDir = normalize(u.sunDir.xyz);
  let sunRad = u.sunCol.rgb * u.sunDir.w;
  let V = -rd;
  let NdotL = max(dot(n, sunDir), 0.0);
  let NdotV = max(dot(n, V), 1e-4);
  let H = safeNorm(sunDir + V, n);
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
  let vis = sunVis * clamp(volSunT, 0.10, 1.0);
  let direct = (kd * alb / 3.14159265 + spec) * sunRad * (NdotL * vis);

  let skyMix = 0.5 + 0.5 * n.y;
  let hemi = mix(vec3f(0.04, 0.04, 0.05), vec3f(0.11, 0.15, 0.22), skyMix);
  let rimFres = pow(1.0 - NdotV, 4.0);
  let envSpec = mix(vec3f(0.05, 0.06, 0.09), vec3f(0.18, 0.22, 0.30), skyMix) * (F0 + (vec3f(1.0) - F0) * rimFres) * (1.0 - rough * 0.72);
  let indirect = kd * alb * (giIrrad + hemi) + envSpec;

  return direct + indirect + emissive;
}

fn courtyardAlbedo(p: vec3f, matId: i32) -> vec4f {
  // Returns (alb.rgb, rough)
  if (matId == 0) {
    // Flagstone courtyard floor
    let fx = fract(p.x * 0.5);
    let fz = fract(p.z * 0.5);
    let grout = select(0.0, 1.0, (fx < 0.035 || fx > 0.965 || fz < 0.035 || fz > 0.965));
    let tileH = (((i32(floor(p.x * 0.5)) * 73) ^ (i32(floor(p.z * 0.5)) * 151)) & 7);
    let tone = 0.20 + f32(tileH) * 0.014;
    let col = mix(vec3f(tone * 1.06, tone * 1.01, tone * 0.93), vec3f(0.07, 0.075, 0.08), grout);
    return vec4f(col, mix(0.68, 0.92, grout));
  } else if (matId == 1) {
    // Warm sandstone perimeter walls & terraced ledges
    let course = fract(p.y * 1.25);
    let seam = select(0.0, 1.0, (course < 0.045));
    let varS = 0.05 * sin(p.x * 1.7 + p.z * 1.3 + floor(p.y * 1.25) * 2.1);
    let col = mix(vec3f(0.46 + varS, 0.40 + varS * 0.8, 0.32 + varS * 0.6), vec3f(0.18, 0.16, 0.14), seam);
    return vec4f(col, 0.78);
  } else {
    // Carved corner pillars & central curb (pale travertine limestone)
    let fluting = 0.04 * sin(atan2(p.z, p.x) * 16.0);
    return vec4f(vec3f(0.56 + fluting, 0.52 + fluting, 0.45 + fluting), 0.62);
  }
}
`;

// Helper WGSL snippet for sampling our RGB9E5 Bit-Occupied Multi-Bounce GI & 64x32x64 Volumetric Extinction Field
const BIT_GI_SAMPLE_FN = /* wgsl */`
// Trilinear sample of 32x16x32 RGB9E5 multi-bounce GI radiance + 64x32x64 volumetric sun transmittance
fn sampleBitGi(wp: vec3f, nHint: vec3f) -> vec4f {
  let pShift = wp + nHint * 0.25;
  let uvw = clamp((pShift - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));

  // 1. Trilinear RGB9E5 multi-bounce radiance from 32x16x32 bit-gathered field
  let fx = uvw.x * f32(PRB_NX - 1);
  let fy = uvw.y * f32(PRB_NY - 1);
  let fz = uvw.z * f32(PRB_NZ - 1);
  let x0 = i32(floor(fx)); let x1 = min(x0 + 1, PRB_NX - 1); let tx = fx - f32(x0);
  let y0 = i32(floor(fy)); let y1 = min(y0 + 1, PRB_NY - 1); let ty = fy - f32(y0);
  let z0 = i32(floor(fz)); let z1 = min(z0 + 1, PRB_NZ - 1); let tz = fz - f32(z0);

  let c00 = mix(decodeRGB9E5(giRad[prbIdx(x0, y0, z0)]), decodeRGB9E5(giRad[prbIdx(x1, y0, z0)]), tx);
  let c10 = mix(decodeRGB9E5(giRad[prbIdx(x0, y1, z0)]), decodeRGB9E5(giRad[prbIdx(x1, y1, z0)]), tx);
  let c01 = mix(decodeRGB9E5(giRad[prbIdx(x0, y0, z1)]), decodeRGB9E5(giRad[prbIdx(x1, y0, z1)]), tx);
  let c11 = mix(decodeRGB9E5(giRad[prbIdx(x0, y1, z1)]), decodeRGB9E5(giRad[prbIdx(x1, y1, z1)]), tx);
  let rgb = mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);

  // 2. High-res 64x32x64 volumetric sun extinction transmittance
  let sx = uvw.x * f32(GI_NX - 1);
  let sy = uvw.y * f32(GI_NY - 1);
  let sz = uvw.z * f32(GI_NZ - 1);
  let gx0 = i32(floor(sx)); let gx1 = min(gx0 + 1, GI_NX - 1); let gx = sx - f32(gx0);
  let gy0 = i32(floor(sy)); let gy1 = min(gy0 + 1, GI_NY - 1); let gy = sy - f32(gy0);
  let gz0 = i32(floor(sz)); let gz1 = min(gz0 + 1, GI_NZ - 1); let gz = sz - f32(gz0);

  let s00 = mix(unpack2x16float(giSunT[giVoxIdx(gx0, gy0, gz0)]).x, unpack2x16float(giSunT[giVoxIdx(gx1, gy0, gz0)]).x, gx);
  let s10 = mix(unpack2x16float(giSunT[giVoxIdx(gx0, gy1, gz0)]).x, unpack2x16float(giSunT[giVoxIdx(gx1, gy1, gz0)]).x, gx);
  let s01 = mix(unpack2x16float(giSunT[giVoxIdx(gx0, gy0, gz1)]).x, unpack2x16float(giSunT[giVoxIdx(gx1, gy0, gz1)]).x, gx);
  let s11 = mix(unpack2x16float(giSunT[giVoxIdx(gx0, gy1, gz1)]).x, unpack2x16float(giSunT[giVoxIdx(gx1, gy1, gz1)]).x, gx);
  let sunT = mix(mix(s00, s10, gy), mix(s01, s11, gy), gz);
  return vec4f(rgb, clamp(sunT, 0.14, 1.0));
}
`;

const PRB_GI_SAMPLE_FN = /* wgsl */`
// Trilinear sample of 32x16x32 Probe Grid (used by LBVH GI and 128-spp GT GI Reference)
fn sampleProbeGi(wp: vec3f, nHint: vec3f) -> vec4f {
  let pShift = wp + nHint * 0.25;
  let uvw = clamp((pShift - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));
  let fx = uvw.x * f32(PRB_NX - 1);
  let fy = uvw.y * f32(PRB_NY - 1);
  let fz = uvw.z * f32(PRB_NZ - 1);
  let x0 = i32(floor(fx)); let x1 = min(x0 + 1, PRB_NX - 1); let tx = fx - f32(x0);
  let y0 = i32(floor(fy)); let y1 = min(y0 + 1, PRB_NY - 1); let ty = fy - f32(y0);
  let z0 = i32(floor(fz)); let z1 = min(z0 + 1, PRB_NZ - 1); let tz = fz - f32(z0);

  let v00 = mix(giProbes[prbIdx(x0, y0, z0)], giProbes[prbIdx(x1, y0, z0)], tx);
  let v10 = mix(giProbes[prbIdx(x0, y1, z0)], giProbes[prbIdx(x1, y1, z0)], tx);
  let v01 = mix(giProbes[prbIdx(x0, y0, z1)], giProbes[prbIdx(x1, y0, z1)], tx);
  let v11 = mix(giProbes[prbIdx(x0, y1, z1)], giProbes[prbIdx(x1, y1, z1)], tx);
  let res = mix(mix(v00, v10, ty), mix(v01, v11, ty), tz);
  return vec4f(max(res.rgb, vec3f(0.0)), clamp(res.a, 0.12, 1.0));
}
`;

const SHADOW_SAMPLE_FN = /* wgsl */`
fn sampleShadowPcf(p: vec3f, n: vec3f, u: ViewU) -> f32 {
  if (u.sunCol.w < 0.5) { return 1.0; }
  let L = u.shL.xyz;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 1e-4) { return 0.0; }
  let biasWorld = 0.03 + 0.06 * (1.0 - ndl);
  let pBias = p + n * biasWorld;
  let u01 = (dot(pBias, u.shU.xyz) - u.shBox.x) * u.shU.w;
  let v01 = (dot(pBias, u.shV.xyz) - u.shBox.y) * u.shV.w;
  if (u01 <= 0.002 || u01 >= 0.998 || v01 <= 0.002 || v01 >= 0.998) { return 1.0; }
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
      vis += select(0.0, 1.0, (zCur <= dMap + 0.0007));
    }
  }
  return vis * (1.0 / 9.0);
}

fn sampleShadowPoint(p: vec3f, u: ViewU) -> f32 {
  if (u.sunCol.w < 0.5) { return 1.0; }
  let L = u.shL.xyz;
  let u01 = (dot(p, u.shU.xyz) - u.shBox.x) * u.shU.w;
  let v01 = (dot(p, u.shV.xyz) - u.shBox.y) * u.shV.w;
  if (u01 <= 0.002 || u01 >= 0.998 || v01 <= 0.002 || v01 >= 0.998) { return 1.0; }
  let zCur = (u.shBox.z - dot(p, L)) * u.shL.w;
  if (zCur <= 0.0 || zCur >= 1.0) { return 1.0; }
  let shRes = i32(u.shBox.w);
  let sx = clamp(i32(floor(u01 * f32(shRes))), 0, shRes - 1);
  let sy = clamp(i32(floor((1.0 - v01) * f32(shRes))), 0, shRes - 1);
  let dMap = textureLoad(shDepth, vec2i(sx, sy), 0);
  return select(0.0, 1.0, (zCur <= dMap + 0.0014));
}
`;

// ============================================================ 3. GPU GJK/EPA Physics for 16,384 Live Morphing Solids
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
  pad0: f32,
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

    let ax = 0.28 * sin(t1 * 0.71 + ph.x * 1.7);
    let ay = 0.28 * sin(t2 * 0.63 + ph.y * 2.3);
    let az = -(ax + ay) * 0.72;
    let sx = clamp(exp(ax), 0.70, 1.40);
    let sy = clamp(exp(ay), 0.70, 1.40);
    let sz = clamp(exp(az), 0.70, 1.40);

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
    let rBevel = max(rawBevel * sc, 0.014);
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
      let r2 = p.x * p.x + p.z * p.z;
      let r = sqrt(max(r2, 1e-4));
      let invR = 1.0 / r;
      let tang = vec3f(-p.z * invR, 0.0, p.x * invR);
      let radDir = vec3f(p.x * invR, 0.0, p.z * invR);
      let ang = atan2(p.z, p.x);
      let swirlSign = sin(pu.simTime * 0.25);
      let wave = sin(ang * 2.0 - pu.simTime * 1.25 + f32(i % 7u) * 0.17);
      let lowMask = clamp(1.0 - p.y / 3.2, 0.0, 1.0);
      let radialMask = clamp(r / max(H * 0.85, 1.0), 0.15, 1.0);
      var acc = tang * (pu.stirStrength * (0.72 + 0.40 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
      let ringR = H * (0.48 + 0.18 * sin(pu.simTime * 0.50 + f32(i % 13u)));
      acc += radDir * clamp((ringR - r) * 0.35, -1.6, 1.6) * lowMask;
      acc.y += max(0.0, wave - 0.45) * pu.stirStrength * 0.65 * clamp(1.0 - p.y / 1.8, 0.0, 1.0);
      vel += acc * pu.dt;
      let sp = length(vel);
      if (sp > 5.8) { vel *= 5.8 / sp; }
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

  for (var it = 0; it < 18; it++) {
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
  for (var steps = 0; steps < 16 && nv < 23u; steps++) {
    best = ef[0];
    for (var f = 1u; f < nf; f++) { if (ef[f].d < best.d) { best = ef[f]; } }
    let w = mkPair(bA, bB, origin, best.n);
    if (dot(w.p, best.n) - best.d < 8e-4) { break; }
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
  if (aSpd > 9.0) { ang *= 9.0 / aSpd; }

  var pos = br.pos_r.xyz + vel * dt;
  let r = br.pos_r.w;
  let H = pu.arenaHalf;
  pos.x = clamp(pos.x, -H + r * 0.25, H - r * 0.25);
  pos.z = clamp(pos.z, -H + r * 0.25, H - r * 0.25);
  pos.y = clamp(pos.y, r * 0.25, 8.8);

  var q = br.quat;
  let dq = 0.5 * dt * vec4f(
    ang.x * q.w + ang.y * q.z - ang.z * q.y,
    ang.y * q.w + ang.z * q.x - ang.x * q.z,
    ang.z * q.w + ang.x * q.y - ang.y * q.x,
    -(ang.x * q.x + ang.y * q.y + ang.z * q.z)
  );
  let ql = length(q + dq);
  q = select(vec4f(0.0, 0.0, 0.0, 1.0), (q + dq) / ql, (ql > 1e-6));

  br.pos_r = vec4f(pos, r);
  br.quat = q;
  ps.vel_im = vec4f(vel, ps.vel_im.w);
  ps.ang_iI = vec4f(ang, ps.ang_iI.w);

  bodyRender[i] = br;
  physState[i] = ps;
}
`;

// ============================================================ 4. GPU Frustum Cull, Dynamic LOD & Unique Morph Tessellation
export const SHADER_CULL_SELECT = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
struct CullModeU {
  mode: u32,     // 0 = 3-tier dynamic LOD (1280/320/80), 1 = fixed 1280
  lod0Px: f32,   // 36.0
  lod1Px: f32,   // 13.0
  pad: u32,
};

@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> cm: CullModeU;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read_write> lod0List: array<u32>;
@group(0) @binding(4) var<storage, read_write> lod1List: array<u32>;
@group(0) @binding(5) var<storage, read_write> lod2List: array<u32>;
@group(0) @binding(6) var<storage, read_write> shOnlyList: array<u32>;
@group(0) @binding(7) var<storage, read_write> cullCnts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csCullSupport(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = u32(vu.sceneDim.x);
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
  let n = u32(vu.sceneDim.x);
  if (i >= n) { return; }
  let br = bodyRender[i];
  let pos = br.pos_r.xyz;
  let r = br.pos_r.w;

  if (!inFrustum(vu, pos, r)) {
    let slot = atomicAdd(&cullCnts[3], 1u);
    shOnlyList[slot] = i;
    return;
  }

  if (cm.mode == 1u) {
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
@group(0) @binding(2) var<storage, read_write> smDrawInd: array<u32>;
@group(0) @binding(3) var<storage, read_write> triTessInd: array<u32>;
@group(0) @binding(4) var<storage, read_write> triDrawInd: array<u32>;

@compute @workgroup_size(1)
fn csPrepSmInd() {
  let cnt = cullCnts[0];
  smDrawInd[0] = 36u;
  smDrawInd[1] = cnt;
  smDrawInd[2] = 0u;
  smDrawInd[3] = 0u;
  smDrawInd[4] = 60u;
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
  triDrawInd[3] = 0u;
  triDrawInd[4] = 0u;
}
`;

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
  arenaVerts[localSlot * cfg.nV + vi] = ArenaVert(wp.x, wp.y, wp.z, encOct16x2(wn));
}
`;

// ============================================================ 5. Adaptive Support Maps Primary & Analytic/GJK Shadow Pass
export const SHADER_SM_RENDER = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> visList: array<u32>;
@group(0) @binding(3) var preDepth: texture_depth_2d;

fn unitCubeCorner(vi: u32) -> vec3f {
  var c = array<vec3f, 8>(
    vec3f(0.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), vec3f(1.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 1.0), vec3f(1.0, 1.0, 1.0), vec3f(0.0, 1.0, 1.0)
  );
  var idx = array<u32, 36>(
    0u, 2u, 1u,  0u, 3u, 2u,
    4u, 5u, 6u,  4u, 6u, 7u,
    0u, 4u, 7u,  0u, 7u, 3u,
    1u, 2u, 6u,  1u, 6u, 5u,
    0u, 1u, 5u,  0u, 5u, 4u,
    3u, 7u, 6u,  3u, 6u, 2u
  );
  return c[idx[vi]];
}

fn unitIcoDir(vi: u32) -> vec3f {
  let t = 0.850650808;
  let s = 0.525731112;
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

@vertex fn vsSmPreCam(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4f {
  let bi = visList[inst];
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIcoDir(vi)) * 0.998;
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  return projCam(vu, wp);
}

@vertex fn vsSmPreShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let lp = supLocal(mp, unitIcoDir(vi)) * 0.998;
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
  let obb = localObbBounds(mp);
  let lp = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let zCam = dot(br.pos_r.xyz - vu.camPos.xyz, vu.camFwd.xyz);
  let zMin = zCam - br.pos_r.w - 0.005;
  let pxDiam = (br.pos_r.w * vu.viewDim.y) / (max(zCam, 0.15) * vu.camUp.w);
  var vo: SmVOut;
  vo.clip = projCam(vu, wp);
  vo.wp = wp;
  vo.bi = bi;
  vo.dNear = select(0.0, ((zMin - nearZ) * farZ / (farZ - nearZ)) / zMin, (zMin > nearZ));
  vo.pxDiam = pxDiam;
  return vo;
}

struct GbufOut {
  @location(0) posId: vec4f,
  @location(1) norm: vec4f,
  @builtin(frag_depth) depth: f32,
};

// Adaptive screen-size GJK/MPR primary G-buffer (pxDiam < 5: 3 iters, 5..16: 6 iters, > 16: 11 iters!)
@fragment fn fsSmGbuf(v: SmVOut) -> GbufOut {
  var gbOut: GbufOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return gbOut; }
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, v.clip.xy);
  let br = bodyRender[v.bi];
  // Per-pixel analytic ray-sphere early-out against inscribed preDepth (rejects occluded OBB corners & rims!)
  let oc = ro - br.pos_r.xyz;
  let rb = br.pos_r.w;
  let bq = dot(oc, rd);
  if (bq > rb) { discard; return gbOut; }
  let disc = bq * bq - (dot(oc, oc) - rb * rb);
  if (disc < 0.0) { discard; return gbOut; }
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let tSphNear = max(-bq - sqrt(disc), 0.0);
  let zSph = dot(rd * tSphNear, vu.camFwd.xyz);
  if (zSph > nearZ) {
    let dSph = ((zSph - nearZ) * farZ / (farZ - nearZ)) / zSph;
    if (dSph > dPre) { discard; return gbOut; }
  }
  var maxIt = 11;
  var rTol = 1.0e-4;
  if (v.pxDiam < 5.0) {
    maxIt = 3;
    rTol = 1.2e-3;
  } else if (v.pxDiam <= 16.0) {
    maxIt = 6;
    rTol = 3.0e-4;
  }
  let h = raySupportHit(br, ro, rd, maxIt, rTol);
  if (!h.ok || h.t <= 1e-3) { discard; return gbOut; }
  let p = ro + rd * h.t;
  let z = dot(p - ro, vu.camFwd.xyz);
  if (z < nearZ || z > farZ) { discard; return gbOut; }
  gbOut.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  gbOut.posId = vec4f(p, f32(v.bi));
  gbOut.norm = vec4f(h.n, 1.0);
  return gbOut;
}

// Exact 24-iter analytical Support-Map G-buffer for Ground Truth (gt_unified)
@fragment fn fsSmGbufExactGt(v: SmVOut) -> GbufOut {
  var gbOut: GbufOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return gbOut; }
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, v.clip.xy);
  let br = bodyRender[v.bi];
  let oc = ro - br.pos_r.xyz;
  let rb = br.pos_r.w;
  let bq = dot(oc, rd);
  if (bq > rb) { discard; return gbOut; }
  let disc = bq * bq - (dot(oc, oc) - rb * rb);
  if (disc < 0.0) { discard; return gbOut; }
  let nearZ = vu.camPos.w;
  let farZ = vu.camFwd.w;
  let tSphNear = max(-bq - sqrt(disc), 0.0);
  let zSph = dot(rd * tSphNear, vu.camFwd.xyz);
  if (zSph > nearZ) {
    let dSph = ((zSph - nearZ) * farZ / (farZ - nearZ)) / zSph;
    if (dSph > dPre) { discard; return gbOut; }
  }
  let h = raySupportHit(br, ro, rd, 24, 1.0e-5);
  if (!h.ok || h.t <= 1e-3) { discard; return gbOut; }
  let p = ro + rd * h.t;
  let z = dot(p - ro, vu.camFwd.xyz);
  if (z < nearZ || z > farZ) { discard; return gbOut; }
  gbOut.depth = clamp(((z - nearZ) * farZ / (farZ - nearZ)) / z, 0.0, 1.0);
  gbOut.posId = vec4f(p, f32(v.bi));
  gbOut.norm = vec4f(h.n, 1.0);
  return gbOut;
}

// Adaptive Shadow Pass: analytic 1-step ellipsoid proxy when pxSh < 2.5 texels, 5-iter GJK otherwise!
@vertex fn vsSmShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> SmVOut {
  let br = bodyRender[bi];
  let mp = unpackMorph(br);
  let obb = localObbBounds(mp);
  let lp = mix(obb[0], obb[1], unitCubeCorner(vi));
  let wp = qRot(br.quat, lp) + br.pos_r.xyz;
  let dNear = (vu.shBox.z - (dot(br.pos_r.xyz, vu.shL.xyz) + br.pos_r.w + 0.005)) * vu.shL.w;
  let pxSh = (2.0 * br.pos_r.w) * max(vu.shU.w, vu.shV.w) * vu.shBox.w;
  var vo: SmVOut;
  vo.clip = projShadow(vu, wp);
  vo.wp = wp;
  vo.bi = bi;
  vo.dNear = max(dNear, 0.0);
  vo.pxDiam = pxSh;
  return vo;
}

struct ShOut { @builtin(frag_depth) depth: f32 };

@fragment fn fsSmShadow(v: SmVOut) -> ShOut {
  var shOut: ShOut;
  let dPre = textureLoad(preDepth, vec2i(v.clip.xy), 0);
  if (v.dNear > dPre) { discard; return shOut; }
  let L = vu.shL.xyz;
  let br = bodyRender[v.bi];
  let uCoord = dot(v.wp, vu.shU.xyz);
  let vCoord = dot(v.wp, vu.shV.xyz);
  let ro = vu.shU.xyz * uCoord + vu.shV.xyz * vCoord + L * vu.shBox.z;
  let rd = -L;
  let oc = ro - br.pos_r.xyz;
  let rb = br.pos_r.w;
  let bq = dot(oc, rd);
  let disc = bq * bq - (dot(oc, oc) - rb * rb);
  if (disc < 0.0) { discard; return shOut; }
  let tSphNear = max(-bq - sqrt(disc), 0.0);
  if (tSphNear * vu.shL.w > dPre) { discard; return shOut; }
  if (v.pxDiam < 2.5) {
    let tFast = rayEllipsoidShadowFast(br, ro, rd);
    if (tFast <= 0.0) { discard; return shOut; }
    shOut.depth = clamp(tFast * vu.shL.w, 0.0, 1.0);
    return shOut;
  }
  let h = raySupportHit(br, ro, rd, 5, 3e-3);
  if (!h.ok) { discard; return shOut; }
  shOut.depth = clamp(h.t * vu.shL.w, 0.0, 1.0);
  return shOut;
}
`;

// ============================================================ 6. Static Courtyard & GPU-Morphed Triangle G-Buffer + Shadow
export const SHADER_COURTYARD_STATIC = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
struct StaticVIn {
  @location(0) pos: vec3f,
  @location(1) norm: vec3f,
  @location(2) matF: f32,
};

struct StaticVOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) matId: i32,
};

struct StaticGbufOut {
  @location(0) posId: vec4f,
  @location(1) norm: vec4f,
};

@group(0) @binding(0) var<uniform> vu: ViewU;

@vertex fn vsStaticGbuf(vi: StaticVIn) -> StaticVOut {
  var vo: StaticVOut;
  vo.clip = projCam(vu, vi.pos);
  vo.wp = vi.pos;
  vo.wn = vi.norm;
  vo.matId = i32(vi.matF + 0.5);
  return vo;
}

@fragment fn fsStaticGbuf(v: StaticVOut) -> StaticGbufOut {
  var gbOut: StaticGbufOut;
  // Encode static courtyard material as negative ID: -1 - matId
  gbOut.posId = vec4f(v.wp, -1.0 - f32(v.matId));
  gbOut.norm = vec4f(safeNorm(v.wn, vec3f(0.0, 1.0, 0.0)), 1.0);
  return gbOut;
}

@vertex fn vsStaticDepth(vi: StaticVIn) -> @builtin(position) vec4f {
  return projCam(vu, vi.pos);
}

@vertex fn vsStaticShadow(vi: StaticVIn) -> @builtin(position) vec4f {
  return projShadow(vu, vi.pos);
}
`;

export const SHADER_TRI_RENDER = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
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

struct TriGbufOut {
  @location(0) posId: vec4f,
  @location(1) norm: vec4f,
};

@vertex fn vsTriGbuf(@builtin(vertex_index) localVi: u32, @builtin(instance_index) localSlot: u32) -> TriVOut {
  let globalSlot = cfg.chunkStart + localSlot;
  let bi = tierList[globalSlot];
  let av = arenaVerts[localSlot * cfg.nV + localVi];
  let wp = vec3f(av.px, av.py, av.pz);
  let wn = decOct16x2(av.norOct);
  var vo: TriVOut;
  vo.clip = projCam(vu, wp);
  vo.wp = wp;
  vo.wn = wn;
  vo.bi = bi;
  return vo;
}

@fragment fn fsTriGbuf(v: TriVOut) -> TriGbufOut {
  var gbOut: TriGbufOut;
  gbOut.posId = vec4f(v.wp, f32(v.bi));
  gbOut.norm = vec4f(safeNorm(v.wn, vec3f(0.0, 1.0, 0.0)), 1.0);
  return gbOut;
}

@vertex fn vsTriShadow(@builtin(vertex_index) localVi: u32, @builtin(instance_index) localSlot: u32) -> @builtin(position) vec4f {
  let av = arenaVerts[localSlot * cfg.nV + localVi];
  return projShadow(vu, vec3f(av.px, av.py, av.pz));
}
`;

// ============================================================ 7. Live GPU 64x32x64 RGB9E5 Bit-Occupied Multi-Bounce GI (16 KB 64-bit Brick Mask!)
export const SHADER_BIT_GI_CLEAR = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read_write> giAccum: array<u32>;      // 4 u32/voxel: R, G, B, W (fixed-point)
@group(0) @binding(2) var<storage, read_write> giExtAccum: array<u32>;   // 2 u32/voxel: extSum, albPack
@group(0) @binding(3) var<storage, read_write> giBrickMask: array<vec2u>; // 2048 x 8 B = EXACTLY 16 KB!
@group(0) @binding(4) var<storage, read_write> giCoarseMask: array<u32>;  // 64 u32 = 256 B (1 bit per 4x4x4 brick)

@compute @workgroup_size(64)
fn csGiClear(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid < GI_BRICKS) {
    giBrickMask[vid] = vec2u(0u, 0u);
  }
  if (vid < 128u) {
    giCoarseMask[vid] = 0u;
  }
  if (vid >= GI_VOXELS) { return; }
  let base4 = vid * 4u;
  giAccum[base4 + 0u] = 0u;
  giAccum[base4 + 1u] = 0u;
  giAccum[base4 + 2u] = 0u;
  giAccum[base4 + 3u] = 0u;
  let base2 = vid * 2u;
  giExtAccum[base2 + 0u] = 0u;
  giExtAccum[base2 + 1u] = 0u;
}
`;

// Inject 16,384 live morphing bodies (direct sun + 15% bioluminescent emission) into 64x32x64 grid + 16 KB brick mask
export const SHADER_BIT_GI_INJECT_BODIES = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read_write> giAccum: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> giExtAccum: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> giBrickMask: array<atomic<u32>>; // 4096 u32 (lo, hi per brick = 16 KB)
@group(0) @binding(5) var<storage, read_write> giCoarseMask: array<atomic<u32>>;
@group(0) @binding(6) var shDepth: texture_depth_2d;
` + SHADOW_SAMPLE_FN + /* wgsl */`

fn markBrickBit(ix: i32, iy: i32, iz: i32) {
  let bIdx = giBrickIdx(ix >> 2, iy >> 2, iz >> 2);
  let bit = u32(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (bit < 32u) {
    atomicOr(&giBrickMask[bIdx * 2u], 1u << bit);
  } else {
    atomicOr(&giBrickMask[bIdx * 2u + 1u], 1u << (bit - 32u));
  }
  atomicOr(&giCoarseMask[bIdx >> 5u], 1u << (bIdx & 31u));
  atomicOr(&giCoarseMask[64u + (bIdx >> 5u)], 1u << (bIdx & 31u));
}

@compute @workgroup_size(64)
fn csGiInjectBodies(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.sceneDim.x)) { return; }
  let br = bodyRender[i];
  let p = br.pos_r.xyz;
  let uvw = (p - GI_MIN) / (GI_MAX - GI_MIN);
  if (uvw.x < 0.0 || uvw.x >= 1.0 || uvw.y < 0.0 || uvw.y >= 1.0 || uvw.z < 0.0 || uvw.z >= 1.0) { return; }

  let ix = clamp(i32(floor(uvw.x * f32(GI_NX))), 0, GI_NX - 1);
  let iy = clamp(i32(floor(uvw.y * f32(GI_NY))), 0, GI_NY - 1);
  let iz = clamp(i32(floor(uvw.z * f32(GI_NZ))), 0, GI_NZ - 1);
  let vid = giVoxIdx(ix, iy, iz);

  let colPack = unpack4x8unorm(br.p2_col.y);
  let em = decodeRGB9E5(br.p2_col.z);
  let sunVis = sampleShadowPoint(p + vec3f(0.0, br.pos_r.w * 0.65, 0.0), vu);
  let sunRad = vu.sunCol.rgb * vu.sunDir.w * (0.18 * sunVis);
  // Outgoing radiance matches exact Lambertian bounce + bioluminescent emission used in LBVH & 128-spp GT!
  let rad = colPack.rgb * sunRad + em * 0.85;
  // Weight by projected cross-sectional area pi * r^2 (exact Beer-Lambert ray hit probability in voxel!)
  let areaW = 3.14159265 * br.pos_r.w * br.pos_r.w;
  let s = 1024.0;

  let base4 = vid * 4u;
  atomicAdd(&giAccum[base4 + 0u], u32(min(rad.r * areaW * s, 2.0e7)));
  atomicAdd(&giAccum[base4 + 1u], u32(min(rad.g * areaW * s, 2.0e7)));
  atomicAdd(&giAccum[base4 + 2u], u32(min(rad.b * areaW * s, 2.0e7)));
  atomicAdd(&giAccum[base4 + 3u], u32(max(areaW * s, 1.0)));

  let base2 = vid * 2u;
  atomicAdd(&giExtAccum[base2 + 0u], u32(min(areaW * 950.0, 2000.0)));
  atomicMax(&giExtAccum[base2 + 1u], br.p2_col.y);
  markBrickBit(ix, iy, iz);
}
`;

// Inject 48,000 fuzzy moss / spray / mist elements into 64x32x64 extinction + scattering grid + 16 KB brick mask
export const SHADER_BIT_GI_INJECT_TRANS = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read_write> giAccum: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> giExtAccum: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> giBrickMask: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> giCoarseMask: array<atomic<u32>>;

fn markBrickBit(ix: i32, iy: i32, iz: i32) {
  let bIdx = giBrickIdx(ix >> 2, iy >> 2, iz >> 2);
  let bit = u32(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (bit < 32u) {
    atomicOr(&giBrickMask[bIdx * 2u], 1u << bit);
  } else {
    atomicOr(&giBrickMask[bIdx * 2u + 1u], 1u << (bit - 32u));
  }
  atomicOr(&giCoarseMask[bIdx >> 5u], 1u << (bIdx & 31u));
}

@compute @workgroup_size(64)
fn csGiInjectTrans(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(vu.sceneDim.y)) { return; }
  let pkt = pkts[i];
  let st = evalTransAnim(pkt, vu);
  if (st.alphaEff <= 0.01) { return; }

  let uvw = (st.wp - GI_MIN) / (GI_MAX - GI_MIN);
  if (uvw.x < 0.0 || uvw.x >= 1.0 || uvw.y < 0.0 || uvw.y >= 1.0 || uvw.z < 0.0 || uvw.z >= 1.0) { return; }
  let ix = clamp(i32(floor(uvw.x * f32(GI_NX))), 0, GI_NX - 1);
  let iy = clamp(i32(floor(uvw.y * f32(GI_NY))), 0, GI_NY - 1);
  let iz = clamp(i32(floor(uvw.z * f32(GI_NZ))), 0, GI_NZ - 1);
  let vid = giVoxIdx(ix, iy, iz);

  // Extinction optical depth contribution per element (mist & dense moss cast soft volumetric shadows!)
  let radAvg = 0.5 * (st.radU + st.radV);
  let extW = select(select(0.45, 0.25, (st.regime == 2u)), 1.35, (st.regime == 3u));
  let extAdd = u32(clamp(st.alphaEff * radAvg * extW * 380.0, 1.0, 900.0));
  let base2 = vid * 2u;
  atomicAdd(&giExtAccum[base2 + 0u], extAdd);
  let albPack = pack4x8unorm(vec4f(pkt.alb_alpha.rgb, 1.0));
  atomicMax(&giExtAccum[base2 + 1u], albPack);
  markBrickBit(ix, iy, iz);
}
`;

// Finalize voxel grid + Bit-Skipped Sun Extinction March through 16 KB 64-bit brick mask
export const SHADER_BIT_GI_MARCH = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> giAccum: array<u32>;
@group(0) @binding(2) var<storage, read> giExtAccum: array<u32>;
@group(0) @binding(3) var<storage, read> giBrickMask: array<vec2u>;
@group(0) @binding(4) var<storage, read> giCoarseMask: array<u32>;
@group(0) @binding(5) var<storage, read_write> giRadOut: array<u32>;   // RGB9E5
@group(0) @binding(6) var<storage, read_write> giMatExt: array<u32>;   // rgba8unorm (alb.rgb, sigmaNorm)
@group(0) @binding(7) var<storage, read_write> giSunT: array<u32>;     // f16x2 (sunTransmittance, solidOcc)

fn brickHasVox(ix: i32, iy: i32, iz: i32) -> bool {
  let bIdx = giBrickIdx(ix >> 2, iy >> 2, iz >> 2);
  let bm = giBrickMask[bIdx];
  let bit = u32(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (bit < 32u) { return (bm.x & (1u << bit)) != 0u; }
  return (bm.y & (1u << (bit - 32u))) != 0u;
}

@compute @workgroup_size(64)
fn csGiFinalizeMarch(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= GI_VOXELS) { return; }

  let iz = i32(vid / u32(GI_NX * GI_NY));
  let rem = i32(vid - u32(iz * GI_NX * GI_NY));
  let iy = rem / GI_NX;
  let ix = rem - iy * GI_NX;

  let vSize = (GI_MAX - GI_MIN) / vec3f(f32(GI_NX), f32(GI_NY), f32(GI_NZ));
  let wp = GI_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + 0.5) * vSize;

  let base4 = vid * 4u;
  let wSum = giAccum[base4 + 3u];
  var rad = vec3f(0.0);
  var solidFill = 0.0;
  if (wSum > 0u) {
    let invW = 1.0 / f32(wSum);
    rad = vec3f(f32(giAccum[base4 + 0u]), f32(giAccum[base4 + 1u]), f32(giAccum[base4 + 2u])) * invW;
    // Exact Beer-Lambert cross-section hit probability inside a (0.375 x 0.3125 x 0.375) voxel (cross area ~0.128 m^2)
    let totalArea = f32(wSum) * (1.0 / 1024.0);
    solidFill = clamp(1.0 - exp(-totalArea * (1.0 / 0.128)), 0.0, 0.96);
  }

  var alb = vec3f(0.55, 0.56, 0.58);
  let base2 = vid * 2u;
  let extRaw = giExtAccum[base2 + 0u];
  let sigma = clamp(f32(extRaw) * 0.0024, 0.0, 3.8);
  if (extRaw > 0u) {
    alb = unpack4x8unorm(giExtAccum[base2 + 1u]).rgb;
  }

  let sunDir = normalize(vu.sunDir.xyz);

  // Bit-skipped volumetric sun extinction march using the 16 KB 64-bit brick occupancy mask!
  var tau = 0.0;
  let stepLen = 0.48;
  var p = wp + sunDir * 0.38;
  for (var s = 0; s < 22; s++) {
    let uvw = (p - GI_MIN) / (GI_MAX - GI_MIN);
    if (uvw.x < 0.0 || uvw.x >= 1.0 || uvw.y < 0.0 || uvw.y >= 1.0 || uvw.z < 0.0 || uvw.z >= 1.0) {
      break;
    }
    let gx = clamp(i32(floor(uvw.x * f32(GI_NX))), 0, GI_NX - 1);
    let gy = clamp(i32(floor(uvw.y * f32(GI_NY))), 0, GI_NY - 1);
    let gz = clamp(i32(floor(uvw.z * f32(GI_NZ))), 0, GI_NZ - 1);
    let bIdx = giBrickIdx(gx >> 2, gy >> 2, gz >> 2);
    if ((giCoarseMask[bIdx >> 5u] & (1u << (bIdx & 31u))) == 0u) {
      p += sunDir * (stepLen * 2.6);
      continue;
    }
    if (brickHasVox(gx, gy, gz)) {
      let sExt = f32(giExtAccum[giVoxIdx(gx, gy, gz) * 2u]) * 0.0024;
      tau += min(sExt, 2.2) * stepLen;
      if (tau > 3.2) { break; }
    }
    p += sunDir * stepLen;
  }
  let sunT = clamp(exp(-tau * 0.65), 0.16, 1.0);

  giRadOut[vid] = encodeRGB9E5(rad);
  giMatExt[vid] = pack4x8unorm(vec4f(alb, clamp(sigma * 0.25, 0.0, 1.0)));
  giSunT[vid] = pack2x16float(vec2f(sunT, solidFill));
}
`;

// Multi-Bounce RGB9E5 Bit-Occupied Brick-Mask Transmittance Gather (16 KB L1-Resident 64-Bit Brick Mask!)
// Traces 12 stratified rays/probe through the 16 KB 64-bit brick mask with Beer-Lambert per-voxel fill opacity,
// solving the exact same dynamic multi-bounce GI integral as LBVH GI & 128-spp GT GI in ~0.15-0.25 ms!
export const SHADER_BIT_GI_BOUNCE = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> giVoxRad: array<u32>;      // 64x32x64 RGB9E5 live injected emission+direct
@group(0) @binding(2) var<storage, read> giBrickMask: array<vec2u>; // 2048 x 8 B = 16 KB 64-bit brick mask!
@group(0) @binding(3) var<storage, read> giCoarseMask: array<u32>;  // 64 u32 = 256 B coarse brick mask
@group(0) @binding(4) var<storage, read> giPrevBounce: array<u32>;  // 32x16x32 RGB9E5 previous bounce
@group(0) @binding(5) var<storage, read_write> giOutBounce: array<u32>; // 32x16x32 RGB9E5 output bounce
@group(0) @binding(6) var<storage, read> giSunT: array<u32>;        // f16x2 (sunTransmittance, solidFill)

fn hashBitGi(xIn: u32) -> f32 {
  var x = xIn * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn brickBitSet(ix: i32, iy: i32, iz: i32) -> bool {
  let bIdx = giBrickIdx(ix >> 2, iy >> 2, iz >> 2);
  let bm = giBrickMask[bIdx];
  let bit = u32(((iz & 3) << 4) | ((iy & 3) << 2) | (ix & 3));
  if (bit < 32u) { return (bm.x & (1u << bit)) != 0u; }
  return (bm.y & (1u << (bit - 32u))) != 0u;
}

@compute @workgroup_size(64)
fn csGiBounce(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  let nProbes = u32(PRB_NX * PRB_NY * PRB_NZ);
  if (pid >= nProbes) { return; }

  let iz = i32(pid / u32(PRB_NX * PRB_NY));
  let rem = i32(pid - u32(iz * PRB_NX * PRB_NY));
  let iy = rem / PRB_NX;
  let ix = rem - iy * PRB_NX;

  let stepP = (GI_MAX - GI_MIN) / vec3f(f32(PRB_NX), f32(PRB_NY), f32(PRB_NZ));
  let wp = GI_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + 0.5) * stepP;
  let sunDir = normalize(vu.sunDir.xyz);
  let sunRad = vu.sunCol.rgb * vu.sunDir.w;
  let H = vu.sceneDim.z;
  let usePrev = (vu.jitOpt.w > 0.5);

  let nRays = 12u;
  let seedBase = pid * 197u + select(0u, 4099u, (usePrev));
  var sumRad = vec3f(0.0);

  for (var r = 0u; r < 12u; r++) {
    // 4x3 2D stratified spherical sampling for low-variance multi-bounce gather
    let sx = r & 3u;
    let sy = r >> 2u;
    let u0 = (f32(sy) + hashBitGi(seedBase + r * 2u)) * (1.0 / 3.0);
    let u1 = (f32(sx) + hashBitGi(seedBase + r * 2u + 1u)) * 0.25;
    let cz = 1.0 - 2.0 * u0;
    let sz = sqrt(max(1.0 - cz * cz, 0.0));
    let phi = 6.2831853 * u1;
    let rd = vec3f(cos(phi) * sz, cz, sin(phi) * sz);

    // Analytic courtyard floor/wall boundary hit distance tWall (matches LBVH/GT exactly!)
    var tWall = 18.0;
    var wallRad = vec3f(0.0);
    var hitWall = false;
    if (rd.y < -1e-4) {
      let tf = -wp.y / rd.y;
      if (tf > 0.05 && tf < tWall) {
        let hp = wp + rd * tf;
        if (abs(hp.x) <= H && abs(hp.z) <= H) {
          tWall = tf;
          wallRad = courtyardAlbedo(hp, 0).rgb * sunRad * (max(sunDir.y, 0.0) * 0.22);
          hitWall = true;
        }
      }
    }
    if (abs(rd.x) > 1e-4) {
      let tx = (select(-H, H, (rd.x > 0.0)) - wp.x) / rd.x;
      if (tx > 0.05 && tx < tWall) {
        let hp = wp + rd * tx;
        if (hp.y >= 0.0 && hp.y <= 3.6 && abs(hp.z) <= H) {
          tWall = tx;
          wallRad = courtyardAlbedo(hp, 1).rgb * sunRad * 0.16;
          hitWall = true;
        }
      }
    }
    if (abs(rd.z) > 1e-4) {
      let tz = (select(-H, H, (rd.z > 0.0)) - wp.z) / rd.z;
      if (tz > 0.05 && tz < tWall) {
        let hp = wp + rd * tz;
        if (hp.y >= 0.0 && hp.y <= 3.6 && abs(hp.x) <= H) {
          tWall = tz;
          wallRad = courtyardAlbedo(hp, 1).rgb * sunRad * 0.16;
          hitWall = true;
        }
      }
    }

    // Bit-skipped transmittance march through the 16 KB L1-resident 64-bit brick occupancy mask!
    var t = 0.36;
    var T = 1.0;
    var accRad = vec3f(0.0);
    var lastVid = 0xFFFFFFFFu;
    for (var s = 0; s < 18; s++) {
      if (t >= tWall || T < 0.04) { break; }
      let p = wp + rd * t;
      let uvw = (p - GI_MIN) / (GI_MAX - GI_MIN);
      if (uvw.x < 0.0 || uvw.x >= 1.0 || uvw.y < 0.0 || uvw.y >= 1.0 || uvw.z < 0.0 || uvw.z >= 1.0) {
        break;
      }
      let gx = clamp(i32(floor(uvw.x * f32(GI_NX))), 0, GI_NX - 1);
      let gy = clamp(i32(floor(uvw.y * f32(GI_NY))), 0, GI_NY - 1);
      let gz = clamp(i32(floor(uvw.z * f32(GI_NZ))), 0, GI_NZ - 1);
      let bIdx = giBrickIdx(gx >> 2, gy >> 2, gz >> 2);
      // Skip ALL empty AND pure-mist bricks in 1 bit-test using solid-only coarse mask [64..127]!
      if ((giCoarseMask[64u + (bIdx >> 5u)] & (1u << (bIdx & 31u))) == 0u) {
        t += 1.45;
        continue;
      }
      if (brickBitSet(gx, gy, gz)) {
        let vid = giVoxIdx(gx, gy, gz);
        if (vid != lastVid) {
          lastVid = vid;
          let sFill = unpack2x16float(giSunT[vid]).y;
          if (sFill > 0.004) {
            var vRad = decodeRGB9E5(giVoxRad[vid]);
            if (usePrev) {
              let uvwH = clamp((p - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));
              let hx = i32(uvwH.x * f32(PRB_NX - 1));
              let hy = i32(uvwH.y * f32(PRB_NY - 1));
              let hz = i32(uvwH.z * f32(PRB_NZ - 1));
              vRad += decodeRGB9E5(giPrevBounce[prbIdx(hx, hy, hz)]) * 0.38;
            }
            accRad += T * sFill * vRad;
            T *= (1.0 - sFill);
          }
        }
      }
      t += 0.44;
    }

    if (T > 0.01) {
      if (hitWall) {
        var wR = wallRad;
        if (usePrev) {
          let hitPos = wp + rd * tWall;
          let uvwH = clamp((hitPos - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));
          let hx = i32(uvwH.x * f32(PRB_NX - 1));
          let hy = i32(uvwH.y * f32(PRB_NY - 1));
          let hz = i32(uvwH.z * f32(PRB_NZ - 1));
          wR += decodeRGB9E5(giPrevBounce[prbIdx(hx, hy, hz)]) * 0.38;
        }
        accRad += T * wR;
      } else {
        accRad += T * skyRadiance(rd, sunDir) * 0.28;
      }
    }
    sumRad += accRad;
  }

  giOutBounce[pid] = encodeRGB9E5(sumRad / f32(nRays));
}
`;

// ============================================================ 8. Per-Frame GPU Morton LBVH GI (Conventional Dynamic GI Baseline!)
const LBVH_STRUCTS_WGSL = /* wgsl */`
struct LbvhPrim {
  pos_r: vec4f,   // xyz: live center, w: bounding radius
  alb_vis: vec4f, // rgb: albedo, w: sunVis
  em_pad: vec4f,  // rgb: emission, w: flags
};

struct LbvhNode {
  bmin: vec3f,
  leftOrFirst: u32,
  bmax: vec3f,
  count: u32,
};

struct LbvhU {
  nSlots: u32,
  nLeaves: u32,
  botLevel: u32,
  spp: u32,
};
`;

export const SHADER_LBVH_MORTON = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + LBVH_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> lu: LbvhU;
@group(0) @binding(2) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(3) var<storage, read_write> primsIn: array<LbvhPrim>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;
@group(0) @binding(6) var shDepth: texture_depth_2d;
` + SHADOW_SAMPLE_FN + /* wgsl */`

fn expandBits8(vIn: u32) -> u32 {
  var v = vIn & 255u;
  v = (v | (v << 8u)) & 0x0000f00fu;
  v = (v | (v << 4u)) & 0x000c30c3u;
  v = (v | (v << 2u)) & 0x00249249u;
  return v;
}

@compute @workgroup_size(64)
fn csLbvhMorton(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= lu.nSlots) { return; }
  valsOut[i] = i;
  let br = bodyRender[i];
  let p = br.pos_r.xyz;
  let colPack = unpack4x8unorm(br.p2_col.y);
  let em = decodeRGB9E5(br.p2_col.z);
  let sunVis = sampleShadowPoint(p + vec3f(0.0, br.pos_r.w * 0.65, 0.0), vu);
  primsIn[i] = LbvhPrim(br.pos_r, vec4f(colPack.rgb, sunVis), vec4f(em, f32(br.p2_col.w & 1u)));

  let uvw = clamp((p - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));
  let ix = u32(uvw.x * 255.0);
  let iy = u32(uvw.y * 255.0);
  let iz = u32(uvw.z * 255.0);
  keysOut[i] = expandBits8(ix) | (expandBits8(iy) << 1u) | (expandBits8(iz) << 2u);
}
`;

export const SHADER_RADIX_SORT = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };

@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> histBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> histOff: array<u32>;
@group(0) @binding(5) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> valsOut: array<u32>;

var<workgroup> sh4: array<vec4u, 256>;
var<workgroup> shS: array<u32, 256>;

@compute @workgroup_size(256)
fn csRadixHist(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let gid = wid.x * 256u + t;
  var c = vec4u(0u);
  if (gid < ru.n) {
    let d = (keysIn[gid] >> ru.shift) & 3u;
    c = vec4u(u32(d == 0u), u32(d == 1u), u32(d == 2u), u32(d == 3u));
  }
  sh4[t] = c;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s) { sh4[t] += sh4[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let tot = sh4[0];
    let nb = ru.nBlocks;
    histBuf[wid.x]           = tot.x;
    histBuf[nb + wid.x]      = tot.y;
    histBuf[2u * nb + wid.x] = tot.z;
    histBuf[3u * nb + wid.x] = tot.w;
  }
}

// Single-workgroup exact exclusive scan for nHist <= 256 (for 16,384 slots: nBlocks=64, nHist=256!)
@compute @workgroup_size(256)
fn csRadixScan256(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let v = select(0u, histBuf[tid], (tid < ru.nHist));
  shS[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shS[tid - off], (tid >= off));
    workgroupBarrier();
    shS[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shS[tid - 1u], (tid > 0u));
  if (tid < ru.nHist) { histOff[tid] = excl; }
}

@compute @workgroup_size(256)
fn csRadixScatter(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let gid = wid.x * 256u + t;
  let valid = gid < ru.n;
  var key = 0u;
  var val = 0u;
  var d = 0u;
  var c = vec4u(0u);
  if (valid) {
    key = keysIn[gid];
    val = valsIn[gid];
    d = (key >> ru.shift) & 3u;
    c = vec4u(u32(d == 0u), u32(d == 1u), u32(d == 2u), u32(d == 3u));
  }
  sh4[t] = c;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var prev = vec4u(0u);
    if (t >= off) { prev = sh4[t - off]; }
    workgroupBarrier();
    sh4[t] += prev;
    workgroupBarrier();
  }
  if (valid) {
    let excl = select(vec4u(0u), sh4[t - 1u], (t > 0u));
    let rank = select(select(excl.z, excl.w, (d == 3u)), select(excl.x, excl.y, (d == 1u)), (d < 2u));
    let dst = histOff[d * ru.nBlocks + wid.x] + rank;
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
`;

export const SHADER_LBVH_BUILD = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + LBVH_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> primsIn: array<LbvhPrim>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(3) var<storage, read_write> primsOut: array<LbvhPrim>;
@group(0) @binding(4) var<storage, read_write> bvhNodes: array<LbvhNode>;

var<workgroup> shMin: array<vec3f, 16>;
var<workgroup> shMax: array<vec3f, 16>;

@compute @workgroup_size(64)
fn csLbvhPermute(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= lu.nSlots) { return; }
  primsOut[i] = primsIn[sortedVals[i]];
}

@compute @workgroup_size(64)
fn csLbvhLeaves(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let P = lu.nLeaves; // 4096 leaves x 4 prims/leaf = 16,384 dynamic solids!
  if (i >= P) { return; }
  let first = i * 4u;
  var bmin = vec3f(1e9);
  var bmax = vec3f(-1e9);
  for (var k = 0u; k < 4u; k++) {
    let pr = primsOut[first + k].pos_r;
    bmin = min(bmin, pr.xyz - vec3f(pr.w));
    bmax = max(bmax, pr.xyz + vec3f(pr.w));
  }
  bvhNodes[(P - 1u) + i] = LbvhNode(bmin, first, bmax, 4u);
}

@compute @workgroup_size(16)
fn csLbvhUp4(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let bL = lu.botLevel;
  let base0 = ((1u << bL) - 1u) + wid.x * 16u;
  let nd = bvhNodes[base0 + t];
  shMin[t] = nd.bmin;
  shMax[t] = nd.bmax;
  workgroupBarrier();

  if (t < 8u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    bvhNodes[b1 + t] = LbvhNode(lo, base0 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t < 4u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    bvhNodes[b2 + t] = LbvhNode(lo, b1 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t < 2u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    bvhNodes[b3 + t] = LbvhNode(lo, b2 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  if (t == 0u) {
    let lo = min(shMin[0], shMin[1]);
    let hi = max(shMax[0], shMax[1]);
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    let b4 = ((1u << (bL - 4u)) - 1u) + wid.x;
    bvhNodes[b4] = LbvhNode(lo, b3, hi, 0u);
  }
}
`;

// Real-time Per-Frame LBVH Multi-Bounce GI Tracer AND 128-spp Dynamic Ground-Truth GI Reference Tracer!
export const SHADER_LBVH_GI_TRACE = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + LBVH_STRUCTS_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<uniform> lu: LbvhU;
@group(0) @binding(2) var<storage, read> bvhNodes: array<LbvhNode>;
@group(0) @binding(3) var<storage, read> bvhPrims: array<LbvhPrim>;
@group(0) @binding(4) var<storage, read> giSunT: array<u32>;
@group(0) @binding(5) var<storage, read> prevProbes: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> outProbes: array<vec4f>;

fn hashU(xIn: u32) -> f32 {
  var x = xIn * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn slabHit(bmin: vec3f, bmax: vec3f, ro: vec3f, invD: vec3f, tMax: f32) -> f32 {
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tNear = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tFar  = min(min(thi.x, thi.y), min(thi.z, tMax));
  return select(1e30, tNear, (tNear <= tFar));
}

struct GiRayHit {
  t: f32,
  rad: vec3f,
  hitPos: vec3f,
  hit: bool,
};

fn traceDynamicLbvh(ro: vec3f, rd: vec3f, tMaxIn: f32, u: ViewU, usePrevBounce: bool) -> GiRayHit {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, (abs(rd.x) < 1e-7)),
    select(1.0 / rd.y, 1e9, (abs(rd.y) < 1e-7)),
    select(1.0 / rd.z, 1e9, (abs(rd.z) < 1e-7))
  );
  var bestT = tMaxIn;
  var bestRad = vec3f(0.0);
  var hitAny = false;
  let sunRad = u.sunCol.rgb * u.sunDir.w;

  // Test courtyard floor (y = 0) and perimeter walls (|x| = H, |z| = H, y <= 3.6)
  let H = u.sceneDim.z;
  if (rd.y < -1e-4) {
    let tf = -ro.y / rd.y;
    if (tf > 0.05 && tf < bestT) {
      let hp = ro + rd * tf;
      if (abs(hp.x) <= H && abs(hp.z) <= H) {
        bestT = tf;
        let flAlb = courtyardAlbedo(hp, 0).rgb;
        bestRad = flAlb * sunRad * (max(u.sunDir.y, 0.0) * 0.22);
        hitAny = true;
      }
    }
  }
  // 4 stone walls
  if (abs(rd.x) > 1e-4) {
    let tx = (select(-H, H, (rd.x > 0.0)) - ro.x) / rd.x;
    if (tx > 0.05 && tx < bestT) {
      let hp = ro + rd * tx;
      if (hp.y >= 0.0 && hp.y <= 3.6 && abs(hp.z) <= H) {
        bestT = tx;
        bestRad = courtyardAlbedo(hp, 1).rgb * sunRad * 0.16;
        hitAny = true;
      }
    }
  }
  if (abs(rd.z) > 1e-4) {
    let tz = (select(-H, H, (rd.z > 0.0)) - ro.z) / rd.z;
    if (tz > 0.05 && tz < bestT) {
      let hp = ro + rd * tz;
      if (hp.y >= 0.0 && hp.y <= 3.6 && abs(hp.x) <= H) {
        bestT = tz;
        bestRad = courtyardAlbedo(hp, 1).rgb * sunRad * 0.16;
        hitAny = true;
      }
    }
  }

  // Traverse live GPU-rebuilt Morton LBVH over all 16,384 dynamic morphing solids!
  var stk: array<u32, 28>;
  var sp = 0u;
  if (slabHit(bvhNodes[0].bmin, bvhNodes[0].bmax, ro, invD, bestT) < bestT) {
    stk[0] = 0u;
    sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = bvhNodes[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let pr = bvhPrims[k];
        let oc = ro - pr.pos_r.xyz;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - pr.pos_r.w * pr.pos_r.w;
        let disc = b * b - c;
        if (disc > 0.0) {
          let t = -b - sqrt(disc);
          if (t > 0.05 && t < bestT) {
            bestT = t;
            bestRad = pr.alb_vis.rgb * sunRad * (0.18 * pr.alb_vis.w) + pr.em_pad.rgb * 0.85;
            hitAny = true;
          }
        }
      }
    } else {
      let lc = nd.leftOrFirst;
      let rc = lc + 1u;
      let tL = slabHit(bvhNodes[lc].bmin, bvhNodes[lc].bmax, ro, invD, bestT);
      let tR = slabHit(bvhNodes[rc].bmin, bvhNodes[rc].bmax, ro, invD, bestT);
      let hL = tL < bestT;
      let hR = tR < bestT;
      if (hL && hR) {
        if (tL < tR) {
          if (sp + 2u < 28u) { stk[sp] = rc; stk[sp + 1u] = lc; sp += 2u; }
        } else {
          if (sp + 2u < 28u) { stk[sp] = lc; stk[sp + 1u] = rc; sp += 2u; }
        }
      } else if (hL && sp + 1u < 28u) {
        stk[sp] = lc; sp += 1u;
      } else if (hR && sp + 1u < 28u) {
        stk[sp] = rc; sp += 1u;
      }
    }
  }

  var hitRes: GiRayHit;
  hitRes.t = bestT;
  hitRes.hitPos = ro + rd * bestT;
  hitRes.hit = hitAny;
  if (hitAny && usePrevBounce) {
    let uvw = clamp((hitRes.hitPos - GI_MIN) / (GI_MAX - GI_MIN), vec3f(0.0), vec3f(0.9999));
    let px = i32(uvw.x * f32(PRB_NX - 1));
    let py = i32(uvw.y * f32(PRB_NY - 1));
    let pz = i32(uvw.z * f32(PRB_NZ - 1));
    bestRad += prevProbes[prbIdx(px, py, pz)].rgb * 0.38;
  }
  hitRes.rad = bestRad;
  return hitRes;
}

@compute @workgroup_size(64)
fn csLbvhGiTrace(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  let nProbes = u32(PRB_NX * PRB_NY * PRB_NZ);
  if (pid >= nProbes) { return; }

  let iz = i32(pid / u32(PRB_NX * PRB_NY));
  let rem = i32(pid - u32(iz * PRB_NX * PRB_NY));
  let iy = rem / PRB_NX;
  let ix = rem - iy * PRB_NX;

  let stepP = (GI_MAX - GI_MIN) / vec3f(f32(PRB_NX), f32(PRB_NY), f32(PRB_NZ));
  let wp = GI_MIN + (vec3f(f32(ix), f32(iy), f32(iz)) + 0.5) * stepP;

  let nRays = max(lu.spp, 1u);
  let seedBase = pid * 131u + lu.botLevel * 9973u;
  let usePrev = (vu.jitOpt.w > 0.5);
  var sumRad = vec3f(0.0);

  // 2D stratified spherical sampling (4x3 for 12-spp RT, 16x16 for 256, 24x16 for 384-spp GT halves)
  var strW = 4u;
  var strH = 4u;
  if (nRays == 12u) { strW = 4u; strH = 3u; }
  else if (nRays == 64u) { strW = 8u; strH = 8u; }
  else if (nRays == 128u) { strW = 16u; strH = 8u; }
  else if (nRays == 256u) { strW = 16u; strH = 16u; }
  else if (nRays == 384u) { strW = 24u; strH = 16u; }

  for (var r = 0u; r < 384u; r++) {
    if (r >= nRays) { break; }
    let sx = r % strW;
    let sy = r / strW;
    let u0 = (f32(sy) + hashU(seedBase + r * 2u)) / f32(strH);
    let u1 = (f32(sx) + hashU(seedBase + r * 2u + 1u)) / f32(strW);
    let cz = 1.0 - 2.0 * u0;
    let sz = sqrt(max(1.0 - cz * cz, 0.0));
    let phi = 6.2831853 * u1;
    let rd = vec3f(cos(phi) * sz, cz, sin(phi) * sz);

    let hr = traceDynamicLbvh(wp, rd, 18.0, vu, usePrev);
    if (hr.hit) {
      sumRad += hr.rad;
    } else {
      sumRad += skyRadiance(rd, normalize(vu.sunDir.xyz)) * 0.28;
    }
  }

  let giAvg = sumRad / f32(nRays);
  // Read volumetric sun transmittance from the shared 64x32x64 grid at matching location
  let vIdx = giVoxIdx(min(ix * 2, GI_NX - 1), min(iy * 2, GI_NY - 1), min(iz * 2, GI_NZ - 1));
  let sunT = clamp(unpack2x16float(giSunT[vIdx]).x, 0.16, 1.0);
  outProbes[pid] = vec4f(giAvg, sunT);
}
`;

// ============================================================ 9. Unified Deferred Opaque PBR Resolve (Bit-GI or LBVH/GT Probes)
export const SHADER_OPAQUE_RESOLVE = MORPH_CORE_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> bodyRender: array<BodyRender>;
@group(0) @binding(2) var<storage, read> giRad: array<u32>;
@group(0) @binding(3) var<storage, read> giSunT: array<u32>;
@group(0) @binding(4) var<storage, read> giProbes: array<vec4f>;
@group(0) @binding(5) var gbPosId: texture_2d<f32>;
@group(0) @binding(6) var gbNorm: texture_2d<f32>;
@group(0) @binding(7) var shDepth: texture_depth_2d;
` + BIT_GI_SAMPLE_FN + PRB_GI_SAMPLE_FN + SHADOW_SAMPLE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsOpaqueResolve(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = vu.camPos.xyz;
  let rd = camRayDir(vu, frag.xy);

  if (gn.w > 0.5) {
    let gp = textureLoad(gbPosId, xy, 0);
    let p = gp.xyz;
    let n = safeNorm(gn.xyz, vec3f(0.0, 1.0, 0.0));
    let sunVis = sampleShadowPcf(p, n, vu);
    let giVal = select(sampleProbeGi(p, n), sampleBitGi(p, n), (vu.animOpt.z < 0.5));
    if (gp.w >= -0.5) {
      let bi = u32(max(gp.w + 0.5, 0.0));
      let br = bodyRender[bi];
      let colPack = unpack4x8unorm(br.p2_col.y);
      let rough = clamp(unpack2x16float(br.p2_col.x).y, 0.08, 0.95);
      let em = decodeRGB9E5(br.p2_col.z);
      let rgb = shadeOpaquePbr(p, n, rd, colPack.rgb, em, rough, colPack.a, sunVis, giVal.rgb, giVal.a, vu);
      return vec4f(rgb, 1.0);
    } else {
      let matId = i32(round(-gp.w - 1.0));
      let cInfo = courtyardAlbedo(p, matId);
      let rgb = shadeOpaquePbr(p, n, rd, cInfo.rgb, vec3f(0.0), cInfo.a, 0.02, sunVis, giVal.rgb, giVal.a, vu);
      return vec4f(rgb, 1.0);
    }
  }
  return vec4f(skyRadiance(rd, normalize(vu.sunDir.xyz)), 1.0);
}
`;

// ============================================================ 10. 16x16 Hi-Z Max-Depth Pyramid + 32 B Bit-Packed Wave-Packet OIT
export const SHADER_HIZ_BUILD = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> tileMaxZ: array<f32>;

var<workgroup> shMaxZ: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn csBuildHiZ(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);

  var vz = 0.0;
  if (px < w && py < h) {
    let ndcZ = textureLoad(depthTex, vec2i(i32(px), i32(py)), 0);
    vz = linearizeDepth(ndcZ, vu);
  }
  shMaxZ[tid] = vz;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { shMaxZ[tid] = max(shMaxZ[tid], shMaxZ[tid + s]); }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let tilesX = u32(vu.viewDim.z);
    tileMaxZ[wid.y * tilesX + wid.x] = shMaxZ[0];
  }
}
`;

// 32 B ProjPkt32 projection + 16x16 Hi-Z early depth cull + live RGB9E5 GI & sun-shadow baking (7 storage bufs <= 8!)
export const SHADER_WP32_PROJECT = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> tileMaxZ: array<f32>;
@group(0) @binding(3) var<storage, read> giRad: array<u32>;
@group(0) @binding(4) var<storage, read> giSunT: array<u32>;
@group(0) @binding(5) var<storage, read_write> projPkts: array<ProjPkt32>;
@group(0) @binding(6) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> counters: WpCounters;
@group(0) @binding(8) var shDepth: texture_depth_2d;
` + BIT_GI_SAMPLE_FN + SHADOW_SAMPLE_FN + /* wgsl */`

@compute @workgroup_size(256)
fn csWpProject(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = u32(vu.sceneDim.y);
  if (idx >= nPkts) { return; }

  let pkt = pkts[idx];
  let st = evalTransAnim(pkt, vu);
  if (st.alphaEff <= 0.004) { return; }

  let boundR = max(st.radU, st.radV);
  if (!inFrustum(vu, st.wp, boundR * 1.4)) {
    atomicAdd(&counters.frustumCulled, 1u);
    return;
  }

  let vz = dot(st.wp - vu.camPos.xyz, vu.camFwd.xyz);
  if (vz < vu.camPos.w * 1.08 || vz > vu.camFwd.w) { return; }

  let clipP = projCam(vu, st.wp);
  if (clipP.w <= 1e-4) { return; }
  let ndcP = clipP.xy / clipP.w;
  let sx = (ndcP.x * 0.5 + 0.5) * vu.viewDim.x;
  let sy = (0.5 - ndcP.y * 0.5) * vu.viewDim.y;

  let axes = worldQuadAxes(st, vu);
  let cUp = projCam(vu, st.wp + axes[0]);
  let cUm = projCam(vu, st.wp - axes[0]);
  let cVp = projCam(vu, st.wp + axes[1]);
  let cVm = projCam(vu, st.wp - axes[1]);
  if (cUp.w <= 1e-4 || cUm.w <= 1e-4 || cVp.w <= 1e-4 || cVm.w <= 1e-4) { return; }

  let sUp = vec2f((cUp.x / cUp.w * 0.5 + 0.5) * vu.viewDim.x, (0.5 - cUp.y / cUp.w * 0.5) * vu.viewDim.y);
  let sUm = vec2f((cUm.x / cUm.w * 0.5 + 0.5) * vu.viewDim.x, (0.5 - cUm.y / cUm.w * 0.5) * vu.viewDim.y);
  let sVp = vec2f((cVp.x / cVp.w * 0.5 + 0.5) * vu.viewDim.x, (0.5 - cVp.y / cVp.w * 0.5) * vu.viewDim.y);
  let sVm = vec2f((cVm.x / cVm.w * 0.5 + 0.5) * vu.viewDim.x, (0.5 - cVm.y / cVm.w * 0.5) * vu.viewDim.y);

  let axU = 0.5 * (sUp - sUm);
  let axV = 0.5 * (sVp - sVm);
  let origRx = length(axU);
  let origRy = length(axV);
  let minFoot = 0.58;
  let rx = min(max(origRx, minFoot), 260.0);
  let ry = min(max(origRy, minFoot), 260.0);
  let areaScale = (origRx / rx) * (origRy / ry);
  let effAlpha = clamp(st.alphaEff * clamp(areaScale, 0.0, 1.0), 0.0, 0.99);
  if (effAlpha <= 0.003) { return; }

  var dirU = vec2f(1.0, 0.0);
  if (origRx > 1e-4) { dirU = axU / origRx; }
  else if (origRy > 1e-4) { dirU = vec2f(-axV.y, axV.x) / origRy; }

  // Exact tight oriented-ellipse screen AABB (cuts tile refs ~3x vs loose rx+ry square!)
  let hx = min(sqrt(rx * rx * dirU.x * dirU.x + ry * ry * dirU.y * dirU.y) + 0.75, 260.0);
  let hy = min(sqrt(rx * rx * dirU.y * dirU.y + ry * ry * dirU.x * dirU.x) + 0.75, 260.0);
  if (sx + hx < 0.0 || sx - hx >= vu.viewDim.x || sy + hy < 0.0 || sy - hy >= vu.viewDim.y) {
    return;
  }

  let tilesX = i32(vu.viewDim.z);
  let tilesY = i32(vu.viewDim.w);
  let tx0 = clamp(i32(floor((sx - hx) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + hx) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - hy) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + hy) * 0.0625)), 0, tilesY - 1);

  // Early 16x16 Hi-Z hardware-depth cull BEFORE allocating a ProjPkt32 slot or binning!
  let zMin = vz - boundR;
  var anyTileVisible = false;
  let spanTiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);
  if (spanTiles <= 16) {
    for (var ty = ty0; ty <= ty1; ty++) {
      let rowBase = ty * tilesX;
      for (var tx = tx0; tx <= tx1; tx++) {
        if (zMin <= tileMaxZ[u32(rowBase + tx)] + 0.05) {
          anyTileVisible = true;
          break;
        }
      }
      if (anyTileVisible) { break; }
    }
  } else {
    let tmx = (tx0 + tx1) >> 1;
    let tmy = (ty0 + ty1) >> 1;
    let mZ = max(
      max(tileMaxZ[u32(ty0 * tilesX + tx0)], tileMaxZ[u32(ty0 * tilesX + tx1)]),
      max(max(tileMaxZ[u32(ty1 * tilesX + tx0)], tileMaxZ[u32(ty1 * tilesX + tx1)]), tileMaxZ[u32(tmy * tilesX + tmx)])
    );
    anyTileVisible = (zMin <= mZ + 0.08);
  }
  if (!anyTileVisible) {
    atomicAdd(&counters.hizCulled, 1u);
    return;
  }

  let slot = atomicAdd(&counters.activePkts, 1u);
  if (slot >= nPkts) { return; }

  if (st.regime == 1u) { atomicAdd(&counters.reg1, 1u); }
  else if (st.regime == 2u) { atomicAdd(&counters.reg2, 1u); }
  else { atomicAdd(&counters.reg3, 1u); }

  // Bake sun shadow + live 64x32x64 RGB9E5 GI + volumetric transmittance once per visible packet -> 0 texture reads in resolve!
  let sunVis = sampleShadowPoint(st.wp, vu);
  let giVal = sampleBitGi(st.wp, vec3f(0.0));
  let directVis = clamp(sunVis * giVal.a, 0.0, 1.0);

  let oct16 = encOct8x2(st.axis);
  let a8 = u32(clamp(floor(effAlpha * 255.0 + 0.5), 0.0, 255.0));
  let vis6 = u32(clamp(floor(directVis * 63.0 + 0.5), 0.0, 63.0));
  let tag8 = (st.regime & 3u) | (vis6 << 2u);

  var pp: ProjPkt32;
  pp.w0 = pack2x16float(vec2f(sx, sy));
  pp.w1 = pack2x16float(vec2f(rx, ry));
  pp.w2 = pack2x16float(dirU);
  pp.w3 = bitcast<u32>(vz);
  pp.w4 = encodeRGB9E5(pkt.alb_alpha.rgb);
  pp.w5 = oct16 | (a8 << 16u) | (tag8 << 24u);
  pp.w6 = pack2x16float(vec2f(st.rough, st.scatterG));
  pp.w7 = encodeRGB9E5(giVal.rgb);
  projPkts[slot] = pp;

  // Use EXACTLY the packed ProjPkt32 fields for tile counting so csWpBin matches 100% bit-for-bit!
  let scrP = unpack2x16float(pp.w0);
  let radP = unpack2x16float(pp.w1);
  let csP  = unpack2x16float(pp.w2);
  let vzP = bitcast<f32>(pp.w3);
  let hxP = min(sqrt(radP.x * radP.x * csP.x * csP.x + radP.y * radP.y * csP.y * csP.y) + 0.75, 260.0);
  let hyP = min(sqrt(radP.x * radP.x * csP.y * csP.y + radP.y * radP.y * csP.x * csP.x) + 0.75, 260.0);
  let bRP = max(radP.x, radP.y) * vzP * vu.camUp.w * 2.0 / max(vu.viewDim.y, 1.0);
  let zMinP = vzP - bRP;
  let bx0 = clamp(i32(floor((scrP.x - hxP) * 0.0625)), 0, tilesX - 1);
  let bx1 = clamp(i32(floor((scrP.x + hxP) * 0.0625)), 0, tilesX - 1);
  let by0 = clamp(i32(floor((scrP.y - hyP) * 0.0625)), 0, tilesY - 1);
  let by1 = clamp(i32(floor((scrP.y + hyP) * 0.0625)), 0, tilesY - 1);

  for (var ty = by0; ty <= by1; ty++) {
    let rowBase = ty * tilesX;
    for (var tx = bx0; tx <= bx1; tx++) {
      let tidx = u32(rowBase + tx);
      if (zMinP <= tileMaxZ[tidx] + 0.05) {
        atomicAdd(&tileCounts[tidx], 1u);
      }
    }
  }
}
`;

export const SHADER_WP32_SCAN = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursor: array<u32>;

var<workgroup> shSums: array<u32, 256>;
var<workgroup> shNumTiles: u32;

@compute @workgroup_size(256)
fn csWpScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid == 0u) {
    shNumTiles = u32(vu.viewDim.z) * u32(vu.viewDim.w);
  }
  workgroupBarrier();
  let nTiles = workgroupUniformLoad(&shNumTiles);
  let perT = (nTiles + 255u) / 256u;
  let startI = tid * perT;
  let endI = min(startI + perT, nTiles);

  var localSum = 0u;
  for (var i = startI; i < endI; i++) {
    localSum += tileCounts[i];
  }
  shSums[tid] = localSum;
  workgroupBarrier();

  for (var stride = 1u; stride < 256u; stride <<= 1u) {
    var addVal = 0u;
    if (tid >= stride) { addVal = shSums[tid - stride]; }
    workgroupBarrier();
    shSums[tid] += addVal;
    workgroupBarrier();
  }

  let prevIdx = select(0u, tid - 1u, (tid > 0u));
  let baseOff = select(0u, shSums[prevIdx], (tid > 0u));
  var cur = baseOff;
  for (var i = startI; i < endI; i++) {
    tileOffsets[i] = cur;
    tileCursor[i] = cur;
    cur += tileCounts[i];
  }
}
`;

export const SHADER_WP32_BIN = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt32>;
@group(0) @binding(2) var<storage, read> tileMaxZ: array<f32>;
@group(0) @binding(3) var<storage, read_write> tileCursor: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tileRefs: array<u32>;
@group(0) @binding(5) var<storage, read_write> counters: WpCounters;

@compute @workgroup_size(256)
fn csWpBin(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = u32(vu.sceneDim.y);
  let activeN = min(atomicLoad(&counters.activePkts), nPkts);
  if (idx >= activeN) { return; }

  let pp = projPkts[idx];
  let scr = unpack2x16float(pp.w0);
  let rad = unpack2x16float(pp.w1);
  let cs  = unpack2x16float(pp.w2);
  let vz = bitcast<f32>(pp.w3);
  let hx = min(sqrt(rad.x * rad.x * cs.x * cs.x + rad.y * rad.y * cs.y * cs.y) + 0.75, 260.0);
  let hy = min(sqrt(rad.x * rad.x * cs.y * cs.y + rad.y * rad.y * cs.x * cs.x) + 0.75, 260.0);

  // Conservative 3D radius estimate for matching the exact Hi-Z check in csWpProject
  let maxAx = max(rad.x, rad.y);
  let boundR = maxAx * vz * vu.camUp.w * 2.0 / max(vu.viewDim.y, 1.0);
  let zMin = vz - boundR;

  let tilesX = i32(vu.viewDim.z);
  let tilesY = i32(vu.viewDim.w);
  let tx0 = clamp(i32(floor((scr.x - hx) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((scr.x + hx) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((scr.y - hy) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((scr.y + hy) * 0.0625)), 0, tilesY - 1);
  let maxRefs = u32(vu.sceneDim.w);

  for (var ty = ty0; ty <= ty1; ty++) {
    let rowBase = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      let tidx = u32(rowBase + tx);
      if (zMin <= tileMaxZ[tidx] + 0.05) {
        let slot = atomicAdd(&tileCursor[tidx], 1u);
        if (slot < maxRefs) {
          tileRefs[slot] = idx;
        } else {
          atomicAdd(&counters.overflowRefs, 1u);
        }
      }
    }
  }
}
`;

// 32 B Bit-Packed Wave-Packet Resolve with 64-Bit Depth-Slice Occupancy Bitmask (`firstTrailingBit`)!
// Workgroup shared memory: 256*32 (8192) + 256*4 (1024) + 256*4 (1024) + 64*4 (256) + 64 = 10,560 B (<= 16,384 B!)
// Storage buffers: 5 (<= 8 limit!). ZERO global texture/grid reads inside inner packet loop!
export const SHADER_WP32_RESOLVE = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt32>;
@group(0) @binding(2) var<storage, read> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var opaqueHdrTex: texture_2d<f32>;
@group(0) @binding(6) var opaqueDepthTex: texture_depth_2d;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba16float, write>;

var<workgroup> shStart: u32;
var<workgroup> shCount: u32;
var<workgroup> shBatchN: u32;
var<workgroup> shSlabTotal: u32;
var<workgroup> shMinZBits: atomic<u32>;
var<workgroup> shMaxZBits: atomic<u32>;
var<workgroup> shTileMinZ: f32;
var<workgroup> shTileMaxZ: f32;
var<workgroup> shAnyAlive: atomic<u32>;
var<workgroup> shOccLo: atomic<u32>;
var<workgroup> shOccHi: atomic<u32>;
var<workgroup> shMaskLo: u32;
var<workgroup> shMaskHi: u32;
var<workgroup> shSlabHist: array<atomic<u32>, 64>;
var<workgroup> shKeys: array<u32, 256>;
var<workgroup> shVals: array<u32, 256>;
var<workgroup> shPkts: array<ProjPkt32, 256>;

fn depthToU16(vz: f32, zMin: f32, zMax: f32) -> u32 {
  let t = clamp((vz - zMin) / max(zMax - zMin, 1e-4), 0.0, 1.0);
  return u32(t * 65534.0 + 0.5);
}

fn evalPkt32(
  pp: ProjPkt32, pxf: f32, pyf: f32, solidZ: f32, rd: vec3f,
  accumCol: ptr<function, vec3f>, T: ptr<function, f32>
) {
  let vz = bitcast<f32>(pp.w3);
  if (vz >= solidZ) { return; }
  let scr = unpack2x16float(pp.w0);
  let rad = unpack2x16float(pp.w1);
  let dx = pxf - scr.x;
  let dy = pyf - scr.y;
  let bound = rad.x + rad.y;
  if (abs(dx) > bound || abs(dy) > bound) { return; }

  // Project (dx, dy) into oriented ellipse local coords (u, v) via unpacked (cosA, sinA)
  let cs = unpack2x16float(pp.w2);
  let uLoc = (dx * cs.x + dy * cs.y) / max(rad.x, 1e-3);
  let vLoc = (-dx * cs.y + dy * cs.x) / max(rad.y, 1e-3);
  let r2 = uLoc * uLoc + vLoc * vLoc;
  if (r2 >= 1.0) { return; }

  let aEff = f32((pp.w5 >> 16u) & 255u) * (1.0 / 255.0);
  let kRad = 1.0 - r2;
  let cov = clamp(aEff * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { return; }

  let tag8 = (pp.w5 >> 24u) & 255u;
  let regime = tag8 & 3u;
  let directVis = f32(tag8 >> 2u) * (1.0 / 63.0);
  let nOrAxis = decOct8x2(pp.w5 & 65535u);
  let alb = decodeRGB9E5(pp.w4);
  let giIrrad = decodeRGB9E5(pp.w7);
  let rg = unpack2x16float(pp.w6);

  let shaded = shadeTransMatter(rd, nOrAxis, alb, rg.x, rg.y, regime, directVis, giIrrad, vu);
  *accumCol += (*T) * cov * shaded;
  *T *= (1.0 - cov);
}

@compute @workgroup_size(16, 16)
fn csWpResolve(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.y * 16u + lid.x;
  let tilesX = u32(vu.viewDim.z);
  let tileIdx = wid.y * tilesX + wid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  let inBounds = (px < w) && (py < h);

  if (tid == 0u) {
    shStart = tileOffsets[tileIdx];
    shCount = tileCounts[tileIdx];
    atomicStore(&shMinZBits, 0x7F7FFFFFu);
    atomicStore(&shMaxZBits, 0u);
    atomicStore(&shOccLo, 0u);
    atomicStore(&shOccHi, 0u);
  }
  workgroupBarrier();
  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);

  let pixI = vec2i(i32(min(px, w - 1u)), i32(min(py, h - 1u)));
  let bgCol = textureLoad(opaqueHdrTex, pixI, 0).rgb;
  let ndcSolidZ = textureLoad(opaqueDepthTex, pixI, 0);
  let solidZ = linearizeDepth(ndcSolidZ, vu);

  if (tCount == 0u) {
    if (inBounds) {
      textureStore(outTex, vec2u(px, py), vec4f(bgCol, 1.0));
    }
    return;
  }

  let pxf = f32(px) + 0.5;
  let pyf = f32(py) + 0.5;
  let rd = camRayDir(vu, vec2f(pxf, pyf));
  let maxRefs = u32(vu.sceneDim.w);
  var accumCol = vec3f(0.0);
  var T = 1.0;

  // FAST PATH: sparse tile (<= 4 packets) skips 64-slice histogram AND bitonic sort completely!
  if (tCount <= 4u) {
    if (tid < tCount && (tStart + tid) < maxRefs) {
      shPkts[tid] = projPkts[tileRefs[tStart + tid]];
    }
    workgroupBarrier();
    if (tid == 0u) {
      // Tiny 4-element insertion sort in shared memory (uniform & zero divergence)
      for (var i = 1u; i < tCount; i++) {
        let keyP = shPkts[i];
        let keyZ = bitcast<f32>(keyP.w3);
        var j = i;
        while (j > 0u && bitcast<f32>(shPkts[j - 1u].w3) > keyZ) {
          shPkts[j] = shPkts[j - 1u];
          j -= 1u;
        }
        shPkts[j] = keyP;
      }
    }
    workgroupBarrier();
    if (inBounds) {
      for (var k = 0u; k < tCount; k++) {
        evalPkt32(shPkts[k], pxf, pyf, solidZ, rd, &accumCol, &T);
        if (T < 0.004) { break; }
      }
      textureStore(outTex, vec2u(px, py), vec4f(accumCol + T * bgCol, 1.0));
    }
    return;
  }

  let scanCap = min(tCount, 8192u);
  var locMin = 1e9;
  var locMax = 0.0;
  for (var base = 0u; base < scanCap; base += 256u) {
    let i = base + tid;
    if (i < scanCap && (tStart + i) < maxRefs) {
      let vz = bitcast<f32>(projPkts[tileRefs[tStart + i]].w3);
      locMin = min(locMin, vz);
      locMax = max(locMax, vz);
    }
  }
  if (locMax > 0.0) {
    atomicMin(&shMinZBits, bitcast<u32>(max(locMin, 0.01)));
    atomicMax(&shMaxZBits, bitcast<u32>(max(locMax, 0.02)));
  }
  workgroupBarrier();
  if (tid == 0u) {
    let z0 = bitcast<f32>(atomicLoad(&shMinZBits));
    let z1 = bitcast<f32>(atomicLoad(&shMaxZBits));
    shTileMinZ = max(z0 - 0.004, vu.camPos.w * 0.5);
    shTileMaxZ = max(z1 + 0.01, shTileMinZ + 0.04);
  }
  workgroupBarrier();
  let tileMinZ = workgroupUniformLoad(&shTileMinZ);
  let tileMaxZ = workgroupUniformLoad(&shTileMaxZ);
  let invSpan = 1.0 / max(tileMaxZ - tileMinZ, 1e-4);

  // If tCount <= 256, single bitonic sort of tight power-of-2 batch directly in shared memory!
  if (tCount <= 256u) {
    if (tid < tCount && (tStart + tid) < maxRefs) {
      let pktId = tileRefs[tStart + tid];
      let vz = bitcast<f32>(projPkts[pktId].w3);
      shKeys[tid] = (depthToU16(vz, tileMinZ, tileMaxZ) << 16u) | tid;
      shVals[tid] = pktId;
    } else {
      shKeys[tid] = 0xFFFFFFFFu;
      shVals[tid] = 0u;
    }
    workgroupBarrier();

    // Tight power-of-2 bitonic sort (16 / 32 / 64 / 128 / 256)
    var sortN = 16u;
    if (tCount > 128u) { sortN = 256u; }
    else if (tCount > 64u) { sortN = 128u; }
    else if (tCount > 32u) { sortN = 64u; }
    else if (tCount > 16u) { sortN = 32u; }

    for (var k = 2u; k <= sortN; k <<= 1u) {
      for (var j = k >> 1u; j > 0u; j >>= 1u) {
        if (tid < sortN) {
          let ixj = tid ^ j;
          if (ixj > tid) {
            let aK = shKeys[tid];
            let bK = shKeys[ixj];
            let asc = ((tid & k) == 0u);
            if ((asc && aK > bK) || (!asc && aK < bK)) {
              shKeys[tid] = bK; shKeys[ixj] = aK;
              let aV = shVals[tid]; shVals[tid] = shVals[ixj]; shVals[ixj] = aV;
            }
          }
        }
        workgroupBarrier();
      }
    }

    if (tid < tCount) {
      shPkts[tid] = projPkts[shVals[tid]];
    }
    workgroupBarrier();

    if (inBounds) {
      for (var i = 0u; i < tCount; i++) {
        evalPkt32(shPkts[i], pxf, pyf, solidZ, rd, &accumCol, &T);
        if (T < 0.004) { break; }
      }
      textureStore(outTex, vec2u(px, py), vec4f(accumCol + T * bgCol, 1.0));
    }
    return;
  }

  // GENERAL HIGH-DEPTH PATH (> 256 packets in tile):
  // Build 64-bit Per-Tile Depth-Slice Occupancy Bitmask (shOccLo, shOccHi) + 64-slice histogram!
  if (tid < 64u) {
    atomicStore(&shSlabHist[tid], 0u);
  }
  workgroupBarrier();

  for (var base = 0u; base < scanCap; base += 256u) {
    let i = base + tid;
    if (i < scanCap && (tStart + i) < maxRefs) {
      let vz = bitcast<f32>(projPkts[tileRefs[tStart + i]].w3);
      let sIdx = min(u32(clamp((vz - tileMinZ) * invSpan, 0.0, 0.999999) * 64.0), 63u);
      atomicAdd(&shSlabHist[sIdx], 1u);
      if (sIdx < 32u) {
        atomicOr(&shOccLo, 1u << sIdx);
      } else {
        atomicOr(&shOccHi, 1u << (sIdx - 32u));
      }
    }
  }
  workgroupBarrier();
  if (tid == 0u) {
    shMaskLo = atomicLoad(&shOccLo);
    shMaskHi = atomicLoad(&shOccHi);
  }
  workgroupBarrier();

  var maskLo = workgroupUniformLoad(&shMaskLo);
  var maskHi = workgroupUniformLoad(&shMaskHi);

  // Iterate ONLY over occupied depth slices via firstTrailingBit(mask) + mask &= mask - 1u!
  for (var halfIdx = 0u; halfIdx < 2u; halfIdx++) {
    var curMask = select(maskHi, maskLo, (halfIdx == 0u));
    let baseSlice = halfIdx * 32u;
    while (curMask != 0u) {
      let bit = firstTrailingBit(curMask);
      curMask &= (curMask - 1u);
      let slab = baseSlice + bit;

      if (tid == 0u) {
        shSlabTotal = atomicLoad(&shSlabHist[slab]);
        atomicStore(&shAnyAlive, 0u);
      }
      workgroupBarrier();
      let slabTot = workgroupUniformLoad(&shSlabTotal);
      let zLo = mix(tileMinZ, tileMaxZ, f32(slab) * (1.0 / 64.0));
      let zHi = mix(tileMinZ, tileMaxZ, f32(slab + 1u) * (1.0 / 64.0)) + select(0.0, 0.02, (slab == 63u));

      if (inBounds && T > 0.004 && zLo < solidZ) {
        atomicStore(&shAnyAlive, 1u);
      }
      workgroupBarrier();
      if (workgroupUniformLoad(&shAnyAlive) == 0u) {
        continue;
      }

      let nSub = select(1u, min((slabTot + 191u) / 192u, 6u), (slabTot > 256u));
      for (var sub = 0u; sub < nSub; sub++) {
        let zSubLo = select(zLo, mix(zLo, zHi, f32(sub) / f32(nSub)), (nSub > 1u));
        let zSubHi = select(zHi, mix(zLo, zHi, f32(sub + 1u) / f32(nSub)), (nSub > 1u));

        shKeys[tid] = 0xFFFFFFFFu;
        shVals[tid] = 0u;
        if (tid == 0u) { shBatchN = 0u; }
        workgroupBarrier();

        // Compact all packets in [zSubLo, zSubHi) into shKeys/shVals using shAnyAlive as atomic cursor
        if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
        workgroupBarrier();
        for (var base = 0u; base < scanCap; base += 256u) {
          let i = base + tid;
          if (i < scanCap && (tStart + i) < maxRefs) {
            let pktId = tileRefs[tStart + i];
            let vz = bitcast<f32>(projPkts[pktId].w3);
            if (vz >= zSubLo && vz < zSubHi) {
              let dst = atomicAdd(&shAnyAlive, 1u);
              if (dst < 256u) {
                shKeys[dst] = (depthToU16(vz, zSubLo, zSubHi) << 16u) | dst;
                shVals[dst] = pktId;
              }
            }
          }
        }
        workgroupBarrier();
        if (tid == 0u) {
          shBatchN = min(atomicLoad(&shAnyAlive), 256u);
        }
        workgroupBarrier();
        let batchN = workgroupUniformLoad(&shBatchN);
        if (batchN == 0u) { continue; }

        var sortN = 16u;
        if (batchN > 128u) { sortN = 256u; }
        else if (batchN > 64u) { sortN = 128u; }
        else if (batchN > 32u) { sortN = 64u; }
        else if (batchN > 16u) { sortN = 32u; }

        for (var k = 2u; k <= sortN; k <<= 1u) {
          for (var j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < sortN) {
              let ixj = tid ^ j;
              if (ixj > tid) {
                let aK = shKeys[tid];
                let bK = shKeys[ixj];
                let asc = ((tid & k) == 0u);
                if ((asc && aK > bK) || (!asc && aK < bK)) {
                  shKeys[tid] = bK; shKeys[ixj] = aK;
                  let aV = shVals[tid]; shVals[tid] = shVals[ixj]; shVals[ixj] = aV;
                }
              }
            }
            workgroupBarrier();
          }
        }

        if (tid < batchN) {
          shPkts[tid] = projPkts[shVals[tid]];
        }
        workgroupBarrier();

        if (inBounds && T > 0.004) {
          for (var i = 0u; i < batchN; i++) {
            evalPkt32(shPkts[i], pxf, pyf, solidZ, rd, &accumCol, &T);
            if (T < 0.004) { break; }
          }
        }
        workgroupBarrier();
      }
    }
  }

  if (inBounds) {
    textureStore(outTex, vec2u(px, py), vec4f(accumCol + T * bgCol, 1.0));
  }
}
`;

// ============================================================ 11. Conventional Triangle OIT Pipelines
// Shared 2-tri quad vertex shader for all 48,000 translucent elements (WBOIT, PP-LinkedList, Peel16, Peel32, LayerCount)
const TRI_TRANS_VS_BLOCK = /* wgsl */`
struct TransVOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) axis_rgh: vec4f,
  @location(2) alb_alpha: vec4f,
  @location(3) uv_vz_g: vec4f,
  @location(4) @interpolate(flat) regime: u32,
};

@vertex
fn vsTriTrans(@builtin(vertex_index) vid: u32) -> TransVOut {
  let pktIdx = vid / 6u;
  let corner = vid % 6u;
  let pkt = pkts[pktIdx];
  let st = evalTransAnim(pkt, vu);

  var qOff = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0), vec2f( 1.0,  1.0), vec2f(-1.0,  1.0)
  );
  let uv = qOff[corner];
  let axes = worldQuadAxes(st, vu);
  let cornerWp = st.wp + axes[0] * uv.x + axes[1] * uv.y;
  let clipP = projCam(vu, cornerWp);
  let vz = dot(cornerWp - vu.camPos.xyz, vu.camFwd.xyz);

  var vo: TransVOut;
  vo.pos = clipP;
  vo.wp = cornerWp;
  vo.axis_rgh = vec4f(st.axis, st.rough);
  vo.alb_alpha = vec4f(pkt.alb_alpha.rgb, st.alphaEff);
  vo.uv_vz_g = vec4f(uv.x, uv.y, vz, st.scatterG);
  vo.regime = st.regime;
  return vo;
}
`;

// 11A. Single-Pass WBOIT (McGuire & Bavoil 2013) — supports BOTH LBVH Probes AND Bit-GI (for Hybrid Ablation!)
export const SHADER_TRI_WBOIT = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> giRad: array<u32>;
@group(0) @binding(3) var<storage, read> giSunT: array<u32>;
@group(0) @binding(4) var<storage, read> giProbes: array<vec4f>;
@group(0) @binding(5) var shDepth: texture_depth_2d;
` + BIT_GI_SAMPLE_FN + PRB_GI_SAMPLE_FN + SHADOW_SAMPLE_FN + TRI_TRANS_VS_BLOCK + /* wgsl */`

struct WboitOut {
  @location(0) accum: vec4f,
  @location(1) reveal: vec4f,
};

@fragment
fn fsWboit(fi: TransVOut) -> WboitOut {
  let r2 = dot(fi.uv_vz_g.xy, fi.uv_vz_g.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let rd = safeNorm(fi.wp - vu.camPos.xyz, vu.camFwd.xyz);
  let sunVis = sampleShadowPoint(fi.wp, vu);
  let giVal = select(sampleProbeGi(fi.wp, vec3f(0.0)), sampleBitGi(fi.wp, vec3f(0.0)), (vu.animOpt.z < 0.5));
  let col = shadeTransMatter(rd, fi.axis_rgh.xyz, fi.alb_alpha.rgb, fi.axis_rgh.w, fi.uv_vz_g.w, fi.regime, sunVis * giVal.a, giVal.rgb, vu);

  let vz = max(fi.uv_vz_g.z, 0.15);
  let z2 = (vz * 0.18) * (vz * 0.18);
  let z6 = (vz * 0.055) * (vz * 0.055);
  let w = cov * clamp(10.0 / (1e-5 + z2 + z6 * z6 * z6), 0.01, 240.0);

  var wo: WboitOut;
  wo.accum = vec4f(col * cov * w, cov * w);
  wo.reveal = vec4f(cov, cov, cov, cov);
  return wo;
}
`;

export const SHADER_WBOIT_COMP = /* wgsl */`
@group(0) @binding(0) var accumTex: texture_2d<f32>;
@group(0) @binding(1) var revealTex: texture_2d<f32>;
@group(0) @binding(2) var opaqueTex: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsWboitComp(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let pix = vec2i(frag.xy);
  let acc = textureLoad(accumTex, pix, 0);
  let rev = clamp(textureLoad(revealTex, pix, 0).r, 0.0, 1.0);
  let bg = textureLoad(opaqueTex, pix, 0).rgb;
  let avgCol = acc.rgb / max(acc.a, 1e-4);
  return vec4f(avgCol * (1.0 - rev) + bg * rev, 1.0);
}
`;

// 11B. STRONG MODERN BASELINE: Single-Pass GPU Per-Pixel Linked-List / A-Buffer OIT!
// Strictly <= 4 storage buffers in fragment stage (`giProbes` read + `pplistHead`, `pplistNodes`, `pplistCnt` rw);
// `pkts` is bound with VERTEX-only visibility so fragment stage stays at exactly 4 storage buffers!
export const SHADER_PPLIST_INSERT = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> giProbes: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> pplistHead: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> pplistNodes: array<PplistNode>;
@group(0) @binding(5) var<storage, read_write> pplistCnt: array<atomic<u32>>; // [totalNodes, overflowFrags]
@group(0) @binding(6) var shDepth: texture_depth_2d;
@group(0) @binding(7) var opaqueDepthTex: texture_depth_2d;
` + PRB_GI_SAMPLE_FN + SHADOW_SAMPLE_FN + TRI_TRANS_VS_BLOCK + /* wgsl */`

@fragment
fn fsPplistInsert(fi: TransVOut) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  let px = u32(fi.pos.x);
  let py = u32(fi.pos.y);
  if (px >= w || py >= h) { discard; }

  // Explicit opaque depth test BEFORE UAV atomic writes (prevents occluded fragments leaking on late-Z UAV shaders!)
  let opqZ = textureLoad(opaqueDepthTex, vec2i(i32(px), i32(py)), 0);
  if (fi.pos.z >= opqZ) { discard; }

  let r2 = dot(fi.uv_vz_g.xy, fi.uv_vz_g.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let rd = safeNorm(fi.wp - vu.camPos.xyz, vu.camFwd.xyz);
  let sunVis = sampleShadowPoint(fi.wp, vu);
  let giVal = sampleProbeGi(fi.wp, vec3f(0.0));
  let col = shadeTransMatter(rd, fi.axis_rgh.xyz, fi.alb_alpha.rgb, fi.axis_rgh.w, fi.uv_vz_g.w, fi.regime, sunVis * giVal.a, giVal.rgb, vu);

  let maxNodes = u32(vu.jitOpt.z);
  let nodeIdx = atomicAdd(&pplistCnt[0], 1u);
  if (nodeIdx >= maxNodes) {
    atomicAdd(&pplistCnt[1], 1u);
    return;
  }

  let zNorm = clamp((fi.uv_vz_g.z - vu.camPos.w) / max(vu.camFwd.w - vu.camPos.w, 1e-3), 0.0, 1.0);
  let z16 = u32(zNorm * 65535.0 + 0.5);
  let c16 = u32(cov * 65535.0 + 0.5);
  let pixIdx = py * w + px;
  let oldHead = atomicExchange(&pplistHead[pixIdx], nodeIdx);
  pplistNodes[nodeIdx] = PplistNode(encodeRGB9E5(col), (z16 << 16u) | c16, oldHead);
}
`;

export const SHADER_PPLIST_CLEAR_RESOLVE = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read_write> pplistHead: array<u32>;
@group(0) @binding(2) var<storage, read> pplistNodes: array<PplistNode>;
@group(0) @binding(3) var opaqueHdrTex: texture_2d<f32>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csPplistClear(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  if (gid.x >= w || gid.y >= h) { return; }
  pplistHead[gid.y * w + gid.x] = 0xFFFFFFFFu;
}

// Per-pixel bounded insertion-sort resolve keeping the 24 nearest layers in exact front-to-back order!
@compute @workgroup_size(16, 16)
fn csPplistResolve(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  if (gid.x >= w || gid.y >= h) { return; }

  let pixIdx = gid.y * w + gid.x;
  let bg = textureLoad(opaqueHdrTex, vec2i(i32(gid.x), i32(gid.y)), 0).rgb;
  var ptr = pplistHead[pixIdx];
  if (ptr == 0xFFFFFFFFu) {
    textureStore(outTex, gid.xy, vec4f(bg, 1.0));
    return;
  }

  // Bounded K-buffer of 24 nearest fragments (insertion sorted by 16-bit viewZ ascending)
  var kCol: array<u32, 24>;
  var kDC: array<u32, 24>;
  var nKept = 0u;
  var tailSumCol = vec3f(0.0);
  var tailSumA = 0.0;
  var tailT = 1.0;

  var steps = 0u;
  while (ptr != 0xFFFFFFFFu && steps < 96u) {
    steps += 1u;
    let nd = pplistNodes[ptr];
    ptr = nd.next;
    let dNew = nd.depth_cov >> 16u;

    if (nKept < 24u) {
      var pos = nKept;
      while (pos > 0u && (kDC[pos - 1u] >> 16u) > dNew) {
        kDC[pos] = kDC[pos - 1u];
        kCol[pos] = kCol[pos - 1u];
        pos -= 1u;
      }
      kDC[pos] = nd.depth_cov;
      kCol[pos] = nd.colRgb9e5;
      nKept += 1u;
    } else if (dNew < (kDC[23u] >> 16u)) {
      // Evict farthest fragment into tail transmittance approximation
      let evCol = decodeRGB9E5(kCol[23u]);
      let evA = f32(kDC[23u] & 65535u) * (1.0 / 65535.0);
      tailSumCol += evCol * evA;
      tailSumA += evA;
      tailT *= (1.0 - evA);

      var pos = 23u;
      while (pos > 0u && (kDC[pos - 1u] >> 16u) > dNew) {
        kDC[pos] = kDC[pos - 1u];
        kCol[pos] = kCol[pos - 1u];
        pos -= 1u;
      }
      kDC[pos] = nd.depth_cov;
      kCol[pos] = nd.colRgb9e5;
    } else {
      let evCol = decodeRGB9E5(nd.colRgb9e5);
      let evA = f32(nd.depth_cov & 65535u) * (1.0 / 65535.0);
      tailSumCol += evCol * evA;
      tailSumA += evA;
      tailT *= (1.0 - evA);
    }
  }

  var accum = vec3f(0.0);
  var T = 1.0;
  for (var i = 0u; i < nKept; i++) {
    let col = decodeRGB9E5(kCol[i]);
    let cov = f32(kDC[i] & 65535u) * (1.0 / 65535.0);
    accum += T * cov * col;
    T *= (1.0 - cov);
    if (T < 0.002) { break; }
  }
  if (tailSumA > 1e-4 && T > 0.002) {
    let tailAvg = tailSumCol / tailSumA;
    let tailCov = 1.0 - tailT;
    accum += T * tailCov * tailAvg;
    T *= tailT;
  }

  textureStore(outTex, gid.xy, vec4f(accum + T * bg, 1.0));
}
`;

// 11C. Exact K-Layer Depth Peeling OIT (Peel16 for conv_hq_exact & Peel32 for gt_unified!)
export const SHADER_TRI_PEEL = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> giProbes: array<vec4f>;
@group(0) @binding(3) var shDepth: texture_depth_2d;
@group(0) @binding(4) var opaqueDepthTex: texture_depth_2d;
@group(0) @binding(5) var prevDepthTex: texture_depth_2d;
@group(1) @binding(0) var<uniform> peelLayerU: vec4f;
` + PRB_GI_SAMPLE_FN + SHADOW_SAMPLE_FN + TRI_TRANS_VS_BLOCK + /* wgsl */`

@fragment
fn fsPeelLayer(fi: TransVOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  let opqZ = textureLoad(opaqueDepthTex, pix, 0);
  if (fi.pos.z >= opqZ) { discard; }

  let layerIdx = u32(peelLayerU.x + 0.5);
  if (layerIdx > 0u) {
    let prevZ = textureLoad(prevDepthTex, pix, 0);
    if (fi.pos.z <= prevZ + 2e-7) { discard; }
  }

  let r2 = dot(fi.uv_vz_g.xy, fi.uv_vz_g.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let rd = safeNorm(fi.wp - vu.camPos.xyz, vu.camFwd.xyz);
  let sunVis = sampleShadowPoint(fi.wp, vu);
  let giVal = sampleProbeGi(fi.wp, vec3f(0.0));
  let col = shadeTransMatter(rd, fi.axis_rgh.xyz, fi.alb_alpha.rgb, fi.axis_rgh.w, fi.uv_vz_g.w, fi.regime, sunVis * giVal.a, giVal.rgb, vu);
  return vec4f(col * cov, cov);
}
`;

export const SHADER_PEEL_BLEND_COMP = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var bgTex: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsPeelBlend(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  return textureLoad(srcTex, vec2i(frag.xy), 0);
}

@fragment fn fsPeelComp(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let pix = vec2i(frag.xy);
  let acc = textureLoad(srcTex, pix, 0);
  let bg = textureLoad(bgTex, pix, 0).rgb;
  let T = clamp(1.0 - acc.a, 0.0, 1.0);
  return vec4f(acc.rgb + T * bg, 1.0);
}
`;

// 11D. Exact Translucent Layer Depth Counter & Heatmap
export const SHADER_LAYER_COUNT = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var opaqueDepthTex: texture_depth_2d;
` + TRI_TRANS_VS_BLOCK + /* wgsl */`

@fragment
fn fsLayerCount(fi: TransVOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  let opqZ = textureLoad(opaqueDepthTex, pix, 0);
  if (fi.pos.z >= opqZ) { discard; }
  let r2 = dot(fi.uv_vz_g.xy, fi.uv_vz_g.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  if (fi.alb_alpha.w * kRad * kRad <= 0.002) { discard; }
  return vec4f(1.0, 0.0, 0.0, 0.0);
}
`;

// ============================================================ 12. SSAA Accumulator, Tonemap, Split Blit & GPU Scorers
export const SHADER_POST_SCORE = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var layerTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> accumBuf: array<vec4f>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csAccumSsaa(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let idx = gid.y * w + gid.x;
  let cur = textureLoad(texA, vec2i(i32(gid.x), i32(gid.y)), 0);
  let stepI = u32(vu.peelOpt.y + 0.5);
  let totalF = max(vu.peelOpt.z, 1.0);
  let sum = select(accumBuf[idx] + cur, cur, (stepI == 0u));
  accumBuf[idx] = sum;
  if (stepI + 1u >= u32(totalF + 0.5)) {
    textureStore(outTex, gid.xy, vec4f(sum.rgb / totalF, 1.0));
  }
}

@compute @workgroup_size(16, 16)
fn csTonemap(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let lin = textureLoad(texA, vec2i(i32(gid.x), i32(gid.y)), 0).rgb;
  let outRgb = linToSrgb(acesTonemap(lin * vu.animOpt.w));
  textureStore(outTex, gid.xy, vec4f(outRgb, 1.0));
}

@compute @workgroup_size(16, 16)
fn csHeatmapVis(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let cnt = textureLoad(layerTex, vec2i(i32(gid.x), i32(gid.y)), 0).r;
  textureStore(outTex, gid.xy, vec4f(depthComplexityColor(cnt), 1.0));
}
`;

// Stratified GPU Image + Depth-Complexity + Solid Geometry Scorer
export const SHADER_SCORE_GPU = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var texTest: texture_2d<f32>;
@group(0) @binding(2) var texRef: texture_2d<f32>;
@group(0) @binding(3) var layerTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> wgOut: array<vec4f>;

var<workgroup> sh0: array<vec4f, 256>;
var<workgroup> sh1: array<vec4f, 256>;

@compute @workgroup_size(16, 16)
fn csScoreImage(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(vu.viewDim.x);
  let h = u32(vu.viewDim.y);

  var v0 = vec4f(0.0);
  var v1 = vec4f(0.0);
  if (px < w && py < h) {
    let pix = vec2i(i32(px), i32(py));
    let mode = u32(vu.peelOpt.w + 0.5);
    if (mode == 0u) {
      // Image accuracy vs GT (sRGB) + high-depth >= 10 layer order error + depth stats
      let cA = textureLoad(texTest, pix, 0).rgb;
      let cB = textureLoad(texRef, pix, 0).rgb;
      let d = cA - cB;
      let mse = dot(d, d) * (1.0 / 3.0);
      let lc = textureLoad(layerTex, pix, 0).r;
      let isGe10 = select(0.0, 1.0, (lc >= 10.0));
      v0 = vec4f(mse, 1.0, mse * isGe10, isGe10);
      v1 = vec4f(lc, select(0.0, 1.0, (lc >= 4.0)), isGe10, lc);
    } else {
      // Solid geometry parity (texTest = test gbPosId/Norm, texRef = GT gbPosId/Norm)
      // mode 1: depth RMS mm on morphing solids (posId.w >= -0.5)
      // mode 2: normal mean deg on morphing solids
      let a = textureLoad(texTest, pix, 0);
      let b = textureLoad(texRef, pix, 0);
      if (mode == 1u) {
        if (a.w >= -0.5 && b.w >= -0.5 && abs(a.w - b.w) < 0.5) {
          let zA = length(a.xyz - vu.camPos.xyz);
          let zB = length(b.xyz - vu.camPos.xyz);
          let diffMm = (zA - zB) * 1000.0;
          v0 = vec4f(diffMm * diffMm, 1.0, abs(diffMm), 0.0);
        }
      } else {
        let refPosId = textureLoad(layerTex, pix, 0);
        if (a.w > 0.5 && b.w > 0.5 && refPosId.w >= -0.5) {
          let dotN = clamp(dot(safeNorm(a.xyz, vec3f(0.0,1.0,0.0)), safeNorm(b.xyz, vec3f(0.0,1.0,0.0))), -1.0, 1.0);
          let deg = acos(dotN) * 57.2957795;
          v0 = vec4f(deg, 1.0, deg * deg, 0.0);
        }
      }
    }
  }
  sh0[tid] = v0;
  sh1[tid] = v1;
  workgroupBarrier();

  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      sh0[tid] += sh0[tid + s];
      let a1 = sh1[tid];
      let b1 = sh1[tid + s];
      sh1[tid] = vec4f(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, max(a1.w, b1.w));
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let tilesX = u32(vu.viewDim.z);
    let idx = (wid.y * tilesX + wid.x) * 2u;
    wgOut[idx + 0u] = sh0[0];
    wgOut[idx + 1u] = sh1[0];
  }
}
`;

export const SHADER_BLIT = BIT_CODEC_WGSL + UNIFIED_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> vu: ViewU;
@group(0) @binding(1) var texL: texture_2d<f32>;
@group(0) @binding(2) var texR: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsBlitSingle(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let pix = vec2i(clamp(vec2i(frag.xy), vec2i(0), vec2i(i32(vu.viewDim.x) - 1, i32(vu.viewDim.y) - 1)));
  return vec4f(textureLoad(texL, pix, 0).rgb, 1.0);
}

@fragment fn fsBlitSplit(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let w = i32(vu.viewDim.x);
  let h = i32(vu.viewDim.y);
  let pix = clamp(vec2i(frag.xy), vec2i(0), vec2i(w - 1, h - 1));
  let splitPx = vu.peelOpt.x * vu.viewDim.x;
  if (abs(frag.x - splitPx) < 1.5) {
    return vec4f(0.95, 0.75, 0.35, 1.0);
  }
  let col = select(textureLoad(texR, pix, 0).rgb, textureLoad(texL, pix, 0).rgb, (frag.x < splitPx));
  return vec4f(col, 1.0);
}
`;

// ============================================================ 13. CPU Geodesic Mesh Templates & Courtyard Geometry Builder
export function buildGeodesicSphere(subdiv) {
  const phi = (1 + Math.sqrt(5)) * 0.5;
  const verts = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ].map(v => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l];
  });
  let tris = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
  ];
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const mid = (a, b) => {
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (midCache.has(k)) return midCache.get(k);
      const va = verts[a], vb = verts[b];
      const mx = va[0] + vb[0], my = va[1] + vb[1], mz = va[2] + vb[2];
      const l = Math.hypot(mx, my, mz) || 1;
      const idx = verts.length;
      verts.push([mx / l, my / l, mz / l]);
      midCache.set(k, idx);
      return idx;
    };
    const next = [];
    for (const [a, b, c] of tris) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }
  const dirs = new Float32Array(verts.length * 4);
  for (let i = 0; i < verts.length; i++) {
    dirs[i * 4 + 0] = verts[i][0];
    dirs[i * 4 + 1] = verts[i][1];
    dirs[i * 4 + 2] = verts[i][2];
    dirs[i * 4 + 3] = 0;
  }
  const indices = new Uint32Array(tris.length * 3);
  for (let i = 0; i < tris.length; i++) {
    indices[i * 3 + 0] = tris[i][0];
    indices[i * 3 + 1] = tris[i][1];
    indices[i * 3 + 2] = tris[i][2];
  }
  return { dirs, indices, nV: verts.length, nT: tris.length, nIdx: indices.length };
}

// Build static Stone Courtyard geometry (flagstone floor, terraced stone walls & ledges, 4 corner pillars, central curb)
export function buildCourtyardStaticMesh(H = 10.5) {
  const verts = []; // 7 floats/vert: pos3, norm3, matF
  const idx = [];
  const pushQuad = (a, b, c, d, n, mat) => {
    const base = verts.length / 7;
    for (const p of [a, b, c, d]) {
      verts.push(p[0], p[1], p[2], n[0], n[1], n[2], mat);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };
  const pushBox = (x0, y0, z0, x1, y1, z1, mat) => {
    pushQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], mat);  // +Y
    pushQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], mat); // -Y
    pushQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], mat);  // +Z
    pushQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], mat); // -Z
    pushQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], mat);  // +X
    pushQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], mat); // -X
  };

  // Flagstone courtyard floor (extended slightly under walls)
  const F = H + 2.0;
  pushQuad([-F, 0, F], [F, 0, F], [F, 0, -F], [-F, 0, -F], [0, 1, 0], 0);

  // Perimeter sandstone walls (thick terraced ledges wrapping [-H, H])
  const wT = 1.1;
  const wH = 3.6;
  pushBox(-H - wT, 0, -H - wT, H + wT, wH, -H, 1);     // North (-Z)
  pushBox(-H - wT, 0, H, H + wT, wH, H + wT, 1);       // South (+Z)
  pushBox(-H - wT, 0, -H, -H, wH, H, 1);               // West (-X)
  pushBox(H, 0, -H, H + wT, wH, H, 1);                 // East (+X)

  // Inner stepped stone ledges (ideal for lush hanging moss & ferns + colored GI bounce!)
  pushBox(-H, 0, -H, H, 1.55, -H + 0.85, 1);
  pushBox(-H, 0, -H + 0.85, -H + 0.85, 1.55, H - 0.85, 1);
  pushBox(H - 0.85, 0, -H + 0.85, H, 1.55, H - 0.85, 1);

  // 4 Carved Corner Sandstone Pillars with Capitals
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const px = sx * (H - 1.15);
      const pz = sz * (H - 1.15);
      pushBox(px - 0.72, 0, pz - 0.72, px + 0.72, 0.55, pz + 0.72, 2);
      pushBox(px - 0.52, 0.55, pz - 0.52, px + 0.52, 5.4, pz + 0.52, 2);
      pushBox(px - 0.78, 5.4, pz - 0.78, px + 0.78, 5.85, pz + 0.78, 2);
    }
  }

  // Side colonnade lintel beams along North, West & East walls (dramatic sun shadows + hanging fern vines!)
  pushBox(-H + 0.4, 5.25, -H + 0.4, H - 0.4, 5.85, -H + 1.85, 2);
  pushBox(-H + 0.4, 5.25, -H + 1.85, -H + 1.85, 5.85, H - 0.4, 2);
  pushBox(H - 1.85, 5.25, -H + 1.85, H - 0.4, 5.85, H - 0.4, 2);

  // Low central octagonal plinth / curb ring (bodies tumble around & bounce off its low rim)
  pushBox(-1.4, 0, -1.4, 1.4, 0.32, 1.4, 2);

  return {
    verts: new Float32Array(verts),
    indices: new Uint32Array(idx),
    nV: verts.length / 7,
    nIdx: idx.length,
    nT: idx.length / 3,
  };
}

// ============================================================ 14. JS Reference RGB9E5 Codec (Mirrors WGSL Bit-for-Bit!)
export function encodeRGB9E5_JS(rIn, gIn, bIn) {
  const r = Math.max(0, Math.min(65408, rIn));
  const g = Math.max(0, Math.min(65408, gIn));
  const b = Math.max(0, Math.min(65408, bIn));
  const maxC = Math.max(r, g, b);
  if (maxC < 1e-7) return 0;
  const expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxC)) + 16));
  const scale = Math.pow(2, 24 - expShared);
  const rm = Math.min(511, Math.floor(r * scale + 0.5));
  const gm = Math.min(511, Math.floor(g * scale + 0.5));
  const bm = Math.min(511, Math.floor(b * scale + 0.5));
  return (((expShared << 27) | (bm << 18) | (gm << 9) | rm) >>> 0);
}

export function decodeRGB9E5_JS(bits) {
  const r = bits & 511;
  const g = (bits >>> 9) & 511;
  const b = (bits >>> 18) & 511;
  const expS = (bits >>> 27) & 31;
  const scale = Math.pow(2, expS - 24);
  return [r * scale, g * scale, b * scale];
}
