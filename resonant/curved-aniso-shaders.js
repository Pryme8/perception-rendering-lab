// Shaders for resonant/curved-aniso.html — Bet 3: Curved Anisotropic Principal-Curvature Wave Packets
// (Principal-frame Weingarten B tensor + curvature-aligned ellipses) vs Flat Isotropic Wave Packets
// vs Tessellated Triangles (50k / 250k / 1M), all scored pixel-for-pixel against an Exact Analytical
// Ray-Traced Ground Truth on a Sunlit Curved Cathedral Rotunda & Organic 3-2 Torus Knot Sculpture.
//
// Principal-frame curvature formulation (exact by Euler's theorem / Weingarten map):
//   In the orthonormal principal frame (t1, t2, n) with |k1| <= |k2| and t2 = cross(n, t1):
//     u = dot(q, t1), v = dot(q, t2), dn = dot(q, n)
//     dc = dn - 0.5 * (k1 * u^2 + k2 * v^2)
//     n_curved = normalize(n - (k1 * u) * t1 - (k2 * v) * t2)
//   Only 2 floats (k1, k2) instead of a 6-float world B tensor, and u, v are already needed
//   for the anisotropic Gaussian footprint (u/st1)^2 + (v/st2)^2.

const COMMON_UNIFORMS = /* wgsl */`
struct CamU {
  pos_tanX: vec4f,     // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f,   // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,      // xyz: camUp, w: near
  fwd_far: vec4f,      // xyz: camFwd, w: far
  view: vec4f,         // x: w, y: h, z: tilesX, w: tilesY
  wave: vec4f,         // x: curvedOn (0/1), y: discMul, z: footMul, w: writeGeom (0/1)
  opt: vec4f,          // x: nPkts, y: maxTileRefs, z: nTori, w: nCols
  sunDir_int: vec4f,   // xyz: sunDir (toward sun), w: sunIntensity
  sunCol_bias: vec4f,  // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,     // xyz: ortho shadow center, w: orthoHalfExtent
  shRight: vec4f,      // xyz: shadow right axis, w: orthoDepthSpan
  shUp: vec4f,         // xyz: shadow up axis, w: shRes
  shFwd: vec4f,        // xyz: shadow forward (-sunDir), w: exposure
  vp0: vec4f,          // triangle VP column 0
  vp1: vec4f,          // triangle VP column 1
  vp2: vec4f,          // triangle VP column 2
  vp3: vec4f,          // triangle VP column 3
  shVp0: vec4f,        // shadow ortho VP column 0
  shVp1: vec4f,        // shadow ortho VP column 1
  shVp2: vec4f,        // shadow ortho VP column 2
  shVp3: vec4f,        // shadow ortho VP column 3
  knotP: vec4f,        // x: R0, y: R1, z: yScale, w: Y0
  knotP2: vec4f,       // x: rTube, y: bRad, z: shadowOn, w: splitX
};
`;

const COMMON_SHADING = /* wgsl */`
fn skyCol(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.62, 0.72, 0.86);
  let zenith  = vec3f(0.14, 0.34, 0.70);
  let ground  = vec3f(0.18, 0.15, 0.12);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.52)),
    mix(horizon, ground, clamp(-y * 4.5, 0.0, 1.0)),
    y < 0.0
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.90, 0.72) * (0.28 * pow(sd, 16.0) + 1.6 * pow(sd, 256.0));
  return sky;
}

fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linToSrgb(c: vec3f) -> vec3f {
  return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}

fn evalFloorPattern(wp: vec3f, baseCol: vec3f) -> vec3f {
  let r = length(wp.xz);
  let ang = atan2(wp.z, wp.x);
  let ringBand = smoothstep(0.025, 0.055, abs(fract(r * 0.55) - 0.5));
  let spokeBand = smoothstep(0.012, 0.028, abs(fract(ang * (8.0 / 6.2831853)) - 0.5) * max(r * 0.35, 0.35));
  let medallion = select(1.0, 0.76, (r > 1.35 && r < 1.52) || (r > 4.95 && r < 5.18));
  let vein = 0.95 + 0.05 * sin(wp.x * 2.1 + sin(wp.z * 1.7) * 1.4);
  let grout = mix(0.74, 1.0, min(ringBand, spokeBand));
  return baseCol * (grout * medallion * vein);
}

fn shadeSurface(
  wp: vec3f,
  nRaw: vec3f,
  rd: vec3f,
  baseAlb: vec3f,
  roughIn: f32,
  matId: u32,
  sunVis: f32,
  u: CamU
) -> vec3f {
  let n = normalize(nRaw);
  let vDir = -rd;
  let ndv = max(dot(n, vDir), 0.001);

  var alb = baseAlb;
  var rough = clamp(roughIn, 0.08, 0.95);
  var metallic = 0.04;
  if (matId == 1u) {
    alb = evalFloorPattern(wp, baseAlb);
    rough = 0.42;
    metallic = 0.05;
  } else if (matId == 2u) {
    metallic = 0.80;
    rough = 0.20;
  } else if (matId == 3u) {
    metallic = 0.52;
    rough = 0.24;
  } else if (matId == 4u) {
    metallic = 0.14;
    rough = 0.36;
  }

  let sunDir = u.sunDir_int.xyz;
  let sunRad = u.sunCol_bias.rgb * u.sunDir_int.w;
  let ndl = max(dot(n, sunDir), 0.0);

  let f0 = mix(vec3f(0.04), alb, metallic);
  let kd = (vec3f(1.0) - f0) * (1.0 - metallic);

  // GGX direct sun specular
  let hVec = normalize(sunDir + vDir);
  let ndh = max(dot(n, hVec), 0.0);
  let vdh = max(dot(vDir, hVec), 0.0);
  let alpha = rough * rough;
  let a2 = alpha * alpha;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * denom * denom, 1e-5);
  let kG = (rough + 1.0) * (rough + 1.0) * 0.125;
  let gV = ndv / (ndv * (1.0 - kG) + kG);
  let gL = ndl / (ndl * (1.0 - kG) + kG);
  let F = f0 + (vec3f(1.0) - f0) * pow(1.0 - vdh, 5.0);
  let specDirect = (D * gV * gL * F) / max(4.0 * ndv * ndl, 0.001);

  let direct = (kd * alb * 0.31830989 + specDirect) * sunRad * (ndl * sunVis);

  // Studio sky + warm rotunda bounce hemisphere ambient + analytical env reflection
  let skyHem = vec3f(0.40, 0.52, 0.72);
  let gndHem = vec3f(0.32, 0.24, 0.18);
  let hemiIrr = mix(gndHem, skyHem, n.y * 0.5 + 0.5);
  // Soft oculus spotlight boost in upper center
  let oculusBoost = 0.85 + 0.35 * exp(-dot(wp.xz, wp.xz) * 0.055) * clamp(n.y * 0.6 + 0.5, 0.2, 1.0);
  // Subtle height-based architectural grounding near floor
  let floorAo = 0.82 + 0.18 * smoothstep(0.0, 0.85, wp.y);
  let ambDiff = kd * alb * hemiIrr * (0.68 * oculusBoost * floorAo);

  // Analytical environment reflection for glossy sculpture & rings
  let rDir = reflect(rd, n);
  let envCol = mix(skyCol(rDir, sunDir), hemiIrr * 1.15, rough * 0.72);
  let fres = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  let ambSpec = envCol * fres * (0.65 * (1.0 - 0.55 * rough));

  // Cool architectural back-rim fill so grazing silhouettes read clearly
  let rimDir = normalize(vec3f(-sunDir.x, 0.35, -sunDir.z));
  let rimNdl = max(dot(n, rimDir), 0.0);
  let rimFill = alb * vec3f(0.24, 0.30, 0.42) * (0.32 * rimNdl) * (1.0 - metallic * 0.5);

  let lin = (direct + ambDiff + ambSpec + rimFill) * u.shFwd.w;
  return linToSrgb(acesTonemap(lin));
}

fn sampleShadowPCF(
  wp: vec3f,
  n: vec3f,
  u: CamU,
  shTex: texture_depth_2d,
  shSmp: sampler_comparison
) -> f32 {
  if (u.knotP2.z < 0.5) { return 1.0; }
  let ndl = max(dot(n, u.sunDir_int.xyz), 0.0);
  let biasOff = 0.012 + 0.018 * (1.0 - ndl);
  let rel = (wp + n * biasOff) - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.992 || abs(sy) > 0.992 || sz <= 0.001 || sz >= 0.999) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let dz = clamp(sz - u.sunCol_bias.w, 0.0, 1.0);
  let tx = 1.20 / u.shUp.w;
  var acc = textureSampleCompareLevel(shTex, shSmp, uv, dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( tx,  tx * 0.5), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-tx, -tx * 0.5), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f(-tx * 0.5,  tx), dz);
  acc += textureSampleCompareLevel(shTex, shSmp, uv + vec2f( tx * 0.5, -tx), dz);
  return acc * 0.2;
}
`;

const PKT_COMMON = COMMON_UNIFORMS + /* wgsl */`
struct Packet {
  p_st1: vec4f,   // xyz: world pos, w: major tangent sigma st1
  n_sn: vec4f,    // xyz: unit normal, w: normal thickness sn
  t1_st2: vec4f,  // xyz: unit principal dir t1 (|k1| <= |k2|), w: minor sigma st2
  k_ph_a: vec4f,  // x: k1, y: k2, z: locked phase (radians), w: amp
  col_r: vec4f,   // rgb: linear albedo, w: roughness
  clipA: vec4f,   // xyz: outward clip normal (0 if inactive), w: plane d (clip dot(x,n) > d)
  clipB: vec4f,   // xyz: outward clip normal B, w: plane d
  mInfo: vec4f,   // x: matId, y: doubleSided, z: curvedFlag, w: pad
};

fn anisoEllipsoidBounds(c: vec3f, a1: vec3f, a2: vec3f, a3: vec3f, tanX: f32, tanY: f32) -> vec4f {
  let mxx = a1.x * a1.x + a2.x * a2.x + a3.x * a3.x;
  let myy = a1.y * a1.y + a2.y * a2.y + a3.y * a3.y;
  let mzz = a1.z * a1.z + a2.z * a2.z + a3.z * a3.z;
  let mxz = a1.x * a1.z + a2.x * a2.z + a3.x * a3.z;
  let myz = a1.y * a1.z + a2.y * a2.z + a3.y * a3.z;
  let az = c.z * c.z - mzz;
  var x0 = -2.0; var x1 = 2.0; var y0 = -2.0; var y1 = 2.0;
  if (az > 1e-5) {
    let bx = c.x * c.z - mxz;
    let dx = sqrt(max(bx * bx - az * (c.x * c.x - mxx), 0.0));
    x0 = (bx - dx) / (az * tanX);
    x1 = (bx + dx) / (az * tanX);
    let by = c.y * c.z - myz;
    let dy = sqrt(max(by * by - az * (c.y * c.y - myy), 0.0));
    y0 = (by - dy) / (az * tanY);
    y1 = (by + dy) / (az * tanY);
  }
  return vec4f(x0, x1, y0, y1);
}
`;

function makeProjStructs(useF16) {
  const v4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + /* wgsl */`
struct ProjEval {
  p_ph: vec4f,    // xyz: wp (f32), w: locked phase (f32)
  n_rc2: ${v4},   // xyz: wn, w: rCut2
  t1_k1: ${v4},   // xyz: t1, w: k1
  inv_k2: ${v4},  // x: invSt1, y: invSt2, z: invSn, w: k2
  col_a: ${v4},   // rgb: albedo, w: amp
};
struct ProjAux {
  clipA: vec4f,   // xyz: clipA normal, w: dot(clipA.xyz, wp) - clipA.w
  clipB: vec4f,   // xyz: clipB normal, w: dot(clipB.xyz, wp) - clipB.w
  mat_z: vec4f,   // x: roughness, y: matId + primId * 16.0, z: cz (cam depth), w: rMax
};
`;
}

// 1. Hardware 2048^2 Orthographic Wave-Packet Shadow Pass (anisotropic ellipses + clip planes)
export const SHADER_PKT_SHADOW = PKT_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;

struct ShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) qLoc: vec3f,
  @location(2) @interpolate(flat) clipA: vec4f,
  @location(3) @interpolate(flat) clipB: vec4f,
};

@vertex
fn vsPktSh(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> ShOut {
  var res: ShOut;
  let pk = packets[iid];
  let n = pk.n_sn.xyz;
  let st1 = pk.p_st1.w;
  let st2 = pk.t1_st2.w;
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let c = corners[vid];
  let r1 = st1 * 1.32;
  let r2 = st2 * 1.32;
  let t1 = pk.t1_st2.xyz;
  let t2 = cross(n, t1);
  let uVal = c.x * r1;
  let vVal = c.y * r2;
  let k1 = select(0.0, pk.k_ph_a.x, u.wave.x > 0.5);
  let k2 = select(0.0, pk.k_ph_a.y, u.wave.x > 0.5);
  let hOff = clamp(0.5 * (k1 * uVal * uVal + k2 * vVal * vVal), -0.35 * max(r1, r2), 0.35 * max(r1, r2));
  let qLoc = t1 * uVal + t2 * vVal + n * hOff;
  let wp = pk.p_st1.xyz + qLoc;
  let rel = wp - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  res.pos = vec4f(sx, sy, sz, 1.0);
  res.local = c;
  res.qLoc = qLoc;
  var cA = vec4f(0.0);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25) {
    cA = vec4f(pk.clipA.xyz, dot(pk.clipA.xyz, pk.p_st1.xyz) - pk.clipA.w);
  }
  var cB = vec4f(0.0);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25) {
    cB = vec4f(pk.clipB.xyz, dot(pk.clipB.xyz, pk.p_st1.xyz) - pk.clipB.w);
  }
  res.clipA = cA;
  res.clipB = cB;
  return res;
}

@fragment
fn fsPktSh(inp: ShOut) {
  if (dot(inp.local, inp.local) > 1.0) { discard; }
  if (dot(inp.clipA.xyz, inp.clipA.xyz) > 0.25) {
    if (dot(inp.clipA.xyz, inp.qLoc) + inp.clipA.w > 0.002) { discard; }
  }
  if (dot(inp.clipB.xyz, inp.clipB.xyz) > 0.25) {
    if (dot(inp.clipB.xyz, inp.qLoc) + inp.clipB.w > 0.002) { discard; }
  }
}
`;

// 2. Packet Projection + Tile Counting (FP16 SoA when shader-f16 supported)
export function makeShaderPktProject(useF16) {
  const v4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return makeProjStructs(useF16) + PKT_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read_write> projEval: array<ProjEval>;
@group(0) @binding(3) var<storage, read_write> projAux: array<ProjAux>;
@group(0) @binding(4) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csProject(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  let nPkts = u32(u.opt.x + 0.5);
  if (gid >= nPkts) { return; }

  let pk = packets[gid];
  let wp = pk.p_st1.xyz;
  let wn = pk.n_sn.xyz;
  let st1 = pk.p_st1.w;
  let st2 = pk.t1_st2.w;
  let sn = pk.n_sn.w;
  let t1w = pk.t1_st2.xyz;
  let curved = u.wave.x > 0.5;
  let k1 = select(0.0, pk.k_ph_a.x, curved);
  let k2 = select(0.0, pk.k_ph_a.y, curved);

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let r1 = u.wave.z * st1;
  let r2 = u.wave.z * st2;
  let sag = 0.5 * (abs(k1) * r1 * r1 + abs(k2) * r2 * r2);
  let rn = 3.2 * sn + min(sag, 0.55 * max(r1, r2));
  let rMax = max(max(r1, r2), rn);

  if (cz + rMax <= u.up_near.w + 0.02 || cz - rMax >= u.fwd_far.w) { return; }

  // Backface cone cull accounting for exact curved normal tilt over the packet's patch footprint
  let dist = length(rel);
  let mTilt = length(vec2f(k1 * (1.60 * st1), k2 * (1.60 * st2)));
  let sinTilt = mTilt / sqrt(1.0 + mTilt * mTilt);
  let ds = pk.mInfo.y > 0.5;
  if (!ds && dot(wn, rel) > rMax + min(sinTilt + 0.12, 0.94) * dist) { return; }

  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let t2w = cross(wn, t1w);
  let a1c = vec3f(dot(t1w, u.right_tanY.xyz), dot(t1w, u.up_near.xyz), dot(t1w, u.fwd_far.xyz)) * r1;
  let a2c = vec3f(dot(t2w, u.right_tanY.xyz), dot(t2w, u.up_near.xyz), dot(t2w, u.fwd_far.xyz)) * r2;
  let a3c = vec3f(dot(wn,  u.right_tanY.xyz), dot(wn,  u.up_near.xyz), dot(wn,  u.fwd_far.xyz)) * rn;
  let rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
  let czSafe = max(cz, rz + 0.04);
  let ndc = anisoEllipsoidBounds(vec3f(cx, cy, czSafe), a1c, a2c, a3c, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1.0 || ndc.x > 1.0 || ndc.w < -1.0 || ndc.z > 1.0) { return; }

  let W = u.view.x;
  let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((0.5 - ndc.w * 0.5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((0.5 - ndc.z * 0.5) * H)), 0, i32(H) - 1);
  let tx0 = u32(px0) >> 4u;
  let tx1 = u32(px1) >> 4u;
  let ty0 = u32(py0) >> 4u;
  let ty1 = u32(py1) >> 4u;
  let tilesX = u32(u.view.z + 0.5);

  let vid = atomicAdd(&visCount, 1u);
  let rCut2 = max(max(r1 * r1, r2 * r2) + rn * rn, 9.5 * sn * sn);

  var pe: ProjEval;
  pe.p_ph = vec4f(wp, pk.k_ph_a.z);
  pe.n_rc2 = ${v4}(vec4f(wn, rCut2));
  pe.t1_k1 = ${v4}(vec4f(t1w, k1));
  pe.inv_k2 = ${v4}(vec4f(1.0 / max(st1, 1e-4), 1.0 / max(st2, 1e-4), 1.0 / max(sn, 1e-4), k2));
  pe.col_a = ${v4}(vec4f(pk.col_r.rgb, pk.k_ph_a.w));
  projEval[vid] = pe;

  var cA = vec4f(0.0);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25) {
    cA = vec4f(pk.clipA.xyz, dot(pk.clipA.xyz, wp) - pk.clipA.w);
  }
  var cB = vec4f(0.0);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25) {
    cB = vec4f(pk.clipB.xyz, dot(pk.clipB.xyz, wp) - pk.clipB.w);
  }
  var pa: ProjAux;
  pa.clipA = cA;
  pa.clipB = cB;
  pa.mat_z = vec4f(pk.col_r.w, pk.mInfo.x + pk.mInfo.w * 16.0, cz, rMax);
  projAux[vid] = pa;

  projBounds[vid] = vec4u(tx0, tx1, ty0, ty1);

  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      atomicAdd(&tileCounts[row + tx], 1u);
    }
  }
}
`;
}

// 3. Exclusive Prefix Sum over Tile Counts (single workgroup handles up to 16384 tiles via chunked scan)
export const SHADER_PKT_SCAN = COMMON_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<vec2u>; // x: start, y: count
@group(0) @binding(3) var<storage, read_write> tileCursors: array<atomic<u32>>;

var<workgroup> shBuf: array<u32, 256>;
var<workgroup> shCarry: u32;

@compute @workgroup_size(256)
fn csScan(@builtin(local_invocation_id) lid3: vec3u) {
  let lid = lid3.x;
  let nTiles = u32(u.view.z + 0.5) * u32(u.view.w + 0.5);
  let chunks = (nTiles + 255u) >> 8u;
  if (lid == 0u) { shCarry = 0u; }
  workgroupBarrier();

  for (var ch = 0u; ch < chunks; ch++) {
    let idx = ch * 256u + lid;
    var val = 0u;
    if (idx < nTiles) { val = tileCounts[idx]; }
    shBuf[lid] = val;
    workgroupBarrier();

    for (var stride = 1u; stride < 256u; stride <<= 1u) {
      var addV = 0u;
      if (lid >= stride) { addV = shBuf[lid - stride]; }
      workgroupBarrier();
      shBuf[lid] += addV;
      workgroupBarrier();
    }

    let baseOff = shCarry;
    let excl = baseOff + shBuf[lid] - val;
    if (idx < nTiles) {
      tileOffsets[idx] = vec2u(excl, val);
      atomicStore(&tileCursors[idx], excl);
    }
    workgroupBarrier();
    if (lid == 0u) { shCarry = baseOff + shBuf[255u]; }
    workgroupBarrier();
  }
}
`;

// 4. Bin Visible Packets into Compact Tile Reference Array
export const SHADER_PKT_BIN = COMMON_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> projBounds: array<vec4u>;
@group(0) @binding(2) var<storage, read> visCount: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tileRefs: array<u32>;

@compute @workgroup_size(64)
fn csBin(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= visCount[0]) { return; }
  let b = projBounds[vid];
  let tilesX = u32(u.view.z + 0.5);
  let maxRefs = u32(u.opt.y + 0.5);
  for (var ty = b.z; ty <= b.w; ty++) {
    let row = ty * tilesX;
    for (var tx = b.x; tx <= b.y; tx++) {
      let dst = atomicAdd(&tileCursors[row + tx], 1u);
      if (dst < maxRefs) { tileRefs[dst] = vid; }
    }
  }
}
`;

// 5. Pure-WebGPU 16x16 Tile Resolver for Curved Anisotropic & Flat Isotropic Wave Packets
export function makeShaderPktResolve(useF16) {
  return makeProjStructs(useF16) + COMMON_UNIFORMS + COMMON_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> projEval: array<ProjEval>;
@group(0) @binding(2) var<storage, read> projAux: array<ProjAux>;
@group(0) @binding(3) var<storage, read> tileOffsets: array<vec2u>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var geomOut: texture_storage_2d<rgba32float, write>;

var<workgroup> shEval: array<ProjEval, 64>;
var<workgroup> shAux: array<ProjAux, 64>;
var<workgroup> shTMin: array<f32, 256>;
var<workgroup> shTMax: array<f32, 256>;
var<workgroup> shTStart: u32;
var<workgroup> shTEnd: u32;
var<workgroup> shZMin: f32;
var<workgroup> shZMax: f32;

fn checkClip(q: vec3f, clipA: vec4f, clipB: vec4f, slack: f32) -> bool {
  if (dot(clipA.xyz, clipA.xyz) > 0.25) {
    if (dot(clipA.xyz, q) + clipA.w > slack) { return false; }
  }
  if (dot(clipB.xyz, clipB.xyz) > 0.25) {
    if (dot(clipB.xyz, q) + clipB.w > slack) { return false; }
  }
  return true;
}

@compute @workgroup_size(16, 16)
fn csResolve(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.x * 16u + lid2.x;
  let py = wid.y * 16u + lid2.y;
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  let inBounds = px < W && py < H;

  let tilesX = u32(u.view.z + 0.5);
  let maxRefs = u32(u.opt.y + 0.5);
  if (lid == 0u) {
    let tileId = wid.y * tilesX + wid.x;
    let tInfo = tileOffsets[tileId];
    shTStart = min(tInfo.x, maxRefs);
    shTEnd = min(tInfo.x + tInfo.y, maxRefs);
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  let sx = ((f32(px) + 0.5) / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(py) + 0.5) / u.view.y) * 2.0;
  let ro = u.pos_tanX.xyz;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  let nearZ = u.up_near.w;
  let farZ = u.fwd_far.w;
  let curvedOn = u.wave.x > 0.5;
  let discMul2 = u.wave.y * u.wave.y;

  // Stage 1: Exact curved quadratic patch (or flat disc) seeding across all tile packets
  var tSeed = 1e9;
  var seedN = vec3f(0.0, 1.0, 0.0);
  var seedCol = vec3f(0.5);
  var seedRough = 0.5;
  var seedMat = 0u;
  var seedPrim = 0xffffffffu;
  var seedSn = 0.02;

  for (var base = 0u; base < tCount; base += 64u) {
    let bLen = min(64u, tCount - base);
    if (lid < bLen) {
      let rid = tileRefs[tStart + base + lid];
      shEval[lid] = projEval[rid];
      shAux[lid] = projAux[rid];
    }
    workgroupBarrier();

    if (inBounds) {
      for (var j = 0u; j < bLen; j++) {
        let pe = shEval[j];
        let pa = shAux[j];
        let wp = pe.p_ph.xyz;
        let wn = vec3f(pe.n_rc2.xyz);
        let t1 = vec3f(pe.t1_k1.xyz);
        let t2 = cross(wn, t1);
        let invSt1 = f32(pe.inv_k2.x);
        let invSt2 = f32(pe.inv_k2.y);
        let invSn = f32(pe.inv_k2.z);
        let k1 = f32(pe.t1_k1.w);
        let k2 = f32(pe.inv_k2.w);
        let dw = dot(rd, wn);

        var tHit = -1.0;
        if (curvedOn && (abs(k1) > 1e-4 || abs(k2) > 1e-4)) {
          // Shift ray origin near wp to eliminate FP32 B^2 - 4AC catastrophic cancellation at long range
          let tRef = max(dot(wp - ro, rd), 0.0);
          let rl = (ro + rd * tRef) - wp;
          let w0 = dot(rl, wn);
          let u0 = dot(rl, t1);
          let v0 = dot(rl, t2);
          let du = dot(rd, t1);
          let dv = dot(rd, t2);
          let A = -0.5 * (k1 * du * du + k2 * dv * dv);
          let B = dw - (k1 * u0 * du + k2 * v0 * dv);
          let C = w0 - 0.5 * (k1 * u0 * u0 + k2 * v0 * v0);
          let disc = B * B - 4.0 * A * C;
          if (disc >= 0.0) {
            let sd = sqrt(disc);
            if (B <= 0.0) {
              let denom = -B + sd;
              if (denom > 1e-6) { tHit = tRef + (2.0 * C) / denom; }
            } else if (abs(A) > 1e-6) {
              tHit = tRef + (-B - sd) / (2.0 * A);
            }
          }
        } else {
          let off = select(pe.p_ph.w / (1.55 * invSn), 0.0, curvedOn);
          let q0 = ro - (wp - wn * off);
          let w0 = dot(q0, wn);
          if (dw < -0.008) {
            tHit = -w0 / dw;
          }
        }

        if (tHit <= nearZ || tHit >= tSeed) { continue; }
        let q = ro + rd * tHit - wp;
        let uLoc = dot(q, t1);
        let vLoc = dot(q, t2);
        let ell2 = (uLoc * invSt1) * (uLoc * invSt1) + (vLoc * invSt2) * (vLoc * invSt2);
        if (ell2 > discMul2) { continue; }
        if (!checkClip(q, pa.clipA, pa.clipB, 0.0005)) { continue; }

        let nc = select(wn, normalize(wn - (k1 * uLoc) * t1 - (k2 * vLoc) * t2), curvedOn);
        if (dot(rd, nc) > -0.004) { continue; }

        let mp = u32(pa.mat_z.y + 0.5);
        tSeed = tHit;
        seedN = nc;
        seedCol = vec3f(pe.col_a.xyz);
        seedRough = pa.mat_z.x;
        seedMat = mp & 15u;
        seedPrim = mp >> 4u;
        seedSn = 1.0 / max(invSn, 1e-4);
      }
    }
    workgroupBarrier();
  }

  // Tile front-slab depth bounds reduction so pure-sky tiles & out-of-slab packets skip Stage 2
  let hitSeed = inBounds && (tSeed < farZ);
  let camCos = max(dot(rd, u.fwd_far.xyz), 0.25);
  shTMin[lid] = select(1e9, tSeed * camCos, hitSeed);
  shTMax[lid] = select(-1e9, tSeed * camCos, hitSeed);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      shTMin[lid] = min(shTMin[lid], shTMin[lid + s]);
      shTMax[lid] = max(shTMax[lid], shTMax[lid + s]);
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    shZMin = shTMin[0];
    shZMax = shTMax[0];
  }
  let tileZMin = workgroupUniformLoad(&shZMin);
  let tileZMax = workgroupUniformLoad(&shZMax);

  var tCur = tSeed;
  var finN = seedN;
  var finCol = seedCol;
  var finRough = seedRough;
  var finMat = seedMat;
  var finHit = hitSeed;

  // Stage 2: 2-round blended curved anisotropic wave-packet phase solve (per-primitive isolated)
  if (tileZMin < farZ) {
    for (var round = 0u; round < 2u; round++) {
      var re = 0.0;
      var im = 0.0;
      var wSum = 0.0;
      var wKSum = 0.0;
      var nSum = vec3f(0.0);
      var cSum = vec3f(0.0);
      var rSum = 0.0;
      var bestW = 0.0;
      var bestMat = finMat;
      let xp = ro + rd * tCur;

      for (var base = 0u; base < tCount; base += 64u) {
        let bLen = min(64u, tCount - base);
        if (lid < bLen) {
          let rid = tileRefs[tStart + base + lid];
          shEval[lid] = projEval[rid];
          shAux[lid] = projAux[rid];
        }
        workgroupBarrier();

        if (finHit) {
          for (var j = 0u; j < bLen; j++) {
            let pa = shAux[j];
            let mp = u32(pa.mat_z.y + 0.5);
            if ((mp >> 4u) != seedPrim) { continue; }
            let cz = pa.mat_z.z;
            let rMax = pa.mat_z.w;
            if (cz + rMax < tileZMin - 0.15 || cz - rMax > tileZMax + 0.15) { continue; }

            let pe = shEval[j];
            let wp = pe.p_ph.xyz;
            let q = xp - wp;
            let d2 = dot(q, q);
            if (d2 > f32(pe.n_rc2.w)) { continue; }
            if (!checkClip(q, pa.clipA, pa.clipB, 0.0005)) { continue; }

            let wn = vec3f(pe.n_rc2.xyz);
            let t1 = vec3f(pe.t1_k1.xyz);
            let t2 = cross(wn, t1);
            let uLoc = dot(q, t1);
            let vLoc = dot(q, t2);
            let dn = dot(q, wn);
            let k1 = f32(pe.t1_k1.w);
            let k2 = f32(pe.inv_k2.w);
            let dc = select(dn, dn - 0.5 * (k1 * uLoc * uLoc + k2 * vLoc * vLoc), curvedOn);

            let invSt1 = f32(pe.inv_k2.x);
            let invSt2 = f32(pe.inv_k2.y);
            let invSn = f32(pe.inv_k2.z);
            let ut = (uLoc * invSt1) * (uLoc * invSt1) + (vLoc * invSt2) * (vLoc * invSt2);
            let un = (dc * invSn) * (dc * invSn);
            let arg = -0.5 * (ut + un);
            if (arg < -10.5) { continue; }

            let nc = select(wn, normalize(wn - (k1 * uLoc) * t1 - (k2 * vLoc) * t2), curvedOn);
            if (dot(nc, seedN) < 0.28) { continue; }

            let w = f32(pe.col_a.w) * exp(arg);
            let kLoc = 1.55 * invSn;
            let ph = kLoc * dc + pe.p_ph.w;
            re += w * cos(ph);
            im += w * sin(ph);
            wSum += w;
            wKSum += w * kLoc;
            nSum += nc * w;
            cSum += vec3f(pe.col_a.xyz) * w;
            rSum += pa.mat_z.x * w;
            if (w > bestW) {
              bestW = w;
              bestMat = mp & 15u;
            }
          }
        }
        workgroupBarrier();
      }

      if (finHit && wSum > 1e-6) {
        let nLen = length(nSum);
        let nAvg = select(seedN, nSum / nLen, nLen > 1e-5);
        let kAvg = wKSum / wSum;
        let phaseErr = atan2(im, re);
        let dErr = phaseErr / max(kAvg, 1e-3);
        let slope = min(dot(rd, nAvg), -0.10);
        let maxStep = min(2.2 * seedSn / max(-slope, 0.30), 0.16);
        let dt = clamp(-dErr / slope, -maxStep, maxStep);
        tCur = max(nearZ, tCur + dt);
        finN = nAvg;
        finCol = cSum / wSum;
        finRough = rSum / wSum;
        finMat = bestMat;
      }
    }
  }

  if (inBounds) {
    var rgb = skyCol(rd, u.sunDir_int.xyz);
    var outGeom = vec4f(0.0, 0.0, 0.0, -1.0);
    if (finHit) {
      let wp = ro + rd * tCur;
      let vis = sampleShadowPCF(wp, finN, u, shadowTex, shadowSmp);
      rgb = shadeSurface(wp, finN, rd, finCol, finRough, finMat, vis, u);
      outGeom = vec4f(normalize(finN), tCur);
    }
    textureStore(colorOut, vec2u(px, py), vec4f(rgb, select(0.0, 1.0, finHit)));
    if (u.wave.w > 0.5) {
      textureStore(geomOut, vec2u(px, py), outGeom);
    }
  }
}
`;
}

// 6. Hardware Triangle 2048^2 Shadow Map Pass
export const SHADER_TRI_SHADOW = COMMON_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;

@vertex
fn vsTriSh(@location(0) pos: vec3f) -> @builtin(position) vec4f {
  let m = mat4x4f(u.shVp0, u.shVp1, u.shVp2, u.shVp3);
  return m * vec4f(pos, 1.0);
}
`;

// 7. Hardware Triangle Rasterization Pass (identical shading + 2048^2 PCF shadow map!)
export const SHADER_TRI_RENDER = COMMON_UNIFORMS + COMMON_SHADING + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var shadowTex: texture_depth_2d;
@group(0) @binding(2) var shadowSmp: sampler_comparison;

struct TriVertOut {
  @builtin(position) clipPos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) col: vec3f,
  @location(3) matRough: vec2f,
};

@vertex
fn vsTri(
  @location(0) pos: vec3f,
  @location(1) nor: vec3f,
  @location(2) colRough: vec4f,
  @location(3) matInfo: vec2f
) -> TriVertOut {
  var res: TriVertOut;
  let vp = mat4x4f(u.vp0, u.vp1, u.vp2, u.vp3);
  res.clipPos = vp * vec4f(pos, 1.0);
  res.wp = pos;
  res.wn = nor;
  res.col = colRough.rgb;
  res.matRough = vec2f(colRough.w, matInfo.x);
  return res;
}

@fragment
fn fsTriMain(inp: TriVertOut) -> @location(0) vec4f {
  let rd = normalize(inp.wp - u.pos_tanX.xyz);
  let n = normalize(inp.wn);
  let vis = sampleShadowPCF(inp.wp, n, u, shadowTex, shadowSmp);
  let rgb = shadeSurface(inp.wp, n, rd, inp.col, inp.matRough.x, u32(inp.matRough.y + 0.5), vis, u);
  return vec4f(rgb, 1.0);
}

struct TriScoreOut {
  @location(0) color: vec4f,
  @location(1) geom: vec4f,
};

@fragment
fn fsTriScore(inp: TriVertOut) -> TriScoreOut {
  let dv = inp.wp - u.pos_tanX.xyz;
  let t = length(dv);
  let rd = dv / max(t, 1e-6);
  let n = normalize(inp.wn);
  let vis = sampleShadowPCF(inp.wp, n, u, shadowTex, shadowSmp);
  let rgb = shadeSurface(inp.wp, n, rd, inp.col, inp.matRough.x, u32(inp.matRough.y + 0.5), vis, u);
  var res: TriScoreOut;
  res.color = vec4f(rgb, 1.0);
  res.geom = vec4f(n, t);
  return res;
}

// Sky clear pass for triangles (writes identical analytical skyCol into background pixels)
@vertex
fn vsSky(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vid], 0.999999, 1.0);
}

@fragment
fn fsSky(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let sx = (fragPos.x / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - (fragPos.y / u.view.y) * 2.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  return vec4f(skyCol(rd, u.sunDir_int.xyz), 0.0);
}

@fragment
fn fsSkyScore(@builtin(position) fragPos: vec4f) -> TriScoreOut {
  let sx = (fragPos.x / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - (fragPos.y / u.view.y) * 2.0;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );
  var res: TriScoreOut;
  res.color = vec4f(skyCol(rd, u.sunDir_int.xyz), 0.0);
  res.geom = vec4f(0.0, 0.0, 0.0, -1.0);
  return res;
}
`;

// 8. Exact Analytical Ray-Traced Ground Truth Shader (Zero Faceting, < 1e-5 m Depth, < 0.01 deg Normal)
export const SHADER_EXACT_REF = COMMON_UNIFORMS + COMMON_SHADING + /* wgsl */`
struct TorusDef {
  center_R: vec4f, // xyz: center, w: major R
  axX_r: vec4f,    // xyz: local X axis (unit), w: minor r
  axY_half: vec4f, // xyz: local Y axis (torus axis of revolution for flat torus, or up for half-arch), w: halfFlag (0=full, 1=localZ>=0 half-arch)
  axZ_bRad: vec4f, // xyz: local Z axis (unit), w: bounding sphere radius
  col_r: vec4f,    // rgb: albedo, w: roughness
  mInfo: vec4f,    // x: matId, y: pad, z: pad, w: pad
};

struct ColDef {
  xz_r_y0: vec4f,  // x: cx, y: cz, z: radius, w: yMin
  y1_rgh_m: vec4f, // x: yMax, y: roughness, z: matId, w: pad
  col: vec4f,      // rgb: albedo, w: pad
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> tori: array<TorusDef>;
@group(0) @binding(2) var<storage, read> cols: array<ColDef>;
@group(0) @binding(3) var<storage, read> knotTbl: array<vec4f>; // 64 precomputed (C.x, C.y, C.z, t)
@group(0) @binding(4) var colorOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var geomOut: texture_storage_2d<rgba32float, write>;

struct HitRec {
  t: f32,
  n: vec3f,
  col: vec3f,
  rough: f32,
  matId: u32,
};

fn raySphereInterval(ro: vec3f, rd: vec3f, c: vec3f, rad: f32) -> vec2f {
  let oc = ro - c;
  let b = dot(oc, rd);
  let cc = dot(oc, oc) - rad * rad;
  let d = b * b - cc;
  if (d < 0.0) { return vec2f(1e9, -1e9); }
  let sd = sqrt(d);
  return vec2f(-b - sd, -b + sd);
}

fn knotC(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z; let Y0 = u.knotP.w;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  return vec3f(r * c2, Y0 + R1 * YS * s3, r * s2);
}

fn knotCp(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  let rp = -3.0 * R1 * s3;
  return vec3f(rp * c2 - 2.0 * r * s2, 3.0 * R1 * YS * c3, rp * s2 + 2.0 * r * c2);
}

fn knotCpp(t: f32) -> vec3f {
  let R0 = u.knotP.x; let R1 = u.knotP.y; let YS = u.knotP.z;
  let c3 = cos(3.0 * t); let s3 = sin(3.0 * t);
  let c2 = cos(2.0 * t); let s2 = sin(2.0 * t);
  let r = R0 + R1 * c3;
  let rp = -3.0 * R1 * s3;
  let rpp = -9.0 * R1 * c3;
  return vec3f(rpp * c2 - 4.0 * rp * s2 - 4.0 * r * c2, -9.0 * R1 * YS * s3, rpp * s2 + 4.0 * rp * c2 - 4.0 * r * s2);
}

fn refineKnotT(x: vec3f, tInit: f32) -> vec2f {
  var t = tInit;
  for (var k = 0; k < 5; k++) {
    let c = knotC(t);
    let cp = knotCp(t);
    let cpp = knotCpp(t);
    let d = c - x;
    let g = dot(d, cp);
    let gp = dot(cp, cp) + dot(d, cpp);
    let step = g / max(gp, 0.2 * dot(cp, cp));
    t -= clamp(step, -0.18, 0.18);
  }
  let dv = x - knotC(t);
  return vec2f(dot(dv, dv), t);
}

// Exact Euclidean SDF of the 3-2 Torus Knot (returns vec4f(normal.xyz, signedDist))
fn knotSdf(x: vec3f) -> vec4f {
  var b1D2 = 1e9; var b1T = 0.0;
  var b2D2 = 1e9; var b2T = 0.0;
  for (var i = 0u; i < 64u; i++) {
    let e = knotTbl[i];
    let d = e.xyz - x;
    let d2 = dot(d, d);
    if (d2 < b1D2) {
      let dt = abs(e.w - b1T);
      let cyc = min(dt, 6.2831853 - dt);
      if (cyc > 0.35) { b2D2 = b1D2; b2T = b1T; }
      b1D2 = d2; b1T = e.w;
    } else if (d2 < b2D2) {
      let dt = abs(e.w - b1T);
      let cyc = min(dt, 6.2831853 - dt);
      if (cyc > 0.35) { b2D2 = d2; b2T = e.w; }
    }
  }
  let r1 = refineKnotT(x, b1T);
  let r2 = refineKnotT(x, b2T);
  let bestT = select(r2.y, r1.y, r1.x <= r2.x);
  let dv = x - knotC(bestT);
  let dist = length(dv);
  return vec4f(dv / max(dist, 1e-7), dist - u.knotP2.x);
}

fn intersectTorusOne(ro: vec3f, rd: vec3f, td: TorusDef, tMax: f32) -> vec4f {
  let bIv = raySphereInterval(ro, rd, td.center_R.xyz, td.axZ_bRad.w);
  let tEnter = max(bIv.x, 0.0005);
  let tExit = min(bIv.y, tMax);
  if (tEnter >= tExit) { return vec4f(0.0, 0.0, 0.0, -1.0); }

  let relO = ro - td.center_R.xyz;
  let axX = td.axX_r.xyz;
  let axY = td.axY_half.xyz;
  let axZ = td.axZ_bRad.xyz;
  let lo = vec3f(dot(relO, axX), dot(relO, axY), dot(relO, axZ));
  let ld = vec3f(dot(rd, axX), dot(rd, axY), dot(rd, axZ));
  let R = td.center_R.w;
  let r = td.axX_r.w;
  let halfOnly = td.axY_half.w > 0.5;

  // For half-arch torus, clip localZ >= 0 (arch rises along +axZ)
  var tLo = tEnter;
  var tHi = tExit;
  if (halfOnly) {
    if (abs(ld.z) > 1e-6) {
      let tPlane = -lo.z / ld.z;
      if (ld.z > 0.0) { tLo = max(tLo, tPlane); }
      else { tHi = min(tHi, tPlane); }
    } else if (lo.z < 0.0) {
      return vec4f(0.0, 0.0, 0.0, -1.0);
    }
    if (tLo >= tHi) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  }

  // Exact Euclidean torus SDF sphere-tracing (torus in local XZ plane, axis = local Y)
  var t = tLo;
  var hit = false;
  for (var st = 0; st < 128; st++) {
    let p = lo + ld * t;
    let q = vec2f(length(p.xz) - R, p.y);
    let d = length(q) - r;
    if (d < 2e-5) {
      hit = true;
      break;
    }
    t += d;
    if (t > tHi) { break; }
  }
  if (!hit) { return vec4f(0.0, 0.0, 0.0, -1.0); }

  // 3 exact analytical Newton steps along the ray
  for (var k = 0; k < 3; k++) {
    let p = lo + ld * t;
    let rad = max(length(p.xz), 1e-6);
    let q = vec2f(rad - R, p.y);
    let qLen = max(length(q), 1e-6);
    let d = qLen - r;
    let ln = vec3f((q.x / qLen) * (p.x / rad), q.y / qLen, (q.x / qLen) * (p.z / rad));
    let denom = dot(ld, ln);
    if (abs(denom) > 1e-4) { t -= clamp(d / denom, -0.02, 0.02); }
  }
  if (t < tLo - 1e-4 || t >= tMax) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let pHit = lo + ld * t;
  if (halfOnly && pHit.z < -1e-4) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let rad = max(length(pHit.xz), 1e-6);
  let q = vec2f(rad - R, pHit.y);
  let qLen = max(length(q), 1e-6);
  let ln = vec3f((q.x / qLen) * (pHit.x / rad), q.y / qLen, (q.x / qLen) * (pHit.z / rad));
  let wn = normalize(axX * ln.x + axY * ln.y + axZ * ln.z);
  return vec4f(wn, t);
}

fn traceExactScene(ro: vec3f, rd: vec3f, tMaxIn: f32, shadowOnly: bool) -> HitRec {
  var hit: HitRec;
  hit.t = tMaxIn;
  hit.n = vec3f(0.0, 1.0, 0.0);
  hit.col = vec3f(0.0);
  hit.rough = 0.5;
  hit.matId = 0u;

  // 1. Circular Flat Gallery Floor (y = 0, r <= 9.6)
  if (rd.y < -1e-6 && ro.y > 0.0) {
    let tF = -ro.y / rd.y;
    if (tF > 0.0005 && tF < hit.t) {
      let p = ro + rd * tF;
      if (dot(p.xz, p.xz) <= 9.6 * 9.6) {
        hit.t = tF;
        hit.n = vec3f(0.0, 1.0, 0.0);
        hit.col = vec3f(0.76, 0.72, 0.65);
        hit.rough = 0.42;
        hit.matId = 1u;
        if (shadowOnly) { return hit; }
      }
    }
  }

  // 2. Concave Ellipsoidal Dome Shell: (x^2+z^2)/a^2 + (y-y0)^2/b^2 = 1, a=5.55, b=4.65, y0=5.85, y in [7.45, 10.05]
  {
    let a = 5.55; let b = 4.65; let y0 = 5.85;
    let sInv = vec3f(1.0 / a, 1.0 / b, 1.0 / a);
    let os = (ro - vec3f(0.0, y0, 0.0)) * sInv;
    let ds = rd * sInv;
    let A = dot(ds, ds);
    let B = dot(os, ds);
    let C = dot(os, os) - 1.0;
    let disc = B * B - A * C;
    if (disc >= 0.0) {
      let sd = sqrt(disc);
      // Test both intersections (we see inner concave shell from inside, or outer for shadow rays)
      let t0 = (-B - sd) / A;
      let t1 = (-B + sd) / A;
      for (var k = 0; k < 2; k++) {
        let tk = select(t1, t0, k == 0);
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= 7.45 && p.y <= 10.05) {
            let nIn = -normalize(vec3f(p.x / (a * a), (p.y - y0) / (b * b), p.z / (a * a)));
            if (shadowOnly || dot(rd, nIn) < 0.0) {
              hit.t = tk;
              hit.n = nIn;
              hit.col = vec3f(0.84, 0.79, 0.72);
              hit.rough = 0.62;
              hit.matId = 0u;
              if (shadowOnly) { return hit; }
            }
          }
        }
      }
    }
  }

  // 3. Concave One-Sheet Hyperboloid Pedestal (K < 0 everywhere!):
  //    x^2 + z^2 - (r0/hS)^2 * (y - yMid)^2 = r0^2, r0=0.68, yMid=0.62, hS=0.72, y in [0.0, 1.15]
  {
    let r0 = 0.68; let yMid = 0.62; let hS = 0.72;
    let kH = (r0 / hS) * (r0 / hS);
    let oy = ro.y - yMid;
    let A = rd.x * rd.x + rd.z * rd.z - kH * rd.y * rd.y;
    let B = ro.x * rd.x + ro.z * rd.z - kH * oy * rd.y;
    let C = ro.x * ro.x + ro.z * ro.z - kH * oy * oy - r0 * r0;
    let disc = B * B - A * C;
    if (disc >= 0.0 && abs(A) > 1e-8) {
      let sd = sqrt(disc);
      let t0 = (-B - sd) / A;
      let t1 = (-B + sd) / A;
      let tNear = min(t0, t1);
      let tFar = max(t0, t1);
      for (var k = 0; k < 2; k++) {
        let tk = select(tFar, tNear, k == 0);
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= 0.0 && p.y <= 1.15) {
            let nOut = normalize(vec3f(p.x, -kH * (p.y - yMid), p.z));
            if (shadowOnly || dot(rd, nOut) < 0.0) {
              hit.t = tk;
              hit.n = nOut;
              hit.col = vec3f(0.42, 0.40, 0.44);
              hit.rough = 0.36;
              hit.matId = 4u;
              if (shadowOnly) { return hit; }
            }
          }
        }
      }
    }
    // Pedestal top flat disc cap y = 1.15, r <= 0.8442
    if (rd.y < -1e-6 && ro.y > 1.15) {
      let tCap = (1.15 - ro.y) / rd.y;
      if (tCap > 0.0005 && tCap < hit.t) {
        let p = ro + rd * tCap;
        let rTop = r0 * sqrt(1.0 + ((1.15 - yMid) / hS) * ((1.15 - yMid) / hS));
        if (dot(p.xz, p.xz) <= rTop * rTop) {
          hit.t = tCap;
          hit.n = vec3f(0.0, 1.0, 0.0);
          hit.col = vec3f(0.42, 0.40, 0.44);
          hit.rough = 0.36;
          hit.matId = 4u;
          if (shadowOnly) { return hit; }
        }
      }
    }
  }

  // 4. Polished Central Orb Sphere at (0, 1.46, 0), r = 0.25
  {
    let sc = vec3f(0.0, 1.46, 0.0);
    let sr = 0.25;
    let iv = raySphereInterval(ro, rd, sc, sr);
    if (iv.x > 0.0005 && iv.x < hit.t) {
      let p = ro + rd * iv.x;
      hit.t = iv.x;
      hit.n = (p - sc) / sr;
      hit.col = vec3f(0.76, 0.80, 0.86);
      hit.rough = 0.22;
      hit.matId = 3u;
      if (shadowOnly) { return hit; }
    }
  }

  // 5. 8 Smooth Cylindrical Columns (exact ray-cylinder quadratic)
  let nCols = u32(u.opt.w + 0.5);
  for (var i = 0u; i < nCols; i++) {
    let cd = cols[i];
    let cx = cd.xz_r_y0.x; let cz = cd.xz_r_y0.y;
    let r = cd.xz_r_y0.z; let y0 = cd.xz_r_y0.w; let y1 = cd.y1_rgh_m.x;
    let ox = ro.x - cx; let oz = ro.z - cz;
    let A = rd.x * rd.x + rd.z * rd.z;
    if (A > 1e-8) {
      let B = ox * rd.x + oz * rd.z;
      let C = ox * ox + oz * oz - r * r;
      let disc = B * B - A * C;
      if (disc >= 0.0) {
        let tk = (-B - sqrt(disc)) / A;
        if (tk > 0.0005 && tk < hit.t) {
          let p = ro + rd * tk;
          if (p.y >= y0 && p.y <= y1) {
            hit.t = tk;
            hit.n = normalize(vec3f(p.x - cx, 0.0, p.z - cz));
            hit.col = cd.col.rgb;
            hit.rough = cd.y1_rgh_m.y;
            hit.matId = u32(cd.y1_rgh_m.z + 0.5);
            if (shadowOnly) { return hit; }
          }
        }
      }
    }
  }

  // 6. All Tori (arch ribs, crown ring, oculus rim, pedestal lip, column collars, 2 nested sculpture rings)
  let nTori = u32(u.opt.z + 0.5);
  for (var i = 0u; i < nTori; i++) {
    let td = tori[i];
    let res = intersectTorusOne(ro, rd, td, hit.t);
    if (res.w > 0.0 && res.w < hit.t) {
      hit.t = res.w;
      hit.n = res.xyz;
      hit.col = td.col_r.rgb;
      hit.rough = td.col_r.w;
      hit.matId = u32(td.mInfo.x + 0.5);
      if (shadowOnly) { return hit; }
    }
  }

  // 7. Hero 3-2 Torus Knot Sculpture (exact Euclidean curve SDF + Newton polish)
  {
    let kCenter = vec3f(0.0, u.knotP.w, 0.0);
    let bIv = raySphereInterval(ro, rd, kCenter, u.knotP2.y);
    let tEnter = max(bIv.x, 0.0005);
    let tExit = min(bIv.y, hit.t);
    if (tEnter < tExit) {
      var t = tEnter;
      var kHit = false;
      var kRes = vec4f(0.0);
      for (var st = 0; st < 144; st++) {
        let p = ro + rd * t;
        kRes = knotSdf(p);
        if (kRes.w < 2e-5) {
          kHit = true;
          break;
        }
        t += kRes.w * 0.98;
        if (t > tExit) { break; }
      }
      if (kHit) {
        // 3 analytical Newton polish steps along ray -> < 1e-6 m exact!
        for (var k = 0; k < 3; k++) {
          let p = ro + rd * t;
          kRes = knotSdf(p);
          let denom = dot(rd, kRes.xyz);
          if (abs(denom) > 1e-4) { t -= clamp(kRes.w / denom, -0.015, 0.015); }
        }
        if (t > 0.0005 && t < hit.t) {
          kRes = knotSdf(ro + rd * t);
          hit.t = t;
          hit.n = kRes.xyz;
          hit.col = vec3f(0.88, 0.68, 0.36);
          hit.rough = 0.20;
          hit.matId = 2u;
          if (shadowOnly) { return hit; }
        }
      }
    }
  }

  return hit;
}

@compute @workgroup_size(8, 8)
fn csExactRef(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  if (id.x >= W || id.y >= H) { return; }

  let sx = ((f32(id.x) + 0.5) / u.view.x) * 2.0 - 1.0;
  let sy = 1.0 - ((f32(id.y) + 0.5) / u.view.y) * 2.0;
  let ro = u.pos_tanX.xyz;
  let rd = normalize(
    u.fwd_far.xyz +
    u.right_tanY.xyz * (sx * u.pos_tanX.w) +
    u.up_near.xyz * (sy * u.right_tanY.w)
  );

  let hit = traceExactScene(ro, rd, u.fwd_far.w, false);
  var rgb = skyCol(rd, u.sunDir_int.xyz);
  var outG = vec4f(0.0, 0.0, 0.0, -1.0);
  if (hit.t < u.fwd_far.w) {
    let wp = ro + rd * hit.t;
    var vis = 1.0;
    if (u.knotP2.z > 0.5 && dot(hit.n, u.sunDir_int.xyz) > 0.0) {
      let shHit = traceExactScene(wp + hit.n * 0.003, u.sunDir_int.xyz, 28.0, true);
      vis = select(1.0, 0.0, shHit.t < 27.9);
    }
    rgb = shadeSurface(wp, hit.n, rd, hit.col, hit.rough, hit.matId, vis, u);
    outG = vec4f(normalize(hit.n), hit.t);
  }
  textureStore(colorOut, id.xy, vec4f(rgb, select(0.0, 1.0, hit.t < u.fwd_far.w)));
  textureStore(geomOut, id.xy, outG);
}
`;

// 9. Exact Pixel-for-Pixel GPU Score Compute Shader (Candidate vs Exact Analytical Reference)
//    Outputs per-workgroup exact float/uint sums (zero fixed-point overflow!) + 2048-bin normal error histogram for exact p95!
export const SHADER_SCORE = COMMON_UNIFORMS + /* wgsl */`
struct TileScore {
  counts0: vec4u, // x: refHits, y: bothHits, z: holes, w: overhang
  counts1: vec4u, // x: bgJump, y: matchedHits, z: totalPx, w: pad
  sums0: vec4f,   // x: sumDepthSqMatched (m^2), y: sumDepthSqAll (m^2), z: sumNormDegMatched, w: sumNormDegAll
  sums1: vec4f,   // x: sumRgbSq, y: maxDepthErrMatched, z: pad, w: pad
};

@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var refColTex: texture_2d<f32>;
@group(0) @binding(2) var refGeomTex: texture_2d<f32>;
@group(0) @binding(3) var candColTex: texture_2d<f32>;
@group(0) @binding(4) var candGeomTex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> tileScores: array<TileScore>;
@group(0) @binding(6) var<storage, read_write> normHist: array<atomic<u32>>; // 2048 bins over [0, 90] deg

var<workgroup> shC0: array<vec4u, 256>;
var<workgroup> shC1: array<vec4u, 256>;
var<workgroup> shS0: array<vec4f, 256>;
var<workgroup> shS1: array<vec4f, 256>;

@compute @workgroup_size(16, 16)
fn csScore(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.x * 16u + lid2.x;
  let py = wid.y * 16u + lid2.y;
  let W = u32(u.view.x + 0.5);
  let H = u32(u.view.y + 0.5);
  let inBounds = px < W && py < H;

  var c0 = vec4u(0u);
  var c1 = vec4u(0u);
  var s0 = vec4f(0.0);
  var s1 = vec4f(0.0);

  if (inBounds) {
    let coord = vec2i(i32(px), i32(py));
    let rC = textureLoad(refColTex, coord, 0).rgb;
    let rG = textureLoad(refGeomTex, coord, 0);
    let cC = textureLoad(candColTex, coord, 0).rgb;
    let cG = textureLoad(candGeomTex, coord, 0);

    let rHit = rG.w > 0.0;
    let cHit = cG.w > 0.0;
    c1.z = 1u;

    let dRgb = cC - rC;
    s1.x = (dRgb.x * dRgb.x + dRgb.y * dRgb.y + dRgb.z * dRgb.z) / 3.0;

    if (rHit) { c0.x = 1u; }
    if (rHit && !cHit) { c0.z = 1u; }
    if (!rHit && cHit) { c0.w = 1u; }

    if (rHit && cHit) {
      c0.y = 1u;
      let dz = abs(cG.w - rG.w);
      let dz2 = dz * dz;
      s0.y = dz2;

      let cosA = clamp(dot(normalize(rG.xyz), normalize(cG.xyz)), -1.0, 1.0);
      let angDeg = acos(cosA) * 57.2957795;
      s0.w = angDeg;

      if (dz > 0.15) {
        c1.x = 1u; // foreground/background silhouette jump > 15 cm
      } else {
        c1.y = 1u;
        s0.x = dz2;
        s0.z = angDeg;
        s1.y = dz;
        let bin = min(u32(floor(angDeg * (2047.0 / 90.0))), 2047u);
        atomicAdd(&normHist[bin], 1u);
      }
    }
  }

  shC0[lid] = c0;
  shC1[lid] = c1;
  shS0[lid] = s0;
  shS1[lid] = s1;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      shC0[lid] += shC0[lid + stride];
      shC1[lid] += shC1[lid + stride];
      shS0[lid] += shS0[lid + stride];
      let a = shS1[lid];
      let b = shS1[lid + stride];
      shS1[lid] = vec4f(a.x + b.x, max(a.y, b.y), 0.0, 0.0);
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let tilesX = (W + 15u) >> 4u;
    let tid = wid.y * tilesX + wid.x;
    var ts: TileScore;
    ts.counts0 = shC0[0];
    ts.counts1 = shC1[0];
    ts.sums0 = shS0[0];
    ts.sums1 = shS1[0];
    tileScores[tid] = ts;
  }
}
`;

// 10. Fullscreen Blit / Split-Screen / Normal Error Heatmap Shader
export const SHADER_BLIT = COMMON_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var refGeomTex: texture_2d<f32>;
@group(0) @binding(4) var candGeomTex: texture_2d<f32>;

@vertex
fn vsBlit(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vid], 0.0, 1.0);
}

fn turboColormap(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3f(0.08, 0.06, 0.22);
  let c1 = vec3f(0.10, 0.56, 0.84);
  let c2 = vec3f(0.28, 0.88, 0.42);
  let c3 = vec3f(0.98, 0.82, 0.16);
  let c4 = vec3f(0.92, 0.18, 0.12);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

@fragment
fn fsBlit(@builtin(position) fragPos: vec4f) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(texA));
  let coord = clamp(vec2i(fragPos.xy), vec2i(0), dims - vec2i(1));
  let mode = u32(floor(u.knotP2.w)); // integer part encodes mode: 0=single, 1=split, 2=heatmap; frac=splitX
  let splitFrac = clamp(fract(u.knotP2.w), 0.02, 0.98);

  if (mode == 1u) {
    let uvX = fragPos.x / max(f32(dims.x), 1.0);
    if (abs(uvX - splitFrac) < 0.0018) {
      return vec4f(0.96, 0.82, 0.50, 1.0);
    }
    let c = select(textureLoad(texB, coord, 0).rgb, textureLoad(texA, coord, 0).rgb, uvX < splitFrac);
    return vec4f(c, 1.0);
  }

  if (mode == 2u) {
    let rG = textureLoad(refGeomTex, coord, 0);
    let cG = textureLoad(candGeomTex, coord, 0);
    let rHit = rG.w > 0.0;
    let cHit = cG.w > 0.0;
    if (!rHit && !cHit) {
      return vec4f(0.05, 0.06, 0.09, 1.0);
    }
    if (rHit != cHit || abs(cG.w - rG.w) > 0.15) {
      return vec4f(1.0, 0.12, 0.72, 1.0); // magenta = silhouette / depth-jump mismatch
    }
    let cosA = clamp(dot(normalize(rG.xyz), normalize(cG.xyz)), -1.0, 1.0);
    let deg = acos(cosA) * 57.2957795;
    // Map 0..10 deg smoothly (sqrt stretch makes 0.5-3 deg triangle faceting immediately visible)
    return vec4f(turboColormap(sqrt(deg / 10.0)), 1.0);
  }

  return vec4f(textureLoad(texA, coord, 0).rgb, 1.0);
}
`;
