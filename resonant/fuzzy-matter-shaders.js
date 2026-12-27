// Shaders for resonant/fuzzy-matter.html — Wall 2: Non-Opaque / Fuzzy / Volumetric Unified Matter Benchmark
// Unified Directional Wave-Packet Transmittance Field + Multi-Bounce Volumetric Scattering
// vs Hardware Triangle Baselines (Alpha-Test Cutout + Unsorted, Single-Pass WBOIT McGuire-Bavoil 2013,
// Exact 8-Layer & 16-Layer Front-to-Back Depth Peeling OIT),
// scored against Exact 32-Layer Depth-Peeling + 4x Stratified SSAA Ground Truth.

const COMMON_STRUCTS = /* wgsl */`
struct SimU {
  camPos_tanX: vec4f,    // xyz: camPos, w: tanHalfFovX
  camRight_tanY: vec4f,  // xyz: camRight, w: tanHalfFovY
  camUp_near: vec4f,     // xyz: camUp, w: nearZ
  camFwd_far: vec4f,     // xyz: camFwd, w: farZ
  view: vec4f,           // x: w, y: h, z: tilesX, w: tilesY
  sceneOpt: vec4f,       // x: nPkts, y: nOpaquePkts, z: maxTileRefs, w: focalPx
  animOpt: vec4f,        // x: animTime, y: animAmp, z: shadowOn, w: volOn
  sunDir_int: vec4f,     // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f,    // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,       // xyz: ortho shadow center, w: orthoHalfExtent
  shRight: vec4f,        // xyz: shadow right axis, w: orthoDepthSpan
  shUp: vec4f,           // xyz: shadow up axis, w: shRes
  shFwd: vec4f,          // xyz: shadow forward (-sunDir), w: exposure
  volMin_dx: vec4f,      // xyz: volMin (-10, -0.5, -10), w: voxelSize (0.625)
  volDim_split: vec4f,   // x: 32, y: 16, z: 32, w: splitX
  peelOpt: vec4f,        // x: peelLayerIdx, y: ssaaStep, z: ssaaTotal, w: transStartIdx
  scoreOpt: vec4f,       // x: scoreMode, y: blitMode, z: heatmapFlag, w: alphaCutThresh
  vp0: vec4f,
  vp1: vec4f,
  vp2: vec4f,
  vp3: vec4f,
  shVp0: vec4f,
  shVp1: vec4f,
  shVp2: vec4f,
  shVp3: vec4f,
  frust0: vec4f,
  frust1: vec4f,
  frust2: vec4f,
  frust3: vec4f,
  frust4: vec4f,
  frust5: vec4f,
};

struct WavePacket {
  pos_radU: vec4f,       // xyz: base world pos (or arc launch pos), w: half-len / radius U
  axis_radV: vec4f,      // xyz: unit axis/normal (or arc launch vel), w: half-width / radius V
  alb_alpha: vec4f,      // rgb: linear albedo, w: base opacity alpha
  aux_flags: vec4f,      // x: roughness/riseSpan, y: phase01, z: param (metal/sway/arcDur/swirl), w: packedTag
};

struct ProjPkt {
  scr_z_r: vec4f,        // x: sx (px), y: sy (px), z: viewZ, w: boundRadPx
  axU_axV: vec4f,        // xy: screen axis U (px) or (stWorld,0), zw: screen axis V (px)
  wp_alpha: vec4f,       // xyz: animated world pos, w: effective alpha
  norm_rgh: vec4f,       // xyz: world shading normal / fiber tangent, w: roughness
  alb_tag: vec4f,        // rgb: linear albedo, w: packedTag
};

struct AnimState {
  wp: vec3f,
  axis: vec3f,
  radU: f32,
  radV: f32,
  alphaEff: f32,
  rough: f32,
  regime: u32,
  matId: u32,
  subKind: u32,
};

struct Counters {
  activePkts: atomic<u32>,
  overflowRefs: atomic<u32>,
  regCount0: atomic<u32>,
  regCount1: atomic<u32>,
  regCount2: atomic<u32>,
  regCount3: atomic<u32>,
  pad0: u32,
  pad1: u32,
};

struct CountersRO {
  activePkts: u32,
  overflowRefs: u32,
  regCount0: u32,
  regCount1: u32,
  regCount2: u32,
  regCount3: u32,
  pad0: u32,
  pad1: u32,
};
`;

const COMMON_HELPERS = /* wgsl */`
fn mulVP(u: SimU, p: vec3f) -> vec4f {
  return u.vp0 * p.x + u.vp1 * p.y + u.vp2 * p.z + u.vp3;
}

fn mulShVP(u: SimU, p: vec3f) -> vec4f {
  return u.shVp0 * p.x + u.shVp1 * p.y + u.shVp2 * p.z + u.shVp3;
}

fn safeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let l = length(v);
  return select(fb, v / l, (l > 1e-5));
}

fn sphereInFrustum(center: vec3f, radius: f32, u: SimU) -> bool {
  if (dot(center, u.frust0.xyz) + u.frust0.w < -radius) { return false; }
  if (dot(center, u.frust1.xyz) + u.frust1.w < -radius) { return false; }
  if (dot(center, u.frust2.xyz) + u.frust2.w < -radius) { return false; }
  if (dot(center, u.frust3.xyz) + u.frust3.w < -radius) { return false; }
  if (dot(center, u.frust4.xyz) + u.frust4.w < -radius) { return false; }
  if (dot(center, u.frust5.xyz) + u.frust5.w < -radius) { return false; }
  return true;
}

fn evalPacketAnim(pkt: WavePacket, u: SimU) -> AnimState {
  var st: AnimState;
  let tagU = u32(pkt.aux_flags.w + 0.5);
  let regime = tagU & 3u;
  let matId = (tagU >> 2u) & 7u;
  let subKind = (tagU >> 5u) & 7u;

  st.regime = regime;
  st.matId = matId;
  st.subKind = subKind;
  st.wp = pkt.pos_radU.xyz;
  st.axis = safeNorm(pkt.axis_radV.xyz, vec3f(0.0, 1.0, 0.0));
  st.radU = pkt.pos_radU.w;
  st.radV = pkt.axis_radV.w;
  st.alphaEff = pkt.alb_alpha.w;
  st.rough = pkt.aux_flags.x;

  let tAnim = u.animOpt.x * u.animOpt.y;

  if (regime == 1u) {
    // Fuzzy moss / hanging ferns: gentle breeze sway when animated
    if (u.animOpt.y > 0.001) {
      let ph = pkt.aux_flags.y * 6.2831853 + u.animOpt.x * 1.65;
      let amp = pkt.aux_flags.z * u.animOpt.y;
      let dx = (sin(ph) + 0.35 * cos(ph * 1.9 + 0.7)) * amp;
      let dz = cos(ph * 1.2 + 0.4) * amp * 0.7;
      st.wp += vec3f(dx, 0.0, dz);
      st.axis = safeNorm(st.axis + vec3f(dx * 2.5, 0.0, dz * 2.5), st.axis);
    }
  } else if (regime == 2u) {
    // Water cascade arcs, splash foam & airborne spray
    if (subKind == 0u) {
      // Ballistic parabolic fountain arc: pos = launchPos, axis = launchVel, z = arcDuration
      let dur = max(pkt.aux_flags.z, 0.15);
      let u01 = fract(pkt.aux_flags.y + tAnim / dur);
      let tm = u01 * dur;
      let v0 = pkt.axis_radV.xyz;
      let grav = vec3f(0.0, -9.2, 0.0);
      st.wp = pkt.pos_radU.xyz + v0 * tm + 0.5 * grav * tm * tm;
      let vel = v0 + grav * tm;
      st.axis = safeNorm(vel, vec3f(0.0, -1.0, 0.0));
      // Fade in/out gently at nozzle and splashdown
      let env = smoothstep(0.0, 0.08, u01) * smoothstep(1.0, 0.88, u01);
      st.alphaEff = pkt.alb_alpha.w * (0.35 + 0.65 * env);
    } else if (subKind == 1u) {
      // Splash foam & rising spray burst around impact rings
      let cycle = fract(pkt.aux_flags.y + tAnim * 0.95);
      let upLift = sin(cycle * 3.14159265) * pkt.aux_flags.z;
      let ang = pkt.aux_flags.y * 6.2831853;
      let radOut = cycle * pkt.aux_flags.z * 0.45;
      st.wp = pkt.pos_radU.xyz + vec3f(cos(ang) * radOut, upLift, sin(ang) * radOut);
      st.axis = vec3f(0.0, 1.0, 0.0);
      let env = sin(cycle * 3.14159265);
      st.alphaEff = pkt.alb_alpha.w * (0.45 + 0.55 * env);
    } else {
      // Basin surface foam & shimmer ripples
      let ph = pkt.aux_flags.y * 6.2831853 + tAnim * 2.2;
      st.wp = pkt.pos_radU.xyz + vec3f(cos(ph) * 0.03, sin(ph * 1.4) * 0.012, sin(ph) * 0.03);
      st.axis = vec3f(0.0, 1.0, 0.0);
    }
  } else if (regime == 3u) {
    // Billowing sunlit volumetric mist / steam plumes
    let riseSpan = max(pkt.aux_flags.x, 0.5);
    let swirlR = pkt.aux_flags.z;
    let u01 = fract(pkt.aux_flags.y + tAnim * 0.12);
    let ang = pkt.aux_flags.y * 12.56637 + u01 * 2.6 + tAnim * 0.35;
    let drift = pkt.axis_radV.xyz * (u01 * 1.35);
    let swirl = vec3f(cos(ang), 0.0, sin(ang)) * (swirlR * (0.3 + 0.7 * u01));
    st.wp = pkt.pos_radU.xyz + vec3f(0.0, u01 * riseSpan, 0.0) + drift + swirl;
    let grow = 0.78 + 0.48 * u01;
    st.radU = pkt.pos_radU.w * grow;
    st.radV = pkt.axis_radV.w * grow;
    let env = pow(max(sin(u01 * 3.14159265), 0.0), 0.55);
    st.alphaEff = pkt.alb_alpha.w * (0.28 + 0.72 * env);
    st.rough = 0.92;
  }
  return st;
}

fn worldQuadAxes(st: AnimState, u: SimU) -> mat2x3<f32> {
  // Returns two 3D half-extent vectors (col0 = vecU, col1 = vecV) matching BOTH triangles and wave packets!
  if (st.regime == 1u || (st.regime == 2u && st.subKind == 0u)) {
    // Cylinder-aligned ribbon billboard around world fiber/velocity axis
    let toCam = safeNorm(u.camPos_tanX.xyz - st.wp, -u.camFwd_far.xyz);
    var side = cross(st.axis, toCam);
    if (length(side) < 1e-4) {
      side = cross(st.axis, u.camRight_tanY.xyz);
    }
    side = safeNorm(side, u.camRight_tanY.xyz);
    return mat2x3<f32>(st.axis * st.radU, side * st.radV);
  }
  // Spherical camera-aligned wave packet (mist puffs, splash foam, water droplets)
  return mat2x3<f32>(u.camRight_tanY.xyz * st.radU, u.camUp_near.xyz * st.radV);
}

fn quadBasisFromNormal(n: vec3f, ang: f32) -> mat2x3<f32> {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.y) < 0.9));
  let b0 = safeNorm(cross(upRef, n), vec3f(1.0, 0.0, 0.0));
  let b1 = cross(n, b0);
  let ca = cos(ang);
  let sa = sin(ang);
  let tU = b0 * ca + b1 * sa;
  let tV = cross(n, tU);
  return mat2x3<f32>(tU, tV);
}
`;

const COMMON_SHADING = /* wgsl */`
fn skyCol(d: vec3f, sunDir: vec3f) -> vec3f {
  let y = clamp(d.y, -0.25, 1.0);
  let horizon = vec3f(0.56, 0.67, 0.80);
  let zenith  = vec3f(0.10, 0.28, 0.66);
  let ground  = vec3f(0.20, 0.17, 0.13);
  var sky = select(
    mix(horizon, zenith, pow(max(y, 0.0), 0.56)),
    mix(horizon, ground, clamp(-y * 4.2, 0.0, 1.0)),
    (y < 0.0)
  );
  let sd = max(dot(d, sunDir), 0.0);
  sky += vec3f(1.0, 0.88, 0.64) * (0.20 * pow(sd, 16.0) + 1.85 * pow(sd, 240.0));
  return sky;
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
  let denom = max(1.0 + g2 - 2.0 * g * cosT, 0.05);
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn sampleShadowPCF(
  wp: vec3f,
  n: vec3f,
  shTex: texture_depth_2d,
  shSamp: sampler_comparison,
  u: SimU
) -> f32 {
  if (u.animOpt.z < 0.5) { return 1.0; }
  let ndl = max(dot(n, u.sunDir_int.xyz), 0.0);
  let pBias = wp + n * (0.025 + 0.055 * (1.0 - ndl));
  let q = pBias - u.shOrigin.xyz;
  let sx = dot(q, u.shRight.xyz) / u.shOrigin.w;
  let sy = dot(q, u.shUp.xyz) / u.shOrigin.w;
  let sz = (dot(q, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.985 || abs(sy) > 0.985 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let dz = sz - u.sunCol_bias.w;
  let invRes = 1.0 / u.shUp.w;
  var vis = 0.0;
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f(-0.75, -0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f( 0.75, -0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f(-0.75,  0.75) * invRes, dz);
  vis += textureSampleCompareLevel(shTex, shSamp, uv + vec2f( 0.75,  0.75) * invRes, dz);
  return vis * 0.25;
}

fn sampleShadowPoint(
  wp: vec3f,
  shTex: texture_depth_2d,
  shSamp: sampler_comparison,
  u: SimU
) -> f32 {
  if (u.animOpt.z < 0.5) { return 1.0; }
  let q = wp - u.shOrigin.xyz;
  let sx = dot(q, u.shRight.xyz) / u.shOrigin.w;
  let sy = dot(q, u.shUp.xyz) / u.shOrigin.w;
  let sz = (dot(q, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.985 || abs(sy) > 0.985 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shTex, shSamp, uv, sz - u.sunCol_bias.w * 1.4);
}

fn volGridIdx(ix: i32, iy: i32, iz: i32) -> u32 {
  let cx = clamp(ix, 0, 31);
  let cy = clamp(iy, 0, 15);
  let cz = clamp(iz, 0, 31);
  return u32((cy * 32 + cz) * 32 + cx);
}

fn depthComplexityColor(nLayers: f32) -> vec3f {
  // Scientific heatmap: 0=navy, 4=cyan, 8=green, 12=yellow, 18=orange, 26+=magenta-white
  let t = clamp(nLayers / 24.0, 0.0, 1.0);
  var stops = array<vec3f, 6>(
    vec3f(0.05, 0.08, 0.18),
    vec3f(0.08, 0.56, 0.78),
    vec3f(0.18, 0.80, 0.36),
    vec3f(0.96, 0.84, 0.18),
    vec3f(0.95, 0.32, 0.12),
    vec3f(0.98, 0.76, 0.96)
  );
  let s = t * 5.0;
  let i0 = min(u32(floor(s)), 4u);
  let f = s - f32(i0);
  return mix(stops[i0], stops[i0 + 1u], f);
}

// Unified physically-inspired shading shared identically by wp_unified AND all triangle baselines!
fn shadeUnifiedMatter(
  wp: vec3f,
  nOrAxis: vec3f,
  rd: vec3f,
  uvLocal: vec2f,
  alb: vec3f,
  roughIn: f32,
  regime: u32,
  matId: u32,
  sunVisSolid: f32,
  volVal: vec4f,
  u: SimU
) -> vec3f {
  let sunDir = u.sunDir_int.xyz;
  let sunRad = u.sunCol_bias.rgb * u.sunDir_int.w;
  let vDir = -rd;
  let volSunT = clamp(volVal.a, 0.08, 1.0);
  let volBounce = volVal.rgb;
  let directVis = sunVisSolid * volSunT;
  let cosTheta = dot(rd, sunDir);

  if (regime == 0u) {
    // Regime 0: Opaque carved stone (matId=0) & aged burnished bronze (matId=1)
    let n = safeNorm(nOrAxis, vec3f(0.0, 1.0, 0.0));
    let isBronze = (matId == 1u);
    let rough = clamp(roughIn, 0.14, 0.94);
    let ndl = max(dot(n, sunDir), 0.0);
    let ndv = max(dot(n, vDir), 0.02);
    let hVec = safeNorm(sunDir + vDir, n);
    let ndh = max(dot(n, hVec), 0.0);
    let vdh = max(dot(vDir, hVec), 0.0);

    let f0 = select(vec3f(0.04), mix(vec3f(0.32, 0.24, 0.14), alb * 1.15, 0.75), isBronze);
    let kd = select(vec3f(0.96), vec3f(0.26), isBronze);
    let a2 = rough * rough;
    let a4 = a2 * a2;
    let denomD = ndh * ndh * (a4 - 1.0) + 1.0;
    let D = a4 / max(3.14159265 * denomD * denomD, 1e-4);
    let kG = (rough + 1.0) * (rough + 1.0) * 0.125;
    let G = (ndv / (ndv * (1.0 - kG) + kG)) * (ndl / (ndl * (1.0 - kG) + kG));
    let F = f0 + (vec3f(1.0) - f0) * pow(1.0 - vdh, 5.0);
    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.05);

    let direct = (kd * alb / 3.14159265 + spec) * sunRad * ndl * directVis;

    // Sky hemisphere + warm courtyard ground bounce + volumetric multi-bounce light
    let hemi = 0.5 + 0.5 * n.y;
    let ambLight = mix(vec3f(0.11, 0.10, 0.08), vec3f(0.17, 0.25, 0.42), hemi);
    let reflD = reflect(rd, n);
    let envSpec = skyCol(reflD, sunDir) * (f0 + (vec3f(1.0) - f0) * pow(1.0 - ndv, 4.0)) * (1.0 - rough * 0.72) * select(0.12, 0.62, isBronze);
    // Warm fountain core lantern bounce on wet bronze & inner stone
    let dCore = length(wp - vec3f(0.0, 1.5, 0.0));
    let warmGlow = vec3f(1.0, 0.58, 0.22) * (0.36 / (1.0 + dCore * dCore * 0.72));
    let indirect = alb * (ambLight + volBounce * 0.56 + warmGlow * 0.22) + envSpec;
    return direct + indirect;
  }

  if (regime == 1u) {
    // Regime 1: Dense fuzzy moss, hanging ferns & fur-like fronds (subsurface g = 0.45!)
    let tDir = safeNorm(nOrAxis, vec3f(0.0, 1.0, 0.0));
    let side = safeNorm(cross(tDir, vDir), u.camRight_tanY.xyz);
    let faceN = safeNorm(cross(side, tDir), vDir);
    let n = safeNorm(faceN * 0.85 + side * (uvLocal.y * 0.45) + vec3f(0.0, 0.22, 0.0), faceN);

    let ndl = max(dot(n, sunDir), 0.0);
    let wrapNdl = max((dot(n, sunDir) + 0.42) / 1.42, 0.0);
    let phaseSss = hgPhase(cosTheta, 0.45) * 3.10;
    let sssCol = alb * vec3f(1.42, 1.50, 0.62);
    let directDiff = alb * (0.48 * ndl + 0.28 * wrapNdl) * sunRad * directVis;
    let directSss = sssCol * (0.34 * phaseSss) * sunRad * directVis;

    // Subtle velvety sheen on moss fibers
    let ndv = max(dot(n, vDir), 0.05);
    let rimSheen = pow(1.0 - ndv, 2.6) * 0.14 * sunRad * directVis * (0.35 + 0.65 * wrapNdl);

    let hemi = 0.5 + 0.5 * n.y;
    let amb = alb * (mix(vec3f(0.07, 0.11, 0.05), vec3f(0.14, 0.24, 0.36), hemi) + volBounce * 0.68);
    return directDiff + directSss + rimSheen + amb;
  }

  if (regime == 2u) {
    // Regime 2: Translucent water cascade, splash froth & shimmering spray (high Fresnel!)
    let r2 = clamp(dot(uvLocal, uvLocal), 0.0, 0.98);
    let nz = sqrt(max(1.0 - r2, 0.04));
    let n = safeNorm(u.camRight_tanY.xyz * uvLocal.x + u.camUp_near.xyz * uvLocal.y + vDir * nz, vDir);
    let ndv = max(dot(n, vDir), 0.04);
    let ndl = max(dot(n, sunDir), 0.0);
    let hVec = safeNorm(sunDir + vDir, n);
    let ndh = max(dot(n, hVec), 0.0);

    let fres = 0.05 + 0.95 * pow(1.0 - ndv, 4.2);
    let reflD = reflect(rd, n);
    let skyRefl = skyCol(reflD, sunDir) * fres * 0.72;
    let rough = clamp(roughIn, 0.06, 0.32);
    let specPow = mix(160.0, 18.0, rough * 3.0);
    let sunGlint = sunRad * pow(ndh, specPow) * (0.50 + 1.65 * (1.0 - rough)) * directVis;

    // Forward-scattered sparkling spray + bubbly foam diffuse
    let foamScatter = alb * (0.30 + 0.38 * ndl + 0.24 * hgPhase(cosTheta, 0.52) * 2.2) * sunRad * directVis;
    let amb = alb * (vec3f(0.16, 0.23, 0.32) + volBounce * 0.70);
    return foamScatter + amb + skyRefl + sunGlint;
  }

  // Regime 3: Billowing sunlit volumetric mist / steam plumes (multi-bounce + Mie phase g = 0.62!)
  let phaseFwd = hgPhase(cosTheta, 0.62) * 3.5;
  let phaseIso = 0.22;
  let directScat = alb * sunRad * (phaseFwd * 0.52 + phaseIso * 0.48) * directVis;
  // Multi-bounce volumetric radiance from the 32x16x32 scatter grid (warm bronze + mossy green + sun bounce)
  let multiBounce = alb * (volBounce * 1.15 + vec3f(0.13, 0.19, 0.30) * 0.58);
  return directScat + multiBounce;
}
`;

// Module-scope trilinear volumetric grid sampler (avoids ptr<storage, array<vec4f>, read> portability issues)
const VOL_SAMPLE_FN = /* wgsl */`
fn sampleVolGrid(wp: vec3f, u: SimU) -> vec4f {
  if (u.animOpt.w < 0.5) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let invDx = 1.0 / u.volMin_dx.w;
  let g = (wp - u.volMin_dx.xyz) * invDx - vec3f(0.5);
  let fx = clamp(g.x, 0.0, 30.999);
  let fy = clamp(g.y, 0.0, 14.999);
  let fz = clamp(g.z, 0.0, 30.999);
  let x0 = i32(floor(fx));
  let y0 = i32(floor(fy));
  let z0 = i32(floor(fz));
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let tz = fz - f32(z0);

  let c000 = volGrid[volGridIdx(x0,     y0,     z0    )];
  let c100 = volGrid[volGridIdx(x0 + 1, y0,     z0    )];
  let c010 = volGrid[volGridIdx(x0,     y0 + 1, z0    )];
  let c110 = volGrid[volGridIdx(x0 + 1, y0 + 1, z0    )];
  let c001 = volGrid[volGridIdx(x0,     y0,     z0 + 1)];
  let c101 = volGrid[volGridIdx(x0 + 1, y0,     z0 + 1)];
  let c011 = volGrid[volGridIdx(x0,     y0 + 1, z0 + 1)];
  let c111 = volGrid[volGridIdx(x0 + 1, y0 + 1, z0 + 1)];

  let c00 = mix(c000, c100, tx);
  let c10 = mix(c010, c110, tx);
  let c01 = mix(c001, c101, tx);
  let c11 = mix(c011, c111, tx);
  let c0 = mix(c00, c10, ty);
  let c1 = mix(c01, c11, ty);
  return mix(c0, c1, tz);
}
`;

// ============================================================
// 1. SHARED 2048^2 SOLID SUN SHADOW MAP (Opaque Stone & Bronze)
// ============================================================
export const SHADER_TRI_SHADOW = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: SimU;

@vertex
fn vsShadow(@location(0) pos: vec3f) -> @builtin(position) vec4f {
  return mulShVP(u, pos);
}
`;

// ============================================================
// 2. SHARED 32x16x32 VOLUMETRIC EXTINCTION & MULTI-BOUNCE GRID
// ============================================================
export const SHADER_VOL_CLEAR = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> volAccum: array<atomic<u32>>;

@compute @workgroup_size(256)
fn csVolClear(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= 16384u * 4u) { return; }
  atomicStore(&volAccum[idx], 0u);
}
`;

export const SHADER_VOL_INJECT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read_write> volAccum: array<atomic<u32>>;

fn addVoxel(ix: i32, iy: i32, iz: i32, extVal: f32, albCol: vec3f) {
  if (ix < 0 || ix >= 32 || iy < 0 || iy >= 16 || iz < 0 || iz >= 32) { return; }
  let base = u32((iy * 32 + iz) * 32 + ix) * 4u;
  let extU = u32(clamp(extVal * 1024.0, 0.0, 65535.0));
  if (extU == 0u) { return; }
  atomicAdd(&volAccum[base + 0u], extU);
  atomicAdd(&volAccum[base + 1u], u32(clamp(albCol.r * extVal * 1024.0, 0.0, 65535.0)));
  atomicAdd(&volAccum[base + 2u], u32(clamp(albCol.g * extVal * 1024.0, 0.0, 65535.0)));
  atomicAdd(&volAccum[base + 3u], u32(clamp(albCol.b * extVal * 1024.0, 0.0, 65535.0)));
}

@compute @workgroup_size(256)
fn csVolInject(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = u32(u.sceneOpt.x);
  if (idx >= nPkts) { return; }

  let pkt = pkts[idx];
  let st = evalPacketAnim(pkt, u);
  if (st.regime == 0u) { return; } // Opaque stone/bronze shadows come from 2048^2 shadow map

  let invDx = 1.0 / u.volMin_dx.w;
  let g = (st.wp - u.volMin_dx.xyz) * invDx - vec3f(0.5);
  let x0 = i32(floor(g.x));
  let y0 = i32(floor(g.y));
  let z0 = i32(floor(g.z));
  let fx = clamp(g.x - f32(x0), 0.0, 1.0);
  let fy = clamp(g.y - f32(y0), 0.0, 1.0);
  let fz = clamp(g.z - f32(z0), 0.0, 1.0);

  // Calibrated optical extinction per regime (strongest for mist plumes & dense moss!)
  var extScale = 0.0;
  if (st.regime == 1u) {
    extScale = 0.036 * st.alphaEff; // Dense moss overhangs self-shadow & bounce green light
  } else if (st.regime == 2u) {
    extScale = 0.028 * st.alphaEff; // Frothy splash clouds
  } else {
    extScale = 0.65 * st.alphaEff * (st.radU * 3.4); // Mist plumes cast soft volumetric shadows!
  }

  let alb = pkt.alb_alpha.rgb;
  // Trilinear 2x2x2 splat for smooth voxel density
  addVoxel(x0,     y0,     z0,     extScale * (1.0 - fx) * (1.0 - fy) * (1.0 - fz), alb);
  addVoxel(x0 + 1, y0,     z0,     extScale * fx         * (1.0 - fy) * (1.0 - fz), alb);
  addVoxel(x0,     y0 + 1, z0,     extScale * (1.0 - fx) * fy         * (1.0 - fz), alb);
  addVoxel(x0 + 1, y0 + 1, z0,     extScale * fx         * fy         * (1.0 - fz), alb);
  addVoxel(x0,     y0,     z0 + 1, extScale * (1.0 - fx) * (1.0 - fy) * fz,         alb);
  addVoxel(x0 + 1, y0,     z0 + 1, extScale * fx         * (1.0 - fy) * fz,         alb);
  addVoxel(x0,     y0 + 1, z0 + 1, extScale * (1.0 - fx) * fy         * fz,         alb);
  addVoxel(x0 + 1, y0 + 1, z0 + 1, extScale * fx         * fy         * fz,         alb);
}
`;

export const SHADER_VOL_SUN_MARCH = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> volAccum: array<u32>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSamp: sampler_comparison;
@group(0) @binding(4) var<storage, read_write> volGridA: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> volExtNorm: array<vec4f>;

fn readSigma(ix: i32, iy: i32, iz: i32) -> f32 {
  if (ix < 0 || ix >= 32 || iy < 0 || iy >= 16 || iz < 0 || iz >= 32) { return 0.0; }
  let base = u32((iy * 32 + iz) * 32 + ix) * 4u;
  return min(f32(volAccum[base]) / 1024.0, 6.5);
}

@compute @workgroup_size(8, 4, 4)
fn csVolSunMarch(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 16u || gid.z >= 32u) { return; }
  let vIdx = (gid.y * 32u + gid.z) * 32u + gid.x;
  let base = vIdx * 4u;

  let extRaw = f32(volAccum[base + 0u]) / 1024.0;
  let sigmaT = min(extRaw, 6.5);
  var scAlb = vec3f(0.82, 0.85, 0.88);
  if (extRaw > 0.001) {
    let rS = f32(volAccum[base + 1u]) / 1024.0;
    let gS = f32(volAccum[base + 2u]) / 1024.0;
    let bS = f32(volAccum[base + 3u]) / 1024.0;
    scAlb = clamp(vec3f(rS, gS, bS) / extRaw, vec3f(0.08), vec3f(0.96));
  }
  volExtNorm[vIdx] = vec4f(scAlb, sigmaT);

  let dx = u.volMin_dx.w;
  let wp = u.volMin_dx.xyz + (vec3f(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3f(0.5)) * dx;
  let sunDir = u.sunDir_int.xyz;

  // March along sunDir through 32x16x32 grid for volumetric self-shadowing
  var tau = 0.0;
  let stepLen = dx * 0.88;
  for (var s = 1; s <= 22; s = s + 1) {
    let sp = wp + sunDir * (f32(s) * stepLen);
    let gc = (sp - u.volMin_dx.xyz) / dx;
    let ix = i32(floor(gc.x));
    let iy = i32(floor(gc.y));
    let iz = i32(floor(gc.z));
    if (ix < 0 || ix >= 32 || iy < 0 || iy >= 16 || iz < 0 || iz >= 32) { break; }
    tau += readSigma(ix, iy, iz) * stepLen * 0.92;
  }
  let volSunT = exp(-tau);
  let solidVis = sampleShadowPoint(wp, shadowTex, shadowSamp, u);

  // Direct in-scattered sunlight + warm bronze basin bounce glow + mossy bounce
  let sunRad = u.sunCol_bias.rgb * u.sunDir_int.w;
  let directIn = sunRad * solidVis * volSunT * scAlb * (1.0 - exp(-sigmaT * dx * 1.45)) * 0.36;

  // Warm sunlit bronze & sunlit sandstone courtyard floor bounce emission
  let dFountain = length(wp - vec3f(0.0, 2.0, 0.0));
  let bronzeWarm = vec3f(1.0, 0.62, 0.26) * (0.20 / (1.0 + dFountain * dFountain * 0.36));
  let floorWarm = vec3f(0.68, 0.56, 0.40) * exp(-max(wp.y, 0.0) * 0.70) * 0.10 * volSunT;
  let mossRingD = abs(length(wp.xz) - 3.2) + abs(wp.y - 1.15);
  let mossBounce = vec3f(0.22, 0.54, 0.14) * exp(-mossRingD * 0.85) * 0.15 * volSunT;

  volGridA[vIdx] = vec4f(directIn + bronzeWarm + floorWarm + mossBounce, volSunT);
}
`;

export const SHADER_VOL_BOUNCE = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> volSrc: array<vec4f>;
@group(0) @binding(2) var<storage, read> volExtNorm: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> volDst: array<vec4f>;

fn idx3(ix: i32, iy: i32, iz: i32) -> u32 {
  let cx = clamp(ix, 0, 31);
  let cy = clamp(iy, 0, 15);
  let cz = clamp(iz, 0, 31);
  return u32((cy * 32 + cz) * 32 + cx);
}

@compute @workgroup_size(8, 4, 4)
fn csVolBounce(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 32u || gid.y >= 16u || gid.z >= 32u) { return; }
  let ix = i32(gid.x);
  let iy = i32(gid.y);
  let iz = i32(gid.z);
  let vIdx = idx3(ix, iy, iz);

  let selfVal = volSrc[vIdx];
  let extInfo = volExtNorm[vIdx];
  let scAlb = extInfo.rgb;
  let sigma = extInfo.a;
  let atten = exp(-sigma * u.volMin_dx.w * 0.45);

  // 6-neighbor isotropic multi-bounce diffusion
  var nbr = vec3f(0.0);
  nbr += volSrc[idx3(ix - 1, iy, iz)].rgb;
  nbr += volSrc[idx3(ix + 1, iy, iz)].rgb;
  nbr += volSrc[idx3(ix, iy - 1, iz)].rgb;
  nbr += volSrc[idx3(ix, iy + 1, iz)].rgb;
  nbr += volSrc[idx3(ix, iy, iz - 1)].rgb;
  nbr += volSrc[idx3(ix, iy, iz + 1)].rgb;
  nbr *= (1.0 / 6.0);

  // Preserve direct sun transmittance in .a while propagating warm multi-bounce scatter in .rgb
  let bounced = mix(selfVal.rgb, selfVal.rgb * 0.52 + nbr * scAlb * (0.58 * atten + 0.24), 0.72);
  volDst[vIdx] = vec4f(bounced, selfVal.a);
}
`;

// ============================================================
// 3. UNIFIED WAVE-PACKET PIPELINE (ALL 4 REGIMES IN ONE PASS!)
// ============================================================
export const SHADER_WP_PROJECT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read_write> projPkts: array<ProjPkt>;
@group(0) @binding(3) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> counters: Counters;

@compute @workgroup_size(256)
fn csWpProject(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = u32(u.sceneOpt.x);
  if (idx >= nPkts) { return; }

  let pkt = pkts[idx];
  let st = evalPacketAnim(pkt, u);
  if (st.alphaEff <= 0.004) { return; }

  let boundR = max(st.radU, st.radV);
  if (!sphereInFrustum(st.wp, boundR * 1.45, u)) { return; }

  var sx = 0.0;
  var sy = 0.0;
  var zSort = 0.0;
  var boundPx = 0.0;
  var axOut = vec4f(0.0);
  var effAlpha = st.alphaEff;

  if (st.regime == 0u) {
    // Opaque planar quad wave packet: exact backface test + 4-corner near-clipped screen AABB!
    if (dot(u.camPos_tanX.xyz - st.wp, st.axis) < -1e-3) { return; }
    let qb = quadBasisFromNormal(st.axis, pkt.aux_flags.y);
    let uVec = qb[0] * st.radU;
    let vVec = qb[1] * st.radV;
    var cs = array<vec3f, 4>(
      st.wp - uVec - vVec,
      st.wp + uVec - vVec,
      st.wp + uVec + vVec,
      st.wp - uVec + vVec
    );
    var zs = array<f32, 4>(
      dot(cs[0] - u.camPos_tanX.xyz, u.camFwd_far.xyz),
      dot(cs[1] - u.camPos_tanX.xyz, u.camFwd_far.xyz),
      dot(cs[2] - u.camPos_tanX.xyz, u.camFwd_far.xyz),
      dot(cs[3] - u.camPos_tanX.xyz, u.camFwd_far.xyz)
    );
    let nearZ = u.camUp_near.w;
    let zMin = min(min(zs[0], zs[1]), min(zs[2], zs[3]));
    let zMax = max(max(zs[0], zs[1]), max(zs[2], zs[3]));
    if (zMax <= nearZ + 1e-3 || zMin >= u.camFwd_far.w) { return; }

    var minX = 1e9; var maxX = -1e9;
    var minY = 1e9; var maxY = -1e9;
    for (var e = 0u; e < 4u; e = e + 1u) {
      let eNext = (e + 1u) & 3u;
      let za = zs[e];
      let zb = zs[eNext];
      if (za >= nearZ) {
        let cp = mulVP(u, cs[e]);
        if (cp.w > 1e-4) {
          let px = (cp.x / cp.w * 0.5 + 0.5) * u.view.x;
          let py = (0.5 - cp.y / cp.w * 0.5) * u.view.y;
          minX = min(minX, px); maxX = max(maxX, px);
          minY = min(minY, py); maxY = max(maxY, py);
        }
      }
      if ((za < nearZ && zb >= nearZ) || (za >= nearZ && zb < nearZ)) {
        let tClip = (nearZ - za) / (zb - za);
        let pClip = mix(cs[e], cs[eNext], tClip);
        let cp = mulVP(u, pClip);
        if (cp.w > 1e-4) {
          let px = (cp.x / cp.w * 0.5 + 0.5) * u.view.x;
          let py = (0.5 - cp.y / cp.w * 0.5) * u.view.y;
          minX = min(minX, px); maxX = max(maxX, px);
          minY = min(minY, py); maxY = max(maxY, py);
        }
      }
    }
    if (minX > maxX || maxX < 0.0 || minX >= u.view.x || maxY < 0.0 || minY >= u.view.y) { return; }
    let cMinX = max(minX - 1.0, 0.0);
    let cMaxX = min(maxX + 1.0, u.view.x);
    let cMinY = max(minY - 1.0, 0.0);
    let cMaxY = min(maxY + 1.0, u.view.y);
    sx = 0.5 * (cMinX + cMaxX);
    sy = 0.5 * (cMinY + cMaxY);
    boundPx = max(0.5 * (cMaxX - cMinX), 0.5 * (cMaxY - cMinY)) + 1.0;
    zSort = max(zMin, nearZ);
    axOut = vec4f(st.radU, st.radV, pkt.aux_flags.y, 0.0);
  } else {
    let vz = dot(st.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
    if (vz < u.camUp_near.w * 1.05 || vz > u.camFwd_far.w) { return; }
    let clipP = mulVP(u, st.wp);
    if (clipP.w <= 1e-4) { return; }
    let ndcP = clipP.xy / clipP.w;
    sx = (ndcP.x * 0.5 + 0.5) * u.view.x;
    sy = (0.5 - ndcP.y * 0.5) * u.view.y;
    zSort = vz;

    // Centered 2D screen derivative of world quad axes (matches triangle quad geometry!)
    let axes = worldQuadAxes(st, u);
    let cUp = mulVP(u, st.wp + axes[0]);
    let cUm = mulVP(u, st.wp - axes[0]);
    let cVp = mulVP(u, st.wp + axes[1]);
    let cVm = mulVP(u, st.wp - axes[1]);
    if (cUp.w <= 1e-4 || cUm.w <= 1e-4 || cVp.w <= 1e-4 || cVm.w <= 1e-4) { return; }
    let sUp = vec2f((cUp.x / cUp.w * 0.5 + 0.5) * u.view.x, (0.5 - cUp.y / cUp.w * 0.5) * u.view.y);
    let sUm = vec2f((cUm.x / cUm.w * 0.5 + 0.5) * u.view.x, (0.5 - cUm.y / cUm.w * 0.5) * u.view.y);
    let sVp = vec2f((cVp.x / cVp.w * 0.5 + 0.5) * u.view.x, (0.5 - cVp.y / cVp.w * 0.5) * u.view.y);
    let sVm = vec2f((cVm.x / cVm.w * 0.5 + 0.5) * u.view.x, (0.5 - cVm.y / cVm.w * 0.5) * u.view.y);
    var axU = 0.5 * (sUp - sUm);
    var axV = 0.5 * (sVp - sVm);
    let origLenU = length(axU);
    let origLenV = length(axV);
    var newLenU = origLenU;
    var newLenV = origLenV;
    // Area-conserving EWA pre-filter clamp for sub-pixel fibers (matches 4x SSAA coverage & kills shimmer!)
    let minFoot = 0.55;
    if (origLenU < minFoot && origLenV < minFoot) {
      axU = vec2f(minFoot, 0.0);
      axV = vec2f(0.0, minFoot);
      newLenU = minFoot;
      newLenV = minFoot;
    } else if (origLenU < minFoot) {
      var perp = vec2f(-axV.y, axV.x) / max(origLenV, 1e-4);
      if (dot(perp, axU) < 0.0) { perp = -perp; }
      axU = perp * minFoot;
      newLenU = minFoot;
    } else if (origLenV < minFoot) {
      var perp = vec2f(-axU.y, axU.x) / max(origLenU, 1e-4);
      if (dot(perp, axV) < 0.0) { perp = -perp; }
      axV = perp * minFoot;
      newLenV = minFoot;
    }
    let areaScale = (origLenU / max(newLenU, 1e-4)) * (origLenV / max(newLenV, 1e-4));
    effAlpha = st.alphaEff * clamp(areaScale, 0.0, 1.0);
    if (effAlpha <= 0.002) { return; }
    boundPx = min(length(axU) + length(axV) + 0.75, 280.0);
    axOut = vec4f(axU.x, axU.y, axV.x, axV.y);
    if (sx + boundPx < 0.0 || sx - boundPx >= u.view.x || sy + boundPx < 0.0 || sy - boundPx >= u.view.y) {
      return;
    }
  }

  let slot = atomicAdd(&counters.activePkts, 1u);
  if (slot >= nPkts) { return; }

  if (st.regime == 0u) { atomicAdd(&counters.regCount0, 1u); }
  else if (st.regime == 1u) { atomicAdd(&counters.regCount1, 1u); }
  else if (st.regime == 2u) { atomicAdd(&counters.regCount2, 1u); }
  else { atomicAdd(&counters.regCount3, 1u); }

  var pp: ProjPkt;
  pp.scr_z_r = vec4f(sx, sy, zSort, boundPx);
  pp.axU_axV = axOut;
  pp.wp_alpha = vec4f(st.wp, effAlpha);
  pp.norm_rgh = vec4f(st.axis, st.rough);
  pp.alb_tag = vec4f(pkt.alb_alpha.rgb, pkt.aux_flags.w);
  projPkts[slot] = pp;

  let tilesX = i32(u.view.z);
  let tilesY = i32(u.view.w);
  let tx0 = clamp(i32(floor((sx - boundPx) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + boundPx) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - boundPx) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + boundPx) * 0.0625)), 0, tilesY - 1);

  for (var ty = ty0; ty <= ty1; ty = ty + 1) {
    let rowBase = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx = tx + 1) {
      atomicAdd(&tileCounts[u32(rowBase + tx)], 1u);
    }
  }
}
`;

export const SHADER_WP_SCAN = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursor: array<u32>;

var<workgroup> shSums: array<u32, 256>;
var<workgroup> shNumTiles: u32;

@compute @workgroup_size(256)
fn csWpScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid == 0u) {
    shNumTiles = u32(u.view.z) * u32(u.view.w);
  }
  workgroupBarrier();
  let nTiles = workgroupUniformLoad(&shNumTiles);
  let perT = (nTiles + 255u) / 256u;
  let startI = tid * perT;
  let endI = min(startI + perT, nTiles);

  var localSum = 0u;
  for (var i = startI; i < endI; i = i + 1u) {
    localSum += tileCounts[i];
  }
  shSums[tid] = localSum;
  workgroupBarrier();

  for (var stride = 1u; stride < 256u; stride = stride << 1u) {
    var addVal = 0u;
    if (tid >= stride) {
      addVal = shSums[tid - stride];
    }
    workgroupBarrier();
    shSums[tid] += addVal;
    workgroupBarrier();
  }

  let prevIdx = select(0u, tid - 1u, (tid > 0u));
  let baseOff = select(0u, shSums[prevIdx], (tid > 0u));
  var cur = baseOff;
  for (var i = startI; i < endI; i = i + 1u) {
    tileOffsets[i] = cur;
    tileCursor[i] = cur;
    cur += tileCounts[i];
  }
}
`;

export const SHADER_WP_BIN = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read_write> tileCursor: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileRefs: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: Counters;

@compute @workgroup_size(256)
fn csWpBin(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nPkts = u32(u.sceneOpt.x);
  let activeN = min(atomicLoad(&counters.activePkts), nPkts);
  if (idx >= activeN) { return; }

  let p = projPkts[idx].scr_z_r;
  let sx = p.x;
  let sy = p.y;
  let r = p.w;
  let tilesX = i32(u.view.z);
  let tilesY = i32(u.view.w);
  let tx0 = clamp(i32(floor((sx - r) * 0.0625)), 0, tilesX - 1);
  let tx1 = clamp(i32(floor((sx + r) * 0.0625)), 0, tilesX - 1);
  let ty0 = clamp(i32(floor((sy - r) * 0.0625)), 0, tilesY - 1);
  let ty1 = clamp(i32(floor((sy + r) * 0.0625)), 0, tilesY - 1);
  let maxRefs = u32(u.sceneOpt.z);

  for (var ty = ty0; ty <= ty1; ty = ty + 1) {
    let rowBase = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx = tx + 1) {
      let slot = atomicAdd(&tileCursor[u32(rowBase + tx)], 1u);
      if (slot < maxRefs) {
        tileRefs[slot] = idx;
      } else {
        atomicAdd(&counters.overflowRefs, 1u);
      }
    }
  }
}
`;

export const SHADER_WP_RESOLVE = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> projPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> tileCounts: array<u32>;
@group(0) @binding(4) var<storage, read> tileRefs: array<u32>;
@group(0) @binding(5) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSamp: sampler_comparison;
@group(0) @binding(8) var outTex: texture_storage_2d<rgba16float, write>;

${VOL_SAMPLE_FN}

var<workgroup> shStart: u32;
var<workgroup> shCount: u32;
var<workgroup> shBatchN: u32;
var<workgroup> shSlabTotal: u32;
var<workgroup> shMinZBits: atomic<u32>;
var<workgroup> shMaxZBits: atomic<u32>;
var<workgroup> shTileMinZ: f32;
var<workgroup> shTileMaxZ: f32;
var<workgroup> shAnyAlive: atomic<u32>;
var<workgroup> shSlabHist: array<atomic<u32>, 32>;
var<workgroup> shKeys: array<u32, 256>;
var<workgroup> shVals: array<u32, 256>;
var<workgroup> shPkts: array<ProjPkt, 128>;

fn depthToU16(vz: f32, zMin: f32, zMax: f32) -> u32 {
  let t = clamp((vz - zMin) / max(zMax - zMin, 1e-4), 0.0, 1.0);
  return u32(t * 65534.0 + 0.5);
}

@compute @workgroup_size(16, 16)
fn csWpResolve(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.y * 16u + lid.x;
  let tilesX = u32(u.view.z);
  let tileIdx = wid.y * tilesX + wid.x;
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  let inBounds = (px < w) && (py < h);

  if (tid == 0u) {
    shStart = tileOffsets[tileIdx];
    shCount = tileCounts[tileIdx];
    atomicStore(&shMinZBits, 0x7F7FFFFFu);
    atomicStore(&shMaxZBits, 0u);
  }
  workgroupBarrier();
  let tStart = workgroupUniformLoad(&shStart);
  let tCount = workgroupUniformLoad(&shCount);

  let pxf = f32(px) + 0.5;
  let pyf = f32(py) + 0.5;
  let ndcX = (pxf / u.view.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (pyf / u.view.y) * 2.0;
  let rd = normalize(
    u.camFwd_far.xyz +
    u.camRight_tanY.xyz * (ndcX * u.camPos_tanX.w) +
    u.camUp_near.xyz * (ndcY * u.camRight_tanY.w)
  );
  let bgSky = skyCol(rd, u.sunDir_int.xyz);

  if (tCount == 0u) {
    if (inBounds) {
      textureStore(outTex, vec2u(px, py), vec4f(bgSky, 1.0));
    }
    return;
  }

  let maxRefs = u32(u.sceneOpt.z);
  let scanCap = min(tCount, 8192u);

  // Compute tight per-tile [minZ, maxZ] so 32 depth slabs fit active geometry tightly
  var locMin = 1e9;
  var locMax = 0.0;
  for (var base = 0u; base < scanCap; base = base + 256u) {
    let i = base + tid;
    if (i < scanCap && (tStart + i) < maxRefs) {
      let vz = projPkts[tileRefs[tStart + i]].scr_z_r.z;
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
    shTileMinZ = max(z0 - 0.005, u.camUp_near.w * 0.5);
    shTileMaxZ = max(z1 + 0.01, shTileMinZ + 0.05);
  }
  workgroupBarrier();
  let tileMinZ = workgroupUniformLoad(&shTileMinZ);
  let tileMaxZ = workgroupUniformLoad(&shTileMaxZ);
  let invSpan = 1.0 / max(tileMaxZ - tileMinZ, 1e-4);

  var accumCol = vec3f(0.0);
  var T = 1.0;

  // Exact front-most opaque planar wave-packet hit (deferred flush preserves strict front-to-back order!)
  var hasSolid = false;
  var solidZ = 1e9;
  var solidCol = vec3f(0.0);

  let nSlabs = select(32u, 1u, (tCount <= 256u));

  // Single-pass 32-slab histogram lets us skip empty depth slabs in O(1) with zero global reads
  if (nSlabs > 1u) {
    if (tid < 32u) {
      atomicStore(&shSlabHist[tid], 0u);
    }
    workgroupBarrier();
    for (var base = 0u; base < scanCap; base = base + 256u) {
      let i = base + tid;
      if (i < scanCap && (tStart + i) < maxRefs) {
        let vz = projPkts[tileRefs[tStart + i]].scr_z_r.z;
        let sIdx = min(u32(clamp((vz - tileMinZ) * invSpan, 0.0, 0.999999) * 32.0), 31u);
        atomicAdd(&shSlabHist[sIdx], 1u);
      }
    }
    workgroupBarrier();
  }

  for (var slab = 0u; slab < nSlabs; slab = slab + 1u) {
    let t0 = f32(slab) / f32(nSlabs);
    let t1 = f32(slab + 1u) / f32(nSlabs);
    let zLo = select(mix(tileMinZ, tileMaxZ, t0), 0.0, (nSlabs == 1u));
    let zHi = select(mix(tileMinZ, tileMaxZ, t1) + select(0.0, 0.02, (slab + 1u == nSlabs)), 1e9, (nSlabs == 1u));

    // Flush pending opaque surface once the depth slab has strictly passed behind solidZ
    if (hasSolid && zLo > solidZ + 0.06) {
      accumCol += T * solidCol;
      T = 0.0;
      hasSolid = false;
    }

    var slabTot = tCount;
    if (nSlabs > 1u) {
      if (tid == 0u) {
        shSlabTotal = atomicLoad(&shSlabHist[slab]);
      }
      workgroupBarrier();
      slabTot = workgroupUniformLoad(&shSlabTotal);
      if (slabTot == 0u) { continue; }
    }

    if (tid == 0u) {
      atomicStore(&shAnyAlive, 0u);
    }
    workgroupBarrier();
    if (inBounds && T > 0.004) {
      atomicStore(&shAnyAlive, 1u);
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&shAnyAlive) == 0u) {
      break;
    }

    // Deterministic depth-interval sub-slabs when a dense slab exceeds 256 packets (zero duplicate/drop races!)
    let nSub = select(1u, min((slabTot + 191u) / 192u, 8u), (nSlabs > 1u && slabTot > 256u));

    for (var sub = 0u; sub < nSub; sub = sub + 1u) {
      let zSubLo = select(zLo, mix(zLo, zHi, f32(sub) / f32(nSub)), (nSub > 1u));
      let zSubHi = select(zHi, mix(zLo, zHi, f32(sub + 1u) / f32(nSub)), (nSub > 1u));

      if (sub > 0u) {
        if (hasSolid && zSubLo > solidZ + 0.06) {
          accumCol += T * solidCol;
          T = 0.0;
          hasSolid = false;
        }
        if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
        workgroupBarrier();
        if (inBounds && T > 0.004) { atomicStore(&shAnyAlive, 1u); }
        workgroupBarrier();
        if (workgroupUniformLoad(&shAnyAlive) == 0u) { break; }
      }

      if (nSlabs == 1u) {
        if (tid < tCount && (tStart + tid) < maxRefs) {
          let pktId = tileRefs[tStart + tid];
          let vz = projPkts[pktId].scr_z_r.z;
          shKeys[tid] = (depthToU16(vz, tileMinZ, tileMaxZ) << 16u) | tid;
          shVals[tid] = pktId;
        } else {
          shKeys[tid] = 0xFFFFFFFFu;
          shVals[tid] = 0u;
        }
        if (tid == 0u) { shBatchN = min(tCount, 256u); }
        workgroupBarrier();
      } else {
        shKeys[tid] = 0xFFFFFFFFu;
        shVals[tid] = 0u;
        if (tid == 0u) { atomicStore(&shAnyAlive, 0u); }
        workgroupBarrier();

        for (var base = 0u; base < scanCap; base = base + 256u) {
          let i = base + tid;
          if (i < scanCap && (tStart + i) < maxRefs) {
            let pktId = tileRefs[tStart + i];
            let vz = projPkts[pktId].scr_z_r.z;
            if (vz >= zSubLo && vz < zSubHi) {
              let slot = atomicAdd(&shAnyAlive, 1u);
              if (slot < 256u) {
                shKeys[slot] = (depthToU16(vz, zSubLo, zSubHi) << 16u) | slot;
                shVals[slot] = pktId;
              }
            }
          }
        }
        workgroupBarrier();
        if (tid == 0u) {
          shBatchN = min(atomicLoad(&shAnyAlive), 256u);
        }
        workgroupBarrier();
      }

      let batchN = workgroupUniformLoad(&shBatchN);
      if (batchN == 0u) { continue; }

      // Parallel 256-element Bitonic sort front-to-back in shared memory
      for (var k = 2u; k <= 256u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
          let ixj = tid ^ j;
          if (ixj > tid) {
            let aK = shKeys[tid];
            let bK = shKeys[ixj];
            let asc = ((tid & k) == 0u);
            let doSwap = select((aK < bK), (aK > bK), asc);
            if (doSwap) {
              shKeys[tid] = bK;
              shKeys[ixj] = aK;
              let aV = shVals[tid];
              shVals[tid] = shVals[ixj];
              shVals[ixj] = aV;
            }
          }
          workgroupBarrier();
        }
      }

      // Process sorted batch in 128-packet shared-memory chunks (keeps workgroup storage <= 16 KB!)
      for (var chunk = 0u; chunk < batchN; chunk = chunk + 128u) {
        let chunkN = min(batchN - chunk, 128u);
        if (tid < chunkN) {
          shPkts[tid] = projPkts[shVals[chunk + tid]];
        }
        workgroupBarrier();

        // Unified front-to-back analytic transmittance compositing across ALL 4 regimes!
        if (inBounds && T > 0.004) {
          for (var i = 0u; i < chunkN; i = i + 1u) {
            let pkt = shPkts[i];
            let vz = pkt.scr_z_r.z;
            let tagU = u32(pkt.alb_tag.w + 0.5);
            let regime = tagU & 3u;
            let matId = (tagU >> 2u) & 7u;

            // Flush pending opaque surface once sorted stream has strictly passed solidZ
            if (hasSolid && vz > solidZ + 0.06) {
              accumCol += T * solidCol;
              T = 0.0;
              hasSolid = false;
              break;
            }

            let dx = pxf - pkt.scr_z_r.x;
            let dy = pyf - pkt.scr_z_r.y;
            let br = pkt.scr_z_r.w;

            if (regime == 0u) {
              // Exact planar quad wave-packet ray intersection (crisp edges, zero circular bloat!)
              if (abs(dx) > br || abs(dy) > br) { continue; }
              let wn = pkt.norm_rgh.xyz;
              let denom = dot(rd, wn);
              if (denom >= -1e-5) { continue; }
              let tHit = dot(pkt.wp_alpha.xyz - u.camPos_tanX.xyz, wn) / denom;
              if (tHit <= u.camUp_near.w) { continue; }
              let hp = u.camPos_tanX.xyz + rd * tHit;
              let hitZ = dot(hp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
              if (hasSolid && hitZ >= solidZ) { continue; }
              let qb = quadBasisFromNormal(wn, pkt.axU_axV.z);
              let off = hp - pkt.wp_alpha.xyz;
              let lu = dot(off, qb[0]) / max(pkt.axU_axV.x, 1e-5);
              let lv = dot(off, qb[1]) / max(pkt.axU_axV.y, 1e-5);
              if (abs(lu) > 1.015 || abs(lv) > 1.015) { continue; }

              let sunVis = sampleShadowPCF(hp, wn, shadowTex, shadowSamp, u);
              let volVal = sampleVolGrid(hp, u);
              solidCol = shadeUnifiedMatter(
                hp, wn, rd, vec2f(0.0),
                pkt.alb_tag.rgb, pkt.norm_rgh.w, 0u, matId,
                sunVis, volVal, u
              );
              solidZ = hitZ;
              hasSolid = true;
            } else {
              if (hasSolid && vz >= solidZ) { continue; }
              if (dx * dx + dy * dy >= br * br) { continue; }

              // Exact 2x2 inverse of projected screen ellipse basis (matches triangle quad UV!)
              let axU = pkt.axU_axV.xy;
              let axV = pkt.axU_axV.zw;
              let det = axU.x * axV.y - axU.y * axV.x;
              var uvLoc = vec2f(0.0);
              var r2 = 0.0;
              if (abs(det) > 1e-4) {
                let invDet = 1.0 / det;
                uvLoc = vec2f((dx * axV.y - dy * axV.x) * invDet, (axU.x * dy - axU.y * dx) * invDet);
                r2 = dot(uvLoc, uvLoc);
              } else {
                r2 = (dx * dx + dy * dy) / max(br * br, 1.0);
                uvLoc = vec2f(dx, dy) / max(br, 1.0);
              }
              if (r2 >= 1.0) { continue; }

              let kRad = 1.0 - r2;
              let cov = clamp(pkt.wp_alpha.w * kRad * kRad, 0.0, 0.99);
              if (cov <= 0.002) { continue; }

              let tPl = vz / max(dot(rd, u.camFwd_far.xyz), 0.15);
              let evalWp = u.camPos_tanX.xyz + rd * tPl;
              let sunVis = sampleShadowPoint(evalWp, shadowTex, shadowSamp, u);
              let volVal = sampleVolGrid(evalWp, u);
              let shaded = shadeUnifiedMatter(
                evalWp, pkt.norm_rgh.xyz, rd, uvLoc,
                pkt.alb_tag.rgb, pkt.norm_rgh.w, regime, matId,
                sunVis, volVal, u
              );
              accumCol += T * cov * shaded;
              T *= (1.0 - cov);
              if (T < 0.004) { break; }
            }
          }
        }
        workgroupBarrier();
      }
    }
  }

  if (inBounds) {
    var outCol = accumCol;
    if (hasSolid && T > 0.004) {
      outCol += T * solidCol;
      T = 0.0;
    }
    outCol += T * bgSky;
    textureStore(outTex, vec2u(px, py), vec4f(outCol, 1.0));
  }
}
`;

// ============================================================
// 4. SKY BACKGROUND FOR TRIANGLE PASSES
// ============================================================
export const SHADER_SKY_BG = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
};

@group(0) @binding(0) var<uniform> u: SimU;

@vertex
fn vsSky(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.999999, 1.0);
  vo.ndc = pts[vid];
  return vo;
}

@fragment
fn fsSky(fi: VOut) -> @location(0) vec4f {
  let rd = normalize(
    u.camFwd_far.xyz +
    u.camRight_tanY.xyz * (fi.ndc.x * u.camPos_tanX.w) +
    u.camUp_near.xyz * (fi.ndc.y * u.camRight_tanY.w)
  );
  return vec4f(skyCol(rd, u.sunDir_int.xyz), 1.0);
}
`;

// ============================================================
// 5. TRIANGLE OPAQUE PASS (Stone & Bronze Core — Shared by All Tri Baselines & GT)
// ============================================================
export const SHADER_TRI_OPAQUE = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

struct VIn {
  @location(0) pos: vec3f,
  @location(1) norm: vec3f,
  @location(2) alb_rgh: vec4f, // rgb: linear albedo, w: roughness
  @location(3) matF: f32,      // 0 = stone, 1 = bronze
};

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) alb_rgh: vec4f,
  @location(3) @interpolate(flat) matId: u32,
};

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSamp: sampler_comparison;

${VOL_SAMPLE_FN}

@vertex
fn vsTriOpaque(vi: VIn) -> VOut {
  var vo: VOut;
  vo.pos = mulVP(u, vi.pos);
  vo.wp = vi.pos;
  vo.wn = vi.norm;
  vo.alb_rgh = vi.alb_rgh;
  vo.matId = u32(vi.matF + 0.5);
  return vo;
}

@fragment
fn fsTriOpaque(fi: VOut) -> @location(0) vec4f {
  let rd = safeNorm(fi.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
  let wn = safeNorm(fi.wn, vec3f(0.0, 1.0, 0.0));
  let sunVis = sampleShadowPCF(fi.wp, wn, shadowTex, shadowSamp, u);
  let volVal = sampleVolGrid(fi.wp, u);
  let col = shadeUnifiedMatter(
    fi.wp, wn, rd, vec2f(0.0),
    fi.alb_rgh.rgb, fi.alb_rgh.w, 0u, fi.matId,
    sunVis, volVal, u
  );
  return vec4f(col, 1.0);
}
`;

// ============================================================
// 6. SHARED TRANSLUCENT TRIANGLE VERTEX SHADER (2-Tri Quads for Regimes 1, 2, 3)
// ============================================================
const TRI_TRANS_VS_BLOCK = /* wgsl */`
struct TransVOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) axis_rgh: vec4f,
  @location(2) alb_alpha: vec4f,
  @location(3) uv_vz: vec3f,
  @location(4) @interpolate(flat) tagU: u32,
};

@vertex
fn vsTriTrans(@builtin(vertex_index) vid: u32) -> TransVOut {
  let localQuad = vid / 6u;
  let corner = vid % 6u;
  let pktIdx = u32(u.peelOpt.w + 0.5) + localQuad;
  let pkt = pkts[pktIdx];
  let st = evalPacketAnim(pkt, u);

  var qOff = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0), vec2f( 1.0,  1.0), vec2f(-1.0,  1.0)
  );
  let uv = qOff[corner];
  let axes = worldQuadAxes(st, u);
  let cornerWp = st.wp + axes[0] * uv.x + axes[1] * uv.y;
  let clipP = mulVP(u, cornerWp);
  let vz = dot(cornerWp - u.camPos_tanX.xyz, u.camFwd_far.xyz);

  var vo: TransVOut;
  vo.pos = clipP;
  vo.wp = cornerWp;
  vo.axis_rgh = vec4f(st.axis, st.rough);
  vo.alb_alpha = vec4f(pkt.alb_alpha.rgb, st.alphaEff);
  vo.uv_vz = vec3f(uv.x, uv.y, vz);
  vo.tagU = u32(pkt.aux_flags.w + 0.5);
  return vo;
}
`;

// ============================================================
// 7. BASELINE A: TRI ALPHA-TEST CUTOUT MOSS + UNSORTED SPRAY/MIST
// ============================================================
export const SHADER_TRI_ALPHATEST = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSamp: sampler_comparison;

${VOL_SAMPLE_FN}

${TRI_TRANS_VS_BLOCK}

@fragment
fn fsAlphaTestCutout(fi: TransVOut) -> @location(0) vec4f {
  let regime = fi.tagU & 3u;
  if (regime != 1u) { discard; } // Only moss/ferns are alpha-tested cutout
  let r2 = dot(fi.uv_vz.xy, fi.uv_vz.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = fi.alb_alpha.w * kRad * kRad;
  // Standard game-engine binary alpha-test threshold (exposes harsh cutout + shimmer!)
  if (cov < u.scoreOpt.w) { discard; }

  let rd = safeNorm(fi.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
  let sunVis = sampleShadowPoint(fi.wp, shadowTex, shadowSamp, u);
  let volVal = sampleVolGrid(fi.wp, u);
  let matId = (fi.tagU >> 2u) & 7u;
  let col = shadeUnifiedMatter(
    fi.wp, fi.axis_rgh.xyz, rd, fi.uv_vz.xy,
    fi.alb_alpha.rgb, fi.axis_rgh.w, regime, matId,
    sunVis, volVal, u
  );
  return vec4f(col, 1.0);
}

@fragment
fn fsUnsortedBlend(fi: TransVOut) -> @location(0) vec4f {
  let regime = fi.tagU & 3u;
  if (regime <= 1u) { discard; } // Spray & mist only (moss already alpha-tested)
  let r2 = dot(fi.uv_vz.xy, fi.uv_vz.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let rd = safeNorm(fi.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
  let sunVis = sampleShadowPoint(fi.wp, shadowTex, shadowSamp, u);
  let volVal = sampleVolGrid(fi.wp, u);
  let matId = (fi.tagU >> 2u) & 7u;
  let col = shadeUnifiedMatter(
    fi.wp, fi.axis_rgh.xyz, rd, fi.uv_vz.xy,
    fi.alb_alpha.rgb, fi.axis_rgh.w, regime, matId,
    sunVis, volVal, u
  );
  return vec4f(col, cov);
}
`;

// ============================================================
// 8. BASELINE B: SINGLE-PASS WBOIT (McGuire & Bavoil 2013)
// ============================================================
export const SHADER_TRI_WBOIT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSamp: sampler_comparison;

${VOL_SAMPLE_FN}

${TRI_TRANS_VS_BLOCK}

struct WboitOut {
  @location(0) accum: vec4f,
  @location(1) reveal: vec4f,
};

@fragment
fn fsWboit(fi: TransVOut) -> WboitOut {
  let r2 = dot(fi.uv_vz.xy, fi.uv_vz.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let regime = fi.tagU & 3u;
  let matId = (fi.tagU >> 2u) & 7u;
  let rd = safeNorm(fi.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
  let sunVis = sampleShadowPoint(fi.wp, shadowTex, shadowSamp, u);
  let volVal = sampleVolGrid(fi.wp, u);
  let col = shadeUnifiedMatter(
    fi.wp, fi.axis_rgh.xyz, rd, fi.uv_vz.xy,
    fi.alb_alpha.rgb, fi.axis_rgh.w, regime, matId,
    sunVis, volVal, u
  );

  // Calibrated McGuire & Bavoil (2013) Eq. 9 depth weight for courtyard depth range [0.5 .. 22 m]
  let vz = max(fi.uv_vz.z, 0.15);
  let z2 = (vz * 0.22) * (vz * 0.22);
  let z6 = (vz * 0.065) * (vz * 0.065);
  let z6p = z6 * z6 * z6;
  let w = cov * clamp(10.0 / (1e-5 + z2 + z6p), 0.01, 240.0);

  var outW: WboitOut;
  outW.accum = vec4f(col * cov * w, cov * w);
  outW.reveal = vec4f(cov, cov, cov, cov);
  return outW;
}
`;

export const SHADER_WBOIT_COMPOSITE = /* wgsl */`
struct VOut {
  @builtin(position) pos: vec4f,
};

@group(0) @binding(0) var accumTex: texture_2d<f32>;
@group(0) @binding(1) var revealTex: texture_2d<f32>;
@group(0) @binding(2) var opaqueTex: texture_2d<f32>;

@vertex
fn vsFull(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.0, 1.0);
  return vo;
}

@fragment
fn fsWboitComp(fi: VOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  let acc = textureLoad(accumTex, pix, 0);
  let rev = clamp(textureLoad(revealTex, pix, 0).r, 0.0, 1.0);
  let bg = textureLoad(opaqueTex, pix, 0).rgb;
  let avgCol = acc.rgb / max(acc.a, 1e-4);
  let resCol = avgCol * (1.0 - rev) + bg * rev;
  return vec4f(resCol, 1.0);
}
`;

// ============================================================
// 9. BASELINE C & D & GT: EXACT K-LAYER DEPTH PEELING OIT (8 / 16 / 32 Layers)
// ============================================================
export const SHADER_TRI_PEEL = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var<storage, read> volGrid: array<vec4f>;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSamp: sampler_comparison;
@group(0) @binding(5) var opaqueDepthTex: texture_depth_2d;
@group(0) @binding(6) var prevDepthTex: texture_depth_2d;
@group(1) @binding(0) var<uniform> peelLayerU: vec4f;

${VOL_SAMPLE_FN}

${TRI_TRANS_VS_BLOCK}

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

  let r2 = dot(fi.uv_vz.xy, fi.uv_vz.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  let cov = clamp(fi.alb_alpha.w * kRad * kRad, 0.0, 0.99);
  if (cov <= 0.002) { discard; }

  let regime = fi.tagU & 3u;
  let matId = (fi.tagU >> 2u) & 7u;
  let rd = safeNorm(fi.wp - u.camPos_tanX.xyz, u.camFwd_far.xyz);
  let sunVis = sampleShadowPoint(fi.wp, shadowTex, shadowSamp, u);
  let volVal = sampleVolGrid(fi.wp, u);
  let col = shadeUnifiedMatter(
    fi.wp, fi.axis_rgh.xyz, rd, fi.uv_vz.xy,
    fi.alb_alpha.rgb, fi.axis_rgh.w, regime, matId,
    sunVis, volVal, u
  );
  // Premultiplied alpha for exact front-to-back UNDER blending!
  return vec4f(col * cov, cov);
}
`;

export const SHADER_PEEL_BLEND = /* wgsl */`
struct VOut {
  @builtin(position) pos: vec4f,
};

@group(0) @binding(0) var layerTex: texture_2d<f32>;

@vertex
fn vsFull(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.0, 1.0);
  return vo;
}

@fragment
fn fsPeelBlend(fi: VOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  return textureLoad(layerTex, pix, 0);
}
`;

export const SHADER_PEEL_COMPOSITE = /* wgsl */`
struct VOut {
  @builtin(position) pos: vec4f,
};

@group(0) @binding(0) var peelAccumTex: texture_2d<f32>;
@group(0) @binding(1) var opaqueTex: texture_2d<f32>;

@vertex
fn vsFull(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.0, 1.0);
  return vo;
}

@fragment
fn fsPeelComp(fi: VOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  let acc = textureLoad(peelAccumTex, pix, 0);
  let bg = textureLoad(opaqueTex, pix, 0).rgb;
  let T = clamp(1.0 - acc.a, 0.0, 1.0);
  return vec4f(acc.rgb + T * bg, 1.0);
}
`;

// ============================================================
// 10. EXACT TRANSLUCENT LAYER DEPTH-COMPLEXITY COUNTER & HEATMAP
// ============================================================
export const SHADER_LAYER_COUNT = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var<storage, read> pkts: array<WavePacket>;
@group(0) @binding(2) var opaqueDepthTex: texture_depth_2d;

${TRI_TRANS_VS_BLOCK}

@fragment
fn fsLayerCount(fi: TransVOut) -> @location(0) vec4f {
  let pix = vec2i(i32(fi.pos.x), i32(fi.pos.y));
  let opqZ = textureLoad(opaqueDepthTex, pix, 0);
  if (fi.pos.z >= opqZ) { discard; }
  let r2 = dot(fi.uv_vz.xy, fi.uv_vz.xy);
  if (r2 >= 1.0) { discard; }
  let kRad = 1.0 - r2;
  if (fi.alb_alpha.w * kRad * kRad <= 0.002) { discard; }
  return vec4f(1.0, 0.0, 0.0, 0.0);
}
`;

export const SHADER_HEATMAP_VIS = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var layerCountTex: texture_2d<f32>;
@group(0) @binding(2) var srgbOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csHeatmapVis(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let cnt = textureLoad(layerCountTex, vec2i(i32(gid.x), i32(gid.y)), 0).r;
  let col = depthComplexityColor(cnt);
  textureStore(srgbOut, vec2u(gid.x, gid.y), vec4f(col, 1.0));
}
`;

// ============================================================
// 11. 4x SSAA ACCUMULATOR + ACES TONEMAP + STRATIFIED GPU SCORER + BLIT
// ============================================================
export const SHADER_ACCUM_SSAA = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> accumBuf: array<vec4f>;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csAccumSsaa(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let idx = gid.y * w + gid.x;
  let cur = textureLoad(srcTex, vec2i(i32(gid.x), i32(gid.y)), 0);
  let stepI = u32(u.peelOpt.y + 0.5);
  let totalF = max(u.peelOpt.z, 1.0);
  let sum = select(accumBuf[idx] + cur, cur, (stepI == 0u));
  accumBuf[idx] = sum;
  if (stepI + 1u >= u32(totalF + 0.5)) {
    textureStore(outTex, vec2u(gid.x, gid.y), vec4f(sum.rgb / totalF, 1.0));
  }
}
`;

export const SHADER_TONEMAP = /* wgsl */`
${COMMON_STRUCTS}
${COMMON_HELPERS}
${COMMON_SHADING}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var srgbOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16)
fn csTonemap(@builtin(global_invocation_id) gid: vec3u) {
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let lin = textureLoad(hdrTex, vec2i(i32(gid.x), i32(gid.y)), 0).rgb;
  let outRgb = linToSrgb(acesTonemap(lin * u.shFwd.w));
  textureStore(srgbOut, vec2u(gid.x, gid.y), vec4f(outRgb, 1.0));
}
`;

// Stratified GPU Accuracy, Shimmer & Depth-Complexity Scorer:
// Writes 2 vec4f per 16x16 workgroup into wgScoreBuf (at tileIdx*2 and tileIdx*2+1):
//   scoreMode == 0 (static vs GT):
//     [0] = (sumSqAll, cntAll, sumSqTransGt4, cntTransGt4)
//     [1] = (sumSqHighGe10, cntHighGe10, sumLayers, maxLayers)
//   scoreMode == 1 (temporal shimmer between texA and texB):
//     [0] = (sumSqDeltaLumAll, cntAll, sumSqDeltaLumTransGt4, cntTransGt4)
//     [1] = (sumAbsDeltaLum, 0, 0, 0)
//   scoreMode == 2 (GT 32-layer residual transmittance check):
//     [0] = (sumResidualT, cntGt32, cntAll, maxResidualT)
//     [1] = (sumLayers, cntGt4, cntGe10, maxLayers)
export const SHADER_SCORE = /* wgsl */`
${COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var texGT: texture_2d<f32>;
@group(0) @binding(4) var layerCountTex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> wgScoreBuf: array<vec4f>;

var<workgroup> shSum0: array<vec4f, 256>;
var<workgroup> shSum1: array<vec4f, 256>;

fn luma(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(16, 16)
fn csScore(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.y * 16u + lid.x;
  let w = u32(u.view.x);
  let h = u32(u.view.y);
  let inB = (gid.x > 1u && gid.x + 2u < w && gid.y > 1u && gid.y + 2u < h);
  let scoreMode = u32(u.scoreOpt.x + 0.5);

  var acc0 = vec4f(0.0);
  var acc1 = vec4f(0.0);
  if (inB) {
    let pix = vec2i(i32(gid.x), i32(gid.y));
    let nLay = textureLoad(layerCountTex, pix, 0).r;

    if (scoreMode == 0u) {
      let a = textureLoad(texA, pix, 0).rgb;
      let gtC = textureLoad(texGT, pix, 0).rgb;
      let d = a - gtC;
      let sq = dot(d, d) / 3.0;
      acc0.x = sq;
      acc0.y = 1.0;
      if (nLay > 4.5) {
        acc0.z = sq;
        acc0.w = 1.0;
      }
      if (nLay >= 9.5) {
        acc1.x = sq;
        acc1.y = 1.0;
      }
      acc1.z = nLay;
      acc1.w = nLay;
    } else if (scoreMode == 1u) {
      let la = luma(textureLoad(texA, pix, 0).rgb);
      let lb = luma(textureLoad(texB, pix, 0).rgb);
      let dl = abs(la - lb);
      acc0.x = dl * dl;
      acc0.y = 1.0;
      if (nLay > 4.5) {
        acc0.z = dl * dl;
        acc0.w = 1.0;
      }
      acc1.x = dl;
    } else {
      // scoreMode == 2: texA holds peelAccumTex after 32 peels (a = accumulated alpha)
      let accA = textureLoad(texA, pix, 0).a;
      let remT = clamp(1.0 - accA, 0.0, 1.0);
      let gt32 = select(0.0, 1.0, (nLay > 32.5));
      acc0.x = remT * gt32;
      acc0.y = gt32;
      acc0.z = 1.0;
      acc0.w = remT * gt32;
      acc1.x = nLay;
      acc1.y = select(0.0, 1.0, (nLay > 4.5));
      acc1.z = select(0.0, 1.0, (nLay >= 9.5));
      acc1.w = nLay;
    }
  }
  shSum0[tid] = acc0;
  shSum1[tid] = acc1;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      let s0a = shSum0[tid];
      let s0b = shSum0[tid + stride];
      let s1a = shSum1[tid];
      let s1b = shSum1[tid + stride];
      if (scoreMode == 2u) {
        shSum0[tid] = vec4f(s0a.x + s0b.x, s0a.y + s0b.y, s0a.z + s0b.z, max(s0a.w, s0b.w));
        shSum1[tid] = vec4f(s1a.x + s1b.x, s1a.y + s1b.y, s1a.z + s1b.z, max(s1a.w, s1b.w));
      } else {
        shSum0[tid] = s0a + s0b;
        shSum1[tid] = vec4f(s1a.x + s1b.x, s1a.y + s1b.y, s1a.z + s1b.z, max(s1a.w, s1b.w));
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let tilesX = u32(u.view.z);
    let base = (wid.y * tilesX + wid.x) * 2u;
    wgScoreBuf[base + 0u] = shSum0[0];
    wgScoreBuf[base + 1u] = shSum1[0];
  }
}
`;

export const SHADER_BLIT = /* wgsl */`
${COMMON_STRUCTS}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;

@vertex
fn vsBlit(@builtin(vertex_index) vid: u32) -> VOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var vo: VOut;
  vo.pos = vec4f(pts[vid], 0.0, 1.0);
  vo.uv = vec2f(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5);
  return vo;
}

@fragment
fn fsBlit(fi: VOut) -> @location(0) vec4f {
  let cA = textureSampleLevel(texA, linSamp, fi.uv, 0.0).rgb;
  if (u.scoreOpt.y < 0.5) {
    return vec4f(cA, 1.0);
  }
  let cB = textureSampleLevel(texB, linSamp, fi.uv, 0.0).rgb;
  let sx = u.volDim_split.w;
  var col = select(cB, cA, (fi.uv.x < sx));
  let dxPx = abs(fi.uv.x - sx) * u.view.x;
  if (dxPx < 1.5) {
    col = vec3f(0.96, 0.78, 0.42);
  }
  return vec4f(col, 1.0);
}
`;
