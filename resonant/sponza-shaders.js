// Shaders for resonant/sponza.html: Live Multi-Bounce Wave-Packet GI on Khronos Sponza.
// Unified wave-packet representation drives:
//   1. Hardware-rasterized 2048² orthographic wave-packet disc shadow map (exact packet discs + edge clips)
//   2. Live multi-bounce radiosity GI computed directly on a progressive prefix of the wave packets (NK = 8,192)
//      using a 32x16x24 wave-packet 3D DDA visibility grid (sun + 3 moving shadowed lanterns + open courtyard sky)
//   3. 16x16 pure-compute wave-packet tile rasterizer (FP16 split SoA, front-slab compaction, 2-round wave solve,
//      per-pixel 512² UV texture array lookup, PCF soft sun shadows, dynamic lantern orbs, ACES tonemap)
//   4. Direct-only textured triangle baseline (same 2048² shadow map, no GI) for honest side-by-side comparison.
// Prior art: surfel/point-based radiosity GI is published (Bunnell 2005, Christensen 2008, Lumen surface cache);
// this showcase demonstrates one unified wave-packet primitive driving geometry, shadows, and live multi-bounce GI.

export const SHADER_SPONZA_BUILD = /* wgsl */`
struct BuildU { a: vec4f, b: vec4f, c: vec4f }; // a:(n, mask, passMode, crease) b:(invR, reach2, R2, amp) c:(K, sharp, it, inn)
struct BPt { p: vec3f, amp: f32, n: vec3f, luma: f32 };
@group(0) @binding(0) var<uniform> bp: BuildU;
@group(0) @binding(1) var<storage, read> pts: array<BPt>;
@group(0) @binding(2) var<storage, read> start: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> info: array<vec4f>;

fn hslot(c: vec3i, mask: u32) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u)) & mask;
}
fn sm(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }

@compute @workgroup_size(64)
fn csSharp(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(bp.a.x); if (i >= n) { return; }
  let mask = u32(bp.a.y); let inv = bp.b.x; let reach2 = bp.b.y; let crease = bp.a.w;
  let me = pts[i]; let c0 = vec3i(floor(me.p * inv));
  var fold = 0; var side = 0; var bend = 0.; var cnt = 0.;
  var d0 = 1e9; var j0 = -1i; var d1 = 1e9; var j1 = -1i;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let s = hslot(c0 + vec3i(dx, dy, dz), mask);
        let a = start[s]; let b = start[s + 1u];
        for (var q = a; q < b; q++) {
          let j = order[q]; if (j == i) { continue; }
          let o = pts[j]; let dv = o.p - me.p; let d2 = dot(dv, dv);
          if (d2 >= reach2) { continue; }
          let c = dot(me.n, o.n);
          if (c < .72) {
            fold++;
            let convex = dot(dv, me.n) <= 0. && dot(dv, o.n) >= 0.;
            side += select(-1, 1, convex);
            if (convex) {
              if (d2 < d0) { d1 = d0; j1 = j0; d0 = d2; j0 = i32(j); }
              else if (d2 < d1) { d1 = d2; j1 = i32(j); }
            }
          } else {
            bend += max(0., 1. - c); cnt += 1.;
          }
        }
      }
    }
  }
  let flat = 1. - sm(.07, .24, sqrt(max(0., 2. * bend) / max(cnt, 1.)));
  let sh = select(flat, crease * select(-1., 1., side >= 0), fold >= 2);
  info[i] = vec4f(sh, f32(j0), f32(j1), 0.);
}
`;

const SPONZA_COMMON = /* wgsl */`
struct Packet {
  p_st: vec4f,         // xyz: world pos, w: major tangent sigma st1
  n_sn: vec4f,         // xyz: world normal, w: normal sigma sn
  attr: vec4f,         // x: phase, y: amp, z: sharp/alpha, w: flags
  col: vec4f,          // rgb: linear albedo, w: doubleSided
  clipA: vec4f,        // clip plane A
  clipB: vec4f,        // clip plane B
  t1_st2: vec4f,       // xyz: unit major tangent t1 (ortho to n), w: minor tangent sigma st2 (<= st1)
};
struct PktUv {
  tu: vec4f,           // xyz: dU/dp, w: u0
  tv: vec4f,           // xyz: dV/dp, w: v0
  tx: vec4f,           // x: atlas layer (<0 untextured), yzw: base tint rgb
  uvLim: vec4f,        // x: uMin, y: vMin, z: uMax, w: vMax
};
struct CamU {
  pos_tanX: vec4f,     // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f,   // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,      // xyz: camUp, w: near
  fwd_far: vec4f,      // xyz: camFwd, w: far
  view: vec4f,         // x: w, y: h, z: tilesX, w: tilesY
  wave: vec4f,         // x: K, y: sharpScale, z: footMul, w: discMul
  test: vec4f,         // x: thr, y: graze, z: agree, w: steep
  opt: vec4f,          // x: nPkts, y: maxTileRefs, z: gateCos, w: shadowOn
  sunDir_int: vec4f,   // xyz: sunDir (towards sun), w: sunIntensity
  sunCol_bias: vec4f,  // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,     // xyz: ortho shadow center, w: orthoHalfExtent
  shRight: vec4f,      // xyz: shadow right axis, w: orthoDepthSpan
  shUp: vec4f,         // xyz: shadow up axis, w: shRes
  shFwd: vec4f,        // xyz: shadow forward (along sun travel = -sunDir), w: pad
  env: vec4f,          // x: giStrength, y: viewMode (0=fullGI,1=1bounce,2=direct,3=giOnly,4=heatmap), z: uvOn, w: atlasLodScale
  lan0Pos: vec4f,      // xyz: lantern 0 pos, w: radius/enable (>0 on)
  lan0Col: vec4f,      // rgb: lantern 0 intensity*color, w: falloff
  lan1Pos: vec4f,      // xyz: lantern 1 pos, w: radius/enable
  lan1Col: vec4f,      // rgb: lantern 1 intensity*color, w: falloff
  lan2Pos: vec4f,      // xyz: lantern 2 pos, w: radius/enable
  lan2Col: vec4f,      // rgb: lantern 2 intensity*color, w: falloff
  gridMin: vec4f,      // xyz: GI grid min, w: pad
  gridInv: vec4f,      // xyz: 1 / cellSize, w: discR2
  gridDim: vec4f,      // xyz: (GX, GY, GZ), w: exposure
};
fn anisoEllipsoidBounds(c: vec3f, a1: vec3f, a2: vec3f, a3: vec3f, tanX: f32, tanY: f32) -> vec4f {
  let mxx = a1.x * a1.x + a2.x * a2.x + a3.x * a3.x;
  let myy = a1.y * a1.y + a2.y * a2.y + a3.y * a3.y;
  let mzz = a1.z * a1.z + a2.z * a2.z + a3.z * a3.z;
  let mxz = a1.x * a1.z + a2.x * a2.z + a3.x * a3.z;
  let myz = a1.y * a1.z + a2.y * a2.z + a3.y * a3.z;
  let az = c.z * c.z - mzz;
  var x0 = -2.; var x1 = 2.; var y0 = -2.; var y1 = 2.;
  if (az > 1e-5) {
    let bx = c.x * c.z - mxz; let dx = sqrt(max(bx * bx - az * (c.x * c.x - mxx), 0.));
    x0 = (bx - dx) / (az * tanX); x1 = (bx + dx) / (az * tanX);
    let by = c.y * c.z - myz; let dy = sqrt(max(by * by - az * (c.y * c.y - myy), 0.));
    y0 = (by - dy) / (az * tanY); y1 = (by + dy) / (az * tanY);
  }
  return vec4f(x0, x1, y0, y1);
}
fn skyCol(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  let horizon = vec3f(0.52, 0.64, 0.80);
  let zenith  = vec3f(0.14, 0.34, 0.72);
  let ground  = vec3f(0.16, 0.13, 0.10);
  return select(mix(horizon, zenith, pow(max(y, 0.), 0.55)), mix(horizon, ground, clamp(-y * 5., 0., 1.)), y < 0.);
}
fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.), vec3f(1.));
}
`;

// Hardware-rasterized orthographic 2048² wave-packet disc shadow pass (100% from wave packets, zero triangles!)
export const SHADER_SPONZA_PKT_SHADOW = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;

struct ShOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) qLoc: vec3f,
  @location(2) @interpolate(flat) clipA: vec4f,
  @location(3) @interpolate(flat) clipB: vec4f,
  @location(4) @interpolate(flat) st_fl: vec2f,
};

@vertex
fn vsPktSh(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> ShOut {
  var out: ShOut;
  let pk = packets[iid];
  let n = pk.n_sn.xyz;
  let sDir = u.sunDir_int.xyz;
  let ds = pk.col.w > 0.5;
  let ndl = dot(n, sDir);
  if (!ds && ndl < -0.15) {
    out.pos = vec4f(2., 2., 2., 1.);
    out.local = vec2f(0.);
    out.qLoc = vec3f(0.);
    out.clipA = vec4f(0.);
    out.clipB = vec4f(0.);
    out.st_fl = vec2f(0.);
    return out;
  }
  let corners = array<vec2f, 6>(
    vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.),
    vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.)
  );
  let c = corners[vid];
  let st1 = pk.p_st.w;
  let st2 = pk.t1_st2.w;
  let r1 = st1 * 1.45;
  let r2 = st2 * 1.45;
  let t1 = pk.t1_st2.xyz;
  let t2 = cross(n, t1);
  let qLoc = t1 * (c.x * r1) + t2 * (c.y * r2);
  let wp = pk.p_st.xyz + qLoc;
  let rel = wp - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  out.pos = vec4f(sx, sy, sz, 1.);
  out.local = c;
  out.qLoc = qLoc;
  var cA = vec4f(0.);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25) {
    cA = vec4f(pk.clipA.xyz, dot(pk.clipA.xyz, pk.p_st.xyz) - pk.clipA.w);
  }
  var cB = vec4f(0.);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25) {
    cB = vec4f(pk.clipB.xyz, dot(pk.clipB.xyz, pk.p_st.xyz) - pk.clipB.w);
  }
  out.clipA = cA;
  out.clipB = cB;
  out.st_fl = vec2f(st1, u.shFwd.w);
  return out;
}

@fragment
fn fsPktSh(in: ShOut) {
  if (dot(in.local, in.local) > 1.0) { discard; }
  let flags = u32(in.st_fl.y + 0.5);
  if ((flags & 2u) != 0u) {
    let slack = 0.02 * in.st_fl.x;
    let la = length(in.clipA.xyz);
    if (la > 0.5) {
      let sd = (dot(in.clipA.xyz, in.qLoc) + in.clipA.w) / la;
      if (sd > select(slack, 0., la > 1.5)) { discard; }
    }
    let lb = length(in.clipB.xyz);
    if (lb > 0.5) {
      let sd = (dot(in.clipB.xyz, in.qLoc) + in.clipB.w) / lb;
      if (sd > select(slack, 0., lb > 1.5)) { discard; }
    }
  }
}
`;

const SPONZA_F16_STRUCTS = /* wgsl */`
struct ProjEval16 {
  p_ph: vec4f,         // 16B: xyz = wp (f32), w = phase (f32)
  n_rc2: vec4<f16>,    //  8B: xyz = wn (f16), w = rCut2 (f16)
  inv_a_s: vec4<f16>,  //  8B: x = invSt, y = invSn, z = amp, w = sharp
  col_fl: vec4<f16>,   //  8B: rgb = albedo, w = doubleSided flag
  gi_pad: vec4<f16>,   //  8B: rgb = gathered indirect GI, w = pad
};
struct ProjClip16 {
  clipA: vec4<f16>,    //  8B: xyz = clipA normal, w = local offset
  clipB: vec4<f16>,    //  8B: xyz = clipB normal, w = local offset
  t1_inv2: vec4<f16>,  //  8B: xyz = unit major tangent t1, w = invSt2 (1/st2)
  st_ds: vec2<f16>,    //  4B: x = st1, y = doubleSided
  srcIdx: u32,         //  4B: packet idx for UV lookup
};
`;

// Conservative Half-Res Hardware Hi-Z Depth Prepass (opaque, clipped, inner 0.85*st core discs) + 10x10 Halo Tile Max-Z Reduction
export const SHADER_SPONZA_HIZ_RASTER = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;

struct HizOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) qLoc: vec3f,
  @location(2) @interpolate(flat) clipA: vec4f,
  @location(3) @interpolate(flat) clipB: vec4f,
  @location(4) @interpolate(flat) st_fl: vec2f,
};

@vertex
fn vsPktHiz(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> HizOut {
  var out: HizOut;
  out.pos = vec4f(2., 2., 2., 1.);
  let pk = packets[iid];
  let fl = u32(pk.attr.w + 0.5);
  if ((fl & 6u) != 0u) { return out; } // Never write alpha-masked or translucent packets into Hi-Z!
  let wp = pk.p_st.xyz;
  var wn = pk.n_sn.xyz;
  let st1 = pk.p_st.w;
  let st2 = pk.t1_st2.w;
  let ds = pk.col.w > 0.5;
  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let r1 = 0.85 * st1;
  let r2 = 0.85 * st2;
  if (cz - r1 <= u.up_near.w + 0.05 || cz - r1 >= u.fwd_far.w) { return out; }
  if (ds && dot(wn, rel) > 0.) { wn = -wn; }
  if (!ds && dot(wn, rel) >= -0.04 * length(rel)) { return out; }

  let corners = array<vec2f, 6>(
    vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.),
    vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.)
  );
  let c = corners[vid];
  let t1 = pk.t1_st2.xyz;
  let t2 = cross(wn, t1);
  let qLoc = t1 * (c.x * r1) + t2 * (c.y * r2);
  let pr = rel + qLoc;
  let pz = dot(pr, u.fwd_far.xyz);
  if (pz <= u.up_near.w + 0.02) { return out; }
  let px = dot(pr, u.right_tanY.xyz);
  let py = dot(pr, u.up_near.xyz);
  let near = u.up_near.w; let far = u.fwd_far.w;
  let a = far / (far - near); let b = -far * near / (far - near);
  let pzBias = pz + 0.05 * st1 + 0.02;
  let zNdc = min((pzBias * a + b) / pzBias, 0.999999);
  out.pos = vec4f(px / u.pos_tanX.w, py / u.right_tanY.w, zNdc * pz, pz);
  out.local = c;
  out.qLoc = qLoc;
  var cA = vec4f(0.);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25) {
    cA = vec4f(pk.clipA.xyz, dot(pk.clipA.xyz, wp) - pk.clipA.w);
  }
  var cB = vec4f(0.);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25) {
    cB = vec4f(pk.clipB.xyz, dot(pk.clipB.xyz, wp) - pk.clipB.w);
  }
  out.clipA = cA; out.clipB = cB;
  out.st_fl = vec2f(st1, u.shFwd.w);
  return out;
}

@fragment
fn fsPktHiz(in: HizOut) {
  if (dot(in.local, in.local) > 1.0) { discard; }
  let flags = u32(in.st_fl.y + 0.5);
  if ((flags & 2u) != 0u) {
    let slack = 0.02 * in.st_fl.x;
    let la = length(in.clipA.xyz);
    if (la > 0.5) {
      let sd = (dot(in.clipA.xyz, in.qLoc) + in.clipA.w) / la;
      if (sd > select(slack, 0., la > 1.5)) { discard; }
    }
    let lb = length(in.clipB.xyz);
    if (lb > 0.5) {
      let sd = (dot(in.clipB.xyz, in.qLoc) + in.clipB.w) / lb;
      if (sd > select(slack, 0., lb > 1.5)) { discard; }
    }
  }
}
`;

export const SHADER_SPONZA_HIZ_REDUCE = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var hizTex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> tileMaxZ: array<f32>;
var<workgroup> shMaxD: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn csHizReduce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * 8u + lid2.x;
  let dims = vec2i(textureDimensions(hizTex));
  let base = vec2i(wid.xy * 8u);
  let p = base + vec2i(lid2.xy);
  let hi = dims - vec2i(1, 1);
  var d = textureLoad(hizTex, clamp(p, vec2i(0), hi), 0);
  // 1-half-res-pixel halo (10x10 = 2 full-res px dilation) guarantees zero edge false-culling
  if (lid2.x == 0u) { d = max(d, textureLoad(hizTex, clamp(p + vec2i(-1, 0), vec2i(0), hi), 0)); }
  if (lid2.x == 7u) { d = max(d, textureLoad(hizTex, clamp(p + vec2i( 1, 0), vec2i(0), hi), 0)); }
  if (lid2.y == 0u) { d = max(d, textureLoad(hizTex, clamp(p + vec2i(0, -1), vec2i(0), hi), 0)); }
  if (lid2.y == 7u) { d = max(d, textureLoad(hizTex, clamp(p + vec2i(0,  1), vec2i(0), hi), 0)); }
  if ((lid2.x == 0u || lid2.x == 7u) && (lid2.y == 0u || lid2.y == 7u)) {
    let sx = select(1, -1, lid2.x == 0u);
    let sy = select(1, -1, lid2.y == 0u);
    d = max(d, textureLoad(hizTex, clamp(p + vec2i(sx, sy), vec2i(0), hi), 0));
  }
  shMaxD[lid] = d;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) { shMaxD[lid] = max(shMaxD[lid], shMaxD[lid + s]); }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let dMax = shMaxD[0];
    let near = u.up_near.w; let far = u.fwd_far.w;
    let zMax = select((near * far) / max(far - dMax * (far - near), 1e-4), far, dMax >= 0.99999);
    tileMaxZ[wid.y * u32(u.view.z) + wid.x] = zMax;
  }
}
`;

// FP16 split SoA projection for Sponza static world wave packets (supports Hi-Z tile occlusion cull + 8 depth buckets + THiZ Phase 2)
function makeProjectShader({ isP2 = false } = {}) {
  const fnName = isP2 ? 'csProjectP2' : 'csProject';
  return 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> pktGi: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> projEval16: array<ProjEval16>;
@group(0) @binding(4) var<storage, read_write> projClip16: array<ProjClip16>;
@group(0) @binding(5) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> tileCounts: array<atomic<u32>>;
${isP2
  ? '@group(0) @binding(8) var<storage, read> tileDisocc: array<u32>;'
  : '@group(0) @binding(8) var<storage, read> tileMaxZ: array<f32>;'}

@compute @workgroup_size(64)
fn ${fnName}(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pk = packets[gid];
  let wp = pk.p_st.xyz;
  var wn = pk.n_sn.xyz;
  let st = pk.p_st.w;
  let st2 = pk.t1_st2.w;
  let t1w = pk.t1_st2.xyz;
  let sn = pk.n_sn.w;
  let ds = pk.col.w > 0.5;

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let rMax = max(u.wave.z * st, 3. * sn);
  if (cz <= u.up_near.w + 0.05 || cz - rMax >= u.fwd_far.w) { return; }
  if (ds && dot(wn, rel) > 0.) { wn = -wn; }
  if (!ds && dot(wn, rel) > rMax + 0.35 * length(rel)) { return; }

  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let t2w = cross(wn, t1w);
  let a1c = vec3f(dot(t1w, u.right_tanY.xyz), dot(t1w, u.up_near.xyz), dot(t1w, u.fwd_far.xyz)) * (u.wave.z * st);
  let a2c = vec3f(dot(t2w, u.right_tanY.xyz), dot(t2w, u.up_near.xyz), dot(t2w, u.fwd_far.xyz)) * (u.wave.z * st2);
  let a3c = vec3f(dot(wn,  u.right_tanY.xyz), dot(wn,  u.up_near.xyz), dot(wn,  u.fwd_far.xyz)) * (3. * sn);
  let rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
  let czSafe = max(cz, rz + 0.08);
  let ndc = anisoEllipsoidBounds(vec3f(cx, cy, czSafe), a1c, a2c, a3c, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1. || ndc.x > 1. || ndc.w < -1. || ndc.z > 1.) { return; }

  let W = u.view.x; let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * .5 + .5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * .5 + .5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((.5 - ndc.w * .5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((.5 - ndc.z * .5) * H)), 0, i32(H) - 1);
  let modeFlags = u32(u.gridMin.w + 0.5);
  let tileShift = select(4u, 3u, (modeFlags & 8u) != 0u);
  let tx0 = u32(px0) >> tileShift; let tx1 = u32(px1) >> tileShift;
  let ty0 = u32(py0) >> tileShift; let ty1 = u32(py1) >> tileShift;
  let tilesX = u32(u.view.z);

  let useBuckets = (modeFlags & 2u) != 0u;
  let rCut2 = max(7.5 * st * st, 9.5 * sn * sn);
  let zCull = cz - max(sqrt(rCut2), u.wave.w * max(st, st2)) - 0.40;
${isP2 ? `
  var anyDis = false;
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      if (tileDisocc[row + tx] != 0u) { anyDis = true; break; }
    }
    if (anyDis) { break; }
  }
  if (!anyDis) { return; }
` : `
  let useHiz = (modeFlags & 4u) != 0u;
  if (useHiz) {
    var anyVis = false;
    for (var ty = ty0; ty <= ty1; ty++) {
      let row = ty * tilesX;
      for (var tx = tx0; tx <= tx1; tx++) {
        if (zCull <= tileMaxZ[row + tx]) { anyVis = true; break; }
      }
      if (anyVis) { break; }
    }
    if (!anyVis) { return; }
  }
`}
  let vid = atomicAdd(&visCount, 1u);
  var cA = vec4<f16>(0.h);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > .25) {
    cA = vec4<f16>(vec3<f16>(pk.clipA.xyz), f16(dot(pk.clipA.xyz, wp) - pk.clipA.w));
  }
  var cB = vec4<f16>(0.h);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > .25) {
    cB = vec4<f16>(vec3<f16>(pk.clipB.xyz), f16(dot(pk.clipB.xyz, wp) - pk.clipB.w));
  }
  let giVal = pktGi[gid].rgb;
  projEval16[vid] = ProjEval16(
    vec4f(wp, pk.attr.x),
    vec4<f16>(vec3<f16>(wn), f16(rCut2)),
    vec4<f16>(f16(1. / max(st, 1e-4)), f16(1. / max(sn, 1e-4)), f16(pk.attr.y), f16(pk.attr.z)),
    vec4<f16>(vec3<f16>(pk.col.rgb), f16(select(0., 1., ds))),
    vec4<f16>(vec3<f16>(min(giVal, vec3f(60000.))), f16(pk.attr.w))
  );
  projClip16[vid] = ProjClip16(cA, cB, vec4<f16>(vec3<f16>(t1w), f16(1. / max(st2, 1e-4))), vec2<f16>(f16(st), f16(select(0., 1., ds))), gid);

  let zNear = max(cz - rz, 0.15);
  let bkt = select(0u, u32(clamp(floor(log2(max(zNear / 0.80, 1.0)) * (8.0 / 5.0)), 0.0, 7.0)), useBuckets);
  projBounds[vid] = vec4u(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, bitcast<u32>(zCull));
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      let tid = row + tx;
${isP2 ? '      if (tileDisocc[tid] == 0u) { continue; }' : '      if (useHiz && zCull > tileMaxZ[tid]) { continue; }'}
      let slot = select(tid, tid * 8u + bkt, useBuckets);
      atomicAdd(&tileCounts[slot], 1u);
    }
  }
}
`;
}
export const SHADER_SPONZA_PROJECT = makeProjectShader({ isP2: false });
export const SHADER_SPONZA_PROJECT_P2 = makeProjectShader({ isP2: true });

// 2-Pass Parallel Prefix Sum (1024 elements/block, 512 max blocks = up to 524,288 tile-bucket slots!)
export const SHADER_SPONZA_SCAN = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uScan: CamU;
@group(0) @binding(1) var<storage, read> scCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursors: array<u32>;
@group(0) @binding(4) var<storage, read_write> statsBuf: array<u32>;
@group(0) @binding(5) var<storage, read_write> blockSums: array<u32>;
var<workgroup> shScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let bMul = select(1u, 8u, (u32(uScan.gridMin.w + 0.5) & 2u) != 0u);
  let N = u32(uScan.view.z) * u32(uScan.view.w) * bMul;
  let i0 = wid.x * 1024u + tid * 4u;
  let v0 = select(0u, scCounts[i0],      i0 < N);
  let v1 = select(0u, scCounts[i0 + 1u], i0 + 1u < N);
  let v2 = select(0u, scCounts[i0 + 2u], i0 + 2u < N);
  let v3 = select(0u, scCounts[i0 + 3u], i0 + 3u < N);
  shScan[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shScan[tid - off]; }
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shScan[tid - 1u], tid > 0u);
  if (i0 < N)      { tileOffsets[i0]      = excl;                tileCursors[i0]      = excl; }
  if (i0 + 1u < N) { tileOffsets[i0 + 1u] = excl + v0;           tileCursors[i0 + 1u] = excl + v0; }
  if (i0 + 2u < N) { tileOffsets[i0 + 2u] = excl + v0 + v1;      tileCursors[i0 + 2u] = excl + v0 + v1; }
  if (i0 + 3u < N) { tileOffsets[i0 + 3u] = excl + v0 + v1 + v2; tileCursors[i0 + 3u] = excl + v0 + v1 + v2; }
  if (tid == 255u) { blockSums[wid.x] = shScan[255]; }
}

@compute @workgroup_size(256)
fn csScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let bMul = select(1u, 8u, (u32(uScan.gridMin.w + 0.5) & 2u) != 0u);
  let N = u32(uScan.view.z) * u32(uScan.view.w) * bMul;
  let nBlocks = (N + 1023u) / 1024u;
  let b0 = tid * 2u; let b1 = b0 + 1u;
  let s0 = select(0u, blockSums[b0], b0 < nBlocks);
  let s1 = select(0u, blockSums[b1], b1 < nBlocks);
  shScan[tid] = s0 + s1;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shScan[tid - off]; }
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shScan[tid - 1u], tid > 0u);
  if (b0 < nBlocks) { blockSums[b0] = excl; }
  if (b1 < nBlocks) { blockSums[b1] = excl + s0; }
  if (tid == 255u) {
    tileOffsets[N] = shScan[255];
    statsBuf[1] = shScan[255];
  }
}

@compute @workgroup_size(256)
fn csScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let bMul = select(1u, 8u, (u32(uScan.gridMin.w + 0.5) & 2u) != 0u);
  let N = u32(uScan.view.z) * u32(uScan.view.w) * bMul;
  let add = blockSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { tileOffsets[i0]      += add; tileCursors[i0]      += add; }
  if (i0 + 1u < N) { tileOffsets[i0 + 1u] += add; tileCursors[i0 + 1u] += add; }
  if (i0 + 2u < N) { tileOffsets[i0 + 2u] += add; tileCursors[i0 + 2u] += add; }
  if (i0 + 3u < N) { tileOffsets[i0 + 3u] += add; tileCursors[i0 + 3u] += add; }
}
`;

export const SHADER_SPONZA_BIN = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uBin: CamU;
@group(0) @binding(1) var<storage, read> binVisCount: u32;
@group(0) @binding(2) var<storage, read> binBounds: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> binCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tilePkts: array<u32>;
@group(0) @binding(5) var<storage, read> tileMaxZ: array<f32>;

@compute @workgroup_size(64)
fn csBin(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= binVisCount) { return; }
  let b = binBounds[vid];
  let tx0 = b.x & 0xffffu; let tx1 = b.x >> 16u;
  let ty0 = b.y & 0xffffu; let ty1 = b.y >> 16u;
  let bkt = b.z;
  let zCull = bitcast<f32>(b.w);
  let tilesX = u32(uBin.view.z);
  let maxRefs = u32(uBin.opt.y);
  let modeFlags = u32(uBin.gridMin.w + 0.5);
  let useBuckets = (modeFlags & 2u) != 0u;
  let useHiz = (modeFlags & 4u) != 0u;
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      let tid = row + tx;
      if (useHiz && zCull > tileMaxZ[tid]) { continue; }
      let slot = atomicAdd(&binCursors[select(tid, tid * 8u + bkt, useBuckets)], 1u);
      if (slot < maxRefs) { tilePkts[slot] = vid; }
    }
  }
}
`;

// ============================================================ LIVE MULTI-BOUNCE WAVE-PACKET GI
// Directly uses NK = 8,192 progressive wave packets binned in a 32x16x24 spatial grid.
// Zero lightmaps, zero triangle BVH, zero separate surfel cache.
const GI_GRID_HELPERS = /* wgsl */`
struct GiSurfel {
  p_r: vec4f,    // xyz: world pos, w: disc radius
  n_ds: vec4f,   // xyz: world normal, w: doubleSided (>0.5)
  alb_p: vec4f,  // rgb: linear albedo, w: pad
};
struct GiU {
  info: vec4f,        // x: NK, y: nPkts, z: discR2, w: frameIdx
  cfg: vec4f,         // x: skyBright, y: bounceFeedback (0=1bounce, 1=multi), z: blendAlpha, w: shadowOn
  sunDir_int: vec4f,  // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f, // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,    // xyz: ortho center, w: orthoHalfExtent
  shRight: vec4f,     // xyz: right, w: orthoDepthSpan
  shUp: vec4f,        // xyz: up, w: shRes
  shFwd: vec4f,       // xyz: fwd (-sunDir), w: pad
  lan0Pos: vec4f,     // xyz: pos, w: enable/radius
  lan0Col: vec4f,     // rgb: color*power, w: falloff
  lan1Pos: vec4f,
  lan1Col: vec4f,
  lan2Pos: vec4f,
  lan2Col: vec4f,
  gridMin: vec4f,     // xyz: min corner, w: pad
  gridInv: vec4f,     // xyz: 1/cellSize, w: spreadSigma2
  gridDim: vec4f,     // xyz: (GX, GY, GZ), w: pad
};

fn giHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn giSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  let horizon = vec3f(0.56, 0.68, 0.86);
  let zenith  = vec3f(0.18, 0.42, 0.85);
  return mix(horizon, zenith, pow(max(y, 0.), 0.55));
}

// 3D DDA through the 32x16x24 wave-packet grid returning first hit surfel index (-1 = sky/escaped, -2 = back-face occluded)
fn traceWaveGrid(
  ro: vec3f, rd: vec3f, tMax: f32, skipIdx: i32,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32,
  cells: ptr<storage, array<vec2u>, read>,
  cIdx: ptr<storage, array<u32>, read>,
  surfels: ptr<storage, array<GiSurfel>, read>
) -> i32 {
  let gSize = vec3f(gDim) / gInv;
  let gMax = gMin + gSize;
  let invD = vec3f(
    select(1. / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1. / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1. / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return -1; }

  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0., 1., rd.x >= 0.), select(0., 1., rd.y >= 0.), select(0., 1., rd.z >= 0.))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);

  var bestT = tExit;
  var bestHit = -1i;
  var bestBack = false;
  let gx = gDim.x; let gy = gDim.y;

  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gy + cell.y) * gx + cell.x);
    let cRange = (*cells)[cid];
    let cEnd = cRange.x + cRange.y;
    for (var q = cRange.x; q < cEnd; q++) {
      let j = (*cIdx)[q];
      if (i32(j) == skipIdx) { continue; }
      let s = (*surfels)[j];
      let dn = dot(rd, s.n_ds.xyz);
      if (abs(dn) < 0.04) { continue; }
      let t = dot(s.p_r.xyz - ro, s.n_ds.xyz) / dn;
      if (t <= 0.06 || t >= bestT) { continue; }
      let dv = ro + rd * t - s.p_r.xyz;
      let r2 = max(discR2, s.p_r.w * s.p_r.w);
      if (dot(dv, dv) <= r2) {
        bestT = t;
        bestHit = i32(j);
        bestBack = (dn > 0.) && (s.n_ds.w < 0.5);
      }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestHit >= 0 && bestT <= tStep + 0.15) {
      return select(bestHit, -2i, bestBack);
    }
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
      cell.x += gStep.x; tNext.x += tDelta.x;
    } else if (tNext.y <= tNext.z) {
      cell.y += gStep.y; tNext.y += tDelta.y;
    } else {
      cell.z += gStep.z; tNext.z += tDelta.z;
    }
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= gDim.x || cell.y >= gDim.y || cell.z >= gDim.z) { break; }
  }
  if (bestHit >= 0) { return select(bestHit, -2i, bestBack); }
  return -1i;
}

// Fast lantern visibility check along the same wave-packet grid (prevents lanterns leaking through walls)
fn lanternVis(
  p: vec3f, n: vec3f, lPos: vec3f,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32,
  cells: ptr<storage, array<vec2u>, read>,
  cIdx: ptr<storage, array<u32>, read>,
  surfels: ptr<storage, array<GiSurfel>, read>
) -> f32 {
  let toL = lPos - p;
  let dist = length(toL);
  if (dist < 0.25) { return 1.0; }
  let rd = toL / dist;
  let hit = traceWaveGrid(p + n * 0.22, rd, max(dist - 0.35, 0.05), -1i, gMin, gInv, gDim, discR2 * 0.72, cells, cIdx, surfels);
  return select(0.12, 1.0, hit == -1i);
}
`;

export const SHADER_SPONZA_GI_DIRECT = GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read_write> giDirect: array<vec4f>; // rgb = direct outgoing radiance (albedo * directIrrad)

fn sunShadowAt(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.08) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let bias = gu.sunCol_bias.w;
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - bias, 0.0, 1.0));
}

fn evalLantern(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, discR2, &giCells, &giCellIdx, &surfels);
  return lCol.rgb * (ndl * att * vis);
}

@compute @workgroup_size(64)
fn csGiDirect(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let p = s.p_r.xyz;
  let n = s.n_ds.xyz;
  let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
  let discR2 = gu.info.z;

  var ndlSun = dot(n, gu.sunDir_int.xyz);
  if (s.n_ds.w > 0.5) { ndlSun = abs(ndlSun); }
  let sunLit = max(ndlSun, 0.0) * sunShadowAt(p, select(n, -n, dot(n, gu.sunDir_int.xyz) < 0.));
  var irrad = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);

  irrad += evalLantern(p, n, gu.lan0Pos, gu.lan0Col, gMin, gInv, gDim, discR2);
  irrad += evalLantern(p, n, gu.lan1Pos, gu.lan1Col, gMin, gInv, gDim, discR2);
  irrad += evalLantern(p, n, gu.lan2Pos, gu.lan2Col, gMin, gInv, gDim, discR2);

  giDirect[i] = vec4f(s.alb_p.rgb * irrad, 1.0);
}
`;

// 1 workgroup of 32 threads per GI wave packet: shoots 32 stratified cosine-weighted hemisphere rays
// through the 32x16x24 wave-packet grid, reduces in shared memory, and writes incoming indirect irradiance + total outgoing radiance!
export const SHADER_SPONZA_GI_BOUNCE = GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giDirect: array<vec4f>;
@group(0) @binding(5) var<storage, read> giRadIn: array<vec4f>;
@group(0) @binding(6) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giRadOut: array<vec4f>;

var<workgroup> shSum: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let kp = s.p_r.xyz;
  let kn = s.n_ds.xyz;
  let upRef = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(kn.x) > 0.9);
  let ex = normalize(cross(kn, upRef));
  let ey = cross(kn, ex);

  let frame = u32(gu.info.w);
  let h0 = giHash(i * 1973u + frame * 9277u + r * 26699u);
  let h1 = giHash(i * 7919u + frame * 3571u + r * 104729u);
  // Stratified cosine-weighted hemisphere (32 strata)
  let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
  let phi = 6.2831853 * (fract(f32(r) * 0.61803399 + h1));
  let sinT = sqrt(u1);
  let cosT = sqrt(max(1.0 - u1, 0.0));
  let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);

  let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
  let hit = traceWaveGrid(kp + kn * 0.22, dir, 22.0, i32(i), gMin, gInv, gDim, gu.info.z, &giCells, &giCellIdx, &surfels);

  var contrib = vec3f(0.);
  if (hit == -1i) {
    contrib = giSky(dir) * gu.cfg.x;
  } else if (hit >= 0) {
    let rad = select(giDirect[u32(hit)].rgb, giRadIn[u32(hit)].rgb, gu.cfg.y > 0.5);
    contrib = rad;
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
    let sampleIrrad = (shSum[0] + shSum[1]) * (1.0 / 32.0);
    let alpha = gu.cfg.z;
    let prev = giIrradPrev[i].rgb;
    let irrad = mix(prev, sampleIrrad, alpha);
    giIrradOut[i] = vec4f(irrad, 1.0);
    // Boosted slightly (1.42) to compensate finite disc coverage gaps, clamped below 0.94 energy conservation per bounce
    let bounceAlb = min(s.alb_p.rgb * 1.42, vec3f(0.94));
    giRadOut[i] = vec4f(giDirect[i].rgb + bounceAlb * irrad, 1.0);
  }
}
`;

// Smooth normal- & plane-aware GI interpolation from the 32x16x24 grid onto all 140k wave packets
export const SHADER_SPONZA_GI_SPREAD = SPONZA_COMMON + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(3) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(4) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(5) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> pktGi: array<vec4f>;

@compute @workgroup_size(64)
fn csGiSpread(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(gu.info.y)) { return; }
  let pk = packets[gid];
  let wp = pk.p_st.xyz;
  let wn = pk.n_sn.xyz;
  let ds = pk.col.w > 0.5;
  let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
  let c0 = clamp(vec3i(floor((wp - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), gDim - vec3i(1));
  let invSig2 = gu.gridInv.w;
  var sum = vec3f(0.); var ws = 0.0;
  var sumLoose = vec3f(0.); var wsLoose = 0.0;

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
          if (d2 > 3.24) { continue; }
          let nd = select(max(dot(wn, s.n_ds.xyz), 0.0), abs(dot(wn, s.n_ds.xyz)), ds);
          let wDist = exp(-d2 * invSig2);
          let gVal = giIrrad[j].rgb;
          if (nd > 0.15) {
            let planeD = abs(dot(d, wn));
            let wPlane = exp(-planeD * planeD * 4.5);
            let w = wDist * wPlane * nd * nd * nd;
            sum += w * gVal;
            ws += w;
          }
          let wl = wDist * (0.1 + nd);
          sumLoose += wl * gVal;
          wsLoose += wl;
        }
      }
    }
  }
  let res = select(sumLoose / max(wsLoose, 1e-5), sum / max(ws, 1e-5), ws > 1e-4);
  pktGi[gid] = vec4f(res, 1.0);
}
`;

// ============================================================ 16x16 WAVE-PACKET TILE RESOLVE (FP16)
export const SHADER_SPONZA_RESOLVE = 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rEval: array<ProjEval16>;
@group(0) @binding(2) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(3) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(9) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(10) var atlasSmp: sampler;
@group(0) @binding(11) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(12) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;

const BATCH = 64u;
var<workgroup> shEval: array<ProjEval16, 64>;
var<workgroup> shClip: array<ProjClip16, 64>;
var<workgroup> shAnyHit: atomic<u32>;
var<workgroup> shNeedR2: atomic<u32>;
var<workgroup> shMinT: atomic<u32>;
var<workgroup> shMaxT: atomic<u32>;
var<workgroup> shSlabCnt: atomic<u32>;
var<workgroup> shSlabVid: array<u32, 256>;
var<workgroup> shTStart: u32;
var<workgroup> shTEnd: u32;
var<workgroup> shHitU: u32;
var<workgroup> shR2U: u32;
var<workgroup> shSlabU: u32;

struct EvalRes { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32 };

fn clipReject16(qLoc: vec3f, cA: vec4<f16>, cB: vec4<f16>, rad: f32) -> vec2f {
  let slack = .02 * rad;
  var pushed = 0.;
  let ca = vec4f(cA);
  let la = length(ca.xyz);
  if (la > .5) {
    let sd = (dot(ca.xyz, qLoc) + ca.w) / la;
    let sa = select(slack, 0., la > 1.5);
    if (sd > sa) { return vec2f(1., 0.); }
    if (la <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  let cb = vec4f(cB);
  let lb = length(cb.xyz);
  if (lb > .5) {
    let sd = (dot(cb.xyz, qLoc) + cb.w) / lb;
    let sb = select(slack, 0., lb > 1.5);
    if (sd > sb) { return vec2f(1., 0.); }
    if (lb <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  return vec2f(0., pushed);
}

fn evalSumAt(
  p: vec3f, hasHit: bool, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32
) -> EvalRes {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu;
  let K = uR.wave.x; let shScale = uR.wave.y; let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let uvOn = uR.env.z > .5;
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let loadClip = uvOn || useClip;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
    }
    if (hasHit) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let q = p - pk.p_ph.xyz;
        let d2 = dot(q, q);
        if (d2 > f32(pk.n_rc2.w)) { continue; }
        let cl = shClip[k];
        if (useClip && clipReject16(q, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(q, wn);
        let du = dot(q, vec3f(cl.t1_inv2.xyz));
        let dv2 = max(d2 - dn * dn - du * du, 0.0);
        let invSt1 = f32(pk.inv_a_s.x);
        let invSt2 = f32(cl.t1_inv2.w);
        let invSn = f32(pk.inv_a_s.y);
        let ut = (du * du) * (invSt1 * invSt1 * 0.5) + dv2 * (invSt2 * invSt2 * 0.5);
        let un = (dn * dn) * (invSn * invSn * 0.5);
        let arg = -(ut + un);
        if (arg < -11.5) { continue; }
        let w = f32(pk.inv_a_s.z) * exp(arg);
        if (w < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn, n0) < gateCos) { env += w; continue; }
        let kLoc = invSn * 1.55;
        let ph = kLoc * dn;
        re += w * cos(ph); im += w * sin(ph);
        grown += w; env += w;
        nSum += w * wn;
        cSum += w * vec3f(pk.col_fl.rgb);
        gSum += w * vec3f(pk.gi_pad.rgb);
        if (uvOn && w > bestW) {
          bestW = w;
          bestP = pk.p_ph.xyz;
          bestSrc = cl.srcIdx;
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalRes(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc);
}

// 9-tap rotated Poisson PCF soft sun shadow on 2048² wave-packet depth map
fn sampleSunShadow(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(uR.shUp.w, 512.0);
  let bias = uR.sunCol_bias.w;
  let zRef = clamp(sz - bias, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 2.2 * invRes;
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

fn evalScreenLantern(p: vec3f, n: vec3f, rd: vec3f, baseCol: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let L = toL / d;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let gMin = uR.gridMin.xyz; let gInv = uR.gridInv.xyz; let gDim = vec3i(uR.gridDim.xyz);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, uR.gridInv.w, &giCells, &giCellIdx, &surfels);
  let Hh = normalize(L - rd);
  let spec = pow(max(dot(n, Hh), 0.0), 36.0) * 0.14;
  return lCol.rgb * (att * vis * (baseCol * ndl + vec3f(spec)));
}

// Overlay glowing lantern spheres + soft atmospheric halo
fn addLanternOrb(col: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return col; }
  let oc = lPos.xyz - ro;
  let tca = dot(oc, rd);
  if (tca <= 0.05 || tca >= tSurf) { return col; }
  let d2 = dot(oc, oc) - tca * tca;
  let r = lPos.w;
  if (d2 < r * r) {
    return lCol.rgb * 1.4 + vec3f(1.2);
  }
  let halo = exp(-d2 / (r * r * 14.0)) * 0.22;
  return col + lCol.rgb * halo;
}

@compute @workgroup_size(16, 16)
fn csMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.xy * 16u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;

  if (lid == 0u) {
    let tileId = wid.y * u32(uR.view.z) + wid.x;
    shTStart = rOffsets[tileId];
    shTEnd = min(rOffsets[tileId + 1u], u32(uR.opt.y));
    atomicStore(&shAnyHit, 0u);
    atomicStore(&shNeedR2, 0u);
    atomicStore(&shMinT, 0x7f7fffffu);
    atomicStore(&shMaxT, 0u);
    atomicStore(&shSlabCnt, 0u);
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  let viewMode = i32(uR.env.y + 0.5);
  if (viewMode == 4) {
    if (inBounds) {
      let heat = clamp(f32(tCount) / 140., 0., 1.);
      let c = mix(vec3f(.03, .05, .14), mix(vec3f(.1, .75, .45), vec3f(1., .22, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let bg = skyCol(rd) * 1.15;

  if (tCount == 0u) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
    }
    return;
  }

  let cachedInShared = tCount <= BATCH;
  var t0 = 1e9; var hit0 = false; var n0 = vec3f(0., 1., 0.); var k0 = uR.wave.x;
  let discMul2 = uR.wave.w * uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let maxRefs = u32(uR.opt.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (lid < cnt) {
      let vid = rTilePkts[min(tStart + base + lid, maxRefs - 1u)];
      shEval[lid] = rEval[vid];
      shClip[lid] = rClip[vid];
    }
    workgroupBarrier();
    if (inBounds) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(rd, wn);
        if (dn >= -visFace) { continue; }
        let t = dot(pk.p_ph.xyz - ro, wn) / dn;
        if (t <= uR.up_near.w || t >= t0) { continue; }
        let dv = ro + rd * t - pk.p_ph.xyz;
        let cl = shClip[k];
        let du = dot(dv, vec3f(cl.t1_inv2.xyz));
        let dv2 = max(dot(dv, dv) - du * du, 0.0);
        let invSt1 = f32(pk.inv_a_s.x);
        let invSt2 = f32(cl.t1_inv2.w);
        if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) { continue; }
        if (useClip && clipReject16(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
        t0 = t; hit0 = true; n0 = wn; k0 = f32(pk.inv_a_s.y) * 1.55;
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }

  if (inBounds && hit0) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  workgroupBarrier();
  if (lid == 0u) { shHitU = atomicLoad(&shAnyHit); }
  if (workgroupUniformLoad(&shHitU) == 0u) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrb(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
    }
    return;
  }

  let K = uR.wave.x;
  var effCached = cachedInShared;
  var effCount = tCount;
  var useSlab = false;
  if (!cachedInShared) {
    let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
    let tileMaxT = bitcast<f32>(atomicLoad(&shMaxT));
    let maxShift = 12.6 / K;
    for (var off = lid; off < tCount; off += 256u) {
      let vid = rTilePkts[min(tStart + off, maxRefs - 1u)];
      let pk = rEval[vid];
      let rCut = sqrt(f32(pk.n_rc2.w));
      let d = length(pk.p_ph.xyz - ro);
      let pad = rCut + maxShift;
      if (d + pad >= tileMinT && d - pad <= tileMaxT) {
        let s = atomicAdd(&shSlabCnt, 1u);
        if (s < 256u) { shSlabVid[s] = vid; }
      }
    }
    workgroupBarrier();
    if (lid == 0u) { shSlabU = atomicLoad(&shSlabCnt); }
    let slabCnt = workgroupUniformLoad(&shSlabU);
    if (slabCnt <= 256u) {
      useSlab = true;
      effCount = slabCnt;
      if (slabCnt <= BATCH) {
        if (lid < slabCnt) {
          let vid = shSlabVid[lid];
          shEval[lid] = rEval[vid];
          shClip[lid] = rClip[vid];
        }
        workgroupBarrier();
        effCached = true;
      }
    }
  }

  let s1 = evalSumAt(ro + rd * t0, inBounds && hit0, n0, tStart, effCount, effCached, useSlab, lid);
  var t1 = t0; var ok1 = false; var conv = false;
  if (inBounds && hit0) {
    let A = s1.a; let B = s1.n;
    let norm = A.w / max(A.z, 1e-20);
    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
    let n1 = normalize(B + vec3f(1e-12));
    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;
    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
    let lim = 3.14159 / k0 / max(-slope, .25);
    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);
    if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
  let needR2 = workgroupUniformLoad(&shR2U) > 0u;
  var s2 = s1;
  if (needR2) {
    let s2n = evalSumAt(ro + rd * t1, inBounds && ok1 && !conv, n0, tStart, effCount, effCached, useSlab, lid);
    if (!conv && s2n.a.z > 1e-5) { s2 = s2n; }
  }

  var colOut = bg;
  var tFinal = 80.0;
  if (inBounds && ok1) {
    let A2 = s2.a; let B2 = s2.n;
    let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);
    let n2 = normalize(B2 + vec3f(1e-12));
    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;
    if (ok) {
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / k0 / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);
      let pHit = ro + rd * t;
      var n = n2; if (dot(n, rd) > 0.) { n = -n; }
      var baseCol = s2.c / max(A2.z, 1e-20);
      if (uR.env.z > .5 && s2.bestSrc != 0xffffffffu) {
        let uvr = rPktUv[s2.bestSrc];
        if (uvr.tx.x > -.5) {
          let qf = pHit - s2.bestP;
          let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
          let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
          let distP = length(pHit - ro);
          let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
          let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, i32(uvr.tx.x + .5), lod);
          if (texel.a >= 0.42) {
            baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
          }
        }
      }
      let giCol = (s2.g / max(A2.z, 1e-20)) * uR.env.x;
      if (viewMode == 3) {
        colOut = giCol * (0.45 + 0.55 * baseCol);
      } else {
        let sunVis = sampleSunShadow(pHit, n, vec2f(px));
        let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
        let Hh = normalize(uR.sunDir_int.xyz - rd);
        let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
        var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
        lit += evalScreenLantern(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
        lit += evalScreenLantern(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
        lit += evalScreenLantern(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
        if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
        else { lit += baseCol * giCol; }
        let fogF = 1.0 - exp(-t * 0.0045);
        colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
      }
      tFinal = t;
    }
  }

  if (inBounds) {
    if (viewMode != 3) {
      colOut = addLanternOrb(colOut, ro, rd, tFinal, uR.lan0Pos, uR.lan0Col);
      colOut = addLanternOrb(colOut, ro, rd, tFinal, uR.lan1Pos, uR.lan1Col);
      colOut = addLanternOrb(colOut, ro, rd, tFinal, uR.lan2Pos, uR.lan2Col);
    }
    let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
    let mapped = clamp(pow(acesTonemap(max(colOut, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
  }
}
`;

// Fullscreen blit from compute storage texture to swapchain
export const SHADER_SPONZA_BLIT = /* wgsl */`
@group(0) @binding(0) var img: texture_2d<f32>;
@vertex fn vsBlit(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
  return vec4f(p[i], 0., 1.);
}
@fragment fn fsBlit(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return textureLoad(img, vec2i(p.xy), 0);
}
`;

// Direct-only textured triangle reference (same 2048² sun shadow map, NO GI — shows why plain triangles look dead in Sponza!)
export const SHADER_SPONZA_TRI = SPONZA_COMMON + /* wgsl */`
struct TriU {
  vp: mat4x4f,
  camPos: vec4f,
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f,
  lan1Pos: vec4f, lan1Col: vec4f,
  lan2Pos: vec4f, lan2Col: vec4f,
  misc: vec4f, // x: shadowOn, y: exposure, z: uvOn, w: pad
};
@group(0) @binding(0) var<uniform> tu: TriU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex_fl: vec4f,
};

@vertex fn vsTriSh(in: TriIn) -> @builtin(position) vec4f {
  let rel = in.p - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, sz, 1.);
}

@vertex fn vsTri(in: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = tu.vp * vec4f(in.p, 1.);
  o.wp = in.p; o.wn = in.n; o.uv_tex_fl = in.uv_tex_fl;
  return o;
}

fn triSunSh(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn triLantern(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

@fragment fn fsTri(in: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.) { n = -n; }
  let sunVis = triSunSh(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + vec3f(0.025, 0.027, 0.032));
  lit += baseCol * triLantern(in.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * triLantern(in.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * triLantern(in.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.);
}

struct TriCmpOut {
  @location(0) col: vec4f,
  @location(1) info: vec4f, // x: ray distance, y: packed(flags|mat|hit|nzSign), z: n.x, w: n.y
};
@fragment fn fsTriCmp(in: TriOut) -> TriCmpOut {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let toP = in.wp - tu.camPos.xyz;
  let dist = length(toP);
  let rd = toP / max(dist, 1e-6);
  if (dot(n, rd) > 0.) { n = -n; }
  let sunVis = triSunSh(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + vec3f(0.025, 0.027, 0.032));
  lit += baseCol * triLantern(in.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * triLantern(in.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * triLantern(in.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.)) * tu.misc.y), vec3f(1.0 / 2.2));
  let flU = u32(max(in.uv_tex_fl.w, 0.0) + 0.5) & 7u;
  let matU = u32(max(layer + 1, 0)) & 255u;
  let nzNeg = select(0u, 1u, n.z < 0.0);
  let packed = flU | (matU << 3u) | (1u << 11u) | (nzNeg << 12u);
  return TriCmpOut(vec4f(mapped, 1.), vec4f(dist, f32(packed), n.x, n.y));
}
`;


// ============================================================ BUFFER VIEWS FOR FILM: OUTLINED PACKET DISCS & SPLIT BLIT
// Reads REAL pktBuf + pktGiBuf, drawing every stored wave packet as an outlined disc at its exact stored radius st!
export const SHADER_SPONZA_DISCS = SPONZA_COMMON + /* wgsl */`
struct DiscU {
  vp: mat4x4f,
  camPos: vec4f,
  sunDir: vec4f,
  misc: vec4f, // x: exposure, y: pad, z: pad, w: pad
};
@group(0) @binding(0) var<uniform> du: DiscU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> pktGi: array<vec4f>;

struct DOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) col: vec3f,
};

@vertex fn vsDisc(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> DOut {
  var o: DOut;
  let pk = packets[iid];
  let n = pk.n_sn.xyz;
  let ds = pk.col.w > 0.5;
  let toCam = du.camPos.xyz - pk.p_st.xyz;
  if (!ds && dot(n, toCam) < -0.05 * length(toCam)) {
    o.pos = vec4f(2., 2., 2., 1.); o.local = vec2f(0.); o.col = vec3f(0.);
    return o;
  }
  let corners = array<vec2f, 6>(vec2f(-1.,-1.), vec2f(1.,-1.), vec2f(1.,1.), vec2f(-1.,-1.), vec2f(1.,1.), vec2f(-1.,1.));
  let c = corners[vid];
  let r1 = pk.p_st.w;
  let r2 = pk.t1_st2.w;
  let t1 = pk.t1_st2.xyz;
  let t2 = cross(n, t1);
  let wp = pk.p_st.xyz + t1 * (c.x * r1) + t2 * (c.y * r2);
  o.pos = du.vp * vec4f(wp, 1.);
  o.local = c;
  let ndl = max(abs(dot(n, du.sunDir.xyz)), 0.15);
  let gi = pktGi[iid].rgb;
  o.col = pk.col.rgb * (vec3f(0.45 + 0.9 * ndl) + gi * 0.9);
  return o;
}

@fragment fn fsDisc(in: DOut) -> @location(0) vec4f {
  let d2 = dot(in.local, in.local);
  if (d2 > 1.0) { discard; }
  let ring = smoothstep(0.66, 0.80, d2);
  let fill = pow(acesTonemap(max(in.col, vec3f(0.)) * du.misc.x), vec3f(1.0 / 2.2));
  let edge = mix(fill * 0.14, vec3f(0.92, 0.96, 1.0), 0.22);
  return vec4f(mix(fill, edge, ring), 1.);
}
`;

// Right-half blit of wave-packet outTex over left-half direct triangles + crisp 2-pixel divider!
export const SHADER_SPONZA_SPLIT_BLIT = /* wgsl */`
@group(0) @binding(0) var img: texture_2d<f32>;
@vertex fn vsSplitBlit(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
  return vec4f(p[i], 0., 1.);
}
@fragment fn fsSplitBlit(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let dims = vec2f(textureDimensions(img));
  let mid = dims.x * 0.5;
  if (abs(p.x - mid) <= 1.0) { return vec4f(0.95, 0.96, 0.98, 1.); }
  if (p.x < mid) { discard; }
  return textureLoad(img, vec2i(p.xy), 0);
}
`;

// ============================================================ COMPARE + STEP 1b WORK-COUNTER RESOLVE SHADER
// Runs ONLY inside sponza.compare(preset) so default pRes & timings stay 100% untouched.
// Writes exact colour to outTex, per-pixel [tFinal, pktFlags, seedFront, hitFlag, inTile, seedTested, sumPassedDist, contrib1pct]
// into cmpWork (8 u32/px), and per-tile hidden-packet stats into tileStats.
export const SHADER_SPONZA_RESOLVE_CMP = 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rEval: array<ProjEval16>;
@group(0) @binding(2) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(3) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(9) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(10) var atlasSmp: sampler;
@group(0) @binding(11) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(12) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(14) var<storage, read_write> cmpWork: array<u32>;
@group(0) @binding(15) var<storage, read_write> tileStats: array<atomic<u32>>;

const BATCH = 64u;
var<workgroup> shEval: array<ProjEval16, 64>;
var<workgroup> shClip: array<ProjClip16, 64>;
var<workgroup> shAnyHit: atomic<u32>;
var<workgroup> shAnyMiss: atomic<u32>;
var<workgroup> shAnyOpen: atomic<u32>;
var<workgroup> shNeedR2: atomic<u32>;
var<workgroup> shNeedLayer: atomic<u32>;
var<workgroup> shMinT: atomic<u32>;
var<workgroup> shMaxT: atomic<u32>;
var<workgroup> shSlabCnt: atomic<u32>;
var<workgroup> shSlabVid: array<u32, 256>;
var<workgroup> shTStart: u32;
var<workgroup> shTEnd: u32;
var<workgroup> shHitU: u32;
var<workgroup> shMissU: u32;
var<workgroup> shOpenU: u32;
var<workgroup> shMaxTU: u32;
var<workgroup> shR2U: u32;
var<workgroup> shLayerU: u32;
var<workgroup> shSlabU: u32;

struct EvalResC { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32, bestFl: u32, bestSt: f32 };

fn bktMinZC(b: u32) -> f32 {
  return select(0.80 * exp2(f32(b) * (5.0 / 8.0)) * 0.999, 0.0, b == 0u);
}

fn hashedAlphaThreshC(p: vec3f, distP: f32) -> f32 {
  let pixScale = max(distP * 0.0022, 0.002);
  let pixScaleLog = log2(pixScale);
  let s0 = exp2(floor(pixScaleLog));
  let s1 = s0 * 2.0;
  let f = fract(pixScaleLog);
  let q0 = floor(p / s0);
  let q1 = floor(p / s1);
  let h0 = fract(sin(dot(q0, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
  let h1 = fract(sin(dot(q1, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
  return clamp(mix(h0, h1, f), 0.06, 0.94);
}

fn clipReject16(qLoc: vec3f, cA: vec4<f16>, cB: vec4<f16>, rad: f32) -> vec2f {
  let slack = .02 * rad;
  var pushed = 0.;
  let ca = vec4f(cA);
  let la = length(ca.xyz);
  if (la > .5) {
    let sd = (dot(ca.xyz, qLoc) + ca.w) / la;
    let sa = select(slack, 0., la > 1.5);
    if (sd > sa) { return vec2f(1., 0.); }
    if (la <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  let cb = vec4f(cB);
  let lb = length(cb.xyz);
  if (lb > .5) {
    let sd = (dot(cb.xyz, qLoc) + cb.w) / lb;
    let sb = select(slack, 0., lb > 1.5);
    if (sd > sb) { return vec2f(1., 0.); }
    if (lb <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  return vec2f(0., pushed);
}

fn evalSumAtC(
  p: vec3f, hasHit: bool, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32
) -> EvalResC {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu; var bestFl = 0u; var bestSt = 0.05;
  let shScale = uR.wave.y; let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let uvOn = uR.env.z > .5;
  let fixFlags = u32(uR.shFwd.w + 0.5);
  let useClip = (fixFlags & 2u) != 0u;
  let useDs = (fixFlags & 4u) != 0u;
  let loadClip = uvOn || useClip;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
    }
    if (hasHit) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let q = p - pk.p_ph.xyz;
        let d2 = dot(q, q);
        if (d2 > f32(pk.n_rc2.w)) { continue; }
        let cl = shClip[k];
        if (useClip && clipReject16(q, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
        var wn = vec3f(pk.n_rc2.xyz);
        if (useDs && f32(pk.col_fl.w) > 0.5 && dot(wn, n0) < 0.) { wn = -wn; }
        let dn = dot(q, wn);
        let du = dot(q, vec3f(cl.t1_inv2.xyz));
        let dv2 = max(d2 - dn * dn - du * du, 0.0);
        let invSt1 = f32(pk.inv_a_s.x);
        let invSt2 = f32(cl.t1_inv2.w);
        let invSn = f32(pk.inv_a_s.y);
        let ut = (du * du) * (invSt1 * invSt1 * 0.5) + dv2 * (invSt2 * invSt2 * 0.5);
        let un = (dn * dn) * (invSn * invSn * 0.5);
        let arg = -(ut + un);
        if (arg < -11.5) { continue; }
        let w = f32(pk.inv_a_s.z) * exp(arg);
        if (w < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn, n0) < gateCos) { env += w; continue; }
        let kLoc = invSn * 1.55;
        let ph = kLoc * dn;
        re += w * cos(ph); im += w * sin(ph);
        grown += w; env += w;
        nSum += w * wn;
        cSum += w * vec3f(pk.col_fl.rgb);
        gSum += w * vec3f(pk.gi_pad.rgb);
        if (w > bestW) {
          bestW = w;
          bestP = pk.p_ph.xyz;
          bestFl = u32(f32(pk.gi_pad.w) + 0.5);
          bestSrc = cl.srcIdx;
          bestSt = f32(cl.st_ds.x);
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalResC(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc, bestFl, bestSt);
}

fn countWorkAtC(
  p: vec3f, isAct: bool, n0: vec3f, totalW: f32,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32
) -> vec2u {
  var passedDist = 0u;
  var contrib1 = 0u;
  let shScale = uR.wave.y; let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let wCut = totalW * 0.01;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
    }
    if (isAct) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let q = p - pk.p_ph.xyz;
        let d2 = dot(q, q);
        if (d2 > f32(pk.n_rc2.w)) { continue; }
        let cl = shClip[k];
        if (useClip && clipReject16(q, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
        passedDist += 1u;
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(q, wn);
        let du = dot(q, vec3f(cl.t1_inv2.xyz));
        let dv2 = max(d2 - dn * dn - du * du, 0.0);
        let invSt1 = f32(pk.inv_a_s.x);
        let invSt2 = f32(cl.t1_inv2.w);
        let invSn = f32(pk.inv_a_s.y);
        let ut = (du * du) * (invSt1 * invSt1 * 0.5) + dv2 * (invSt2 * invSt2 * 0.5);
        let un = (dn * dn) * (invSn * invSn * 0.5);
        let arg = -(ut + un);
        if (arg < -11.5) { continue; }
        let w = f32(pk.inv_a_s.z) * exp(arg);
        if (w < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn, n0) < gateCos) { continue; }
        if (w > wCut) { contrib1 += 1u; }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return vec2u(passedDist, contrib1);
}

fn sampleSunShadowC(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(uR.shUp.w, 512.0);
  let bias = uR.sunCol_bias.w;
  let zRef = clamp(sz - bias, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 2.2 * invRes;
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

fn evalScreenLanternC(p: vec3f, n: vec3f, rd: vec3f, baseCol: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let L = toL / d;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let gMin = uR.gridMin.xyz; let gInv = uR.gridInv.xyz; let gDim = vec3i(uR.gridDim.xyz);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, uR.gridInv.w, &giCells, &giCellIdx, &surfels);
  let Hh = normalize(L - rd);
  let spec = pow(max(dot(n, Hh), 0.0), 36.0) * 0.14;
  return lCol.rgb * (att * vis * (baseCol * ndl + vec3f(spec)));
}

fn addLanternOrbC(col: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return col; }
  let oc = lPos.xyz - ro;
  let tca = dot(oc, rd);
  if (tca <= 0.05 || tca >= tSurf) { return col; }
  let d2 = dot(oc, oc) - tca * tca;
  let r = lPos.w;
  if (d2 < r * r) { return lCol.rgb * 1.4 + vec3f(1.2); }
  let halo = exp(-d2 / (r * r * 14.0)) * 0.22;
  return col + lCol.rgb * halo;
}

@compute @workgroup_size(16, 16)
fn csMainCmp(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.xy * 16u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;
  let pOff = (px.y * W + px.x) * 8u;

  let useBuckets = (u32(uR.gridMin.w + 0.5) & 2u) != 0u;
  let maxRefs = u32(uR.opt.y);
  let tileId = wid.y * u32(uR.view.z) + wid.x;
  let tileBase = tileId * 8u;
  if (lid == 0u) {
    if (useBuckets) {
      shTStart = min(rOffsets[tileBase], maxRefs);
      shTEnd = min(rOffsets[tileBase + 8u], maxRefs);
    } else {
      shTStart = rOffsets[tileId];
      shTEnd = min(rOffsets[tileId + 1u], maxRefs);
    }
    atomicStore(&shAnyHit, 0u);
    atomicStore(&shAnyMiss, 0u);
    atomicStore(&shNeedR2, 0u);
    atomicStore(&shMinT, 0x7f7fffffu);
    atomicStore(&shMaxT, 0u);
    atomicStore(&shSlabCnt, 0u);
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);
  if (lid == 0u) {
    atomicAdd(&tileStats[0], tCount);
    atomicAdd(&tileStats[3], 1u);
  }

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let cosRay = dot(rd, uR.fwd_far.xyz);
  let bg = skyCol(rd) * 1.15;

  if (tCount == 0u) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
      cmpWork[pOff + 0u] = bitcast<u32>(80.0);
      cmpWork[pOff + 1u] = 0u;
      cmpWork[pOff + 2u] = 0u;
      cmpWork[pOff + 3u] = 0u;
      cmpWork[pOff + 4u] = 0u;
      cmpWork[pOff + 5u] = 0u;
      cmpWork[pOff + 6u] = 0u;
      cmpWork[pOff + 7u] = 0u;
    }
    return;
  }

  let cachedInShared = !useBuckets && (tCount <= BATCH);
  var t0 = 1e9; var z0 = 1e9; var hit0 = false; var n0 = vec3f(0., 1., 0.); var k0 = uR.wave.x;
  let discMul = uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let fixFlags = u32(uR.shFwd.w + 0.5);
  let useClip = (fixFlags & 2u) != 0u;
  let alphaSky = (fixFlags & 1u) != 0u;
  let useDs = (fixFlags & 4u) != 0u;
  let useFallthrough = (fixFlags & 8u) != 0u;
  let useHashed = (fixFlags & 16u) != 0u;
  var seedTested = 0u;
  var seedFront = 0u;
  var stopBkt = 8u;

  if (useBuckets) {
    for (var b = 0u; b < 8u; b++) {
      let bStart = min(rOffsets[tileBase + b], maxRefs);
      let bEnd = min(rOffsets[tileBase + b + 1u], maxRefs);
      if (bEnd <= bStart) { continue; }
      let bmZ = bktMinZC(b);
      if (b > 0u) {
        if (lid == 0u) { atomicStore(&shAnyOpen, 0u); }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) { atomicStore(&shAnyOpen, 1u); }
        workgroupBarrier();
        if (lid == 0u) { shOpenU = atomicLoad(&shAnyOpen); }
        if (workgroupUniformLoad(&shOpenU) == 0u) { stopBkt = b; break; }
      }
      let bCnt = bEnd - bStart;
      for (var base = 0u; base < bCnt; base += BATCH) {
        let cnt = min(BATCH, bCnt - base);
        if (lid < cnt) {
          let vid = rTilePkts[min(bStart + base + lid, maxRefs - 1u)];
          shEval[lid] = rEval[vid];
          shClip[lid] = rClip[vid];
        }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) {
          seedTested += cnt;
          for (var k = 0u; k < cnt; k++) {
            let pk = shEval[k];
            let cl = shClip[k];
            var wn = vec3f(pk.n_rc2.xyz);
            let kLoc = f32(pk.inv_a_s.y) * 1.55;
            let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / kLoc);
            var dn = dot(rd, wn);
            if (useDs && f32(cl.st_ds.y) > 0.5 && dn > 0.) { wn = -wn; dn = -dn; }
            if (dn >= -visFace) { continue; }
            seedFront += 1u;
            let t = dot(pk.p_ph.xyz - ro, wn) / dn;
            if (t <= uR.up_near.w || t >= t0) { continue; }
            let dv = ro + rd * t - pk.p_ph.xyz;
            let du = dot(dv, vec3f(cl.t1_inv2.xyz));
            let dv2 = max(dot(dv, dv) - du * du, 0.0);
            let invSt1 = f32(pk.inv_a_s.x);
            let invSt2 = f32(cl.t1_inv2.w);
            if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul * discMul) { continue; }
            if (useClip && clipReject16(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
            t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = f32(pk.inv_a_s.y) * 1.55;
          }
        }
        workgroupBarrier();
      }
    }
  } else {
    for (var base = 0u; base < tCount; base += BATCH) {
      let cnt = min(BATCH, tCount - base);
      if (lid < cnt) {
        let vid = rTilePkts[min(tStart + base + lid, maxRefs - 1u)];
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
      if (inBounds) {
        seedTested += cnt;
        for (var k = 0u; k < cnt; k++) {
          let pk = shEval[k];
          let cl = shClip[k];
          var wn = vec3f(pk.n_rc2.xyz);
          let kLoc = f32(pk.inv_a_s.y) * 1.55;
          let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / kLoc);
          var dn = dot(rd, wn);
          if (useDs && f32(cl.st_ds.y) > 0.5 && dn > 0.) { wn = -wn; dn = -dn; }
          if (dn >= -visFace) { continue; }
          seedFront += 1u;
          let t = dot(pk.p_ph.xyz - ro, wn) / dn;
          if (t <= uR.up_near.w || t >= t0) { continue; }
          let dv = ro + rd * t - pk.p_ph.xyz;
          let du = dot(dv, vec3f(cl.t1_inv2.xyz));
          let dv2 = max(dot(dv, dv) - du * du, 0.0);
          let invSt1 = f32(pk.inv_a_s.x);
          let invSt2 = f32(cl.t1_inv2.w);
          if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul * discMul) { continue; }
          if (useClip && clipReject16(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
          t0 = t; hit0 = true; n0 = wn; k0 = f32(pk.inv_a_s.y) * 1.55;
        }
      }
      if (!cachedInShared) { workgroupBarrier(); }
    }
  }

  if (inBounds) {
    if (hit0) {
      atomicStore(&shAnyHit, 1u);
      let tb = bitcast<u32>(t0);
      atomicMin(&shMinT, tb);
      atomicMax(&shMaxT, tb);
    } else {
      atomicStore(&shAnyMiss, 1u);
    }
  }
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    shMissU = atomicLoad(&shAnyMiss);
    shMaxTU = atomicLoad(&shMaxT);
  }
  let anyHit = workgroupUniformLoad(&shHitU) > 0u;
  let allHit = workgroupUniformLoad(&shMissU) == 0u;
  let tileMaxT = bitcast<f32>(workgroupUniformLoad(&shMaxTU));

  if (!anyHit) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbC(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
      cmpWork[pOff + 0u] = bitcast<u32>(80.0);
      cmpWork[pOff + 1u] = 0u;
      cmpWork[pOff + 2u] = seedFront;
      cmpWork[pOff + 3u] = 0u;
      cmpWork[pOff + 4u] = tCount;
      cmpWork[pOff + 5u] = seedTested;
      cmpWork[pOff + 6u] = 0u;
      cmpWork[pOff + 7u] = 0u;
    }
    return;
  }

  let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
  // Count share of binned packets hidden behind a nearer surface for the whole tile
  if (allHit) {
    if (lid == 0u) { atomicAdd(&tileStats[4], 1u); }
    for (var off = lid; off < tCount; off += 256u) {
      let vid = rTilePkts[min(tStart + off, maxRefs - 1u)];
      let pk = rEval[vid];
      let rCut = sqrt(f32(pk.n_rc2.w));
      let d = length(pk.p_ph.xyz - ro);
      if (d - rCut > tileMaxT) {
        atomicAdd(&tileStats[1], 1u);
      }
    }
  }

  let K = uR.wave.x;
  var scanCount = tCount;
  if (useBuckets) {
    var evalEndB = stopBkt;
    for (var b = stopBkt; b < 8u; b++) {
      if (bktMinZC(b) <= tileMaxT + 1.6) { evalEndB = b + 1u; } else { break; }
    }
    let scanEnd = min(rOffsets[tileBase + evalEndB], maxRefs);
    scanCount = select(0u, scanEnd - tStart, scanEnd > tStart);
  }
  var effCached = cachedInShared;
  var effCount = scanCount;
  var useSlab = false;
  if (!cachedInShared) {
    if (useBuckets && scanCount <= BATCH) {
      if (lid < scanCount) {
        let vid = rTilePkts[min(tStart + lid, maxRefs - 1u)];
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
      effCached = true;
    } else {
      let maxShift = 12.6 / K;
      for (var off = lid; off < scanCount; off += 256u) {
        let vid = rTilePkts[min(tStart + off, maxRefs - 1u)];
        let pk = rEval[vid];
        let rCut = sqrt(f32(pk.n_rc2.w));
        let d = length(pk.p_ph.xyz - ro);
        let pad = rCut + maxShift;
        if (d + pad >= tileMinT && d - pad <= tileMaxT) {
          let s = atomicAdd(&shSlabCnt, 1u);
          if (s < 256u) { shSlabVid[s] = vid; }
        }
      }
      workgroupBarrier();
      if (lid == 0u) { shSlabU = atomicLoad(&shSlabCnt); }
      let slabCnt = workgroupUniformLoad(&shSlabU);
      if (slabCnt <= 256u) {
        useSlab = true;
        effCount = slabCnt;
        if (slabCnt <= BATCH) {
          if (lid < slabCnt) {
            let vid = shSlabVid[lid];
            shEval[lid] = rEval[vid];
            shClip[lid] = rClip[vid];
          }
          workgroupBarrier();
          effCached = true;
        }
      }
    }
  }
  if (lid == 0u) {
    atomicAdd(&tileStats[2], effCount);
    if (useSlab) { atomicAdd(&tileStats[5], 1u); }
  }

  let s1 = evalSumAtC(ro + rd * t0, inBounds && hit0, n0, tStart, effCount, effCached, useSlab, lid);
  var t1 = t0; var ok1 = false; var conv = false;
  if (inBounds && hit0) {
    let A = s1.a; let B = s1.n;
    let norm = A.w / max(A.z, 1e-20);
    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
    let n1 = normalize(B + vec3f(1e-12));
    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;
    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
    let lim = 3.14159 / k0 / max(-slope, .25);
    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);
    if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
  let needR2 = workgroupUniformLoad(&shR2U) > 0u;
  var s2 = s1;
  var pEval = ro + rd * t0;
  if (needR2) {
    let s2n = evalSumAtC(ro + rd * t1, inBounds && ok1 && !conv, n0, tStart, effCount, effCached, useSlab, lid);
    if (!conv && s2n.a.z > 1e-5) { s2 = s2n; pEval = ro + rd * t1; }
  }

  let workSum = countWorkAtC(pEval, inBounds && ok1, n0, s2.a.z, tStart, effCount, effCached, useSlab, lid);

  var colOut = bg;
  var tFinal = 80.0;
  var hitFinal = 0u;
  var pktFl = 0u;
  var pktMat = -1i;
  var pktN = vec3f(0.0, 1.0, 0.0);
  var needLayer = false;
  var tMinNext = uR.up_near.w;
  let viewMode = i32(uR.env.y + 0.5);

  if (inBounds && ok1) {
    let A2 = s2.a; let B2 = s2.n;
    let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);
    let n2 = normalize(B2 + vec3f(1e-12));
    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;
    if (ok) {
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / k0 / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);
      let pHit = ro + rd * t;
      var n = n2; if (dot(n, rd) > 0.) { n = -n; }
      var baseCol = s2.c / max(A2.z, 1e-20);
      var cutSky = false;
      var curMat = -1i;
      if (s2.bestSrc != 0xffffffffu) {
        let uvr = rPktUv[s2.bestSrc];
        if (uvr.tx.x > -.5) {
          curMat = i32(uvr.tx.x + .5);
          if (uR.env.z > .5) {
            let qf = pHit - s2.bestP;
            let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
            let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
            let distP = length(pHit - ro);
            let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
            let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, curMat, lod);
            let aThresh = select(0.42, hashedAlphaThreshC(pHit, distP), useHashed);
            if (texel.a >= aThresh) {
              baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
            } else if (useFallthrough) {
              cutSky = true;
              needLayer = true;
              tMinNext = t + max(0.012, 0.22 * s2.bestSt);
            } else if (alphaSky) {
              cutSky = true;
            }
          }
        }
      }
      if (!cutSky) {
        let giCol = (s2.g / max(A2.z, 1e-20)) * uR.env.x;
        let sunVis = sampleSunShadowC(pHit, n, vec2f(px));
        let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
        let Hh = normalize(uR.sunDir_int.xyz - rd);
        let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
        var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
        lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
        lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
        lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
        if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
        else { lit += baseCol * giCol; }
        let fogF = 1.0 - exp(-t * 0.0045);
        colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
        tFinal = t;
        hitFinal = 1u;
        pktFl = s2.bestFl;
        pktMat = curMat;
        pktN = n;
      }
    }
  }

  if (useFallthrough) {
    for (var layer = 1u; layer < 3u; layer++) {
      if (lid == 0u) { atomicStore(&shNeedLayer, 0u); }
      workgroupBarrier();
      if (inBounds && needLayer) { atomicStore(&shNeedLayer, 1u); }
      workgroupBarrier();
      if (lid == 0u) { shLayerU = atomicLoad(&shNeedLayer); }
      if (workgroupUniformLoad(&shLayerU) == 0u) { break; }

      var tl0 = 1e9; var hl0 = false; var nl0 = vec3f(0., 1., 0.); var kl0 = uR.wave.x;
      for (var base = 0u; base < tCount; base += BATCH) {
        let cnt = min(BATCH, tCount - base);
        if (!cachedInShared) {
          if (lid < cnt) {
            let vid = rTilePkts[min(tStart + base + lid, maxRefs - 1u)];
            shEval[lid] = rEval[vid];
            shClip[lid] = rClip[vid];
          }
          workgroupBarrier();
        }
        if (inBounds && needLayer) {
          for (var k = 0u; k < cnt; k++) {
            let pk = shEval[k];
            let cl = shClip[k];
            var wn = vec3f(pk.n_rc2.xyz);
            let kLoc = f32(pk.inv_a_s.y) * 1.55;
            let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / kLoc);
            var dn = dot(rd, wn);
            if (useDs && f32(cl.st_ds.y) > 0.5 && dn > 0.) { wn = -wn; dn = -dn; }
            if (dn >= -visFace) { continue; }
            let t = dot(pk.p_ph.xyz - ro, wn) / dn;
            if (t <= tMinNext || t >= tl0) { continue; }
            let dv = ro + rd * t - pk.p_ph.xyz;
            let du = dot(dv, vec3f(cl.t1_inv2.xyz));
            let dv2 = max(dot(dv, dv) - du * du, 0.0);
            let invSt1 = f32(pk.inv_a_s.x);
            let invSt2 = f32(cl.t1_inv2.w);
            if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul * discMul) { continue; }
            if (useClip && clipReject16(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)).x > 0.5) { continue; }
            tl0 = t; hl0 = true; nl0 = wn; kl0 = f32(pk.inv_a_s.y) * 1.55;
          }
        }
        if (!cachedInShared) { workgroupBarrier(); }
      }
      let sl = evalSumAtC(ro + rd * tl0, inBounds && needLayer && hl0, nl0, tStart, tCount, cachedInShared, false, lid);
      if (inBounds && needLayer) {
        needLayer = false;
        if (hl0 && sl.a.z > 1e-5) {
          let Al = sl.a; let Bl = sl.n;
          let lenL = length(Al.xy); let thL = atan2(Al.y, Al.x);
          let nL = normalize(Bl + vec3f(1e-12));
          if (dot(rd, nL) <= -uR.test.y * 0.25) {
            let slopeL = min(dot(rd, Bl) / max(lenL, 1e-20), -uR.test.w);
            let limL = 3.14159 / kl0 / max(-slopeL, .25);
            let t = tl0 - clamp((thL / kl0) / slopeL, -limL, limL);
            let pHit = ro + rd * t;
            var n = nL; if (dot(n, rd) > 0.) { n = -n; }
            var baseCol = sl.c / max(Al.z, 1e-20);
            var cutAgain = false;
            var curMatL = -1i;
            if (sl.bestSrc != 0xffffffffu) {
              let uvr = rPktUv[sl.bestSrc];
              if (uvr.tx.x > -.5) {
                curMatL = i32(uvr.tx.x + .5);
                if (uR.env.z > .5) {
                  let qf = pHit - sl.bestP;
                  let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
                  let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
                  let distP = length(pHit - ro);
                  let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
                  let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, curMatL, lod);
                  let aThresh = select(0.42, hashedAlphaThreshC(pHit, distP), useHashed);
                  if (texel.a >= aThresh) {
                    baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
                  } else {
                    cutAgain = true;
                    needLayer = true;
                    tMinNext = t + max(0.012, 0.22 * sl.bestSt);
                  }
                }
              }
            }
            if (!cutAgain) {
              let giCol = (sl.g / max(Al.z, 1e-20)) * uR.env.x;
              let sunVis = sampleSunShadowC(pHit, n, vec2f(px));
              let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
              let Hh = normalize(uR.sunDir_int.xyz - rd);
              let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
              var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
              lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
              lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
              lit += evalScreenLanternC(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
              if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
              else { lit += baseCol * giCol; }
              let fogF = 1.0 - exp(-t * 0.0045);
              colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
              tFinal = t;
              hitFinal = 1u;
              pktFl = sl.bestFl;
              pktMat = curMatL;
              pktN = n;
            }
          }
        }
      }
    }
  }

  if (inBounds) {
    colOut = addLanternOrbC(colOut, ro, rd, tFinal, uR.lan0Pos, uR.lan0Col);
    colOut = addLanternOrbC(colOut, ro, rd, tFinal, uR.lan1Pos, uR.lan1Col);
    colOut = addLanternOrbC(colOut, ro, rd, tFinal, uR.lan2Pos, uR.lan2Col);
    let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
    let mapped = clamp(pow(acesTonemap(max(colOut, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
    let packedFl = (pktFl & 7u) | ((u32(max(pktMat + 1, 0)) & 255u) << 3u) | (select(0u, 1u, pktN.z < 0.0) << 11u) | (hitFinal << 12u);
    cmpWork[pOff + 0u] = bitcast<u32>(tFinal);
    cmpWork[pOff + 1u] = packedFl;
    cmpWork[pOff + 2u] = seedFront;
    cmpWork[pOff + 3u] = select(0u, pack2x16snorm(pktN.xy), hitFinal > 0u);
    cmpWork[pOff + 4u] = tCount;
    cmpWork[pOff + 5u] = seedTested;
    cmpWork[pOff + 6u] = workSum.x;
    cmpWork[pOff + 7u] = workSum.y;
  }
}
`;

// ============================================================ STEP 6: REAL TRANSPARENCY (4 COLOURED GLASS PANES)
// 1. SHADER_SPONZA_OIT_TRI: Linear-HDR opaque Sponza + Sorted Glass Ref + McGuire & Bavoil (2013) WBOIT + Tonemap Blit
// 2. SHADER_SPONZA_OIT_PKT: Multi-layer front-to-back wave-packet OIT (exact up to 5 layers, zero global sort!)
export const SHADER_SPONZA_OIT_TRI = SPONZA_COMMON + /* wgsl */`
struct TriU {
  vp: mat4x4f, camPos: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  misc: vec4f, // x: shadowOn, y: exposure, z: uvOn, w: pad
};
@group(0) @binding(0) var<uniform> tu: TriU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;

struct TriIn { @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv_tex_fl: vec4f };
struct TriOut { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) uv_tex_fl: vec4f };

@vertex fn vsTriLin(in: TriIn) -> TriOut {
  var o: TriOut; o.pos = tu.vp * vec4f(in.p, 1.); o.wp = in.p; o.wn = in.n; o.uv_tex_fl = in.uv_tex_fl; return o;
}
fn triSunShO(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}
@fragment fn fsTriLin(in: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(in.uv_tex_fl.z + 0.5);
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let toP = in.wp - tu.camPos.xyz;
  let dist = length(toP);
  let rd = toP / max(dist, 1e-6);
  if (dot(n, rd) > 0.) { n = -n; }
  let sunVis = triSunShO(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + vec3f(0.08, 0.09, 0.11));
  return vec4f(lit, dist); // rgb = linear HDR opaque background, a = world ray distance
}

struct GlassIn { @location(0) p: vec3f, @location(1) rgba: vec4f };
struct GlassOut { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) rgba: vec4f };
@vertex fn vsGlass(in: GlassIn) -> GlassOut {
  var o: GlassOut; o.pos = tu.vp * vec4f(in.p, 1.); o.wp = in.p; o.rgba = in.rgba; return o;
}
@fragment fn fsGlassSorted(in: GlassOut) -> @location(0) vec4f {
  return vec4f(in.rgba.rgb * 1.15, in.rgba.a);
}

// McGuire & Bavoil (2013) Weighted Blended OIT (Eq. 7 depth weight)
struct WboitOut { @location(0) accum: vec4f, @location(1) reveal: vec4f };
@fragment fn fsGlassWboit(in: GlassOut) -> WboitOut {
  let col = in.rgba.rgb * 1.15;
  let a = in.rgba.a;
  let z = max(length(in.wp - tu.camPos.xyz), 0.1);
  let z5 = z / 5.0;
  let z200 = z / 200.0;
  let w = a * clamp(10.0 / (1e-5 + z5 * z5 + z200 * z200 * z200 * z200 * z200 * z200), 1e-2, 3e3);
  return WboitOut(vec4f(col * a * w, a * w), vec4f(a, a, a, a));
}
`;

export const SHADER_SPONZA_OIT_COMP = SPONZA_COMMON + /* wgsl */`
struct CompU { expo: f32, mode: f32, pad0: f32, pad1: f32 }; // mode 0: tonemap bgTex, mode 1: WBOIT composite + tonemap
@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var bgTex: texture_2d<f32>;
@group(0) @binding(2) var accTex: texture_2d<f32>;
@group(0) @binding(3) var revTex: texture_2d<f32>;

@vertex fn vsOitComp(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
  return vec4f(p[i], 0., 1.);
}
@fragment fn fsOitComp(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let xy = vec2i(p.xy);
  var lin = textureLoad(bgTex, xy, 0).rgb;
  if (cu.mode > 0.5) {
    let acc = textureLoad(accTex, xy, 0);
    let rev = clamp(textureLoad(revTex, xy, 0).r, 0.0, 1.0);
    let avg = acc.rgb / max(acc.a, 1e-5);
    lin = avg * (1.0 - rev) + lin * rev;
  }
  let mapped = pow(acesTonemap(max(lin, vec3f(0.)) * cu.expo), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// Multi-layer front-to-back wave-packet OIT compute shader (exact up to 5 layers, zero global sort!)
// Translucent packets are tagged with (flags & 4u) != 0u (gi_pad.w) and carry alpha in inv_a_s.w (pk.attr.z).
// Supports both full wave-packet scene (isoBg == 0) and isolated glass over triangle bgTex (isoBg == 1) for pure OIT RMSE.
export const SHADER_SPONZA_OIT_PKT = 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rEval: array<ProjEval16>;
@group(0) @binding(2) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(3) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(9) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(10) var atlasSmp: sampler;
@group(0) @binding(11) var bgLinTex: texture_2d<f32>; // rgb = linear triangle bg, a = world distance (used when isoBg == 1)

const BATCH = 64u;
var<workgroup> shEval: array<ProjEval16, 64>;
var<workgroup> shClip: array<ProjClip16, 64>;
var<workgroup> shNeedMore: atomic<u32>;
var<workgroup> shTStart: u32;
var<workgroup> shTEnd: u32;
var<workgroup> shMoreU: u32;

fn clipRejectOit(qLoc: vec3f, cA: vec4<f16>, cB: vec4<f16>, rad: f32) -> f32 {
  let slack = .02 * rad;
  let ca = vec4f(cA); let la = length(ca.xyz);
  if (la > .5) {
    let sd = (dot(ca.xyz, qLoc) + ca.w) / la;
    if (sd > select(slack, 0., la > 1.5)) { return 1.; }
  }
  let cb = vec4f(cB); let lb = length(cb.xyz);
  if (lb > .5) {
    let sd = (dot(cb.xyz, qLoc) + cb.w) / lb;
    if (sd > select(slack, 0., lb > 1.5)) { return 1.; }
  }
  return 0.;
}

fn sunShOit(p: vec3f, n: vec3f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - uR.sunCol_bias.w, 0.0, 1.0));
}

@compute @workgroup_size(16, 16)
fn csOitMain(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.xy * 16u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;

  if (lid == 0u) {
    let tileId = wid.y * u32(uR.view.z) + wid.x;
    shTStart = rOffsets[tileId];
    shTEnd = min(rOffsets[tileId + 1u], u32(uR.opt.y));
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let isoBg = (u32(uR.gridMin.w + 0.5) & 1u) != 0u;
  let bgSample = select(vec4f(skyCol(rd) * 1.15, 80.0), textureLoad(bgLinTex, vec2i(px), 0), isoBg && inBounds);

  let cachedInShared = tCount <= BATCH;
  if (cachedInShared) {
    if (lid < tCount) {
      let vid = rTilePkts[min(tStart + lid, u32(uR.opt.y) - 1u)];
      shEval[lid] = rEval[vid];
      shClip[lid] = rClip[vid];
    }
    workgroupBarrier();
  }

  let discMul = uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let maxRefs = u32(uR.opt.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let useDs = (u32(uR.shFwd.w + 0.5) & 4u) != 0u;

  var accumCol = vec3f(0.0);
  var trans = 1.0;
  var tMin = uR.up_near.w;
  var done = !inBounds || (tCount == 0u);
  let tMaxIso = select(1e9, bgSample.a, isoBg);

  // Up to 5 front-to-back layers peeled directly from the tile list (no global sort!)
  for (var layer = 0u; layer < 5u; layer++) {
    if (lid == 0u) { atomicStore(&shNeedMore, 0u); }
    workgroupBarrier();
    if (!done) { atomicStore(&shNeedMore, 1u); }
    workgroupBarrier();
    if (lid == 0u) { shMoreU = atomicLoad(&shNeedMore); }
    if (workgroupUniformLoad(&shMoreU) == 0u) { break; }

    var t0 = tMaxIso; var hit0 = false; var n0 = vec3f(0., 1., 0.);
    var hCol = vec3f(0.); var hAlpha = 1.0; var hFl = 0u; var hSt = 0.05; var hSrc = 0xffffffffu; var hPktP = vec3f(0.);

    for (var base = 0u; base < tCount; base += BATCH) {
      let cnt = min(BATCH, tCount - base);
      if (!cachedInShared) {
        if (lid < cnt) {
          let vid = rTilePkts[min(tStart + base + lid, maxRefs - 1u)];
          shEval[lid] = rEval[vid];
          shClip[lid] = rClip[vid];
        }
        workgroupBarrier();
      }
      if (!done) {
        for (var k = 0u; k < cnt; k++) {
          let pk = shEval[k];
          let fl = u32(f32(pk.gi_pad.w) + 0.5);
          let isGlass = (fl & 4u) != 0u;
          if (isoBg && !isGlass) { continue; }
          let cl = shClip[k];
          var wn = vec3f(pk.n_rc2.xyz);
          let kLoc = f32(pk.inv_a_s.y) * 1.55;
          let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / kLoc);
          var dn = dot(rd, wn);
          if ((isGlass || (useDs && f32(cl.st_ds.y) > 0.5)) && dn > 0.) { wn = -wn; dn = -dn; }
          if (dn >= -visFace) { continue; }
          let t = dot(pk.p_ph.xyz - ro, wn) / dn;
          if (t <= tMin || t >= t0) { continue; }
          let dv = ro + rd * t - pk.p_ph.xyz;
          let du = dot(dv, vec3f(cl.t1_inv2.xyz));
          let dv2 = max(dot(dv, dv) - du * du, 0.0);
          let invSt1 = f32(pk.inv_a_s.x);
          let invSt2 = f32(cl.t1_inv2.w);
          let st = f32(cl.st_ds.x);
          if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul * discMul) { continue; }
          if (useClip && clipRejectOit(dv, cl.clipA, cl.clipB, st) > 0.5) { continue; }
          t0 = t; hit0 = true; n0 = wn;
          hCol = vec3f(pk.col_fl.rgb);
          hAlpha = select(1.0, f32(pk.inv_a_s.w), isGlass);
          hFl = fl; hSt = st; hSrc = cl.srcIdx; hPktP = pk.p_ph.xyz;
        }
      }
      if (!cachedInShared) { workgroupBarrier(); }
    }

    if (!done) {
      if (!hit0) {
        accumCol += trans * bgSample.rgb;
        trans = 0.0;
        done = true;
      } else if ((hFl & 4u) != 0u) {
        // Translucent glass layer: exact front-to-back Porter-Duff composite!
        let glassRad = hCol * 1.15;
        accumCol += trans * glassRad * hAlpha;
        trans *= (1.0 - hAlpha);
        tMin = t0 + 0.04; // step cleanly past this glass pane to find the next pane or opaque wall
        if (trans < 0.01) { done = true; }
      } else {
        // Opaque wave-packet surface behind the glass
        let pHit = ro + rd * t0;
        var baseCol = hCol;
        var cutOut = false;
        if (uR.env.z > .5 && hSrc != 0xffffffffu) {
          let uvr = rPktUv[hSrc];
          if (uvr.tx.x > -.5) {
            let qf = pHit - hPktP;
            let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
            let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
            let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * t0 * uR.env.w, 1.));
            let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, i32(uvr.tx.x + .5), lod);
            if (texel.a >= 0.42) { baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw; }
            else { cutOut = true; }
          }
        }
        if (cutOut) {
          tMin = t0 + max(0.012, 0.22 * hSt);
        } else {
          let sunVis = sunShOit(pHit, n0);
          let ndlSun = max(dot(n0, uR.sunDir_int.xyz), 0.0);
          let lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis) + vec3f(0.08, 0.09, 0.11));
          accumCol += trans * lit;
          trans = 0.0;
          done = true;
        }
      }
    }
  }

  if (inBounds) {
    if (trans > 0.001) { accumCol += trans * bgSample.rgb; }
    let mapped = pow(acesTonemap(max(accumCol, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2));
    textureStore(outTex, vec2i(px), vec4f(mapped, 1.0));
  }
}
`;

// ============================================================ DEPTH-ORDERED 16-BUCKET TILE RESOLVE WITH EXACT EARLY EXIT
// Exact conservative tile early exit: every packet in bucket b has camera-Z >= bktMinZ(b).
// As soon as every in-bounds pixel in the 16x16 tile has z0 < bktMinZ(b), buckets b..15 are skipped completely!
export const SHADER_SPONZA_RESOLVE_DB = 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rEval: array<ProjEval16>;
@group(0) @binding(2) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(3) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(9) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(10) var atlasSmp: sampler;
@group(0) @binding(11) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(12) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;

const BATCH = 64u;
var<workgroup> shEval: array<ProjEval16, 64>;
var<workgroup> shClip: array<ProjClip16, 64>;
var<workgroup> shAnyHit: atomic<u32>;
var<workgroup> shAnyOpen: atomic<u32>;
var<workgroup> shNeedR2: atomic<u32>;
var<workgroup> shMinT: atomic<u32>;
var<workgroup> shMaxT: atomic<u32>;
var<workgroup> shSlabCnt: atomic<u32>;
var<workgroup> shSlabVid: array<u32, 256>;
var<workgroup> shHitU: u32;
var<workgroup> shOpenU: u32;
var<workgroup> shMaxTU: u32;
var<workgroup> shR2U: u32;
var<workgroup> shSlabU: u32;

struct EvalResD { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32 };

fn bktMinZ(b: u32) -> f32 {
  return select(0.80 * exp2(f32(b) * (5.0 / 8.0)) * 0.999, 0.0, b == 0u);
}

fn clipRejectD(qLoc: vec3f, cA: vec4<f16>, cB: vec4<f16>, rad: f32) -> f32 {
  let la2 = dot(cA.xyz, cA.xyz);
  if (la2 > 0.25h) {
    let ca = vec4f(cA);
    let la = sqrt(f32(la2));
    if ((dot(ca.xyz, qLoc) + ca.w) / la > select(0.02 * rad, 0., la > 1.5)) { return 1.; }
  }
  let lb2 = dot(cB.xyz, cB.xyz);
  if (lb2 > 0.25h) {
    let cb = vec4f(cB);
    let lb = sqrt(f32(lb2));
    if ((dot(cb.xyz, qLoc) + cb.w) / lb > select(0.02 * rad, 0., lb > 1.5)) { return 1.; }
  }
  return 0.;
}

fn evalSumAtD(
  p: vec3f, hasHit: bool, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32
) -> EvalResD {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu;
  let shScale = uR.wave.y; let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let uvOn = uR.env.z > .5;
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let loadClip = uvOn || useClip;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shEval[lid] = rEval[vid];
        shClip[lid] = rClip[vid];
      }
      workgroupBarrier();
    }
    if (hasHit) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let q = p - pk.p_ph.xyz;
        let d2 = dot(q, q);
        if (d2 > f32(pk.n_rc2.w)) { continue; }
        let cl = shClip[k];
        if (useClip && clipRejectD(q, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(q, wn);
        let du = dot(q, vec3f(cl.t1_inv2.xyz));
        let dv2 = max(d2 - dn * dn - du * du, 0.0);
        let invSt1 = f32(pk.inv_a_s.x);
        let invSt2 = f32(cl.t1_inv2.w);
        let invSn = f32(pk.inv_a_s.y);
        let ut = (du * du) * (invSt1 * invSt1 * 0.5) + dv2 * (invSt2 * invSt2 * 0.5);
        let un = (dn * dn) * (invSn * invSn * 0.5);
        let arg = -(ut + un);
        if (arg < -11.5) { continue; }
        let w = f32(pk.inv_a_s.z) * exp(arg);
        if (w < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn, n0) < gateCos) { env += w; continue; }
        let kLoc = invSn * 1.55;
        let ph = kLoc * dn;
        re += w * cos(ph); im += w * sin(ph);
        grown += w; env += w;
        nSum += w * wn;
        cSum += w * vec3f(pk.col_fl.rgb);
        gSum += w * vec3f(pk.gi_pad.rgb);
        if (uvOn && w > bestW) {
          bestW = w; bestP = pk.p_ph.xyz; bestSrc = cl.srcIdx;
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalResD(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc);
}

fn sampleSunShadowD(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(uR.shUp.w, 512.0);
  let bias = uR.sunCol_bias.w;
  let zRef = clamp(sz - bias, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 2.2 * invRes;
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

fn evalScreenLanternD(p: vec3f, n: vec3f, rd: vec3f, baseCol: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let L = toL / d;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let gMin = uR.gridMin.xyz; let gInv = uR.gridInv.xyz; let gDim = vec3i(uR.gridDim.xyz);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, uR.gridInv.w, &giCells, &giCellIdx, &surfels);
  let Hh = normalize(L - rd);
  let spec = pow(max(dot(n, Hh), 0.0), 36.0) * 0.14;
  return lCol.rgb * (att * vis * (baseCol * ndl + vec3f(spec)));
}

fn addLanternOrbD(col: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return col; }
  let oc = lPos.xyz - ro;
  let tca = dot(oc, rd);
  if (tca <= 0.05 || tca >= tSurf) { return col; }
  let d2 = dot(oc, oc) - tca * tca;
  let r = lPos.w;
  if (d2 < r * r) { return lCol.rgb * 1.4 + vec3f(1.2); }
  let halo = exp(-d2 / (r * r * 14.0)) * 0.22;
  return col + lCol.rgb * halo;
}

@compute @workgroup_size(16, 16)
fn csMainDB(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.xy * 16u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;
  let maxRefs = u32(uR.opt.y);
  let tileBase = (wid.y * u32(uR.view.z) + wid.x) * 8u;

  if (lid == 0u) {
    atomicStore(&shAnyHit, 0u);
    atomicStore(&shNeedR2, 0u);
    atomicStore(&shMinT, 0x7f7fffffu);
    atomicStore(&shMaxT, 0u);
    atomicStore(&shSlabCnt, 0u);
  }
  let tStartAll = min(rOffsets[tileBase], maxRefs);
  let tEndAll = min(rOffsets[tileBase + 8u], maxRefs);
  let tCountAll = select(0u, tEndAll - tStartAll, tEndAll > tStartAll);

  let viewMode = i32(uR.env.y + 0.5);
  if (viewMode == 4) {
    if (inBounds) {
      let heat = clamp(f32(tCountAll) / 140., 0., 1.);
      let c = mix(vec3f(.03, .05, .14), mix(vec3f(.1, .75, .45), vec3f(1., .22, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let cosRay = dot(rd, uR.fwd_far.xyz);
  let bg = skyCol(rd) * 1.15;

  if (tCountAll == 0u) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
    }
    return;
  }

  var t0 = 1e9; var z0 = 1e9; var hit0 = false; var n0 = vec3f(0., 1., 0.); var k0 = uR.wave.x;
  let discMul2 = uR.wave.w * uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let tileSmall = tCountAll <= BATCH;
  var stopBkt = 8u;

  if (tileSmall) {
    // Fast 1-load shared-memory path:
    // 1 load -> zero barriers in bucket walk -> per-pixel exact depth break -> zero slab compaction!
    if (lid < tCountAll) {
      let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
      shEval[lid] = rEval[vid];
      shClip[lid] = rClip[vid];
    }
    workgroupBarrier();
    if (inBounds) {
      for (var b = 0u; b < 8u; b++) {
        if (b > 0u && z0 < bktMinZ(b)) { break; }
        let k0b = min(rOffsets[tileBase + b], maxRefs) - tStartAll;
        let k1b = min(rOffsets[tileBase + b + 1u], maxRefs) - tStartAll;
        for (var k = k0b; k < k1b; k++) {
          let pk = shEval[k];
          let wn = vec3f(pk.n_rc2.xyz);
          let dn = dot(rd, wn);
          if (dn >= -visFace) { continue; }
          let t = dot(pk.p_ph.xyz - ro, wn) / dn;
          if (t <= uR.up_near.w || t >= t0) { continue; }
          let dv = ro + rd * t - pk.p_ph.xyz;
          let cl = shClip[k];
          let du = dot(dv, vec3f(cl.t1_inv2.xyz));
          let dv2 = max(dot(dv, dv) - du * du, 0.0);
          let invSt1 = f32(pk.inv_a_s.x);
          let invSt2 = f32(cl.t1_inv2.w);
          if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) { continue; }
          if (useClip && clipRejectD(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
          t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = f32(pk.inv_a_s.y) * 1.55;
        }
      }
    }
  } else {
    for (var b = 0u; b < 8u; b++) {
      let bStart = min(rOffsets[tileBase + b], maxRefs);
      let bEnd = min(rOffsets[tileBase + b + 1u], maxRefs);
      if (bEnd <= bStart) { continue; }
      let bmZ = bktMinZ(b);
      if (b > 0u) {
        if (lid == 0u) { atomicStore(&shAnyOpen, 0u); }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) { atomicStore(&shAnyOpen, 1u); }
        workgroupBarrier();
        if (lid == 0u) { shOpenU = atomicLoad(&shAnyOpen); }
        if (workgroupUniformLoad(&shOpenU) == 0u) { stopBkt = b; break; }
      }
      let bCnt = bEnd - bStart;
      for (var base = 0u; base < bCnt; base += BATCH) {
        let cnt = min(BATCH, bCnt - base);
        if (lid < cnt) {
          let vid = rTilePkts[min(bStart + base + lid, maxRefs - 1u)];
          shEval[lid] = rEval[vid];
          shClip[lid] = rClip[vid];
        }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) {
          for (var k = 0u; k < cnt; k++) {
            let pk = shEval[k];
            let wn = vec3f(pk.n_rc2.xyz);
            let dn = dot(rd, wn);
            if (dn >= -visFace) { continue; }
            let t = dot(pk.p_ph.xyz - ro, wn) / dn;
            if (t <= uR.up_near.w || t >= t0) { continue; }
            let dv = ro + rd * t - pk.p_ph.xyz;
            let cl = shClip[k];
            let du = dot(dv, vec3f(cl.t1_inv2.xyz));
            let dv2 = max(dot(dv, dv) - du * du, 0.0);
            let invSt1 = f32(pk.inv_a_s.x);
            let invSt2 = f32(cl.t1_inv2.w);
            if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) { continue; }
            if (useClip && clipRejectD(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
            t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = f32(pk.inv_a_s.y) * 1.55;
          }
        }
        workgroupBarrier();
      }
    }
  }

  if (inBounds && hit0) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    shMaxTU = atomicLoad(&shMaxT);
  }
  let anyHit = workgroupUniformLoad(&shHitU) > 0u;
  let tileMaxT = bitcast<f32>(workgroupUniformLoad(&shMaxTU));
  if (!anyHit) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
    }
    return;
  }

  var effCached = tileSmall;
  var effCount = tCountAll;
  var useSlab = false;
  if (!tileSmall) {
    let K = uR.wave.x;
    let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
    let maxShift = 12.6 / K;
    var evalEndB = stopBkt;
    for (var b = stopBkt; b < 8u; b++) {
      if (bktMinZ(b) <= tileMaxT + 1.6) { evalEndB = b + 1u; } else { break; }
    }
    let scanEnd = min(rOffsets[tileBase + evalEndB], maxRefs);
    let scanCount = select(0u, scanEnd - tStartAll, scanEnd > tStartAll);
    effCount = scanCount;
    if (scanCount <= BATCH) {
      if (lid < scanCount) {
        let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
        shEval[lid] = rEval[vid];
        if (uR.env.z > .5 || useClip) { shClip[lid] = rClip[vid]; }
      }
      workgroupBarrier();
      effCached = true;
    } else {
      for (var off = lid; off < scanCount; off += 256u) {
        let vid = rTilePkts[min(tStartAll + off, maxRefs - 1u)];
        let pk = rEval[vid];
        let rCut = sqrt(f32(pk.n_rc2.w));
        let d = length(pk.p_ph.xyz - ro);
        let pad = rCut + maxShift;
        if (d + pad >= tileMinT && d - pad <= tileMaxT) {
          let s = atomicAdd(&shSlabCnt, 1u);
          if (s < 256u) { shSlabVid[s] = vid; }
        }
      }
      workgroupBarrier();
      if (lid == 0u) { shSlabU = atomicLoad(&shSlabCnt); }
      let slabCnt = workgroupUniformLoad(&shSlabU);
      if (slabCnt <= 256u) {
        useSlab = true;
        effCount = slabCnt;
        if (slabCnt <= BATCH) {
          if (lid < slabCnt) {
            let vid = shSlabVid[lid];
            shEval[lid] = rEval[vid];
            shClip[lid] = rClip[vid];
          }
          workgroupBarrier();
          effCached = true;
        }
      }
    }
  }

  let s1 = evalSumAtD(ro + rd * t0, inBounds && hit0, n0, tStartAll, effCount, effCached, useSlab, lid);
  var t1 = t0; var ok1 = false; var conv = false;
  if (inBounds && hit0) {
    let A = s1.a; let B = s1.n;
    let norm = A.w / max(A.z, 1e-20);
    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
    let n1 = normalize(B + vec3f(1e-12));
    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;
    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
    let lim = 3.14159 / k0 / max(-slope, .25);
    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);
    if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
  let needR2 = workgroupUniformLoad(&shR2U) > 0u;
  var s2 = s1;
  if (needR2) {
    let s2n = evalSumAtD(ro + rd * t1, inBounds && ok1 && !conv, n0, tStartAll, effCount, effCached, useSlab, lid);
    if (!conv && s2n.a.z > 1e-5) { s2 = s2n; }
  }

  var colOut = bg;
  var tFinal = 80.0;
  if (inBounds && ok1) {
    let A2 = s2.a; let B2 = s2.n;
    let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);
    let n2 = normalize(B2 + vec3f(1e-12));
    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;
    if (ok) {
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / k0 / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);
      let pHit = ro + rd * t;
      var n = n2; if (dot(n, rd) > 0.) { n = -n; }
      var baseCol = s2.c / max(A2.z, 1e-20);
      if (uR.env.z > .5 && s2.bestSrc != 0xffffffffu) {
        let uvr = rPktUv[s2.bestSrc];
        if (uvr.tx.x > -.5) {
          let qf = pHit - s2.bestP;
          let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
          let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
          let distP = length(pHit - ro);
          let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
          let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, i32(uvr.tx.x + .5), lod);
          if (texel.a >= 0.42) {
            baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
          }
        }
      }
      let giCol = (s2.g / max(A2.z, 1e-20)) * uR.env.x;
      if (viewMode == 3) {
        colOut = giCol * (0.45 + 0.55 * baseCol);
      } else {
        let sunVis = sampleSunShadowD(pHit, n, vec2f(px));
        let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
        let Hh = normalize(uR.sunDir_int.xyz - rd);
        let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
        var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
        lit += evalScreenLanternD(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
        lit += evalScreenLanternD(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
        lit += evalScreenLanternD(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
        if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
        else { lit += baseCol * giCol; }
        let fogF = 1.0 - exp(-t * 0.0045);
        colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
      }
      tFinal = t;
    }
  }

  if (inBounds) {
    if (viewMode != 3) {
      colOut = addLanternOrbD(colOut, ro, rd, tFinal, uR.lan0Pos, uR.lan0Col);
      colOut = addLanternOrbD(colOut, ro, rd, tFinal, uR.lan1Pos, uR.lan1Col);
      colOut = addLanternOrbD(colOut, ro, rd, tFinal, uR.lan2Pos, uR.lan2Col);
    }
    let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
    let mapped = clamp(pow(acesTonemap(max(colOut, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
  }
}
`;

// Dedicated 8x8 tile 8-bucket early-exit resolve shader (4x tighter tile depth slabs -> most tiles stay inside 64-pkt shared cache!)
export const SHADER_SPONZA_RESOLVE_DB8 = SHADER_SPONZA_RESOLVE_DB
  .replace('@compute @workgroup_size(16, 16)\nfn csMainDB(', '@compute @workgroup_size(8, 8)\nfn csMainDB8(')
  .replace('let lid = lid2.y * 16u + lid2.x;\n  let px = wid.xy * 16u + lid2.xy;', 'let lid = lid2.y * 8u + lid2.x;\n  let px = wid.xy * 8u + lid2.xy;')
  .replace('for (var off = lid; off < scanCount; off += 256u)', 'for (var off = lid; off < scanCount; off += 64u)');

function toMlsShader(src, fromFn, toFn) {
  const rep = (s, a, b) => {
    if (!s.includes(a)) throw new Error(`toMlsShader(${toFn}): pattern not found: ${a.slice(0, 60)}`);
    return s.replace(a, b);
  };
  let out = rep(src, `fn ${fromFn}(`, `fn ${toFn}(`);
  out = rep(
    out,
    'let kLoc = invSn * 1.55;\n        let ph = kLoc * dn;\n        re += w * cos(ph); im += w * sin(ph);',
    're += w * dn;'
  );
  out = rep(
    out,
    'let norm = A.w / max(A.z, 1e-20);\n    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);\n    let n1 = normalize(B + vec3f(1e-12));\n    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;\n    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);\n    let lim = 3.14159 / k0 / max(-slope, .25);\n    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);\n    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);',
    'let n1 = normalize(B + vec3f(1e-12));\n    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;\n    let dMean1 = A.x / max(A.z, 1e-20);\n    let slope = min(dot(rd, n1), -uR.test.w);\n    let lim = 2.0 / k0 / max(-slope, .25);\n    t1 = t0 - clamp(dMean1 / slope, -lim, lim);\n    conv = ok1 && abs(dMean1 * k0) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);'
  );
  out = rep(
    out,
    'let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);\n    let n2 = normalize(B2 + vec3f(1e-12));\n    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;\n    if (ok) {\n      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);\n      let lim2 = 3.14159 / k0 / max(-slope2, .25);\n      let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);',
    'let n2 = normalize(B2 + vec3f(1e-12));\n    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;\n    if (ok) {\n      let dMean2 = A2.x / max(A2.z, 1e-20);\n      let slope2 = min(dot(rd, n2), -uR.test.w);\n      let lim2 = 2.0 / k0 / max(-slope2, .25);\n      let t = select(t1 - clamp(dMean2 / slope2, -lim2, lim2), t1, conv);'
  );
  const flOld = 'let lenL = length(Al.xy); let thL = atan2(Al.y, Al.x);\n          let nL = normalize(Bl + vec3f(1e-12));\n          if (dot(rd, nL) <= -uR.test.y * 0.25) {\n            let slopeL = min(dot(rd, Bl) / max(lenL, 1e-20), -uR.test.w);\n            let limL = 3.14159 / kl0 / max(-slopeL, .25);\n            let t = tl0 - clamp((thL / kl0) / slopeL, -limL, limL);';
  if (out.includes(flOld)) {
    out = out.replace(
      flOld,
      'let nL = normalize(Bl + vec3f(1e-12));\n          if (dot(rd, nL) <= -uR.test.y * 0.25) {\n            let dMeanL = Al.x / max(Al.z, 1e-20);\n            let slopeL = min(dot(rd, nL), -uR.test.w);\n            let limL = 2.0 / kl0 / max(-slopeL, .25);\n            let t = tl0 - clamp(dMeanL / slopeL, -limL, limL);'
    );
  }
  return out;
}

// Dedicated 16x16 & 8x8 plain weighted-MLS resolve shaders (zero cos/sin/atan2 in evalSumAtD, guarded by sponza.compare!)
export const SHADER_SPONZA_RESOLVE_DB_MLS = toMlsShader(SHADER_SPONZA_RESOLVE_DB, 'csMainDB', 'csMainDBMls');
export const SHADER_SPONZA_RESOLVE_DB8_MLS = toMlsShader(SHADER_SPONZA_RESOLVE_DB8, 'csMainDB8', 'csMainDB8Mls');

// Fast 1-pass 16x16 db16 + Temporal Hi-Z (zero gbuf, zero csShade, 9 storage bufs runtime / 10 compare; P2 detects disocc via curTileMaxZ < 0)
function makeResolveDBThizShader({ isP2 = false, writeCmp = false } = {}) {
  const fnName = `csMainDBThiz${isP2 ? 'P2' : ''}${writeCmp ? 'Cmp' : ''}`;
  const rep = (s, a, b) => {
    if (!s.includes(a)) throw new Error(`makeResolveDBThizShader(${fnName}): pattern not found: ${a.slice(0, 60)}`);
    return s.replace(a, b);
  };
  let out = SHADER_SPONZA_RESOLVE_DB;
  out = rep(
    out,
    '@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;',
    `@group(0) @binding(13) var<storage, read> giCellIdx: array<u32>;\n@group(0) @binding(14) var<storage, read_write> curTileMaxZ: array<f32>;${writeCmp ? '\n@group(0) @binding(15) var<storage, read_write> cmpBuf: array<vec4u>;' : ''}`
  );
  out = rep(
    out,
    'var<workgroup> shSlabU: u32;',
    `var<workgroup> shSlabU: u32;\nvar<workgroup> shAnyMiss: atomic<u32>;\nvar<workgroup> shMaxZ: atomic<u32>;${isP2 ? '\nvar<workgroup> shDisU: u32;' : ''}`
  );
  if (writeCmp) {
    out = rep(
      out,
      'struct EvalResD { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32 };',
      'struct EvalResD { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32, bestFl: u32 };'
    );
    out = rep(
      out,
      'var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu;',
      'var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu; var bestFl = 0u;'
    );
    out = rep(
      out,
      'if (uvOn && w > bestW) {\n          bestW = w; bestP = pk.p_ph.xyz; bestSrc = cl.srcIdx;\n        }',
      'if (w > bestW) {\n          bestW = w; bestP = pk.p_ph.xyz; bestSrc = cl.srcIdx; bestFl = u32(f32(pk.gi_pad.w) + 0.5);\n        }'
    );
    out = rep(
      out,
      'return EvalResD(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc);',
      'return EvalResD(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc, bestFl);'
    );
    out = out.replaceAll('if (uR.env.z > .5 || useClip) { shClip[lid] = rClip[vid]; }', 'shClip[lid] = rClip[vid];');
  }
  out = rep(
    out,
    'fn csMainDB(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {\n  let lid = lid2.y * 16u + lid2.x;\n  let px = wid.xy * 16u + lid2.xy;\n  let W = u32(uR.view.x); let H = u32(uR.view.y);\n  let inBounds = px.x < W && px.y < H;\n  let maxRefs = u32(uR.opt.y);\n  let tileBase = (wid.y * u32(uR.view.z) + wid.x) * 8u;',
    `fn ${fnName}(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {\n  let lid = lid2.y * 16u + lid2.x;\n  let tileId = wid.y * u32(uR.view.z) + wid.x;${isP2 ? '\n  if (lid == 0u) { shDisU = select(0u, 1u, curTileMaxZ[tileId] < 0.0); }\n  if (workgroupUniformLoad(&shDisU) == 0u) { return; }' : ''}\n  let px = wid.xy * 16u + lid2.xy;\n  let W = u32(uR.view.x); let H = u32(uR.view.y);\n  let inBounds = px.x < W && px.y < H;\n  let maxRefs = u32(uR.opt.y);\n  let tileBase = tileId * 8u;`
  );
  out = rep(
    out,
    'atomicStore(&shSlabCnt, 0u);',
    'atomicStore(&shAnyMiss, 0u);\n    atomicStore(&shMaxZ, 0u);\n    atomicStore(&shSlabCnt, 0u);'
  );
  out = rep(
    out,
    '      textureStore(outTex, vec2i(px), vec4f(c, 1.));\n    }\n    return;',
    '      textureStore(outTex, vec2i(px), vec4f(c, 1.));\n    }\n    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }\n    return;'
  );
  out = rep(
    out,
    '  if (tCountAll == 0u) {\n    if (inBounds) {\n      var c0 = bg;\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);\n      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));\n      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));\n    }\n    return;\n  }',
    `  if (tCountAll == 0u) {\n    if (inBounds) {\n      var c0 = bg;\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);\n      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));\n      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));${writeCmp ? '\n      cmpBuf[px.y * W + px.x] = vec4u(bitcast<u32>(80.0), 0u, 0u, 0u);' : ''}\n    }\n    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }\n    return;\n  }`
  );
  out = rep(
    out,
    '  if (!anyHit) {\n    if (inBounds) {\n      var c0 = bg;\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);\n      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));\n      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));\n    }\n    return;\n  }',
    `  if (!anyHit) {\n    if (inBounds) {\n      var c0 = bg;\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);\n      c0 = addLanternOrbD(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);\n      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));\n      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));${writeCmp ? '\n      cmpBuf[px.y * W + px.x] = vec4u(bitcast<u32>(80.0), 0u, 0u, 0u);' : ''}\n    }\n    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }\n    return;\n  }`
  );
  out = rep(
    out,
    '  var colOut = bg;\n  var tFinal = 80.0;',
    `  var colOut = bg;\n  var tFinal = 80.0;\n  var solvedHit = false;\n  var solvedZ = 0.0;${writeCmp ? '\n  var cmpPacked = 0u;\n  var cmpNxy = 0u;' : ''}`
  );
  if (writeCmp) {
    out = rep(
      out,
      '      if (uR.env.z > .5 && s2.bestSrc != 0xffffffffu) {\n        let uvr = rPktUv[s2.bestSrc];\n        if (uvr.tx.x > -.5) {\n          let qf = pHit - s2.bestP;\n          let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));\n          let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);\n          let distP = length(pHit - ro);\n          let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));\n          let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, i32(uvr.tx.x + .5), lod);\n          if (texel.a >= 0.42) {\n            baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;\n          }\n        }\n      }',
      '      var pktMat = -1i;\n      if (s2.bestSrc != 0xffffffffu) {\n        let uvr = rPktUv[s2.bestSrc];\n        if (uvr.tx.x > -.5) {\n          pktMat = i32(uvr.tx.x + .5);\n          if (uR.env.z > .5) {\n            let qf = pHit - s2.bestP;\n            let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));\n            let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);\n            let distP = length(pHit - ro);\n            let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));\n            let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, pktMat, lod);\n            if (texel.a >= 0.42) {\n              baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;\n            }\n          }\n        }\n      }\n      cmpPacked = (s2.bestFl & 7u) | ((u32(max(pktMat + 1, 0)) & 255u) << 3u) | (select(0u, 1u, n.z < 0.0) << 11u) | (1u << 12u);\n      cmpNxy = pack2x16snorm(n.xy);'
    );
  }
  out = rep(
    out,
    '      tFinal = t;\n    }\n  }',
    '      tFinal = t;\n      solvedHit = true;\n      solvedZ = max(max(t, max(t0, select(t1, t0, conv))) * cosRay, 0.0);\n    }\n  }'
  );
  out = rep(
    out,
    '    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));\n  }\n}',
    `    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));${writeCmp ? '\n    cmpBuf[px.y * W + px.x] = vec4u(bitcast<u32>(tFinal), cmpPacked, cmpNxy, 0u);' : ''}\n    if (solvedHit) {\n      atomicMax(&shMaxZ, bitcast<u32>(solvedZ));\n    } else {\n      atomicStore(&shAnyMiss, 1u);\n    }\n  }\n  workgroupBarrier();\n  if (lid == 0u) {\n    let anyMiss = atomicLoad(&shAnyMiss) > 0u;\n    let zMax = bitcast<f32>(atomicLoad(&shMaxZ));\n    curTileMaxZ[tileId] = select(min(zMax + 0.08, uR.fwd_far.w), uR.fwd_far.w, anyMiss);\n  }\n}`
  );
  return out;
}

export const SHADER_SPONZA_RESOLVE_DB_THIZ = makeResolveDBThizShader({ isP2: false, writeCmp: false });
export const SHADER_SPONZA_RESOLVE_DB_THIZ_P2 = makeResolveDBThizShader({ isP2: true, writeCmp: false });
export const SHADER_SPONZA_RESOLVE_DB_THIZ_CMP = makeResolveDBThizShader({ isP2: false, writeCmp: true });
export const SHADER_SPONZA_RESOLVE_DB_THIZ_P2_CMP = makeResolveDBThizShader({ isP2: true, writeCmp: true });

// 8x8 instrumented compare shader (same exact work counters + accuracy verification for 8x8 tiles!)
export const SHADER_SPONZA_RESOLVE_CMP8 = SHADER_SPONZA_RESOLVE_CMP
  .replace('@compute @workgroup_size(16, 16)\nfn csMainCmp(', '@compute @workgroup_size(8, 8)\nfn csMainCmp8(')
  .replace('let lid = lid2.y * 16u + lid2.x;\n  let px = wid.xy * 16u + lid2.xy;', 'let lid = lid2.y * 8u + lid2.x;\n  let px = wid.xy * 8u + lid2.xy;')
  .replaceAll('off += 256u', 'off += 64u');

// 16x16 & 8x8 instrumented plain weighted-MLS compare shaders (for Fable's crease accuracy test!)
export const SHADER_SPONZA_RESOLVE_CMP_MLS = toMlsShader(SHADER_SPONZA_RESOLVE_CMP, 'csMainCmp', 'csMainCmpMls');
export const SHADER_SPONZA_RESOLVE_CMP8_MLS = toMlsShader(SHADER_SPONZA_RESOLVE_CMP8, 'csMainCmp8', 'csMainCmp8Mls');

// Dedicated Step 5b multi-layer cut-out resolve shader (only bound when fallthrough/alphaSky/hashed is ON so default csMain & csMainDB pay 0 register cost!)
export const SHADER_SPONZA_RESOLVE_LAYERS = SHADER_SPONZA_RESOLVE_CMP
  .replace('@group(0) @binding(14) var<storage, read_write> cmpWork: array<u32>;\n@group(0) @binding(15) var<storage, read_write> tileStats: array<atomic<u32>>;', '')
  .replace(/fn countWorkAtC[\s\S]*?return vec2u\(passedDist, contrib1\);\n\}\n/, '')
  .replace('fn csMainCmp(', 'fn csMainLayers(')
  .replace('  let pOff = (px.y * W + px.x) * 8u;\n', '')
  .replace(/  if \(lid == 0u\) \{\n    atomicAdd\(&tileStats\[0\], tCount\);\n    atomicAdd\(&tileStats\[3\], 1u\);\n  \}\n/, '')
  .replace(/      cmpWork\[pOff \+ \du\] = [^\n]+\n/g, '')
  .replace(/  \/\/ Count share of binned packets hidden[\s\S]*?  \}\n\n  let K = uR\.wave\.x;/, '  let K = uR.wave.x;')
  .replace(/  if \(lid == 0u\) \{\n    atomicAdd\(&tileStats\[2\], effCount\);\n    if \(useSlab\) \{ atomicAdd\(&tileStats\[5\], 1u\); \}\n  \}\n/, '')
  .replace('  let workSum = countWorkAtC(pEval, inBounds && ok1, n0, s2.a.z, tStart, effCount, effCached, useSlab, lid);\n', '')
  .replace('    let packedFl = (pktFl & 7u) | ((u32(max(pktMat + 1, 0)) & 255u) << 3u) | (select(0u, 1u, pktN.z < 0.0) << 11u) | (hitFinal << 12u);\n', '')
  .replace(/    cmpWork\[pOff \+ \du\] = [^\n]+\n/g, '');

// ============================================================ PHASE 4 (TRACK 1): COMPACT 24B SEED + 2-PASS SPLIT RESOLVE + TEMPORAL HI-Z + CURVED B TENSOR
// 1. ProjSeed16 (24 B/pkt, align 8): exact f32 world pos + f16 signed invSt1 (sign=hasClip) + f16 signed invSn (sign=isAniso) + f16 (wn, rCut2)
//    ProjShade16 (16 B/pkt, align 8): fetched ONLY for packets passing distance & Gaussian gate!
// 2. 2-Pass Split Resolve: csSolveCompact (Surface Solve -> 24 B/px GBufPx + curTileMaxZ) -> csShade (Sun PCF + 3x Lantern DDA + ACES)
// 3. Zero-Cost Temporal Hi-Z: curTileMaxZ -> prevTileMaxZ + 2-phase indirect disocclusion fixup (0 workgroups when static!)
// 4. Optional Curved-Packet (B tensor, Fable's frame-free q.Bq/2 & n - Bq) with sign flip on back-facing double-sided packets.
const SPONZA_COMPACT_STRUCTS = /* wgsl */`
struct ProjSeed16 {
  px: f32,
  py: f32,
  pz: f32,
  invSt1: f16,         // abs = 1/st1; negative => has clip plane (fetch rClip)
  invSn: f16,          // abs = 1/sn;  negative => anisotropic (st2 != st1, fetch rClip)
  n_rc2: vec4<f16>,    // xyz = wn, w = signed rCut2 (negative => hasCurv in curved mode)
};
struct ProjShade16 {
  col_amp: vec4<f16>,  // rgb = linear albedo, w = amp
  gi_fl: vec4<f16>,    // rgb = gathered indirect GI, w = pktFlags
};
struct GBufPx {
  t: f32,              // ray distance (>0 hit, -1 sky, -2 heatmap in cr/cg/cb)
  nx: f16, ny: f16,
  nz: f16, cr: f16,
  cg: f16, cb: f16,
  gr: f16, gg: f16,
  gb: f16, fl: f16,
};
struct CurvB { d: vec4f, o: vec4f };        // d.xyz=(Bxx,Byy,Bzz), d.w=hasCurv, o.xyz=(Bxy,Bxz,Byz)
`;

function makeProjectCompactShader({ isP2 = false, withCurv = false } = {}) {
  const fnName = withCurv ? (isP2 ? 'csProjectCompactCurvP2' : 'csProjectCompactCurv') : (isP2 ? 'csProjectCompactP2' : 'csProjectCompact');
  return 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + SPONZA_COMPACT_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> pktGi: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> projSeed16: array<ProjSeed16>;
@group(0) @binding(4) var<storage, read_write> projShade16: array<ProjShade16>;
@group(0) @binding(5) var<storage, read_write> projClip16: array<ProjClip16>;
@group(0) @binding(6) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(8) var<storage, read_write> tileCounts: array<atomic<u32>>;
${isP2
  ? '@group(0) @binding(9) var<storage, read> tileDisocc: array<u32>;'
  : '@group(0) @binding(9) var<storage, read> tileMaxZ: array<f32>;'}
${withCurv ? '@group(0) @binding(10) var<storage, read> pktCurv: array<CurvB>;' : ''}

@compute @workgroup_size(64)
fn ${fnName}(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pk = packets[gid];
  let wp = pk.p_st.xyz;
  var wn = pk.n_sn.xyz;
  let st = pk.p_st.w;
  let st2 = pk.t1_st2.w;
  let t1w = pk.t1_st2.xyz;
  let sn = pk.n_sn.w;
  let ds = pk.col.w > 0.5;

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let rMax = max(u.wave.z * st, 3. * sn);
  if (cz <= u.up_near.w + 0.05 || cz - rMax >= u.fwd_far.w) { return; }
  let dsFlip = ds && dot(wn, rel) > 0.;
  if (dsFlip) { wn = -wn; }
  if (!ds && dot(wn, rel) > rMax + 0.35 * length(rel)) { return; }

  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let t2w = cross(wn, t1w);
  let a1c = vec3f(dot(t1w, u.right_tanY.xyz), dot(t1w, u.up_near.xyz), dot(t1w, u.fwd_far.xyz)) * (u.wave.z * st);
  let a2c = vec3f(dot(t2w, u.right_tanY.xyz), dot(t2w, u.up_near.xyz), dot(t2w, u.fwd_far.xyz)) * (u.wave.z * st2);
  let a3c = vec3f(dot(wn,  u.right_tanY.xyz), dot(wn,  u.up_near.xyz), dot(wn,  u.fwd_far.xyz)) * (3. * sn);
  let rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
  let czSafe = max(cz, rz + 0.08);
  let ndc = anisoEllipsoidBounds(vec3f(cx, cy, czSafe), a1c, a2c, a3c, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1. || ndc.x > 1. || ndc.w < -1. || ndc.z > 1.) { return; }

  let W = u.view.x; let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * .5 + .5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * .5 + .5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((.5 - ndc.w * .5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((.5 - ndc.z * .5) * H)), 0, i32(H) - 1);
  let modeFlags = u32(u.gridMin.w + 0.5);
  let tileShift = select(4u, 3u, (modeFlags & 8u) != 0u);
  let tx0 = u32(px0) >> tileShift; let tx1 = u32(px1) >> tileShift;
  let ty0 = u32(py0) >> tileShift; let ty1 = u32(py1) >> tileShift;
  let tilesX = u32(u.view.z);

  let useBuckets = (modeFlags & 2u) != 0u;
  let rCut2 = max(7.5 * st * st, 9.5 * sn * sn);
  let zCull = cz - max(sqrt(rCut2), u.wave.w * max(st, st2)) - 0.40;
${isP2 ? `
  var anyDis = false;
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      if (tileDisocc[row + tx] != 0u) { anyDis = true; break; }
    }
    if (anyDis) { break; }
  }
  if (!anyDis) { return; }
` : `
  let useHiz = (modeFlags & 4u) != 0u;
  if (useHiz) {
    var anyVis = false;
    for (var ty = ty0; ty <= ty1; ty++) {
      let row = ty * tilesX;
      for (var tx = tx0; tx <= tx1; tx++) {
        if (zCull <= tileMaxZ[row + tx]) { anyVis = true; break; }
      }
      if (anyVis) { break; }
    }
    if (!anyVis) { return; }
  }
`}
  let vid = atomicAdd(&visCount, 1u);
  let hasA = dot(pk.clipA.xyz, pk.clipA.xyz) > .25;
  let hasB = dot(pk.clipB.xyz, pk.clipB.xyz) > .25;
  let hasClip = hasA || hasB;
  var cA = vec4<f16>(0.h);
  if (hasA) { cA = vec4<f16>(vec3<f16>(pk.clipA.xyz), f16(dot(pk.clipA.xyz, wp) - pk.clipA.w)); }
  var cB = vec4<f16>(0.h);
  if (hasB) { cB = vec4<f16>(vec3<f16>(pk.clipB.xyz), f16(dot(pk.clipB.xyz, wp) - pk.clipB.w)); }

  let invSt1h = f16(1. / max(st, 1e-4));
  let invSt2h = f16(1. / max(st2, 1e-4));
  let invSnh = f16(1. / max(sn, 1e-4));
  let isAniso = abs(st - st2) > 1e-4 * st;
  let giVal = pktGi[gid].rgb;

  let rCut2h = f16(rCut2);
${withCurv ? '  let hasCurv = pktCurv[gid].d.w > 0.5;\n  let rc2Signed = select(rCut2h, -rCut2h, hasCurv);' : '  let rc2Signed = rCut2h;'}

  projSeed16[vid] = ProjSeed16(
    wp.x, wp.y, wp.z,
    select(invSt1h, -invSt1h, hasClip),
    select(invSnh, -invSnh, isAniso),
    vec4<f16>(vec3<f16>(wn), rc2Signed)
  );
  projShade16[vid] = ProjShade16(
    vec4<f16>(vec3<f16>(pk.col.rgb), f16(pk.attr.y)),
    vec4<f16>(vec3<f16>(min(giVal, vec3f(60000.))), f16(pk.attr.w))
  );
  let dsEnc = select(0.h, select(1.h, -1.h, dsFlip), ds);
  projClip16[vid] = ProjClip16(cA, cB, vec4<f16>(vec3<f16>(t1w), invSt2h), vec2<f16>(f16(st), dsEnc), gid);
  let zNear = max(cz - rz, 0.15);
  let bkt = select(0u, u32(clamp(floor(log2(max(zNear / 0.80, 1.0)) * (8.0 / 5.0)), 0.0, 7.0)), useBuckets);
  projBounds[vid] = vec4u(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, bitcast<u32>(zCull));
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      let tid = row + tx;
${isP2 ? '      if (tileDisocc[tid] == 0u) { continue; }' : '      if (useHiz && zCull > tileMaxZ[tid]) { continue; }'}
      let slot = select(tid, tid * 8u + bkt, useBuckets);
      atomicAdd(&tileCounts[slot], 1u);
    }
  }
}
`;
}

export const SHADER_SPONZA_PROJECT_COMPACT = makeProjectCompactShader({ isP2: false, withCurv: false });
export const SHADER_SPONZA_PROJECT_COMPACT_P2 = makeProjectCompactShader({ isP2: true, withCurv: false });
export const SHADER_SPONZA_PROJECT_COMPACT_CURV = makeProjectCompactShader({ isP2: false, withCurv: true });
export const SHADER_SPONZA_PROJECT_COMPACT_CURV_P2 = makeProjectCompactShader({ isP2: true, withCurv: true });

export const SHADER_SPONZA_BIN_P2 = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uBin: CamU;
@group(0) @binding(1) var<storage, read> binVisCount: u32;
@group(0) @binding(2) var<storage, read> binBounds: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> binCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tilePkts: array<u32>;
@group(0) @binding(5) var<storage, read> tileDisocc: array<u32>;

@compute @workgroup_size(64)
fn csBinP2(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= binVisCount) { return; }
  let b = binBounds[vid];
  let tx0 = b.x & 0xffffu; let tx1 = b.x >> 16u;
  let ty0 = b.y & 0xffffu; let ty1 = b.y >> 16u;
  let bkt = b.z;
  let tilesX = u32(uBin.view.z);
  let maxRefs = u32(uBin.opt.y);
  let useBuckets = (u32(uBin.gridMin.w + 0.5) & 2u) != 0u;
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      let tid = row + tx;
      if (tileDisocc[tid] == 0u) { continue; }
      let slot = atomicAdd(&binCursors[select(tid, tid * 8u + bkt, useBuckets)], 1u);
      if (slot < maxRefs) { tilePkts[slot] = vid; }
    }
  }
}
`;

// Temporal Hi-Z 2-phase disocclusion utilities (check curTileMaxZ > prevTileMaxZ, build indirect args, zero counters on GPU)
export const SHADER_SPONZA_THIZ_UTIL = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uT: CamU;
@group(0) @binding(1) var<storage, read> prevTileMaxZ: array<f32>;
@group(0) @binding(2) var<storage, read_write> curTileMaxZ: array<f32>;
@group(0) @binding(3) var<storage, read_write> tileDisocc: array<u32>;
@group(0) @binding(4) var<storage, read_write> thizMeta: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> thizInd: array<u32>;
@group(0) @binding(6) var<storage, read_write> visCountClear: array<u32>;
@group(0) @binding(7) var<storage, read_write> tileCountsClear: array<u32>;

@compute @workgroup_size(64)
fn csThizCheck(@builtin(global_invocation_id) id: vec3u) {
  let tid = id.x;
  let nTiles = u32(uT.view.z) * u32(uT.view.w);
  if (tid >= nTiles) { return; }
  let dis = curTileMaxZ[tid] > prevTileMaxZ[tid] + 0.04;
  tileDisocc[tid] = select(0u, 1u, dis);
  if (dis) {
    curTileMaxZ[tid] = -1.0;
    atomicAdd(&thizMeta[0], 1u);
  }
}

@compute @workgroup_size(1)
fn csThizIndirect() {
  let isActive = atomicLoad(&thizMeta[0]) > 0u;
  let tx = u32(uT.view.z);
  let ty = u32(uT.view.w);
  let bMul = select(1u, 8u, (u32(uT.gridMin.w + 0.5) & 2u) != 0u);
  let N = tx * ty * bMul;
  let nClearBlk = (N + 255u) / 256u;
  let nPktBlk = (u32(uT.opt.x) + 63u) / 64u;
  let nScanBlk = (N + 1023u) / 1024u;
  // Slot 0 (byte 0): clearInd
  thizInd[0]  = select(0u, nClearBlk, isActive); thizInd[1]  = 1u; thizInd[2]  = 1u; thizInd[3]  = 0u;
  // Slot 1 (byte 16): proj/bin indirect
  thizInd[4]  = select(0u, nPktBlk, isActive);   thizInd[5]  = 1u; thizInd[6]  = 1u; thizInd[7]  = 0u;
  // Slot 2 (byte 32): scanBlock/scanAdd indirect
  thizInd[8]  = select(0u, nScanBlk, isActive);  thizInd[9]  = 1u; thizInd[10] = 1u; thizInd[11] = 0u;
  // Slot 3 (byte 48): scanTop indirect
  thizInd[12] = select(0u, 1u, isActive);        thizInd[13] = 1u; thizInd[14] = 1u; thizInd[15] = 0u;
  // Slot 4 (byte 64): solveP2 indirect
  thizInd[16] = select(0u, tx, isActive);        thizInd[17] = select(1u, ty, isActive); thizInd[18] = 1u; thizInd[19] = 0u;
}

@compute @workgroup_size(256)
fn csThizClear(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let bMul = select(1u, 8u, (u32(uT.gridMin.w + 0.5) & 2u) != 0u);
  let N = u32(uT.view.z) * u32(uT.view.w) * bMul;
  if (i == 0u) { visCountClear[0] = 0u; visCountClear[1] = 0u; visCountClear[2] = 0u; visCountClear[3] = 0u; }
  if (i < N) { tileCountsClear[i] = 0u; }
}
`;

// Shared compact seed + deferred shade/clip helpers used by both single-pass compact resolve and 2-pass split solve
function makeCompactCoreHelpers(batchSize, withCurv) {
  return /* wgsl */`
const BATCH = ${batchSize}u;
var<workgroup> shSeed: array<ProjSeed16, ${batchSize}>;
var<workgroup> shVid: array<u32, ${batchSize}>;
var<workgroup> shAnyHit: atomic<u32>;
var<workgroup> shAnyOpen: atomic<u32>;
var<workgroup> shAnyMiss: atomic<u32>;
var<workgroup> shNeedR2: atomic<u32>;
var<workgroup> shMinT: atomic<u32>;
var<workgroup> shMaxT: atomic<u32>;
var<workgroup> shMaxZ: atomic<u32>;
var<workgroup> shSlabCnt: atomic<u32>;
var<workgroup> shSlabVid: array<u32, 256>;
var<workgroup> shHitU: u32;
var<workgroup> shOpenU: u32;
var<workgroup> shMaxTU: u32;
var<workgroup> shR2U: u32;
var<workgroup> shSlabU: u32;

struct EvalResK { a: vec4f, n: vec3f, c: vec3f, g: vec3f, bestP: vec3f, bestSrc: u32, bestFl: u32 };

fn bktMinZK(b: u32) -> f32 {
  return select(0.80 * exp2(f32(b) * (5.0 / 8.0)) * 0.999, 0.0, b == 0u);
}

fn clipRejectK(qLoc: vec3f, cA: vec4<f16>, cB: vec4<f16>, rad: f32) -> f32 {
  let la2 = dot(cA.xyz, cA.xyz);
  if (la2 > 0.25h) {
    let ca = vec4f(cA);
    let la = sqrt(f32(la2));
    if ((dot(ca.xyz, qLoc) + ca.w) / la > select(0.02 * rad, 0., la > 1.5)) { return 1.; }
  }
  let lb2 = dot(cB.xyz, cB.xyz);
  if (lb2 > 0.25h) {
    let cb = vec4f(cB);
    let lb = sqrt(f32(lb2));
    if ((dot(cb.xyz, qLoc) + cb.w) / lb > select(0.02 * rad, 0., lb > 1.5)) { return 1.; }
  }
  return 0.;
}

fn evalSumAtK(
  p: vec3f, hasHit: bool, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32
) -> EvalResK {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestVid = 0xffffffffu; var bestFl = 0u;
  let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let uvOn = uR.env.z > .5;
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        var vid = 0u;
        if (useSlab) { vid = shSlabVid[base + lid]; }
        else { vid = rTilePkts[min(tStart + base + lid, maxRefs - 1u)]; }
        shSeed[lid] = rSeed[vid];
        shVid[lid] = vid;
      }
      workgroupBarrier();
    }
    if (hasHit) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shSeed[k];
        let wp = vec3f(pk.px, pk.py, pk.pz);
        let q = p - wp;
        let d2 = dot(q, q);
        if (d2 > abs(f32(pk.n_rc2.w))) { continue; }
        let wn0 = vec3f(pk.n_rc2.xyz);
        let dnF = dot(q, wn0);
        let hasClip = pk.invSt1 < 0.h;
        let isAniso = pk.invSn < 0.h;
        let invSt1 = abs(f32(pk.invSt1));
        let invSn = abs(f32(pk.invSn));
        let vid = shVid[k];
${withCurv ? `
        let hasCurv = pk.n_rc2.w < 0.h;
        var dn = dnF;
        var wnf = wn0;
        var clLoaded = false;
        var clVal: ProjClip16;
        if (hasCurv) {
          clVal = rClip[vid];
          clLoaded = true;
          let cv = rCurv[clVal.srcIdx];
          let scC = select(1.0, -1.0, clVal.st_ds.y < 0.h);
          let cd = cv.d.xyz * scC; let co = cv.o.xyz * scC;
          let Bq = vec3f(
            cd.x * q.x + co.x * q.y + co.y * q.z,
            co.x * q.x + cd.y * q.y + co.z * q.z,
            co.y * q.x + co.z * q.y + cd.z * q.z
          );
          dn = dnF - 0.5 * dot(q, Bq);
          wnf = normalize(wn0 - Bq);
        }
` : `
        let dn = dnF;
        let wnf = wn0;
`}
        let un = (dn * dn) * (invSn * invSn * 0.5);
        var ut = max(d2 - dnF * dnF, 0.0) * (invSt1 * invSt1 * 0.5);
        if (-(ut + un) < -11.5) { continue; }
        if (isAniso || (useClip && hasClip)) {
${withCurv ? '          if (!clLoaded) { clVal = rClip[vid]; }\n          let cl = clVal;' : '          let cl = rClip[vid];'}
          if (useClip && hasClip && clipRejectK(q, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
          if (isAniso) {
            let du = dot(q, vec3f(cl.t1_inv2.xyz));
            let dv2 = max(d2 - dnF * dnF - du * du, 0.0);
            let invSt2 = f32(cl.t1_inv2.w);
            ut = (du * du) * (invSt1 * invSt1 * 0.5) + dv2 * (invSt2 * invSt2 * 0.5);
            if (-(ut + un) < -11.5) { continue; }
          }
        }
        let shd = rShade[vid];
        let w = f32(shd.col_amp.w) * exp(-(ut + un));
        if (w < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn0, n0) < gateCos) { env += w; continue; }
        let kLoc = invSn * 1.55;
        let ph = kLoc * dn;
        re += w * cos(ph); im += w * sin(ph);
        grown += w; env += w;
        nSum += w * wnf;
        cSum += w * vec3f(shd.col_amp.rgb);
        gSum += w * vec3f(shd.gi_fl.rgb);
        if (w > bestW) {
          bestW = w; bestP = wp; bestVid = vid;
          bestFl = u32(f32(shd.gi_fl.w) + 0.5);
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  var bestSrc = 0xffffffffu;
  if (bestVid != 0xffffffffu) { bestSrc = rClip[bestVid].srcIdx; }
  return EvalResK(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc, bestFl);
}
`;
}

function makeSeedTestSnippet(withCurv) {
  return /* wgsl */`
            let pk = shSeed[k];
            let wn = vec3f(pk.n_rc2.xyz);
            let dn = dot(rd, wn);
            if (dn >= -visFace) { continue; }
            let wp = vec3f(pk.px, pk.py, pk.pz);
            let tPlane = dot(wp - ro, wn) / dn;
            if (tPlane <= uR.up_near.w || tPlane >= t0${withCurv ? ' + 0.25' : ''}) { continue; }
            let dv = ro + rd * tPlane - wp;
            let d2 = dot(dv, dv);
            let invSt1 = abs(f32(pk.invSt1));
            if (d2 * (invSt1 * invSt1) > discMul2) { continue; }
            let hasClip = pk.invSt1 < 0.h;
            let isAniso = pk.invSn < 0.h;
            let vidK = shVid[k];
${withCurv ? `
            let hasCurv = pk.n_rc2.w < 0.h;
            var t = tPlane;
            if (isAniso || (useClip && hasClip) || hasCurv) {
              let cl = rClip[vidK];
              if (isAniso) {
                let du = dot(dv, vec3f(cl.t1_inv2.xyz));
                let dv2 = max(d2 - du * du, 0.0);
                let invSt2 = f32(cl.t1_inv2.w);
                if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) { continue; }
              }
              if (useClip && hasClip && clipRejectK(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
              if (hasCurv) {
                let cv = rCurv[cl.srcIdx];
                let scC = select(1.0, -1.0, cl.st_ds.y < 0.h);
                let cd = cv.d.xyz * scC; let co = cv.o.xyz * scC;
                let Bq = vec3f(
                  cd.x * dv.x + co.x * dv.y + co.y * dv.z,
                  co.x * dv.x + cd.y * dv.y + co.z * dv.z,
                  co.y * dv.x + co.z * dv.y + cd.z * dv.z
                );
                let hgt = 0.5 * dot(dv, Bq);
                let dnC = dot(rd, wn - Bq);
                if (dnC < -visFace) {
                  let st1 = 1.0 / invSt1;
                  t = tPlane + clamp(hgt / dnC, -0.35 * st1, 0.35 * st1);
                }
              }
            }
            if (t <= uR.up_near.w || t >= t0) { continue; }
` : `
            if (isAniso || (useClip && hasClip)) {
              let cl = rClip[vidK];
              if (isAniso) {
                let du = dot(dv, vec3f(cl.t1_inv2.xyz));
                let dv2 = max(d2 - du * du, 0.0);
                let invSt2 = f32(cl.t1_inv2.w);
                if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) { continue; }
              }
              if (useClip && hasClip && clipRejectK(dv, cl.clipA, cl.clipB, f32(cl.st_ds.x)) > 0.5) { continue; }
            }
            let t = tPlane;
`}
            t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = abs(f32(pk.invSn)) * 1.55;`;
}

// Item 1+2 Pass 3a: Lean Surface Solve (writes 24 B/px GBufPx + per-tile curTileMaxZ, zero shadow/lantern VGPR pressure!)
function makeSolveCompactShader({ tileSz = 16, isP2 = false, withCurv = false } = {}) {
  const batchSize = tileSz === 16 ? 128 : 64;
  const wgSize = tileSz * tileSz;
  const fnName = `csSolveCompact${tileSz === 8 ? '8' : ''}${withCurv ? 'Curv' : ''}${isP2 ? 'P2' : ''}`;
  return 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + SPONZA_COMPACT_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rSeed: array<ProjSeed16>;
@group(0) @binding(2) var<storage, read> rShade: array<ProjShade16>;
@group(0) @binding(3) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(4) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(6) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(7) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(8) var atlasSmp: sampler;
@group(0) @binding(9) var<storage, read_write> gbuf: array<GBufPx>;
@group(0) @binding(10) var<storage, read_write> curTileMaxZ: array<f32>;
${isP2 ? '@group(0) @binding(11) var<storage, read> tileDisocc: array<u32>;\nvar<workgroup> shDisU: u32;' : ''}
${withCurv ? `@group(0) @binding(${isP2 ? 12 : 11}) var<storage, read> rCurv: array<CurvB>;` : ''}

${makeCompactCoreHelpers(batchSize, withCurv)}

@compute @workgroup_size(${tileSz}, ${tileSz})
fn ${fnName}(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * ${tileSz}u + lid2.x;
  let tileId = wid.y * u32(uR.view.z) + wid.x;
${isP2 ? `
  if (lid == 0u) { shDisU = tileDisocc[tileId]; }
  if (workgroupUniformLoad(&shDisU) == 0u) { return; }
` : ''}
  let px = wid.xy * ${tileSz}u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;
  let pIdx = px.y * W + px.x;
  let maxRefs = u32(uR.opt.y);
  let tileBase = tileId * 8u;

  if (lid == 0u) {
    atomicStore(&shAnyHit, 0u);
    atomicStore(&shAnyMiss, 0u);
    atomicStore(&shNeedR2, 0u);
    atomicStore(&shMinT, 0x7f7fffffu);
    atomicStore(&shMaxT, 0u);
    atomicStore(&shMaxZ, 0u);
    atomicStore(&shSlabCnt, 0u);
  }
  let tStartAll = min(rOffsets[tileBase], maxRefs);
  let tEndAll = min(rOffsets[tileBase + 8u], maxRefs);
  let tCountAll = select(0u, tEndAll - tStartAll, tEndAll > tStartAll);

  let viewMode = i32(uR.env.y + 0.5);
  if (viewMode == 4) {
    if (inBounds) {
      let heat = clamp(f32(tCountAll) / 140., 0., 1.);
      let c = mix(vec3f(.03, .05, .14), mix(vec3f(.1, .75, .45), vec3f(1., .22, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      gbuf[pIdx] = GBufPx(-2.0, 0.h, 0.h, 0.h, f16(c.r), f16(c.g), f16(c.b), 0.h, 0.h, 0.h, 0.h);
    }
    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }
    return;
  }

  if (tCountAll == 0u) {
    if (inBounds) { gbuf[pIdx] = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h); }
    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }
    return;
  }

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let cosRay = dot(rd, uR.fwd_far.xyz);

  var t0 = 1e9; var z0 = 1e9; var hit0 = false; var n0 = vec3f(0., 1., 0.); var k0 = uR.wave.x;
  let discMul2 = uR.wave.w * uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let tileSmall = tCountAll <= BATCH;
  var stopBkt = 8u;

  if (tileSmall) {
    if (lid < tCountAll) {
      let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
      shSeed[lid] = rSeed[vid];
      shVid[lid] = vid;
    }
    workgroupBarrier();
    if (inBounds) {
      for (var b = 0u; b < 8u; b++) {
        if (b > 0u && z0 < bktMinZK(b)) { break; }
        let k0b = min(rOffsets[tileBase + b], maxRefs) - tStartAll;
        let k1b = min(rOffsets[tileBase + b + 1u], maxRefs) - tStartAll;
        for (var k = k0b; k < k1b; k++) {
${makeSeedTestSnippet(withCurv)}
        }
      }
    }
  } else {
    for (var b = 0u; b < 8u; b++) {
      let bStart = min(rOffsets[tileBase + b], maxRefs);
      let bEnd = min(rOffsets[tileBase + b + 1u], maxRefs);
      if (bEnd <= bStart) { continue; }
      let bmZ = bktMinZK(b);
      if (b > 0u) {
        if (lid == 0u) { atomicStore(&shAnyOpen, 0u); }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) { atomicStore(&shAnyOpen, 1u); }
        workgroupBarrier();
        if (lid == 0u) { shOpenU = atomicLoad(&shAnyOpen); }
        if (workgroupUniformLoad(&shOpenU) == 0u) { stopBkt = b; break; }
      }
      let bCnt = bEnd - bStart;
      for (var base = 0u; base < bCnt; base += BATCH) {
        let cnt = min(BATCH, bCnt - base);
        if (lid < cnt) {
          let vid = rTilePkts[min(bStart + base + lid, maxRefs - 1u)];
          shSeed[lid] = rSeed[vid];
          shVid[lid] = vid;
        }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) {
          for (var k = 0u; k < cnt; k++) {
${makeSeedTestSnippet(withCurv)}
          }
        }
        workgroupBarrier();
      }
    }
  }

  if (inBounds && hit0) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    shMaxTU = atomicLoad(&shMaxT);
  }
  let anyHit = workgroupUniformLoad(&shHitU) > 0u;
  let tileMaxT = bitcast<f32>(workgroupUniformLoad(&shMaxTU));
  if (!anyHit) {
    if (inBounds) { gbuf[pIdx] = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h); }
    if (lid == 0u) { curTileMaxZ[tileId] = uR.fwd_far.w; }
    return;
  }

  var effCached = tileSmall;
  var effCount = tCountAll;
  var useSlab = false;
  if (!tileSmall) {
    let K = uR.wave.x;
    let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
    let maxShift = 12.6 / K;
    var evalEndB = stopBkt;
    for (var b = stopBkt; b < 8u; b++) {
      if (bktMinZK(b) <= tileMaxT + 1.6) { evalEndB = b + 1u; } else { break; }
    }
    let scanEnd = min(rOffsets[tileBase + evalEndB], maxRefs);
    let scanCount = select(0u, scanEnd - tStartAll, scanEnd > tStartAll);
    effCount = scanCount;
    if (scanCount <= BATCH) {
      if (lid < scanCount) {
        let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
        shSeed[lid] = rSeed[vid];
        shVid[lid] = vid;
      }
      workgroupBarrier();
      effCached = true;
    } else {
      for (var off = lid; off < scanCount; off += ${wgSize}u) {
        let vid = rTilePkts[min(tStartAll + off, maxRefs - 1u)];
        let pk = rSeed[vid];
        let rCut = sqrt(abs(f32(pk.n_rc2.w)));
        let d = length(vec3f(pk.px, pk.py, pk.pz) - ro);
        let pad = rCut + maxShift;
        if (d + pad >= tileMinT && d - pad <= tileMaxT) {
          let s = atomicAdd(&shSlabCnt, 1u);
          if (s < 256u) { shSlabVid[s] = vid; }
        }
      }
      workgroupBarrier();
      if (lid == 0u) { shSlabU = atomicLoad(&shSlabCnt); }
      let slabCnt = workgroupUniformLoad(&shSlabU);
      if (slabCnt <= 256u) {
        useSlab = true;
        effCount = slabCnt;
        if (slabCnt <= BATCH) {
          if (lid < slabCnt) {
            let vid = shSlabVid[lid];
            shSeed[lid] = rSeed[vid];
            shVid[lid] = vid;
          }
          workgroupBarrier();
          effCached = true;
        }
      }
    }
  }

  let s1 = evalSumAtK(ro + rd * t0, inBounds && hit0, n0, tStartAll, effCount, effCached, useSlab, lid);
  var t1 = t0; var ok1 = false; var conv = false;
  if (inBounds && hit0) {
    let A = s1.a; let B = s1.n;
    let norm = A.w / max(A.z, 1e-20);
    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
    let n1 = normalize(B + vec3f(1e-12));
    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;
    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
    let lim = 3.14159 / k0 / max(-slope, .25);
    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);
    if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
  let needR2 = workgroupUniformLoad(&shR2U) > 0u;
  var s2 = s1;
  if (needR2) {
    let s2n = evalSumAtK(ro + rd * t1, inBounds && ok1 && !conv, n0, tStartAll, effCount, effCached, useSlab, lid);
    if (!conv && s2n.a.z > 1e-5) { s2 = s2n; }
  }

  var solvedHit = false;
  var solvedZ = 0.0;
  if (inBounds) {
    var outPx = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h);
    if (ok1) {
      let A2 = s2.a; let B2 = s2.n;
      let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);
      let n2 = normalize(B2 + vec3f(1e-12));
      let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;
      if (ok) {
        let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
        let lim2 = 3.14159 / k0 / max(-slope2, .25);
        let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);
        let pHit = ro + rd * t;
        var n = n2; if (dot(n, rd) > 0.) { n = -n; }
        var baseCol = s2.c / max(A2.z, 1e-20);
        var pktMat = -1i;
        if (s2.bestSrc != 0xffffffffu) {
          let uvr = rPktUv[s2.bestSrc];
          if (uvr.tx.x > -.5) {
            pktMat = i32(uvr.tx.x + .5);
            if (uR.env.z > .5) {
              let qf = pHit - s2.bestP;
              let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
              let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
              let distP = length(pHit - ro);
              let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
              let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, pktMat, lod);
              if (texel.a >= 0.42) {
                baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
              }
            }
          }
        }
        let giCol = min((s2.g / max(A2.z, 1e-20)) * uR.env.x, vec3f(60000.));
        let packedFl = (s2.bestFl & 7u) | ((u32(max(pktMat + 1, 0)) & 255u) << 3u);
        outPx = GBufPx(
          t,
          f16(n.x), f16(n.y), f16(n.z),
          f16(baseCol.r), f16(baseCol.g), f16(baseCol.b),
          f16(giCol.r), f16(giCol.g), f16(giCol.b),
          f16(packedFl)
        );
        solvedHit = true;
        solvedZ = max(max(t, max(t0, select(t1, t0, conv))) * cosRay, 0.0);
      }
    }
    gbuf[pIdx] = outPx;
    if (solvedHit) {
      atomicMax(&shMaxZ, bitcast<u32>(solvedZ));
    } else {
      atomicStore(&shAnyMiss, 1u);
    }
  }
  workgroupBarrier();
  if (lid == 0u) {
    let anyMiss = atomicLoad(&shAnyMiss) > 0u;
    let zMax = bitcast<f32>(atomicLoad(&shMaxZ));
    curTileMaxZ[tileId] = select(min(zMax + 0.08, uR.fwd_far.w), uR.fwd_far.w, anyMiss);
  }
}
`;
}

export const SHADER_SPONZA_SOLVE_COMPACT = makeSolveCompactShader({ tileSz: 16, isP2: false, withCurv: false });
export const SHADER_SPONZA_SOLVE_COMPACT8 = makeSolveCompactShader({ tileSz: 8, isP2: false, withCurv: false });
export const SHADER_SPONZA_SOLVE_COMPACT_P2 = makeSolveCompactShader({ tileSz: 16, isP2: true, withCurv: false });
export const SHADER_SPONZA_SOLVE_COMPACT8_P2 = makeSolveCompactShader({ tileSz: 8, isP2: true, withCurv: false });
export const SHADER_SPONZA_SOLVE_COMPACT_CURV = makeSolveCompactShader({ tileSz: 16, isP2: false, withCurv: true });
export const SHADER_SPONZA_SOLVE_COMPACT8_CURV = makeSolveCompactShader({ tileSz: 8, isP2: false, withCurv: true });
export const SHADER_SPONZA_SOLVE_COMPACT_CURV_P2 = makeSolveCompactShader({ tileSz: 16, isP2: true, withCurv: true });
export const SHADER_SPONZA_SOLVE_COMPACT8_CURV_P2 = makeSolveCompactShader({ tileSz: 8, isP2: true, withCurv: true });

// Item 2 Pass 3b: Decoupled Shading Pass (8x8 workgroup, 4 storage buffers, reads 24 B/px GBufPx -> PCF Sun Shadow + 3x 3D DDA Lanterns + GI + ACES)
export const SHADER_SPONZA_SHADE = 'enable f16;\n' + SPONZA_COMMON + SPONZA_COMPACT_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> gbuf: array<GBufPx>;
@group(0) @binding(2) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(6) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> giCellIdx: array<u32>;

fn sampleSunShadowS(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(uR.shUp.w, 512.0);
  let bias = uR.sunCol_bias.w;
  let zRef = clamp(sz - bias, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 2.2 * invRes;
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

fn evalScreenLanternS(p: vec3f, n: vec3f, rd: vec3f, baseCol: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let L = toL / d;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let gMin = uR.gridMin.xyz; let gInv = uR.gridInv.xyz; let gDim = vec3i(uR.gridDim.xyz);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, uR.gridInv.w, &giCells, &giCellIdx, &surfels);
  let Hh = normalize(L - rd);
  let spec = pow(max(dot(n, Hh), 0.0), 36.0) * 0.14;
  return lCol.rgb * (att * vis * (baseCol * ndl + vec3f(spec)));
}

fn addLanternOrbS(col: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return col; }
  let oc = lPos.xyz - ro;
  let tca = dot(oc, rd);
  if (tca <= 0.05 || tca >= tSurf) { return col; }
  let d2 = dot(oc, oc) - tca * tca;
  let r = lPos.w;
  if (d2 < r * r) { return lCol.rgb * 1.4 + vec3f(1.2); }
  let halo = exp(-d2 / (r * r * 14.0)) * 0.22;
  return col + lCol.rgb * halo;
}

@compute @workgroup_size(8, 8)
fn csShade(@builtin(global_invocation_id) gid: vec3u) {
  let px = gid.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  if (px.x >= W || px.y >= H) { return; }
  let g = gbuf[px.y * W + px.x];
  if (g.t < -1.5) {
    textureStore(outTex, vec2i(px), vec4f(f32(g.cr), f32(g.cg), f32(g.cb), 1.0));
    return;
  }
  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let viewMode = i32(uR.env.y + 0.5);

  var colOut = skyCol(rd) * 1.15;
  var tFinal = 80.0;
  if (g.t > 0.0) {
    let t = g.t;
    let pHit = ro + rd * t;
    let n = normalize(vec3f(f32(g.nx), f32(g.ny), f32(g.nz)) + vec3f(1e-12));
    let baseCol = vec3f(f32(g.cr), f32(g.cg), f32(g.cb));
    let giCol = vec3f(f32(g.gr), f32(g.gg), f32(g.gb));
    if (viewMode == 3) {
      colOut = giCol * (0.45 + 0.55 * baseCol);
    } else {
      let sunVis = sampleSunShadowS(pHit, n, vec2f(px));
      let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
      let Hh = normalize(uR.sunDir_int.xyz - rd);
      let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
      var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
      lit += evalScreenLanternS(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
      lit += evalScreenLanternS(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
      lit += evalScreenLanternS(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
      if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
      else { lit += baseCol * giCol; }
      let fogF = 1.0 - exp(-t * 0.0045);
      colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
    }
    tFinal = t;
  }
  if (viewMode != 3) {
    colOut = addLanternOrbS(colOut, ro, rd, tFinal, uR.lan0Pos, uR.lan0Col);
    colOut = addLanternOrbS(colOut, ro, rd, tFinal, uR.lan1Pos, uR.lan1Col);
    colOut = addLanternOrbS(colOut, ro, rd, tFinal, uR.lan2Pos, uR.lan2Col);
  }
  let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
  let mapped = clamp(pow(acesTonemap(max(colOut, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
  textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
}
`;

// Item 1 Standalone: Single-Pass Compact 24B Seed + Deferred Shade/Clip Fetch Resolve (for clean Item 1 vs Item 1+2 ablation!)
function makeResolveCompactShader({ tileSz = 16, writeGbuf = false } = {}) {
  const batchSize = tileSz === 16 ? 128 : 64;
  const wgSize = tileSz * tileSz;
  const fnName = `csMainCompact${tileSz === 8 ? '8' : ''}${writeGbuf ? 'Cmp' : ''}`;
  return 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + SPONZA_COMPACT_STRUCTS + GI_GRID_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rSeed: array<ProjSeed16>;
@group(0) @binding(2) var<storage, read> rShade: array<ProjShade16>;
@group(0) @binding(3) var<storage, read> rClip: array<ProjClip16>;
@group(0) @binding(4) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> rTilePkts: array<u32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var shadowTex: texture_depth_2d;
@group(0) @binding(8) var shadowSmp: sampler_comparison;
@group(0) @binding(9) var<storage, read> rPktUv: array<PktUv>;
@group(0) @binding(10) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(11) var atlasSmp: sampler;
@group(0) @binding(12) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(13) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(14) var<storage, read> giCellIdx: array<u32>;
${writeGbuf ? '@group(0) @binding(15) var<storage, read_write> gbuf: array<GBufPx>;' : ''}

${makeCompactCoreHelpers(batchSize, false)}

fn sampleSunShadowK(p: vec3f, n: vec3f, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.05) - uR.shOrigin.xyz;
  let halfE = uR.shOrigin.w;
  let sx = dot(rel, uR.shRight.xyz) / halfE;
  let sy = dot(rel, uR.shUp.xyz) / halfE;
  let sz = (dot(rel, uR.shFwd.xyz) / uR.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  let invRes = 1.0 / max(uR.shUp.w, 512.0);
  let bias = uR.sunCol_bias.w;
  let zRef = clamp(sz - bias, 0.0, 1.0);
  let ang = 6.283185 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let cs = cos(ang); let sn = sin(ang);
  let rad = 2.2 * invRes;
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

fn evalScreenLanternK(p: vec3f, n: vec3f, rd: vec3f, baseCol: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.); }
  let d = sqrt(max(d2, 0.04));
  let L = toL / d;
  let ndl = max(dot(n, L), 0.0);
  if (ndl <= 0.0) { return vec3f(0.); }
  let att = 1.0 / (0.65 + d2 * lCol.w);
  let gMin = uR.gridMin.xyz; let gInv = uR.gridInv.xyz; let gDim = vec3i(uR.gridDim.xyz);
  let vis = lanternVis(p, n, lPos.xyz, gMin, gInv, gDim, uR.gridInv.w, &giCells, &giCellIdx, &surfels);
  let Hh = normalize(L - rd);
  let spec = pow(max(dot(n, Hh), 0.0), 36.0) * 0.14;
  return lCol.rgb * (att * vis * (baseCol * ndl + vec3f(spec)));
}

fn addLanternOrbK(col: vec3f, ro: vec3f, rd: vec3f, tSurf: f32, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return col; }
  let oc = lPos.xyz - ro;
  let tca = dot(oc, rd);
  if (tca <= 0.05 || tca >= tSurf) { return col; }
  let d2 = dot(oc, oc) - tca * tca;
  let r = lPos.w;
  if (d2 < r * r) { return lCol.rgb * 1.4 + vec3f(1.2); }
  let halo = exp(-d2 / (r * r * 14.0)) * 0.22;
  return col + lCol.rgb * halo;
}

@compute @workgroup_size(${tileSz}, ${tileSz})
fn ${fnName}(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid2: vec3u) {
  let lid = lid2.y * ${tileSz}u + lid2.x;
  let px = wid.xy * ${tileSz}u + lid2.xy;
  let W = u32(uR.view.x); let H = u32(uR.view.y);
  let inBounds = px.x < W && px.y < H;
  let maxRefs = u32(uR.opt.y);
  let tileBase = (wid.y * u32(uR.view.z) + wid.x) * 8u;

  if (lid == 0u) {
    atomicStore(&shAnyHit, 0u);
    atomicStore(&shNeedR2, 0u);
    atomicStore(&shMinT, 0x7f7fffffu);
    atomicStore(&shMaxT, 0u);
    atomicStore(&shSlabCnt, 0u);
  }
  let tStartAll = min(rOffsets[tileBase], maxRefs);
  let tEndAll = min(rOffsets[tileBase + 8u], maxRefs);
  let tCountAll = select(0u, tEndAll - tStartAll, tEndAll > tStartAll);

  let viewMode = i32(uR.env.y + 0.5);
  if (viewMode == 4) {
    if (inBounds) {
      let heat = clamp(f32(tCountAll) / 140., 0., 1.);
      let c = mix(vec3f(.03, .05, .14), mix(vec3f(.1, .75, .45), vec3f(1., .22, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(px) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);
  let cosRay = dot(rd, uR.fwd_far.xyz);
  let bg = skyCol(rd) * 1.15;

  if (tCountAll == 0u) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
${writeGbuf ? '      gbuf[px.y * W + px.x] = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h);' : ''}
    }
    return;
  }

  var t0 = 1e9; var z0 = 1e9; var hit0 = false; var n0 = vec3f(0., 1., 0.); var k0 = uR.wave.x;
  let discMul2 = uR.wave.w * uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let useClip = (u32(uR.shFwd.w + 0.5) & 2u) != 0u;
  let tileSmall = tCountAll <= BATCH;
  var stopBkt = 8u;

  if (tileSmall) {
    if (lid < tCountAll) {
      let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
      shSeed[lid] = rSeed[vid];
      shVid[lid] = vid;
    }
    workgroupBarrier();
    if (inBounds) {
      for (var b = 0u; b < 8u; b++) {
        if (b > 0u && z0 < bktMinZK(b)) { break; }
        let k0b = min(rOffsets[tileBase + b], maxRefs) - tStartAll;
        let k1b = min(rOffsets[tileBase + b + 1u], maxRefs) - tStartAll;
        for (var k = k0b; k < k1b; k++) {
${makeSeedTestSnippet(false)}
        }
      }
    }
  } else {
    for (var b = 0u; b < 8u; b++) {
      let bStart = min(rOffsets[tileBase + b], maxRefs);
      let bEnd = min(rOffsets[tileBase + b + 1u], maxRefs);
      if (bEnd <= bStart) { continue; }
      let bmZ = bktMinZK(b);
      if (b > 0u) {
        if (lid == 0u) { atomicStore(&shAnyOpen, 0u); }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) { atomicStore(&shAnyOpen, 1u); }
        workgroupBarrier();
        if (lid == 0u) { shOpenU = atomicLoad(&shAnyOpen); }
        if (workgroupUniformLoad(&shOpenU) == 0u) { stopBkt = b; break; }
      }
      let bCnt = bEnd - bStart;
      for (var base = 0u; base < bCnt; base += BATCH) {
        let cnt = min(BATCH, bCnt - base);
        if (lid < cnt) {
          let vid = rTilePkts[min(bStart + base + lid, maxRefs - 1u)];
          shSeed[lid] = rSeed[vid];
          shVid[lid] = vid;
        }
        workgroupBarrier();
        if (inBounds && z0 >= bmZ) {
          for (var k = 0u; k < cnt; k++) {
${makeSeedTestSnippet(false)}
          }
        }
        workgroupBarrier();
      }
    }
  }

  if (inBounds && hit0) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    shMaxTU = atomicLoad(&shMaxT);
  }
  let anyHit = workgroupUniformLoad(&shHitU) > 0u;
  let tileMaxT = bitcast<f32>(workgroupUniformLoad(&shMaxTU));
  if (!anyHit) {
    if (inBounds) {
      var c0 = bg;
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan0Pos, uR.lan0Col);
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan1Pos, uR.lan1Col);
      c0 = addLanternOrbK(c0, ro, rd, 80.0, uR.lan2Pos, uR.lan2Col);
      let mapped = pow(acesTonemap(c0 * uR.gridDim.w), vec3f(1.0 / 2.2));
      textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
${writeGbuf ? '      gbuf[px.y * W + px.x] = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h);' : ''}
    }
    return;
  }

  var effCached = tileSmall;
  var effCount = tCountAll;
  var useSlab = false;
  if (!tileSmall) {
    let K = uR.wave.x;
    let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
    let maxShift = 12.6 / K;
    var evalEndB = stopBkt;
    for (var b = stopBkt; b < 8u; b++) {
      if (bktMinZK(b) <= tileMaxT + 1.6) { evalEndB = b + 1u; } else { break; }
    }
    let scanEnd = min(rOffsets[tileBase + evalEndB], maxRefs);
    let scanCount = select(0u, scanEnd - tStartAll, scanEnd > tStartAll);
    effCount = scanCount;
    if (scanCount <= BATCH) {
      if (lid < scanCount) {
        let vid = rTilePkts[min(tStartAll + lid, maxRefs - 1u)];
        shSeed[lid] = rSeed[vid];
        shVid[lid] = vid;
      }
      workgroupBarrier();
      effCached = true;
    } else {
      for (var off = lid; off < scanCount; off += ${wgSize}u) {
        let vid = rTilePkts[min(tStartAll + off, maxRefs - 1u)];
        let pk = rSeed[vid];
        let rCut = sqrt(abs(f32(pk.n_rc2.w)));
        let d = length(vec3f(pk.px, pk.py, pk.pz) - ro);
        let pad = rCut + maxShift;
        if (d + pad >= tileMinT && d - pad <= tileMaxT) {
          let s = atomicAdd(&shSlabCnt, 1u);
          if (s < 256u) { shSlabVid[s] = vid; }
        }
      }
      workgroupBarrier();
      if (lid == 0u) { shSlabU = atomicLoad(&shSlabCnt); }
      let slabCnt = workgroupUniformLoad(&shSlabU);
      if (slabCnt <= 256u) {
        useSlab = true;
        effCount = slabCnt;
        if (slabCnt <= BATCH) {
          if (lid < slabCnt) {
            let vid = shSlabVid[lid];
            shSeed[lid] = rSeed[vid];
            shVid[lid] = vid;
          }
          workgroupBarrier();
          effCached = true;
        }
      }
    }
  }

  let s1 = evalSumAtK(ro + rd * t0, inBounds && hit0, n0, tStartAll, effCount, effCached, useSlab, lid);
  var t1 = t0; var ok1 = false; var conv = false;
  if (inBounds && hit0) {
    let A = s1.a; let B = s1.n;
    let norm = A.w / max(A.z, 1e-20);
    let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
    let n1 = normalize(B + vec3f(1e-12));
    ok1 = A.z > 1e-5 && dot(rd, n1) <= -.25 * uR.test.y;
    let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
    let lim = 3.14159 / k0 / max(-slope, .25);
    t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
    conv = ok1 && str1 >= uR.test.x && abs(th1) <= .18 && dot(rd, n1) <= -max(uR.test.y * 1.4, .08);
    if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
  let needR2 = workgroupUniformLoad(&shR2U) > 0u;
  var s2 = s1;
  if (needR2) {
    let s2n = evalSumAtK(ro + rd * t1, inBounds && ok1 && !conv, n0, tStartAll, effCount, effCached, useSlab, lid);
    if (!conv && s2n.a.z > 1e-5) { s2 = s2n; }
  }

  var colOut = bg;
  var tFinal = 80.0;
${writeGbuf ? '  var gOut = GBufPx(-1.0, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h, 0.h);' : ''}
  if (inBounds && ok1) {
    let A2 = s2.a; let B2 = s2.n;
    let len2 = length(A2.xy); let th2 = atan2(A2.y, A2.x);
    let n2 = normalize(B2 + vec3f(1e-12));
    let ok = A2.z > 1e-5 && dot(rd, n2) <= -uR.test.y * 0.25;
    if (ok) {
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / k0 / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / k0) / slope2, -lim2, lim2), t1, conv);
      let pHit = ro + rd * t;
      var n = n2; if (dot(n, rd) > 0.) { n = -n; }
      var baseCol = s2.c / max(A2.z, 1e-20);
${writeGbuf ? '      var pktMat = -1i;\n' : ''}      if (${writeGbuf ? '' : 'uR.env.z > .5 && '}s2.bestSrc != 0xffffffffu) {
        let uvr = rPktUv[s2.bestSrc];
        if (uvr.tx.x > -.5) {
${writeGbuf ? '          pktMat = i32(uvr.tx.x + .5);\n          if (uR.env.z > .5) {\n' : ''}          let qf = pHit - s2.bestP;
          let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
          let uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
          let distP = length(pHit - ro);
          let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.env.w, 1.));
          let texel = textureSampleLevel(atlasTex, atlasSmp, uvC, i32(uvr.tx.x + .5), lod);
          if (texel.a >= 0.42) {
            baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw;
          }
${writeGbuf ? '          }\n' : ''}        }
      }
      let giCol = (s2.g / max(A2.z, 1e-20)) * uR.env.x;
      if (viewMode == 3) {
        colOut = giCol * (0.45 + 0.55 * baseCol);
      } else {
        let sunVis = sampleSunShadowK(pHit, n, vec2f(px));
        let ndlSun = max(dot(n, uR.sunDir_int.xyz), 0.0);
        let Hh = normalize(uR.sunDir_int.xyz - rd);
        let sunSpec = pow(max(dot(n, Hh), 0.0), 28.0) * 0.08 * ndlSun * sunVis;
        var lit = baseCol * (uR.sunCol_bias.rgb * (uR.sunDir_int.w * ndlSun * sunVis)) + uR.sunCol_bias.rgb * sunSpec;
        lit += evalScreenLanternK(pHit, n, rd, baseCol, uR.lan0Pos, uR.lan0Col);
        lit += evalScreenLanternK(pHit, n, rd, baseCol, uR.lan1Pos, uR.lan1Col);
        lit += evalScreenLanternK(pHit, n, rd, baseCol, uR.lan2Pos, uR.lan2Col);
        if (viewMode == 2) { lit += baseCol * vec3f(0.025, 0.027, 0.032); }
        else { lit += baseCol * giCol; }
        let fogF = 1.0 - exp(-t * 0.0045);
        colOut = mix(lit, vec3f(0.32, 0.34, 0.38), fogF * 0.35);
      }
      tFinal = t;
${writeGbuf ? '      let packedFl = (s2.bestFl & 7u) | ((u32(max(pktMat + 1, 0)) & 255u) << 3u);\n      gOut = GBufPx(t, f16(n.x), f16(n.y), f16(n.z), f16(baseCol.r), f16(baseCol.g), f16(baseCol.b), 0.h, 0.h, 0.h, f16(packedFl));' : ''}
    }
  }

  if (inBounds) {
    if (viewMode != 3) {
      colOut = addLanternOrbK(colOut, ro, rd, tFinal, uR.lan0Pos, uR.lan0Col);
      colOut = addLanternOrbK(colOut, ro, rd, tFinal, uR.lan1Pos, uR.lan1Col);
      colOut = addLanternOrbK(colOut, ro, rd, tFinal, uR.lan2Pos, uR.lan2Col);
    }
    let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
    let mapped = clamp(pow(acesTonemap(max(colOut, vec3f(0.)) * uR.gridDim.w), vec3f(1.0 / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    textureStore(outTex, vec2i(px), vec4f(mapped, 1.));
${writeGbuf ? '    gbuf[px.y * W + px.x] = gOut;' : ''}
  }
}
`;
}

export const SHADER_SPONZA_RESOLVE_COMPACT = makeResolveCompactShader({ tileSz: 16, writeGbuf: false });
export const SHADER_SPONZA_RESOLVE_COMPACT8 = makeResolveCompactShader({ tileSz: 8, writeGbuf: false });
export const SHADER_SPONZA_RESOLVE_COMPACT_CMP = makeResolveCompactShader({ tileSz: 16, writeGbuf: true });
export const SHADER_SPONZA_RESOLVE_COMPACT8_CMP = makeResolveCompactShader({ tileSz: 8, writeGbuf: true });
