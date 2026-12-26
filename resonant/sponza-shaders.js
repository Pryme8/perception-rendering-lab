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
  p_st: vec4f,         // xyz: world pos, w: tangent sigma st
  n_sn: vec4f,         // xyz: world normal, w: normal sigma sn
  attr: vec4f,         // x: phase, y: amp, z: sharp, w: objId (material group or 0)
  col: vec4f,          // rgb: linear albedo, w: flags (bit 0 = doubleSided)
  clipA: vec4f,        // clip plane A
  clipB: vec4f,        // clip plane B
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
fn ellipsoidBounds(c: vec3f, nc: vec3f, rt: f32, rn: f32, tanX: f32, tanY: f32) -> vec4f {
  let rt2 = rt * rt; let d2 = rn * rn - rt2;
  let mxx = rt2 + d2 * nc.x * nc.x;
  let myy = rt2 + d2 * nc.y * nc.y;
  let mzz = rt2 + d2 * nc.z * nc.z;
  let mxz = d2 * nc.x * nc.z;
  let myz = d2 * nc.y * nc.z;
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
    return out;
  }
  let corners = array<vec2f, 6>(
    vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.),
    vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.)
  );
  let c = corners[vid];
  let r = pk.p_st.w * 1.45;
  let upRef = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(n.y) > 0.9);
  let t1 = normalize(cross(n, upRef));
  let t2 = cross(n, t1);
  let wp = pk.p_st.xyz + (t1 * c.x + t2 * c.y) * r;
  let rel = wp - u.shOrigin.xyz;
  let halfE = u.shOrigin.w;
  let sx = dot(rel, u.shRight.xyz) / halfE;
  let sy = dot(rel, u.shUp.xyz) / halfE;
  let sz = (dot(rel, u.shFwd.xyz) / u.shRight.w) * 0.5 + 0.5;
  out.pos = vec4f(sx, sy, sz, 1.);
  out.local = c;
  return out;
}

@fragment
fn fsPktSh(in: ShOut) {
  if (dot(in.local, in.local) > 1.0) { discard; }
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
  st_ds: vec2<f16>,    //  4B: x = st, y = doubleSided
  srcIdx: u32,         //  4B: packet idx for UV lookup
};
`;

// FP16 split SoA projection for Sponza static world wave packets
export const SHADER_SPONZA_PROJECT = 'enable f16;\n' + SPONZA_COMMON + SPONZA_F16_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> pktGi: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> projEval16: array<ProjEval16>;
@group(0) @binding(4) var<storage, read_write> projClip16: array<ProjClip16>;
@group(0) @binding(5) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csProject(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pk = packets[gid];
  let wp = pk.p_st.xyz;
  var wn = pk.n_sn.xyz;
  let st = pk.p_st.w;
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
  let nc = vec3f(dot(wn, u.right_tanY.xyz), dot(wn, u.up_near.xyz), dot(wn, u.fwd_far.xyz));
  // Guard near-camera packets so ellipsoidBounds never falls back to fullscreen [-2,2]
  let czSafe = max(cz, rMax + 0.08);
  let ndc = ellipsoidBounds(vec3f(cx, cy, czSafe), nc, u.wave.z * st, 3. * sn, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1. || ndc.x > 1. || ndc.w < -1. || ndc.z > 1.) { return; }

  let W = u.view.x; let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * .5 + .5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * .5 + .5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((.5 - ndc.w * .5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((.5 - ndc.z * .5) * H)), 0, i32(H) - 1);
  let tx0 = u32(px0 >> 4); let tx1 = u32(px1 >> 4);
  let ty0 = u32(py0 >> 4); let ty1 = u32(py1 >> 4);

  let vid = atomicAdd(&visCount, 1u);
  var cA = vec4<f16>(0.h);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > .25) {
    cA = vec4<f16>(vec3<f16>(pk.clipA.xyz), f16(dot(pk.clipA.xyz, wp) - pk.clipA.w));
  }
  var cB = vec4<f16>(0.h);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > .25) {
    cB = vec4<f16>(vec3<f16>(pk.clipB.xyz), f16(dot(pk.clipB.xyz, wp) - pk.clipB.w));
  }
  let rCut2 = max(7.5 * st * st, 9.5 * sn * sn);
  let giVal = pktGi[gid].rgb;
  projEval16[vid] = ProjEval16(
    vec4f(wp, pk.attr.x),
    vec4<f16>(vec3<f16>(wn), f16(rCut2)),
    vec4<f16>(f16(1. / max(st, 1e-4)), f16(1. / max(sn, 1e-4)), f16(pk.attr.y), f16(pk.attr.z)),
    vec4<f16>(vec3<f16>(pk.col.rgb), f16(select(0., 1., ds))),
    vec4<f16>(vec3<f16>(min(giVal, vec3f(60000.))), 0.h)
  );
  projClip16[vid] = ProjClip16(cA, cB, vec2<f16>(f16(st), f16(select(0., 1., ds))), gid);
  projBounds[vid] = vec4u(tx0, tx1, ty0, ty1);

  let tilesX = u32(u.view.z);
  for (var ty = ty0; ty <= ty1; ty++) {
    let row = ty * tilesX;
    for (var tx = tx0; tx <= tx1; tx++) {
      atomicAdd(&tileCounts[row + tx], 1u);
    }
  }
}
`;

export const SHADER_SPONZA_SCAN = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uScan: CamU;
@group(0) @binding(1) var<storage, read> scCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursors: array<u32>;
@group(0) @binding(4) var<storage, read_write> statsBuf: array<u32>;
var<workgroup> shScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nTiles = u32(uScan.view.z) * u32(uScan.view.w);
  let per = (nTiles + 255u) / 256u;
  let lo = tid * per; let hi = min(lo + per, nTiles);
  var sum = 0u;
  for (var i = lo; i < hi; i++) { sum += scCounts[i]; }
  shScan[tid] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shScan[tid - off]; }
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let base = select(0u, shScan[tid - 1u], tid > 0u);
  var acc = base;
  for (var i = lo; i < hi; i++) {
    tileOffsets[i] = acc;
    tileCursors[i] = acc;
    acc += scCounts[i];
  }
  if (tid == 255u) {
    tileOffsets[nTiles] = shScan[255];
    statsBuf[1] = shScan[255];
  }
}
`;

export const SHADER_SPONZA_BIN = SPONZA_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> uBin: CamU;
@group(0) @binding(1) var<storage, read> binVisCount: u32;
@group(0) @binding(2) var<storage, read> binBounds: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> binCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tilePkts: array<u32>;

@compute @workgroup_size(64)
fn csBin(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= binVisCount) { return; }
  let b = binBounds[vid];
  let tilesX = u32(uBin.view.z);
  let maxRefs = u32(uBin.opt.y);
  for (var ty = b.z; ty <= b.w; ty++) {
    let row = ty * tilesX;
    for (var tx = b.x; tx <= b.y; tx++) {
      let slot = atomicAdd(&binCursors[row + tx], 1u);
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

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shEval[lid] = rEval[vid];
        if (uvOn) { shClip[lid] = rClip[vid]; }
      }
      workgroupBarrier();
    }
    if (hasHit) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shEval[k];
        let q = p - pk.p_ph.xyz;
        let d2 = dot(q, q);
        if (d2 > f32(pk.n_rc2.w)) { continue; }
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(q, wn);
        let invSt = f32(pk.inv_a_s.x);
        let invSn = f32(pk.inv_a_s.y);
        let ut = (d2 - dn * dn) * (invSt * invSt * 0.5);
        let un = (dn * dn) * (invSn * invSn * 0.5);
        let arg = -(ut + un);
        if (arg < -11.5) { continue; }
        let a = f32(pk.inv_a_s.z) * exp(arg);
        if (a < 1e-5) { continue; }
        if (gateCos > -1. && dot(wn, n0) < gateCos) { env += a; continue; }
        let sh = f32(pk.inv_a_s.w);
        let w = select(a, a * min(exp(clamp(shScale * sh * dn, -40., 40.)), 4000.), abs(sh) > 1e-4);
        let kLoc = invSn * 1.55;
        let ph = kLoc * dn + pk.p_ph.w;
        re += w * cos(ph); im += w * sin(ph);
        grown += w; env += a;
        nSum += w * wn;
        cSum += w * vec3f(pk.col_fl.rgb);
        gSum += w * vec3f(pk.gi_pad.rgb);
        if (uvOn && w > bestW) {
          bestW = w;
          bestP = pk.p_ph.xyz;
          bestSrc = shClip[k].srcIdx;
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
  let discMul = uR.wave.w;
  let visFace = max(.004, .35 * uR.test.y);
  let maxRefs = u32(uR.opt.y);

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
        let kLoc = f32(pk.inv_a_s.y) * 1.55;
        let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / kLoc);
        let t = dot(discC - ro, wn) / dn;
        if (t <= uR.up_near.w || t >= t0) { continue; }
        let q = ro + rd * t;
        let dv = q - discC;
        let cl = shClip[k];
        let st = f32(cl.st_ds.x);
        let r = discMul * st;
        if (dot(dv, dv) > r * r) { continue; }
        if (t < t0) { t0 = t; hit0 = true; n0 = wn; k0 = kLoc; }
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
          if (uR.env.z > .5) { shClip[lid] = rClip[vid]; }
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
        // GI-only visualization: pure indirect wave-packet radiance (colour bleed + sky bounce)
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
        if (viewMode == 2) {
          // Direct-only (tiny constant ambient so shadows aren't NaN-black)
          lit += baseCol * vec3f(0.025, 0.027, 0.032);
        } else {
          lit += baseCol * giCol;
        }
        // Subtle sunlit warm aerial perspective across the 30m hall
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
  @location(2) uv_tex: vec3f,
};
struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex: vec3f,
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
  o.wp = in.p; o.wn = in.n; o.uv_tex = in.uv_tex;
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
  let layer = i32(in.uv_tex.z + 0.5);
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex.xy, max(layer, 0));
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
`;
