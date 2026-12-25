// Purpose-built compute-first tile-based WebGPU engine for Resonant Surfaces (zero Babylon.js, zero fullscreen MRT stack).
// Features:
//   1. Native GPU rigid instancing: repeating components stay instanced in VRAM as 1 canonical packet slice + (R, t, s) transforms.
//   2. Order-independent O(M) counting-bin tile assignment (no radix sort needed: wave summation & min-depth are commutative).
//   3. Single-pass 16x16 workgroup-shared tile resolve: Round 0 (dual-layer opaque + full-res glass discs), Round 1 (wave sum + phase step),
//      Round 2 (confirmed sum + own-face gating + GGX PBR + FP32 shadows + volumetric light-shaft mist + per-pixel UV atlas lookup).
//   4. Optional compact-support polynomial envelope + range-reduced minimax sincos (fastKernel) A/B switchable against exact Gaussian.
//   5. Pure-compute multi-bounce GI (1 workgroup/gatherer reduction + exact 8x8x8 spatial-grid spread, zero render targets).

export const SHADER_BUILD = /* wgsl */`
struct BuildParams { a: vec4f, b: vec4f, c: vec4f }; // a:(n, mask, pass, crease) b:(invR, reach2, R2, amp) c:(K, sharp, it, inn)
struct BPt { p: vec3f, amp: f32, n: vec3f, pad: f32 };
@group(0) @binding(0) var<uniform> bp: BuildParams;
@group(0) @binding(1) var<storage, read> pts: array<BPt>;
@group(0) @binding(2) var<storage, read> start: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> info: array<vec4f>;
@group(0) @binding(5) var<storage, read> phIn: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> phOut: array<vec2f>;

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
  var albSum = me.pad; var albSq = me.pad * me.pad; var albCnt = 1.;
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
          if (c < .77) {
            fold++;
            let convex = dot(dv, me.n) <= 0. && dot(dv, o.n) >= 0.;
            side += select(-1, 1, convex);
            if (convex) {
              if (d2 < d0) { d1 = d0; j1 = j0; d0 = d2; j0 = i32(j); }
              else if (d2 < d1) { d1 = d2; j1 = i32(j); }
            }
          } else {
            bend += max(0., 1. - c); cnt += 1.;
            albSum += o.pad; albSq += o.pad * o.pad; albCnt += 1.;
          }
        }
      }
    }
  }
  let flat = 1. - sm(.07, .24, sqrt(max(0., 2. * bend) / max(cnt, 1.)));
  let sh = select(flat, crease * select(-1., 1., side >= 0), fold >= 2);
  let mAlb = albSum / albCnt;
  let stdAlb = sqrt(max(0., albSq / albCnt - mAlb * mAlb));
  let relC = select(0., clamp(stdAlb / max(mAlb, .08), 0., 2.), albCnt > 2.5);
  info[i] = vec4f(sh, f32(j0), f32(j1), relC);
}

@compute @workgroup_size(64)
fn csLock(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(bp.a.x); if (i >= n) { return; }
  let mask = u32(bp.a.y); let own = bp.a.z > 1.5; let inv = bp.b.x; let R2 = bp.b.z;
  let K = bp.c.x; let sharp = bp.c.y; let it = bp.c.z; let inn = bp.c.w;
  let me = pts[i]; let c0 = vec3i(floor(me.p * inv));
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let s = hslot(c0 + vec3i(dx, dy, dz), mask);
        let a = start[s]; let b = start[s + 1u];
        for (var q = a; q < b; q++) {
          let j = order[q]; let o = pts[j]; let dv = me.p - o.p; let d2 = dot(dv, dv);
          if (d2 >= R2) { continue; }
          let dn = dot(dv, o.n); let e = o.amp * exp(-(d2 - dn * dn) * it - dn * dn * inn);
          if (e < 1e-5) { continue; }
          if (own && dot(me.n, o.n) < .77) { env += e; continue; }
          let sh = info[j].x;
          let w = select(e, e * min(exp(clamp(sharp * sh * dn, -40., 40.)), 4000.), abs(sh) > 1e-4);
          let ph0 = select(phIn[j].x, phIn[j].y, own);
          let ph = K * dn + ph0;
          re += w * cos(ph); im += w * sin(ph); grown += w; env += e;
        }
      }
    }
  }
  let k = env / max(grown, 1e-30);
  let fix = atan2(im * k, re * k);
  let prev = phIn[i];
  phOut[i] = select(vec2f(prev.x - fix, prev.y), vec2f(prev.x, prev.y - fix), own);
}
`;

const COMMON_STRUCTS = /* wgsl */`
struct Packet {
  p_st: vec4f,         // xyz: local pos, w: tangent sigma st
  n_sn: vec4f,         // xyz: local normal, w: normal sigma sn
  attr: vec4f,         // x: phase, y: amp, z: sharp, w: local objId
  col: vec4f,          // rgb: albedo, w: pad
  clipA: vec4f,        // exact boundary (|xyz|=2) or outward crease (|xyz|=1) clip plane A
  clipB: vec4f,        // clip plane B
};
struct Instance {
  pos_scale: vec4f,    // xyz: world translation, w: uniform scale
  quat: vec4f,         // xyzw: unit rotation quaternion (0,0,0,1 = identity)
  slice: vec4u,        // x: canonical pktStart, y: pktCount, z: objId, w: matId
  tint: vec4f,         // rgb: colour multiplier, w: alpha (1=opaque, <1=glass)
  bound_h: vec4f,      // xyz: local bounding sphere center, w: local bound radius (incl. packet footprint)
  lod_info: vec4f,     // x: base spacing h, y: isProgressive (1 or 0), z: pad, w: pad
};
struct PktUv {
  tu: vec4f,           // xyz: dU/dp, w: u0
  tv: vec4f,           // xyz: dV/dp, w: v0
  tx: vec4f,           // x: atlas layer (<0 untextured), yzw: plain tint rgb
  uvLim: vec4f,        // x: uMin, y: vMin, z: uMax, w: vMax (triangle UV clamp prevents black atlas-gutter bleed)
};
struct ProjPkt {
  p_st: vec4f,
  n_sn: vec4f,
  attr: vec4f,         // x: phase, y: amp, z: sharp, w: objId
  col_mat: vec4f,      // rgb: tinted albedo, w: matId
  clipA: vec4f,
  clipB: vec4f,
  src_pad: vec4u,      // x: canonical packet idx (for UV lookup)
};
struct CamU {
  pos_tanX: vec4f,     // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f,   // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,      // xyz: camUp, w: near
  fwd_far: vec4f,      // xyz: camFwd, w: far
  view: vec4f,         // x: w, y: h, z: tilesX, w: tilesY
  wave: vec4f,         // x: K, y: sharpScale, z: footMul (2.6), w: discMul (1.0)
  test: vec4f,         // x: thr (0.14), y: graze, z: agree (0.5), w: steep (0.04)
  opt: vec4f,          // x: totalLogicalPkts, y: maxTileRefs, z: gateCos (0.77 or -2), w: shadowOn
  lightPos: vec4f,     // xyz: lightPos, w: bias
  lightRight: vec4f,   // xyz: lightRight, w: lightTanX
  lightUp: vec4f,      // xyz: lightUp, w: lightTanY
  lightFwd: vec4f,     // xyz: lightFwd, w: softLampRadius
  mat0: vec4f,         // rough, metal, glow, edgeAA
  mat1: vec4f,         // rough, metal, glow, pad
  mat2: vec4f,         // rough, metal, glow, pad
  env: vec4f,          // x: giStrength (0=flat, >0=compute GI), y: fog, z: fastKernel (0=Gaussian, 1=poly+minimax), w: mode (0=lit, 1=heatmap)
  lod: vec4f,          // x: frustumCullOn, y: progLodOn, z: lodMinPx, w: nInstances
  uvTex: vec4f,        // x: uvTexOn (0 or 1), y: atlasLodScale, z: 0, w: 0
  fov: vec4f,          // gaze-following detail. xy: gaze in pixels, z: pixels per degree (0 = off), w: growth of packet spacing per degree
  fov2: vec4f,         // x: largest spacing ratio, y: radius in degrees kept at full detail, z: fewest packets kept per instance, w: 0
  vrs: vec4f,          // x: vrsOn (0/1), y: fill (0 copy, 1 filter, 2 filter+pkt noise), z: ppd for VRS, w: skipR2Ecc (0 = off, >0 = deg)
};
fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2. * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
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
`;

export const SHADER_CULL_INST = COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read_write> instVis: array<vec4f>; // x: activeCount, y: stScale, z: visible, w: pxPerH

@compute @workgroup_size(64)
fn csCullInst(@builtin(global_invocation_id) id: vec3u) {
  let ii = id.x;
  if (ii >= u32(u.lod.w)) { return; }
  let inst = instances[ii];
  let pktCount = inst.slice.y;
  let sc = inst.pos_scale.w;
  let wc = qrot(inst.quat, inst.bound_h.xyz) * sc + inst.pos_scale.xyz;
  let wr = inst.bound_h.w * sc;
  let rel = wc - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let tanX = u.pos_tanX.w; let tanY = u.right_tanY.w;

  if (u.lod.x > .5) {
    if (cz + wr <= u.up_near.w || cz - wr >= u.fwd_far.w) {
      instVis[ii] = vec4f(0., 1., 0., 0.); return;
    }
    let c = vec3f(cx, cy, cz);
    let nL = normalize(vec3f(1., 0., tanX));
    let nR = normalize(vec3f(-1., 0., tanX));
    let nB = normalize(vec3f(0., 1., tanY));
    let nT = normalize(vec3f(0., -1., tanY));
    if (dot(c, nL) < -wr || dot(c, nR) < -wr || dot(c, nB) < -wr || dot(c, nT) < -wr) {
      instVis[ii] = vec4f(0., 1., 0., 0.); return;
    }
  }

  let zNear = max(cz - wr, u.up_near.w);
  let pxPerH = (inst.lod_info.x * sc / zNear) * (u.view.y / (2. * tanY));
  var keepCnt = pktCount;
  var stScale = 1.;
  if (u.lod.y > .5 && inst.lod_info.y > .5 && u.lod.z > 0. && pxPerH < u.lod.z) {
    let maxRatio = select(1.8, 1.45, u.opt.z > -1.); // conservative cap on sharp-creased parts
    let ratio = min(u.lod.z / max(pxPerH, 1e-4), maxRatio);
    let frac = 1. / (ratio * ratio);
    let minKeep = min(pktCount, max(300u, u32(f32(pktCount) * .30)));
    keepCnt = clamp(u32(ceil(f32(pktCount) * frac)), minKeep, pktCount);
    stScale = sqrt(f32(pktCount) / f32(keepCnt));
  }
  instVis[ii] = vec4f(f32(keepCnt), stScale, 1., pxPerH);
}
`;

export const SHADER_PROJECT = COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> instOfPkt: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> projPkts: array<ProjPkt>;
@group(0) @binding(5) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> pktGi: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> projGi: array<vec4f>; // rgb: gathered GI, w: glass alpha
@group(0) @binding(10) var<storage, read> instVis: array<vec4f>;

@compute @workgroup_size(64)
fn csProject(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pair = instOfPkt[gid];
  let iv = instVis[pair.x];
  if (iv.z < .5) { return; }
  let inst = instances[pair.x];
  let localIdx = pair.y - inst.slice.x;
  if (localIdx >= u32(iv.x)) { return; }
  let pk = packets[pair.y];
  let sc = inst.pos_scale.w;
  let wp = qrot(inst.quat, pk.p_st.xyz) * sc + inst.pos_scale.xyz;
  let wn = normalize(qrot(inst.quat, pk.n_sn.xyz));
  let sn = pk.n_sn.w * sc;

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  // Gaze-following detail: a packet survives if its index lies in the prefix its own distance from the gaze allows.
  // Any prefix of a progressive part covers the whole part evenly, so the kept set thins smoothly with eccentricity.
  var stS = iv.y;
  if (u.fov.z > 0. && inst.lod_info.y > .5 && cz > u.up_near.w) {
    let sp = vec2f((dot(rel, u.right_tanY.xyz) / (cz * u.pos_tanX.w) * .5 + .5) * u.view.x,
                   (.5 - dot(rel, u.up_near.xyz) / (cz * u.right_tanY.w) * .5) * u.view.y);
    let ecc = length(sp - u.fov.xy) / u.fov.z;
    let ratio = clamp(1. + u.fov.w * (ecc - u.fov2.y), 1., u.fov2.x);
    let pc = f32(inst.slice.y);
    let keepN = min(iv.x, max(ceil(pc / (ratio * ratio)), min(pc, u.fov2.z)));
    if (f32(localIdx) >= keepN) { return; }
    stS = sqrt(pc / keepN);
  }
  let st = pk.p_st.w * sc * stS;
  let rMax = max(u.wave.z * st, 3. * sn);
  if (cz + rMax <= u.up_near.w || cz - rMax >= u.fwd_far.w) { return; }
  let bfCone = select(.55, .35, u.opt.z > -1.);
  if (dot(wn, rel) > rMax + bfCone * length(rel)) { return; }
  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let nc = vec3f(dot(wn, u.right_tanY.xyz), dot(wn, u.up_near.xyz), dot(wn, u.fwd_far.xyz));

  let ndc = ellipsoidBounds(vec3f(cx, cy, cz), nc, u.wave.z * st, 3. * sn, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1. || ndc.x > 1. || ndc.w < -1. || ndc.z > 1.) { return; }

  let W = u.view.x; let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * .5 + .5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * .5 + .5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((.5 - ndc.w * .5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((.5 - ndc.z * .5) * H)), 0, i32(H) - 1);
  let tx0 = u32(px0 >> 4); let tx1 = u32(px1 >> 4);
  let ty0 = u32(py0 >> 4); let ty1 = u32(py1 >> 4);

  let vid = atomicAdd(&visCount, 1u);
  var cA = vec4f(0.);
  if (dot(pk.clipA.xyz, pk.clipA.xyz) > .25) {
    let cn = qrot(inst.quat, pk.clipA.xyz);
    cA = vec4f(cn, pk.clipA.w * sc + dot(cn, inst.pos_scale.xyz));
  }
  var cB = vec4f(0.);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > .25) {
    let cn = qrot(inst.quat, pk.clipB.xyz);
    cB = vec4f(cn, pk.clipB.w * sc + dot(cn, inst.pos_scale.xyz));
  }
  let objId = f32(inst.slice.z) + pk.attr.w;
  projPkts[vid] = ProjPkt(
    vec4f(wp, st),
    vec4f(wn, sn),
    vec4f(pk.attr.x, pk.attr.y, pk.attr.z, objId),
    vec4f(pk.col.rgb * inst.tint.rgb, f32(inst.slice.w)),
    cA, cB,
    vec4u(pair.y, bitcast<u32>(pk.col.w), 0u, 0u)
  );
  projGi[vid] = vec4f(pktGi[gid].rgb, inst.tint.w);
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

// shader-f16 split SoA projection:
//   - ProjEval16 (48 B/pkt): p_ph (f32 xyz+phase), n_invSt (f16 normal + 1/st), attr (f16 1/sn, amp, sharp, alpha), col_m (f16 rgb+mat), gi_obj (f16 gi+objId)
//   - ProjClip16 (16 B/pkt): clipA + clipB (f16 normal + local plane offset), stored in projGiBuf and ONLY read in Round 0!
// Eliminates per-packet divisions in evalSumAt and halves workgroup-shared memory footprint (3 KB for BATCH=64).
export const SHADER_PROJECT_F16 = 'enable f16;\n' + COMMON_STRUCTS + /* wgsl */`
struct ProjEval16 {
  p_ph: vec4f,         // 16B: xyz = wp (f32), w = phase (f32)
  n_rc2: vec4<f16>,    //  8B: xyz = wn (f16), w = rCut2 = max(7.5*st^2, 9.5*sn^2) (f16)
  inv_a_s: vec4<f16>,  //  8B: x = invSt, y = invSn, z = amp, w = sharp
  col_m: vec4<f16>,    //  8B: rgb = tinted albedo, w = matId
  gi_obj: vec4<f16>,   //  8B: rgb = gathered GI, w = objId
};
struct ProjClip16 {
  clipA: vec4<f16>,    //  8B: xyz = clipA normal, w = local offset (dot(cn, wp) - cd)
  clipB: vec4<f16>,    //  8B: xyz = clipB normal, w = local offset (dot(cn, wp) - cd)
  st_al: vec2<f16>,    //  4B: x = st, y = glassAlpha
  srcIdx: u32,         //  4B: canonical packet idx (for UV lookup)
};
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> instOfPkt: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> projEval16: array<ProjEval16>;
@group(0) @binding(5) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> visCount: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> tileCounts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> pktGi: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> projClip16: array<ProjClip16>;
@group(0) @binding(10) var<storage, read> instVis: array<vec4f>;

@compute @workgroup_size(64)
fn csProject(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pair = instOfPkt[gid];
  let iv = instVis[pair.x];
  if (iv.z < .5) { return; }
  let inst = instances[pair.x];
  let localIdx = pair.y - inst.slice.x;
  if (localIdx >= u32(iv.x)) { return; }
  let pk = packets[pair.y];
  let sc = inst.pos_scale.w;
  let wp = qrot(inst.quat, pk.p_st.xyz) * sc + inst.pos_scale.xyz;
  let wn = normalize(qrot(inst.quat, pk.n_sn.xyz));
  let sn = pk.n_sn.w * sc;

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  // Gaze-following detail: a packet survives if its index lies in the prefix its own distance from the gaze allows.
  // Any prefix of a progressive part covers the whole part evenly, so the kept set thins smoothly with eccentricity.
  var stS = iv.y;
  if (u.fov.z > 0. && inst.lod_info.y > .5 && cz > u.up_near.w) {
    let sp = vec2f((dot(rel, u.right_tanY.xyz) / (cz * u.pos_tanX.w) * .5 + .5) * u.view.x,
                   (.5 - dot(rel, u.up_near.xyz) / (cz * u.right_tanY.w) * .5) * u.view.y);
    let ecc = length(sp - u.fov.xy) / u.fov.z;
    let ratio = clamp(1. + u.fov.w * (ecc - u.fov2.y), 1., u.fov2.x);
    let pc = f32(inst.slice.y);
    let keepN = min(iv.x, max(ceil(pc / (ratio * ratio)), min(pc, u.fov2.z)));
    if (f32(localIdx) >= keepN) { return; }
    stS = sqrt(pc / keepN);
  }
  let st = pk.p_st.w * sc * stS;
  let rMax = max(u.wave.z * st, 3. * sn);
  if (cz + rMax <= u.up_near.w || cz - rMax >= u.fwd_far.w) { return; }
  let bfCone = select(.55, .35, u.opt.z > -1.);
  if (dot(wn, rel) > rMax + bfCone * length(rel)) { return; }
  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let nc = vec3f(dot(wn, u.right_tanY.xyz), dot(wn, u.up_near.xyz), dot(wn, u.fwd_far.xyz));

  let ndc = ellipsoidBounds(vec3f(cx, cy, cz), nc, u.wave.z * st, 3. * sn, u.pos_tanX.w, u.right_tanY.w);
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
    let cn = qrot(inst.quat, pk.clipA.xyz);
    let cd = pk.clipA.w * sc + dot(cn, inst.pos_scale.xyz);
    cA = vec4<f16>(vec3<f16>(cn), f16(dot(cn, wp) - cd));
  }
  var cB = vec4<f16>(0.h);
  if (dot(pk.clipB.xyz, pk.clipB.xyz) > .25) {
    let cn = qrot(inst.quat, pk.clipB.xyz);
    let cd = pk.clipB.w * sc + dot(cn, inst.pos_scale.xyz);
    cB = vec4<f16>(vec3<f16>(cn), f16(dot(cn, wp) - cd));
  }
  let objId = f32(inst.slice.z) + pk.attr.w;
  let rCut2 = max(7.5 * st * st, 9.5 * sn * sn);
  projEval16[vid] = ProjEval16(
    vec4f(wp, pk.attr.x),
    vec4<f16>(vec3<f16>(wn), f16(rCut2)),
    vec4<f16>(f16(1. / max(st, 1e-4)), f16(1. / max(sn, 1e-4)), f16(pk.attr.y), f16(pk.attr.z)),
    vec4<f16>(vec3<f16>(pk.col.rgb * inst.tint.rgb), f16(inst.slice.w)),
    vec4<f16>(vec3<f16>(pktGi[gid].rgb), f16(objId))
  );
  let relByte = u32(clamp(pk.col.w * 127., 0., 255.) + .5);
  projClip16[vid] = ProjClip16(cA, cB, vec2<f16>(f16(st), f16(inst.tint.w)), (pair.y & 0xffffffu) | (relByte << 24u));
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

export const SHADER_SCAN = COMMON_STRUCTS + /* wgsl */`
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

export const SHADER_BIN = COMMON_STRUCTS + /* wgsl */`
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

// Pure-compute multi-bounce GI: 1 workgroup of 64 threads per gatherer (1 ray/thread + shared-mem reduction -> zero GI render targets!)
export const SHADER_GI_GATHER = /* wgsl */`
struct GiU {
  info: vec4f,         // x: NK, y: M (occluder discs), z: discRadius, w: skyBright
  info2: vec4f,        // x: shadowOn, y: resetPrev, z: invReach2, w: logicalCount
  lightPos: vec4f,     // xyz: lightPos, w: bias
  lightRight: vec4f,   // xyz: lightRight, w: lightTanX
  lightUp: vec4f,      // xyz: lightUp, w: lightTanY
  lightFwd: vec4f,     // xyz: lightFwd, w: pad
  gridMin: vec4f,      // xyz: grid min, w: cell size
  gridInfo: vec4f,     // x: invCell, y: G (8), z: useGrid, w: pad
};
struct GiPt { p_st: vec4f, n_obj: vec4f, col_glow: vec4f };
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> giPts: array<GiPt>;
@group(0) @binding(2) var<storage, read> giPrev: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> giNext: array<vec4f>;
@group(0) @binding(4) var shadowTex: texture_2d<f32>;

var<workgroup> shSum: array<vec3f, 64>;

fn skyCol(d: vec3f) -> vec3f {
  return mix(vec3f(.04, .045, .06), vec3f(.35, .45, .65), smoothstep(-.3, .7, d.y));
}
fn rnd(a: f32) -> f32 { return fract(sin(a) * 43758.5453); }

fn fromLamp(p: vec3f, n: vec3f) -> f32 {
  let rel = p - gu.lightPos.xyz;
  let L = normalize(-rel);
  var lit = 1.;
  if (gu.info2.x > .5) {
    let lz = dot(rel, gu.lightFwd.xyz);
    if (lz > .1) {
      let nx = dot(rel, gu.lightRight.xyz) / (lz * gu.lightRight.w);
      let ny = dot(rel, gu.lightUp.xyz) / (lz * gu.lightUp.w);
      if (abs(nx) < .99 && abs(ny) < .99) {
        let uv = vec2f(nx * .5 + .5, .5 - ny * .5);
        let shRes = f32(textureDimensions(shadowTex).x);
        let tc = clamp(vec2i(floor(uv * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
        lit = f32(textureLoad(shadowTex, tc, 0).x >= length(rel) - 2.5 * gu.lightPos.w);
      }
    }
  }
  return 1.15 * max(dot(n, L), 0.) * lit;
}

@compute @workgroup_size(64)
fn csGiGather(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let NK = u32(gu.info.x);
  if (i >= NK) { return; }
  let k = giPts[i];
  let kn = k.n_obj.xyz; let kp = k.p_st.xyz;
  let a = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(kn.x) > .9);
  let ex = normalize(cross(kn, a)); let ey = cross(kn, ex);
  let o = kp + kn * (.5 * k.p_st.w);
  let M = u32(gu.info.y); let R2 = gu.info.z * gu.info.z;
  let turn = 6.28318 * rnd(f32(i) * 12.9898);
  let u = (f32(r) + .5) / 64.; let phi = turn + f32(r) * 2.39996; let sn = sqrt(u);
  let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sn + kn * sqrt(1. - u));

  var best = 1e9; var hit = -1i; var back = false;
  for (var j = 0u; j < M; j++) {
    let e = giPts[j]; let en = e.n_obj.xyz; let ep = e.p_st.xyz;
    let dn = dot(dir, en);
    if (abs(dn) < 1e-4) { continue; }
    let own = ep - kp;
    if (dot(en, kn) > .3 && dot(own, own) < 6.25 * R2) { continue; }
    let rel = o - ep; let behind = dot(rel, en);
    if (dn > 0. && behind * behind < .0625 * dot(rel, rel)) { continue; }
    let t = dot(ep - o, en) / dn;
    if (t <= 1e-3 || t >= best) { continue; }
    let q = o + dir * t - ep;
    if (dot(q, q) > R2) { continue; }
    best = t; hit = i32(j); back = dn > 0.;
  }
  var contrib = vec3f(0.);
  if (hit < 0) { contrib = skyCol(dir) * gu.info.w; }
  else if (!back) {
    let e = giPts[u32(hit)];
    let got = select(giPrev[u32(hit)].rgb, vec3f(0.), gu.info2.y > .5);
    contrib = e.col_glow.rgb * (vec3f(fromLamp(e.p_st.xyz, e.n_obj.xyz) + e.col_glow.w) + got);
  }
  shSum[r] = contrib;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (r < stride) { shSum[r] += shSum[r + stride]; }
    workgroupBarrier();
  }
  if (r == 0u) { giNext[i] = vec4f(shSum[0] / 64., 1.); }
}
`;

export const SHADER_GI_SPREAD = COMMON_STRUCTS + /* wgsl */`
struct GiU {
  info: vec4f,         // x: NK, y: M, z: discRadius, w: skyBright
  info2: vec4f,        // x: shadowOn, y: resetPrev, z: invReach2, w: logicalCount
  lightPos: vec4f, lightRight: vec4f, lightUp: vec4f, lightFwd: vec4f,
  gridMin: vec4f,      // xyz: grid min, w: cell size
  gridInfo: vec4f,     // x: invCell, y: G (8), z: useGrid, w: pad
};
struct GiPt { p_st: vec4f, n_obj: vec4f, col_glow: vec4f };
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> packets: array<Packet>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> instOfPkt: array<vec2u>;
@group(0) @binding(4) var<storage, read> giPts: array<GiPt>;
@group(0) @binding(5) var<storage, read> giVals: array<vec4f>;
@group(0) @binding(6) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> giIdx: array<u32>;
@group(0) @binding(8) var<storage, read_write> pktGi: array<vec4f>;

@compute @workgroup_size(64)
fn csGiSpread(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(gu.info2.w)) { return; }
  let pair = instOfPkt[gid];
  let inst = instances[pair.x];
  let pk = packets[pair.y];
  let wp = qrot(inst.quat, pk.p_st.xyz) * inst.pos_scale.w + inst.pos_scale.xyz;
  let wn = normalize(qrot(inst.quat, pk.n_sn.xyz));
  let invR2 = gu.info2.z;
  var sum = vec3f(0.); var ws = 0.;
  if (gu.gridInfo.z > .5) {
    let G = i32(gu.gridInfo.y); let inv = gu.gridInfo.x; let lo = gu.gridMin.xyz;
    let rMax = sqrt(9.5 / max(invR2, 1e-6)) + 1e-3 * gu.gridMin.w;
    let c0 = vec3i(floor((wp - vec3f(rMax) - lo) * inv));
    let c1 = vec3i(floor((wp + vec3f(rMax) - lo) * inv));
    if (!(c1.x < 0 || c1.y < 0 || c1.z < 0 || c0.x >= G || c0.y >= G || c0.z >= G)) {
      let a = max(c0, vec3i(0)); let b = min(c1, vec3i(G - 1));
      for (var cz = a.z; cz <= b.z; cz++) {
        for (var cy = a.y; cy <= b.y; cy++) {
          let row = (cz * G + cy) * G;
          for (var cx = a.x; cx <= b.x; cx++) {
            let cell = giCells[u32(row + cx)]; let end = cell.x + cell.y;
            for (var t = cell.x; t < end; t++) {
              let j = giIdx[t];
              let e = giPts[j]; let f = max(dot(e.n_obj.xyz, wn), 0.);
              if (f <= 0.) { continue; }
              let d = e.p_st.xyz - wp; let dd = dot(d, d) * invR2;
              if (dd > 9.5) { continue; }
              let w = exp(-dd) * f * f * f * f;
              if (w < 1e-4) { continue; }
              sum += w * giVals[j].rgb; ws += w;
            }
          }
        }
      }
    }
  } else {
    let NK = u32(gu.info.x);
    for (var j = 0u; j < NK; j++) {
      let e = giPts[j]; let f = max(dot(e.n_obj.xyz, wn), 0.);
      if (f <= 0.) { continue; }
      let d = e.p_st.xyz - wp; let dd = dot(d, d) * invR2;
      if (dd > 9.5) { continue; }
      let w = exp(-dd) * f * f * f * f;
      if (w < 1e-4) { continue; }
      sum += w * giVals[j].rgb; ws += w;
    }
  }
  pktGi[gid] = vec4f(sum / max(ws, 1e-6), 1.);
}
`;

export const SHADER_RESOLVE = (kind, withVrs = false) => COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rPkts: array<ProjPkt>;
@group(0) @binding(2) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> rTilePkts: array<u32>;
${kind === 'draw' ? '@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;\n@group(0) @binding(5) var shadowTex: texture_2d<f32>;\n@group(0) @binding(6) var<storage, read> rProjGi: array<vec4f>;\n@group(0) @binding(7) var<storage, read> rPktUv: array<PktUv>;\n@group(0) @binding(8) var atlasTex: texture_2d_array<f32>;\n@group(0) @binding(9) var atlasSmp: sampler;'
  : kind === 'shadow' ? '@group(0) @binding(4) var outShadow: texture_storage_2d<r32float, write>;'
  : '@group(0) @binding(4) var<storage, read_write> probeOut: array<vec4f>;'}

const BATCH = 64u;
var<workgroup> shPkts: array<ProjPkt, 64>;
${kind === 'draw' ? 'var<workgroup> shGi: array<vec4f, 64>;\nvar<workgroup> shAnyGlass: atomic<u32>;\nvar<workgroup> shGlassU: u32;' + (withVrs ? '\nvar<workgroup> shLeadCol: array<vec4f, 64>;\nvar<workgroup> shLeadPos: array<vec4f, 64>;\nvar<workgroup> shLeadNor: array<vec4f, 64>;\nvar<workgroup> shPktCnt: atomic<u32>;\nvar<workgroup> shPktSum: atomic<u32>;\nvar<workgroup> shPktSq: atomic<u32>;\nvar<workgroup> shTileSigma: f32;' : '') : ''}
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

fn fastSinCos(ph: f32) -> vec2f {
  let x = ph - round(ph * 0.15915494) * 6.2831853;
  let flip = abs(x) > 1.5707963;
  let t = select(x, select(3.14159265 - x, -3.14159265 - x, x < 0.), flip);
  let t2 = t * t;
  let s = t * (1. + t2 * (-0.16666657 + t2 * (0.0083330 - 0.0001981 * t2)));
  var c = 1. + t2 * (-0.4999999 + t2 * (0.0416666 - 0.0013888 * t2));
  if (flip) { c = -c; }
  return vec2f(s, c);
}

fn clipReject(q: vec3f, cA: vec4f, cB: vec4f, rad: f32) -> vec2f {
  let slack = .015 * rad;
  var pushed = 0.;
  let la = length(cA.xyz);
  if (la > .5) {
    let sd = (dot(cA.xyz, q) - cA.w) / la;
    let sa = select(slack, 0., la > 1.5);
    if (sd > sa) { return vec2f(1., 0.); }
    if (la <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  let lb = length(cB.xyz);
  if (lb > .5) {
    let sd = (dot(cB.xyz, q) - cB.w) / lb;
    let sb = select(slack, 0., lb > 1.5);
    if (sd > sb) { return vec2f(1., 0.); }
    if (lb <= 1.5 && sd > 0.) { pushed = 1.; }
  }
  return vec2f(0., pushed);
}

fn evalSumAt(
  p: vec3f, obj0: f32, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32,
  computeColor: bool
) -> EvalRes {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu;
  let K = uR.wave.x; let shScale = uR.wave.y; let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);
  let valid = obj0 > -.5;
  let fastK = uR.env.z > .5;
  ${kind === 'draw' ? 'let uvOn = uR.uvTex.x > .5;' : ''}

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shPkts[lid] = rPkts[vid];
        ${kind === 'draw' ? 'shGi[lid] = rProjGi[vid];' : ''}
      }
      workgroupBarrier();
    }
    if (valid) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        if (abs(pk.attr.w - obj0) > .5) { continue; }
        let q = p - pk.p_st.xyz;
        let st = pk.p_st.w;
        let sn = pk.n_sn.w;
        let d2 = dot(q, q);
        if (d2 > max(7.5 * st * st, 9.5 * sn * sn)) { continue; }
        let dn = dot(q, pk.n_sn.xyz);
        var a = 0.;
        if (fastK) {
          let u = (d2 - dn * dn) / (6.76 * st * st) + (dn * dn) / (9.0 * sn * sn);
          if (u >= 1.) { continue; }
          let qq = 1. - u;
          a = pk.attr.y * qq * qq * qq;
        } else {
          let it = .5 / (st * st); let inn = .5 / (sn * sn);
          let arg = -(d2 - dn * dn) * it - dn * dn * inn;
          if (arg < -11.5) { continue; }
          a = pk.attr.y * exp(arg);
        }
        if (a < 1e-5) { continue; }
        if (gateCos > -1. && dot(pk.n_sn.xyz, n0) < gateCos) { env += a; continue; }
        let w = select(a, a * min(exp(clamp(shScale * pk.attr.z * dn, -40., 40.)), 4000.), abs(pk.attr.z) > 1e-4);
        let ph = K * dn + pk.attr.x;
        if (fastK) {
          let sc = fastSinCos(ph);
          re += w * sc.y; im += w * sc.x;
        } else {
          re += w * cos(ph); im += w * sin(ph);
        }
        grown += w; env += a;
        nSum += w * pk.n_sn.xyz;
        if (computeColor) {
          cSum += w * pk.col_mat.rgb;
          ${kind === 'draw' ? 'gSum += w * shGi[k].rgb;\n          if (uvOn && w > bestW) { bestW = w; bestP = pk.p_st.xyz; bestSrc = pk.src_pad.x; }' : ''}
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalRes(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc);
}
${kind === 'draw' ? `
fn skyCol(d: vec3f) -> vec3f {
  return mix(vec3f(.04, .045, .06), vec3f(.35, .45, .65), smoothstep(-.3, .7, d.y));
}
fn shadowTap(uv: vec2f, d: f32, shRes: f32) -> f32 {
  let tc = clamp(vec2i(floor(uv * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
  return f32(textureLoad(shadowTex, tc, 0).x < d);
}
fn shadowHardAt(p: vec3f, facing: f32) -> f32 {
  if (uR.opt.w < .5) { return 0.; }
  let rel = p - uR.lightPos.xyz; let lz = dot(rel, uR.lightFwd.xyz);
  if (lz <= .1) { return 0.; }
  let ndcX = dot(rel, uR.lightRight.xyz) / (lz * uR.lightRight.w);
  let ndcY = dot(rel, uR.lightUp.xyz) / (lz * uR.lightUp.w);
  if (abs(ndcX) > .99 || abs(ndcY) > .99) { return 0.; }
  let uv = vec2f(ndcX * .5 + .5, .5 - ndcY * .5);
  let shRes = f32(textureDimensions(shadowTex).x); let invRes = 1. / shRes;
  let d = length(rel) - uR.lightPos.w * min(1. / max(facing, 1e-3), 1.5);
  let q = uv * shRes - .5; let f = fract(q); let b = (floor(q) + .5) * invRes;
  let a0 = shadowTap(b, d, shRes); let a1 = shadowTap(b + vec2f(invRes, 0.), d, shRes);
  let a2 = shadowTap(b + vec2f(0., invRes), d, shRes); let a3 = shadowTap(b + vec2f(invRes, invRes), d, shRes);
  return mix(mix(a0, a1, f.x), mix(a2, a3, f.x), f.y);
}
fn sampleShadow(p: vec3f, facing: f32, px: vec2f) -> f32 {
  if (uR.opt.w < .5) { return 0.; }
  let lamp = uR.lightFwd.w;
  if (lamp <= 0.) { return shadowHardAt(p, facing); }
  let rel = p - uR.lightPos.xyz; let lz = dot(rel, uR.lightFwd.xyz);
  if (lz <= .1) { return 0.; }
  let ndcX = dot(rel, uR.lightRight.xyz) / (lz * uR.lightRight.w);
  let ndcY = dot(rel, uR.lightUp.xyz) / (lz * uR.lightUp.w);
  if (abs(ndcX) > .99 || abs(ndcY) > .99) { return 0.; }
  let uv = vec2f(ndcX * .5 + .5, .5 - ndcY * .5);
  let shRes = f32(textureDimensions(shadowTex).x); let invRes = 1. / shRes;
  let far = length(rel); let d = far - uR.lightPos.w * min(1. / max(facing, 1e-3), 1.5);
  let turn = 6.28318 * fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715))));
  let search = lamp / (2. * uR.lightRight.w * far) * .6 + invRes;
  var sum = 0.; var cnt = 0.;
  for (var i = 0; i < 12; i++) {
    let a = turn + f32(i) * 2.39996;
    let q = uv + search * sqrt((f32(i) + .5) / 12.) * vec2f(cos(a), sin(a));
    let tc = clamp(vec2i(floor(q * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
    let b = textureLoad(shadowTex, tc, 0).x;
    if (b < d) { sum += b; cnt += 1.; }
  }
  if (cnt < .5) { return 0.; }
  let block = sum / cnt;
  let width = max(lamp * (far - block) / max(block, 1e-3) / (2. * uR.lightRight.w * far), invRes);
  if (cnt >= 11.5 && width <= 1.5 * invRes) { return 1.; }
  var sh = 0.;
  for (var i = 0; i < 16; i++) {
    let a = turn + f32(i) * 2.39996;
    sh += shadowTap(uv + width * sqrt((f32(i) + .5) / 16.) * vec2f(cos(a), sin(a)), d, shRes);
  }
  return sh / 16.;
}
struct Lit { d: vec3f, s: vec3f };
fn shadeSurface(p: vec3f, nIn: vec3f, baseCol: vec3f, giCol: vec3f, matId: f32, rd: vec3f, px: vec2f) -> Lit {
  var n = nIn; if (dot(n, rd) > 0.) { n = -n; }
  let L = normalize(uR.lightPos.xyz - p);
  let lit = 1. - sampleShadow(p, dot(n, L), px);
  let M = select(select(uR.mat0, uR.mat1, matId > .5), uR.mat2, matId > 1.5);
  let rough = clamp(M.x, .06, 1.); let metal = M.y; let glow = M.z;
  let V = -rd; let Hh = normalize(L + V);
  let nl = max(dot(n, L), 0.); let nv = max(dot(n, V), 1e-3); let nh = max(dot(n, Hh), 0.); let vh = max(dot(V, Hh), 0.);
  let a2 = rough * rough * rough * rough; let dd = nh * nh * (a2 - 1.) + 1.; let kk = rough * rough * .5;
  let F0 = mix(vec3f(.04), baseCol, metal);
  let spec = min(a2 / (3.14159 * dd * dd) / ((nl * (1. - kk) + kk) * (nv * (1. - kk) + kk) * 4. + 1e-4), 12.) * (F0 + (1. - F0) * pow(1. - vh, 5.));
  let mirror = skyCol(reflect(rd, n)) * (F0 + (max(vec3f(1. - rough), F0) - F0) * pow(1. - nv, 5.)) * (1. - .7 * rough);
  let around = select(vec3f(.16 + .14 * max(n.y, 0.)), giCol * uR.env.x, uR.env.x > 0.);
  return Lit(baseCol * (1. - metal) * (vec3f(lit * 1.15 * nl) + around) + baseCol * glow, lit * nl * spec + mirror);
}
fn addFog(colour: vec3f, ro: vec3f, rd: vec3f, tEnd: f32, drawn: bool, px: vec2f) -> vec3f {
  let fog = uR.env.y;
  if (fog <= 0.) { return colour; }
  let h = 1.5; let ia = (-h - ro) / rd; let ib = (h - ro) / rd;
  let lo = min(ia, ib); let hi = max(ia, ib);
  let tIn = max(max(lo.x, lo.y), max(lo.z, 0.));
  let tFar = min(min(hi.x, hi.y), hi.z);
  let tLim = select(tFar, min(tEnd, tFar), drawn);
  if (tLim <= tIn) { return colour; }
  let dt = (tLim - tIn) / 20.;
  let jit = fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715))));
  var clear = 1.; var glow = 0.;
  for (var i = 0; i < 20; i++) {
    let q = ro + rd * (tIn + (f32(i) + jit) * dt);
    let dens = fog * smoothstep(h, .55 * h, length(q));
    glow += clear * dens * dt * (.12 + 1. - shadowHardAt(q, 1.));
    clear *= exp(-dens * dt);
  }
  return colour * clear + vec3f(.42, .39, .34) * glow;
}${withVrs ? `
const VRS_ZERO_A: f32 = 127. / 255.;
fn vrsHash3(p: vec3i) -> f32 {
  var v = bitcast<u32>(p.x) * 374761393u + bitcast<u32>(p.y) * 668265263u + bitcast<u32>(p.z) * 2147483647u;
  v = (v ^ (v >> 13u)) * 1274126177u;
  v = v ^ (v >> 16u);
  return f32(v >> 8u) * (1. / 16777216.) * 2. - 1.;
}
fn vrsNoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * (3. - 2. * f);
  let nx00 = mix(vrsHash3(i), vrsHash3(i + vec3i(1, 0, 0)), u.x);
  let nx10 = mix(vrsHash3(i + vec3i(0, 1, 0)), vrsHash3(i + vec3i(1, 1, 0)), u.x);
  let nx01 = mix(vrsHash3(i + vec3i(0, 0, 1)), vrsHash3(i + vec3i(1, 0, 1)), u.x);
  let nx11 = mix(vrsHash3(i + vec3i(0, 1, 1)), vrsHash3(i + vec3i(1, 1, 1)), u.x);
  return clamp(mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 2.70, -2.5, 2.5);
}` : ''}` : ''}

@compute @workgroup_size(16, 16)
fn csMain(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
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
    ${kind === 'draw' ? 'atomicStore(&shAnyGlass, 0u);' + (withVrs ? '\n    atomicStore(&shPktCnt, 0u);\n    atomicStore(&shPktSum, 0u);\n    atomicStore(&shPktSq, 0u);' : '') : ''}
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  ${kind === 'draw' ? `
  if (uR.env.w > .5 && uR.env.w < 1.5) {
    if (inBounds) {
      let heat = clamp(f32(tCount) / 128., 0., 1.);
      let c = mix(vec3f(.03, .05, .12), mix(vec3f(.1, .7, .4), vec3f(1., .25, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }
  ${withVrs ? `let tileCtr = vec2f(wid.xy * 16u) + vec2f(8.);
  let tileEcc = length(tileCtr - uR.fov.xy) / max(uR.vrs.z, 1e-3);
  let b = select(1u, select(select(8u, 4u, tileEcc < 10.), 2u, tileEcc < 5.), uR.vrs.x > .5 && tileEcc >= 2.);
  let grid = 16u / b;
  let nLeaders = grid * grid;
  let isLeader = (b == 1u) || (lid < nLeaders);
  let workLocal = select(vec2u((lid % grid) * b + (b >> 1u), (lid / grid) * b + (b >> 1u)), lid2.xy, b == 1u);
  let workPx = select(min(wid.xy * 16u + workLocal, vec2u(W - 1u, H - 1u)), px, b == 1u);
  let workInBounds = select(isLeader, inBounds, b == 1u);
  let skipR2 = uR.vrs.w > 0. && tileEcc >= uR.vrs.w;` : `let workPx = px; let workInBounds = inBounds;
  let skipR2 = uR.vrs.w > 0. && (length(vec2f(wid.xy * 16u) + vec2f(8.) - uR.fov.xy) / max(uR.vrs.z, 1e-3)) >= uR.vrs.w;`}
  let bg = vec3f(.012, .012, .016);` : 'let workPx = px; let workInBounds = inBounds;'}
  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(workPx) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);

  if (tCount == 0u) {
    ${kind === 'draw' ? (withVrs ? `if (b == 1u) {
      if (inBounds) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
        let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
        textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(workPx));
        let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
        let rgb = clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
        shLeadCol[lid] = vec4f(rgb, 0.);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(shLeadCol[lIdx].rgb, select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }` : `if (inBounds) {
      let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
    }`)
    : kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
    : 'if (inBounds) { probeOut[px.y * W + px.x] = vec4f(0., 0., 0., -1.); }'}
    return;
  }

  let cachedInShared = tCount <= BATCH;
  var t0 = 1e9; var obj0 = -1.; var n0 = vec3f(0., 1., 0.); var mat0 = 0.;
  ${kind === 'draw' ? 'var tGl = 1e9; var objGl = -1.; var nGl = vec3f(0., 1., 0.); var matGl = 0.; var alphaGl = 1.;' : ''}
  let discMul = uR.wave.w;
  let visFace = ${kind === 'shadow' ? '.004' : 'max(.004, .35 * uR.test.y)'};
  let maxRefs = u32(uR.opt.y);

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (lid < cnt) {
      let slot = min(tStart + base + lid, maxRefs - 1u);
      let vid = rTilePkts[slot];
      shPkts[lid] = rPkts[vid];
      ${kind === 'draw' ? 'shGi[lid] = rProjGi[vid];' : ''}
    }
    workgroupBarrier();
    if (workInBounds) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        let dn = dot(rd, pk.n_sn.xyz);
        if (dn >= -visFace) { continue; }
        let discC = pk.p_st.xyz - pk.n_sn.xyz * (pk.attr.x / uR.wave.x);
        let t = dot(discC - ro, pk.n_sn.xyz) / dn;
        if (t <= uR.up_near.w) { continue; }
        ${kind === 'draw' ? 'let isGlass = shGi[k].w < .999;\n        if (isGlass && t >= tGl) { continue; }\n        if (!isGlass && t >= t0) { continue; }' : 'if (t >= t0) { continue; }'}
        let q = ro + rd * t;
        let dv = q - discC;
        let nearEdge = select(select(1., 1.4, pk.attr.z < -.5), 1.6, dot(pk.clipA.xyz, pk.clipA.xyz) > .5);
        let r = discMul * pk.p_st.w * nearEdge;
        if (dot(dv, dv) > r * r) { continue; }
        let cr = clipReject(q, pk.clipA, pk.clipB, r);
        if (cr.x > .5) { continue; }
        let tAdj = t + select(0., .06 * r, cr.y > .5);
        ${kind === 'draw' ? `if (isGlass) { if (tAdj < tGl) { tGl = tAdj; objGl = pk.attr.w; nGl = pk.n_sn.xyz; matGl = pk.col_mat.w; alphaGl = shGi[k].w; } }
        else { if (tAdj < t0) { t0 = tAdj; obj0 = pk.attr.w; n0 = pk.n_sn.xyz; mat0 = pk.col_mat.w; } }`
        : 'if (tAdj < t0) { t0 = tAdj; obj0 = pk.attr.w; n0 = pk.n_sn.xyz; mat0 = pk.col_mat.w; }'}
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  if (workInBounds && obj0 > -.5) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  ${kind === 'draw' ? 'if (workInBounds && objGl > -.5 && tGl < 50.) { atomicStore(&shAnyGlass, 1u); let tgb = bitcast<u32>(tGl); atomicMin(&shMinT, tgb); atomicMax(&shMaxT, tgb); }' : ''}
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    ${kind === 'draw' ? 'shGlassU = atomicLoad(&shAnyGlass);' : ''}
  }
  let anyOp = workgroupUniformLoad(&shHitU) > 0u;
  ${kind === 'draw' ? 'let anyGl = workgroupUniformLoad(&shGlassU) > 0u;' : 'let anyGl = false;'}
  if (!anyOp && !anyGl) {
    ${kind === 'draw' ? (withVrs ? `if (b == 1u) {
      if (inBounds) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
        let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
        textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(workPx));
        let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
        let rgb = clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
        shLeadCol[lid] = vec4f(rgb, 0.);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(shLeadCol[lIdx].rgb, select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }` : `if (inBounds) {
      let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
    }`)
    : kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
    : 'if (inBounds) { probeOut[px.y * W + px.x] = vec4f(0., 0., 0., -1.); }'}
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
      let pk = rPkts[vid];
      let rCut = sqrt(max(7.5 * pk.p_st.w * pk.p_st.w, 9.5 * pk.n_sn.w * pk.n_sn.w));
      let d = length(pk.p_st.xyz - ro);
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
          shPkts[lid] = rPkts[vid];
          ${kind === 'draw' ? 'shGi[lid] = rProjGi[vid];' : ''}
        }
        workgroupBarrier();
        effCached = true;
      }
    }
  }
  var colOut = ${kind === 'draw' ? 'bg' : 'vec3f(0.)'};
  var tHit = 50.; var drawn = false;
  ${kind === 'draw' && withVrs ? 'var pSurf = ro + rd * 50.; var nSurf = -rd;' : ''}

  // -------- OPAQUE LAYER (full resolution, even behind glass!)
  if (anyOp) {
    let s1 = evalSumAt(ro + rd * t0, obj0, n0, tStart, effCount, effCached, useSlab, lid, ${kind === 'draw' ? 'true' : 'false'});
    var t1 = t0; var ok1 = false; var conv = false;
    if (workInBounds && obj0 > -.5) {
      let A = s1.a; let B = s1.n;
      let norm = A.w / max(A.z, 1e-20);
      let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
      let n1 = normalize(B + vec3f(1e-12));
      ok1 = str1 >= .5 * uR.test.x && dot(rd, n1) <= -${kind === 'shadow' ? '.25' : '.5'} * uR.test.y;
      let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
      let lim = 3.14159 / K / max(-slope, .25);
      t1 = t0 - clamp((th1 / K) / slope, -lim, lim);
      conv = ok1 && ${kind === 'shadow'
        ? 'str1 >= uR.test.x && abs(th1) <= .35 && dot(rd, n1) <= -.05'
        : 'str1 >= uR.test.x * 1.25 && abs(th1) <= .14 && dot(rd, n1) <= -max(uR.test.y * 1.6, .12)'};
      if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
    let needR2 = ${kind === 'draw' ? '!skipR2 && ' : ''}workgroupUniformLoad(&shR2U) > 0u;
    var s2 = s1;
    if (needR2) {
      let obj1 = select(-1., obj0, ok1 && !conv);
      let s2n = evalSumAt(ro + rd * t1, obj1, n0, tStart, effCount, effCached, useSlab, lid, ${kind === 'draw' ? 'true' : 'false'});
      if (!conv) { s2 = s2n; }
    }
    if (workInBounds && ok1) {
      let A2 = s2.a; let B2 = s2.n;
      let norm2 = A2.w / max(A2.z, 1e-20);
      let len2 = length(A2.xy); let str2 = len2 * norm2; let th2 = atan2(A2.y, A2.x);
      let n2 = normalize(B2 + vec3f(1e-12));
      let convUse = ${kind === 'draw' ? 'conv || skipR2' : 'conv'};
      let ok = convUse || (str2 >= uR.test.x && abs(th2) <= uR.test.z && dot(rd, n2) <= -${kind === 'shadow' ? '.25 * ' : ''}uR.test.y);
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / K / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / K) / slope2, -lim2, lim2), t1, convUse);
      ${kind === 'shadow' || kind === 'probe' ? 'if (ok) { tHit = t; drawn = true; }'
      : `let cStr = smoothstep(.6 * uR.test.x, 1.2 * uR.test.x, str2);
      let cGrz = smoothstep(.45 * uR.test.y, 1.5 * uR.test.y, -dot(rd, n2));
      let cPh = select(1. - smoothstep(.65 * uR.test.z, 1.15 * uR.test.z, abs(th2)), 1., convUse);
      let cov = select(f32(ok), select(0., cStr * cGrz * cPh, dot(B2, B2) > 1e-12), uR.mat0.w > .5);
      if (cov > .01) {
        let pHit = ro + rd * t;
        var baseCol = s2.c / max(A2.z, 1e-20);
        if (uR.uvTex.x > .5 && s2.bestSrc != 0xffffffffu) {
          let uvr = rPktUv[s2.bestSrc];
          if (uvr.tx.x > -.5) {
            let qf = pHit - s2.bestP;
            let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
            let uv = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
            let distP = length(pHit - ro);
            let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.uvTex.y, 1.));
            let texel = textureSampleLevel(atlasTex, atlasSmp, uv, i32(uvr.tx.x + .5), lod);
            if (texel.a >= .4) { baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw; }
          }
        }
        let giCol = s2.g / max(A2.z, 1e-20);
        let lit = shadeSurface(pHit, n2, baseCol, giCol, mat0, rd, vec2f(workPx));
        colOut = mix(bg, lit.d + lit.s, cov); tHit = t; drawn = true;
        ${withVrs ? 'pSurf = pHit; nSurf = select(n2, -n2, dot(n2, rd) > 0.);' : ''}
      }`}
    }
  }
  ${kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(select(6e4, tHit, drawn), 0., 0., 0.)); } return;'
  : kind === 'probe' ? 'if (inBounds) { probeOut[px.y * W + px.x] = select(vec4f(t0, 0., 0., -1.), vec4f(ro + rd * tHit, 1.), drawn); } return;' : `
  // -------- FULL-RESOLUTION GLASS LAYER (only executes on tiles containing glass — ZERO checkerboard!)
  if (anyGl) {
    if (lid == 0u) { atomicStore(&shNeedR2, 0u); }
    workgroupBarrier();
    let hasGl = workInBounds && objGl > -.5 && tGl < tHit;
    let sg1 = evalSumAt(ro + rd * tGl, select(-1., objGl, hasGl), nGl, tStart, effCount, effCached, useSlab, lid, true);
    var tGl1 = tGl; var okG1 = false; var convG = false;
    if (hasGl) {
      let A = sg1.a; let B = sg1.n;
      let norm = A.w / max(A.z, 1e-20);
      let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
      let n1 = normalize(B + vec3f(1e-12));
      okG1 = str1 >= .5 * uR.test.x && dot(rd, n1) <= -.5 * uR.test.y;
      let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
      let lim = 3.14159 / K / max(-slope, .25);
      tGl1 = tGl - clamp((th1 / K) / slope, -lim, lim);
      convG = okG1 && str1 >= uR.test.x * 1.25 && abs(th1) <= .14 && dot(rd, n1) <= -max(uR.test.y * 1.6, .12);
      if (okG1 && !convG) { atomicStore(&shNeedR2, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
    let needGR2 = !skipR2 && workgroupUniformLoad(&shR2U) > 0u;
    var sg2 = sg1;
    if (needGR2) {
      let sg2n = evalSumAt(ro + rd * tGl1, select(-1., objGl, okG1 && !convG), nGl, tStart, effCount, effCached, useSlab, lid, true);
      if (!convG) { sg2 = sg2n; }
    }
    if (okG1) {
      let A2 = sg2.a; let B2 = sg2.n;
      let norm2 = A2.w / max(A2.z, 1e-20);
      let len2 = length(A2.xy); let str2 = len2 * norm2; let th2 = atan2(A2.y, A2.x);
      var gn = normalize(B2 + vec3f(1e-12));
      let convGUse = convG || skipR2;
      let ok = convGUse || (str2 >= uR.test.x && abs(th2) <= uR.test.z && dot(rd, gn) <= -uR.test.y);
      let cStr = smoothstep(.6 * uR.test.x, 1.2 * uR.test.x, str2);
      let cGrz = smoothstep(.45 * uR.test.y, 1.5 * uR.test.y, -dot(rd, gn));
      let cPh = select(1. - smoothstep(.65 * uR.test.z, 1.15 * uR.test.z, abs(th2)), 1., convGUse);
      let gCov = select(f32(ok), select(0., cStr * cGrz * cPh, dot(B2, B2) > 1e-12), uR.mat0.w > .5);
      if (gCov > .01) {
        let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
        let lim2 = 3.14159 / K / max(-slope2, .25);
        let tg = select(tGl1 - clamp((th2 / K) / slope2, -lim2, lim2), tGl1, convGUse);
        let gp = ro + rd * tg;
        let gBase = sg2.c / max(A2.z, 1e-20);
        let gGi = sg2.g / max(A2.z, 1e-20);
        let front = shadeSurface(gp, gn, gBase, gGi, matGl, rd, vec2f(workPx));
        if (dot(gn, rd) > 0.) { gn = -gn; }
        let fres = .04 + .96 * pow(1. - max(dot(gn, -rd), 0.), 5.);
        let glassCol = front.d * alphaGl + front.s + colOut * (1. - alphaGl) * (1. - fres) * mix(vec3f(1.), gBase, .45);
        colOut = mix(colOut, glassCol, gCov);
        tHit = min(tHit, tg); drawn = true;
        ${withVrs ? 'pSurf = gp; nSurf = gn;' : ''}
      }
    }
  }
  ${!withVrs ? `if (!inBounds) { return; }
  colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(px));
  let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
  let outRgb = pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255.;
  textureStore(outTex, vec2i(px), vec4f(clamp(outRgb, vec3f(0.), vec3f(1.)), 1.));` : `if (b == 1u) {
    if (inBounds) {
      colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      let outRgb = pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255.;
      textureStore(outTex, vec2i(px), vec4f(clamp(outRgb, vec3f(0.), vec3f(1.)), 1.));
    }
    return;
  }
  if (isLeader) {
    colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(workPx));
    let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
    let outRgb = clamp(pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    let lum = dot(outRgb, vec3f(.2126, .7152, .0722));
    shLeadCol[lid] = vec4f(outRgb, select(0., 1., drawn));
    shLeadPos[lid] = vec4f(pSurf, tHit);
    shLeadNor[lid] = vec4f(nSurf, lum);
  }
  workgroupBarrier();
  if (uR.vrs.y > 1.5) {
    let tileMinPx = vec2f(wid.xy * 16u);
    for (var off = lid; off < effCount; off += 256u) {
      var pPos: vec3f; var pwn: vec3f; var pcol: vec3f;
      if (effCached) {
        let pk = shPkts[off]; pPos = pk.p_st.xyz; pwn = pk.n_sn.xyz; pcol = pk.col_mat.rgb;
      } else if (useSlab) {
        let pk = rPkts[shSlabVid[off]]; pPos = pk.p_st.xyz; pwn = pk.n_sn.xyz; pcol = pk.col_mat.rgb;
      } else {
        let pk = rPkts[rTilePkts[min(tStart + off, maxRefs - 1u)]]; pPos = pk.p_st.xyz; pwn = pk.n_sn.xyz; pcol = pk.col_mat.rgb;
      }
      let relP = pPos - ro;
      let czP = dot(relP, uR.fwd_far.xyz);
      if (czP > uR.up_near.w) {
        let locX = (dot(relP, uR.right_tanY.xyz) / (czP * uR.pos_tanX.w) * .5 + .5) * uR.view.x - tileMinPx.x;
        let locY = (.5 - dot(relP, uR.up_near.xyz) / (czP * uR.right_tanY.w) * .5) * uR.view.y - tileMinPx.y;
        if (locX >= 0. && locX < 16. && locY >= 0. && locY < 16.) {
          let pIdx = (u32(locY) / b) * grid + (u32(locX) / b);
          let lc = shLeadCol[pIdx];
          let lp = shLeadPos[pIdx];
          let ln = shLeadNor[pIdx].xyz;
          if (lc.w > .5 && dot(pwn, ln) > .35 && abs(length(relP) - lp.w) < max(.2, .08 * lp.w)) {
            let lAlb = clamp(dot(pcol, vec3f(.2126, .7152, .0722)), 0., 1.);
            atomicAdd(&shPktCnt, 1u);
            atomicAdd(&shPktSum, u32(lAlb * 1024. + .5));
            atomicAdd(&shPktSq, u32(lAlb * lAlb * 1024. + .5));
          }
        }
      }
    }
    workgroupBarrier();
    if (lid == 0u) {
      var lSum = 0.; var lCnt = 0.;
      for (var i = 0u; i < nLeaders; i++) {
        if (shLeadCol[i].w > .5) { lSum += shLeadNor[i].w; lCnt += 1.; }
      }
      var sSum = 0.; var sSq = 0.; var sCnt = 0.;
      for (var cy = 0u; cy + 1u < grid; cy++) {
        for (var cx = 0u; cx + 1u < grid; cx++) {
          let i00 = cy * grid + cx; let i10 = i00 + 1u; let i01 = i00 + grid; let i11 = i01 + 1u;
          if (shLeadCol[i00].w > .5 && shLeadCol[i10].w > .5 && shLeadCol[i01].w > .5 && shLeadCol[i11].w > .5) {
            let la = shLeadNor[i00].w; let lb = shLeadNor[i10].w; let lc = shLeadNor[i01].w; let ld = shLeadNor[i11].w;
            sSum += (la + lb + lc + ld) * .25;
            sSq += (4. * (la*la + lb*lb + lc*lc + ld*ld) + 4. * (la*lb + la*lc + lb*ld + lc*ld) + 2. * (la*ld + lb*lc)) * (1. / 36.);
            sCnt += 1.;
          }
        }
      }
      let mLead = select(0., lSum / lCnt, lCnt > .5);
      var varSmooth = 0.;
      if (sCnt > .5) { let ms = sSum / sCnt; varSmooth = max(0., sSq / sCnt - ms * ms); }
      let pCnt = f32(atomicLoad(&shPktCnt));
      var varPktSrgb = 0.;
      if (pCnt > 2.5 && mLead > .01) {
        let mAlb = f32(atomicLoad(&shPktSum)) / (1024. * pCnt);
        let sqAlb = f32(atomicLoad(&shPktSq)) / (1024. * pCnt);
        let vAlb = max(0., sqAlb - mAlb * mAlb);
        let stdSrgb = (mLead / 2.2) * sqrt(vAlb) / max(mAlb, .08);
        varPktSrgb = stdSrgb * stdSrgb;
      }
      shTileSigma = min(sqrt(max(0., varPktSrgb - varSmooth)), .18);
    }
    workgroupBarrier();
  }
  if (!inBounds) { return; }
  let lIdx = (lid2.y / b) * grid + (lid2.x / b);
  let leadC = shLeadCol[lIdx];
  var outA = 1.;
  if (uR.vrs.y > 1.5) {
    var dNoise = 0.;
    let sigma = shTileSigma;
    if (sigma > 1e-4 && leadC.w > .5) {
      let pUv = (vec2f(px) + .5) / uR.view.xy;
      let pNdc = vec2f(pUv.x * 2. - 1., 1. - pUv.y * 2.);
      let pRd = normalize(uR.fwd_far.xyz + pNdc.x * uR.pos_tanX.w * uR.right_tanY.xyz + pNdc.y * uR.right_tanY.w * uR.up_near.xyz);
      let lPos = shLeadPos[lIdx];
      let lNor = shLeadNor[lIdx].xyz;
      let denom = dot(pRd, lNor);
      let tPlane = select(lPos.w, clamp(dot(lPos.xyz - ro, lNor) / denom, lPos.w * .5, lPos.w * 1.5), abs(denom) > .08);
      let pPix = ro + pRd * tPlane;
      let pxW = tPlane * (2. * uR.right_tanY.w / uR.view.y);
      let cellW = max(pxW * .5 * f32(b), 1e-4);
      let lv = log2(cellW);
      let lv0 = floor(lv);
      let fLv = lv - lv0;
      let s0 = exp2(-lv0);
      let n0 = vrsNoise3(pPix * s0);
      let n1 = vrsNoise3(pPix * (s0 * .5));
      let w0 = 1. - fLv; let w1 = fLv;
      let nVal = (w0 * n0 + w1 * n1) / sqrt(w0 * w0 + w1 * w1);
      dNoise = clamp(sigma * nVal, -.49, .49);
    }
    outA = clamp(VRS_ZERO_A + dNoise, 0., 1.);
  }
  textureStore(outTex, vec2i(px), vec4f(leadC.rgb, outA));`}`}
}
`;

export const SHADER_BLIT = COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> uB: CamU;
const VRS_ZERO_A: f32 = 127. / 255.;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let ip = vec2i(p.xy);
  let cur = textureLoad(src, ip, 0);
  if (uB.vrs.x < .5 || uB.vrs.y < .5) { return vec4f(cur.rgb, 1.); }
  let tileCtr = floor(p.xy / 16.) * 16. + vec2f(8.);
  let ecc = length(tileCtr - uB.fov.xy) / max(uB.vrs.z, 1e-3);
  if (ecc < 2.) { return vec4f(cur.rgb, 1.); }
  let b = select(select(8., 4., ecc < 10.), 2., ecc < 5.);
  let dims = vec2i(textureDimensions(src)) - vec2i(1);
  let halfB = .5 * b;
  let f = (p.xy - vec2f(halfB + .5)) / b;
  let i0 = floor(f);
  let t = f - i0;
  let x0 = clamp(i32(i0.x * b + halfB), 0, dims.x);
  let x1 = clamp(i32((i0.x + 1.) * b + halfB), 0, dims.x);
  let y0 = clamp(i32(i0.y * b + halfB), 0, dims.y);
  let y1 = clamp(i32((i0.y + 1.) * b + halfB), 0, dims.y);
  let c00 = textureLoad(src, vec2i(x0, y0), 0).rgb;
  let c10 = textureLoad(src, vec2i(x1, y0), 0).rgb;
  let c01 = textureLoad(src, vec2i(x0, y1), 0).rgb;
  let c11 = textureLoad(src, vec2i(x1, y1), 0).rgb;
  var rgb = mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
  if (uB.vrs.y > 1.5) { rgb = clamp(rgb + vec3f(cur.a - VRS_ZERO_A), vec3f(0.), vec3f(1.)); }
  return vec4f(rgb, 1.);
}
`;

// shader-f16 split SoA tile resolve (48-byte ProjEval16 + 24-byte ProjClip16 only in Round 0, BATCH=64 in 4.5 KB workgroup memory).
// Keeps world pos (xyz) and phase (w) in f32; runs inner-loop envelope distance & dot products natively in f16 with zero divisions.
export const SHADER_RESOLVE_F16 = (kind, withVrs = false) => 'enable f16;\n' + COMMON_STRUCTS + /* wgsl */`
struct ProjEval16 {
  p_ph: vec4f,         // 16B: xyz = wp (f32), w = phase (f32)
  n_rc2: vec4<f16>,    //  8B: xyz = wn (f16), w = rCut2 (f16)
  inv_a_s: vec4<f16>,  //  8B: x = invSt, y = invSn, z = amp, w = sharp
  col_m: vec4<f16>,    //  8B: rgb = tinted albedo, w = matId
  gi_obj: vec4<f16>,   //  8B: rgb = gathered GI, w = objId
};
struct ProjClip16 {
  clipA: vec4<f16>,
  clipB: vec4<f16>,
  st_al: vec2<f16>,    // x = st, y = glassAlpha
  srcIdx: u32,         // canonical packet idx
};
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rPkts: array<ProjEval16>;
@group(0) @binding(2) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> rTilePkts: array<u32>;
${kind === 'draw' ? '@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;\n@group(0) @binding(5) var shadowTex: texture_2d<f32>;\n@group(0) @binding(6) var<storage, read> rClips: array<ProjClip16>;\n@group(0) @binding(7) var<storage, read> rPktUv: array<PktUv>;\n@group(0) @binding(8) var atlasTex: texture_2d_array<f32>;\n@group(0) @binding(9) var atlasSmp: sampler;'
  : kind === 'shadow' ? '@group(0) @binding(4) var outShadow: texture_storage_2d<r32float, write>;\n@group(0) @binding(6) var<storage, read> rClips: array<ProjClip16>;'
  : '@group(0) @binding(4) var<storage, read_write> probeOut: array<vec4f>;\n@group(0) @binding(6) var<storage, read> rClips: array<ProjClip16>;'}

const BATCH = 64u;
var<workgroup> shPkts: array<ProjEval16, 64>;
var<workgroup> shClips: array<ProjClip16, 64>;
${kind === 'draw' ? 'var<workgroup> shSrc: array<u32, 64>;\nvar<workgroup> shAnyGlass: atomic<u32>;\nvar<workgroup> shGlassU: u32;' + (withVrs ? '\nvar<workgroup> shLeadCol: array<vec4<f16>, 64>;\nvar<workgroup> shLeadPos: array<vec4f, 64>;\nvar<workgroup> shLeadNor: array<vec4<f16>, 64>;\nvar<workgroup> shPktCnt: atomic<u32>;\nvar<workgroup> shPktSum: atomic<u32>;\nvar<workgroup> shPktSq: atomic<u32>;\nvar<workgroup> shTileSigma: f32;' : '') : ''}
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

fn fastSinCos(ph: f32) -> vec2f {
  let x = ph - round(ph * 0.15915494) * 6.2831853;
  let flip = abs(x) > 1.5707963;
  let t = select(x, select(3.14159265 - x, -3.14159265 - x, x < 0.), flip);
  let t2 = t * t;
  let s = t * (1. + t2 * (-0.16666657 + t2 * (0.0083330 - 0.0001981 * t2)));
  var c = 1. + t2 * (-0.4999999 + t2 * (0.0416666 - 0.0013888 * t2));
  if (flip) { c = -c; }
  return vec2f(s, c);
}

fn clipReject16(dq: vec3<f16>, cA: vec4<f16>, cB: vec4<f16>, rad: f16) -> vec2f {
  let slack = 0.015h * rad;
  var pushed = 0.;
  let la = length(cA.xyz);
  if (la > 0.5h) {
    let sd = (dot(cA.xyz, dq) + cA.w) / la;
    let sa = select(slack, 0.h, la > 1.5h);
    if (sd > sa) { return vec2f(1., 0.); }
    if (la <= 1.5h && sd > 0.h) { pushed = 1.; }
  }
  let lb = length(cB.xyz);
  if (lb > 0.5h) {
    let sd = (dot(cB.xyz, dq) + cB.w) / lb;
    let sb = select(slack, 0.h, lb > 1.5h);
    if (sd > sb) { return vec2f(1., 0.); }
    if (lb <= 1.5h && sd > 0.h) { pushed = 1.; }
  }
  return vec2f(0., pushed);
}

fn evalSumAt(
  p: vec3f, obj0: f32, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32,
  computeColor: bool
) -> EvalRes {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var gSum = vec3f(0.);
  var bestW = -1.; var bestP = vec3f(0.); var bestSrc = 0xffffffffu;
  let K = uR.wave.x; let shScale = f16(uR.wave.y); let gateCos = f16(uR.opt.z);
  let maxRefs = u32(uR.opt.y);
  let valid = obj0 > -.5;
  let obj0h = f16(obj0);
  let n0h = vec3<f16>(n0);
  let fastK = uR.env.z > .5;
  ${kind === 'draw' ? 'let uvOn = uR.uvTex.x > .5;' : ''}

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shPkts[lid] = rPkts[vid];
        ${kind === 'draw' ? 'if (uvOn) { shSrc[lid] = rClips[vid].srcIdx; }' : ''}
      }
      workgroupBarrier();
    }
    if (valid) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        if (abs(pk.gi_obj.w - obj0h) > 0.5h) { continue; }
        let qf = p - pk.p_ph.xyz;
        let q = vec3<f16>(qf);
        let d2 = dot(q, q);
        if (d2 > pk.n_rc2.w) { continue; }
        let wn = pk.n_rc2.xyz;
        let dn = dot(q, wn);
        let invSt = pk.inv_a_s.x;
        let invSn = pk.inv_a_s.y;
        let dnS = dn * invSn;
        let dt2 = max(d2 - dn * dn, 0.h);
        let tS2 = (dt2 * invSt) * invSt;
        var a = 0.;
        if (fastK) {
          let u = tS2 * 0.147929h + (dnS * dnS) * 0.111111h;
          if (u >= 1.h) { continue; }
          let qq = 1.h - u;
          a = f32(pk.inv_a_s.z * qq * qq * qq);
        } else {
          let arg = -0.5h * (tS2 + dnS * dnS);
          if (arg < -11.5h) { continue; }
          a = f32(pk.inv_a_s.z) * exp(f32(arg));
        }
        if (a < 1e-5) { continue; }
        if (gateCos > -1.h && dot(wn, n0h) < gateCos) { env += a; continue; }
        let sh = pk.inv_a_s.w;
        let w = select(a, a * min(exp(clamp(f32(shScale * sh * dn), -40., 40.)), 4000.), abs(sh) > 1e-4h);
        let ph = K * dot(qf, vec3f(wn)) + pk.p_ph.w;
        if (fastK) {
          let sc = fastSinCos(ph);
          re += w * sc.y; im += w * sc.x;
        } else {
          re += w * cos(ph); im += w * sin(ph);
        }
        grown += w; env += a;
        nSum += w * vec3f(wn);
        if (computeColor) {
          cSum += w * vec3f(pk.col_m.xyz);
          ${kind === 'draw' ? 'gSum += w * vec3f(pk.gi_obj.xyz);\n          if (uvOn && w > bestW) { bestW = w; bestP = pk.p_ph.xyz; bestSrc = shSrc[k]; }' : ''}
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalRes(vec4f(re, im, grown, env), nSum, cSum, gSum, bestP, bestSrc);
}
${kind === 'draw' ? `
fn skyCol(d: vec3f) -> vec3f {
  return mix(vec3f(.04, .045, .06), vec3f(.35, .45, .65), smoothstep(-.3, .7, d.y));
}
fn shadowTap(uv: vec2f, d: f32, shRes: f32) -> f32 {
  let tc = clamp(vec2i(floor(uv * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
  return f32(textureLoad(shadowTex, tc, 0).x < d);
}
fn shadowHardAt(p: vec3f, facing: f32) -> f32 {
  if (uR.opt.w < .5) { return 0.; }
  let rel = p - uR.lightPos.xyz; let lz = dot(rel, uR.lightFwd.xyz);
  if (lz <= .1) { return 0.; }
  let ndcX = dot(rel, uR.lightRight.xyz) / (lz * uR.lightRight.w);
  let ndcY = dot(rel, uR.lightUp.xyz) / (lz * uR.lightUp.w);
  if (abs(ndcX) > .99 || abs(ndcY) > .99) { return 0.; }
  let uv = vec2f(ndcX * .5 + .5, .5 - ndcY * .5);
  let shRes = f32(textureDimensions(shadowTex).x); let invRes = 1. / shRes;
  let d = length(rel) - uR.lightPos.w * min(1. / max(facing, 1e-3), 1.5);
  let q = uv * shRes - .5; let f = fract(q); let b = (floor(q) + .5) * invRes;
  let a0 = shadowTap(b, d, shRes); let a1 = shadowTap(b + vec2f(invRes, 0.), d, shRes);
  let a2 = shadowTap(b + vec2f(0., invRes), d, shRes); let a3 = shadowTap(b + vec2f(invRes, invRes), d, shRes);
  return mix(mix(a0, a1, f.x), mix(a2, a3, f.x), f.y);
}
fn sampleShadow(p: vec3f, facing: f32, px: vec2f) -> f32 {
  if (uR.opt.w < .5) { return 0.; }
  let lamp = uR.lightFwd.w;
  if (lamp <= 0.) { return shadowHardAt(p, facing); }
  let rel = p - uR.lightPos.xyz; let lz = dot(rel, uR.lightFwd.xyz);
  if (lz <= .1) { return 0.; }
  let ndcX = dot(rel, uR.lightRight.xyz) / (lz * uR.lightRight.w);
  let ndcY = dot(rel, uR.lightUp.xyz) / (lz * uR.lightUp.w);
  if (abs(ndcX) > .99 || abs(ndcY) > .99) { return 0.; }
  let uv = vec2f(ndcX * .5 + .5, .5 - ndcY * .5);
  let shRes = f32(textureDimensions(shadowTex).x); let invRes = 1. / shRes;
  let far = length(rel); let d = far - uR.lightPos.w * min(1. / max(facing, 1e-3), 1.5);
  let turn = 6.28318 * fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715))));
  let search = lamp / (2. * uR.lightRight.w * far) * .6 + invRes;
  var sum = 0.; var cnt = 0.;
  for (var i = 0; i < 12; i++) {
    let a = turn + f32(i) * 2.39996;
    let q = uv + search * sqrt((f32(i) + .5) / 12.) * vec2f(cos(a), sin(a));
    let tc = clamp(vec2i(floor(q * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
    let b = textureLoad(shadowTex, tc, 0).x;
    if (b < d) { sum += b; cnt += 1.; }
  }
  if (cnt < .5) { return 0.; }
  let block = sum / cnt;
  let width = max(lamp * (far - block) / max(block, 1e-3) / (2. * uR.lightRight.w * far), invRes);
  if (cnt >= 11.5 && width <= 1.5 * invRes) { return 1.; }
  var sh = 0.;
  for (var i = 0; i < 16; i++) {
    let a = turn + f32(i) * 2.39996;
    sh += shadowTap(uv + width * sqrt((f32(i) + .5) / 16.) * vec2f(cos(a), sin(a)), d, shRes);
  }
  return sh / 16.;
}
struct Lit { d: vec3f, s: vec3f };
fn shadeSurface(p: vec3f, nIn: vec3f, baseCol: vec3f, giCol: vec3f, matId: f32, rd: vec3f, px: vec2f) -> Lit {
  var n = nIn; if (dot(n, rd) > 0.) { n = -n; }
  let L = normalize(uR.lightPos.xyz - p);
  let lit = 1. - sampleShadow(p, dot(n, L), px);
  let M = select(select(uR.mat0, uR.mat1, matId > .5), uR.mat2, matId > 1.5);
  let rough = clamp(M.x, .06, 1.); let metal = M.y; let glow = M.z;
  let V = -rd; let Hh = normalize(L + V);
  let nl = max(dot(n, L), 0.); let nv = max(dot(n, V), 1e-3); let nh = max(dot(n, Hh), 0.); let vh = max(dot(V, Hh), 0.);
  let a2 = rough * rough * rough * rough; let dd = nh * nh * (a2 - 1.) + 1.; let kk = rough * rough * .5;
  let F0 = mix(vec3f(.04), baseCol, metal);
  let spec = min(a2 / (3.14159 * dd * dd) / ((nl * (1. - kk) + kk) * (nv * (1. - kk) + kk) * 4. + 1e-4), 12.) * (F0 + (1. - F0) * pow(1. - vh, 5.));
  let mirror = skyCol(reflect(rd, n)) * (F0 + (max(vec3f(1. - rough), F0) - F0) * pow(1. - nv, 5.)) * (1. - .7 * rough);
  let around = select(vec3f(.16 + .14 * max(n.y, 0.)), giCol * uR.env.x, uR.env.x > 0.);
  return Lit(baseCol * (1. - metal) * (vec3f(lit * 1.15 * nl) + around) + baseCol * glow, lit * nl * spec + mirror);
}
fn addFog(colour: vec3f, ro: vec3f, rd: vec3f, tEnd: f32, drawn: bool, px: vec2f) -> vec3f {
  let fog = uR.env.y;
  if (fog <= 0.) { return colour; }
  let h = 1.5; let ia = (-h - ro) / rd; let ib = (h - ro) / rd;
  let lo = min(ia, ib); let hi = max(ia, ib);
  let tIn = max(max(lo.x, lo.y), max(lo.z, 0.));
  let tFar = min(min(hi.x, hi.y), hi.z);
  let tLim = select(tFar, min(tEnd, tFar), drawn);
  if (tLim <= tIn) { return colour; }
  let dt = (tLim - tIn) / 20.;
  let jit = fract(52.9829189 * fract(dot(px, vec2f(.06711056, .00583715))));
  var clear = 1.; var glow = 0.;
  for (var i = 0; i < 20; i++) {
    let q = ro + rd * (tIn + (f32(i) + jit) * dt);
    let dens = fog * smoothstep(h, .55 * h, length(q));
    glow += clear * dens * dt * (.12 + 1. - shadowHardAt(q, 1.));
    clear *= exp(-dens * dt);
  }
  return colour * clear + vec3f(.42, .39, .34) * glow;
}${withVrs ? `
const VRS_ZERO_A: f32 = 127. / 255.;
fn vrsHash3(p: vec3i) -> f32 {
  var v = bitcast<u32>(p.x) * 374761393u + bitcast<u32>(p.y) * 668265263u + bitcast<u32>(p.z) * 2147483647u;
  v = (v ^ (v >> 13u)) * 1274126177u;
  v = v ^ (v >> 16u);
  return f32(v >> 8u) * (1. / 16777216.) * 2. - 1.;
}
fn vrsNoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * (3. - 2. * f);
  let nx00 = mix(vrsHash3(i), vrsHash3(i + vec3i(1, 0, 0)), u.x);
  let nx10 = mix(vrsHash3(i + vec3i(0, 1, 0)), vrsHash3(i + vec3i(1, 1, 0)), u.x);
  let nx01 = mix(vrsHash3(i + vec3i(0, 0, 1)), vrsHash3(i + vec3i(1, 0, 1)), u.x);
  let nx11 = mix(vrsHash3(i + vec3i(0, 1, 1)), vrsHash3(i + vec3i(1, 1, 1)), u.x);
  return clamp(mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 2.70, -2.5, 2.5);
}` : ''}` : ''}

@compute @workgroup_size(16, 16)
fn csMain(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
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
    ${kind === 'draw' ? 'atomicStore(&shAnyGlass, 0u);' + (withVrs ? '\n    atomicStore(&shPktCnt, 0u);\n    atomicStore(&shPktSum, 0u);\n    atomicStore(&shPktSq, 0u);' : '') : ''}
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  ${kind === 'draw' ? `
  if (uR.env.w > .5 && uR.env.w < 1.5) {
    if (inBounds) {
      let heat = clamp(f32(tCount) / 128., 0., 1.);
      let c = mix(vec3f(.03, .05, .12), mix(vec3f(.1, .7, .4), vec3f(1., .25, .1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }
  ${withVrs ? `let tileCtr = vec2f(wid.xy * 16u) + vec2f(8.);
  let tileEcc = length(tileCtr - uR.fov.xy) / max(uR.vrs.z, 1e-3);
  let b = select(1u, select(select(8u, 4u, tileEcc < 10.), 2u, tileEcc < 5.), uR.vrs.x > .5 && tileEcc >= 2.);
  let grid = 16u / b;
  let nLeaders = grid * grid;
  let isLeader = (b == 1u) || (lid < nLeaders);
  let workLocal = select(vec2u((lid % grid) * b + (b >> 1u), (lid / grid) * b + (b >> 1u)), lid2.xy, b == 1u);
  let workPx = select(min(wid.xy * 16u + workLocal, vec2u(W - 1u, H - 1u)), px, b == 1u);
  let workInBounds = select(isLeader, inBounds, b == 1u);
  let skipR2 = uR.vrs.w > 0. && tileEcc >= uR.vrs.w;` : `let workPx = px; let workInBounds = inBounds;
  let skipR2 = uR.vrs.w > 0. && (length(vec2f(wid.xy * 16u) + vec2f(8.) - uR.fov.xy) / max(uR.vrs.z, 1e-3)) >= uR.vrs.w;`}
  let bg = vec3f(.012, .012, .016);` : 'let workPx = px; let workInBounds = inBounds;'}
  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(workPx) + .5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);

  if (tCount == 0u) {
    ${kind === 'draw' ? (withVrs ? `if (b == 1u) {
      if (inBounds) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
        let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
        textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(workPx));
        let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
        let rgb = clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
        shLeadCol[lid] = vec4<f16>(vec3<f16>(rgb), 0.h);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(vec3f(shLeadCol[lIdx].rgb), select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }` : `if (inBounds) {
      let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
    }`)
    : kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
    : 'if (inBounds) { probeOut[px.y * W + px.x] = vec4f(0., 0., 0., -1.); }'}
    return;
  }

  let cachedInShared = tCount <= BATCH;
  var t0 = 1e9; var obj0 = -1.; var n0 = vec3f(0., 1., 0.); var mat0 = 0.;
  ${kind === 'draw' ? 'var tGl = 1e9; var objGl = -1.; var nGl = vec3f(0., 1., 0.); var matGl = 0.; var alphaGl = 1.;' : ''}
  let discMul = uR.wave.w;
  let visFace = ${kind === 'shadow' ? '.004' : 'max(.004, .35 * uR.test.y)'};
  let maxRefs = u32(uR.opt.y);

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (lid < cnt) {
      let slot = min(tStart + base + lid, maxRefs - 1u);
      let vid = rTilePkts[slot];
      shPkts[lid] = rPkts[vid];
      let clL = rClips[vid];
      shClips[lid] = clL;
      ${kind === 'draw' ? 'if (uR.uvTex.x > .5) { shSrc[lid] = clL.srcIdx; }' : ''}
    }
    workgroupBarrier();
    if (workInBounds) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        let wn = vec3f(pk.n_rc2.xyz);
        let dn = dot(rd, wn);
        if (dn >= -visFace) { continue; }
        let discC = pk.p_ph.xyz - wn * (pk.p_ph.w / uR.wave.x);
        let t = dot(discC - ro, wn) / dn;
        if (t <= uR.up_near.w) { continue; }
        let cl = shClips[k];
        ${kind === 'draw' ? 'let gAlpha = f32(cl.st_al.y); let isGlass = gAlpha < .999;\n        if (isGlass && t >= tGl) { continue; }\n        if (!isGlass && t >= t0) { continue; }' : 'if (t >= t0) { continue; }'}
        let q = ro + rd * t;
        let dv = q - discC;
        let sh = f32(pk.inv_a_s.w);
        let aLen2 = dot(cl.clipA.xyz, cl.clipA.xyz);
        let nearEdge = select(select(1., 1.4, sh < -.5), 1.6, aLen2 > 0.5h);
        let r = discMul * f32(cl.st_al.x) * nearEdge;
        if (dot(dv, dv) > r * r) { continue; }
        let cr = clipReject16(vec3<f16>(q - pk.p_ph.xyz), cl.clipA, cl.clipB, f16(r));
        if (cr.x > .5) { continue; }
        let tAdj = t + select(0., .06 * r, cr.y > .5);
        ${kind === 'draw' ? `if (isGlass) { if (tAdj < tGl) { tGl = tAdj; objGl = f32(pk.gi_obj.w); nGl = wn; matGl = f32(pk.col_m.w); alphaGl = gAlpha; } }
        else { if (tAdj < t0) { t0 = tAdj; obj0 = f32(pk.gi_obj.w); n0 = wn; mat0 = f32(pk.col_m.w); } }`
        : 'if (tAdj < t0) { t0 = tAdj; obj0 = f32(pk.gi_obj.w); n0 = wn; mat0 = f32(pk.col_m.w); }'}
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  if (workInBounds && obj0 > -.5) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  ${kind === 'draw' ? 'if (workInBounds && objGl > -.5 && tGl < 50.) { atomicStore(&shAnyGlass, 1u); let tgb = bitcast<u32>(tGl); atomicMin(&shMinT, tgb); atomicMax(&shMaxT, tgb); }' : ''}
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    ${kind === 'draw' ? 'shGlassU = atomicLoad(&shAnyGlass);' : ''}
  }
  let anyOp = workgroupUniformLoad(&shHitU) > 0u;
  ${kind === 'draw' ? 'let anyGl = workgroupUniformLoad(&shGlassU) > 0u;' : 'let anyGl = false;'}
  if (!anyOp && !anyGl) {
    ${kind === 'draw' ? (withVrs ? `if (b == 1u) {
      if (inBounds) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
        let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
        textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = addFog(bg, ro, rd, 50., false, vec2f(workPx));
        let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
        let rgb = clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
        shLeadCol[lid] = vec4<f16>(vec3<f16>(rgb), 0.h);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(vec3f(shLeadCol[lIdx].rgb), select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }` : `if (inBounds) {
      let c0 = addFog(bg, ro, rd, 50., false, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      textureStore(outTex, vec2i(px), vec4f(clamp(pow(1. - exp(-max(c0, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.)), 1.));
    }`)
    : kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
    : 'if (inBounds) { probeOut[px.y * W + px.x] = vec4f(0., 0., 0., -1.); }'}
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
      let pk = rPkts[vid];
      let rCut = sqrt(max(f32(pk.n_rc2.w), 0.));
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
          shPkts[lid] = rPkts[vid];
          ${kind === 'draw' ? 'if (uR.uvTex.x > .5) { shSrc[lid] = rClips[vid].srcIdx; }' : ''}
        }
        workgroupBarrier();
        effCached = true;
      }
    }
  }
  var colOut = ${kind === 'draw' ? 'bg' : 'vec3f(0.)'};
  var tHit = 50.; var drawn = false;
  ${kind === 'draw' && withVrs ? 'var pSurf = ro + rd * 50.; var nSurf = -rd;' : ''}

  if (anyOp) {
    let s1 = evalSumAt(ro + rd * t0, obj0, n0, tStart, effCount, effCached, useSlab, lid, ${kind === 'draw' ? 'true' : 'false'});
    var t1 = t0; var ok1 = false; var conv = false;
    if (workInBounds && obj0 > -.5) {
      let A = s1.a; let B = s1.n;
      let norm = A.w / max(A.z, 1e-20);
      let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
      let n1 = normalize(B + vec3f(1e-12));
      ok1 = str1 >= .5 * uR.test.x && dot(rd, n1) <= -${kind === 'shadow' ? '.25' : '.5'} * uR.test.y;
      let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
      let lim = 3.14159 / K / max(-slope, .25);
      t1 = t0 - clamp((th1 / K) / slope, -lim, lim);
      conv = ok1 && ${kind === 'shadow'
        ? 'str1 >= uR.test.x && abs(th1) <= .35 && dot(rd, n1) <= -.05'
        : 'str1 >= uR.test.x * 1.25 && abs(th1) <= .14 && dot(rd, n1) <= -max(uR.test.y * 1.6, .12)'};
      if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
    let needR2 = ${kind === 'draw' ? '!skipR2 && ' : ''}workgroupUniformLoad(&shR2U) > 0u;
    var s2 = s1;
    if (needR2) {
      let obj1 = select(-1., obj0, ok1 && !conv);
      let s2n = evalSumAt(ro + rd * t1, obj1, n0, tStart, effCount, effCached, useSlab, lid, ${kind === 'draw' ? 'true' : 'false'});
      if (!conv) { s2 = s2n; }
    }
    if (workInBounds && ok1) {
      let A2 = s2.a; let B2 = s2.n;
      let norm2 = A2.w / max(A2.z, 1e-20);
      let len2 = length(A2.xy); let str2 = len2 * norm2; let th2 = atan2(A2.y, A2.x);
      let n2 = normalize(B2 + vec3f(1e-12));
      let convUse = ${kind === 'draw' ? 'conv || skipR2' : 'conv'};
      let ok = convUse || (str2 >= uR.test.x && abs(th2) <= uR.test.z && dot(rd, n2) <= -${kind === 'shadow' ? '.25 * ' : ''}uR.test.y);
      let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
      let lim2 = 3.14159 / K / max(-slope2, .25);
      let t = select(t1 - clamp((th2 / K) / slope2, -lim2, lim2), t1, convUse);
      ${kind === 'shadow' || kind === 'probe' ? 'if (ok) { tHit = t; drawn = true; }'
      : `let cStr = smoothstep(.6 * uR.test.x, 1.2 * uR.test.x, str2);
      let cGrz = smoothstep(.45 * uR.test.y, 1.5 * uR.test.y, -dot(rd, n2));
      let cPh = select(1. - smoothstep(.65 * uR.test.z, 1.15 * uR.test.z, abs(th2)), 1., convUse);
      let cov = select(f32(ok), select(0., cStr * cGrz * cPh, dot(B2, B2) > 1e-12), uR.mat0.w > .5);
      if (cov > .01) {
        let pHit = ro + rd * t;
        var baseCol = s2.c / max(A2.z, 1e-20);
        if (uR.uvTex.x > .5 && s2.bestSrc != 0xffffffffu) {
          let uvr = rPktUv[s2.bestSrc];
          if (uvr.tx.x > -.5) {
            let qf = pHit - s2.bestP;
            let uvRaw = vec2f(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
            let uv = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
            let distP = length(pHit - ro);
            let lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * uR.uvTex.y, 1.));
            let texel = textureSampleLevel(atlasTex, atlasSmp, uv, i32(uvr.tx.x + .5), lod);
            if (texel.a >= .4) { baseCol = pow(texel.rgb, vec3f(2.2)) * uvr.tx.yzw; }
          }
        }
        let giCol = s2.g / max(A2.z, 1e-20);
        let lit = shadeSurface(pHit, n2, baseCol, giCol, mat0, rd, vec2f(workPx));
        colOut = mix(bg, lit.d + lit.s, cov); tHit = t; drawn = true;
        ${withVrs ? 'pSurf = pHit; nSurf = select(n2, -n2, dot(n2, rd) > 0.);' : ''}
      }`}
    }
  }
  ${kind === 'shadow' ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(select(6e4, tHit, drawn), 0., 0., 0.)); } return;'
  : kind === 'probe' ? 'if (inBounds) { probeOut[px.y * W + px.x] = select(vec4f(t0, 0., 0., -1.), vec4f(ro + rd * tHit, 1.), drawn); } return;' : `
  if (anyGl) {
    if (lid == 0u) { atomicStore(&shNeedR2, 0u); }
    workgroupBarrier();
    let hasGl = workInBounds && objGl > -.5 && tGl < tHit;
    let sg1 = evalSumAt(ro + rd * tGl, select(-1., objGl, hasGl), nGl, tStart, effCount, effCached, useSlab, lid, true);
    var tGl1 = tGl; var okG1 = false; var convG = false;
    if (hasGl) {
      let A = sg1.a; let B = sg1.n;
      let norm = A.w / max(A.z, 1e-20);
      let len1 = length(A.xy); let str1 = len1 * norm; let th1 = atan2(A.y, A.x);
      let n1 = normalize(B + vec3f(1e-12));
      okG1 = str1 >= .5 * uR.test.x && dot(rd, n1) <= -.5 * uR.test.y;
      let slope = min(dot(rd, B) / max(len1, 1e-20), -uR.test.w);
      let lim = 3.14159 / K / max(-slope, .25);
      tGl1 = tGl - clamp((th1 / K) / slope, -lim, lim);
      convG = okG1 && str1 >= uR.test.x * 1.25 && abs(th1) <= .14 && dot(rd, n1) <= -max(uR.test.y * 1.6, .12);
      if (okG1 && !convG) { atomicStore(&shNeedR2, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
    let needGR2 = !skipR2 && workgroupUniformLoad(&shR2U) > 0u;
    var sg2 = sg1;
    if (needGR2) {
      let sg2n = evalSumAt(ro + rd * tGl1, select(-1., objGl, okG1 && !convG), nGl, tStart, effCount, effCached, useSlab, lid, true);
      if (!convG) { sg2 = sg2n; }
    }
    if (okG1) {
      let A2 = sg2.a; let B2 = sg2.n;
      let norm2 = A2.w / max(A2.z, 1e-20);
      let len2 = length(A2.xy); let str2 = len2 * norm2; let th2 = atan2(A2.y, A2.x);
      var gn = normalize(B2 + vec3f(1e-12));
      let convGUse = convG || skipR2;
      let ok = convGUse || (str2 >= uR.test.x && abs(th2) <= uR.test.z && dot(rd, gn) <= -uR.test.y);
      let cStr = smoothstep(.6 * uR.test.x, 1.2 * uR.test.x, str2);
      let cGrz = smoothstep(.45 * uR.test.y, 1.5 * uR.test.y, -dot(rd, gn));
      let cPh = select(1. - smoothstep(.65 * uR.test.z, 1.15 * uR.test.z, abs(th2)), 1., convGUse);
      let gCov = select(f32(ok), select(0., cStr * cGrz * cPh, dot(B2, B2) > 1e-12), uR.mat0.w > .5);
      if (gCov > .01) {
        let slope2 = min(dot(rd, B2) / max(len2, 1e-20), -uR.test.w);
        let lim2 = 3.14159 / K / max(-slope2, .25);
        let tg = select(tGl1 - clamp((th2 / K) / slope2, -lim2, lim2), tGl1, convGUse);
        let gp = ro + rd * tg;
        let gBase = sg2.c / max(A2.z, 1e-20);
        let gGi = sg2.g / max(A2.z, 1e-20);
        let front = shadeSurface(gp, gn, gBase, gGi, matGl, rd, vec2f(workPx));
        if (dot(gn, rd) > 0.) { gn = -gn; }
        let fres = .04 + .96 * pow(1. - max(dot(gn, -rd), 0.), 5.);
        let glassCol = front.d * alphaGl + front.s + colOut * (1. - alphaGl) * (1. - fres) * mix(vec3f(1.), gBase, .45);
        colOut = mix(colOut, glassCol, gCov);
        tHit = min(tHit, tg); drawn = true;
        ${withVrs ? 'pSurf = gp; nSurf = gn;' : ''}
      }
    }
  }
  ${!withVrs ? `if (!inBounds) { return; }
  colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(px));
  let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
  let outRgb = pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255.;
  textureStore(outTex, vec2i(px), vec4f(clamp(outRgb, vec3f(0.), vec3f(1.)), 1.));` : `if (b == 1u) {
    if (inBounds) {
      colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(px));
      let dither = fract(52.9829189 * fract(dot(vec2f(px), vec2f(.06711056, .00583715)))) - .5;
      let outRgb = pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255.;
      textureStore(outTex, vec2i(px), vec4f(clamp(outRgb, vec3f(0.), vec3f(1.)), 1.));
    }
    return;
  }
  if (isLeader) {
    colOut = addFog(colOut, ro, rd, tHit, drawn, vec2f(workPx));
    let dither = fract(52.9829189 * fract(dot(vec2f(workPx), vec2f(.06711056, .00583715)))) - .5;
    let outRgb = clamp(pow(1. - exp(-max(colOut, vec3f(0.))), vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
    let lum = dot(outRgb, vec3f(.2126, .7152, .0722));
    shLeadCol[lid] = vec4<f16>(vec3<f16>(outRgb), select(0.h, 1.h, drawn));
    shLeadPos[lid] = vec4f(pSurf, tHit);
    shLeadNor[lid] = vec4<f16>(vec3<f16>(nSurf), f16(lum));
  }
  workgroupBarrier();
  if (uR.vrs.y > 1.5) {
    let tileMinPx = vec2f(wid.xy * 16u);
    for (var off = lid; off < effCount; off += 256u) {
      var pPos: vec3f; var pwn: vec3f; var pcol: vec3f;
      if (effCached) {
        let pk = shPkts[off]; pPos = pk.p_ph.xyz; pwn = vec3f(pk.n_rc2.xyz); pcol = vec3f(pk.col_m.xyz);
      } else if (useSlab) {
        let pk = rPkts[shSlabVid[off]]; pPos = pk.p_ph.xyz; pwn = vec3f(pk.n_rc2.xyz); pcol = vec3f(pk.col_m.xyz);
      } else {
        let pk = rPkts[rTilePkts[min(tStart + off, maxRefs - 1u)]]; pPos = pk.p_ph.xyz; pwn = vec3f(pk.n_rc2.xyz); pcol = vec3f(pk.col_m.xyz);
      }
      let relP = pPos - ro;
      let czP = dot(relP, uR.fwd_far.xyz);
      if (czP > uR.up_near.w) {
        let locX = (dot(relP, uR.right_tanY.xyz) / (czP * uR.pos_tanX.w) * .5 + .5) * uR.view.x - tileMinPx.x;
        let locY = (.5 - dot(relP, uR.up_near.xyz) / (czP * uR.right_tanY.w) * .5) * uR.view.y - tileMinPx.y;
        if (locX >= 0. && locX < 16. && locY >= 0. && locY < 16.) {
          let pIdx = (u32(locY) / b) * grid + (u32(locX) / b);
          let lc = shLeadCol[pIdx];
          let lp = shLeadPos[pIdx];
          let ln = vec3f(shLeadNor[pIdx].xyz);
          if (lc.w > 0.5h && dot(pwn, ln) > .35 && abs(length(relP) - lp.w) < max(.2, .08 * lp.w)) {
            let lAlb = clamp(dot(pcol, vec3f(.2126, .7152, .0722)), 0., 1.);
            atomicAdd(&shPktCnt, 1u);
            atomicAdd(&shPktSum, u32(lAlb * 1024. + .5));
            atomicAdd(&shPktSq, u32(lAlb * lAlb * 1024. + .5));
          }
        }
      }
    }
    workgroupBarrier();
    if (lid == 0u) {
      var lSum = 0.; var lCnt = 0.;
      for (var i = 0u; i < nLeaders; i++) {
        if (shLeadCol[i].w > 0.5h) { lSum += f32(shLeadNor[i].w); lCnt += 1.; }
      }
      var sSum = 0.; var sSq = 0.; var sCnt = 0.;
      for (var cy = 0u; cy + 1u < grid; cy++) {
        for (var cx = 0u; cx + 1u < grid; cx++) {
          let i00 = cy * grid + cx; let i10 = i00 + 1u; let i01 = i00 + grid; let i11 = i01 + 1u;
          if (shLeadCol[i00].w > 0.5h && shLeadCol[i10].w > 0.5h && shLeadCol[i01].w > 0.5h && shLeadCol[i11].w > 0.5h) {
            let la = f32(shLeadNor[i00].w); let lb = f32(shLeadNor[i10].w); let lc = f32(shLeadNor[i01].w); let ld = f32(shLeadNor[i11].w);
            sSum += (la + lb + lc + ld) * .25;
            sSq += (4. * (la*la + lb*lb + lc*lc + ld*ld) + 4. * (la*lb + la*lc + lb*ld + lc*ld) + 2. * (la*ld + lb*lc)) * (1. / 36.);
            sCnt += 1.;
          }
        }
      }
      let mLead = select(0., lSum / lCnt, lCnt > .5);
      var varSmooth = 0.;
      if (sCnt > .5) { let ms = sSum / sCnt; varSmooth = max(0., sSq / sCnt - ms * ms); }
      let pCnt = f32(atomicLoad(&shPktCnt));
      var varPktSrgb = 0.;
      if (pCnt > 2.5 && mLead > .01) {
        let mAlb = f32(atomicLoad(&shPktSum)) / (1024. * pCnt);
        let sqAlb = f32(atomicLoad(&shPktSq)) / (1024. * pCnt);
        let vAlb = max(0., sqAlb - mAlb * mAlb);
        let stdSrgb = (mLead / 2.2) * sqrt(vAlb) / max(mAlb, .08);
        varPktSrgb = stdSrgb * stdSrgb;
      }
      shTileSigma = min(sqrt(max(0., varPktSrgb - varSmooth)), .18);
    }
    workgroupBarrier();
  }
  if (!inBounds) { return; }
  let lIdx = (lid2.y / b) * grid + (lid2.x / b);
  let leadC = shLeadCol[lIdx];
  var outA = 1.;
  if (uR.vrs.y > 1.5) {
    var dNoise = 0.;
    let sigma = shTileSigma;
    if (sigma > 1e-4 && leadC.w > 0.5h) {
      let pUv = (vec2f(px) + .5) / uR.view.xy;
      let pNdc = vec2f(pUv.x * 2. - 1., 1. - pUv.y * 2.);
      let pRd = normalize(uR.fwd_far.xyz + pNdc.x * uR.pos_tanX.w * uR.right_tanY.xyz + pNdc.y * uR.right_tanY.w * uR.up_near.xyz);
      let lPos = shLeadPos[lIdx];
      let lNor = vec3f(shLeadNor[lIdx].xyz);
      let denom = dot(pRd, lNor);
      let tPlane = select(lPos.w, clamp(dot(lPos.xyz - ro, lNor) / denom, lPos.w * .5, lPos.w * 1.5), abs(denom) > .08);
      let pPix = ro + pRd * tPlane;
      let pxW = tPlane * (2. * uR.right_tanY.w / uR.view.y);
      let cellW = max(pxW * .5 * f32(b), 1e-4);
      let lv = log2(cellW);
      let lv0 = floor(lv);
      let fLv = lv - lv0;
      let s0 = exp2(-lv0);
      let n0 = vrsNoise3(pPix * s0);
      let n1 = vrsNoise3(pPix * (s0 * .5));
      let w0 = 1. - fLv; let w1 = fLv;
      let nVal = (w0 * n0 + w1 * n1) / sqrt(w0 * w0 + w1 * w1);
      dNoise = clamp(sigma * nVal, -.49, .49);
    }
    outA = clamp(VRS_ZERO_A + dNoise, 0., 1.);
  }
  textureStore(outTex, vec2i(px), vec4f(vec3f(leadC.rgb), outA));`}`}
}
`;

export const SHADER_TRI = /* wgsl */`
struct TriU { mvp: mat4x4f, lightPos: vec4f, camPos: vec4f };
@group(0) @binding(0) var<uniform> u: TriU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
struct VOut { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) n: vec3f, @location(2) col: vec3f, @location(3) uvl: vec3f };
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) c: vec3f, @location(3) uvl: vec3f) -> VOut {
  var o: VOut; o.pos = u.mvp * vec4f(p, 1.); o.wp = p; o.n = n; o.col = c; o.uvl = uvl; return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let n = normalize(v.n); let L = normalize(u.lightPos.xyz - v.wp); let V = normalize(u.camPos.xyz - v.wp);
  let texel = textureSample(atlasTex, atlasSmp, v.uvl.xy, max(0, i32(v.uvl.z + .5))).rgb;
  let alb = select(v.col, pow(texel, vec3f(2.2)) * v.col, v.uvl.z > -.5);
  let nl = max(dot(n, L), 0.); let spec = pow(max(dot(n, normalize(L + V)), 0.), 32.) * .25;
  let col = alb * (1.15 * nl + .18 + .12 * max(n.y, 0.)) + vec3f(spec * nl);
  return vec4f(pow(1. - exp(-max(col, vec3f(0.))), vec3f(1. / 2.2)), 1.);
}
`;
