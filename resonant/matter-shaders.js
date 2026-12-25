// Pure-WebGPU WGSL shaders for topology-free deforming / melting / merging / splitting resonant-packet matter.
// Pipeline (ZERO triangles, ZERO index buffers, ZERO marching cubes; every stage <= 8 storage buffers):
//   1. GPU 3D uniform spatial grid (32x32x32 = 32,768 cells, 2-level parallel prefix scan)
//   2. GPU double-density relaxation + Akinci cohesion/surface tension + XSPH viscosity (2 substeps/frame)
//   3. Live GPU surface-packet reconstruction every frame:
//      - density-gradient outward normal + bilateral normal smoothing
//      - orthonormal tangent frame (t1, t2) aligned with flow stretch
//      - local curvature / resonant sharpness & 1-step phase lock
//      - skin vs glowing volumetric interior-core vs rising vapour-mist classification
//      - live local albedo contrast (col.w) for peripheral VRS object-space noise
//   4. Unified single-pass 16x16 screen-tile compute renderer (exact resonant wave-packet interference on skin
//      + volumetric subsurface core & rising mist in the SAME tile pass + dynamic wave-packet shadow map + peripheral VRS).

const SIM_STRUCTS = /* wgsl */`
struct SimU {
  p0: vec4f, // x: nMatter, y: nTotal, z: dt, w: H
  p1: vec4f, // x: invH, y: rho0, z: kPress, w: kNear
  p2: vec4f, // x: kCoh, y: visc, z: gravity, w: dSpace
  p3: vec4f, // xyz: gridMin, w: invCell
  p4: vec4f, // x: wallRad, y: floorY, z: skinThresh, w: coreOn
  p5: vec4f, // x: stBase, y: snBase, z: K, w: sharpScale
  p6: vec4f, // x: amp, y: time, z: impulseType, w: impulseStr
  p7: vec4f, // xyz: impulsePos, w: mistOn
};

struct MatterPkt {
  p_st: vec4f,    // xyz: world pos, w: tangent sigma st (or volumetric radius)
  n_sn: vec4f,    // xyz: unit normal n, w: normal thickness sn (or volumetric opacity)
  attr: vec4f,    // x: locked phase phi, y: amp, z: sharp/curvature, w: kind (0=skin, 1=core, 2=mist, -1=inactive)
  col: vec4f,     // rgb: albedo/emissive colour, w: local albedo contrast relC
  tan_hot: vec4f, // xyz: tangent t1, w: heat/thinness (0..1)
};

const GRID_G: i32 = 32;
const GRID_CELLS: u32 = 32768u;

fn cellCoord(p: vec3f, lo: vec3f, invCell: f32) -> vec3i {
  let c = vec3i(floor((p - lo) * invCell));
  return clamp(c, vec3i(0), vec3i(GRID_G - 1));
}
fn cellIndex(c: vec3i) -> u32 {
  return u32((c.z * GRID_G + c.y) * GRID_G + c.x);
}
fn hash11(uIn: u32) -> f32 {
  var x = uIn * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1. / 4294967296.);
}
`;

// Clear gridCounts (32,768 u32s) inside a compute pass so timestamp spans stay contiguous.
export const SHADER_CLEAR_GRID = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
@compute @workgroup_size(64)
fn csClearGrid(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < 32768u) { counts[i] = 0u; }
}
`;

// Predict positions for matter particles + advance rising vapour/mist particles.
// Storage buffers: 4 (posIn, velIn, posPred, posPrev) -> <= 8.
export const SHADER_PREDICT = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> posIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> velIO: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> posPred: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> posPrev: array<vec4f>;

@compute @workgroup_size(64)
fn csPredict(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nMatter = u32(su.p0.x);
  let nTotal = u32(su.p0.y);
  if (i >= nTotal) { return; }

  let dt = su.p0.z;
  let p4 = posIn[i];
  var p = p4.xyz;
  let v4 = velIO[i];
  var v = v4.xyz;
  var heat = v4.w;

  // Vapour / mist particle (indices nMatter .. nTotal-1)
  if (i >= nMatter) {
    let mIdx = i - nMatter;
    var life = p4.w;
    if (su.p7.w < 0.5) {
      posPred[i] = vec4f(0., -10., 0., 0.);
      posPrev[i] = posPred[i];
      return;
    }
    life -= dt * (0.28 + 0.18 * hash11(mIdx * 17u + 3u));
    if (life <= 0. || p.y < su.p4.y - 0.5 || p.y > 2.35) {
      // Respawn above an active matter particle
      let src = (mIdx * 2654435761u + u32(su.p6.y * 60.)) % max(nMatter, 1u);
      let sp = posIn[src].xyz;
      let jx = (hash11(mIdx * 31u + u32(su.p6.y * 120.)) - 0.5) * 0.14;
      let jz = (hash11(mIdx * 53u + u32(su.p6.y * 120.)) - 0.5) * 0.14;
      p = vec3f(sp.x + jx, max(sp.y + 0.04, su.p4.y + 0.06), sp.z + jz);
      v = vec3f(jx * 0.6, 0.32 + 0.25 * hash11(mIdx * 13u + 7u), jz * 0.6);
      life = 0.65 + 0.35 * hash11(mIdx * 41u + 11u);
      heat = 0.55 + 0.45 * hash11(mIdx * 59u + 19u);
    } else {
      // Gentle swirling buoyant rise
      let t = su.p6.y;
      let swirl = vec3f(-p.z, 0., p.x) * 0.22;
      let turb = vec3f(
        sin(p.y * 4.2 + t * 1.7 + f32(mIdx) * 0.13),
        0.35,
        cos(p.y * 3.8 - t * 1.5 + f32(mIdx) * 0.19)
      ) * 0.25;
      v = mix(v, vec3f(0., 0.38, 0.) + swirl + turb, clamp(dt * 3.0, 0., 1.));
      p += v * dt;
    }
    posPred[i] = vec4f(p, life);
    posPrev[i] = posPred[i];
    velIO[i] = vec4f(v, heat);
    return;
  }

  // Liquid-clay matter particle
  v.y += su.p2.z * dt;

  // Interactive impulses (1=stir vortex, 2=slice/split wedge, 3=drop loft, 4=pointer push)
  let impType = i32(su.p6.z + 0.5);
  let impStr = su.p6.w;
  if (impType == 1 && impStr > 0.) {
    let rad = length(p.xz) + 0.08;
    let tang = vec3f(-p.z / rad, 0.22 * sin(rad * 3.5 + su.p6.y * 2.), p.x / rad);
    v += tang * (impStr * dt * 16. * (1. - smoothstep(0.1, 1.35, rad)));
    heat = min(1., heat + 0.25 * dt);
  } else if (impType == 2 && impStr > 0.) {
    // Cleanly cleave along angled vertical plane through origin
    let ang = su.p7.x;
    let sn = vec2f(cos(ang), sin(ang));
    let sd = dot(p.xz, sn);
    let side = select(-1., 1., sd >= 0.);
    let band = exp(-abs(sd) * 4.2);
    v.x += sn.x * side * impStr * (0.45 + 1.15 * band) * dt * 18.;
    v.z += sn.y * side * impStr * (0.45 + 1.15 * band) * dt * 18.;
    v.y += impStr * 0.55 * band * dt * 14.;
    heat = min(1., heat + 0.35 * band * dt);
  } else if (impType == 3 && impStr > 0.) {
    // Loft one half up so it drops and merges back in
    if (p.x > 0.05) {
      v.y += impStr * dt * 22.;
      v.x -= impStr * dt * 5.5;
    }
  } else if (impType == 4 && impStr > 0.) {
    let d = p - su.p7.xyz;
    let dist = length(d) + 1e-4;
    if (dist < 0.55) {
      let fall = (1. - dist / 0.55);
      v += (normalize(d) * 0.65 + vec3f(0., 0.35, 0.)) * (impStr * fall * fall * dt * 26.);
      heat = min(1., heat + 0.4 * fall * dt);
    }
  }

  // Clamp velocity for guaranteed stability
  let sp2 = dot(v, v);
  if (sp2 > 36.) { v *= 6. / sqrt(sp2); }

  posPrev[i] = p4;
  var pNew = p + v * dt;
  // Soft guard inside grid domain
  let wall = su.p4.x;
  let rXZ = length(pNew.xz);
  if (rXZ > wall) { pNew.x *= wall / rXZ; pNew.z *= wall / rXZ; }
  pNew.y = clamp(pNew.y, su.p4.y, su.p4.y + 2.35);

  posPred[i] = vec4f(pNew, p4.w);
  velIO[i] = vec4f(v, heat);
}
`;

// Count matter particles into 32x32x32 uniform grid.
// Storage buffers: 2 (pos, gridCounts).
export const SHADER_GRID_COUNT = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> gridCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(su.p0.x)) { return; }
  let c = cellCoord(pos[i].xyz, su.p3.xyz, su.p3.w);
  atomicAdd(&gridCounts[cellIndex(c)], 1u);
}
`;

// 2-level parallel exclusive prefix scan over 32,768 grid cells (128 blocks of 256).
// Storage buffers: max 4.
export const SHADER_GRID_SCAN = /* wgsl */`
@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> cursors: array<u32>;
@group(0) @binding(3) var<storage, read_write> blockSums: array<u32>;

var<workgroup> shBlk: array<u32, 256>;

@compute @workgroup_size(256)
fn csGridScanBlocks(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let c = counts[idx];
  shBlk[tid] = c;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var v = 0u;
    if (tid >= off) { v = shBlk[tid - off]; }
    workgroupBarrier();
    shBlk[tid] += v;
    workgroupBarrier();
  }
  let excl = shBlk[tid] - c;
  offsets[idx] = excl;
  cursors[idx] = excl;
  if (tid == 255u) {
    blockSums[wid.x] = shBlk[255];
  }
}

var<workgroup> shTop: array<u32, 128>;

@compute @workgroup_size(128)
fn csGridScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let c = blockSums[tid];
  shTop[tid] = c;
  workgroupBarrier();
  for (var off = 1u; off < 128u; off <<= 1u) {
    var v = 0u;
    if (tid >= off) { v = shTop[tid - off]; }
    workgroupBarrier();
    shTop[tid] += v;
    workgroupBarrier();
  }
  blockSums[tid] = shTop[tid] - c;
  if (tid == 127u) {
    offsets[32768u] = shTop[127];
  }
}

@compute @workgroup_size(256)
fn csGridAddOffsets(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let idx = wid.x * 256u + lid.x;
  let add = blockSums[wid.x];
  offsets[idx] += add;
  cursors[idx] += add;
}
`;

// Scatter matter particle indices into cell-ordered gridOrder array.
// Storage buffers: 3 (pos, gridCursors, gridOrder).
export const SHADER_GRID_FILL = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> gridOrder: array<u32>;

@compute @workgroup_size(64)
fn csGridFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(su.p0.x)) { return; }
  let c = cellCoord(pos[i].xyz, su.p3.xyz, su.p3.w);
  let slot = atomicAdd(&gridCursors[cellIndex(c)], 1u);
  gridOrder[slot] = i;
}
`;

// Pass 1 of symmetric double-density relaxation: compute density, near-density, pressure, near-pressure.
// Storage buffers: 4 (posPred, gridOffsets, gridOrder, densPress).
export const SHADER_DENSITY = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> posPred: array<vec4f>;
@group(0) @binding(2) var<storage, read> gridOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> gridOrder: array<u32>;
@group(0) @binding(4) var<storage, read_write> densPress: array<vec4f>;

@compute @workgroup_size(64)
fn csDensity(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(su.p0.x)) { return; }

  let H = su.p0.w;
  let invH = su.p1.x;
  let H2 = H * H;
  let pi = posPred[i].xyz;
  let c0 = cellCoord(pi, su.p3.xyz, su.p3.w);

  var rho = 0.;
  var rhoNear = 0.;
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));

  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cid = u32(row + cx);
        let a = gridOffsets[cid];
        let b = gridOffsets[cid + 1u];
        for (var q = a; q < b; q++) {
          let j = gridOrder[q];
          if (j == i) { continue; }
          let d = posPred[j].xyz - pi;
          let r2 = dot(d, d);
          if (r2 >= H2 || r2 < 1e-12) { continue; }
          let u = 1. - sqrt(r2) * invH;
          let u2 = u * u;
          rho += u2;
          rhoNear += u2 * u;
        }
      }
    }
  }

  // Clavet-Beaudoin-Poulin double-density pressure: purely non-negative pressure prevents tensile collapse
  let P = max(su.p1.z * (rho - su.p1.y), 0.);
  let PN = su.p1.w * rhoNear;
  densPress[i] = vec4f(P, PN, rho, rhoNear);
}
`;

// Pass 2 of symmetric double-density relaxation + Akinci cohesion/surface tension + XSPH viscosity + collisions.
// Storage buffers: 8 (posPred, posPrev, velIn, gridOffsets, gridOrder, densPress, posOut, velOut) -> exactly <= 8!
export const SHADER_RELAX = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> posPred: array<vec4f>;
@group(0) @binding(2) var<storage, read> posPrev: array<vec4f>;
@group(0) @binding(3) var<storage, read> velIn: array<vec4f>;
@group(0) @binding(4) var<storage, read> gridOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> gridOrder: array<u32>;
@group(0) @binding(6) var<storage, read> densPress: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> posOut: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> velOut: array<vec4f>;

@compute @workgroup_size(64)
fn csRelax(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nMatter = u32(su.p0.x);
  let nTotal = u32(su.p0.y);
  if (i >= nTotal) { return; }

  // Mist particles pass straight through
  if (i >= nMatter) {
    posOut[i] = posPred[i];
    velOut[i] = velIn[i];
    return;
  }

  let dt = su.p0.z;
  let H = su.p0.w;
  let invH = su.p1.x;
  let H2 = H * H;
  let p4 = posPred[i];
  let pi = p4.xyz;
  let v4 = velIn[i];
  let vi = v4.xyz;
  let dpI = densPress[i];
  let c0 = cellCoord(pi, su.p3.xyz, su.p3.w);

  var disp = vec3f(0.);
  var vBlend = vec3f(0.);
  var vWeight = 0.;
  var shear = 0.;

  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));
  let dt2 = dt * dt;
  let kCoh = su.p2.x;
  let visc = su.p2.y;

  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cid = u32(row + cx);
        let a = gridOffsets[cid];
        let b = gridOffsets[cid + 1u];
        for (var q = a; q < b; q++) {
          let j = gridOrder[q];
          if (j == i) { continue; }
          let d = posPred[j].xyz - pi;
          let r2 = dot(d, d);
          if (r2 >= H2 || r2 < 1e-12) { continue; }
          let r = sqrt(r2);
          let u = 1. - r * invH;
          let dir = d / r;

          let dpJ = densPress[j];
          // Symmetric Jacobi pressure + near-pressure repulsion
          let pSym = 0.5 * (dpI.x + dpJ.x);
          let pnSym = 0.5 * (dpI.y + dpJ.y);
          let push = dt2 * (pSym * u + pnSym * u * u);

          // Akinci-style surface-tension cohesion weighted by 2*rho0/(rhoI+rhoJ):
          // pulls free-surface skin into smooth domes/droplets without crushing dense interior!
          let rn = r * invH;
          let mr = max(1. - rn, 0.);
          let cTerm = (mr * mr * mr) * (rn * rn * rn);
          let cohW = select(max(0., 2. * cTerm - 0.015625), cTerm, rn > 0.5);
          let densScale = min(1.8, (2. * su.p1.y) / max(dpI.z + dpJ.z, 1.5));
          let pull = dt2 * kCoh * cohW * 24. * densScale;

          // Positive push moves i away from j (-dir); positive pull moves i toward j (+dir)
          disp += dir * (pull - push);

          // XSPH viscosity + shear heating
          let dv = velIn[j].xyz - vi;
          let wv = u * u;
          vBlend += dv * wv;
          vWeight += wv;
          shear += length(dv) * wv;
        }
      }
    }
  }

  // Clamp per-substep displacement to guarantee rock-solid stability
  let maxDisp = 0.28 * H;
  let dispLen = length(disp);
  if (dispLen > maxDisp) { disp *= maxDisp / dispLen; }

  var pNew = pi + disp;

  // Floor and circular studio basin boundary collisions with soft friction
  let floorY = su.p4.y;
  let rad = 0.40 * su.p2.w;
  var onFloor = false;
  if (pNew.y < floorY + rad) {
    pNew.y = floorY + rad;
    onFloor = true;
  }
  let wallRad = su.p4.x;
  let rXZ = length(pNew.xz);
  if (rXZ > wallRad - rad) {
    let sc = (wallRad - rad) / max(rXZ, 1e-5);
    pNew.x *= sc;
    pNew.z *= sc;
  }
  if (pNew.y > floorY + 2.30) { pNew.y = floorY + 2.30; }

  // Derive post-constraint velocity + apply XSPH viscosity
  var vNew = (pNew - posPrev[i].xyz) / max(dt, 1e-5);
  if (vWeight > 1e-4) {
    let xsph = clamp(0.06 + visc * 0.55, 0.05, 0.65);
    vNew += (vBlend / (vWeight + 0.35)) * xsph;
  }
  // Floor drag proportional to viscosity (clay sticks, liquid glides)
  if (onFloor) {
    let drag = clamp(1. - dt * (1.5 + 14.0 * visc), 0.55, 0.99);
    vNew.x *= drag;
    vNew.z *= drag;
    if (vNew.y < 0.) { vNew.y *= -0.05; }
  }
  // Gentle air damping + Bingham clay yield resistance at high viscosity
  vNew *= clamp(1. - dt * (0.20 + 2.4 * visc), 0.86, 0.999);
  if (visc > 0.45) {
    let clayT = (visc - 0.45) / 0.55;
    let spC = length(vNew);
    let yieldSp = 0.28 * clayT;
    if (spC < yieldSp) {
      vNew *= clamp(1. - dt * 10.0 * clayT, 0.72, 1.);
    }
  }
  let vLen = length(vNew);
  if (vLen > 6.0) { vNew *= 6.0 / vLen; }

  // Live thermal/agitation scalar (hotter inside dense core or under shear, cools slowly at skin)
  let densRatio = clamp(dpI.z / max(su.p1.y, 0.5), 0., 1.4);
  let targetHeat = clamp(0.18 + 0.55 * smoothstep(0.65, 1.15, densRatio) + 0.25 * clamp(shear * 0.12, 0., 1.), 0.08, 1.);
  let heat = mix(v4.w, targetHeat, clamp(dt * 1.8, 0., 0.25));

  posOut[i] = vec4f(pNew, p4.w);
  velOut[i] = vec4f(vNew, heat);
}
`;

// Live GPU Surface-Packet Reconstruction Pass A:
// From the live 32x32x32 grid neighbor field, compute density-gradient outward normal,
// skin vs glowing-core vs rising-mist classification, flow-aligned tangent frame t1,
// adaptive spacing st, and base albedo/emission colour.
// Storage buffers: 6 (pos, vel, colBase, gridOffsets, gridOrder, pktsRaw).
export const SHADER_RECON_A = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read> colBase: array<vec4f>;
@group(0) @binding(4) var<storage, read> gridOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> gridOrder: array<u32>;
@group(0) @binding(6) var<storage, read_write> pktsRaw: array<MatterPkt>;

fn makeTangent(n: vec3f, v: vec3f) -> vec3f {
  // Align tangent with projected velocity when moving, else Duff/Frisvad fallback
  let vp = v - n * dot(v, n);
  let vl = length(vp);
  if (vl > 0.08) { return vp / vl; }
  let a = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > 0.85);
  return normalize(cross(n, a));
}

@compute @workgroup_size(64)
fn csReconstructA(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nMatter = u32(su.p0.x);
  let nTotal = u32(su.p0.y);
  if (i >= nTotal) { return; }

  let p4 = pos[i];
  let v4 = vel[i];

  // Rising vapour / mist packet (kind = 2)
  if (i >= nMatter) {
    let life = p4.w;
    if (su.p7.w < 0.5 || life <= 0.02 || p4.y < su.p4.y - 0.1) {
      pktsRaw[i] = MatterPkt(vec4f(0.), vec4f(0., 1., 0., 0.), vec4f(0., 0., 0., -1.), vec4f(0.), vec4f(1., 0., 0., 0.));
      return;
    }
    let envLife = sin(clamp(life, 0., 1.) * 3.14159265);
    let rad = mix(0.065, 0.165, 1. - clamp(life, 0., 1.));
    let opac = 0.20 * envLife * (0.45 + 0.55 * su.p4.w);
    let mistCol = mix(vec3f(0.55, 0.65, 0.80), vec3f(1.25, 0.52, 0.18), clamp(v4.w * su.p4.w, 0., 1.));
    pktsRaw[i] = MatterPkt(
      vec4f(p4.xyz, rad),
      vec4f(0., 1., 0., opac),
      vec4f(0., 1., 0., 2.),
      vec4f(mistCol, 0.),
      vec4f(1., 0., 0., v4.w)
    );
    return;
  }

  let H = su.p0.w;
  let invH = su.p1.x;
  let H2 = H * H;
  let pi = p4.xyz;
  let c0 = cellCoord(pi, su.p3.xyz, su.p3.w);

  var grad = vec3f(0.);
  var wSum = 0.;
  var rho = 0.;
  var cnt = 0u;
  var colSum = colBase[i].rgb;
  var colW = 1.;

  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));

  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cid = u32(row + cx);
        let a = gridOffsets[cid];
        let b = gridOffsets[cid + 1u];
        for (var q = a; q < b; q++) {
          let j = gridOrder[q];
          if (j == i) { continue; }
          let dv = pi - pos[j].xyz; // outward: from neighbor j toward i
          let r2 = dot(dv, dv);
          if (r2 >= H2 || r2 < 1e-12) { continue; }
          let u = 1. - sqrt(r2) * invH;
          let u2 = u * u;
          grad += dv * u2;
          wSum += u2;
          rho += u2;
          cnt += 1u;
          // Gentle local colour marbling blend so fused blobs transition organically
          let cw = u2 * 0.14;
          colSum += colBase[j].rgb * cw;
          colW += cw;
        }
      }
    }
  }

  let gLen = length(grad);
  let asym = select(1., gLen / max(wSum * H, 1e-5), wSum > 1e-4);
  let skinThresh = su.p4.z;
  let isSkin = (asym >= skinThresh) || (rho < 0.58 * su.p1.y);

  var n = vec3f(0., 1., 0.);
  if (gLen > 1e-6) {
    n = grad / gLen;
  }

  let baseAlb = colSum / colW;
  let thinness = clamp(1. - rho / max(1.15 * su.p1.y, 1.), 0., 1.);
  let heat = clamp(0.55 * v4.w + 0.45 * thinness, 0., 1.);

  if (isSkin) {
    // Rare stray isolated single droplet (cnt < 3): emit as a glowing soft droplet puff so it never flickers as a flat 1-sided chip
    if (cnt < 3u) {
      let rad = su.p5.x * 1.15;
      pktsRaw[i] = MatterPkt(
        vec4f(pi, rad),
        vec4f(n, 0.55),
        vec4f(0., 1., 0., 2.),
        vec4f(mix(baseAlb * 1.1, vec3f(1.3, 0.65, 0.25), su.p4.w * 0.5), 0.),
        vec4f(makeTangent(n, v4.xyz), heat)
      );
      return;
    }
    // Adaptive tangent sigma: widens slightly on stretched thin necks to stay watertight
    let stretch = clamp(sqrt(max(su.p1.y * 0.65 / max(rho, 0.35), 0.85)), 0.92, 1.38);
    let st = su.p5.x * stretch;
    let sn = su.p5.y;
    // Offset packet cleanly onto the outer skin surface along outward normal
    let pSurf = pi + n * (0.28 * su.p2.w);
    let t1 = makeTangent(n, v4.xyz);
    pktsRaw[i] = MatterPkt(
      vec4f(pSurf, st),
      vec4f(n, sn),
      vec4f(0., su.p6.x, 0., 0.),
      vec4f(baseAlb, 0.),
      vec4f(t1, heat)
    );
  } else {
    // Interior core packet: resolution-independent world-space radius & ~280 core packets across 4k/16k/32k
    // so subsurface core brightness is consistent and never overflows tile volumetric storage!
    let coreStep = max(1u, nMatter / 520u);
    if (su.p4.w > 0.5 && (i % coreStep) == 0u) {
      let cRad = 0.082;
      let coreCol = mix(vec3f(1.45, 0.30, 0.06), vec3f(2.15, 0.82, 0.22), clamp(v4.w, 0., 1.));
      pktsRaw[i] = MatterPkt(
        vec4f(pi, cRad),
        vec4f(n, 0.22),
        vec4f(0., 1., 0., 1.),
        vec4f(coreCol, 0.),
        vec4f(1., 0., 0., v4.w)
      );
    } else {
      pktsRaw[i] = MatterPkt(vec4f(0.), vec4f(0., 1., 0., 0.), vec4f(0., 0., 0., -1.), vec4f(0.), vec4f(1., 0., 0., 0.));
    }
  }
}
`;

// Live GPU Surface-Packet Reconstruction Pass B:
// Bilateral normal smoothing over skin neighbors + curvature/sharpness + 1-step resonant phase lock
// + live local albedo contrast col.w (for peripheral VRS object-space noise).
// Storage buffers: 5 (pos, pktsRaw, gridOffsets, gridOrder, pktsFinal).
export const SHADER_RECON_B = SIM_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> su: SimU;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> pktsRaw: array<MatterPkt>;
@group(0) @binding(3) var<storage, read> gridOffsets: array<u32>;
@group(0) @binding(4) var<storage, read> gridOrder: array<u32>;
@group(0) @binding(5) var<storage, read_write> pktsFinal: array<MatterPkt>;

fn sm(a: f32, b: f32, x: f32) -> f32 {
  let t = clamp((x - a) / (b - a), 0., 1.);
  return t * t * (3. - 2. * t);
}

@compute @workgroup_size(64)
fn csReconstructB(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nMatter = u32(su.p0.x);
  let nTotal = u32(su.p0.y);
  if (i >= nTotal) { return; }

  let me = pktsRaw[i];
  // Pass volumetric core, mist, and inactive packets straight through
  if (i >= nMatter || abs(me.attr.w) > 0.5) {
    pktsFinal[i] = me;
    return;
  }

  let H = su.p0.w;
  let invH = su.p1.x;
  let K = su.p5.z;
  let piGrid = pos[i].xyz;
  let pMe = me.p_st.xyz;
  let nMe = me.n_sn.xyz;
  let c0 = cellCoord(piGrid, su.p3.xyz, su.p3.w);

  var nAcc = nMe * 1.25;
  var bend = 0.;
  var nCnt = 0.;
  let lum0 = dot(me.col.rgb, vec3f(0.2126, 0.7152, 0.0722));
  var albSum = lum0;
  var albSq = lum0 * lum0;
  var albCnt = 1.;

  // 1-step resonant phase lock accumulators
  var re = me.attr.y;
  var im = 0.;
  var env = me.attr.y;

  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));
  let reach2 = (H * 1.15) * (H * 1.15);

  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cid = u32(row + cx);
        let a = gridOffsets[cid];
        let b = gridOffsets[cid + 1u];
        for (var q = a; q < b; q++) {
          let j = gridOrder[q];
          if (j == i) { continue; }
          let o = pktsRaw[j];
          if (abs(o.attr.w) > 0.5) { continue; }
          let dv = pMe - o.p_st.xyz;
          let d2 = dot(dv, dv);
          if (d2 >= reach2) { continue; }
          let cs = dot(nMe, o.n_sn.xyz);
          if (cs < 0.25) { continue; }

          // Bilateral normal smoothing + curvature estimate
          let u = max(0., 1. - sqrt(d2) * invH);
          let wN = u * u * cs * cs;
          nAcc += o.n_sn.xyz * wN;
          bend += max(0., 1. - cs);
          nCnt += 1.;

          // Local albedo contrast for peripheral VRS object-space noise
          let lumJ = dot(o.col.rgb, vec3f(0.2126, 0.7152, 0.0722));
          albSum += lumJ;
          albSq += lumJ * lumJ;
          albCnt += 1.;

          // Resonant complex wave contribution at pMe for live phase lock
          let st = o.p_st.w;
          let sn = o.n_sn.w;
          let dn = dot(dv, o.n_sn.xyz);
          let arg = -(d2 - dn * dn) / max(2. * st * st, 1e-6) - (dn * dn) / max(2. * sn * sn, 1e-6);
          if (arg > -9.5) {
            let e = o.attr.y * exp(arg);
            let ph = K * dn;
            re += e * cos(ph);
            im += e * sin(ph);
            env += e;
          }
        }
      }
    }
  }

  let nSmooth = normalize(nAcc + vec3f(1e-8));
  // Re-orthogonalize tangent t1 to smoothed normal
  var t1 = me.tan_hot.xyz - nSmooth * dot(me.tan_hot.xyz, nSmooth);
  let tl = length(t1);
  if (tl > 1e-4) {
    t1 /= tl;
  } else {
    let ax = select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(nSmooth.x) > 0.85);
    t1 = normalize(cross(nSmooth, ax));
  }

  // Smooth flatness -> modest resonant sharpness (flat puddles crisp, curved droplets round)
  let curv = sqrt(max(0., 2. * bend) / max(nCnt, 1.));
  let sharp = 0.22 * (1. - sm(0.08, 0.30, curv));

  // Bounded live phase lock so zero-phase iso-surface stays tightly anchored to skin
  let phFix = clamp(-atan2(im, re), -0.65, 0.65);

  // Relative local albedo contrast (same formula as resonant/compute-engine.js csSharp)
  let mAlb = albSum / albCnt;
  let stdAlb = sqrt(max(0., albSq / albCnt - mAlb * mAlb));
  let relC = select(0., clamp(stdAlb / max(mAlb, 0.08), 0., 2.), albCnt > 2.5);

  pktsFinal[i] = MatterPkt(
    me.p_st,
    vec4f(nSmooth, me.n_sn.w),
    vec4f(phFix, me.attr.y, sharp, 0.),
    vec4f(me.col.rgb, relC),
    vec4f(t1, me.tan_hot.w)
  );
}
`;

// ============================================================ Unified Tile-Binned Wave-Packet Renderer

const RENDER_STRUCTS = /* wgsl */`
struct MatterPkt {
  p_st: vec4f,    // xyz: world pos, w: tangent sigma st (or vol radius)
  n_sn: vec4f,    // xyz: unit normal n, w: normal sigma sn (or vol opacity)
  attr: vec4f,    // x: phase, y: amp, z: sharp, w: kind (0=skin, 1=core, 2=mist, -1=inactive)
  col: vec4f,     // rgb: albedo/emissive, w: relC (albedo contrast)
  tan_hot: vec4f, // xyz: tangent t1, w: heat/thinness
};

struct CamU {
  pos_tanX: vec4f,   // xyz: camPos, w: tanHalfFovX
  right_tanY: vec4f, // xyz: camRight, w: tanHalfFovY
  up_near: vec4f,    // xyz: camUp, w: near
  fwd_far: vec4f,    // xyz: camFwd, w: far
  view: vec4f,       // x: w, y: h, z: tilesX, w: tilesY
  wave: vec4f,       // x: K, y: sharpScale, z: footMul (2.6), w: discMul (1.35)
  test: vec4f,       // x: thr (0.14), y: graze (0.012), z: agree (0.58), w: steep (0.04)
  opt: vec4f,        // x: nTotal, y: maxTileRefs, z: gateCos (0.20), w: shadowOn
  lightPos: vec4f,   // xyz: lightPos, w: bias
  lightRight: vec4f, // xyz: lightRight, w: lightTanX
  lightUp: vec4f,    // xyz: lightUp, w: lightTanY
  lightFwd: vec4f,   // xyz: lightFwd, w: shadowSoft
  mat: vec4f,        // x: rough, y: metal, z: coreGlow, w: edgeAA
  env: vec4f,        // x: floorY, y: wallRad, z: viewMode (0=lit, 1=heat, 2=debug), w: time
  fov: vec4f,        // xy: gazePx, z: ppd, w: pad
  vrs: vec4f,        // x: vrsOn (0/1), y: fill (0/1/2), z: ppd, w: skipR2Ecc
};

fn ellipsoidBounds(c: vec3f, nc: vec3f, rt: f32, rn: f32, tanX: f32, tanY: f32) -> vec4f {
  let rt2 = rt * rt;
  let d2 = rn * rn - rt2;
  let mxx = rt2 + d2 * nc.x * nc.x;
  let myy = rt2 + d2 * nc.y * nc.y;
  let mzz = rt2 + d2 * nc.z * nc.z;
  let mxz = d2 * nc.x * nc.z;
  let myz = d2 * nc.y * nc.z;
  let az = c.z * c.z - mzz;
  var x0 = -2.; var x1 = 2.; var y0 = -2.; var y1 = 2.;
  if (az > 1e-5) {
    let bx = c.x * c.z - mxz;
    let dx = sqrt(max(bx * bx - az * (c.x * c.x - mxx), 0.));
    x0 = (bx - dx) / (az * tanX);
    x1 = (bx + dx) / (az * tanX);
    let by = c.y * c.z - myz;
    let dy = sqrt(max(by * by - az * (c.y * c.y - myy), 0.));
    y0 = (by - dy) / (az * tanY);
    y1 = (by + dy) / (az * tanY);
  }
  return vec4f(x0, x1, y0, y1);
}
`;

// Clear tileCounts + visCount inside compute pass for clean batched timestamp queries.
export const SHADER_CLEAR_TILES = RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read_write> tileCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> visCount: array<u32>;

@compute @workgroup_size(64)
fn csClearTiles(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nTiles = u32(u.view.z) * u32(u.view.w);
  if (i < nTiles) { tileCounts[i] = 0u; }
  if (i < 4u) { visCount[i] = 0u; }
}
`;

// Project active packets (skin + volumetric core + rising mist) into 16x16 screen (or shadow) tiles.
// Storage buffers: 5 (pktsIn, projPkts, projBounds, visCount, tileCounts).
export const SHADER_PROJECT = (isShadow = false) => RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: CamU;
@group(0) @binding(1) var<storage, read> pktsIn: array<MatterPkt>;
@group(0) @binding(2) var<storage, read_write> projPkts: array<MatterPkt>;
@group(0) @binding(3) var<storage, read_write> projBounds: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> visCount: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> tileCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn csProject(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(u.opt.x)) { return; }
  let pk = pktsIn[gid];
  let kind = pk.attr.w;
  if (kind < -0.5) { return; }
  ${isShadow ? 'if (kind > 0.5) { return; }' : ''}

  let wp = pk.p_st.xyz;
  let wn = pk.n_sn.xyz;
  let st = pk.p_st.w;
  let sn = pk.n_sn.w;
  let isSkin = kind < 0.5;

  let rel = wp - u.pos_tanX.xyz;
  let cz = dot(rel, u.fwd_far.xyz);
  let rt = select(2.35 * st, u.wave.z * st, isSkin);
  let rn = select(2.35 * st, 3.0 * sn, isSkin);
  let rMax = max(rt, rn);
  if (cz + rMax <= u.up_near.w || cz - rMax >= u.fwd_far.w) { return; }

  // Backface cone cull for opaque skin packets (volumetric core & mist are omnidirectional)
  if (isSkin && dot(wn, rel) > rMax + 0.58 * length(rel)) { return; }

  let cx = dot(rel, u.right_tanY.xyz);
  let cy = dot(rel, u.up_near.xyz);
  let nc = vec3f(dot(wn, u.right_tanY.xyz), dot(wn, u.up_near.xyz), dot(wn, u.fwd_far.xyz));
  let ndc = ellipsoidBounds(vec3f(cx, cy, cz), nc, rt, rn, u.pos_tanX.w, u.right_tanY.w);
  if (ndc.y < -1. || ndc.x > 1. || ndc.w < -1. || ndc.z > 1.) { return; }

  let W = u.view.x;
  let H = u.view.y;
  let px0 = clamp(i32(floor((ndc.x * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let px1 = clamp(i32(floor((ndc.y * 0.5 + 0.5) * W)), 0, i32(W) - 1);
  let py0 = clamp(i32(floor((0.5 - ndc.w * 0.5) * H)), 0, i32(H) - 1);
  let py1 = clamp(i32(floor((0.5 - ndc.z * 0.5) * H)), 0, i32(H) - 1);
  let tx0 = u32(px0 >> 4); let tx1 = u32(px1 >> 4);
  let ty0 = u32(py0 >> 4); let ty1 = u32(py1 >> 4);

  let vid = atomicAdd(&visCount[0], 1u);
  if (isSkin) { atomicAdd(&visCount[1], 1u); }
  else if (kind < 1.5) { atomicAdd(&visCount[2], 1u); }
  else { atomicAdd(&visCount[3], 1u); }

  projPkts[vid] = pk;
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

// Screen-tile prefix scan (matches resonant/compute-engine.js).
// Storage buffers: 4.
export const SHADER_TILE_SCAN = RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> uScan: CamU;
@group(0) @binding(1) var<storage, read> scCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> tileOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> tileCursors: array<u32>;
@group(0) @binding(4) var<storage, read_write> statsBuf: array<u32>;

var<workgroup> shScan: array<u32, 256>;

@compute @workgroup_size(256)
fn csTileScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nTiles = u32(uScan.view.z) * u32(uScan.view.w);
  let per = (nTiles + 255u) / 256u;
  let lo = tid * per;
  let hi = min(lo + per, nTiles);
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
    statsBuf[0] = shScan[255];
  }
}
`;

// Scatter projected packet IDs into screen tiles.
// Storage buffers: 4.
export const SHADER_TILE_BIN = RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> uBin: CamU;
@group(0) @binding(1) var<storage, read> visCount: array<u32>;
@group(0) @binding(2) var<storage, read> binBounds: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> binCursors: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tilePkts: array<u32>;

@compute @workgroup_size(64)
fn csTileBin(@builtin(global_invocation_id) id: vec3u) {
  let vid = id.x;
  if (vid >= visCount[0]) { return; }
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

// Unified single-pass 16x16 tile resolve:
//   - Skin packets (kind == 0): exact resonant wave-packet interference (Round 0 disc, Round 1 wave sum + phase step, Round 2 confirm)
//   - Volumetric interior core (kind == 1) & rising vapour mist (kind == 2): analytical Gaussian ray integral in the SAME pass!
//   - Studio floor plane with dynamic wave-packet shadows + peripheral VRS (off / filter / vrs+noise).
// Storage buffers: 3 (rPkts, rOffsets, rTilePkts).
export const SHADER_RESOLVE = (isShadow = false) => RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> uR: CamU;
@group(0) @binding(1) var<storage, read> rPkts: array<MatterPkt>;
@group(0) @binding(2) var<storage, read> rOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> rTilePkts: array<u32>;
${isShadow
  ? '@group(0) @binding(4) var outShadow: texture_storage_2d<r32float, write>;'
  : '@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;\n@group(0) @binding(5) var shadowTex: texture_2d<f32>;'}

const BATCH = 64u;
var<workgroup> shPkts: array<MatterPkt, 64>;
var<workgroup> shAnyHit: atomic<u32>;
var<workgroup> shNeedR2: atomic<u32>;
var<workgroup> shMinT: atomic<u32>;
var<workgroup> shMaxT: atomic<u32>;
var<workgroup> shSlabCnt: atomic<u32>;
var<workgroup> shSlabVid: array<u32, 256>;
${!isShadow ? `
var<workgroup> shVolCnt: atomic<u32>;
var<workgroup> shVolVid: array<u32, 256>;
var<workgroup> shVolU: u32;
var<workgroup> shLeadCol: array<vec4f, 64>;
var<workgroup> shLeadPos: array<vec4f, 64>;
var<workgroup> shLeadNor: array<vec4f, 64>;
` : ''}
var<workgroup> shTStart: u32;
var<workgroup> shTEnd: u32;
var<workgroup> shHitU: u32;
var<workgroup> shR2U: u32;
var<workgroup> shSlabU: u32;

struct EvalRes { a: vec4f, n: vec3f, c: vec3f, t1: vec3f, hot: f32, rel: f32 };

fn evalSumAt(
  p: vec3f, isAct: bool, n0: vec3f,
  tStart: u32, tCount: u32, cachedInShared: bool, useSlab: bool, lid: u32,
  computeAttr: bool
) -> EvalRes {
  var re = 0.; var im = 0.; var grown = 0.; var env = 0.;
  var nSum = vec3f(0.); var cSum = vec3f(0.); var tSum = vec3f(0.);
  var hotSum = 0.; var relSum = 0.;
  let K = uR.wave.x;
  let shScale = uR.wave.y;
  let gateCos = uR.opt.z;
  let maxRefs = u32(uR.opt.y);

  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (!cachedInShared) {
      if (lid < cnt) {
        let vid = select(rTilePkts[min(tStart + base + lid, maxRefs - 1u)], shSlabVid[base + lid], useSlab);
        shPkts[lid] = rPkts[vid];
      }
      workgroupBarrier();
    }
    if (isAct) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        if (pk.attr.w > 0.5) { continue; }
        let q = p - pk.p_st.xyz;
        let st = pk.p_st.w;
        let sn = pk.n_sn.w;
        let d2 = dot(q, q);
        if (d2 > max(7.5 * st * st, 9.5 * sn * sn)) { continue; }
        let dn = dot(q, pk.n_sn.xyz);
        let it = 0.5 / max(st * st, 1e-6);
        let inn = 0.5 / max(sn * sn, 1e-6);
        let arg = -(d2 - dn * dn) * it - dn * dn * inn;
        if (arg < -11.5) { continue; }
        let a = pk.attr.y * exp(arg);
        if (a < 1e-5) { continue; }
        if (gateCos > -1. && dot(pk.n_sn.xyz, n0) < gateCos) { env += a; continue; }
        let w = select(a, a * min(exp(clamp(shScale * pk.attr.z * dn, -20., 20.)), 400.), abs(pk.attr.z) > 1e-4);
        let ph = K * dn + pk.attr.x;
        re += w * cos(ph);
        im += w * sin(ph);
        grown += w;
        env += a;
        nSum += w * pk.n_sn.xyz;
        if (computeAttr) {
          cSum += w * pk.col.rgb;
          tSum += w * pk.tan_hot.xyz;
          hotSum += w * pk.tan_hot.w;
          relSum += w * pk.col.w;
        }
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }
  return EvalRes(vec4f(re, im, grown, env), nSum, cSum, tSum, hotSum, relSum);
}

${!isShadow ? `
const VRS_ZERO_A: f32 = 127. / 255.;

fn skyCol(d: vec3f) -> vec3f {
  let g = smoothstep(-0.25, 0.72, d.y);
  let base = mix(vec3f(0.035, 0.042, 0.058), vec3f(0.28, 0.36, 0.52), g);
  let lampDir = normalize(uR.lightPos.xyz);
  let sun = pow(max(dot(d, lampDir), 1e-6), 42.) * vec3f(1.3, 1.15, 0.95);
  return base + sun;
}

fn shadowTap(uv: vec2f, d: f32, shRes: f32) -> f32 {
  let tc = clamp(vec2i(floor(uv * shRes)), vec2i(0), vec2i(i32(shRes) - 1));
  return f32(textureLoad(shadowTex, tc, 0).x < d);
}

fn sampleShadow(p: vec3f, facing: f32, px: vec2f) -> f32 {
  if (uR.opt.w < 0.5) { return 0.; }
  let rel = p - uR.lightPos.xyz;
  let lz = dot(rel, uR.lightFwd.xyz);
  if (lz <= 0.1) { return 0.; }
  let ndcX = dot(rel, uR.lightRight.xyz) / (lz * uR.lightRight.w);
  let ndcY = dot(rel, uR.lightUp.xyz) / (lz * uR.lightUp.w);
  if (abs(ndcX) > 0.98 || abs(ndcY) > 0.98) { return 0.; }
  let uv = vec2f(ndcX * 0.5 + 0.5, 0.5 - ndcY * 0.5);
  let shRes = f32(textureDimensions(shadowTex).x);
  let invRes = 1. / shRes;
  let d = length(rel) - uR.lightPos.w * min(1. / max(facing, 0.08), 2.2);
  let soft = uR.lightFwd.w;
  if (soft <= 0.001) {
    let q = uv * shRes - 0.5; let f = fract(q); let b = (floor(q) + 0.5) * invRes;
    let a0 = shadowTap(b, d, shRes); let a1 = shadowTap(b + vec2f(invRes, 0.), d, shRes);
    let a2 = shadowTap(b + vec2f(0., invRes), d, shRes); let a3 = shadowTap(b + vec2f(invRes, invRes), d, shRes);
    return mix(mix(a0, a1, f.x), mix(a2, a3, f.x), f.y);
  }
  let turn = 6.28318 * fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
  let rad = soft * invRes;
  var sh = 0.;
  for (var i = 0; i < 8; i++) {
    let ang = turn + f32(i) * 2.39996;
    let off = rad * sqrt((f32(i) + 0.5) / 8.) * vec2f(cos(ang), sin(ang));
    sh += shadowTap(uv + off, d, shRes);
  }
  return sh * 0.125;
}

fn shadeSkin(p: vec3f, nIn: vec3f, baseCol: vec3f, hot: f32, rd: vec3f, px: vec2f) -> vec3f {
  var n = nIn;
  if (dot(n, rd) > 0.) { n = -n; }
  let L = normalize(uR.lightPos.xyz - p);
  let lit = 1. - sampleShadow(p, dot(n, L), px);
  let rough = clamp(uR.mat.x, 0.07, 0.95);
  let metal = uR.mat.y;
  let V = -rd;
  let Hh = normalize(L + V);
  let nl = max(dot(n, L), 0.);
  let nv = max(dot(n, V), 1e-3);
  let nh = max(dot(n, Hh), 0.);
  let vh = max(dot(V, Hh), 0.);
  let a2 = rough * rough * rough * rough;
  let dd = nh * nh * (a2 - 1.) + 1.;
  let kk = rough * rough * 0.5;
  let F0 = mix(vec3f(0.045), baseCol, metal);
  let omv = max(1. - vh, 0.);
  let omv5 = (omv * omv) * (omv * omv) * omv;
  let fres = F0 + (1. - F0) * omv5;
  let spec = min(a2 / (3.14159 * dd * dd) / ((nl * (1. - kk) + kk) * (nv * (1. - kk) + kk) * 4. + 1e-4), 14.) * fres;
  let omn = max(1. - nv, 0.);
  let omn5 = (omn * omn) * (omn * omn) * omn;
  let envRefl = skyCol(reflect(rd, n)) * (F0 + (max(vec3f(1. - rough), F0) - F0) * omn5) * (1. - 0.65 * rough);

  // Studio fill + hemisphere ambient
  let fillL = normalize(vec3f(-2.2, 1.4, -1.6) - p);
  let fill = max(dot(n, fillL), 0.) * vec3f(0.18, 0.24, 0.34);
  let amb = mix(vec3f(0.08, 0.09, 0.12), vec3f(0.22, 0.26, 0.34), n.y * 0.5 + 0.5);

  var col = baseCol * (1. - metal) * (vec3f(1.35 * lit * nl) + fill + amb) + lit * nl * spec + envRefl;

  // Subsurface warm core glow shining through thin necks and heated skin when core is active
  if (uR.mat.z > 0.01) {
    let rim = omn * omn;
    let sss = uR.mat.z * (0.20 + 0.80 * hot) * (0.35 + 0.65 * rim);
    col += mix(vec3f(1.2, 0.28, 0.06), vec3f(1.8, 0.72, 0.20), hot) * sss * 0.62;
  }
  return col;
}

fn shadeFloor(p: vec3f, rd: vec3f, px: vec2f) -> vec3f {
  let r = length(p.xz);
  let wall = uR.env.y;
  let L = normalize(uR.lightPos.xyz - p);
  let sh = sampleShadow(p, max(L.y, 0.1), px);
  let lit = 1. - 0.78 * sh;

  // Clean subtle studio dish with concentric scale rings & faint Cartesian grid
  let gx = abs(fract(p.x * 2. + 0.5) - 0.5);
  let gz = abs(fract(p.z * 2. + 0.5) - 0.5);
  let gridLine = 1. - smoothstep(0.012, 0.024, min(gx, gz));
  let rimRing = 1. - smoothstep(0.0, 0.035, abs(r - wall));
  let dish = 1. - smoothstep(wall - 0.15, wall + 0.65, r);
  var base = mix(vec3f(0.028, 0.032, 0.042), vec3f(0.115, 0.125, 0.148), dish);
  base = mix(base, vec3f(0.19, 0.21, 0.25), gridLine * 0.35 * dish);
  base = mix(base, vec3f(0.32, 0.44, 0.48), rimRing * 0.55);

  // Subtle floor specular + warm glow bounce near center when glowing core is on
  let V = -rd;
  let Hh = normalize(L + V);
  let spec = pow(max(Hh.y, 1e-6), 28.) * 0.12 * lit * dish;
  let coreBounce = uR.mat.z * exp(-r * r * 2.2) * vec3f(0.22, 0.08, 0.03);
  return base * (0.28 + 0.92 * lit * max(L.y, 0.)) + vec3f(spec) + coreBounce;
}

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
}

fn tonemapDither(c: vec3f, px: vec2f) -> vec3f {
  let dither = fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715)))) - 0.5;
  let mapped = 1. - exp(-max(c, vec3f(0.)) * 1.15);
  return clamp(pow(mapped, vec3f(1. / 2.2)) + dither / 255., vec3f(0.), vec3f(1.));
}
` : ''}

@compute @workgroup_size(16, 16)
fn csMain(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid2: vec3u
) {
  let lid = lid2.y * 16u + lid2.x;
  let px = wid.xy * 16u + lid2.xy;
  let W = u32(uR.view.x);
  let H = u32(uR.view.y);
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
    ${!isShadow ? 'atomicStore(&shVolCnt, 0u);' : ''}
  }
  let tStart = workgroupUniformLoad(&shTStart);
  let tEnd = workgroupUniformLoad(&shTEnd);
  let tCount = select(0u, tEnd - tStart, tEnd > tStart);

  ${!isShadow ? `
  // View mode 1: Tile Density Heatmap
  if (uR.env.z > 0.5 && uR.env.z < 1.5) {
    if (inBounds) {
      let heat = clamp(f32(tCount) / 96., 0., 1.);
      let c = mix(vec3f(0.03, 0.05, 0.12), mix(vec3f(0.1, 0.72, 0.45), vec3f(1., 0.25, 0.1), clamp(heat * 2. - 1., 0., 1.)), min(heat * 2., 1.));
      textureStore(outTex, vec2i(px), vec4f(c, 1.));
    }
    return;
  }

  let tileCtr = vec2f(wid.xy * 16u) + vec2f(8.);
  let tileEcc = length(tileCtr - uR.fov.xy) / max(uR.vrs.z, 1e-3);
  let b = select(1u, select(select(8u, 4u, tileEcc < 10.), 2u, tileEcc < 5.), uR.vrs.x > 0.5 && tileEcc >= 2.);
  let grid = 16u / b;
  let nLeaders = grid * grid;
  let isLeader = (b == 1u) || (lid < nLeaders);
  let workLocal = select(vec2u((lid % grid) * b + (b >> 1u), (lid / grid) * b + (b >> 1u)), lid2.xy, b == 1u);
  let workPx = select(min(wid.xy * 16u + workLocal, vec2u(W - 1u, H - 1u)), px, b == 1u);
  let workInBounds = select(isLeader, inBounds, b == 1u);
  let skipR2 = uR.vrs.w > 0. && tileEcc >= uR.vrs.w;
  ` : 'let workPx = px; let workInBounds = inBounds;'}

  let ro = uR.pos_tanX.xyz;
  let uv = (vec2f(workPx) + 0.5) / uR.view.xy;
  let ndc = vec2f(uv.x * 2. - 1., 1. - uv.y * 2.);
  let rd = normalize(uR.fwd_far.xyz + ndc.x * uR.pos_tanX.w * uR.right_tanY.xyz + ndc.y * uR.right_tanY.w * uR.up_near.xyz);

  ${!isShadow ? `
  // Analytic floor intersection (y = floorY)
  var tFloor = 1e9;
  let floorY = uR.env.x;
  if (rd.y < -1e-4 && ro.y > floorY) {
    let tf = (floorY - ro.y) / rd.y;
    if (tf > uR.up_near.w && tf < uR.fwd_far.w) {
      let fp = ro + rd * tf;
      if (dot(fp.xz, fp.xz) < (uR.env.y + 1.2) * (uR.env.y + 1.2)) {
        tFloor = tf;
      }
    }
  }
  ` : ''}

  // Fast empty-tile path (uniform branch)
  if (tCount == 0u) {
    ${isShadow
      ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
      : `if (b == 1u) {
      if (inBounds) {
        let c0 = select(skyCol(rd) * 0.45, shadeFloor(ro + rd * tFloor, rd, vec2f(px)), tFloor < 1e8);
        textureStore(outTex, vec2i(px), vec4f(tonemapDither(c0, vec2f(px)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = select(skyCol(rd) * 0.45, shadeFloor(ro + rd * tFloor, rd, vec2f(workPx)), tFloor < 1e8);
        shLeadCol[lid] = vec4f(tonemapDither(c0, vec2f(workPx)), 0.);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(shLeadCol[lIdx].rgb, select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }`}
    return;
  }

  let cachedInShared = tCount <= BATCH;
  var t0 = 1e9;
  var hit0 = false;
  var n0 = vec3f(0., 1., 0.);
  let discMul = uR.wave.w;
  let visFace = ${isShadow ? '0.004' : 'max(0.004, 0.35 * uR.test.y)'};
  let maxRefs = u32(uR.opt.y);

  // Round 0: Nearest skin zero-phase disc + collect volumetric packet indices (core/mist) in this tile
  for (var base = 0u; base < tCount; base += BATCH) {
    let cnt = min(BATCH, tCount - base);
    if (lid < cnt) {
      let slot = min(tStart + base + lid, maxRefs - 1u);
      let vid = rTilePkts[slot];
      let pkL = rPkts[vid];
      shPkts[lid] = pkL;
      ${!isShadow ? `if (pkL.attr.w > 0.5) {
        let vs = atomicAdd(&shVolCnt, 1u);
        if (vs < 256u) { shVolVid[vs] = vid; }
      }` : ''}
    }
    workgroupBarrier();
    if (workInBounds) {
      for (var k = 0u; k < cnt; k++) {
        let pk = shPkts[k];
        if (pk.attr.w > 0.5) { continue; }
        let wn = pk.n_sn.xyz;
        let dn = dot(rd, wn);
        if (dn >= -visFace) { continue; }
        let discC = pk.p_st.xyz - wn * (pk.attr.x / uR.wave.x);
        let t = dot(discC - ro, wn) / dn;
        if (t <= uR.up_near.w || t >= t0) { continue; }
        let dv = ro + rd * t - discC;
        let r = discMul * pk.p_st.w;
        if (dot(dv, dv) > r * r) { continue; }
        t0 = t;
        hit0 = true;
        n0 = wn;
      }
    }
    if (!cachedInShared) { workgroupBarrier(); }
  }

  if (workInBounds && hit0) {
    atomicStore(&shAnyHit, 1u);
    let tb = bitcast<u32>(t0);
    atomicMin(&shMinT, tb);
    atomicMax(&shMaxT, tb);
  }
  workgroupBarrier();
  if (lid == 0u) {
    shHitU = atomicLoad(&shAnyHit);
    ${!isShadow ? 'shVolU = min(atomicLoad(&shVolCnt), 256u);' : ''}
  }
  let anyOp = workgroupUniformLoad(&shHitU) > 0u;
  ${!isShadow ? 'let volCnt = workgroupUniformLoad(&shVolU); let anyVol = volCnt > 0u;' : 'let anyVol = false;'}

  if (!anyOp && !anyVol) {
    ${isShadow
      ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(6e4, 0., 0., 0.)); }'
      : `if (b == 1u) {
      if (inBounds) {
        let c0 = select(skyCol(rd) * 0.45, shadeFloor(ro + rd * tFloor, rd, vec2f(px)), tFloor < 1e8);
        textureStore(outTex, vec2i(px), vec4f(tonemapDither(c0, vec2f(px)), 1.));
      }
    } else {
      if (isLeader) {
        let c0 = select(skyCol(rd) * 0.45, shadeFloor(ro + rd * tFloor, rd, vec2f(workPx)), tFloor < 1e8);
        shLeadCol[lid] = vec4f(tonemapDither(c0, vec2f(workPx)), 0.);
      }
      workgroupBarrier();
      if (inBounds) {
        let lIdx = (lid2.y / b) * grid + (lid2.x / b);
        textureStore(outTex, vec2i(px), vec4f(shLeadCol[lIdx].rgb, select(1., VRS_ZERO_A, uR.vrs.y > 1.5)));
      }
    }`}
    return;
  }

  // Front-slab compaction when tile list exceeds BATCH
  let K = uR.wave.x;
  var effCached = cachedInShared;
  var effCount = tCount;
  var useSlab = false;
  if (anyOp && !cachedInShared) {
    let tileMinT = bitcast<f32>(atomicLoad(&shMinT));
    let tileMaxT = bitcast<f32>(atomicLoad(&shMaxT));
    let maxShift = 10.0 / K;
    for (var off = lid; off < tCount; off += 256u) {
      let vid = rTilePkts[min(tStart + off, maxRefs - 1u)];
      let pk = rPkts[vid];
      if (pk.attr.w > 0.5) { continue; }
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
          shPkts[lid] = rPkts[shSlabVid[lid]];
        }
        workgroupBarrier();
        effCached = true;
      }
    }
  }

  var tHit = ${isShadow ? '6e4' : 'tFloor'};
  var drawnSkin = false;
  ${!isShadow ? `
  var colOut = select(skyCol(rd) * 0.45, shadeFloor(ro + rd * tFloor, rd, vec2f(workPx)), tFloor < 1e8);
  var pSurf = select(ro + rd * 20., ro + rd * tFloor, tFloor < 1e8);
  var nSurf = select(-rd, vec3f(0., 1., 0.), tFloor < 1e8);
  var relSurf = 0.;
  var skinCov = 0.;
  ` : ''}

  // Round 1 & Round 2: Exact resonant wave-packet interference on liquid-clay skin
  if (anyOp) {
    let s1 = evalSumAt(ro + rd * t0, workInBounds && hit0, n0, tStart, effCount, effCached, useSlab, lid, ${isShadow ? 'false' : 'true'});
    var t1 = t0;
    var ok1 = false;
    var conv = false;
    if (workInBounds && hit0) {
      let A = s1.a;
      let B = s1.n;
      let norm = A.w / max(A.z, 1e-20);
      let len1 = length(A.xy);
      let str1 = len1 * norm;
      let th1 = atan2(A.y, A.x);
      let n1 = normalize(B + vec3f(1e-12));
      ok1 = str1 >= 0.45 * uR.test.x && dot(rd, n1) <= -${isShadow ? '0.25' : '0.45'} * uR.test.y;
      let slope = min(dot(rd, n1), -uR.test.w);
      let lim = 3.14159 / K / max(-slope, 0.25);
      t1 = t0 - clamp((th1 / K) / slope, -lim, lim);
      conv = ok1 && ${isShadow
        ? 'str1 >= uR.test.x && abs(th1) <= 0.35 && dot(rd, n1) <= -0.05'
        : 'str1 >= uR.test.x * 1.25 && abs(th1) <= 0.16 && dot(rd, n1) <= -max(uR.test.y * 1.6, 0.12)'};
      if (ok1 && !conv) { atomicStore(&shNeedR2, 1u); }
    }
    workgroupBarrier();
    if (lid == 0u) { shR2U = atomicLoad(&shNeedR2); }
    let needR2 = ${!isShadow ? '!skipR2 && ' : ''}workgroupUniformLoad(&shR2U) > 0u;
    var s2 = s1;
    if (needR2) {
      let s2n = evalSumAt(ro + rd * t1, workInBounds && ok1 && !conv, n0, tStart, effCount, effCached, useSlab, lid, ${isShadow ? 'false' : 'true'});
      if (!conv) { s2 = s2n; }
    }
    if (workInBounds && ok1) {
      let A2 = s2.a;
      let B2 = s2.n;
      let norm2 = A2.w / max(A2.z, 1e-20);
      let len2 = length(A2.xy);
      let str2 = len2 * norm2;
      let th2 = atan2(A2.y, A2.x);
      let n2 = normalize(B2 + vec3f(1e-12));
      let convUse = ${!isShadow ? 'conv || skipR2' : 'conv'};
      let ok = convUse || (str2 >= uR.test.x && abs(th2) <= uR.test.z && dot(rd, n2) <= -${isShadow ? '0.25 * ' : ''}uR.test.y);
      let slope2 = min(dot(rd, n2), -uR.test.w);
      let lim2 = 3.14159 / K / max(-slope2, 0.25);
      let t = select(t1 - clamp((th2 / K) / slope2, -lim2, lim2), t1, convUse);
      ${isShadow ? `if (ok) { tHit = t; drawnSkin = true; }` : `
      if (t < tFloor) {
        let cStr = smoothstep(0.55 * uR.test.x, 1.15 * uR.test.x, str2);
        let cGrz = smoothstep(0.40 * uR.test.y, 1.50 * uR.test.y, -dot(rd, n2));
        let cPh = select(1. - smoothstep(0.65 * uR.test.z, 1.15 * uR.test.z, abs(th2)), 1., convUse);
        let cov = select(f32(ok), select(0., cStr * cGrz * cPh, dot(B2, B2) > 1e-12), uR.mat.w > 0.5);
        if (cov > 0.01) {
          let pHit = ro + rd * t;
          let invW = 1. / max(A2.z, 1e-20);
          let baseCol = s2.c * invW;
          let hot = clamp(s2.hot * invW, 0., 1.);
          var skinCol = vec3f(0.);
          if (uR.env.z > 1.5) {
            // Debug mode 2: normal + live phase coherence + hotness visualization
            skinCol = n2 * 0.45 + 0.5 + vec3f(0.35 * hot, 0., 0.25 * clamp(abs(th2), 0., 1.));
          } else {
            skinCol = shadeSkin(pHit, n2, baseCol, hot, rd, vec2f(workPx));
          }
          colOut = mix(colOut, skinCol, cov);
          tHit = t;
          drawnSkin = true;
          skinCov = cov;
          pSurf = pHit;
          nSurf = select(n2, -n2, dot(n2, rd) > 0.);
          relSurf = s2.rel * invW;
        }
      }`}
    }
  }

  ${isShadow
    ? 'if (inBounds) { textureStore(outShadow, vec2i(px), vec4f(select(6e4, tHit, drawnSkin), 0., 0., 0.)); } return;'
    : `
  // Unified Volumetric Pass (SAME tile pass, SAME packet buffer):
  //   - kind == 1: Glowing interior core packets (Beer-Lambert subsurface transmission through skin!)
  //   - kind == 2: Rising vapour / mist packets (order-independent emission-absorption in front of opaque hit)
  if (anyVol) {
    workgroupBarrier();
    var coreGlow = vec3f(0.);
    var mistTau = 0.;
    var mistRad = vec3f(0.);
    let tOpaque = min(tHit, tFloor);
    let coreStr = uR.mat.z;

    for (var base = 0u; base < volCnt; base += BATCH) {
      let cnt = min(BATCH, volCnt - base);
      if (lid < cnt) {
        shPkts[lid] = rPkts[shVolVid[base + lid]];
      }
      workgroupBarrier();
      if (workInBounds) {
        for (var k = 0u; k < cnt; k++) {
          let pk = shPkts[k];
          let rel = pk.p_st.xyz - ro;
          let tc = dot(rel, rd);
          let rad = pk.p_st.w;
          if (tc < uR.up_near.w - rad) { continue; }
          let b2 = max(dot(rel, rel) - tc * tc, 0.);
          // Compact radial window hitting exact 0 at 2.25*rad (< 2.35*rad tile projection bound) -> zero tile edges!
          let rNorm = b2 / max(rad * rad * 5.0625, 1e-6);
          if (rNorm >= 1.) { continue; }
          let win = (1. - rNorm) * (1. - rNorm);
          let inv2s2 = 0.5 / max(rad * rad, 1e-6);
          let g = exp(-b2 * inv2s2) * win;

          if (pk.attr.w < 1.5) {
            // Glowing interior core (kind == 1)
            if (coreStr > 0.01 && drawnSkin && tc > tHit - 0.12 && tc < tHit + 0.72) {
              let depthIn = max(tc - tHit, 0.);
              let trans = exp(-depthIn * 4.5) * pk.n_sn.w * g * coreStr;
              coreGlow += pk.col.rgb * trans * 0.08;
            }
          } else {
            // Rising vapour / mist (kind == 2) in front of opaque geometry (wispy translucent steam)
            if (tc < tOpaque + rad) {
              let softZ = 1. - smoothstep(tOpaque - rad * 0.5, tOpaque + rad, tc);
              let dTau = pk.n_sn.w * g * softZ * 0.14;
              mistTau += dTau;
              mistRad += pk.col.rgb * dTau;
            }
          }
        }
      }
      workgroupBarrier();
    }
    if (workInBounds) {
      if (drawnSkin) {
        colOut += coreGlow * skinCov;
      }
      if (mistTau > 1e-4) {
        let clear = exp(-mistTau);
        let avgMist = mistRad / mistTau;
        colOut = colOut * clear + avgMist * (1. - clear);
      }
    }
  }

  // Output & Peripheral VRS (matches resonant/compute-engine.js vrsOn / fill 0,1,2)
  if (b == 1u) {
    if (inBounds) {
      textureStore(outTex, vec2i(px), vec4f(tonemapDither(colOut, vec2f(px)), 1.));
    }
    return;
  }
  if (isLeader) {
    let outRgb = tonemapDither(colOut, vec2f(workPx));
    let lum = dot(outRgb, vec3f(0.2126, 0.7152, 0.0722));
    let bScale = select(select(0., 0.75, b == 4u), 1., b >= 8u);
    let leadSigma = select(0., clamp((lum / 2.2) * relSurf * bScale, 0., 0.18), drawnSkin && b >= 4u);
    shLeadCol[lid] = vec4f(outRgb, select(0., 1., drawnSkin));
    shLeadPos[lid] = vec4f(pSurf, tHit);
    shLeadNor[lid] = vec4f(nSurf, leadSigma);
  }
  workgroupBarrier();
  if (!inBounds) { return; }
  let lIdx = (lid2.y / b) * grid + (lid2.x / b);
  let leadC = shLeadCol[lIdx];
  var outA = 1.;
  if (uR.vrs.y > 1.5) {
    var dNoise = 0.;
    let sigma = shLeadNor[lIdx].w;
    if (b >= 4u && sigma > 1e-4 && leadC.w > 0.5) {
      let pUv = (vec2f(px) + 0.5) / uR.view.xy;
      let pNdc = vec2f(pUv.x * 2. - 1., 1. - pUv.y * 2.);
      let pRd = normalize(uR.fwd_far.xyz + pNdc.x * uR.pos_tanX.w * uR.right_tanY.xyz + pNdc.y * uR.right_tanY.w * uR.up_near.xyz);
      let lPos = shLeadPos[lIdx];
      let lNor = shLeadNor[lIdx].xyz;
      let denom = dot(pRd, lNor);
      let tPlane = select(lPos.w, clamp(dot(lPos.xyz - ro, lNor) / denom, lPos.w * 0.5, lPos.w * 1.5), abs(denom) > 0.08);
      let pPix = ro + pRd * tPlane;
      let pxW = tPlane * (2. * uR.right_tanY.w / uR.view.y);
      let cellW = max(pxW * 0.5 * f32(b), 1e-4);
      let lv = log2(cellW);
      let lv0 = floor(lv);
      let fLv = lv - lv0;
      let s0 = exp2(-lv0);
      let n0v = vrsNoise3(pPix * s0);
      let n1v = vrsNoise3(pPix * (s0 * 0.5));
      let w0 = 1. - fLv; let w1 = fLv;
      let nVal = (w0 * n0v + w1 * n1v) / sqrt(w0 * w0 + w1 * w1);
      dNoise = clamp(sigma * nVal, -0.49, 0.49);
    }
    outA = clamp(VRS_ZERO_A + dNoise, 0., 1.);
  }
  textureStore(outTex, vec2i(px), vec4f(leadC.rgb, outA));
  `}
}
`;

// Fullscreen blit pass with peripheral VRS leader interpolation + object-space packet noise reconstruction.
export const SHADER_BLIT = RENDER_STRUCTS + /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> uB: CamU;
const VRS_ZERO_A: f32 = 127. / 255.;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let ip = vec2i(p.xy);
  let cur = textureLoad(src, ip, 0);
  if (uB.vrs.x < 0.5 || uB.vrs.y < 0.5) { return vec4f(cur.rgb, 1.); }
  let tileCtr = floor(p.xy / 16.) * 16. + vec2f(8.);
  let ecc = length(tileCtr - uB.fov.xy) / max(uB.vrs.z, 1e-3);
  if (ecc < 2.) { return vec4f(cur.rgb, 1.); }
  let b = select(select(8., 4., ecc < 10.), 2., ecc < 5.);
  let dims = vec2i(textureDimensions(src)) - vec2i(1);
  let halfB = 0.5 * b;
  let f = (p.xy - vec2f(halfB + 0.5)) / b;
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
  if (uB.vrs.y > 1.5) {
    rgb = clamp(rgb + vec3f(cur.a - VRS_ZERO_A), vec3f(0.), vec3f(1.));
  }
  return vec4f(rgb, 1.);
}
`;
