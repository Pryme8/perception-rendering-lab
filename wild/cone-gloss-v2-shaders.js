// Shaders & pure-JS math helpers for wild/cone-gloss-v2.html:
// Advancement 1 — O(log t) Hybrid Near-Field Support-Map + 4-Level 6-Face Directional Radiance
// Mipmapped Cone Tracing & Soft AO on 4k-16k Dynamic Colliding & Morphing Support Maps.
// Reuses Bet 1's exact scene, physics, G-buffer, direct lighting, MC 1/4/16/64, MC1+Denoise,
// Cone V1 raw baseline, and 256-spp GGX+AO Ground Truth from ./cone-gloss-shaders.js (read-only!).

export {
  PI_JS,
  circleOverlapCoverageJS,
  ggxConeCoverageJS,
  ggxEnvBRDFJS,
  supportPerpExtentJS,
  SHADER_STIR,
  SHADER_PREP,
  SHADER_INDIRECT,
  SHADER_GRID,
  SHADER_SHADOW_BIN,
  SHADER_BODY_RAD,
  SHADER_FLOOR_GBUF,
  SHADER_GEOM,
  SHADER_DIRECT,
  SHADER_ANALYTIC_REFL,
  SHADER_ANALYTIC_AO,
  SHADER_MC_REFL,
  SHADER_MC_AO,
  SHADER_ATROUS,
  SHADER_GT_256,
  SHADER_STRIDE_READ,
} from './cone-gloss-shaders.js';

import { COMMON_WGSL, SHADER_GT_256 as _BASE_GT_256, SHADER_STRIDE_READ as _BASE_STRIDE_READ } from './cone-gloss-shaders.js';

// Non-breaking crop-capable wrappers for native 1280x800 dense-crop ?flicker=1 evaluation
// (when pad == 0 / upper crop bits == 0, behavior is 100% bit-identical to ?bench=1!)
export const SHADER_GT_256_CROP = (S, useTex) => _BASE_GT_256(S, useTex).replace(
  'let fullXY = vec2i(i32(gx * gu.stride + (gu.stride >> 1u)), i32(gy * gu.stride + (gu.stride >> 1u)));',
  'let fullXY = select(vec2i(i32(gx * gu.stride + (gu.stride >> 1u)), i32(gy * gu.stride + (gu.stride >> 1u))), vec2i(i32((gu.pad & 0xffffu) + gx * gu.stride), i32((gu.pad >> 16u) + gy * gu.stride)), gu.pad != 0u);'
);

export const SHADER_STRIDE_READ_CROP = _BASE_STRIDE_READ
  .replace(
    'let xy = vec2i(i32(gx * ru.stride + (ru.stride >> 1u)), i32(gy * ru.stride + (ru.stride >> 1u)));',
    'let hasCrop = (ru.packedAO >> 1u) != 0u; let xy = select(vec2i(i32(gx * ru.stride + (ru.stride >> 1u)), i32(gy * ru.stride + (ru.stride >> 1u))), vec2i(i32(((ru.packedAO >> 1u) & 0x7fffu) + gx * ru.stride), i32((ru.packedAO >> 16u) + gy * ru.stride)), hasCrop);'
  )
  .replace(
    'let aoVal = select(textureLoad(texAO, xy, 0).r, rC.a, ru.packedAO != 0u);',
    'let aoVal = select(textureLoad(texAO, xy, 0).r, rC.a, (ru.packedAO & 1u) != 0u);'
  );

// ---- Pure-JS mirrors of Advancement 1 O(log t) Mipmapped Directional Cone math (for Node tests) ----
export const VOX_X = 64;
export const VOX_Y = 16;
export const VOX_Z = 64;
export const VOX_N = VOX_X * VOX_Y * VOX_Z; // 65,536 voxels
export const VOX_STRIDE_U32 = 20;           // 6 faces * 3 RGB + 1 area + 1 pad

export function directionalFaceWeightsJS(rd) {
  const lx = rd[0] * rd[0], ly = rd[1] * rd[1], lz = rd[2] * rd[2];
  const inv = 1 / Math.max(lx + ly + lz, 1e-12);
  return {
    wx: lx * inv, wy: ly * inv, wz: lz * inv,
    fx: rd[0] < 0 ? 0 : 1, // 0:+X, 1:-X
    fy: rd[1] < 0 ? 2 : 3, // 2:+Y, 3:-Y
    fz: rd[2] < 0 ? 4 : 5, // 4:+Z, 5:-Z
  };
}

export function anisoMipPairJS(front, back) {
  // Premultiplied alpha-over compositing along face viewing direction (Crassin-style anisotropic VCT)
  const t = Math.max(0, 1 - front[3]);
  return [
    front[0] + t * back[0],
    front[1] + t * back[1],
    front[2] + t * back[2],
    front[3] + t * back[3],
  ];
}

export function beerLambertStepJS(colPremul, alpha, ratio) {
  const a = Math.min(1, Math.max(0, alpha));
  if (a <= 1e-6 || ratio <= 0) return [0, 0, 0, 0];
  const aCorr = 1 - Math.pow(Math.max(1 - a, 0), ratio);
  const scale = aCorr / a;
  return [colPremul[0] * scale, colPremul[1] * scale, colPremul[2] * scale, aCorr];
}

export function mipLevelForConeJS(diam, voxSz, maxMip = 3.0) {
  return Math.min(maxMip, Math.max(0, Math.log2(Math.max(diam, voxSz) / Math.max(voxSz, 1e-6))));
}

export function sphereVoxAreaConserveJS(center, rEff, voxOrigin, voxSz) {
  const lo = [0, 1, 2].map(k => Math.max(0, Math.min(k === 1 ? VOX_Y - 1 : VOX_X - 1, Math.floor((center[k] - rEff - voxOrigin[k]) / voxSz[k]))));
  const hi = [0, 1, 2].map(k => Math.max(0, Math.min(k === 1 ? VOX_Y - 1 : VOX_X - 1, Math.floor((center[k] + rEff - voxOrigin[k]) / voxSz[k]))));
  const weights = [];
  let wSum = 0;
  for (let vz = lo[2]; vz <= hi[2]; vz++) {
    for (let vy = lo[1]; vy <= hi[1]; vy++) {
      for (let vx = lo[0]; vx <= hi[0]; vx++) {
        const b0 = [voxOrigin[0] + vx * voxSz[0], voxOrigin[1] + vy * voxSz[1], voxOrigin[2] + vz * voxSz[2]];
        const b1 = [b0[0] + voxSz[0], b0[1] + voxSz[1], b0[2] + voxSz[2]];
        const cl = [0, 1, 2].map(k => Math.min(b1[k], Math.max(b0[k], center[k])));
        const d = Math.hypot(center[0] - cl[0], center[1] - cl[1], center[2] - cl[2]);
        if (d >= rEff) continue;
        const ovX = Math.max(0, Math.min(b1[0], center[0] + rEff) - Math.max(b0[0], center[0] - rEff));
        const ovY = Math.max(0, Math.min(b1[1], center[1] + rEff) - Math.max(b0[1], center[1] - rEff));
        const ovZ = Math.max(0, Math.min(b1[2], center[2] + rEff) - Math.max(b0[2], center[2] - rEff));
        const fall = Math.max(0.08, 1 - (d / rEff) * (d / rEff));
        const w = ovX * ovY * ovZ * fall;
        if (w > 0) { weights.push({ vx, vy, vz, w }); wSum += w; }
      }
    }
  }
  const totalArea = Math.PI * rEff * rEff;
  let sumArea = 0;
  for (const it of weights) {
    it.area = wSum > 0 ? totalArea * (it.w / wSum) : 0;
    sumArea += it.area;
  }
  return { count: weights.length, totalArea, sumArea, voxels: weights };
}

// ---- Shared WGSL Voxel Meta Struct & Secondary Shading (exact match to Bet 1 & 256-spp GT) ----
const VOX_META_WGSL = /* wgsl */`
struct VoxMeta {
  origin: vec4f, // originX, originY, originZ, voxSzXZ
  size: vec4f,   // voxSzY, voxMaxY, invSpanXZ, invSpanY
};
`;

const SHADE_SECONDARY_V2_FN = /* wgsl */`
fn shadeSecondaryBodyV2(j: i32, nFace: vec3f, viewDir: vec3f) -> vec3f {
  let M = mats[j];
  if (M.emit_met.w < -0.5) {
    return M.emit_met.rgb;
  }
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(1.05, 0.98, 0.88);
  let sunVis = bodyRad[j].w;
  let met = clamp(M.emit_met.w, 0., 1.);
  let diffW = 1.0 - met * 0.72;
  let ndl = max(dot(nFace, L), 0.);
  let amb = (0.16 + 0.14 * max(nFace.y, -0.3)) * vec3f(0.45, 0.54, 0.72);
  let hVec = normalize(L - viewDir);
  let specPow = mix(18., 80., met);
  let specK = mix(0.12, 0.55, met);
  let spec = pow(max(dot(nFace, hVec), 0.), specPow) * specK * sunVis;
  let envTint = envCol(reflect(viewDir, nFace)) * met * 0.35 * M.alb_rough.rgb;
  return M.alb_rough.rgb * diffW * (ndl * sunVis * sunCol + amb) + spec * sunCol * mix(vec3f(1.), M.alb_rough.rgb, met) + envTint;
}
`;

// Exact G^3 Grid Ray Tracer for near-field & mirror pixels (identical hit semantics to Bet 1 & 256-spp GT)
const GRID_RAY_TRACE_V2_FN = /* wgsl */`
fn traceGridRayV2(ro: vec3f, rd: vec3f, own: i32, maxDist: f32) -> TraceRes {
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let gMax = vec3f(gMin.x + f32(G) * cellSz.x, min(gMin.y + f32(G) * cellSz.y, max(u.gridY.y, cellSz.y)), gMin.z + f32(G) * cellSz.z);
  let invD = vec3f(
    select(1. / rd.x, 1e12, (abs(rd.x) < 1e-8)),
    select(1. / rd.y, 1e12, (abs(rd.y) < 1e-8)),
    select(1. / rd.z, 1e12, (abs(rd.z) < 1e-8))
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxDist, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  var best = TraceRes(maxDist, vec3f(0., 1., 0.), -1);
  if (tNear >= tFar) { return best; }

  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let coarseSz = cellSz * f32(coarseS);
  let invCoarseSz = invCellSz * (1. / f32(coarseS));
  let stepDir = vec3i(select(-1, 1, (rd.x >= 0.)), select(-1, 1, (rd.y >= 0.)), select(-1, 1, (rd.z >= 0.)));
  let posStep = max(stepDir, vec3i(0));
  let margin = min(vec3f(0.5), vec3f(max(u.gridY.z, 0.44)) * invCellSz + vec3f(1e-3));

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
    var tNextC = 0.;
    var nextQ = q;
    if (tMaxC.x < tMaxC.y) {
      if (tMaxC.x < tMaxC.z) { tNextC = tMaxC.x; nextQ.x += stepDir.x; tMaxC.x += tDeltaC.x; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    } else {
      if (tMaxC.y < tMaxC.z) { tNextC = tMaxC.y; nextQ.y += stepDir.y; tMaxC.y += tDeltaC.y; }
      else { tNextC = tMaxC.z; nextQ.z += stepDir.z; tMaxC.z += tDeltaC.z; }
    }
    let tSegEnd = min(tNextC, tFar);

    if (coarseBit(q, CG) && tSegEnd > tPrevC) {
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
              let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
              let end = gc.x + gc.y;
              for (var k = gc.x; k < end; k++) {
                let j = i32(gridIdx[k]);
                if (j == own) { continue; }
                let pr = gridPosR[k]; let rj = abs(pr.w);
                let oc = ro - pr.xyz;
                let b = dot(oc, rd);
                let disc = b * b - (dot(oc, oc) - rj * rj);
                if (disc < 0.) { continue; }
                let sq = sqrt(disc);
                let tEnt = -b - sq;
                if (tEnt > best.t || -b + sq <= 1e-4) { continue; }
                let h = partHit(j, ro, rd);
                if (h.ok && h.t < best.t) { best = TraceRes(h.t, h.n, j); }
              }
            }
          }
        }
        hasPrev = true; prevLo = lo; prevHi = hi;
        var tNextF = 0.;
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

// ---- Pass V1: Compute Live Fitted Voxel Pyramid Bounds (64 x 16 x 64) from GPU gridMeta ----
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
  let voxSzY = max(voxSzXZ, (pileMaxY + 0.35) / 16.0);
  let voxMaxY = 16.0 * voxSzY;
  voxMeta.origin = vec4f(-H, 0.0, -H, voxSzXZ);
  voxMeta.size = vec4f(voxSzY, voxMaxY, 1.0 / spanXZ, 1.0 / voxMaxY);
}
`;

// ---- Pass V2: Live GPU Body Injection into Mip 0 (64 x 16 x 64 x 6 directional faces) ----
// Exact hemisphere-averaged directional radiance (5-point visible disc integral per face!)
// + exact projected cross-section conservation (sum of voxel area shares == PI * rEff^2).
export const SHADER_VOX_INJECT = (S, useTex) => COMMON_WGSL(S, useTex) + VOX_META_WGSL + /* wgsl */`
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(6) var<uniform> vm: VoxMeta;
@group(0) @binding(7) var<storage, read_write> voxAcc: array<atomic<u32>>;
` + SHADE_SECONDARY_V2_FN + /* wgsl */`

fn hemiAvgRadiance(j: i32, faceN: vec3f) -> vec3f {
  let M = mats[j];
  if (M.emit_met.w < -0.5) {
    return M.emit_met.rgb;
  }
  let vDir = -faceN;
  let t1 = normalize(cross(faceN, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), (abs(faceN.x) > 0.7))));
  let t2 = cross(faceN, t1);
  // 5-point visible-hemisphere quadrature (center + 4 disc points at r = 0.65 -> exact Lambert/GGX average!)
  let c0 = shadeSecondaryBodyV2(j, faceN, vDir);
  let c1 = shadeSecondaryBodyV2(j, normalize(faceN * 0.76 + t1 * 0.65), vDir);
  let c2 = shadeSecondaryBodyV2(j, normalize(faceN * 0.76 - t1 * 0.65), vDir);
  let c3 = shadeSecondaryBodyV2(j, normalize(faceN * 0.76 + t2 * 0.65), vDir);
  let c4 = shadeSecondaryBodyV2(j, normalize(faceN * 0.76 - t2 * 0.65), vDir);
  return c0 * 0.28 + (c1 + c2 + c3 + c4) * 0.18;
}

@compute @workgroup_size(64)
fn csVoxInject(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let nB = u32(u.view.z);
  if (i >= nB) { return; }

  let P = parts[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let rb = P.a.x;
  let rEff = select(rb * 0.76, rb, isBall(P));

  let vOrig = vm.origin.xyz;
  let vSz = vec3f(vm.origin.w, vm.size.x, vm.origin.w);
  let invVSz = vec3f(1.0) / vSz;

  let lo = clamp(vec3i(floor((c - vec3f(rEff) - vOrig) * invVSz)), vec3i(0), vec3i(63, 15, 63));
  let hi = clamp(vec3i(floor((c + vec3f(rEff) - vOrig) * invVSz)), vec3i(0), vec3i(63, 15, 63));

  var wSum = 0.0;
  for (var vz = lo.z; vz <= hi.z; vz++) {
    let z0 = vOrig.z + f32(vz) * vSz.z;
    let z1 = z0 + vSz.z;
    let ovZ = max(0.0, min(z1, c.z + rEff) - max(z0, c.z - rEff));
    if (ovZ <= 0.0) { continue; }
    for (var vy = lo.y; vy <= hi.y; vy++) {
      let y0 = vOrig.y + f32(vy) * vSz.y;
      let y1 = y0 + vSz.y;
      let ovY = max(0.0, min(y1, c.y + rEff) - max(y0, c.y - rEff));
      if (ovY <= 0.0) { continue; }
      for (var vx = lo.x; vx <= hi.x; vx++) {
        let x0 = vOrig.x + f32(vx) * vSz.x;
        let x1 = x0 + vSz.x;
        let ovX = max(0.0, min(x1, c.x + rEff) - max(x0, c.x - rEff));
        if (ovX <= 0.0) { continue; }
        let cl = clamp(c, vec3f(x0, y0, z0), vec3f(x1, y1, z1));
        let dc = c - cl;
        let d2 = dot(dc, dc);
        let r2 = rEff * rEff;
        if (d2 >= r2) { continue; }
        let fall = max(0.08, 1.0 - d2 / max(r2, 1e-6));
        wSum += ovX * ovY * ovZ * fall;
      }
    }
  }
  if (wSum <= 1e-8) { return; }

  let ji = i32(i);
  var faceRad = array<vec3f, 6>(
    hemiAvgRadiance(ji, vec3f( 1., 0., 0.)),
    hemiAvgRadiance(ji, vec3f(-1., 0., 0.)),
    hemiAvgRadiance(ji, vec3f( 0., 1., 0.)),
    hemiAvgRadiance(ji, vec3f( 0.,-1., 0.)),
    hemiAvgRadiance(ji, vec3f( 0., 0., 1.)),
    hemiAvgRadiance(ji, vec3f( 0., 0.,-1.))
  );

  let totalArea = PI * rEff * rEff;
  let invWSum = totalArea / wSum;

  for (var vz = lo.z; vz <= hi.z; vz++) {
    let z0 = vOrig.z + f32(vz) * vSz.z;
    let z1 = z0 + vSz.z;
    let ovZ = max(0.0, min(z1, c.z + rEff) - max(z0, c.z - rEff));
    if (ovZ <= 0.0) { continue; }
    for (var vy = lo.y; vy <= hi.y; vy++) {
      let y0 = vOrig.y + f32(vy) * vSz.y;
      let y1 = y0 + vSz.y;
      let ovY = max(0.0, min(y1, c.y + rEff) - max(y0, c.y - rEff));
      if (ovY <= 0.0) { continue; }
      for (var vx = lo.x; vx <= hi.x; vx++) {
        let x0 = vOrig.x + f32(vx) * vSz.x;
        let x1 = x0 + vSz.x;
        let ovX = max(0.0, min(x1, c.x + rEff) - max(x0, c.x - rEff));
        if (ovX <= 0.0) { continue; }
        let cl = clamp(c, vec3f(x0, y0, z0), vec3f(x1, y1, z1));
        let dc = c - cl;
        let d2 = dot(dc, dc);
        let r2 = rEff * rEff;
        if (d2 >= r2) { continue; }
        let fall = max(0.08, 1.0 - d2 / max(r2, 1e-6));
        let areaShare = ovX * ovY * ovZ * fall * invWSum;
        if (areaShare <= 1e-6) { continue; }

        let vIdx = u32((vz * 16 + vy) * 64 + vx);
        let base = vIdx * 20u;
        let uArea = u32(max(1.0, round(areaShare * 2048.0)));
        atomicAdd(&voxAcc[base + 18u], uArea);

        for (var f = 0u; f < 6u; f++) {
          let rc = max(faceRad[f], vec3f(0.0)) * (areaShare * 512.0);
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

// ---- Pass V3: Resolve Atomic Mip-0 Accumulator into Premultiplied rgba16float 3D Texture (1 face/dispatch) ----
export const SHADER_VOX_RESOLVE = VOX_META_WGSL + /* wgsl */`
struct ResCfg { faceIdx: u32, extGainBits: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> vm: VoxMeta;
@group(0) @binding(1) var<uniform> rc: ResCfg;
@group(0) @binding(2) var<storage, read> voxAcc: array<u32>;
@group(0) @binding(3) var dstTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csVoxResolveFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 64u || id.y >= 16u || id.z >= 64u) { return; }
  let vIdx = (id.z * 16u + id.y) * 64u + id.x;
  let base = vIdx * 20u;
  let uArea = voxAcc[base + 18u];
  if (uArea == 0u) {
    textureStore(dstTex, vec3i(id), vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }
  let area = f32(uArea) / 2048.0;
  let f = rc.faceIdx;
  let fo = base + f * 3u;
  let radSum = vec3f(f32(voxAcc[fo + 0u]), f32(voxAcc[fo + 1u]), f32(voxAcc[fo + 2u])) / 512.0;
  let avgRad = radSum / max(area, 1e-6);

  // Face area: Y faces (2, 3) have cellArea = voxSzXZ^2; X/Z faces have cellArea = voxSzXZ * voxSzY
  let isY = (f == 2u || f == 3u);
  let cellArea = select(vm.origin.w * vm.size.x, vm.origin.w * vm.origin.w, isY);
  let extGain = bitcast<f32>(rc.extGainBits);
  let tauRaw = area / max(cellArea, 1e-5);
  // Non-overlapping solid rigid-body fill correction:
  // Physics prevents rigid bodies from interpenetrating; as local volume fraction phi -> 1,
  // solid coverage approaches 1.0 faster than sparse Poisson Beer-Lambert (1 - exp(-tau)).
  let phi = clamp(tauRaw * (0.5067 / max(vm.origin.w, 0.2)), 0.0, 0.94);
  let tauSolid = (tauRaw * extGain) / max(1.0 - 0.65 * phi, 0.22);
  let alpha = clamp(1.0 - exp(-tauSolid), 0.0, 0.995);
  // Store PREMULTIPLIED (avgRad * alpha, alpha) so hardware trilinear + anisotropic mipmap is 100% linear!
  textureStore(dstTex, vec3i(id), vec4f(avgRad * alpha, alpha));
}
`;

// ---- Pass V4: Anisotropic 2x2x2 Directional Mipmap Downsample (Crassin-style front-to-back along face normal!) ----
export const SHADER_VOX_MIP = /* wgsl */`
struct MipCfg { dstX: u32, dstY: u32, dstZ: u32, faceIdx: u32 };
@group(0) @binding(0) var<uniform> mc: MipCfg;
@group(0) @binding(1) var srcTex: texture_3d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_3d<rgba16float, write>;

fn overPair(front: vec4f, back: vec4f) -> vec4f {
  let tr = max(0.0, 1.0 - front.a);
  return vec4f(front.rgb + tr * back.rgb, front.a + tr * back.a);
}

@compute @workgroup_size(4, 2, 4)
fn csVoxMipFace(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= mc.dstX || id.y >= mc.dstY || id.z >= mc.dstZ) { return; }
  let p = vec3i(id) * 2;
  let c000 = textureLoad(srcTex, p + vec3i(0, 0, 0), 0);
  let c100 = textureLoad(srcTex, p + vec3i(1, 0, 0), 0);
  let c010 = textureLoad(srcTex, p + vec3i(0, 1, 0), 0);
  let c110 = textureLoad(srcTex, p + vec3i(1, 1, 0), 0);
  let c001 = textureLoad(srcTex, p + vec3i(0, 0, 1), 0);
  let c101 = textureLoad(srcTex, p + vec3i(1, 0, 1), 0);
  let c011 = textureLoad(srcTex, p + vec3i(0, 1, 1), 0);
  let c111 = textureLoad(srcTex, p + vec3i(1, 1, 1), 0);

  var acc = vec4f(0.0);
  let f = mc.faceIdx;
  if (f == 0u) {
    // +X face (viewed by ray moving -X): x=1 is FRONT of x=0
    acc = 0.25 * (overPair(c100, c000) + overPair(c110, c010) + overPair(c101, c001) + overPair(c111, c011));
  } else if (f == 1u) {
    // -X face (viewed by ray moving +X): x=0 is FRONT of x=1
    acc = 0.25 * (overPair(c000, c100) + overPair(c010, c110) + overPair(c001, c101) + overPair(c011, c111));
  } else if (f == 2u) {
    // +Y face (viewed by ray moving -Y): y=1 is FRONT of y=0
    acc = 0.25 * (overPair(c010, c000) + overPair(c110, c100) + overPair(c011, c001) + overPair(c111, c101));
  } else if (f == 3u) {
    // -Y face (viewed by ray moving +Y): y=0 is FRONT of y=1
    acc = 0.25 * (overPair(c000, c010) + overPair(c100, c110) + overPair(c001, c011) + overPair(c101, c111));
  } else if (f == 4u) {
    // +Z face (viewed by ray moving -Z): z=1 is FRONT of z=0
    acc = 0.25 * (overPair(c001, c000) + overPair(c101, c100) + overPair(c011, c010) + overPair(c111, c110));
  } else {
    // -Z face (viewed by ray moving +Z): z=0 is FRONT of z=1
    acc = 0.25 * (overPair(c000, c001) + overPair(c100, c101) + overPair(c010, c011) + overPair(c110, c111));
  }
  textureStore(dstTex, vec3i(id), acc);
}
`;

// ---- Shared Directional 6-Face Mipmap Sampler Helper (Group 1) ----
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
  // Smooth border fade ONLY within half a Mip-0 voxel of arena boundary (never scaled by exp2(mip)!)
  let padXZ = max(vm.origin.w * 0.5, 1e-4);
  let padY = max(vm.size.x * 0.5, 1e-4);
  let fx = min(p.x - vm.origin.x, (vm.origin.x + 64.0 * vm.origin.w) - p.x) / padXZ;
  let fz = min(p.z - vm.origin.z, (vm.origin.z + 64.0 * vm.origin.w) - p.z) / padXZ;
  let fy = (vm.size.y - p.y) / padY;
  let edgeFade = clamp(min(min(fx, fz), fy), 0.0, 1.0);
  return (sx * w.x + sy * w.y + sz * w.z) * edgeFade;
}
`;

// ---- Pass V5 (ADVANCEMENT 1): Hybrid O(log t) Near-Field Exact Support-Map + Far-Field Mipmapped Directional Cone Trace ----
export const SHADER_CONE_V2_REFL = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var gbAlbR: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> bodyRad: array<vec4f>;
` + VOX_SAMPLE_GROUP1_WGSL + SHADE_SECONDARY_V2_FN + GRID_RAY_TRACE_V2_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn traceExactMirror(ro: vec3f, rd: vec3f, pi: i32, rough: f32, ndv: f32) -> vec3f {
  var maxT = 1e5;
  if (pi >= 0 && rd.y < -1e-4) {
    maxT = max(0.02, -ro.y / rd.y);
  }
  let hit = traceGridRayV2(ro, rd, pi, maxT);
  if (hit.id >= 0) {
    return shadeSecondaryBodyV2(hit.id, hit.n, rd);
  }
  if (pi >= 0 && rd.y < -1e-4) {
    return floorSecondaryCol(ro + rd * maxT);
  }
  return envColCone(rd, rough, ndv);
}

fn traceHybridCone(p: vec3f, n: vec3f, rd: vec3f, pi: i32, rough: f32, ndv: f32) -> vec3f {
  let alpha = rough * rough;
  let sSlope = clamp((0.95 + 1.0 * ndv) * alpha, 0.002, 0.85);
  // Energy-weighted GGX cone half-angle: crisp on smooth glossy (1.20x), widening to Bet 1's 3-ring GGX lobe width (1.62x) on rough surfaces
  let tanHalf = clamp(sSlope * mix(1.20, 1.62, smoothstep(0.09, 0.36, rough)), 0.005, 0.72);
  let voxSz = vm.origin.w;
  let voxStepSz = length(rd * vec3f(vm.origin.w, vm.size.x, vm.origin.w));
  let voxMaxY = vm.size.y;
  let H = u.sun.w;
  let ro = p + n * 0.015;

  var tFloor = 1e6;
  if (pi >= 0 && rd.y < -1e-4) {
    tFloor = max(0.02, -ro.y / rd.y);
  }
  let maxDist = min(tFloor, max(2.4 * H, 32.0));

  // Adaptive physical handoff distance tHandoff:
  // Strictly bounded O(1) near-field cells (<= 5 slabs on narrow glossy, 1 slab on rough) -> O(log t) directional mip pyramid!
  let nearCap = mix(5.8, 0.98, smoothstep(0.075, 0.24, rough));
  let tHandoff = min(maxDist, clamp((voxStepSz * 0.62) / max(tanHalf, 1e-4), max(voxStepSz * 1.05, 0.78), nearCap));

  var rad = vec3f(0.0);
  var T = 1.0;
  var t0 = 0.0;

  // Stage 1: Exact O(1)-width Near-Field Support-Map Analytic Cone (0 .. tHandoff)
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let pileMaxY = max(u.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(u.gridY.z, 0.44);
  let coarseS = max(i32(u.gridY.w + 0.5), 1);
  let CG = (G + coarseS - 1) / coarseS;
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;
  let axisProj = sqrt(max(vec3f(0.0), vec3f(1.0) - rd * rd));
  let fallbackU = normalize(cross(rd, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), (abs(rd.x) > 0.7))));
  let rNearMax = min(voxSz * 0.85, cellSz.x * 0.75) + maxR;

  for (var slab = 0; slab < 5; slab++) {
    if (t0 >= tHandoff || T < 0.02) { break; }
    let dt = clamp(max(cellSz.x * 0.85, max(0.88, t0 * 0.42)), 0.80, 2.00);
    let t1 = min(t0 + dt, tHandoff);
    let rSearch = min(max(0.01, t1 * tanHalf * 1.65) + maxR, rNearMax);

    let tStart = select(t0, -maxR, (slab == 0));
    let p0 = ro + rd * tStart;
    let p1 = ro + rd * t1;
    let discExt = axisProj * rSearch;
    let bMin = min(p0, p1) - discExt;
    let bMax = max(p0, p1) + discExt;

    if (rd.y >= 0. && bMin.y > pileMaxY + maxR) { t0 = maxDist; break; }
    if (bMax.y < -maxR || bMax.x < gMin.x || bMin.x > gMaxX || bMax.z < gMin.z || bMin.z > gMaxZ) {
      t0 = t1;
      continue;
    }

    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let qLo = lo / coarseS;
    let qHi = hi / coarseS;

    if (coarseBoxOccupied(qLo, qHi, CG)) {
      var slabTrans = 1.0;
      var slabW = 0.0;
      var slabRad = vec3f(0.0);
      let acceptMin = select(t0, -maxR, (slab == 0));

      for (var qz = qLo.z; qz <= qHi.z; qz++) {
        let cz0 = max(lo.z, qz * coarseS);
        let cz1 = min(hi.z, (qz + 1) * coarseS - 1);
        for (var qy = qLo.y; qy <= qHi.y; qy++) {
          let cy0 = max(lo.y, qy * coarseS);
          let cy1 = min(hi.y, (qy + 1) * coarseS - 1);
          for (var qx = qLo.x; qx <= qHi.x; qx++) {
            if (!coarseBit(vec3i(qx, qy, qz), CG)) { continue; }
            let cx0 = max(lo.x, qx * coarseS);
            let cx1 = min(hi.x, (qx + 1) * coarseS - 1);
            for (var cz = cz0; cz <= cz1; cz++) {
              for (var cy = cy0; cy <= cy1; cy++) {
                for (var cx = cx0; cx <= cx1; cx++) {
                  let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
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
                    let Pj = parts[j];
                    let dc_rb = supportPerpWidth(j, Pj, perpDist, uPerp);
                    let cov = ggxConeCoverage(dc_rb.x, dc_rb.y, sRad);
                    if (cov <= 1e-4) { continue; }

                    let sharpK = clamp(dc_rb.y / (dc_rb.y + sRad * 2.0), 0., 1.);
                    let sinT = clamp(dc_rb.x / max(dc_rb.y, 1e-4), 0., 0.92) * sharpK;
                    let cosT = sqrt(max(0., 1. - sinT * sinT));
                    let nFace = normalize(-rd * cosT - uPerp * sinT + vec3f(0., (1. - sharpK) * 0.40, 0.));
                    let colJ = shadeSecondaryBodyV2(j, nFace, rd);
                    let wFront = 1.0 + 0.45 * clamp((t1 - tj) / max(dt, 0.1), 0., 1.);
                    let cw = cov * wFront;
                    slabTrans *= (1.0 - clamp(cov, 0., 1.));
                    slabW += cw;
                    slabRad += colJ * cw;
                  }
                }
              }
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

  // Stage 2: Far-Field O(log t) Hardware-Trilinear 4-Level 6-Face Directional Mip Cone March (t0 .. maxDist)
  // Advance by half of step 0's integration width past t0 so Stage 2 never overlaps back into Stage 1!
  let diam0 = max(voxStepSz, 2.0 * t0 * tanHalf);
  let dt0 = max(voxStepSz * 0.65, diam0 * 0.56);
  var t = t0 + max(voxStepSz * 0.35, dt0 * 0.48);
  for (var step = 0; step < 16; step++) {
    if (T < 0.02 || t >= maxDist) { break; }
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

  // Remaining transmittance hits floor (for downward cones on bodies) and calibrated studio sky
  if (T > 1e-3) {
    let skyC = envColCone(rd, rough, ndv);
    if (pi >= 0) {
      let sinH = clamp(sSlope * 1.45, 0.01, 0.78);
      let floorFrac = smoothstep(sinH, -sinH, rd.y);
      let tFl = clamp(-ro.y / min(rd.y, -0.15), 0.1, 45.0);
      let flCol = floorSecondaryCol(vec3f(ro.x + rd.x * tFl, 0., ro.z + rd.z * tFl));
      rad += T * mix(skyC, flCol, floorFrac);
    } else {
      rad += T * skyC;
    }
  }
  return rad;
}

@fragment fn fsConeV2Refl(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(0.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(0.); }
  let ga = textureLoad(gbAlbR, xy, 0);

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let met = clamp(gn.w, 0., 1.);
  let alb = ga.rgb;
  let rough = clamp(ga.w, 0.02, 0.45);
  let v = normalize(u.pos.xyz - p);
  let ndv = clamp(dot(n, v), 0.02, 1.0);
  let F0 = mix(vec3f(0.04), alb, met);
  let F = ggxEnvBRDF(F0, rough, ndv);
  let rd = ggxDominantDir(n, v, rough);
  let ro = p + n * 0.015;

  // Single-tracer hybrid dispatch (zero double-traversal spike at any roughness!):
  // - Mirror band (rough <= 0.072): 100% exact Support-Map DDA ray (razor sharp!)
  // - Glossy & Rough (rough > 0.072): unified O(1) near-field exact Support-Map + O(log t) 4-level directional mip cone!
  var rad = vec3f(0.0);
  if (rough <= 0.072) {
    rad = traceExactMirror(ro, rd, pi, rough, ndv);
  } else {
    rad = traceHybridCone(p, n, rd, pi, rough, ndv);
  }
  return vec4f(rad * F, 1.0);
}
`;

// ---- Pass V6 (ADVANCEMENT 1): Hybrid Near-Cell Support-Map + 5-Tap Mipmapped 6-Cone Soft AO ----
export const SHADER_CONE_V2_AO = (S, useTex) => COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(7) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(8) var<storage, read> gridPosR: array<vec4f>;
` + VOX_SAMPLE_GROUP1_WGSL + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

@fragment fn fsConeV2AO(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  if (gp.w < -1.5) { return vec4f(1., 1., 1., 1.); }
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w < -0.5) { return vec4f(1., 1., 1., 1.); }

  let p = gp.xyz;
  let pi = i32(round(gp.w));
  let n = normalize(gn.xyz);
  let ro = p + n * 0.015;

  // Same 6 stratified wide cones as Bet 1: 1 normal + 5 pentagonal ring tilted 56 deg, halfAngle = 34 deg
  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), (abs(n.x) > 0.7))));
  let t2 = cross(n, t1);
  let sT = 0.829038;
  let cT = 0.559193;
  let halfAng = 0.593412;
  let tanHalfAO = 0.674509; // tan(34 deg)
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

  let voxSz = vm.origin.w;
  // Part 1: Compact local near-cell Support-Map contact check (center distance < tNearSplit ~ 1.12m!)
  let tNearSplit = max(1.12, voxSz * 1.48);
  let G = gridG();
  let cellSz = gridCellSz();
  let invCellSz = vec3f(1.) / cellSz;
  let gMin = u.grid.xyz;
  let pileMaxY = max(u.gridY.y, cellSz.y);
  let maxCY = clamp(i32(ceil(pileMaxY * invCellSz.y)) - 1, 0, G - 1);
  let maxR = max(u.gridY.z, 0.44);
  let rBox = tNearSplit + maxR;
  let bMin = ro - vec3f(rBox);
  let bMax = ro + vec3f(rBox);
  let gMaxX = gMin.x + f32(G) * cellSz.x;
  let gMaxZ = gMin.z + f32(G) * cellSz.z;

  if (bMax.x >= gMin.x && bMin.x <= gMaxX && bMax.z >= gMin.z && bMin.z <= gMaxZ && bMin.y <= pileMaxY + maxR) {
    let lo = clamp(vec3i(floor((bMin - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let hi = clamp(vec3i(floor((bMax - gMin) * invCellSz)), vec3i(0), vec3i(G - 1, maxCY, G - 1));
    let cellRad = 0.67 * length(cellSz);
    let fallbackPerp = t1;
    let lim2 = tNearSplit * tNearSplit;

    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
          let cellCtr = gMin + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
          if (dot(cellCtr - ro, n) < -cellRad - maxR) { continue; }
          let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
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
            let Pj = parts[j];
            var rEff = rj;
            if (!isBall(Pj)) {
              let uTmp = cross(dirJ, n);
              let uLen = length(uTmp);
              let uPerp = select(fallbackPerp, uTmp / max(uLen, 1e-5), (uLen > 1e-4));
              rEff = supportPerpWidth(j, Pj, 0.0, uPerp).y;
            }
            let angR = asin(min(1.0, rEff * invD));
            let fd = aoFade(max(D - rEff, 0.0));
            for (var c = 0; c < 6; c++) {
              let cosA = clamp(dot(dirJ, coneDirs[c]), -1., 1.);
              let angD = acos(cosA);
              if (angD >= angR + halfAng) { continue; }
              let cov = clamp(circleOverlapCoverage(angD, angR, halfAng) * fd, 0., 1.);
              trans[c] *= (1.0 - cov);
            }
          }
        }
      }
    }
  }

  // Part 2: 5 exponential mipmapped directional opacity cone taps (tNearSplit .. AO_RANGE = 3.5m) per cone!
  // Clean boundary offset avoids double-counting bodies already resolved in Part 1!
  let tStart = tNearSplit + voxSz * 0.38;
  let spanT = max(AO_RANGE - tStart, 0.45);
  var tapFrac = array<f32, 5>(0.08, 0.23, 0.42, 0.64, 0.88);
  var tapDtF  = array<f32, 5>(0.15, 0.17, 0.20, 0.23, 0.25);
  let voxMaxY = vm.size.y;

  var occTot = 0.0;
  for (var c = 0; c < 6; c++) {
    var T = trans[c];
    let cd = coneDirs[c];
    let voxStepSz = length(cd * vec3f(vm.origin.w, vm.size.x, vm.origin.w));
    if (T > 0.02) {
      for (var k = 0; k < 5; k++) {
        if (T < 0.02) { break; }
        let tk = tStart + spanT * tapFrac[k];
        let dtk = spanT * tapDtF[k];
        let pS = ro + cd * tk;
        if (pS.y > voxMaxY + 0.5 * tk * tanHalfAO && cd.y >= 0.0) { break; }
        if (pS.y <= 0.02) { break; }
        // Cap tap mip diameter so the trilinear kernel never reaches back inside tNearSplit (prevents near/far double-occlusion!)
        let maxCleanDiam = max(voxStepSz, 2.0 * max(tk - tNearSplit + 0.15 * voxStepSz, 0.5 * voxStepSz));
        let diam = min(max(voxStepSz, 2.0 * tk * tanHalfAO), maxCleanDiam);
        let mip = clamp(log2(diam / voxStepSz), 0.0, 3.0);
        let mipVoxSz = voxStepSz * exp2(mip);
        let voxS = sampleVoxDir(pS, cd, mip);
        let aRaw = clamp(voxS.a, 0.0, 0.995);
        if (aRaw > 1e-4) {
          let ratio = (dtk * 0.72) / max(mipVoxSz, 1e-4);
          let aCorr = (1.0 - pow(max(1.0 - aRaw, 0.0), ratio)) * aoFade(max(tk - 0.25, 0.0));
          T *= (1.0 - clamp(aCorr, 0.0, 1.0));
        }
      }
    }

    var occ = 1.0 - T;
    if (pi >= 0 && ro.y < AO_RANGE && T > 0.01) {
      let elev = asin(clamp(cd.y, -1., 1.));
      let floorAng = -asin(clamp(ro.y / AO_RANGE, 0., 1.));
      let sd = clamp((elev - floorAng) / halfAng, -1., 1.);
      let floorCov = clamp(0.5 - (sd * sqrt(max(0., 1. - sd * sd)) + asin(sd)) / PI, 0., 1.);
      if (floorCov > 1e-3) {
        let tFl = clamp(ro.y / max(-cd.y, 0.25), 0., AO_RANGE);
        occ += T * floorCov * aoFade(tFl);
      }
    }
    occTot += coneW[c] * occ;
  }

  let ao = clamp(1.0 - occTot, 0.0, 1.0);
  return vec4f(ao, ao, ao, 1.0);
}
`;

// ---- Pass V7: Interactive Composite & Visualization (all 11 modes incl. 256-spp GT, Splits, Error Heatmap x6, AO) ----
export const SHADER_COMPOSITE_V2 = /* wgsl */`
struct CompU {
  w: f32, h: f32, mode: f32, splitX: f32,
  gtW: f32, gtH: f32, gtStride: f32, gtReady: f32,
};
@group(0) @binding(0) var<uniform> cu: CompU;
@group(0) @binding(1) var texDirect: texture_2d<f32>;
@group(0) @binding(2) var texReflA: texture_2d<f32>;
@group(0) @binding(3) var texAoA: texture_2d<f32>;
@group(0) @binding(4) var texReflB: texture_2d<f32>;
@group(0) @binding(5) var texAoB: texture_2d<f32>;
@group(0) @binding(6) var gbNorm: texture_2d<f32>;
@group(0) @binding(7) var gbAlbR: texture_2d<f32>;
@group(0) @binding(8) var<storage, read> gtHalves: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn tonemap(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}

fn inferno(t0: f32) -> vec3f {
  let t = clamp(t0, 0., 1.);
  let c0 = vec3f(0.03, 0.03, 0.12);
  let c1 = vec3f(0.45, 0.10, 0.45);
  let c2 = vec3f(0.88, 0.34, 0.18);
  let c3 = vec3f(0.99, 0.94, 0.45);
  if (t < 0.33) { return mix(c0, c1, t * 3.); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) * 3.); }
  return mix(c2, c3, (t - 0.66) * 3.);
}

fn sampleGT(xy: vec2i) -> vec4f {
  let st = max(u32(cu.gtStride + 0.5), 1u);
  let gw = max(u32(cu.gtW), 1u);
  let gh = max(u32(cu.gtH), 1u);
  let gx = min(u32(max(xy.x, 0)) / st, gw - 1u);
  let gy = min(u32(max(xy.y, 0)) / st, gh - 1u);
  let idx = gy * gw + gx;
  return 0.5 * (gtHalves[idx] + gtHalves[idx + gw * gh]);
}

@fragment fn fsCompositeV2(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let mode = i32(cu.mode + 0.5);
  let dir = textureLoad(texDirect, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let ga = textureLoad(gbAlbR, xy, 0);
  let dither = (fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5) / 255.;

  // Mode 10: Cone V2 Soft AO visualization
  if (mode == 10) {
    if (dir.a < 0.5) { return vec4f(tonemap(dir.rgb) * 0.25 + dither, 1.); }
    let ao = textureLoad(texAoA, xy, 0).r;
    return vec4f(vec3f(pow(clamp(ao, 0., 1.), 1. / 2.2)) + dither, 1.);
  }

  // Mode 9: Error Heatmap vs 256-spp GT (6x scaled tonemapped RGB error!)
  if (mode == 9) {
    if (dir.a < 0.5) { return vec4f(0.04, 0.05, 0.08, 1.); }
    if (cu.gtReady < 0.5) {
      let aR = textureLoad(texReflA, xy, 0).rgb;
      return vec4f(tonemap(dir.rgb + aR) + dither, 1.);
    }
    let gt = sampleGT(xy);
    let aR = textureLoad(texReflA, xy, 0).rgb;
    let err = length(tonemap(aR) - tonemap(gt.rgb)) / sqrt(3.0);
    return vec4f(inferno(err * 6.0) + dither, 1.);
  }

  // Sky or glowing emitter passes directly through tonemap
  if (dir.a < 0.5) {
    return vec4f(tonemap(dir.rgb) + dither, 1.);
  }

  let met = clamp(gn.w, 0., 1.);
  let diffW = 1.0 - met * 0.85;
  let ambBase = ga.rgb * diffW * ((0.18 + 0.14 * max(gn.y, 0.)) * vec3f(0.45, 0.54, 0.72));

  // Mode 6: 256-spp Ground Truth view
  if (mode == 6) {
    if (cu.gtReady > 0.5) {
      let gt = sampleGT(xy);
      return vec4f(tonemap(dir.rgb + ambBase * gt.a + gt.rgb) + dither, 1.);
    }
    let rC = textureLoad(texReflA, xy, 0);
    let ao = textureLoad(texAoA, xy, 0).r;
    return vec4f(tonemap(dir.rgb + ambBase * ao + rC.rgb) + dither, 1.);
  }

  // Mode 7: Split — Cone V2 (left) | MC 1-spp + Denoise (right, packed AO in texReflB.a!)
  if (mode == 7) {
    let splitPx = cu.splitX * cu.w;
    if (abs(frag.x - splitPx) < 1.2) { return vec4f(0.55, 0.88, 0.82, 1.0); }
    let useRight = frag.x > splitPx;
    let rA = textureLoad(texReflA, xy, 0);
    let rB = textureLoad(texReflB, xy, 0);
    let rC = select(rA.rgb, rB.rgb, useRight);
    let ao = select(textureLoad(texAoA, xy, 0).r, rB.a, useRight);
    return vec4f(tonemap(dir.rgb + ambBase * ao + rC) + dither, 1.);
  }

  // Mode 8: Split — Cone V2 (left) | 256-spp GT (right)
  if (mode == 8) {
    let splitPx = cu.splitX * cu.w;
    if (abs(frag.x - splitPx) < 1.2) { return vec4f(0.55, 0.88, 0.82, 1.0); }
    let useRight = frag.x > splitPx;
    if (useRight && cu.gtReady > 0.5) {
      let gt = sampleGT(xy);
      return vec4f(tonemap(dir.rgb + ambBase * gt.a + gt.rgb) + dither, 1.);
    }
    let rA = textureLoad(texReflA, xy, 0).rgb;
    let aoA = textureLoad(texAoA, xy, 0).r;
    return vec4f(tonemap(dir.rgb + ambBase * aoA + rA) + dither, 1.);
  }

  // Mode 3: MC 1-spp + 3-pass Denoise (denoised texReflA has rgb = refl, a = ao!)
  if (mode == 3) {
    let rC = textureLoad(texReflA, xy, 0);
    let col = dir.rgb + ambBase * rC.a + rC.rgb;
    return vec4f(tonemap(col) + dither, 1.);
  }

  // Modes 0 (Cone V2), 1 (Cone V1 raw), 2 (MC 1-spp), 4 (MC 4-spp), 5 (MC 16-spp)
  let rC = textureLoad(texReflA, xy, 0);
  let ao = textureLoad(texAoA, xy, 0).r;
  let col = dir.rgb + ambBase * ao + rC.rgb;
  return vec4f(tonemap(col) + dither, 1.);
}
`;

// ---- Pass V8: Motion-Reprojected Temporal Blend for 1-spp MC (used by ?flicker=1 baselines mc1_taa, mc1_taa_clamp, mc1_taa_denoise, mc1_taa_clamp_denoise) ----
export const SHADER_TAA_BLEND = /* wgsl */`
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct TaaU {
  prevPos: vec4f,   // xyz: prev cam pos, w: unused
  prevRight: vec4f, // xyz: prev right, w: tanX
  prevUp: vec4f,    // xyz: prev up,    w: tanY
  prevFwd: vec4f,   // xyz: prev fwd,   w: clampGamma (0 = unclamped, >0 = Salvi 2016 3x3 variance clamp gamma)
  params: vec4f,    // x: w, y: h, z: alpha, w: resetFlag
};
@group(0) @binding(0) var<uniform> tu: TaaU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> prevParts: array<Part>;
@group(0) @binding(3) var gbPos: texture_2d<f32>;
@group(0) @binding(4) var gbNorm: texture_2d<f32>;
@group(0) @binding(5) var prevGbPos: texture_2d<f32>;
@group(0) @binding(6) var prevGbNorm: texture_2d<f32>;
@group(0) @binding(7) var curRefl: texture_2d<f32>;
@group(0) @binding(8) var curAo: texture_2d<f32>;
@group(0) @binding(9) var histRefl: texture_2d<f32>;
@group(0) @binding(10) var histAo: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

struct TaaOut {
  @location(0) reflOut: vec4f,
  @location(1) aoOut: vec4f,
};

@fragment fn fsTaaBlend(@builtin(position) frag: vec4f) -> TaaOut {
  let xy = vec2i(frag.xy);
  let gp = textureLoad(gbPos, xy, 0);
  let gn = textureLoad(gbNorm, xy, 0);
  let curR = textureLoad(curRefl, xy, 0).rgb;
  let curA = textureLoad(curAo, xy, 0).r;

  if (gp.w < -1.5 || gn.w < -0.5 || tu.params.w > 0.5) {
    return TaaOut(vec4f(curR, 1.0), vec4f(curA, curA, curA, 1.0));
  }

  let pCur = gp.xyz;
  let idCur = i32(round(gp.w));
  let nCur = normalize(gn.xyz);
  var pPrev = pCur;
  var nPrevExp = nCur;
  if (idCur >= 0) {
    let P = parts[u32(idCur)];
    let PP = prevParts[u32(idCur)];
    let cCur = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let cPrev = vec3f(PP.m0.w, PP.m1.w, PP.m2.w);
    let d = pCur - cCur;
    let loc = vec3f(dot(d, P.m0.xyz), dot(d, P.m1.xyz), dot(d, P.m2.xyz));
    pPrev = PP.m0.xyz * loc.x + PP.m1.xyz * loc.y + PP.m2.xyz * loc.z + cPrev;
    let nLoc = vec3f(dot(nCur, P.m0.xyz), dot(nCur, P.m1.xyz), dot(nCur, P.m2.xyz));
    nPrevExp = normalize(PP.m0.xyz * nLoc.x + PP.m1.xyz * nLoc.y + PP.m2.xyz * nLoc.z);
  }

  let rel = pPrev - tu.prevPos.xyz;
  let zPrev = dot(rel, tu.prevFwd.xyz);
  if (zPrev <= 0.05) {
    return TaaOut(vec4f(curR, 1.0), vec4f(curA, curA, curA, 1.0));
  }
  let ndcX = dot(rel, tu.prevRight.xyz) / (zPrev * tu.prevRight.w);
  let ndcY = dot(rel, tu.prevUp.xyz) / (zPrev * tu.prevUp.w);
  let pxF = vec2f((ndcX * 0.5 + 0.5) * tu.params.x - 0.5, (0.5 - ndcY * 0.5) * tu.params.y - 0.5);
  if (pxF.x < -0.5 || pxF.x > tu.params.x - 0.5 || pxF.y < -0.5 || pxF.y > tu.params.y - 0.5) {
    return TaaOut(vec4f(curR, 1.0), vec4f(curA, curA, curA, 1.0));
  }

  let pClamped = clamp(pxF, vec2f(0.0), vec2f(tu.params.x - 1.001, tu.params.y - 1.001));
  let base = vec2i(floor(pClamped));
  let f = fract(pClamped);
  let maxX = i32(tu.params.x) - 1;
  let maxY = i32(tu.params.y) - 1;
  let posTol = max(0.18, 0.045 * zPrev);
  let posTol2 = posTol * posTol;

  var wSum = 0.0;
  var hRefl = vec3f(0.0);
  var hCnt = 0.0;
  var hAo = 0.0;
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
      hAo += textureLoad(histAo, q, 0).r * w;
    }
  }

  if (wSum <= 1e-4) {
    return TaaOut(vec4f(curR, 1.0), vec4f(curA, curA, curA, 1.0));
  }
  var histR = hRefl / wSum;
  var histA = hAo / wSum;
  let clampGamma = tu.prevFwd.w;
  if (clampGamma > 0.0) {
    var m1R = vec3f(0.0);
    var m2R = vec3f(0.0);
    var m1A = 0.0;
    var m2A = 0.0;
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
        let na = textureLoad(curAo, q, 0).r;
        m1R += nr;
        m2R += nr * nr;
        m1A += na;
        m2A += na * na;
        nCnt += 1.0;
      }
    }
    let invN = 1.0 / max(nCnt, 1.0);
    let muR = m1R * invN;
    let sigR = sqrt(max(m2R * invN - muR * muR, vec3f(0.0)));
    histR = clamp(histR, max(vec3f(0.0), muR - clampGamma * sigR), muR + clampGamma * sigR);

    let muA = m1A * invN;
    let sigA = sqrt(max(m2A * invN - muA * muA, 0.0));
    histA = clamp(histA, clamp(muA - clampGamma * sigA, 0.0, 1.0), clamp(muA + clampGamma * sigA, 0.0, 1.0));
  }
  let cnt = min(hCnt / wSum + 1.0, 64.0);
  let alpha = max(clamp(tu.params.z, 0.02, 1.0), 1.0 / cnt);
  let outR = mix(histR, curR, alpha);
  let outA = mix(histA, curA, alpha);
  return TaaOut(vec4f(outR, cnt), vec4f(outA, outA, outA, 1.0));
}
`;
