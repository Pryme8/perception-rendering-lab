// BitSurfelGI — Standalone, Zero-Dependency WebGPU ES Module
// 96 KB 2-level 64-bit dynamic occupancy bitfield + 12 B/surfel RGB9E5 multi-bounce GI
// Drops directly on top of ANY standard rasterized triangle renderer (raw WebGPU or Babylon.js WebGPUEngine).
// Hard WebGPU invariants: <= 8 storage buffers/stage, <= 1 storage texture/stage, <= 256 B shared mem.

// ============================================================================
// 0. Exact RGB9E5 & 8-Bit Octahedral Bit-Packing (JS <-> WGSL Parity)
// ============================================================================
export function packRGB9E5(r, g, b) {
  const cr = Math.max(0, Math.min(65408.0, Number.isFinite(r) ? r : 0));
  const cg = Math.max(0, Math.min(65408.0, Number.isFinite(g) ? g : 0));
  const cb = Math.max(0, Math.min(65408.0, Number.isFinite(b) ? b : 0));
  const maxC = Math.max(cr, cg, cb);
  if (maxC <= 0) return 0;
  let expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxC)) + 16));
  let denom = Math.pow(2, expShared - 24);
  if (Math.floor(maxC / denom + 0.5) === 512) {
    expShared = Math.min(31, expShared + 1);
    denom *= 2.0;
  }
  const rm = Math.max(0, Math.min(511, Math.floor(cr / denom + 0.5)));
  const gm = Math.max(0, Math.min(511, Math.floor(cg / denom + 0.5)));
  const bm = Math.max(0, Math.min(511, Math.floor(cb / denom + 0.5)));
  return ((expShared << 27) | (bm << 18) | (gm << 9) | rm) >>> 0;
}

function packOct8(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const t0 = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const t1 = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = t0; oy = t1;
  }
  const qx = Math.max(0, Math.min(255, Math.round((ox * 0.5 + 0.5) * 255)));
  const qy = Math.max(0, Math.min(255, Math.round((oy * 0.5 + 0.5) * 255)));
  return [qx, qy];
}

// 8 bytes: place in the cell (3 x 4 bits), normal (2 x 8), two-sided flag, main axis of the normal (3 bits);
// then colour (5 + 6 + 5 bits, square roots) and the part of the cell the surface covers (4 x 4 bits).
function packBitSurfel(lx4, ly4, lz4, nx, ny, nz, ds, axis, ext, ar, ag, ab) {
  const [qx, qy] = packOct8(nx, ny, nz);
  const w0 = (
    (lx4 & 15) |
    ((ly4 & 15) << 4) |
    ((lz4 & 15) << 8) |
    ((qx & 255) << 12) |
    ((qy & 255) << 20) |
    ((ds ? 1 : 0) << 28) |
    ((axis & 7) << 29)
  ) >>> 0;
  const c = (v, m) => Math.round(Math.sqrt(Math.max(0, Math.min(1, v))) * m);
  const w1 = (c(ar, 31) | (c(ag, 63) << 5) | (c(ab, 31) << 11) |
    (ext[0] << 16) | (ext[1] << 20) | (ext[2] << 24) | (ext[3] << 28)) >>> 0;
  return [w0, w1];
}

// The part of a triangle inside one grid cell, in grid units: [area seen along "flat", centre xyz, lowest xyz, highest xyz].
const clipA = new Float64Array(48), clipB = new Float64Array(48);
function clipToCell(tri, fx, fy, fz, flat, out) {
  let src = clipA, dst = clipB, n = 3;
  for (let i = 0; i < 9; i++) src[i] = tri[i];
  const lo = [fx, fy, fz];
  for (let a = 0; a < 3; a++) for (let side = 0; side < 2; side++) {
    const lim = lo[a] + side, sg = side ? -1 : 1;
    let m = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const di = (src[i * 3 + a] - lim) * sg, dj = (src[j * 3 + a] - lim) * sg;
      if (di >= 0) { for (let k = 0; k < 3; k++) dst[m * 3 + k] = src[i * 3 + k]; m++; }
      if ((di > 0 && dj < 0) || (di < 0 && dj > 0)) {
        const f = di / (di - dj);
        for (let k = 0; k < 3; k++) dst[m * 3 + k] = k === a ? lim : src[i * 3 + k] + (src[j * 3 + k] - src[i * 3 + k]) * f;
        m++;
      }
    }
    if (m === 0) return false;
    n = m;
    const t = src; src = dst; dst = t;
  }
  const u = (flat + 1) % 3, v = (flat + 2) % 3;
  let area = 0;
  for (let k = 0; k < 3; k++) { out[1 + k] = 0; out[4 + k] = Infinity; out[7 + k] = -Infinity; }
  let mid = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    const x = src[i * 3 + k];
    mid[k] += x / n; out[4 + k] = Math.min(out[4 + k], x); out[7 + k] = Math.max(out[7 + k], x);
  }
  for (let i = 1; i + 1 < n; i++) {
    const w = Math.abs((src[i * 3 + u] - src[u]) * (src[i * 3 + 3 + v] - src[v]) - (src[i * 3 + v] - src[v]) * (src[i * 3 + 3 + u] - src[u])) * 0.5;
    area += w;
    for (let k = 0; k < 3; k++) out[1 + k] += w * (src[k] + src[i * 3 + k] + src[i * 3 + 3 + k]) / 3;
  }
  out[0] = area;
  for (let k = 0; k < 3; k++) out[1 + k] = area > 1e-12 ? out[1 + k] / area : mid[k];
  return true;
}

function eulerBasis(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  return [
    [cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr],
    [-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr],
    [sy * cp, -sp, cy * cp],
  ];
}

function normalize3(v, fallback = [0, 1, 0]) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : fallback.slice();
}

// Finds samples that lie inside a solid, such as the floor under a wall or the end of a column in its base:
// most rays leaving such a point meet the back of a triangle first. Those points are black, and mixing them
// with their visible neighbours used to take away up to 40% of the light in enclosed places.
function makeBuriedTest(pos, idx, nTris, lo, span, dim) {
  const [X, Y, Z] = dim, sz = span.map((s, a) => s / dim[a]);
  const cell = (v, a) => Math.max(0, Math.min(dim[a] - 1, Math.floor((v - lo[a]) / sz[a])));
  const vi = (t, k) => (idx ? idx[t * 3 + k] : t * 3 + k) * 3;
  const range = t => [0, 1, 2].map(a => {
    const p = pos[vi(t, 0) + a], q = pos[vi(t, 1) + a], r = pos[vi(t, 2) + a];
    return [cell(Math.min(p, q, r) - 1e-4, a), cell(Math.max(p, q, r) + 1e-4, a)];
  });
  const start = new Uint32Array(X * Y * Z + 1);
  const each = fn => {
    for (let t = 0; t < nTris; t++) {
      const [x, y, z] = range(t);
      for (let k = z[0]; k <= z[1]; k++) for (let j = y[0]; j <= y[1]; j++) for (let i = x[0]; i <= x[1]; i++) fn((k * Y + j) * X + i, t);
    }
  };
  each(c => { start[c + 1]++; });
  for (let c = 0; c < X * Y * Z; c++) start[c + 1] += start[c];
  const at = start.slice(), list = new Uint32Array(start[X * Y * Z]);
  each((c, t) => { list[at[c]++] = t; });

  const seesBack = (o, d) => {
    const c = [0, 1, 2].map(a => cell(o[a], a));
    const step = d.map(v => (v >= 0 ? 1 : -1));
    const inv = d.map(v => 1 / (Math.abs(v) < 1e-9 ? 1e-9 : v));
    const tn = [0, 1, 2].map(a => (lo[a] + (c[a] + (d[a] >= 0 ? 1 : 0)) * sz[a] - o[a]) * (d[a] >= 0 ? Math.abs(inv[a]) : -Math.abs(inv[a])));
    const td = [0, 1, 2].map(a => Math.abs(inv[a] * sz[a]));
    let best = Infinity, back = false;
    for (;;) {
      const id = (c[2] * Y + c[1]) * X + c[0];
      for (let q = start[id]; q < start[id + 1]; q++) {
        const A = vi(list[q], 0), B = vi(list[q], 1), C = vi(list[q], 2);
        const e1x = pos[B] - pos[A], e1y = pos[B + 1] - pos[A + 1], e1z = pos[B + 2] - pos[A + 2];
        const e2x = pos[C] - pos[A], e2y = pos[C + 1] - pos[A + 1], e2z = pos[C + 2] - pos[A + 2];
        const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-12) continue;
        const sx = o[0] - pos[A], sy = o[1] - pos[A + 1], sz2 = o[2] - pos[A + 2];
        const u = (sx * px + sy * py + sz2 * pz) / det;
        if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz2 * e1y, qy = sz2 * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
        if (v < 0 || u + v > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (t > 1e-5 && t < best) { best = t; back = det < 0; } // det < 0: travelling with the triangle's normal
      }
      const a = tn[0] <= tn[1] && tn[0] <= tn[2] ? 0 : (tn[1] <= tn[2] ? 1 : 2);
      if (best <= tn[a]) return back;
      c[a] += step[a];
      if (c[a] < 0 || c[a] >= dim[a]) return best < Infinity && back;
      tn[a] += td[a];
    }
  };
  return (px, py, pz, n) => {
    const e = 0.002, o = [px + n[0] * e, py + n[1] * e, pz + n[2] * e];
    const up = Math.abs(n[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const x = normalize3([n[1] * up[2] - n[2] * up[1], n[2] * up[0] - n[0] * up[2], n[0] * up[1] - n[1] * up[0]]);
    const y = [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]];
    let backs = seesBack(o, n) ? 1 : 0;
    for (let k = 0; k < 4; k++) {
      const f = k * Math.PI / 2 + 0.4, u = 0.8 * Math.cos(f), v = 0.8 * Math.sin(f);
      if (seesBack(o, [0, 1, 2].map(a => n[a] * 0.6 + x[a] * u + y[a] * v))) backs++;
    }
    return backs >= 3;
  };
}

function halton(index, base) {
  let f = 1, r = 0, i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

const MAX_BREACHES = 8;
const MAX_DYN_BOXES = 12;
const DYN_MICRO_PER_BOX = 96; // 6 faces * 4x4
const TOTAL_DYN_MICRO = MAX_DYN_BOXES * DYN_MICRO_PER_BOX; // 1,152

// ============================================================================
// 1. WGSL Shaders
// ============================================================================
const WGSL_BIT_PACK = /* wgsl */`
fn packRGB9E5(rgbIn: vec3f) -> u32 {
  let c = clamp(rgbIn, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC <= 1e-7) { return 0u; }
  var expShared = clamp(i32(floor(log2(maxC))) + 16, 0, 31);
  var scale = exp2(f32(24 - expShared));
  if (u32(floor(maxC * scale + 0.5)) >= 512u && expShared < 31) {
    expShared += 1;
    scale *= 0.5;
  }
  let rm = min(u32(floor(c.r * scale + 0.5)), 511u);
  let gm = min(u32(floor(c.g * scale + 0.5)), 511u);
  let bm = min(u32(floor(c.b * scale + 0.5)), 511u);
  return (u32(expShared) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

fn unpackRGB9E5(u: u32) -> vec3f {
  let rm = f32(u & 0x1ffu);
  let gm = f32((u >> 9u) & 0x1ffu);
  let bm = f32((u >> 18u) & 0x1ffu);
  let expShared = i32((u >> 27u) & 0x1fu);
  let sc = exp2(f32(expShared - 24));
  return vec3f(rm, gm, bm) * sc;
}

fn unpackOct8(qx: u32, qy: u32) -> vec3f {
  var ox = f32(qx) * (2.0 / 255.0) - 1.0;
  var oy = f32(qy) * (2.0 / 255.0) - 1.0;
  let oz = 1.0 - abs(ox) - abs(oy);
  if (oz < 0.0) {
    let t = -oz;
    ox += select(t, -t, (ox >= 0.0));
    oy += select(t, -t, (oy >= 0.0));
  }
  return normalize(vec3f(ox, oy, oz));
}

struct UnpackedBitSurf {
  localFrac: vec3f,
  nor: vec3f,
  alb: vec3f,
  lo: vec3f, // the part of the cell the surface covers, 0..1 with a small margin
  hi: vec3f,
  ds: f32,
};

fn unpackBitSurf(g: vec2u) -> UnpackedBitSurf {
  let w0 = g.x;
  let w1 = g.y;
  var r: UnpackedBitSurf;
  r.localFrac = (vec3f(vec3u(w0, w0 >> 4u, w0 >> 8u) & vec3u(15u)) + vec3f(0.5)) * 0.0625;
  r.nor = unpackOct8((w0 >> 12u) & 255u, (w0 >> 20u) & 255u);
  r.ds = f32((w0 >> 28u) & 1u);
  let c = vec3f(f32(w1 & 31u), f32((w1 >> 5u) & 63u), f32((w1 >> 11u) & 31u)) / vec3f(31.0, 63.0, 31.0);
  r.alb = c * c;
  let e = vec4f((vec4u(w1) >> vec4u(16u, 20u, 24u, 28u)) & vec4u(15u));
  let a = vec2f(e.x, e.z) * 0.0625 - vec2f(0.02);
  let b = (vec2f(e.y, e.w) + vec2f(1.0)) * 0.0625 + vec2f(0.02);
  switch (w0 >> 29u) {
    case 0u: { r.lo = vec3f(-0.15, a.x, a.y); r.hi = vec3f(1.15, b.x, b.y); }
    case 1u: { r.lo = vec3f(a.y, -0.15, a.x); r.hi = vec3f(b.y, 1.15, b.x); }
    default: { r.lo = vec3f(a.x, a.y, -0.15); r.hi = vec3f(b.x, b.y, 1.15); }
  }
  return r;
}

fn bitRank64(mLo: u32, mHi: u32, bit: u32) -> u32 {
  if (bit < 32u) {
    let mask = (1u << bit) - 1u;
    return countOneBits(mLo & mask);
  }
  let mask = (1u << (bit - 32u)) - 1u;
  return countOneBits(mLo) + countOneBits(mHi & mask);
}
`;

const WGSL_DYN_STRUCTS = /* wgsl */`
struct DynBox {
  center_hx: vec4f,
  ax_hy: vec4f,
  ay_hz: vec4f,
  az_idx: vec4f,
  alb_pad: vec4f,
  emit_pad: vec4f,
  aabbMin_pad: vec4f,
  aabbMax_pad: vec4f,
};

struct DynU {
  cfg: vec4f,           // x: nBreaches, y: nBoxes, z: topoResetFlag, w: frameIdx
  gMin_radStep: vec4f,  // xyz: boundsMin, w: radStep
  fInv_pad: vec4f,      // xyz: gridDim / span, w: numBricks
  cSz_pad: vec4f,       // xyz: cellSz, w: coarseU32
  cDim_u: vec4u,        // xyz: brickDim (CX,CY,CZ), w: numBricks
  metaOff0: vec4u,      // x: offCoarse, y: offBrickBase, z: offDynBrick, w: offFineLive
  metaOff1: vec4u,      // x: offFineStatic, y: offDynRad, z: fineX, w: fineY
  metaOff2: vec4u,      // x: fineZ, y: coarseU32, z: 1 = drop history near any change, w: 0
  breaches: array<vec4f, 8>,
  prevBreaches: array<vec4f, 8>,
  boxes: array<DynBox, 12>,
  prevBoxMin: array<vec4f, 12>,
  prevBoxMax: array<vec4f, 12>,
};

struct ObbHit {
  hit: bool,
  t: f32,
  face: u32,
  fu: f32,
  fv: f32,
  nor: vec3f,
};

fn intersectDynObb(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32, bx: DynBox) -> ObbHit {
  var res: ObbHit;
  res.hit = false; res.t = tMax; res.face = 0u; res.fu = 0.5; res.fv = 0.5; res.nor = vec3f(0.0, 1.0, 0.0);
  let rel = ro - bx.center_hx.xyz;
  let he = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w);
  let lo = vec3f(dot(rel, bx.ax_hy.xyz), dot(rel, bx.ay_hz.xyz), dot(rel, bx.az_idx.xyz));
  let ld = vec3f(dot(rd, bx.ax_hy.xyz), dot(rd, bx.ay_hz.xyz), dot(rd, bx.az_idx.xyz));
  let invL = vec3f(
    select(1.0 / ld.x, 1e9, (abs(ld.x) < 1e-7)),
    select(1.0 / ld.y, 1e9, (abs(ld.y) < 1e-7)),
    select(1.0 / ld.z, 1e9, (abs(ld.z) < 1e-7))
  );
  let t0 = (-he - lo) * invL;
  let t1 = ( he - lo) * invL;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tEnter = max(tlo.x, max(tlo.y, tlo.z));
  let tExit  = min(thi.x, min(thi.y, thi.z));
  if (tEnter > tExit || tExit <= tMin || tEnter >= tMax) { return res; }
  let tHit = select(tExit, tEnter, (tEnter > tMin));
  if (tHit <= tMin || tHit >= tMax) { return res; }

  let lp = lo + ld * tHit;
  let u3 = clamp(lp / max(he, vec3f(1e-4)), vec3f(-1.0), vec3f(1.0));
  var face = 0u;
  var fu = 0.5;
  var fv = 0.5;
  var wn = bx.ax_hy.xyz;
  if (tEnter > tMin) {
    if (tlo.x >= tlo.y && tlo.x >= tlo.z) {
      let sgn = select(1.0, -1.0, (ld.x > 0.0));
      face = select(1u, 0u, (sgn > 0.0));
      wn = bx.ax_hy.xyz * sgn;
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (tlo.y >= tlo.z) {
      let sgn = select(1.0, -1.0, (ld.y > 0.0));
      face = select(3u, 2u, (sgn > 0.0));
      wn = bx.ay_hz.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      let sgn = select(1.0, -1.0, (ld.z > 0.0));
      face = select(5u, 4u, (sgn > 0.0));
      wn = bx.az_idx.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  } else {
    let au = abs(u3);
    if (au.x >= au.y && au.x >= au.z) {
      face = select(1u, 0u, (u3.x >= 0.0));
      wn = bx.ax_hy.xyz * select(-1.0, 1.0, (u3.x >= 0.0));
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (au.y >= au.z) {
      face = select(3u, 2u, (u3.y >= 0.0));
      wn = bx.ay_hz.xyz * select(-1.0, 1.0, (u3.y >= 0.0));
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      face = select(5u, 4u, (u3.z >= 0.0));
      wn = bx.az_idx.xyz * select(-1.0, 1.0, (u3.z >= 0.0));
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  }
  res.hit = true; res.t = tHit; res.face = face; res.fu = fu; res.fv = fv; res.nor = wn;
  return res;
}
`;

const WGSL_BREACH_HELPER = /* wgsl */`
fn isPointBreached(p: vec3f) -> bool {
  let nb = u32(du.cfg.x + 0.5);
  for (var i = 0u; i < 8u; i++) {
    if (i >= nb) { break; }
    let b = du.breaches[i];
    if (b.w <= 0.0) { continue; }
    let d = p - b.xyz;
    if (dot(d, d) < b.w * b.w) { return true; }
  }
  return false;
}
`;

const WGSL_AIR = /* wgsl */`
// Light arriving at a point in open air on a surface facing n, over pi. Each of the 6 stored directions covers
// the 60% of its hemisphere's light nearest its axis; the rest comes from the four directions around it.
fn openAirLight(uvw: vec3f, n: vec3f, tex: texture_3d<f32>, smp: sampler) -> vec3f {
  let h = 0.5 / 32.0;
  let zc = clamp(uvw.z, h, 1.0 - h);
  var f: array<vec3f, 6>;
  var total = vec3f(0.0);
  for (var i = 0u; i < 6u; i++) {
    f[i] = textureSampleLevel(tex, smp, vec3f(uvw.xy, (f32(i) + zc) / 6.0), 0.0).rgb;
    total += f[i];
  }
  let w = n * n;
  var e = vec3f(0.0);
  for (var a = 0u; a < 3u; a++) {
    let front = select(f[a * 2u + 1u], f[a * 2u], n[a] >= 0.0);
    e += w[a] * (0.6 * front + 0.1 * (total - f[a * 2u] - f[a * 2u + 1u]));
  }
  return e;
}
`;

const WGSL_GI_COMMON = WGSL_BIT_PACK + WGSL_DYN_STRUCTS + /* wgsl */`
struct EvalSurfel {
  p_r: vec4f,
  n_ds: vec4f,
  alb_p: vec4f,
};

struct GiU {
  counts: vec4f,      // x: nEvalSurfels, y: nCacheSurfels, z: raysPerSurfel, w: frameIdx
  cfg: vec4f,         // x: bounceGain, y: emaAlpha, z: multiBounceFeedback, w: maxTraceDist
  sunDir_int: vec4f,  // xyz: sunDir, w: sunIntensity
  sunCol_pad: vec4f,  // rgb: sunColor, w: 0
  skyTop_pad: vec4f,  // rgb: skyColor, w: 0
  skyBot_pad: vec4f,  // rgb: skyBottom, w: 0
  gridMin: vec4f,     // xyz: boundsMin, w: radStep
  gridSpanInv: vec4f, // xyz: 1 / (boundsMax - boundsMin), w: 0
  fineInv: vec4f,     // xyz: fineDim / span, w: 0
  fineDim: vec4f,     // xyz: (FX, FY, FZ), w: 0
  coarseInv: vec4f,   // xyz: coarseDim / span, w: 0
  coarseDim: vec4f,   // xyz: (CX, CY, CZ), w: 0
  probeDim: vec4f,    // xyz: (PX, PY, PZ), w: probeRadiusSq
};

fn hashU32(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn evalSkyEnv(d: vec3f, gu: GiU) -> vec3f {
  let tUp = pow(clamp(d.y, 0.0, 1.0), 0.55);
  let upCol = mix(gu.skyBot_pad.rgb * 1.15 + gu.skyTop_pad.rgb * 0.35, gu.skyTop_pad.rgb, tUp);
  if (d.y < 0.0) {
    return mix(upCol, gu.skyBot_pad.rgb * 0.65, clamp(-d.y * 3.0, 0.0, 1.0));
  }
  let sunCos = max(dot(d, gu.sunDir_int.xyz), 0.0);
  return upCol + gu.sunCol_pad.rgb * (pow(sunCos, 16.0) * 0.18);
}

fn sampleHemiCos(n: vec3f, u1: f32, phi: f32) -> vec3f {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), (abs(n.x) > 0.9));
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  let sinT = sqrt(clamp(u1, 0.0, 1.0));
  let cosT = sqrt(max(1.0 - u1, 0.0));
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

fn sampleProbeTexInternal(
  p: vec3f, n: vec3f, gu: GiU,
  probeTex: texture_3d<f32>, probeSamp: sampler
) -> vec3f {
  let cellSz = 1.0 / max(gu.gridSpanInv.xyz * gu.probeDim.xyz, vec3f(1e-4));
  let pOff = p + n * (0.30 * length(n * cellSz));
  let uvw = clamp((pOff - gu.gridMin.xyz) * gu.gridSpanInv.xyz, vec3f(0.0), vec3f(1.0));
  let halfZ = 0.5 / max(gu.probeDim.z, 1.0);
  let zc = clamp(uvw.z, halfZ, 1.0 - halfZ);
  let fx = select(1.0, 0.0, (n.x >= 0.0));
  let fy = select(3.0, 2.0, (n.y >= 0.0));
  let fz = select(5.0, 4.0, (n.z >= 0.0));
  let cx = textureSampleLevel(probeTex, probeSamp, vec3f(uvw.x, uvw.y, (fx + zc) / 6.0), 0.0).rgb;
  let cy = textureSampleLevel(probeTex, probeSamp, vec3f(uvw.x, uvw.y, (fy + zc) / 6.0), 0.0).rgb;
  let cz = textureSampleLevel(probeTex, probeSamp, vec3f(uvw.x, uvw.y, (fz + zc) / 6.0), 0.0).rgb;
  let n2 = n * n;
  return cx * n2.x + cy * n2.y + cz * n2.z;
}
`;

// Smoke and fire from BitMipVolumetrics.getMedium(), as surfaces see them.
const wgslMedium = (group, buf, sun, vis, samp) => /* wgsl */`
struct Medium { bounds_on: vec4f, invSize: vec4f, cfg: vec4f, fire: vec4f, fireSize: vec4f }; // fire: middle, w > 0 while it burns; fireSize: half width, half height
@group(${group}) @binding(${buf}) var<uniform> medium: Medium;
@group(${group}) @binding(${sun}) var mediumSunTex: texture_3d<f32>;
@group(${group}) @binding(${vis}) var fireVisTex: texture_3d<f32>;
@group(${group}) @binding(${samp}) var mediumSamp: sampler;

// Share of the sun that gets through the smoke to this point.
fn sampleSmokeSun(p: vec3f) -> f32 {
  if (medium.bounds_on.w < 0.5) { return 1.0; }
  let uvw = (p - medium.bounds_on.xyz) * medium.invSize.xyz;
  if (any(uvw < vec3f(-0.02)) || any(uvw > vec3f(1.0))) { return 1.0; }
  let t = textureSampleLevel(mediumSunTex, mediumSamp, uvw, 0.0).g;
  return t * t;
}

// Light from the fire on a surface at p facing n, in the units of sunColor * dot(n, sunDir). The grid holds
// the sum of direction times light over the visible flames (w: the sum of light alone) in its first half along z,
// and the colour of that light in its second.
fn sampleFireLight(p: vec3f, n: vec3f) -> vec3f {
  if (medium.bounds_on.w < 0.5 || medium.fire.w <= 0.0) { return vec3f(0.0); }
  let dim = vec3f(textureDimensions(fireVisTex)) * vec3f(1.0, 1.0, 0.5);
  let lift = n * 0.5 / (medium.invSize.xyz * dim); // read half a cell off the surface, clear of the wall behind it
  var u = (p + lift - medium.bounds_on.xyz) * medium.invSize.xyz;
  u.z = clamp(u.z, 0.5 / dim.z, 1.0 - 0.5 / dim.z) * 0.5;
  let v = textureSampleLevel(fireVisTex, mediumSamp, u, 0.0);
  let c = textureSampleLevel(fireVisTex, mediumSamp, u + vec3f(0.0, 0.0, 0.5), 0.0).rgb;
  // From there back to the surface: the flames keep their place, so their direction and distance change a little
  let mean = v.xyz / max(v.w, 1e-6);
  let far = length(medium.fire.xyz - p - lift);
  let back = mean * far + lift;
  let k = min(far * far / max(dot(back, back), 0.05), 2.0);
  let dir = back * (v.w * k / max(length(back), 0.05)) * length(mean);
  let light = v.w * k;
  // Exact while all of the flames are above the surface's horizon, a smooth fade while they cross it
  let m = dot(dir, n);
  let w = 1.2 * sqrt(max(light * light - dot(dir, dir), 0.0)) + 1e-6;
  let e = select(select((m + w) * (m + w) / (4.0 * w), 0.0, m < -w), m, m > w);
  return c * (e / max(v.w, 1e-6));
}
`;

// Pass 1: Live GPU Dynamic-Topology 64-Bit Bitfield Updater (< 0.02 ms)
const SHADER_BIT_UPDATE_DYN = WGSL_BIT_PACK + WGSL_DYN_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read_write> bitGridMeta: array<u32>;
@group(0) @binding(2) var<storage, read_write> prevDynState: array<u32>;
@group(0) @binding(3) var<storage, read_write> dirtyBrickMask: array<u32>;

var<workgroup> shOcc: array<u32, 32>;
var<workgroup> shDirty: array<u32, 32>;

fn aabbIntersectsSphere(bMin: vec3f, bMax: vec3f, cen: vec3f, rad: f32) -> bool {
  let cl = clamp(cen, bMin, bMax);
  let d = cen - cl;
  return dot(d, d) <= rad * rad;
}

fn aabbOverlap(aMin: vec3f, aMax: vec3f, bMin: vec3f, bMax: vec3f) -> bool {
  return all(aMin <= bMax) && all(bMin <= aMax);
}

@compute @workgroup_size(32)
fn csBitUpdateDyn(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let bId = wid.x * 32u + lid.x;
  let numBricks = du.cDim_u.w;
  let isValid = bId < numBricks;

  var occBit = 0u;
  var dirtyBit = 0u;

  if (isValid) {
    let CX = du.cDim_u.x;
    let CY = du.cDim_u.y;
    let slice = CX * CY;
    let cz = bId / slice;
    let rem = bId - cz * slice;
    let cy = rem / CX;
    let cx = rem - cy * CX;

    let gMin = du.gMin_radStep.xyz;
    let cellSz = du.cSz_pad.xyz;
    let brickSz = cellSz * 4.0;
    let bMin = gMin + vec3f(f32(cx), f32(cy), f32(cz)) * brickSz;
    let bMax = bMin + brickSz;
    let bCenter = (bMin + bMax) * 0.5;
    let bHalfDiag = length(brickSz * 0.5);
    let vHalfDiag = length(cellSz * 0.5);

    let offCoarse = du.metaOff0.x;
    let offDynBrick = du.metaOff0.z;
    let offFineLive = du.metaOff0.w;
    let offFineStatic = du.metaOff1.x;

    let sLoInit = bitGridMeta[offFineStatic + bId * 2u];
    let sHiInit = bitGridMeta[offFineStatic + bId * 2u + 1u];
    var liveLo = sLoInit;
    var liveHi = sHiInit;
    let prevLo = prevDynState[bId * 2u];
    let prevHi = prevDynState[bId * 2u + 1u];
    let prevDMask = prevDynState[numBricks * 2u + bId];

    var brickDirty = du.cfg.z > 0.5;

    // 1. Carve active spherical breaches out of the 64-bit live occupancy bitfield
    let nb = u32(du.cfg.x + 0.5);
    for (var bi = 0u; bi < 8u; bi++) {
      let curB = du.breaches[bi];
      let prvB = du.prevBreaches[bi];
      let bDelta = length(curB.xyz - prvB.xyz) + abs(curB.w - prvB.w);
      if (bDelta > 1e-4) {
        if ((curB.w > 0.0 && aabbIntersectsSphere(bMin, bMax, curB.xyz, curB.w + 0.45)) ||
            (prvB.w > 0.0 && aabbIntersectsSphere(bMin, bMax, prvB.xyz, prvB.w + 0.45))) {
          brickDirty = true;
        }
      }
      if (bi >= nb || curB.w <= 0.0) { continue; }
      if (!aabbIntersectsSphere(bMin, bMax, curB.xyz, curB.w)) { continue; }
      let distB = length(bCenter - curB.xyz);
      if (distB + bHalfDiag < curB.w) {
        liveLo = 0u; liveHi = 0u;
      } else if ((liveLo | liveHi) != 0u) {
        let rInner = max(curB.w - vHalfDiag * 0.5, 0.0);
        let rInner2 = rInner * rInner;
        for (var bit = 0u; bit < 64u; bit++) {
          let hasBit = select((liveHi >> (bit - 32u)) & 1u, (liveLo >> bit) & 1u, (bit < 32u));
          if (hasBit == 0u) { continue; }
          let lx = bit & 3u;
          let ly = (bit >> 2u) & 3u;
          let lz = (bit >> 4u) & 3u;
          let vc = bMin + (vec3f(f32(lx), f32(ly), f32(lz)) + vec3f(0.5)) * cellSz;
          let d = vc - curB.xyz;
          if (dot(d, d) < rInner2) {
            if (bit < 32u) { liveLo &= ~(1u << bit); }
            else { liveHi &= ~(1u << (bit - 32u)); }
          }
        }
      }
    }

    // 2. Stamp up to 12 dynamic OBBs into fineMaskLive + dynBrickMask
    var dMask = 0u;
    let ns = u32(du.cfg.y + 0.5);
    for (var si = 0u; si < 12u; si++) {
      let bx = du.boxes[si];
      let pMin = du.prevBoxMin[si].xyz;
      let pMax = du.prevBoxMax[si].xyz;
      let sMoved = any(abs(bx.aabbMin_pad.xyz - pMin) > vec3f(1e-4)) || any(abs(bx.aabbMax_pad.xyz - pMax) > vec3f(1e-4));
      if (sMoved && aabbOverlap(bMin, bMax, pMin, pMax)) {
        brickDirty = true;
      }
      if (si >= ns) { continue; }
      if (!aabbOverlap(bMin, bMax, bx.aabbMin_pad.xyz, bx.aabbMax_pad.xyz)) { continue; }
      dMask |= (1u << si);
      if (sMoved) { brickDirty = true; }
      let hePad = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w) + vec3f(vHalfDiag);
      for (var bit = 0u; bit < 64u; bit++) {
        let lx = bit & 3u;
        let ly = (bit >> 2u) & 3u;
        let lz = (bit >> 4u) & 3u;
        let vc = bMin + (vec3f(f32(lx), f32(ly), f32(lz)) + vec3f(0.5)) * cellSz;
        let rel = vc - bx.center_hx.xyz;
        let loc = vec3f(dot(rel, bx.ax_hy.xyz), dot(rel, bx.ay_hz.xyz), dot(rel, bx.az_idx.xyz));
        if (all(abs(loc) <= hePad)) {
          if (bit < 32u) { liveLo |= (1u << bit); }
          else { liveHi |= (1u << (bit - 32u)); }
        }
      }
    }

    let maskModified = (liveLo != sLoInit) || (liveHi != sHiInit);
    let dMaskStored = dMask | select(0u, 0x80000000u, maskModified);

    if (liveLo != prevLo || liveHi != prevHi || dMaskStored != prevDMask) {
      brickDirty = true;
    }

    bitGridMeta[offFineLive + bId * 2u] = liveLo;
    bitGridMeta[offFineLive + bId * 2u + 1u] = liveHi;
    bitGridMeta[offDynBrick + bId] = dMaskStored;
    prevDynState[bId * 2u] = liveLo;
    prevDynState[bId * 2u + 1u] = liveHi;
    prevDynState[numBricks * 2u + bId] = dMaskStored;

    if ((liveLo | liveHi) != 0u || dMask != 0u) { occBit = 1u << lid.x; }
    if (brickDirty) { dirtyBit = 1u << lid.x; }
  }

  shOcc[lid.x] = occBit;
  shDirty[lid.x] = dirtyBit;
  workgroupBarrier();
  if (lid.x < 16u) { shOcc[lid.x] |= shOcc[lid.x + 16u]; shDirty[lid.x] |= shDirty[lid.x + 16u]; }
  workgroupBarrier();
  if (lid.x < 8u)  { shOcc[lid.x] |= shOcc[lid.x + 8u];  shDirty[lid.x] |= shDirty[lid.x + 8u];  }
  workgroupBarrier();
  if (lid.x < 4u)  { shOcc[lid.x] |= shOcc[lid.x + 4u];  shDirty[lid.x] |= shDirty[lid.x + 4u];  }
  workgroupBarrier();
  if (lid.x < 2u)  { shOcc[lid.x] |= shOcc[lid.x + 2u];  shDirty[lid.x] |= shDirty[lid.x + 2u];  }
  workgroupBarrier();
  if (lid.x == 0u && wid.x < du.metaOff2.y) {
    bitGridMeta[du.metaOff0.x + wid.x] = shOcc[0] | shOcc[1];
    dirtyBrickMask[wid.x] = shDirty[0] | shDirty[1];
  }
}
`;

// Shared 2-level bitfield visibility ray (used by csBitRelight & csBitRelightDyn for instant shadow-map-free sun occlusion!)
const WGSL_BIT_SHADOW_RAY = /* wgsl */`
fn traceBitSunVis(
  p: vec3f, n: vec3f, sunDir: vec3f,
  gu: GiU, du: DynU,
  bitGridMeta: ptr<storage, array<u32>, read>
) -> f32 {
  let gMin = gu.gridMin.xyz;
  let fInv = gu.fineInv.xyz;
  let cellSz = 1.0 / fInv;
  let fDim = vec3i(gu.fineDim.xyz);
  let cDim = vec3i(gu.coarseDim.xyz);
  let cInv = gu.coarseInv.xyz;
  let cCellSz = cellSz * 4.0;
  let gMax = gMin + vec3f(fDim) * cellSz;

  let ro = p + n * (max(cellSz.x, max(cellSz.y, cellSz.z)) * 0.12);

  let safeRd = vec3f(
    select(sunDir.x, select(-1e-6, 1e-6, (sunDir.x >= 0.0)), (abs(sunDir.x) < 1e-6)),
    select(sunDir.y, select(-1e-6, 1e-6, (sunDir.y >= 0.0)), (abs(sunDir.y) < 1e-6)),
    select(sunDir.z, select(-1e-6, 1e-6, (sunDir.z >= 0.0)), (abs(sunDir.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;

  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), thi.z);
  if (tEnter >= tExit) { return 1.0; }

  let stepSign = vec3i(select(-1, 1, (sunDir.x >= 0.0)), select(-1, 1, (sunDir.y >= 0.0)), select(-1, 1, (sunDir.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (sunDir.x >= 0.0)), select(0.0, 1.0, (sunDir.y >= 0.0)), select(0.0, 1.0, (sunDir.z >= 0.0)));

  let pStart = ro + sunDir * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - gMin) * cInv)), vec3i(0), cDim - vec3i(1));
  var cTNext = (gMin + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(cellSz * invD);

  let offCoarse = du.metaOff0.x;
  let offDynBrick = du.metaOff0.z;
  let offFineLive = du.metaOff0.w;
  let offFineStatic = du.metaOff1.x;
  let offBrickBase = du.metaOff0.y;
  let CX = cDim.x;
  let CY = cDim.y;
  let maxCoarse = cDim.x + cDim.y + cDim.z + 2;

  var tCur = tEnter;
  var testedDyn = 0u;

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
    let bId = u32((cCell.z * CY + cCell.y) * CX + cCell.x);

    let cWord = (*bitGridMeta)[offCoarse + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = (*bitGridMeta)[offDynBrick + bId];
      var dm = (dRaw & 0x0fffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(ro, sunDir, 0.01, tExit, du.boxes[k]);
        if (oh.hit) { return 0.0; }
      }

      let lLo = (*bitGridMeta)[offFineLive + bId * 2u];
      let lHi = (*bitGridMeta)[offFineLive + bId * 2u + 1u];
      let boxed = (dRaw & 0x80000000u) != 0u; // a moving box covers some cells of this brick
      if ((lLo | lHi) != 0u) {
        let pF = ro + sunDir * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - gMin) * fInv)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (gMin + (vec3f(fBase + lCell) + stepOff) * cellSz - ro) * invD;
        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(lHi, lLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            // Blocked only by the part of the cell the surface really covers
            let sLo = select(lLo, (*bitGridMeta)[offFineStatic + bId * 2u], boxed);
            let sHi = select(lHi, (*bitGridMeta)[offFineStatic + bId * 2u + 1u], boxed);
            let isWall = ((select(sHi, sLo, bit < 32u) >> (bit & 31u)) & 1u) != 0u;
            if (isWall) {
              let voxelMin = gMin + vec3f(fBase + lCell) * cellSz;
              let range = occCellRange[(*bitGridMeta)[offBrickBase + bId] + bitRank64(sLo, sHi, bit)];
              let end = (range >> 4u) + (range & 15u);
              for (var q = range >> 4u; q < end; q++) {
                let us = unpackBitSurf(bitSurfGeom[q]);
                let dn = dot(sunDir, us.nor);
                if (abs(dn) < 1e-4) { continue; }
                let t = dot(voxelMin + us.localFrac * cellSz - ro, us.nor) / dn;
                if (t <= 0.02) { continue; }
                let hp = ro + sunDir * t;
                let at = (hp - voxelMin) * fInv;
                if (all(at >= us.lo) && all(at <= us.hi) && !isPointBreached(hp)) { return 0.0; }
              }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (tFNext >= tCellExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
            lCell.x += stepSign.x; fTNext.x += fTDelta.x;
          } else if (fTNext.y <= fTNext.z) {
            lCell.y += stepSign.y; fTNext.y += fTDelta.y;
          } else {
            lCell.z += stepSign.z; fTNext.z += fTDelta.z;
          }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
    }

    if (tCellExit >= tExit) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
      cCell.x += stepSign.x; cTNext.x += cTDelta.x;
    } else if (cTNext.y <= cTNext.z) {
      cCell.y += stepSign.y; cTNext.y += cTDelta.y;
    } else {
      cCell.z += stepSign.z; cTNext.z += cTDelta.z;
    }
    if (any(cCell < vec3i(0)) || any(cCell >= cDim)) { break; }
  }
  return 1.0;
}
`;

// Pass 2a: Static Cache Surfel Relight (5 storage buffers, 100% SIMD 1-thread-per-surfel)
const SHADER_BIT_RELIGHT = WGSL_GI_COMMON + WGSL_BREACH_HELPER + WGSL_BIT_SHADOW_RAY + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bitSurfCell: array<u32>;
@group(0) @binding(4) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> bitSurfRad: array<u32>;
@group(0) @binding(6) var<storage, read_write> dirtyBrickMask: array<atomic<u32>>;
@group(0) @binding(7) var probeTexIn: texture_3d<f32>;
@group(0) @binding(8) var probeSamp: sampler;
@group(0) @binding(13) var<storage, read> occCellRange: array<u32>;
${wgslMedium(0, 9, 10, 11, 12)}
@compute @workgroup_size(64)
fn csBitRelight(@builtin(global_invocation_id) id: vec3u) {
  let turns = u32(gu.sunCol_pad.w + 0.5); // every piece once in this many frames
  let q = id.x * turns + u32(gu.counts.w + 0.5) % turns;
  if (q >= u32(gu.counts.y + 0.5)) { return; }

  let coord = bitSurfCell[q];
  let fx = coord & 255u;
  let fy = (coord >> 8u) & 255u;
  let fz = (coord >> 16u) & 255u;
  let bit = (coord >> 24u) & 63u;
  let CX = du.cDim_u.x;
  let CY = du.cDim_u.y;
  let bId = ((fz >> 2u) * CY + (fy >> 2u)) * CX + (fx >> 2u);

  let offFineLive = du.metaOff0.w;
  let lWord = bitGridMeta[offFineLive + bId * 2u + (bit >> 5u)];
  if (((lWord >> (bit & 31u)) & 1u) == 0u) {
    bitSurfRad[q] = 0u;
    return;
  }

  let cellSz = 1.0 / gu.fineInv.xyz;
  let us = unpackBitSurf(bitSurfGeom[q]);
  let p = gu.gridMin.xyz + (vec3f(f32(fx), f32(fy), f32(fz)) + us.localFrac) * cellSz;
  if (isPointBreached(p)) {
    bitSurfRad[q] = 0u;
    return;
  }

  let n = us.nor;
  let alb = us.alb;
  let sunDir = gu.sunDir_int.xyz;
  let ndl = max(dot(n, sunDir), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndl > 0.0) {
    let vis = traceBitSunVis(p, n, sunDir, gu, du, &bitGridMeta);
    dirIrr = gu.sunCol_pad.rgb * (gu.sunDir_int.w * ndl * vis * sampleSmokeSun(p));
  }
  dirIrr += sampleFireLight(p, n);

  var indIrr = vec3f(0.0);
  if (gu.cfg.z > 0.01) {
    indIrr = sampleProbeTexInternal(p, n, gu, probeTexIn, probeSamp) * gu.cfg.z;
  }

  let rad = alb * dirIrr + min(alb, vec3f(0.92)) * indIrr;
  let packed = packRGB9E5(rad);
  let oldPacked = bitSurfRad[q];
  if (packed != oldPacked) {
    let oldRad = unpackRGB9E5(oldPacked);
    let oldLum = dot(oldRad, vec3f(0.299, 0.587, 0.114));
    let newLum = dot(rad, vec3f(0.299, 0.587, 0.114));
    if (abs(newLum - oldLum) > max(0.32 * oldLum, 0.18)) {
      atomicOr(&dirtyBrickMask[bId >> 5u], 1u << (bId & 31u));
    }
    bitSurfRad[q] = packed;
  }
}
`;

// Pass 2b: Dynamic OBB Micro-Surfel Relight (1,152 micro-surfels = 4.5 KB RGB9E5, bitfield-shadowed!)
const SHADER_BIT_RELIGHT_DYN = WGSL_GI_COMMON + WGSL_AIR + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read_write> bitGridMeta: array<u32>;
@group(0) @binding(3) var airTex: texture_3d<f32>;
@group(0) @binding(4) var probeSamp: sampler;
${wgslMedium(0, 9, 10, 11, 12)}
// Sun shadow visibility for dynamic box micro-surfels: tests carved static occupancy + other dynamic OBBs
// (skips selfBoxIdx so a box never self-shadows against its own inflated live occupancy bits).
fn traceBitSunVisForDyn(p: vec3f, n: vec3f, sunDir: vec3f, selfBoxIdx: u32) -> f32 {
  let gMin = gu.gridMin.xyz;
  let fInv = gu.fineInv.xyz;
  let cellSz = 1.0 / fInv;
  let fDim = vec3i(gu.fineDim.xyz);
  let cDim = vec3i(gu.coarseDim.xyz);
  let cInv = gu.coarseInv.xyz;
  let cCellSz = cellSz * 4.0;
  let gMax = gMin + vec3f(fDim) * cellSz;

  let stepBias = max(cellSz.x, max(cellSz.y, cellSz.z));
  let ro = p + n * (stepBias * 0.55) + sunDir * (stepBias * 0.35);

  let safeRd = vec3f(
    select(sunDir.x, select(-1e-6, 1e-6, (sunDir.x >= 0.0)), (abs(sunDir.x) < 1e-6)),
    select(sunDir.y, select(-1e-6, 1e-6, (sunDir.y >= 0.0)), (abs(sunDir.y) < 1e-6)),
    select(sunDir.z, select(-1e-6, 1e-6, (sunDir.z >= 0.0)), (abs(sunDir.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;

  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), thi.z);
  if (tEnter >= tExit) { return 1.0; }

  let stepSign = vec3i(select(-1, 1, (sunDir.x >= 0.0)), select(-1, 1, (sunDir.y >= 0.0)), select(-1, 1, (sunDir.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (sunDir.x >= 0.0)), select(0.0, 1.0, (sunDir.y >= 0.0)), select(0.0, 1.0, (sunDir.z >= 0.0)));

  let pStart = ro + sunDir * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - gMin) * cInv)), vec3i(0), cDim - vec3i(1));
  var cTNext = (gMin + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(cellSz * invD);

  let offCoarse = du.metaOff0.x;
  let offDynBrick = du.metaOff0.z;
  let offFineLive = du.metaOff0.w;
  let offFineStatic = du.metaOff1.x;
  let CX = cDim.x;
  let CY = cDim.y;
  let maxCoarse = cDim.x + cDim.y + cDim.z + 2;

  var tCur = tEnter;
  var testedDyn = (1u << selfBoxIdx);

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
    let bId = u32((cCell.z * CY + cCell.y) * CX + cCell.x);

    let cWord = bitGridMeta[offCoarse + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = bitGridMeta[offDynBrick + bId];
      var dm = (dRaw & 0x0fffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(ro, sunDir, 0.01, tExit, du.boxes[k]);
        if (oh.hit) { return 0.0; }
      }

      // Test only static (possibly breach-carved) occupancy bits so dynamic boxes never self-shadow
      let lLo = bitGridMeta[offFineLive + bId * 2u] & bitGridMeta[offFineStatic + bId * 2u];
      let lHi = bitGridMeta[offFineLive + bId * 2u + 1u] & bitGridMeta[offFineStatic + bId * 2u + 1u];
      if ((lLo | lHi) != 0u) {
        let pF = ro + sunDir * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - gMin) * fInv)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (gMin + (vec3f(fBase + lCell) + stepOff) * cellSz - ro) * invD;
        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(lHi, lLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            return 0.0;
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (tFNext >= tCellExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
            lCell.x += stepSign.x; fTNext.x += fTDelta.x;
          } else if (fTNext.y <= fTNext.z) {
            lCell.y += stepSign.y; fTNext.y += fTDelta.y;
          } else {
            lCell.z += stepSign.z; fTNext.z += fTDelta.z;
          }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
    }

    if (tCellExit >= tExit) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
      cCell.x += stepSign.x; cTNext.x += cTDelta.x;
    } else if (cTNext.y <= cTNext.z) {
      cCell.y += stepSign.y; cTNext.y += cTDelta.y;
    } else {
      cCell.z += stepSign.z; cTNext.z += cTDelta.z;
    }
    if (any(cCell < vec3i(0)) || any(cCell >= cDim)) { break; }
  }
  return 1.0;
}

@compute @workgroup_size(64)
fn csBitRelightDyn(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= 1152u) { return; }
  let offDynRad = du.metaOff1.y;
  let sIdx = gid / 96u;
  if (sIdx >= u32(du.cfg.y + 0.5)) {
    bitGridMeta[offDynRad + gid] = 0u;
    return;
  }
  let rem = gid - sIdx * 96u;
  let face = rem / 16u;
  let cell = rem - face * 16u;
  let iu = cell & 3u;
  let iv = cell >> 2u;
  let fu = (f32(iu) + 0.5) * 0.5 - 1.0;
  let fv = (f32(iv) + 0.5) * 0.5 - 1.0;

  let bx = du.boxes[sIdx];
  let he = vec3f(bx.center_hx.w, bx.ax_hy.w, bx.ay_hz.w);
  let ax = bx.ax_hy.xyz; let ay = bx.ay_hz.xyz; let az = bx.az_idx.xyz;
  var p = bx.center_hx.xyz;
  var n = ax;
  if (face == 0u)      { p +=  ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n =  ax; }
  else if (face == 1u) { p += -ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n = -ax; }
  else if (face == 2u) { p +=  ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n =  ay; }
  else if (face == 3u) { p += -ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n = -ay; }
  else if (face == 4u) { p +=  az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n =  az; }
  else                 { p += -az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n = -az; }

  let alb = bx.alb_pad.rgb;
  let sunDir = gu.sunDir_int.xyz;
  let ndl = max(dot(n, sunDir), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndl > 0.0) {
    let vis = traceBitSunVisForDyn(p, n, sunDir, sIdx);
    dirIrr = gu.sunCol_pad.rgb * (gu.sunDir_int.w * ndl * vis * sampleSmokeSun(p));
  }
  dirIrr += sampleFireLight(p, n);
  var indIrr = vec3f(0.0);
  if (gu.cfg.z > 0.01) {
    let q = (p + n * 0.35 - gu.gridMin.xyz) * gu.gridSpanInv.xyz;
    indIrr = openAirLight(q, n, airTex, probeSamp) * (3.14159265 * gu.cfg.z);
  }
  let rad = alb * dirIrr + min(alb, vec3f(0.92)) * indIrr + bx.emit_pad.rgb;
  bitGridMeta[offDynRad + gid] = packRGB9E5(rad);
}
`;

// Pass 3: Bit-Parallel 2-Level DDA Hemisphere GI Ray Tracer (8 storage buffers = exact WebGPU limit!)
const SHADER_BIT_GI_TRACE = WGSL_GI_COMMON + WGSL_BREACH_HELPER + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> evalSurfels: array<EvalSurfel>;
@group(0) @binding(3) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(4) var<storage, read> dirtyBrickMask: array<u32>;
@group(0) @binding(5) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(6) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(7) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(8) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> giIrradOut: array<vec4f>;
struct Medium { bounds_on: vec4f, invSize: vec4f, cfg: vec4f, fire: vec4f, fireSize: vec4f }; // fire: middle, w > 0 while it burns; fireSize: half width, half height
@group(0) @binding(10) var<uniform> medium: Medium;
@group(0) @binding(11) var volFieldTex: texture_3d<f32>;
@group(0) @binding(12) var mediumSunTex: texture_3d<f32>;
@group(0) @binding(13) var scatPX: texture_3d<f32>;
@group(0) @binding(14) var scatNX: texture_3d<f32>;
@group(0) @binding(15) var scatPY: texture_3d<f32>;
@group(0) @binding(16) var scatNY: texture_3d<f32>;
@group(0) @binding(17) var scatPZ: texture_3d<f32>;
@group(0) @binding(18) var scatNZ: texture_3d<f32>;
@group(0) @binding(19) var mediumSamp: sampler;

const SMOKE_TAPS: i32 = 6;

// A light ray crosses the smoke before it reaches a sample: it is dimmed, and picks up the light the smoke
// scatters. The fire's own glow is left out here because sampleFireLight() already delivers it.
fn throughSmoke(o: vec3f, d: vec3f, tHit: f32, rad: vec3f, jit: f32) -> vec3f {
  if (medium.bounds_on.w < 0.5) { return rad; }
  let size = 1.0 / medium.invSize.xyz;
  let inv = 1.0 / select(d, select(vec3f(-1e-6), vec3f(1e-6), d >= vec3f(0.0)), abs(d) < vec3f(1e-6));
  let a = (medium.bounds_on.xyz - o) * inv;
  let b = (medium.bounds_on.xyz + size - o) * inv;
  let hi = max(a, b);
  var tEnd = min(hi.x, min(hi.y, hi.z));
  if (tHit > 0.0) { tEnd = min(tEnd, tHit); }
  if (tEnd <= 0.0) { return rad; }
  let g = medium.cfg.x;
  let den = 1.0 + g * g - 2.0 * g * dot(gu.sunDir_int.xyz, d);
  let phase = (1.0 - g * g) * 0.0795775 / (den * sqrt(den));
  let dt = tEnd / f32(SMOKE_TAPS);
  let w = d * d;
  var trans = 1.0;
  var acc = vec3f(0.0);
  for (var i = 0; i < SMOKE_TAPS; i++) {
    let uvw = (o + d * ((f32(i) + jit) * dt) - medium.bounds_on.xyz) * medium.invSize.xyz;
    let vf = textureSampleLevel(volFieldTex, mediumSamp, uvw, 0.0);
    if (vf.r < 1e-4) { continue; }
    var src = gu.sunCol_pad.rgb * (textureSampleLevel(mediumSunTex, mediumSamp, uvw, 0.0).r * phase);
    if (medium.cfg.y > 0.5) { // light leaving the smoke towards the sample travels along -d
      src += select(textureSampleLevel(scatPX, mediumSamp, uvw, 0.0).rgb, textureSampleLevel(scatNX, mediumSamp, uvw, 0.0).rgb, d.x > 0.0) * w.x
           + select(textureSampleLevel(scatPY, mediumSamp, uvw, 0.0).rgb, textureSampleLevel(scatNY, mediumSamp, uvw, 0.0).rgb, d.y > 0.0) * w.y
           + select(textureSampleLevel(scatPZ, mediumSamp, uvw, 0.0).rgb, textureSampleLevel(scatNZ, mediumSamp, uvw, 0.0).rgb, d.z > 0.0) * w.z;
    }
    let st = exp(-vf.r * dt);
    acc += trans * (1.0 - st) * vf.g * src;
    trans *= st;
  }
  // Surfaces here carry radiance times pi, the smoke carries radiance
  return acc * 3.14159265 + trans * rad;
}

var<workgroup> shSum: array<vec3f, 32>;
var<workgroup> shDirty: array<u32, 32>;

struct BitTraceRes {
  rad: vec3f,
  touchedDirty: u32,
  t: f32, // distance to the surface hit, negative when the ray leaves the grid
};

var<private> leaveBoxes = false; // set where a point may lie inside a moving box that should not darken it
fn insideBox(p: vec3f, b: DynBox) -> bool {
  let r = p - b.center_hx.xyz;
  return abs(dot(r, b.ax_hy.xyz)) < b.center_hx.w && abs(dot(r, b.ay_hz.xyz)) < b.ax_hy.w && abs(dot(r, b.az_idx.xyz)) < b.ay_hz.w;
}

fn traceBitSurfelCache(kp: vec3f, kn: vec3f, rd: vec3f, tMax: f32) -> BitTraceRes {
  let gMin = gu.gridMin.xyz;
  let fInv = gu.fineInv.xyz;
  let cellSz = 1.0 / fInv;
  let fDim = vec3i(gu.fineDim.xyz);
  let cDim = vec3i(gu.coarseDim.xyz);
  let cInv = gu.coarseInv.xyz;
  let cCellSz = cellSz * 4.0;
  let gMax = gMin + vec3f(fDim) * cellSz;

  let minCell = min(cellSz.x, min(cellSz.y, cellSz.z));
  let ro = kp + kn * (minCell * 0.45);
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, (rd.x >= 0.0)), (abs(rd.x) < 1e-6)),
    select(rd.y, select(-1e-6, 1e-6, (rd.y >= 0.0)), (abs(rd.y) < 1e-6)),
    select(rd.z, select(-1e-6, 1e-6, (rd.z >= 0.0)), (abs(rd.z) < 1e-6))
  );
  let invD = 1.0 / safeRd;

  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) {
    return BitTraceRes(evalSkyEnv(rd, gu), 0u, -1.0);
  }

  let stepSign = vec3i(select(-1, 1, (rd.x >= 0.0)), select(-1, 1, (rd.y >= 0.0)), select(-1, 1, (rd.z >= 0.0)));
  let stepOff = vec3f(select(0.0, 1.0, (rd.x >= 0.0)), select(0.0, 1.0, (rd.y >= 0.0)), select(0.0, 1.0, (rd.z >= 0.0)));

  let pStart = ro + rd * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - gMin) * cInv)), vec3i(0), cDim - vec3i(1));
  var cTNext = (gMin + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(cellSz * invD);

  let offCoarse = du.metaOff0.x;
  let offBrickBase = du.metaOff0.y;
  let offDynBrick = du.metaOff0.z;
  let offFineLive = du.metaOff0.w;
  let offFineStatic = du.metaOff1.x;
  let offDynRad = du.metaOff1.y;
  let CX = cDim.x;
  let CY = cDim.y;
  let maxCoarse = cDim.x + cDim.y + cDim.z + 2;

  var tCur = tEnter;
  var bestT = tExit;
  var bestRad = vec3f(0.0);
  var hasHit = false;
  var touchedDirty = 0u;
  var testedDyn = 0u;

  for (var cs = 0; cs < maxCoarse; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
    let bId = u32((cCell.z * CY + cCell.y) * CX + cCell.x);

    let dWord = dirtyBrickMask[bId >> 5u];
    if (((dWord >> (bId & 31u)) & 1u) != 0u) {
      touchedDirty = 1u;
    }

    let cWord = bitGridMeta[offCoarse + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = bitGridMeta[offDynBrick + bId];
      var dm = (dRaw & 0x0fffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        if (leaveBoxes && insideBox(ro, du.boxes[k])) { continue; }
        let oh = intersectDynObb(ro, rd, 0.02, bestT, du.boxes[k]);
        if (oh.hit && oh.t < bestT) {
          bestT = oh.t;
          hasHit = true;
          if (dot(rd, oh.nor) > 0.0) {
            bestRad = vec3f(0.0);
          } else {
            let iu = u32(clamp(floor(oh.fu * 4.0), 0.0, 3.0));
            let iv = u32(clamp(floor(oh.fv * 4.0), 0.0, 3.0));
            let dynIdx = (k * 6u + oh.face) * 16u + iv * 4u + iu;
            bestRad = unpackRGB9E5(bitGridMeta[offDynRad + dynIdx]);
          }
        }
      }

      let lLo = bitGridMeta[offFineLive + bId * 2u];
      let lHi = bitGridMeta[offFineLive + bId * 2u + 1u];
      var sLo = lLo;
      var sHi = lHi;
      if ((dRaw & 0x80000000u) != 0u) {
        sLo = bitGridMeta[offFineStatic + bId * 2u];
        sHi = bitGridMeta[offFineStatic + bId * 2u + 1u];
      }
      let stLiveLo = lLo & sLo;
      let stLiveHi = lHi & sHi;

      if ((stLiveLo | stLiveHi) != 0u) {
        let bBase = bitGridMeta[offBrickBase + bId];
        let pF = ro + rd * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - gMin) * fInv)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (gMin + (vec3f(fBase + lCell) + stepOff) * cellSz - ro) * invD;
        let tInnerExit = min(tCellExit, bestT);

        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(stLiveHi, stLiveLo, (bit < 32u));
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            let fCell = fBase + lCell;
            let voxelMin = gMin + vec3f(fCell) * cellSz;
            let occIdx = bBase + bitRank64(sLo, sHi, bit);
            let packed = occCellRange[occIdx];
            let start = packed >> 4u;
            let cnt = packed & 15u;
            let end = start + cnt;
            for (var q = start; q < end; q++) {
              let us = unpackBitSurf(bitSurfGeom[q]);
              let sn = us.nor;
              let dn = dot(rd, sn);
              if (abs(dn) < 1e-4) { continue; }
              if (dn > 0.0 && us.ds > 0.5) { continue; }
              let sp = voxelMin + us.localFrac * cellSz;
              let t = dot(sp - ro, sn) / dn;
              if (t <= 0.02 || t >= bestT) { continue; }
              if (dn > 0.0 && dot(sp - kp, kn) < minCell * 0.85 && dot(sn, kn) > 0.45) { continue; }
              let hp = ro + rd * t;
              let at = (hp - voxelMin) * fInv;
              if (all(at >= us.lo) && all(at <= us.hi)) {
                if (isPointBreached(hp)) { continue; }
                bestT = t;
                hasHit = true;
                bestRad = select(unpackRGB9E5(bitSurfRad[q]), vec3f(0.0), (dn > 0.0));
              }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005) { break; }
          if (tFNext >= tInnerExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
            lCell.x += stepSign.x; fTNext.x += fTDelta.x;
          } else if (fTNext.y <= fTNext.z) {
            lCell.y += stepSign.y; fTNext.y += fTDelta.y;
          } else {
            lCell.z += stepSign.z; fTNext.z += fTDelta.z;
          }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
      if (hasHit && bestT <= tCellExit + 0.001) { break; }
    }

    if (tCellExit >= bestT) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
      cCell.x += stepSign.x; cTNext.x += cTDelta.x;
    } else if (cTNext.y <= cTNext.z) {
      cCell.y += stepSign.y; cTNext.y += cTDelta.y;
    } else {
      cCell.z += stepSign.z; cTNext.z += cTDelta.z;
    }
    if (any(cCell < vec3i(0)) || any(cCell >= cDim)) { break; }
  }

  if (!hasHit) {
    return BitTraceRes(evalSkyEnv(rd, gu), touchedDirty, -1.0);
  }
  return BitTraceRes(bestRad, touchedDirty, bestT);
}

fn isLocalBrickDirty(p: vec3f) -> bool {
  let cInv = gu.coarseInv.xyz;
  let cDim = vec3i(gu.coarseDim.xyz);
  let c = clamp(vec3i(floor((p - gu.gridMin.xyz) * cInv)), vec3i(0), cDim - vec3i(1));
  let lo = max(c - vec3i(1), vec3i(0));
  let hi = min(c + vec3i(1), cDim - vec3i(1));
  let CX = cDim.x;
  let CY = cDim.y;
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let row = (z * CY + y) * CX;
      for (var x = lo.x; x <= hi.x; x++) {
        let bId = u32(row + x);
        let dw = dirtyBrickMask[bId >> 5u];
        if (((dw >> (bId & 31u)) & 1u) != 0u) { return true; }
      }
    }
  }
  return false;
}

@compute @workgroup_size(32)
fn csBitGiTrace(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 3u; // 0..3 (4 surfels per 32-thread workgroup)
  let r = lid.x & 7u;    // 0..7
  let i = wid.x * 4u + sub;
  let nEval = u32(gu.counts.x + 0.5);
  let isAlive = i < nEval;
  let raysCfg = clamp(u32(gu.counts.z + 0.5), 4u, 16u);
  let reps = select(1u, 2u, (raysCfg > 8u));

  var contrib = vec3f(0.0);
  var dirtyRay = 0u;
  var breached = false;

  if (isAlive) {
    let s = evalSurfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached && r < raysCfg) {
      let frame = u32(gu.counts.w + 0.5);
      for (var rep = 0u; rep < reps; rep++) {
        let rayId = r + rep * 8u;
        if (rayId >= raysCfg) { break; }
        let gx = rayId & 3u;
        let gy = rayId >> 2u;
        let rows = f32((raysCfg + 3u) >> 2u);
        let h0 = hashU32(i * 1973u + rayId * 26699u + 17u);
        let h1 = hashU32(i * 7919u + rayId * 104729u + 31u);
        let j0 = fract(h0 + f32(frame) * 0.754877666);
        let j1 = fract(h1 + f32(frame) * 0.569840291);
        let u1 = clamp((f32(gy) + j0) / rows, 0.002, 0.998);
        let phi = 6.2831853 * fract((f32(gx) + j1) * 0.25 + f32(frame) * 0.61803399);
        let dir = sampleHemiCos(s.n_ds.xyz, u1, phi);
        let tr = traceBitSurfelCache(s.p_r.xyz, s.n_ds.xyz, dir, gu.cfg.w);
        let hj = fract(hashU32(i * 3571u + rayId * 7879u + 53u) + f32(frame) * 0.61803399);
        contrib += throughSmoke(s.p_r.xyz, dir, tr.t, tr.rad, hj);
        dirtyRay |= tr.touchedDirty;
      }
    }
  }

  shSum[lid.x] = contrib;
  shDirty[lid.x] = dirtyRay;
  workgroupBarrier();
  if (r < 4u) {
    shSum[lid.x] += shSum[lid.x + 4u];
    shDirty[lid.x] |= shDirty[lid.x + 4u];
  }
  workgroupBarrier();
  if (r < 2u) {
    shSum[lid.x] += shSum[lid.x + 2u];
    shDirty[lid.x] |= shDirty[lid.x + 2u];
  }
  workgroupBarrier();

  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let sampleIrrad = (shSum[lid.x] + shSum[lid.x + 1u]) / f32(raysCfg);
      let rayDirty = (shDirty[lid.x] | shDirty[lid.x + 1u]) != 0u;
      let prev = giIrradPrev[i];
      let prevValid = prev.w > 0.5;
      let locDirty = isLocalBrickDirty(evalSurfels[i].p_r.xyz);
      let topoReset = du.cfg.z > 0.5 || gu.cfg.y >= 0.99 || !prevValid;

      var cnt = select(1.0, min(prev.w + 1.0, 256.0), prevValid);
      var alpha = max(gu.cfg.y, 1.0 / cnt);
      // History is kept while things move. Dropping it whenever a sample or one of its rays met a changed
      // brick left raw 8-ray noise around every moving box (about 8 times more flicker).
      if (topoReset || (du.metaOff2.z != 0u && (locDirty || rayDirty))) {
        cnt = 1.0;
        alpha = 1.0;
      }
      giIrradOut[i] = vec4f(mix(prev.rgb, sampleIrrad, alpha), cnt);
    }
  }
}
`;

// Pass 5: the light of the fire at the points of a coarse grid, past walls, boxes and smoke.
// A quarter of the cells is refreshed each frame.
const SHADER_FIRE_VIS = WGSL_GI_COMMON + /* wgsl */`
struct Medium { bounds_on: vec4f, invSize: vec4f, cfg: vec4f, fire: vec4f, fireSize: vec4f }; // fire: middle, w > 0 while it burns; fireSize: half width, half height
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(3) var<uniform> medium: Medium;
@group(0) @binding(4) var volFieldTex: texture_3d<f32>;
@group(0) @binding(5) var mediumSamp: sampler;
@group(0) @binding(6) var fireVisOut: texture_storage_3d<rgba16float, write>;

const FIRE_U: i32 = 4; // lines of sight across the flames, and up them
const FIRE_V: i32 = 7;
const FIRE_STEPS: i32 = 8; // along each
const FIRE_GRAZE: f32 = 0.85; // cells are fatter than the shapes in them: a line may cut this much of a cell and still pass (below 1, so that a wall one cell thick stops it)

fn insideBox(p: vec3f, k: u32) -> bool {
  let b = du.boxes[k];
  let r = p - b.center_hx.xyz;
  let l = abs(vec3f(dot(r, b.ax_hy.xyz), dot(r, b.ay_hz.xyz), dot(r, b.az_idx.xyz)));
  return all(l <= vec3f(b.center_hx.w, b.ax_hy.w, b.ay_hz.w));
}

// Distance along rd at which a wall or a box stops the ray, or tMax. A point inside a wall or a box is judged
// from where the ray leaves it, so surfaces do not darken themselves.
fn hitDist(p: vec3f, rd: vec3f, tMax: f32) -> f32 {
  let gMin = gu.gridMin.xyz;
  let cellSz = 1.0 / gu.fineInv.xyz;
  let dim = vec3i(gu.fineDim.xyz);
  let inv = 1.0 / select(rd, select(vec3f(-1e-6), vec3f(1e-6), rd >= vec3f(0.0)), abs(rd) < vec3f(1e-6));
  let up = rd >= vec3f(0.0);
  var cell = clamp(vec3i(floor((p - gMin) * gu.fineInv.xyz)), vec3i(0), dim - vec3i(1));
  var left = false;
  var tNow = 0.0;
  var tHit = -1.0;
  var deep = 0.0;
  var tBox = tMax;
  var tested = 0u;
  for (var it = 0; it < 120; it++) {
    let b = cell >> vec3u(2u);
    let id = u32((b.z * i32(gu.coarseDim.y) + b.y) * i32(gu.coarseDim.x) + b.x);
    var dm = bitGridMeta[du.metaOff0.z + id] & 0x0fffu & (~tested);
    while (dm != 0u) {
      let k = countTrailingZeros(dm);
      dm &= dm - 1u;
      tested |= 1u << k;
      if (!insideBox(p, k)) { let h = intersectDynObb(p, rd, 0.01, tBox, du.boxes[k]); if (h.hit) { tBox = h.t; } }
    }
    let m = vec2u(bitGridMeta[du.metaOff0.w + id * 2u] & bitGridMeta[du.metaOff1.x + id * 2u],
                  bitGridMeta[du.metaOff0.w + id * 2u + 1u] & bitGridMeta[du.metaOff1.x + id * 2u + 1u]);
    var lo = cell;
    var size = 1;
    var solid = false;
    if ((m.x | m.y) == 0u) {
      lo = b * 4;
      size = 4;
      left = true;
    } else {
      let l = vec3u(cell & vec3i(3));
      let bit = (l.z << 4u) | (l.y << 2u) | l.x;
      if (((select(m.y, m.x, bit < 32u) >> (bit & 31u)) & 1u) == 0u) { left = true; }
      else if (left) { solid = true; }
    }
    let hi = lo + vec3i(size);
    let te = (gMin + vec3f(select(lo, hi, up)) * cellSz - p) * inv;
    let t = min(te.x, min(te.y, te.z));
    if (solid) {
      if (tHit < 0.0) { tHit = tNow; }
      deep += t - tNow;
      if (deep > FIRE_GRAZE * cellSz.y) { return min(tHit, tBox); }
    }
    if (t >= tBox) { return tBox; }
    var c = clamp(vec3i(floor((p + rd * t - gMin) * gu.fineInv.xyz)), lo, hi - vec3i(1));
    if (te.x <= te.y && te.x <= te.z) { c.x = select(lo.x - 1, hi.x, up.x); }
    else if (te.y <= te.z) { c.y = select(lo.y - 1, hi.y, up.y); }
    else { c.z = select(lo.z - 1, hi.z, up.z); }
    if (any(c < vec3i(0)) || any(c >= dim)) { return tBox; }
    cell = c;
    tNow = t;
  }
  return tBox;
}

// As blackbodyRGB in BitMipVolumetrics.
fn flameRGB(temp: f32) -> vec3f {
  let t = clamp(temp, 0.0, 1.0);
  let c1 = vec3f(1.30, 0.28, 0.022);
  let c2 = vec3f(1.70, 0.80, 0.14);
  if (t < 0.35) { return mix(vec3f(0.65, 0.055, 0.005), c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, vec3f(2.15, 1.72, 1.05), (t - 0.72) / 0.28);
}

struct FireView { dir: vec4f, rgb: vec3f };

// The flames as seen from p: a small picture of FIRE_U by FIRE_V lines of sight, each stopped by the first wall
// or box and dimmed by smoke and flame on the way. dir.xyz: sum of direction times light, dir.w: sum of light.
fn lookAtFire(p: vec3f) -> FireView {
  let toC = medium.fire.xyz - p;
  let dist = max(length(toC), 1e-3);
  let ax = toC / dist;
  let side = normalize(vec3f(-ax.z, 0.0, ax.x) + vec3f(1e-4, 0.0, 0.0));
  let up = cross(side, ax);
  let s2 = medium.fireSize.xyx * medium.fireSize.xyx;
  let hu = sqrt(dot(s2, side * side));
  let hv = sqrt(dot(s2, up * up));
  let depth = sqrt(dot(s2, ax * ax));
  let area = 4.0 * hu * hv / f32(FIRE_U * FIRE_V);
  var sum = FireView(vec4f(0.0), vec3f(0.0));
  for (var iv = 0; iv < FIRE_V; iv++) {
    for (var iu = 0; iu < FIRE_U; iu++) {
      let q = toC + side * (hu * ((f32(iu) + 0.5) * 2.0 / f32(FIRE_U) - 1.0)) + up * (hv * ((f32(iv) + 0.5) * 2.0 / f32(FIRE_V) - 1.0));
      let len = length(q);
      let rd = q / len;
      let near = max(len - depth, 0.0);
      let far = len + depth;
      let tWall = hitDist(p, rd, far);
      if (tWall <= near) { continue; }
      var tau = 0.0;
      for (var i = 0; i < 4; i++) {
        tau += textureSampleLevel(volFieldTex, mediumSamp, (p + rd * (near * (f32(i) + 0.5) * 0.25) - medium.bounds_on.xyz) * medium.invSize.xyz, 0.0).r * near * 0.25;
      }
      let dt = (far - near) / f32(FIRE_STEPS);
      var light = vec3f(0.0);
      for (var i = 0; i < FIRE_STEPS; i++) {
        let t = near + f32(i) * dt;
        if (t >= tWall) { break; }
        let vf = textureSampleLevel(volFieldTex, mediumSamp, (p + rd * (t + 0.5 * dt) - medium.bounds_on.xyz) * medium.invSize.xyz, 0.0);
        let a = max(vf.r * dt, 1e-4);
        light += flameRGB(vf.b) * (vf.a * dt * exp(-tau) * (1.0 - exp(-a)) / a * min((tWall - t) / dt, 1.0));
        tau += a;
        if (tau > 5.0) { break; }
      }
      light *= area * (dot(rd, ax) / max(len * len, 0.15)); // times the solid angle of this piece of the picture
      let lum = dot(light, vec3f(0.299, 0.587, 0.114));
      sum.dir += vec4f(rd * lum, lum);
      sum.rgb += light;
    }
  }
  return sum;
}

// Is there a wall or a box within reach h of p?
fn nearSurface(p: vec3f, h: vec3f) -> bool {
  let top = vec3i(gu.coarseDim.xyz) - vec3i(1);
  let a = clamp(vec3i(floor((p - h - gu.gridMin.xyz) * gu.fineInv.xyz)) >> vec3u(2u), vec3i(0), top);
  let b = clamp(vec3i(floor((p + h - gu.gridMin.xyz) * gu.fineInv.xyz)) >> vec3u(2u), vec3i(0), top);
  for (var z = a.z; z <= b.z; z++) { for (var y = a.y; y <= b.y; y++) { for (var x = a.x; x <= b.x; x++) {
    let id = u32((z * i32(gu.coarseDim.y) + y) * i32(gu.coarseDim.x) + x);
    if ((bitGridMeta[du.metaOff0.z + id] & 0x0fffu) != 0u) { return true; }
    if (((bitGridMeta[du.metaOff0.w + id * 2u] & bitGridMeta[du.metaOff1.x + id * 2u]) |
         (bitGridMeta[du.metaOff0.w + id * 2u + 1u] & bitGridMeta[du.metaOff1.x + id * 2u + 1u])) != 0u) { return true; }
  } } }
  return false;
}

@compute @workgroup_size(4, 4, 4)
fn csFireVis(@builtin(global_invocation_id) gid: vec3u) {
  let full = textureDimensions(fireVisOut);
  let dim = vec3u(full.xy, full.z / 2u);
  if (any(gid >= dim)) { return; }
  let turn = (gid.x & 1u) + 2u * ((gid.y + gid.z) & 1u);
  if (gu.cfg.y < 0.24 && turn != (u32(gu.counts.w + 0.5) & 3u)) { return; }
  if (medium.bounds_on.w < 0.5 || medium.fire.w <= 0.0) { return; }
  let p = medium.bounds_on.xyz + (vec3f(gid) + vec3f(0.5)) / vec3f(dim) / medium.invSize.xyz;
  // Cells in open air light nothing the grid knows of, so they wait four times longer
  let later = ((gid.x >> 1u) & 1u) + 2u * (((gid.y >> 1u) + (gid.z >> 1u)) & 1u);
  if (gu.cfg.y < 0.24 && later != ((u32(gu.counts.w + 0.5) >> 2u) & 3u) && !nearSurface(p, 1.1 / (vec3f(dim) * medium.invSize.xyz))) { return; }
  let v = lookAtFire(p);
  textureStore(fireVisOut, gid, v.dir);
  textureStore(fireVisOut, gid + vec3u(0u, 0u, dim.z), vec4f(v.rgb, 0.0));
}
`;

// Pass 6: light arriving in open air from six sides, for the smoke (radiance, from surfaces and from the same
// sky the surfaces see). A quarter of the cells traces each frame, blended like the surface samples.
const makeAirShader = () => {
  const a = SHADER_BIT_GI_TRACE.indexOf('struct BitTraceRes');
  const b = SHADER_BIT_GI_TRACE.indexOf('fn isLocalBrickDirty');
  return WGSL_GI_COMMON + WGSL_BREACH_HELPER + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(3) var<storage, read> dirtyBrickMask: array<u32>;
@group(0) @binding(4) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(5) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(6) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(7) var airPrev: texture_3d<f32>;
@group(0) @binding(8) var airOut: texture_storage_3d<rgba16float, write>;
` + SHADER_BIT_GI_TRACE.slice(a, b) + /* wgsl */`
@compute @workgroup_size(4, 4, 4)
fn csAirTrace(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec3u(32u, 16u, 32u);
  if (any(gid >= dim)) { return; }
  leaveBoxes = true;
  let frame = u32(gu.counts.w + 0.5);
  let turn = (gid.x & 1u) + 2u * ((gid.y + gid.z) & 1u);
  let mine = gu.cfg.y >= 0.24 || turn == (frame & 3u);
  let p = gu.gridMin.xyz + (vec3f(gid) + vec3f(0.5)) / vec3f(dim) / gu.gridSpanInv.xyz;
  let alpha = clamp(gu.cfg.y, 0.0, 1.0);
  let id = (gid.z * 16u + gid.y) * 32u + gid.x;
  for (var f = 0u; f < 6u; f++) {
    let c = vec3i(vec2i(gid.xy), i32(f * 32u + gid.z));
    var v = textureLoad(airPrev, c, 0);
    if (mine) {
      var ax = vec3f(0.0);
      ax[f >> 1u] = select(1.0, -1.0, (f & 1u) == 1u);
      let u1 = fract(hashU32(id * 1973u + f * 26699u + 7u) + f32(frame) * 0.754877666);
      let u2 = fract(hashU32(id * 7919u + f * 104729u + 3u) + f32(frame) * 0.569840291);
      let d = sampleHemiCos(ax, u1 * 0.6, 6.2831853 * u2);
      let tr = traceBitSurfelCache(p, d, d, gu.cfg.w);
      v = mix(v, vec4f(tr.rad / 3.14159265, 1.0), alpha);
    }
    textureStore(airOut, c, v);
  }
}
`;
};

// Pass 4: Backside-Aware 6-Face Ambient-Cube Probe Bake -> rgba16float 3D Texture [PX, PY, PZ * 6]
const SHADER_PROBE_BAKE = WGSL_GI_COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> evalSurfels: array<EvalSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var probeTexOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn csProbeBake(@builtin(global_invocation_id) gid: vec3u) {
  let pDim = vec3u(gu.probeDim.xyz);
  if (gid.x >= pDim.x || gid.y >= pDim.y || gid.z >= pDim.z) { return; }

  let pInv = gu.gridSpanInv.xyz * gu.probeDim.xyz;
  let cCtr = gu.gridMin.xyz + (vec3f(gid) + vec3f(0.5)) / pInv;
  let gDim = vec3i(gu.coarseDim.xyz);
  let sc = clamp(vec3i(floor((cCtr - gu.gridMin.xyz) * gu.coarseInv.xyz)), vec3i(0), gDim - vec3i(1));
  let lo = max(sc - vec3i(2), vec3i(0));
  let hi = min(sc + vec3i(2), gDim - vec3i(1));

  var fSum: array<vec3f, 6>;
  var fW: array<f32, 6>;
  var allSum = vec3f(0.0);
  var allW = 0.0;
  for (var f = 0u; f < 6u; f++) { fSum[f] = vec3f(0.0); fW[f] = 0.0; }

  let r2Max = gu.probeDim.w;
  let invDecay = 4.2 / max(r2Max, 0.25);

  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let row = (z * gDim.y + y) * gDim.x;
      for (var x = lo.x; x <= hi.x; x++) {
        let cell = giCells[u32(row + x)];
        if (cell.y == 0u) { continue; }
        let end = cell.x + cell.y;
        for (var q = cell.x; q < end; q++) {
          let j = giCellIdx[q];
          let irrV = giIrrad[j];
          if (irrV.w < 0.0) { continue; }
          let s = evalSurfels[j];
          let v = cCtr - s.p_r.xyz;
          let d2 = dot(v, v);
          if (d2 > r2Max) { continue; }
          let sn = s.n_ds.xyz;
          let sideDot = dot(v, sn);
          var wSide = smoothstep(-0.35, 0.14, sideDot);
          if (s.n_ds.w > 0.5) { wSide = max(wSide, 0.45); }
          let wd = exp(-d2 * invDecay) * (0.06 + 0.94 * wSide);
          let val = irrV.rgb;
          allSum += wd * val;
          allW += wd;

          let wxp = wd * max(sn.x, 0.0) * max(sn.x, 0.0); fSum[0] += wxp * val; fW[0] += wxp;
          let wxn = wd * max(-sn.x, 0.0) * max(-sn.x, 0.0); fSum[1] += wxn * val; fW[1] += wxn;
          let wyp = wd * max(sn.y, 0.0) * max(sn.y, 0.0); fSum[2] += wyp * val; fW[2] += wyp;
          let wyn = wd * max(-sn.y, 0.0) * max(-sn.y, 0.0); fSum[3] += wyn * val; fW[3] += wyn;
          let wzp = wd * max(sn.z, 0.0) * max(sn.z, 0.0); fSum[4] += wzp * val; fW[4] += wzp;
          let wzn = wd * max(-sn.z, 0.0) * max(-sn.z, 0.0); fSum[5] += wzn * val; fW[5] += wzn;
        }
      }
    }
  }

  let pzStride = i32(pDim.z);
  let skyFb = mix(gu.skyBot_pad.rgb * 0.45, gu.skyTop_pad.rgb * 0.55, clamp((cCtr.y - gu.gridMin.y) * gu.gridSpanInv.y, 0.0, 1.0));
  if (allW <= 1e-4) {
    for (var f = 0; f < 6; f++) {
      textureStore(probeTexOut, vec3i(i32(gid.x), i32(gid.y), f * pzStride + i32(gid.z)), vec4f(skyFb, 0.0));
    }
    return;
  }

  let fallback = allSum / allW;
  for (var f = 0; f < 6; f++) {
    let col = select(fallback, fSum[f] / max(fW[f], 1e-5), (fW[f] > 1e-5));
    textureStore(probeTexOut, vec3i(i32(gid.x), i32(gid.y), f * pzStride + i32(gid.z)), vec4f(col, 1.0));
  }
}
`;

// ============================================================================
// 2. Public Class: BitSurfelGI
// ============================================================================
export class BitSurfelGI {
  /**
   * Drop-in 15-line WGSL snippet for any standard triangle fragment shader (raw WebGPU or Babylon.js).
   * Default binds to @group(1) @binding(0..2). Call BitSurfelGI.wgslSampleSnippet(group, baseBinding) to customize.
   */
  static get WGSL_SAMPLE_SNIPPET() {
    return BitSurfelGI.wgslSampleSnippet(1, 0);
  }

  static wgslSampleSnippet(group = 1, baseBinding = 0) {
    return /* wgsl */`
struct BitGiSampleUniform {
  boundsMin: vec4f,     // xyz: boundsMin, w: bounceGain
  boundsInvSize: vec4f, // xyz: 1/(boundsMax-boundsMin), w: valid
  probeDim: vec4f,      // xyz: probeDim, w: normalBias
};
@group(${group}) @binding(${baseBinding}) var bitGiProbeTex: texture_3d<f32>;
@group(${group}) @binding(${baseBinding + 1}) var bitGiProbeSamp: sampler;
@group(${group}) @binding(${baseBinding + 2}) var<uniform> bitGiParams: BitGiSampleUniform;

fn sampleBitSurfelGI(worldPos: vec3f, worldNormal: vec3f) -> vec3f {
  let n = normalize(worldNormal);
  let cellSz = 1.0 / max(bitGiParams.boundsInvSize.xyz * bitGiParams.probeDim.xyz, vec3f(1e-4));
  let p = worldPos + n * (bitGiParams.probeDim.w * length(n * cellSz));
  let uvw = clamp((p - bitGiParams.boundsMin.xyz) * bitGiParams.boundsInvSize.xyz, vec3f(0.0), vec3f(1.0));
  let halfZ = 0.5 / max(bitGiParams.probeDim.z, 1.0);
  let zc = clamp(uvw.z, halfZ, 1.0 - halfZ);
  let fx = select(1.0, 0.0, (n.x >= 0.0));
  let fy = select(3.0, 2.0, (n.y >= 0.0));
  let fz = select(5.0, 4.0, (n.z >= 0.0));
  let cx = textureSampleLevel(bitGiProbeTex, bitGiProbeSamp, vec3f(uvw.x, uvw.y, (fx + zc) / 6.0), 0.0).rgb;
  let cy = textureSampleLevel(bitGiProbeTex, bitGiProbeSamp, vec3f(uvw.x, uvw.y, (fy + zc) / 6.0), 0.0).rgb;
  let cz = textureSampleLevel(bitGiProbeTex, bitGiProbeSamp, vec3f(uvw.x, uvw.y, (fz + zc) / 6.0), 0.0).rgb;
  let n2 = n * n;
  return (cx * n2.x + cy * n2.y + cz * n2.z) * bitGiParams.boundsMin.w;
}
`;
  }

  /**
   * WGSL for moving objects: sampleBitSurfelAir(worldPos, normal) returns the irradiance from the light in open
   * air. sampleBitSurfelGI() knows the static surfaces only and gives a moving object the light of the nearest one.
   * Needs WGSL_SAMPLE_SNIPPET in the same shader; bind with getAirBindGroupEntries().
   */
  static wgslAirSnippet(group = 1, baseBinding = 7) {
    return WGSL_AIR + /* wgsl */`
@group(${group}) @binding(${baseBinding}) var bitGiAirTex: texture_3d<f32>;
fn sampleBitSurfelAir(worldPos: vec3f, worldNormal: vec3f) -> vec3f {
  let n = normalize(worldNormal);
  let cell = 1.0 / (bitGiParams.boundsInvSize.xyz * vec3f(32.0, 16.0, 32.0));
  let uvw = (worldPos + n * 0.45 * length(n * cell) - bitGiParams.boundsMin.xyz) * bitGiParams.boundsInvSize.xyz;
  return openAirLight(uvw, n, bitGiAirTex, bitGiProbeSamp) * (3.14159265 * bitGiParams.boundsMin.w);
}
`;
  }

  /** WGSL for surface shaders: sampleSmokeSun(p) and sampleFireLight(p, n). Bind with getMediumBindGroupEntries(). */
  static wgslMediumSnippet(group = 1, baseBinding = 3) {
    return wgslMedium(group, baseBinding, baseBinding + 1, baseBinding + 2, baseBinding + 3);
  }

  static async create(device, options = {}) {
    const inst = new BitSurfelGI(device, options);
    await inst._initPipelines();
    return inst;
  }

  constructor(device, options = {}) {
    this.device = device;
    this.boundsMin = (options.boundsMin || [-12, 0, -12]).slice(0, 3);
    this.boundsMax = (options.boundsMax || [12, 12, 12]).slice(0, 3);
    const gd = options.gridDim || [128, 64, 96];
    // Ensure multiples of 4 and <= 255 for packed 8-bit coords
    this.gridDim = [
      Math.max(8, Math.min(252, (gd[0] | 0) & ~3)),
      Math.max(8, Math.min(252, (gd[1] | 0) & ~3)),
      Math.max(8, Math.min(252, (gd[2] | 0) & ~3)),
    ];
    this.brickDim = [this.gridDim[0] >> 2, this.gridDim[1] >> 2, this.gridDim[2] >> 2];
    this.numBricks = this.brickDim[0] * this.brickDim[1] * this.brickDim[2];
    this.coarseU32 = Math.ceil(this.numBricks / 32);

    const pd = options.probeDim || [48, 24, 36];
    this.probeDim = [Math.max(4, pd[0] | 0), Math.max(4, pd[1] | 0), Math.max(4, pd[2] | 0)];
    this.raysPerSurfel = Math.max(4, Math.min(16, (options.raysPerSurfel ?? 8) | 0));
    this.maxSurfels = Math.max(64, (options.maxSurfels ?? 8192) | 0);
    // Lamps of your own that light the grid's surfaces: { code: WGSL with fn extraLight(p: vec3f, n: vec3f) -> vec3f (irradiance), its
    // resources at @group(0) @binding(14) and up, entries: the matching bind group entries }. Without it nothing changes.
    this._extraLight = options.extraLight || null;

    this.span = [
      Math.max(this.boundsMax[0] - this.boundsMin[0], 1e-3),
      Math.max(this.boundsMax[1] - this.boundsMin[1], 1e-3),
      Math.max(this.boundsMax[2] - this.boundsMin[2], 1e-3),
    ];
    this.cellSz = [
      this.span[0] / this.gridDim[0],
      this.span[1] / this.gridDim[1],
      this.span[2] / this.gridDim[2],
    ];
    this.radStep = Math.max(this.cellSz[0], this.cellSz[1], this.cellSz[2]) * 0.28;

    // BitGridMeta layout offsets (in u32)
    this.metaOff = {
      coarse: 0,
      brickBase: this.coarseU32,
      dynBrick: this.coarseU32 + this.numBricks,
      fineLive: this.coarseU32 + this.numBricks * 2,
      fineStatic: this.coarseU32 + this.numBricks * 4,
      dynRad: this.coarseU32 + this.numBricks * 6,
    };
    this.metaTotalU32 = this.metaOff.dynRad + TOTAL_DYN_MICRO;

    // Dynamic topology state
    this._breaches = Array.from({ length: MAX_BREACHES }, () => [0, -100, 0, 0]);
    this._prevBreaches = Array.from({ length: MAX_BREACHES }, () => [0, -100, 0, 0]);
    this._nBreaches = 0;

    const emptyBox = () => ({
      center: [0, -100, 0], halfExt: [0.01, 0.01, 0.01],
      ax: [1, 0, 0], ay: [0, 1, 0], az: [0, 0, 1],
      alb: [0.5, 0.5, 0.5], emit: [0, 0, 0],
      aabbMin: [-0.01, -100.01, -0.01], aabbMax: [0.01, -99.99, 0.01],
    });
    this._boxes = Array.from({ length: MAX_DYN_BOXES }, emptyBox);
    this._prevBoxes = Array.from({ length: MAX_DYN_BOXES }, emptyBox);
    this._nBoxes = 0;
    this._topoReset = true;
    this._blendSpan = 1;
    this._pingPong = 0;
    this._frameCounter = 0;

    this._nEvalSurfels = 0;
    this._nCacheSurfels = 0;
    this._occupiedCells = 0;

    // GPU resource registry
    this._buffers = [];
    this._textures = [];
    this._staticBuffers = [];
    this._vram = {
      bitOccupancyBytes: this.numBricks * 8, // 96 KB for 128x64x96
      bitMetaBytes: 0,
      surfelCacheBytes: 0,
      probeGridBytes: 0,
      evalAndAuxBytes: 0,
    };

    this._allocCoreResources();
  }

  _createBuf(desc, trackList = this._buffers) {
    const buf = this.device.createBuffer(desc);
    trackList.push(buf);
    return buf;
  }

  _allocCoreResources() {
    const d = this.device;
    // Uniform buffers
    this._giUBuf = this._createBuf({
      label: 'BitSurfelGI.giU',
      size: 16 * 16, // 256 bytes (13 vec4f used -> 208 B, padded to 256)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // DynU: 8 vec4 (header+offs) + 8 breaches + 8 prevBreaches + 12*8 boxes + 12 prevMin + 12 prevMax = 144 vec4 = 2304 B
    this._dynUBuf = this._createBuf({
      label: 'BitSurfelGI.dynU',
      size: 144 * 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._sampleUBuf = this._createBuf({
      label: 'BitSurfelGI.sampleU',
      size: 48, // 3 vec4f
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Core Bit-Level Occupancy Meta + Dynamic State + Dirty Mask
    const metaBytes = this.metaTotalU32 * 4;
    this._bitGridMetaBuf = this._createBuf({
      label: 'BitSurfelGI.bitGridMeta',
      size: metaBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const prevDynBytes = this.numBricks * 3 * 4;
    this._prevDynBuf = this._createBuf({
      label: 'BitSurfelGI.prevDynState',
      size: prevDynBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const dirtyBytes = Math.max(16, this.coarseU32 * 4);
    this._dirtyMaskBuf = this._createBuf({
      label: 'BitSurfelGI.dirtyBrickMask',
      size: dirtyBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._vram.bitMetaBytes = metaBytes + prevDynBytes + dirtyBytes;

    // 6-Face Ambient-Cube Probe 3D Texture (rgba16float, [PX, PY, PZ * 6])
    this.probeTex = d.createTexture({
      label: 'BitSurfelGI.probeTex',
      size: [this.probeDim[0], this.probeDim[1], this.probeDim[2] * 6],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._textures.push(this.probeTex);
    this.probeView = this.probeTex.createView();
    this._vram.probeGridBytes = this.probeDim[0] * this.probeDim[1] * this.probeDim[2] * 6 * 8;

    this.probeSampler = d.createSampler({
      label: 'BitSurfelGI.probeSampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    // Links to BitMipVolumetrics, with stand-ins until connectMedium() is called
    const tex3 = (label, size, usage) => {
      const t = d.createTexture({ label, size, dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | usage });
      this._textures.push(t);
      return t;
    };
    this._fireVisTex = tex3('BitSurfelGI.fireVis', [48, 24, 96], GPUTextureUsage.STORAGE_BINDING);
    this._airTex = tex3('BitSurfelGI.air', [32, 16, 192], GPUTextureUsage.COPY_DST);
    this._airNextTex = tex3('BitSurfelGI.airNext', [32, 16, 192], GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
    this._fireVisView = this._fireVisTex.createView();
    this.airView = this._airTex.createView();
    const none = tex3('BitSurfelGI.noMedium', [1, 1, 1], 0).createView();
    this._medium = {
      buffer: this._createBuf({ label: 'BitSurfelGI.noMediumU', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      volFieldView: none, sunTransView: none, scatterViews: [none, none, none, none, none, none], sampler: null,
    };
    this._hasMedium = false;

    // Placeholder empty static buffers so step() is safe even before setStaticMesh()
    this._allocEmptyStaticBuffers();
    this._writeSampleUniform(1.0);
  }

  _destroyStaticBuffers() {
    for (const b of this._staticBuffers) b.destroy();
    this._staticBuffers.length = 0;
  }

  _allocEmptyStaticBuffers() {
    this._destroyStaticBuffers();
    const mk = (label, size) => this._createBuf({
      label,
      size: Math.max(16, size),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }, this._staticBuffers);
    this._evalSurfelBuf = mk('BitSurfelGI.evalSurfels', 48);
    this._giCellsBuf = mk('BitSurfelGI.giCells', this.numBricks * 8);
    this._giCellIdxBuf = mk('BitSurfelGI.giCellIdx', 16);
    this._occCellRangeBuf = mk('BitSurfelGI.occCellRange', 16);
    this._bitSurfCellBuf = mk('BitSurfelGI.bitSurfCell', 16);
    this._bitSurfGeomBuf = mk('BitSurfelGI.bitSurfGeom', 16);
    this._bitSurfRadBuf = mk('BitSurfelGI.bitSurfRad', 16);
    this._giIrradA = mk('BitSurfelGI.giIrradA', 16);
    this._giIrradB = mk('BitSurfelGI.giIrradB', 16);
    this._vram.surfelCacheBytes = 0;
    this._vram.evalAndAuxBytes = this.numBricks * 8;
  }

  async _initPipelines() {
    const d = this.device;
    const mkPipe = async (label, code, entryPoint) => {
      const mod = d.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter(m => m.type === 'error');
      if (errs.length) {
        throw new Error(`[BitSurfelGI] WGSL error in ${label}: ${errs.map(e => `L${e.lineNum}:${e.message}`).join(' | ')}`);
      }
      return d.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module: mod, entryPoint },
      });
    };

    [
      this._pipeUpdateDyn,
      this._pipeRelight,
      this._pipeRelightDyn,
      this._pipeGiTrace,
      this._pipeProbeBake,
      this._pipeFireVis,
      this._pipeAir,
    ] = await Promise.all([
      mkPipe('BitSurfelGI.updateDyn', SHADER_BIT_UPDATE_DYN, 'csBitUpdateDyn'),
      mkPipe('BitSurfelGI.relight', this._extraLight
        ? this._extraLight.code + SHADER_BIT_RELIGHT.replace('dirIrr += sampleFireLight(p, n);', 'dirIrr += sampleFireLight(p, n) + extraLight(p, n);')
        : SHADER_BIT_RELIGHT, 'csBitRelight'),
      mkPipe('BitSurfelGI.relightDyn', SHADER_BIT_RELIGHT_DYN, 'csBitRelightDyn'),
      mkPipe('BitSurfelGI.giTrace', SHADER_BIT_GI_TRACE, 'csBitGiTrace'),
      mkPipe('BitSurfelGI.probeBake', SHADER_PROBE_BAKE, 'csProbeBake'),
      mkPipe('BitSurfelGI.fireVis', SHADER_FIRE_VIS, 'csFireVis'),
      mkPipe('BitSurfelGI.air', makeAirShader(), 'csAirTrace'),
    ]);

    this._rebuildBindGroups();
  }

  /** Lets smoke and fire light the scene. Pass BitMipVolumetrics.getMedium(), or null to disconnect. */
  connectMedium(medium) {
    if (!this._noMedium) this._noMedium = this._medium;
    this._medium = medium || this._noMedium;
    this._hasMedium = !!medium;
    this._rebuildBindGroups();
  }

  /** One entry matching wgslAirSnippet(). */
  getAirBindGroupEntries(baseBinding = 7) {
    return [{ binding: baseBinding, resource: this.airView }];
  }

  /** Four entries matching wgslMediumSnippet(). */
  getMediumBindGroupEntries(baseBinding = 3) {
    return [
      { binding: baseBinding, resource: { buffer: this._medium.buffer } },
      { binding: baseBinding + 1, resource: this._medium.sunTransView },
      { binding: baseBinding + 2, resource: this._fireVisView },
      { binding: baseBinding + 3, resource: this.probeSampler },
    ];
  }

  _rebuildBindGroups() {
    const d = this.device;
    const med = this._medium;
    this._bgFireVis = d.createBindGroup({
      layout: this._pipeFireVis.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._dynUBuf } },
        { binding: 2, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 3, resource: { buffer: med.buffer } },
        { binding: 4, resource: med.volFieldView },
        { binding: 5, resource: this.probeSampler },
        { binding: 6, resource: this._fireVisView },
      ],
    });
    this._bgAir = d.createBindGroup({
      layout: this._pipeAir.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._dynUBuf } },
        { binding: 2, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 3, resource: { buffer: this._dirtyMaskBuf } },
        { binding: 4, resource: { buffer: this._occCellRangeBuf } },
        { binding: 5, resource: { buffer: this._bitSurfGeomBuf } },
        { binding: 6, resource: { buffer: this._bitSurfRadBuf } },
        { binding: 7, resource: this.airView },
        { binding: 8, resource: this._airNextTex.createView() },
      ],
    });
    this._bgUpdateDyn = d.createBindGroup({
      layout: this._pipeUpdateDyn.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._dynUBuf } },
        { binding: 1, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 2, resource: { buffer: this._prevDynBuf } },
        { binding: 3, resource: { buffer: this._dirtyMaskBuf } },
      ],
    });
    this._bgRelight = d.createBindGroup({
      layout: this._pipeRelight.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._dynUBuf } },
        { binding: 2, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 3, resource: { buffer: this._bitSurfCellBuf } },
        { binding: 4, resource: { buffer: this._bitSurfGeomBuf } },
        { binding: 5, resource: { buffer: this._bitSurfRadBuf } },
        { binding: 6, resource: { buffer: this._dirtyMaskBuf } },
        { binding: 7, resource: this.probeView },
        { binding: 8, resource: this.probeSampler },
        ...this.getMediumBindGroupEntries(9),
        { binding: 13, resource: { buffer: this._occCellRangeBuf } },
        ...(this._extraLight ? this._extraLight.entries : []),
      ],
    });
    this._bgRelightDyn = d.createBindGroup({
      layout: this._pipeRelightDyn.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._dynUBuf } },
        { binding: 2, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 3, resource: this.airView },
        { binding: 4, resource: this.probeSampler },
        ...this.getMediumBindGroupEntries(9),
      ],
    });
    const mkTraceBG = (prevBuf, outBuf) => d.createBindGroup({
      layout: this._pipeGiTrace.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._dynUBuf } },
        { binding: 2, resource: { buffer: this._evalSurfelBuf } },
        { binding: 3, resource: { buffer: this._bitGridMetaBuf } },
        { binding: 4, resource: { buffer: this._dirtyMaskBuf } },
        { binding: 5, resource: { buffer: this._occCellRangeBuf } },
        { binding: 6, resource: { buffer: this._bitSurfGeomBuf } },
        { binding: 7, resource: { buffer: this._bitSurfRadBuf } },
        { binding: 8, resource: { buffer: prevBuf } },
        { binding: 9, resource: { buffer: outBuf } },
        { binding: 10, resource: { buffer: med.buffer } },
        { binding: 11, resource: med.volFieldView },
        { binding: 12, resource: med.sunTransView },
        ...med.scatterViews.map((v, k) => ({ binding: 13 + k, resource: v })),
        { binding: 19, resource: this.probeSampler },
      ],
    });
    this._bgGiTrace = [
      mkTraceBG(this._giIrradA, this._giIrradB),
      mkTraceBG(this._giIrradB, this._giIrradA),
    ];
    const mkBakeBG = (irrBuf) => d.createBindGroup({
      layout: this._pipeProbeBake.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._giUBuf } },
        { binding: 1, resource: { buffer: this._evalSurfelBuf } },
        { binding: 2, resource: { buffer: this._giCellsBuf } },
        { binding: 3, resource: { buffer: this._giCellIdxBuf } },
        { binding: 4, resource: { buffer: irrBuf } },
        { binding: 5, resource: this.probeView },
      ],
    });
    this._bgProbeBake = [
      mkBakeBG(this._giIrradB),
      mkBakeBG(this._giIrradA),
    ];
  }

  _writeSampleUniform(bounceGain = 1.0) {
    const f = new Float32Array(12);
    f[0] = this.boundsMin[0]; f[1] = this.boundsMin[1]; f[2] = this.boundsMin[2]; f[3] = bounceGain;
    f[4] = 1.0 / this.span[0]; f[5] = 1.0 / this.span[1]; f[6] = 1.0 / this.span[2]; f[7] = 1.0;
    f[8] = this.probeDim[0]; f[9] = this.probeDim[1]; f[10] = this.probeDim[2]; f[11] = 0.36;
    this.device.queue.writeBuffer(this._sampleUBuf, 0, f);
  }

  /**
   * Voxelizes ANY standard indexed (or non-indexed) triangle mesh into the 96 KB 64-bit brick occupancy
   * bitfield + 12 B/surfel RGB9E5 oriented surface cache + deterministic area-weighted eval surfels.
   *
   * @param {Float32Array} positionsFloat32 - [x0,y0,z0, x1,y1,z1, ...]
   * @param {Uint32Array|Uint16Array|null} indicesUint32 - triangle indices (or null for non-indexed)
   * @param {Float32Array|Function|null} colorsFloat32OrMaterialFn - per-vertex RGB Float32Array, per-triangle RGB Float32Array, or (pos, nor, triIdx) => [r,g,b]
   */
  setStaticMesh(positionsFloat32, indicesUint32, colorsFloat32OrMaterialFn = null) {
    const t0 = performance.now();
    const pos = positionsFloat32;
    const nVerts = pos ? Math.floor(pos.length / 3) : 0;
    const hasIdx = indicesUint32 && indicesUint32.length >= 3;
    const nTris = hasIdx ? Math.floor(indicesUint32.length / 3) : Math.floor(nVerts / 3);

    if (nTris <= 0) {
      this._nEvalSurfels = 0;
      this._nCacheSurfels = 0;
      this._occupiedCells = 0;
      this._allocEmptyStaticBuffers();
      if (this._pipeUpdateDyn) this._rebuildBindGroups();
      return { evalSurfels: 0, cacheSurfels: 0, occupiedCells: 0, buildMs: 0 };
    }

    const isFn = typeof colorsFloat32OrMaterialFn === 'function';
    const colArr = (!isFn && colorsFloat32OrMaterialFn && colorsFloat32OrMaterialFn.length) ? colorsFloat32OrMaterialFn : null;
    const colPerVert = colArr && colArr.length >= nVerts * 3;
    const colPerTri = colArr && !colPerVert && colArr.length >= nTris * 3;

    const [FX, FY, FZ] = this.gridDim;
    const [CX, CY, CZ] = this.brickDim;
    const [gMinX, gMinY, gMinZ] = this.boundsMin;
    const fInvX = FX / this.span[0], fInvY = FY / this.span[1], fInvZ = FZ / this.span[2];
    const minCell = Math.min(this.cellSz[0], this.cellSz[1], this.cellSz[2]);
    const stepTarget = minCell * 0.48;

    // 1. Voxel surface hash map: key = fineCellIdx * 6 + dominantFace
    const HCAP = 262144, HMASK = HCAP - 1;
    const head = new Int32Array(HCAP);
    head.fill(-1);
    let cap = 65536;
    let keys = new Int32Array(cap);
    let next = new Int32Array(cap);
    let sumW = new Float32Array(cap);
    let sumPx = new Float32Array(cap), sumPy = new Float32Array(cap), sumPz = new Float32Array(cap);
    let sumNx = new Float32Array(cap), sumNy = new Float32Array(cap), sumNz = new Float32Array(cap);
    let minU = new Float32Array(cap), maxU = new Float32Array(cap), minV = new Float32Array(cap), maxV = new Float32Array(cap);
    let sumR = new Float32Array(cap), sumG = new Float32Array(cap), sumB = new Float32Array(cap);
    let nBuckets = 0;

    const grow = () => {
      const nc = cap * 2;
      const gI = a => { const b = new Int32Array(nc); b.set(a); return b; };
      const gF = a => { const b = new Float32Array(nc); b.set(a); return b; };
      keys = gI(keys); next = gI(next); sumW = gF(sumW);
      sumPx = gF(sumPx); sumPy = gF(sumPy); sumPz = gF(sumPz);
      sumNx = gF(sumNx); sumNy = gF(sumNy); sumNz = gF(sumNz);
      minU = gF(minU); maxU = gF(maxU); minV = gF(minV); maxV = gF(maxV);
      sumR = gF(sumR); sumG = gF(sumG); sumB = gF(sumB);
      cap = nc;
    };

    const addVoxelSample = (fx, fy, fz, face, px, py, pz, nx, ny, nz, cr, cg, cb, w, u0, u1, v0, v1) => {
      const cid = (fz * FY + fy) * FX + fx;
      const key = cid * 6 + face;
      const h = (Math.imul(key, 2654435761) >>> 0) & HMASK;
      for (let id = head[h]; id >= 0; id = next[id]) {
        if (keys[id] === key) {
          sumW[id] += w;
          sumPx[id] += px * w; sumPy[id] += py * w; sumPz[id] += pz * w;
          sumNx[id] += nx * w; sumNy[id] += ny * w; sumNz[id] += nz * w;
          minU[id] = Math.min(minU[id], u0); maxU[id] = Math.max(maxU[id], u1);
          minV[id] = Math.min(minV[id], v0); maxV[id] = Math.max(maxV[id], v1);
          sumR[id] += cr * w; sumG[id] += cg * w; sumB[id] += cb * w;
          return;
        }
      }
      if (nBuckets >= cap) grow();
      const id = nBuckets++;
      keys[id] = key;
      next[id] = head[h]; head[h] = id;
      sumW[id] = w;
      sumPx[id] = px * w; sumPy[id] = py * w; sumPz[id] = pz * w;
      sumNx[id] = nx * w; sumNy[id] = ny * w; sumNz[id] = nz * w;
      minU[id] = u0; maxU[id] = u1; minV[id] = v0; maxV[id] = v1;
      sumR[id] = cr * w; sumG[id] = cg * w; sumB[id] = cb * w;
    };

    // Triangle CDF for deterministic area-weighted eval surfel scatter
    const triCdf = new Float64Array(nTris);
    const triNor = new Float32Array(nTris * 3);
    const triAlb = new Float32Array(nTris * 3);
    let totalArea = 0;
    const tmpP = [0, 0, 0], tmpN = [0, 1, 0], part = new Float64Array(10);

    for (let t = 0; t < nTris; t++) {
      const i0 = hasIdx ? indicesUint32[t * 3] : t * 3;
      const i1 = hasIdx ? indicesUint32[t * 3 + 1] : t * 3 + 1;
      const i2 = hasIdx ? indicesUint32[t * 3 + 2] : t * 3 + 2;
      const ax = pos[i0 * 3], ay = pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
      const bx = pos[i1 * 3], by = pos[i1 * 3 + 1], bz = pos[i1 * 3 + 2];
      const cx = pos[i2 * 3], cy = pos[i2 * 3 + 1], cz = pos[i2 * 3 + 2];

      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-8) {
        triCdf[t] = totalArea;
        continue;
      }
      const area = nl * 0.5;
      totalArea += area;
      triCdf[t] = totalArea;
      const unx = nx / nl, uny = ny / nl, unz = nz / nl;
      triNor[t * 3] = unx; triNor[t * 3 + 1] = uny; triNor[t * 3 + 2] = unz;

      let cr = 0.72, cg = 0.70, cb = 0.66;
      if (colPerVert) {
        cr = (colArr[i0 * 3] + colArr[i1 * 3] + colArr[i2 * 3]) / 3;
        cg = (colArr[i0 * 3 + 1] + colArr[i1 * 3 + 1] + colArr[i2 * 3 + 1]) / 3;
        cb = (colArr[i0 * 3 + 2] + colArr[i1 * 3 + 2] + colArr[i2 * 3 + 2]) / 3;
      } else if (colPerTri) {
        cr = colArr[t * 3]; cg = colArr[t * 3 + 1]; cb = colArr[t * 3 + 2];
      } else if (isFn) {
        tmpP[0] = (ax + bx + cx) / 3; tmpP[1] = (ay + by + cy) / 3; tmpP[2] = (az + bz + cz) / 3;
        tmpN[0] = unx; tmpN[1] = uny; tmpN[2] = unz;
        const c = colorsFloat32OrMaterialFn(tmpP, tmpN, t);
        if (c) { cr = c[0]; cg = c[1]; cb = c[2]; }
      }
      triAlb[t * 3] = cr; triAlb[t * 3 + 1] = cg; triAlb[t * 3 + 2] = cb;

      const axn = Math.abs(unx), ayn = Math.abs(uny), azn = Math.abs(unz);
      const face = axn >= ayn && axn >= azn ? (unx >= 0 ? 0 : 1) : (ayn >= azn ? (uny >= 0 ? 2 : 3) : (unz >= 0 ? 4 : 5));

      // Watertight conservative voxel-grid triangle rasterization (zero holes even on giant 2-triangle floors/walls!)
      // Transform vertices to continuous voxel-grid coordinates [0..FX, 0..FY, 0..FZ]
      const vax = (ax - gMinX) * fInvX, vay = (ay - gMinY) * fInvY, vaz = (az - gMinZ) * fInvZ;
      const vbx = (bx - gMinX) * fInvX, vby = (by - gMinY) * fInvY, vbz = (bz - gMinZ) * fInvZ;
      const vcx = (cx - gMinX) * fInvX, vcy = (cy - gMinY) * fInvY, vcz = (cz - gMinZ) * fInvZ;

      const gx0 = Math.max(0, Math.floor(Math.min(vax, vbx, vcx)));
      const gx1 = Math.min(FX - 1, Math.floor(Math.max(vax, vbx, vcx)));
      const gy0 = Math.max(0, Math.floor(Math.min(vay, vby, vcy)));
      const gy1 = Math.min(FY - 1, Math.floor(Math.max(vay, vby, vcy)));
      const gz0 = Math.max(0, Math.floor(Math.min(vaz, vbz, vcz)));
      const gz1 = Math.min(FZ - 1, Math.floor(Math.max(vaz, vbz, vcz)));
      if (gx0 > gx1 || gy0 > gy1 || gz0 > gz1) continue;

      // Voxel-space triangle normal for exact plane evaluation
      const ve1x = vbx - vax, ve1y = vby - vay, ve1z = vbz - vaz;
      const ve2x = vcx - vax, ve2y = vcy - vay, ve2z = vcz - vaz;
      const vnx = ve1y * ve2z - ve1z * ve2y;
      const vny = ve1z * ve2x - ve1x * ve2z;
      const vnz = ve1x * ve2y - ve1y * ve2x;
      const avnx = Math.abs(vnx), avny = Math.abs(vny), avnz = Math.abs(vnz);

      // Project onto dominant voxel axis (0=X, 1=Y, 2=Z) so every pierced voxel is visited conservatively
      const dom = avnx >= avny && avnx >= avnz ? 0 : (avny >= avnz ? 1 : 2);
      let uA, vA, wA, uB, vB, wB, uC, vC, wC, nu, nv, nw, u0, u1, v0, v1, w0, w1;
      if (dom === 0) {
        uA = vay; vA = vaz; wA = vax; uB = vby; vB = vbz; wB = vbx; uC = vcy; vC = vcz; wC = vcx;
        nu = vny; nv = vnz; nw = vnx; u0 = gy0; u1 = gy1; v0 = gz0; v1 = gz1; w0 = gx0; w1 = gx1;
      } else if (dom === 1) {
        uA = vax; vA = vaz; wA = vay; uB = vbx; vB = vbz; wB = vby; uC = vcx; vC = vcz; wC = vcy;
        nu = vnx; nv = vnz; nw = vny; u0 = gx0; u1 = gx1; v0 = gz0; v1 = gz1; w0 = gy0; w1 = gy1;
      } else {
        uA = vax; vA = vay; wA = vaz; uB = vbx; vB = vby; wB = vbz; uC = vcx; vC = vcy; wC = vcz;
        nu = vnx; nv = vny; nw = vnz; u0 = gx0; u1 = gx1; v0 = gy0; v1 = gy1; w0 = gz0; w1 = gz1;
      }

      const area2D = (uB - uA) * (vC - vA) - (vB - vA) * (uC - uA);
      if (Math.abs(area2D) < 1e-9 || Math.abs(nw) < 1e-9) continue;

      // 2D inward edge normals for conservative triangle-cell overlap test
      const sgn = area2D > 0 ? 1 : -1;
      const e0u = -(vB - vA) * sgn, e0v = (uB - uA) * sgn, r0 = 0.5 * (Math.abs(e0u) + Math.abs(e0v));
      const e1u = -(vC - vB) * sgn, e1v = (uC - uB) * sgn, r1 = 0.5 * (Math.abs(e1u) + Math.abs(e1v));
      const e2u = -(vA - vC) * sgn, e2v = (uA - uC) * sgn, r2 = 0.5 * (Math.abs(e2u) + Math.abs(e2v));
      const invNw = -1.0 / nw;
      const wSlopeU = nu * invNw;
      const wSlopeV = nv * invNw;
      const wHalfSpan = 0.5 * (Math.abs(wSlopeU) + Math.abs(wSlopeV));
      const tri = [vax, vay, vaz, vbx, vby, vbz, vcx, vcy, vcz];
      const flat = face >> 1, fu = (flat + 1) % 3, fv = (flat + 2) % 3;
      const flat2 = Math.abs([vnx, vny, vnz][flat]) * 0.5; // area seen along that axis, in grid units

      for (let iv = v0; iv <= v1; iv++) {
        const cv = iv + 0.5;
        const d0v = e0v * (cv - vA), d1v = e1v * (cv - vB), d2v = e2v * (cv - vC);
        for (let iu = u0; iu <= u1; iu++) {
          const cu = iu + 0.5;
          if (e0u * (cu - uA) + d0v + r0 < -1e-6) continue;
          if (e1u * (cu - uB) + d1v + r1 < -1e-6) continue;
          if (e2u * (cu - uC) + d2v + r2 < -1e-6) continue;

          const wMid = wA + (cu - uA) * wSlopeU + (cv - vA) * wSlopeV;
          const iwLo = Math.max(w0, Math.floor(wMid - wHalfSpan));
          const iwHi = Math.min(w1, Math.floor(wMid + wHalfSpan));
          for (let iw = iwLo; iw <= iwHi; iw++) {
            const fx = dom === 0 ? iw : iu, fy = dom === 1 ? iw : (dom === 0 ? iu : iv), fz = dom === 2 ? iw : iv;
            if (!clipToCell(tri, fx, fy, fz, flat, part)) continue;
            const at = [fx, fy, fz];
            addVoxelSample(fx, fy, fz, face,
              gMinX + part[1] * this.cellSz[0], gMinY + part[2] * this.cellSz[1], gMinZ + part[3] * this.cellSz[2],
              unx, uny, unz, cr, cg, cb, area * part[0] / Math.max(flat2, 1e-12) + 1e-9,
              part[4 + fu] - at[fu], part[7 + fu] - at[fu], part[4 + fv] - at[fv], part[7 + fv] - at[fv]);
          }
        }
      }
    }

    // 2. Group buckets by brick -> fine voxel -> pack popcnt-indexed 2-level bitfield + 12 B/surfel cache
    const brickLists = new Array(this.numBricks);
    for (let i = 0; i < nBuckets; i++) {
      const cid = Math.floor(keys[i] / 6);
      const fx = cid % FX;
      const rem = (cid - fx) / FX;
      const fy = rem % FY;
      const fz = (rem - fy) / FY;
      const bId = ((fz >> 2) * CY + (fy >> 2)) * CX + (fx >> 2);
      const bit = ((fz & 3) << 4) | ((fy & 3) << 2) | (fx & 3);
      let lst = brickLists[bId];
      if (!lst) { lst = []; brickLists[bId] = lst; }
      lst.push({ id: i, bit, fx, fy, fz });
    }

    const metaArr = new Uint32Array(this.metaTotalU32);
    const occCellRanges = [];
    const surfCellArr = [];
    const surfGeomArr = []; // pairs of u32

    for (let bId = 0; bId < this.numBricks; bId++) {
      metaArr[this.metaOff.brickBase + bId] = occCellRanges.length;
      const lst = brickLists[bId];
      if (!lst || lst.length === 0) continue;

      // Sort by 64-bit voxel index so bitRank64 maps directly to occCellRanges[bBase + rank]
      lst.sort((a, b) => a.bit - b.bit);
      let lo = 0, hi = 0;
      let idx = 0;
      while (idx < lst.length) {
        const bit = lst[idx].bit;
        const { fx, fy, fz } = lst[idx];
        let end = idx + 1;
        while (end < lst.length && lst[end].bit === bit) end++;
        const count = Math.min(6, end - idx); // up to 6 face orientations per voxel
        const startSurf = surfCellArr.length;
        occCellRanges.push(((startSurf << 4) | count) >>> 0);

        if (bit < 32) lo = (lo | (1 << bit)) >>> 0;
        else hi = (hi | (1 << (bit - 32))) >>> 0;

        for (let k = 0; k < count; k++) {
          const bid = lst[idx + k].id;
          const invW = 1 / sumW[bid];
          const px = sumPx[bid] * invW;
          const py = sumPy[bid] * invW;
          const pz = sumPz[bid] * invW;
          let nx = sumNx[bid], ny = sumNy[bid], nz = sumNz[bid];
          const nl = Math.hypot(nx, ny, nz) || 1;
          nx /= nl; ny /= nl; nz /= nl;
          const cr = sumR[bid] * invW, cg = sumG[bid] * invW, cb = sumB[bid] * invW;

          const lx4 = Math.max(0, Math.min(15, Math.floor(((px - gMinX) * fInvX - fx) * 16)));
          const ly4 = Math.max(0, Math.min(15, Math.floor(((py - gMinY) * fInvY - fy) * 16)));
          const lz4 = Math.max(0, Math.min(15, Math.floor(((pz - gMinZ) * fInvZ - fz) * 16)));
          const low = v => Math.max(0, Math.min(15, Math.floor(v * 16 + 1e-3)));
          const high = v => Math.max(0, Math.min(15, Math.ceil(v * 16 - 1e-3) - 1));
          const ext = [low(minU[bid]), high(maxU[bid]), low(minV[bid]), high(maxV[bid])];
          const [w0, w1] = packBitSurfel(lx4, ly4, lz4, nx, ny, nz, false, (keys[bid] % 6) >> 1, ext, cr, cg, cb);
          surfGeomArr.push(w0, w1);
          surfCellArr.push((fx | (fy << 8) | (fz << 16) | (bit << 24)) >>> 0);
        }
        idx = end;
      }

      metaArr[this.metaOff.fineStatic + bId * 2] = lo >>> 0;
      metaArr[this.metaOff.fineStatic + bId * 2 + 1] = hi >>> 0;
      metaArr[this.metaOff.fineLive + bId * 2] = lo >>> 0;
      metaArr[this.metaOff.fineLive + bId * 2 + 1] = hi >>> 0;
      if ((lo | hi) !== 0) {
        metaArr[this.metaOff.coarse + (bId >>> 5)] =
          (metaArr[this.metaOff.coarse + (bId >>> 5)] | (1 << (bId & 31))) >>> 0;
      }
    }

    // 3. Deterministic area-weighted eval surfel scatter (<= maxSurfels) + coarse spatial grid for csProbeBake
    let nEval = totalArea > 1e-6 ? Math.min(this.maxSurfels, Math.max(64, this.maxSurfels)) : 0;
    let evalData = new Float32Array(Math.max(1, nEval) * 12);
    const cellCounts = new Uint32Array(this.numBricks);
    const evalCellOf = new Uint32Array(Math.max(1, nEval));
    const cInvX = CX / this.span[0], cInvY = CY / this.span[1], cInvZ = CZ / this.span[2];

    // Candidates spread evenly over the area; buried ones are dropped and their places given to the rest.
    const isBuried = makeBuriedTest(pos, hasIdx ? indicesUint32 : null, nTris, this.boundsMin, this.span, this.brickDim);
    const pick = (i, n, out) => {
      const uArea = ((i + 0.5) / n) * totalArea;
      let lo = 0, hi = nTris - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (triCdf[mid] < uArea) lo = mid + 1;
        else hi = mid;
      }
      // Low-discrepancy Halton barycentric coordinates
      let r1 = halton(i + 1, 2);
      let r2 = halton(i + 1, 3);
      if (r1 + r2 > 1.0) { r1 = 1.0 - r1; r2 = 1.0 - r2; }
      const r0 = 1.0 - r1 - r2;
      const i0 = (hasIdx ? indicesUint32[lo * 3] : lo * 3) * 3;
      const i1 = (hasIdx ? indicesUint32[lo * 3 + 1] : lo * 3 + 1) * 3;
      const i2 = (hasIdx ? indicesUint32[lo * 3 + 2] : lo * 3 + 2) * 3;
      for (let a = 0; a < 3; a++) out[a] = pos[i0 + a] * r0 + pos[i1 + a] * r1 + pos[i2 + a] * r2;
      out[3] = lo;
      return !isBuried(out[0], out[1], out[2], [triNor[lo * 3], triNor[lo * 3 + 1], triNor[lo * 3 + 2]]);
    };
    const cand = [0, 0, 0, 0];
    let seen = 0;
    const nProbe = Math.min(1024, nEval);
    for (let i = 0; i < nProbe; i++) if (pick(i, nProbe, cand)) seen++;
    const nCand = nEval > 0 ? Math.min(nEval * 8, Math.ceil(nEval * nProbe / Math.max(seen, 1))) : 0;
    let nKept = 0;
    for (let i = 0; i < nCand && nKept < nEval; i++) {
      if (!pick(i, nCand, cand)) continue;
      const [px, py, pz, t] = cand;
      const o = nKept * 12;
      evalData[o + 0] = px; evalData[o + 1] = py; evalData[o + 2] = pz; evalData[o + 3] = minCell;
      evalData[o + 4] = triNor[t * 3]; evalData[o + 5] = triNor[t * 3 + 1]; evalData[o + 6] = triNor[t * 3 + 2]; evalData[o + 7] = 0;
      evalData[o + 8] = triAlb[t * 3]; evalData[o + 9] = triAlb[t * 3 + 1]; evalData[o + 10] = triAlb[t * 3 + 2]; evalData[o + 11] = 0;

      const cx = Math.max(0, Math.min(CX - 1, Math.floor((px - gMinX) * cInvX)));
      const cy = Math.max(0, Math.min(CY - 1, Math.floor((py - gMinY) * cInvY)));
      const cz = Math.max(0, Math.min(CZ - 1, Math.floor((pz - gMinZ) * cInvZ)));
      const cid = (cz * CY + cy) * CX + cx;
      evalCellOf[nKept++] = cid;
      cellCounts[cid]++;
    }
    nEval = nKept;
    evalData = evalData.subarray(0, Math.max(1, nEval) * 12);

    const giCellsArr = new Uint32Array(this.numBricks * 2);
    const cellCursor = new Uint32Array(this.numBricks);
    let offset = 0;
    for (let c = 0; c < this.numBricks; c++) {
      giCellsArr[c * 2] = offset;
      giCellsArr[c * 2 + 1] = cellCounts[c];
      cellCursor[c] = offset;
      offset += cellCounts[c];
    }
    const giCellIdxArr = new Uint32Array(Math.max(1, nEval));
    for (let i = 0; i < nEval; i++) {
      const cid = evalCellOf[i];
      giCellIdxArr[cellCursor[cid]++] = i;
    }

    // 4. Upload to GPU buffers
    this._nEvalSurfels = nEval;
    this._nCacheSurfels = surfCellArr.length;
    this._occupiedCells = occCellRanges.length;

    const q = this.device.queue;
    q.writeBuffer(this._bitGridMetaBuf, 0, metaArr);
    // Initialize prevDynState to match static state so first frame triggers clean reset
    const prevDynInit = new Uint32Array(this.numBricks * 3);
    for (let b = 0; b < this.numBricks; b++) {
      prevDynInit[b * 2] = metaArr[this.metaOff.fineStatic + b * 2];
      prevDynInit[b * 2 + 1] = metaArr[this.metaOff.fineStatic + b * 2 + 1];
    }
    q.writeBuffer(this._prevDynBuf, 0, prevDynInit);

    this._destroyStaticBuffers();
    const uploadBuf = (label, typedArr) => {
      const byteLen = Math.max(16, Math.ceil(typedArr.byteLength / 4) * 4);
      const buf = this._createBuf({
        label,
        size: byteLen,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      }, this._staticBuffers);
      if (typedArr.byteLength > 0) q.writeBuffer(buf, 0, typedArr);
      return buf;
    };

    const occRangeU32 = new Uint32Array(Math.max(1, occCellRanges.length));
    occRangeU32.set(occCellRanges);
    const surfCellU32 = new Uint32Array(Math.max(1, surfCellArr.length));
    surfCellU32.set(surfCellArr);
    const surfGeomU32 = new Uint32Array(Math.max(2, surfGeomArr.length));
    surfGeomU32.set(surfGeomArr);

    this._evalSurfelBuf = uploadBuf('BitSurfelGI.evalSurfels', evalData);
    this._giCellsBuf = uploadBuf('BitSurfelGI.giCells', giCellsArr);
    this._giCellIdxBuf = uploadBuf('BitSurfelGI.giCellIdx', giCellIdxArr);
    this._occCellRangeBuf = uploadBuf('BitSurfelGI.occCellRange', occRangeU32);
    this._bitSurfCellBuf = uploadBuf('BitSurfelGI.bitSurfCell', surfCellU32);
    this._bitSurfGeomBuf = uploadBuf('BitSurfelGI.bitSurfGeom', surfGeomU32);

    const radBytes = Math.max(16, this._nCacheSurfels * 4);
    this._bitSurfRadBuf = this._createBuf({
      label: 'BitSurfelGI.bitSurfRad',
      size: radBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }, this._staticBuffers);

    const irradBytes = Math.max(16, nEval * 16);
    this._giIrradA = this._createBuf({
      label: 'BitSurfelGI.giIrradA',
      size: irradBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }, this._staticBuffers);
    this._giIrradB = this._createBuf({
      label: 'BitSurfelGI.giIrradB',
      size: irradBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }, this._staticBuffers);

    // Track exact VRAM bytes: 12 B/surfel core cache = geom (8 B) + rad (4 B)
    this._vram.surfelCacheBytes = surfGeomU32.byteLength + radBytes;
    this._vram.evalAndAuxBytes =
      evalData.byteLength + giCellsArr.byteLength + giCellIdxArr.byteLength +
      occRangeU32.byteLength + surfCellU32.byteLength + irradBytes * 2;

    this._topoReset = true;
    this._blendSpan = 1;
    this._pingPong = 0;
    if (this._pipeUpdateDyn) this._rebuildBindGroups();

    return {
      evalSurfels: this._nEvalSurfels,
      cacheSurfels: this._nCacheSurfels,
      occupiedCells: this._occupiedCells,
      buildMs: +(performance.now() - t0).toFixed(1),
    };
  }

  /**
   * Instant GPU 64-bit bitfield carving (up to 8 spherical breach openings, < 0.02 ms, zero BVH rebuild).
   * @param {Array<{center:number[], radius:number}|number[]>} spheresArray
   */
  setBreachSpheres(spheresArray = []) {
    const list = Array.isArray(spheresArray) ? spheresArray : [];
    const n = Math.min(MAX_BREACHES, list.length);
    this._nBreaches = n;
    for (let i = 0; i < MAX_BREACHES; i++) {
      if (i < n) {
        const s = list[i];
        if (Array.isArray(s)) {
          this._breaches[i] = [s[0] || 0, s[1] || 0, s[2] || 0, Math.max(0, s[3] || 0)];
        } else {
          const c = s.center || [0, 0, 0];
          this._breaches[i] = [c[0] || 0, c[1] || 0, c[2] || 0, Math.max(0, s.radius ?? 0)];
        }
      } else {
        this._breaches[i] = [0, -100, 0, 0];
      }
    }
  }

  /**
   * Instant GPU 64-bit dynamic OBB injection (up to 12 oriented colored/emissive boxes).
   * @param {Array<{center:number[], halfExtents:number[], axes?:number[][], yaw?:number, pitch?:number, roll?:number, color?:number[], emissive?:number[]}>} boxesArray
   */
  setDynamicBoxes(boxesArray = []) {
    const list = Array.isArray(boxesArray) ? boxesArray : [];
    const n = Math.min(MAX_DYN_BOXES, list.length);
    this._nBoxes = n;
    for (let i = 0; i < MAX_DYN_BOXES; i++) {
      if (i < n) {
        const b = list[i];
        const c = b.center || [0, 0, 0];
        const he = b.halfExtents || b.halfExt || [0.5, 0.5, 0.5];
        let ax, ay, az;
        if (b.axes && b.axes.length === 3) {
          ax = normalize3(b.axes[0], [1, 0, 0]);
          ay = normalize3(b.axes[1], [0, 1, 0]);
          az = normalize3(b.axes[2], [0, 0, 1]);
        } else if (b.yaw != null || b.pitch != null || b.roll != null) {
          [ax, ay, az] = eulerBasis(b.yaw || 0, b.pitch || 0, b.roll || 0);
        } else {
          ax = [1, 0, 0]; ay = [0, 1, 0]; az = [0, 0, 1];
        }
        const ex = Math.abs(ax[0]) * he[0] + Math.abs(ay[0]) * he[1] + Math.abs(az[0]) * he[2];
        const ey = Math.abs(ax[1]) * he[0] + Math.abs(ay[1]) * he[1] + Math.abs(az[1]) * he[2];
        const ez = Math.abs(ax[2]) * he[0] + Math.abs(ay[2]) * he[1] + Math.abs(az[2]) * he[2];
        this._boxes[i] = {
          center: [c[0], c[1], c[2]],
          halfExt: [Math.max(0.01, he[0]), Math.max(0.01, he[1]), Math.max(0.01, he[2])],
          ax, ay, az,
          alb: b.color ? [b.color[0], b.color[1], b.color[2]] : [0.85, 0.45, 0.15],
          emit: b.emissive ? [b.emissive[0], b.emissive[1], b.emissive[2]] : [0, 0, 0],
          aabbMin: [c[0] - ex, c[1] - ey, c[2] - ez],
          aabbMax: [c[0] + ex, c[1] + ey, c[2] + ez],
        };
      } else {
        this._boxes[i] = {
          center: [0, -100, 0], halfExt: [0.01, 0.01, 0.01],
          ax: [1, 0, 0], ay: [0, 1, 0], az: [0, 0, 1],
          alb: [0, 0, 0], emit: [0, 0, 0],
          aabbMin: [-0.01, -100.01, -0.01], aabbMax: [0.01, -99.99, 0.01],
        };
      }
    }
  }

  /**
   * Executes the 4-stage BitSurfelGI pipeline:
   *   csBitUpdateDyn -> csBitRelight (+ csBitRelightDyn) -> csBitGiTrace -> csProbeBake
   * Updates `this.probeTex` (6-face Ambient-Cube rgba16float) for O(1) triangle fragment shader sampling.
   */
  step(commandEncoder, opts = {}) {
    const sunDir = normalize3(opts.sunDir || [0.55, 0.72, 0.42], [0, 1, 0]);
    const sunColor = opts.sunColor || [3.8, 3.4, 2.7];
    const skyColor = opts.skyColor || [0.42, 0.64, 1.05];
    const skyBottom = opts.skyBottom || [0.24, 0.20, 0.16];
    const bounceGain = opts.bounceGain ?? 1.0;
    let raysPerSurfel = Math.max(4, Math.min(16, (opts.raysPerSurfel ?? this.raysPerSurfel) | 0));
    const frameIndex = (opts.frameIndex ?? this._frameCounter++) | 0;
    // Light is blended over about 1 / emaAlpha frames, which hides the noise of 8 rays a sample. When a wall
    // opens most of the old light is dropped in the first few frames; when the sun, sky or bounce strength or the number of boxes changes, or
    // another kind of smoke is chosen (mediumId), it is blended out
    // quickly, so dragging a slider does not show raw noise. Both taper back over the following frames.
    // Moving boxes do not restart it.
    const litBy = [...sunDir, ...sunColor, ...skyColor, ...skyBottom, bounceGain, this._nBoxes, opts.mediumId ?? 0];
    const wallChanged = this._breaches.some((b, i) => b.some((v, k) => Math.abs(v - this._prevBreaches[i][k]) > 1e-4));
    const lightChanged = !!this._litBy && litBy.some((v, i) => Math.abs(v - this._litBy[i]) > 1e-4);
    this._litBy = litBy;
    const turns = this._topoReset || wallChanged ? 1 : Math.max(1, opts.relightTurns ?? 4);
    this._blendSpan = wallChanged ? Math.min(this._blendSpan, opts.wallSpan ?? 1.6) : lightChanged ? Math.min(this._blendSpan, 4) : this._blendSpan + 0.3;
    if (this._blendSpan < 6) raysPerSurfel = 16; // twice the rays while the light is changing
    const emaAlpha = Math.max(opts.emaAlpha ?? 0.02, 1 / this._blendSpan);
    const multiBounceFeedback = opts.multiBounceFeedback ?? 1.0;
    const tsSet = opts.timestampQuerySet || null;
    const tsIdx = opts.timestampStartIndex ?? 0;

    // Upload DynU
    const dynBuf = new ArrayBuffer(144 * 16);
    const df = new Float32Array(dynBuf);
    const du = new Uint32Array(dynBuf);
    let o = 0;
    df[o++] = this._nBreaches; df[o++] = this._nBoxes; df[o++] = this._topoReset ? 1.0 : 0.0; df[o++] = frameIndex;
    df[o++] = this.boundsMin[0]; df[o++] = this.boundsMin[1]; df[o++] = this.boundsMin[2]; df[o++] = this.radStep;
    df[o++] = this.gridDim[0] / this.span[0]; df[o++] = this.gridDim[1] / this.span[1]; df[o++] = this.gridDim[2] / this.span[2]; df[o++] = this.numBricks;
    df[o++] = this.cellSz[0]; df[o++] = this.cellSz[1]; df[o++] = this.cellSz[2]; df[o++] = this.coarseU32;
    du[o++] = this.brickDim[0]; du[o++] = this.brickDim[1]; du[o++] = this.brickDim[2]; du[o++] = this.numBricks;
    du[o++] = this.metaOff.coarse; du[o++] = this.metaOff.brickBase; du[o++] = this.metaOff.dynBrick; du[o++] = this.metaOff.fineLive;
    du[o++] = this.metaOff.fineStatic; du[o++] = this.metaOff.dynRad; du[o++] = this.gridDim[0]; du[o++] = this.gridDim[1];
    du[o++] = this.gridDim[2]; du[o++] = this.coarseU32; du[o++] = opts.dropHistoryOnChange ? 1 : 0; du[o++] = 0;

    for (let i = 0; i < MAX_BREACHES; i++) {
      const b = this._breaches[i];
      df[o++] = b[0]; df[o++] = b[1]; df[o++] = b[2]; df[o++] = b[3];
    }
    for (let i = 0; i < MAX_BREACHES; i++) {
      const b = this._prevBreaches[i];
      df[o++] = b[0]; df[o++] = b[1]; df[o++] = b[2]; df[o++] = b[3];
    }
    for (let i = 0; i < MAX_DYN_BOXES; i++) {
      const bx = this._boxes[i];
      df[o++] = bx.center[0]; df[o++] = bx.center[1]; df[o++] = bx.center[2]; df[o++] = bx.halfExt[0];
      df[o++] = bx.ax[0];     df[o++] = bx.ax[1];     df[o++] = bx.ax[2];     df[o++] = bx.halfExt[1];
      df[o++] = bx.ay[0];     df[o++] = bx.ay[1];     df[o++] = bx.ay[2];     df[o++] = bx.halfExt[2];
      df[o++] = bx.az[0];     df[o++] = bx.az[1];     df[o++] = bx.az[2];     df[o++] = i;
      df[o++] = bx.alb[0];    df[o++] = bx.alb[1];    df[o++] = bx.alb[2];    df[o++] = 0;
      df[o++] = bx.emit[0];   df[o++] = bx.emit[1];   df[o++] = bx.emit[2];   df[o++] = 0;
      df[o++] = bx.aabbMin[0]; df[o++] = bx.aabbMin[1]; df[o++] = bx.aabbMin[2]; df[o++] = 0;
      df[o++] = bx.aabbMax[0]; df[o++] = bx.aabbMax[1]; df[o++] = bx.aabbMax[2]; df[o++] = 0;
    }
    for (let i = 0; i < MAX_DYN_BOXES; i++) {
      const pm = this._prevBoxes[i].aabbMin;
      df[o++] = pm[0]; df[o++] = pm[1]; df[o++] = pm[2]; df[o++] = 0;
    }
    for (let i = 0; i < MAX_DYN_BOXES; i++) {
      const pm = this._prevBoxes[i].aabbMax;
      df[o++] = pm[0]; df[o++] = pm[1]; df[o++] = pm[2]; df[o++] = 0;
    }
    this.device.queue.writeBuffer(this._dynUBuf, 0, dynBuf);

    // Upload GiU
    const gf = new Float32Array(64);
    const maxTraceDist = Math.hypot(this.span[0], this.span[1], this.span[2]);
    const brickCell = Math.max(this.span[0] / this.brickDim[0], this.span[1] / this.brickDim[1], this.span[2] / this.brickDim[2]);
    const probeRadSq = Math.pow(brickCell * 1.9, 2);
    let go = 0;
    gf[go++] = this._nEvalSurfels; gf[go++] = this._nCacheSurfels; gf[go++] = raysPerSurfel; gf[go++] = frameIndex;
    gf[go++] = bounceGain; gf[go++] = emaAlpha; gf[go++] = multiBounceFeedback; gf[go++] = maxTraceDist;
    gf[go++] = sunDir[0]; gf[go++] = sunDir[1]; gf[go++] = sunDir[2]; gf[go++] = 1.0;
    gf[go++] = sunColor[0]; gf[go++] = sunColor[1]; gf[go++] = sunColor[2]; gf[go++] = turns;
    gf[go++] = skyColor[0]; gf[go++] = skyColor[1]; gf[go++] = skyColor[2]; gf[go++] = 0;
    gf[go++] = skyBottom[0]; gf[go++] = skyBottom[1]; gf[go++] = skyBottom[2]; gf[go++] = 0;
    gf[go++] = this.boundsMin[0]; gf[go++] = this.boundsMin[1]; gf[go++] = this.boundsMin[2]; gf[go++] = this.radStep;
    gf[go++] = 1 / this.span[0]; gf[go++] = 1 / this.span[1]; gf[go++] = 1 / this.span[2]; gf[go++] = 0;
    gf[go++] = this.gridDim[0] / this.span[0]; gf[go++] = this.gridDim[1] / this.span[1]; gf[go++] = this.gridDim[2] / this.span[2]; gf[go++] = 0;
    gf[go++] = this.gridDim[0]; gf[go++] = this.gridDim[1]; gf[go++] = this.gridDim[2]; gf[go++] = 0;
    gf[go++] = this.brickDim[0] / this.span[0]; gf[go++] = this.brickDim[1] / this.span[1]; gf[go++] = this.brickDim[2] / this.span[2]; gf[go++] = 0;
    gf[go++] = this.brickDim[0]; gf[go++] = this.brickDim[1]; gf[go++] = this.brickDim[2]; gf[go++] = 0;
    gf[go++] = this.probeDim[0]; gf[go++] = this.probeDim[1]; gf[go++] = this.probeDim[2]; gf[go++] = probeRadSq;
    this.device.queue.writeBuffer(this._giUBuf, 0, gf);

    this._writeSampleUniform(bounceGain);

    // Sync prev state after scheduling upload
    for (let i = 0; i < MAX_BREACHES; i++) this._prevBreaches[i] = this._breaches[i].slice();
    for (let i = 0; i < MAX_DYN_BOXES; i++) {
      this._prevBoxes[i].aabbMin = this._boxes[i].aabbMin.slice();
      this._prevBoxes[i].aabbMax = this._boxes[i].aabbMax.slice();
    }
    this._topoReset = false;

    const passDescStart = tsSet ? { timestampWrites: { querySet: tsSet, beginningOfPassWriteIndex: tsIdx } } : {};
    const passDescEnd = tsSet ? { timestampWrites: { querySet: tsSet, endOfPassWriteIndex: tsIdx + 1 } } : {};

    // Pass 1: csBitUpdateDyn
    {
      const pass = commandEncoder.beginComputePass(passDescStart);
      pass.setPipeline(this._pipeUpdateDyn);
      pass.setBindGroup(0, this._bgUpdateDyn);
      pass.dispatchWorkgroups(Math.ceil(this.numBricks / 32));
      pass.end();
    }

    // Which of the fire's lights reaches where (needs this frame's boxes and openings)
    if (this._hasMedium) {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeFireVis);
      pass.setBindGroup(0, this._bgFireVis);
      pass.dispatchWorkgroups(12, 6, 12);
      pass.end();
    }

    // Pass 2: csBitRelight + csBitRelightDyn (reads previous probeTex for multi-bounce feedback)
    if (this._nCacheSurfels > 0 || this._nBoxes > 0) {
      const pass = commandEncoder.beginComputePass();
      if (this._nCacheSurfels > 0) {
        pass.setPipeline(this._pipeRelight);
        pass.setBindGroup(0, this._bgRelight);
        pass.dispatchWorkgroups(Math.ceil(this._nCacheSurfels / turns / 64));
      }
      if (this._nBoxes > 0) {
        pass.setPipeline(this._pipeRelightDyn);
        pass.setBindGroup(0, this._bgRelightDyn);
        pass.dispatchWorkgroups(Math.ceil(TOTAL_DYN_MICRO / 64));
      }
      pass.end();
    }

    // Pass 3: csBitGiTrace
    const pp = this._pingPong;
    if (this._nEvalSurfels > 0) {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeGiTrace);
      pass.setBindGroup(0, this._bgGiTrace[pp]);
      pass.dispatchWorkgroups(Math.ceil(this._nEvalSurfels / 4));
      pass.end();
    }

    // Light from surfaces and sky in open air, for next frame's smoke and moving objects
    if (this._hasMedium || this._nBoxes > 0) {
      const pass = commandEncoder.beginComputePass();
      pass.setPipeline(this._pipeAir);
      pass.setBindGroup(0, this._bgAir);
      pass.dispatchWorkgroups(8, 4, 8);
      pass.end();
      commandEncoder.copyTextureToTexture({ texture: this._airNextTex }, { texture: this._airTex }, [32, 16, 192]);
    }

    // Pass 4: csProbeBake (writes probeTex)
    {
      const pass = commandEncoder.beginComputePass(passDescEnd);
      pass.setPipeline(this._pipeProbeBake);
      pass.setBindGroup(0, this._bgProbeBake[pp]);
      pass.dispatchWorkgroups(
        Math.ceil(this.probeDim[0] / 4),
        Math.ceil(this.probeDim[1] / 4),
        Math.ceil(this.probeDim[2] / 4)
      );
      pass.end();
    }

    this._pingPong = 1 - pp;
  }

  /**
   * Returns 3 GPUBindGroupEntry items matching BitSurfelGI.WGSL_SAMPLE_SNIPPET:
   *   baseBinding + 0: 6-face Ambient-Cube probeTex (texture_3d<f32>)
   *   baseBinding + 1: linear sampler
   *   baseBinding + 2: sample uniform buffer
   */
  getBindGroupEntries(baseBinding = 0) {
    return [
      { binding: baseBinding, resource: this.probeView },
      { binding: baseBinding + 1, resource: this.probeSampler },
      { binding: baseBinding + 2, resource: { buffer: this._sampleUBuf } },
    ];
  }

  /**
   * Exact tracked VRAM breakdown & active surfel telemetry.
   */
  getStats() {
    const MB = 1024 * 1024;
    const totalBytes =
      this._vram.bitMetaBytes +
      this._vram.surfelCacheBytes +
      this._vram.probeGridBytes +
      this._vram.evalAndAuxBytes +
      (48 * 24 * 96 + 2 * 32 * 16 * 192) * 8 +
      256 + 144 * 16 + 48;
    return {
      bitOccupancyKB: +(this._vram.bitOccupancyBytes / 1024).toFixed(2),
      bitMetaTotalKB: +(this._vram.bitMetaBytes / 1024).toFixed(2),
      surfelCacheMB: +(this._vram.surfelCacheBytes / MB).toFixed(3),
      probeGridMB: +(this._vram.probeGridBytes / MB).toFixed(3),
      evalAndAuxMB: +(this._vram.evalAndAuxBytes / MB).toFixed(3),
      totalVramMB: +(totalBytes / MB).toFixed(3),
      activeSurfels: this._nEvalSurfels,
      cacheSurfels: this._nCacheSurfels,
      occupiedCells: this._occupiedCells,
      bytesPerCacheSurfel: 12,
    };
  }

  destroy() {
    this._destroyStaticBuffers();
    for (const b of this._buffers) b.destroy();
    for (const t of this._textures) t.destroy();
    this._buffers.length = 0;
    this._textures.length = 0;
  }
}
