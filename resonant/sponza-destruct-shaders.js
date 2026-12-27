// Shaders for resonant/sponza-destruct.html (Regime B: Live Destructible / Dynamic-Topology Sponza with Live Multi-Bounce GI)
// Compares per-frame dynamic topology updates:
//   - Wave Packets + GPU 32x16x24 Surfel Grid Rebuild + Multi-Bounce GI (ZERO BVH, ZERO remeshing)
//   - Traditional Triangles + Per-Frame GPU LBVH Rebuild (2-bit vec4u Radix Sort + 4-level Morton Heap Treelet BVH) + BVH GI
//   - Hybrid: Hardware Triangles Primary + GPU Surfel Grid Rebuild + Multi-Bounce GI (ZERO BVH)
// Note: WebGPU has no hardware RT (DXR/VK_KHR_ray_tracing); all BVH and wave-packet DDA traversals are software compute shaders.

const DYN_COMMON = /* wgsl */`
struct DynU {
  info: vec4f,                   // x: nBase, y: nTotal, z: nBreaches (0..8), w: nParts (0..6)
  gridMin: vec4f,                // xyz: gMin, w: pad
  gridInv: vec4f,                // xyz: gInv, w: pad
  gridDim: vec4f,                // xyz: (32,16,24), w: pad
  breaches: array<vec4f, 8>,     // xyz: center, w: radius (>0 active)
  partMove: array<vec4f, 6>,     // xyz: translation delta, w: rotAxis (0=none, 1=X, 2=Y, 3=Z)
  partPivot: array<vec4f, 6>,    // xyz: pivot world pos, w: rotAngle (rad)
};

fn dynRotVec(v: vec3f, axis: i32, ang: f32) -> vec3f {
  if (axis == 0 || abs(ang) < 1e-5) { return v; }
  let c = cos(ang);
  let s = sin(ang);
  if (axis == 1) { return vec3f(v.x, v.y * c - v.z * s, v.y * s + v.z * c); }
  if (axis == 2) { return vec3f(v.x * c + v.z * s, v.y, -v.x * s + v.z * c); }
  return vec3f(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

fn dynTransformPos(p: vec3f, pid: u32, du: DynU) -> vec3f {
  let idx = pid - 1u;
  let mv = du.partMove[idx];
  let pv = du.partPivot[idx];
  let axis = i32(mv.w + 0.5);
  return dynRotVec(p - pv.xyz, axis, pv.w) + pv.xyz + mv.xyz;
}

fn dynTransformDir(d: vec3f, pid: u32, du: DynU) -> vec3f {
  let idx = pid - 1u;
  let mv = du.partMove[idx];
  let pv = du.partPivot[idx];
  let axis = i32(mv.w + 0.5);
  return normalize(dynRotVec(d, axis, pv.w));
}

fn dynTransformClip(c: vec4f, pid: u32, du: DynU) -> vec4f {
  let c2 = dot(c.xyz, c.xyz);
  if (c2 <= 0.25) { return c; }
  let idx = pid - 1u;
  let mv = du.partMove[idx];
  let pv = du.partPivot[idx];
  let axis = i32(mv.w + 0.5);
  let nNew = dynRotVec(c.xyz, axis, pv.w);
  let x0 = c.xyz * (c.w / c2);
  let x0New = dynRotVec(x0 - pv.xyz, axis, pv.w) + pv.xyz + mv.xyz;
  return vec4f(nNew, dot(nNew, x0New));
}

fn isPointBreached(p: vec3f, du: DynU) -> bool {
  let nb = u32(du.info.z + 0.5);
  for (var b = 0u; b < nb; b++) {
    let br = du.breaches[b];
    if (br.w > 0.0) {
      let d = p - br.xyz;
      if (dot(d, d) < br.w * br.w) { return true; }
    }
  }
  return false;
}

fn sphereTouchesBreach(c: vec3f, rad: f32, du: DynU) -> bool {
  let nb = u32(du.info.z + 0.5);
  for (var b = 0u; b < nb; b++) {
    let br = du.breaches[b];
    if (br.w > 0.0) {
      let d = c - br.xyz;
      let rr = br.w + rad;
      if (dot(d, d) < rr * rr) { return true; }
    }
  }
  return false;
}

fn sphereInsideBreach(c: vec3f, rad: f32, du: DynU) -> bool {
  let nb = u32(du.info.z + 0.5);
  for (var b = 0u; b < nb; b++) {
    let br = du.breaches[b];
    if (br.w > rad) {
      let d = c - br.xyz;
      let rr = br.w - rad;
      if (dot(d, d) < rr * rr) { return true; }
    }
  }
  return false;
}
`;

// ============================================================ 1. Wave-Packet Live Dynamic Topology Update (3 storage buffers)
export const SHADER_DYN_PKT_UPDATE = DYN_COMMON + /* wgsl */`
struct Packet {
  p_st: vec4f,
  n_sn: vec4f,
  attr: vec4f,
  col: vec4f,
  clipA: vec4f,
  clipB: vec4f,
  t1_st2: vec4f,
};
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read> basePkts: array<Packet>;
@group(0) @binding(2) var<storage, read> pktPartId: array<u32>;
@group(0) @binding(3) var<storage, read_write> livePkts: array<Packet>;

@compute @workgroup_size(64)
fn csDynUpdatePkts(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(du.info.y + 0.5)) { return; }
  var pk = basePkts[gid];
  let pid = pktPartId[gid];
  if (pid > 0u) {
    pk.p_st = vec4f(dynTransformPos(pk.p_st.xyz, pid, du), pk.p_st.w);
    pk.n_sn = vec4f(dynTransformDir(pk.n_sn.xyz, pid, du), pk.n_sn.w);
    pk.t1_st2 = vec4f(dynTransformDir(pk.t1_st2.xyz, pid, du), pk.t1_st2.w);
    pk.clipA = dynTransformClip(pk.clipA, pid, du);
    pk.clipB = dynTransformClip(pk.clipB, pid, du);
  } else {
    if (isPointBreached(pk.p_st.xyz, du)) {
      pk.p_st = vec4f(1e6, 1e6, 1e6, 0.0);
      pk.n_sn.w = 0.0;
      pk.t1_st2.w = 0.0;
      pk.attr.y = 0.0;
    }
  }
  livePkts[gid] = pk;
}
`;

// ============================================================ 2. GPU 32x16x24 Surfel Grid Live Rebuild (<= 5 storage buffers per entry)
export const SHADER_DYN_SURFEL_COUNT = DYN_COMMON + /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read> baseSurfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> surfelPartId: array<u32>;
@group(0) @binding(3) var<storage, read_write> liveSurfels: array<GiSurfel>;
@group(0) @binding(4) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> surfelCell: array<u32>;

@compute @workgroup_size(64)
fn csDynUpdateSurfels(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(du.info.y + 0.5)) { return; }
  var s = baseSurfels[i];
  let pid = surfelPartId[i];
  var alive = true;
  if (pid > 0u) {
    s.p_r = vec4f(dynTransformPos(s.p_r.xyz, pid, du), s.p_r.w);
    s.n_ds = vec4f(dynTransformDir(s.n_ds.xyz, pid, du), s.n_ds.w);
  } else if (isPointBreached(s.p_r.xyz, du)) {
    alive = false;
    s.p_r = vec4f(1e6, 1e6, 1e6, 0.0);
  }
  liveSurfels[i] = s;
  if (!alive) {
    surfelCell[i] = 0xffffffffu;
    return;
  }
  let gDim = vec3i(du.gridDim.xyz);
  let c = clamp(vec3i(floor((s.p_r.xyz - du.gridMin.xyz) * du.gridInv.xyz)), vec3i(0), gDim - vec3i(1));
  let cid = u32((c.z * gDim.y + c.y) * gDim.x + c.x);
  surfelCell[i] = cid;
  atomicAdd(&cellCounts[cid], 1u);
}
`;

export const SHADER_DYN_SURFEL_SCAN = /* wgsl */`
struct GridScanU { nCells: u32, nBlocks: u32, nSurfels: u32, pad: u32 };
@group(0) @binding(0) var<uniform> su: GridScanU;
@group(0) @binding(1) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> cellCursors: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
var<workgroup> shS: array<u32, 256>;

@compute @workgroup_size(256)
fn csGridScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.nCells;
  let i0 = wid.x * 1024u + tid * 4u;
  let v0 = select(0u, cellCounts[i0],      i0 < N);
  let v1 = select(0u, cellCounts[i0 + 1u], i0 + 1u < N);
  let v2 = select(0u, cellCounts[i0 + 2u], i0 + 2u < N);
  let v3 = select(0u, cellCounts[i0 + 3u], i0 + 3u < N);
  shS[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shS[tid - off]; }
    workgroupBarrier();
    shS[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shS[max(tid, 1u) - 1u], tid > 0u);
  if (i0 < N)      { giCells[i0]      = vec2u(excl,                v0); cellCursors[i0]      = excl; }
  if (i0 + 1u < N) { giCells[i0 + 1u] = vec2u(excl + v0,           v1); cellCursors[i0 + 1u] = excl + v0; }
  if (i0 + 2u < N) { giCells[i0 + 2u] = vec2u(excl + v0 + v1,      v2); cellCursors[i0 + 2u] = excl + v0 + v1; }
  if (i0 + 3u < N) { giCells[i0 + 3u] = vec2u(excl + v0 + v1 + v2, v3); cellCursors[i0 + 3u] = excl + v0 + v1 + v2; }
  if (tid == 255u) { blockSums[wid.x] = shS[255]; }
}

@compute @workgroup_size(256)
fn csGridScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = su.nBlocks;
  let v = select(0u, blockSums[tid], tid < nb);
  shS[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shS[tid - off]; }
    workgroupBarrier();
    shS[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shS[max(tid, 1u) - 1u], tid > 0u);
  if (tid < nb) { blockSums[tid] = excl; }
}

@compute @workgroup_size(256)
fn csGridScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = su.nCells;
  let add = blockSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { giCells[i0].x      += add; cellCursors[i0]      += add; }
  if (i0 + 1u < N) { giCells[i0 + 1u].x += add; cellCursors[i0 + 1u] += add; }
  if (i0 + 2u < N) { giCells[i0 + 2u].x += add; cellCursors[i0 + 2u] += add; }
  if (i0 + 3u < N) { giCells[i0 + 3u].x += add; cellCursors[i0 + 3u] += add; }
}
`;

export const SHADER_DYN_SURFEL_BIN = /* wgsl */`
struct GridScanU { nCells: u32, nBlocks: u32, nSurfels: u32, pad: u32 };
@group(0) @binding(0) var<uniform> su: GridScanU;
@group(0) @binding(1) var<storage, read> surfelCell: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> giCellIdx: array<u32>;

@compute @workgroup_size(64)
fn csDynBinSurfels(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= su.nSurfels) { return; }
  let cid = surfelCell[i];
  if (cid == 0xffffffffu) { return; }
  let dst = atomicAdd(&cellCursors[cid], 1u);
  giCellIdx[dst] = i;
}
`;

// ============================================================ 3. GPU LBVH Rebuild for Dynamic Triangles (262k or ~17k Proxy)
// Step 3a: Transform dynamic shutter/block triangles + carve breaches + compute 24-bit Morton codes (5 storage buffers)
export const SHADER_DYN_TRI_MORTON = DYN_COMMON + /* wgsl */`
struct BvhTri {
  v0_nx: vec4f,
  e1_ny: vec4f,
  e2_nz: vec4f,
  col_fl: vec4f,
};
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read> baseTris: array<BvhTri>;
@group(0) @binding(2) var<storage, read> triPartId: array<u32>;
@group(0) @binding(3) var<storage, read_write> liveTris: array<BvhTri>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;

fn expandBits8(vIn: u32) -> u32 {
  var v = vIn & 255u;
  v = (v | (v << 8u)) & 0x0000f00fu;
  v = (v | (v << 4u)) & 0x000c30c3u;
  v = (v | (v << 2u)) & 0x00249249u;
  return v;
}

@compute @workgroup_size(64)
fn csDynTriMorton(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= u32(du.info.y + 0.5)) { return; }
  var tr = baseTris[gid];
  let pid = triPartId[gid];
  var v0 = tr.v0_nx.xyz;
  var v1 = v0 + tr.e1_ny.xyz;
  var v2 = v0 + tr.e2_nz.xyz;
  var gn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
  var dead = false;

  if (pid > 0u) {
    v0 = dynTransformPos(v0, pid, du);
    v1 = dynTransformPos(v1, pid, du);
    v2 = dynTransformPos(v2, pid, du);
    gn = dynTransformDir(gn, pid, du);
    tr.v0_nx = vec4f(v0, gn.x);
    tr.e1_ny = vec4f(v1 - v0, gn.y);
    tr.e2_nz = vec4f(v2 - v0, gn.z);
    // Mark dynamic triangle flag in bit 1 (value +2.0) so BVH trace does not breach-carve moving shutters/blocks
    tr.col_fl.w = tr.col_fl.w + 2.0;
  } else {
    // Only fully cull static triangle if ALL 3 vertices fall inside a breach sphere; partial overlaps are carved per-hit!
    if (isPointBreached(v0, du) && isPointBreached(v1, du) && isPointBreached(v2, du)) {
      dead = true;
      tr.v0_nx = vec4f(1e6, 1e6, 1e6, 0.0);
      tr.e1_ny = vec4f(0.0);
      tr.e2_nz = vec4f(0.0);
    }
  }

  liveTris[gid] = tr;
  valsOut[gid] = gid;
  if (dead) {
    keysOut[gid] = 0x00ffffffu;
    return;
  }
  let cen = (v0 + v1 + v2) * (1.0 / 3.0);
  let gSpan = du.gridDim.xyz / du.gridInv.xyz;
  let uvw = clamp((cen - du.gridMin.xyz) / max(gSpan, vec3f(1e-4)), vec3f(0.0), vec3f(0.9999));
  let ix = u32(uvw.x * 255.0);
  let iy = u32(uvw.y * 255.0);
  let iz = u32(uvw.z * 255.0);
  keysOut[gid] = expandBits8(ix) | (expandBits8(iy) << 1u) | (expandBits8(iz) << 2u);
}
`;

// Step 3b: 2-bit (4-bin) GPU vec4u Radix Sort (12 passes = 24-bit Morton keys, <= 5 storage buffers)
export const SHADER_GPU_RADIX_HIST = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockCounts: array<u32>;
var<workgroup> sh4: array<vec4u, 256>;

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
    blockCounts[wid.x]          = tot.x;
    blockCounts[nb + wid.x]     = tot.y;
    blockCounts[2u * nb + wid.x] = tot.z;
    blockCounts[3u * nb + wid.x] = tot.w;
  }
}
`;

export const SHADER_GPU_RADIX_SCAN = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> histIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> histOff: array<u32>;
@group(0) @binding(3) var<storage, read_write> topSums: array<u32>;
var<workgroup> shR: array<u32, 256>;

@compute @workgroup_size(256)
fn csRadixScanBlock(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = ru.nHist;
  let i0 = wid.x * 1024u + tid * 4u;
  let v0 = select(0u, histIn[i0],      i0 < N);
  let v1 = select(0u, histIn[i0 + 1u], i0 + 1u < N);
  let v2 = select(0u, histIn[i0 + 2u], i0 + 2u < N);
  let v3 = select(0u, histIn[i0 + 3u], i0 + 3u < N);
  shR[tid] = v0 + v1 + v2 + v3;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shR[tid - off]; }
    workgroupBarrier();
    shR[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shR[max(tid, 1u) - 1u], tid > 0u);
  if (i0 < N)      { histOff[i0]      = excl; }
  if (i0 + 1u < N) { histOff[i0 + 1u] = excl + v0; }
  if (i0 + 2u < N) { histOff[i0 + 2u] = excl + v0 + v1; }
  if (i0 + 3u < N) { histOff[i0 + 3u] = excl + v0 + v1 + v2; }
  if (tid == 255u) { topSums[wid.x] = shR[255]; }
}

@compute @workgroup_size(256)
fn csRadixScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nScanBlocks = (ru.nHist + 1023u) / 1024u;
  let v = select(0u, topSums[tid], tid < nScanBlocks);
  shR[tid] = v;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shR[tid - off]; }
    workgroupBarrier();
    shR[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shR[max(tid, 1u) - 1u], tid > 0u);
  if (tid < nScanBlocks) { topSums[tid] = excl; }
}

@compute @workgroup_size(256)
fn csRadixScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let N = ru.nHist;
  let add = topSums[wid.x];
  let i0 = wid.x * 1024u + tid * 4u;
  if (i0 < N)      { histOff[i0]      += add; }
  if (i0 + 1u < N) { histOff[i0 + 1u] += add; }
  if (i0 + 2u < N) { histOff[i0 + 2u] += add; }
  if (i0 + 3u < N) { histOff[i0 + 3u] += add; }
}
`;

export const SHADER_GPU_RADIX_SCATTER = /* wgsl */`
struct RadixU { n: u32, shift: u32, nBlocks: u32, nHist: u32 };
@group(0) @binding(0) var<uniform> ru: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read> histOff: array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;
var<workgroup> sh4: array<vec4u, 256>;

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
    let excl = select(vec4u(0u), sh4[max(t, 1u) - 1u], t > 0u);
    let rank = select(select(excl.z, excl.w, d == 3u), select(excl.x, excl.y, d == 1u), d < 2u);
    let dst = histOff[d * ru.nBlocks + wid.x] + rank;
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
`;

// Step 3c: Permute triangles into Morton-sorted leaf order + build leaves + 4-level bottom-up treelet AABBs (<= 3 storage buffers)
export const SHADER_GPU_LBVH_PERMUTE = /* wgsl */`
struct LbvhU { nTris: u32, nLeaves: u32, botLevel: u32, pad: u32 };
struct BvhTri { v0_nx: vec4f, e1_ny: vec4f, e2_nz: vec4f, col_fl: vec4f };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> trisIn: array<BvhTri>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;
@group(0) @binding(3) var<storage, read_write> trisOut: array<BvhTri>;

@compute @workgroup_size(64)
fn csLbvhPermute(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= lu.nTris) { return; }
  trisOut[i] = trisIn[sortedVals[i]];
}
`;

export const SHADER_GPU_LBVH_LEAVES = /* wgsl */`
struct LbvhU { nTris: u32, nLeaves: u32, botLevel: u32, pad: u32 };
struct BvhNode { bmin: vec3f, leftOrFirst: u32, bmax: vec3f, count: u32 };
struct BvhTri { v0_nx: vec4f, e1_ny: vec4f, e2_nz: vec4f, col_fl: vec4f };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(2) var<storage, read_write> bvhNodes: array<BvhNode>;

@compute @workgroup_size(64)
fn csLbvhLeaves(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let P = lu.nLeaves;
  if (i >= P) { return; }
  let q = lu.nTris / P;
  let rem = lu.nTris - q * P;
  let first = i * q + min(i, rem);
  let cnt = q + select(0u, 1u, i < rem);

  var bmin = vec3f(1e9);
  var bmax = vec3f(-1e9);
  let end = first + cnt;
  for (var k = first; k < end; k++) {
    let tr = bvhTris[k];
    let v0 = tr.v0_nx.xyz;
    if (abs(v0.x) > 1e5) { continue; }
    let v1 = v0 + tr.e1_ny.xyz;
    let v2 = v0 + tr.e2_nz.xyz;
    bmin = min(bmin, min(v0, min(v1, v2)));
    bmax = max(bmax, max(v0, max(v1, v2)));
  }
  let nid = (P - 1u) + i;
  // Never store count=0 on a leaf (0 signals internal node); degenerate AABB [1e9,-1e9] rejects slabHit immediately.
  bvhNodes[nid] = BvhNode(bmin, first, bmax, max(cnt, 1u));
}
`;

export const SHADER_GPU_LBVH_UP4 = /* wgsl */`
struct LbvhU { nTris: u32, nLeaves: u32, botLevel: u32, pad: u32 };
struct BvhNode { bmin: vec3f, leftOrFirst: u32, bmax: vec3f, count: u32 };
@group(0) @binding(0) var<uniform> lu: LbvhU;
@group(0) @binding(1) var<storage, read_write> bvhNodes: array<BvhNode>;
var<workgroup> shMin: array<vec3f, 16>;
var<workgroup> shMax: array<vec3f, 16>;

@compute @workgroup_size(16)
fn csLbvhUp4(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let bL = lu.botLevel;
  let base0 = ((1u << bL) - 1u) + wid.x * 16u;
  let nd = bvhNodes[base0 + t];
  shMin[t] = nd.bmin;
  shMax[t] = nd.bmax;
  workgroupBarrier();

  // Level bL - 1 (8 nodes)
  if (t < 8u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    bvhNodes[b1 + t] = BvhNode(lo, base0 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  // Level bL - 2 (4 nodes)
  if (t < 4u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b1 = ((1u << (bL - 1u)) - 1u) + wid.x * 8u;
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    bvhNodes[b2 + t] = BvhNode(lo, b1 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  // Level bL - 3 (2 nodes)
  if (t < 2u) {
    let lo = min(shMin[t * 2u], shMin[t * 2u + 1u]);
    let hi = max(shMax[t * 2u], shMax[t * 2u + 1u]);
    let b2 = ((1u << (bL - 2u)) - 1u) + wid.x * 4u;
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    bvhNodes[b3 + t] = BvhNode(lo, b2 + t * 2u, hi, 0u);
    shMin[t] = lo; shMax[t] = hi;
  }
  workgroupBarrier();

  // Level bL - 4 (1 node)
  if (t == 0u) {
    let lo = min(shMin[0], shMin[1]);
    let hi = max(shMax[0], shMax[1]);
    let b3 = ((1u << (bL - 3u)) - 1u) + wid.x * 2u;
    let b4 = ((1u << (bL - 4u)) - 1u) + wid.x;
    bvhNodes[b4] = BvhNode(lo, b3, hi, 0u);
  }
}
`;

// ============================================================ 4. Dynamic Breach-Aware BVH GI Bounce (6 storage buffers)
export const SHADER_DYN_GI_BVH = DYN_COMMON + /* wgsl */`
struct BvhNode { bmin: vec3f, leftOrFirst: u32, bmax: vec3f, count: u32 };
struct BvhTri { v0_nx: vec4f, e1_ny: vec4f, e2_nz: vec4f, col_fl: vec4f };
struct BvhHit { t: f32, triIdx: i32, back: u32 };
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct GiU {
  info: vec4f, cfg: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};

@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(7) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giIrradOut: array<vec4f>;
@group(1) @binding(0) var<uniform> du: DynU;

fn slabHitD(bmin: vec3f, bmax: vec3f, ro: vec3f, invD: vec3f, tMax: f32) -> f32 {
  if (bmin.x > bmax.x) { return 1e30; }
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tNear = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tFar  = min(min(thi.x, thi.y), min(thi.z, tMax));
  return select(1e30, tNear, tNear <= tFar);
}

fn traceTriBvhDyn(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32) -> BvhHit {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  var bestT = tMax;
  var bestIdx = -1i;
  var bestBack = 0u;
  var stk: array<u32, 36>;
  var sp = 0u;
  if (slabHitD(bvhNodes[0].bmin, bvhNodes[0].bmax, ro, invD, bestT) < bestT) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = bvhNodes[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = bvhTris[k];
        let v0 = tr.v0_nx.xyz;
        let e1 = tr.e1_ny.xyz;
        let e2 = tr.e2_nz.xyz;
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > tMin && t < bestT) {
          let isDyn = tr.col_fl.w >= 1.5;
          if (!isDyn && isPointBreached(ro + rd * t, du)) { continue; }
          bestT = t;
          bestIdx = i32(k);
          let gn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
          let ds = (u32(tr.col_fl.w + 0.5) & 1u) != 0u;
          bestBack = select(0u, 1u, dot(rd, gn) > 0.0 && !ds);
        }
      }
    } else {
      let lc = nd.leftOrFirst;
      let rc = lc + 1u;
      let tL = slabHitD(bvhNodes[lc].bmin, bvhNodes[lc].bmax, ro, invD, bestT);
      let tR = slabHitD(bvhNodes[rc].bmin, bvhNodes[rc].bmax, ro, invD, bestT);
      let hitL = tL < bestT;
      let hitR = tR < bestT;
      if (hitL && hitR) {
        if (tL < tR) {
          if (sp < 35u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; }
        } else {
          if (sp < 35u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; }
        }
      } else if (hitL && sp < 36u) { stk[sp] = lc; sp += 1u; }
      else if (hitR && sp < 36u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return BvhHit(bestT, bestIdx, bestBack);
}

fn dynHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn dynSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  return mix(vec3f(0.56, 0.68, 0.86), vec3f(0.18, 0.42, 0.85), pow(max(y, 0.0), 0.55));
}

fn dynSunSh(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.06) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn dynLanAt(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn dynSampleProbe(p: vec3f, n: vec3f) -> vec3f {
  let gDim = vec3i(gu.gridDim.xyz);
  let uvw = clamp((p - gu.gridMin.xyz) * gu.gridInv.xyz - vec3f(0.5), vec3f(0.0), vec3f(gDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), gDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, n.x >= 0.0);
  let fy = select(3u, 2u, n.y >= 0.0);
  let fz = select(5u, 4u, n.z >= 0.0);
  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let cz = select(c0.z, c1.z, dz == 1);
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, dy == 1);
      let cy = select(c0.y, c1.y, dy == 1);
      let row = (cz * gDim.y + cy) * gDim.x;
      for (var dx = 0; dx < 2; dx++) {
        let w = wy * select(1.0 - f.x, f.x, dx == 1);
        let cx = select(c0.x, c1.x, dx == 1);
        let base = u32(row + cx) * 6u;
        let px = probeGrid[base + fx];
        let py = probeGrid[base + fy];
        let pz = probeGrid[base + fz];
        let valid = max(max(px.w, py.w), pz.w);
        if (valid > 0.5) {
          acc += w * (px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z);
          wSum += w;
        }
      }
    }
  }
  return acc / max(wSum, 1e-5);
}

var<workgroup> shDynBvh: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBounceBvhDyn(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  // Never early-return on a storage load before workgroupBarrier() (WGSL uniformity rule); branch around trace instead.
  let alive = s.p_r.w > 0.0;
  var contrib = vec3f(0.0);
  if (alive) {
    let kp = s.p_r.xyz;
    let kn = s.n_ds.xyz;
    let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(kn.x) > 0.9);
    let ex = normalize(cross(kn, upRef));
    let ey = cross(kn, ex);

    let frame = u32(gu.info.w);
    let h0 = dynHash(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = dynHash(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let sinT = sqrt(u1);
    let cosT = sqrt(max(1.0 - u1, 0.0));
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);

    let hit = traceTriBvhDyn(kp + kn * 0.06, dir, 0.03, 22.0);
    if (hit.triIdx < 0) {
      contrib = dynSky(dir) * gu.cfg.x;
    } else if (hit.back == 0u) {
      let tr = bvhTris[u32(hit.triIdx)];
      let hp = kp + kn * 0.06 + dir * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, dir) > 0.0) { hn = -hn; }
      let alb = tr.col_fl.rgb;
      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * dynSunSh(hp, hn);
      var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
      dirIrr += dynLanAt(hp, hn, gu.lan0Pos, gu.lan0Col);
      dirIrr += dynLanAt(hp, hn, gu.lan1Pos, gu.lan1Col);
      dirIrr += dynLanAt(hp, hn, gu.lan2Pos, gu.lan2Col);
      var prevInd = vec3f(0.0);
      if (gu.cfg.y > 0.5) { prevInd = dynSampleProbe(hp, hn); }
      let bounceAlb = min(alb * 1.42, vec3f(0.94));
      contrib = alb * dirIrr + bounceAlb * prevInd;
    }
  }

  shDynBvh[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shDynBvh[r] += shDynBvh[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shDynBvh[r] += shDynBvh[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shDynBvh[r] += shDynBvh[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shDynBvh[r] += shDynBvh[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    if (!alive) {
      giIrradOut[i] = vec4f(0.0);
    } else {
      let sampleIrrad = (shDynBvh[0] + shDynBvh[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i].rgb;
      giIrradOut[i] = vec4f(mix(prev, sampleIrrad, gu.cfg.z), 1.0);
    }
  }
}
`;

// ============================================================ 5. Dynamic Triangle Sun Shadow, DP Lantern Shadow, & Primary Shaders
const DYN_TRI_HEAD = DYN_COMMON + /* wgsl */`
struct TriParityU {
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
  misc: vec4f,
  gridMin: vec4f,
  gridInv: vec4f,
  gridDim: vec4f,
};
struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f, // z: texLayer (<0 untextured), w: flags (bits 0..1) + 16*partId (0=static, 1..6=dyn)
};
fn dynPartColor(pid: u32) -> vec3f {
  if (pid <= 3u) { return vec3f(0.62, 0.36, 0.16); } // Warm cedar courtyard skylight shutters
  if (pid == 4u) { return vec3f(0.85, 0.12, 0.10); } // Vivid crimson archway bounce gate
  if (pid == 5u) { return vec3f(0.12, 0.72, 0.24); } // Vivid emerald archway bounce gate
  return vec3f(0.84, 0.42, 0.22);                    // Warm terracotta moving courtyard pillar
}
fn acesDyn(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}
`;

// Fast vertex-only sun shadow pass (no fragment stage -> full hardware depth-only raster speed):
// - Small breached static tris (rad <= 0.20m) are culled cleanly per-triangle via centroid test
// - Large static tris (rad > 0.20m) straddling a breach sphere are deferred to SHADER_DYN_TRI_SUN_SH (~0.6% of mesh)
export const SHADER_DYN_TRI_SUN_SH_FAST = DYN_TRI_HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<storage, read> triBound: array<vec4f>;
@group(1) @binding(0) var<uniform> du: DynU;

@vertex fn vsDynTriShFast(@builtin(vertex_index) vid: u32, in: TriIn) -> @builtin(position) vec4f {
  let fl = u32(in.uv_tex_fl.w + 0.5);
  let pid = fl >> 4u;
  var wp = in.p;
  if (pid > 0u) {
    wp = dynTransformPos(wp, pid, du);
  } else {
    let tb = triBound[vid / 3u];
    if (tb.w > 0.20) {
      if (sphereTouchesBreach(tb.xyz, tb.w, du)) { return vec4f(2.0, 2.0, 2.0, 1.0); }
    } else if (isPointBreached(tb.xyz, du)) {
      return vec4f(2.0, 2.0, 2.0, 1.0);
    }
  }
  let rel = wp - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, sz, 1.0);
}
`;

// Exact per-fragment breach clipping ONLY for large static triangles (rad > 0.20m) straddling a breach sphere
export const SHADER_DYN_TRI_SUN_SH = DYN_TRI_HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<storage, read> triBound: array<vec4f>;
@group(1) @binding(0) var<uniform> du: DynU;
struct ShOut { @builtin(position) pos: vec4f, @location(0) wp: vec3f };

@vertex fn vsDynTriSh(@builtin(vertex_index) vid: u32, in: TriIn) -> ShOut {
  var o: ShOut;
  let tb = triBound[vid / 3u];
  if (!sphereTouchesBreach(tb.xyz, tb.w, du) || sphereInsideBreach(tb.xyz, tb.w, du)) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    o.wp = vec3f(0.0);
    return o;
  }
  let wp = in.p;
  let rel = wp - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  o.pos = vec4f(sx, sy, sz, 1.0);
  o.wp = wp;
  return o;
}
@fragment fn fsDynTriSh(in: ShOut) {
  if (isPointBreached(in.wp, du)) { discard; }
}
`;

export const SHADER_DYN_TRI_DP_SH = DYN_COMMON + /* wgsl */`
struct DpU { lPos_hemi: vec4f, range_pad: vec4f };
@group(0) @binding(0) var<uniform> dpu: DpU;
@group(1) @binding(0) var<uniform> du: DynU;
struct TriIn { @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv_tex_fl: vec4f };
struct DpOut { @builtin(position) pos: vec4f, @location(0) vz: f32, @location(1) wp: vec3f, @location(2) @interpolate(flat) pid: u32 };

@vertex fn vsDynDpSh(in: TriIn) -> DpOut {
  var o: DpOut;
  let fl = u32(in.uv_tex_fl.w + 0.5);
  let pid = fl >> 4u;
  var wp = in.p;
  if (pid > 0u) { wp = dynTransformPos(wp, pid, du); }
  let v = wp - dpu.lPos_hemi.xyz;
  let dist = length(v);
  var dir = v / max(dist, 1e-5);
  dir.z *= dpu.lPos_hemi.w;
  o.vz = dir.z;
  o.wp = wp; o.pid = pid;
  let denom = max(dir.z + 1.0, 0.05);
  o.pos = vec4f(dir.x / denom, dir.y / denom, clamp(dist / dpu.range_pad.x, 0.0, 1.0), 1.0);
  return o;
}
@fragment fn fsDynDpSh(in: DpOut) {
  if (in.vz < -0.04) { discard; }
  if (in.pid == 0u && isPointBreached(in.wp, du)) { discard; }
}
`;

const DYN_PROBE_FN = /* wgsl */`
fn sampleProbeDyn(p: vec3f, n: vec3f, gMin: vec3f, gInv: vec3f, gDim: vec3i, probes: ptr<storage, array<vec4f>, read>) -> vec3f {
  let uvw = clamp((p - gMin) * gInv - vec3f(0.5), vec3f(0.0), vec3f(gDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), gDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, n.x >= 0.0);
  let fy = select(3u, 2u, n.y >= 0.0);
  let fz = select(5u, 4u, n.z >= 0.0);
  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let cz = select(c0.z, c1.z, dz == 1);
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, dy == 1);
      let cy = select(c0.y, c1.y, dy == 1);
      let row = (cz * gDim.y + cy) * gDim.x;
      for (var dx = 0; dx < 2; dx++) {
        let w = wy * select(1.0 - f.x, f.x, dx == 1);
        let cx = select(c0.x, c1.x, dx == 1);
        let base = u32(row + cx) * 6u;
        let px = (*probes)[base + fx];
        let py = (*probes)[base + fy];
        let pz = (*probes)[base + fz];
        let valid = max(max(px.w, py.w), pz.w);
        if (valid > 0.5) {
          acc += w * (px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z);
          wSum += w;
        }
      }
    }
  }
  return acc / max(wSum, 1e-5);
}
`;

export const SHADER_DYN_TRI_DP_GI = DYN_TRI_HEAD + DYN_PROBE_FN + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(6) var<storage, read> probeGrid: array<vec4f>;
@group(1) @binding(0) var<uniform> du: DynU;

struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex_fl: vec4f,
  @location(3) @interpolate(flat) pid: u32,
};

@vertex fn vsDynTri(in: TriIn) -> TriOut {
  var o: TriOut;
  let fl = u32(in.uv_tex_fl.w + 0.5);
  let pid = fl >> 4u;
  var wp = in.p;
  var wn = in.n;
  if (pid > 0u) {
    wp = dynTransformPos(wp, pid, du);
    wn = dynTransformDir(wn, pid, du);
  }
  o.pos = tu.vp * vec4f(wp, 1.0);
  o.wp = wp; o.wn = wn; o.uv_tex_fl = in.uv_tex_fl; o.pid = pid;
  return o;
}

fn sunShDyn(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn dpVisDyn(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
  let v = (p + n * 0.06) - lPos;
  let dist = length(v);
  let rMax = tu.gridInv.w;
  if (dist < 0.15 || dist >= rMax) { return 1.0; }
  let dir = v / dist;
  let front = dir.z >= 0.0;
  let hemiZ = select(-dir.z, dir.z, front);
  let layer = lIdx * 2 + select(1, 0, front);
  let denom = hemiZ + 1.0;
  let uv = vec2f((dir.x / denom) * 0.5 + 0.5, 0.5 - (dir.y / denom) * 0.5);
  let vis = textureSampleCompareLevel(dpShadowTex, shadowSmp, uv, layer, clamp((dist - 0.12) / rMax, 0.0, 1.0));
  return mix(0.12, 1.0, vis);
}

fn evalLanDynDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * dpVisDyn(p, n, lPos.xyz, lIdx) / (0.65 + d2 * lCol.w));
}

@fragment fn fsDynTriDpGi(in: TriOut) -> @location(0) vec4f {
  // Sample texture unconditionally before any non-uniform discard (WGSL uniformity requirement)
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (in.pid == 0u && isPointBreached(in.wp, du)) { discard; }
  var baseCol = vec3f(0.75);
  if (in.pid > 0u) {
    baseCol = dynPartColor(in.pid);
  } else if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShDyn(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeDyn(in.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGrid) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDynDp(in.wp, n, tu.lan0Pos, tu.lan0Col, 0);
  lit += baseCol * evalLanDynDp(in.wp, n, tu.lan1Pos, tu.lan1Col, 1);
  lit += baseCol * evalLanDynDp(in.wp, n, tu.lan2Pos, tu.lan2Col, 2);
  let mapped = pow(acesDyn(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

export const SHADER_DYN_TRI_HYBRID_GI = DYN_TRI_HEAD + DYN_PROBE_FN + /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(6) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(7) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> giCellIdx: array<u32>;
@group(1) @binding(0) var<uniform> du: DynU;

struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex_fl: vec4f,
  @location(3) @interpolate(flat) pid: u32,
};

@vertex fn vsDynTriH(in: TriIn) -> TriOut {
  var o: TriOut;
  let fl = u32(in.uv_tex_fl.w + 0.5);
  let pid = fl >> 4u;
  var wp = in.p;
  var wn = in.n;
  if (pid > 0u) {
    wp = dynTransformPos(wp, pid, du);
    wn = dynTransformDir(wn, pid, du);
  }
  o.pos = tu.vp * vec4f(wp, 1.0);
  o.wp = wp; o.wn = wn; o.uv_tex_fl = in.uv_tex_fl; o.pid = pid;
  return o;
}

fn sunShDynH(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn ddaVisDyn(p: vec3f, n: vec3f, lPos: vec3f) -> f32 {
  let toL = lPos - p;
  let dist = length(toL);
  if (dist < 0.25) { return 1.0; }
  let rd = toL / dist;
  let ro = p + n * 0.22;
  let tMax = max(dist - 0.35, 0.05);
  let gMin = tu.gridMin.xyz; let gInv = tu.gridInv.xyz; let gDim = vec3i(tu.gridDim.xyz);
  let gMax = gMin + vec3f(gDim) / gInv;
  let invD = vec3f(select(1.0/rd.x, 1e9, abs(rd.x)<1e-6), select(1.0/rd.y, 1e9, abs(rd.y)<1e-6), select(1.0/rd.z, 1e9, abs(rd.z)<1e-6));
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tEnter = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.0));
  let tExit  = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), tMax));
  if (tEnter >= tExit) { return 1.0; }
  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);
  let discR2 = tu.gridMin.w * 0.72;
  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gDim.y + cell.y) * gDim.x + cell.x);
    let cRange = giCells[cid];
    let cEnd = cRange.x + cRange.y;
    for (var q = cRange.x; q < cEnd; q++) {
      let s = surfels[giCellIdx[q]];
      let dn = dot(rd, s.n_ds.xyz);
      if (abs(dn) < 0.04) { continue; }
      let t = dot(s.p_r.xyz - ro, s.n_ds.xyz) / dn;
      if (t <= 0.06 || t >= tExit) { continue; }
      let dv = ro + rd * t - s.p_r.xyz;
      let r2 = max(discR2, s.p_r.w * s.p_r.w * 0.72);
      if (dot(dv, dv) <= r2) { return 0.12; }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
    else { cell.z += gStep.z; tNext.z += tDelta.z; }
    if (any(cell < vec3i(0)) || any(cell >= gDim)) { break; }
  }
  return 1.0;
}

fn evalLanDynDda(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * ddaVisDyn(p, n, lPos.xyz) / (0.65 + d2 * lCol.w));
}

@fragment fn fsDynTriHybrid(in: TriOut) -> @location(0) vec4f {
  // Sample texture unconditionally before any non-uniform discard (WGSL uniformity requirement)
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (in.pid == 0u && isPointBreached(in.wp, du)) { discard; }
  var baseCol = vec3f(0.75);
  if (in.pid > 0u) {
    baseCol = dynPartColor(in.pid);
  } else if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShDynH(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeDyn(in.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGrid) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDynDda(in.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * evalLanDynDda(in.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * evalLanDynDda(in.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesDyn(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// ============================================================ 6. Breach-Aware Wave-Packet Surfel GI (zeroes dead surfels, uniform-safe)
const DYN_SURFEL_GI_HELPERS = /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct GiU {
  info: vec4f, cfg: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};

fn dynSurfHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn dynSurfSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  return mix(vec3f(0.56, 0.68, 0.86), vec3f(0.18, 0.42, 0.85), pow(max(y, 0.0), 0.55));
}

fn traceWaveGridDyn(
  ro: vec3f, rd: vec3f, tMax: f32, skipIdx: i32,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32,
  cells: ptr<storage, array<vec2u>, read>,
  cIdx: ptr<storage, array<u32>, read>,
  surfels: ptr<storage, array<GiSurfel>, read>
) -> i32 {
  let gMax = gMin + vec3f(gDim) / gInv;
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return -1i; }

  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);

  var bestT = tExit;
  var bestHit = -1i;
  var bestBack = false;
  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gDim.y + cell.y) * gDim.x + cell.x);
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
        bestBack = (dn > 0.0) && (s.n_ds.w < 0.5);
      }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestHit >= 0 && bestT <= tStep + 0.15) {
      return select(bestHit, -2i, bestBack);
    }
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
    else { cell.z += gStep.z; tNext.z += tDelta.z; }
    if (any(cell < vec3i(0)) || any(cell >= gDim)) { break; }
  }
  if (bestHit >= 0) { return select(bestHit, -2i, bestBack); }
  return -1i;
}

fn dynLanVisSurf(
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
  let hit = traceWaveGridDyn(p + n * 0.22, rd, max(dist - 0.35, 0.05), -1i, gMin, gInv, gDim, discR2 * 0.72, cells, cIdx, surfels);
  return select(0.12, 1.0, hit == -1i);
}
`;

export const SHADER_DYN_GI_DIRECT = DYN_SURFEL_GI_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read_write> giDirect: array<vec4f>;

fn dynSunShSurf(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.08) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn evalLanSurfDyn(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = dynLanVisSurf(p, n, lPos.xyz, gMin, gInv, gDim, discR2, &giCells, &giCellIdx, &surfels);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@compute @workgroup_size(64)
fn csDynGiDirect(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  if (s.p_r.w <= 0.0) {
    giDirect[i] = vec4f(0.0);
    return;
  }
  let p = s.p_r.xyz;
  let n = s.n_ds.xyz;
  let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
  let discR2 = gu.info.z;
  var ndlSun = dot(n, gu.sunDir_int.xyz);
  if (s.n_ds.w > 0.5) { ndlSun = abs(ndlSun); }
  let sunLit = max(ndlSun, 0.0) * dynSunShSurf(p, select(n, -n, dot(n, gu.sunDir_int.xyz) < 0.0));
  var irrad = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
  irrad += evalLanSurfDyn(p, n, gu.lan0Pos, gu.lan0Col, gMin, gInv, gDim, discR2);
  irrad += evalLanSurfDyn(p, n, gu.lan1Pos, gu.lan1Col, gMin, gInv, gDim, discR2);
  irrad += evalLanSurfDyn(p, n, gu.lan2Pos, gu.lan2Col, gMin, gInv, gDim, discR2);
  giDirect[i] = vec4f(s.alb_p.rgb * irrad, 1.0);
}
`;

export const SHADER_DYN_GI_BOUNCE = DYN_SURFEL_GI_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giDirect: array<vec4f>;
@group(0) @binding(5) var<storage, read> giRadIn: array<vec4f>;
@group(0) @binding(6) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giRadOut: array<vec4f>;
var<workgroup> shDynSurf: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csDynGiBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  // Uniform-safe dead-surfel guard (no early return on storage read before workgroupBarrier)
  let alive = s.p_r.w > 0.0;
  var contrib = vec3f(0.0);
  if (alive) {
    let kp = s.p_r.xyz;
    let kn = s.n_ds.xyz;
    let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(kn.x) > 0.9);
    let ex = normalize(cross(kn, upRef));
    let ey = cross(kn, ex);
    let frame = u32(gu.info.w);
    let h0 = dynSurfHash(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = dynSurfHash(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let sinT = sqrt(u1);
    let cosT = sqrt(max(1.0 - u1, 0.0));
    let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);
    let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
    let hit = traceWaveGridDyn(kp + kn * 0.22, dir, 22.0, i32(i), gMin, gInv, gDim, gu.info.z, &giCells, &giCellIdx, &surfels);
    if (hit == -1i) {
      contrib = dynSurfSky(dir) * gu.cfg.x;
    } else if (hit >= 0) {
      contrib = select(giDirect[u32(hit)].rgb, giRadIn[u32(hit)].rgb, gu.cfg.y > 0.5);
    }
  }
  shDynSurf[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shDynSurf[r] += shDynSurf[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shDynSurf[r] += shDynSurf[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shDynSurf[r] += shDynSurf[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shDynSurf[r] += shDynSurf[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    if (!alive) {
      giIrradOut[i] = vec4f(0.0);
      giRadOut[i] = vec4f(0.0);
    } else {
      let sampleIrrad = (shDynSurf[0] + shDynSurf[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i].rgb;
      let irrad = mix(prev, sampleIrrad, gu.cfg.z);
      giIrradOut[i] = vec4f(irrad, 1.0);
      let bounceAlb = min(s.alb_p.rgb * 1.42, vec3f(0.94));
      giRadOut[i] = vec4f(giDirect[i].rgb + bounceAlb * irrad, 1.0);
    }
  }
}
`;
