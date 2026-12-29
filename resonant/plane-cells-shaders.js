// Shaders for plane-cells.html. The light, probe and tree code is taken from sponza-gi-v2-shaders.js by
// slicing its strings, so both sides of every comparison run the same lines; only the voxel hit differs.
import { SHADER_V2_BOUNCE, SHADER_V2_RELIGHT_SURFELS, SHADER_V2_GI_BVH_DP, SHADER_V2_GI_PT_REF } from './sponza-gi-v2-shaders.js';

const COMMON = SHADER_V2_BOUNCE.split('@group(0)')[0];
const COMMON_BVH = SHADER_V2_GI_BVH_DP.split('@group(0)')[0];
const LIGHTS = SHADER_V2_RELIGHT_SURFELS.slice(SHADER_V2_RELIGHT_SURFELS.indexOf('fn v2SunSh'), SHADER_V2_RELIGHT_SURFELS.indexOf('@compute'));
if (!COMMON.includes('sampleHemi') || !COMMON_BVH.includes('traceTriBvh') || !LIGHTS.includes('v2LanternDp')) throw new Error('shader slices not found');

// name -> [WGSL declaration, layout entry]
const S = t => ({ buffer: { type: t } });
export const RES = {
  gu: ['var<uniform> gu: GiU;', S('uniform')],
  surfels: ['var<storage, read> surfels: array<GiSurfel>;', S('read-only-storage')],
  nodes: ['var<storage, read> bvhNodes: array<BvhNode>;', S('read-only-storage')],
  tris: ['var<storage, read> bvhTris: array<BvhTri>;', S('read-only-storage')],
  uvs: ['var<storage, read> bvhTriUvs: array<BvhTriUv>;', S('read-only-storage')],
  coarse: ['var<storage, read> coarseMask: array<vec2u>;', S('read-only-storage')],
  fine: ['var<storage, read> fineRange: array<u32>;', S('read-only-storage')],
  geom: ['var<storage, read> vSurfGeom: array<VSurfGeom>;', S('read-only-storage')],
  cut: ['var<storage, read> cellCut: array<CellCut>;', S('read-only-storage')],
  pack: ['var<storage, read> cellPack: array<vec2u>;', S('read-only-storage')],
  rad: ['var<storage, read> vSurfRad: array<vec2u>;', S('read-only-storage')],
  probe: ['var<storage, read> probeGridV2: array<vec2u>;', S('read-only-storage')],
  prev: ['var<storage, read> giIrradPrev: array<vec4f>;', S('read-only-storage')],
  out: ['var<storage, read_write> giIrradOut: array<vec4f>;', S('storage')],
  stat: ['var<storage, read_write> stat: array<atomic<u32>>;', S('storage')],
  shadowTex: ['var shadowTex: texture_depth_2d;', { texture: { sampleType: 'depth' } }],
  shadowSmp: ['var shadowSmp: sampler_comparison;', { sampler: { type: 'comparison' } }],
  dpTex: ['var dpShadowTex: texture_depth_2d_array;', { texture: { sampleType: 'depth', viewDimension: '2d-array' } }],
  atlas: ['var atlasTex: texture_2d_array<f32>;', { texture: { sampleType: 'float', viewDimension: '2d-array' } }],
  atlasSmp: ['var atlasSmp: sampler;', { sampler: { type: 'filtering' } }],
  cam: ['var<uniform> cam: array<vec4f, 5>;', S('uniform')],
  img: ['var img: texture_storage_2d<rgba8unorm, write>;', { storageTexture: { access: 'write-only', format: 'rgba8unorm' } }],
};
const decl = names => names.map((n, i) => `@group(0) @binding(${i}) ${RES[n][0]}`).join('\n') + '\n';

const CUT = `struct CellCut { h: array<vec4f, 3>, mask: u32, a: u32, b: u32, c: u32 };\n`;

// The original two-level walk with the grid size and the element test filled in.
function gridTrace(dims, kind) {
  const src = SHADER_V2_BOUNCE, a = src.indexOf('fn traceHierSurfelV2'), b = src.indexOf('var<workgroup> shSumV2');
  let t = src.slice(a, b);
  const rep = (x, y, count = 1) => { if (t.split(x).length !== count + 1) throw new Error('trace text changed: ' + x); t = t.split(x).join(y); };
  const [X, Y, Z] = dims, C = dims.map(d => d >> 2);
  rep('fn traceHierSurfelV2(kp: vec3f, kn: vec3f, rd: vec3f, tMax: f32) -> vec3f {', 'fn traceGrid(kp: vec3f, kn: vec3f, rd: vec3f, tMax: f32) -> GHit {');
  rep('vec3i(128, 64, 96)', `vec3i(${X}, ${Y}, ${Z})`); rep('vec3i(32, 16, 24)', `vec3i(${C})`);
  rep('cs < 72', `cs < ${C[0] + C[1] + C[2]}`); rep('(cCell.z * 16 + cCell.y) * 32 + cCell.x', `(cCell.z * ${C[1]} + cCell.y) * ${C[0]} + cCell.x`);
  rep('(fCell.z * 64 + fCell.y) * 128 + fCell.x', `(fCell.z * ${Y} + fCell.y) * ${X} + fCell.x`);
  rep('let ro = kp + kn * 0.04;', 'let ro = kp + kn * 0.04;');
  rep('return evalSky(rd) * gu.cfg.x;', 'return GHit(tMax, -1, 0u);', 2);
  t = t.slice(0, t.indexOf('  if (bestIdx < 0) {')) + '  return GHit(bestT, bestIdx, bestBack);\n}\n';
  // own-surface rule: a ray may not be stopped by the back of the piece that stands for the surface it starts on,
  // that is a piece facing the same way whose plane runs at most gu.gridInv.w above the start (0 switches the rule off)
  rep('if (t <= 0.015 || t >= bestT) { continue; }', 'if (t <= 0.015 || t >= bestT || (dn > 0.0 && dot(sn, kn) > 0.5 && dot(vg.p_r.xyz - ro, sn) < gu.gridInv.w)) { continue; }');
  if (kind === 'planes') {
    rep('if (dot(dv, dv) <= vg.p_r.w * vg.p_r.w) {', `let cc = cellCut[q];
            // octant mask, with a tenth of an octant of slack so that neighbouring octants meet
            let lp = (hp - gMin) * fInv - vec3f(fCell) - vec3f(0.5);
            let lo = vec3u(select(vec3i(0), vec3i(1), lp > vec3f(0.05)));
            let hi = vec3u(select(vec3i(0), vec3i(1), lp > vec3f(-0.05)));
            var hitOct = false;
            for (var z = lo.z; z <= hi.z; z++) { for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
              hitOct = hitOct || ((cc.mask >> (x | (y << 1u) | (z << 2u))) & 1u) != 0u; } } }
            if (hitOct && dot(cc.h[0].xyz, hp) <= cc.h[0].w && dot(cc.h[1].xyz, hp) <= cc.h[1].w && dot(cc.h[2].xyz, hp) <= cc.h[2].w) {`);
  }
  if (kind === 'packed') {                                                 // the same test reading 64 bits a piece
    const a = t.indexOf('          for (var q = start; q < end; q++) {'), b = t.indexOf('        }\n        let tFNext'); if (a < 0 || b < a) throw new Error('trace text changed: element loop');
    t = t.slice(0, a) + `          let cc = gMin + (vec3f(fCell) + 0.5) * cellSz; let R = 0.9 * max(cellSz.x, max(cellSz.y, cellSz.z)); let tol = 0.02 * length(cellSz) * 0.57735;
          var k = 0u;
          for (var q = start; q < end; k++) {
            let w = cellPack[q]; let two = ((w.x >> 23u) & 1u) != 0u; let me = q; q += select(1u, 2u, two);
            let n = pieceOf(w.x, R); let dn = dot(rd, n.xyz); if (abs(dn) < 1e-4) { continue; }
            let t = (n.w - dot(ro - cc, n.xyz)) / dn; if (t <= 0.015 || t >= bestT) { continue; }
            let hp = ro + rd * t; if (any(hp < cellMin) || any(hp > cellMax)) { continue; }
            let lp = (hp - cc) * fInv; let a = lp > vec3f(0.05); let b = lp > vec3f(-0.05); // octants touched, as a mask: x, y and z halves
            let mk = (w.x >> 24u) & (select(0x55u, 0xaau, a.x) | select(0x55u, 0xaau, b.x)) & (select(0x33u, 0xccu, a.y) | select(0x33u, 0xccu, b.y)) & (select(0x0fu, 0xf0u, a.z) | select(0x0fu, 0xf0u, b.z));
            if (mk == 0u) { continue; }
            var ops = w.y >> 24u; var ok = true; var j = 0u;
            for (var e = start; e < end && ops != 0u; j++) {                  // neighbours are only unpacked when this piece is cut
              let v = cellPack[e].x; e += 1u + ((v >> 23u) & 1u); if (j == k) { continue; } let op = ops & 3u; ops >>= 2u; if (op == 0u) { continue; }
              let c = pieceOf(v, R); if (select(-1.0, 1.0, op == 1u) * (dot(c.xyz, hp - cc) - c.w) > tol) { ok = false; break; } }
            if (!ok) { continue; }
            bestT = t; bestIdx = i32(me + select(0u, 1u, two && dn > 0.0)); bestBack = select(0u, 1u, dn > 0.0 && !two);
          }
` + t.slice(b);
  }
  if (kind === 'packed') t = `fn pieceOf(w: u32, R: f32) -> vec4f { var o = vec2f(f32(w & 127u), f32((w >> 7u) & 127u)) / 63.0 - 1.0; let z = 1.0 - abs(o.x) - abs(o.y);
  if (z < 0.0) { o = (1.0 - abs(o.yx)) * select(vec2f(-1.0), vec2f(1.0), o >= vec2f(0.0)); }
  return vec4f(normalize(vec3f(o, z)), (f32((w >> 14u) & 511u) / 255.0 - 1.0) * R); }
` + t;
  return 'struct GHit { t: f32, idx: i32, back: u32 };\n' + (kind === 'planes' ? CUT : '') + t;
}

const TEXALB = SHADER_V2_GI_PT_REF.slice(SHADER_V2_GI_PT_REF.indexOf('fn ptHitAlbedo'), SHADER_V2_GI_PT_REF.indexOf('var<workgroup> shSumPt'));

const directAt = `fn lightAt(p: vec3f, n: vec3f, alb: vec3f) -> vec3f {
  var e = gu.sunCol_bias.rgb * (gu.sunDir_int.w * max(dot(n, gu.sunDir_int.xyz), 0.0) * v2SunSh(p, n));
  e += v2LanternDp(p, n, gu.lan0Pos, gu.lan0Col, 0) + v2LanternDp(p, n, gu.lan1Pos, gu.lan1Col, 1) + v2LanternDp(p, n, gu.lan2Pos, gu.lan2Col, 2);
  return alb * e + min(alb, vec3f(0.94)) * sampleProbeGridV2(p, n, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
}
`;

// stored light nearest to a true hit point: isolates what is lost by storing light per element
const nearestStored = dims => `fn storedAt(p: vec3f, n: vec3f) -> vec3f {
  let c0 = vec3i(floor((p - gu.gridMin.xyz) * gu.fineInv.xyz)); let d = vec3i(${dims});
  var best = 1e9; var bi = -1;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let c = c0 + vec3i(x, y, z); if (any(c < vec3i(0)) || any(c >= d)) { continue; }
    let pk = fineRange[u32((c.z * d.y + c.y) * d.x + c.x)]; let s = pk >> 4u;
    for (var q = s; q < s + (pk & 15u); q++) {
      let g = vSurfGeom[q]; let sn = unpackFace(g.n_ds).xyz; let dn = dot(sn, n); if (dn < 0.3) { continue; }
      let v = p - g.p_r.xyz; let e = length(v) + 3.0 * abs(dot(v, sn)) + 0.2 * (1.0 - dn);
      if (e < best) { best = e; bi = i32(q); } } } } }
  if (bi < 0) { return vec3f(0.0); }
  return unpackFace(vSurfRad[u32(bi)]).rgb;
}
`;

const rayDir = `fn rayOf(i: u32, r: u32, frame: u32, n: vec3f) -> vec3f {
  let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u); let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
  return sampleHemi(n, clamp((f32(r >> 3u) + h0) * 0.25, 0.001, 0.999), 6.2831853 * ((f32(r & 7u) + h1) * 0.125));
}
`;

/** trace: 'tri' | 'discs' | 'planes'; shade: 'hit' (light worked out at the hit) | 'stored' (read from the element) */
export function gatherShader(trace, shade, dims) {
  const tri = trace === 'tri', hit = shade === 'hit'; if (trace === 'packed' && hit) throw new Error('packed cells are only traced with stored light');
  const names = ['gu', 'surfels', ...(tri ? ['nodes', 'tris'] : ['coarse', trace === 'packed' ? 'pack' : 'geom']), ...(!tri || !hit ? ['fine'] : []), ...(tri && !hit ? ['geom'] : []), ...(trace === 'planes' ? ['cut'] : []),
    ...(hit ? ['probe', 'shadowTex', 'shadowSmp', 'dpTex'] : ['rad']), ...(tri && hit ? ['uvs', 'atlas', 'atlasSmp'] : []), 'prev', 'out'];
  const body = tri ? `let h = traceTriBvh(o, dir, 0.015, 26.0, &bvhNodes, &bvhTris);
    if (h.triIdx < 0) { return evalSky(dir) * gu.cfg.x; } if (h.back != 0u) { return vec3f(0.0); }
    let tr = bvhTris[u32(h.triIdx)]; var n = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w); if (dot(n, dir) > 0.0) { n = -n; }
    ${hit ? 'return lightAt(o + dir * h.t, n, ptHitAlbedo(u32(h.triIdx), h.u, h.v, true));' : 'return storedAt(o + dir * h.t, n);'}`
    : `let h = traceGrid(kp, kn, dir, 26.0);
    if (h.idx < 0) { return evalSky(dir) * gu.cfg.x; } if (h.back != 0u) { return vec3f(0.0); }
    ${hit ? 'let g = vSurfGeom[u32(h.idx)]; return lightAt(o + dir * h.t, normalize(unpackFace(g.n_ds).xyz), unpackFace(g.alb_pad).rgb);' : 'return unpackFace(vSurfRad[u32(h.idx)]).rgb;'}`;
  const code = (tri ? COMMON_BVH : COMMON) + (tri ? '' : gridTrace(dims, trace)) + decl(names) + (hit ? LIGHTS + directAt : '') + (tri && hit ? TEXALB : '') + (tri && !hit ? nearestStored(dims) : '') + rayDir + `
fn incoming(kp: vec3f, kn: vec3f, dir: vec3f) -> vec3f { let o = kp + kn * 0.04;
    ${body} }
var<workgroup> sum: array<vec3f, 32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let i = w.x; let r = l.x; let live = i < u32(gu.info.x); var c = vec3f(0.0);
  if (live) { let s = surfels[i]; c = incoming(s.p_r.xyz, s.n_ds.xyz, rayOf(i, r, u32(gu.info.w), s.n_ds.xyz)); }
  sum[r] = c; workgroupBarrier();
  if (r < 16u) { sum[r] += sum[r + 16u]; } workgroupBarrier();
  if (r < 8u) { sum[r] += sum[r + 8u]; } workgroupBarrier();
  if (r < 4u) { sum[r] += sum[r + 4u]; } workgroupBarrier();
  if (r < 2u) { sum[r] += sum[r + 2u]; } workgroupBarrier();
  if (r == 0u && live) { giIrradOut[i] = vec4f(mix(giIrradPrev[i].rgb, (sum[0] + sum[1]) * (1.0 / 32.0), gu.cfg.z), 1.0); }
}`;
  return { code, names };
}

/** The same rays through the triangles and through the grid; counts how the two hits differ. */
export function statShader(trace, dims) {
  const names = ['gu', 'surfels', 'nodes', 'tris', 'coarse', 'fine', 'geom', ...(trace === 'planes' ? ['cut'] : trace === 'packed' ? ['pack'] : []), 'stat'];
  return { names, code: COMMON_BVH + gridTrace(dims, trace) + decl(names) + rayDir + `
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let i = w.x; if (i >= u32(gu.info.x)) { return; } let s = surfels[i]; let n = s.n_ds.xyz; let dir = rayOf(i, l.x, u32(gu.info.w), n);
  let a = traceTriBvh(s.p_r.xyz + n * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris); let b = traceGrid(s.p_r.xyz, n, dir, 26.0);
  atomicAdd(&stat[0], 1u);
  if (a.triIdx < 0 && b.idx < 0) { atomicAdd(&stat[1], 1u); return; }      // both see the sky
  if (b.idx < 0) { atomicAdd(&stat[2], 1u); return; }                      // surface missed: sky leaks in
  if (a.triIdx < 0) { atomicAdd(&stat[3], 1u); if (b.t < 0.3 && b.back != 0u) { atomicAdd(&stat[13], 1u); } return; }                   // surface where there is sky
  let d = b.t - a.t;
  if (d > 0.15) { atomicAdd(&stat[4], 1u); } else if (d < -0.15) { atomicAdd(&stat[5], 1u);                      // stopped too early: how soon, and on the back of a piece?
    if (b.t < 0.3) { atomicAdd(&stat[10], 1u); } if (b.back != 0u) { atomicAdd(&stat[11], 1u); } if (b.t < 0.3 && b.back != 0u) { atomicAdd(&stat[12], 1u); } } else {
    atomicAdd(&stat[6], 1u); atomicAdd(&stat[7], u32(abs(d) * 10000.0));
    if (a.back != b.back) { atomicAdd(&stat[8], 1u); }
    let tr = bvhTris[u32(a.triIdx)]; let tn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w); let gn = normalize(unpackFace(vSurfGeom[u32(b.idx)].n_ds).xyz);
    if (abs(dot(tn, gn)) < 0.9) { atomicAdd(&stat[9], 1u); } }
}` };
}

/** A picture of what the rays see: the scene as triangles, discs or two-plane cells, with bounced light. */
export function viewShader(trace, dims) {
  const tri = trace === 'tri', names = ['gu', 'cam', ...(tri ? ['nodes', 'tris', 'uvs', 'atlas', 'atlasSmp', 'probe', 'shadowTex', 'shadowSmp', 'dpTex'] : ['coarse', 'fine', trace === 'packed' ? 'pack' : 'geom', 'rad', ...(trace === 'planes' ? ['cut'] : [])]), 'img'];
  return { names, code: (tri ? COMMON_BVH : COMMON) + (tri ? '' : gridTrace(dims, trace)) + decl(names) + (tri ? LIGHTS + directAt + TEXALB : '') + `
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = cam[4].xy; if (f32(id.x) >= res.x || f32(id.y) >= res.y) { return; }
  let q = (vec2f(id.xy) + 0.5) / res * 2.0 - 1.0;
  let rd = normalize(cam[1].xyz + cam[2].xyz * (q.x * cam[4].z) - cam[3].xyz * (q.y * cam[4].w)); let ro = cam[0].xyz; var c = evalSky(rd) * gu.cfg.x;
  ${tri ? `let h = traceTriBvh(ro, rd, 0.015, 60.0, &bvhNodes, &bvhTris);
  if (h.triIdx >= 0) { let tr = bvhTris[u32(h.triIdx)]; var n = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w); if (dot(n, rd) > 0.0) { n = -n; }
    c = select(lightAt(ro + rd * h.t, n, ptHitAlbedo(u32(h.triIdx), h.u, h.v, true)), vec3f(0.0), h.back != 0u); }`
    : `let h = traceGrid(ro, vec3f(0.0), rd, 60.0);
  if (h.idx >= 0) { c = select(unpackFace(vSurfRad[u32(h.idx)]).rgb, vec3f(0.0), h.back != 0u); }`}
  c = c * gu.fineInv.w; c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  textureStore(img, id.xy, vec4f(pow(c, vec3f(1.0 / 2.2)), 1.0));
}` };
}

/** Path-traced reference with a chosen number of bounces (the original stops after 4). */
export const referenceShader = bounces => {
  let s = SHADER_V2_GI_PT_REF; const a = 'bounce < 4u', b = 'bounce == 3u';
  if (s.split(a).length !== 2 || s.split(b).length !== 2) throw new Error('reference text changed');
  return s.replace(a, `bounce < ${bounces}u`).replace(b, `bounce == ${bounces - 1}u`);
};
