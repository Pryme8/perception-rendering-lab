// GPU-resident rigid-body support-map physics (broad phase -> 2-pass GJK/indirect EPA -> parallel Jacobi solver -> integration).
// Reads and writes directly into the renderer's shared `parts` storage buffer (zero CPU-GPU readback per frame).

export const GPU_PHYS_WGSL = (S) => /* wgsl */`
struct PhysU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  maxPairs: f32, maxContacts: f32, gravity: f32, mu: f32,
};
struct Body {
  pos_r: vec4f,    // xyz: pos, w: bound radius
  quat: vec4f,     // xyzw: unit quat
  vel_im: vec4f,   // xyz: linear velocity, w: invMass
  ang_iI: vec4f,   // xyz: angular velocity, w: invInertia
  shape: vec4f,    // x: layerA, y: layerB, z: morphMode (0=static,1=morph,2=morph2,3=breathe), w: phase
  w_bnd: vec4f,    // x: wa0, y: wb0, z: boundA, w: boundB
  col_pad: vec4f,  // rgb: colour, w: pad
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Contact {
  ia: i32, ib: i32, depth: f32, jn: f32,
  n: vec4f,        // xyz: normal (A -> B, or wall normal), w: targetVn
  p: vec4f,        // xyz: world contact point, w: pad
};
struct Acc {
  dvx: atomic<i32>, dvy: atomic<i32>, dvz: atomic<i32>,
  dwx: atomic<i32>, dwy: atomic<i32>, dwz: atomic<i32>,
  dpx: atomic<i32>, dpy: atomic<i32>, dpz: atomic<i32>,
  cnt: atomic<u32>,
};
struct V { p: vec3f, a: vec3f };
struct EpaJob { ia: u32, ib: u32, gn: u32, pad: u32, p0: vec4f, a0: vec4f, p1: vec4f, a1: vec4f, p2: vec4f, a2: vec4f, p3: vec4f, a3: vec4f };

const S = ${S};
const MARGIN = 0.012;
const SLOP = 0.004;
const FP_SCALE = 32768.0;

fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
}
fn ease(x: f32) -> f32 { return x * x * (3. - 2. * x); }
fn writePartFromBody(b: Body, wa: f32, wb: f32) -> Part {
  let q = b.quat; let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let c0 = vec3f(1. - 2.*(y*y+z*z), 2.*(x*y+z*w), 2.*(x*z-y*w));
  let c1 = vec3f(2.*(x*y-z*w), 1. - 2.*(x*x+z*z), 2.*(y*z+x*w));
  let c2 = vec3f(2.*(x*z+y*w), 2.*(y*z-x*w), 1. - 2.*(x*x+y*y));
  return Part(
    vec4f(c0, b.pos_r.x), vec4f(c1, b.pos_r.y), vec4f(c2, b.pos_r.z),
    vec4f(b.pos_r.w, b.shape.x, b.shape.y, 0.),
    vec4f(wa, wb, 0., 0.),
    vec4f(b.col_pad.rgb, select(0., 1., b.col_pad.w >= 1.))
  );
}
fn closestTri(a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let ab = b - a; let ac = c - a; let d1 = -dot(ab, a); let d2 = -dot(ac, a); if (d1 <= 0. && d2 <= 0.) { return vec3f(1., 0., 0.); }
  let d3 = -dot(ab, b); let d4 = -dot(ac, b); if (d3 >= 0. && d4 <= d3) { return vec3f(0., 1., 0.); }
  let vc = d1 * d4 - d3 * d2; if (vc <= 0. && d1 >= 0. && d3 <= 0.) { let v = d1 / max(d1 - d3, 1e-20); return vec3f(1. - v, v, 0.); }
  let d5 = -dot(ab, c); let d6 = -dot(ac, c); if (d6 >= 0. && d5 <= d6) { return vec3f(0., 0., 1.); }
  let vb = d5 * d2 - d1 * d6; if (vb <= 0. && d2 >= 0. && d6 <= 0.) { let w = d2 / max(d2 - d6, 1e-20); return vec3f(1. - w, 0., w); }
  let va = d3 * d6 - d5 * d4; if (va <= 0. && d4 - d3 >= 0. && d5 - d6 >= 0.) { let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20); return vec3f(0., 1. - w, w); }
  let den = 1. / (va + vb + vc); return vec3f(va, vb, vc) * den;
}
`;

export const SHADER_PHYS_PREP = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> cnts: array<atomic<u32>>; // [pairCnt, epaCnt, contactCnt, maxRadBits]

@compute @workgroup_size(64)
fn csPrep(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  let mm = i32(b.shape.z);
  if (mm == 0 && b.col_pad.w >= 1.) {
    atomicMax(&cnts[3], bitcast<u32>(max(b.pos_r.w, 0.)));
    return;
  }
  b.vel_im.y -= u.gravity * u.dt;
  var wa = b.w_bnd.x; var wb = b.w_bnd.y;
  if (mm == 1 || mm == 2) {
    let phase = fract((u.time * .25 + b.shape.w) * .5) * 2.;
    let s = ease(abs(phase - 1.));
    wa = 1. - s; wb = s * select(1., .47, mm == 1);
  } else if (mm == 3) {
    let phase = fract((u.time * .3 + b.shape.w) * .5) * 2.;
    wa = 1.; wb = .03 + .24 * ease(abs(phase - 1.));
  } else if (mm == 4) {
    let s = .5 + .5 * sin(u.time * 1.4 + b.shape.w);
    wa = 1. - s; wb = s;
  }
  b.pos_r.w = wa * b.w_bnd.z + wb * b.w_bnd.w;
  atomicMax(&cnts[3], bitcast<u32>(max(b.pos_r.w, 0.)));
  bodies[i] = b;
  parts[i] = writePartFromBody(b, wa, wb);
}
`;

const GPU_PHYS_MAPS_WGSL = (useTex = false) => /* wgsl */`
fn smapBuf(layer: i32, n: vec3f) -> vec3f {
  ${useTex ? 'let x = octEnc(n) * f32(S - 1); return textureSampleLevel(maps, smp, (x + .5) / f32(S), layer, 0.).xyz;' : `
  let x = octEnc(n) * f32(S - 1); let i = min(vec2i(floor(x)), vec2i(S - 2)); let f = x - vec2f(i);
  let k = (layer * S + i.y) * S + i.x;
  return mix(mix(maps[k].xyz, maps[k + 1].xyz, f.x), mix(maps[k + S].xyz, maps[k + S + 1].xyz, f.x), f.y);`}
}
fn supPart(P: Part, n: vec3f) -> vec3f {
  var x = smapBuf(i32(P.a.y), n) * P.w.x;
  if (P.w.y > 0.) { x += smapBuf(i32(P.a.z), n) * P.w.y; }
  return x;
}
fn wsupPart(P: Part, origin: vec3f, d: vec3f) -> vec3f {
  let x = supPart(P, normalize(vec3f(dot(P.m0.xyz, d), dot(P.m1.xyz, d), dot(P.m2.xyz, d))));
  return P.m0.xyz * x.x + P.m1.xyz * x.y + P.m2.xyz * x.z + (vec3f(P.m0.w, P.m1.w, P.m2.w) - origin);
}
`;

export const SHADER_PHYS_BROAD = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(6) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
` + GPU_PHYS_MAPS_WGSL(useTex) + /* wgsl */`

@compute @workgroup_size(64)
fn csBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(u.nBodies);
  if (i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let H = u.half;
  // 5 arena walls: floor + 4 sides (4 tilted support probes per close wall for stable flat contacts)
  var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
  var wD = array<f32, 5>(0., -H, -H, -H, -H);
  var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
  let maxC = u32(u.maxContacts);
  for (var wi = 0; wi < 5; wi++) {
    let wn = wN[wi]; let wd = wD[wi];
    if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
    let down = -wn;
    let e1 = normalize(cross(down, select(vec3f(1.,0.,0.), vec3f(0.,1.,0.), abs(down.x) > .7)));
    let e2 = cross(down, e1);
    for (var ti = 0; ti < 4; ti++) {
      let dir = normalize(down + e1 * tilts[ti].x + e2 * tilts[ti].y);
      let pt = wsupPart(P, vec3f(0.), dir);
      let depth = wd - dot(pt, wn);
      if (depth > -MARGIN) {
        let slot = atomicAdd(&cnts[2], 1u);
        if (slot < maxC) { contacts[slot] = Contact(-1, i32(i), depth, 0., vec4f(wn, 0.), vec4f(pt, 0.)); }
      }
    }
  }
  // Body-body bounding-sphere broad phase
  let maxP = u32(u.maxPairs);
  for (var j = i + 1u; j < n; j++) {
    let Q = parts[j];
    let d = pi - vec3f(Q.m0.w, Q.m1.w, Q.m2.w);
    let r = ri + Q.a.x + MARGIN;
    if (dot(d, d) <= r * r) {
      let slot = atomicAdd(&cnts[0], 1u);
      if (slot < maxP) { pairs[slot] = vec2u(i, j); }
    }
  }
}
`;

export const SHADER_PHYS_INDIRECT = /* wgsl */`
@group(0) @binding(0) var<storage, read> cnts: array<u32>; // [pairCnt, epaCnt, contactCnt]
@group(0) @binding(1) var<storage, read_write> ind: array<u32>; // [gjkX,1,1, epaX,1,1, solveX,1,1]
@compute @workgroup_size(1)
fn csPrepInd() {
  ind[0] = (cnts[0] + 63u) / 64u; ind[1] = 1u; ind[2] = 1u;
  ind[3] = (cnts[1] + 63u) / 64u; ind[4] = 1u; ind[5] = 1u;
  ind[6] = (cnts[2] + 63u) / 64u; ind[7] = 1u; ind[8] = 1u;
}
`;

export const SHADER_PHYS_GJK = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(7) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(3) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> jobs: array<EpaJob>;
@group(0) @binding(5) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(6) var<storage, read_write> cnts: array<atomic<u32>>;
` + GPU_PHYS_MAPS_WGSL(useTex) + /* wgsl */`

var<private> gs: array<V, 4>; var<private> gl: vec4f; var<private> gn: i32;
fn mkPair(PA: Part, PB: Part, origin: vec3f, d: vec3f) -> V { let a = wsupPart(PA, origin, d); return V(a - wsupPart(PB, origin, -d), a); }
fn reduceS() -> bool {
  var l = vec4f(1., 0., 0., 0.);
  if (gn == 2) { let ab = gs[1].p - gs[0].p; let t = clamp(-dot(gs[0].p, ab) / max(dot(ab, ab), 1e-20), 0., 1.); l = vec4f(1. - t, t, 0., 0.); }
  if (gn == 3) { l = vec4f(closestTri(gs[0].p, gs[1].p, gs[2].p), 0.); }
  if (gn == 4) {
    var idx = array<vec4i, 4>(vec4i(0,1,2,3), vec4i(0,3,1,2), vec4i(0,2,3,1), vec4i(1,3,2,0));
    var best = 1e30; var bf = vec3i(0); var bl = vec3f(0.); var any = false;
    for (var f = 0; f < 4; f++) {
      let q = idx[f]; let a = gs[q.x].p; let n = cross(gs[q.y].p - a, gs[q.z].p - a); let side = dot(n, gs[q.w].p - a); let o = -dot(n, a);
      if (side * o > 0. && abs(side) > 1e-10) { continue; }
      let lf = closestTri(a, gs[q.y].p, gs[q.z].p); let v = a * lf.x + gs[q.y].p * lf.y + gs[q.z].p * lf.z; let d = dot(v, v);
      if (d < best) { best = d; bf = q.xyz; bl = lf; any = true; }
    }
    if (!any) { return false; }
    let t = array<V, 3>(gs[bf.x], gs[bf.y], gs[bf.z]); gs[0] = t[0]; gs[1] = t[1]; gs[2] = t[2]; gn = 3; l = vec4f(bl, 0.);
  }
  var k = 0; var kl = vec4f(0.);
  for (var i = 0; i < gn; i++) { if (l[i] > 1e-7) { gs[k] = gs[i]; kl[k] = l[i]; k++; } }
  gn = k; gl = kl; return true;
}
fn combP() -> vec3f { var o = vec3f(0.); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].p; } return o; }
fn combA() -> vec3f { var o = vec3f(0.); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].a; } return o; }
fn enqueueEpa(ia: u32, ib: u32) {
  let slot = atomicAdd(&cnts[1], 1u);
  if (slot < u32(u.maxPairs)) {
    jobs[slot] = EpaJob(ia, ib, u32(gn), 0u, vec4f(gs[0].p,0.), vec4f(gs[0].a,0.), vec4f(gs[1].p,0.), vec4f(gs[1].a,0.), vec4f(gs[2].p,0.), vec4f(gs[2].a,0.), vec4f(gs[3].p,0.), vec4f(gs[3].a,0.));
  }
}

@compute @workgroup_size(64)
fn csPhysGjk(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  if (pid >= atomicLoad(&cnts[0]) || pid >= u32(u.maxPairs)) { return; }
  let pr = pairs[pid]; let ia = pr.x; let ib = pr.y;
  let PA = parts[ia]; let PB = parts[ib];
  let origin = vec3f(PA.m0.w, PA.m1.w, PA.m2.w);
  var v = origin - vec3f(PB.m0.w, PB.m1.w, PB.m2.w); if (dot(v, v) < 1e-12) { v = vec3f(1., 0., 0.); }
  let dir0 = normalize(v);
  gs[0] = mkPair(PA, PB, origin, -dir0);
  // Exact convex separating-axis early-out: min dist(A, B) >= dot(supA(-dir0) - supB(dir0), dir0)
  if (dot(gs[0].p, dir0) >= MARGIN) { return; }
  gn = 1; gl = vec4f(1., 0., 0., 0.); v = gs[0].p;
  for (var it = 0; it < 20; it++) {
    let d2 = dot(v, v); if (d2 < 1e-10) { break; }
    let w = mkPair(PA, PB, origin, -v / sqrt(d2));
    var done = d2 - dot(v, w.p) <= max(1e-6 * d2, 1e-10);
    for (var i = 0; i < gn; i++) { if (distance(gs[i].p, w.p) < 1e-6) { done = true; } }
    if (!done) {
      let keepS = gs; let keepN = gn; let keepL = gl;
      gs[gn] = w; gn++;
      if (!reduceS()) { enqueueEpa(ia, ib); return; }
      let r = combP(); if (dot(r, r) < d2 * (1. - 1e-6)) { v = r; continue; }
      gs = keepS; gn = keepN; gl = keepL;
    }
    if (dot(v, w.p) <= 0.) { break; }
    let sep = sqrt(d2);
    if (sep < MARGIN) {
      let pa = combA() + origin; let pb = pa - v;
      let slot = atomicAdd(&cnts[2], 1u);
      if (slot < u32(u.maxContacts)) {
        contacts[slot] = Contact(i32(ia), i32(ib), -sep, 0., vec4f(-v / sep, 0.), vec4f(.5 * (pa + pb), 0.));
      }
    }
    return;
  }
  enqueueEpa(ia, ib);
}
`;

export const SHADER_PHYS_EPA = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(6) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(3) var<storage, read> jobs: array<EpaJob>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
` + GPU_PHYS_MAPS_WGSL(useTex) + /* wgsl */`

struct Face { ijk: u32, d: f32, n: vec3f };
var<private> ev: array<V, 24>; var<private> ef: array<Face, 44>; var<private> ee: array<u32, 36>;
fn mkPair(PA: Part, PB: Part, origin: vec3f, d: vec3f) -> V { let a = wsupPart(PA, origin, d); return V(a - wsupPart(PB, origin, -d), a); }
fn span(gn: i32) -> f32 {
  if (gn == 2) { return length(ev[1].p - ev[0].p); }
  if (gn == 3) { return length(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); }
  if (gn == 4) { return abs(dot(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p), ev[3].p - ev[0].p)); }
  return 1.;
}
fn addFace(nf: ptr<function, u32>, i: u32, j0: u32, k0: u32, inside: vec3f) {
  var j = j0; var k = k0; var n = cross(ev[j].p - ev[i].p, ev[k].p - ev[i].p); let l = length(n); if (l < 1e-9 || *nf >= 44u) { return; }
  n /= l; if (dot(n, ev[i].p - inside) < 0.) { n = -n; j = k0; k = j0; }
  ef[*nf] = Face(i | (j << 8u) | (k << 16u), dot(n, ev[i].p), n); *nf += 1u;
}

@compute @workgroup_size(64)
fn csPhysEpa(@builtin(global_invocation_id) id: vec3u) {
  let epaN = atomicLoad(&cnts[1]);
  if (id.x >= epaN || id.x >= u32(u.maxPairs)) { return; }
  let job = jobs[id.x]; let PA = parts[job.ia]; let PB = parts[job.ib];
  let origin = vec3f(PA.m0.w, PA.m1.w, PA.m2.w);
  ev[0] = V(job.p0.xyz, job.a0.xyz); ev[1] = V(job.p1.xyz, job.a1.xyz); ev[2] = V(job.p2.xyz, job.a2.xyz); ev[3] = V(job.p3.xyz, job.a3.xyz);
  var gn = i32(job.gn);
  var dirs = array<vec3f, 8>(vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,1.,0.), vec3f(0.,-1.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.), vec3f(.577), vec3f(-.577));
  loop { if (gn <= 1 || span(gn) >= 1e-7) { break; } gn--; }
  for (var k = 0; k < 24 && gn < 4; k++) {
    var d = dirs[k % 8];
    if (gn == 3) { d = normalize(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); if ((k & 1) == 1) { d = -d; } }
    ev[gn] = mkPair(PA, PB, origin, d); gn++; if (span(gn) < 1e-7) { gn--; }
  }
  if (gn < 4) { return; }
  let inside = (ev[0].p + ev[1].p + ev[2].p + ev[3].p) * .25;
  var nv = 4u; var nf = 0u; addFace(&nf, 0u, 1u, 2u, inside); addFace(&nf, 0u, 3u, 1u, inside); addFace(&nf, 0u, 2u, 3u, inside); addFace(&nf, 1u, 3u, 2u, inside);
  var best: Face;
  for (var steps = 0; steps < 20 && nv < 23u; steps++) {
    best = ef[0]; for (var f = 1u; f < nf; f++) { if (ef[f].d < best.d) { best = ef[f]; } }
    let w = mkPair(PA, PB, origin, best.n); if (dot(w.p, best.n) - best.d < 5e-4) { break; }
    ev[nv] = w; var ne = 0u; var keep = 0u;
    for (var f = 0u; f < nf; f++) {
      let F = ef[f]; let fi = F.ijk & 255u; let fj = (F.ijk >> 8u) & 255u; let fk = (F.ijk >> 16u) & 255u;
      if (dot(F.n, w.p - ev[fi].p) > 1e-7) {
        var ed = array<vec2u, 3>(vec2u(fi, fj), vec2u(fj, fk), vec2u(fk, fi));
        for (var e = 0; e < 3; e++) {
          let rev = ed[e].y | (ed[e].x << 8u); let fwd = ed[e].x | (ed[e].y << 8u);
          var found = false;
          for (var g = 0u; g < ne; g++) { if (ee[g] == rev) { ee[g] = ee[ne - 1u]; ne--; found = true; break; } }
          if (!found && ne < 36u) { ee[ne] = fwd; ne++; }
        }
      } else { ef[keep] = F; keep++; }
    }
    nf = keep; for (var g = 0u; g < ne; g++) { addFace(&nf, ee[g] & 255u, (ee[g] >> 8u) & 255u, nv, inside); }
    nv++; if (nf == 0u) { break; }
  }
  let bi = best.ijk & 255u; let bj = (best.ijk >> 8u) & 255u; let bk = (best.ijk >> 16u) & 255u;
  let a = ev[bi]; let b = ev[bj]; let c = ev[bk]; let l = closestTri(a.p, b.p, c.p);
  let pa = a.a * l.x + b.a * l.y + c.a * l.z + origin;
  let p = a.p * l.x + b.p * l.y + c.p * l.z;
  let pb = pa - p;
  let slot = atomicAdd(&cnts[2], 1u);
  if (slot < u32(u.maxContacts)) {
    contacts[slot] = Contact(i32(job.ia), i32(job.ib), max(best.d, 0.), 0., vec4f(best.n, 0.), vec4f(.5 * (pa + pb), 0.));
  }
}
`;

export const SHADER_PHYS_SOLVE = (S) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> cnts: array<u32>;
@group(0) @binding(4) var<storage, read_write> acc: array<Acc>;
@group(0) @binding(5) var<storage, read_write> parts: array<Part>;

fn addAcc(bi: i32, dv: vec3f, dw: vec3f, dp: vec3f) {
  let k = u32(bi);
  atomicAdd(&acc[k].dvx, i32(clamp(round(dv.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dvy, i32(clamp(round(dv.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dvz, i32(clamp(round(dv.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwx, i32(clamp(round(dw.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwy, i32(clamp(round(dw.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dwz, i32(clamp(round(dw.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpx, i32(clamp(round(dp.x * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpy, i32(clamp(round(dp.y * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].dpz, i32(clamp(round(dp.z * FP_SCALE), -1e8, 1e8)));
  atomicAdd(&acc[k].cnt, 1u);
}

@compute @workgroup_size(64)
fn csSolveContacts(@builtin(global_invocation_id) id: vec3u) {
  let ci = id.x;
  let nc = min(cnts[2], u32(u.maxContacts));
  if (ci >= nc) { return; }
  let c = contacts[ci];
  let B = bodies[u32(c.ib)];
  let n = c.n.xyz;
  let rb = c.p.xyz - B.pos_r.xyz;
  var vb = B.vel_im.xyz + cross(B.ang_iI.xyz, rb);
  var kn = B.vel_im.w + B.ang_iI.w * dot(cross(rb, n), cross(rb, n));
  var va = vec3f(0.); var ra = vec3f(0.); var imA = 0.; var iIA = 0.;
  if (c.ia >= 0) {
    let A = bodies[u32(c.ia)];
    ra = c.p.xyz - A.pos_r.xyz;
    va = A.vel_im.xyz + cross(A.ang_iI.xyz, ra);
    imA = A.vel_im.w; iIA = A.ang_iI.w;
    kn += imA + iIA * dot(cross(ra, n), cross(ra, n));
  }
  let rv = vb - va;
  let vn = dot(rv, n);
  let tgtVn = select(select(0., -.15 * vn, vn < -1.5), c.depth / u.dt, c.depth < 0.);
  let jn = max(0., (tgtVn - vn) / max(kn, 1e-6));
  let pushK = max(0., c.depth - SLOP) * .18;
  if (jn <= 1e-6 && pushK <= 1e-6) { return; }
  // Coulomb friction
  let t1 = normalize(cross(n, select(vec3f(1.,0.,0.), vec3f(0.,1.,0.), abs(n.x) > .7)));
  let t2 = cross(n, t1);
  var k1 = B.vel_im.w + B.ang_iI.w * dot(cross(rb, t1), cross(rb, t1));
  var k2 = B.vel_im.w + B.ang_iI.w * dot(cross(rb, t2), cross(rb, t2));
  if (c.ia >= 0) {
    k1 += imA + iIA * dot(cross(ra, t1), cross(ra, t1));
    k2 += imA + iIA * dot(cross(ra, t2), cross(ra, t2));
  }
  var jt1 = -dot(rv, t1) / max(k1, 1e-6);
  var jt2 = -dot(rv, t2) / max(k2, 1e-6);
  let jtl = length(vec2f(jt1, jt2));
  let maxJt = u.mu * jn;
  if (jtl > maxJt && jtl > 1e-6) { let s = maxJt / jtl; jt1 *= s; jt2 *= s; }
  let J = n * jn + t1 * jt1 + t2 * jt2;
  let totIm = B.vel_im.w + imA;
  let dpB = n * (pushK * B.vel_im.w / max(totIm, 1e-6));
  addAcc(c.ib, J * B.vel_im.w, cross(rb, J) * B.ang_iI.w, dpB);
  if (c.ia >= 0) {
    let dpA = n * (-pushK * imA / max(totIm, 1e-6));
    addAcc(c.ia, -J * imA, cross(ra, -J) * iIA, dpA);
  }
}

@compute @workgroup_size(64)
fn csSolveApply(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
  let cnt = atomicExchange(&acc[i].cnt, 0u);
  let dv = vec3f(f32(atomicExchange(&acc[i].dvx, 0)), f32(atomicExchange(&acc[i].dvy, 0)), f32(atomicExchange(&acc[i].dvz, 0))) / FP_SCALE;
  let dw = vec3f(f32(atomicExchange(&acc[i].dwx, 0)), f32(atomicExchange(&acc[i].dwy, 0)), f32(atomicExchange(&acc[i].dwz, 0))) / FP_SCALE;
  let dp = vec3f(f32(atomicExchange(&acc[i].dpx, 0)), f32(atomicExchange(&acc[i].dpy, 0)), f32(atomicExchange(&acc[i].dpz, 0))) / FP_SCALE;
  if (cnt == 0u) { return; }
  let s = .7 / max(1., f32(cnt));
  var b = bodies[i];
  let adv = dv * s; let adw = dw * s; let adp = dp * s;
  if (b.col_pad.w >= 1.) {
    if (dot(adv, adv) < 4e-4 && dot(adw, adw) < 1.6e-3 && dot(adp, adp) < 3.6e-5) { return; }
    b.col_pad.w = 0.;
  }
  b.vel_im = vec4f(b.vel_im.xyz + adv, b.vel_im.w);
  b.ang_iI = vec4f(b.ang_iI.xyz + adw, b.ang_iI.w);
  b.pos_r = vec4f(b.pos_r.xyz + adp, b.pos_r.w);
  bodies[i] = b;
}

@compute @workgroup_size(64)
fn csIntegrate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  let mm = i32(b.shape.z);
  if (mm == 0 && b.col_pad.w >= 1.) { return; }
  var v = b.vel_im.xyz * .997;
  var w = b.ang_iI.xyz * .993;
  let vl = length(v); if (vl > 25.) { v *= 25. / vl; }
  let wl = length(w); if (wl > 25.) { w *= 25. / wl; }
  var pos = b.pos_r.xyz + v * u.dt;
  // Clamp safety inside arena walls
  let H = u.half - .05;
  pos.y = max(pos.y, .05); pos.x = clamp(pos.x, -H, H); pos.z = clamp(pos.z, -H, H);
  let q = b.quat; let h = u.dt * .5;
  var nq = vec4f(
    q.x + h * ( w.x * q.w + w.y * q.z - w.z * q.y),
    q.y + h * (-w.x * q.z + w.y * q.w + w.z * q.x),
    q.z + h * ( w.x * q.y - w.y * q.x + w.z * q.w),
    q.w + h * (-w.x * q.x - w.y * q.y - w.z * q.z)
  );
  nq = normalize(nq);
  if (mm == 0) {
    if (vl < .055 && wl < .11) {
      b.col_pad.w = min(1., b.col_pad.w + u.dt * 2.5);
      if (b.col_pad.w >= 1.) { v = vec3f(0.); w = vec3f(0.); }
    } else if (vl > .09 || wl > .18) {
      b.col_pad.w = 0.;
    }
  } else {
    b.col_pad.w = 0.;
  }
  b.pos_r = vec4f(pos, b.pos_r.w);
  b.vel_im = vec4f(v, b.vel_im.w);
  b.ang_iI = vec4f(w, b.ang_iI.w);
  b.quat = nq;
  bodies[i] = b;
  let oldW = parts[i].w;
  parts[i] = writePartFromBody(b, oldW.x, oldW.y);
}
`;

// Exact 3D uniform spatial grid broad phase (16x16x16 = 4,096 cells, cellSize >= 2*maxR + MARGIN).
// Clamping cell coords to [0..15] preserves |c_i - c_j| <= 1 for all overlapping pairs: zero missed pairs, zero duplicates.
export const SHADER_PHYS_GRID_BROAD = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
const GRID_G = 16i;
const GRID_N = 4096u;
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(10) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> gridCells: array<vec2u>;
@group(0) @binding(8) var<storage, read_write> gridCursors: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> gridIdx: array<u32>;
@group(0) @binding(11) var<storage, read_write> gridPosR: array<vec4f>;
` + GPU_PHYS_MAPS_WGSL(useTex) + /* wgsl */`

fn gridCellSize() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2. * maxR + MARGIN + 1e-3, (2. * u.half) / f32(GRID_G)), 0.5);
}
fn bodyCell(p: vec3f, cs: f32) -> vec3i {
  let o = vec3f(-u.half, 0., -u.half);
  return clamp(vec3i(floor((p - o) / cs)), vec3i(0), vec3i(GRID_G - 1));
}
fn cellFlat(c: vec3i) -> u32 { return u32((c.z * GRID_G + c.y) * GRID_G + c.x); }

@compute @workgroup_size(64)
fn csGridCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
  let P = parts[i]; let cs = gridCellSize();
  let c = bodyCell(vec3f(P.m0.w, P.m1.w, P.m2.w), cs);
  atomicAdd(&gridCounts[cellFlat(c)], 1u);
}

var<workgroup> shGScan: array<u32, 256>;
@compute @workgroup_size(256)
fn csGridScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let lo = tid * 16u; let hi = lo + 16u;
  var sum = 0u;
  for (var i = lo; i < hi; i++) { sum += atomicLoad(&gridCounts[i]); }
  shGScan[tid] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shGScan[tid - off]; }
    workgroupBarrier();
    shGScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shGScan[tid - 1u], tid > 0u);
  for (var i = lo; i < hi; i++) {
    let cnt = atomicLoad(&gridCounts[i]);
    gridCells[i] = vec2u(acc, cnt);
    atomicStore(&gridCursors[i], acc);
    acc += cnt;
  }
}

@compute @workgroup_size(64)
fn csGridFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(u.nBodies)) { return; }
  let P = parts[i]; let cs = gridCellSize();
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let c = bodyCell(pi, cs);
  let slot = atomicAdd(&gridCursors[cellFlat(c)], 1u);
  gridIdx[slot] = i;
  gridPosR[slot] = vec4f(pi, select(P.a.x, -P.a.x, P.col.w > .5));
}

@compute @workgroup_size(64)
fn csGridBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(u.nBodies);
  if (i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let asleepI = P.col.w > .5;
  let H = u.half;
  if (!asleepI) {
    var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
    var wD = array<f32, 5>(0., -H, -H, -H, -H);
    var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
    let maxC = u32(u.maxContacts);
    for (var wi = 0; wi < 5; wi++) {
      let wn = wN[wi]; let wd = wD[wi];
      if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
      let down = -wn;
      // Fast center-down probe rejects bodies hovering clear of the wall in 1 lookup instead of 4
      let pt0 = wsupPart(P, vec3f(0.), down);
      if (wd - dot(pt0, wn) <= -MARGIN - .04) { continue; }
      let e1 = normalize(cross(down, select(vec3f(1.,0.,0.), vec3f(0.,1.,0.), abs(down.x) > .7)));
      let e2 = cross(down, e1);
      for (var ti = 0; ti < 4; ti++) {
        let dir = normalize(down + e1 * tilts[ti].x + e2 * tilts[ti].y);
        let pt = wsupPart(P, vec3f(0.), dir);
        let depth = wd - dot(pt, wn);
        if (depth > -MARGIN) {
          let slot = atomicAdd(&cnts[2], 1u);
          if (slot < maxC) { contacts[slot] = Contact(-1, i32(i), depth, 0., vec4f(wn, 0.), vec4f(pt, 0.)); }
        }
      }
    }
  }
  let cs = gridCellSize();
  let c0 = bodyCell(pi, cs);
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));
  let maxP = u32(u.maxPairs);
  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cell = gridCells[u32(row + cx)];
        let end = cell.x + cell.y;
        for (var t = cell.x; t < end; t++) {
          let j = gridIdx[t];
          if (j <= i) { continue; }
          let pr = gridPosR[t];
          if (asleepI && pr.w < 0.) { continue; }
          let d = pi - pr.xyz;
          let r = ri + abs(pr.w) + MARGIN;
          if (dot(d, d) <= r * r) {
            let slot = atomicAdd(&cnts[0], 1u);
            if (slot < maxP) { pairs[slot] = vec2u(i, j); }
          }
        }
      }
    }
  }
}
`;

// GPU-resident 64x64 light-space shadow tile binner with conservative light-depth Z-bounds (zero CPU readback).
// Exact GPU counterpart of buildShadowTiles() in support-shaders.js, plus packed (zHiQ << 16 | idx) entries for Z-skip.
export const SHADER_GPU_SHADOW_BIN = /* wgsl */`
struct ShBinU {
  sun: vec4f,   // xyz: normalized sunDir, w: amp
  uAx: vec4f,   // xyz: shU axis, w: nBodies
  vAx: vec4f,   // xyz: shV axis, w: G (64)
  opt: vec4f,   // x: maxRefs, y: invLy, z: enabled, w: pad
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };

@group(0) @binding(0) var<uniform> sb: ShBinU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read_write> shTmp: array<vec4f>;     // (cu, cv, cr, zHi) per body
@group(0) @binding(3) var<storage, read_write> shMeta: array<vec4f, 4>; // [0]=shU, [1]=shV, [2]=shInfo, [3]=shZ(zMin, zScale, zMax, on)
@group(0) @binding(4) var<storage, read_write> shCounts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> shCursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> shList: array<u32>;

var<workgroup> shRed0: array<f32, 256>;
var<workgroup> shRed1: array<f32, 256>;
var<workgroup> shRed2: array<f32, 256>;
var<workgroup> shRed3: array<f32, 256>;
var<workgroup> shRed4: array<f32, 256>;
var<workgroup> shRed5: array<f32, 256>;

@compute @workgroup_size(256)
fn csShBounds(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let n = u32(sb.uAx.w);
  let G = u32(sb.vAx.w);
  let nCells = G * G;
  for (var t = tid; t < nCells; t += 256u) { atomicStore(&shCounts[t], 0u); }

  var yMin = 0.;
  for (var i = tid; i < n; i += 256u) {
    let P = parts[i];
    yMin = min(yMin, P.m1.w - P.a.x);
  }
  shRed0[tid] = yMin;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { shRed0[tid] = min(shRed0[tid], shRed0[tid + s]); }
    workgroupBarrier();
  }
  let gYMin = shRed0[0];

  var uMin = 1e9; var uMax = -1e9; var vMin = 1e9; var vMax = -1e9;
  var zMin = 1e9; var zMax = -1e9;
  let amp = sb.sun.w; let invLy = sb.opt.y;
  for (var i = tid; i < n; i += 256u) {
    let P = parts[i];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rw = P.a.x;
    let maxT = max(0., (c.y + rw - gYMin) * invLy) + rw;
    let r = rw + amp * maxT * 1.08 + 0.02;
    let cu = dot(c, sb.uAx.xyz);
    let cv = dot(c, sb.vAx.xyz);
    let zHi = dot(c, sb.sun.xyz) + rw + 1e-3;
    shTmp[i] = vec4f(cu, cv, r, zHi);
    uMin = min(uMin, cu - r); uMax = max(uMax, cu + r);
    vMin = min(vMin, cv - r); vMax = max(vMax, cv + r);
    zMin = min(zMin, zHi); zMax = max(zMax, zHi);
  }
  shRed0[tid] = uMin; shRed1[tid] = uMax; shRed2[tid] = vMin; shRed3[tid] = vMax;
  shRed4[tid] = zMin; shRed5[tid] = zMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      shRed0[tid] = min(shRed0[tid], shRed0[tid + s]);
      shRed1[tid] = max(shRed1[tid], shRed1[tid + s]);
      shRed2[tid] = min(shRed2[tid], shRed2[tid + s]);
      shRed3[tid] = max(shRed3[tid], shRed3[tid + s]);
      shRed4[tid] = min(shRed4[tid], shRed4[tid + s]);
      shRed5[tid] = max(shRed5[tid], shRed5[tid + s]);
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let gF = sb.vAx.w;
    if (n == 0u || sb.opt.z < .5) {
      shMeta[0] = vec4f(sb.uAx.xyz, 0.);
      shMeta[1] = vec4f(sb.vAx.xyz, 0.);
      shMeta[2] = vec4f(1., 1., gF, 0.);
      shMeta[3] = vec4f(0., 0., 1e9, 0.);
    } else {
      let invU = gF / max(shRed1[0] - shRed0[0], 1e-3);
      let invV = gF / max(shRed3[0] - shRed2[0], 1e-3);
      let zScale = 65535. / max(shRed5[0] - shRed4[0], 1e-3);
      shMeta[0] = vec4f(sb.uAx.xyz, shRed0[0]);
      shMeta[1] = vec4f(sb.vAx.xyz, shRed2[0]);
      shMeta[2] = vec4f(invU, invV, gF, 1.);
      shMeta[3] = vec4f(shRed4[0], zScale, shRed5[0], 1.);
    }
  }
}

@compute @workgroup_size(64)
fn csShCount(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(sb.uAx.w) || sb.opt.z < .5) { return; }
  let t = shTmp[i];
  let m0 = shMeta[0]; let m1 = shMeta[1]; let m2 = shMeta[2];
  let G = i32(m2.z);
  let cellU = 1. / m2.x; let cellV = 1. / m2.y; let r2 = t.z * t.z;
  let x0 = clamp(i32(floor((t.x - t.z - m0.w) * m2.x)), 0, G - 1);
  let x1 = clamp(i32(floor((t.x + t.z - m0.w) * m2.x)), 0, G - 1);
  let y0 = clamp(i32(floor((t.y - t.z - m1.w) * m2.y)), 0, G - 1);
  let y1 = clamp(i32(floor((t.y + t.z - m1.w) * m2.y)), 0, G - 1);
  for (var y = y0; y <= y1; y++) {
    let by0 = m1.w + f32(y) * cellV; let dy = t.y - clamp(t.y, by0, by0 + cellV);
    let dy2 = dy * dy; if (dy2 > r2) { continue; }
    let row = y * G;
    for (var x = x0; x <= x1; x++) {
      let bx0 = m0.w + f32(x) * cellU; let dx = t.x - clamp(t.x, bx0, bx0 + cellU);
      if (dx * dx + dy2 <= r2) { atomicAdd(&shCounts[u32(row + x)], 1u); }
    }
  }
}

var<workgroup> shSScan: array<u32, 256>;
@compute @workgroup_size(256)
fn csShScan(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nCells = u32(sb.vAx.w) * u32(sb.vAx.w);
  let per = (nCells + 255u) / 256u;
  let lo = tid * per; let hi = min(lo + per, nCells);
  var sum = 0u;
  for (var i = lo; i < hi; i++) { sum += atomicLoad(&shCounts[i]); }
  shSScan[tid] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var val = 0u;
    if (tid >= off) { val = shSScan[tid - off]; }
    workgroupBarrier();
    shSScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shSScan[tid - 1u], tid > 0u);
  for (var i = lo; i < hi; i++) {
    let cnt = atomicLoad(&shCounts[i]);
    shGrid[i] = vec2u(acc, cnt);
    atomicStore(&shCursors[i], acc);
    acc += cnt;
  }
  if (tid == 255u && shSScan[255] > u32(sb.opt.x)) {
    shMeta[2].w = 0.;
  }
}

@compute @workgroup_size(64)
fn csShFill(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(sb.uAx.w) || sb.opt.z < .5) { return; }
  let m0 = shMeta[0]; let m1 = shMeta[1]; let m2 = shMeta[2]; let m3 = shMeta[3];
  if (m2.w < .5) { return; }
  let t = shTmp[i];
  let zHiQ = u32(clamp(ceil((t.w - m3.x) * m3.y), 0., 65535.));
  let packed = (zHiQ << 16u) | (i & 0xffffu);
  let G = i32(m2.z); let maxRefs = u32(sb.opt.x);
  let cellU = 1. / m2.x; let cellV = 1. / m2.y; let r2 = t.z * t.z;
  let x0 = clamp(i32(floor((t.x - t.z - m0.w) * m2.x)), 0, G - 1);
  let x1 = clamp(i32(floor((t.x + t.z - m0.w) * m2.x)), 0, G - 1);
  let y0 = clamp(i32(floor((t.y - t.z - m1.w) * m2.y)), 0, G - 1);
  let y1 = clamp(i32(floor((t.y + t.z - m1.w) * m2.y)), 0, G - 1);
  for (var y = y0; y <= y1; y++) {
    let by0 = m1.w + f32(y) * cellV; let dy = t.y - clamp(t.y, by0, by0 + cellV);
    let dy2 = dy * dy; if (dy2 > r2) { continue; }
    let row = y * G;
    for (var x = x0; x <= x1; x++) {
      let bx0 = m0.w + f32(x) * cellU; let dx = t.x - clamp(t.x, bx0, bx0 + cellU);
      if (dx * dx + dy2 <= r2) {
        let slot = atomicAdd(&shCursors[u32(row + x)], 1u);
        if (slot < maxRefs) { shList[slot] = packed; }
      }
    }
  }
}
`;


// ============================================================================
// Morphing triangle opponents (GPU re-mesh + GPU hull GJK/EPA + vertex-blended)
// ============================================================================
export const SHADER_TRI_REMESH = (S, useTex = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> ru: vec4u; // x: nBodies, y: V, z: pad, w: pad
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(3) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}
@group(0) @binding(4) var<storage, read> icoDirs: array<vec4f>;
@group(0) @binding(5) var<storage, read> vAdj: array<u32>;
@group(0) @binding(6) var<storage, read_write> meshPos: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> meshNor: array<vec4f>;
` + GPU_PHYS_MAPS_WGSL(useTex) + /* wgsl */`

@compute @workgroup_size(64)
fn csTriPos(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let V = ru.y;
  if (idx >= ru.x * V) { return; }
  let bi = idx / V;
  let vi = idx - bi * V;
  let P = parts[bi];
  let d = icoDirs[vi].xyz;
  meshPos[idx] = vec4f(supPart(P, d), 0.);
}

@compute @workgroup_size(64)
fn csTriNor(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let V = ru.y;
  if (idx >= ru.x * V) { return; }
  let bi = idx / V;
  let vi = idx - bi * V;
  let base = bi * V;
  let p0 = meshPos[idx].xyz;
  var nSum = vec3f(0.);
  let adjOff = vi * 12u;
  for (var k = 0u; k < 6u; k++) {
    let a = vAdj[adjOff + k * 2u];
    if (a == 0xffffffffu) { break; }
    let b = vAdj[adjOff + k * 2u + 1u];
    nSum += cross(meshPos[base + a].xyz - p0, meshPos[base + b].xyz - p0);
  }
  let nl = length(nSum);
  meshNor[idx] = vec4f(select(icoDirs[vi].xyz, nSum / nl, nl > 1e-10), 0.);
}
`;

const GPU_PHYS_HULL_SUP_WGSL = (isVblend) => isVblend ? /* wgsl */`
fn supPartHull(pi: u32, P: Part, n: vec3f) -> vec3f {
  let V = hullV.x;
  let baseA = u32(P.a.y) * V;
  var bestDA = -1e30; var bestPA = vec3f(0.);
  for (var k = 0u; k < V; k++) {
    let p = hullPos[baseA + k].xyz;
    let d = dot(p, n);
    if (d > bestDA) { bestDA = d; bestPA = p; }
  }
  var x = bestPA * P.w.x;
  if (P.w.y > 0.) {
    let baseB = u32(P.a.z) * V;
    var bestDB = -1e30; var bestPB = vec3f(0.);
    for (var k = 0u; k < V; k++) {
      let p = hullPos[baseB + k].xyz;
      let d = dot(p, n);
      if (d > bestDB) { bestDB = d; bestPB = p; }
    }
    x += bestPB * P.w.y;
  }
  return x;
}
fn wsupPartHull(pi: u32, P: Part, origin: vec3f, d: vec3f) -> vec3f {
  let x = supPartHull(pi, P, normalize(vec3f(dot(P.m0.xyz, d), dot(P.m1.xyz, d), dot(P.m2.xyz, d))));
  return P.m0.xyz * x.x + P.m1.xyz * x.y + P.m2.xyz * x.z + (vec3f(P.m0.w, P.m1.w, P.m2.w) - origin);
}
` : /* wgsl */`
fn supPartHull(pi: u32, P: Part, n: vec3f) -> vec3f {
  let V = hullV.x;
  let base = pi * V;
  var bestD = -1e30; var bestP = vec3f(0.);
  for (var k = 0u; k < V; k++) {
    let p = hullPos[base + k].xyz;
    let d = dot(p, n);
    if (d > bestD) { bestD = d; bestP = p; }
  }
  return bestP;
}
fn wsupPartHull(pi: u32, P: Part, origin: vec3f, d: vec3f) -> vec3f {
  let x = supPartHull(pi, P, normalize(vec3f(dot(P.m0.xyz, d), dot(P.m1.xyz, d), dot(P.m2.xyz, d))));
  return P.m0.xyz * x.x + P.m1.xyz * x.y + P.m2.xyz * x.z + (vec3f(P.m0.w, P.m1.w, P.m2.w) - origin);
}
`;

export const SHADER_PHYS_HULL_GRID_BROAD = (S, isVblend = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
const GRID_G = 16i;
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> hullPos: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<uniform> hullV: vec4u;
@group(0) @binding(11) var<storage, read> gridPosR: array<vec4f>;
` + GPU_PHYS_HULL_SUP_WGSL(isVblend) + /* wgsl */`

fn gridCellSize() -> f32 {
  let maxR = bitcast<f32>(atomicLoad(&cnts[3]));
  return max(max(2. * maxR + MARGIN + 1e-3, (2. * u.half) / f32(GRID_G)), 0.5);
}
fn bodyCell(p: vec3f, cs: f32) -> vec3i {
  let o = vec3f(-u.half, 0., -u.half);
  return clamp(vec3i(floor((p - o) / cs)), vec3i(0), vec3i(GRID_G - 1));
}

@compute @workgroup_size(64)
fn csGridBroad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = u32(u.nBodies);
  if (i >= n) { return; }
  let P = parts[i];
  let pi = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ri = P.a.x;
  let asleepI = P.col.w > .5;
  let H = u.half;
  if (!asleepI) {
    var wN = array<vec3f, 5>(vec3f(0.,1.,0.), vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
    var wD = array<f32, 5>(0., -H, -H, -H, -H);
    var tilts = array<vec2f, 4>(vec2f(.04, 0.), vec2f(-.04, 0.), vec2f(0., .04), vec2f(0., -.04));
    let maxC = u32(u.maxContacts);
    for (var wi = 0; wi < 5; wi++) {
      let wn = wN[wi]; let wd = wD[wi];
      if (dot(pi, wn) - ri > wd + MARGIN) { continue; }
      let down = -wn;
      let pt0 = wsupPartHull(i, P, vec3f(0.), down);
      if (wd - dot(pt0, wn) <= -MARGIN - .04) { continue; }
      let e1 = normalize(cross(down, select(vec3f(1.,0.,0.), vec3f(0.,1.,0.), abs(down.x) > .7)));
      let e2 = cross(down, e1);
      for (var ti = 0; ti < 4; ti++) {
        let dir = normalize(down + e1 * tilts[ti].x + e2 * tilts[ti].y);
        let pt = wsupPartHull(i, P, vec3f(0.), dir);
        let depth = wd - dot(pt, wn);
        if (depth > -MARGIN) {
          let slot = atomicAdd(&cnts[2], 1u);
          if (slot < maxC) { contacts[slot] = Contact(-1, i32(i), depth, 0., vec4f(wn, 0.), vec4f(pt, 0.)); }
        }
      }
    }
  }
  let cs = gridCellSize();
  let c0 = bodyCell(pi, cs);
  let lo = max(c0 - vec3i(1), vec3i(0));
  let hi = min(c0 + vec3i(1), vec3i(GRID_G - 1));
  let maxP = u32(u.maxPairs);
  for (var cz = lo.z; cz <= hi.z; cz++) {
    for (var cy = lo.y; cy <= hi.y; cy++) {
      let row = (cz * GRID_G + cy) * GRID_G;
      for (var cx = lo.x; cx <= hi.x; cx++) {
        let cell = gridCells[u32(row + cx)];
        let end = cell.x + cell.y;
        for (var t = cell.x; t < end; t++) {
          let j = gridIdx[t];
          if (j <= i) { continue; }
          let pr = gridPosR[t];
          if (asleepI && pr.w < 0.) { continue; }
          let d = pi - pr.xyz;
          let r = ri + abs(pr.w) + MARGIN;
          if (dot(d, d) <= r * r) {
            let slot = atomicAdd(&cnts[0], 1u);
            if (slot < maxP) { pairs[slot] = vec2u(i, j); }
          }
        }
      }
    }
  }
}
`;

export const SHADER_PHYS_HULL_GJK = (S, isVblend = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> hullPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> jobs: array<EpaJob>;
@group(0) @binding(5) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(6) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> hullV: vec4u;
` + GPU_PHYS_HULL_SUP_WGSL(isVblend) + /* wgsl */`

var<private> gs: array<V, 4>; var<private> gl: vec4f; var<private> gn: i32;
fn mkPair(ia: u32, PA: Part, ib: u32, PB: Part, origin: vec3f, d: vec3f) -> V {
  let a = wsupPartHull(ia, PA, origin, d);
  return V(a - wsupPartHull(ib, PB, origin, -d), a);
}
fn reduceS() -> bool {
  var l = vec4f(1., 0., 0., 0.);
  if (gn == 2) { let ab = gs[1].p - gs[0].p; let t = clamp(-dot(gs[0].p, ab) / max(dot(ab, ab), 1e-20), 0., 1.); l = vec4f(1. - t, t, 0., 0.); }
  if (gn == 3) { l = vec4f(closestTri(gs[0].p, gs[1].p, gs[2].p), 0.); }
  if (gn == 4) {
    var idx = array<vec4i, 4>(vec4i(0,1,2,3), vec4i(0,3,1,2), vec4i(0,2,3,1), vec4i(1,3,2,0));
    var best = 1e30; var bf = vec3i(0); var bl = vec3f(0.); var any = false;
    for (var f = 0; f < 4; f++) {
      let q = idx[f]; let a = gs[q.x].p; let n = cross(gs[q.y].p - a, gs[q.z].p - a); let side = dot(n, gs[q.w].p - a); let o = -dot(n, a);
      if (side * o > 0. && abs(side) > 1e-10) { continue; }
      let lf = closestTri(a, gs[q.y].p, gs[q.z].p); let v = a * lf.x + gs[q.y].p * lf.y + gs[q.z].p * lf.z; let d = dot(v, v);
      if (d < best) { best = d; bf = q.xyz; bl = lf; any = true; }
    }
    if (!any) { return false; }
    let t = array<V, 3>(gs[bf.x], gs[bf.y], gs[bf.z]); gs[0] = t[0]; gs[1] = t[1]; gs[2] = t[2]; gn = 3; l = vec4f(bl, 0.);
  }
  var k = 0; var kl = vec4f(0.);
  for (var i = 0; i < gn; i++) { if (l[i] > 1e-7) { gs[k] = gs[i]; kl[k] = l[i]; k++; } }
  gn = k; gl = kl; return true;
}
fn combP() -> vec3f { var o = vec3f(0.); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].p; } return o; }
fn combA() -> vec3f { var o = vec3f(0.); for (var i = 0; i < gn; i++) { o += gl[i] * gs[i].a; } return o; }
fn enqueueEpa(ia: u32, ib: u32) {
  let slot = atomicAdd(&cnts[1], 1u);
  if (slot < u32(u.maxPairs)) {
    jobs[slot] = EpaJob(ia, ib, u32(gn), 0u, vec4f(gs[0].p,0.), vec4f(gs[0].a,0.), vec4f(gs[1].p,0.), vec4f(gs[1].a,0.), vec4f(gs[2].p,0.), vec4f(gs[2].a,0.), vec4f(gs[3].p,0.), vec4f(gs[3].a,0.));
  }
}

@compute @workgroup_size(64)
fn csPhysGjk(@builtin(global_invocation_id) id: vec3u) {
  let pid = id.x;
  if (pid >= atomicLoad(&cnts[0]) || pid >= u32(u.maxPairs)) { return; }
  let pr = pairs[pid]; let ia = pr.x; let ib = pr.y;
  let PA = parts[ia]; let PB = parts[ib];
  let origin = vec3f(PA.m0.w, PA.m1.w, PA.m2.w);
  var v = origin - vec3f(PB.m0.w, PB.m1.w, PB.m2.w); if (dot(v, v) < 1e-12) { v = vec3f(1., 0., 0.); }
  let dir0 = normalize(v);
  gs[0] = mkPair(ia, PA, ib, PB, origin, -dir0);
  if (dot(gs[0].p, dir0) >= MARGIN) { return; }
  gn = 1; gl = vec4f(1., 0., 0., 0.); v = gs[0].p;
  for (var it = 0; it < 20; it++) {
    let d2 = dot(v, v); if (d2 < 1e-10) { break; }
    let w = mkPair(ia, PA, ib, PB, origin, -v / sqrt(d2));
    var done = d2 - dot(v, w.p) <= max(1e-6 * d2, 1e-10);
    for (var i = 0; i < gn; i++) { if (distance(gs[i].p, w.p) < 1e-6) { done = true; } }
    if (!done) {
      let keepS = gs; let keepN = gn; let keepL = gl;
      gs[gn] = w; gn++;
      if (!reduceS()) { enqueueEpa(ia, ib); return; }
      let r = combP(); if (dot(r, r) < d2 * (1. - 1e-6)) { v = r; continue; }
      gs = keepS; gn = keepN; gl = keepL;
    }
    if (dot(v, w.p) <= 0.) { break; }
    let sep = sqrt(d2);
    if (sep < MARGIN) {
      let pa = combA() + origin; let pb = pa - v;
      let slot = atomicAdd(&cnts[2], 1u);
      if (slot < u32(u.maxContacts)) {
        contacts[slot] = Contact(i32(ia), i32(ib), -sep, 0., vec4f(-v / sep, 0.), vec4f(.5 * (pa + pb), 0.));
      }
    }
    return;
  }
  enqueueEpa(ia, ib);
}
`;

export const SHADER_PHYS_HULL_EPA = (S, isVblend = false) => GPU_PHYS_WGSL(S) + /* wgsl */`
@group(0) @binding(0) var<uniform> u: PhysU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> hullPos: array<vec4f>;
@group(0) @binding(3) var<storage, read> jobs: array<EpaJob>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> cnts: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> hullV: vec4u;
` + GPU_PHYS_HULL_SUP_WGSL(isVblend) + /* wgsl */`

struct Face { ijk: u32, d: f32, n: vec3f };
var<private> ev: array<V, 24>; var<private> ef: array<Face, 44>; var<private> ee: array<u32, 36>;
fn mkPair(ia: u32, PA: Part, ib: u32, PB: Part, origin: vec3f, d: vec3f) -> V {
  let a = wsupPartHull(ia, PA, origin, d);
  return V(a - wsupPartHull(ib, PB, origin, -d), a);
}
fn span(gn: i32) -> f32 {
  if (gn == 2) { return length(ev[1].p - ev[0].p); }
  if (gn == 3) { return length(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); }
  if (gn == 4) { return abs(dot(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p), ev[3].p - ev[0].p)); }
  return 1.;
}
fn addFace(nf: ptr<function, u32>, i: u32, j0: u32, k0: u32, inside: vec3f) {
  var j = j0; var k = k0; var n = cross(ev[j].p - ev[i].p, ev[k].p - ev[i].p); let l = length(n); if (l < 1e-9 || *nf >= 44u) { return; }
  n /= l; if (dot(n, ev[i].p - inside) < 0.) { n = -n; j = k0; k = j0; }
  ef[*nf] = Face(i | (j << 8u) | (k << 16u), dot(n, ev[i].p), n); *nf += 1u;
}

@compute @workgroup_size(64)
fn csPhysEpa(@builtin(global_invocation_id) id: vec3u) {
  let epaN = atomicLoad(&cnts[1]);
  if (id.x >= epaN || id.x >= u32(u.maxPairs)) { return; }
  let job = jobs[id.x]; let PA = parts[job.ia]; let PB = parts[job.ib];
  let origin = vec3f(PA.m0.w, PA.m1.w, PA.m2.w);
  ev[0] = V(job.p0.xyz, job.a0.xyz); ev[1] = V(job.p1.xyz, job.a1.xyz); ev[2] = V(job.p2.xyz, job.a2.xyz); ev[3] = V(job.p3.xyz, job.a3.xyz);
  var gn = i32(job.gn);
  var dirs = array<vec3f, 8>(vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,1.,0.), vec3f(0.,-1.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.), vec3f(.577), vec3f(-.577));
  loop { if (gn <= 1 || span(gn) >= 1e-7) { break; } gn--; }
  for (var k = 0; k < 24 && gn < 4; k++) {
    var d = dirs[k % 8];
    if (gn == 3) { d = normalize(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); if ((k & 1) == 1) { d = -d; } }
    ev[gn] = mkPair(job.ia, PA, job.ib, PB, origin, d); gn++; if (span(gn) < 1e-7) { gn--; }
  }
  if (gn < 4) { return; }
  let inside = (ev[0].p + ev[1].p + ev[2].p + ev[3].p) * .25;
  var nv = 4u; var nf = 0u; addFace(&nf, 0u, 1u, 2u, inside); addFace(&nf, 0u, 3u, 1u, inside); addFace(&nf, 0u, 2u, 3u, inside); addFace(&nf, 1u, 3u, 2u, inside);
  var best: Face;
  for (var steps = 0; steps < 20 && nv < 23u; steps++) {
    best = ef[0]; for (var f = 1u; f < nf; f++) { if (ef[f].d < best.d) { best = ef[f]; } }
    let w = mkPair(job.ia, PA, job.ib, PB, origin, best.n); if (dot(w.p, best.n) - best.d < 5e-4) { break; }
    ev[nv] = w; var ne = 0u; var keep = 0u;
    for (var f = 0u; f < nf; f++) {
      let F = ef[f]; let fi = F.ijk & 255u; let fj = (F.ijk >> 8u) & 255u; let fk = (F.ijk >> 16u) & 255u;
      if (dot(F.n, w.p - ev[fi].p) > 1e-7) {
        var ed = array<vec2u, 3>(vec2u(fi, fj), vec2u(fj, fk), vec2u(fk, fi));
        for (var e = 0; e < 3; e++) {
          let rev = ed[e].y | (ed[e].x << 8u); let fwd = ed[e].x | (ed[e].y << 8u);
          var found = false;
          for (var g = 0u; g < ne; g++) { if (ee[g] == rev) { ee[g] = ee[ne - 1u]; ne--; found = true; break; } }
          if (!found && ne < 36u) { ee[ne] = fwd; ne++; }
        }
      } else { ef[keep] = F; keep++; }
    }
    nf = keep; for (var g = 0u; g < ne; g++) { addFace(&nf, ee[g] & 255u, (ee[g] >> 8u) & 255u, nv, inside); }
    nv++; if (nf == 0u) { break; }
  }
  let bi = best.ijk & 255u; let bj = (best.ijk >> 8u) & 255u; let bk = (best.ijk >> 16u) & 255u;
  let a = ev[bi]; let b = ev[bj]; let c = ev[bk]; let l = closestTri(a.p, b.p, c.p);
  let pa = a.a * l.x + b.a * l.y + c.a * l.z + origin;
  let p = a.p * l.x + b.p * l.y + c.p * l.z;
  let pb = pa - p;
  let slot = atomicAdd(&cnts[2], 1u);
  if (slot < u32(u.maxContacts)) {
    contacts[slot] = Contact(i32(job.ia), i32(job.ib), max(best.d, 0.), 0., vec4f(best.n, 0.), vec4f(.5 * (pa + pb), 0.));
  }
}
`;

// Direct forward triangle renderer + orthographic 1024^2 shadow map for fair triangle opponent timing (both remesh and vblend).
export const SHADER_TRI_RENDER = (isVblend = false) => /* wgsl */`
struct TriU {
  pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f,
  view: vec4f,   // w, h, nBodies, shadowOn
  sun: vec4f,    // sunX, sunY, sunZ, HALF
  shU: vec4f,    // lightRight.xyz, invHalf
  shV: vec4f,    // lightUp.xyz, invHalf
  shL: vec4f,    // lightDir.xyz, invDepthSpan
  shOpt: vec4f,  // softAmp, V, centerY, shRes
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };

@group(0) @binding(0) var<uniform> u: TriU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> posBuf: array<vec4f>;
@group(0) @binding(3) var<storage, read> norBuf: array<vec4f>;
@group(0) @binding(4) var shTex: texture_depth_2d;

fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 100. / 99.9, z);
}
fn worldPosNor(bi: u32, vi: u32) -> array<vec3f, 2> {
  let P = parts[bi];
  let V = u32(u.shOpt.y);
  ${isVblend ? `let iA = u32(P.a.y) * V + vi;
  var lp = posBuf[iA].xyz * P.w.x;
  var ln = norBuf[iA].xyz * P.w.x;
  if (P.w.y > 0.) {
    let iB = u32(P.a.z) * V + vi;
    lp += posBuf[iB].xyz * P.w.y;
    ln += norBuf[iB].xyz * P.w.y;
  }
  ln = normalize(ln + vec3f(1e-9));` : `let idx = bi * V + vi;
  let lp = posBuf[idx].xyz;
  let ln = norBuf[idx].xyz;`}
  let wp = P.m0.xyz * lp.x + P.m1.xyz * lp.y + P.m2.xyz * lp.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  let wn = normalize(P.m0.xyz * ln.x + P.m1.xyz * ln.y + P.m2.xyz * ln.z);
  return array<vec3f, 2>(wp, wn);
}

@vertex fn vsShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let pn = worldPosNor(bi, vi);
  let rel = pn[0] - vec3f(0., u.shOpt.z, 0.);
  let lx = dot(rel, u.shU.xyz) * u.shU.w;
  let ly = dot(rel, u.shV.xyz) * u.shV.w;
  let lz = clamp(.5 - dot(rel, u.shL.xyz) * u.shL.w, 0., 1.);
  return vec4f(lx, ly, lz, 1.);
}

fn sampleSh(p: vec3f, n: vec3f) -> f32 {
  if (u.view.w < .5) { return 1.; }
  let rel = (p + n * .018) - vec3f(0., u.shOpt.z, 0.);
  let lx = dot(rel, u.shU.xyz) * u.shU.w;
  let ly = dot(rel, u.shV.xyz) * u.shV.w;
  let lz = .5 - dot(rel, u.shL.xyz) * u.shL.w;
  if (abs(lx) >= .99 || abs(ly) >= .99 || lz <= 0. || lz >= 1.) { return 1.; }
  let res = i32(u.shOpt.w);
  let uv = vec2f(lx * .5 + .5, .5 - ly * .5) * f32(res);
  let amp = u.shOpt.x;
  if (amp <= 0.) {
    let tc = clamp(vec2i(floor(uv)), vec2i(0), vec2i(res - 1));
    return select(0., 1., lz <= textureLoad(shTex, tc, 0) + 2e-3);
  }
  let rad = clamp(amp * 36., 1., 6.);
  var vis = 0.;
  for (var i = 0; i < 9; i++) {
    let a = f32(i) * 2.39996;
    let r = sqrt((f32(i) + .5) / 9.) * rad;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * r)), vec2i(0), vec2i(res - 1));
    vis += select(0., 1., lz <= textureLoad(shTex, tc, 0) + 2.5e-3);
  }
  return vis / 9.;
}

struct VOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) @interpolate(flat) col: vec3f };
@vertex fn vsMain(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> VOut {
  let pn = worldPosNor(bi, vi);
  var o: VOut; o.clip = proj(pn[0]); o.wp = pn[0]; o.wn = pn[1]; o.col = parts[bi].col.rgb; return o;
}
@fragment fn fsMain(v: VOut) -> @location(0) vec4f {
  let n = normalize(v.wn);
  let L = normalize(u.sun.xyz);
  let rd = normalize(v.wp - u.pos.xyz);
  var sun = max(dot(n, L), 0.);
  if (sun > 0.) { sun *= sampleSh(v.wp, n); }
  let gloss = .35;
  let spec = pow(max(dot(n, normalize(L - rd)), 0.), 20. + 180. * gloss) * gloss * 1.6;
  let col = v.col * (sun * vec3f(1.25, 1.18, 1.05) + (.3 + .25 * n.y) * vec3f(.5, .58, .7)) + sun * spec;
  let d = fract(52.9829189 * fract(dot(v.clip.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(pow(col / (1. + .25 * col), vec3f(1. / 2.2)) + d / 255., 1.);
}

fn sky(d: vec3f) -> vec3f { return mix(vec3f(.62, .66, .7), vec3f(.2, .33, .55), clamp(d.y * 1.4 + .15, 0., 1.)); }
@vertex fn vsFloor(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., .999999, 1.);
}
@fragment fn fsFloor(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let uv = (frag.xy / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  let ro = u.pos.xyz;
  let rd = normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
  var col = sky(rd);
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd; let n = vec3f(0., 1., 0.);
    let L = normalize(u.sun.xyz);
    let ch = (floor(p.x) + floor(p.z)) - 2. * floor((floor(p.x) + floor(p.z)) * .5);
    var alb = mix(vec3f(.36, .37, .38), vec3f(.44, .45, .46), ch);
    if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= .55; }
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= sampleSh(p, n); }
    let gloss = .05;
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 20. + 180. * gloss) * gloss * 1.6;
    col = alb * (sun * vec3f(1.25, 1.18, 1.05) + (.3 + .25 * n.y) * vec3f(.5, .58, .7)) + sun * spec;
  }
  let d = fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(pow(col / (1. + .25 * col), vec3f(1. / 2.2)) + d / 255., 1.);
}
`;
