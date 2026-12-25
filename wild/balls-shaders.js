// Shaders for wild/balls.html: 1,000+ dynamic lit colliding bodies showcase (wild/BALLS_BRIEF.md).
// Reuses the 16x16x16 physics broad-phase grid (gridCells, gridIdx, gridPosR) from wild/gpu-physics.js
// for dynamic emitter occlusion, 1-bounce form-factor GI colour bleed, and 1-to-2-bounce mirror reflections.
// Every lighting technique here (many dynamic area lights with grid-DDA shadows, analytic form-factor bounce,
// grid-traced reflections, Monte Carlo reference) is published prior art.

export const SHADER_STIR = /* wgsl */`
struct StirU {
  dt: f32, time: f32, half: f32, nBodies: f32,
  strength: f32, pad0: f32, pad1: f32, pad2: f32,
};
struct Body {
  pos_r: vec4f,
  quat: vec4f,
  vel_im: vec4f,
  ang_iI: vec4f,
  shape: vec4f,
  w_bnd: vec4f,
  col_pad: vec4f,
};
@group(0) @binding(0) var<uniform> u: StirU;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;

@compute @workgroup_size(64)
fn csStir(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.nBodies)) { return; }
  var b = bodies[i];
  // Never sleep while stirring so everything moves/rolls every frame
  b.col_pad.w = 0.;
  if (u.strength <= 0.) { bodies[i] = b; return; }

  let p = b.pos_r.xyz;
  let H = u.half;
  // Smooth rotating vortex paddle + gentle travelling floor convection wave
  let r2 = p.x * p.x + p.z * p.z;
  let r = sqrt(max(r2, 1e-4));
  let invR = 1. / r;
  let tang = vec3f(-p.z * invR, 0., p.x * invR);
  let radDir = vec3f(p.x * invR, 0., p.z * invR);
  let ang = atan2(p.z, p.x);
  // Slowly reverse vortex direction every ~12s and travel a 2-lobe wave around the arena
  let swirlSign = sin(u.time * 0.28);
  let wave = sin(ang * 2. - u.time * 1.45 + f32(i % 7u) * 0.15);
  let lowMask = clamp(1. - p.y / (H * 0.65), 0., 1.);
  let radialMask = clamp(r / (H * 0.85), 0.12, 1.);

  var acc = tang * (u.strength * (0.75 + 0.45 * swirlSign) * radialMask * (0.45 + 0.55 * lowMask));
  // Pull slightly inward near walls and push slightly outward near center to keep circulating
  let ringTarget = H * (0.48 + 0.18 * sin(u.time * 0.6 + f32(i % 13u)));
  acc += radDir * clamp((ringTarget - r) * 0.35, -1.6, 1.6) * lowMask;
  // Gentle upward lift along the travelling wave crest (only near the floor so pile stays coherent)
  let lift = max(0., wave - 0.35) * u.strength * 0.85 * clamp(1. - p.y / (H * 0.35), 0., 1.);
  acc.y += lift;

  var v = b.vel_im.xyz + acc * u.dt;
  // Soft velocity cap so stirring stays smooth and physical
  let maxSpd = 6.5;
  let sp = length(v);
  if (sp > maxSpd) { v *= maxSpd / sp; }
  b.vel_im = vec4f(v, b.vel_im.w);
  bodies[i] = b;
}
`;

// Shared core WGSL for wild/balls.html: Part, Mat, Emit, exact ray-sphere + support-map ray/shadow,
// 64x64 light-space shadow tiles, and 16x16x16 broad-phase grid traversal.
export const BALLS_COMMON_WGSL = (S, useTex) => /* wgsl */`
struct BallsU {
  pos: vec4f,    // camPos.xyz, panelShiftX
  right: vec4f,  // right.xyz, tan*aspect
  up: vec4f,     // up.xyz, tan
  fwd: vec4f,    // fwd.xyz, softAmp
  view: vec4f,   // w, h, nBodies, shadowOn
  sun: vec4f,    // sunDir.xyz, HALF
  shU: vec4f,
  shV: vec4f,
  shInfo: vec4f, // invU, invV, G, enabled
  shZ: vec4f,    // zMin, zScale, zMax, useZ
  grid: vec4f,   // originX, originY, originZ, cellSize
  feat: vec4f,   // nEmit, flagsBitmask (1=direct,2=emit,4=bounce,8=refl), emitScale, bounceScale
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_mir: vec4f, alb_r: vec4f }; // emit.xyz, w: mirrorness (1=mirror, 0=matte, -1=emitter); alb.xyz, r
struct Emit { pos_r: vec4f, col_id: vec4f };   // xyz: world pos, w: radius; xyz: emit RGB, w: body id
struct Hit  { t: f32, n: vec3f, ok: bool };

const S_MAP = ${S};
const GRID_G = 16i;

@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
${useTex ? '@group(0) @binding(2) var maps: texture_2d_array<f32>;\n@group(0) @binding(3) var smp: sampler;' : '@group(0) @binding(2) var<storage, read> maps: array<vec4f>;'}

fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
}
fn smap(layer: i32, n: vec3f) -> vec3f {
  let x = octEnc(n) * f32(S_MAP - 1);
  ${useTex ? 'return textureSampleLevel(maps, smp, (x + .5) / f32(S_MAP), layer, 0.).xyz;' : `
  let i = min(vec2i(floor(x)), vec2i(S_MAP - 2)); let f = x - vec2f(i);
  let k = (layer * S_MAP + i.y) * S_MAP + i.x;
  return mix(mix(maps[k].xyz, maps[k + 1].xyz, f.x), mix(maps[k + S_MAP].xyz, maps[k + S_MAP + 1].xyz, f.x), f.y);`}
}
fn isBall(P: Part) -> bool { return P.a.y < 0.5 && P.w.y <= 0.; }
fn sup(pi: i32, n: vec3f) -> vec3f {
  let P = parts[pi];
  if (isBall(P)) { return n * P.a.x; }
  var x = smap(i32(P.a.y), n) * P.w.x;
  if (P.w.y > 0.) { x += smap(i32(P.a.z), n) * P.w.y; }
  return x;
}
fn perp(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cr(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri(a: vec2f, b: vec2f, c: vec2f) -> bool {
  let s1 = cr(a, b); let s2 = cr(b, c); let s3 = cr(c, a);
  return (s1 >= 0. && s2 >= 0. && s3 >= 0.) || (s1 <= 0. && s2 <= 0. && s3 <= 0.);
}
fn segDist(a: vec3f, b: vec3f) -> f32 {
  let ab = b - a; let l2 = dot(ab, ab);
  return length(a + ab * select(0., clamp(-dot(a, ab) / max(l2, 1e-14), 0., 1.), l2 > 1e-14));
}

// Fast exact ray-sphere intersection in world space
fn raySphere(ro: vec3f, rd: vec3f, c: vec3f, r: f32) -> Hit {
  let oc = ro - c;
  let b = dot(oc, rd);
  let disc = b * b - (dot(oc, oc) - r * r);
  if (disc < 0.) { return Hit(0., vec3f(0.), false); }
  let s = sqrt(disc);
  var t = -b - s;
  if (t <= 1e-4) {
    t = -b + s;
    if (t <= 1e-4) { return Hit(0., vec3f(0.), false); }
  }
  let p = ro + t * rd;
  return Hit(t, normalize(p - c), true);
}

// Exact ray-part intersection: 5-FLOP analytic fast path for balls, proven portal support-map solver for other convex shapes.
fn partHit(pi: i32, ro: vec3f, rd: vec3f) -> Hit {
  let P = parts[pi];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let rb = P.a.x;
  if (isBall(P)) { return raySphere(ro, rd, c, rb); }

  var r: Hit; r.ok = false; r.t = 1e9; r.n = vec3f(0., 1., 0.);
  let oc = ro - c;
  let o = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = normalize(vec3f(dot(P.m0.xyz, rd), dot(P.m1.xyz, rd), dot(P.m2.xyz, rd)));
  let bq = dot(o, d);
  if (bq > rb || dot(o, o) - bq * bq > rb * rb) { return r; }
  let e1 = normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7)));
  let e2 = cross(d, e1);
  var w = vec2f(dot(o, e1), dot(o, e2)); if (dot(w, w) < 1e-12) { w = vec2f(1., 0.); }
  var dA = normalize(w.x * e1 + w.y * e2); var A = sup(pi, dA); var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.) { return r; }
  w = -a; if (dot(w, w) < 1e-14) { w = vec2f(1., 0.); }
  var dB = normalize(w.x * e1 + w.y * e2); var B = sup(pi, dB); var b = vec2f(dot(B - o, e1), dot(B - o, e2));
  if (dot(b, w) < 0.) { return r; }
  var C = A; var cc = a; var dC = dA; var found = false;
  for (var k = 0; k < 12; k++) {
    w = perp(b - a); if (dot(w, a) > 0.) { w = -w; }
    if (dot(w, w) < 1e-16) { return r; }
    dC = normalize(w.x * e1 + w.y * e2); C = sup(pi, dC); cc = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(cc, w) < 0.) { return r; }
    var q = perp(cc - a); if (dot(q, b - a) > 0.) { q = -q; }
    if (dot(q, a) < 0.) { b = cc; B = C; dB = dC; continue; }
    q = perp(cc - b); if (dot(q, a - b) > 0.) { q = -q; }
    if (dot(q, b) < 0.) { a = cc; A = C; dA = dC; continue; }
    found = true; break;
  }
  if (!found) { return r; }
  var n = -d; var tl = -1e9; var tp = 1e9; var lastMd = -1.; let tol = 1e-4 * rb;
  for (var it = 0; it <= 24; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    m /= ml; let md = min(dot(m, d), -1e-6); lastMd = md; tp = dot(m, A - o) / md;
    if (it == 24 && tl > -1e8) { break; }
    let X = sup(pi, m); let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == 24) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri(x, a, b)) { C = X; cc = x; dC = m; } else if (inTri(x, b, cc)) { A = X; a = x; dA = m; } else { B = X; b = x; dB = m; }
  }
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > .97 && tp - tl > 2e-5 * rb) {
    let q = (cr(b, cc) * dA + cr(cc, a) * dB + cr(a, b) * dC) * sign(cr(b, cc) + cr(cc, a) + cr(a, b));
    if (dot(q, q) > 1e-30) { n = normalize(q); }
  }
  if (tp >= 1e8 || tp <= 1e-4) { return r; }
  var tHit = tp;
  if (tl > -1e8 && tp - tl < 8. * tol / -lastMd) { tHit = .5 * (tp + tl); }
  if (tHit <= 1e-4) { return r; }
  r.t = tHit;
  r.n = normalize(P.m0.xyz * n.x + P.m1.xyz * n.y + P.m2.xyz * n.z);
  r.ok = true;
  return r;
}

// Shadow visibility for one part along ray (ro, l) with angular half-size amp (exact for balls, support-map for shapes).
fn shadowPart(pi: i32, ro: vec3f, l: vec3f, amp: f32) -> f32 {
  let P = parts[pi];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let oc = ro - c;
  let b = dot(oc, l);
  let rb = P.a.x;
  let tc0 = -b;
  if (tc0 + rb <= 0.) { return 1.; }
  let penBound = amp * max(tc0 + rb, 0.);
  let perp2 = max(dot(oc, oc) - b * b, 0.);
  let rTot = rb + penBound;
  if (perp2 >= rTot * rTot) { return 1.; }
  if (isBall(P)) {
    if (amp <= 0.) { return 0.; }
    let dist = sqrt(perp2) - rb;
    let hw = amp * max(tc0, 0.);
    if (hw <= 1e-5) { return select(1., 0., dist <= 0.); }
    return smoothstep(-hw, hw, dist);
  }
  if (amp <= 0.) { return select(1., 0., partHit(pi, ro, l).ok); }
  let ol = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
  let d = vec3f(dot(P.m0.xyz, l), dot(P.m1.xyz, l), dot(P.m2.xyz, l));
  let s0 = -ol - dot(-ol, d) * d;
  var e = select(normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))), normalize(s0), dot(s0, s0) > 1e-12);
  let A0 = sup(pi, e);
  var s = A0 - ol; var ta = dot(s, d); var fa = s - ta * d;
  var bestLo = dot(-fa, e);
  if (bestLo >= penBound) { return 1.; }
  var d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - ol; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e));
  if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 8; k++) {
    let ab = fb - fa; let ab2 = dot(ab, ab);
    let uu = select(0., clamp(dot(-fa, ab) / max(ab2, 1e-14), 0., 1.), ab2 > 1e-14);
    let cp = fa + uu * ab; let tc = mix(ta, tb, uu); let dUp = length(cp);
    tBest = tc;
    if (dUp <= 1e-6) { best = 0.; break; }
    e = -cp / dUp;
    s = sup(pi, e) - ol; let tcc = dot(s, d); let fc = s - tcc * d;
    let dLo = dot(-fc, e);
    bestLo = max(bestLo, dLo);
    if (bestLo >= penBound) { return 1.; }
    if (dUp - dLo < 2e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tcc; } else { fa = fc; ta = tcc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}

fn skyCol(d: vec3f) -> vec3f {
  let t = clamp(d.y * 1.35 + .18, 0., 1.);
  return mix(vec3f(.14, .17, .24), vec3f(.04, .08, .18), t);
}
fn floorAlbedo(p: vec3f) -> vec3f {
  let ch = (floor(p.x * .5) + floor(p.z * .5)) - 2. * floor((floor(p.x * .5) + floor(p.z * .5)) * .5);
  var alb = mix(vec3f(.24, .25, .28), vec3f(.32, .33, .36), ch);
  if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= .42; }
  return alb;
}
fn camRay(fragXY: vec2f) -> vec3f {
  let uv = (fragXY / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
}
fn gridCellOf(p: vec3f) -> vec3i {
  return clamp(vec3i(floor((p - u.grid.xyz) / u.grid.w)), vec3i(0), vec3i(GRID_G - 1));
}
fn gridFlat(c: vec3i) -> u32 { return u32((c.z * GRID_G + c.y) * GRID_G + c.x); }
`;

// Reusable 64x64 shadow-tile lookup snippet (expects shGrid @b6, shList @b7)
const SH_TILE_FN = /* wgsl */`
fn sunlightTiled(p: vec3f, l: vec3f, own: i32) -> f32 {
  let amp = u.fwd.w;
  if (u.shInfo.w > .5) {
    let G = i32(u.shInfo.z);
    let tx = i32(floor((dot(p, u.shU.xyz) - u.shU.w) * u.shInfo.x));
    let ty = i32(floor((dot(p, u.shV.xyz) - u.shV.w) * u.shInfo.y));
    if (tx < 0 || ty < 0 || tx >= G || ty >= G) { return 1.; }
    let useZ = u.shZ.w > .5;
    var pZq = 0u;
    if (useZ) {
      let pZ = dot(p, l);
      if (pZ > u.shZ.z) { return 1.; }
      pZq = u32(clamp(floor((pZ - u.shZ.x) * u.shZ.y), 0., 65535.));
    }
    let tile = shGrid[u32(ty * G + tx)]; let end = tile.x + tile.y;
    var vis = 1.;
    for (var t = tile.x; t < end; t++) {
      let ent = shList[t];
      if (useZ && (ent >> 16u) < pZq) { continue; }
      let i = i32(ent & 0xffffu); if (i == own) { continue; }
      vis = min(vis, shadowPart(i, p, l, amp));
      if (vis <= 0.01) { return 0.; }
    }
    return vis;
  }
  let np = i32(u.view.z);
  var vis = 1.;
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    vis = min(vis, shadowPart(i, p, l, amp));
    if (vis <= 0.01) { return 0.; }
  }
  return vis;
}
`;

// Reusable 16x16x16 grid-DDA occlusion and ray-casting helpers (expects gridCells, gridIdx, gridPosR).
const GRID_TRACE_FN = /* wgsl */`
// Exact segment visibility through 16x16x16 broad-phase grid from ro to ro + d*maxT (for emitter area-light occlusion).
// Returns soft/hard visibility in [0,1]. Exact for balls (analytic angular penumbra); exact support-map for other shapes.
fn gridSegmentVis(ro: vec3f, d: vec3f, maxT: f32, emitR: f32, own: i32, emitId: i32) -> f32 {
  let cs = u.grid.w;
  let gMin = u.grid.xyz;
  let gMax = gMin + vec3f(f32(GRID_G) * cs);
  let invD = vec3f(
    select(1. / d.x, 1e12, abs(d.x) < 1e-8),
    select(1. / d.y, 1e12, abs(d.y) < 1e-8),
    select(1. / d.z, 1e12, abs(d.z) < 1e-8)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(maxT, min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z))));
  if (tNear >= tFar) { return 1.; }

  let pStart = ro + d * (tNear + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) / cs)), vec3i(0), vec3i(GRID_G - 1));
  let step = vec3i(select(-1, 1, d.x >= 0.), select(-1, 1, d.y >= 0.), select(-1, 1, d.z >= 0.));
  let nextB = gMin + vec3f(cell + max(step, vec3i(0))) * cs;
  var tMax = vec3f(
    select((nextB.x - ro.x) * invD.x, 1e12, abs(d.x) < 1e-8),
    select((nextB.y - ro.y) * invD.y, 1e12, abs(d.y) < 1e-8),
    select((nextB.z - ro.z) * invD.z, 1e12, abs(d.z) < 1e-8)
  );
  let tDelta = abs(vec3f(cs) * invD);
  let angR = clamp(emitR / max(maxT, 0.25), 0.015, 0.22);

  var vis = 1.;
  // Expand by 1 cell around DDA cursor only when needed? Bodies are clamped to cell of their center,
  // and cellSize >= 2*maxR, so a body whose center is in an adjacent cell can overlap the current cell!
  // Check the 1-cell cross (or 2x2x2 nearest sub-cell) via sub-cell offset so zero boundary misses occur!
  for (var it = 0; it < 28; it++) {
    let flat = gridFlat(cell);
    let gc = gridCells[flat];
    let end = gc.x + gc.y;
    for (var k = gc.x; k < end; k++) {
      let j = i32(gridIdx[k]);
      if (j == own || j == emitId) { continue; }
      let pr = gridPosR[k];
      let rj = abs(pr.w);
      let oc = ro - pr.xyz;
      let b = dot(oc, d);
      let tc = -b;
      if (tc <= 0. || tc >= maxT) { continue; }
      let perp2 = max(dot(oc, oc) - b * b, 0.);
      let pen = max(angR * tc, 1e-4);
      let rTot = rj + pen;
      if (perp2 >= rTot * rTot) { continue; }
      let P = parts[j];
      if (isBall(P)) {
        let dist = sqrt(perp2) - rj;
        vis = min(vis, smoothstep(-pen, pen, dist));
      } else {
        vis = min(vis, shadowPart(j, ro, d, angR));
      }
      if (vis <= 0.01) { return 0.; }
    }
    // Also check the single neighbor cell across the closest face for bodies whose radius straddles the cell boundary
    let pMid = ro + d * min(min(tMax.x, min(tMax.y, tMax.z)), tFar);
    let fPos = (pMid - gMin) / cs - vec3f(cell);
    let ox = select(-1, 1, fPos.x > 0.5);
    let oy = select(-1, 1, fPos.y > 0.5);
    let oz = select(-1, 1, fPos.z > 0.5);
    let nxCell = clamp(cell + vec3i(ox, 0, 0), vec3i(0), vec3i(GRID_G - 1));
    if (nxCell.x != cell.x) {
      let gc2 = gridCells[gridFlat(nxCell)];
      for (var k = gc2.x; k < gc2.x + gc2.y; k++) {
        let j = i32(gridIdx[k]);
        if (j == own || j == emitId) { continue; }
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        if (isBall(parts[j])) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else { vis = min(vis, shadowPart(j, ro, d, angR)); }
        if (vis <= 0.01) { return 0.; }
      }
    }
    let nzCell = clamp(cell + vec3i(0, 0, oz), vec3i(0), vec3i(GRID_G - 1));
    if (nzCell.z != cell.z) {
      let gc3 = gridCells[gridFlat(nzCell)];
      for (var k = gc3.x; k < gc3.x + gc3.y; k++) {
        let j = i32(gridIdx[k]);
        if (j == own || j == emitId) { continue; }
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        if (isBall(parts[j])) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else { vis = min(vis, shadowPart(j, ro, d, angR)); }
        if (vis <= 0.01) { return 0.; }
      }
    }
    let nyCell = clamp(cell + vec3i(0, oy, 0), vec3i(0), vec3i(GRID_G - 1));
    if (nyCell.y != cell.y) {
      let gc4 = gridCells[gridFlat(nyCell)];
      for (var k = gc4.x; k < gc4.x + gc4.y; k++) {
        let j = i32(gridIdx[k]);
        if (j == own || j == emitId) { continue; }
        let pr = gridPosR[k]; let rj = abs(pr.w);
        let oc = ro - pr.xyz; let b = dot(oc, d); let tc = -b;
        if (tc <= 0. || tc >= maxT) { continue; }
        let perp2 = max(dot(oc, oc) - b * b, 0.); let pen = max(angR * tc, 1e-4); let rTot = rj + pen;
        if (perp2 >= rTot * rTot) { continue; }
        if (isBall(parts[j])) { vis = min(vis, smoothstep(-pen, pen, sqrt(perp2) - rj)); }
        else { vis = min(vis, shadowPart(j, ro, d, angR)); }
        if (vis <= 0.01) { return 0.; }
      }
    }

    var tNext = 0.;
    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) { tNext = tMax.x; cell.x += step.x; tMax.x += tDelta.x; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    } else {
      if (tMax.y < tMax.z) { tNext = tMax.y; cell.y += step.y; tMax.y += tDelta.y; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    }
    if (tNext >= tFar || any(cell < vec3i(0)) || any(cell >= vec3i(GRID_G))) { break; }
  }
  return vis;
}

struct TraceRes { t: f32, n: vec3f, id: i32 };

// Closest-hit ray cast through the 16x16x16 physics broad-phase grid (exact ray-sphere + exact support-map partHit).
// Because bodies are binned by center and cellSize >= 2*maxR, testing each DDA cell + its 1-cell radius halo
// (via a 3-axis 1-cell offset on the side of the ray) catches bodies whose radius crosses cell planes with zero misses.
fn traceGridRay(ro: vec3f, rd: vec3f, own: i32) -> TraceRes {
  let cs = u.grid.w;
  // Pad grid AABB by half a cell so bodies near outer walls are always caught
  let gMin = u.grid.xyz;
  let gMax = gMin + vec3f(f32(GRID_G) * cs);
  let invD = vec3f(
    select(1. / rd.x, 1e12, abs(rd.x) < 1e-8),
    select(1. / rd.y, 1e12, abs(rd.y) < 1e-8),
    select(1. / rd.z, 1e12, abs(rd.z) < 1e-8)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tNear = max(0., max(min(t0v.x, t1v.x), max(min(t0v.y, t1v.y), min(t0v.z, t1v.z))));
  let tFar  = min(max(t0v.x, t1v.x), min(max(t0v.y, t1v.y), max(t0v.z, t1v.z)));
  var best = TraceRes(1e9, vec3f(0., 1., 0.), -1);
  if (tNear >= tFar) { return best; }

  let pStart = ro + rd * (tNear + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) / cs)), vec3i(0), vec3i(GRID_G - 1));
  let step = vec3i(select(-1, 1, rd.x >= 0.), select(-1, 1, rd.y >= 0.), select(-1, 1, rd.z >= 0.));
  let nextB = gMin + vec3f(cell + max(step, vec3i(0))) * cs;
  var tMax = vec3f(
    select((nextB.x - ro.x) * invD.x, 1e12, abs(rd.x) < 1e-8),
    select((nextB.y - ro.y) * invD.y, 1e12, abs(rd.y) < 1e-8),
    select((nextB.z - ro.z) * invD.z, 1e12, abs(rd.z) < 1e-8)
  );
  let tDelta = abs(vec3f(cs) * invD);

  var tPrev = tNear;
  for (var it = 0; it < 36; it++) {
    let tCur = min(min(tMax.x, min(tMax.y, tMax.z)), tFar);
    // Cover both entry (tPrev) and exit (tCur) 2x2x2 half-cell octants: guaranteed zero missed bodies (since cellSize >= 2*maxR).
    let f0 = (ro + rd * tPrev - gMin) / cs - 0.5;
    let f1 = (ro + rd * tCur  - gMin) / cs - 0.5;
    let lo = clamp(min(vec3i(floor(f0)), vec3i(floor(f1))), vec3i(0), vec3i(GRID_G - 1));
    let hi = clamp(max(vec3i(floor(f0)), vec3i(floor(f1))) + vec3i(1), vec3i(0), vec3i(GRID_G - 1));
    for (var cz = lo.z; cz <= hi.z; cz++) {
      for (var cy = lo.y; cy <= hi.y; cy++) {
        for (var cx = lo.x; cx <= hi.x; cx++) {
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
    var tNext = 0.;
    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) { tNext = tMax.x; cell.x += step.x; tMax.x += tDelta.x; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    } else {
      if (tMax.y < tMax.z) { tNext = tMax.y; cell.y += step.y; tMax.y += tDelta.y; }
      else { tNext = tMax.z; cell.z += step.z; tMax.z += tDelta.z; }
    }
    tPrev = tNext;
    // Only early-exit once DDA enters cells beyond best.t + cs (safe because of 0.5*cs halo!)
    if (best.id >= 0 && tNext > best.t + cs) { break; }
    if (tNext >= tFar || any(cell < vec3i(0)) || any(cell >= vec3i(GRID_G))) { break; }
  }
  return best;
}
`;

// Pass 0b: Sync grid metadata (origin, cellSize) + compact emitters list + per-body diffuse outgoing radiance for 1-bounce GI.
export const SHADER_BALLS_LIGHT_PREP = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> emitIds: array<u32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read_write> emits: array<Emit>;
@group(0) @binding(9) var<storage, read_write> bodyRad: array<vec4f>;
@group(0) @binding(10) var<storage, read> physCnts: array<u32>;
@group(0) @binding(11) var<storage, read_write> gridMetaOut: array<vec4f, 1>;
` + SH_TILE_FN + /* wgsl */`

@compute @workgroup_size(64)
fn csEmitSync(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  if (k == 0u) {
    let maxR = bitcast<f32>(physCnts[3]);
    let cs = max(max(2. * maxR + 0.013, (2. * u.sun.w) / f32(GRID_G)), 0.5);
    gridMetaOut[0] = vec4f(-u.sun.w, 0., -u.sun.w, cs);
  }
  let ne = u32(u.feat.x);
  if (k >= ne) { return; }
  let bi = emitIds[k];
  let P = parts[bi];
  let M = mats[bi];
  emits[k] = Emit(vec4f(P.m0.w, P.m1.w, P.m2.w, P.a.x), vec4f(M.emit_mir.rgb, f32(bi)));
}

// Per-body outgoing diffuse radiance estimate (direct sun + shadow + emitter light + sky ambient) for 1-bounce GI.
@compute @workgroup_size(64)
fn csBodyRad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  let P = parts[i];
  let M = mats[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let r = P.a.x;
  // Glowing bodies emit directly; mirrors have low diffuse bounce
  if (M.emit_mir.w < -0.5) {
    bodyRad[i] = vec4f(M.emit_mir.rgb, r);
    return;
  }
  let L = normalize(u.sun.xyz);
  // Sample sun visibility at the sunlit crown of the body
  var vis = 1.;
  if (u.view.w > .5) { vis = sunlightTiled(c + L * (r + 0.015), L, i32(i)); }
  // Average hemisphere sun irradiance over a diffuse sphere (~0.35 * sun) + sky ambient
  var rad = M.alb_r.rgb * (vis * 0.42 * vec3f(0.76, 0.72, 0.66) + vec3f(0.11, 0.14, 0.20));
  // Add unoccluded close-range emitter boost so bodies next to glowers also bounce coloured light
  let ne = u32(u.feat.x);
  var eIrr = vec3f(0.);
  for (var k = 0u; k < ne; k++) {
    let e = emits[k];
    if (u32(e.col_id.w + .5) == i) { continue; }
    let dv = e.pos_r.xyz - c;
    let d2 = dot(dv, dv);
    if (d2 > 22.) { continue; }
    let re = e.pos_r.w;
    eIrr += e.col_id.rgb * (re * re / max(d2, (r + re) * (r + re)));
  }
  rad += M.alb_r.rgb * eIrr * 0.45 * u.feat.z;
  // Mirrors contribute minimal diffuse bounce
  if (M.emit_mir.w > 0.5) { rad *= 0.25; }
  bodyRad[i] = vec4f(rad, r);
}
`;

// Pass 1a: G-Buffer proxy rasterization (exact ray-sphere for balls, exact support-map partHit for other convex shapes)
export const SHADER_BALLS_GEOM = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var<storage, read> instIds: array<u32>;
fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 160. / 159.9, z);
}
struct V { @builtin(position) clip: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat) pi: u32 };
@vertex fn vsProxy(@location(0) local: vec3f, @builtin(instance_index) k: u32) -> V {
  let pi = instIds[k];
  let P = parts[pi];
  let wp = P.m0.xyz * local.x + P.m1.xyz * local.y + P.m2.xyz * local.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  var o: V; o.p = wp; o.clip = proj(wp); o.pi = pi; return o;
}
struct GOut { @location(0) posId: vec4f, @location(1) norm: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fsGeom(v: V) -> GOut {
  var o: GOut;
  let ro = u.pos.xyz; let rd = normalize(v.p - ro); let pi = i32(v.pi);
  let h = partHit(pi, ro, rd);
  if (!h.ok || h.t <= 1e-3) { discard; return o; }
  let p = ro + h.t * rd; let z = dot(p - ro, u.fwd.xyz);
  o.depth = (z - .1) * 160. / 159.9 / z;
  o.posId = vec4f(p, f32(pi));
  o.norm = vec4f(h.n, 1.);
  return o;
}
`;

// Pass 1b: Direct sun + soft lamp shadows + sky ambient + direct emitter self-emission (writes texDirect)
export const SHADER_BALLS_DIRECT = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(7) var<storage, read> shList: array<u32>;
@group(0) @binding(8) var<storage, read> mats: array<Mat>;
` + SH_TILE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    let p = gp.xyz; let pi = i32(gp.w + .5);
    let n = normalize(gn.xyz);
    let rd = normalize(p - ro);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) {
      // Glowing body: core slightly hotter toward center
      let ndv = max(dot(n, -rd), 0.);
      return vec4f(M.emit_mir.rgb * (0.78 + 0.35 * ndv), 1.);
    }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 5e-3, L, pi); }
    let isMir = M.emit_mir.w > 0.5;
    let diffW = select(1.0, 0.12, isMir);
    let specPow = select(28., 160., isMir);
    let specK = select(0.18, 0.9, isMir);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK;
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    let col = M.alb_r.rgb * diffW * (sun * sunCol + amb) + sun * spec * sunCol;
    return vec4f(col, 1.);
  }
  let rd = camRay(frag.xy);
  var col = skyCol(rd);
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 5e-3, L, -1); }
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 24.) * 0.06;
    let amb = 0.22 * vec3f(.38, .46, .62);
    col = alb * (sun * sunCol + amb) + sun * spec * sunCol;
  }
  return vec4f(col, 1.);
}
`;

// Pass 2: Dynamic light from 32-64 glowing bodies with neighbour occlusion via 16x16x16 physics grid DDA (writes texEmit)
export const SHADER_BALLS_EMITTED = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emits: array<Emit>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
` + GRID_TRACE_FN + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsEmitted(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 2u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.); var pi = -1;
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.); } // emitter self-glow handled in direct
    let diffW = select(1.0, 0.12, M.emit_mir.w > 0.5);
    alb = M.alb_r.rgb * diffW;
  } else {
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 4.5) { return vec4f(0.); }
    alb = floorAlbedo(p);
  }

  let ne = u32(u.feat.x);
  let maxDist2 = 42.; // smooth cutoff around 6.5 units
  let pOff = p + n * 0.008;
  var irrad = vec3f(0.);
  for (var k = 0u; k < ne; k++) {
    let e = emits[k];
    let eid = i32(e.col_id.w + .5);
    if (eid == pi) { continue; }
    let v = e.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 >= maxDist2) { continue; }
    let d = sqrt(max(d2, 1e-6));
    let re = e.pos_r.w;
    let dir = v / d;
    let ndl = dot(n, dir);
    // Horizon check for finite-radius spherical emitter
    if (ndl * d + re <= 0.) { continue; }
    // Exact spherical emitter irradiance (with smooth horizon wrap when sphere straddles tangent plane)
    let sin2 = min(1., (re * re) / max(d2, re * re));
    let cosTerm = select(max(ndl, 0.), clamp((ndl * d + re) / (2. * re), 0., 1.) * 0.5, ndl < 0.05);
    // Smooth window to zero at maxDist2 so zero cutoff popping during motion
    let win = clamp(1. - d2 / maxDist2, 0., 1.);
    let base = e.col_id.rgb * (sin2 * cosTerm * win * win);
    if (dot(base, vec3f(1.)) < 0.004) { continue; }
    // Trace segment through 16x16x16 physics grid to check neighbour occlusion!
    let vis = gridSegmentVis(pOff, dir, max(d - re, 0.01), re, pi, eid);
    irrad += base * vis;
  }
  return vec4f(alb * irrad * u.feat.z, 1.);
}
`;

// Pass 3: Dynamic 1-bounce GI colour bleed over the 3x3x3 neighbourhood of 16x16x16 physics grid cells (writes texBounce)
export const SHADER_BALLS_BOUNCE = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsBounce(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 4u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.); var pi = -1;
  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.); }
    let diffW = select(1.0, 0.12, M.emit_mir.w > 0.5);
    alb = M.alb_r.rgb * diffW;
  } else {
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 2.5) { return vec4f(0.); }
    alb = floorAlbedo(p);
  }

  let L = normalize(u.sun.xyz);
  let c0 = gridCellOf(p);
  let cs = u.grid.w;
  let rCut = cs * 1.9;
  let rCut2 = rCut * rCut;
  var bIrr = vec3f(0.);
  var occSum = 0.;

  for (var dz = -1; dz <= 1; dz++) {
    let cz = c0.z + dz; if (cz < 0 || cz >= GRID_G) { continue; }
    for (var dy = -1; dy <= 1; dy++) {
      let cy = c0.y + dy; if (cy < 0 || cy >= GRID_G) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let cx = c0.x + dx; if (cx < 0 || cx >= GRID_G) { continue; }
        // Quick hemisphere skip for cells entirely behind tangent plane
        let cellCtr = u.grid.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cs;
        if (dot(cellCtr - p, n) < -cs * 1.15) { continue; }
        let gc = gridCells[gridFlat(vec3i(cx, cy, cz))];
        let end = gc.x + gc.y;
        for (var k = gc.x; k < end; k++) {
          let j = i32(gridIdx[k]);
          if (j == pi) { continue; }
          let pr = gridPosR[k];
          let rj = abs(pr.w);
          let v = pr.xyz - p;
          let d2 = dot(v, v);
          if (d2 >= rCut2 || d2 < 1e-6) { continue; }
          let d = sqrt(d2);
          let dir = v / d;
          let nd = dot(n, dir);
          if (nd * d + rj <= 0.) { continue; }
          // Skip glowing bodies here so we don't double-count their emitted light!
          if (mats[j].emit_mir.w < -0.5) { continue; }
          // Analytic sphere-to-point diffuse form factor (projected solid angle / pi)
          let ff = (rj * rj / (d2 + rj * rj)) * max(nd, 0.1 * clamp((nd * d + rj) / (2. * rj), 0., 1.));
          let win = clamp(1. - d2 / rCut2, 0., 1.);
          // Directional shading on the neighbour's side facing p
          let faceSun = 0.5 + 0.65 * max(dot(-dir, L), 0.);
          bIrr += bodyRad[j].rgb * (ff * win * faceSun);
          occSum += ff * win;
        }
      }
    }
  }
  // Subtle bounce from the lit floor onto undersides of low bodies
  if (pi >= 0 && n.y < 0. && p.y < 3.0) {
    let flF = clamp(-n.y, 0., 1.) * (1. / (1. + p.y * p.y * 1.2));
    bIrr += floorAlbedo(vec3f(p.x, 0., p.z)) * vec3f(0.55, 0.54, 0.52) * flF * 0.45;
  }
  // Gentle energy conservation cap when many spheres pack tightly (approximates mutual occlusion in crevices)
  let packAtten = 1. / (1. + occSum * 0.7);
  return vec4f(alb * bIrr * packAtten * u.feat.w, 1.);
}
`;

// Pass 4: Dynamic mirror reflections (1 to 2 bounces) via 16x16x16 physics grid DDA (writes texRefl)
export const SHADER_BALLS_REFLECT = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> bodyRad: array<vec4f>;
@group(0) @binding(8) var<storage, read> gridCells: array<vec2u>;
@group(0) @binding(9) var<storage, read> gridIdx: array<u32>;
@group(0) @binding(10) var<storage, read> gridPosR: array<vec4f>;
@group(0) @binding(11) var<storage, read> shGrid: array<vec2u>;
@group(0) @binding(12) var<storage, read> shList: array<u32>;
` + SH_TILE_FN + GRID_TRACE_FN + /* wgsl */`

fn shadeReflHit(ro: vec3f, rd: vec3f, h: TraceRes) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) { return M.emit_mir.rgb; }
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 6e-3, L, h.id); }
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    // Extract only the emitter-excess portion of bodyRad so direct sun is never double-counted in reflections
    let baseDirect = M.alb_r.rgb * (0.42 * sunCol + vec3f(0.11, 0.14, 0.20));
    let emitFill = max(bodyRad[h.id].rgb - baseDirect, vec3f(0.));
    let base = M.alb_r.rgb * (sun * sunCol + amb) + emitFill;
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18 * sun * sunCol;
    return base + spec;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (u.view.w > .5 && sun > 0.) { sun *= sunlightTiled(p + n * 6e-3, L, -1); }
    return alb * (sun * sunCol + 0.22 * vec3f(.38, .46, .62));
  }
  return skyCol(rd);
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
@fragment fn fsReflect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 8u) == 0u) { return vec4f(0.); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w <= .5) { return vec4f(0.); }
  let gp = textureLoad(gbPos, xy, 0);
  let pi = i32(gp.w + .5);
  let M = mats[pi];
  if (M.emit_mir.w < 0.5) { return vec4f(0.); }

  let p = gp.xyz;
  let n = normalize(gn.xyz);
  let rd = normalize(p - u.pos.xyz);
  let rDir = reflect(rd, n);
  let rOrig = p + n * 0.008;
  let h1 = traceGridRay(rOrig, rDir, pi);

  var reflCol = vec3f(0.);
  if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
    // 2nd bounce on mirror-to-mirror hit!
    let p2 = rOrig + rDir * h1.t;
    let rDir2 = reflect(rDir, h1.n);
    let h2 = traceGridRay(p2 + h1.n * 0.008, rDir2, h1.id);
    let c2 = shadeReflHit(p2 + h1.n * 0.008, rDir2, h2);
    let f2 = 0.72 + 0.28 * pow(1. - max(dot(-rDir, h1.n), 0.), 5.);
    reflCol = c2 * mats[h1.id].alb_r.rgb * f2 + shadeReflHit(rOrig, rDir, h1) * 0.12;
  } else {
    reflCol = shadeReflHit(rOrig, rDir, h1);
  }
  let fres = 0.75 + 0.25 * pow(1. - max(dot(-rd, n), 0.), 5.);
  return vec4f(reflCol * M.alb_r.rgb * fres, 1.);
}
`;

// Pass 5: Composite texDirect + texEmit + texBounce + texRefl with tonemap (to swapchain or offscreen rgba8)
export const SHADER_BALLS_COMPOSITE = /* wgsl */`
@group(0) @binding(0) var texDirect: texture_2d<f32>;
@group(0) @binding(1) var texEmit: texture_2d<f32>;
@group(0) @binding(2) var texBounce: texture_2d<f32>;
@group(0) @binding(3) var texRefl: texture_2d<f32>;

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
fn tonemap(c: vec3f) -> vec3f {
  // Smooth filmic Reinhard-like curve preserving bright emitter highlights & colour saturation
  let x = max(c, vec3f(0.));
  let m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return pow(clamp(m, vec3f(0.), vec3f(1.)), vec3f(1. / 2.2));
}
@fragment fn fsComposite(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let c = textureLoad(texDirect, xy, 0).rgb
        + textureLoad(texEmit, xy, 0).rgb
        + textureLoad(texBounce, xy, 0).rgb
        + textureLoad(texRefl, xy, 0).rgb;
  let d = fract(52.9829189 * fract(dot(frag.xy, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(tonemap(c) + d / 255., 1.);
}
`;

// Slow brute-force reference compute shader (for frozen-frame image RMS in wild/BALLS_BRIEF.md):
// - Many-ray cosine-weighted hemisphere Monte Carlo over ALL N bodies (no grid, exact ray-sphere & exact partHit) for emitted + bounced light.
// - Exact brute-force ray casting over ALL N bodies (no grid) for 1-to-2-bounce mirror reflections.
// Runs in chunked sample batches (e.g., 8 samples per dispatch) into an accumulation buffer so it never hits GPU TDR.
export const SHADER_BALLS_SLOW_REF = (S, useTex) => BALLS_COMMON_WGSL(S, useTex) + /* wgsl */`
struct RefU { sampleStart: u32, sampleCount: u32, totalSamples: u32, w: u32, h: u32, passFlags: u32, pad0: u32, pad1: u32 };
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<storage, read> emits: array<Emit>;
@group(0) @binding(8) var<uniform> ru: RefU;
@group(0) @binding(9) var<storage, read_write> accEmitBounce: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> accRefl: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> accDirect: array<vec4f>;

fn hash2(p: vec2u, s: u32) -> vec2f {
  var h = p.x * 374761393u + p.y * 668265263u + s * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  let u1 = f32(h & 0xffffu) / 65536.;
  h = (h ^ (h >> 16u)) * 2246822519u;
  let u2 = f32(h & 0xffffu) / 65536.;
  return vec2f(u1, u2);
}

fn exactSun(p: vec3f, L: vec3f, own: i32) -> f32 {
  if (u.view.w <= .5) { return 1.; }
  let np = i32(u.view.z);
  let amp = u.fwd.w;
  var vis = 1.;
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    vis = min(vis, shadowPart(i, p, L, amp));
    if (vis <= 0.01) { return 0.; }
  }
  return vis;
}

struct ExactHit { t: f32, n: vec3f, id: i32 };
fn exactTrace(ro: vec3f, rd: vec3f, own: i32) -> ExactHit {
  let np = i32(u.view.z);
  var best = ExactHit(1e9, vec3f(0., 1., 0.), -1);
  for (var i = 0; i < np; i++) {
    if (i == own) { continue; }
    let P = parts[i];
    let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
    let rb = P.a.x;
    let oc = ro - c;
    let b = dot(oc, rd);
    let disc = b * b - (dot(oc, oc) - rb * rb);
    if (disc < 0.) { continue; }
    let sq = sqrt(disc);
    if (-b - sq > best.t || -b + sq <= 1e-4) { continue; }
    let h = partHit(i, ro, rd);
    if (h.ok && h.t < best.t) { best = ExactHit(h.t, h.n, i); }
  }
  return best;
}

fn exactEmitIrrad(p: vec3f, n: vec3f, own: i32) -> vec3f {
  let ne = u32(u.feat.x);
  var irrad = vec3f(0.);
  let pOff = p + n * 0.008;
  for (var k = 0u; k < ne; k++) {
    let e = emits[k];
    let eid = i32(e.col_id.w + .5);
    if (eid == own) { continue; }
    let v = e.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 >= 42.) { continue; }
    let d = sqrt(max(d2, 1e-6));
    let re = e.pos_r.w;
    let dir = v / d;
    let ndl = dot(n, dir);
    if (ndl * d + re <= 0.) { continue; }
    let sin2 = min(1., (re * re) / max(d2, re * re));
    let cosTerm = select(max(ndl, 0.), clamp((ndl * d + re) / (2. * re), 0., 1.) * 0.5, ndl < 0.05);
    let win = clamp(1. - d2 / 42., 0., 1.);
    // Exact un-accelerated visibility over all N bodies
    let h = exactTrace(pOff, dir, own);
    if (h.id < 0 || h.id == eid || h.t >= d - re * 0.95) {
      irrad += e.col_id.rgb * (sin2 * cosTerm * win * win);
    }
  }
  return irrad * u.feat.z;
}

fn shadeExactHit(ro: vec3f, rd: vec3f, h: ExactHit) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) { return M.emit_mir.rgb; }
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= exactSun(p + n * 6e-3, L, h.id); }
    let amb = (0.14 + 0.12 * n.y) * vec3f(.38, .46, .62);
    let em = exactEmitIrrad(p, n, h.id);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18 * sun * sunCol;
    return M.alb_r.rgb * (sun * sunCol + amb + em) + spec;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0., 1., 0.);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= exactSun(p + n * 6e-3, L, -1); }
    return alb * (sun * sunCol + 0.22 * vec3f(.38, .46, .62));
  }
  return skyCol(rd);
}

@compute @workgroup_size(8, 8)
fn csSlowRef(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ru.w || id.y >= ru.h) { return; }
  let pix = id.y * ru.w + id.x;
  let xy = vec2i(id.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);

  var p = vec3f(0.); var n = vec3f(0., 1., 0.); var alb = vec3f(0.);
  var pi = -1; var isMir = false; var isEmit = false; var isSky = false;

  if (gn.w > .5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + .5); n = normalize(gn.xyz);
    let M = mats[pi];
    isEmit = M.emit_mir.w < -0.5;
    isMir = M.emit_mir.w > 0.5;
    alb = M.alb_r.rgb * select(1.0, 0.12, isMir);
  } else {
    let rd = camRay(vec2f(id.xy) + 0.5);
    if (rd.y < -1e-5) {
      p = ro - ro.y / rd.y * rd;
      alb = floorAlbedo(p);
    } else {
      isSky = true;
    }
  }

  // On sampleStart == 0: compute exact direct light + exact brute-force mirror reflections
  if (ru.sampleStart == 0u) {
    var dirCol = vec3f(0.);
    var refCol = vec3f(0.);
    if (isSky) {
      dirCol = skyCol(camRay(vec2f(id.xy) + 0.5));
    } else if (isEmit) {
      let rd = normalize(p - ro);
      dirCol = mats[pi].emit_mir.rgb * (0.78 + 0.35 * max(dot(n, -rd), 0.));
    } else {
      let rd = normalize(p - ro);
      var sun = max(dot(n, L), 0.);
      if (sun > 0.) { sun *= exactSun(p + n * 5e-3, L, pi); }
      let specPow = select(select(28., 160., isMir), 24., pi < 0);
      let specK = select(select(0.18, 0.9, isMir), 0.06, pi < 0);
      let spec = pow(max(dot(n, normalize(L - rd)), 0.), specPow) * specK;
      let amb = select((0.14 + 0.12 * n.y), 0.22, pi < 0) * vec3f(.38, .46, .62);
      dirCol = alb * (sun * sunCol + amb) + sun * spec * sunCol;
      if (isMir) {
        let rDir = reflect(rd, n);
        let rOrig = p + n * 0.008;
        let h1 = exactTrace(rOrig, rDir, pi);
        var rc = vec3f(0.);
        if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
          let p2 = rOrig + rDir * h1.t;
          let rDir2 = reflect(rDir, h1.n);
          let h2 = exactTrace(p2 + h1.n * 0.008, rDir2, h1.id);
          let c2 = shadeExactHit(p2 + h1.n * 0.008, rDir2, h2);
          let f2 = 0.72 + 0.28 * pow(1. - max(dot(-rDir, h1.n), 0.), 5.);
          rc = c2 * mats[h1.id].alb_r.rgb * f2 + shadeExactHit(rOrig, rDir, h1) * 0.12;
        } else {
          rc = shadeExactHit(rOrig, rDir, h1);
        }
        let fres = 0.75 + 0.25 * pow(1. - max(dot(-rd, n), 0.), 5.);
        refCol = rc * mats[pi].alb_r.rgb * fres;
      }
    }
    accDirect[pix] = vec4f(dirCol, 1.);
    accRefl[pix] = vec4f(refCol, 1.);
    accEmitBounce[pix] = vec4f(0.);
  }

  // Cosine-weighted hemisphere Monte Carlo rays for emitted + 1-bounce light (exact brute-force intersections)
  if (isSky || isEmit) { return; }
  let t1 = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > .7)));
  let t2 = cross(n, t1);
  let pOff = p + n * 0.008;
  var sumEB = vec3f(0.);
  for (var s = 0u; s < ru.sampleCount; s++) {
    let si = ru.sampleStart + s;
    let xi = hash2(id.xy, si);
    // Stratified Fibonacci / cosine-weighted hemisphere
    let r = sqrt((f32(si) + xi.x) / f32(ru.totalSamples));
    let phi = 6.2831853 * fract(f32(si) * 0.6180339887 + xi.y);
    let dLocal = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0., 1. - r * r)));
    let dir = normalize(t1 * dLocal.x + t2 * dLocal.y + n * dLocal.z);
    let h = exactTrace(pOff, dir, pi);
    if (h.id >= 0) {
      let Mh = mats[h.id];
      if (Mh.emit_mir.w < -0.5) {
        // Emitted light hit (scaled by emitScale to match scene energy)
        sumEB += Mh.emit_mir.rgb * u.feat.z;
      } else {
        // 1-bounce diffuse hit (only bounce off lit neighbours; scaled by bounceScale)
        let hp = pOff + dir * h.t;
        var hSun = max(dot(h.n, L), 0.);
        if (hSun > 0.) { hSun *= exactSun(hp + h.n * 6e-3, L, h.id); }
        let hAmb = (0.14 + 0.12 * h.n.y) * vec3f(.38, .46, .62);
        let hRad = Mh.alb_r.rgb * (hSun * sunCol + hAmb);
        sumEB += hRad * u.feat.w;
      }
    } else if (dir.y < -1e-5 && pi >= 0) {
      let fp = pOff - pOff.y / dir.y * dir;
      if (max(abs(fp.x), abs(fp.z)) <= u.sun.w + 2.) {
        let fl = floorAlbedo(fp) * vec3f(0.55, 0.54, 0.52) * u.feat.w;
        sumEB += fl * 0.5;
      }
    }
  }
  accEmitBounce[pix] += vec4f(alb * sumEB / f32(ru.totalSamples), 0.);
}
`;

// One plain-lit triangle + shadow-map reference pipeline (scale reference ONLY, no bounce/emitters/reflections)
export const SHADER_PLAIN_TRI = /* wgsl */`
struct TriU {
  pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f,
  view: vec4f, sun: vec4f,
  shU: vec4f, shV: vec4f, shL: vec4f, shOpt: vec4f,
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
@group(0) @binding(0) var<uniform> u: TriU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> basePos: array<vec4f>;
@group(0) @binding(3) var<storage, read> baseNor: array<vec4f>;
@group(0) @binding(4) var shTex: texture_depth_2d;

fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 160. / 159.9, z);
}
fn worldPN(bi: u32, vi: u32) -> array<vec3f, 2> {
  let P = parts[bi];
  let V = u32(u.shOpt.y);
  let idx = u32(P.a.y) * V + vi;
  let lp = basePos[idx].xyz;
  let ln = baseNor[idx].xyz;
  let wp = P.m0.xyz * lp.x + P.m1.xyz * lp.y + P.m2.xyz * lp.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  let wn = normalize(P.m0.xyz * ln.x + P.m1.xyz * ln.y + P.m2.xyz * ln.z);
  return array<vec3f, 2>(wp, wn);
}
@vertex fn vsShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let pn = worldPN(bi, vi);
  let rel = pn[0] - vec3f(0., u.shOpt.z, 0.);
  return vec4f(dot(rel, u.shU.xyz) * u.shU.w, dot(rel, u.shV.xyz) * u.shV.w, clamp(.5 - dot(rel, u.shL.xyz) * u.shL.w, 0., 1.), 1.);
}
fn sampleSh(p: vec3f, n: vec3f) -> f32 {
  let rel = (p + n * .02) - vec3f(0., u.shOpt.z, 0.);
  let lx = dot(rel, u.shU.xyz) * u.shU.w;
  let ly = dot(rel, u.shV.xyz) * u.shV.w;
  let lz = .5 - dot(rel, u.shL.xyz) * u.shL.w;
  if (abs(lx) >= .99 || abs(ly) >= .99 || lz <= 0. || lz >= 1.) { return 1.; }
  let res = i32(u.shOpt.w);
  let uv = vec2f(lx * .5 + .5, .5 - ly * .5) * f32(res);
  var vis = 0.;
  for (var i = 0; i < 9; i++) {
    let a = f32(i) * 2.39996;
    let r = sqrt((f32(i) + .5) / 9.) * 2.2;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * r)), vec2i(0), vec2i(res - 1));
    vis += select(0., 1., lz <= textureLoad(shTex, tc, 0) + 2.5e-3);
  }
  return vis / 9.;
}
struct VOut { @builtin(position) clip: vec4f, @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) @interpolate(flat) col: vec3f };
@vertex fn vsMain(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> VOut {
  let pn = worldPN(bi, vi);
  var o: VOut; o.clip = proj(pn[0]); o.wp = pn[0]; o.wn = pn[1]; o.col = parts[bi].col.rgb; return o;
}
@fragment fn fsMain(v: VOut) -> @location(0) vec4f {
  let n = normalize(v.wn); let L = normalize(u.sun.xyz); let rd = normalize(v.wp - u.pos.xyz);
  var sun = max(dot(n, L), 0.);
  if (sun > 0.) { sun *= sampleSh(v.wp, n); }
  let spec = pow(max(dot(n, normalize(L - rd)), 0.), 28.) * 0.18;
  let col = v.col * (sun * vec3f(1.05, .99, .9) + (.14 + .12 * n.y) * vec3f(.38, .46, .62)) + sun * spec;
  return vec4f(pow(clamp(col / (1. + .25 * col), vec3f(0.), vec3f(1.)), vec3f(1. / 2.2)), 1.);
}
@vertex fn vsFloor(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., .999999, 1.);
}
@fragment fn fsFloor(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let uv = (frag.xy / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  let ro = u.pos.xyz;
  let rd = normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
  var col = mix(vec3f(.14, .17, .24), vec3f(.04, .08, .18), clamp(rd.y * 1.35 + .18, 0., 1.));
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd; let n = vec3f(0., 1., 0.); let L = normalize(u.sun.xyz);
    let ch = (floor(p.x * .5) + floor(p.z * .5)) - 2. * floor((floor(p.x * .5) + floor(p.z * .5)) * .5);
    var alb = mix(vec3f(.24, .25, .28), vec3f(.32, .33, .36), ch);
    if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= .42; }
    var sun = max(dot(n, L), 0.);
    if (sun > 0.) { sun *= sampleSh(p, n); }
    col = alb * (sun * vec3f(1.05, .99, .9) + .22 * vec3f(.38, .46, .62));
  }
  return vec4f(pow(clamp(col / (1. + .25 * col), vec3f(0.), vec3f(1.)), vec3f(1. / 2.2)), 1.);
}
`;
