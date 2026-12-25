// Shared support-map WGSL and light-space 2D shadow-tile binner used by wild/index.html, wild/scene.html, and wild/collide.html.
export function buildShadowTiles(parts, sunDir, amp, getCenter, getRadius, isCutter, G = 32, cache = null) {
  const sl = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1;
  const lx = sunDir[0] / sl, ly = sunDir[1] / sl, lz = sunDir[2] / sl;
  const ax = Math.abs(lx) > 0.7 ? 0 : 1, ay = Math.abs(lx) > 0.7 ? 1 : 0;
  let ux = ly * 0 - lz * ay, uy = lz * ax - lx * 0, uz = lx * ay - ly * ax;
  const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
  const vx = ly * uz - lz * uy, vy = lz * ux - lx * uz, vz = lx * uy - ly * ux;
  const np = parts.length, invLy = 1 / Math.max(ly, 0.05);
  const cu = cache?.cu?.length >= np ? cache.cu : new Float32Array(np);
  const cv = cache?.cv?.length >= np ? cache.cv : new Float32Array(np);
  const cr = cache?.cr?.length >= np ? cache.cr : new Float32Array(np);
  const active = cache?.active?.length >= np ? cache.active : new Uint8Array(np);
  let uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9, yMin = 0, nAct = 0;
  for (let i = 0; i < np; i++) {
    const p = parts[i];
    if (isCutter(p)) { active[i] = 0; continue; }
    active[i] = 1; nAct++;
    const c = getCenter(p), rw = getRadius(p);
    if (c[1] - rw < yMin) yMin = c[1] - rw;
  }
  for (let i = 0; i < np; i++) {
    if (!active[i]) continue;
    const p = parts[i], c = getCenter(p), rw = getRadius(p);
    const maxT = Math.max(0, (c[1] + rw - yMin) * invLy) + rw;
    const r = rw + amp * maxT * 1.08 + 0.02;
    const u = c[0] * ux + c[1] * uy + c[2] * uz, v = c[0] * vx + c[1] * vy + c[2] * vz;
    cu[i] = u; cv[i] = v; cr[i] = r;
    if (u - r < uMin) uMin = u - r; if (u + r > uMax) uMax = u + r;
    if (v - r < vMin) vMin = v - r; if (v + r > vMax) vMax = v + r;
  }
  const nCells = G * G;
  const counts = cache?.counts?.length === nCells ? cache.counts : new Uint32Array(nCells);
  const grid = cache?.grid?.length === nCells * 2 ? cache.grid : new Uint32Array(nCells * 2);
  counts.fill(0);
  if (nAct === 0) {
    grid.fill(0);
    const list = cache?.list ?? new Uint32Array(4);
    return { grid, list, total: 0, uniform: [ux, uy, uz, 0, vx, vy, vz, 0, 1, 1, G, 0], cu, cv, cr, active, counts };
  }
  const invU = G / Math.max(uMax - uMin, 1e-3), invV = G / Math.max(vMax - vMin, 1e-3);
  const cellU = 1 / invU, cellV = 1 / invV;
  for (let i = 0; i < np; i++) {
    if (!active[i]) continue;
    const u0 = cu[i], v0 = cv[i], r = cr[i], r2 = r * r;
    const x0 = Math.max(0, Math.min(G - 1, Math.floor((u0 - r - uMin) * invU)));
    const x1 = Math.max(0, Math.min(G - 1, Math.floor((u0 + r - uMin) * invU)));
    const y0 = Math.max(0, Math.min(G - 1, Math.floor((v0 - r - vMin) * invV)));
    const y1 = Math.max(0, Math.min(G - 1, Math.floor((v0 + r - vMin) * invV)));
    for (let y = y0; y <= y1; y++) {
      const by0 = vMin + y * cellV, dy = v0 - Math.max(by0, Math.min(v0, by0 + cellV)), dy2 = dy * dy;
      if (dy2 > r2) continue;
      const row = y * G;
      for (let x = x0; x <= x1; x++) {
        const bx0 = uMin + x * cellU, dx = u0 - Math.max(bx0, Math.min(u0, bx0 + cellU));
        if (dx * dx + dy2 <= r2) counts[row + x]++;
      }
    }
  }
  let total = 0;
  for (let t = 0; t < nCells; t++) { grid[t * 2] = total; grid[t * 2 + 1] = counts[t]; total += counts[t]; counts[t] = grid[t * 2]; }
  const cap = Math.max(total, 4);
  const list = cache?.list?.length >= cap ? cache.list : new Uint32Array(Math.max(cap, 4096));
  for (let i = 0; i < np; i++) {
    if (!active[i]) continue;
    const u0 = cu[i], v0 = cv[i], r = cr[i], r2 = r * r;
    const x0 = Math.max(0, Math.min(G - 1, Math.floor((u0 - r - uMin) * invU)));
    const x1 = Math.max(0, Math.min(G - 1, Math.floor((u0 + r - uMin) * invU)));
    const y0 = Math.max(0, Math.min(G - 1, Math.floor((v0 - r - vMin) * invV)));
    const y1 = Math.max(0, Math.min(G - 1, Math.floor((v0 + r - vMin) * invV)));
    for (let y = y0; y <= y1; y++) {
      const by0 = vMin + y * cellV, dy = v0 - Math.max(by0, Math.min(v0, by0 + cellV)), dy2 = dy * dy;
      if (dy2 > r2) continue;
      const row = y * G;
      for (let x = x0; x <= x1; x++) {
        const bx0 = uMin + x * cellU, dx = u0 - Math.max(bx0, Math.min(u0, bx0 + cellU));
        if (dx * dx + dy2 <= r2) list[counts[row + x]++] = i;
      }
    }
  }
  return { grid, list, total, uniform: [ux, uy, uz, uMin, vx, vy, vz, vMin, invU, invV, G, 1], cu, cv, cr, active, counts };
}

export const WGSL = (filterable, count = false, tileShadow = false, lean = false) => /* wgsl */`
struct U { pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f, view: vec4f, opt: vec4f, sun: vec4f, dbg: vec4f${tileShadow ? ', shU: vec4f, shV: vec4f, shInfo: vec4f' : ''} };
// m0..m2: rows of the world-to-local matrix, w = centre. a: bound radius, map A, map B, blend. k: kind, cutter 1, cutter 2, exact type.
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, col: vec4f, k: vec4f, dims: vec4f, mid: vec4f };
struct Hit { t: f32, n: vec3f, ok: bool };
var<private> nSup: u32; var<private> nBall: u32; var<private> nHit: u32; var<private> nPortal: u32; var<private> nPolish: u32;   // work counters, read only by the profiler
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var maps: texture_2d_array<f32>;
${filterable ? '@group(0) @binding(3) var smp: sampler;' : ''}
${tileShadow ? '@group(0) @binding(6) var<storage, read> shGrid: array<vec2u>;\n@group(0) @binding(7) var<storage, read> shList: array<u32>;' : ''}

fn octEnc(n: vec3f) -> vec2f {
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.) { p = (1. - abs(p.yx)) * vec2f(select(-1., 1., p.x >= 0.), select(-1., 1., p.y >= 0.)); }
  return p * .5 + .5;
}
fn smap(layer: i32, n: vec3f) -> vec3f {
  let S = f32(textureDimensions(maps).x); let x = octEnc(n) * (S - 1.);
  ${filterable ? 'return textureSampleLevel(maps, smp, (x + .5) / S, layer, 0.).xyz;' : `
  let i = vec2i(floor(x)); let f = x - floor(x); let j = min(i + 1, vec2i(i32(S) - 1));
  return mix(mix(textureLoad(maps, i, layer, 0).xyz, textureLoad(maps, vec2i(j.x, i.y), layer, 0).xyz, f.x),
             mix(textureLoad(maps, vec2i(i.x, j.y), layer, 0).xyz, textureLoad(maps, j, layer, 0).xyz, f.x), f.y);`}
}
// Farthest point of part pi in unit direction n, relative to its inside point. Blending two maps is a Minkowski blend:
// every in-between is a valid convex shape, and no correspondence between the two shapes is needed.
fn sup(pi: i32, n: vec3f) -> vec3f {
  let a = parts[pi].a; var x = smap(i32(a.y), n); ${count ? 'nSup += select(1u, 2u, a.w > 0.);' : ''}
  if (a.w > 0.) { x = mix(x, smap(i32(a.z), n), a.w); }
  return x - parts[pi].mid.xyz;
}
// The plane with normal N that just touches the shape cuts the ray at this distance. It is never past the true entry point,
// and the true surface normal is the N that makes it largest.
fn fev(pi: i32, N: vec3f, o: vec3f, d: vec3f) -> f32 {
  let n = normalize(N); return dot(n, sup(pi, n) - o) / min(dot(n, d), -1e-6);
}
fn perp(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn cr(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn inTri(a: vec2f, b: vec2f, c: vec2f) -> bool {          // is the ray (the 2D origin) inside triangle abc?
  let s1 = cr(a, b); let s2 = cr(b, c); let s3 = cr(c, a);
  return (s1 >= 0. && s2 >= 0. && s3 >= 0.) || (s1 <= 0. && s2 <= 0. && s3 <= 0.);
}
// Where a ray enters one part (local space, unit direction).
//  1. Looking along the ray, the shape's outline is given directly by support points for directions square to the ray.
//     Walk a triangle of them until it surrounds the ray, or until one direction proves the ray passes outside (exact miss).
//  2. That triangle is a "portal" inside the shape that the ray passes through. Ask for the farthest point along the
//     portal's normal and swap it in, which moves the portal out towards the surface. Stop when it cannot move further.
fn enter(pi: i32, oo: vec3f, d: vec3f, rev: bool) -> Hit {
  var r: Hit; r.ok = false; r.t = 1e9; r.n = vec3f(0., 1., 0.);
  let rb = parts[pi].a.x; let o = oo - parts[pi].mid.xyz; let bq = dot(o, d);
  if ((!rev && bq > rb) || dot(o, o) - bq * bq > rb * rb) { return r; }
  ${count ? 'nBall += 1u;' : ''}
  let e1 = normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))); let e2 = cross(d, e1);
  var w = vec2f(dot(o, e1), dot(o, e2)); if (dot(w, w) < 1e-12) { w = vec2f(1., 0.); }
  var dA = normalize(w.x * e1 + w.y * e2); var A = sup(pi, dA); var a = vec2f(dot(A - o, e1), dot(A - o, e2));
  if (dot(a, w) < 0.) { return r; }
  w = -a; if (dot(w, w) < 1e-14) { w = vec2f(1., 0.); }
  var dB = normalize(w.x * e1 + w.y * e2); var B = sup(pi, dB); var b = vec2f(dot(B - o, e1), dot(B - o, e2));
  if (dot(b, w) < 0.) { return r; }
  var C = A; var c = a; var dC = dA; var found = false;
  for (var k = 0; k < 12; k++) {
    w = perp(b - a); if (dot(w, a) > 0.) { w = -w; }
    if (dot(w, w) < 1e-16) { return r; }
    dC = normalize(w.x * e1 + w.y * e2); C = sup(pi, dC); c = vec2f(dot(C - o, e1), dot(C - o, e2));
    if (dot(c, w) < 0.) { return r; }
    var q = perp(c - a); if (dot(q, b - a) > 0.) { q = -q; }
    if (dot(q, a) < 0.) { b = c; B = C; dB = dC; continue; }
    q = perp(c - b); if (dot(q, a - b) > 0.) { q = -q; }
    if (dot(q, b) < 0.) { a = c; A = C; dA = dC; continue; }
    found = true; break;
  }
  if (!found) { return r; }
  ${lean ? 'return refine(pi, o, d, e1, e2, A, B, C, a, b, c, dA, dB, dC, rb);' : `if (u.dbg.z > .5) { return refine(pi, o, d, e1, e2, A, B, C, a, b, c, dA, dB, dC, rb); }
  let s2 = nSup; var n = -d; let iters = i32(u.view.w); let tol = 1e-4 * rb;
  for (var it = 0; it <= iters; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    n = m / ml; if (it == iters) { break; }
    let X = sup(pi, n); if (dot(X - A, n) < tol) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri(x, a, b)) { C = X; c = x; } else if (inTri(x, b, c)) { A = X; a = x; } else { B = X; b = x; }
  }
  nPortal += nSup - s2; let s3 = nSup; nHit += 1u;
  let cd = min(dot(n, d), -1e-6); let tp = dot(n, A - o) / cd;     // ray meets the portal: at or just inside the surface
  var tl = dot(n, sup(pi, n) - o) / cd;                             // ray meets the touching plane: at or just outside
  let pol = i32(u.dbg.y);
  for (var k = 0; k < pol; k++) {
    let cn = min(dot(n, d), -1e-6); let s = min(u.opt.z, -.5 * cn);
    let ta = normalize(cross(n, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(n.x) > .7))); let tb = cross(n, ta);
    var f: array<f32, 9>;
    for (var j = 0; j < 9; j++) { f[j] = fev(pi, n + s * (f32(j % 3 - 1) * ta + f32(j / 3 - 1) * tb), o, d); }
    let g = vec2f(f[2] + f[5] + f[8] - f[0] - f[3] - f[6], f[6] + f[7] + f[8] - f[0] - f[1] - f[2]) / 6.;
    let h11 = (f[0] + f[3] + f[6] + f[2] + f[5] + f[8] - 2. * (f[1] + f[4] + f[7])) / 3.;
    let h22 = (f[0] + f[1] + f[2] + f[6] + f[7] + f[8] - 2. * (f[3] + f[4] + f[5])) / 3.;
    let h12 = (f[8] - f[6] - f[2] + f[0]) / 4.; let det = h11 * h22 - h12 * h12;
    if (!(h11 < 0. && det > 0.)) { break; }
    var dl = -vec2f(h22 * g.x - h12 * g.y, h11 * g.y - h12 * g.x) / det; let len = length(dl); if (len > 2.) { dl *= 2. / len; }
    let n2 = normalize(n + s * (dl.x * ta + dl.y * tb)); let t2 = fev(pi, n2, o, d);
    if (!(t2 > tl && t2 <= tp + 2. * tol / -cd)) { break; }             // keep a step only if it is a tighter, still valid, bound
    n = n2; tl = t2; if (len < .3) { break; }
  }
  let tm = i32(u.dbg.x);
  if (tm == 1) { r.t = tl; } else if (tm == 2 || tp - tl > 8. * tol / -cd) { r.t = tp; } else { r.t = .5 * (tp + tl); }
  r.n = n; r.ok = true; nPolish += nSup - s3; return r;`}
}
// Polish-free portal loop: keeps the tightest touching plane and blends curved normals from portal corner directions.
fn refine(pi: i32, o: vec3f, d: vec3f, e1: vec3f, e2: vec3f, A0: vec3f, B0: vec3f, C0: vec3f, a0: vec2f, b0: vec2f, c0: vec2f, dA0: vec3f, dB0: vec3f, dC0: vec3f, rb: f32) -> Hit {
  var r: Hit; let s2 = nSup; nHit += 1u;
  var A = A0; var B = B0; var C = C0; var a = a0; var b = b0; var c = c0; var dA = dA0; var dB = dB0; var dC = dC0;
  var n = -d; var tl = -1e9; var tp = 1e9; var lastMd = -1.; let tol = 1e-4 * rb; let iters = i32(u.view.w);
  for (var it = 0; it <= iters; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    m /= ml; let md = min(dot(m, d), -1e-6); lastMd = md; tp = dot(m, A - o) / md;      // ray meets the portal
    if (it == iters && tl > -1e8) { break; }
    let X = sup(pi, m); let F = dot(m, X - o) / md;                        // ray meets the touching plane
    if (F > tl) { tl = F; n = m; }
    if (dot(X - A, m) < tol || it == iters) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri(x, a, b)) { C = X; c = x; dC = m; } else if (inTri(x, b, c)) { A = X; a = x; dA = m; } else { B = X; b = x; dB = m; }
  }
  if (u.dbg.y > .5 && min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > .97 && tp - tl > 2e-5 * rb) {     // curved here, not a flat face
    let q = (cr(b, c) * dA + cr(c, a) * dB + cr(a, b) * dC) * sign(cr(b, c) + cr(c, a) + cr(a, b));
    if (dot(q, q) > 1e-30) { n = normalize(q); }
  }
  if (tp >= 1e8) { r.ok = false; r.t = 1e9; r.n = n; return r; }
  r.t = tp; if (tl > -1e8 && tp - tl < 8. * tol / -lastMd) { r.t = .5 * (tp + tl); }
  r.n = n; r.ok = true; nPortal += nSup - s2; return r;
}
// Exact intersections, used only as the reference to measure against.
fn exact(ty: i32, dm: vec3f, o: vec3f, d: vec3f) -> Hit {
  var r: Hit; r.ok = false; r.t = 1e9; r.n = vec3f(0., 1., 0.);
  if (ty == 1) {
    let oo = o / dm; let dd = d / dm; let A = dot(dd, dd); let B = dot(oo, dd); let D = B * B - A * (dot(oo, oo) - 1.);
    if (D < 0.) { return r; }
    r.t = (-B - sqrt(D)) / A; r.ok = true; r.n = normalize((o + r.t * d) / (dm * dm)); return r;
  }
  if (ty == 2) {
    let inv = 1. / d; let t0 = (-dm - o) * inv; let t1 = (dm - o) * inv; let lo = min(t0, t1); let hi = max(t0, t1);
    let tn = max(lo.x, max(lo.y, lo.z)); if (tn > min(hi.x, min(hi.y, hi.z))) { return r; }
    r.t = tn; r.ok = true;
    if (lo.x >= tn) { r.n = vec3f(-sign(d.x), 0., 0.); } else if (lo.y >= tn) { r.n = vec3f(0., -sign(d.y), 0.); } else { r.n = vec3f(0., 0., -sign(d.z)); }
    return r;
  }
  let A = d.x * d.x + d.z * d.z; let B = o.x * d.x + o.z * d.z; let C = o.x * o.x + o.z * o.z - dm.x * dm.x;
  var tn = -1e9; var tf = 1e9; var nn = vec3f(0., 1., 0.);
  if (A < 1e-12) { if (C > 0.) { return r; } } else {
    let D = B * B - A * C; if (D < 0.) { return r; }
    tn = (-B - sqrt(D)) / A; tf = (-B + sqrt(D)) / A; let p = o + tn * d; nn = normalize(vec3f(p.x, 0., p.z));
  }
  if (abs(d.y) < 1e-12) { if (abs(o.y) > dm.y) { return r; } } else {
    let ta = (-dm.y - o.y) / d.y; let tb = (dm.y - o.y) / d.y;
    if (min(ta, tb) > tn) { tn = min(ta, tb); nn = vec3f(0., -sign(d.y), 0.); }
    tf = min(tf, max(ta, tb));
  }
  if (tn > tf) { return r; }
  r.t = tn; r.n = nn; r.ok = true; return r;
}
// World-space hit on one part. rev = where the ray leaves instead of where it enters (the same search on the reversed ray).
fn partHit(pi: i32, o: vec3f, d: vec3f, rev: bool, useExact: bool) -> Hit {
  let P = parts[pi]; let q = o - vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ol = vec3f(dot(P.m0.xyz, q), dot(P.m1.xyz, q), dot(P.m2.xyz, q));
  var dl = vec3f(dot(P.m0.xyz, d), dot(P.m1.xyz, d), dot(P.m2.xyz, d)); if (rev) { dl = -dl; }
  let len = length(dl); var h: Hit;
  ${lean ? 'h = enter(pi, ol, dl / len, rev);' : 'if (useExact && P.k.w > 0.) { h = exact(i32(P.k.w), P.dims.xyz, ol, dl / len); } else { h = enter(pi, ol, dl / len, rev); }'}
  h.t = h.t / len; if (rev) { h.t = -h.t; }
  h.n = normalize(P.m0.xyz * h.n.x + P.m1.xyz * h.n.y + P.m2.xyz * h.n.z);
  return h;
}
struct SHit { t: f32, n: vec3f, col: vec4f, id: f32 };
// One drawn part, with its cutters subtracted. t = 1e9 means no hit nearer than "limit".
fn traceOne(i: i32, o: vec3f, d: vec3f, useExact: bool, limit: f32) -> SHit {
  var out: SHit; out.t = 1e9; out.n = vec3f(0., 1., 0.); out.id = -1.; let P = parts[i];
  let h = partHit(i, o, d, false, useExact); if (!h.ok || h.t >= limit) { return out; }
  var t = h.t; var n = h.n; var col = P.col; var id = f32(i);
  if (P.k.y >= 0.) {                     // subtract cutters: slide along the ray out of any cutter the point sits in
    let tout = partHit(i, o, d, true, useExact).t;
    for (var s = 0; s < 4; s++) {
      let ci = i32(select(P.k.y, P.k.z, (s & 1) == 1)); if (ci < 0) { continue; }
      let hc = partHit(ci, o, d, false, useExact); if (!hc.ok || hc.t > t + 1e-4) { continue; }
      let ec = partHit(ci, o, d, true, useExact); if (ec.t > t) { t = ec.t; n = -ec.n; col = parts[ci].col; id = -1.; }
    }
    if (t >= tout - 1e-4) { return out; }
  }
  if (t > 1e-3 && t < limit) { out.t = t; out.n = n; out.col = col; out.id = id; }
  return out;
}
fn trace(o: vec3f, d: vec3f, useExact: bool) -> SHit {
  var best: SHit; best.t = 1e9; best.n = vec3f(0., 1., 0.); best.col = vec4f(0.); best.id = -1.;
  let np = i32(u.view.z);
  for (var i = 0; i < np; i++) {
    if (parts[i].k.x > .5) { continue; }
    let h = traceOne(i, o, d, useExact, best.t); if (h.t < best.t) { best = h; }
  }
  return best;
}
// Fast Step-1-only shadow test + exact two-sided centered soft shadows (2D EPA inside the silhouette, 2D GJK distance outside).
// Skips 3D portal refinement completely for shadow rays whenever the part lies in front of the ray origin (bq < -rb),
// and skips 2D EPA completely for pixels provably deep in the umbra.
fn segDist(a: vec3f, b: vec3f) -> f32 { let ab = b - a; let t = clamp(dot(-a, ab) / max(dot(ab, ab), 1e-12), 0., 1.); let c = a + t * ab; return dot(c, c); }
fn portalAhead(pi: i32, o: vec3f, d: vec3f, e1: vec3f, e2: vec3f, A0: vec3f, B0: vec3f, C0: vec3f, a0: vec2f, b0: vec2f, c0: vec2f, rb: f32, eps: f32) -> bool {
  var A = A0; var B = B0; var C = C0; var a = a0; var b = b0; var c = c0;
  var tl = -1e9; var tp = 1e9; let tol = 2e-4 * rb;
  for (var it = 0; it < 8; it++) {
    var m = cross(B - A, C - A); if (dot(m, d) > 0.) { m = -m; }
    let ml = length(m); if (ml < 1e-14) { break; }
    m /= ml; let md = min(dot(m, d), -1e-6);
    tp = dot(m, A - o) / md;
    if (tp <= eps) { return false; }
    let X = sup(pi, m); let F = dot(m, X - o) / md;
    if (F > tl) { tl = F; }
    if (tl > eps) { return true; }
    if (dot(X - A, m) < tol) { break; }
    let x = vec2f(dot(X - o, e1), dot(X - o, e2));
    if (inTri(x, a, b)) { C = X; c = x; } else if (inTri(x, b, c)) { A = X; a = x; } else { B = X; b = x; }
  }
  return tp > eps;
}
fn shadowPart(pi: i32, o: vec3f, dw: vec3f, amp: f32, useExact: bool) -> f32 {
  let P = parts[pi]; let q = o - vec3f(P.m0.w, P.m1.w, P.m2.w);
  let ol = vec3f(dot(P.m0.xyz, q), dot(P.m1.xyz, q), dot(P.m2.xyz, q));
  let dl = vec3f(dot(P.m0.xyz, dw), dot(P.m1.xyz, dw), dot(P.m2.xyz, dw)); let len = length(dl); let d = dl / len;
  ${lean ? '' : 'if (useExact && P.k.w > 0.) { let h = exact(i32(P.k.w), P.dims.xyz, ol, d); return select(1., 0., h.ok && h.t / len > 2e-3); }'}
  let rb = P.a.x; let oc = ol - P.mid.xyz; let bq = dot(oc, d);
  if (bq > rb) { return 1.; }                                              // wholly behind the ray origin
  let off2 = max(dot(oc, oc) - bq * bq, 0.);
  let maxT = max(rb - bq, 0.);
  let reach = rb + amp * maxT * 1.05;
  if (off2 > reach * reach) { return 1.; }
  let penBound = amp * maxT * 1.001 + 1e-5;
  // Step 1: 2D outline test perpendicular to d.
  let e1 = normalize(cross(d, select(vec3f(1., 0., 0.), vec3f(0., 1., 0.), abs(d.x) > .7))); let e2 = cross(d, e1);
  var w = vec2f(dot(oc, e1), dot(oc, e2)); if (dot(w, w) < 1e-12) { w = vec2f(1., 0.); }
  var A = sup(pi, normalize(w.x * e1 + w.y * e2)); let A0 = A; var a = vec2f(dot(A - oc, e1), dot(A - oc, e2));
  var hit2d = false; var B = A; var b = a; var C = A; var c = a;
  let aw = dot(a, w);
  if (aw < 0.) {
    if (amp <= 0. || -aw >= penBound * length(w)) { return 1.; }
  } else {
    w = -a; if (dot(w, w) < 1e-14) { w = vec2f(1., 0.); }
    B = sup(pi, normalize(w.x * e1 + w.y * e2)); b = vec2f(dot(B - oc, e1), dot(B - oc, e2));
    let bw = dot(b, w);
    if (bw < 0.) {
      if (amp <= 0. || -bw >= penBound * length(w)) { return 1.; }
    } else {
      for (var k = 0; k < 12; k++) {
        w = perp(b - a); if (dot(w, a) > 0.) { w = -w; }
        if (dot(w, w) < 1e-16) { break; }
        C = sup(pi, normalize(w.x * e1 + w.y * e2)); c = vec2f(dot(C - oc, e1), dot(C - oc, e2));
        let cw = dot(c, w);
        if (cw < 0.) {
          if (amp <= 0. || -cw >= penBound * length(w)) { return 1.; }
          break;
        }
        var qq = perp(c - a); if (dot(qq, b - a) > 0.) { qq = -qq; }
        if (dot(qq, a) < 0.) { b = c; B = C; continue; }
        qq = perp(c - b); if (dot(qq, a - b) > 0.) { qq = -qq; }
        if (dot(qq, b) < 0.) { a = c; A = C; continue; }
        hit2d = true; break;
      }
    }
  }
  if (hit2d) {
    // Confirm the ray enters the part in front of the origin (t_in > 2e-3), matching hard-shadow partHit semantics
    // so points inside a CSG cutout or overlapping sibling part do not self-shadow. Zero portal iterations when bq < -rb - 2e-3 * len.
    var ahead = bq < -rb - 2e-3 * len;
    if (!ahead) { ahead = portalAhead(pi, oc, d, e1, e2, A, B, C, a, b, c, rb, 2e-3 * len); }
    if (!ahead) { return 1.; }
    if (amp <= 0.) { return 0.; }
    // Centered two-sided penumbra: 2D EPA using a static circular linked list (xy = pos, z = t, w = next index) — O(1) insert, zero shift loop.
    var poly: array<vec4f, 12>;
    if (cr(b - a, c - a) < 0.) { let tm = b; b = c; c = tm; let T = B; B = C; C = T; }   // ensure CCW winding
    poly[0] = vec4f(a, dot(A - oc, d), 1.);
    poly[1] = vec4f(b, dot(B - oc, d), 2.);
    poly[2] = vec4f(c, dot(C - oc, d), 0.);
    var nv = 3; var bestD = 1e9; var bestT = maxT; var finalD = 0.;
    let umbraBound = amp * maxT;
    for (var it = 0; it < 9; it++) {
      var bi = 0; var bj = 1; bestD = 1e9; var bn = vec2f(1., 0.);
      for (var i = 0; i < nv; i++) {
        let pi0 = poly[i]; let j = i32(pi0.w); let pj0 = poly[j];
        let ed = pj0.xy - pi0.xy; let el2 = dot(ed, ed);
        if (el2 < 1e-14) { continue; }
        let el = sqrt(el2); let nOut = vec2f(ed.y, -ed.x) / el; let dist = dot(nOut, pi0.xy);
        if (dist < bestD) {
          bestD = dist; bi = i; bj = j; bn = nOut;
          let u = clamp(dot(-pi0.xy, ed) / el2, 0., 1.);
          bestT = mix(pi0.z, pj0.z, u);
        }
      }
      // Since poly is inscribed in the convex silhouette, bestD is a strict lower bound on inward clearance: skip EPA in deep umbra!
      if (bestD >= umbraBound) { return 0.; }
      let e3 = normalize(bn.x * e1 + bn.y * e2); let S = sup(pi, e3) - oc; let tf = dot(S, d);
      let f2 = vec2f(dot(S, e1), dot(S, e2)); let sd = dot(bn, f2);
      finalD = .5 * (bestD + max(sd, bestD));
      if (sd - bestD < 2e-4 * rb || nv >= 12) { break; }
      poly[nv] = vec4f(f2, tf, f32(bj));
      poly[bi].w = f32(nv);
      nv++;
    }
    let halfW = amp * max(bestT, 0.);
    if (halfW <= 1e-5) { return 0.; }
    return smoothstep(-halfW, halfW, -max(finalD, 0.));
  }
  if (amp <= 0.) { return 1.; }
  // Ray misses the outline: exact 2D GJK distance to the convex silhouette (continuous tBest & zero corner degeneracy).
  if (off2 <= 1e-12) { return 1.; }
  var e = normalize(oc - bq * d);
  var s = A0 - oc; var ta = dot(s, d); var fa = s - ta * d;
  var bestLo = dot(-fa, e);
  if (bestLo >= penBound) { return 1.; }
  var d0 = length(fa);
  if (d0 <= 1e-6) { let hw = amp * max(ta, 0.); return select(1., .5, hw > 1e-5); }
  e = -fa / d0;
  s = sup(pi, e) - oc; var tb = dot(s, d); var fb = s - tb * d;
  bestLo = max(bestLo, dot(-fb, e));
  if (bestLo >= penBound) { return 1.; }
  var best = d0; var tBest = ta;
  for (var k = 0; k < 10; k++) {
    let ab = fb - fa; let ab2 = dot(ab, ab);
    let u = select(0., clamp(dot(-fa, ab) / max(ab2, 1e-14), 0., 1.), ab2 > 1e-14);
    let cp = fa + u * ab; let tc0 = mix(ta, tb, u); let dUp = length(cp);
    tBest = tc0;
    if (dUp <= 1e-6) { best = 0.; break; }
    e = -cp / dUp;
    s = sup(pi, e) - oc; let tc = dot(s, d); let fc = s - tc * d;
    let dLo = dot(-fc, e);
    bestLo = max(bestLo, dLo);
    if (bestLo >= penBound) { return 1.; }
    if (dUp - dLo < 2e-4 * rb) { best = .5 * (dUp + max(dLo, 0.)); break; }
    if (segDist(fa, fc) < segDist(fb, fc)) { fb = fc; tb = tc; } else { fa = fc; ta = tc; }
    best = .5 * (dUp + max(bestLo, 0.));
  }
  let halfW = amp * max(tBest, 0.);
  if (halfW <= 1e-5) { return 1.; }
  return smoothstep(-halfW, halfW, max(best, 0.));
}
fn sunlight(p: vec3f, l: vec3f, useExact: bool, own: i32) -> f32 {
  let np = i32(u.view.z); let amp = select(u.sun.w, 0., useExact);
  ${tileShadow ? `if (u.shInfo.w > .5) {
    let G = i32(u.shInfo.z);
    let cu = i32(floor((dot(p, u.shU.xyz) - u.shU.w) * u.shInfo.x));
    let cv = i32(floor((dot(p, u.shV.xyz) - u.shV.w) * u.shInfo.y));
    if (cu < 0 || cu >= G || cv < 0 || cv >= G) { return 1.; }
    let cell = shGrid[u32(cv * G + cu)];
    if (amp <= 0.) {
      for (var k = 0u; k < cell.y; k++) {
        let i = i32(shList[cell.x + k]); if (i == own) { continue; }
        let h = partHit(i, p, l, false, useExact);
        if (h.ok && h.t > 2e-3) { return 0.; }
      }
      return 1.;
    }
    var vis = 1.;
    for (var k = 0u; k < cell.y; k++) {
      let i = i32(shList[cell.x + k]); if (i == own) { continue; }
      vis = min(vis, shadowPart(i, p, l, amp, useExact));
      if (vis <= 0.) { return 0.; }
    }
    return vis;
  }` : ''}
  if (amp <= 0.) {
    for (var i = 0; i < np; i++) {
      if (parts[i].k.x > .5 || i == own) { continue; }
      let h = partHit(i, p, l, false, useExact);
      if (h.ok && h.t > 2e-3) { return 0.; }
    }
    return 1.;
  }
  var vis = 1.;
  for (var i = 0; i < np; i++) {
    if (parts[i].k.x > .5 || i == own) { continue; }
    vis = min(vis, shadowPart(i, p, l, amp, useExact));
    if (vis <= 0.) { return 0.; }
  }
  return vis;
}
fn camRay(uv: vec2f) -> vec3f { return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz); }
`;
export const SHADE = /* wgsl */`
fn sky(d: vec3f) -> vec3f { return mix(vec3f(.62, .66, .7), vec3f(.2, .33, .55), clamp(d.y * 1.4 + .15, 0., 1.)); }
fn groundAlb(p: vec3f) -> vec3f {
  let ch = (floor(p.x) + floor(p.z)) - 2. * floor((floor(p.x) + floor(p.z)) * .5);
  return mix(vec3f(.36, .37, .38), vec3f(.44, .45, .46), ch) * exp(-dot(p.xz, p.xz) * .004) + vec3f(.1) * (1. - exp(-dot(p.xz, p.xz) * .004));
}
fn tone(col: vec3f, frag: vec2f) -> vec4f {
  let d = fract(52.9829189 * fract(dot(frag, vec2f(.06711056, .00583715)))) - .5;
  return vec4f(pow(col / (1. + .25 * col), vec3f(1. / 2.2)) + d / 255., 1.);
}
fn lit(p: vec3f, n: vec3f, alb: vec3f, gloss: f32, rd: vec3f, sun: f32) -> vec3f {
  let L = normalize(u.sun.xyz); let hv = normalize(L - rd); let spec = pow(max(dot(n, hv), 0.), 20. + 180. * gloss) * gloss * 1.6;
  let fres = pow(1. - max(dot(n, -rd), 0.), 4.) * gloss * .5;
  let col = alb * (sun * vec3f(1.25, 1.18, 1.05) + (.3 + .25 * n.y) * vec3f(.5, .58, .7)) + sun * spec + fres * sky(reflect(rd, n));
  return mix(col, sky(rd), 1. - exp(-max(length(p - u.pos.xyz) - 14., 0.) * .05));
}
`;
export const PROXY = (profile, allowShadows = true) => SHADE + /* wgsl */`
@group(0) @binding(4) var hidden: texture_depth_2d;
${profile ? '@group(0) @binding(5) var<storage, read_write> tot: array<atomic<u32>, 8>;' : ''}
fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - .1) * 100. / 99.9, z);
}
fn toWorld(pi: u32, local: vec3f) -> vec3f {      // inverts the part's world-to-local rows
  let P = parts[pi]; let a = P.m0.xyz; let b = P.m1.xyz; let c = P.m2.xyz;
  return vec3f(P.m0.w, P.m1.w, P.m2.w) + (local.x * cross(b, c) + local.y * cross(c, a) + local.z * cross(a, b)) / dot(a, cross(b, c));
}
struct V { @builtin(position) clip: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat) pi: u32 };
@vertex fn vsProxy(@location(0) p: vec3f, @builtin(instance_index) k: u32) -> V {
  var o: V; o.p = toWorld(k, parts[k].mid.xyz + p); o.clip = proj(o.p); o.pi = k; return o;
}
@vertex fn vsInner(@location(0) p: vec3f, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  return proj(toWorld(k, parts[k].mid.xyz + (p - parts[k].mid.xyz) * .998));
}
struct Out { @location(0) col: vec4f, @builtin(frag_depth) depth: f32 };
fn shadePart(v: V, cull: bool) -> Out {
  var o: Out;
  ${profile ? 'atomicAdd(&tot[0], 1u);' : ''}
  if (cull && v.clip.z > textureLoad(hidden, vec2i(v.clip.xy), 0)) { discard; return o; }
  let ro = u.pos.xyz; let rd = normalize(v.p - ro);
  let h = traceOne(i32(v.pi), ro, rd, false, 1e8);
  ${profile ? 'atomicAdd(&tot[1], nHit); atomicAdd(&tot[2], nSup); atomicAdd(&tot[3], nPortal); atomicAdd(&tot[4], nPolish); atomicAdd(&tot[5], 1u);' : ''}
  if (h.t >= 1e8) { discard; return o; }
  let p = ro + h.t * rd; let z = dot(p - ro, u.fwd.xyz); o.depth = (z - .1) * 100. / 99.9 / z;
  if (u.opt.x == 1.) { o.col = tone(h.n * .5 + .5, v.clip.xy); return o; }
  let L = normalize(u.sun.xyz); var sun = max(dot(h.n, L), 0.);
  ${allowShadows ? 'if (u.opt.y > .5 && sun > 0.) { sun *= sunlight(p + h.n * 4e-3, L, false, i32(h.id)); }' : ''}
  o.col = tone(lit(p, h.n, h.col.rgb, h.col.a, rd, sun), v.clip.xy); return o;
}
@fragment fn fsProxy(v: V, @builtin(front_facing) isFront: bool) -> Out { return shadePart(v, isFront); }
// Kept for callers that bind a separate entry point when camera is inside the proxy.
@fragment fn fsProxyInside(v: V) -> Out { return shadePart(v, false); }
@vertex fn vsBack(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 1., 1.); }
@fragment fn fsBack(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let uv = (frag.xy / u.view.xy * 2. - 1.) * vec2f(1., -1.) - vec2f(u.pos.w, 0.);
  let ro = u.pos.xyz; let rd = camRay(uv); var col = sky(rd);
  if (rd.y < -1e-5) { let p = ro - ro.y / rd.y * rd; let n = vec3f(0., 1., 0.); var sun = max(dot(n, normalize(u.sun.xyz)), 0.);
    ${allowShadows ? 'if (u.opt.y > .5) { sun *= sunlight(p + n * 4e-3, normalize(u.sun.xyz), false, -1); }' : ''}
    col = select(lit(p, n, groundAlb(p), .1, rd, sun), n * .5 + .5, u.opt.x == 1.); }
  return tone(col, frag.xy);
}`;
