// "Sealed solids": a few big convex parts per object, from a voxel solid made out of open shells.
// Triangles are grouped into objects; each object is voxelised (keeping the exact piece of each triangle inside each voxel),
// the enclosed voxels are filled, and the voxel solid is cut by axis planes until each part is nearly convex. A part is the
// hull of the triangle pieces in its voxels, so its faces sit on the real walls, not on voxel steps.

// ------------------------------------------------------------ 1. objects
// Connected pieces (shared vertex positions, across all meshes); small pieces whose boxes overlap strongly are merged;
// anything longer than `big` is cut into big x big tiles (by triangle centre) so that voxels stay small.
export function objectsOf(tris, { big = 2.5, overlap = .5 } = {}) {
  const parent = [], find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  const ids = new Map(), first = tris.map(t => {
    const v = t.p.map(p => { const k = p.map(x => Math.round(x / 1e-3)).join(); let i = ids.get(k); if (i === undefined) { ids.set(k, i = parent.length); parent.push(i); } return i; });
    for (let j = 1; j < 3; j++) parent[find(v[j])] = find(v[0]);
    return v[0];
  });
  const groups = new Map();
  tris.forEach((t, i) => { const r = find(first[i]); let g = groups.get(r); if (!g) groups.set(r, g = { tris: [], lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9] });
    g.tris.push(t); for (const p of t.p) for (let j = 0; j < 3; j++) { g.lo[j] = Math.min(g.lo[j], p[j]); g.hi[j] = Math.max(g.hi[j], p[j]); } });
  const pieces = [...groups.values()], size = g => Math.max(...[0, 1, 2].map(j => g.hi[j] - g.lo[j])), pad = .01;
  const vol = g => [0, 1, 2].reduce((s, j) => s * (g.hi[j] - g.lo[j] + pad), 1);
  const small = pieces.filter(g => size(g) <= big).sort((a, b) => vol(b) - vol(a)), out = pieces.filter(g => size(g) > big);
  const cells = new Map(), keys = g => { const K = [];
    for (let x = Math.floor(g.lo[0] / big); x <= Math.floor(g.hi[0] / big); x++) for (let z = Math.floor(g.lo[2] / big); z <= Math.floor(g.hi[2] / big); z++) K.push(x + ',' + z);
    return K; };
  for (const g of small) {
    let into = null;
    search: for (const k of keys(g)) for (const h of cells.get(k) ?? []) {
      let inter = 1, longest = 0;
      for (let j = 0; j < 3; j++) { inter *= Math.max(0, Math.min(g.hi[j], h.hi[j]) - Math.max(g.lo[j], h.lo[j]) + pad); longest = Math.max(longest, Math.max(g.hi[j], h.hi[j]) - Math.min(g.lo[j], h.lo[j])); }
      if (longest <= big && inter >= overlap * Math.min(vol(g), vol(h))) { into = h; break search; }
    }
    const h = into ?? g;
    if (into) { for (const t of g.tris) h.tris.push(t); for (let j = 0; j < 3; j++) { h.lo[j] = Math.min(h.lo[j], g.lo[j]); h.hi[j] = Math.max(h.hi[j], g.hi[j]); } }
    else out.push(g);
    for (const k of keys(h)) { let L = cells.get(k); if (!L) cells.set(k, L = []); if (!L.includes(h)) L.push(h); }
  }
  return out.flatMap(g => {
    if (size(g) <= big) return [g.tris];
    const tiles = new Map();
    for (const t of g.tris) { const k = [0, 2].map(j => Math.floor((t.p[0][j] + t.p[1][j] + t.p[2][j]) / 3 / big)).join(); (tiles.get(k) ?? tiles.set(k, []).get(k)).push(t); }
    return [...tiles.values()];
  });
}

// ------------------------------------------------------------ 2. voxels
const clip = (P, a, v, s) => {        // keep the side s * (p[a] - v) <= 0 of a polygon
  const out = [];
  for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length], dp = s * (p[a] - v), dq = s * (q[a] - v);
    if (dp <= 0) out.push(p);
    if ((dp < 0 && dq > 0) || (dp > 0 && dq < 0)) { const t = dp / (dp - dq); out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t]); } }
  return out;
};
const areaOf = P => { let x = 0, y = 0, z = 0; const o = P[0];
  for (let i = 1; i + 1 < P.length; i++) { const a = P[i], b = P[i + 1], u0 = a[0] - o[0], u1 = a[1] - o[1], u2 = a[2] - o[2], v0 = b[0] - o[0], v1 = b[1] - o[1], v2 = b[2] - o[2];
    x += u1 * v2 - u2 * v1; y += u2 * v0 - u0 * v2; z += u0 * v1 - u1 * v0; }
  return Math.hypot(x, y, z) / 2; };

function voxelise(tris, long, minStep) {
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (const t of tris) for (const p of t.p) for (let j = 0; j < 3; j++) { lo[j] = Math.min(lo[j], p[j]); hi[j] = Math.max(hi[j], p[j]); }
  const step = Math.max(minStep, Math.max(...[0, 1, 2].map(j => hi[j] - lo[j])) / (long - 1));
  // one empty voxel all round; the box faces sit at voxel centres, so an axis-aligned wall is not shared by two layers
  const origin = lo.map(v => v - 1.5 * step), dim = [0, 1, 2].map(j => Math.floor((hi[j] - origin[j]) / step) + 2);
  const [nx, ny, nz] = dim, cell = new Array(nx * ny * nz);
  const vox = (v, a) => Math.floor((v - origin[a]) / step);
  function add(x, y, z, P, t, area) {
    const k = (z * ny + y) * nx + x; let c = cell[k];
    if (!c) cell[k] = c = { pts: [], col: [0, 0, 0], area: 0, n: [0, 0, 0] };
    for (const p of P) c.pts.push(p);
    c.area += area; for (let j = 0; j < 3; j++) c.col[j] += t.col[j] * area;
    const s = c.n[0] * t.n[0] + c.n[1] * t.n[1] + c.n[2] * t.n[2] < 0 ? -area : area; for (let j = 0; j < 3; j++) c.n[j] += t.n[j] * s;
  }
  // cut a polygon along axis a into voxel slabs
  function slabs(P, a, each) {
    let m = 1e9, M = -1e9; for (const p of P) { m = Math.min(m, p[a]); M = Math.max(M, p[a]); }
    const i0 = vox(m, a), i1 = vox(M, a);
    let rest = P;
    for (let i = i0; i < i1 && rest.length > 2; i++) { const v = origin[a] + (i + 1) * step, part = clip(rest, a, v, 1); if (part.length > 2) each(part, i); rest = clip(rest, a, v, -1); }
    if (rest.length > 2) each(rest, i1);
  }
  for (const t of tris) {
    const a = [0, 1, 2].map(j => vox(Math.min(t.p[0][j], t.p[1][j], t.p[2][j]), j)), b = [0, 1, 2].map(j => vox(Math.max(t.p[0][j], t.p[1][j], t.p[2][j]), j));
    if (a[0] === b[0] && a[1] === b[1] && a[2] === b[2]) add(...a, t.p, t, t.area);
    else slabs(t.p, 0, (P, x) => slabs(P, 1, (Q, y) => slabs(Q, 2, (R, z) => add(x, y, z, R, t, areaOf(R)))));
  }
  return { cell, dim, step, origin };
}

// ------------------------------------------------------------ 3. sealing
// Solid: surface voxels, voxels the flood from outside cannot reach, and (rays > 0) voxels from which at least `rays` of the
// six axis directions run into surface. The flood alone only closes gaps narrower than a voxel; a missing floor or back wall
// lets it straight in, and the ray rule is what closes those.
function seal({ cell, dim }, rays) {
  const [nx, ny, nz] = dim, n = cell.length, solid = new Uint8Array(n).fill(1), stack = [0], step = [1, nx, nx * ny];
  solid[0] = 0;
  while (stack.length) {
    const k = stack.pop(), c = [k % nx, Math.floor(k / nx) % ny, Math.floor(k / (nx * ny))];
    for (let a = 0; a < 3; a++) for (const s of [-1, 1]) { const i = c[a] + s; if (i < 0 || i >= dim[a]) continue; const m = k + s * step[a]; if (solid[m] && !cell[m]) { solid[m] = 0; stack.push(m); } }
  }
  let enclosed = 0, byRays = 0;
  for (let k = 0; k < n; k++) if (solid[k] && !cell[k]) enclosed++;
  if (rays > 0) {
    const hits = new Uint8Array(n);
    for (let a = 0; a < 3; a++) {
      const u = (a + 1) % 3, v = (a + 2) % 3;
      for (let i = 0; i < dim[u]; i++) for (let j = 0; j < dim[v]; j++) for (const s of [1, -1]) {
        let seen = false, k = i * step[u] + j * step[v] + (s > 0 ? 0 : (dim[a] - 1) * step[a]);
        for (let q = 0; q < dim[a]; q++, k += s * step[a]) { if (cell[k]) seen = true; else if (seen) hits[k]++; }
      }
    }
    for (let k = 0; k < n; k++) if (!solid[k] && hits[k] >= rays) { solid[k] = 1; byRays++; }
  }
  return { solid, enclosed, byRays };
}

// ------------------------------------------------------------ 4. greedy convex split of the voxel solid
const DIRS = [];
for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) { const l = Math.hypot(x, y, z); DIRS.push([x / l, y / l, z / l]); }
for (let i = 0; i < 32; i++) { const y = 1 - (2 * i + 1) / 32, r = Math.sqrt(1 - y * y), a = i * 2.399963; DIRS.push([r * Math.cos(a), y, r * Math.sin(a)]); }
const ND = DIRS.length, D = Float64Array.from(DIRS.flat());

function decompose({ dim }, solid, maxParts, concavity) {
  const [nx, ny, nz] = dim, key = c => (c[2] * ny + c[1]) * nx + c[0];
  const empty = () => new Float64Array(ND).fill(-1e9);
  const grow = (h, c) => { for (let d = 0; d < ND; d++) { const v = D[3 * d] * c[0] + D[3 * d + 1] * c[1] + D[3 * d + 2] * c[2]; if (v > h[d]) h[d] = v; } };
  // empty voxels whose centres fall inside the hull (of voxel centres) with support values h
  function excess(h, lo, hi) {
    let n = 0;
    for (let z = lo[2]; z <= hi[2]; z++) for (let y = lo[1]; y <= hi[1]; y++) for (let x = lo[0], k = (z * ny + y) * nx + x; x <= hi[0]; x++, k++) {
      if (solid[k]) continue;
      let d = 0; for (; d < ND; d++) if (D[3 * d] * x + D[3 * d + 1] * y + D[3 * d + 2] * z > h[d] + 1e-9) break;
      if (d === ND) n++;
    }
    return n;
  }
  function make(cells) {
    const lo = [1e9, 1e9, 1e9], hi = [-1, -1, -1], h = empty();
    for (const c of cells) { grow(h, c); for (let j = 0; j < 3; j++) { if (c[j] < lo[j]) lo[j] = c[j]; if (c[j] > hi[j]) hi[j] = c[j]; } }
    return { cells, lo, hi, cost: excess(h, lo, hi) };
  }
  function pieces(cells) {          // connected groups, touching at corners included
    const left = new Map(cells.map(c => [key(c), c])), out = [];
    while (left.size) {
      const [k0, c0] = left.entries().next().value; left.delete(k0); const group = [c0];
      for (let i = 0; i < group.length; i++) { const c = group[i];
        for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const x = c[0] + dx, y = c[1] + dy, z = c[2] + dz; if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
          const k = (z * ny + y) * nx + x, m = left.get(k); if (m) { group.push(m); left.delete(k); } } }
      out.push(group);
    }
    return out;
  }
  function cut(part) {          // the axis plane that leaves the fewest empty voxels inside the two hulls
    let best = null;
    for (let a = 0; a < 3; a++) {
      const lo = part.lo[a], n = part.hi[a] - lo + 1; if (n < 2) continue;
      const slab = Array.from({ length: n }, () => empty());
      for (const c of part.cells) grow(slab[c[a] - lo], c);
      const run = order => { const h = empty(); return order.map(s => { for (let d = 0; d < ND; d++) if (s[d] > h[d]) h[d] = s[d]; return h.slice(); }); };
      const pre = run(slab), suf = run(slab.slice().reverse()).reverse(), tries = Math.min(n - 1, 12);
      for (let i = 1; i <= tries; i++) {
        const k = Math.round(i * n / (tries + 1)) || 1;
        const hiA = part.hi.slice(); hiA[a] = lo + k - 1; const loB = part.lo.slice(); loB[a] = lo + k;
        const cost = excess(pre[k - 1], part.lo, hiA) + excess(suf[k], loB, part.hi);
        if (!best || cost < best.cost) best = { cost, a, k: lo + k };
      }
    }
    return best;
  }
  const all = [];
  for (let z = 0, k = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, k++) if (solid[k]) all.push([x, y, z]);
  const parts = pieces(all).map(make), done = p => p.stuck || p.cost <= Math.max(2, concavity * p.cells.length);
  while (parts.length < maxParts) {
    let w = -1; parts.forEach((p, i) => { if (!done(p) && (w < 0 || p.cost > parts[w].cost)) w = i; });
    if (w < 0) break;
    const p = parts[w], c = cut(p); if (!c) { p.stuck = true; continue; }
    parts.splice(w, 1, ...[p.cells.filter(x => x[c.a] < c.k), p.cells.filter(x => x[c.a] >= c.k)].flatMap(pieces).map(make));
  }
  return parts;
}

// ------------------------------------------------------------ 5. parts
export const SEAL = { big: 2.5, overlap: .5, long: 32, minStep: .006, rays: 0, maxParts: 24, concavity: .05 };
// Parts of one object. Sets t.part (index into the returned list) on every triangle.
export function sealObject(tris, opt, stats) {
  const g = voxelise(tris, opt.long, opt.minStep), s = seal(g, opt.rays), [nx, ny] = g.dim;
  stats.surface += g.cell.reduce(c => c + 1, 0); stats.enclosed += s.enclosed; stats.byRays += s.byRays;
  const out = [], label = new Map();
  for (const part of decompose(g, s.solid, opt.maxParts, opt.concavity)) {
    const pts = [], col = [0, 0, 0], nor = [0, 0, 0]; let area = 0;
    const own = [];
    for (const c of part.cells) {
      const k = (c[2] * ny + c[1]) * nx + c[0], v = g.cell[k]; if (!v) continue;
      own.push(k); for (const p of v.pts) pts.push(p);
      area += v.area; const sign = nor[0] * v.n[0] + nor[1] * v.n[1] + nor[2] * v.n[2] < 0 ? -1 : 1;
      for (let j = 0; j < 3; j++) { col[j] += v.col[j]; nor[j] += v.n[j] * sign; }
    }
    if (!pts.length || !(area > 0)) continue;          // filled voxels only: nothing real to fit a hull to
    for (const k of own) label.set(k, out.length);
    const l = Math.hypot(...nor), n = l > 0 ? nor.map(x => x / l) : [0, 1, 0], d0 = n[0] * pts[0][0] + n[1] * pts[0][1] + n[2] * pts[0][2];
    const flat = pts.every(p => Math.abs(n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d0) <= .003);
    out.push({ pts, flat: flat ? n : null, col: col.map(x => x / area) });
  }
  for (const t of tris) {
    const c = [0, 1, 2].map(j => Math.floor(((t.p[0][j] + t.p[1][j] + t.p[2][j]) / 3 - g.origin[j]) / g.step));
    let part = label.get((c[2] * ny + c[1]) * nx + c[0]);
    if (part === undefined) for (const p of t.p) { const d = [0, 1, 2].map(j => Math.floor((p[j] - g.origin[j]) / g.step)); part ??= label.get((d[2] * ny + d[1]) * nx + d[0]); }
    t.part = part ?? 0;
  }
  return out;
}
