// A first convex splitter. Input: a solid given as voxels. Output: a few convex parts, each the hull of a voxel group.
// Hulls are never built: a part is known only by its support values, so "hull of two groups" is a per-direction maximum.
const DIRS = [];
for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) { const l = Math.hypot(x, y, z); DIRS.push([x / l, y / l, z / l]); }
for (let i = 0; i < 200; i++) { const y = 1 - (2 * i + 1) / 200, r = Math.sqrt(1 - y * y), a = i * 2.399963; DIRS.push([r * Math.cos(a), y, r * Math.sin(a)]); }
const ND = DIRS.length;

export function split(inside, { half = 1.2, N = 32, maxParts = 12 } = {}) {
  const step = 2 * half / N, at = i => -half + (i + .5) * step, key = (x, y, z) => (z * N + y) * N + x;
  const solid = new Uint8Array(N * N * N), all = [];
  for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (inside(at(x), at(y), at(z))) { solid[key(x, y, z)] = 1; all.push([x, y, z]); }
  // The splitting decisions use hulls of voxel centres: hulls of voxel corners would count the staircase itself as concavity.
  const centreSupport = (h, c) => { for (let d = 0; d < ND; d++) { const n = DIRS[d], v = n[0] * at(c[0]) + n[1] * at(c[1]) + n[2] * at(c[2]); if (v > h[d]) h[d] = v; } };
  const empty = () => new Float64Array(ND).fill(-1e9);
  // empty voxels whose centres fall inside the hull with support values h, searched within the voxel bounds lo..hi
  function excess(h, lo, hi) {
    let n = 0;
    for (let z = lo[2]; z <= hi[2]; z++) for (let y = lo[1]; y <= hi[1]; y++) for (let x = lo[0]; x <= hi[0]; x++) {
      if (solid[key(x, y, z)]) continue;
      const px = at(x), py = at(y), pz = at(z); let d = 0;
      for (; d < ND; d++) if (DIRS[d][0] * px + DIRS[d][1] * py + DIRS[d][2] * pz > h[d] + 1e-9) break;
      if (d === ND) n++;
    }
    return n;
  }
  const bounds = cells => { const lo = [N, N, N], hi = [-1, -1, -1]; for (const c of cells) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], c[k]); hi[k] = Math.max(hi[k], c[k]); } return { lo, hi }; };
  function make(cells) { const h = empty(); for (const c of cells) centreSupport(h, c); const { lo, hi } = bounds(cells); return { cells, cost: excess(h, lo, hi), lo, hi }; }
  // face-connected pieces of a voxel group
  function pieces(cells) {
    const left = new Map(cells.map(c => [key(...c), c])), out = [];
    while (left.size) { const [k0, c0] = left.entries().next().value; left.delete(k0); const group = [c0];
      for (let i = 0; i < group.length; i++) { const c = group[i];
        for (let a = 0; a < 3; a++) for (const s of [-1, 1]) { const n = c.slice(); n[a] += s; if (n[a] < 0 || n[a] >= N) continue; const k = key(...n); if (left.has(k)) { group.push(left.get(k)); left.delete(k); } } }
      out.push(group); }
    return out;
  }
  // best axis-aligned cut: the one that leaves the fewest empty voxels inside the two hulls
  function cut(part) {
    let best = null;
    for (let a = 0; a < 3; a++) {
      const lo = part.lo[a], n = part.hi[a] - lo + 1; if (n < 2) continue;
      const slab = Array.from({ length: n }, () => ({ h: empty(), cells: [] }));
      for (const c of part.cells) { const s = slab[c[a] - lo]; s.cells.push(c); centreSupport(s.h, c); }
      const run = order => { const h = empty(); return order.map(s => { for (let d = 0; d < ND; d++) h[d] = Math.max(h[d], s.h[d]); return h.slice(); }); };
      const pre = run(slab), suf = run(slab.slice().reverse()).reverse();
      for (let k = 1; k < n; k++) {
        const hiA = part.hi.slice(); hiA[a] = lo + k - 1; const loB = part.lo.slice(); loB[a] = lo + k;
        const cost = excess(pre[k - 1], part.lo, hiA) + excess(suf[k], loB, part.hi);
        if (!best || cost < best.cost) best = { cost, a, k: lo + k };
      }
    }
    return best;
  }
  const parts = pieces(all).map(make), history = [];
  const total = () => parts.reduce((s, p) => s + p.cost, 0) / all.length * 100;
  history.push([parts.length, total()]);
  while (parts.length < maxParts) {
    let w = -1; parts.forEach((p, i) => { if (p.cost > 0 && (w < 0 || p.cost > parts[w].cost)) w = i; });
    if (w < 0) break;
    const p = parts[w], c = cut(p); if (!c) break;
    parts.splice(w, 1, ...[p.cells.filter(x => x[c.a] < c.k), p.cells.filter(x => x[c.a] >= c.k)].flatMap(pieces).map(make));
    history.push([parts.length, total()]);
  }
  // the few corner points that can ever be a support point
  const probes = DIRS.slice(0, 26);
  for (let i = 0; i < 1500; i++) { const y = 1 - (2 * i + 1) / 1500, r = Math.sqrt(1 - y * y), a = i * 2.399963; probes.push([r * Math.cos(a), y, r * Math.sin(a)]); }
  // A part's hull points: where a step from one of its voxel centres to any of the 26 neighbours leaves the true solid (found by
  // bisection), and half a step towards a neighbour that belongs to another part, so that neighbouring parts meet.
  const points = parts.map(p => {
    const own = new Set(p.cells.map(c => key(...c))), corners = new Map();
    for (const c of p.cells) for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      if (!dx && !dy && !dz) continue;
      const nx = c[0] + dx, ny = c[1] + dy, nz = c[2] + dz, inGrid = nx >= 0 && ny >= 0 && nz >= 0 && nx < N && ny < N && nz < N;
      const out = !inGrid || !solid[key(nx, ny, nz)]; if (!out && own.has(key(nx, ny, nz))) continue;
      let t = .5;
      if (out) { let lo = 0, hi = 1; for (let i = 0; i < 20; i++) { const m = (lo + hi) / 2; if (inside(at(c[0]) + m * dx * step, at(c[1]) + m * dy * step, at(c[2]) + m * dz * step)) lo = m; else hi = m; } t = lo; }
      const q = [at(c[0]) + t * dx * step, at(c[1]) + t * dy * step, at(c[2]) + t * dz * step];
      corners.set(q.map(v => Math.round(v * 1e4)).join(), q.map(v => Math.round(v * 1e5) / 1e5));
    }
    const list = [...corners.values()], keep = new Set();
    for (const n of probes) { let m = -1e9, b; for (const q of list) { const v = q[0] * n[0] + q[1] * n[1] + q[2] * n[2]; if (v > m + 1e-12) { m = v; b = q; } } keep.add(b); }
    return [...keep];
  });
  // Score against the true solid, not the voxels: the rendered parts (hulls of boundary points) tested at random points.
  const support = points.map(P => DIRS.map(n => P.reduce((m, q) => Math.max(m, n[0] * q[0] + n[1] * q[1] + n[2] * q[2]), -1e9)));
  let seed = 1, inSolid = 0, extra = 0, missing = 0; const rnd = () => ((seed = (seed * 48271) % 2147483647) / 2147483647) * 2 * half - half;
  for (let i = 0; i < 100000; i++) {
    const x = rnd(), y = rnd(), z = rnd(), a = inside(x, y, z), b = support.some(h => DIRS.every((n, d) => n[0] * x + n[1] * y + n[2] * z <= h[d] + 1e-9));
    if (a) inSolid++; if (b && !a) extra++; if (a && !b) missing++;
  }
  return { points, history, voxels: all.length, step, excess: extra / inSolid * 100, missing: missing / inSolid * 100 };
}
