// The conventional path to compare against: the same convex shapes as ordinary indexed triangle meshes, rasterised.
// Each mesh is the support mapping sampled at the vertices of a subdivided icosahedron.
export function icosphere(level) {
  const t = (1 + Math.sqrt(5)) / 2, norm = v => { const l = Math.hypot(...v); return v.map(a => a / l); };
  const V = [[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]].map(norm);
  let F = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]];
  for (let l = 0; l < level; l++) { const mids = new Map(), G = [];
    const mid = (a, b) => { const k = a < b ? a * 1e6 + b : b * 1e6 + a; if (!mids.has(k)) { mids.set(k, V.length); V.push(norm(V[a].map((x, i) => x + V[b][i]))); } return mids.get(k); };
    for (const [a, b, c] of F) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); G.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    F = G; }
  return { V, F, edge: 1.107 / 2 ** level };          // edge: angle between neighbouring sample directions, radians
}
// Static mesh: coincident vertices merged and collapsed triangles dropped, so flat-faced shapes get few triangles.
// Curved areas use the sample direction as the vertex normal (it is the exact normal there); flat areas use the face normal.
export function staticMesh(f, sphere, radius) {
  const P = sphere.V.map(f), verts = [], index = [], ids = new Map(), seen = new Set();
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], r = v => v.map(x => Math.round(x * 1e5)).join();
  for (const tri of sphere.F) {
    const [a, b, c] = tri.map(i => P[i]), u = sub(b, a), v = sub(c, a);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...n);
    if (l < 1e-9) continue;
    const key = [r(a), r(b), r(c)].sort().join('|'); if (seen.has(key)) continue; seen.add(key);
    const flat = Math.max(Math.hypot(...u), Math.hypot(...v), Math.hypot(...sub(c, b))) > 3 * radius * sphere.edge, fn = n.map(x => x / l);
    for (const i of tri) { const nn = flat ? fn : sphere.V[i], k = r(P[i]) + ';' + r(nn);
      if (!ids.has(k)) { ids.set(k, verts.length / 6); verts.push(...P[i], ...nn); }
      index.push(ids.get(k)); }
  }
  return { verts: new Float32Array(verts), index: new Uint32Array(index) };
}

// The solid bounded by the planes x.n <= h for each direction n: a tight cover of the shape whose support values are h.
// Made by cutting a big cube with one plane at a time. Returns triangle corner positions.
export function polytope(dirs, hs, size) {
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  // Orders a flat convex polygon counter-clockwise around n: clipping relies on it, and so does back-face culling.
  const ring = (n, P) => {
    const c = [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length), e = P[0].map((v, k) => v - c[k]);
    const g = [n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2], n[0] * e[1] - n[1] * e[0]];
    return P.map(p => { const r = p.map((v, k) => v - c[k]); return [Math.atan2(dot(r, g), dot(r, e)), p]; }).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  };
  let faces = [];
  for (let a = 0; a < 3; a++) for (const s of [-1, 1]) { const n = [0, 0, 0]; n[a] = s;
    faces.push({ n, P: ring(n, [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => { const p = [0, 0, 0]; p[a] = s * size; p[(a + 1) % 3] = u * size; p[(a + 2) % 3] = v * size; return p; })) }); }
  dirs.forEach((n, i) => {
    const h = hs[i], cap = [], next = [];
    for (const f of faces) { const P = [], d = f.P.map(p => dot(p, n) - h);
      for (let k = 0; k < f.P.length; k++) { const j = (k + 1) % f.P.length, a = f.P[k], b = f.P[j];
        if (d[k] <= 1e-9) P.push(a);
        if (Math.abs(d[k]) <= 1e-9) cap.push(a);
        if ((d[k] < -1e-9 && d[j] > 1e-9) || (d[k] > 1e-9 && d[j] < -1e-9)) { const t = d[k] / (d[k] - d[j]), x = a.map((v, c) => v + (b[c] - v) * t); P.push(x); cap.push(x); } }
      if (P.length > 2) next.push({ n: f.n, P }); }
    const u = []; for (const p of cap) if (!u.some(q => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < 1e-6)) u.push(p);
    if (u.length > 2) next.push({ n, P: ring(n, u) });
    faces = next;
  });
  const out = [];
  for (const { P } of faces) for (let k = 1; k + 1 < P.length; k++) for (const p of [P[0], P[k], P[k + 1]]) out.push(...p);
  return new Float32Array(out);
}
