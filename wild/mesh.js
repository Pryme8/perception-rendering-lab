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
