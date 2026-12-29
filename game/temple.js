// Stepped temple measured from the concept sheet (units: sheet pixels at 1500 wide, scaled to metres), painted by projecting the sheet's front and side views.
export function buildTemple(B, scene, material, stone) {
  const K = 28 / 370, P = [], U = [], I = [], kinds = [], X = 388 - 38, base = 378;
  const uv = (side, x, y) => [Math.min(Math.max((X + x) / 700, .002), .998), 1 - (Math.min(Math.max(base - y, 1), 389) / 390 + side) / 2];
  const quad = (q, w, kind = '') => { kinds.push(kind); const n = P.length / 3; q.forEach((p, i) => { P.push(p[0] * K, p[1] * K, p[2] * K); U.push(...w[i]); }); I.push(n, n + 1, n + 2, n, n + 2, n + 3); };
  // a block with sloping sides: half width a at the bottom, b at the top
  const block = (cx, cz, a, b, y0, y1, dx = 0) => { for (let s = 0; s < 4; s++) { const c = [1, 0, -1, 0][s], n = [0, 1, 0, -1][s], at = (u, r, y) => [cx + u * c + r * n, y, cz + u * n - r * c], side = s === 0 ? 0 : 1; quad([at(-a, a, y0), at(-b, b, y1), at(b, b, y1), at(a, a, y0)], [uv(side, dx - a, y0), uv(side, dx - b, y1), uv(side, dx + b, y1), uv(side, dx + a, y0)]); }
    quad([[cx - b, y1, cz - b], [cx - b, y1, cz + b], [cx + b, y1, cz + b], [cx + b, y1, cz - b]], [uv(1, -b, y1 - 5), uv(1, -b, y1 - 2), uv(1, b, y1 - 2), uv(1, b, y1 - 5)]); };
  const T = [[291, 282, 0, 49], [255, 241, 49, 99], [207, 196, 99, 149], [167, 154, 149, 199], [125, 116, 199, 248]];
  for (const [a, b, y0, y1] of T) { block(0, 0, a, b, y0, y1 - 9); block(0, 0, b + 4, b + 4, y1 - 9, y1); }
  block(0, 0, 78, 78, 248, 262); block(0, 0, 71, 71, 262, 315); block(0, 0, 77, 77, 315, 327); block(-9, 6, 62, 62, 327, 362); block(-12, 8, 62, 62, 357, 368);
  // stair and its two side walls run from the foot in front to the top terrace
  const N = 25, foot = -345, top = -116, W = 48; for (let i = 0; i < N; i++) { const y0 = 248 * i / N, y1 = 248 * (i + 1) / N, z = foot + (top - foot) * i / N, z1 = foot + (top - foot) * (i + 1) / N; quad([[-W, y0, z], [-W, y1, z], [W, y1, z], [W, y0, z]], [uv(0, -W, y0), uv(0, -W, y1 - 3), uv(0, W, y1 - 3), uv(0, W, y0)], 'riser'); quad([[-W, y1, z], [-W, y1, z1], [W, y1, z1], [W, y1, z]], [uv(0, -W, y1 - 2), uv(0, -W, y1), uv(0, W, y1), uv(0, W, y1 - 2)], 'tread'); }
  for (const s of [-1, 1]) { const x0 = s < 0 ? -78 : 58, x1 = x0 + 20, f = foot - 8, h = 14, t = top + 6; const a = x => [[x, 0, f], [x, h + 6, f], [x, 256, t], [x, 0, t]]; const L = a(x0), M = a(x1);
    quad([L[0], L[1], M[1], M[0]], [uv(0, x0, 0), uv(0, x0, h), uv(0, x1, h), uv(0, x1, 0)]); quad([L[1], L[2], M[2], M[1]], [uv(0, x0, h), uv(0, x0, 246), uv(0, x1, 246), uv(0, x1, h)], 'cap');
    quad([L[3], L[2], L[1], L[0]], [uv(1, 120, 5), uv(1, 120, 200), uv(1, -120, 20), uv(1, -120, 5)]); quad([M[0], M[1], M[2], M[3]], [uv(1, -120, 5), uv(1, -120, 20), uv(1, 120, 200), uv(1, 120, 5)]); }
  // doorway
  // two meshes: the shrine keeps the sheet's painting, everything below it gets the painted stone courses, laid out in metres
  const make = (name, keep, mat, metres) => { const p = [], u = [], x = [], c = [], n = []; for (let q = 0; q < P.length / 12; q++) { const ys = [0, 1, 2, 3].map(j => P[q * 12 + j * 3 + 1]); if (keep(Math.min(...ys)) === false) continue; const b = p.length / 3, v = [0, 1, 2, 3].map(j => [P[q * 12 + j * 3], P[q * 12 + j * 3 + 1], P[q * 12 + j * 3 + 2]]), e = v[1].map((a, k) => a - v[0][k]), f = v[2].map((a, k) => a - v[0][k]), N = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]].map(Math.abs), up = N[1] > 1.2 * Math.max(N[0], N[2]), side = N[0] > N[2];
      v.forEach((a, j) => { p.push(...a); const kind = kinds[q]; if (metres && kind) { // stairs: one course a step, dark risers and pale treads, so they read from far away
        const top = kind === 'cap' ? a[1] / 3.71 : (q % 6 + [0, 1, 1, 0][j]) / 6, k = kind === 'riser' ? [.42, .72, .72, .42][j] : 1.35; u.push(a[0] / 5.2 + (kind === 'cap' ? 0 : q * .37), top); c.push(k, k, k * .97, 1); } else if (metres) { u.push((side ? a[2] : a[0]) / 5.2, (up ? (side ? a[0] : a[2]) : a[1]) / 3.71); const k = up ? 1 : .72 + .28 * Math.min(1, (a[1] % 3.7) / 2.4); c.push(k, k, k, 1); } else u.push(U[(q * 4 + j) * 2], U[(q * 4 + j) * 2 + 1]); }); x.push(b, b + 1, b + 2, b, b + 2, b + 3); }
    const m = new B.Mesh(name, scene), d = new B.VertexData(); d.positions = p; d.indices = x; d.uvs = u; if (metres) d.colors = c; B.VertexData.ComputeNormals(p, x, n); d.normals = n; d.applyToMesh(m); m.material = mat; mat.backFaceCulling = false; mat.twoSidedLighting = true; return m; };
  const cut = 247 * K, m = make('temple', y => y < cut, stone, true); make('temple', y => y >= cut, material, false).parent = m; return m;
}
