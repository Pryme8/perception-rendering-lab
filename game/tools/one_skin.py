"""Detail levels of a piece from its separate stones.
python one_skin.py fuse folder       blocks.npz -> skin-full.ply and, if it has raised carving, skin-plain.ply without it; then reduce_skin.py
python one_skin.py fit folder        picks the smallest reduced skin that stays close enough, pulled back onto the stones -> level-1.ply, level-2.ply, levels.json
Every part is convex, so inside is exact: a point is in a part when it is behind all its faces."""
import sys, os, glob, json, time, numpy as np, trimesh
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree, ConvexHull
from skimage.measure import marching_cubes
job, O = sys.argv[1:3]; t0 = time.time(); name = os.path.basename(O); say = lambda *a: print(name, *a, f'({time.time() - t0:.0f} s)', flush=True)
B = np.load(O + '/blocks.npz'); v, part, kind, floor, back = B['v'].astype('f8'), B['part'], B['kind'], bool(B['floor']), bool(B['back']); size = np.ptp(v, axis=0).max(); LO, HI = v.min(0), v.max(0); carve = bool((kind == 'carve').any())
def hidden(p, n, a=.05): return (floor & (p[:, 2] < LO[2] + a) & (n[:, 2] < -.6)) | ((not back) & (p[:, 1] > HI[1] - a) & (n[:, 1] > .6))      # stands on the ground, or leans on a wall
def sample(m, n): P, i = trimesh.sample.sample_surface(m, n, seed=3); return P, m.face_normals[i], i
if job == 'fuse':
    e = HI - LO; h = float(np.clip(max(size / 420, np.sqrt(2 * (e[0] * e[1] + e[1] * e[2] + e[0] * e[2]) / 3e5)), .005, .035)); J = min(.12, size * .015); lo = LO - 6 * h; dim = np.ceil((HI + 6 * h - lo) / h).astype(int) + 1; planes = []; F = np.full(dim, 9., 'f4'); Fc = F.copy(); start = np.searchsorted(part, np.arange(len(kind) + 1))
    for c in range(len(kind)):
        p = v[start[c]:start[c + 1]]
        try: q = ConvexHull(p, qhull_options='QJ' if kind[c] == 'round' else 'Qt').equations
        except Exception: continue
        q = np.unique(np.round(np.c_[q[:, :3], -q[:, 3]], 4), axis=0); planes.append((q, p.min(0), p.max(0), kind[c] == 'carve')); a = np.maximum(((p.min(0) - lo) / h).astype(int) - 4, 0); b = np.minimum(((p.max(0) - lo) / h).astype(int) + 6, dim); g = [lo[i] + h * np.arange(a[i], b[i]) for i in range(3)]; m = np.full(b - a, -9., 'f4')
        for w in q: m = np.maximum(m, (g[0] * w[0])[:, None, None] + (g[1] * w[1])[None, :, None] + (g[2] * w[2] - w[3])[None, None, :])
        s = tuple(slice(a[i], b[i]) for i in range(3)); G = Fc if kind[c] == 'carve' else F; G[s] = np.minimum(G[s], m)
    F -= 1e-4; Fc -= 1e-4; say(len(planes), 'convex parts on a grid of', *dim, 'cell', round(h * 1000), 'mm')
    def field(P, use, near=None):
        """Depth outside the nearest part, and the smallest move that puts a point near an edge or corner of that part right onto it."""
        out = np.full(len(P), 9.); mv = np.zeros((len(P), 3)); tree_ = cKDTree(P); T_ = .6 * h if near is None else near
        for q, a, b, cv in planes:
            if cv and not use: continue
            k = np.asarray(tree_.query_ball_point((a + b) / 2, np.linalg.norm(b - a) / 2 + 2 * h), int); k = k[((P[k] > a - 2 * h) & (P[k] < b + 2 * h)).all(1)] if len(k) else k
            if not len(k): continue
            m = P[k] @ q[:, :3].T - q[:, 3]; w = m.max(1); z = w < out[k]
            if not z.any(): continue
            k, m, w = k[z], m[z], w[z]; out[k] = w; on = m > w[:, None] - T_; A = np.einsum('pf,fi,fj->pij', on.astype('f8'), q[:, :3], q[:, :3]); y = np.einsum('pf,fi->pi', on * m, q[:, :3]); mv[k] = -np.einsum('pij,pj->pi', np.linalg.pinv(A, rcond=.03), y)
        return out, mv
    solid = F < 0; r = J / 2 / h; closed = nd.distance_transform_edt(nd.distance_transform_edt(~solid) <= r) > r; F = np.where(closed & ~solid, -h * .5, F).astype('f4'); del closed, solid      # joints between stones narrower than J are filled to the rim
    for mode in (('full', 'plain') if carve else ('full',)):
        K = np.minimum(F, Fc) if carve and mode == 'full' else F; air, _ = nd.label(K > 0); K = np.where((K > 0) & (air != air[0, 0, 0]), -h, K); lb, k = nd.label(K < 0); vol = np.bincount(lb.ravel())[1:]; K[np.isin(lb, 1 + np.where(vol < vol.max() * .002)[0])] = h; del air, lb
        V, T, _, _ = marching_cubes(np.clip(K, -2 * h, 2 * h), 0.); V = V * h + lo; T = T[:, ::-1] if trimesh.Trimesh(V, T, process=False).volume < 0 else T
        E = V.copy()
        for i in range(2): d, mv = field(E, mode == 'full', 1e-3); E += mv * ((np.abs(d) < 1.5 * h) & (np.linalg.norm(mv, axis=1) < 1.5 * h))[:, None]      # onto the true faces only: even triangles, which reduce well
        for i in range(3):      # the reference: onto the true faces, edges and corners; only kept where the point then really lies on a part
            d, mv = field(V, mode == 'full'); step = np.linalg.norm(mv, axis=1); go = (np.abs(d) < 1.2 * h) & (step < 1.3 * h); W = V + mv * go[:, None]; d2, _ = field(W, mode == 'full'); ok = np.abs(d2) <= np.maximum(np.abs(d), 1e-3); V = np.where((go & ok)[:, None], W, V)
        S = trimesh.Trimesh(V, T, process=False); say(mode, 'skin', len(T), 'triangles, closed', S.is_watertight, ', bodies', int((vol >= vol.max() * .002).sum())); trimesh.Trimesh(E, T, process=False).export(f'{O}/skin-{mode}.ply'); P, n, _ = sample(S, 400000); np.savez(f'{O}/ref-{mode}.npz', p=P, n=n, seen=~hidden(P, n))
    n0 = len(np.load(O + '/mesh.npz')['f']); json.dump(dict(names=['skin-full'] + ['skin-plain'] * carve, sizes=[n for n in (int(n0 * .8 ** i) for i in range(1, 16)) if n >= 60]), open(O + '/ladder.json', 'w')); sys.exit()
def closest(m, P, k=12):
    """Nearest point of a small mesh for many points: candidates by nearby samples, then exact."""
    Q, i = trimesh.sample.sample_surface(m, max(60000, 40 * len(m.faces)), seed=5); _, j = cKDTree(Q).query(P, k=k); best = np.full(len(P), np.inf); face = np.zeros(len(P), int); at = np.zeros((len(P), 3))
    for c in range(k): q = trimesh.triangles.closest_point(m.triangles[i[j[:, c]]], P); d = ((q - P) ** 2).sum(1); z = d < best; best[z] = d[z]; face[z] = i[j[z, c]]; at[z] = q[z]
    return np.sqrt(best), face, at
def score(m):
    d, i, _ = closest(m, ref[seen][::14]); q, n, _ = sample(m, 25000); q = q[~hidden(q, n, .1)]; e, j = tree.query(q, k=4); e = np.minimum(e[:, 0], np.abs(((q[:, None] - ref[j]) * refn[j]).sum(2)).min(1) + np.maximum(e[:, 0] - 3 * gap, 0)); return dict(mean=float(d.mean()), p95=float(max(np.percentile(d, 95), np.percentile(e, 95))), worst=float(max(np.percentile(d, 99.9), np.percentile(e, 99.9))))
def fit(m, rounds=6):
    """Least squares: pulls points of the stones and of the mesh together along the stones' own faces, with a light hold on each corner. A corner that would fold the mesh stays put."""
    V, T = m.vertices.copy(), m.faces; k = size / 8
    for it in range(rounds):
        M = trimesh.Trimesh(V, T, process=False); P, Pn = ref[it::7], refn[it::7]; d, i, q = closest(M, P, 6); ok = (d < .12 * k) & ((M.face_normals[i] * Pn).sum(1) > .3); P, Pn, i, q = P[ok], Pn[ok], i[ok], q[ok]
        Q, Qn, qi = sample(M, 40000); dd, j = tree.query(Q); z = (dd < .12 * k) & ((Qn * refn[j]).sum(1) > .3); P = np.r_[P, ref[j[z]]]; Pn = np.r_[Pn, refn[j[z]]]; i = np.r_[i, qi[z]]; q = np.r_[q, Q[z]]
        b = np.nan_to_num(trimesh.triangles.points_to_barycentric(M.triangles[i], q), nan=1 / 3); row = np.repeat(np.arange(len(P)), 9); col = (T[i][:, :, None] * 3 + np.arange(3)).reshape(-1); D = sp.csr_matrix(((b[:, :, None] * Pn[:, None, :]).reshape(-1), (row, col)), (len(P), 3 * len(V))); y = ((P - q) * Pn).sum(1); w = 1 / (1 + (y / (.02 * k)) ** 2); D = sp.diags(np.sqrt(w)) @ D
        x, _ = cg(D.T @ D + sp.identity(3 * len(V)) * .6, D.T @ (np.sqrt(w) * y), maxiter=300); step = x.reshape(-1, 3); step *= np.minimum(1, .05 * k / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]; n0 = M.face_normals
        for _ in range(4):
            C = (V + step)[T]; n1 = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]); bad = (n1 * n0).sum(1) < .5 * np.linalg.norm(n1, axis=1)
            if not bad.any(): break
            step[np.unique(T[bad])] = 0
        V = V + step
    return trimesh.Trimesh(V, T, process=False)
N0 = len(np.load(O + '/mesh.npz')['f']); ladder = json.load(open(O + '/ladder.json'))['sizes']; out = [dict(level=0, tris=N0, mean=0, p95=0, worst=0)]
for lv, mode, tol, cap in ((1, 'full', .0008, .005), (2, 'plain' if carve else 'full', .002, .010)):
    R_ = np.load(f'{O}/ref-{mode}.npz'); ref, refn, seen = R_['p'], R_['n'], R_['seen']; tree = cKDTree(ref); gap = float(np.median(cKDTree(ref[::2]).query(ref[1::8])[0])); a, b = 0, len(ladder) - 1; best = None
    def trial(i):
        m = trimesh.load(f'{O}/skin-{mode}-{ladder[i]}.ply', process=False); return min([(score(x), x) for x in (m, fit(m))], key=lambda q: q[0]['p95'] + q[0]['worst'] * .1)
    if '--all' in sys.argv: [print(f'  {mode} {ladder[i]}: ' + ', '.join(f'{k} {1000 * q:.1f}' for k, q in trial(i)[0].items()), flush=True) for i in range(2, len(ladder), 2)]; continue
    while a <= b:      # the smallest one that is close enough
        i = (a + b) // 2; s, m = trial(i)
        if s['p95'] <= tol * size and s['worst'] <= cap * size: best = (s, m); a = i + 1
        else: b = i - 1
    if best is None: best = trial(0)
    s, m = best; m.update_faces(~hidden(m.triangles_center, m.face_normals, .1)); m.remove_unreferenced_vertices(); m.export(f'{O}/level-{lv}.ply'); out.append(dict(level=lv, tris=len(m.faces), carved=mode == 'full', **{k: round(q, 5) for k, q in s.items()}))
if '--all' in sys.argv: sys.exit()
last = N0
for q in out:      # a level only counts if it saves something and is still the same shape
    q['use'] = q['level'] == 0 or bool(q['tris'] < .9 * last and q['p95'] <= .004 * size); last = q['tris'] if q['use'] else last
json.dump(dict(size=round(float(size), 3), levels=out), open(O + '/levels.json', 'w')); say('levels', ' > '.join(str(q['tris']) for q in out), '; off by', ', '.join(f"{1000 * q['mean']:.1f} mm (95% {1000 * q['p95']:.0f}, worst {1000 * q['worst']:.0f})" for q in out[1:]))
