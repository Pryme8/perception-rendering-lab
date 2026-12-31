"""One closed, crisp skin from a generated mesh.  python make_skin.py in.glb out.ply [cells] [carve.py]

The generator returns a thin torn shell. Only points that can be seen from outside are kept, and the solid whose
surface has their normals is solved for on a grid (Poisson reconstruction), so tears close smoothly and edges stay.
carve.py may define carve(x, y, z, f, h) -> f: f is above .5 inside, one cell h wide at the surface; y up, z to the viewer.
"""
import sys, time, numpy as np, trimesh
from scipy import fft, ndimage as nd
from skimage.measure import marching_cubes
t0 = time.time(); src, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 320
m = trimesh.load(src, force='mesh', process=False); lo, hi = m.bounds; h = (hi - lo).max() / N; pad = N // 10; dim = [fft.next_fast_len(int(k), real=True) for k in np.ceil((hi - lo) / h) + 2 * pad]; org = lo - pad * h
p, fi = trimesh.sample.sample_surface(m, 5_000_000, seed=1); p = p.astype('f4'); n = m.face_normals[fi].astype('f4')
i = np.arange(48) + .5; ph = np.arccos(1 - 2 * i / 48); th = np.pi * (1 + 5 ** .5) * i; seen = np.zeros(len(p), bool)
for d in np.stack([np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph)], 1):
    if d[1] < -.75: continue
    a = np.cross(d, [0, 1, 0] if abs(d[1]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(d, a); R = int(N * 1.9 / 2); u, v = ((p @ a - p.mean(0) @ a) / (2 * h)).astype(int) + R // 2 + N // 8, ((p @ b - p.mean(0) @ b) / (2 * h)).astype(int) + R // 2 + N // 8; W = R + N // 4
    q = np.clip(u, 0, W - 1) * W + np.clip(v, 0, W - 1); z = (p @ d).astype('f4'); dep = np.full(W * W, -np.inf, 'f4'); np.maximum.at(dep, q, z); dep = nd.maximum_filter(dep.reshape(W, W), 3).ravel(); seen |= (z > dep[q] - 5 * h) & (n @ d > .25)
p, n = p[seen], n[seen]; base = p[:, 1].min(); print('seen from outside', round(seen.mean(), 2), round(time.time() - t0), 's')
# stand it on a flat base
foot = np.zeros((dim[0], dim[2]), bool); low = p[p[:, 1] < base + 6 * h]; k = ((low - org) / h).astype(int); foot[k[:, 0], k[:, 2]] = True; foot = nd.binary_fill_holes(nd.binary_closing(foot, iterations=6)); gx, gz = np.nonzero(foot); per = max(1, int(len(p) / max(1, m.area / h / h) * .5))
fp = np.c_[(gx + .5) * h + org[0], np.full(len(gx), base), (gz + .5) * h + org[2]].repeat(per, 0); p = np.r_[p, fp.astype('f4')]; n = np.r_[n, np.tile(np.array([0, -1, 0], 'f4'), (len(fp), 1))]
# even weight a cell, normals spread to the eight cells around each point
g = (p - org) / h - .5; c = np.floor(g).astype(int); r = g - c; flat = lambda c: np.ravel_multi_index((c[:, 0], c[:, 1], c[:, 2]), dim); size = int(np.prod(dim)); w = np.zeros(size, 'f4'); V = [np.zeros(size, 'f4') for _ in range(3)]
for e in np.ndindex(2, 2, 2):
    ww = np.prod(np.where(np.array(e), r, 1 - r), 1); j = flat(c + e); w += np.bincount(j, ww, size).astype('f4')
    for a in range(3): V[a] += np.bincount(j, ww * n[:, a], size).astype('f4')
dens = np.maximum(w, np.median(w[w > .5]) * .25); ks = np.meshgrid(*[2 * np.pi * fft.fftfreq(d) for d in dim[:2]], 2 * np.pi * fft.rfftfreq(dim[2]), indexing='ij', sparse=True); k2 = 2 * sum(1 - np.cos(k) for k in ks); k2[0, 0, 0] = 1; s = 0
for a in range(3): s = s - 1j * np.sin(ks[a]) * fft.rfftn((V[a] / dens).reshape(dim), workers=8)
s = s * np.exp(-.5 * k2 * .5) / k2 * -1; chi = fft.irfftn(s, dim, workers=8).astype('f4') * -1; del s, V
sub = np.random.default_rng(0).choice(len(p), 200000); at = nd.map_coordinates(chi, ((p[sub] - org) / h - .5).T, order=1); iso = np.median(at); corner = chi[:3, :3, :3].mean(); f = (chi - iso) * np.sign(iso - corner)
grad = np.median(np.linalg.norm(np.stack([nd.map_coordinates(np.gradient(f, axis=a), ((p[sub[:50000]] - org) / h - .5).T, order=1) for a in range(3)]), axis=0)); f = np.clip(.5 + f / grad / 3, 0, 1); print('solved', dim, 'spread', round(float(np.std(at) / grad), 2), 'cells', round(time.time() - t0), 's')
if len(sys.argv) > 4: env = {'np': np, 'nd': nd}; exec(open(sys.argv[4], encoding='utf8').read(), env); f = env['carve'](*[((np.arange(d) + .5) * h + org[a]).astype('f4').reshape([-1 if a == b else 1 for b in range(3)]) for a, d in enumerate(dim)], f, h)
lab, k = nd.label(f > .5); big = 1 + np.argmax(np.bincount(lab.ravel())[1:]); f = np.where(nd.binary_dilation(lab == big, iterations=2), f, 0); hole, k = nd.label(f <= .5); f = np.where((hole > 0) & (hole != hole[0, 0, 0]), 1, f)
v, t, _, _ = marching_cubes(np.asarray(f, 'f4'), .5); v = (v + .5) * h + org; v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]; s = trimesh.Trimesh(v, t, process=False)   # y up to z up
if s.volume < 0: s.invert()
s.export(out); print('SKIN', len(v), 'vertices', len(t), 'faces, closed', s.is_watertight, round(time.time() - t0), 's')
