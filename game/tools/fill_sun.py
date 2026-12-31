"""The sun wall had bare strips over and under its disc. Four stones close them: copies of long stones lower in the same wall, with their own paint.
python tools/fill_sun.py concept/temple/shapes/kit      (the files as they were are kept as *.bare-strip)"""
import sys, os, json, shutil, numpy as np
K = sys.argv[1]; D = K + '/wall-sun/'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); src = open(os.path.dirname(os.path.abspath(__file__)) + '/regear.py', encoding='utf8').read()
ns = {}; exec(src[src.index('import sys'):src.index('class Paint')], ns); read, write = ns['read'], ns['write']
def keep(f):
    if not os.path.exists(f + '.bare-strip'): shutil.copy2(f, f + '.bare-strip')
    return f + '.bare-strip'
b = np.load(keep(D + 'blocks.npz')); v, part = b['v'].astype(float), b['part']
box = lambda i: (v[part == i].min(0), v[part == i].max(0))
# stone to copy -> where it goes: from x to x, from z to z; how far its face stands out
WANT = [(3, -1.27, .05, 1.96, 2.43, -.56), (4, .07, 1.27, 1.96, 2.43, -.59), (4, -1.27, -.12, 5.13, 5.49, -.58), (3, -.10, 1.27, 5.13, 5.49, -.55)]
def moved(p, i, w):
    lo, hi = box(i); s = np.array([(w[2] - w[1]) / (hi[0] - lo[0]), 1, (w[4] - w[3]) / (hi[2] - lo[2])]); return (p - lo) * s + [w[1], w[5], w[3]], s
for f in ['painted'] + [q[:-4] for q in sorted(os.listdir(D)) if q.startswith('level-') and q.endswith('.glb')]:
    P, N, U, T, J, pics = read(keep(D + f + '.glb')); swap = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1); back = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1); up = P[:, 1].max() > 7      # y up in the file, z up here
    p, n = (swap(P), swap(N)) if up else (P, N); VP, VN, VU, VT = [P], [N], [U], [T]; c = len(P); got = []
    for w in WANT:
        lo, hi = box(w[0]); m = p[T].mean(1); t = T[((m > lo - .012) & (m < hi + .012)).all(1) & (m[:, 1] < .28)]; u, i = np.unique(t, return_inverse=True); q, s = moved(p[u], w[0], w); k = n[u] / s; k /= np.linalg.norm(k, axis=1)[:, None] + 1e-12
        VP.append(back(q) if up else q); VN.append(back(k) if up else k); VU.append(U[u]); VT.append(i.reshape(-1, 3) + c); c += len(u); got.append(len(t))
    write(D + f + '.glb', np.concatenate(VP), np.concatenate(VN), np.concatenate(VU), np.concatenate(VT), J, pics); print(f, len(T), '->', len(T) + sum(got), got, 'y up' if up else 'z up')
q = {k: b[k] for k in b.files}; nv, np_, kind, at = [q['v']], [part], [q['kind']], len(q['kind'])
for i, w in enumerate(WANT): nv.append(moved(v[part == w[0]], w[0], w)[0].astype(q['v'].dtype)); np_.append(np.full((part == w[0]).sum(), at + i, part.dtype)); kind.append(q['kind'][[w[0]]])
extra = {k: np.concatenate([q[k], q[k][[w[0] for w in WANT]]]) if q[k].shape[:1] == (at,) else q[k] for k in q if k not in ('v', 'part', 'kind')}
np.savez(D + 'blocks.npz', v=np.concatenate(nv), part=np.concatenate(np_), kind=np.concatenate(kind), **extra); print('stones', at, '->', at + 4)
