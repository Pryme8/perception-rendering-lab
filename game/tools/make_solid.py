"""Fills a generated surface solid, so leaks, foam and inner crumbs disappear.  python make_solid.py in.glb out.ply [cells]
Marks the cells the surface passes through, floods the outside, and keeps everything the flood cannot reach."""
import sys, json, struct, numpy as np
from scipy import ndimage as nd
src, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 240
b = open(src, 'rb').read(); jl = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + jl]); bin_ = b[28 + jl:]
def acc(i): a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = {5126: 'f4', 5125: 'u4', 5123: 'u2'}[a['componentType']]; n = {'SCALAR': 1, 'VEC3': 3}[a['type']]; return np.frombuffer(bin_, t, a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, n)
pr = J['meshes'][0]['primitives'][0]; P = acc(pr['attributes']['POSITION']).astype('f8'); T = acc(pr['indices']).reshape(-1, 3).astype('i8')
lo, hi = P.min(0), P.max(0); h = (hi - lo).max() / N; pad = 8; shape = np.ceil((hi - lo) / h).astype(int) + 2 * pad + 1
A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; g = np.zeros(shape, bool)
for u, v in ((0, 0), (1, 0), (0, 1), (.5, .5), (.5, 0), (0, .5), (1 / 3, 1 / 3)): k = ((A + (B - A) * u + (C - A) * v - lo) / h + pad).astype(int); g[k[:, 0], k[:, 1], k[:, 2]] = True
dist = nd.distance_transform_edt(~g); tries = []
for r in range(0, 9):  # seal leaks: try growing radii, then take the smallest that already holds nearly all the volume
    lab, n = nd.label(dist > r); solid = lab != lab[0, 0, 0]
    if r: solid = nd.distance_transform_edt(solid) > r
    tries.append(solid | g)
vol = [t.sum() for t in tries]; r = next(k for k, v in enumerate(vol) if v > .85 * vol[-1]); solid = tries[r]
lab, n = nd.label(solid); solid = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
print('SOLID seal radius', r, 'volumes', [round(v / vol[-1], 2) for v in vol])
f = nd.gaussian_filter(solid.astype('f4'), .9)
# surface nets
s = f > .5; cell = np.zeros(np.array(s.shape) - 1, 'u1')
for i in (0, 1):
    for j in (0, 1):
        for k in (0, 1): cell += s[i:s.shape[0] - 1 + i, j:s.shape[1] - 1 + j, k:s.shape[2] - 1 + k]
act = (cell > 0) & (cell < 8); idx = -np.ones(cell.shape, 'i8'); c = np.argwhere(act); idx[act] = np.arange(len(c)); V = np.zeros((len(c), 3)); W = np.zeros(len(c))
for ax in range(3):
    o = [a for a in range(3) if a != ax]
    for d0 in (0, 1):
        for d1 in (0, 1):
            p = c.copy(); p[:, o[0]] += d0; p[:, o[1]] += d1; q = p.copy(); q[:, ax] += 1; a, e = f[tuple(p.T)], f[tuple(q.T)]; m = (a > .5) != (e > .5); t = np.where(m, (.5 - a) / np.where(m, e - a, 1), 0); x = p.astype('f8'); x[:, ax] += t; V[m] += x[m]; W[m] += 1
V /= W[:, None]; F = []
for ax in range(3):
    o0, o1 = (ax + 1) % 3, (ax + 2) % 3; sl = [slice(1, -1)] * 3; n = s.shape[ax]; a = np.take(s, range(0, n - 1), ax); e = np.take(s, range(1, n), ax); m = a != e; p = np.argwhere(m); p = p[(p[:, o0] > 0) & (p[:, o1] > 0)]; up = np.take(s, range(0, n - 1), ax)[tuple(p.T)]
    def at(x, y): q = p.copy(); q[:, o0] -= x; q[:, o1] -= y; return idx[tuple(q.T)]
    q = np.stack([at(1, 1), at(0, 1), at(0, 0), at(1, 0)], 1); q[~up] = q[~up][:, ::-1]; F.append(q)
F = np.concatenate(F); V = ((V - pad + .5) * h + lo)[:, [0, 2, 1]] * [1, -1, 1]  # y up to z up
with open(out, 'wb') as fo:
    fo.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n'.encode()); fo.write(V.astype('<f4').tobytes()); r_ = np.zeros(len(F), dtype=[('n', 'u1'), ('v', '<i4', 4)]); r_['n'] = 4; r_['v'] = F; fo.write(r_.tobytes())
print('SOLID', len(V), 'vertices', len(F), 'faces')
