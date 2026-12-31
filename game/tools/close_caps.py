"""Closes the small hole at the crown of every mushroom cap in finished models, without touching their paint.
python close_caps.py model.glb ...     the simplified caps of grow_shrooms.py once began a little way from their middle; new ones no longer do"""
import sys, json, struct, numpy as np
TYPE = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)
for f in sys.argv[1:]:
    raw = open(f, 'rb').read(); n = struct.unpack_from('<I', raw, 12)[0]; J = json.loads(raw[20:20 + n]); B = bytearray(raw[28 + n:28 + n + struct.unpack_from('<I', raw, 20 + n)[0]]); closed = []
    def read(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(TYPE[a['componentType']]); w = WIDE[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride', t.itemsize * w)
        return np.stack([np.frombuffer(B, t, w, o + k * s) for k in range(a['count'])]) if s != t.itemsize * w else np.frombuffer(B, t, a['count'] * w, o).reshape(-1, w).copy()
    def write(i, x, target):
        a = J['accessors'][i]; x = x.astype(TYPE[a['componentType']]); B.extend(b'\0' * (-len(B) % 4)); J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=x.nbytes, target=target)); B.extend(x.tobytes()); a.update(bufferView=len(J['bufferViews']) - 1, count=len(x)); a.pop('byteOffset', None)
        if 'min' in a: a['min'], a['max'] = x.min(0).tolist(), x.max(0).tolist()
    for m in J['meshes']:
        for p in m['primitives']:
            A = {k: read(i) for k, i in p['attributes'].items()}; I = read(p['indices']).reshape(-1, 3).astype(int); P, N, U = A['POSITION'], A['NORMAL'].astype(float), A['TEXCOORD_0']; w = np.unique(np.round(P * 2e4).astype(int), axis=0, return_inverse=True)[1].reshape(-1); T = w[I]
            E = {}; [E.setdefault((T[t, k], T[t, (k + 1) % 3]), (I[t, k], I[t, (k + 1) % 3])) for t in range(len(T)) for k in range(3) if T[t, k] != T[t, (k + 1) % 3]]; rim = {a: (b, v) for (a, b), v in E.items() if (b, a) not in E}; done = set(); add = {k: [] for k in A}; tri = []; base = len(P)
            for a0 in list(rim):
                if a0 in done: continue
                loop, a = [], a0
                while a in rim and a not in done: done.add(a); loop.append(rim[a][1]); a = rim[a][0]
                if a != a0 or not 4 <= len(loop) <= 40: continue
                ids = np.array(loop); q = P[ids[:, 0]]; c = q.mean(0); r = np.linalg.norm(q - c, axis=1); up = N[ids[:, 0]].mean(0); up /= np.linalg.norm(up) + 1e-9
                if up[1] < .3 or r.max() > .06 or r.max() > 2.2 * r.min(): continue      # the lower ends of the caps look down, round their stems
                ring = np.unique(I[np.isin(I, ids[:, 0]).any(1)]); near = ring[np.linalg.norm(U[ring] - U[ids[:, 0]].mean(0), axis=1) < .1]; X = np.c_[P[near] - c, np.ones(len(near))]; uv = np.linalg.lstsq(X, U[near].astype(float), rcond=None)[0][3]; k = base + len(add['POSITION']); lift = np.mean([(P[v] - c) @ up for v in ids[:, 0]])
                for key in A: add[key].append({'POSITION': c + up * r.mean() * .10, 'NORMAL': up, 'TEXCOORD_0': uv}.get(key, A[key][ids[0, 0]]))
                tri += [(b, a, k) for a, b in loop]; closed.append((round(float(r.mean()), 3), len(loop), np.round(uv, 3).tolist(), round(float(np.linalg.norm(U[ids[:, 0]] - uv, axis=1).max()), 3)))
            if tri:
                [write(i, np.r_[A[k], np.array(add[k], dtype=float)], 34962) for k, i in p['attributes'].items()]; write(p['indices'], np.r_[I, np.array(tri)].reshape(-1, 1), 34963)
    B.extend(b'\0' * (-len(B) % 4)); J['buffers'][0]['byteLength'] = len(B); t = json.dumps(J, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4)
    if closed: open(f, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(t) + len(B), len(t), 0x4E4F534A) + t + struct.pack('<II', len(B), 0x004E4942) + bytes(B))
    print(f, len(closed), 'caps closed', closed[:3])
