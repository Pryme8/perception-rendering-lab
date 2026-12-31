"""Real cogs from the painted ones: the painted body stays, the old teeth come off, and new ones go on. All teeth of all cogs have one size,
so the radius follows from the number of teeth and any two cogs mesh.   python regear.py concept/temple/shapes/kit
Paint and bumps of a new tooth are those of an old tooth (or of the rim); nothing is painted again."""
import sys, os, io, json, math, struct, numpy as np
from PIL import Image
K = sys.argv[1] + '/'; M = 2 * 3.68 / 36; ADD, DED, PRESS, PLAY = .17, .20, math.radians(22), .010      # tip and root from the meeting circle, slant of the push, room between two teeth. Turning pairs from 6 to 36 teeth never overlap (deep/works.js has the same M)
def flanks(n, k):
    """Real gear teeth: height over the meeting circle and half width, from root to tip (involute flanks, k places)."""
    R = n * M / 2; rb = R * math.cos(PRESS); inv = lambda a: math.tan(a) - a; return tuple((r - R, r * math.sin(math.pi / 2 / n - PLAY / 2 / R + inv(PRESS) - inv(math.acos(min(rb / r, 1))))) for r in [R - DED] + list(np.linspace(max(rb, R - DED * .75), R + ADD, k)))
# name: source, teeth, scale through the axle, half thickness of a tooth, outer radius of the old body, tyre over the old tooth holes, plug in the middle, size of its pictures
COGS = {'cog-wood-16': ('gear-peg', 16, 1, .15, 1.504, 0, 0, 1024), 'cog-stone-36': ('gear-sun', 36, 1, .28, 3.373, 1, 0, 2048), 'cog-bronze-16': ('gear-bronze', 16, 1, .17, 1.5, 1, 1, 1024),
        'cog-bronze-10': ('gear-bronze', 10, .9, .16, 1.5, 1, 1, 512), 'cog-bronze-11': ('gear-bronze', 11, .8, .15, 1.5, 1, 0, 512), 'cog-bronze-8': ('gear-bronze', 8, .8, .15, 1.5, 1, 0, 512), 'cog-bronze-6': ('gear-bronze', 6, .8, .15, 1.5, 1, 0, 512)}
def read(f):
    b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); B = b[28 + n:]; V = J['bufferViews']; raw = lambda v: B[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
    def acc(i): a = J['accessors'][i]; t = {5126: 'f4', 5123: 'u2', 5125: 'u4'}[a['componentType']]; w = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]; return np.frombuffer(raw(V[a['bufferView']]), t, a['count'] * w).reshape(-1, w)
    p = J['meshes'][0]['primitives'][0]; A = p['attributes']; return acc(A['POSITION']).astype(float), acc(A['NORMAL']).astype(float), acc(A['TEXCOORD_0']).astype(float), acc(p['indices']).ravel().reshape(-1, 3).astype(int), J, [raw(V[i['bufferView']]) for i in J['images']]
def write(f, P, N, U, T, J, pics):
    out = b''; views = []; add = lambda d: (views.append(dict(buffer=0, byteOffset=len(out), byteLength=len(d))), d + b'\0' * (-len(d) % 4))[1]
    for d in (P.astype('f4').tobytes(), N.astype('f4').tobytes(), U.astype('f4').tobytes(), T.astype('u4').tobytes(), *pics): out += add(d)
    a = lambda i, n, t, c=5126, **k: dict(bufferView=i, componentType=c, count=n, type=t, **k); q = {k: J[k] for k in ('materials', 'textures', 'samplers', 'asset')}
    q |= dict(images=[dict(bufferView=4 + i, mimeType=m['mimeType'], name=m['name']) for i, m in enumerate(J['images'])], accessors=[a(0, len(P), 'VEC3', min=P.min(0).tolist(), max=P.max(0).tolist()), a(1, len(P), 'VEC3'), a(2, len(P), 'VEC2'), a(3, T.size, 'SCALAR', 5125)], bufferViews=views, buffers=[dict(byteLength=len(out))], meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])], nodes=[dict(mesh=0, name='cog')], scenes=[dict(nodes=[0])], scene=0)
    j = json.dumps(q, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); open(f, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(out)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(out), b'BIN\0') + out)
class Paint:
    """Where on the picture a place on the old cog lies: the nearest triangle that faces the same way."""
    def __init__(s, P, U, T): s.a, s.b, s.c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; s.U = U[T]; n = np.cross(s.b - s.a, s.c - s.a); s.n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12); s.k = np.linalg.norm(n, axis=1); s.d = np.sqrt(np.abs(np.cross(s.U[:, 1] - s.U[:, 0], s.U[:, 2] - s.U[:, 0])).sum() / s.k.sum())
    def tri(s, q, n):
        """The triangle under the middle of a face."""
        m = q.mean(0); u, v, w = s.b - s.a, s.c - s.a, m - s.a; uu, uv, vv, wu, wv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (w * u).sum(1), (w * v).sum(1); D = uu * vv - uv * uv + 1e-15; x = np.clip((vv * wu - uv * wv) / D, 0, 1); y = np.clip((uu * wv - uv * wu) / D, 0, 1); e = np.maximum(x + y, 1); g = s.a + u * (x / e)[:, None] + v * (y / e)[:, None]; d = np.linalg.norm(g - m, axis=1) + .5 * (1 - s.n @ n) + 9 * (s.k < 1e-6); return int(d.argmin()), d.min()
    def at(s, q, n):
        """Picture places of the corners of a face: the plane map of the one triangle under its middle, so a face never spans two patches."""
        i, d = s.tri(q, n); u, v = s.b[i] - s.a[i], s.c[i] - s.a[i]; A = np.stack([u, v, s.n[i]], 1); x = np.linalg.solve(A, (q - s.a[i]).T).T; return s.U[i, 0] + x[:, :1] * (s.U[i, 1] - s.U[i, 0]) + x[:, 1:2] * (s.U[i, 2] - s.U[i, 0]), d
def build(name):
    src, teeth, ky, half, body, tyre, plug, size = COGS[name]; os.makedirs(K + name, exist_ok=True); R = teeth * M / 2; L = json.load(open(K + src + '/levels.json')); use = [('painted', 0)] + [('level-1', 1)] * (src != 'gear-bronze') + [('level-2', 2)] * (src != 'gear-bronze' and L['levels'][2]['use']); root = R - DED; k = min(1.02 if src == 'gear-sun' else 9, (root + .012) / body); levels = []
    B = np.load(K + src + '/blocks.npz'); bv, bp, bk = B['v'].astype(float), B['part'], B['kind']; old = [i for i in range(len(bk)) if np.hypot(bv[bp == i][:, 0], bv[bp == i][:, 2]).max() > body * 1.06]; PROFILE = flanks(teeth, 3); ot = [bv[bp == i] for i in old]; o0 = min(np.hypot(v[:, 0], v[:, 2]).min() for v in ot); o1 = max(np.hypot(v[:, 0], v[:, 2]).max() for v in ot); oh = max(np.abs(v[:, 1]).max() for v in ot); oa = [math.atan2(v[:, 2].mean(), v[:, 0].mean()) for v in ot]; ow = np.ptp((lambda v, a: v[:, 2] * math.cos(a) - v[:, 0] * math.sin(a))(ot[0], oa[0])) / 2
    for f, lv in use:
        P, N, U, T, J, pics = read(K + src + f'/{f}.glb'); paint = Paint(P, U, T); r = np.hypot(P[:, 0], P[:, 1]); T0 = T[(r[T] < body * 1.012 + .01).all(1)]; V, I, W = [P * [k, k, ky]], [T0], [U]; NN = [N * [1 / k, 1 / k, 1 / ky]]; n_ = len(P)
        def face(q, old_q, uv=None):      # q: corners round a flat face, counted against the clock from outside
            nonlocal n_; q = np.array(q, float); n = np.cross(q[1] - q[0], q[2] - q[0]); n /= np.linalg.norm(n); 
            if uv is None: g = np.array(old_q, float); m = np.cross(g[1] - g[0], g[2] - g[0]); m /= np.linalg.norm(m); uv = paint.at(g, m)[0]
            V.append(q); NN.append(np.tile(n, (len(q), 1))); W.append(uv); I.append(np.array([[0, i, i + 1] for i in range(1, len(q) - 1)]) + n_); n_ += len(q)
        PROFILE = flanks(teeth, 3 if lv else 5); be = .018; inner = root - (.10 if src != 'gear-peg' else .13)
        for t in range(teeth):
            a = 2 * math.pi * t / teeth; b = oa[t % len(oa)]; ring = []; ringo = []
            for h, w in ((inner - R, PROFILE[0][1]),) + PROFILE:      # outline of the tooth from root to tip, with bevelled edges; next to every corner its place on the old tooth
                e = min(be, w * .4); s = np.array([(-w, -half + e), (-w + e, -half), (w - e, -half), (w, -half + e), (w, half - e), (w - e, half), (-w + e, half), (-w, half - e)]); fr = (h - inner + R) / (ADD - inner + R); g = o0 + .03 + (o1 - o0 - .05) * fr; hw = ow * (1 - .3 * fr)
                put = lambda rad, s, c: [(rad * math.cos(c) - x * math.sin(c), rad * math.sin(c) + x * math.cos(c), y) for x, y in s]; ring.append(put(R + h, s, a)); ringo.append(put(g, s / [w, half] * [hw, oh], b))
            tip = np.array(ring[-1]); mid = tip.mean(0); cap = mid + (tip - mid) * [.75] * 1 + np.array([math.cos(a), math.sin(a), 0]) * be; to = np.array(ringo[-1]); mo = to.mean(0); co = mo + (to - mo) * .75 + np.array([math.cos(b), math.sin(b), 0]) * be; ring.append(cap); ringo.append(co)
            for i in range(len(ring) - 1):
                for j in range(8): j1 = (j + 1) % 8; face([ring[i][j], ring[i][j1], ring[i + 1][j1], ring[i + 1][j]], [ringo[i][j], ringo[i][j1], ringo[i + 1][j1], ringo[i + 1][j]])
            face(ring[-1], ringo[-1])
        if tyre:      # a band over the holes the old teeth leave; its paint is the front of the rim just inside
            F = P[(r > body * .97) & (r < body * 1.01)][:, 2]; y0, y1 = F.min() * ky - .004, F.max() * ky + .004; ro = body * k + .012; ri = body * k * (.955 if src != 'gear-sun' else .985); m = 96 if src == 'gear-sun' else max(24, teeth * 4); e = min(.02, .03 * ro); prof = [(ri, y1), (ro - e, y1), (ro, y1 - e), (ro, y0 + e), (ro - e, y0), (ri, y0)]; gl = [(body * .957, 1), (body * .985, 1), (body * .985, 1), (body * .957, 1), (body * .985, 1), (body * .957, 1)]; zf = P[r < body * 1.01][:, 2].max()
            for i in range(m):
                a0, a1 = 2 * math.pi * i / m, 2 * math.pi * (i + 1) / m; at = lambda q, a: (q[0] * math.cos(a), q[0] * math.sin(a), q[1])
                for j in range(5): A, C = prof[j], prof[j + 1]; r0, r1 = (body * .985, body * .955); face([at(A, a0), at(C, a0), at(C, a1), at(A, a1)], [at((r1, F.max()), a0), at((r0, F.max()), a0), at((r0, F.max()), a1), at((r1, F.max()), a1)])
        if plug:      # the square hole is filled by a square boss with the pin through it, so the cog sits on something
            q = .46 * k; y = .13; c = [(-q, -q), (q, -q), (q, q), (-q, q)]; o = lambda s: [(x / q * .16 + 0, z / q * .16 + .57, .24) for x, z in c]; face([(x, z, y) for x, z in c], o(1)); face([(x, z, -y) for x, z in c[::-1]], o(1)[::-1])
        V, NN, W, T = np.concatenate(V), np.concatenate(NN), np.concatenate(W), np.concatenate(I); u, i = np.unique(T, return_inverse=True); V, NN, W, T = V[u], NN[u], W[u], i.reshape(-1, 3); NN /= np.linalg.norm(NN, axis=1)[:, None] + 1e-12
        if size < Image.open(io.BytesIO(pics[0])).size[0]:
            for i, p in enumerate(pics): x = Image.open(io.BytesIO(p)); s = x.size[0] * size // Image.open(io.BytesIO(pics[0] if i else p)).size[0] if 0 else min(size, x.size[0]); o = io.BytesIO(); x.resize((s, s), Image.LANCZOS).save(o, 'JPEG', quality=92); pics[i] = o.getvalue()
        write(K + name + f'/{f}.glb', V, NN, W, T, J, pics); old_l = L['levels'][lv]; levels.append(old_l | dict(level=lv, tris=len(T), use=True)); print(' ', name, f, len(T), 'triangles, outer radius', round(float(np.hypot(V[:, 0], V[:, 1]).max()), 3), 'half thickness', round(float(np.abs(V[:, 2]).max()), 3))
    while len(levels) < 3: levels.append(levels[-1] | dict(level=len(levels), use=False))
    json.dump(dict(size=2 * (R + ADD), levels=levels), open(K + name + '/levels.json', 'w'))
    v, p, kinds = [], [], []      # the stones of it, for whoever bumps into it (plan axes: y through the axle)
    for i in range(len(bk)):
        if i not in old: v.append(bv[bp == i] * [k, ky, k]); p.append(np.full(len(v[-1]), len(kinds))); kinds.append(bk[i])
    for t in range(teeth): a = 2 * math.pi * t / teeth; PROFILE = flanks(teeth, 3); w = np.array([((R + h) * math.cos(a) - s * x * math.sin(a), y, (R + h) * math.sin(a) + s * x * math.cos(a)) for h, x in ((inner - R, PROFILE[0][1]),) + PROFILE for s in (-1, 1) for y in (-half, half)]); v.append(w); p.append(np.full(len(w), len(kinds))); kinds.append(bk[old[0]])
    np.savez(K + name + '/blocks.npz', v=np.concatenate(v), part=np.concatenate(p), kind=np.array(kinds))
for n in sys.argv[2:] or COGS: build(n)
