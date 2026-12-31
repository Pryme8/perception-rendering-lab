"""Plants that are grown, not built: bundles of twisting strands that run over the real stones of the temple and melt into each other.  Processor only.
python grow.py out_folder piece [piece ...]      writes out/<piece>/high.npz (V, T, color C, glow E, targets) for grow_finish.py
A strand is a chain of soft balls; the surface is where their summed density is 1, so joints and forks are smooth whatever meets there."""
import sys, os, json, math, time, numpy as np, scipy.ndimage as nd
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes
T_ = os.path.dirname(os.path.abspath(__file__)); TEMPLE = T_ + '/../concept/temple/'; A_ = 5.; GAP = .45; NORM = sum(math.exp(-A_ * (math.hypot(1, j * GAP) - 1)) for j in range(-6, 7)); unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
WHEEL = (38., 14.2, 2.9, 6.05, 1.6)      # the great wheel turns: x, y, z of its axle, radius, half width (temple_layout.py). Only root-grip may reach in
class Host:
    """Distance to the stones standing in a box of the laid-out temple; negative inside."""
    def __init__(s, lo, hi, h=.05, only=None, items=None, wheel=False):
        s.lo, s.h = np.array(lo, float), h; dim = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 1; G = np.zeros(dim, bool); ax = [s.lo[i] + h * np.arange(dim[i]) for i in range(3)]; kit = {}
        for q in items if items is not None else json.load(open(TEMPLE + 'layout.json'))['items']:
            f = f"{TEMPLE}shapes/kit/{q['p']}/blocks.npz"
            if not os.path.exists(f) or q.get('lie') or q.get('roll') or (q['p'] == 'wheel' and not wheel): continue
            if q['p'] not in kit: B = np.load(f); kit[q['p']] = [B['v'][B['part'] == i].astype(float) for i in range(len(B['kind'])) if B['kind'][i] != 'carve']
            c, n = math.cos(math.radians(q['a'])), math.sin(math.radians(q['a'])); S = np.array(q.get('s') or [1, 1, 1]); O = np.array([q['x'], q['y'], q['z']])
            for v in kit[q['p']]:
                w = v * S; w = np.c_[w[:, 0] * c - w[:, 1] * n, w[:, 0] * n + w[:, 1] * c, w[:, 2]] + O; a = np.maximum(np.floor((w.min(0) - s.lo) / h).astype(int), 0); b = np.minimum(np.ceil((w.max(0) - s.lo) / h).astype(int) + 1, dim)
                if (a >= b).any(): continue
                try: e = np.unique(np.round(ConvexHull(w).equations, 4), axis=0)
                except Exception: continue
                m = np.full(b - a, -9.); g = [ax[i][a[i]:b[i]] for i in range(3)]
                for p in e: m = np.maximum(m, (g[0] * p[0])[:, None, None] + (g[1] * p[1])[None, :, None] + (g[2] * p[2] + p[3])[None, None, :])
                G[tuple(slice(a[i], b[i]) for i in range(3))] |= m < 0
        G = nd.binary_closing(G, iterations=2); s.D = nd.gaussian_filter((nd.distance_transform_edt(~G) - nd.distance_transform_edt(G)) * h, 1.0).astype('f4'); s.g = np.stack(np.gradient(s.D, h), 0)
    def at(s, P): return nd.map_coordinates(s.D, ((np.atleast_2d(P) - s.lo) / s.h).T, order=1, mode='nearest')
    def one(s, p):
        i = np.clip(((p - s.lo) / s.h).round().astype(int), 0, np.array(s.D.shape) - 1); return float(s.D[tuple(i)]), unit(s.g[(slice(None), *i)])
class Plant:
    def __init__(s, seed=1, host=None): s.R = np.random.default_rng(seed); s.host = host; s.B = []; s.n = 0; s.lines = []
    def wave(s): a, p, f = s.R.uniform(.5, 1, 4), s.R.uniform(0, 7, 4), np.array([.7, 1.3, 2.3, 4.1]) * s.R.uniform(.8, 1.25, 4); return lambda x: float((a / f ** .6 * np.sin(f * x + p)).sum() / 1.6)
    def path(s, p, v, R, L, pull=1., wander=1., hold=1., thin=.7, sink=.35, spin=0):
        """One root: falls, wanders, and clings to whatever stone is near."""
        p, v = np.array(p, float), unit(np.array(v, float)); st = max(.45 * R, .02); w1, w2, w3 = s.wave(), s.wave(), s.wave(); P, r = [], []; l = 0; nrm = np.array([0, 1., 0])
        while l < L:
            t = l / L; r_ = R * (1 - thin * t ** 1.4) * (1 + .13 * w3(l / (5 * R))) * min(1, .12 + (L - l) / (5 * R)); P.append(p.copy()); r.append(max(r_, .008)); d = 9.
            if s.host is not None: d, nrm_ = s.host.one(p); nrm = nrm_ if d < 1.2 else nrm
            down = np.array([0, 0, -1.]); near = d < .6; m_ = nrm if s.host is not None else np.array([math.cos(R * 50), math.sin(R * 50), 0]); side = unit(np.cross(down, m_) + 1e-6); x = l / (7 * R + .45); go = down * pull + side * (w1(x) * .85 * wander + spin) + m_ * w2(x) * (0 if near else .45 * wander)
            if near: go = go - m_ * (go @ m_) * .9
            if near and nrm[2] > .75: go = go * .4 + unit(v * [1, 1, 0]) * .9      # flat ground: keep crawling the way it came
            v = unit(v + (go - v) * min(st / (3.2 * R + .12), .5)); p = p + v * st
            if d < 1.2 * hold:
                e = d - sink * r_; p = p - nrm * np.clip(e, -.12, .12 if d < .35 else .03) * .5
                if d < .5: v = unit(v - nrm * (v @ nrm) * .7)
            m = r_ + .30; w = p - WHEEL[:3]
            if s.host is not None and not getattr(s, 'grips', 0) and math.hypot(w[0], w[2]) < WHEEL[3] + m and abs(w[1]) < WHEEL[4] + m: p[1] = WHEEL[1] + math.copysign(WHEEL[4] + m, w[1]); v = unit(v * [1, .2, 1])
            l += st
        return np.array(P), np.array(r)
    def add(s, P, r, kind=0, tint=None, res=GAP):
        """Puts a chain of balls along a line."""
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = [0.]
        while u[-1] < L[-1]: u.append(u[-1] + res * max(np.interp(u[-1], L, r), .006))
        u = np.array(u[:-1] or [0.]); Q = np.stack([np.interp(u, L, P[:, i]) for i in range(3)], 1); q = np.interp(u, L, r)
        if len(Q) < 3: return
        t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; N = np.zeros_like(t); n = unit(np.cross(t[0], [.3, .9, .2]))
        for i in range(len(t)): n = unit(n - t[i] * (n @ t[i])); N[i] = n
        s.B.append(np.c_[Q, q, t, N, u, np.full(len(u), s.n), np.full(len(u), kind), np.full(len(u), s.R.uniform() if tint is None else tint)]); s.n += 1
    def rope(s, P, r, m=5, twist=1., spread=.62, kind=0):
        """A thick root is several strands winding round each other; they loosen toward the end."""
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; n = unit(np.cross(t[0], [.2, .1, .97] if abs(t[0][2]) < .8 else [1, .1, 0])); N = []
        for i in range(len(t)): n = unit(n - t[i] * (n @ t[i])); N.append(n)
        N = np.array(N); B = np.cross(t, N); R0 = r.max(); tw = s.R.choice((-1, 1)) * twist
        for j in range(m):
            w, z, k = s.wave(), s.wave(), s.R.uniform(.38, .60); x = L / (6 * R0); f = 2 * math.pi * j / m + tw * L / (3.2 * R0) * .5 + np.array([.8 * w(q) for q in x]); o = spread * r * (1 + .35 * np.array([z(q) for q in x])); s.add(P + (N * np.cos(f)[:, None] + B * np.sin(f)[:, None]) * o[:, None], r * k * (1 + .12 * np.array([z(q * 1.7 + 3) for q in x])), kind)
    def root(s, p, v, R, L, m=None, forks=3, depth=0, **k):
        P, r = s.path(p, v, R, L, **k); s.lines.append((P, r)); m = m or (6 if R > .22 else 5 if R > .13 else 3 if R > .06 else 1); s.rope(P, r, m) if m > 1 else s.add(P, r)
        for i in range(forks):
            a = int(len(P) * s.R.uniform(.12, .85)); q = s.R.choice((-1, 1)) * s.R.uniform(.5, 1.0); t = unit(P[min(a + 1, len(P) - 1)] - P[max(a - 1, 0)]); n = s.host.one(P[a])[1] if s.host is not None else unit(s.R.normal(size=3)); d = unit(t * math.cos(q) + unit(np.cross(t, n)) * math.sin(q))
            c = r[a] * s.R.uniform(.38, .62)
            if c > .014 and depth < 3: s.root(P[a], d, c, L * (1 - a / len(P)) * s.R.uniform(.5, .95) + .3, forks=max(forks - 1, 1) if c > .03 else 0, depth=depth + 1, **k)
        return P, r
    def mesh(s, h):
        B = np.concatenate(s.B); lo = (B[:, :3] - 2.3 * B[:, 3:4]).min(0); dim = np.ceil(((B[:, :3] + 2.3 * B[:, 3:4]).max(0) - lo) / h).astype(int) + 2; F = np.zeros(dim, 'f4'); X = [lo[i] + h * np.arange(dim[i]) for i in range(3)]; print('  balls', len(B), 'grid', *dim, flush=True)
        for x, y, z, r in B[:, :4]:
            c = 1.95 * max(r, h * .7); r = max(r, h * .7); a = [int((q - c - lo[i]) / h) + 1 for i, q in enumerate((x, y, z))]; b = [int((q + c - lo[i]) / h) + 1 for i, q in enumerate((x, y, z))]; g = [(X[i][a[i]:b[i]] - q) ** 2 for i, q in enumerate((x, y, z))]
            F[a[0]:b[0], a[1]:b[1], a[2]:b[2]] += np.exp(-A_ * (np.sqrt(g[0][:, None, None] + g[1][None, :, None] + g[2][None, None, :]) / r - 1)).astype('f4')
        F = np.log(np.maximum(F / NORM, 1e-3)); V, T, _, _ = marching_cubes(F, 0.); near = nd.gaussian_filter((F > 0).astype('f4'), 3.); hol = nd.map_coordinates(near, V.T, order=1); V = V * h + lo; T = T[:, ::-1]
        e = V[T]; T = T[:, ::-1] if np.einsum('ij,ij->i', e[:, 0], np.cross(e[:, 1], e[:, 2])).sum() < 0 else T; return V, T, B, hol
def normals(V, T): f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n = np.stack([np.bincount(T.ravel(), np.repeat(f[:, i], 3), len(V)) for i in range(3)], 1); return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)
def fuzz(P, f, seed=0): R = np.random.default_rng(seed); return sum(np.sin(P @ (unit(R.normal(size=3)) * f * R.uniform(.7, 1.5)) + R.uniform(0, 7)) for _ in range(14)) / 14 ** .5
mix = lambda a, b, t: a + (np.asarray(b) - a) * np.clip(t, 0, 1)[:, None]; step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def bark(pl, h, moss=.5, wet=None):
    """Fibres along every strand, then the paint: dark in the folds, light on the backs, moss where rain would sit."""
    V, T, B, hol = pl.mesh(h); d, i = cKDTree(B[:, :3]).query(V, k=8); j = i[np.arange(len(V)), np.argmin(d / B[i, 3], 1)]; b = B[j]; q = V - b[:, :3]; th = np.arctan2((q * np.cross(b[:, 4:7], b[:, 7:10])).sum(1), (q * b[:, 7:10]).sum(1)); r = b[:, 3]; s_ = b[:, 10] / np.maximum(r, .02); n = normals(V, T)
    a = 1 - np.abs(np.sin(th * 2.5 + b[:, 11] * 1.7 + .55 * np.sin(s_ * .35 + b[:, 11]) + .25 * np.sin(s_ * .9))) ** .55; c = 1 - np.abs(np.sin(th * 4.5 + b[:, 11] * 2.9 - .5 * np.sin(s_ * .27))) ** .5; k = .11 * a + .05 * c; bark_ = b[:, 12] == 0; V = V - n * (k * np.minimum(r, .16) * bark_)[:, None]; n = normals(V, T)
    C = np.tile([.45, .325, .205], (len(V), 1)); C = mix(C, [.64, .49, .32], step(.52, .34, hol) * .9); C = mix(C, [.37, .24, .16], (b[:, 13] > .62) * .55); C = mix(C, [.12, .075, .05], step(.50, .74, hol)); C = mix(C, [.15, .095, .06], step(.35, 1.1, a + .5 * c) * .85); C = C * (1 + .10 * fuzz(V, 9))[:, None]
    m = step(.05, .75, n[:, 2] + .45 * fuzz(V, 3.1, 4) + .35 * step(.45, .6, hol) + (moss - .5) * 1.6) * bark_; C = mix(C, [.27, .37, .09], m * .9); C = mix(C, [.50, .63, .18], m * step(.2, .9, fuzz(V, 26, 5) * .4 + n[:, 2]) * .7)
    if wet is not None: C = C * (1 - .45 * step(wet + .5, wet, V[:, 2]))[:, None]
    if pl.host is not None: x = pl.host.at(V); T = T[(x[T] > -.05).any(1)]
    return V, T, np.clip(C, 0, 1), np.zeros_like(C)
def tube(P, r, sides, gap, grow=1.):
    """Clean rings along a line, closer together where it bends; the last ring closes to a point."""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.gradient(nd.gaussian_filter1d(P, 3, axis=0, mode='nearest'), axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; bend = np.r_[0, np.linalg.norm(np.diff(t, axis=0), axis=1)]; w = np.cumsum(np.r_[0, np.diff(L)] / (gap * max(r.max(), .02)) + bend * 1.1); m = max(int(math.ceil(w[-1])) + 1, 4); u = np.interp(np.linspace(0, w[-1], m), w, L); Q = np.stack([np.interp(u, L, P[:, i]) for i in range(3)], 1); q = np.interp(u, L, r) * grow; q[-1] *= .15
    t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; n = unit(np.cross(t[0], [.31, .87, .2])); V = []; f = np.arange(sides) * 2 * math.pi / sides
    for i in range(m): n = unit(n - t[i] * (n @ t[i])); V.append(Q[i] + q[i] * (np.cos(f)[:, None] * n + np.sin(f)[:, None] * np.cross(t[i], n)))
    I = np.arange(m * sides).reshape(m, sides); J = np.roll(I, -1, 1); return np.concatenate(V), np.concatenate([np.stack([I[:-1], J[:-1], J[1:]], -1).reshape(-1, 3), np.stack([I[:-1], J[1:], I[1:]], -1).reshape(-1, 3)])
def far_roots(p, thin, gap=11, more=0):
    M = [tube(P, r, (6 if r.max() > .12 else 4 if r.max() > .05 else 3) + more, gap, 1.12 if r.max() > .06 else 1) for P, r in p.lines if r.max() > thin]; V, T = pile(M)
    if p.host is not None: x = p.host.at(V); T = T[(x[T] > -.08).any(1)]
    u, k = np.unique(T, return_inverse=True); return V[u], k.reshape(-1, 3)
def pile(M): o = np.cumsum([0] + [len(m[0]) for m in M]); return np.concatenate([m[0] for m in M]), np.concatenate([m[1] + o[i] for i, m in enumerate(M)])
def join(*M): o = np.cumsum([0] + [len(m[0]) for m in M]); return tuple(np.concatenate([m[i] + (o[k] if i == 1 else 0) for k, m in enumerate(M)]) for i in range(4))
# --- the plants
def root_hang(R=3):
    """Hangs free from a ceiling joint: thick at the top, a beard of fine roots below."""
    p = Plant(R)
    for i in range(3): p.root([.35 * math.cos(2.1 * i), .3 * math.sin(2.1 * i), 0], [.1 * math.cos(2.1 * i), .1 * math.sin(2.1 * i), -1], [.27, .20, .15][i], [6.6, 5.2, 4.2][i], forks=4, wander=.75, pull=.55, thin=.8)
    for i in range(9): f = 2.4 * i; p.root([.55 * math.cos(f), .45 * math.sin(f), 0], [.15 * math.cos(f), .15 * math.sin(f), -1], .05, 1.8 + 2.8 * p.R.random(), forks=1, wander=.8, pull=.6)
    for i in range(7): f = .9 * i; p.root([.15 * math.cos(f), .15 * math.sin(f), -.12], [math.cos(f), math.sin(f), .02], .17, 1.2, forks=1, pull=.12, wander=.5, m=3)
    return bark(p, .018, .35), (8000, 3400, 0), {2: far_roots(p, .035)}
def cap(c, ax, R, seed, tall=.62, low=None):
    """A mushroom hat: domed, wavy at the rim, curled under, with gills."""
    U, W = low or (192, 90); f = np.linspace(0, 2 * math.pi, U, endpoint=False); t = np.linspace(0, 1, W) if low is None else np.interp(np.linspace(0, 1, W), [0, .5, .8, 1], [.02, .5, .68, 1]); prof = []
    for q in t:
        if q < .62: a = q / .62 * 1.62; prof.append((math.sin(min(a, 1.5708)) * (1 + .05 * max(a - 1.5, 0)), tall * (math.cos(a) if a < 1.5708 else -(a - 1.5708) * 1.9)))
        else: a = (q - .62) / .38; prof.append(((1 - a) * .97 + .1 * a, -.075 * tall + .30 * tall * a ** .8 * (1 - .12 * a)))
    x, z = np.array(prof).T; r_ = np.random.default_rng(seed); w = sum(a / (k - 1) * np.cos(k * f + b) for k, a, b in [(k, r_.uniform(.02, .055), r_.uniform(0, 7)) for k in (2, 3, 5)]); g = np.where(t > .64, 1, 0) * np.sin(math.pi * np.clip((t - .63) / .35, 0, 1)) ** .5; gill = np.abs(np.sin(f * 24)) ** .6 if low is None else np.full(U, .7)
    X = x[:, None] * (1 + w * x[:, None] ** 2); Z = z[:, None] + 2.2 * np.roll(w, round(U / 21.3)) * x[:, None] ** 3 * .6 - .055 * g[:, None] * gill * x[:, None]; q = np.stack([X * np.cos(f), X * np.sin(f), Z], -1).reshape(-1, 3) * R; a = unit(np.array(ax, float)); u = unit(np.cross([.1, 1, 0], a)); V = q @ np.stack([u, np.cross(a, u), a]) + np.array(c)
    I = np.arange(U * W).reshape(W, U); J = np.roll(I, -1, 1); T = np.concatenate([np.stack([I[:-1], I[1:], J[1:]], -1).reshape(-1, 3), np.stack([I[:-1], J[1:], J[:-1]], -1).reshape(-1, 3)]); 
    if low: return V, T
    tt = np.repeat(t, U); xx = np.repeat(x, U); under = tt > .63
    C = mix(np.tile([.055, .20, .21], (len(V), 1)), [.10, .47, .44], step(.45, 1.02, xx)); spots = r_.uniform(size=(16, 2)) * [.44, 2 * math.pi] + [.05, 0]; sp = np.zeros(len(V)); Q = q / R
    for a_, b_ in spots: e = math.sin(a_ / .62 * 1.62); c_ = np.array([e * math.cos(b_), e * math.sin(b_), tall * math.cos(a_ / .62 * 1.62)]); sp = np.maximum(sp, step(1.05, .6, np.linalg.norm(Q - c_, axis=1) / r_.uniform(.05, .11)))
    C = mix(C, [.50, .86, .76], sp * ~under); V = V + normals(V, T) * (sp * ~under * .018 * R)[:, None]; G = np.tile(gill, W); C[under] = mix(np.tile([.10, .52, .49], (under.sum(), 1)), [.45, .95, .85], G[under]); E = np.zeros_like(C); E[under] = np.array([.10, .85, .74]) * (.35 + .65 * (1 - G[under]) + .2)[:, None]; E += np.array([.05, .45, .38]) * (sp * ~under)[:, None] * .8; E[~under] += np.array([.02, .22, .19]) * step(.9, 1.03, xx[~under])[:, None]
    return V, T, np.clip(C, 0, 1), np.clip(E, 0, 1)
def mushrooms(spec, seed, mound=.5):
    p = Plant(seed); caps = []; low = {0: [], 1: [], 2: []}
    for k, (x, y, H, R, lx, ly) in enumerate(spec):
        t = np.linspace(0, 1, 40)[:, None]; b = np.array([x, y, -.05]); e = b + [lx, ly, H]; P = b * (1 - t) ** 2 + 2 * (b + [lx * .05, ly * .05, H * .6]) * t * (1 - t) + e * t ** 2; r = R * (.15 + .16 * (1 - t[:, 0]) ** 5 + .05 * t[:, 0] ** 5); p.add(P, r, 1); hat = (e - np.array([0, 0, .10 * R]), P[-1] - P[-5] + np.array([0, 0, .02]), R, seed * 10 + k); caps.append(cap(*hat)); big = R > .2; [low[i].extend([cap(*hat, low=((26, 11), (16, 8), (9, 5))[i] if big else ((16, 9), (10, 6), (7, 4))[i]), tube(P, r * 1.02, (10, 7, 5)[i], (1.6, 3, 6)[i])]) for i in range(3)]
        p.add(np.array([P[27] + [0, 0, 0], P[28], P[30]]), np.full(3, R * .21), 1, res=.2)
    for i in range(22): f = 2.4 * i; g_ = mound * 2; q = .085 * i ** .62 * g_; p.add(np.array([[q * math.cos(f), q * math.sin(f), .0], [q * math.cos(f) + .02, q * math.sin(f), .015], [q * math.cos(f) + .05, q * math.sin(f), .0]]), np.full(3, max(.19 - .0055 * i, .07) * g_), 2, res=.1)
    V, T, B, hol = p.mesh(.009); j = cKDTree(B[:, :3]).query(V)[1]; n = normals(V, T); st = B[j, 12] == 1; V = V + n * np.where(st, 0, .010 * fuzz(V, 45, 2) + .012 * fuzz(V, 18, 3))[:, None]; z = V[:, 2]
    C = np.where(st[:, None], mix(np.tile([.40, .56, .50], (len(V), 1)), [.70, .85, .74], step(.05, .7, z)), mix(np.tile([.15, .23, .06], (len(V), 1)), [.42, .53, .16], step(-.2, 1.2, n[:, 2] + .5 * fuzz(V, 40, 8)))); C = C * (1 - .55 * step(.52, .8, hol))[:, None]; E = np.where(st[:, None], np.array([.03, .28, .24]) * step(.1, .8, z)[:, None], 0); T = T[(V[T][:, :, 2] > -.06).any(1)]
    p_ = np.concatenate([b[:, :3] for b in p.B if b[0, 12] == 2]); o_ = V[~st]; far = np.percentile(np.linalg.norm(o_[(o_[:, 2] > -.045) & (o_[:, 2] < .03)][:, :2], axis=1), 60)
    for i, (n, m) in enumerate(((22, 5), (14, 4), (8, 3))):      # the cushion: rings dropped onto the fine surface from above
        f = np.arange(n) * 2 * math.pi / n; g = V[~st]; tr = cKDTree(g[:, :2]); q = [[0, 0]] + [[far * (j / m) ** .8 * math.cos(a), far * (j / m) ** .8 * math.sin(a)] for j in range(1, m + 1) for a in f]; h_ = np.array([g[tr.query_ball_point(a, .035), 2].max() if tr.query_ball_point(a, .035) else -.04 for a in q]); h_[-n:] = -.05; F = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)] + [t_ for k in range(m - 1) for j in range(n) for t_ in ((1 + k * n + j, 1 + (k + 1) * n + j, 1 + (k + 1) * n + (j + 1) % n), (1 + k * n + j, 1 + (k + 1) * n + (j + 1) % n, 1 + k * n + (j + 1) % n))]; low[i].append((np.c_[q, h_], np.array(F)))
    return join((V, T, np.clip(C, 0, 1), E), *caps), {i: pile(low[i]) for i in low}
def two(a): return a[0], (0, 0, 0), a[1]
def mush_big(): return two(mushrooms([(0, 0, 1.05, .52, .10, .05), (.34, .16, .62, .33, .20, .10), (-.34, .10, .78, .30, -.17, .06), (.10, -.36, .40, .24, .06, -.15), (-.22, -.30, .24, .15, -.09, -.08), (.42, -.22, .20, .12, .08, -.04)], 5))
def mush_small(): return two(mushrooms([(0, 0, .42, .20, .05, .02), (.17, .06, .28, .14, .08, .04), (-.15, .08, .22, .11, -.07, .03), (.04, -.17, .15, .08, .02, -.06), (-.12, -.12, .10, .06, -.03, -.03)], 9, .19))
def boulder():
    p = Plant(4); q = np.array([[0, 0, .25], [.45, .1, .2], [-.4, .2, .15], [.1, -.4, .12], [-.1, .35, .4], [.2, .1, .55]]); r = [.62, .45, .42, .4, .42, .36]
    for a, b in zip(q, r): p.add(np.array([a, a + [.04, .01, .01], a + [.08, .02, 0]]), np.full(3, b), 2, 0, .05)
    V, T, B, hol = p.mesh(.02); n = normals(V, T); V = V + n * (.035 * fuzz(V, 3.5, 1) + .012 * fuzz(V, 11, 2))[:, None]; n = normals(V, T); m = step(.25, .6, n[:, 2] + .3 * fuzz(V, 4, 3)); V = V + n * (m * (.03 + .008 * fuzz(V, 50, 5)))[:, None]; C = mix(np.tile([.40, .33, .25], (len(V), 1)), [.52, .44, .33], .5 + .5 * fuzz(V, 6, 6)); C = mix(C, mix(np.tile([.20, .29, .07], (len(V), 1)), [.44, .54, .17], .5 + .5 * fuzz(V, 34, 7)), m); T = T[(V[T][:, :, 2] > -.06).any(1)]; return (V, T, np.clip(C, 0, 1), np.zeros_like(C)), (1400, 600, 250), {}
def site(lo, hi, seed, roots, small, wet=-1, drop=(.05, .11), want=(20000, 0, 0), thick=(.05, .11), h=.034):
    """Roots for one place in the temple. roots: (start, direction, thickness, length, forks, wander)."""
    p = Plant(seed, Host(lo, hi)); [p.root(a, d, R, L, forks=f, wander=w, thin=.62, **(k[0] if k else {})) for a, d, R, L, f, w, *k in roots]
    for a, b, n, d in small:
        for i in range(n): q = (i + p.R.uniform(.2, .8)) / n; p.root(np.array(a) * (1 - q) + np.array(b) * q, np.array(d) + p.R.uniform(-.4, .4, 3) * [1, 1, .2], p.R.uniform(*thick), p.R.uniform(3.5, 10), forks=2, wander=1.2)
    return bark(p, h, .45, wet), want, {1: far_roots(p, drop[0], 5, 1), 2: far_roots(p, drop[1], 16)}
def root_wall(): return site((54, 9.5, -4.5), (70.6, 19, 21.8), 11, [([65.6, 16.9, 20.6], [-.5, -.9, 0], .74, 27, 7, 1.15), ([61.6, 16.9, 20.6], [.4, -.9, 0], .46, 25, 6, 1.2), ([68.4, 16.7, 20.6], [-.2, -.9, 0], .40, 22, 5, 1.0), ([57.8, 16.7, 20.5], [.5, -.9, 0], .30, 19, 5, 1.3)], [((55.5, 16.6, 20.4), (69, 16.6, 20.4), 11, (0, -1, 0))], want=(26000, 0, 0))
def root_south(): return site((47, -19, -4.5), (70.6, -8.5, 21.8), 14, [([68.2, -16.9, 20.6], [-.4, .9, 0], .62, 26, 7, 1.1), ([56.4, -16.9, 20.6], [-.3, .9, 0], .50, 24, 6, 1.25), ([51.4, -16.7, 20.5], [.4, .9, 0], .30, 18, 5, 1.2), ([62.6, -16.7, 20.5], [.5, .9, 0], .26, 14, 5, 1.4)], [((49.5, -16.6, 20.4), (69, -16.6, 20.4), 13, (0, 1, 0))], want=(26000, 0, 0))
def root_door(): return site((36.5, 9.5, -4.5), (55, 19, 21.8), 21, [([41.9, 16.9, 20.6], [.4, -.9, 0], .48, 25, 6, .9), ([50.6, 16.9, 20.6], [-.5, -.9, 0], .62, 26, 7, .9), ([46.3, 16.7, 20.5], [.1, -.9, 0], .28, 13, 5, 1.4)], [((38, 16.6, 20.4), (53, 16.6, 20.4), 10, (0, -1, 0))], want=(24000, 0, 0))
def root_balcony(): return site((18.5, -19, -4.5), (30, 8, 14.8), 31, [([20.4, 3.6, 12.6], [1, -.2, 0], .44, 19, 6, .9), ([20.0, -6.9, 12.5], [1, .3, 0], .36, 18, 6, 1.1), ([20.5, -11.2, 12.4], [1, 0, 0], .22, 15, 4, 1.2)], [((21.2, -12, 12.3), (21.2, 5, 12.3), 10, (1, 0, 0))])
def root_column(): return site((48.5, -25.5, -4.5), (55.5, -18.5, 4.6), 41, [([53.2, -21.5, 2.6], [.3, .3, -1], .30, 11, 6, .7, {'spin': .55}), ([50.9, -22.4, 2.7], [-.3, 0, -1], .24, 10.5, 5, .8, {'spin': .45}), ([52.3, -23.1, 2.3], [0, -.3, -1], .16, 9, 4, 1., {'spin': -.6})], [], -1, (.03, .08), (10000, 0, 0), h=.022)
# --- the roots that hold the wheel. Each remembers its way out of the wall, so that the page can draw it back along that way (deep/grip.js)
def smooth_line(W, st):
    W = np.array(W, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1) ** .5)]; from scipy.interpolate import CubicHermiteSpline as H
    m = np.gradient(W, t, axis=0); m[1:-1] = ((W[1:-1] - W[:-2]) / (t[1:-1] - t[:-2])[:, None] - (W[2:] - W[:-2]) / (t[2:] - t[:-2])[:, None] + (W[2:] - W[1:-1]) / (t[2:] - t[1:-1])[:, None]); P = H(t, W, m)(np.linspace(0, t[-1], 1500)); return even(P, st)
def even(P, st, *also):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = np.linspace(0, L[-1], max(int(L[-1] / st) + 1, 4)); Q = np.stack([np.interp(u, L, P[:, i]) for i in range(3)], 1); return (Q, *[np.interp(u, L, a) for a in also]) if also else Q
def rim(a, r, y): return [WHEEL[0] + r * math.cos(math.radians(a)), WHEEL[1] + y, WHEEL[2] + r * math.sin(math.radians(a))]      # a place on the wheel: angle (0 toward the god, 90 up), distance from the axle, along the axle (minus: hall side)
def root_grip():
    # buckets lie between 5.0 and 6.05 m; the middle of one is at 25 + 22.5 k degrees. Spokes stand at 45 k degrees, 1.07 to 1.43 m to either side
    G = [(.27, [[44.3, 17.9, 9.5], [44.0, 17.1, 9.2], [43.3, 16.45, 8.5], rim(48, 6.42, 1.25), rim(48, 5.62, .45), rim(48, 5.66, -.5), rim(47, 6.40, -1.25), rim(43, 5.9, -2.0), rim(36, 4.7, -1.95), rim(27, 3.7, -1.3), rim(14, 2.9, -.55), rim(-4, 2.5, -.55), rim(-20, 2.8, -1.3), rim(-24, 3.4, -1.95), [41.3, 12.1, .7], [41.5, 12.0, -.4]]),
         (.23, [[39.4, 17.9, 9.4], [39.5, 17.0, 9.6], [39.5, 16.4, 9.5], rim(70, 6.40, 1.25), rim(70, 5.62, .4), rim(70, 5.66, -.5), rim(69, 6.38, -1.25), rim(72, 5.8, -2.0), rim(76, 4.6, -2.0), rim(70, 3.5, -1.35), rim(60, 2.4, -.7), rim(30, 1.45, -.8), rim(-15, 1.40, -1.0), rim(-55, 1.50, -1.35), rim(-72, 1.75, -1.95), rim(-84, 2.7, -2.1), rim(-86, 3.6, -2.1)]),
         (.16, [[40.2, 17.9, 5.0], [40.3, 17.0, 5.0], rim(22, 3.7, 2.2), rim(22, 3.3, 1.25), rim(18, 3.1, 0), rim(22, 3.3, -1.2), rim(15, 3.9, -1.9), rim(0, 4.3, -1.85), rim(-13, 4.0, -1.25), rim(-20, 3.4, -.5), rim(-32, 3.1, -.2)]),
         (.14, [[42.6, 17.9, 7.9], [43.1, 16.9, 7.0], rim(26, 6.34, 1.7), rim(25, 6.27, 1.2), rim(25, 5.6, .3), rim(25, 5.6, -.6), rim(24, 6.25, -1.25), rim(16, 6.15, -1.85), rim(3, 6.0, -1.95), rim(-9, 5.8, -2.0)])]
    p = Plant(23, Host((31, 10, -4.6), (50, 18.6, 14.2), .04, wheel=True)); p.grips = 1; p.tree = []
    for k, (R, W) in enumerate(G):
        P = smooth_line(W, .06); L = .06 * len(P); w1, w2, w3 = p.wave(), p.wave(), p.wave(); s_ = np.arange(len(P)) * .06; r_ = R * (1 - .62 * (s_ / L) ** 1.5) * (1 + .10 * np.array([w3(x / (5 * R)) for x in s_])) * np.minimum(1, .15 + (L - s_) / (5 * R)); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; side = np.cross(t, [.3, .9, .2]); side /= np.linalg.norm(side, axis=1)[:, None]
        P = P + side * (np.array([w1(x * 1.3) for x in s_]) * .10 * np.minimum(s_ / 2, 1))[:, None]
        for _ in range(14):      # settle: out of the wood and the stone, without kinks
            for i in range(int(1.1 / .06), len(P)):
                d, n = p.host.one(P[i]); e = .72 * r_[i] - d
                if e > 0: P[i] += n * min(e, .05)
            Q = nd.gaussian_filter1d(P, 2.2, axis=0, mode='nearest'); Q[:3] = P[:3]; Q[-1] = P[-1]; P = Q
        P, r_ = even(P, .06, r_); p.tree.append(dict(root=k, up=-1, at=0, P=P, r=r_)); me = len(p.tree) - 1; p.rope(P, r_, 6 if R > .2 else 4)
        def fork(up, n, deep):
            P, r_ = p.tree[up]['P'], p.tree[up]['r']
            for i in range(n):
                a = int(len(P) * (p.R.uniform(.22, .9) if deep else (i + p.R.uniform(.25, .75)) / n * .78 + .17)); c = r_[a] * p.R.uniform(.34, .55)
                if c < .016: continue
                t = unit(P[min(a + 1, len(P) - 1)] - P[a - 1]); n_ = p.host.one(P[a])[1]; q = p.R.choice((-1, 1)) * p.R.uniform(.5, .95); D, x = p.path(P[a], unit(t * math.cos(q) + unit(np.cross(t, n_)) * math.sin(q)), c, p.R.uniform(1.1, 2.6) * (.5 if deep else 1) * (.6 + 2 * R), wander=.9, pull=.6)
                D, x = even(D, .05, x); p.tree.append(dict(root=k, up=up, at=a, P=D, r=x)); j = len(p.tree) - 1; (p.rope(D, x, 3) if c > .06 else p.add(D, x))
                if not deep and c > .035: fork(j, 2, 1)
        fork(me, (9, 9, 5, 4)[k], 0)
    p.lines = [(q['P'], q['r']) for q in p.tree]; out = []; clear = []; UP = lambda P: np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
    for q in p.tree:      # every branch gets one whole way, from inside the wall through its parents to its own tip
        P, r_, up, at = q['P'], q['r'], q['up'], q['at']; own = 0; parts = [P]
        while up >= 0: u = p.tree[up]; parts.insert(0, u['P'][:at]); up, at = u['up'], u['at']
        W = np.concatenate(parts); own = len(W) - len(P); seg = np.linalg.norm(np.diff(W, axis=0), axis=1); S = np.r_[0, np.cumsum(seg)]; k = np.interp(np.arange(len(W)), [0, len(W) - 1], [0, len(W) - 1]); G_ = nd.gaussian_filter1d(W, 2.0, axis=0, mode='nearest') if own else W; near = np.exp(-((S - S[own]) / .25) ** 2)[:, None] if own else 0; W = W + (G_ - W) * near
        rr = np.concatenate([np.full(own, r_[0]), r_]); s0 = S[own]; W, rr = even(W, .08, rr); S1 = .08 * (len(W) - 1); w = W - WHEEL[:3]; hit = (np.hypot(w[:, 0], w[:, 2]) < WHEEL[3] + .12) & (abs(w[:, 1]) < WHEEL[4] + .12); inn = float(np.argmax(hit) * .08) if hit.any() else 1e3
        out.append(dict(root=q['root'], s0=round(float(max(s0, 0)), 3), p=np.round(np.c_[UP(W), rr], 3).ravel().tolist())); clear.append((q['root'], S1 - inn, S1))
    n = len(G); j = dict(step=.08, wheel=[WHEEL[0], WHEEL[2], -WHEEL[1], WHEEL[3], WHEEL[4]], roots=[dict(long=round(max(c[2] for c in clear if c[0] == k), 2), clear=round(max(c[1] for c in clear if c[0] == k) + .15, 2)) for k in range(n)], lines=out)
    json.dump(j, open(TEMPLE + 'shapes/grown/root-grip/grip.json', 'w'), separators=(',', ':')); print('  ways', len(out), j['roots'], flush=True)
    return bark(p, .020, .5, -1), (15000, 6500, 0), {2: far_roots(p, .045, 10)}
def vine(seed=2, n=6, wide=1.1, long=(1.6, 4.4), dens=.085):
    """Hanging stems with folded leaves, made light from the start: three versions with their own picture, nothing to bake."""
    out = []; W = 512; y, x = np.mgrid[0:W, 0:W] / W; I = np.zeros((W, W, 3)); k = np.stack([x, y], -1).reshape(-1, 2); g = lambda f, s: fuzz(np.c_[k * [1, 1], k[:, :1] * 0], f, s).reshape(W, W)
    I[:] = mix(np.tile([.25, .20, .10], (W * W, 1)), [.38, .42, .16], .5 + .5 * g(30, 1).ravel()).reshape(W, W, 3)      # left quarter: stem;  the rest: one leaf, base at the bottom, midrib in the middle
    u = (x - .25) / .75 * 2 - 1; vein = np.maximum(np.exp(-(u / .035) ** 2), .6 * np.exp(-((np.abs(np.sin((y - .55 * np.abs(u)) * 19))) / .16) ** 2) * (np.abs(u) < .85)); leaf = mix(np.tile([.13, .27, .06], (W * W, 1)), [.36, .52, .13], (.25 + .5 * y + .25 * g(14, 3)).ravel()); leaf = mix(leaf, [.62, .72, .30], (vein * .75).ravel()); leaf = mix(leaf, [.07, .15, .05], (step(.55, 1, np.abs(u)) * .45 + step(.18, 0, y) * .5).ravel()); on = x > .25; I[on] = leaf.reshape(W, W, 3)[on]
    for lv in range(3):
        R = np.random.default_rng(seed); pl = Plant(seed); V, T, U_ = [], [], []; c = 0
        for i in range(n):
            L = R.uniform(*long); a = np.array([wide * ((i + .5) / n - .5) * 2 + R.uniform(-.1, .1), R.uniform(-.10, .02), 0]); w1, w2 = pl.wave(), pl.wave(); m = (26, 13, 7)[lv]; t = np.linspace(0, 1, m); P = a + np.stack([.16 * np.array([w1(q * 2.2) - w1(0) for q in t]) * t ** .5, -.05 - .10 * np.sin(t * 2) + .07 * np.array([w2(q * 2.6) for q in t]) * t, -L * t], 1); sides = (6, 4, 3)[lv]; r_ = .017 * (1 - .75 * t); f = np.arange(sides) * 2 * math.pi / sides
            V += [np.stack([P[:, None, 0] + r_[:, None] * np.cos(f), P[:, None, 1] + r_[:, None] * np.sin(f), np.repeat(P[:, 2:], sides, 1)], -1).reshape(-1, 3)]; U_ += [np.stack([np.tile(f / 40 + .03, m), np.repeat(t, sides)], -1)]
            q = np.arange(m * sides).reshape(m, sides); z = np.roll(q, -1, 1); T += [np.concatenate([np.stack([q[:-1], z[1:], q[1:]], -1).reshape(-1, 3), np.stack([q[:-1], z[:-1], z[1:]], -1).reshape(-1, 3)]) + c]; c += m * sides; N_ = int(L / dens)
            for j in range(N_):
                rr = R.uniform(size=6)
                if lv == 2 and j % 2: continue
                q = (j + .6 * rr[0]) / N_; b = np.array([np.interp(q, t, P[:, d]) for d in range(3)]); h = 2.4 * j + 1.2 * rr[1]; d = unit(np.array([math.cos(h), -abs(math.sin(h)) * .9 - .15, -.55 - .7 * rr[2]])); s_ = (.13 + .09 * rr[3]) * (1 - .45 * q) * (1.35 if lv == 2 else 1); e = unit(np.cross(d, [0, -.25, 1])); o = unit(np.cross(e, d)); o = o if o[2] > 0 or o[1] < 0 else -o; z = np.array([0, 0, -1.])
                if lv < 2: X = [(0, 0, 0, 0), (0, .36, -.05, .05), (0, .72, -.04, .16), (0, 1.04, 0, .42), (-1, .30, .06, .06), (-.72, .68, .05, .20), (1, .30, .06, .06), (.72, .68, .05, .20)]; F = [(0, 1, 4), (4, 1, 2), (4, 2, 5), (5, 2, 3), (0, 6, 1), (6, 2, 1), (6, 7, 2), (7, 3, 2)]
                else: X = [(0, 0, 0, 0), (-.9, .45, .03, .1), (.9, .45, .03, .1), (0, 1.04, 0, .42)]; F = [(0, 3, 1), (0, 2, 3)]
                V += [np.array([b + e * x_ * .42 * s_ + d * y_ * s_ + o * h_ * s_ + z * dr * s_ for x_, y_, h_, dr in X])]; U_ += [np.array([[.625 + .36 * x_, min(y_, 1) * .96 + .02] for x_, y_, h_, dr in X])]; T += [np.array(F) + c]; c += len(X)
        out.append((np.concatenate(V), np.concatenate(T), np.concatenate(U_)))
    return out, I
PIECES = {'root-south': root_south, 'root-door': root_door, 'root-balcony': root_balcony, 'root-column': root_column, 'root-grip': root_grip, 'vine': vine, 'vine-low': lambda: vine(7, 9, 1.8, (.6, 1.9), .075), 'root-hang': root_hang, 'root-wall': root_wall, 'mushroom-big': mush_big, 'mushroom-small': mush_small, 'boulder': boulder}
if __name__ == '__main__':
    for n in sys.argv[2:]:
        t = time.time(); o = f'{sys.argv[1]}/{n}'; os.makedirs(o, exist_ok=True)
        if n.startswith('vine'): L, I = PIECES[n](); np.savez(o + '/direct.npz', I=I.astype('f4'), **{f'{k}{i}': a for i, l in enumerate(L) for k, a in zip('VTU', l)}); print(n, [len(l[1]) for l in L], 'triangles'); continue
        (V, T, C, E), want, low = PIECES[n](); u, k = np.unique(T, return_inverse=True); np.savez(o + '/high.npz', V=V[u].astype('f4'), T=k.reshape(-1, 3).astype('i4'), C=C[u].astype('f4'), E=E[u].astype('f4'), want=want, **({'reach': np.array([.022, .035, .06]) * (1 if n == 'mushroom-big' else .5)} if n.startswith('mush') else {}), **{f'lowV{i}': m[0].astype('f4') for i, m in low.items()}, **{f'lowT{i}': m[1].astype('i4') for i, m in low.items()}); print(n, len(T), 'triangles, size', np.round(np.ptp(V, axis=0), 2), f'{time.time() - t:.0f} s', flush=True)
