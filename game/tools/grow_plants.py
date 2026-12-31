"""Small plants for damp corners: ferns and broad leaves, made light from the start like the vines (grow.py) and painted with the same leaf picture.
python grow_plants.py out piece ...     writes direct.npz, finished by grow_finish.py"""
import sys, os, math, numpy as np
from grow import vine, unit, mix, step
Z = np.array([0, 0, 1.])
def leaf(b, d, up, L, W, fold, lv, tip=.42, droop=.0):
    """One folded leaf from b along d. up: which way its face looks."""
    e = unit(np.cross(d, up)); n = unit(np.cross(e, d)); X = [(0, 0, 0), (0, .36, 1), (0, .70, 1), (0, 1.0, 1), (-1, .34, 0), (-.74, .68, 0), (1, .34, 0), (.74, .68, 0)] if lv < 2 else [(0, 0, 0), (-.95, .45, 0), (.95, .45, 0), (0, 1., 1)]
    F = [(0, 1, 4), (4, 1, 2), (4, 2, 5), (5, 2, 3), (0, 6, 1), (6, 2, 1), (6, 7, 2), (7, 3, 2)] if lv < 2 else [(0, 3, 1), (0, 2, 3)]
    return np.array([b + e * x * W + d * y * L - n * (fold * W * (y > 0) * (x == 0)) - Z * droop * L * y * y for x, y, m in X]), np.array(F), np.array([[.625 + .36 * x, y * .96 + .02] for x, y, m in X])
def build(make):
    out = []
    for lv in range(3):
        V, T, U, c = [], [], [], 0
        for v, f, u in make(lv): V.append(v); T.append(f + c); U.append(u); c += len(v)
        out.append((np.concatenate(V), np.concatenate(T), np.concatenate(U)))
    return out
def stalk(P, r, sides):
    f = np.arange(sides) * 2 * math.pi / sides; t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; e = np.cross(t, [.13, .07, .99]); e /= np.linalg.norm(e, axis=1)[:, None] + 1e-9; n = np.cross(e, t); m = len(P); q = np.arange(m * sides).reshape(m, sides); z = np.roll(q, -1, 1); w = np.linspace(1, .25, m) * r
    return (P[:, None] + (e[:, None] * np.cos(f)[:, None] + n[:, None] * np.sin(f)[:, None]) * w[:, None, None]).reshape(-1, 3), np.concatenate([np.stack([q[:-1], z[1:], q[1:]], -1).reshape(-1, 3), np.stack([q[:-1], z[:-1], z[1:]], -1).reshape(-1, 3)]), np.stack([np.tile(f / 40 + .03, m), np.repeat(np.linspace(.2, 1, m), sides)], -1)
def fern(seed, n=11, long=(.55, .95), rise=.62):
    def make(lv):
        R = np.random.default_rng(seed)
        for i in range(n):
            a = i * 2.4 + R.uniform(-.3, .3); L = R.uniform(*long) * (1 if i < n * .7 else .62); up = rise * (1 if i < n * .7 else 1.7) * R.uniform(.8, 1.2); side = R.uniform(-.25, .25); h = unit(np.array([math.cos(a), math.sin(a), 0])); s = np.array([-h[1], h[0], 0]); t = np.linspace(0, 1, 40); C = h * (L * t)[:, None] * .95 + s * (side * L * t ** 2)[:, None] + Z * (up * L * (1.55 * t - 1.35 * t ** 2.1))[:, None] + h * .03
            at = lambda q: np.array([np.interp(q, t, C[:, k]) for k in range(3)]); yield stalk(C[::(6, 10, 19)[lv]], .010, (4, 3, 3)[lv]); m = (13, 9, 6)[lv]
            for j in range(m):
                q = .16 + .80 * (j + .5) / m; b = at(q); d = unit(at(min(q + .05, 1)) - at(q - .05)); sd = unit(np.cross(d, Z)); u_ = unit(np.cross(sd, d)); w = L * .34 * math.sin(math.pi * min(q * .78 + .22, 1)) ** .8 + .012
                for k in (-1, 1): e = unit(sd * k + d * .55 - Z * .10); yield leaf(b, e, u_, w * R.uniform(.9, 1.1), L * .82 / m * (.50 if lv < 2 else .62), .35, max(lv, 1) if lv < 2 else 2)
            yield leaf(at(.93), unit(at(1) - at(.9)), Z, L * .16, .02 + .02 * L, .3, lv)
    return build(make)
def broad(seed, n=14, size=(.24, .40)):
    def make(lv):
        R = np.random.default_rng(seed)
        for i in range(n):
            a = i * 2.4 + R.uniform(-.3, .3); h = np.array([math.cos(a), math.sin(a), 0]); H = R.uniform(.16, .55) * (1.15 - .5 * i / n); o = R.uniform(.12, .34); t = np.linspace(0, 1, (7, 4, 3)[lv])[:, None]; P = h * (o * t ** 1.7 + .02) + Z * (H * t ** .8 - .02); yield stalk(P, .013, (5, 3, 3)[lv]); d = unit(h + Z * R.uniform(-.35, .25)); s = R.uniform(*size); yield leaf(P[-1] - d * .04, d, Z, s, s * .42, .38, lv, droop=.45)
    return build(make)
PIECES = {'fern': lambda: fern(3), 'fern-small': lambda: fern(8, 8, (.28, .5), .8), 'broadleaf': lambda: broad(4), 'broadleaf-low': lambda: broad(12, 11, (.16, .28))}
if __name__ == '__main__':
    I = vine()[1]
    for n in sys.argv[2:]: o = f'{sys.argv[1]}/{n}'; os.makedirs(o, exist_ok=True); L = PIECES[n](); np.savez(o + '/direct.npz', I=np.clip(I * (.80, .92, .95), 0, 1).astype('f4'), **{f'{k}{i}': a for i, l in enumerate(L) for k, a in zip('VTU', l)}); print(n, [len(l[1]) for l in L], 'triangles')
