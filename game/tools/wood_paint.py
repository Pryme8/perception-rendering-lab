"""Finished paint for the wood and bronze of kit pieces that were only plainly coloured: grain, knots, cut ends with rings, worn edges, old bronze with green in the
corners. Stone keeps the paint it has. Everything comes from the shape and from noise in space, so no seam shows. Processor only.
python wood_paint.py shapes/kit/raft ...     rewrites color.png (the old one is kept as color-plain.png)"""
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage as nd
rng = np.random.default_rng(7); LAT = rng.random((64, 64, 64)).astype('f4')
def noise(p): i = np.floor(p).astype(int); t = p - i; t = t * t * (3 - 2 * t); r = 0; \
    r = sum(LAT[(i[:, 0] + a) & 63, (i[:, 1] + b) & 63, (i[:, 2] + c) & 63] * (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2]) for a in (0, 1) for b in (0, 1) for c in (0, 1)); return r
def fbm(p, n=4): return sum(noise(p * 2 ** k + 17.3 * k) * .5 ** k for k in range(n)) / sum(.5 ** k for k in range(n))
st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); mix = lambda a, b, t: a + (b - a) * t[:, None]; rgb = lambda *c: np.array(c, 'f4') / 255
def paint(F):
    M = np.load(F + '/mesh.npz'); v, f, uv, fn, tag = (M[k] for k in ('v', 'f', 'uv', 'n', 'tag')); names = [str(n) for n in M['names']]; keep = F + '/color-plain.png'
    if not os.path.exists(keep): Image.open(F + '/color.png').save(keep)
    img = np.asarray(Image.open(keep).convert('RGB')).astype('f4') / 255; N = len(img); pos = np.zeros((N, N, 3), 'f4'); ids = np.full((N, N), -1); near = np.full((N, N), 9., 'f4'); xy = uv.copy(); xy[..., 1] = 1 - xy[..., 1]; xy *= N; P = v[f]
    # edges where the surface turns: a painter lights them
    key = {}; [key.setdefault(tuple(sorted((tuple(np.round(P[i, a], 4)), tuple(np.round(P[i, (a + 1) % 3], 4))))), []).append((i, a)) for i in range(len(f)) for a in range(3)]
    sharp = np.zeros((len(f), 3), bool)
    for L in key.values():
        hard = len(L) == 1 or min(fn[L[0][0]] @ fn[q[0]] / (np.linalg.norm(fn[L[0][0]]) * np.linalg.norm(fn[q[0]]) + 1e-9) for q in L[1:]) < .8
        for i, a in L: sharp[i, a] = hard
    for i in range(len(f)):
        a, b, c = xy[i]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9: continue
        x0, y0 = np.maximum(np.floor(xy[i].min(0) - 3).astype(int), 0); x1, y1 = np.minimum(np.ceil(xy[i].max(0) + 3).astype(int) + 1, N); X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); s = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d; t = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
        w = np.stack([1 - s - t, s, t], -1); out = np.maximum(-w.min(-1), 0); g = 3 * max(np.ptp(xy[i][:, 0]), np.ptp(xy[i][:, 1])) / abs(d); m = (out <= g) & (out < near[y0:y1, x0:x1]); near[y0:y1, x0:x1][m] = out[m]; pos[y0:y1, x0:x1][m] = w[m] @ P[i]; ids[y0:y1, x0:x1][m] = i
    iy, ix = np.where(ids >= 0); T = ids[iy, ix]; p = pos[iy, ix].astype('f8'); n = fn[T] / (np.linalg.norm(fn[T], axis=1, keepdims=True) + 1e-9); kind = np.array(names)[tag[T]]; edge = np.full(len(p), 9.)
    for a in range(3): A, B = P[T, a], P[T, (a + 1) % 3]; e = B - A; u = np.clip(((p - A) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1); edge = np.where(sharp[T, a], np.minimum(edge, np.linalg.norm(p - A - e * u[:, None], axis=1)), edge)
    old = img[iy, ix]; new = old.copy(); up = n[:, 2]; s = kind == 'wood'
    if s.any():
        q, m = p[s], n[s]; beam = q[:, 2] > .43; k = np.where(beam, 20 + (q[:, 1] > 0), np.round((q[:, 0] + 1.35) / .45)); ax = np.where(beam, 0, 1); along = np.where(beam, q[:, 0], q[:, 1]); cx = np.where(beam, q[:, 1] - np.sign(q[:, 1]) * 1.2, q[:, 0] + 1.35 - k * .45); cz = q[:, 2] - np.where(beam, .53, .23)
        r = np.hypot(cx, cz); cut = np.abs(m[np.arange(len(m)), ax]) > .7; off = k * 3.71; wav = fbm(np.stack([along * .55 + off, cx * 3, cz * 3], 1), 2) - .5; turn = np.arctan2(cz, cx) * .2
        g = fbm(np.stack([along * .35 + off, turn * 30 + wav * 5, off], 1), 3); fine = fbm(np.stack([along * 1.2, turn * 95 + wav * 15, off], 1), 2); crack = st(.64, .74, fbm(np.stack([along * .45 + off, turn * 42 + wav * 7, -off], 1), 2))
        side = mix(rgb(84, 55, 34), rgb(136, 94, 57), st(.3, .7, g)); side = mix(side, rgb(168, 124, 78), st(.5, .75, fine) * .4); side = mix(side, rgb(40, 24, 15), crack * .7); side *= (.86 + .28 * noise(np.stack([off, off * 0, off * 0], 1)))[:, None]
        # knots: a few dark eyes that the grain bends around
        spot = np.stack([along * 1.15 + off, np.arctan2(cz, cx) * .9, k * 5.3], 1); c0 = np.round(spot[:, 0]); h = noise(np.stack([c0 * 7.7 + .5, k * 3.3 + .5, c0 * 0], 1)); d = np.hypot((spot[:, 0] - c0) * 3.2, (spot[:, 1] - (h * 5 - 2.5)) * 2.2); side = mix(side, rgb(52, 30, 17), (1 - st(.10, .34, d)) * .9 * (h > .45)); side = mix(side, rgb(170, 116, 66), np.exp(-((d - .42) / .07) ** 2) * .5 * (h > .45))
        ring = .5 + .5 * np.sin(r * 190 + 5 * fbm(np.stack([cx * 7 + off, cz * 7, off * 0], 1), 2)); split = st(.62, .8, noise(np.stack([np.arctan2(cz, cx) * 3.2 + off, off, off * 0], 1))) * st(.01, .1, r); end = mix(rgb(140, 98, 58), rgb(206, 162, 104), ring); end = mix(end, rgb(70, 43, 25), split * .7); end = mix(end, rgb(82, 52, 30), st(.165, .195, r)); col = np.where(cut[:, None], end, side)
        col = mix(col, rgb(214, 170, 112), np.exp(-(edge[s] / .012) ** 2) * st(.3, .6, fine) * .6 * ~cut); wet = 1 - st(.06, .30, q[:, 2] + .12 * (g - .5)); col = mix(col, col * rgb(150, 160, 130), wet * .75); moss = st(.52, .68, fbm(q * 5 + 9, 4)) * st(.0, .6, 1 - np.abs(m[:, 2])) * (.35 + .65 * wet); new[s] = mix(col, rgb(84, 104, 46) * (.7 + .6 * fine[:, None]), moss * .8)
    s = kind == 'bronze'
    if s.any():
        q, m = p[s], n[s]; big = fbm(q * 5.5 + 3, 4); dent = fbm(q * 24, 2); w = np.exp(-(edge[s] / .014) ** 2); col = mix(rgb(112, 66, 28), rgb(190, 126, 56), st(.3, .7, dent * .6 + big * .4)); col = mix(col, rgb(236, 186, 104), w * st(.35, .6, dent) * .85); col = mix(col, rgb(62, 36, 20), st(.6, .72, fbm(q * 13 + 40, 3)) * .6)
        green = st(.50, .62, big + .10 * (np.abs(m[:, 2]) < .5) - .12 * w); new[s] = mix(col, mix(rgb(44, 104, 84), rgb(104, 168, 134), st(.35, .65, dent)), green * .85)
    out = img.copy(); w = kind != 'stone'; out[iy[w], ix[w]] = np.clip(new[w], 0, 1); Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype('u1')).save(F + '/color.png'); print(os.path.basename(F), {str(x): int((kind == x).sum()) for x in set(kind)}, flush=True)
for F in sys.argv[1:]: paint(F.rstrip('/'))
