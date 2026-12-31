"""Step 2: puts the painted views onto the texture, only where they line up with the mesh.
python project_paint.py folder size view=picture.png ...     folder holds mesh.npz, views.json and <view>-in.png; writes color.png, normal.png, check-<view>.png"""
import sys, os, json, time, numpy as np
from PIL import Image
from scipy import ndimage as nd
O, N = sys.argv[1], int(sys.argv[2]); V = [a.split('=', 1) for a in sys.argv[3:]]; t0 = time.time(); M = np.load(O + '/mesh.npz'); v, f, uv, tile, col, fn, tag = (M[k] for k in ('v', 'f', 'uv', 'tile', 'col', 'n', 'tag')); J = json.load(open(O + '/turn.json')) if os.path.exists(O + '/turn.json') else {n: json.load(open(f'{O}/turn-{n}.json')) for n, _ in V}; P3 = v[f]
def raster(xy, size, attrs, z=None, grow=0.):
    """Fills triangles on a grid; with z the nearest wins."""
    buf = np.full((size, size), -np.inf, 'f4') if z is not None else None; out = [np.zeros((size, size, a.shape[-1]), 'f4') for a in attrs]; hit = np.zeros((size, size), bool); ids = np.full((size, size), -1, 'i4')
    lo = np.maximum(np.floor(xy.min(1) - .5 - grow).astype(int), 0); hi = np.minimum(np.ceil(xy.max(1) + .5 + grow).astype(int) + 1, size)
    for i in range(len(xy)):
        a, b, c = xy[i]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9 or (hi[i] <= lo[i]).any(): continue
        X, Y = np.meshgrid(np.arange(lo[i][0], hi[i][0]) + .5, np.arange(lo[i][1], hi[i][1]) + .5); s = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d; t = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
        e = grow * max(np.ptp(xy[i][:, 0]), np.ptp(xy[i][:, 1])) / abs(d) + 1e-4; m = (s >= -e) & (t >= -e) & (s + t <= 1 + e)
        if not m.any(): continue
        sl = (slice(lo[i][1], hi[i][1]), slice(lo[i][0], hi[i][0])); w = np.stack([1 - s - t, s, t], -1)
        if z is not None: zz = w @ z[i]; m &= zz > buf[sl]; buf[sl] = np.where(m, zz, buf[sl])
        else: m &= ~hit[sl] | ((s >= 0) & (t >= 0) & (s + t <= 1))
        for o_, at in zip(out, attrs): o_[sl][m] = (w[m] @ at[i]) if at.ndim == 3 else at[i]
        hit[sl] |= m; ids[sl] = np.where(m, i, ids[sl])
    return out, hit, ids, buf
lum = lambda a: a @ np.array([.3, .59, .11], 'f4'); G = lambda a, s: nd.gaussian_filter(a, (s, s, 0) if a.ndim == 3 else s)
edge = lambda a: nd.gaussian_gradient_magnitude(lum(a), 1.6)
xy = uv.copy(); xy[..., 1] = 1 - xy[..., 1]; (pos, base, tl, nor), used, ids, _ = raster(xy * N, N, [P3, col, tile, fn], grow=1.); print('layout filled', round(used.mean() * 100), '%', round(time.time() - t0), 's', flush=True)
iy, ix = np.where(used); p, n = pos[iy, ix], nor[iy, ix]; acc = np.zeros((len(p), 3), 'f4'); wt = np.zeros(len(p), 'f4')
for name, pic in V:
    c = J[name]; R, U, D, C = (np.array(c[k], 'f4') for k in ('right', 'up', 'to', 'c')); S = int(os.environ.get('PICS', 1536)); a_ = np.asarray(Image.open(f'{O}/sheet-in-{name}.png').convert('RGB')).astype('f4') / 255; hh, ww = a_.shape[:2]; tn = Image.open(f'{O}/turn-{name}.png'); ph = tn.height * ww / tn.width; top = (hh - round(ph)) // 2; big = max(ph, ww)     # where the render sits inside the painted picture
    box = lambda f, bg=(222, 224, 224): (lambda P, k: (lambda sq: (sq.paste(P.resize((round(P.width * k), round(P.height * k)), Image.LANCZOS), (round(S / 2 - ww / 2 * S / big), round(S / 2 - (ph / 2 + top) * S / big))), sq)[1])(Image.new('RGB', (S, S), bg)))(Image.open(f).convert('RGB').resize((ww, hh), Image.LANCZOS), S / big)
    im = exact = np.asarray(box(pic)).astype('f4') / 255; ref = np.asarray(box(f'{O}/sheet-in-{name}.png')).astype('f4') / 255; c['w'] = c['h'] * big / ph
    scr = lambda q: np.stack([((q - C) @ R / c['w'] + .5) * S, (.5 - (q - C) @ U / c['w']) * S], -1); _, cover, vid, dep = raster(scr(P3), S, [], z=P3 @ D)
    # whole-view drift first: best scale (across, up) and shift, by correlation of the edges
    half = lambda a: a.reshape(S // 2, 2, S // 2, 2, -1).mean((1, 3)); ea = edge(half(ref)); fa = np.conj(np.fft.rfft2(ea - ea.mean())); bst = (-9,); m_ = S / 4 - .5; hi_ = half(im)
    def fit(a, kx, ky, dx=0., dy=0., n=1.): yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]; q = (a.shape[0] - 1) / 2; at = ((yy - q) * ky + q + dy, (xx - q) * kx + q + dx); return np.stack([nd.map_coordinates(a[..., t], at, order=1, mode='nearest') for t in range(a.shape[-1])], -1)
    for kx in np.arange(.97, 1.031, .01):
        for ky in np.arange(.97, 1.031, .01):
            eb = edge(fit(hi_, kx, ky)); cc = np.fft.irfft2(np.fft.rfft2(eb - eb.mean()) * fa, eb.shape) / (ea.std() * eb.std() * ea.size); y_, x_ = np.unravel_index(cc.argmax(), cc.shape); y_ -= (y_ > S // 4) * S // 2; x_ -= (x_ > S // 4) * S // 2
            if cc.max() > bst[0]: bst = (cc.max(), kx, ky, x_, y_)
    im = fit(im, bst[1], bst[2], bst[3] * 2 * bst[1], bst[4] * 2 * bst[2]); print(f'{name}: whole view fits at {bst[0]:.2f} with scale {bst[1]:.2f} x {bst[2]:.2f}, shift {bst[3] * 2}, {bst[4] * 2} px of {S}', flush=True)
    # then the best small shift tile by tile, at half size
    e0, e1 = ea, edge(half(im)); S2 = S // 2; B = 30; K = 7; st = 16; cy = np.arange(B, S2 - B, st); mean = lambda a: nd.uniform_filter(a, 2 * B + 1)[np.ix_(cy, cy)]; score = np.full((2 * K + 1, 2 * K + 1, len(cy), len(cy)), -1., 'f4'); m0, s0 = mean(e0), mean(e0 * e0)
    for dy in range(-K, K + 1):
        for dx in range(-K, K + 1): sh = np.roll(e1, (-dy, -dx), (0, 1)); m1 = mean(sh); score[dy + K, dx + K] = (mean(e0 * sh) - m0 * m1) / np.sqrt(np.maximum((s0 - m0 ** 2) * (mean(sh * sh) - m1 ** 2), 1e-12))
    fl = score.reshape(-1, *score.shape[2:]); k = fl.argmax(0); sy, sx = k // (2 * K + 1) - K, k % (2 * K + 1) - K; best = fl.max(0); zero = score[K, K]; inside = nd.uniform_filter(half(cover.astype('f4'))[..., 0], 2 * B + 1)[np.ix_(cy, cy)] > .35; good = inside & (best > .3)
    up = lambda a, o: nd.map_coordinates(np.pad(a.astype('f4'), 1, mode='edge'), np.meshgrid(*[((np.arange(S) - .5) / 2 - cy[0]) / st + 1] * 2, indexing='ij'), order=o, mode='nearest'); smooth = lambda a: (lambda w: nd.gaussian_filter(np.where(good, nd.median_filter(a, 3), 0).astype('f4'), 1.) / np.maximum(nd.gaussian_filter(w, 1.), 1e-3))(good.astype('f4'))
    fy, fx = 2 * up(smooth(sy), 1), 2 * up(smooth(sx), 1); yy, xx = np.mgrid[0:S, 0:S]; w = np.stack([nd.map_coordinates(im[..., q], (yy + fy, xx + fx), order=1, mode='nearest') for q in range(3)], -1); trust = np.clip((up(np.where(inside, best, 0), 1) - .2) / .25, 0, 1)
    if os.environ.get('EXACT'): w = exact; trust = np.ones_like(trust)      # quilted pictures line up by construction: no fitting, and plain middles count too
    print(f'{name}: edges agree {np.median(zero[inside]):.2f} as painted, {np.median(best[inside]):.2f} after nudging; shift median {2 * np.median(np.hypot(sy, sx)[good]):.1f}, 95% {2 * np.percentile(np.hypot(sy, sx)[good], 95):.1f} px; refused {100 * (1 - good[inside].mean()):.0f}% of the area', flush=True)
    cw = cover.astype('f4')
    rim = nd.distance_transform_edt(cover); chk = w.copy(); er = nd.gaussian_gradient_magnitude(lum(ref), 1.2) > .05; chk[er] = (1, .1, .6); Image.fromarray((np.hstack([ref, w, chk]) * 255).astype('uint8')).save(f'{O}/check-{name}.png')
    q = scr(p); x, y = q[:, 0] - .5, q[:, 1] - .5; ok = (x > 1) & (x < S - 2) & (y > 1) & (y < S - 2); xi, yi = np.clip(np.round(x).astype(int), 0, S - 1), np.clip(np.round(y).astype(int), 0, S - 1); seen = (p @ D) > nd.maximum_filter(np.where(np.isfinite(dep), dep, -99), 1)[yi, xi] - .10; face = n @ D
    g = np.clip((face - .25) / .75, 0, 1) ** 2.5 * seen * ok * trust[yi, xi] * np.clip(rim[yi, xi] / 4, 0, 1); s = np.stack([nd.map_coordinates(w[..., k_], (y, x), order=1, mode='nearest') for k_ in range(3)], -1); acc += s * g[:, None]; wt += g
own = np.clip(wt / .06, 0, 1)[:, None]; paint = acc / np.maximum(wt, 1e-6)[:, None]; back = base[iy, ix]
if not V: back = back * np.array([[.98, .885, .675] if str(M['names'][t_]).startswith('stone') else [.92, .92, .92] for t_ in range(len(M['names']))], 'f4')[tag[ids[iy, ix]]]      # no painting yet: the stone colour of the painted pieces
for t_ in np.unique(tag):      # where no view reaches: the painted colour of the same material, shaded by the model's own depth
    m_ = tag[ids[iy, ix]] == t_; k_ = m_ & (wt > .3)
    if k_.sum() > 500: l_ = lum(back[m_]); back[m_] = np.median(paint[k_], 0) * np.clip(l_ / np.median(lum(back[k_])), .15, 1.35)[:, None]
try:   # where no view reaches: the model's own colour on the bare stone surface
    T = np.asarray(Image.open(O + '/plain.png').convert('RGB')).astype('f4') / 255; k = T.shape[0]; r = T / nd.gaussian_filter(T, (k / 10, k / 10, 0), mode='wrap'); tt = tl[iy, ix] * k; back = np.clip(back * lum(r)[(tt[:, 1] % k).astype(int), (tt[:, 0] % k).astype(int)][:, None] ** .4, 0, 1)
except FileNotFoundError: print('no plain.png, plain colour used')
res = paint * own + back * (1 - own); tex = np.zeros((N, N, 3), 'f4'); tex[iy, ix] = res; print('painted from the views', round(100 * float(own.mean()), 1), '% of the surface', round(time.time() - t0), 's')
ij = nd.distance_transform_edt(~used, return_distances=False, return_indices=True); tex = tex[ij[0], ij[1]]; Image.fromarray((tex.clip(0, 1) * 255).astype('uint8')).save(O + '/color.png')
h = lum(tex); h = nd.gaussian_filter(h, .8) - nd.gaussian_filter(h, 9); h = np.clip(h, -.2, .12) * used; gx, gy = nd.sobel(h, 1) / 8, nd.sobel(h, 0) / 8; k = 9.; nm = np.stack([-gx * k, gy * k, np.ones_like(h)], -1); core = nd.binary_erosion(used, iterations=2); nm[~core] = (0, 0, 1); nm /= np.linalg.norm(nm, axis=-1, keepdims=True); Image.fromarray(((nm * .5 + .5) * 255).round().astype('uint8')).save(O + '/normal.png'); print('done', round(time.time() - t0), 's')
