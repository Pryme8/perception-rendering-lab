"""Paints a new stone piece with stones cut from pieces that are already painted: every stone gets a painted stone of about its own size, worn edges and all. No graphics card.
python quilt.py root piece [piece ...]     needs flat-<view>.png of the SOURCES (flat_look.py) and turn-front.json / sheet-in-front.png of the piece; writes pic-front.png"""
import sys, os, json, zlib, glob, numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import ConvexHull
K = sys.argv[1]; SOURCES = [('wall', 'front'), ('wall-niche', 'front'), ('doorway', 'front'), ('doorway', 'back')]; M = 2      # M: work this much larger than the sheet cell
def look(p, view, ww, hh):
    """For every pixel of a view: which stone is seen, how deep it lies, and where that is on the piece in metres."""
    B = np.load(f'{K}/{p}/blocks.npz'); c = json.load(open(f'{K}/{p}/turn-{view}.json')); R, U, D, C = (np.array(c[k], float) for k in ('right', 'up', 'to', 'c')); h = c['h']; w = h * ww / hh; X = (np.arange(ww) + .5) / ww * w - w / 2; Y = h / 2 - (np.arange(hh) + .5) / hh * h; best = np.full((hh, ww), -1e9); ids = np.full((hh, ww), -1)
    for i in range(len(B['kind'])):
        v = B['v'][B['part'] == i].astype(float) - C; q = np.stack([v @ R, v @ U, v @ D], 1); x0, x1 = np.searchsorted(X, [q[:, 0].min(), q[:, 0].max()]); y0, y1 = np.searchsorted(-Y, [-q[:, 1].max(), -q[:, 1].min()])
        if x1 <= x0 or y1 <= y0: continue
        try: e = ConvexHull(q, qhull_options='QJ').equations
        except Exception: continue
        gx, gy = np.meshgrid(X[x0:x1], Y[y0:y1]); lo, hi = np.full(gx.shape, -1e9), np.full(gx.shape, 1e9)
        for a, b, d, o in e:
            s = a * gx + b * gy + o
            if d > 1e-6: hi = np.minimum(hi, -s / d)
            elif d < -1e-6: lo = np.maximum(lo, -s / d)
            else: hi = np.where(s > 1e-6, -1e9, hi)
        S = (slice(y0, y1), slice(x0, x1)); m = (hi >= lo) & (hi > best[S]); best[S] = np.where(m, hi, best[S]); ids[S] = np.where(m, i, ids[S])
    return ids, best, B['kind'], h / hh
def rects(ids, kind, px, whole):
    for i in np.unique(ids[ids >= 0]):
        ys, xs = np.where(ids == i); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; w, h = (x1 - x0) * px, (y1 - y0) * px
        if whole and (kind[i] != 'stone' or len(ys) < .86 * (y1 - y0) * (x1 - x0) or min(w, h) < .28): continue
        yield i, y0, y1, x0, x1, w, h
POOL = []
for p, view in SOURCES:
    im = Image.open(f'{K}/{p}/flat-{view}.png').convert('RGB'); a = np.asarray(im).astype('f4') / 255; ids, dep, kind, px = look(p, view, im.width, im.height)
    for i, y0, y1, x0, x1, w, h in rects(ids, kind, px, True):
        c = a[y0:y1, x0:x1].copy(); out = ids[y0:y1, x0:x1] != i; c = c[tuple(nd.distance_transform_edt(nd.binary_dilation(out, iterations=1), return_distances=False, return_indices=True))] if out.any() else c; POOL.append((c, w, h, px, c.mean((0, 1))))
mid = np.median([q[4] for q in POOL], 0); print(len(POOL), 'painted stones to choose from', flush=True)
def slice9(n, src, L, l, b):
    """Positions along one side: the worn edge keeps its width in metres, only the middle is stretched."""
    x = (np.arange(n) + .5) / n * L; b = min(b, L * .35, l * .35); m = l - 2 * b; y = np.where(x < b, x, np.where(x > L - b, l - (L - x), b + (x - b) / max(L - 2 * b, 1e-6) * m)); return np.clip(y / l * src - .5, 0, src - 1)
for p, view in [(p, os.path.basename(f)[5:-5]) for p in sys.argv[2:] for f in sorted(glob.glob(f'{K}/{p}/turn-*.json'))]:
    ww, hh = Image.open(f'{K}/{p}/sheet-in-{view}.png').size; W, H = ww * M, hh * M; ids, dep, kind, px = look(p, view, W, H); G = np.random.default_rng(zlib.crc32((p + view).encode())); out = np.zeros((H, W, 3), 'f4') + np.array([.20, .13, .08]); used = np.zeros(len(POOL)); plate = {}
    has = np.clip(nd.gaussian_filter(np.isin(ids, np.where(kind == 'carve')[0]).astype('f4'), .075 / px) * 2.6, 0, 1)
    for i, y0, y1, x0, x1, w, h in rects(ids, kind, px, False):
        S = (slice(y0, y1), slice(x0, x1)); m = ids[S] == i
        if kind[i] == 'core': continue
        cost = np.array([abs(np.log(w / h) - np.log(q[1] / q[2])) + .45 * abs(np.log(w * h) - np.log(q[1] * q[2])) for q in POOL]) + .35 * used + G.uniform(0, .35, len(POOL)); k = int(cost.argmin()); used[k] += 1; c, sw, sh, _, me = POOL[k]; b = .16 if min(w, h) > .4 else .07
        fy, fx = slice9(y1 - y0, c.shape[0], h, sh, b), slice9(x1 - x0, c.shape[1], w, sw, b); fx = fx[::-1] if G.random() < .5 else fx; g = np.meshgrid(fy, fx, indexing='ij'); t = np.stack([nd.map_coordinates(c[..., j], g, order=1) for j in range(3)], -1); t = t * (1 + .5 * (mid / me - 1)) * G.uniform(.93, 1.06)
        if kind[i] == 'carve' or kind[i] == 'round': t = t * 1.05
        else: t = t * (1 - has[S][..., None] * np.array([.42, .50, .55]))      # the ground behind a carving is painted dark
        out[S] = np.where(m[..., None], t, out[S])
    d = np.where(ids >= 0, dep, np.nan); low = np.nanmin(d); d = np.where(ids >= 0, dep, low); near = nd.gaussian_filter(nd.maximum_filter(d, round(.07 / px)), .05 / px); out *= (1 - .55 * np.clip((near - d - .03) / .22, 0, 1))[..., None]; bg = ids < 0; out[bg] = np.array([222, 224, 224]) / 255
    Image.fromarray((np.clip(out, 0, 1) * 255).astype('u1')).resize((ww, hh), Image.LANCZOS).save(f'{K}/{p}/pic-{view}.png'); Image.fromarray((np.clip(out, 0, 1) * 255).astype('u1')).save(f'{K}/{p}/quilt-{view}.png'); print(p, view, 'quilted,', int((used > 0).sum()), 'different stones', flush=True)
