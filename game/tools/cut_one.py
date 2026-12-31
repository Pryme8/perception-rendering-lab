"""One object on a plain light sheet -> a clear-background picture.  python cut_one.py in.png out.png
Openings that show the sheet stay open; soft grey ground shadows are dropped."""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as nd
a = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype('f4'); H, W = a.shape[:2]; Y, X = np.mgrid[0:H, 0:W].astype('f4'); f = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
s = 12; t = a[::s, ::s].reshape(-1, 3); A = f((X[::s, ::s] / W).ravel(), (Y[::s, ::s] / H).ravel()); edge = (np.minimum(X, W - X) < W * .06) | (Y < H * .06); ok = edge[::s, ::s].ravel()
for i in range(5): k = np.linalg.lstsq(A[ok], t[ok], rcond=None)[0]; ok = np.abs(t - A @ k).max(1) < 9
bg = f(X / W, Y / H) @ k.astype('f4'); d = np.sqrt(((a - bg) ** 2).sum(2))
shade = a.mean(2) / bg.mean(2); tint = np.abs(a / np.maximum(a.mean(2, keepdims=True), 1) - bg / bg.mean(2, keepdims=True)).max(2)     # a shadow keeps the sheet's tint
shadow = (tint < .055) & (shade < .995) & (shade > .38) & (nd.gaussian_gradient_magnitude(a.mean(2), 1.5) < 9); low = np.arange(H)[:, None] > H * .55
bgm = d < 24; reach = nd.binary_propagation(bgm & (edge | True), mask=bgm | (nd.binary_opening(shadow, iterations=2) & low)); m = ~reach; m = nd.binary_opening(m, iterations=1)
lab, n = nd.label(m); m = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]); hole, n = nd.label(~m); big = np.bincount(hole.ravel()); m |= big[hole] < H * W * .0008
al = np.clip(nd.gaussian_filter(m.astype('f4'), .8) * 1.6 - .5, 0, 1); inner = nd.binary_erosion(m, iterations=2); ix = nd.distance_transform_edt(~inner, return_distances=False, return_indices=True); q = np.where(inner[..., None], a, a[ix[0], ix[1]])
im = Image.fromarray(np.dstack([q, al * 255]).astype('uint8'), 'RGBA'); im = im.crop(im.getbbox()); im.save(sys.argv[2]); print(sys.argv[2], im.size, 'openings', int((big[1:] >= H * W * .0008).sum()) - 1)
