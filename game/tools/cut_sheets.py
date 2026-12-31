"""Cuts every separate item out of the concept sheets as a picture with a clear background.
python game/tools/cut_sheets.py  ->  game/assets/cut/<sheet>-<number>.png, numbered left to right, top to bottom by rows.
SHEETDIR and CUTDIR choose other folders; names listed in OPEN (comma separated) keep the gaps inside them clear, as between spokes."""
import numpy as np, glob, os, sys
from PIL import Image, ImageDraw
from scipy import ndimage as nd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = os.environ.get('CUTDIR', R + '/assets/cut'); SRC = os.environ.get('SHEETDIR', R + '/concept/sheets'); OPEN = os.environ.get('OPEN', '').split(','); os.makedirs(O, exist_ok=True)
SHEETS = sys.argv[1:] or ['ferns', 'broad-leaves', 'cattails-and-reeds', 'lily-pads', 'glow-mushrooms', 'vines-and-moss', 'big-trees', 'cliff-trees', 'logs', 'fire-bowls', 'fx-fire']
def cut(name):
    im = Image.open(f'{SRC}/{name}.png').convert('RGB').resize((2752, 1536), Image.LANCZOS); a = np.asarray(im).astype('f4')
    # the sheet's own light grey, which drifts slowly across the page
    t = a[::16, ::16].reshape(-1, 3); yy, xx = np.mgrid[0:1536:16, 0:2752:16]; f = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    A = f((xx / 2752).ravel(), (yy / 1536).ravel()); ok = (t.min(1) > 185) & (np.ptp(t, axis=1) < 16)
    for _ in range(4): k = np.linalg.lstsq(A[ok], t[ok], rcond=None)[0]; ok = np.abs(t - A @ k).max(1) < 7
    Y, X = np.mgrid[0:1536, 0:2752].astype('f4'); bg = f(X / 2752, Y / 1536).astype('f4') @ k.astype('f4')
    if name.startswith('fx'): bg = np.broadcast_to(np.median(a.reshape(-1, 3)[::97], 0), a.shape)
    d = np.sqrt(((a - bg) ** 2).sum(2)); al = np.clip((d - 14) / 26, 0, 1); solid = nd.binary_fill_holes(d > 26) if not name.startswith('leaves-') and name not in ('ferns', 'vines-and-moss', 'cattails-and-reeds', 'big-trees', 'cliff-trees', 'broad-leaves') and name not in OPEN else d > 26
    lab, n = nd.label(nd.binary_closing(solid, iterations=5)); obj = nd.find_objects(lab); keep = []
    for i, s in enumerate(obj):
        m = lab[s] == i + 1
        if m.sum() > 1400: keep.append((s, m))
    keep.sort(key=lambda k: (k[0][0].start + k[0][0].stop) // 2 // 300 * 10000 + k[0][1].start)
    cs = Image.new('RGB', (1400, 782), (40, 70, 80)); sm = 1400 / 2752; dr = ImageDraw.Draw(cs)
    for k, (s, m) in enumerate(keep):
        body = nd.binary_dilation(m, iterations=1); full = al[s] * body
        if solid.any(): full = np.maximum(full, nd.binary_erosion(solid[s] & m, iterations=2))
        # take the light sheet colour out of the soft edge
        q = np.clip((a[s] - bg[s] * (1 - full[..., None])) / np.maximum(full[..., None], .15), 0, 255); inner = full > .95
        if inner.any(): ix = nd.distance_transform_edt(~inner, return_distances=False, return_indices=True); q = np.where((full < .95)[..., None], q[ix[0], ix[1]], q)
        o = Image.fromarray(np.dstack([q, full * 255]).astype('uint8'), 'RGBA'); o.thumbnail((768, 768), Image.LANCZOS); o.save(f'{O}/{name}-{k}.png', optimize=True)
        t = o.copy(); t.thumbnail((int((s[1].stop - s[1].start) * sm) + 1, int((s[0].stop - s[0].start) * sm) + 1)); p = (int(s[1].start * sm), int(s[0].start * sm)); cs.paste(t, p, t); dr.text((p[0] + 2, p[1]), str(k), fill=(255, 255, 0), font_size=22)
    return cs, len(keep)
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(6) as pool: res = pool.map(cut, SHEETS)
    T = os.environ.get('CONTACT')
    for n, (c, k) in zip(SHEETS, res):
        print(n, k)
        if T: c.save(f'{T}/cut-{n}.png')
