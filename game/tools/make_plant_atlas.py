"""Straightens leaves along their stem and packs all plant cut-outs into one texture, so every plant shares one material.
python game/tools/make_plant_atlas.py  ->  game/assets/tex/plants.webp and plants.json (place in the texture, width to length, outline)."""
import json, os, numpy as np
from PIL import Image
from scipy import ndimage as nd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = R + '/assets/cut/leaves-'; W, H, PAD, ST = 4096, 2048, 8, 7
# name: (cut-out, base of the stem, a point halfway, tip) as fractions of the cut-out; hanging pieces start at the top
UP, DOWN = lambda b=.5, m=.5, t=.5: ((b, 1), (m, .5), (t, 0)), ((.5, 0), (.5, .5), (.5, 1))
LEAF = {'fern-a': ('fern-1-0', (.10, .98), (.39, .41), (.99, .19)), 'fern-b': ('fern-1-1', (.06, .98), (.40, .47), (.99, .26)), 'fern-c': ('fern-1-3', (.02, .97), (.34, .39), (.99, .02)), 'fern-d': ('fern-1-4', (.02, .98), (.59, .64), (.99, .01)),
        'fern-e': ('fern-0-4', (.105, .985), (.44, .47), (.99, .01)), 'fern-f': ('fern-0-5', (.01, .99), (.48, .56), (.995, .01)), 'fern-g': ('fern-0-3', (.62, .99), (.47, .57), (.63, .01)), 'curl': ('fern-1-2', *UP(.45, .5, .5)),
        'banana-a': ('broad-0-1', (.01, .98), (.5, .47), (.98, .13)), 'banana-b': ('broad-0-4', (.02, .99), (.47, .55), (.99, .01)), 'banana-c': ('broad-1-2', (0, .55), (.5, .5), (1, .5)), 'banana-d': ('broad-1-3', (0, .54), (.5, .5), (1, .5)),
        **{f'moss-{i}': (f'vines-{n}', *DOWN) for i, n in enumerate(['0-0', '0-1', '0-2', '1-0', '1-1', '1-2'])}, **{f'string-{i}': (f'vines-{n}', *DOWN) for i, n in enumerate(['0-3', '0-4', '1-3', '1-4'])}, 'ivy-0': ('vines-0-5', *DOWN), 'ivy-1': ('vines-1-5', *DOWN)}
WIDE = {'monstera-a': ('broad-1-0', *UP(.60, .53, .54)), 'monstera-b': ('broad-1-1', *UP(.39, .5, .46)), 'monstera-c': ('broad-0-3', (.02, .97), (.5, .5), (.97, .15)), 'heart-a': ('broad-1-4', *DOWN), 'heart-b': ('broad-0-2', *DOWN), 'torn': ('broad-1-5', *UP(.55, .55, .6)),
        **{f'pad-{i}': (f'lily-{n}', None) for i, n in enumerate(['0-0', '0-2', '0-3', '0-4', '0-5', '1-1', '1-3', '1-5', '0-1', '1-0'])}}
out = np.zeros((H, W, 4), 'f4'); info = {}
def clean(a, r): # shave the soft rim, where the white paper shows through, and carry the paint from further in out to the new edge
    if r == 1: return np.dstack([a[..., :3] * a[..., 3:] * np.where(a[..., :3].min(2) > .62, .45, 1)[..., None], a[..., 3]]) # thin strings: only darken the paper-white rim
    al = nd.grey_erosion(np.pad(a[..., 3], 1), size=(r, r))[1:-1, 1:-1]; inn = nd.grey_erosion(al, size=(3, 3)) > .95; ix = nd.distance_transform_edt(~inn, return_distances=False, return_indices=True); a = np.dstack([np.where((~inn)[..., None], a[ix[0], ix[1], :3], a[..., :3]), al]); a[..., :3] *= al[..., None]; return a
def load(n): a = np.asarray(Image.open(f'{C}{n}.png').convert('RGBA')).astype('f4') / 255; return clean(a, 1 if n in ('vines-0-3', 'vines-0-4', 'vines-1-3', 'vines-1-4') else 3 if n in ('vines-0-5', 'vines-1-5') else 7 if n.startswith('vines') or n == 'fern-1-2' else 3)
def sample(a, X, Y): return np.stack([nd.map_coordinates(a[..., k], [Y, X], order=1, cval=0) for k in range(4)], -1)
def put(name, spec, x, y, w, h):
    a = load(spec[0]); ih, iw = a.shape[:2]; cw, ch = w - 2 * PAD, h - 2 * PAD
    if spec[1] is None: # lily pad, seen from above
        s = max(iw, ih); u, v = np.meshgrid((np.arange(cw) + .5) / cw - .5, (np.arange(ch) + .5) / ch - .5); r = sample(a, u * s + iw / 2, v * s + ih / 2); asp = 1; prof = None
    else:
        p = [np.array(q) * (iw - 1, ih - 1) for q in spec[1:]]; c = 2 * p[1] - (p[0] + p[2]) / 2; B = lambda t: (1 - t)[:, None] ** 2 * p[0] + (2 * t * (1 - t))[:, None] * c + t[:, None] ** 2 * p[2]
        t = np.linspace(0, 1, 400); q = B(t); L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; T = np.interp((np.arange(ch) + .5) / ch * L[-1], L, t); S = B(T); D = np.gradient(S, axis=0); D /= np.hypot(*D.T)[:, None] + 1e-9; N = np.stack([-D[:, 1], D[:, 0]], 1)
        def draw(half, n): u = ((np.arange(n) + .5) / n * 2 - 1) * half; return sample(a, S[:, None, 0] + N[:, None, 0] * u, S[:, None, 1] + N[:, None, 1] * u)
        big = .75 * L[-1]; m = draw(big, 600)[..., 3] > .4; k = np.where(m.any(0))[0]; half = max(abs(k[0] - 300), abs(k[-1] + 1 - 300)) / 300 * big * 1.02; r = draw(half, cw); asp = 2 * half / L[-1]
        m = r[..., 3] > .3; e = np.array([(np.argmax(l), cw - np.argmax(l[::-1])) if l.any() else (cw / 2, cw / 2) for l in m]) / cw; prof = [] # widest point near each station, so the mesh covers the paint
        for i in range(ST): z = slice(max(0, int((i - .75) / (ST - 1) * ch)), max(1, int((i + .75) / (ST - 1) * ch))); prof.append([round(float(e[z, 0].min()), 3), round(float(e[z, 1].max()), 3)])
        r = r[::-1] # base at the bottom of the cell
    out[y + PAD:y + PAD + ch, x + PAD:x + PAD + cw] = r; info[name] = {'uv': [round((x + PAD) / W, 5), round(1 - (y + h - PAD) / H, 5), round((x + w - PAD) / W, 5), round(1 - (y + PAD) / H, 5)], 'aspect': round(float(asp), 3), 'outline': prof}
for i, (n, s) in enumerate(LEAF.items()): put(n, s, i % 16 * 256, i // 16 * 512, 256, 512)
k = 8 # the second row still has room behind the narrow pieces
for i, (n, s) in enumerate(WIDE.items()): j = i if i < 16 else i; put(n, s, j % 8 * 512, 1024 + j // 8 * 512, 512, 512)
al = out[..., 3]; rgb = out[..., :3] / np.maximum(al[..., None], 1e-3); ix = nd.distance_transform_edt(al < .9, return_distances=False, return_indices=True); rgb = np.where((al < .9)[..., None], rgb[ix[0], ix[1]], rgb) # paint runs on under the clear parts, so edges stay clean at a distance
im = Image.fromarray((np.clip(np.dstack([rgb, al]), 0, 1) * 255).astype('uint8'), 'RGBA'); im.save(R + '/assets/tex/plants.webp', quality=92, method=4, exact=True); json.dump(info, open(R + '/assets/tex/plants.json', 'w')); print(len(LEAF), len(WIDE), os.path.getsize(R + '/assets/tex/plants.webp') // 1024, 'KB')
if os.environ.get('CONTACT'): b = Image.new('RGB', im.size, (60, 90, 100)); b.paste(im, mask=im.split()[3]); b.resize((1536, 768)).save(os.environ['CONTACT'] + '/plants.png')
