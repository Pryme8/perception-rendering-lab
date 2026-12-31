"""PBR maps for finished pieces, worked out from what they already have. Colors and shapes are not touched. Processor only.
  normal:  the baked shape plus the relief that the paint shows (dark cracks lie deep, worn light edges stand up)
  surface: glTF metallic-roughness picture. G roughness, B metal, R which fine detail to add: 0 wood, .5 stone, 1 moss or bark
python surface_maps.py shapes piece-or-folder ...     patches painted.glb, level-1.glb, level-2.glb; the untouched files are kept in <piece>/bare/
python surface_maps.py --detail out.png               the fine tiling bumps (stone, bronze, wood, moss, skin), one below the other: slope x, slope y, height"""
import sys, os, io, json, struct, shutil, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); lum = lambda c: c @ [.3, .59, .11]
def read(f): b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); return j, b[28 + n:]
def acc(j, b, i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); assert not v.get('byteStride'); return np.frombuffer(b, t, a['count'] * k, o).reshape(-1, k)
def picture(j, b, tex): v = j['bufferViews'][j['images'][j['textures'][tex]['source']]['bufferView']]; o = v.get('byteOffset', 0); return Image.open(io.BytesIO(b[o:o + v['byteLength']])).convert('RGB')
def save(f, j, b, new):
    """new: {image index: jpeg bytes}; everything else is copied as it is."""
    out = bytearray(); by = {j['images'][i]['bufferView']: d for i, d in new.items()}
    for i, v in enumerate(j['bufferViews']): d = by.get(i) or b[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]; out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(d); out += d
    out += b'\0' * (-len(out) % 4); j['buffers'] = [dict(byteLength=len(out))]; h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(f, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(h) + len(out), len(h), 0x4E4F534A) + h + struct.pack('<II', len(out), 0x004E4942) + bytes(out))
jpg = lambda a, q=92: (lambda s: (Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('u1')).save(s, 'JPEG', quality=q, subsampling=0), s.getvalue())[1])(io.BytesIO())
def smooth(x, m, s): return nd.gaussian_filter(x * m, s) / np.maximum(nd.gaussian_filter(m, s), 1e-3)
def kind(p): return 'skin' if p.startswith(('shrooms', 'mushroom')) else 'leaf' if p.startswith(('vine', 'fern', 'broadleaf')) else 'bark' if p.startswith('root') else 'piece'
def one(folder):
    name = os.path.basename(folder.rstrip('/')); K = kind(name); src = folder + '/bare'; os.makedirs(src, exist_ok=True); ref = None; said = []
    for f in ('view-painted.glb',) if name == 'shapes' else ('painted.glb', 'level-1.glb', 'level-2.glb'):
        if not os.path.exists(f'{folder}/{f}'): continue
        j, b = read(f'{folder}/{f}')
        if j['asset'].get('extras', {}).get('surface'): j, b = read(f'{src}/{f}')      # already patched: start again from the untouched one
        else: shutil.copy2(f'{folder}/{f}', f'{src}/{f}')
        mt = next(m for m in j['materials'] if 'baseColorTexture' in m['pbrMetallicRoughness']); mi = j['materials'].index(mt); C = np.asarray(picture(j, b, mt['pbrMetallicRoughness']['baseColorTexture']['index']), 'f4') / 255; H, W = C.shape[:2]; P, U = [], []
        for me in j['meshes']:
            for q in me['primitives']:
                if q.get('material') == mi: I = acc(j, b, q['indices']).ravel().astype(int); P.append(acc(j, b, q['attributes']['POSITION'])[I].reshape(-1, 3, 3)); U.append(acc(j, b, q['attributes']['TEXCOORD_0'])[I].reshape(-1, 3, 2))
        P, U = np.concatenate(P), np.concatenate(U); mid = P.mean(1); cls = np.zeros(len(P), int)      # 0 stone, 1 bronze, 2 wood
        if K == 'piece' and f == 'painted.glb':      # told apart by the plain colors a piece has before it is painted, and remembered for later
            note = folder + '/parts.npz'; state = open(folder + '/paint.txt').read().strip() if os.path.exists(folder + '/paint.txt') else ''
            if state == 'plain':
                s = np.zeros((len(P), 3))
                for w in ((1, 1, 1), (3, 1, 1), (1, 3, 1), (1, 1, 3)): u = np.tensordot(U, np.array(w) / sum(w), axes=([1], [0])) % 1; s += C[np.minimum((u[:, 1] * H).astype(int), H - 1), np.minimum((u[:, 0] * W).astype(int), W - 1)]
                g = s[:, 1] / np.maximum(s[:, 0], .02); cls = np.where(g < .625, 1, np.where((g < .725) & (name in ('wheel', 'gear-peg', 'raft', 'wheel-stand', 'shaft', 'chute')), 2, 0)); np.savez(note, mid=mid, cls=cls); ref = (cKDTree(mid), cls)
            elif os.path.exists(note): Z = np.load(note); ref = (cKDTree(Z['mid']), Z['cls']); cls = ref[1][ref[0].query(mid)[1]]
        elif name == 'shapes':      # the rain god: only the rings and seats of his eyes are bronze
            c = C[np.minimum((U.mean(1)[:, 1] * H).astype(int), H - 1), np.minimum((U.mean(1)[:, 0] * W).astype(int), W - 1)]; cls = ((np.hypot(abs(mid[:, 0]) - 1.62, mid[:, 1] - 15.72) < 1.3) & (c[:, 1] < .66 * c[:, 0])).astype(int)
        elif K == 'piece' and ref is not None: d, i = ref[0].query(mid, 5); cls = np.array([np.bincount(r, minlength=3).argmax() for r in ref[1][i]])
        M = Image.new('L', (W, H), 0); D = ImageDraw.Draw(M); [D.polygon([(x * W, y * H) for x, y in t], fill=int(c) + 1, outline=int(c) + 1) for t, c in zip(U, cls)]; M = np.asarray(M).astype(int)
        far, ix = nd.distance_transform_edt(M == 0, return_indices=True); m = ((M > 0) | (far < 2)).astype('f4'); M = M[tuple(ix)] - 1; L = lum(C); full = C[tuple(ix)]
        if K != 'leaf':
            h = smooth(L, m, .7) - smooth(L, m, 5) + .55 * (smooth(L, m, 3) - smooth(L, m, 18)); h = np.clip(h, -.30, .22) * W / 1024; gy, gx = np.gradient(h); inside = nd.binary_erosion(M == nd.minimum_filter(M, 3), iterations=1) & (nd.minimum_filter(m, 3) > 0); amp = {'piece': 7., 'bark': 5., 'skin': 3.}[K]; gx, gy = [np.clip(g_ * inside * amp, -1.3, 1.3) for g_ in (gx, gy)]
            n = np.asarray(picture(j, b, mt['normalTexture']['index']), 'f4') / 255 * 2 - 1; z = np.maximum(n[..., 2], .2); x, y = n[..., 0] / z * .9 - gx, n[..., 1] / z * .9 + gy; N = np.stack([x, y, np.ones_like(x)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); mt['normalTexture']['scale'] = 1
        green = step(-.015, .10, (full[..., 1] - full[..., 0]) / np.maximum(full.max(-1), .08)); Ls = smooth(L, m, 1.0); r_ = {'piece': .80, 'bark': .84, 'skin': .68, 'leaf': .55}[K] + .30 * np.clip(.45 - Ls, -.3, .3); code = np.full((H, W), .5 if K == 'piece' else 1.); metal = np.zeros((H, W))
        if K == 'piece': r_ = r_ + (.96 - r_) * green; code = .5 + .5 * green; pat = np.maximum(step(-.25, .02, (full[..., 1] - full[..., 0])) * step(.35, .15, Ls), green); bz, wd = M == 1, M == 2; r_ = np.where(bz, .34 + .34 * pat + .35 * np.clip(.42 - Ls, -.25, .35), np.where(wd, .70 + .25 * np.clip(.3 - Ls, -.2, .3), r_)); metal = bz * (1 - .75 * green); code = np.where(wd, 0, code)
        S = np.stack([code, np.clip(r_, .16, 1), metal], -1); n_ = 512; S = np.asarray(Image.fromarray((S * 255).astype('u1')).resize((min(n_, W), min(n_, H)), Image.BOX), 'f4') / 255; new = {}
        if K != 'leaf': new[j['textures'][mt['normalTexture']['index']]['source']] = jpg(N * .5 + .5)
        j['bufferViews'].append(dict(buffer=0, byteOffset=0, byteLength=0)); j['images'].append(dict(bufferView=len(j['bufferViews']) - 1, mimeType='image/jpeg', name='surface')); new[len(j['images']) - 1] = jpg(S, 90); t0 = dict(j['textures'][mt['pbrMetallicRoughness']['baseColorTexture']['index']]); t0['source'] = len(j['images']) - 1; j['textures'].append(t0)
        mt['pbrMetallicRoughness'].update(metallicRoughnessTexture=dict(index=len(j['textures']) - 1), metallicFactor=1, roughnessFactor=1); j['asset'].setdefault('extras', {})['surface'] = 1; save(f'{folder}/{f}', j, b, new); said.append('/'.join(str(round(100 * (cls == k).mean())) for k in range(3)))
    print(name, K, 'stone/bronze/wood %', *said, flush=True)
def detail(out, N=512):
    R = np.random.default_rng(4); fx, fy = np.meshgrid(np.fft.fftfreq(N) * N, np.fft.fftfreq(N) * N); norm = lambda a: (a - a.mean()) / a.std(); wrap = 'wrap'
    def noise(lo, hi, p=1.0, sx=1., sy=1.): f = np.hypot(fx * sx, fy * sy); return norm(np.fft.ifft2(np.fft.fft2(R.normal(size=(N, N))) * np.where((f >= lo) & (f <= hi), np.maximum(f, 1) ** -p, 0)).real)
    def cellsof(n, even=False):
        if even: p = (np.stack(np.mgrid[:n, :n], -1).reshape(-1, 2) + R.uniform(.12, .88, (n * n, 2))) * N / n; n = n * n
        else: p = R.uniform(size=(n, 2)) * N
        q = np.concatenate([p + [a * N, b * N] for a in (-1, 0, 1) for b in (-1, 0, 1)]); y, x = np.mgrid[:N, :N]; d, i = cKDTree(q).query(np.stack([y, x], -1).reshape(-1, 2), 2); return d.reshape(N, N, 2) * np.sqrt(n) / N, i[:, 0].reshape(N, N) % n
    g = lambda a, s: nd.gaussian_filter(a, s, mode=wrap); out_ = []
    pits, _ = cellsof(260); few, i = cellsof(900); keep = R.uniform(size=900)[i] < .35; stone = 2.2 * noise(2, 24, 1.3) + 1.3 * noise(16, 120, .9) - 5.5 * step(.30, .06, pits[..., 0]) - 3.0 * step(.32, .10, few[..., 0]) * keep + .8 * noise(60, 200, .4)
    dent, _ = cellsof(16, True); bronze = 9 * np.minimum(dent[..., 0], .8) ** 2 + .22 * noise(30, 200, .3, 1, .05) + .18 * noise(8, 60, .8)
    wood = 2.6 * noise(3, 90, .7, 1, 14) + 1.0 * noise(20, 220, .3, 1, 22) - 3.2 * step(1.5, 2.6, noise(4, 120, .5, 1, 18)); tuft, _ = cellsof(1500); tiny, _ = cellsof(7000); moss = 5.5 * np.sqrt(np.maximum(0, .62 - tuft[..., 0] ** 2)) + 1.6 * np.maximum(0, .8 - tiny[..., 0]) + 2.2 * noise(3, 14, 1); pore, _ = cellsof(2600); skin = 1.6 * noise(3, 26, 1.1, 1, 3) - 1.2 * step(.30, .10, pore[..., 0]) + .35 * noise(40, 200, .4)
    for a, s, k in ((stone, .8, .40), (bronze, 1., .30), (wood, .7, .38), (moss, .7, .55), (skin, .9, .22)):
        h = g(a, s); gx = np.roll(h, -1, 1) - np.roll(h, 1, 1); gy = np.roll(h, -1, 0) - np.roll(h, 1, 0); q = np.percentile(np.hypot(gx, gy), 90); lo, hi = np.percentile(h, (1, 99)); out_.append(np.stack([gx / q * k * .5 + .5, gy / q * k * .5 + .5, (h - lo) / (hi - lo)], -1))
    Image.fromarray((np.clip(np.concatenate(out_), 0, 1) * 255 + .5).astype('u1')).save(out)
if __name__ == '__main__':
    if sys.argv[1] == '--detail': detail(sys.argv[2])
    else: [one(f'{sys.argv[1]}/{p}') for p in sys.argv[2:]]
