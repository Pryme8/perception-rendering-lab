"""Turns the flat pictures into starting points for painting: brushed stone over the colours, plus a line drawing of the real edges.
python paint_prep.py folder       reads <view>.png, <view>-normal.png; writes plain.png (brush grain), <view>-in.png, <view>-start.png, <view>-lines.png"""
import sys, json, numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.feature import canny
O = sys.argv[1]; r = np.random.default_rng(3); g = lambda sy, sx: (lambda a: a / a.std())(nd.gaussian_filter(r.standard_normal((1024, 1024)), (sy, sx), mode='wrap'))
t = np.exp(.10 * g(28, 28) + .07 * g(3, 16) + .06 * g(12, 2.5) + .05 * g(1.2, 1.2)); h = g(40, 40); T = np.stack([t * (1 + .03 * h), t, t * (1 - .05 * h)], -1).astype('f4')      # brush grain only: no joints, no cracks
Image.fromarray((np.clip(T * .5, 0, 1) * 255).astype('uint8')).save(O + '/plain.png')
for n in json.load(open(O + '/views.json')):
    a = np.asarray(Image.open(f'{O}/{n}.png').convert('RGBA')).astype('f4') / 255; al = a[..., 3:]; bg = np.array([214, 218, 220], 'f4') / 255; H = a.shape[0]; b = a[..., :3] * al + bg * (1 - al); Image.fromarray((b * 255).astype('uint8')).save(f'{O}/{n}-in.png')
    s = np.clip(b * (1 + (T[:H, :H] - 1) * 1.3 * al), 0, 1); Image.fromarray((s * 255).astype('uint8')).save(f'{O}/{n}-start.png')
    m = np.asarray(Image.open(f'{O}/{n}-normal.png').convert('RGBA')).astype('f4') / 255; e = canny(m[..., 3], 1); [e.__ior__(canny(m[..., k] * m[..., 3], 1.6, .06, .14)) for k in range(3)]; lab, k = nd.label(e, np.ones((3, 3))); e &= np.bincount(lab.ravel())[lab] > 18; Image.fromarray((e * 255).astype('uint8')).convert('RGB').save(f'{O}/{n}-lines.png')
