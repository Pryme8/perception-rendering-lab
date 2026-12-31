# Helper of deep/build-release.mjs: turns the paint pictures into smaller WebP files. Reads a list of {from, to, size, quality} and works through it on all cores.
import json, sys, io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
def one(q):
    im = Image.open(q['from']).convert('RGB')
    if im.size[0] > q['size']: im = im.resize((q['size'], q['size'] * im.size[1] // im.size[0]), Image.LANCZOS)
    im.save(q['to'], 'WEBP', quality=q['quality'], method=5, use_sharp_yuv=True)
with ThreadPoolExecutor(8) as ex: n = len(list(ex.map(one, json.load(open(sys.argv[1])))))
print(n, 'pictures')
