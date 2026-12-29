"""Small textures taken from the concept sheets: temple front and side, bark, pillar, flames. -> game/assets/tex/"""
import os
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = R + '/assets/tex'; os.makedirs(O, exist_ok=True)
s = Image.open(R + '/concept/sheets/temple.png').convert('RGB'); k = s.size[0] / 1500
a = Image.new('RGB', (2048, 2048))  # front on top, side below: 700 x 390 sheet units each
for j, x in enumerate((38, 807)): a.paste(s.crop([int(v * k) for v in (x, 20, x + 700, 410)]).resize((2048, 1024), Image.LANCZOS), (0, j * 1024))
a.save(O + '/temple.jpg', quality=88)
c = lambda n: Image.open(f'{R}/assets/cut/{n}.png')
def flat(n, box, out, size): c(n).crop(box).convert('RGB').resize(size, Image.LANCZOS).save(f'{O}/{out}.jpg', quality=88)
flat('logs-3', (40, 34, 730, 205), 'bark', (1024, 256)); flat('fire-bowls-3', (70, 245, 440, 640), 'pillar', (512, 512))
for i, n in enumerate((4, 5, 0, 1, 2)):  # the flame above the rim of the drawn bowls
    im = c(f'fx-fire-{n}'); h = im.size[1]; im.crop((20, 0, im.size[0] - 20, h - 178)).resize((256, 256), Image.LANCZOS).save(f'{O}/flame-{i}.png')
