"""Stills of the drawings for the film, 1920 by 1080, on the drawings' own paper colour.
python paper/video/jungle/stills.py  ->  git-ignored paper/video/footage/jungle/d*.png. Reads git-ignored game/concept/; shows no prompts."""
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[3]; C = R / 'game/concept'; O = R / 'paper/video/footage/jungle'; O.mkdir(parents=True, exist_ok=True); W, H = 1920, 1080
def pic(n): return Image.open(C / f'{n}.png' if n == 'temple' else C / 'sheets' / f'{n}.png').convert('RGB')  # 'temple' is the first painting, not the sheet of the same name
def fill(n, out): im = pic(n); k = max(W / im.width, H / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); x, y = (im.width - W) // 2, (im.height - H) // 2; im.crop((x, y, x + W, y + H)).save(O / out)
def rows(names, out, w=1760):
    ims = [pic(n) for n in names]; c = Image.new('RGB', (W, H), ims[0].getpixel((8, 8))); h = (H - 60 - 120) // len(ims)  # the lowest 120 rows stay clear for the caption
    for i, im in enumerate(ims):
        k = min(w / im.width, h / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); c.paste(im, ((W - im.width) // 2, 30 + i * h + (h - im.height) // 2))
    c.save(O / out)
if __name__ == '__main__':
    fill('temple', 'd1-first-painting.png'); fill('01-style-guide', 'd2-style-guide.png'); rows(['02-line-up'], 'd3-line-up.png')
    rows(['turn-idol-0'], 'd4-four-views.png'); rows(['turn-giant-tree-0', 'turn-giant-tree-1'], 'd5-nearly-identical.png'); rows(['turn-stump-3'], 'd6-hollow-stump.png')
    for v in ('left', 'right', 'behind'): fill('view-' + v, f'd7-view-{v}.png')
    # d8: five leaves as they sit in the painted texture, and the same five with the flat mesh the scene fits to each outline (game/plants.js: left edge, middle, right edge at seven stations)
    import json; from PIL import ImageDraw
    info = json.loads((R / 'game/assets/tex/plants.json').read_text()); at = Image.open(R / 'game/assets/tex/plants.webp').convert('RGBA'); c = Image.new('RGB', (W, H), (26, 34, 44)); d = ImageDraw.Draw(c); names = ['fern-c', 'banana-a', 'monstera-a', 'ivy-0', 'moss-1']; cell = W // 5
    for i, n in enumerate(names):
        u0, v0, u1, v1 = info[n]['uv']; px = lambda u, v: (u * at.width, (1 - v) * at.height); (xa, ya), (xb, yb) = px(u0, v1), px(u1, v0); im = at.crop((round(min(xa, xb)), round(min(ya, yb)), round(max(xa, xb)), round(max(ya, yb)))); k = min(cell * .82 / im.width, 430 / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        for row in (0, 1):
            x, y = i * cell + (cell - im.width) // 2, 40 + row * 480 + (430 - im.height) // 2; c.paste(im, (x, y), im)
            if row:
                L = info[n]['outline']; P = [[(x + s * im.width, y + (1 - j / (len(L) - 1)) * im.height) for s in (l, .5, r)] for j, (l, r) in enumerate(L)]
                for a, b in zip(P, P[1:]):
                    for s in (0, 1): d.line([a[s], a[s + 1], b[s + 1], b[s], a[s], b[s + 1]], fill=(111, 224, 210), width=3)
    c.save(O / 'd8-leaves.png')
