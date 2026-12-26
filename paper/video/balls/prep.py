"""Ball scene film, step 1: narration lines, 30 fps MP4 copies of the clips, and the two drawn diagrams.

  python paper/video/balls/prep.py

Writes balls/lines.json (tracked) and, git-ignored, footage/balls/mp4/*.mp4 and footage/balls/img/*.png.
"""
import json, math, random, subprocess
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FOOT = HERE.parent / "footage"
OUT = FOOT / "balls"
FF = "C:/ffmpeg/bin/ffmpeg.exe"

# --- narration lines: text, the pause before each, and the section it belongs to
lines, gap, section = [], 0.0, ""
for raw in (HERE / "narration.txt").read_text(encoding="utf-8").splitlines():
    s = raw.strip()
    if s.startswith("# ---"):
        section = s[5:].strip()
    elif s.startswith("[pause"):
        gap += float(s.split()[1].rstrip("]"))
    elif s and not s.startswith("#"):
        lines.append({"text": s, "gap": round(gap if lines else 0.0, 2) + (0.3 if lines else 0.0), "section": section})
        gap = 0.0
(HERE / "lines.json").write_text(json.dumps({"lines": lines}, indent=1), encoding="utf-8")
print(len(lines), "lines")

# --- clips
def ff(*a):
    subprocess.run([FF, "-v", "error", "-y", *a], check=True)
X264 = ["-r", "30", "-c:v", "libx264", "-crf", "15", "-preset", "medium", "-pix_fmt", "yuv420p", "-an"]
for n in ["b1-balls-open", "b2-balls-closeup", "b3-balls-1k", "b4-balls-16k", "b5b-balls-16k-allglow-glow012", "b6-balls-131k", "b7-balls-262k", "m2-matter-split"]:
    if not (OUT / "mp4" / f"{n}.mp4").exists():
        ff("-i", str(FOOT / f"{n}.webm"), *X264, str(OUT / "mp4" / f"{n}.mp4"))
# the matter drop: its first 1.2 s at quarter speed (the blobs fuse in a third of a second), then real time
ff("-i", str(FOOT / "m1-matter-drop.webm"), "-filter_complex",
   "[0:v]trim=0:1.2,setpts=4*(PTS-STARTPTS)[a];[0:v]trim=1.2:7,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[v]", "-map", "[v]", *X264, str(OUT / "mp4" / "m1-matter-drop-slow.mp4"))
# the three comparison stills, cropped from 1280x800 to 16:9 and enlarged
for m in ["fast", "ref", "diff"]:
    im = Image.open(HERE.parent.parent / "figures" / f"sm-balls-compare-{m}.png").convert("RGB")
    im.crop((0, 40, 1280, 760)).resize((1920, 1080), Image.LANCZOS).save(OUT / "img" / f"compare-{m}.png")

# --- diagram 1: a support function. One convex shape; for each direction, the farthest point that way.
S = 4                                                                  # supersample
def canvas(w, h):
    return Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
def done(im, name, w, h):
    im.resize((w, h), Image.LANCZOS).save(OUT / "img" / name)
INK, DIM, HOT, COOL = (241, 238, 231, 255), (185, 190, 199, 255), (244, 162, 97, 255), (120, 190, 255, 255)
W = H = 900
im = canvas(W, H); d = ImageDraw.Draw(im)
cx, cy, R = W / 2 * S, H / 2 * S, 250 * S
def support(a):                                                        # an ellipse turned 20 degrees: its farthest point along direction a
    c, s = math.cos(a - 0.35), math.sin(a - 0.35)
    ax, by = 1.15 * R, 0.72 * R
    n = math.hypot(ax * c, by * s)
    px, py = ax * ax * c / n, by * by * s / n
    ca, sa = math.cos(0.35), math.sin(0.35)
    return cx + px * ca - py * sa, cy + px * sa + py * ca
outline = [support(i / 720 * 2 * math.pi) for i in range(720)]
d.polygon(outline, fill=(60, 78, 110, 255))
d.line(outline + outline[:1], fill=INK, width=3 * S, joint="curve")
for i in range(12):
    a = i / 12 * 2 * math.pi
    px, py = support(a)
    hot = i == 1
    col = HOT if hot else DIM
    ex, ey = cx + math.cos(a) * 400 * S, cy + math.sin(a) * 400 * S
    d.line([(cx, cy), (ex, ey)], fill=col[:3] + (255 if hot else 90,), width=(4 if hot else 2) * S)
    if hot:                                                            # the plane touching the shape, square to the direction
        tx, ty = -math.sin(a), math.cos(a)
        d.line([(px - tx * 230 * S, py - ty * 230 * S), (px + tx * 230 * S, py + ty * 230 * S)], fill=HOT, width=3 * S)
    rr = (13 if hot else 8) * S
    d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col)
d.ellipse([cx - 7 * S, cy - 7 * S, cx + 7 * S, cy + 7 * S], fill=INK)
done(im, "diagram-support.png", W, H)

# --- diagram 2: the grid, seen from above. Bodies in cells; one body's neighbourhood; a ray stepping cell to cell.
random.seed(7)
im = canvas(W, H); d = ImageDraw.Draw(im)
G, m = 16, 40 * S
cell = (W * S - 2 * m) / G
def box(i, j, fill):
    d.rectangle([m + i * cell, m + j * cell, m + (i + 1) * cell, m + (j + 1) * cell], fill=fill)
for i in range(3, 6):
    for j in range(9, 12):
        box(i, j, (120, 190, 255, 70))                                 # the 3 by 3 cells one body looks in
x0, y0, x1, y1 = 4.5, 10.5, 13.6, 2.3                                  # a ray, and the cells it crosses
seen = set()
for k in range(2000):
    t = k / 1999
    seen.add((int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)))
for i, j in seen:
    if not (3 <= i < 6 and 9 <= j < 12):
        box(i, j, (244, 162, 97, 80))
for i in range(G + 1):
    d.line([(m + i * cell, m), (m + i * cell, W * S - m)], fill=(255, 255, 255, 70), width=S)
    d.line([(m, m + i * cell), (W * S - m, m + i * cell)], fill=(255, 255, 255, 70), width=S)
for k in range(520):
    x, y = m + random.random() * G * cell, m + random.random() * G * cell
    glow = k % 21 == 0
    r = (7 if glow else 5) * S
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 226, 130, 255) if glow else (150, 160, 178, 255))
bx, by = m + 4.5 * cell, m + 10.5 * cell
d.ellipse([bx - 10 * S, by - 10 * S, bx + 10 * S, by + 10 * S], fill=COOL, outline=INK, width=2 * S)
d.line([(bx, by), (m + x1 * cell, m + y1 * cell)], fill=HOT, width=3 * S)
done(im, "diagram-grid.png", W, H)
print("clips and diagrams written to", OUT)
