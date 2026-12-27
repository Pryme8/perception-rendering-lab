"""Film "We tried to replace the triangle" (the whole arc), step 1: narration lines with their shots, 30 fps MP4 copies of the clips, stills.

  python paper/video/arc/prep.py

Reads arc/narration.txt. Writes arc/lines.json (tracked) and, git-ignored, footage/arc/mp4/*.mp4 and
footage/arc/img/*.png. The WebM clips come from footage/arc/ (new), footage/three/ and footage/ (earlier films);
arc/SHOTS.md lists them.
"""
import json, subprocess
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
FOOT = HERE.parent / "footage"
OUT = FOOT / "arc"
ROOT = HERE.parent.parent.parent
FF = "C:/ffmpeg/bin/ffmpeg.exe"

# --- narration: spoken lines with the pause before each, and the shot that starts at each "> " directive
lines, shots, gap, pending = [], [], 0.0, None
for raw in (HERE / "narration.txt").read_text(encoding="utf-8").splitlines():
    s = raw.strip()
    if not s or s.startswith("#"):
        continue
    if s.startswith("[pause"):
        gap += float(s.split()[1].rstrip("]"))
    elif s.startswith(">"):
        kind, _, rest = s[1:].strip().partition(" ")
        parts = [p.strip() for p in rest.split("|")] + ["", ""]
        if kind == "card":
            pending = {"kind": "card", "title": parts[0], "bullets": []}
        else:
            pending = {"kind": kind, "name": parts[0], "card": parts[1].replace(" / ", "\n") or None, "note": parts[2] or None}
        pending["first"] = len(lines) + 1
        shots.append(pending)
    elif s.startswith("+"):
        shots[-1]["bullets"].append([len(lines), s[1:].strip()])
    else:
        lines.append({"text": s, "gap": round(gap + 0.3, 2) if lines else 0.0})
        gap = 0.0
for i, sh in enumerate(shots):
    sh["last"] = (shots[i + 1]["first"] - 1) if i + 1 < len(shots) else len(lines)
    assert sh["last"] >= sh["first"], sh
(HERE / "lines.json").write_text(json.dumps({"lines": lines, "shots": shots}, indent=1), encoding="utf-8")
words = sum(len(l["text"].split()) for l in lines)
print(len(lines), "lines,", words, "words,", len(shots), "shots")

# --- clips: constant 30 frames a second, H.264. The clips in BACK show a still scene with a moving camera or a turning
# shape; they play forward and then backward (the camera retraces its path) so a long sentence does not sit on a
# frozen frame. Speed is real time both ways. Clips with moving bodies are never reversed.
BACK = {"t05-sponza-packets-before", "t06-sponza-packets-fixed", "t07-sponza-tile-heatmap", "t09-sponza-split", "t24-sponza-tri-bvh",
        "a04-cone-gloss-v2", "t04-hybrid-tri-direct"}
(OUT / "mp4").mkdir(parents=True, exist_ok=True)
(OUT / "img").mkdir(parents=True, exist_ok=True)
for name in sorted({sh["name"] for sh in shots if sh["kind"] == "clip"}):
    src = next((d / f"{name}.webm" for d in (OUT, FOOT / "three", FOOT) if (d / f"{name}.webm").exists()), None)
    dst = OUT / "mp4" / f"{name}.mp4"
    assert src, name
    if not dst.exists():
        there_and_back = ["-filter_complex", "[0:v]fps=30,split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1[v]", "-map", "[v]"] if name in BACK else ["-r", "30"]
        subprocess.run([FF, "-v", "error", "-y", "-i", str(src), *there_and_back, "-c:v", "libx264", "-crf", "15", "-preset", "medium",
                        "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)

# --- stills: the native benchmark's own 1280 by 800 renders, cropped to 16:9 and enlarged
for src, name in [("native/dxr_bench/render_hw_tri.png", "native-hw-tri.png"), ("native/dxr_bench/render_tile_pkt.png", "native-tile-pkt.png"),
                  ("native/dxr_crossover/render_hybrid_gi.png", "native-hybrid.png")]:
    im = Image.open(ROOT / src).convert("RGB")
    w, h = im.size
    cut = round((h - w * 9 / 16) / 2)
    im.crop((0, cut, w, h - cut)).resize((1920, 1080), Image.LANCZOS).save(OUT / "img" / name)
for sh in shots:
    if sh["kind"] == "still":
        assert (OUT / "img" / sh["name"]).exists(), sh["name"]
print("clips and stills written to", OUT)
