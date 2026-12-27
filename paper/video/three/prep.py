"""Film "Three methods, one frame", step 1: narration lines with their shots, 30 fps MP4 copies of the clips, stills.

  python paper/video/three/prep.py

Reads three/narration.txt. Writes three/lines.json (tracked) and, git-ignored, footage/three/mp4/*.mp4 and
footage/three/img/*.png. The WebM clips in footage/three/ are listed in three/SHOTS.md.
"""
import json, subprocess
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "footage" / "three"
FIG = HERE.parent.parent / "figures"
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
BACK = {"t05-sponza-packets-before", "t05b-sponza-discs-before", "t06-sponza-packets-fixed", "t07-sponza-tile-heatmap", "t08-sponza-discs",
        "t09-sponza-split", "t09b-sponza-bounce-only", "t20-bumpy-flat-16k", "t21-bumpy-curved-4k", "t22-cross-no-cuts",
        "t24-sponza-tri-bvh"}
(OUT / "mp4").mkdir(parents=True, exist_ok=True)
(OUT / "img").mkdir(parents=True, exist_ok=True)
for name in sorted({sh["name"] for sh in shots if sh["kind"] == "clip"}):
    src, dst = OUT / f"{name}.webm", OUT / "mp4" / f"{name}.mp4"
    assert src.exists(), src
    if not dst.exists():
        there_and_back = ["-filter_complex", "[0:v]fps=30,split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1[v]", "-map", "[v]"] if name in BACK else ["-r", "30"]
        subprocess.run([FF, "-v", "error", "-y", "-i", str(src), *there_and_back, "-c:v", "libx264", "-crf", "15", "-preset", "medium",
                        "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)

# --- stills: the 1280 by 800 figures cropped to 16:9 and enlarged
for fig, name in [("gal-sponza-before.jpg", "sponza-before.png"), ("gal-sponza-fixed.jpg", "sponza-fixed.png"), ("gal-cross-cuts.jpg", "cross-cuts.png"),
                  ("gal-atrium-mirror.jpg", "atrium-mirror.png")]:
    Image.open(FIG / fig).convert("RGB").crop((0, 40, 1280, 760)).resize((1920, 1080), Image.LANCZOS).save(OUT / "img" / name)
for sh in shots:
    if sh["kind"] == "still":
        assert (OUT / "img" / sh["name"]).exists(), sh["name"]
print("clips and stills written to", OUT)
