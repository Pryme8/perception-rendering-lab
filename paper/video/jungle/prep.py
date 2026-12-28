"""Film "Building a jungle at dusk", step 1: narration lines with their shots, 30 fps MP4 copies of the clips, stills.

  python paper/video/jungle/prep.py

Reads jungle/narration.txt. Writes jungle/lines.json (tracked) and, git-ignored, footage/jungle/mp4/*.mp4 and
footage/jungle/img/*.png. The WebM clips are recorded from the
running scene (record_jungle.js) and from meshes.html; stills come from stills.py.
"""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOOT = HERE.parent / "footage"
OUT = FOOT / "jungle"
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

# --- clips: constant 30 frames a second, H.264, real speed
(OUT / "mp4").mkdir(parents=True, exist_ok=True)
missing, jobs = [], []
for name in sorted({sh["name"] for sh in shots if sh["kind"] == "clip"}):
    src, dst = OUT / f"{name}.webm", OUT / "mp4" / f"{name}.mp4"
    if not src.exists():
        missing.append(name)
    elif not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        jobs.append([FF, "-v", "error", "-y", "-i", str(src), "-r", "30", "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p", "-an", str(dst)])
with ThreadPoolExecutor(4) as ex:
    list(ex.map(lambda j: subprocess.run(j, check=True), jobs))
for sh in shots:
    if sh["kind"] == "still":
        assert (OUT / sh["name"]).exists(), sh["name"]
print("still to record:", " ".join(missing) or "nothing")
