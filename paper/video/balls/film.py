"""Ball scene film, step 3: the cut in MusicMachine (M2): narration, backing bed, and the picture laid to the words.

  python paper/video/balls/prep.py                                         lines, MP4 clips, diagrams
  Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/balls/voice.py  the voice
  m2 serve --port 8791 --no-audio                                          (from Z:/Work/gitHub/FLMaestro; the script saves to balls/m2/film.json)
  python paper/video/balls/film.py [export]                                 lays the timeline; with "export", writes the MP4

Every clip plays at its real speed: a shot that is longer than its words is cut, one that is shorter holds its
last frame. The one exception is the matter drop, slowed four times in prep.py and labelled so on screen.
Numbers on screen are in PAPER_NOTES.md (2026-12-25, ball scene at scale, its correction, and the comparison view).
"""
import json, sys, time, wave, urllib.request, urllib.error
from pathlib import Path

API = "http://127.0.0.1:8791"
HERE = Path(__file__).resolve().parent
FOOT = HERE.parent / "footage"
B = FOOT / "balls"
INK, DIM, ACCENT, BOX = "#f1eee7", "#b9bec7", "#f4a261", "#0e1013d8"
STYLE = {"title": dict(size=0.058, bold=True, colour=INK, y=0.842, x=0.04, wrap=0.56),
         "note": dict(size=0.030, bold=False, colour=DIM, y=0.918, x=0.04, wrap=0.80),
         "card": dict(size=0.034, bold=True, colour=ACCENT, y=0.06, x=0.96, wrap=0.42)}

def call(path, body=None):
    req = urllib.request.Request(API + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req).read() or b"null")
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.code} {e.read().decode()[:400]}")

def text(track, start, length, words, kind, **over):
    s = dict(STYLE[kind], **over)
    right = kind == "card"
    content = {"kind": "text", "text": words, "font": "Segoe UI", "bold": s["bold"], "size": s["size"], "colour": s["colour"], "align": "right" if right else "left",
               "wrap": s["wrap"], "line_height": s.get("line_height", 1.25), "shadow_x": 0, "shadow_y": 0.004, "shadow_blur": 0.012, "shadow_colour": "#000000c0"}
    if right or s.get("box"):
        content.update(box_colour=BOX, box_padding=0.022, box_radius=0.012)
    body = {"track": track, "start": round(start, 3), "length": round(length, 3), "content": content,
            "transform": {"x": s["x"], "y": s["y"], "anchor_x": 1 if right else 0, "anchor_y": 0}}
    if s.get("fade", True) and length > 1.2:
        body["animate"] = [{"preset": "fade_in", "beats": 0.4}, {"preset": "fade_out", "beats": 0.4}]
    call("/api/video/graphic", body)

TIMING = "GPU time: median of 40 frames at 1280 by 800, one machine. Recording lowers the frame rate you see."
# (first line, last line, what). what is ("clip", file, card, note) | ("still", image, card, note) | ("card", title, [(line, bullet)], image or None)
PLAN = [
    (1, 4, ("clip", "b1-balls-open", None, None)),
    (5, 9, ("card", "How this was made", [(5, "Narrated by Claude, an AI model made by Anthropic"), (7, "A person directed the work and judged it"),
            (8, "AI agents wrote the code; the measurements were re-run before being reported"), (9, "Not peer reviewed")], None)),
    (10, 14, ("card", "One function per shape", [(11, "Ask it a direction: it answers how far the shape reaches that way"), (12, "That answer draws the shape"),
              (13, "and collides it, casts its shadow, and finds it in a reflection"), (14, "Usually four systems, each with its own copy of the shape")], "diagram-support.png")),
    (15, 18, ("clip", "b2-balls-closeup", "About 1 body in 7 is changing shape\nPhysics time unchanged: 1.05 ms at 1,024 bodies", "Two shape functions blended. No mesh is rebuilt.")),
    (19, 22, ("card", "One grid for everything", [(19, "Physics: each body checks only the cells around it"), (20, "Lighting walks the same grid"),
              (21, "Shadows from glowing bodies, bounced colour, reflections"), (22, "Built once a frame")], "diagram-grid.png")),
    (23, 24, ("clip", "b3-balls-1k", "1,024 bodies · 48 lights\n5.0 ms a frame", TIMING)),
    (25, 25, ("clip", "b4-balls-16k", "16,384 bodies · 1,024 lights\n13.6 ms a frame · 73 frames a second", TIMING)),
    (26, 27, ("clip", "b5b-balls-16k-allglow-glow012", "16,384 bodies · every one a light\n15.7 ms a frame · 63 frames a second", "Glow lowered to 0.12 here so the shapes can be seen. The time was measured at full glow.")),
    (28, 28, ("clip", "b6-balls-131k", "131,072 bodies · 1,024 lights\n31.5 ms a frame · 31 frames a second", TIMING)),
    (29, 30, ("clip", "b7-balls-262k", "262,144 bodies · 1,024 lights\n48.4 ms a frame · 20 frames a second\n504 MB of GPU buffers, against a 512 MB limit", TIMING)),
    (31, 32, ("stills", [("compare-fast.png", "The fast picture"), ("compare-ref.png", "The slow reference\n64 rays for every pixel"), ("compare-diff.png", "The difference, 8 times brighter")],
              None, "RGB RMS error: 0.041 at 1,024 bodies (shown here) · 0.023 at 16,384 bodies. Reference noise 0.013 and 0.008.")),
    (33, 34, ("card", "What the speed cost", [(34, "Far lights are grouped: they cast no sharp shadows"), (34, "In dense piles only the nearest 8 to 12 lights are traced for shadow")], None)),
    (35, 37, ("clip", "m1-matter-drop-slow", "Wave packets moved by a fluid simulation\n16,384 packets · 1.3 ms a frame", "The first 5 seconds are slowed 4 times. No mesh is built.")),
    (38, 39, ("clip", "m2-matter-split", "A first version", "Torn edges and loose fragments where the blobs meet")),
    (40, 45, ("card", "What this is not", [(41, "No single technique here is new"), (42, "Shape functions, grids of lights, bounced light between spheres: all published"),
              (43, "What is shown: they fit together in one small system"), (44, "No triangle scene with the same lighting was built, so no claim about which is faster"), (45, "One computer, one run each")], None)),
    (46, 50, ("card", "Check it yourself", [(47, "It runs in a web browser"), (48, "Every number is listed with the command that produced it: README, \"Reproduce the numbers\""),
              (49, "If your result disagrees with ours, open an issue"), (50, "github.com/Pryme8/perception-rendering-lab\npryme8.github.io/perception-rendering-lab")], None)),
]

def main():
    call("/api/tempo", {"bpm": 60})
    call("/api/video/settings", {"width": 1920, "height": 1080, "fps": 30})
    lines = json.loads((HERE / "lines.json").read_text(encoding="utf-8"))["lines"]
    r = call("/api/narration", {"lines": [{"file": str(B / "voice" / f"L{i + 1:03d}.wav"), "text": l["text"], "gap": max(0.2, l["gap"])} for i, l in enumerate(lines)],
                                "unit": "seconds", "start": 1.0, "duck": False, "lufs": -16})
    at = {i + 1: l["start_seconds"] for i, l in enumerate(r["lines"])}
    said = r["lines"][-1]["end_seconds"]
    end = said + 2.0
    credits = 9.0
    # --- the bed: the first film's, cut to this length
    bed = FOOT / "backing2.wav"
    for i, t in reversed(list(enumerate(call("/api/project")["tracks"]))):
        if t["name"] == "Backing":
            call("/api/track/remove", {"track": i})
    total = end + credits
    call("/api/track", {"track": {"name": "Backing", "instrument": {"kind": "sampler", "path": str(bed), "params": {"gain": 0.0, "one_shot": 0.0, "pitched": 0.0, "root": 60.0}},
         "patterns": {"bed": {"length": total, "notes": [[0.0, total, 60, 127]]}}, "clips": [{"pattern": "bed", "start": 0.0}]}})
    call("/api/narration", {"duck": {"depth_db": 6, "attack_ms": 150, "release_ms": 600}})
    # --- the picture
    for i in reversed(range(len(call("/api/video")["tracks"]))):
        call("/api/video/track", {"remove": i})
    tr = {n: call("/api/video/track", {"name": n})["track"] for n in ("card", "title", "note", "shade", "picture", "footage")}
    media = {}
    def med(name):
        if name not in media:
            media[name] = call("/api/video/media", {"path": str(B / "mp4" / f"{name}.mp4"), "name": name})["media"]
        return media[name]
    def fill(a, z):
        call("/api/video/graphic", {"track": tr["footage"], "start": round(a, 3), "length": round(z - a, 3), "content": {"kind": "fill", "colour": "#1a2030", "colour2": "#0b0d12", "radial": True}})
    def image(a, z, name, width=1.0, x=0.5, y=0.5):
        call("/api/video/graphic", {"track": tr["picture"], "start": round(a, 3), "length": round(z - a, 3), "content": {"kind": "image", "path": str(B / "img" / name), "width": width},
             "transform": {"x": x, "y": y, "anchor_x": 0.5, "anchor_y": 0.5}})
    def lower(a, z, card, note):
        if note:
            call("/api/video/graphic", {"track": tr["shade"], "start": round(a + 0.2, 3), "length": round(z - a - 0.4, 3),
                 "content": {"kind": "shape", "shape": "rounded_rectangle", "width": 0.86, "height": 0.075, "radius": 0.012, "fill": BOX},
                 "transform": {"x": 0.025, "y": 0.895, "anchor_x": 0, "anchor_y": 0}})
            text(tr["note"], a + 0.2, z - a - 0.4, note, "note", fade=False)
        if card:
            text(tr["card"], a + 0.2, z - a - 0.4, card, "card", fade=False)
    report, checks = [], []
    for k, (first, last, what) in enumerate(PLAN):
        a = 0.0 if k == 0 else at[first] - 0.3
        z = end if k + 1 == len(PLAN) else at[PLAN[k + 1][0]] - 0.3
        kind = what[0]
        if kind == "card":
            _, head, bullets, img = what
            fill(a, z)
            left = 0.08 if img is None else 0.47
            if img:
                image(a + 0.1, z - 0.1, img, 0.36, 0.24, 0.55)
            text(tr["title"], a + 0.2, z - a - 0.4, head, "title", x=left, y=0.13, size=0.066, wrap=0.92 - left, colour=ACCENT)
            times = [max(a + 0.2, at[n] - 0.1) for n, _ in bullets] + [z - 0.2]
            for j in range(len(bullets)):
                if times[j + 1] - times[j] > 0.05:
                    text(tr["note"], times[j], times[j + 1] - times[j], "\n".join(b for _, b in bullets[:j + 1]), "note",
                         x=left, y=0.31, size=0.040 if img is None else 0.036, wrap=0.92 - left, colour=INK, line_height=1.7, fade=False)
            checks.append((f"card-{first}", z - 0.5))
            report.append(f"L{first:02d} {a:6.1f}-{z:6.1f}  card: {head}")
        elif kind in ("still", "stills"):
            fill(a, z)
            shots = [(what[1], what[2])] if kind == "still" else what[1]
            per = (z - a) / len(shots)
            for j, (img, card) in enumerate(shots):
                image(a + j * per, a + (j + 1) * per, img)
                lower(a + j * per, a + (j + 1) * per, card, what[3])
                checks.append((img[:-4], a + (j + 0.6) * per))
                report.append(f"L{first:02d} {a + j * per:6.1f}-{a + (j + 1) * per:6.1f}  still: {img}")
        else:
            _, name, card, note = what
            m = med(name)
            nat = m["seconds"] - 0.05
            run = min(nat, z - a)
            fit = {"transform": {"scale": round((16 / 9) / (m["width"] / m["height"]), 4)}}
            clips = [dict({"media": m["name"], "start": round(a, 3), "length": round(run, 3), "offset": 0, "speed": 1}, **fit)]
            if z - a - run > 0.05:
                clips.append(dict({"media": m["name"], "start": round(a + run, 3), "length": round(z - a - run, 3), "offset": round(nat - 0.1, 3), "freeze": True}, **fit))
            call("/api/video/clips", {"track": tr["footage"], "clips": clips})
            lower(a, z, card, note)
            checks.append((name, a + (z - a) * 0.6))
            report.append(f"L{first:02d} {a:6.1f}-{z:6.1f}  {name}  " + (f"held {z - a - run:.1f} s" if z - a - run > 0.05 else f"cut at {run:.1f} of {nat:.1f} s"))
    # --- one credits card, silent, under the bed
    fill(end, end + credits)
    text(tr["title"], end + 0.2, credits - 0.4, "Credits", "title", x=0.08, y=0.10, size=0.055, wrap=0.84, colour=ACCENT)
    text(tr["note"], end + 0.2, credits - 0.4, "\n".join([
        "Architect and director: Andrew V. Butt Sr., aka Pryme8 (pronounced \"Primate\")",
        "Orchestration, checking, script and narration: Claude, an AI model made by Anthropic, working as Claude Code",
        "Ball scene and matter page: built by a second AI agent; claims reviewed by a third (Grok)",
        "Every figure shown was re-run by the orchestrating session before it was recorded",
        "Voice: the Kokoro speech model (Apache-2.0), run on the same computer",
        "Overlays, edit and music bed: MusicMachine",
        "Code, demos, notes: github.com/Pryme8/perception-rendering-lab"]), "note", x=0.08, y=0.23, size=0.036, wrap=0.84, colour=INK, line_height=1.7)
    checks.append(("credits", end + credits / 2))
    report.append(f"credits {end:.1f}-{end + credits:.1f}")
    out = HERE / "m2"
    for f in out.glob("check-*.png"):
        f.unlink()
    for i, (name, tt) in enumerate(checks):
        call("/api/video/frame", {"path": str(out / f"check-{i:02d}-{name}.png"), "seconds": tt, "width": 960})
    (out / "cut.txt").write_text("\n".join(report) + f"\nends {end + credits:.1f} s\n", encoding="utf-8")
    print("\n".join(report)); print(call("/api/save", {"path": str(out / "film.json")}), f"{end + credits:.1f} s")
    if "export" in sys.argv:
        mp4 = B / "ball-scene-film.mp4"
        print(call("/api/video/export", {"path": str(mp4)}))
        while True:
            time.sleep(5)
            st = call("/api/video/export")
            print(st)
            if not (st or {}).get("running", st.get("state") == "running" if isinstance(st, dict) else False):
                break

main()
