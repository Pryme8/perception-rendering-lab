"""Film "Building a jungle at dusk", step 3: the cut in MusicMachine (M2): narration, two sound beds, picture laid to the words.

  python paper/video/jungle/stills.py                                         stills of the drawings
  python paper/video/jungle/prep.py                                           lines and shots, MP4 clips
  Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/jungle/voice.py   the voice
  music-machine.exe --port 8791                                               (the window app, from Z:/Work/gitHub/FLMaestro/m2/target/release)
  python paper/video/jungle/film.py                                           lays the timeline and saves m2/film.json; it does not export

The shots and their on-screen text come from jungle/narration.txt through jungle/lines.json. Every clip plays at its real speed. The two beds,
"Music" and "Jungle", are separate tracks so that either can be turned down. The film is exported by the owner from the window.
"""
import json, sys, urllib.request, urllib.error
from pathlib import Path

API = "http://127.0.0.1:8791"
HERE = Path(__file__).resolve().parent
FOOT = HERE.parent / "footage"
B = FOOT / "jungle"
TITLE = "Building a jungle at dusk"                               # working title; the owner chooses the final one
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

def main():
    call("/api/tempo", {"bpm": 60})
    call("/api/video/settings", {"width": 1920, "height": 1080, "fps": 30})
    script = json.loads((HERE / "lines.json").read_text(encoding="utf-8"))
    lines, shots = script["lines"], script["shots"]
    r = call("/api/narration", {"lines": [{"file": str(B / "voice" / f"L{i + 1:03d}.wav"), "text": l["text"], "gap": max(0.2, l["gap"])} for i, l in enumerate(lines)],
                                "unit": "seconds", "start": 1.0, "duck": False, "lufs": -17.5})
    at = {i + 1: l["start_seconds"] for i, l in enumerate(r["lines"])}
    said = r["lines"][-1]["end_seconds"]
    end = said + 2.0
    credits = 10.0
    # --- two beds: the first film's music, and the scene's own night sounds
    total = end + credits
    for i, t in reversed(list(enumerate(call("/api/project")["tracks"]))):
        if t["name"] in ("Music", "Jungle"):
            call("/api/track/remove", {"track": i})
    for name, bed, gain in (("Music", FOOT / "backing2.wav", -8.0), ("Jungle", B / "jungle-bed.wav", -5.0)):
        call("/api/track", {"track": {"name": name, "instrument": {"kind": "sampler", "path": str(bed), "params": {"gain": gain, "one_shot": 0.0, "pitched": 0.0, "root": 60.0}},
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
    def image(a, z, name):
        call("/api/video/graphic", {"track": tr["picture"], "start": round(a, 3), "length": round(z - a, 3), "content": {"kind": "image", "path": str(B / name), "width": 1.0},
             "transform": {"x": 0.5, "y": 0.5, "anchor_x": 0.5, "anchor_y": 0.5}})
    def lower(a, z, card, note):
        if z - a < 0.9:
            return
        if note:
            rows = -(-len(note) // 88)                                 # about 88 characters fit a row at this size
            high = 0.037 + 0.038 * rows
            call("/api/video/graphic", {"track": tr["shade"], "start": round(a + 0.2, 3), "length": round(z - a - 0.4, 3),
                 "content": {"kind": "shape", "shape": "rounded_rectangle", "width": 0.86, "height": high, "radius": 0.012, "fill": BOX},
                 "transform": {"x": 0.025, "y": 0.972 - high, "anchor_x": 0, "anchor_y": 0}})
            text(tr["note"], a + 0.2, z - a - 0.4, note, "note", fade=False, y=0.972 - high + 0.019)
        if card:
            text(tr["card"], a + 0.2, z - a - 0.4, card, "card", fade=False)
    report, checks, used = [], [], {}
    for k, sh in enumerate(shots):
        first = sh["first"]
        a = 0.0 if k == 0 else at[first] - 0.3
        z = end if k + 1 == len(shots) else at[shots[k + 1]["first"]] - 0.3
        if sh["kind"] == "card":
            fill(a, z)
            text(tr["title"], a + 0.2, z - a - 0.4, sh["title"], "title", x=0.08, y=0.13, size=0.066, wrap=0.84, colour=ACCENT)
            bullets = sh["bullets"]
            small = len(bullets) > 5 or sum(len(b) for _, b in bullets) > 330
            times = [max(a + 0.2, at[n] - 0.1) for n, _ in bullets] + [z - 0.2]
            for j in range(len(bullets)):
                if times[j + 1] - times[j] > 0.05:
                    text(tr["note"], times[j], times[j + 1] - times[j], "\n".join(b for _, b in bullets[:j + 1]), "note",
                         x=0.08, y=0.26 if small else 0.31, size=0.038 if small else 0.044, wrap=0.84, colour=INK, line_height=1.55 if small else 1.7, fade=False)
            checks.append((f"card-{first}", z - 0.5))
            report.append(f"L{first:02d} {a:6.1f}-{z:6.1f}  card: {sh['title']}")
        elif sh["kind"] == "still":
            fill(a, z)
            image(a, z, sh["name"])
            lower(a, z, sh["card"], sh["note"])
            checks.append((sh["name"][:-4], a + (z - a) * 0.6))
            report.append(f"L{first:02d} {a:6.1f}-{z:6.1f}  still: {sh['name']}")
        else:
            m = med(sh["name"])
            nat = m["seconds"] - 0.05
            off = used.get(sh["name"], {"j07-place-match": 1.7, "j24-finish": 2.2}.get(sh["name"], 0.0))   # these two reach their last step late
            if nat - off < min(z - a, 4.0):
                off = 0.0
            run = min(nat - off, z - a)
            used[sh["name"]] = off + run
            fit = {"transform": {"scale": round(max(1.0, (16 / 9) / (m["width"] / m["height"])), 4)}}
            clips = [dict({"media": m["name"], "start": round(a, 3), "length": round(run, 3), "offset": round(off, 3), "speed": 1}, **fit)]
            if z - a - run > 0.05:
                clips.append(dict({"media": m["name"], "start": round(a + run, 3), "length": round(z - a - run, 3), "offset": round(nat - 0.1, 3), "freeze": True}, **fit))
            call("/api/video/clips", {"track": tr["footage"], "clips": clips})
            lower(a, z, sh["card"], sh["note"])
            if k == 0:                                                 # the title, over the opening shot
                text(tr["title"], 0.6, z - 1.2, TITLE, "title", y=0.775, wrap=0.9, box=True)
                text(tr["note"], 0.6, z - 1.2, "From one painting to a place you can look around in", "note", y=0.905, size=0.034, colour=INK, box=True)
            checks.append((sh["name"], a + (z - a) * 0.6))
            report.append(f"L{first:02d} {a:6.1f}-{z:6.1f}  {sh['name']}  from {off:.1f} s, " + (f"held {z - a - run:.1f} s" if z - a - run > 0.05 else f"cut at {off + run:.1f} of {nat:.1f} s"))
    # --- one credits card, silent, under the bed
    fill(end, end + credits)
    text(tr["title"], end + 0.2, credits - 0.4, "Credits", "title", x=0.08, y=0.10, size=0.055, wrap=0.84, colour=ACCENT)
    text(tr["note"], end + 0.2, credits - 0.4, "\n".join([
        "Director, art and technical direction, drawings: Andrew V. Butt Sr., aka Pryme8 (pronounced \"Primate\")",
        "Code, tools, script and narration: Claude, an AI model made by Anthropic, working as Claude Code",
        "Drawings made with an AI image generator. Shapes: Hunyuan3D 2, by Tencent. Low-polygon models: Blender",
        "Engine: Babylon.js. First versions of the light grid and the cone lighting: a second AI agent",
        "Sound, CC BY 3.0: Virgilio Oliveira, Nikolaj Terent'ev (radio aporee). CC BY 4.0: Gravity Sound",
        "Sound, public domain: Anon6116, 3gatti, abyssence, john grzinich, Bojan Marusic, Peter Cusack, Jeremy Hegge,",
        "     alas23/sala, Mike Blow, Felix Blume (radio aporee), Mysid. All sounds were cut and edited",
        "Voice: the Kokoro speech model (Apache-2.0). Overlays, edit and music bed: MusicMachine",
        "The experiments behind it: github.com/Pryme8/perception-rendering-lab"]), "note", x=0.08, y=0.22, size=0.032, wrap=0.88, colour=INK, line_height=1.65)
    checks.append(("credits", end + credits / 2))
    report.append(f"credits {end:.1f}-{end + credits:.1f}")
    out = HERE / "m2"
    out.mkdir(exist_ok=True)
    for f in out.glob("check-*.png"):
        f.unlink()
    for i, (name, tt) in enumerate(checks):
        call("/api/video/frame", {"path": str(out / f"check-{i:02d}-{name}.png"), "seconds": tt, "width": 960})
    (out / "cut.txt").write_text("\n".join(report) + f"\nends {end + credits:.1f} s\n", encoding="utf-8")
    print("\n".join(report)); print(call("/api/save", {"path": str(out / "film.json")}), f"{end + credits:.1f} s")

main()
