"""The film in MusicMachine: narration, backing bed, and the picture cut to the words.

  Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/voice.py     speaks the lines (footage/voice/)
  python paper/video/backing.py 13.4                                      the backing bed (footage/backing.wav)
  python paper/video/film.py                                              M2 open on m2/overlays.json, API on port 8791

Each narration section (the "# ---" headings of narration.txt) gets the shots listed for it in PLAN. A section lasts
as long as its lines take to say; its shots share that time in proportion to their own lengths and are run faster or
slower to fit (between half speed and 1.6 times; past that a shot is cut short, or its last frame is held).
Overlays from overlays.py keep their place within the shot. Sections with no footage are text cards whose lines
come up as they are spoken.
"""
import json, sys, wave
from pathlib import Path
from overlays import SHOTS, STYLE, INK, DIM, ACCENT, BOX, call

HERE = Path(__file__).resolve().parent
MARKS = dict(SHOTS)
C = lambda name, a=0.0, z=None, marks=True: ("clip", name, a, z, marks)
# (first line of the section, what is on screen)
PLAN = [
    (1, [C("r1-show-effects", 2, 12, False), C("w4-collide-drop", 0, 8, False), C("r7-city-orbit", 0, 10, False)]),
    (7, ("How this was made", [(7, "Narrated by Claude, an AI model made by Anthropic"), (9, "A person was the architect: the questions, the directions, the judgement"),
         (10, "The AI wrote the code, ran the measurements and wrote this script"), (11, "Not peer reviewed"), (12, "A few weeks of work on one computer")])),
    (13, ("How pictures are normally drawn", [(13, "Triangles: simple, fast, and the hardware is built for them"), (16, "But triangles only say where a surface is"),
          (17, "Shadows need a second picture, drawn from the light"), (18, "Collisions need a second, simpler shape"), (19, "Detail levels and small files need more systems again")])),
    (21, ("A different question", [(23, "Could a shape be stored in a way that does several of those jobs at once?"), (24, "Perception-inspired"), (25, "Not a model of how perception works")])),
    (26, [C("r2-figure-modes"), C("r5-cube")]),
    (32, [C("x2-resonant-principle")]),
    (45, [C("x1-resonant-buffers")]),
    (50, [C("r1-show-effects"), C("r3-figure-coarse-to-fine"), C("r4-figure-coherence"), C("r6-plasma"), C("r6-drop")]),
    (60, [C("r6-artery"), C("r6-scan"), C("r6-c60"), C("r6-liquid")]),
    (69, [C("r7-city-orbit"), C("r7-city-orbit", 0, None, False)]),      # the orbit twice rather than a long held frame
    (80, [C("w2-morph"), C("w3-hundred-shapes")]),
    (85, [C("x3-support-principle"), C("x4-support-stored-picture")]),
    (95, [C("w4-collide-drop")]),
    (99, [C("w1-car-soft-shadow")]),
    (104, [C("w5-town-patches"), C("w6-town-sealed")]),
    (109, [C("t2-thread-winding")]),
    (113, [C("t1-compression-explainer", 0, 40)]),
    (123, [C("t1-compression-explainer", 30, None)]),                          # from the histograms on, so nothing has to be held
    (131, [C("s1-town-streaming")]),
    (135, ("Does it beat the tools people already use?", [(136, "Mostly, no"), (137, "Our own packets: a clear gain"), (138, "Gaussian splats: 2% over the Hilbert curve, 4.5% when the thread follows colour"),
           (139, "Laser scans already in scanner order: no gain, the standard format wins"), (140, "Triangle models: no gain, existing packers are far smaller")])),
    (143, ("The score", [(144, "Resonant surfaces: many effects from one sum. Tens of times slower than triangles on a town, with holes."),
           (145, "Support maps: one picture draws and collides. 2.5 to 9 times slower, convex shapes only."),
           (146, "One thread: not a renderer. A packing and streaming order that halves our own files."), (147, "Triangles are still the fastest way to draw a still scene")])),
    (148, ("What is not known", [(149, "No reflections yet"), (150, "No scenes with many moving objects"), (151, "No textures inside the packet file"), (152, "Some references not yet checked"),
           (153, "Every number comes from one machine"), (156, "Support maps: from 57 times slower than triangles to under 10"), (157, "A town's packets: from 22 seconds to a quarter of a second"),
           (159, "More speed is likely. Not shown yet.")])),
    (160, ("Perception rendering lab", [(160, "Directed by Andrew V. Butt Sr., aka Pryme8. Built and narrated by Claude."), (161, "The full report has the maths, the measurements and everything that failed")])),
]

def text(track, start, length, words, kind, **over):
    s = dict(STYLE[kind], **over)
    right = kind == "card"
    content = {"kind": "text", "text": words, "font": "Segoe UI", "bold": s["bold"], "size": s["size"], "colour": s["colour"], "align": "right" if right else "left",
               "wrap": s["wrap"], "line_height": s.get("line_height", 1.25), "shadow_x": 0, "shadow_y": 0.004, "shadow_blur": 0.012, "shadow_colour": "#000000c0"}
    if right:
        content.update(box_colour=BOX, box_padding=0.022, box_radius=0.012)
    body = {"track": track, "start": round(start, 3), "length": round(length, 3), "content": content,
            "transform": {"x": s["x"], "y": s["y"], "anchor_x": 1 if right else 0, "anchor_y": 0}}
    if s.get("fade", True) and length > 1.2:
        body["animate"] = [{"preset": "fade_in", "beats": 0.4}, {"preset": "fade_out", "beats": 0.4}]
    call("/api/video/graphic", body)

def main():
    call("/api/tempo", {"bpm": 60})
    call("/api/video/settings", {"width": 1920, "height": 1080, "fps": 30})
    # --- the voice
    lines = json.loads((HERE / "voice" / "narration.lines.json").read_text(encoding="utf-8"))["lines"]
    r = call("/api/narration", {"lines": [{"file": str(HERE / "footage" / "voice" / f"L{i + 1:03d}.wav"), "text": l["text"], "gap": max(0.2, l["gap"])} for i, l in enumerate(lines)],
                                "unit": "seconds", "start": 1.0, "duck": False, "lufs": -16})
    at_line = {i + 1: l["start_seconds"] for i, l in enumerate(r["lines"])}
    end = r["lines"][-1]["end_seconds"] + 3.0
    # --- the bed
    bed = HERE / "footage" / "backing2.wav"
    with wave.open(str(bed)) as w:
        seconds = w.getnframes() / w.getframerate()
    for i, t in reversed(list(enumerate(call("/api/project")["tracks"]))):
        if t["name"] == "Backing":
            call("/api/track/remove", {"track": i})
    call("/api/track", {"track": {"name": "Backing", "instrument": {"kind": "sampler", "path": str(bed), "params": {"gain": 0.0, "one_shot": 1.0, "pitched": 0.0, "root": 60.0}},
         "patterns": {"bed": {"length": seconds, "notes": [[0.0, seconds, 60, 127]]}}, "clips": [{"pattern": "bed", "start": 0.0}]}})
    call("/api/narration", {"duck": {"depth_db": 6, "attack_ms": 150, "release_ms": 600}})
    # --- the picture
    for i in reversed(range(len(call("/api/video")["tracks"]))):
        call("/api/video/track", {"remove": i})
    tr = {n: call("/api/video/track", {"name": n})["track"] for n in ("card", "title", "note", "shade", "footage")}
    media = {}
    def med(name):
        if name not in media:
            media[name] = call("/api/video/media", {"path": str(HERE / "footage" / "mp4" / f"{name}.mp4"), "name": name})["media"]
        return media[name]
    report, checks = [], []
    for k, (first, what) in enumerate(PLAN):
        a = 0.0 if k == 0 else at_line[first] - 0.3
        z = end if k + 1 == len(PLAN) else at_line[PLAN[k + 1][0]] - 0.3
        if isinstance(what, tuple):                                    # a text card
            head, bullets = what
            call("/api/video/graphic", {"track": tr["footage"], "start": round(a, 3), "length": round(z - a, 3),
                 "content": {"kind": "fill", "colour": "#1a2030", "colour2": "#0b0d12", "radial": True}})
            text(tr["title"], a + 0.2, z - a - 0.4, head, "title", x=0.08, y=0.13, size=0.07, wrap=0.84, colour=ACCENT)
            times = [max(a + 0.2, at_line[n] - 0.1) for n, _ in bullets] + [z - 0.2]
            for j in range(len(bullets)):                              # one clip per state: the lines so far
                text(tr["note"], times[j], times[j + 1] - times[j], "\n".join(b for _, b in bullets[:j + 1]), "note",
                     x=0.08, y=0.30, size=0.042, wrap=0.84, colour=INK, line_height=1.75, fade=False)
            checks.append((f"card-{first}", z - 0.6))
            report.append(f"L{first:03d} {a:6.1f}-{z:6.1f}  card: {head}")
            continue
        parts = []
        for _, name, off, upto, marks in what:
            m = med(name)
            upto = m["seconds"] - 0.05 if upto is None else min(upto, m["seconds"] - 0.05)
            parts.append((name, off, upto - off, marks, m))
        total = sum(p[2] for p in parts)
        t = a
        for name, off, nat, marks, m in parts:
            alloc = (z - a) * nat / total
            speed = min(1.6, max(0.5, nat / alloc))
            shown = min(nat, alloc * speed)                            # seconds of the file that get played
            run = shown / speed                                        # and how long that takes on the timeline
            fit = {"transform": {"scale": round((16 / 9) / (m["width"] / m["height"]), 4)}} if m["width"] * 9 != m["height"] * 16 else {}
            clips = [dict({"media": m["name"], "start": round(t, 3), "length": round(min(run, alloc), 3), "offset": off, "speed": round(speed, 4)}, **fit)]
            if alloc - run > 0.05:                                     # hold the last frame
                clips.append(dict({"media": m["name"], "start": round(t + run, 3), "length": round(alloc - run, 3), "offset": round(off + shown - 0.1, 3), "freeze": True}, **fit))
            call("/api/video/clips", {"track": tr["footage"], "clips": clips})
            ms = MARKS.get(name, []) if marks else []
            if ms:
                call("/api/video/graphic", {"track": tr["shade"], "start": round(t + 0.3, 3), "length": round(alloc - 0.6, 3),
                     "content": {"kind": "shape", "shape": "rounded_rectangle", "width": 0.60, "height": 0.150, "radius": 0.012, "fill": BOX},
                     "transform": {"x": 0.025, "y": 0.825, "anchor_x": 0, "anchor_y": 0}, "animate": [{"preset": "fade_in", "beats": 0.4}, {"preset": "fade_out", "beats": 0.4}]})
            for ma, mz, kind, words in ms:
                whole = kind != "card" or mz >= nat - 0.6              # titles, notes and last cards stay to the shot's end
                s0 = t + min(max(0.3, (ma - off) / speed), alloc - 1.5)
                s1 = t + alloc - 0.3 if whole else t + min((mz - off) / speed, alloc - 0.3)
                if mz <= off or s1 - s0 < 1.0:
                    continue
                text(tr[kind], s0, s1 - s0, words, kind)
            checks.append((name, t + alloc * 0.6))
            report.append(f"L{first:03d} {t:6.1f}-{t + alloc:6.1f}  {name}  x{speed:.2f}" + (f"  held {alloc - run:.1f} s" if alloc - run > 0.05 else "") + (f"  cut at {shown:.0f} of {nat:.0f} s" if shown < nat - 0.1 else ""))
            t += alloc
    # --- credits: silent cards after the last line, under the bed
    import re
    refs, cur = [], None
    for l in (HERE.parent / "PAPER.md").read_text(encoding="utf-8").split("## References")[1].splitlines():
        if l.startswith("- "):
            cur = [l[2:]]; refs.append(cur)
        elif l.startswith("  ") and cur:
            cur.append(l.strip())
    refs = [re.sub(r"\s*\[doi\]\([^)]*\)", "", " ".join(r)).strip() for r in refs]
    refs = [r if len(r) < 150 else r[:147].rsplit(" ", 1)[0] + "..." for r in refs]
    pages = [("Credits", ["Architect and director: Andrew V. Butt Sr., aka Pryme8 (pronounced \"Primate\")",
                          "Code, measurements, script and narration: Claude, an AI model made by Anthropic, working as Claude Code",
                          "Optimisation pass: a second Claude session, audited by the first",
                          "Voice: the Kokoro speech model (Apache-2.0), run on the same computer",
                          "Overlays, edit and music bed: MusicMachine",
                          "Town scene: Hill Valley, the Babylon.js demo scene",
                          "Code, report and demos: github.com/Pryme8/perception-rendering-lab"], 10, 0.040, 1.75),
             ("How this was done", ["A person asked the questions, chose the directions and judged the results. An AI did the building.",
                                    "One repository, one branch a method, a working demo and a write-up for each",
                                    "Every number was measured, on one machine, and written down with its settings",
                                    "Prior-art searches were capped at about 15 a method: not found is not the same as does not exist",
                                    "Reference documents: the technical report (paper/PAPER.md), the lab notes (PAPER_NOTES.md), and a CONCEPT.md beside each demo"], 12, 0.040, 1.75)]
    per = 10
    for i in range(0, len(refs), per):
        pages.append((f"References ({i // per + 1} of {-(-len(refs) // per)})", refs[i:i + per], 8, 0.0235, 1.5))
    t = end
    for head, body, secs, size, lh in pages:
        call("/api/video/graphic", {"track": tr["footage"], "start": round(t, 3), "length": secs, "content": {"kind": "fill", "colour": "#1a2030", "colour2": "#0b0d12", "radial": True}})
        text(tr["title"], t + 0.2, secs - 0.4, head, "title", x=0.08, y=0.09, size=0.055, wrap=0.84, colour=ACCENT)
        text(tr["note"], t + 0.2, secs - 0.4, "\n".join(body), "note", x=0.08, y=0.21, size=size, wrap=0.86, colour=INK, line_height=lh)
        checks.append((head.split(" (")[0].replace(" ", "-") + f"-{int(t)}", t + secs / 2))
        t += secs
    report.append(f"credits {end:.1f}-{t:.1f}: {len(pages)} cards, {len(refs)} references")
    end = t
    out = HERE / "m2"
    for f in out.glob("check-*.png"):
        f.unlink()
    for i, (name, tt) in enumerate(checks):
        call("/api/video/frame", {"path": str(out / f"check-{i:02d}-{name}.png"), "seconds": tt, "width": 960})
    (out / "cut.txt").write_text("\n".join(report) + f"\nends {end:.1f} s\n", encoding="utf-8")
    print("\n".join(report)); print(call("/api/save", {}), f"{end:.1f} s")

main()
