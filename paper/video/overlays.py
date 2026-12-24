"""Infographic overlays for the film, built in MusicMachine (M2) through its HTTP API.

  m2 serve --port 8791 --no-audio        (from Z:/Work/gitHub/FLMaestro)
  python paper/video/overlays.py          lays the shots and their overlays, writes check frames, saves the project

Tempo is 60, so a beat is a second. Footage is the 30 fps MP4 copies in footage/mp4 (git-ignored).
Every number on screen is in PAPER_NOTES.md; the source of each is noted beside it here.
"""
import json, sys, urllib.request
from pathlib import Path

API = "http://127.0.0.1:8791"
HERE = Path(__file__).resolve().parent
INK, DIM, ACCENT, BOX = "#f1eee7", "#b9bec7", "#f4a261", "#0e1013d8"

def call(path, body=None):
    req = urllib.request.Request(API + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req).read() or b"null")
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.code} {e.read().decode()[:400]}")

# (file, [(from, to, kind, text)]) with times in seconds from the shot's start.
# kind: title (lower left, large), note (under the title), card (top right, a measured number).
SHOTS = [
    ("s1-town-streaming", [
        (0.3, 16.6, "title", "A town sent at 1 megabit a second"),
        (0.3, 16.6, "note", "Hill Valley as 168,909 packets, in thread order, coarse levels first"),
        (1.6, 5.0, "card", "First picture\n0.15 s, 8 KB\n0.7% of the file"),          # page readout, this session
        (5.4, 10.9, "card", "Each level about\ndoubles the packets\n13,271 > 26,113 > 50,337 > 94,367"),
        (11.3, 16.6, "card", "Complete\n9.9 s, 1,191 KB"),
    ]),
    ("w5-town-patches", [
        (0.3, 11.7, "title", "The same town in support maps"),
        (0.3, 11.7, "note", "Every part is a convex shape stored as a small picture. No triangles are drawn."),
        (1.5, 11.7, "card", "41,074 parts\n337 MB of 32 by 32 pictures"),                     # page readout, this session
    ]),
    ("w6-town-sealed", [
        (0.3, 11.7, "title", "Sealed into solids"),
        (0.3, 11.7, "note", "A quarter of the parts and of the memory. Thin things suffer: trees become lumps."),
        (1.5, 6.2, "card", "10,096 parts\n83 MB"),
        (6.5, 11.7, "card", "0.26 ms a frame\ntriangles: 0.08 ms\n1280 by 800, one run"),       # sm.measure(), 2026-12-24
    ]),
    ("w1-car-soft-shadow", [
        (0.3, 13.6, "title", "Soft shadows from the outline"),
        (0.3, 13.6, "note", "The stored picture already knows the shape's edge, so no extra rays are sent."),
        (1.5, 7.0, "card", "0.38 ms hard\n0.59 ms soft\n1280 by 800"),                         # second agent's run
        (7.3, 13.6, "card", "Not yet checked against\na many-ray reference"),
    ]),
]

STYLE = {
    "title": dict(size=0.058, bold=True, colour=INK, y=0.842, x=0.04, wrap=0.56),
    "note": dict(size=0.030, bold=False, colour=DIM, y=0.918, x=0.04, wrap=0.57),
    "card": dict(size=0.034, bold=True, colour=ACCENT, y=0.06, x=0.96, wrap=0.4),
}

def main():
    call("/api/tempo", {"bpm": 60})
    call("/api/video/settings", {"width": 1920, "height": 1080, "fps": 30})
    have = call("/api/video")
    for i in reversed(range(len(have["tracks"]))):
        call("/api/video/track", {"remove": i})
    tracks = {n: call("/api/video/track", {"name": n})["track"] for n in ("card", "title", "note", "shade", "footage")}
    at, frames = 0.0, []
    for name, marks in SHOTS:
        m = call("/api/video/media", {"path": str(HERE / "footage" / "mp4" / f"{name}.mp4"), "name": name})["media"]
        length = round(m["seconds"] - 0.05, 2)
        call("/api/video/clips", {"track": tracks["footage"], "clips": [dict({"media": m["name"], "start": at, "length": length, "offset": 0},
             **({"transform": {"scale": round((16 / 9) / (m["width"] / m["height"]), 4)}} if m["width"] * 9 != m["height"] * 16 else {}))]})  # 1280 by 800 pages fill the width
        # A dark panel behind the lower-left text, so it reads over any footage.
        call("/api/video/graphic", {"track": tracks["shade"], "start": at + 0.3, "length": round(length - 0.6, 2),
             "content": {"kind": "shape", "shape": "rounded_rectangle", "width": 0.60, "height": 0.150, "radius": 0.012, "fill": BOX},
             "transform": {"x": 0.025, "y": 0.825, "anchor_x": 0, "anchor_y": 0},
             "animate": [{"preset": "fade_in", "beats": 0.4}, {"preset": "fade_out", "beats": 0.4}]})
        for a, z, kind, text in marks:
            s = STYLE[kind]
            right = kind == "card"
            content = {"kind": "text", "text": text, "font": "Segoe UI", "bold": s["bold"], "size": s["size"], "colour": s["colour"],
                       "align": "right" if right else "left", "wrap": s["wrap"], "line_height": 1.25,
                       "shadow_x": 0, "shadow_y": 0.004, "shadow_blur": 0.012, "shadow_colour": "#000000c0"}
            if right:
                content.update(box_colour=BOX, box_padding=0.022, box_radius=0.012)
            call("/api/video/graphic", {"track": tracks[kind], "start": at + a, "length": round(z - a, 2), "content": content,
                 "transform": {"x": s["x"], "y": s["y"], "anchor_x": 1 if right else 0, "anchor_y": 0},
                 "animate": [{"preset": "fade_in", "beats": 0.4}, {"preset": "fade_out", "beats": 0.4}]})
            if kind == "card":
                frames.append((name, at + (a + z) / 2))
        at += length
    out = HERE / "m2"
    for i, (name, t) in enumerate(frames):
        call("/api/video/frame", {"path": str(out / f"check-{i:02d}-{name}.png"), "seconds": t, "width": 960})
    print(call("/api/save", {"path": str(out / "overlays.json")}), f"{at:.1f} s, {len(frames)} check frames")

main()
