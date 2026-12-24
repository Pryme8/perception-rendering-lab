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
    # --- Resonant surfaces
    ("r2-figure-modes", [
        (0.3, 15.6, "title", "A surface nobody stored"),
        (0.3, 15.6, "note", "The figure is a cloud of loose packets. The skin is where their waves agree."),
        (5.0, 7.6, "card", "Echo view\nthe phase of the summed wave"),
        (9.0, 11.8, "card", "Slice view\nthe surface is the line\nwhere the phase is zero"),
    ]),
    ("x2-resonant-principle", []),      # explainers carry their own labels
    ("x1-resonant-buffers", []),
    ("r5-cube", [
        (0.3, 9.6, "title", "Flat faces and sharp edges"),
        (0.3, 9.6, "note", "Edges come from the source model: each packet is cut where its face ends."),
    ]),
    ("r1-show-effects", [
        (0.3, 25.6, "title", "One sum, many effects"),
        (0.3, 25.6, "note", "Shadows, see-through, smoke, mist and glow all read the same summed wave."),
        (1.5, 12.0, "card", "3.6 to 3.9 ms a frame\n1920 by 1080, everything redrawn"),      # rs.compare, orchestrator and second agent
        (12.4, 25.6, "card", "Still single shapes\n0.55 to 1.26 ms\nshadows and gathered light cached"),
    ]),
    ("r3-figure-coarse-to-fine", [
        (0.3, 11.6, "title", "Detail is a dial"),
        (0.3, 11.6, "note", "Fewer, larger packets give a rougher figure; adding packets sharpens it. No second model."),
    ]),
    ("r4-figure-coherence", [
        (0.3, 9.6, "title", "Take the agreement away"),
        (0.3, 9.6, "note", "Scramble the packets' timing and the surface roughens, then lets go."),
        (2.5, 7.0, "card", "Phase coherence lowered"),
    ]),
    ("r6-plasma", [
        (0.3, 9.6, "title", "Glass, glow and strands"),
        (0.3, 9.6, "note", "A hollow glass ball, a stem and tendrils, all packets in the one sum."),
    ]),
    ("r6-drop", [
        (0.3, 9.6, "title", "The same packets answer collisions"),
        (0.3, 9.6, "note", "The ball asks the summed wave where the surface is. There is no separate collision shape."),
    ]),
    ("r6-artery", [
        (0.3, 11.6, "title", "A model artery, measured"),
        (0.3, 11.6, "note", "37,966 packets. Width read from the wave against the model's own width."),
        (1.5, 11.6, "card", "Half within 0.006 mm\n19 in 20 within 0.43 mm\nwidths 2.2 to 4.8 mm, 420 places"),  # orchestrator check
    ]),
    ("r6-scan", [
        (0.3, 8.7, "title", "A noisy scan, cleaned by the sum"),
        (0.3, 8.7, "note", "Scattered points average out, because disagreeing waves cancel."),
        (1.5, 8.7, "card", "Surface error\n0.87% down to 0.29%"),
    ]),
    ("r6-c60", [
        (0.3, 8.7, "title", "A molecule"),
        (0.3, 8.7, "note", "Sixty atoms of a carbon cage, drawn as packets."),
    ]),
    ("r6-liquid", [
        (0.3, 9.6, "title", "Liquid: a first test"),
        (0.3, 9.6, "note", "Moving particles carry the packets, so the surface re-forms every frame."),
        (1.5, 9.6, "card", "About 20 frames a second\nNot validated"),
    ]),
    ("r7-city-orbit", [
        (0.3, 13.6, "title", "A whole town as packets"),
        (0.3, 13.6, "note", "Hill Valley, textures looked up through the packets."),
        (1.5, 7.2, "card", "168,909 packets\n5.0 ms redrawn, 1.8 ms cached\n1280 by 800"),           # orchestrator run
        (7.5, 13.6, "card", "Holes: 3.9% of pixels\nWrong layer: 8.2%"),
    ]),
    # --- Support maps
    ("w2-morph", [
        (0.3, 9.6, "title", "One picture is the whole shape"),
        (0.3, 9.6, "note", "Blend two stored pictures and you get the shape in between, ready to draw."),
    ]),
    ("x3-support-principle", []),
    ("x4-support-stored-picture", []),
    ("w3-hundred-shapes", [
        (0.3, 9.6, "title", "Many shapes, no triangles"),
        (0.3, 9.6, "note", "Each one is drawn by asking its picture a few times along every ray."),
    ]),
    ("w4-collide-drop", [
        (0.3, 15.6, "title", "Draw and collide from one thing"),
        (0.3, 15.6, "note", "The physics reads the same pictures the renderer does, so what you see is what hits."),
        (1.5, 15.6, "card", "Drawn shape and collider agree\nto 0.0002 units, half the time\n0.002 units, 19 times in 20"),  # wild/COLLISION.md
    ]),
    ("w1-car-soft-shadow", [
        (0.3, 13.6, "title", "Soft shadows from the outline"),
        (0.3, 13.6, "note", "The stored picture already knows the shape's edge, so no extra rays are sent."),
        (1.5, 7.0, "card", "0.38 ms hard\n0.59 ms soft\n1280 by 800"),                         # second agent's run
        (7.3, 13.6, "card", "Not yet checked against\na many-ray reference"),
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
    # --- One thread
    ("t2-thread-winding", [
        (0.3, 13.6, "title", "One thread through every point"),
        (0.3, 13.6, "note", "Always step to the nearest point not yet visited. Colour shows how far along the thread."),
        (1.5, 7.2, "card", "It set out to be a renderer.\nIt turned out to be an order."),
        (7.5, 13.6, "card", "Bytes a packet, lossless\n16 as written\n11.1 coarse to fine\n8.5 in thread order"),       # thread/PACKET_ORDER.md
    ]),
    ("t1-compression-explainer", []),
    ("s1-town-streaming", [
        (0.3, 16.6, "title", "A town sent at 1 megabit a second"),
        (0.3, 16.6, "note", "Hill Valley as 168,909 packets, in thread order, coarse levels first"),
        (1.6, 5.0, "card", "First picture\n0.15 s, 8 KB\n0.7% of the file"),          # page readout, this session
        (5.4, 10.9, "card", "Each level about\ndoubles the packets\n13,271 > 26,113 > 50,337 > 94,367"),
        (11.3, 16.6, "card", "Complete\n9.9 s, 1,191 KB"),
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
        marks and call("/api/video/graphic", {"track": tracks["shade"], "start": at + 0.3, "length": round(length - 0.6, 2),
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

if __name__ == "__main__":
    main()
