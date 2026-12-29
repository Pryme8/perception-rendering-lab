"""Puts the loading shrine together from the scene's own models: one mesh, one array of pictures, and a second set of texture coordinates
that gives every surface its own patch in the light map. Writes assets/shrine/{shrine.bin,shrine.json,colour.webp,bumps.webp}.
The light map itself is made on the graphics card afterwards by tools/bake_shrine.html.   python game/tools/pack_shrine.py
Axes: x right, y up, z away from the viewer. The viewer sits at about (0, 1.7, -6.5)."""
import io, json, math, struct
from pathlib import Path
import numpy as np
from PIL import Image
A = Path(__file__).resolve().parent.parent / "assets"; OUT = A / "shrine"; OUT.mkdir(exist_ok=True); TEX, ATLAS = 512, 2048
def glb(n):
    b = (A / f"{n}.glb").read_bytes(); l = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + l]); s = 28 + l; v = j["bufferViews"]
    def acc(i):
        a = j["accessors"][i]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]; c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]; w = v[a["bufferView"]]
        assert "byteStride" not in w; return np.frombuffer(b, t, a["count"] * c, s + w.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c).astype(np.float32 if t is np.float32 else np.uint32)
    p = j["meshes"][0]["primitives"][0]; m = j["materials"][p["material"]]; pic = lambda k: Image.open(io.BytesIO(b[s + v[j["images"][j["textures"][k]["source"]]["bufferView"]].get("byteOffset", 0):][:v[j["images"][j["textures"][k]["source"]]["bufferView"]]["byteLength"]])).convert("RGB")
    P, N, U, I = acc(p["attributes"]["POSITION"]), acc(p["attributes"]["NORMAL"]), acc(p["attributes"]["TEXCOORD_0"]), acc(p["indices"]).reshape(-1, 3)
    return P * [1, 1, -1], N * [1, 1, -1], U, I, pic(m["pbrMetallicRoughness"]["baseColorTexture"]["index"]), pic(m["normalTexture"]["index"])
models, pics, bumps, parts = {}, [], [], []
def layer(c, n): pics.append(c.resize((TEX, TEX), Image.LANCZOS)); bumps.append(n.resize((TEX, TEX), Image.LANCZOS)); return len(pics) - 1
def turn(ry, rz=0, rx=0):
    c, s = math.cos(ry), math.sin(ry); Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); c, s = math.cos(rz), math.sin(rz); Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); c, s = math.cos(rx), math.sin(rx); return Y @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ Z
def put(n, at, s, ry=0, rz=0, rx=0, share=1.0):
    if n not in models: g = glb(n); models[n] = (*g[:4], layer(g[4], g[5]))
    P, N, U, I, k = models[n]; s = np.array([s] * 3 if np.isscalar(s) else s, float); R = turn(ry, rz, rx); Q = (P * s) @ R.T + at; M = (N / s) @ R.T; M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    lo, hi = U.min(0), U.max(0); area = np.linalg.norm(np.cross(Q[I[:, 1]] - Q[I[:, 0]], Q[I[:, 2]] - Q[I[:, 0]]), axis=1).sum() / 2; assert lo.min() > -.01 and hi.max() < 1.01, (n, lo, hi); parts.append(dict(n=n, P=Q, N=M, U=U, I=I, k=k, L=U, w=math.sqrt(area) * share))
pave = None; box_faces = []
def box(c, h, ry=0):                                           # a paving block, each face with its own patch
    global pave
    if pave is None: t = Image.open(A / "tex/court.jpg").convert("RGB"); pave = layer(t, Image.new("RGB", (8, 8), (128, 128, 255)))
    R = turn(ry); h = np.array(h)
    for ax in range(3):
        for sg in (-1, 1):
            if ax == 1 and sg < 0: continue
            n = np.zeros(3); n[ax] = sg; u, v = np.eye(3)[(ax + 1) % 3], np.eye(3)[(ax + 2) % 3]
            if ax != 1: u, v = np.eye(3)[2 if ax == 0 else 0], np.eye(3)[1]
            Q = np.array([(n + a * u + b * v) * h for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ R.T + c; uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32); size = 2 * np.array([h @ np.abs(u), h @ np.abs(v)])
            box_faces.append(dict(P=Q, N=np.repeat((n @ R.T)[None], 4, 0), U=.03 + .94 * (uv if (len(box_faces) * 7) % 3 else uv[:, ::-1]), size=size))
rng = np.random.default_rng(4)
# --- the layout
for j in range(-4, 6):
    for i in range(-5, 6):
        x, z = i * .82 + (.41 if j % 2 else 0), j * .8 + .2; r = math.hypot(x / 4.0, (z - .6) / 3.0) + rng.uniform(-.13, .13)
        if r < 1: box((x, -.2 + rng.uniform(-.05, .03) - max(0, r - .72) * rng.uniform(0, .9), z), (.395, .2, .385), rng.uniform(-.02, .02))
def tier(y, h, w, z, d, n):                                     # one step of the plinth, laid from separate blocks
    cut = np.linspace(-w, w, n + 1) + np.concatenate([[0], rng.uniform(-.09, .09, n - 1), [0]])
    for a, b in zip(cut, cut[1:]): box(((a + b) / 2, y + rng.uniform(-.008, .008), z + rng.uniform(-.02, .02)), ((b - a) / 2 - .006, h, d))
tier(.13, .17, 1.5, 1.1, 1.2, 5); tier(.47, .18, 1.26, 1.25, .98, 4); tier(.84, .20, 1.06, 1.35, .82, 3)
put("idol-0", (0, 1.03, 1.38), .98, share=1.7)
put("shrine-1", (0, -.05, 3.7), (.95, .78, .6), share=1.0)
put("carved-pillar-1", (0, 0, -1.0), (.62, .17, .62), .0, share=1.0); put("fire-bowl-0", (0, .36, -1.0), .62, .4, share=1.1)
put("serpent-wall-0", (-2.2, -.04, .75), (.66, .62, .66), 0, share=.9); put("serpent-wall-1", (2.2, -.04, .75), (.66, .62, .66), 0, share=.9)
put("carved-pillar-0", (-3.0, -.05, -.45), .95, .15); put("carved-pillar-1", (3.0, -.05, -.4), .97, -.12)
put("temple-rubble-0", (-2.55, -.08, 1.9), .7, 2.4, share=.7); put("temple-rubble-1", (2.75, -.08, 1.7), .85, .7, share=.7); put("fallen-pillar-0", (1.45, -.03, -1.75), .36, .35, share=.9); put("temple-rubble-1", (-1.62, -.1, -1.5), .42, 2.2, share=.8)
# --- light-map patches: models as squares, paving faces as small rectangles, shelves by height
rects = [dict(kind="m", i=i, w=p["w"], h=p["w"]) for i, p in enumerate(parts)] + [dict(kind="b", i=i, w=max(f["size"][0], .1) * 1.0, h=max(f["size"][1], .1) * 1.0) for i, f in enumerate(box_faces)]
def pack(k):
    x = y = row = 0; o = []
    for r in sorted(rects, key=lambda r: -r["h"]):
        w, h = max(6, round(r["w"] * k)) + 4, max(6, round(r["h"] * k)) + 4
        if x + w > ATLAS: x, y, row = 0, y + row, 0
        if y + h > ATLAS or w > ATLAS: return None
        o.append((r, x + 2, y + 2, w - 4, h - 4)); x += w; row = max(row, h)
    return o
k = 600.0
while (got := pack(k)) is None: k *= .985
for r, x, y, w, h in got:
    if r["kind"] == "m": p = parts[r["i"]]; p["L"] = (p["U"] * [w, h] + [x, y]) / ATLAS
    else: f = box_faces[r["i"]]; f["L"] = (np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * [w, h] + [x, y]) / ATLAS
verts, index, base = [], [], 0
def add(P, N, U, L, k, I):
    global base; verts.append(np.concatenate([P, N, U, L, np.full((len(P), 1), k)], 1).astype(np.float32)); index.append(I.astype(np.uint32) + base); base += len(P)
for p in parts: add(p["P"], p["N"], p["U"], p["L"], p["k"], p["I"])
for f in box_faces: add(f["P"], f["N"], f["U"], f["L"], pave, np.array([[0, 1, 2], [0, 2, 3]]))
Vv, Ii = np.concatenate(verts), np.concatenate(index).reshape(-1); (OUT / "shrine.bin").write_bytes(Vv.tobytes() + Ii.tobytes())
n = len(pics); sheet = lambda L: (lambda im: [im.paste(t, (0, i * TEX)) for i, t in enumerate(L)] and im)(Image.new("RGB", (TEX, TEX * n)))
sheet(pics).save(OUT / "colour.webp", quality=88, method=6); sheet(bumps).save(OUT / "bumps.webp", quality=88, method=6)
mean = [[round(float(c) / 255, 3) for c in np.asarray(t.resize((1, 1), Image.BOX))[0, 0]] for t in pics]
(OUT / "shrine.json").write_text(json.dumps(dict(verts=len(Vv), stride=11, indices=len(Ii), layers=n, tex=TEX, atlas=ATLAS, mean=mean, fire=[0, .72, -1.0], lo=[-4.4, -.6, -3.4], hi=[4.4, 6.4, 5.4])))
print(len(Vv), "vertices", len(Ii) // 3, "triangles", n, "pictures; texels a metre in the light map", round(k), [f.name + f" {f.stat().st_size / 1e6:.2f} MB" for f in OUT.iterdir()])
