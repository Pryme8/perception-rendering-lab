"""Puts the deep temple's loading picture together from the temple's own pieces (concept/temple/shapes, own tools only, nothing from the jungle):
a fire bowl before an altar, a carved face behind it, masked columns, pots and ferns. Same files as tools/pack_shrine.py makes for the jungle, so
shrine-worker.js can draw it. Afterwards the light is traced by tools/bake_shrine.html?dir=hearth.   python tools/pack_hearth.py
Axes: x right, y up, z away from the viewer, who sits at about (0, 1.5, -7)."""
import io, json, math, struct
from pathlib import Path
import numpy as np
from PIL import Image
G = Path(__file__).resolve().parent.parent; S = G / "concept/temple/shapes"; OUT = G / "assets/hearth"; OUT.mkdir(exist_ok=True); TEX, ATLAS = 512, 2048
def glb(f):
    b = f.read_bytes(); l = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + l]); s = 28 + l; v = j["bufferViews"]
    def acc(i):
        a = j["accessors"][i]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]; c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]; w = v[a["bufferView"]]; o = s + w.get("byteOffset", 0) + a.get("byteOffset", 0); assert w.get("byteStride", 0) in (0, c * np.dtype(t).itemsize)
        return np.frombuffer(b, t, a["count"] * c, o).reshape(-1, c).astype(np.float32 if t is np.float32 else np.uint32)
    p = j["meshes"][0]["primitives"][0]; m = j["materials"][p["material"]]
    def pic(k): q = v[j["images"][j["textures"][k]["source"]]["bufferView"]]; return Image.open(io.BytesIO(b[s + q.get("byteOffset", 0):][:q["byteLength"]])).convert("RGB")
    A = p["attributes"]; P, U, I = acc(A["POSITION"]), acc(A["TEXCOORD_0"]), acc(p["indices"]).reshape(-1, 3)
    if "NORMAL" in A: N = acc(A["NORMAL"])
    else: N = np.zeros_like(P); f_ = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); [np.add.at(N, I[:, k], f_) for k in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    n = pic(m["normalTexture"]["index"]) if "normalTexture" in m else Image.new("RGB", (8, 8), (128, 128, 255))
    return P * [1, 1, -1], N * [1, 1, -1], U, I, pic(m["pbrMetallicRoughness"]["baseColorTexture"]["index"]), n
FINE = ("kit/fire-bowl", "kit/altar", "kit/relief-mask")
models, pics, bumps, parts = {}, [], [], []
def put(n, at, s, ry=0, share=1.0, front=False):
    if n not in models:
        d = S / n; L = "level-1" if n in FINE else "level-2"; g = glb(d / f"{L}.glb" if (d / f"{L}.glb").exists() else d / "whole.glb"); pics.append(g[4].resize((TEX, TEX), Image.LANCZOS)); bumps.append(g[5].resize((TEX, TEX), Image.LANCZOS)); models[n] = (*g[:4], len(pics) - 1)
    P, N, U, I, k = models[n]; s = np.array([s] * 3 if np.isscalar(s) else s, float); c, q = math.cos(ry), math.sin(ry); R = np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]]); Q = (P * s) @ R.T + at; M = (N / s) @ R.T; M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    if front: I = I[(M[I].mean(1)[:, 2] < .35)]                 # nobody sees the back of a wall
    if n == "kit/floor-tile": I = I[(M[I].mean(1)[:, 1] > .1)]
    use, I2 = np.unique(I, return_inverse=True); Q, M, U, I = Q[use], M[use], U[use], I2.reshape(-1, 3); lo, hi = U.min(0), U.max(0); area = np.linalg.norm(np.cross(Q[I[:, 1]] - Q[I[:, 0]], Q[I[:, 2]] - Q[I[:, 0]]), axis=1).sum() / 2
    parts.append(dict(n=n, P=Q, N=M, U=U, V=(U - lo) / (hi - lo), I=I, k=k, w=math.sqrt(area) * share)); "tile" in n or print(f"{n:22} uv {lo.round(2)} {hi.round(2)} box {Q.min(0).round(2)} {Q.max(0).round(2)}")
F = -.41                                                       # the floor; the bowl stands on it and its fire starts at .72
rng = np.random.default_rng(3)
for j in range(5):
    for i in range(-3, 4): put("kit/floor-tile", (i * 2.0, F + rng.uniform(-.02, .0), j * 2.0 - 5.0), .5, rng.integers(4) * math.pi / 2, share=.8)
put("kit/fire-bowl", (0, F, -1.0), .757, .4, share=1.5)
put("kit/altar", (0, F, 1.55), (.95, .72, .72), 0, share=1.3)
put("kit/relief-mask", (0, 1.02, 3.35), 1.02, 0, share=1.8, front=True)
put("kit/relief-wide", (0, 5.08, 3.45), (.72, .62, .8), 0, front=True); put("kit/relief-wide", (0, F - .95, 3.45), (.72, .62, .8), 0, share=.5, front=True)
for sx in (-1, 1):
    put("kit/wall-wide", (sx * 5.15, F, 3.5), (.8, .95, .8), 0, front=True)
    put("kit/column-mask", (sx * 3.05, F, 1.55), (.6, .86, .6), -sx * .28, share=1.2); put("kit/pier", (sx * 5.7, F, -.9), (.62, .9, .62), sx * .1, share=.7)
put("pots/olla", (-1.72, F, .25), 1.0, .6); put("pots/vase", (1.75, F, .35), 1.0, -.5); put("pots/tripod", (1.25, F, -.75), 1.0, .3)
put("grown/fern", (-2.35, F, -.45), 1.0, 1.1, share=.8); put("grown/fern", (3.0, F, -.35), 1.15, 3.6, share=.8); put("grown/fern", (-4.3, F, .9), 1.3, 5.0, share=.6)
put("kit/rubble", (4.3, F, 1.0), .42, 2.2, share=.8)
def pack(k):
    x = y = row = 0; o = []
    for p in sorted(parts, key=lambda p: -p["w"]):
        w = max(8, round(p["w"] * k)) + 4
        if x + w > ATLAS: x, y, row = 0, y + row, 0
        if y + w > ATLAS or w > ATLAS: return None
        o.append((p, x + 2, y + 2, w - 4)); x += w; row = max(row, w)
    return o
k = 400.0
while (got := pack(k)) is None: k *= .985
verts, index, base = [], [], 0
for p, x, y, w in got: verts.append(np.concatenate([p["P"], p["N"], p["U"], (p["V"] * w + [x, y]) / ATLAS, np.full((len(p["P"]), 1), p["k"])], 1).astype(np.float32)); index.append(p["I"].astype(np.uint32) + base); base += len(p["P"])
Vv, Ii = np.concatenate(verts), np.concatenate(index).reshape(-1); (OUT / "shrine.bin").write_bytes(Vv.tobytes() + Ii.tobytes()); __import__("pathlib").Path(OUT / "shrine.bin.z").write_bytes(__import__("gzip").compress(Vv.tobytes() + Ii.tobytes(), 9, mtime=0)); n = len(pics)
def sheet(L):
    im = Image.new("RGB", (TEX, TEX * n)); [im.paste(t, (0, i * TEX)) for i, t in enumerate(L)]; return im
sheet(pics).save(OUT / "colour.webp", quality=86, method=6); sheet(bumps).save(OUT / "bumps.webp", quality=84, method=6)
mean = [[round(float(c) / 255, 3) for c in np.asarray(t.resize((1, 1), Image.BOX))[0, 0]] for t in pics]
(OUT / "shrine.json").write_text(json.dumps(dict(verts=len(Vv), stride=11, indices=len(Ii), layers=n, tex=TEX, atlas=ATLAS, mean=mean, fire=[0, .72, -1.0], lo=[-6.0, -.6, -4.4], hi=[6.0, 6.6, 3.6])))
print(len(Vv), "vertices", len(Ii) // 3, "triangles", n, "pictures; light map texels a metre", round(k), [f.name + f" {f.stat().st_size / 1e6:.2f} MB" for f in OUT.iterdir()])
