# Painted terracotta pots that break: four kinds, each a real shell (wall 3 cm) and the same shell cut into shards. All paint is drawn here. Processor only.
# blender -b -P tools/temple_pots.py -- concept/temple/shapes/pots [--render picture.png]
#   <kind>/whole.glb, <kind>/shards.glb (meshes shard-00...), pots.json (mass, inertia, outline points; y up, metres, origin at the middle of the bottom)
#   colour, normal and surf (r which fine grain, g roughness, b metal) are stored in the glb the way surface_maps.py leaves them. The front (the face) looks along +z in the glb.
import bpy, sys, os, json, math, struct, tempfile, numpy as np
ARG = sys.argv[sys.argv.index('--') + 1:]; OUT = os.path.abspath(ARG[0]); os.makedirs(OUT, exist_ok=True); TAU = 2 * math.pi; DENSITY = 1900
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
C = {k: np.array(v) / 255 for k, v in dict(clay=(190, 88, 44), cream=(236, 208, 150), ink=(48, 26, 20), red=(132, 34, 24), teal=(42, 132, 124), inner=(128, 62, 38), raw=(222, 150, 100)).items()}
# outer profile (radius, height) from the middle of the bottom to the rim; a third number 1 marks a sharp corner
KINDS = {
 'olla':   dict(wall=.032, n=32, rows=19, seed=3, shards=15, prof=[(0, 0), (.165, 0, 1), (.27, .055), (.335, .175), (.345, .30), (.31, .44), (.22, .545), (.162, .598), (.158, .64), (.182, .69), (.222, .72)]),
 'vase':   dict(wall=.028, n=30, rows=21, seed=5, shards=16, prof=[(0, 0), (.145, 0, 1), (.148, .03), (.122, .075, 1), (.165, .18), (.222, .37), (.238, .52), (.214, .65), (.14, .755), (.112, .83), (.13, .895), (.182, .95)]),
 'tripod': dict(wall=.034, n=34, rows=14, seed=8, shards=13, prof=[(0, .115), (.12, .115), (.22, .14), (.285, .21), (.297, .29), (.282, .355, 1), (.312, .42)]),
 'face':   dict(wall=.030, n=36, rows=21, seed=11, shards=16, prof=[(0, 0), (.16, 0, 1), (.235, .05), (.278, .16), (.287, .29), (.264, .42), (.212, .53), (.17, .60), (.168, .655), (.195, .74), (.232, .78)])}
ORDER = list(KINDS)
# ---------------------------------------------------------------- profile
def spline(P):
    out = []; a = 0
    for i in range(1, len(P)):
        if i == len(P) - 1 or (len(P[i]) > 2 and P[i][2]):
            q = np.array([p[:2] for p in P[a:i + 1]], float); q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
            for k in range(1, len(q) - 2):
                p0, p1, p2, p3 = q[k - 1:k + 3]; t = np.linspace(0, 1, 16, endpoint=False)[:, None]
                out.extend(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
            a = i
    out.append(np.array(P[-1][:2], float)); return np.array(out)
class Profile:
    def __init__(s, K):
        O = spline(K['prof']); s.O = O; L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(O, axis=0).T))]); s.L = L; s.S = L[-1]
        T = np.gradient(O, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.stack([-T[:, 1], T[:, 0]], 1)      # inward: up and toward the axis
        I = O + N * K['wall']; I[:, 0] = np.maximum(I[:, 0], 0); I[0] = (0, O[0, 1] + K['wall']); I[:, 1] = np.maximum(I[:, 1], O[0, 1] + K['wall']); s.I = I
        s.marks = [L[np.argmin(np.hypot(*(O - p[:2]).T))] for p in K['prof'] if len(p) > 2]
    def at(s, l, inner=False): A = s.I if inner else s.O; return np.interp(l, s.L, A[:, 0]), np.interp(l, s.L, A[:, 1])
    def sz(s, z): i = next(i for i in range(len(s.O)) if s.O[i, 0] > .1 and s.O[i, 1] >= z - 1e-6) if z < s.O[-1, 1] else len(s.O) - 1; return s.L[i]
    def rows(s, n, dense=None):
        """arc lengths of the grid's rows: the corners are always among them."""
        stops = [0, *s.marks, s.S]; w = lambda l: 1 + (1.0 if dense and dense[0] < l < dense[1] else 0); x = np.linspace(0, s.S, 600); W = np.concatenate([[0], np.cumsum([w(v) for v in x[1:]])]); Q = np.interp(stops, x, W); R = [0.]
        for k in range(len(stops) - 1): c = max(1, int(round((n - 1) * (Q[k + 1] - Q[k]) / W[-1]))); R += list(np.interp(np.linspace(Q[k], Q[k + 1], c + 1)[1:], W, x))
        R[-1] = s.S; return np.array(R)
# ---------------------------------------------------------------- the moulded face (metres out from the belly), a = metres sideways from the front, z = height
def bump(a, z, x0, z0, rx, rz, p=2.0): d = np.sqrt(((a - x0) / rx) ** 2 + ((z - z0) / rz) ** 2); return np.clip(1 - d ** p, 0, 1) ** .6
def facemap(a, z):
    m = np.abs(a)
    brow = bump(m, z - .10 * (m - .075) ** 1 * 0, .078, .435, .085, .03); eye = bump(m, z, .078, .372, .062, .038); pit = bump(m, z, .078, .372, .034, .019)
    lips = bump(a, z, 0, .225, .100, .050); mouth = bump(a, z, 0, .225, .070, .024); cheek = bump(m, z, .125, .285, .055, .055); chin = bump(a, z, 0, .14, .07, .035)
    band = step(.478, .492, z) * step(.548, .534, z) * step(.27, .24, m)
    return .026 * brow + .019 * eye - .014 * pit + .024 * lips - .022 * mouth + .012 * cheek + .016 * chin + .014 * band
# ---------------------------------------------------------------- noise and brush
def noise(x, y, cell, seed, wrap=0):
    R = np.random.default_rng(seed).random((256, 256)); X, Y = x / cell, y / cell; i, j = np.floor(X).astype(int), np.floor(Y).astype(int); f, g = X - i, Y - j; f = f * f * (3 - 2 * f); g = g * g * (3 - 2 * g)
    w = int(round(wrap / cell)) if wrap else 256; P = lambda a, b: R[b % 256, (a % w) % 256]; return (P(i, j) * (1 - f) + P(i + 1, j) * f) * (1 - g) + (P(i, j + 1) * (1 - f) + P(i + 1, j + 1) * f) * g
def seg(x, y, pts):
    d = np.full(x.shape, 9.)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        vx, vy = bx - ax, by - ay; t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy + 1e-12), 0, 1); d = np.minimum(d, np.hypot(x - ax - t * vx, y - ay - t * vy))
    return d
def poly(x, y, pts):
    """signed distance to a filled outline, below zero inside."""
    ins = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        if ay != by: ins ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) / (by - ay) * (bx - ax))
    d = seg(x, y, pts + pts[:1]); return np.where(ins, -d, d)
# ---------------------------------------------------------------- paint
class Canvas:
    """The outside of one pot: u goes once round (front at .5), l is the way up the profile in metres."""
    def __init__(s, P, seed, W=2048, H=408):
        s.P, s.W, s.H = P, W, H; u = (np.arange(W) + .5) / W; l = (H - .5 - np.arange(H)) / H * P.S; s.u, s.l = np.meshgrid(u, l); r, z = P.at(s.l); s.r, s.z = r, z
        s.round = TAU * r.max(); X = s.u * s.round; wr = s.round
        s.wu = (noise(X, s.l, wr / 90, seed, wr) - .5) * .007 + (noise(X, s.l, wr / 300, seed + 1, wr) - .5) * .003; s.wl = (noise(X, s.l, wr / 90, seed + 2, wr) - .5) * .007 + (noise(X, s.l, wr / 300, seed + 3, wr) - .5) * .003      # the wobble of a hand
        s.tone = noise(X, s.l, wr / 22, seed + 4, wr) - .5; s.brush = noise(X * .18, s.l, .006, seed + 5) - .5; s.fleck = noise(X, s.l, wr / 650, seed + 6, wr)
        s.col = np.ones((H, W, 3)) * C['clay']; s.rough = np.full((H, W), .83); s.h = np.zeros((H, W))
    def fill(s, d, color, h=.0007, rough=.52, soft=.0022):
        m = step(soft, -soft, d); c = C[color] * (1 + .16 * s.brush + .10 * s.tone)[..., None]
        s.col += (c - s.col) * m[..., None]; s.rough += (rough - s.rough) * m; s.h += (h - s.h) * m
    def band(s, z0, z1): """distance to a ring between two heights"""; l = s.l + s.wl; return np.maximum(s.P.sz(z0) - l, l - s.P.sz(z1))
    def ring(s, z0, z1, color, **k): s.fill(s.band(z0, z1), color, **k)
    def line(s, z, w=.006): d = np.abs(s.l + s.wl * .7 - s.P.sz(z)) - w / 2; s.fill(d, 'ink', h=-.0018, rough=.7)
    def cells(s, z0, z1, n, shift=0):
        """local metres inside a band that repeats n times: x from the middle of a cell, y from the middle of the band, and the cell's size"""
        l0, l1 = s.P.sz(z0), s.P.sz(z1); wide = TAU * float(s.P.at((l0 + l1) / 2)[0]) / n
        x = (((s.u + shift) * n + .5) % 1 - .5) * wide + s.wu; y = s.l + s.wl - (l0 + l1) / 2; return x, y, wide, l1 - l0
    def inband(s, d, z0, z1): return np.maximum(d, s.band(z0, z1))
def zigzag(c, z0, z1, n, color, w=.012):
    x, y, W, H = c.cells(z0, z1, n); h = H * .5 - w * .9; d = seg(x, y, [(-W, h), (-W / 2, -h), (0, h), (W / 2, -h), (W, h)]) - w / 2; c.fill(c.inband(d, z0, z1), color)
def teeth(c, z0, z1, n, color, up=True):
    x, y, W, H = c.cells(z0, z1, n); s = 1 if up else -1; c.fill(c.inband(poly(x, y * s, [(-W * .46, -H / 2), (W * .46, -H / 2), (0, H * .46)]), z0, z1), color)
def dots(c, z0, z1, n, color, r):
    x, y, W, H = c.cells(z0, z1, n); c.fill(np.hypot(x, y) - r, color)
def fret(c, z0, z1, n, ink='ink', under='cream', step_color='red'):
    """the stepped fret: a stair that runs into a square hook"""
    c.ring(z0, z1, under); x, y, W, H = c.cells(z0, z1, n); P = lambda a, b: (a * W - W / 2, b * H - H / 2); w = H * .13
    c.fill(c.inband(poly(x, y, [P(.02, .08), P(.66, .08), P(.66, .26), P(.48, .26), P(.48, .44), P(.30, .44), P(.30, .62), P(.14, .62), P(.14, .80), P(.02, .80)]), z0, z1), step_color)
    d = seg(x, y, [P(.14, .84), P(.90, .84), P(.90, .16), P(.76, .16), P(.76, .60), P(.60, .60), P(.60, .44)]) - w / 2; c.fill(c.inband(d, z0, z1), ink, h=.0012)
def spiral_pts(cx, cy, R, turns, flip=1, a0=0): return [(cx + flip * R * (1 - .8 * t) * math.cos(a0 + TAU * turns * t), cy + R * (1 - .8 * t) * math.sin(a0 + TAU * turns * t)) for t in np.linspace(0, 1, int(18 * turns))]
def waves(c, z0, z1, n, color, under=None):
    if under: c.ring(z0, z1, under)
    x, y, W, H = c.cells(z0, z1, n); R = min(H * .36, W * .34); pts = [(-W * .5, -H * .36), (0, -H * .36)] + spiral_pts(0, H * .0, R, 1.6, 1, -math.pi / 2); d = seg(x, y, pts) - H * .075
    d = np.minimum(d, seg(x, y, [(W * .5, -H * .36), (W * .05, -H * .36)]) - H * .075); c.fill(c.inband(d, z0, z1), color, h=.0012)
def sun(c, z, n, R, shift=0):
    x, y, W, H = c.cells(z - R, z + R, n, shift); rr = np.hypot(x, y); a = np.arctan2(y, x); ray = np.abs(((a / TAU * 12) % 1) - .5) * 2
    c.fill(rr - R * (.70 + .32 * np.clip(1 - ray * 1.25, 0, 1)), 'ink'); c.fill(rr - R * (.64 + .28 * np.clip(1 - ray * 1.5, 0, 1)), 'red'); c.fill(rr - R * .66, 'ink'); c.fill(rr - R * .58, 'cream')
    for k in range(8): t = TAU * (k + .5) / 8; c.fill(np.hypot(x - R * .47 * math.cos(t), y - R * .47 * math.sin(t)) - R * .065, 'red')
    c.fill(rr - R * .36, 'ink'); c.fill(rr - R * .30, 'teal')
    for s in (-1, 1): c.fill(np.hypot(x - s * R * .11, y - R * .07) - R * .055, 'ink', h=.0012)
    c.fill(seg(x, y, [(-R * .13, -R * .11), (-R * .05, -R * .15), (R * .05, -R * .15), (R * .13, -R * .11)]) - R * .038, 'ink', h=.0012)
def serpent(c, z0, z1, n):
    """a feathered serpent running round the belly, head first"""
    c.ring(z0, z1, 'cream'); x, y, W, H = c.cells(z0, z1, n); body = [(W * t, H * .17 * math.sin(TAU * t * 1.5 + .6) - H * .05) for t in np.linspace(-.47, .22, 26)]
    for k in range(2, 24, 3):
        (ax, ay), (bx, by) = body[k], body[k + 1]; t = np.array([bx - ax, by - ay]); t /= np.linalg.norm(t); m = np.array([-t[1], t[0]]); P = lambda i, j: (float(ax + t[0] * i * H + m[0] * j * H), float(ay + t[1] * i * H + m[1] * j * H))
        f = [P(.02, .07), P(-.17, .34), P(.13, .24), P(.14, .07)]; d = poly(x, y, f); c.fill(c.inband(d - H * .025, z0, z1), 'ink'); c.fill(c.inband(d, z0, z1), 'teal' if (k // 3) % 2 else 'red')
    d = seg(x, y, body); c.fill(c.inband(d - H * .135, z0, z1), 'ink'); c.fill(c.inband(d - H * .098, z0, z1), 'red', h=.0014)
    for k in range(1, 25, 2): c.fill(c.inband(np.hypot(x - body[k][0], y - body[k][1]) - H * .040, z0, z1), 'cream', h=.0018)
    hx, hy = body[-1]; P = lambda i, j: (hx + i * H, hy + j * H); head = [P(-.05, .13), P(.20, .27), P(.55, .22), P(.66, .08), P(.30, .02), P(.62, -.15), P(.46, -.27), P(.12, -.20), P(-.05, -.12)]; d = poly(x, y, head)
    c.fill(c.inband(d - H * .035, z0, z1), 'ink'); c.fill(c.inband(d, z0, z1), 'teal', h=.0016); c.fill(np.hypot(x - P(.24, .15)[0], y - P(.24, .15)[1]) - H * .065, 'cream', h=.002); c.fill(np.hypot(x - P(.26, .15)[0], y - P(.26, .15)[1]) - H * .032, 'ink', h=.0022)
    c.fill(c.inband(seg(x, y, [P(.36, -.02), P(.58, -.02), P(.72, .06)]) - H * .02, z0, z1), 'red'); [c.fill(c.inband(poly(x, y, [P(i, .03), P(i + .09, .045), P(i + .04, -.07)]), z0, z1), 'cream') for i in (.34, .48)]
def facepaint(c):
    a = (c.u - .5) * TAU * .28 + c.wu; z = c.z + c.wl; m = np.abs(a)
    el = lambda x0, z0, rx, rz, mm=None: (np.sqrt(((((m if mm is None else mm)) - x0) / rx) ** 2 + ((z - z0) / rz) ** 2) - 1) * min(rx, rz)
    c.fill(poly(a, z, [(-.215, .14), (-.235, .30), (-.20, .47), (.20, .47), (.235, .30), (.215, .14), (.09, .095), (-.09, .095)]), 'clay', rough=.62, h=0)
    edge = [(-.215, .14), (-.235, .30), (-.20, .462), (.20, .462), (.235, .30), (.215, .14), (.09, .095), (-.09, .095), (-.215, .14)]; c.fill(seg(a, z, edge) - .011, 'ink', h=.0012); c.fill(seg(a, z, edge) - .004, 'cream', h=.0016)
    brow = seg(m, z, [(.012, .418), (.05, .446), (.11, .446), (.158, .412)]) - .014; c.fill(brow, 'ink', h=.0012)
    c.fill(el(.078, .372, .058, .034), 'ink'); c.fill(el(.078, .372, .047, .025), 'cream'); c.fill(el(.072, .369, .019, .021), 'ink', h=.0014); c.fill(el(.079, .377, .005, .005), 'cream', h=.0016)
    c.fill(el(0, .225, .098, .048, a), 'ink'); c.fill(el(0, .225, .088, .040, a), 'red'); c.fill(el(0, .225, .062, .022, a), 'ink')
    for x0 in (-.033, 0, .033): c.fill(np.maximum(np.maximum(np.abs(a - x0) - .012, np.abs(z - .235) - .010), el(0, .225, .060, .021, a)), 'cream')
    for k, col in ((0, 'teal'), (1, 'cream'), (2, 'teal')): c.fill(np.maximum(np.abs(z - (.318 - k * .022)) - .007, np.abs(m - .135) - (.038 - k * .007)), col)
    c.fill(seg(a, z, [(-.032, .148), (0, .128), (.032, .148)]) - .006, 'ink')
def paint(name, P, seed):
    c = Canvas(P, seed); top = P.O[-1, 1]; bot = P.O[0, 1]
    if name == 'olla':
        c.ring(.035, .10, 'red'); c.line(.10); teeth(c, .103, .148, 26, 'ink'); c.ring(.150, .366, 'cream'); c.line(.15); sun(c, .258, 4, .100, 0)
        x, y, W, H = c.cells(.155, .362, 4, .125); [c.fill(c.inband(seg(x, y, spiral_pts(s * W * .09, 0, H * .30, 1.7, s, math.pi)) - .0095, .155, .362), 'ink', h=.0012) for s in (-1, 1)]; [c.fill(np.hypot(x, y - s * H * .34) - .016, 'red') for s in (-1, 1)]
        c.line(.368, .009); fret(c, .375, .462, 9); c.line(.466, .009); teeth(c, .471, .515, 22, 'red', False); c.ring(.518, .60, 'red'); zigzag(c, .53, .592, 12, 'cream', .011); c.line(.603); c.ring(.606, .664, 'cream'); dots(c, .606, .664, 14, 'ink', .012); c.line(.668); c.ring(.672, top + .1, 'red')
    if name == 'vase':
        c.ring(0, .075, 'ink'); c.ring(.078, .165, 'red'); teeth(c, .078, .165, 12, 'cream'); c.line(.17); waves(c, .178, .268, 8, 'ink', 'cream'); c.line(.273)
        serpent(c, .29, .515, 2); c.line(.284, .009); c.line(.522, .009); fret(c, .53, .628, 8, 'ink', 'cream', 'teal'); c.line(.634, .008); c.ring(.64, .745, 'red'); teeth(c, .665, .745, 14, 'ink', False); dots(c, .648, .672, 20, 'cream', .009)
        c.line(.752); c.ring(.756, .885, 'cream'); zigzag(c, .775, .845, 8, 'ink', .012); zigzag(c, .805, .875, 8, 'red', .008); c.line(.89); c.ring(.894, top + .1, 'red')
    if name == 'tripod':
        c.ring(bot - .1, .15, 'ink'); c.ring(.153, .195, 'red'); c.line(.198); fret(c, .205, .315, 9, 'ink', 'cream', 'red'); c.line(.321, .009); c.ring(.327, .36, 'teal'); dots(c, .327, .36, 30, 'ink', .008); c.line(.364); c.ring(.368, top + .1, 'red'); teeth(c, .37, .40, 28, 'cream')
    if name == 'face':
        c.ring(.03, .075, 'red'); c.line(.08); waves(c, .012 + .072, .128, 16, 'ink'); facepaint(c)
        x, y, W, H = c.cells(.16, .44, 2, .25); c.fill(seg(x, y, spiral_pts(0, 0, .085, 2.2, 1, math.pi / 2)) - .012, 'ink', h=.0012); [c.fill(np.hypot(x - s * .1, y - t * .085) - .017, 'red') for s in (-1, 1) for t in (-1, 1)]
        c.ring(.478, .55, 'ink'); c.ring(.486, .542, 'cream'); x, y, W, H = c.cells(.486, .542, 18); c.fill(np.maximum(np.abs(x) - W * .30, np.abs(y) - .019), 'ink'); c.fill(np.maximum(np.abs(x) - W * .20, np.abs(y) - .012), 'teal', h=.0012); x, y, W, H = c.cells(.486, .542, 18, .5 / 18); c.fill(np.hypot(x, y) - .008, 'red')
        teeth(c, .555, .60, 20, 'red'); c.ring(.605, .66, 'red'); zigzag(c, .605, .66, 12, 'cream', .009); c.line(.665); c.ring(.67, top + .1, 'cream'); waves(c, .675, .742, 10, 'ink'); c.ring(.747, top + .1, 'red')
    # worn and painted shade: hollows darker, the belly a little lighter, paint rubbed off in small flecks down to the clay
    O = P.O; d1 = np.gradient(O, axis=0); ang = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0])); curve = np.gradient(ang) / np.maximum(np.gradient(P.L), 1e-5); k = np.convolve(np.pad(curve, 6, 'edge'), np.ones(13) / 13, 'valid'); hollow = np.interp(c.l, P.L, np.clip(-k / 14, 0, 1)); crest = np.interp(c.l, P.L, np.clip(k / 9, 0, 1))
    up = np.interp(c.l, P.L, d1[:, 0] / np.maximum(np.hypot(*d1.T), 1e-9))      # how far the surface looks down
    shade = 1 - .30 * hollow - .16 * np.clip(up, 0, 1) * step(.02, .1, c.l) - .22 * step(.10, 0, c.z - bot) + .10 * crest
    wear = step(.83, .90, c.fleck + .25 * c.tone); c.col += (C['clay'] * 1.08 - c.col) * (wear * .8)[..., None]; c.rough += (.85 - c.rough) * wear
    c.col *= (shade * (1 + .16 * c.tone + .05 * (c.fleck - .5)))[..., None]; c.col += (np.array([.10, .07, .02]) * step(.0, .5, -c.tone)[..., None]) * .25
    coil = .00075 * np.sin(c.l * TAU / .031 + c.tone * 3) ** 2; c.h += coil + .0009 * c.brush + .0005 * (c.fleck - .5) - .0006 * wear
    return c
def strip(name, P, seed):
    """512 rows of the atlas: outside (4..412), inside, swatch for the small parts, broken clay."""
    col = np.ones((512, 2048, 3)) * C['clay']; rough = np.full((512, 2048), .83); h = np.zeros((512, 2048)); c = paint(name, P, seed)
    col[4:412], rough[4:412], h[4:412] = c.col, c.rough, c.h; col[:4], rough[:4], h[:4] = c.col[0], c.rough[0], c.h[0]; col[412:418], rough[412:418] = c.col[-1], c.rough[-1]
    x, y = np.meshgrid(np.arange(2048) + .5, np.arange(512) + .5); n1 = noise(x, y, 24, seed + 9); n2 = noise(x, y, 5, seed + 10); n3 = noise(x, y, 2, seed + 11)
    deep = step(424, 468, y)      # inside: darker the deeper it goes
    I = C['inner'] * ((1.05 - .55 * deep) * (.88 + .25 * n1))[..., None]; m = (y >= 420) & (y < 472); col[m] = I[m]; rough[m] = .9; h[m] = (np.sin(y * .5) * .0006 + n2 * .0006)[m]
    t = (x / 2048 - .52) / .21; m = (y >= 420) & (y < 472) & (t >= 0) & (t < 1); tt = t + (n1 - .5) * .025
    S = np.ones((512, 2048, 3)) * C['clay']; R = np.full((512, 2048), .55)
    for a, b, k in ((0, .13, 'teal'), (.13, .19, 'ink'), (.19, .34, 'cream'), (.34, .40, 'ink'), (.40, .58, 'red'), (.58, .63, 'ink'), (.63, .76, 'cream'), (.76, .81, 'ink'), (.81, 1.01, 'red')): S[(tt >= a) & (tt < b)] = C[k]
    col[m] = (S * (.9 + .2 * n2)[..., None])[m]; rough[m] = R[m]; h[m] = (n2 * .0007)[m]
    m = (y >= 420) & (y < 472) & (x / 2048 >= .75) & (x / 2048 < .83); col[m] = (C['clay'] * (.9 + .2 * n1)[..., None])[m]; rough[m] = .82; h[m] = (n2 * .0008)[m]
    m = y >= 472; R2 = C['raw'] * (.80 + .30 * n1 + .16 * (n3 - .5))[..., None]; R2 = np.where((n2 > .72)[..., None], R2 * .66, R2); R2 = np.where((n3 > .84)[..., None], C['cream'], R2)
    edge = step(486, 472, y) + step(494, 508, y); R2 = R2 * (1 - .22 * np.clip(edge, 0, 1))[..., None]; col[m] = R2[m]; rough[m] = .92; h[m] = (n2 * .0022 + n1 * .002)[m]
    px = TAU * P.O[:, 0].max() / 2048; py = P.S / 408
    nx = -(np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px); ny = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * py); ny[[0, -1]] = 0      # up in the picture is up the pot
    N = np.stack([nx * .9, ny * .9, np.ones_like(nx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return np.clip(col, 0, 1), np.clip(rough, 0, 1), N * .5 + .5
def save_jpg(a, q=92):
    H, W = a.shape[:2]; im = bpy.data.images.new('t', W, H, alpha=False); rgba = np.ones((H, W, 4), 'f4'); rgba[..., :3] = a[::-1]; im.pixels.foreach_set(rgba.ravel())
    f = os.path.join(tempfile.mkdtemp(), 't.jpg'); im.file_format = 'JPEG'; im.save(filepath=f, quality=q); bpy.data.images.remove(im); return open(f, 'rb').read()
# ---------------------------------------------------------------- geometry
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def uv_at(k, row, u): return (u, (k * 512 + row) / 2048)
def body(name, K, P, k):
    """The shell as one grid: every point has an outer and an inner place, so a piece of the grid is a piece of the wall."""
    R = np.random.default_rng(K['seed']); n = K['n']; l = P.rows(K['rows'], (P.sz(.13), P.sz(.55)) if name == 'face' else None); m = len(l)
    th = np.linspace(0, TAU, n + 1)[:-1]
    if name == 'face': x = np.linspace(0, TAU, 2000); d = 1 + 1.5 * step(1.25, .85, np.abs(x - math.pi)); W = np.cumsum(d); W = (W - W[0]) / (W[-1] - W[0]) * TAU; th = np.interp(th, W, x)
    gap = np.diff(np.concatenate([th, [th[0] + TAU]])); TH = np.zeros((n, m)); L = np.zeros((n, m))
    fixed = {0, m - 1} | {int(np.argmin(np.abs(l - q))) for q in P.marks}; jit = .12 if name == 'face' else .27
    for i in range(n):
        for j in range(m):
            TH[i, j] = th[i] + R.uniform(-jit, jit) * min(gap[i], gap[i - 1]); L[i, j] = l[j] if j in fixed else l[j] + R.uniform(-jit, jit) * min(l[j] - l[j - 1], l[j + 1] - l[j])
    TH[:, 0] = th; O = np.zeros((n, m, 3)); I = np.zeros((n, m, 3))
    for inner, A in ((False, O), (True, I)):
        r, z = P.at(L, inner)
        if name == 'face' and not inner: r = r + facemap((np.where(TH > TAU, TH - TAU, TH) - math.pi) * .28, z) * (r > .12)
        if not inner: r = r * (1 + .007 * np.sin(TH * 3 + z * 7 + k) * (r > .05))      # thrown by hand: not quite round
        phi = TH - math.pi; A[..., 0] = r * np.sin(phi); A[..., 1] = -r * np.cos(phi); A[..., 2] = z
    O[:, 0] = (0, 0, O[0, 0, 2]); I[:, 0] = (0, 0, I[0, 0, 2])
    tris = []      # corners as (column, row, column not wrapped)
    for i in range(n):
        for j in range(m - 1):
            a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            if j == 0: tris.append((a, c, d)); continue
            tris += [(a, b, c), (a, c, d)] if R.random() < .5 else [(a, b, d), (b, c, d)]
    key = lambda v: (v[0] % n if v[1] else 0, v[1])
    def normals(A, flip):
        N = np.zeros((n, m, 3))
        for t in tris:
            p = [A[key(v)] for v in t]; f = np.cross(p[1] - p[0], p[2] - p[0]) * (-1 if flip else 1)
            for v in t: N[key(v)] += f
        return unit(N)
    return dict(n=n, m=m, O=O, I=I, NO=normals(O, False), NI=normals(I, True), TH=TH, L=L, tris=tris, key=key, S=P.S, top=P.O[-1])
def piece(B, k, which):
    """The closed triangles of some of the grid: outside, inside, the rim, and pale broken clay where it was cut. -> list of (p[3], n[3], uv[3])"""
    n, m, O, I, key = B['n'], B['m'], B['O'], B['I'], B['key']; out = []; edges = {}
    def th(v): return (B['TH'][v[0] % n, v[1]] + (TAU if v[0] >= n else 0)) / TAU
    for t in which:
        tri = B['tris'][t]; us = [th(v) for v in tri]
        if tri[0][1] == 0: us[0] = (us[1] + us[2]) / 2
        out.append(([O[key(v)] for v in tri], [B['NO'][key(v)] for v in tri], [uv_at(k, 412 - B['L'][v[0] % n, v[1]] / B['S'] * 408, u) for v, u in zip(tri, us)]))
        rv = tri[::-1]; out.append(([I[key(v)] for v in rv], [B['NI'][key(v)] for v in rv], [uv_at(k, 424 + 44 * (1 - v[1] / (m - 1)), th(v) * .49 + .005) for v in rv]))
        for a, b in zip(tri, tri[1:] + tri[:1]):
            ka, kb = key(a), key(b)
            if ka == kb: continue
            if (kb, ka) in edges: del edges[(kb, ka)]
            else: edges[(ka, kb)] = (a, b)
    def quad(p, uv, nn=None):
        for s in ((0, 1, 2), (0, 2, 3)):
            q = [p[i] for i in s]; f = unit(np.cross(q[1] - q[0], q[2] - q[0])); out.append((q, [f] * 3 if nn is None else [nn[i] for i in s], [uv[i] for i in s]))
    lip = lambda v: (O[key(v)] + I[key(v)]) / 2 + np.array([0, 0, np.linalg.norm(O[key(v)] - I[key(v)]) * .42])
    for (ka, kb), (a, b) in edges.items():
        if ka[1] == m - 1 and kb[1] == m - 1:
            La, Lb = lip(a), lip(b); up = np.array([0, 0, 1.]); ua, ub = th(a), th(b)
            quad([O[kb], O[ka], La, Lb], [uv_at(k, 4, ub), uv_at(k, 4, ua), uv_at(k, 9, ua), uv_at(k, 9, ub)], [B['NO'][kb], B['NO'][ka], up, up])
            quad([Lb, La, I[ka], I[kb]], [uv_at(k, 9, ub), uv_at(k, 9, ua), uv_at(k, 16, ua), uv_at(k, 16, ub)], [up, up, B['NI'][ka], B['NI'][kb]])
        else:
            u0 = (hash((ka, kb)) % 97) / 100; u1 = u0 + np.linalg.norm(O[kb] - O[ka]) / 1.8
            quad([O[kb], O[ka], I[ka], I[kb]], [uv_at(k, 475, u1), uv_at(k, 475, u0), uv_at(k, 507, u0), uv_at(k, 507, u1)])
    return out
def volume(T): return sum(np.dot(p[0], np.cross(p[1], p[2])) for p, _, _ in T) / 6
def solidify(faces, uvs, smooth=40):
    """faces: corner positions. Turns them outward and smooths where the bend is gentle."""
    T = [(list(map(np.array, f)), None, list(u)) for f, u in zip(faces, uvs)]
    if volume(T) < 0: T = [(p[::-1], None, u[::-1]) for p, _, u in T]
    F = [unit(np.cross(p[1] - p[0], p[2] - p[0])) for p, _, _ in T]; near = {}
    for (p, _, _), f, i in zip(T, F, range(len(T))):
        for v in p: near.setdefault(tuple(np.round(v, 5)), []).append(i)
    lim = math.cos(math.radians(smooth)); return [(p, [unit(sum(F[j] for j in near[tuple(np.round(v, 5))] if F[j] @ F[i] > lim)) for v in p], u) for i, (p, _, u) in enumerate(T)]
def loft(rings, uvr, capuv=None):
    """rings of points one after another, closed at both ends; uvr[ring] = (u, v) or a function of the place around."""
    n = len(rings[0]); F, U = [], []
    for a in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n; q = [rings[a][i], rings[a][j], rings[a + 1][j], rings[a + 1][i]]; uv = [uvr(a, i), uvr(a, i + 1), uvr(a + 1, i + 1), uvr(a + 1, i)]
            for s in ((0, 1, 2), (0, 2, 3)): F.append([q[x] for x in s]); U.append([uv[x] for x in s])
    for a, rev in ((0, True), (len(rings) - 1, False)):
        c = sum(rings[a]) / n
        for i in range(n):
            t = [c, rings[a][i], rings[a][(i + 1) % n]]; uv = [uvr(a, i + .5), uvr(a, i), uvr(a, i + 1)]; F.append(t[::-1] if rev else t); U.append(uv[::-1] if rev else uv)
    return solidify(F, U)
def tube(path, radii, k, sides=6, stripes=1.0, uv=None):
    path = [np.array(p, float) for p in path]; rings = []
    side = unit(np.cross(path[-1] - path[0], path[len(path) // 2] - path[0] + 1e-4))
    for i, p in enumerate(path):
        t = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]); a = unit(side - t * (side @ t)); b = np.cross(t, a); rings.append([p + radii[i] * (a * math.cos(TAU * s / sides) + b * math.sin(TAU * s / sides)) for s in range(sides)])
    return loft(rings, uv or (lambda a, i: uv_at(k, 424 + 40 * min(i / sides, 1), .522 + .205 * ((a / (len(path) - 1) * stripes) % 1.0001))))
def around(phi, r, z): return np.array([r * math.sin(phi), -r * math.cos(phi), z])
def extras(name, P, k):
    """handles, lugs, feet, nose and ear discs: closed little solids that stay with the shard they sit on."""
    E = []; R = lambda z: float(np.interp(P.sz(z), P.L, P.O[:, 0]))
    if name == 'olla':
        for s in (-1, 1):
            a = s * math.pi / 2; z = .47; path = [around(a + d, R(z - .012 * (d != 0)) + out - .012, z - .02 * (1 - abs(d) / .3)) for d, out in ((-.32, 0), (-.23, .045), (-.08, .068), (.08, .068), (.23, .045), (.32, 0))]
            E.append(tube(path, [.030, .027, .025, .025, .027, .030], k, 7, 2))
    if name == 'vase':
        for s in (-1, 1):
            a = s * math.pi / 2; path = [around(a, r, z) for r, z in ((.114, .862), (.175, .895), (.238, .865), (.262, .79), (.247, .70), (.196, .645))]; E.append(tube(path, [.026, .024, .022, .022, .023, .028], k, 7, 2))
    if name == 'tripod':
        for i in range(3):
            a = math.pi + TAU * i / 3 + math.pi / 3; rings = [[around(a, rr, z) + rad * np.array([math.cos(TAU * s / 8), math.sin(TAU * s / 8), 0]) for s in range(8)] for z, rr, rad in ((0, .19, .052), (.022, .19, .062), (.07, .178, .046), (.165, .155, .068))]
            E.append(loft(rings, lambda q, j: uv_at(k, 446, .522 + .205 * (.02, .22, .5, .9)[q])))
    if name == 'face':
        clay = lambda a_, i_: uv_at(k, 446 + 10 * math.sin(TAU * i_ / 9), .79 + .006 * a_)
        z0, z1 = .392, .287; r0, r1 = R(z0), R(z1)
        path = [around(0, r0 - .012, z0), around(0, R(.355) + .012, .355), around(0, R(.32) + .024, .322), around(0, R(z1) + .026, z1 + .004), around(0, R(z1) - .004, z1 - .012)]
        E.append(tube(path, [.012, .013, .019, .027, .012], k, 9, uv=clay))
        for s in (-1, 1): a = s * .085; E.append(tube([around(a, R(z1) - .012, z1 + .012), around(a, R(z1) + .016, z1 + .002), around(a, R(z1) - .008, z1 - .01)], [.010, .019, .010], k, 7, uv=clay))
        for s in (-1, 1):
            a = s * 1.22; z = .335; o = around(a, 1, 0); t = np.array([math.cos(a), math.sin(a), 0]); up = np.array([0, 0, 1.]); c = around(a, R(z) - .012, z)
            prof = ((0, .068, .05), (.030, .068, .05), (.040, .058, .30), (.028, .040, .48), (.028, .030, .15), (.046, .016, .05))
            E.append(loft([[c + o * d + rad * (t * math.cos(TAU * q / 12) + up * math.sin(TAU * q / 12)) for q in range(12)] for d, rad, _ in prof], lambda q, j: uv_at(k, 446, .522 + .205 * prof[q][2])))
            E.append(tube([around(a, R(.25) + .012, .268), around(a, R(.23) + .024, .235), around(a, R(.20) + .022, .20)], [.012, .020, .024], k, 6, 1))
    return E
def cut(B, K, P):
    """Voronoi-like cut of the grid's triangles: seeds spread over the outside, unequal weights for unequal pieces; strays go to a neighbour."""
    R = np.random.default_rng(K['seed'] + 100); T = B['tris']; key = B['key']; C_ = np.array([sum(B['O'][key(v)] for v in t) / 3 for t in T]); want = K['shards']
    seeds = [int(R.integers(len(T)))]
    while len(seeds) < want:
        d = np.min([np.linalg.norm(C_ - C_[s], axis=1) for s in seeds], axis=0); seeds.append(int(R.choice(len(T), p=d ** 3 / (d ** 3).sum())))
    W = R.uniform(.82, 1.22, want); lab = np.argmin(np.stack([np.linalg.norm(C_ - C_[s], axis=1) * w for s, w in zip(seeds, W)]) + R.uniform(0, .018, (want, len(T))), axis=0)
    E = {}; nb = [[] for _ in T]
    for i, t in enumerate(T):
        for a, b in zip(t, t[1:] + t[:1]):
            e = tuple(sorted((key(a), key(b))))
            if e[0] == e[1]: continue
            if e in E: nb[i].append(E[e]); nb[E[e]].append(i)
            else: E[e] = i
    for _ in range(4):
        seen = np.zeros(len(T), bool); comps = {}
        for i in range(len(T)):
            if seen[i]: continue
            q = [i]; seen[i] = True
            for a in q:
                for b in nb[a]:
                    if not seen[b] and lab[b] == lab[i]: seen[b] = True; q.append(b)
            comps.setdefault(lab[i], []).append(q)
        for l_, cs in comps.items():
            cs.sort(key=len)
            for c in cs[:-1] + ([cs[-1]] if len(cs[-1]) < 6 else []):
                other = [lab[b] for a in c for b in nb[a] if lab[b] != l_]
                if other: lab[c] = max(set(other), key=other.count)
    groups = [np.where(lab == l_)[0] for l_ in sorted(set(lab))]; return groups, [C_[g].mean(0) for g in groups], C_
# ---------------------------------------------------------------- mass
yup = lambda p: np.array([p[0], p[2], -p[1]])
def mass_of(T):
    v = 0; c = np.zeros(3); S = np.zeros((3, 3))
    for p, _, _ in T:
        a, b, d = map(yup, p); det = np.dot(a, np.cross(b, d)); s = a + b + d; v += det / 6; c += det / 24 * s; S += det / 120 * (np.outer(a, a) + np.outer(b, b) + np.outer(d, d) + np.outer(s, s))
    c /= v; S -= v * np.outer(c, c); return v * DENSITY, c, DENSITY * (np.trace(S) * np.eye(3) - S)
def support(pts, dirs):
    got = []
    for d in dirs:
        i = int(np.argmax(pts @ d))
        if i not in got: got.append(i)
    return pts[got]
def fib(n): i = np.arange(n) + .5; y = 1 - 2 * i / n; r = np.sqrt(1 - y * y); a = i * 2.39996323; return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
def outline(pts):
    """convex outline of the pot as a body of revolution: the upper hull of (height, radius)"""
    q = sorted(zip(pts[:, 1], np.hypot(pts[:, 0], pts[:, 2]))); H = []
    for y, r in q:
        while len(H) > 1 and (H[-1][0] - H[-2][0]) * (r - H[-2][1]) - (H[-1][1] - H[-2][1]) * (y - H[-2][0]) >= 0: H.pop()
        H.append((y, r))
    y0, y1 = q[0][0], q[-1][0]; H = [(y0, 0)] + [h for h in H] + [(y1, 0)]; out = [H[0]]
    for h in H[1:]:
        if abs(h[0] - out[-1][0]) + abs(h[1] - out[-1][1]) > .012: out.append(h)
    i = 1
    while i < len(out) - 1:      # drop corners that barely bend
        (ay, ar), (by, br), (cy, cr) = out[i - 1:i + 2]; L = math.hypot(cy - ay, cr - ar)
        if abs((cy - ay) * (br - ar) - (cr - ar) * (by - ay)) / (L + 1e-9) < .006: out.pop(i)
        else: i += 1
    return [(float(r), float(y)) for y, r in out]
# ---------------------------------------------------------------- glb
def glb(path, meshes, pictures):
    """meshes: [(name, triangles)], pictures: (normal, colour, surf) jpeg bytes, in the order the finished kit pieces use."""
    bin_ = bytearray(); views = []; acc = []; nodes = []; ms = []
    def view(b, target=None):
        bin_.extend(b'\0' * (-len(bin_) % 4)); v = dict(buffer=0, byteOffset=len(bin_), byteLength=len(b)); bin_.extend(b)
        if target: v['target'] = target
        views.append(v); return len(views) - 1
    def accessor(a, ct, typ, target, **kw): acc.append(dict(bufferView=view(a.tobytes(), target), componentType=ct, count=len(a), type=typ, **kw)); return len(acc) - 1
    for name, T in meshes:
        seen = {}; P, N, U, I = [], [], [], []
        for p, n, u in T:
            for a, b, c in zip(p, n, u):
                a, b = yup(a), yup(b); kk = (tuple(np.round(a, 5)), tuple(np.round(b, 2)), tuple(np.round(c, 5)))
                if kk not in seen: seen[kk] = len(P); P.append(a); N.append(b); U.append(c)
                I.append(seen[kk])
        P = np.array(P, '<f4'); at = dict(POSITION=accessor(P, 5126, 'VEC3', 34962, min=P.min(0).tolist(), max=P.max(0).tolist()), NORMAL=accessor(unit(np.array(N)).astype('<f4'), 5126, 'VEC3', 34962), TEXCOORD_0=accessor(np.array(U, '<f4'), 5126, 'VEC2', 34962))
        ms.append(dict(name=name, primitives=[dict(attributes=at, indices=accessor(np.array(I, '<u2'), 5123, 'SCALAR', 34963), material=0)])); nodes.append(dict(mesh=len(ms) - 1, name=name))
    images = [dict(bufferView=view(d), mimeType='image/jpeg', name=n) for n, d in zip(('normal', 'color', 'surface'), pictures)]; bin_.extend(b'\0' * (-len(bin_) % 4))
    j = dict(asset=dict(version='2.0', generator='temple_pots.py', extras=dict(surface=1)), scene=0, scenes=[dict(name='Scene', nodes=list(range(len(nodes))))], nodes=nodes, meshes=ms,
             materials=[dict(name='painted', doubleSided=True, normalTexture=dict(index=0, scale=1), pbrMetallicRoughness=dict(baseColorTexture=dict(index=1), metallicRoughnessTexture=dict(index=2), metallicFactor=1, roughnessFactor=1))],
             textures=[dict(sampler=0, source=i) for i in range(3)], images=images, samplers=[dict(magFilter=9729, minFilter=9987)], accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(bin_))])
    h = json.dumps(j, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); open(path, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(h) + len(bin_), len(h), 0x4E4F534A) + h + struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))
# ---------------------------------------------------------------- build
col = np.zeros((2048, 2048, 3)); rough = np.zeros((2048, 2048)); nrm = np.zeros((2048, 2048, 3)); built = {}
for k, (name, K) in enumerate(KINDS.items()):
    P = Profile(K); col[k * 512:(k + 1) * 512], rough[k * 512:(k + 1) * 512], nrm[k * 512:(k + 1) * 512] = strip(name, P, K['seed'] * 17); built[name] = (k, K, P)
surf = np.stack([np.full((512, 512), .5), rough.reshape(512, 4, 512, 4).mean((1, 3)), np.zeros((512, 512))], -1)
pictures = (save_jpg(nrm, 90), save_jpg(col, 90), save_jpg(surf, 92)); data = {}; models = {}
for name, (k, K, P) in built.items():
    B = body(name, K, P, k); E = extras(name, P, k); groups, mids, cents = cut(B, K, P); shards = [piece(B, k, g) for g in groups]
    for e in E:      # each small part goes with the shard it touches
        c = sum(sum(p) for p, _, _ in e) / (3 * len(e)); i = int(np.argmin(np.linalg.norm(cents - c, axis=1))); s = next(s for s, g in enumerate(groups) if i in g); shards[s] = shards[s] + e
    whole = piece(B, k, range(len(B['tris']))) + [t for e in E for t in e]; models[name] = (whole, shards)
    os.makedirs(f'{OUT}/{name}', exist_ok=True); glb(f'{OUT}/{name}/whole.glb', [(name, whole)], pictures); glb(f'{OUT}/{name}/shards.glb', [(f'shard-{i:02d}', s) for i, s in enumerate(shards)], pictures)
    parts = [mass_of(s) for s in shards]; M = sum(p[0] for p in parts); com = sum(p[0] * p[1] for p in parts) / M
    I = sum(p[2] + p[0] * (np.dot(p[1] - com, p[1] - com) * np.eye(3) - np.outer(p[1] - com, p[1] - com)) for p in parts)
    verts = np.array([yup(v) for p, _, _ in whole for v in p]); verts[:, 1] -= 0; prof = outline(verts)
    # corner points: the lowest ring (what it stands on), then whatever reaches furthest in many directions
    low = verts[verts[:, 1] < verts[:, 1].min() + .004]; ring = support(low, [np.array([math.cos(a), 0, math.sin(a)]) for a in np.linspace(0, TAU, 12, endpoint=False)])
    pts = [*ring]
    for d in [np.array([math.cos(a), t, math.sin(a)]) for t in (-.6, 0, .55, 1.6) for a in np.linspace(0, TAU, 12, endpoint=False) + t] + list(fib(24)):
        v = verts[int(np.argmax(verts @ unit(d)))]
        if len(pts) < 76 and all(np.linalg.norm(v - q) > .022 for q in pts): pts.append(v)
    r4 = lambda a: np.round(a, 4).tolist()
    sh = []
    for i, (s, (mm, c, Ii)) in enumerate(zip(shards, parts)):
        V = np.unique(np.round(np.array([yup(v) for p, _, _ in s for v in p]), 4), axis=0); q = support(V, [np.array([x, y, z], float) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)] + [s_ * e for e in np.eye(3) for s_ in (-1, 1)] + list(fib(8)))
        if len(q) < 8: q = support(V, fib(40))[:16]
        sh.append(dict(name=f'shard-{i:02d}', centre=r4(c), mass=round(float(mm), 4), inertia=np.round(Ii, 6).tolist(), points=r4(q[:16])))
    data[name] = dict(height=round(float(verts[:, 1].max()), 4), radius=round(float(np.hypot(verts[:, 0], verts[:, 2]).max()), 4), mass=round(float(M), 3), inertia=np.round(I, 5).tolist(), com=r4(com), profile=r4(prof), points=r4(pts), shards=sh)
    size = verts.max(0) - verts.min(0)
    print(name, 'tris', len(whole), 'size', np.round(size, 2).tolist(), 'mass', round(float(M), 1), 'kg, shards', len(shards), 'points', len(pts), 'closed volume', round(volume(whole) * 1000, 2), 'l', flush=True)
json.dump(data, open(f'{OUT}/pots.json', 'w'), separators=(',', ':'))
# ---------------------------------------------------------------- picture
def show(name, T, mat, at, turn=0.0, tilt=None):
    me = bpy.data.meshes.new(name); V = [v for p, _, _ in T for v in p]; me.from_pydata([tuple(v) for v in V], [], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(T))])
    uv = me.uv_layers.new(); flat = np.array([(u, 1 - v) for _, _, U in T for u, v in U], 'f4'); uv.data.foreach_set('uv', flat.ravel())
    for f in me.polygons: f.use_smooth = True
    me.normals_split_custom_set([tuple(unit(n)) for _, N, _ in T for n in N]); me.materials.append(mat); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); o.location = at; o.rotation_euler = (0, 0, turn)
    return o
def render(path, width=1600, height=800, samples=48, view='front'):
    from mathutils import Vector, Matrix
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.render.resolution_x, sc.render.resolution_y = width, height; sc.view_settings.view_transform = 'Standard'
    tmp = tempfile.mkdtemp(); ims = []
    for n, b in zip(('n', 'c', 's'), pictures):
        f = f'{tmp}/{n}.jpg'; open(f, 'wb').write(b); im = bpy.data.images.load(f); ims.append(im)
        if n != 'c': im.colorspace_settings.name = 'Non-Color'
    mat = bpy.data.materials.new('pot'); mat.use_nodes = True; N = mat.node_tree.nodes; L = mat.node_tree.links; bs = N['Principled BSDF']
    def tex(im): t = N.new('ShaderNodeTexImage'); t.image = im; return t
    L.new(tex(ims[1]).outputs['Color'], bs.inputs['Base Color']); sep = N.new('ShaderNodeSeparateColor'); L.new(tex(ims[2]).outputs['Color'], sep.inputs[0]); L.new(sep.outputs[1], bs.inputs['Roughness']); nm = N.new('ShaderNodeNormalMap'); L.new(tex(ims[0]).outputs['Color'], nm.inputs['Color']); L.new(nm.outputs[0], bs.inputs['Normal'])
    def stone(rgb):
        m = bpy.data.materials.new('stone'); m.use_nodes = True; T = m.node_tree; b = T.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .95; no = T.nodes.new('ShaderNodeTexNoise'); no.inputs['Scale'].default_value = 3; no.inputs['Detail'].default_value = 8; ra = T.nodes.new('ShaderNodeValToRGB'); ra.color_ramp.elements[0].position = .35; ra.color_ramp.elements[0].color = (*[c * .6 for c in rgb], 1); ra.color_ramp.elements[1].position = .7; ra.color_ramp.elements[1].color = (*rgb, 1); tc = T.nodes.new('ShaderNodeTexCoord'); T.links.new(tc.outputs['Object'], no.inputs['Vector']); T.links.new(no.outputs['Fac'], ra.inputs['Fac']); T.links.new(ra.outputs['Color'], b.inputs['Base Color']); return m
    def slab(c, size, m):
        bpy.ops.mesh.primitive_cube_add(size=1, location=c); o = bpy.context.object; o.scale = size; bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); o.data.materials.append(m); o.modifiers.new('b', 'BEVEL').width = .025
    st = stone((.20, .17, .13)); wall = stone((.17, .15, .12))
    for i in range(-6, 7):
        for j in range(-3, 3): slab((i * .9 + (j % 2) * .45, j * .9, -.1), (.88, .88, .2), st)
    for i in range(-5, 6):
        for j in range(4): slab((i * 1.3 + (j % 2) * .65, 1.5, .2 + j * .42), (1.28, .4, .40), wall)
    xs = dict(olla=-1.45, vase=-.66, tripod=.10, face=.84)
    for name, x in xs.items():
        if view == 'front': show(name, models[name][0], mat, (x, 0 if name != 'tripod' else -.12, 0), dict(olla=.35, vase=.3, tripod=.2, face=0).get(name))
        elif view == 'turned': show(name, models[name][0], mat, (x, 0, 0), dict(olla=2.2, vase=1.9, tripod=2.5, face=.9)[name])
    # one broken: its shards lie on the floor, each on a side it could rest on
    R = np.random.default_rng(2); name = 'olla'; shards = models[name][1]; spots = []
    for i, s in enumerate(shards):
        V = np.array([v for p, _, _ in s for v in p]); c = V.mean(0); NN = unit(sum(n[0] for p, n, u in s[:max(2, len(s))] if n[0] @ p[0] > 0) + 1e-6)
        out = unit(np.array([c[0], c[1], (c[2] - .3) * .8])); up = np.array([0, 0, 1.]) if R.random() < .6 else np.array([0, 0, -1.])
        q = Vector(out).rotation_difference(Vector(up)).to_matrix(); Q = np.array(q); W = (V - c) @ Q.T
        for _ in range(200):
            p = np.array([R.uniform(1.40, 1.86), R.uniform(-.6, .35)])
            if all(np.linalg.norm(p - o) > .20 - _ * .0008 for o in spots): break
        spots.append(p); at = np.array([p[0], p[1], -W[:, 2].min()]); T = [([Q @ (v - c) + at for v in pp], [Q @ n for n in nn], uu) for pp, nn, uu in s]; show(f's{i}', T, mat, (0, 0, 0))
    cam = bpy.data.cameras.new('c'); cam.lens = 49; o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o; o.location = (.15, -5.2, 2.3); o.rotation_euler = (Vector((.15, 0, .34)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    su = bpy.data.lights.new('sun', 'SUN'); su.energy = 3.4; su.color = (1, .91, .76); su.angle = .12; so = bpy.data.objects.new('sun', su); sc.collection.objects.link(so); so.rotation_euler = (math.radians(45), math.radians(-35), 0)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (.35, .45, .6, 1); bg.inputs['Strength'].default_value = .55
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
if '--render' in ARG:
    i = ARG.index('--render'); opt = lambda n, d: ARG[ARG.index(n) + 1] if n in ARG else d
    render(os.path.abspath(ARG[i + 1]), int(opt('--width', 1600)), int(opt('--width', 1600)) * 9 // 20, int(opt('--samples', 48)), opt('--view', 'front'))
