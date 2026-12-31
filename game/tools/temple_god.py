"""The rain god, built stone by stone in metres (20 m tall, z up, front at -y).  blender -b -P temple_god.py -- out_folder
Every stone is a chipped convex block, so edges are truly sharp and the mouth and doorway are truly hollow."""
import bpy, bmesh, sys, math, random
from mathutils import Vector as V, Matrix
OUT = sys.argv[sys.argv.index('--') + 1]; bpy.ops.wm.read_factory_settings(use_empty=True); R = random.Random(7); SETS = {'stone': bmesh.new(), 'core': bmesh.new(), 'bronze': bmesh.new(), 'glass': bmesh.new()}

for b_ in SETS.values(): b_.loops.layers.float_color.new('meta'); b_.loops.layers.uv.new('uv')
def dress(bm, edge=()):
    c = bm.loops.layers.float_color.new('meta'); u = bm.loops.layers.uv.new('uv'); t = R.random(); o = (R.random(), R.random()); e = set(edge); q = R.randrange(4)
    for f in bm.faces:
        n = f.normal; a = max(range(3), key=lambda k: abs(n[k])); i, j = ((1, 2), (0, 2), (0, 1))[a]
        for l in f.loops: p = l.vert.co; w = (p[i] / 4.5 + o[0], p[j] / 4.5 + o[1]); l[u].uv = (w[1], w[0]) if q % 2 and a == 2 else w; l[c] = (t, 1. if f in e else 0., q / 4, 1)
def put(bm, to): me = bpy.data.meshes.new('t'); bm.to_mesh(me); SETS[to].from_mesh(me); bpy.data.meshes.remove(me); bm.free()
def stone(c, bevel=.09, jitter=.05, chips=2, to='stone'):
    """c: eight corners, bottom ring then top ring."""
    c = [V(p) for p in c]; mid = sum(c, V()) / 8; size = min((c[0] - c[1]).length, (c[1] - c[2]).length, (c[0] - c[4]).length); j = min(jitter, size * .08); b = min(bevel, size * .2)
    bm = bmesh.new(); v = [bm.verts.new(p + V((R.uniform(-j, j), R.uniform(-j, j), R.uniform(-j, j)))) for p in c]
    for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)): bm.faces.new([v[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); 
    tag = bm.faces.layers.int.new('e'); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); edge = bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, segments=1, affect='EDGES', profile=.5)['faces']
    for f in edge: f[tag] = 1
    for _ in range(chips if size > .5 else 0):
        if R.random() < .35: continue
        k = R.randrange(8); p = c[k]; n = (p - mid); near = sorted((q - p for q in c if q is not p), key=lambda q: q.length)[:3]; e = R.choice(near) if R.random() < .5 else V(); n = (n.normalized() + V((R.uniform(-.5, .5), R.uniform(-.5, .5), R.uniform(-.5, .5)))).normalized(); d = size * R.uniform(.07, .16)
        r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=p + e * R.uniform(.0, .3) - n * d, plane_no=n, clear_outer=True); ed = [g for g in r['geom_cut'] if isinstance(g, bmesh.types.BMEdge)]
        if len(ed) > 2:
            for f in bmesh.ops.holes_fill(bm, edges=ed)['faces']: f[tag] = 1
    bm.normal_update(); dress(bm, [f for f in bm.faces if f[tag]]); bm.faces.layers.int.remove(tag); put(bm, to)
def box(x0, x1, y0, y1, z0, z1, taper=0, **k):
    t = taper; stone([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0 + t, y0 + t, z1), (x1 - t, y0 + t, z1), (x1 - t, y1 - t, z1), (x0 + t, y1 - t, z1)], **k)
def core(x0, x1, y0, y1, z0, z1, d=.38): d = min(d, (x1 - x0) * .3, (y1 - y0) * .3); box(x0 + d, x1 - d, y0 + d, y1 - d, z0, z1, bevel=.02, jitter=0, chips=0, to='core')   # only a backing deep in the joints; becomes part of the stone below
def wall(a, b, z0, z1, rows, depth, out, wide=1.7, hole=None, push=.10, **k):
    """A course of bricks from a to b (x, y); out: unit direction it faces. hole(u, z) says where nothing may stand."""
    a, b, o = V((*a, 0)), V((*b, 0)), V((*out, 0)); L = (b - a).length; d = (b - a) / L; hs = [R.uniform(.85, 1.15) for _ in range(rows)]; s = (z1 - z0) / sum(hs); z = z0
    for i, h in enumerate(hs):
        h *= s; u = 0; first = R.uniform(.45, 1) if i % 2 else 1; cuts = [0]
        while u < L - 1e-3:
            w = wide * R.uniform(.75, 1.3) * (first if u == 0 else 1); w = L - u if L - u - w < wide * .5 else w; u += w; cuts.append(u)
        for u0, u1 in zip(cuts, cuts[1:]):
            for q0, q1 in (hole(u0, u1, z, z + h) if hole else [(u0, u1)]):
                if q1 - q0 < .18: continue
                p = R.uniform(0, push); g = .035; A, B = a + d * (q0 + g), a + d * (q1 - g); f, bk = o * p, -o * depth
                stone([A + f + V((0, 0, z + g)), B + f + V((0, 0, z + g)), B + bk + V((0, 0, z + g)), A + bk + V((0, 0, z + g)), A + f + V((0, 0, z + h - g)), B + f + V((0, 0, z + h - g)), B + bk + V((0, 0, z + h - g)), A + bk + V((0, 0, z + h - g))], **k)
        z += h
def skip(x0, x1, za, zb):
    """Leaves out x0..x1 (along the wall) between two heights."""
    def h(u0, u1, z0, z1):
        if z1 <= za + .15 or z0 >= zb - .15: return [(u0, u1)]
        return [q for q in ((u0, min(u1, x0)), (max(u0, x1), u1)) if q[1] > q[0]]
    return h
def spiral(o, ux, uz, n, size, turns=2.5, high=.13, wide=None, flip=1, frame=True):
    """A raised square spiral on a plate. o: centre; ux, uz: directions in the plate; n: outward."""
    o, ux, uz, n = V(o), V(ux) * flip, V(uz), V(n); step = size / (turns * 2 + 1); w = (wide or step * .56) / 2; p = [V((0, 0))]; d = [(1, 0), (0, 1), (-1, 0), (0, -1)]; l = step; k = 0; lim = size / 2 - w
    while True:
        q = p[-1] + V(d[k % 4]) * l; q = V((max(-lim, min(lim, q.x)), max(-lim, min(lim, q.y)))); p.append(q); k += 1
        if k % 2 == 0: l += step
        if l > size + step: break
    for a, b in zip(p, p[1:]):
        if (b - a).length < 1e-3: continue
        t = (b - a).normalized(); s = V((-t.y, t.x)) * w; a2, b2 = a - t * w * .98, b + t * w * .98; pt = lambda r, h: o + ux * r.x + uz * r.y + n * h
        stone([pt(a2 - s, -.12), pt(b2 - s, -.12), pt(b2 + s, -.12), pt(a2 + s, -.12), pt(a2 - s * .8, high), pt(b2 - s * .8, high), pt(b2 + s * .8, high), pt(a2 + s * .8, high)], bevel=.03, jitter=.012, chips=0)
def ring(path, inner, outer, y0, y1, n0=0, **k):
    """Wedge stones along a closed or open outline: path(t) -> (point, outward) for stone borders t."""
    for a, b in zip(path, path[1:]):
        (p, m), (q, o) = a, b; P = lambda r, m, d, y: (r[0] + m[0] * d, y, r[1] + m[1] * d); y = y0 - R.uniform(0, .07)
        stone([P(p, m, inner, y), P(q, o, inner, y), P(q, o, inner, y1), P(p, m, inner, y1), P(p, m, outer, y), P(q, o, outer, y), P(q, o, outer, y1), P(p, m, outer, y1)], **k)
def lathe(prof, n, o, to):
    bm = bmesh.new(); k = len(prof); v = [bm.verts.new((o[0] + r * math.cos(2 * math.pi * i / n), o[1] - d, o[2] + r * math.sin(2 * math.pi * i / n))) for i in range(n) for r, d in prof]
    for i in range(n):
        for j in range(k): bm.faces.new((v[i * k + j], v[((i + 1) % n) * k + j], v[((i + 1) % n) * k + (j + 1) % k], v[i * k + (j + 1) % k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update(); dress(bm); put(bm, to)

# ---- head: walls round a hollow, so the mouth is a real cave
HF, HB, HW = -3.3, 2.9, 3.25; MZ, MW, MH = 13.12, 1.9, .5
mouth = skip(HW - MW - .45, HW + MW + .45, MZ - MH - .4, MZ + MH + .4)
wall((-HW, HF), (HW, HF), 11.15, 16.75, 6, .9, (0, -1), hole=mouth)
for s in (-1, 1): wall((s * HW, HF + .05), (s * HW, HB), 11.15, 16.75, 5, .9, (s, 0), wide=2.0)
wall((HW, HB), (-HW, HB), 11.15, 16.75, 5, .9, (0, 1), wide=2.0)
core(-HW + .2, HW - .2, HF + .2, HB - .2, 14.35, 16.7); core(-HW + .2, HW - .2, HF + .25, HB - .2, 11.2, 12.2); core(-HW + .2, HW - .2, 1.2, HB - .2, 12, 14.5)
for s in (-1, 1): core(*sorted((s * (HW - .2), s * (MW + .25))), HF + .25, 1.4, 12, 14.5)
for s in (-1, 1): wall(*((s * (MW + .1), y) for y in ((1.0, HF + .3) if s > 0 else (HF + .3, 1.0))), MZ - MH - .45, MZ + MH + .45, 2, .7, (-s, 0), wide=1.5, push=.05)
wall((-MW - .15, .9), (MW + .15, .9), MZ - MH - .45, MZ + MH + .45, 2, .7, (0, -1), wide=1.4, push=.08)
for z in (MZ - MH - .95, MZ + MH + .1):
    for i in range(3):
        for j in range(3): x = -MW - .1 + i * (2 * MW + .2) / 3; y = HF + .35 + j * 1.3; box(x + .03, x + (2 * MW + .2) / 3 - .03, y + .03, y + 1.27, z, z + .85, bevel=.08, chips=1)
def lips(n=14):
    out = []; a, b, r = MW, MH, .42; per = [(a - r, b, 0, 1), (a, b - r, 1, 0)]
    pts = [((-a + r, b), (0, 1)), ((a * .12, b), (0, 1)), ((a - r, b), (0, 1)), ((a - r * .29, b - r * .29), (.707, .707)), ((a, b - r), (1, 0)), ((a, -b + r), (1, 0)), ((a - r * .29, -b + r * .29), (.707, -.707)), ((a - r, -b), (0, -1)), ((-a * .16, -b), (0, -1)), ((-a + r, -b), (0, -1)), ((-a + r * .29, -b + r * .29), (-.707, -.707)), ((-a, -b + r), (-1, 0)), ((-a, b - r), (-1, 0)), ((-a + r * .29, b - r * .29), (-.707, .707))]
    pts = [((p[0], p[1] + MZ), n) for p, n in pts]; return pts + pts[:1]
ring(lips(), 0, .82, HF - .72, HF + .5, bevel=.2, jitter=.025, chips=1)      # the rounded mouth: the owner's choice, keep it
# nose, brow
stone([(-.46, HF - .1, 14.55), (.46, HF - .1, 14.55), (.4, HF + .3, 14.55), (-.4, HF + .3, 14.55), (-.3, HF - .12, 16.1), (.3, HF - .12, 16.1), (.3, HF + .3, 16.1), (-.3, HF + .3, 16.1)], bevel=.1)
stone([(-.62, HF - 1.45, 14.55), (.62, HF - 1.45, 14.55), (.66, HF + .2, 14.4), (-.66, HF + .2, 14.4), (-.3, HF - .78, 16.0), (.3, HF - .78, 16.0), (.36, HF + .2, 16.0), (-.36, HF + .2, 16.0)], bevel=.17, jitter=.03, chips=1)
for s in (-1, 1): box(*sorted((s * .5, s * 1.08)), HF - .98, HF + .2, 14.4, 15.05, .08, bevel=.17, chips=0)
# goggles, strap, eyes
for s in (-1, 1):
    o = (s * 1.62, HF, 15.72); lathe([(.60, -.1), (.60, .42), (.68, .60), (.86, .60), (.88, .46), (1.0, .44), (1.10, .30), (1.12, -.1)], 24, o, 'bronze')
    lathe([(1.02, .0), (1.02, .22), (1.2, .2), (1.24, .0)], 24, o, 'bronze'); bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=.60, matrix=Matrix.Translation((o[0], HF - .02, o[2]))); bm.normal_update(); dress(bm); put(bm, 'glass')
    box(*sorted((s * 2.6, s * 3.42)), HF - .16, HF + .2, 15.5, 15.94, bevel=.05, chips=0, to='bronze'); box(*sorted((s * 3.2, s * 3.42)), HF - .16, HB + .2, 15.5, 15.94, bevel=.05, chips=0, to='bronze')
box(-.55, .55, HF - .3, HF + .1, 15.52, 15.92, bevel=.06, chips=0, to='bronze'); box(-3.42, 3.42, HB, HB + .2, 15.5, 15.94, bevel=.05, chips=0, to='bronze')
# ears and ear discs
for s in (-1, 1):
    X = lambda a, b: sorted((s * a, s * b)); y0, y1 = -1.5, .3
    box(*X(3.2, 4.65), y0, y1, 15.55, 16.0 + .25, bevel=.12); box(*X(4.25, 4.65), y0, y1, 14.35, 15.6, bevel=.12); box(*X(3.2, 4.3), y0 + .45, y1, 14.4, 15.6, bevel=.1); box(*X(3.45, 3.85), y0 + .1, y1 - .2, 14.75, 15.35, bevel=.12, chips=0); box(*X(3.2, 4.65), y0, y1, 14.2, 14.55, bevel=.1)
    box(*X(3.2, 4.6), y0 - .12, y1 - .1, 12.75, 14.15, bevel=.12); spiral((s * 3.9, y0 - .12, 13.45), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1.12, 1.5, .12, flip=s)
# headdress
box(-3.62, 3.62, HF - .28, HB + .3, 16.65, 17.0, bevel=.1, chips=4); core(-3.2, 3.2, HF + .1, HB - .1, 16.9, 18.4)
for a, b, o in (((3.5, HF + .75), (3.5, HB + .2), (1, 0)), ((3.5, HB + .2), (-3.5, HB + .2), (0, 1)), ((-3.5, HB + .2), (-3.5, HF + .75), (-1, 0))): wall(a, b, 17.0, 18.35, 1, .8, o, wide=1.75, push=.04)
for x, f in ((-2.75, -1), (-1.62, -1), (1.62, 1), (2.75, 1)): a, b = sorted((x - f * .62 if abs(x) < 2 else x - f * .545, x + f * .52 if abs(x) < 2 else x + f * .78)); box(a, b, HF - .22, HF + .72, 17.0, 18.36, bevel=.1, jitter=.02, chips=1); spiral((x, HF - .2, 17.68), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1.06, 1.5, .15, flip=f)
box(-.92, .92, HF - .62, HF + .2, 16.8, 18.6, bevel=.12); spiral((0, HF - .62, 17.7), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1.45, 2, .13)
for w, z0, z1 in ((2.75, 18.3, 18.95), (2.2, 18.9, 19.5), (1.65, 19.45, 20.0)):
    c = (HF + HB) / 2 - .1; core(-w + .3, w - .3, c - w + .3, c + w - .3, z0, z1 - .05)
    for a, b, o in (((-w, c - w), (w, c - w), (0, -1)), ((w, c - w + .05), (w, c + w), (1, 0)), ((w, c + w), (-w, c + w), (0, 1)), ((-w, c + w), (-w, c - w + .05), (-1, 0))): wall(a, b, z0, z1, 1, w * .75, o, wide=1.7, push=.05)

# ---- chest with collar and plate
def round_hole(c, u0, u1, z0, z1, m=.55):
    zm = max((z0 + z1) / 2 - DZ, 0); lo = max(z0 - DZ, 0); h = math.sqrt(max((DW + m) ** 2 - zm ** 2, (DW + .06) ** 2 - lo ** 2, 0)); return [q for q in ((u0, min(u1, c - h)), (max(u0, c + h), u1)) if q[1] > q[0]] if h > .2 else [(u0, u1)]
CF, CB, CW = -2.7, 3.3, 4.55; DF, DW, DZ = -3.5, 1.6, 3.25
wall((-CW, CF), (CW, CF), 5.7, 11.9, 5, 1.0, (0, -1), wide=2.1, push=.08); wall((CW, CB), (-CW, CB), 0, 11.9, 9, 1.0, (0, 1), wide=2.4, hole=lambda u0, u1, z0, z1: round_hole(CW, u0, u1, z0, z1, .3))
for s in (-1, 1): wall((s * CW, CF + .1), (s * CW, CB), 5.0, 11.9, 5, 1.0, (s, 0), wide=2.2)
core(-CW + .2, CW - .2, CF + .25, CB - .25, 5.6, 11.8); box(-3.9, 3.9, CF - .3, CB - .2, 11.6, 12.1, bevel=.14, chips=4)
c = [(-3.35, 11.95), (-3.3, 10.7), (-2.95, 9.55), (-2.2, 8.75), (-1.2, 8.35)]
for s in (-1, 1):
    pts = []
    for i, p in enumerate(c): a = V(c[max(i - 1, 0)]); b = V(c[min(i + 1, len(c) - 1)]); t = (b - a).normalized(); pts.append(((s * p[0], p[1]), (s * t.y, -t.x)))
    ring(pts, -.36, .36, CF - .42, CF + .3, bevel=.13, chips=1)
box(-1.42, 1.42, CF - .62, CF + .3, 7.65, 10.4, bevel=.15, chips=3); spiral((0, CF - .62, 9.02), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2.25, 2.5, .17)

# ---- doorway: a tunnel right through, framed by two rings of wedge stones
for s in (-1, 1): core(*sorted((s * (DW + .25), s * (CW - .2))), DF + .3, CB - .25, 0, 5.7); wall((s * DW, CB - .2), (s * DW, DF + .5), 0, DZ + .1, 3, .8, (-s, 0), wide=2.0, push=.05)
core(-CW + .3, CW - .3, DF + .4, CB - .25, DZ + DW + .3, 5.75)
for i in range(4):   # vault stones inside
    y0 = DF + .5 + i * (CB - .3 - DF - .5) / 4; ring([((0, DZ), (math.cos(t), math.sin(t))) for t in [math.pi * k / 6 for k in range(7)]], DW, DW + .7, y0, y0 + (CB - .3 - DF - .5) / 4 - .05, bevel=.07, chips=0)
wall((-3.3, DF + .25), (3.3, DF + .25), 0, 6.0, 6, .8, (0, -1), wide=1.6, hole=lambda u0, u1, z0, z1: round_hole(3.3, u0, u1, z0, z1))
arch = [((s * DW, z), (s, 0)) for s, z in ((-1, 1.05), (-1, 2.1), (-1, DZ))][0:3]; full = [((-DW, 1.05), (-1, 0)), ((-DW, 2.15), (-1, 0))] + [((DW * -math.cos(t), DZ + DW * math.sin(t)), (-math.cos(t), math.sin(t))) for t in [math.pi * k / 9 for k in range(10)]] + [((DW, 2.15), (1, 0)), ((DW, 1.05), (1, 0))]
ring(full, 0, .62, DF - .42, DF + .8, bevel=.1, chips=1); ring([((p[0] + n[0] * .6, p[1] + n[1] * .6), n) for p, n in full], 0, .5, DF - .12, DF + .7, bevel=.09, chips=1)
for s in (-1, 1): box(*sorted((s * (DW - .08), s * (DW + 1.3))), DF - .62, DF + .8, 0, 1.08, bevel=.11); spiral((s * (DW + .61), DF - .62, .54), (1, 0, 0), (0, 0, 1), (0, -1, 0), .82, 1.5, .1, flip=s); box(*sorted((s * (DW - .05), s * (DW + 1.2))), CB - .3, CB + .3, 0, 1.08, bevel=.11)
ring(full, 0, .7, CB - .2, CB + .28, bevel=.1, chips=1)

# ---- shoulders, arms, hands, legs, feet
for s in (-1, 1):
    X = lambda a, b: sorted((s * a, s * b))
    box(*X(4.35, 7.95), -2.35, 2.35, 9.1, 12.35, .12, bevel=.24, jitter=.06, chips=2); spiral((s * 6.15, -2.3, 10.7), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2.35, 2.5, .17, flip=s); spiral((s * 7.9, 0, 10.7), (0, 1, 0), (0, 0, 1), (s, 0, 0), 2.35, 2.5, .17, flip=-s); spiral((s * 6.15, 2.3, 10.7), (1, 0, 0), (0, 0, 1), (0, 1, 0), 2.35, 2.5, .17, flip=-s)
    core(*X(4.5, 7.3), -1.6, 1.7, 5.4, 9.3)
    for z0, z1, w in ((8.2, 9.15, 0), (7.2, 8.22, .12)):
        for y0, y1 in ((-1.95, .1), (.12, 2.05)): box(*X(4.5, 7.55 + w), y0, y1, z0, z1, bevel=.14, chips=3)
    for y0, y1, z1, w in ((.9, 2.7, 7.25, 7.75), (-.95, .92, 7.3, 7.85), (-2.6, -.93, 7.15, 7.7), (-3.5, -2.58, 6.95, 7.55)): box(*X(4.35, w), y0, y1, 5.05, z1, .08, bevel=.2, jitter=.09, chips=4)
    for k in range(2): box(*X(4.2 - k * .04, 7.62), -3.95 - k * .42, -3.52 - k * .42, 5.0, 7.0 - k * .08, .05, bevel=.1, chips=2)
    # hand: back, four fingers bent over the knee, thumb
    box(*X(3.95, 7.35), -5.6, -4.3, 5.1, 6.75, .1, bevel=.2, jitter=.08, chips=3)
    for i in range(4):
        x = 4.0 + i * .84; box(*X(x, x + .83), -6.75, -5.45, 5.35, 6.66 - abs(i - 1.3) * .08, .03, bevel=.13, jitter=.03, chips=1); box(*X(x + .01, x + .82), -7.15 + abs(i - 1.3) * .06, -6.1, 4.25 + abs(i - 1.3) * .14, 5.95 - abs(i - 1.3) * .08, .03, bevel=.14, jitter=.03, chips=1)
    stone([(s * a, y, z) for a, y, z in ((3.95, -5.2, 5.2), (3.95, -4.4, 5.2), (3.15, -4.9, 5.05), (3.15, -5.8, 5.05), (3.95, -5.2, 6.2), (3.95, -4.4, 6.2), (3.25, -4.95, 5.95), (3.25, -5.7, 5.95))], bevel=.15, chips=1); stone([(s * a, y, z) for a, y, z in ((3.6, -5.6, 4.6), (3.65, -5.05, 4.6), (3.0, -5.15, 4.5), (2.95, -5.85, 4.5), (3.7, -5.5, 5.6), (3.7, -4.95, 5.6), (3.1, -5.0, 5.6), (3.05, -5.8, 5.6))], bevel=.14, chips=1)
    # thigh and shin of stacked stones, foot with four toes
    core(*X(3.6, 7.2), -5.6, 3.0, 1.6, 4.9)
    for z0, z1 in ((0, 1.65), (1.65, 3.3), (3.3, 5.05)): wall((s * 7.4, -2.9), (s * 7.4, 3.1), z0, z1, 1, 1.1, (s, 0), wide=2.2, push=.12)
    wall((s * 3.55, -5.7), (s * 3.55, -3.0), 0, 5.1, 3, .9, (-s, 0), wide=1.5, push=.06)
    wall((s * 7.35, 3.1), (s * 4.5, 3.1), 0, 5.0, 3, 1, (0, 1), wide=1.6)
    for z0, z1 in ((2.0, 3.5), (3.5, 5.1)): e = 5.3 + R.uniform(-.35, .35); box(*X(3.45, e - .03), -6.05, -3.6, z0 + .03, z1 - .03, bevel=.17, jitter=.08, chips=3); box(*X(e + .03, 7.4), -6.05, -3.6, z0 + .03, z1 - .03, bevel=.17, jitter=.08, chips=3); wall((s * 7.35, -5.9), (s * 7.35, -2.9), z0, z1, 1, 1, (s, 0), wide=1.7)
    box(*X(3.15, 7.75), -6.6, -2.9, 1.05, 2.05, .1, bevel=.17, jitter=.08, chips=4); box(*X(3.1, 7.8), -6.3, -2.8, 0, 1.1, bevel=.15, chips=3)
    for i in range(4): x = 3.1 + i * 1.19; box(*X(x, x + 1.13), -8.0 + abs(i - 1.2) * .16, -6.2, 0, 1.2 - i * .06, .07, bevel=.2, chips=2)

from mathutils.bvhtree import BVHTree
from mathutils import noise
for f_ in SETS['core'].faces:
    for l_ in f_.loops: m_ = l_[SETS['core'].loops.layers.float_color['meta']]; l_[SETS['core'].loops.layers.float_color['meta']] = (m_[0], 0, m_[2], .5)      # .5: backing, never trimmed away
if 'debug' not in sys.argv: put(SETS.pop('core'), 'stone')      # the filler IS stone: same material, colours and texture
allb = bmesh.new()
for bm in SETS.values(): bmesh.ops.triangulate(bm, faces=bm.faces); put_ = bpy.data.meshes.new('a'); bm.to_mesh(put_); allb.from_mesh(put_)
tree = BVHTree.FromBMesh(allb); up = [V((math.cos(2.4 * i) * math.sqrt(1 - ((i + .5) / 48) ** 2), math.sin(2.4 * i) * math.sqrt(1 - ((i + .5) / 48) ** 2), (i + .5) / 48)) for i in range(48)]
def sees(p, n):
    m = n.to_track_quat('Z', 'Y').to_matrix(); return any(tree.ray_cast(p + n * .02, m @ d, 60)[0] is None for d in up)
def open_(p, n):
    m = n.to_track_quat('Z', 'Y').to_matrix(); s = 0
    for d in up:
        h = tree.ray_cast(p + n * .02, m @ d, 60)
        s += 1 if h[0] is None else min(h[3] / 5, 1) ** .7 * .999 if h[3] < 5 else .999
    return s / 48, any(tree.ray_cast(p + n * .02, m @ d, 60)[0] is None for d in up)
cols = {'stone': (.66, .555, .43), 'core': (.66, .555, .43), 'bronze': (.62, .36, .15), 'glass': (.42, .66, .62)}; tot = 0; lin = lambda c: tuple(max(0, x) ** 2.2 for x in c); mats = {}
import os; TEX = OUT + '/stone-color.png'; NRM = OUT + '/stone-normal.png'
for k, bm in SETS.items():
    n0 = len(bm.faces); bm.normal_update(); me_ = bm.loops.layers.float_color['meta']; gone = []; ao = {}
    if True:
        for f in bm.faces:
            if f.loops[0][me_][3] < .75: continue
            c = f.calc_center_median(); va, vb, vc = (v.co for v in f.verts); nb = max(2, min(26, math.ceil(max((va - vb).length, (vb - vc).length, (vc - va).length) / .13))); pts = [c] + [c.lerp(v.co, .8) for v in f.verts] + [va + (vb - va) * ((i_ + .33) / nb) + (vc - va) * ((j_ + .33) / nb) for i_ in range(nb) for j_ in range(nb - i_)]
            if not any(sees(p, f.normal) for p in pts): gone.append(f)
        bmesh.ops.delete(bm, geom=gone, context='FACES')
    col = bm.loops.layers.color.new('Color')
    for f in bm.faces:
        n = f.normal; c = f.calc_center_median()
        for l in f.loops:
            p = l.vert.co; a = open_(p.lerp(c, .12), n)[0]; t, e, q, _ = l[me_]; b = V(cols[k])
            if k in ('stone', 'core'):
                b = b * (.84 + .26 * t); b = b.lerp(V((.68, .54, .40)), .35 * q); b = b * (1.28 if e and n.z > -.3 else 1)
                g = noise.noise(p * .33) + .5 * noise.noise(p * .9) + .35 * n.z + (.12 if p.z < 6 else 0) - (.1 if p.z > 12 and p.z < 16.6 else 0); moss = max(0, min(1, (g - .32) * 4)) * (n.z > .25); b = b.lerp(V((.36, .47, .16)) * (.85 + .3 * t), moss * .85)
                wet = max(0, min(1, (1.6 - p.z + noise.noise(p * .8)) / 1.6)); b = b.lerp(V((.36, .27, .18)), wet * .5); b = b.lerp(V((.47, .35, .23)), .5 * max(0, 1 - abs(p.x + .3 * noise.noise(V((0, 0, p.z)))) / 1.5) * (p.z < 12.7 and p.y < -2 and 5.5 < p.z))   # where the water has run
            elif k == 'bronze': b = b * (.8 + .3 * t); b = b.lerp(V((.28, .50, .42)), max(0, min(1, (noise.noise(p * 1.7) + .4 * n.z - .15) * 2.2)) * .7)
            a = .26 + .74 * min(1, a * 1.3); sh = V((1.0, .84, .66)).lerp(V((1, 1, 1)), a); l[col] = (*[min(1, b[i] * a * sh[i]) for i in range(3)], 1)
    bm.loops.layers.float_color.remove(me_); me = bpy.data.meshes.new(k); bm.to_mesh(me); o = bpy.data.objects.new('god-' + k, me); bpy.context.scene.collection.objects.link(o); m = bpy.data.materials.new(k); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .3 if k == 'glass' else .5 if k == 'bronze' else .9
    ca = nt.nodes.new('ShaderNodeVertexColor'); ca.layer_name = 'Color'
    if k in ('stone', 'core') and os.path.exists(TEX):
        tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = bpy.data.images.load(TEX); mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1; nt.links.new(tx.outputs[0], mx.inputs[6]); nt.links.new(ca.outputs[0], mx.inputs[7]); nt.links.new(mx.outputs[2], b.inputs['Base Color'])
        nx = nt.nodes.new('ShaderNodeTexImage'); nx.image = bpy.data.images.load(NRM); nx.image.colorspace_settings.name = 'Non-Color'; nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(nx.outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], b.inputs['Normal'])
    else: nt.links.new(ca.outputs[0], b.inputs['Base Color'])
    me.color_attributes.active_color_index = 0; me.color_attributes.render_color_index = 0; me.materials.append(m); print(k, n0, '->', len(me.polygons), 'triangles'); tot += len(me.polygons); bpy.context.view_layer.objects.active = o; o.select_set(True)
    if k in ('bronze', 'glass'): bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    o.select_set(False)
print('TOTAL', tot); bpy.ops.wm.save_as_mainfile(filepath=OUT + '/god.blend'); bpy.ops.export_scene.gltf(filepath=OUT + '/god.glb', export_format='GLB', export_vertex_color='ACTIVE', export_image_format='JPEG', export_image_quality=88); print('FILE', os.path.getsize(OUT + '/god.glb'))
# a look at it
sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'VERTEX'; sh.show_cavity = True; sh.cavity_type = 'BOTH'; sh.show_shadows = False; sc.display.light_direction = (.45, .5, .7); sc.view_settings.view_transform = 'Standard'
sc.world = bpy.data.worlds.new('w'); sh.background_type = 'VIEWPORT'; sh.background_color = (.03, .06, .07); sc.render.resolution_x = 900; sc.render.resolution_y = 1000; cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 60
for n, p in (('front', (0, -42, 9)), ('three', (-26, -33, 14)), ('back', (24, 34, 13))): cam.location = p; cam.rotation_euler = (V((0, -1, 9.7)) - V(p)).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = f'{OUT}/look-{n}.png'; bpy.ops.render.render(write_still=True)
