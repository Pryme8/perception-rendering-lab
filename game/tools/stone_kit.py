"""Stone kit: chipped convex blocks in metres (z up, front at -y), shared by the temple pieces. Same rules as temple_god.py.
begin(seed) starts a piece; box, slab, band, wall, spiral, ring, lathe add to it; finish(folder) trims what can never be seen and saves god.blend."""
import bpy, bmesh, math, random, os
from mathutils import Vector as V, Matrix, noise
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon
R = random.Random(7); SETS = {}; TF = [Matrix()]; SOLID = []; KIND = ['stone']      # SOLID: every part as convex point sets, for one_skin.py
def begin(seed):
    bpy.ops.wm.read_factory_settings(use_empty=True); R.seed(seed); SETS.clear(); SOLID.clear(); KIND[0] = 'stone'; TF[0] = Matrix()
    for k in ('stone', 'core', 'bronze', 'wood'): b = SETS[k] = bmesh.new(); b.loops.layers.float_color.new('meta'); b.loops.layers.uv.new('uv')
def turn(deg=0, at=(0, 0, 0), tilt=0): TF[0] = Matrix.Translation(V(at)) @ Matrix.Rotation(math.radians(deg), 4, 'Z') @ Matrix.Rotation(math.radians(tilt), 4, 'X')
def dress(bm, edge=()):
    c = bm.loops.layers.float_color.new('meta'); u = bm.loops.layers.uv.new('uv'); t = R.random(); o = (R.random(), R.random()); e = set(edge); q = R.randrange(4)
    for f in bm.faces:
        n = f.normal; a = max(range(3), key=lambda k: abs(n[k])); i, j = ((1, 2), (0, 2), (0, 1))[a]
        for l in f.loops: p = l.vert.co; w = (p[i] / 4.5 + o[0], p[j] / 4.5 + o[1]); l[u].uv = (w[1], w[0]) if q % 2 and a == 2 else w; l[c] = (t, 1. if f in e else 0., q / 4, 1)
def put(bm, to): me = bpy.data.meshes.new('t'); bm.to_mesh(me); SETS[to].from_mesh(me); bpy.data.meshes.remove(me); bm.free()
def stone(c, bevel=.09, jitter=.05, chips=2, to='stone'):
    """c: eight corners, bottom ring then top ring."""
    c = [TF[0] @ V(p) for p in c]; mid = sum(c, V()) / 8; size = min((c[0] - c[1]).length, (c[1] - c[2]).length, (c[0] - c[4]).length); j = min(jitter, size * .08); b = min(bevel, size * .2)
    bm = bmesh.new(); v = [bm.verts.new(p + V((R.uniform(-j, j), R.uniform(-j, j), R.uniform(-j, j)))) for p in c]
    for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)): bm.faces.new([v[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); 
    tag = bm.faces.layers.int.new('e'); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); edge = bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, segments=1, affect='EDGES', profile=.5)['faces']
    for f in edge: f[tag] = 1
    for _ in range(chips if size > .5 else 0):
        if R.random() < .35: continue
        k = R.randrange(8); p = c[k]; n = (p - mid); near = sorted((q - p for q in c if q is not p), key=lambda q: q.length)[:3]; e = R.choice(near) if R.random() < .5 else V(); n = (n.normalized() + V((R.uniform(-.5, .5), R.uniform(-.5, .5), R.uniform(-.5, .5)))).normalized(); d = min(size * R.uniform(.07, .16), R.uniform(.07, .15))
        r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=p + e.normalized() * min(e.length * .3, .35) * R.random() - n * d, plane_no=n, clear_outer=True); ed = [g for g in r['geom_cut'] if isinstance(g, bmesh.types.BMEdge)]
        if len(ed) > 2:
            for f in bmesh.ops.holes_fill(bm, edges=ed)['faces']: f[tag] = 1
    bm.normal_update(); SOLID.append((KIND[0] if to != 'core' else 'core', [v.co[:] for v in bm.verts])); dress(bm, [f for f in bm.faces if f[tag]]); bm.faces.layers.int.remove(tag); put(bm, to)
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
    KIND[0] = 'carve'; o, ux, uz, n = V(o), V(ux) * flip, V(uz), V(n); step = size / (turns * 2 + 1); w = (wide or step * .56) / 2; p = [V((0, 0))]; d = [(1, 0), (0, 1), (-1, 0), (0, -1)]; l = step; k = 0; lim = size / 2 - w
    while True:
        q = p[-1] + V(d[k % 4]) * l; q = V((max(-lim, min(lim, q.x)), max(-lim, min(lim, q.y)))); p.append(q); k += 1
        if k % 2 == 0: l += step
        if l > size + step: break
    for a, b in zip(p, p[1:]):
        if (b - a).length < 1e-3: continue
        t = (b - a).normalized(); s = V((-t.y, t.x)) * w; a2, b2 = a - t * w * .98, b + t * w * .98; pt = lambda r, h: o + ux * r.x + uz * r.y + n * h
        stone([pt(a2 - s, -.12), pt(b2 - s, -.12), pt(b2 + s, -.12), pt(a2 + s, -.12), pt(a2 - s * .8, high), pt(b2 - s * .8, high), pt(b2 + s * .8, high), pt(a2 + s * .8, high)], bevel=.03, jitter=.012, chips=0)
    KIND[0] = 'stone'
def ring(path, inner, outer, y0, y1, n0=0, **k):
    """Wedge stones along a closed or open outline: path(t) -> (point, outward) for stone borders t."""
    for a, b in zip(path, path[1:]):
        (p, m), (q, o) = a, b; P = lambda r, m, d, y: (r[0] + m[0] * d, y, r[1] + m[1] * d); y = y0 - R.uniform(0, .07)
        stone([P(p, m, inner, y), P(q, o, inner, y), P(q, o, inner, y1), P(p, m, inner, y1), P(p, m, outer, y), P(q, o, outer, y), P(q, o, outer, y1), P(p, m, outer, y1)], **k)
def lathe(prof, n, o, to):
    for tri in tessellate_polygon([[V((r, d, 0)) for r, d in prof]]):      # convex slices of the turned shape
        for i in range(n): SOLID.append(('round', [(TF[0] @ V((o[0] + prof[q][0] * math.cos(a), o[1] - prof[q][1], o[2] + prof[q][0] * math.sin(a))))[:] for q in tri for a in (2 * math.pi * i / n, 2 * math.pi * (i + 1) / n)]))
    bm = bmesh.new(); k = len(prof); v = [bm.verts.new(TF[0] @ V((o[0] + r * math.cos(2 * math.pi * i / n), o[1] - d, o[2] + r * math.sin(2 * math.pi * i / n)))) for i in range(n) for r, d in prof]
    for i in range(n):
        for j in range(k): bm.faces.new((v[i * k + j], v[((i + 1) % n) * k + j], v[((i + 1) % n) * k + (j + 1) % k], v[i * k + (j + 1) % k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update(); dress(bm); put(bm, to)

def cuts(a, b, n):
    """n parts of a..b with uneven joints."""
    w = [R.uniform(.8, 1.2) for _ in range(n)]; t = sum(w); out = [a]
    for q in w: out.append(out[-1] + (b - a) * q / t)
    return list(zip(out, out[1:]))
def slab(x0, x1, y0, y1, z0, z1, nx=2, ny=2, bevel=.1, jitter=.03, chips=2, **k):
    for i, (a, b) in enumerate(cuts(x0, x1, nx)):
        for c, d in cuts(y0, y1, ny): box(a + .015, b - .015, c + .015, d - .015, z0, z1 - R.uniform(0, .02), bevel=bevel, jitter=jitter, chips=chips, **k)
def course(w, z0, z1, n=2, **k): slab(-w, w, -w, w, z0, z1, n, n, **k)
def band(w, z0, z1, n=2, sides=4, high=.07):
    """A square course with raised spirals round it."""
    box(-w, w, -w, w, z0, z1, bevel=.07, jitter=.015, chips=1); h = z1 - z0; s = min(h * .84, 2 * w / n * .86); old = TF[0]
    for q in range(sides):
        TF[0] = old @ Matrix.Rotation(q * math.pi / 2, 4, 'Z')
        for i in range(n): x = -w + (i + .5) * 2 * w / n; spiral((x, -w, (z0 + z1) / 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), s, 1.5, high, flip=1 if i % 2 else -1)
    TF[0] = old
def save_blocks(out, floor, keep_back):
    """Every part as it was built, before trimming: what one_skin.py fuses."""
    import numpy as np
    os.makedirs(out, exist_ok=True); np.savez(out + '/blocks.npz', v=np.array([p for _, q in SOLID for p in q], 'f4'), part=np.array([i for i, (_, q) in enumerate(SOLID) for _ in q], 'i4'), kind=np.array([k for k, _ in SOLID]), floor=floor, back=keep_back)
def finish(out, floor=True, keep_back=True):
    save_blocks(out, floor, keep_back)
    if os.environ.get('BLOCKS_ONLY'): return
    for f in SETS['core'].faces:
        for l in f.loops: y = SETS['core'].loops.layers.float_color['meta']; m = l[y]; l[y] = (m[0], 0, m[2], .5)
    put(SETS.pop('core'), 'stone'); allb = bmesh.new()
    for k in [k for k in SETS if not SETS[k].faces]: SETS.pop(k).free()
    for bm in SETS.values(): bmesh.ops.triangulate(bm, faces=bm.faces); t = bpy.data.meshes.new('a'); bm.to_mesh(t); allb.from_mesh(t)
    tree = BVHTree.FromBMesh(allb); g = [(i + .5) / 40 for i in range(40)]; up = [V((math.cos(2.4 * i) * math.sqrt(1 - z * z), math.sin(2.4 * i) * math.sqrt(1 - z * z), z)) for i, z in enumerate(g)]
    lo = min(v.co.z for v in allb.verts); hi_y = max(v.co.y for v in allb.verts); total = 0
    def rays(p, n): m = n.to_track_quat('Z', 'Y').to_matrix(); return ((tree.ray_cast(p + n * .015, m @ d, 60), (m @ d)) for d in up)
    def sees(p, n): return any(h[0] is None and (d.z > -.35 or not floor) and (keep_back or d.y < .3) for h, d in rays(p, n))
    def depth(p, n): return sum(1 if h[0] is None else min(h[3] / 3, 1) ** .7 for h, d in rays(p, n)) / 40
    for k, bm in SETS.items():
        n0 = len(bm.faces); bm.normal_update(); me_ = bm.loops.layers.float_color['meta']; gone = []
        for f in bm.faces:
            va, vb, vc = (v.co for v in f.verts); c = f.calc_center_median()
            if (floor and f.normal.z < -.8 and c.z < lo + .12) or (not keep_back and f.normal.y > .8 and c.y > hi_y - .12): gone.append(f); continue
            if f.loops[0][me_][3] < .75: continue
            nb = max(2, min(20, math.ceil(max((va - vb).length, (vb - vc).length, (vc - va).length) / .1))); pts = [c] + [c.lerp(v.co, .8) for v in f.verts] + [va + (vb - va) * ((i + .33) / nb) + (vc - va) * ((j + .33) / nb) for i in range(nb) for j in range(nb - i)]
            if not any(sees(p, f.normal) for p in pts): gone.append(f)
        bmesh.ops.delete(bm, geom=gone, context='FACES'); col = bm.loops.layers.color.new('Color')
        for f in bm.faces:
            c = f.calc_center_median()
            for l in f.loops: a = .26 + .74 * min(1, depth(l.vert.co.lerp(c, .12), f.normal) * 1.3); t = .84 + .26 * l[me_][0]; b = {'stone': (.66, .555, .43), 'bronze': (.62, .36, .15), 'wood': (.36, .25, .15)}[k]; l[col] = (*[min(1, b[i] * a * t * (1, .84 + .16 * a, .66 + .34 * a)[i]) for i in range(3)], 1)
        bm.loops.layers.float_color.remove(me_); me = bpy.data.meshes.new(k); bm.to_mesh(me); o = bpy.data.objects.new('part-' + k, me); bpy.context.scene.collection.objects.link(o); m = bpy.data.materials.new(k); me.materials.append(m); total += len(me.polygons)
        if k == 'bronze': bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40)); o.select_set(False)
    os.makedirs(out, exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=out + '/god.blend'); s = [max(v.co[i] for v in allb.verts) - min(v.co[i] for v in allb.verts) for i in range(3)]; print('PIECE', os.path.basename(out), total, 'triangles, size', [round(q, 1) for q in s])
