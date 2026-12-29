"""Turns a generated mesh and its four painted views into a low-polygon game model.

blender -b -P paint_asset.py -- mesh.ply views_prefix out.glb triangles height_m [texture_size]

views_prefix-{front,left,back,right}-a.png are square cut-outs with an alpha channel, all at one scale.
"""
import bpy, sys, os, math, numpy as np
from mathutils.kdtree import KDTree
A = sys.argv[sys.argv.index('--') + 1:]
SRC, VIEWS, OUT, TRIS, HEIGHT = A[0], A[1], A[2], int(A[3]), float(A[4]); N = int(A[5]) if len(A) > 5 else 1024
name = os.path.splitext(os.path.basename(OUT))[0]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene

def only(o):
    for x in bpy.data.objects: x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
def coords(o):
    v = np.empty(len(o.data.vertices) * 3, 'f4'); o.data.vertices.foreach_get('co', v); return v.reshape(-1, 3)
def tri_count(o): return sum(len(p.vertices) - 2 for p in o.data.polygons)

# run make_solid.py first and give its .ply here
(bpy.ops.wm.ply_import if SRC.endswith('.ply') else bpy.ops.import_scene.gltf)(filepath=SRC)
hi = [o for o in bpy.data.objects if o.type == 'MESH'][0]
if len(hi.data.polygons) > 1200000: print('LOW refused: the generator made foam,', len(hi.data.polygons), 'faces. Try another drawing.'); sys.exit()
only(hi); bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM'); bpy.ops.object.transform_apply()
# keep the largest piece only, then stand it on the ground at its real height
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT')
parts = sorted([o for o in bpy.data.objects if o.type == 'MESH'], key=lambda o: -len(o.data.vertices))
for o in parts[1:]: bpy.data.objects.remove(o)
hi = parts[0]; only(hi); v = coords(hi); lo_, hi_ = v.min(0), v.max(0); s = HEIGHT / (hi_[2] - lo_[2])
v = (v - [(lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2, lo_[2]]) * s; hi.data.vertices.foreach_set('co', v.astype('f4').ravel()); hi.data.update()

low = hi.copy(); low.data = hi.data.copy(); low.name = low.data.name = name; sc.collection.objects.link(low); only(low)
# one sealed skin: the generated surface has torn seams that would block simplifying
m = low.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = HEIGHT / 220; bpy.ops.object.modifier_apply(modifier='r')
# drop crumbs that float inside or beside the skin: each would keep a few triangles
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT')
bits = sorted([o for o in bpy.context.selected_objects if o is not hi], key=lambda o: -len(o.data.vertices)); low = bits[0]
for o in bits[1:]: bpy.data.objects.remove(o)
low.name = low.data.name = name; only(low); print('CRUMBS removed', len(bits) - 1)
m = low.modifiers.new('d', 'DECIMATE'); m.ratio = TRIS / tri_count(low); m.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d')
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.dissolve_degenerate(threshold=HEIGHT * 1e-4); bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=6 / N, area_weight=0.3); bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
edges = {}
for p in low.data.polygons:
    for e in p.edge_keys: edges[e] = edges.get(e, 0) + 1
print('LOW', tri_count(low), 'triangles', len(low.data.vertices), 'vertices, open edges', sum(1 for c in edges.values() if c != 2))

# where every texel sits on the model
P = coords(low); me = low.data; uv = np.empty(len(me.loops) * 2, 'f4'); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2) * N
pos = np.zeros((N, N, 3), 'f4'); used = np.zeros((N, N), bool)
for f in me.polygons:
    t = uv[list(f.loop_indices)]; q = P[list(f.vertices)]
    x0, y0 = np.maximum(np.floor(t.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int) + 1, N)
    X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); d = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
    if abs(d) < 1e-9: continue
    b = ((X - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (Y - t[0][1])) / d; c = ((t[1][0] - t[0][0]) * (Y - t[0][1]) - (X - t[0][0]) * (t[1][1] - t[0][1])) / d
    i = (b >= -.02) & (c >= -.02) & (b + c <= 1.02); w = np.stack([1 - b - c, b, c], -1)[i]
    pos[y0:y1, x0:x1][i] = w @ q; used[y0:y1, x0:x1][i] = True
iy, ix = np.where(used); pt = pos[iy, ix]
# normals of the detailed mesh, nearest vertex
hv = coords(hi); hn = np.empty(len(hv) * 3, 'f4'); hi.data.vertices.foreach_get('normal', hn); hn = hn.reshape(-1, 3)
G = 96; bb = (hv.min(0), hv.max(0)); cell = (bb[1] - bb[0]).max() / G
def key(p): k = np.clip(((p - bb[0]) / cell).astype(int), 0, G); return k[:, 0] * (G + 1) ** 2 + k[:, 1] * (G + 1) + k[:, 2]
acc = np.zeros(((G + 1) ** 3, 3)); np.add.at(acc, key(hv), hn); nn = acc[key(pt)]
miss = np.abs(nn).sum(1) == 0
if miss.any():
    kd = KDTree(len(hv) // 8 + 1); [kd.insert(hv[i], i) for i in range(0, len(hv), 8)]; kd.balance()
    for i in np.where(miss)[0]: nn[i] = hn[kd.find(pt[i])[1]]
nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9

def load(p):
    im = bpy.data.images.load(p); im.colorspace_settings.name = 'Non-Color'; a = np.empty(im.size[0] * im.size[1] * 4, 'f4'); im.pixels.foreach_get(a); return a.reshape(im.size[1], im.size[0], 4)
def blur(a, r):
    for ax in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in range(a.ndim)], mode='edge'), axis=ax)
        a = (np.take(c, range(2 * r + 1, c.shape[ax]), ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), ax)) / (2 * r + 1)
    return a
# direction to the viewer, and the direction that is "right" in the picture
DIR = {'front': ((0, -1, 0), (1, 0, 0)), 'left': ((-1, 0, 0), (0, -1, 0)), 'back': ((0, 1, 0), (-1, 0, 0)), 'right': ((1, 0, 0), (0, 1, 0))}
col = np.zeros((len(pt), 3)); wt = np.zeros(len(pt)); D = 384
for vname, (to, rt) in DIR.items():
    to, rt = np.array(to, 'f4'), np.array(rt, 'f4'); im = load(f'{VIEWS}-{vname}-a.png'); H, W = im.shape[:2]
    r, c = np.where(im[..., 3] > .5); bx = (c.min(), c.max()); by = (r.min(), r.max())
    hx = hv @ rt; rx = (hx.min(), hx.max())
    u = (pt @ rt - rx[0]) / (rx[1] - rx[0]); vv = pt[:, 2] / HEIGHT
    # line the outline of the painting up with the outline of the mesh, row by row
    B = 160; ml = np.full(B, np.inf); mr = np.full(B, -np.inf); hb = np.clip((hv[:, 2] / HEIGHT * B).astype(int), 0, B - 1); np.minimum.at(ml, hb, hx); np.maximum.at(mr, hb, hx)
    al = im[..., 3] > .5; rows = np.clip((by[0] + (np.arange(B) + .5) / B * (by[1] - by[0])).astype(int), 0, H - 1); pl = np.array([np.argmax(al[k]) if al[k].any() else bx[0] for k in rows], float); pr = np.array([W - 1 - np.argmax(al[k][::-1]) if al[k].any() else bx[1] for k in rows], float)
    sm = lambda z: blur(np.where(np.isfinite(z), z, np.nanmedian(z[np.isfinite(z)]))[:, None].repeat(2, 1), 26)[:, 0]
    ml, mr, pl, pr = map(sm, (ml, mr, pl, pr)); f = vv * B - .5; at = lambda z: np.interp(f, np.arange(B), z)
    x = at(pl) + (pt @ rt - at(ml)) / np.maximum(at(mr) - at(ml), 1e-4) * (at(pr) - at(pl)); y = by[0] + vv * (by[1] - by[0])
    xi, yi = np.clip(x, 0, W - 1.01), np.clip(y, 0, H - 1.01); a0, b0 = xi.astype(int), yi.astype(int); fx, fy = (xi - a0)[:, None], (yi - b0)[:, None]
    smp = (im[b0, a0] * (1 - fx) + im[b0, a0 + 1] * fx) * (1 - fy) + (im[b0 + 1, a0] * (1 - fx) + im[b0 + 1, a0 + 1] * fx) * fy
    inside = blur(im[..., 3:4], 14)[..., 0][b0, a0]  # keeps the inked outline out of the model
    # hidden parts take no paint from this side
    dep = np.full((D, D), -np.inf); gx = lambda p: np.clip(((p @ rt - rx[0]) / (rx[1] - rx[0]) * D).astype(int), 0, D - 1); gy = lambda p: np.clip((p[:, 2] / HEIGHT * D).astype(int), 0, D - 1)
    np.maximum.at(dep, (gy(hv), gx(hv)), hv @ to)
    for ax in (0, 1): dep = np.maximum(dep, np.maximum(np.roll(dep, 1, ax), np.roll(dep, -1, ax)))  # close the gaps between points
    dep = blur(np.where(np.isfinite(dep), dep, (hv @ to).min()), 2)
    seen = (pt @ to) > dep[gy(pt), gx(pt)] - HEIGHT * .05
    w = np.clip(nn @ to - .15, 0, 1) ** 3 * seen * np.clip((inside - .8) / .2, 0, 1); col += smp[:, :3] * w[:, None]; wt += w
good = wt > .004; col[good] /= wt[good][:, None]; print('PAINT covers', round(100 * good.mean(), 1), '%')
# the rest takes the paint around it in space, lighter where it faces up
g = 40; ce = HEIGHT / g
def grid(p, d): k = np.floor(p / (ce * d)).astype(int) + 512; return k[:, 0] * 1048576 + k[:, 1] * 1024 + k[:, 2]
todo = ~good
for d in (1, 2, 4, 8, 32):
    if not todo.any(): break
    ks, inv = np.unique(grid(pt[good], d), return_inverse=True); sumc = np.zeros((len(ks), 3)); np.add.at(sumc, inv, col[good]); cnt = np.bincount(inv)
    idx = np.where(todo)[0]; q = grid(pt[idx], d); j = np.clip(np.searchsorted(ks, q), 0, len(ks) - 1); hit = ks[j] == q
    col[idx[hit]] = sumc[j[hit]] / cnt[j[hit]][:, None]; todo[idx[hit]] = False
up = np.clip(nn[:, 2], 0, 1)[:, None]; col = np.where(good[:, None], col, np.clip(col * (1 + .28 * up ** 2), 0, 1))
tex = np.zeros((N, N, 3)); tex[iy, ix] = col; have = used.copy()
for _ in range(8):  # spread colour past the edges of each patch
    acc_, n_ = np.zeros_like(tex), np.zeros((N, N))
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)): h = np.roll(have, (dy, dx), (0, 1)); acc_ += np.roll(tex, (dy, dx), (0, 1)) * h[..., None]; n_ += h
    new = ~have & (n_ > 0); tex[new] = acc_[new] / n_[new][:, None]; have |= new
tex[~have] = col.mean(0)
def image(nm, rgb, space):
    im = bpy.data.images.new(nm, N, N); im.colorspace_settings.name = space; im.pixels.foreach_set(np.concatenate([rgb, np.ones((N, N, 1))], -1).astype('f4').ravel()); im.update(); im.pack(); return im
color = image(name + '-color', tex, 'sRGB')

mat = bpy.data.materials.new(name); mat.use_nodes = True; nt = mat.node_tree; bs = nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value = .85
ct = nt.nodes.new('ShaderNodeTexImage'); ct.image = color; low.data.materials.clear(); low.data.materials.append(mat)
nrm = image(name + '-normal', np.dstack([np.full((N, N), .5), np.full((N, N), .5), np.ones((N, N))]), 'Non-Color'); nx = nt.nodes.new('ShaderNodeTexImage'); nx.image = nrm; nt.nodes.active = nx
sc.render.engine = 'CYCLES'; sc.cycles.samples = 1; sc.render.bake.use_selected_to_active = True; sc.render.bake.cage_extrusion = HEIGHT * .03; sc.render.bake.max_ray_distance = HEIGHT * .08; sc.render.bake.margin = 8
only(low); hi.select_set(True); bpy.ops.object.bake(type='NORMAL'); nrm.pack()
nt.links.new(ct.outputs['Color'], bs.inputs['Base Color']); nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(nx.outputs['Color'], nm.inputs['Color']); nt.links.new(nm.outputs['Normal'], bs.inputs['Normal'])
only(low); bpy.ops.export_scene.gltf(filepath=OUT, use_selection=True, export_format='GLB', export_image_format='JPEG', export_image_quality=88, export_tangents=False)
print('SAVED', OUT, os.path.getsize(OUT), 'bytes', [round(x, 2) for x in low.dimensions])
