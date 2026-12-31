"""Moves the paint and the carving of a painted piece onto its smaller levels. Processor only.
blender -b -P bake_skin.py -- folder     reads painted.glb and level-1.ply, level-2.ply; writes level-1.glb, level-2.glb"""
import bpy, sys, math, os, json, numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
O = sys.argv[sys.argv.index('--') + 1]
def blur(a, r):      # three box blurs, close to a gaussian of r pixels
    k = max(1, round(r * 1.0)); w = 2 * k + 1
    for _ in range(3):
        for ax in (0, 1): p = np.pad(a, [(k + 1, k) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge'); c = np.cumsum(p, ax, dtype='f8'); a = (np.take(c, range(w, c.shape[ax]), ax) - np.take(c, range(0, c.shape[ax] - w), ax)) / w
    return a
for lv, N in ((1, 1024), (2, 1024)):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; out = f'level-{lv}'
    bpy.ops.import_scene.gltf(filepath=O + '/painted.glb'); hi = [o for o in sc.objects if o.type == 'MESH']
    for o in hi:
        for m in o.data.materials: b = m.node_tree.nodes['Principled BSDF']; b.inputs['Metallic'].default_value = 0; [m.node_tree.links.remove(l) for l in list(b.inputs['Normal'].links)]      # only the shape goes into the detail map; the paint's own relief is added below
    bpy.ops.object.select_all(action='DESELECT'); bpy.ops.wm.ply_import(filepath=f'{O}/{out}.ply'); lo = bpy.context.selected_objects[0]; bpy.context.view_layer.objects.active = lo; me = lo.data; lo.name = me.name = out; size = max(lo.dimensions)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(55), island_margin=4 / N, area_weight=0, correct_aspect=False, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(35)); m = bpy.data.materials.new(out); m.use_nodes = True; t = m.node_tree; b = t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .9; me.materials.clear(); me.materials.append(m); T = {}
    for k in ('color', 'normal'): im = bpy.data.images.new(f'{out}-{k}', 2 * N, 2 * N, alpha=True, float_buffer=k == 'normal'); im.colorspace_settings.name = 'sRGB' if k == 'color' else 'Non-Color'; T[k] = t.nodes.new('ShaderNodeTexImage'); T[k].image = im
    # raised carving that this level leaves out: how far it stands proud, and a stand-in of it that marks where rays must start further out
    deep = 0; cut = None
    if lv == 2 and os.path.exists(O + '/blocks.npz'):
        Z = np.load(O + '/blocks.npz'); ids = [i for i, k in enumerate(Z['kind']) if k == 'carve']
        if ids:
            import bmesh; bm = bmesh.new(); tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons]); far = []
            for i in ids:
                q = Z['v'][Z['part'] == i]; far += [tree.find_nearest(V(p))[3] for p in q.tolist()]; h = bmesh.ops.convex_hull(bm, input=[bm.verts.new(p) for p in q.tolist()]); bmesh.ops.delete(bm, geom=list({g for g in h['geom_interior'] + h['geom_unused'] if isinstance(g, bmesh.types.BMVert) and g.is_valid}), context='VERTS')
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces); deep = float(np.percentile(far, 98)); d_ = bpy.data.meshes.new('cut'); bm.to_mesh(d_); cut = bpy.data.objects.new('cut', d_); sc.collection.objects.link(cut); w_ = bpy.data.materials.new('cut'); w_.use_nodes = True; d_.materials.append(w_)
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.render.threads_mode = 'FIXED'; sc.render.threads = 5; sc.cycles.samples = 1; [o.select_set(True) for o in hi]; lo.select_set(True); bpy.context.view_layer.objects.active = lo; P = {}
    for k, kind in (('color', 'DIFFUSE'), ('normal', 'NORMAL')):
        def shot(objs, out_, reach):
            [o.select_set(o in objs or o == lo) for o in sc.objects]; bpy.context.view_layer.objects.active = lo; t.nodes.active = T[k]; bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=out_, max_ray_distance=reach, margin=0, use_clear=True, **(dict(pass_filter={'COLOR'}) if k == 'color' else {})); a = np.empty(16 * N * N, 'f4'); T[k].image.pixels.foreach_get(a); return a.reshape(N, 2, N, 2, 4)
        a = shot(hi, .0125 * size, .04 * size)
        if deep > .008 * size:
            e = deep * 1.15 + .003 * size; f = shot(hi, e, e + .03 * size); on = shot([cut], e, e + .005 * size)[..., 3:] > .5; a = np.where(on & (f[..., 3:] > .5), f, a)
        w = a[..., 3:]; P[k] = (np.where(w > .5, a[..., :3], 0).sum((1, 3)), w.sum((1, 3)))
    hit = P['color'][1][..., 0] > .5; C = P['color'][0] / np.maximum(P['color'][1], 1e-6); n = P['normal'][0] / np.maximum(P['normal'][1], 1e-6) * 2 - 1; n[P['normal'][1][..., 0] < .5] = (0, 0, 1)
    for _ in range(12):      # grow the painted patches outward so nothing dark leaks in at their borders
        if hit.all(): break
        s = np.zeros_like(C); c = np.zeros(hit.shape)
        for d in ((0, 1), (0, -1), (1, 0), (-1, 0)): h_ = np.roll(hit, d, (0, 1)); s += np.roll(C, d, (0, 1)) * h_[..., None]; c += h_
        g = ~hit & (c > 0); C[g] = s[g] / c[g][:, None]; hit |= g
    C[~hit] = np.median(C[hit], 0); L = np.clip(C, 0, 1) @ np.array([.3, .59, .11]); r = np.clip(blur(L, 1) - blur(L, 6), -.2, .12); gy, gx = np.gradient(r)
    z = np.maximum(n[..., 2], .30); s = np.sqrt(np.maximum(1 - z ** 2, 0)) / np.maximum(np.hypot(n[..., 0], n[..., 1]), 1e-6); s = np.minimum(s, 1); q = np.stack([n[..., 0] * s - gx * 5, n[..., 1] * s - gy * 5, z], -1); q /= np.linalg.norm(q, axis=-1, keepdims=True)      # groove walls face sideways: limited, or they shade black
    for k, a in (('color', C), ('normal', q * .5 + .5)): im = bpy.data.images.new(f'{out}-{k}-final', N, N); im.colorspace_settings.name = 'sRGB' if k == 'color' else 'Non-Color'; im.pixels.foreach_set(np.concatenate([np.clip(a, 0, 1), np.ones((N, N, 1))], -1).astype('f4').ravel()); im.update(); im.file_format = 'PNG'; im.filepath_raw = f'{O}/{out}-{k}.png'; im.save(); T[k].image = im
    t.links.new(T['color'].outputs[0], b.inputs['Base Color']); nm = t.nodes.new('ShaderNodeNormalMap'); t.links.new(T['normal'].outputs[0], nm.inputs['Color']); t.links.new(nm.outputs[0], b.inputs['Normal'])
    [o.select_set(o == lo) for o in sc.objects]; bpy.ops.export_scene.gltf(filepath=f'{O}/{out}.glb', export_format='GLB', use_selection=True, export_image_format='JPEG', export_image_quality=90); print('BAKED', O.replace('\\', '/').split('/')[-1], out, len(me.polygons), 'triangles', f'carving {deep * 1000:.0f} mm' if cut else '')
    f = O + '/levels.json'
    if os.path.exists(f): J = json.load(open(f)); q = J['levels'][lv]; q['seen'] = max(q['p95'], round(deep / 6, 5)); json.dump(J, open(f, 'w'))      # a flattened carving counts as an error of a sixth of its height
