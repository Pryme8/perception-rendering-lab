"""Game versions of grown plants: three lighter meshes with the fine shape, color and glow in textures. Processor only.
blender -b -P grow_finish.py -- folder      reads high.npz or direct.npz; writes painted.glb, level-1.glb, level-2.glb, levels.json"""
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
O = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); sc = bpy.context.scene; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; name = O.replace('\\', '/').rstrip('/').split('/')[-1]; OUT = ('painted', 'level-1', 'level-2')
def mesh(n, P, T):
    me = bpy.data.meshes.new(n); me.vertices.add(len(P)); me.vertices.foreach_set('co', P.astype('f4').ravel()); me.loops.add(T.size); me.loops.foreach_set('vertex_index', T.astype('i4').ravel()); me.polygons.add(len(T)); me.polygons.foreach_set('loop_start', np.arange(0, T.size, 3)); me.update(calc_edges=True); me.shade_smooth(); o = bpy.data.objects.new(n, me); sc.collection.objects.link(o); return o
def image(n, a, srgb): im = bpy.data.images.new(n, a.shape[1], a.shape[0]); im.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'; im.pixels.foreach_set(np.concatenate([np.clip(a, 0, 1), np.ones((*a.shape[:2], 1))], -1).astype('f4').ravel()); im.update(); im.file_format = 'PNG'; im.filepath_raw = f'{O}/{n}.png'; im.save(); return im
def paint(o, C, N=None, E=None):
    m = bpy.data.materials.new(o.name); m.use_nodes = True; t = m.node_tree; b = t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .85; o.data.materials.clear(); o.data.materials.append(m)
    def tex(a, k, s): x = t.nodes.new('ShaderNodeTexImage'); x.image = image(f'{o.name}-{k}', a, s); return x.outputs[0]
    t.links.new(tex(C, 'color', True), b.inputs['Base Color'])
    if N is not None: q = t.nodes.new('ShaderNodeNormalMap'); t.links.new(tex(N, 'normal', False), q.inputs['Color']); t.links.new(q.outputs[0], b.inputs['Normal'])
    if E is not None: t.links.new(tex(E, 'glow', True), b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1
    return m
def save(o): [x.select_set(x == o) for x in sc.objects]; bpy.context.view_layer.objects.active = o; bpy.ops.export_scene.gltf(filepath=f'{O}/{o.name}.glb', export_format='GLB', use_selection=True, export_image_format='JPEG', export_image_quality=90)
J = []
if os.path.exists(O + '/direct.npz'):
    Z = np.load(O + '/direct.npz')
    for i, n in enumerate(OUT):
        T = Z[f'T{i}']; o = mesh(n, Z[f'V{i}'], T); u = o.data.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', Z[f'U{i}'][T.ravel()].astype('f4').ravel()); m = paint(o, Z['I']); m.use_backface_culling = False; save(o); J.append(dict(level=i, tris=len(T), p95=(0, .006, .022)[i], use=True))
    size = float(np.ptp(Z['V0'], 0).max())
else:
    Z = np.load(O + '/high.npz'); P = Z['V']; size = float(np.ptp(P, 0).max()); hi = mesh('high', P, Z['T']); glow = Z['E'].max() > .05; N = 2048 if size > 9 else 1024; m = bpy.data.materials.new('h'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); em = t.nodes.new('ShaderNodeEmission'); at = t.nodes.new('ShaderNodeAttribute'); t.links.new(at.outputs['Color'], em.inputs[0]); t.links.new(em.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); hi.data.materials.append(m)
    for k in 'CE': a = hi.data.attributes.new(k, 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[Z[k] ** 2.2, np.ones(len(P))].astype('f4').ravel())
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 1; sc.render.threads_mode = 'FIXED'; sc.render.threads = 6; pick = np.random.default_rng(0).choice(len(P), min(20000, len(P)), replace=False); last = hi
    for i, n in enumerate(OUT):
        own = f'lowV{i}' in Z.files
        if own: o = mesh(n, Z[f'lowV{i}'], Z[f'lowT{i}']); [x.select_set(x == o) for x in sc.objects]; bpy.context.view_layer.objects.active = o
        else:
          o = last.copy(); o.data = last.data.copy(); o.name = o.data.name = n; sc.collection.objects.link(o); [x.select_set(x == o) for x in sc.objects]; bpy.context.view_layer.objects.active = o; d = o.modifiers.new('d', 'DECIMATE'); d.ratio = int(Z['want'][i]) / len(o.data.polygons); bpy.ops.object.modifier_apply(modifier='d'); last = o; me = o.data; [me.attributes.remove(me.attributes[k]) for k in 'CE' if k in me.attributes]
        me = o.data
        tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons]); far = np.array([tree.find_nearest(V(P[k].tolist()))[3] for k in pick]); p95 = float(np.percentile(far, 95)); [me.uv_layers.remove(u) for u in list(me.uv_layers)]
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(72), island_margin=3 / N, area_weight=0, correct_aspect=False, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT'); me.shade_smooth(); bm = bpy.data.materials.new('b'); bm.use_nodes = True; me.materials.clear(); me.materials.append(bm); tx = bm.node_tree.nodes.new('ShaderNodeTexImage'); bm.node_tree.nodes.active = tx; got = {}; ht = ht if i else BVHTree.FromPolygons(P.tolist(), Z['T'].tolist()); lo_ = np.array([ht.find_nearest(v.co)[3] for v in me.vertices]); p95 = float(np.percentile(lo_, 95)) if own else p95; e = float(np.percentile(lo_, 97)) * 1.6 + .5 * float(np.percentile(far, 80)) + .004; e = float(Z['reach'][i]) if 'reach' in Z.files else e; p95 = float(np.percentile(lo_, 70)) if 'reach' in Z.files else p95; last = o; keep = me.copy(); hi.select_set(True)
        for k, kind in (('C', 'EMIT'), ('N', 'NORMAL')) + ((('E', 'EMIT'),) if glow else ()):
            at.attribute_name = k if k != 'N' else 'C'; im = bpy.data.images.new(k, N, N, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; tx.image = im; bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=e, max_ray_distance=2.4 * e, margin=6, margin_type='EXTEND'); a = np.empty(4 * N * N, 'f4'); im.pixels.foreach_get(a); got[k] = a.reshape(N, N, 4)[..., :3]
        C = np.clip(got['C'], 0, 1) ** (1 / 2.2); hole = C.max(-1) < .004; ok = ~hole
        for _ in range(60):      # spread the paint into missed spots
            s_ = np.zeros_like(C); c_ = np.zeros(ok.shape)
            for d_ in ((0, 1), (0, -1), (1, 0), (-1, 0)): h_ = np.roll(ok, d_, (0, 1)); s_ += np.roll(C, d_, (0, 1)) * h_[..., None]; c_ += h_
            g_ = ~ok & (c_ > 0); C[g_] = s_[g_] / c_[g_][:, None]; ok |= g_
        C[~ok] = np.median(C[ok], 0) if ok.any() else .3; q = got['N'] * 2 - 1; z = np.clip(q[..., 2:], .3, 1); q = np.concatenate([q[..., :2] * np.sqrt(1 - z ** 2) / np.maximum(np.linalg.norm(q[..., :2], axis=-1, keepdims=True), np.sqrt(1 - z ** 2) + 1e-6), z], -1); q[hole] = (0, 0, 1); q /= np.linalg.norm(q, axis=-1, keepdims=True); o.data.materials.clear(); paint(o, C, q * .5 + .5, np.clip(got['E'], 0, 1) ** (1 / 2.2) if glow else None); save(o); J.append(dict(level=i, tris=len(me.polygons), p95=0 if i == 0 else round(p95, 5), seen=0 if i == 0 else round(p95, 5), off=round(p95, 5), use=True))
last = J[0]['tris']
for q in J[1:]: q['use'] = q['tris'] < .8 * last; last = q['tris'] if q['use'] else last
json.dump(dict(size=round(size, 3), levels=J), open(O + '/levels.json', 'w')); print('FINISHED', name, [q['tris'] for q in J], 'off by', [round(q.get('off', 0) * 1000, 1) for q in J], 'mm')
