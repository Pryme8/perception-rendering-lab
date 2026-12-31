"""Lit pictures of kit pieces for the painting sheets.  blender -b -P kit_views.py -- root sheet [sheet ...]   writes root/<piece>/turn-<view>.png and turn-<view>.json"""
import bpy, sys, os, json
from mathutils import Vector as V
A = sys.argv[sys.argv.index('--') + 1:]; A[0] = os.path.abspath(A[0]); S = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/kit_sheets.json')); D = {'front': (0, -1, 0), 'back': (0, 1, 0), 'left': (-1, 0, 0), 'right': (1, 0, 0), 'above': (0, 0, 1), 'below': (0, 0, -1)}
for sh in A[1:]:
    q = S[sh]; cw, ch = 1056 // q['cols'], 1248 // q['rows']
    for n in dict.fromkeys(c[0] for c in q['cells']):
        bpy.ops.wm.open_mainfile(filepath=f'{A[0]}/{n}/god.blend'); sc = bpy.context.scene; P = [v.co.copy() for o in bpy.data.objects if o.type == 'MESH' for v in o.data.vertices]
        for m in bpy.data.materials:
            c = {'stone': (.575, .46, .325), 'bronze': (.5, .29, .15), 'wood': (.33, .22, .13)}.get(m.name)
            if c: m.use_nodes = True; t = m.node_tree; t.nodes.clear(); d_ = t.nodes.new('ShaderNodeBsdfDiffuse'); d_.inputs[0].default_value = (*[k ** 2.2 for k in c], 1); t.links.new(d_.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0])
        w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .8; sc.world = w; sun = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(sun); sun.data.energy = 1.1; sun.data.angle = .9
        cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.sensor_fit = 'VERTICAL'; cam.data.clip_end = 200; fit = []; views = [c[1] for c in q['cells'] if c[0] == n]
        def basis(v): d = V(D[v]); u = {'above': V((0, 1, 0)), 'below': V((0, -1, 0))}.get(v, V((0, 0, 1))); return d, u.cross(d), u
        for v in views: d, r, u = basis(v); a = [p.dot(r) for p in P]; b = [p.dot(u) for p in P]; fit.append(max((max(b) - min(b)) / .94, (max(a) - min(a)) / .94 * ch / cw))
        H = max(fit)      # one scale for all views of a piece
        for v in views:
            d, r, u = basis(v); a = [p.dot(r) for p in P]; b = [p.dot(u) for p in P]; c = r * (max(a) + min(a)) / 2 + u * (max(b) + min(b)) / 2; cam.location = c + d * 60; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler() if v not in ('above', 'below') else (0 if v == 'above' else 3.14159265, 0, 0); cam.data.ortho_scale = H
            sun.rotation_euler = (u * .75 + d - r * .45).normalized().to_track_quat('Z', 'Y').to_euler(); json.dump({'right': list(r), 'up': list(u), 'to': list(d), 'c': list(c), 'h': H}, open(f'{A[0]}/{n}/turn-{v}.json', 'w'))
            sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 32; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 3; sc.render.threads_mode = 'FIXED'; sc.render.threads = 5; sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = True; k = 1.5 if cw > 300 else 2; sc.render.resolution_x = round(cw * k); sc.render.resolution_y = round(ch * k); sc.render.filepath = f'{A[0]}/{n}/turn-{v}.png'; bpy.ops.render.render(write_still=True)
