"""A lit three-quarter look at kit pieces.  blender -b -P kit_look.py -- root [piece ...]   writes root/<piece>/look.png"""
import bpy, sys, os
from mathutils import Vector as V
A = sys.argv[sys.argv.index('--') + 1:]
for n in A[1:]:
    bpy.ops.wm.open_mainfile(filepath=f'{A[0]}/{n}/god.blend'); sc = bpy.context.scene; P = [o.matrix_world @ v.co for o in bpy.data.objects if o.type == 'MESH' for v in o.data.vertices]
    for m in bpy.data.materials:
        c = {'stone': (.575, .46, .325), 'bronze': (.5, .29, .15), 'wood': (.33, .22, .13)}.get(m.name)
        if c: m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*[q ** 2.2 for q in c], 1); b.inputs['Roughness'].default_value = .95
    w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .7; sc.world = w; s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(s); s.data.energy = 1.8; s.data.angle = .4; s.rotation_euler = V((-.5, -.8, .9)).to_track_quat('Z', 'Y').to_euler()
    d = V((.55, -1, .42)).normalized(); cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); bpy.context.view_layer.update(); M = cam.matrix_world; r, u = M.col[0].xyz, M.col[1].xyz; a = [p.dot(r) for p in P]; b = [p.dot(u) for p in P]
    cam.location = r * (max(a) + min(a)) / 2 + u * (max(b) + min(b)) / 2 + d * 60; cam.data.ortho_scale = max(max(a) - min(a), max(b) - min(b)) * 1.06; cam.data.clip_end = 200
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 16; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 2; sc.render.threads_mode = 'FIXED'; sc.render.threads = 5; sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = 520; sc.render.filepath = f'{A[0]}/{n}/look.png'; bpy.ops.render.render(write_still=True)
