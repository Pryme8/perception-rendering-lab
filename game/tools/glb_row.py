"""Painted pieces in a row. Processor only.  blender -b -P glb_row.py -- folder out.png close|far name [name ...]"""
import bpy, sys
from mathutils import Vector as V
O, out, mode, *N = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; P = 3.8; H = 8.
for i, n in enumerate(N):
    was = set(sc.objects); bpy.ops.import_scene.gltf(filepath=f'{O}/{n}.glb'); new = [o for o in sc.objects if o not in was]
    for o in new:
        if o.parent is None: o.location.x += i * P
        if o.type == 'MESH': print('ROW', n, sum(len(p.vertices) - 2 for p in o.data.polygons)); o.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value = 0
w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.75, .85, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .7; sc.world = w; s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(s); s.data.energy = 2.8; s.rotation_euler = V((-.8, -.8, .7)).to_track_quat('Z', 'Y').to_euler()
d = V((.35, -1, .12)).normalized(); cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.clip_end = 200; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); W = len(N) * P; h = 3.4 if mode == 'close' else 9.6
cam.location = V(((len(N) - 1) * P / 2, 0, 5.6 if mode == 'close' else H / 2)) + d * 60; cam.data.sensor_fit = 'HORIZONTAL'; cam.data.ortho_scale = W; sc.render.resolution_x = 1700; sc.render.resolution_y = int(1700 * h / W)
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 24; sc.cycles.use_denoising = True; sc.render.threads_mode = 'FIXED'; sc.render.threads = 8; sc.view_settings.view_transform = 'Standard'; sc.render.filepath = out; bpy.ops.render.render(write_still=True)
