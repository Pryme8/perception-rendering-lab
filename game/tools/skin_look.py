"""Side by side: original stones and skins, with and without wire.  blender -b -P skin_look.py -- folder out.png name [name ...]   ('god' = the trimmed stones)"""
import bpy, sys
from mathutils import Vector as V
O, out, *N = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; mt = bpy.data.materials.new('m'); mt.use_nodes = True; mt.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.32, .2, .1, 1); mt.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .95; wi = bpy.data.materials.new('w'); wi.use_nodes = True; wi.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.01, .02, .02, 1)
for i, n in enumerate(N):
    if n == 'god':
        with bpy.data.libraries.load(O + '/god.blend') as (a, b): b.objects = a.objects
        os_ = [o for o in b.objects if o.type == 'MESH']; [sc.collection.objects.link(o) for o in os_]
    else: bpy.ops.wm.ply_import(filepath=f'{O}/{n}.ply'); os_ = [bpy.context.selected_objects[0]]
    for o in os_:
        o.data.materials.clear(); o.data.materials.append(mt); [setattr(p, 'use_smooth', False) for p in o.data.polygons]; [setattr(p, 'material_index', 0) for p in o.data.polygons]; o.location = (i * 3.7, 0, 0); c = o.copy(); c.data = o.data.copy(); sc.collection.objects.link(c); c.location = (i * 3.7, 0, -9); c.data.materials.append(wi); w = c.modifiers.new('w', 'WIREFRAME'); w.thickness = .022; w.use_replace = False; w.material_offset = 1; w.offset = 1
    print('LOOK', n, sum(len(o.data.polygons) for o in os_))
wo = bpy.data.worlds.new('w'); wo.use_nodes = True; wo.node_tree.nodes['Background'].inputs[1].default_value = .55; wo.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); sc.world = wo; s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(s); s.data.energy = 3; s.rotation_euler = V((-.8, -.8, .7)).to_track_quat('Z', 'Y').to_euler()
d = V((.35, -1, .12)).normalized(); cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cam.location = V(((len(N) - 1) * 1.85, 0, -.5)) + d * 60; cam.data.clip_end = 200; W = max(len(N) * 3.7, 1); cam.data.ortho_scale = max(W, 18.2); sc.render.resolution_x = int(1500 * W / 18.2) if W < 18.2 else 1700; sc.render.resolution_y = int(sc.render.resolution_x * 18.2 / W)
if W < 18.2: cam.data.sensor_fit = 'VERTICAL'
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 16; sc.cycles.use_denoising = True; sc.render.threads_mode = 'FIXED'; sc.render.threads = 6; sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = False; sc.render.filepath = out; bpy.ops.render.render(write_still=True)
