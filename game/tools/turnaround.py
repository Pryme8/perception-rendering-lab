"""One clean turnaround sheet of a model: front, back, left, right in plain material colours and soft real light.  blender -b model.blend -P turnaround.py -- out_folder
Writes turn-<view>.png (1024 high) and turn.json (cameras); the sheet itself is put together by paint_sheet.py."""
import bpy, sys, json
from mathutils import Vector as V
O = sys.argv[sys.argv.index('--') + 1]; sc = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.type == 'CAMERA']
COL = {'stone': (.575, .46, .325), 'bronze': (.50, .29, .15), 'glass': (.36, .43, .41)}
for m in bpy.data.materials:
    if m.name in COL: m.use_nodes = True; t = m.node_tree; t.nodes.clear(); d_ = t.nodes.new('ShaderNodeBsdfDiffuse'); d_.inputs[0].default_value = (*[c ** 2.2 for c in COL[m.name]], 1); t.links.new(d_.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0])
w_ = bpy.data.worlds.new('w'); w_.use_nodes = True; w_.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w_.node_tree.nodes['Background'].inputs[1].default_value = .8; sc.world = w_; sun = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(sun); sun.data.energy = 1.1; sun.data.angle = .9
W, H = 17.6, 21.; VIEWS = {'front': ((0, -1, 0), (0, 0, 10)), 'back': ((0, 1, 0), (0, 0, 10)), 'left': ((-1, 0, 0), (0, -2.2, 10)), 'right': ((1, 0, 0), (0, -2.2, 10))}
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.clip_end = 200; cam.data.ortho_scale = H; sc.render.resolution_y = 1024; sc.render.resolution_x = round(1024 * W / H)
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 40; sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'; sc.cycles.max_bounces = 3; sc.render.threads_mode = 'FIXED'; sc.render.threads = 6; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.color_mode = 'RGBA'; J = {}
only = sys.argv[sys.argv.index('--') + 2:]
for n, (d, c) in VIEWS.items():
    d = V(d); cam.location = V(c) + d * 60; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); bpy.context.view_layer.update(); m = cam.matrix_world; J[n] = {'right': list(m.col[0][:3]), 'up': list(m.col[1][:3]), 'to': list(d), 'c': list(c), 'h': H}
    if only and n not in only: continue
    sun.rotation_euler = (V((0, 0, 1)) * .75 + d - V(m.col[0][:3]) * .45).normalized().to_track_quat('Z', 'Y').to_euler()
    sc.render.filepath = f'{O}/turn-{n}.png'; bpy.ops.render.render(write_still=True)
json.dump(J, open(O + '/turn.json', 'w'), indent=1)
