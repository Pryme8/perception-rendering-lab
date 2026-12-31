"""Flat, evenly lit pictures of a coloured model from fixed cameras, to be painted over.  blender -b model.blend -P paint_views.py -- out_folder
Writes <view>.png, <view>-edges.png (real stone edges, for the alignment check) and views.json (the cameras)."""
import bpy, sys, json, math, numpy as np
from mathutils import Vector as V
O = sys.argv[sys.argv.index('--') + 1]; sc = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.type == 'CAMERA']
VIEWS = {'front-top': ((0, -1, 0), (0, 0, 14.6), 11.4), 'front-low': ((0, -1, 0), (0, 0, 5.4), 16.4), 'left': ((-1, 0, 0), (0, -2.2, 10), 20.6), 'right': ((1, 0, 0), (0, -2.2, 10), 20.6), 'back': ((0, 1, 0), (0, 0, 10), 20.6), 'above': ((0, -.55, .835), (0, -2, 8.5), 20.6)}
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.clip_end = 200; N = 1024
sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.show_shadows = False; sc.render.resolution_x = sc.render.resolution_y = N; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.color_mode = 'RGBA'; sc.display.render_aa = '16'; J = {}
for n, (d, c, w) in VIEWS.items():
    d = V(d).normalized(); cam.location = V(c) + d * 60; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); cam.data.ortho_scale = w; bpy.context.view_layer.update(); m = cam.matrix_world; J[n] = {'right': list(m.col[0][:3]), 'up': list(m.col[1][:3]), 'to': list(d), 'c': list(c), 'w': w}
    sh.light = 'FLAT'; sh.color_type = 'VERTEX'; sh.show_cavity = False; sc.render.filepath = f'{O}/{n}.png'; bpy.ops.render.render(write_still=True)
    sh.light = 'MATCAP'; sh.studio_light = 'check_normal+y.exr'; sh.color_type = 'SINGLE'; sh.single_color = (1, 1, 1); sh.show_cavity = False; sc.render.filepath = f'{O}/{n}-normal.png'; bpy.ops.render.render(write_still=True)
json.dump(J, open(O + '/views.json', 'w'), indent=1)
