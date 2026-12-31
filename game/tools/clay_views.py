"""Plain clay pictures from four sides, all at one scale, to paint over.  blender -b -P clay_views.py -- skin.ply out_prefix [parts.py]"""
import bpy, sys, os, importlib.util
from mathutils import Vector
A = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; bpy.ops.wm.ply_import(filepath=A[0]); o = bpy.context.selected_objects[0]
if len(A) > 2: sp = importlib.util.spec_from_file_location('parts', A[2]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); m.make(1, (0, 0, 0))
b = [Vector(c) for c in o.bound_box]; lo = Vector(map(min, zip(*b))); hi = Vector(map(max, zip(*b))); c = (lo + hi) / 2; size = max(hi - lo) * 1.06
sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'SINGLE'; sh.single_color = (.62, .6, .56); sh.show_cavity = True; sh.cavity_type = 'BOTH'; sh.cavity_ridge_factor = 1.2; sh.cavity_valley_factor = 1.4; sh.curvature_ridge_factor = .8; sh.curvature_valley_factor = 1.0; sh.show_shadows = False
sc.render.resolution_x = sc.render.resolution_y = 1024; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.color_mode = 'RGBA'
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.ortho_scale = size; cam.data.clip_end = 100
for n, d in (('front', (0, -1, 0)), ('left', (-1, 0, 0)), ('back', (0, 1, 0)), ('right', (1, 0, 0))):
    d = Vector(d); cam.location = c + d * 10; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = f'{A[1]}-{n}.png'; bpy.ops.render.render(write_still=True)
