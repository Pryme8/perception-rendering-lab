"""Step 1 of projecting paint: one mesh, one unique texture layout.  blender -b model.blend -P project_unwrap.py -- folder [texture size]"""
import bpy, sys, math, numpy as np
A = sys.argv[sys.argv.index('--') + 1:]; O = A[0]; N = int(A[1]) if len(A) > 1 else 4096; body = [o for o in bpy.data.objects if o.type == 'MESH' and not o.name.endswith('glass')]
bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in body]; bpy.context.view_layer.objects.active = body[0]; bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.name = o.data.name = 'god'; me = o.data
tag = np.array([p.material_index for p in me.polygons], 'i4'); names = [m.name for m in me.materials]
me.uv_layers.new(name='atlas'); me.uv_layers['atlas'].active = True; me.uv_layers['atlas'].active_render = True; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=3 / N, area_weight=0, correct_aspect=False, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
L = len(me.loops); g = lambda src, k, n, t='f4': (lambda a: (src.foreach_get(k, a), a.reshape(-1, n))[1])(np.empty(len(src) * n, t))
np.savez(O + '/mesh.npz', v=g(me.vertices, 'co', 3), f=g(me.loops, 'vertex_index', 1, 'i4').reshape(-1, 3), uv=g(me.uv_layers['atlas'].data, 'uv', 2).reshape(-1, 3, 2), tile=g(me.uv_layers['uv'].data, 'uv', 2).reshape(-1, 3, 2), col=g(me.color_attributes['Color'].data, 'color_srgb', 4).reshape(-1, 3, 4)[..., :3], n=g(me.polygons, 'normal', 3), tag=tag, names=np.array(names))
bpy.ops.wm.save_as_mainfile(filepath=O + '/god-uv.blend'); print('UNWRAPPED', len(me.polygons), 'triangles')
