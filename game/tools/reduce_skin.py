"""Reduces a fused skin with Blender's edge collapse.  blender -b -P reduce_skin.py -- folder     every name and size in ladder.json"""
import bpy, sys, json
O = sys.argv[sys.argv.index('--') + 1]; J = json.load(open(O + '/ladder.json'))
for name in J['names']:
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.wm.ply_import(filepath=f'{O}/{name}.ply'); o = bpy.context.selected_objects[0]; bpy.context.view_layer.objects.active = o; s = max(o.dimensions)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.object.mode_set(mode='OBJECT')
    for n in J['sizes']:
        if len(o.data.polygons) > n: m = o.modifiers.new('d', 'DECIMATE'); m.ratio = n / len(o.data.polygons); m.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d')
        o.select_set(True); bpy.ops.wm.ply_export(filepath=f'{O}/{name}-{n}.ply', export_selected_objects=True, export_normals=False, export_uv=False, export_colors='NONE', export_triangulated_mesh=True)
