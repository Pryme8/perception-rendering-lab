"""Puts color.png and normal.png on the unwrapped model and saves it.  blender -b god-uv.blend -P painted_glb.py -- folder out.glb   (also look-painted.png)"""
import bpy, sys, math
from mathutils import Vector as V
F, out = sys.argv[sys.argv.index('--') + 1:][:2]; sc = bpy.context.scene; o = bpy.data.objects['god']; me = o.data
m = bpy.data.materials.new('painted'); m.use_nodes = True; t = m.node_tree; b = t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .9; b.inputs['Metallic'].default_value = 0
c = t.nodes.new('ShaderNodeTexImage'); c.image = bpy.data.images.load(F + '/color.png'); t.links.new(c.outputs[0], b.inputs['Base Color']); n = t.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(F + '/normal.png'); n.image.colorspace_settings.name = 'Non-Color'; nm = t.nodes.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = .7; t.links.new(n.outputs[0], nm.inputs['Color']); t.links.new(nm.outputs[0], b.inputs['Normal'])
me.materials.clear(); me.materials.append(m); [setattr(p, 'material_index', 0) for p in me.polygons]
for u in [u.name for u in me.uv_layers if u.name != 'atlas']: me.uv_layers.remove(me.uv_layers[u])
for a in [a.name for a in me.color_attributes]: me.color_attributes.remove(me.color_attributes[a])
for q in bpy.data.objects:
    if q.type == 'MESH' and q.name.endswith('glass'):
        g = bpy.data.materials.new('glass-dark'); g.use_nodes = True; p = g.node_tree.nodes['Principled BSDF']; p.inputs['Base Color'].default_value = (.012, .02, .028, 1); p.inputs['Roughness'].default_value = .12; q.data.materials.clear(); q.data.materials.append(g); [q.data.color_attributes.remove(q.data.color_attributes[a]) for a in [a.name for a in q.data.color_attributes]]
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_image_format='JPEG', export_image_quality=90, export_cameras=False, export_lights=False)
if '--nolook' in sys.argv: sys.exit()
w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.75, .85, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .75; sc.world = w; s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); sc.collection.objects.link(s); s.data.energy = 2.6; s.data.angle = .1; s.rotation_euler = V((-.55, -.75, .85)).normalized().to_track_quat('Z', 'Y').to_euler()
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 24; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = True; sc.render.resolution_x = 760; sc.render.resolution_y = 860
for i, (d, k) in enumerate((((-.0, -1, .06), 21), ((.75, -1, .25), 24), ((-.8, .9, .25), 23))):
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.type = 'ORTHO'; cam.data.ortho_scale = k; cam.data.clip_end = 200; d = V(d).normalized(); cam.location = V((0, -1.5, 9.8)) + d * 60; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); s.rotation_euler = (d + V((0, 0, .7)) + d.cross(V((0, 0, 1))) * .6).normalized().to_track_quat('Z', 'Y').to_euler(); sc.render.filepath = f'{F}/look-painted-{i}.png'; bpy.ops.render.render(write_still=True)
