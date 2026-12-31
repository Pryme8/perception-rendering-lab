"""The bare paint of a finished piece, seen straight on through the same camera as turn-<view>.json.  blender -b -P flat_look.py -- root piece:view ...   writes root/<piece>/flat-<view>.png"""
import bpy, sys, os, json
from mathutils import Vector as V, Matrix
A = sys.argv[sys.argv.index('--') + 1:]; K = os.path.abspath(A[0])
for a in A[1:]:
    p, v = a.split(':'); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=f'{K}/{p}/painted.glb'); c = json.load(open(f'{K}/{p}/turn-{v}.json')); q = bpy.data.images.load(f'{K}/{p}/turn-{v}.png').size
    for m in bpy.data.materials: t = m.node_tree; b = t.nodes['Principled BSDF']; l = b.inputs['Base Color'].links[0].from_socket; e = t.nodes.new('ShaderNodeEmission'); t.links.new(l, e.inputs[0]); t.links.new(e.outputs[0], next(n for n in t.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])
    o = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(o); sc.camera = o; o.data.type = 'ORTHO'; o.data.sensor_fit = 'VERTICAL'; o.data.ortho_scale = c['h']; o.data.clip_end = 200; d = V(c['to']); o.location = V(c['c']) + d * 60; o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 4; sc.render.threads_mode = 'FIXED'; sc.render.threads = 6; sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = True; sc.render.resolution_y = 1248; sc.render.resolution_x = round(1248 * q[0] / q[1]); sc.render.filepath = f'{K}/{p}/flat-{v}.png'; bpy.ops.render.render(write_still=True)
