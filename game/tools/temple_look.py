"""Pictures of the laid-out temple. Processor only.  blender -b -P temple_look.py -- view out.png [width samples threads fog]     views: see VIEWS"""
import bpy, sys, os, json, math
from mathutils import Vector as V, Matrix as M
A = sys.argv[sys.argv.index('--') + 1:]; view, out = A[:2]; W, SPP, TH, FOG = (float(A[i]) if len(A) > i else d for i, d in ((2, 960), (3, 48), (4, 4), (5, .006))); T = os.path.dirname(os.path.abspath(__file__)); C = T + '/../concept/temple/'; K = C + 'shapes/kit/'
VIEWS = {'above': None, 'side': None, 'balcony': ((21.0, -.1, 13.8), (56, 1.4, 5.9), 84), 'passage': ((1.2, -2.05, 13.65), (22, -1.7, 13.2), 60), 'stair': ((43.4, -13.0, 1.75), (60, 4, 8.2), 84), 'island': ((41.0, -5.3, 1.7), (68, 1.5, 7.6), 82), 'wheel': ((47.4, .6, 1.7), (31, 15.5, 4.6), 76), 'feet': ((58.2, -1.2, 1.7), (20, 2.5, 9.0), 84), 'works': ((52.0, 21.6, 1.7), (37, 35, 4.8), 78), 'columns': ((57.2, -27.2, .7), (49.5, -21.6, -.7), 82), 'growth': ((59.4, 7.6, 1.7), (63.2, 17, 5.6), 82), 'sun': ((77.8, 1.2, 1.7), (89, -.4, 2.6), 76)}
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; L = json.load(open(C + 'layout.json')); lib = {}
def mat(n, c): m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*[q ** 2.2 for q in c], 1); b.inputs['Roughness'].default_value = .9; return m
PLAIN = {'stone': mat('stone', (.66, .555, .43)), 'bronze': mat('bronze', (.62, .36, .15)), 'wood': mat('wood', (.36, .25, .15))}
def load(p):
    if p == 'backing': me = bpy.data.meshes.new(p); me.from_pydata([(-2, 0, 0), (2, 0, 0), (2, 0, 1), (-2, 0, 1)], [], [(0, 1, 2, 3)]); me.materials.append(mat('back', (.2, .16, .12))); return [me]
    was = set(bpy.data.objects); src = C + 'shapes/view-painted.glb' if p == 'GOD' else C + f'shapes/grown/{p}/painted.glb' if os.path.exists(C + f'shapes/grown/{p}') else next((f for f in ([f'{K}{p}/level-1.glb'] if os.path.exists(f'{K}{p}/levels.json') and json.load(open(f'{K}{p}/levels.json'))['levels'][1]['use'] else []) + [f'{K}{p}/painted.glb'] if os.path.exists(f)), None)
    if src: bpy.ops.import_scene.gltf(filepath=src)
    else:
        with bpy.data.libraries.load(f'{K}{p}/god.blend') as (a, b): b.objects = a.objects
        [sc.collection.objects.link(o) for o in bpy.data.objects if o not in was]
    bpy.context.view_layer.update(); out_ = []
    for o in [o for o in bpy.data.objects if o not in was]:
        if o.type == 'MESH':
            me = o.data; me.transform(o.matrix_world)
            for i, m in enumerate(me.materials):
                if not src: me.materials[i] = PLAIN[m.name.split('.')[0]]
                else: m.node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value = 0
            out_.append(me)
        bpy.data.objects.remove(o)
    return out_
CUT = {'above': lambda q: q['p'] not in ('coffer', 'roof-ring', 'roof-disc') and not (q['at'] == 'hall' and q['z'] >= 19), 'side': lambda q: not (q['at'] in ('hall', 'columns', 'balcony', 'stair', 'dock', 'passage') and q['y'] < -9)}.get(view, lambda q: True); fires = []; glows = []
for q in L['items']:
    if not CUT(q): continue
    if q['p'] not in lib: lib[q['p']] = load(q['p'])
    X = M.Translation((q['x'], q['y'], q['z'])) @ M.Rotation(math.radians(q['a']), 4, 'Z')
    if q.get('tilt'): X = X @ M.Rotation(math.radians(q['tilt']), 4, 'X')
    if q.get('lie'): X = X @ M.Rotation(math.radians(-90), 4, 'X')
    if q.get('roll'): X = X @ M.Rotation(math.radians(q['roll']), 4, 'Y')
    if q.get('s'): X = X @ M.Diagonal((*q['s'], 1))
    for me in lib[q['p']]: o = bpy.data.objects.new(q['p'], me); sc.collection.objects.link(o); o.matrix_world = X
    if q['p'].startswith('mushroom'): glows.append((X @ V((0, 0, .55 if 'big' in q['p'] else .3)), q['s'][0] * (1 if 'big' in q['p'] else .4)))
    if q.get('fire'): fires.append(((X @ V((0, 0, 1.75))), (q.get('s') or [1])[0]))
def plane(x0, x1, y0, y1, z, m): me = bpy.data.meshes.new('w'); me.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)]); me.materials.append(m); o = bpy.data.objects.new('w', me); sc.collection.objects.link(o)
wm = bpy.data.materials.new('water'); wm.use_nodes = True; b = wm.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.01, .075, .085, 1); b.inputs['Roughness'].default_value = .06; b.inputs['Alpha'].default_value = .72; nz = wm.node_tree.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 1.6; bp = wm.node_tree.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .12; wm.node_tree.links.new(nz.outputs[0], bp.inputs['Height']); wm.node_tree.links.new(bp.outputs[0], b.inputs['Normal'])
plane(14.4, 69.8, -17.8, 17.8, L['water'], wm); plane(42.4, 69.8, -37.8, -17.8, L['water'], wm)
def light(kind, at, power, c, size=.3, to=None):
    l = bpy.data.lights.new('l', kind); l.energy = power; l.color = c; o = bpy.data.objects.new('l', l); sc.collection.objects.link(o); o.location = at
    if kind == 'SUN': l.angle = size
    elif kind == 'AREA': l.size = size
    else: l.shadow_soft_size = size
    if to is not None: o.rotation_euler = (V(at) - V(to)).to_track_quat('Z', 'Y').to_euler()
    return o
w = bpy.data.worlds.new('w'); w.use_nodes = True; bg = w.node_tree.nodes['Background']; sc.world = w; cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.clip_end = 300
if view in ('above', 'side'):
    bg.inputs[0].default_value = (.8, .9, 1, 1); bg.inputs[1].default_value = .7; light('SUN', (0, 0, 60), 2.6, (1, .95, .85), .1, (0, 0, 60) and (8, 14, 35) if view == 'above' else (10, 40, 45)); cam.data.type = 'ORTHO'; cam.data.ortho_scale = 100
    d = V((0, -.22, 1)).normalized() if view == 'above' else V((0, -1, .12)).normalized(); cam.location = V((44, 0, 4)) + d * 120; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); H = int(W * (.86 if view == 'above' else .5))
else:
    bg.inputs[0].default_value = (.25, .55, .62, 1); bg.inputs[1].default_value = .03; p, t, fov = VIEWS[view]; cam.location = p; cam.rotation_euler = (V(p) - V(t)).to_track_quat('Z', 'Y').to_euler(); cam.data.angle = math.radians(fov); H = int(W * 9 / 16)
    so = light('SPOT', (58, -6, 128), 9e6, (1, .9, .68), .35, (44, 0, 28)); so.data.spot_size = 2 * math.atan(4.6 / 101); so.data.spot_blend = .05;      # only through the roof: a sun outside would shine through every joint
    [light('POINT', f + V((0, 0, .25)), 260 * k_, (1, .45, .13), .3 * k_) for f, k_ in fires]; fm = bpy.data.materials.new('flame'); fm.use_nodes = True; n = fm.node_tree; n.nodes.clear(); e_ = n.nodes.new('ShaderNodeEmission'); e_.inputs[0].default_value = (1, .33, .05, 1); e_.inputs[1].default_value = 14; n.links.new(e_.outputs[0], n.nodes.new('ShaderNodeOutputMaterial').inputs[0])      # stand-in flames; the real ones are simulated
    for i, (f, k_) in enumerate(fires):
        for j, (dx, dy, h_) in enumerate(((0, 0, 1.0), (.2, .1, .65), (-.17, .14, .7), (.03, -.2, .55))): bpy.ops.mesh.primitive_cone_add(vertices=7, radius1=.2 * k_, radius2=.01, depth=h_ * k_, location=f + V((dx, dy, h_ / 2 - .42)) * k_, rotation=(.12 * math.sin(i + j), .12 * math.cos(2 * i + j), i)); o = bpy.context.object; o.data.materials.append(fm); o.visible_shadow = False
    [light('POINT', g_, 34 * k_, (.1, .95, .8), .25) for g_, k_ in glows]
    for x, y, z, e in ((24, 0, 27, 1700), (62, 0, 26.5, 2300), (48, 12, 26, 1400), (48, -12, 26, 1400)): light('AREA', (x, y, z), e, (.2, .62, .8), 11, (x, y, 0))
    light('AREA', (56, -28, 3.4), 750, (.2, .85, .8), 12, (56, -28, 0)); light('AREA', (42, 28, 11.4), 1500, (.4, .7, .8), 10, (42, 28, 0)); light('POINT', (84, 0, 6.6), 500, (1, .66, .28), .9)
    for y in (-1.05, 1.05): light('POINT', (64.6, y, 15.7), 60, (.4, 1, .9), .3)
    if FOG > 0:
        me = bpy.data.meshes.new('f'); s = 1; bpy.ops.mesh.primitive_cube_add(size=1, location=(44, -1, 12)); f = bpy.context.object; f.scale = (110, 90, 60); m = bpy.data.materials.new('fog'); m.use_nodes = True; n = m.node_tree; n.nodes.clear(); o_ = n.nodes.new('ShaderNodeOutputMaterial'); v = n.nodes.new('ShaderNodeVolumePrincipled'); v.inputs['Density'].default_value = FOG; v.inputs['Color'].default_value = (.75, .92, .95, 1); v.inputs['Anisotropy'].default_value = .35; n.links.new(v.outputs[0], o_.inputs['Volume']); f.data.materials.append(m)
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = int(SPP); sc.cycles.use_denoising = True; sc.cycles.max_bounces = 5; sc.cycles.transparent_max_bounces = 4; sc.cycles.sample_clamp_indirect = 3; sc.render.threads_mode = 'FIXED'; sc.render.threads = int(TH); sc.view_settings.view_transform = 'AgX' if view not in ('above', 'side') else 'Standard'; sc.render.resolution_x = int(W); sc.render.resolution_y = H; sc.render.filepath = out; print('PIECES', len(bpy.data.objects), 'triangles', sum(len(me.polygons) for q in L['items'] if CUT(q) for me in lib[q['p']])); bpy.ops.render.render(write_still=True)
