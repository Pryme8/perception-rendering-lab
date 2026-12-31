"""Where the filler blocks can be seen from outside.  blender -b model.blend -P who_shows.py -- [mesh name part, default core]"""
import bpy, math, sys, collections
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
import bmesh
allb = bmesh.new(); tag = []; 
for o in bpy.data.objects:
    if o.type == 'MESH': n = len(allb.faces); allb.from_mesh(o.data); allb.faces.ensure_lookup_table(); tag += [o.name] * (len(allb.faces) - n)
t = BVHTree.FromBMesh(allb); step = .06
for name, d, r, c in (('front', V((0, -1, 0)), V((1, 0, 0)), V((0, 0, 10))), ('back', V((0, 1, 0)), V((-1, 0, 0)), V((0, 0, 10))), ('left', V((-1, 0, 0)), V((0, -1, 0)), V((0, -2, 10))), ('right', V((1, 0, 0)), V((0, 1, 0)), V((0, -2, 10)))):
    seen = collections.Counter(); tot = hit = 0
    for i in range(-150, 150):
        for j in range(-172, 172):
            p, n, k, _ = t.ray_cast(c + r * (i * step) + V((0, 0, j * step)) + d * 50, -d)
            if k is None: continue
            tot += 1
            if 'core' in tag[k]: hit += 1; seen[(round((p - c).dot(r)), round(p.z))] += 1
    print('SEEN', name, f'{100 * hit / tot:.2f}% of the picture is filler; most at (across, height):', [(k, round(v * step * step, 2)) for k, v in seen.most_common(9)])
