"""The rain god's eyes: two bronze rings and two balls that can turn. Used inside Blender (z up, front at -y), sizes in carve units."""
import bpy, math
X, Y, FACE, R = .172, .455, .17, .098
def lathe(name, prof, n):
    v = [(r * math.cos(2 * math.pi * i / n), -d, r * math.sin(2 * math.pi * i / n)) for i in range(n) for r, d in prof]; k = len(prof)
    f = [(i * k + j, i * k + (j + 1) % k, ((i + 1) % n) * k + (j + 1) % k, ((i + 1) % n) * k + j) for i in range(n) for j in range(k)]
    m = bpy.data.meshes.new(name); m.from_pydata(v, [], [q[::-1] for q in f]); return m
def ball(name, r, n, m):
    v = [(0, -r, 0)] + [(r * math.sin(math.pi * j / m) * math.cos(2 * math.pi * i / n), -r * math.cos(math.pi * j / m), r * math.sin(math.pi * j / m) * math.sin(2 * math.pi * i / n)) for j in range(1, m) for i in range(n)] + [(0, r, 0)]; e = len(v) - 1
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [(1 + (j - 1) * n + i, 1 + j * n + i, 1 + j * n + (i + 1) % n, 1 + (j - 1) * n + (i + 1) % n) for j in range(1, m - 1) for i in range(n)] + [(e, 1 + (m - 2) * n + (i + 1) % n, 1 + (m - 2) * n + i) for i in range(n)]
    k = bpy.data.meshes.new(name); k.from_pydata(v, [], f); return k
def make(scale, off):
    """scale and off turn carve units into the model's own: p * scale + off."""
    out = []; ring = lathe('eye-ring', [(.070, -.030), (.070, .060), (.080, .082), (.104, .082), (.122, .052), (.122, .024), (R, .012), (R - .002, -.030)], 28); orb = ball('eye', .070, 20, 12)
    for s, side in ((-1, 'left'), (1, 'right')):
        for me, nm, d in ((ring, 'ring', FACE), (orb, 'eye', FACE + .012)):
            o = bpy.data.objects.new(f'{nm}-{side}', me); o.location = (s * X * scale + off[0], -d * scale + off[1], Y * scale + off[2]); o.scale = (scale,) * 3; bpy.context.scene.collection.objects.link(o); [setattr(p, 'use_smooth', True) for p in me.polygons]; me.update(); out.append(o)
    bpy.context.view_layer.update(); return out
