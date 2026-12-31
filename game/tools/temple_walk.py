"""Walks the player's route through the laid-out temple and reports where a person could not go.  blender -b -P temple_walk.py
A person is .7 m wide and 1.8 m tall and can step .45 m."""
import bpy, sys, os, json, math
from mathutils import Vector as V, Matrix as M
T = os.path.dirname(os.path.abspath(__file__)); src = open(T + '/temple_look.py', encoding='utf8').read(); sys.argv = ['x', '--', 'balcony', 'x']; exec(src[:src.index('def plane(')].replace('__file__', repr(T + '/temple_look.py')))
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); ray = lambda p, d, l: sc.ray_cast(dg, V(p), V(d), distance=l)
ROUTES = {'passage to balcony': [(1, -2.1, 12), (14, -2, 12), (18, -2, 12)], 'balcony to dock': [(18, -2, 12), (18.5, -10, 12), (19, -16, 12), (40.6, -16, 0), (44, -14, 0)], 'dock to island': [(44, -14, 0), (46, -11.5, 0), (46, -6.3, 0), (47, -5.2, 0)], 'island to wheel works': [(47, -5.2, 0), (48.8, -1.4, 0), (48.6, 2, 0), (46.6, 5, 0), (46, 6.5, 0), (46, 22, 0), (42, 27, 0)], 'island to the god': [(47, -5.2, 0), (49.2, -2, 0), (49.6, 0, 0), (57.4, 0, 0), (62, 0, 0), (70.6, 0, 0)], 'behind the sun door': [(75.0, 0, 0), (82, 0, 0), (82.4, -2.6, 0), (87, -2.4, 0)], 'god to sunken columns': [(57.6, 0, 0), (57.6, -9.5, 0), (62, -13, 0), (62, -15, 0), (62, -21.5, 0), (62, -29.4, -4), (62.8, -36, -4)]}
bad_all = 0
for name, P in ROUTES.items():
    z = P[0][2]; bad = []; n = 0; steep = 0
    for a, b in zip(P, P[1:]):
        L_ = math.dist(a[:2], b[:2]); k = max(1, int(L_ / .2))
        for i in range(k + 1):
            x, y = a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k; n += 1; H = [h for h in (ray((x + dx, y + dy, z + 1.1), (0, 0, -1), 3) for dx, dy in ((0, 0), (.14, .05), (-.14, -.05), (.05, -.14), (-.05, .14))) if h[0]]; h = max(H, key=lambda q: q[1].z) if H else None      # a foot, not a needle: joints between slabs do not count
            if not H: bad.append(f'no floor at {x:.1f}, {y:.1f}'); continue
            g = h[1].z
            if abs(g - z) > .45: bad.append(f'step of {g - z:+.2f} at {x:.1f}, {y:.1f} ({h[4].name})')
            steep = max(steep, abs(g - z)); z = g; up = ray((x, y, g + .5), (0, 0, 1), 1.35)
            if up[0]: bad.append(f'headroom {up[1].z - g:.1f} at {x:.1f}, {y:.1f} ({up[4].name})')
            for q in range(8):
                for e in (.6, 1.3): w = ray((x, y, g + e), (math.cos(q * math.pi / 4), math.sin(q * math.pi / 4), 0), .35)
                if w[0]: bad.append(f'too tight at {x:.1f}, {y:.1f} ({w[4].name})'); break
    seen = []; [seen.append(s) for s in bad if s.split(' at ')[0] + s.split('(')[-1] not in [t.split(' at ')[0] + t.split('(')[-1] for t in seen]]; bad_all += len(bad); print('WALK', name + ':', n, 'steps,', 'clear' if not bad else f'{len(bad)} problems: ' + '; '.join(seen[:5]), f'; highest step {steep:.2f} m')
print('WALK total problems', bad_all)
