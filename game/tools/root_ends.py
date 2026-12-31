"""Bends the sawn-off ends of the balcony's roots down between the floor stones, so that they grow up out of a joint.  python root_ends.py concept/temple/shapes/grown/root-balcony
Works on the finished models (paint, bumps and light do not change). Keeps the first version beside each as *.glb.flat and always starts from it."""
import sys, os, json, shutil, struct, numpy as np
ENDS = ((17.35, 1.1, 1.5, 1.15), (18.1, 2.45, .75, .55), (18.35, -.45, .85, .5), (20.15, 3.55, .55, 1.0), (19.9, -6.8, .9, .75), (20.4, -11.2, .8, .6))      # plan x, y, how far the bend reaches, how deep it goes
for d in (sys.argv[1], sys.argv[1] + '/bare'):
    for n in ('painted', 'level-1', 'level-2'):
        f = f'{d}/{n}.glb'
        if not os.path.exists(f): continue
        if not os.path.exists(f + '.flat'): shutil.copy(f, f + '.flat')
        b = bytearray(open(f + '.flat', 'rb').read()); m = struct.unpack('<I', b[12:16])[0]; J = json.loads(bytes(b[20:20 + m])); A = J['accessors'][J['meshes'][0]['primitives'][0]['attributes']['POSITION']]; v = J['bufferViews'][A['bufferView']]; o = 28 + m + v.get('byteOffset', 0) + A.get('byteOffset', 0); P = np.frombuffer(b, 'f4', A['count'] * 3, o).reshape(-1, 3).copy(); x, y, z = P[:, 0], -P[:, 2], P[:, 1]; on = (z > 11.7) & (x < 21.0); dz = np.zeros(len(P))
        for cx, cy, L, D in ENDS: t = np.clip(1 - np.hypot(x - cx, y - cy) / L, 0, 1); dz = np.maximum(dz, D * np.minimum(t * 1.5, 1) ** 1.6)
        fine = np.clip((18.9 - x) / .4, 0, 1) ** 2 * .22 * ~((y > .5) & (y < 2.9)); dz = np.maximum(dz, fine) * on; P[:, 1] -= dz; b[o:o + P.nbytes] = P.astype('f4').tobytes(); A['min'], A['max'] = P.min(0).tolist(), P.max(0).tolist(); j = json.dumps(J, separators=(',', ':')).encode()
        if len(j) <= m: b[20:20 + m] = j + b' ' * (m - len(j))
        open(f, 'wb').write(b); print(f[-30:], 'moved', int((dz > .01).sum()), 'of', len(P))
