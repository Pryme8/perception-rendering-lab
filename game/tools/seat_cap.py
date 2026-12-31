"""Lowers the top of a finished piece onto what carries it, where rounded edges left a slit to see through. Paint untouched.
python seat_cap.py folder height drop      everything above height (metres) comes down by drop: painted.glb, level-1.glb, level-2.glb, blocks.npz"""
import sys, json, struct, os, numpy as np
d, height, drop = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
for f in [os.path.join(d, n + '.glb') for n in ('painted', 'level-1', 'level-2')]:
    if not os.path.exists(f): continue
    raw = open(f, 'rb').read(); n = struct.unpack_from('<I', raw, 12)[0]; J = json.loads(raw[20:20 + n]); B = bytearray(raw[28 + n:]); moved = 0
    for i in {p['attributes']['POSITION'] for m in J['meshes'] for p in m['primitives']}:
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; assert v.get('byteStride', 12) == 12 and a['componentType'] == 5126; o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        P = np.frombuffer(B, '<f4', a['count'] * 3, o).reshape(-1, 3).copy(); up = P[:, 1] > height; P[up, 1] -= drop; moved += up.sum(); B[o:o + P.nbytes] = P.tobytes(); a['min'], a['max'] = P.min(0).tolist(), P.max(0).tolist()
    t = json.dumps(J, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4); open(f, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(t) + len(B), len(t), 0x4E4F534A) + t + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); print(f, moved, 'corners moved')
f = os.path.join(d, 'blocks.npz')
if os.path.exists(f): B = dict(np.load(f)); v = B['v'].copy(); up = v[:, 2] > height; v[up, 2] -= drop; B['v'] = v; np.savez_compressed(f, **B); print(f, up.sum(), 'corners moved')
