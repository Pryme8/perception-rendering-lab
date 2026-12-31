"""What a body can bump into: every stone of every temple piece as a convex shape (its flat sides and its corners), roots and boulders as balls.
python temple_solid.py concept/temple     writes solid.bin: a json header {pieces: {name: {hulls: [[planes, corners] ...], balls: n}}} and then the numbers. y is up."""
import sys, os, json, struct, glob, numpy as np, trimesh
from scipy.spatial import ConvexHull
C = sys.argv[1]; K = C + '/shapes/'; WHOLE = {'jar', 'fire-bowl', 'valve-wheel', 'scale-beam', 'gear-bronze', 'gear-peg', 'gear-sun', 'mirror', 'mirror-stand', 'sun-door', 'wheel', 'gate'}      # one shape for the whole piece
up = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1); data = []; head = {}; total = [0, 0]
def hull(v):
    h = ConvexHull(v, qhull_options='QJ Pp'); out = []
    for e in h.equations:
        if not any(e[:3] @ o[:3] > .9994 for o in out): out.append(e.copy())      # sides within 2 degrees count as one
    n = np.array(out); n[:, 3] = -(v @ n[:, :3].T).max(0); c = v[h.vertices]; data.extend([n.astype('f4').ravel(), c.astype('f4').ravel()]); total[0] += 1; total[1] += len(n); return [len(n), len(c)]
def balls(v, cell, r):
    q = np.floor(v / cell).astype(int); _, i = np.unique(q, axis=0, return_inverse=True); i = i.ravel(); n = np.bincount(i); c = np.stack([np.bincount(i, v[:, k]) / n for k in range(3)], 1); data.append(np.concatenate([c, np.full((len(c), 1), r)], 1).astype('f4').ravel()); return len(c)
for f in sorted(glob.glob(K + 'kit/*/blocks.npz')):
    p = os.path.basename(os.path.dirname(f)); B = np.load(f); v = up(B['v'].astype(float)); P = [i for i in range(len(B['kind'])) if B['kind'][i] != 'carve']; H = [v] if p in WHOLE or p.startswith('cog-') else [v[B['part'] == i] for i in P]
    if p == 'raft': k = np.where(B['kind'][B['part']] == 'round', 0, np.where(v[:, 2] > .9, 1, np.where(v[:, 2] < -.9, 2, 3))); H = [v[k == i] for i in range(4)]      # logs, two beams, the stone in the middle
    head[p] = dict(hulls=[hull(h) for h in H if np.ptp(h, 0).max() > .12], balls=0)
m = trimesh.load(K + 'view-stones.glb', force='mesh', process=False); m.merge_vertices(merge_tex=True, merge_norm=True); head['GOD'] = dict(balls=0, hulls=[hull(m.vertices[np.unique(m.faces[c])]) for c in trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces))) if len(c) > 5 and np.ptp(m.vertices[np.unique(m.faces[c])], 0).max() > .3])
for f in sorted(glob.glob(K + 'grown/*/painted.glb')):
    p = os.path.basename(os.path.dirname(f)); 
    if p.startswith(('vine', 'root-hang', 'fern', 'broadleaf', 'mushroom')): continue
    m = trimesh.load(f, force='mesh', process=False); n = 60000 if p.startswith('root') else 4000; v = np.asarray(trimesh.sample.sample_surface(m, n, seed=1)[0])
    head[p] = dict(hulls=[hull(v)], balls=0) if not p.startswith('root') else dict(hulls=[], balls=balls(v, .34, .17))
    if p in ('shrooms-tall', 'shrooms-wide'): head[p + '-rock'] = dict(hulls=[hull(v)], balls=0)
j = json.dumps(dict(pieces=head)).encode(); j += b' ' * (-len(j) % 4); open(C + '/solid.bin', 'wb').write(struct.pack('<I', len(j)) + j + np.concatenate(data).tobytes()); print(len(head), 'pieces,', total[0], 'convex shapes,', total[1], 'sides,', sum(h['balls'] for h in head.values()), 'balls,', os.path.getsize(C + '/solid.bin') // 1024, 'KB')
