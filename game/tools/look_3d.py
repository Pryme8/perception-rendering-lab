"""Grey pictures of a mesh from the front, front-left, side and back, to judge a shape.  python look_3d.py in.glb out.png"""
import sys, numpy as np, trimesh
from scipy import ndimage as nd
from PIL import Image
m = trimesh.load(sys.argv[1], force='mesh'); S = 560; v = m.vertices - m.bounds.mean(0); v = v / np.abs(v).max() * .9; m = trimesh.Trimesh(v, m.faces, process=False)
p, f = trimesh.sample.sample_surface(m, 4_000_000, seed=1); n = m.face_normals[f]; out = []
for a in (0, 40, 90, 180):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); q, k = p @ R.T, n @ R.T   # y up, +z to the viewer
    x = ((q[:, 0] * .5 + .5) * S).astype(int).clip(0, S - 1); y = ((.5 - q[:, 1] * .5) * S).astype(int).clip(0, S - 1); o = np.argsort(q[:, 2]); g = np.full((S, S), 40.); l = np.array([.45, .65, .6]); l /= np.linalg.norm(l)
    g[:] = -1; g[y[o], x[o]] = 60 + 180 * np.clip(k[o] @ l, 0, 1) + 15 * k[o, 1]; m2 = nd.binary_closing(g >= 0, iterations=2); ix = nd.distance_transform_edt(g < 0, return_distances=False, return_indices=True); g = np.where(m2, g[ix[0], ix[1]], 40.); out.append(nd.median_filter(g, 3))
Image.fromarray(np.hstack(out).clip(0, 255).astype('uint8')).save(sys.argv[2])
