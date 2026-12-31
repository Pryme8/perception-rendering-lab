"""Scores a piece's own trimmed blocks with the same ruler, and says where its triangles go."""
import bpy, sys, collections, numpy as np
O = sys.argv[-1]; c = collections.Counter(); n = 0
for o in bpy.data.objects:
    if o.type == 'MESH':
        import bmesh; b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); seen = set()
        for f in b.faces:
            if f in seen: continue
            st = [f]; seen.add(f); g = []
            while st:
                x = st.pop(); g.append(x)
                for e in x.edges:
                    for y in e.link_faces:
                        if y not in seen: seen.add(y); st.append(y)
            vs = [v.co for q in g for v in q.verts]; d = sorted(max(v[i] for v in vs) - min(v[i] for v in vs) for i in range(3)); c['spiral bars' if d[0] < .26 and d[1] < .26 else 'stones'] += len(g); c['(count) ' + ('spiral bars' if d[0] < .26 and d[1] < .26 else 'stones')] += 1
print('GOES', dict(c))
