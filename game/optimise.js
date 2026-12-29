// The finished scene, packed for drawing. Nothing in it moves except water, flames, mist and sparks, so:
// 1. every copy of a model becomes a thin instance; copies are grouped by model and by patches of ground CELL metres wide, one draw each
// 2. single pieces that share a material (logs, vines) are merged the same way
// 3. world matrices and materials are frozen
// 4. every pass draws only what it can see: the camera, the depth and blending pass, and the river mirror each cull for themselves
import { rootOf } from './wind.js';
const small = /^(tuft|heads|leaf|card|cap|stem|pad)/;
export function pack(B, scene, { cell = 26, keep = /^(water|sky|far|fall|mist|halo|flame|banks|falls|puffs)$/ } = {}) {
  const before = scene.meshes.length, bakes = new Map(), groups = new Map(), merges = new Map(), old = [], key = p => Math.floor(p.x / cell) + ',' + Math.floor(p.z / cell);
  for (const m of scene.meshes) { if (keep.test(m.name) || !m.isEnabled() || !m.getTotalVertices()) continue; const w = m.computeWorldMatrix(true), at = m.getBoundingInfo().boundingBox.centerWorld;
    if (m.isAnInstance && small.test(m.name)) { const s = m.sourceMesh, k = [s.material.uniqueId, s.meshBlendingTag, s.getVerticesDataKinds().sort().join(), key(at)].join('|'); if (!bakes.has(k)) bakes.set(k, []); bakes.get(k).push([s, w.clone(), m.name, m.sway0 ?? 0]); old.push(m); }
    else if (m.isAnInstance) { const s = m.sourceMesh, k = s.uniqueId + '|' + key(at); if (!groups.has(k)) groups.set(k, { s, list: [], name: m.name }); groups.get(k).list.push(w.clone()); old.push(m); }
    else if (m.isVisible && !m.hasInstances && m.billboardMode === 0 && m.material) { const k = [m.material.uniqueId, m.meshBlendingTag, m.getVerticesDataKinds().sort().join(), key(at)].join('|'); if (!merges.has(k)) merges.set(k, []); merges.get(k).push(m); } }
  const lone = [...merges.values()].filter(l => l.length > 1).map(l => { const tag = l[0].meshBlendingTag, name = l[0].name, m = B.Mesh.MergeMeshes(l, true, true); m.name = name; m.meshBlendingTag = tag; if (name !== 'vine') { const n = m.getVerticesData('normal'); for (let i = 0; i < n.length; i += 3) { const k = 1 / (Math.hypot(n[i], n[i + 1], n[i + 2]) || 1); n[i] *= k; n[i + 1] *= k; n[i + 2] *= k; } m.setVerticesData('normal', n); } return m; });
  const chunks = [...groups.values()].map(({ s, list, name }) => { const m = new B.Mesh(name, scene), src = s.geometry, g = new B.Geometry('chunk ' + m.uniqueId, scene); // its own geometry, as instance buffers live there, but the same vertex data on the graphics card
    const vb = src.getVertexBuffers(); for (const k in vb) if (!/^world\d/.test(k)) g.setVerticesBuffer(vb[k], src.getTotalVertices()); g.setIndexBuffer(src.getIndexBuffer(), src.getTotalVertices(), src.getTotalIndices()); g._extend = src.extend; g.applyToMesh(m); m.setBoundingInfo(new B.BoundingInfo(src.extend.minimum, src.extend.maximum)); m.material = s.material; m.meshBlendingTag = s.meshBlendingTag; m.hasVertexAlpha = s.hasVertexAlpha; m.useVertexColors = s.useVertexColors;
    const data = new Float32Array(16 * list.length); list.forEach((w, i) => w.copyToArray(data, 16 * i)); m.thinInstanceSetBuffer('matrix', data, 16, true); m.thinInstanceRefreshBoundingInfo(true); return m; });
  // grass, leaves, moss, caps: a hundred slightly different small shapes with a dozen materials, so they are baked into one mesh per material and patch
  const baked = [...bakes.values()].map(list => { const P = [], N = [], U = [], K = [], O = [], I = [], a = new B.Vector3(), has = list[0][0].isVerticesDataPresent('color');
    for (const [s, w, , sway] of list) { const up = Math.hypot(w.m[4], w.m[5], w.m[6]), root = rootOf(w.m[12], w.m[13], w.m[14]); const p = s.getVerticesData('position'), n = s.getVerticesData('normal'), u = s.getVerticesData('uv'), c = has && s.getVerticesData('color'), b = P.length / 3; for (const i of s.getIndices()) I.push(b + i); for (const q of u) U.push(q); if (c) for (const q of c) K.push(q);
      for (let i = 0; i < p.length; i += 3) { B.Vector3.TransformCoordinatesFromFloatsToRef(p[i], p[i + 1], p[i + 2], w, a); P.push(a.x, a.y, a.z); B.Vector3.TransformNormalFromFloatsToRef(n[i], n[i + 1], n[i + 2], w, a); a.normalize(); const l = Math.hypot(n[i], n[i + 1], n[i + 2]), h = l > 5 ? 6 : 1, f = Math.max(l - h, 0) * up + sway, q = f > .003 ? h + f : 1; N.push(a.x * q, a.y * q, a.z * q); O.push(...root); } } // the length of a normal says how far the wind may push that point: see wind.js
    const [s, , name] = list[0], m = new B.Mesh(name, scene), d = new B.VertexData(); d.positions = P; d.normals = N; d.uvs = U; d.uvs2 = O; d.indices = I; if (has) d.colors = K; d.applyToMesh(m); m.material = s.material; m.meshBlendingTag = s.meshBlendingTag; m.hasVertexAlpha = s.hasVertexAlpha; return m; });
  for (const m of old.reverse()) m.dispose(); // children after parents were added, so back to front
  for (const m of scene.meshes) if (m.billboardMode === 0 && m.name !== 'sky') { m.computeWorldMatrix(true); m.freezeWorldMatrix(); m.doNotSyncBoundingInfo = true; m.isPickable = false; }
  // a lamp only lights the chunks it can reach, so most pixels pay for two or three lights instead of ten
  for (const l of scene.lights) if (l instanceof B.PointLight) l.includedOnlyMeshes = scene.meshes.filter(m => { if (!m.getTotalVertices()) return false; const b = m.getBoundingInfo().boundingBox, c = B.Vector3.Clamp(l.position, b.minimumWorld, b.maximumWorld); return B.Vector3.Distance(c, l.position) < l.range; });
  return { before, after: scene.meshes.filter(m => m.isVisible && m.isEnabled()).length, copies: old.length, chunks: chunks.length, baked: baked.length, merged: lone.length };
}
// Lists for passes with their own set of meshes, culled against the camera, or against its reflection in the water.
export function cullPass(B, target, cam, { mirror = false, near = null } = {}) {
  const planes = Array.from({ length: 6 }, () => new B.Plane(0, 0, 0, 0)), out = []; let frame = -1;
  target.getCustomRenderList = (_, list) => { const f = cam.getScene().getFrameId(); if (f === frame) return out; frame = f; out.length = 0; cam.computeWorldMatrix(); cam.getViewMatrix(); B.Frustum.GetPlanesToRef(cam.getTransformationMatrix(), planes);
    for (const m of list) { if (m.name === 'sky') { out.push(m); continue; } const b = m.getBoundingInfo().boundingSphere, c = b.centerWorld, r = b.radiusWorld, y = mirror ? -c.y : c.y; if (mirror && c.y + r < 0) continue; let ok = true; for (const p of planes) if (p.normal.x * c.x + p.normal.y * y + p.normal.z * c.z + p.d < -r) { ok = false; break; } if (ok && (!near || near(m, c, r))) out.push(m); }
    return out; };
}
export function freeze(B, scene, live) { // materials whose colours and textures no longer change
  let n = 0; for (const m of scene.materials) if (m instanceof B.StandardMaterial && !live.includes(m)) { m.freeze(); n++; }
  scene.skipPointerMovePicking = true; scene.setRenderingOrder(0, B.RenderingGroup.frontToBackSortCompare, B.RenderingGroup.frontToBackSortCompare); return n;
}
