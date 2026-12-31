// The bronze mirrors on the island and on the raft. Each does two things a painted one would not:
//   it shows the room: the hall is drawn once more from the place behind the mirror from which the eye would see it straight, through a window that fits the disc
//   exactly, so every pixel of that picture lands on the disc; the hammered bumps of the bronze bend it a little (light.js, kind glass);
//   it sends the sunbeam on: light.js bends the rays at the discs (the way they take is worked out in beams.js), and here it is measured how far each part of a bent beam gets.
import { SUN } from './place.js';
export const GRID = 64; const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** beams: beams.js, which knows how both mirrors stand. put: the model of the island's mirror; the raft moves its own. */
export function createGlass(B, scene, cam, { beams, put, solid, light, lv }) {
  let version = -1; const api = { on: true, seen: false, beams, get at() { return beams.one.at; }, get left() { return S2[0].left + S2[1].left; } }, S2 = [0, 1].map(() => ({ left: 0, next: 0, key: '' }));
  // 41 is coprime to 64 x 64, so a half finished round already covers the whole disc
  const trace = (k, many) => { const m = k ? beams.two : beams.one, into = k ? beams.out[0] : SUN.dir, out = beams.out[k], far = (k ? light.glass2 : light.glass).far, s = S2[k], lit = dot(into, m.n) < -.02; for (let q = Math.min(many, s.left); q > 0; q--) { const c = s.next = (s.next + 41 * 37) % (GRID * GRID), i = c % GRID, j = (c - i) / GRID, u = ((i + .5) / GRID * 2 - 1) * m.r, v = ((j + .5) / GRID * 2 - 1) * m.r, o = [0, 1, 2].map(a => m.at[a] + m.right[a] * u + m.up[a] * v + out[a] * .1); far[c] = !lit || u * u + v * v > 1.08 * m.r * m.r ? 0 : .1 + solid.ray(...o, ...out, 90); s.left--; } };
  // where a mirror has moved its beam is followed anew, a part each frame
  const follow = rays => { if (beams.version !== version) version = beams.version, put.move(B.Matrix.FromArray(beams.m)); for (const k of [0, 1]) { const m = k ? beams.two : beams.one, on = k ? beams.meets > 0 : !beams.drowned, key = on + [...m.at, ...m.n, ...beams.out[k]].map(v => v.toFixed(5)).join(), g = k ? light.glass2 : light.glass; if (key !== S2[k].key) { S2[k].key = key; S2[k].left = on ? GRID * GRID : 0; g.at = [...m.at, on ? m.r : 0]; g.n = [...m.n, .92]; g.right = m.right; } if (S2[k].left) trace(k, rays); } };
  // the view through the disc
  const SIZE = 512, rt = new B.RenderTargetTexture('looking', SIZE, scene, { type: B.Constants.TEXTURETYPE_HALF_FLOAT, generateDepthBuffer: true, generateMipMaps: true, samplingMode: 3 }), eye2 = new B.FreeCamera('looking', B.Vector3.Zero(), scene, false), P = new B.Matrix(); rt.wrapU = rt.wrapV = 0; rt.activeCamera = eye2; rt.renderList = []; eye2.minZ = .1; light.looking = rt; rt.refreshRate = 1; let listed = false;
  api.step = (rays = 700) => { follow(rays); const e = cam.globalPosition, ahead = cam.getForwardRay(1).direction; let m = null, d, high, far; // the nearer one of those that can be seen
    if (api.on) for (const q of [beams.one, beams.two]) { const v = [e.x, e.y, e.z].map((a, i) => a - q.at[i]), h = dot(v, q.n), l = Math.hypot(...v); if (h > .05 && l < 22 && -(v[0] * ahead.x + v[1] * ahead.y + v[2] * ahead.z) > -.2 * l && (!m || l < far)) m = q, d = v, high = h, far = l; } api.seen = !!m; if (m) light.looked = { at: [...m.at, m.r], n: m.n, right: m.right };
    if (api.seen !== listed) { listed = api.seen; if (listed) scene.customRenderTargets.push(rt); else scene.customRenderTargets.splice(scene.customRenderTargets.indexOf(rt), 1); lv.also = listed ? eye2 : null; } light.glass.look = listed ? 1 : 0; if (!listed) return;
    // the eye behind the mirror, looking out through the disc; its right hand is the mirror's left
    const { at, n, up, right } = m, E = d.map((v, i) => at[i] + v - 2 * high * n[i]), R = right.map(v => -v), q = at.map((v, i) => v - E[i]), x = dot(q, R), y = dot(q, up), S = m.r / .97, f = 130, near = high, l = x - S, r = x + S, b = y - S, t = y + S; eye2.position.fromArray(E); eye2.upVector.fromArray(up); eye2.setTarget(new B.Vector3(E[0] + n[0], E[1] + n[1], E[2] + n[2])); eye2.computeWorldMatrix(true);
    B.Matrix.FromValuesToRef(2 * near / (r - l), 0, 0, 0, 0, 2 * near / (t - b), 0, 0, (r + l) / (r - l), (t + b) / (t - b), f / (near - f), -1, 0, 0, near * f / (near - f), 0, P); eye2.freezeProjectionMatrix(P); };
  api.list = meshes => { rt.renderList = meshes; }; api.rt = rt; api.follow = follow; follow(GRID * GRID); return api;
}
