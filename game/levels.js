// Detail levels that swap without a pop.
// Babylon's own addLODLevel changes a mesh in a single frame. Here a piece that changes level is drawn twice for a third of a second: the old
// one gives up its pixels in a fine fixed pattern and the new one takes exactly those pixels, so there is never a hole and never a jump.
// A level is used from the distance where its measured error (from tools/one_skin.py) is smaller than `pixels` on this screen.
//
//   const lv = createLevels(BABYLON, scene, { pixels: 1 });
//   lv.kind('column', [{ mesh: m0, error: 0 }, { mesh: m1, error: .005 }, { mesh: m2, error: .012 }]);      errors in metres, biggest level first
//   const c = lv.place('column', worldMatrix);      c.move(matrix), c.remove()
//   scene.onBeforeRenderObservable.add(() => lv.update(camera, seconds));
// Every level of a kind is one draw with thin instances. Works with StandardMaterial and PBRMaterial on WebGL and WebGPU.
const GLSL = `
float lodPattern(vec2 p) { return fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715)))); }
`, WGSL = `
fn lodPattern(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(floor(p), vec2f(0.06711056, 0.00583715)))); }
`;
export function createLevels(B, scene, { pixels = 1, seconds = .35, slack = .12, cull = false, margin = 1.5 } = {}) {
  class Fade extends B.MaterialPluginBase { // instance value: 0 whole; f > 0 arriving, keeps the pixels below f; f < 0 leaving, keeps those above -f
    constructor(m) { super(m, 'LevelFade', 90, { LEVELFADE: false }); this._enable(true); }
    getClassName() { return 'LevelFade'; } isCompatible() { return true; } prepareDefines(d) { d.LEVELFADE = true; } getAttributes(a) { a.push('levelFade'); }
    getCustomCode(type, lang) { const w = lang === B.ShaderLanguage.WGSL; return type === 'vertex'
      ? { CUSTOM_VERTEX_DEFINITIONS: w ? 'attribute levelFade: f32; flat varying vLevelFade: f32;' : 'attribute float levelFade; flat out float vLevelFade;', CUSTOM_VERTEX_MAIN_BEGIN: w ? 'vertexOutputs.vLevelFade = vertexInputs.levelFade;' : 'vLevelFade = levelFade;' }
      : { CUSTOM_FRAGMENT_DEFINITIONS: w ? 'flat varying vLevelFade: f32;' + WGSL : 'flat in float vLevelFade;' + GLSL, CUSTOM_FRAGMENT_MAIN_BEGIN: w
        ? 'if (fragmentInputs.vLevelFade != 0.0) { let q = lodPattern(fragmentInputs.position.xy); if ((fragmentInputs.vLevelFade > 0.0 && q >= fragmentInputs.vLevelFade) || (fragmentInputs.vLevelFade < 0.0 && q < -fragmentInputs.vLevelFade)) { discard; } }'
        : 'if (vLevelFade != 0.0) { float q = lodPattern(gl_FragCoord.xy); if ((vLevelFade > 0.0 && q >= vLevelFade) || (vLevelFade < 0.0 && q < -vLevelFade)) discard; }' }; }
  }
  const kinds = new Map(), faded = new Set(), c = new B.Vector3(), api = { pixels, seconds, kinds, stats: { triangles: 0, full: 0, fading: 0, drawn: 0 }, hard: false };
  const room = (l, n) => { if (l.room >= n) return; l.room = Math.max(16, n * 2); l.mat = new Float32Array(16 * l.room); l.fade = new Float32Array(l.room); l.mesh.thinInstanceSetBuffer('matrix', l.mat, 16, false); l.mesh.thinInstanceSetBuffer('levelFade', l.fade, 1, false); };
  api.kind = (name, levels) => {
    const L = levels.map(({ mesh, error }) => { mesh.computeWorldMatrix(true); mesh.bakeCurrentTransformIntoVertices(); mesh.parent = null; if (!faded.has(mesh.material)) { faded.add(mesh.material); new Fade(mesh.material); } mesh.alwaysSelectAsActiveMesh = true; mesh.isPickable = false; mesh.setEnabled(false); return { mesh, error, room: 0, n: 0, tris: mesh.getTotalIndices() / 3 }; });
    const b = L[0].mesh.getBoundingInfo().boundingSphere; kinds.set(name, { levels: L, mid: b.center.clone(), rad: b.radius, list: [] }); };
  api.place = (name, matrix) => { const k = kinds.get(name), p = { k, on: -1, was: -1, t: 1 }; p.move = m => { p.m = m.clone(); B.Vector3.TransformCoordinatesToRef(k.mid, p.m, c); p.at = c.clone(); const v = p.m.m; p.s = Math.max(Math.hypot(v[0], v[1], v[2]), Math.hypot(v[4], v[5], v[6]), Math.hypot(v[8], v[9], v[10])); /* its longest side: a stretched beam is as big as it is long */ }; p.remove = () => { const i = k.list.indexOf(p); if (i >= 0) k.list.splice(i, 1); }; p.move(matrix); k.list.push(p); return p; };
  // the distance from which a level's error is below `pixels`, measured from the near side of the piece
  api.from = (name, i, cam, scale = 1) => kinds.get(name).levels[i].error * scale * scene.getEngine().getRenderHeight() / (2 * Math.tan(cam.fov / 2) * api.pixels);
  const wish = (p, eye, k) => { const d = Math.max(B.Vector3.Distance(eye, p.at) - p.k.rad * p.s, .01); let i = 0; p.k.levels.forEach((l, j) => { const from = l.error * p.s * k; if (d >= from * (j > p.on ? 1 + slack : 1)) i = j; }); return i; }; // a little slack, so a piece on the border does not flip back and forth
  api.update = (cam, dt) => {
    const k = scene.getEngine().getRenderHeight() / (2 * Math.tan(cam.fov / 2) * api.pixels), eye = cam.globalPosition, S = api.stats; S.triangles = S.full = S.fading = S.drawn = 0; const planes = cull && !api.all ? [cam, api.also].filter(Boolean).map(c => B.Frustum.GetPlanes(c.getViewMatrix(true).multiply(c.getProjectionMatrix(true)))) : null; // api.also: a second view, such as the one in a mirror
    // this frame's view, not the last one's, and `margin` metres wider, so nothing arrives late when one turns quickly
    for (const q of kinds.values()) { for (const l of q.levels) l.n = 0;
      const add = (p, i, f) => { const l = q.levels[i]; room(l, q.list.length); p.m.copyToArray(l.mat, 16 * l.n); l.fade[l.n++] = f; };
      for (const p of q.list) { const w = api.force === undefined ? wish(p, eye, k) : Math.min(api.force, q.levels.length - 1); if (p.on < 0) p.on = w; // first sight: no fade
        if (p.t < 1) { p.t = Math.min(1, p.t + dt / api.seconds); if (p.t >= 1) p.was = -1; }
        if (p.t >= 1 && w !== p.on) { if (api.hard) p.on = w; else { p.was = p.on; p.on = w; p.t = 0; } }
        if (planes && planes.every(v => v.some(h => h.dotCoordinate(p.at) < -q.rad * p.s - margin))) continue; S.full += q.levels[0].tris;
        if (p.was >= 0) { const f = Math.max(p.t * p.t * (3 - 2 * p.t), 1e-4); add(p, p.on, f); add(p, p.was, -f); S.fading++; } else add(p, p.on, 0); }
      for (const l of q.levels) { l.mesh.setEnabled(l.n > 0); if (!l.n) continue; l.mesh.thinInstanceCount = l.n; l.mesh.thinInstanceBufferUpdated('matrix'); l.mesh.thinInstanceBufferUpdated('levelFade'); S.triangles += l.n * l.tris; S.drawn += l.n; } } };
  return api;
}
