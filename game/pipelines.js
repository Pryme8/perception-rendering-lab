// Babylon asks for each drawing program (render pipeline) at the moment of its first draw, and the browser then builds them one after another while
// everything waits: 6.5 s for this scene, with the loading fire frozen. Here a few unseen frames are recorded first, from every place, in which each new
// program is only noted down and its draws are left out. Then the programs on the list are built side by side in the background.
export async function prepare(game, places, lanes = 4) { // lanes: how many are built at the same time; more would starve the thread that shows the loading fire
  const { engine, scene, cam } = game, dev = engine._device, make = dev.createRenderPipeline.bind(dev), t0 = performance.now(), since = () => Math.round(performance.now() - t0), found = [], out = { n: 0, failed: 0, frames: [] }, idle = new WeakSet(), undo = [];
  for (const T of [GPURenderPassEncoder, GPURenderBundleEncoder]) { const P = T.prototype, set = P.setPipeline;
    if (!set.swaps) { P.setPipeline = function (p) { if (p instanceof GPURenderPipeline) set.call(this, p); else if (p.real) set.call(this, p.real); else p.skip(this); }; P.setPipeline.swaps = true; }
    const own = P.setPipeline; P.setPipeline = function (p) { idle.delete(this); own.call(this, p); }; undo.push(() => P.setPipeline = own);
    for (const k of ['draw', 'drawIndexed', 'drawIndirect', 'drawIndexedIndirect']) { const f = P[k]; P[k] = function (...a) { if (!idle.has(this)) f.apply(this, a); }; undo.push(() => P[k] = f); } }
  dev.createRenderPipeline = d => { const p = { label: d.label, skip: e => idle.add(e) }; found.push([p, d]); return p; };
  const keep = [cam.position.clone(), cam.rotation.clone()], fixed = game.clock.fixed;
  try { game.clock.fixed = 1e-6; for (const p of [null, ...places]) { if (p) { cam.position.set(...p.at); if (p.to) cam.setTarget(new BABYLON.Vector3(...p.to)); else cam.rotation.set(-p.up, p.deg * Math.PI / 180, 0); } engine.beginFrame(); scene.render(); engine.endFrame(); const a = since(); await dev.queue.onSubmittedWorkDone(); out.frames.push([a, since(), found.length]); } }
  finally { game.clock.fixed = fixed; cam.position.copyFrom(keep[0]); cam.rotation.copyFrom(keep[1]); delete dev.createRenderPipeline; for (const f of undo) f(); }
  out.drawn = since(); const queue = found.slice(); await Promise.all(Array.from({ length: lanes }, async () => { while (queue.length) { const [p, d] = queue.shift(); try { p.real = await dev.createRenderPipelineAsync(d); } catch { out.failed++; p.real = make(d); } } })); out.n = found.length; out.ms = since(); return out;
}
