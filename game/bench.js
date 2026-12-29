// Benchmark: the same fixed views and the same clock every run, drawn back to back without waiting for the display.
// cpu: JavaScript time to submit a frame. frame: time from the start of one frame until the graphics card has finished it, one frame at a time.
// flow: time per frame with frames queued without waiting; the slower of processor and graphics card sets it.
export const VIEWS = { canoe: [[0, 1.1, 0], 0], left: [[0, 1.1, 0], -75], right: [[0, 1.1, 0], 75], behind: [[0, 1.1, 0], 180], landing: [[3, 3, 25], 14], 'looking back': [[5, 3, 40], 190] };
const median = a => a.sort((x, y) => x - y)[a.length >> 1];
export async function bench(game, { frames = 60, views = Object.keys(VIEWS), warm = 12 } = {}) {
  const { engine, scene, cam } = game, queue = engine._device.queue, loop = engine._activeRenderLoops.slice(), keep = [cam.position.clone(), cam.rotation.clone()], out = {};
  engine.stopRenderLoop(); game.clock.fixed = 1 / 60; const draw = () => { engine.beginFrame(); scene.render(); engine.endFrame(); };
  let bad = 0; const count = () => { bad++; }; engine._device.addEventListener('uncapturederror', count); // a frame the graphics card rejects costs nothing, so its time must not count
  try { for (const v of views) { const [p, deg] = VIEWS[v]; cam.position.set(...p); cam.rotation.set(-Math.atan(96 / 823), deg * Math.PI / 180, 0); game.clock.t = 20;
    for (let i = 0; i < warm; i++) draw(); await queue.onSubmittedWorkDone(); const cpu = [], one = [];
    for (let i = 0; i < frames; i++) { const a = performance.now(); draw(); const b = performance.now(); await queue.onSubmittedWorkDone(); cpu.push(b - a); one.push(performance.now() - a); }
    const a = performance.now(); for (let i = 0; i < frames; i++) draw(); await queue.onSubmittedWorkDone(); const flow = (performance.now() - a) / frames;
    out[v] = { cpu: +median(cpu).toFixed(2), frame: +median(one).toFixed(2), flow: +flow.toFixed(2), meshes: scene.getActiveMeshes().length }; } }
  finally { engine._device.removeEventListener('uncapturederror', count); if (bad) out.ERRORS = bad; game.clock.fixed = 0; cam.position.copyFrom(keep[0]); cam.rotation.copyFrom(keep[1]); for (const f of loop) engine.runRenderLoop(f); }
  return out;
}
