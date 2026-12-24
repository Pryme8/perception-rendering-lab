// Records what a demo's canvas shows, in real time, and sends the clip to recv.mjs.
// Load it in a demo page (it is injected for a recording session; the demos do not include it), then:
//   await rec('show-orbit', 8, t => { ...move the camera or a slider; t runs 0..1... })
// The clip is the canvas only: no control panel, no cursor. Speeds on screen are real, because nothing is slowed down.
window.rec = async (name, seconds, drive, fps = 30, mbit = 24) => {
  const canvas = document.querySelector('canvas'), stream = canvas.captureStream(fps), parts = [];
  const type = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
  const mr = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: mbit * 1e6 }); mr.ondataavailable = e => e.data.size && parts.push(e.data);
  const done = new Promise(r => mr.onstop = r), t0 = performance.now(); let frames = 0; mr.start(500);
  await new Promise(end => { const tick = () => { const t = (performance.now() - t0) / 1000 / seconds; frames++;
    try { drive?.(Math.min(1, t)); } catch (e) { console.error(e); }
    t < 1 ? requestAnimationFrame(tick) : end(); }; requestAnimationFrame(tick); });
  mr.stop(); await done; stream.getTracks().forEach(t => t.stop());
  const blob = new Blob(parts, { type: 'video/webm' }), res = await fetch(`http://127.0.0.1:8126/save/${name}.webm`, { method: 'POST', body: blob });
  return { name, seconds, frames, fps: +(frames / seconds).toFixed(1), bytes: blob.size, size: `${canvas.width}x${canvas.height}`, saved: res.ok, type };
};

// Small helpers for scripted shots in resonant/index.html.
window.S = {
  el: id => document.getElementById(id),
  slide(id, v) { const e = S.el(id); if (+e.value !== +(+v).toFixed(3)) { e.value = v; e.dispatchEvent(new Event('input')); } },
  check(id, on) { const e = S.el(id); if (e.checked !== on) e.click(); },
  mode(n) { document.querySelector(`#modes [data-mode="${n}"]`).click(); },
  path(n) { document.querySelector(`#path [data-splat="${n}"]`).click(); },
  ping() { S.el('ping').click(); },
  cam: () => BABYLON.EngineStore.LastCreatedScene.activeCamera,
  mix: (a, b, t) => a + (b - a) * Math.max(0, Math.min(1, t)),
  ease: t => t * t * (3 - 2 * t),
  // through(t, [[t0, v0], [t1, v1], ...]): the value at t along straight lines between the given points
  through(t, pts) { for (let i = 1; i < pts.length; i++) if (t <= pts[i][0]) return S.mix(pts[i-1][1], pts[i][1], (t - pts[i-1][0]) / (pts[i][0] - pts[i-1][0])); return pts.at(-1)[1]; },
  // shot(orbit, steps, every): a drive function. orbit = [turn in radians, zoom factor at the end]; steps = [[t, fn], ...] each run once; every(t) runs each frame.
  shot(orbit, steps = [], every) { const c = S.cam(), a0 = c.alpha, r0 = c.radius, fired = new Set();
    return t => { c.alpha = a0 + orbit[0] * t; c.radius = r0 * S.mix(1, orbit[1] ?? 1, t); steps.forEach(([at, fn], i) => { if (t >= at && !fired.has(i)) { fired.add(i); fn(); } }); every?.(t); }; },
};
