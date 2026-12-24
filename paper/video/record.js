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
  const blob = new Blob(parts, { type: 'video/webm' }), res = await fetch(`http://127.0.0.1:8124/save/${name}.webm`, { method: 'POST', body: blob });
  return { name, seconds, frames, fps: +(frames / seconds).toFixed(1), bytes: blob.size, size: `${canvas.width}x${canvas.height}`, saved: res.ok, type };
};
