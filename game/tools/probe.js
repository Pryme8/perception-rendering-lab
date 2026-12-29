// Helpers for looking at the scene from the console: import('./tools/probe.js') after the page has loaded.
// aim(degrees, zoom, right, up), hold(frames) to stop on one frame, depthView() to see the depth picture the effects stop at.
export async function probe() {
  for (let i = 0; i < 60 && !window.game; i++) await new Promise(r => setTimeout(r, 500));
  const g = window.game, B = window.BABYLON, e = g.engine, S = g.scene, wait = ms => new Promise(r => setTimeout(r, ms)); document.getElementById('ui').style.display = 'none';
  const hold = window.hold = async (n = 3) => { e.stopRenderLoop(); g.clock.fixed = 1 / 60; for (let i = 0; i < n; i++) { e.beginFrame(); S.render(); e.endFrame(); if (i % 8 === 7) await e._device.queue.onSubmittedWorkDone(); } g.clock.fixed = 0; await e._device.queue.onSubmittedWorkDone(); await wait(150); return 'held'; };
  window.aim = (deg, zoom = 1, dy = 0, dx = 0, pos = [0, 1.1, 0]) => { const c = g.cam; c.position.set(...pos); c.fov = 2 * Math.atan(384 / 823 / zoom); c.rotation.set(-Math.atan(96 / 823) - dx, deg * Math.PI / 180 + dy, 0); };
  window.at = (pos, to) => { g.cam.fov = 2 * Math.atan(384 / 823); g.cam.position.set(...pos); g.cam.setTarget(new B.Vector3(...to)); };
  window.go = () => { document.getElementById('dbg')?.remove(); e.stopRenderLoop(); e.runRenderLoop(() => S.render()); };
  const G = B.GeometryBufferRenderer, gb = S.geometryBufferRenderer, target = gb.getGBuffer(), tex = target.textures[gb.getTextureIndex(G.DEPTH_TEXTURE_TYPE)];
  window.depthView = async only => { const keep = target.getCustomRenderList; if (only) { const l = keep(0, gb.renderList).filter(only); target.getCustomRenderList = () => l; } await hold(1); target.getCustomRenderList = keep; const a = await tex.readPixels(), { width: W, height: H } = tex.getSize(), n = a.length / W / H; let c = document.getElementById('dbg'); if (!c) { c = document.createElement('canvas'); c.id = 'dbg'; c.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:99'; document.body.append(c); } c.width = W; c.height = H;
    const x = c.getContext('2d'), d = x.createImageData(W, H); for (let y = 0; y < H; y++) for (let i = 0; i < W; i++) { const z = a[n * ((H - 1 - y) * W + i)], o = 4 * (y * W + i); d.data.set(z <= 0 ? [255, 0, 0, 255] : [255 * Math.max(0, 1 - z / 9), 255 * Math.max(0, 1 - z / 30), (z * 60) % 255, 255], o); } x.putImageData(d, 0, 0); return 'shown'; };
  window.bench2 = async (views, frames = 30) => { const f = async () => Object.entries(await g.bench({ frames, views })).map(([k, v]) => `${k} ${v.cpu}/${v.frame}/${v.flow}`).join(', '); await f(); return f(); };
  return 'ready';
}
