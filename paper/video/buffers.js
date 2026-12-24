// Shows what is inside the resonant renderer's own screen buffers, for the video. Load it in resonant/index.html
// after record.js (it is injected for a recording session; the demo does not include it), then: await board.start()
// It puts a 1920x1080 canvas in front of the demo and fills six labelled tiles from the live render targets:
// first depth, the wave sum's phase, how strongly the packets agree, the summed normals, the summed colour, and
// the finished picture. The targets are read back from the GPU a few times a second, so the tiles update more
// slowly than the demo itself draws. Nothing here changes how the demo renders.
window.board = (() => {
  const W = 1920, H = 1080, TW = 600, TH = 338, cv = Object.assign(document.createElement('canvas'), { width: W, height: H });
  cv.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;object-fit:contain;background:#0e1013;z-index:50';
  const g = cv.getContext('2d'), INK = '#e9e6df', DIM = '#8d929b', ORANGE = '#f4a261';
  const font = (px, w = 400) => `${w} ${px}px "Segoe UI", system-ui, sans-serif`;
  // half-float to number
  const half = (() => { const t = new Float32Array(65536); for (let i = 0; i < 65536; i++) { const s = i & 0x8000 ? -1 : 1, e = i >> 10 & 31, f = i & 1023; t[i] = s * (e === 0 ? f / 1024 * 2 ** -14 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15)); } return t; })();
  const read = async tex => { const s = tex.getSize(), px = await tex.readPixels(); return { w: s.width, h: s.height, at: px instanceof Float32Array ? i => px[i] : px instanceof Uint16Array ? i => half[px[i]] : i => px[i] / 255 }; };
  const tile = Object.assign(document.createElement('canvas'), { width: TW, height: TH }), tg = tile.getContext('2d'), img = tg.createImageData(TW, TH);
  // paint(buffers, fn): fn(i) gets the index of a pixel's first channel in the full-size buffers and returns [r, g, b] in 0..1, or null for empty
  function paint(b, fn, flip) { const d = img.data; for (let y = 0; y < TH; y++) { const sy = Math.min(b.h - 1, Math.floor((flip ? TH - 1 - y : y) / TH * b.h)); for (let x = 0; x < TW; x++) { const sx = Math.min(b.w - 1, Math.floor(x / TW * b.w)), c = fn((sx + sy * b.w) * 4), o = (x + y * TW) * 4;
        if (!c) { d[o] = 14; d[o + 1] = 16; d[o + 2] = 19; } else { d[o] = 255 * Math.max(0, Math.min(1, c[0])); d[o + 1] = 255 * Math.max(0, Math.min(1, c[1])); d[o + 2] = 255 * Math.max(0, Math.min(1, c[2])); } d[o + 3] = 255; } } tg.putImageData(img, 0, 0); return tile; }
  const SLOTS = [[40, 150], [660, 150], [1280, 150], [40, 600], [660, 600], [1280, 600]];
  const LABEL = [['1. First depth', 'every packet draws a flat disc; nearest wins'], ['2. The wave sum: phase', 'white: on the crest. Full colour: 9° off'], ['3. The wave sum: agreement', 'bright where the packets there agree'],
    ['4. Summed directions', 'each packet adds the way it faces'], ['5. Summed colour', 'each packet adds its colour'], ['6. The picture', 'depth stepped by the phase, then lit']];
  let run = false, flip = true, fps = 0, hooked = null;
  const snap = Object.assign(document.createElement('video'), { muted: true });   // the finished picture, taken as a live stream of the demo's own canvas
  function frame(slot, src) { const [x, y] = SLOTS[slot]; g.drawImage(src, x, y, TW, TH); g.strokeStyle = '#2b313a'; g.lineWidth = 2; g.strokeRect(x, y, TW, TH);
    g.textAlign = 'left'; g.font = font(30, 600); g.fillStyle = ORANGE; g.fillText(LABEL[slot][0], x, y + TH + 38); g.font = font(22); g.fillStyle = DIM; g.fillText(LABEL[slot][1], x, y + TH + 68); }
  async function once() {
    const [v, f0, f1, f2] = await Promise.all([read(rs.vis), read(rs.field.textures[0]), read(rs.field.textures[1]), read(rs.field.textures[2])]);
    g.fillStyle = '#0e1013'; g.fillRect(0, 0, W, H); g.textAlign = 'left'; g.font = font(50, 600); g.fillStyle = INK; g.fillText('Inside one frame: the buffers the packets draw into', 40, 78);
    g.font = font(24); g.fillStyle = DIM; g.fillText('Read back live from the renderer, ' + fps.toFixed(0) + ' times a second here (the demo itself draws faster). Nothing in these is a triangle.', 40, 118);
    // 1. first depth: find the range of the filled pixels, then near = bright
    let lo = 1e9, hi = -1e9; for (let i = 0; i < v.w * v.h * 4; i += 4 * 37) { const z = v.at(i); if (z > 0 && z < 1000) { lo = Math.min(lo, z); hi = Math.max(hi, z); } }
    frame(0, paint(v, i => { const z = v.at(i); if (!(z > 0 && z < 1000)) return null; const k = 1 - .85 * (z - lo) / (hi - lo || 1); return [k, k, k]; }, flip));
    // 2. phase of the sum, 3. agreement |sum| / sum of weights
    frame(1, paint(f0, i => { const re = f0.at(i), im = f0.at(i + 1), w = f0.at(i + 2); if (!(w > 1e-4)) return null; const th = Math.atan2(im, re) / .15, s = Math.min(1, Math.abs(th)); return th >= 0 ? [1 - .04 * s, 1 - .36 * s, 1 - .62 * s] : [1 - .56 * s, 1 - .3 * s, 1 - .15 * s]; }, flip));
    frame(2, paint(f0, i => { const re = f0.at(i), im = f0.at(i + 1), w = f0.at(i + 2); if (!(w > 1e-4)) return null; const k = Math.hypot(re, im) / w; return [k, k, k]; }, flip));
    frame(3, paint(f1, i => { const x = f1.at(i), y = f1.at(i + 1), z = f1.at(i + 2), l = Math.hypot(x, y, z); if (!(l > 1e-4)) return null; return [.5 + .5 * x / l, .5 + .5 * y / l, .5 + .5 * z / l]; }, flip));
    frame(4, paint(f2, i => { const w = f0.at(i + 2); if (!(w > 1e-4)) return null; return [Math.sqrt(f2.at(i) / w), Math.sqrt(f2.at(i + 1) / w), Math.sqrt(f2.at(i + 2) / w)]; }, flip));
    frame(5, snap);
  }
  return { canvas: cv, set flip(v) { flip = v; }, once,
    async start() { document.body.insertBefore(cv, document.body.firstChild); run = true; hooked = document.getElementById('c').captureStream(30); snap.srcObject = hooked; await snap.play(); let last = performance.now(); (async () => { while (run) { try { await once(); } catch (e) { console.error(e); run = false; } const now = performance.now(); fps = .8 * fps + .2 * 1000 / (now - last); last = now; await new Promise(r => requestAnimationFrame(r)); } })(); },
    stop() { run = false; cv.remove(); hooked?.getTracks().forEach(t => t.stop()); } };
})();
