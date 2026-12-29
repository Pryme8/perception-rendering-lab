// How much of the scene a graphics card can carry, decided in three steps.
//   choose: the shrine times a fixed piece of work before the button appears; that picks what the jungle is built with (particles, mirror, shadow size);
//   settle: the finished jungle is drawn a few times unseen, behind the shrine, at two resolutions; from that the resolution is chosen;
//   govern: while it runs, the picture gets a step coarser if frames keep coming too slowly, and tries to go back up only twice.
// scale: share of the full resolution each way; falls: share of the water particles, which get bigger to fill the same stream.
import { gpuTimer } from './gputime.js';
export const LEVELS = {
  low: { falls: .3, mirror: 512, soft: 1, samples: 1, scale: .6, shadow: 2048, look: { contact: 0, shimmer: 0 } },
  medium: { falls: .55, mirror: 768, soft: 1, samples: 4, scale: .8, shadow: 2048, look: {} },
  high: { falls: 1, mirror: 1024, soft: 1, samples: 4, scale: 1, shadow: 3072, look: {} },
  ultra: { falls: 1, mirror: 1024, soft: 1, samples: 4, scale: 1.5, shadow: 3072, look: {} } }; // more than 1 only counts on a screen with that many pixels
// milliseconds a frame of the shrine at 1280 x 720. Measured on one card only, an RTX 5080: .5, where the slowest place of the jungle takes 11.6 at high and
// 6.8 at low (1376 x 768); the limits assume that other cards are slower by the same factor in both, and settle and govern correct them.
export function choose(probe, asked) { const name = LEVELS[asked] ? asked : !probe ? 'high' : probe.ms < .6 ? 'ultra' : probe.ms < .85 ? 'high' : probe.ms < 1.4 ? 'medium' : 'low'; return { name, asked: !!LEVELS[asked], ...LEVELS[name] }; }
const most = q => Math.max(Math.min(q.scale, Math.max(1, devicePixelRatio || 1)), Math.min(q.scale, 1));
export function setScale(game, s) { game.scale = s; game.engine.setHardwareScalingLevel(1 / s); }
export async function settle(game, q, { goal = 13.5 } = {}) {
  const { engine, scene } = game, loop = engine._activeRenderLoops.slice(), top = most(q), time = gpuTimer(game), out = { goal, scale: top }, from = performance.now(); let s = top; engine.stopRenderLoop();
  try { setScale(game, top); for (let i = 0; i < 6; i++) { engine.beginFrame(); scene.render(); engine.endFrame(); await engine._device.queue.onSubmittedWorkDone(); }
    if (time) { const slow = performance.now() - from > 900, a = await time(slow ? 3 : 8, 2); out.full = a.gpu; out.cpu = a.cpu;
      if (a.gpu > goal) { const b = await time(slow ? 3 : 8, setScale(game, top * .6) ?? 2), k = (a.gpu - b.gpu) / (top * top * .64), rest = a.gpu - k * top * top; out.small = b.gpu; s = k > 0 ? Math.sqrt(Math.max(.01, (goal - rest) / k)) : .5; s = Math.min(top, Math.max(.5, Math.round(s * 20) / 20)); if (s <= .55) { for (const k of ['contact', 'shimmer']) game.look?.set(k, 0); out.lean = true; } } } }
  finally { setScale(game, s); for (const f of loop) engine.runRenderLoop(f); } out.scale = s; out.took = Math.round(performance.now() - from); return out;
}
export function govern(game, q) {
  const state = { scale: game.scale, steps: [], tries: 0 }, top = game.scale; let sum = 0, n = 0, calm = 0, skip = 60; game.scene.onAfterRenderObservable.add(() => { const d = game.engine.getDeltaTime(); if (document.hidden || d > 400 || skip-- > 0 || game.clock.fixed || state.off) return; skip = 0; sum += d; if (++n < 90) return; const ms = sum / n; sum = n = 0;
    const go = s => { state.scale = s; state.steps.push([+ms.toFixed(1), +s.toFixed(2)]); setScale(game, s); skip = 45; }; if (ms > 21.5 && state.scale > .5) { calm = 0; go(Math.max(.5, state.scale * .88)); } else if (ms < 17.4 && state.scale < top && state.tries < 2 && ++calm > 12) { calm = 0; state.tries++; go(Math.min(top, state.scale / .88)); } }); return state;
}
