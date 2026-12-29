// The way in. The shrine (shrine.js, drawn by its own thread) loads first; only then does the button appear. The click starts the sound and the shrine's
// fire, and the jungle loads behind it: the fire grows until half of the loading is done and has gone out when all of it is.
// ?shrine=0 goes straight in, ?bench=1 too. ?quality=low|medium|high|ultra skips the choice made from the graphics card's speed.
import { createSound } from './sound.js';
import { choose, settle, govern, setScale } from './quality.js';
const $ = i => document.getElementById(i), q = new URLSearchParams(location.search), wait = ms => new Promise(r => setTimeout(r, ms)), direct = q.get('shrine') === '0' || q.get('bench') === '1', say = t => $('say').textContent = t, state = window.start = { marks: {} };
const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname), base = local ? '../node_modules/' : 'https://cdn.jsdelivr.net/npm/', v = local ? '' : '@9.40.0'; // Babylon.js from node_modules on the local dev server, from a pinned CDN copy on the published site
const script = src => new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(Error('could not load ' + src)); document.head.append(s); });
const engine = async () => { await script(`${base}babylonjs${v}/babylon.js`); await script(`${base}babylonjs-loaders${v}/babylonjs.loaders.min.js`); };
// share of the loading done when each step of scene.js is reached, measured on one machine
const SHARE = { engine: .06, models: .14, front: .22, cleared: .27, sides: .32, pack: .40, falls: .52, light: .80, air: .90, ready: .92, prepared: .97, settled: 1 };

if (q.get('cold') === '1' && window.GPUDevice) { const make = GPUDevice.prototype.createShaderModule, mark = Math.random(); GPUDevice.prototype.createShaderModule = function (d) { return make.call(this, { ...d, code: d.code + '\n// ' + mark + '\n' }); }; } // for tests: text the browser has not seen, so its own store of finished programs does not help; the graphics driver may still remember them
async function main() {
  if (!navigator.gpu) { say('This scene needs a browser with WebGPU: a current Chrome or Edge.'); return; }
  let shrine = null; if (!direct) { say('Lighting the way'); try { const { openShrine } = await import('./shrine.js'); shrine = await openShrine(); } catch (e) { console.warn('shrine: ' + e.message); } }
  state.shrine = shrine; state.probe = shrine?.probe ?? null; state.quality = window.quality = choose(state.probe, q.get('quality'));
  let sound = null; if (!direct) { say('Best with sound. Look around with the mouse; the left and right arrow keys change the place.'); $('enter').classList.add('on'); $('enter').focus({ preventScroll: true }); await new Promise(r => $('enter').addEventListener('click', r, { once: true })); sound = state.sound = createSound(); $('gate').style.opacity = 0; setTimeout(() => $('gate').remove(), 750); sound.shrine(); } else $('gate').remove();
  const t0 = performance.now(); if (shrine) { shrine.onLevel = l => sound?.fire(l); shrine.go(); $('black').style.transition = 'opacity .8s'; $('black').style.opacity = 0; await wait(500); }
  window.progress = n => { state.marks[n] = Math.round(performance.now() - t0); if (SHARE[n]) shrine?.progress(SHARE[n], n); };
  await engine(); progress('engine'); sound?.preload(); await import('./scene.js'); const game = window.game; if (q.get('prepare') !== '0') { const loop = game.engine._activeRenderLoops.slice(); game.engine.stopRenderLoop(); try { const { prepare } = await import('./pipelines.js'); state.prepared = await prepare(game, game.views.places, +(q.get('lanes') ?? 4)); } catch (e) { console.warn('prepare: ' + e.message); } for (const f of loop) game.engine.runRenderLoop(f); } progress('prepared');
  if (direct || q.get('quality')) setScale(game, Math.min(state.quality.scale, Math.max(1, devicePixelRatio || 1))); else state.settled = await settle(game, state.quality, { goal: +(q.get('goal') ?? 13.5) }); progress('settled');
  if (shrine) { await shrine.finished; $('black').style.transition = 'none'; $('black').style.opacity = 1; state.fire = await shrine.stats(); shrine.close(); }
  sound?.jungle(game.soundMap).then(() => 0); state.ears = game.scene.onAfterRenderObservable.add(() => sound?.listen(game.cam));
  const views = game.views; views.leaving = () => sound?.dip(.25, .45); views.arriving = () => sound?.dip(1, 1.2); $('ui').style.display = 'flex'; state.inside = true; if (!direct && !q.get('quality')) state.governor = govern(game, state.quality);
  const label = () => $('mute').textContent = sound ? (sound.on ? 'Sound off' : 'Sound on') : 'Sound on'; $('mute').onclick = () => { if (!sound) { sound = state.sound = createSound(); sound.jungle(game.soundMap); } else sound.on = !sound.on; label(); }; label();
  addEventListener('keydown', e => { if (e.key === 'm' || e.key === 'M') $('mute').click(); });
  setInterval(() => $('st').textContent = `${game.engine.getFps().toFixed(0)} frames a second`, 500);
  $('systems').onclick = async () => { const { openSystems } = await import('./systems.js'); openSystems(game); };
  await wait(60); $('black').style.transition = 'opacity 2.2s ease-out'; $('black').style.opacity = 0;
}
main().catch(e => { console.error(e); const g = $('gate'); if (g) { g.style.opacity = 1; } say('Something went wrong while loading: ' + e.message); });
