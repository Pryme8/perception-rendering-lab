// The places to look from. The viewer turns freely but does not walk: the left and right arrow keys fade to black and open again at the next place.
export const PLACES = [
  { name: 'From the canoe', at: [0, 1.1, 0], deg: 0, up: Math.atan(96 / 823) },
  { name: 'The sunken shrine', at: [-3.2, 1.5, -.6], to: [-8.5, 1.2, 1.6] },
  { name: 'Mushrooms on the log', at: [-1.35, 1.5, 3.9], to: [-3.4, 1.05, 6.3] },
  { name: 'The cascade', at: [3.5, 1.5, 1], to: [9.2, 1.6, 2.6] },
  { name: 'The root arch', at: [0, 1.6, -7], to: [.3, 2.4, -14] },
  { name: 'The landing', at: [1.8, 3.4, 26], to: [5.2, 6.4, 40] },
  { name: 'The great stair', at: [2.2, 2.6, 33], to: [6.2, 6.2, 45] },
  { name: 'The guardian', at: [5.6, 2.3, 37.5], to: [8.4, 2, 41] },
  { name: 'The river from the temple', at: [5, 3, 40], to: [2, 1.5, 20] }];
export function createViews(B, cam, { fade = 450, onMove } = {}) {
  const $ = i => document.getElementById(i), black = $('black'), name = $('place'); let i = 0, goal = 0, busy = false, next = null; const wait = ms => new Promise(r => setTimeout(r, ms));
  cam.speed = 0; for (const k of ['keysUp', 'keysDown', 'keysLeft', 'keysRight', 'keysUpward', 'keysDownward']) cam[k] = []; cam.inputs.removeByType('FreeCameraKeyboardMoveInput'); cam.angularSensibility = 2600; cam.inertia = .82;
  cam.onAfterCheckInputsObservable?.add(() => { cam.rotation.x = Math.min(1.2, Math.max(-1.35, cam.rotation.x)); cam.rotation.z = 0; });
  const set = k => { i = (k % PLACES.length + PLACES.length) % PLACES.length; const p = PLACES[i]; cam.position.set(...p.at); cam.cameraRotation?.set(0, 0); if (p.to) { const d = p.to.map((v, j) => v - p.at[j]); cam.rotation.set(-Math.atan2(d[1], Math.hypot(d[0], d[2])), Math.atan2(d[0], d[2]), 0); } else cam.rotation.set(-p.up, p.deg * Math.PI / 180, 0); if (name) name.textContent = p.name; onMove?.(p); };
  // pressing again during a fade moves on from where that fade is going
  const go = async k => { goal = k; if (busy) { next = k; return; } busy = true; black.style.transition = `opacity ${fade}ms ease-in`; black.style.opacity = 1; api.leaving?.(); await wait(fade + 40); set(k); while (next !== null) { const n = next; next = null; set(n); } await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r)))); black.style.transition = `opacity ${fade * 1.6}ms ease-out`; black.style.opacity = 0; api.arriving?.(); busy = false; if (next !== null) { const n = next; next = null; go(n); } };
  const api = { places: PLACES, get index() { return i; }, set, go, step: d => go(goal + d), leaving: null, arriving: null, locked: false };
  addEventListener('keydown', e => { if (api.locked || e.target.closest?.('input,select,textarea') || e.repeat) return; if (e.key === 'ArrowRight') { api.step(1); e.preventDefault(); } if (e.key === 'ArrowLeft') { api.step(-1); e.preventDefault(); } });
  $('next').onclick = () => api.step(1); $('prev').onclick = () => api.step(-1); set(0); return api;
}
