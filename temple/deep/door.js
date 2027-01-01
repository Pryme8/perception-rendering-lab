// The way into the temple while it loads: a fire bowl before an altar, drawn by its own thread (../shrine-worker.js) so it keeps moving while the page is
// busy. The fire grows with the loading and stays lit until the player goes in; then it goes out and the temple is there. ?door=0 leaves it away.
import { openShrine } from '../shrine.js?v=d7485802';
let lit; /** settles once the fire burns, or will not: the game waits for it (main.js), so that the two do not fight for the line and the card */ export const opened = new Promise(r => lit = r);
const Q = new URLSearchParams(location.search), menu = document.getElementById('menu'), SHARE = { engine: .04, models: .54, placed: .55, triangles: .57, light: .64, water: .66, air: .70, settled: .82, mirror: .97, ready: 1 };
const STEPS = [['models', 'stones and statues'], ['light', 'the fires'], ['water', 'the water'], ['air', 'smoke and mist'], ['settled', 'light between the walls'], ['ready', 'polished bronze']];
if (navigator.gpu && Q.get('door') !== '0' && !Q.has('step') && !Q.has('autoplay')) {
  let hearth = null, left = false, at = 0, name = 'engine'; const tell = () => hearth?.progress(at, name);
  const door = window.door = { covers: false, /** what: a mark of main.js; part: how much of it is done, 0 to 1 */ progress(what, part = 1) { const v = what === 'model' ? .04 + .5 * part : SHARE[what]; if (!(v > at)) return; at = v; name = what; tell(); },
    async leave() { if (left) return; left = true; door.covers = false; const h = hearth; if (!h) { menu.classList.remove('door'); return; } h.canvas.style.transition = 'opacity 1s .55s'; h.canvas.style.opacity = 0; h.worker.postMessage({ type: 'leave' }); await Promise.race([h.finished, new Promise(r => setTimeout(r, 2600))]); hearth = null; h.close(); menu.classList.remove('door', 'open'); } };
  menu.classList.add('door');
  openShrine({ probe: false, folder: 'assets/hearth/', steps: STEPS, shares: [...Array(11)].map((_, i) => .04 + .05 * i).concat(Object.values(SHARE).slice(2)), title: 'Opening the temple', done: 'The temple is open', stay: true }).then(h => { if (left) return lit(), h.close(); hearth = h; h.go(); door.covers = true; tell(); menu.classList.add('lit'); performance.mark('fire'); setTimeout(lit, 250); }, x => { console.warn('hearth: ' + x.message); if (!left) menu.classList.remove('door', 'wait'); lit(); });
} else menu.classList.remove('wait'), lit(); // no loading picture: the button itself says how far it is
