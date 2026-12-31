// How each room of the temple answers a sound. Rays leave a clap in the middle of a room in all directions, are thrown back by the real stones and lose a little
// every time; what passes a listener is counted by when it arrives, in three pitches. sound.js turns these curves into echoes.
// node deep/bake-echo.mjs concept/temple        writes concept/temple/echo.json
import fs from 'node:fs'; import { createSolid } from './solid.js'; import { moves, waterAt, pool, HIGH } from './place.js';
const C = process.argv[2], b = fs.readFileSync(C + '/solid.bin'), J = JSON.parse(fs.readFileSync(C + '/layout.json')), solid = createSolid(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), J.items, moves); pool.y = HIGH;
const LOSS = [.045, .07, .15], AIR = [.0002, .001, .006], RAYS = 900, BIN = .01, N = 420, C0 = 343; // old rough stone with moss; loss a metre in damp air; low, middle, high
const ROOMS = { passage: [[7, 13.6, 2], [3, 13.7, 2]], hall: [[44, 6, 4], [30, 3, -4]], balcony: [[20, 14, -2], [18, 13.7, 3]], works: [[44, 3, -28], [48, 1.7, -25]], columns: [[60, 1.2, 28], [58, 1.7, 21]], sun: [[82, 2.5, 0], [80, 1.7, 2]] };
let seed = 5; const R = () => (seed = (seed * 16807) % 2147483647) / 2147483647, any = () => { const z = R() * 2 - 1, a = R() * 2 * Math.PI, r = Math.sqrt(1 - z * z); return [r * Math.cos(a), z, r * Math.sin(a)]; }, out = {};
for (const [name, [from, to]] of Object.entries(ROOMS)) { const E = [0, 1, 2].map(() => new Float64Array(N)); let lost = 0, hits = 0;
  for (let k = 0; k < RAYS; k++) { let o = from, d = any(), way = 0; const e = [1, 1, 1]; for (let j = 0; j < 220; j++) {
      let l = solid.ray(...o, ...d, 90); if (l >= 90) { lost++; break; } let q = o.map((v, i) => v + d[i] * l); const w = waterAt(q[0], q[2]); let wet = false; if (d[1] < 0 && q[1] < w && o[1] > w) { l = (w - o[1]) / d[1]; q = o.map((v, i) => v + d[i] * l); wet = true; } way += l; hits++;
      for (let i = 0; i < 3; i++) e[i] *= (1 - (wet ? .015 : LOSS[i])) * Math.exp(-AIR[i] * l); if (e[1] < 1e-4 || way > C0 * N * BIN) break;
      const s = q.map((v, i) => v - d[i] * .03), t = to.map((v, i) => v - s[i]), D = Math.hypot(...t); if (solid.ray(...s, ...t.map(v => v / D || 1e-9), D) >= D - .01) { const n = Math.floor((way + D) / C0 / BIN); if (n < N) for (let i = 0; i < 3; i++) E[i][n] += e[i] / (D * D + 1); }
      if (wet) d = [d[0], -d[1], d[2]]; else for (let n = 0; ; n++) { d = any(); if (n > 40 || solid.ray(...s, ...d, .12) >= .12) break; } o = s; } } // a direction that does not go straight back into the stone
  const D = Math.hypot(...from.map((v, i) => v - to[i])), first = Math.floor(D / C0 / BIN), all = E.map(q => q.reduce((a, v) => a + v, 0) / RAYS), T = E.map(q => { let s = 0; const c = Array.from(q).reverse().map(v => s += v).reverse(), a = c.findIndex(v => v < s * .316), z = c.findIndex(v => v < s * .00316); return z < 0 ? null : +((z - a) * BIN * 3).toFixed(2); }); // from -5 to -25 decibels, times three
  const top = Math.max(...E.flatMap(q => [...q])); let n = N; while (n > 5 && E.every(q => q[n - 1] < top * 1e-5)) n--; out[name] = { bin: BIN, first, energy: all.map(v => +v.toPrecision(3)), seconds: T, E: E.map(q => Array.from(q.subarray(0, n), v => +Math.sqrt(v / top).toFixed(4))) };
  console.log(name.padEnd(8), 'echo', T.join(' / '), 's (low / middle / high), energy', all.map(v => v.toFixed(4)).join(' '), `, ${(lost / RAYS * 100).toFixed(0)}% flew out,`, (hits / RAYS).toFixed(0), 'bounces'); }
fs.writeFileSync(C + '/echo.json', JSON.stringify(out)); console.log(fs.statSync(C + '/echo.json').size, 'bytes');
