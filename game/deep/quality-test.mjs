// node game/deep/quality-test.mjs: plays made-up frame times through quality.js
import { createQuality } from './quality.js'; const SIZE = [1, .8, .62, .45], cost = i => SIZE[i] ** 2; let bad = 0;
const run = (name, from, seconds, frame, check) => { const log = [], q = createQuality({ at: from, last: 3, cost, change: i => log.push([Math.round(t), i]) }); let t = 0, n = 0, load = 8; while (t < seconds) { const [ms, l] = frame(t, q.at, n++); q.frame(ms, load += (l - load) * .15, true); t += ms / 1000; } const ok = check(q, log); if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', name.padEnd(58), 'ends at', q.at, JSON.stringify(log)); };
const even = l => [16.7, l]; let r = 7; const rnd = () => (r = r * 16807 % 2147483647) / 2147483647;
run('strong card, one stutter of half a second', 0, 120, (t, a, n) => n === 1500 ? [500, 500] : even(6), (q, l) => !l.length);
run('strong card, a stutter every two seconds', 0, 300, (t, a, n) => n % 120 === 0 ? [180, 200] : even(7), (q, l) => !l.length);
run('strong card, six bad seconds (a room loads, OBS chokes)', 0, 120, t => t > 40 && t < 46 ? [50 + 30 * rnd(), 60] : even(6), (q, l) => l.length <= 2 && q.at === 0);
run('strong card, ten seconds at 40 a second', 0, 120, t => t > 40 && t < 50 ? [25, 25] : even(6), (q, l) => !l.length);
run('strong card that starts low', 3, 60, () => even(4), q => q.at === 0);
run('busy for a minute, then free again', 0, 400, (t, a) => t > 30 && t < 90 ? [28, 28] : even(6), q => q.at === 0);
const weak = full => (t, a) => { const l = full * cost(a); return [Math.max(16.7, l), l]; };
run('weak card: 30 ms at full size', 0, 600, weak(30), (q, l) => q.at === 1 || l.length < 12);
run('very weak card: 90 ms at full size', 0, 40, weak(90), q => q.at >= 2);
{ let low = 0, all = 0; run('weak card: share of time at a level that fits', 0, 1200, (t, a) => { const f = weak(30)(t, a); if (t > 60) all += f[0], low += f[0] > 21 ? f[0] : 0; return f; }, () => low / all < .1); console.log('      too slow for', (100 * low / all).toFixed(1), '% of the time while it keeps trying'); }
process.exit(bad ? 1 : 0);
