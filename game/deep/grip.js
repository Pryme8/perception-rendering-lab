// Roots that let go. tools/grow.py keeps, for every branch of a gripping root, its whole way from inside the wall to its own tip. Pulling a root back slides
// everything along its own way: what was at s metres comes to s - p, bends as the way bends there, and vanishes into the wall at 0. Branches run along their
// parents, so nothing tears and nothing passes through what it was wound around. No graphics here: the page and deep/test.mjs use the same file.
const HIDE = .3, unit = (a, i) => { const l = Math.hypot(a[i], a[i + 1], a[i + 2]) || 1; a[i] /= l; a[i + 1] /= l; a[i + 2] /= l; };
export function createGrip(J) {
  const st = J.step, lines = J.lines.map(({ root, s0, p }) => { const n = p.length / 4, P = new Float32Array(3 * n), r = new Float32Array(n), T = new Float32Array(3 * n), N = new Float32Array(3 * n), C = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { for (let k = 0; k < 3; k++) P[3 * i + k] = p[4 * i + k]; r[i] = p[4 * i + 3]; } for (let i = 0; i < n; i++) { const a = 3 * Math.max(i - 1, 0), b = 3 * Math.min(i + 1, n - 1); for (let k = 0; k < 3; k++) T[3 * i + k] = P[b + k] - P[a + k]; unit(T, 3 * i); }
    const v = Math.abs(T[1]) < .8 ? [0, 1, 0] : [1, 0, 0]; for (let i = 0; i < n; i++) { const o = 3 * i, d = v[0] * T[o] + v[1] * T[o + 1] + v[2] * T[o + 2]; for (let k = 0; k < 3; k++) v[k] -= T[o + k] * d; const l = Math.hypot(...v) || 1; for (let k = 0; k < 3; k++) N[o + k] = v[k] /= l; C[o] = T[o + 1] * N[o + 2] - T[o + 2] * N[o + 1]; C[o + 1] = T[o + 2] * N[o] - T[o] * N[o + 2]; C[o + 2] = T[o] * N[o + 1] - T[o + 1] * N[o]; }
    return { root, s0, n, P, r, T, N, C, D: P.slice() }; });
  const cells = new Map(), key = (x, y, z) => (Math.floor(x / .4) + 512) * 1048576 + (Math.floor(y / .4) + 512) * 1024 + Math.floor(z / .4) + 512; lines.forEach((l, j) => { for (let i = Math.max(0, Math.floor(l.s0 / st)); i < l.n; i++) { const k = key(l.P[3 * i], l.P[3 * i + 1], l.P[3 * i + 2]); let c = cells.get(k); if (!c) cells.set(k, c = []); c.push(j, i); } });
  const at = (A, i, f, k) => A[3 * i + k] * (1 - f) + A[3 * i + 3 + k] * f;
  const api = { lines, roots: J.roots, wheel: J.wheel,
    /** Remembers for every point (and its normal) which branch it belongs to, how far along, and where beside the middle line. */
    bind(V, nor) { const n = V.length / 3, b = { n, line: new Uint16Array(n), s: new Float32Array(n), o: new Float32Array(3 * n), m: nor ? new Float32Array(3 * n) : null }; let j = 0, i = 0;
      for (let q = 0; q < n; q++) { const x = V[3 * q], y = V[3 * q + 1], z = V[3 * q + 2]; let best = 1e9; const ask = (a, e) => { const l = lines[a], d = Math.hypot(l.P[3 * e] - x, l.P[3 * e + 1] - y, l.P[3 * e + 2] - z) / Math.max(l.r[e], .02); if (d < best) best = d, j = a, i = e; };
        for (let a = -1; a < 2; a++) for (let c = -1; c < 2; c++) for (let d = -1; d < 2; d++) { const L = cells.get(key(x + a * .4, y + c * .4, z + d * .4)); if (L) for (let e = 0; e < L.length; e += 2) ask(L[e], L[e + 1]); } if (best > 1e8) lines.forEach((l, a) => { for (let e = Math.max(0, Math.floor(l.s0 / st)); e < l.n; e++) ask(a, e); });
        const l = lines[j], t = (x - l.P[3 * i]) * l.T[3 * i] + (y - l.P[3 * i + 1]) * l.T[3 * i + 1] + (z - l.P[3 * i + 2]) * l.T[3 * i + 2], s = Math.min(Math.max(i * st + Math.max(-st, Math.min(st, t)), 0), (l.n - 1) * st - 1e-4), e = Math.min(Math.floor(s / st), l.n - 2), f = s / st - e, d = [x - at(l.P, e, f, 0), y - at(l.P, e, f, 1), z - at(l.P, e, f, 2)];
        b.line[q] = j; b.s[q] = s; const F = [l.T, l.N, l.C].map(A => [0, 1, 2].map(c => at(A, e, f, c))), inv = (v, out) => { const u = [0, 0, 0]; for (let c = 0; c < 8; c++) { const e = v.map((a, h) => a - F[0][h] * u[0] - F[1][h] * u[1] - F[2][h] * u[2]); for (let k = 0; k < 3; k++) u[k] += F[k][0] * e[0] + F[k][1] * e[1] + F[k][2] * e[2]; } out.set(u, 3 * q); }; // directions between two samples are not quite square to each other, so this takes a few rounds
        inv(d, b.o); if (nor) inv([nor[3 * q], nor[3 * q + 1], nor[3 * q + 2]], b.m); } return b; },
    /** Bends the middle lines for this moment. p: how far each root is pulled back; shake: how hard it strains; speed: how fast it slides. */
    bend(p, shake, speed, t) { for (const l of lines) { const k = l.root, z = shake[k], w = Math.min(Math.abs(speed[k]) / 2.5, 1), end = (l.n - 1) * st; for (let i = 0; i < l.n; i++) { const s = i * st, S = s + p[k], q = Math.max(end - S, 0), g = Math.min(s / 1.5, 1), a = g * (z * .022 * Math.sin(31 * t + S * 4.1 + k) + w * .09 * Math.exp(-q / .8) * Math.sin(8 * t + S * 2.6)), c = g * (z * .015 * Math.sin(27 * t - S * 3.3) + w * .07 * Math.exp(-q / .8) * Math.cos(6.4 * t + S * 2.1)); for (let e = 0; e < 3; e++) l.D[3 * i + e] = l.P[3 * i + e] + l.N[3 * i + e] * a + l.C[3 * i + e] * c; } } },
    /** Where bound points are now. gone(q) hears about those that are back in the wall. */
    pose(b, p, V, nor, gone) { for (let q = 0; q < b.n; q++) { const l = lines[b.line[q]], k = p[l.root], s = b.s[q] - k, o = 3 * q; if (s <= 0) { V[o] = l.P[0]; V[o + 1] = l.P[1]; V[o + 2] = l.P[2]; gone?.(q); continue; }
        const i = Math.min(Math.floor(s / st), l.n - 2), f = s / st - i, a = 3 * i, c = a + 3, g = 1 - f, w = k > 0 && s < HIDE ? s / HIDE : 1, x = b.o[o] * w, y = b.o[o + 1] * w, z = b.o[o + 2] * w; const { D, T, N, C } = l;
        for (let e = 0; e < 3; e++) { const t = T[a + e] * g + T[c + e] * f, n = N[a + e] * g + N[c + e] * f, m = C[a + e] * g + C[c + e] * f; V[o + e] = D[a + e] * g + D[c + e] * f + t * x + n * y + m * z; if (nor) nor[o + e] = t * b.m[o] + n * b.m[o + 1] + m * b.m[o + 2]; } } } };
  return api;
}
/** How fast and how far the roots drag it back. */
const DRAG = .34, BACK = Math.PI;
/** The great wheel and what holds it. push() sets it going: it strains, the roots let go one after the other, and only when the last is out of the drum does it
 *  turn. push() again stops it, always with a spoke upright, the way the roots know it; once nobody is near they creep back, get hold of the rim, drag it half a
 *  turn back, and wind themselves in again. */
export function createWheel(roots) {
  const FULL = .42, EIGHTH = Math.PI / 4, n = roots.length, order = roots.map((r, i) => [r.long, i]).sort((a, b) => a[0] - b[0]).map(q => q[1]), delay = []; order.forEach((r, i) => delay[r] = .8 + .45 * i); let base = 0, rock = 0, on = false, time = 0, still = 0, goal = null, first = 0, owes = false, rev = null; // owes: it has turned, so the roots will turn it back; rev: how far
  const w = { pull: 0, speed: 0, slide: new Array(n).fill(0), rate: new Array(n).fill(0), shake: new Array(n).fill(0), get on() { return on; }, get angle() { return base + rock; }, get free() { return roots.every((r, i) => w.slide[i] >= r.clear + .25); }, get busy() { return on || w.speed !== 0 || w.slide.some(p => p > 0); },
    get dragged() { return rev !== null && w.speed < 0; },
    push() { on = !on; if (on) rev = null; time = 0; still = 0; goal = null; if (!on && w.speed > 0) { const need = w.speed * 1.6; goal = Math.ceil((base + need) / EIGHTH - 1e-6) * EIGHTH; first = w.speed ** 2 / 2 / (goal - base); } },
    step(dt, near) { time += dt; const free = w.free, held = on && !free, tug = !on && w.speed === 0 ? .45 * w.pull : 0; rock = (rock + (held || tug ? .0065 * Math.sin(time * 5.5) * Math.min(time, 1) * (held ? 1 : tug) - rock : -rock * Math.min(dt * 5, 1))); // too little water only makes it tug at the roots 
      if (on && free) w.speed = Math.min(w.speed + .12 * dt, FULL), owes ||= w.speed > .05; if (!on && goal !== null) { w.speed = Math.max(w.speed - first * dt, .012); if (base + w.speed * dt >= goal) base = goal, goal = null, w.speed = 0; } if (!on && goal === null && w.speed < 0 && rev === null) rev = Math.floor((base - .3) / EIGHTH) * EIGHTH; // stopped again while it was being dragged
      if (rev !== null && !on) { const left = base - rev; w.speed = Math.max(w.speed - .10 * dt, -DRAG, -Math.sqrt(.12 * Math.max(left, 0)) - .012); if (base + w.speed * dt <= rev) base = rev, rev = null, w.speed = 0, owes = false; }
      base += w.speed * dt; if (w.speed === 0 && Math.abs(base) >= 2 * Math.PI) base -= 2 * Math.PI * Math.trunc(base / (2 * Math.PI) + 1e-9);
      still = on || w.speed !== 0 ? 0 : still + dt; const back = still > 5 && !near, hold = owes ? .3 : -1; if (back && owes && rev === null && roots.every((r, i) => w.slide[i] <= r.clear + .34)) rev = base - BACK;
      for (let i = 0; i < n; i++) { const L = roots[i].long, p = w.slide[i]; if (on && time > delay[i]) w.rate[i] = Math.min(w.rate[i] + 1.9 * dt, 4, Math.sqrt(3 * Math.max(L - p, 0)) + .05); else if (back && p > 0 && p > (owes ? roots[i].clear + hold : 0)) w.rate[i] = -Math.min(Math.abs(Math.min(w.rate[i], 0)) + .5 * dt, .9, Math.sqrt(.8 * p) + .03); else w.rate[i] = 0;
        w.slide[i] = Math.min(Math.max(p + w.rate[i] * dt, 0), L); if (w.slide[i] === L && w.rate[i] > 0 || w.slide[i] === 0 && w.rate[i] < 0) w.rate[i] = 0; const s = on && p < 1.5 ? Math.min(time * 1.4, 1) : p === 0 ? tug * .6 : 0; w.shake[i] += (s - w.shake[i]) * Math.min(dt * 6, 1); if (w.shake[i] < .001 && !s) w.shake[i] = 0; } } };
  return w;
}
