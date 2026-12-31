// The water in the aqueduct: how deep it stands and how fast it runs in every quarter metre of the channel (shallow water in one dimension). Gates hold it
// back, the overflow lets it out at the side, and whatever leaves the far end falls on the wheel. Nothing decides that the wheel gets water: it does or it does not.
export const CHANNEL = { x0: 14, x1: 38, bed: 9.88, y: 15.04, wide: 1.06, rim: .98, overflow: 21, main: 26.6 }; // plan metres
const G = 9.81, DX = .25;
export function createFlow({ spring = .36 } = {}) {
  const N = Math.round((CHANNEL.x1 - CHANNEL.x0) / DX), h = new Float64Array(N), u = new Float64Array(N + 1), q = new Float64Array(N + 1), cell = x => Math.floor((x - CHANNEL.x0) / DX), GATE = cell(CHANNEL.main), OUT = [cell(CHANNEL.overflow) - 1, cell(CHANNEL.overflow), cell(CHANNEL.overflow) + 1], HIST = 720, STEP = 1 / 120;
  const f = { N, DX, h, u, main: 0, overflow: 1, end: 0, side: 0, spill: 0, lost: 0, given: 0, past: { end: new Float32Array(HIST), side: new Float32Array(HIST) }, HIST, STEP, at: 0, // past: what left at each of the last 6 s, so a falling sheet has a front and a tail
    /** The furthest place with water in it. */
    get front() { let i = N - 1; while (i >= 0 && h[i] < .02) i--; return CHANNEL.x0 + (i + 1) * DX; }, get volume() { let v = 0; for (const a of h) v += a; return v * DX * CHANNEL.wide; } };
  function step() { const dt = STEP, w = CHANNEL.wide, give = spring * Math.min(1, Math.max(0, (CHANNEL.rim - .02 - h[0]) / .14)); q[0] = give / w; // with every gate shut the channel fills to the brim and holds the spring back: nothing runs out
    for (let i = 1; i < N; i++) { const a = h[i - 1], b = h[i], d = Math.max(u[i] > 0 ? a : b, u[i] === 0 ? Math.max(a, b) : 0); u[i] += -G * (b - a) / DX * dt; const m = .5 * (u[i] > 0 ? u[i] - u[i - 1] : u[i + 1] - u[i]) / DX * u[i] * dt; u[i] -= m; u[i] /= 1 + dt * (.012 * Math.abs(u[i]) / Math.max(d, .03) + .02); if (a < .003 && b < .003) u[i] = 0; u[i] = Math.max(-4, Math.min(4, u[i])); q[i] = u[i] * (u[i] > 0 ? a : b);
      if (i === GATE) { const most = .62 * f.main * CHANNEL.rim * Math.sqrt(2 * G * Math.max(a, b)); if (Math.abs(q[i]) > most) q[i] = Math.sign(q[i]) * most, u[i] = q[i] / Math.max(u[i] > 0 ? a : b, .01); } }
    q[N] = h[N - 1] * Math.sqrt(G * h[N - 1]); u[N] = Math.sqrt(G * h[N - 1]); // it leaves over the free edge
    for (let i = 0; i < N; i++) { const have = h[i] * DX / dt, out = Math.max(q[i + 1], 0) + Math.max(-q[i], 0); if (out > have) { const k = have / out; if (q[i + 1] > 0) q[i + 1] *= k; if (q[i] < 0) q[i] *= k; } } let side = 0, spill = 0;
    for (let i = 0; i < N; i++) { h[i] += (q[i] - q[i + 1]) * dt / DX; if (OUT.includes(i)) { const o = Math.min(1.9 * f.overflow * Math.max(h[i], 0) ** 1.5 * dt / w, h[i]); h[i] -= o; side += o * DX * w / dt; } if (h[i] > CHANNEL.rim) { spill += (h[i] - CHANNEL.rim) * DX * w / dt; h[i] = CHANNEL.rim; } if (h[i] < 1e-6) h[i] = 0; }
    f.end = q[N] * w; f.side = side; f.spill = spill; f.given += give * dt; f.lost += (f.end + side + spill) * dt; f.at = (f.at + 1) % HIST; f.past.end[f.at] = f.end; f.past.side[f.at] = side; }
  let left = 0; f.step = dt => { left = Math.min(left + dt, .1); while (left >= STEP) step(), left -= STEP; }; for (let i = 0; i < 30 * 120; i++) step(); return f; // it has been running like this for ages
}
