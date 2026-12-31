// Little films: when something wakes up, the camera leaves the walker's eyes, shows it, and comes back to exactly where it left.
//   film.play([{ eye: [x, y, z], to: [x, y, z], look: [x, y, z], lookTo, time: 3, fov, until: () => done, most: 8 }, ...], whenOver)
// eye drifts to `to` during a shot. A shot lasts `time` seconds, and with `until` it waits for that as well, never longer than `most`. From one place to the
// next the camera glides when the way is open and the turn is small, and goes through black when stones are between. skip() returns at once. No graphics: it only says where to look from.
const ease = t => t * t * (3 - 2 * t), mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), aim = (e, l) => { const d = l.map((v, i) => v - e[i]), h = Math.hypot(d[0], d[2]); return [Math.atan2(d[0], -d[2]), Math.atan2(d[1], h)]; }, near = (a, b) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a));
export function createFilm(solid, FOV) {
  // open: not only the line itself, but room for the camera all around it
  const open = (a, b) => { const d = b.map((v, i) => v - a[i]), l = Math.hypot(...d); if (l < .05) return true; const u = d.map(v => v / l || 1e-9), h = Math.hypot(u[0], u[2]) || 1, side = [-u[2] / h, 0, u[0] / h], up = [side[1] * u[2] - side[2] * u[1], side[2] * u[0] - side[0] * u[2], side[0] * u[1] - side[1] * u[0]], clear = (x, y, l1) => solid.ray(...a.map((v, i) => v + side[i] * x + up[i] * y), ...u, l1) >= l1 - .02;
    return clear(0, 0, l) && (l < 1 || [[.25, 0], [-.25, 0], [0, .25], [0, -.25]].every(q => clear(...q, l))); }, GLIDE = 1.5, DARK = .35, FAR = .9; // a wide turn makes one dizzy: past 50 degrees it goes through black
  let shots = null, i = 0, t = 0, over = null, move = null, now = null; const view = (s, k) => { const u = Math.min(k / s.time, 1), eye = mix(s.eye, s.to ?? s.eye, ease(u)), [yaw, pitch] = aim(eye, mix(s.look, s.lookTo ?? s.look, ease(u))); return { eye, yaw, pitch, fov: s.fov ?? FOV }; };
  // the way from the view one has to the next one
  const go = (a, b, quick) => { const l = Math.hypot(...a.eye.map((v, k) => v - b.eye[k])), turn = Math.hypot(near(a.yaw, b.yaw) - a.yaw, a.pitch - b.pitch); move = { a, glide: !quick && turn < FAR && open(a.eye, b.eye), t: 0, time: 1 }; move.time = move.glide ? Math.min(Math.max(GLIDE, l / 6, turn / .42), 3.2) : quick ? DARK * 1.4 : DARK * 2; };
  const api = { dark: 0, get on() { return !!shots; }, get shot() { return shots ? i : -1; },
    play(list, done, from) { if (shots) return false; shots = list; over = done; i = 0; t = 0; now = from; go(from, view(shots[0], 0)); return true; },
    skip() { if (!shots || i >= shots.length) return; i = shots.length; t = 0; move = null; api.hurry = true; },
    /** me: what the walker sees now ({ eye, yaw, pitch, fov }). Returns what to show, or null when no film runs. */
    step(dt, me) { if (!shots) return null; const last = i >= shots.length; if (last && !move) go(now, me, api.hurry);
      const target = last ? me : view(shots[i], t);
      if (move) { move.t += dt; const u = Math.min(move.t / move.time, 1), { a } = move; if (move.glide) { const k = ease(u); now = { eye: mix(a.eye, target.eye, k), yaw: a.yaw + (near(a.yaw, target.yaw) - a.yaw) * k, pitch: a.pitch + (target.pitch - a.pitch) * k, fov: a.fov + (target.fov - a.fov) * k }; api.dark = 0; } else { now = u < .5 ? a : target; api.dark = ease(1 - Math.abs(2 * u - 1)); }
        if (u >= 1) { move = null; api.dark = 0; if (last) { shots = null; api.hurry = false; const f = over; over = null; f?.(); return null; } } return now; }
      t += dt; now = view(shots[i], t); const s = shots[i]; if ((t >= s.time && (!s.until || s.until())) || t >= (s.most ?? 1e9)) { i++; t = 0; if (i < shots.length) go(now, view(shots[i], 0)); } return now; } };
  return api;
}
