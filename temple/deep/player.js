// The person you are. An upright capsule whose lower end hangs one step above the ground: what is lower than a step never touches it, and a handful of looks
// straight down under the feet find the ground, so stairs, rubble and joints between slabs are walked over smoothly. Deep water carries it.
export const BODY = { tall: 1.8, eye: 1.66, wide: .30, step: .45, walk: 2.9, run: 5.0, swim: 1.9, jump: 3.5, reach: 1.25, float: 1.42 };
const G = 9.8, FEET = [[0, 0]]; for (let i = 0; i < 8; i++) FEET.push([Math.cos(i * Math.PI / 4) * .19, Math.sin(i * Math.PI / 4) * .19]);
/** water(x, z): height of the water there, or -Infinity. */
export function createPlayer(solid, water = () => -Infinity) {
  const n = [0, 0, 0], col = [0, 0, 0], list = [], p = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, pitch: 0, ground: false, swim: false, depth: 0, lift: 0, bob: 0, climb: null, on: null, safe: null, hit: 0, fell: 0 }, B = BODY;
  /** Highest ground under the feet that is not above `top`; nothing found: -Infinity. */
  function floor(x, top, z, deep = 1.2) {
    let best = -Infinity, on = null, what = null; solid.near(x - .2, top - deep, z - .2, x + .2, top + .02, z + .2, list);
    for (const s of list) for (const [a, b] of FEET) { const c = solid.column(s, x + a, z + b, col); if (c && c[1] <= top && c[1] > best && c[2] > .5) best = c[1], on = s.body, what = s.item ?? s.body?.item ?? null; } floor.on = on; if (best > -Infinity) floor.what = what?.p ?? null; return best;
  }
  /** Pushes a place out of everything solid; returns how much was in the way. */
  function clear(q, slide) {
    let deepest = 0; const r = B.wide; for (let k = 0; k < 5; k++) {
      solid.near(q.x - r, q.y + B.step, q.z - r, q.x + r, q.y + B.tall, q.z + r, list); let m = -.0005, X = 0, Y = 0, Z = 0;
      for (const s of list) { const d = solid.apart(s, q.x, q.y + B.step + r, q.y + B.tall - r, q.z, n) - r; if (d < m) m = d, X = n[0], Y = n[1], Z = n[2]; }
      if (m > -.001) return deepest; if (!k) deepest = -m; if (Math.abs(Y) < .72) { const l = Math.hypot(X, Z) || 1; m /= l; X /= l; Z /= l; Y = 0; }      // a slanted edge pushes aside, never up or down
      q.x -= X * m; q.y -= Y * m; q.z -= Z * m; if (slide) { const v = q.vx * X + q.vy * Y + q.vz * Z; if (v < 0) q.vx -= v * X, q.vy -= v * Y, q.vz -= v * Z; } } return deepest;
  }
  /** How deep a body standing here would still be inside something. */
  function inside(x, y, z) { const r = B.wide; solid.near(x - r, y + B.step, z - r, x + r, y + B.tall, z + r, list); let m = 0; for (const s of list) m = Math.max(m, r - solid.apart(s, x, y + B.step + r, y + B.tall - r, z, n)); return m; }
  const fits = (x, y, z) => { const r = B.wide - .03; solid.near(x - r, y + B.step, z - r, x + r, y + B.tall, z + r, list); for (const s of list) if (solid.apart(s, x, y + B.step + r, y + B.tall - r, z, n) < r - .02) return false; return true; };
  /** Something to pull yourself onto, straight ahead. */
  function ledge(dx, dz, high) { for (const far of [.45, .6, .8]) { const x = p.x + dx * far, z = p.z + dz * far, y = floor(x, p.y + high, z, high - B.step); if (y > p.y + B.step && fits(x, y + .02, z) && fits(p.x, y + .02, p.z)) return { x, y, z }; } return null; }
  function step(dt, k) {
    if (p.climb) { const c = p.climb; c.t = Math.min(c.t + dt / c.time, 1); const u = Math.min(c.t / .65, 1), f = Math.max((c.t - .5) / .5, 0), e = a => a * a * (3 - 2 * a); p.y = c.y0 + (c.y + .01 - c.y0) * e(u); p.x = c.x0 + (c.x - c.x0) * e(f); p.z = c.z0 + (c.z - c.z0) * e(f); if (c.t === 1) p.climb = null, p.ground = true, p.vx = p.vy = p.vz = 0; return; }
    const sy = Math.sin(p.yaw), cy = Math.cos(p.yaw); let wx = sy * k.fwd + cy * k.side, wz = -cy * k.fwd + sy * k.side; const l = Math.hypot(wx, wz); if (l > 1) wx /= l, wz /= l;      // yaw 0 looks along -z, turning right is positive
    p.depth = Math.max(water(p.x, p.z) - p.y, 0); const swim = p.swim = p.depth > (p.swim ? B.float - .12 : B.float) , wade = Math.min(p.depth / B.float, 1), v = swim ? B.swim * (k.run ? 1.35 : 1) : (k.run ? B.run : B.walk) * (1 - .5 * wade), a = 1 - Math.exp(-dt * (swim ? 3.5 : p.ground ? 12 : 2));
    p.vx += (wx * v - p.vx) * a; p.vz += (wz * v - p.vz) * a; const push = l > .3 ? [wx / Math.hypot(wx, wz), wz / Math.hypot(wx, wz)] : null;
    if (swim) { const want = k.dive ? -1.5 : k.fwd > 0 && p.pitch < -.75 && !k.jump ? 1.5 * Math.sin(p.pitch) /* looking down and swimming on takes one under, from the surface too */ : p.depth > B.float + .25 ? (k.jump ? 1.7 : k.fwd > 0 && p.pitch < -.5 && p.depth > B.float + .4 ? 1.5 * Math.sin(p.pitch) : .55) : (p.depth - B.float) * 4; p.vy += (want - p.vy) * (1 - Math.exp(-dt * 4)); p.ground = false; }
    else { p.vy -= G * dt * (1 - .6 * wade); if (k.jump && p.ground) p.vy = B.jump * (1 - .35 * wade), p.ground = false; }
    if (push && (swim ? p.depth < B.float + .5 : k.jump || !p.ground) && p.hit > 0) { const c = ledge(push[0], push[1], swim || p.depth > .6 ? 2.7 : B.reach); if (c) { p.climb = { ...c, x0: p.x, y0: p.y, z0: p.z, t: 0, time: .35 + .3 * (c.y - p.y) }; return; } }
    if (p.on && p.ground) { const w = p.on.was, m = p.on.m; if (w !== m) { const x = p.x - w[12], z = p.z - w[14], c = w[0] * m[0] + w[2] * m[2], s = w[0] * m[2] - w[2] * m[0], q = Math.hypot(c, s) || 1; p.x = m[12] + (x * c - z * s) / q; p.z = m[14] + (x * s + z * c) / q; p.y += m[13] - w[13]; } }      // carried by what you stand on
    const x0 = p.x, y0 = p.y, z0 = p.z; p.x += p.vx * dt; p.z += p.vz * dt; p.y += p.vy * dt; p.hit = clear(p, true);
    if (p.y < y0 + p.vy * dt - 1e-4) p.vy = Math.min(p.vy, 0);
    const down = p.ground ? .32 : Math.max(-p.vy * dt, 0) + .02, g = floor(p.x, Math.max(p.y, y0) + B.step, p.z, B.step + down + .1);
    if (p.vy <= 0 && g > -1e9 && p.y - g < down && (!swim || g > p.y)) { const rise = g - (p.ground ? y0 : p.y); if (rise > .04 && !fits(p.x, g, p.z)) { if (fits(x0, y0, z0) && floor(x0, y0 + B.step, z0, B.step + .3) < y0 + .04) p.x = x0, p.z = z0, p.vx = p.vz = 0; p.y = y0; p.vy = 0; p.ground = true; p.hit = 1; } else { if (p.ground) p.lift -= rise; p.y = g; if (!p.ground) p.fell = -p.vy; p.vy = 0; p.ground = true; p.on = floor.on; p.under = floor.what; } } else { p.ground = false; p.on = null; }
    // too narrow, or too low for the head: one does not get in, rather than get stuck; and whoever is squeezed all the same is back at the last roomy place after half a second
    if (p.hit > 0 && !p.on) { const now = inside(p.x, p.y, p.z), old = now > .03 ? inside(x0, y0, z0) : 0; if (now > .03 && old < now) { p.vx = p.vz = 0; if (inside(x0, p.y, z0) < now - .01) p.x = x0, p.z = z0; else if (y0 <= p.y + .3) p.x = x0, p.y = y0, p.z = z0, p.vy = Math.min(p.vy, 0), p.hit = 1; } p.tight = now > .05 ? (p.tight ?? 0) + dt : 0; if (p.tight > .5 && p.roomy) Object.assign(p, p.roomy, { vx: 0, vy: 0, vz: 0, tight: 0 }); } else { p.tight = 0; if (p.ground && !p.on && p.hit <= 0) p.roomy = { x: p.x, y: p.y, z: p.z }; }
    if (p.y < -14 && p.safe) Object.assign(p, p.safe, { vx: 0, vy: 0, vz: 0 }); else if (p.ground && Math.random() < dt) p.safe = { x: p.x, y: p.y, z: p.z };      // out of the world: back to the last ground
    p.lift *= Math.exp(-dt * 8.5); const go = p.ground ? Math.hypot(p.vx, p.vz) : 0; p.bob += go * dt * 2.1; p.sway = (p.sway ?? 0) + ((go > .4 ? 1 : 0) - (p.sway ?? 0)) * (1 - Math.exp(-dt * 6));
  }
  let left = 0;
  return { p, floor, fits, clear, step, put(x, y, z, yaw = 0, pitch = 0) { Object.assign(p, { x, y, z, yaw, pitch, vx: 0, vy: 0, vz: 0, climb: null, swim: false, ground: false, lift: 0, on: null, tight: 0, roomy: null, safe: { x, y, z } }); },
    /** k: fwd and side -1..1, jump, run, dive. Always the same small steps, whatever the frame rate. */
    update(dt, k) { left = Math.min(left + dt, .1); while (left >= 1 / 120) { step(1 / 120, k); left -= 1 / 120; } }, eye: () => [p.x, p.y + p.lift + B.eye + (p.sway ?? 0) * .022 * Math.sin(p.bob * 2), p.z] };
}
