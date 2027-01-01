// The temple's loudspeakers. Every sound has a place; what stands between it and the ear muffles it, and the room one stands in answers with the echo that
// bake-echo.mjs worked out from its own stones. This file only plays: what makes a sound, and how loud, is hear.js.
// ctx may be an OfflineAudioContext and now() a clock of one's own: the recorder writes a whole playthrough that way, with exactly the same rules.
// Loudness: a sound of strength 1 is as loud as -23 LUFS to someone who stands `ref` metres off, whatever its file contains (tools/temple_loudness.py).
// Files: audio/temple (tools/make_temple_sounds.py) and audio/scene (tools/make_sounds.py); credits: audio/CREDITS.md.
const OWN = new URL('../audio/temple/', import.meta.url).href, OLD = new URL('../audio/scene/', import.meta.url).href, SHARED = { 'fall-a': 0, 'fall-b': 0, cascade: 0, hum: 0, bed: 0, drip: 5, pop: 6, creak: 4, pebbles: 3, splash: 1, rustle: 4 };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
/** Fetches everything while the player still reads the menu; decoding waits for the first click. */
export async function loadSounds(echo, version = '') {
  const [own, trim] = await Promise.all(['sounds.json', 'trim.json'].map(f => fetch(OWN + f + version).then(r => r.json()))), files = new Map(), counts = {}, failed = [], get = (dir, n) => files.set(n, fetch(dir + n + '.ogg').then(r => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); }).catch(e => { failed.push(n + ': ' + e.message); return null; }));
  for (const [dir, list] of [[OLD, Object.entries(SHARED)], [OWN, Object.entries(own).map(([k, v]) => [k, v.n ?? 0])]]) for (const [k, n] of list) { counts[k] = n; if (n) for (let i = 0; i < n; i++) get(dir, `${k}-${i}`); else get(dir, k); }
  return { files, counts, trim, failed, echo: await fetch(echo).then(r => r.json()) };
}
/** Noise shaped like the baked curves: [left, right], low, middle and high pitches each with their own. */
function answer(ctx, q) {
  const sr = ctx.sampleRate, n = Math.floor(q.E[0].length * q.bin * sr), b = ctx.createBuffer(2, n, sr), cut = [450, 2600].map(f => 1 - Math.exp(-2 * Math.PI * f / sr)); let sum = 0;
  for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); let a = 0, m = 0; for (let i = 0; i < n; i++) { const w = Math.random() * 2 - 1, u = i / sr / q.bin, k = Math.min(Math.floor(u), q.E[0].length - 2), f = u - k; a += (w - a) * cut[0]; m += (w - m) * cut[1]; const g = j => q.E[j][k] * (1 - f) + q.E[j][k + 1] * f; d[i] = a * 1.7 * g(0) + (m - a) * 1.7 * g(1) + (w - m) * g(2); sum += d[i] * d[i]; } }
  const k = 1 / Math.sqrt(sum / 2 + 1e-9); for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); for (let i = 0; i < n; i++) d[i] *= k; } return b; // all rooms equally strong here; hear.js says how much each one answers
}
export async function createSound({ ctx, data, solid, now = () => ctx.currentTime, hrtf = true }) {
  const gain = (v, to) => { const g = ctx.createGain(); g.gain.value = v; if (to) g.connect(to); return g; }, low = (f, to) => { const q = ctx.createBiquadFilter(); q.type = 'lowpass'; q.frequency.value = f; q.frequency.automationRate = 'k-rate'; q.Q.value = .5; if (to) q.connect(to); return q; };
  const buffers = new Map(); await Promise.all([...data.files].map(async ([n, f]) => { const a = await f; if (a) buffers.set(n, await ctx.decodeAudioData(a.slice(0)).catch(e => { data.failed.push(n + ': ' + e.message); return null; })); }));
  const guard = ctx.createDynamicsCompressor(); guard.threshold.value = -9; guard.knee.value = 8; guard.ratio.value = 8; guard.attack.value = .003; guard.release.value = .25;
  // what the guard lets through above full strength would be cut off flat, which sounds torn: bend it instead. Up to .8 nothing changes
  const half = gain(.5), soft_ = ctx.createWaveShaper(), bent = new Float32Array(4097); for (let i = 0; i < 4097; i++) { const x = i / 1024 - 2, a = Math.abs(x); bent[i] = Math.sign(x) * (a < .8 ? a : .8 + .18 * Math.tanh((a - .8) / .18)); } soft_.curve = bent; guard.connect(half); half.connect(soft_); soft_.connect(ctx.destination);
  const volume = gain(1, guard), master = gain(0, volume), water = low(20000, master), near = gain(1, water), all = gain(1, water), rooms = {}; // water: everything heard while the head is under
  for (const n in data.echo) { const c = ctx.createConvolver(); c.normalize = false; c.buffer = answer(ctx, data.echo[n]); rooms[n] = { in: gain(0, c), c, on: false, v: 0, rest: 0 }; }
  const wet = gain(1), dry = ctx.createBiquadFilter(); dry.type = 'highpass'; dry.frequency.value = 170; dry.Q.value = .6; wet.connect(dry); // a room this long would drown everything in rumble
  for (const n in rooms) dry.connect(rooms[n].in);
  const glide = (a, v, s) => a.setTargetAtTime(v, now(), s), put = ctx.startRendering ? (a, v) => a.setValueAtTime(v, now()) : (a, v) => { a.value = v; }; /* places jump in small steps: a gliding one makes every panner work sample by sample */ let ear = [0, 13, 0], under = false, shots = 0, turn = 0; const loops = new Map(), log = { shots: 0, most: 0, blocked: 0 };
  const panner = (at, ref, to) => { const p = ctx.createPanner(); p.panningModel = hrtf ? 'HRTF' : 'equalpower'; p.distanceModel = 'inverse'; p.refDistance = ref; p.rolloffFactor = 1; p.positionX.value = at[0]; p.positionY.value = at[1]; p.positionZ.value = at[2]; p.connect(to); return p; };
  /** How freely a sound comes from there: 1 in sight, less the more stone is in between; looked for beside the straight line too, because sound goes round corners. */
  const open = at => { const d = at.map((v, i) => v - ear[i]), l = Math.hypot(...d); if (l < .8) return 1; let n = 0; const side = [-d[2] / l, 0, d[0] / l], w = Math.min(l * .25, 2.2); for (const [a, b] of [[0, 0], [w, 0], [-w, 0], [0, w]]) { const e = d.map((v, i) => v + side[i] * a + (i === 1 ? b : 0)), m = Math.hypot(...e); if (solid.ray(...ear, ...e.map(v => v / m || 1e-9), m - .6) >= m - .61) n += a || b ? .5 : 1; } return Math.min(n / 1.5, 1); };
  const tone = (free, l) => (700 + 17300 * free * free) * Math.exp(-l / 90) + 200;
  const api = { ctx, buffers, loops, rooms, log, master, failed: data.failed, get ear() { return ear; },
    /** Keeps a loop as it is meant to be right now. id: one voice; at: where, or null for everywhere; ref: how many metres off it is half as loud; reach: how much of it the room gets. */
    loop(id, file, at, v, { rate = 1, ref = 3, reach = .5, soft = .12, through = false } = {}) {
      v *= data.trim[file] ?? 1; if (at && v * ref / Math.max(Math.hypot(...at.map((a, i) => a - ear[i])), ref) < .02) v = 0; // too faint to be worth a voice
      let q = loops.get(id); if (!q) { if (v < .003) return; const b = buffers.get(file); if (!b) return; q = { file, v: 0, rate, at: at?.slice(), free: 1, seen: 0, idle: 0 }; q.g = gain(0); if (at) { q.f = low(18000, q.d = gain(1, q.p = panner(at, ref, all))); q.g.connect(q.f); q.send = gain(0, wet); q.g.connect(q.send); } else q.g.connect(near); q.s = ctx.createBufferSource(); q.s.buffer = b; q.s.loop = true; q.s.playbackRate.value = rate; q.s.connect(q.g); q.s.start(now(), Math.random() * b.duration); loops.set(id, q); if (at && !through) q.free = open(at); q.fresh = true; }
      if (Math.abs(v - q.v) > .004 + .02 * q.v || v === 0 && q.v) { glide(q.g.gain, v, soft); q.v = v; } if (Math.abs(rate - q.rate) > .01) { glide(q.s.playbackRate, rate, soft); q.rate = rate; }
      if (at && q.at.some((a, i) => Math.abs(a - at[i]) > .05)) { put(q.p.positionX, at[0]); put(q.p.positionY, at[1]); put(q.p.positionZ, at[2]); q.at = at.slice(); } q.through = through; q.reach = reach; q.ref = ref;
      q.idle = v ? 0 : q.idle + 1; if (q.idle > 60) { q.s.stop(now() + .1); const { g, p, d, send } = q; setTimeout(() => { g.disconnect(); d?.disconnect(); p?.disconnect(); send?.disconnect(); }, ctx.startRendering ? 1e8 : 400); loops.delete(id); } },
    shot(name, at, v = 1, { rate = 1, ref = 2.5, reach = .6, wide = .06, late = 0 } = {}) {
      const n = data.counts[name], b = buffers.get(n ? `${name}-${Math.floor(Math.random() * n)}` : name); if (!b || v < .01 || shots > 26) return; const l = Math.hypot(...at.map((a, i) => a - ear[i])), free = l < 1.2 ? 1 : open(at), g = gain(v * (data.trim[name] ?? 1) * (.35 + .65 * free)), p = panner(at, ref, all), s = ctx.createBufferSource(), t = now() + late; if (v * ref / Math.max(l, ref) < .004) return;
      s.buffer = b; s.playbackRate.value = rate * (1 + wide * (Math.random() * 2 - 1)); s.connect(g); const f = low(tone(free, l), p); g.connect(f); const w = gain(reach * Math.min(1, 6 / (l + 4)), wet); g.connect(w); s.start(t); shots++; log.shots++; log.most = Math.max(log.most, shots); const off = () => { shots--; }; if (ctx.startRendering) api.ends.push(t + b.duration / rate); else s.onended = () => { off(); g.disconnect(); w.disconnect(); p.disconnect(); }; api.heard?.(name, at, v); },
    ends: [],
    /** eye: where the ear is; yaw, pitch as the player has them. */
    head(eye, yaw, pitch) { ear = eye; const L = ctx.listener, c = Math.cos(pitch), s = Math.sin(pitch), set = (k, v) => put(L[k], v); set('positionX', eye[0]); set('positionY', eye[1]); set('positionZ', eye[2]); set('forwardX', Math.sin(yaw) * c); set('forwardY', s); set('forwardZ', -Math.cos(yaw) * c); set('upX', -Math.sin(yaw) * s); set('upY', c); set('upZ', Math.cos(yaw) * s); },
    /** Twenty times a second. dived: the head is under water; answers: { hall: .4, ... } how much each room answers. */
    listen(dived, answers) {
      if (dived !== under) { under = dived; glide(water.frequency, dived ? 420 : 20000, .05); glide(all.gain, dived ? .5 : 1, .08); }
      for (const n in rooms) { const q = rooms[n], v = answers[n] ?? 0; if (Math.abs(v - q.v) > .01 || !v && q.v) { q.v = v; glide(q.in.gain, v, .35); if (v && !q.on) q.c.connect(water), q.on = true; }
        // an echo is the dearest sound there is, and a room once entered kept working for good: when its last echo has died away it rests
        q.rest = v ? 0 : q.rest + 1; if (q.on && q.rest > (q.c.buffer.duration + 3) * 20) q.c.disconnect(), q.on = false; }
      if (ctx.startRendering) { const t = now(); api.ends = api.ends.filter(e => e > t); shots = api.ends.length; }
      // two voices a turn are asked what stands between them and the ear
      const A = [...loops.values()].filter(q => q.p && q.v > 0), one = q => { const l = Math.hypot(...q.at.map((v, i) => v - ear[i])), f = q.through ? 1 : open(q.at); q.free += (f - q.free) * (q.fresh ? 1 : .5); if (f < .5) log.blocked++; const F = tone(q.free, l), W = q.reach * Math.min(1, (q.ref + 2) / (l * .5 + 2)) * (.45 + .55 * q.free), D = .4 + .6 * q.free; if (q.fresh || Math.abs(F - q.F) > .04 * q.F) glide(q.f.frequency, q.F = F, q.fresh ? .001 : .15); if (q.fresh || Math.abs(W - q.W) > .02) glide(q.send.gain, q.W = W, .15); if (q.fresh || Math.abs(D - q.D) > .03) glide(q.d.gain, q.D = D, .15); q.fresh = false; }; for (const q of A) if (q.fresh) one(q); for (let i = 0; i < 2 && A.length; i++) one(A[turn++ % A.length]); },
    fade(v, s = .4) { master.gain.cancelScheduledValues(now()); glide(master.gain, v, s / 3); }, set volume(v) { glide(volume.gain, v, .05); } };
  return api;
}
