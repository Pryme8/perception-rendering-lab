// Is the thread order a better order for the .rsp packet file than the progressive order?  node thread/packet_order.mjs
// The packet set is fixed; only the file order changes. Quantisation is that of resonant/index.html encode().
import zlib from 'node:zlib';
import { fastWalkIds, hilbert3d } from './fast_thread.mjs';

const HALF = 1.5, FIT = 1.15, TARGET = 12000, SEEDS = [11, 12, 13], L = 9;
let N = 0;   // packets in the current set
const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);

// ---------- shapes: return {p, n, c} for one area-uniform random point, plus the area
const colour = (x, y, z) => [.5 + .4 * Math.sin(3 * x + y), .5 + .4 * Math.sin(3 * y + 2 * z), .5 + .4 * Math.sin(2 * z - 3 * x)];
function sphere(rnd) {
  return { area: 4 * Math.PI * FIT * FIT, point() {
    const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z), n = [s * Math.cos(a), s * Math.sin(a), z], p = n.map(v => v * FIT);
    return { p, n, c: colour(...p) }; } };
}
function cube(rnd) {
  const h = .9, face = [[.8,.2,.2],[.2,.8,.2],[.2,.2,.8],[.8,.8,.2],[.8,.2,.8],[.2,.8,.8]];   // one flat colour per face
  return { area: 24 * h * h, point() {
    const f = rnd() * 6 | 0, ax = f >> 1, s = f & 1 ? 1 : -1, p = [0,0,0], n = [0,0,0];
    p[ax] = s * h; n[ax] = s; p[(ax+1)%3] = (2 * rnd() - 1) * h; p[(ax+2)%3] = (2 * rnd() - 1) * h;
    return { p, n, c: face[f] }; } };
}
function knot(rnd) {   // (2,3) torus knot tube
  const R = .72, r = .25, tube = .17, U = 600, V = 48;
  const curve = t => { const q = R + r * Math.cos(3 * t); return [q * Math.cos(2 * t), q * Math.sin(2 * t), r * Math.sin(3 * t) * 1.3]; };
  const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const surf = (t, a) => { const c = curve(t), d = curve(t + 1e-4), e = curve(t - 1e-4), T = unit(d.map((v, i) => v - e[i]));
    const B = unit(cross(T, [c[0], c[1], 0])), M = cross(B, T), n = M.map((v, i) => v * Math.cos(a) + B[i] * Math.sin(a));
    return { p: c.map((v, i) => v + tube * n[i]), n }; };
  const jac = (t, a) => { const e = 1e-4, x = surf(t+e, a).p, y = surf(t-e, a).p, z = surf(t, a+e).p, w = surf(t, a-e).p;
    return Math.hypot(...cross(x.map((v, i) => (v - y[i]) / (2*e)), z.map((v, i) => (v - w[i]) / (2*e)))); };
  let max = 0, sum = 0;
  for (let i = 0; i < U; i++) for (let j = 0; j < V; j++) { const J = jac(2*Math.PI*i/U, 2*Math.PI*j/V); max = Math.max(max, J); sum += J; }
  return { area: sum / (U * V) * 4 * Math.PI * Math.PI, point() {
    for (;;) { const t = 2 * Math.PI * rnd(), a = 2 * Math.PI * rnd(); if (rnd() * max * 1.02 > jac(t, a)) continue;
      const s = surf(t, a); return { ...s, c: colour(...s.p) }; } } };
}

// ---------- the packet set: resonant's progressive() on 6N scattered points
const d2 = (a, i, b, j) => (a[i*3]-b[j*3])**2 + (a[i*3+1]-b[j*3+1])**2 + (a[i*3+2]-b[j*3+2])**2;
function makeSet(shape, seed) {
  const S = shape(seeded(seed)), M = TARGET * 6, P = new Float64Array(M * 3), cand = [];
  for (let i = 0; i < M; i++) { const s = S.point(); cand.push(s); P.set(s.p, i * 3); }
  const rFinal = Math.sqrt(.5 * S.area / TARGET), taken = new Uint8Array(M), order = [], level = [];
  for (let l = 0; l < L && order.length < TARGET; l++) {
    const r = rFinal * 2 ** ((L - 1 - l) / 2), grid = new Map();
    const key = (x, y, z) => x + 1024 * (y + 1024 * z), cell = i => [0, 1, 2].map(k => Math.floor((P[i*3+k] + 2) / r));
    const add = i => { const k = key(...cell(i)); grid.has(k) ? grid.get(k).push(i) : grid.set(k, [i]); };
    order.forEach(add);
    for (let i = 0; i < M && order.length < TARGET; i++) {
      if (taken[i]) continue; const [x, y, z] = cell(i); let ok = true;
      for (let a = -1; a <= 1 && ok; a++) for (let b = -1; b <= 1 && ok; b++) for (let c = -1; c <= 1 && ok; c++)
        for (const j of grid.get(key(x+a, y+b, z+c)) ?? []) if (d2(P, i, P, j) < r * r) { ok = false; break; }
      if (ok) { taken[i] = 1; add(i); order.push(i); level.push(l); }
    }
  }
  N = order.length;
  const pos = new Float64Array(N * 3), recs = order.map((j, i) => { pos.set(cand[j].p, i * 3); return record(cand[j]); });
  return { pos, recs, coarse: order.map(j => record(cand[j], 14, 8)), level, area: S.area };   // index order here IS the progressive order
}

// ---------- the record, quantised exactly as encode() does: 3 x u16 position, 2 x s16 octahedral normal, 3 x u8 colour
function record({ p, n, c }, posBits = 16, norBits = 16) {
  const q = p.map(v => Math.round((v / HALF * .5 + .5) * (2 ** posBits - 1)));
  const s = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]); let u = n[0] / s, v = n[1] / s;
  if (n[2] < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  const m = 2 ** (norBits - 1) - 1;
  return [...q, Math.round(u * m), Math.round(v * m), ...c.map(x => Math.round(Math.min(1, Math.sqrt(x)) * 255))];
}
const BITS = [16, 16, 16, 16, 16, 8, 8, 8];

// ---------- orders
const range = n => Array.from({ length: n }, (_, i) => i);
const morton = (pos, i) => { let m = 0; const q = [0,1,2].map(k => Math.min(1023, (pos[i*3+k] / HALF * .5 + .5) * 1024 | 0));
  for (let b = 9; b >= 0; b--) for (let k = 0; k < 3; k++) m = m * 2 + (q[k] >> b & 1); return m; };
const byMorton = (S, ids) => ids.map(i => [morton(S.pos, i), i]).sort((a, b) => a[0] - b[0]).map(a => a[1]);
const hilb = (pos, i) => { const q = [0,1,2].map(k => Math.min(1023, Math.max(0, (pos[i*3+k] / HALF * .5 + .5) * 1024 | 0))); return hilbert3d(q[0], q[1], q[2], 10); };
const byHilbert = (S, ids) => ids.map(i => [hilb(S.pos, i), i]).sort((a, b) => a[0] - b[0]).map(a => a[1]);
function walk(S, ids, start) {   // thread/index.html: exact nearest unvisited via balanced median-split kd-tree
  return fastWalkIds(S.pos, ids, start);
}
const levels = S => range(S.level.at(-1) + 1).map(l => range(N).filter(i => S.level[i] === l));
const threadOrder = S => levels(S).reduce((out, ids) => out.concat(walk(S, ids, out.length ? out.at(-1) : -1)), []);
function chunked(S, size, seed) {   // thread order in each level, cut into runs, runs shuffled
  const rnd = seeded(seed), out = []; let last = -1;
  for (const ids of levels(S)) {
    const w = walk(S, ids, last); last = w.at(-1);
    const runs = []; for (let i = 0; i < w.length; i += size) runs.push(w.slice(i, i + size));
    for (let i = runs.length - 1; i > 0; i--) { const j = rnd() * (i + 1) | 0; [runs[i], runs[j]] = [runs[j], runs[i]]; }
    for (const r of runs) out.push(...r);
  }
  return out;
}
function farthest(S) {
  const near = new Float64Array(N).fill(Infinity), out = []; let cur = 0;
  for (let k = 0; k < N; k++) { out.push(cur); near[cur] = -1; let best = 0, bd = -1;
    for (let i = 0; i < N; i++) { if (near[i] < 0) continue; const d = d2(S.pos, i, S.pos, cur); if (d < near[i]) near[i] = d; if (near[i] > bd) { bd = near[i]; best = i; } }
    cur = best; }
  return out;
}
function farthestLevelsWalk(S) {
  const fp = farthest(S), lvSizes = levels(S).map(a => a.length), out = [];
  let at = 0;
  for (const sz of lvSizes) {
    const slice = fp.slice(at, at + sz); at += sz;
    const w = walk(S, slice, out.length ? out.at(-1) : -1);
    for (const id of w) out.push(id);
  }
  return out;
}
const ORDERS = {
  'progressive (current file)': S => range(N),
  'farthest point': farthest,
  'Morton, whole file': S => byMorton(S, range(N)),
  '3D Hilbert, whole file': S => byHilbert(S, range(N)),
  'walk, whole file (no levels)': S => walk(S, range(N), -1),
  'thread (levels + walk)': threadOrder,
  'farthest levels + walk': farthestLevelsWalk,
  'levels + Morton': S => levels(S).flatMap(ids => byMorton(S, ids)),
  'levels + 3D Hilbert': S => levels(S).flatMap(ids => byHilbert(S, ids)),
  'levels + walk, runs of 32 shuffled': S => chunked(S, 32, 5),
  'levels + walk, runs of 8 shuffled': S => chunked(S, 8, 5),
};

// ---------- size
const bytesFor = v => v <= 0 ? 0 : Math.floor(Math.log2(v)) + 1;
function deltas(recs, order, bits) {   // wrapped difference to the previous record, zigzagged; first record against zero
  const out = [], prev = bits.map(() => 0);
  for (const i of order) out.push(recs[i].map((v, f) => { const m = 2 ** bits[f], h = m / 2;
    const d = ((v - prev[f]) % m + m + h) % m - h; prev[f] = v; return d >= 0 ? 2 * d : -2 * d - 1; }));
  return out;
}
function linearDeltas(recs, order, bits, alpha = 1) {   // 2nd-order predictor on positions: pred = prev + round(alpha * prevStep); 1st-order on normals/colour
  const out = [], prev = bits.map(() => 0), step = [0, 0, 0];
  let idx = 0;
  for (const i of order) {
    const row = recs[i].map((v, f) => {
      const m = 2 ** bits[f], h = m / 2;
      const pred = f < 3 && idx >= 2 ? prev[f] + Math.round(alpha * step[f]) : prev[f];
      const d = ((v - pred) % m + m + h) % m - h;
      if (f < 3) step[f] = idx >= 1 ? (((v - prev[f]) % m + m + h) % m - h) : 0;
      prev[f] = v;
      return d >= 0 ? 2 * d : -2 * d - 1;
    });
    out.push(row); idx++;
  }
  return out;
}
function planes(rows, bits) {   // one stream per field per byte, so deflate sees like with like
  const out = [];
  for (let f = 0; f < bits.length; f++) for (let b = 0; b < Math.ceil(bits[f] / 8); b++) for (const r of rows) out.push(r[f] >> 8 * b & 255);
  return Buffer.from(out);
}
const deflate = b => zlib.deflateRawSync(b, { level: 9 }).length;
function blockPacked(rows, block) {   // fixed width per field inside each block, plus one width byte per field per block
  let bits = 0;
  for (let s = 0; s < rows.length; s += block) { const g = rows.slice(s, s + block);
    for (let f = 0; f < 8; f++) bits += 8 + g.length * bytesFor(g.reduce((m, r) => Math.max(m, r[f]), 0)); }
  return bits / 8;
}
function rspBytes(recs, order) {
  const b = Buffer.alloc(N * 16);
  order.forEach((i, k) => { const r = recs[i], o = k * 16; for (let d = 0; d < 3; d++) b.writeUInt16LE(r[d], o + 2 * d);
    b.writeInt16LE(r[3], o + 6); b.writeInt16LE(r[4], o + 8); for (let d = 0; d < 3; d++) b[o + 12 + d] = r[5 + d]; });
  return b;
}
const CBITS = [14, 14, 14, 8, 8, 8, 8, 8];
function chunked9(S, rows) {   // cut where the progressive levels end, each piece compressed on its own
  let at = 0, sum = 0;
  for (const ids of levels(S)) { sum += deflate(planes(rows.slice(at, at + ids.length), BITS)); at += ids.length; }
  return sum;
}
function sizes(S, order) {
  const rows = deltas(S.recs, order, BITS);
  const widest = range(8).map(f => bytesFor(rows.reduce((m, r) => Math.max(m, r[f]), 0)));
  return {
    'deflated .rsp, no delta': deflate(rspBytes(S.recs, order)) / N,
    'delta, one width per field': widest.reduce((a, b) => a + b) / 8,
    'delta, widths per 128': blockPacked(rows, 128) / N,
    'delta + deflate': deflate(planes(rows, BITS)) / N,
    'linear(0.5) + deflate': deflate(planes(linearDeltas(S.recs, order, BITS, 0.5), BITS)) / N,
    'linear(1.0) + deflate': deflate(planes(linearDeltas(S.recs, order, BITS, 1.0), BITS)) / N,
    'delta + deflate, in 9 chunks': chunked9(S, rows) / N,
    'coarse 14/8 bit, delta + deflate': deflate(planes(deltas(S.coarse, order, CBITS), CBITS)) / N,
    'pos only': deflate(planes(rows.map(r => r.slice(0, 3)), [16,16,16])) / N,
    'nor only': deflate(planes(rows.map(r => r.slice(3, 5)), [16,16])) / N,
    'col only': deflate(planes(rows.map(r => r.slice(5)), [8,8,8])) / N,
  };
}

// ---------- level of detail: largest gap from any packet of the full set to the nearest kept one
const FRACS = [1/16, 1/4, 1/2];
const sweep = () => range(41).map(i => Math.round(N / 32 * 32 ** (i / 40)));   // N/32 .. N, log steps
function gaps(S, order, ks) {
  const near = new Float64Array(N).fill(Infinity), res = new Map(), far = new Map(), sorted = [...new Set(ks)].sort((a, b) => a - b); let done = 0;
  for (const k of sorted) {
    for (; done < k; done++) { const j = order[done]; for (let i = 0; i < N; i++) { const d = d2(S.pos, i, S.pos, j); if (d < near[i]) near[i] = d; } }
    // ratio to the covering radius of a perfect hexagonal arrangement of k points on this area
    // share of the full set farther than 0.75 x mean spacing from any kept packet (thinly covered area)
    far.set(k, 100 * near.reduce((a, b) => a + (b > .5625 * S.area / k), 0) / N);
    res.set(k, Math.sqrt(near.reduce((a, b) => Math.max(a, b), 0)) / Math.sqrt(2 * S.area / (3 * Math.sqrt(3) * k)));
  }
  return { res, far };
}
function lod(S, order) {
  const SWEEP = sweep(), ks = FRACS.map(f => Math.round(N * f)), { res: G, far } = gaps(S, order, ks.concat(SWEEP));
  return { '1/16': G.get(ks[0]), '1/4': G.get(ks[1]), '1/2': G.get(ks[2]), 'worst of 41': Math.max(...SWEEP.map(k => G.get(k))),
    'thin %, average of 41': SWEEP.reduce((a, k) => a + far.get(k), 0) / SWEEP.length, 'thin %, worst of 41': Math.max(...SWEEP.map(k => far.get(k))) };
}

// ---------- run
const SHAPES = { sphere, cube, knot }, all = {};
for (const [sn, shape] of Object.entries(SHAPES)) for (const seed of SEEDS) {
  const S = makeSet(shape, seed);
  for (const [on, make] of Object.entries(ORDERS)) {
    const order = make(S);
    if (new Set(order).size !== N) throw new Error('not a permutation: ' + on);
    ((all[on] ??= {})[sn] ??= []).push({ ...sizes(S, order), ...lod(S, order) });
  }
  console.error(sn, seed, 'done;', N, 'packets; levels', levels(S).map(a => a.length).join(' '));
}
const mean = (rows, k) => rows.reduce((a, r) => a + r[k], 0) / rows.length;
const table = (title, keys) => {
  console.log(`\n### ${title}\n\n| Order | Shape | ${keys.join(' | ')} |\n|---|---|${keys.map(() => '---').join('|')}|`);
  for (const [on, byShape] of Object.entries(all)) for (const [sn, rows] of Object.entries(byShape))
    console.log(`| ${on} | ${sn} | ${keys.map(k => mean(rows, k).toFixed(2)).join(' | ')} |`);
  console.log(`\nMean over shapes:\n\n| Order | ${keys.join(' | ')} |\n|---|${keys.map(() => '---').join('|')}|`);
  for (const [on, byShape] of Object.entries(all)) console.log(`| ${on} | ${keys.map(k => mean(Object.values(byShape).flat(), k).toFixed(2)).join(' | ')} |`);
};
table('Bytes per packet (record is 16; 13 carry data)', ['deflated .rsp, no delta', 'delta, one width per field', 'delta, widths per 128', 'delta + deflate', 'linear(0.5) + deflate', 'linear(1.0) + deflate', 'delta + deflate, in 9 chunks', 'coarse 14/8 bit, delta + deflate', 'pos only', 'nor only', 'col only']);
table('Prefix gap, as a multiple of a perfect arrangement (1 = ideal)', ['1/16', '1/4', '1/2', 'worst of 41', 'thin %, average of 41', 'thin %, worst of 41']);
const spread = Math.max(...Object.values(all).flatMap(b => Object.values(b).map(r => Math.max(...r.map(x => x['delta + deflate'])) - Math.min(...r.map(x => x['delta + deflate'])))));
console.log('\nLargest spread of delta+deflate between seeds:', spread.toFixed(3), 'bytes a packet');
