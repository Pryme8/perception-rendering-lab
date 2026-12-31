// Which lamps can light a place at all? A surface used to ask every fire, glowing mushroom and bright eye, for every pixel. Here the whole temple is cut into blocks of
// one metre, and each keeps a list (64 marks) of the lamps in reach whose baked shadow picture (bake-lamps.mjs) lets any light through to it. When in doubt a lamp stays on the list.
const half = (() => { const t = new Float32Array(65536); for (let h = 0; h < 65536; h++) { const e = h >> 10 & 31, m = h & 1023; t[h] = (h & 32768 ? -1 : 1) * (e ? e === 31 ? 65504 : 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024); } return t; })();
/** lights: [{ at, reach, tile }], tile -1: no shadows. raw: the pictures, T by T dots of four half numbers. Returns four numbers of 16 marks for each block. */
export function whoLights({ lo, hi, lights, raw, T }) {
  const N = lo.map((v, i) => hi[i] - v), out = new Float32Array(N[0] * N[1] * N[2] * 4), R = Math.sqrt(3) / 2; let kept = 0, near = 0;
  lights.forEach(({ at, reach, tile }, k) => {
    // the furthest any ray of the picture gets, at every size
    let mips = null; if (tile >= 0) { mips = [new Float32Array(T * T)]; for (let i = 0; i < T * T; i++) { const o = 4 * (tile * T * T + i); mips[0][i] = half[raw[o]] <= 0 ? 0 : Math.max(half[raw[o + 1]], half[raw[o + 2]], half[raw[o + 3]]); } for (let n = T >> 1, a = mips[0]; n >= 4; n >>= 1) { const b = new Float32Array(n * n), w = n * 2; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const o = 2 * y * w + 2 * x; b[y * n + x] = Math.max(a[o], a[o + 1], a[o + w], a[o + w + 1]); } mips.push(b); a = b; } }
    const from = at.map((v, i) => Math.max(0, Math.floor(v - reach - lo[i]))), to = at.map((v, i) => Math.min(N[i] - 1, Math.floor(v + reach - lo[i]))), ch = k >> 4, bit = 1 << (k & 15);
    for (let y = from[1]; y <= to[1]; y++) for (let z = from[2]; z <= to[2]; z++) for (let x = from[0]; x <= to[0]; x++) {
      const dx = lo[0] + x + .5 - at[0], dy = lo[1] + y + .5 - at[1], dz = lo[2] + z + .5 - at[2], qx = Math.max(Math.abs(dx) - .5, 0), qy = Math.max(Math.abs(dy) - .5, 0), qz = Math.max(Math.abs(dz) - .5, 0); if (qx * qx + qy * qy + qz * qz > reach * reach) continue; near++;
      if (mips) { const t = Math.hypot(dx, dy, dz), need = (t - R) * .95 - .92; if (need > 0) { const s = Math.abs(dx) + Math.abs(dy) + Math.abs(dz); let u = dx / s, v = dz / s; if (dy < 0) { const a = (1 - Math.abs(v)) * (dx >= 0 ? 1 : -1), b = (1 - Math.abs(u)) * (dz >= 0 ? 1 : -1); u = a; v = b; } const px = u * (T / 2 - 1) + T / 2 - .5, py = v * (T / 2 - 1) + T / 2 - .5, r = R / t * T * .75 + 2; // so many dots the block covers at most
          if (px - r > 1 && py - r > 1 && px + r < T - 2 && py + r < T - 2) { const l = Math.min(Math.max(Math.ceil(Math.log2(r)), 0), mips.length - 1), n = T >> l, m = mips[l]; let far = 0; for (let j = Math.floor(py - r) >> l; j <= Math.floor(py + r) >> l; j++) for (let i = Math.floor(px - r) >> l; i <= Math.floor(px + r) >> l; i++) far = Math.max(far, m[j * n + i]); if (far <= need) continue; } } }
      kept++; out[4 * ((y * N[2] + z) * N[0] + x) + ch] += bit; } });
  return { N, marks: out, kept, near };
}
