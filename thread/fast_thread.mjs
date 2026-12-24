// Shared exact nearest-unvisited walk ("one thread") using a balanced median-split KD-tree
// with live subtree counts and in-leaf swap-removal. Handles non-uniform clouds (LiDAR scans,
// sparse splats, flat surfaces) in O(N log N) without degrading on clustered or sparse geometry.
export function fastThreadOrder(q, n, A = null, ch = 0, w = 0, startPos = null) {
  if (n <= 1) return n ? [0] : [];
  const LEAF = 16;
  const maxNodes = Math.max(4, Math.ceil(n / (LEAF >> 1)) * 2 + 8);
  const perm = new Int32Array(n);
  for (let i = 0; i < n; i++) perm[i] = i;
  const axis = new Int8Array(maxNodes);
  const split = new Float64Array(maxNodes);
  const left = new Int32Array(maxNodes);
  const right = new Int32Array(maxNodes);
  const cnt = new Int32Array(maxNodes);
  const parent = new Int32Array(maxNodes);
  const leafOf = new Int32Array(n);
  const posInPerm = new Int32Array(n);
  let nodeCount = 0;

  // Quickselect (3-way Dutch National Flag partition with median-of-3 pivot): guaranteed O(N) even with duplicates.
  function nthElement(lo, hi, target, ax) {
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      const a = q[perm[lo] * 3 + ax], b = q[perm[mid] * 3 + ax], c = q[perm[hi - 1] * 3 + ax];
      const piv = (a <= b ? (b <= c ? b : (a <= c ? c : a)) : (a <= c ? a : (b <= c ? c : b)));
      let lt = lo, i = lo, gt = hi - 1;
      while (i <= gt) {
        const v = q[perm[i] * 3 + ax];
        if (v < piv) { const t = perm[lt]; perm[lt] = perm[i]; perm[i] = t; lt++; i++; }
        else if (v > piv) { const t = perm[gt]; perm[gt] = perm[i]; perm[i] = t; gt--; }
        else i++;
      }
      if (target < lt) hi = lt;
      else if (target > gt) lo = gt + 1;
      else return;
    }
  }

  function build(s, e, par) {
    const u = nodeCount++;
    parent[u] = par;
    cnt[u] = e - s;
    if (e - s <= LEAF) {
      axis[u] = -1;
      left[u] = s;
      right[u] = e;
      for (let p = s; p < e; p++) { const id = perm[p]; leafOf[id] = u; posInPerm[id] = p; }
      return u;
    }
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let p = s; p < e; p++) {
      const o = perm[p] * 3, x = q[o], y = q[o + 1], z = q[o + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    const ax = dx >= dy && dx >= dz ? 0 : dy >= dz ? 1 : 2;
    const mid = (s + e) >> 1;
    nthElement(s, e, mid, ax);
    axis[u] = ax;
    split[u] = q[perm[mid] * 3 + ax];
    left[u] = build(s, mid, u);
    right[u] = build(mid, e, u);
    return u;
  }

  build(0, n, -1);

  const drop = id => {
    const u = leafOf[id], p = posInPerm[id], last = --right[u];
    if (p !== last) { const mv = perm[last]; perm[p] = mv; posInPerm[mv] = p; }
    for (let a = u; a >= 0; a = parent[a]) cnt[a]--;
  };

  let qx = 0, qy = 0, qz = 0, curIdx = -1, best = -1, bd = Infinity;
  function search(u) {
    const ax = axis[u];
    if (ax < 0) {
      const s = left[u], e = right[u];
      for (let p = s; p < e; p++) {
        const j = perm[p], o = j * 3;
        const dx = q[o] - qx, dy = q[o + 1] - qy, dz = q[o + 2] - qz;
        let d = dx * dx + dy * dy + dz * dz;
        if (w > 0 && curIdx >= 0 && d < bd) {
          let ss = 0;
          const a0 = j * ch, b0 = curIdx * ch;
          for (let k = 0; k < ch; k++) { const df = A[a0 + k] - A[b0 + k]; ss += df * df; }
          d += w * ss;
        }
        if (d < bd) { bd = d; best = j; }
      }
      return;
    }
    const diff = (ax === 0 ? qx : ax === 1 ? qy : qz) - split[u];
    const first = diff <= 0 ? left[u] : right[u];
    const second = diff <= 0 ? right[u] : left[u];
    if (cnt[first] > 0) search(first);
    if (cnt[second] > 0 && diff * diff < bd) search(second);
  }

  const nearestTo = (x, y, z, ci) => {
    qx = x; qy = y; qz = z; curIdx = ci; best = -1; bd = Infinity;
    search(0);
    return best;
  };

  const order = new Int32Array(n);
  let cur = startPos ? nearestTo(startPos[0], startPos[1], startPos[2], -1) : 0;
  order[0] = cur; drop(cur);
  for (let step = 1; step < n; step++) {
    const o = cur * 3;
    const nxt = nearestTo(q[o], q[o + 1], q[o + 2], cur);
    order[step] = nxt; drop(nxt); cur = nxt;
  }
  return Array.from(order);
}

export function fastWalkIds(pos, ids, startIdx = -1) {
  const m = ids.length;
  if (m <= 1) return ids.slice();
  const q = new Float64Array(m * 3);
  for (let k = 0; k < m; k++) { const i = ids[k] * 3; q[k * 3] = pos[i]; q[k * 3 + 1] = pos[i + 1]; q[k * 3 + 2] = pos[i + 2]; }
  const startPos = startIdx >= 0 ? [pos[startIdx * 3], pos[startIdx * 3 + 1], pos[startIdx * 3 + 2]] : null;
  const ord = fastThreadOrder(q, m, null, 0, 0, startPos);
  return ord.map(k => ids[k]);
}

// Exact 3D Hilbert curve index via Skilling (2004) AxesToTranspose (bits <= 16 -> <= 48 bits, exact in IEEE-754 Float64).
export function hilbert3d(x, y, z, bits = 16) {
  let X0 = x, X1 = y, X2 = z;
  const M = 1 << (bits - 1);
  for (let Q = M; Q > 1; Q >>= 1) {
    const P = Q - 1;
    if (X0 & Q) X0 ^= P;
    if (X1 & Q) X0 ^= P;
    else { const t = (X0 ^ X1) & P; X0 ^= t; X1 ^= t; }
    if (X2 & Q) X0 ^= P;
    else { const t = (X0 ^ X2) & P; X0 ^= t; X2 ^= t; }
  }
  X1 ^= X0; X2 ^= X1;
  let t = 0;
  for (let Q = M; Q > 1; Q >>= 1) if (X2 & Q) t ^= Q - 1;
  X0 ^= t; X1 ^= t; X2 ^= t;
  let h = 0;
  for (let b = bits - 1; b >= 0; b--) {
    h = h * 8 + ((((X0 >> b) & 1) << 2) | (((X1 >> b) & 1) << 1) | ((X2 >> b) & 1));
  }
  return h;
}

export function hilbertOrder(q, n, bits = 16) {
  const b = Math.min(bits, 16), sh = Math.max(0, bits - 16);
  const key = new Float64Array(n);
  for (let i = 0; i < n; i++) key[i] = hilbert3d(q[i * 3] >> sh, q[i * 3 + 1] >> sh, q[i * 3 + 2] >> sh, b);
  return Array.from({ length: n }, (_, i) => i).sort((a, b2) => key[a] - key[b2]);
}
