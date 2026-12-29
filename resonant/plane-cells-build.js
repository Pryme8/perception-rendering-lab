// Two-plane cells for the light grid: every occupied voxel keeps at most K flat pieces of surface.
// Each piece fills its voxel, is cut by its neighbour piece (outside or inside corner), and may carry
// an 8-bit mask that says which octants of the voxel the surface really enters.
// Triangles are clipped exactly to sub-voxels first, so areas, centres and masks are not guessed.

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
const toF16 = v => {
  f32[0] = v; const x = u32[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 127, m = x & 0x7fffff;
  if (e > 15) return s | 0x7bff;
  if (e < -14) return e < -24 ? s : s | ((m | 0x800000) >>> (-14 - e + 13));
  return s | ((e + 15) << 10) | (m >>> 13);
};
const pack2 = (a, b) => (toF16(a) | (toF16(b) << 16)) >>> 0;

const octBits = (x, y, z) => {              // two 7-bit numbers
  const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l;
  if (z < 0) { const t = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = t; }
  return Math.round((a * .5 + .5) * 126) | (Math.round((b * .5 + .5) * 126) << 7); };
const octQ = (x, y, z, bits) => {           // normal rounded the way a packed cell would store it
  const M = (1 << bits) - 2, l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l;
  if (z < 0) { const t = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = t; }
  a = Math.round((a * .5 + .5) * M) / M * 2 - 1; b = Math.round((b * .5 + .5) * M) / M * 2 - 1;
  let c = 1 - Math.abs(a) - Math.abs(b);
  if (c < 0) { const t = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = t; }
  const n = Math.hypot(a, b, c) || 1; return [a / n, b / n, c / n];
};

// Sutherland-Hodgman against one axis plane; poly is a flat [x,y,z,...] array
const A = new Float64Array(96), B = new Float64Array(96);
function clipAxis(src, n, dst, ax, lim, keepAbove) {
  let m = 0;
  for (let i = 0; i < n; i++) {
    const p = i * 3, q = ((i + 1) % n) * 3;
    const dp = keepAbove ? src[p + ax] - lim : lim - src[p + ax], dq = keepAbove ? src[q + ax] - lim : lim - src[q + ax];
    if (dp >= 0) { dst[m * 3] = src[p]; dst[m * 3 + 1] = src[p + 1]; dst[m * 3 + 2] = src[p + 2]; m++; }
    if ((dp >= 0) !== (dq >= 0)) { const t = dp / (dp - dq); for (let c = 0; c < 3; c++) dst[m * 3 + c] = src[p + c] + (src[q + c] - src[p + c]) * t; m++; }
  }
  return m;
}

/** Clip all triangles to sub-voxels (2 per voxel side) and return one record per triangle and sub-voxel. */
export function clipTriangles(soup, sampleTexel, gMin, gMax, dims, cutouts) {
  const t0 = performance.now(), D = dims.map(d => d * 2), cs = [0, 1, 2].map(a => (gMax[a] - gMin[a]) / D[a]);
  let cap = 1 << 21, n = 0;
  let cell = new Int32Array(cap), tri = new Int32Array(cap), dat = new Float32Array(cap * 7);   // area, centre, albedo
  const { nT, pos, uv, texOf, flagsOf, tintOf, texs } = soup, tot = { area: 0 };
  const P = new Float64Array(9);
  for (let t = 0; t < nT; t++) {
    for (let k = 0; k < 9; k++) P[k] = pos[t * 9 + k];
    const e1 = [P[3] - P[0], P[4] - P[1], P[5] - P[2]], e2 = [P[6] - P[0], P[7] - P[1], P[8] - P[2]];
    const N = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]], nl = Math.hypot(...N);
    if (nl < 1e-10) continue;
    const d00 = e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2, d01 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2], d11 = e2[0] ** 2 + e2[1] ** 2 + e2[2] ** 2, den = d00 * d11 - d01 * d01;
    const lo = [0, 0, 0], hi = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.max(0, Math.min(D[a] - 1, Math.floor((Math.min(P[a], P[a + 3], P[a + 6]) - gMin[a]) / cs[a])));
      hi[a] = Math.max(0, Math.min(D[a] - 1, Math.floor((Math.max(P[a], P[a + 3], P[a + 6]) - gMin[a]) / cs[a])));
    }
    const un = [N[0] / nl, N[1] / nl, N[2] / nl], pd = un[0] * P[0] + un[1] * P[1] + un[2] * P[2];
    const tol = .5001 * (Math.abs(un[0]) * cs[0] + Math.abs(un[1]) * cs[1] + Math.abs(un[2]) * cs[2]);
    const tx = texOf[t], isCut = cutouts && (flagsOf[t] & 2);
    for (let z = lo[2]; z <= hi[2]; z++) for (let y = lo[1]; y <= hi[1]; y++) for (let x = lo[0]; x <= hi[0]; x++) {
      const bx = gMin[0] + x * cs[0], by = gMin[1] + y * cs[1], bz = gMin[2] + z * cs[2];
      if (Math.abs(un[0] * (bx + cs[0] / 2) + un[1] * (by + cs[1] / 2) + un[2] * (bz + cs[2] / 2) - pd) > tol) continue;
      let m = 3; A.set(P);
      m = clipAxis(A, m, B, 0, bx, true); m = clipAxis(B, m, A, 0, bx + cs[0], false);
      m = clipAxis(A, m, B, 1, by, true); m = clipAxis(B, m, A, 1, by + cs[1], false);
      m = clipAxis(A, m, B, 2, bz, true); m = clipAxis(B, m, A, 2, bz + cs[2], false);
      if (m < 3) continue;
      let ar = 0, cx = 0, cy = 0, cz = 0;
      for (let i = 1; i + 1 < m; i++) {
        const o = i * 3, u = [A[o] - A[0], A[o + 1] - A[1], A[o + 2] - A[2]], v = [A[o + 3] - A[0], A[o + 4] - A[1], A[o + 5] - A[2]];
        const a = .5 * Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
        ar += a; cx += a * (A[0] + A[o] + A[o + 3]) / 3; cy += a * (A[1] + A[o + 1] + A[o + 4]) / 3; cz += a * (A[2] + A[o + 2] + A[o + 5]) / 3;
      }
      if (ar < 1e-9) continue;
      cx /= ar; cy /= ar; cz /= ar;
      // colour: centre plus the points half way to each corner
      let r = 0, g = 0, b = 0, ok = 0; const S = m + 1;
      for (let i = 0; i < S; i++) {
        const w = i === m ? 1 : .5, qx = i === m ? cx : (cx + A[i * 3]) * w, qy = i === m ? cy : (cy + A[i * 3 + 1]) * w, qz = i === m ? cz : (cz + A[i * 3 + 2]) * w;
        let c0 = .72, c1 = .72, c2 = .72;
        if (tx >= 0 && texs[tx]) {
          const vx = qx - P[0], vy = qy - P[1], vz = qz - P[2], d20 = vx * e1[0] + vy * e1[1] + vz * e1[2], d21 = vx * e2[0] + vy * e2[1] + vz * e2[2];
          const bu = (d11 * d20 - d01 * d21) / den, bv = (d00 * d21 - d01 * d20) / den, bw = 1 - bu - bv, o = t * 6;
          const c = sampleTexel(texs[tx], uv[o] * bw + uv[o + 2] * bu + uv[o + 4] * bv, uv[o + 1] * bw + uv[o + 3] * bu + uv[o + 5] * bv);
          if (isCut && c[3] < .42) continue;
          c0 = c[0]; c1 = c[1]; c2 = c[2];
        }
        r += c0; g += c1; b += c2; ok++;
      }
      if (!ok) continue;
      if (n >= cap) { cap *= 2; const g1 = (C, a, k) => { const q = new C(cap * k); q.set(a); return q; }; cell = g1(Int32Array, cell, 1); tri = g1(Int32Array, tri, 1); dat = g1(Float32Array, dat, 7); }
      cell[n] = (z * D[1] + y) * D[0] + x; tri[n] = t;
      const o = n * 7; dat[o] = ar * ok / S; dat[o + 1] = cx; dat[o + 2] = cy; dat[o + 3] = cz;
      dat[o + 4] = Math.min(1, r / ok * tintOf[t * 3]); dat[o + 5] = Math.min(1, g / ok * tintOf[t * 3 + 1]); dat[o + 6] = Math.min(1, b / ok * tintOf[t * 3 + 2]);
      tot.area += dat[o]; n++;
    }
  }
  return { n, cell, tri, dat, D, area: tot.area, ms: Math.round(performance.now() - t0) };
}

/** Fit at most K planes a voxel. opts: K, cut (corner rule), mask (octants), quant (round as in 64 bits). */
export function buildPlaneCells(soup, frags, gMin, gMax, dims, opts = {}) {
  const t0 = performance.now(), { K = 2, cut = true, mask = true, quant = false } = opts;
  const [FX, FY, FZ] = dims, F = FX * FY * FZ, D = frags.D, cs = [0, 1, 2].map(a => (gMax[a] - gMin[a]) / dims[a]), cl = Math.hypot(...cs) / Math.sqrt(3);
  const { n, cell, tri, dat } = frags, pos = soup.pos, fl = soup.flagsOf;
  // sort records by voxel
  const cid = new Int32Array(n), oct = new Uint8Array(n), start = new Uint32Array(F + 1);
  for (let i = 0; i < n; i++) {
    const c = cell[i], z = Math.floor(c / (D[0] * D[1])), r = c - z * D[0] * D[1], y = Math.floor(r / D[0]), x = r - y * D[0];
    const q = ((z >> 1) * FY + (y >> 1)) * FX + (x >> 1); cid[i] = q; oct[i] = (x & 1) | ((y & 1) << 1) | ((z & 1) << 2); start[q + 1]++;
  }
  for (let c = 0; c < F; c++) start[c + 1] += start[c];
  const at = start.slice(), ord = new Uint32Array(n); for (let i = 0; i < n; i++) ord[at[cid[i]]++] = i;

  const range = new Uint32Array(F), CX = FX >> 2, CY = FY >> 2, CZ = FZ >> 2, coarse = new Uint32Array(CX * CY * CZ * 2);
  let cap = 1 << 19, nE = 0, occ = 0, geomPlanes = 0, cuts = [0, 0, 0], wanted = [0, 0, 0, 0, 0, 0], fitErr = 0, fitArea = 0;
  let G = new Float32Array(cap * 8), GU = new Uint32Array(G.buffer), C = new Float32Array(cap * 16), CU = new Uint32Array(C.buffer);
  const pack = quant ? new Uint32Array(1 << 23) : null, NRM = new Float64Array(3);
  const nrm = t => { const o = t * 9, ax = pos[o + 3] - pos[o], ay = pos[o + 4] - pos[o + 1], az = pos[o + 5] - pos[o + 2], bx = pos[o + 6] - pos[o], by = pos[o + 7] - pos[o + 1], bz = pos[o + 8] - pos[o + 2];
    const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, l = Math.hypot(x, y, z) || 1; NRM[0] = x / l; NRM[1] = y / l; NRM[2] = z / l; };
  let N = new Float64Array(3 * 4096), own = new Uint8Array(4096);

  for (let c = 0; c < F; c++) {
    const s = start[c], m = start[c + 1] - s; if (!m) continue;
    if (m * 3 > N.length) { N = new Float64Array(m * 6); own = new Uint8Array(m * 2); }
    for (let i = 0; i < m; i++) { nrm(tri[ord[s + i]]); N[i * 3] = NRM[0]; N[i * 3 + 1] = NRM[1]; N[i * 3 + 2] = NRM[2]; }
    // cost of describing record i by plane p: distance (in voxels) and turned normal
    const cost = (p, i) => { const o = ord[s + i] * 7, ds = fl[tri[ord[s + i]]] & 1;
      let dn = p.n[0] * N[i * 3] + p.n[1] * N[i * 3 + 1] + p.n[2] * N[i * 3 + 2]; if (ds) dn = Math.abs(dn);
      const h = (p.n[0] * dat[o + 1] + p.n[1] * dat[o + 2] + p.n[2] * dat[o + 3] - p.d) / cl; return 4 * h * h + .5 * (1 - dn); };
    const refit = (k, p) => { let x = 0, y = 0, z = 0, w = 0, qx = 0, qy = 0, qz = 0, r = 0, g = 0, b = 0, dw = 0, mk = 0;
      for (let i = 0; i < m; i++) if (own[i] === k) { const id = ord[s + i], o = id * 7, a = dat[o], ds = fl[tri[id]] & 1;
        const sg = ds && p && p.n[0] * N[i * 3] + p.n[1] * N[i * 3 + 1] + p.n[2] * N[i * 3 + 2] < 0 ? -1 : 1;
        x += sg * a * N[i * 3]; y += sg * a * N[i * 3 + 1]; z += sg * a * N[i * 3 + 2]; w += a; if (ds) dw += a;
        qx += a * dat[o + 1]; qy += a * dat[o + 2]; qz += a * dat[o + 3]; r += a * dat[o + 4]; g += a * dat[o + 5]; b += a * dat[o + 6]; mk |= 1 << oct[id]; }
      if (!w) return null; const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l; qx /= w; qy /= w; qz /= w;
      return { n: [x, y, z], d: x * qx + y * qy + z * qz, q: [qx, qy, qz], w, alb: [r / w, g / w, b / w], ds: dw > .5 * w, mk }; };
    // first plane: largest area by facing direction; further planes: worst described record
    const fa = [0, 0, 0, 0, 0, 0], fc = i => { const x = N[i * 3], y = N[i * 3 + 1], z = N[i * 3 + 2], ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z); return ax >= ay && ax >= az ? (x >= 0 ? 0 : 1) : ay >= az ? (y >= 0 ? 2 : 3) : (z >= 0 ? 4 : 5); };
    for (let i = 0; i < m; i++) fa[fc(i)] += dat[ord[s + i] * 7];
    const bf = fa.indexOf(Math.max(...fa)); for (let i = 0; i < m; i++) own[i] = fc(i) === bf ? 0 : 255;
    let P = [refit(0, null)];
    for (;;) {
      for (let it = 0; it < 4; it++) {
        for (let i = 0; i < m; i++) { let b = 1e9, k = 0; for (let j = 0; j < P.length; j++) { const e = cost(P[j], i); if (e < b) { b = e; k = j; } } own[i] = k; }
        P = P.map((p, k) => refit(k, p) || p);
      }
      let tot = 0, ar = 0, wv = 0, wi = -1;
      for (let i = 0; i < m; i++) { const a = dat[ord[s + i] * 7], e = cost(P[own[i]], i) * a; tot += e; ar += a; if (e > wv) { wv = e; wi = i; } }
      if (P.length >= K || tot < .004 * ar || wi < 0) { fitErr += tot; fitArea += ar; break; }
      const o = ord[s + wi] * 7, nn = [N[wi * 3], N[wi * 3 + 1], N[wi * 3 + 2]];
      P.push({ n: nn, d: nn[0] * dat[o + 1] + nn[1] * dat[o + 2] + nn[2] * dat[o + 3], q: [dat[o + 1], dat[o + 2], dat[o + 3]], w: 1e-9, alb: [.5, .5, .5], ds: false, mk: 0 });
    }
    for (let i = 0; i < m; i++) { let b = 1e9, k = 0; for (let j = 0; j < P.length; j++) { const e = cost(P[j], i); if (e < b) { b = e; k = j; } } own[i] = k; }
    { const Q = P.map((p, k) => refit(k, p)), to = []; P = []; Q.forEach((p, k) => { to[k] = P.length; if (p) P.push(p); }); for (let i = 0; i < m; i++) own[i] = to[own[i]]; }
    const z = Math.floor(c / (FX * FY)), rr = c - z * FX * FY, y = Math.floor(rr / FX), x = rr - y * FX;
    // 64-bit form: normal 14 bits, offset from the voxel centre 9, two-sided 1, octants 8, colour 24, cuts 6.
    // The centre of area is not stored; the light is worked out at the middle of the occupied octants instead.
    const cc = [gMin[0] + (x + .5) * cs[0], gMin[1] + (y + .5) * cs[1], gMin[2] + (z + .5) * cs[2]], R = .9 * Math.max(...cs);
    if (quant) for (const p of P) { const b = octBits(...p.n); p.n = octQ(...p.n, 7); const off = p.n[0] * (p.q[0] - cc[0]) + p.n[1] * (p.q[1] - cc[1]) + p.n[2] * (p.q[2] - cc[2]), oq = Math.round((Math.max(-1, Math.min(1, off / R)) * .5 + .5) * 510);
      p.d = (oq / 510 * 2 - 1) * R + p.n[0] * cc[0] + p.n[1] * cc[1] + p.n[2] * cc[2]; p.alb = p.alb.map(v => (Math.round(Math.sqrt(v) * 255) / 255) ** 2);
      let k = 0; const mid = [0, 0, 0]; for (let o = 0; o < 8; o++) if (p.mk >> o & 1) { k++; for (let a = 0; a < 3; a++) mid[a] += (o >> a & 1) - .5; } for (let a = 0; a < 3; a++) p.q[a] = cc[a] + mid[a] / k * cs[a] * .5;
      p.w0 = (b | (oq << 14) | ((p.ds ? 1 : 0) << 23) | (p.mk << 24)) >>> 0; p.w1 = p.alb.reduce((q, v, a) => q | (Math.round(Math.sqrt(v) * 255) << (8 * a)), 0); }
    for (const p of P) { const h = p.n[0] * p.q[0] + p.n[1] * p.q[1] + p.n[2] * p.q[2] - p.d; for (let k = 0; k < 3; k++) p.q[k] -= h * p.n[k]; }   // anchor exactly on the plane
    // corner rule: a piece whose records lie (almost) wholly on one side of a neighbour's plane is cut there
    const cutsOf = P.map((p, k) => { const list = []; list.bits = 0; let sh = 0; if (!cut) return list;
      for (let j = 0; j < P.length; j++) { const q = P[j]; if (j === k) continue; sh += 2; if (Math.abs(p.n[0] * q.n[0] + p.n[1] * q.n[1] + p.n[2] * q.n[2]) > .94) continue;
        let beh = 0, fro = 0, all = 0; for (let i = 0; i < m; i++) if (own[i] === k) { const o = ord[s + i] * 7, h = q.n[0] * dat[o + 1] + q.n[1] * dat[o + 2] + q.n[2] * dat[o + 3] - q.d; all += dat[o]; if (h < .03 * cl) beh += dat[o]; if (h > -.03 * cl) fro += dat[o]; }
        const op = beh > .92 * all ? 1 : fro > .92 * all ? -1 : 0; cuts[op + 1]++; if (op) { list.push([op, q]); list.bits |= (op > 0 ? 1 : 2) << (sh - 2); } }
      return list; });
    const first = nE; geomPlanes += P.length; occ++; wanted[Math.min(5, P.length)]++;
    for (let k = 0; k < P.length; k++) {
      const p = P[k];
      for (const sg of p.ds ? [1, -1] : [1]) {
        if (nE >= cap) { cap *= 2; const a = new Float32Array(cap * 8); a.set(G); G = a; GU = new Uint32Array(G.buffer); const b = new Float32Array(cap * 16); b.set(C); C = b; CU = new Uint32Array(C.buffer); }
        const o = nE * 8, nx = p.n[0] * sg, ny = p.n[1] * sg, nz = p.n[2] * sg;
        G[o] = p.q[0]; G[o + 1] = p.q[1]; G[o + 2] = p.q[2]; G[o + 3] = 9;                       // radius 9 m: no disc
        GU[o + 4] = pack2(nx, ny); GU[o + 5] = pack2(nz, p.ds ? 1 : 0); GU[o + 6] = pack2(p.alb[0], p.alb[1]); GU[o + 7] = pack2(p.alb[2], 0);
        // up to three cut half-spaces, each keeping dot(m, x) <= e, then the octant mask
        const co = nE * 16; for (let j = 0; j < 3; j++) { const [op, q] = cutsOf[k][j] || []; if (op) { C[co + j * 4] = op * q.n[0]; C[co + j * 4 + 1] = op * q.n[1]; C[co + j * 4 + 2] = op * q.n[2]; C[co + j * 4 + 3] = op * q.d + .02 * cl; } else C[co + j * 4 + 3] = 1; }
        if (quant) { pack[nE * 2] = p.w0; pack[nE * 2 + 1] = (p.w1 | (cutsOf[k].bits << 24)) >>> 0; }
        CU[co + 12] = mask ? p.mk : 255; nE++;
      }
    }
    const cnt = Math.min(15, nE - first); range[c] = ((first << 4) | cnt) >>> 0;
    const ci = ((z >> 2) * CY + (y >> 2)) * CX + (x >> 2), bit = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3); coarse[ci * 2 + (bit >> 5)] |= 1 << (bit & 31);
  }
  return { dims, coarseMask: coarse, fineRange: range, vSurfGeom: G.slice(0, nE * 8), cut: C.slice(0, nE * 16), pack: pack && pack.slice(0, nE * 2), nSurfels: nE, occCells: occ, geomPlanes, cuts, perCell: wanted, fitErr: fitErr / fitArea, buildMs: Math.round(performance.now() - t0) };
}
