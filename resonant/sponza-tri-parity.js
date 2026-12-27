// Apples-to-apples Traditional Triangle Feature-Parity Module for Sponza:
//   1. Fast 8-bin SAH BVH2 builder over 262,267 triangles or simplified ~15k proxy (32 B nodes, 64 B tris)
//   2. Spatial vertex-clustering mesh simplifier (zero deps, preserves linear albedo + watertight corners)
//   3. 6 x 512^2 Dual-Paraboloid hardware depth shadow maps for 3 dynamic swinging lanterns
//   4. O(1) 32x16x24 x 6-face Ambient-Cube probe bake from the 7,340-surfel GI grid (DDGI-style O(1) lookup)
//   5. SAH Triangle BVH Multi-Bounce GI (exact same 7,340 surfels x 32 hemisphere rays/frame as wave-packet GI)
//   6. Multi-Bounce Path-Traced Ground-Truth Reference at the 7,340 GI surfels (512 stratified rays x 4 bounces)
//   7. Full-feature Triangle fragment shaders: DP-shadowed+GI, BVH-shadowed+GI, and Hybrid (Tris + Surfel GI + DDA)

// Zero external shader imports — self-contained acesTonemap helper matching sponza-shaders.js
const PARITY_ACES = /* wgsl */`
fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}
`;

// ============================================================ Spatial Vertex-Clustering Mesh Simplifier (Zero Deps)
// Generates a watertight ~10k-20k triangle GI proxy from Sponza's 262,267 triangles, preserving area-weighted linear albedo & doubleSided flags.
export function simplifySoupVertexCluster(soup, sampleAlbedoFn, opts = {}) {
  const t0 = performance.now();
  const targetTris = opts.targetTris ?? 15000;
  const minTris = opts.minTris ?? 10000;
  const maxTris = opts.maxTris ?? 20000;
  const nT = soup.nT;
  const pos = soup.pos, uv = soup.uv, texOf = soup.texOf, flagsOf = soup.flagsOf, tintOf = soup.tintOf;
  const bMin = soup.bMin || [-20, -2, -12], bMax = soup.bMax || [20, 16, 12];

  // Precompute per-triangle area, area-weighted normal, & linear albedo once
  const triArea = new Float32Array(nT);
  const triNor = new Float32Array(nT * 3);
  const triCol = new Float32Array(nT * 3);
  const colTmp = [0.7, 0.7, 0.7];
  for (let i = 0; i < nT; i++) {
    const p = i * 9;
    const e1x = pos[p + 3] - pos[p], e1y = pos[p + 4] - pos[p + 1], e1z = pos[p + 5] - pos[p + 2];
    const e2x = pos[p + 6] - pos[p], e2y = pos[p + 7] - pos[p + 1], e2z = pos[p + 8] - pos[p + 2];
    const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
    triArea[i] = Math.hypot(cx, cy, cz) * 0.5;
    triNor[i * 3] = cx * 0.5; triNor[i * 3 + 1] = cy * 0.5; triNor[i * 3 + 2] = cz * 0.5;
    if (soup.col) {
      triCol[i * 3] = soup.col[i * 3]; triCol[i * 3 + 1] = soup.col[i * 3 + 1]; triCol[i * 3 + 2] = soup.col[i * 3 + 2];
    } else if (sampleAlbedoFn) {
      const uo = i * 6;
      const tu = (uv[uo] + uv[uo + 2] + uv[uo + 4]) / 3;
      const tv = (uv[uo + 1] + uv[uo + 3] + uv[uo + 5]) / 3;
      sampleAlbedoFn(texOf[i], tu, tv, tintOf[i * 3], tintOf[i * 3 + 1], tintOf[i * 3 + 2], colTmp);
      triCol[i * 3] = colTmp[0]; triCol[i * 3 + 1] = colTmp[1]; triCol[i * 3 + 2] = colTmp[2];
    } else {
      triCol[i * 3] = 0.72; triCol[i * 3 + 1] = 0.72; triCol[i * 3 + 2] = 0.72;
    }
  }

  const VCAP = 131072, VMASK = VCAP - 1;
  const vHead = new Int32Array(VCAP);
  const TCAP = 131072, TMASK = TCAP - 1;
  const tHead = new Int32Array(TCAP);

  const clusterAt = (cellSize) => {
    const inv = 1 / cellSize;
    vHead.fill(-1);
    let vCap = 32768;
    let vkx = new Int32Array(vCap), vky = new Int32Array(vCap), vkz = new Int32Array(vCap), vNext = new Int32Array(vCap);
    let vsx = new Float64Array(vCap), vsy = new Float64Array(vCap), vsz = new Float64Array(vCap), vsw = new Float64Array(vCap);
    let nV = 0;

    const getCluster = (x, y, z, w) => {
      const ix = Math.floor((x - bMin[0]) * inv) | 0;
      const iy = Math.floor((y - bMin[1]) * inv) | 0;
      const iz = Math.floor((z - bMin[2]) * inv) | 0;
      const h = ((Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) >>> 0) & VMASK;
      for (let id = vHead[h]; id >= 0; id = vNext[id]) {
        if (vkx[id] === ix && vky[id] === iy && vkz[id] === iz) {
          vsx[id] += x * w; vsy[id] += y * w; vsz[id] += z * w; vsw[id] += w;
          return id;
        }
      }
      if (nV >= vCap) {
        const nc = vCap * 2;
        const gI = a => { const b = new Int32Array(nc); b.set(a); return b; };
        const gF = a => { const b = new Float64Array(nc); b.set(a); return b; };
        vkx = gI(vkx); vky = gI(vky); vkz = gI(vkz); vNext = gI(vNext);
        vsx = gF(vsx); vsy = gF(vsy); vsz = gF(vsz); vsw = gF(vsw);
        vCap = nc;
      }
      const id = nV++;
      vkx[id] = ix; vky[id] = iy; vkz[id] = iz;
      vsx[id] = x * w; vsy[id] = y * w; vsz[id] = z * w; vsw[id] = w;
      vNext[id] = vHead[h]; vHead[h] = id;
      return id;
    };

    const triC0 = new Int32Array(nT), triC1 = new Int32Array(nT), triC2 = new Int32Array(nT);
    for (let i = 0; i < nT; i++) {
      const p = i * 9;
      const w = Math.max(triArea[i], 1e-6);
      triC0[i] = getCluster(pos[p], pos[p + 1], pos[p + 2], w);
      triC1[i] = getCluster(pos[p + 3], pos[p + 4], pos[p + 5], w);
      triC2[i] = getCluster(pos[p + 6], pos[p + 7], pos[p + 8], w);
    }

    const vx = new Float32Array(nV), vy = new Float32Array(nV), vz = new Float32Array(nV);
    for (let i = 0; i < nV; i++) {
      const iw = 1 / Math.max(vsw[i], 1e-12);
      vx[i] = vsx[i] * iw; vy[i] = vsy[i] * iw; vz[i] = vsz[i] * iw;
    }

    // Deduplicate surviving cluster triangles (by unordered vertex triple) & area-weight albedo + orientation
    tHead.fill(-1);
    let tCap = 32768;
    let ka = new Int32Array(tCap), kb = new Int32Array(tCap), kc = new Int32Array(tCap), tNext = new Int32Array(tCap);
    let o0 = new Int32Array(tCap), o1 = new Int32Array(tCap), o2 = new Int32Array(tCap);
    let bestA = new Float32Array(tCap), sumA = new Float32Array(tCap);
    let cr = new Float32Array(tCap), cg = new Float32Array(tCap), cb = new Float32Array(tCap);
    let snx = new Float32Array(tCap), sny = new Float32Array(tCap), snz = new Float32Array(tCap);
    let fl = new Uint8Array(tCap);
    let nOut = 0;

    for (let i = 0; i < nT; i++) {
      const c0 = triC0[i], c1 = triC1[i], c2 = triC2[i];
      if (c0 === c1 || c1 === c2 || c2 === c0) continue;
      let a = c0, b = c1, c = c2;
      if (a > b) { const t = a; a = b; b = t; }
      if (b > c) { const t = b; b = c; c = t; }
      if (a > b) { const t = a; a = b; b = t; }
      const h = ((Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) >>> 0) & TMASK;
      let found = -1;
      for (let id = tHead[h]; id >= 0; id = tNext[id]) {
        if (ka[id] === a && kb[id] === b && kc[id] === c) { found = id; break; }
      }
      const w = Math.max(triArea[i], 1e-6);
      const cOff = i * 3;
      if (found >= 0) {
        sumA[found] += w;
        cr[found] += triCol[cOff] * w; cg[found] += triCol[cOff + 1] * w; cb[found] += triCol[cOff + 2] * w;
        snx[found] += triNor[cOff]; sny[found] += triNor[cOff + 1]; snz[found] += triNor[cOff + 2];
        // If opposite winding meets same triple, mark doubleSided so both sides light cleanly
        const sameWind = (o0[found] === c0 && o1[found] === c1) || (o0[found] === c1 && o1[found] === c2) || (o0[found] === c2 && o1[found] === c0);
        if (!sameWind) fl[found] |= 1;
        fl[found] |= (flagsOf[i] & 1);
        if (w > bestA[found]) { bestA[found] = w; o0[found] = c0; o1[found] = c1; o2[found] = c2; }
      } else {
        if (nOut >= tCap) {
          const nc = tCap * 2;
          const gI = x => { const y = new Int32Array(nc); y.set(x); return y; };
          const gF = x => { const y = new Float32Array(nc); y.set(x); return y; };
          const gU = x => { const y = new Uint8Array(nc); y.set(x); return y; };
          ka = gI(ka); kb = gI(kb); kc = gI(kc); tNext = gI(tNext);
          o0 = gI(o0); o1 = gI(o1); o2 = gI(o2);
          bestA = gF(bestA); sumA = gF(sumA); cr = gF(cr); cg = gF(cg); cb = gF(cb);
          snx = gF(snx); sny = gF(sny); snz = gF(snz); fl = gU(fl);
          tCap = nc;
        }
        const id = nOut++;
        ka[id] = a; kb[id] = b; kc[id] = c;
        o0[id] = c0; o1[id] = c1; o2[id] = c2;
        bestA[id] = w; sumA[id] = w;
        cr[id] = triCol[cOff] * w; cg[id] = triCol[cOff + 1] * w; cb[id] = triCol[cOff + 2] * w;
        snx[id] = triNor[cOff]; sny[id] = triNor[cOff + 1]; snz[id] = triNor[cOff + 2];
        fl[id] = flagsOf[i] & 1;
        tNext[id] = tHead[h]; tHead[h] = id;
      }
    }

    const outPos = new Float32Array(nOut * 9);
    const outCol = new Float32Array(nOut * 3);
    const outFlags = new Uint8Array(nOut);
    let kept = 0;
    for (let i = 0; i < nOut; i++) {
      let i0 = o0[i], i1 = o1[i], i2 = o2[i];
      const ax = vx[i0], ay = vy[i0], az = vz[i0];
      let bx = vx[i1], by = vy[i1], bz = vz[i1];
      let cx = vx[i2], cy = vy[i2], cz = vz[i2];
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      if (nx * nx + ny * ny + nz * nz < 1e-12) continue;
      // Preserve area-weighted source surface facing if centroid shift inverted the triangle winding
      if (!(fl[i] & 1) && (nx * snx[i] + ny * sny[i] + nz * snz[i]) < 0) {
        const tx = bx, ty = by, tz = bz;
        bx = cx; by = cy; bz = cz;
        cx = tx; cy = ty; cz = tz;
      }
      const p = kept * 9, co = kept * 3, invW = 1 / Math.max(sumA[i], 1e-12);
      outPos[p] = ax; outPos[p + 1] = ay; outPos[p + 2] = az;
      outPos[p + 3] = bx; outPos[p + 4] = by; outPos[p + 5] = bz;
      outPos[p + 6] = cx; outPos[p + 7] = cy; outPos[p + 8] = cz;
      outCol[co] = cr[i] * invW; outCol[co + 1] = cg[i] * invW; outCol[co + 2] = cb[i] * invW;
      outFlags[kept] = fl[i];
      kept++;
    }
    return {
      nT: kept, nClusters: nV, cellSize,
      pos: outPos.subarray(0, kept * 9),
      col: outCol.subarray(0, kept * 3),
      flagsOf: outFlags.subarray(0, kept),
      bMin, bMax,
    };
  };

  let cellSize = opts.cellSize ?? 0.24;
  let res = clusterAt(cellSize);
  if (opts.cellSize == null) {
    for (let it = 0; it < 4 && (res.nT < minTris || res.nT > maxTris); it++) {
      const ratio = Math.max(0.25, Math.min(4.0, res.nT / targetTris));
      cellSize *= Math.pow(ratio, 0.55);
      res = clusterAt(cellSize);
    }
  }
  res.buildMs = Math.round(performance.now() - t0);
  return res;
}

// ============================================================ 8-Bin SAH BVH2 Builder (CPU, lazy)
export function buildTriangleSahBvh(soup, sampleAlbedoFn) {
  const t0 = performance.now();
  const nT = soup.nT;
  if (nT <= 0) {
    const emptyNode = new Float32Array(8);
    emptyNode[0] = 1e9; emptyNode[1] = 1e9; emptyNode[2] = 1e9;
    emptyNode[4] = -1e9; emptyNode[5] = -1e9; emptyNode[6] = -1e9;
    return { nodeData: emptyNode, triData: new Float32Array(16), nodeCount: 1, leafCount: 1, maxDepth: 0, buildMs: 0, bytes: 96 };
  }
  const pos = soup.pos, uv = soup.uv, texOf = soup.texOf, flagsOf = soup.flagsOf, tintOf = soup.tintOf, preCol = soup.col || null;

  // Precompute per-triangle AABB + centroid
  const tMinX = new Float32Array(nT), tMinY = new Float32Array(nT), tMinZ = new Float32Array(nT);
  const tMaxX = new Float32Array(nT), tMaxY = new Float32Array(nT), tMaxZ = new Float32Array(nT);
  const cenX = new Float32Array(nT), cenY = new Float32Array(nT), cenZ = new Float32Array(nT);
  const triIdx = new Int32Array(nT);

  for (let i = 0; i < nT; i++) {
    triIdx[i] = i;
    const p = i * 9;
    const ax = pos[p], ay = pos[p + 1], az = pos[p + 2];
    const bx = pos[p + 3], by = pos[p + 4], bz = pos[p + 5];
    const cx = pos[p + 6], cy = pos[p + 7], cz = pos[p + 8];
    const x0 = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
    const y0 = ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy);
    const z0 = az < bz ? (az < cz ? az : cz) : (bz < cz ? bz : cz);
    const x1 = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
    const y1 = ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy);
    const z1 = az > bz ? (az > cz ? az : cz) : (bz > cz ? bz : cz);
    tMinX[i] = x0; tMinY[i] = y0; tMinZ[i] = z0;
    tMaxX[i] = x1; tMaxY[i] = y1; tMaxZ[i] = z1;
    cenX[i] = (x0 + x1) * 0.5; cenY[i] = (y0 + y1) * 0.5; cenZ[i] = (z0 + z1) * 0.5;
  }

  // Max nodes for N triangles is 2*N (we use leaf size <= 4 so ~0.9*N nodes typical)
  const maxNodes = nT * 2;
  const nodeF32 = new Float32Array(maxNodes * 8);
  const nodeU32 = new Uint32Array(nodeF32.buffer);
  let nodeCount = 1; // 0 = root

  // 8-bin SAH scratch arrays
  const BINS = 8;
  const bCnt = new Int32Array(BINS);
  const bMinX = new Float32Array(BINS), bMinY = new Float32Array(BINS), bMinZ = new Float32Array(BINS);
  const bMaxX = new Float32Array(BINS), bMaxY = new Float32Array(BINS), bMaxZ = new Float32Array(BINS);
  const lArea = new Float32Array(BINS - 1), lCnt = new Int32Array(BINS - 1);

  // Iterative stack: [nodeId, first, count]
  const stkNode = new Int32Array(128);
  const stkFirst = new Int32Array(128);
  const stkCount = new Int32Array(128);
  let sp = 0;
  stkNode[0] = 0; stkFirst[0] = 0; stkCount[0] = nT; sp = 1;

  const LEAF_MAX = 4;
  let leafCount = 0, maxDepth = 0;
  const stkDepth = new Int32Array(128); stkDepth[0] = 0;

  while (sp > 0) {
    sp--;
    const nid = stkNode[sp], first = stkFirst[sp], cnt = stkCount[sp], depth = stkDepth[sp];
    if (depth > maxDepth) maxDepth = depth;

    let x0 = 1e30, y0 = 1e30, z0 = 1e30, x1 = -1e30, y1 = -1e30, z1 = -1e30;
    let cx0 = 1e30, cy0 = 1e30, cz0 = 1e30, cx1 = -1e30, cy1 = -1e30, cz1 = -1e30;
    const end = first + cnt;
    for (let k = first; k < end; k++) {
      const ti = triIdx[k];
      if (tMinX[ti] < x0) x0 = tMinX[ti]; if (tMinY[ti] < y0) y0 = tMinY[ti]; if (tMinZ[ti] < z0) z0 = tMinZ[ti];
      if (tMaxX[ti] > x1) x1 = tMaxX[ti]; if (tMaxY[ti] > y1) y1 = tMaxY[ti]; if (tMaxZ[ti] > z1) z1 = tMaxZ[ti];
      const cx = cenX[ti], cy = cenY[ti], cz = cenZ[ti];
      if (cx < cx0) cx0 = cx; if (cy < cy0) cy0 = cy; if (cz < cz0) cz0 = cz;
      if (cx > cx1) cx1 = cx; if (cy > cy1) cy1 = cy; if (cz > cz1) cz1 = cz;
    }

    const no = nid * 8;
    nodeF32[no] = x0; nodeF32[no + 1] = y0; nodeF32[no + 2] = z0;
    nodeF32[no + 4] = x1; nodeF32[no + 5] = y1; nodeF32[no + 6] = z1;

    if (cnt <= LEAF_MAX || depth >= 48) {
      nodeU32[no + 3] = first;
      nodeU32[no + 7] = cnt;
      leafCount++;
      continue;
    }

    const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0;
    const parentArea = ex * ey + ey * ez + ez * ex;
    const leafCost = cnt * parentArea;
    let bestCost = 1e30, bestAxis = -1, bestPos = 0;

    for (let axis = 0; axis < 3; axis++) {
      const cLo = axis === 0 ? cx0 : (axis === 1 ? cy0 : cz0);
      const cHi = axis === 0 ? cx1 : (axis === 1 ? cy1 : cz1);
      const span = cHi - cLo;
      if (span < 1e-6) continue;
      const cenArr = axis === 0 ? cenX : (axis === 1 ? cenY : cenZ);
      const scale = BINS / span;

      for (let b = 0; b < BINS; b++) {
        bCnt[b] = 0;
        bMinX[b] = 1e30; bMinY[b] = 1e30; bMinZ[b] = 1e30;
        bMaxX[b] = -1e30; bMaxY[b] = -1e30; bMaxZ[b] = -1e30;
      }
      for (let k = first; k < end; k++) {
        const ti = triIdx[k];
        let bi = ((cenArr[ti] - cLo) * scale) | 0;
        if (bi >= BINS) bi = BINS - 1;
        bCnt[bi]++;
        if (tMinX[ti] < bMinX[bi]) bMinX[bi] = tMinX[ti];
        if (tMinY[ti] < bMinY[bi]) bMinY[bi] = tMinY[ti];
        if (tMinZ[ti] < bMinZ[bi]) bMinZ[bi] = tMinZ[ti];
        if (tMaxX[ti] > bMaxX[bi]) bMaxX[bi] = tMaxX[ti];
        if (tMaxY[ti] > bMaxY[bi]) bMaxY[bi] = tMaxY[ti];
        if (tMaxZ[ti] > bMaxZ[bi]) bMaxZ[bi] = tMaxZ[ti];
      }

      // Sweep left-to-right
      let lx0 = 1e30, ly0 = 1e30, lz0 = 1e30, lx1 = -1e30, ly1 = -1e30, lz1 = -1e30, lc = 0;
      for (let b = 0; b < BINS - 1; b++) {
        if (bCnt[b] > 0) {
          lc += bCnt[b];
          if (bMinX[b] < lx0) lx0 = bMinX[b]; if (bMinY[b] < ly0) ly0 = bMinY[b]; if (bMinZ[b] < lz0) lz0 = bMinZ[b];
          if (bMaxX[b] > lx1) lx1 = bMaxX[b]; if (bMaxY[b] > ly1) ly1 = bMaxY[b]; if (bMaxZ[b] > lz1) lz1 = bMaxZ[b];
        }
        lCnt[b] = lc;
        lArea[b] = lc > 0 ? ((lx1 - lx0) * (ly1 - ly0) + (ly1 - ly0) * (lz1 - lz0) + (lz1 - lz0) * (lx1 - lx0)) : 0;
      }
      // Sweep right-to-left
      let rx0 = 1e30, ry0 = 1e30, rz0 = 1e30, rx1 = -1e30, ry1 = -1e30, rz1 = -1e30, rc = 0;
      for (let b = BINS - 2; b >= 0; b--) {
        const rb = b + 1;
        if (bCnt[rb] > 0) {
          rc += bCnt[rb];
          if (bMinX[rb] < rx0) rx0 = bMinX[rb]; if (bMinY[rb] < ry0) ry0 = bMinY[rb]; if (bMinZ[rb] < rz0) rz0 = bMinZ[rb];
          if (bMaxX[rb] > rx1) rx1 = bMaxX[rb]; if (bMaxY[rb] > ry1) ry1 = bMaxY[rb]; if (bMaxZ[rb] > rz1) rz1 = bMaxZ[rb];
        }
        const lcB = lCnt[b];
        if (lcB > 0 && rc > 0) {
          const rArea = (rx1 - rx0) * (ry1 - ry0) + (ry1 - ry0) * (rz1 - rz0) + (rz1 - rz0) * (rx1 - rx0);
          const cost = 0.5 * parentArea + lcB * lArea[b] + rc * rArea;
          if (cost < bestCost) {
            bestCost = cost;
            bestAxis = axis;
            bestPos = cLo + (b + 1) * (span / BINS);
          }
        }
      }
    }

    // Partition in-place; fall back to midpoint split if SAH didn't beat leaf on large count
    if (bestAxis < 0 || (cnt <= 8 && bestCost >= leafCost)) {
      if (cnt <= 8) {
        nodeU32[no + 3] = first;
        nodeU32[no + 7] = cnt;
        leafCount++;
        continue;
      }
      const dx = cx1 - cx0, dy = cy1 - cy0, dz = cz1 - cz0;
      bestAxis = dx >= dy && dx >= dz ? 0 : (dy >= dz ? 1 : 2);
      bestPos = bestAxis === 0 ? 0.5 * (cx0 + cx1) : (bestAxis === 1 ? 0.5 * (cy0 + cy1) : 0.5 * (cz0 + cz1));
    }

    const cenArr = bestAxis === 0 ? cenX : (bestAxis === 1 ? cenY : cenZ);
    let i = first, j = end - 1;
    while (i <= j) {
      if (cenArr[triIdx[i]] < bestPos) { i++; }
      else { const tmp = triIdx[i]; triIdx[i] = triIdx[j]; triIdx[j] = tmp; j--; }
    }
    let leftCnt = i - first;
    if (leftCnt === 0 || leftCnt === cnt) {
      leftCnt = cnt >> 1;
    }

    const leftChild = nodeCount;
    nodeCount += 2;
    nodeU32[no + 3] = leftChild;
    nodeU32[no + 7] = 0; // internal node

    // Push right then left
    stkNode[sp] = leftChild + 1; stkFirst[sp] = first + leftCnt; stkCount[sp] = cnt - leftCnt; stkDepth[sp] = depth + 1; sp++;
    stkNode[sp] = leftChild;     stkFirst[sp] = first;           stkCount[sp] = leftCnt;       stkDepth[sp] = depth + 1; sp++;
  }

  // Pack pre-swizzled Moller-Trumbore triangles (64 B/tri):
  //   v0_nx: (v0.x, v0.y, v0.z, n.x)
  //   e1_ny: (e1.x, e1.y, e1.z, n.y)
  //   e2_nz: (e2.x, e2.y, e2.z, n.z)
  //   col_fl: (alb.r, alb.g, alb.b, doubleSided)
  const triBuf = new Float32Array(nT * 16);
  const colOut = [0.7, 0.7, 0.7];
  for (let k = 0; k < nT; k++) {
    const ti = triIdx[k];
    const p = ti * 9, uo = ti * 6, o = k * 16;
    const ax = pos[p], ay = pos[p + 1], az = pos[p + 2];
    const e1x = pos[p + 3] - ax, e1y = pos[p + 4] - ay, e1z = pos[p + 5] - az;
    const e2x = pos[p + 6] - ax, e2y = pos[p + 7] - ay, e2z = pos[p + 8] - az;
    let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    if (preCol) {
      colOut[0] = preCol[ti * 3]; colOut[1] = preCol[ti * 3 + 1]; colOut[2] = preCol[ti * 3 + 2];
    } else if (sampleAlbedoFn) {
      const tu = (uv[uo] + uv[uo + 2] + uv[uo + 4]) / 3;
      const tv = (uv[uo + 1] + uv[uo + 3] + uv[uo + 5]) / 3;
      sampleAlbedoFn(texOf[ti], tu, tv, tintOf[ti * 3], tintOf[ti * 3 + 1], tintOf[ti * 3 + 2], colOut);
    } else {
      colOut[0] = 0.72; colOut[1] = 0.72; colOut[2] = 0.72;
    }
    triBuf[o]      = ax;  triBuf[o + 1]  = ay;  triBuf[o + 2]  = az;  triBuf[o + 3]  = nx;
    triBuf[o + 4]  = e1x; triBuf[o + 5]  = e1y; triBuf[o + 6]  = e1z; triBuf[o + 7]  = ny;
    triBuf[o + 8]  = e2x; triBuf[o + 9]  = e2y; triBuf[o + 10] = e2z; triBuf[o + 11] = nz;
    triBuf[o + 12] = colOut[0]; triBuf[o + 13] = colOut[1]; triBuf[o + 14] = colOut[2];
    triBuf[o + 15] = (flagsOf[ti] & 1) ? 1.0 : 0.0;
  }

  return {
    nodeData: nodeF32.subarray(0, nodeCount * 8),
    triData: triBuf,
    nodeCount,
    leafCount,
    maxDepth,
    buildMs: Math.round(performance.now() - t0),
    bytes: nodeCount * 32 + nT * 64,
  };
}

// ============================================================ Shared BVH2 Traversal & Ambient-Cube Probe WGSL
const BVH_WGSL = /* wgsl */`
struct BvhNode {
  bmin: vec3f,
  leftOrFirst: u32,
  bmax: vec3f,
  count: u32,
};
struct BvhTri {
  v0_nx: vec4f,
  e1_ny: vec4f,
  e2_nz: vec4f,
  col_fl: vec4f,
};
struct BvhHit {
  t: f32,
  triIdx: i32,
  back: u32,
};

fn slabHit(bmin: vec3f, bmax: vec3f, ro: vec3f, invD: vec3f, tMax: f32) -> f32 {
  if (bmin.x > bmax.x) { return 1e30; }
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tNear = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tFar  = min(min(thi.x, thi.y), min(thi.z, tMax));
  return select(1e30, tNear, tNear <= tFar);
}

fn traceTriBvh(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32,
  nodes: ptr<storage, array<BvhNode>, read>,
  tris: ptr<storage, array<BvhTri>, read>
) -> BvhHit {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  var bestT = tMax;
  var bestIdx = -1i;
  var bestBack = 0u;

  var stk: array<u32, 48>;
  var sp = 0u;
  if (slabHit((*nodes)[0].bmin, (*nodes)[0].bmax, ro, invD, bestT) < bestT) {
    stk[0] = 0u; sp = 1u;
  }

  while (sp > 0u) {
    sp -= 1u;
    let nd = (*nodes)[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = (*tris)[k];
        let v0 = tr.v0_nx.xyz;
        let e1 = tr.e1_ny.xyz;
        let e2 = tr.e2_nz.xyz;
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > tMin && t < bestT) {
          bestT = t;
          bestIdx = i32(k);
          let gn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
          bestBack = select(0u, 1u, dot(rd, gn) > 0.0 && tr.col_fl.w < 0.5);
        }
      }
    } else {
      let lc = nd.leftOrFirst;
      let rc = lc + 1u;
      let tL = slabHit((*nodes)[lc].bmin, (*nodes)[lc].bmax, ro, invD, bestT);
      let tR = slabHit((*nodes)[rc].bmin, (*nodes)[rc].bmax, ro, invD, bestT);
      let hitL = tL < bestT;
      let hitR = tR < bestT;
      if (hitL && hitR) {
        if (tL < tR) {
          if (sp < 47u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; }
        } else {
          if (sp < 47u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; }
        }
      } else if (hitL) {
        if (sp < 48u) { stk[sp] = lc; sp += 1u; }
      } else if (hitR) {
        if (sp < 48u) { stk[sp] = rc; sp += 1u; }
      }
    }
  }
  return BvhHit(bestT, bestIdx, bestBack);
}

fn traceTriBvhAny(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32,
  nodes: ptr<storage, array<BvhNode>, read>,
  tris: ptr<storage, array<BvhTri>, read>
) -> bool {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  var stk: array<u32, 48>;
  var sp = 0u;
  if (slabHit((*nodes)[0].bmin, (*nodes)[0].bmax, ro, invD, tMax) < tMax) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = (*nodes)[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = (*tris)[k];
        let v0 = tr.v0_nx.xyz;
        let e1 = tr.e1_ny.xyz;
        let e2 = tr.e2_nz.xyz;
        let pvec = cross(rd, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > tMin && t < tMax) { return true; }
      }
    } else {
      let lc = nd.leftOrFirst;
      let rc = lc + 1u;
      let hitL = slabHit((*nodes)[lc].bmin, (*nodes)[lc].bmax, ro, invD, tMax) < tMax;
      let hitR = slabHit((*nodes)[rc].bmin, (*nodes)[rc].bmax, ro, invD, tMax) < tMax;
      if (hitL && sp < 48u) { stk[sp] = lc; sp += 1u; }
      if (hitR && sp < 48u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return false;
}

// O(1) trilinear Ambient-Cube (6-face directional) probe lookup from 32x16x24 grid (valid-weighted to prevent dark-cell bleed)
fn sampleProbeGrid(
  p: vec3f, n: vec3f,
  gMin: vec3f, gInv: vec3f, gDim: vec3i,
  probes: ptr<storage, array<vec4f>, read>
) -> vec3f {
  let uvw = clamp((p - gMin) * gInv - vec3f(0.5), vec3f(0.0), vec3f(gDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), gDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, n.x >= 0.0);
  let fy = select(3u, 2u, n.y >= 0.0);
  let fz = select(5u, 4u, n.z >= 0.0);

  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let cz = select(c0.z, c1.z, dz == 1);
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, dy == 1);
      let cy = select(c0.y, c1.y, dy == 1);
      let row = (cz * gDim.y + cy) * gDim.x;
      for (var dx = 0; dx < 2; dx++) {
        let w = wy * select(1.0 - f.x, f.x, dx == 1);
        let cx = select(c0.x, c1.x, dx == 1);
        let base = u32(row + cx) * 6u;
        let px = (*probes)[base + fx];
        let py = (*probes)[base + fy];
        let pz = (*probes)[base + fz];
        let valid = max(max(px.w, py.w), pz.w);
        if (valid > 0.5) {
          acc += w * (px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z);
          wSum += w;
        }
      }
    }
  }
  return acc / max(wSum, 1e-5);
}
`;

// ============================================================ 1. Dual-Paraboloid 512^2 Lantern Shadow Map Shader
export const SHADER_SPONZA_DP_SH = /* wgsl */`
struct DpU {
  lPos_hemi: vec4f, // xyz: light pos, w: +1 (front +Z) or -1 (back -Z)
  range_pad: vec4f, // x: maxRange (14.0)
};
@group(0) @binding(0) var<uniform> dpu: DpU;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct DpOut {
  @builtin(position) pos: vec4f,
  @location(0) vz: f32,
};

@vertex fn vsDpSh(in: TriIn) -> DpOut {
  var o: DpOut;
  let v = in.p - dpu.lPos_hemi.xyz;
  let dist = length(v);
  let invDist = 1.0 / max(dist, 1e-5);
  var dir = v * invDist;
  dir.z *= dpu.lPos_hemi.w;
  o.vz = dir.z;
  let denom = max(dir.z + 1.0, 0.05);
  let px = dir.x / denom;
  let py = dir.y / denom;
  let pz = clamp(dist / dpu.range_pad.x, 0.0, 1.0);
  o.pos = vec4f(px, py, pz, 1.0);
  return o;
}

@fragment fn fsDpSh(in: DpOut) {
  if (in.vz < -0.04) { discard; }
}
`;

// ============================================================ 2. Bake 32x16x24 x 6-Face Ambient-Cube Probe Grid (O(1) GI Lookup)
export const SHADER_SPONZA_GI_PROBE_BAKE = /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct GiU {
  info: vec4f, cfg: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> probeGrid: array<vec4f>;

@compute @workgroup_size(64)
fn csGiProbeBake(@builtin(global_invocation_id) id: vec3u) {
  let gDim = vec3i(gu.gridDim.xyz);
  let nCells = u32(gDim.x * gDim.y * gDim.z);
  let cid = id.x;
  if (cid >= nCells) { return; }

  let cz = i32(cid) / (gDim.x * gDim.y);
  let rem = i32(cid) - cz * gDim.x * gDim.y;
  let cy = rem / gDim.x;
  let cx = rem - cy * gDim.x;

  let lo = max(vec3i(cx, cy, cz) - vec3i(1), vec3i(0));
  let hi = min(vec3i(cx, cy, cz) + vec3i(1), gDim - vec3i(1));
  let cCtr = gu.gridMin.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) / gu.gridInv.xyz;

  var fSum: array<vec3f, 6>;
  var fW: array<f32, 6>;
  var allSum = vec3f(0.0);
  var allW = 0.0;
  for (var f = 0u; f < 6u; f++) { fSum[f] = vec3f(0.0); fW[f] = 0.0; }

  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let row = (z * gDim.y + y) * gDim.x;
      for (var x = lo.x; x <= hi.x; x++) {
        let cell = giCells[u32(row + x)];
        let end = cell.x + cell.y;
        for (var q = cell.x; q < end; q++) {
          let j = giCellIdx[q];
          let s = surfels[j];
          let d = s.p_r.xyz - cCtr;
          let wd = exp(-dot(d, d) * 0.75);
          let val = giIrrad[j].rgb;
          let sn = s.n_ds.xyz;
          allSum += wd * val;
          allW += wd;
          let wxp = wd * max(sn.x, 0.0); fSum[0] += wxp * val; fW[0] += wxp;
          let wxn = wd * max(-sn.x, 0.0); fSum[1] += wxn * val; fW[1] += wxn;
          let wyp = wd * max(sn.y, 0.0); fSum[2] += wyp * val; fW[2] += wyp;
          let wyn = wd * max(-sn.y, 0.0); fSum[3] += wyn * val; fW[3] += wyn;
          let wzp = wd * max(sn.z, 0.0); fSum[4] += wzp * val; fW[4] += wzp;
          let wzn = wd * max(-sn.z, 0.0); fSum[5] += wzn * val; fW[5] += wzn;
        }
      }
    }
  }
  let fallback = allSum / max(allW, 1e-5);
  let validF = select(0.0, 1.0, allW > 1e-4);
  let base = cid * 6u;
  for (var f = 0u; f < 6u; f++) {
    let col = select(fallback, fSum[f] / max(fW[f], 1e-5), fW[f] > 1e-4);
    probeGrid[base + f] = vec4f(col, validF);
  }
}
`;

// ============================================================ 3. SAH Triangle BVH GI Direct + Multi-Bounce
export const SHADER_SPONZA_GI_BVH = BVH_WGSL + /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct GiU {
  info: vec4f, cfg: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};

fn bvhGiHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn bvhGiSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  return mix(vec3f(0.56, 0.68, 0.86), vec3f(0.18, 0.42, 0.85), pow(max(y, 0.0), 0.55));
}

@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(7) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giIrradOut: array<vec4f>;

fn bvhSunSh(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.06) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn bvhLanternAt(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, traceShadow: bool) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  var vis = 1.0;
  if (traceShadow && d > 0.25) {
    let occ = traceTriBvhAny(p + n * 0.06, rd, 0.02, d - 0.15, &bvhNodes, &bvhTris);
    vis = select(1.0, 0.12, occ);
  }
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

var<workgroup> shSumBvh: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBounceBvh(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let kp = s.p_r.xyz;
  let kn = s.n_ds.xyz;
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(kn.x) > 0.9);
  let ex = normalize(cross(kn, upRef));
  let ey = cross(kn, ex);

  let frame = u32(gu.info.w);
  let h0 = bvhGiHash(i * 1973u + frame * 9277u + r * 26699u);
  let h1 = bvhGiHash(i * 7919u + frame * 3571u + r * 104729u);
  let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
  let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
  let sinT = sqrt(u1);
  let cosT = sqrt(max(1.0 - u1, 0.0));
  let dir = normalize((ex * cos(phi) + ey * sin(phi)) * sinT + kn * cosT);

  let hit = traceTriBvh(kp + kn * 0.06, dir, 0.03, 22.0, &bvhNodes, &bvhTris);
  var contrib = vec3f(0.0);
  if (hit.triIdx < 0) {
    contrib = bvhGiSky(dir) * gu.cfg.x;
  } else if (hit.back == 0u) {
    let tr = bvhTris[u32(hit.triIdx)];
    let hp = kp + kn * 0.06 + dir * hit.t;
    var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
    if (dot(hn, dir) > 0.0) { hn = -hn; }
    let alb = tr.col_fl.rgb;

    // Direct sun + 3 lanterns (sun shadow map + fast attenuated lanterns on hit; multi-bounce from O(1) probe grid)
    let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * bvhSunSh(hp, hn);
    var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
    dirIrr += bvhLanternAt(hp, hn, gu.lan0Pos, gu.lan0Col, false);
    dirIrr += bvhLanternAt(hp, hn, gu.lan1Pos, gu.lan1Col, false);
    dirIrr += bvhLanternAt(hp, hn, gu.lan2Pos, gu.lan2Col, false);

    var prevInd = vec3f(0.0);
    if (gu.cfg.y > 0.5) {
      prevInd = sampleProbeGrid(hp, hn, gu.gridMin.xyz, gu.gridInv.xyz, vec3i(gu.gridDim.xyz), &probeGrid);
    }
    let bounceAlb = min(alb * 1.42, vec3f(0.94));
    contrib = alb * dirIrr + bounceAlb * prevInd;
  }

  shSumBvh[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumBvh[r] += shSumBvh[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumBvh[r] += shSumBvh[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumBvh[r] += shSumBvh[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumBvh[r] += shSumBvh[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    let sampleIrrad = (shSumBvh[0] + shSumBvh[1]) * (1.0 / 32.0);
    let alpha = gu.cfg.z;
    let prev = giIrradPrev[i].rgb;
    giIrradOut[i] = vec4f(mix(prev, sampleIrrad, alpha), 1.0);
  }
}
`;

// ============================================================ 3b. Multi-Bounce Path-Traced GI Ground-Truth Reference
// Runs multi-pass stratified cosine-weighted 4-bounce path tracing at all NK surfels over the exact 262k SAH BVH,
// with exact BVH shadow rays for the sun AND all 3 lanterns at every bounce hit (zero shadow-map or probe-grid bias).
// 4 storage buffers total (<= 10).
export const SHADER_SPONZA_GI_PT_REF = BVH_WGSL + /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
struct GiU {
  info: vec4f, cfg: vec4f, sunDir_int: vec4f, sunCol_bias: vec4f,
  shOrigin: vec4f, shRight: vec4f, shUp: vec4f, shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f, lan1Pos: vec4f, lan1Col: vec4f, lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f, gridInv: vec4f, gridDim: vec4f,
};

fn ptHash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn ptSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  return mix(vec3f(0.56, 0.68, 0.86), vec3f(0.18, 0.42, 0.85), pow(max(y, 0.0), 0.55));
}

@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var<storage, read_write> ptAccum: array<vec4f>;

fn ptLanternExact(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    let occ = traceTriBvhAny(p + n * 0.03, rd, 0.015, d - 0.12, &bvhNodes, &bvhTris);
    if (occ) { return vec3f(0.0); }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn ptSampleHemi(n: vec3f, u1: f32, phi: f32) -> vec3f {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  let sinT = sqrt(clamp(u1, 0.0, 1.0));
  let cosT = sqrt(max(1.0 - u1, 0.0));
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

var<workgroup> shSumPt: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiPtRef(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let passIdx = u32(gu.info.w + 0.5);
  let totalPasses = max(u32(gu.gridDim.w + 0.5), 2u);
  // Stratify each half (passes 0..totalPasses/2-1 vs totalPasses/2..totalPasses-1) independently across the FULL hemisphere
  // as a 2D jittered (phi, u1) grid (16x16 = 256 strata per half when totalPasses=16) so split-half SE is exact & unbiased.
  let halfPasses = max(totalPasses >> 1u, 1u);
  let halfIdx = select(0u, 1u, passIdx >= halfPasses);
  let localPass = select(passIdx, passIdx - halfPasses, halfIdx == 1u);
  let localRay = localPass * 32u + r;
  let raysPerHalf = halfPasses * 32u;
  let gridCols = 16u;
  let gridRows = max(raysPerHalf / gridCols, 1u);
  let gx = localRay % gridCols;
  let gy = min(localRay / gridCols, gridRows - 1u);
  let strata = passIdx * 32u + r;

  let h0 = ptHash(i * 1973u + halfIdx * 99991u + localRay * 26699u + 17u);
  let h1 = ptHash(i * 7919u + halfIdx * 131071u + localRay * 104729u + 31u);
  let u1 = clamp((f32(gy) + h0) / f32(gridRows), 0.0005, 0.9995);
  let phi = 6.2831853 * ((f32(gx) + h1) / f32(gridCols));

  var ro = s.p_r.xyz + s.n_ds.xyz * 0.04;
  var rd = ptSampleHemi(s.n_ds.xyz, u1, phi);
  var thr = vec3f(1.0);
  var pathIrrad = vec3f(0.0);

  for (var bounce = 0u; bounce < 4u; bounce++) {
    let hit = traceTriBvh(ro, rd, 0.015, 45.0, &bvhNodes, &bvhTris);
    if (hit.triIdx < 0) {
      pathIrrad += thr * ptSky(rd) * gu.cfg.x;
      break;
    }
    if (hit.back != 0u) { break; }
    let tr = bvhTris[u32(hit.triIdx)];
    let hp = ro + rd * hit.t;
    var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
    if (dot(hn, rd) > 0.0) { hn = -hn; }
    let alb = tr.col_fl.rgb;

    var dirIrr = vec3f(0.0);
    let ndlSun = max(dot(hn, gu.sunDir_int.xyz), 0.0);
    if (ndlSun > 0.0) {
      var sunOcc = false;
      if (gu.cfg.w > 0.5) {
        sunOcc = traceTriBvhAny(hp + hn * 0.03, gu.sunDir_int.xyz, 0.015, 50.0, &bvhNodes, &bvhTris);
      }
      if (!sunOcc) {
        dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun);
      }
    }
    dirIrr += ptLanternExact(hp, hn, gu.lan0Pos, gu.lan0Col);
    dirIrr += ptLanternExact(hp, hn, gu.lan1Pos, gu.lan1Col);
    dirIrr += ptLanternExact(hp, hn, gu.lan2Pos, gu.lan2Col);

    pathIrrad += thr * alb * dirIrr;
    thr *= min(alb, vec3f(0.94));
    if (max(thr.r, max(thr.g, thr.b)) < 1e-4 || bounce == 3u) { break; }

    let hb0 = ptHash(i * 4999u + strata * 13007u + (bounce + 1u) * 8191u);
    let hb1 = ptHash(i * 6571u + strata * 19997u + (bounce + 1u) * 16381u);
    rd = ptSampleHemi(hn, clamp(hb0, 0.0005, 0.9995), 6.2831853 * hb1);
    ro = hp + hn * 0.03;
  }

  shSumPt[r] = pathIrrad;
  workgroupBarrier();
  if (r < 16u) { shSumPt[r] += shSumPt[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumPt[r] += shSumPt[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumPt[r] += shSumPt[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumPt[r] += shSumPt[r + 2u]; }
  workgroupBarrier();
  if (r == 0u) {
    let passMean = (shSumPt[0] + shSumPt[1]) * (1.0 / 32.0);
    if (passIdx == 0u) {
      ptAccum[i] = vec4f(passMean, 1.0);
    } else {
      let prev = ptAccum[i];
      let cnt = prev.w + 1.0;
      ptAccum[i] = vec4f(mix(prev.rgb, passMean, 1.0 / cnt), cnt);
    }
  }
}
`;

// ============================================================ 4. Full-Feature Triangle Fragment Shaders (3 Parity Modes)
const TRI_PARITY_UNIFORM = PARITY_ACES + /* wgsl */`
struct TriParityU {
  vp: mat4x4f,
  camPos: vec4f,
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f,
  lan1Pos: vec4f, lan1Col: vec4f,
  lan2Pos: vec4f, lan2Col: vec4f,
  misc: vec4f,    // x: shadowOn, y: exposure, z: uvOn, w: giBoost
  gridMin: vec4f, // xyz: gridMin, w: discR2
  gridInv: vec4f, // xyz: gridInv, w: dpRange (14.0)
  gridDim: vec4f, // xyz: gridDim, w: pad
};
struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct TriOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
`;

// Stack A: Traditional Triangles + 6x512^2 Dual-Paraboloid Lantern Shadow Maps + O(1) Ambient-Cube GI
export const SHADER_SPONZA_TRI_DP_GI = TRI_PARITY_UNIFORM + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(6) var<storage, read> probeGrid: array<vec4f>;

@vertex fn vsTriP(in: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = tu.vp * vec4f(in.p, 1.0);
  o.wp = in.p; o.wn = in.n; o.uv_tex_fl = in.uv_tex_fl;
  return o;
}

fn sunShP(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn dpLanternVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
  let v = (p + n * 0.06) - lPos;
  let dist = length(v);
  let rMax = tu.gridInv.w;
  if (dist < 0.15 || dist >= rMax) { return 1.0; }
  let dir = v / dist;
  let front = dir.z >= 0.0;
  let hemiZ = select(-dir.z, dir.z, front);
  let layer = lIdx * 2 + select(1, 0, front);
  let denom = hemiZ + 1.0;
  let uv = vec2f((dir.x / denom) * 0.5 + 0.5, 0.5 - (dir.y / denom) * 0.5);
  let cmpZ = clamp((dist - 0.12) / rMax, 0.0, 1.0);
  let vis = textureSampleCompareLevel(dpShadowTex, shadowSmp, uv, layer, cmpZ);
  return mix(0.12, 1.0, vis);
}

fn evalLanDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = dpLanternVis(p, n, lPos.xyz, lIdx);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriDpGi(in: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShP(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGrid(in.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGrid) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDp(in.wp, n, tu.lan0Pos, tu.lan0Col, 0);
  lit += baseCol * evalLanDp(in.wp, n, tu.lan1Pos, tu.lan1Col, 1);
  lit += baseCol * evalLanDp(in.wp, n, tu.lan2Pos, tu.lan2Col, 2);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// Stack B: Traditional Triangles + SAH BVH anyHit Lantern Shadows + O(1) Ambient-Cube GI
export const SHADER_SPONZA_TRI_BVH_GI = TRI_PARITY_UNIFORM + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(6) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(7) var<storage, read> bvhTris: array<BvhTri>;

@vertex fn vsTriP(in: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = tu.vp * vec4f(in.p, 1.0);
  o.wp = in.p; o.wn = in.n; o.uv_tex_fl = in.uv_tex_fl;
  return o;
}

fn sunShB(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn evalLanBvh(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  var vis = 1.0;
  if (d > 0.25) {
    let occ = traceTriBvhAny(p + n * 0.05, rd, 0.02, d - 0.15, &bvhNodes, &bvhTris);
    vis = select(1.0, 0.12, occ);
  }
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriBvhGi(in: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShB(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGrid(in.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGrid) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanBvh(in.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * evalLanBvh(in.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * evalLanBvh(in.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// Stack C: Hybrid (Hardware Triangles Primary + Wave-Packet Surfel GI Ambient-Cube + Surfel Grid DDA Lantern Shadows — ZERO BVH!)
export const SHADER_SPONZA_TRI_HYBRID_GI = TRI_PARITY_UNIFORM + BVH_WGSL + /* wgsl */`
struct GiSurfel { p_r: vec4f, n_ds: vec4f, alb_p: vec4f };
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> probeGrid: array<vec4f>;
@group(0) @binding(6) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(7) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> giCellIdx: array<u32>;

@vertex fn vsTriP(in: TriIn) -> TriOut {
  var o: TriOut;
  o.pos = tu.vp * vec4f(in.p, 1.0);
  o.wp = in.p; o.wn = in.n; o.uv_tex_fl = in.uv_tex_fl;
  return o;
}

fn sunShH(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn ddaLanternVis(p: vec3f, n: vec3f, lPos: vec3f) -> f32 {
  let toL = lPos - p;
  let dist = length(toL);
  if (dist < 0.25) { return 1.0; }
  let rd = toL / dist;
  let ro = p + n * 0.22;
  let tMax = max(dist - 0.35, 0.05);
  let gMin = tu.gridMin.xyz; let gInv = tu.gridInv.xyz; let gDim = vec3i(tu.gridDim.xyz);
  let gMax = gMin + vec3f(gDim) / gInv;
  let invD = vec3f(select(1.0/rd.x, 1e9, abs(rd.x)<1e-6), select(1.0/rd.y, 1e9, abs(rd.y)<1e-6), select(1.0/rd.z, 1e9, abs(rd.z)<1e-6));
  let t0v = (gMin - ro) * invD; let t1v = (gMax - ro) * invD;
  let tEnter = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.0));
  let tExit  = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), tMax));
  if (tEnter >= tExit) { return 1.0; }
  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);
  let discR2 = tu.gridMin.w * 0.72;
  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gDim.y + cell.y) * gDim.x + cell.x);
    let cRange = giCells[cid];
    let cEnd = cRange.x + cRange.y;
    for (var q = cRange.x; q < cEnd; q++) {
      let s = surfels[giCellIdx[q]];
      let dn = dot(rd, s.n_ds.xyz);
      if (abs(dn) < 0.04) { continue; }
      let t = dot(s.p_r.xyz - ro, s.n_ds.xyz) / dn;
      if (t <= 0.06 || t >= tExit) { continue; }
      let dv = ro + rd * t - s.p_r.xyz;
      let r2 = max(discR2, s.p_r.w * s.p_r.w * 0.72);
      if (dot(dv, dv) <= r2) { return 0.12; }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) { cell.x += gStep.x; tNext.x += tDelta.x; }
    else if (tNext.y <= tNext.z) { cell.y += gStep.y; tNext.y += tDelta.y; }
    else { cell.z += gStep.z; tNext.z += tDelta.z; }
    if (any(cell < vec3i(0)) || any(cell >= gDim)) { break; }
  }
  return 1.0;
}

fn evalLanDda(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = ddaLanternVis(p, n, lPos.xyz);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriHybrid(in: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(in.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, in.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(in.wn);
  let rd = normalize(in.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShH(in.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGrid(in.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGrid) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDda(in.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * evalLanDda(in.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * evalLanDda(in.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;
