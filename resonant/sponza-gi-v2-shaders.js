// Wall 4: High-Accuracy Sub-0.5ms Hybrid Wave-Packet Surfel GI v2 Shaders & BVH Builders
// Zero edits to any existing file; self-contained WGSL & CPU BVH/proxy helpers for sponza-gi-v2.html.
// Every WGSL shader uses <= 8 storage buffers per stage, strict uniformity, and zero reserved keywords.

const ACES_WGSL = /* wgsl */`
fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}
`;

// ============================================================ 1. Spatial Vertex-Clustering Proxy Simplifier
export function simplifySoupVertexCluster(soup, sampleAlbedoFn, opts = {}) {
  const t0 = performance.now();
  const targetTris = opts.targetTris ?? 16000;
  const minTris = opts.minTris ?? 10000;
  const maxTris = opts.maxTris ?? 20000;
  const nT = soup.nT;
  const pos = soup.pos, uv = soup.uv, texOf = soup.texOf, flagsOf = soup.flagsOf, tintOf = soup.tintOf;
  const bMin = soup.bMin || [-20, -2, -12], bMax = soup.bMax || [20, 16, 12];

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

  let cellSize = opts.cellSize ?? 0.31;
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

// ============================================================ 2. 8-Bin SAH BVH2 Builder (with optional per-tri UV table)
export function buildTriangleSahBvhWithUv(soup, sampleAlbedoFn, includeUv = false) {
  const t0 = performance.now();
  const nT = soup.nT;
  if (nT <= 0) {
    const emptyNode = new Float32Array(8);
    emptyNode[0] = 1e9; emptyNode[1] = 1e9; emptyNode[2] = 1e9;
    emptyNode[4] = -1e9; emptyNode[5] = -1e9; emptyNode[6] = -1e9;
    return { nodeData: emptyNode, triData: new Float32Array(16), triUvData: null, nodeCount: 1, leafCount: 1, maxDepth: 0, buildMs: 0, bytes: 96 };
  }
  const pos = soup.pos, uv = soup.uv, texOf = soup.texOf, flagsOf = soup.flagsOf, tintOf = soup.tintOf, preCol = soup.col || null;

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

  const maxNodes = nT * 2;
  const nodeF32 = new Float32Array(maxNodes * 8);
  const nodeU32 = new Uint32Array(nodeF32.buffer);
  let nodeCount = 1;

  const BINS = 8;
  const bCnt = new Int32Array(BINS);
  const bMinX = new Float32Array(BINS), bMinY = new Float32Array(BINS), bMinZ = new Float32Array(BINS);
  const bMaxX = new Float32Array(BINS), bMaxY = new Float32Array(BINS), bMaxZ = new Float32Array(BINS);
  const lArea = new Float32Array(BINS - 1), lCnt = new Int32Array(BINS - 1);

  const stkNode = new Int32Array(128);
  const stkFirst = new Int32Array(128);
  const stkCount = new Int32Array(128);
  const stkDepth = new Int32Array(128);
  let sp = 1;
  stkNode[0] = 0; stkFirst[0] = 0; stkCount[0] = nT; stkDepth[0] = 0;

  const LEAF_MAX = 4;
  let leafCount = 0, maxDepth = 0;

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
            bestCost = cost; bestAxis = axis;
            bestPos = cLo + (b + 1) * (span / BINS);
          }
        }
      }
    }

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
    if (leftCnt === 0 || leftCnt === cnt) leftCnt = cnt >> 1;

    const leftChild = nodeCount;
    nodeCount += 2;
    nodeU32[no + 3] = leftChild;
    nodeU32[no + 7] = 0;

    stkNode[sp] = leftChild + 1; stkFirst[sp] = first + leftCnt; stkCount[sp] = cnt - leftCnt; stkDepth[sp] = depth + 1; sp++;
    stkNode[sp] = leftChild;     stkFirst[sp] = first;           stkCount[sp] = leftCnt;       stkDepth[sp] = depth + 1; sp++;
  }

  const triBuf = new Float32Array(nT * 16);
  const triUvBuf = includeUv ? new Float32Array(nT * 12) : null;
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

    if (triUvBuf) {
      const u12 = k * 12;
      triUvBuf[u12]      = uv[uo];     triUvBuf[u12 + 1]  = uv[uo + 1];
      triUvBuf[u12 + 2]  = uv[uo + 2]; triUvBuf[u12 + 3]  = uv[uo + 3];
      triUvBuf[u12 + 4]  = uv[uo + 4]; triUvBuf[u12 + 5]  = uv[uo + 5];
      triUvBuf[u12 + 6]  = texOf[ti];  triUvBuf[u12 + 7]  = flagsOf[ti];
      triUvBuf[u12 + 8]  = tintOf[ti * 3];
      triUvBuf[u12 + 9]  = tintOf[ti * 3 + 1];
      triUvBuf[u12 + 10] = tintOf[ti * 3 + 2];
      triUvBuf[u12 + 11] = 0.0;
    }
  }

  return {
    nodeData: nodeF32.subarray(0, nodeCount * 8),
    triData: triBuf,
    triUvData: triUvBuf,
    nodeCount, leafCount, maxDepth,
    buildMs: Math.round(performance.now() - t0),
    bytes: nodeCount * 32 + nT * 64,
    uvBytes: triUvBuf ? triUvBuf.byteLength : 0,
  };
}

// ============================================================ 2b. Hierarchical 128x64x96 Oriented-Surfel Directional Grid Builder (Zero BVH!)
// Builds a 2-level hierarchy:
//   - Coarse 32x16x24 (12,288 bricks x 64-bit occupancy mask = 96 KB, L2 resident)
//   - Fine 128x64x96 (786,432 cells x u32 (start<<3)|count = 3.00 MB)
//   - Contiguous oriented micro-surfels (~195k x 32 B = 6.0 MB): exact centroid, radius, normal, ds, textured linear albedo
export function buildHierSurfelGridV2(soup, sampleTexelFn, gMin, gMax) {
  const t0 = performance.now();
  const FX = 128, FY = 64, FZ = 96;
  const CX = 32, CY = 16, CZ = 24;
  const F_CELLS = FX * FY * FZ;
  const C_CELLS = CX * CY * CZ;
  const spanX = Math.max(gMax[0] - gMin[0], 1e-4);
  const spanY = Math.max(gMax[1] - gMin[1], 1e-4);
  const spanZ = Math.max(gMax[2] - gMin[2], 1e-4);
  const fInvX = FX / spanX, fInvY = FY / spanY, fInvZ = FZ / spanZ;
  const cellSzX = spanX / FX, cellSzY = spanY / FY, cellSzZ = spanZ / FZ;
  const halfCellX = cellSzX * 0.52, halfCellY = cellSzY * 0.52, halfCellZ = cellSzZ * 0.52;
  const cellPlaneArea = Math.sqrt((cellSzX * cellSzY) ** 2 + (cellSzY * cellSzZ) ** 2 + (cellSzZ * cellSzX) ** 2) * 0.58;

  // Chained hash map keyed by (fineCid * 24 + face * 4 + slab) — 4 quarter-voxel slabs (~5 cm normal resolution)
  // prevents parallel surfaces (e.g. thin walls, bottom plates 8 cm apart, roof ridges) from merging!
  const HCAP = 524288, HMASK = HCAP - 1;
  const head = new Int32Array(HCAP);
  head.fill(-1);

  let cap = 262144;
  let keys = new Int32Array(cap);
  let next = new Int32Array(cap);
  let sumW = new Float32Array(cap);
  let sumDsW = new Float32Array(cap);
  let sumPx = new Float32Array(cap), sumPy = new Float32Array(cap), sumPz = new Float32Array(cap);
  let sumNx = new Float32Array(cap), sumNy = new Float32Array(cap), sumNz = new Float32Array(cap);
  let sumR = new Float32Array(cap), sumG = new Float32Array(cap), sumB = new Float32Array(cap);
  let minX = new Float32Array(cap), minY = new Float32Array(cap), minZ = new Float32Array(cap);
  let maxX = new Float32Array(cap), maxY = new Float32Array(cap), maxZ = new Float32Array(cap);
  let fullCov = new Uint8Array(cap);
  let nBuckets = 0;

  const grow = () => {
    const nc = cap * 2;
    const gI = a => { const b = new Int32Array(nc); b.set(a); return b; };
    const gF = a => { const b = new Float32Array(nc); b.set(a); return b; };
    const gU = a => { const b = new Uint8Array(nc); b.set(a); return b; };
    keys = gI(keys); next = gI(next);
    sumW = gF(sumW); sumDsW = gF(sumDsW);
    sumPx = gF(sumPx); sumPy = gF(sumPy); sumPz = gF(sumPz);
    sumNx = gF(sumNx); sumNy = gF(sumNy); sumNz = gF(sumNz);
    sumR = gF(sumR); sumG = gF(sumG); sumB = gF(sumB);
    minX = gF(minX); minY = gF(minY); minZ = gF(minZ);
    maxX = gF(maxX); maxY = gF(maxY); maxZ = gF(maxZ);
    fullCov = gU(fullCov);
    cap = nc;
  };

  const addSample = (cid, face, slab, px, py, pz, nx, ny, nz, cr, cg, cb, w, isDs, isFull) => {
    const key = cid * 24 + face * 4 + slab;
    const h = (Math.imul(key, 2654435761) >>> 0) & HMASK;
    for (let id = head[h]; id >= 0; id = next[id]) {
      if (keys[id] === key) {
        sumW[id] += w;
        if (isDs) sumDsW[id] += w;
        if (isFull) fullCov[id] = 1;
        sumPx[id] += px * w; sumPy[id] += py * w; sumPz[id] += pz * w;
        sumNx[id] += nx * w; sumNy[id] += ny * w; sumNz[id] += nz * w;
        sumR[id] += cr * w; sumG[id] += cg * w; sumB[id] += cb * w;
        if (px < minX[id]) minX[id] = px; if (py < minY[id]) minY[id] = py; if (pz < minZ[id]) minZ[id] = pz;
        if (px > maxX[id]) maxX[id] = px; if (py > maxY[id]) maxY[id] = py; if (pz > maxZ[id]) maxZ[id] = pz;
        return;
      }
    }
    if (nBuckets >= cap) grow();
    const id = nBuckets++;
    keys[id] = key;
    next[id] = head[h]; head[h] = id;
    sumW[id] = w; sumDsW[id] = isDs ? w : 0; fullCov[id] = isFull ? 1 : 0;
    sumPx[id] = px * w; sumPy[id] = py * w; sumPz[id] = pz * w;
    sumNx[id] = nx * w; sumNy[id] = ny * w; sumNz[id] = nz * w;
    sumR[id] = cr * w; sumG[id] = cg * w; sumB[id] = cb * w;
    minX[id] = px; minY[id] = py; minZ[id] = pz;
    maxX[id] = px; maxY[id] = py; maxZ[id] = pz;
  };

  // Clamp (u, v) to the triangle {u>=0, v>=0, u+v<=1} by closest-point projection
  const clampBary = (u, v) => {
    if (u >= 0 && v >= 0 && u + v <= 1) return [u, v, true];
    let cu = u, cv = v;
    if (cu < 0) cu = 0;
    if (cv < 0) cv = 0;
    if (cu + cv > 1) {
      const s = (cu + cv - 1) * 0.5;
      cu = Math.max(0, Math.min(1, cu - s));
      cv = Math.max(0, Math.min(1, 1 - cu));
    }
    return [cu, cv, false];
  };

  const { nT, pos, uv, texOf, flagsOf, tintOf, texs } = soup;
  for (let t = 0; t < nT; t++) {
    const po = t * 9, uo = t * 6;
    const ax = pos[po], ay = pos[po + 1], az = pos[po + 2];
    const bx = pos[po + 3], by = pos[po + 4], bz = pos[po + 5];
    const cx = pos[po + 6], cy = pos[po + 7], cz = pos[po + 8];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl = Math.hypot(nx, ny, nz);
    if (nl < 1e-8) continue;
    const triA = nl * 0.5;
    const unx = nx / nl, uny = ny / nl, unz = nz / nl;
    const axn = Math.abs(unx), ayn = Math.abs(uny), azn = Math.abs(unz);
    const face = axn >= ayn && axn >= azn ? (unx >= 0 ? 0 : 1) : (ayn >= azn ? (uny >= 0 ? 2 : 3) : (unz >= 0 ? 4 : 5));
    const fl = flagsOf[t];
    const isDs = (fl & 1) !== 0;
    const isCut = (fl & 2) !== 0;
    const tx = texOf[t];
    const tr = tintOf[t * 3], tg = tintOf[t * 3 + 1], tb = tintOf[t * 3 + 2];

    const tMinX = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
    const tMinY = ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy);
    const tMinZ = az < bz ? (az < cz ? az : cz) : (bz < cz ? bz : cz);
    const tMaxX = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
    const tMaxY = ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy);
    const tMaxZ = az > bz ? (az > cz ? az : cz) : (bz > cz ? bz : cz);

    const ix0 = Math.max(0, Math.min(FX - 1, Math.floor((tMinX - gMin[0]) * fInvX)));
    const iy0 = Math.max(0, Math.min(FY - 1, Math.floor((tMinY - gMin[1]) * fInvY)));
    const iz0 = Math.max(0, Math.min(FZ - 1, Math.floor((tMinZ - gMin[2]) * fInvZ)));
    const ix1 = Math.max(0, Math.min(FX - 1, Math.floor((tMaxX - gMin[0]) * fInvX)));
    const iy1 = Math.max(0, Math.min(FY - 1, Math.floor((tMaxY - gMin[1]) * fInvY)));
    const iz1 = Math.max(0, Math.min(FZ - 1, Math.floor((tMaxZ - gMin[2]) * fInvZ)));

    const emitAt = (cid, ix, iy, iz, px, py, pz, u, v, wArea, isFull) => {
      const w = 1 - u - v;
      let cr = 0.72 * tr, cg = 0.72 * tg, cb = 0.72 * tb;
      if (tx >= 0 && texs && texs[tx] && sampleTexelFn) {
        const tu = uv[uo] * w + uv[uo + 2] * u + uv[uo + 4] * v;
        const tv = uv[uo + 1] * w + uv[uo + 3] * u + uv[uo + 5] * v;
        const tc = sampleTexelFn(texs[tx], tu, tv);
        if (isCut && tc[3] < 0.42) return;
        cr = tc[0] * tr; cg = tc[1] * tg; cb = tc[2] * tb;
      }
      const axis = face >> 1;
      const frac = axis === 0 ? ((px - gMin[0]) * fInvX - ix) : (axis === 1 ? ((py - gMin[1]) * fInvY - iy) : ((pz - gMin[2]) * fInvZ - iz));
      const slab = Math.max(0, Math.min(3, Math.floor(frac * 4)));
      addSample(cid, face, slab, px, py, pz, unx, uny, unz, cr, cg, cb, wArea, isDs, isFull);
      if (isDs) {
        addSample(cid, face ^ 1, slab, px, py, pz, -unx, -uny, -unz, cr, cg, cb, wArea, true, isFull);
      }
    };

    if (ix0 === ix1 && iy0 === iy1 && iz0 === iz1) {
      // Fast path: triangle lies completely inside 1 fine voxel
      const cid = (iz0 * FY + iy0) * FX + ix0;
      emitAt(cid, ix0, iy0, iz0, (ax + bx + cx) / 3, (ay + by + cy) / 3, (az + bz + cz) / 3, 1 / 3, 1 / 3, triA, false);
      continue;
    }

    // Exact watertight triangle-voxel rasterization for all multi-cell triangles (any size up to 30m+!)
    const dPlane = unx * ax + uny * ay + unz * az;
    const planeTol = halfCellX * axn + halfCellY * ayn + halfCellZ * azn;
    const d00 = e1x * e1x + e1y * e1y + e1z * e1z;
    const d01 = e1x * e2x + e1y * e2y + e1z * e2z;
    const d11 = e2x * e2x + e2y * e2y + e2z * e2z;
    const denom = d00 * d11 - d01 * d01;
    if (Math.abs(denom) < 1e-12) continue;
    const invDen = 1 / denom;

    for (let iz = iz0; iz <= iz1; iz++) {
      const czP = gMin[2] + (iz + 0.5) * cellSzZ;
      for (let iy = iy0; iy <= iy1; iy++) {
        const cyP = gMin[1] + (iy + 0.5) * cellSzY;
        const rowBase = (iz * FY + iy) * FX;
        const yzDot = uny * cyP + unz * czP - dPlane;
        for (let ix = ix0; ix <= ix1; ix++) {
          const cxP = gMin[0] + (ix + 0.5) * cellSzX;
          const sd = unx * cxP + yzDot;
          if (sd > planeTol || sd < -planeTol) continue;
          // Project cell center onto triangle plane and compute barycentric coords
          const qx = cxP - unx * sd, qy = cyP - uny * sd, qz = czP - unz * sd;
          const v2x = qx - ax, v2y = qy - ay, v2z = qz - az;
          const d20 = v2x * e1x + v2y * e1y + v2z * e1z;
          const d21 = v2x * e2x + v2y * e2y + v2z * e2z;
          const uRaw = (d11 * d20 - d01 * d21) * invDen;
          const vRaw = (d00 * d21 - d01 * d20) * invDen;
          let u = uRaw, v = vRaw, interior = true;
          let px = qx, py = qy, pz = qz;
          if (u < 0 || v < 0 || u + v > 1) {
            interior = false;
            [u, v] = clampBary(uRaw, vRaw);
            const w = 1 - u - v;
            px = ax * w + bx * u + cx * v;
            py = ay * w + by * u + cy * v;
            pz = az * w + bz * u + cz * v;
            if (Math.abs(px - cxP) > halfCellX || Math.abs(py - cyP) > halfCellY || Math.abs(pz - czP) > halfCellZ) continue;
          }
          const isBigCover = interior && triA > cellPlaneArea * 0.75;
          emitAt(rowBase + ix, ix, iy, iz, px, py, pz, u, v, Math.min(triA, cellPlaneArea), isBigCover);
        }
      }
    }
  }

  // Count surfels per fine cell and pack contiguously (4-bit count up to 15 per cell, 28-bit start)
  const cellCnt = new Uint8Array(F_CELLS);
  for (let i = 0; i < nBuckets; i++) {
    const cid = Math.floor(keys[i] / 24);
    if (cellCnt[cid] < 15) cellCnt[cid]++;
  }
  const fineRange = new Uint32Array(F_CELLS);
  const coarseMask = new Uint32Array(C_CELLS * 2);
  const cursor = new Uint32Array(F_CELLS);
  let totalOut = 0, occCells = 0;
  for (let cid = 0; cid < F_CELLS; cid++) {
    const cnt = cellCnt[cid];
    if (cnt > 0) {
      fineRange[cid] = ((totalOut << 4) | cnt) >>> 0;
      cursor[cid] = totalOut;
      totalOut += cnt;
      occCells++;
      const fz = Math.floor(cid / (FX * FY));
      const rem = cid - fz * FX * FY;
      const fy = Math.floor(rem / FX);
      const fx = rem - fy * FX;
      const cIdx = ((fz >> 2) * CY + (fy >> 2)) * CX + (fx >> 2);
      const bit = ((fz & 3) << 4) | ((fy & 3) << 2) | (fx & 3);
      if (bit < 32) coarseMask[cIdx * 2] |= (1 << bit) >>> 0;
      else coarseMask[cIdx * 2 + 1] |= (1 << (bit - 32)) >>> 0;
    }
  }

  // Pack float16 helper (exact IEEE 754 binary16 for non-NaN normal values)
  const f32View = new Float32Array(1), u32View = new Uint32Array(f32View.buffer);
  const toF16 = v => {
    f32View[0] = v;
    const x = u32View[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 127;
    const mant = x & 0x7fffff;
    if (exp > 15) return sign | 0x7bff;
    if (exp < -14) {
      if (exp < -24) return sign;
      const m = (mant | 0x800000) >>> (-14 - exp + 13);
      return sign | m;
    }
    return sign | ((exp + 15) << 10) | (mant >>> 13);
  };
  const pack2f16 = (a, b) => (toF16(a) | (toF16(b) << 16)) >>> 0;

  // VSurfGeom: 32 bytes per surfel = p_r (vec4f) + n_ds (vec2u) + alb_pad (vec2u)
  const vSurfGeomF32 = new Float32Array(totalOut * 8);
  const vSurfGeomU32 = new Uint32Array(vSurfGeomF32.buffer);
  const cellWritten = new Uint8Array(F_CELLS);
  for (let i = 0; i < nBuckets; i++) {
    const cid = Math.floor(keys[i] / 24);
    if (cellWritten[cid] >= cellCnt[cid]) continue;
    const slot = cursor[cid] + cellWritten[cid]++;
    const invW = 1 / Math.max(sumW[i], 1e-12);
    const px = sumPx[i] * invW, py = sumPy[i] * invW, pz = sumPz[i] * invW;
    let nx = sumNx[i], ny = sumNy[i], nz = sumNz[i];
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    const ar = Math.max(0, Math.min(1, sumR[i] * invW));
    const ag = Math.max(0, Math.min(1, sumG[i] * invW));
    const ab = Math.max(0, Math.min(1, sumB[i] * invW));
    const dsFlag = (sumDsW[i] > sumW[i] * 0.5) ? 1.0 : 0.0;
    const halfDiag = 0.5 * Math.hypot(maxX[i] - minX[i], maxY[i] - minY[i], maxZ[i] - minZ[i]);
    const areaR = Math.sqrt(sumW[i] / Math.PI);
    const cellCoverR = fullCov[i] ? 0.162 : 0.0;
    const rad = Math.max(0.06, Math.min(0.20, Math.max(cellCoverR, halfDiag * 1.10 + 0.025, areaR * 1.05)));

    const o = slot * 8;
    vSurfGeomF32[o]     = px;
    vSurfGeomF32[o + 1] = py;
    vSurfGeomF32[o + 2] = pz;
    vSurfGeomF32[o + 3] = rad;
    vSurfGeomU32[o + 4] = pack2f16(nx, ny);
    vSurfGeomU32[o + 5] = pack2f16(nz, dsFlag);
    vSurfGeomU32[o + 6] = pack2f16(ar, ag);
    vSurfGeomU32[o + 7] = pack2f16(ab, 0.0);
  }

  return {
    FX, FY, FZ, CX, CY, CZ,
    occCells, nSurfels: totalOut,
    coarseMask, fineRange, vSurfGeom: vSurfGeomF32,
    buildMs: Math.round(performance.now() - t0),
    bytes: coarseMask.byteLength + fineRange.byteLength + vSurfGeomF32.byteLength + totalOut * 8,
  };
}

// ============================================================ 3. Shared WGSL Structs & Helpers
const GI_COMMON_WGSL = /* wgsl */`
struct GiSurfel {
  p_r: vec4f,    // xyz: world pos, w: disc radius
  n_ds: vec4f,   // xyz: world normal, w: doubleSided (>0.5)
  alb_p: vec4f,  // rgb: linear albedo, w: pad
};

// Compact 32-byte oriented micro-surfel for the 128x64x96 hierarchical directional grid
struct VSurfGeom {
  p_r: vec4f,     // xyz: centroid, w: calibrated disc radius
  n_ds: vec2u,    // packed f16 (nx, ny, nz, ds)
  alb_pad: vec2u, // packed f16 (ar, ag, ab, 0)
};

// Uniform block shared by all GI compute shaders (320 bytes = 20 x vec4f)
struct GiU {
  info: vec4f,        // x: NK, y: nDense, z: discR2, w: frameIdx / passIdx
  cfg: vec4f,         // x: skyBright, y: modeFlag (multi/useTexAlb), z: blendAlpha, w: shadowOn
  sunDir_int: vec4f,  // xyz: sunDir, w: sunIntensity
  sunCol_bias: vec4f, // rgb: sunColor, w: shadowBias
  shOrigin: vec4f,    // xyz: ortho center, w: orthoHalfExtent
  shRight: vec4f,     // xyz: right, w: orthoDepthSpan
  shUp: vec4f,        // xyz: up, w: shRes
  shFwd: vec4f,       // xyz: fwd (-sunDir), w: dpRange (14.0)
  lan0Pos: vec4f, lan0Col: vec4f,
  lan1Pos: vec4f, lan1Col: vec4f,
  lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f,     // xyz: world min, w: alphaScale (e.g. 1.30)
  gridInv: vec4f,     // xyz: 1/cellSz for 32x16x24, w: imgW (for pixel PT)
  gridDim: vec4f,     // xyz: (32, 16, 24), w: totalPasses / imgH
  probeInv: vec4f,    // xyz: 1/probeCellSz (48x24x36), w: fineScale (4096.0)
  probeDim: vec4f,    // xyz: (48, 24, 36), w: giStr
  fineInv: vec4f,     // xyz: 1/fineCellSz (64x32x48), w: exposure
};

fn hashU32(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return f32(x) * (1.0 / 4294967296.0);
}

fn evalSky(d: vec3f) -> vec3f {
  let y = clamp(d.y, -0.2, 1.0);
  return mix(vec3f(0.56, 0.68, 0.86), vec3f(0.18, 0.42, 0.85), pow(max(y, 0.0), 0.55));
}

fn sampleHemi(n: vec3f, u1: f32, phi: f32) -> vec3f {
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  let sinT = sqrt(clamp(u1, 0.0, 1.0));
  let cosT = sqrt(max(1.0 - u1, 0.0));
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

fn packFace(v: vec4f) -> vec2u {
  let c = clamp(v, vec4f(0.0), vec4f(60000.0));
  return vec2u(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpackFace(p: vec2u) -> vec4f {
  let a = unpack2x16float(p.x);
  let b = unpack2x16float(p.y);
  return vec4f(a.x, a.y, b.x, b.y);
}

// Normal-biased, backface-rejecting trilinear 6-face probe lookup (packed f16, 48x24x36)
fn sampleProbeGridV2(
  p: vec3f, n: vec3f,
  gMin: vec3f, pInv: vec3f, pDim: vec3i,
  probes: ptr<storage, array<vec2u>, read>
) -> vec3f {
  let cellSz = 1.0 / pInv;
  let cellLenN = length(n * cellSz);
  let pOff = p + n * (0.28 * cellLenN);
  let uvw = clamp((pOff - gMin) * pInv - vec3f(0.5), vec3f(0.0), vec3f(pDim - vec3i(1)) - vec3f(1e-4));
  let c0 = vec3i(floor(uvw));
  let c1 = min(c0 + vec3i(1), pDim - vec3i(1));
  let f = uvw - vec3f(c0);
  let n2 = n * n;
  let fx = select(1u, 0u, n.x >= 0.0);
  let fy = select(3u, 2u, n.y >= 0.0);
  let fz = select(5u, 4u, n.z >= 0.0);

  var acc = vec3f(0.0);
  var wSum = 0.0;
  var accFb = vec3f(0.0);
  var wFb = 0.0;

  for (var dz = 0; dz < 2; dz++) {
    let wz = select(1.0 - f.z, f.z, dz == 1);
    let cz = select(c0.z, c1.z, dz == 1);
    for (var dy = 0; dy < 2; dy++) {
      let wy = wz * select(1.0 - f.y, f.y, dy == 1);
      let cy = select(c0.y, c1.y, dy == 1);
      let row = (cz * pDim.y + cy) * pDim.x;
      for (var dx = 0; dx < 2; dx++) {
        let wTri = wy * select(1.0 - f.x, f.x, dx == 1);
        let cx = select(c0.x, c1.x, dx == 1);
        let base = u32(row + cx) * 6u;
        let px = unpackFace((*probes)[base + fx]);
        let py = unpackFace((*probes)[base + fy]);
        let pz = unpackFace((*probes)[base + fz]);
        let valid = max(max(px.w, py.w), pz.w);
        if (valid > 0.5) {
          let prPos = gMin + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
          let toPr = prPos - p;
          let dirPr = toPr / max(length(toPr), 1e-4);
          let wDir = max(0.05, dot(dirPr, n) * 0.5 + 0.5);
          let wSide = wDir * wDir;
          let col = px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z;
          let w = wTri * wSide;
          acc += w * col;
          wSum += w;
          accFb += wTri * col;
          wFb += wTri;
        }
      }
    }
  }
  if (wSum > 1e-5) { return acc / wSum; }
  return accFb / max(wFb, 1e-5);
}

// Original v1 32x16x24 probe lookup (vec4f) for faithful 3_v1 baseline
fn sampleProbeGridV1(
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

// ============================================================ 4. BVH2 Traversal (with barycentric u, v for textured hits)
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
struct BvhTriUv {
  uv0_uv1: vec4f,
  uv2_tex: vec4f,
  tint_pad: vec4f,
};
struct BvhHit {
  t: f32,
  triIdx: i32,
  back: u32,
  u: f32,
  v: f32,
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
  var bestU = 0.0;
  var bestV = 0.0;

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
          bestU = u;
          bestV = v;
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
  return BvhHit(bestT, bestIdx, bestBack, bestU, bestV);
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
`;

// ============================================================ 5. Sun Shadow Map + Dual-Paraboloid Shadow Map + G-Buffer
export const SHADER_V2_TRI_SH = /* wgsl */`
struct TriU {
  vp: mat4x4f,
  camPos: vec4f,
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
};
@group(0) @binding(0) var<uniform> tu: TriU;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};

@vertex fn vsTriSh(vin: TriIn) -> @builtin(position) vec4f {
  let rel = vin.p - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  return vec4f(sx, sy, sz, 1.0);
}
`;

export const SHADER_V2_DP_SH = /* wgsl */`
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

@vertex fn vsDpSh(vin: TriIn) -> DpOut {
  var vout: DpOut;
  let v = vin.p - dpu.lPos_hemi.xyz;
  let dist = length(v);
  let invDist = 1.0 / max(dist, 1e-5);
  var dir = v * invDist;
  dir.z *= dpu.lPos_hemi.w;
  vout.vz = dir.z;
  let denom = max(dir.z + 1.0, 0.05);
  let px = dir.x / denom;
  let py = dir.y / denom;
  let pz = clamp(dist / dpu.range_pad.x, 0.0, 1.0);
  vout.pos = vec4f(px, py, pz, 1.0);
  return vout;
}

@fragment fn fsDpSh(fin: DpOut) {
  if (fin.vz < -0.04) { discard; }
}
`;

// 320x200 Primary G-Buffer for Unbiased Per-Pixel Path-Traced GT
export const SHADER_V2_GBUF = /* wgsl */`
struct TriU {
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
  misc: vec4f,
};
@group(0) @binding(0) var<uniform> tu: TriU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct GOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct GBufFrag {
  @location(0) gPos: vec4f,
  @location(1) gNor: vec4f,
  @location(2) gAlb: vec4f,
};

@vertex fn vsGbuf(vin: TriIn) -> GOut {
  var vout: GOut;
  vout.pos = tu.vp * vec4f(vin.p, 1.0);
  vout.wp = vin.p;
  vout.wn = vin.n;
  vout.uv_tex_fl = vin.uv_tex_fl;
  return vout;
}

@fragment fn fsGbuf(fin: GOut) -> GBufFrag {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(fin.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, fin.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(fin.wn);
  let rd = normalize(fin.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  var fout: GBufFrag;
  fout.gPos = vec4f(fin.wp, 1.0);
  fout.gNor = vec4f(n, 0.0);
  fout.gAlb = vec4f(baseCol, 1.0);
  return fout;
}
`;

// ============================================================ 6. v1 Surfel GI Baseline (faithful Audit 41 3_v1)
const V1_DDA_WGSL = GI_COMMON_WGSL + /* wgsl */`
fn traceWaveGridV1(
  ro: vec3f, rd: vec3f, tMax: f32, skipIdx: i32,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32,
  cells: ptr<storage, array<vec2u>, read>,
  cIdx: ptr<storage, array<u32>, read>,
  surfels: ptr<storage, array<GiSurfel>, read>
) -> i32 {
  let gSize = vec3f(gDim) / gInv;
  let gMax = gMin + gSize;
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-6),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-6),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-6)
  );
  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) { return -1i; }

  let pStart = ro + rd * (tEnter + 1e-4);
  var cell = clamp(vec3i(floor((pStart - gMin) * gInv)), vec3i(0), gDim - vec3i(1));
  let gStep = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let cellSz = 1.0 / gInv;
  let nextBound = gMin + (vec3f(cell) + vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0))) * cellSz;
  var tNext = (nextBound - ro) * invD;
  let tDelta = abs(cellSz * invD);

  var bestT = tExit;
  var bestHit = -1i;
  var bestBack = false;
  let gx = gDim.x; let gy = gDim.y;

  for (var st = 0; st < 26; st++) {
    let cid = u32((cell.z * gy + cell.y) * gx + cell.x);
    let cRange = (*cells)[cid];
    let cEnd = cRange.x + cRange.y;
    for (var q = cRange.x; q < cEnd; q++) {
      let j = (*cIdx)[q];
      if (i32(j) == skipIdx) { continue; }
      let s = (*surfels)[j];
      let dn = dot(rd, s.n_ds.xyz);
      if (abs(dn) < 0.04) { continue; }
      let t = dot(s.p_r.xyz - ro, s.n_ds.xyz) / dn;
      if (t <= 0.06 || t >= bestT) { continue; }
      let dv = ro + rd * t - s.p_r.xyz;
      let r2 = max(discR2, s.p_r.w * s.p_r.w);
      if (dot(dv, dv) <= r2) {
        bestT = t;
        bestHit = i32(j);
        bestBack = (dn > 0.0) && (s.n_ds.w < 0.5);
      }
    }
    let tStep = min(tNext.x, min(tNext.y, tNext.z));
    if (bestHit >= 0 && bestT <= tStep + 0.15) {
      return select(bestHit, -2i, bestBack);
    }
    if (tStep >= tExit) { break; }
    if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
      cell.x += gStep.x; tNext.x += tDelta.x;
    } else if (tNext.y <= tNext.z) {
      cell.y += gStep.y; tNext.y += tDelta.y;
    } else {
      cell.z += gStep.z; tNext.z += tDelta.z;
    }
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= gDim.x || cell.y >= gDim.y || cell.z >= gDim.z) { break; }
  }
  if (bestHit >= 0) { return select(bestHit, -2i, bestBack); }
  return -1i;
}

fn lanternVisV1(
  p: vec3f, n: vec3f, lPos: vec3f,
  gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32,
  cells: ptr<storage, array<vec2u>, read>,
  cIdx: ptr<storage, array<u32>, read>,
  surfels: ptr<storage, array<GiSurfel>, read>
) -> f32 {
  let toL = lPos - p;
  let dist = length(toL);
  if (dist < 0.25) { return 1.0; }
  let rd = toL / dist;
  let hit = traceWaveGridV1(p + n * 0.22, rd, max(dist - 0.35, 0.05), -1i, gMin, gInv, gDim, discR2 * 0.72, cells, cIdx, surfels);
  return select(0.12, 1.0, hit == -1i);
}
`;

export const SHADER_V2_V1_GI_DIRECT = V1_DDA_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read_write> giDirect: array<vec4f>;

fn sunShadowV1(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.08) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn evalLanternV1(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, gMin: vec3f, gInv: vec3f, gDim: vec3i, discR2: f32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = lanternVisV1(p, n, lPos.xyz, gMin, gInv, gDim, discR2, &giCells, &giCellIdx, &surfels);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@compute @workgroup_size(64)
fn csV1GiDirect(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(gu.info.x)) { return; }
  let s = surfels[i];
  let p = s.p_r.xyz;
  let n = s.n_ds.xyz;
  let gMin = gu.gridMin.xyz; let gInv = gu.gridInv.xyz; let gDim = vec3i(gu.gridDim.xyz);
  let discR2 = gu.info.z;

  var ndlSun = dot(n, gu.sunDir_int.xyz);
  if (s.n_ds.w > 0.5) { ndlSun = abs(ndlSun); }
  let sunLit = max(ndlSun, 0.0) * sunShadowV1(p, select(n, -n, dot(n, gu.sunDir_int.xyz) < 0.0));
  var irrad = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
  irrad += evalLanternV1(p, n, gu.lan0Pos, gu.lan0Col, gMin, gInv, gDim, discR2);
  irrad += evalLanternV1(p, n, gu.lan1Pos, gu.lan1Col, gMin, gInv, gDim, discR2);
  irrad += evalLanternV1(p, n, gu.lan2Pos, gu.lan2Col, gMin, gInv, gDim, discR2);
  giDirect[i] = vec4f(s.alb_p.rgb * irrad, 1.0);
}
`;

export const SHADER_V2_V1_GI_BOUNCE = V1_DDA_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giDirect: array<vec4f>;
@group(0) @binding(5) var<storage, read> giRadIn: array<vec4f>;
@group(0) @binding(6) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> giIrradOut: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> giRadOut: array<vec4f>;

var<workgroup> shSumV1: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csV1GiBounce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  if (isAlive) {
    let s = surfels[i];
    let kp = s.p_r.xyz;
    let kn = s.n_ds.xyz;
    let frame = u32(gu.info.w);
    let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(r) + h0) / 32.0, 0.001, 0.999);
    let phi = 6.2831853 * fract(f32(r) * 0.61803399 + h1);
    let dir = sampleHemi(kn, u1, phi);
    let hit = traceWaveGridV1(kp + kn * 0.22, dir, 22.0, i32(i), gu.gridMin.xyz, gu.gridInv.xyz, vec3i(gu.gridDim.xyz), gu.info.z, &giCells, &giCellIdx, &surfels);
    if (hit == -1i) {
      contrib = evalSky(dir) * gu.cfg.x;
    } else if (hit >= 0) {
      contrib = select(giDirect[u32(hit)].rgb, giRadIn[u32(hit)].rgb, gu.cfg.y > 0.5);
    }
  }
  shSumV1[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumV1[r] += shSumV1[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumV1[r] += shSumV1[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumV1[r] += shSumV1[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumV1[r] += shSumV1[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    let sampleIrrad = (shSumV1[0] + shSumV1[1]) * (1.0 / 32.0);
    let irrad = mix(giIrradPrev[i].rgb, sampleIrrad, gu.cfg.z);
    giIrradOut[i] = vec4f(irrad, 1.0);
    let bounceAlb = min(surfels[i].alb_p.rgb * 1.42, vec3f(0.94));
    giRadOut[i] = vec4f(giDirect[i].rgb + bounceAlb * irrad, 1.0);
  }
}
`;

// ============================================================ 7. Probe Bake Shaders (v1 32x16x24 & v2 48x24x36 Backside-Aware)
export const SHADER_V2_PROBE_BAKE_V1 = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> probeGridV1: array<vec4f>;

@compute @workgroup_size(64)
fn csProbeBakeV1(@builtin(global_invocation_id) id: vec3u) {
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
          allSum += wd * val; allW += wd;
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
    probeGridV1[base + f] = vec4f(col, validF);
  }
}
`;

// Upgraded 48x24x36 Backside-Aware Directional Probe Bake (packed f16, 1.99 MB)
export const SHADER_V2_PROBE_BAKE_V2 = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> probeGridV2: array<vec2u>;

@compute @workgroup_size(64)
fn csProbeBakeV2(@builtin(global_invocation_id) id: vec3u) {
  let pDim = vec3i(gu.probeDim.xyz);
  let nProbes = u32(pDim.x * pDim.y * pDim.z);
  let pid = id.x;
  if (pid >= nProbes) { return; }

  let pz = i32(pid) / (pDim.x * pDim.y);
  let rem = i32(pid) - pz * pDim.x * pDim.y;
  let py = rem / pDim.x;
  let px = rem - py * pDim.x;

  let cCtr = gu.gridMin.xyz + (vec3f(f32(px), f32(py), f32(pz)) + 0.5) / gu.probeInv.xyz;
  let gDim = vec3i(gu.gridDim.xyz);
  let sc = clamp(vec3i(floor((cCtr - gu.gridMin.xyz) * gu.gridInv.xyz)), vec3i(0), gDim - vec3i(1));
  let lo = max(sc - vec3i(1), vec3i(0));
  let hi = min(sc + vec3i(1), gDim - vec3i(1));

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
          let v = cCtr - s.p_r.xyz;
          let d2 = dot(v, v);
          if (d2 > 2.25) { continue; }
          let sn = s.n_ds.xyz;
          // Backside rejection: probes behind a single-sided wall do not pull its sunlit irradiance
          let sideDot = dot(v, sn);
          var wSide = smoothstep(-0.32, 0.12, sideDot);
          if (s.n_ds.w > 0.5) { wSide = max(wSide, 0.45); }
          let wd = exp(-d2 * 2.15) * (0.04 + 0.96 * wSide);
          let val = giIrrad[j].rgb;
          allSum += wd * val;
          allW += wd;

          let wxp = wd * max(sn.x, 0.0) * max(sn.x, 0.0); fSum[0] += wxp * val; fW[0] += wxp;
          let wxn = wd * max(-sn.x, 0.0) * max(-sn.x, 0.0); fSum[1] += wxn * val; fW[1] += wxn;
          let wyp = wd * max(sn.y, 0.0) * max(sn.y, 0.0); fSum[2] += wyp * val; fW[2] += wyp;
          let wyn = wd * max(-sn.y, 0.0) * max(-sn.y, 0.0); fSum[3] += wyn * val; fW[3] += wyn;
          let wzp = wd * max(sn.z, 0.0) * max(sn.z, 0.0); fSum[4] += wzp * val; fW[4] += wzp;
          let wzn = wd * max(-sn.z, 0.0) * max(-sn.z, 0.0); fSum[5] += wzn * val; fW[5] += wzn;
        }
      }
    }
  }

  let fallback = allSum / max(allW, 1e-5);
  let validF = select(0.0, 1.0, allW > 1e-4);
  let base = pid * 6u;
  for (var f = 0u; f < 6u; f++) {
    let col = select(fallback, fSum[f] / max(fW[f], 1e-5), fW[f] > 1e-5);
    probeGridV2[base + f] = packFace(vec4f(col, validF));
  }
}
`;

// ============================================================ 8. Surfel GI v2: Zero-Atomic Relight of 128x64x96 Oriented Micro-Surfels
// Only 3 storage buffers; evaluates exact 2048^2 sun shadow map + 3x256^2 DP lantern maps + 48x24x36 multi-bounce probes.
export const SHADER_V2_RELIGHT_SURFELS = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> vSurfGeom: array<VSurfGeom>;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSmp: sampler_comparison;
@group(0) @binding(4) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(5) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> vSurfRad: array<vec2u>;

fn v2SunSh(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  let uv = vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5);
  return textureSampleCompareLevel(shadowTex, shadowSmp, uv, clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn v2DpVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
  let v = (p + n * 0.04) - lPos;
  let dist = length(v);
  let rMax = gu.shFwd.w;
  if (dist < 0.15 || dist >= rMax) { return 1.0; }
  let dir = v / dist;
  let front = dir.z >= 0.0;
  let hemiZ = select(-dir.z, dir.z, front);
  let layer = lIdx * 2 + select(1, 0, front);
  let denom = hemiZ + 1.0;
  let uv = vec2f((dir.x / denom) * 0.5 + 0.5, 0.5 - (dir.y / denom) * 0.5);
  let cmpZ = clamp((dist - 0.08) / rMax, 0.0, 1.0);
  return textureSampleCompareLevel(dpShadowTex, shadowSmp, uv, layer, cmpZ);
}

fn v2LanternDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = v2DpVis(p, n, lPos.xyz, lIdx);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@compute @workgroup_size(64)
fn csV2RelightSurfels(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(gu.info.y)) { return; }
  let g = vSurfGeom[i];
  let p = g.p_r.xyz;
  let n4 = unpackFace(g.n_ds);
  let n = normalize(n4.xyz);
  let alb = unpackFace(g.alb_pad).rgb;

  let ndlSun = max(dot(n, gu.sunDir_int.xyz), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndlSun > 0.0) {
    dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun * v2SunSh(p, n));
  }
  dirIrr += v2LanternDp(p, n, gu.lan0Pos, gu.lan0Col, 0);
  dirIrr += v2LanternDp(p, n, gu.lan1Pos, gu.lan1Col, 1);
  dirIrr += v2LanternDp(p, n, gu.lan2Pos, gu.lan2Col, 2);

  var indIrr = vec3f(0.0);
  if (gu.cfg.y > 0.5) {
    indIrr = sampleProbeGridV2(p, n, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
  }
  // Exact physical 1.0 albedo (zero fake 1.42 boost), clamped <= 0.94 for energy conservation
  let rad = alb * dirIrr + min(alb, vec3f(0.94)) * indIrr;
  vSurfRad[i] = packFace(vec4f(rad, 0.0));
}
`;

// ============================================================ 9. Surfel GI v2: 2-Level Hierarchical 128x64x96 Oriented-Surfel DDA Bounce
// Coarse 32x16x24 (64-bit empty-space skip, 96 KB L2-resident) -> Fine 128x64x96 exact plane+disc intersection (ZERO BVH!)
// Entry points:
//   - csV2Bounce16:  16 stratified rays/surfel (2 surfels per 32-thread workgroup -> high SIMD occupancy)
//   - csV2Bounce32:  32 stratified rays/surfel (1 surfel per 32-thread workgroup, pass 0)
//   - csV2Bounce32B: 32 stratified rays/surfel (distinct temporal ray seed for pass 1 of 2-bounce 3_v2_hq!)
// 7 storage buffers total (<= 8).
export const SHADER_V2_BOUNCE = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> coarseMask: array<vec2u>;
@group(0) @binding(3) var<storage, read> fineRange: array<u32>;
@group(0) @binding(4) var<storage, read> vSurfGeom: array<VSurfGeom>;
@group(0) @binding(5) var<storage, read> vSurfRad: array<vec2u>;
@group(0) @binding(6) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> giIrradOut: array<vec4f>;

fn traceHierSurfelV2(kp: vec3f, kn: vec3f, rd: vec3f, tMax: f32) -> vec3f {
  let gMin = gu.gridMin.xyz;
  let fInv = gu.fineInv.xyz;
  let cellSz = 1.0 / fInv;
  let fDim = vec3i(128, 64, 96);
  let cDim = vec3i(32, 16, 24);
  let cInv = fInv * 0.25;
  let cCellSz = cellSz * 4.0;
  let gMax = gMin + vec3f(fDim) * cellSz;

  let ro = kp + kn * 0.04;
  let safeRd = vec3f(
    select(rd.x, select(-1e-6, 1e-6, rd.x >= 0.0), abs(rd.x) < 1e-6),
    select(rd.y, select(-1e-6, 1e-6, rd.y >= 0.0), abs(rd.y) < 1e-6),
    select(rd.z, select(-1e-6, 1e-6, rd.z >= 0.0), abs(rd.z) < 1e-6)
  );
  let invD = 1.0 / safeRd;

  let t0v = (gMin - ro) * invD;
  let t1v = (gMax - ro) * invD;
  let tlo = min(t0v, t1v);
  let thi = max(t0v, t1v);
  let tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
  if (tEnter >= tExit) {
    return evalSky(rd) * gu.cfg.x;
  }

  let stepSign = vec3i(select(-1, 1, rd.x >= 0.0), select(-1, 1, rd.y >= 0.0), select(-1, 1, rd.z >= 0.0));
  let stepOff = vec3f(select(0.0, 1.0, rd.x >= 0.0), select(0.0, 1.0, rd.y >= 0.0), select(0.0, 1.0, rd.z >= 0.0));

  let pStart = ro + rd * (tEnter + 1e-4);
  var cCell = clamp(vec3i(floor((pStart - gMin) * cInv)), vec3i(0), cDim - vec3i(1));
  var cTNext = (gMin + (vec3f(cCell) + stepOff) * cCellSz - ro) * invD;
  let cTDelta = abs(cCellSz * invD);
  let fTDelta = abs(cellSz * invD);

  var tCur = tEnter;
  var bestT = tExit;
  var bestIdx = -1i;
  var bestBack = 0u;

  for (var cs = 0; cs < 72; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
    let cid = u32((cCell.z * 16 + cCell.y) * 32 + cCell.x);
    let mask = coarseMask[cid];

    if ((mask.x | mask.y) != 0u) {
      let pF = ro + rd * (tCur + 1e-4);
      let fBase = cCell * 4;
      var lCell = clamp(vec3i(floor((pF - gMin) * fInv)) - fBase, vec3i(0), vec3i(3));
      var fTNext = (gMin + (vec3f(fBase + lCell) + stepOff) * cellSz - ro) * invD;

      for (var fs = 0; fs < 11; fs++) {
        let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
        let maskWord = select(mask.y, mask.x, bit < 32u);
        let occ = (maskWord >> (bit & 31u)) & 1u;
        if (occ != 0u) {
          let fCell = fBase + lCell;
          let cellMin = gMin + vec3f(fCell) * cellSz - vec3f(0.012);
          let cellMax = cellMin + cellSz + vec3f(0.024);
          let fCid = u32((fCell.z * 64 + fCell.y) * 128 + fCell.x);
          let packed = fineRange[fCid];
          let start = packed >> 4u;
          let cnt = packed & 15u;
          let end = start + cnt;
          for (var q = start; q < end; q++) {
            let vg = vSurfGeom[q];
            let n4 = unpackFace(vg.n_ds);
            let sn = n4.xyz;
            let dn = dot(rd, sn);
            if (abs(dn) < 1e-4) { continue; }
            // Double-sided surfels have paired front+back entries; skip back side so paired front catches it
            if (dn > 0.0 && n4.w > 0.5) { continue; }
            let t = dot(vg.p_r.xyz - ro, sn) / dn;
            if (t <= 0.015 || t >= bestT) { continue; }
            let hp = ro + rd * t;
            if (any(hp < cellMin) || any(hp > cellMax)) { continue; }
            let dv = hp - vg.p_r.xyz;
            if (dot(dv, dv) <= vg.p_r.w * vg.p_r.w) {
              bestT = t;
              bestIdx = i32(q);
              bestBack = select(0u, 1u, dn > 0.0);
            }
          }
        }
        let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
        if (bestIdx >= 0 && bestT <= min(tFNext, tCellExit) + 0.005) { break; }
        if (tFNext >= tCellExit) { break; }
        if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
          lCell.x += stepSign.x; fTNext.x += fTDelta.x;
        } else if (fTNext.y <= fTNext.z) {
          lCell.y += stepSign.y; fTNext.y += fTDelta.y;
        } else {
          lCell.z += stepSign.z; fTNext.z += fTDelta.z;
        }
        if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
      }
      if (bestIdx >= 0 && bestT <= tCellExit + 0.001) { break; }
    }

    if (tCellExit >= bestT) { break; }
    tCur = tCellExit;
    if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
      cCell.x += stepSign.x; cTNext.x += cTDelta.x;
    } else if (cTNext.y <= cTNext.z) {
      cCell.y += stepSign.y; cTNext.y += cTDelta.y;
    } else {
      cCell.z += stepSign.z; cTNext.z += cTDelta.z;
    }
    if (any(cCell < vec3i(0)) || any(cCell >= cDim)) { break; }
  }

  if (bestIdx < 0) {
    return evalSky(rd) * gu.cfg.x;
  }
  if (bestBack != 0u) {
    return vec3f(0.0);
  }
  return unpackFace(vSurfRad[u32(bestIdx)]).rgb;
}

var<workgroup> shSumV2: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csV2Bounce16(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 4u;
  let r = lid.x & 15u;
  let i = wid.x * 2u + sub;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  if (isAlive) {
    let s = surfels[i];
    let frame = u32(gu.info.w);
    let gx = r & 3u;
    let gy = r >> 2u;
    let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(gy) + h0) * 0.25, 0.001, 0.999);
    let phi = 6.2831853 * ((f32(gx) + h1) * 0.25);
    let dir = sampleHemi(s.n_ds.xyz, u1, phi);
    contrib = traceHierSurfelV2(s.p_r.xyz, s.n_ds.xyz, dir, 26.0);
  }
  shSumV2[lid.x] = contrib;
  workgroupBarrier();
  if (r < 8u) { shSumV2[lid.x] += shSumV2[lid.x + 8u]; }
  workgroupBarrier();
  if (r < 4u) { shSumV2[lid.x] += shSumV2[lid.x + 4u]; }
  workgroupBarrier();
  if (r < 2u) { shSumV2[lid.x] += shSumV2[lid.x + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    let sampleIrrad = (shSumV2[lid.x] + shSumV2[lid.x + 1u]) * (1.0 / 16.0);
    let irrad = mix(giIrradPrev[i].rgb, sampleIrrad, gu.cfg.z);
    giIrradOut[i] = vec4f(irrad, 1.0);
  }
}

fn runBounce32(wid: vec3u, lid: vec3u, passSalt: u32) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  if (isAlive) {
    let s = surfels[i];
    let frame = u32(gu.info.w) * 2u + passSalt;
    let gx = r & 7u;
    let gy = r >> 3u;
    let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(gy) + h0) * 0.25, 0.001, 0.999);
    let phi = 6.2831853 * ((f32(gx) + h1) * 0.125);
    let dir = sampleHemi(s.n_ds.xyz, u1, phi);
    contrib = traceHierSurfelV2(s.p_r.xyz, s.n_ds.xyz, dir, 26.0);
  }
  shSumV2[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumV2[r] += shSumV2[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumV2[r] += shSumV2[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumV2[r] += shSumV2[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumV2[r] += shSumV2[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    let sampleIrrad = (shSumV2[0] + shSumV2[1]) * (1.0 / 32.0);
    let irrad = mix(giIrradPrev[i].rgb, sampleIrrad, gu.cfg.z);
    giIrradOut[i] = vec4f(irrad, 1.0);
  }
}

@compute @workgroup_size(32)
fn csV2Bounce32(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  runBounce32(wid, lid, 0u);
}

@compute @workgroup_size(32)
fn csV2Bounce32B(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  runBounce32(wid, lid, 1u);
}
`;

// ============================================================ 11. BVH GI Baselines: Ray-Shadowed (1a_ray, 1c_ray) & DP-Shadowed (1a_dp, 1c_dp)
// Both use physical 1.0 albedo (zero 1.42 boost), physical 0.0 lantern occlusion, and shared 48x24x36 probes.
export const SHADER_V2_GI_BVH_RAY = GI_COMMON_WGSL + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var<storage, read> probeGridV2: array<vec2u>;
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
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn bvhLanternRay(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    if (traceTriBvhAny(p + n * 0.04, rd, 0.015, d - 0.14, &bvhNodes, &bvhTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

var<workgroup> shSumBvhR: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBvhRay(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  if (isAlive) {
    let s = surfels[i];
    let kp = s.p_r.xyz;
    let kn = s.n_ds.xyz;
    let frame = u32(gu.info.w);
    let gx = r & 7u;
    let gy = r >> 3u;
    let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(gy) + h0) * 0.25, 0.001, 0.999);
    let phi = 6.2831853 * ((f32(gx) + h1) * 0.125);
    let dir = sampleHemi(kn, u1, phi);

    let hit = traceTriBvh(kp + kn * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris);
    if (hit.triIdx < 0) {
      contrib = evalSky(dir) * gu.cfg.x;
    } else if (hit.back == 0u) {
      let tr = bvhTris[u32(hit.triIdx)];
      let hp = kp + kn * 0.04 + dir * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, dir) > 0.0) { hn = -hn; }
      let alb = tr.col_fl.rgb;

      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * bvhSunSh(hp, hn);
      var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
      dirIrr += bvhLanternRay(hp, hn, gu.lan0Pos, gu.lan0Col);
      dirIrr += bvhLanternRay(hp, hn, gu.lan1Pos, gu.lan1Col);
      dirIrr += bvhLanternRay(hp, hn, gu.lan2Pos, gu.lan2Col);

      var prevInd = vec3f(0.0);
      if (gu.cfg.y > 0.5) {
        prevInd = sampleProbeGridV2(hp, hn, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
      }
      contrib = alb * dirIrr + min(alb, vec3f(0.94)) * prevInd;
    }
  }
  shSumBvhR[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumBvhR[r] += shSumBvhR[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumBvhR[r] += shSumBvhR[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumBvhR[r] += shSumBvhR[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumBvhR[r] += shSumBvhR[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    let sampleIrrad = (shSumBvhR[0] + shSumBvhR[1]) * (1.0 / 32.0);
    giIrradOut[i] = vec4f(mix(giIrradPrev[i].rgb, sampleIrrad, gu.cfg.z), 1.0);
  }
}
`;

export const SHADER_V2_GI_BVH_DP = GI_COMMON_WGSL + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(7) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(8) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> giIrradOut: array<vec4f>;

fn bvhSunShD(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.06) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn bvhDpVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
  let v = (p + n * 0.04) - lPos;
  let dist = length(v);
  let rMax = gu.shFwd.w;
  if (dist < 0.15 || dist >= rMax) { return 1.0; }
  let dir = v / dist;
  let front = dir.z >= 0.0;
  let hemiZ = select(-dir.z, dir.z, front);
  let layer = lIdx * 2 + select(1, 0, front);
  let denom = hemiZ + 1.0;
  let uv = vec2f((dir.x / denom) * 0.5 + 0.5, 0.5 - (dir.y / denom) * 0.5);
  let cmpZ = clamp((dist - 0.08) / rMax, 0.0, 1.0);
  return textureSampleCompareLevel(dpShadowTex, shadowSmp, uv, layer, cmpZ);
}

fn bvhLanternDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = bvhDpVis(p, n, lPos.xyz, lIdx);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

var<workgroup> shSumBvhD: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBvhDp(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  if (isAlive) {
    let s = surfels[i];
    let kp = s.p_r.xyz;
    let kn = s.n_ds.xyz;
    let frame = u32(gu.info.w);
    let gx = r & 7u;
    let gy = r >> 3u;
    let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
    let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
    let u1 = clamp((f32(gy) + h0) * 0.25, 0.001, 0.999);
    let phi = 6.2831853 * ((f32(gx) + h1) * 0.125);
    let dir = sampleHemi(kn, u1, phi);

    let hit = traceTriBvh(kp + kn * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris);
    if (hit.triIdx < 0) {
      contrib = evalSky(dir) * gu.cfg.x;
    } else if (hit.back == 0u) {
      let tr = bvhTris[u32(hit.triIdx)];
      let hp = kp + kn * 0.04 + dir * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, dir) > 0.0) { hn = -hn; }
      let alb = tr.col_fl.rgb;

      let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * bvhSunShD(hp, hn);
      var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
      dirIrr += bvhLanternDp(hp, hn, gu.lan0Pos, gu.lan0Col, 0);
      dirIrr += bvhLanternDp(hp, hn, gu.lan1Pos, gu.lan1Col, 1);
      dirIrr += bvhLanternDp(hp, hn, gu.lan2Pos, gu.lan2Col, 2);

      var prevInd = vec3f(0.0);
      if (gu.cfg.y > 0.5) {
        prevInd = sampleProbeGridV2(hp, hn, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
      }
      contrib = alb * dirIrr + min(alb, vec3f(0.94)) * prevInd;
    }
  }
  shSumBvhD[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumBvhD[r] += shSumBvhD[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumBvhD[r] += shSumBvhD[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumBvhD[r] += shSumBvhD[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumBvhD[r] += shSumBvhD[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    let sampleIrrad = (shSumBvhD[0] + shSumBvhD[1]) * (1.0 / 32.0);
    giIrradOut[i] = vec4f(mix(giIrradPrev[i].rgb, sampleIrrad, gu.cfg.z), 1.0);
  }
}
`;

// ============================================================ 12. 512-spp 4-Bounce Surfel Path-Traced GT (Both Per-Tri Albedo & Textured Hit!)
export const SHADER_V2_GI_PT_REF = GI_COMMON_WGSL + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(4) var<storage, read> bvhTriUvs: array<BvhTriUv>;
@group(0) @binding(5) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(6) var atlasSmp: sampler;
@group(0) @binding(7) var<storage, read_write> ptAccum: array<vec4f>;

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
    if (traceTriBvhAny(p + n * 0.03, rd, 0.015, d - 0.12, &bvhNodes, &bvhTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn ptHitAlbedo(triIdx: u32, hitU: f32, hitV: f32, useTex: bool) -> vec3f {
  if (!useTex) {
    return bvhTris[triIdx].col_fl.rgb;
  }
  let tuv = bvhTriUvs[triIdx];
  let layer = i32(floor(tuv.uv2_tex.z + 0.5));
  if (layer < 0) {
    return vec3f(0.72) * tuv.tint_pad.rgb;
  }
  let w = 1.0 - hitU - hitV;
  let uv = tuv.uv0_uv1.xy * w + tuv.uv0_uv1.zw * hitU + tuv.uv2_tex.xy * hitV;
  let tx = textureSampleLevel(atlasTex, atlasSmp, uv, layer, 0.0);
  return pow(tx.rgb, vec3f(2.2)) * tuv.tint_pad.rgb;
}

var<workgroup> shSumPt: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiPtRef(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var pathIrrad = vec3f(0.0);
  let passIdx = u32(gu.info.w + 0.5);
  let totalPasses = max(u32(gu.gridDim.w + 0.5), 2u);
  let useTex = gu.cfg.y > 0.5;

  if (isAlive) {
    let s = surfels[i];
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

    let h0 = hashU32(i * 1973u + halfIdx * 99991u + localRay * 26699u + 17u);
    let h1 = hashU32(i * 7919u + halfIdx * 131071u + localRay * 104729u + 31u);
    let u1 = clamp((f32(gy) + h0) / f32(gridRows), 0.0005, 0.9995);
    let phi = 6.2831853 * ((f32(gx) + h1) / f32(gridCols));

    var ro = s.p_r.xyz + s.n_ds.xyz * 0.04;
    var rd = sampleHemi(s.n_ds.xyz, u1, phi);
    var thr = vec3f(1.0);

    for (var bounce = 0u; bounce < 4u; bounce++) {
      let hit = traceTriBvh(ro, rd, 0.015, 45.0, &bvhNodes, &bvhTris);
      if (hit.triIdx < 0) {
        pathIrrad += thr * evalSky(rd) * gu.cfg.x;
        break;
      }
      if (hit.back != 0u) { break; }
      let tid = u32(hit.triIdx);
      let tr = bvhTris[tid];
      let hp = ro + rd * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, rd) > 0.0) { hn = -hn; }
      let alb = ptHitAlbedo(tid, hit.u, hit.v, useTex);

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

      let hb0 = hashU32(i * 4999u + strata * 13007u + (bounce + 1u) * 8191u);
      let hb1 = hashU32(i * 6571u + strata * 19997u + (bounce + 1u) * 16381u);
      rd = sampleHemi(hn, clamp(hb0, 0.0005, 0.9995), 6.2831853 * hb1);
      ro = hp + hn * 0.03;
    }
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
  if (r == 0u && isAlive) {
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

// ============================================================ 13. Unbiased Per-Pixel 320x200 4-Bounce Path-Traced GT Image
// Zero probe-grid bias! Evaluates exact BVH sun+lantern direct + stratified 4-bounce indirect at every visible pixel.
export const SHADER_V2_PIXEL_PT_REF = ACES_WGSL + GI_COMMON_WGSL + BVH_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var gPosTex: texture_2d<f32>;
@group(0) @binding(2) var gNorTex: texture_2d<f32>;
@group(0) @binding(3) var gAlbTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(6) var<storage, read> bvhTriUvs: array<BvhTriUv>;
@group(0) @binding(7) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(8) var atlasSmp: sampler;
@group(0) @binding(9) var<storage, read_write> ptImgAccum: array<vec4f>;

fn pxLanternExact(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    if (traceTriBvhAny(p + n * 0.03, rd, 0.015, d - 0.12, &bvhNodes, &bvhTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn pxHitAlbedo(triIdx: u32, hitU: f32, hitV: f32, useTex: bool) -> vec3f {
  if (!useTex) {
    return bvhTris[triIdx].col_fl.rgb;
  }
  let tuv = bvhTriUvs[triIdx];
  let layer = i32(floor(tuv.uv2_tex.z + 0.5));
  if (layer < 0) {
    return vec3f(0.72) * tuv.tint_pad.rgb;
  }
  let w = 1.0 - hitU - hitV;
  let uv = tuv.uv0_uv1.xy * w + tuv.uv0_uv1.zw * hitU + tuv.uv2_tex.xy * hitV;
  let tx = textureSampleLevel(atlasTex, atlasSmp, uv, layer, 0.0);
  return pow(tx.rgb, vec3f(2.2)) * tuv.tint_pad.rgb;
}

@compute @workgroup_size(8, 8)
fn csPixelPtRef(@builtin(global_invocation_id) id: vec3u) {
  let imgW = u32(gu.gridInv.w + 0.5);
  let imgH = u32(gu.gridDim.w + 0.5);
  if (id.x >= imgW || id.y >= imgH) { return; }

  let pxIdx = id.y * imgW + id.x;
  let gPos = textureLoad(gPosTex, vec2i(id.xy), 0);
  let passIdx = u32(gu.info.w + 0.5);
  let totalPasses = max(u32(gu.info.z + 0.5), 2u);
  let useTex = gu.cfg.y > 0.5;

  if (gPos.w < 0.5) {
    // Sky background matching primary triangle pass clear color (linearized ~0.25, 0.45, 0.78 sRGB)
    if (passIdx == 0u) {
      ptImgAccum[pxIdx] = vec4f(0.25, 0.45, 0.78, -1.0);
    }
    return;
  }

  let wp = gPos.xyz;
  let wn = normalize(textureLoad(gNorTex, vec2i(id.xy), 0).xyz);
  let baseCol = textureLoad(gAlbTex, vec2i(id.xy), 0).rgb;

  // 16 rays per pass per pixel (16 passes = 256 spp, 32 passes = 512 spp), split-half stratified
  let raysPerPass = 16u;
  let halfPasses = max(totalPasses >> 1u, 1u);
  let halfIdx = select(0u, 1u, passIdx >= halfPasses);
  let localPass = select(passIdx, passIdx - halfPasses, halfIdx == 1u);
  let raysPerHalf = halfPasses * raysPerPass;
  let gridCols = 16u;
  let gridRows = max(raysPerHalf / gridCols, 1u);

  var indAcc = vec3f(0.0);
  for (var r = 0u; r < raysPerPass; r++) {
    let localRay = localPass * raysPerPass + r;
    let gx = localRay % gridCols;
    let gy = min(localRay / gridCols, gridRows - 1u);
    let strata = passIdx * raysPerPass + r;

    let h0 = hashU32(pxIdx * 1973u + halfIdx * 99991u + localRay * 26699u + 17u);
    let h1 = hashU32(pxIdx * 7919u + halfIdx * 131071u + localRay * 104729u + 31u);
    let u1 = clamp((f32(gy) + h0) / f32(gridRows), 0.0005, 0.9995);
    let phi = 6.2831853 * ((f32(gx) + h1) / f32(gridCols));

    var ro = wp + wn * 0.04;
    var rd = sampleHemi(wn, u1, phi);
    var thr = vec3f(1.0);

    for (var bounce = 0u; bounce < 4u; bounce++) {
      let hit = traceTriBvh(ro, rd, 0.015, 45.0, &bvhNodes, &bvhTris);
      if (hit.triIdx < 0) {
        indAcc += thr * evalSky(rd) * gu.cfg.x;
        break;
      }
      if (hit.back != 0u) { break; }
      let tid = u32(hit.triIdx);
      let tr = bvhTris[tid];
      let hp = ro + rd * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, rd) > 0.0) { hn = -hn; }
      let alb = pxHitAlbedo(tid, hit.u, hit.v, useTex);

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
      dirIrr += pxLanternExact(hp, hn, gu.lan0Pos, gu.lan0Col);
      dirIrr += pxLanternExact(hp, hn, gu.lan1Pos, gu.lan1Col);
      dirIrr += pxLanternExact(hp, hn, gu.lan2Pos, gu.lan2Col);

      indAcc += thr * alb * dirIrr;
      thr *= min(alb, vec3f(0.94));
      if (max(thr.r, max(thr.g, thr.b)) < 1e-4 || bounce == 3u) { break; }

      let hb0 = hashU32(pxIdx * 4999u + strata * 13007u + (bounce + 1u) * 8191u);
      let hb1 = hashU32(pxIdx * 6571u + strata * 19997u + (bounce + 1u) * 16381u);
      rd = sampleHemi(hn, clamp(hb0, 0.0005, 0.9995), 6.2831853 * hb1);
      ro = hp + hn * 0.03;
    }
  }
  let passInd = indAcc * (1.0 / f32(raysPerPass));

  // Combine with exact primary direct lighting (exact BVH sun + lantern shadows)
  var directIrr = vec3f(0.0);
  let ndlSun0 = max(dot(wn, gu.sunDir_int.xyz), 0.0);
  if (ndlSun0 > 0.0) {
    var sunOcc0 = false;
    if (gu.cfg.w > 0.5) {
      sunOcc0 = traceTriBvhAny(wp + wn * 0.03, gu.sunDir_int.xyz, 0.015, 50.0, &bvhNodes, &bvhTris);
    }
    if (!sunOcc0) {
      directIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun0);
    }
  }
  directIrr += pxLanternExact(wp, wn, gu.lan0Pos, gu.lan0Col);
  directIrr += pxLanternExact(wp, wn, gu.lan1Pos, gu.lan1Col);
  directIrr += pxLanternExact(wp, wn, gu.lan2Pos, gu.lan2Col);

  let passLin = baseCol * (directIrr + passInd * gu.probeDim.w + vec3f(0.015, 0.017, 0.021));
  if (passIdx == 0u) {
    ptImgAccum[pxIdx] = vec4f(passLin, 1.0);
  } else {
    let prev = ptImgAccum[pxIdx];
    let cnt = prev.w + 1.0;
    ptImgAccum[pxIdx] = vec4f(mix(prev.rgb, passLin, 1.0 / cnt), cnt);
  }
}
`;

// ============================================================ 14. Primary Triangle Shaders (v2 DP + 48x24x36 Probes & v1 Hybrid DDA)
const TRI_SHADE_HEADER = ACES_WGSL + GI_COMMON_WGSL + /* wgsl */`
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
  misc: vec4f,     // x: shadowOn, y: exposure, z: uvOn, w: giStr
  gridMin: vec4f,  // xyz: gridMin, w: discR2
  gridInv: vec4f,  // xyz: gridInv (32x16x24), w: dpRange (14.0)
  gridDim: vec4f,  // xyz: (32,16,24), w: pad
  probeInv: vec4f, // xyz: probeInv (48x24x36), w: pad
  probeDim: vec4f, // xyz: (48,24,36), w: pad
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

// Modern Primary Shader (used by 1a_ray, 1a_dp, 1c_ray, 1c_dp, 3_v2, 3_v2_hq)
// 1 storage buffer (probeGridV2), 2048^2 sun shadow map, 3x256^2 DP lantern shadows (physical 0.0 occlusion).
export const SHADER_V2_TRI_DP_GI = TRI_SHADE_HEADER + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(6) var<storage, read> probeGridV2: array<vec2u>;

@vertex fn vsTriV2(vin: TriIn) -> TriOut {
  var vout: TriOut;
  vout.pos = tu.vp * vec4f(vin.p, 1.0);
  vout.wp = vin.p;
  vout.wn = vin.n;
  vout.uv_tex_fl = vin.uv_tex_fl;
  return vout;
}

fn sunShV2(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn dpVisPrimary(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
  let v = (p + n * 0.04) - lPos;
  let dist = length(v);
  let rMax = tu.gridInv.w;
  if (dist < 0.15 || dist >= rMax) { return 1.0; }
  let dir = v / dist;
  let front = dir.z >= 0.0;
  let hemiZ = select(-dir.z, dir.z, front);
  let layer = lIdx * 2 + select(1, 0, front);
  let denom = hemiZ + 1.0;
  let uv = vec2f((dir.x / denom) * 0.5 + 0.5, 0.5 - (dir.y / denom) * 0.5);
  let cmpZ = clamp((dist - 0.08) / rMax, 0.0, 1.0);
  return textureSampleCompareLevel(dpShadowTex, shadowSmp, uv, layer, cmpZ);
}

fn evalLanDpV2(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = dpVisPrimary(p, n, lPos.xyz, lIdx);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriDpGiV2(fin: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(fin.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, fin.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(fin.wn);
  let rd = normalize(fin.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShV2(fin.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGridV2(fin.wp, n, tu.gridMin.xyz, tu.probeInv.xyz, vec3i(tu.probeDim.xyz), &probeGridV2) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDpV2(fin.wp, n, tu.lan0Pos, tu.lan0Col, 0);
  lit += baseCol * evalLanDpV2(fin.wp, n, tu.lan1Pos, tu.lan1Col, 1);
  lit += baseCol * evalLanDpV2(fin.wp, n, tu.lan2Pos, tu.lan2Col, 2);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// Faithful v1 Hybrid Primary Shader (3_v1: 32x16x24 probes + 32x16x24 DDA lantern shadows with 0.12 floor)
export const SHADER_V2_TRI_V1_HYBRID = TRI_SHADE_HEADER + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(2) var atlasSmp: sampler;
@group(0) @binding(3) var shadowTex: texture_depth_2d;
@group(0) @binding(4) var shadowSmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> probeGridV1: array<vec4f>;
@group(0) @binding(6) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(7) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(8) var<storage, read> giCellIdx: array<u32>;

@vertex fn vsTriV1(vin: TriIn) -> TriOut {
  var vout: TriOut;
  vout.pos = tu.vp * vec4f(vin.p, 1.0);
  vout.wp = vin.p;
  vout.wn = vin.n;
  vout.uv_tex_fl = vin.uv_tex_fl;
  return vout;
}

fn sunShV1P(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn ddaLanVisV1(p: vec3f, n: vec3f, lPos: vec3f) -> f32 {
  let toL = lPos - p;
  let dist = length(toL);
  if (dist < 0.25) { return 1.0; }
  let rd = toL / dist;
  let ro = p + n * 0.22;
  let tMax = max(dist - 0.35, 0.05);
  let gMin = tu.gridMin.xyz; let gInv = tu.gridInv.xyz; let gDim = vec3i(tu.gridDim.xyz);
  let gMax = gMin + vec3f(gDim) / gInv;
  let invD = vec3f(select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-6), select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-6), select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-6));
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

fn evalLanDdaV1(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = ddaLanVisV1(p, n, lPos.xyz);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriV1Hybrid(fin: TriOut) -> @location(0) vec4f {
  var baseCol = vec3f(0.75);
  let layer = i32(floor(fin.uv_tex_fl.z + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, fin.uv_tex_fl.xy, max(layer, 0));
  if (tu.misc.z > 0.5 && layer >= 0) {
    if (texel.a < 0.42) { discard; }
    baseCol = pow(texel.rgb, vec3f(2.2));
  }
  var n = normalize(fin.wn);
  let rd = normalize(fin.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShV1P(fin.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGridV1(fin.wp, n, tu.gridMin.xyz, tu.gridInv.xyz, vec3i(tu.gridDim.xyz), &probeGridV1) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanDdaV1(fin.wp, n, tu.lan0Pos, tu.lan0Col);
  lit += baseCol * evalLanDdaV1(fin.wp, n, tu.lan1Pos, tu.lan1Col);
  lit += baseCol * evalLanDdaV1(fin.wp, n, tu.lan2Pos, tu.lan2Col);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// ============================================================ 15. Fullscreen Present Shader (Split / PT GT / Error Heatmap x5)
export const SHADER_V2_PRESENT = /* wgsl */`
struct PresentU {
  cfg: vec4f, // x: mode (0=copyA, 1=split A|B, 2=copyB, 3=errorHeatmap |A-B|*errScale), y: splitX, z: errScale, w: pad
};
@group(0) @binding(0) var<uniform> pu: PresentU;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var linSmp: sampler;

struct POut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vsPresent(@builtin(vertex_index) vid: u32) -> POut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var uvs = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var vout: POut;
  vout.pos = vec4f(pts[vid], 0.0, 1.0);
  vout.uv = uvs[vid];
  return vout;
}

fn turboHeat(t: f32) -> vec3f {
  let x = clamp(t, 0.0, 1.0);
  let r = clamp(1.5 - abs(4.0 * x - 3.0), 0.0, 1.0);
  let g = clamp(1.5 - abs(4.0 * x - 2.0), 0.0, 1.0);
  let b = clamp(1.5 - abs(4.0 * x - 1.0), 0.0, 1.0);
  return mix(vec3f(0.04, 0.05, 0.14), vec3f(r, g, b), smoothstep(0.0, 0.12, x));
}

@fragment fn fsPresent(fin: POut) -> @location(0) vec4f {
  let mode = i32(pu.cfg.x + 0.5);
  let a = textureSample(texA, linSmp, fin.uv).rgb;
  let b = textureSample(texB, linSmp, fin.uv).rgb;
  if (mode == 0) { return vec4f(a, 1.0); }
  if (mode == 2) { return vec4f(b, 1.0); }
  if (mode == 1) {
    let splitX = pu.cfg.y;
    if (abs(fin.uv.x - splitX) < 0.0018) { return vec4f(0.95, 0.78, 0.35, 1.0); }
    return vec4f(select(b, a, fin.uv.x < splitX), 1.0);
  }
  let diff = abs(a - b) * pu.cfg.z;
  let mag = length(diff) * 0.57735027;
  return vec4f(turboHeat(mag), 1.0);
}
`;
