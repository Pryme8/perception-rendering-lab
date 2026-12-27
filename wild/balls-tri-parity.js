// Full Apples-to-Apples Traditional Triangle + 2-Level BLAS/TLAS BVH + LOD + Morphing Baseline for wild/balls.html.
// Honors all 6 anti-strawman rules from .comms/to-neon.md (Audit 38):
//   1. Fair traditional raster: GPU frustum culling + 3-tier distance LOD (320 / 80 / 20 tris) + indirect draw
//      + real per-frame GPU vertex morphing for the ~15% continuously morphing bodies.
//   2. Fair 2-level RT stack: static 8-bin SAH BLAS per base convex polytope, per-frame GPU vertex morph + BLAS
//      AABB refit for morphing bodies, analytic ray-sphere intersection for the ~78% spheres (no sphere handicap),
//      and a per-frame GPU Morton LBVH TLAS (30-bit radix sort + Karras tree + spec-compliant frontier AABB refit)
//      with its exact rebuild GPU time counted explicitly.
//   3. Identical full lighting stack: direct raster + 2048^2 PCSS soft shadow map, 1,024 glowing shadowed emitters
//      (two-tier light grid + 2-level BVH shadow rays), bounced color bleed, and 1-2 bounce mirror reflections
//      traced through the 2-level BVH.
//   4. Same 64-ray ground-truth slow reference and rms01 accuracy scoring on BOTH Support Maps and Traditional
//      Triangles+BVH+LOD at 16,384 bodies (1280x800, stride 4) on the exact same frozen frame.
//   5. Physics is paid by both sides; timings report lighting BOTH without physics AND with physics.
//   6. Explicitly notes that WebGPU has no hardware ray tracing (results are for software ray tracing; native
//      RTX/DXR/Vulkan RT hardware traces BVH rays much faster) and reports where triangles win (small N direct).

import { icosphere } from './mesh.js';

// ============================================================ Packed Octahedral Normal Helpers (CPU + WGSL)
export function octEncSigned(nx, ny, nz) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let x = nx / s, y = ny / s;
  if (nz < 0) {
    const ox = x, oy = y;
    x = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    y = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
  }
  return [Math.max(-1, Math.min(1, x)), Math.max(-1, Math.min(1, y))];
}

export function packSnorm2x16(x, y) {
  const ix = Math.max(-32767, Math.min(32767, Math.round(x * 32767))) & 0xffff;
  const iy = Math.max(-32767, Math.min(32767, Math.round(y * 32767))) & 0xffff;
  return ((iy << 16) | ix) >>> 0;
}

export function decOctNormCpu(packed) {
  let sx = packed & 0xffff; if (sx >= 32768) sx -= 65536;
  let sy = (packed >>> 16) & 0xffff; if (sy >= 32768) sy -= 65536;
  const ex = Math.max(-1, sx / 32767), ey = Math.max(-1, sy / 32767);
  let vx = ex, vy = ey, vz = 1 - Math.abs(ex) - Math.abs(ey);
  if (vz < 0) {
    const ox = vx, oy = vy;
    vx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    vy = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
  }
  const l = Math.hypot(vx, vy, vz) || 1;
  return [vx / l, vy / l, vz / l];
}

// ============================================================ 8-Bin SAH BVH2 Builder for Static & Morph BLASes
export function buildSahBvhCpu(posArr, norArr, idxArr, leafMax = 4) {
  const nT = (idxArr.length / 3) | 0;
  const tMinX = new Float32Array(nT), tMinY = new Float32Array(nT), tMinZ = new Float32Array(nT);
  const tMaxX = new Float32Array(nT), tMaxY = new Float32Array(nT), tMaxZ = new Float32Array(nT);
  const cenX = new Float32Array(nT), cenY = new Float32Array(nT), cenZ = new Float32Array(nT);
  const triOrder = new Int32Array(nT);

  for (let i = 0; i < nT; i++) {
    triOrder[i] = i;
    const i0 = idxArr[i * 3] * 3, i1 = idxArr[i * 3 + 1] * 3, i2 = idxArr[i * 3 + 2] * 3;
    const ax = posArr[i0], ay = posArr[i0 + 1], az = posArr[i0 + 2];
    const bx = posArr[i1], by = posArr[i1 + 1], bz = posArr[i1 + 2];
    const cx = posArr[i2], cy = posArr[i2 + 1], cz = posArr[i2 + 2];
    const x0 = Math.min(ax, bx, cx), y0 = Math.min(ay, by, cy), z0 = Math.min(az, bz, cz);
    const x1 = Math.max(ax, bx, cx), y1 = Math.max(ay, by, cy), z1 = Math.max(az, bz, cz);
    tMinX[i] = x0; tMinY[i] = y0; tMinZ[i] = z0;
    tMaxX[i] = x1; tMaxY[i] = y1; tMaxZ[i] = z1;
    cenX[i] = 0.5 * (x0 + x1); cenY[i] = 0.5 * (y0 + y1); cenZ[i] = 0.5 * (z0 + z1);
  }

  const maxNodes = Math.max(2, nT * 2);
  const nodeF32 = new Float32Array(maxNodes * 8);
  const nodeU32 = new Uint32Array(nodeF32.buffer);
  let nodeCount = 1;

  const BINS = 8;
  const bCnt = new Int32Array(BINS);
  const bMinX = new Float32Array(BINS), bMinY = new Float32Array(BINS), bMinZ = new Float32Array(BINS);
  const bMaxX = new Float32Array(BINS), bMaxY = new Float32Array(BINS), bMaxZ = new Float32Array(BINS);
  const lArea = new Float32Array(BINS - 1), lCnt = new Int32Array(BINS - 1);

  const stkNode = new Int32Array(128), stkFirst = new Int32Array(128);
  const stkCount = new Int32Array(128), stkDepth = new Int32Array(128);
  stkNode[0] = 0; stkFirst[0] = 0; stkCount[0] = nT; stkDepth[0] = 0;
  let sp = 1, maxDepth = 0;

  while (sp > 0) {
    sp--;
    const nid = stkNode[sp], first = stkFirst[sp], cnt = stkCount[sp], depth = stkDepth[sp];
    if (depth > maxDepth) maxDepth = depth;
    let x0 = 1e30, y0 = 1e30, z0 = 1e30, x1 = -1e30, y1 = -1e30, z1 = -1e30;
    let cx0 = 1e30, cy0 = 1e30, cz0 = 1e30, cx1 = -1e30, cy1 = -1e30, cz1 = -1e30;
    const end = first + cnt;
    for (let k = first; k < end; k++) {
      const ti = triOrder[k];
      if (tMinX[ti] < x0) x0 = tMinX[ti]; if (tMinY[ti] < y0) y0 = tMinY[ti]; if (tMinZ[ti] < z0) z0 = tMinZ[ti];
      if (tMaxX[ti] > x1) x1 = tMaxX[ti]; if (tMaxY[ti] > y1) y1 = tMaxY[ti]; if (tMaxZ[ti] > z1) z1 = tMaxZ[ti];
      const cx = cenX[ti], cy = cenY[ti], cz = cenZ[ti];
      if (cx < cx0) cx0 = cx; if (cy < cy0) cy0 = cy; if (cz < cz0) cz0 = cz;
      if (cx > cx1) cx1 = cx; if (cy > cy1) cy1 = cy; if (cz > cz1) cz1 = cz;
    }
    const no = nid * 8;
    nodeF32[no] = x0; nodeF32[no + 1] = y0; nodeF32[no + 2] = z0;
    nodeF32[no + 4] = x1; nodeF32[no + 5] = y1; nodeF32[no + 6] = z1;

    if (cnt <= leafMax || depth >= 14) {
      nodeU32[no + 3] = first;
      nodeU32[no + 7] = cnt;
      continue;
    }

    const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0;
    const parentArea = ex * ey + ey * ez + ez * ex;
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
        const ti = triOrder[k];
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
            bestCost = cost; bestAxis = axis; bestPos = cLo + (b + 1) * (span / BINS);
          }
        }
      }
    }

    if (bestAxis < 0) {
      const dx = cx1 - cx0, dy = cy1 - cy0, dz = cz1 - cz0;
      bestAxis = dx >= dy && dx >= dz ? 0 : (dy >= dz ? 1 : 2);
      bestPos = bestAxis === 0 ? 0.5 * (cx0 + cx1) : (bestAxis === 1 ? 0.5 * (cy0 + cy1) : 0.5 * (cz0 + cz1));
    }

    const cenArr = bestAxis === 0 ? cenX : (bestAxis === 1 ? cenY : cenZ);
    let i = first, j = end - 1;
    while (i <= j) {
      if (cenArr[triOrder[i]] < bestPos) i++;
      else { const tmp = triOrder[i]; triOrder[i] = triOrder[j]; triOrder[j] = tmp; j--; }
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

  // Pack 48-byte triangles: (v0.xyz, n0Oct), (e1.xyz, n1Oct), (e2.xyz, n2Oct)
  const triDataF32 = new Float32Array(nT * 12);
  const triDataU32 = new Uint32Array(triDataF32.buffer);
  const reorderedIdx = new Uint32Array(nT * 3);
  for (let k = 0; k < nT; k++) {
    const ti = triOrder[k];
    const ia = idxArr[ti * 3], ib = idxArr[ti * 3 + 1], ic = idxArr[ti * 3 + 2];
    reorderedIdx[k * 3] = ia; reorderedIdx[k * 3 + 1] = ib; reorderedIdx[k * 3 + 2] = ic;
    const p0 = ia * 3, p1 = ib * 3, p2 = ic * 3, o = k * 12;
    const ax = posArr[p0], ay = posArr[p0 + 1], az = posArr[p0 + 2];
    triDataF32[o]     = ax; triDataF32[o + 1] = ay; triDataF32[o + 2] = az;
    const [e0x, e0y] = octEncSigned(norArr[p0], norArr[p0 + 1], norArr[p0 + 2]);
    triDataU32[o + 3] = packSnorm2x16(e0x, e0y);
    triDataF32[o + 4] = posArr[p1] - ax; triDataF32[o + 5] = posArr[p1 + 1] - ay; triDataF32[o + 6] = posArr[p1 + 2] - az;
    const [e1x, e1y] = octEncSigned(norArr[p1], norArr[p1 + 1], norArr[p1 + 2]);
    triDataU32[o + 7] = packSnorm2x16(e1x, e1y);
    triDataF32[o + 8] = posArr[p2] - ax; triDataF32[o + 9] = posArr[p2 + 1] - ay; triDataF32[o + 10] = posArr[p2 + 2] - az;
    const [e2x, e2y] = octEncSigned(norArr[p2], norArr[p2 + 1], norArr[p2 + 2]);
    triDataU32[o + 11] = packSnorm2x16(e2x, e2y);
  }

  return {
    nodeData: nodeF32.slice(0, nodeCount * 8),
    triData: triDataF32,
    reorderedIdx,
    nodeCount,
    triCount: nT,
    maxDepth,
    bmin: [nodeF32[0], nodeF32[1], nodeF32[2]],
    bmax: [nodeF32[4], nodeF32[5], nodeF32[6]],
  };
}

// ============================================================ Build 3-Tier LOD Meshes + 6 Static BLASes + Morph Template BLAS
export function buildLodMeshesAndBlas(shapeNames, sampleMapFn) {
  const nShapes = shapeNames.length;
  const levels = [2, 1, 0]; // LOD0: 162v/320f, LOD1: 42v/80f, LOD2: 12v/20f
  const lods = [];
  let totalBaseVerts = 0;

  for (let li = 0; li < levels.length; li++) {
    const ico = icosphere(levels[li]);
    const nV = ico.V.length, nF = ico.F.length;
    const idx = new Uint32Array(nF * 3);
    const vAdj = new Uint32Array(nV * 12).fill(0xffffffff), vCnt = new Uint8Array(nV);
    for (let fi = 0; fi < nF; fi++) {
      let [a, b, c] = ico.F[fi];
      const va = ico.V[a], vb = ico.V[b], vc = ico.V[c];
      const ux = vb[0] - va[0], uy = vb[1] - va[1], uz = vb[2] - va[2];
      const vx = vc[0] - va[0], vy = vc[1] - va[1], vz = vc[2] - va[2];
      const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
      if (cx * va[0] + cy * va[1] + cz * va[2] < 0) [b, c] = [c, b];
      idx[fi * 3] = a; idx[fi * 3 + 1] = b; idx[fi * 3 + 2] = c;
      for (const [v0, v1, v2] of [[a, b, c], [b, c, a], [c, a, b]]) {
        const k = vCnt[v0];
        if (k < 6) { vAdj[v0 * 12 + k * 2] = v1; vAdj[v0 * 12 + k * 2 + 1] = v2; vCnt[v0] = k + 1; }
      }
    }
    const perShapePos = [], perShapeNor = [];
    for (let s = 0; s < nShapes; s++) {
      const pos = new Float32Array(nV * 3), nor = new Float32Array(nV * 3);
      for (let vi = 0; vi < nV; vi++) {
        const d = ico.V[vi], p = sampleMapFn(s, d[0], d[1], d[2]);
        pos[vi * 3] = p[0]; pos[vi * 3 + 1] = p[1]; pos[vi * 3 + 2] = p[2];
      }
      for (let vi = 0; vi < nV; vi++) {
        const p0x = pos[vi * 3], p0y = pos[vi * 3 + 1], p0z = pos[vi * 3 + 2];
        let nx = 0, ny = 0, nz = 0;
        for (let k = 0; k < 6; k++) {
          const a = vAdj[vi * 12 + k * 2]; if (a === 0xffffffff) break;
          const b = vAdj[vi * 12 + k * 2 + 1];
          const ax = pos[a * 3] - p0x, ay = pos[a * 3 + 1] - p0y, az = pos[a * 3 + 2] - p0z;
          const bx = pos[b * 3] - p0x, by = pos[b * 3 + 1] - p0y, bz = pos[b * 3 + 2] - p0z;
          nx += ay * bz - az * by; ny += az * bx - ax * bz; nz += ax * by - ay * bx;
        }
        const nl = Math.hypot(nx, ny, nz);
        if (nl > 1e-9) { nor[vi * 3] = nx / nl; nor[vi * 3 + 1] = ny / nl; nor[vi * 3 + 2] = nz / nl; }
        else { nor[vi * 3] = ico.V[vi][0]; nor[vi * 3 + 1] = ico.V[vi][1]; nor[vi * 3 + 2] = ico.V[vi][2]; }
      }
      perShapePos.push(pos); perShapeNor.push(nor);
    }
    lods.push({ level: levels[li], nV, nF, idx, baseVertOffset: totalBaseVerts, perShapePos, perShapeNor, icoV: ico.V });
    totalBaseVerts += nShapes * nV;
  }

  // Pack all 3 LODs' base (pos, nor) into one interleaved array (32 bytes / vert: vec4f pos, vec4f nor)
  const allBaseVerts = new Float32Array(totalBaseVerts * 8);
  for (const lod of lods) {
    for (let s = 0; s < nShapes; s++) {
      const off = lod.baseVertOffset + s * lod.nV;
      const pos = lod.perShapePos[s], nor = lod.perShapeNor[s];
      for (let vi = 0; vi < lod.nV; vi++) {
        const o = (off + vi) * 8;
        allBaseVerts[o]     = pos[vi * 3];     allBaseVerts[o + 1] = pos[vi * 3 + 1]; allBaseVerts[o + 2] = pos[vi * 3 + 2]; allBaseVerts[o + 3] = 0;
        allBaseVerts[o + 4] = nor[vi * 3];     allBaseVerts[o + 5] = nor[vi * 3 + 1]; allBaseVerts[o + 6] = nor[vi * 3 + 2]; allBaseVerts[o + 7] = 0;
      }
    }
  }

  // Build static 8-bin SAH BLAS for each shape using LOD0 (320 tris, 162 verts)
  const staticBlases = [];
  let totalStaticNodes = 0, totalStaticTris = 0;
  for (let s = 0; s < nShapes; s++) {
    const blas = buildSahBvhCpu(lods[0].perShapePos[s], lods[0].perShapeNor[s], lods[0].idx, 4);
    staticBlases.push({ ...blas, nodeOff: totalStaticNodes, triOff: totalStaticTris });
    totalStaticNodes += blas.nodeCount;
    totalStaticTris += blas.triCount;
  }

  // Concatenate static BLAS nodes & triangles with global offsets
  const staticNodesF32 = new Float32Array(totalStaticNodes * 8);
  const staticNodesU32 = new Uint32Array(staticNodesF32.buffer);
  const staticTrisF32 = new Float32Array(totalStaticTris * 12);
  const staticShapeMeta = new Float32Array(nShapes * 8); // per shape: [bmin.xyz, rootNodeF32Bitcast, bmax.xyz, 0]
  const staticShapeMetaU32 = new Uint32Array(staticShapeMeta.buffer);

  for (let s = 0; s < nShapes; s++) {
    const b = staticBlases[s];
    const srcF = b.nodeData, srcU = new Uint32Array(srcF.buffer);
    for (let ni = 0; ni < b.nodeCount; ni++) {
      const so = ni * 8, doff = (b.nodeOff + ni) * 8;
      staticNodesF32[doff]     = srcF[so];     staticNodesF32[doff + 1] = srcF[so + 1]; staticNodesF32[doff + 2] = srcF[so + 2];
      staticNodesF32[doff + 4] = srcF[so + 4]; staticNodesF32[doff + 5] = srcF[so + 5]; staticNodesF32[doff + 6] = srcF[so + 6];
      const cnt = srcU[so + 7];
      staticNodesU32[doff + 3] = cnt > 0 ? (srcU[so + 3] + b.triOff) : (srcU[so + 3] + b.nodeOff);
      staticNodesU32[doff + 7] = cnt;
    }
    staticTrisF32.set(b.triData, b.triOff * 12);
    const mo = s * 8;
    staticShapeMeta[mo]     = b.bmin[0]; staticShapeMeta[mo + 1] = b.bmin[1]; staticShapeMeta[mo + 2] = b.bmin[2];
    staticShapeMetaU32[mo + 3] = b.nodeOff;
    staticShapeMeta[mo + 4] = b.bmax[0]; staticShapeMeta[mo + 5] = b.bmax[1]; staticShapeMeta[mo + 6] = b.bmax[2];
    staticShapeMetaU32[mo + 7] = b.nodeCount;
  }

  // Build shared Morph Template BLAS on unit icosphere(1) (42 verts, 80 tris, LEAF_MAX = 4).
  // Every morphing body shares this exact tree topology; only its 42 morphed vertices and ~45 node AABBs refit per frame!
  const unitPos1 = new Float32Array(lods[1].nV * 3);
  for (let vi = 0; vi < lods[1].nV; vi++) {
    unitPos1[vi * 3] = lods[1].icoV[vi][0]; unitPos1[vi * 3 + 1] = lods[1].icoV[vi][1]; unitPos1[vi * 3 + 2] = lods[1].icoV[vi][2];
  }
  const morphTpl = buildSahBvhCpu(unitPos1, unitPos1, lods[1].idx, 4);
  const morphTplNodesU32 = new Uint32Array(morphTpl.nodeCount * 2);
  const mSrcU = new Uint32Array(morphTpl.nodeData.buffer);
  for (let ni = 0; ni < morphTpl.nodeCount; ni++) {
    morphTplNodesU32[ni * 2] = mSrcU[ni * 8 + 3];
    morphTplNodesU32[ni * 2 + 1] = mSrcU[ni * 8 + 7];
  }
  // Pack 80 reordered morph triangle vertex indices into 80 * vec4u (1,280 bytes uniform buffer!)
  const morphTriUniformU32 = new Uint32Array(lods[1].nF * 4);
  for (let ti = 0; ti < lods[1].nF; ti++) {
    morphTriUniformU32[ti * 4]     = morphTpl.reorderedIdx[ti * 3];
    morphTriUniformU32[ti * 4 + 1] = morphTpl.reorderedIdx[ti * 3 + 1];
    morphTriUniformU32[ti * 4 + 2] = morphTpl.reorderedIdx[ti * 3 + 2];
    morphTriUniformU32[ti * 4 + 3] = 0;
  }

  return {
    lods,
    allBaseVerts,
    totalBaseVerts,
    staticNodesF32,
    staticTrisF32,
    staticShapeMeta,
    totalStaticNodes,
    totalStaticTris,
    morphVertCount: lods[1].nV,     // 42
    morphTriCount: lods[1].nF,      // 80
    morphNodeCount: morphTpl.nodeCount,
    morphTplNodesU32,
    morphTriUniformU32,
    morphMaxDepth: morphTpl.maxDepth,
  };
}

// ============================================================ Pure-CPU Mirror of Morton + Radix Sort + Karras LBVH (for Unit Tests)
export function morton30Cpu(nx, ny, nz) {
  const expand = v => {
    let x = Math.max(0, Math.min(1023, Math.floor(v * 1024))) >>> 0;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8))  & 0x0300f00f;
    x = (x | (x << 4))  & 0x030c30c3;
    x = (x | (x << 2))  & 0x09249249;
    return x >>> 0;
  };
  return ((expand(nx) << 2) | (expand(ny) << 1) | expand(nz)) >>> 0;
}

export function buildKarrasLbvhCpu(mortonKeys, bodyIdx, leafBmins, leafBmaxs) {
  const n = mortonKeys.length;
  if (n === 0) return { nodes: [], parent: new Uint32Array(0), nodeCount: 0 };
  if (n === 1) {
    return {
      nodes: [{ bmin: leafBmins[0], bmax: leafBmaxs[0], leftOrBody: bodyIdx[0], rightOrFlag: 0x80000000 >>> 0 }],
      parent: new Uint32Array([0xffffffff]),
      nodeCount: 1,
    };
  }
  const clz = x => Math.clz32(x >>> 0);
  const delta = (i, j) => {
    if (j < 0 || j >= n) return -1;
    const ki = mortonKeys[i] >>> 0, kj = mortonKeys[j] >>> 0;
    if (ki === kj) return 32 + clz((i ^ j) >>> 0);
    return clz((ki ^ kj) >>> 0);
  };
  const nodeCount = 2 * n - 1;
  const nodes = new Array(nodeCount);
  const parent = new Uint32Array(nodeCount).fill(0xffffffff);
  for (let i = 0; i < n; i++) {
    nodes[n - 1 + i] = {
      bmin: leafBmins[i].slice(), bmax: leafBmaxs[i].slice(),
      leftOrBody: bodyIdx[i] >>> 0, rightOrFlag: 0x80000000 >>> 0,
    };
  }
  for (let i = 0; i < n - 1; i++) {
    const dL = delta(i, i - 1), dR = delta(i, i + 1);
    const d = dR >= dL ? 1 : -1;
    const deltaMin = delta(i, i - d);
    let lMax = 2;
    while (delta(i, i + lMax * d) > deltaMin) lMax <<= 1;
    let l = 0;
    for (let t = lMax >> 1; t >= 1; t >>= 1) {
      if (delta(i, i + (l + t) * d) > deltaMin) l += t;
    }
    const j = i + l * d;
    const deltaNode = delta(i, j);
    let s = 0, step = l;
    while (true) {
      step = (step + 1) >> 1;
      if (delta(i, i + (s + step) * d) > deltaNode) s += step;
      if (step <= 1) break;
    }
    const gamma = i + s * d + Math.min(d, 0);
    const lo = Math.min(i, j), hi = Math.max(i, j);
    const left = (gamma === lo) ? (n - 1 + gamma) : gamma;
    const right = (gamma + 1 === hi) ? (n - 1 + gamma + 1) : (gamma + 1);
    nodes[i] = { bmin: [1e30, 1e30, 1e30], bmax: [-1e30, -1e30, -1e30], leftOrBody: left >>> 0, rightOrFlag: right >>> 0 };
    parent[left] = i >>> 0;
    parent[right] = i >>> 0;
  }
  // Frontier bottom-up AABB refit (mirrors GPU csLbvhFrontierStep)
  const childDone = new Uint32Array(n - 1);
  let frontier = [];
  for (let i = 0; i < n; i++) {
    const p = parent[n - 1 + i];
    if (++childDone[p] === 2) frontier.push(p);
  }
  while (frontier.length > 0) {
    const next = [];
    for (const nd of frontier) {
      const L = nodes[nodes[nd].leftOrBody], R = nodes[nodes[nd].rightOrFlag];
      nodes[nd].bmin = [Math.min(L.bmin[0], R.bmin[0]), Math.min(L.bmin[1], R.bmin[1]), Math.min(L.bmin[2], R.bmin[2])];
      nodes[nd].bmax = [Math.max(L.bmax[0], R.bmax[0]), Math.max(L.bmax[1], R.bmax[1]), Math.max(L.bmax[2], R.bmax[2])];
      const p = parent[nd];
      if (p !== 0xffffffff && ++childDone[p] === 2) next.push(p);
    }
    frontier = next;
  }
  return { nodes, parent, nodeCount };
}

// ============================================================ WGSL Shaders (All <= 10 storage buffers per stage!)
const WGSL_COMMON_STRUCTS = /* wgsl */`
struct BallsU {
  pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f,
  view: vec4f, sun: vec4f,
  shU: vec4f, shV: vec4f, shInfo: vec4f, shZ: vec4f,
  grid: vec4f, feat: vec4f, scale: vec4f, gridY: vec4f,
  coarseOcc: array<vec4u, 32>,
};
struct Part { m0: vec4f, m1: vec4f, m2: vec4f, a: vec4f, w: vec4f, col: vec4f };
struct Mat  { emit_mir: vec4f, alb_r: vec4f };
struct Emit { pos_r: vec4f, col_id: vec4f };
struct CoarseLight { pos_r: vec4f, flux_box: vec4f };
struct CoarseLightsU { hdr: vec4u, items: array<CoarseLight, 512> };
struct BaseVert { pos: vec4f, nor: vec4f };
struct PackedVert { px: f32, py: f32, pz: f32, norOct: u32 };
struct BvhNode { bmin: vec3f, leftOrFirst: u32, bmax: vec3f, count: u32 };
struct BlasTri { v0: vec3f, n0Oct: u32, e1: vec3f, n1Oct: u32, e2: vec3f, n2Oct: u32 };
struct TlasNode { bmin: vec3f, leftOrBody: u32, bmax: vec3f, rightOrFlag: u32 };
struct MorphTriU { tris: array<vec4u, 80> };
struct TriParityU {
  shU: vec4f,          // xyz: light U axis, w: invUSpan
  shV: vec4f,          // xyz: light V axis, w: invVSpan
  shL: vec4f,          // xyz: light dir L,  w: invZSpan
  shBox: vec4f,        // x: uMin, y: vMin, z: zMax, w: zSpan
  shCfg: vec4f,        // x: shRes (2048), y: texelWorld, z: softAmp, w: shOn
  lodOff: vec4u,       // x: lod0BaseOff, y: lod1BaseOff, z: lod2BaseOff, w: nBodies
  lodVerts: vec4u,     // x: lod0NV (162), y: lod1NV (42), z: lod2NV (12), w: nMorph
  blasCfg: vec4u,      // x: morphNodeCount, y: morphVertCount (42), z: morphTriCount (80), w: tlasRootIsLeaf
  shapeBounds: array<vec4f, 12>, // for s=0..5: [2*s] = (bmin.xyz, bitcast<f32>(rootNode)), [2*s+1] = (bmax.xyz, 0)
};
`;

const WGSL_OCT_HELPERS = /* wgsl */`
fn encOctNorm(nIn: vec3f) -> u32 {
  let n = normalize(nIn + vec3f(1e-9));
  var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) {
    let ox = p.x; let oy = p.y;
    p = vec2f((1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0), (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0));
  }
  return pack2x16snorm(clamp(p, vec2f(-1.0), vec2f(1.0)));
}
fn decOctNorm(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let ox = v.x; let oy = v.y;
    v.x = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
    v.y = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
  }
  return normalize(v);
}
`;

// 1. Per-Frame GPU Vertex Morphing + Per-Body BLAS AABB Refit (4 storage buffers per entry point)
export const SHADER_MORPH_VERTS = WGSL_COMMON_STRUCTS + WGSL_OCT_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> morphIds: array<u32>;
@group(0) @binding(3) var<storage, read> baseVerts: array<BaseVert>;
@group(0) @binding(4) var<storage, read_write> morphVerts: array<PackedVert>;

@compute @workgroup_size(64, 1)
fn csMorphVerts(@builtin(global_invocation_id) id: vec3u) {
  let mSlot = id.x;
  let vi = id.y;
  let mV = tu.blasCfg.y;
  if (mSlot >= tu.lodVerts.w || vi >= mV) { return; }
  let bi = morphIds[mSlot];
  let P = parts[bi];
  let off1 = tu.lodOff.y;
  let iA = off1 + u32(P.a.y) * mV + vi;
  let iB = off1 + u32(P.a.z) * mV + vi;
  let vA = baseVerts[iA];
  let vB = baseVerts[iB];
  let lp = vA.pos.xyz * P.w.x + vB.pos.xyz * P.w.y;
  let ln = vA.nor.xyz * P.w.x + vB.nor.xyz * P.w.y;
  morphVerts[mSlot * mV + vi] = PackedVert(lp.x, lp.y, lp.z, encOctNorm(ln));
}
`;

export const SHADER_MORPH_REFIT = WGSL_COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<uniform> mTris: MorphTriU;
@group(0) @binding(2) var<storage, read> morphVerts: array<PackedVert>;
@group(0) @binding(3) var<storage, read> tplNodes: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> morphBlas: array<BvhNode>;

@compute @workgroup_size(64)
fn csMorphRefit(@builtin(global_invocation_id) id: vec3u) {
  let mSlot = id.x;
  if (mSlot >= tu.lodVerts.w) { return; }
  let nNodes = tu.blasCfg.x;
  let mV = tu.blasCfg.y;
  let vBase = mSlot * mV;
  let nBase = mSlot * nNodes;
  // Reverse pre-order loop: children always have higher index than parent, single thread per morph body -> strictly ordered!
  for (var ni = i32(nNodes) - 1; ni >= 0; ni--) {
    let tpl = tplNodes[u32(ni)];
    let firstOrL = tpl.x;
    let cnt = tpl.y;
    var bmin = vec3f(1e30);
    var bmax = vec3f(-1e30);
    if (cnt > 0u) {
      let end = firstOrL + cnt;
      for (var ti = firstOrL; ti < end; ti++) {
        let tri = mTris.tris[ti];
        let a = morphVerts[vBase + tri.x];
        let b = morphVerts[vBase + tri.y];
        let c = morphVerts[vBase + tri.z];
        let pa = vec3f(a.px, a.py, a.pz);
        let pb = vec3f(b.px, b.py, b.pz);
        let pc = vec3f(c.px, c.py, c.pz);
        bmin = min(bmin, min(pa, min(pb, pc)));
        bmax = max(bmax, max(pa, max(pb, pc)));
      }
    } else {
      let L = morphBlas[nBase + firstOrL];
      let R = morphBlas[nBase + firstOrL + 1u];
      bmin = min(L.bmin, R.bmin);
      bmax = max(L.bmax, R.bmax);
    }
    morphBlas[nBase + u32(ni)] = BvhNode(bmin, firstOrL, bmax, cnt);
  }
}
`;

// 2. Per-Frame GPU TLAS Morton Code Generation + 4-Bit Radix Sort (8 passes for 30 bits)
export const SHADER_TLAS_MORTON = WGSL_COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read> physCnts: array<u32>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valsOut: array<u32>;

fn expandBits10(vIn: u32) -> u32 {
  var x = min(vIn, 1023u);
  x = (x | (x << 16u)) & 0x030000ffu;
  x = (x | (x << 8u))  & 0x0300f00fu;
  x = (x | (x << 4u))  & 0x030c30c3u;
  x = (x | (x << 2u))  & 0x09249249u;
  return x;
}

@compute @workgroup_size(64)
fn csTlasMorton(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = u32(u.view.z);
  if (i >= n) { return; }
  let P = parts[i];
  let pos = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let H = max(u.sun.w, 1.0);
  let maxY = max(bitcast<f32>(physCnts[4]) + 0.5, 2.0);
  let nx = clamp((pos.x + H) / (2.0 * H), 0.0, 0.999999);
  let ny = clamp(pos.y / maxY, 0.0, 0.999999);
  let nz = clamp((pos.z + H) / (2.0 * H), 0.0, 0.999999);
  let code = (expandBits10(u32(nx * 1024.0)) << 2u) | (expandBits10(u32(ny * 1024.0)) << 1u) | expandBits10(u32(nz * 1024.0));
  keysOut[i] = code;
  valsOut[i] = i;
}
`;

export const SHADER_RADIX_SORT = /* wgsl */`
struct RadixU { n: u32, shift: u32, numBlocks: u32, histLen: u32 };
@group(0) @binding(0) var<uniform> rcfg: RadixU;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valsIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> blockHist: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(5) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> valsOut: array<u32>;

var<workgroup> shH: array<atomic<u32>, 16>;
var<workgroup> shScan: array<u32, 256>;
var<workgroup> shK: array<u32, 256>;
var<workgroup> shV: array<u32, 256>;
var<workgroup> shF: array<u32, 256>;
var<workgroup> shFirst: array<u32, 16>;

@compute @workgroup_size(256)
fn csRadixCount(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  if (tid < 16u) { atomicStore(&shH[tid], 0u); }
  workgroupBarrier();
  let idx = wid.x * 256u + tid;
  if (idx < rcfg.n) {
    let d = (keysIn[idx] >> rcfg.shift) & 15u;
    atomicAdd(&shH[d], 1u);
  }
  workgroupBarrier();
  if (tid < 16u) {
    blockHist[tid * rcfg.numBlocks + wid.x] = atomicLoad(&shH[tid]);
  }
}

@compute @workgroup_size(256)
fn csRadixScanBlk(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let inB = idx < rcfg.histLen;
  let c = select(0u, blockHist[idx], inB);
  shScan[tid] = c;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  let excl = select(0u, shScan[tid - 1u], tid > 0u);
  if (inB) { blockHist[idx] = excl; }
  if (tid == 255u) { blockSums[wid.x] = shScan[255u]; }
}

@compute @workgroup_size(256)
fn csRadixScanTop(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let nb = (rcfg.histLen + 255u) >> 8u;
  let lo = tid * 4u;
  var s = 0u;
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) { s += blockSums[bi]; }
  }
  shScan[tid] = s;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    let val = select(0u, shScan[tid - off], tid >= off);
    workgroupBarrier();
    shScan[tid] += val;
    workgroupBarrier();
  }
  var acc = select(0u, shScan[tid - 1u], tid > 0u);
  for (var k = 0u; k < 4u; k++) {
    let bi = lo + k;
    if (bi < nb) {
      let cur = blockSums[bi];
      blockSums[bi] = acc;
      acc += cur;
    }
  }
}

@compute @workgroup_size(256)
fn csRadixScanAdd(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = wid.x * 256u + lid.x;
  if (idx >= rcfg.histLen) { return; }
  blockHist[idx] += blockSums[wid.x];
}

@compute @workgroup_size(256)
fn csRadixScatter(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let idx = wid.x * 256u + tid;
  let valid = idx < rcfg.n;
  let safeIdx = min(idx, max(rcfg.n, 1u) - 1u);
  shK[tid] = select(0xffffffffu, keysIn[safeIdx], valid);
  shV[tid] = select(0xffffffffu, valsIn[safeIdx], valid);
  shF[tid] = select(1u, 0u, valid);
  workgroupBarrier();

  for (var b = 0u; b < 5u; b++) {
    var bit = 0u;
    if (b == 4u) { bit = shF[tid]; } else { bit = (shK[tid] >> (rcfg.shift + b)) & 1u; }
    let isZ = select(0u, 1u, bit == 0u);
    shScan[tid] = isZ;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off <<= 1u) {
      let val = select(0u, shScan[tid - off], tid >= off);
      workgroupBarrier();
      shScan[tid] += val;
      workgroupBarrier();
    }
    let excl = select(0u, shScan[tid - 1u], tid > 0u);
    let totZ = shScan[255u];
    let dst = select(totZ + (tid - excl), excl, bit == 0u);
    let myK = shK[tid]; let myV = shV[tid]; let myF = shF[tid];
    workgroupBarrier();
    shK[dst] = myK; shV[dst] = myV; shF[dst] = myF;
    workgroupBarrier();
  }

  if (tid < 16u) { shFirst[tid] = 0u; }
  workgroupBarrier();
  let isVal = shF[tid] == 0u;
  let d = (shK[tid] >> rcfg.shift) & 15u;
  if (isVal) {
    if (tid == 0u) { shFirst[d] = 0u; }
    else {
      let prevD = (shK[tid - 1u] >> rcfg.shift) & 15u;
      if (d != prevD) { shFirst[d] = tid; }
    }
  }
  workgroupBarrier();
  if (isVal) {
    let localRank = tid - shFirst[d];
    let outIdx = blockHist[d * rcfg.numBlocks + wid.x] + localRank;
    keysOut[outIdx] = shK[tid];
    valsOut[outIdx] = shV[tid];
  }
}
`;

// 3. Karras (2012) LBVH Construction + Spec-Compliant Parallel Frontier AABB Refit (<= 9 storage buffers!)
export const SHADER_LBVH_BUILD = WGSL_COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<storage, read> mortonKeys: array<u32>;
@group(0) @binding(2) var<storage, read> bodyIdx: array<u32>;
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read> morphSlotOf: array<i32>;
@group(0) @binding(5) var<storage, read> morphBlas: array<BvhNode>;
@group(0) @binding(6) var<storage, read_write> tlasNodes: array<TlasNode>;
@group(0) @binding(7) var<storage, read_write> tlasParent: array<u32>;
@group(0) @binding(8) var<storage, read_write> childDone: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> frontierOut: array<u32>;
@group(0) @binding(10) var<storage, read_write> frontierCnt: array<atomic<u32>>; // [cnt0, cnt1]

fn lbvhDelta(i: i32, j: i32, n: i32) -> i32 {
  if (j < 0 || j >= n) { return -1; }
  let ki = mortonKeys[u32(i)];
  let kj = mortonKeys[u32(j)];
  if (ki == kj) { return 32 + i32(countLeadingZeros(u32(i) ^ u32(j))); }
  return i32(countLeadingZeros(ki ^ kj));
}

@compute @workgroup_size(64)
fn csLbvhInternal(@builtin(global_invocation_id) id: vec3u) {
  let n = i32(tu.lodOff.w);
  if (n <= 1) { return; }
  let i = i32(id.x);
  if (i >= n - 1) { return; }
  if (i == 0) { tlasParent[0] = 0xffffffffu; }
  atomicStore(&childDone[u32(i)], 0u);

  let dL = lbvhDelta(i, i - 1, n);
  let dR = lbvhDelta(i, i + 1, n);
  let d = select(-1, 1, dR >= dL);
  let deltaMin = lbvhDelta(i, i - d, n);
  var lMax = 2;
  while (lbvhDelta(i, i + lMax * d, n) > deltaMin) { lMax = lMax * 2; }
  var l = 0;
  var t = lMax >> 1;
  while (t >= 1) {
    if (lbvhDelta(i, i + (l + t) * d, n) > deltaMin) { l += t; }
    t >>= 1;
  }
  let j = i + l * d;
  let deltaNode = lbvhDelta(i, j, n);
  var s = 0;
  var step = l;
  loop {
    step = (step + 1) >> 1;
    if (lbvhDelta(i, i + (s + step) * d, n) > deltaNode) { s += step; }
    if (step <= 1) { break; }
  }
  let gamma = i + s * d + min(d, 0);
  let lo = min(i, j); let hi = max(i, j);
  let left = select(u32(gamma), u32(n - 1 + gamma), gamma == lo);
  let right = select(u32(gamma + 1), u32(n - 1 + gamma + 1), gamma + 1 == hi);
  tlasNodes[u32(i)] = TlasNode(vec3f(1e30), left, vec3f(-1e30), right);
  tlasParent[left] = u32(i);
  tlasParent[right] = u32(i);
}

@compute @workgroup_size(64)
fn csLbvhLeaves(@builtin(global_invocation_id) id: vec3u) {
  let n = tu.lodOff.w;
  let i = id.x;
  if (i >= n) { return; }
  let bi = bodyIdx[i];
  let P = parts[bi];
  let pos = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let mSlot = morphSlotOf[bi];
  let isBall = P.a.y < 0.5 && mSlot < 0;

  var bmin = pos - vec3f(P.a.x);
  var bmax = pos + vec3f(P.a.x);
  var flag = 0x80000000u;

  if (isBall) {
    flag = 0xc0000000u | 0x3fffffffu;
  } else {
    var lmin = vec3f(-P.a.x);
    var lmax = vec3f(P.a.x);
    if (mSlot >= 0) {
      let rootN = morphBlas[u32(mSlot) * tu.blasCfg.x];
      lmin = rootN.bmin;
      lmax = rootN.bmax;
      flag = 0x80000000u | (u32(mSlot) & 0x3fffffffu);
    } else {
      let sIdx = min(u32(P.a.y), 5u);
      lmin = tu.shapeBounds[sIdx * 2u].xyz;
      lmax = tu.shapeBounds[sIdx * 2u + 1u].xyz;
      flag = 0x80000000u | 0x3fffffffu;
    }
    let cL = 0.5 * (lmin + lmax);
    let hL = 0.5 * (lmax - lmin) + vec3f(2e-3);
    let cW = P.m0.xyz * cL.x + P.m1.xyz * cL.y + P.m2.xyz * cL.z + pos;
    let hW = abs(P.m0.xyz) * hL.x + abs(P.m1.xyz) * hL.y + abs(P.m2.xyz) * hL.z;
    bmin = cW - hW;
    bmax = cW + hW;
  }

  let leafIdx = select(n - 1u + i, 0u, n == 1u);
  tlasNodes[leafIdx] = TlasNode(bmin, bi, bmax, flag);
  if (n > 1u) {
    let p = tlasParent[leafIdx];
    if (atomicAdd(&childDone[p], 1u) == 1u) {
      let slot = atomicAdd(&frontierCnt[0], 1u);
      frontierOut[slot] = p;
    }
  }
}
`;

export const SHADER_LBVH_REFIT = WGSL_COMMON_STRUCTS + /* wgsl */`
struct RefitCfg { inSlot: u32, outSlot: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> rcfg: RefitCfg;
@group(0) @binding(1) var<storage, read_write> tlasNodes: array<TlasNode>;
@group(0) @binding(2) var<storage, read> tlasParent: array<u32>;
@group(0) @binding(3) var<storage, read_write> childDone: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> frontierIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> frontierOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> fCnt: array<atomic<u32>>; // [cnt0, cnt1]
@group(0) @binding(7) var<storage, read_write> fInd: array<u32>;         // [wg0X, wg0Y, wg0Z, 0, wg1X, wg1Y, wg1Z, 0]

@compute @workgroup_size(1)
fn csPrepFrontier() {
  let cnt = atomicLoad(&fCnt[rcfg.inSlot]);
  let base = select(4u, 0u, rcfg.inSlot == 0u);
  fInd[base] = (cnt + 63u) >> 6u;
  fInd[base + 1u] = 1u;
  fInd[base + 2u] = 1u;
  atomicStore(&fCnt[rcfg.outSlot], 0u);
}

@compute @workgroup_size(64)
fn csFrontierStep(@builtin(global_invocation_id) id: vec3u) {
  let cnt = atomicLoad(&fCnt[rcfg.inSlot]);
  let tid = id.x;
  if (tid >= cnt) { return; }
  let nd = frontierIn[tid];
  var cur = tlasNodes[nd];
  let L = tlasNodes[cur.leftOrBody];
  let R = tlasNodes[cur.rightOrFlag];
  cur.bmin = min(L.bmin, R.bmin);
  cur.bmax = max(L.bmax, R.bmax);
  tlasNodes[nd] = cur;
  let p = tlasParent[nd];
  if (p != 0xffffffffu) {
    if (atomicAdd(&childDone[p], 1u) == 1u) {
      let slot = atomicAdd(&fCnt[rcfg.outSlot], 1u);
      frontierOut[slot] = p;
    }
  }
}

// Single-workgroup spec-compliant tail loop: finishes any remaining deep chains (>20 levels)
// using storageBarrier() + workgroupBarrier() inside ONE workgroup (100% guaranteed coherent in WGSL!).
// Note: no break before barriers so WGSL static uniformity analysis passes cleanly on every WebGPU driver.
@compute @workgroup_size(256)
fn csFrontierTail(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  var curSlot = rcfg.inSlot;
  var nxtSlot = rcfg.outSlot;
  for (var iter = 0u; iter < 40u; iter++) {
    let cnt = atomicLoad(&fCnt[curSlot]);
    if (cnt > 0u && tid == 0u) { atomicStore(&fCnt[nxtSlot], 0u); }
    storageBarrier();
    workgroupBarrier();
    if (cnt > 0u) {
      for (var k = tid; k < cnt; k += 256u) {
        let nd = select(frontierOut[k], frontierIn[k], curSlot == rcfg.inSlot);
        var cur = tlasNodes[nd];
        let L = tlasNodes[cur.leftOrBody];
        let R = tlasNodes[cur.rightOrFlag];
        cur.bmin = min(L.bmin, R.bmin);
        cur.bmax = max(L.bmax, R.bmax);
        tlasNodes[nd] = cur;
        let p = tlasParent[nd];
        if (p != 0xffffffffu) {
          if (atomicAdd(&childDone[p], 1u) == 1u) {
            let slot = atomicAdd(&fCnt[nxtSlot], 1u);
            if (nxtSlot == rcfg.outSlot) { frontierOut[slot] = p; } else { frontierIn[slot] = p; }
          }
        }
      }
    }
    storageBarrier();
    workgroupBarrier();
    if (cnt > 0u) {
      if (tid == 0u) { atomicStore(&fCnt[curSlot], 0u); }
      let tmp = curSlot; curSlot = nxtSlot; nxtSlot = tmp;
    }
    storageBarrier();
    workgroupBarrier();
  }
}
`;

// 4. GPU Frustum Culling + 3-Tier Distance LOD Selection + Indirect Draw Prep (4 storage buffers)
export const SHADER_TRI_CULL_LOD = WGSL_COMMON_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var<storage, read> parts: array<Part>;
@group(0) @binding(3) var<storage, read_write> lodInstIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> drawInd: array<atomic<u32>>; // 3 x 5 u32s: [indexCount, instCount, firstIdx, baseVert, firstInst]

@compute @workgroup_size(1)
fn csCullReset() {
  // firstInstance is always 0u (no optional 'indirect-first-instance' feature required in WebGPU!)
  // LOD0: 320*3 = 960 indices; LOD1: 80*3 = 240; LOD2: 20*3 = 60
  atomicStore(&drawInd[0], 960u); atomicStore(&drawInd[1], 0u); atomicStore(&drawInd[2], 0u); atomicStore(&drawInd[3], 0u); atomicStore(&drawInd[4], 0u);
  atomicStore(&drawInd[5], 240u); atomicStore(&drawInd[6], 0u); atomicStore(&drawInd[7], 0u); atomicStore(&drawInd[8], 0u); atomicStore(&drawInd[9], 0u);
  atomicStore(&drawInd[10], 60u); atomicStore(&drawInd[11], 0u); atomicStore(&drawInd[12], 0u); atomicStore(&drawInd[13], 0u); atomicStore(&drawInd[14], 0u);
}

@compute @workgroup_size(64)
fn csCullLod(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let n = tu.lodOff.w;
  if (i >= n) { return; }
  let P = parts[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let r = P.a.x;
  let dPos = c - u.pos.xyz;
  let z = dot(dPos, u.fwd.xyz);
  if (z + r < 0.1 || z - r > 480.0) { return; }

  // Frustum test accounting for right.w = tan*aspect, up.w = tan, and panelShift = u.pos.w
  let x = dot(dPos, u.right.xyz);
  let y = dot(dPos, u.up.xyz);
  let rw = u.right.w;
  let uw = u.up.w;
  let sh = u.pos.w;
  let limX = z * rw + r * sqrt(1.0 + rw * rw);
  let xShift = x + sh * z * rw;
  if (abs(xShift) > limX + abs(sh) * rw * r) { return; }
  let limY = z * uw + r * sqrt(1.0 + uw * uw);
  if (abs(y) > limY) { return; }

  // Projected screen diameter in pixels: 2*r * (h/2) / (z * tan) = r * h / (z * uw)
  let projDiamPx = (r * u.view.y) / max(z * uw, 1e-3);
  var lod = 2u;
  if (projDiamPx >= 14.0) { lod = 0u; }
  else if (projDiamPx >= 5.5) { lod = 1u; }

  let slot = atomicAdd(&drawInd[lod * 5u + 1u], 1u);
  lodInstIds[lod * n + slot] = i;
}
`;

// 5. Traditional LOD Triangle Shadow Map + G-Buffer Raster Shaders (<= 5 storage buffers in VS, 0 in FS!)
export const SHADER_TRI_SHADOW = WGSL_COMMON_STRUCTS + /* wgsl */`
struct ShDrawU { lodBaseOff: u32, lodNV: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<uniform> sdu: ShDrawU;
@group(0) @binding(2) var<storage, read> parts: array<Part>;
@group(0) @binding(3) var<storage, read> baseVerts: array<BaseVert>;

@vertex fn vsTriShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) bi: u32) -> @builtin(position) vec4f {
  let P = parts[bi];
  let V = sdu.lodNV;
  let iA = sdu.lodBaseOff + u32(P.a.y) * V + vi;
  var lp = baseVerts[iA].pos.xyz * P.w.x;
  if (P.w.y > 0.0) {
    let iB = sdu.lodBaseOff + u32(P.a.z) * V + vi;
    lp += baseVerts[iB].pos.xyz * P.w.y;
  }
  let wp = P.m0.xyz * lp.x + P.m1.xyz * lp.y + P.m2.xyz * lp.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  let lx = (dot(wp, tu.shU.xyz) - tu.shBox.x) * tu.shU.w * 2.0 - 1.0;
  let ly = (dot(wp, tu.shV.xyz) - tu.shBox.y) * tu.shV.w * 2.0 - 1.0;
  let lz = clamp((tu.shBox.z - dot(wp, tu.shL.xyz)) * tu.shL.w, 0.0, 1.0);
  return vec4f(lx, ly, lz, 1.0);
}
`;

export const SHADER_TRI_GBUF = WGSL_COMMON_STRUCTS + WGSL_OCT_HELPERS + /* wgsl */`
struct LodCfgU { lodIdx: u32, lodBaseOff: u32, lodNV: u32, pad: u32 };
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var<uniform> lcfg: LodCfgU;
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read> lodInstIds: array<u32>;
@group(0) @binding(5) var<storage, read> baseVerts: array<BaseVert>;
@group(0) @binding(6) var<storage, read> morphSlotOf: array<i32>;
@group(0) @binding(7) var<storage, read> morphVerts: array<PackedVert>;

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) @interpolate(flat) pi: u32,
};

fn proj(p: vec3f) -> vec4f {
  let r = p - u.pos.xyz; let z = dot(r, u.fwd.xyz);
  return vec4f(dot(r, u.right.xyz) / u.right.w + u.pos.w * z, dot(r, u.up.xyz) / u.up.w, (z - 0.1) * 480.0 / 479.9, z);
}

@vertex fn vsTriGeom(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> VOut {
  let bi = lodInstIds[lcfg.lodIdx * tu.lodOff.w + k];
  let P = parts[bi];
  var lp = vec3f(0.0);
  var ln = vec3f(0.0, 1.0, 0.0);
  let mSlot = morphSlotOf[bi];
  if (lcfg.lodIdx == 1u && mSlot >= 0) {
    // LOD1 morphing bodies read directly from the per-frame GPU-morphed vertex buffer!
    let mv = morphVerts[u32(mSlot) * tu.blasCfg.y + vi];
    lp = vec3f(mv.px, mv.py, mv.pz);
    ln = decOctNorm(mv.norOct);
  } else {
    let V = lcfg.lodNV;
    let iA = lcfg.lodBaseOff + u32(P.a.y) * V + vi;
    let vA = baseVerts[iA];
    lp = vA.pos.xyz * P.w.x;
    ln = vA.nor.xyz * P.w.x;
    if (P.w.y > 0.0) {
      let iB = lcfg.lodBaseOff + u32(P.a.z) * V + vi;
      let vB = baseVerts[iB];
      lp += vB.pos.xyz * P.w.y;
      ln += vB.nor.xyz * P.w.y;
    }
    ln = normalize(ln + vec3f(1e-9));
  }
  let wp = P.m0.xyz * lp.x + P.m1.xyz * lp.y + P.m2.xyz * lp.z + vec3f(P.m0.w, P.m1.w, P.m2.w);
  let wn = normalize(P.m0.xyz * ln.x + P.m1.xyz * ln.y + P.m2.xyz * ln.z);
  var o: VOut; o.clip = proj(wp); o.wp = wp; o.wn = wn; o.pi = bi; return o;
}

struct GOut { @location(0) posId: vec4f, @location(1) norm: vec4f };
@fragment fn fsTriGeom(v: VOut) -> GOut {
  return GOut(vec4f(v.wp, f32(v.pi)), vec4f(normalize(v.wn), 1.0));
}
`;

// Shared lighting helpers + PCSS 2048^2 shadow map + 2-Level BVH traversal (TLAS + Analytic Sphere / Static BLAS / Morph BLAS)
const WGSL_SCENE_SHADE_HELPERS = /* wgsl */`
fn skyCol(d: vec3f) -> vec3f {
  let t = clamp(d.y * 1.35 + 0.18, 0.0, 1.0);
  return mix(vec3f(0.14, 0.17, 0.24), vec3f(0.04, 0.08, 0.18), t);
}
fn floorAlbedo(p: vec3f) -> vec3f {
  let ch = (floor(p.x * 0.5) + floor(p.z * 0.5)) - 2.0 * floor((floor(p.x * 0.5) + floor(p.z * 0.5)) * 0.5);
  var alb = mix(vec3f(0.24, 0.25, 0.28), vec3f(0.32, 0.33, 0.36), ch);
  if (max(abs(p.x), abs(p.z)) > u.sun.w) { alb *= 0.42; }
  return alb;
}
fn camRay(fragXY: vec2f) -> vec3f {
  let uv = (fragXY / u.view.xy * 2.0 - 1.0) * vec2f(1.0, -1.0) - vec2f(u.pos.w, 0.0);
  return normalize(u.fwd.xyz + uv.x * u.right.w * u.right.xyz + uv.y * u.up.w * u.up.xyz);
}
fn gridG() -> i32 { return i32(u.scale.x); }
fn gridCellSz() -> vec3f { return vec3f(u.grid.w, max(u.gridY.x, 0.5), u.grid.w); }
fn gridCellOf(p: vec3f) -> vec3i {
  return clamp(vec3i(floor((p - u.grid.xyz) / gridCellSz())), vec3i(0), vec3i(gridG() - 1));
}
fn gridFlat(c: vec3i) -> u32 {
  let G = gridG();
  return u32((c.z * G + c.y) * G + c.x);
}
`;

const WGSL_PCSS_SHADOW_MAP = /* wgsl */`
fn sampleShMapPcss(p: vec3f, n: vec3f) -> f32 {
  if (tu.shCfg.w < 0.5) { return 1.0; }
  let texW = tu.shCfg.y;
  let pBias = p + n * (0.010 + 0.30 * texW);
  let lx = (dot(pBias, tu.shU.xyz) - tu.shBox.x) * tu.shU.w;
  let ly = (dot(pBias, tu.shV.xyz) - tu.shBox.y) * tu.shV.w;
  let lz = (tu.shBox.z - dot(pBias, tu.shL.xyz)) * tu.shL.w;
  if (lx <= 0.002 || lx >= 0.998 || ly <= 0.002 || ly >= 0.998 || lz <= 0.0 || lz >= 1.0) { return 1.0; }
  let res = i32(tu.shCfg.x);
  let uv = vec2f(lx, 1.0 - ly) * f32(res);
  let zBias = (0.012 + 0.35 * texW) * tu.shL.w;

  // Step 1: 9-tap Vogel blocker search
  let searchR = clamp(tu.shCfg.z * 3.0 / max(texW, 1e-4), 2.0, 10.0);
  var blkSum = 0.0;
  var blkCnt = 0.0;
  for (var i = 0; i < 9; i++) {
    let a = f32(i) * 2.399963;
    let r = sqrt((f32(i) + 0.5) / 9.0) * searchR;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * r)), vec2i(0), vec2i(res - 1));
    let d = textureLoad(shTex, tc, 0);
    if (d < lz - zBias) { blkSum += d; blkCnt += 1.0; }
  }
  if (blkCnt < 0.5) { return 1.0; }

  // Step 2: Distance-proportional penumbra matching SOFT_AMP
  let avgBlk = blkSum / blkCnt;
  let distW = max((lz - avgBlk) * tu.shBox.w, 0.0);
  let filtR = clamp((tu.shCfg.z * distW) / max(texW, 1e-4), 0.85, 14.0);

  // Step 3: 16-tap Vogel PCF
  var vis = 0.0;
  for (var i = 0; i < 16; i++) {
    let a = f32(i) * 2.399963 + 0.5;
    let r = sqrt((f32(i) + 0.5) / 16.0) * filtR;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * r)), vec2i(0), vec2i(res - 1));
    vis += select(0.0, 1.0, lz <= textureLoad(shTex, tc, 0) + zBias);
  }
  return vis * 0.0625;
}

fn sampleShMapFast(p: vec3f, n: vec3f) -> f32 {
  if (tu.shCfg.w < 0.5) { return 1.0; }
  let texW = tu.shCfg.y;
  let pBias = p + n * (0.014 + 0.35 * texW);
  let lx = (dot(pBias, tu.shU.xyz) - tu.shBox.x) * tu.shU.w;
  let ly = (dot(pBias, tu.shV.xyz) - tu.shBox.y) * tu.shV.w;
  let lz = (tu.shBox.z - dot(pBias, tu.shL.xyz)) * tu.shL.w;
  if (lx <= 0.002 || lx >= 0.998 || ly <= 0.002 || ly >= 0.998 || lz <= 0.0 || lz >= 1.0) { return 1.0; }
  let res = i32(tu.shCfg.x);
  let uv = vec2f(lx, 1.0 - ly) * f32(res);
  let zBias = (0.016 + 0.45 * texW) * tu.shL.w;
  var vis = 0.0;
  for (var i = 0; i < 4; i++) {
    let a = f32(i) * 1.570796 + 0.4;
    let tc = clamp(vec2i(floor(uv + vec2f(cos(a), sin(a)) * 1.5)), vec2i(0), vec2i(res - 1));
    vis += select(0.0, 1.0, lz <= textureLoad(shTex, tc, 0) + zBias);
  }
  return vis * 0.25;
}
`;

const WGSL_BVH2_TRACE = WGSL_OCT_HELPERS + /* wgsl */`
struct TraceHit { t: f32, n: vec3f, id: i32 };

fn slabT(bmin: vec3f, bmax: vec3f, ro: vec3f, invD: vec3f, tMax: f32) -> f32 {
  let t0 = (bmin - ro) * invD;
  let t1 = (bmax - ro) * invD;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tNear = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
  let tFar  = min(min(thi.x, thi.y), min(thi.z, tMax));
  return select(1e30, tNear, tNear <= tFar);
}

fn safeInvD(d: vec3f) -> vec3f {
  return vec3f(
    select(1.0 / d.x, 1e12, abs(d.x) < 1e-8),
    select(1.0 / d.y, 1e12, abs(d.y) < 1e-8),
    select(1.0 / d.z, 1e12, abs(d.z) < 1e-8)
  );
}

fn hitStaticBlasClosest(rootNode: u32, oLoc: vec3f, dLoc: vec3f, tMax: f32) -> vec4f {
  let invD = safeInvD(dLoc);
  var bestT = tMax;
  var bestN = vec3f(0.0, 1.0, 0.0);
  var hitAny = false;
  var stk: array<u32, 16>;
  var sp = 0u;
  if (slabT(staticBlasNodes[rootNode].bmin, staticBlasNodes[rootNode].bmax, oLoc, invD, bestT) < bestT) {
    stk[0] = rootNode; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = staticBlasNodes[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = staticBlasTris[k];
        let pvec = cross(dLoc, tr.e2);
        let det = dot(tr.e1, pvec);
        if (det <= 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = oLoc - tr.v0;
        let uu = dot(tvec, pvec) * invDet;
        if (uu < 0.0 || uu > 1.0) { continue; }
        let qvec = cross(tvec, tr.e1);
        let vv = dot(dLoc, qvec) * invDet;
        if (vv < 0.0 || uu + vv > 1.0) { continue; }
        let t = dot(tr.e2, qvec) * invDet;
        if (t > 1e-4 && t < bestT) {
          bestT = t;
          let n0 = decOctNorm(tr.n0Oct);
          let n1 = decOctNorm(tr.n1Oct);
          let n2 = decOctNorm(tr.n2Oct);
          bestN = normalize(n0 * (1.0 - uu - vv) + n1 * uu + n2 * vv);
          hitAny = true;
        }
      }
    } else {
      let lc = nd.leftOrFirst; let rc = lc + 1u;
      let tL = slabT(staticBlasNodes[lc].bmin, staticBlasNodes[lc].bmax, oLoc, invD, bestT);
      let tR = slabT(staticBlasNodes[rc].bmin, staticBlasNodes[rc].bmax, oLoc, invD, bestT);
      let hL = tL < bestT; let hR = tR < bestT;
      if (hL && hR) {
        if (tL < tR) { if (sp < 15u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; } }
        else         { if (sp < 15u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; } }
      } else if (hL) { if (sp < 16u) { stk[sp] = lc; sp += 1u; } }
      else if (hR)   { if (sp < 16u) { stk[sp] = rc; sp += 1u; } }
    }
  }
  return vec4f(bestN, select(-1.0, bestT, hitAny));
}

fn hitStaticBlasAny(rootNode: u32, oLoc: vec3f, dLoc: vec3f, tMax: f32) -> bool {
  let invD = safeInvD(dLoc);
  var stk: array<u32, 16>;
  var sp = 0u;
  if (slabT(staticBlasNodes[rootNode].bmin, staticBlasNodes[rootNode].bmax, oLoc, invD, tMax) < tMax) {
    stk[0] = rootNode; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = staticBlasNodes[stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tr = staticBlasTris[k];
        let pvec = cross(dLoc, tr.e2);
        let det = dot(tr.e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = oLoc - tr.v0;
        let uu = dot(tvec, pvec) * invDet;
        if (uu < 0.0 || uu > 1.0) { continue; }
        let qvec = cross(tvec, tr.e1);
        let vv = dot(dLoc, qvec) * invDet;
        if (vv < 0.0 || uu + vv > 1.0) { continue; }
        let t = dot(tr.e2, qvec) * invDet;
        if (t > 1e-4 && t < tMax) { return true; }
      }
    } else {
      let lc = nd.leftOrFirst; let rc = lc + 1u;
      if (slabT(staticBlasNodes[lc].bmin, staticBlasNodes[lc].bmax, oLoc, invD, tMax) < tMax && sp < 16u) { stk[sp] = lc; sp += 1u; }
      if (slabT(staticBlasNodes[rc].bmin, staticBlasNodes[rc].bmax, oLoc, invD, tMax) < tMax && sp < 16u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return false;
}

fn hitMorphBlasClosest(mSlot: u32, oLoc: vec3f, dLoc: vec3f, tMax: f32) -> vec4f {
  let nBase = mSlot * tu.blasCfg.x;
  let vBase = mSlot * tu.blasCfg.y;
  let invD = safeInvD(dLoc);
  var bestT = tMax;
  var bestN = vec3f(0.0, 1.0, 0.0);
  var hitAny = false;
  var stk: array<u32, 16>;
  var sp = 0u;
  if (slabT(morphBlas[nBase].bmin, morphBlas[nBase].bmax, oLoc, invD, bestT) < bestT) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = morphBlas[nBase + stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tri = mTris.tris[k];
        let va = morphVerts[vBase + tri.x];
        let vb = morphVerts[vBase + tri.y];
        let vc = morphVerts[vBase + tri.z];
        let v0 = vec3f(va.px, va.py, va.pz);
        let e1 = vec3f(vb.px, vb.py, vb.pz) - v0;
        let e2 = vec3f(vc.px, vc.py, vc.pz) - v0;
        let pvec = cross(dLoc, e2);
        let det = dot(e1, pvec);
        if (det <= 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = oLoc - v0;
        let uu = dot(tvec, pvec) * invDet;
        if (uu < 0.0 || uu > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let vv = dot(dLoc, qvec) * invDet;
        if (vv < 0.0 || uu + vv > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > 1e-4 && t < bestT) {
          bestT = t;
          let n0 = decOctNorm(va.norOct);
          let n1 = decOctNorm(vb.norOct);
          let n2 = decOctNorm(vc.norOct);
          bestN = normalize(n0 * (1.0 - uu - vv) + n1 * uu + n2 * vv);
          hitAny = true;
        }
      }
    } else {
      let lc = nd.leftOrFirst; let rc = lc + 1u;
      let tL = slabT(morphBlas[nBase + lc].bmin, morphBlas[nBase + lc].bmax, oLoc, invD, bestT);
      let tR = slabT(morphBlas[nBase + rc].bmin, morphBlas[nBase + rc].bmax, oLoc, invD, bestT);
      let hL = tL < bestT; let hR = tR < bestT;
      if (hL && hR) {
        if (tL < tR) { if (sp < 15u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; } }
        else         { if (sp < 15u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; } }
      } else if (hL) { if (sp < 16u) { stk[sp] = lc; sp += 1u; } }
      else if (hR)   { if (sp < 16u) { stk[sp] = rc; sp += 1u; } }
    }
  }
  return vec4f(bestN, select(-1.0, bestT, hitAny));
}

fn hitMorphBlasAny(mSlot: u32, oLoc: vec3f, dLoc: vec3f, tMax: f32) -> bool {
  let nBase = mSlot * tu.blasCfg.x;
  let vBase = mSlot * tu.blasCfg.y;
  let invD = safeInvD(dLoc);
  var stk: array<u32, 16>;
  var sp = 0u;
  if (slabT(morphBlas[nBase].bmin, morphBlas[nBase].bmax, oLoc, invD, tMax) < tMax) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = morphBlas[nBase + stk[sp]];
    if (nd.count > 0u) {
      let end = nd.leftOrFirst + nd.count;
      for (var k = nd.leftOrFirst; k < end; k++) {
        let tri = mTris.tris[k];
        let va = morphVerts[vBase + tri.x];
        let vb = morphVerts[vBase + tri.y];
        let vc = morphVerts[vBase + tri.z];
        let v0 = vec3f(va.px, va.py, va.pz);
        let e1 = vec3f(vb.px, vb.py, vb.pz) - v0;
        let e2 = vec3f(vc.px, vc.py, vc.pz) - v0;
        let pvec = cross(dLoc, e2);
        let det = dot(e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = oLoc - v0;
        let uu = dot(tvec, pvec) * invDet;
        if (uu < 0.0 || uu > 1.0) { continue; }
        let qvec = cross(tvec, e1);
        let vv = dot(dLoc, qvec) * invDet;
        if (vv < 0.0 || uu + vv > 1.0) { continue; }
        let t = dot(e2, qvec) * invDet;
        if (t > 1e-4 && t < tMax) { return true; }
      }
    } else {
      let lc = nd.leftOrFirst; let rc = lc + 1u;
      if (slabT(morphBlas[nBase + lc].bmin, morphBlas[nBase + lc].bmax, oLoc, invD, tMax) < tMax && sp < 16u) { stk[sp] = lc; sp += 1u; }
      if (slabT(morphBlas[nBase + rc].bmin, morphBlas[nBase + rc].bmax, oLoc, invD, tMax) < tMax && sp < 16u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return false;
}

fn traceTlasClosest(ro: vec3f, rd: vec3f, own: i32) -> TraceHit {
  let invD = safeInvD(rd);
  var best = TraceHit(1e9, vec3f(0.0, 1.0, 0.0), -1);
  var stk: array<u32, 48>;
  var sp = 0u;
  if (slabT(tlasNodes[0].bmin, tlasNodes[0].bmax, ro, invD, best.t) < best.t) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = tlasNodes[stk[sp]];
    if ((nd.rightOrFlag & 0x80000000u) != 0u) {
      let bi = i32(nd.leftOrBody);
      if (bi == own) { continue; }
      let P = parts[u32(bi)];
      let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
      let rb = P.a.x;
      let oc = ro - c;
      let b = dot(oc, rd);
      let disc = b * b - (dot(oc, oc) - rb * rb);
      if (disc < 0.0) { continue; }
      let sq = sqrt(disc);
      let tEnt = -b - sq;
      if (tEnt > best.t || -b + sq <= 1e-4) { continue; }

      // Anti-strawman rule 2: analytic ray-sphere test for the ~78% non-morphing spheres!
      if ((nd.rightOrFlag & 0x40000000u) != 0u) {
        let tHit = select(-b + sq, tEnt, tEnt > 1e-4);
        if (tHit > 1e-4 && tHit < best.t) {
          best = TraceHit(tHit, normalize((ro + tHit * rd) - c), bi);
        }
        continue;
      }

      // Transform ray into local body frame for BLAS traversal
      let oLoc = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
      let dLoc = vec3f(dot(P.m0.xyz, rd), dot(P.m1.xyz, rd), dot(P.m2.xyz, rd));
      let mSlot = nd.rightOrFlag & 0x3fffffffu;
      var bh = vec4f(0.0, 1.0, 0.0, -1.0);
      if (mSlot < 0x3fffffffu) {
        bh = hitMorphBlasClosest(mSlot, oLoc, dLoc, best.t);
      } else {
        let sIdx = min(u32(P.a.y), 5u);
        let rootN = bitcast<u32>(tu.shapeBounds[sIdx * 2u].w);
        bh = hitStaticBlasClosest(rootN, oLoc, dLoc, best.t);
      }
      if (bh.w > 1e-4 && bh.w < best.t) {
        let wn = normalize(P.m0.xyz * bh.x + P.m1.xyz * bh.y + P.m2.xyz * bh.z);
        best = TraceHit(bh.w, wn, bi);
      }
    } else {
      let lc = nd.leftOrBody; let rc = nd.rightOrFlag;
      let tL = slabT(tlasNodes[lc].bmin, tlasNodes[lc].bmax, ro, invD, best.t);
      let tR = slabT(tlasNodes[rc].bmin, tlasNodes[rc].bmax, ro, invD, best.t);
      let hL = tL < best.t; let hR = tR < best.t;
      if (hL && hR) {
        if (tL < tR) { if (sp < 47u) { stk[sp] = rc; sp += 1u; stk[sp] = lc; sp += 1u; } }
        else         { if (sp < 47u) { stk[sp] = lc; sp += 1u; stk[sp] = rc; sp += 1u; } }
      } else if (hL) { if (sp < 48u) { stk[sp] = lc; sp += 1u; } }
      else if (hR)   { if (sp < 48u) { stk[sp] = rc; sp += 1u; } }
    }
  }
  return best;
}

fn traceTlasAny(ro: vec3f, rd: vec3f, maxT: f32, own: i32, emitId: i32) -> bool {
  let invD = safeInvD(rd);
  var stk: array<u32, 48>;
  var sp = 0u;
  if (slabT(tlasNodes[0].bmin, tlasNodes[0].bmax, ro, invD, maxT) < maxT) {
    stk[0] = 0u; sp = 1u;
  }
  while (sp > 0u) {
    sp -= 1u;
    let nd = tlasNodes[stk[sp]];
    if ((nd.rightOrFlag & 0x80000000u) != 0u) {
      let bi = i32(nd.leftOrBody);
      if (bi == own || bi == emitId) { continue; }
      let P = parts[u32(bi)];
      let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
      let rb = P.a.x;
      let oc = ro - c;
      let b = dot(oc, rd);
      let disc = b * b - (dot(oc, oc) - rb * rb);
      if (disc < 0.0) { continue; }
      let sq = sqrt(disc);
      let tEnt = -b - sq;
      if (tEnt >= maxT || -b + sq <= 1e-4) { continue; }
      if ((nd.rightOrFlag & 0x40000000u) != 0u) {
        return true;
      }
      let oLoc = vec3f(dot(P.m0.xyz, oc), dot(P.m1.xyz, oc), dot(P.m2.xyz, oc));
      let dLoc = vec3f(dot(P.m0.xyz, rd), dot(P.m1.xyz, rd), dot(P.m2.xyz, rd));
      let mSlot = nd.rightOrFlag & 0x3fffffffu;
      if (mSlot < 0x3fffffffu) {
        if (hitMorphBlasAny(mSlot, oLoc, dLoc, maxT)) { return true; }
      } else {
        let sIdx = min(u32(P.a.y), 5u);
        let rootN = bitcast<u32>(tu.shapeBounds[sIdx * 2u].w);
        if (hitStaticBlasAny(rootN, oLoc, dLoc, maxT)) { return true; }
      }
    } else {
      let lc = nd.leftOrBody; let rc = nd.rightOrFlag;
      if (slabT(tlasNodes[lc].bmin, tlasNodes[lc].bmax, ro, invD, maxT) < maxT && sp < 48u) { stk[sp] = lc; sp += 1u; }
      if (slabT(tlasNodes[rc].bmin, tlasNodes[rc].bmax, ro, invD, maxT) < maxT && sp < 48u) { stk[sp] = rc; sp += 1u; }
    }
  }
  return false;
}

fn evalTriEmitIrrad(p: vec3f, n: vec3f, own: i32, maxSh: u32) -> vec3f {
  let G = gridG();
  let cellSz = gridCellSz();
  let cellRad = 0.67 * length(cellSz);
  let c0 = gridCellOf(p);
  let nearR = i32(u.scale.z);
  let nearRY = clamp(i32(ceil(f32(nearR) * cellSz.x / cellSz.y - 0.15)), nearR, 6);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  let x0 = max(c0.x - nearR, 0); let x1 = min(c0.x + nearR, G - 1);
  let y0 = max(c0.y - nearRY, 0); let y1 = min(c0.y + nearRY, maxCY);
  let z0 = max(c0.z - nearR, 0); let z1 = min(c0.z + nearR, G - 1);
  let pOff = p + n * 0.008;
  let gain = u.scale.w;
  var irrad = vec3f(0.0);
  var shUsed = 0u;

  for (var cz = z0; cz <= z1; cz++) {
    for (var cy = y0; cy <= y1; cy++) {
      for (var cx = x0; cx <= x1; cx++) {
        let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
        if (ec.y == 0u) { continue; }
        let cellCtr = u.grid.xyz + (vec3f(f32(cx), f32(cy), f32(cz)) + 0.5) * cellSz;
        if (dot(cellCtr - p, n) < -cellRad) { continue; }
        let end = ec.x + ec.y;
        for (var k = ec.x; k < end; k++) {
          let e = emitGrid[k];
          let eid = i32(e.col_id.w + 0.5);
          if (eid == own) { continue; }
          let v = e.pos_r.xyz - p;
          let d2 = dot(v, v);
          if (d2 >= 180.0) { continue; }
          let d = sqrt(max(d2, 1e-6));
          let re = e.pos_r.w;
          let dir = v / d;
          let ndl = dot(n, dir);
          if (ndl * d + re <= 0.0) { continue; }
          let sin2 = min(1.0, (re * re) / max(d2, re * re));
          let cosTerm = select(max(ndl, 0.0), clamp((ndl * d + re) / (2.0 * re), 0.0, 1.0) * 0.5, ndl < 0.05);
          let base = e.col_id.rgb * (gain * sin2 * cosTerm);
          if (dot(base, vec3f(1.0)) < 0.008) { continue; }
          if (shUsed < maxSh) {
            shUsed += 1u;
            if (!traceTlasAny(pOff, dir, max(d - re * 0.95, 0.01), own, eid)) {
              irrad += base;
            }
          } else {
            irrad += base * 0.28;
          }
        }
      }
    }
  }

  let nCoarse = coarseU.hdr.x;
  let strideXZ = i32(coarseU.hdr.y);
  let ySplit = i32(coarseU.hdr.z);
  for (var ci = 0u; ci < nCoarse; ci++) {
    let cl = coarseU.items[ci];
    let packed = u32(cl.flux_box.w + 0.5);
    let ccx = i32(packed & 15u) * strideXZ;
    let ccz = i32((packed >> 4u) & 15u) * strideXZ;
    let ccyBit = i32((packed >> 8u) & 1u);
    let ccy0 = select(ySplit, 0, ccyBit == 0);
    let ccy1 = select(G - 1, ySplit - 1, ccyBit == 0);
    if (ccx + strideXZ - 1 >= x0 && ccx <= x1 &&
        ccy1 >= y0 && ccy0 <= y1 &&
        ccz + strideXZ - 1 >= z0 && ccz <= z1) { continue; }
    let v = cl.pos_r.xyz - p;
    let d2 = dot(v, v);
    if (d2 >= 260.0) { continue; }
    let rEff = cl.pos_r.w;
    let d = sqrt(max(d2, 1e-4));
    let dir = v / d;
    let ndl = max(dot(n, dir), 0.0);
    if (ndl <= 1e-3) { continue; }
    irrad += cl.flux_box.rgb * (gain * ndl / max(d2, rEff * rEff) * 0.22);
  }
  return irrad * u.feat.z;
}
`;

// 6. Traditional Direct Shading (1 storage buffer!)
export const SHADER_TRI_DIRECT = WGSL_COMMON_STRUCTS + WGSL_SCENE_SHADE_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var gbPos: texture_2d<f32>;
@group(0) @binding(3) var gbNorm: texture_2d<f32>;
@group(0) @binding(4) var shTex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;
` + WGSL_PCSS_SHADOW_MAP + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fsTriDirect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  if (gn.w > 0.5) {
    let gp = textureLoad(gbPos, xy, 0);
    let p = gp.xyz; let pi = i32(gp.w + 0.5);
    let n = normalize(gn.xyz);
    let rd = normalize(p - ro);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) {
      let ndv = max(dot(n, -rd), 0.0);
      let selfGain = mix(0.45, 1.0, u.scale.w);
      return vec4f(M.emit_mir.rgb * selfGain * (0.72 + 0.38 * ndv), 1.0);
    }
    var sun = max(dot(n, L), 0.0);
    if (u.view.w > 0.5 && sun > 0.0) { sun *= sampleShMapPcss(p, n); }
    let isMir = M.emit_mir.w > 0.5;
    let diffW = select(1.0, 0.12, isMir);
    let specPow = select(28.0, 160.0, isMir);
    let specK = select(0.18, 0.9, isMir);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.0), specPow) * specK;
    let amb = (0.14 + 0.12 * n.y) * vec3f(0.38, 0.46, 0.62);
    let selfEmit = M.emit_mir.rgb * (mix(0.28, 0.65, u.scale.w) * (0.65 + 0.35 * max(dot(n, -rd), 0.0)));
    let col = M.alb_r.rgb * diffW * (sun * sunCol + amb) + sun * spec * sunCol + selfEmit;
    return vec4f(col, 1.0);
  }
  let rd = camRay(frag.xy);
  var col = skyCol(rd);
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0.0, 1.0, 0.0);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.0);
    if (u.view.w > 0.5 && sun > 0.0) { sun *= sampleShMapPcss(p, n); }
    let spec = pow(max(dot(n, normalize(L - rd)), 0.0), 24.0) * 0.06;
    let amb = 0.22 * vec3f(0.38, 0.46, 0.62);
    col = alb * (sun * sunCol + amb) + sun * spec * sunCol;
  }
  return vec4f(col, 1.0);
}
`;

// 7. Traditional Emitted Light with 2-Level BVH Shadow Rays (9 storage buffers <= 10!)
export const SHADER_TRI_EMITTED = WGSL_COMMON_STRUCTS + WGSL_SCENE_SHADE_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var<uniform> coarseU: CoarseLightsU;
@group(0) @binding(3) var<uniform> mTris: MorphTriU;
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> parts: array<Part>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> tlasNodes: array<TlasNode>;
@group(0) @binding(9) var<storage, read> staticBlasNodes: array<BvhNode>;
@group(0) @binding(10) var<storage, read> staticBlasTris: array<BlasTri>;
@group(0) @binding(11) var<storage, read> morphBlas: array<BvhNode>;
@group(0) @binding(12) var<storage, read> morphVerts: array<PackedVert>;
@group(0) @binding(13) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(14) var<storage, read> emitCells: array<vec2u>;
` + WGSL_BVH2_TRACE + /* wgsl */`

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fsTriEmitted(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 2u) == 0u) { return vec4f(0.0); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  let ro = u.pos.xyz;
  var p = vec3f(0.0); var n = vec3f(0.0, 1.0, 0.0); var alb = vec3f(0.0); var pi = -1;
  if (gn.w > 0.5) {
    let gp = textureLoad(gbPos, xy, 0);
    p = gp.xyz; pi = i32(gp.w + 0.5); n = normalize(gn.xyz);
    let M = mats[pi];
    if (M.emit_mir.w < -0.5) { return vec4f(0.0); }
    let diffW = select(1.0, 0.12, M.emit_mir.w > 0.5);
    alb = M.alb_r.rgb * diffW;
  } else {
    let rd = camRay(frag.xy);
    if (rd.y >= -1e-5) { return vec4f(0.0); }
    p = ro - ro.y / rd.y * rd;
    if (max(abs(p.x), abs(p.z)) > u.sun.w + 6.0) { return vec4f(0.0); }
    alb = floorAlbedo(p);
  }
  return vec4f(alb * evalTriEmitIrrad(p, n, pi, u32(u.scale.y)), 1.0);
}
`;

// 8. Traditional Per-Body Radiance (uses 2048^2 shadow map -> 5 storage buffers!)
export const SHADER_TRI_BODY_RAD = WGSL_COMMON_STRUCTS + WGSL_SCENE_SHADE_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var shTex: texture_depth_2d;
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> emitCells: array<vec2u>;
@group(0) @binding(6) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(7) var<storage, read_write> bodyRad: array<vec4f>;
` + WGSL_PCSS_SHADOW_MAP + /* wgsl */`

@compute @workgroup_size(64)
fn csTriBodyRad(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= u32(u.view.z)) { return; }
  let P = parts[i];
  let M = mats[i];
  let c = vec3f(P.m0.w, P.m1.w, P.m2.w);
  let r = P.a.x;
  if (M.emit_mir.w < -0.5) {
    bodyRad[i] = vec4f(M.emit_mir.rgb * u.scale.w, r);
    return;
  }
  let L = normalize(u.sun.xyz);
  var vis = 1.0;
  if (u.view.w > 0.5) { vis = sampleShMapFast(c + L * (r + 0.015), L); }
  var rad = M.alb_r.rgb * (vis * 0.42 * vec3f(0.76, 0.72, 0.66) + vec3f(0.11, 0.14, 0.20));

  let G = gridG();
  let cellSz = gridCellSz();
  let c0 = gridCellOf(c);
  let dyRad = clamp(i32(ceil(cellSz.x / cellSz.y - 0.15)), 1, 3);
  let maxCY = clamp(i32(ceil(max(u.gridY.y, cellSz.y) / cellSz.y)) - 1, 0, G - 1);
  var eIrr = vec3f(0.0);
  let gain = u.scale.w;
  for (var dz = -1; dz <= 1; dz++) {
    let cz = c0.z + dz; if (cz < 0 || cz >= G) { continue; }
    for (var dy = -dyRad; dy <= dyRad; dy++) {
      let cy = c0.y + dy; if (cy < 0 || cy > maxCY) { continue; }
      for (var dx = -1; dx <= 1; dx++) {
        let cx = c0.x + dx; if (cx < 0 || cx >= G) { continue; }
        let ec = emitCells[gridFlat(vec3i(cx, cy, cz))];
        let end = min(ec.x + ec.y, ec.x + 12u);
        for (var k = ec.x; k < end; k++) {
          let e = emitGrid[k];
          if (u32(e.col_id.w + 0.5) == i) { continue; }
          let dv = e.pos_r.xyz - c;
          let d2 = dot(dv, dv);
          if (d2 > 22.0) { continue; }
          let re = e.pos_r.w;
          eIrr += e.col_id.rgb * (gain * re * re / max(d2, (r + re) * (r + re)));
        }
      }
    }
  }
  rad += M.alb_r.rgb * eIrr * 0.45 * u.feat.z;
  if (M.emit_mir.w > 0.5) { rad *= 0.25; }
  bodyRad[i] = vec4f(rad, r);
}
`;

// 9. Traditional 1-2 Bounce Mirror Reflections via 2-Level BVH + 2048^2 Shadow Map (9 storage buffers <= 10!)
export const SHADER_TRI_REFLECT = WGSL_COMMON_STRUCTS + WGSL_SCENE_SHADE_HELPERS + /* wgsl */`
@group(0) @binding(0) var<uniform> u: BallsU;
@group(0) @binding(1) var<uniform> tu: TriParityU;
@group(0) @binding(2) var<uniform> coarseU: CoarseLightsU;
@group(0) @binding(3) var<uniform> mTris: MorphTriU;
@group(0) @binding(4) var gbPos: texture_2d<f32>;
@group(0) @binding(5) var gbNorm: texture_2d<f32>;
@group(0) @binding(6) var shTex: texture_depth_2d;
@group(0) @binding(7) var<storage, read> parts: array<Part>;
@group(0) @binding(8) var<storage, read> mats: array<Mat>;
@group(0) @binding(9) var<storage, read> tlasNodes: array<TlasNode>;
@group(0) @binding(10) var<storage, read> staticBlasNodes: array<BvhNode>;
@group(0) @binding(11) var<storage, read> staticBlasTris: array<BlasTri>;
@group(0) @binding(12) var<storage, read> morphBlas: array<BvhNode>;
@group(0) @binding(13) var<storage, read> morphVerts: array<PackedVert>;
@group(0) @binding(14) var<storage, read> emitGrid: array<Emit>;
@group(0) @binding(15) var<storage, read> emitCells: array<vec2u>;
` + WGSL_PCSS_SHADOW_MAP + WGSL_BVH2_TRACE + /* wgsl */`

fn shadeTriReflHit(ro: vec3f, rd: vec3f, h: TraceHit) -> vec3f {
  let L = normalize(u.sun.xyz);
  let sunCol = vec3f(0.76, 0.72, 0.66);
  let emitOn = (u32(u.feat.y) & 2u) != 0u;
  if (h.id >= 0) {
    let p = ro + rd * h.t;
    let n = h.n;
    let M = mats[h.id];
    if (M.emit_mir.w < -0.5) {
      let selfGain = mix(0.45, 1.0, u.scale.w);
      return M.emit_mir.rgb * selfGain;
    }
    var sun = max(dot(n, L), 0.0);
    if (u.view.w > 0.5 && sun > 0.0) { sun *= sampleShMapFast(p, n); }
    let amb = (0.14 + 0.12 * n.y) * vec3f(0.38, 0.46, 0.62);
    let em = select(vec3f(0.0), evalTriEmitIrrad(p, n, h.id, min(u32(u.scale.y), 4u)), emitOn);
    let spec = pow(max(dot(n, normalize(L - rd)), 0.0), 28.0) * 0.18 * sun * sunCol;
    let selfEmit = M.emit_mir.rgb * mix(0.28, 0.65, u.scale.w);
    return M.alb_r.rgb * (sun * sunCol + amb + em) + spec + selfEmit;
  }
  if (rd.y < -1e-5) {
    let p = ro - ro.y / rd.y * rd;
    let n = vec3f(0.0, 1.0, 0.0);
    let alb = floorAlbedo(p);
    var sun = max(dot(n, L), 0.0);
    if (u.view.w > 0.5 && sun > 0.0) { sun *= sampleShMapFast(p, n); }
    let em = select(vec3f(0.0), evalTriEmitIrrad(p, n, -1, min(u32(u.scale.y), 3u)), emitOn && max(abs(p.x), abs(p.z)) <= u.sun.w + 4.5);
    return alb * (sun * sunCol + 0.22 * vec3f(0.38, 0.46, 0.62) + em);
  }
  return skyCol(rd);
}

@vertex fn vsFull(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fsTriReflect(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  if ((u32(u.feat.y) & 8u) == 0u) { return vec4f(0.0); }
  let xy = vec2i(frag.xy);
  let gn = textureLoad(gbNorm, xy, 0);
  if (gn.w <= 0.5) { return vec4f(0.0); }
  let gp = textureLoad(gbPos, xy, 0);
  let pi = i32(gp.w + 0.5);
  let M = mats[pi];
  if (M.emit_mir.w < 0.5) { return vec4f(0.0); }

  let p = gp.xyz;
  let n = normalize(gn.xyz);
  let rd = normalize(p - u.pos.xyz);
  let rDir = reflect(rd, n);
  let rOrig = p + n * 0.008;
  let h1 = traceTlasClosest(rOrig, rDir, pi);

  var reflCol = vec3f(0.0);
  if (h1.id >= 0 && mats[h1.id].emit_mir.w > 0.5) {
    let p2 = rOrig + rDir * h1.t;
    let rDir2 = reflect(rDir, h1.n);
    let h2 = traceTlasClosest(p2 + h1.n * 0.008, rDir2, h1.id);
    let c2 = shadeTriReflHit(p2 + h1.n * 0.008, rDir2, h2);
    let f2 = 0.72 + 0.28 * pow(1.0 - max(dot(-rDir, h1.n), 0.0), 5.0);
    reflCol = c2 * mats[h1.id].alb_r.rgb * f2 + shadeTriReflHit(rOrig, rDir, h1) * 0.12;
  } else {
    reflCol = shadeTriReflHit(rOrig, rDir, h1);
  }
  let fres = 0.75 + 0.25 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
  return vec4f(reflCol * M.alb_r.rgb * fres, 1.0);
}
`;

export const SHADERS_TRI_PARITY = {
  SHADER_MORPH_VERTS,
  SHADER_MORPH_REFIT,
  SHADER_TLAS_MORTON,
  SHADER_RADIX_SORT,
  SHADER_LBVH_BUILD,
  SHADER_LBVH_REFIT,
  SHADER_TRI_CULL_LOD,
  SHADER_TRI_SHADOW,
  SHADER_TRI_GBUF,
  SHADER_TRI_DIRECT,
  SHADER_TRI_EMITTED,
  SHADER_TRI_BODY_RAD,
  SHADER_TRI_REFLECT,
};

// ============================================================ Lazy WebGPU Engine Factory
export async function createTriParityEngine(host) {
  const {
    device, format, stamps, timeBatch, tsPass,
    SHAPE_NAMES, sampleMap, SUN_DIR, SOFT_AMP,
    ubo, physCnts, coarseBuf,
    getState, resetScene, ensureTargets, cameraBasis, writeMainUbo, copyGridMetaToUbo,
    encodePhysics, encodeGridSyncOnly, encodeDirect, encodeEmitted, encodeBounced, encodeReflectAndComp, encodePlainTri,
    slowRefPipe, getBaseRes, physMaps,
  } = host;

  const buf = (size, usage) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
  const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const mkBg = (pipe, arr) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: arr.map(([binding, r]) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
  });
  const roBuf = (binding, vis = GPUShaderStage.FRAGMENT) => ({ binding, visibility: vis, buffer: { type: 'read-only-storage' } });
  const uniBuf = (binding, vis = GPUShaderStage.FRAGMENT) => ({ binding, visibility: vis, buffer: {} });

  // Build CPU LOD meshes + 6 static 8-bin SAH BLASes + 1 morph template BLAS
  const meshData = buildLodMeshesAndBlas(SHAPE_NAMES, sampleMap);
  const TRI_SH_RES = 2048;

  // Static GPU resources
  const baseVertsBuf = buf(meshData.allBaseVerts.byteLength, ST);
  device.queue.writeBuffer(baseVertsBuf, 0, meshData.allBaseVerts);
  const lodIdxBufs = meshData.lods.map(l => {
    const b = buf(l.idx.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(b, 0, l.idx);
    return b;
  });
  const staticBlasNodesBuf = buf(meshData.staticNodesF32.byteLength, ST);
  device.queue.writeBuffer(staticBlasNodesBuf, 0, meshData.staticNodesF32);
  const staticBlasTrisBuf = buf(meshData.staticTrisF32.byteLength, ST);
  device.queue.writeBuffer(staticBlasTrisBuf, 0, meshData.staticTrisF32);
  const morphTplNodesBuf = buf(meshData.morphTplNodesU32.byteLength, ST);
  device.queue.writeBuffer(morphTplNodesBuf, 0, meshData.morphTplNodesU32);
  const morphTriUbo = buf(meshData.morphTriUniformU32.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(morphTriUbo, 0, meshData.morphTriUniformU32);

  // TriParityU: 5*16 + 3*16 + 12*16 = 320 bytes
  const triUbo = buf(320, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const shDrawUboLod1 = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(shDrawUboLod1, 0, new Uint32Array([meshData.lods[1].baseVertOffset, meshData.lods[1].nV, 0, 0]));
  const shDrawUboLod2 = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(shDrawUboLod2, 0, new Uint32Array([meshData.lods[2].baseVertOffset, meshData.lods[2].nV, 0, 0]));

  const lodCfgUbos = meshData.lods.map((l, li) => {
    const b = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(b, 0, new Uint32Array([li, l.baseVertOffset, l.nV, 0]));
    return b;
  });
  const radixUbos = Array.from({ length: 8 }, () => buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
  const refitCfgAB = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const refitCfgBA = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(refitCfgAB, 0, new Uint32Array([0, 1, 0, 0]));
  device.queue.writeBuffer(refitCfgBA, 0, new Uint32Array([1, 0, 0, 0]));

  const triShTex = device.createTexture({
    size: [TRI_SH_RES, TRI_SH_RES], format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const triShView = triShTex.createView();

  const staticBytes = meshData.allBaseVerts.byteLength + meshData.lods.reduce((s, l) => s + l.idx.byteLength, 0)
    + meshData.staticNodesF32.byteLength + meshData.staticTrisF32.byteLength
    + meshData.morphTplNodesU32.byteLength + meshData.morphTriUniformU32.byteLength
    + TRI_SH_RES * TRI_SH_RES * 4;

  // Explicit render bind group layouts
  const bglTriSh = device.createBindGroupLayout({
    entries: [uniBuf(0, GPUShaderStage.VERTEX), uniBuf(1, GPUShaderStage.VERTEX), roBuf(2, GPUShaderStage.VERTEX), roBuf(3, GPUShaderStage.VERTEX)],
  });
  const bglTriGbuf = device.createBindGroupLayout({
    entries: [
      uniBuf(0, GPUShaderStage.VERTEX), uniBuf(1, GPUShaderStage.VERTEX), uniBuf(2, GPUShaderStage.VERTEX),
      roBuf(3, GPUShaderStage.VERTEX), roBuf(4, GPUShaderStage.VERTEX), roBuf(5, GPUShaderStage.VERTEX),
      roBuf(6, GPUShaderStage.VERTEX), roBuf(7, GPUShaderStage.VERTEX),
    ],
  });
  const bglTriDirect = device.createBindGroupLayout({
    entries: [
      uniBuf(0), uniBuf(1),
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      roBuf(5),
    ],
  });
  const bglTriEmit = device.createBindGroupLayout({
    entries: [
      uniBuf(0), uniBuf(1), uniBuf(2), uniBuf(3),
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      roBuf(6), roBuf(7), roBuf(8), roBuf(9), roBuf(10), roBuf(11), roBuf(12), roBuf(13), roBuf(14),
    ],
  });
  const bglTriRefl = device.createBindGroupLayout({
    entries: [
      uniBuf(0), uniBuf(1), uniBuf(2), uniBuf(3),
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      roBuf(7), roBuf(8), roBuf(9), roBuf(10), roBuf(11), roBuf(12), roBuf(13), roBuf(14), roBuf(15),
    ],
  });

  // Compile all traditional parity pipelines lazily
  const radixMod = device.createShaderModule({ code: SHADER_RADIX_SORT });
  const lbvhBuildMod = device.createShaderModule({ code: SHADER_LBVH_BUILD });
  const lbvhRefitMod = device.createShaderModule({ code: SHADER_LBVH_REFIT });
  const cullMod = device.createShaderModule({ code: SHADER_TRI_CULL_LOD });
  const shMod = device.createShaderModule({ code: SHADER_TRI_SHADOW });
  const gbufMod = device.createShaderModule({ code: SHADER_TRI_GBUF });
  const dirMod = device.createShaderModule({ code: SHADER_TRI_DIRECT });
  const emitMod = device.createShaderModule({ code: SHADER_TRI_EMITTED });
  const radMod = device.createShaderModule({ code: SHADER_TRI_BODY_RAD });
  const reflMod = device.createShaderModule({ code: SHADER_TRI_REFLECT });

  const [
    morphVertsPipe, morphRefitPipe, tlasMortonPipe,
    radixCountPipe, radixScanBlkPipe, radixScanTopPipe, radixScanAddPipe, radixScatterPipe,
    lbvhInternalPipe, lbvhLeavesPipe,
    prepFrontierPipe, frontierStepPipe, frontierTailPipe,
    cullResetPipe, cullLodPipe, triBodyRadPipe,
    triShPipe, triGbufPipe, triDirPipe, triEmitPipe, triReflPipe,
  ] = await Promise.all([
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: SHADER_MORPH_VERTS }), entryPoint: 'csMorphVerts' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: SHADER_MORPH_REFIT }), entryPoint: 'csMorphRefit' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: SHADER_TLAS_MORTON }), entryPoint: 'csTlasMorton' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radixMod, entryPoint: 'csRadixCount' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radixMod, entryPoint: 'csRadixScanBlk' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radixMod, entryPoint: 'csRadixScanTop' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radixMod, entryPoint: 'csRadixScanAdd' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radixMod, entryPoint: 'csRadixScatter' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: lbvhBuildMod, entryPoint: 'csLbvhInternal' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: lbvhBuildMod, entryPoint: 'csLbvhLeaves' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: lbvhRefitMod, entryPoint: 'csPrepFrontier' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: lbvhRefitMod, entryPoint: 'csFrontierStep' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: lbvhRefitMod, entryPoint: 'csFrontierTail' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: cullMod, entryPoint: 'csCullReset' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: cullMod, entryPoint: 'csCullLod' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: radMod, entryPoint: 'csTriBodyRad' } }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bglTriSh] }),
      vertex: { module: shMod, entryPoint: 'vsTriShadow' },
      primitive: { cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true },
    }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bglTriGbuf] }),
      vertex: { module: gbufMod, entryPoint: 'vsTriGeom' },
      fragment: { module: gbufMod, entryPoint: 'fsTriGeom', targets: [{ format: 'rgba32float' }, { format: 'rgba16float' }] },
      primitive: { cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true },
    }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bglTriDirect] }),
      vertex: { module: dirMod, entryPoint: 'vsFull' },
      fragment: { module: dirMod, entryPoint: 'fsTriDirect', targets: [{ format: 'rgba16float' }] },
      primitive: { cullMode: 'none' },
    }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bglTriEmit] }),
      vertex: { module: emitMod, entryPoint: 'vsFull' },
      fragment: { module: emitMod, entryPoint: 'fsTriEmitted', targets: [{ format: 'rgba16float' }] },
      primitive: { cullMode: 'none' },
    }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bglTriRefl] }),
      vertex: { module: reflMod, entryPoint: 'vsFull' },
      fragment: { module: reflMod, entryPoint: 'fsTriReflect', targets: [{ format: 'rgba16float' }] },
      primitive: { cullMode: 'none' },
    }),
  ]);

  // Dynamic per-N buffers & bind groups
  let capN = 0, capM = 0, lastSceneVer = -1, lastPboRef = null, lastGbPosViewRef = null;
  let dynBufs = [], vramBreakdown = {};
  let morphIdsBuf, morphSlotOfBuf, morphVertsBuf, morphBlasBuf;
  let keysABuf, keysBBuf, valsABuf, valsBBuf, radixHistBuf, radixBlockSumsBuf;
  let tlasNodesBuf, tlasParentBuf, childDoneBuf, frontierABuf, frontierBBuf, frontierCntBuf, frontierIndBuf;
  let lodInstIdsBuf, drawIndBuf;

  let bgMorphVerts, bgMorphRefit, bgTlasMorton;
  let bgRadixCount = [], bgRadixScanBlk = [], bgRadixScanTop = [], bgRadixScanAdd = [], bgRadixScatter = [];
  let bgLbvhInternal, bgLbvhLeaves, bgPrepAB, bgPrepBA, bgStepAB, bgStepBA, bgTailAB;
  let bgCullReset, bgCullLod, bgTriBodyRad;
  let bgTriShLod1, bgTriShLod2, bgTriGbuf = [];
  let bgTriDirect, bgTriEmit, bgTriRefl;

  function ensureDynamic(st) {
    const reqN = Math.max(16, st.nBodies);
    const reqM = Math.max(1, st.nMorph);
    const needAlloc = reqN > capN || reqM > capM || !tlasNodesBuf;
    const needRebind = needAlloc || st.pbo !== lastPboRef || st.gbPosView !== lastGbPosViewRef;

    if (needAlloc) {
      dynBufs.forEach(b => b?.destroy());
      dynBufs = [];
      capN = reqN;
      capM = reqM;
      const track = (bytes, usage) => {
        const aligned = Math.max(16, Math.ceil(bytes / 4) * 4);
        const b = device.createBuffer({ size: aligned, usage });
        dynBufs.push(b);
        return b;
      };
      const maxNumBlocks = Math.ceil(capN / 256);
      const maxHistLen = 16 * maxNumBlocks;
      const maxScanBlocks = Math.max(256, Math.ceil(maxHistLen / 256));
      const maxTlasNodes = Math.max(2, 2 * capN - 1);

      const mVertBytes = capM * meshData.morphVertCount * 16;
      const mBlasBytes = capM * meshData.morphNodeCount * 32;
      const tlasBytes = maxTlasNodes * 32;
      const radixBytes = capN * 16 + maxHistLen * 4 + maxScanBlocks * 4;
      const tlasAuxBytes = maxTlasNodes * 4 + capN * 12 + 32;
      const cullBytes = capN * 12 + 64;

      morphIdsBuf = track(capM * 4, ST);
      morphSlotOfBuf = track(capN * 4, ST);
      morphVertsBuf = track(mVertBytes, GPUBufferUsage.STORAGE);
      morphBlasBuf = track(mBlasBytes, GPUBufferUsage.STORAGE);

      keysABuf = track(capN * 4, GPUBufferUsage.STORAGE);
      keysBBuf = track(capN * 4, GPUBufferUsage.STORAGE);
      valsABuf = track(capN * 4, GPUBufferUsage.STORAGE);
      valsBBuf = track(capN * 4, GPUBufferUsage.STORAGE);
      radixHistBuf = track(maxHistLen * 4, GPUBufferUsage.STORAGE);
      radixBlockSumsBuf = track(maxScanBlocks * 4, GPUBufferUsage.STORAGE);

      tlasNodesBuf = track(tlasBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      tlasParentBuf = track(maxTlasNodes * 4, GPUBufferUsage.STORAGE);
      childDoneBuf = track(capN * 4, GPUBufferUsage.STORAGE);
      frontierABuf = track(capN * 4, GPUBufferUsage.STORAGE);
      frontierBBuf = track(capN * 4, GPUBufferUsage.STORAGE);
      frontierCntBuf = track(16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      frontierIndBuf = track(32, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);

      lodInstIdsBuf = track(capN * 12, GPUBufferUsage.STORAGE);
      drawIndBuf = track(64, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);

      const dynBytes = mVertBytes + mBlasBytes + tlasBytes + radixBytes + tlasAuxBytes + cullBytes + capM * 4 + capN * 4;
      vramBreakdown = {
        staticLodAndBlasMB: +((staticBytes - TRI_SH_RES * TRI_SH_RES * 4) / 1048576).toFixed(2),
        shadowMap2048MB: +((TRI_SH_RES * TRI_SH_RES * 4) / 1048576).toFixed(2),
        morphVertsMB: +(mVertBytes / 1048576).toFixed(2),
        morphBlasMB: +(mBlasBytes / 1048576).toFixed(2),
        tlasNodesMB: +(tlasBytes / 1048576).toFixed(2),
        tlasRadixAndAuxMB: +((radixBytes + tlasAuxBytes) / 1048576).toFixed(2),
        cullIndirectMB: +(cullBytes / 1048576).toFixed(2),
        triExtraTotalMB: +((staticBytes + dynBytes) / 1048576).toFixed(1),
      };
    }

    if (needRebind) {
      lastPboRef = st.pbo;
      lastGbPosViewRef = st.gbPosView;
      bgMorphVerts = mkBg(morphVertsPipe, [[0, triUbo], [1, st.pbo], [2, morphIdsBuf], [3, baseVertsBuf], [4, morphVertsBuf]]);
      bgMorphRefit = mkBg(morphRefitPipe, [[0, triUbo], [1, morphTriUbo], [2, morphVertsBuf], [3, morphTplNodesBuf], [4, morphBlasBuf]]);
      bgTlasMorton = mkBg(tlasMortonPipe, [[0, ubo], [1, st.pbo], [2, physCnts], [3, keysABuf], [4, valsABuf]]);

      bgRadixCount = []; bgRadixScanBlk = []; bgRadixScanTop = []; bgRadixScanAdd = []; bgRadixScatter = [];
      for (let p = 0; p < 8; p++) {
        const even = (p & 1) === 0;
        const kIn = even ? keysABuf : keysBBuf, vIn = even ? valsABuf : valsBBuf;
        const kOut = even ? keysBBuf : keysABuf, vOut = even ? valsBBuf : valsABuf;
        bgRadixCount.push(mkBg(radixCountPipe, [[0, radixUbos[p]], [1, kIn], [3, radixHistBuf]]));
        bgRadixScanBlk.push(mkBg(radixScanBlkPipe, [[0, radixUbos[p]], [3, radixHistBuf], [4, radixBlockSumsBuf]]));
        bgRadixScanTop.push(mkBg(radixScanTopPipe, [[0, radixUbos[p]], [4, radixBlockSumsBuf]]));
        bgRadixScanAdd.push(mkBg(radixScanAddPipe, [[0, radixUbos[p]], [3, radixHistBuf], [4, radixBlockSumsBuf]]));
        bgRadixScatter.push(mkBg(radixScatterPipe, [[0, radixUbos[p]], [1, kIn], [2, vIn], [3, radixHistBuf], [5, kOut], [6, vOut]]));
      }

      bgLbvhInternal = mkBg(lbvhInternalPipe, [[0, triUbo], [1, keysABuf], [6, tlasNodesBuf], [7, tlasParentBuf], [8, childDoneBuf]]);
      bgLbvhLeaves = mkBg(lbvhLeavesPipe, [[0, triUbo], [2, valsABuf], [3, st.pbo], [4, morphSlotOfBuf], [5, morphBlasBuf], [6, tlasNodesBuf], [7, tlasParentBuf], [8, childDoneBuf], [9, frontierABuf], [10, frontierCntBuf]]);
      bgPrepAB = mkBg(prepFrontierPipe, [[0, refitCfgAB], [6, frontierCntBuf], [7, frontierIndBuf]]);
      bgPrepBA = mkBg(prepFrontierPipe, [[0, refitCfgBA], [6, frontierCntBuf], [7, frontierIndBuf]]);
      bgStepAB = mkBg(frontierStepPipe, [[0, refitCfgAB], [1, tlasNodesBuf], [2, tlasParentBuf], [3, childDoneBuf], [4, frontierABuf], [5, frontierBBuf], [6, frontierCntBuf]]);
      bgStepBA = mkBg(frontierStepPipe, [[0, refitCfgBA], [1, tlasNodesBuf], [2, tlasParentBuf], [3, childDoneBuf], [4, frontierBBuf], [5, frontierABuf], [6, frontierCntBuf]]);
      bgTailAB = mkBg(frontierTailPipe, [[0, refitCfgAB], [1, tlasNodesBuf], [2, tlasParentBuf], [3, childDoneBuf], [4, frontierABuf], [5, frontierBBuf], [6, frontierCntBuf]]);

      bgCullReset = mkBg(cullResetPipe, [[4, drawIndBuf]]);
      bgCullLod = mkBg(cullLodPipe, [[0, ubo], [1, triUbo], [2, st.pbo], [3, lodInstIdsBuf], [4, drawIndBuf]]);
      bgTriBodyRad = mkBg(triBodyRadPipe, [[0, ubo], [1, triUbo], [2, triShView], [3, st.pbo], [4, st.matBuf], [5, st.emitCellsBuf], [6, st.emitGridBuf], [7, st.bodyRadBuf]]);

      bgTriShLod1 = device.createBindGroup({
        layout: bglTriSh,
        entries: [{ binding: 0, resource: { buffer: triUbo } }, { binding: 1, resource: { buffer: shDrawUboLod1 } }, { binding: 2, resource: { buffer: st.pbo } }, { binding: 3, resource: { buffer: baseVertsBuf } }],
      });
      bgTriShLod2 = device.createBindGroup({
        layout: bglTriSh,
        entries: [{ binding: 0, resource: { buffer: triUbo } }, { binding: 1, resource: { buffer: shDrawUboLod2 } }, { binding: 2, resource: { buffer: st.pbo } }, { binding: 3, resource: { buffer: baseVertsBuf } }],
      });
      bgTriGbuf = lodCfgUbos.map(lUbo => device.createBindGroup({
        layout: bglTriGbuf,
        entries: [
          { binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: { buffer: triUbo } }, { binding: 2, resource: { buffer: lUbo } },
          { binding: 3, resource: { buffer: st.pbo } }, { binding: 4, resource: { buffer: lodInstIdsBuf } },
          { binding: 5, resource: { buffer: baseVertsBuf } }, { binding: 6, resource: { buffer: morphSlotOfBuf } }, { binding: 7, resource: { buffer: morphVertsBuf } },
        ],
      }));

      if (st.gbPosView && st.gbNormView) {
        bgTriDirect = device.createBindGroup({
          layout: bglTriDirect,
          entries: [
            { binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: { buffer: triUbo } },
            { binding: 2, resource: st.gbPosView }, { binding: 3, resource: st.gbNormView },
            { binding: 4, resource: triShView }, { binding: 5, resource: { buffer: st.matBuf } },
          ],
        });
        bgTriEmit = device.createBindGroup({
          layout: bglTriEmit,
          entries: [
            { binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: { buffer: triUbo } },
            { binding: 2, resource: { buffer: coarseBuf } }, { binding: 3, resource: { buffer: morphTriUbo } },
            { binding: 4, resource: st.gbPosView }, { binding: 5, resource: st.gbNormView },
            { binding: 6, resource: { buffer: st.pbo } }, { binding: 7, resource: { buffer: st.matBuf } },
            { binding: 8, resource: { buffer: tlasNodesBuf } }, { binding: 9, resource: { buffer: staticBlasNodesBuf } },
            { binding: 10, resource: { buffer: staticBlasTrisBuf } }, { binding: 11, resource: { buffer: morphBlasBuf } },
            { binding: 12, resource: { buffer: morphVertsBuf } }, { binding: 13, resource: { buffer: st.emitGridBuf } },
            { binding: 14, resource: { buffer: st.emitCellsBuf } },
          ],
        });
        bgTriRefl = device.createBindGroup({
          layout: bglTriRefl,
          entries: [
            { binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: { buffer: triUbo } },
            { binding: 2, resource: { buffer: coarseBuf } }, { binding: 3, resource: { buffer: morphTriUbo } },
            { binding: 4, resource: st.gbPosView }, { binding: 5, resource: st.gbNormView }, { binding: 6, resource: triShView },
            { binding: 7, resource: { buffer: st.pbo } }, { binding: 8, resource: { buffer: st.matBuf } },
            { binding: 9, resource: { buffer: tlasNodesBuf } }, { binding: 10, resource: { buffer: staticBlasNodesBuf } },
            { binding: 11, resource: { buffer: staticBlasTrisBuf } }, { binding: 12, resource: { buffer: morphBlasBuf } },
            { binding: 13, resource: { buffer: morphVertsBuf } }, { binding: 14, resource: { buffer: st.emitGridBuf } },
            { binding: 15, resource: { buffer: st.emitCellsBuf } },
          ],
        });
      }
    }

    // Upload morph index tables whenever the scene resets
    if (st.sceneVersion !== lastSceneVer) {
      lastSceneVer = st.sceneVersion;
      if (st.lastMorphIds && st.lastMorphIds.length > 0) {
        device.queue.writeBuffer(morphIdsBuf, 0, st.lastMorphIds);
      }
      if (st.lastMorphSlotOf && st.lastMorphSlotOf.length >= st.nBodies) {
        device.queue.writeBuffer(morphSlotOfBuf, 0, st.lastMorphSlotOf.subarray(0, st.nBodies));
      }
    }
  }

  function writeTriUbo(st, shOn) {
    const [lx, ly, lz] = SUN_DIR;
    const ax = Math.abs(lx) > 0.7 ? 0 : 1, ay = Math.abs(lx) > 0.7 ? 1 : 0;
    let ux = -lz * ay, uy = lz * ax, uz = lx * ay - ly * ax;
    const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
    const vx = ly * uz - lz * uy, vy = lz * ux - lx * uz, vz = lx * uy - ly * ux;

    // Fit tight ortho shadow box around arena [-H-0.6 .. H+0.6] x [0 .. maxY] x [-H-0.6 .. H+0.6]
    const H = st.HALF + 0.65;
    const maxY = Math.min(10.0, Math.max(5.5, st.HALF * 0.25 + 3.0));
    let uMin = 1e9, uMax = -1e9, vMin = 1e9, vMax = -1e9, zMin = 1e9, zMax = -1e9;
    for (const sx of [-H, H]) for (const sy of [0, maxY]) for (const sz of [-H, H]) {
      const pu = sx * ux + sy * uy + sz * uz;
      const pv = sx * vx + sy * vy + sz * vz;
      const pz = sx * lx + sy * ly + sz * lz;
      if (pu < uMin) uMin = pu; if (pu > uMax) uMax = pu;
      if (pv < vMin) vMin = pv; if (pv > vMax) vMax = pv;
      if (pz < zMin) zMin = pz; if (pz > zMax) zMax = pz;
    }
    const uSpan = Math.max(uMax - uMin, 1.0);
    const vSpan = Math.max(vMax - vMin, 1.0);
    const zSpan = Math.max(zMax - zMin + 1.0, 2.0);
    const texelWorld = Math.max(uSpan, vSpan) / TRI_SH_RES;

    const uF32 = new Float32Array(80);
    const uU32 = new Uint32Array(uF32.buffer);
    uF32.set([
      ux, uy, uz, 1 / uSpan,
      vx, vy, vz, 1 / vSpan,
      lx, ly, lz, 1 / zSpan,
      uMin, vMin, zMax + 0.5, zSpan,
      TRI_SH_RES, texelWorld, SOFT_AMP, shOn ? 1 : 0,
    ], 0);
    uU32.set([
      meshData.lods[0].baseVertOffset, meshData.lods[1].baseVertOffset, meshData.lods[2].baseVertOffset, st.nBodies,
      meshData.lods[0].nV, meshData.lods[1].nV, meshData.lods[2].nV, st.nMorph,
      meshData.morphNodeCount, meshData.morphVertCount, meshData.morphTriCount, st.nBodies <= 1 ? 1 : 0,
    ], 20);
    uF32.set(meshData.staticShapeMeta, 32);
    device.queue.writeBuffer(triUbo, 0, uF32);

    const numBlocks = Math.ceil(st.nBodies / 256);
    const histLen = 16 * numBlocks;
    for (let p = 0; p < 8; p++) {
      device.queue.writeBuffer(radixUbos[p], 0, new Uint32Array([st.nBodies, p * 4, numBlocks, histLen]));
    }
  }

  // ---- Pass A: Real per-frame GPU vertex morph + BLAS AABB refit ----
  function encodeMorphUpdate(enc, qi0 = -1, qi1 = -1) {
    const st = getState();
    ensureDynamic(st);
    const cp = enc.beginComputePass(tsPass(qi0, qi1));
    if (st.nMorph > 0) {
      cp.setPipeline(morphVertsPipe); cp.setBindGroup(0, bgMorphVerts);
      cp.dispatchWorkgroups(Math.ceil(st.nMorph / 64), meshData.morphVertCount);
      cp.setPipeline(morphRefitPipe); cp.setBindGroup(0, bgMorphRefit);
      cp.dispatchWorkgroups(Math.ceil(st.nMorph / 64));
    }
    cp.end();
  }

  // ---- Pass B: Per-frame GPU Morton LBVH TLAS rebuild (radix sort + Karras + spec-compliant frontier refit) ----
  function encodeTlasBuild(enc, qi0 = -1, qi1 = -1) {
    const st = getState();
    ensureDynamic(st);
    const n = st.nBodies;
    const numBlocks = Math.ceil(n / 256);
    const histLen = 16 * numBlocks;
    const scanBlocks = Math.ceil(histLen / 256);
    const wgN = Math.ceil(n / 64);

    enc.clearBuffer(frontierCntBuf, 0, 16);
    const cp = enc.beginComputePass(tsPass(qi0, qi1));
    // 1. 30-bit Morton codes
    cp.setPipeline(tlasMortonPipe); cp.setBindGroup(0, bgTlasMorton); cp.dispatchWorkgroups(wgN);
    // 2. 8-pass 4-bit GPU Radix Sort (30 bits -> sorted keysA / valsA)
    for (let p = 0; p < 8; p++) {
      cp.setPipeline(radixCountPipe);   cp.setBindGroup(0, bgRadixCount[p]);   cp.dispatchWorkgroups(numBlocks);
      cp.setPipeline(radixScanBlkPipe); cp.setBindGroup(0, bgRadixScanBlk[p]); cp.dispatchWorkgroups(scanBlocks);
      cp.setPipeline(radixScanTopPipe); cp.setBindGroup(0, bgRadixScanTop[p]); cp.dispatchWorkgroups(1);
      cp.setPipeline(radixScanAddPipe); cp.setBindGroup(0, bgRadixScanAdd[p]); cp.dispatchWorkgroups(scanBlocks);
      cp.setPipeline(radixScatterPipe); cp.setBindGroup(0, bgRadixScatter[p]); cp.dispatchWorkgroups(numBlocks);
    }
    // 3. Karras parallel internal node construction + leaf AABB init + initial frontier
    if (n > 1) {
      cp.setPipeline(lbvhInternalPipe); cp.setBindGroup(0, bgLbvhInternal); cp.dispatchWorkgroups(Math.ceil((n - 1) / 64));
    }
    cp.setPipeline(lbvhLeavesPipe); cp.setBindGroup(0, bgLbvhLeaves); cp.dispatchWorkgroups(wgN);
    // 4. 20 ping-pong indirect parallel frontier refit steps (separate frontierCntBuf & frontierIndBuf for WebGPU scope rules) + 1 tail
    if (n > 1) {
      for (let lvl = 0; lvl < 20; lvl++) {
        const ab = (lvl & 1) === 0;
        cp.setPipeline(prepFrontierPipe); cp.setBindGroup(0, ab ? bgPrepAB : bgPrepBA); cp.dispatchWorkgroups(1);
        cp.setPipeline(frontierStepPipe); cp.setBindGroup(0, ab ? bgStepAB : bgStepBA);
        cp.dispatchWorkgroupsIndirect(frontierIndBuf, ab ? 0 : 16);
      }
      // After 20 steps (even), remaining frontier is in slot 0 (frontierABuf)
      cp.setPipeline(frontierTailPipe); cp.setBindGroup(0, bgTailAB); cp.dispatchWorkgroups(1);
    }
    cp.end();
  }

  // ---- Pass C: Combined Morph+TLAS rebuild (for single timestamp pair) ----
  function encodeMorphAndTlas(enc, qi0 = -1, qi1 = -1) {
    const st = getState();
    ensureDynamic(st);
    const n = st.nBodies;
    const numBlocks = Math.ceil(n / 256);
    const histLen = 16 * numBlocks;
    const scanBlocks = Math.ceil(histLen / 256);
    const wgN = Math.ceil(n / 64);

    enc.clearBuffer(frontierCntBuf, 0, 16);
    const cp = enc.beginComputePass(tsPass(qi0, qi1));
    if (st.nMorph > 0) {
      cp.setPipeline(morphVertsPipe); cp.setBindGroup(0, bgMorphVerts);
      cp.dispatchWorkgroups(Math.ceil(st.nMorph / 64), meshData.morphVertCount);
      cp.setPipeline(morphRefitPipe); cp.setBindGroup(0, bgMorphRefit);
      cp.dispatchWorkgroups(Math.ceil(st.nMorph / 64));
    }
    cp.setPipeline(tlasMortonPipe); cp.setBindGroup(0, bgTlasMorton); cp.dispatchWorkgroups(wgN);
    for (let p = 0; p < 8; p++) {
      cp.setPipeline(radixCountPipe);   cp.setBindGroup(0, bgRadixCount[p]);   cp.dispatchWorkgroups(numBlocks);
      cp.setPipeline(radixScanBlkPipe); cp.setBindGroup(0, bgRadixScanBlk[p]); cp.dispatchWorkgroups(scanBlocks);
      cp.setPipeline(radixScanTopPipe); cp.setBindGroup(0, bgRadixScanTop[p]); cp.dispatchWorkgroups(1);
      cp.setPipeline(radixScanAddPipe); cp.setBindGroup(0, bgRadixScanAdd[p]); cp.dispatchWorkgroups(scanBlocks);
      cp.setPipeline(radixScatterPipe); cp.setBindGroup(0, bgRadixScatter[p]); cp.dispatchWorkgroups(numBlocks);
    }
    if (n > 1) {
      cp.setPipeline(lbvhInternalPipe); cp.setBindGroup(0, bgLbvhInternal); cp.dispatchWorkgroups(Math.ceil((n - 1) / 64));
    }
    cp.setPipeline(lbvhLeavesPipe); cp.setBindGroup(0, bgLbvhLeaves); cp.dispatchWorkgroups(wgN);
    if (n > 1) {
      for (let lvl = 0; lvl < 20; lvl++) {
        const ab = (lvl & 1) === 0;
        cp.setPipeline(prepFrontierPipe); cp.setBindGroup(0, ab ? bgPrepAB : bgPrepBA); cp.dispatchWorkgroups(1);
        cp.setPipeline(frontierStepPipe); cp.setBindGroup(0, ab ? bgStepAB : bgStepBA);
        cp.dispatchWorkgroupsIndirect(frontierIndBuf, ab ? 0 : 16);
      }
      cp.setPipeline(frontierTailPipe); cp.setBindGroup(0, bgTailAB); cp.dispatchWorkgroups(1);
    }
    cp.end();
  }

  // ---- Pass D: GPU Frustum Cull + 3-LOD Indirect G-Buffer + 2048^2 Shadow Map + PCSS Direct Shade ----
  function encodeCullAndDirect(enc, w, h, shOn, qi0 = -1, qi1 = -1) {
    const st = getState();
    ensureDynamic(st);
    copyGridMetaToUbo(enc);
    const wgN = Math.ceil(st.nBodies / 64);

    const cullPass = enc.beginComputePass(tsPass(qi0, -1));
    cullPass.setPipeline(cullResetPipe); cullPass.setBindGroup(0, bgCullReset); cullPass.dispatchWorkgroups(1);
    cullPass.setPipeline(cullLodPipe);   cullPass.setBindGroup(0, bgCullLod);   cullPass.dispatchWorkgroups(wgN);
    cullPass.end();

    if (shOn) {
      const useLod2Sh = st.nBodies > 16384;
      const shPass = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: triShView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      shPass.setPipeline(triShPipe);
      shPass.setBindGroup(0, useLod2Sh ? bgTriShLod2 : bgTriShLod1);
      shPass.setIndexBuffer(useLod2Sh ? lodIdxBufs[2] : lodIdxBufs[1], 'uint32');
      shPass.drawIndexed((useLod2Sh ? meshData.lods[2].nF : meshData.lods[1].nF) * 3, st.nBodies);
      shPass.end();
    }

    const gPass = enc.beginRenderPass({
      colorAttachments: [
        { view: st.gbPosView, clearValue: { r: 0, g: 0, b: 0, a: -1 }, loadOp: 'clear', storeOp: 'store' },
        { view: st.gbNormView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: st.depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    gPass.setPipeline(triGbufPipe);
    for (let li = 0; li < 3; li++) {
      gPass.setBindGroup(0, bgTriGbuf[li]);
      gPass.setIndexBuffer(lodIdxBufs[li], 'uint32');
      gPass.drawIndexedIndirect(drawIndBuf, li * 20);
    }
    gPass.end();

    const dPass = enc.beginRenderPass({
      colorAttachments: [{ view: st.directView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...tsPass(-1, qi1),
    });
    dPass.setPipeline(triDirPipe); dPass.setBindGroup(0, bgTriDirect); dPass.draw(3);
    dPass.end();
  }

  // ---- Pass E: 1,024 Glowing Emitters Shadowed via 2-Level BVH ----
  function encodeTriEmitted(enc, qi0 = -1, qi1 = -1) {
    const st = getState();
    const p = enc.beginRenderPass({
      colorAttachments: [{ view: st.emitView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...tsPass(qi0, qi1),
    });
    p.setPipeline(triEmitPipe); p.setBindGroup(0, bgTriEmit); p.draw(3);
    p.end();
  }

  // ---- Pass F: Bounced Color Bleed (uses 2048^2 shadow map for bodyRad + shared broad-phase grid) ----
  function encodeTriBounced(enc, qi0 = -1, qi1 = -1) {
    const st = getState();
    const cp = enc.beginComputePass(tsPass(qi0, -1));
    cp.setPipeline(triBodyRadPipe); cp.setBindGroup(0, bgTriBodyRad);
    cp.dispatchWorkgroups(Math.ceil(st.nBodies / 64));
    cp.end();
    const p = enc.beginRenderPass({
      colorAttachments: [{ view: st.bounceView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...tsPass(-1, qi1),
    });
    p.setPipeline(st.bouncePipe); p.setBindGroup(0, st.bgBounce); p.draw(3);
    p.end();
  }

  // ---- Pass G: 1-2 Bounce Mirror Reflections via 2-Level BVH + ACES Composite ----
  function encodeTriReflectAndComp(enc, outView, useRgba8 = false, qi0 = -1, qi1 = -1) {
    const st = getState();
    const rPass = enc.beginRenderPass({
      colorAttachments: [{ view: st.reflView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...tsPass(qi0, -1),
    });
    rPass.setPipeline(triReflPipe); rPass.setBindGroup(0, bgTriRefl); rPass.draw(3);
    rPass.end();
    const cPass = enc.beginRenderPass({
      colorAttachments: [{ view: outView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      ...tsPass(-1, qi1),
    });
    cPass.setPipeline(useRgba8 ? st.compRgbaPipe : st.compPipe); cPass.setBindGroup(0, st.bgComp); cPass.draw(3);
    cPass.end();
  }

  // ---- Full live frame encoder (called when ?view=triParity or dropdown selected) ----
  function encodeLiveFrame(enc, outView, w, h, shOn, useRgba8 = false) {
    const st = getState();
    ensureDynamic(st);
    writeTriUbo(st, shOn);
    encodeMorphAndTlas(enc);
    encodeCullAndDirect(enc, w, h, shOn);
    encodeTriEmitted(enc);
    encodeTriBounced(enc);
    encodeTriReflectAndComp(enc, outView, useRgba8);
  }

  async function readCullStats() {
    const st = getState();
    const rd = buf(64, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(drawIndBuf, 0, rd, 0, 64);
    device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const a = new Uint32Array(rd.getMappedRange().slice(0));
    rd.unmap(); rd.destroy();
    const lod0 = a[1], lod1 = a[6], lod2 = a[11];
    const visible = lod0 + lod1 + lod2;
    const culled = Math.max(0, st.nBodies - visible);
    const drawnTris = lod0 * 320 + lod1 * 80 + lod2 * 20;
    const rawUnlodTris = st.nBodies * 320;
    return {
      nBodies: st.nBodies, lod0, lod1, lod2, visible, culled,
      culledPct: +(culled * 100 / Math.max(st.nBodies, 1)).toFixed(1),
      drawnTris, rawUnlodTris,
      triReductionX: +(rawUnlodTris / Math.max(drawnTris, 1)).toFixed(2),
    };
  }

  // ---- Dual Accuracy Check: BOTH Support Maps AND Traditional Tri+BVH+LOD vs SAME 64-Ray Ground Truth ----
  async function runTriParityAccuracy(cnt = 16384, w = 1280, h = 800, samples = 64, stride = 4, onProg = null) {
    resetScene(cnt, 42, { mix: 'balls', morph: 'some', lights: 1024, grid: 'auto' });
    const warmFrames = cnt >= 16384 ? 60 : 100;
    for (let f = 0; f < warmFrames; f++) {
      const enc = device.createCommandEncoder();
      encodePhysics(enc, 2, 3.8);
      device.queue.submit([enc.finish()]);
    }
    ensureTargets(w, h);
    const st = getState();
    ensureDynamic(st);
    writeMainUbo(w, h, 15, true, 0);
    writeTriUbo(st, true);

    // 1. Render Support Maps full-lighting RGBA8 (also populates exact support-map G-buffer for 64-ray slow ref!)
    const smTex = device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const triTex = device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    {
      const enc = device.createCommandEncoder();
      encodeDirect(enc, w, h, true);
      encodeEmitted(enc);
      encodeBounced(enc);
      encodeReflectAndComp(enc, smTex.createView(), true);
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();

    // 2. Evaluate the EXACT SAME 64-ray brute-force slow reference from the exact support-map G-buffer!
    const rw = Math.floor(w / stride), rh = Math.floor(h / stride), nPix = rw * rh;
    const refUbo = buf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const accEB0 = buf(nPix * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const accEB1 = buf(nPix * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const accRf = buf(nPix * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const accDir = buf(nPix * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const bgSlowRef = mkBg(slowRefPipe, [
      [0, ubo], [1, st.pbo], ...physMaps(3), [4, st.gbPosView], [5, st.gbNormView],
      [6, st.matBuf], [7, st.emitGridBuf], [8, refUbo], [9, accEB0], [10, accEB1], [11, accRf], [12, accDir],
    ]);
    const wgX = Math.ceil(rw / 8);
    const stripRows = cnt >= 16384 ? 24 : cnt >= 4096 ? 64 : rh;
    for (let y0 = 0; y0 < rh; y0 += stripRows) {
      const yCnt = Math.min(stripRows, rh - y0);
      if (onProg) onProg(`triParity acc ${cnt} (${rw}x${rh}): slowRef direct+refl ${y0}/${rh}…`);
      device.queue.writeBuffer(refUbo, 0, new Uint32Array([0, 0, samples, rw, rh, stride, 1, y0]));
      const enc = device.createCommandEncoder();
      const cp = enc.beginComputePass();
      cp.setPipeline(slowRefPipe); cp.setBindGroup(0, bgSlowRef); cp.dispatchWorkgroups(wgX, Math.ceil(yCnt / 8));
      cp.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const chunk = cnt >= 16384 ? 1 : cnt >= 4096 ? 2 : 4;
    const mcStripRows = cnt >= 16384 ? 64 : rh;
    for (let s = 0; s < samples; s += chunk) {
      const sc = Math.min(chunk, samples - s);
      if (onProg) onProg(`triParity acc ${cnt} (${rw}x${rh}): slowRef ${s}/${samples} rays…`);
      for (let y0 = 0; y0 < rh; y0 += mcStripRows) {
        const yCnt = Math.min(mcStripRows, rh - y0);
        device.queue.writeBuffer(refUbo, 0, new Uint32Array([s, sc, samples, rw, rh, stride, 2, y0]));
        const enc = device.createCommandEncoder();
        const cp = enc.beginComputePass();
        cp.setPipeline(slowRefPipe); cp.setBindGroup(0, bgSlowRef); cp.dispatchWorkgroups(wgX, Math.ceil(yCnt / 8));
        cp.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
    }

    // Readback exact G-buffer IDs BEFORE Traditional Triangles overwrites gbPos/gbNorm!
    const bpr = Math.ceil((w * 4) / 256) * 256;
    const gbBpr = Math.ceil((w * 16) / 256) * 256;
    const gbRead = buf(gbBpr * h, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    {
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: st.gbPos }, { buffer: gbRead, bytesPerRow: gbBpr }, [w, h]);
      device.queue.submit([enc.finish()]);
    }
    await gbRead.mapAsync(GPUMapMode.READ);
    const gbF32 = new Float32Array(gbRead.getMappedRange().slice(0));
    gbRead.unmap(); gbRead.destroy();

    // 3. Render Traditional Triangles + 2-Level BVH + LOD on the EXACT SAME frozen physics frame!
    if (onProg) onProg(`triParity acc ${cnt}: rendering Traditional Triangles+BVH+LOD…`);
    {
      const enc = device.createCommandEncoder();
      encodeLiveFrame(enc, triTex.createView(), w, h, true, true);
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const cullStats = await readCullStats();
    const tlasCheck = await verifyTlas();

    // 4. Readback both rendered images + Traditional G-buffer IDs + slowRef accumulators
    const smRead = buf(bpr * h, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const triRead = buf(bpr * h, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const triGbRead = buf(gbBpr * h, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const dirRead = buf(nPix * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const eb0Read = buf(nPix * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const eb1Read = buf(nPix * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const rfRead = buf(nPix * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    {
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: smTex }, { buffer: smRead, bytesPerRow: bpr }, [w, h]);
      enc.copyTextureToBuffer({ texture: triTex }, { buffer: triRead, bytesPerRow: bpr }, [w, h]);
      enc.copyTextureToBuffer({ texture: st.gbPos }, { buffer: triGbRead, bytesPerRow: gbBpr }, [w, h]);
      enc.copyBufferToBuffer(accDir, 0, dirRead, 0, nPix * 16);
      enc.copyBufferToBuffer(accEB0, 0, eb0Read, 0, nPix * 16);
      enc.copyBufferToBuffer(accEB1, 0, eb1Read, 0, nPix * 16);
      enc.copyBufferToBuffer(accRf, 0, rfRead, 0, nPix * 16);
      device.queue.submit([enc.finish()]);
    }
    await Promise.all([smRead, triRead, triGbRead, dirRead, eb0Read, eb1Read, rfRead].map(b => b.mapAsync(GPUMapMode.READ)));
    const smU8 = new Uint8Array(smRead.getMappedRange().slice(0));
    const triU8 = new Uint8Array(triRead.getMappedRange().slice(0));
    const triGbF32 = new Float32Array(triGbRead.getMappedRange().slice(0));
    const dirF32 = new Float32Array(dirRead.getMappedRange().slice(0));
    const eb0F32 = new Float32Array(eb0Read.getMappedRange().slice(0));
    const eb1F32 = new Float32Array(eb1Read.getMappedRange().slice(0));
    const rfF32 = new Float32Array(rfRead.getMappedRange().slice(0));
    [smRead, triRead, triGbRead, dirRead, eb0Read, eb1Read, rfRead].forEach(b => { b.unmap(); b.destroy(); });
    [smTex, triTex, refUbo, accEB0, accEB1, accRf, accDir].forEach(x => x.destroy());

    const tonemap = c => {
      const x = Math.max(c, 0);
      const m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
      return Math.pow(Math.max(0, Math.min(1, m)), 1 / 2.2);
    };
    const mkBuckets = () => ({ all: { se: 0, n: 0 }, matte: { se: 0, n: 0 }, mirror: { se: 0, n: 0 }, emitter: { se: 0, n: 0 }, floor: { se: 0, n: 0 }, sky: { se: 0, n: 0 } });
    const bSM = mkBuckets(), bTri = mkBuckets(), bTriInterior = mkBuckets(), bSplit = mkBuckets(), bDiff = mkBuckets();
    let silhouetteDiffCount = 0;
    const errsSM = new Float32Array(nPix), errsTri = new Float32Array(nPix);
    const gbStrideF = gbBpr / 4;
    const { aspect, tan, back, right, up } = cameraBasis(w, h);
    const matTypes = st.lastMatTypes;

    for (let gy = 0; gy < rh; gy++) {
      const fy = gy * stride, rtRow = fy * bpr, gbRow = fy * gbStrideF;
      for (let gx = 0; gx < rw; gx++) {
        const fx = gx * stride, pix = gy * rw + gx, p4 = pix * 4;
        const rSM = smU8[rtRow + fx * 4] / 255, gSM = smU8[rtRow + fx * 4 + 1] / 255, bSMv = smU8[rtRow + fx * 4 + 2] / 255;
        const rTr = triU8[rtRow + fx * 4] / 255, gTr = triU8[rtRow + fx * 4 + 1] / 255, bTrv = triU8[rtRow + fx * 4 + 2] / 255;

        const ebR = 0.5 * (eb0F32[p4] + eb1F32[p4]);
        const ebG = 0.5 * (eb0F32[p4 + 1] + eb1F32[p4 + 1]);
        const ebB = 0.5 * (eb0F32[p4 + 2] + eb1F32[p4 + 2]);
        const rRef = tonemap(dirF32[p4] + ebR + rfF32[p4]);
        const gRef = tonemap(dirF32[p4 + 1] + ebG + rfF32[p4 + 1]);
        const bRef = tonemap(dirF32[p4 + 2] + ebB + rfF32[p4 + 2]);

        const mseSM = ((rSM - rRef) ** 2 + (gSM - gRef) ** 2 + (bSMv - bRef) ** 2) / 3;
        const mseTr = ((rTr - rRef) ** 2 + (gTr - gRef) ** 2 + (bTrv - bRef) ** 2) / 3;
        const mseDf = ((rSM - rTr) ** 2 + (gSM - gTr) ** 2 + (bSMv - bTrv) ** 2) / 3;
        errsSM[pix] = Math.sqrt(mseSM);
        errsTri[pix] = Math.sqrt(mseTr);

        const sr = tonemap(dirF32[p4] + eb0F32[p4] + rfF32[p4]) - tonemap(dirF32[p4] + eb1F32[p4] + rfF32[p4]);
        const sg = tonemap(dirF32[p4 + 1] + eb0F32[p4 + 1] + rfF32[p4 + 1]) - tonemap(dirF32[p4 + 1] + eb1F32[p4 + 1] + rfF32[p4 + 1]);
        const sb = tonemap(dirF32[p4 + 2] + eb0F32[p4 + 2] + rfF32[p4 + 2]) - tonemap(dirF32[p4 + 2] + eb1F32[p4 + 2] + rfF32[p4 + 2]);
        const splitMse = (sr * sr + sg * sg + sb * sb) / 3;

        const pid = Math.round(gbF32[gbRow + fx * 4 + 3]);
        const triPid = Math.round(triGbF32[gbRow + fx * 4 + 3]);
        const sameId = pid === triPid;
        if (!sameId) silhouetteDiffCount++;
        let reg = 'sky';
        if (pid >= 0 && pid < cnt) {
          const mt = matTypes[pid];
          reg = mt < 0 ? 'emitter' : mt > 0 ? 'mirror' : 'matte';
        } else {
          const uN = ((fx + 0.5) / w * 2 - 1), vN = -((fy + 0.5) / h * 2 - 1);
          const rdY = -back[1] + uN * tan * aspect * right[1] + vN * tan * up[1];
          reg = rdY < -1e-5 ? 'floor' : 'sky';
        }
        for (const [b, m] of [[bSM, mseSM], [bTri, mseTr], [bSplit, splitMse], [bDiff, mseDf]]) {
          b.all.se += m; b.all.n++; b[reg].se += m; b[reg].n++;
        }
        if (sameId) {
          bTriInterior.all.se += mseTr; bTriInterior.all.n++; bTriInterior[reg].se += mseTr; bTriInterior[reg].n++;
        }
      }
    }

    const rmsObj = bs => Object.fromEntries(Object.entries(bs).map(([k, b]) => [k, +(b.n ? Math.sqrt(b.se / b.n) : 0).toFixed(4)]));
    const sSM = Float32Array.from(errsSM).sort();
    const sTri = Float32Array.from(errsTri).sort();
    const noiseHalf = rmsObj(bSplit);
    const noiseFloor64 = Object.fromEntries(Object.entries(noiseHalf).map(([k, v]) => [k, +(v * 0.5).toFixed(4)]));

    return {
      bodies: cnt, lights: st.nEmit, morphing: st.nMorph, fullW: w, fullH: h, stride, evalW: rw, evalH: rh, samples,
      cullStats,
      tlasCheck,
      silhouetteMismatchPct: +(silhouetteDiffCount * 100 / Math.max(nPix, 1)).toFixed(2),
      refNoiseFloor64Rms: noiseFloor64,
      supportMaps: {
        rms01: rmsObj(bSM),
        p95Err: +sSM[Math.floor(nPix * 0.95)].toFixed(4),
        p99Err: +sSM[Math.floor(nPix * 0.99)].toFixed(4),
        maxErr: +sSM[nPix - 1].toFixed(4),
      },
      triParity: {
        rms01: rmsObj(bTri),
        interiorSameIdRms01: rmsObj(bTriInterior),
        p95Err: +sTri[Math.floor(nPix * 0.95)].toFixed(4),
        p99Err: +sTri[Math.floor(nPix * 0.99)].toFixed(4),
        maxErr: +sTri[nPix - 1].toFixed(4),
      },
      triVsSupportMapsRms01: rmsObj(bDiff),
    };
  }

  // ---- Full Crossover Sweep (?triParity=1) ----
  async function runTriParityBench(opts = {}, onProg = null) {
    if (!stamps) return { error: 'timestamp-query unsupported' };
    const counts = opts.counts ?? [4096, 16384, 65536, 131072, 262144];
    const w = opts.w ?? 1280, h = opts.h ?? 800;
    const nRounds = opts.rounds ?? 3;
    const nFrames = opts.frames ?? 20;
    const runAcc = opts.accuracy !== false;

    const combineRounds = arr => {
      const meds = arr.map(r => r.med).sort((a, b) => a - b);
      const means = arr.map(r => r.mean);
      return {
        med: +meds[meds.length >> 1].toFixed(3),
        mean: +(means.reduce((a, b) => a + b, 0) / means.length).toFixed(3),
        spread: [+meds[0].toFixed(3), +meds[meds.length - 1].toFixed(3)],
        rounds: arr.map(r => r.med),
      };
    };

    const out = {
      note: 'SOFTWARE RAY TRACING ONLY: WebGPU has no hardware ray tracing (no DXR/Vulkan RT/RTX cores). Native RTX hardware traces BVH rays much faster than any software compute/fragment BVH. Both stacks pay identical GPU rigid-body physics, use the same 1,024 glowing lights and ~15% morphing bodies, and are scored against the same 64-ray ground truth at 16,384 bodies.',
      antiStrawmanChecklist: {
        frustumCullingAnd3TierLod: 'GPU frustum cull + LOD0 (320t >=14px) / LOD1 (80t >=5.5px) / LOD2 (20t <5.5px) + drawIndexedIndirect',
        analyticSpheresOnTraditionalSide: '78% non-morphing spheres traced analytically in TLAS leaves (zero triangle penalty on spheres)',
        realMorphingCostIncluded: '15% morphing bodies run real per-frame GPU vertex blend + BLAS AABB refit (counted explicitly)',
        perFrameTlasRebuildCounted: '30-bit GPU Morton LBVH (8-pass 4-bit radix sort + Karras tree + spec-compliant frontier AABB refit)',
        shadowMap: '2048x2048 tight-ortho depth32float shadow map with 9+16 tap PCSS soft shadows (LOD1 <=16k, LOD2 >16k)',
        sharedPhysicsAndLightGrid: 'Both sides share identical GPU physics + two-tier emitter light grid + physics broad-phase grid for bounce',
      },
      config: { resolution: `${w}x${h}`, lights: 1024, shapeMix: 'balls', morphMode: 'some', interleavedRounds: nRounds, framesPerRound: nFrames },
      rows: [],
      crossoverSummary: {},
    };

    for (let ci = 0; ci < counts.length; ci++) {
      const cnt = counts[ci];
      if (onProg) onProg(`[${ci + 1}/${counts.length}] Preparing N=${cnt.toLocaleString()} (1,024L, 15% morph)…`);
      resetScene(cnt, 42, { mix: 'balls', morph: 'some', lights: 1024, grid: 'auto' });
      const warmFrames = cnt >= 65536 ? 30 : 60;
      for (let f = 0; f < warmFrames; f++) {
        const enc = device.createCommandEncoder();
        encodePhysics(enc, 2, 3.8);
        device.queue.submit([enc.finish()]);
      }
      await device.queue.onSubmittedWorkDone();

      ensureTargets(w, h);
      const st = getState();
      ensureDynamic(st);
      const offCol = device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      const offView = offCol.createView();

      const snapBod = buf(cnt * 112, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      const snapPrt = buf(cnt * 96, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(st.physBodies, 0, snapBod, 0, cnt * 112);
        enc.copyBufferToBuffer(st.pbo, 0, snapPrt, 0, cnt * 96);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const snapT = st.simTime;
      const restore = () => {
        host.setSimTime(snapT);
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(snapBod, 0, st.physBodies, 0, cnt * 112);
        enc.copyBufferToBuffer(snapPrt, 0, st.pbo, 0, cnt * 96);
        encodeGridSyncOnly(enc);
        device.queue.submit([enc.finish()]);
      };

      const rPhys = [], rSmDir = [], rSmEmit = [], rSmBnc = [], rSmRefl = [], rSmNoPhys = [], rSmWithPhys = [];
      const rTriMorph = [], rTriTlas = [], rTriReb = [], rTriDir = [], rTriEmit = [], rTriBnc = [], rTriRefl = [], rTriNoPhys = [], rTriWithPhys = [], rPlainRaw = [];
      let cullStats = null, tlasCheck = null;

      for (let r = 0; r < nRounds; r++) {
        if (onProg) onProg(`[${ci + 1}/${counts.length}] N=${cnt.toLocaleString()} round ${r + 1}/${nRounds}: physics + interleaved SM / TriParity…`);
        restore();
        rPhys.push(await timeBatch(nFrames, (enc, i0, i1) => encodePhysics(enc, 2, 3.8, i0, i1)));

        // Alternate order each round to cancel thermal/clock drift
        const triFirst = (r & 1) === 1;
        const runSm = async () => {
          restore(); writeMainUbo(w, h, 15, true, 0);
          rSmDir.push(await timeBatch(nFrames, (enc, i0, i1) => encodeDirect(enc, w, h, true, i0, i1)));
          rSmEmit.push(await timeBatch(nFrames, (enc, i0, i1) => encodeEmitted(enc, i0, i1)));
          rSmBnc.push(await timeBatch(nFrames, (enc, i0, i1) => encodeBounced(enc, i0, i1)));
          rSmRefl.push(await timeBatch(nFrames, (enc, i0, i1) => encodeReflectAndComp(enc, offView, false, i0, i1)));
          restore(); writeMainUbo(w, h, 15, true, 0);
          rSmNoPhys.push(await timeBatch(nFrames, (enc, i0, i1) => {
            encodeDirect(enc, w, h, true, i0, -1);
            encodeEmitted(enc);
            encodeBounced(enc);
            encodeReflectAndComp(enc, offView, false, -1, i1);
          }));
          restore(); writeMainUbo(w, h, 15, true, 0);
          rSmWithPhys.push(await timeBatch(nFrames, (enc, i0, i1) => {
            encodePhysics(enc, 2, 3.8, i0, -1);
            encodeDirect(enc, w, h, true);
            encodeEmitted(enc);
            encodeBounced(enc);
            encodeReflectAndComp(enc, offView, false, -1, i1);
          }));
        };
        const runTri = async () => {
          restore(); writeMainUbo(w, h, 15, true, 0); writeTriUbo(getState(), true);
          rTriMorph.push(await timeBatch(nFrames, (enc, i0, i1) => encodeMorphUpdate(enc, i0, i1)));
          rTriTlas.push(await timeBatch(nFrames, (enc, i0, i1) => encodeTlasBuild(enc, i0, i1)));
          rTriReb.push(await timeBatch(nFrames, (enc, i0, i1) => encodeMorphAndTlas(enc, i0, i1)));
          rTriDir.push(await timeBatch(nFrames, (enc, i0, i1) => encodeCullAndDirect(enc, w, h, true, i0, i1)));
          if (!cullStats) { cullStats = await readCullStats(); tlasCheck = await verifyTlas(); }
          rTriEmit.push(await timeBatch(nFrames, (enc, i0, i1) => encodeTriEmitted(enc, i0, i1)));
          rTriBnc.push(await timeBatch(nFrames, (enc, i0, i1) => encodeTriBounced(enc, i0, i1)));
          rTriRefl.push(await timeBatch(nFrames, (enc, i0, i1) => encodeTriReflectAndComp(enc, offView, false, i0, i1)));
          restore(); writeMainUbo(w, h, 15, true, 0); writeTriUbo(getState(), true);
          rTriNoPhys.push(await timeBatch(nFrames, (enc, i0, i1) => {
            encodeMorphAndTlas(enc, i0, -1);
            encodeCullAndDirect(enc, w, h, true);
            encodeTriEmitted(enc);
            encodeTriBounced(enc);
            encodeTriReflectAndComp(enc, offView, false, -1, i1);
          }));
          restore(); writeMainUbo(w, h, 15, true, 0); writeTriUbo(getState(), true);
          rTriWithPhys.push(await timeBatch(nFrames, (enc, i0, i1) => {
            encodePhysics(enc, 2, 3.8, i0, -1);
            encodeMorphAndTlas(enc);
            encodeCullAndDirect(enc, w, h, true);
            encodeTriEmitted(enc);
            encodeTriBounced(enc);
            encodeTriReflectAndComp(enc, offView, false, -1, i1);
          }));
          restore();
          rPlainRaw.push(await timeBatch(nFrames, (enc, i0, i1) => encodePlainTri(enc, offView, w, h, 0, i0, i1)));
        };
        if (triFirst) { await runTri(); await runSm(); } else { await runSm(); await runTri(); }
      }

      snapBod.destroy(); snapPrt.destroy(); offCol.destroy();

      const smDir = combineRounds(rSmDir), triDir = combineRounds(rTriDir);
      const smNoP = combineRounds(rSmNoPhys), triNoP = combineRounds(rTriNoPhys);
      const smWP = combineRounds(rSmWithPhys), triWP = combineRounds(rTriWithPhys);
      const screenMB = +((w * h * (4 + 16 + 8 + 8 * 4)) / 1048576).toFixed(1);
      const smVramMB = +(st.dynVramMB + screenMB).toFixed(1);
      const triTotalVramMB = +(st.dynVramMB + screenMB + vramBreakdown.triExtraTotalMB).toFixed(1);

      out.rows.push({
        bodies: cnt,
        lights: st.nEmit,
        morphing: st.nMorph,
        gridG: st.curGridG,
        physicsMs: combineRounds(rPhys),
        directOnly: {
          supportMapsMs: smDir,
          triCulledLodMs: triDir,
          plainTriRawUnlodMs: combineRounds(rPlainRaw),
          winner: triDir.med < smDir.med ? 'triangles' : 'supportMaps',
          ratioTriOverSm: +(triDir.med / Math.max(smDir.med, 1e-3)).toFixed(2),
        },
        tlasMorphRebuild: {
          morphVertAndBlasRefitMs: combineRounds(rTriMorph),
          tlasMortonLbvhMs: combineRounds(rTriTlas),
          combinedMs: combineRounds(rTriReb),
        },
        fullLightingNoPhysics: {
          supportMapsMs: smNoP,
          triParityMs: triNoP,
          winner: triNoP.med < smNoP.med ? 'triangles' : 'supportMaps',
          ratioTriOverSm: +(triNoP.med / Math.max(smNoP.med, 1e-3)).toFixed(2),
        },
        fullLightingWithPhysics: {
          supportMapsMs: smWP,
          triParityMs: triWP,
          winner: triWP.med < smWP.med ? 'triangles' : 'supportMaps',
          ratioTriOverSm: +(triWP.med / Math.max(smWP.med, 1e-3)).toFixed(2),
        },
        perPassMs: {
          supportMaps: { direct: smDir, emitted: combineRounds(rSmEmit), bounced: combineRounds(rSmBnc), reflect: combineRounds(rSmRefl) },
          triParity: {
            morphRefit: combineRounds(rTriMorph), tlasBuild: combineRounds(rTriTlas),
            directCullLodShMap: triDir, emittedBvh: combineRounds(rTriEmit), bounced: combineRounds(rTriBnc), reflectBvh: combineRounds(rTriRefl),
          },
        },
        cullStats,
        tlasCheck,
        vramMB: {
          supportMapsTotal: smVramMB,
          triParityTotal: triTotalVramMB,
          triExtraOnly: vramBreakdown.triExtraTotalMB,
          triBreakdown: { ...vramBreakdown },
        },
      });
    }

    // Summarize crossover points honestly (including where triangles win!)
    const directTriWins = out.rows.filter(r => r.directOnly.winner === 'triangles').map(r => r.bodies);
    const directSmWins = out.rows.filter(r => r.directOnly.winner === 'supportMaps').map(r => r.bodies);
    const fullTriWins = out.rows.filter(r => r.fullLightingNoPhysics.winner === 'triangles').map(r => r.bodies);
    const fullSmWins = out.rows.filter(r => r.fullLightingNoPhysics.winner === 'supportMaps').map(r => r.bodies);
    out.crossoverSummary = {
      directOnlyTrianglesWinAtN: directTriWins,
      directOnlySupportMapsWinAtN: directSmWins,
      fullLightingNoPhysicsTrianglesWinAtN: fullTriWins,
      fullLightingNoPhysicsSupportMapsWinAtN: fullSmWins,
    };

    if (runAcc) {
      if (onProg) onProg('Running 64-ray ground-truth accuracy check at N=16,384 (both Support Maps & Tri+BVH+LOD)…');
      out.accuracy16k = await runTriParityAccuracy(16384, w, h, 64, 4, onProg);
    }

    return out;
  }

  async function verifyTlas() {
    const st = getState();
    const rdNode = buf(32, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const rdCnt = buf(16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(tlasNodesBuf, 0, rdNode, 0, 32);
    enc.copyBufferToBuffer(frontierCntBuf, 0, rdCnt, 0, 16);
    device.queue.submit([enc.finish()]);
    await Promise.all([rdNode.mapAsync(GPUMapMode.READ), rdCnt.mapAsync(GPUMapMode.READ)]);
    const nf = new Float32Array(rdNode.getMappedRange().slice(0));
    const nu = new Uint32Array(nf.buffer);
    const fc = new Uint32Array(rdCnt.getMappedRange().slice(0));
    rdNode.unmap(); rdNode.destroy();
    rdCnt.unmap(); rdCnt.destroy();
    const valid = Number.isFinite(nf[0]) && nf[0] < 1e10 && nf[4] > -1e10 && nf[0] <= nf[4] && nf[1] <= nf[5] && nf[2] <= nf[6];
    return {
      nBodies: st.nBodies,
      rootBmin: [+nf[0].toFixed(3), +nf[1].toFixed(3), +nf[2].toFixed(3)],
      rootBmax: [+nf[4].toFixed(3), +nf[5].toFixed(3), +nf[6].toFixed(3)],
      leftOrBody: nu[3],
      rightOrFlag: nu[7],
      remainingFrontier: [fc[0], fc[1]],
      valid,
    };
  }

  return {
    meshData,
    encodeLiveFrame,
    encodeMorphUpdate,
    encodeTlasBuild,
    encodeMorphAndTlas,
    encodeCullAndDirect,
    encodeTriEmitted,
    encodeTriBounced,
    encodeTriReflectAndComp,
    readCullStats,
    verifyTlas,
    getVramInfo: () => ({ ...vramBreakdown }),
    runTriParityBench,
    runTriParityAccuracy,
  };
}
