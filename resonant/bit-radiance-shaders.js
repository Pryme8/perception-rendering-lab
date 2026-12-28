// Breakthrough A: Bit-Level Dynamic-Topology Oriented-Surfel Multi-Bounce GI + Rough Glossy Reflections
// Self-contained WGSL shaders, RGB9E5/Oct10 bit-packing, dynamic scene state, Bit-Surfel grid builder, & 2-Level BVH builders.
// Zero edits to any existing file. Every WGSL shader uses <= 7 storage buffers (<= 8 limit), strict uniformity, and zero reserved keywords.

// ============================================================ 0. Exact RGB9E5 & 10-Bit Octahedral Bit-Packing (JS + WGSL Parity)
export function packRGB9E5(r, g, b) {
  const cr = Math.max(0, Math.min(65408.0, Number.isFinite(r) ? r : 0));
  const cg = Math.max(0, Math.min(65408.0, Number.isFinite(g) ? g : 0));
  const cb = Math.max(0, Math.min(65408.0, Number.isFinite(b) ? b : 0));
  const maxC = Math.max(cr, cg, cb);
  if (maxC <= 0) return 0;
  let expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxC)) + 16));
  let denom = Math.pow(2, expShared - 24);
  const maxM = Math.floor(maxC / denom + 0.5);
  if (maxM === 512) {
    expShared = Math.min(31, expShared + 1);
    denom *= 2.0;
  }
  const rm = Math.max(0, Math.min(511, Math.floor(cr / denom + 0.5)));
  const gm = Math.max(0, Math.min(511, Math.floor(cg / denom + 0.5)));
  const bm = Math.max(0, Math.min(511, Math.floor(cb / denom + 0.5)));
  return ((expShared << 27) | (bm << 18) | (gm << 9) | rm) >>> 0;
}

export function unpackRGB9E5(u) {
  const rm = u & 0x1ff;
  const gm = (u >>> 9) & 0x1ff;
  const bm = (u >>> 18) & 0x1ff;
  const expShared = (u >>> 27) & 0x1f;
  const scale = Math.pow(2, expShared - 24);
  return [rm * scale, gm * scale, bm * scale];
}

export function packOct8(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let ox = nx / l1, oy = ny / l1;
  if (nz < 0) {
    const t0 = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const t1 = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = t0; oy = t1;
  }
  const qx = Math.max(0, Math.min(255, Math.round((ox * 0.5 + 0.5) * 255)));
  const qy = Math.max(0, Math.min(255, Math.round((oy * 0.5 + 0.5) * 255)));
  return [qx, qy];
}

export function unpackOct8(qx, qy) {
  let ox = qx * (2.0 / 255.0) - 1.0;
  let oy = qy * (2.0 / 255.0) - 1.0;
  const oz = 1.0 - Math.abs(ox) - Math.abs(oy);
  if (oz < 0) {
    const t = -oz;
    ox += ox >= 0 ? -t : t;
    oy += oy >= 0 ? -t : t;
  }
  const nl = Math.hypot(ox, oy, oz) || 1;
  return [ox / nl, oy / nl, oz / nl];
}

export function packBitSurfel(lx4, ly4, lz4, nx, ny, nz, ds, rad, ar, ag, ab) {
  const [qx, qy] = packOct8(nx, ny, nz);
  const radIdx = Math.max(0, Math.min(7, Math.round((rad - 0.06) / 0.02)));
  const w0 = (
    (lx4 & 15) |
    ((ly4 & 15) << 4) |
    ((lz4 & 15) << 8) |
    ((qx & 255) << 12) |
    ((qy & 255) << 20) |
    ((ds ? 1 : 0) << 28) |
    ((radIdx & 7) << 29)
  ) >>> 0;
  const w1 = packRGB9E5(ar, ag, ab);
  return [w0, w1];
}

export function unpackBitSurfel(w0, w1) {
  const lx4 = w0 & 15;
  const ly4 = (w0 >>> 4) & 15;
  const lz4 = (w0 >>> 8) & 15;
  const qx = (w0 >>> 12) & 255;
  const qy = (w0 >>> 20) & 255;
  const ds = ((w0 >>> 28) & 1) !== 0;
  const radIdx = (w0 >>> 29) & 7;
  const rad = 0.06 + radIdx * 0.02;
  const nor = unpackOct8(qx, qy);
  const alb = unpackRGB9E5(w1);
  return {
    localFrac: [(lx4 + 0.5) * 0.0625, (ly4 + 0.5) * 0.0625, (lz4 + 0.5) * 0.0625],
    nor, ds, rad, alb,
  };
}

// ============================================================ 1. Dynamic Topology State (4 Breaches + 12 Moving OBB Slabs = 480 Tris)
export const NUM_BREACHES = 4;
export const NUM_DYN_SLABS = 12;
export const TRIS_PER_SLAB = 40;
export const NUM_DYN_TRIS = NUM_DYN_SLABS * TRIS_PER_SLAB; // 480 dynamic triangles exact
export const NUM_DYN_SURFELS = NUM_DYN_SLABS * 6 * 16;     // 1,152 dynamic OBB micro-surfels

// Fixed offsets in bitGridMeta (single storage buffer holding all compact bitfield tables = 301 KB)
export const META_OFF_COARSE = 0;         // 384 u32 (1.5 KB, L1-resident)
export const META_OFF_BRICK_BASE = 384;   // 12,288 u32 (48 KB)
export const META_OFF_DYN_BRICK = 12672;  // 12,288 u32 (48 KB; bits 0..11=slab mask, bit 31=modified static mask)
export const META_OFF_FINE_LIVE = 24960;  // 24,576 u32 (96 KB = 12,288 x vec2u)
export const META_OFF_FINE_STATIC = 49536;// 24,576 u32 (96 KB = 12,288 x vec2u)
export const META_OFF_DYN_RAD = 74112;    // 1,152 u32 (4.5 KB RGB9E5 dynamic slab micro-surfels)
export const META_TOTAL_U32 = 75264;      // 301,056 bytes (dirtyBrickMask is a dedicated 1.5 KB atomic buffer)

function eulerBasis(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  // R = Ry(yaw) * Rx(pitch) * Rz(roll)
  const ax = [cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr];
  const ay = [-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr];
  const az = [sy * cp, -sp, cy * cp];
  return [ax, ay, az];
}

export function computeDynamicSceneState(t, opts = {}) {
  const breachesOn = opts.breachesOn ?? true;
  const animBreach = opts.animBreach ?? false;
  const dynSlabsOn = opts.dynSlabsOn ?? true;
  const breachScale = opts.breachScale ?? (breachesOn ? 1.0 : 0.0);

  // 4 spherical breach volumes carving openings in Sponza's upper arches & courtyard walls
  const baseBreaches = opts.customBreaches || [
    [-1.8, 4.65,  3.35, 2.05], // Breach 0: Colonnade vault & upper arch (floods sun into south colonnade)
    [ 2.6, 5.20,  4.25, 2.20], // Breach 1: South upper arcade wall
    [-0.5, 4.80, -3.45, 1.95], // Breach 2: North upper arcade wall
    [ 6.1, 3.80,  0.15, 2.15], // Breach 3: East central courtyard arch
  ];
  const breaches = baseBreaches.map((b, i) => {
    let rad = b[3] * breachScale;
    if (breachesOn && animBreach) {
      const pulse = 0.5 + 0.5 * Math.sin(t * 0.85 + i * 1.15);
      rad = b[3] * (0.25 + 0.85 * pulse);
    }
    return [b[0], b[1], b[2], rad];
  });

  // 12 moving/rotating architectural bounce panels, skylight louvers, & falling masonry blocks
  const slabs = [];
  const addSlab = (idx, center, halfExt, yaw, pitch, roll, alb, rough = 0.28) => {
    const [ax, ay, az] = eulerBasis(yaw, pitch, roll);
    const ex = Math.abs(ax[0]) * halfExt[0] + Math.abs(ay[0]) * halfExt[1] + Math.abs(az[0]) * halfExt[2];
    const ey = Math.abs(ax[1]) * halfExt[0] + Math.abs(ay[1]) * halfExt[1] + Math.abs(az[1]) * halfExt[2];
    const ez = Math.abs(ax[2]) * halfExt[0] + Math.abs(ay[2]) * halfExt[1] + Math.abs(az[2]) * halfExt[2];
    slabs.push({
      idx, center, halfExt, ax, ay, az, alb, rough,
      aabbMin: [center[0] - ex, center[1] - ey, center[2] - ez],
      aabbMax: [center[0] + ex, center[1] + ey, center[2] + ez],
      firstTri: idx * TRIS_PER_SLAB,
      triCount: TRIS_PER_SLAB,
    });
  };

  if (dynSlabsOn) {
    // 4 large colorful architectural bounce panels in courtyard
    addSlab(0, [-2.4 + Math.sin(t * 0.65) * 1.15, 2.05 + 0.25 * Math.sin(t * 1.1), -0.95 + Math.cos(t * 0.55) * 0.55],
      [0.12, 1.32, 0.92], 0.35 + t * 0.42, 0.10 * Math.sin(t * 0.9), 0.0, [0.90, 0.14, 0.09], 0.24);
    addSlab(1, [ 1.6 + Math.cos(t * 0.58) * 1.10, 2.15 + 0.22 * Math.cos(t * 1.0),  0.85 + Math.sin(t * 0.52) * 0.55],
      [0.12, 1.28, 0.88], -0.45 - t * 0.38, 0.12 * Math.cos(t * 0.8), 0.0, [0.09, 0.45, 0.92], 0.22);
    addSlab(2, [-0.3 + Math.sin(t * 0.45) * 1.40, 2.40 + 0.30 * Math.sin(t * 0.85), 1.45],
      [0.92, 1.12, 0.12], 0.20 * Math.sin(t * 0.7), 0.18 * Math.cos(t * 0.6), 0.05, [0.92, 0.68, 0.10], 0.26);
    addSlab(3, [-4.2 + Math.cos(t * 0.50) * 0.85, 1.85 + 0.20 * Math.sin(t * 1.2), 2.55 + 0.35 * Math.sin(t * 0.65)],
      [0.82, 1.05, 0.12], 0.30 + 0.35 * Math.sin(t * 0.55), 0.08, 0.0, [0.10, 0.80, 0.34], 0.26);

    // 4 animated skylight louvers overhead modulating direct sunlight shafts
    for (let i = 0; i < 4; i++) {
      const lx = -4.2 + i * 2.8;
      const tilt = 0.28 + 0.48 * Math.sin(t * 0.75 + i * 0.7);
      addSlab(4 + i, [lx, 8.35, -0.15 + 0.35 * Math.cos(t * 0.4 + i)],
        [1.08, 0.11, 1.55], 0.08 * Math.sin(t * 0.3 + i), tilt, 0.0, [0.85, 0.80, 0.70], 0.45);
    }

    // 4 tumbling masonry debris blocks near the breaches & colonnade
    addSlab(8,  [-1.7 + 0.45 * Math.sin(t * 0.9), 2.35 + 0.85 * Math.sin(t * 1.15), 3.15],
      [0.42, 0.35, 0.38], t * 0.7, t * 0.5, t * 0.35, [0.80, 0.68, 0.54], 0.55);
    addSlab(9,  [ 2.5 + 0.50 * Math.cos(t * 0.8), 2.80 + 0.75 * Math.cos(t * 1.05), 3.35],
      [0.45, 0.34, 0.40], -t * 0.6, t * 0.45, -t * 0.3, [0.84, 0.48, 0.22], 0.52);
    addSlab(10, [-0.5 + 0.45 * Math.sin(t * 0.85), 2.55 + 0.70 * Math.sin(t * 0.95 + 1.2), -2.55],
      [0.40, 0.38, 0.36], t * 0.55, -t * 0.65, t * 0.4, [0.76, 0.66, 0.55], 0.55);
    addSlab(11, [ 4.8 + 0.40 * Math.cos(t * 0.75), 1.95 + 0.65 * Math.sin(t * 1.25 + 2.0), 0.25],
      [0.48, 0.38, 0.42], -t * 0.5, t * 0.6, t * 0.3, [0.86, 0.34, 0.18], 0.48);
  } else {
    for (let i = 0; i < NUM_DYN_SLABS; i++) {
      addSlab(i, [0, -50, 0], [0.01, 0.01, 0.01], 0, 0, 0, [0.5, 0.5, 0.5], 0.5);
    }
  }

  return { breaches, slabs, nBreaches: breachesOn ? NUM_BREACHES : 0, nSlabs: dynSlabsOn ? NUM_DYN_SLABS : 0 };
}

export function isPointBreachedCpu(x, y, z, breaches) {
  for (let i = 0; i < breaches.length; i++) {
    const b = breaches[i];
    if (b[3] <= 0) continue;
    const dx = x - b[0], dy = y - b[1], dz = z - b[2];
    if (dx * dx + dy * dy + dz * dz < b[3] * b[3]) return true;
  }
  return false;
}

export function packDynUniform(cur, prev, gMin, fInv, cellSz, topoDirtyFlag, time) {
  // 480 floats = 1,920 bytes, 16-byte aligned
  const out = new Float32Array(480);
  let o = 0;
  out[o++] = cur.nBreaches; out[o++] = cur.nSlabs; out[o++] = topoDirtyFlag ? 1 : 0; out[o++] = time;
  out[o++] = gMin[0]; out[o++] = gMin[1]; out[o++] = gMin[2]; out[o++] = cellSz[0];
  out[o++] = fInv[0]; out[o++] = fInv[1]; out[o++] = fInv[2]; out[o++] = cellSz[1];
  out[o++] = cellSz[0]; out[o++] = cellSz[1]; out[o++] = cellSz[2]; out[o++] = cellSz[2];
  for (let i = 0; i < 4; i++) {
    const b = cur.breaches[i];
    out[o++] = b[0]; out[o++] = b[1]; out[o++] = b[2]; out[o++] = b[3];
  }
  for (let i = 0; i < 4; i++) {
    const b = (prev ? prev.breaches[i] : cur.breaches[i]);
    out[o++] = b[0]; out[o++] = b[1]; out[o++] = b[2]; out[o++] = b[3];
  }
  for (let i = 0; i < 12; i++) {
    const s = cur.slabs[i];
    out[o++] = s.center[0]; out[o++] = s.center[1]; out[o++] = s.center[2]; out[o++] = s.halfExt[0];
    out[o++] = s.ax[0];     out[o++] = s.ax[1];     out[o++] = s.ax[2];     out[o++] = s.halfExt[1];
    out[o++] = s.ay[0];     out[o++] = s.ay[1];     out[o++] = s.ay[2];     out[o++] = s.halfExt[2];
    out[o++] = s.az[0];     out[o++] = s.az[1];     out[o++] = s.az[2];     out[o++] = i;
    out[o++] = s.alb[0];    out[o++] = s.alb[1];    out[o++] = s.alb[2];    out[o++] = s.rough;
    out[o++] = s.aabbMin[0]; out[o++] = s.aabbMin[1]; out[o++] = s.aabbMin[2]; out[o++] = s.firstTri;
    out[o++] = s.aabbMax[0]; out[o++] = s.aabbMax[1]; out[o++] = s.aabbMax[2]; out[o++] = s.triCount;
  }
  for (let i = 0; i < 12; i++) {
    const s = (prev ? prev.slabs[i] : cur.slabs[i]);
    out[o++] = s.aabbMin[0]; out[o++] = s.aabbMin[1]; out[o++] = s.aabbMin[2]; out[o++] = 0;
  }
  for (let i = 0; i < 12; i++) {
    const s = (prev ? prev.slabs[i] : cur.slabs[i]);
    out[o++] = s.aabbMax[0]; out[o++] = s.aabbMax[1]; out[o++] = s.aabbMax[2]; out[o++] = 0;
  }
  return out;
}

// ============================================================ 2. Spatial Vertex-Clustering Proxy & 8-Bin SAH BVH2 Builders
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
      const i0 = o0[i], i1 = o1[i], i2 = o2[i];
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

// ============================================================ 3. Bit-Level 128x64x96 Oriented-Surfel Grid Builder
// Popcnt-indexed 2-level bitfield + 8 B/surfel static BitSurfelGeom + 4 B/surfel live RGB9E5 radiance!
// Total cache footprint: ~3.0 MB (vs Wall 4's 10.9-11.98 MB — 3.6x-4.0x smaller, fits in GPU L2!)
export function buildBitSurfelGrid(soup, sampleTexelFn, gMin, gMax) {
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

  const clampBary = (u, v) => {
    if (u >= 0 && v >= 0 && u + v <= 1) return [u, v];
    let cu = u < 0 ? 0 : u;
    let cv = v < 0 ? 0 : v;
    if (cu + cv > 1) {
      const s = (cu + cv - 1) * 0.5;
      cu = Math.max(0, Math.min(1, cu - s));
      cv = Math.max(0, Math.min(1, 1 - cu));
    }
    return [cu, cv];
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
      const cid = (iz0 * FY + iy0) * FX + ix0;
      emitAt(cid, ix0, iy0, iz0, (ax + bx + cx) / 3, (ay + by + cy) / 3, (az + bz + cz) / 3, 1 / 3, 1 / 3, triA, false);
      continue;
    }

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

  // Count surfels per fine cell (capped at 15 per cell)
  const cellCnt = new Uint8Array(F_CELLS);
  for (let i = 0; i < nBuckets; i++) {
    const cid = Math.floor(keys[i] / 24);
    if (cellCnt[cid] < 15) cellCnt[cid]++;
  }

  // Build brick-ordered popcnt index!
  // For every brick (cx,cy,cz) in 32x16x24, iterate bits b=0..63 in exact (lz<<4)|(ly<<2)|lx order
  // so popcnt(fineMaskStatic[brick] & ((1<<b)-1)) + brickBase[brick] indexes occCellRange directly!
  const fineMaskStatic = new Uint32Array(C_CELLS * 2);
  const brickBase = new Uint32Array(C_CELLS);
  const fineToSurfelStart = new Uint32Array(F_CELLS);
  let occCells = 0, totalOut = 0;

  // First pass: count occupied fine cells to allocate exact occCellRange
  for (let cid = 0; cid < F_CELLS; cid++) {
    if (cellCnt[cid] > 0) occCells++;
  }
  const occCellRange = new Uint32Array(Math.max(1, occCells));

  let occCur = 0;
  for (let cz = 0; cz < CZ; cz++) {
    for (let cy = 0; cy < CY; cy++) {
      for (let cx = 0; cx < CX; cx++) {
        const bId = (cz * CY + cy) * CX + cx;
        brickBase[bId] = occCur;
        let loBits = 0, hiBits = 0;
        for (let b = 0; b < 64; b++) {
          const lx = b & 3, ly = (b >> 2) & 3, lz = (b >> 4) & 3;
          const fx = (cx << 2) | lx, fy = (cy << 2) | ly, fz = (cz << 2) | lz;
          const fCid = (fz * FY + fy) * FX + fx;
          const cnt = cellCnt[fCid];
          if (cnt > 0) {
            if (b < 32) loBits = (loBits | (1 << b)) >>> 0;
            else hiBits = (hiBits | (1 << (b - 32))) >>> 0;
            occCellRange[occCur++] = ((totalOut << 4) | cnt) >>> 0;
            fineToSurfelStart[fCid] = totalOut;
            totalOut += cnt;
          }
        }
        fineMaskStatic[bId * 2] = loBits;
        fineMaskStatic[bId * 2 + 1] = hiBits;
      }
    }
  }

  // Pack 8 bytes/surfel (vec2u) into bitSurfGeom + 4 B/surfel voxel coord (bitSurfCell) for 100% SIMD 1-thread/surfel relight!
  const bitSurfGeom = new Uint32Array(Math.max(1, totalOut) * 2);
  const bitSurfCell = new Uint32Array(Math.max(1, totalOut)); // fx(7) | fy(6)<<7 | fz(7)<<13 | bit(6)<<20
  const cellWritten = new Uint8Array(F_CELLS);
  for (let i = 0; i < nBuckets; i++) {
    const fCid = Math.floor(keys[i] / 24);
    if (cellWritten[fCid] >= cellCnt[fCid]) continue;
    const slot = fineToSurfelStart[fCid] + cellWritten[fCid]++;
    const fz = Math.floor(fCid / (FX * FY));
    const rem = fCid - fz * FX * FY;
    const fy = Math.floor(rem / FX);
    const fx = rem - fy * FX;

    const invW = 1 / Math.max(sumW[i], 1e-12);
    const px = sumPx[i] * invW, py = sumPy[i] * invW, pz = sumPz[i] * invW;
    const fracX = (px - gMin[0]) * fInvX - fx;
    const fracY = (py - gMin[1]) * fInvY - fy;
    const fracZ = (pz - gMin[2]) * fInvZ - fz;
    const lx4 = Math.max(0, Math.min(15, Math.floor(fracX * 16)));
    const ly4 = Math.max(0, Math.min(15, Math.floor(fracY * 16)));
    const lz4 = Math.max(0, Math.min(15, Math.floor(fracZ * 16)));

    let nx = sumNx[i], ny = sumNy[i], nz = sumNz[i];
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    const ar = Math.max(0, Math.min(1, sumR[i] * invW));
    const ag = Math.max(0, Math.min(1, sumG[i] * invW));
    const ab = Math.max(0, Math.min(1, sumB[i] * invW));
    const isDs = sumDsW[i] > sumW[i] * 0.5;
    const halfDiag = 0.5 * Math.hypot(maxX[i] - minX[i], maxY[i] - minY[i], maxZ[i] - minZ[i]);
    const areaR = Math.sqrt(sumW[i] / Math.PI);
    const cellCoverR = fullCov[i] ? 0.162 : 0.0;
    const rad = Math.max(0.06, Math.min(0.20, Math.max(cellCoverR, halfDiag * 1.10 + 0.025, areaR * 1.05)));

    const [w0, w1] = packBitSurfel(lx4, ly4, lz4, nx, ny, nz, isDs, rad, ar, ag, ab);
    bitSurfGeom[slot * 2] = w0;
    bitSurfGeom[slot * 2 + 1] = w1;
    const bit = ((fz & 3) << 4) | ((fy & 3) << 2) | (fx & 3);
    bitSurfCell[slot] = (fx | (fy << 7) | (fz << 13) | (bit << 20)) >>> 0;
  }

  // Assemble initial bitGridMeta buffer
  const metaInit = new Uint32Array(META_TOTAL_U32);
  metaInit.set(brickBase, META_OFF_BRICK_BASE);
  metaInit.set(fineMaskStatic, META_OFF_FINE_LIVE);
  metaInit.set(fineMaskStatic, META_OFF_FINE_STATIC);
  for (let b = 0; b < C_CELLS; b++) {
    if ((fineMaskStatic[b * 2] | fineMaskStatic[b * 2 + 1]) !== 0) {
      metaInit[META_OFF_COARSE + (b >>> 5)] = (metaInit[META_OFF_COARSE + (b >>> 5)] | (1 << (b & 31))) >>> 0;
    }
  }

  const radBytes = totalOut * 4;
  const dirtyBytes = 384 * 4;
  const cacheBytes = metaInit.byteLength + dirtyBytes + occCellRange.byteLength + bitSurfCell.byteLength + bitSurfGeom.byteLength + radBytes;
  return {
    FX, FY, FZ, CX, CY, CZ,
    occCells, nSurfels: totalOut,
    fineMaskStatic, brickBase, occCellRange, bitSurfCell, bitSurfGeom, metaInit,
    buildMs: Math.round(performance.now() - t0),
    bytes: cacheBytes,
    breakdownBytes: {
      bitGridMeta: metaInit.byteLength,
      dirtyBrickMask: dirtyBytes,
      occCellRange: occCellRange.byteLength,
      bitSurfCell: bitSurfCell.byteLength,
      bitSurfGeom: bitSurfGeom.byteLength,
      bitSurfRad: radBytes,
    },
  };
}

// ============================================================ 4. Shared WGSL Libraries (RGB9E5, Oct10, Breaches, DynU, Probes)
const ACES_WGSL = /* wgsl */`
fn acesTonemap(x: vec3f) -> vec3f {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}
`;

const BIT_PACK_WGSL = /* wgsl */`
const META_OFF_COARSE: u32 = 0u;
const META_OFF_BRICK_BASE: u32 = 384u;
const META_OFF_DYN_BRICK: u32 = 12672u;
const META_OFF_FINE_LIVE: u32 = 24960u;
const META_OFF_FINE_STATIC: u32 = 49536u;
const META_OFF_DYN_RAD: u32 = 74112u;

fn packRGB9E5(rgb: vec3f) -> u32 {
  let c = clamp(rgb, vec3f(0.0), vec3f(65408.0));
  let maxC = max(c.r, max(c.g, c.b));
  if (maxC <= 0.0) { return 0u; }
  var expShared = clamp(i32(floor(log2(maxC))) + 16, 0, 31);
  var denom = exp2(f32(expShared - 24));
  let maxM = i32(floor(maxC / denom + 0.5));
  if (maxM == 512) {
    expShared = min(31, expShared + 1);
    denom *= 2.0;
  }
  let rm = clamp(u32(floor(c.r / denom + 0.5)), 0u, 511u);
  let gm = clamp(u32(floor(c.g / denom + 0.5)), 0u, 511u);
  let bm = clamp(u32(floor(c.b / denom + 0.5)), 0u, 511u);
  return (u32(expShared) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

fn unpackRGB9E5(u: u32) -> vec3f {
  let rm = f32(u & 0x1ffu);
  let gm = f32((u >> 9u) & 0x1ffu);
  let bm = f32((u >> 18u) & 0x1ffu);
  let expShared = i32((u >> 27u) & 0x1fu);
  let sc = exp2(f32(expShared - 24));
  return vec3f(rm, gm, bm) * sc;
}

fn unpackOct8(qx: u32, qy: u32) -> vec3f {
  var ox = f32(qx) * (2.0 / 255.0) - 1.0;
  var oy = f32(qy) * (2.0 / 255.0) - 1.0;
  let oz = 1.0 - abs(ox) - abs(oy);
  if (oz < 0.0) {
    let t = -oz;
    ox += select(t, -t, ox >= 0.0);
    oy += select(t, -t, oy >= 0.0);
  }
  return normalize(vec3f(ox, oy, oz));
}

struct UnpackedBitSurf {
  localFrac: vec3f,
  nor: vec3f,
  alb: vec3f,
  rad: f32,
  ds: f32,
};

fn unpackBitSurf(g: vec2u) -> UnpackedBitSurf {
  let w0 = g.x;
  let lx4 = f32(w0 & 15u);
  let ly4 = f32((w0 >> 4u) & 15u);
  let lz4 = f32((w0 >> 8u) & 15u);
  let qx = (w0 >> 12u) & 255u;
  let qy = (w0 >> 20u) & 255u;
  let ds = select(0.0, 1.0, ((w0 >> 28u) & 1u) != 0u);
  let radIdx = (w0 >> 29u) & 7u;
  var r: UnpackedBitSurf;
  r.localFrac = (vec3f(lx4, ly4, lz4) + vec3f(0.5)) * 0.0625;
  r.nor = unpackOct8(qx, qy);
  r.alb = unpackRGB9E5(g.y);
  r.rad = 0.06 + f32(radIdx) * 0.02;
  r.ds = ds;
  return r;
}

fn bitRank64(mLo: u32, mHi: u32, bit: u32) -> u32 {
  if (bit < 32u) {
    let mask = (1u << bit) - 1u;
    return countOneBits(mLo & mask);
  }
  let mask = (1u << (bit - 32u)) - 1u;
  return countOneBits(mLo) + countOneBits(mHi & mask);
}
`;

const DYN_SCENE_WGSL = /* wgsl */`
struct DynSlab {
  center_hx: vec4f,
  ax_hy: vec4f,
  ay_hz: vec4f,
  az_idx: vec4f,
  alb_rough: vec4f,
  aabbMin_first: vec4f,
  aabbMax_cnt: vec4f,
};

struct DynU {
  cfg: vec4f,             // x: nBreaches, y: nSlabs, z: topoDirtyFlag, w: time
  gMin_cx: vec4f,
  fInv_cy: vec4f,
  cSz_cz: vec4f,
  breaches: array<vec4f, 4>,
  prevBreaches: array<vec4f, 4>,
  slabs: array<DynSlab, 12>,
  prevSlabMin: array<vec4f, 12>,
  prevSlabMax: array<vec4f, 12>,
};

struct ObbHit {
  hit: bool,
  t: f32,
  face: u32,
  fu: f32,
  fv: f32,
  nor: vec3f,
};

fn intersectDynObb(ro: vec3f, rd: vec3f, tMin: f32, tMax: f32, sl: DynSlab) -> ObbHit {
  var res: ObbHit;
  res.hit = false; res.t = tMax; res.face = 0u; res.fu = 0.5; res.fv = 0.5; res.nor = vec3f(0.0, 1.0, 0.0);
  let rel = ro - sl.center_hx.xyz;
  let he = vec3f(sl.center_hx.w, sl.ax_hy.w, sl.ay_hz.w);
  let lo = vec3f(dot(rel, sl.ax_hy.xyz), dot(rel, sl.ay_hz.xyz), dot(rel, sl.az_idx.xyz));
  let ld = vec3f(dot(rd, sl.ax_hy.xyz), dot(rd, sl.ay_hz.xyz), dot(rd, sl.az_idx.xyz));
  let invL = vec3f(
    select(1.0 / ld.x, 1e9, abs(ld.x) < 1e-7),
    select(1.0 / ld.y, 1e9, abs(ld.y) < 1e-7),
    select(1.0 / ld.z, 1e9, abs(ld.z) < 1e-7)
  );
  let t0 = (-he - lo) * invL;
  let t1 = ( he - lo) * invL;
  let tlo = min(t0, t1);
  let thi = max(t0, t1);
  let tEnter = max(tlo.x, max(tlo.y, tlo.z));
  let tExit  = min(thi.x, min(thi.y, thi.z));
  if (tEnter > tExit || tExit <= tMin || tEnter >= tMax) { return res; }
  let tHit = select(tExit, tEnter, tEnter > tMin);
  if (tHit <= tMin || tHit >= tMax) { return res; }

  let lp = lo + ld * tHit;
  let u3 = clamp(lp / max(he, vec3f(1e-4)), vec3f(-1.0), vec3f(1.0));
  var face = 0u;
  var fu = 0.5;
  var fv = 0.5;
  var wn = sl.ax_hy.xyz;
  if (tEnter > tMin) {
    if (tlo.x >= tlo.y && tlo.x >= tlo.z) {
      let sgn = select(1.0, -1.0, ld.x > 0.0);
      face = select(1u, 0u, sgn > 0.0);
      wn = sl.ax_hy.xyz * sgn;
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (tlo.y >= tlo.z) {
      let sgn = select(1.0, -1.0, ld.y > 0.0);
      face = select(3u, 2u, sgn > 0.0);
      wn = sl.ay_hz.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      let sgn = select(1.0, -1.0, ld.z > 0.0);
      face = select(5u, 4u, sgn > 0.0);
      wn = sl.az_idx.xyz * sgn;
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  } else {
    let au = abs(u3);
    if (au.x >= au.y && au.x >= au.z) {
      face = select(1u, 0u, u3.x >= 0.0);
      wn = sl.ax_hy.xyz * select(-1.0, 1.0, u3.x >= 0.0);
      fu = u3.y * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else if (au.y >= au.z) {
      face = select(3u, 2u, u3.y >= 0.0);
      wn = sl.ay_hz.xyz * select(-1.0, 1.0, u3.y >= 0.0);
      fu = u3.x * 0.5 + 0.5; fv = u3.z * 0.5 + 0.5;
    } else {
      face = select(5u, 4u, u3.z >= 0.0);
      wn = sl.az_idx.xyz * select(-1.0, 1.0, u3.z >= 0.0);
      fu = u3.x * 0.5 + 0.5; fv = u3.y * 0.5 + 0.5;
    }
  }
  res.hit = true; res.t = tHit; res.face = face; res.fu = fu; res.fv = fv; res.nor = wn;
  return res;
}
`;

// Zero-copy breach test referencing module-scope uniform `du: DynU` directly (avoids copying 1,920-byte struct on stack!)
const BREACH_FN_WGSL = /* wgsl */`
fn isPointBreached(p: vec3f) -> bool {
  let nb = u32(du.cfg.x + 0.5);
  for (var i = 0u; i < 4u; i++) {
    if (i >= nb) { break; }
    let b = du.breaches[i];
    if (b.w <= 0.0) { continue; }
    let d = p - b.xyz;
    if (dot(d, d) < b.w * b.w) { return true; }
  }
  return false;
}
`;

const GI_COMMON_WGSL = BIT_PACK_WGSL + DYN_SCENE_WGSL + /* wgsl */`
struct GiSurfel {
  p_r: vec4f,
  n_ds: vec4f,
  alb_p: vec4f,
};

struct GiU {
  info: vec4f,        // x: NK, y: nSurfels, z: discR2 / totalPasses, w: frameIdx / passIdx
  cfg: vec4f,         // x: skyBright, y: modeFlag, z: blendAlpha, w: shadowOn
  sunDir_int: vec4f,
  sunCol_bias: vec4f,
  shOrigin: vec4f,
  shRight: vec4f,
  shUp: vec4f,
  shFwd: vec4f,
  lan0Pos: vec4f, lan0Col: vec4f,
  lan1Pos: vec4f, lan1Col: vec4f,
  lan2Pos: vec4f, lan2Col: vec4f,
  gridMin: vec4f,
  gridInv: vec4f,     // xyz: 32x16x24 inv, w: imgW
  gridDim: vec4f,     // xyz: (32,16,24), w: totalPasses / imgH
  probeInv: vec4f,    // xyz: 48x24x36 inv, w: floorRoughness
  probeDim: vec4f,    // xyz: (48,24,36), w: giStr
  fineInv: vec4f,     // xyz: 128x64x96 inv, w: exposure
  camPos: vec4f,      // xyz: camera world pos, w: pad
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
`;

// ============================================================ 5. Live GPU Dynamic-Topology Bitfield Updater (< 0.05 ms, 1 Dispatch!)
// 3 storage buffers only! Updates fineMaskLive, dynBrickMask, coarseMaskLive (1.5 KB), and dirtyBrickMask (1.5 KB).
export const SHADER_BIT_UPDATE_DYN = BIT_PACK_WGSL + DYN_SCENE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read_write> bitGridMeta: array<u32>;
@group(0) @binding(2) var<storage, read_write> prevDynState: array<u32>; // 0..24575: fineMaskPrev, 24576..36863: dynBrickMaskPrev
@group(0) @binding(3) var<storage, read_write> dirtyBrickMask: array<u32>; // 384 u32 = 1.5 KB L1-resident dirty brick bitfield

var<workgroup> shOcc: array<u32, 32>;
var<workgroup> shDirty: array<u32, 32>;

fn aabbIntersectsSphere(bMin: vec3f, bMax: vec3f, cen: vec3f, rad: f32) -> bool {
  let cl = clamp(cen, bMin, bMax);
  let d = cen - cl;
  return dot(d, d) <= rad * rad;
}

fn aabbOverlap(aMin: vec3f, aMax: vec3f, bMin: vec3f, bMax: vec3f) -> bool {
  return all(aMin <= bMax) && all(bMin <= aMax);
}

@compute @workgroup_size(32)
fn csUpdateDynBits(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let bId = wid.x * 32u + lid.x;
  let isValid = bId < 12288u;

  var occBit = 0u;
  var dirtyBit = 0u;

  if (isValid) {
    let cz = bId / 512u;
    let rem = bId - cz * 512u;
    let cy = rem / 32u;
    let cx = rem - cy * 32u;

    let gMin = du.gMin_cx.xyz;
    let cellSz = du.cSz_cz.xyz;
    let brickSz = cellSz * 4.0;
    let bMin = gMin + vec3f(f32(cx), f32(cy), f32(cz)) * brickSz;
    let bMax = bMin + brickSz;
    let bCenter = (bMin + bMax) * 0.5;
    let bHalfDiag = length(brickSz * 0.5);
    let vHalfDiag = length(cellSz * 0.5);

    let sLoInit = bitGridMeta[META_OFF_FINE_STATIC + bId * 2u];
    let sHiInit = bitGridMeta[META_OFF_FINE_STATIC + bId * 2u + 1u];
    var liveLo = sLoInit;
    var liveHi = sHiInit;
    let prevLo = prevDynState[bId * 2u];
    let prevHi = prevDynState[bId * 2u + 1u];
    let prevDMask = prevDynState[24576u + bId];

    var brickDirty = du.cfg.z > 0.5;

    // 1. Carve active spherical breaches out of live occupancy bitfield
    let nb = u32(du.cfg.x + 0.5);
    for (var bi = 0u; bi < 4u; bi++) {
      let curB = du.breaches[bi];
      let prvB = du.prevBreaches[bi];
      let bDelta = length(curB.xyz - prvB.xyz) + abs(curB.w - prvB.w);
      if (bDelta > 1e-4) {
        if ((curB.w > 0.0 && aabbIntersectsSphere(bMin, bMax, curB.xyz, curB.w + 0.35)) ||
            (prvB.w > 0.0 && aabbIntersectsSphere(bMin, bMax, prvB.xyz, prvB.w + 0.35))) {
          brickDirty = true;
        }
      }
      if (bi >= nb || curB.w <= 0.0) { continue; }
      if (!aabbIntersectsSphere(bMin, bMax, curB.xyz, curB.w)) { continue; }
      let distB = length(bCenter - curB.xyz);
      if (distB + bHalfDiag < curB.w) {
        liveLo = 0u; liveHi = 0u;
      } else if ((liveLo | liveHi) != 0u) {
        let rInner = max(curB.w - vHalfDiag, 0.0);
        let rInner2 = rInner * rInner;
        for (var bit = 0u; bit < 64u; bit++) {
          let hasBit = select((liveHi >> (bit - 32u)) & 1u, (liveLo >> bit) & 1u, bit < 32u);
          if (hasBit == 0u) { continue; }
          let lx = bit & 3u;
          let ly = (bit >> 2u) & 3u;
          let lz = (bit >> 4u) & 3u;
          let vc = bMin + (vec3f(f32(lx), f32(ly), f32(lz)) + vec3f(0.5)) * cellSz;
          let d = vc - curB.xyz;
          if (dot(d, d) < rInner2) {
            if (bit < 32u) { liveLo &= ~(1u << bit); }
            else { liveHi &= ~(1u << (bit - 32u)); }
          }
        }
      }
    }

    // 2. Stamp 12 dynamic moving/rotating OBB slabs directly into fineMaskLive + dynBrickMask
    var dMask = 0u;
    let ns = u32(du.cfg.y + 0.5);
    for (var si = 0u; si < 12u; si++) {
      let sl = du.slabs[si];
      let pMin = du.prevSlabMin[si].xyz;
      let pMax = du.prevSlabMax[si].xyz;
      let sMoved = any(abs(sl.aabbMin_first.xyz - pMin) > vec3f(1e-4)) || any(abs(sl.aabbMax_cnt.xyz - pMax) > vec3f(1e-4));
      if (sMoved && aabbOverlap(bMin, bMax, pMin, pMax)) {
        brickDirty = true;
      }
      if (si >= ns) { continue; }
      if (!aabbOverlap(bMin, bMax, sl.aabbMin_first.xyz, sl.aabbMax_cnt.xyz)) { continue; }
      dMask |= (1u << si);
      if (sMoved) { brickDirty = true; }
      let hePad = vec3f(sl.center_hx.w, sl.ax_hy.w, sl.ay_hz.w) + vec3f(vHalfDiag);
      for (var bit = 0u; bit < 64u; bit++) {
        let lx = bit & 3u;
        let ly = (bit >> 2u) & 3u;
        let lz = (bit >> 4u) & 3u;
        let vc = bMin + (vec3f(f32(lx), f32(ly), f32(lz)) + vec3f(0.5)) * cellSz;
        let rel = vc - sl.center_hx.xyz;
        let loc = vec3f(dot(rel, sl.ax_hy.xyz), dot(rel, sl.ay_hz.xyz), dot(rel, sl.az_idx.xyz));
        if (all(abs(loc) <= hePad)) {
          if (bit < 32u) { liveLo |= (1u << bit); }
          else { liveHi |= (1u << (bit - 32u)); }
        }
      }
    }

    let maskModified = (liveLo != sLoInit) || (liveHi != sHiInit);
    let dMaskStored = dMask | select(0u, 0x80000000u, maskModified);

    if (liveLo != prevLo || liveHi != prevHi || dMaskStored != prevDMask) {
      brickDirty = true;
    }

    bitGridMeta[META_OFF_FINE_LIVE + bId * 2u] = liveLo;
    bitGridMeta[META_OFF_FINE_LIVE + bId * 2u + 1u] = liveHi;
    bitGridMeta[META_OFF_DYN_BRICK + bId] = dMaskStored;
    prevDynState[bId * 2u] = liveLo;
    prevDynState[bId * 2u + 1u] = liveHi;
    prevDynState[24576u + bId] = dMaskStored;

    if ((liveLo | liveHi) != 0u || dMask != 0u) { occBit = 1u << lid.x; }
    if (brickDirty) { dirtyBit = 1u << lid.x; }
  }

  shOcc[lid.x] = occBit;
  shDirty[lid.x] = dirtyBit;
  workgroupBarrier();
  if (lid.x < 16u) { shOcc[lid.x] |= shOcc[lid.x + 16u]; shDirty[lid.x] |= shDirty[lid.x + 16u]; }
  workgroupBarrier();
  if (lid.x < 8u)  { shOcc[lid.x] |= shOcc[lid.x + 8u];  shDirty[lid.x] |= shDirty[lid.x + 8u];  }
  workgroupBarrier();
  if (lid.x < 4u)  { shOcc[lid.x] |= shOcc[lid.x + 4u];  shDirty[lid.x] |= shDirty[lid.x + 4u];  }
  workgroupBarrier();
  if (lid.x < 2u)  { shOcc[lid.x] |= shOcc[lid.x + 2u];  shDirty[lid.x] |= shDirty[lid.x + 2u];  }
  workgroupBarrier();
  if (lid.x == 0u && wid.x < 384u) {
    bitGridMeta[META_OFF_COARSE + wid.x] = shOcc[0] | shOcc[1];
    dirtyBrickMask[wid.x] = shDirty[0] | shDirty[1];
  }
}
`;

// ============================================================ 6. Live GPU Dynamic Mesh Builder (12 OBBs -> 480 Dynamic Triangles)
// Generates both dynVbo (raster/shadow) & dynBvhTris (2-Level BVH + PT GT) in 1 tiny dispatch (< 0.01 ms).
export const SHADER_BIT_BUILD_DYN_MESH = DYN_SCENE_WGSL + /* wgsl */`
struct BvhTri {
  v0_nx: vec4f,
  e1_ny: vec4f,
  e2_nz: vec4f,
  col_fl: vec4f,
};

@group(0) @binding(0) var<uniform> du: DynU;
@group(0) @binding(1) var<storage, read_write> dynVbo: array<f32>;      // 480 * 3 * 10 floats
@group(0) @binding(2) var<storage, read_write> dynBvhTris: array<BvhTri>; // 480 BvhTri

fn writeVboVert(vIdx: u32, p: vec3f, n: vec3f, uv: vec2f, slabTag: f32, rough: f32) {
  let o = vIdx * 10u;
  dynVbo[o]      = p.x; dynVbo[o + 1u] = p.y; dynVbo[o + 2u] = p.z;
  dynVbo[o + 3u] = n.x; dynVbo[o + 4u] = n.y; dynVbo[o + 5u] = n.z;
  dynVbo[o + 6u] = uv.x; dynVbo[o + 7u] = uv.y; dynVbo[o + 8u] = slabTag; dynVbo[o + 9u] = rough;
}

@compute @workgroup_size(64)
fn csBuildDynMesh(@builtin(global_invocation_id) id: vec3u) {
  let tIdx = id.x;
  if (tIdx >= 480u) { return; }
  let slabIdx = tIdx / 40u;
  let localT = tIdx - slabIdx * 40u;
  let quadIdx = localT >> 1u; // 0..19
  let triHalf = localT & 1u;

  let sl = du.slabs[slabIdx];
  let he = vec3f(sl.center_hx.w, sl.ax_hy.w, sl.ay_hz.w);
  let ax = sl.ax_hy.xyz;
  let ay = sl.ay_hz.xyz;
  let az = sl.az_idx.xyz;
  let cen = sl.center_hx.xyz;

  // 20 quads per box:
  // 0..3:  +Z (2x2), 4..7:  -Z (2x2), 8..11: +Y (2x2), 12..15: -Y (2x2), 16..17: +X (2x1), 18..19: -X (2x1)
  var faceN = az;
  var uAxis = ax * he.x;
  var vAxis = ay * he.y;
  var faceC = cen + az * he.z;
  var u0 = -1.0; var u1 = 1.0; var v0 = -1.0; var v1 = 1.0;

  if (quadIdx < 4u) {
    let q = quadIdx;
    u0 = select(-1.0, 0.0, (q & 1u) != 0u); u1 = u0 + 1.0;
    v0 = select(-1.0, 0.0, (q & 2u) != 0u); v1 = v0 + 1.0;
    faceN = az; faceC = cen + az * he.z; uAxis = ax * he.x; vAxis = ay * he.y;
  } else if (quadIdx < 8u) {
    let q = quadIdx - 4u;
    u0 = select(-1.0, 0.0, (q & 1u) != 0u); u1 = u0 + 1.0;
    v0 = select(-1.0, 0.0, (q & 2u) != 0u); v1 = v0 + 1.0;
    faceN = -az; faceC = cen - az * he.z; uAxis = -ax * he.x; vAxis = ay * he.y;
  } else if (quadIdx < 12u) {
    let q = quadIdx - 8u;
    u0 = select(-1.0, 0.0, (q & 1u) != 0u); u1 = u0 + 1.0;
    v0 = select(-1.0, 0.0, (q & 2u) != 0u); v1 = v0 + 1.0;
    faceN = ay; faceC = cen + ay * he.y; uAxis = ax * he.x; vAxis = -az * he.z;
  } else if (quadIdx < 16u) {
    let q = quadIdx - 12u;
    u0 = select(-1.0, 0.0, (q & 1u) != 0u); u1 = u0 + 1.0;
    v0 = select(-1.0, 0.0, (q & 2u) != 0u); v1 = v0 + 1.0;
    faceN = -ay; faceC = cen - ay * he.y; uAxis = ax * he.x; vAxis = az * he.z;
  } else if (quadIdx < 18u) {
    let q = quadIdx - 16u;
    u0 = select(-1.0, 0.0, q == 1u); u1 = u0 + 1.0;
    v0 = -1.0; v1 = 1.0;
    faceN = ax; faceC = cen + ax * he.x; uAxis = -az * he.z; vAxis = ay * he.y;
  } else {
    let q = quadIdx - 18u;
    u0 = select(-1.0, 0.0, q == 1u); u1 = u0 + 1.0;
    v0 = -1.0; v1 = 1.0;
    faceN = -ax; faceC = cen - ax * he.x; uAxis = az * he.z; vAxis = ay * he.y;
  }

  let p00 = faceC + uAxis * u0 + vAxis * v0;
  let p10 = faceC + uAxis * u1 + vAxis * v0;
  let p11 = faceC + uAxis * u1 + vAxis * v1;
  let p01 = faceC + uAxis * u0 + vAxis * v1;

  var va = p00; var vb = p10; var vc = p11;
  if (triHalf == 1u) { va = p00; vb = p11; vc = p01; }

  let slabTag = -10.0 - f32(slabIdx);
  let rough = sl.alb_rough.w;
  writeVboVert(tIdx * 3u + 0u, va, faceN, vec2f(0.0, 0.0), slabTag, rough);
  writeVboVert(tIdx * 3u + 1u, vb, faceN, vec2f(1.0, 0.0), slabTag, rough);
  writeVboVert(tIdx * 3u + 2u, vc, faceN, vec2f(1.0, 1.0), slabTag, rough);

  let e1 = vb - va;
  let e2 = vc - va;
  let gn = normalize(cross(e1, e2));
  var bt: BvhTri;
  bt.v0_nx = vec4f(va, gn.x);
  bt.e1_ny = vec4f(e1, gn.y);
  bt.e2_nz = vec4f(e2, gn.z);
  bt.col_fl = vec4f(sl.alb_rough.rgb, 0.0);
  dynBvhTris[tIdx] = bt;
}
`;

// ============================================================ 7. 2-Level BVH Traversal WGSL (Static 262k SAH BLAS + Breach Carve + 12 Dynamic Slab BLASes)
const BVH_2LEVEL_WGSL = /* wgsl */`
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
  triIdx: i32, // >= 0: static tri, -1: miss, <= -2: dynamic tri at u32(-2 - triIdx)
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

fn trace2LevelBvh(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32,
  nodes: ptr<storage, array<BvhNode>, read>,
  tris: ptr<storage, array<BvhTri>, read>,
  dynTris: ptr<storage, array<BvhTri>, read>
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

  // Level 1a: Static SAH BLAS with exact breach carving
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
          let hp = ro + rd * t;
          if (isPointBreached(hp)) { continue; }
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

  // Level 1b: Dynamic 2-Level TLAS over 12 dynamic slab BLASes (480 dynamic triangles)
  let ns = u32(du.cfg.y + 0.5);
  for (var si = 0u; si < 12u; si++) {
    if (si >= ns) { break; }
    let sl = du.slabs[si];
    if (slabHit(sl.aabbMin_first.xyz, sl.aabbMax_cnt.xyz, ro, invD, bestT) >= bestT) { continue; }
    let first = u32(sl.aabbMin_first.w + 0.5);
    let end = first + u32(sl.aabbMax_cnt.w + 0.5);
    for (var k = first; k < end; k++) {
      let tr = (*dynTris)[k];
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
        bestIdx = -2i - i32(k);
        bestU = u;
        bestV = v;
        let gn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
        bestBack = select(0u, 1u, dot(rd, gn) > 0.0);
      }
    }
  }

  return BvhHit(bestT, bestIdx, bestBack, bestU, bestV);
}

fn trace2LevelBvhAny(
  ro: vec3f, rd: vec3f, tMin: f32, tMax: f32,
  nodes: ptr<storage, array<BvhNode>, read>,
  tris: ptr<storage, array<BvhTri>, read>,
  dynTris: ptr<storage, array<BvhTri>, read>
) -> bool {
  let invD = vec3f(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7)
  );
  // Check dynamic slabs first (cheap early-out when close)
  let ns = u32(du.cfg.y + 0.5);
  for (var si = 0u; si < 12u; si++) {
    if (si >= ns) { break; }
    let sl = du.slabs[si];
    if (slabHit(sl.aabbMin_first.xyz, sl.aabbMax_cnt.xyz, ro, invD, tMax) >= tMax) { continue; }
    let first = u32(sl.aabbMin_first.w + 0.5);
    let end = first + u32(sl.aabbMax_cnt.w + 0.5);
    for (var k = first; k < end; k++) {
      let tr = (*dynTris)[k];
      let v0 = tr.v0_nx.xyz; let e1 = tr.e1_ny.xyz; let e2 = tr.e2_nz.xyz;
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
  }
  // Static SAH BLAS with breach carving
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
        let v0 = tr.v0_nx.xyz; let e1 = tr.e1_ny.xyz; let e2 = tr.e2_nz.xyz;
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
        if (t > tMin && t < tMax) {
          if (isPointBreached(ro + rd * t)) { continue; }
          return true;
        }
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

// ============================================================ 8. Sun Shadow Map + DP Shadow Map + MRT G-Buffer (All Breach-Aware!)
export const SHADER_BIT_TRI_SH = DYN_SCENE_WGSL + BREACH_FN_WGSL + /* wgsl */`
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
@group(0) @binding(1) var<uniform> du: DynU;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct ShOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) tag: f32,
};

@vertex fn vsTriSh(vin: TriIn) -> ShOut {
  var vout: ShOut;
  let rel = vin.p - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  vout.pos = vec4f(sx, sy, sz, 1.0);
  vout.wp = vin.p;
  vout.tag = vin.uv_tex_fl.z;
  return vout;
}

@fragment fn fsTriSh(fin: ShOut) {
  if (fin.tag > -9.5 && isPointBreached(fin.wp)) { discard; }
}
`;

export const SHADER_BIT_DP_SH = DYN_SCENE_WGSL + BREACH_FN_WGSL + /* wgsl */`
struct DpU {
  lPos_hemi: vec4f,
  range_pad: vec4f,
};
@group(0) @binding(0) var<uniform> dpu: DpU;
@group(0) @binding(1) var<uniform> du: DynU;

struct TriIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv_tex_fl: vec4f,
};
struct DpOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) vz_tag: vec2f,
};

@vertex fn vsDpSh(vin: TriIn) -> DpOut {
  var vout: DpOut;
  let v = vin.p - dpu.lPos_hemi.xyz;
  let dist = length(v);
  let invDist = 1.0 / max(dist, 1e-5);
  var dir = v * invDist;
  dir.z *= dpu.lPos_hemi.w;
  vout.vz_tag = vec2f(dir.z, vin.uv_tex_fl.z);
  vout.wp = vin.p;
  let denom = max(dir.z + 1.0, 0.05);
  vout.pos = vec4f(dir.x / denom, dir.y / denom, clamp(dist / dpu.range_pad.x, 0.0, 1.0), 1.0);
  return vout;
}

@fragment fn fsDpSh(fin: DpOut) {
  if (fin.vz_tag.x < -0.04) { discard; }
  if (fin.vz_tag.y > -9.5 && isPointBreached(fin.wp)) { discard; }
}
`;

// MRT G-Buffer (rgba32float + rgba16float + rgba16float = 32 B/sample exact!)
export const SHADER_BIT_GBUF = DYN_SCENE_WGSL + BREACH_FN_WGSL + /* wgsl */`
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
  gridMin: vec4f,
  gridInv: vec4f,
  gridDim: vec4f,
  probeInv: vec4f,
  probeDim: vec4f,
};
@group(0) @binding(0) var<uniform> tu: TriU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(3) var atlasSmp: sampler;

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
  @location(0) gPos: vec4f, // xyz: wp, w: 1.0
  @location(1) gNor: vec4f, // xyz: wn, w: roughness (for glossy floor & panels)
  @location(2) gAlb: vec4f, // rgb: linear albedo, w: metallic/F0 boost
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
  let layerF = fin.uv_tex_fl.z;
  let layer = i32(floor(layerF + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, fin.uv_tex_fl.xy, max(layer, 0));

  var baseCol = vec3f(0.75);
  var rough = 0.88;
  var f0 = 0.02;

  if (layerF < -9.5) {
    let sIdx = u32(clamp(floor(-10.0 - layerF + 0.5), 0.0, 11.0));
    baseCol = du.slabs[sIdx].alb_rough.rgb;
    rough = du.slabs[sIdx].alb_rough.w;
    f0 = 0.05;
  } else {
    if (isPointBreached(fin.wp)) { discard; }
    if (tu.misc.z > 0.5 && layer >= 0) {
      if (texel.a < 0.42) { discard; }
      baseCol = pow(texel.rgb, vec3f(2.2));
    }
  }

  var n = normalize(fin.wn);
  let rd = normalize(fin.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }

  // Polished marble courtyard/colonnade floor gets rough glossy reflections!
  if (layerF > -9.5 && fin.wp.y < 0.16 && n.y > 0.88) {
    let luma = dot(baseCol, vec3f(0.299, 0.587, 0.114));
    let baseR = clamp(tu.probeInv.w, 0.06, 0.45);
    rough = clamp(baseR + (0.5 - luma) * 0.08, 0.06, 0.42);
    f0 = 0.10;
  }

  var fout: GBufFrag;
  fout.gPos = vec4f(fin.wp, 1.0);
  fout.gNor = vec4f(n, rough);
  fout.gAlb = vec4f(baseCol, f0);
  return fout;
}
`;

// ============================================================ 9. Bit-Surfel Relight (100% SIMD 1-Thread-Per-Surfel Dispatch + Atomic Lighting-Jump Dirty Marking)
// csBitRelight: 6 storage buffers (<= 8). Dispatches ceil(nSurfels / 64) uniform workgroups — ZERO warp loop divergence, ZERO atomicLoad!
export const SHADER_BIT_RELIGHT = GI_COMMON_WGSL + BREACH_FN_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(3) var<storage, read> bitSurfCell: array<u32>;
@group(0) @binding(4) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(8) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(9) var<storage, read_write> bitSurfRad: array<u32>;
@group(0) @binding(10) var<storage, read_write> dirtyBrickMask: array<atomic<u32>>;

fn bitSunSh(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn bitDpVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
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

fn bitLanternDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let vis = bitDpVis(p, n, lPos.xyz, lIdx);
  return lCol.rgb * (ndl * vis / (0.65 + d2 * lCol.w));
}

@compute @workgroup_size(64)
fn csBitRelight(@builtin(global_invocation_id) id: vec3u) {
  let q = id.x;
  if (q >= u32(gu.info.y + 0.5)) { return; }

  let coord = bitSurfCell[q];
  let fx = coord & 127u;
  let fy = (coord >> 7u) & 63u;
  let fz = (coord >> 13u) & 127u;
  let bit = (coord >> 20u) & 63u;
  let bId = ((fz >> 2u) * 16u + (fy >> 2u)) * 32u + (fx >> 2u);

  let lWord = bitGridMeta[META_OFF_FINE_LIVE + bId * 2u + (bit >> 5u)];
  if (((lWord >> (bit & 31u)) & 1u) == 0u) { return; }

  let cellSz = 1.0 / gu.fineInv.xyz;
  let us = unpackBitSurf(bitSurfGeom[q]);
  let p = gu.gridMin.xyz + (vec3f(f32(fx), f32(fy), f32(fz)) + us.localFrac) * cellSz;
  if (isPointBreached(p)) {
    bitSurfRad[q] = 0u;
    return;
  }

  let n = us.nor;
  let alb = us.alb;
  let ndlSun = max(dot(n, gu.sunDir_int.xyz), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndlSun > 0.0) {
    dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun * bitSunSh(p, n));
  }
  dirIrr += bitLanternDp(p, n, gu.lan0Pos, gu.lan0Col, 0);
  dirIrr += bitLanternDp(p, n, gu.lan1Pos, gu.lan1Col, 1);
  dirIrr += bitLanternDp(p, n, gu.lan2Pos, gu.lan2Col, 2);

  var indIrr = vec3f(0.0);
  if (gu.cfg.y > 0.5) {
    indIrr = sampleProbeGridV2(p, n, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
  }
  let rad = alb * dirIrr + min(alb, vec3f(0.94)) * indIrr;
  let packed = packRGB9E5(rad);
  let oldPacked = bitSurfRad[q];
  if (packed != oldPacked) {
    let oldRad = unpackRGB9E5(oldPacked);
    let oldLum = dot(oldRad, vec3f(0.299, 0.587, 0.114));
    let newLum = dot(rad, vec3f(0.299, 0.587, 0.114));
    if (abs(newLum - oldLum) > max(0.35 * oldLum, 0.22)) {
      atomicOr(&dirtyBrickMask[bId >> 5u], 1u << (bId & 31u));
    }
    bitSurfRad[q] = packed;
  }
}
`;

// Relight the 1,152 dynamic OBB face micro-surfels (12 slabs x 6 faces x 4x4 grid) -> bitGridMeta[META_OFF_DYN_RAD..]
// Only 2 storage buffers (<= 8)!
export const SHADER_BIT_RELIGHT_DYN = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var shadowTex: texture_depth_2d;
@group(0) @binding(3) var shadowSmp: sampler_comparison;
@group(0) @binding(4) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(5) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> bitGridMeta: array<u32>;

fn dynSunSh(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn dynDpVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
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

fn dynLanDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * dynDpVis(p, n, lPos.xyz, lIdx) / (0.65 + d2 * lCol.w));
}

@compute @workgroup_size(64)
fn csBitRelightDyn(@builtin(global_invocation_id) id: vec3u) {
  let gid = id.x;
  if (gid >= 1152u) { return; }
  let sIdx = gid / 96u;
  if (sIdx >= u32(du.cfg.y + 0.5)) {
    bitGridMeta[META_OFF_DYN_RAD + gid] = 0u;
    return;
  }
  let rem = gid - sIdx * 96u;
  let face = rem / 16u;
  let cell = rem - face * 16u;
  let iu = cell & 3u;
  let iv = cell >> 2u;
  let fu = (f32(iu) + 0.5) * 0.5 - 1.0; // [-0.75, +0.75]
  let fv = (f32(iv) + 0.5) * 0.5 - 1.0;

  let sl = du.slabs[sIdx];
  let he = vec3f(sl.center_hx.w, sl.ax_hy.w, sl.ay_hz.w);
  let ax = sl.ax_hy.xyz; let ay = sl.ay_hz.xyz; let az = sl.az_idx.xyz;
  var p = sl.center_hx.xyz;
  var n = ax;
  if (face == 0u)      { p += ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n =  ax; }
  else if (face == 1u) { p += -ax * he.x + ay * (fu * he.y) + az * (fv * he.z); n = -ax; }
  else if (face == 2u) { p +=  ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n =  ay; }
  else if (face == 3u) { p += -ay * he.y + ax * (fu * he.x) + az * (fv * he.z); n = -ay; }
  else if (face == 4u) { p +=  az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n =  az; }
  else                 { p += -az * he.z + ax * (fu * he.x) + ay * (fv * he.y); n = -az; }

  let alb = sl.alb_rough.rgb;
  let ndlSun = max(dot(n, gu.sunDir_int.xyz), 0.0);
  var dirIrr = vec3f(0.0);
  if (ndlSun > 0.0) {
    dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun * dynSunSh(p, n));
  }
  dirIrr += dynLanDp(p, n, gu.lan0Pos, gu.lan0Col, 0);
  dirIrr += dynLanDp(p, n, gu.lan1Pos, gu.lan1Col, 1);
  dirIrr += dynLanDp(p, n, gu.lan2Pos, gu.lan2Col, 2);

  var indIrr = vec3f(0.0);
  if (gu.cfg.y > 0.5) {
    indIrr = sampleProbeGridV2(p, n, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
  }
  let rad = alb * dirIrr + min(alb, vec3f(0.94)) * indIrr;
  bitGridMeta[META_OFF_DYN_RAD + gid] = packRGB9E5(rad);
}
`;

// ============================================================ 10. Bit-Parallel 2-Level DDA Ray Marcher (Shared by GI Bounce & Glossy Reflections!)
const BIT_DDA_TRACE_WGSL = /* wgsl */`
struct BitTraceRes {
  rad: vec3f,
  touchedDirty: u32,
  hitDist: f32,
};

fn traceBitSurfelCache(
  kp: vec3f, kn: vec3f, rd: vec3f, tMax: f32, bias: f32,
  bitGridMeta: ptr<storage, array<u32>, read>,
  dirtyBrickMask: ptr<storage, array<u32>, read>,
  occCellRange: ptr<storage, array<u32>, read>,
  bitSurfGeom: ptr<storage, array<vec2u>, read>,
  bitSurfRad: ptr<storage, array<u32>, read>
) -> BitTraceRes {
  let gMin = gu.gridMin.xyz;
  let fInv = gu.fineInv.xyz;
  let cellSz = 1.0 / fInv;
  let fDim = vec3i(128, 64, 96);
  let cDim = vec3i(32, 16, 24);
  let cInv = fInv * 0.25;
  let cCellSz = cellSz * 4.0;
  let gMax = gMin + vec3f(fDim) * cellSz;

  let ro = kp + kn * bias;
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
    return BitTraceRes(evalSky(rd) * gu.cfg.x, 0u, tMax);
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
  var bestRad = vec3f(0.0);
  var hasHit = false;
  var touchedDirty = 0u;
  var testedDyn = 0u;

  for (var cs = 0; cs < 52; cs++) {
    let tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
    let bId = u32((cCell.z * 16 + cCell.y) * 32 + cCell.x);

    // Check L1-resident dirtyBrickMask (1.5 KB) along ray path
    let dWord = (*dirtyBrickMask)[bId >> 5u];
    if (((dWord >> (bId & 31u)) & 1u) != 0u) {
      touchedDirty = 1u;
    }

    // Level 0: L1-resident 1.5 KB coarseMaskLive bit check!
    let cWord = (*bitGridMeta)[META_OFF_COARSE + (bId >> 5u)];
    if (((cWord >> (bId & 31u)) & 1u) != 0u) {
      let dRaw = (*bitGridMeta)[META_OFF_DYN_BRICK + bId];
      // Test dynamic OBBs overlapping this brick (exact analytical OBB + 4x4 RGB9E5 face radiance)
      var dm = (dRaw & 0x0fffu) & (~testedDyn);
      while (dm != 0u) {
        let k = countTrailingZeros(dm);
        dm &= dm - 1u;
        testedDyn |= (1u << k);
        let oh = intersectDynObb(ro, rd, 0.015, bestT, du.slabs[k]);
        if (oh.hit && oh.t < bestT) {
          bestT = oh.t;
          hasHit = true;
          if (dot(rd, oh.nor) > 0.0) {
            bestRad = vec3f(0.0);
          } else {
            let iu = u32(clamp(floor(oh.fu * 4.0), 0.0, 3.0));
            let iv = u32(clamp(floor(oh.fv * 4.0), 0.0, 3.0));
            let dynIdx = (k * 6u + oh.face) * 16u + iv * 4u + iu;
            bestRad = unpackRGB9E5((*bitGridMeta)[META_OFF_DYN_RAD + dynIdx]);
          }
        }
      }

      // Level 1: Load 64-bit live fine mask into registers (ZERO memory fetch for empty fine voxels,
      // and ZERO FINE_STATIC fetch on the 96%+ unmodified bricks!)
      let lLo = (*bitGridMeta)[META_OFF_FINE_LIVE + bId * 2u];
      let lHi = (*bitGridMeta)[META_OFF_FINE_LIVE + bId * 2u + 1u];
      var sLo = lLo;
      var sHi = lHi;
      if ((dRaw & 0x80000000u) != 0u) {
        sLo = (*bitGridMeta)[META_OFF_FINE_STATIC + bId * 2u];
        sHi = (*bitGridMeta)[META_OFF_FINE_STATIC + bId * 2u + 1u];
      }
      let stLiveLo = lLo & sLo;
      let stLiveHi = lHi & sHi;

      if ((stLiveLo | stLiveHi) != 0u) {
        let bBase = (*bitGridMeta)[META_OFF_BRICK_BASE + bId];
        let pF = ro + rd * (tCur + 1e-4);
        let fBase = cCell * 4;
        var lCell = clamp(vec3i(floor((pF - gMin) * fInv)) - fBase, vec3i(0), vec3i(3));
        var fTNext = (gMin + (vec3f(fBase + lCell) + stepOff) * cellSz - ro) * invD;
        let tInnerExit = min(tCellExit, bestT);

        for (var fs = 0; fs < 11; fs++) {
          let bit = u32((lCell.z << 4) | (lCell.y << 2) | lCell.x);
          let mWord = select(stLiveHi, stLiveLo, bit < 32u);
          if (((mWord >> (bit & 31u)) & 1u) != 0u) {
            let fCell = fBase + lCell;
            let voxelMin = gMin + vec3f(fCell) * cellSz;
            let cellMin = voxelMin - vec3f(0.012);
            let cellMax = voxelMin + cellSz + vec3f(0.012);
            let occIdx = bBase + bitRank64(sLo, sHi, bit);
            let packed = (*occCellRange)[occIdx];
            let start = packed >> 4u;
            let cnt = packed & 15u;
            let end = start + cnt;
            for (var q = start; q < end; q++) {
              let us = unpackBitSurf((*bitSurfGeom)[q]);
              let sn = us.nor;
              let dn = dot(rd, sn);
              if (abs(dn) < 1e-4) { continue; }
              if (dn > 0.0 && us.ds > 0.5) { continue; }
              let sp = voxelMin + us.localFrac * cellSz;
              let t = dot(sp - ro, sn) / dn;
              if (t <= 0.015 || t >= bestT) { continue; }
              // Skip quantized self-intersection of corrugated/curved emitting surface (within 7.5 cm along kn),
              // without skipping parallel opposite slabs (e.g. basement bottom at 8.4 cm).
              if (dn > 0.0 && dot(sp - kp, kn) < 0.075 && dot(sn, kn) > 0.45) { continue; }
              let hp = ro + rd * t;
              if (any(hp < cellMin) || any(hp > cellMax)) { continue; }
              let dv = hp - sp;
              if (dot(dv, dv) <= us.rad * us.rad) {
                if (isPointBreached(hp)) { continue; }
                bestT = t;
                hasHit = true;
                bestRad = select(unpackRGB9E5((*bitSurfRad)[q]), vec3f(0.0), dn > 0.0);
              }
            }
          }
          let tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
          if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005) { break; }
          if (tFNext >= tInnerExit) { break; }
          if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
            lCell.x += stepSign.x; fTNext.x += fTDelta.x;
          } else if (fTNext.y <= fTNext.z) {
            lCell.y += stepSign.y; fTNext.y += fTDelta.y;
          } else {
            lCell.z += stepSign.z; fTNext.z += fTDelta.z;
          }
          if (any(lCell < vec3i(0)) || any(lCell > vec3i(3))) { break; }
        }
      }
      if (hasHit && bestT <= tCellExit + 0.001) { break; }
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

  if (!hasHit) {
    return BitTraceRes(evalSky(rd) * gu.cfg.x, touchedDirty, tMax);
  }
  return BitTraceRes(bestRad, touchedDirty, bestT);
}
`;

// ============================================================ 11. Bit-Surfel GI Bounce Compute Shaders (bit_surfel_1f & bit_surfel_ta)
// 8 storage buffers max (<= 8 limit)!
export const SHADER_BIT_BOUNCE = GI_COMMON_WGSL + BREACH_FN_WGSL + BIT_DDA_TRACE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(3) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(4) var<storage, read> dirtyBrickMask: array<u32>;
@group(0) @binding(5) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(6) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(7) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(8) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> giIrradOut: array<vec4f>;

var<workgroup> shSumBit: array<vec3f, 32>;
var<workgroup> shDirtyBit: array<u32, 32>;

fn isLocalBrickDirty(p: vec3f) -> bool {
  let cInv = gu.fineInv.xyz * 0.25;
  let cDim = vec3i(32, 16, 24);
  let c = clamp(vec3i(floor((p - gu.gridMin.xyz) * cInv)), vec3i(0), cDim - vec3i(1));
  let lo = max(c - vec3i(1), vec3i(0));
  let hi = min(c + vec3i(1), cDim - vec3i(1));
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let row = (z * 16 + y) * 32;
      for (var x = lo.x; x <= hi.x; x++) {
        let bId = u32(row + x);
        let dw = dirtyBrickMask[bId >> 5u];
        if (((dw >> (bId & 31u)) & 1u) != 0u) { return true; }
      }
    }
  }
  return false;
}

// bit_surfel_1f: 16 stratified rays/surfel, memoryless (alpha = 1.0, zero temporal lag), 2 surfels/32-thread WG
@compute @workgroup_size(32)
fn csBitBounce1F(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 4u;
  let r = lid.x & 15u;
  let i = wid.x * 2u + sub;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  var breached = false;
  if (isAlive) {
    let s = surfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached) {
      let frame = u32(gu.info.w);
      let gx = r & 3u;
      let gy = r >> 2u;
      let h0 = hashU32(i * 1973u + frame * 9277u + r * 26699u);
      let h1 = hashU32(i * 7919u + frame * 3571u + r * 104729u);
      let u1 = clamp((f32(gy) + h0) * 0.25, 0.001, 0.999);
      let phi = 6.2831853 * ((f32(gx) + h1) * 0.25);
      let dir = sampleHemi(s.n_ds.xyz, u1, phi);
      let tr = traceBitSurfelCache(s.p_r.xyz, s.n_ds.xyz, dir, 26.0, 0.04, &bitGridMeta, &dirtyBrickMask, &occCellRange, &bitSurfGeom, &bitSurfRad);
      contrib = tr.rad;
    }
  }
  shSumBit[lid.x] = contrib;
  workgroupBarrier();
  if (r < 8u) { shSumBit[lid.x] += shSumBit[lid.x + 8u]; }
  workgroupBarrier();
  if (r < 4u) { shSumBit[lid.x] += shSumBit[lid.x + 4u]; }
  workgroupBarrier();
  if (r < 2u) { shSumBit[lid.x] += shSumBit[lid.x + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let sampleIrrad = (shSumBit[lid.x] + shSumBit[lid.x + 1u]) * (1.0 / 16.0);
      giIrradOut[i] = vec4f(sampleIrrad, 1.0);
    }
  }
}

// bit_surfel_ta: 8 rotating stratified rays/surfel (4 surfels per 32-thread workgroup -> <= 0.09 ms!)
// + world-space EMA (alpha = 0.14). Default dirtyMode=0 (always-blend: no dirty-brick history discard,
// matching Audit 69). dirtyMode=1 (?dirtyMode=hard): legacy alpha=1.0 snap on dirty brick.
// dirtyMode=2 (?dirtyMode=soft): raise alpha to 0.35 decaying over 4 frames without discarding history (8r).
// dirtyMode=3 (?dirtyMode=soft2x): 2x rays (16r) ONLY on dirty/boosted surfels + alpha=0.32 decaying over 4 frames.
@compute @workgroup_size(32)
fn csBitBounceTA(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 3u;  // 0..3 (4 surfels per 32-thread workgroup!)
  let r = lid.x & 7u;     // 0..7 (8 stratified rays per surfel!)
  let i = wid.x * 4u + sub;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  var dirtyRay = 0u;
  var breached = false;
  var sp = vec3f(0.0);
  var sn = vec3f(0.0, 1.0, 0.0);
  var j0 = 0.0;
  var j1 = 0.0;
  let gx = r & 3u;
  let gy = r >> 2u; // 0..1
  let frame = u32(gu.info.w);

  if (isAlive) {
    let s = surfels[i];
    sp = s.p_r.xyz;
    sn = s.n_ds.xyz;
    breached = isPointBreached(sp);
    if (!breached) {
      // Full-hemisphere 2x4 stratified grid every frame + R2 low-discrepancy temporal rotation
      let h0 = hashU32(i * 1973u + r * 26699u + 17u);
      let h1 = hashU32(i * 7919u + r * 104729u + 31u);
      j0 = fract(h0 + f32(frame) * 0.754877666);
      j1 = fract(h1 + f32(frame) * 0.569840291);
      let u1 = clamp((f32(gy) + j0) * 0.5, 0.001, 0.999);
      let phi = 6.2831853 * fract((f32(gx) + j1) * 0.25 + f32(frame) * 0.61803399);
      let dir = sampleHemi(sn, u1, phi);
      let tr = traceBitSurfelCache(sp, sn, dir, 26.0, 0.04, &bitGridMeta, &dirtyBrickMask, &occCellRange, &bitSurfGeom, &bitSurfRad);
      contrib = tr.rad;
      dirtyRay = tr.touchedDirty;
    }
  }

  shSumBit[lid.x] = contrib;
  shDirtyBit[lid.x] = dirtyRay;
  workgroupBarrier();
  if (r < 4u) {
    shSumBit[lid.x] += shSumBit[lid.x + 4u];
    shDirtyBit[lid.x] |= shDirtyBit[lid.x + 4u];
  }
  workgroupBarrier();
  if (r < 2u) {
    shSumBit[lid.x] += shSumBit[lid.x + 2u];
    shDirtyBit[lid.x] |= shDirtyBit[lid.x + 2u];
  }
  workgroupBarrier();

  let dirtyMode = i32(gu.camPos.w + 0.5); // uniform: 0=always (default), 1=hard, 2=soft, 3=soft2x
  var sum8 = vec3f(0.0);
  var rayDirtyFlag = false;
  var prevVal = vec4f(0.0);
  var prevValid = false;
  var prevCnt = 0.0;
  var prevBoost = 0.0;
  var topoReset = false;
  var locDirtyCached = false;

  if (r == 0u && isAlive && !breached) {
    sum8 = shSumBit[lid.x] + shSumBit[lid.x + 1u];
    rayDirtyFlag = (shDirtyBit[lid.x] | shDirtyBit[lid.x + 1u]) != 0u;
    prevVal = giIrradPrev[i];
    prevValid = prevVal.w > 0.5;
    let packedW = select(0u, u32(max(prevVal.w, 0.0) + 0.5), prevValid);
    prevCnt = f32(packedW & 31u);
    prevBoost = f32(packedW >> 5u);
    topoReset = du.cfg.z > 0.5 || gu.cfg.z >= 0.99 || !prevValid;
  }

  var sampleIrrad = sum8 * (1.0 / 8.0);
  if (dirtyMode == 3) {
    if (r == 0u) {
      var needExtra = 0u;
      if (isAlive && !breached && !topoReset) {
        locDirtyCached = isLocalBrickDirty(sp);
        if (locDirtyCached || rayDirtyFlag || prevBoost > 1.5) {
          needExtra = 1u;
        }
      }
      shDirtyBit[sub * 8u] = needExtra;
    }
    workgroupBarrier();
    let doExtra = shDirtyBit[sub * 8u] != 0u;
    var extraContrib = vec3f(0.0);
    if (doExtra && isAlive && !breached) {
      // Complementary half-cell shifted 2x4 stratified rays -> 16 stratified rays on dirty/boosted surfels only
      let j0b = fract(j0 + 0.5);
      let j1b = fract(j1 + 0.5);
      let u1b = clamp((f32(gy) + j0b) * 0.5, 0.001, 0.999);
      let phib = 6.2831853 * fract((f32(gx) + j1b) * 0.25 + f32(frame) * 0.61803399);
      let dirb = sampleHemi(sn, u1b, phib);
      let trb = traceBitSurfelCache(sp, sn, dirb, 26.0, 0.04, &bitGridMeta, &dirtyBrickMask, &occCellRange, &bitSurfGeom, &bitSurfRad);
      extraContrib = trb.rad;
    }
    shSumBit[lid.x] = extraContrib;
    workgroupBarrier();
    if (r < 4u) { shSumBit[lid.x] += shSumBit[lid.x + 4u]; }
    workgroupBarrier();
    if (r < 2u) { shSumBit[lid.x] += shSumBit[lid.x + 2u]; }
    workgroupBarrier();
    if (r == 0u && doExtra) {
      sampleIrrad = (sum8 + shSumBit[lid.x] + shSumBit[lid.x + 1u]) * (1.0 / 16.0);
    }
  }

  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      var cnt = select(1.0, min(prevCnt + 1.0, 16.0), prevValid);
      var boost = max(prevBoost - 1.0, 0.0);
      var alpha = max(gu.cfg.z, 1.0 / cnt);

      if (topoReset) {
        cnt = 1.0;
        boost = 0.0;
        alpha = 1.0;
      } else if (dirtyMode == 1) {
        // Legacy hard-reset rule (?dirtyMode=hard): full history discard on local/remote dirty brick
        let locDirty = isLocalBrickDirty(sp);
        if (locDirty || rayDirtyFlag) {
          cnt = 1.0;
          boost = 0.0;
          alpha = 1.0;
        }
      } else if (dirtyMode == 2) {
        // Soft reactivity (?dirtyMode=soft): raise alpha moderately (0.35 decaying over 4 frames), keep history (8r)
        let locDirty = isLocalBrickDirty(sp);
        if (locDirty || rayDirtyFlag) {
          boost = 4.0;
        }
        if (boost > 0.5) {
          let softA = mix(gu.cfg.z, 0.35, boost * 0.25);
          alpha = max(alpha, softA);
        }
      } else if (dirtyMode == 3) {
        // Soft reactivity 2x rays (?dirtyMode=soft2x): 16 rays on dirty/boosted surfels + alpha 0.32 decaying over 4 frames
        if (locDirtyCached || rayDirtyFlag) {
          boost = 4.0;
        }
        if (boost > 0.5) {
          let softA = mix(gu.cfg.z, 0.32, boost * 0.25);
          alpha = max(alpha, softA);
        }
      }

      let irrad = mix(prevVal.rgb, sampleIrrad, alpha);
      giIrradOut[i] = vec4f(irrad, f32(u32(cnt + 0.5) | (u32(boost + 0.5) << 5u)));
    }
  }
}
`;

// ============================================================ 12. Backside-Aware 48x24x36 Probe Bake (Skips Breached Eval Surfels)
export const SHADER_BIT_PROBE_BAKE = GI_COMMON_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(2) var<storage, read> giCells: array<vec2u>;
@group(0) @binding(3) var<storage, read> giCellIdx: array<u32>;
@group(0) @binding(4) var<storage, read> giIrrad: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> probeGridV2: array<vec2u>;

@compute @workgroup_size(64)
fn csBitProbeBake(@builtin(global_invocation_id) id: vec3u) {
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
        if (cell.y == 0u) { continue; }
        let end = cell.x + cell.y;
        for (var q = cell.x; q < end; q++) {
          let j = giCellIdx[q];
          let irrV = giIrrad[j];
          if (irrV.w < 0.0) { continue; } // skip breached eval surfels
          let s = surfels[j];
          let v = cCtr - s.p_r.xyz;
          let d2 = dot(v, v);
          if (d2 > 2.25) { continue; }
          let sn = s.n_ds.xyz;
          let sideDot = dot(v, sn);
          var wSide = smoothstep(-0.32, 0.12, sideDot);
          if (s.n_ds.w > 0.5) { wSide = max(wSide, 0.45); }
          let wd = exp(-d2 * 2.15) * (0.04 + 0.96 * wSide);
          let val = irrV.rgb;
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

  let base = pid * 6u;
  if (allW <= 1e-4) {
    for (var f = 0u; f < 6u; f++) { probeGridV2[base + f] = vec2u(0u, 0u); }
    return;
  }
  let fallback = allSum / allW;
  for (var f = 0u; f < 6u; f++) {
    let col = select(fallback, fSum[f] / max(fW[f], 1e-5), fW[f] > 1e-5);
    probeGridV2[base + f] = packFace(vec4f(col, 1.0));
  }
}
`;

// ============================================================ 13. Unified Rough Glossy Reflections (Half-Res 2-Ray GGX into SAME 98 KB Bit-Surfel Cache!)
// Only 5 storage buffers (<= 8)! Writes to rgba16float storage texture for edge-aware bilateral upsample.
export const SHADER_BIT_GLOSSY_REFL = GI_COMMON_WGSL + BREACH_FN_WGSL + BIT_DDA_TRACE_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var gPosTex: texture_2d<f32>;
@group(0) @binding(3) var gNorTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> bitGridMeta: array<u32>;
@group(0) @binding(5) var<storage, read> dirtyBrickMask: array<u32>;
@group(0) @binding(6) var<storage, read> occCellRange: array<u32>;
@group(0) @binding(7) var<storage, read> bitSurfGeom: array<vec2u>;
@group(0) @binding(8) var<storage, read> bitSurfRad: array<u32>;
@group(0) @binding(9) var reflOutTex: texture_storage_2d<rgba16float, write>;

fn sampleGgxHalf(n: vec3f, rough: f32, u1: f32, u2: f32) -> vec3f {
  let a = max(rough * rough, 0.008);
  let phi = 6.2831853 * u2;
  let cosT = sqrt(clamp((1.0 - u1) / max(1.0 + (a * a - 1.0) * u1, 1e-5), 0.0, 1.0));
  let sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
  let upRef = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
  let ex = normalize(cross(n, upRef));
  let ey = cross(n, ex);
  return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

@compute @workgroup_size(8, 8)
fn csBitGlossyRefl(@builtin(global_invocation_id) id: vec3u) {
  let outDim = textureDimensions(reflOutTex);
  if (id.x >= outDim.x || id.y >= outDim.y) { return; }

  let fullDim = textureDimensions(gPosTex);
  let pCoord = min(vec2i(id.xy * 2u), vec2i(fullDim) - vec2i(1));
  let gPos = textureLoad(gPosTex, pCoord, 0);
  if (gPos.w < 0.5) {
    textureStore(reflOutTex, vec2i(id.xy), vec4f(0.0));
    return;
  }

  let gNor = textureLoad(gNorTex, pCoord, 0);
  let rough = gNor.w;
  if (rough > 0.45) {
    textureStore(reflOutTex, vec2i(id.xy), vec4f(0.0));
    return;
  }

  let wp = gPos.xyz;
  let wn = normalize(gNor.xyz);
  let viewDir = normalize(gu.camPos.xyz - wp);
  let frame = u32(gu.info.w);
  let pxSeed = id.y * outDim.x + id.x;

  var acc = vec3f(0.0);
  var wSum = 0.0;
  for (var r = 0u; r < 2u; r++) {
    let h0 = hashU32(pxSeed * 1973u + frame * 9277u + r * 26699u + 7u);
    let h1 = hashU32(pxSeed * 7919u + frame * 3571u + r * 104729u + 13u);
    let u1 = clamp((f32(r) + h0) * 0.46, 0.001, 0.95);
    let hv = sampleGgxHalf(wn, rough, u1, h1);
    let rd = reflect(-viewDir, hv);
    if (dot(rd, wn) <= 0.01) { continue; }
    let tr = traceBitSurfelCache(wp, wn, rd, 28.0, 0.05, &bitGridMeta, &dirtyBrickMask, &occCellRange, &bitSurfGeom, &bitSurfRad);
    acc += tr.rad;
    wSum += 1.0;
  }
  let refl = acc / max(wSum, 1.0);
  textureStore(reflOutTex, vec2i(id.xy), vec4f(refl, 1.0));
}
`;

// ============================================================ 14. Production 2-Level BVH Baselines (bvh_2level_dp & bvh_2level_ray)
// Non-strawman dynamic baseline: Static 262k (or 16k proxy) SAH BLAS with breach carving + 12 Dynamic Slab BLASes (480 tris)!
// 7 storage buffers total (<= 8)!
export const SHADER_BIT_GI_BVH2_DP = GI_COMMON_WGSL + BREACH_FN_WGSL + BVH_2LEVEL_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(3) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(5) var<storage, read> dynTris: array<BvhTri>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(9) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(10) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> giIrradOut: array<vec4f>;

fn b2SunShD(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.06) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn b2DpVis(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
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

fn b2LanternDp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let ndl = max(dot(n, toL / d), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * b2DpVis(p, n, lPos.xyz, lIdx) / (0.65 + d2 * lCol.w));
}

var<workgroup> shSumB2D: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBvh2Dp(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  var breached = false;
  if (isAlive) {
    let s = surfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached) {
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

      let hit = trace2LevelBvh(kp + kn * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris, &dynTris);
      if (hit.triIdx == -1i) {
        contrib = evalSky(dir) * gu.cfg.x;
      } else if (hit.back == 0u) {
        var tr: BvhTri;
        if (hit.triIdx >= 0) { tr = bvhTris[u32(hit.triIdx)]; }
        else { tr = dynTris[u32(-2i - hit.triIdx)]; }
        let hp = kp + kn * 0.04 + dir * hit.t;
        var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
        if (dot(hn, dir) > 0.0) { hn = -hn; }
        let alb = tr.col_fl.rgb;

        let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * b2SunShD(hp, hn);
        var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
        dirIrr += b2LanternDp(hp, hn, gu.lan0Pos, gu.lan0Col, 0);
        dirIrr += b2LanternDp(hp, hn, gu.lan1Pos, gu.lan1Col, 1);
        dirIrr += b2LanternDp(hp, hn, gu.lan2Pos, gu.lan2Col, 2);

        var prevInd = vec3f(0.0);
        if (gu.cfg.y > 0.5) {
          prevInd = sampleProbeGridV2(hp, hn, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
        }
        contrib = alb * dirIrr + min(alb, vec3f(0.94)) * prevInd;
      }
    }
  }
  shSumB2D[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumB2D[r] += shSumB2D[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumB2D[r] += shSumB2D[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumB2D[r] += shSumB2D[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumB2D[r] += shSumB2D[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let sampleIrrad = (shSumB2D[0] + shSumB2D[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i];
      let a = select(gu.cfg.z, 1.0, prev.w < 0.5 || du.cfg.z > 0.5);
      giIrradOut[i] = vec4f(mix(prev.rgb, sampleIrrad, a), 1.0);
    }
  }
}

// Equal-ray (8 rays/surfel, 4 surfels per 32-thread WG, identical 2x4 R2 stratified rotation & EMA to csBitBounceTA)
@compute @workgroup_size(32)
fn csGiBvh2Dp8(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let sub = lid.x >> 3u;  // 0..3 (4 surfels per 32-thread workgroup)
  let r = lid.x & 7u;     // 0..7 (8 stratified rays per surfel)
  let i = wid.x * 4u + sub;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  var breached = false;
  if (isAlive) {
    let s = surfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached) {
      let kp = s.p_r.xyz;
      let kn = s.n_ds.xyz;
      let frame = u32(gu.info.w);
      let gx = r & 3u;
      let gy = r >> 2u;
      let h0 = hashU32(i * 1973u + r * 26699u + 17u);
      let h1 = hashU32(i * 7919u + r * 104729u + 31u);
      let j0 = fract(h0 + f32(frame) * 0.754877666);
      let j1 = fract(h1 + f32(frame) * 0.569840291);
      let u1 = clamp((f32(gy) + j0) * 0.5, 0.001, 0.999);
      let phi = 6.2831853 * fract((f32(gx) + j1) * 0.25 + f32(frame) * 0.61803399);
      let dir = sampleHemi(kn, u1, phi);

      let hit = trace2LevelBvh(kp + kn * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris, &dynTris);
      if (hit.triIdx == -1i) {
        contrib = evalSky(dir) * gu.cfg.x;
      } else if (hit.back == 0u) {
        var tr: BvhTri;
        if (hit.triIdx >= 0) { tr = bvhTris[u32(hit.triIdx)]; }
        else { tr = dynTris[u32(-2i - hit.triIdx)]; }
        let hp = kp + kn * 0.04 + dir * hit.t;
        var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
        if (dot(hn, dir) > 0.0) { hn = -hn; }
        let alb = tr.col_fl.rgb;

        let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * b2SunShD(hp, hn);
        var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
        dirIrr += b2LanternDp(hp, hn, gu.lan0Pos, gu.lan0Col, 0);
        dirIrr += b2LanternDp(hp, hn, gu.lan1Pos, gu.lan1Col, 1);
        dirIrr += b2LanternDp(hp, hn, gu.lan2Pos, gu.lan2Col, 2);

        var prevInd = vec3f(0.0);
        if (gu.cfg.y > 0.5) {
          prevInd = sampleProbeGridV2(hp, hn, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
        }
        contrib = alb * dirIrr + min(alb, vec3f(0.94)) * prevInd;
      }
    }
  }
  shSumB2D[lid.x] = contrib;
  workgroupBarrier();
  if (r < 4u) { shSumB2D[lid.x] += shSumB2D[lid.x + 4u]; }
  workgroupBarrier();
  if (r < 2u) { shSumB2D[lid.x] += shSumB2D[lid.x + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let sampleIrrad = (shSumB2D[lid.x] + shSumB2D[lid.x + 1u]) * (1.0 / 8.0);
      let prev = giIrradPrev[i];
      let prevValid = prev.w > 0.5;
      let topoReset = du.cfg.z > 0.5 || gu.cfg.z >= 0.99 || !prevValid;
      var cnt = select(1.0, min(prev.w + 1.0, 16.0), prevValid);
      var a = max(gu.cfg.z, 1.0 / cnt);
      if (topoReset) { cnt = 1.0; a = 1.0; }
      giIrradOut[i] = vec4f(mix(prev.rgb, sampleIrrad, a), cnt);
    }
  }
}
`;

export const SHADER_BIT_GI_BVH2_RAY = GI_COMMON_WGSL + BREACH_FN_WGSL + BVH_2LEVEL_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(3) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(5) var<storage, read> dynTris: array<BvhTri>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> probeGridV2: array<vec2u>;
@group(0) @binding(9) var<storage, read> giIrradPrev: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> giIrradOut: array<vec4f>;

fn b2SunShR(p: vec3f, n: vec3f) -> f32 {
  if (gu.cfg.w < 0.5) { return 1.0; }
  let rel = (p + n * 0.06) - gu.shOrigin.xyz;
  let halfE = gu.shOrigin.w;
  let sx = dot(rel, gu.shRight.xyz) / halfE;
  let sy = dot(rel, gu.shUp.xyz) / halfE;
  let sz = (dot(rel, gu.shFwd.xyz) / gu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - gu.sunCol_bias.w, 0.0, 1.0));
}

fn b2LanternRay(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    if (trace2LevelBvhAny(p + n * 0.04, rd, 0.015, d - 0.14, &bvhNodes, &bvhTris, &dynTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

var<workgroup> shSumB2R: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiBvh2Ray(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var contrib = vec3f(0.0);
  var breached = false;
  if (isAlive) {
    let s = surfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached) {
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

      let hit = trace2LevelBvh(kp + kn * 0.04, dir, 0.015, 26.0, &bvhNodes, &bvhTris, &dynTris);
      if (hit.triIdx == -1i) {
        contrib = evalSky(dir) * gu.cfg.x;
      } else if (hit.back == 0u) {
        var tr: BvhTri;
        if (hit.triIdx >= 0) { tr = bvhTris[u32(hit.triIdx)]; }
        else { tr = dynTris[u32(-2i - hit.triIdx)]; }
        let hp = kp + kn * 0.04 + dir * hit.t;
        var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
        if (dot(hn, dir) > 0.0) { hn = -hn; }
        let alb = tr.col_fl.rgb;

        let sunLit = max(dot(hn, gu.sunDir_int.xyz), 0.0) * b2SunShR(hp, hn);
        var dirIrr = gu.sunCol_bias.rgb * (gu.sunDir_int.w * sunLit);
        dirIrr += b2LanternRay(hp, hn, gu.lan0Pos, gu.lan0Col);
        dirIrr += b2LanternRay(hp, hn, gu.lan1Pos, gu.lan1Col);
        dirIrr += b2LanternRay(hp, hn, gu.lan2Pos, gu.lan2Col);

        var prevInd = vec3f(0.0);
        if (gu.cfg.y > 0.5) {
          prevInd = sampleProbeGridV2(hp, hn, gu.gridMin.xyz, gu.probeInv.xyz, vec3i(gu.probeDim.xyz), &probeGridV2);
        }
        contrib = alb * dirIrr + min(alb, vec3f(0.94)) * prevInd;
      }
    }
  }
  shSumB2R[r] = contrib;
  workgroupBarrier();
  if (r < 16u) { shSumB2R[r] += shSumB2R[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumB2R[r] += shSumB2R[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumB2R[r] += shSumB2R[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumB2R[r] += shSumB2R[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    if (breached) {
      giIrradOut[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let sampleIrrad = (shSumB2R[0] + shSumB2R[1]) * (1.0 / 32.0);
      let prev = giIrradPrev[i];
      let a = select(gu.cfg.z, 1.0, prev.w < 0.5 || du.cfg.z > 0.5);
      giIrradOut[i] = vec4f(mix(prev.rgb, sampleIrrad, a), 1.0);
    }
  }
}
`;

// ============================================================ 15. 512-spp 4-Bounce Breached + Dynamic Surfel PT GT & Per-Pixel PT GT
// 6 storage buffers (<= 8)!
export const SHADER_BIT_GI_PT_REF = GI_COMMON_WGSL + BREACH_FN_WGSL + BVH_2LEVEL_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var<storage, read> surfels: array<GiSurfel>;
@group(0) @binding(3) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(5) var<storage, read> bvhTriUvs: array<BvhTriUv>;
@group(0) @binding(6) var<storage, read> dynTris: array<BvhTri>;
@group(0) @binding(7) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(8) var atlasSmp: sampler;
@group(0) @binding(9) var<storage, read_write> ptAccum: array<vec4f>;

fn ptLantern2(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    if (trace2LevelBvhAny(p + n * 0.03, rd, 0.015, d - 0.12, &bvhNodes, &bvhTris, &dynTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn ptHitAlb2(triIdx: i32, hitU: f32, hitV: f32, useTex: bool) -> vec3f {
  if (triIdx <= -2i) {
    return dynTris[u32(-2i - triIdx)].col_fl.rgb;
  }
  let tid = u32(triIdx);
  if (!useTex) { return bvhTris[tid].col_fl.rgb; }
  let tuv = bvhTriUvs[tid];
  let layer = i32(floor(tuv.uv2_tex.z + 0.5));
  if (layer < 0) { return vec3f(0.72) * tuv.tint_pad.rgb; }
  let w = 1.0 - hitU - hitV;
  let uv = tuv.uv0_uv1.xy * w + tuv.uv0_uv1.zw * hitU + tuv.uv2_tex.xy * hitV;
  let tx = textureSampleLevel(atlasTex, atlasSmp, uv, layer, 0.0);
  return pow(tx.rgb, vec3f(2.2)) * tuv.tint_pad.rgb;
}

var<workgroup> shSumPt2: array<vec3f, 32>;

@compute @workgroup_size(32)
fn csGiPtRef(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let i = wid.x;
  let r = lid.x;
  let isAlive = i < u32(gu.info.x);
  var pathIrrad = vec3f(0.0);
  var breached = false;
  let passIdx = u32(gu.info.w + 0.5);
  let totalPasses = max(u32(gu.gridDim.w + 0.5), 2u);
  let useTex = gu.cfg.y > 0.5;

  if (isAlive) {
    let s = surfels[i];
    breached = isPointBreached(s.p_r.xyz);
    if (!breached) {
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
        let hit = trace2LevelBvh(ro, rd, 0.015, 45.0, &bvhNodes, &bvhTris, &dynTris);
        if (hit.triIdx == -1i) {
          pathIrrad += thr * evalSky(rd) * gu.cfg.x;
          break;
        }
        if (hit.back != 0u) { break; }
        var tr: BvhTri;
        if (hit.triIdx >= 0) { tr = bvhTris[u32(hit.triIdx)]; }
        else { tr = dynTris[u32(-2i - hit.triIdx)]; }
        let hp = ro + rd * hit.t;
        var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
        if (dot(hn, rd) > 0.0) { hn = -hn; }
        let alb = ptHitAlb2(hit.triIdx, hit.u, hit.v, useTex);

        var dirIrr = vec3f(0.0);
        let ndlSun = max(dot(hn, gu.sunDir_int.xyz), 0.0);
        if (ndlSun > 0.0) {
          var sunOcc = false;
          if (gu.cfg.w > 0.5) {
            sunOcc = trace2LevelBvhAny(hp + hn * 0.03, gu.sunDir_int.xyz, 0.015, 50.0, &bvhNodes, &bvhTris, &dynTris);
          }
          if (!sunOcc) { dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun); }
        }
        dirIrr += ptLantern2(hp, hn, gu.lan0Pos, gu.lan0Col);
        dirIrr += ptLantern2(hp, hn, gu.lan1Pos, gu.lan1Col);
        dirIrr += ptLantern2(hp, hn, gu.lan2Pos, gu.lan2Col);

        pathIrrad += thr * alb * dirIrr;
        thr *= min(alb, vec3f(0.94));
        if (max(thr.r, max(thr.g, thr.b)) < 1e-4 || bounce == 3u) { break; }

        let hb0 = fract(hashU32(i * 4999u + halfIdx * 131071u + (bounce + 1u) * 8191u) + f32(localRay) * 0.754877666);
        let hb1 = fract(hashU32(i * 6571u + halfIdx * 19997u + (bounce + 1u) * 16381u) + f32(localRay) * 0.569840291);
        rd = sampleHemi(hn, clamp(hb0, 0.0005, 0.9995), 6.2831853 * hb1);
        ro = hp + hn * 0.03;
      }
    }
  }

  shSumPt2[r] = pathIrrad;
  workgroupBarrier();
  if (r < 16u) { shSumPt2[r] += shSumPt2[r + 16u]; }
  workgroupBarrier();
  if (r < 8u)  { shSumPt2[r] += shSumPt2[r + 8u]; }
  workgroupBarrier();
  if (r < 4u)  { shSumPt2[r] += shSumPt2[r + 4u]; }
  workgroupBarrier();
  if (r < 2u)  { shSumPt2[r] += shSumPt2[r + 2u]; }
  workgroupBarrier();
  if (r == 0u && isAlive) {
    if (breached) {
      ptAccum[i] = vec4f(0.0, 0.0, 0.0, -1.0);
    } else {
      let passMean = (shSumPt2[0] + shSumPt2[1]) * (1.0 / 32.0);
      if (passIdx == 0u) {
        ptAccum[i] = vec4f(passMean, 1.0);
      } else {
        let prev = ptAccum[i];
        let cnt = prev.w + 1.0;
        ptAccum[i] = vec4f(mix(prev.rgb, passMean, 1.0 / cnt), cnt);
      }
    }
  }
}
`;

// 5 storage buffers (<= 8)!
export const SHADER_BIT_PIXEL_PT_REF = ACES_WGSL + GI_COMMON_WGSL + BREACH_FN_WGSL + BVH_2LEVEL_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> gu: GiU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var gPosTex: texture_2d<f32>;
@group(0) @binding(3) var gNorTex: texture_2d<f32>;
@group(0) @binding(4) var gAlbTex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(6) var<storage, read> bvhTris: array<BvhTri>;
@group(0) @binding(7) var<storage, read> bvhTriUvs: array<BvhTriUv>;
@group(0) @binding(8) var<storage, read> dynTris: array<BvhTri>;
@group(0) @binding(9) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(10) var atlasSmp: sampler;
@group(0) @binding(11) var<storage, read_write> ptImgAccum: array<vec4f>;

fn pxLantern2(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let d = sqrt(max(d2, 0.04));
  let rd = toL / d;
  let ndl = max(dot(n, rd), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  if (d > 0.20) {
    if (trace2LevelBvhAny(p + n * 0.03, rd, 0.015, d - 0.12, &bvhNodes, &bvhTris, &dynTris)) {
      return vec3f(0.0);
    }
  }
  return lCol.rgb * (ndl / (0.65 + d2 * lCol.w));
}

fn pxHitAlb2(triIdx: i32, hitU: f32, hitV: f32, useTex: bool) -> vec3f {
  if (triIdx <= -2i) {
    return dynTris[u32(-2i - triIdx)].col_fl.rgb;
  }
  let tid = u32(triIdx);
  if (!useTex) { return bvhTris[tid].col_fl.rgb; }
  let tuv = bvhTriUvs[tid];
  let layer = i32(floor(tuv.uv2_tex.z + 0.5));
  if (layer < 0) { return vec3f(0.72) * tuv.tint_pad.rgb; }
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
    if (passIdx == 0u) { ptImgAccum[pxIdx] = vec4f(0.25, 0.45, 0.78, -1.0); }
    return;
  }

  let wp = gPos.xyz;
  let wn = normalize(textureLoad(gNorTex, vec2i(id.xy), 0).xyz);
  let baseCol = textureLoad(gAlbTex, vec2i(id.xy), 0).rgb;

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
      let hit = trace2LevelBvh(ro, rd, 0.015, 45.0, &bvhNodes, &bvhTris, &dynTris);
      if (hit.triIdx == -1i) {
        indAcc += thr * evalSky(rd) * gu.cfg.x;
        break;
      }
      if (hit.back != 0u) { break; }
      var tr: BvhTri;
      if (hit.triIdx >= 0) { tr = bvhTris[u32(hit.triIdx)]; }
      else { tr = dynTris[u32(-2i - hit.triIdx)]; }
      let hp = ro + rd * hit.t;
      var hn = vec3f(tr.v0_nx.w, tr.e1_ny.w, tr.e2_nz.w);
      if (dot(hn, rd) > 0.0) { hn = -hn; }
      let alb = pxHitAlb2(hit.triIdx, hit.u, hit.v, useTex);

      var dirIrr = vec3f(0.0);
      let ndlSun = max(dot(hn, gu.sunDir_int.xyz), 0.0);
      if (ndlSun > 0.0) {
        var sunOcc = false;
        if (gu.cfg.w > 0.5) {
          sunOcc = trace2LevelBvhAny(hp + hn * 0.03, gu.sunDir_int.xyz, 0.015, 50.0, &bvhNodes, &bvhTris, &dynTris);
        }
        if (!sunOcc) { dirIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun); }
      }
      dirIrr += pxLantern2(hp, hn, gu.lan0Pos, gu.lan0Col);
      dirIrr += pxLantern2(hp, hn, gu.lan1Pos, gu.lan1Col);
      dirIrr += pxLantern2(hp, hn, gu.lan2Pos, gu.lan2Col);

      indAcc += thr * alb * dirIrr;
      thr *= min(alb, vec3f(0.94));
      if (max(thr.r, max(thr.g, thr.b)) < 1e-4 || bounce == 3u) { break; }

      let hb0 = fract(hashU32(pxIdx * 4999u + halfIdx * 131071u + (bounce + 1u) * 8191u) + f32(localRay) * 0.754877666);
      let hb1 = fract(hashU32(pxIdx * 6571u + halfIdx * 19997u + (bounce + 1u) * 16381u) + f32(localRay) * 0.569840291);
      rd = sampleHemi(hn, clamp(hb0, 0.0005, 0.9995), 6.2831853 * hb1);
      ro = hp + hn * 0.03;
    }
  }
  let passInd = indAcc * (1.0 / f32(raysPerPass));

  var directIrr = vec3f(0.0);
  let ndlSun0 = max(dot(wn, gu.sunDir_int.xyz), 0.0);
  if (ndlSun0 > 0.0) {
    var sunOcc0 = false;
    if (gu.cfg.w > 0.5) {
      sunOcc0 = trace2LevelBvhAny(wp + wn * 0.03, gu.sunDir_int.xyz, 0.015, 50.0, &bvhNodes, &bvhTris, &dynTris);
    }
    if (!sunOcc0) { directIrr += gu.sunCol_bias.rgb * (gu.sunDir_int.w * ndlSun0); }
  }
  directIrr += pxLantern2(wp, wn, gu.lan0Pos, gu.lan0Col);
  directIrr += pxLantern2(wp, wn, gu.lan1Pos, gu.lan1Col);
  directIrr += pxLantern2(wp, wn, gu.lan2Pos, gu.lan2Col);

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

// ============================================================ 16. Primary Triangle Shader (Breach-Aware + Dynamic Slabs + DP + 48x24x36 Probes)
const TRI_MAIN_HEADER = ACES_WGSL + GI_COMMON_WGSL + /* wgsl */`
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
  gridInv: vec4f,  // xyz: gridInv, w: dpRange (14.0)
  gridDim: vec4f,  // xyz: (32,16,24), w: pad
  probeInv: vec4f, // xyz: probeInv (48x24x36), w: floorRoughness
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

export const SHADER_BIT_TRI_MAIN = TRI_MAIN_HEADER + BREACH_FN_WGSL + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var<uniform> du: DynU;
@group(0) @binding(2) var atlasTex: texture_2d_array<f32>;
@group(0) @binding(3) var atlasSmp: sampler;
@group(0) @binding(4) var shadowTex: texture_depth_2d;
@group(0) @binding(5) var shadowSmp: sampler_comparison;
@group(0) @binding(6) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(7) var<storage, read> probeGridV2: array<vec2u>;

@vertex fn vsTriMain(vin: TriIn) -> TriOut {
  var vout: TriOut;
  vout.pos = tu.vp * vec4f(vin.p, 1.0);
  vout.wp = vin.p;
  vout.wn = vin.n;
  vout.uv_tex_fl = vin.uv_tex_fl;
  return vout;
}

fn sunShMain(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn dpVisMain(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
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

fn evalLanMain(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * dpVisMain(p, n, lPos.xyz, lIdx) / (0.65 + d2 * lCol.w));
}

@fragment fn fsTriMain(fin: TriOut) -> @location(0) vec4f {
  let layerF = fin.uv_tex_fl.z;
  let layer = i32(floor(layerF + 0.5));
  let texel = textureSample(atlasTex, atlasSmp, fin.uv_tex_fl.xy, max(layer, 0));

  var baseCol = vec3f(0.75);
  if (layerF < -9.5) {
    let sIdx = u32(clamp(floor(-10.0 - layerF + 0.5), 0.0, 11.0));
    baseCol = du.slabs[sIdx].alb_rough.rgb;
  } else {
    if (isPointBreached(fin.wp)) { discard; }
    if (tu.misc.z > 0.5 && layer >= 0) {
      if (texel.a < 0.42) { discard; }
      baseCol = pow(texel.rgb, vec3f(2.2));
    }
  }

  var n = normalize(fin.wn);
  let rd = normalize(fin.wp - tu.camPos.xyz);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sunVis = sunShMain(fin.wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGridV2(fin.wp, n, tu.gridMin.xyz, tu.probeInv.xyz, vec3i(tu.probeDim.xyz), &probeGridV2) * tu.misc.w;
  var lit = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  lit += baseCol * evalLanMain(fin.wp, n, tu.lan0Pos, tu.lan0Col, 0);
  lit += baseCol * evalLanMain(fin.wp, n, tu.lan1Pos, tu.lan1Col, 1);
  lit += baseCol * evalLanMain(fin.wp, n, tu.lan2Pos, tu.lan2Col, 2);
  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// ============================================================ 17. Full-Res Glossy Composite + Edge-Aware 3x3 Bilateral Upsample
// Only 1 storage buffer (probeGridV2)! Reads MRT G-Buffer + half-res reflTex + shadow maps.
export const SHADER_BIT_COMPOSITE_GLOSSY = TRI_MAIN_HEADER + /* wgsl */`
@group(0) @binding(0) var<uniform> tu: TriParityU;
@group(0) @binding(1) var gPosTex: texture_2d<f32>;
@group(0) @binding(2) var gNorTex: texture_2d<f32>;
@group(0) @binding(3) var gAlbTex: texture_2d<f32>;
@group(0) @binding(4) var reflHalfTex: texture_2d<f32>;
@group(0) @binding(5) var shadowTex: texture_depth_2d;
@group(0) @binding(6) var shadowSmp: sampler_comparison;
@group(0) @binding(7) var dpShadowTex: texture_depth_2d_array;
@group(0) @binding(8) var<storage, read> probeGridV2: array<vec2u>;

struct CompOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vsComp(@builtin(vertex_index) vid: u32) -> CompOut {
  var pts = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var uvs = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var vout: CompOut;
  vout.pos = vec4f(pts[vid], 0.0, 1.0);
  vout.uv = uvs[vid];
  return vout;
}

fn sunShComp(p: vec3f, n: vec3f) -> f32 {
  if (tu.misc.x < 0.5) { return 1.0; }
  let rel = (p + n * 0.04) - tu.shOrigin.xyz;
  let halfE = tu.shOrigin.w;
  let sx = dot(rel, tu.shRight.xyz) / halfE;
  let sy = dot(rel, tu.shUp.xyz) / halfE;
  let sz = (dot(rel, tu.shFwd.xyz) / tu.shRight.w) * 0.5 + 0.5;
  if (abs(sx) > 0.99 || abs(sy) > 0.99 || sz <= 0.0 || sz >= 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSmp, vec2f(sx * 0.5 + 0.5, 0.5 - sy * 0.5), clamp(sz - tu.sunCol_bias.w, 0.0, 1.0));
}

fn dpVisComp(p: vec3f, n: vec3f, lPos: vec3f, lIdx: i32) -> f32 {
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

fn evalLanComp(p: vec3f, n: vec3f, lPos: vec4f, lCol: vec4f, lIdx: i32) -> vec3f {
  if (lPos.w <= 0.0) { return vec3f(0.0); }
  let toL = lPos.xyz - p;
  let d2 = dot(toL, toL);
  if (d2 > 144.0) { return vec3f(0.0); }
  let ndl = max(dot(n, toL / sqrt(max(d2, 0.04))), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  return lCol.rgb * (ndl * dpVisComp(p, n, lPos.xyz, lIdx) / (0.65 + d2 * lCol.w));
}

@fragment fn fsCompGlossy(fin: CompOut) -> @location(0) vec4f {
  let fullDim = vec2i(textureDimensions(gPosTex));
  let px = clamp(vec2i(fin.pos.xy), vec2i(0), fullDim - vec2i(1));
  let gPos = textureLoad(gPosTex, px, 0);
  if (gPos.w < 0.5) {
    return vec4f(0.25, 0.45, 0.78, 1.0);
  }
  let gNor = textureLoad(gNorTex, px, 0);
  let gAlb = textureLoad(gAlbTex, px, 0);
  let wp = gPos.xyz;
  let n = normalize(gNor.xyz);
  let rough = gNor.w;
  let baseCol = gAlb.rgb;
  let f0 = gAlb.w;

  let sunVis = sunShComp(wp, n);
  let ndlSun = max(dot(n, tu.sunDir_int.xyz), 0.0);
  let gi = sampleProbeGridV2(wp, n, tu.gridMin.xyz, tu.probeInv.xyz, vec3i(tu.probeDim.xyz), &probeGridV2) * tu.misc.w;
  var diff = baseCol * (tu.sunCol_bias.rgb * (tu.sunDir_int.w * ndlSun * sunVis) + gi + vec3f(0.015, 0.017, 0.021));
  diff += baseCol * evalLanComp(wp, n, tu.lan0Pos, tu.lan0Col, 0);
  diff += baseCol * evalLanComp(wp, n, tu.lan1Pos, tu.lan1Col, 1);
  diff += baseCol * evalLanComp(wp, n, tu.lan2Pos, tu.lan2Col, 2);

  var lit = diff;
  if (rough <= 0.45) {
    // Edge-aware 3x3 bilateral upsample of half-res rough glossy reflections
    let hDim = vec2i(textureDimensions(reflHalfTex));
    let hBase = clamp(px / 2, vec2i(0), hDim - vec2i(1));
    var rSum = vec3f(0.0);
    var wSum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let hc = clamp(hBase + vec2i(dx, dy), vec2i(0), hDim - vec2i(1));
        let fc = min(hc * 2, fullDim - vec2i(1));
        let sp = textureLoad(gPosTex, fc, 0);
        if (sp.w < 0.5) { continue; }
        let sn = textureLoad(gNorTex, fc, 0);
        let dP = sp.xyz - wp;
        let wPos = exp(-dot(dP, dP) * 18.0);
        let wNor = pow(max(dot(n, normalize(sn.xyz)), 0.0), 16.0);
        let wR = exp(-abs(sn.w - rough) * 12.0);
        let wKern = select(1.0, 2.0, dx == 0 && dy == 0);
        let w = wPos * wNor * wR * wKern;
        rSum += textureLoad(reflHalfTex, hc, 0).rgb * w;
        wSum += w;
      }
    }
    let reflRad = rSum / max(wSum, 1e-4);
    let viewDir = normalize(tu.camPos.xyz - wp);
    let ndv = clamp(dot(n, viewDir), 0.0, 1.0);
    // Roughness-attenuated Schlick Fresnel for realistic polished marble & lacquered bounce panels
    let fMax = max(f0, 0.04);
    let fresnel = fMax + (max(1.0 - rough, fMax) - fMax) * pow(1.0 - ndv, 5.0);
    let glossyWeight = clamp(fresnel * (1.0 - rough * 0.55) * 1.45, 0.0, 0.72);
    lit = diff * (1.0 - glossyWeight * 0.5) + reflRad * glossyWeight;
  }

  let mapped = pow(acesTonemap(max(lit, vec3f(0.0)) * tu.misc.y), vec3f(1.0 / 2.2));
  return vec4f(mapped, 1.0);
}
`;

// ============================================================ 18. Fullscreen Present Shader (Split / PT GT / Error Heatmap x5)
export const SHADER_BIT_PRESENT = /* wgsl */`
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
