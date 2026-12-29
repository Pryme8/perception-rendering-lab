// Scene loading for plane-cells.html: Sponza triangles and the 7,340 fixed measuring points,
// copied from sponza-gi-v2.html so that both pages score the same thing
// (added: a seed, for a second set of points that nothing was chosen on).
const seeded = s => () => (s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ (s >>> 13)) >>> 0) / 2 ** 32);
const SPONZA_DIRS = ['../thread/external/sponza/', './external/sponza/'];
export const ATLAS_SIZE = 512;

export function sampleTexel(tex, u, v) {
  u = u - Math.floor(u); v = v - Math.floor(v);
  const ix = Math.min(tex.w - 1, Math.floor(u * tex.w));
  const iy = Math.min(tex.h - 1, Math.floor(v * tex.h));
  const o = (iy * tex.w + ix) * 4;
  return [(tex.px[o] / 255) ** 2.2, (tex.px[o + 1] / 255) ** 2.2, (tex.px[o + 2] / 255) ** 2.2, tex.px[o + 3] / 255];
}

export async function loadSponzaGltf(onStatus) {
  onStatus('Fetching Sponza.gltf & Sponza.bin…');
  let sponzaDir = SPONZA_DIRS[0], gltfRes = null, binRes = null;
  for (const dir of SPONZA_DIRS) {
    const [g, b] = await Promise.all([fetch(dir + 'Sponza.gltf'), fetch(dir + 'Sponza.bin')]);
    if (g.ok && b.ok) { sponzaDir = dir; gltfRes = g; binRes = b; break; }
  }
  if (!gltfRes || !binRes) throw new Error('Sponza files missing in thread/external/sponza/ or resonant/external/sponza/');
  const gltf = await gltfRes.json();
  const binBuf = await binRes.arrayBuffer();
  const scale = gltf.nodes[0].scale || [1, 1, 1];

  const mats = gltf.materials.map(m => {
    const pbr = m.pbrMetallicRoughness || {};
    const ti = pbr.baseColorTexture ? pbr.baseColorTexture.index : -1;
    const uri = ti >= 0 ? gltf.images[gltf.textures[ti].source].uri : null;
    const fac = pbr.baseColorFactor || [1, 1, 1, 1];
    return { uri, factor: fac, cut: m.alphaMode === 'MASK', ds: !!m.doubleSided };
  });

  const uniqueUris = [...new Set(mats.map(m => m.uri).filter(Boolean))];
  const uriToLayer = new Map();
  uniqueUris.forEach((u, idx) => uriToLayer.set(u, idx));

  onStatus(`Decoding ${uniqueUris.length} Sponza textures (${ATLAS_SIZE}² atlas)…`);
  const cvs = document.createElement('canvas');
  cvs.width = ATLAS_SIZE; cvs.height = ATLAS_SIZE;
  const c2d = cvs.getContext('2d', { willReadFrequently: true });
  const texs = new Array(uniqueUris.length);

  await Promise.all(uniqueUris.map(async (uri, idx) => {
    const r = await fetch(sponzaDir + uri);
    const bmp = await createImageBitmap(await r.blob());
    texs[idx] = { bmp, uri };
  }));
  for (let i = 0; i < texs.length; i++) {
    c2d.clearRect(0, 0, ATLAS_SIZE, ATLAS_SIZE);
    c2d.drawImage(texs[i].bmp, 0, 0, ATLAS_SIZE, ATLAS_SIZE);
    const data = new Uint8Array(c2d.getImageData(0, 0, ATLAS_SIZE, ATLAS_SIZE).data);
    texs[i].bmp.close();
    texs[i] = { px: data, w: ATLAS_SIZE, h: ATLAS_SIZE };
  }

  onStatus('Extracting 262k Sponza triangles…');
  const prims = gltf.meshes[0].primitives;
  let totalTris = 0;
  for (const pr of prims) totalTris += gltf.accessors[pr.indices].count / 3;

  const pos = new Float32Array(totalTris * 9);
  const nor = new Float32Array(totalTris * 9);
  const uv = new Float32Array(totalTris * 6);
  const texOf = new Int16Array(totalTris);
  const flagsOf = new Uint8Array(totalTris);
  const tintOf = new Float32Array(totalTris * 3);
  const cdf = new Float32Array(totalTris);
  const triAreaArr = new Float32Array(totalTris);
  const triVboData = new Float32Array(totalTris * 3 * 10);

  let triAt = 0, area = 0, rawArea = 0;
  const bMin = [1e9, 1e9, 1e9], bMax = [-1e9, -1e9, -1e9];

  const readAcc = accIdx => {
    const acc = gltf.accessors[accIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const off = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[acc.type];
    const ct = acc.componentType;
    const stride = bv.byteStride || (comps * (ct === 5126 || ct === 5125 ? 4 : 2));
    return { count: acc.count, off, stride, ct, comps };
  };
  const dv = new DataView(binBuf);

  for (const pr of prims) {
    const pA = readAcc(pr.attributes.POSITION);
    const nA = readAcc(pr.attributes.NORMAL);
    const uA = readAcc(pr.attributes.TEXCOORD_0);
    const iA = readAcc(pr.indices);
    const mat = mats[pr.material ?? 0];
    const layer = mat.uri ? uriToLayer.get(mat.uri) : -1;
    const fl = (mat.ds ? 1 : 0) | (mat.cut ? 2 : 0);

    const getIdx = k => {
      const o = iA.off + k * iA.stride;
      return iA.ct === 5125 ? dv.getUint32(o, true) : dv.getUint16(o, true);
    };
    const nLocalTris = iA.count / 3;
    for (let t = 0; t < nLocalTris; t++) {
      const idxs = [getIdx(t * 3), getIdx(t * 3 + 1), getIdx(t * 3 + 2)];
      const po = triAt * 9, uo = triAt * 6, vo = triAt * 30;
      for (let k = 0; k < 3; k++) {
        const vi = idxs[k];
        const bp = pA.off + vi * pA.stride;
        const x = dv.getFloat32(bp, true) * scale[0];
        const y = dv.getFloat32(bp + 4, true) * scale[1];
        const z = dv.getFloat32(bp + 8, true) * scale[2];
        pos[po + k*3] = x; pos[po + k*3 + 1] = y; pos[po + k*3 + 2] = z;
        if (x < bMin[0]) bMin[0] = x; if (y < bMin[1]) bMin[1] = y; if (z < bMin[2]) bMin[2] = z;
        if (x > bMax[0]) bMax[0] = x; if (y > bMax[1]) bMax[1] = y; if (z > bMax[2]) bMax[2] = z;

        const bn = nA.off + vi * nA.stride;
        let nx = dv.getFloat32(bn, true), ny = dv.getFloat32(bn + 4, true), nz = dv.getFloat32(bn + 8, true);
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        nor[po + k*3] = nx; nor[po + k*3 + 1] = ny; nor[po + k*3 + 2] = nz;

        const bu = uA.off + vi * uA.stride;
        const tu = dv.getFloat32(bu, true), tv = dv.getFloat32(bu + 4, true);
        uv[uo + k*2] = tu; uv[uo + k*2 + 1] = tv;

        const vBase = vo + k * 10;
        triVboData[vBase] = x; triVboData[vBase + 1] = y; triVboData[vBase + 2] = z;
        triVboData[vBase + 3] = nx; triVboData[vBase + 4] = ny; triVboData[vBase + 5] = nz;
        triVboData[vBase + 6] = tu; triVboData[vBase + 7] = tv; triVboData[vBase + 8] = layer;
        triVboData[vBase + 9] = fl;
      }
      const e1x = pos[po+3] - pos[po], e1y = pos[po+4] - pos[po+1], e1z = pos[po+5] - pos[po+2];
      const e2x = pos[po+6] - pos[po], e2y = pos[po+7] - pos[po+1], e2z = pos[po+8] - pos[po+2];
      const cx = e1y*e2z - e1z*e2y, cy = e1z*e2x - e1x*e2z, cz = e1x*e2y - e1y*e2x;
      const triA = Math.hypot(cx, cy, cz) * 0.5;
      rawArea += triA;
      triAreaArr[triAt] = triA;
      const mx = (pos[po] + pos[po+3] + pos[po+6]) / 3;
      const my = (pos[po+1] + pos[po+4] + pos[po+7]) / 3;
      const mz = (pos[po+2] + pos[po+5] + pos[po+8]) / 3;
      const interior = Math.abs(mx) < 11.8 && Math.abs(mz) < 5.5 && my < 10.1;
      area += triA * (interior ? 3.5 : 0.7);
      cdf[triAt] = area;
      texOf[triAt] = layer;
      flagsOf[triAt] = fl;
      tintOf[triAt*3] = mat.factor[0]; tintOf[triAt*3+1] = mat.factor[1]; tintOf[triAt*3+2] = mat.factor[2];
      triAt++;
    }
  }
  return { nT: triAt, pos, nor, uv, texOf, flagsOf, tintOf, cdf, triArea: triAreaArr, area, rawArea, texs, bMin, bMax, triVboData };
}

// ============================================================ Exact 7,340 Evaluation Surfel Scatter (matches sponza.html)
export function scatterEvalSurfels(soup, target = 8192, over = 4.0, seed = 1337) {
  const rnd = seeded(seed);
  const M = Math.floor(target * over);
  const pos = new Float32Array(M * 3), nor = new Float32Array(M * 3), col = new Float32Array(M * 3);
  const ds = new Uint8Array(M);
  const { cdf, nT, area, texs } = soup;
  let k = 0;

  for (let i = 0; i < M; i++) {
    const r = rnd() * area;
    let lo = 0, hi = nT - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < r) lo = mid + 1; else hi = mid; }
    let u = rnd(), v = rnd(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w = 1 - u - v;
    const o = lo * 9, uo = lo * 6;
    const tx = soup.texOf[lo], fl = soup.flagsOf[lo];
    const pr = soup.tintOf[lo*3], pg = soup.tintOf[lo*3+1], pb = soup.tintOf[lo*3+2];
    let cr = pr, cg = pg, cb = pb;
    const tu = soup.uv[uo]*w + soup.uv[uo+2]*u + soup.uv[uo+4]*v;
    const tv = soup.uv[uo+1]*w + soup.uv[uo+3]*u + soup.uv[uo+5]*v;
    if (tx >= 0) {
      const tc = sampleTexel(texs[tx], tu, tv);
      if ((fl & 2) && tc[3] < 0.42) continue;
      cr = pr * tc[0]; cg = pg * tc[1]; cb = pb * tc[2];
    }
    pos[k*3]   = soup.pos[o]*w + soup.pos[o+3]*u + soup.pos[o+6]*v;
    pos[k*3+1] = soup.pos[o+1]*w + soup.pos[o+4]*u + soup.pos[o+7]*v;
    pos[k*3+2] = soup.pos[o+2]*w + soup.pos[o+5]*u + soup.pos[o+8]*v;
    let nx = soup.nor[o]*w + soup.nor[o+3]*u + soup.nor[o+6]*v;
    let ny = soup.nor[o+1]*w + soup.nor[o+4]*u + soup.nor[o+7]*v;
    let nz = soup.nor[o+2]*w + soup.nor[o+5]*u + soup.nor[o+8]*v;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nor[k*3] = nx/nl; nor[k*3+1] = ny/nl; nor[k*3+2] = nz/nl;
    col[k*3] = cr; col[k*3+1] = cg; col[k*3+2] = cb;
    ds[k] = fl & 1;
    k++;
  }

  const effArea = (area / 2.2) * k / M;
  const rFinal = Math.sqrt(0.24 * effArea / target);
  const taken = new Uint8Array(k), out = new Int32Array(target);
  const outPos = new Float32Array(target * 3), next = new Int32Array(target + 1);
  let SLOT = 1024; while (SLOT < 2 * target) SLOT *= 2;
  const mask = SLOT - 1, head = new Int32Array(SLOT);
  const slotOf = (a, b, c) => ((Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) >>> 0) & mask;
  let nOut = 0;

  for (let lv = 0; lv < 9 && nOut < target; lv++) {
    const rad = rFinal * 2 ** ((8 - lv) / 2), inv = 1 / rad, r2 = rad * rad;
    head.fill(-1);
    const put = idx => {
      const s = slotOf(Math.floor(outPos[idx*3]*inv), Math.floor(outPos[idx*3+1]*inv), Math.floor(outPos[idx*3+2]*inv));
      next[idx] = head[s]; head[s] = idx;
    };
    for (let i = 0; i < nOut; i++) put(i);
    for (let i = 0; i < k && nOut < target; i++) {
      if (taken[i]) continue;
      const x = pos[i*3], y = pos[i*3+1], z = pos[i*3+2];
      const cx = Math.floor(x*inv), cy = Math.floor(y*inv), cz = Math.floor(z*inv);
      let ok = true;
      for (let dz = -1; dz <= 1 && ok; dz++) for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1 && ok; dx++) {
        for (let j = head[slotOf(cx+dx, cy+dy, cz+dz)]; j >= 0; j = next[j]) {
          const d2 = (x - outPos[j*3])**2 + (y - outPos[j*3+1])**2 + (z - outPos[j*3+2])**2;
          if (d2 < r2) { ok = false; break; }
        }
      }
      if (ok) {
        taken[i] = 1;
        outPos[nOut*3] = x; outPos[nOut*3+1] = y; outPos[nOut*3+2] = z;
        put(nOut); out[nOut++] = i;
      }
    }
  }

  const p = outPos.slice(0, nOut * 3);
  const n = new Float32Array(nOut * 3), c = new Float32Array(nOut * 3), oDs = new Uint8Array(nOut);
  for (let i = 0; i < nOut; i++) {
    const q = out[i];
    n.set(nor.subarray(q*3, q*3+3), i*3);
    c.set(col.subarray(q*3, q*3+3), i*3);
    oDs[i] = ds[q];
  }
  return { n: nOut, pos: p, nor: n, col: c, ds: oDs, area: effArea };
}

