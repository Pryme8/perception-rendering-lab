// Rate against error: RSI5 against Draco allowed to quantise.
//
// subdiv_compress.mjs compares RSI5 with Draco storing 16-bit points exactly. That is not like for like: RSI5 picks its
// own sample positions. Here every method is judged the same way: it is given the SURFACE, it writes a file, the file is
// decoded to oriented, coloured points, and we measure
//   bytes        the whole file
//   surface err  RMS distance of the decoded points from the true surface, percent of the shape's radius (FIT)
//   normal err   RMS angle between a decoded normal and the true normal there, degrees
// Draco gets its normal settings: float positions and normals as POSITION / NORMAL attributes with
// SetAttributeQuantization, so its own prediction schemes apply (parallelogram and geometric-normal prediction in mesh
// mode). The earlier table fed it pre-quantised integers with normals as a GENERIC attribute, which switches those off.
//   Draco KD    a Poisson-disc sampling of the surface with the same number of points as RSI5, kd-tree mode
//   Draco mesh  a triangle mesh of the surface with about the same number of vertices, Edgebreaker mode
// Run: node thread/rd_compare.mjs
process.env.RSI5_NO_RUN = '1';
const S = await import('./subdiv_compress.mjs');
const { cases, buildPoissonBase, octEncI16, octDecI16, toU8Col, dracoEncMod: E, dracoDecMod: D, FIT } = S;
const { fastWalkIds } = await import('./fast_thread.mjs');
const { initSubdivWasm, encodePacketsSubdivWasm, decodePacketsSubdivWasm, decodePacketsSubdivCARC } = await import('./packet_carc.mjs');
await initSubdivWasm();

const deg = 180 / Math.PI;

// ---- nearest original sample to a decoded point (Draco reorders points), by hash grid
function matcher(pos, n, cell) {
  const inv = 1 / cell, map = new Map(), key = (a, b, c) => (a * 73856093) ^ (b * 19349663) ^ (c * 83492791);
  for (let i = 0; i < n; i++) { const k = key(Math.floor(pos[i*3]*inv), Math.floor(pos[i*3+1]*inv), Math.floor(pos[i*3+2]*inv)); (map.get(k) ?? map.set(k, []).get(k)).push(i); }
  return (x, y, z) => { const cx = Math.floor(x*inv), cy = Math.floor(y*inv), cz = Math.floor(z*inv); let best = -1, bd = Infinity;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const l = map.get(key(cx+dx, cy+dy, cz+dz)); if (!l) continue;
      for (const i of l) { const d = (x-pos[i*3])**2 + (y-pos[i*3+1])**2 + (z-pos[i*3+2])**2; if (d < bd) { bd = d; best = i; } } }
    return best; };
}

// ---- error of a decoded set of oriented points against the surface. trueNormal(x,y,z) or a matched original normal.
function errors(surf, n, P, N, origPos, origNor, cell) {
  const find = surf.isMesh ? matcher(origPos, origPos.length / 3, cell) : null;
  let s2 = 0, a2 = 0, na = 0, worst = 0;
  for (let i = 0; i < n; i++) {
    const x = P[i*3], y = P[i*3+1], z = P[i*3+2]; let nx = N[i*3], ny = N[i*3+1], nz = N[i*3+2]; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const e = surf.isMesh ? surf.pointErr(x, y, z, nx, ny, nz) : Math.abs(surf.sdf(x, y, z)); s2 += e * e; worst = Math.max(worst, e);
    let t; if (surf.isMesh) { const j = find(x, y, z); if (j < 0) continue; t = [origNor[j*3], origNor[j*3+1], origNor[j*3+2]]; } else t = surf.normal(x, y, z);
    const d = Math.max(-1, Math.min(1, nx*t[0] + ny*t[1] + nz*t[2])); a2 += Math.acos(d) ** 2; na++;
  }
  return { surf: Math.sqrt(s2 / n) / FIT * 100, max: worst / FIT * 100, nor: Math.sqrt(a2 / Math.max(1, na)) * deg };
}

function readAttr(dec, geo, type, n, comps) {
  const id = dec.GetAttributeId(geo, type), at = dec.GetAttribute(geo, id), arr = new D.DracoFloat32Array();
  dec.GetAttributeFloatForAllPoints(geo, at, arr); const out = new Float32Array(n * comps); for (let i = 0; i < n * comps; i++) out[i] = arr.GetValue(i);
  D.destroy(arr); return out;
}
function finish(enc, len, out) { const bytes = new Int8Array(len); for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i); E.destroy(out); E.destroy(enc); return bytes; }

function dracoKD(pos, nor, col, n, qp, qn) {
  const enc = new E.Encoder(), b = new E.PointCloudBuilder(), pc = new E.PointCloud();
  b.AddFloatAttribute(pc, E.POSITION, n, 3, pos); b.AddFloatAttribute(pc, E.NORMAL, n, 3, nor); b.AddUInt8Attribute(pc, E.COLOR, n, 3, col);
  enc.SetEncodingMethod(1); enc.SetSpeedOptions(0, 0); enc.SetAttributeQuantization(E.POSITION, qp); enc.SetAttributeQuantization(E.NORMAL, qn);
  const out = new E.DracoInt8Array(), len = enc.EncodePointCloudToDracoBuffer(pc, false, out); E.destroy(pc); E.destroy(b);
  const bytes = finish(enc, len, out), dec = new D.Decoder(), buf = new D.DecoderBuffer(), g = new D.PointCloud(); buf.Init(bytes, len);
  if (!dec.DecodeBufferToPointCloud(buf, g).ok() || g.num_points() !== n) throw new Error('Draco KD decode failed');
  const r = { bytes: len, n, P: readAttr(dec, g, D.POSITION, n, 3), N: readAttr(dec, g, D.NORMAL, n, 3) }; D.destroy(g); D.destroy(buf); D.destroy(dec); return r;
}
function dracoMesh(m, qp, qn) {
  const enc = new E.Encoder(), b = new E.MeshBuilder(), g0 = new E.Mesh(), col = new Uint8Array(m.nV * 3); for (let i = 0; i < m.nV * 3; i++) col[i] = toU8Col(m.col[i]);
  b.AddFacesToMesh(g0, m.nT, m.tris); b.AddFloatAttribute(g0, E.POSITION, m.nV, 3, Float32Array.from(m.pos)); b.AddFloatAttribute(g0, E.NORMAL, m.nV, 3, Float32Array.from(m.nor)); b.AddUInt8Attribute(g0, E.COLOR, m.nV, 3, col);
  enc.SetEncodingMethod(E.MESH_EDGEBREAKER_ENCODING); enc.SetSpeedOptions(0, 0); enc.SetAttributeQuantization(E.POSITION, qp); enc.SetAttributeQuantization(E.NORMAL, qn);
  const out = new E.DracoInt8Array(), len = enc.EncodeMeshToDracoBuffer(g0, out); E.destroy(g0); E.destroy(b);
  const bytes = finish(enc, len, out), dec = new D.Decoder(), buf = new D.DecoderBuffer(), g = new D.Mesh(); buf.Init(bytes, len);
  if (!dec.DecodeBufferToMesh(buf, g).ok() || g.num_faces() !== m.nT) throw new Error('Draco mesh decode failed');
  const n = g.num_points(), r = { bytes: len, n, P: readAttr(dec, g, D.POSITION, n, 3), N: readAttr(dec, g, D.NORMAL, n, 3) }; D.destroy(g); D.destroy(buf); D.destroy(dec); return r;
}

function rsi5(c, posBits = 16, norBits = 16) {
  const { surf, target, lv0 } = c, base0 = buildPoissonBase(surf, lv0, 11), ord = fastWalkIds(base0.posF, Array.from({ length: base0.n }, (_, i) => i), -1);
  const lv0Recs = new Int32Array(base0.n * 8); for (let k = 0; k < base0.n; k++) lv0Recs.set(base0.recs.subarray(ord[k]*8, ord[k]*8 + 8), k * 8);
  const origin = [surf.x0, surf.y0, surf.z0];
  const snapFn = (ax, bAx, cAx, bQ, cQ, predQ, maxQ, parN) => {
    const bW = origin[bAx] + bQ / 65535 * surf.span, cW = origin[cAx] + cQ / 65535 * surf.span;
    const hit = surf.snapExact(ax, bAx, cAx, bW, cW, origin[ax] + predQ / 65535 * surf.span, maxQ / 65535 * surf.span, parN); if (!hit) return null;
    const axQ = Math.max(0, Math.min(65535, Math.round((hit.p[ax] - origin[ax]) / surf.span * 65535))); let nE, cE;
    if (surf.isMesh) { nE = hit.n; cE = hit.col; } else { const q = [0, 0, 0]; q[bAx] = bW; q[cAx] = cW; q[ax] = origin[ax] + axQ / 65535 * surf.span; nE = surf.normal(q[0], q[1], q[2]); cE = surf.color(q[0], q[1], q[2], nE); }
    const [u, v] = octEncI16(nE[0], nE[1], nE[2]); return { axQ, qnu: u, qnv: v, cr: toU8Col(cE[0]), cg: toU8Col(cE[1]), cb: toU8Col(cE[2]) };
  };
  const r = encodePacketsSubdivWasm(lv0Recs, base0.n, target, snapFn, { nLevels: 12, minSepMul: 0.72, posBits, norBits });
  const d = decodePacketsSubdivWasm(r.bytes), n = d.n;
  // Verify 100% bit-exact JS/WASM cross-decode on every (posBits, norBits) setting!
  const dJs = decodePacketsSubdivCARC(r.bytes);
  for (let i = 0; i < n * 8; i++) if (d.recs[i] !== r.recs[i] || dJs.recs[i] !== r.recs[i]) throw new Error(`RSI5(${posBits},${norBits}) mismatch at ${i>>3}:${i&7}`);
  const P = new Float32Array(n * 3), N = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { const o = i * 8; for (let k = 0; k < 3; k++) P[i*3+k] = origin[k] + d.recs[o+k] / 65535 * surf.span; N.set(octDecI16(d.recs[o+3], d.recs[o+4]), i * 3); }
  return { bytes: r.bytes.byteLength, n, P, N };
}

const SETTINGS = [[10, 8], [11, 8], [12, 8], [12, 10], [13, 10], [14, 10], [16, 10], [16, 14]];   // [position bits, normal bits]
const RSI5_SETTINGS = [[10, 8], [11, 8], [12, 8], [12, 10], [13, 10], [14, 10], [16, 10], [16, 14], [16, 16]];
const row = (name, r, e) => console.log(`| ${name} | ${r.n} | ${(r.bytes / 1024).toFixed(1)} | ${(r.bytes / r.n).toFixed(2)} | ${e.surf.toFixed(4)} | ${e.max.toFixed(3)} | ${e.nor.toFixed(3)} |`);

for (const c of cases.filter(c => c.target === 12000 && c.meshRef)) {
  const { surf, meshRef: m } = c, cell = Math.sqrt(surf.area / 12000) * 2;
  console.log(`\n### ${c.label}\n\n| Method | points | file KB | B/pt | surface err RMS % | max % | normal err RMS deg |\n|---|---:|---:|---:|---:|---:|---:|`);
  // truth for mesh surfaces: a dense sampling of the mesh with its interpolated normals
  let oP = null, oN = null;
  if (surf.isMesh) { let s = 99; const rnd = () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32); const K = 400000; oP = new Float32Array(K * 3); oN = new Float32Array(K * 3);
    for (let i = 0; i < K; i++) { const q = surf.sampleWithAttrs(rnd); oP.set(q.p, i * 3); oN.set(q.n, i * 3); } }
  const tcell = surf.isMesh ? Math.sqrt(surf.area / 400000) * 3 : cell;
  let r5Full = null;
  for (const [qp, qn] of RSI5_SETTINGS) {
    const r5 = rsi5(c, qp, qn);
    if (qp === 16 && qn === 16) r5Full = r5;
    row(`**RSI5, pos ${qp} bits, normal ${qn}**`, r5, errors(surf, r5.n, r5.P, r5.N, oP, oN, tcell));
  }
  const pois = buildPoissonBase(surf, r5Full.n, 11), n = pois.n, pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), col = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { pos.set(pois.posF.subarray(i*3, i*3+3), i * 3); nor.set(octDecI16(pois.recs[i*8+3], pois.recs[i*8+4]), i * 3); col.set([pois.recs[i*8+5], pois.recs[i*8+6], pois.recs[i*8+7]], i * 3); }
  for (const [qp, qn] of SETTINGS) { const r = dracoKD(pos, nor, col, n, qp, qn); row(`Draco KD, pos ${qp} bits, normal ${qn}`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
  for (const [qp, qn] of SETTINGS) { const r = dracoMesh(m, qp, qn); row(`Draco mesh, pos ${qp} bits, normal ${qn}`, r, errors(surf, r.n, r.P, r.N, oP, oN, tcell)); }
}
