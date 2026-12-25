// Standard scanned meshes and the MPEG G-PCC reference codec for rd_compare.mjs (orchestrator).
// Neither is in the repository: thread/external/ is git-ignored. To reproduce:
//   scans : https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz  -> thread/external/stanford/bunny/reconstruction/bun_zipper.ply
//           https://graphics.stanford.edu/pub/3Dscanrep/armadillo/Armadillo.ply.gz -> thread/external/stanford/Armadillo.ply
//   G-PCC : https://github.com/MPEGGroup/mpeg-pcc-tmc13 built with CMake -> thread/external/src/mpeg-pcc-tmc13/build/tmc3/Release/tmc3.exe
// Run: RD_SCANS=bunny node thread/rd_compare.mjs   (or RD_SCANS=bunny,armadillo)
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const FILES = { bunny: ['external/stanford/bunny/reconstruction/bun_zipper.ply', 'Stanford bunny', 64], armadillo: ['external/stanford/Armadillo.ply', 'Stanford Armadillo', 128] };

// PLY with x y z first in the vertex element and triangles in the face element; ASCII or binary big/little endian
function readPly(file) {
  const buf = fs.readFileSync(file), end = buf.indexOf('end_header') + 'end_header'.length + 1, head = buf.subarray(0, end).toString('latin1').split(/\r?\n/);
  let fmt = 'ascii', el = null; const els = [];
  for (const l of head) { const w = l.trim().split(/\s+/); if (w[0] === 'format') fmt = w[1]; else if (w[0] === 'element') { el = { name: w[1], n: +w[2], props: [] }; els.push(el); } else if (w[0] === 'property') el.props.push(w.slice(1)); }
  const V = els.find(e => e.name === 'vertex'), F = els.find(e => e.name === 'face'), pos = new Float64Array(V.n * 3), tris = [];
  if (fmt === 'ascii') {
    const lines = buf.subarray(end).toString('latin1').split(/\r?\n/); let k = 0;
    for (let i = 0; i < V.n; i++) { const w = lines[k++].trim().split(/\s+/); pos[i*3] = +w[0]; pos[i*3+1] = +w[1]; pos[i*3+2] = +w[2]; }
    for (let i = 0; i < F.n; i++) { const w = lines[k++].trim().split(/\s+/).map(Number); for (let j = 2; j < w[0]; j++) tris.push(w[1], w[j], w[j+1]); }
  } else {
    const le = fmt === 'binary_little_endian', dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength), size = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };
    const rd = (t, o) => t.startsWith('float') ? (size[t] === 4 ? dv.getFloat32(o, le) : dv.getFloat64(o, le)) : t === 'double' ? dv.getFloat64(o, le) : size[t] === 1 ? dv.getUint8(o) : size[t] === 2 ? dv.getUint16(o, le) : dv.getInt32(o, le);
    let o = end;
    for (let i = 0; i < V.n; i++) { let c = 0; for (const p of V.props) { const v = rd(p[0], o); o += size[p[0]]; if (c < 3) pos[i*3 + c] = v; c++; } }
    for (let i = 0; i < F.n; i++) for (const p of F.props) {
      if (p[0] !== 'list') { o += size[p[0]]; continue; }
      const cnt = rd(p[1], o); o += size[p[1]]; const ix = []; for (let j = 0; j < cnt; j++) { ix.push(rd(p[2], o)); o += size[p[2]]; }
      for (let j = 1; j + 1 < cnt; j++) tris.push(ix[0], ix[j], ix[j+1]);
    }
  }
  return { nV: V.n, pos, tris: Uint32Array.from(tris), nT: tris.length / 3 };
}

// centred, scaled so the farthest vertex is at radius fit; area-weighted vertex normals; one grey colour (the scans carry none)
export function loadScans(names, fit) {
  const out = [];
  for (const name of names) {
    const f = FILES[name]; if (!f) throw new Error('unknown scan ' + name);
    const file = path.join(here, f[0]); if (!fs.existsSync(file)) throw new Error('missing ' + file + ' (see the header of scan_cases.mjs)');
    const m = readPly(file), n = m.nV, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], m.pos[i*3+k]); hi[k] = Math.max(hi[k], m.pos[i*3+k]); }
    const c = lo.map((v, k) => (v + hi[k]) / 2); let r = 0;
    for (let i = 0; i < n; i++) r = Math.max(r, Math.hypot(m.pos[i*3] - c[0], m.pos[i*3+1] - c[1], m.pos[i*3+2] - c[2]));
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) m.pos[i*3+k] = (m.pos[i*3+k] - c[k]) * fit / r;
    const nor = new Float64Array(n * 3), P = m.pos;
    for (let t = 0; t < m.tris.length; t += 3) {
      const a = m.tris[t] * 3, b = m.tris[t+1] * 3, d = m.tris[t+2] * 3;
      const ux = P[b] - P[a], uy = P[b+1] - P[a+1], uz = P[b+2] - P[a+2], vx = P[d] - P[a], vy = P[d+1] - P[a+1], vz = P[d+2] - P[a+2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [a, b, d]) { nor[k] += nx; nor[k+1] += ny; nor[k+2] += nz; }
    }
    for (let i = 0; i < n; i++) { const l = Math.hypot(nor[i*3], nor[i*3+1], nor[i*3+2]) || 1; nor[i*3] /= l; nor[i*3+1] /= l; nor[i*3+2] /= l; }
    out.push({ label: `${f[1]} (${n} vertices, ${m.nT} triangles)`, grid: f[2], mesh: { ...m, nor, col: new Float64Array(n * 3).fill(0.25) } });
  }
  return out;
}

// ---- MPEG G-PCC reference software (TMC13), geometry only. Points are put on a 2^bits grid over the box; duplicates merge.
export const tmc3Path = path.join(here, 'external/src/mpeg-pcc-tmc13/build/tmc3/Release/tmc3.exe');
export function gpcc(pos, n, bits, origin, span, extra = []) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpcc-')), inP = path.join(dir, 'in.ply'), bin = path.join(dir, 'out.bin'), outP = path.join(dir, 'dec.ply');
  const q = (2 ** bits - 1) / span, seen = new Set(), rows = [];
  for (let i = 0; i < n; i++) { const r = [0, 1, 2].map(k => Math.round((pos[i*3+k] - origin[k]) * q)).join(' '); if (!seen.has(r)) { seen.add(r); rows.push(r); } }
  fs.writeFileSync(inP, `ply\nformat ascii 1.0\nelement vertex ${rows.length}\nproperty float x\nproperty float y\nproperty float z\nend_header\n${rows.join('\n')}\n`);
  try {
    execFileSync(tmc3Path, ['--mode=0', `--uncompressedDataPath=${inP}`, `--compressedStreamPath=${bin}`, '--positionQuantizationScale=1', '--mergeDuplicatedPoints=1', ...extra], { stdio: 'pipe' });
    const t0 = performance.now();
    execFileSync(tmc3Path, ['--mode=1', `--compressedStreamPath=${bin}`, `--reconstructedDataPath=${outP}`, '--outputBinaryPly=0'], { stdio: 'pipe' });
    const decMs = performance.now() - t0, lines = fs.readFileSync(outP, 'latin1').split(/\r?\n/), h = lines.indexOf('end_header'), m = +lines.find(l => l.startsWith('element vertex')).split(' ')[2];
    const P = new Float32Array(m * 3); for (let i = 0; i < m; i++) { const w = lines[h + 1 + i].trim().split(/\s+/); for (let k = 0; k < 3; k++) P[i*3+k] = origin[k] + +w[k] / q; }
    return { bytes: fs.statSync(bin).size, n: m, inN: rows.length, P, N: new Float32Array(m * 3), decMs };
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
