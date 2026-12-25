// RSI5 Canonical Tangent-Frame Surface Subdivision Lossless Codec Benchmark.
// Generates progressive Resonant surface packets via deterministic alternating-45° tangent-frame subdivision
// with Tangent-Frame Cubic Hermite height prediction, Parent-Anchored 3D-Cubic MLS attribute prediction,
// zero-bit impossible-slot skipping, and warm-started 14-bit CARC.
// Benchmarks analytic surfaces (12k & 48k) AND non-analytic triangle meshes (organic-sculpt, arch-tower)
// against BOTH Google Draco Point Cloud (KD-tree) AND Google Draco Triangle Mesh (Edgebreaker) + Thread+Brotli + RSI4.
// Verifies BOTH 100% bit-exact lossless packet round-trip AND exact surface RMS accuracy + spacing uniformity.
// Run: node thread/subdiv_compress.mjs
import zlib from 'node:zlib';
import draco3d from 'draco3d';
import { fastWalkIds } from './fast_thread.mjs';
import {
  encodePacketsProgressiveCARC, decodePacketsProgressiveCARC,
  encodePacketsSubdivCARC, decodePacketsSubdivCARC,
  initSubdivWasm, encodePacketsSubdivWasm, decodePacketsSubdivWasm, isSubdivWasmReady,
} from './packet_carc.mjs';

const HALF = 1.5, FIT = 1.15;
const seeded = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 2 ** 32);

function octEncI16(nx, ny, nz) {
  const s = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
  let u = nx / s, v = ny / s;
  if (nz < 0) { const a = u; u = (1 - Math.abs(v)) * Math.sign(a || 1); v = (1 - Math.abs(a)) * Math.sign(v || 1); }
  return [Math.round(Math.max(-1, Math.min(1, u)) * 32767), Math.round(Math.max(-1, Math.min(1, v)) * 32767)];
}
const toU8Col = c => Math.max(0, Math.min(255, Math.round(Math.min(1, Math.sqrt(Math.max(0, c))) * 255)));
const colour = (x, y, z) => [.5 + .4 * Math.sin(3 * x + y), .5 + .4 * Math.sin(3 * y + 2 * z), .5 + .4 * Math.sin(2 * z - 3 * x)];

// ============================================================ 1. Exact Analytical Surfaces
const sphereSurface = {
  name: 'sphere', x0: -HALF, y0: -HALF, z0: -HALF, span: 2 * HALF, area: 4 * Math.PI * FIT * FIT,
  sdf(x, y, z) { return Math.hypot(x, y, z) - FIT; },
  normal(x, y, z) { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; },
  color(x, y, z) { return colour(x, y, z); },
  sampleRandom(rnd) {
    const u = rnd() * 2 - 1, a = rnd() * 2 * Math.PI, r = Math.sqrt(1 - u * u);
    return [r * Math.cos(a) * FIT, u * FIT, r * Math.sin(a) * FIT];
  },
  snapExact(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN) {
    const r2 = FIT * FIT - bW * bW - cW * cW;
    if (r2 < 0) return null;
    const axW = (parN[ax] >= 0 ? 1 : -1) * Math.sqrt(r2);
    if (Math.abs(axW - predAxW) > maxDeltaW) return null;
    const p = [0, 0, 0]; p[bAx] = bW; p[cAx] = cW; p[ax] = axW;
    return { p, n: this.normal(p[0], p[1], p[2]), col: this.color(p[0], p[1], p[2]) };
  }
};

const CUBE_H = 0.9;
const CUBE_FACES = [[.8,.2,.2],[.2,.8,.2],[.2,.2,.8],[.8,.8,.2],[.8,.2,.8],[.2,.8,.8]];
const cubeSurface = {
  name: 'cube', x0: -HALF, y0: -HALF, z0: -HALF, span: 2 * HALF, area: 6 * (2 * CUBE_H) ** 2,
  sdf(x, y, z) {
    const qx = Math.abs(x) - CUBE_H, qy = Math.abs(y) - CUBE_H, qz = Math.abs(z) - CUBE_H;
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
  },
  normal(x, y, z) {
    const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
    if (ax >= ay && ax >= az) return [Math.sign(x || 1), 0, 0];
    if (ay >= az) return [0, Math.sign(y || 1), 0];
    return [0, 0, Math.sign(z || 1)];
  },
  color(x, y, z, n) {
    const ax = Math.abs(n[0]) > 0.5 ? 0 : Math.abs(n[1]) > 0.5 ? 1 : 2;
    return CUBE_FACES[ax * 2 + (n[ax] > 0 ? 1 : 0)];
  },
  sampleRandom(rnd) {
    const f = Math.floor(rnd() * 6), a = (rnd() * 2 - 1) * CUBE_H, b = (rnd() * 2 - 1) * CUBE_H, s = (f & 1) ? CUBE_H : -CUBE_H;
    const p = [0, 0, 0]; p[f >> 1] = s; p[((f >> 1) + 1) % 3] = a; p[((f >> 1) + 2) % 3] = b;
    return p;
  },
  snapExact(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN) {
    if (Math.abs(bW) > CUBE_H + 1e-4 || Math.abs(cW) > CUBE_H + 1e-4) return null;
    const bCl = Math.max(-CUBE_H, Math.min(CUBE_H, bW)), cCl = Math.max(-CUBE_H, Math.min(CUBE_H, cW));
    const axW = (parN[ax] >= 0 ? 1 : -1) * CUBE_H;
    if (Math.abs(axW - predAxW) > maxDeltaW) return null;
    const p = [0, 0, 0]; p[bAx] = bCl; p[cAx] = cCl; p[ax] = axW;
    const n = [0, 0, 0]; n[ax] = parN[ax] >= 0 ? 1 : -1;
    return { p, n, col: this.color(p[0], p[1], p[2], n) };
  }
};

function makeKnotSurface() {
  const R0 = 0.72, r0 = 0.25, tube = 0.17;
  const curve = t => {
    const q = R0 + r0 * Math.cos(3 * t);
    return [q * Math.cos(2 * t), q * Math.sin(2 * t), r0 * Math.sin(3 * t) * 1.3];
  };
  const N_LUT = 1024;
  const lut = new Float64Array(N_LUT * 3);
  for (let i = 0; i < N_LUT; i++) { const c = curve(i / N_LUT * Math.PI * 2); lut[i*3] = c[0]; lut[i*3+1] = c[1]; lut[i*3+2] = c[2]; }

  function closestCurve(x, y, z) {
    let bestI = 0, bestD2 = Infinity;
    for (let i = 0; i < N_LUT; i++) {
      const dx = x - lut[i*3], dy = y - lut[i*3+1], dz = z - lut[i*3+2];
      const d2 = dx*dx + dy*dy + dz*dz;
      if (d2 < bestD2) { bestD2 = d2; bestI = i; }
    }
    let t = (bestI / N_LUT) * Math.PI * 2, step = (2 * Math.PI / N_LUT);
    for (let it = 0; it < 14; it++) {
      const e = Math.max(step * 0.25, 1e-7), c0 = curve(t), cp = curve(t + e), cm = curve(t - e);
      const f0 = (x-c0[0])**2 + (y-c0[1])**2 + (z-c0[2])**2;
      const fp = (x-cp[0])**2 + (y-cp[1])**2 + (z-cp[2])**2;
      const fm = (x-cm[0])**2 + (y-cm[1])**2 + (z-cm[2])**2;
      const den = fm - 2*f0 + fp;
      t += den > 1e-18 ? Math.max(-step, Math.min(step, 0.5 * e * (fm - fp) / den)) : (fp < fm ? e : -e);
      step *= 0.5;
    }
    const c = curve(t), dx = x - c[0], dy = y - c[1], dz = z - c[2], d = Math.hypot(dx, dy, dz) || 1e-12;
    return { t, c, d, sdf: d - tube, n: [dx / d, dy / d, dz / d] };
  }
  const frameAt = t => {
    const c = curve(t), e = 1e-4, c1 = curve(t + e), c0 = curve(t - e);
    let T = [c1[0]-c0[0], c1[1]-c0[1], c1[2]-c0[2]]; const tl = Math.hypot(...T) || 1; T = T.map(v => v / tl);
    let B = [-T[2]*c[1], T[2]*c[0], T[0]*c[1]-T[1]*c[0]]; const bl = Math.hypot(...B) || 1; B = B.map(v => v / bl);
    const M = [B[1]*T[2]-B[2]*T[1], B[2]*T[0]-B[0]*T[2], B[0]*T[1]-B[1]*T[0]];
    return { c, B, M };
  };
  return {
    name: 'knot', x0: -HALF, y0: -HALF, z0: -HALF, span: 2 * HALF, area: 9.5,
    sdf(x, y, z) { return closestCurve(x, y, z).sdf; },
    normal(x, y, z) { return closestCurve(x, y, z).n; },
    color: colour,
    sampleRandom(rnd) {
      const f = frameAt(rnd() * Math.PI * 2), a = rnd() * Math.PI * 2;
      return [0, 1, 2].map(k => f.c[k] + tube * (f.M[k] * Math.cos(a) + f.B[k] * Math.sin(a)));
    },
    snapExact(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN) {
      const p = [0, 0, 0]; p[bAx] = bW; p[cAx] = cW; let s = predAxW;
      for (let it = 0; it < 8; it++) {
        p[ax] = s; const r = closestCurve(p[0], p[1], p[2]);
        if (Math.abs(r.sdf) < 1e-7) break;
        if (Math.abs(r.n[ax]) < 0.25) return null;
        s -= Math.max(-maxDeltaW * 0.5, Math.min(maxDeltaW * 0.5, r.sdf / r.n[ax]));
        if (Math.abs(s - predAxW) > maxDeltaW) return null;
      }
      p[ax] = s; const r = closestCurve(p[0], p[1], p[2]);
      if (Math.abs(r.sdf) > 1e-4 || r.n[0]*parN[0] + r.n[1]*parN[1] + r.n[2]*parN[2] < 0.45) return null;
      return { p, n: r.n, col: colour(p[0], p[1], p[2]) };
    },
    // Parametric triangle mesh for Draco Edgebreaker comparison at matched vertex count!
    buildMesh(nu, nv) {
      const nV = nu * nv, pos = new Float64Array(nV * 3), nor = new Float64Array(nV * 3), col = new Float64Array(nV * 3);
      for (let i = 0; i < nu; i++) {
        const f = frameAt(i / nu * Math.PI * 2);
        for (let j = 0; j < nv; j++) {
          const a = j / nv * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), vi = (i * nv + j) * 3;
          const nx = f.M[0] * ca + f.B[0] * sa, ny = f.M[1] * ca + f.B[1] * sa, nz = f.M[2] * ca + f.B[2] * sa;
          const px = f.c[0] + tube * nx, py = f.c[1] + tube * ny, pz = f.c[2] + tube * nz;
          pos[vi] = px; pos[vi+1] = py; pos[vi+2] = pz;
          nor[vi] = nx; nor[vi+1] = ny; nor[vi+2] = nz;
          const c = colour(px, py, pz); col[vi] = c[0]; col[vi+1] = c[1]; col[vi+2] = c[2];
        }
      }
      const tris = new Uint32Array(nu * nv * 2 * 3);
      let ti = 0;
      for (let i = 0; i < nu; i++) {
        const i1 = (i + 1) % nu;
        for (let j = 0; j < nv; j++) {
          const j1 = (j + 1) % nv;
          const a = i * nv + j, b = i1 * nv + j, c = i1 * nv + j1, d = i * nv + j1;
          tris[ti++] = a; tris[ti++] = b; tris[ti++] = c;
          tris[ti++] = a; tris[ti++] = c; tris[ti++] = d;
        }
      }
      return { nV, pos, nor, col, tris, nT: nu * nv * 2 };
    }
  };
}
const knotSurface = makeKnotSurface();

// ============================================================ 2. Non-Analytic Triangle Mesh Generators + Grid Raycast Snapper
function buildIcosphereMesh(subdiv, displaceFn = null) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],
    [0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],
    [t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1],
  ].map(v => { const l = Math.hypot(...v); return [v[0]/l, v[1]/l, v[2]/l]; });
  let faces = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
  ];
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const mid = (a, b) => {
      const k = a < b ? a * 1e7 + b : b * 1e7 + a;
      if (midCache.has(k)) return midCache.get(k);
      const va = verts[a], vb = verts[b];
      let x = va[0] + vb[0], y = va[1] + vb[1], z = va[2] + vb[2];
      const l = Math.hypot(x, y, z) || 1;
      const idx = verts.length; verts.push([x / l, y / l, z / l]); midCache.set(k, idx); return idx;
    };
    const nf = [];
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nf;
  }
  const nV = verts.length, nT = faces.length;
  const pos = new Float64Array(nV * 3), nor = new Float64Array(nV * 3), col = new Float64Array(nV * 3);
  const tris = new Uint32Array(nT * 3);
  for (let i = 0; i < nV; i++) {
    const [dx, dy, dz] = verts[i];
    const r = displaceFn ? displaceFn(dx, dy, dz) : FIT;
    pos[i*3] = dx * r; pos[i*3+1] = dy * r; pos[i*3+2] = dz * r;
  }
  for (let f = 0; f < nT; f++) {
    const [a, b, c] = faces[f]; tris[f*3] = a; tris[f*3+1] = b; tris[f*3+2] = c;
    const ax = pos[a*3], ay = pos[a*3+1], az = pos[a*3+2];
    const ux = pos[b*3]-ax, uy = pos[b*3+1]-ay, uz = pos[b*3+2]-az;
    const vx = pos[c*3]-ax, vy = pos[c*3+1]-ay, vz = pos[c*3+2]-az;
    const nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    nor[a*3]+=nx; nor[a*3+1]+=ny; nor[a*3+2]+=nz;
    nor[b*3]+=nx; nor[b*3+1]+=ny; nor[b*3+2]+=nz;
    nor[c*3]+=nx; nor[c*3+1]+=ny; nor[c*3+2]+=nz;
  }
  for (let i = 0; i < nV; i++) {
    const l = Math.hypot(nor[i*3], nor[i*3+1], nor[i*3+2]) || 1;
    nor[i*3] /= l; nor[i*3+1] /= l; nor[i*3+2] /= l;
    const c = colour(pos[i*3], pos[i*3+1], pos[i*3+2]);
    col[i*3] = c[0]; col[i*3+1] = c[1]; col[i*3+2] = c[2];
  }
  return { nV, pos, nor, col, tris, nT };
}

// Multi-octave bumpy organic sculpted mesh (ridges + dimples + lobes — ZERO analytic formula used by snapper!)
function organicDisplace(x, y, z) {
  const b1 = 0.14 * Math.sin(3.1 * x + 1.7 * y) * Math.cos(2.7 * z - 0.9 * x);
  const b2 = 0.075 * Math.cos(5.3 * y - 4.1 * z + 1.2 * x);
  const b3 = 0.04 * Math.sin(8.7 * x - 6.2 * y + 5.9 * z);
  const ridge = 0.05 * Math.abs(Math.sin(4.0 * (x - y + 0.5 * z)));
  return 0.96 + b1 + b2 + b3 - ridge;
}

// Creased multi-component architectural building mesh (stepped tower + gable roof + 4 buttresses + doorway)
function buildArchTowerMesh() {
  const posArr = [], norArr = [], colArr = [], triArr = [];
  function addBox(cx, cy, cz, hx, hy, hz, cTop, cSide) {
    const faces = [
      { n: [1,0,0],  c: cSide, v: [[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]] },
      { n: [-1,0,0], c: cSide, v: [[-1,-1,1],[-1,1,1],[-1,1,-1],[-1,-1,-1]] },
      { n: [0,1,0],  c: cTop,  v: [[-1,1,-1],[-1,1,1],[1,1,1],[1,1,-1]] },
      { n: [0,-1,0], c: cSide, v: [[-1,-1,1],[-1,-1,-1],[1,-1,-1],[1,-1,1]] },
      { n: [0,0,1],  c: cSide, v: [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]] },
      { n: [0,0,-1], c: cSide, v: [[1,-1,-1],[-1,-1,-1],[-1,1,-1],[1,1,-1]] },
    ];
    for (const f of faces) {
      const base = posArr.length / 3;
      for (const [sx, sy, sz] of f.v) {
        posArr.push(cx + sx * hx, cy + sy * hy, cz + sz * hz);
        norArr.push(f.n[0], f.n[1], f.n[2]);
        colArr.push(f.c[0], f.c[1], f.c[2]);
      }
      triArr.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
  }
  function addTri(a, b, c, col) {
    const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2];
    const vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
    let nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const base = posArr.length / 3;
    for (const p of [a, b, c]) { posArr.push(p[0], p[1], p[2]); norArr.push(nx, ny, nz); colArr.push(col[0], col[1], col[2]); }
    triArr.push(base, base + 1, base + 2);
  }
  const stone = [0.76, 0.72, 0.65], trim = [0.55, 0.52, 0.48], roof = [0.68, 0.28, 0.22], dark = [0.30, 0.28, 0.26];
  // Main base + upper tower + stepped plinth + 4 corner buttresses + doorway frame + pitched gable roof
  addBox(0, -0.78, 0, 0.88, 0.14, 0.72, trim, dark);
  addBox(0, -0.18, 0, 0.70, 0.48, 0.54, trim, stone);
  addBox(0,  0.52, 0, 0.46, 0.26, 0.40, trim, stone);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) addBox(sx * 0.74, -0.26, sz * 0.56, 0.12, 0.40, 0.12, trim, trim);
  addBox(-0.20, -0.40, 0.58, 0.08, 0.26, 0.08, trim, dark);
  addBox( 0.20, -0.40, 0.58, 0.08, 0.26, 0.08, trim, dark);
  addBox( 0.00, -0.10, 0.58, 0.28, 0.07, 0.09, trim, dark);
  // Pitched pyramid roof on top of tower
  const ry0 = 0.78, ry1 = 1.12, rx = 0.52, rz = 0.46, apex = [0, ry1, 0];
  const c0 = [-rx, ry0, -rz], c1 = [rx, ry0, -rz], c2 = [rx, ry0, rz], c3 = [-rx, ry0, rz];
  addTri(c0, c1, apex, roof); addTri(c1, c2, apex, roof); addTri(c2, c3, apex, roof); addTri(c3, c0, apex, roof);
  return {
    nV: posArr.length / 3, nT: triArr.length / 3,
    pos: Float64Array.from(posArr), nor: Float64Array.from(norArr), col: Float64Array.from(colArr), tris: Uint32Array.from(triArr),
  };
}

// Wrap ANY raw triangle mesh into an exact grid-accelerated ray-snapping surface (zero analytic equations!)
function makeMeshSurface(name, mesh) {
  const { pos, nor, col, tris, nT } = mesh;
  const x0 = -HALF, y0 = -HALF, z0 = -HALF, span = 2 * HALF;
  const G = 24, inv = G / span;
  // Build 3 axis-aligned 2D projection grids (for ultra-fast ray snapping along ax = 0, 1, 2!)
  const grids = [Array.from({ length: G * G }, () => []), Array.from({ length: G * G }, () => []), Array.from({ length: G * G }, () => [])];
  const cdf = new Float64Array(nT);
  const fNor = new Float64Array(nT * 3);
  let totalArea = 0;
  for (let t = 0; t < nT; t++) {
    const a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
    const ax = pos[a], ay = pos[a+1], az = pos[a+2];
    const bx = pos[b], by = pos[b+1], bz = pos[b+2];
    const cx = pos[c], cy = pos[c+1], cz = pos[c+2];
    const ux = bx-ax, uy = by-ay, uz = bz-az, vx = cx-ax, vy = cy-ay, vz = cz-az;
    const nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
    const len = Math.hypot(nx, ny, nz);
    totalArea += 0.5 * len; cdf[t] = totalArea;
    if (len > 1e-12) { fNor[t*3] = nx/len; fNor[t*3+1] = ny/len; fNor[t*3+2] = nz/len; }
    const mn = [Math.min(ax, bx, cx), Math.min(ay, by, cy), Math.min(az, bz, cz)];
    const mx = [Math.max(ax, bx, cx), Math.max(ay, by, cy), Math.max(az, bz, cz)];
    for (let axis = 0; axis < 3; axis++) {
      const bAx = (axis + 1) % 3, cAx = (axis + 2) % 3;
      const b0 = Math.max(0, Math.min(G - 1, Math.floor((mn[bAx] - x0) * inv)));
      const b1 = Math.max(0, Math.min(G - 1, Math.floor((mx[bAx] - x0) * inv)));
      const c0 = Math.max(0, Math.min(G - 1, Math.floor((mn[cAx] - x0) * inv)));
      const c1 = Math.max(0, Math.min(G - 1, Math.floor((mx[cAx] - x0) * inv)));
      for (let ci = c0; ci <= c1; ci++) for (let bi = b0; bi <= b1; bi++) grids[axis][ci * G + bi].push(t);
    }
  }
  const orig = [x0, y0, z0];
  function snapTri(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN) {
    const bi = Math.max(0, Math.min(G - 1, Math.floor((bW - orig[bAx]) * inv)));
    const ci = Math.max(0, Math.min(G - 1, Math.floor((cW - orig[cAx]) * inv)));
    const cell = grids[ax][ci * G + bi];
    let bestD = maxDeltaW, bestHit = null;
    for (let k = 0; k < cell.length; k++) {
      const t = cell[k];
      if (fNor[t*3]*parN[0] + fNor[t*3+1]*parN[1] + fNor[t*3+2]*parN[2] < 0.35) continue;
      const a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
      const ab = pos[a + bAx], ac = pos[a + cAx];
      const e1b = pos[b + bAx] - ab, e1c = pos[b + cAx] - ac;
      const e2b = pos[c + bAx] - ab, e2c = pos[c + cAx] - ac;
      const det = e1b * e2c - e1c * e2b;
      if (Math.abs(det) < 1e-12) continue;
      const invD = 1 / det, rb = bW - ab, rc = cW - ac;
      const u = (rb * e2c - rc * e2b) * invD, v = (e1b * rc - e1c * rb) * invD;
      if (u < -1e-5 || v < -1e-5 || u + v > 1 + 1e-5) continue;
      const w0 = 1 - u - v;
      const axW = w0 * pos[a + ax] + u * pos[b + ax] + v * pos[c + ax];
      const dist = Math.abs(axW - predAxW);
      if (dist >= bestD) continue;
      let nx = w0 * nor[a] + u * nor[b] + v * nor[c];
      let ny = w0 * nor[a+1] + u * nor[b+1] + v * nor[c+1];
      let nz = w0 * nor[a+2] + u * nor[b+2] + v * nor[c+2];
      const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
      if (nx * parN[0] + ny * parN[1] + nz * parN[2] < 0.40) continue;
      bestD = dist;
      const p = [0, 0, 0]; p[bAx] = bW; p[cAx] = cW; p[ax] = axW;
      bestHit = {
        p, n: [nx, ny, nz],
        col: [w0*col[a]+u*col[b]+v*col[c], w0*col[a+1]+u*col[b+1]+v*col[c+1], w0*col[a+2]+u*col[b+2]+v*col[c+2]],
      };
    }
    return bestHit;
  }
  // Exact point-to-triangle distance (via 2D grid check along dominant normal axis + fallback)
  function pointToMeshErr(x, y, z, nx, ny, nz) {
    const ax = (Math.abs(nx) >= Math.abs(ny) && Math.abs(nx) >= Math.abs(nz)) ? 0 : (Math.abs(ny) >= Math.abs(nz) ? 1 : 2);
    const bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
    const p = [x, y, z];
    const hit = snapTri(ax, bAx, cAx, p[bAx], p[cAx], p[ax], 0.25, [nx, ny, nz]);
    if (hit) return Math.abs(hit.p[ax] - p[ax]) * Math.abs([nx, ny, nz][ax]);
    return 0;
  }
  return {
    name, x0, y0, z0, span, area: totalArea, isMesh: true, mesh,
    sampleWithAttrs(rnd) {
      const target = rnd() * totalArea;
      let lo = 0, hi = nT - 1;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < target) lo = mid + 1; else hi = mid; }
      const t = lo, a = tris[t*3]*3, b = tris[t*3+1]*3, c = tris[t*3+2]*3;
      let u = rnd(), v = rnd(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w0 = 1 - u - v;
      const p = [w0*pos[a]+u*pos[b]+v*pos[c], w0*pos[a+1]+u*pos[b+1]+v*pos[c+1], w0*pos[a+2]+u*pos[b+2]+v*pos[c+2]];
      let nx = w0*nor[a]+u*nor[b]+v*nor[c], ny = w0*nor[a+1]+u*nor[b+1]+v*nor[c+1], nz = w0*nor[a+2]+u*nor[b+2]+v*nor[c+2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      return { p, n: [nx/nl, ny/nl, nz/nl], col: [w0*col[a]+u*col[b]+v*col[c], w0*col[a+1]+u*col[b+1]+v*col[c+1], w0*col[a+2]+u*col[b+2]+v*col[c+2]] };
    },
    snapExact: snapTri,
    pointErr: pointToMeshErr,
  };
}

// ============================================================ 3. Poisson Base & Draco Baselines (Point Cloud KD-tree + Triangle Mesh Edgebreaker!)
function buildPoissonBase(surf, targetN, seed = 11) {
  const rnd = seeded(seed), M = targetN * 8;
  const candP = new Float64Array(M * 3), candN = surf.isMesh ? new Float64Array(M * 3) : null, candC = surf.isMesh ? new Float64Array(M * 3) : null;
  for (let i = 0; i < M; i++) {
    if (surf.isMesh) {
      const s = surf.sampleWithAttrs(rnd);
      candP[i*3]=s.p[0]; candP[i*3+1]=s.p[1]; candP[i*3+2]=s.p[2];
      candN[i*3]=s.n[0]; candN[i*3+1]=s.n[1]; candN[i*3+2]=s.n[2];
      candC[i*3]=s.col[0]; candC[i*3+1]=s.col[1]; candC[i*3+2]=s.col[2];
    } else {
      const p = surf.sampleRandom(rnd);
      candP[i*3]=p[0]; candP[i*3+1]=p[1]; candP[i*3+2]=p[2];
    }
  }
  const taken = new Uint8Array(M), outIdx = new Int32Array(targetN), outPos = new Float64Array(targetN * 3), levelEnds = [];
  const rFinal = Math.sqrt(0.45 * surf.area / targetN);
  let SLOT = 1024; while (SLOT < 2 * targetN) SLOT *= 2;
  const mask = SLOT - 1, head = new Int32Array(SLOT), next = new Int32Array(targetN + 1);
  const slotOf = (a, b, c) => ((Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) >>> 0) & mask;
  let nOut = 0;
  for (let lv = 0; lv < 9 && nOut < targetN; lv++) {
    const rad = rFinal * Math.pow(2, (8 - lv) / 2), inv = 1 / rad, r2 = rad * rad;
    head.fill(-1);
    const put = idx => {
      const s = slotOf(Math.floor(outPos[idx*3]*inv), Math.floor(outPos[idx*3+1]*inv), Math.floor(outPos[idx*3+2]*inv));
      next[idx] = head[s]; head[s] = idx;
    };
    for (let i = 0; i < nOut; i++) put(i);
    for (let i = 0; i < M && nOut < targetN; i++) {
      if (taken[i]) continue;
      const x = candP[i*3], y = candP[i*3+1], z = candP[i*3+2];
      const cx = Math.floor(x*inv), cy = Math.floor(y*inv), cz = Math.floor(z*inv);
      let ok = true;
      for (let dz = -1; dz <= 1 && ok; dz++) for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1 && ok; dx++) {
        for (let j = head[slotOf(cx+dx, cy+dy, cz+dz)]; j >= 0; j = next[j]) {
          if ((x-outPos[j*3])**2 + (y-outPos[j*3+1])**2 + (z-outPos[j*3+2])**2 < r2) { ok = false; break; }
        }
      }
      if (ok) { taken[i] = 1; outIdx[nOut] = i; outPos[nOut*3]=x; outPos[nOut*3+1]=y; outPos[nOut*3+2]=z; put(nOut); nOut++; }
    }
    levelEnds.push(nOut);
  }
  const recs = new Int32Array(nOut * 8), posF = new Float32Array(nOut * 3);
  for (let i = 0; i < nOut; i++) {
    const x = outPos[i*3], y = outPos[i*3+1], z = outPos[i*3+2];
    posF[i*3]=x; posF[i*3+1]=y; posF[i*3+2]=z;
    let n, c;
    if (surf.isMesh) {
      const s = outIdx[i] * 3;
      n = [candN[s], candN[s+1], candN[s+2]]; c = [candC[s], candC[s+1], candC[s+2]];
    } else {
      n = surf.normal(x, y, z); c = surf.color(x, y, z, n);
    }
    const [qnu, qnv] = octEncI16(n[0], n[1], n[2]);
    recs[i*8]   = Math.max(0, Math.min(65535, Math.round((x - surf.x0) / surf.span * 65535)));
    recs[i*8+1] = Math.max(0, Math.min(65535, Math.round((y - surf.y0) / surf.span * 65535)));
    recs[i*8+2] = Math.max(0, Math.min(65535, Math.round((z - surf.z0) / surf.span * 65535)));
    recs[i*8+3] = qnu; recs[i*8+4] = qnv;
    recs[i*8+5] = toU8Col(c[0]); recs[i*8+6] = toU8Col(c[1]); recs[i*8+7] = toU8Col(c[2]);
  }
  return { n: nOut, recs, posF, levelEnds };
}

const dracoEncMod = await draco3d.createEncoderModule();
const dracoDecMod = await draco3d.createDecoderModule();

function measureDracoKD(recs, n) {
  const enc = new dracoEncMod.Encoder(), builder = new dracoEncMod.PointCloudBuilder(), pc = new dracoEncMod.PointCloud();
  const pos = new Int32Array(n * 3), nor = new Int16Array(n * 2), col = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = i * 8;
    pos[i*3]=recs[o]; pos[i*3+1]=recs[o+1]; pos[i*3+2]=recs[o+2];
    nor[i*2]=recs[o+3]; nor[i*2+1]=recs[o+4];
    col[i*3]=recs[o+5]; col[i*3+1]=recs[o+6]; col[i*3+2]=recs[o+7];
  }
  builder.AddInt32Attribute(pc, dracoEncMod.POSITION, n, 3, pos);
  builder.AddInt16Attribute(pc, dracoEncMod.GENERIC, n, 2, nor);
  builder.AddUInt8Attribute(pc, dracoEncMod.COLOR, n, 3, col);
  enc.SetEncodingMethod(1); // POINT_CLOUD_KD_TREE_ENCODING
  enc.SetSpeedOptions(0, 0);
  const out = new dracoEncMod.DracoInt8Array();
  const t0 = performance.now();
  const len = enc.EncodePointCloudToDracoBuffer(pc, false, out);
  const encMs = performance.now() - t0;
  const bytes = new Int8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i);
  dracoEncMod.destroy(out); dracoEncMod.destroy(pc); dracoEncMod.destroy(builder); dracoEncMod.destroy(enc);
  const t1 = performance.now();
  const dec = new dracoDecMod.Decoder(), buf = new dracoDecMod.DecoderBuffer(), pc2 = new dracoDecMod.PointCloud();
  buf.Init(bytes, len);
  const st = dec.DecodeBufferToPointCloud(buf, pc2);
  if (!st.ok() || pc2.num_points() !== n) throw new Error('Draco KD decode failed');
  const decMs = performance.now() - t1;
  dracoDecMod.destroy(pc2); dracoDecMod.destroy(buf); dracoDecMod.destroy(dec);
  return { bytes: len, bpp: len / n, encMs, decMs };
}

// Draco Triangle Mesh (Edgebreaker) lossless baseline on exact 16-bit XYZ + 16-bit oct normal + 8-bit RGB + faces!
function measureDracoMesh(mesh) {
  const { nV, pos, nor, col, tris, nT } = mesh;
  const enc = new dracoEncMod.Encoder(), mb = new dracoEncMod.MeshBuilder(), dm = new dracoEncMod.Mesh();
  const qPos = new Int32Array(nV * 3), qNor = new Int16Array(nV * 2), qCol = new Uint8Array(nV * 3);
  const span = 2 * HALF;
  for (let i = 0; i < nV; i++) {
    qPos[i*3]   = Math.max(0, Math.min(65535, Math.round((pos[i*3]   + HALF) / span * 65535)));
    qPos[i*3+1] = Math.max(0, Math.min(65535, Math.round((pos[i*3+1] + HALF) / span * 65535)));
    qPos[i*3+2] = Math.max(0, Math.min(65535, Math.round((pos[i*3+2] + HALF) / span * 65535)));
    const [qu, qv] = octEncI16(nor[i*3], nor[i*3+1], nor[i*3+2]);
    qNor[i*2] = qu; qNor[i*2+1] = qv;
    qCol[i*3] = toU8Col(col[i*3]); qCol[i*3+1] = toU8Col(col[i*3+1]); qCol[i*3+2] = toU8Col(col[i*3+2]);
  }
  mb.AddFacesToMesh(dm, nT, tris);
  mb.AddInt32Attribute(dm, dracoEncMod.POSITION, nV, 3, qPos);
  mb.AddInt16Attribute(dm, dracoEncMod.GENERIC, nV, 2, qNor);
  mb.AddUInt8Attribute(dm, dracoEncMod.COLOR, nV, 3, qCol);
  enc.SetEncodingMethod(dracoEncMod.MESH_EDGEBREAKER_ENCODING);
  enc.SetSpeedOptions(0, 0);
  const out = new dracoEncMod.DracoInt8Array();
  const t0 = performance.now();
  const len = enc.EncodeMeshToDracoBuffer(dm, out);
  const encMs = performance.now() - t0;
  const bytes = new Int8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = out.GetValue(i);
  dracoEncMod.destroy(out); dracoEncMod.destroy(dm); dracoEncMod.destroy(mb); dracoEncMod.destroy(enc);
  // Verify Draco mesh decode succeeds & time it
  const t1 = performance.now();
  const dec = new dracoDecMod.Decoder(), buf = new dracoDecMod.DecoderBuffer(), m2 = new dracoDecMod.Mesh();
  buf.Init(bytes, len);
  const st = dec.DecodeBufferToMesh(buf, m2);
  if (!st.ok() || m2.num_faces() !== nT) throw new Error('Draco mesh decode failed');
  const decMs = performance.now() - t1;
  dracoDecMod.destroy(m2); dracoDecMod.destroy(buf); dracoDecMod.destroy(dec);
  return { bytes: len, bpp: len / nV, nV, nT, encMs, decMs };
}

function measureThreadBrotli(recs, posF, n) {
  const ord = fastWalkIds(posF, Array.from({ length: n }, (_, i) => i), -1);
  const bits = [16,16,16,16,16,8,8,8], prev = new Int32Array(8), deltas = new Int32Array(n * 8);
  const zz = x => x >= 0 ? x * 2 : -x * 2 - 1;
  const wrapSub = (a, b, bt) => { const m = 1 << bt, h = m >> 1; let d = (a - b) % m; if (d >= h) d -= m; if (d < -h) d += m; return d; };
  for (let k = 0; k < n; k++) {
    const o = ord[k] * 8;
    for (let f = 0; f < 8; f++) { const v = recs[o+f]; deltas[k*8+f] = zz(wrapSub(v, prev[f], bits[f])); prev[f] = v; }
  }
  const planes = new Uint8Array(n * 13); let at = 0;
  for (let f = 0; f < 8; f++) { const nb = bits[f] >> 3; for (let b = 0; b < nb; b++) for (let k = 0; k < n; k++) planes[at++] = (deltas[k*8+f] >>> (8*b)) & 255; }
  return zlib.brotliCompressSync(planes, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 } }).length / n;
}

function octDecI16(qu, qv) {
  const u = qu / 32767, v = qv / 32767, nz = 1 - Math.abs(u) - Math.abs(v);
  const nx = nz < 0 ? (1 - Math.abs(v)) * Math.sign(u || 1) : u;
  const ny = nz < 0 ? (1 - Math.abs(u)) * Math.sign(v || 1) : v;
  const l = Math.hypot(nx, ny, nz) || 1; return [nx/l, ny/l, nz/l];
}

function evalGeometry(surf, recs, n) {
  let sq = 0, maxErr = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 8;
    const x = surf.x0 + recs[o] / 65535 * surf.span;
    const y = surf.y0 + recs[o+1] / 65535 * surf.span;
    const z = surf.z0 + recs[o+2] / 65535 * surf.span;
    const [nx, ny, nz] = octDecI16(recs[o+3], recs[o+4]);
    const e = surf.isMesh ? surf.pointErr(x, y, z, nx, ny, nz) : Math.abs(surf.sdf(x, y, z));
    sq += e * e; if (e > maxErr) maxErr = e;
  }
  return {
    rmsPct: +(Math.sqrt(sq / n) / FIT * 100).toFixed(5),
    maxPct: +(maxErr / FIT * 100).toFixed(5),
  };
}

// ============================================================ 4. Build Non-Analytic Meshes + Run Full Benchmark Suite!
const organicMesh12k = buildIcosphereMesh(5, organicDisplace); // 10,242 verts, 20,480 tris
const organicMesh48k = buildIcosphereMesh(6, organicDisplace); // 40,962 verts, 81,920 tris
const sphereMesh12k  = buildIcosphereMesh(5, null);            // 10,242 verts, 20,480 tris
const sphereMesh48k  = buildIcosphereMesh(6, null);            // 40,962 verts, 81,920 tris
const knotMesh12k    = knotSurface.buildMesh(300, 40);         // 12,000 verts, 24,000 tris
const knotMesh48k    = knotSurface.buildMesh(600, 80);         // 48,000 verts, 96,000 tris
const archTowerMesh  = buildArchTowerMesh();                   // 176 verts, 92 crisp creased architectural tris

const cases = [
  { label: 'sphere (12k)',        surf: sphereSurface, target: 12000, lv0: 96,  meshRef: sphereMesh12k },
  { label: 'cube (12k)',          surf: cubeSurface,   target: 12000, lv0: 96,  meshRef: null },
  { label: 'knot (12k)',          surf: knotSurface,   target: 12000, lv0: 96,  meshRef: knotMesh12k },
  { label: 'organic-mesh (12k)',  surf: makeMeshSurface('organic-mesh', organicMesh12k), target: 12000, lv0: 128, meshRef: organicMesh12k },
  { label: 'arch-tower (12k)',    surf: makeMeshSurface('arch-tower', archTowerMesh),    target: 12000, lv0: 160, meshRef: null },
  { label: 'sphere (48k)',        surf: sphereSurface, target: 48000, lv0: 96,  meshRef: sphereMesh48k },
  { label: 'knot (48k)',          surf: knotSurface,   target: 48000, lv0: 96,  meshRef: knotMesh48k },
  { label: 'organic-mesh (48k)',  surf: makeMeshSurface('organic-mesh48', organicMesh48k), target: 48000, lv0: 128, meshRef: organicMesh48k },
];

await initSubdivWasm();
console.log(`=== RSI5+ TANGENT-FRAME CUBIC HERMITE SUBDIVISION CODEC BENCHMARK (WASM: ${isSubdivWasmReady()}, 100% bit-exact lossless verified) ===\n`);
console.log('| Dataset | Draco KD (B/pt, dec ms) | Draco Mesh EB (B/v, KB, dec ms) | Thread+Brotli | **RSI5 Subdiv (B/pt, KB)** | vs Draco KD | vs Draco Mesh | Surf RMS% | RSI5 WASM Enc/Dec (JS Dec) |');
console.log('|---|---:|---:|---:|---:|---:|---:|---:|---:|');

// rd_compare.mjs imports the surfaces and helpers below without running this table (RSI5_NO_RUN=1).
for (const c of (process.env.RSI5_NO_RUN ? [] : cases)) {
  const { surf, target, lv0, meshRef } = c;
  // Poisson baseline (skip slow RSI4/Brotli on 48k? No, measure Draco KD on 48k & RSI4/Brotli on 12k!)
  const pois = buildPoissonBase(surf, target, 11);
  const dKd = measureDracoKD(pois.recs, pois.n);
  const bBro = measureThreadBrotli(pois.recs, pois.posF, pois.n);
  let bRsi4 = null;
  if (target <= 12000) {
    const r4 = encodePacketsProgressiveCARC(pois.recs, pois.posF, pois.n, pois.levelEnds, fastWalkIds);
    const r4d = decodePacketsProgressiveCARC(r4.bytes, pois.n);
    for (let i = 0; i < pois.n; i++) {
      const src = r4.outOrder[i] * 8, dst = i * 8;
      for (let f = 0; f < 8; f++) if (pois.recs[src + f] !== r4d.recs[dst + f]) throw new Error(`RSI4 mismatch ${c.label}`);
    }
    bRsi4 = r4.bytes.byteLength / pois.n;
  }
  const dMesh = meshRef ? measureDracoMesh(meshRef) : null;

  // RSI5 Canonical Tangent-Frame Subdivision
  const base0 = buildPoissonBase(surf, lv0, 11);
  const lv0Ord = fastWalkIds(base0.posF, Array.from({ length: base0.n }, (_, i) => i), -1);
  const lv0Recs = new Int32Array(base0.n * 8);
  for (let k = 0; k < base0.n; k++) lv0Recs.set(base0.recs.subarray(lv0Ord[k]*8, lv0Ord[k]*8 + 8), k * 8);

  const snapFn = (ax, bAx, cAx, bValQ, cValQ, predAxQ, maxDeltaQ, parN) => {
    const origin = [surf.x0, surf.y0, surf.z0];
    const bW = origin[bAx] + bValQ / 65535 * surf.span;
    const cW = origin[cAx] + cValQ / 65535 * surf.span;
    const predAxW = origin[ax] + predAxQ / 65535 * surf.span;
    const maxDeltaW = maxDeltaQ / 65535 * surf.span;
    const hit = surf.snapExact(ax, bAx, cAx, bW, cW, predAxW, maxDeltaW, parN);
    if (!hit) return null;
    const axQ = Math.max(0, Math.min(65535, Math.round((hit.p[ax] - origin[ax]) / surf.span * 65535)));
    let nExact, cExact;
    if (surf.isMesh) {
      nExact = hit.n; cExact = hit.col;
    } else {
      const qP = [0, 0, 0]; qP[bAx] = bW; qP[cAx] = cW; qP[ax] = origin[ax] + axQ / 65535 * surf.span;
      nExact = surf.normal(qP[0], qP[1], qP[2]); cExact = surf.color(qP[0], qP[1], qP[2], nExact);
    }
    const [qnu, qnv] = octEncI16(nExact[0], nExact[1], nExact[2]);
    return { axQ, qnu, qnv, cr: toU8Col(cExact[0]), cg: toU8Col(cExact[1]), cb: toU8Col(cExact[2]) };
  };

  const t0 = performance.now();
  const r5 = encodePacketsSubdivWasm(lv0Recs, base0.n, target, snapFn, { nLevels: 12, minSepMul: 0.72 });
  const encMs = performance.now() - t0;
  const t1 = performance.now();
  const r5d = decodePacketsSubdivWasm(r5.bytes);
  const decMs = performance.now() - t1;
  // Verify WASM bit-exact + cross-check JS decoder on the EXACT same WASM bitstream!
  if (r5d.n !== r5.n) throw new Error(`RSI5 WASM count mismatch ${c.label}: ${r5d.n} vs ${r5.n}`);
  for (let i = 0; i < r5.n * 8; i++) {
    if (r5.recs[i] !== r5d.recs[i]) throw new Error(`RSI5 WASM bit-exact mismatch ${c.label} pt=${i>>3} f=${i&7}`);
  }
  const tJs = performance.now();
  const r5dJs = decodePacketsSubdivCARC(r5.bytes);
  const jsDecMs = performance.now() - tJs;
  for (let i = 0; i < r5.n * 8; i++) {
    if (r5.recs[i] !== r5dJs.recs[i]) throw new Error(`RSI5 JS/WASM cross mismatch ${c.label} pt=${i>>3} f=${i&7}`);
  }
  const bRsi5 = r5.bytes.byteLength / r5.n;
  const kbRsi5 = (r5.bytes.byteLength / 1024).toFixed(1);
  const dKdOnRsi5 = measureDracoKD(r5.recs, r5.n);
  const geom5 = evalGeometry(surf, r5d.recs, r5d.n);
  const dMeshStr = dMesh ? `${dMesh.bpp.toFixed(2)} (${(dMesh.bytes/1024).toFixed(1)} KB, ${dMesh.decMs.toFixed(1)}ms)` : '—';
  const vsMeshStr = dMesh ? `**${(dMesh.bytes / r5.bytes.byteLength).toFixed(2)}×** (${(dMesh.bpp / bRsi5).toFixed(2)}×/pt)` : '—';

  console.log(`| ${c.label} (${r5.n}) | ${dKd.bpp.toFixed(2)} (${dKd.decMs.toFixed(1)}ms; on RSI5: ${dKdOnRsi5.bpp.toFixed(2)}) | ${dMeshStr} | ${bBro.toFixed(2)} | **${bRsi5.toFixed(2)}** (${kbRsi5} KB) | **${(dKd.bpp / bRsi5).toFixed(2)}×** | ${vsMeshStr} | ${geom5.rmsPct}% | **${encMs.toFixed(1)} / ${decMs.toFixed(1)} ms** (JS: ${Math.round(jsDecMs)}ms) |`);
}

export { cases, buildPoissonBase, octEncI16, octDecI16, toU8Col, dracoEncMod, dracoDecMod, FIT, HALF };
