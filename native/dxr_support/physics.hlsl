// Rigid-body physics of wild/unique-morph-shaders.js on the same support functions: spatial grid, GJK, EPA, four Jacobi passes.
#include "support.hlsli"
#ifndef TAU
#define TAU .05      // a Newton step shorter than this (radians) is taken as the last one
#endif
#ifndef EPS
#define EPS .01      // step of the finite differences
#endif
#ifndef MAXIT
#define MAXIT 16
#endif
#define RSP "RootConstants(num32BitConstants=12, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7), UAV(u8), UAV(u9), UAV(u10), UAV(u11), UAV(u12), UAV(u13), UAV(u14), UAV(u15)"
cbuffer P : register(b0) { float dt; float simTime; float H; uint n; uint maxP; uint maxC; uint G; float stir; uint stepId; uint cacheMask; uint pad0, pad1; };
struct State { float4 vel_im; float4 ang_iI; float4 phase; float4 freq_rad; };
struct Contact { int ia; int ib; float depth; float jn; float4 n; float4 p; };
struct SV { float3 p; float3 a; };
struct Job { uint ia, ib, gn, pad; SV s[4]; };
RWStructuredBuffer<Body> B : register(u0); RWStructuredBuffer<State> S : register(u1); RWStructuredBuffer<uint> cnts : register(u2);   // pairs, epa, contacts, max radius, max height
RWStructuredBuffer<uint> gCount : register(u3); RWStructuredBuffer<uint2> gCell : register(u4); RWStructuredBuffer<uint> gIdx : register(u5); RWStructuredBuffer<float4> gPos : register(u6);
RWStructuredBuffer<uint2> pairs : register(u7); RWStructuredBuffer<Contact> contacts : register(u8); RWStructuredBuffer<int64_t> acc : register(u9);      // five a body: pairs of 32-bit sums
 RWStructuredBuffer<Job> jobs : register(u10);
RWStructuredBuffer<uint> ind : register(u11); RWStructuredBuffer<uint> blk : register(u12);
RWStructuredBuffer<uint64_t> cacheOld : register(u13); RWStructuredBuffer<uint64_t> cacheNew : register(u14); RWStructuredBuffer<uint2> slow : register(u15);
static const float MARGIN = .012, SLOP = .004, FP = 32768;
float3 wsup(Body b, float3 o, float3 d) { return qRot(b.quat, supLocal(b, qRotInv(b.quat, d))) + (b.pos_r.xyz - o); }
float3 closestTri(float3 a, float3 b, float3 c) {
  float3 ab = b - a, ac = c - a; float d1 = -dot(ab, a), d2 = -dot(ac, a); if (d1 <= 0 && d2 <= 0) return float3(1, 0, 0);
  float d3 = -dot(ab, b), d4 = -dot(ac, b); if (d3 >= 0 && d4 <= d3) return float3(0, 1, 0);
  float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) { float v = d1 / max(d1 - d3, 1e-20); return float3(1 - v, v, 0); }
  float d5 = -dot(ab, c), d6 = -dot(ac, c); if (d6 >= 0 && d5 <= d6) return float3(0, 0, 1);
  float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) { float w = d2 / max(d2 - d6, 1e-20); return float3(1 - w, 0, w); }
  float va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20); return float3(0, 1 - w, w); }
  return float3(va, vb, vc) / max(va + vb + vc, 1e-20);
}
[RootSignature(RSP)] [numthreads(1, 1, 1)] void csBegin() { for (uint i = 0; i < 8; i++) cnts[i] = 0; }
// Morph and stir, as csPhysPrep of the page.
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csPrep(uint3 id : SV_DispatchThreadID) {
  uint i = id.x; float lr = 0, ly = 0;
  if (i < n) {
    Body br = B[i]; State ps = S[i]; float tm = simTime; float4 ph = ps.phase; float f0 = ps.freq_rad.x, f1 = ps.freq_rad.y, R = ps.freq_rad.z;
    float t0 = tm * f0 + ph.x, t1 = tm * f1 + ph.y, t2 = tm * (f0 * .73 + .19) + ph.z, t3 = tm * (f1 * .61 + .23) + ph.w;
    float eE = .06 + .22 * (.5 + .5 * sin(t0)), eB = .10 + .36 * (.5 + .5 * sin(t1 + 1.05)), eO = .10 + .36 * (.5 + .5 * sin(t2 + 2.10)), eC = .08 + .32 * (.5 + .5 * sin(t3 + 3.15));
    float eT = .10 + .30 * (.5 + .5 * sin(t0 * .81 - t1 * .43 + ph.z)), eV = .025 + .055 * (.5 + .5 * cos(t2 * .67 + ph.w));
    float ax = .30 * sin(t1 * .71 + ph.x * 1.7), ay = .30 * sin(t2 * .63 + ph.y * 2.3); float3 s = clamp(exp(float3(ax, ay, -(ax + ay) * .72)), .68, 1.42);
    float sM = max(s.x, max(s.y, s.z)), cR = eC * .5 * (s.x + s.z), cH = eC * s.y, sc = R / max(eE * sM + eB * length(s) * 1.011 + eO * sM + sqrt(cR * cR + cH * cH) * 1.008 + eT * 1.07 * sM + eV, 1e-4), rb = R * 1.015;
    br.w = float4(eE, eB, eO, eC) * sc; br.b = float4(max(eV * sc, .015), eT * sc, s.x, s.y); br.c = float4(s.z, 0, 0, 0); br.pos_r.w = rb;
    float3 v = ps.vel_im.xyz; v.y -= 9.8 * dt;
    if (stir > 0) { float3 p = br.pos_r.xyz; float r = sqrt(max(p.x * p.x + p.z * p.z, 1e-4)); float3 tang = float3(-p.z, 0, p.x) / r, rad = float3(p.x, 0, p.z) / r;
      float wave = sin(atan2(p.z, p.x) * 2 - simTime * 1.35 + float(i % 7u) * .15), low = saturate(1 - p.y / max(H * .5, 3.2)), rm = clamp(r / max(H * .85, 1), .15, 1);
      float3 a = tang * (stir * (.72 + .42 * sin(simTime * .25)) * rm * (.45 + .55 * low)); a += rad * clamp((H * (.46 + .16 * sin(simTime * .55 + float(i % 13u))) - r) * .32, -1.5, 1.5) * low;
      a.y += max(0, wave - .4) * stir * .72 * saturate(1 - p.y / max(H * .28, 2)); v += a * dt; float sp = length(v); if (sp > 6.2) v *= 6.2 / sp; }
    ps.vel_im.xyz = v; lr = rb; ly = max(br.pos_r.y + max(v.y, 0) * dt + rb, 0); B[i] = br; S[i] = ps;
  }
  lr = WaveActiveMax(lr); ly = WaveActiveMax(ly); if (WaveIsFirstLane()) { InterlockedMax(cnts[3], asuint(lr)); InterlockedMax(cnts[4], asuint(ly)); }
}
int3 cellOf(float3 p) { float r2 = 2 * asfloat(cnts[3]) + MARGIN + 1e-3; float x = max(max(r2, 2 * H / G), .5), y = max(max(r2, (asfloat(cnts[4]) + .5) / G), .5); return clamp(int3(floor((p + float3(H, 0, H)) / float3(x, y, x))), 0, int(G) - 1); }
uint flat3(int3 c) { return uint((c.z * int(G) + c.y) * int(G) + c.x); }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csCount(uint3 id : SV_DispatchThreadID) { if (id.x < n) InterlockedAdd(gCount[flat3(cellOf(B[id.x].pos_r.xyz))], 1); }
groupshared uint sh[256];
void scan(uint t) { for (uint o = 1; o < 256; o <<= 1) { uint v = t >= o ? sh[t - o] : 0; GroupMemoryBarrierWithGroupSync(); sh[t] += v; GroupMemoryBarrierWithGroupSync(); } }
[RootSignature(RSP)] [numthreads(256, 1, 1)] void csScanA(uint3 w : SV_GroupID, uint t : SV_GroupIndex) { uint i = w.x * 256 + t, c = gCount[i]; sh[t] = c; GroupMemoryBarrierWithGroupSync(); scan(t); gCell[i] = uint2(t ? sh[t - 1] : 0, c); if (t == 255) blk[w.x] = sh[255]; }
[RootSignature(RSP)] [numthreads(256, 1, 1)] void csScanB(uint t : SV_GroupIndex) { uint nb = G * G * G / 256, k, s = 0; for (k = t * 4; k < t * 4 + 4; k++) if (k < nb) s += blk[k]; sh[t] = s; GroupMemoryBarrierWithGroupSync(); scan(t);
  uint a = t ? sh[t - 1] : 0; for (k = t * 4; k < t * 4 + 4; k++) if (k < nb) { uint c = blk[k]; blk[k] = a; a += c; } }
[RootSignature(RSP)] [numthreads(256, 1, 1)] void csScanC(uint3 w : SV_GroupID, uint t : SV_GroupIndex) { uint i = w.x * 256 + t; uint2 c = gCell[i]; c.x += blk[w.x]; gCell[i] = c; gCount[i] = c.x; }      // counts become cursors
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csFill(uint3 id : SV_DispatchThreadID) { if (id.x >= n) return; float4 p = B[id.x].pos_r; uint s; InterlockedAdd(gCount[flat3(cellOf(p.xyz))], 1, s); gIdx[s] = id.x; gPos[s] = p; }
[RootSignature(RSP)] [numthreads(256, 1, 1)] void csClear(uint3 id : SV_DispatchThreadID) { gCount[id.x] = 0; }
// Contact directions of the last step, one 64-bit word a slot: step, pair tag, direction. The largest word wins a slot, so the result does not depend on thread order.
uint2 pairKey(uint a, uint b) { uint h = hash(a * 0x9E3779B1u ^ hash(b + 0x51ED270Bu)); return uint2(h & cacheMask, hash(h ^ (b * 0x85EBCA6Bu)) & 0xffff); }
uint octPack(float3 v) { v /= abs(v.x) + abs(v.y) + abs(v.z); float2 o = v.z >= 0 ? v.xy : (1 - abs(v.yx)) * float2(v.x >= 0 ? 1 : -1, v.y >= 0 ? 1 : -1); uint2 u = uint2(round((o * .5 + .5) * 65535)); return u.x | (u.y << 16); }
float3 octUnpack(uint u) { float2 o = float2(u & 0xffff, u >> 16) / 65535 * 2 - 1; float3 v = float3(o, 1 - abs(o.x) - abs(o.y)); if (v.z < 0) v.xy = (1 - abs(v.yx)) * float2(v.x >= 0 ? 1 : -1, v.y >= 0 ? 1 : -1); return normalize(v); }
void cachePut(uint a, uint b, float3 d) { uint2 k = pairKey(a, b); InterlockedMax(cacheNew[k.x], (uint64_t(((stepId & 0xffff) << 16) | k.y) << 32) | octPack(d)); }
bool cacheGet(uint a, uint b, out float3 d) { uint2 k = pairKey(a, b); uint64_t v = cacheOld[k.x]; d = octUnpack(uint(v)); return uint(v >> 32) == ((((stepId - 1) & 0xffff) << 16) | k.y); }
[RootSignature(RSP)] [numthreads(256, 1, 1)] void csCacheClear(uint3 id : SV_DispatchThreadID) { if (id.x <= cacheMask) { cacheOld[id.x] = 0; cacheNew[id.x] = 0; } }
void addContact(int a, int b, float d, float3 nn, float3 p) { uint s; InterlockedAdd(cnts[2], 1, s); if (s < maxC) { Contact c; c.ia = a; c.ib = b; c.depth = d; c.jn = 0; c.n = float4(nn, 0); c.p = float4(p, 0); contacts[s] = c; } }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csBroad(uint3 id : SV_DispatchThreadID) {
  uint i = id.x; if (i >= n) return; Body br = B[i]; float3 p = br.pos_r.xyz; float ri = br.pos_r.w;
  const float3 wN[5] = { float3(0, 1, 0), float3(1, 0, 0), float3(-1, 0, 0), float3(0, 0, 1), float3(0, 0, -1) }; const float2 tl[4] = { float2(.04, 0), float2(-.04, 0), float2(0, .04), float2(0, -.04) };
  for (int w = 0; w < 5; w++) { float wd = w ? -H : 0; if (dot(p, wN[w]) - ri > wd + MARGIN) continue; float3 dn = -wN[w], e1 = normalize(cross(dn, abs(dn.x) > .7 ? float3(0, 1, 0) : float3(1, 0, 0))), e2 = cross(dn, e1);
    for (int t = 0; t < 4; t++) { float3 q = wsup(br, 0, normalize(dn + e1 * tl[t].x + e2 * tl[t].y)); float d = wd - dot(q, wN[w]); if (d > -MARGIN) addContact(-1, int(i), d, wN[w], q); } }
  int3 c = cellOf(p), lo = max(c - 1, 0), hi = min(c + 1, int(G) - 1);
  for (int z = lo.z; z <= hi.z; z++) for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++) { uint2 g = gCell[flat3(int3(x, y, z))];
    for (uint t = g.x; t < g.x + g.y; t++) { uint j = gIdx[t]; if (j <= i) continue; float4 q = gPos[t]; float3 d = q.xyz - p; float r = ri + q.w + MARGIN; if (dot(d, d) <= r * r) { uint s; InterlockedAdd(cnts[0], 1, s); if (s < maxP) pairs[s] = uint2(i, j); } } }
}
[RootSignature(RSP)] [numthreads(1, 1, 1)] void csInd() { uint4 v = (min(uint4(cnts[0], cnts[1], cnts[2], cnts[5]), uint4(maxP, maxP, maxC, maxP)) + 63) / 64; for (uint i = 0; i < 4; i++) { ind[i * 3] = v[i]; ind[i * 3 + 1] = 1; ind[i * 3 + 2] = 1; } }

#ifdef SLOW
#define KEEP(a, b, d) cachePut(a, b, d)
#else
#define KEEP(a, b, d)
#endif
SV mk(Body a, Body b, float3 o, float3 d) { SV s; s.a = wsup(a, o, d); s.p = s.a - wsup(b, o, -d); return s; }
static SV gs[4]; static float gl[4]; static int gn;
bool reduceS() {
  float l[4] = { 1, 0, 0, 0 };
  if (gn == 2) { float3 ab = gs[1].p - gs[0].p; float t = saturate(-dot(gs[0].p, ab) / max(dot(ab, ab), 1e-20)); l[0] = 1 - t; l[1] = t; }
  if (gn == 3) { float3 q = closestTri(gs[0].p, gs[1].p, gs[2].p); l[0] = q.x; l[1] = q.y; l[2] = q.z; }
  if (gn == 4) { const int4 ix[4] = { int4(0, 1, 2, 3), int4(0, 3, 1, 2), int4(0, 2, 3, 1), int4(1, 3, 2, 0) }; float best = 1e30; int3 bf = 0; float3 bl = 0; bool any = false;
    for (int f = 0; f < 4; f++) { int4 q = ix[f]; float3 a = gs[q.x].p, nn = cross(gs[q.y].p - a, gs[q.z].p - a); float side = dot(nn, gs[q.w].p - a), o = -dot(nn, a); if (side * o > 0 && abs(side) > 1e-10) continue;
      float3 lf = closestTri(a, gs[q.y].p, gs[q.z].p), v = a * lf.x + gs[q.y].p * lf.y + gs[q.z].p * lf.z; float d = dot(v, v); if (d < best) { best = d; bf = q.xyz; bl = lf; any = true; } }
    if (!any) return false; SV k0 = gs[bf.x], k1 = gs[bf.y], k2 = gs[bf.z]; gs[0] = k0; gs[1] = k1; gs[2] = k2; gn = 3; l[0] = bl.x; l[1] = bl.y; l[2] = bl.z; l[3] = 0; }
  int k = 0; float kl[4] = { 0, 0, 0, 0 }; for (int i = 0; i < gn; i++) if (l[i] > 1e-7) { gs[k] = gs[i]; kl[k] = l[i]; k++; } gn = k; gl = kl; return true;
}
void toEpa(uint a, uint b) { uint s; InterlockedAdd(cnts[1], 1, s); if (s < maxP) { Job j; j.ia = a; j.ib = b; j.gn = uint(gn); j.pad = 0; j.s = gs; jobs[s] = j; } }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csGjk(uint3 id : SV_DispatchThreadID) {
#ifdef SLOW
  if (id.x >= min(cnts[5], maxP)) return; uint2 pr = slow[id.x];
#else
  if (id.x >= min(cnts[0], maxP)) return; uint2 pr = pairs[id.x];
#endif
  Body a = B[pr.x], b = B[pr.y]; float3 o = a.pos_r.xyz, v = o - b.pos_r.xyz; if (dot(v, v) < 1e-12) v = float3(1, 0, 0);
  int i; for (i = 0; i < 4; i++) { gs[i].p = 0; gs[i].a = 0; gl[i] = 0; } float3 d0 = normalize(v); gs[0] = mk(a, b, o, -d0); if (dot(gs[0].p, d0) >= MARGIN) return; gn = 1; gl[0] = 1; v = gs[0].p;
  for (int it = 0; it < 20; it++) {
    float d2 = dot(v, v); if (d2 < 1e-10) break; SV w = mk(a, b, o, -v / sqrt(d2)); bool done = d2 - dot(v, w.p) <= max(1e-6 * d2, 1e-10); for (i = 0; i < gn; i++) if (distance(gs[i].p, w.p) < 1e-6) done = true;
    if (!done) { SV ks[4] = gs; int kn = gn; float kl[4] = gl; gs[gn] = w; gn++; if (!reduceS()) { toEpa(pr.x, pr.y); return; } float3 r = 0; for (i = 0; i < gn; i++) r += gl[i] * gs[i].p; if (dot(r, r) < d2 * (1 - 1e-6)) { v = r; continue; } gs = ks; gn = kn; gl = kl; }
    if (dot(v, w.p) <= 0) break; float sep = sqrt(d2); if (sep < MARGIN) { float3 pa = o; for (i = 0; i < gn; i++) pa += gl[i] * gs[i].a; addContact(int(pr.x), int(pr.y), -sep, -v / sep, pa - .5 * v); KEEP(pr.x, pr.y, -v / sep); } return;
  }
  toEpa(pr.x, pr.y);
}
struct Face { uint ijk; float d; float3 n; }; static SV ev[24]; static Face ef[44]; static uint ee[36];
float span(int k) { if (k == 2) return length(ev[1].p - ev[0].p); float3 c = cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p); if (k == 3) return length(c); if (k == 4) return abs(dot(c, ev[3].p - ev[0].p)); return 1; }
void addFace(inout uint nf, uint i, uint j, uint k, float3 inside) { float3 m = cross(ev[j].p - ev[i].p, ev[k].p - ev[i].p); float l = length(m); if (l < 1e-9 || nf >= 44) return; m /= l; if (dot(m, ev[i].p - inside) < 0) { m = -m; uint t = j; j = k; k = t; } Face f; f.ijk = i | (j << 8) | (k << 16); f.d = dot(m, ev[i].p); f.n = m; ef[nf++] = f; }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csEpa(uint3 id : SV_DispatchThreadID) {
  if (id.x >= min(cnts[1], maxP)) return; Job jb = jobs[id.x]; Body A = B[jb.ia], C = B[jb.ib]; float3 o = A.pos_r.xyz; uint f, g; for (f = 0; f < 24; f++) { ev[f].p = 0; ev[f].a = 0; } for (f = 0; f < 4; f++) ev[f] = jb.s[f]; int m = int(jb.gn);
  const float3 dirs8[8] = { float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1), (float3).57735, (float3)-.57735 };
  while (m > 1 && span(m) < 1e-7) m--;
  for (int k = 0; k < 24 && m < 4; k++) { float3 d = dirs8[k % 8]; if (m == 3) { d = normalize(cross(ev[1].p - ev[0].p, ev[2].p - ev[0].p)); if (k & 1) d = -d; } ev[m] = mk(A, C, o, d); m++; if (span(m) < 1e-7) m--; }
  if (m < 4) return; float3 inside = (ev[0].p + ev[1].p + ev[2].p + ev[3].p) * .25; uint nv = 4, nf = 0; addFace(nf, 0, 1, 2, inside); addFace(nf, 0, 3, 1, inside); addFace(nf, 0, 2, 3, inside); addFace(nf, 1, 3, 2, inside); Face best = ef[0];
  for (int st = 0; st < 18 && nv < 23; st++) {
    best = ef[0]; for (f = 1; f < nf; f++) if (ef[f].d < best.d) best = ef[f]; SV w = mk(A, C, o, best.n); if (dot(w.p, best.n) - best.d < 6e-4) break; ev[nv] = w; uint ne = 0, keep = 0;
    for (f = 0; f < nf; f++) { Face F = ef[f]; uint3 v = uint3(F.ijk & 255, (F.ijk >> 8) & 255, (F.ijk >> 16) & 255);
      if (dot(F.n, w.p - ev[v.x].p) > 1e-7) { for (uint e = 0; e < 3; e++) { uint x = v[e], y = v[(e + 1) % 3]; bool hit = false; for (g = 0; g < ne; g++) if (ee[g] == (y | (x << 8))) { ee[g] = ee[ne - 1]; ne--; hit = true; break; } if (!hit && ne < 36) ee[ne++] = x | (y << 8); } } else ef[keep++] = F; }
    nf = keep; for (g = 0; g < ne; g++) addFace(nf, ee[g] & 255, (ee[g] >> 8) & 255, nv, inside); nv++; if (!nf) break;
  }
  SV a = ev[best.ijk & 255], b = ev[(best.ijk >> 8) & 255], c = ev[(best.ijk >> 16) & 255]; float3 l = closestTri(a.p, b.p, c.p), pa = a.a * l.x + b.a * l.y + c.a * l.z + o, p = a.p * l.x + b.p * l.y + c.p * l.z;
  addContact(int(jb.ia), int(jb.ib), max(best.d, 0), best.n, pa - .5 * p); KEEP(jb.ia, jb.ib, best.n);
}
int64_t two(int lo, int hi) { return (int64_t(hi) << 32) + int64_t(lo); }      // sums of these keep both sums exact
int2 untwo(int64_t s) { int lo = int(s & 0xffffffff); return int2(lo, int((s - int64_t(lo)) >> 32)); }
void addAcc(uint k, float3 dv, float3 dw, float3 dp) { int3 a = int3(clamp(round(dv * FP), -1e8, 1e8)), b = int3(clamp(round(dw * FP), -1e8, 1e8)), c = int3(clamp(round(dp * FP), -1e8, 1e8));
  k *= 5; InterlockedAdd(acc[k], two(a.x, a.y)); InterlockedAdd(acc[k + 1], two(a.z, b.x)); InterlockedAdd(acc[k + 2], two(b.y, b.z)); InterlockedAdd(acc[k + 3], two(c.x, c.y)); InterlockedAdd(acc[k + 4], two(c.z, 1)); }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csSolve(uint3 id : SV_DispatchThreadID) {
  if (id.x >= min(cnts[2], maxC)) return; Contact c = contacts[id.x]; float3 nn = c.n.xyz; State pB = S[c.ib]; float3 rb = c.p.xyz - B[c.ib].pos_r.xyz, vb = pB.vel_im.xyz + cross(pB.ang_iI.xyz, rb), va = 0, ra = 0; float mB = pB.vel_im.w, iB = pB.ang_iI.w, mA = 0, iA = 0;
  if (c.ia >= 0) { State pA = S[c.ia]; ra = c.p.xyz - B[c.ia].pos_r.xyz; va = pA.vel_im.xyz + cross(pA.ang_iI.xyz, ra); mA = pA.vel_im.w; iA = pA.ang_iI.w; }
#define KN(d) (mB + mA + iB * dot(cross(rb, d), cross(rb, d)) + iA * dot(cross(ra, d), cross(ra, d)))
  float3 rv = vb - va; float vn = dot(rv, nn), tg = c.depth < 0 ? c.depth / dt : (vn < -1.4 ? -.14 * vn : 0), jn = max(0, (tg - vn) / max(KN(nn), 1e-6)), push = max(0, c.depth - SLOP) * .20; if (jn <= 1e-6 && push <= 1e-6) return;
  float3 t1 = normalize(cross(nn, abs(nn.x) > .7 ? float3(0, 1, 0) : float3(1, 0, 0))), t2 = cross(nn, t1); float2 jt = float2(-dot(rv, t1) / max(KN(t1), 1e-6), -dot(rv, t2) / max(KN(t2), 1e-6)); float jl = length(jt), mj = .5 * jn; if (jl > mj && jl > 1e-6) jt *= mj / jl;
  float3 J = nn * jn + t1 * jt.x + t2 * jt.y; float pm = mA + mB > 1e-6 ? push / (mA + mB) : 0; addAcc(uint(c.ib), J * mB, cross(rb, J) * iB, nn * (pm * mB)); if (c.ia >= 0) addAcc(uint(c.ia), -J * mA, -cross(ra, J) * iA, -nn * (pm * mA));
}
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csApply(uint3 id : SV_DispatchThreadID) {
  uint i = id.x; if (i >= n) return; uint q = i * 5; int2 e = untwo(acc[q + 4]); if (!e.y) return; int2 a = untwo(acc[q]), b = untwo(acc[q + 1]), c = untwo(acc[q + 2]), d = untwo(acc[q + 3]); float k = 1 / (FP * max(e.y * .55, 1));
  S[i].vel_im.xyz += float3(a.x, a.y, b.x) * k; S[i].ang_iI.xyz += float3(b.y, c.x, c.y) * k; B[i].pos_r.xyz += float3(d.x, d.y, e.x) * k; for (uint j = 0; j < 5; j++) acc[q + j] = 0;
}
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csMove(uint3 id : SV_DispatchThreadID) {
  uint i = id.x; if (i >= n) return; Body b = B[i]; State s = S[i]; float dm = exp(-.18 * dt); float3 v = s.vel_im.xyz * dm, w = s.ang_iI.xyz * dm; float l = length(w); if (l > 10) w *= 10 / l; float r = b.pos_r.w; float3 p = b.pos_r.xyz + v * dt; p.xz = clamp(p.xz, -H + r * .25, H - r * .25); p.y = max(p.y, r * .25);
  float4 q = b.quat; q = normalize(q + .5 * dt * float4(w.x * q.w + w.y * q.z - w.z * q.y, w.y * q.w + w.z * q.x - w.x * q.z, w.z * q.w + w.x * q.y - w.y * q.x, -dot(w, q.xyz))); B[i].pos_r = float4(p, r); B[i].quat = q; S[i].vel_im.xyz = v; S[i].ang_iI.xyz = w;
}

// One solver for touching and nearly touching pairs. With h the support function of A - B, the signed overlap is the smallest h(n) over unit n:
// positive inside, minus the distance outside. The pair starts from its direction in the last step and takes Newton steps on the sphere; the curvature comes
// from two more support evaluations. Any n with h(n) < -MARGIN proves the pair apart at once. What does not settle goes to the old GJK and EPA route.
static Body nA, nB; static float3x3 nR; static float3 nC;      // everything in A's frame: nR turns B's frame into it, nC is B's centre
float3x3 qMat(float4 q) { float3 a = qRot(q, float3(1, 0, 0)), b = qRot(q, float3(0, 1, 0)), c = cross(a, b); return float3x3(a.x, b.x, c.x, a.y, b.y, c.y, a.z, b.z, c.z); }
SV ev2(float3 d) { SV s; s.a = supLocal(nA, d); s.p = s.a - mul(nR, supLocal(nB, mul(-d, nR))) - nC; return s; }
[RootSignature(RSP)] [numthreads(64, 1, 1)] void csNarrow(uint3 id : SV_DispatchThreadID) {
  if (id.x >= min(cnts[0], maxP)) return; uint2 pr = pairs[id.x]; nA = B[pr.x]; nB = B[pr.y]; float3x3 Ra = qMat(nA.quat); nR = mul(transpose(Ra), qMat(nB.quat)); nC = mul(nB.pos_r.xyz - nA.pos_r.xyz, Ra);
  float3 n; bool warm = cacheGet(pr.x, pr.y, n); if (warm) n = mul(n, Ra); else n = normalize(nC + float3(1e-7, 0, 0)); float3 nP = n, st = 0; float fP = 1e9; const float E = EPS;
  for (int it = 0; it < MAXIT; it++) {
    SV s = ev2(n); float f = dot(s.p, n); if (f < -MARGIN) { cachePut(pr.x, pr.y, mul(Ra, n)); return; }
    if (f > fP + 1e-5) { st *= .35; n = normalize(nP + st); continue; }
    float3 e1 = normalize(cross(n, abs(n.x) > .7 ? float3(0, 1, 0) : float3(1, 0, 0))), e2 = cross(n, e1); SV s1 = ev2(n + e1 * E), s2 = ev2(n + e2 * E); s1.p = (s1.p - s.p) / E; s1.a = (s1.a - s.a) / E; s2.p = (s2.p - s.p) / E; s2.a = (s2.a - s.a) / E;
    float2 g = float2(dot(s.p, e1), dot(s.p, e2)); float a = dot(s1.p, e1) - f, c = dot(s2.p, e2) - f, b = .5 * (dot(s1.p, e2) + dot(s2.p, e1)), mu = .5 * (a + c) - sqrt(.25 * (a - c) * (a - c) + b * b); bool ok = mu > .02; if (!ok) { a += .1 - mu; c += .1 - mu; }
    float2 x = -float2(c * g.x - b * g.y, a * g.y - b * g.x) / (a * c - b * b); float l = length(x);
    if (ok && l < TAU) { n = normalize(n + e1 * x.x + e2 * x.y); s.p += s1.p * x.x + s2.p * x.y; s.a += s1.a * x.x + s2.a * x.y; f = dot(s.p, n); float3 w = mul(Ra, n); cachePut(pr.x, pr.y, w); if (f > -MARGIN) addContact(int(pr.x), int(pr.y), f, w, nA.pos_r.xyz + mul(Ra, s.a - .5 * s.p)); return; }
    if (l > .6) x *= .6 / l; nP = n; fP = f; st = e1 * x.x + e2 * x.y; n = normalize(n + st);
  }
  uint k; InterlockedAdd(cnts[8], 1); InterlockedAdd(cnts[5], 1, k); if (k < maxP) slow[k] = pr;
}
