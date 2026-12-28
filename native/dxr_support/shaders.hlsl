// Unique morphing convex bodies under hardware ray tracing: support function in a box (procedural primitive) against
// triangle meshes sampled from the same function. The shape is supLocal of wild/unique-morph-shaders.js.
#include "support.hlsli"
struct Ray { float3 o; float tmin; float3 d; float tmax; };
struct Hit { float t; float3 n; };
cbuffer C : register(b0) {
  float3 camP; float tanX; float3 camR; float tanY; float3 camU; uint nBodies; float3 camF; float time;
  uint nVerts; uint nTris; uint mode; int maxIter; float relTol; uint nRays; uint gx; uint gy;
};
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<Body> bodies : register(t1);
StructuredBuffer<float3> dirs : register(t2);
StructuredBuffer<uint> tris : register(t3);
StructuredBuffer<Ray> rays : register(t4);
StructuredBuffer<Hit> hitsIn : register(t5);
StructuredBuffer<uint> chunkMap : register(t5);        // moving test: 4 starts a chunk, then body numbers
RWStructuredBuffer<Body> rwBodies : register(u0);
RWByteAddressBuffer rwOut : register(u1);
RWStructuredBuffer<Ray> rwRays : register(u2);
RWStructuredBuffer<Hit> rwHits : register(u3);


#define RS "RootConstants(num32BitConstants=24, b0), SRV(t0, flags=DATA_VOLATILE), SRV(t1, flags=DATA_VOLATILE), SRV(t2, flags=DATA_VOLATILE), SRV(t3, flags=DATA_VOLATILE), SRV(t4, flags=DATA_VOLATILE), SRV(t5, flags=DATA_VOLATILE), UAV(u0), UAV(u1), UAV(u2), UAV(u3)"

// One frame of motion: every body drifts, turns and morphs between two shapes of its own.
[RootSignature(RS)] [numthreads(64, 1, 1)] void csAnimate(uint3 id : SV_DispatchThreadID) {
  uint i = id.x; if (i >= nBodies) return; uint s = hash(i * 7919u + 13u); Body b; uint gz = nBodies / (gx * gy);
  float3 g = float3(i % gx, (i / gx) % gy, i / (gx * gy)) - float3(gx - 1, gy - 1, gz - 1) * .5;
  float3 ph = float3(rnd(s), rnd(s), rnd(s)) * 6.2832, j = float3(rnd(s), rnd(s), rnd(s)) - .5;
  b.pos_r.xyz = g * .95 + j * .3 + .15 * sin(ph + time * float3(1.3, 1.7, 1.1));
  float3 ax = normalize(float3(rnd(s), rnd(s), rnd(s)) - .5 + 1e-3); float an = ph.x + time * (.5 + rnd(s)); b.quat = float4(ax * sin(an * .5), cos(an * .5));
  float4 w0 = pow(float4(rnd(s), rnd(s), rnd(s), rnd(s)), 3), w1 = pow(float4(rnd(s), rnd(s), rnd(s), rnd(s)), 3); float2 tp = pow(float2(rnd(s), rnd(s)), 3);
  float k = .5 + .5 * sin(ph.y + time * (.8 + rnd(s))); float n0 = dot(w0, 1) + tp.x + 1e-3, n1 = dot(w1, 1) + tp.y + 1e-3;
  b.w = lerp(w0 / n0, w1 / n1, k) * .9; b.b = float4(.03, lerp(tp.x / n0, tp.y / n1, k) * .9, .26 + .2 * rnd(s), .26 + .2 * rnd(s)); b.c = float4(.26 + .2 * rnd(s), 0, 0, 0);
  float3 lo, hi; b.pos_r.w = 1; extents(b, lo, hi); b.pos_r.w = length(max(abs(lo), abs(hi))) + .002; rwBodies[i] = b;
}
// Tight box around each body in world axes: six support queries.
[RootSignature(RS)] [numthreads(64, 1, 1)] void csBoxes(uint3 id : SV_DispatchThreadID) {
  if (id.x >= nBodies) return; Body b = bodies[id.x]; float3 lo, hi;
  for (int a = 0; a < 3; a++) { float3 e = 0; e[a] = 1; float3 l = qRotInv(b.quat, e); hi[a] = dot(l, supLocal(b, l)); lo[a] = dot(l, supLocal(b, -l)); }
  rwOut.Store3(id.x * 24, asuint(b.pos_r.xyz + lo - 1e-3)); rwOut.Store3(id.x * 24 + 12, asuint(b.pos_r.xyz + hi + 1e-3));
}
// 64-byte instance records. mode 0: a unit box stretched over the body's own box. mode 1: rigid placement of a mesh.
[RootSignature(RS)] [numthreads(64, 1, 1)] void csInstances(uint3 id : SV_DispatchThreadID) {
  if (id.x >= nBodies) return; Body b = bodies[id.x]; float3 lo = 0, sc = 1; if (mode == 0) { float3 hi; extents(b, lo, hi); lo -= 1e-3; sc = hi + 1e-3 - lo; }
  float3 X = qRot(b.quat, float3(1, 0, 0)), Y = qRot(b.quat, float3(0, 1, 0)), Z = qRot(b.quat, float3(0, 0, 1)), T = b.pos_r.xyz + qRot(b.quat, lo); X *= sc.x; Y *= sc.y; Z *= sc.z;
  uint o = id.x * 64; rwOut.Store4(o, asuint(float4(X.x, Y.x, Z.x, T.x))); rwOut.Store4(o + 16, asuint(float4(X.y, Y.y, Z.y, T.y))); rwOut.Store4(o + 32, asuint(float4(X.z, Y.z, Z.z, T.z)));
  // blas address: base in rays-count constants; stride nRays (256-byte units)
  uint2 base = uint2(gx, gy); uint add = mode == 1 ? id.x * nRays : 0; uint lo32 = base.x + (add << 8), hi32 = base.y + (add >> 24) + (lo32 < base.x ? 1 : 0);
  rwOut.Store4(o + 48, uint4(id.x | 0xff000000u, 0, lo32, hi32));
}
[RootSignature(RS)] [numthreads(64, 1, 1)] void csVerts(uint3 id : SV_DispatchThreadID) {   // mode 0: world space, 1: body space
  uint i = id.y * 65535u * 64u + id.x;
#ifdef LOD      // one level: nRays bodies from place gx of the sorted list, directions from place nTris, written from vertex gy on
  if (i >= nRays * nVerts) return; { 
#ifdef CHUNK
    Body b = bodies[chunkMap[gx + i / nVerts]];
#else
    Body b = bodies[tris[gx + i / nVerts]];
#endif
    float3 p = b.pos_r.xyz + qRot(b.quat, supLocal(b, dirs[nTris + i % nVerts])); rwOut.Store3((gy + i) * 12, asuint(p)); return; }
#endif
  if (i >= nBodies * nVerts) return; Body b = bodies[i / nVerts]; float3 p = supLocal(b, dirs[i % nVerts]);
  if (mode == 0) p = b.pos_r.xyz + qRot(b.quat, p); rwOut.Store3(i * 12, asuint(p));
}
// Ray lists shared by every method. mode 0: camera. 1: towards the sun from the reference hits. 2: one random bounce from them.
[RootSignature(RS)] [numthreads(8, 8, 1)] void csRays(uint3 id : SV_DispatchThreadID) {
  if (id.x >= gx || id.y >= gy) return; uint i = id.y * gx + id.x; Ray r; float2 uv = (float2(id.xy) + .5) / float2(gx, gy) * 2 - 1;
  r.o = camP; r.d = normalize(camF + uv.x * tanX * camR - uv.y * tanY * camU); r.tmin = .01; r.tmax = 1e5;
#ifdef FLOOR     // moving test: a floor at y = 0 inside the arena (half size in "time"), found without tracing on both sides
  float ft = r.d.y < 0 ? -r.o.y / r.d.y : 1e5; float3 fp = r.o + r.d * ft; bool onFloor = ft < 1e5 && max(abs(fp.x), abs(fp.z)) < time; if (onFloor) r.tmax = ft;
#else
  bool onFloor = false; float ft = 0;
#endif
  if (mode > 0) { Hit h = hitsIn[i]; r.tmax = 1e5; if (h.t < 0 && onFloor) { h.t = ft; h.n = float3(0, 1, 0); } if (h.t < 0) { r.tmax = 0; r.tmin = 0; r.d = float3(0, 1, 0); }       // nothing to trace: a ray of no length
    else { r.o = r.o + r.d * h.t + h.n * .004; r.tmin = 0; uint s = hash(i + 77u); if (mode == 1) r.d = normalize(float3(.45, .8, .35));
      else { float z = rnd(s) * 2 - 1, a = rnd(s) * 6.2832; r.d = normalize(h.n * 1.0001 + float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z)); }
      
#ifdef FLOOR
      if (r.d.y < 0) r.tmax = max(-r.o.y / r.d.y, 1e-3);
#endif
      if (dot(r.d, h.n) <= 0) r.tmax = 0; } }
  rwRays[i] = r;
}
#ifdef TRACE
[RootSignature(RS)] [numthreads(8, 8, 1)] void csTrace(uint3 id : SV_DispatchThreadID) {
  if (id.x >= gx || id.y >= gy) return; uint i = id.y * gx + id.x; Ray r = rays[i]; Hit h; h.t = -1; h.n = 0;
  if (r.tmax > 0) {
    RayDesc rd; rd.Origin = r.o; rd.Direction = r.d; rd.TMin = r.tmin; rd.TMax = r.tmax; const bool any = mode == 1;
#ifdef TRI
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
#else
    RayQuery<RAY_FLAG_SKIP_TRIANGLES> q;
#endif
    q.TraceRayInline(scene, any ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 0xff, rd); float3 bn = 0; uint bi = 0;
    while (q.Proceed()) {
#ifndef TRI
      if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
#ifdef INST
        uint k = q.CandidateInstanceID();
#else
        uint k = q.CandidatePrimitiveIndex();
#endif
        Body b = bodies[k]; float t; float3 n;
        if (raySupport(b, qRotInv(b.quat, r.o - b.pos_r.xyz), qRotInv(b.quat, r.d), maxIter, relTol, t, n) && t > r.tmin && t < q.CommittedRayT()) { q.CommitProceduralPrimitiveHit(t); bn = n; bi = k; }
      }
#endif
    }
#ifdef TRI
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
      h.t = q.CommittedRayT(); if (!any) {
        uint pi = q.CommittedPrimitiveIndex();
#ifdef INST
        uint k = q.CommittedInstanceID(), tr = pi;
#else
#ifdef CHUNK
        uint lv = q.CommittedGeometryIndex(); uint4 T4 = uint4(20, 80, 320, 1280), tb = uint4(0, 20, 100, 420); uint k = chunkMap[chunkMap[q.CommittedInstanceID() * 4 + lv] + pi / T4[lv]], tr = tb[lv] + pi % T4[lv];
#elif defined(LOD)
        uint lv = q.CommittedGeometryIndex(); uint4 T4 = uint4(20, 80, 320, 1280), off = uint4(0, nVerts, nTris, nRays), tb = uint4(0, 20, 100, 420); uint k = tris[5100 + off[lv] + pi / T4[lv]], tr = tb[lv] + pi % T4[lv];
#else
        uint k = pi / nTris, tr = pi % nTris;
#endif
#endif
        float2 bc = q.CommittedTriangleBarycentrics(); float3 n = dirs[tris[tr * 3]] * (1 - bc.x - bc.y) + dirs[tris[tr * 3 + 1]] * bc.x + dirs[tris[tr * 3 + 2]] * bc.y; h.n = normalize(qRot(bodies[k].quat, n)); } }
#else
    if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) { h.t = q.CommittedRayT(); if (!any) h.n = normalize(qRot(bodies[bi].quat, bn)); }
#endif
  }
  rwHits[i] = h;
}
#endif
