// Unique morphing convex bodies under hardware ray tracing: support function in a box (procedural primitive) against
// triangle meshes sampled from the same function. The shape is supLocal of wild/unique-morph-shaders.js.
struct Body { float4 pos_r; float4 quat; float4 w; float4 b; float4 c; };   // w: ellipsoid, box, octahedron, cylinder; b: bevel, taper, sx, sy; c.x: sz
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
RWStructuredBuffer<Body> rwBodies : register(u0);
RWByteAddressBuffer rwOut : register(u1);
RWStructuredBuffer<Ray> rwRays : register(u2);
RWStructuredBuffer<Hit> rwHits : register(u3);

float3 qRot(float4 q, float3 v) { float3 t = 2 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
float3 qRotInv(float4 q, float3 v) { return qRot(float4(-q.xyz, q.w), v); }
uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float rnd(inout uint s) { s = hash(s + 0x9e3779b9u); return (s >> 8) / 16777216.0; }

float3 supLocal(Body mp, float3 dIn) {
  float3 d = normalize(dIn), s = float3(mp.b.zw, mp.c.x), sd = s * d;
  float3 p = (s * sd) * (mp.w.x * rsqrt(max(dot(sd, sd), 1e-12)));
  const float e2_ = 0.007225; float3 bW = (s / sqrt(d * d + e2_)) * mp.w.y; p += bW * d + d * (e2_ * (bW.x + bW.y + bW.z));
  float3 v2 = sd * sd, v4 = v2 * v2; float sum8 = max(dot(v4, v4), 1e-20); p += (s * sd * v2 * v4) * (mp.w.z * sqrt(sqrt(sqrt(sum8))) / sum8);
  float kXZ = mp.w.w * .5 * (s.x + s.z) / sqrt(d.x * d.x + d.z * d.z + e2_), kY = mp.w.w * s.y / sqrt(d.y * d.y + e2_);
  p += float3(d.x * kXZ, d.y * kY, d.z * kXZ) + d * (e2_ * (kXZ + kY));
  float3 e1 = float3(.32, .62, .32) * s; float o1 = .28 * s.y; float3 q1 = e1 * d; float l1 = sqrt(max(dot(q1, q1), 1e-12)), h1 = l1 + o1 * d.y; float3 g1 = e1 * q1 / l1 + float3(0, o1, 0);
  float3 e2 = float3(.82, .44, .82) * s; float o2 = -.22 * s.y; float3 q2 = e2 * d; float l2 = sqrt(max(dot(q2, q2), 1e-12)), h2 = l2 + o2 * d.y; float3 g2 = e2 * q2 / l2 + float3(0, o2, 0);
  float a = h1 * h1, b = h2 * h2, s4 = max(a * a + b * b, 1e-20); p += ((h1 * a) * g1 + (h2 * b) * g2) * (mp.b.y * sqrt(sqrt(s4)) / s4);
  return p + d * mp.b.x;
}
void extents(Body b, out float3 lo, out float3 hi) {      // along the body's own axes
  hi = float3(supLocal(b, float3(1, 0, 0)).x, supLocal(b, float3(0, 1, 0)).y, supLocal(b, float3(0, 0, 1)).z);
  lo = float3(supLocal(b, float3(-1, 0, 0)).x, supLocal(b, float3(0, -1, 0)).y, supLocal(b, float3(0, 0, -1)).z);
}
float2 perp2(float2 v) { return float2(-v.y, v.x); }
float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
bool inTri2(float2 a, float2 b, float2 c) { float x = cross2(a, b), y = cross2(b, c), z = cross2(c, a); return (x >= 0 && y >= 0 && z >= 0) || (x <= 0 && y <= 0 && z <= 0); }

// raySupportHit of the page, unchanged in method. o, d in the body's frame, d unit; returns distance and local normal.
bool raySupport(Body mp, float3 o, float3 d, int iters, float rel, out float tHit, out float3 n) {
  tHit = 1e9; n = float3(0, 1, 0); float rb = mp.pos_r.w; float bq = dot(o, d); if (bq > rb || dot(o, o) - bq * bq > rb * rb) return false;
  float3 e1 = normalize(cross(d, abs(d.x) > .7 ? float3(0, 1, 0) : float3(1, 0, 0))), e2 = cross(d, e1);
  float2 w = float2(dot(o, e1), dot(o, e2)); if (dot(w, w) < 1e-12) w = float2(1, 0);
  float3 dA = normalize(w.x * e1 + w.y * e2), A = supLocal(mp, dA); float2 a = float2(dot(A - o, e1), dot(A - o, e2)); if (dot(a, w) < 0) return false;
  w = -a; if (dot(w, w) < 1e-14) w = float2(1, 0);
  float3 dB = normalize(w.x * e1 + w.y * e2), B = supLocal(mp, dB); float2 bb = float2(dot(B - o, e1), dot(B - o, e2)); if (dot(bb, w) < 0) return false;
  float3 Cc = A, dC = dA; float2 cc = a; bool found = false;
  for (int k = 0; k < 12; k++) {
    w = perp2(bb - a); if (dot(w, a) > 0) w = -w; if (dot(w, w) < 1e-16) return false;
    dC = normalize(w.x * e1 + w.y * e2); Cc = supLocal(mp, dC); cc = float2(dot(Cc - o, e1), dot(Cc - o, e2)); if (dot(cc, w) < 0) return false;
    float2 q = perp2(cc - a); if (dot(q, bb - a) > 0) q = -q; if (dot(q, a) < 0) { bb = cc; B = Cc; dB = dC; continue; }
    q = perp2(cc - bb); if (dot(q, a - bb) > 0) q = -q; if (dot(q, bb) < 0) { a = cc; A = Cc; dA = dC; continue; }
    found = true; break;
  }
  if (!found) return false;
  n = -d; float tl = -1e9, tp = 1e9, last = -1, tol = rel * rb;
  for (int it = 0; it <= iters; it++) {
    float3 m = cross(B - A, Cc - A); if (dot(m, d) > 0) m = -m; float ml = length(m); if (ml < 1e-14) break; m /= ml;
    float md = min(dot(m, d), -1e-6); last = md; tp = dot(m, A - o) / md; if (it == iters && tl > -1e8) break;
    float3 X = supLocal(mp, m); float F = dot(m, X - o) / md; if (F > tl) { tl = F; n = m; } if (dot(X - A, m) < tol || it == iters) break;
    float2 x = float2(dot(X - o, e1), dot(X - o, e2));
    if (inTri2(x, a, bb)) { Cc = X; cc = x; dC = m; } else if (inTri2(x, bb, cc)) { A = X; a = x; dA = m; } else { B = X; bb = x; dB = m; }
  }
  if (min(min(dot(dA, dB), dot(dB, dC)), dot(dC, dA)) > .94 && tp - tl > 1e-6 * rb) {
    float3 q = (cross2(bb, cc) * dA + cross2(cc, a) * dB + cross2(a, bb) * dC) * sign(cross2(bb, cc) + cross2(cc, a) + cross2(a, bb)); if (dot(q, q) > 1e-24) n = normalize(q); }
  if (tp >= 1e8) return false;
  tHit = tp; if (tl > -1e8 && tp - tl < 12 * tol / max(-last, 1e-4)) tHit = .5 * (tp + tl); return tHit > 1e-4;
}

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
  if (i >= nRays * nVerts) return; { Body b = bodies[tris[gx + i / nVerts]]; float3 p = b.pos_r.xyz + qRot(b.quat, supLocal(b, dirs[nTris + i % nVerts])); rwOut.Store3((gy + i) * 12, asuint(p)); return; }
#endif
  if (i >= nBodies * nVerts) return; Body b = bodies[i / nVerts]; float3 p = supLocal(b, dirs[i % nVerts]);
  if (mode == 0) p = b.pos_r.xyz + qRot(b.quat, p); rwOut.Store3(i * 12, asuint(p));
}
// Ray lists shared by every method. mode 0: camera. 1: towards the sun from the reference hits. 2: one random bounce from them.
[RootSignature(RS)] [numthreads(8, 8, 1)] void csRays(uint3 id : SV_DispatchThreadID) {
  if (id.x >= gx || id.y >= gy) return; uint i = id.y * gx + id.x; Ray r; float2 uv = (float2(id.xy) + .5) / float2(gx, gy) * 2 - 1;
  r.o = camP; r.d = normalize(camF + uv.x * tanX * camR - uv.y * tanY * camU); r.tmin = .01; r.tmax = 1e5;
  if (mode > 0) { Hit h = hitsIn[i]; if (h.t < 0) { r.tmax = 0; r.tmin = 0; r.d = float3(0, 1, 0); }       // nothing to trace: a ray of no length
    else { r.o = r.o + r.d * h.t + h.n * .004; r.tmin = 0; uint s = hash(i + 77u); if (mode == 1) r.d = normalize(float3(.45, .8, .35));
      else { float z = rnd(s) * 2 - 1, a = rnd(s) * 6.2832; r.d = normalize(h.n * 1.0001 + float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z)); }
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
#ifdef LOD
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
