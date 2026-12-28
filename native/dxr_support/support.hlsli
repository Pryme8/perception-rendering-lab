// The morphing support function and its ray search, from wild/unique-morph-shaders.js. Shared by both tests.
struct Body { float4 pos_r; float4 quat; float4 w; float4 b; float4 c; };   // w: ellipsoid, box, octahedron, cylinder; b: bevel, taper, sx, sy; c.x: sz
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

