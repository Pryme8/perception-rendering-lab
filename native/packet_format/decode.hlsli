// Reads the 32-byte packets written by pack.py (preset b30) in place of the 176-byte ones. Element 0 holds the ranges, elements
// 1..n the packets, then the table of uv rectangles, two to an element. Bit widths must match PRESETS['b30'].
struct Packed32 { uint4 a, b; };
StructuredBuffer<Packed32> gPacked : register(t0);
struct BitsP { uint w[8]; uint at; };
uint takeP(inout BitsP r, uint n) { uint i = r.at >> 5, s = r.at & 31u; uint v = r.w[i] >> s; if (s + n > 32u) v |= r.w[min(i + 1u, 7u)] << (32u - s); r.at += n; return v & ((1u << n) - 1u); }
BitsP openP(uint gid) { Packed32 e = gPacked[gid + 1u]; BitsP r; r.w[0] = e.a.x; r.w[1] = e.a.y; r.w[2] = e.a.z; r.w[3] = e.a.w; r.w[4] = e.b.x; r.w[5] = e.b.y; r.w[6] = e.b.z; r.w[7] = e.b.w; r.at = 0u; return r; }
float3 octP(uint x, uint y, uint n) { float q = float((1u << n) - 1u); float2 p = float2(x, y) / q * 2.0f - 1.0f; float z = 1.0f - abs(p.x) - abs(p.y); if (z < 0.0f) p = (1.0f - abs(p.yx)) * float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f); return normalize(float3(p, z)); }
float3 tangentP(float3 n) { return normalize(cross(abs(n.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0), n)); }
void clipP(inout BitsP r, float3 p, float st, out float4 c) {
    uint on = takeP(r, 1), two = takeP(r, 1), x = takeP(r, 8), y = takeP(r, 8), d = takeP(r, 8); c = 0.0f;
    if (on) { float3 u = octP(x, y, 8); float dd = -1.8f + d / 255.0f * 1.8f; c = float4(u, dot(u, p) - dd * st) * (two ? 2.0f : 1.0f); } }
WavePacketRaw loadPkt(uint gid) {
    float4 h0 = asfloat(gPacked[0].a), h1 = asfloat(gPacked[0].b); BitsP r = openP(gid); WavePacketRaw o;
    uint px = takeP(r, 16), py = takeP(r, 16), pz = takeP(r, 16); float3 p = h0.xyz + float3(px, py, pz) / 65535.0f * h0.w;
    uint nx = takeP(r, 11), ny = takeP(r, 11); float3 n = octP(nx, ny, 11);
    float st = exp(lerp(h1.x, h1.y, takeP(r, 10) / 1023.0f)), amp = exp(lerp(h1.z, h1.w, takeP(r, 6) / 63.0f));
    uint thin = takeP(r, 1), fl = takeP(r, 1), ds = takeP(r, 1); takeP(r, 5); float cr = takeP(r, 5) / 31.0f, cg = takeP(r, 6) / 63.0f, cb = takeP(r, 5) / 31.0f;
    r.at += 15u + 2u * 12u + 4u * 0u; r.at += 2u * (8u + 10u);
    o.p_st = float4(p, st); o.n_sn = float4(n, st * (thin ? 0.09f : 0.18f)); o.attr = float4(0, amp, 0, fl ? 3.0f : 0.0f); o.col = float4(cr * cr, cg * cg, cb * cb, float(ds)); o.t1_st2 = float4(tangentP(n), st);
    clipP(r, p, st, o.clipA); clipP(r, p, st, o.clipB); return o;
}
WavePktUv loadUv(uint gid) {
    BitsP r = openP(gid); WavePktUv o; r.at = 48u; uint nx = takeP(r, 11), ny = takeP(r, 11); float3 n = octP(nx, ny, 11), t = tangentP(n), b = cross(n, t); r.at += 10u + 6u + 3u;
    float layer = float(takeP(r, 5)); r.at += 16u; uint ri = takeP(r, 15); Packed32 e = gPacked[counts_u.x + 1u + (ri >> 1)]; float4 rc = asfloat((ri & 1u) ? e.b : e.a);
    uint u = takeP(r, 12), v = takeP(r, 12); float4 g[2];
    for (int k = 0; k < 2; k++) { float m = exp(lerp(log(1e-3f), log(50.0f), takeP(r, 8) / 255.0f)); float a = takeP(r, 10) / 1024.0f * 6.28318531f; g[k] = float4(m * (cos(a) * t + sin(a) * b), 0.0f); }
    o.tu = float4(g[0].xyz, lerp(rc.x, rc.z, u / 4095.0f)); o.tv = float4(g[1].xyz, lerp(rc.y, rc.w, v / 4095.0f)); o.tx = float4(layer, 0.588f, 0.588f, 0.588f); o.uvLim = rc; return o;
}
