// Native DirectX 12 DXR 1.1 + HLSL SM 6.6 Benchmark Shaders
// Benchmark 1: DXR 1.1 Hardware RT Cores (RayQuery) vs 96 KB 64-Bit Brick Surfel GI (u32 & SM 6.6 u64 + WaveActive)
// Benchmark 2: SM 6.6 64-Bit InterlockedMin Visibility Splatting + WaveActive vs 16x16 8-Bucket Tile-Binned Point Splatting vs HW Triangle Rasterization
// Benchmark 3: Exact Native Port of resonant/sponza.html Wave-Blended Packet Renderer (wave_pkt: csMainDB) vs HW Tri Direct vs Nearest-Disc Tile Point Splatting

#ifndef BENCH3
cbuffer BenchCB : register(b0) {
    float4x4 vp;
    float4 camPos_tanX;      // xyz = camPos, w = tanHalfFovX
    float4 camRight_tanY;    // xyz = camRight, w = tanHalfFovY
    float4 camUp_near;       // xyz = camUp, w = near
    float4 camFwd_far;       // xyz = camFwd, w = far
    float4 sunDir_int;       // xyz = sunDir, w = sunInt
    float4 sunCol_bias;      // rgb = sunCol, w = shBias
    float4 shOrigin_halfE;   // xyz = shOrigin, w = shHalfExtent
    float4 shRight_dSpan;    // xyz = shRight, w = shDepthSpan
    float4 shUp_shRes;       // xyz = shUp, w = shadowRes (2048)
    float4 shFwd_skyB;       // xyz = shFwd, w = skyBright
    float4 gridMin_giStr;    // xyz = gMin, w = giStr
    float4 gridInv_expo;     // xyz = gInv (32,16,24 / span), w = exposure
    float4 probeInv_discMul; // xyz = pInv (48,24,36 / span), w = discMul (1.24)
    float4 fineInv_alpha;    // xyz = fInv (128,64,96 / span), w = blendAlpha
    float4 breachSphere;     // xyz = center, w = radius (<=0 disabled)
    uint4  dims;             // x = W, y = H, z = tilesX, w = tilesY
    uint4  counts;           // x = nEvalSurfels, y = nBitSurfels, z = nPackets, w = maxTileRefs
    uint4  passCfg;          // x = frameIdx/passIdx, y = totalPasses/bounceOn, z = useShadowMap, w = flags
};

struct TriData {
    float3 nor;
    uint   flags;      // bit0=ds, bit1=alphaMask
    float2 uv0;
    float2 uv1;
    float2 uv2;
    int    texLayer;
    uint   tintPacked; // RGB9E5
};

struct EvalSurfel {
    float4 p_r;
    float4 n_ds;
    float4 alb_p;
};

struct Packet {
    float4 p_st1;
    float4 n_st2;
    float4 t1_ds;
    float4 col_tex;
    float4 uvU;
    float4 uvV;
    float4 uvLim;
    float4 clipA;
    float4 clipB;
};

#ifdef BENCH1
// Benchmark 1 SRV table (t0..t16)
RaytracingAccelerationStructure gTlas : register(t0);
StructuredBuffer<TriData>       gTris : register(t1);
Texture2DArray<float4>          gAtlas : register(t2);
StructuredBuffer<EvalSurfel>    gEvalSurfels : register(t3);
StructuredBuffer<uint>          gBitFineLiveU32 : register(t4);    // 24,576 u32 (96 KB)
StructuredBuffer<uint>          gBitFineStaticU32 : register(t5);  // 24,576 u32 (96 KB)
StructuredBuffer<uint64_t>      gBitFineLive64 : register(t6);     // 12,288 u64 (96 KB)
StructuredBuffer<uint64_t>      gBitFineStatic64 : register(t7);   // 12,288 u64 (96 KB)
StructuredBuffer<uint>          gBitCoarse32 : register(t8);       // 384 u32 (1.5 KB)
StructuredBuffer<uint>          gBitBrickBase : register(t9);      // 12,288 u32 (48 KB)
StructuredBuffer<uint>          gOccCellRange : register(t10);
StructuredBuffer<uint2>         gBitSurfGeom : register(t11);      // 8 B/surfel
StructuredBuffer<uint>          gBitSurfCell : register(t12);      // 4 B/surfel
StructuredBuffer<uint>          gBitSurfRadSRV : register(t13);    // 4 B/surfel RGB9E5
StructuredBuffer<uint2>         gProbeGridSRV : register(t14);     // 48x24x36 x 6 half4
Texture2D<float>                gShadowMap : register(t15);        // 2048x2048 depth
StructuredBuffer<uint>          gGiAuxSRV : register(t16);         // packed cellRanges+cellIdx

// Benchmark 1 UAV table (u0..u7)
RWStructuredBuffer<float4>      gGiIrradOut : register(u0);
RWStructuredBuffer<float4>      gPtAccum : register(u1);
RWStructuredBuffer<uint>        gBitSurfRadUAV : register(u2);
RWStructuredBuffer<uint2>       gProbeGridUAV : register(u3);
RWStructuredBuffer<uint>        gBitFineLiveU32UAV : register(u4);
RWStructuredBuffer<uint64_t>    gBitFineLive64UAV : register(u5);
RWStructuredBuffer<uint>        gBitCoarse32UAV : register(u6);
RWStructuredBuffer<float4>      gDirectSunOut : register(u7);
#endif

#ifdef BENCH2
// Benchmark 2 SRV table (t0..t16)
StructuredBuffer<Packet>        gPackets : register(t0);
StructuredBuffer<uint>          gTileOffsetsSRV : register(t1);
Texture2DArray<float4>          gAtlas : register(t2);
StructuredBuffer<uint>          gTilePktsSRV : register(t3);
StructuredBuffer<uint64_t>      gVisBufSRV : register(t4);
StructuredBuffer<uint>          gLargePktIdsSRV : register(t5);
StructuredBuffer<uint4>         gProjBoundsSRV : register(t6);
StructuredBuffer<uint>          gVisCountSRV : register(t7);
StructuredBuffer<uint2>         gProbeGridSRV : register(t14);
Texture2D<float>                gShadowMap : register(t15);

// Benchmark 2 UAV table (u0..u11)
RWStructuredBuffer<uint64_t>    gVisBufUAV : register(u0);
RWTexture2D<float4>             gOutColorUAV : register(u1);
RWTexture2D<float>              gOutDepthUAV : register(u2);
RWStructuredBuffer<uint>        gTileCountsUAV : register(u3);
RWStructuredBuffer<uint>        gTileOffsetsUAV : register(u4);
RWStructuredBuffer<uint>        gTileCursorsUAV : register(u5);
RWStructuredBuffer<uint>        gTilePktsUAV : register(u6);
RWStructuredBuffer<uint>        gBlockSumsUAV : register(u7);
RWStructuredBuffer<uint4>       gProjBoundsUAV : register(u8);
RWStructuredBuffer<uint>        gVisCountUAV : register(u9);
RWStructuredBuffer<uint>        gLargePktIdsUAV : register(u10);
RWStructuredBuffer<uint>        gStatsUAV : register(u11);
#endif

SamplerState           gLinearSmp : register(s0);
SamplerComparisonState gShadowSmp : register(s1);

// ============================================================ Common Helpers
float3 acesTonemap(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 evalSky(float3 d) {
    float y = clamp(d.y, -0.2f, 1.0f);
    return lerp(float3(0.56f, 0.68f, 0.86f), float3(0.18f, 0.42f, 0.85f), pow(max(y, 0.0f), 0.55f));
}

float hashU32(uint n) {
    uint x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return float(x) * (1.0f / 4294967296.0f);
}

float3 sampleHemi(float3 n, float u1, float phi) {
    float3 upRef = (abs(n.x) > 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 ex = normalize(cross(n, upRef));
    float3 ey = cross(n, ex);
    float sinT = sqrt(saturate(u1));
    float cosT = sqrt(max(1.0f - u1, 0.0f));
    return normalize((ex * cos(phi) + ey * sin(phi)) * sinT + n * cosT);
}

bool isPointBreached(float3 p) {
    if (breachSphere.w <= 0.0f) return false;
    float3 d = p - breachSphere.xyz;
    return dot(d, d) < breachSphere.w * breachSphere.w;
}

uint packRGB9E5(float3 rgb) {
    float3 c = clamp(rgb, 0.0f, 65408.0f);
    float maxC = max(c.r, max(c.g, c.b));
    if (maxC <= 0.0f) return 0u;
    int expShared = clamp(int(floor(log2(maxC))) + 16, 0, 31);
    float denom = exp2(float(expShared - 24));
    int maxM = int(floor(maxC / denom + 0.5f));
    if (maxM == 512) {
        expShared = min(31, expShared + 1);
        denom *= 2.0f;
    }
    uint rm = clamp(uint(floor(c.r / denom + 0.5f)), 0u, 511u);
    uint gm = clamp(uint(floor(c.g / denom + 0.5f)), 0u, 511u);
    uint bm = clamp(uint(floor(c.b / denom + 0.5f)), 0u, 511u);
    return (uint(expShared) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

float3 unpackRGB9E5(uint u) {
    float rm = float(u & 0x1ffu);
    float gm = float((u >> 9u) & 0x1ffu);
    float bm = float((u >> 18u) & 0x1ffu);
    int expShared = int((u >> 27u) & 0x1fu);
    float sc = exp2(float(expShared - 24));
    return float3(rm, gm, bm) * sc;
}

float3 unpackOct8(uint qx, uint qy) {
    float ox = float(qx) * (2.0f / 255.0f) - 1.0f;
    float oy = float(qy) * (2.0f / 255.0f) - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    if (oz < 0.0f) {
        float t = -oz;
        ox += (ox >= 0.0f) ? -t : t;
        oy += (oy >= 0.0f) ? -t : t;
    }
    return normalize(float3(ox, oy, oz));
}

struct UnpackedBitSurf {
    float3 localFrac;
    float3 nor;
    float3 alb;
    float  rad;
    float  ds;
};

UnpackedBitSurf unpackBitSurf(uint2 g) {
    uint w0 = g.x;
    float lx4 = float(w0 & 15u);
    float ly4 = float((w0 >> 4u) & 15u);
    float lz4 = float((w0 >> 8u) & 15u);
    uint qx = (w0 >> 12u) & 255u;
    uint qy = (w0 >> 20u) & 255u;
    float ds = (((w0 >> 28u) & 1u) != 0u) ? 1.0f : 0.0f;
    uint radIdx = (w0 >> 29u) & 7u;
    UnpackedBitSurf r;
    r.localFrac = (float3(lx4, ly4, lz4) + 0.5f) * 0.0625f;
    r.nor = unpackOct8(qx, qy);
    r.alb = unpackRGB9E5(g.y);
    r.rad = 0.06f + float(radIdx) * 0.02f;
    r.ds = ds;
    return r;
}

uint2 packHalf4(float4 v) {
    float4 c = clamp(v, 0.0f, 60000.0f);
    uint x = f32tof16(c.x) | (f32tof16(c.y) << 16u);
    uint y = f32tof16(c.z) | (f32tof16(c.w) << 16u);
    return uint2(x, y);
}

float4 unpackHalf4(uint2 p) {
    return float4(
        f16tof32(p.x & 0xffffu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xffffu),
        f16tof32(p.y >> 16u)
    );
}

float3 sampleProbeGrid(float3 p, float3 n) {
    const int3 pDim = int3(48, 24, 36);
    float3 gMin = gridMin_giStr.xyz;
    float3 pInv = probeInv_discMul.xyz;
    float3 cellSz = 1.0f / pInv;
    float cellLenN = length(n * cellSz);
    float3 pOff = p + n * (0.28f * cellLenN);
    float3 uvw = clamp((pOff - gMin) * pInv - 0.5f, 0.0f, float3(pDim - int3(1, 1, 1)) - 1e-4f);
    int3 c0 = int3(floor(uvw));
    int3 c1 = min(c0 + int3(1, 1, 1), pDim - int3(1, 1, 1));
    float3 f = uvw - float3(c0);
    float3 n2 = n * n;
    uint fx = (n.x >= 0.0f) ? 0u : 1u;
    uint fy = (n.y >= 0.0f) ? 2u : 3u;
    uint fz = (n.z >= 0.0f) ? 4u : 5u;

    float3 acc = 0.0f;
    float wSum = 0.0f;
    float3 accFb = 0.0f;
    float wFb = 0.0f;

    [unroll]
    for (int dz = 0; dz < 2; dz++) {
        float wz = (dz == 1) ? f.z : (1.0f - f.z);
        int cz = (dz == 1) ? c1.z : c0.z;
        [unroll]
        for (int dy = 0; dy < 2; dy++) {
            float wy = wz * ((dy == 1) ? f.y : (1.0f - f.y));
            int cy = (dy == 1) ? c1.y : c0.y;
            int row = (cz * pDim.y + cy) * pDim.x;
            [unroll]
            for (int dx = 0; dx < 2; dx++) {
                float wTri = wy * ((dx == 1) ? f.x : (1.0f - f.x));
                int cx = (dx == 1) ? c1.x : c0.x;
                uint base = uint(row + cx) * 6u;
                float4 px = unpackHalf4(gProbeGridSRV[base + fx]);
                float4 py = unpackHalf4(gProbeGridSRV[base + fy]);
                float4 pz = unpackHalf4(gProbeGridSRV[base + fz]);
                float valid = max(max(px.w, py.w), pz.w);
                if (valid > 0.5f) {
                    float3 prPos = gMin + (float3(cx, cy, cz) + 0.5f) * cellSz;
                    float3 toPr = prPos - p;
                    float3 dirPr = toPr / max(length(toPr), 1e-4f);
                    float wDir = max(0.05f, dot(dirPr, n) * 0.5f + 0.5f);
                    float wSide = wDir * wDir;
                    float3 col = px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z;
                    float w = wTri * wSide;
                    acc += w * col;
                    wSum += w;
                    accFb += wTri * col;
                    wFb += wTri;
                }
            }
        }
    }
    if (wSum > 1e-5f) return acc / wSum;
    return accFb / max(wFb, 1e-5f);
}

float sampleSunShadow1Tap(float3 p, float3 n) {
    float3 rel = (p + n * 0.04f) - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_skyB.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    if (abs(sx) > 0.99f || abs(sy) > 0.99f || sz <= 0.0f || sz >= 1.0f) return 1.0f;
    float2 uv = float2(sx * 0.5f + 0.5f, 0.5f - sy * 0.5f);
    return gShadowMap.SampleCmpLevelZero(gShadowSmp, uv, saturate(sz - sunCol_bias.w));
}

float sampleSunShadow9Tap(float3 p, float3 n, float2 px) {
    float3 rel = (p + n * 0.05f) - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_skyB.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    if (abs(sx) > 0.99f || abs(sy) > 0.99f || sz <= 0.0f || sz >= 1.0f) return 1.0f;
    float2 uv = float2(sx * 0.5f + 0.5f, 0.5f - sy * 0.5f);
    float invRes = 1.0f / max(shUp_shRes.w, 512.0f);
    float zRef = saturate(sz - sunCol_bias.w);
    float ang = 6.2831853f * frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
    float cs = cos(ang), sn = sin(ang);
    float rad = 2.0f * invRes;
    static const float2 offs[8] = {
        float2(-0.707f, -0.707f), float2(0.707f, -0.707f), float2(-0.707f, 0.707f), float2(0.707f, 0.707f),
        float2(-0.35f, 0.0f), float2(0.35f, 0.0f), float2(0.0f, -0.35f), float2(0.0f, 0.35f)
    };
    float sum = gShadowMap.SampleCmpLevelZero(gShadowSmp, uv, zRef);
    [unroll]
    for (int i = 0; i < 8; i++) {
        float2 o = offs[i];
        float2 rot = float2(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * rad;
        sum += gShadowMap.SampleCmpLevelZero(gShadowSmp, uv + rot, zRef);
    }
    return sum * (1.0f / 9.0f);
}

// ============================================================ BENCHMARK 1: DXR 1.1 & BIT-SURFEL GI
#ifdef BENCH1

bool evalTriAlphaPass(uint triIdx, float2 bary) {
    TriData tr = gTris[triIdx];
    if ((tr.flags & 2u) == 0u || tr.texLayer < 0) return true;
    float w = 1.0f - bary.x - bary.y;
    float2 uv = tr.uv0 * w + tr.uv1 * bary.x + tr.uv2 * bary.y;
    float a = gAtlas.SampleLevel(gLinearSmp, float3(uv, float(tr.texLayer)), 0.0f).a;
    return a >= 0.42f;
}

float3 evalTriAlbedo(uint triIdx, float2 bary) {
    TriData tr = gTris[triIdx];
    float3 tint = unpackRGB9E5(tr.tintPacked);
    if (tr.texLayer < 0) return float3(0.72f, 0.72f, 0.72f) * tint;
    float w = 1.0f - bary.x - bary.y;
    float2 uv = tr.uv0 * w + tr.uv1 * bary.x + tr.uv2 * bary.y;
    float4 tx = gAtlas.SampleLevel(gLinearSmp, float3(uv, float(tr.texLayer)), 0.0f);
    return pow(max(tx.rgb, 0.0f), 2.2f) * tint;
}

bool traceDxrShadow(float3 ro, float3 rd, float tMax) {
    // Geometry 0 = opaque triangles (hardware OPAQUE flag, zero any-hit), Geometry 1 = alpha-masked foliage/chains (inline alpha-test!)
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    RayDesc r;
    r.Origin = ro;
    r.Direction = rd;
    r.TMin = 0.015f;
    r.TMax = tMax;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint triIdx = ((q.CandidateGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CandidatePrimitiveIndex();
            if (evalTriAlphaPass(triIdx, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Direct sun irradiance on all 7,340 eval surfels via DXR RayQuery
[numthreads(64, 1, 1)]
void csDirectSun(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= counts.x) return;
    EvalSurfel s = gEvalSurfels[i];
    if (isPointBreached(s.p_r.xyz)) {
        gDirectSunOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }
    float ndl = max(dot(s.n_ds.xyz, sunDir_int.xyz), 0.0f);
    float vis = 0.0f;
    if (ndl > 0.0f) {
        bool occ = traceDxrShadow(s.p_r.xyz + s.n_ds.xyz * 0.04f, sunDir_int.xyz, 45.0f);
        vis = occ ? 0.0f : 1.0f;
    }
    float3 irr = sunCol_bias.rgb * (sunDir_int.w * ndl * vis);
    gDirectSunOut[i] = float4(irr, vis);
}

// 512-spp 4-bounce DXR Hardware-RT Path-Traced Ground Truth (16 passes x 32 rays/surfel)
[numthreads(32, 1, 1)]
void csPtGt512(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    uint passIdx = passCfg.x;
    uint totalPasses = max(passCfg.y, 1u);
    if (i >= counts.x) return;

    EvalSurfel s = gEvalSurfels[i];
    bool breached = isPointBreached(s.p_r.xyz);
    float3 pathIrrad = 0.0f;

    if (!breached) {
        uint gx = r & 7u;
        uint gy = r >> 3u;
        uint seed = i * 1973u + passIdx * 104729u + r * 26699u + 911u;
        float u1 = clamp((float(gy) + hashU32(seed)) * 0.25f, 0.001f, 0.999f);
        float phi = 6.2831853f * ((float(gx) + hashU32(seed ^ 0x9e3779b9u)) * 0.125f);
        float3 ro = s.p_r.xyz + s.n_ds.xyz * 0.04f;
        float3 rd = sampleHemi(s.n_ds.xyz, u1, phi);
        float3 throughput = 1.0f;

        [loop]
        for (uint bounce = 0u; bounce < 4u; bounce++) {
            RayQuery<RAY_FLAG_NONE> q;
            RayDesc ray;
            ray.Origin = ro;
            ray.Direction = rd;
            ray.TMin = 0.015f;
            ray.TMax = 45.0f;
            q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
            while (q.Proceed()) {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                    uint cTri = ((q.CandidateGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CandidatePrimitiveIndex();
                    if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }

            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
                pathIrrad += throughput * evalSky(rd) * shFwd_skyB.w;
                break;
            }
            uint triIdx = ((q.CommittedGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CommittedPrimitiveIndex();
            float2 bary = q.CommittedTriangleBarycentrics();
            float tHit = q.CommittedRayT();
            TriData tr = gTris[triIdx];
            float3 hn = tr.nor;
            bool isDs = (tr.flags & 1u) != 0u;
            if (dot(hn, rd) > 0.0f) {
                if (!isDs) break;
                hn = -hn;
            }
            float3 hp = ro + rd * tHit;
            float3 alb = evalTriAlbedo(triIdx, bary);

            // Direct sun via DXR shadow ray
            float ndl = max(dot(hn, sunDir_int.xyz), 0.0f);
            if (ndl > 0.0f) {
                if (!traceDxrShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f)) {
                    pathIrrad += throughput * alb * sunCol_bias.rgb * (sunDir_int.w * ndl);
                }
            }

            throughput *= min(alb, 0.94f);
            if (max(throughput.r, max(throughput.g, throughput.b)) < 0.01f) break;

            uint bSeed = seed + (bounce + 1u) * 7919u;
            float bu1 = clamp(hashU32(bSeed), 0.001f, 0.999f);
            float bphi = 6.2831853f * hashU32(bSeed ^ 0x517cc1b7u);
            ro = hp + hn * 0.04f;
            rd = sampleHemi(hn, bu1, bphi);
        }
    }

    float3 sumIrrad = WaveActiveSum(pathIrrad);
    if (r == 0u) {
        if (breached) {
            gPtAccum[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 passAvg = sumIrrad * (1.0f / 32.0f);
            float3 prev = (passIdx == 0u) ? 0.0f : gPtAccum[i].rgb;
            gPtAccum[i] = float4(prev + passAvg / float(totalPasses), float(passIdx + 1u));
        }
    }
}

// 48x24x36 directional probe bake from 7,340 eval surfels
[numthreads(64, 1, 1)]
void csProbeBake(uint3 id : SV_DispatchThreadID) {
    const int3 pDim = int3(48, 24, 36);
    const int3 gDim = int3(32, 16, 24);
    const uint G_CELLS = 32u * 16u * 24u; // 12,288
    uint pid = id.x;
    if (pid >= 48u * 24u * 36u) return;

    int pz = int(pid) / (pDim.x * pDim.y);
    int rem = int(pid) - pz * pDim.x * pDim.y;
    int py = rem / pDim.x;
    int px = rem - py * pDim.x;

    float3 cCtr = gridMin_giStr.xyz + (float3(px, py, pz) + 0.5f) / probeInv_discMul.xyz;
    int3 sc = clamp(int3(floor((cCtr - gridMin_giStr.xyz) * gridInv_expo.xyz)), int3(0, 0, 0), gDim - int3(1, 1, 1));
    int3 lo = max(sc - int3(1, 1, 1), int3(0, 0, 0));
    int3 hi = min(sc + int3(1, 1, 1), gDim - int3(1, 1, 1));

    float3 fSum[6];
    float  fW[6];
    [unroll] for (uint f = 0u; f < 6u; f++) { fSum[f] = 0.0f; fW[f] = 0.0f; }
    float3 allSum = 0.0f;
    float allW = 0.0f;

    // gGiAuxSRV layout: [0 .. G_CELLS*2 - 1] = cellRanges (start, cnt), [G_CELLS*2 ..] = cellIdx
    uint idxBase = G_CELLS * 2u;

    for (int z = lo.z; z <= hi.z; z++) {
        for (int y = lo.y; y <= hi.y; y++) {
            int row = (z * gDim.y + y) * gDim.x;
            for (int x = lo.x; x <= hi.x; x++) {
                uint cSlot = uint(row + x) * 2u;
                uint start = gGiAuxSRV[cSlot];
                uint cnt = gGiAuxSRV[cSlot + 1u];
                if (cnt == 0u) continue;
                uint end = start + cnt;
                for (uint q = start; q < end; q++) {
                    uint j = gGiAuxSRV[idxBase + q];
                    float4 irrV = gGiIrradOut[j];
                    if (irrV.w < 0.0f) continue;
                    EvalSurfel s = gEvalSurfels[j];
                    float3 v = cCtr - s.p_r.xyz;
                    float d2 = dot(v, v);
                    if (d2 > 2.25f) continue;
                    float3 sn = s.n_ds.xyz;
                    float sideDot = dot(v, sn);
                    float wSide = smoothstep(-0.32f, 0.12f, sideDot);
                    if (s.n_ds.w > 0.5f) wSide = max(wSide, 0.45f);
                    float wd = exp(-d2 * 2.15f) * (0.04f + 0.96f * wSide);
                    float3 irr = irrV.rgb;
                    allSum += wd * irr;
                    allW += wd;
                    float w0 = max(sn.x, 0.0f); if (w0 > 0.01f) { float ww = wd * w0 * w0; fSum[0] += ww * irr; fW[0] += ww; }
                    float w1 = max(-sn.x, 0.0f); if (w1 > 0.01f) { float ww = wd * w1 * w1; fSum[1] += ww * irr; fW[1] += ww; }
                    float w2 = max(sn.y, 0.0f); if (w2 > 0.01f) { float ww = wd * w2 * w2; fSum[2] += ww * irr; fW[2] += ww; }
                    float w3 = max(-sn.y, 0.0f); if (w3 > 0.01f) { float ww = wd * w3 * w3; fSum[3] += ww * irr; fW[3] += ww; }
                    float w4 = max(sn.z, 0.0f); if (w4 > 0.01f) { float ww = wd * w4 * w4; fSum[4] += ww * irr; fW[4] += ww; }
                    float w5 = max(-sn.z, 0.0f); if (w5 > 0.01f) { float ww = wd * w5 * w5; fSum[5] += ww * irr; fW[5] += ww; }
                }
            }
        }
    }

    float3 fb = (allW > 1e-5f) ? (allSum / allW) : 0.0f;
    float valid = (allW > 1e-5f) ? 1.0f : 0.0f;
    uint outBase = pid * 6u;
    [unroll]
    for (uint fo = 0u; fo < 6u; fo++) {
        float3 col = (fW[fo] > 1e-5f) ? (fSum[fo] / fW[fo]) : fb;
        gProbeGridUAV[outBase + fo] = packHalf4(float4(col, valid));
    }
}

// Relight all bit-grid surfels (ZERO RT cores! Uses 2048^2 sun shadow map + 48x24x36 probe grid)
[numthreads(64, 1, 1)]
void csBitRelight(uint3 id : SV_DispatchThreadID) {
    uint q = id.x;
    if (q >= counts.y) return;

    uint coord = gBitSurfCell[q];
    uint fx = coord & 127u;
    uint fy = (coord >> 7u) & 63u;
    uint fz = (coord >> 13u) & 127u;
    uint bit = (coord >> 20u) & 63u;
    uint bId = ((fz >> 2u) * 16u + (fy >> 2u)) * 32u + (fx >> 2u);

    uint64_t lMask = gBitFineLive64[bId];
    if (((lMask >> bit) & 1ull) == 0ull) {
        gBitSurfRadUAV[q] = 0u;
        return;
    }

    float3 cellSz = 1.0f / fineInv_alpha.xyz;
    UnpackedBitSurf us = unpackBitSurf(gBitSurfGeom[q]);
    float3 p = gridMin_giStr.xyz + (float3(fx, fy, fz) + us.localFrac) * cellSz;
    if (isPointBreached(p)) {
        gBitSurfRadUAV[q] = 0u;
        return;
    }

    float3 n = us.nor;
    float3 alb = us.alb;
    float ndlSun = max(dot(n, sunDir_int.xyz), 0.0f);
    float3 dirIrr = 0.0f;
    if (ndlSun > 0.0f) {
        float vis = (passCfg.z != 0u) ? sampleSunShadow1Tap(p, n) : 1.0f;
        dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndlSun * vis);
    }
    float3 indIrr = 0.0f;
    if (passCfg.y != 0u) {
        indIrr = sampleProbeGrid(p, n);
    }
    float3 rad = alb * dirIrr + min(alb, 0.94f) * indIrr;
    gBitSurfRadUAV[q] = packRGB9E5(rad);
}

// SM 6.6 Dynamic Topology Bit-Flip Update (updates 96 KB 64-bit fine live mask + 1.5 KB coarse mask via WaveActiveBitOr)
[numthreads(32, 1, 1)]
void csBitUpdateDyn(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint bId = wid.x * 32u + lid.x;
    uint occBit = 0u;

    if (bId < 12288u) {
        uint cz = bId / 512u;
        uint rem = bId - cz * 512u;
        uint cy = rem / 32u;
        uint cx = rem - cy * 32u;

        float3 gMin = gridMin_giStr.xyz;
        float3 cellSz = 1.0f / fineInv_alpha.xyz;
        float3 brickSz = cellSz * 4.0f;
        float3 bMin = gMin + float3(cx, cy, cz) * brickSz;
        float3 bMax = bMin + brickSz;
        float3 bCenter = (bMin + bMax) * 0.5f;
        float bHalfDiag = length(brickSz * 0.5f);
        float vHalfDiag = length(cellSz * 0.5f);

        uint64_t liveMask = gBitFineStatic64[bId];

        if (breachSphere.w > 0.0f && liveMask != 0ull) {
            float3 cl = clamp(breachSphere.xyz, bMin, bMax);
            float3 dBox = breachSphere.xyz - cl;
            if (dot(dBox, dBox) <= breachSphere.w * breachSphere.w) {
                float distB = length(bCenter - breachSphere.xyz);
                if (distB + bHalfDiag < breachSphere.w) {
                    liveMask = 0ull;
                } else {
                    float rInner = max(breachSphere.w - vHalfDiag, 0.0f);
                    float rInner2 = rInner * rInner;
                    uint64_t remBits = liveMask;
                    while (remBits != 0ull) {
                        uint lo32 = uint(remBits);
                        uint bit = (lo32 != 0u) ? firstbitlow(lo32) : (32u + firstbitlow(uint(remBits >> 32)));
                        remBits &= (remBits - 1ull);
                        uint lx = bit & 3u;
                        uint ly = (bit >> 2u) & 3u;
                        uint lz = (bit >> 4u) & 3u;
                        float3 vc = bMin + (float3(lx, ly, lz) + 0.5f) * cellSz;
                        float3 dv = vc - breachSphere.xyz;
                        if (dot(dv, dv) < rInner2) {
                            liveMask &= ~(1ull << bit);
                        }
                    }
                }
            }
        }

        gBitFineLive64UAV[bId] = liveMask;
        gBitFineLiveU32UAV[bId * 2u] = uint(liveMask);
        gBitFineLiveU32UAV[bId * 2u + 1u] = uint(liveMask >> 32);
        if (liveMask != 0ull) occBit = 1u << lid.x;
    }

    uint coarseWord = WaveActiveBitOr(occBit);
    if (lid.x == 0u && wid.x < 384u) {
        gBitCoarse32UAV[wid.x] = coarseWord;
    }
}

// Identical stratified hemisphere ray direction generator shared across ALL Benchmark 1 methods!
float3 genGiRayDir(uint surfelIdx, uint rayIdx, uint raysPerSurfel, uint frameIdx, float3 normal) {
    uint gx, gy;
    float invGx, invGy;
    if (raysPerSurfel == 8u) {
        gx = rayIdx & 3u; gy = rayIdx >> 2u; // 4x2
        invGx = 0.25f; invGy = 0.5f;
    } else {
        gx = rayIdx & 7u; gy = rayIdx >> 3u; // 8x4
        invGx = 0.125f; invGy = 0.25f;
    }
    float h0 = hashU32(surfelIdx * 1973u + rayIdx * 26699u + 17u);
    float h1 = hashU32(surfelIdx * 7919u + rayIdx * 104729u + 31u);
    float j0 = frac(h0 + float(frameIdx) * 0.754877666f);
    float j1 = frac(h1 + float(frameIdx) * 0.569840291f);
    float u1 = clamp((float(gy) + j0) * invGy, 0.001f, 0.999f);
    float phi = 6.2831853f * frac((float(gx) + j1) * invGx + float(frameIdx) * 0.61803399f);
    return sampleHemi(normal, u1, phi);
}

// ---- Method 1A: DXR 1.1 Hardware RT Cores (RayQuery<RAY_FLAG_NONE>), 8 & 32 rays/surfel
float3 traceDxrGiRay(float3 kp, float3 kn, float3 rd) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = kp + kn * 0.04f;
    ray.Direction = rd;
    ray.TMin = 0.015f;
    ray.TMax = 45.0f;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint cTri = ((q.CandidateGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CandidatePrimitiveIndex();
            if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return evalSky(rd) * shFwd_skyB.w;
    }
    uint triIdx = ((q.CommittedGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CommittedPrimitiveIndex();
    float2 bary = q.CommittedTriangleBarycentrics();
    float tHit = q.CommittedRayT();
    TriData tr = gTris[triIdx];
    float3 hn = tr.nor;
    bool isDs = (tr.flags & 1u) != 0u;
    if (dot(hn, rd) > 0.0f) {
        if (!isDs) return 0.0f;
        hn = -hn;
    }
    float3 hp = ray.Origin + rd * tHit;
    float3 alb = evalTriAlbedo(triIdx, bary);

    float ndl = max(dot(hn, sunDir_int.xyz), 0.0f);
    float3 dirIrr = 0.0f;
    if (ndl > 0.0f) {
        bool occ = traceDxrShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f);
        if (!occ) dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl);
    }
    float3 prevInd = (passCfg.y != 0u) ? sampleProbeGrid(hp, hn) : 0.0f;
    return alb * dirIrr + min(alb, 0.94f) * prevInd;
}

float3 waveReduce8(float3 v, uint lane) {
    v += WaveReadLaneAt(v, lane ^ 1u);
    v += WaveReadLaneAt(v, lane ^ 2u);
    v += WaveReadLaneAt(v, lane ^ 4u);
    return v;
}

[numthreads(32, 1, 1)]
void csDxrGi8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
        }
    }
    float3 sum8 = waveReduce8(contrib, lid.x);
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum8 * (1.0f / 8.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

[numthreads(32, 1, 1)]
void csDxrGi32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
        }
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum32 * (1.0f / 32.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

// Exact sphere-breach DXR verification shader (non-opaque BLAS, used ONLY for the dynamic 3m breach lift test)
bool traceDxrShadowBreached(float3 ro, float3 rd, float tMax) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc r;
    r.Origin = ro;
    r.Direction = rd;
    r.TMin = 0.015f;
    r.TMax = tMax;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            float3 hp = ro + rd * q.CandidateTriangleRayT();
            uint cTri = ((q.CandidateGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CandidatePrimitiveIndex();
            if (!isPointBreached(hp) && evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float3 traceDxrGiRayBreached(float3 kp, float3 kn, float3 rd) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = kp + kn * 0.04f;
    ray.Direction = rd;
    ray.TMin = 0.015f;
    ray.TMax = 45.0f;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            float3 hp = ray.Origin + rd * q.CandidateTriangleRayT();
            uint cTri = ((q.CandidateGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CandidatePrimitiveIndex();
            if (!isPointBreached(hp) && evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return evalSky(rd) * shFwd_skyB.w;
    }
    uint triIdx = ((q.CommittedGeometryIndex() == 0u) ? 0u : passCfg.w) + q.CommittedPrimitiveIndex();
    float2 bary = q.CommittedTriangleBarycentrics();
    float tHit = q.CommittedRayT();
    TriData tr = gTris[triIdx];
    float3 hn = tr.nor;
    bool isDs = (tr.flags & 1u) != 0u;
    if (dot(hn, rd) > 0.0f) {
        if (!isDs) return 0.0f;
        hn = -hn;
    }
    float3 hp = ray.Origin + rd * tHit;
    float3 alb = evalTriAlbedo(triIdx, bary);

    float ndl = max(dot(hn, sunDir_int.xyz), 0.0f);
    float3 dirIrr = 0.0f;
    if (ndl > 0.0f) {
        if (!traceDxrShadowBreached(hp + hn * 0.04f, sunDir_int.xyz, 45.0f)) {
            dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl);
        }
    }
    float3 prevInd = (passCfg.y != 0u) ? sampleProbeGrid(hp, hn) : 0.0f;
    return alb * dirIrr + min(alb, 0.94f) * prevInd;
}

[numthreads(32, 1, 1)]
void csDxrGi32Breached(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrGiRayBreached(s.p_r.xyz, s.n_ds.xyz, dir);
        }
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum32 * (1.0f / 32.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

// ---- Method 1B: Bit-Surfel GI Dual-u32 DDA (WebGPU-equivalent dual-u32 masks + groupshared reduction)
uint bitRankDualU32(uint mLo, uint mHi, uint bit) {
    if (bit < 32u) {
        uint mask = (1u << bit) - 1u;
        return countbits(mLo & mask);
    }
    uint mask = (1u << (bit - 32u)) - 1u;
    return countbits(mLo) + countbits(mHi & mask);
}

float3 traceBitSurfelU32(float3 kp, float3 kn, float3 rd, float tMax) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 fDim = int3(128, 64, 96);
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(fDim) * cellSz;

    float3 ro = kp + kn * 0.04f;
    float3 safeRd = float3(
        abs(rd.x) < 1e-6f ? (rd.x >= 0.0f ? 1e-6f : -1e-6f) : rd.x,
        abs(rd.y) < 1e-6f ? (rd.y >= 0.0f ? 1e-6f : -1e-6f) : rd.y,
        abs(rd.z) < 1e-6f ? (rd.z >= 0.0f ? 1e-6f : -1e-6f) : rd.z
    );
    float3 invD = 1.0f / safeRd;

    float3 t0v = (gMin - ro) * invD;
    float3 t1v = (gMax - ro) * invD;
    float3 tlo = min(t0v, t1v);
    float3 thi = max(t0v, t1v);
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0f));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return evalSky(rd) * shFwd_skyB.w;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);

    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);
    float3 fTDelta = abs(cellSz * invD);

    float tCur = tEnter;
    float bestT = tExit;
    float3 bestRad = 0.0f;
    bool hasHit = false;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);

        uint cWord = gBitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            uint lLo = gBitFineLiveU32[bId * 2u];
            uint lHi = gBitFineLiveU32[bId * 2u + 1u];
            if ((lLo | lHi) != 0u) {
                uint sLo = (breachSphere.w > 0.0f) ? gBitFineStaticU32[bId * 2u] : lLo;
                uint sHi = (breachSphere.w > 0.0f) ? gBitFineStaticU32[bId * 2u + 1u] : lHi;
                uint bBase = gBitBrickBase[bId];
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 fBase = cCell * 4;
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                float tInnerExit = min(tCellExit, bestT);

                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    uint mWord = (bit < 32u) ? lLo : lHi;
                    if (((mWord >> (bit & 31u)) & 1u) != 0u) {
                        int3 fCell = fBase + lCell;
                        float3 voxelMin = gMin + float3(fCell) * cellSz;
                        float3 cellMin = voxelMin - 0.012f;
                        float3 cellMax = voxelMin + cellSz + 0.012f;
                        uint occIdx = bBase + bitRankDualU32(sLo, sHi, bit);
                        uint packed = gOccCellRange[occIdx];
                        uint start = packed >> 4u;
                        uint cnt = packed & 15u;
                        uint end = start + cnt;
                        for (uint q = start; q < end; q++) {
                            UnpackedBitSurf us = unpackBitSurf(gBitSurfGeom[q]);
                            float3 sn = us.nor;
                            float dn = dot(rd, sn);
                            if (abs(dn) < 1e-4f) continue;
                            if (dn > 0.0f && us.ds > 0.5f) continue;
                            float3 sp = voxelMin + us.localFrac * cellSz;
                            float t = dot(sp - ro, sn) / dn;
                            if (t <= 0.015f || t >= bestT) continue;
                            if (dn > 0.0f && dot(sp - kp, kn) < 0.075f && dot(sn, kn) > 0.45f) continue;
                            float3 hp = ro + rd * t;
                            if (any(hp < cellMin) || any(hp > cellMax)) continue;
                            float3 dv = hp - sp;
                            if (dot(dv, dv) <= us.rad * us.rad) {
                                if (isPointBreached(hp)) continue;
                                bestT = t;
                                hasHit = true;
                                bestRad = (dn > 0.0f) ? 0.0f : unpackRGB9E5(gBitSurfRadSRV[q]);
                            }
                        }
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005f) break;
                    if (tFNext >= tInnerExit) break;
                    if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
                        lCell.x += stepSign.x; fTNext.x += fTDelta.x;
                    } else if (fTNext.y <= fTNext.z) {
                        lCell.y += stepSign.y; fTNext.y += fTDelta.y;
                    } else {
                        lCell.z += stepSign.z; fTNext.z += fTDelta.z;
                    }
                    if (any(lCell < int3(0, 0, 0)) || any(lCell > int3(3, 3, 3))) break;
                }
            }
            if (hasHit && bestT <= tCellExit + 0.001f) break;
        }
        if (tCellExit >= bestT) break;
        tCur = tCellExit;
        if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
            cCell.x += stepSign.x; cTNext.x += cTDelta.x;
        } else if (cTNext.y <= cTNext.z) {
            cCell.y += stepSign.y; cTNext.y += cTDelta.y;
        } else {
            cCell.z += stepSign.z; cTNext.z += cTDelta.z;
        }
        if (any(cCell < int3(0, 0, 0)) || any(cCell >= cDim)) break;
    }
    return hasHit ? bestRad : (evalSky(rd) * shFwd_skyB.w);
}

groupshared float3 shSumBitU32[32];

[numthreads(32, 1, 1)]
void csBitGiU32_8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU32(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f);
        }
    }
    shSumBitU32[lid.x] = contrib;
    GroupMemoryBarrierWithGroupSync();
    if (r < 4u) shSumBitU32[lid.x] += shSumBitU32[lid.x + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (r < 2u) shSumBitU32[lid.x] += shSumBitU32[lid.x + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = (shSumBitU32[lid.x] + shSumBitU32[lid.x + 1u]) * (1.0f / 8.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

[numthreads(32, 1, 1)]
void csBitGiU32_32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU32(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f);
        }
    }
    shSumBitU32[r] = contrib;
    GroupMemoryBarrierWithGroupSync();
    if (r < 16u) shSumBitU32[r] += shSumBitU32[r + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (r < 8u)  shSumBitU32[r] += shSumBitU32[r + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (r < 4u)  shSumBitU32[r] += shSumBitU32[r + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (r < 2u)  shSumBitU32[r] += shSumBitU32[r + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = (shSumBitU32[0] + shSumBitU32[1]) * (1.0f / 32.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

// ---- Method 1C: SM 6.6 Native uint64_t Bit-Surfel GI + Sub-Box 64-Bit Mask Rejection + firstbitlow Fast Path + WaveActive
uint bitRankU64(uint64_t m, uint bit) {
    uint mLo = uint(m);
    if (bit < 32u) return countbits(mLo & ((1u << bit) - 1u));
    return countbits(mLo) + countbits(uint(m >> 32) & ((1u << (bit - 32u)) - 1u));
}

void evalBitVoxelU64(
    int3 fCell, uint bit, uint bBase, uint64_t staticMask,
    float3 gMin, float3 cellSz, float3 ro, float3 rd, float3 kp, float3 kn,
    inout float bestT, inout bool hasHit, inout float3 bestRad
) {
    float3 voxelMin = gMin + float3(fCell) * cellSz;
    float3 cellMin = voxelMin - 0.012f;
    float3 cellMax = voxelMin + cellSz + 0.012f;
    uint occIdx = bBase + bitRankU64(staticMask, bit);
    uint packed = gOccCellRange[occIdx];
    uint start = packed >> 4u;
    uint cnt = packed & 15u;
    uint end = start + cnt;
    for (uint q = start; q < end; q++) {
        UnpackedBitSurf us = unpackBitSurf(gBitSurfGeom[q]);
        float3 sn = us.nor;
        float dn = dot(rd, sn);
        if (abs(dn) < 1e-4f) continue;
        if (dn > 0.0f && us.ds > 0.5f) continue;
        float3 sp = voxelMin + us.localFrac * cellSz;
        float t = dot(sp - ro, sn) / dn;
        if (t <= 0.015f || t >= bestT) continue;
        if (dn > 0.0f && dot(sp - kp, kn) < 0.075f && dot(sn, kn) > 0.45f) continue;
        float3 hp = ro + rd * t;
        if (any(hp < cellMin) || any(hp > cellMax)) continue;
        float3 dv = hp - sp;
        if (dot(dv, dv) <= us.rad * us.rad) {
            if (isPointBreached(hp)) continue;
            bestT = t;
            hasHit = true;
            bestRad = (dn > 0.0f) ? 0.0f : unpackRGB9E5(gBitSurfRadSRV[q]);
        }
    }
}

float3 traceBitSurfelU64(float3 kp, float3 kn, float3 rd, float tMax) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 fDim = int3(128, 64, 96);
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(fDim) * cellSz;

    float3 ro = kp + kn * 0.04f;
    float3 safeRd = float3(
        abs(rd.x) < 1e-6f ? (rd.x >= 0.0f ? 1e-6f : -1e-6f) : rd.x,
        abs(rd.y) < 1e-6f ? (rd.y >= 0.0f ? 1e-6f : -1e-6f) : rd.y,
        abs(rd.z) < 1e-6f ? (rd.z >= 0.0f ? 1e-6f : -1e-6f) : rd.z
    );
    float3 invD = 1.0f / safeRd;

    float3 t0v = (gMin - ro) * invD;
    float3 t1v = (gMax - ro) * invD;
    float3 tlo = min(t0v, t1v);
    float3 thi = max(t0v, t1v);
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0f));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return evalSky(rd) * shFwd_skyB.w;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);

    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);
    float3 fTDelta = abs(cellSz * invD);

    float tCur = tEnter;
    float bestT = tExit;
    float3 bestRad = 0.0f;
    bool hasHit = false;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);

        uint cWord = gBitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            // Single native 64-bit load of 4x4x4 brick occupancy mask (no warp-divergent single-bit branch)
            uint64_t liveMask = gBitFineLive64[bId];
            if (liveMask != 0ull) {
                uint64_t staticMask = (breachSphere.w > 0.0f) ? gBitFineStatic64[bId] : liveMask;
                uint bBase = gBitBrickBase[bId];
                int3 fBase = cCell * 4;
                float tInnerExit = min(tCellExit, bestT);
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    if (((liveMask >> bit) & 1ull) != 0ull) {
                        evalBitVoxelU64(fBase + lCell, bit, bBase, staticMask, gMin, cellSz, ro, rd, kp, kn, bestT, hasHit, bestRad);
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005f) break;
                    if (tFNext >= tInnerExit) break;
                    if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) {
                        lCell.x += stepSign.x; fTNext.x += fTDelta.x;
                    } else if (fTNext.y <= fTNext.z) {
                        lCell.y += stepSign.y; fTNext.y += fTDelta.y;
                    } else {
                        lCell.z += stepSign.z; fTNext.z += fTDelta.z;
                    }
                    if (any(lCell < int3(0, 0, 0)) || any(lCell > int3(3, 3, 3))) break;
                }
            }
            if (hasHit && bestT <= tCellExit + 0.001f) break;
        }
        if (tCellExit >= bestT) break;
        tCur = tCellExit;
        if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) {
            cCell.x += stepSign.x; cTNext.x += cTDelta.x;
        } else if (cTNext.y <= cTNext.z) {
            cCell.y += stepSign.y; cTNext.y += cTDelta.y;
        } else {
            cCell.z += stepSign.z; cTNext.z += cTDelta.z;
        }
        if (any(cCell < int3(0, 0, 0)) || any(cCell >= cDim)) break;
    }
    return hasHit ? bestRad : (evalSky(rd) * shFwd_skyB.w);
}

[numthreads(32, 1, 1)]
void csBitGiU64_8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f);
        }
    }
    float3 sum8 = waveReduce8(contrib, lid.x);
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum8 * (1.0f / 8.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

[numthreads(32, 1, 1)]
void csBitGiU64_32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = isPointBreached(s.p_r.xyz);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f);
        }
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        if (breached) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum32 * (1.0f / 32.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

#endif // BENCH1

// ============================================================ BENCHMARK 2: SHARED SHADING + HW TRI RASTER + SM 6.6 ATOMIC64 + TILE BINNED
#ifdef BENCH2

float3 shadeSurface(float3 wp, float3 n, float3 baseCol, float2 px) {
    float ndl = max(dot(n, sunDir_int.xyz), 0.0f);
    float sh = (ndl > 0.0f) ? sampleSunShadow9Tap(wp, n, px) : 0.0f;
    float3 direct = baseCol * sunCol_bias.rgb * (sunDir_int.w * ndl * sh);
    float3 ind = sampleProbeGrid(wp, n);
    float3 gi = baseCol * ind * gridMin_giStr.w;
    float3 col = direct + gi;
    return pow(acesTonemap(col * gridInv_expo.w), 1.0f / 2.2f);
}

// ---- Shadow Map Graphics Shaders (2048x2048 D32_FLOAT)
struct TriVertIn {
    float3 p : POSITION;
    float3 n : NORMAL;
    float4 uv_tex_fl : TEXCOORD0;
    float3 tint : COLOR0;
};

struct ShVertOut {
    float4 pos : SV_Position;
    float3 wp : TEXCOORD0;
    float4 uv_tex_fl : TEXCOORD1;
};

ShVertOut vsShadow(TriVertIn vin) {
    ShVertOut o;
    float3 rel = vin.p - shOrigin_halfE.xyz;
    float sx = dot(rel, shRight_dSpan.xyz) / shOrigin_halfE.w;
    float sy = dot(rel, shUp_shRes.xyz) / shOrigin_halfE.w;
    float sz = (dot(rel, shFwd_skyB.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    o.pos = float4(sx, sy, sz, 1.0f);
    o.wp = vin.p;
    o.uv_tex_fl = vin.uv_tex_fl;
    return o;
}

void psShadow(ShVertOut fin) {
    if (isPointBreached(fin.wp)) discard;
    uint fl = uint(fin.uv_tex_fl.w + 0.5f);
    if ((fl & 2u) != 0u) {
        int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
        if (layer >= 0) {
            float a = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer))).a;
            if (a < 0.42f) discard;
        }
    }
}

// ---- Method 2A: Native DX12 Hardware Triangle Rasterization (vs_6_5 / ps_6_5)
struct MainVertOut {
    float4 pos : SV_Position;
    float3 wp : TEXCOORD0;
    float3 wn : TEXCOORD1;
    float4 uv_tex_fl : TEXCOORD2;
    float3 tint : COLOR0;
};

MainVertOut vsHwTri(TriVertIn vin) {
    MainVertOut o;
    o.pos = mul(vp, float4(vin.p, 1.0f));
    o.wp = vin.p;
    o.wn = vin.n;
    o.uv_tex_fl = vin.uv_tex_fl;
    o.tint = vin.tint;
    return o;
}

float4 psHwTri(MainVertOut fin) : SV_Target0 {
    int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
    uint fl = uint(fin.uv_tex_fl.w + 0.5f);
    float3 baseCol = float3(0.72f, 0.72f, 0.72f) * fin.tint;
    if (layer >= 0) {
        float4 tx = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer)));
        if (((fl & 2u) != 0u) && tx.a < 0.42f) discard;
        baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * fin.tint;
    }
    float3 n = normalize(fin.wn);
    float3 rd = normalize(fin.wp - camPos_tanX.xyz);
    if (dot(n, rd) > 0.0f) n = -n;
    float3 srgb = shadeSurface(fin.wp, n, baseCol, fin.pos.xy);
    return float4(srgb, 1.0f);
}

// Fullscreen sky pass for hw_tri_raster (DepthFunc = EQUAL at z=1.0, exact sky parity with packet renderers!)
struct SkyVertOut {
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

SkyVertOut vsSky(uint vid : SV_VertexID) {
    SkyVertOut o;
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    o.pos = float4(p, 1.0f, 1.0f);
    o.ndc = p;
    return o;
}

float4 psSky(SkyVertOut fin) : SV_Target0 {
    float3 rd = normalize(camFwd_far.xyz + fin.ndc.x * camPos_tanX.w * camRight_tanY.xyz + fin.ndc.y * camRight_tanY.w * camUp_near.xyz);
    float3 sky = pow(acesTonemap(evalSky(rd) * shFwd_skyB.w * gridInv_expo.w), 1.0f / 2.2f);
    return float4(sky, 1.0f);
}

// ---- Packet Projection & Clip Helpers (Shared by SM 6.6 Atomic64 Splat & 16x16 Tile-Binned Wave Packets)
bool clipPacketReject(float3 qLoc, float4 clipA, float4 clipB, float rad) {
    float slack = 0.02f * rad;
    float la = length(clipA.xyz);
    if (la > 0.5f) {
        float sd = (dot(clipA.xyz, qLoc) + clipA.w) / la;
        if (sd > ((la > 1.5f) ? 0.0f : slack)) return true;
    }
    float lb = length(clipB.xyz);
    if (lb > 0.5f) {
        float sd = (dot(clipB.xyz, qLoc) + clipB.w) / lb;
        if (sd > ((lb > 1.5f) ? 0.0f : slack)) return true;
    }
    return false;
}

float4 projectDiscBoundsNdc(float3 c, float3 a1, float3 a2, float tanX, float tanY) {
    // Tight screen-space AABB of elliptical disc c + u*a1 + v*a2 (u^2+v^2 <= 1)
    float rx = sqrt(a1.x * a1.x + a2.x * a2.x);
    float ry = sqrt(a1.y * a1.y + a2.y * a2.y);
    float rz = sqrt(a1.z * a1.z + a2.z * a2.z);
    float zNear = max(c.z - rz, camUp_near.w + 0.02f);
    float invX = 1.0f / (zNear * tanX);
    float invY = 1.0f / (zNear * tanY);
    float x0 = (c.x - rx) * invX;
    float x1 = (c.x + rx) * invX;
    float y0 = (c.y - ry) * invY;
    float y1 = (c.y + ry) * invY;
    // Also check far-z corners when c.x/c.y spans zero
    float zFar = c.z + rz;
    float invXf = 1.0f / (zFar * tanX);
    float invYf = 1.0f / (zFar * tanY);
    x0 = min(x0, (c.x - rx) * invXf);
    x1 = max(x1, (c.x + rx) * invXf);
    y0 = min(y0, (c.y - ry) * invYf);
    y1 = max(y1, (c.y + ry) * invYf);
    return float4(x0, x1, y0, y1);
}

float3 pixelRayDir(uint2 px, float2 res) {
    float2 uv = (float2(px) + 0.5f) / res;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    return normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
}

// ---- Method 2B: HLSL SM 6.6 64-Bit InterlockedMin Visibility Splatting + WaveActive Sub-Pixel Culling
// Uses exact viewZ linear-step ray-plane intersection (zero normalize() in inner splat loop!).
bool clipPacketRejectPre(float3 qLoc, float4 clipA, float limA, float4 clipB, float limB) {
    if (limA > -1e8f && (dot(clipA.xyz, qLoc) + clipA.w) > limA) return true;
    if (limB > -1e8f && (dot(clipB.xyz, qLoc) + clipB.w) > limB) return true;
    return false;
}

[numthreads(64, 1, 1)]
void csAtomic64Clear(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    uint totalPx = dims.x * dims.y;
    if (idx < totalPx) {
        gVisBufUAV[idx] = 0xFFFFFFFFFFFFFFFFull;
    }
    if (idx == 0u) {
        gVisCountUAV[0] = 0u; // large packet count
        gStatsUAV[0] = 0u;    // visible count
        gStatsUAV[1] = 0u;    // sub-pixel count (<= 1px)
        gStatsUAV[2] = 0u;    // medium count (2..64 px area)
        gStatsUAV[3] = 0u;    // large count (> 64 px area)
    }
}

[numthreads(64, 1, 1)]
void csAtomic64Splat(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = gid < counts.z;

    bool isSub = false;
    bool isMed = false;
    bool isLarge = false;
    int px0 = 0, px1 = 0, py0 = 0, py1 = 0;
    float3 wp = 0.0f, wn = 0.0f, t1w = 0.0f;
    float st1 = 0.0f, st2 = 0.0f;
    float4 clipA = 0.0f, clipB = 0.0f;
    float cz = 0.0f;
    float discMul = probeInv_discMul.w;

    if (valid) {
        Packet pk = gPackets[gid];
        wp = pk.p_st1.xyz;
        wn = pk.n_st2.xyz;
        st1 = pk.p_st1.w;
        st2 = pk.n_st2.w;
        t1w = pk.t1_ds.xyz;
        bool ds = pk.t1_ds.w > 0.5f;
        float3 rel = wp - camPos_tanX.xyz;
        cz = dot(rel, camFwd_far.xyz);
        float rMax = discMul * max(st1, st2);
        if (cz > camUp_near.w + 0.02f && cz - rMax < camFwd_far.w) {
            if (ds && dot(wn, rel) > 0.0f) wn = -wn;
            if (ds || dot(wn, rel) < rMax + 0.25f * length(rel)) {
                float cx = dot(rel, camRight_tanY.xyz);
                float cy = dot(rel, camUp_near.xyz);
                float3 t2w = cross(wn, t1w);
                float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
                float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
                float4 ndc = projectDiscBoundsNdc(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
                if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                    float W = float(dims.x), H = float(dims.y);
                    px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims.x) - 1);
                    px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims.x) - 1);
                    py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims.y) - 1);
                    py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims.y) - 1);
                    int areaPx = (px1 - px0 + 1) * (py1 - py0 + 1);
                    clipA = pk.clipA;
                    clipB = pk.clipB;
                    if (areaPx <= 1) {
                        isSub = true;
                    } else if (areaPx <= 64) {
                        isMed = true;
                    } else {
                        isLarge = true;
                    }
                }
            }
        }
    }

    // Wave-coalesced stats & large-packet queue append (SM 6.0+ WaveActiveBallot / WavePrefixCountBits)
    uint4 subBallot = WaveActiveBallot(isSub);
    uint4 medBallot = WaveActiveBallot(isMed);
    uint4 lrgBallot = WaveActiveBallot(isLarge);
    uint subCnt = countbits(subBallot.x) + countbits(subBallot.y);
    uint medCnt = countbits(medBallot.x) + countbits(medBallot.y);
    uint lrgCnt = countbits(lrgBallot.x) + countbits(lrgBallot.y);

    if (WaveIsFirstLane()) {
        uint visCnt = subCnt + medCnt + lrgCnt;
        if (visCnt > 0u) InterlockedAdd(gStatsUAV[0], visCnt);
        if (subCnt > 0u) InterlockedAdd(gStatsUAV[1], subCnt);
        if (medCnt > 0u) InterlockedAdd(gStatsUAV[2], medCnt);
        if (lrgCnt > 0u) InterlockedAdd(gStatsUAV[3], lrgCnt);
    }

    // Sub-pixel fast path: single 64-bit InterlockedMin on viewZ!
    if (isSub) {
        if (cz > camUp_near.w && cz < camFwd_far.w) {
            uint64_t key = (uint64_t(asuint(cz)) << 32) | uint64_t(gid);
            InterlockedMin(gVisBufUAV[uint(py0) * dims.x + uint(px0)], key);
        }
    }

    // Medium packets (2..64 px area): fast linear-step viewZ splat via 64-bit InterlockedMin
    if (isMed) {
        float3 ro = camPos_tanX.xyz;
        float3 rel0 = ro - wp;
        float invSt1Sq = 1.0f / max(st1 * st1, 1e-8f);
        float invSt2Sq = 1.0f / max(st2 * st2, 1e-8f);
        float discMul2 = discMul * discMul;
        float numPlane = dot(wp - ro, wn);
        uint W = dims.x;
        float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);

        float la = length(clipA.xyz);
        float lb = length(clipB.xyz);
        float limA = (la > 0.5f) ? ((la > 1.5f) ? 0.0f : (0.02f * st1 * la)) : -1e9f;
        float limB = (lb > 0.5f) ? ((lb > 1.5f) ? 0.0f : (0.02f * st1 * lb)) : -1e9f;

        for (int py = py0; py <= py1; py++) {
            uint rowOff = uint(py) * W;
            float3 rdRow = rdBase + float(py) * dRdY + float(px0) * dRdX;
            for (int px = px0; px <= px1; px++) {
                float dn = dot(rdRow, wn);
                if (dn < -0.004f) {
                    float z = numPlane / dn;
                    if (z > camUp_near.w && z < camFwd_far.w) {
                        float3 dv = rel0 + rdRow * z;
                        float du = dot(dv, t1w);
                        float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                        if (du * du * invSt1Sq + dv2 * invSt2Sq <= discMul2 &&
                            !clipPacketRejectPre(dv, clipA, limA, clipB, limB)) {
                            uint64_t key = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
                            InterlockedMin(gVisBufUAV[rowOff + uint(px)], key);
                        }
                    }
                }
                rdRow += dRdX;
            }
        }
    }

    // Large packets (> 64 px area): wave-coalesced append to overflow list for cooperative 8x8 splat
    if (lrgCnt > 0u) {
        uint baseSlot = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(gVisCountUAV[0], lrgCnt, baseSlot);
        }
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (isLarge) {
            uint slot = baseSlot + WavePrefixCountBits(isLarge);
            if (slot < counts.z) {
                gLargePktIdsUAV[slot] = gid;
                gProjBoundsUAV[slot] = uint4(uint(px0), uint(px1), uint(py0), uint(py1));
            }
        }
    }
}

// Build ExecuteIndirect dispatch args for csAtomic64SplatLarge: (largeCount, 1, 1)
[numthreads(1, 1, 1)]
void csAtomic64PrepIndirect() {
    uint lrg = min(gVisCountSRV[0], counts.z);
    gStatsUAV[5] = lrg;
    gStatsUAV[6] = 1u;
    gStatsUAV[7] = 1u;
}

// Cooperative 8x8 threadgroup splatting for large close-up packets (> 64 px area)
[numthreads(8, 8, 1)]
void csAtomic64SplatLarge(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint largeTotal = min(gVisCountSRV[0], counts.z);
    if (wid.x >= largeTotal) return;

    uint gid = gLargePktIdsSRV[wid.x];
    uint4 b = gProjBoundsSRV[wid.x];
    uint px0 = b.x, px1 = b.y, py0 = b.z, py1 = b.w;

    Packet pk = gPackets[gid];
    float3 wp = pk.p_st1.xyz;
    float3 wn = pk.n_st2.xyz;
    float st1 = pk.p_st1.w;
    float st2 = pk.n_st2.w;
    float3 t1w = pk.t1_ds.xyz;
    float3 ro = camPos_tanX.xyz;
    if (pk.t1_ds.w > 0.5f && dot(wn, wp - ro) > 0.0f) wn = -wn;

    float3 rel0 = ro - wp;
    float invSt1Sq = 1.0f / max(st1 * st1, 1e-8f);
    float invSt2Sq = 1.0f / max(st2 * st2, 1e-8f);
    float discMul = probeInv_discMul.w;
    float discMul2 = discMul * discMul;
    float numPlane = dot(wp - ro, wn);
    uint W = dims.x;

    float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
    float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
    float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
    float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                  + 0.5f * (dRdX + dRdY);

    float la = length(pk.clipA.xyz);
    float lb = length(pk.clipB.xyz);
    float limA = (la > 0.5f) ? ((la > 1.5f) ? 0.0f : (0.02f * st1 * la)) : -1e9f;
    float limB = (lb > 0.5f) ? ((lb > 1.5f) ? 0.0f : (0.02f * st1 * lb)) : -1e9f;

    for (uint py = py0 + lid.y; py <= py1; py += 8u) {
        uint rowOff = py * W;
        for (uint px = px0 + lid.x; px <= px1; px += 8u) {
            float3 rdRaw = rdBase + float(py) * dRdY + float(px) * dRdX;
            float dn = dot(rdRaw, wn);
            if (dn >= -0.004f) continue;
            float z = numPlane / dn;
            if (z <= camUp_near.w || z >= camFwd_far.w) continue;
            float3 dv = rel0 + rdRaw * z;
            float du = dot(dv, t1w);
            float dv2 = max(dot(dv, dv) - du * du, 0.0f);
            if (du * du * invSt1Sq + dv2 * invSt2Sq > discMul2) continue;
            if (clipPacketRejectPre(dv, pk.clipA, limA, pk.clipB, limB)) continue;
            uint64_t key = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
            InterlockedMin(gVisBufUAV[rowOff + px], key);
        }
    }
}

// Single fullscreen resolve reading 8 B/px uint64_t visibility buffer (stores viewZ in upper 32 bits)
[numthreads(8, 8, 1)]
void csAtomic64Resolve(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (px.x >= dims.x || px.y >= dims.y) return;

    float2 res = float2(dims.x, dims.y);
    float2 uv = (float2(px) + 0.5f) / res;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 rdRaw = camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz;
    float rdLen = length(rdRaw);
    float3 rd = rdRaw / rdLen;

    uint64_t v = gVisBufSRV[px.y * dims.x + px.x];
    if (v == 0xFFFFFFFFFFFFFFFFull) {
        float3 sky = pow(acesTonemap(evalSky(rd) * shFwd_skyB.w * gridInv_expo.w), 1.0f / 2.2f);
        gOutColorUAV[px] = float4(sky, 1.0f);
        gOutDepthUAV[px] = camFwd_far.w;
        return;
    }

    uint pktId = uint(v & 0xFFFFFFFFull);
    float viewZ = asfloat(uint(v >> 32));
    float3 hp = camPos_tanX.xyz + rdRaw * viewZ;
    float tHit = viewZ * rdLen;

    Packet pk = gPackets[pktId];
    float3 n = pk.n_st2.xyz;
    if (dot(n, rd) > 0.0f) n = -n;

    float3 baseCol = pk.col_tex.rgb;
    int layer = int(floor(pk.col_tex.w + 0.5f));
    if (layer >= 0) {
        float3 dp = hp - pk.p_st1.xyz;
        float u = clamp(pk.uvU.w + dot(dp, pk.uvU.xyz), pk.uvLim.x, pk.uvLim.z);
        float vv = clamp(pk.uvV.w + dot(dp, pk.uvV.xyz), pk.uvLim.y, pk.uvLim.w);
        float4 tx = gAtlas.SampleLevel(gLinearSmp, float3(u, vv, float(layer)), 0.0f);
        baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * pk.col_tex.rgb;
    }

    float3 srgb = shadeSurface(hp, n, baseCol, float2(px) + 0.5f);
    gOutColorUAV[px] = float4(srgb, 1.0f);
    gOutDepthUAV[px] = tHit;
}

// ---- Method 2C: Native DX12 Port of 16x16 Tile-Binned 8-Bucket Depth-Ordered Wave Packets + WaveActive Early Exit
[numthreads(64, 1, 1)]
void csTileClear(uint3 id : SV_DispatchThreadID) {
    uint totalSlots = dims.z * dims.w * 8u;
    if (id.x < totalSlots) {
        gTileCountsUAV[id.x] = 0u;
    }
    if (id.x == 0u) {
        gVisCountUAV[0] = 0u;
    }
}

[numthreads(64, 1, 1)]
void csTileProject(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    if (gid >= counts.z) return;

    Packet pk = gPackets[gid];
    float3 wp = pk.p_st1.xyz;
    float3 wn = pk.n_st2.xyz;
    float st1 = pk.p_st1.w;
    float st2 = pk.n_st2.w;
    float3 t1w = pk.t1_ds.xyz;
    bool ds = pk.t1_ds.w > 0.5f;
    float discMul = probeInv_discMul.w;

    float3 rel = wp - camPos_tanX.xyz;
    float cz = dot(rel, camFwd_far.xyz);
    float rMax = discMul * max(st1, st2);
    if (cz <= camUp_near.w + 0.02f || cz - rMax >= camFwd_far.w) return;
    if (ds && dot(wn, rel) > 0.0f) wn = -wn;
    if (!ds && dot(wn, rel) > rMax + 0.25f * length(rel)) return;

    float cx = dot(rel, camRight_tanY.xyz);
    float cy = dot(rel, camUp_near.xyz);
    float3 t2w = cross(wn, t1w);
    float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
    float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
    float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z);
    float4 ndc = projectDiscBoundsNdc(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
    if (ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f) return;

    float W = float(dims.x), H = float(dims.y);
    int px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims.x) - 1);
    int px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims.x) - 1);
    int py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims.y) - 1);
    int py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims.y) - 1);
    uint tx0 = uint(px0) >> 4u; uint tx1 = uint(px1) >> 4u;
    uint ty0 = uint(py0) >> 4u; uint ty1 = uint(py1) >> 4u;

    float zNear = max(cz - rz, 0.15f);
    uint bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));

    uint vid;
    InterlockedAdd(gVisCountUAV[0], 1u, vid);
    gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, gid);

    uint tilesX = dims.z;
    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint slot = (row + tx) * 8u + bkt;
            InterlockedAdd(gTileCountsUAV[slot], 1u);
        }
    }
}

groupshared uint shScan[256];

[numthreads(256, 1, 1)]
void csTileScanBlock(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims.z * dims.w * 8u;
    uint i0 = wid.x * 1024u + tid * 4u;
    uint v0 = (i0 < N) ? gTileCountsUAV[i0] : 0u;
    uint v1 = (i0 + 1u < N) ? gTileCountsUAV[i0 + 1u] : 0u;
    uint v2 = (i0 + 2u < N) ? gTileCountsUAV[i0 + 2u] : 0u;
    uint v3 = (i0 + 3u < N) ? gTileCountsUAV[i0 + 3u] : 0u;
    shScan[tid] = v0 + v1 + v2 + v3;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint val = (tid >= off) ? shScan[tid - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        shScan[tid] += val;
        GroupMemoryBarrierWithGroupSync();
    }
    uint excl = (tid > 0u) ? shScan[tid - 1u] : 0u;
    if (i0 < N)      { gTileOffsetsUAV[i0]      = excl;                gTileCursorsUAV[i0]      = excl; }
    if (i0 + 1u < N) { gTileOffsetsUAV[i0 + 1u] = excl + v0;           gTileCursorsUAV[i0 + 1u] = excl + v0; }
    if (i0 + 2u < N) { gTileOffsetsUAV[i0 + 2u] = excl + v0 + v1;      gTileCursorsUAV[i0 + 2u] = excl + v0 + v1; }
    if (i0 + 3u < N) { gTileOffsetsUAV[i0 + 3u] = excl + v0 + v1 + v2; gTileCursorsUAV[i0 + 3u] = excl + v0 + v1 + v2; }
    if (tid == 255u) { gBlockSumsUAV[wid.x] = shScan[255]; }
}

[numthreads(256, 1, 1)]
void csTileScanTop(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims.z * dims.w * 8u;
    uint nBlocks = (N + 1023u) / 1024u;
    uint b0 = tid * 2u; uint b1 = b0 + 1u;
    uint s0 = (b0 < nBlocks) ? gBlockSumsUAV[b0] : 0u;
    uint s1 = (b1 < nBlocks) ? gBlockSumsUAV[b1] : 0u;
    shScan[tid] = s0 + s1;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint val = (tid >= off) ? shScan[tid - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        shScan[tid] += val;
        GroupMemoryBarrierWithGroupSync();
    }
    uint excl = (tid > 0u) ? shScan[tid - 1u] : 0u;
    if (b0 < nBlocks) gBlockSumsUAV[b0] = excl;
    if (b1 < nBlocks) gBlockSumsUAV[b1] = excl + s0;
    if (tid == 255u) {
        gTileOffsetsUAV[N] = shScan[255];
        gStatsUAV[4] = shScan[255]; // total tile refs
    }
}

[numthreads(256, 1, 1)]
void csTileScanAdd(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims.z * dims.w * 8u;
    uint add = gBlockSumsUAV[wid.x];
    uint i0 = wid.x * 1024u + tid * 4u;
    if (i0 < N)      { gTileOffsetsUAV[i0]      += add; gTileCursorsUAV[i0]      += add; }
    if (i0 + 1u < N) { gTileOffsetsUAV[i0 + 1u] += add; gTileCursorsUAV[i0 + 1u] += add; }
    if (i0 + 2u < N) { gTileOffsetsUAV[i0 + 2u] += add; gTileCursorsUAV[i0 + 2u] += add; }
    if (i0 + 3u < N) { gTileOffsetsUAV[i0 + 3u] += add; gTileCursorsUAV[i0 + 3u] += add; }
}

[numthreads(64, 1, 1)]
void csTileBin(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    uint visCnt = gVisCountSRV[0];
    if (vid >= visCnt) return;

    uint4 b = gProjBoundsSRV[vid];
    uint tx0 = b.x & 0xffffu; uint tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xffffu; uint ty1 = b.y >> 16u;
    uint bkt = b.z;
    uint gid = b.w;
    uint tilesX = dims.z;
    uint maxRefs = counts.w;

    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint slot = (row + tx) * 8u + bkt;
            uint outIdx;
            InterlockedAdd(gTileCursorsUAV[slot], 1u, outIdx);
            if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
        }
    }
}

// 16x16 Tile-Binned 8-Bucket Depth-Ordered Wave-Packet Resolve + WaveActive Early Exit
struct CompactPktSh {
    float4 p_st1;
    float4 n_st2;
    float4 t1_ds;
    float4 clipA;
    float4 clipB;
    uint   gid;
    uint3  pad;
};

groupshared CompactPktSh shPkt[64];
groupshared uint shTileDone;

[numthreads(16, 16, 1)]
void csTileResolve(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = wid.xy * 16u + lid2.xy;
    bool inBounds = (px.x < dims.x && px.y < dims.y);

    float2 res = float2(dims.x, dims.y);
    float3 ro = camPos_tanX.xyz;
    float3 rd = pixelRayDir(px, res);
    float cosRayFwd = max(dot(rd, camFwd_far.xyz), 0.1f);

    uint tileId = wid.y * dims.z + wid.x;
    uint maxRefs = counts.w;
    float discMul = probeInv_discMul.w;
    float discMul2 = discMul * discMul;

    float bestT = camFwd_far.w;
    uint bestGid = 0xFFFFFFFFu;

    for (uint b = 0u; b < 8u; b++) {
        // Depth-ordered early exit: check if all threads in the 16x16 tile already hit closer than bucket b's min Z!
        if (b > 0u) {
            float bMinZ = 0.80f * exp2(float(b) * (5.0f / 8.0f));
            float zHit = bestT * cosRayFwd;
            bool laneDone = (!inBounds) || (bestGid != 0xFFFFFFFFu && zHit < bMinZ);
            bool waveDone = WaveActiveAllTrue(laneDone);
            if (lid == 0u) shTileDone = 1u;
            GroupMemoryBarrierWithGroupSync();
            if (WaveIsFirstLane() && !waveDone) {
                InterlockedAnd(shTileDone, 0u);
            }
            GroupMemoryBarrierWithGroupSync();
            if (shTileDone != 0u) break;
        }

        uint slot = tileId * 8u + b;
        uint bStart = gTileOffsetsSRV[slot];
        uint bEnd = min(gTileOffsetsSRV[slot + 1u], maxRefs);
        uint bCount = (bEnd > bStart) ? (bEnd - bStart) : 0u;
        if (bCount == 0u) continue;

        for (uint base = 0u; base < bCount; base += 64u) {
            uint cnt = min(64u, bCount - base);
            if (lid < cnt) {
                uint gid = gTilePktsSRV[bStart + base + lid];
                Packet pk = gPackets[gid];
                CompactPktSh c;
                c.p_st1 = pk.p_st1;
                c.n_st2 = pk.n_st2;
                c.t1_ds = pk.t1_ds;
                c.clipA = pk.clipA;
                c.clipB = pk.clipB;
                c.gid = gid;
                c.pad = uint3(0, 0, 0);
                shPkt[lid] = c;
            }
            GroupMemoryBarrierWithGroupSync();

            if (inBounds) {
                for (uint k = 0u; k < cnt; k++) {
                    CompactPktSh pk = shPkt[k];
                    float3 wn = pk.n_st2.xyz;
                    if (pk.t1_ds.w > 0.5f && dot(wn, pk.p_st1.xyz - ro) > 0.0f) wn = -wn;
                    float dn = dot(rd, wn);
                    if (dn >= -0.004f) continue;
                    float t = dot(pk.p_st1.xyz - ro, wn) / dn;
                    if (t <= camUp_near.w || t >= bestT) continue;
                    float3 dv = ro + rd * t - pk.p_st1.xyz;
                    float du = dot(dv, pk.t1_ds.xyz);
                    float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                    float invSt1 = 1.0f / max(pk.p_st1.w, 1e-4f);
                    float invSt2 = 1.0f / max(pk.n_st2.w, 1e-4f);
                    if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) continue;
                    if (clipPacketReject(dv, pk.clipA, pk.clipB, pk.p_st1.w)) continue;
                    bestT = t;
                    bestGid = pk.gid;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!inBounds) return;

    if (bestGid == 0xFFFFFFFFu) {
        float3 sky = pow(acesTonemap(evalSky(rd) * shFwd_skyB.w * gridInv_expo.w), 1.0f / 2.2f);
        gOutColorUAV[px] = float4(sky, 1.0f);
        gOutDepthUAV[px] = camFwd_far.w;
        return;
    }

    float3 hp = ro + rd * bestT;
    Packet pk = gPackets[bestGid];
    float3 n = pk.n_st2.xyz;
    if (dot(n, rd) > 0.0f) n = -n;

    float3 baseCol = pk.col_tex.rgb;
    int layer = int(floor(pk.col_tex.w + 0.5f));
    if (layer >= 0) {
        float3 dp = hp - pk.p_st1.xyz;
        float u = clamp(pk.uvU.w + dot(dp, pk.uvU.xyz), pk.uvLim.x, pk.uvLim.z);
        float vv = clamp(pk.uvV.w + dot(dp, pk.uvV.xyz), pk.uvLim.y, pk.uvLim.w);
        float4 tx = gAtlas.SampleLevel(gLinearSmp, float3(u, vv, float(layer)), 0.0f);
        baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * pk.col_tex.rgb;
    }

    float3 srgb = shadeSurface(hp, n, baseCol, float2(px) + 0.5f);
    gOutColorUAV[px] = float4(srgb, 1.0f);
    gOutDepthUAV[px] = bestT;
}
#endif // BENCH2
#endif // !BENCH3

// ============================================================ BENCHMARK 3: REAL WAVE-BLENDED PACKET RENDERER (wave_pkt)
// Exact native HLSL port of resonant/sponza.html default pipeline:
//   - SHADER_SPONZA_PKT_SHADOW (vsPktShadow3 / psPktShadow3): 2048^2 orthographic wave-packet disc shadow map
//   - SHADER_SPONZA_PROJECT    (csWaveProject):               FP16 split SoA projection + 8 depth buckets
//   - SHADER_SPONZA_SCAN       (csWaveScanBlock/Top/Add):     2-pass parallel block prefix sum
//   - SHADER_SPONZA_BIN        (csWaveBin):                   8-bucket 16x16 tile binning (stores vid)
//   - SHADER_SPONZA_RESOLVE_DB (csWaveResolve):               exact csMainDB (seed search, front-slab compaction,
//                                                             2-round complex wave sum re/im, atan2 phase step,
//                                                             Newton pullback, existence test, edge cuts, UV lookup)
// Direct-sun-only shading (zero bounced light / zero lanterns / zero GI) on hw_tri_direct, tile_pkt_direct, and wave_pkt.
#ifdef BENCH3

cbuffer WaveCB : register(b0) {
    float4x4 vp;             // Column-major view-projection for hw_tri_direct (near=0.08, far=90)
    float4 camPos_tanX;      // xyz = camPos, w = tanHalfFovX
    float4 camRight_tanY;    // xyz = camRight, w = tanHalfFovY
    float4 camUp_near;       // xyz = camUp, w = near (0.15 for wave_pkt, 0.08 for tile_pkt/hw_tri)
    float4 camFwd_far;       // xyz = camFwd, w = far (90.0)
    float4 view_dims;        // x = W, y = H, z = tilesX, w = tilesY
    float4 wave_cfg;         // x = K, y = sharpScale (0.0), z = footMul (1.95), w = discMul (1.24)
    float4 test_cfg;         // x = thr (0.08), y = graze (0.010), z = agree (0.72), w = steep (0.04)
    float4 opt_cfg;          // x = nPkts, y = maxTileRefs, z = gateCos (0.52), w = shadowOn (1.0)
    float4 sunDir_int;       // xyz = sunDir, w = sunInt (4.2)
    float4 sunCol_bias;      // rgb = sunCol (1.0, 0.91, 0.76), w = shBias (0.0022)
    float4 shOrigin_halfE;   // xyz = shOrigin (-0.5, 5.2, -0.3), w = shHalfExtent (18.5)
    float4 shRight_dSpan;    // xyz = shRight, w = shDepthSpan (36.0)
    float4 shUp_shRes;       // xyz = shUp, w = shRes (2048.0)
    float4 shFwd_flags;      // xyz = shFwd (-sunDir), w = fixFlags (2 = clipSeed)
    float4 env_cfg;          // x = exposure (1.15), y = uvOn (1.0), z = atlasLodScale, w = pad
    uint4  dims_u;           // x = W, y = H, z = tilesX, w = tilesY
    uint4  counts_u;         // x = nPkts, y = maxTileRefs, z = modeFlags (2 = depthBuckets), w = pad
};

struct WavePacketRaw {
    float4 p_st;             // xyz: world pos, w: st1
    float4 n_sn;             // xyz: world normal, w: sn
    float4 attr;             // x: phase, y: amp, z: sharp/alpha, w: flags
    float4 col;              // rgb: linear albedo, w: doubleSided
    float4 clipA;            // world clip plane A
    float4 clipB;            // world clip plane B
    float4 t1_st2;           // xyz: unit major tangent t1, w: st2
};

struct WavePktUv {
    float4 tu;               // xyz: dU/dp, w: u0
    float4 tv;               // xyz: dV/dp, w: v0
    float4 tx;               // x: atlas layer (<0 untextured), yzw: tint rgb
    float4 uvLim;            // x: uMin, y: vMin, z: uMax, w: vMax
};

struct PacketB2 {
    float4 p_st1;
    float4 n_st2;
    float4 t1_ds;
    float4 col_tex;
    float4 uvU;
    float4 uvV;
    float4 uvLim;
    float4 clipA;
    float4 clipB;
};

#ifdef WAVE_FP16
struct WaveProjEval16 {
    float4     p_ph;         // 16B: xyz = wp (f32), w = phase (f32)
    float16_t4 n_rc2;        //  8B: xyz = wn (f16), w = rCut2 (f16)
    float16_t4 inv_a_s;      //  8B: x = invSt1, y = invSn, z = amp, w = sharp
    float16_t4 col_fl;       //  8B: rgb = albedo, w = doubleSided
    float16_t4 gi_pad;       //  8B: rgb = 0 (direct only), w = flags
};

struct WaveProjClip16 {
    float16_t4 clipA;        //  8B: xyz = clipA normal, w = local offset
    float16_t4 clipB;        //  8B: xyz = clipB normal, w = local offset
    float16_t4 t1_inv2;      //  8B: xyz = t1, w = invSt2
    float16_t2 st_ds;        //  4B: x = st1, y = doubleSided
    uint       srcIdx;       //  4B: packet index for UV lookup
};
#endif

// BENCH3 SRV Table (t0..t15)
StructuredBuffer<WavePacketRaw> gWavePkts : register(t0);
StructuredBuffer<WavePktUv>     gWaveUv : register(t1);
Texture2DArray<float4>          gAtlas : register(t2);
#ifdef WAVE_FP16
StructuredBuffer<WaveProjEval16> gWaveEvalSRV : register(t3);
StructuredBuffer<WaveProjClip16> gWaveClipSRV : register(t4);
#endif
StructuredBuffer<uint>          gTileOffsetsSRV : register(t5);
StructuredBuffer<uint>          gTilePktsSRV : register(t6);
StructuredBuffer<uint4>         gProjBoundsSRV : register(t7);
StructuredBuffer<uint>          gVisCountSRV : register(t8);
StructuredBuffer<PacketB2>      gBench2PktsSRV : register(t9);
Texture2D<float>                gShadowMap : register(t15);

// BENCH3 UAV Table (u0..u11)
#ifdef WAVE_FP16
RWStructuredBuffer<WaveProjEval16> gWaveEvalUAV : register(u0);
#endif
RWTexture2D<float4>             gOutColorUAV : register(u1);
RWTexture2D<float>              gOutDepthUAV : register(u2);
RWStructuredBuffer<uint>        gTileCountsUAV : register(u3);
RWStructuredBuffer<uint>        gTileOffsetsUAV : register(u4);
RWStructuredBuffer<uint>        gTileCursorsUAV : register(u5);
RWStructuredBuffer<uint>        gTilePktsUAV : register(u6);
RWStructuredBuffer<uint>        gBlockSumsUAV : register(u7);
RWStructuredBuffer<uint4>       gProjBoundsUAV : register(u8);
RWStructuredBuffer<uint>        gVisCountUAV : register(u9);
#ifdef WAVE_FP16
RWStructuredBuffer<WaveProjClip16> gWaveClipUAV : register(u10);
#endif
RWStructuredBuffer<uint>        gStatsUAV : register(u11);

SamplerState           gLinearSmp : register(s0);
SamplerComparisonState gShadowSmp : register(s1);

float3 acesTonemapW(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 skyColW(float3 d) {
    float y = clamp(d.y, -0.2f, 1.0f);
    float3 horizon = float3(0.52f, 0.64f, 0.80f);
    float3 zenith  = float3(0.14f, 0.34f, 0.72f);
    float3 ground  = float3(0.16f, 0.13f, 0.10f);
    return (y < 0.0f) ? lerp(horizon, ground, saturate(-y * 5.0f)) : lerp(horizon, zenith, pow(max(y, 0.0f), 0.55f));
}

float4 anisoEllipsoidBoundsW(float3 c, float3 a1, float3 a2, float3 a3, float tanX, float tanY) {
    float mxx = a1.x * a1.x + a2.x * a2.x + a3.x * a3.x;
    float myy = a1.y * a1.y + a2.y * a2.y + a3.y * a3.y;
    float mzz = a1.z * a1.z + a2.z * a2.z + a3.z * a3.z;
    float mxz = a1.x * a1.z + a2.x * a2.z + a3.x * a3.z;
    float myz = a1.y * a1.z + a2.y * a2.z + a3.y * a3.z;
    float az = c.z * c.z - mzz;
    float x0 = -2.0f, x1 = 2.0f, y0 = -2.0f, y1 = 2.0f;
    if (az > 1e-5f) {
        float bx = c.x * c.z - mxz;
        float dx = sqrt(max(bx * bx - az * (c.x * c.x - mxx), 0.0f));
        x0 = (bx - dx) / (az * tanX); x1 = (bx + dx) / (az * tanX);
        float by = c.y * c.z - myz;
        float dy = sqrt(max(by * by - az * (c.y * c.y - myy), 0.0f));
        y0 = (by - dy) / (az * tanY); y1 = (by + dy) / (az * tanY);
    }
    return float4(x0, x1, y0, y1);
}

float sampleSunShadowW(float3 p, float3 n, float2 px) {
    if (opt_cfg.w < 0.5f) return 1.0f;
    float3 rel = (p + n * 0.05f) - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_flags.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    if (abs(sx) > 0.99f || abs(sy) > 0.99f || sz <= 0.0f || sz >= 1.0f) return 1.0f;
    float2 uv = float2(sx * 0.5f + 0.5f, 0.5f - sy * 0.5f);
    float invRes = 1.0f / max(shUp_shRes.w, 512.0f);
    float zRef = saturate(sz - sunCol_bias.w);
    float ang = 6.283185f * frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
    float cs = cos(ang), sn = sin(ang);
    float rad = 2.2f * invRes;
    static const float2 offs[8] = {
        float2(-0.707f, -0.707f), float2(0.707f, -0.707f), float2(-0.707f, 0.707f), float2(0.707f, 0.707f),
        float2(-0.35f, 0.0f), float2(0.35f, 0.0f), float2(0.0f, -0.35f), float2(0.0f, 0.35f)
    };
    float sum = gShadowMap.SampleCmpLevelZero(gShadowSmp, uv, zRef);
    [unroll]
    for (int i = 0; i < 8; i++) {
        float2 o = offs[i];
        float2 rot = float2(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * rad;
        sum += gShadowMap.SampleCmpLevelZero(gShadowSmp, uv + rot, zRef);
    }
    return sum * (1.0f / 9.0f);
}

// Identical direct-sun-only shading on hw_tri_direct, tile_pkt_direct, and wave_pkt (ZERO GI, ZERO lanterns)
float3 shadeDirectOnlyW(float3 pHit, float3 n, float3 rd, float3 baseCol, float2 px, float t) {
    float sunVis = sampleSunShadowW(pHit, n, px);
    float ndlSun = max(dot(n, sunDir_int.xyz), 0.0f);
    float3 Hh = normalize(sunDir_int.xyz - rd);
    float sunSpec = pow(max(dot(n, Hh), 0.0f), 28.0f) * 0.08f * ndlSun * sunVis;
    float3 lit = baseCol * (sunCol_bias.rgb * (sunDir_int.w * ndlSun * sunVis) + float3(0.025f, 0.027f, 0.032f)) + sunCol_bias.rgb * sunSpec;
    float fogF = 1.0f - exp(-t * 0.0045f);
    float3 colOut = lerp(lit, float3(0.32f, 0.34f, 0.38f), fogF * 0.35f);
    float dither = frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f)))) - 0.5f;
    return saturate(pow(acesTonemapW(max(colOut, 0.0f) * env_cfg.x), 1.0f / 2.2f) + dither / 255.0f);
}

// ---- 3A: Triangle Shadow Map + Direct-Sun Textured Triangle Rasterization (hw_tri_direct)
struct TriVertIn3 {
    float3 p : POSITION;
    float3 n : NORMAL;
    float4 uv_tex_fl : TEXCOORD0;
    float3 tint : COLOR0;
};

struct TriShOut3 {
    float4 pos : SV_Position;
    float4 uv_tex_fl : TEXCOORD0;
};

TriShOut3 vsTriShadow3(TriVertIn3 vin) {
    TriShOut3 o;
    float3 rel = vin.p - shOrigin_halfE.xyz;
    float sx = dot(rel, shRight_dSpan.xyz) / shOrigin_halfE.w;
    float sy = dot(rel, shUp_shRes.xyz) / shOrigin_halfE.w;
    float sz = (dot(rel, shFwd_flags.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    o.pos = float4(sx, sy, sz, 1.0f);
    o.uv_tex_fl = vin.uv_tex_fl;
    return o;
}

void psTriShadow3(TriShOut3 fin) {
    uint fl = uint(fin.uv_tex_fl.w + 0.5f);
    if ((fl & 2u) != 0u) {
        int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
        if (layer >= 0) {
            float a = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer))).a;
            if (a < 0.42f) discard;
        }
    }
}

struct TriMainOut3 {
    float4 pos : SV_Position;
    float3 wp : TEXCOORD0;
    float3 wn : TEXCOORD1;
    float4 uv_tex_fl : TEXCOORD2;
    float3 tint : COLOR0;
};

TriMainOut3 vsHwTriDirect(TriVertIn3 vin) {
    TriMainOut3 o;
    o.pos = mul(vp, float4(vin.p, 1.0f));
    o.wp = vin.p;
    o.wn = vin.n;
    o.uv_tex_fl = vin.uv_tex_fl;
    o.tint = vin.tint;
    return o;
}

float4 psHwTriDirect(TriMainOut3 fin) : SV_Target0 {
    int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
    uint fl = uint(fin.uv_tex_fl.w + 0.5f);
    float3 baseCol = float3(0.75f, 0.75f, 0.75f) * fin.tint;
    if (env_cfg.y > 0.5f && layer >= 0) {
        float4 tx = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer)));
        if (((fl & 2u) != 0u) && tx.a < 0.42f) discard;
        baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * fin.tint;
    }
    float3 n = normalize(fin.wn);
    float3 toP = fin.wp - camPos_tanX.xyz;
    float t = length(toP);
    float3 rd = toP / max(t, 1e-6f);
    if (dot(n, rd) > 0.0f) n = -n;
    float3 mapped = shadeDirectOnlyW(fin.wp, n, rd, baseCol, fin.pos.xy - 0.5f, t);
    return float4(mapped, 1.0f);
}

// Early-Z-friendly opaque variant (zero discard!) for the 227,327 opaque Sponza triangles
float4 psHwTriDirectOpaque(TriMainOut3 fin) : SV_Target0 {
    int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
    float3 baseCol = float3(0.75f, 0.75f, 0.75f) * fin.tint;
    if (env_cfg.y > 0.5f && layer >= 0) {
        float4 tx = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer)));
        baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * fin.tint;
    }
    float3 n = normalize(fin.wn);
    float3 toP = fin.wp - camPos_tanX.xyz;
    float t = length(toP);
    float3 rd = toP / max(t, 1e-6f);
    if (dot(n, rd) > 0.0f) n = -n;
    float3 mapped = shadeDirectOnlyW(fin.wp, n, rd, baseCol, fin.pos.xy - 0.5f, t);
    return float4(mapped, 1.0f);
}

struct SkyOut3 {
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

SkyOut3 vsSkyDirect(uint vid : SV_VertexID) {
    SkyOut3 o;
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    o.pos = float4(p, 1.0f, 1.0f);
    o.ndc = p;
    return o;
}

float4 psSkyDirect(SkyOut3 fin) : SV_Target0 {
    float3 rd = normalize(camFwd_far.xyz + fin.ndc.x * camPos_tanX.w * camRight_tanY.xyz + fin.ndc.y * camRight_tanY.w * camUp_near.xyz);
    float3 bg = skyColW(rd) * 1.15f;
    float3 mapped = pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f);
    return float4(mapped, 1.0f);
}

// ---- 3B: Hardware-Rasterized 2048^2 Orthographic Wave-Packet Disc Shadow Map (exact port of SHADER_SPONZA_PKT_SHADOW)
struct PktShOut3 {
    float4 pos : SV_Position;
    float2 local : TEXCOORD0;
    float3 qLoc : TEXCOORD1;
    nointerpolation float4 clipA : TEXCOORD2;
    nointerpolation float4 clipB : TEXCOORD3;
    nointerpolation float2 st_fl : TEXCOORD4;
};

PktShOut3 vsPktShadow3(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    PktShOut3 o;
    WavePacketRaw pk = gWavePkts[iid];
    float3 n = pk.n_sn.xyz;
    float3 sDir = sunDir_int.xyz;
    bool ds = pk.col.w > 0.5f;
    float ndl = dot(n, sDir);
    if (!ds && ndl < -0.15f) {
        o.pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
        o.local = 0.0f; o.qLoc = 0.0f; o.clipA = 0.0f; o.clipB = 0.0f; o.st_fl = 0.0f;
        return o;
    }
    static const float2 corners[6] = {
        float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
        float2(-1.0f, -1.0f), float2(1.0f, 1.0f), float2(-1.0f, 1.0f)
    };
    float2 c = corners[vid];
    float st1 = pk.p_st.w;
    float st2 = pk.t1_st2.w;
    float r1 = st1 * 1.45f;
    float r2 = st2 * 1.45f;
    float3 t1 = pk.t1_st2.xyz;
    float3 t2 = cross(n, t1);
    float3 qLoc = t1 * (c.x * r1) + t2 * (c.y * r2);
    float3 wp = pk.p_st.xyz + qLoc;
    float3 rel = wp - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_flags.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    o.pos = float4(sx, sy, sz, 1.0f);
    o.local = c;
    o.qLoc = qLoc;
    float4 cA = 0.0f;
    if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25f) {
        cA = float4(pk.clipA.xyz, dot(pk.clipA.xyz, pk.p_st.xyz) - pk.clipA.w);
    }
    float4 cB = 0.0f;
    if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25f) {
        cB = float4(pk.clipB.xyz, dot(pk.clipB.xyz, pk.p_st.xyz) - pk.clipB.w);
    }
    o.clipA = cA;
    o.clipB = cB;
    o.st_fl = float2(st1, shFwd_flags.w);
    return o;
}

void psPktShadow3(PktShOut3 fin) {
    if (dot(fin.local, fin.local) > 1.0f) discard;
    uint flags = uint(fin.st_fl.y + 0.5f);
    if ((flags & 2u) != 0u) {
        float slack = 0.02f * fin.st_fl.x;
        float la = length(fin.clipA.xyz);
        if (la > 0.5f) {
            float sd = (dot(fin.clipA.xyz, fin.qLoc) + fin.clipA.w) / la;
            if (sd > ((la > 1.5f) ? 0.0f : slack)) discard;
        }
        float lb = length(fin.clipB.xyz);
        if (lb > 0.5f) {
            float sd = (dot(fin.clipB.xyz, fin.qLoc) + fin.clipB.w) / lb;
            if (sd > ((lb > 1.5f) ? 0.0f : slack)) discard;
        }
    }
}

// ---- 3C: Shared Clear + 2-Pass Parallel Prefix Sum (exact port of SHADER_SPONZA_SCAN)
[numthreads(64, 1, 1)]
void csWaveClear(uint3 id : SV_DispatchThreadID) {
    uint totalSlots = dims_u.z * dims_u.w * 8u;
    if (id.x < totalSlots) gTileCountsUAV[id.x] = 0u;
    if (id.x == 0u) gVisCountUAV[0] = 0u;
}

groupshared uint shWaveScan[256];

[numthreads(256, 1, 1)]
void csWaveScanBlock(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims_u.z * dims_u.w * 8u;
    uint i0 = wid.x * 1024u + tid * 4u;
    uint v0 = (i0 < N) ? gTileCountsUAV[i0] : 0u;
    uint v1 = (i0 + 1u < N) ? gTileCountsUAV[i0 + 1u] : 0u;
    uint v2 = (i0 + 2u < N) ? gTileCountsUAV[i0 + 2u] : 0u;
    uint v3 = (i0 + 3u < N) ? gTileCountsUAV[i0 + 3u] : 0u;
    shWaveScan[tid] = v0 + v1 + v2 + v3;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint val = (tid >= off) ? shWaveScan[tid - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        shWaveScan[tid] += val;
        GroupMemoryBarrierWithGroupSync();
    }
    uint excl = (tid > 0u) ? shWaveScan[tid - 1u] : 0u;
    if (i0 < N)      { gTileOffsetsUAV[i0]      = excl;                gTileCursorsUAV[i0]      = excl; }
    if (i0 + 1u < N) { gTileOffsetsUAV[i0 + 1u] = excl + v0;           gTileCursorsUAV[i0 + 1u] = excl + v0; }
    if (i0 + 2u < N) { gTileOffsetsUAV[i0 + 2u] = excl + v0 + v1;      gTileCursorsUAV[i0 + 2u] = excl + v0 + v1; }
    if (i0 + 3u < N) { gTileOffsetsUAV[i0 + 3u] = excl + v0 + v1 + v2; gTileCursorsUAV[i0 + 3u] = excl + v0 + v1 + v2; }
    if (tid == 255u) { gBlockSumsUAV[wid.x] = shWaveScan[255]; }
}

[numthreads(256, 1, 1)]
void csWaveScanTop(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims_u.z * dims_u.w * 8u;
    uint nBlocks = (N + 1023u) / 1024u;
    uint b0 = tid * 2u; uint b1 = b0 + 1u;
    uint s0 = (b0 < nBlocks) ? gBlockSumsUAV[b0] : 0u;
    uint s1 = (b1 < nBlocks) ? gBlockSumsUAV[b1] : 0u;
    shWaveScan[tid] = s0 + s1;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint val = (tid >= off) ? shWaveScan[tid - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        shWaveScan[tid] += val;
        GroupMemoryBarrierWithGroupSync();
    }
    uint excl = (tid > 0u) ? shWaveScan[tid - 1u] : 0u;
    if (b0 < nBlocks) gBlockSumsUAV[b0] = excl;
    if (b1 < nBlocks) gBlockSumsUAV[b1] = excl + s0;
    if (tid == 255u) {
        gTileOffsetsUAV[N] = shWaveScan[255];
        gStatsUAV[1] = shWaveScan[255]; // total binned tile refs
    }
}

[numthreads(256, 1, 1)]
void csWaveScanAdd(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = dims_u.z * dims_u.w * 8u;
    uint add = gBlockSumsUAV[wid.x];
    uint i0 = wid.x * 1024u + tid * 4u;
    if (i0 < N)      { gTileOffsetsUAV[i0]      += add; gTileCursorsUAV[i0]      += add; }
    if (i0 + 1u < N) { gTileOffsetsUAV[i0 + 1u] += add; gTileCursorsUAV[i0 + 1u] += add; }
    if (i0 + 2u < N) { gTileOffsetsUAV[i0 + 2u] += add; gTileCursorsUAV[i0 + 2u] += add; }
    if (i0 + 3u < N) { gTileOffsetsUAV[i0 + 3u] += add; gTileCursorsUAV[i0 + 3u] += add; }
}

[numthreads(64, 1, 1)]
void csWaveBin(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    uint visCnt = gVisCountSRV[0];
    if (vid >= visCnt) return;
    uint4 b = gProjBoundsSRV[vid];
    uint tx0 = b.x & 0xffffu; uint tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xffffu; uint ty1 = b.y >> 16u;
    uint bkt = b.z;
    uint tilesX = dims_u.z;
    uint maxRefs = counts_u.y;
    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint slot = (row + tx) * 8u + bkt;
            uint outIdx;
            InterlockedAdd(gTileCursorsUAV[slot], 1u, outIdx);
            if (outIdx < maxRefs) gTilePktsUAV[outIdx] = vid;
        }
    }
}

// ---- 3D: Nearest-Disc Point Splatting Direct Baseline (tile_pkt_direct on the exact same 347,305 packets)
bool clipRejectB2W(float3 qLoc, float4 clipA, float4 clipB, float rad) {
    float slack = 0.02f * rad;
    float la = length(clipA.xyz);
    if (la > 0.5f) {
        float sd = (dot(clipA.xyz, qLoc) + clipA.w) / la;
        if (sd > ((la > 1.5f) ? 0.0f : slack)) return true;
    }
    float lb = length(clipB.xyz);
    if (lb > 0.5f) {
        float sd = (dot(clipB.xyz, qLoc) + clipB.w) / lb;
        if (sd > ((lb > 1.5f) ? 0.0f : slack)) return true;
    }
    return false;
}

float4 projectDiscBoundsB2W(float3 c, float3 a1, float3 a2, float tanX, float tanY) {
    float rx = sqrt(a1.x * a1.x + a2.x * a2.x);
    float ry = sqrt(a1.y * a1.y + a2.y * a2.y);
    float rz = sqrt(a1.z * a1.z + a2.z * a2.z);
    float zNear = max(c.z - rz, camUp_near.w + 0.02f);
    float invX = 1.0f / (zNear * tanX);
    float invY = 1.0f / (zNear * tanY);
    float x0 = (c.x - rx) * invX, x1 = (c.x + rx) * invX;
    float y0 = (c.y - ry) * invY, y1 = (c.y + ry) * invY;
    float zFar = c.z + rz;
    float invXf = 1.0f / (zFar * tanX), invYf = 1.0f / (zFar * tanY);
    x0 = min(x0, (c.x - rx) * invXf); x1 = max(x1, (c.x + rx) * invXf);
    y0 = min(y0, (c.y - ry) * invYf); y1 = max(y1, (c.y + ry) * invYf);
    return float4(x0, x1, y0, y1);
}

[numthreads(64, 1, 1)]
void csTileProjectDirect(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    if (gid >= counts_u.x) return;
    PacketB2 pk = gBench2PktsSRV[gid];
    float3 wp = pk.p_st1.xyz;
    float3 wn = pk.n_st2.xyz;
    float st1 = pk.p_st1.w;
    float st2 = pk.n_st2.w;
    float3 t1w = pk.t1_ds.xyz;
    bool ds = pk.t1_ds.w > 0.5f;
    float discMul = wave_cfg.w;
    float3 rel = wp - camPos_tanX.xyz;
    float cz = dot(rel, camFwd_far.xyz);
    float rMax = discMul * max(st1, st2);
    if (cz <= camUp_near.w + 0.02f || cz - rMax >= camFwd_far.w) return;
    if (ds && dot(wn, rel) > 0.0f) wn = -wn;
    if (!ds && dot(wn, rel) > rMax + 0.25f * length(rel)) return;
    float cx = dot(rel, camRight_tanY.xyz);
    float cy = dot(rel, camUp_near.xyz);
    float3 t2w = cross(wn, t1w);
    float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
    float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
    float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z);
    float4 ndc = projectDiscBoundsB2W(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
    if (ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f) return;
    float W = view_dims.x, H = view_dims.y;
    int px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
    int px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
    int py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims_u.y) - 1);
    int py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims_u.y) - 1);
    uint tx0 = uint(px0) >> 4u; uint tx1 = uint(px1) >> 4u;
    uint ty0 = uint(py0) >> 4u; uint ty1 = uint(py1) >> 4u;
    float zNear = max(cz - rz, 0.15f);
    uint bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));
    uint vid;
    InterlockedAdd(gVisCountUAV[0], 1u, vid);
    gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, gid);
    uint tilesX = dims_u.z;
    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            InterlockedAdd(gTileCountsUAV[(row + tx) * 8u + bkt], 1u);
        }
    }
}

[numthreads(64, 1, 1)]
void csTileBinDirect(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    if (vid >= gVisCountSRV[0]) return;
    uint4 b = gProjBoundsSRV[vid];
    uint tx0 = b.x & 0xffffu; uint tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xffffu; uint ty1 = b.y >> 16u;
    uint bkt = b.z, gid = b.w;
    uint tilesX = dims_u.z, maxRefs = counts_u.y;
    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint outIdx;
            InterlockedAdd(gTileCursorsUAV[(row + tx) * 8u + bkt], 1u, outIdx);
            if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
        }
    }
}

struct CompactPktSh3 {
    float4 p_st1;
    float4 n_st2;
    float4 t1_ds;
    float4 clipA;
    float4 clipB;
    uint   gid;
    uint3  pad;
};
groupshared CompactPktSh3 shPkt3[64];
groupshared uint shTileDone3;

[numthreads(16, 16, 1)]
void csTileResolveDirect(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = wid.xy * 16u + lid2.xy;
    bool inBounds = (px.x < dims_u.x && px.y < dims_u.y);
    float2 uv = (float2(px) + 0.5f) / view_dims.xy;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 ro = camPos_tanX.xyz;
    float3 rd = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
    float cosRayFwd = max(dot(rd, camFwd_far.xyz), 0.1f);
    uint tileId = wid.y * dims_u.z + wid.x;
    uint maxRefs = counts_u.y;
    float discMul2 = wave_cfg.w * wave_cfg.w;
    float bestT = camFwd_far.w;
    uint bestGid = 0xFFFFFFFFu;

    for (uint b = 0u; b < 8u; b++) {
        uint slot = tileId * 8u + b;
        uint bStart = min(gTileOffsetsSRV[slot], maxRefs);
        uint bEnd = min(gTileOffsetsSRV[slot + 1u], maxRefs);
        uint bCount = (bEnd > bStart) ? (bEnd - bStart) : 0u;
        if (bCount == 0u) continue;
        if (b > 0u) {
            float bMinZ = 0.80f * exp2(float(b) * (5.0f / 8.0f));
            bool laneDone = (!inBounds) || (bestGid != 0xFFFFFFFFu && bestT * cosRayFwd < bMinZ);
            bool waveDone = WaveActiveAllTrue(laneDone);
            if (lid == 0u) shTileDone3 = 1u;
            GroupMemoryBarrierWithGroupSync();
            if (WaveIsFirstLane() && !waveDone) InterlockedAnd(shTileDone3, 0u);
            GroupMemoryBarrierWithGroupSync();
            if (shTileDone3 != 0u) break;
        }
        for (uint base = 0u; base < bCount; base += 64u) {
            uint cnt = min(64u, bCount - base);
            if (lid < cnt) {
                uint gid = gTilePktsSRV[bStart + base + lid];
                PacketB2 pk = gBench2PktsSRV[gid];
                CompactPktSh3 c;
                c.p_st1 = pk.p_st1; c.n_st2 = pk.n_st2; c.t1_ds = pk.t1_ds;
                c.clipA = pk.clipA; c.clipB = pk.clipB; c.gid = gid; c.pad = uint3(0, 0, 0);
                shPkt3[lid] = c;
            }
            GroupMemoryBarrierWithGroupSync();
            if (inBounds) {
                for (uint k = 0u; k < cnt; k++) {
                    CompactPktSh3 pk = shPkt3[k];
                    float3 wn = pk.n_st2.xyz;
                    if (pk.t1_ds.w > 0.5f && dot(wn, pk.p_st1.xyz - ro) > 0.0f) wn = -wn;
                    float dn = dot(rd, wn);
                    if (dn >= -0.004f) continue;
                    float t = dot(pk.p_st1.xyz - ro, wn) / dn;
                    if (t <= camUp_near.w || t >= bestT) continue;
                    float3 dv = ro + rd * t - pk.p_st1.xyz;
                    float du = dot(dv, pk.t1_ds.xyz);
                    float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                    float invSt1 = 1.0f / max(pk.p_st1.w, 1e-4f);
                    float invSt2 = 1.0f / max(pk.n_st2.w, 1e-4f);
                    if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) continue;
                    if (clipRejectB2W(dv, pk.clipA, pk.clipB, pk.p_st1.w)) continue;
                    bestT = t;
                    bestGid = pk.gid;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (!inBounds) return;
    if (bestGid == 0xFFFFFFFFu) {
        float3 bg = skyColW(rd) * 1.15f;
        gOutColorUAV[px] = float4(pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f), 1.0f);
        gOutDepthUAV[px] = 80.0f;
        return;
    }
    float3 hp = ro + rd * bestT;
    PacketB2 pk = gBench2PktsSRV[bestGid];
    float3 n = pk.n_st2.xyz;
    if (dot(n, rd) > 0.0f) n = -n;
    float3 baseCol = gWavePkts[bestGid].col.rgb;
    int layer = int(floor(pk.col_tex.w + 0.5f));
    if (env_cfg.y > 0.5f && layer >= 0) {
        float3 dp = hp - pk.p_st1.xyz;
        float u = clamp(pk.uvU.w + dot(dp, pk.uvU.xyz), pk.uvLim.x, pk.uvLim.z);
        float vv = clamp(pk.uvV.w + dot(dp, pk.uvV.xyz), pk.uvLim.y, pk.uvLim.w);
        float lod = log2(max(max(length(pk.uvU.xyz), length(pk.uvV.xyz)) * bestT * env_cfg.z, 1.0f));
        float4 tx = gAtlas.SampleLevel(gLinearSmp, float3(u, vv, float(layer)), lod);
        if (tx.a >= 0.42f) baseCol = pow(max(tx.rgb, 0.0f), 2.2f) * pk.col_tex.rgb;
    }
    float3 mapped = shadeDirectOnlyW(hp, n, rd, baseCol, float2(px), bestT);
    gOutColorUAV[px] = float4(mapped, 1.0f);
    gOutDepthUAV[px] = bestT;
}

// ---- 3E: Real Wave-Blended Packet Pipeline (wave_pkt: exact native HLSL port of csProject + csMainDB)
#ifdef WAVE_FP16

[numthreads(64, 1, 1)]
void csWaveProject(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    if (gid >= counts_u.x) return;
    WavePacketRaw pk = gWavePkts[gid];
    float3 wp = pk.p_st.xyz;
    float3 wn = pk.n_sn.xyz;
    float st = pk.p_st.w;
    float st2 = pk.t1_st2.w;
    float3 t1w = pk.t1_st2.xyz;
    float sn = pk.n_sn.w;
    bool ds = pk.col.w > 0.5f;

    float3 rel = wp - camPos_tanX.xyz;
    float cz = dot(rel, camFwd_far.xyz);
    float rMax = max(wave_cfg.z * st, 3.0f * sn);
    if (cz <= camUp_near.w + 0.05f || cz - rMax >= camFwd_far.w) return;
    if (ds && dot(wn, rel) > 0.0f) wn = -wn;
    if (!ds && dot(wn, rel) > rMax + 0.35f * length(rel)) return;

    float cx = dot(rel, camRight_tanY.xyz);
    float cy = dot(rel, camUp_near.xyz);
    float3 t2w = cross(wn, t1w);
    float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (wave_cfg.z * st);
    float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (wave_cfg.z * st2);
    float3 a3c = float3(dot(wn,  camRight_tanY.xyz), dot(wn,  camUp_near.xyz), dot(wn,  camFwd_far.xyz)) * (3.0f * sn);
    float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
    float czSafe = max(cz, rz + 0.08f);
    float4 ndc = anisoEllipsoidBoundsW(float3(cx, cy, czSafe), a1c, a2c, a3c, camPos_tanX.w, camRight_tanY.w);
    if (ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f) return;

    float W = view_dims.x, H = view_dims.y;
    int px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
    int px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
    int py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims_u.y) - 1);
    int py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims_u.y) - 1);
    uint tx0 = uint(px0) >> 4u; uint tx1 = uint(px1) >> 4u;
    uint ty0 = uint(py0) >> 4u; uint ty1 = uint(py1) >> 4u;
    uint tilesX = dims_u.z;

    float rCut2 = max(7.5f * st * st, 9.5f * sn * sn);
    float zCull = cz - max(sqrt(rCut2), wave_cfg.w * max(st, st2)) - 0.40f;

    uint vid;
    InterlockedAdd(gVisCountUAV[0], 1u, vid);

    float16_t4 cA = (float16_t4)0.0h;
    if (dot(pk.clipA.xyz, pk.clipA.xyz) > 0.25f) {
        cA = float16_t4((float16_t3)pk.clipA.xyz, (float16_t)(dot(pk.clipA.xyz, wp) - pk.clipA.w));
    }
    float16_t4 cB = (float16_t4)0.0h;
    if (dot(pk.clipB.xyz, pk.clipB.xyz) > 0.25f) {
        cB = float16_t4((float16_t3)pk.clipB.xyz, (float16_t)(dot(pk.clipB.xyz, wp) - pk.clipB.w));
    }

    WaveProjEval16 pe;
    pe.p_ph = float4(wp, pk.attr.x);
    pe.n_rc2 = float16_t4((float16_t3)wn, (float16_t)rCut2);
    pe.inv_a_s = float16_t4((float16_t)(1.0f / max(st, 1e-4f)), (float16_t)(1.0f / max(sn, 1e-4f)), (float16_t)pk.attr.y, (float16_t)pk.attr.z);
    pe.col_fl = float16_t4((float16_t3)pk.col.rgb, (float16_t)(ds ? 1.0f : 0.0f));
    pe.gi_pad = float16_t4((float16_t)0.0h, (float16_t)0.0h, (float16_t)0.0h, (float16_t)pk.attr.w);
    gWaveEvalUAV[vid] = pe;

    WaveProjClip16 pc;
    pc.clipA = cA;
    pc.clipB = cB;
    pc.t1_inv2 = float16_t4((float16_t3)t1w, (float16_t)(1.0f / max(st2, 1e-4f)));
    pc.st_ds = float16_t2((float16_t)st, (float16_t)(ds ? 1.0f : 0.0f));
    pc.srcIdx = gid;
    gWaveClipUAV[vid] = pc;

    float zNear = max(cz - rz, 0.15f);
    uint bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));
    gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, asuint(zCull));

    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint slot = (row + tx) * 8u + bkt;
            InterlockedAdd(gTileCountsUAV[slot], 1u);
        }
    }
}

static const uint WAVE_BATCH = 64u;
groupshared WaveProjEval16 shWaveEval[64];
groupshared WaveProjClip16 shWaveClip[64];
groupshared uint shWaveAnyHit;
groupshared uint shWaveAnyOpen;
groupshared uint shWaveNeedR2;
groupshared uint shWaveMinT;
groupshared uint shWaveMaxT;
groupshared uint shWaveSlabCnt;
groupshared uint shWaveSlabVid[256];

struct WaveEvalRes {
    float4 a;
    float3 n;
    float3 c;
    float3 bestP;
    uint   bestSrc;
};

float bktMinZW(uint b) {
    return (b == 0u) ? 0.0f : (0.80f * exp2(float(b) * (5.0f / 8.0f)) * 0.999f);
}

bool clipRejectW16(float3 qLoc, float16_t4 cA, float16_t4 cB, float rad) {
    float16_t la2 = dot(cA.xyz, cA.xyz);
    if (la2 > (float16_t)0.25h) {
        float4 ca = float4(cA);
        float la = sqrt(float(la2));
        if ((dot(ca.xyz, qLoc) + ca.w) / la > ((la > 1.5f) ? 0.0f : (0.02f * rad))) return true;
    }
    float16_t lb2 = dot(cB.xyz, cB.xyz);
    if (lb2 > (float16_t)0.25h) {
        float4 cb = float4(cB);
        float lb = sqrt(float(lb2));
        if ((dot(cb.xyz, qLoc) + cb.w) / lb > ((lb > 1.5f) ? 0.0f : (0.02f * rad))) return true;
    }
    return false;
}

WaveEvalRes evalWaveSumAt(
    float3 p, bool hasHit, float3 n0,
    uint tStart, uint tCount, bool cachedInShared, bool useSlab, uint lid
) {
    float re = 0.0f, im = 0.0f, grown = 0.0f, env = 0.0f;
    float3 nSum = 0.0f, cSum = 0.0f;
    float bestW = -1.0f; float3 bestP = 0.0f; uint bestSrc = 0xffffffffu;
    float gateCos = opt_cfg.z;
    uint maxRefs = counts_u.y;
    bool uvOn = env_cfg.y > 0.5f;
    bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;

    for (uint base = 0u; base < tCount; base += WAVE_BATCH) {
        uint cnt = min(WAVE_BATCH, tCount - base);
        if (!cachedInShared) {
            if (lid < cnt) {
                uint vid = useSlab ? shWaveSlabVid[base + lid] : gTilePktsSRV[min(tStart + base + lid, maxRefs - 1u)];
                shWaveEval[lid] = gWaveEvalSRV[vid];
                shWaveClip[lid] = gWaveClipSRV[vid];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (hasHit) {
            for (uint k = 0u; k < cnt; k++) {
                WaveProjEval16 pk = shWaveEval[k];
                float3 q = p - pk.p_ph.xyz;
                float d2 = dot(q, q);
                if (d2 > float(pk.n_rc2.w)) continue;
                WaveProjClip16 cl = shWaveClip[k];
                if (useClip && clipRejectW16(q, cl.clipA, cl.clipB, float(cl.st_ds.x))) continue;
                float3 wn = float3(pk.n_rc2.xyz);
                float dn = dot(q, wn);
                float du = dot(q, float3(cl.t1_inv2.xyz));
                float dv2 = max(d2 - dn * dn - du * du, 0.0f);
                float invSt1 = float(pk.inv_a_s.x);
                float invSt2 = float(cl.t1_inv2.w);
                float invSn = float(pk.inv_a_s.y);
                float ut = (du * du) * (invSt1 * invSt1 * 0.5f) + dv2 * (invSt2 * invSt2 * 0.5f);
                float un = (dn * dn) * (invSn * invSn * 0.5f);
                float arg = -(ut + un);
                if (arg < -11.5f) continue;
                float w = float(pk.inv_a_s.z) * exp(arg);
                if (w < 1e-5f) continue;
                if (gateCos > -1.0f && dot(wn, n0) < gateCos) { env += w; continue; }
                float kLoc = invSn * 1.55f;
                float ph = kLoc * dn;
                re += w * cos(ph); im += w * sin(ph);
                grown += w; env += w;
                nSum += w * wn;
                cSum += w * float3(pk.col_fl.rgb);
                if (uvOn && w > bestW) {
                    bestW = w; bestP = pk.p_ph.xyz; bestSrc = cl.srcIdx;
                }
            }
        }
        if (!cachedInShared) { GroupMemoryBarrierWithGroupSync(); }
    }
    WaveEvalRes r;
    r.a = float4(re, im, grown, env);
    r.n = nSum;
    r.c = cSum;
    r.bestP = bestP;
    r.bestSrc = bestSrc;
    return r;
}

// Exact native HLSL port of resonant/sponza-shaders.js SHADER_SPONZA_RESOLVE_DB (csMainDB)
[numthreads(16, 16, 1)]
void csWaveResolve(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = wid.xy * 16u + lid2.xy;
    uint W = dims_u.x, H = dims_u.y;
    bool inBounds = (px.x < W && px.y < H);
    uint maxRefs = counts_u.y;
    uint tileBase = (wid.y * dims_u.z + wid.x) * 8u;

    if (lid == 0u) {
        shWaveAnyHit = 0u;
        shWaveNeedR2 = 0u;
        shWaveMinT = 0x7f7fffffu;
        shWaveMaxT = 0u;
        shWaveSlabCnt = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint tStartAll = min(gTileOffsetsSRV[tileBase], maxRefs);
    uint tEndAll = min(gTileOffsetsSRV[tileBase + 8u], maxRefs);
    uint tCountAll = (tEndAll > tStartAll) ? (tEndAll - tStartAll) : 0u;

    float3 ro = camPos_tanX.xyz;
    float2 uv = (float2(px) + 0.5f) / view_dims.xy;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 rd = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
    float cosRay = dot(rd, camFwd_far.xyz);
    float3 bg = skyColW(rd) * 1.15f;

    if (tCountAll == 0u) {
        if (inBounds) {
            float3 mapped = pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f);
            gOutColorUAV[px] = float4(mapped, 1.0f);
            gOutDepthUAV[px] = 80.0f;
        }
        return;
    }

    float t0 = 1e9f, z0 = 1e9f; bool hit0 = false; float3 n0 = float3(0.0f, 1.0f, 0.0f); float k0 = wave_cfg.x;
    float discMul2 = wave_cfg.w * wave_cfg.w;
    float visFace = max(0.004f, 0.35f * test_cfg.y);
    bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;
    bool tileSmall = (tCountAll <= WAVE_BATCH);
    uint stopBkt = 8u;

    if (tileSmall) {
        if (lid < tCountAll) {
            uint vid = gTilePktsSRV[min(tStartAll + lid, maxRefs - 1u)];
            shWaveEval[lid] = gWaveEvalSRV[vid];
            shWaveClip[lid] = gWaveClipSRV[vid];
        }
        GroupMemoryBarrierWithGroupSync();
        if (inBounds) {
            for (uint b = 0u; b < 8u; b++) {
                if (b > 0u && z0 < bktMinZW(b)) break;
                uint k0b = min(gTileOffsetsSRV[tileBase + b], maxRefs) - tStartAll;
                uint k1b = min(gTileOffsetsSRV[tileBase + b + 1u], maxRefs) - tStartAll;
                for (uint k = k0b; k < k1b; k++) {
                    WaveProjEval16 pk = shWaveEval[k];
                    float3 wn = float3(pk.n_rc2.xyz);
                    float dn = dot(rd, wn);
                    if (dn >= -visFace) continue;
                    float t = dot(pk.p_ph.xyz - ro, wn) / dn;
                    if (t <= camUp_near.w || t >= t0) continue;
                    float3 dv = ro + rd * t - pk.p_ph.xyz;
                    WaveProjClip16 cl = shWaveClip[k];
                    float du = dot(dv, float3(cl.t1_inv2.xyz));
                    float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                    float invSt1 = float(pk.inv_a_s.x);
                    float invSt2 = float(cl.t1_inv2.w);
                    if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) continue;
                    if (useClip && clipRejectW16(dv, cl.clipA, cl.clipB, float(cl.st_ds.x))) continue;
                    t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = float(pk.inv_a_s.y) * 1.55f;
                }
            }
        }
    } else {
        for (uint b = 0u; b < 8u; b++) {
            uint bStart = min(gTileOffsetsSRV[tileBase + b], maxRefs);
            uint bEnd = min(gTileOffsetsSRV[tileBase + b + 1u], maxRefs);
            if (bEnd <= bStart) continue;
            float bmZ = bktMinZW(b);
            if (b > 0u) {
                if (lid == 0u) shWaveAnyOpen = 0u;
                GroupMemoryBarrierWithGroupSync();
                if (inBounds && z0 >= bmZ) InterlockedOr(shWaveAnyOpen, 1u);
                GroupMemoryBarrierWithGroupSync();
                if (shWaveAnyOpen == 0u) { stopBkt = b; break; }
            }
            uint bCnt = bEnd - bStart;
            for (uint base = 0u; base < bCnt; base += WAVE_BATCH) {
                uint cnt = min(WAVE_BATCH, bCnt - base);
                if (lid < cnt) {
                    uint vid = gTilePktsSRV[min(bStart + base + lid, maxRefs - 1u)];
                    shWaveEval[lid] = gWaveEvalSRV[vid];
                    shWaveClip[lid] = gWaveClipSRV[vid];
                }
                GroupMemoryBarrierWithGroupSync();
                if (inBounds && z0 >= bmZ) {
                    for (uint k = 0u; k < cnt; k++) {
                        WaveProjEval16 pk = shWaveEval[k];
                        float3 wn = float3(pk.n_rc2.xyz);
                        float dn = dot(rd, wn);
                        if (dn >= -visFace) continue;
                        float t = dot(pk.p_ph.xyz - ro, wn) / dn;
                        if (t <= camUp_near.w || t >= t0) continue;
                        float3 dv = ro + rd * t - pk.p_ph.xyz;
                        WaveProjClip16 cl = shWaveClip[k];
                        float du = dot(dv, float3(cl.t1_inv2.xyz));
                        float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                        float invSt1 = float(pk.inv_a_s.x);
                        float invSt2 = float(cl.t1_inv2.w);
                        if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) continue;
                        if (useClip && clipRejectW16(dv, cl.clipA, cl.clipB, float(cl.st_ds.x))) continue;
                        t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = float(pk.inv_a_s.y) * 1.55f;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    if (inBounds && hit0) {
        InterlockedOr(shWaveAnyHit, 1u);
        uint tb = asuint(t0);
        InterlockedMin(shWaveMinT, tb);
        InterlockedMax(shWaveMaxT, tb);
    }
    GroupMemoryBarrierWithGroupSync();

    if (shWaveAnyHit == 0u) {
        if (inBounds) {
            float3 mapped = pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f);
            gOutColorUAV[px] = float4(mapped, 1.0f);
            gOutDepthUAV[px] = 80.0f;
        }
        return;
    }

    float tileMinT = asfloat(shWaveMinT);
    float tileMaxT = asfloat(shWaveMaxT);

    bool effCached = tileSmall;
    uint effCount = tCountAll;
    bool useSlab = false;
    if (!tileSmall) {
        float K = wave_cfg.x;
        float maxShift = 12.6f / K;
        uint evalEndB = stopBkt;
        for (uint b = stopBkt; b < 8u; b++) {
            if (bktMinZW(b) <= tileMaxT + 1.6f) { evalEndB = b + 1u; } else { break; }
        }
        uint scanEnd = min(gTileOffsetsSRV[tileBase + evalEndB], maxRefs);
        uint scanCount = (scanEnd > tStartAll) ? (scanEnd - tStartAll) : 0u;
        effCount = scanCount;
        if (scanCount <= WAVE_BATCH) {
            if (lid < scanCount) {
                uint vid = gTilePktsSRV[min(tStartAll + lid, maxRefs - 1u)];
                shWaveEval[lid] = gWaveEvalSRV[vid];
                shWaveClip[lid] = gWaveClipSRV[vid];
            }
            GroupMemoryBarrierWithGroupSync();
            effCached = true;
        } else {
            for (uint off = lid; off < scanCount; off += 256u) {
                uint vid = gTilePktsSRV[min(tStartAll + off, maxRefs - 1u)];
                WaveProjEval16 pk = gWaveEvalSRV[vid];
                float rCut = sqrt(float(pk.n_rc2.w));
                float d = length(pk.p_ph.xyz - ro);
                float pad = rCut + maxShift;
                if (d + pad >= tileMinT && d - pad <= tileMaxT) {
                    uint s;
                    InterlockedAdd(shWaveSlabCnt, 1u, s);
                    if (s < 256u) shWaveSlabVid[s] = vid;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            uint slabCnt = shWaveSlabCnt;
            if (slabCnt <= 256u) {
                useSlab = true;
                effCount = slabCnt;
                if (slabCnt <= WAVE_BATCH) {
                    if (lid < slabCnt) {
                        uint vid = shWaveSlabVid[lid];
                        shWaveEval[lid] = gWaveEvalSRV[vid];
                        shWaveClip[lid] = gWaveClipSRV[vid];
                    }
                    GroupMemoryBarrierWithGroupSync();
                    effCached = true;
                }
            }
        }
    }

    // Round 1 complex wave sum + phase step + Newton pullback
    WaveEvalRes s1 = evalWaveSumAt(ro + rd * t0, inBounds && hit0, n0, tStartAll, effCount, effCached, useSlab, lid);
    float t1 = t0; bool ok1 = false; bool conv = false;
    if (inBounds && hit0) {
        float4 A = s1.a; float3 B = s1.n;
        float norm = A.w / max(A.z, 1e-20f);
        float len1 = length(A.xy); float str1 = len1 * norm; float th1 = atan2(A.y, A.x);
        float3 n1 = normalize(B + 1e-12f);
        ok1 = (A.z > 1e-5f) && (dot(rd, n1) <= -0.25f * test_cfg.y);
        float slope = min(dot(rd, B) / max(len1, 1e-20f), -test_cfg.w);
        float lim = 3.14159f / k0 / max(-slope, 0.25f);
        t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
        conv = ok1 && (str1 >= test_cfg.x) && (abs(th1) <= 0.18f) && (dot(rd, n1) <= -max(test_cfg.y * 1.4f, 0.08f));
        if (ok1 && !conv) InterlockedOr(shWaveNeedR2, 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    // Round 2 complex wave sum (only if any pixel in tile has not converged)
    WaveEvalRes s2 = s1;
    if (shWaveNeedR2 != 0u) {
        WaveEvalRes s2n = evalWaveSumAt(ro + rd * t1, inBounds && ok1 && !conv, n0, tStartAll, effCount, effCached, useSlab, lid);
        if (!conv && s2n.a.z > 1e-5f) s2 = s2n;
    }

    if (!inBounds) return;

    float3 mappedOut = pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f);
    float tFinal = 80.0f;
    if (ok1) {
        float4 A2 = s2.a; float3 B2 = s2.n;
        float len2 = length(A2.xy); float th2 = atan2(A2.y, A2.x);
        float3 n2 = normalize(B2 + 1e-12f);
        bool ok = (A2.z > 1e-5f) && (dot(rd, n2) <= -test_cfg.y * 0.25f);
        if (ok) {
            float slope2 = min(dot(rd, B2) / max(len2, 1e-20f), -test_cfg.w);
            float lim2 = 3.14159f / k0 / max(-slope2, 0.25f);
            float t = conv ? t1 : (t1 - clamp((th2 / k0) / slope2, -lim2, lim2));
            float3 pHit = ro + rd * t;
            float3 n = (dot(n2, rd) > 0.0f) ? -n2 : n2;
            float3 baseCol = s2.c / max(A2.z, 1e-20f);
            if (env_cfg.y > 0.5f && s2.bestSrc != 0xffffffffu) {
                WavePktUv uvr = gWaveUv[s2.bestSrc];
                if (uvr.tx.x > -0.5f) {
                    float3 qf = pHit - s2.bestP;
                    float2 uvRaw = float2(uvr.tu.w + dot(uvr.tu.xyz, qf), uvr.tv.w + dot(uvr.tv.xyz, qf));
                    float2 uvC = clamp(uvRaw, uvr.uvLim.xy, uvr.uvLim.zw);
                    float distP = length(pHit - ro);
                    float lod = log2(max(max(length(uvr.tu.xyz), length(uvr.tv.xyz)) * distP * env_cfg.z, 1.0f));
                    float4 texel = gAtlas.SampleLevel(gLinearSmp, float3(uvC, float(int(uvr.tx.x + 0.5f))), lod);
                    if (texel.a >= 0.42f) {
                        baseCol = pow(max(texel.rgb, 0.0f), 2.2f) * uvr.tx.yzw;
                    }
                }
            }
            mappedOut = shadeDirectOnlyW(pHit, n, rd, baseCol, float2(px), t);
            tFinal = t;
        }
    }
    gOutColorUAV[px] = float4(mappedOut, 1.0f);
    gOutDepthUAV[px] = tFinal;
}

#endif // WAVE_FP16
#endif // BENCH3
