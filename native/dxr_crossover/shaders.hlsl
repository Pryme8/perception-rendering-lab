// Native RTX 5080 DirectX 12 DXR 1.1 + HLSL SM 6.6 Crossover & Hybrid Suite Shaders
// Compiled with dxc.exe -O3 -WX under -D TEST12 or -D TEST3

cbuffer CrossoverCB : register(b0) {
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
    float4 probeInv_discMul; // xyz = pInv (48,24,36 / span), w = discMul
    float4 fineInv_alpha;    // xyz = fInv (128,64,96 / span), w = blendAlpha
    float4 misc0;            // x = numBreaches, y = numDynBoxes, z = dynModeFlag, w = unused
    uint4  dims;             // x = W, y = H, z = tilesX, w = tilesY
    uint4  counts;           // x = nEvalSurfels, y = nBitSurfels, z = nPackets, w = maxTileRefs
    uint4  passCfg;          // x = frameIdx/passIdx, y = totalPasses/bounceOn, z = mode/useShadowMap, w = flags/nOpaque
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

struct DynBoxGPU {
    float4 center_pad; // xyz = center, w = bounding radius
    float4 ax_hx;      // xyz = unit axis X, w = half-extent X
    float4 ay_hy;      // xyz = unit axis Y, w = half-extent Y
    float4 az_hz;      // xyz = unit axis Z, w = half-extent Z
    float4 alb_pad;    // rgb = linear albedo, w = active
    float4 aabbMin;
    float4 aabbMax;
};

struct MicroPacket {
    float3 p;
    uint   framePacked; // [10:0] oct11X, [21:11] oct11Y, [31:22] tangentAngle10
    uint   axesHalf;    // [15:0] fp16(st1), [31:16] fp16(st2)
    uint   colPacked;   // RGB9E5 averaged triangle albedo
};

#ifdef TEST12
RaytracingAccelerationStructure gTlas               : register(t0);
StructuredBuffer<TriData>       gTris               : register(t1);
Texture2DArray<float4>          gAtlas              : register(t2);
StructuredBuffer<EvalSurfel>    gEvalSurfels        : register(t3);
StructuredBuffer<uint2>         gChunkGeomBases     : register(t4);
StructuredBuffer<float4>        gDynEdits           : register(t5);
StructuredBuffer<uint64_t>      gBitFineLive64      : register(t6);
StructuredBuffer<uint64_t>      gBitFineStatic64    : register(t7);
StructuredBuffer<uint>          gBitCoarse32        : register(t8);
StructuredBuffer<uint>          gBitBrickBase       : register(t9);
StructuredBuffer<uint>          gOccCellRange       : register(t10);
StructuredBuffer<uint2>         gBitSurfGeom        : register(t11);
StructuredBuffer<uint>          gBitSurfCell        : register(t12);
StructuredBuffer<uint>          gBitSurfRadSRV      : register(t13);
StructuredBuffer<uint2>         gProbeGridSRV       : register(t14);
Texture2D<float>                gShadowMap          : register(t15);
StructuredBuffer<uint>          gGiAuxSRV           : register(t16);
StructuredBuffer<DynBoxGPU>     gDynBoxes           : register(t17);
StructuredBuffer<uint64_t>      gDynFine64SRV       : register(t18);
StructuredBuffer<uint>          gDynCoarse32SRV     : register(t19);
StructuredBuffer<uint>          gDynBrickObjMaskSRV : register(t20);
StructuredBuffer<uint>          gDynBoxRadSRV       : register(t21);

RWStructuredBuffer<float4>      gGiIrradOut         : register(u0);
RWStructuredBuffer<float4>      gPtAccum            : register(u1);
RWStructuredBuffer<uint>        gBitSurfRadUAV      : register(u2);
RWStructuredBuffer<uint2>       gProbeGridUAV       : register(u3);
RWStructuredBuffer<uint64_t>    gBitFineLive64UAV   : register(u4);
RWStructuredBuffer<uint>        gBitCoarse32UAV     : register(u5);
RWStructuredBuffer<uint64_t>    gDynFine64UAV       : register(u6);
RWStructuredBuffer<uint>        gDynCoarse32UAV     : register(u7);
RWStructuredBuffer<uint>        gDynBrickObjMaskUAV : register(u8);
RWStructuredBuffer<uint>        gDynBoxRadUAV       : register(u9);
#endif

#ifdef TEST3
StructuredBuffer<MicroPacket>   gMicroPkts          : register(t0);
StructuredBuffer<uint>          gTileOffsetsSRV     : register(t1);
StructuredBuffer<uint>          gTilePktsSRV        : register(t2);
StructuredBuffer<uint64_t>      gVisBufSRV          : register(t3);
StructuredBuffer<uint>          gLargePktIdsSRV     : register(t4);
StructuredBuffer<uint4>         gProjBoundsSRV      : register(t5);
StructuredBuffer<uint>          gVisCountSRV        : register(t6);

RWStructuredBuffer<uint64_t>    gVisBufUAV          : register(u0);
RWTexture2D<float4>             gOutColorUAV        : register(u1);
RWTexture2D<float>              gOutDepthUAV        : register(u2);
RWStructuredBuffer<uint>        gTileCountsUAV      : register(u3);
RWStructuredBuffer<uint>        gTileOffsetsUAV     : register(u4);
RWStructuredBuffer<uint>        gTileCursorsUAV     : register(u5);
RWStructuredBuffer<uint>        gTilePktsUAV        : register(u6);
RWStructuredBuffer<uint>        gBlockSumsUAV       : register(u7);
RWStructuredBuffer<uint4>       gProjBoundsUAV      : register(u8);
RWStructuredBuffer<uint>        gVisCountUAV        : register(u9);
RWStructuredBuffer<uint>        gLargePktIdsUAV     : register(u10);
RWStructuredBuffer<uint>        gStatsUAV           : register(u11);
#endif

SamplerState           gLinearSmp : register(s0);
SamplerComparisonState gShadowSmp : register(s1);

// ============================================================ Shared Math & Packing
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

// ============================================================ TEST 1 & TEST 2 SHADERS
#ifdef TEST12

bool isInAnyBreach(float3 p, uint nBreaches) {
    for (uint i = 0u; i < nBreaches; i++) {
        float4 sp = gDynEdits[i];
        float3 d = p - sp.xyz;
        if (dot(d, d) < sp.w * sp.w) return true;
    }
    return false;
}

// Returns exit distance along ray (ro + rd*t) if point hp = ro + rd*tHit is inside any breach sphere; else -1.0
float breachExitT(float3 ro, float3 rd, float3 hp, uint nBreaches) {
    for (uint i = 0u; i < nBreaches; i++) {
        float4 sp = gDynEdits[i];
        float3 d = hp - sp.xyz;
        if (dot(d, d) < sp.w * sp.w) {
            float3 oc = ro - sp.xyz;
            float b = dot(oc, rd);
            float c = dot(oc, oc) - sp.w * sp.w;
            float disc = max(b * b - c, 0.0f);
            return -b + sqrt(disc);
        }
    }
    return -1.0f;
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

// Exact Ray-OBB intersection for dynamic matter in the 96 KB dynamic brick bitfield
bool intersectDynBox(DynBoxGPU b, float3 ro, float3 rd, float tMin, float tMax, out float tHit, out uint faceId) {
    tHit = tMax;
    faceId = 0u;
    float3 rel = ro - b.center_pad.xyz;
    float3 oL = float3(dot(rel, b.ax_hx.xyz), dot(rel, b.ay_hy.xyz), dot(rel, b.az_hz.xyz));
    float3 dL = float3(dot(rd,  b.ax_hx.xyz), dot(rd,  b.ay_hy.xyz), dot(rd,  b.az_hz.xyz));
    float3 h  = float3(b.ax_hx.w, b.ay_hy.w, b.az_hz.w);

    float t0 = tMin, t1 = tMax;
    int enterAxis = -1;
    float enterSign = 1.0f;

    [unroll]
    for (int a = 0; a < 3; a++) {
        float da = (a == 0) ? dL.x : ((a == 1) ? dL.y : dL.z);
        float oa = (a == 0) ? oL.x : ((a == 1) ? oL.y : oL.z);
        float ha = (a == 0) ? h.x  : ((a == 1) ? h.y  : h.z);
        if (abs(da) < 1e-6f) {
            if (oa < -ha || oa > ha) return false;
        } else {
            float inv = 1.0f / da;
            float ta = (-ha - oa) * inv;
            float tb = ( ha - oa) * inv;
            float sgn = -1.0f;
            if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; sgn = 1.0f; }
            if (ta > t0) { t0 = ta; enterAxis = a; enterSign = sgn; }
            if (tb < t1) t1 = tb;
            if (t0 > t1) return false;
        }
    }
    if (enterAxis < 0 || t0 < tMin || t0 >= tMax) return false;
    tHit = t0;
    faceId = uint(enterAxis * 2 + ((enterSign > 0.0f) ? 0 : 1));
    return true;
}

// Fast 2-level DDA through 1.5 KB gDynCoarse32 + 96 KB gDynFine64 + 48 KB gDynBrickObjMask for Test 2 dynamic blocks!
bool traceDynBitfieldHit(float3 ro, float3 rd, float tMin, float tMax, out float outT, out float3 outRad) {
    outT = tMax;
    outRad = 0.0f;
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(cDim) * cCellSz;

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
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, tMin));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return false;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);
    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);

    float tCur = tEnter;
    float bestT = tExit;
    bool hit = false;
    uint testedMask = 0u;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);
        uint cWord = gDynCoarse32SRV[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            // O(1) branchless 64-bit 3-axis bitmask rejection against the 96 KB dynamic brick bitfield (gDynFine64SRV)
            int3 fBase = cCell * 4;
            int3 lIn  = clamp(int3(floor((ro + rd * (tCur + 1e-4f) - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
            int3 lOut = clamp(int3(floor((ro + rd * max(tCellExit - 1e-4f, tCur) - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
            uint3 lo = uint3(min(lIn, lOut));
            uint3 hi = uint3(max(lIn, lOut));
            uint nibX = ((1u << (hi.x - lo.x + 1u)) - 1u) << lo.x;
            uint64_t mX = uint64_t(nibX) * 0x1111111111111111ull;
            uint y16 = ((1u << ((hi.y - lo.y + 1u) * 4u)) - 1u) << (lo.y * 4u);
            uint64_t mY = uint64_t(y16) * 0x0001000100010001ull;
            uint64_t mZ = (hi.z - lo.z == 3u) ? 0xFFFFFFFFFFFFFFFFull : (((1ull << ((hi.z - lo.z + 1u) * 16u)) - 1ull) << (lo.z * 16u));
            if ((gDynFine64SRV[bId] & mX & mY & mZ) != 0ull) {
                uint objMask = gDynBrickObjMaskSRV[bId] & (~testedMask);
                while (objMask != 0u) {
                    uint bi = firstbitlow(objMask);
                    objMask &= (objMask - 1u);
                    testedMask |= (1u << bi);
                    float th;
                    uint fid;
                    if (intersectDynBox(gDynBoxes[bi], ro, rd, tMin, bestT, th, fid)) {
                        bestT = th;
                        outRad = unpackRGB9E5(gDynBoxRadSRV[bi * 6u + fid]);
                        hit = true;
                    }
                }
                if (hit && bestT <= tCellExit + 0.001f) break;
            }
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
    outT = bestT;
    return hit;
}

bool traceDynBitfieldShadow(float3 ro, float3 rd, float tMax) {
    float tHit;
    float3 rad;
    return traceDynBitfieldHit(ro, rd, 0.02f, tMax, tHit, rad);
}

// Fast shadow ray against live static 96 KB bitfield (only invoked for the <2% of surfels whose static shadow-map occluder was breached!)
bool traceStaticBitShadow(float3 ro, float3 rd, float tMax) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 fDim = int3(128, 64, 96);
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(fDim) * cellSz;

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
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.02f));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return false;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);
    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);
    float3 fTDelta = abs(cellSz * invD);
    float tCur = tEnter;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);
        uint cWord = gBitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            uint64_t liveMask = gBitFineLive64[bId];
            if (liveMask != 0ull) {
                uint64_t staticMask = gBitFineStatic64[bId];
                uint bBase = gBitBrickBase[bId];
                int3 fBase = cCell * 4;
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    if (((liveMask >> bit) & 1ull) != 0ull) {
                        int3 fCell = fBase + lCell;
                        float3 voxelMin = gMin + float3(fCell) * cellSz;
                        float3 cellMin = voxelMin - 0.012f;
                        float3 cellMax = voxelMin + cellSz + 0.012f;
                        uint mLo = uint(staticMask);
                        uint rnk = (bit < 32u) ? countbits(mLo & ((1u << bit) - 1u)) : (countbits(mLo) + countbits(uint(staticMask >> 32) & ((1u << (bit - 32u)) - 1u)));
                        uint packed = gOccCellRange[bBase + rnk];
                        uint start = packed >> 4u;
                        uint cnt = packed & 15u;
                        for (uint q = start; q < start + cnt; q++) {
                            UnpackedBitSurf us = unpackBitSurf(gBitSurfGeom[q]);
                            float dn = dot(rd, us.nor);
                            if (abs(dn) < 1e-4f) continue;
                            float3 sp = voxelMin + us.localFrac * cellSz;
                            float t = dot(sp - ro, us.nor) / dn;
                            if (t <= 0.05f || t >= tExit) continue;
                            float3 hp = ro + rd * t;
                            if (any(hp < cellMin) || any(hp > cellMax)) continue;
                            float3 dv = hp - sp;
                            if (dot(dv, dv) <= us.rad * us.rad) return true;
                        }
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (tFNext >= tCellExit) break;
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
        }
        if (tCellExit >= tExit) break;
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
    return false;
}

// 100% Static Shadow Map + Dynamic Breach Awareness (0.000 ms shadow-map re-render per frame!)
float sampleSunShadow1TapBreachAware(float3 p, float3 n, uint nBreaches) {
    float3 rel = (p + n * 0.04f) - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_skyB.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    if (abs(sx) > 0.99f || abs(sy) > 0.99f || sz <= 0.0f || sz >= 1.0f) return 1.0f;
    float2 uv = float2(sx * 0.5f + 0.5f, 0.5f - sy * 0.5f);
    float zRef = saturate(sz - sunCol_bias.w);
    float vis = gShadowMap.SampleCmpLevelZero(gShadowSmp, uv, zRef);
    if (vis < 0.99f && nBreaches > 0u) {
        int2 texel = clamp(int2(uv * shUp_shRes.w), int2(0, 0), int2(int(shUp_shRes.w) - 1, int(shUp_shRes.w) - 1));
        float smZ = gShadowMap.Load(int3(texel, 0));
        if (smZ < zRef) {
            float3 pOcc = shOrigin_halfE.xyz
                        + shRight_dSpan.xyz * (sx * halfE)
                        + shUp_shRes.xyz    * (sy * halfE)
                        + shFwd_skyB.xyz    * ((smZ - 0.5f) * 2.0f * shRight_dSpan.w);
            if (isInAnyBreach(pOcc, nBreaches)) {
                vis = traceStaticBitShadow(p + n * 0.05f, sunDir_int.xyz, 45.0f) ? 0.0f : 1.0f;
            }
        }
    }
    return vis;
}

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

uint lookupTriIndex(uint instId, uint geomIdx, uint primIdx) {
    uint2 gb = gChunkGeomBases[instId];
    return ((geomIdx == 0u) ? gb.x : gb.y) + primIdx;
}

bool traceDxrShadow(float3 ro, float3 rd, float tMax, bool checkBreaches, uint nBreaches) {
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    RayDesc r;
    r.Origin = ro;
    r.Direction = rd;
    r.TMin = 0.015f;
    r.TMax = tMax;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instId = q.CandidateInstanceID();
            if (checkBreaches && instId == 0u) {
                float3 hp = ro + rd * q.CandidateTriangleRayT();
                if (isInAnyBreach(hp, nBreaches)) continue;
            }
            uint triIdx = lookupTriIndex(instId, q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
            if (evalTriAlphaPass(triIdx, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float3 genGiRayDir(uint surfelIdx, uint rayIdx, uint raysPerSurfel, uint frameIdx, float3 normal) {
    uint gx, gy;
    float invGx, invGy;
    if (raysPerSurfel == 8u) {
        gx = rayIdx & 3u; gy = rayIdx >> 2u;
        invGx = 0.25f; invGy = 0.5f;
    } else if (raysPerSurfel == 16u) {
        gx = rayIdx & 3u; gy = rayIdx >> 2u;
        invGx = 0.25f; invGy = 0.25f;
    } else if (raysPerSurfel == 32u) {
        gx = rayIdx & 7u; gy = rayIdx >> 3u;
        invGx = 0.125f; invGy = 0.25f;
    } else if (raysPerSurfel == 64u) {
        gx = rayIdx & 7u; gy = rayIdx >> 3u;
        invGx = 0.125f; invGy = 0.125f;
    } else if (raysPerSurfel == 128u) {
        gx = rayIdx & 15u; gy = rayIdx >> 4u;
        invGx = 0.0625f; invGy = 0.125f;
    } else {
        gx = rayIdx & 15u; gy = rayIdx >> 4u;
        invGx = 0.0625f; invGy = 0.0625f;
    }
    float h0 = hashU32(surfelIdx * 1973u + rayIdx * 26699u + 17u);
    float h1 = hashU32(surfelIdx * 7919u + rayIdx * 104729u + 31u);
    float j0 = frac(h0 + float(frameIdx) * 0.754877666f);
    float j1 = frac(h1 + float(frameIdx) * 0.569840291f);
    float u1 = clamp((float(gy) + j0) * invGy, 0.001f, 0.999f);
    float phi = 6.2831853f * frac((float(gx) + j1) * invGx + float(frameIdx) * 0.61803399f);
    return sampleHemi(normal, u1, phi);
}

float3 waveReduce8(float3 v, uint lane) {
    v += WaveReadLaneAt(v, lane ^ 1u);
    v += WaveReadLaneAt(v, lane ^ 2u);
    v += WaveReadLaneAt(v, lane ^ 4u);
    return v;
}

float3 waveReduce16(float3 v, uint lane) {
    v += WaveReadLaneAt(v, lane ^ 1u);
    v += WaveReadLaneAt(v, lane ^ 2u);
    v += WaveReadLaneAt(v, lane ^ 4u);
    v += WaveReadLaneAt(v, lane ^ 8u);
    return v;
}

// ---- Direct Sun visibility classification (identifies shadowed interior surfels)
[numthreads(64, 1, 1)]
void csDirectSun(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= counts.x) return;
    EvalSurfel s = gEvalSurfels[i];
    uint nBreaches = uint(misc0.x + 0.5f);
    if (nBreaches > 0u && isInAnyBreach(s.p_r.xyz, nBreaches)) {
        gPtAccum[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }
    float ndl = max(dot(s.n_ds.xyz, sunDir_int.xyz), 0.0f);
    float vis = 0.0f;
    if (ndl > 0.0f) {
        bool occ = traceDxrShadow(s.p_r.xyz + s.n_ds.xyz * 0.04f, sunDir_int.xyz, 45.0f, nBreaches > 0u, nBreaches);
        vis = occ ? 0.0f : 1.0f;
    }
    gPtAccum[i] = float4(sunCol_bias.rgb * (sunDir_int.w * ndl * vis), vis);
}

// ---- 512-spp 4-bounce DXR Hardware-RT Path-Traced Ground Truth (static OR dynamic 32-object scene!)
[numthreads(32, 1, 1)]
void csPtGt512(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    uint passIdx = passCfg.x;
    uint totalPasses = max(passCfg.y, 1u);
    uint nBreaches = uint(misc0.x + 0.5f);
    bool checkBreach = (misc0.z > 0.5f) && (nBreaches > 0u);
    if (i >= counts.x) return;

    EvalSurfel s = gEvalSurfels[i];
    bool breached = checkBreach && isInAnyBreach(s.p_r.xyz, nBreaches);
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
                    uint instId = q.CandidateInstanceID();
                    if (checkBreach && instId == 0u) {
                        float3 chp = ro + rd * q.CandidateTriangleRayT();
                        if (isInAnyBreach(chp, nBreaches)) continue;
                    }
                    uint cTri = lookupTriIndex(instId, q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
                    if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }

            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
                pathIrrad += throughput * evalSky(rd) * shFwd_skyB.w;
                break;
            }
            uint triIdx = lookupTriIndex(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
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

            float ndl = max(dot(hn, sunDir_int.xyz), 0.0f);
            if (ndl > 0.0f) {
                if (!traceDxrShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f, checkBreach, nBreaches)) {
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

// ---- 48x24x36 Directional Probe Grid Bake
[numthreads(64, 1, 1)]
void csProbeBake(uint3 id : SV_DispatchThreadID) {
    const int3 pDim = int3(48, 24, 36);
    const int3 gDim = int3(32, 16, 24);
    const uint G_CELLS = 32u * 16u * 24u;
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

// ---- Test 1: Multi-Edit Dynamic 96 KB Bitfield Update (k = 0..64 simultaneous edits)
[numthreads(32, 1, 1)]
void csBitUpdateDynMulti(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
        uint nEdits = uint(misc0.x + 0.5f);

        if (nEdits > 0u && liveMask != 0ull) {
            for (uint e = 0u; e < nEdits && liveMask != 0ull; e++) {
                float4 sp = gDynEdits[e];
                float3 cl = clamp(sp.xyz, bMin, bMax);
                float3 dBox = sp.xyz - cl;
                if (dot(dBox, dBox) <= sp.w * sp.w) {
                    float distB = length(bCenter - sp.xyz);
                    if (distB + bHalfDiag < sp.w) {
                        liveMask = 0ull;
                    } else {
                        float rInner = max(sp.w - vHalfDiag, 0.0f);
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
                            float3 dv = vc - sp.xyz;
                            if (dot(dv, dv) < rInner2) {
                                liveMask &= ~(1ull << bit);
                            }
                        }
                    }
                }
            }
        }

        gBitFineLive64UAV[bId] = liveMask;
        if (liveMask != 0ull) occBit = 1u << lid.x;
    }

    uint coarseWord = WaveActiveBitOr(occBit);
    if (lid.x == 0u && wid.x < 384u) {
        gBitCoarse32UAV[wid.x] = coarseWord;
    }
}

// ---- Test 2: 32 Live Dynamic Objects Update (8 wall breaches carved from static + 24 tumbling OBBs injected into 96 KB dynamic bitfield)
[numthreads(32, 1, 1)]
void csBitUpdateDyn32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint bId = wid.x * 32u + lid.x;
    uint combOccBit = 0u;
    uint dynOccBit = 0u;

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

        // 1. Carve 8 wall breaches from static occupancy
        uint64_t liveMask = gBitFineStatic64[bId];
        uint nBreaches = uint(misc0.x + 0.5f);
        if (nBreaches > 0u && liveMask != 0ull) {
            for (uint e = 0u; e < nBreaches && liveMask != 0ull; e++) {
                float4 sp = gDynEdits[e];
                float3 cl = clamp(sp.xyz, bMin, bMax);
                float3 dBox = sp.xyz - cl;
                if (dot(dBox, dBox) <= sp.w * sp.w) {
                    float distB = length(bCenter - sp.xyz);
                    if (distB + bHalfDiag < sp.w) {
                        liveMask = 0ull;
                    } else {
                        float rInner = max(sp.w - vHalfDiag, 0.0f);
                        float rInner2 = rInner * rInner;
                        uint64_t remBits = liveMask;
                        while (remBits != 0ull) {
                            uint lo32 = uint(remBits);
                            uint bit = (lo32 != 0u) ? firstbitlow(lo32) : (32u + firstbitlow(uint(remBits >> 32)));
                            remBits &= (remBits - 1ull);
                            uint lx = bit & 3u, ly = (bit >> 2u) & 3u, lz = (bit >> 4u) & 3u;
                            float3 vc = bMin + (float3(lx, ly, lz) + 0.5f) * cellSz;
                            float3 dv = vc - sp.xyz;
                            if (dot(dv, dv) < rInner2) liveMask &= ~(1ull << bit);
                        }
                    }
                }
            }
        }

        // 2. Inject 24 live tumbling OBBs into the 96 KB dynamic brick bitfield + brick object bitmask
        uint64_t dynMask = 0ull;
        uint objMask = 0u;
        uint nBoxes = uint(misc0.y + 0.5f);
        for (uint bi = 0u; bi < nBoxes; bi++) {
            DynBoxGPU bx = gDynBoxes[bi];
            if (any(bMax < bx.aabbMin.xyz) || any(bMin > bx.aabbMax.xyz)) continue;
            // Brick overlaps OBB AABB: test 4x4x4 voxel centers against OBB
            float3 hExp = float3(bx.ax_hx.w, bx.ay_hy.w, bx.az_hz.w) + vHalfDiag;
            bool anySet = false;
            for (uint lz = 0u; lz < 4u; lz++) {
                for (uint ly = 0u; ly < 4u; ly++) {
                    for (uint lx = 0u; lx < 4u; lx++) {
                        float3 vc = bMin + (float3(lx, ly, lz) + 0.5f) * cellSz - bx.center_pad.xyz;
                        float3 loc = float3(dot(vc, bx.ax_hx.xyz), dot(vc, bx.ay_hy.xyz), dot(vc, bx.az_hz.xyz));
                        if (all(abs(loc) <= hExp)) {
                            uint bit = (lz << 4u) | (ly << 2u) | lx;
                            dynMask |= (1ull << bit);
                            anySet = true;
                        }
                    }
                }
            }
            if (anySet) objMask |= (1u << bi);
        }

        gBitFineLive64UAV[bId] = liveMask;
        gDynFine64UAV[bId] = dynMask;
        gDynBrickObjMaskUAV[bId] = objMask;
        if ((liveMask | dynMask) != 0ull) combOccBit = 1u << lid.x;
        if (dynMask != 0ull) dynOccBit = 1u << lid.x;
    }

    uint combWord = WaveActiveBitOr(combOccBit);
    uint dynWord  = WaveActiveBitOr(dynOccBit);
    if (lid.x == 0u && wid.x < 384u) {
        gBitCoarse32UAV[wid.x] = combWord;
        gDynCoarse32UAV[wid.x] = dynWord;
    }
}

// ---- Relight all static bit-surfels (ZERO RT cores; Test 2 also checks dynamic-bitfield sun occlusion!)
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

    float3 n = us.nor;
    float3 alb = us.alb;
    float ndlSun = max(dot(n, sunDir_int.xyz), 0.0f);
    float3 dirIrr = 0.0f;
    if (ndlSun > 0.0f) {
        uint nBreaches = uint(misc0.x + 0.5f);
        float vis = (passCfg.z != 0u) ? sampleSunShadow1TapBreachAware(p, n, nBreaches) : 1.0f;
        // In Test 2 (misc0.y > 0), also test dynamic OBB shadows through the 96 KB dynamic bitfield!
        if (vis > 0.01f && misc0.y > 0.5f) {
            if (traceDynBitfieldShadow(p + n * 0.04f, sunDir_int.xyz, 45.0f)) vis = 0.0f;
        }
        dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndlSun * vis);
    }
    float3 indIrr = (passCfg.y != 0u) ? sampleProbeGrid(p, n) : 0.0f;
    float3 rad = alb * dirIrr + min(alb, 0.94f) * indIrr;
    gBitSurfRadUAV[q] = packRGB9E5(rad);
}

// ---- Relight the 24 x 6 = 144 faces of the 24 dynamic OBBs (4 parallel shadow-tap threads/face -> 4x lower latency!)
[numthreads(64, 1, 1)]
void csDynObjRelight(uint3 id : SV_DispatchThreadID) {
    uint nBoxes = uint(misc0.y + 0.5f);
    uint nFaces = nBoxes * 6u;
    uint tid = id.x;
    uint faceIdx = tid >> 2u;
    uint tapIdx = tid & 3u;
    bool alive = faceIdx < nFaces;

    float vis = 0.0f;
    float ndl = 0.0f;
    float3 faceCtr = 0.0f;
    float3 fn = float3(0.0f, 1.0f, 0.0f);
    float3 alb = 0.0f;

    if (alive) {
        uint bi = faceIdx / 6u;
        uint fi = faceIdx - bi * 6u;
        DynBoxGPU b = gDynBoxes[bi];
        alb = b.alb_pad.rgb;

        float3 ax = b.ax_hx.xyz, ay = b.ay_hy.xyz, az = b.az_hz.xyz;
        float  hx = b.ax_hx.w,   hy = b.ay_hy.w,   hz = b.az_hz.w;

        float3 tu, tv;
        float fh, fu, fv;
        if (fi == 0u)      { fn =  ax; fh = hx; tu = ay; fu = hy; tv = az; fv = hz; }
        else if (fi == 1u) { fn = -ax; fh = hx; tu = ay; fu = hy; tv = az; fv = hz; }
        else if (fi == 2u) { fn =  ay; fh = hy; tu = ax; fu = hx; tv = az; fv = hz; }
        else if (fi == 3u) { fn = -ay; fh = hy; tu = ax; fu = hx; tv = az; fv = hz; }
        else if (fi == 4u) { fn =  az; fh = hz; tu = ax; fu = hx; tv = ay; fv = hy; }
        else               { fn = -az; fh = hz; tu = ax; fu = hx; tv = ay; fv = hy; }

        faceCtr = b.center_pad.xyz + fn * fh;
        ndl = max(dot(fn, sunDir_int.xyz), 0.0f);
        static const float2 taps[4] = {
            float2(-0.45f, -0.45f), float2(0.45f, -0.45f), float2(-0.45f, 0.45f), float2(0.45f, 0.45f)
        };
        if (ndl > 0.0f) {
            uint nBreaches = uint(misc0.x + 0.5f);
            float3 sp = faceCtr + tu * (taps[tapIdx].x * fu) + tv * (taps[tapIdx].y * fv);
            vis = sampleSunShadow1TapBreachAware(sp, fn, nBreaches);
            if (vis > 0.01f && traceDynBitfieldShadow(sp + fn * 0.05f, sunDir_int.xyz, 45.0f)) vis = 0.0f;
        }
    }

    // 4-lane wave reduction across the 4 shadow taps of each face
    uint lane = WaveGetLaneIndex();
    vis += WaveReadLaneAt(vis, lane ^ 1u);
    vis += WaveReadLaneAt(vis, lane ^ 2u);

    if (alive && tapIdx == 0u) {
        float3 dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl * (vis * 0.25f));
        float3 indIrr = (passCfg.y != 0u) ? sampleProbeGrid(faceCtr, fn) : 0.0f;
        float3 rad = alb * dirIrr + min(alb, 0.94f) * indIrr;
        gDynBoxRadUAV[faceIdx] = packRGB9E5(rad);
    }
}

// ---- Test 1: DXR 1-Bounce + Probe GI (Works identically for Monolithic 1-BLAS AND Chunked 64-BLAS via gChunkGeomBases!)
float3 traceDxr1BounceGiRay(float3 kp, float3 kn, float3 rd) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = kp + kn * 0.04f;
    ray.Direction = rd;
    ray.TMin = 0.015f;
    ray.TMax = 45.0f;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint cTri = lookupTriIndex(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
            if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return evalSky(rd) * shFwd_skyB.w;
    }
    uint triIdx = lookupTriIndex(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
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
        if (!traceDxrShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f, false, 0u)) {
            dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl);
        }
    }
    float3 prevInd = (passCfg.y != 0u) ? sampleProbeGrid(hp, hn) : 0.0f;
    return alb * dirIrr + min(alb, 0.94f) * prevInd;
}

[numthreads(32, 1, 1)]
void csDxrGi8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
        contrib = traceDxr1BounceGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
    }
    float3 sum8 = waveReduce8(contrib, lid.x);
    if (r == 0u && alive) {
        float3 sampleIrr = sum8 * (1.0f / 8.0f);
        float4 prev = gGiIrradOut[i];
        float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
        gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
    }
}

[numthreads(32, 1, 1)]
void csDxrGi32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    float3 contrib = 0.0f;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
        contrib = traceDxr1BounceGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        float3 sampleIrr = sum32 * (1.0f / 32.0f);
        float4 prev = gGiIrradOut[i];
        float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
        gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
    }
}

// 2D-safe ray-budget sweep shader for DXR (raysPerSurfel in {8, 16, 32, 64, 128, 256} -> 58k..1.87M rays/dispatch)
// Linearizes 2D dispatch (min(groups, 65535), ceil(groups/65535), 1) so DX12's 65,535-group limit is never violated!
[numthreads(32, 1, 1)]
void csDxrGiSweep(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint grp = wid.y * 65535u + wid.x;
    uint rps = max(passCfg.z, 8u);
    if (rps == 8u) {
        uint sub = lid.x >> 3u;
        uint r = lid.x & 7u;
        uint i = grp * 4u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxr1BounceGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
        }
        float3 sum8 = waveReduce8(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum8 * (1.0f / 8.0f), 1.0f);
        }
    } else if (rps == 16u) {
        uint sub = lid.x >> 4u;
        uint r = lid.x & 15u;
        uint i = grp * 2u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 16u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxr1BounceGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
        }
        float3 sum16 = waveReduce16(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum16 * (1.0f / 16.0f), 1.0f);
        }
    } else {
        uint chunksPerSurfel = rps >> 5u;
        uint i = grp / chunksPerSurfel;
        uint ch = grp - i * chunksPerSurfel;
        uint r = ch * 32u + lid.x;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, rps, passCfg.x, s.n_ds.xyz);
            contrib = traceDxr1BounceGiRay(s.p_r.xyz, s.n_ds.xyz, dir);
        }
        float3 sum32 = WaveActiveSum(contrib);
        if (lid.x == 0u && alive) {
            float3 mean32 = sum32 * (1.0f / 32.0f);
            gPtAccum[grp] = float4(mean32, 1.0f);
            if (ch == 0u) gGiIrradOut[i] = float4(mean32, 1.0f);
        }
    }
}

// ---- Test 1: Fixed-Building Monolithic FAST_TRACE BLAS + Analytic Per-Hit Openings (0.000 ms BLAS rebuild!)
// Uses sponzaAllNonOpaqueBlas (same frozen building BLAS as Test 2 dxr_fixed_bldg_*) and tests nOpenings spheres
// inside the RayQuery candidate loop for BOTH primary GI rays AND direct-sun shadow rays.
// Geometry 0 is guaranteed opaque (227,327 tris, no alpha mask), so after passing the breach test it commits directly
// without fetching gChunkGeomBases / gTris; Geometry 1 (34,940 alpha-masked tris) evaluates evalTriAlphaPass.
bool traceDxrFixedOpeningsShadow(float3 ro, float3 rd, float tMax, uint nOpenings) {
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    RayDesc r;
    r.Origin = ro;
    r.Direction = rd;
    r.TMin = 0.015f;
    r.TMax = tMax;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (nOpenings > 0u) {
                float3 hp = ro + rd * q.CandidateTriangleRayT();
                if (isInAnyBreach(hp, nOpenings)) continue;
            }
            if (q.CandidateGeometryIndex() == 0u) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
            uint triIdx = lookupTriIndex(q.CandidateInstanceID(), 1u, q.CandidatePrimitiveIndex());
            if (evalTriAlphaPass(triIdx, q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
                return true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float3 traceDxrFixedOpeningsRay(float3 kp, float3 kn, float3 rd, uint nOpenings) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = kp + kn * 0.04f;
    ray.Direction = rd;
    ray.TMin = 0.015f;
    ray.TMax = 45.0f;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (nOpenings > 0u) {
                float3 chp = ray.Origin + rd * q.CandidateTriangleRayT();
                if (isInAnyBreach(chp, nOpenings)) continue;
            }
            if (q.CandidateGeometryIndex() == 0u) {
                q.CommitNonOpaqueTriangleHit();
            } else {
                uint cTri = lookupTriIndex(q.CandidateInstanceID(), 1u, q.CandidatePrimitiveIndex());
                if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return evalSky(rd) * shFwd_skyB.w;
    }
    uint triIdx = lookupTriIndex(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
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
        if (!traceDxrFixedOpeningsShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f, nOpenings)) {
            dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl);
        }
    }
    float3 prevInd = (passCfg.y != 0u) ? sampleProbeGrid(hp, hn) : 0.0f;
    return alb * dirIrr + min(alb, 0.94f) * prevInd;
}

[numthreads(32, 1, 1)]
void csDxrFixedOpenings8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    uint nOpenings = uint(misc0.x + 0.5f);
    float3 contrib = 0.0f;
    float3 sp = 0.0f;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        sp = s.p_r.xyz;
        // Trace ALL eval surfels (equal ray count vs bit_surfel_u32 across k=0..60); breached surfels marked w=-1 on writeout
        float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
        contrib = traceDxrFixedOpeningsRay(s.p_r.xyz, s.n_ds.xyz, dir, nOpenings);
    }
    float3 sum8 = waveReduce8(contrib, lid.x);
    if (r == 0u && alive) {
        if (nOpenings > 0u && isInAnyBreach(sp, nOpenings)) {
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
void csDxrFixedOpenings32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    uint nOpenings = uint(misc0.x + 0.5f);
    float3 contrib = 0.0f;
    float3 sp = 0.0f;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        sp = s.p_r.xyz;
        float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
        contrib = traceDxrFixedOpeningsRay(s.p_r.xyz, s.n_ds.xyz, dir, nOpenings);
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        if (nOpenings > 0u && isInAnyBreach(sp, nOpenings)) {
            gGiIrradOut[i] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        } else {
            float3 sampleIrr = sum32 * (1.0f / 32.0f);
            float4 prev = gGiIrradOut[i];
            float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
            gGiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
        }
    }
}

// 2D-safe ray-budget sweep shader for Fixed-Building + Analytic Per-Hit Openings (58k..1.87M rays/dispatch)
[numthreads(32, 1, 1)]
void csDxrFixedOpeningsSweep(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint grp = wid.y * 65535u + wid.x;
    uint rps = max(passCfg.z, 8u);
    uint nOpenings = uint(misc0.x + 0.5f);
    if (rps == 8u) {
        uint sub = lid.x >> 3u;
        uint r = lid.x & 7u;
        uint i = grp * 4u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrFixedOpeningsRay(s.p_r.xyz, s.n_ds.xyz, dir, nOpenings);
        }
        float3 sum8 = waveReduce8(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum8 * (1.0f / 8.0f), 1.0f);
        }
    } else if (rps == 16u) {
        uint sub = lid.x >> 4u;
        uint r = lid.x & 15u;
        uint i = grp * 2u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 16u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrFixedOpeningsRay(s.p_r.xyz, s.n_ds.xyz, dir, nOpenings);
        }
        float3 sum16 = waveReduce16(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum16 * (1.0f / 16.0f), 1.0f);
        }
    } else {
        uint chunksPerSurfel = rps >> 5u;
        uint i = grp / chunksPerSurfel;
        uint ch = grp - i * chunksPerSurfel;
        uint r = ch * 32u + lid.x;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, rps, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrFixedOpeningsRay(s.p_r.xyz, s.n_ds.xyz, dir, nOpenings);
        }
        float3 sum32 = WaveActiveSum(contrib);
        if (lid.x == 0u && alive) {
            float3 mean32 = sum32 * (1.0f / 32.0f);
            gPtAccum[grp] = float4(mean32, 1.0f);
            if (ch == 0u) gGiIrradOut[i] = float4(mean32, 1.0f);
        }
    }
}

// ---- Test 2 Method 1: Full DXR 2-Bounce Dynamic GI (Full triangle texture shading + DXR shadow at BOTH bounces!)
float3 traceDxrFull2BounceRay(uint surfelIdx, uint rayIdx, float3 kp, float3 kn, float3 rd, uint nBreaches, bool checkBreach) {
    float3 ro = kp + kn * 0.04f;
    float3 throughput = 1.0f;
    float3 accum = 0.0f;

    [unroll]
    for (uint b = 0u; b < 2u; b++) {
        RayQuery<RAY_FLAG_NONE> q;
        RayDesc ray;
        ray.Origin = ro;
        ray.Direction = rd;
        ray.TMin = 0.015f;
        ray.TMax = 45.0f;
        q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                uint instId = q.CandidateInstanceID();
                if (checkBreach && instId == 0u) {
                    float3 chp = ro + rd * q.CandidateTriangleRayT();
                    if (isInAnyBreach(chp, nBreaches)) continue;
                }
                uint cTri = lookupTriIndex(instId, q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
                if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            accum += throughput * evalSky(rd) * shFwd_skyB.w;
            break;
        }
        uint triIdx = lookupTriIndex(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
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

        float ndl = max(dot(hn, sunDir_int.xyz), 0.0f);
        if (ndl > 0.0f) {
            if (!traceDxrShadow(hp + hn * 0.04f, sunDir_int.xyz, 45.0f, checkBreach, nBreaches)) {
                accum += throughput * alb * sunCol_bias.rgb * (sunDir_int.w * ndl);
            }
        }

        throughput *= min(alb, 0.94f);
        if (b == 1u) {
            // Bounce 3+ tail from probe cache for fair multi-bounce energy conservation
            if (passCfg.y != 0u) accum += throughput * sampleProbeGrid(hp, hn);
        } else {
            uint bSeed = surfelIdx * 7919u + passCfg.x * 104729u + rayIdx * 26699u + 313u;
            float bu1 = clamp(hashU32(bSeed), 0.001f, 0.999f);
            float bphi = 6.2831853f * hashU32(bSeed ^ 0x517cc1b7u);
            ro = hp + hn * 0.04f;
            rd = sampleHemi(hn, bu1, bphi);
        }
    }
    return accum;
}

[numthreads(32, 1, 1)]
void csDxrFull2Bounce8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    uint nBreaches = uint(misc0.x + 0.5f);
    bool checkBreach = (misc0.z > 0.5f) && (nBreaches > 0u);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrFull2BounceRay(i, r, s.p_r.xyz, s.n_ds.xyz, dir, nBreaches, checkBreach);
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
void csDxrFull2Bounce32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    uint nBreaches = uint(misc0.x + 0.5f);
    bool checkBreach = (misc0.z > 0.5f) && (nBreaches > 0u);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceDxrFull2BounceRay(i, r, s.p_r.xyz, s.n_ds.xyz, dir, nBreaches, checkBreach);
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

// ---- Test 1 & Test 2 Method 2: Pure 96 KB 64-Bit Brick Bit-Surfel GI (ZERO RT Cores!)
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
            bestT = t;
            hasHit = true;
            bestRad = (dn > 0.0f) ? 0.0f : unpackRGB9E5(gBitSurfRadSRV[q]);
        }
    }
}

float3 traceBitSurfelU64(float3 kp, float3 kn, float3 rd, float tMax, bool hasDynBoxes) {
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
    bool hasEdits = (misc0.x > 0.5f);
    uint testedDynMask = 0u;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), bestT);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);

        uint cWord = gBitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            // Check dynamic matter in this brick (Test 2)
            if (hasDynBoxes) {
                uint objMask = gDynBrickObjMaskSRV[bId] & (~testedDynMask);
                while (objMask != 0u) {
                    uint bi = firstbitlow(objMask);
                    objMask &= (objMask - 1u);
                    testedDynMask |= (1u << bi);
                    float th;
                    uint fid;
                    if (intersectDynBox(gDynBoxes[bi], ro, rd, 0.015f, bestT, th, fid)) {
                        bestT = th;
                        bestRad = unpackRGB9E5(gDynBoxRadSRV[bi * 6u + fid]);
                        hasHit = true;
                    }
                }
            }

            uint64_t liveMask = gBitFineLive64[bId];
            if (liveMask != 0ull) {
                uint64_t staticMask = hasEdits ? gBitFineStatic64[bId] : liveMask;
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
    uint nBreaches = uint(misc0.x + 0.5f);
    bool hasDyn = (misc0.y > 0.5f);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (hasDyn && nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, hasDyn);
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
    uint nBreaches = uint(misc0.x + 0.5f);
    bool hasDyn = (misc0.y > 0.5f);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (hasDyn && nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, hasDyn);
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

// 2D-safe ray-budget sweep shader for 96 KB 64-bit Bit-Surfel GI (raysPerSurfel in {8, 16, 32, 64, 128, 256})
[numthreads(32, 1, 1)]
void csBitGiU64Sweep(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint grp = wid.y * 65535u + wid.x;
    uint rps = max(passCfg.z, 8u);
    bool hasDyn = (misc0.y > 0.5f);
    if (rps == 8u) {
        uint sub = lid.x >> 3u;
        uint r = lid.x & 7u;
        uint i = grp * 4u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, hasDyn);
        }
        float3 sum8 = waveReduce8(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum8 * (1.0f / 8.0f), 1.0f);
        }
    } else if (rps == 16u) {
        uint sub = lid.x >> 4u;
        uint r = lid.x & 15u;
        uint i = grp * 2u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, 16u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, hasDyn);
        }
        float3 sum16 = waveReduce16(contrib, lid.x);
        if (r == 0u && alive) {
            gGiIrradOut[i] = float4(sum16 * (1.0f / 16.0f), 1.0f);
        }
    } else {
        uint chunksPerSurfel = rps >> 5u;
        uint i = grp / chunksPerSurfel;
        uint ch = grp - i * chunksPerSurfel;
        uint r = ch * 32u + lid.x;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gEvalSurfels[i];
            float3 dir = genGiRayDir(i, r, rps, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, hasDyn);
        }
        float3 sum32 = WaveActiveSum(contrib);
        if (lid.x == 0u && alive) {
            float3 mean32 = sum32 * (1.0f / 32.0f);
            gPtAccum[grp] = float4(mean32, 1.0f);
            if (ch == 0u) gGiIrradOut[i] = float4(mean32, 1.0f);
        }
    }
}

// ---- Test 2 Method 3: HYBRID DXR 1st-Bounce (100% static 2-geom FAST_TRACE BLAS, 0.000 ms rebuild!)
//                      + 96 KB Dynamic Bitfield Intersector + O(1) 12 B RGB9E5 Multi-Bounce Radiance Lookup!
float3 lookupBitSurfelRadianceO1(float3 hp, float3 hn) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    const int3 fDim = int3(128, 64, 96);
    int3 fCell0 = clamp(int3(floor((hp - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));

    // Try exact voxel first, then +/- normal boundary neighbors against live bitfield (never returns breached/zeroed voxels!)
    [unroll]
    for (int attempt = 0; attempt < 3; attempt++) {
        int3 fc = fCell0;
        if (attempt == 1) fc = clamp(int3(floor((hp + hn * 0.07f - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
        else if (attempt == 2) fc = clamp(int3(floor((hp - hn * 0.07f - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
        if (attempt > 0 && all(fc == fCell0)) continue;
        uint bId = uint(((fc.z >> 2) * 16 + (fc.y >> 2)) * 32 + (fc.x >> 2));
        uint bit = uint(((fc.z & 3) << 4) | ((fc.y & 3) << 2) | (fc.x & 3));
        uint64_t lMask = gBitFineLive64[bId];
        if (((lMask >> bit) & 1ull) != 0ull) {
            uint64_t sMask = gBitFineStatic64[bId];
            uint occIdx = gBitBrickBase[bId] + bitRankU64(sMask, bit);
            uint packed = gOccCellRange[occIdx];
            uint start = packed >> 4u;
            uint cnt = packed & 15u;
            float bestScore = -2.0f;
            uint bestQ = start;
            for (uint q = start; q < start + cnt; q++) {
                UnpackedBitSurf us = unpackBitSurf(gBitSurfGeom[q]);
                float d = dot(us.nor, hn);
                if (d > bestScore) { bestScore = d; bestQ = q; }
            }
            if (bestScore > 0.15f) {
                return unpackRGB9E5(gBitSurfRadSRV[bestQ]);
            }
        }
    }
    return 0.45f * sampleProbeGrid(hp, hn);
}

float3 traceHybridDxr1BitMbRay(float3 kp, float3 kn, float3 rd, uint nBreaches) {
    float3 ro = kp + kn * 0.04f;
    float tCurMin = 0.015f;
    float tStatic = 45.0f;
    bool hasStaticHit = false;
    float3 staticHp = 0.0f;
    float3 staticHn = 0.0f;

    // 1. 100% Static FAST_TRACE OPAQUE DXR BLAS 1st-bounce (0.000 ms rebuild forever!).
    //    Only rays actually striking one of the 8 breach spheres (<2%) advance past the sphere exit!
    [loop]
    for (uint retry = 0u; retry < 3u; retry++) {
        RayQuery<RAY_FLAG_NONE> q;
        RayDesc ray;
        ray.Origin = ro;
        ray.Direction = rd;
        ray.TMin = tCurMin;
        ray.TMax = 45.0f;
        q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFF, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                uint cTri = lookupTriIndex(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
                if (evalTriAlphaPass(cTri, q.CandidateTriangleBarycentrics())) {
                    q.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) break;

        float tHit = q.CommittedRayT();
        float3 hp = ro + rd * tHit;
        if (nBreaches > 0u) {
            float tExit = breachExitT(ro, rd, hp, nBreaches);
            if (tExit > 0.0f) {
                tCurMin = max(tExit + 0.01f, tHit + 0.02f);
                if (tCurMin >= 45.0f) break;
                continue;
            }
        }

        uint triIdx = lookupTriIndex(q.CommittedInstanceID(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
        TriData tr = gTris[triIdx];
        float3 hn = tr.nor;
        bool isDs = (tr.flags & 1u) != 0u;
        if (dot(hn, rd) > 0.0f) {
            if (!isDs) {
                // Backface of opaque single-sided wall: absorbed
                tStatic = tHit;
                hasStaticHit = true;
                staticHp = hp;
                staticHn = 0.0f; // sentinel for backface absorption
                break;
            }
            hn = -hn;
        }
        tStatic = tHit;
        hasStaticHit = true;
        staticHp = hp;
        staticHn = hn;
        break;
    }

    // 2. Intersect 96 KB dynamic-matter brick bitfield along [0.015, tStatic] (0 BLAS rebuilds!)
    float tDyn;
    float3 dynRad;
    if (traceDynBitfieldHit(ro, rd, 0.015f, tStatic, tDyn, dynRad)) {
        return dynRad;
    }

    if (!hasStaticHit) {
        return evalSky(rd) * shFwd_skyB.w;
    }
    if (dot(staticHn, staticHn) < 0.25f) return 0.0f;

    // 3. O(1) pre-lit 12 B RGB9E5 multi-bounce radiance lookup at static hit point!
    //    Zero secondary DXR bounces, zero bounce texture fetches, zero shadow ray per bounce!
    return lookupBitSurfelRadianceO1(staticHp, staticHn);
}

[numthreads(32, 1, 1)]
void csHybridDxr1BitMb8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    uint nBreaches = uint(misc0.x + 0.5f);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceHybridDxr1BitMbRay(s.p_r.xyz, s.n_ds.xyz, dir, nBreaches);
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
void csHybridDxr1BitMb32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    uint nBreaches = uint(misc0.x + 0.5f);
    float3 contrib = 0.0f;
    bool breached = false;
    if (alive) {
        EvalSurfel s = gEvalSurfels[i];
        breached = (nBreaches > 0u) && isInAnyBreach(s.p_r.xyz, nBreaches);
        if (!breached) {
            float3 dir = genGiRayDir(i, r, 32u, passCfg.x, s.n_ds.xyz);
            contrib = traceHybridDxr1BitMbRay(s.p_r.xyz, s.n_ds.xyz, dir, nBreaches);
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

// ---- Shadow Map + Hybrid GI Visualization Render (render_hybrid_gi.png)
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
    uint nBreaches = uint(misc0.x + 0.5f);
    if (passCfg.w == 0u && nBreaches > 0u && isInAnyBreach(fin.wp, nBreaches)) discard;
    uint fl = uint(fin.uv_tex_fl.w + 0.5f);
    if ((fl & 2u) != 0u) {
        int layer = int(floor(fin.uv_tex_fl.z + 0.5f));
        if (layer >= 0) {
            float a = gAtlas.Sample(gLinearSmp, float3(fin.uv_tex_fl.xy, float(layer))).a;
            if (a < 0.42f) discard;
        }
    }
}

struct MainVertOut {
    float4 pos : SV_Position;
    float3 wp : TEXCOORD0;
    float3 wn : TEXCOORD1;
    float4 uv_tex_fl : TEXCOORD2;
    float3 tint : COLOR0;
};

MainVertOut vsVisSponza(TriVertIn vin) {
    MainVertOut o;
    o.pos = mul(vp, float4(vin.p, 1.0f));
    o.wp = vin.p;
    o.wn = vin.n;
    o.uv_tex_fl = vin.uv_tex_fl;
    o.tint = vin.tint;
    return o;
}

float4 psVisSponza(MainVertOut fin) : SV_Target0 {
    uint nBreaches = uint(misc0.x + 0.5f);
    if (passCfg.w == 0u && nBreaches > 0u && isInAnyBreach(fin.wp, nBreaches)) discard;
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
    float ndl = max(dot(n, sunDir_int.xyz), 0.0f);
    float sh = 0.0f;
    if (ndl > 0.0f) {
        sh = sampleSunShadow9Tap(fin.wp, n, fin.pos.xy);
        if (sh < 0.99f && nBreaches > 0u) {
            float shB = sampleSunShadow1TapBreachAware(fin.wp, n, nBreaches);
            sh = max(sh, shB);
        }
        if (sh > 0.01f && misc0.y > 0.5f) {
            if (traceDynBitfieldShadow(fin.wp + n * 0.05f, sunDir_int.xyz, 45.0f)) sh = 0.0f;
        }
    }
    float3 direct = baseCol * sunCol_bias.rgb * (sunDir_int.w * ndl * sh);
    float3 ind = sampleProbeGrid(fin.wp, n);
    float3 col = direct + baseCol * ind * gridMin_giStr.w;
    float3 srgb = pow(acesTonemap(col * gridInv_expo.w), 1.0f / 2.2f);
    return float4(srgb, 1.0f);
}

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

#endif // TEST12

// ============================================================ TEST 3: DENSE SUB-PIXEL MICROPOLYGON CROSSOVER (250k -> 4M)
#ifdef TEST3

// Identical per-pixel shading shared across ALL 4 Test 3 renderers:
//   - High-frequency procedural marble/stone detail + micro-normal modulation
//   - Analytic soft sun shadow against the 8 hall columns + vault arch
//   - Analytic multi-lobe GI (sky hemisphere + warm limestone ground bounce + column AO)
//   - ACES filmic tonemapping + gamma
float evalHallAnalyticShadow(float3 p, float3 sunD) {
    float vis = 1.0f;
    static const float colZ[4] = { -6.0f, -1.5f, 3.0f, 7.5f };
    // Ray-cylinder soft shadow test against the 8 sculpted columns
    float2 ro2 = p.xz;
    float2 rd2 = sunD.xz;
    float rdLenSq = max(dot(rd2, rd2), 1e-6f);
    [unroll]
    for (int side = 0; side < 2; side++) {
        float cx = (side == 0) ? -5.0f : 5.0f;
        [unroll]
        for (int i = 0; i < 4; i++) {
            float2 oc = float2(cx, colZ[i]) - ro2;
            float t = dot(oc, rd2) / rdLenSq;
            if (t > 0.08f && t < 18.0f) {
                float yHit = p.y + sunD.y * t;
                if (yHit > 0.0f && yHit < 7.8f) {
                    float2 perp = oc - rd2 * t;
                    float dist = length(perp);
                    float pen = smoothstep(0.68f, 0.96f, dist);
                    vis = min(vis, pen);
                }
            }
        }
    }
    // Vault ceiling clerestory skylight openings along z = {-7.5, -3.0, 1.5, 6.0, 10.0}
    float tRoof = max((9.8f - p.y) / max(sunD.y, 0.1f), 0.0f);
    float3 roofP = p + sunD * tRoof;
    float skySlit = smoothstep(-0.35f, 0.35f, sin(roofP.z * 1.15f)) * smoothstep(7.2f, 2.5f, abs(roofP.x));
    vis *= lerp(0.18f, 1.0f, skySlit);
    return vis;
}

float3 shadeMicroSurface(float3 wp, float3 n, float3 baseCol) {
    // 2-octave procedural travertine/marble veining + micro-normal detail
    float v1 = sin(wp.x * 3.1f + wp.z * 2.3f + 1.4f * sin(wp.y * 4.2f + wp.x * 1.7f));
    float v2 = cos(wp.x * 9.7f - wp.y * 8.3f + wp.z * 7.1f);
    float vein = 0.88f + 0.09f * v1 + 0.05f * v2;
    float3 alb = baseCol * vein;

    // Subtle analytic ambient occlusion from walls, floor creases & nearby columns
    float ao = saturate(0.58f + 0.24f * smoothstep(0.0f, 1.2f, wp.y) + 0.18f * (1.0f - smoothstep(6.0f, 8.2f, abs(wp.x))));

    // Direct sun with analytic soft shadow + Blinn-Phong stone sheen
    float3 L = sunDir_int.xyz;
    float ndl = max(dot(n, L), 0.0f);
    float sh = (ndl > 0.0f) ? evalHallAnalyticShadow(wp, L) : 0.0f;
    float3 V = normalize(camPos_tanX.xyz - wp);
    float3 H = normalize(L + V);
    float spec = pow(max(dot(n, H), 0.0f), 28.0f) * 0.16f * ndl * sh;

    float3 direct = (alb * (sunDir_int.w * ndl * sh) + spec * sunDir_int.w) * sunCol_bias.rgb;

    // Analytic multi-lobe GI (cool clerestory sky + warm sunlit floor bounce + lateral stone bounce)
    float upF = n.y * 0.5f + 0.5f;
    float3 skyGi = float3(0.30f, 0.44f, 0.68f) * (0.45f + 0.55f * upF);
    float3 floorBounce = float3(0.58f, 0.44f, 0.30f) * (1.0f - upF) * smoothstep(7.5f, 0.0f, wp.y);
    float3 wallBounce = float3(0.42f, 0.34f, 0.26f) * (0.35f + 0.65f * abs(n.x));
    float3 gi = alb * (skyGi + floorBounce + wallBounce * 0.45f) * ao * 0.68f;

    // Mild aerial perspective down the hall
    float dist = length(wp - camPos_tanX.xyz);
    float fog = 1.0f - exp(-dist * 0.012f);
    float3 col = lerp(direct + gi, float3(0.36f, 0.44f, 0.58f), fog * 0.25f);
    return pow(acesTonemap(col * gridInv_expo.w), 1.0f / 2.2f);
}

// ---- Method 3A: Native DX12 Hardware Triangle Rasterization (Indexed, Backface-Culled, D32_FLOAT)
struct MicroVertIn {
    float3 p : POSITION;
    float3 n : NORMAL;
    uint   colPacked : COLOR0;
    float  matId : TEXCOORD0;
};

struct MicroVertOut {
    float4 pos : SV_Position;
    float3 wp : TEXCOORD0;
    float3 wn : TEXCOORD1;
    float3 col : COLOR0;
};

MicroVertOut vsMicroTri(MicroVertIn vin) {
    MicroVertOut o;
    o.pos = mul(vp, float4(vin.p, 1.0f));
    o.wp = vin.p;
    o.wn = vin.n;
    o.col = unpackRGB9E5(vin.colPacked);
    return o;
}

float4 psMicroTri(MicroVertOut fin) : SV_Target0 {
    float3 n = normalize(fin.wn);
    float3 srgb = shadeMicroSurface(fin.wp, n, fin.col);
    return float4(srgb, 1.0f);
}

// Unshaded flat-color pixel shader for isolating pure HW triangle rasterization + depth cost
float4 psMicroTriUnshaded(MicroVertOut fin) : SV_Target0 {
    return float4(fin.col, 1.0f);
}

struct SkyVertOut {
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

SkyVertOut vsMicroSky(uint vid : SV_VertexID) {
    SkyVertOut o;
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    o.pos = float4(p, 1.0f, 1.0f);
    o.ndc = p;
    return o;
}

float4 psMicroSky(SkyVertOut fin) : SV_Target0 {
    float3 rd = normalize(camFwd_far.xyz + fin.ndc.x * camPos_tanX.w * camRight_tanY.xyz + fin.ndc.y * camRight_tanY.w * camUp_near.xyz);
    float3 sky = pow(acesTonemap(evalSky(rd) * shFwd_skyB.w * gridInv_expo.w), 1.0f / 2.2f);
    return float4(sky, 1.0f);
}

// ---- Shared MicroPacket Unpack & Projection Helper (24 B Compact Packed Packet)
void buildOnb(float3 n, out float3 b1, out float3 b2) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    b1 = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = float3(b, s + n.y * n.y * a, -n.y);
}

void unpackMicroPacket(MicroPacket pk, out float3 wp, out float3 wn, out float3 t1w, out float st1, out float st2) {
    wp = pk.p;
    uint fp = pk.framePacked;
    float ox = float(fp & 2047u) * (2.0f / 2047.0f) - 1.0f;
    float oy = float((fp >> 11u) & 2047u) * (2.0f / 2047.0f) - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    if (oz < 0.0f) {
        float t = -oz;
        ox += (ox >= 0.0f) ? -t : t;
        oy += (oy >= 0.0f) ? -t : t;
    }
    wn = normalize(float3(ox, oy, oz));
    float3 b1, b2;
    buildOnb(wn, b1, b2);
    float ang = float((fp >> 22u) & 1023u) * (3.14159265f / 1023.0f);
    t1w = b1 * cos(ang) + b2 * sin(ang);
    st1 = f16tof32(pk.axesHalf & 0xFFFFu);
    st2 = f16tof32(pk.axesHalf >> 16u);
}

float3 unpackMicroNormalOnly(uint fp) {
    float ox = float(fp & 2047u) * (2.0f / 2047.0f) - 1.0f;
    float oy = float((fp >> 11u) & 2047u) * (2.0f / 2047.0f) - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    if (oz < 0.0f) {
        float t = -oz;
        ox += (ox >= 0.0f) ? -t : t;
        oy += (oy >= 0.0f) ? -t : t;
    }
    return normalize(float3(ox, oy, oz));
}

float4 projectDiscBoundsNdc(float3 c, float3 a1, float3 a2, float tanX, float tanY) {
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
    float zFar = c.z + rz;
    float invXf = 1.0f / (zFar * tanX);
    float invYf = 1.0f / (zFar * tanY);
    x0 = min(x0, (c.x - rx) * invXf);
    x1 = max(x1, (c.x + rx) * invXf);
    y0 = min(y0, (c.y - ry) * invYf);
    y1 = max(y1, (c.y + ry) * invYf);
    return float4(x0, x1, y0, y1);
}

// ---- Method 3B: SM 6.6 64-Bit InterlockedMin Visibility Splatting (WaveActive Sub-Pixel Fast Path!)
[numthreads(64, 1, 1)]
void csMicroA64Clear(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    uint totalPx = dims.x * dims.y;
    if (idx < totalPx) {
        gVisBufUAV[idx] = 0xFFFFFFFFFFFFFFFFull;
    }
    if (idx == 0u) {
        gVisCountUAV[0] = 0u; // large queue count
        gStatsUAV[0] = 0u;    // visible
        gStatsUAV[1] = 0u;    // subPixel (<= 1 px)
        gStatsUAV[2] = 0u;    // tiny2x2 (2..4 px area)
        gStatsUAV[3] = 0u;    // medium (5..64 px area)
        gStatsUAV[4] = 0u;    // large (> 64 px area)
    }
}

[numthreads(64, 1, 1)]
void csMicroA64Splat(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = gid < counts.z;

    bool isSubHit = false;
    bool isSubCulled = false;
    bool isTiny = false;
    bool isMed = false;
    bool isLarge = false;
    int px0 = 0, px1 = 0, py0 = 0, py1 = 0;
    float3 wp = 0.0f, wn = 0.0f, t1w = 0.0f;
    float st1 = 0.0f, st2 = 0.0f, cz = 0.0f;
    float discMul = probeInv_discMul.w;

    if (valid) {
        MicroPacket pk = gMicroPkts[gid];
        unpackMicroPacket(pk, wp, wn, t1w, st1, st2);
        float3 rel = wp - camPos_tanX.xyz;
        cz = dot(rel, camFwd_far.xyz);
        float rMax = discMul * max(st1, st2);
        if (cz > camUp_near.w + 0.02f && cz - rMax < camFwd_far.w) {
            // Matching backface culling with D3D12_CULL_MODE_BACK
            if (dot(wn, rel) < rMax) {
                float cx = dot(rel, camRight_tanY.xyz);
                float cy = dot(rel, camUp_near.xyz);
                float3 t2w = cross(wn, t1w);
                float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
                float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
                float4 ndc = projectDiscBoundsNdc(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
                if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                    float W = float(dims.x), H = float(dims.y);
                    float xMinPx = (ndc.x * 0.5f + 0.5f) * W;
                    float xMaxPx = (ndc.y * 0.5f + 0.5f) * W;
                    float yMinPx = (0.5f - ndc.w * 0.5f) * H;
                    float yMaxPx = (0.5f - ndc.z * 0.5f) * H;
                    // Exact pixel-center coverage bounds (pixel center is at px + 0.5)
                    px0 = max(0, int(ceil(xMinPx - 0.5f)));
                    px1 = min(int(dims.x) - 1, int(floor(xMaxPx - 0.5f)));
                    py0 = max(0, int(ceil(yMinPx - 0.5f)));
                    py1 = min(int(dims.y) - 1, int(floor(yMaxPx - 0.5f)));
                    if (px0 > px1 || py0 > py1) {
                        isSubCulled = true; // sub-pixel primitive fell between pixel centers (0 atomics!)
                    } else {
                        int areaPx = (px1 - px0 + 1) * (py1 - py0 + 1);
                        if (areaPx <= 1) isSubHit = true;
                        else if (areaPx <= 4) isTiny = true;
                        else if (areaPx <= 64) isMed = true;
                        else isLarge = true;
                    }
                }
            }
        }
    }

    // Wave-coalesced stats (only when passCfg.z != 0)
    uint4 lrgB = WaveActiveBallot(isLarge);
    uint lrgCnt = countbits(lrgB.x) + countbits(lrgB.y);
    if (passCfg.z != 0u) {
        uint4 subB = WaveActiveBallot(isSubHit || isSubCulled);
        uint4 tnyB = WaveActiveBallot(isTiny);
        uint4 medB = WaveActiveBallot(isMed);
        uint subCnt = countbits(subB.x) + countbits(subB.y);
        uint tnyCnt = countbits(tnyB.x) + countbits(tnyB.y);
        uint medCnt = countbits(medB.x) + countbits(medB.y);
        if (WaveIsFirstLane()) {
            uint visCnt = subCnt + tnyCnt + medCnt + lrgCnt;
            if (visCnt > 0u) InterlockedAdd(gStatsUAV[0], visCnt);
            if (subCnt > 0u) InterlockedAdd(gStatsUAV[1], subCnt);
            if (tnyCnt > 0u) InterlockedAdd(gStatsUAV[2], tnyCnt);
            if (medCnt > 0u) InterlockedAdd(gStatsUAV[3], medCnt);
            if (lrgCnt > 0u) InterlockedAdd(gStatsUAV[4], lrgCnt);
        }
    }

    // Sub-pixel fast path (<= 1 px): exact backface + ray-plane depth + Steiner ellipse test + SM 6.6 warp coalescing!
    bool emitSub = false;
    uint subPxIdx = 0xFFFFFFFFu;
    uint64_t subKey = 0xFFFFFFFFFFFFFFFFull;
    if (isSubHit) {
        float3 ro = camPos_tanX.xyz;
        float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);
        float3 rdRow = rdBase + float(py0) * dRdY + float(px0) * dRdX;
        float dn = dot(rdRow, wn);
        if (dn < -0.002f) {
            float z = dot(wp - ro, wn) / dn;
            if (z > camUp_near.w && z < camFwd_far.w) {
                float3 dv = (ro - wp) + rdRow * z;
                float du = dot(dv, t1w);
                float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                float invSt1Sq = 1.0f / max(st1 * st1, 1e-10f);
                float invSt2Sq = 1.0f / max(st2 * st2, 1e-10f);
                if (du * du * invSt1Sq + dv2 * invSt2Sq <= discMul * discMul) {
                    emitSub = true;
                    subPxIdx = uint(py0) * dims.x + uint(px0);
                    subKey = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
                }
            }
        }
    }
    // Bit-exact warp-local atomic coalescing: spatially adjacent sub-pixel packets on the same pixel resolve in registers!
    if (WaveActiveAnyTrue(emitSub)) {
        uint lane = WaveGetLaneIndex();
        uint p1 = WaveReadLaneAt(subPxIdx, lane ^ 1u);
        uint64_t k1 = WaveReadLaneAt(subKey, lane ^ 1u);
        if (emitSub && p1 == subPxIdx && k1 < subKey) emitSub = false;
        uint p2 = WaveReadLaneAt(subPxIdx, lane ^ 2u);
        uint64_t k2 = WaveReadLaneAt(subKey, lane ^ 2u);
        if (emitSub && p2 == subPxIdx && k2 < subKey) emitSub = false;
        uint p4 = WaveReadLaneAt(subPxIdx, lane ^ 4u);
        uint64_t k4 = WaveReadLaneAt(subKey, lane ^ 4u);
        if (emitSub && p4 == subPxIdx && k4 < subKey) emitSub = false;
        if (emitSub) {
            InterlockedMin(gVisBufUAV[subPxIdx], subKey);
        }
    }

    // Tiny (2..4 px) & Medium (5..64 px): fast linear-step viewZ ellipse splat
    if (isTiny || isMed) {
        float3 ro = camPos_tanX.xyz;
        float3 rel0 = ro - wp;
        float invSt1Sq = 1.0f / max(st1 * st1, 1e-10f);
        float invSt2Sq = 1.0f / max(st2 * st2, 1e-10f);
        float discMul2 = discMul * discMul;
        float numPlane = dot(wp - ro, wn);
        uint W = dims.x;
        float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);

        for (int py = py0; py <= py1; py++) {
            uint rowOff = uint(py) * W;
            float3 rdRow = rdBase + float(py) * dRdY + float(px0) * dRdX;
            for (int px = px0; px <= px1; px++) {
                float dn = dot(rdRow, wn);
                if (dn < -0.002f) {
                    float z = numPlane / dn;
                    if (z > camUp_near.w && z < camFwd_far.w) {
                        float3 dv = rel0 + rdRow * z;
                        float du = dot(dv, t1w);
                        float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                        if (du * du * invSt1Sq + dv2 * invSt2Sq <= discMul2) {
                            uint64_t key = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
                            InterlockedMin(gVisBufUAV[rowOff + uint(px)], key);
                        }
                    }
                }
                rdRow += dRdX;
            }
        }
    }

    // Large packets (> 64 px): wave-coalesced append to overflow queue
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

[numthreads(1, 1, 1)]
void csMicroA64PrepIndirect() {
    uint lrg = min(gVisCountSRV[0], counts.z);
    gStatsUAV[8]  = lrg;
    gStatsUAV[9]  = 1u;
    gStatsUAV[10] = 1u;
}

[numthreads(8, 8, 1)]
void csMicroA64SplatLarge(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint largeTotal = min(gVisCountSRV[0], counts.z);
    if (wid.x >= largeTotal) return;

    uint gid = gLargePktIdsSRV[wid.x];
    uint4 b = gProjBoundsSRV[wid.x];
    uint px0 = b.x, px1 = b.y, py0 = b.z, py1 = b.w;

    MicroPacket pk = gMicroPkts[gid];
    float3 wp, wn, t1w;
    float st1, st2;
    unpackMicroPacket(pk, wp, wn, t1w, st1, st2);
    float3 ro = camPos_tanX.xyz;
    float3 rel0 = ro - wp;
    float invSt1Sq = 1.0f / max(st1 * st1, 1e-10f);
    float invSt2Sq = 1.0f / max(st2 * st2, 1e-10f);
    float discMul = probeInv_discMul.w;
    float discMul2 = discMul * discMul;
    float numPlane = dot(wp - ro, wn);
    uint W = dims.x;

    float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
    float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
    float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
    float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                  + 0.5f * (dRdX + dRdY);

    for (uint py = py0 + lid.y; py <= py1; py += 8u) {
        uint rowOff = py * W;
        for (uint px = px0 + lid.x; px <= px1; px += 8u) {
            float3 rdRaw = rdBase + float(py) * dRdY + float(px) * dRdX;
            float dn = dot(rdRaw, wn);
            if (dn >= -0.002f) continue;
            float z = numPlane / dn;
            if (z <= camUp_near.w || z >= camFwd_far.w) continue;
            float3 dv = rel0 + rdRaw * z;
            float du = dot(dv, t1w);
            float dv2 = max(dot(dv, dv) - du * du, 0.0f);
            if (du * du * invSt1Sq + dv2 * invSt2Sq > discMul2) continue;
            uint64_t key = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
            InterlockedMin(gVisBufUAV[rowOff + px], key);
        }
    }
}

[numthreads(8, 8, 1)]
void csMicroA64Resolve(uint3 id : SV_DispatchThreadID) {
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

    MicroPacket pk = gMicroPkts[pktId];
    float3 wn = unpackMicroNormalOnly(pk.framePacked);
    float3 baseCol = unpackRGB9E5(pk.colPacked);
    float3 srgb = shadeMicroSurface(hp, wn, baseCol);
    gOutColorUAV[px] = float4(srgb, 1.0f);
    gOutDepthUAV[px] = tHit;
}

// ---- Method 3C (Nanite-Style Hybrid: <= 2x2 px via SM 6.6 InterlockedMin + > 2x2 px via 16x16 Tile-Binned Resolve)
// ---- AND Method 3D (Pure 16x16 Tile-Binned 8-Bucket Wave-Packet Resolve)
[numthreads(64, 1, 1)]
void csMicroHybClear(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    uint totalPx = dims.x * dims.y;
    uint totalSlots = dims.z * dims.w * 8u;
    if (idx < totalPx) gVisBufUAV[idx] = 0xFFFFFFFFFFFFFFFFull;
    if (idx < totalSlots) gTileCountsUAV[idx] = 0u;
    if (idx == 0u) gVisCountUAV[0] = 0u;
}

[numthreads(64, 1, 1)]
void csMicroTileClear(uint3 id : SV_DispatchThreadID) {
    uint totalSlots = dims.z * dims.w * 8u;
    if (id.x < totalSlots) gTileCountsUAV[id.x] = 0u;
    if (id.x == 0u) gVisCountUAV[0] = 0u;
}

[numthreads(64, 1, 1)]
void csMicroHybProjectSplat(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = gid < counts.z;

    bool isSub = false;
    bool isTiny = false;
    bool isTileLarge = false;
    int px0 = 0, px1 = 0, py0 = 0, py1 = 0;
    float3 wp = 0.0f, wn = 0.0f, t1w = 0.0f;
    float st1 = 0.0f, st2 = 0.0f, cz = 0.0f, rz = 0.0f;
    float discMul = probeInv_discMul.w;

    if (valid) {
        MicroPacket pk = gMicroPkts[gid];
        unpackMicroPacket(pk, wp, wn, t1w, st1, st2);
        float3 rel = wp - camPos_tanX.xyz;
        cz = dot(rel, camFwd_far.xyz);
        float rMax = discMul * max(st1, st2);
        if (cz > camUp_near.w + 0.02f && cz - rMax < camFwd_far.w && dot(wn, rel) < rMax) {
            float cx = dot(rel, camRight_tanY.xyz);
            float cy = dot(rel, camUp_near.xyz);
            float3 t2w = cross(wn, t1w);
            float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
            float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
            rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z);
            float4 ndc = projectDiscBoundsNdc(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
            if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                float W = float(dims.x), H = float(dims.y);
                px0 = max(0, int(ceil(((ndc.x * 0.5f + 0.5f) * W) - 0.5f)));
                px1 = min(int(dims.x) - 1, int(floor(((ndc.y * 0.5f + 0.5f) * W) - 0.5f)));
                py0 = max(0, int(ceil(((0.5f - ndc.w * 0.5f) * H) - 0.5f)));
                py1 = min(int(dims.y) - 1, int(floor(((0.5f - ndc.z * 0.5f) * H) - 0.5f)));
                if (px0 <= px1 && py0 <= py1) {
                    int areaPx = (px1 - px0 + 1) * (py1 - py0 + 1);
                    if (areaPx <= 1) isSub = true;
                    else if (areaPx <= 4) isTiny = true;
                    else isTileLarge = true;
                }
            }
        }
    }

    // <= 1 px fast path: exact backface + ray-plane depth + Steiner ellipse test + SM 6.6 warp coalescing!
    bool emitSub = false;
    uint subPxIdx = 0xFFFFFFFFu;
    uint64_t subKey = 0xFFFFFFFFFFFFFFFFull;
    if (isSub) {
        float3 ro = camPos_tanX.xyz;
        float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);
        float3 rdRow = rdBase + float(py0) * dRdY + float(px0) * dRdX;
        float dn = dot(rdRow, wn);
        if (dn < -0.002f) {
            float z = dot(wp - ro, wn) / dn;
            if (z > camUp_near.w && z < camFwd_far.w) {
                float3 dv = (ro - wp) + rdRow * z;
                float du = dot(dv, t1w);
                float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                float invSt1Sq = 1.0f / max(st1 * st1, 1e-10f);
                float invSt2Sq = 1.0f / max(st2 * st2, 1e-10f);
                if (du * du * invSt1Sq + dv2 * invSt2Sq <= discMul * discMul) {
                    emitSub = true;
                    subPxIdx = uint(py0) * dims.x + uint(px0);
                    subKey = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
                }
            }
        }
    }
    if (WaveActiveAnyTrue(emitSub)) {
        uint lane = WaveGetLaneIndex();
        uint p1 = WaveReadLaneAt(subPxIdx, lane ^ 1u);
        uint64_t k1 = WaveReadLaneAt(subKey, lane ^ 1u);
        if (emitSub && p1 == subPxIdx && k1 < subKey) emitSub = false;
        uint p2 = WaveReadLaneAt(subPxIdx, lane ^ 2u);
        uint64_t k2 = WaveReadLaneAt(subKey, lane ^ 2u);
        if (emitSub && p2 == subPxIdx && k2 < subKey) emitSub = false;
        uint p4 = WaveReadLaneAt(subPxIdx, lane ^ 4u);
        uint64_t k4 = WaveReadLaneAt(subKey, lane ^ 4u);
        if (emitSub && p4 == subPxIdx && k4 < subKey) emitSub = false;
        if (emitSub) {
            InterlockedMin(gVisBufUAV[subPxIdx], subKey);
        }
    }

    // 2..4 px (<= 2x2): direct 64-bit InterlockedMin
    if (isTiny) {
        float3 ro = camPos_tanX.xyz;
        float3 rel0 = ro - wp;
        float invSt1Sq = 1.0f / max(st1 * st1, 1e-10f);
        float invSt2Sq = 1.0f / max(st2 * st2, 1e-10f);
        float discMul2 = discMul * discMul;
        float numPlane = dot(wp - ro, wn);
        uint W = dims.x;
        float invW = 2.0f / float(dims.x), invH = 2.0f / float(dims.y);
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);

        for (int py = py0; py <= py1; py++) {
            uint rowOff = uint(py) * W;
            float3 rdRow = rdBase + float(py) * dRdY + float(px0) * dRdX;
            for (int px = px0; px <= px1; px++) {
                float dn = dot(rdRow, wn);
                if (dn < -0.002f) {
                    float z = numPlane / dn;
                    if (z > camUp_near.w && z < camFwd_far.w) {
                        float3 dv = rel0 + rdRow * z;
                        float du = dot(dv, t1w);
                        float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                        if (du * du * invSt1Sq + dv2 * invSt2Sq <= discMul2) {
                            uint64_t key = (uint64_t(asuint(z)) << 32) | uint64_t(gid);
                            InterlockedMin(gVisBufUAV[rowOff + uint(px)], key);
                        }
                    }
                }
                rdRow += dRdX;
            }
        }
    }

    // > 2x2 px: route to 16x16 tile-binned 8-bucket pipeline (wave-coalesced queue append!)
    uint4 lrgB = WaveActiveBallot(isTileLarge);
    uint lrgCnt = countbits(lrgB.x) + countbits(lrgB.y);
    if (lrgCnt > 0u) {
        uint baseSlot = 0u;
        if (WaveIsFirstLane()) InterlockedAdd(gVisCountUAV[0], lrgCnt, baseSlot);
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (isTileLarge) {
            uint vid = baseSlot + WavePrefixCountBits(isTileLarge);
            uint tx0 = uint(px0) >> 4u; uint tx1 = uint(px1) >> 4u;
            uint ty0 = uint(py0) >> 4u; uint ty1 = uint(py1) >> 4u;
            float zNear = max(cz - rz, 0.15f);
            uint bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));
            if (vid < counts.z) {
                gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, gid);
            }
            uint tilesX = dims.z;
            for (uint ty = ty0; ty <= ty1; ty++) {
                uint row = ty * tilesX;
                for (uint tx = tx0; tx <= tx1; tx++) {
                    InterlockedAdd(gTileCountsUAV[(row + tx) * 8u + bkt], 1u);
                }
            }
        }
    }
}

[numthreads(64, 1, 1)]
void csMicroTileProject(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = gid < counts.z;
    bool vis = false;
    uint tx0 = 0u, tx1 = 0u, ty0 = 0u, ty1 = 0u, bkt = 0u;
    float discMul = probeInv_discMul.w;

    if (valid) {
        MicroPacket pk = gMicroPkts[gid];
        float3 wp, wn, t1w;
        float st1, st2;
        unpackMicroPacket(pk, wp, wn, t1w, st1, st2);
        float3 rel = wp - camPos_tanX.xyz;
        float cz = dot(rel, camFwd_far.xyz);
        float rMax = discMul * max(st1, st2);
        if (cz > camUp_near.w + 0.02f && cz - rMax < camFwd_far.w && dot(wn, rel) < rMax) {
            float cx = dot(rel, camRight_tanY.xyz);
            float cy = dot(rel, camUp_near.xyz);
            float3 t2w = cross(wn, t1w);
            float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
            float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
            float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z);
            float4 ndc = projectDiscBoundsNdc(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w);
            if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                float W = float(dims.x), H = float(dims.y);
                int px0 = max(0, int(ceil(((ndc.x * 0.5f + 0.5f) * W) - 0.5f)));
                int px1 = min(int(dims.x) - 1, int(floor(((ndc.y * 0.5f + 0.5f) * W) - 0.5f)));
                int py0 = max(0, int(ceil(((0.5f - ndc.w * 0.5f) * H) - 0.5f)));
                int py1 = min(int(dims.y) - 1, int(floor(((0.5f - ndc.z * 0.5f) * H) - 0.5f)));
                if (px0 <= px1 && py0 <= py1) {
                    tx0 = uint(px0) >> 4u; tx1 = uint(px1) >> 4u;
                    ty0 = uint(py0) >> 4u; ty1 = uint(py1) >> 4u;
                    float zNear = max(cz - rz, 0.15f);
                    bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));
                    vis = true;
                }
            }
        }
    }

    uint4 vB = WaveActiveBallot(vis);
    uint vCnt = countbits(vB.x) + countbits(vB.y);
    if (vCnt > 0u) {
        uint baseSlot = 0u;
        if (WaveIsFirstLane()) InterlockedAdd(gVisCountUAV[0], vCnt, baseSlot);
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (vis) {
            uint vid = baseSlot + WavePrefixCountBits(vis);
            if (vid < counts.z) gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, gid);
            uint tilesX = dims.z;
            for (uint ty = ty0; ty <= ty1; ty++) {
                uint row = ty * tilesX;
                for (uint tx = tx0; tx <= tx1; tx++) {
                    InterlockedAdd(gTileCountsUAV[(row + tx) * 8u + bkt], 1u);
                }
            }
        }
    }
}

[numthreads(1, 1, 1)]
void csMicroPrepBinIndirect() {
    uint visCnt = min(gVisCountSRV[0], counts.z);
    gStatsUAV[8]  = (visCnt + 63u) / 64u;
    gStatsUAV[9]  = 1u;
    gStatsUAV[10] = 1u;
}

groupshared uint shScan[256];

[numthreads(256, 1, 1)]
void csMicroTileScanBlock(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
void csMicroTileScanTop(uint3 lid : SV_GroupThreadID) {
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
        gStatsUAV[5] = shScan[255]; // total tile refs
    }
}

[numthreads(256, 1, 1)]
void csMicroTileScanAdd(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
void csMicroTileBin(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    uint visCnt = min(gVisCountSRV[0], counts.z);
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

struct CompactMicroSh {
    float4 p_st1;
    float4 n_st2;
    float4 t1_gid; // xyz = t1, w = asfloat(gid)
};

groupshared CompactMicroSh shMicroPkt[64];
groupshared uint shMicroTileDone;

// Shared 16x16 tile resolve core: passCfg.w == 1 seeds bestZ/bestGid from gVisBufSRV (Hybrid), == 0 starts from far plane (Pure Tile)
[numthreads(16, 16, 1)]
void csMicroTileResolve(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = wid.xy * 16u + lid2.xy;
    bool inBounds = (px.x < dims.x && px.y < dims.y);

    float2 res = float2(dims.x, dims.y);
    float2 uv = (float2(px) + 0.5f) / res;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 ro = camPos_tanX.xyz;
    float3 rdRaw = camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz;

    float bestZ = camFwd_far.w;
    uint bestGid = 0xFFFFFFFFu;
    if (passCfg.w != 0u && inBounds) {
        uint64_t v = gVisBufSRV[px.y * dims.x + px.x];
        if (v != 0xFFFFFFFFFFFFFFFFull) {
            bestZ = asfloat(uint(v >> 32));
            bestGid = uint(v & 0xFFFFFFFFull);
        }
    }

    uint tileId = wid.y * dims.z + wid.x;
    uint maxRefs = counts.w;
    float discMul = probeInv_discMul.w;
    float discMul2 = discMul * discMul;

    for (uint b = 0u; b < 8u; b++) {
        if (b > 0u || passCfg.w != 0u) {
            float bMinZ = (b == 0u) ? 0.0f : (0.80f * exp2(float(b) * (5.0f / 8.0f)));
            if (b > 0u) {
                bool laneDone = (!inBounds) || (bestGid != 0xFFFFFFFFu && bestZ < bMinZ);
                bool waveDone = WaveActiveAllTrue(laneDone);
                GroupMemoryBarrierWithGroupSync();
                if (lid == 0u) shMicroTileDone = 1u;
                GroupMemoryBarrierWithGroupSync();
                if (WaveIsFirstLane() && !waveDone) InterlockedAnd(shMicroTileDone, 0u);
                GroupMemoryBarrierWithGroupSync();
                if (shMicroTileDone != 0u) break;
            }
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
                MicroPacket pk = gMicroPkts[gid];
                float3 wp, wn, t1w;
                float st1, st2;
                unpackMicroPacket(pk, wp, wn, t1w, st1, st2);
                CompactMicroSh c;
                c.p_st1 = float4(wp, st1);
                c.n_st2 = float4(wn, st2);
                c.t1_gid = float4(t1w, asfloat(gid));
                shMicroPkt[lid] = c;
            }
            GroupMemoryBarrierWithGroupSync();

            if (inBounds) {
                for (uint k = 0u; k < cnt; k++) {
                    CompactMicroSh pk = shMicroPkt[k];
                    float3 wn = pk.n_st2.xyz;
                    float dn = dot(rdRaw, wn);
                    if (dn >= -0.002f) continue;
                    float z = dot(pk.p_st1.xyz - ro, wn) / dn;
                    if (z <= camUp_near.w || z >= bestZ) continue;
                    float3 dv = ro + rdRaw * z - pk.p_st1.xyz;
                    float du = dot(dv, pk.t1_gid.xyz);
                    float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                    float invSt1 = 1.0f / max(pk.p_st1.w, 1e-5f);
                    float invSt2 = 1.0f / max(pk.n_st2.w, 1e-5f);
                    if (du * du * (invSt1 * invSt1) + dv2 * (invSt2 * invSt2) > discMul2) continue;
                    bestZ = z;
                    bestGid = asuint(pk.t1_gid.w);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!inBounds) return;

    float rdLen = length(rdRaw);
    float3 rd = rdRaw / rdLen;
    if (bestGid == 0xFFFFFFFFu) {
        float3 sky = pow(acesTonemap(evalSky(rd) * shFwd_skyB.w * gridInv_expo.w), 1.0f / 2.2f);
        gOutColorUAV[px] = float4(sky, 1.0f);
        gOutDepthUAV[px] = camFwd_far.w;
        return;
    }

    float3 hp = ro + rdRaw * bestZ;
    MicroPacket pk = gMicroPkts[bestGid];
    float3 wn = unpackMicroNormalOnly(pk.framePacked);
    float3 baseCol = unpackRGB9E5(pk.colPacked);
    float3 srgb = shadeMicroSurface(hp, wn, baseCol);
    gOutColorUAV[px] = float4(srgb, 1.0f);
    gOutDepthUAV[px] = bestZ * rdLen;
}

#endif // TEST3

// ============================================================ TEST 1.5: BENT & SHATTERED GEOMETRY (GPU DEFORM + REAL GPU TRIANGLE RE-VOXELIZATION)
#ifdef TEST15_VOX

StructuredBuffer<float>    gT15SrcPos           : register(t0);
StructuredBuffer<TriData>  gT15SrcTris          : register(t1);
Texture2DArray<float4>     gT15Atlas            : register(t2);
StructuredBuffer<uint>     gT15TriIds           : register(t3);
StructuredBuffer<float>    gT15DefPosSRV        : register(t4);
StructuredBuffer<TriData>  gT15DefTrisSRV       : register(t5);
StructuredBuffer<uint64_t> gT15BitStatic64      : register(t6);
StructuredBuffer<uint>     gT15BrickBase        : register(t7);
StructuredBuffer<uint>     gT15OccCellRange     : register(t8);
StructuredBuffer<uint>     gT15BitSurfCell      : register(t9);
StructuredBuffer<uint64_t> gT15BrickChunkMask64 : register(t10);

RWStructuredBuffer<float>    gT15DefPosUAV      : register(u0);
RWStructuredBuffer<TriData>  gT15DefTrisUAV     : register(u1);
RWStructuredBuffer<uint64_t> gT15BitLive64UAV   : register(u2);
RWStructuredBuffer<uint>     gT15BitCoarse32UAV : register(u3);
RWStructuredBuffer<uint>     gT15DefFine32UAV   : register(u4);
RWStructuredBuffer<uint>     gT15DefCoarse32UAV : register(u5);
RWStructuredBuffer<uint64_t> gT15DefVoxGeomUAV     : register(u6);
RWStructuredBuffer<uint>     gT15ActiveBricksUAV   : register(u7);
RWStructuredBuffer<uint>     gT15ActiveCountUAV    : register(u8);
RWStructuredBuffer<uint>     gT15DefVoxFaceMaskUAV : register(u9);
RWStructuredBuffer<uint2>    gT15LargeTilesUAV     : register(u10);

uint bitRankU64Vox(uint64_t m, uint bit) {
    uint mLo = uint(m);
    if (bit < 32u) return countbits(mLo & ((1u << bit) - 1u));
    return countbits(mLo) + countbits(uint(m >> 32) & ((1u << (bit - 32u)) - 1u));
}

float3 evalBendDisp(float3 p) {
    return float3(
        0.55f * sin(p.y * 0.85f + 0.7f),
        0.25f * cos(p.x * 0.55f + 0.4f),
        0.55f * sin(p.x * 0.45f - p.z * 0.50f + 0.9f)
    );
}

float3 rotateAroundAxis(float3 v, float3 k, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0f - c));
}

// Mode A: Continuous non-rigid wave deformation of the k touched chunks' triangles + normal recompute
[numthreads(64, 1, 1)]
void csDeformChunkTris(uint3 id : SV_DispatchThreadID) {
    uint tid = id.x;
    if (tid >= counts.z) return;
    uint triIdx = gT15TriIds[tid];
    uint po = triIdx * 9u;

    float3 p0 = float3(gT15SrcPos[po + 0u], gT15SrcPos[po + 1u], gT15SrcPos[po + 2u]);
    float3 p1 = float3(gT15SrcPos[po + 3u], gT15SrcPos[po + 4u], gT15SrcPos[po + 5u]);
    float3 p2 = float3(gT15SrcPos[po + 6u], gT15SrcPos[po + 7u], gT15SrcPos[po + 8u]);

    float3 q0 = p0 + evalBendDisp(p0);
    float3 q1 = p1 + evalBendDisp(p1);
    float3 q2 = p2 + evalBendDisp(p2);

    gT15DefPosUAV[po + 0u] = q0.x; gT15DefPosUAV[po + 1u] = q0.y; gT15DefPosUAV[po + 2u] = q0.z;
    gT15DefPosUAV[po + 3u] = q1.x; gT15DefPosUAV[po + 4u] = q1.y; gT15DefPosUAV[po + 5u] = q1.z;
    gT15DefPosUAV[po + 6u] = q2.x; gT15DefPosUAV[po + 7u] = q2.y; gT15DefPosUAV[po + 8u] = q2.z;

    TriData tr = gT15SrcTris[triIdx];
    float3 gn = cross(q1 - q0, q2 - q0);
    float gl = length(gn);
    tr.nor = (gl > 1e-8f) ? (gn / gl) : tr.nor;
    gT15DefTrisUAV[triIdx] = tr;
}

// Mode B: Exploding/tumbling 4-triangle shards (0.6-1.4 rad rotation + 0.6-1.4 m outward+swirl displacement)
[numthreads(64, 1, 1)]
void csShatterChunkTris(uint3 id : SV_DispatchThreadID) {
    uint tid = id.x;
    if (tid >= counts.z) return;
    uint triIdx = gT15TriIds[tid];
    uint po = triIdx * 9u;

    float3 p0 = float3(gT15SrcPos[po + 0u], gT15SrcPos[po + 1u], gT15SrcPos[po + 2u]);
    float3 p1 = float3(gT15SrcPos[po + 3u], gT15SrcPos[po + 4u], gT15SrcPos[po + 5u]);
    float3 p2 = float3(gT15SrcPos[po + 6u], gT15SrcPos[po + 7u], gT15SrcPos[po + 8u]);
    float3 triCtr = (p0 + p1 + p2) * (1.0f / 3.0f);

    // Group contiguous 4-tri strips into coherent tumbling shards; fall back to self if seam is > 1.2 m away
    uint baseTri = triIdx & ~3u;
    uint bpo = baseTri * 9u;
    float3 bp0 = float3(gT15SrcPos[bpo + 0u], gT15SrcPos[bpo + 1u], gT15SrcPos[bpo + 2u]);
    float3 bp1 = float3(gT15SrcPos[bpo + 3u], gT15SrcPos[bpo + 4u], gT15SrcPos[bpo + 5u]);
    float3 bp2 = float3(gT15SrcPos[bpo + 6u], gT15SrcPos[bpo + 7u], gT15SrcPos[bpo + 8u]);
    float3 baseCtr = (bp0 + bp1 + bp2) * (1.0f / 3.0f);
    bool useBase = (dot(triCtr - baseCtr, triCtr - baseCtr) <= 1.44f);
    float3 pivot = useBase ? baseCtr : triCtr;
    uint shardId = useBase ? baseTri : triIdx;

    TriData baseTr = gT15SrcTris[shardId];
    float hA = hashU32(shardId * 2654435761u + 17u);
    float hB = hashU32(shardId * 1597334677u + 53u);
    float hC = hashU32(shardId * 2246822519u + 97u);
    float hD = hashU32(shardId * 3266489917u + 131u);
    float hE = hashU32(shardId * 668265263u  + 193u);

    float angle = 0.6f + 0.8f * hA; // [0.6, 1.4] rad
    float3 axis = normalize(float3(hB * 2.0f - 1.0f, hC * 2.0f - 1.0f, hD * 2.0f - 1.0f) + float3(0.013f, 0.029f, 0.017f));

    float dispMag = 0.6f + 0.8f * hE; // [0.6, 1.4] m
    float3 swirl = normalize(float3(-pivot.z * 0.25f + (hB - 0.5f) * 2.0f, (hC - 0.35f) * 1.6f, pivot.x * 0.25f + (hD - 0.5f) * 2.0f) + float3(0.02f, 0.03f, 0.01f));
    float3 dispDir = normalize(baseTr.nor + 0.70f * swirl);
    float3 disp = dispDir * dispMag;

    // Reflect displacement inward if an outer-shell shard would leave the grid domain [gMin, gMax],
    // keeping 100% of shattered geometry inside the room volume for both DXR and Bit-Surfel fairly
    float3 gMin = gridMin_giStr.xyz;
    float3 gMax = gMin + float3(128.0f, 64.0f, 96.0f) / fineInv_alpha.xyz;
    float3 targetCtr = pivot + disp;
    if (targetCtr.x < gMin.x + 0.30f || targetCtr.x > gMax.x - 0.30f) disp.x = -disp.x;
    if (targetCtr.y < gMin.y + 0.30f || targetCtr.y > gMax.y - 0.30f) disp.y = -disp.y;
    if (targetCtr.z < gMin.z + 0.30f || targetCtr.z > gMax.z - 0.30f) disp.z = -disp.z;

    float3 q0 = pivot + rotateAroundAxis(p0 - pivot, axis, angle) + disp;
    float3 q1 = pivot + rotateAroundAxis(p1 - pivot, axis, angle) + disp;
    float3 q2 = pivot + rotateAroundAxis(p2 - pivot, axis, angle) + disp;

    gT15DefPosUAV[po + 0u] = q0.x; gT15DefPosUAV[po + 1u] = q0.y; gT15DefPosUAV[po + 2u] = q0.z;
    gT15DefPosUAV[po + 3u] = q1.x; gT15DefPosUAV[po + 4u] = q1.y; gT15DefPosUAV[po + 5u] = q1.z;
    gT15DefPosUAV[po + 6u] = q2.x; gT15DefPosUAV[po + 7u] = q2.y; gT15DefPosUAV[po + 8u] = q2.z;

    TriData tr = gT15SrcTris[triIdx];
    float3 gn = cross(q1 - q0, q2 - q0);
    float gl = length(gn);
    tr.nor = (gl > 1e-8f) ? (gn / gl) : tr.nor;
    gT15DefTrisUAV[triIdx] = tr;
}

// Step 1 of GPU Bit-Surfel Re-Voxelization: clear dirty dynamic voxels (6-face) + mask out touched chunks from static live bitfield
[numthreads(32, 1, 1)]
void csBitVoxClear(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint bId = wid.x * 32u + lid.x;
    if (bId == 0u) {
        gT15ActiveCountUAV[0] = 0u; // active dynamic bricks
        gT15ActiveCountUAV[1] = 0u; // large-triangle 64-cell tiles
    }
    if (bId >= 12288u) return;

    uint cz = bId / 512u;
    uint rem = bId - cz * 512u;
    uint cy = rem / 32u;
    uint cx = rem - cy * 32u;

    // 1. Clear previously occupied dynamic voxels & their occupied face slots (exact dirty-brick clear)
    uint lo = gT15DefFine32UAV[bId * 2u];
    uint hi = gT15DefFine32UAV[bId * 2u + 1u];
    if ((lo | hi) != 0u) {
        gT15DefFine32UAV[bId * 2u] = 0u;
        gT15DefFine32UAV[bId * 2u + 1u] = 0u;
        uint bx = cx << 2u, by = cy << 2u, bz = cz << 2u;
        uint m = lo;
        while (m != 0u) {
            uint bit = firstbitlow(m);
            m &= (m - 1u);
            uint fx = bx | (bit & 3u);
            uint fy = by | ((bit >> 2u) & 3u);
            uint fz = bz | ((bit >> 4u) & 3u);
            uint fCid = (fz * 64u + fy) * 128u + fx;
            uint fm = gT15DefVoxFaceMaskUAV[fCid];
            if (fm != 0u) {
                gT15DefVoxFaceMaskUAV[fCid] = 0u;
                while (fm != 0u) {
                    uint face = firstbitlow(fm);
                    fm &= (fm - 1u);
                    gT15DefVoxGeomUAV[fCid * 6u + face] = 0ull;
                }
            }
        }
        m = hi;
        while (m != 0u) {
            uint bit = 32u + firstbitlow(m);
            m &= (m - 1u);
            uint fx = bx | (bit & 3u);
            uint fy = by | ((bit >> 2u) & 3u);
            uint fz = bz | ((bit >> 4u) & 3u);
            uint fCid = (fz * 64u + fy) * 128u + fx;
            uint fm = gT15DefVoxFaceMaskUAV[fCid];
            if (fm != 0u) {
                gT15DefVoxFaceMaskUAV[fCid] = 0u;
                while (fm != 0u) {
                    uint face = firstbitlow(fm);
                    fm &= (fm - 1u);
                    gT15DefVoxGeomUAV[fCid * 6u + face] = 0ull;
                }
            }
        }
    }

    // 2. Mask out touched chunks from static live bitfield (preserving untouched neighbor chunks sharing a boundary brick!)
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);
    uint64_t staticMask = gT15BitStatic64[bId];
    uint64_t liveMask = staticMask;
    if (staticMask != 0ull) {
        uint64_t brickChunks = gT15BrickChunkMask64[bId];
        if ((brickChunks & touchedMask) != 0ull) {
            if ((brickChunks & (~touchedMask)) == 0ull) {
                liveMask = 0ull;
            } else {
                uint bBase = gT15BrickBase[bId];
                uint64_t remBits = staticMask;
                while (remBits != 0ull) {
                    uint lo32 = uint(remBits);
                    uint bit = (lo32 != 0u) ? firstbitlow(lo32) : (32u + firstbitlow(uint(remBits >> 32)));
                    remBits &= (remBits - 1ull);
                    uint occIdx = bBase + bitRankU64Vox(staticMask, bit);
                    uint packed = gT15OccCellRange[occIdx];
                    uint start = packed >> 4u;
                    uint cnt = packed & 15u;
                    bool hasUntouched = false;
                    for (uint q = start; q < start + cnt; q++) {
                        uint sChunk = (gT15BitSurfCell[q] >> 26u) & 63u;
                        if (((touchedMask >> sChunk) & 1ull) == 0ull) {
                            hasUntouched = true;
                            break;
                        }
                    }
                    if (!hasUntouched) {
                        liveMask &= ~(1ull << bit);
                    }
                }
            }
        }
    }
    gT15BitLive64UAV[bId] = liveMask;
}

void packOct8Gpu(float3 n, out uint qx, out uint qy) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-8f) l1 = 1.0f;
    float ox = n.x / l1, oy = n.y / l1;
    if (n.z < 0.0f) {
        float t0 = (1.0f - abs(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
        float t1 = (1.0f - abs(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
        ox = t0; oy = t1;
    }
    qx = clamp(uint(floor((ox * 0.5f + 0.5f) * 255.0f + 0.5f)), 0u, 255u);
    qy = clamp(uint(floor((oy * 0.5f + 0.5f) * 255.0f + 0.5f)), 0u, 255u);
}

void clampBaryGpu(float u, float v, out float cu, out float cv) {
    if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f) { cu = u; cv = v; return; }
    cu = max(0.0f, u);
    cv = max(0.0f, v);
    if (cu + cv > 1.0f) {
        float s = (cu + cv - 1.0f) * 0.5f;
        cu = saturate(cu - s);
        cv = saturate(1.0f - cu);
    }
}

uint dominantFaceIdx(float3 n) {
    float ax = abs(n.x), ay = abs(n.y), az = abs(n.z);
    if (ax >= ay && ax >= az) return (n.x >= 0.0f) ? 0u : 1u;
    if (ay >= az)             return (n.y >= 0.0f) ? 2u : 3u;
    return (n.z >= 0.0f) ? 4u : 5u;
}

void writeDefFaceSlot(uint fCid, uint face, uint lx4, uint ly4, uint lz4, float3 n, uint dsBit, uint radIdx, uint w1) {
    uint qx, qy;
    packOct8Gpu(n, qx, qy);
    uint w0 = lx4 | (ly4 << 4u) | (lz4 << 8u) | (qx << 12u) | (qy << 20u) | (dsBit << 28u) | (radIdx << 29u);
    uint64_t packed = (uint64_t(w0) << 32) | uint64_t(w1);
    InterlockedMax(gT15DefVoxGeomUAV[fCid * 6u + face], packed);
}

void emitDefVoxelGpu(int3 fc, float3 p, float u, float v, TriData tr, float3 un, float3 gMin, float3 fInv, float radM) {
    float w = 1.0f - u - v;
    float3 tint = unpackRGB9E5(tr.tintPacked);
    float3 alb = float3(0.72f, 0.72f, 0.72f) * tint;
    if (tr.texLayer >= 0) {
        float2 uv = tr.uv0 * w + tr.uv1 * u + tr.uv2 * v;
        float4 tx = gT15Atlas.SampleLevel(gLinearSmp, float3(uv, float(tr.texLayer)), 0.0f);
        if (((tr.flags & 2u) != 0u) && tx.a < 0.42f) return;
        alb = pow(max(tx.rgb, 0.0f), 2.2f) * tint;
    }

    float3 fracP = saturate((p - gMin) * fInv - float3(fc));
    uint lx4 = min(15u, uint(floor(fracP.x * 16.0f)));
    uint ly4 = min(15u, uint(floor(fracP.y * 16.0f)));
    uint lz4 = min(15u, uint(floor(fracP.z * 16.0f)));
    uint dsBit = (tr.flags & 1u);
    uint radIdx = clamp(uint(floor((clamp(radM, 0.06f, 0.18f) - 0.06f) * 50.0f + 0.5f)), 0u, 6u);
    uint w1 = packRGB9E5(alb);

    uint bId = uint(((fc.z >> 2) * 16 + (fc.y >> 2)) * 32 + (fc.x >> 2));
    uint bit = uint(((fc.z & 3) << 4) | ((fc.y & 3) << 2) | (fc.x & 3));
    InterlockedOr(gT15DefFine32UAV[bId * 2u + (bit >> 5u)], 1u << (bit & 31u));

    uint fCid = uint((fc.z * 64 + fc.y) * 128 + fc.x);
    uint face = dominantFaceIdx(un);
    uint faceBits = (1u << face);
    writeDefFaceSlot(fCid, face, lx4, ly4, lz4, un, dsBit, radIdx, w1);
    if (dsBit != 0u) {
        uint oppFace = face ^ 1u;
        faceBits |= (1u << oppFace);
        writeDefFaceSlot(fCid, oppFace, lx4, ly4, lz4, -un, 1u, radIdx, w1);
    }
    InterlockedOr(gT15DefVoxFaceMaskUAV[fCid], faceBits);
}

void voxTestSingleCell(int3 fc, float3 a, float3 b, float3 c, float3 e1, float3 e2, float3 un,
                       float dPlane, float planeTol, float d00, float d01, float d11, float invDen,
                       float3 gMin, float3 fInv, float3 cellSz, float3 halfCell, float triArea, float cellPlaneArea, TriData tr) {
    float3 cP = gMin + (float3(fc) + 0.5f) * cellSz;
    float sd = dot(un, cP) - dPlane;
    if (abs(sd) > planeTol) return;
    float3 q = cP - un * sd;
    float3 v2 = q - a;
    float d20 = dot(v2, e1), d21 = dot(v2, e2);
    float uRaw = (d11 * d20 - d01 * d21) * invDen;
    float vRaw = (d00 * d21 - d01 * d20) * invDen;
    float u = uRaw, v = vRaw;
    bool interior = true;
    float3 p = q;
    if (u < 0.0f || v < 0.0f || u + v > 1.0f) {
        interior = false;
        clampBaryGpu(uRaw, vRaw, u, v);
        p = a * (1.0f - u - v) + b * u + c * v;
        if (any(abs(p - cP) > halfCell)) return;
    }
    float areaR = sqrt(min(triArea, cellPlaneArea) * (1.0f / 3.14159265f)) * 1.05f;
    float coverR = (interior && triArea > cellPlaneArea * 0.75f) ? 0.162f : 0.0f;
    float radM = clamp(max(coverR, areaR + 0.025f), 0.06f, 0.18f);
    emitDefVoxelGpu(fc, p, u, v, tr, un, gMin, fInv, radM);
}

// Step 2a of GPU Bit-Surfel Re-Voxelization: Direct fast path for small/medium tris (<= 24 2D cells); queue 64-cell tiles for large tris!
[numthreads(64, 1, 1)]
void csBitVoxelizeDeformed(uint3 id : SV_DispatchThreadID) {
    uint tid = id.x;
    if (tid >= counts.z) return;
    uint triIdx = gT15TriIds[tid];
    uint po = triIdx * 9u;

    float3 a = float3(gT15DefPosSRV[po + 0u], gT15DefPosSRV[po + 1u], gT15DefPosSRV[po + 2u]);
    float3 b = float3(gT15DefPosSRV[po + 3u], gT15DefPosSRV[po + 4u], gT15DefPosSRV[po + 5u]);
    float3 c = float3(gT15DefPosSRV[po + 6u], gT15DefPosSRV[po + 7u], gT15DefPosSRV[po + 8u]);

    float3 e1 = b - a;
    float3 e2 = c - a;
    float3 cr = cross(e1, e2);
    float nl = length(cr);
    if (nl < 1e-8f) return;
    float triArea = nl * 0.5f;
    float3 un = cr / nl;

    const int3 fDim = int3(128, 64, 96);
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    float3 gMax = gMin + float3(fDim) * cellSz;

    float3 tMin = min(a, min(b, c));
    float3 tMax = max(a, max(b, c));
    if (any(tMax < gMin) || any(tMin >= gMax)) return;

    int3 i0 = clamp(int3(floor((tMin - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
    int3 i1 = clamp(int3(floor((tMax - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
    TriData tr = gT15DefTrisSRV[triIdx];

    // Fast path 1: triangle fits inside a single fine voxel (~70% of Sponza tris)
    if (all(i0 == i1)) {
        float3 ctr = (a + b + c) * (1.0f / 3.0f);
        if (all(ctr >= gMin) && all(ctr < gMax)) {
            float halfDiag = 0.5f * length(tMax - tMin);
            float areaR = sqrt(triArea * (1.0f / 3.14159265f)) * 1.05f;
            float radM = clamp(max(halfDiag * 1.10f + 0.025f, areaR), 0.06f, 0.18f);
            emitDefVoxelGpu(i0, ctr, 1.0f / 3.0f, 1.0f / 3.0f, tr, un, gMin, fInv, radM);
        }
        return;
    }

    float3 aun = abs(un);
    int3 sp = i1 - i0 + int3(1, 1, 1);
    uint dom = (aun.x >= aun.y && aun.x >= aun.z) ? 0u : ((aun.y >= aun.z) ? 1u : 2u);
    uint n2D = (dom == 0u) ? uint(sp.y * sp.z) : ((dom == 1u) ? uint(sp.x * sp.z) : uint(sp.x * sp.y));

    // Large triangle offload: split 2D grid into 64-cell tiles for full-GPU parallel csBitVoxelizeLarge (eliminates single-thread serial tail!)
    if (n2D > 24u) {
        uint nTiles = (n2D + 63u) >> 6u;
        uint baseTile = 0u;
        InterlockedAdd(gT15ActiveCountUAV[1], nTiles, baseTile);
        for (uint t = 0u; t < nTiles; t++) {
            uint slot = baseTile + t;
            if (slot < 131072u) {
                gT15LargeTilesUAV[slot] = uint2(triIdx, t * 64u);
            }
        }
        return;
    }

    // Fast path 2: small/medium multi-voxel triangle (<= 24 2D cells) processed directly
    float3 halfCell = cellSz * 0.54f;
    float dPlane = dot(un, a);
    float planeTol = dot(halfCell, aun);
    float cellPlaneArea = (cellSz.x * cellSz.y + cellSz.y * cellSz.z + cellSz.z * cellSz.x) * (1.0f / 3.0f);
    float d00 = dot(e1, e1), d01 = dot(e1, e2), d11 = dot(e2, e2);
    float denom = d00 * d11 - d01 * d01;
    if (abs(denom) < 1e-12f) return;
    float invDen = 1.0f / denom;

    if (dom == 0u) {
        float invNx = 1.0f / un.x;
        int spanX = max(1, int(ceil(planeTol * abs(invNx) * fInv.x)));
        for (int iz = i0.z; iz <= i1.z; iz++) {
            float czP = gMin.z + (float(iz) + 0.5f) * cellSz.z;
            for (int iy = i0.y; iy <= i1.y; iy++) {
                float cyP = gMin.y + (float(iy) + 0.5f) * cellSz.y;
                int ixMid = int(floor(((dPlane - un.y * cyP - un.z * czP) * invNx - gMin.x) * fInv.x));
                int xLo = max(i0.x, ixMid - spanX), xHi = min(i1.x, ixMid + spanX);
                for (int ix = xLo; ix <= xHi; ix++)
                    voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
            }
        }
    } else if (dom == 1u) {
        float invNy = 1.0f / un.y;
        int spanY = max(1, int(ceil(planeTol * abs(invNy) * fInv.y)));
        for (int iz = i0.z; iz <= i1.z; iz++) {
            float czP = gMin.z + (float(iz) + 0.5f) * cellSz.z;
            for (int ix = i0.x; ix <= i1.x; ix++) {
                float cxP = gMin.x + (float(ix) + 0.5f) * cellSz.x;
                int iyMid = int(floor(((dPlane - un.x * cxP - un.z * czP) * invNy - gMin.y) * fInv.y));
                int yLo = max(i0.y, iyMid - spanY), yHi = min(i1.y, iyMid + spanY);
                for (int iy = yLo; iy <= yHi; iy++)
                    voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
            }
        }
    } else {
        float invNz = 1.0f / un.z;
        int spanZ = max(1, int(ceil(planeTol * abs(invNz) * fInv.z)));
        for (int iy = i0.y; iy <= i1.y; iy++) {
            float cyP = gMin.y + (float(iy) + 0.5f) * cellSz.y;
            for (int ix = i0.x; ix <= i1.x; ix++) {
                float cxP = gMin.x + (float(ix) + 0.5f) * cellSz.x;
                int izMid = int(floor(((dPlane - un.x * cxP - un.y * cyP) * invNz - gMin.z) * fInv.z));
                int zLo = max(i0.z, izMid - spanZ), zHi = min(i1.z, izMid + spanZ);
                for (int iz = zLo; iz <= zHi; iz++)
                    voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
            }
        }
    }
}

[numthreads(1, 1, 1)]
void csBitVoxPrepLarge(uint3 id : SV_DispatchThreadID) {
    uint nTiles = min(gT15ActiveCountUAV[1], 131072u);
    gT15ActiveCountUAV[8]  = nTiles;
    gT15ActiveCountUAV[9]  = 1u;
    gT15ActiveCountUAV[10] = 1u;
}

// Step 2b: Parallel tiled voxelization for large triangles (64 threads per tile across all SMs!)
[numthreads(64, 1, 1)]
void csBitVoxelizeLarge(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint2 tile = gT15LargeTilesUAV[wid.x];
    uint triIdx = tile.x;
    uint cellIdx = tile.y + lid.x;
    uint po = triIdx * 9u;

    float3 a = float3(gT15DefPosSRV[po + 0u], gT15DefPosSRV[po + 1u], gT15DefPosSRV[po + 2u]);
    float3 b = float3(gT15DefPosSRV[po + 3u], gT15DefPosSRV[po + 4u], gT15DefPosSRV[po + 5u]);
    float3 c = float3(gT15DefPosSRV[po + 6u], gT15DefPosSRV[po + 7u], gT15DefPosSRV[po + 8u]);

    float3 e1 = b - a;
    float3 e2 = c - a;
    float3 cr = cross(e1, e2);
    float nl = length(cr);
    if (nl < 1e-8f) return;
    float triArea = nl * 0.5f;
    float3 un = cr / nl;

    const int3 fDim = int3(128, 64, 96);
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;

    float3 tMin = min(a, min(b, c));
    float3 tMax = max(a, max(b, c));
    int3 i0 = clamp(int3(floor((tMin - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
    int3 i1 = clamp(int3(floor((tMax - gMin) * fInv)), int3(0, 0, 0), fDim - int3(1, 1, 1));
    int3 sp = i1 - i0 + int3(1, 1, 1);

    float3 aun = abs(un);
    uint dom = (aun.x >= aun.y && aun.x >= aun.z) ? 0u : ((aun.y >= aun.z) ? 1u : 2u);
    uint n2D = (dom == 0u) ? uint(sp.y * sp.z) : ((dom == 1u) ? uint(sp.x * sp.z) : uint(sp.x * sp.y));
    if (cellIdx >= n2D) return;

    float3 halfCell = cellSz * 0.54f;
    float dPlane = dot(un, a);
    float planeTol = dot(halfCell, aun);
    float cellPlaneArea = (cellSz.x * cellSz.y + cellSz.y * cellSz.z + cellSz.z * cellSz.x) * (1.0f / 3.0f);
    float d00 = dot(e1, e1), d01 = dot(e1, e2), d11 = dot(e2, e2);
    float denom = d00 * d11 - d01 * d01;
    if (abs(denom) < 1e-12f) return;
    float invDen = 1.0f / denom;
    TriData tr = gT15DefTrisSRV[triIdx];

    if (dom == 0u) {
        int iz = i0.z + int(cellIdx / uint(sp.y));
        int iy = i0.y + int(cellIdx % uint(sp.y));
        float czP = gMin.z + (float(iz) + 0.5f) * cellSz.z;
        float cyP = gMin.y + (float(iy) + 0.5f) * cellSz.y;
        float invNx = 1.0f / un.x;
        int spanX = max(1, int(ceil(planeTol * abs(invNx) * fInv.x)));
        int ixMid = int(floor(((dPlane - un.y * cyP - un.z * czP) * invNx - gMin.x) * fInv.x));
        int xLo = max(i0.x, ixMid - spanX), xHi = min(i1.x, ixMid + spanX);
        for (int ix = xLo; ix <= xHi; ix++)
            voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
    } else if (dom == 1u) {
        int iz = i0.z + int(cellIdx / uint(sp.x));
        int ix = i0.x + int(cellIdx % uint(sp.x));
        float czP = gMin.z + (float(iz) + 0.5f) * cellSz.z;
        float cxP = gMin.x + (float(ix) + 0.5f) * cellSz.x;
        float invNy = 1.0f / un.y;
        int spanY = max(1, int(ceil(planeTol * abs(invNy) * fInv.y)));
        int iyMid = int(floor(((dPlane - un.x * cxP - un.z * czP) * invNy - gMin.y) * fInv.y));
        int yLo = max(i0.y, iyMid - spanY), yHi = min(i1.y, iyMid + spanY);
        for (int iy = yLo; iy <= yHi; iy++)
            voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
    } else {
        int iy = i0.y + int(cellIdx / uint(sp.x));
        int ix = i0.x + int(cellIdx % uint(sp.x));
        float cyP = gMin.y + (float(iy) + 0.5f) * cellSz.y;
        float cxP = gMin.x + (float(ix) + 0.5f) * cellSz.x;
        float invNz = 1.0f / un.z;
        int spanZ = max(1, int(ceil(planeTol * abs(invNz) * fInv.z)));
        int izMid = int(floor(((dPlane - un.x * cxP - un.y * cyP) * invNz - gMin.z) * fInv.z));
        int zLo = max(i0.z, izMid - spanZ), zHi = min(i1.z, izMid + spanZ);
        for (int iz = zLo; iz <= zHi; iz++)
            voxTestSingleCell(int3(ix, iy, iz), a, b, c, e1, e2, un, dPlane, planeTol, d00, d01, d11, invDen, gMin, fInv, cellSz, halfCell, triArea, cellPlaneArea, tr);
    }
}

// Step 3 of GPU Bit-Surfel Re-Voxelization: Refresh 2-level coarse masks + compact active dynamic bricks
[numthreads(32, 1, 1)]
void csBitVoxFinalize(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint bId = wid.x * 32u + lid.x;
    uint combBit = 0u;
    uint dynBit = 0u;
    bool hasDyn = false;

    if (bId < 12288u) {
        uint64_t liveMask = gT15BitLive64UAV[bId];
        uint lo = gT15DefFine32UAV[bId * 2u];
        uint hi = gT15DefFine32UAV[bId * 2u + 1u];
        hasDyn = ((lo | hi) != 0u);
        if (hasDyn || liveMask != 0ull) combBit = 1u << lid.x;
        if (hasDyn) dynBit = 1u << lid.x;
    }

    uint combWord = WaveActiveBitOr(combBit);
    uint dynWord  = WaveActiveBitOr(dynBit);
    if (lid.x == 0u && wid.x < 384u) {
        gT15BitCoarse32UAV[wid.x] = combWord;
        gT15DefCoarse32UAV[wid.x] = dynWord;
    }

    if (dynWord != 0u) {
        uint nWave = countbits(dynWord);
        uint baseSlot = 0u;
        if (lid.x == 0u) {
            InterlockedAdd(gT15ActiveCountUAV[0], nWave, baseSlot);
        }
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (hasDyn) {
            uint localOff = countbits(dynWord & ((1u << lid.x) - 1u));
            gT15ActiveBricksUAV[baseSlot + localOff] = bId;
        }
    }
}

[numthreads(1, 1, 1)]
void csBitVoxPrepIndirect(uint3 id : SV_DispatchThreadID) {
    uint nActive = min(gT15ActiveCountUAV[0], 12288u);
    gT15ActiveCountUAV[4] = nActive;
    gT15ActiveCountUAV[5] = 1u;
    gT15ActiveCountUAV[6] = 1u;
}

#endif // TEST15_VOX

#ifdef TEST15_TRACE

StructuredBuffer<uint>       gT15R_DefFine32        : register(t0);
StructuredBuffer<uint>       gT15R_DefCoarse32      : register(t1);
StructuredBuffer<uint64_t>   gT15R_DefVoxGeom       : register(t2);
StructuredBuffer<EvalSurfel> gT15R_EvalSurfels      : register(t3);
StructuredBuffer<uint>       gT15R_DefVoxRadSRV     : register(t4);
StructuredBuffer<uint>       gT15R_ActiveBricks     : register(t5);
StructuredBuffer<uint64_t>   gT15R_BitFineLive64    : register(t6);
StructuredBuffer<uint64_t>   gT15R_BitFineStatic64  : register(t7);
StructuredBuffer<uint>       gT15R_BitCoarse32      : register(t8);
StructuredBuffer<uint>       gT15R_BitBrickBase     : register(t9);
StructuredBuffer<uint>       gT15R_OccCellRange     : register(t10);
StructuredBuffer<uint2>      gT15R_BitSurfGeom      : register(t11);
StructuredBuffer<uint>       gT15R_BitSurfCell      : register(t12);
StructuredBuffer<uint>       gT15R_BitSurfRadSRV    : register(t13);
StructuredBuffer<uint2>      gT15R_ProbeGridSRV     : register(t14);
Texture2D<float>             gT15R_ShadowMap        : register(t15);
StructuredBuffer<uint64_t>   gT15R_BrickChunkMask64 : register(t16);
StructuredBuffer<uint>       gT15R_DefVoxFaceMask   : register(t17);

RWStructuredBuffer<float4>   gT15R_GiIrradOut       : register(u0);
RWStructuredBuffer<float4>   gT15R_PtAccum          : register(u1);
RWStructuredBuffer<uint>     gT15R_BitSurfRadUAV    : register(u2);
RWStructuredBuffer<uint2>    gT15R_ProbeGridUAV     : register(u3);
RWStructuredBuffer<uint>     gT15R_DefVoxRadUAV     : register(u4);

uint bitRankU64T15(uint64_t m, uint bit) {
    uint mLo = uint(m);
    if (bit < 32u) return countbits(mLo & ((1u << bit) - 1u));
    return countbits(mLo) + countbits(uint(m >> 32) & ((1u << (bit - 32u)) - 1u));
}

uint64_t loadDefFine64(uint bId) {
    return uint64_t(gT15R_DefFine32[bId * 2u]) | (uint64_t(gT15R_DefFine32[bId * 2u + 1u]) << 32);
}

float3 sampleProbeGridT15(float3 p, float3 n) {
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

    float3 acc = 0.0f, accFb = 0.0f;
    float wSum = 0.0f, wFb = 0.0f;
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
                float4 px = unpackHalf4(gT15R_ProbeGridSRV[base + fx]);
                float4 py = unpackHalf4(gT15R_ProbeGridSRV[base + fy]);
                float4 pz = unpackHalf4(gT15R_ProbeGridSRV[base + fz]);
                float valid = max(max(px.w, py.w), pz.w);
                if (valid > 0.5f) {
                    float3 prPos = gMin + (float3(cx, cy, cz) + 0.5f) * cellSz;
                    float3 toPr = prPos - p;
                    float3 dirPr = toPr / max(length(toPr), 1e-4f);
                    float wDir = max(0.05f, dot(dirPr, n) * 0.5f + 0.5f);
                    float wSide = wDir * wDir;
                    float3 col = px.rgb * n2.x + py.rgb * n2.y + pz.rgb * n2.z;
                    float w = wTri * wSide;
                    acc += w * col; wSum += w;
                    accFb += wTri * col; wFb += wTri;
                }
            }
        }
    }
    if (wSum > 1e-5f) return acc / wSum;
    return accFb / max(wFb, 1e-5f);
}

float3 genGiRayDirT15(uint surfelIdx, uint rayIdx, uint raysPerSurfel, uint frameIdx, float3 normal) {
    uint gx, gy;
    float invGx, invGy;
    if (raysPerSurfel == 8u) {
        gx = rayIdx & 3u; gy = rayIdx >> 2u; invGx = 0.25f; invGy = 0.5f;
    } else if (raysPerSurfel == 16u) {
        gx = rayIdx & 3u; gy = rayIdx >> 2u; invGx = 0.25f; invGy = 0.25f;
    } else if (raysPerSurfel == 32u) {
        gx = rayIdx & 7u; gy = rayIdx >> 3u; invGx = 0.125f; invGy = 0.25f;
    } else if (raysPerSurfel == 64u) {
        gx = rayIdx & 7u; gy = rayIdx >> 3u; invGx = 0.125f; invGy = 0.125f;
    } else if (raysPerSurfel == 128u) {
        gx = rayIdx & 15u; gy = rayIdx >> 4u; invGx = 0.0625f; invGy = 0.125f;
    } else {
        gx = rayIdx & 15u; gy = rayIdx >> 4u; invGx = 0.0625f; invGy = 0.0625f;
    }
    float h0 = hashU32(surfelIdx * 1973u + rayIdx * 26699u + 17u);
    float h1 = hashU32(surfelIdx * 7919u + rayIdx * 104729u + 31u);
    float j0 = frac(h0 + float(frameIdx) * 0.754877666f);
    float j1 = frac(h1 + float(frameIdx) * 0.569840291f);
    float u1 = clamp((float(gy) + j0) * invGy, 0.001f, 0.999f);
    float phi = 6.2831853f * frac((float(gx) + j1) * invGx + float(frameIdx) * 0.61803399f);
    return sampleHemi(normal, u1, phi);
}

float3 waveReduce8T15(float3 v, uint lane) {
    v += WaveReadLaneAt(v, lane ^ 1u);
    v += WaveReadLaneAt(v, lane ^ 2u);
    v += WaveReadLaneAt(v, lane ^ 4u);
    return v;
}

float3 waveReduce16T15(float3 v, uint lane) {
    v += WaveReadLaneAt(v, lane ^ 1u);
    v += WaveReadLaneAt(v, lane ^ 2u);
    v += WaveReadLaneAt(v, lane ^ 4u);
    v += WaveReadLaneAt(v, lane ^ 8u);
    return v;
}

// Fast sun-shadow ray against dynamic deformed/shattered 96 KB bitfield ONLY
bool traceDefBitShadow15(float3 ro, float3 rd, float tMax) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 fDim = int3(128, 64, 96);
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(fDim) * cellSz;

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
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.05f));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return false;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);
    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);
    float3 fTDelta = abs(cellSz * invD);
    float tCur = tEnter;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);
        uint cWord = gT15R_DefCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            uint64_t dynMask = loadDefFine64(bId);
            if (dynMask != 0ull) {
                int3 fBase = cCell * 4;
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    if (((dynMask >> bit) & 1ull) != 0ull) {
                        int3 fc = fBase + lCell;
                        uint fCid = uint((fc.z * 64 + fc.y) * 128 + fc.x);
                        uint fm = gT15R_DefVoxFaceMask[fCid];
                        float3 voxelMin = gMin + float3(fc) * cellSz;
                        while (fm != 0u) {
                            uint face = firstbitlow(fm);
                            fm &= (fm - 1u);
                            uint64_t pk = gT15R_DefVoxGeom[fCid * 6u + face];
                            if (pk == 0ull) continue;
                            UnpackedBitSurf us = unpackBitSurf(uint2(uint(pk >> 32), uint(pk)));
                            float dn = dot(rd, us.nor);
                            if (abs(dn) < 1e-4f) continue;
                            float3 sp = voxelMin + us.localFrac * cellSz;
                            float t = dot(sp - ro, us.nor) / dn;
                            if (t <= 0.10f || t >= tExit) continue;
                            float3 hp = ro + rd * t;
                            if (any(hp < voxelMin - 0.015f) || any(hp > voxelMin + cellSz + 0.015f)) continue;
                            float3 dv = hp - sp;
                            if (dot(dv, dv) <= us.rad * us.rad) return true;
                        }
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (tFNext >= tCellExit) break;
                    if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
                    else if (fTNext.y <= fTNext.z)                    { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
                    else                                              { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
                    if (any(lCell < int3(0, 0, 0)) || any(lCell > int3(3, 3, 3))) break;
                }
            }
        }
        if (tCellExit >= tExit) break;
        tCur = tCellExit;
        if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
        else if (cTNext.y <= cTNext.z)                    { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
        else                                              { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
        if (any(cCell < int3(0, 0, 0)) || any(cCell >= cDim)) break;
    }
    return false;
}

// Sun-shadow ray against COMBINED live static + dynamic deformed/shattered 96 KB bitfields
bool traceCombinedBitShadow15(float3 ro, float3 rd, float tMax, uint64_t touchedMask) {
    float3 gMin = gridMin_giStr.xyz;
    float3 fInv = fineInv_alpha.xyz;
    float3 cellSz = 1.0f / fInv;
    const int3 fDim = int3(128, 64, 96);
    const int3 cDim = int3(32, 16, 24);
    float3 cInv = fInv * 0.25f;
    float3 cCellSz = cellSz * 4.0f;
    float3 gMax = gMin + float3(fDim) * cellSz;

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
    float tEnter = max(max(tlo.x, tlo.y), max(tlo.z, 0.05f));
    float tExit = min(min(thi.x, thi.y), min(thi.z, tMax));
    if (tEnter >= tExit) return false;

    int3 stepSign = int3(rd.x >= 0.0f ? 1 : -1, rd.y >= 0.0f ? 1 : -1, rd.z >= 0.0f ? 1 : -1);
    float3 stepOff = float3(rd.x >= 0.0f ? 1.0f : 0.0f, rd.y >= 0.0f ? 1.0f : 0.0f, rd.z >= 0.0f ? 1.0f : 0.0f);
    float3 pStart = ro + rd * (tEnter + 1e-4f);
    int3 cCell = clamp(int3(floor((pStart - gMin) * cInv)), int3(0, 0, 0), cDim - int3(1, 1, 1));
    float3 cTNext = (gMin + (float3(cCell) + stepOff) * cCellSz - ro) * invD;
    float3 cTDelta = abs(cCellSz * invD);
    float3 fTDelta = abs(cellSz * invD);
    float tCur = tEnter;

    for (int cs = 0; cs < 72; cs++) {
        float tCellExit = min(min(cTNext.x, min(cTNext.y, cTNext.z)), tExit);
        uint bId = uint((cCell.z * 16 + cCell.y) * 32 + cCell.x);
        uint cWord = gT15R_BitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            uint64_t liveMask = gT15R_BitFineLive64[bId];
            uint64_t dynMask = loadDefFine64(bId);
            uint64_t combMask = liveMask | dynMask;
            if (combMask != 0ull) {
                uint64_t staticMask = (liveMask != 0ull) ? gT15R_BitFineStatic64[bId] : 0ull;
                uint bBase = (liveMask != 0ull) ? gT15R_BitBrickBase[bId] : 0u;
                int3 fBase = cCell * 4;
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    if (((combMask >> bit) & 1ull) != 0ull) {
                        int3 fc = fBase + lCell;
                        float3 voxelMin = gMin + float3(fc) * cellSz;
                        float3 cellMin = voxelMin - 0.015f;
                        float3 cellMax = voxelMin + cellSz + 0.015f;
                        if (((liveMask >> bit) & 1ull) != 0ull) {
                            uint occIdx = bBase + bitRankU64T15(staticMask, bit);
                            uint packed = gT15R_OccCellRange[occIdx];
                            uint start = packed >> 4u;
                            uint cnt = packed & 15u;
                            for (uint q = start; q < start + cnt; q++) {
                                uint sChunk = (gT15R_BitSurfCell[q] >> 26u) & 63u;
                                if (((touchedMask >> sChunk) & 1ull) != 0ull) continue;
                                UnpackedBitSurf us = unpackBitSurf(gT15R_BitSurfGeom[q]);
                                float dn = dot(rd, us.nor);
                                if (abs(dn) < 1e-4f) continue;
                                float3 sp = voxelMin + us.localFrac * cellSz;
                                float t = dot(sp - ro, us.nor) / dn;
                                if (t <= 0.10f || t >= tExit) continue;
                                float3 hp = ro + rd * t;
                                if (any(hp < cellMin) || any(hp > cellMax)) continue;
                                float3 dv = hp - sp;
                                if (dot(dv, dv) <= us.rad * us.rad) return true;
                            }
                        }
                        if (((dynMask >> bit) & 1ull) != 0ull) {
                            uint fCid = uint((fc.z * 64 + fc.y) * 128 + fc.x);
                            uint fm = gT15R_DefVoxFaceMask[fCid];
                            while (fm != 0u) {
                                uint face = firstbitlow(fm);
                                fm &= (fm - 1u);
                                uint64_t pk = gT15R_DefVoxGeom[fCid * 6u + face];
                                if (pk == 0ull) continue;
                                UnpackedBitSurf us = unpackBitSurf(uint2(uint(pk >> 32), uint(pk)));
                                float dn = dot(rd, us.nor);
                                if (abs(dn) < 1e-4f) continue;
                                float3 sp = voxelMin + us.localFrac * cellSz;
                                float t = dot(sp - ro, us.nor) / dn;
                                if (t <= 0.10f || t >= tExit) continue;
                                float3 hp = ro + rd * t;
                                if (any(hp < cellMin) || any(hp > cellMax)) continue;
                                float3 dv = hp - sp;
                                if (dot(dv, dv) <= us.rad * us.rad) return true;
                            }
                        }
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (tFNext >= tCellExit) break;
                    if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
                    else if (fTNext.y <= fTNext.z)                    { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
                    else                                              { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
                    if (any(lCell < int3(0, 0, 0)) || any(lCell > int3(3, 3, 3))) break;
                }
            }
        }
        if (tCellExit >= tExit) break;
        tCur = tCellExit;
        if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
        else if (cTNext.y <= cTNext.z)                    { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
        else                                              { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
        if (any(cCell < int3(0, 0, 0)) || any(cCell >= cDim)) break;
    }
    return false;
}

// Shared static-shadow-map + fine-voxel moved-occluder + dynamic-bitfield sun visibility (ZERO shadow-map re-renders!)
float evalDefSunVis15(float3 p, float3 n, uint64_t touchedMask) {
    // Fast path when all 60 chunks moved: static live mask is empty, so only the dynamic bitfield exists
    if ((touchedMask & 0x0FFFFFFFFFFFFFFFull) == 0x0FFFFFFFFFFFFFFFull) {
        return traceDefBitShadow15(p + n * 0.06f, sunDir_int.xyz, 45.0f) ? 0.0f : 1.0f;
    }
    float3 rel = (p + n * 0.04f) - shOrigin_halfE.xyz;
    float halfE = shOrigin_halfE.w;
    float sx = dot(rel, shRight_dSpan.xyz) / halfE;
    float sy = dot(rel, shUp_shRes.xyz) / halfE;
    float sz = (dot(rel, shFwd_skyB.xyz) / shRight_dSpan.w) * 0.5f + 0.5f;
    float vis = 1.0f;
    bool tracedCombined = false;
    if (abs(sx) <= 0.99f && abs(sy) <= 0.99f && sz > 0.0f && sz < 1.0f) {
        float2 uv = float2(sx * 0.5f + 0.5f, 0.5f - sy * 0.5f);
        float zRef = saturate(sz - sunCol_bias.w);
        vis = gT15R_ShadowMap.SampleCmpLevelZero(gShadowSmp, uv, zRef);
        if (vis < 0.99f) {
            int2 texel = clamp(int2(uv * shUp_shRes.w), int2(0, 0), int2(int(shUp_shRes.w) - 1, int(shUp_shRes.w) - 1));
            float smZ = gT15R_ShadowMap.Load(int3(texel, 0));
            if (smZ < zRef) {
                float3 pOcc = shOrigin_halfE.xyz
                            + shRight_dSpan.xyz * (sx * halfE)
                            + shUp_shRes.xyz    * (sy * halfE)
                            + shFwd_skyB.xyz    * ((smZ - 0.5f) * 2.0f * shRight_dSpan.w);
                int3 occCell = clamp(int3(floor((pOcc - gridMin_giStr.xyz) * fineInv_alpha.xyz)), int3(0, 0, 0), int3(127, 63, 95));
                uint occBid = uint(((occCell.z >> 2) * 16 + (occCell.y >> 2)) * 32 + (occCell.x >> 2));
                if ((gT15R_BrickChunkMask64[occBid] & touchedMask) != 0ull) {
                    uint occBit = uint(((occCell.z & 3) << 4) | ((occCell.y & 3) << 2) | (occCell.x & 3));
                    uint64_t occLive = gT15R_BitFineLive64[occBid];
                    bool occMoved = (((occLive >> occBit) & 1ull) == 0ull);
                    if (!occMoved) {
                        uint64_t occStat = gT15R_BitFineStatic64[occBid];
                        if (((occStat >> occBit) & 1ull) != 0ull) {
                            uint occIdx = gT15R_BitBrickBase[occBid] + bitRankU64T15(occStat, occBit);
                            uint packed = gT15R_OccCellRange[occIdx];
                            uint s0 = packed >> 4u;
                            uint sc = packed & 15u;
                            for (uint oq = s0; oq < s0 + sc; oq++) {
                                uint oChunk = (gT15R_BitSurfCell[oq] >> 26u) & 63u;
                                if (((touchedMask >> oChunk) & 1ull) != 0ull) { occMoved = true; break; }
                            }
                        }
                    }
                    if (occMoved) {
                        vis = traceCombinedBitShadow15(p + n * 0.06f, sunDir_int.xyz, 45.0f, touchedMask) ? 0.0f : 1.0f;
                        tracedCombined = true;
                    }
                }
            }
        }
        if (vis > 0.01f && !tracedCombined) {
            if (traceDefBitShadow15(p + n * 0.06f, sunDir_int.xyz, 45.0f)) vis = 0.0f;
        }
    }
    return vis;
}

// Relight all active dynamic voxels (6-face oriented surfels via ExecuteIndirect over nActive bricks, 64 threads/brick)
[numthreads(64, 1, 1)]
void csDefVoxRelight(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint bId = gT15R_ActiveBricks[wid.x];
    uint bit = lid.x;
    uint64_t dynMask = loadDefFine64(bId);
    if (((dynMask >> bit) & 1ull) == 0ull) return;

    uint cz = bId / 512u;
    uint rem = bId - cz * 512u;
    uint cy = rem / 32u;
    uint cx = rem - cy * 32u;
    uint fx = (cx << 2u) | (bit & 3u);
    uint fy = (cy << 2u) | ((bit >> 2u) & 3u);
    uint fz = (cz << 2u) | ((bit >> 4u) & 3u);
    uint fCid = (fz * 64u + fy) * 128u + fx;

    uint fm = gT15R_DefVoxFaceMask[fCid];
    if (fm == 0u) return;

    float3 cellSz = 1.0f / fineInv_alpha.xyz;
    float3 voxelMin = gridMin_giStr.xyz + float3(fx, fy, fz) * cellSz;
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);

    while (fm != 0u) {
        uint face = firstbitlow(fm);
        fm &= (fm - 1u);
        uint slot = fCid * 6u + face;
        uint64_t pk = gT15R_DefVoxGeom[slot];
        if (pk == 0ull) {
            gT15R_DefVoxRadUAV[slot] = 0u;
            continue;
        }
        UnpackedBitSurf us = unpackBitSurf(uint2(uint(pk >> 32), uint(pk)));
        float3 p = voxelMin + us.localFrac * cellSz;
        float ndl = max(dot(us.nor, sunDir_int.xyz), 0.0f);
        float3 dirIrr = 0.0f;
        if (ndl > 0.0f) {
            float vis = evalDefSunVis15(p, us.nor, touchedMask);
            dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndl * vis);
        }
        float3 indIrr = (passCfg.y != 0u) ? sampleProbeGridT15(p, us.nor) : 0.0f;
        float3 rad = us.alb * dirIrr + min(us.alb, 0.94f) * indIrr;
        gT15R_DefVoxRadUAV[slot] = packRGB9E5(rad);
    }
}

// Relight untouched static bit-surfels with dynamic shadow casting + un-shadowing (ZERO RT cores, ZERO shadow-map re-render!)
[numthreads(64, 1, 1)]
void csBitRelightDef(uint3 id : SV_DispatchThreadID) {
    uint q = id.x;
    if (q >= counts.y) return;

    uint coord = gT15R_BitSurfCell[q];
    uint sChunk = (coord >> 26u) & 63u;
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);
    if (((touchedMask >> sChunk) & 1ull) != 0ull) {
        gT15R_BitSurfRadUAV[q] = 0u;
        return;
    }

    uint fx = coord & 127u;
    uint fy = (coord >> 7u) & 63u;
    uint fz = (coord >> 13u) & 127u;
    uint bit = (coord >> 20u) & 63u;
    uint bId = ((fz >> 2u) * 16u + (fy >> 2u)) * 32u + (fx >> 2u);
    if (((gT15R_BitFineLive64[bId] >> bit) & 1ull) == 0ull) {
        gT15R_BitSurfRadUAV[q] = 0u;
        return;
    }

    float3 cellSz = 1.0f / fineInv_alpha.xyz;
    UnpackedBitSurf us = unpackBitSurf(gT15R_BitSurfGeom[q]);
    float3 p = gridMin_giStr.xyz + (float3(fx, fy, fz) + us.localFrac) * cellSz;
    float3 n = us.nor;
    float3 alb = us.alb;

    float ndlSun = max(dot(n, sunDir_int.xyz), 0.0f);
    float3 dirIrr = 0.0f;
    if (ndlSun > 0.0f) {
        float vis = evalDefSunVis15(p, n, touchedMask);
        dirIrr = sunCol_bias.rgb * (sunDir_int.w * ndlSun * vis);
    }
    float3 indIrr = (passCfg.y != 0u) ? sampleProbeGridT15(p, n) : 0.0f;
    float3 rad = alb * dirIrr + min(alb, 0.94f) * indIrr;
    gT15R_BitSurfRadUAV[q] = packRGB9E5(rad);
}

// Combined Static Live + Re-Voxelized Dynamic Bit-Surfel GI Ray Traversal
float3 traceBitSurfelU64Def(float3 kp, float3 kn, float3 rd, float tMax, uint64_t touchedMask) {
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
        uint cWord = gT15R_BitCoarse32[bId >> 5u];
        if (((cWord >> (bId & 31u)) & 1u) != 0u) {
            uint64_t liveMask = gT15R_BitFineLive64[bId];
            uint64_t dynMask = loadDefFine64(bId);
            uint64_t combMask = liveMask | dynMask;
            if (combMask != 0ull) {
                uint64_t staticMask = (liveMask != 0ull) ? gT15R_BitFineStatic64[bId] : 0ull;
                uint bBase = (liveMask != 0ull) ? gT15R_BitBrickBase[bId] : 0u;
                int3 fBase = cCell * 4;
                float tInnerExit = min(tCellExit, bestT);
                float3 pF = ro + rd * (tCur + 1e-4f);
                int3 lCell = clamp(int3(floor((pF - gMin) * fInv)) - fBase, int3(0, 0, 0), int3(3, 3, 3));
                float3 fTNext = (gMin + (float3(fBase + lCell) + stepOff) * cellSz - ro) * invD;
                for (int fs = 0; fs < 11; fs++) {
                    uint bit = uint((lCell.z << 4) | (lCell.y << 2) | lCell.x);
                    if (((combMask >> bit) & 1ull) != 0ull) {
                        int3 fc = fBase + lCell;
                        float3 voxelMin = gMin + float3(fc) * cellSz;
                        float3 cellMin = voxelMin - 0.012f;
                        float3 cellMax = voxelMin + cellSz + 0.012f;

                        if (((liveMask >> bit) & 1ull) != 0ull) {
                            uint occIdx = bBase + bitRankU64T15(staticMask, bit);
                            uint packed = gT15R_OccCellRange[occIdx];
                            uint start = packed >> 4u;
                            uint cnt = packed & 15u;
                            for (uint q = start; q < start + cnt; q++) {
                                uint sChunk = (gT15R_BitSurfCell[q] >> 26u) & 63u;
                                if (((touchedMask >> sChunk) & 1ull) != 0ull) continue;
                                UnpackedBitSurf us = unpackBitSurf(gT15R_BitSurfGeom[q]);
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
                                    bestT = t;
                                    hasHit = true;
                                    bestRad = (dn > 0.0f) ? 0.0f : unpackRGB9E5(gT15R_BitSurfRadSRV[q]);
                                }
                            }
                        }

                        if (((dynMask >> bit) & 1ull) != 0ull) {
                            uint fCid = uint((fc.z * 64 + fc.y) * 128 + fc.x);
                            uint fm = gT15R_DefVoxFaceMask[fCid];
                            while (fm != 0u) {
                                uint face = firstbitlow(fm);
                                fm &= (fm - 1u);
                                uint slot = fCid * 6u + face;
                                uint64_t pk = gT15R_DefVoxGeom[slot];
                                if (pk == 0ull) continue;
                                UnpackedBitSurf us = unpackBitSurf(uint2(uint(pk >> 32), uint(pk)));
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
                                    bestT = t;
                                    hasHit = true;
                                    bestRad = (dn > 0.0f) ? 0.0f : unpackRGB9E5(gT15R_DefVoxRadSRV[slot]);
                                }
                            }
                        }
                    }
                    float tFNext = min(fTNext.x, min(fTNext.y, fTNext.z));
                    if (hasHit && bestT <= min(tFNext, tInnerExit) + 0.005f) break;
                    if (tFNext >= tInnerExit) break;
                    if (fTNext.x <= fTNext.y && fTNext.x <= fTNext.z) { lCell.x += stepSign.x; fTNext.x += fTDelta.x; }
                    else if (fTNext.y <= fTNext.z)                    { lCell.y += stepSign.y; fTNext.y += fTDelta.y; }
                    else                                              { lCell.z += stepSign.z; fTNext.z += fTDelta.z; }
                    if (any(lCell < int3(0, 0, 0)) || any(lCell > int3(3, 3, 3))) break;
                }
            }
            if (hasHit && bestT <= tCellExit + 0.001f) break;
        }
        if (tCellExit >= bestT) break;
        tCur = tCellExit;
        if (cTNext.x <= cTNext.y && cTNext.x <= cTNext.z) { cCell.x += stepSign.x; cTNext.x += cTDelta.x; }
        else if (cTNext.y <= cTNext.z)                    { cCell.y += stepSign.y; cTNext.y += cTDelta.y; }
        else                                              { cCell.z += stepSign.z; cTNext.z += cTDelta.z; }
        if (any(cCell < int3(0, 0, 0)) || any(cCell >= cDim)) break;
    }
    return hasHit ? bestRad : (evalSky(rd) * shFwd_skyB.w);
}

[numthreads(32, 1, 1)]
void csBitGiU64Def_8(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint sub = lid.x >> 3u;
    uint r = lid.x & 7u;
    uint i = wid.x * 4u + sub;
    bool alive = i < counts.x;
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);
    float3 contrib = 0.0f;
    if (alive) {
        EvalSurfel s = gT15R_EvalSurfels[i];
        float3 dir = genGiRayDirT15(i, r, 8u, passCfg.x, s.n_ds.xyz);
        contrib = traceBitSurfelU64Def(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, touchedMask);
    }
    float3 sum8 = waveReduce8T15(contrib, lid.x);
    if (r == 0u && alive) {
        float3 sampleIrr = sum8 * (1.0f / 8.0f);
        float4 prev = gT15R_GiIrradOut[i];
        float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
        gT15R_GiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
    }
}

[numthreads(32, 1, 1)]
void csBitGiU64Def_32(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint i = wid.x;
    uint r = lid.x;
    bool alive = i < counts.x;
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);
    float3 contrib = 0.0f;
    if (alive) {
        EvalSurfel s = gT15R_EvalSurfels[i];
        float3 dir = genGiRayDirT15(i, r, 32u, passCfg.x, s.n_ds.xyz);
        contrib = traceBitSurfelU64Def(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, touchedMask);
    }
    float3 sum32 = WaveActiveSum(contrib);
    if (r == 0u && alive) {
        float3 sampleIrr = sum32 * (1.0f / 32.0f);
        float4 prev = gT15R_GiIrradOut[i];
        float alpha = (prev.w < 0.5f || fineInv_alpha.w >= 0.99f) ? 1.0f : fineInv_alpha.w;
        gT15R_GiIrradOut[i] = float4(lerp(prev.rgb, sampleIrr, alpha), 1.0f);
    }
}

[numthreads(32, 1, 1)]
void csBitGiU64DefSweep(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint grp = wid.y * 65535u + wid.x;
    uint rps = max(passCfg.z, 8u);
    uint64_t touchedMask = uint64_t(dims.z) | (uint64_t(dims.w) << 32);
    if (rps == 8u) {
        uint sub = lid.x >> 3u;
        uint r = lid.x & 7u;
        uint i = grp * 4u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gT15R_EvalSurfels[i];
            float3 dir = genGiRayDirT15(i, r, 8u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64Def(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, touchedMask);
        }
        float3 sum8 = waveReduce8T15(contrib, lid.x);
        if (r == 0u && alive) {
            gT15R_GiIrradOut[i] = float4(sum8 * (1.0f / 8.0f), 1.0f);
        }
    } else if (rps == 16u) {
        uint sub = lid.x >> 4u;
        uint r = lid.x & 15u;
        uint i = grp * 2u + sub;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gT15R_EvalSurfels[i];
            float3 dir = genGiRayDirT15(i, r, 16u, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64Def(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, touchedMask);
        }
        float3 sum16 = waveReduce16T15(contrib, lid.x);
        if (r == 0u && alive) {
            gT15R_GiIrradOut[i] = float4(sum16 * (1.0f / 16.0f), 1.0f);
        }
    } else {
        uint chunksPerSurfel = rps >> 5u;
        uint i = grp / chunksPerSurfel;
        uint ch = grp - i * chunksPerSurfel;
        uint r = ch * 32u + lid.x;
        bool alive = i < counts.x;
        float3 contrib = 0.0f;
        if (alive) {
            EvalSurfel s = gT15R_EvalSurfels[i];
            float3 dir = genGiRayDirT15(i, r, rps, passCfg.x, s.n_ds.xyz);
            contrib = traceBitSurfelU64Def(s.p_r.xyz, s.n_ds.xyz, dir, 45.0f, touchedMask);
        }
        float3 sum32 = WaveActiveSum(contrib);
        if (lid.x == 0u && alive) {
            float3 mean32 = sum32 * (1.0f / 32.0f);
            gT15R_PtAccum[grp] = float4(mean32, 1.0f);
            if (ch == 0u) gT15R_GiIrradOut[i] = float4(mean32, 1.0f);
        }
    }
}

#endif // TEST15_TRACE
