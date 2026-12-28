// ============================================================================
// Native DX12 wave_pkt Fast-Path Prototype (SM 6.6 + FP16)
//   Row 0: hw_tri_direct        (2048^2 shadow + opaque/alpha-mask triangles)
//   Row 1: wave_pkt_ref         (exact port of dxr_bench / resonant/sponza.html csMainDB, 176B/pkt)
//   Row 2: wave_pkt_morton32    (Cut 1: 32B WavePkt32 + 32B cold WaveShade32, 3D Morton order, 100% wave)
//   Row 3: wave_pkt_prebracket  (Cut 1 + Cut 2: SM 6.6 64-bit InterlockedMin prepass + Hi-Z band/mask bin)
//   Row 4: wave_pkt_planar_fast (Cut 1 + Cut 2 + Cut 3: planar-interior fast path + complex wave resolve)
// ============================================================================

cbuffer WaveCB : register(b0) {
    float4x4 vp;             // Column-major view-projection for hw_tri_direct (near=0.08, far=90)
    float4 camPos_tanX;      // xyz = camPos, w = tanHalfFovX
    float4 camRight_tanY;    // xyz = camRight, w = tanHalfFovY
    float4 camUp_near;       // xyz = camUp, w = near (0.15 for wave_pkt, 0.08 for hw_tri)
    float4 camFwd_far;       // xyz = camFwd, w = far (90.0)
    float4 view_dims;        // x = W, y = H, z = tilesX (16x16), w = tilesY (16x16)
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
    uint4  dims_u;           // x = W, y = H, z = tilesX (16x16), w = tilesY (16x16)
    uint4  counts_u;         // x = nPkts, y = maxTileRefs, z = tilesX (16x16), w = tilesY (16x16)
    float4 pkt32_cfg;        // x = stScale, y = snScale, z = clipDMin, w = clipDSpan
};

// ---- Row 1 (wave_pkt_ref) Structs ----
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

// ---- Rows 2, 3, 4 (Cut 1 / Cut 2 / Cut 3) Compact Structs ----
// Exactly 32 bytes (2 x uint4) hot geometry + 3D clip planes + flags + RGB565 albedo fallback
struct WavePkt32 {
    float3 pos;              // 12B: exact world position
    uint   n_t1;             //  4B: bits[0..10]=wn.octX, [11..21]=wn.octY, [22..31]=t1_phi10 in [0,pi)
    uint   st_sn;            //  4B: bits[0..10]=st1 (0..0.512), [11..21]=st2 (0..0.512), [22..31]=sn (0..0.064)
    uint   clipA;            //  4B: [0..9]=octX, [10..19]=octY, [20..29]=dLoc/(2*st1) snorm10, [30]=has, [31]=hard
    uint   clipB;            //  4B: same as clipA
    uint   amp_fl_col;       //  4B: [0..9]=amp(0..1), [10]=ds, [11]=planarInterior, [12]=alphaMask, [16..31]=RGB565
};

#ifdef WAVE_FP16
// Cold per-packet UV/shading record (32 bytes), read ONLY ONCE per pixel for final winning packet!
struct WaveShade32 {
    float16_t4 tu_uMin;      //  8B: xyz = dU/dp, w = uMin - floor(u0)
    float16_t4 tv_vMin;      //  8B: xyz = dV/dp, w = vMin - floor(v0)
    float16_t2 uMax_vMax;    //  4B: x = uMax - floor(u0), y = vMax - floor(v0)
    uint       u0v0_u16;     //  4B: low16 = unorm16(frac(u0)), high16 = unorm16(frac(v0))
    float16_t4 tint_layer;   //  8B: rgb = tint, w = atlas layer (<0 untextured)
};
#endif

struct TileBandInfo {
    float minT;              // 1e9f if tileNeedsWave == 0
    float maxT;
    float invSpan32;         // 0.0f if span <= 1e-3f, else 32.0f / (maxT - minT)
    uint  depthMask;         // 32-bit occupancy mask over [minT, maxT]
};

// ---- Shared SRV Table (t0..t17) ----
StructuredBuffer<WavePacketRaw> gWavePkts        : register(t0);
StructuredBuffer<WavePktUv>     gWaveUv          : register(t1);
Texture2DArray<float4>          gAtlas           : register(t2);
#ifdef WAVE_FP16
StructuredBuffer<WaveProjEval16> gWaveEvalSRV    : register(t3);
StructuredBuffer<WaveProjClip16> gWaveClipSRV    : register(t4);
#endif
StructuredBuffer<uint>          gTileOffsetsSRV  : register(t5);
StructuredBuffer<uint>          gTilePktsSRV     : register(t6);
StructuredBuffer<uint4>         gProjBoundsSRV   : register(t7);
StructuredBuffer<uint>          gVisCountSRV     : register(t8);
StructuredBuffer<WavePkt32>     gWavePkt32SRV    : register(t9);
#ifdef WAVE_FP16
StructuredBuffer<WaveShade32>   gWaveShade32SRV  : register(t10);
#endif
StructuredBuffer<uint64_t>      gVisBufSRV       : register(t11);
StructuredBuffer<TileBandInfo>  gTileBandSRV     : register(t12);
StructuredBuffer<uint>          gLargePktIdsSRV  : register(t13);
StructuredBuffer<uint>          gTileWaveMaskSRV : register(t14);
Texture2D<float>                gShadowMap       : register(t15);
StructuredBuffer<uint>          gActiveTilesSRV  : register(t16);
StructuredBuffer<uint2>         gLargeBoundsSRV  : register(t17);

// ---- Shared UAV Table (u0..u17) ----
#ifdef WAVE_FP16
RWStructuredBuffer<WaveProjEval16> gWaveEvalUAV  : register(u0);
#endif
RWTexture2D<float4>             gOutColorUAV     : register(u1);
RWTexture2D<float>              gOutDepthUAV     : register(u2);
RWStructuredBuffer<uint>        gTileCountsUAV   : register(u3);
RWStructuredBuffer<uint>        gTileOffsetsUAV  : register(u4);
RWStructuredBuffer<uint>        gTileCursorsUAV  : register(u5);
RWStructuredBuffer<uint>        gTilePktsUAV     : register(u6);
RWStructuredBuffer<uint>        gBlockSumsUAV    : register(u7);
RWStructuredBuffer<uint4>       gProjBoundsUAV   : register(u8);
RWStructuredBuffer<uint>        gVisCountUAV     : register(u9);
#ifdef WAVE_FP16
RWStructuredBuffer<WaveProjClip16> gWaveClipUAV  : register(u10);
#endif
RWStructuredBuffer<uint>        gStatsUAV        : register(u11);
RWStructuredBuffer<uint64_t>    gVisBufUAV       : register(u12);
RWStructuredBuffer<TileBandInfo> gTileBandUAV    : register(u13);
RWStructuredBuffer<uint>        gLargePktIdsUAV  : register(u14);
RWStructuredBuffer<uint2>       gLargeBoundsUAV  : register(u15);
RWStructuredBuffer<uint>        gTileWaveMaskUAV : register(u16);
RWStructuredBuffer<uint>        gActiveTilesUAV  : register(u17);

SamplerState           gLinearSmp : register(s0);
SamplerComparisonState gShadowSmp : register(s1);

// ============================================================================
// Common Math, Shading & WavePkt32 Decode Helpers
// ============================================================================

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

float4 projectDiscBoundsTight(float3 c, float3 a1, float3 a2, float tanX, float tanY, float nearP) {
    float rx = sqrt(a1.x * a1.x + a2.x * a2.x);
    float ry = sqrt(a1.y * a1.y + a2.y * a2.y);
    float rz = sqrt(a1.z * a1.z + a2.z * a2.z);
    float zNear = max(c.z - rz, nearP);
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

// ---- WavePkt32 Bit Unpacking ----
float3 decodeOct11(uint packed) {
    float ox = float(packed & 0x7FFu) * (2.0f / 2047.0f) - 1.0f;
    float oy = float((packed >> 11u) & 0x7FFu) * (2.0f / 2047.0f) - 1.0f;
    float3 n = float3(ox, oy, 1.0f - abs(ox) - abs(oy));
    float t = max(-n.z, 0.0f);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return normalize(n);
}

float3 decodeOct10(uint packed) {
    float ox = float(packed & 0x3FFu) * (2.0f / 1023.0f) - 1.0f;
    float oy = float((packed >> 10u) & 0x3FFu) * (2.0f / 1023.0f) - 1.0f;
    float3 n = float3(ox, oy, 1.0f - abs(ox) - abs(oy));
    float t = max(-n.z, 0.0f);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return normalize(n);
}

void buildOrthonormalBasis(float3 n, out float3 b1, out float3 b2) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    b1 = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = float3(b, s + n.y * n.y * a, -n.y);
}

void decodeNormalAndT1(uint n_t1, out float3 wn, out float3 t1) {
    wn = decodeOct11(n_t1);
    float3 b1, b2;
    buildOrthonormalBasis(wn, b1, b2);
    float phi = float(n_t1 >> 22u) * (3.14159265f / 1024.0f);
    float sp, cp;
    sincos(phi, sp, cp);
    t1 = cp * b1 + sp * b2;
}

void decodeStSn(uint st_sn, out float st1, out float st2, out float sn) {
    float stScale = pkt32_cfg.x;
    float snScale = pkt32_cfg.y;
    st1 = float(st_sn & 0x7FFu) * (stScale / 2047.0f);
    st2 = float((st_sn >> 11u) & 0x7FFu) * (stScale / 2047.0f);
    sn  = float((st_sn >> 22u) & 0x3FFu) * (snScale / 1023.0f);
}

// Decodes a 32-bit packed clip plane into float4(unitNormal, dLoc - slack) so test is simply dot(c.xyz, q) + c.w > 0
float4 decodeClipPlane32(uint cp, float st1) {
    if ((cp & (1u << 30u)) == 0u) return float4(0.0f, 0.0f, 0.0f, -1e9f);
    float3 cn = decodeOct10(cp);
    float dNorm = pkt32_cfg.z + float((cp >> 20u) & 0x3FFu) * (pkt32_cfg.w / 1023.0f);
    float dLoc = dNorm * (2.0f * st1);
    bool isHard = (cp & (1u << 31u)) != 0u;
    float slack = isHard ? 0.0f : (0.02f * st1);
    return float4(cn, dLoc - slack);
}

float3 decodeRgb565(uint v) {
    uint c = v >> 16u;
    return float3(
        float(c & 0x1Fu) * (1.0f / 31.0f),
        float((c >> 5u) & 0x3Fu) * (1.0f / 63.0f),
        float((c >> 11u) & 0x1Fu) * (1.0f / 31.0f)
    );
}

// ============================================================================
// ROW 0: hw_tri_direct (2048^2 Shadow Map + Opaque/Alpha-Mask Triangles + Sky)
// ============================================================================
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

// ============================================================================
// Shared 2048^2 Packet Shadow Map Pass (Identical on Rows 1, 2, 3, 4)
// ============================================================================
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

// ============================================================================
// Shared 8-Bucket & 1-Bucket Parallel Prefix Scan
// ============================================================================
[numthreads(64, 1, 1)]
void csWaveClear(uint3 id : SV_DispatchThreadID) {
    uint totalSlots = dims_u.z * dims_u.w * 8u;
    if (id.x < totalSlots) gTileCountsUAV[id.x] = 0u;
    if (id.x == 0u) {
        gVisCountUAV[0] = 0u;
        gVisCountUAV[1] = 0u;
        gVisCountUAV[2] = 0u;
        gStatsUAV[0] = 0u;
        gStatsUAV[1] = 0u;
    }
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
        gStatsUAV[1] = shWaveScan[255];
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

// 1-Bucket Scan over N8 = tilesX8 * tilesY8 (for Rows 3 & 4)
[numthreads(256, 1, 1)]
void csScan1Block(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = counts_u.z * counts_u.w;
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
void csScan1Top(uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = counts_u.z * counts_u.w;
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
        gStatsUAV[1] = shWaveScan[255]; // post-cull tile refs
    }
}

[numthreads(256, 1, 1)]
void csScan1Add(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint tid = lid.x;
    uint N = counts_u.z * counts_u.w;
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

[numthreads(64, 1, 1)]
void csMorton32Bin(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    uint visCnt = gVisCountSRV[0];
    if (vid >= visCnt) return;
    uint4 b = gProjBoundsSRV[vid];
    uint tx0 = b.x & 0xffffu; uint tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xffffu; uint ty1 = b.y >> 16u;
    uint bkt = b.z;
    uint gid = b.w;
    uint tilesX = dims_u.z;
    uint maxRefs = counts_u.y;

    bool isSingle = (tx0 == tx1 && ty0 == ty1);
    if (isSingle) {
        uint slot = (ty0 * tilesX + tx0) * 8u + bkt;
        uint4 m = WaveMatch(slot);
        uint lane = WaveGetLaneIndex();
        uint cnt = countbits(m.x) + countbits(m.y);
        uint leader = (m.x != 0u) ? firstbitlow(m.x) : (32u + firstbitlow(m.y));
        uint baseOut = 0u;
        if (lane == leader) {
            InterlockedAdd(gTileCursorsUAV[slot], cnt, baseOut);
        }
        baseOut = WaveReadLaneAt(baseOut, leader);
        uint rank = (lane < 32u)
            ? countbits(m.x & ((1u << lane) - 1u))
            : (countbits(m.x) + countbits(m.y & ((1u << (lane - 32u)) - 1u)));
        uint outIdx = baseOut + rank;
        if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
        return;
    }

    uint w = tx1 - tx0 + 1u;
    uint h = ty1 - ty0 + 1u;
    uint nT = w * h;
    uint start = WaveGetLaneIndex() % nT;
    for (uint s = 0u; s < nT; s++) {
        uint idx = start + s;
        if (idx >= nT) idx -= nT;
        uint ty = ty0 + (idx / w);
        uint tx = tx0 + (idx % w);
        uint slot = (ty * tilesX + tx) * 8u + bkt;
        uint outIdx;
        InterlockedAdd(gTileCursorsUAV[slot], 1u, outIdx);
        if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
    }
}

// ============================================================================
// ROW 1: wave_pkt_ref (Exact Unmodified Baseline from dxr_bench / sponza.html)
// ============================================================================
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

// ============================================================================
// Shared Compact SoA LDS Unpack & Shading Helpers for WavePkt32 / WaveShade32
//   Split into 16B shPosRc2[128] (tested first; rejects ~90% of packets!)
//   + 48B shRest32[128] (loaded ONLY when at least 1 lane in warp passes d2 <= rCut2!)
// ============================================================================
static const float HALF_LOG2E = 0.72134752f; // 0.5 * log2(e)
static const uint WAVE_BATCH_32 = 128u;

struct PktRestLds {
    float16_t4 wn_pad;       //  8B: xyz = wn (camera-facing if ds), w = 0
    float16_t4 t1_hInv2;     //  8B: xyz = t1, w = 0.5*LOG2E / st2^2
    float16_t4 hInv1_N_k_a;  //  8B: x = 0.5*LOG2E/st1^2, y = 0.5*LOG2E/sn^2, z = amp, w = kLoc (1.55/sn)
    float16_t4 clipA;        //  8B: xyz = unit normal (or 0), w = dLoc - slack (or -60000)
    float16_t4 clipB;        //  8B: same
    float16_t4 col_pad;      //  8B: rgb = RGB565 albedo, w = 0
    uint       gid;          //  4B
    uint       pad;          //  4B
}; // 56B -> 128 x (16B + 56B) = 9 KB LDS (100% occupancy on RTX 5080, fits almost every tile in 1 load!)

groupshared float4     shPosRc2[128];
groupshared PktRestLds shRest32[128];

void unpackPkt32ToSoaLds(uint slot, uint gid, float3 ro) {
    WavePkt32 pk = gWavePkt32SRV[gid];
    float3 wn, t1;
    decodeNormalAndT1(pk.n_t1, wn, t1);
    float st1, st2, sn;
    decodeStSn(pk.st_sn, st1, st2, sn);
    bool ds = (pk.amp_fl_col & (1u << 10u)) != 0u;
    if (ds && dot(wn, pk.pos - ro) > 0.0f) wn = -wn;

    float rCut2 = max(7.5f * st1 * st1, 9.5f * sn * sn);
    float amp = float(pk.amp_fl_col & 0x3FFu) * (1.0f / 1023.0f);
    float3 col = decodeRgb565(pk.amp_fl_col);
    float4 cA = decodeClipPlane32(pk.clipA, st1);
    float4 cB = decodeClipPlane32(pk.clipB, st1);

    float invSt1 = 1.0f / max(st1, 1e-4f);
    float invSt2 = 1.0f / max(st2, 1e-4f);
    float invSn  = 1.0f / max(sn,  1e-4f);

    shPosRc2[slot] = float4(pk.pos, rCut2);

    PktRestLds o;
    o.wn_pad = float16_t4((float16_t3)wn, (float16_t)0.0h);
    o.t1_hInv2 = float16_t4((float16_t3)t1, (float16_t)(invSt2 * invSt2 * HALF_LOG2E));
    o.hInv1_N_k_a = float16_t4(
        (float16_t)(invSt1 * invSt1 * HALF_LOG2E),
        (float16_t)min(invSn * invSn * HALF_LOG2E, 60000.0f),
        (float16_t)amp,
        (float16_t)(invSn * 1.55f)
    );
    o.clipA = float16_t4((float16_t3)cA.xyz, (float16_t)clamp(cA.w, -60000.0f, 60000.0f));
    o.clipB = float16_t4((float16_t3)cB.xyz, (float16_t)clamp(cB.w, -60000.0f, 60000.0f));
    o.col_pad = float16_t4((float16_t3)col, (float16_t)0.0h);
    o.gid = gid;
    o.pad = 0u;
    shRest32[slot] = o;
}

// 8x4 Warp-Swizzled Local Pixel Mapping inside a 16x16 workgroup (lid in 0..255)
// Every 32-lane warp covers a compact 8x4 spatial patch for maximal coherence & warp-skipping!
uint2 localPx8x4(uint lid) {
    uint warp = lid >> 5u;
    uint lane = lid & 31u;
    return uint2(((warp & 1u) << 3u) | (lane & 7u), ((warp >> 1u) << 2u) | (lane >> 3u));
}

bool clipRejectFast(float3 q, float16_t4 cA, float16_t4 cB) {
    if (cA.w > (float16_t)-1000.0h) {
        if (dot(float3(cA.xyz), q) + float(cA.w) > 0.0f) return true;
    }
    if (cB.w > (float16_t)-1000.0h) {
        if (dot(float3(cB.xyz), q) + float(cB.w) > 0.0f) return true;
    }
    return false;
}

float3 sampleWaveShade32(uint gid, float3 pHit, float3 pktPos, float distP, float3 fallbackCol, bool clampUv) {
    if (env_cfg.y <= 0.5f || gid == 0xffffffffu) return fallbackCol;
    WaveShade32 sh = gWaveShade32SRV[gid];
    float lay = float(sh.tint_layer.w);
    if (lay <= -0.5f) return fallbackCol;
    float3 qf = pHit - pktPos;
    float3 tu = float3(sh.tu_uMin.xyz);
    float3 tv = float3(sh.tv_vMin.xyz);
    float u0 = float(sh.u0v0_u16 & 0xFFFFu) * (1.0f / 65535.0f);
    float v0 = float(sh.u0v0_u16 >> 16u) * (1.0f / 65535.0f);
    float2 uvRaw = float2(u0 + dot(tu, qf), v0 + dot(tv, qf));
    float2 uvC = clampUv ? clamp(uvRaw, float2(sh.tu_uMin.w, sh.tv_vMin.w), float2(sh.uMax_vMax)) : uvRaw;
    float lod = log2(max(max(length(tu), length(tv)) * distP * env_cfg.z, 1.0f));
    float4 texel = gAtlas.SampleLevel(gLinearSmp, float3(uvC, float(int(lay + 0.5f))), lod);
    if (texel.a >= 0.42f) {
        return pow(max(texel.rgb, 0.0f), 2.2f) * float3(sh.tint_layer.rgb);
    }
    return fallbackCol;
}

WaveEvalRes evalWaveSum32At(
    float3 p, float3 ro, bool hasHit, float3 n0,
    uint tStart, uint tCount, bool cachedInShared, bool useSlab, uint lid
) {
    float re = 0.0f, im = 0.0f, grown = 0.0f, env = 0.0f;
    float3 nSum = 0.0f, cSum = 0.0f;
    float bestW = -1.0f; float3 bestP = 0.0f; uint bestSrc = 0xffffffffu;
    float gateCos = opt_cfg.z;
    uint maxRefs = counts_u.y;
    bool uvOn = env_cfg.y > 0.5f;
    bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;
    bool warpActive = WaveActiveAnyTrue(hasHit);

    if (cachedInShared) {
        if (warpActive) {
            for (uint k = 0u; k < tCount; k++) {
                float4 pr = shPosRc2[k];
                float3 q = p - pr.xyz;
                float d2 = dot(q, q);
                bool inRad = hasHit && (d2 <= pr.w);
                if (!WaveActiveAnyTrue(inRad)) continue;
                if (!inRad) continue;
                PktRestLds pk = shRest32[k];
                if (useClip && clipRejectFast(q, pk.clipA, pk.clipB)) continue;
                float3 wn = float3(pk.wn_pad.xyz);
                float dn = dot(q, wn);
                float du = dot(q, float3(pk.t1_hInv2.xyz));
                float dv2 = max(d2 - dn * dn - du * du, 0.0f);
                float arg2 = -((du * du) * float(pk.hInv1_N_k_a.x) + dv2 * float(pk.t1_hInv2.w) + (dn * dn) * float(pk.hInv1_N_k_a.y));
                if (arg2 < -16.591f) continue;
                float w = float(pk.hInv1_N_k_a.z) * exp2(arg2);
                if (w < 1e-5f) continue;
                if (gateCos > -1.0f && dot(wn, n0) < gateCos) { env += w; continue; }
                float ph = float(pk.hInv1_N_k_a.w) * dn;
                float sPh, cPh;
                sincos(ph, sPh, cPh);
                re += w * cPh; im += w * sPh;
                grown += w; env += w;
                nSum += w * wn;
                cSum += w * float3(pk.col_pad.rgb);
                if (uvOn && w > bestW) {
                    bestW = w; bestP = pr.xyz; bestSrc = pk.gid;
                }
            }
        }
    } else {
        for (uint base = 0u; base < tCount; base += WAVE_BATCH_32) {
            uint cnt = min(WAVE_BATCH_32, tCount - base);
            if (lid < cnt) {
                uint gid = useSlab ? shWaveSlabVid[base + lid] : gTilePktsSRV[min(tStart + base + lid, maxRefs - 1u)];
                unpackPkt32ToSoaLds(lid, gid, ro);
            }
            GroupMemoryBarrierWithGroupSync();
            if (warpActive) {
                for (uint k = 0u; k < cnt; k++) {
                    float4 pr = shPosRc2[k];
                    float3 q = p - pr.xyz;
                    float d2 = dot(q, q);
                    bool inRad = hasHit && (d2 <= pr.w);
                    if (!WaveActiveAnyTrue(inRad)) continue;
                    if (!inRad) continue;
                    PktRestLds pk = shRest32[k];
                    if (useClip && clipRejectFast(q, pk.clipA, pk.clipB)) continue;
                    float3 wn = float3(pk.wn_pad.xyz);
                    float dn = dot(q, wn);
                    float du = dot(q, float3(pk.t1_hInv2.xyz));
                    float dv2 = max(d2 - dn * dn - du * du, 0.0f);
                    float arg2 = -((du * du) * float(pk.hInv1_N_k_a.x) + dv2 * float(pk.t1_hInv2.w) + (dn * dn) * float(pk.hInv1_N_k_a.y));
                    if (arg2 < -16.591f) continue;
                    float w = float(pk.hInv1_N_k_a.z) * exp2(arg2);
                    if (w < 1e-5f) continue;
                    if (gateCos > -1.0f && dot(wn, n0) < gateCos) { env += w; continue; }
                    float ph = float(pk.hInv1_N_k_a.w) * dn;
                    float sPh, cPh;
                    sincos(ph, sPh, cPh);
                    re += w * cPh; im += w * sPh;
                    grown += w; env += w;
                    nSum += w * wn;
                    cSum += w * float3(pk.col_pad.rgb);
                    if (uvOn && w > bestW) {
                        bestW = w; bestP = pr.xyz; bestSrc = pk.gid;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    WaveEvalRes r;
    r.a = float4(re, im, grown, env);
    r.n = nSum;
    r.c = cSum;
    r.bestP = bestP;
    r.bestSrc = bestSrc;
    return r;
}

// ============================================================================
// ROW 2 (CUT 1): wave_pkt_morton32 (Lean 32B Morton Geometry, 100% Wave-Blended)
// Eliminates WaveProjEval16 (48B) + WaveProjClip16 (32B) projection writes/reads!
// ============================================================================
[numthreads(64, 1, 1)]
void csMorton32Project(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    if (gid >= counts_u.x) return;
    WavePkt32 pk = gWavePkt32SRV[gid];
    float3 wp = pk.pos;
    float st1, st2, sn;
    decodeStSn(pk.st_sn, st1, st2, sn);
    float3 rel = wp - camPos_tanX.xyz;
    float cz = dot(rel, camFwd_far.xyz);
    float rMax = max(wave_cfg.z * st1, 3.0f * sn);
    if (cz <= camUp_near.w + 0.05f || cz - rMax >= camFwd_far.w) return;

    float3 wn, t1w;
    decodeNormalAndT1(pk.n_t1, wn, t1w);
    bool ds = (pk.amp_fl_col & (1u << 10u)) != 0u;
    if (ds && dot(wn, rel) > 0.0f) wn = -wn;
    if (!ds && dot(wn, rel) > rMax + 0.35f * length(rel)) return;

    float cx = dot(rel, camRight_tanY.xyz);
    float cy = dot(rel, camUp_near.xyz);
    float3 t2w = cross(wn, t1w);
    float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (wave_cfg.z * st1);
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

    float zNear = max(cz - rz, 0.15f);
    uint bkt = uint(clamp(floor(log2(max(zNear / 0.80f, 1.0f)) * (8.0f / 5.0f)), 0.0f, 7.0f));

    uint4 visBal = WaveActiveBallot(true);
    uint visCntW = countbits(visBal.x) + countbits(visBal.y);
    uint baseVid = 0u;
    if (WaveIsFirstLane()) InterlockedAdd(gVisCountUAV[0], visCntW, baseVid);
    baseVid = WaveReadLaneFirst(baseVid);
    uint vid = baseVid + WavePrefixCountBits(true);
    gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), bkt, gid);

    bool isSingle = (tx0 == tx1 && ty0 == ty1);
    if (isSingle) {
        uint slot = (ty0 * tilesX + tx0) * 8u + bkt;
        uint4 m = WaveMatch(slot);
        uint lane = WaveGetLaneIndex();
        uint cnt = countbits(m.x) + countbits(m.y);
        uint leader = (m.x != 0u) ? firstbitlow(m.x) : (32u + firstbitlow(m.y));
        if (lane == leader) InterlockedAdd(gTileCountsUAV[slot], cnt);
    } else {
        uint w = tx1 - tx0 + 1u;
        uint h = ty1 - ty0 + 1u;
        uint nT = w * h;
        uint start = WaveGetLaneIndex() % nT;
        for (uint s = 0u; s < nT; s++) {
            uint idx = start + s;
            if (idx >= nT) idx -= nT;
            uint ty = ty0 + (idx / w);
            uint tx = tx0 + (idx % w);
            uint slot = (ty * tilesX + tx) * 8u + bkt;
            InterlockedAdd(gTileCountsUAV[slot], 1u);
        }
    }
}

[numthreads(16, 16, 1)]
void csWaveResolveMorton32(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 lpx = localPx8x4(lid);
    uint2 px = wid.xy * 16u + lpx;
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
    float discMul2Log = wave_cfg.w * wave_cfg.w * HALF_LOG2E;
    float visFace = max(0.004f, 0.35f * test_cfg.y);
    bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;
    bool tileSmall = (tCountAll <= WAVE_BATCH_32);
    uint stopBkt = 8u;

    if (tileSmall) {
        if (lid < tCountAll) {
            uint gid = gTilePktsSRV[min(tStartAll + lid, maxRefs - 1u)];
            unpackPkt32ToSoaLds(lid, gid, ro);
        }
        GroupMemoryBarrierWithGroupSync();
        if (inBounds) {
            for (uint b = 0u; b < 8u; b++) {
                if (b > 0u && z0 < bktMinZW(b)) break;
                uint k0b = min(gTileOffsetsSRV[tileBase + b], maxRefs) - tStartAll;
                uint k1b = min(gTileOffsetsSRV[tileBase + b + 1u], maxRefs) - tStartAll;
                for (uint k = k0b; k < k1b; k++) {
                    PktRestLds pk = shRest32[k];
                    float3 wn = float3(pk.wn_pad.xyz);
                    float dn = dot(rd, wn);
                    if (dn >= -visFace) continue;
                    float3 posK = shPosRc2[k].xyz;
                    float t = dot(posK - ro, wn) / dn;
                    if (t <= camUp_near.w || t >= t0) continue;
                    float3 dv = ro + rd * t - posK;
                    float du = dot(dv, float3(pk.t1_hInv2.xyz));
                    float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                    if (du * du * float(pk.hInv1_N_k_a.x) + dv2 * float(pk.t1_hInv2.w) > discMul2Log) continue;
                    if (useClip && clipRejectFast(dv, pk.clipA, pk.clipB)) continue;
                    t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = float(pk.hInv1_N_k_a.w);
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
            for (uint base = 0u; base < bCnt; base += WAVE_BATCH_32) {
                uint cnt = min(WAVE_BATCH_32, bCnt - base);
                if (lid < cnt) {
                    uint gid = gTilePktsSRV[min(bStart + base + lid, maxRefs - 1u)];
                    unpackPkt32ToSoaLds(lid, gid, ro);
                }
                GroupMemoryBarrierWithGroupSync();
                if (inBounds && z0 >= bmZ) {
                    for (uint k = 0u; k < cnt; k++) {
                        PktRestLds pk = shRest32[k];
                        float3 wn = float3(pk.wn_pad.xyz);
                        float dn = dot(rd, wn);
                        if (dn >= -visFace) continue;
                        float3 posK = shPosRc2[k].xyz;
                        float t = dot(posK - ro, wn) / dn;
                        if (t <= camUp_near.w || t >= t0) continue;
                        float3 dv = ro + rd * t - posK;
                        float du = dot(dv, float3(pk.t1_hInv2.xyz));
                        float dv2 = max(dot(dv, dv) - du * du, 0.0f);
                        if (du * du * float(pk.hInv1_N_k_a.x) + dv2 * float(pk.t1_hInv2.w) > discMul2Log) continue;
                        if (useClip && clipRejectFast(dv, pk.clipA, pk.clipB)) continue;
                        t0 = t; z0 = t * cosRay; hit0 = true; n0 = wn; k0 = float(pk.hInv1_N_k_a.w);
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
        if (scanCount <= WAVE_BATCH_32) {
            if (lid < scanCount) {
                uint gid = gTilePktsSRV[min(tStartAll + lid, maxRefs - 1u)];
                unpackPkt32ToSoaLds(lid, gid, ro);
            }
            GroupMemoryBarrierWithGroupSync();
            effCached = true;
        } else {
            for (uint off = lid; off < scanCount; off += 256u) {
                uint gid = gTilePktsSRV[min(tStartAll + off, maxRefs - 1u)];
                WavePkt32 pk = gWavePkt32SRV[gid];
                float st1, st2, sn;
                decodeStSn(pk.st_sn, st1, st2, sn);
                float rCut = sqrt(max(7.5f * st1 * st1, 9.5f * sn * sn));
                float d = length(pk.pos - ro);
                float pad = rCut + maxShift;
                if (d + pad >= tileMinT && d - pad <= tileMaxT) {
                    uint s;
                    InterlockedAdd(shWaveSlabCnt, 1u, s);
                    if (s < 256u) shWaveSlabVid[s] = gid;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            uint slabCnt = shWaveSlabCnt;
            if (slabCnt <= 256u) {
                useSlab = true;
                effCount = slabCnt;
                if (slabCnt <= WAVE_BATCH_32) {
                    if (lid < slabCnt) {
                        uint gid = shWaveSlabVid[lid];
                        unpackPkt32ToSoaLds(lid, gid, ro);
                    }
                    GroupMemoryBarrierWithGroupSync();
                    effCached = true;
                }
            }
        }
    }

    WaveEvalRes s1 = evalWaveSum32At(ro + rd * t0, ro, inBounds && hit0, n0, tStartAll, effCount, effCached, useSlab, lid);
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

    WaveEvalRes s2 = s1;
    if (shWaveNeedR2 != 0u) {
        WaveEvalRes s2n = evalWaveSum32At(ro + rd * t1, ro, inBounds && ok1 && !conv, n0, tStartAll, effCount, effCached, useSlab, lid);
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
            float3 fallbackCol = s2.c / max(A2.z, 1e-20f);
            float3 baseCol = sampleWaveShade32(s2.bestSrc, pHit, s2.bestP, length(pHit - ro), fallbackCol, true);
            mappedOut = shadeDirectOnlyW(pHit, n, rd, baseCol, float2(px), t);
            tFinal = t;
        }
    }
    gOutColorUAV[px] = float4(mappedOut, 1.0f);
    gOutDepthUAV[px] = tFinal;
}

// ============================================================================
// ROW 3 (CUT 1+2) & ROW 4 (CUT 1+2+3):
//   Pass A: SM 6.6 64-bit InterlockedMin Depth Pre-Bracket over 32B Morton Packets
//   Pass B: 8x8 Tile Depth-Band/Mask Reduction (+ Planar-Interior Fast Shade in Row 4)
//   Pass C: Hi-Z Band+Mask Culled 1-Bucket Tile Binning
//   Pass D: Pre-Bracketed Wave Resolve (ExecuteIndirect over Active Complex Tiles ONLY)
// ============================================================================

[numthreads(64, 1, 1)]
void csPreClear(uint3 id : SV_DispatchThreadID) {
    uint idx = id.x;
    uint totalPx = dims_u.x * dims_u.y;
    if (idx < totalPx) {
        gVisBufUAV[idx] = 0xFFFFFFFFFFFFFFFFull;
    }
    uint totalTiles8 = counts_u.z * counts_u.w;
    if (idx < totalTiles8) {
        gTileCountsUAV[idx] = 0u;
    }
    if (idx == 0u) {
        gVisCountUAV[0] = 0u; // large splat packet count
        gVisCountUAV[1] = 0u; // active complex wave tile count
        gVisCountUAV[2] = 0u; // visible surviving small/med bin packet count
        gVisCountUAV[3] = 0u; // large bin packet count (> 16 tiles)
        gStatsUAV[0] = 0u;    // pre-cull raw tile refs
        gStatsUAV[1] = 0u;    // post-cull tile refs
        gStatsUAV[2] = 0u;    // planar fast-path pixels
        gStatsUAV[3] = 0u;    // complex wave pixels
    }
}

[numthreads(64, 1, 1)]
void csPreSplat(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = gid < counts_u.x;

    bool isSmall = false;
    bool isLarge = false;
    int px0 = 0, px1 = 0, py0 = 0, py1 = 0;
    float3 wp = 0.0f, wn = 0.0f, t1w = 0.0f;
    float st1 = 0.0f, st2 = 0.0f;
    uint clipA_u = 0u, clipB_u = 0u;
    float discMul = wave_cfg.w;

    if (valid) {
        WavePkt32 pk = gWavePkt32SRV[gid];
        wp = pk.pos;
        float sn;
        decodeStSn(pk.st_sn, st1, st2, sn);
        float3 rel = wp - camPos_tanX.xyz;
        float cz = dot(rel, camFwd_far.xyz);
        float rMax = max(wave_cfg.z * st1, 3.0f * sn);
        if (cz > camUp_near.w + 0.05f && cz - rMax < camFwd_far.w) {
            decodeNormalAndT1(pk.n_t1, wn, t1w);
            bool ds = (pk.amp_fl_col & (1u << 10u)) != 0u;
            if (ds && dot(wn, rel) > 0.0f) wn = -wn;
            if (ds || dot(wn, rel) < rMax + 0.35f * length(rel)) {
                float cx = dot(rel, camRight_tanY.xyz);
                float cy = dot(rel, camUp_near.xyz);
                float3 t2w = cross(wn, t1w);
                float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (discMul * st1);
                float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (discMul * st2);
                float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z);
                float4 ndc = (cz > rz + 0.08f)
                    ? anisoEllipsoidBoundsW(float3(cx, cy, cz), a1c, a2c, 0.0f, camPos_tanX.w, camRight_tanY.w)
                    : projectDiscBoundsTight(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w, camUp_near.w);
                if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                    float W = view_dims.x, H = view_dims.y;
                    px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
                    px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
                    py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims_u.y) - 1);
                    py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims_u.y) - 1);
                    int areaPx = (px1 - px0 + 1) * (py1 - py0 + 1);
                    clipA_u = pk.clipA;
                    clipB_u = pk.clipB;
                    if (areaPx <= 64) {
                        isSmall = true;
                    } else {
                        isLarge = true;
                    }
                }
            }
        }
    }

    // Small packets (<= 64 px area): linear-step exact ray-distance InterlockedMin
    if (isSmall) {
        float3 ro = camPos_tanX.xyz;
        float3 rel0 = ro - wp;
        float numPlane = dot(wp - ro, wn);
        float3 t2w = cross(wn, t1w);
        float invSt1Sq = 1.0f / max(st1 * st1, 1e-8f);
        float invSt2Sq = 1.0f / max(st2 * st2, 1e-8f);
        float discMul2 = discMul * discMul;
        float visFace = max(0.004f, 0.35f * test_cfg.y);

        float relU = dot(rel0, t1w);
        float relV = dot(rel0, t2w);

        bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;
        float4 cA = useClip ? decodeClipPlane32(clipA_u, st1) : float4(0.0f, 0.0f, 0.0f, -1e9f);
        float4 cB = useClip ? decodeClipPlane32(clipB_u, st1) : float4(0.0f, 0.0f, 0.0f, -1e9f);
        bool hasA = (cA.w > -1000.0f);
        bool hasB = (cB.w > -1000.0f);
        float cA0 = hasA ? (dot(cA.xyz, rel0) + cA.w) : 0.0f;
        float cB0 = hasB ? (dot(cB.xyz, rel0) + cB.w) : 0.0f;

        uint W = dims_u.x;
        float invW = 2.0f / view_dims.x, invH = 2.0f / view_dims.y;
        float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
        float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
        float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                      + 0.5f * (dRdX + dRdY);

        float ddnX = dot(dRdX, wn);
        float duX  = dot(dRdX, t1w);
        float dvX  = dot(dRdX, t2w);
        float dcAX = hasA ? dot(dRdX, cA.xyz) : 0.0f;
        float dcBX = hasB ? dot(dRdX, cB.xyz) : 0.0f;

        for (int py = py0; py <= py1; py++) {
            uint rowOff = uint(py) * W;
            float3 rdRow = rdBase + float(py) * dRdY + float(px0) * dRdX;
            float dnRaw = dot(rdRow, wn);
            float uRay  = dot(rdRow, t1w);
            float vRay  = dot(rdRow, t2w);
            float cARay = hasA ? dot(rdRow, cA.xyz) : 0.0f;
            float cBRay = hasB ? dot(rdRow, cB.xyz) : 0.0f;
            for (int px = px0; px <= px1; px++) {
                if (dnRaw < -0.002f) {
                    float z = numPlane / dnRaw;
                    if (z > 0.0f && z < camFwd_far.w) {
                        float du = relU + z * uRay;
                        float dv = relV + z * vRay;
                        if (du * du * invSt1Sq + dv * dv * invSt2Sq <= discMul2) {
                            bool clipped = false;
                            if (hasA && (cA0 + z * cARay > 0.0f)) clipped = true;
                            if (!clipped && hasB && (cB0 + z * cBRay > 0.0f)) clipped = true;
                            if (!clipped) {
                                float lenRd = length(rdRow);
                                if (dnRaw < -visFace * lenRd) {
                                    float t = z * lenRd;
                                    if (t > camUp_near.w && t < camFwd_far.w) {
                                        uint64_t key = (uint64_t(asuint(t)) << 32) | uint64_t(gid);
                                        InterlockedMin(gVisBufUAV[rowOff + uint(px)], key);
                                    }
                                }
                            }
                        }
                    }
                }
                rdRow += dRdX;
                dnRaw += ddnX;
                uRay  += duX;
                vRay  += dvX;
                cARay += dcAX;
                cBRay += dcBX;
            }
        }
    }

    // Large packets (> 64 px area): wave-coalesced append to indirect list
    uint4 lrgBallot = WaveActiveBallot(isLarge);
    uint lrgCnt = countbits(lrgBallot.x) + countbits(lrgBallot.y);
    if (lrgCnt > 0u) {
        uint baseSlot = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(gVisCountUAV[0], lrgCnt, baseSlot);
        }
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (isLarge) {
            uint slot = baseSlot + WavePrefixCountBits(isLarge);
            if (slot < counts_u.x) {
                gLargePktIdsUAV[slot] = gid;
                gLargeBoundsUAV[slot] = uint2(uint(px0) | (uint(px1) << 16u), uint(py0) | (uint(py1) << 16u));
            }
        }
    }
}

[numthreads(1, 1, 1)]
void csPrePrepIndirect() {
    uint lrg = min(gVisCountSRV[0], counts_u.x);
    gStatsUAV[4] = lrg;
    gStatsUAV[5] = 1u;
    gStatsUAV[6] = 1u;
}

// Cooperative 8x8 threadgroup splatting for large packets (> 64 px area)
// Unpacks WavePkt32 ONCE on thread 0 into groupshared + linear-steps 8px across scanlines!
struct PreLargeSh {
    float4 wn_numP;
    float4 t1_relU;
    float4 t2_relV;
    float4 cA_cA0;
    float4 cB_cB0;
    float4 inv12_hasAB;
};
groupshared PreLargeSh shPreL;

[numthreads(8, 8, 1)]
void csPreSplatLarge(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint largeTotal = min(gVisCountSRV[0], counts_u.x);
    if (wid.x >= largeTotal) return;

    uint gid = gLargePktIdsSRV[wid.x];
    uint2 b = gLargeBoundsSRV[wid.x];
    uint px0 = b.x & 0xFFFFu, px1 = b.x >> 16u;
    uint py0 = b.y & 0xFFFFu, py1 = b.y >> 16u;

    if (lid.x == 0u && lid.y == 0u) {
        WavePkt32 pk = gWavePkt32SRV[gid];
        float3 wp = pk.pos;
        float st1, st2, sn;
        decodeStSn(pk.st_sn, st1, st2, sn);
        float3 wn, t1w;
        decodeNormalAndT1(pk.n_t1, wn, t1w);
        float3 ro = camPos_tanX.xyz;
        bool ds = (pk.amp_fl_col & (1u << 10u)) != 0u;
        if (ds && dot(wn, wp - ro) > 0.0f) wn = -wn;
        float3 rel0 = ro - wp;
        float3 t2w = cross(wn, t1w);
        bool useClip = (uint(shFwd_flags.w + 0.5f) & 2u) != 0u;
        float4 cA = useClip ? decodeClipPlane32(pk.clipA, st1) : float4(0.0f, 0.0f, 0.0f, -1e9f);
        float4 cB = useClip ? decodeClipPlane32(pk.clipB, st1) : float4(0.0f, 0.0f, 0.0f, -1e9f);
        bool hasA = (cA.w > -1000.0f);
        bool hasB = (cB.w > -1000.0f);
        shPreL.wn_numP = float4(wn, dot(wp - ro, wn));
        shPreL.t1_relU = float4(t1w, dot(rel0, t1w));
        shPreL.t2_relV = float4(t2w, dot(rel0, t2w));
        shPreL.cA_cA0  = float4(cA.xyz, hasA ? (dot(cA.xyz, rel0) + cA.w) : 0.0f);
        shPreL.cB_cB0  = float4(cB.xyz, hasB ? (dot(cB.xyz, rel0) + cB.w) : 0.0f);
        shPreL.inv12_hasAB = float4(1.0f / max(st1 * st1, 1e-8f), 1.0f / max(st2 * st2, 1e-8f), hasA ? 1.0f : 0.0f, hasB ? 1.0f : 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float3 wn  = shPreL.wn_numP.xyz; float numPlane = shPreL.wn_numP.w;
    float3 t1w = shPreL.t1_relU.xyz; float relU     = shPreL.t1_relU.w;
    float3 t2w = shPreL.t2_relV.xyz; float relV     = shPreL.t2_relV.w;
    float3 cAx = shPreL.cA_cA0.xyz;  float cA0      = shPreL.cA_cA0.w;
    float3 cBx = shPreL.cB_cB0.xyz;  float cB0      = shPreL.cB_cB0.w;
    float invSt1Sq = shPreL.inv12_hasAB.x;
    float invSt2Sq = shPreL.inv12_hasAB.y;
    bool hasA = shPreL.inv12_hasAB.z > 0.5f;
    bool hasB = shPreL.inv12_hasAB.w > 0.5f;

    float discMul2 = wave_cfg.w * wave_cfg.w;
    float visFace = max(0.004f, 0.35f * test_cfg.y);
    uint W = dims_u.x;
    float invW = 2.0f / view_dims.x, invH = 2.0f / view_dims.y;
    float3 dRdX = camRight_tanY.xyz * (camPos_tanX.w * invW);
    float3 dRdY = -camUp_near.xyz * (camRight_tanY.w * invH);
    float3 rdBase = camFwd_far.xyz - camRight_tanY.xyz * camPos_tanX.w + camUp_near.xyz * camRight_tanY.w
                  + 0.5f * (dRdX + dRdY);

    float3 dRdX8 = dRdX * 8.0f;
    float ddnX8 = dot(dRdX8, wn);
    float duX8  = dot(dRdX8, t1w);
    float dvX8  = dot(dRdX8, t2w);
    float dcAX8 = hasA ? dot(dRdX8, cAx) : 0.0f;
    float dcBX8 = hasB ? dot(dRdX8, cBx) : 0.0f;

    for (uint py = py0 + lid.y; py <= py1; py += 8u) {
        uint rowOff = py * W;
        uint pxStart = px0 + lid.x;
        float3 rdRaw = rdBase + float(py) * dRdY + float(pxStart) * dRdX;
        float dnRaw = dot(rdRaw, wn);
        float uRay  = dot(rdRaw, t1w);
        float vRay  = dot(rdRaw, t2w);
        float cARay = hasA ? dot(rdRaw, cAx) : 0.0f;
        float cBRay = hasB ? dot(rdRaw, cBx) : 0.0f;
        for (uint px = pxStart; px <= px1; px += 8u) {
            if (dnRaw < -0.002f) {
                float z = numPlane / dnRaw;
                if (z > 0.0f && z < camFwd_far.w) {
                    float du = relU + z * uRay;
                    float dv = relV + z * vRay;
                    if (du * du * invSt1Sq + dv * dv * invSt2Sq <= discMul2) {
                        bool clipped = false;
                        if (hasA && (cA0 + z * cARay > 0.0f)) clipped = true;
                        if (!clipped && hasB && (cB0 + z * cBRay > 0.0f)) clipped = true;
                        if (!clipped) {
                            float lenRd = length(rdRaw);
                            if (dnRaw < -visFace * lenRd) {
                                float t = z * lenRd;
                                if (t > camUp_near.w && t < camFwd_far.w) {
                                    uint64_t key = (uint64_t(asuint(t)) << 32) | uint64_t(gid);
                                    InterlockedMin(gVisBufUAV[rowOff + px], key);
                                }
                            }
                        }
                    }
                }
            }
            rdRaw += dRdX8;
            dnRaw += ddnX8;
            uRay  += duX8;
            vRay  += dvX8;
            cARay += dcAX8;
            cBRay += dcBX8;
        }
    }
}

// ---- Pass B (Row 3: 100% Wave-Blended 16x16 Tile Depth-Band/Mask Reduction) ----
groupshared uint  shRedMinT;
groupshared uint  shRedMaxT;
groupshared uint  shRedMask;
groupshared uint  shRedAnyWave;
groupshared uint  shRedWaveMask[8];
groupshared float shPlnT[256];
groupshared uint  shPlnInfo[256]; // 0 = sky/non-planar; else (n_t1 & 0x3FFFFFu) | (1u << 31u)

[numthreads(16, 16, 1)]
void csTileDepthReduce(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = wid.xy * 16u + localPx8x4(lid);
    uint W = dims_u.x, H = dims_u.y;
    bool inBounds = (px.x < W && px.y < H);
    uint tileId = wid.y * counts_u.z + wid.x;

    if (lid == 0u) {
        shRedMinT = 0x7f7fffffu;
        shRedMaxT = 0u;
        shRedMask = 0u;
        shRedAnyWave = 0u;
    }
    if (lid < 8u) shRedWaveMask[lid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    bool hit = false;
    float t0 = 80.0f;
    if (inBounds) {
        uint64_t vis = gVisBufSRV[px.y * W + px.x];
        if (vis != 0xFFFFFFFFFFFFFFFFull) {
            hit = true;
            t0 = asfloat(uint(vis >> 32));
        }
    }

    // Warp-reduced min/max + exact hit mask BEFORE sky shading (preserves raster tile order!)
    uint4 hitBal = WaveActiveBallot(hit);
    if (WaveGetLaneCount() == 32u) {
        if (WaveIsFirstLane()) shRedWaveMask[lid >> 5u] = hitBal.x;
    } else if (hit) {
        InterlockedOr(shRedWaveMask[lid >> 5u], 1u << (lid & 31u));
    }

    uint wMin = WaveActiveMin(hit ? asuint(t0) : 0x7f7fffffu);
    uint wMax = WaveActiveMax(hit ? asuint(t0) : 0u);
    bool wAny = WaveActiveAnyTrue(hit);
    if (WaveIsFirstLane() && wAny) {
        InterlockedOr(shRedAnyWave, 1u);
        InterlockedMin(shRedMinT, wMin);
        InterlockedMax(shRedMaxT, wMax);
    }
    GroupMemoryBarrierWithGroupSync();

    if (shRedAnyWave == 0u) {
        if (lid == 0u) {
            TileBandInfo tb;
            tb.minT = 1e9f; tb.maxT = 0.0f; tb.invSpan32 = 0.0f; tb.depthMask = 0u;
            gTileBandUAV[tileId] = tb;
        }
        if (lid < 8u) gTileWaveMaskUAV[tileId * 8u + lid] = 0u;
    } else {
        float minT = asfloat(shRedMinT);
        float maxT = asfloat(shRedMaxT);
        float spanT = maxT - minT;
        float invSpan32 = (spanT > 1e-3f) ? (32.0f / spanT) : 0.0f;
        uint myBit = 0u;
        if (hit) {
            uint b = (invSpan32 > 0.0f) ? min(31u, uint(max(t0 - minT, 0.0f) * invSpan32)) : 0u;
            myBit = 1u << b;
        }
        uint wMask = WaveActiveBitOr(myBit);
        if (WaveIsFirstLane() && wMask != 0u) InterlockedOr(shRedMask, wMask);
        GroupMemoryBarrierWithGroupSync();

        if (lid < 8u) gTileWaveMaskUAV[tileId * 8u + lid] = shRedWaveMask[lid];
        if (lid == 0u) {
            TileBandInfo tb;
            tb.minT = minT; tb.maxT = maxT; tb.invSpan32 = invSpan32; tb.depthMask = shRedMask;
            gTileBandUAV[tileId] = tb;
            uint slot;
            InterlockedAdd(gVisCountUAV[1], 1u, slot);
            gActiveTilesUAV[slot] = tileId;
        }
    }

    // Shade sky pixels AFTER appending active tile (keeps gActiveTilesUAV spatially coherent)
    if (inBounds && !hit) {
        float2 uv = (float2(px) + 0.5f) / view_dims.xy;
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        float3 rd = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
        float3 bg = skyColW(rd) * 1.15f;
        gOutColorUAV[px] = float4(pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f), 1.0f);
        gOutDepthUAV[px] = 80.0f;
    }
}

// ---- Pass B (Row 4: LDS-Cached 3x3 Planar-Interior Fast-Path + Complex 16x16 Tile Reduction) ----
[numthreads(16, 16, 1)]
void csPlanarClassifyAndTileReduce(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint lid = lid2.y * 16u + lid2.x;
    uint2 lpx = localPx8x4(lid);
    uint2 px = wid.xy * 16u + lpx;
    uint lIdx = lpx.y * 16u + lpx.x;
    uint W = dims_u.x, H = dims_u.y;
    bool inBounds = (px.x < W && px.y < H);
    uint tileId = wid.y * counts_u.z + wid.x;

    if (lid == 0u) {
        shRedMinT = 0x7f7fffffu;
        shRedMaxT = 0u;
        shRedMask = 0u;
        shRedAnyWave = 0u;
    }
    if (lid < 8u) shRedWaveMask[lid] = 0u;

    bool hit = false;
    bool candPlanar = false;
    float t0 = 80.0f;
    uint winGid = 0xffffffffu;
    WavePkt32 winPk = (WavePkt32)0;
    float3 wn = float3(0.0f, 1.0f, 0.0f);
    float3 ro = camPos_tanX.xyz;
    float3 rd = float3(0.0f, 0.0f, 1.0f);

    if (inBounds) {
        uint64_t vis = gVisBufSRV[px.y * W + px.x];
        if (vis != 0xFFFFFFFFFFFFFFFFull) {
            hit = true;
            t0 = asfloat(uint(vis >> 32));
            winGid = uint(vis & 0xFFFFFFFFull);
            winPk = gWavePkt32SRV[winGid];
            candPlanar = (winPk.amp_fl_col & (1u << 11u)) != 0u;
        }
    }

    // Populate 16x16 LDS cache (2 KB): interior 14x14 pixels (76.6%) need ZERO extra global loads for 3x3 check!
    shPlnT[lIdx] = hit ? t0 : -1.0f;
    shPlnInfo[lIdx] = (hit && candPlanar) ? ((winPk.n_t1 & 0x3FFFFFu) | (1u << 31u)) : 0u;
    GroupMemoryBarrierWithGroupSync();

    bool isFast = false;
    bool needsWave = false;
    if (hit) {
        if (candPlanar && px.x > 0u && px.x + 1u < W && px.y > 0u && px.y + 1u < H) {
            float2 uv = (float2(px) + 0.5f) / view_dims.xy;
            float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
            rd = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
            wn = decodeOct11(winPk.n_t1);
            if (dot(rd, wn) < -0.08f) {
                bool nbOk = true;
                float tTol = max(0.06f, 0.025f * t0);
                uint myNormBits = winPk.n_t1 & 0x3FFFFFu;
                [unroll]
                for (int dy = -1; dy <= 1 && nbOk; dy++) {
                    int ny = int(lpx.y) + dy;
                    [unroll]
                    for (int dx = -1; dx <= 1 && nbOk; dx++) {
                        if (dx == 0 && dy == 0) continue;
                        int nx = int(lpx.x) + dx;
                        if (nx >= 0 && nx < 16 && ny >= 0 && ny < 16) {
                            uint nIdx = uint(ny) * 16u + uint(nx);
                            uint nInfo = shPlnInfo[nIdx];
                            if (nInfo == 0u) { nbOk = false; break; }
                            float nt = shPlnT[nIdx];
                            if (abs(nt - t0) > tTol) { nbOk = false; break; }
                            uint nNormBits = nInfo & 0x3FFFFFu;
                            if (nNormBits != myNormBits) {
                                float3 nwn = decodeOct11(nNormBits);
                                if (dot(nwn, wn) < 0.994f) { nbOk = false; break; }
                            }
                        } else {
                            uint64_t nv = gVisBufSRV[uint(int(px.y) + dy) * W + uint(int(px.x) + dx)];
                            if (nv == 0xFFFFFFFFFFFFFFFFull) { nbOk = false; break; }
                            float nt = asfloat(uint(nv >> 32));
                            if (abs(nt - t0) > tTol) { nbOk = false; break; }
                            uint ngid = uint(nv & 0xFFFFFFFFull);
                            if (ngid != winGid) {
                                WavePkt32 npk = gWavePkt32SRV[ngid];
                                if ((npk.amp_fl_col & (1u << 11u)) == 0u) { nbOk = false; break; }
                                uint nNormBits = npk.n_t1 & 0x3FFFFFu;
                                if (nNormBits != myNormBits) {
                                    float3 nwn = decodeOct11(nNormBits);
                                    if (dot(nwn, wn) < 0.994f) { nbOk = false; break; }
                                }
                            }
                        }
                    }
                }
                isFast = nbOk;
            }
        }
        needsWave = !isFast;
    }

    // Warp-reduced wave mask, stats & min/max BEFORE texture+9-tap-PCF shading!
    // Keeps gActiveTilesUAV in spatially coherent raster order (zero L2/tail-wave scrambling!)
    uint4 fastBal = WaveActiveBallot(isFast);
    uint4 waveBal = WaveActiveBallot(needsWave);
    if (WaveGetLaneCount() == 32u) {
        if (WaveIsFirstLane()) shRedWaveMask[lid >> 5u] = waveBal.x;
    } else if (needsWave) {
        InterlockedOr(shRedWaveMask[lid >> 5u], 1u << (lid & 31u));
    }

    uint fastCnt = countbits(fastBal.x) + countbits(fastBal.y);
    uint waveCnt = countbits(waveBal.x) + countbits(waveBal.y);
    uint wMin = WaveActiveMin(needsWave ? asuint(t0) : 0x7f7fffffu);
    uint wMax = WaveActiveMax(needsWave ? asuint(t0) : 0u);
    if (WaveIsFirstLane()) {
        if (fastCnt > 0u) InterlockedAdd(gStatsUAV[2], fastCnt);
        if (waveCnt > 0u) {
            InterlockedAdd(gStatsUAV[3], waveCnt);
            InterlockedOr(shRedAnyWave, 1u);
            InterlockedMin(shRedMinT, wMin);
            InterlockedMax(shRedMaxT, wMax);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (shRedAnyWave == 0u) {
        if (lid == 0u) {
            TileBandInfo tb;
            tb.minT = 1e9f; tb.maxT = 0.0f; tb.invSpan32 = 0.0f; tb.depthMask = 0u;
            gTileBandUAV[tileId] = tb;
        }
        if (lid < 8u) gTileWaveMaskUAV[tileId * 8u + lid] = 0u;
    } else {
        float minT = asfloat(shRedMinT);
        float maxT = asfloat(shRedMaxT);
        float spanT = maxT - minT;
        float invSpan32 = (spanT > 1e-3f) ? (32.0f / spanT) : 0.0f;
        uint myBit = 0u;
        if (needsWave) {
            uint b = (invSpan32 > 0.0f) ? min(31u, uint(max(t0 - minT, 0.0f) * invSpan32)) : 0u;
            myBit = 1u << b;
        }
        uint wMask = WaveActiveBitOr(myBit);
        if (WaveIsFirstLane() && wMask != 0u) InterlockedOr(shRedMask, wMask);
        GroupMemoryBarrierWithGroupSync();

        if (lid < 8u) gTileWaveMaskUAV[tileId * 8u + lid] = shRedWaveMask[lid];
        if (lid == 0u) {
            TileBandInfo tb;
            tb.minT = minT; tb.maxT = maxT; tb.invSpan32 = invSpan32; tb.depthMask = shRedMask;
            gTileBandUAV[tileId] = tb;
            uint slot;
            InterlockedAdd(gVisCountUAV[1], 1u, slot);
            gActiveTilesUAV[slot] = tileId;
        }
    }

    // Shade planar fast-path & sky pixels AFTER appending active tile (and with clampUv = true!)
    if (isFast) {
        float3 pHit = ro + rd * t0;
        float3 n = (dot(wn, rd) > 0.0f) ? -wn : wn;
        float3 fallbackCol = decodeRgb565(winPk.amp_fl_col);
        float3 baseCol = sampleWaveShade32(winGid, pHit, winPk.pos, t0, fallbackCol, true);
        float3 mapped = shadeDirectOnlyW(pHit, n, rd, baseCol, float2(px), t0);
        gOutColorUAV[px] = float4(mapped, 1.0f);
        gOutDepthUAV[px] = t0;
    } else if (inBounds && !hit) {
        float2 uv = (float2(px) + 0.5f) / view_dims.xy;
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        float3 rdSky = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
        float3 bg = skyColW(rdSky) * 1.15f;
        gOutColorUAV[px] = float4(pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f), 1.0f);
        gOutDepthUAV[px] = 80.0f;
    }
}

[numthreads(1, 1, 1)]
void csPrepActiveTilesIndirect() {
    uint nAct = gVisCountSRV[1];
    gStatsUAV[8]  = nAct;
    gStatsUAV[9]  = 1u;
    gStatsUAV[10] = 1u;
    uint nLrgBin = min(gVisCountSRV[3], counts_u.x);
    gStatsUAV[12] = nLrgBin;
    gStatsUAV[13] = 1u;
    gStatsUAV[14] = 1u;
}

// ---- Pass C: Hi-Z Band + 32-Bit Depth-Mask Culled 1-Bucket Tile Binning (16x16 Tiles + WaveMatch) ----
bool tileBandOverlap(TileBandInfo tb, float dLo, float dHi) {
    if (dHi < tb.minT || dLo > tb.maxT) return false;
    if (tb.invSpan32 > 0.0f) {
        int b0 = clamp(int(floor((dLo - tb.minT) * tb.invSpan32)), 0, 31);
        int b1 = clamp(int(floor((dHi - tb.minT) * tb.invSpan32)), 0, 31);
        uint w = uint(b1 - b0 + 1);
        uint pktMask = (w >= 32u) ? 0xFFFFFFFFu : (((1u << w) - 1u) << uint(b0));
        if ((tb.depthMask & pktMask) == 0u) return false;
    }
    return true;
}

[numthreads(64, 1, 1)]
void csPreBinCount(uint3 id : SV_DispatchThreadID) {
    uint gid = id.x;
    bool valid = (gid < counts_u.x);

    uint tx0 = 0u, tx1 = 0u, ty0 = 0u, ty1 = 0u;
    uint dLoHi16 = 0u;
    float dLo = 0.0f, dHi = 0.0f;
    uint rawRefs = 0u;
    bool vis = false;

    if (valid) {
        WavePkt32 pk = gWavePkt32SRV[gid];
        float3 wp = pk.pos;
        float st1, st2, sn;
        decodeStSn(pk.st_sn, st1, st2, sn);
        float3 rel = wp - camPos_tanX.xyz;
        float cz = dot(rel, camFwd_far.xyz);
        float rMax = max(wave_cfg.z * st1, 3.0f * sn);
        if (cz > camUp_near.w + 0.05f && cz - rMax < camFwd_far.w) {
            float3 wn, t1w;
            decodeNormalAndT1(pk.n_t1, wn, t1w);
            bool ds = (pk.amp_fl_col & (1u << 10u)) != 0u;
            if (ds && dot(wn, rel) > 0.0f) wn = -wn;
            if (ds || dot(wn, rel) < rMax + 0.35f * length(rel)) {
                float cx = dot(rel, camRight_tanY.xyz);
                float cy = dot(rel, camUp_near.xyz);
                float3 t2w = cross(wn, t1w);
                float3 a1c = float3(dot(t1w, camRight_tanY.xyz), dot(t1w, camUp_near.xyz), dot(t1w, camFwd_far.xyz)) * (wave_cfg.z * st1);
                float3 a2c = float3(dot(t2w, camRight_tanY.xyz), dot(t2w, camUp_near.xyz), dot(t2w, camFwd_far.xyz)) * (wave_cfg.z * st2);
                float3 a3c = float3(dot(wn,  camRight_tanY.xyz), dot(wn,  camUp_near.xyz), dot(wn,  camFwd_far.xyz)) * (3.0f * sn);
                float rz = sqrt(a1c.z * a1c.z + a2c.z * a2c.z + a3c.z * a3c.z);
                float4 ndc = (cz > rz + 0.08f)
                    ? anisoEllipsoidBoundsW(float3(cx, cy, cz), a1c, a2c, a3c, camPos_tanX.w, camRight_tanY.w)
                    : projectDiscBoundsTight(float3(cx, cy, cz), a1c, a2c, camPos_tanX.w, camRight_tanY.w, camUp_near.w);
                if (cz <= rz + 0.08f) {
                    float4 ndcSafe = anisoEllipsoidBoundsW(float3(cx, cy, rz + 0.08f), a1c, a2c, a3c, camPos_tanX.w, camRight_tanY.w);
                    ndc = float4(min(ndc.x, ndcSafe.x), max(ndc.y, ndcSafe.y), min(ndc.z, ndcSafe.z), max(ndc.w, ndcSafe.w));
                }
                if (!(ndc.y < -1.0f || ndc.x > 1.0f || ndc.w < -1.0f || ndc.z > 1.0f)) {
                    float W = view_dims.x, H = view_dims.y;
                    int px0 = clamp(int(floor((ndc.x * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
                    int px1 = clamp(int(floor((ndc.y * 0.5f + 0.5f) * W)), 0, int(dims_u.x) - 1);
                    int py0 = clamp(int(floor((0.5f - ndc.w * 0.5f) * H)), 0, int(dims_u.y) - 1);
                    int py1 = clamp(int(floor((0.5f - ndc.z * 0.5f) * H)), 0, int(dims_u.y) - 1);
                    tx0 = uint(px0) >> 4u; tx1 = uint(px1) >> 4u;
                    ty0 = uint(py0) >> 4u; ty1 = uint(py1) >> 4u;
                    rawRefs = (tx1 - tx0 + 1u) * (ty1 - ty0 + 1u);

                    float rCut = sqrt(max(7.5f * st1 * st1, 9.5f * sn * sn));
                    float maxShift = 12.6f / wave_cfg.x;
                    float d = length(rel);
                    float pad = rCut + maxShift;
                    dLoHi16 = f32tof16(max(d - pad - 0.02f, 0.0f)) | (f32tof16(min(d + pad + 0.02f, 65000.0f)) << 16u);
                    dLo = f16tof32(dLoHi16 & 0xFFFFu);
                    dHi = f16tof32(dLoHi16 >> 16u);
                    vis = true;
                }
            }
        }
    }

    // Wave-coalesced rawRefs stat (eliminates 190k-way atomic stall!)
    uint rawSum = WaveActiveSum(rawRefs);
    if (WaveIsFirstLane() && rawSum > 0u) InterlockedAdd(gStatsUAV[0], rawSum);

    uint tilesX = counts_u.z;
    bool isSingleSurv = false;
    bool isLargeBin = false;
    uint singleTid = 0u;
    uint surv = 0u;

    if (vis) {
        if (tx0 == tx1 && ty0 == ty1) {
            uint tid = ty0 * tilesX + tx0;
            if (tileBandOverlap(gTileBandSRV[tid], dLo, dHi)) {
                isSingleSurv = true;
                singleTid = tid;
                surv = 1u;
            }
        } else if (rawRefs <= 16u) {
            for (uint ty = ty0; ty <= ty1; ty++) {
                uint row = ty * tilesX;
                for (uint tx = tx0; tx <= tx1; tx++) {
                    uint tid = row + tx;
                    if (tileBandOverlap(gTileBandSRV[tid], dLo, dHi)) {
                        InterlockedAdd(gTileCountsUAV[tid], 1u);
                        surv++;
                    }
                }
            }
        } else {
            isLargeBin = true;
        }
    }

    // SM 6.5 WaveMatch coalescing for Morton-adjacent single-tile survivors!
    if (isSingleSurv) {
        uint4 m = WaveMatch(singleTid);
        uint lane = WaveGetLaneIndex();
        uint cnt = countbits(m.x) + countbits(m.y);
        uint leader = (m.x != 0u) ? firstbitlow(m.x) : (32u + firstbitlow(m.y));
        if (lane == leader) InterlockedAdd(gTileCountsUAV[singleTid], cnt);
    }

    // Wave-coalesced append to visible surviving small/med packet list
    bool hasSurv = (surv > 0u);
    uint4 sBal = WaveActiveBallot(hasSurv);
    uint sCnt = countbits(sBal.x) + countbits(sBal.y);
    if (sCnt > 0u) {
        uint baseVid = 0u;
        if (WaveIsFirstLane()) InterlockedAdd(gVisCountUAV[2], sCnt, baseVid);
        baseVid = WaveReadLaneFirst(baseVid);
        if (hasSurv) {
            uint vid = baseVid + WavePrefixCountBits(hasSurv);
            gProjBoundsUAV[vid] = uint4(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u), dLoHi16, gid);
        }
    }

    // Wave-coalesced append to large-packet cooperative bin list (> 16 tiles)
    uint4 lbBal = WaveActiveBallot(isLargeBin);
    uint lbCnt = countbits(lbBal.x) + countbits(lbBal.y);
    if (lbCnt > 0u) {
        uint baseSlot = 0u;
        if (WaveIsFirstLane()) InterlockedAdd(gVisCountUAV[3], lbCnt, baseSlot);
        baseSlot = WaveReadLaneFirst(baseSlot);
        if (isLargeBin) {
            uint slot = baseSlot + WavePrefixCountBits(isLargeBin);
            if (slot < counts_u.x) {
                gLargePktIdsUAV[slot] = gid;
                gLargeBoundsUAV[slot] = uint2(tx0 | (tx1 << 16u), ty0 | (ty1 << 16u));
            }
        }
    }
}

groupshared float2 shBinDLoHi;

void computeBinDLoHi(uint gid, out float dLo, out float dHi) {
    WavePkt32 pk = gWavePkt32SRV[gid];
    float st1, st2, sn;
    decodeStSn(pk.st_sn, st1, st2, sn);
    float rCut = sqrt(max(7.5f * st1 * st1, 9.5f * sn * sn));
    float maxShift = 12.6f / wave_cfg.x;
    float d = length(pk.pos - camPos_tanX.xyz);
    float pad = rCut + maxShift;
    uint dLoHi16 = f32tof16(max(d - pad - 0.02f, 0.0f)) | (f32tof16(min(d + pad + 0.02f, 65000.0f)) << 16u);
    dLo = f16tof32(dLoHi16 & 0xFFFFu);
    dHi = f16tof32(dLoHi16 >> 16u);
}

// Cooperative 8x8 threadgroup counting for large close-up packets (> 16 tiles)
[numthreads(8, 8, 1)]
void csPreBinLargeCount(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint largeTotal = min(gVisCountSRV[3], counts_u.x);
    if (wid.x >= largeTotal) return;
    uint gid = gLargePktIdsSRV[wid.x];
    if (lid.x == 0u && lid.y == 0u) {
        float dLo, dHi;
        computeBinDLoHi(gid, dLo, dHi);
        shBinDLoHi = float2(dLo, dHi);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 b = gLargeBoundsSRV[wid.x];
    uint tx0 = b.x & 0xFFFFu, tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xFFFFu, ty1 = b.y >> 16u;
    float dLo = shBinDLoHi.x, dHi = shBinDLoHi.y;
    uint tilesX = counts_u.z;
    for (uint ty = ty0 + lid.y; ty <= ty1; ty += 8u) {
        uint row = ty * tilesX;
        for (uint tx = tx0 + lid.x; tx <= tx1; tx += 8u) {
            uint tid = row + tx;
            if (tileBandOverlap(gTileBandSRV[tid], dLo, dHi)) {
                InterlockedAdd(gTileCountsUAV[tid], 1u);
            }
        }
    }
}

[numthreads(64, 1, 1)]
void csPreBinScatter(uint3 id : SV_DispatchThreadID) {
    uint vid = id.x;
    uint visCnt = gVisCountSRV[2];
    bool valid = (vid < visCnt);

    uint tx0 = 0u, tx1 = 0u, ty0 = 0u, ty1 = 0u, gid = 0u;
    float dLo = 0.0f, dHi = 0.0f;
    bool isSingle = false;
    uint singleTid = 0u;
    uint tilesX = counts_u.z;
    uint maxRefs = counts_u.y;

    if (valid) {
        uint4 b = gProjBoundsSRV[vid];
        tx0 = b.x & 0xFFFFu; tx1 = b.x >> 16u;
        ty0 = b.y & 0xFFFFu; ty1 = b.y >> 16u;
        dLo = f16tof32(b.z & 0xFFFFu);
        dHi = f16tof32(b.z >> 16u);
        gid = b.w;
        if (tx0 == tx1 && ty0 == ty1) {
            isSingle = true;
            singleTid = ty0 * tilesX + tx0;
        }
    }

    if (isSingle) {
        uint4 m = WaveMatch(singleTid);
        uint lane = WaveGetLaneIndex();
        uint cnt = countbits(m.x) + countbits(m.y);
        uint leader = (m.x != 0u) ? firstbitlow(m.x) : (32u + firstbitlow(m.y));
        uint baseOut = 0u;
        if (lane == leader) InterlockedAdd(gTileCursorsUAV[singleTid], cnt, baseOut);
        baseOut = WaveReadLaneAt(baseOut, leader);
        uint rank = (lane < 32u)
            ? countbits(m.x & ((1u << lane) - 1u))
            : (countbits(m.x) + countbits(m.y & ((1u << (lane - 32u)) - 1u)));
        uint outIdx = baseOut + rank;
        if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
        return;
    }

    if (!valid) return;
    for (uint ty = ty0; ty <= ty1; ty++) {
        uint row = ty * tilesX;
        for (uint tx = tx0; tx <= tx1; tx++) {
            uint tid = row + tx;
            if (tileBandOverlap(gTileBandSRV[tid], dLo, dHi)) {
                uint outIdx;
                InterlockedAdd(gTileCursorsUAV[tid], 1u, outIdx);
                if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
            }
        }
    }
}

// Cooperative 8x8 threadgroup scatter for large close-up packets (> 16 tiles)
[numthreads(8, 8, 1)]
void csPreBinLargeScatter(uint3 wid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint largeTotal = min(gVisCountSRV[3], counts_u.x);
    if (wid.x >= largeTotal) return;
    uint gid = gLargePktIdsSRV[wid.x];
    if (lid.x == 0u && lid.y == 0u) {
        float dLo, dHi;
        computeBinDLoHi(gid, dLo, dHi);
        shBinDLoHi = float2(dLo, dHi);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 b = gLargeBoundsSRV[wid.x];
    uint tx0 = b.x & 0xFFFFu, tx1 = b.x >> 16u;
    uint ty0 = b.y & 0xFFFFu, ty1 = b.y >> 16u;
    float dLo = shBinDLoHi.x, dHi = shBinDLoHi.y;
    uint tilesX = counts_u.z;
    uint maxRefs = counts_u.y;
    for (uint ty = ty0 + lid.y; ty <= ty1; ty += 8u) {
        uint row = ty * tilesX;
        for (uint tx = tx0 + lid.x; tx <= tx1; tx += 8u) {
            uint tid = row + tx;
            if (tileBandOverlap(gTileBandSRV[tid], dLo, dHi)) {
                uint outIdx;
                InterlockedAdd(gTileCursorsUAV[tid], 1u, outIdx);
                if (outIdx < maxRefs) gTilePktsUAV[outIdx] = gid;
            }
        }
    }
}

// ---- Pass D: Pre-Bracketed 16x16 Wave Resolve (8x4 Warp-Swizzled + SoA 128-Packet LDS!) ----
// ZERO seed loop! ZERO 8-bucket scan! ZERO slab compaction! Direct 2D dispatch preserves hardware tile locality!
[numthreads(16, 16, 1)]
void csWaveResolvePrebracket(uint3 wid : SV_GroupID, uint3 lid2 : SV_GroupThreadID) {
    uint tilesX = counts_u.z;
    uint tileId = wid.y * tilesX + wid.x;
    if (gTileBandSRV[tileId].minT > 1e8f) return;

    uint lid = lid2.y * 16u + lid2.x;
    uint2 px = uint2(wid.x * 16u, wid.y * 16u) + localPx8x4(lid);
    uint W = dims_u.x, H = dims_u.y;
    bool inBounds = (px.x < W && px.y < H);

    uint maskWord = gTileWaveMaskSRV[tileId * 8u + (lid >> 5u)];
    bool needsWave = inBounds && (((maskWord >> (lid & 31u)) & 1u) != 0u);

    if (lid == 0u) shWaveNeedR2 = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint maxRefs = counts_u.y;
    uint tStart = min(gTileOffsetsSRV[tileId], maxRefs);
    uint tEnd = min(gTileOffsetsSRV[tileId + 1u], maxRefs);
    uint tCount = (tEnd > tStart) ? (tEnd - tStart) : 0u;

    float3 ro = camPos_tanX.xyz;
    float3 rd = float3(0.0f, 0.0f, 1.0f);

    float t0 = 80.0f;
    bool hit0 = false;
    float3 n0 = float3(0.0f, 1.0f, 0.0f);
    float k0 = wave_cfg.x;

    if (needsWave) {
        uint64_t vis = gVisBufSRV[px.y * W + px.x];
        if (vis != 0xFFFFFFFFFFFFFFFFull) {
            float2 uv = (float2(px) + 0.5f) / view_dims.xy;
            float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
            rd = normalize(camFwd_far.xyz + ndc.x * camPos_tanX.w * camRight_tanY.xyz + ndc.y * camRight_tanY.w * camUp_near.xyz);
            t0 = asfloat(uint(vis >> 32));
            uint winGid = uint(vis & 0xFFFFFFFFull);
            WavePkt32 winPk = gWavePkt32SRV[winGid];
            float st1, st2, sn;
            decodeStSn(winPk.st_sn, st1, st2, sn);
            n0 = decodeOct11(winPk.n_t1);
            bool ds = (winPk.amp_fl_col & (1u << 10u)) != 0u;
            if (ds && dot(n0, winPk.pos - ro) > 0.0f) n0 = -n0;
            k0 = (1.0f / max(sn, 1e-4f)) * 1.55f;
            hit0 = true;
        }
    }

    bool cachedInShared = (tCount <= WAVE_BATCH_32);
    if (cachedInShared) {
        if (lid < tCount) {
            uint gid = gTilePktsSRV[min(tStart + lid, maxRefs - 1u)];
            unpackPkt32ToSoaLds(lid, gid, ro);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    WaveEvalRes s1 = evalWaveSum32At(ro + rd * t0, ro, hit0, n0, tStart, tCount, cachedInShared, false, lid);
    float t1 = t0; bool ok1 = false; bool conv = false;
    if (hit0) {
        float4 A = s1.a; float3 B = s1.n;
        float norm = A.w / max(A.z, 1e-20f);
        float len1 = length(A.xy); float str1 = len1 * norm; float th1 = atan2(A.y, A.x);
        float3 n1 = normalize(B + 1e-12f);
        ok1 = (A.z > 1e-5f) && (dot(rd, n1) <= -0.25f * test_cfg.y);
        float slope = min(dot(rd, B) / max(len1, 1e-20f), -test_cfg.w);
        float lim = 3.14159f / k0 / max(-slope, 0.25f);
        t1 = t0 - clamp((th1 / k0) / slope, -lim, lim);
        conv = ok1 && (str1 >= test_cfg.x) && (abs(th1) <= 0.18f) && (dot(rd, n1) <= -max(test_cfg.y * 1.4f, 0.08f));
        if (!cachedInShared && ok1 && !conv) InterlockedOr(shWaveNeedR2, 1u);
    }
    if (!cachedInShared) GroupMemoryBarrierWithGroupSync();

    WaveEvalRes s2 = s1;
    if (cachedInShared) {
        // Per-warp Round 2: ONLY warps with >= 1 unconverged pixel run Round 2, ZERO barriers!
        if (WaveActiveAnyTrue(hit0 && ok1 && !conv)) {
            WaveEvalRes s2n = evalWaveSum32At(ro + rd * t1, ro, hit0 && ok1 && !conv, n0, tStart, tCount, true, false, lid);
            if (!conv && s2n.a.z > 1e-5f) s2 = s2n;
        }
    } else if (shWaveNeedR2 != 0u) {
        WaveEvalRes s2n = evalWaveSum32At(ro + rd * t1, ro, hit0 && ok1 && !conv, n0, tStart, tCount, false, false, lid);
        if (!conv && s2n.a.z > 1e-5f) s2 = s2n;
    }

    if (!needsWave || !hit0) return;

    float3 mappedOut = 0.0f;
    float tFinal = 80.0f;
    bool wroteHit = false;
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
            float3 fallbackCol = s2.c / max(A2.z, 1e-20f);
            float3 baseCol = sampleWaveShade32(s2.bestSrc, pHit, s2.bestP, length(pHit - ro), fallbackCol, true);
            mappedOut = shadeDirectOnlyW(pHit, n, rd, baseCol, float2(px), t);
            tFinal = t;
            wroteHit = true;
        }
    }
    if (!wroteHit) {
        float3 bg = skyColW(rd) * 1.15f;
        mappedOut = pow(acesTonemapW(bg * env_cfg.x), 1.0f / 2.2f);
    }
    gOutColorUAV[px] = float4(mappedOut, 1.0f);
    gOutDepthUAV[px] = tFinal;
}

#endif // WAVE_FP16
