#pragma once
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using Microsoft::WRL::ComPtr;

// ============================================================ Shared GPU Structs (Exact HLSL Parity)
// Compact 48-byte DXR hit-shading metadata (ZERO dead software-BVH v0/e1/e2 fields!)
struct alignas(16) TriData {
    float nor[3];
    uint32_t flags;      // bit0=ds, bit1=alphaMask
    float uv0[2];
    float uv1[2];
    float uv2[2];
    int32_t texLayer;
    uint32_t tintPacked; // RGB9E5
};
static_assert(sizeof(TriData) == 48, "TriData size mismatch");

struct TriVertex {
    float p[3];
    float n[3];
    float uv_tex_fl[4];
    float tint[3];
};
static_assert(sizeof(TriVertex) == 52, "TriVertex size mismatch");

struct alignas(16) EvalSurfel {
    float p_r[4];
    float n_ds[4];
    float alb_p[4];
};
static_assert(sizeof(EvalSurfel) == 48, "EvalSurfel size mismatch");

struct alignas(16) Packet {
    float p_st1[4];
    float n_st2[4];
    float t1_ds[4];
    float col_tex[4];
    float uvU[4];
    float uvV[4];
    float uvLim[4];
    float clipA[4];
    float clipB[4];
};
static_assert(sizeof(Packet) == 144, "Packet size mismatch");

// ============================================================ Minimal Self-Contained JSON Parser (for Sponza.gltf)
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal& operator[](const std::string& k) const {
        static const JsonVal nil;
        auto it = obj.find(k);
        return (it != obj.end()) ? it->second : nil;
    }
    bool has(const std::string& k) const { return type == J_OBJ && obj.find(k) != obj.end(); }
    int asInt(int def = 0) const { return type == J_NUM ? static_cast<int>(num) : def; }
    float asFloat(float def = 0.0f) const { return type == J_NUM ? static_cast<float>(num) : def; }
};

class JsonParser {
    const std::string& s;
    size_t p = 0;

    void skipWs() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    }
    std::string parseString() {
        std::string out;
        if (p < s.size() && s[p] == '"') p++;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                p++;
                char c = s[p++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p < s.size() && s[p] == '"') p++;
        return out;
    }
public:
    explicit JsonParser(const std::string& src) : s(src) {}
    JsonVal parse() {
        skipWs();
        JsonVal v;
        if (p >= s.size()) return v;
        char c = s[p];
        if (c == '{') {
            v.type = JsonVal::J_OBJ;
            p++;
            skipWs();
            if (p < s.size() && s[p] == '}') { p++; return v; }
            while (p < s.size()) {
                skipWs();
                std::string key = parseString();
                skipWs();
                if (p < s.size() && s[p] == ':') p++;
                v.obj[key] = parse();
                skipWs();
                if (p < s.size() && s[p] == ',') { p++; continue; }
                if (p < s.size() && s[p] == '}') { p++; break; }
                break;
            }
        } else if (c == '[') {
            v.type = JsonVal::J_ARR;
            p++;
            skipWs();
            if (p < s.size() && s[p] == ']') { p++; return v; }
            while (p < s.size()) {
                v.arr.push_back(parse());
                skipWs();
                if (p < s.size() && s[p] == ',') { p++; continue; }
                if (p < s.size() && s[p] == ']') { p++; break; }
                break;
            }
        } else if (c == '"') {
            v.type = JsonVal::J_STR;
            v.str = parseString();
        } else if (c == 't' && s.compare(p, 4, "true") == 0) {
            v.type = JsonVal::J_BOOL; v.b = true; p += 4;
        } else if (c == 'f' && s.compare(p, 5, "false") == 0) {
            v.type = JsonVal::J_BOOL; v.b = false; p += 5;
        } else if (c == 'n' && s.compare(p, 4, "null") == 0) {
            v.type = JsonVal::J_NULL; p += 4;
        } else {
            v.type = JsonVal::J_NUM;
            const char* start = s.c_str() + p;
            char* end = nullptr;
            v.num = std::strtod(start, &end);
            p = static_cast<size_t>(end - s.c_str());
        }
        return v;
    }
};

// ============================================================ Deterministic PRNG (Exact JS Parity)
struct SeededRng {
    int32_t s;
    explicit SeededRng(int32_t seed) : s(seed) {}
    float next() {
        uint32_t u = static_cast<uint32_t>(s);
        u = (u ^ (u >> 15)) * 0x2c1b3c6du + 0x9e3779b9u;
        s = static_cast<int32_t>(u);
        uint32_t r = (u ^ (u >> 13));
        return static_cast<float>(static_cast<double>(r) / 4294967296.0);
    }
};

// ============================================================ RGB9E5 & Oct8 Bit Packing (Exact Parity)
inline uint32_t packRGB9E5(float r, float g, float b) {
    float cr = std::isfinite(r) ? std::max(0.0f, std::min(65408.0f, r)) : 0.0f;
    float cg = std::isfinite(g) ? std::max(0.0f, std::min(65408.0f, g)) : 0.0f;
    float cb = std::isfinite(b) ? std::max(0.0f, std::min(65408.0f, b)) : 0.0f;
    float maxC = std::max(cr, std::max(cg, cb));
    if (maxC <= 0.0f) return 0u;
    int expShared = std::max(0, std::min(31, static_cast<int>(std::floor(std::log2(maxC))) + 16));
    double denom = std::pow(2.0, expShared - 24);
    int maxM = static_cast<int>(std::floor(maxC / denom + 0.5));
    if (maxM == 512) {
        expShared = std::min(31, expShared + 1);
        denom *= 2.0;
    }
    uint32_t rm = static_cast<uint32_t>(std::max(0, std::min(511, static_cast<int>(std::floor(cr / denom + 0.5)))));
    uint32_t gm = static_cast<uint32_t>(std::max(0, std::min(511, static_cast<int>(std::floor(cg / denom + 0.5)))));
    uint32_t bm = static_cast<uint32_t>(std::max(0, std::min(511, static_cast<int>(std::floor(cb / denom + 0.5)))));
    return (static_cast<uint32_t>(expShared) << 27u) | (bm << 18u) | (gm << 9u) | rm;
}

inline void packOct8(float nx, float ny, float nz, uint32_t& qx, uint32_t& qy) {
    float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
    if (l1 < 1e-8f) l1 = 1.0f;
    float ox = nx / l1, oy = ny / l1;
    if (nz < 0.0f) {
        float t0 = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float t1 = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = t0; oy = t1;
    }
    qx = static_cast<uint32_t>(std::max(0, std::min(255, static_cast<int>(std::lround((ox * 0.5f + 0.5f) * 255.0f)))));
    qy = static_cast<uint32_t>(std::max(0, std::min(255, static_cast<int>(std::lround((oy * 0.5f + 0.5f) * 255.0f)))));
}

inline void packBitSurfel(
    uint32_t lx4, uint32_t ly4, uint32_t lz4,
    float nx, float ny, float nz, bool ds, float rad,
    float ar, float ag, float ab,
    uint32_t& w0, uint32_t& w1
) {
    uint32_t qx = 0, qy = 0;
    packOct8(nx, ny, nz, qx, qy);
    uint32_t radIdx = static_cast<uint32_t>(std::max(0, std::min(7, static_cast<int>(std::lround((rad - 0.06f) / 0.02f)))));
    w0 = (lx4 & 15u) |
         ((ly4 & 15u) << 4u) |
         ((lz4 & 15u) << 8u) |
         ((qx & 255u) << 12u) |
         ((qy & 255u) << 20u) |
         ((ds ? 1u : 0u) << 28u) |
         ((radIdx & 7u) << 29u);
    w1 = packRGB9E5(ar, ag, ab);
}

// ============================================================ WIC Image Loader (512x512 RGBA8)
struct TextureRGBA8 {
    int w = 512, h = 512;
    std::vector<uint8_t> px;
};

inline bool loadImageWic512(IWICImagingFactory* factory, const std::wstring& path, TextureRGBA8& out) {
    ComPtr<IWICBitmapDecoder> decoder;
    if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &decoder)))
        return false;
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(decoder->GetFrame(0, &frame))) return false;

    ComPtr<IWICBitmapScaler> scaler;
    if (FAILED(factory->CreateBitmapScaler(&scaler))) return false;
    if (FAILED(scaler->Initialize(frame.Get(), 512, 512, WICBitmapInterpolationModeFant))) return false;

    ComPtr<IWICFormatConverter> conv;
    if (FAILED(factory->CreateFormatConverter(&conv))) return false;
    if (FAILED(conv->Initialize(scaler.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom)))
        return false;

    out.w = 512; out.h = 512;
    out.px.resize(512u * 512u * 4u);
    return SUCCEEDED(conv->CopyPixels(nullptr, 512u * 4u, static_cast<UINT>(out.px.size()), out.px.data()));
}

inline void sampleTexelLinear(const TextureRGBA8& tex, float u, float v, float out[4]) {
    u = u - std::floor(u);
    v = v - std::floor(v);
    int ix = std::min(tex.w - 1, std::max(0, static_cast<int>(std::floor(u * tex.w))));
    int iy = std::min(tex.h - 1, std::max(0, static_cast<int>(std::floor(v * tex.h))));
    size_t o = (static_cast<size_t>(iy) * tex.w + ix) * 4u;
    out[0] = std::pow(tex.px[o] / 255.0f, 2.2f);
    out[1] = std::pow(tex.px[o + 1] / 255.0f, 2.2f);
    out[2] = std::pow(tex.px[o + 2] / 255.0f, 2.2f);
    out[3] = tex.px[o + 3] / 255.0f;
}

// ============================================================ Sponza Scene Container
struct SponzaScene {
    uint32_t nT = 0;
    uint32_t nOpaque = 0;
    uint32_t nAlphaMask = 0;
    std::vector<float> pos;      // nT * 9
    std::vector<float> nor;      // nT * 9
    std::vector<float> uv;       // nT * 6
    std::vector<int16_t> texOf;  // nT
    std::vector<uint8_t> flagsOf;// nT (bit0=ds, bit1=alphaMask)
    std::vector<float> tintOf;   // nT * 3
    std::vector<float> cdf;      // nT
    std::vector<float> triArea;  // nT
    std::vector<float> triAlt;   // nT
    std::vector<uint8_t> triInt; // nT
    float area = 0.0f;
    float rawArea = 0.0f;
    float bMin[3] = { 1e9f, 1e9f, 1e9f };
    float bMax[3] = { -1e9f, -1e9f, -1e9f };
    std::vector<TextureRGBA8> texs;
    std::vector<TriVertex> vbo;       // nT * 3
    std::vector<float> blasPos;       // nT * 9 (raw vertex positions for DXR BLAS)
    std::vector<TriData> triData;     // nT (for DXR hit shading)
};

inline bool loadSponzaGltf(const std::string& dir, SponzaScene& sc) {
    std::ifstream fg(dir + "Sponza.gltf");
    if (!fg) { std::cerr << "Failed to open " << dir << "Sponza.gltf\n"; return false; }
    std::string jsonStr((std::istreambuf_iterator<char>(fg)), std::istreambuf_iterator<char>());

    std::ifstream fb(dir + "Sponza.bin", std::ios::binary | std::ios::ate);
    if (!fb) { std::cerr << "Failed to open " << dir << "Sponza.bin\n"; return false; }
    size_t binSize = static_cast<size_t>(fb.tellg());
    fb.seekg(0);
    std::vector<uint8_t> bin(binSize);
    fb.read(reinterpret_cast<char*>(bin.data()), static_cast<std::streamsize>(binSize));

    JsonParser parser(jsonStr);
    JsonVal gltf = parser.parse();

    float scale[3] = { 1.0f, 1.0f, 1.0f };
    const auto& node0 = gltf["nodes"].arr[0];
    if (node0.has("scale") && node0["scale"].arr.size() == 3) {
        for (int k = 0; k < 3; k++) scale[k] = node0["scale"].arr[k].asFloat(1.0f);
    }

    struct MatInfo {
        std::string uri;
        float factor[4] = { 1, 1, 1, 1 };
        bool cut = false;
        bool ds = false;
    };
    const auto& matsArr = gltf["materials"].arr;
    const auto& texsArr = gltf["textures"].arr;
    const auto& imgsArr = gltf["images"].arr;

    std::vector<MatInfo> mats(matsArr.size());
    std::map<std::string, int> uriToLayer;
    std::vector<std::string> uniqueUris;

    for (size_t i = 0; i < matsArr.size(); i++) {
        const auto& m = matsArr[i];
        MatInfo& mi = mats[i];
        mi.cut = (m["alphaMode"].str == "MASK");
        mi.ds = m["doubleSided"].b;
        const auto& pbr = m["pbrMetallicRoughness"];
        if (pbr.has("baseColorFactor") && pbr["baseColorFactor"].arr.size() >= 3) {
            for (int k = 0; k < 4 && k < static_cast<int>(pbr["baseColorFactor"].arr.size()); k++)
                mi.factor[k] = pbr["baseColorFactor"].arr[k].asFloat(1.0f);
        }
        if (pbr.has("baseColorTexture")) {
            int ti = pbr["baseColorTexture"]["index"].asInt(-1);
            if (ti >= 0 && ti < static_cast<int>(texsArr.size())) {
                int srcIdx = texsArr[ti]["source"].asInt(-1);
                if (srcIdx >= 0 && srcIdx < static_cast<int>(imgsArr.size())) {
                    mi.uri = imgsArr[srcIdx]["uri"].str;
                    if (!mi.uri.empty() && uriToLayer.find(mi.uri) == uriToLayer.end()) {
                        int idx = static_cast<int>(uniqueUris.size());
                        uriToLayer[mi.uri] = idx;
                        uniqueUris.push_back(mi.uri);
                    }
                }
            }
        }
    }

    // Load all unique baseColor textures via WIC
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ComPtr<IWICImagingFactory> wicFactory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wicFactory)))) {
        std::cerr << "Failed to create WIC factory\n";
        return false;
    }

    sc.texs.resize(uniqueUris.size());
    for (size_t i = 0; i < uniqueUris.size(); i++) {
        std::string full = dir + uniqueUris[i];
        std::wstring wpath(full.begin(), full.end());
        if (!loadImageWic512(wicFactory.Get(), wpath, sc.texs[i])) {
            std::cerr << "Warning: failed to load texture " << full << ", using fallback gray\n";
            sc.texs[i].w = 512; sc.texs[i].h = 512;
            sc.texs[i].px.assign(512u * 512u * 4u, 180);
        }
    }

    const auto& accessors = gltf["accessors"].arr;
    const auto& bufferViews = gltf["bufferViews"].arr;
    const auto& prims = gltf["meshes"].arr[0]["primitives"].arr;

    struct AccView { size_t count, off, stride; int ct; };
    auto readAcc = [&](int accIdx) -> AccView {
        const auto& acc = accessors[accIdx];
        const auto& bv = bufferViews[acc["bufferView"].asInt()];
        size_t off = static_cast<size_t>(bv["byteOffset"].asInt(0)) + static_cast<size_t>(acc["byteOffset"].asInt(0));
        int comps = 1;
        if (acc["type"].str == "VEC2") comps = 2;
        else if (acc["type"].str == "VEC3") comps = 3;
        else if (acc["type"].str == "VEC4") comps = 4;
        int ct = acc["componentType"].asInt(5126);
        size_t elemSz = (ct == 5126 || ct == 5125) ? 4u : 2u;
        size_t stride = bv.has("byteStride") ? static_cast<size_t>(bv["byteStride"].asInt()) : (comps * elemSz);
        return { static_cast<size_t>(acc["count"].asInt()), off, stride, ct };
    };

    uint32_t totalTris = 0;
    for (const auto& pr : prims) {
        totalTris += static_cast<uint32_t>(accessors[pr["indices"].asInt()]["count"].asInt() / 3);
    }

    sc.nT = totalTris;
    sc.pos.resize(totalTris * 9u);
    sc.nor.resize(totalTris * 9u);
    sc.uv.resize(totalTris * 6u);
    sc.texOf.resize(totalTris);
    sc.flagsOf.resize(totalTris);
    sc.tintOf.resize(totalTris * 3u);
    sc.cdf.resize(totalTris);
    sc.triArea.resize(totalTris);
    sc.triAlt.resize(totalTris);
    sc.triInt.resize(totalTris);
    sc.vbo.resize(totalTris * 3u);
    sc.blasPos.resize(totalTris * 9u);
    sc.triData.resize(totalTris);

    uint32_t triAt = 0;
    double area = 0.0, rawArea = 0.0;

    auto readF32 = [&](size_t off) -> float {
        float v; std::memcpy(&v, bin.data() + off, 4); return v;
    };
    auto readU16 = [&](size_t off) -> uint32_t {
        uint16_t v; std::memcpy(&v, bin.data() + off, 2); return v;
    };
    auto readU32 = [&](size_t off) -> uint32_t {
        uint32_t v; std::memcpy(&v, bin.data() + off, 4); return v;
    };

    // Partition primitives: pass 0 = opaque triangles [0..nOpaque-1], pass 1 = alpha-masked triangles [nOpaque..nT-1]
    // so DXR 1.1 BLAS can mark opaque geometry OPAQUE and alpha-masked foliage/chains NONE (exact inline alpha-test!).
    for (int alphaPass = 0; alphaPass < 2; alphaPass++) {
        if (alphaPass == 1) sc.nOpaque = triAt;
        for (const auto& pr : prims) {
            int matIdx = pr.has("material") ? pr["material"].asInt(0) : 0;
            const MatInfo& mat = mats[matIdx];
            if ((alphaPass == 0 && mat.cut) || (alphaPass == 1 && !mat.cut)) continue;

            const auto& attrs = pr["attributes"];
            AccView pA = readAcc(attrs["POSITION"].asInt());
            AccView nA = readAcc(attrs["NORMAL"].asInt());
            AccView uA = readAcc(attrs["TEXCOORD_0"].asInt());
            AccView iA = readAcc(pr["indices"].asInt());
            int16_t layer = !mat.uri.empty() ? static_cast<int16_t>(uriToLayer[mat.uri]) : -1;
            uint8_t fl = static_cast<uint8_t>((mat.ds ? 1 : 0) | (mat.cut ? 2 : 0));

            uint32_t nLocalTris = static_cast<uint32_t>(iA.count / 3);
            for (uint32_t t = 0; t < nLocalTris; t++) {
                uint32_t idxs[3];
                for (int k = 0; k < 3; k++) {
                    size_t io = iA.off + (t * 3u + k) * iA.stride;
                    idxs[k] = (iA.ct == 5125) ? readU32(io) : readU16(io);
                }
                size_t po = static_cast<size_t>(triAt) * 9u;
                size_t uo = static_cast<size_t>(triAt) * 6u;
                for (int k = 0; k < 3; k++) {
                    uint32_t vi = idxs[k];
                    size_t bp = pA.off + vi * pA.stride;
                    float x = readF32(bp) * scale[0];
                    float y = readF32(bp + 4) * scale[1];
                    float z = readF32(bp + 8) * scale[2];
                    sc.pos[po + k * 3] = x; sc.pos[po + k * 3 + 1] = y; sc.pos[po + k * 3 + 2] = z;
                    sc.blasPos[po + k * 3] = x; sc.blasPos[po + k * 3 + 1] = y; sc.blasPos[po + k * 3 + 2] = z;
                    sc.bMin[0] = std::min(sc.bMin[0], x); sc.bMin[1] = std::min(sc.bMin[1], y); sc.bMin[2] = std::min(sc.bMin[2], z);
                    sc.bMax[0] = std::max(sc.bMax[0], x); sc.bMax[1] = std::max(sc.bMax[1], y); sc.bMax[2] = std::max(sc.bMax[2], z);

                    size_t bn = nA.off + vi * nA.stride;
                    float nx = readF32(bn), ny = readF32(bn + 4), nz = readF32(bn + 8);
                    float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (nl < 1e-8f) nl = 1.0f;
                    nx /= nl; ny /= nl; nz /= nl;
                    sc.nor[po + k * 3] = nx; sc.nor[po + k * 3 + 1] = ny; sc.nor[po + k * 3 + 2] = nz;

                    size_t bu = uA.off + vi * uA.stride;
                    float tu = readF32(bu), tv = readF32(bu + 4);
                    sc.uv[uo + k * 2] = tu; sc.uv[uo + k * 2 + 1] = tv;

                    TriVertex& v = sc.vbo[static_cast<size_t>(triAt) * 3u + k];
                    v.p[0] = x; v.p[1] = y; v.p[2] = z;
                    v.n[0] = nx; v.n[1] = ny; v.n[2] = nz;
                    v.uv_tex_fl[0] = tu; v.uv_tex_fl[1] = tv; v.uv_tex_fl[2] = static_cast<float>(layer); v.uv_tex_fl[3] = static_cast<float>(fl);
                    v.tint[0] = mat.factor[0]; v.tint[1] = mat.factor[1]; v.tint[2] = mat.factor[2];
                }

                float e1x = sc.pos[po + 3] - sc.pos[po], e1y = sc.pos[po + 4] - sc.pos[po + 1], e1z = sc.pos[po + 5] - sc.pos[po + 2];
                float e2x = sc.pos[po + 6] - sc.pos[po], e2y = sc.pos[po + 7] - sc.pos[po + 1], e2z = sc.pos[po + 8] - sc.pos[po + 2];
                float e3x = sc.pos[po + 6] - sc.pos[po + 3], e3y = sc.pos[po + 7] - sc.pos[po + 4], e3z = sc.pos[po + 8] - sc.pos[po + 5];
                float cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
                float cl = std::sqrt(cx * cx + cy * cy + cz * cz);
                float triA = cl * 0.5f;
                float gnx = cl > 1e-8f ? cx / cl : 0.0f;
                float gny = cl > 1e-8f ? cy / cl : 1.0f;
                float gnz = cl > 1e-8f ? cz / cl : 0.0f;

                float l1 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
                float l2 = std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
                float l3 = std::sqrt(e3x * e3x + e3y * e3y + e3z * e3z);
                float maxL = std::max(l1, std::max(l2, l3));
                sc.triAlt[triAt] = maxL > 1e-6f ? (2.0f * triA / maxL) : 0.0f;

                rawArea += triA;
                sc.triArea[triAt] = triA;
                float mx = (sc.pos[po] + sc.pos[po + 3] + sc.pos[po + 6]) / 3.0f;
                float my = (sc.pos[po + 1] + sc.pos[po + 4] + sc.pos[po + 7]) / 3.0f;
                float mz = (sc.pos[po + 2] + sc.pos[po + 5] + sc.pos[po + 8]) / 3.0f;
                bool interiorEval = (std::fabs(mx) < 11.8f && std::fabs(mz) < 5.5f && my < 10.1f);
                bool interiorPkt  = (std::fabs(mx) < 11.8f && std::fabs(mz) < 5.5f && my < 11.6f);
                sc.triInt[triAt] = interiorPkt ? 1 : 0;
                area += triA * (interiorEval ? 3.5 : 0.7);
                sc.cdf[triAt] = static_cast<float>(area);
                sc.texOf[triAt] = layer;
                sc.flagsOf[triAt] = fl;
                sc.tintOf[triAt * 3u] = mat.factor[0];
                sc.tintOf[triAt * 3u + 1u] = mat.factor[1];
                sc.tintOf[triAt * 3u + 2u] = mat.factor[2];

                TriData& td = sc.triData[triAt];
                td.nor[0] = gnx; td.nor[1] = gny; td.nor[2] = gnz;
                td.flags = fl;
                td.uv0[0] = sc.uv[uo]; td.uv0[1] = sc.uv[uo + 1];
                td.uv1[0] = sc.uv[uo + 2]; td.uv1[1] = sc.uv[uo + 3];
                td.uv2[0] = sc.uv[uo + 4]; td.uv2[1] = sc.uv[uo + 5];
                td.texLayer = static_cast<int32_t>(layer);
                td.tintPacked = packRGB9E5(mat.factor[0], mat.factor[1], mat.factor[2]);

                triAt++;
            }
        }
    }
    sc.nAlphaMask = triAt - sc.nOpaque;
    sc.area = static_cast<float>(area);
    sc.rawArea = static_cast<float>(rawArea);
    return true;
}

// ============================================================ Exact 7,340 Eval Surfel Scatter (bit-radiance.html Parity)
struct EvalSurfelSet {
    std::vector<EvalSurfel> surfels;
    std::vector<uint32_t> cellRanges; // 32*16*24 * 2
    std::vector<uint32_t> cellIdx;    // n
    float effArea = 0.0f;
    float discR = 0.0f;
};

inline EvalSurfelSet scatterEvalSurfels(const SponzaScene& sc, const float gMin[3], const float gMax[3], uint32_t target = 8192, float over = 4.0f) {
    SeededRng rng(1337);
    uint32_t M = static_cast<uint32_t>(target * over);
    std::vector<float> pos(M * 3u), nor(M * 3u), col(M * 3u);
    std::vector<uint8_t> ds(M);
    uint32_t k = 0;

    for (uint32_t i = 0; i < M; i++) {
        float r = rng.next() * sc.area;
        uint32_t lo = 0, hi = sc.nT - 1;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (sc.cdf[mid] < r) lo = mid + 1; else hi = mid;
        }
        float u = rng.next(), v = rng.next();
        if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
        float w = 1.0f - u - v;
        size_t o = static_cast<size_t>(lo) * 9u, uo = static_cast<size_t>(lo) * 6u;
        int16_t tx = sc.texOf[lo];
        uint8_t fl = sc.flagsOf[lo];
        float pr = sc.tintOf[lo * 3u], pg = sc.tintOf[lo * 3u + 1u], pb = sc.tintOf[lo * 3u + 2u];
        float cr = pr * 0.72f, cg = pg * 0.72f, cb = pb * 0.72f;
        float tu = sc.uv[uo] * w + sc.uv[uo + 2] * u + sc.uv[uo + 4] * v;
        float tv = sc.uv[uo + 1] * w + sc.uv[uo + 3] * u + sc.uv[uo + 5] * v;
        if (tx >= 0) {
            float tc[4];
            sampleTexelLinear(sc.texs[tx], tu, tv, tc);
            if ((fl & 2) && tc[3] < 0.42f) continue;
            cr = pr * tc[0]; cg = pg * tc[1]; cb = pb * tc[2];
        }
        pos[k * 3] = sc.pos[o] * w + sc.pos[o + 3] * u + sc.pos[o + 6] * v;
        pos[k * 3 + 1] = sc.pos[o + 1] * w + sc.pos[o + 4] * u + sc.pos[o + 7] * v;
        pos[k * 3 + 2] = sc.pos[o + 2] * w + sc.pos[o + 5] * u + sc.pos[o + 8] * v;
        float nx = sc.nor[o] * w + sc.nor[o + 3] * u + sc.nor[o + 6] * v;
        float ny = sc.nor[o + 1] * w + sc.nor[o + 4] * u + sc.nor[o + 7] * v;
        float nz = sc.nor[o + 2] * w + sc.nor[o + 5] * u + sc.nor[o + 8] * v;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-8f) nl = 1.0f;
        nor[k * 3] = nx / nl; nor[k * 3 + 1] = ny / nl; nor[k * 3 + 2] = nz / nl;
        col[k * 3] = cr; col[k * 3 + 1] = cg; col[k * 3 + 2] = cb;
        ds[k] = fl & 1;
        k++;
    }

    float effArea = (sc.area / 2.2f) * static_cast<float>(k) / static_cast<float>(M);
    float rFinal = std::sqrt(0.24f * effArea / static_cast<float>(target));
    std::vector<uint8_t> taken(k, 0);
    std::vector<int32_t> out(target);
    std::vector<float> outPos(target * 3u);
    std::vector<int32_t> next(target + 1u);
    uint32_t SLOT = 1024;
    while (SLOT < 2u * target) SLOT *= 2u;
    uint32_t mask = SLOT - 1u;
    std::vector<int32_t> head(SLOT);
    auto slotOf = [&](int32_t a, int32_t b, int32_t c) -> uint32_t {
        uint32_t h = (static_cast<uint32_t>(a) * 73856093u) ^ (static_cast<uint32_t>(b) * 19349663u) ^ (static_cast<uint32_t>(c) * 83492791u);
        return h & mask;
    };

    uint32_t nOut = 0;
    for (int lv = 0; lv < 9 && nOut < target; lv++) {
        float rad = rFinal * std::pow(2.0f, (8 - lv) * 0.5f);
        float inv = 1.0f / rad, r2 = rad * rad;
        std::fill(head.begin(), head.end(), -1);
        auto put = [&](uint32_t idx) {
            uint32_t s = slotOf(static_cast<int32_t>(std::floor(outPos[idx * 3] * inv)),
                                static_cast<int32_t>(std::floor(outPos[idx * 3 + 1] * inv)),
                                static_cast<int32_t>(std::floor(outPos[idx * 3 + 2] * inv)));
            next[idx] = head[s]; head[s] = static_cast<int32_t>(idx);
        };
        for (uint32_t i = 0; i < nOut; i++) put(i);
        for (uint32_t i = 0; i < k && nOut < target; i++) {
            if (taken[i]) continue;
            float x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
            int32_t cx = static_cast<int32_t>(std::floor(x * inv));
            int32_t cy = static_cast<int32_t>(std::floor(y * inv));
            int32_t cz = static_cast<int32_t>(std::floor(z * inv));
            bool ok = true;
            for (int dz = -1; dz <= 1 && ok; dz++)
                for (int dy = -1; dy <= 1 && ok; dy++)
                    for (int dx = -1; dx <= 1 && ok; dx++) {
                        for (int32_t j = head[slotOf(cx + dx, cy + dy, cz + dz)]; j >= 0; j = next[j]) {
                            float ddx = x - outPos[j * 3], ddy = y - outPos[j * 3 + 1], ddz = z - outPos[j * 3 + 2];
                            if (ddx * ddx + ddy * ddy + ddz * ddz < r2) { ok = false; break; }
                        }
                    }
            if (ok) {
                taken[i] = 1;
                outPos[nOut * 3] = x; outPos[nOut * 3 + 1] = y; outPos[nOut * 3 + 2] = z;
                put(nOut);
                out[nOut++] = static_cast<int32_t>(i);
            }
        }
    }

    EvalSurfelSet res;
    res.effArea = effArea;
    res.discR = 0.88f * std::sqrt(effArea / std::max(nOut, 1u));
    res.surfels.resize(nOut);

    const uint32_t GX = 32, GY = 16, GZ = 24, G_CELLS = GX * GY * GZ;
    float gInv[3] = {
        GX / std::max(gMax[0] - gMin[0], 1e-4f),
        GY / std::max(gMax[1] - gMin[1], 1e-4f),
        GZ / std::max(gMax[2] - gMin[2], 1e-4f)
    };
    std::vector<uint32_t> cellCnt(G_CELLS, 0), cellOf(nOut);
    for (uint32_t i = 0; i < nOut; i++) {
        uint32_t q = static_cast<uint32_t>(out[i]);
        EvalSurfel& s = res.surfels[i];
        float x = outPos[i * 3], y = outPos[i * 3 + 1], z = outPos[i * 3 + 2];
        s.p_r[0] = x; s.p_r[1] = y; s.p_r[2] = z; s.p_r[3] = res.discR;
        s.n_ds[0] = nor[q * 3]; s.n_ds[1] = nor[q * 3 + 1]; s.n_ds[2] = nor[q * 3 + 2]; s.n_ds[3] = ds[q] ? 1.0f : 0.0f;
        s.alb_p[0] = col[q * 3]; s.alb_p[1] = col[q * 3 + 1]; s.alb_p[2] = col[q * 3 + 2]; s.alb_p[3] = 0.0f;
        uint32_t cx = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GX - 1), static_cast<int>(std::floor((x - gMin[0]) * gInv[0])))));
        uint32_t cy = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GY - 1), static_cast<int>(std::floor((y - gMin[1]) * gInv[1])))));
        uint32_t cz = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GZ - 1), static_cast<int>(std::floor((z - gMin[2]) * gInv[2])))));
        uint32_t cid = (cz * GY + cy) * GX + cx;
        cellOf[i] = cid;
        cellCnt[cid]++;
    }
    res.cellRanges.resize(G_CELLS * 2u);
    std::vector<uint32_t> cellCursor(G_CELLS);
    uint32_t tot = 0;
    for (uint32_t c = 0; c < G_CELLS; c++) {
        res.cellRanges[c * 2u] = tot;
        res.cellRanges[c * 2u + 1u] = cellCnt[c];
        cellCursor[c] = tot;
        tot += cellCnt[c];
    }
    res.cellIdx.resize(nOut);
    for (uint32_t i = 0; i < nOut; i++) {
        res.cellIdx[cellCursor[cellOf[i]]++] = i;
    }
    return res;
}

// ============================================================ 128x64x96 64-Bit Brick Oriented-Surfel Grid Builder
struct BitSurfelGrid {
    static constexpr uint32_t FX = 128, FY = 64, FZ = 96;
    static constexpr uint32_t CX = 32, CY = 16, CZ = 24;
    static constexpr uint32_t F_CELLS = FX * FY * FZ;
    static constexpr uint32_t C_CELLS = CX * CY * CZ; // 12,288 bricks

    uint32_t occCells = 0;
    uint32_t nSurfels = 0;
    std::vector<uint32_t> fineMaskU32;   // 24,576 u32 (96 KB)
    std::vector<uint64_t> fineMaskU64;   // 12,288 u64 (96 KB)
    std::vector<uint32_t> coarseMask32;  // 384 u32 (1.5 KB)
    std::vector<uint32_t> brickBase;     // 12,288 u32 (48 KB)
    std::vector<uint32_t> occCellRange;  // occCells u32
    std::vector<uint32_t> bitSurfGeom;   // nSurfels * 2 u32 (8 B/surfel)
    std::vector<uint32_t> bitSurfCell;   // nSurfels u32 (4 B/surfel)
};

inline BitSurfelGrid buildBitSurfelGrid(const SponzaScene& sc, const float gMin[3], const float gMax[3]) {
    const uint32_t FX = BitSurfelGrid::FX, FY = BitSurfelGrid::FY, FZ = BitSurfelGrid::FZ;
    const uint32_t CX = BitSurfelGrid::CX, CY = BitSurfelGrid::CY, CZ = BitSurfelGrid::CZ;
    const uint32_t F_CELLS = BitSurfelGrid::F_CELLS, C_CELLS = BitSurfelGrid::C_CELLS;

    float spanX = std::max(gMax[0] - gMin[0], 1e-4f);
    float spanY = std::max(gMax[1] - gMin[1], 1e-4f);
    float spanZ = std::max(gMax[2] - gMin[2], 1e-4f);
    float fInvX = FX / spanX, fInvY = FY / spanY, fInvZ = FZ / spanZ;
    float cellSzX = spanX / FX, cellSzY = spanY / FY, cellSzZ = spanZ / FZ;
    float halfCellX = cellSzX * 0.52f, halfCellY = cellSzY * 0.52f, halfCellZ = cellSzZ * 0.52f;
    float cellPlaneArea = std::sqrt((cellSzX * cellSzY) * (cellSzX * cellSzY) +
                                    (cellSzY * cellSzZ) * (cellSzY * cellSzZ) +
                                    (cellSzZ * cellSzX) * (cellSzZ * cellSzX)) * 0.58f;

    constexpr uint32_t HCAP = 524288, HMASK = HCAP - 1;
    std::vector<int32_t> head(HCAP, -1);

    struct Bucket {
        int32_t key;
        int32_t next;
        float sumW, sumDsW;
        float sumPx, sumPy, sumPz;
        float sumNx, sumNy, sumNz;
        float sumR, sumG, sumB;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        uint8_t fullCov;
    };
    std::vector<Bucket> buckets;
    buckets.reserve(262144);

    auto addSample = [&](uint32_t cid, int face, int slab,
                         float px, float py, float pz,
                         float nx, float ny, float nz,
                         float cr, float cg, float cb,
                         float w, bool isDs, bool isFull) {
        int32_t key = static_cast<int32_t>(cid * 24u + face * 4u + slab);
        uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) & HMASK;
        for (int32_t id = head[h]; id >= 0; id = buckets[id].next) {
            if (buckets[id].key == key) {
                Bucket& b = buckets[id];
                b.sumW += w;
                if (isDs) b.sumDsW += w;
                if (isFull) b.fullCov = 1;
                b.sumPx += px * w; b.sumPy += py * w; b.sumPz += pz * w;
                b.sumNx += nx * w; b.sumNy += ny * w; b.sumNz += nz * w;
                b.sumR += cr * w; b.sumG += cg * w; b.sumB += cb * w;
                b.minX = std::min(b.minX, px); b.minY = std::min(b.minY, py); b.minZ = std::min(b.minZ, pz);
                b.maxX = std::max(b.maxX, px); b.maxY = std::max(b.maxY, py); b.maxZ = std::max(b.maxZ, pz);
                return;
            }
        }
        int32_t id = static_cast<int32_t>(buckets.size());
        Bucket b{};
        b.key = key; b.next = head[h]; head[h] = id;
        b.sumW = w; b.sumDsW = isDs ? w : 0.0f; b.fullCov = isFull ? 1 : 0;
        b.sumPx = px * w; b.sumPy = py * w; b.sumPz = pz * w;
        b.sumNx = nx * w; b.sumNy = ny * w; b.sumNz = nz * w;
        b.sumR = cr * w; b.sumG = cg * w; b.sumB = cb * w;
        b.minX = b.maxX = px; b.minY = b.maxY = py; b.minZ = b.maxZ = pz;
        buckets.push_back(b);
    };

    auto clampBary = [](float u, float v, float& cu, float& cv) {
        if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f) { cu = u; cv = v; return; }
        cu = std::max(0.0f, u);
        cv = std::max(0.0f, v);
        if (cu + cv > 1.0f) {
            float s = (cu + cv - 1.0f) * 0.5f;
            cu = std::max(0.0f, std::min(1.0f, cu - s));
            cv = std::max(0.0f, std::min(1.0f, 1.0f - cu));
        }
    };

    for (uint32_t t = 0; t < sc.nT; t++) {
        size_t po = static_cast<size_t>(t) * 9u, uo = static_cast<size_t>(t) * 6u;
        float ax = sc.pos[po], ay = sc.pos[po + 1], az = sc.pos[po + 2];
        float bx = sc.pos[po + 3], by = sc.pos[po + 4], bz = sc.pos[po + 5];
        float cx = sc.pos[po + 6], cy = sc.pos[po + 7], cz = sc.pos[po + 8];
        float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-8f) continue;
        float triA = nl * 0.5f;
        float unx = nx / nl, uny = ny / nl, unz = nz / nl;
        float axn = std::fabs(unx), ayn = std::fabs(uny), azn = std::fabs(unz);
        int face = (axn >= ayn && axn >= azn) ? (unx >= 0 ? 0 : 1) : (ayn >= azn ? (uny >= 0 ? 2 : 3) : (unz >= 0 ? 4 : 5));
        uint8_t fl = sc.flagsOf[t];
        bool isDs = (fl & 1) != 0;
        bool isCut = (fl & 2) != 0;
        int16_t tx = sc.texOf[t];
        float tr = sc.tintOf[t * 3u], tg = sc.tintOf[t * 3u + 1u], tb = sc.tintOf[t * 3u + 2u];

        float tMinX = std::min(ax, std::min(bx, cx)), tMinY = std::min(ay, std::min(by, cy)), tMinZ = std::min(az, std::min(bz, cz));
        float tMaxX = std::max(ax, std::max(bx, cx)), tMaxY = std::max(ay, std::max(by, cy)), tMaxZ = std::max(az, std::max(bz, cz));
        int ix0 = std::max(0, std::min(static_cast<int>(FX - 1), static_cast<int>(std::floor((tMinX - gMin[0]) * fInvX))));
        int iy0 = std::max(0, std::min(static_cast<int>(FY - 1), static_cast<int>(std::floor((tMinY - gMin[1]) * fInvY))));
        int iz0 = std::max(0, std::min(static_cast<int>(FZ - 1), static_cast<int>(std::floor((tMinZ - gMin[2]) * fInvZ))));
        int ix1 = std::max(0, std::min(static_cast<int>(FX - 1), static_cast<int>(std::floor((tMaxX - gMin[0]) * fInvX))));
        int iy1 = std::max(0, std::min(static_cast<int>(FY - 1), static_cast<int>(std::floor((tMaxY - gMin[1]) * fInvY))));
        int iz1 = std::max(0, std::min(static_cast<int>(FZ - 1), static_cast<int>(std::floor((tMaxZ - gMin[2]) * fInvZ))));

        auto emitAt = [&](uint32_t cid, int ix, int iy, int iz, float px, float py, float pz, float u, float v, float wArea, bool isFull) {
            float w = 1.0f - u - v;
            float cr = 0.72f * tr, cg = 0.72f * tg, cb = 0.72f * tb;
            if (tx >= 0) {
                float tu = sc.uv[uo] * w + sc.uv[uo + 2] * u + sc.uv[uo + 4] * v;
                float tv = sc.uv[uo + 1] * w + sc.uv[uo + 3] * u + sc.uv[uo + 5] * v;
                float tc[4];
                sampleTexelLinear(sc.texs[tx], tu, tv, tc);
                if (isCut && tc[3] < 0.42f) return;
                cr = tc[0] * tr; cg = tc[1] * tg; cb = tc[2] * tb;
            }
            int axis = face >> 1;
            float frac = (axis == 0) ? ((px - gMin[0]) * fInvX - ix) : ((axis == 1) ? ((py - gMin[1]) * fInvY - iy) : ((pz - gMin[2]) * fInvZ - iz));
            int slab = std::max(0, std::min(3, static_cast<int>(std::floor(frac * 4.0f))));
            addSample(cid, face, slab, px, py, pz, unx, uny, unz, cr, cg, cb, wArea, isDs, isFull);
            if (isDs) {
                addSample(cid, face ^ 1, slab, px, py, pz, -unx, -uny, -unz, cr, cg, cb, wArea, true, isFull);
            }
        };

        if (ix0 == ix1 && iy0 == iy1 && iz0 == iz1) {
            uint32_t cid = static_cast<uint32_t>((iz0 * static_cast<int>(FY) + iy0) * static_cast<int>(FX) + ix0);
            emitAt(cid, ix0, iy0, iz0, (ax + bx + cx) / 3.0f, (ay + by + cy) / 3.0f, (az + bz + cz) / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f, triA, false);
            continue;
        }

        float dPlane = unx * ax + uny * ay + unz * az;
        float planeTol = halfCellX * axn + halfCellY * ayn + halfCellZ * azn;
        float d00 = e1x * e1x + e1y * e1y + e1z * e1z;
        float d01 = e1x * e2x + e1y * e2y + e1z * e2z;
        float d11 = e2x * e2x + e2y * e2y + e2z * e2z;
        float denom = d00 * d11 - d01 * d01;
        if (std::fabs(denom) < 1e-12f) continue;
        float invDen = 1.0f / denom;

        for (int iz = iz0; iz <= iz1; iz++) {
            float czP = gMin[2] + (iz + 0.5f) * cellSzZ;
            for (int iy = iy0; iy <= iy1; iy++) {
                float cyP = gMin[1] + (iy + 0.5f) * cellSzY;
                uint32_t rowBase = static_cast<uint32_t>((iz * static_cast<int>(FY) + iy) * static_cast<int>(FX));
                float yzDot = uny * cyP + unz * czP - dPlane;
                for (int ix = ix0; ix <= ix1; ix++) {
                    float cxP = gMin[0] + (ix + 0.5f) * cellSzX;
                    float sd = unx * cxP + yzDot;
                    if (sd > planeTol || sd < -planeTol) continue;
                    float qx = cxP - unx * sd, qy = cyP - uny * sd, qz = czP - unz * sd;
                    float v2x = qx - ax, v2y = qy - ay, v2z = qz - az;
                    float d20 = v2x * e1x + v2y * e1y + v2z * e1z;
                    float d21 = v2x * e2x + v2y * e2y + v2z * e2z;
                    float uRaw = (d11 * d20 - d01 * d21) * invDen;
                    float vRaw = (d00 * d21 - d01 * d20) * invDen;
                    float u = uRaw, v = vRaw;
                    bool interior = true;
                    float px = qx, py = qy, pz = qz;
                    if (u < 0.0f || v < 0.0f || u + v > 1.0f) {
                        interior = false;
                        clampBary(uRaw, vRaw, u, v);
                        float w = 1.0f - u - v;
                        px = ax * w + bx * u + cx * v;
                        py = ay * w + by * u + cy * v;
                        pz = az * w + bz * u + cz * v;
                        if (std::fabs(px - cxP) > halfCellX || std::fabs(py - cyP) > halfCellY || std::fabs(pz - czP) > halfCellZ) continue;
                    }
                    bool isBigCover = interior && triA > cellPlaneArea * 0.75f;
                    emitAt(rowBase + ix, ix, iy, iz, px, py, pz, u, v, std::min(triA, cellPlaneArea), isBigCover);
                }
            }
        }
    }

    std::vector<uint8_t> cellCnt(F_CELLS, 0);
    for (const auto& b : buckets) {
        uint32_t cid = static_cast<uint32_t>(b.key / 24);
        if (cellCnt[cid] < 15) cellCnt[cid]++;
    }

    BitSurfelGrid g;
    g.fineMaskU32.assign(C_CELLS * 2u, 0u);
    g.fineMaskU64.assign(C_CELLS, 0ull);
    g.coarseMask32.assign(384u, 0u);
    g.brickBase.assign(C_CELLS, 0u);
    std::vector<uint32_t> fineToSurfelStart(F_CELLS, 0u);

    uint32_t occCells = 0;
    for (uint32_t cid = 0; cid < F_CELLS; cid++) if (cellCnt[cid] > 0) occCells++;
    g.occCells = occCells;
    g.occCellRange.resize(std::max(1u, occCells), 0u);

    uint32_t occCur = 0, totalOut = 0;
    for (uint32_t cz = 0; cz < CZ; cz++) {
        for (uint32_t cy = 0; cy < CY; cy++) {
            for (uint32_t cx = 0; cx < CX; cx++) {
                uint32_t bId = (cz * CY + cy) * CX + cx;
                g.brickBase[bId] = occCur;
                uint64_t mask64 = 0ull;
                for (uint32_t bit = 0; bit < 64u; bit++) {
                    uint32_t lx = bit & 3u, ly = (bit >> 2u) & 3u, lz = (bit >> 4u) & 3u;
                    uint32_t fx = (cx << 2u) | lx, fy = (cy << 2u) | ly, fz = (cz << 2u) | lz;
                    uint32_t fCid = (fz * FY + fy) * FX + fx;
                    uint8_t cnt = cellCnt[fCid];
                    if (cnt > 0) {
                        mask64 |= (1ull << bit);
                        g.occCellRange[occCur++] = (totalOut << 4u) | cnt;
                        fineToSurfelStart[fCid] = totalOut;
                        totalOut += cnt;
                    }
                }
                g.fineMaskU64[bId] = mask64;
                g.fineMaskU32[bId * 2u] = static_cast<uint32_t>(mask64);
                g.fineMaskU32[bId * 2u + 1u] = static_cast<uint32_t>(mask64 >> 32u);
                if (mask64 != 0ull) {
                    g.coarseMask32[bId >> 5u] |= (1u << (bId & 31u));
                }
            }
        }
    }

    g.nSurfels = totalOut;
    g.bitSurfGeom.resize(std::max(1u, totalOut) * 2u, 0u);
    g.bitSurfCell.resize(std::max(1u, totalOut), 0u);
    std::vector<uint8_t> cellWritten(F_CELLS, 0);

    for (const auto& b : buckets) {
        uint32_t fCid = static_cast<uint32_t>(b.key / 24);
        if (cellWritten[fCid] >= cellCnt[fCid]) continue;
        uint32_t slot = fineToSurfelStart[fCid] + cellWritten[fCid]++;
        uint32_t fz = fCid / (FX * FY);
        uint32_t rem = fCid - fz * FX * FY;
        uint32_t fy = rem / FX;
        uint32_t fx = rem - fy * FX;

        float invW = 1.0f / std::max(b.sumW, 1e-12f);
        float px = b.sumPx * invW, py = b.sumPy * invW, pz = b.sumPz * invW;
        float fracX = (px - gMin[0]) * fInvX - fx;
        float fracY = (py - gMin[1]) * fInvY - fy;
        float fracZ = (pz - gMin[2]) * fInvZ - fz;
        uint32_t lx4 = static_cast<uint32_t>(std::max(0, std::min(15, static_cast<int>(std::floor(fracX * 16.0f)))));
        uint32_t ly4 = static_cast<uint32_t>(std::max(0, std::min(15, static_cast<int>(std::floor(fracY * 16.0f)))));
        uint32_t lz4 = static_cast<uint32_t>(std::max(0, std::min(15, static_cast<int>(std::floor(fracZ * 16.0f)))));

        float nx = b.sumNx, ny = b.sumNy, nz = b.sumNz;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-8f) nl = 1.0f;
        nx /= nl; ny /= nl; nz /= nl;
        float ar = std::max(0.0f, std::min(1.0f, b.sumR * invW));
        float ag = std::max(0.0f, std::min(1.0f, b.sumG * invW));
        float ab = std::max(0.0f, std::min(1.0f, b.sumB * invW));
        bool isDs = b.sumDsW > b.sumW * 0.5f;
        float dx = b.maxX - b.minX, dy = b.maxY - b.minY, dz = b.maxZ - b.minZ;
        float halfDiag = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
        float areaR = std::sqrt(b.sumW / 3.14159265f);
        float cellCoverR = b.fullCov ? 0.162f : 0.0f;
        float rad = std::max(0.06f, std::min(0.20f, std::max(cellCoverR, std::max(halfDiag * 1.10f + 0.025f, areaR * 1.05f))));

        uint32_t w0 = 0, w1 = 0;
        packBitSurfel(lx4, ly4, lz4, nx, ny, nz, isDs, rad, ar, ag, ab, w0, w1);
        g.bitSurfGeom[slot * 2u] = w0;
        g.bitSurfGeom[slot * 2u + 1u] = w1;
        uint32_t bit = ((fz & 3u) << 4u) | ((fy & 3u) << 2u) | (fx & 3u);
        g.bitSurfCell[slot] = fx | (fy << 7u) | (fz << 13u) | (bit << 20u);
    }
    return g;
}

// ============================================================ Anisotropic Wave-Packet Scatter + Feature-Edge Clips (~320k packets)
inline std::vector<Packet> scatterSponzaPackets(const SponzaScene& sc, uint32_t target = 320000) {
    const float stFloorInt = 0.028f, stCeilInt = 0.24f;
    const float stFloorExt = 0.16f, stCeilExt = 0.40f;
    const float maxAsp = 2.5f, rRatio = 0.74f;
    SeededRng rng(1337);

    std::vector<double> cdf(sc.nT);
    std::vector<float> triSt1(sc.nT), triSt2(sc.nT), triT1(sc.nT * 3u);
    double totW = 0.0;

    for (uint32_t t = 0; t < sc.nT; t++) {
        size_t o = static_cast<size_t>(t) * 9u;
        float e1x = sc.pos[o + 3] - sc.pos[o], e1y = sc.pos[o + 4] - sc.pos[o + 1], e1z = sc.pos[o + 5] - sc.pos[o + 2];
        float e2x = sc.pos[o + 6] - sc.pos[o], e2y = sc.pos[o + 7] - sc.pos[o + 1], e2z = sc.pos[o + 8] - sc.pos[o + 2];
        float e3x = sc.pos[o + 6] - sc.pos[o + 3], e3y = sc.pos[o + 7] - sc.pos[o + 4], e3z = sc.pos[o + 8] - sc.pos[o + 5];
        float l1 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
        float l2 = std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
        float l3 = std::sqrt(e3x * e3x + e3y * e3y + e3z * e3z);
        float ex = e1x, ey = e1y, ez = e1z, maxL = l1;
        size_t ia = 0, ib = 3;
        if (l2 > maxL) { ex = e2x; ey = e2y; ez = e2z; maxL = l2; ia = 0; ib = 6; }
        if (l3 > maxL) { ex = e3x; ey = e3y; ez = e3z; maxL = l3; ia = 3; ib = 6; }
        float invL = 1.0f / std::max(maxL, 1e-6f);
        triT1[t * 3u] = ex * invL; triT1[t * 3u + 1u] = ey * invL; triT1[t * 3u + 2u] = ez * invL;

        bool intr = sc.triInt[t] == 1;
        float stCeil = intr ? stCeilInt : stCeilExt;
        float st2 = intr ? std::max(stFloorInt, std::min(stCeilInt, 0.90f * sc.triAlt[t]))
                         : std::max(stFloorExt, std::min(stCeilExt, sc.triAlt[t]));
        float st1 = std::min(stCeil, std::min(st2 * maxAsp, std::max(st2, 0.45f * maxL)));
        float dotN = sc.nor[o + ia] * sc.nor[o + ib] + sc.nor[o + ia + 1] * sc.nor[o + ib + 1] + sc.nor[o + ia + 2] * sc.nor[o + ib + 2];
        if (dotN < 0.998f) {
            float theta = std::acos(std::max(-1.0f, std::min(1.0f, dotN)));
            float R = maxL / std::max(theta, 1e-4f);
            float stCurv = std::sqrt(0.014f * R);
            st1 = std::max(st2, std::min(st1, stCurv));
        }
        triSt1[t] = st1; triSt2[t] = st2;
        totW += static_cast<double>(sc.triArea[t]) / static_cast<double>((rRatio * st1) * (rRatio * st2));
        cdf[t] = totW;
    }

    uint32_t M = static_cast<uint32_t>(target * 3.5f);
    std::vector<Packet> cands;
    cands.reserve(M);

    for (uint32_t i = 0; i < M; i++) {
        double r = rng.next() * totW;
        uint32_t lo = 0, hi = sc.nT - 1;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (cdf[mid] < r) lo = mid + 1; else hi = mid;
        }
        float u = rng.next(), v = rng.next();
        if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
        float w = 1.0f - u - v;
        size_t o = static_cast<size_t>(lo) * 9u, uo = static_cast<size_t>(lo) * 6u;
        int16_t tx = sc.texOf[lo];
        uint8_t fl = sc.flagsOf[lo];
        float tu = sc.uv[uo] * w + sc.uv[uo + 2] * u + sc.uv[uo + 4] * v;
        float tv = sc.uv[uo + 1] * w + sc.uv[uo + 3] * u + sc.uv[uo + 5] * v;
        if (tx >= 0 && (fl & 2)) {
            float tc[4];
            sampleTexelLinear(sc.texs[tx], tu, tv, tc);
            if (tc[3] < 0.42f) continue;
        }

        float x = sc.pos[o] * w + sc.pos[o + 3] * u + sc.pos[o + 6] * v;
        float y = sc.pos[o + 1] * w + sc.pos[o + 4] * u + sc.pos[o + 7] * v;
        float z = sc.pos[o + 2] * w + sc.pos[o + 5] * u + sc.pos[o + 8] * v;
        float nx = sc.nor[o] * w + sc.nor[o + 3] * u + sc.nor[o + 6] * v;
        float ny = sc.nor[o + 1] * w + sc.nor[o + 4] * u + sc.nor[o + 7] * v;
        float nz = sc.nor[o + 2] * w + sc.nor[o + 5] * u + sc.nor[o + 8] * v;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-8f) nl = 1.0f;
        nx /= nl; ny /= nl; nz /= nl;

        float tx1 = triT1[lo * 3u], ty1 = triT1[lo * 3u + 1u], tz1 = triT1[lo * 3u + 2u];
        float dtn = tx1 * nx + ty1 * ny + tz1 * nz;
        tx1 -= dtn * nx; ty1 -= dtn * ny; tz1 -= dtn * nz;
        float tl = std::sqrt(tx1 * tx1 + ty1 * ty1 + tz1 * tz1);
        if (tl < 1e-4f) {
            float ux = std::fabs(ny) > 0.9f ? 1.0f : 0.0f;
            float uy = std::fabs(ny) > 0.9f ? 0.0f : 1.0f;
            tx1 = -nz * uy; ty1 = nz * ux; tz1 = nx * uy - ny * ux;
            tl = std::sqrt(tx1 * tx1 + ty1 * ty1 + tz1 * tz1);
            if (tl < 1e-8f) tl = 1.0f;
        }
        tx1 /= tl; ty1 /= tl; tz1 /= tl;

        Packet pk{};
        pk.p_st1[0] = x; pk.p_st1[1] = y; pk.p_st1[2] = z; pk.p_st1[3] = triSt1[lo];
        pk.n_st2[0] = nx; pk.n_st2[1] = ny; pk.n_st2[2] = nz; pk.n_st2[3] = triSt2[lo];
        pk.t1_ds[0] = tx1; pk.t1_ds[1] = ty1; pk.t1_ds[2] = tz1; pk.t1_ds[3] = (fl & 1) ? 1.0f : 0.0f;
        pk.col_tex[0] = sc.tintOf[lo * 3u];
        pk.col_tex[1] = sc.tintOf[lo * 3u + 1u];
        pk.col_tex[2] = sc.tintOf[lo * 3u + 2u];
        pk.col_tex[3] = static_cast<float>(tx);

        // Compute linear UV gradients on triangle plane
        float e1x = sc.pos[o + 3] - sc.pos[o], e1y = sc.pos[o + 4] - sc.pos[o + 1], e1z = sc.pos[o + 5] - sc.pos[o + 2];
        float e2x = sc.pos[o + 6] - sc.pos[o], e2y = sc.pos[o + 7] - sc.pos[o + 1], e2z = sc.pos[o + 8] - sc.pos[o + 2];
        float nnx = e1y * e2z - e1z * e2y, nny = e1z * e2x - e1x * e2z, nnz = e1x * e2y - e1y * e2x;
        float n2 = nnx * nnx + nny * nny + nnz * nnz;
        if (tx >= 0 && n2 > 1e-18f) {
            float Ax = e2y * nnz - e2z * nny, Ay = e2z * nnx - e2x * nnz, Az = e2x * nny - e2y * nnx;
            float Bx = nny * e1z - nnz * e1y, By = nnz * e1x - nnx * e1z, Bz = nnx * e1y - nny * e1x;
            float du1 = sc.uv[uo + 2] - sc.uv[uo], du2 = sc.uv[uo + 4] - sc.uv[uo];
            float dv1 = sc.uv[uo + 3] - sc.uv[uo + 1], dv2 = sc.uv[uo + 5] - sc.uv[uo + 1];
            pk.uvU[0] = (du1 * Ax + du2 * Bx) / n2;
            pk.uvU[1] = (du1 * Ay + du2 * By) / n2;
            pk.uvU[2] = (du1 * Az + du2 * Bz) / n2;
            pk.uvU[3] = tu;
            pk.uvV[0] = (dv1 * Ax + dv2 * Bx) / n2;
            pk.uvV[1] = (dv1 * Ay + dv2 * By) / n2;
            pk.uvV[2] = (dv1 * Az + dv2 * Bz) / n2;
            pk.uvV[3] = tv;
            float uA = sc.uv[uo], uB = sc.uv[uo + 2], uC = sc.uv[uo + 4];
            float vA = sc.uv[uo + 1], vB = sc.uv[uo + 3], vC = sc.uv[uo + 5];
            pk.uvLim[0] = std::min(uA, std::min(uB, uC));
            pk.uvLim[1] = std::min(vA, std::min(vB, vC));
            pk.uvLim[2] = std::max(uA, std::max(uB, uC));
            pk.uvLim[3] = std::max(vA, std::max(vB, vC));
        }
        cands.push_back(pk);
    }

    // 3-octave normal-aware anisotropic Poisson thinning
    uint32_t k = static_cast<uint32_t>(cands.size());
    std::vector<uint8_t> taken(k, 0);
    std::vector<Packet> out;
    out.reserve(target);
    std::vector<int32_t> next(target + 1u);

    constexpr uint32_t SLOT = 262144, MASK = SLOT - 1;
    std::vector<int32_t> heads[3];
    for (int b = 0; b < 3; b++) heads[b].resize(SLOT);
    const float bCells[3] = { 0.075f, 0.20f, 0.62f };
    auto bOf = [](float r1) -> int { return r1 <= 0.075f ? 0 : (r1 <= 0.20f ? 1 : 2); };
    auto slotOf = [&](int32_t a, int32_t b, int32_t c) -> uint32_t {
        return ((static_cast<uint32_t>(a) * 73856093u) ^ (static_cast<uint32_t>(b) * 19349663u) ^ (static_cast<uint32_t>(c) * 83492791u)) & MASK;
    };

    const float scales[3] = { 3.2f, 1.8f, 1.0f };
    for (int lv = 0; lv < 3 && out.size() < target; lv++) {
        float scLv = scales[lv];
        float invs[3] = { 1.0f / (bCells[0] * scLv), 1.0f / (bCells[1] * scLv), 1.0f / (bCells[2] * scLv) };
        for (int b = 0; b < 3; b++) std::fill(heads[b].begin(), heads[b].end(), -1);
        auto put = [&](uint32_t idx) {
            const Packet& pk = out[idx];
            int b = bOf(rRatio * pk.p_st1[3]);
            float inv = invs[b];
            uint32_t s = slotOf(static_cast<int32_t>(std::floor(pk.p_st1[0] * inv)),
                                static_cast<int32_t>(std::floor(pk.p_st1[1] * inv)),
                                static_cast<int32_t>(std::floor(pk.p_st1[2] * inv)));
            next[idx] = heads[b][s]; heads[b][s] = static_cast<int32_t>(idx);
        };
        for (uint32_t i = 0; i < static_cast<uint32_t>(out.size()); i++) put(i);

        for (uint32_t i = 0; i < k && out.size() < target; i++) {
            if (taken[i]) continue;
            const Packet& c = cands[i];
            float x = c.p_st1[0], y = c.p_st1[1], z = c.p_st1[2];
            float nx = c.n_st2[0], ny = c.n_st2[1], nz = c.n_st2[2];
            float t1x = c.t1_ds[0], t1y = c.t1_ds[1], t1z = c.t1_ds[2];
            float ri1 = rRatio * c.p_st1[3] * scLv, ri2 = rRatio * c.n_st2[3] * scLv;
            float invRi1_2 = 1.0f / (ri1 * ri1), invRi2_2 = 1.0f / (ri2 * ri2);
            bool ok = true;
            for (int b = 0; b < 3 && ok; b++) {
                float inv = invs[b];
                int32_t cx = static_cast<int32_t>(std::floor(x * inv));
                int32_t cy = static_cast<int32_t>(std::floor(y * inv));
                int32_t cz = static_cast<int32_t>(std::floor(z * inv));
                for (int dz = -1; dz <= 1 && ok; dz++)
                    for (int dy = -1; dy <= 1 && ok; dy++)
                        for (int dx = -1; dx <= 1 && ok; dx++) {
                            for (int32_t j = heads[b][slotOf(cx + dx, cy + dy, cz + dz)]; j >= 0; j = next[j]) {
                                const Packet& p = out[j];
                                if (nx * p.n_st2[0] + ny * p.n_st2[1] + nz * p.n_st2[2] < 0.72f) continue;
                                float ddx = x - p.p_st1[0], ddy = y - p.p_st1[1], ddz = z - p.p_st1[2];
                                float dn = ddx * nx + ddy * ny + ddz * nz;
                                if (std::fabs(dn) > 0.35f * ri2) continue;
                                float du = ddx * t1x + ddy * t1y + ddz * t1z;
                                float dv2 = std::max(ddx * ddx + ddy * ddy + ddz * ddz - dn * dn - du * du, 0.0f);
                                if (du * du * invRi1_2 + dv2 * invRi2_2 < 1.0f) { ok = false; break; }
                            }
                        }
            }
            if (ok) {
                taken[i] = 1;
                uint32_t idx = static_cast<uint32_t>(out.size());
                out.push_back(c);
                put(idx);
            }
        }
    }

    // Apply exact feature-edge clip planes (boundary & convex crease edges) to eliminate silhouette overhang!
    struct EdgeRec {
        float ax, ay, az, invEl2;
        float ex, ey, ez, len;
        float fnx, fny, fnz;
        bool boundary;
        float ox, oy, oz;
        float px, py, pz, pd;
    };

    // Extract welded vertices & feature edges
    constexpr uint32_t VCAP = 524288, VMASK = VCAP - 1;
    std::vector<int32_t> vHead(VCAP, -1);
    struct WeldV { float x, y, z; int32_t ix, iy, iz, next; };
    std::vector<WeldV> wv;
    wv.reserve(sc.nT);
    auto getVid = [&](float x, float y, float z) -> int32_t {
        int32_t ix = static_cast<int32_t>(std::lround(x * 2000.0f));
        int32_t iy = static_cast<int32_t>(std::lround(y * 2000.0f));
        int32_t iz = static_cast<int32_t>(std::lround(z * 2000.0f));
        uint32_t h = ((static_cast<uint32_t>(ix) * 73856093u) ^ (static_cast<uint32_t>(iy) * 19349663u) ^ (static_cast<uint32_t>(iz) * 83492791u)) & VMASK;
        for (int32_t id = vHead[h]; id >= 0; id = wv[id].next) {
            if (wv[id].ix == ix && wv[id].iy == iy && wv[id].iz == iz) return id;
        }
        int32_t id = static_cast<int32_t>(wv.size());
        wv.push_back({ x, y, z, ix, iy, iz, vHead[h] });
        vHead[h] = id;
        return id;
    };

    struct HalfEdge { int32_t a, b, lo, hi, nextInUe; float fnx, fny, fnz, ox, oy, oz; };
    struct UndirEdge { int32_t head, tail, count, nextHash; };
    std::vector<HalfEdge> hes; hes.reserve(sc.nT * 3u);
    std::vector<UndirEdge> ues; ues.reserve(sc.nT * 2u);
    constexpr uint32_t ECAP = 1048576, EMASK = ECAP - 1;
    std::vector<int32_t> eHead(ECAP, -1);

    for (uint32_t t = 0; t < sc.nT; t++) {
        size_t o = static_cast<size_t>(t) * 9u;
        int32_t vs[3] = {
            getVid(sc.pos[o], sc.pos[o + 1], sc.pos[o + 2]),
            getVid(sc.pos[o + 3], sc.pos[o + 4], sc.pos[o + 5]),
            getVid(sc.pos[o + 6], sc.pos[o + 7], sc.pos[o + 8])
        };
        float e1x = wv[vs[1]].x - wv[vs[0]].x, e1y = wv[vs[1]].y - wv[vs[0]].y, e1z = wv[vs[1]].z - wv[vs[0]].z;
        float e2x = wv[vs[2]].x - wv[vs[0]].x, e2y = wv[vs[2]].y - wv[vs[0]].y, e2z = wv[vs[2]].z - wv[vs[0]].z;
        float fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
        float fl = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
        if (fl < 1e-12f) continue;
        fnx /= fl; fny /= fl; fnz /= fl;

        for (int e = 0; e < 3; e++) {
            int32_t A = vs[e], B = vs[(e + 1) % 3], C = vs[(e + 2) % 3];
            float ex = wv[B].x - wv[A].x, ey = wv[B].y - wv[A].y, ez = wv[B].z - wv[A].z;
            float ox = ey * fnz - ez * fny, oy = ez * fnx - ex * fnz, oz = ex * fny - ey * fnx;
            float ol = std::sqrt(ox * ox + oy * oy + oz * oz);
            if (ol < 1e-12f) continue;
            ox /= ol; oy /= ol; oz /= ol;
            if ((wv[C].x - wv[A].x) * ox + (wv[C].y - wv[A].y) * oy + (wv[C].z - wv[A].z) * oz > 0.0f) {
                ox = -ox; oy = -oy; oz = -oz;
            }
            int32_t lo = std::min(A, B), hi = std::max(A, B);
            int32_t hid = static_cast<int32_t>(hes.size());
            hes.push_back({ A, B, lo, hi, -1, fnx, fny, fnz, ox, oy, oz });
            uint32_t h = ((static_cast<uint32_t>(lo) * 73856093u) ^ (static_cast<uint32_t>(hi) * 19349663u)) & EMASK;
            int32_t ue = -1;
            for (int32_t q = eHead[h]; q >= 0; q = ues[q].nextHash) {
                if (hes[ues[q].head].lo == lo && hes[ues[q].head].hi == hi) { ue = q; break; }
            }
            if (ue < 0) {
                ue = static_cast<int32_t>(ues.size());
                ues.push_back({ hid, hid, 1, eHead[h] });
                eHead[h] = ue;
            } else {
                hes[ues[ue].tail].nextInUe = hid;
                ues[ue].tail = hid;
                ues[ue].count++;
            }
        }
    }

    std::vector<EdgeRec> edges;
    edges.reserve(100000);
    auto pushEdge = [&](int32_t hid, float px, float py, float pz, bool boundary) {
        const HalfEdge& he = hes[hid];
        float ax = wv[he.a].x, ay = wv[he.a].y, az = wv[he.a].z;
        float ex = wv[he.b].x - ax, ey = wv[he.b].y - ay, ez = wv[he.b].z - az;
        float el2 = ex * ex + ey * ey + ez * ez;
        edges.push_back({ ax, ay, az, el2 > 1e-18f ? 1.0f / el2 : 0.0f, ex, ey, ez, std::sqrt(el2),
                          he.fnx, he.fny, he.fnz, boundary, he.ox, he.oy, he.oz,
                          px, py, pz, px * ax + py * ay + pz * az });
    };

    int32_t tmp[64];
    for (const auto& ue : ues) {
        if (ue.count == 1) {
            const HalfEdge& h = hes[ue.head];
            pushEdge(ue.head, h.ox, h.oy, h.oz, true);
        } else {
            int m = 0;
            for (int32_t id = ue.head; id >= 0 && m < 64; id = hes[id].nextInUe) tmp[m++] = id;
            for (int a = 0; a < m; a++) {
                const HalfEdge& ha = hes[tmp[a]];
                for (int b = 0; b < m; b++) {
                    if (a == b) continue;
                    const HalfEdge& hb = hes[tmp[b]];
                    float dotN = ha.fnx * hb.fnx + ha.fny * hb.fny + ha.fnz * hb.fnz;
                    if (dotN >= 0.77f) continue;
                    if (dotN < -0.95f) { pushEdge(tmp[a], ha.ox, ha.oy, ha.oz, true); break; }
                    if (ha.ox * hb.fnx + ha.oy * hb.fny + ha.oz * hb.fnz > 0.05f &&
                        hb.ox * ha.fnx + hb.oy * ha.fny + hb.oz * ha.fnz > 0.05f) {
                        pushEdge(tmp[a], hb.fnx, hb.fny, hb.fnz, false);
                    }
                }
            }
        }
    }

    // Build spatial hash grid for edges & assign up to 2 clip planes per packet
    auto buildEdgeGrid = [&](float cell) {
        float inv = 1.0f / cell;
        std::vector<int32_t> gHead(SLOT, -1);
        std::vector<int32_t> gVal, gNxt;
        gVal.reserve(edges.size() * 4u);
        gNxt.reserve(edges.size() * 4u);
        for (int32_t ei = 0; ei < static_cast<int32_t>(edges.size()); ei++) {
            const EdgeRec& e = edges[ei];
            int steps = std::max(1, static_cast<int>(std::ceil(e.len / (0.5f * cell))));
            int32_t pxC = 0x7fffffff, pyC = 0x7fffffff, pzC = 0x7fffffff;
            for (int s = 0; s <= steps; s++) {
                float t = static_cast<float>(s) / steps;
                int32_t cx = static_cast<int32_t>(std::floor((e.ax + e.ex * t) * inv));
                int32_t cy = static_cast<int32_t>(std::floor((e.ay + e.ey * t) * inv));
                int32_t cz = static_cast<int32_t>(std::floor((e.az + e.ez * t) * inv));
                if (cx == pxC && cy == pyC && cz == pzC) continue;
                pxC = cx; pyC = cy; pzC = cz;
                uint32_t sl = slotOf(cx, cy, cz);
                int32_t at = static_cast<int32_t>(gVal.size());
                gVal.push_back(ei);
                gNxt.push_back(gHead[sl]);
                gHead[sl] = at;
            }
        }
        return std::make_tuple(cell, inv, std::move(gHead), std::move(gVal), std::move(gNxt));
    };

    auto gFine = buildEdgeGrid(0.14f);
    auto gCoarse = buildEdgeGrid(0.55f);
    std::vector<int32_t> seen(edges.size(), -1);
    int32_t candEi[128];
    float candD2[128];

    for (uint32_t i = 0; i < static_cast<uint32_t>(out.size()); i++) {
        Packet& pk = out[i];
        float px = pk.p_st1[0], py = pk.p_st1[1], pz = pk.p_st1[2];
        float nx = pk.n_st2[0], ny = pk.n_st2[1], nz = pk.n_st2[2];
        float st = pk.p_st1[3];
        float reach = 1.6f * st, reach2 = reach * reach, planeLim = 0.6f * st;
        const auto& G = (reach <= 0.24f) ? gFine : gCoarse;
        float gCell = std::get<0>(G), inv = std::get<1>(G);
        const auto& gHead = std::get<2>(G);
        const auto& gVal = std::get<3>(G);
        const auto& gNxt = std::get<4>(G);
        float rBox = reach + 0.25f * gCell;
        int32_t x0 = static_cast<int32_t>(std::floor((px - rBox) * inv)), x1 = static_cast<int32_t>(std::floor((px + rBox) * inv));
        int32_t y0 = static_cast<int32_t>(std::floor((py - rBox) * inv)), y1 = static_cast<int32_t>(std::floor((py + rBox) * inv));
        int32_t z0 = static_cast<int32_t>(std::floor((pz - rBox) * inv)), z1 = static_cast<int32_t>(std::floor((pz + rBox) * inv));

        int nCand = 0;
        for (int32_t cz = z0; cz <= z1; cz++) {
            for (int32_t cy = y0; cy <= y1; cy++) {
                for (int32_t cx = x0; cx <= x1; cx++) {
                    for (int32_t q = gHead[slotOf(cx, cy, cz)]; q >= 0; q = gNxt[q]) {
                        int32_t ei = gVal[q];
                        if (seen[ei] == static_cast<int32_t>(i)) continue;
                        seen[ei] = static_cast<int32_t>(i);
                        const EdgeRec& e = edges[ei];
                        if (nx * e.fnx + ny * e.fny + nz * e.fnz < 0.77f) continue;
                        float dax = px - e.ax, day = py - e.ay, daz = pz - e.az;
                        if (std::fabs(dax * e.fnx + day * e.fny + daz * e.fnz) > planeLim) continue;
                        float t = e.invEl2 > 0.0f ? (dax * e.ex + day * e.ey + daz * e.ez) * e.invEl2 : 0.0f;
                        t = std::max(0.0f, std::min(1.0f, t));
                        float dx = dax - t * e.ex, dy = day - t * e.ey, dz = daz - t * e.ez;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 > reach2) continue;
                        float sd = px * e.px + py * e.py + pz * e.pz - e.pd;
                        if (sd > 1e-4f) continue;
                        if (dx * e.ox + dy * e.oy + dz * e.oz > 1e-4f) continue;
                        if (nCand < 128) { candEi[nCand] = ei; candD2[nCand] = d2; nCand++; }
                    }
                }
            }
        }
        if (nCand == 0) continue;
        for (int a = 1; a < nCand; a++) {
            float kd = candD2[a]; int32_t ke = candEi[a]; int b = a - 1;
            while (b >= 0 && candD2[b] > kd) { candD2[b + 1] = candD2[b]; candEi[b + 1] = candEi[b]; b--; }
            candD2[b + 1] = kd; candEi[b + 1] = ke;
        }
        int used = 0;
        float fpx = 0, fpy = 0, fpz = 0, fpd = 0;
        for (int a = 0; a < nCand; a++) {
            const EdgeRec& e = edges[candEi[a]];
            if (used == 1 && fpx * e.px + fpy * e.py + fpz * e.pz > 0.95f && std::fabs(fpd - e.pd) < 0.05f * st) continue;
            float scP = e.boundary ? 2.0f : 1.0f;
            // Store pre-shifted clip plane relative to packet center: dot(scP*e.p, qLoc) + scP*(dot(e.p, p) - e.pd)
            float localW = scP * (px * e.px + py * e.py + pz * e.pz - e.pd);
            float* dst = (used == 0) ? pk.clipA : pk.clipB;
            dst[0] = scP * e.px; dst[1] = scP * e.py; dst[2] = scP * e.pz; dst[3] = localW;
            fpx = e.px; fpy = e.py; fpz = e.pz; fpd = e.pd;
            if (++used == 2) break;
        }
    }
    return out;
}

// ============================================================ Exported Browser Default Wave-Packet Loader (WPDP v1)
// Exact byte-for-byte parity with resonant/sponza.html packedPkts (112 B) + packedUv (64 B).
struct WavePktFileHeader {
    char magic[4];       // "WPDP"
    uint32_t version;    // 1
    uint32_t nPkts;      // 347305
    uint32_t pktFloats;  // 28 (112 B)
    uint32_t uvFloats;   // 16 (64 B)
    uint32_t flags;      // bit0=adaptive, bit1=clipSeed, bit2=depthBuckets, bit3=dsFix
    float K;
    float stBase;
    float hMean;
    float discMul;
    float footMul;
    float nearP;
    float farP;
    float thr;
    float graze;
    float agree;
    float steep;
    float gateCos;
    float shOrigin[3];
    float shHalfExtent;
    float shDepthSpan;
    uint32_t reserved[9];
};
static_assert(sizeof(WavePktFileHeader) == 128, "WavePktFileHeader expected 128 bytes");

struct alignas(16) WavePacketRaw {
    float p_st[4];   // xyz: world pos, w: major tangent sigma st1
    float n_sn[4];   // xyz: world normal, w: normal sigma sn
    float attr[4];   // x: phase, y: amp, z: sharp/alpha, w: flags
    float col[4];    // rgb: linear albedo, w: doubleSided
    float clipA[4];  // world clip plane A (nx, ny, nz, d)
    float clipB[4];  // world clip plane B (nx, ny, nz, d)
    float t1_st2[4]; // xyz: unit major tangent t1, w: minor tangent sigma st2
};
static_assert(sizeof(WavePacketRaw) == 112, "WavePacketRaw expected 112 bytes");

struct alignas(16) WavePktUv {
    float tu[4];     // xyz: dU/dp, w: u0
    float tv[4];     // xyz: dV/dp, w: v0
    float tx[4];     // x: atlas layer (<0 untextured), yzw: base tint rgb
    float uvLim[4];  // x: uMin, y: vMin, z: uMax, w: vMax
};
static_assert(sizeof(WavePktUv) == 64, "WavePktUv expected 64 bytes");

struct WavePacketSet {
    WavePktFileHeader hdr{};
    std::vector<WavePacketRaw> pkts;
    std::vector<WavePktUv> uvs;
};

inline bool loadWavePacketsBin(const std::string& path, WavePacketSet& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to open exported wave packet binary: %s\n", path.c_str());
        return false;
    }
    f.read(reinterpret_cast<char*>(&out.hdr), sizeof(WavePktFileHeader));
    if (!f || std::memcmp(out.hdr.magic, "WPDP", 4) != 0 || out.hdr.version != 1u ||
        out.hdr.pktFloats != 28u || out.hdr.uvFloats != 16u || out.hdr.nPkts == 0u) {
        fprintf(stderr, "Invalid WPDP header in %s\n", path.c_str());
        return false;
    }
    out.pkts.resize(out.hdr.nPkts);
    out.uvs.resize(out.hdr.nPkts);
    f.read(reinterpret_cast<char*>(out.pkts.data()), static_cast<std::streamsize>(out.pkts.size() * sizeof(WavePacketRaw)));
    f.read(reinterpret_cast<char*>(out.uvs.data()), static_cast<std::streamsize>(out.uvs.size() * sizeof(WavePktUv)));
    if (!f) {
        fprintf(stderr, "Truncated WPDP payload in %s\n", path.c_str());
        return false;
    }
    return true;
}

// Convert exported WavePacketSet (347,305 browser default packets) into Benchmark 2 Packet layout
// so tile_pkt_direct (nearest-disc point splatting) can be compared apples-to-apples on the exact same packet list!
inline std::vector<Packet> wavePacketsToBench2Packets(const WavePacketSet& ws) {
    std::vector<Packet> out(ws.pkts.size());
    for (size_t i = 0; i < ws.pkts.size(); i++) {
        const auto& wp = ws.pkts[i];
        const auto& uv = ws.uvs[i];
        Packet& p = out[i];
        p.p_st1[0] = wp.p_st[0]; p.p_st1[1] = wp.p_st[1]; p.p_st1[2] = wp.p_st[2]; p.p_st1[3] = wp.p_st[3];
        p.n_st2[0] = wp.n_sn[0]; p.n_st2[1] = wp.n_sn[1]; p.n_st2[2] = wp.n_sn[2]; p.n_st2[3] = wp.t1_st2[3];
        p.t1_ds[0] = wp.t1_st2[0]; p.t1_ds[1] = wp.t1_st2[1]; p.t1_ds[2] = wp.t1_st2[2]; p.t1_ds[3] = wp.col[3];
        p.col_tex[0] = (uv.tx[0] > -0.5f) ? uv.tx[1] : wp.col[0];
        p.col_tex[1] = (uv.tx[0] > -0.5f) ? uv.tx[2] : wp.col[1];
        p.col_tex[2] = (uv.tx[0] > -0.5f) ? uv.tx[3] : wp.col[2];
        p.col_tex[3] = uv.tx[0];
        std::memcpy(p.uvU, uv.tu, 16);
        std::memcpy(p.uvV, uv.tv, 16);
        std::memcpy(p.uvLim, uv.uvLim, 16);
        auto shiftClip = [&](const float src[4], float dst[4]) {
            float l2 = src[0] * src[0] + src[1] * src[1] + src[2] * src[2];
            if (l2 > 0.25f) {
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
                dst[3] = src[0] * wp.p_st[0] + src[1] * wp.p_st[1] + src[2] * wp.p_st[2] - src[3];
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
            }
        };
        shiftClip(wp.clipA, p.clipA);
        shiftClip(wp.clipB, p.clipB);
    }
    return out;
}

inline bool savePngWic(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgba) {
    ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)))) return false;
    ComPtr<IWICStream> stream;
    if (FAILED(factory->CreateStream(&stream))) return false;
    std::wstring wpath(path.begin(), path.end());
    if (FAILED(stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE))) return false;
    ComPtr<IWICBitmapEncoder> enc;
    if (FAILED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc))) return false;
    if (FAILED(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache))) return false;
    ComPtr<IWICBitmapFrameEncode> frame;
    if (FAILED(enc->CreateNewFrame(&frame, nullptr))) return false;
    if (FAILED(frame->Initialize(nullptr))) return false;
    if (FAILED(frame->SetSize(W, H))) return false;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppRGBA;
    if (FAILED(frame->SetPixelFormat(&fmt))) return false;
    // WIC PNG encoder typically prefers BGRA/RGBA; if format negotiated to BGRA, swizzle cleanly
    std::vector<uint8_t> buf = rgba;
    if (IsEqualGUID(fmt, GUID_WICPixelFormat32bppBGRA)) {
        for (size_t i = 0; i + 3 < buf.size(); i += 4) std::swap(buf[i], buf[i + 2]);
    }
    if (FAILED(frame->WritePixels(H, W * 4u, static_cast<UINT>(buf.size()), buf.data()))) return false;
    if (FAILED(frame->Commit())) return false;
    return SUCCEEDED(enc->Commit());
}
