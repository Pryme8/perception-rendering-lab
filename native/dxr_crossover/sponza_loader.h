#pragma once
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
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

// Test 2: Dynamic Matter Descriptor (24 tumbling OBBs + 8 wall breaches = 32 live dynamic edits)
struct alignas(16) DynBoxGPU {
    float center_pad[4];   // xyz = center, w = bounding radius
    float ax_hx[4];        // xyz = unit axis X, w = half-extent X
    float ay_hy[4];        // xyz = unit axis Y, w = half-extent Y
    float az_hz[4];        // xyz = unit axis Z, w = half-extent Z
    float alb_pad[4];      // rgb = linear albedo, w = 1.0 active
    float aabbMin[4];      // xyz = world AABB min
    float aabbMax[4];      // xyz = world AABB max
};
static_assert(sizeof(DynBoxGPU) == 112, "DynBoxGPU size mismatch");

// Test 3: Compact Micropolygon Vertex (32 B) & Packed Wave-Packet Surfel (24 B)
struct MicroVert {
    float p[3];
    float n[3];
    uint32_t colPacked;    // RGB9E5 base albedo
    float matId;           // material tag for procedural micro-detail
};
static_assert(sizeof(MicroVert) == 32, "MicroVert size mismatch");

struct MicroPacket {
    float p[3];            // 12 B: triangle centroid
    uint32_t framePacked;  //  4 B: [10:0] oct11X, [21:11] oct11Y, [31:22] tangentAngle10 in [0, pi)
    uint32_t axesHalf;     //  4 B: [15:0] fp16(st1), [31:16] fp16(st2)
    uint32_t colPacked;    //  4 B: RGB9E5 averaged triangle albedo
};
static_assert(sizeof(MicroPacket) == 24, "MicroPacket size mismatch");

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

// ============================================================ Deterministic PRNG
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

// ============================================================ RGB9E5 & Oct8 Bit Packing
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

inline uint16_t floatToHalf(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | ((mant + 0x1000u) >> 13u));
}

inline void buildOnbCpu(float nx, float ny, float nz, float b1[3], float b2[3]) {
    float s = (nz >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + nz);
    float b = nx * ny * a;
    b1[0] = 1.0f + s * nx * nx * a; b1[1] = s * b; b1[2] = -s * nx;
    b2[0] = b; b2[1] = s + ny * ny * a; b2[2] = -ny;
}

inline uint32_t packMicroFrame(float nx, float ny, float nz, float tx, float ty, float tz) {
    float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
    if (l1 < 1e-8f) l1 = 1.0f;
    float ox = nx / l1, oy = ny / l1;
    if (nz < 0.0f) {
        float t0 = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float t1 = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = t0; oy = t1;
    }
    uint32_t qx = static_cast<uint32_t>(std::max(0, std::min(2047, static_cast<int>(std::lround((ox * 0.5f + 0.5f) * 2047.0f)))));
    uint32_t qy = static_cast<uint32_t>(std::max(0, std::min(2047, static_cast<int>(std::lround((oy * 0.5f + 0.5f) * 2047.0f)))));

    // Reconstruct exact decoded normal so tangent angle matches HLSL unpack bit-for-bit
    float dx = qx * (2.0f / 2047.0f) - 1.0f;
    float dy = qy * (2.0f / 2047.0f) - 1.0f;
    float dz = 1.0f - std::fabs(dx) - std::fabs(dy);
    if (dz < 0.0f) {
        float t = -dz;
        dx += (dx >= 0.0f) ? -t : t;
        dy += (dy >= 0.0f) ? -t : t;
    }
    float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
    dx /= dl; dy /= dl; dz /= dl;

    float b1[3], b2[3];
    buildOnbCpu(dx, dy, dz, b1, b2);
    float cA = tx * b1[0] + ty * b1[1] + tz * b1[2];
    float sA = tx * b2[0] + ty * b2[1] + tz * b2[2];
    float ang = std::atan2(sA, cA);
    constexpr float PI_F = 3.14159265359f;
    if (ang < 0.0f) ang += PI_F;
    if (ang >= PI_F) ang -= PI_F;
    uint32_t qAng = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>(std::lround((ang / PI_F) * 1023.0f)))));
    return (qx & 2047u) | ((qy & 2047u) << 11u) | ((qAng & 1023u) << 22u);
}

inline void unpackRGB9E5Cpu(uint32_t u, float out[3]) {
    float rm = static_cast<float>(u & 0x1ffu);
    float gm = static_cast<float>((u >> 9u) & 0x1ffu);
    float bm = static_cast<float>((u >> 18u) & 0x1ffu);
    int expShared = static_cast<int>((u >> 27u) & 0x1fu);
    float sc = static_cast<float>(std::ldexp(1.0, expShared - 24));
    out[0] = rm * sc; out[1] = gm * sc; out[2] = bm * sc;
}

// ============================================================ WIC Image Loader & PNG Exporter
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

inline bool writePngWic(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgba) {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))))
        return false;

    DeleteFileA(path.c_str());
    std::wstring wpath(path.begin(), path.end());
    ComPtr<IWICStream> stream;
    if (FAILED(factory->CreateStream(&stream))) return false;
    if (FAILED(stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE))) return false;

    ComPtr<IWICBitmapEncoder> encoder;
    if (FAILED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder))) return false;
    if (FAILED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache))) return false;

    ComPtr<IWICBitmapFrameEncode> frame;
    if (FAILED(encoder->CreateNewFrame(&frame, nullptr))) return false;
    if (FAILED(frame->Initialize(nullptr))) return false;
    if (FAILED(frame->SetSize(W, H))) return false;

    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    if (FAILED(frame->SetPixelFormat(&fmt))) return false;

    uint32_t stride = W * 3u;
    std::vector<uint8_t> bgr(static_cast<size_t>(stride) * H);
    for (size_t i = 0, n = static_cast<size_t>(W) * H; i < n; i++) {
        bgr[i * 3u + 0] = rgba[i * 4u + 2];
        bgr[i * 3u + 1] = rgba[i * 4u + 1];
        bgr[i * 3u + 2] = rgba[i * 4u + 0];
    }
    if (FAILED(frame->WritePixels(H, stride, static_cast<UINT>(bgr.size()), bgr.data()))) return false;
    if (FAILED(frame->Commit())) return false;
    if (FAILED(encoder->Commit())) return false;
    stream->Commit(STGC_DEFAULT);
    return true;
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
    float area = 0.0f;
    float rawArea = 0.0f;
    float bMin[3] = { 1e9f, 1e9f, 1e9f };
    float bMax[3] = { -1e9f, -1e9f, -1e9f };
    std::vector<TextureRGBA8> texs;
    std::vector<TriVertex> vbo;       // nT * 3
    std::vector<float> blasPos;       // nT * 9
    std::vector<TriData> triData;     // nT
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
    sc.vbo.resize(totalTris * 3u);
    sc.blasPos.resize(totalTris * 9u);
    sc.triData.resize(totalTris);

    uint32_t triAt = 0;
    double area = 0.0, rawArea = 0.0;

    auto readF32 = [&](size_t off) -> float { float v; std::memcpy(&v, bin.data() + off, 4); return v; };
    auto readU16 = [&](size_t off) -> uint32_t { uint16_t v; std::memcpy(&v, bin.data() + off, 2); return v; };
    auto readU32 = [&](size_t off) -> uint32_t { uint32_t v; std::memcpy(&v, bin.data() + off, 4); return v; };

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
                float cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
                float cl = std::sqrt(cx * cx + cy * cy + cz * cz);
                float triA = cl * 0.5f;
                float gnx = cl > 1e-8f ? cx / cl : 0.0f;
                float gny = cl > 1e-8f ? cy / cl : 1.0f;
                float gnz = cl > 1e-8f ? cz / cl : 0.0f;

                rawArea += triA;
                sc.triArea[triAt] = triA;
                float mx = (sc.pos[po] + sc.pos[po + 3] + sc.pos[po + 6]) / 3.0f;
                float my = (sc.pos[po + 1] + sc.pos[po + 4] + sc.pos[po + 7]) / 3.0f;
                float mz = (sc.pos[po + 2] + sc.pos[po + 5] + sc.pos[po + 8]) / 3.0f;
                bool interiorEval = (std::fabs(mx) < 11.8f && std::fabs(mz) < 5.5f && my < 10.1f);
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

// ============================================================ Test 1: 8x2x4 Spatial BLAS Chunking (Up to 64 Non-Empty Chunks)
struct ChunkInfo {
    uint32_t cellId = 0;
    uint32_t gx = 0, gy = 0, gz = 0;
    uint32_t triBase = 0;
    uint32_t nOpaque = 0;
    uint32_t nAlphaMask = 0;
    uint32_t geom0Base = 0;
    uint32_t geom1Base = 0;
    float center[3] = {};
    float bMin[3] = { 1e9f, 1e9f, 1e9f };
    float bMax[3] = { -1e9f, -1e9f, -1e9f };
};

struct ChunkedSponza {
    static constexpr uint32_t GX = 8, GY = 2, GZ = 4; // 64 spatial cells
    std::vector<ChunkInfo> chunks;
    std::vector<float> blasPos;       // reordered nT * 9
    std::vector<TriData> triData;     // reordered nT
    std::vector<uint32_t> geomBases;  // chunks.size() * 2 (geom0Base, geom1Base)
    std::vector<uint32_t> touchOrder; // spatially interleaved order so k=1..N_chunks is representative
};

inline ChunkedSponza buildChunkedSponza(const SponzaScene& sc) {
    constexpr uint32_t GX = ChunkedSponza::GX, GY = ChunkedSponza::GY, GZ = ChunkedSponza::GZ;
    constexpr uint32_t N_CELLS = GX * GY * GZ;
    std::vector<uint32_t> cellOpaque[N_CELLS];
    std::vector<uint32_t> cellAlpha[N_CELLS];

    float span[3] = {
        std::max(sc.bMax[0] - sc.bMin[0], 1e-4f),
        std::max(sc.bMax[1] - sc.bMin[1], 1e-4f),
        std::max(sc.bMax[2] - sc.bMin[2], 1e-4f)
    };

    for (uint32_t t = 0; t < sc.nT; t++) {
        size_t o = static_cast<size_t>(t) * 9u;
        float mx = (sc.pos[o] + sc.pos[o + 3] + sc.pos[o + 6]) / 3.0f;
        float my = (sc.pos[o + 1] + sc.pos[o + 4] + sc.pos[o + 7]) / 3.0f;
        float mz = (sc.pos[o + 2] + sc.pos[o + 5] + sc.pos[o + 8]) / 3.0f;
        uint32_t gx = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GX - 1), static_cast<int>(std::floor((mx - sc.bMin[0]) / span[0] * GX)))));
        uint32_t gy = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GY - 1), static_cast<int>(std::floor((my - sc.bMin[1]) / span[1] * GY)))));
        uint32_t gz = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(GZ - 1), static_cast<int>(std::floor((mz - sc.bMin[2]) / span[2] * GZ)))));
        uint32_t cid = (gz * GY + gy) * GX + gx;
        if (t < sc.nOpaque) cellOpaque[cid].push_back(t);
        else cellAlpha[cid].push_back(t);
    }

    ChunkedSponza out;
    out.blasPos.resize(sc.nT * 9u);
    out.triData.resize(sc.nT);

    uint32_t cursor = 0;
    for (uint32_t cid = 0; cid < N_CELLS; cid++) {
        uint32_t nOp = static_cast<uint32_t>(cellOpaque[cid].size());
        uint32_t nAl = static_cast<uint32_t>(cellAlpha[cid].size());
        if (nOp + nAl == 0) continue;

        ChunkInfo ci{};
        ci.cellId = cid;
        ci.gz = cid / (GX * GY);
        uint32_t rem = cid - ci.gz * GX * GY;
        ci.gy = rem / GX;
        ci.gx = rem - ci.gy * GX;
        ci.triBase = cursor;
        ci.nOpaque = nOp;
        ci.nAlphaMask = nAl;
        ci.geom0Base = cursor;
        ci.geom1Base = (nOp > 0) ? (cursor + nOp) : cursor;

        auto appendTri = [&](uint32_t srcT) {
            std::memcpy(&out.blasPos[static_cast<size_t>(cursor) * 9u], &sc.blasPos[static_cast<size_t>(srcT) * 9u], 9u * sizeof(float));
            out.triData[cursor] = sc.triData[srcT];
            size_t o = static_cast<size_t>(srcT) * 9u;
            for (int k = 0; k < 3; k++) {
                ci.bMin[0] = std::min(ci.bMin[0], sc.pos[o + k * 3]);
                ci.bMin[1] = std::min(ci.bMin[1], sc.pos[o + k * 3 + 1]);
                ci.bMin[2] = std::min(ci.bMin[2], sc.pos[o + k * 3 + 2]);
                ci.bMax[0] = std::max(ci.bMax[0], sc.pos[o + k * 3]);
                ci.bMax[1] = std::max(ci.bMax[1], sc.pos[o + k * 3 + 1]);
                ci.bMax[2] = std::max(ci.bMax[2], sc.pos[o + k * 3 + 2]);
            }
            cursor++;
        };
        for (uint32_t srcT : cellOpaque[cid]) appendTri(srcT);
        for (uint32_t srcT : cellAlpha[cid]) appendTri(srcT);

        ci.center[0] = 0.5f * (ci.bMin[0] + ci.bMax[0]);
        ci.center[1] = 0.5f * (ci.bMin[1] + ci.bMax[1]);
        ci.center[2] = 0.5f * (ci.bMin[2] + ci.bMax[2]);
        out.geomBases.push_back(ci.geom0Base);
        out.geomBases.push_back(ci.geom1Base);
        out.chunks.push_back(ci);
    }

    // Build spatially interleaved representative touch order (deterministic stride coprime to N_chunks,
    // starting at a chunk whose triangle count is closest to the mean chunk size so k=1 is unbiased).
    uint32_t N = static_cast<uint32_t>(out.chunks.size());
    double meanTris = static_cast<double>(sc.nT) / std::max(1u, N);
    uint32_t bestStart = 0;
    double bestDiff = 1e18;
    for (uint32_t i = 0; i < N; i++) {
        double diff = std::fabs(static_cast<double>(out.chunks[i].nOpaque + out.chunks[i].nAlphaMask) - meanTris);
        if (diff < bestDiff) { bestDiff = diff; bestStart = i; }
    }
    uint32_t step = 17;
    auto gcdU = [](uint32_t a, uint32_t b) { while (b) { uint32_t t = a % b; a = b; b = t; } return a; };
    while (gcdU(step, N) != 1u) step++;
    out.touchOrder.resize(N);
    for (uint32_t i = 0; i < N; i++) {
        out.touchOrder[i] = (bestStart + i * step) % N;
    }
    return out;
}

// ============================================================ Eval Surfel Scatter (7,293 surfels, exact parity with dxr_bench)
struct EvalSurfelSet {
    std::vector<EvalSurfel> surfels;
    std::vector<uint32_t> cellRanges; // 32*16*24 * 2
    std::vector<uint32_t> cellIdx;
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
    static constexpr uint32_t C_CELLS = CX * CY * CZ; // 12,288 bricks = 96 KB uint64_t

    uint32_t occCells = 0;
    uint32_t nSurfels = 0;
    std::vector<uint64_t> fineMaskU64;   // 12,288 u64 (96 KB)
    std::vector<uint32_t> coarseMask32;  // 384 u32 (1.5 KB)
    std::vector<uint32_t> brickBase;     // 12,288 u32 (48 KB)
    std::vector<uint32_t> occCellRange;  // occCells u32
    std::vector<uint32_t> bitSurfGeom;   // nSurfels * 2 u32 (8 B/surfel)
    std::vector<uint32_t> bitSurfCell;   // nSurfels u32 (4 B/surfel; bits [26:31] = chunkId 0..59)
    std::vector<uint64_t> brickChunkMask64; // 12,288 u64 (96 KB): bit c set if chunk c has any static surfel in brick
};

inline BitSurfelGrid buildBitSurfelGrid(const SponzaScene& sc, const float gMin[3], const float gMax[3], const ChunkedSponza* chunkedPtr = nullptr) {
    const uint32_t FX = BitSurfelGrid::FX, FY = BitSurfelGrid::FY, FZ = BitSurfelGrid::FZ;
    const uint32_t CX = BitSurfelGrid::CX, CY = BitSurfelGrid::CY, CZ = BitSurfelGrid::CZ;
    const uint32_t F_CELLS = BitSurfelGrid::F_CELLS, C_CELLS = BitSurfelGrid::C_CELLS;

    // Optional spatial cell -> chunk index lookup (exact same 8x2x4 partition as buildChunkedSponza)
    int8_t cellToChunk[64];
    std::fill(std::begin(cellToChunk), std::end(cellToChunk), static_cast<int8_t>(0));
    if (chunkedPtr) {
        for (uint32_t ci = 0; ci < static_cast<uint32_t>(chunkedPtr->chunks.size()); ci++) {
            uint32_t cellId = chunkedPtr->chunks[ci].cellId;
            if (cellId < 64u) cellToChunk[cellId] = static_cast<int8_t>(ci);
        }
    }
    float scSpan[3] = {
        std::max(sc.bMax[0] - sc.bMin[0], 1e-4f),
        std::max(sc.bMax[1] - sc.bMin[1], 1e-4f),
        std::max(sc.bMax[2] - sc.bMin[2], 1e-4f)
    };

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
        int32_t key, next;
        float sumW, sumDsW;
        float sumPx, sumPy, sumPz;
        float sumNx, sumNy, sumNz;
        float sumR, sumG, sumB;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        float bestChunkW;
        uint64_t chunkMask;
        uint8_t bestChunkId;
        uint8_t fullCov;
    };
    std::vector<Bucket> buckets;
    buckets.reserve(262144);

    auto addSample = [&](uint32_t cid, int face, int slab,
                         float px, float py, float pz,
                         float nx, float ny, float nz,
                         float cr, float cg, float cb,
                         float w, bool isDs, bool isFull, uint8_t triChunkId) {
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
                b.chunkMask |= (1ull << (triChunkId & 63u));
                if (w > b.bestChunkW) { b.bestChunkW = w; b.bestChunkId = triChunkId; }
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
        b.bestChunkW = w; b.bestChunkId = triChunkId; b.chunkMask = (1ull << (triChunkId & 63u));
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
        uint8_t triChunkId = 0;
        if (chunkedPtr) {
            float mx = (ax + bx + cx) / 3.0f, my = (ay + by + cy) / 3.0f, mz = (az + bz + cz) / 3.0f;
            uint32_t cgx = static_cast<uint32_t>(std::max(0, std::min(7, static_cast<int>(std::floor((mx - sc.bMin[0]) / scSpan[0] * 8.0f)))));
            uint32_t cgy = static_cast<uint32_t>(std::max(0, std::min(1, static_cast<int>(std::floor((my - sc.bMin[1]) / scSpan[1] * 2.0f)))));
            uint32_t cgz = static_cast<uint32_t>(std::max(0, std::min(3, static_cast<int>(std::floor((mz - sc.bMin[2]) / scSpan[2] * 4.0f)))));
            triChunkId = static_cast<uint8_t>(cellToChunk[(cgz * 2u + cgy) * 8u + cgx]);
        }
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
            addSample(cid, face, slab, px, py, pz, unx, uny, unz, cr, cg, cb, wArea, isDs, isFull, triChunkId);
            if (isDs) {
                addSample(cid, face ^ 1, slab, px, py, pz, -unx, -uny, -unz, cr, cg, cb, wArea, true, isFull, triChunkId);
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
    g.fineMaskU64.assign(C_CELLS, 0ull);
    g.coarseMask32.assign(384u, 0u);
    g.brickBase.assign(C_CELLS, 0u);
    g.brickChunkMask64.assign(C_CELLS, 0ull);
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
        uint32_t bId = ((fz >> 2u) * CY + (fy >> 2u)) * CX + (fx >> 2u);
        g.brickChunkMask64[bId] |= b.chunkMask;
        g.bitSurfCell[slot] = fx | (fy << 7u) | (fz << 13u) | (bit << 20u) | (static_cast<uint32_t>(b.bestChunkId & 63u) << 26u);
    }
    return g;
}

// ============================================================ Test 2: 32 Live Dynamic Objects (24 Tumbling OBBs + 8 Wall Breaches)
struct DynamicMatterSet {
    static constexpr uint32_t N_BOXES = 24;
    static constexpr uint32_t N_BREACHES = 8;
    std::vector<DynBoxGPU> boxes;       // 24 tumbling OBBs
    std::vector<float> breachSpheres;   // 8 * 4 (xyz, r)
    std::vector<float> boxBlasPos;      // 24 * 12 * 9 floats (288 triangles)
    std::vector<TriData> boxTriData;    // 288 TriData
    std::vector<TriVertex> boxVbo;      // 288 * 3 TriVertex (for visualization render)
    std::vector<uint32_t> touchedChunks;// chunk indices in ChunkedSponza overlapped by the 8 breaches
};

inline DynamicMatterSet buildDynamicMatter32(const ChunkedSponza& cs) {
    DynamicMatterSet d;
    d.boxes.resize(DynamicMatterSet::N_BOXES);

    // Rich vibrant stone/banner/terracotta/gold/teal tumbling blocks distributed across Sponza courtyard & colonnades
    static const float palette[8][3] = {
        { 0.85f, 0.22f, 0.14f }, // crimson
        { 0.90f, 0.68f, 0.16f }, // warm gold
        { 0.18f, 0.62f, 0.68f }, // teal
        { 0.78f, 0.72f, 0.60f }, // limestone
        { 0.25f, 0.72f, 0.28f }, // emerald
        { 0.88f, 0.42f, 0.18f }, // terracotta
        { 0.34f, 0.48f, 0.86f }, // cobalt
        { 0.82f, 0.32f, 0.56f }, // plum
    };

    SeededRng rng(2026);
    for (uint32_t i = 0; i < DynamicMatterSet::N_BOXES; i++) {
        DynBoxGPU& b = d.boxes[i];
        // Place 16 in central courtyard & 8 in side colonnades at visible heights
        float t = static_cast<float>(i) / static_cast<float>(DynamicMatterSet::N_BOXES);
        float cx, cy, cz;
        if (i < 16) {
            int row = static_cast<int>(i / 4);
            int col = static_cast<int>(i % 4);
            cx = -6.2f + col * 4.1f + (rng.next() - 0.5f) * 0.9f;
            cz = -2.2f + (row % 2) * 4.4f + (rng.next() - 0.5f) * 1.1f;
            cy = 1.6f + (row / 2) * 2.5f + rng.next() * 1.1f;
        } else {
            int k = static_cast<int>(i - 16);
            cx = -6.5f + (k % 4) * 4.3f;
            cz = (k < 4) ? -4.1f : 4.1f;
            cy = 2.0f + rng.next() * 1.8f;
        }
        float hx = 0.42f + rng.next() * 0.34f;
        float hy = 0.38f + rng.next() * 0.32f;
        float hz = 0.42f + rng.next() * 0.34f;

        // Deterministic tumbling Euler rotation
        float yaw = t * 6.283185f * 1.7f + 0.4f;
        float pitch = (rng.next() - 0.5f) * 1.1f;
        float roll = (rng.next() - 0.5f) * 1.1f;
        float cyw = std::cos(yaw), syw = std::sin(yaw);
        float cpi = std::cos(pitch), spi = std::sin(pitch);
        float crl = std::cos(roll), srl = std::sin(roll);

        float ax[3] = { cyw * crl + syw * spi * srl, cpi * srl, -syw * crl + cyw * spi * srl };
        float ay[3] = { -cyw * srl + syw * spi * crl, cpi * crl, syw * srl + cyw * spi * crl };
        float az[3] = { syw * cpi, -spi, cyw * cpi };

        // Orthonormalize
        auto norm3 = [](float v[3]) {
            float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            v[0] /= l; v[1] /= l; v[2] /= l;
        };
        norm3(ax);
        float dxy = ax[0]*ay[0] + ax[1]*ay[1] + ax[2]*ay[2];
        for (int k = 0; k < 3; k++) ay[k] -= dxy * ax[k];
        norm3(ay);
        az[0] = ax[1]*ay[2] - ax[2]*ay[1];
        az[1] = ax[2]*ay[0] - ax[0]*ay[2];
        az[2] = ax[0]*ay[1] - ax[1]*ay[0];
        norm3(az);

        b.center_pad[0] = cx; b.center_pad[1] = cy; b.center_pad[2] = cz;
        b.center_pad[3] = std::sqrt(hx*hx + hy*hy + hz*hz);
        b.ax_hx[0] = ax[0]; b.ax_hx[1] = ax[1]; b.ax_hx[2] = ax[2]; b.ax_hx[3] = hx;
        b.ay_hy[0] = ay[0]; b.ay_hy[1] = ay[1]; b.ay_hy[2] = ay[2]; b.ay_hy[3] = hy;
        b.az_hz[0] = az[0]; b.az_hz[1] = az[1]; b.az_hz[2] = az[2]; b.az_hz[3] = hz;
        b.alb_pad[0] = palette[i & 7][0]; b.alb_pad[1] = palette[i & 7][1]; b.alb_pad[2] = palette[i & 7][2]; b.alb_pad[3] = 1.0f;

        float ex = std::fabs(ax[0])*hx + std::fabs(ay[0])*hy + std::fabs(az[0])*hz;
        float ey = std::fabs(ax[1])*hx + std::fabs(ay[1])*hy + std::fabs(az[1])*hz;
        float ez = std::fabs(ax[2])*hx + std::fabs(ay[2])*hy + std::fabs(az[2])*hz;
        b.aabbMin[0] = cx - ex; b.aabbMin[1] = cy - ey; b.aabbMin[2] = cz - ez; b.aabbMin[3] = 0.0f;
        b.aabbMax[0] = cx + ex; b.aabbMax[1] = cy + ey; b.aabbMax[2] = cz + ez; b.aabbMax[3] = 0.0f;

        // Emit 12 exact triangles for this OBB (6 faces * 2 tris)
        static const int faceIdx[6][4] = {
            { 1, 5, 7, 3 }, // +X
            { 4, 0, 2, 6 }, // -X
            { 2, 3, 7, 6 }, // +Y
            { 4, 5, 1, 0 }, // -Y
            { 5, 4, 6, 7 }, // +Z
            { 0, 1, 3, 2 }, // -Z
        };
        float corners[8][3];
        for (int c = 0; c < 8; c++) {
            float sx = (c & 1) ? hx : -hx;
            float sy = (c & 2) ? hy : -hy;
            float sz = (c & 4) ? hz : -hz;
            for (int k = 0; k < 3; k++) {
                corners[c][k] = b.center_pad[k] + ax[k] * sx + ay[k] * sy + az[k] * sz;
            }
        }
        float faceNormals[6][3] = {
            { ax[0], ax[1], ax[2] }, { -ax[0], -ax[1], -ax[2] },
            { ay[0], ay[1], ay[2] }, { -ay[0], -ay[1], -ay[2] },
            { az[0], az[1], az[2] }, { -az[0], -az[1], -az[2] },
        };
        uint32_t tintP = packRGB9E5(b.alb_pad[0], b.alb_pad[1], b.alb_pad[2]);
        for (int f = 0; f < 6; f++) {
            int triVerts[2][3] = {
                { faceIdx[f][0], faceIdx[f][1], faceIdx[f][2] },
                { faceIdx[f][0], faceIdx[f][2], faceIdx[f][3] }
            };
            for (int t2 = 0; t2 < 2; t2++) {
                for (int k = 0; k < 3; k++) {
                    const float* vp = corners[triVerts[t2][k]];
                    d.boxBlasPos.push_back(vp[0]);
                    d.boxBlasPos.push_back(vp[1]);
                    d.boxBlasPos.push_back(vp[2]);

                    TriVertex tv{};
                    tv.p[0] = vp[0]; tv.p[1] = vp[1]; tv.p[2] = vp[2];
                    tv.n[0] = faceNormals[f][0]; tv.n[1] = faceNormals[f][1]; tv.n[2] = faceNormals[f][2];
                    tv.uv_tex_fl[0] = 0.0f; tv.uv_tex_fl[1] = 0.0f; tv.uv_tex_fl[2] = -1.0f; tv.uv_tex_fl[3] = 0.0f;
                    // For TriVertex untextured albedo: psHwTri multiplies by 0.72, so pre-divide by 0.72 for exact albedo parity!
                    tv.tint[0] = b.alb_pad[0] / 0.72f; tv.tint[1] = b.alb_pad[1] / 0.72f; tv.tint[2] = b.alb_pad[2] / 0.72f;
                    d.boxVbo.push_back(tv);
                }
                TriData td{};
                td.nor[0] = faceNormals[f][0]; td.nor[1] = faceNormals[f][1]; td.nor[2] = faceNormals[f][2];
                td.flags = 0u;
                td.texLayer = -1;
                // Note: evalTriAlbedo multiplies untextured by 0.72, so store tint = alb / 0.72 for exact albedo match!
                td.tintPacked = packRGB9E5(b.alb_pad[0] / 0.72f, b.alb_pad[1] / 0.72f, b.alb_pad[2] / 0.72f);
                (void)tintP;
                d.boxTriData.push_back(td);
            }
        }
    }

    // 8 wall/arch breaches around Sponza's upper & lower colonnade arches (all clear of camera at (-8.6, 2.35, -0.35))
    static const float breaches[8][4] = {
        { -1.20f, 4.80f,  2.50f, 1.35f },
        {  3.80f, 4.80f,  2.50f, 1.25f },
        { -5.40f, 4.80f, -2.50f, 1.25f },
        {  1.20f, 4.80f, -2.50f, 1.30f },
        {  6.20f, 4.80f, -2.50f, 1.20f },
        { -6.00f, 4.80f,  2.50f, 1.20f },
        {  8.60f, 3.20f,  0.00f, 1.30f },
        { -4.60f, 2.60f, -3.10f, 1.25f },
    };
    d.breachSpheres.resize(DynamicMatterSet::N_BREACHES * 4u);
    for (uint32_t i = 0; i < DynamicMatterSet::N_BREACHES; i++) {
        for (int k = 0; k < 4; k++) d.breachSpheres[i * 4u + k] = breaches[i][k];
    }

    // Find which spatial BLAS chunks in ChunkedSponza are touched by the 8 wall breaches
    for (uint32_t c = 0; c < static_cast<uint32_t>(cs.chunks.size()); c++) {
        const auto& ch = cs.chunks[c];
        bool hit = false;
        for (uint32_t b = 0; b < DynamicMatterSet::N_BREACHES && !hit; b++) {
            float bx = breaches[b][0], by = breaches[b][1], bz = breaches[b][2], br = breaches[b][3];
            float cx = std::max(ch.bMin[0], std::min(bx, ch.bMax[0]));
            float cy = std::max(ch.bMin[1], std::min(by, ch.bMax[1]));
            float cz = std::max(ch.bMin[2], std::min(bz, ch.bMax[2]));
            float dx = bx - cx, dy = by - cy, dz = bz - cz;
            if (dx * dx + dy * dy + dz * dz <= br * br) hit = true;
        }
        if (hit) d.touchedChunks.push_back(c);
    }
    return d;
}

// Build exact carved chunked Sponza + dynamic-box layout so Test 2 dxr_full_2bounce_dynamic
// traces the EXACT SAME 61-instance chunked FAST_BUILD TLAS that it rebuilds!
struct CarvedChunkedScene {
    std::vector<ChunkInfo> chunks;
    std::vector<float> blasPos;
    std::vector<TriData> triData;      // carved Sponza chunks followed by dynBoxTriData
    std::vector<uint32_t> geomBases;   // (chunks.size() + 1) * 2
    std::vector<uint32_t> touchedChunkIds; // indices into `chunks` overlapped by the 8 breaches
    uint32_t nCarvedSponzaTris = 0;
};

inline CarvedChunkedScene buildCarvedChunkedScene(const ChunkedSponza& cs, const DynamicMatterSet& dyn32) {
    CarvedChunkedScene out;
    auto isInsideBreach = [&](float x, float y, float z) -> bool {
        for (uint32_t b = 0; b < DynamicMatterSet::N_BREACHES; b++) {
            float dx = x - dyn32.breachSpheres[b * 4 + 0];
            float dy = y - dyn32.breachSpheres[b * 4 + 1];
            float dz = z - dyn32.breachSpheres[b * 4 + 2];
            float br = dyn32.breachSpheres[b * 4 + 3];
            if (dx * dx + dy * dy + dz * dz < br * br) return true;
        }
        return false;
    };

    std::vector<uint8_t> origTouched(cs.chunks.size(), 0);
    for (uint32_t cid : dyn32.touchedChunks) origTouched[cid] = 1;

    uint32_t cursor = 0;
    for (uint32_t c = 0; c < static_cast<uint32_t>(cs.chunks.size()); c++) {
        const auto& src = cs.chunks[c];
        uint32_t start = cursor;
        uint32_t nOp = 0, nAl = 0;
        for (uint32_t j = 0; j < src.nOpaque + src.nAlphaMask; j++) {
            uint32_t st = src.triBase + j;
            size_t po = static_cast<size_t>(st) * 9u;
            float mx = (cs.blasPos[po] + cs.blasPos[po + 3] + cs.blasPos[po + 6]) * (1.0f / 3.0f);
            float my = (cs.blasPos[po + 1] + cs.blasPos[po + 4] + cs.blasPos[po + 7]) * (1.0f / 3.0f);
            float mz = (cs.blasPos[po + 2] + cs.blasPos[po + 5] + cs.blasPos[po + 8]) * (1.0f / 3.0f);
            if (isInsideBreach(mx, my, mz)) continue;
            for (int k = 0; k < 9; k++) out.blasPos.push_back(cs.blasPos[po + k]);
            out.triData.push_back(cs.triData[st]);
            if (j < src.nOpaque) nOp++; else nAl++;
            cursor++;
        }
        if (nOp + nAl == 0) continue;
        ChunkInfo ci = src;
        ci.triBase = start;
        ci.nOpaque = nOp;
        ci.nAlphaMask = nAl;
        ci.geom0Base = start;
        ci.geom1Base = (nOp > 0) ? (start + nOp) : start;
        uint32_t newCid = static_cast<uint32_t>(out.chunks.size());
        out.chunks.push_back(ci);
        out.geomBases.push_back(ci.geom0Base);
        out.geomBases.push_back(ci.geom1Base);
        if (origTouched[c]) out.touchedChunkIds.push_back(newCid);
    }

    out.nCarvedSponzaTris = cursor;
    out.triData.insert(out.triData.end(), dyn32.boxTriData.begin(), dyn32.boxTriData.end());
    // Final instance = dynamic boxes BLAS
    out.geomBases.push_back(out.nCarvedSponzaTris);
    out.geomBases.push_back(out.nCarvedSponzaTris);
    return out;
}

// ============================================================ Test 3: Procedural High-Frequency Displaced Sculpted Hall (250k -> 4M)
struct MicroHallScene {
    uint32_t targetTris = 0;
    uint32_t nTris = 0;
    uint32_t nVerts = 0;
    std::vector<MicroVert> verts;
    std::vector<uint32_t> indices;
    std::vector<MicroPacket> packets; // 1:1 matched packet count == nTris
};

inline MicroHallScene buildMicroHallScene(uint32_t targetTris) {
    MicroHallScene sc;
    sc.targetTris = targetTris;

    // Surface descriptor for parametric patches covering a rich sculpted architectural courtyard/hall
    // Camera at (0, 3.2, -13.2) looking toward (0, 2.7, 0) along +Z.
    // Every patch is parameterized on (u, v) in [0, 1]^2 with outward normal pointing toward the hall interior/camera.
    struct PatchDef {
        int type; // 0=floor, 1=vaultCeiling, 2=backApse, 3=column, 4=torusStatue, 5=sideWall
        float p0, p1, p2, p3; // geometry params
        float weight;         // relative area weight
        float matId;
        float col[3];
    };

    std::vector<PatchDef> patches;
    // Floor
    patches.push_back({ 0, -7.8f, 7.8f, -10.0f, 12.0f, 1.30f, 0.0f, { 0.62f, 0.58f, 0.52f } });
    // Vaulted coffered ceiling arch
    patches.push_back({ 1, 8.0f, 2.2f, -10.0f, 12.0f, 1.45f, 1.0f, { 0.72f, 0.67f, 0.59f } });
    // Back apse relief wall
    patches.push_back({ 2, -8.0f, 8.0f, 0.0f, 10.2f, 0.85f, 2.0f, { 0.76f, 0.66f, 0.54f } });
    // 8 fluted sculpted columns (4 left, 4 right)
    const float colZ[4] = { -6.0f, -1.5f, 3.0f, 7.5f };
    for (int i = 0; i < 4; i++) {
        patches.push_back({ 3, -5.0f, colZ[i], 0.76f, 7.6f, 0.34f, 3.0f, { 0.78f, 0.74f, 0.66f } });
        patches.push_back({ 3,  5.0f, colZ[i], 0.76f, 7.6f, 0.34f, 3.0f, { 0.78f, 0.74f, 0.66f } });
    }
    // 3 sculpted twisted torus-knot / relief totems down the center nave
    patches.push_back({ 4,  0.0f, 2.4f, -3.2f, 1.35f, 0.55f, 4.0f, { 0.82f, 0.56f, 0.32f } });
    patches.push_back({ 4, -2.1f, 2.1f,  2.2f, 1.05f, 0.40f, 4.0f, { 0.36f, 0.64f, 0.66f } });
    patches.push_back({ 4,  2.1f, 2.1f,  2.2f, 1.05f, 0.40f, 4.0f, { 0.78f, 0.36f, 0.28f } });
    // 2 sculpted side parapet walls
    patches.push_back({ 5, -7.8f,  1.0f, -10.0f, 12.0f, 0.42f, 2.0f, { 0.68f, 0.62f, 0.54f } });
    patches.push_back({ 5,  7.8f, -1.0f, -10.0f, 12.0f, 0.42f, 2.0f, { 0.68f, 0.62f, 0.54f } });

    double totalW = 0.0;
    for (const auto& pd : patches) totalW += pd.weight;

    constexpr float PI = 3.14159265359f;
    constexpr float TWO_PI = 6.28318530718f;

    auto evalPatch = [&](const PatchDef& pd, float u, float v, float outP[3]) {
        if (pd.type == 0) {
            // Sculpted stone floor
            float x = pd.p0 + u * (pd.p1 - pd.p0);
            float z = pd.p2 + v * (pd.p3 - pd.p2);
            float tile = 0.032f * std::sin(x * 3.8f) * std::sin(z * 3.8f);
            float fine = 0.012f * std::sin(x * 19.0f + z * 11.0f) * std::cos(z * 17.0f - x * 7.0f);
            float ridge = 0.025f * std::cos(std::sqrt(x * x + (z - 1.0f) * (z - 1.0f)) * 4.5f);
            outP[0] = x; outP[1] = tile + fine + ridge; outP[2] = z;
        } else if (pd.type == 1) {
            // Barrel vaulted coffered ceiling (v along z, u along arch angle 0..PI)
            float ang = u * PI;
            float z = pd.p2 + v * (pd.p3 - pd.p2);
            float coffer = 0.14f * std::sin(ang * 14.0f) * std::sin(z * 2.2f);
            float rib = 0.045f * std::cos(ang * 42.0f + z * 6.0f);
            float rad = pd.p0 - coffer - rib;
            outP[0] = -std::cos(ang) * rad;
            outP[1] = pd.p1 + std::sin(ang) * rad;
            outP[2] = z;
        } else if (pd.type == 2) {
            // Back apse relief wall at z = 12 facing -Z
            float x = pd.p0 + u * (pd.p1 - pd.p0);
            float y = pd.p2 + v * (pd.p3 - pd.p2);
            float dx = x, dy = y - 4.5f;
            float r = std::sqrt(dx * dx + dy * dy);
            float ang = std::atan2(dy, dx);
            float rosette = 0.24f * std::cos(r * 3.2f) * std::cos(ang * 12.0f) * std::exp(-r * 0.14f);
            float micro = 0.035f * std::sin(x * 11.0f) * std::sin(y * 11.0f);
            outP[0] = x; outP[1] = y; outP[2] = 12.0f - rosette - micro;
        } else if (pd.type == 3) {
            // Fluted classical column with carved capital/base rings
            float ang = u * TWO_PI;
            float y = v * pd.p3;
            float flute = 0.048f * std::cos(ang * 16.0f);
            float frieze = 0.025f * std::sin(y * 9.0f + ang * 4.0f);
            float capBase = 0.18f * (std::exp(-y * 3.0f) + std::exp(-(pd.p3 - y) * 3.0f));
            float r = pd.p2 + flute + frieze + capBase;
            outP[0] = pd.p0 + std::cos(ang) * r;
            outP[1] = y;
            outP[2] = pd.p1 + std::sin(ang) * r;
        } else if (pd.type == 4) {
            // High-frequency sculpted twisted torus sculpture
            float t = u * TWO_PI;
            float s = v * TWO_PI;
            float R = pd.p3;
            float rBase = pd.p3 * 0.38f;
            float sculpt = rBase * (0.16f * std::sin(t * 7.0f + s * 3.0f) + 0.07f * std::cos(t * 17.0f - s * 9.0f));
            float rr = rBase + sculpt;
            // Slight 3-lobe trefoil modulation
            float Rmod = R * (1.0f + 0.18f * std::cos(3.0f * t));
            float lx = (Rmod + rr * std::cos(s)) * std::cos(t);
            float lz = (Rmod + rr * std::cos(s)) * std::sin(t);
            float ly = rr * std::sin(s) + 0.25f * R * std::sin(3.0f * t);
            // Tilt toward camera for great viewing angle
            float tilt = 0.58f;
            float ct = std::cos(tilt), st = std::sin(tilt);
            outP[0] = pd.p0 + lx;
            outP[1] = pd.p1 + ly * ct - lz * st;
            outP[2] = pd.p2 + ly * st + lz * ct;
        } else {
            // Side parapet wall at x = p0, normal direction p1 (+1 or -1)
            float z = pd.p2 + u * (pd.p3 - pd.p2);
            float y = v * 2.6f;
            float relief = 0.10f * std::sin(z * 2.8f) * std::sin(y * 3.8f) + 0.025f * std::cos(z * 14.0f + y * 11.0f);
            outP[0] = pd.p0 + pd.p1 * relief;
            outP[1] = y;
            outP[2] = z;
        }
    };

    // Determine exact quad grid dimensions per patch so total triangles == targetTris (within ~0.2%)
    uint32_t totalQuadsBudget = targetTris / 2u;
    std::vector<std::pair<uint32_t, uint32_t>> dims(patches.size());
    uint32_t sumQuads = 0;
    for (size_t i = 0; i < patches.size(); i++) {
        double qf = static_cast<double>(totalQuadsBudget) * (patches[i].weight / totalW);
        // Aspect ratio of patch parameterization
        float asp = 1.0f;
        if (patches[i].type == 0) asp = 15.6f / 22.0f;
        else if (patches[i].type == 1) asp = 25.0f / 22.0f;
        else if (patches[i].type == 2) asp = 16.0f / 10.2f;
        else if (patches[i].type == 3) asp = 4.8f / 7.6f;
        else if (patches[i].type == 4) asp = 2.4f;
        else asp = 22.0f / 2.6f;
        uint32_t nu = std::max(8u, static_cast<uint32_t>(std::round(std::sqrt(qf * asp))));
        uint32_t nv = std::max(8u, static_cast<uint32_t>(std::round(qf / nu)));
        dims[i] = { nu, nv };
        sumQuads += nu * nv;
    }

    uint32_t estVerts = 0;
    for (auto& d : dims) estVerts += (d.first + 1u) * (d.second + 1u);
    sc.verts.reserve(estVerts);
    sc.indices.reserve(static_cast<size_t>(sumQuads) * 6u);
    sc.packets.reserve(static_cast<size_t>(sumQuads) * 2u);

    for (size_t pi = 0; pi < patches.size(); pi++) {
        const auto& pd = patches[pi];
        uint32_t nu = dims[pi].first, nv = dims[pi].second;
        uint32_t baseVert = static_cast<uint32_t>(sc.verts.size());

        // Determine winding orientation: flip if patch parameterization has inverted cross product vs intended front face
        bool flipWinding = false;
        if (pd.type == 0) flipWinding = true;               // floor (+X x +Z = -Y, want +Y)
        else if (pd.type == 1) flipWinding = false;         // vault arch (+X x +Z = -Y, inward into hall)
        else if (pd.type == 2) flipWinding = true;          // back apse (+X x +Y = +Z, want -Z toward camera)
        else if (pd.type == 3) flipWinding = true;          // cylinder outward
        else if (pd.type == 4) flipWinding = true;          // torus outward
        else if (pd.type == 5) flipWinding = (pd.p1 > 0.0f);// left wall (p1=+1 -> want +X), right wall (p1=-1 -> want -X)

        // Generate grid vertices with finite-difference surface normals
        float du = 1.0f / static_cast<float>(nu);
        float dv = 1.0f / static_cast<float>(nv);
        float epsU = du * 0.25f, epsV = dv * 0.25f;

        for (uint32_t j = 0; j <= nv; j++) {
            float v = j * dv;
            for (uint32_t i = 0; i <= nu; i++) {
                float u = i * du;
                float p[3], pu0[3], pu1[3], pv0[3], pv1[3];
                evalPatch(pd, u, v, p);
                evalPatch(pd, std::max(0.0f, u - epsU), v, pu0);
                evalPatch(pd, std::min(1.0f, u + epsU), v, pu1);
                evalPatch(pd, u, std::max(0.0f, v - epsV), pv0);
                evalPatch(pd, u, std::min(1.0f, v + epsV), pv1);

                float dpu[3] = { pu1[0] - pu0[0], pu1[1] - pu0[1], pu1[2] - pu0[2] };
                float dpv[3] = { pv1[0] - pv0[0], pv1[1] - pv0[1], pv1[2] - pv0[2] };
                float nx = dpu[1] * dpv[2] - dpu[2] * dpv[1];
                float ny = dpu[2] * dpv[0] - dpu[0] * dpv[2];
                float nz = dpu[0] * dpv[1] - dpu[1] * dpv[0];
                if (flipWinding) { nx = -nx; ny = -ny; nz = -nz; }
                float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nl < 1e-8f) { nx = 0.0f; ny = 1.0f; nz = 0.0f; }
                else { nx /= nl; ny /= nl; nz /= nl; }

                // Subtle architectural color variation along surface
                float mod = 0.88f + 0.12f * std::sin(p[0] * 1.4f + p[2] * 0.9f) * std::cos(p[1] * 1.8f);
                MicroVert mv{};
                mv.p[0] = p[0]; mv.p[1] = p[1]; mv.p[2] = p[2];
                mv.n[0] = nx; mv.n[1] = ny; mv.n[2] = nz;
                mv.colPacked = packRGB9E5(pd.col[0] * mod, pd.col[1] * mod, pd.col[2] * mod);
                mv.matId = pd.matId;
                sc.verts.push_back(mv);
            }
        }

        // Emit indexed triangles + 1:1 matched MicroPackets
        auto emitTriAndPkt = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
            sc.indices.push_back(i0);
            sc.indices.push_back(i1);
            sc.indices.push_back(i2);

            const MicroVert& v0 = sc.verts[i0];
            const MicroVert& v1 = sc.verts[i1];
            const MicroVert& v2 = sc.verts[i2];

            float cx = (v0.p[0] + v1.p[0] + v2.p[0]) * (1.0f / 3.0f);
            float cy = (v0.p[1] + v1.p[1] + v2.p[1]) * (1.0f / 3.0f);
            float cz = (v0.p[2] + v1.p[2] + v2.p[2]) * (1.0f / 3.0f);

            float nx = v0.n[0] + v1.n[0] + v2.n[0];
            float ny = v0.n[1] + v1.n[1] + v2.n[1];
            float nz = v0.n[2] + v1.n[2] + v2.n[2];
            float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nl < 1e-8f) { nx = 0.0f; ny = 1.0f; nz = 0.0f; }
            else { nx /= nl; ny /= nl; nz /= nl; }

            // Exact minimum-area Steiner circumellipse in the tangent plane of n:
            // Covariance M = (2/3) sum_k [u_k, v_k]^T [u_k, v_k] has eigenvectors = ellipse axes and
            // sqrt(eigenvalues) = exact semi-axes passing through all 3 vertices!
            float b1[3], b2[3];
            buildOnbCpu(nx, ny, nz, b1, b2);
            float u2d[3], v2d[3];
            const float* pts[3] = { v0.p, v1.p, v2.p };
            float mAA = 0.0f, mAB = 0.0f, mBB = 0.0f;
            for (int k = 0; k < 3; k++) {
                float dx = pts[k][0] - cx, dy = pts[k][1] - cy, dz = pts[k][2] - cz;
                u2d[k] = dx * b1[0] + dy * b1[1] + dz * b1[2];
                v2d[k] = dx * b2[0] + dy * b2[1] + dz * b2[2];
                mAA += u2d[k] * u2d[k];
                mAB += u2d[k] * v2d[k];
                mBB += v2d[k] * v2d[k];
            }
            mAA *= (2.0f / 3.0f); mAB *= (2.0f / 3.0f); mBB *= (2.0f / 3.0f);
            float tr = mAA + mBB;
            float diff = mAA - mBB;
            float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * mAB * mAB));
            float lam1 = std::max(0.5f * (tr + disc), 1e-8f);
            float lam2 = std::max(0.5f * (tr - disc), 1e-8f);
            float evX = 1.0f, evY = 0.0f;
            if (std::fabs(mAB) > 1e-10f) {
                evX = lam1 - mBB;
                evY = mAB;
                float el = std::sqrt(evX * evX + evY * evY);
                if (el > 1e-10f) { evX /= el; evY /= el; } else { evX = 1.0f; evY = 0.0f; }
            } else if (mBB > mAA) {
                evX = 0.0f; evY = 1.0f;
            }
            float tx = b1[0] * evX + b2[0] * evY;
            float ty = b1[1] * evX + b2[1] * evY;
            float tz = b1[2] * evX + b2[2] * evY;
            float st1 = std::max(std::sqrt(lam1), 1.5e-4f);
            float st2 = std::max(std::sqrt(lam2), 1.5e-4f);

            // Conservative vertex-enclosure verification (accounts for quantization + vertex-normal curvature)
            float t2x = ny * tz - nz * ty, t2y = nz * tx - nx * tz, t2z = nx * ty - ny * tx;
            float maxQ = 1.0f;
            for (int k = 0; k < 3; k++) {
                float dx = pts[k][0] - cx, dy = pts[k][1] - cy, dz = pts[k][2] - cz;
                float pu = dx * tx + dy * ty + dz * tz;
                float pv = dx * t2x + dy * t2y + dz * t2z;
                float q = (pu * pu) / (st1 * st1) + (pv * pv) / (st2 * st2);
                maxQ = std::max(maxQ, q);
            }
            float coverScale = std::sqrt(maxQ) * 1.025f;
            st1 = std::max(st1 * coverScale, 1.5e-4f);
            st2 = std::max(st2 * coverScale, 1.5e-4f);

            // Average all 3 vertex colors for accurate triangle albedo parity
            float c0[3], c1[3], c2[3];
            unpackRGB9E5Cpu(v0.colPacked, c0);
            unpackRGB9E5Cpu(v1.colPacked, c1);
            unpackRGB9E5Cpu(v2.colPacked, c2);
            uint32_t avgCol = packRGB9E5(
                (c0[0] + c1[0] + c2[0]) * (1.0f / 3.0f),
                (c0[1] + c1[1] + c2[1]) * (1.0f / 3.0f),
                (c0[2] + c1[2] + c2[2]) * (1.0f / 3.0f)
            );

            MicroPacket pk{};
            pk.p[0] = cx; pk.p[1] = cy; pk.p[2] = cz;
            pk.framePacked = packMicroFrame(nx, ny, nz, tx, ty, tz);
            pk.axesHalf = static_cast<uint32_t>(floatToHalf(st1)) | (static_cast<uint32_t>(floatToHalf(st2)) << 16u);
            pk.colPacked = avgCol;
            sc.packets.push_back(pk);
        };

        uint32_t stride = nu + 1u;
        for (uint32_t j = 0; j < nv; j++) {
            for (uint32_t i = 0; i < nu; i++) {
                uint32_t i00 = baseVert + j * stride + i;
                uint32_t i10 = i00 + 1u;
                uint32_t i01 = i00 + stride;
                uint32_t i11 = i01 + 1u;
                if (!flipWinding) {
                    emitTriAndPkt(i00, i10, i11);
                    emitTriAndPkt(i00, i11, i01);
                } else {
                    emitTriAndPkt(i00, i11, i10);
                    emitTriAndPkt(i00, i01, i11);
                }
            }
        }
    }

    sc.nVerts = static_cast<uint32_t>(sc.verts.size());
    sc.nTris = static_cast<uint32_t>(sc.indices.size() / 3u);
    return sc;
}
