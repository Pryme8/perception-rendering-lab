#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../dxr_bench/sponza_loader.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")

using Microsoft::WRL::ComPtr;

#define HR_CHECK(expr) do { \
    HRESULT _hr = (expr); \
    if (FAILED(_hr)) { \
        fprintf(stderr, "FATAL HRESULT 0x%08X at %s:%d: %s\n", (unsigned)_hr, __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

// ============================================================ Constant Buffer (512B, Matches shaders.hlsl b0)
struct alignas(256) WaveCB {
    float vp[16];
    float camPos_tanX[4];
    float camRight_tanY[4];
    float camUp_near[4];
    float camFwd_far[4];
    float view_dims[4];
    float wave_cfg[4];
    float test_cfg[4];
    float opt_cfg[4];
    float sunDir_int[4];
    float sunCol_bias[4];
    float shOrigin_halfE[4];
    float shRight_dSpan[4];
    float shUp_shRes[4];
    float shFwd_flags[4];
    float env_cfg[4];
    uint32_t dims_u[4];
    uint32_t counts_u[4];
    float pkt32_cfg[4];
};
static_assert(sizeof(WaveCB) == 512, "WaveCB expected 512 bytes");

// ============================================================ Compact GPU Structs (Rows 2, 3, 4)
struct WavePkt32 {
    float pos[3];
    uint32_t n_t1;
    uint32_t st_sn;
    uint32_t clipA;
    uint32_t clipB;
    uint32_t amp_fl_col;
};
static_assert(sizeof(WavePkt32) == 32, "WavePkt32 must be exactly 32 bytes");

struct WaveShade32 {
    uint16_t tu_uMin[4];
    uint16_t tv_vMin[4];
    uint16_t uMax_vMax[2];
    uint32_t u0v0_u16;
    uint16_t tint_layer[4];
};
static_assert(sizeof(WaveShade32) == 32, "WaveShade32 must be exactly 32 bytes");

struct TileBandInfo {
    float minT;
    float maxT;
    float invSpan32;
    uint32_t depthMask;
};
static_assert(sizeof(TileBandInfo) == 16, "TileBandInfo must be 16 bytes");

// ============================================================ Helpers
static std::vector<uint8_t> readBinaryFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "FATAL: cannot open DXIL file: %s\n", path.c_str());
        std::exit(1);
    }
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> data(sz);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz));
    return data;
}

static uint64_t alignUp(uint64_t val, uint64_t align) {
    return (val + align - 1ull) & ~(align - 1ull);
}

// IEEE-754 float32 -> float16 conversion (round-to-nearest-even)
static uint16_t f32ToF16(float val) {
    uint32_t x;
    std::memcpy(&x, &val, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp finite max 65504
    }
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13);
    return static_cast<uint16_t>(h);
}

static uint32_t expandBits10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

static uint32_t morton3D_10(uint32_t x, uint32_t y, uint32_t z) {
    return (expandBits10(x) << 2) | (expandBits10(y) << 1) | expandBits10(z);
}

static void encodeOctN(float nx, float ny, float nz, uint32_t maxQ, uint32_t& qx, uint32_t& qy) {
    float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
    if (l1 < 1e-12f) { nx = 0.0f; ny = 1.0f; nz = 0.0f; l1 = 1.0f; }
    float ox = nx / l1, oy = ny / l1;
    if (nz < 0.0f) {
        float tx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx; oy = ty;
    }
    int ix = static_cast<int>(std::lround((ox * 0.5f + 0.5f) * static_cast<float>(maxQ)));
    int iy = static_cast<int>(std::lround((oy * 0.5f + 0.5f) * static_cast<float>(maxQ)));
    qx = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(maxQ), ix)));
    qy = static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(maxQ), iy)));
}

static void decodeOctN(uint32_t qx, uint32_t qy, uint32_t maxQ, float out[3]) {
    float ox = static_cast<float>(qx) * (2.0f / static_cast<float>(maxQ)) - 1.0f;
    float oy = static_cast<float>(qy) * (2.0f / static_cast<float>(maxQ)) - 1.0f;
    float nz = 1.0f - std::fabs(ox) - std::fabs(oy);
    float t = std::max(-nz, 0.0f);
    float nx = ox + (ox >= 0.0f ? -t : t);
    float ny = oy + (oy >= 0.0f ? -t : t);
    float invL = 1.0f / std::max(std::sqrt(nx * nx + ny * ny + nz * nz), 1e-12f);
    out[0] = nx * invL; out[1] = ny * invL; out[2] = nz * invL;
}

static void buildOrthonormalBasisCpu(const float n[3], float b1[3], float b2[3]) {
    float s = (n[2] >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n[2]);
    float b = n[0] * n[1] * a;
    b1[0] = 1.0f + s * n[0] * n[0] * a; b1[1] = s * b; b1[2] = -s * n[0];
    b2[0] = b; b2[1] = s + n[1] * n[1] * a; b2[2] = -n[1];
}

// ============================================================ Stats Helpers
struct StatsSummary {
    double median = 0.0;
    double mean = 0.0;
    double p10 = 0.0;
    double p90 = 0.0;
    double roundSpread = 0.0;
    double roundMed[3] = { 0.0, 0.0, 0.0 };
};

static double calcMedian(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static StatsSummary summarizeRounds(const std::vector<double> rounds[3]) {
    StatsSummary s{};
    std::vector<double> all;
    for (int r = 0; r < 3; r++) {
        s.roundMed[r] = calcMedian(rounds[r]);
        all.insert(all.end(), rounds[r].begin(), rounds[r].end());
    }
    double rMin = std::min(s.roundMed[0], std::min(s.roundMed[1], s.roundMed[2]));
    double rMax = std::max(s.roundMed[0], std::max(s.roundMed[1], s.roundMed[2]));
    s.roundSpread = rMax - rMin;
    if (!all.empty()) {
        std::sort(all.begin(), all.end());
        s.median = calcMedian(all);
        s.mean = std::accumulate(all.begin(), all.end(), 0.0) / static_cast<double>(all.size());
        s.p10 = all[static_cast<size_t>(0.10 * (all.size() - 1))];
        s.p90 = all[static_cast<size_t>(0.90 * (all.size() - 1))];
    }
    return s;
}

static void writeStatsJson(std::ostream& os, const StatsSummary& s) {
    os << std::fixed << std::setprecision(5)
       << "{\"medianMs\":" << s.median
       << ",\"meanMs\":" << s.mean
       << ",\"p10Ms\":" << s.p10
       << ",\"p90Ms\":" << s.p90
       << ",\"roundSpreadMs\":" << s.roundSpread
       << ",\"roundMediansMs\":[" << s.roundMed[0] << "," << s.roundMed[1] << "," << s.roundMed[2] << "]}";
}

// ============================================================ Camera & CB Setup
struct CameraPreset {
    const char* name;
    float pos[3];
    float yaw, pitch;
};

static void fillWaveCB(WaveCB& cb, const CameraPreset& cam, uint32_t W, uint32_t H,
                       const WavePktFileHeader& hdr, uint32_t maxRefs, float nearOverride,
                       const float pkt32Cfg[4]) {
    float cp = std::cos(cam.pitch), sp = std::sin(cam.pitch);
    float cy = std::cos(cam.yaw), sy = std::sin(cam.yaw);
    float fwd[3] = { cp * cy, sp, cp * sy };
    float right[3] = { -sy, 0.0f, cy };
    float up[3] = {
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0]
    };
    const float fovY = 1.02f, triNear = 0.08f, farP = hdr.farP;
    const float aspect = static_cast<float>(W) / static_cast<float>(H);
    const float tanY = std::tan(fovY * 0.5f);
    const float tanX = tanY * aspect;
    const float f = 1.0f / tanY;

    const float rx = -(right[0] * cam.pos[0] + right[1] * cam.pos[1] + right[2] * cam.pos[2]);
    const float uy = -(up[0] * cam.pos[0] + up[1] * cam.pos[1] + up[2] * cam.pos[2]);
    const float zz = -(fwd[0] * cam.pos[0] + fwd[1] * cam.pos[1] + fwd[2] * cam.pos[2]);
    const float a = farP / (farP - triNear), b = -(farP * triNear) / (farP - triNear);

    float vpCol[16] = {
        right[0] * f / aspect, up[0] * f, fwd[0] * a, fwd[0],
        right[1] * f / aspect, up[1] * f, fwd[1] * a, fwd[1],
        right[2] * f / aspect, up[2] * f, fwd[2] * a, fwd[2],
        rx * f / aspect,       uy * f,    zz * a + b, zz
    };
    std::memcpy(cb.vp, vpCol, sizeof(vpCol));

    const uint32_t tx16 = (W + 15u) / 16u;
    const uint32_t ty16 = (H + 15u) / 16u;

    cb.camPos_tanX[0] = cam.pos[0]; cb.camPos_tanX[1] = cam.pos[1]; cb.camPos_tanX[2] = cam.pos[2]; cb.camPos_tanX[3] = tanX;
    cb.camRight_tanY[0] = right[0]; cb.camRight_tanY[1] = right[1]; cb.camRight_tanY[2] = right[2]; cb.camRight_tanY[3] = tanY;
    cb.camUp_near[0] = up[0]; cb.camUp_near[1] = up[1]; cb.camUp_near[2] = up[2]; cb.camUp_near[3] = nearOverride;
    cb.camFwd_far[0] = fwd[0]; cb.camFwd_far[1] = fwd[1]; cb.camFwd_far[2] = fwd[2]; cb.camFwd_far[3] = farP;

    cb.view_dims[0] = static_cast<float>(W); cb.view_dims[1] = static_cast<float>(H);
    cb.view_dims[2] = static_cast<float>(tx16); cb.view_dims[3] = static_cast<float>(ty16);
    cb.wave_cfg[0] = hdr.K; cb.wave_cfg[1] = 0.0f; cb.wave_cfg[2] = hdr.footMul; cb.wave_cfg[3] = hdr.discMul;
    cb.test_cfg[0] = hdr.thr; cb.test_cfg[1] = hdr.graze; cb.test_cfg[2] = hdr.agree; cb.test_cfg[3] = hdr.steep;
    cb.opt_cfg[0] = static_cast<float>(hdr.nPkts); cb.opt_cfg[1] = static_cast<float>(maxRefs);
    cb.opt_cfg[2] = hdr.gateCos; cb.opt_cfg[3] = 1.0f;

    const float elev = 62.0f * 3.14159265f / 180.0f;
    const float azim = 28.0f * 3.14159265f / 180.0f;
    float sunDir[3] = { std::cos(elev) * std::sin(azim), std::sin(elev), std::cos(elev) * std::cos(azim) };
    float shFwd[3] = { -sunDir[0], -sunDir[1], -sunDir[2] };
    float upRef[3] = { 0.0f, 1.0f, 0.0f };
    float srx = upRef[1] * shFwd[2] - upRef[2] * shFwd[1];
    float sry = upRef[2] * shFwd[0] - upRef[0] * shFwd[2];
    float srz = upRef[0] * shFwd[1] - upRef[1] * shFwd[0];
    float srl = std::sqrt(srx * srx + sry * sry + srz * srz);
    float shRight[3] = { srx / srl, sry / srl, srz / srl };
    float shUp[3] = {
        shFwd[1] * shRight[2] - shFwd[2] * shRight[1],
        shFwd[2] * shRight[0] - shFwd[0] * shRight[2],
        shFwd[0] * shRight[1] - shFwd[1] * shRight[0]
    };

    cb.sunDir_int[0] = sunDir[0]; cb.sunDir_int[1] = sunDir[1]; cb.sunDir_int[2] = sunDir[2]; cb.sunDir_int[3] = 4.2f;
    cb.sunCol_bias[0] = 1.0f; cb.sunCol_bias[1] = 0.91f; cb.sunCol_bias[2] = 0.76f; cb.sunCol_bias[3] = 0.0022f;
    cb.shOrigin_halfE[0] = hdr.shOrigin[0]; cb.shOrigin_halfE[1] = hdr.shOrigin[1]; cb.shOrigin_halfE[2] = hdr.shOrigin[2]; cb.shOrigin_halfE[3] = hdr.shHalfExtent;
    cb.shRight_dSpan[0] = shRight[0]; cb.shRight_dSpan[1] = shRight[1]; cb.shRight_dSpan[2] = shRight[2]; cb.shRight_dSpan[3] = hdr.shDepthSpan;
    cb.shUp_shRes[0] = shUp[0]; cb.shUp_shRes[1] = shUp[1]; cb.shUp_shRes[2] = shUp[2]; cb.shUp_shRes[3] = 2048.0f;
    float fixFlags = ((hdr.flags & 2u) != 0u ? 2.0f : 0.0f) + ((hdr.flags & 8u) != 0u ? 4.0f : 0.0f);
    cb.shFwd_flags[0] = shFwd[0]; cb.shFwd_flags[1] = shFwd[1]; cb.shFwd_flags[2] = shFwd[2]; cb.shFwd_flags[3] = fixFlags;
    cb.env_cfg[0] = 1.15f;
    cb.env_cfg[1] = 1.0f;
    cb.env_cfg[2] = 512.0f * 2.0f * tanY / static_cast<float>(H);
    cb.env_cfg[3] = 0.0f;

    cb.dims_u[0] = W; cb.dims_u[1] = H; cb.dims_u[2] = tx16; cb.dims_u[3] = ty16;
    cb.counts_u[0] = hdr.nPkts; cb.counts_u[1] = maxRefs; cb.counts_u[2] = tx16; cb.counts_u[3] = ty16;
    cb.pkt32_cfg[0] = pkt32Cfg[0]; cb.pkt32_cfg[1] = pkt32Cfg[1];
    cb.pkt32_cfg[2] = pkt32Cfg[2]; cb.pkt32_cfg[3] = pkt32Cfg[3];
}

// ============================================================ DX12 Context
struct Dx12Ctx {
    ComPtr<IDXGIFactory6> factory;
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 adapterDesc{};
    std::string gpuName;
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList4> cmd;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceVal = 0;
    uint64_t tsFreq = 1;

    ComPtr<ID3D12QueryHeap> tsHeap;
    ComPtr<ID3D12Resource> tsReadback;
    static constexpr uint32_t MAX_TS = 2048;

    ComPtr<ID3D12DescriptorHeap> srvHeap;
    ComPtr<ID3D12DescriptorHeap> rtvHeap;
    ComPtr<ID3D12DescriptorHeap> dsvHeap;
    UINT srvInc = 0, rtvInc = 0, dsvInc = 0;

    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12CommandSignature> dispatchIndirectSig;

    ComPtr<ID3D12Resource> cbUpload;
    uint8_t* cbMapped = nullptr;
    uint64_t cbCursor = 0;
    static constexpr uint64_t CB_POOL_SIZE = 4ull * 1024ull * 1024ull;

    bool hasSM66 = false;
    bool hasAtomicInt64 = false;
    uint32_t waveLaneMin = 32;

    bool debugEnabled = false;
    uint32_t debugErrorCount = 0;
    uint32_t debugWarnCount = 0;
    ComPtr<ID3D12InfoQueue> infoQueue;

    void flushDebugMessages() {
        if (!infoQueue) return;
        UINT64 n = infoQueue->GetNumStoredMessages();
        for (UINT64 i = 0; i < n; i++) {
            SIZE_T len = 0;
            infoQueue->GetMessage(i, nullptr, &len);
            std::vector<uint8_t> buf(len);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            if (SUCCEEDED(infoQueue->GetMessage(i, msg, &len))) {
                if (msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR) {
                    debugErrorCount++;
                    fprintf(stderr, "[D3D12 ERROR #%u] %s\n", debugErrorCount, msg->pDescription);
                } else if (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING) {
                    debugWarnCount++;
                    fprintf(stderr, "[D3D12 WARN  #%u] %s\n", debugWarnCount, msg->pDescription);
                }
            }
        }
        infoQueue->ClearStoredMessages();
    }

    void init(bool enableDebug) {
        debugEnabled = enableDebug;
        if (enableDebug) {
            ComPtr<ID3D12Debug> dbg;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
                dbg->EnableDebugLayer();
                printf("DX12 Debug Layer ENABLED.\n");
            }
        }
        HR_CHECK(CreateDXGIFactory2(enableDebug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&factory)));
        ComPtr<IDXGIAdapter1> cand;
        for (UINT i = 0; factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&cand)) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 d{};
            cand->GetDesc1(&d);
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            if (SUCCEEDED(D3D12CreateDevice(cand.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device)))) {
                adapter = cand;
                adapterDesc = d;
                break;
            }
        }
        if (!device) {
            fprintf(stderr, "FATAL: No DX12 FL 12.1 GPU found.\n");
            std::exit(1);
        }
        if (enableDebug) device->QueryInterface(IID_PPV_ARGS(&infoQueue));

        char nameBuf[256] = {};
        WideCharToMultiByte(CP_UTF8, 0, adapterDesc.Description, -1, nameBuf, sizeof(nameBuf), nullptr, nullptr);
        gpuName = nameBuf;

        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)));
        hasSM66 = (sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6);

        D3D12_FEATURE_DATA_D3D12_OPTIONS9 opt9{};
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &opt9, sizeof(opt9)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)));
        hasAtomicInt64 = (opt9.AtomicInt64OnTypedResourceSupported != FALSE) || (opt1.Int64ShaderOps != FALSE);
        waveLaneMin = opt1.WaveLaneCountMin;

        if (!hasSM66) {
            fprintf(stderr, "FATAL: GPU lacks SM 6.6\n");
            std::exit(1);
        }

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        HR_CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
        HR_CHECK(queue->GetTimestampFrequency(&tsFreq));

        HR_CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
        HR_CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd)));
        HR_CHECK(cmd->Close());

        HR_CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        fenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);

        D3D12_QUERY_HEAP_DESC thd{};
        thd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        thd.Count = MAX_TS;
        HR_CHECK(device->CreateQueryHeap(&thd, IID_PPV_ARGS(&tsHeap)));
        tsReadback = createBuffer(MAX_TS * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        D3D12_DESCRIPTOR_HEAP_DESC shd{};
        shd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        shd.NumDescriptors = 256;
        shd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        HR_CHECK(device->CreateDescriptorHeap(&shd, IID_PPV_ARGS(&srvHeap)));
        srvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        D3D12_DESCRIPTOR_HEAP_DESC rhd{};
        rhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        rhd.NumDescriptors = 8;
        HR_CHECK(device->CreateDescriptorHeap(&rhd, IID_PPV_ARGS(&rtvHeap)));
        rtvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

        D3D12_DESCRIPTOR_HEAP_DESC dhd{};
        dhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        dhd.NumDescriptors = 8;
        HR_CHECK(device->CreateDescriptorHeap(&dhd, IID_PPV_ARGS(&dsvHeap)));
        dsvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

        // Root Signature: b0 (CBV), SRV t0..t17 (18), UAV u0..u17 (18), static samplers s0, s1
        D3D12_DESCRIPTOR_RANGE srvRange{};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 18;
        srvRange.BaseShaderRegister = 0;

        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 18;
        uavRange.BaseShaderRegister = 0;

        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor.ShaderRegister = 0;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 1;
        params[1].DescriptorTable.pDescriptorRanges = &srvRange;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable.NumDescriptorRanges = 1;
        params[2].DescriptorTable.pDescriptorRanges = &uavRange;
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_STATIC_SAMPLER_DESC smps[2]{};
        smps[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        smps[0].AddressU = smps[0].AddressV = smps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        smps[0].MaxLOD = D3D12_FLOAT32_MAX;
        smps[0].ShaderRegister = 0;
        smps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        smps[1].Filter = D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
        smps[1].AddressU = smps[1].AddressV = smps[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        smps[1].ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        smps[1].MaxLOD = D3D12_FLOAT32_MAX;
        smps[1].ShaderRegister = 1;
        smps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsd{};
        rsd.NumParameters = 3;
        rsd.pParameters = params;
        rsd.NumStaticSamplers = 2;
        rsd.pStaticSamplers = smps;
        rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
        if (FAILED(hr)) {
            if (errBlob) fprintf(stderr, "RootSig err: %s\n", (const char*)errBlob->GetBufferPointer());
            HR_CHECK(hr);
        }
        HR_CHECK(device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rootSig)));

        D3D12_INDIRECT_ARGUMENT_DESC argDesc{};
        argDesc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC csd{};
        csd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        csd.NumArgumentDescs = 1;
        csd.pArgumentDescs = &argDesc;
        HR_CHECK(device->CreateCommandSignature(&csd, nullptr, IID_PPV_ARGS(&dispatchIndirectSig)));

        cbUpload = createBuffer(CB_POOL_SIZE, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(cbUpload->Map(0, &rr, reinterpret_cast<void**>(&cbMapped)));
    }

    ComPtr<ID3D12Resource> createBuffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = std::max<uint64_t>(size, 256ull);
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;

        D3D12_RESOURCE_STATES createState = initState;
        bool needTransition = false;
        if (heap == D3D12_HEAP_TYPE_DEFAULT) {
            createState = D3D12_RESOURCE_STATE_COMMON;
            if (initState != D3D12_RESOURCE_STATE_COMMON && initState != D3D12_RESOURCE_STATE_COPY_DEST) {
                needTransition = true;
            }
        }
        ComPtr<ID3D12Resource> buf;
        HR_CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, createState, nullptr, IID_PPV_ARGS(&buf)));
        if (needTransition) {
            resetCmd();
            transition(buf.Get(), D3D12_RESOURCE_STATE_COMMON, initState);
            execAndWait();
        }
        return buf;
    }

    template<typename T>
    D3D12_GPU_VIRTUAL_ADDRESS allocCB(const T& cb) {
        uint64_t off = alignUp(cbCursor, 256ull);
        if (off + sizeof(T) > CB_POOL_SIZE) {
            fprintf(stderr, "FATAL: CB upload pool overflow!\n");
            std::exit(1);
        }
        std::memcpy(cbMapped + off, &cb, sizeof(T));
        cbCursor = off + sizeof(T);
        return cbUpload->GetGPUVirtualAddress() + off;
    }

    void resetCmd() {
        HR_CHECK(alloc->Reset());
        HR_CHECK(cmd->Reset(alloc.Get(), nullptr));
        ID3D12DescriptorHeap* heaps[] = { srvHeap.Get() };
        cmd->SetDescriptorHeaps(1, heaps);
    }

    void execAndWait() {
        HR_CHECK(cmd->Close());
        ID3D12CommandList* lists[] = { cmd.Get() };
        queue->ExecuteCommandLists(1, lists);
        fenceVal++;
        HR_CHECK(queue->Signal(fence.Get(), fenceVal));
        if (fence->GetCompletedValue() < fenceVal) {
            HR_CHECK(fence->SetEventOnCompletion(fenceVal, fenceEvent));
            WaitForSingleObject(fenceEvent, INFINITE);
        }
        cbCursor = 0;
        if (debugEnabled) flushDebugMessages();
    }

    void transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        if (before == after) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd->ResourceBarrier(1, &b);
    }

    void uavBarrier(ID3D12Resource* res = nullptr) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = res;
        cmd->ResourceBarrier(1, &b);
    }

    ComPtr<ID3D12Resource> uploadBufferData(const void* data, uint64_t bytes, D3D12_RESOURCE_STATES finalState, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
        auto dst = createBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, flags, D3D12_RESOURCE_STATE_COPY_DEST);
        auto stg = createBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(stg->Map(0, &rr, &p));
        std::memcpy(p, data, static_cast<size_t>(bytes));
        stg->Unmap(0, nullptr);

        resetCmd();
        cmd->CopyBufferRegion(dst.Get(), 0, stg.Get(), 0, bytes);
        transition(dst.Get(), D3D12_RESOURCE_STATE_COPY_DEST, finalState);
        execAndWait();
        return dst;
    }

    void readbackBuffer(ID3D12Resource* src, D3D12_RESOURCE_STATES curState, void* dstOut, uint64_t bytes) {
        auto rb = createBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        resetCmd();
        transition(src, curState, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd->CopyBufferRegion(rb.Get(), 0, src, 0, bytes);
        transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, curState);
        execAndWait();
        void* p = nullptr;
        D3D12_RANGE rr{ 0, static_cast<SIZE_T>(bytes) };
        HR_CHECK(rb->Map(0, &rr, &p));
        std::memcpy(dstOut, p, static_cast<size_t>(bytes));
        D3D12_RANGE wr{ 0, 0 };
        rb->Unmap(0, &wr);
    }

    void readbackTexture2D(ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t W, uint32_t H, uint32_t bpp, D3D12_RESOURCE_STATES curState, std::vector<uint8_t>& outTight) {
        uint64_t rowPitch = alignUp(static_cast<uint64_t>(W) * bpp, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        uint64_t totalBytes = rowPitch * H;
        auto rb = createBuffer(totalBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        resetCmd();
        transition(tex, curState, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dstLoc{};
        dstLoc.pResource = rb.Get();
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dstLoc.PlacedFootprint.Offset = 0;
        dstLoc.PlacedFootprint.Footprint.Format = fmt;
        dstLoc.PlacedFootprint.Footprint.Width = W;
        dstLoc.PlacedFootprint.Footprint.Height = H;
        dstLoc.PlacedFootprint.Footprint.Depth = 1;
        dstLoc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(rowPitch);

        D3D12_TEXTURE_COPY_LOCATION srcLoc{};
        srcLoc.pResource = tex;
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcLoc.SubresourceIndex = 0;
        cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
        transition(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, curState);
        execAndWait();

        outTight.resize(static_cast<size_t>(W) * H * bpp);
        uint8_t* p = nullptr;
        D3D12_RANGE rr{ 0, static_cast<SIZE_T>(totalBytes) };
        HR_CHECK(rb->Map(0, &rr, reinterpret_cast<void**>(&p)));
        for (uint32_t y = 0; y < H; y++) {
            std::memcpy(outTight.data() + static_cast<size_t>(y) * W * bpp, p + static_cast<size_t>(y) * rowPitch, static_cast<size_t>(W) * bpp);
        }
        D3D12_RANGE wr{ 0, 0 };
        rb->Unmap(0, &wr);
    }

    D3D12_CPU_DESCRIPTOR_HANDLE srvCpu(UINT idx) {
        auto h = srvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * srvInc;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE srvGpu(UINT idx) {
        auto h = srvHeap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<UINT64>(idx) * srvInc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE rtvCpu(UINT idx) {
        auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * rtvInc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dsvCpu(UINT idx) {
        auto h = dsvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * dsvInc;
        return h;
    }

    void createStructSRV(UINT idx, ID3D12Resource* res, UINT count, UINT stride) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = count;
        d.Buffer.StructureByteStride = stride;
        device->CreateShaderResourceView(res, &d, srvCpu(idx));
    }

    void createStructUAV(UINT idx, ID3D12Resource* res, UINT count, UINT stride) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = count;
        d.Buffer.StructureByteStride = stride;
        device->CreateUnorderedAccessView(res, nullptr, &d, srvCpu(idx));
    }

    void createNullBufSRV(UINT idx, UINT stride) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = 1;
        d.Buffer.StructureByteStride = stride;
        device->CreateShaderResourceView(nullptr, &d, srvCpu(idx));
    }

    void createNullBufUAV(UINT idx, UINT stride) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = 1;
        d.Buffer.StructureByteStride = stride;
        device->CreateUnorderedAccessView(nullptr, nullptr, &d, srvCpu(idx));
    }

    ComPtr<ID3D12PipelineState> createComputePSO(const std::string& dxilPath) {
        auto bin = readBinaryFile(dxilPath);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rootSig.Get();
        d.CS = { bin.data(), bin.size() };
        ComPtr<ID3D12PipelineState> pso;
        HR_CHECK(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)));
        return pso;
    }

    void readTimestamps(uint32_t count, std::vector<uint64_t>& outTicks) {
        outTicks.resize(count);
        uint64_t* p = nullptr;
        D3D12_RANGE rr{ 0, count * 8ull };
        HR_CHECK(tsReadback->Map(0, &rr, reinterpret_cast<void**>(&p)));
        std::memcpy(outTicks.data(), p, count * 8ull);
        D3D12_RANGE wr{ 0, 0 };
        tsReadback->Unmap(0, &wr);
    }

    double ticksToMs(uint64_t t0, uint64_t t1) const {
        if (t1 <= t0) return 0.0;
        return static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(tsFreq);
    }
};

// ============================================================ Morton + Planar-Interior Classifier + WavePkt32 Builder
struct MortonBuildResult {
    std::vector<WavePkt32> pkts32;
    std::vector<WaveShade32> shade32;
    float pkt32Cfg[4] = { 0.512f, 0.064f, -1.0f, 2.0f }; // stScale, snScale, clipDMin, clipDSpan
    uint32_t nPlanarInterior = 0;
    uint32_t nAlphaMasked = 0;
    uint32_t nDoubleSided = 0;
    uint32_t nZeroClip = 0;
    double buildMs = 0.0;
    double maxNormErrDeg = 0.0;
    double maxStErrMm = 0.0;
    double maxSnErrMm = 0.0;
    double maxClipNormErrDeg = 0.0;
    double maxClipDOffMm = 0.0;
};

static MortonBuildResult buildMortonWavePkt32(const WavePacketSet& ws, const SponzaScene& sc) {
    auto tStart = std::chrono::high_resolution_clock::now();
    MortonBuildResult res{};
    const uint32_t N = static_cast<uint32_t>(ws.pkts.size());

    // 1. Determine which texture layers have alpha masking (< 250 alpha or alphaMask tri flag)
    std::vector<uint8_t> texHasAlpha(sc.texs.size(), 0);
    for (size_t ti = 0; ti < sc.texs.size(); ti++) {
        const auto& px = sc.texs[ti].px;
        for (size_t k = 3; k < px.size(); k += 4) {
            if (px[k] < 250) { texHasAlpha[ti] = 1; break; }
        }
    }
    for (const auto& td : sc.triData) {
        if ((td.flags & 2u) != 0u && td.texLayer >= 0 && static_cast<size_t>(td.texLayer) < texHasAlpha.size()) {
            texHasAlpha[static_cast<size_t>(td.texLayer)] = 1;
        }
    }

    // 2. Scene bounding box & 3D Morton (4x4x4 brick) ordering
    float bMin[3] = { 1e9f, 1e9f, 1e9f }, bMax[3] = { -1e9f, -1e9f, -1e9f };
    for (uint32_t i = 0; i < N; i++) {
        for (int c = 0; c < 3; c++) {
            bMin[c] = std::min(bMin[c], ws.pkts[i].p_st[c]);
            bMax[c] = std::max(bMax[c], ws.pkts[i].p_st[c]);
        }
    }
    float invSpan[3];
    for (int c = 0; c < 3; c++) invSpan[c] = 1023.0f / std::max(bMax[c] - bMin[c], 1e-4f);

    // 3. Build uniform spatial hash grid (cell = 0.45 m) for fast load-time planar-interior classification
    const float cellSz = 0.45f;
    const float invCell = 1.0f / cellSz;
    auto cellKey = [&](int ix, int iy, int iz) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(ix + 4096) & 0xFFFFFu) << 40)
             | (static_cast<uint64_t>(static_cast<uint32_t>(iy + 4096) & 0xFFFFFu) << 20)
             |  static_cast<uint64_t>(static_cast<uint32_t>(iz + 4096) & 0xFFFFFu);
    };

    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    grid.reserve(N / 4);
    for (uint32_t i = 0; i < N; i++) {
        const auto& p = ws.pkts[i].p_st;
        int ix = static_cast<int>(std::floor(p[0] * invCell));
        int iy = static_cast<int>(std::floor(p[1] * invCell));
        int iz = static_cast<int>(std::floor(p[2] * invCell));
        grid[cellKey(ix, iy, iz)].push_back(i);
    }

    std::vector<uint8_t> isAlpha(N, 0);
    std::vector<uint8_t> isPlanar(N, 0);
    for (uint32_t i = 0; i < N; i++) {
        int lay = static_cast<int>(std::floor(ws.uvs[i].tx[0] + 0.5f));
        if (lay >= 0 && static_cast<size_t>(lay) < texHasAlpha.size() && texHasAlpha[static_cast<size_t>(lay)]) {
            isAlpha[i] = 1;
            res.nAlphaMasked++;
        }
    }

    for (uint32_t i = 0; i < N; i++) {
        const auto& pk = ws.pkts[i];
        const auto& uv = ws.uvs[i];
        bool ds = pk.col[3] > 0.5f;
        if (ds) res.nDoubleSided++;
        float la2 = pk.clipA[0] * pk.clipA[0] + pk.clipA[1] * pk.clipA[1] + pk.clipA[2] * pk.clipA[2];
        float lb2 = pk.clipB[0] * pk.clipB[0] + pk.clipB[1] * pk.clipB[1] + pk.clipB[2] * pk.clipB[2];
        bool hasClip = (la2 > 0.25f) || (lb2 > 0.25f);
        if (!hasClip) res.nZeroClip++;
        if (hasClip || ds || isAlpha[i]) continue;

        float px = pk.p_st[0], py = pk.p_st[1], pz = pk.p_st[2];
        float nx = pk.n_sn[0], ny = pk.n_sn[1], nz = pk.n_sn[2];
        float snI = pk.n_sn[3];
        float rad = 1.6f * std::max(pk.p_st[3], pk.t1_st2[3]);
        float searchRad2 = rad * rad;
        int layI = static_cast<int>(std::floor(uv.tx[0] + 0.5f));
        // Tangent-plane projected UV gradients (normal component does not affect flat coplanar planes!)
        float tuN = uv.tu[0] * nx + uv.tu[1] * ny + uv.tu[2] * nz;
        float tvN = uv.tv[0] * nx + uv.tv[1] * ny + uv.tv[2] * nz;
        float tuIx = uv.tu[0] - tuN * nx, tuIy = uv.tu[1] - tuN * ny, tuIz = uv.tu[2] - tuN * nz;
        float tvIx = uv.tv[0] - tvN * nx, tvIy = uv.tv[1] - tvN * ny, tvIz = uv.tv[2] - tvN * nz;
        float luI = std::sqrt(tuIx * tuIx + tuIy * tuIy + tuIz * tuIz);
        float lvI = std::sqrt(tvIx * tvIx + tvIy * tvIy + tvIz * tvIz);
        float uGradTol2 = std::pow(0.05f * std::max(1.0f, luI), 2.0f);
        float vGradTol2 = std::pow(0.05f * std::max(1.0f, lvI), 2.0f);

        int ix0 = static_cast<int>(std::floor((px - rad) * invCell));
        int ix1 = static_cast<int>(std::floor((px + rad) * invCell));
        int iy0 = static_cast<int>(std::floor((py - rad) * invCell));
        int iy1 = static_cast<int>(std::floor((py + rad) * invCell));
        int iz0 = static_cast<int>(std::floor((pz - rad) * invCell));
        int iz1 = static_cast<int>(std::floor((pz + rad) * invCell));

        bool ok = true;
        int nClose = 0;
        for (int iz = iz0; iz <= iz1 && ok; iz++) {
            for (int iy = iy0; iy <= iy1 && ok; iy++) {
                for (int ix = ix0; ix <= ix1 && ok; ix++) {
                    auto it = grid.find(cellKey(ix, iy, iz));
                    if (it == grid.end()) continue;
                    for (uint32_t j : it->second) {
                        if (j == i) continue;
                        const auto& qk = ws.pkts[j];
                        float dx = qk.p_st[0] - px;
                        float dy = qk.p_st[1] - py;
                        float dz = qk.p_st[2] - pz;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 > searchRad2) continue;
                        // Filter to same-surface wave contributors: evalWaveSumAt gates dot(wn, n0) >= 0.52
                        // and Gaussian normal weight exp(-dn^2/(2*sn^2)) vanishes past 4.5*sn!
                        float dnDot = nx * qk.n_sn[0] + ny * qk.n_sn[1] + nz * qk.n_sn[2];
                        float planeDist = std::fabs(dx * nx + dy * ny + dz * nz);
                        if (dnDot <= 0.52f || planeDist >= 4.5f * std::max(snI, qk.n_sn[3])) continue;
                        nClose++;
                        // 1. Strict normal consistency (> 0.996 -> < 5.1 deg)
                        if (dnDot <= 0.996f) { ok = false; break; }
                        // 2. Strict coplanarity (< 8 mm off plane)
                        if (planeDist >= 0.008f) { ok = false; break; }
                        // 3. Same material / texture layer, tint/albedo & non-alpha
                        const auto& quv = ws.uvs[j];
                        int layJ = static_cast<int>(std::floor(quv.tx[0] + 0.5f));
                        if (layJ != layI || isAlpha[j]) { ok = false; break; }
                        if (layI >= 0) {
                            if (std::fabs(quv.tx[1] - uv.tx[1]) > 0.03f ||
                                std::fabs(quv.tx[2] - uv.tx[2]) > 0.03f ||
                                std::fabs(quv.tx[3] - uv.tx[3]) > 0.03f) { ok = false; break; }
                        } else {
                            if (std::fabs(qk.col[0] - pk.col[0]) > 0.03f ||
                                std::fabs(qk.col[1] - pk.col[1]) > 0.03f ||
                                std::fabs(qk.col[2] - pk.col[2]) > 0.03f) { ok = false; break; }
                        }
                        // 4. Continuous tangent-plane UV mapping (no UV chart seam / flip)
                        float dux = quv.tu[0] - uv.tu[0], duy = quv.tu[1] - uv.tu[1], duz = quv.tu[2] - uv.tu[2];
                        float duN = dux * nx + duy * ny + duz * nz;
                        dux -= duN * nx; duy -= duN * ny; duz -= duN * nz;
                        float dvx = quv.tv[0] - uv.tv[0], dvy = quv.tv[1] - uv.tv[1], dvz = quv.tv[2] - uv.tv[2];
                        float dvN = dvx * nx + dvy * ny + dvz * nz;
                        dvx -= dvN * nx; dvy -= dvN * ny; dvz -= dvN * nz;
                        if (dux * dux + duy * duy + duz * duz > uGradTol2 ||
                            dvx * dvx + dvy * dvy + dvz * dvz > vGradTol2) {
                            ok = false; break;
                        }
                        float predU = uv.tu[3] + uv.tu[0] * dx + uv.tu[1] * dy + uv.tu[2] * dz;
                        float predV = uv.tv[3] + uv.tv[0] * dx + uv.tv[1] * dy + uv.tv[2] * dz;
                        float errU = predU - quv.tu[3]; errU -= std::round(errU);
                        float errV = predV - quv.tv[3]; errV -= std::round(errV);
                        if (std::fabs(errU) > 0.025f || std::fabs(errV) > 0.025f) {
                            ok = false; break;
                        }
                        float revU = quv.tu[3] - quv.tu[0] * dx - quv.tu[1] * dy - quv.tu[2] * dz;
                        float revV = quv.tv[3] - quv.tv[0] * dx - quv.tv[1] * dy - quv.tv[2] * dz;
                        float rErrU = revU - uv.tu[3]; rErrU -= std::round(rErrU);
                        float rErrV = revV - uv.tv[3]; rErrV -= std::round(rErrV);
                        if (std::fabs(rErrU) > 0.025f || std::fabs(rErrV) > 0.025f) {
                            ok = false; break;
                        }
                    }
                }
            }
        }
        if (ok && nClose >= 1) {
            isPlanar[i] = 1;
            res.nPlanarInterior++;
        }
    }

    // 4. Compute 30-bit 3D Morton (4x4x4 brick) sort keys
    struct SortItem { uint32_t key; uint32_t origIdx; };
    std::vector<SortItem> order(N);
    for (uint32_t i = 0; i < N; i++) {
        uint32_t gx = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>((ws.pkts[i].p_st[0] - bMin[0]) * invSpan[0]))));
        uint32_t gy = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>((ws.pkts[i].p_st[1] - bMin[1]) * invSpan[1]))));
        uint32_t gz = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>((ws.pkts[i].p_st[2] - bMin[2]) * invSpan[2]))));
        order[i] = { morton3D_10(gx, gy, gz), i };
    }
    std::sort(order.begin(), order.end(), [](const SortItem& a, const SortItem& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.origIdx < b.origIdx);
    });

    // 5. Compute tight per-scene quantization bounds for WavePkt32 (generalizes to any scene + 1.6-2.2x finer precision!)
    float maxSt = 1e-4f, maxSn = 1e-4f;
    float minClipR = 1e9f, maxClipR = -1e9f;
    for (uint32_t i = 0; i < N; i++) {
        const auto& pk = ws.pkts[i];
        maxSt = std::max(maxSt, std::max(pk.p_st[3], pk.t1_st2[3]));
        maxSn = std::max(maxSn, pk.n_sn[3]);
        auto checkClipRange = [&](const float c[4]) {
            float l2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
            if (l2 <= 0.25f) return;
            float la = std::sqrt(l2);
            float dLoc = (c[0] * pk.p_st[0] + c[1] * pk.p_st[1] + c[2] * pk.p_st[2] - c[3]) / la;
            float r = dLoc / std::max(2.0f * pk.p_st[3], 1e-6f);
            minClipR = std::min(minClipR, r);
            maxClipR = std::max(maxClipR, r);
        };
        checkClipRange(pk.clipA);
        checkClipRange(pk.clipB);
    }
    const float stScale = maxSt * 1.005f;
    const float snScale = maxSn * 1.005f;
    float clipDMin = -1.0f, clipDSpan = 2.0f;
    if (minClipR <= maxClipR) {
        float pad = std::max(0.01f, 0.01f * (maxClipR - minClipR));
        clipDMin = minClipR - pad;
        clipDSpan = std::max(0.05f, (maxClipR + pad) - clipDMin);
    }
    res.pkt32Cfg[0] = stScale;
    res.pkt32Cfg[1] = snScale;
    res.pkt32Cfg[2] = clipDMin;
    res.pkt32Cfg[3] = clipDSpan;

    // 6. Pack WavePkt32 (32B hot) + WaveShade32 (32B cold) in Morton order
    res.pkts32.resize(N);
    res.shade32.resize(N);

    auto packClip32 = [&](const float clip[4], const float pos[3], float st1) -> uint32_t {
        float l2 = clip[0] * clip[0] + clip[1] * clip[1] + clip[2] * clip[2];
        if (l2 <= 0.25f) return 0u;
        float la = std::sqrt(l2);
        float cnx = clip[0] / la, cny = clip[1] / la, cnz = clip[2] / la;
        uint32_t qx = 0, qy = 0;
        encodeOctN(cnx, cny, cnz, 1023u, qx, qy);
        float decC[3];
        decodeOctN(qx, qy, 1023u, decC);
        float dotC = std::max(-1.0f, std::min(1.0f, cnx * decC[0] + cny * decC[1] + cnz * decC[2]));
        res.maxClipNormErrDeg = std::max(res.maxClipNormErrDeg, static_cast<double>(std::acos(dotC) * 180.0f / 3.14159265f));

        float dLoc = (clip[0] * pos[0] + clip[1] * pos[1] + clip[2] * pos[2] - clip[3]) / la;
        float dNorm = dLoc / std::max(2.0f * st1, 1e-6f);
        float u01 = std::max(0.0f, std::min(1.0f, (dNorm - clipDMin) / clipDSpan));
        uint32_t qd = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>(std::lround(u01 * 1023.0f)))));
        float decDLoc = (clipDMin + static_cast<float>(qd) * (clipDSpan / 1023.0f)) * (2.0f * st1);
        res.maxClipDOffMm = std::max(res.maxClipDOffMm, std::fabs(static_cast<double>(decDLoc) - dLoc) * 1000.0);
        uint32_t isHard = (la > 1.5f) ? 1u : 0u;
        return (qx & 0x3FFu) | ((qy & 0x3FFu) << 10u) | ((qd & 0x3FFu) << 20u) | (1u << 30u) | (isHard << 31u);
    };

    for (uint32_t mi = 0; mi < N; mi++) {
        uint32_t si = order[mi].origIdx;
        const auto& pk = ws.pkts[si];
        const auto& uv = ws.uvs[si];

        WavePkt32 p32{};
        p32.pos[0] = pk.p_st[0];
        p32.pos[1] = pk.p_st[1];
        p32.pos[2] = pk.p_st[2];

        // Normal (Oct 11+11) + t1 angle (10b in [0, pi))
        uint32_t nxq = 0, nyq = 0;
        encodeOctN(pk.n_sn[0], pk.n_sn[1], pk.n_sn[2], 2047u, nxq, nyq);
        float decN[3];
        decodeOctN(nxq, nyq, 2047u, decN);
        float dotN = std::max(-1.0f, std::min(1.0f, pk.n_sn[0] * decN[0] + pk.n_sn[1] * decN[1] + pk.n_sn[2] * decN[2]));
        res.maxNormErrDeg = std::max(res.maxNormErrDeg, static_cast<double>(std::acos(dotN) * 180.0f / 3.14159265f));

        float b1[3], b2[3];
        buildOrthonormalBasisCpu(decN, b1, b2);
        float dt = pk.t1_st2[0] * decN[0] + pk.t1_st2[1] * decN[1] + pk.t1_st2[2] * decN[2];
        float tp[3] = { pk.t1_st2[0] - dt * decN[0], pk.t1_st2[1] - dt * decN[1], pk.t1_st2[2] - dt * decN[2] };
        float tpL = std::sqrt(tp[0] * tp[0] + tp[1] * tp[1] + tp[2] * tp[2]);
        if (tpL > 1e-8f) { tp[0] /= tpL; tp[1] /= tpL; tp[2] /= tpL; }
        else { tp[0] = b1[0]; tp[1] = b1[1]; tp[2] = b1[2]; }
        float phi = std::atan2(tp[0] * b2[0] + tp[1] * b2[1] + tp[2] * b2[2],
                               tp[0] * b1[0] + tp[1] * b1[1] + tp[2] * b1[2]);
        if (phi < 0.0f) phi += 3.1415926535f;
        if (phi >= 3.1415926535f) phi -= 3.1415926535f;
        uint32_t qPhi = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>(std::lround(phi * (1024.0f / 3.1415926535f))) & 1023)));
        p32.n_t1 = (nxq & 0x7FFu) | ((nyq & 0x7FFu) << 11u) | ((qPhi & 0x3FFu) << 22u);

        // st1 (11b), st2 (11b), sn (10b) using per-scene tight bounds
        uint32_t qSt1 = static_cast<uint32_t>(std::max(1, std::min(2047, static_cast<int>(std::lround(pk.p_st[3] * (2047.0f / stScale))))));
        uint32_t qSt2 = static_cast<uint32_t>(std::max(1, std::min(2047, static_cast<int>(std::lround(pk.t1_st2[3] * (2047.0f / stScale))))));
        uint32_t qSn  = static_cast<uint32_t>(std::max(1, std::min(1023, static_cast<int>(std::lround(pk.n_sn[3] * (1023.0f / snScale))))));
        p32.st_sn = (qSt1 & 0x7FFu) | ((qSt2 & 0x7FFu) << 11u) | ((qSn & 0x3FFu) << 22u);

        float decSt1 = static_cast<float>(qSt1) * (stScale / 2047.0f);
        float decSn  = static_cast<float>(qSn) * (snScale / 1023.0f);
        res.maxStErrMm = std::max(res.maxStErrMm, std::fabs(static_cast<double>(decSt1) - pk.p_st[3]) * 1000.0);
        res.maxSnErrMm = std::max(res.maxSnErrMm, std::fabs(static_cast<double>(decSn) - pk.n_sn[3]) * 1000.0);

        p32.clipA = packClip32(pk.clipA, pk.p_st, decSt1);
        p32.clipB = packClip32(pk.clipB, pk.p_st, decSt1);

        uint32_t qAmp = static_cast<uint32_t>(std::max(0, std::min(1023, static_cast<int>(std::lround(pk.attr[1] * 1023.0f)))));
        uint32_t fl = ((pk.col[3] > 0.5f) ? (1u << 10u) : 0u)
                    | (isPlanar[si] ? (1u << 11u) : 0u)
                    | (isAlpha[si]  ? (1u << 12u) : 0u);
        uint32_t r5 = static_cast<uint32_t>(std::max(0, std::min(31, static_cast<int>(std::lround(pk.col[0] * 31.0f)))));
        uint32_t g6 = static_cast<uint32_t>(std::max(0, std::min(63, static_cast<int>(std::lround(pk.col[1] * 63.0f)))));
        uint32_t b5 = static_cast<uint32_t>(std::max(0, std::min(31, static_cast<int>(std::lround(pk.col[2] * 31.0f)))));
        uint32_t rgb565 = r5 | (g6 << 5u) | (b5 << 11u);
        p32.amp_fl_col = (qAmp & 0x3FFu) | fl | (rgb565 << 16u);
        res.pkts32[mi] = p32;

        // Cold WaveShade32 (32B) with integer-shifted UV wrap preservation
        WaveShade32 sh{};
        float kU = std::floor(uv.tu[3]);
        float kV = std::floor(uv.tv[3]);
        float u0Frac = std::max(0.0f, std::min(1.0f, uv.tu[3] - kU));
        float v0Frac = std::max(0.0f, std::min(1.0f, uv.tv[3] - kV));
        sh.tu_uMin[0] = f32ToF16(uv.tu[0]);
        sh.tu_uMin[1] = f32ToF16(uv.tu[1]);
        sh.tu_uMin[2] = f32ToF16(uv.tu[2]);
        sh.tu_uMin[3] = f32ToF16(uv.uvLim[0] - kU);
        sh.tv_vMin[0] = f32ToF16(uv.tv[0]);
        sh.tv_vMin[1] = f32ToF16(uv.tv[1]);
        sh.tv_vMin[2] = f32ToF16(uv.tv[2]);
        sh.tv_vMin[3] = f32ToF16(uv.uvLim[1] - kV);
        sh.uMax_vMax[0] = f32ToF16(uv.uvLim[2] - kU);
        sh.uMax_vMax[1] = f32ToF16(uv.uvLim[3] - kV);
        uint32_t u0q = static_cast<uint32_t>(std::max(0, std::min(65535, static_cast<int>(std::lround(u0Frac * 65535.0f)))));
        uint32_t v0q = static_cast<uint32_t>(std::max(0, std::min(65535, static_cast<int>(std::lround(v0Frac * 65535.0f)))));
        sh.u0v0_u16 = (u0q & 0xFFFFu) | ((v0q & 0xFFFFu) << 16u);
        sh.tint_layer[0] = f32ToF16(uv.tx[1]);
        sh.tint_layer[1] = f32ToF16(uv.tx[2]);
        sh.tint_layer[2] = f32ToF16(uv.tx[3]);
        sh.tint_layer[3] = f32ToF16(uv.tx[0]);
        res.shade32[mi] = sh;
    }

    auto tEnd = std::chrono::high_resolution_clock::now();
    res.buildMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    return res;
}

// ============================================================ Scoring Helpers
struct RefAgreement {
    double within1cmPct = 0.0;
    double within1mmPct = 0.0;
    double hitDisagreePct = 0.0;
    double depthRmsM = 0.0;
    double rgbRmse = 0.0;
    double psnrDb = 0.0;
};

static RefAgreement compareAgainstWaveRef(
    const float* candT, const uint8_t* candRgba,
    const float* refT, const uint8_t* refRgba,
    size_t nPx
) {
    RefAgreement a{};
    uint64_t n1cm = 0, n1mm = 0, nDis = 0, nBoth = 0;
    double sqDepth = 0.0;
    double sqRgb = 0.0;
    for (size_t i = 0; i < nPx; i++) {
        bool cHit = (candT[i] < 79.5f);
        bool rHit = (refT[i] < 79.5f);
        if (!cHit && !rHit) {
            n1cm++; n1mm++;
        } else if (cHit && rHit) {
            double d = std::fabs(static_cast<double>(candT[i]) - static_cast<double>(refT[i]));
            if (d <= 0.01) n1cm++;
            if (d <= 0.001) n1mm++;
            sqDepth += d * d;
            nBoth++;
        } else {
            nDis++;
        }
        for (int ch = 0; ch < 3; ch++) {
            double dc = (static_cast<double>(candRgba[i * 4 + ch]) - static_cast<double>(refRgba[i * 4 + ch])) / 255.0;
            sqRgb += dc * dc;
        }
    }
    a.within1cmPct = 100.0 * static_cast<double>(n1cm) / static_cast<double>(nPx);
    a.within1mmPct = 100.0 * static_cast<double>(n1mm) / static_cast<double>(nPx);
    a.hitDisagreePct = 100.0 * static_cast<double>(nDis) / static_cast<double>(nPx);
    a.depthRmsM = std::sqrt(sqDepth / static_cast<double>(std::max<uint64_t>(1, nBoth)));
    a.rgbRmse = std::sqrt(sqRgb / static_cast<double>(nPx * 3));
    a.psnrDb = (a.rgbRmse > 1e-9) ? (20.0 * std::log10(1.0 / a.rgbRmse)) : 99.99;
    return a;
}

struct TriCompareScore {
    double matchPct = 0.0;
    double holePct = 0.0;
    double overhangPct = 0.0;
    double skyPct = 0.0;
    double depthRmsMatchedM = 0.0;
    double depthRmsMutM = 0.0;
    double gt10cmMutPct = 0.0;
    double gt10cmAllPct = 0.0;
};

static TriCompareScore scoreSponzaCompare(const float* pT, const float* triT, const uint8_t* triHit, size_t nPx) {
    TriCompareScore s{};
    uint64_t nMatch = 0, nHole = 0, nOver = 0, nSky = 0, nMut = 0, nGt10 = 0;
    double d2Match = 0.0, d2Mut = 0.0;
    for (size_t i = 0; i < nPx; i++) {
        bool tH = (triHit[i] != 0);
        bool pH = (pT[i] < 79.5f);
        if (tH && pH) {
            nMut++;
            double dd = static_cast<double>(pT[i]) - static_cast<double>(triT[i]);
            d2Mut += dd * dd;
            if (std::fabs(dd) > 0.10) nGt10++;
        }
        if (!tH && !pH) {
            nSky++;
        } else if (pH && (!tH || pT[i] < triT[i] * 0.99f)) {
            nOver++;
        } else if (tH && (!pH || pT[i] > triT[i] * 1.01f)) {
            nHole++;
        } else {
            nMatch++;
            double dd = static_cast<double>(pT[i]) - static_cast<double>(triT[i]);
            d2Match += dd * dd;
        }
    }
    s.matchPct = 100.0 * static_cast<double>(nMatch) / static_cast<double>(nPx);
    s.holePct = 100.0 * static_cast<double>(nHole) / static_cast<double>(nPx);
    s.overhangPct = 100.0 * static_cast<double>(nOver) / static_cast<double>(nPx);
    s.skyPct = 100.0 * static_cast<double>(nSky) / static_cast<double>(nPx);
    s.depthRmsMatchedM = std::sqrt(d2Match / static_cast<double>(std::max<uint64_t>(1, nMatch)));
    s.depthRmsMutM = std::sqrt(d2Mut / static_cast<double>(std::max<uint64_t>(1, nMut)));
    s.gt10cmMutPct = 100.0 * static_cast<double>(nGt10) / static_cast<double>(std::max<uint64_t>(1, nMut));
    s.gt10cmAllPct = 100.0 * static_cast<double>(nGt10) / static_cast<double>(nPx);
    return s;
}

// ============================================================ Main
int main(int argc, char** argv) {
    bool enableDebug = false;
    bool skipTimings = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--debug") == 0) enableDebug = true;
        if (std::strcmp(argv[i], "--gate-only") == 0) skipTimings = true;
    }

    HR_CHECK(CoInitializeEx(nullptr, COINIT_MULTITHREADED));

    // Resolve paths relative to executable directory
    char exePathBuf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exePathBuf, MAX_PATH);
    std::string baseDir = exePathBuf;
    size_t slash = baseDir.find_last_of("\\/");
    if (slash != std::string::npos) baseDir = baseDir.substr(0, slash + 1);

    const std::string dxilDir    = baseDir + "dxil/";
    const std::string dxrDir     = baseDir + "../dxr_bench/";
    const std::string sponzaDir  = baseDir + "../../thread/external/sponza/";
    const std::string waveBin    = dxrDir + "sponza_default_packets.bin";

    printf("=== Native DX12 wave_pkt Fast-Path Prototype ===\n");
    Dx12Ctx dx;
    dx.init(enableDebug);
    printf("GPU: %s (VRAM=%.2f GB, SM6.6=%d, Atomic64=%d, WaveMin=%u, tsFreq=%llu Hz)\n",
           dx.gpuName.c_str(),
           static_cast<double>(dx.adapterDesc.DedicatedVideoMemory) / (1024.0 * 1024.0 * 1024.0),
           dx.hasSM66, dx.hasAtomicInt64, dx.waveLaneMin, static_cast<unsigned long long>(dx.tsFreq));

    // 1. Load Khronos Sponza glTF + 347,305 exported browser wave packets
    SponzaScene sc;
    if (!loadSponzaGltf(sponzaDir, sc)) {
        fprintf(stderr, "FATAL: failed to load Sponza glTF at %s\n", sponzaDir.c_str());
        return 1;
    }
    printf("Loaded Sponza: %u triangles (%u opaque, %u alpha-mask), %zu textures (512^2)\n",
           sc.nOpaque + sc.nAlphaMask, sc.nOpaque, sc.nAlphaMask, sc.texs.size());

    WavePacketSet waveSet;
    if (!loadWavePacketsBin(waveBin, waveSet)) {
        fprintf(stderr, "FATAL: failed to load %s\n", waveBin.c_str());
        return 1;
    }
    const uint32_t nWavePkts = waveSet.hdr.nPkts;
    printf("Loaded exact exported packets: %u packets (K=%.3f, discMul=%.2f, footMul=%.2f, near=%.2f)\n",
           nWavePkts, waveSet.hdr.K, waveSet.hdr.discMul, waveSet.hdr.footMul, waveSet.hdr.nearP);

    // 2. Build 3D Morton (4x4x4 brick) WavePkt32 (32B) + WaveShade32 (32B) + Planar-Interior Flags
    auto morton = buildMortonWavePkt32(waveSet, sc);
    printf("Built Morton WavePkt32+WaveShade32 in %.1f ms: zeroClip=%u (%.1f%%), planarInterior=%u (%.1f%%), alphaMask=%u (%.1f%%), ds=%u\n",
           morton.buildMs,
           morton.nZeroClip, 100.0 * morton.nZeroClip / nWavePkts,
           morton.nPlanarInterior, 100.0 * morton.nPlanarInterior / nWavePkts,
           morton.nAlphaMasked, 100.0 * morton.nAlphaMasked / nWavePkts,
           morton.nDoubleSided);
    printf("  WavePkt32 quant precision: maxNormErr=%.3f deg, maxClipNormErr=%.3f deg, maxClipDOff=%.3f mm, maxStErr=%.3f mm, maxSnErr=%.3f mm\n",
           morton.maxNormErrDeg, morton.maxClipNormErrDeg, morton.maxClipDOffMm, morton.maxStErrMm, morton.maxSnErrMm);

    // 3. Upload 10-Mip Sponza Texture Array (512^2..1^2)
    const uint32_t numTex = static_cast<uint32_t>(sc.texs.size());
    const uint32_t ATLAS_MIPS = 10u;
    D3D12_HEAP_PROPERTIES defHeap{}; defHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> atlasMipTex;
    {
        D3D12_RESOURCE_DESC md{};
        md.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        md.Width = 512; md.Height = 512;
        md.DepthOrArraySize = static_cast<UINT16>(numTex);
        md.MipLevels = static_cast<UINT16>(ATLAS_MIPS);
        md.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        md.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &md, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&atlasMipTex)));

        struct MipFoot { uint64_t off; uint32_t w, h, rowPitch; };
        std::vector<MipFoot> foots(static_cast<size_t>(numTex) * ATLAS_MIPS);
        uint64_t totalUp = 0;
        for (uint32_t i = 0; i < numTex; i++) {
            uint32_t w = 512u, h = 512u;
            for (uint32_t lv = 0; lv < ATLAS_MIPS; lv++) {
                totalUp = alignUp(totalUp, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                uint32_t rp = static_cast<uint32_t>(alignUp(static_cast<uint64_t>(w) * 4ull, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
                foots[static_cast<size_t>(i) * ATLAS_MIPS + lv] = { totalUp, w, h, rp };
                totalUp += static_cast<uint64_t>(rp) * h;
                w = std::max(1u, w >> 1u);
                h = std::max(1u, h >> 1u);
            }
        }
        auto mipUpload = dx.createBuffer(totalUp, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* dst = nullptr;
        D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(mipUpload->Map(0, &rr, reinterpret_cast<void**>(&dst)));
        for (uint32_t i = 0; i < numTex; i++) {
            uint32_t w = 512u, h = 512u;
            std::vector<uint8_t> cur = sc.texs[i].px;
            for (uint32_t lv = 0; lv < ATLAS_MIPS; lv++) {
                const auto& mf = foots[static_cast<size_t>(i) * ATLAS_MIPS + lv];
                for (uint32_t y = 0; y < h; y++) {
                    std::memcpy(dst + mf.off + static_cast<uint64_t>(y) * mf.rowPitch, cur.data() + static_cast<size_t>(y) * w * 4u, static_cast<size_t>(w) * 4u);
                }
                if (lv + 1u < ATLAS_MIPS) {
                    uint32_t nw = std::max(1u, w >> 1u), nh = std::max(1u, h >> 1u);
                    std::vector<uint8_t> nxt(static_cast<size_t>(nw) * nh * 4u);
                    for (uint32_t y = 0; y < nh; y++) {
                        for (uint32_t x = 0; x < nw; x++) {
                            size_t o = (static_cast<size_t>(y) * nw + x) * 4u;
                            size_t a = (static_cast<size_t>(y * 2u) * w + x * 2u) * 4u;
                            size_t b = a + ((x * 2u + 1u < w) ? 4u : 0u);
                            size_t c = a + ((y * 2u + 1u < h) ? static_cast<size_t>(w) * 4u : 0u);
                            size_t d = c + ((x * 2u + 1u < w) ? 4u : 0u);
                            for (size_t ch = 0; ch < 4u; ch++) {
                                nxt[o + ch] = static_cast<uint8_t>((cur[a + ch] + cur[b + ch] + cur[c + ch] + cur[d + ch] + 2u) >> 2u);
                            }
                        }
                    }
                    cur.swap(nxt); w = nw; h = nh;
                }
            }
        }
        mipUpload->Unmap(0, nullptr);

        dx.resetCmd();
        for (uint32_t i = 0; i < numTex; i++) {
            for (uint32_t lv = 0; lv < ATLAS_MIPS; lv++) {
                const auto& mf = foots[static_cast<size_t>(i) * ATLAS_MIPS + lv];
                D3D12_TEXTURE_COPY_LOCATION dLoc{};
                dLoc.pResource = atlasMipTex.Get();
                dLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                dLoc.SubresourceIndex = lv + i * ATLAS_MIPS;
                D3D12_TEXTURE_COPY_LOCATION sLoc{};
                sLoc.pResource = mipUpload.Get();
                sLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                sLoc.PlacedFootprint.Offset = mf.off;
                sLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                sLoc.PlacedFootprint.Footprint.Width = mf.w;
                sLoc.PlacedFootprint.Footprint.Height = mf.h;
                sLoc.PlacedFootprint.Footprint.Depth = 1;
                sLoc.PlacedFootprint.Footprint.RowPitch = mf.rowPitch;
                dx.cmd->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, nullptr);
            }
        }
        dx.transition(atlasMipTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    }

    // 4. Upload Geometry & Packet Buffers
    auto triVb = dx.uploadBufferData(sc.vbo.data(), sc.vbo.size() * sizeof(TriVertex), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    D3D12_VERTEX_BUFFER_VIEW vbv{};
    vbv.BufferLocation = triVb->GetGPUVirtualAddress();
    vbv.SizeInBytes = static_cast<UINT>(sc.vbo.size() * sizeof(TriVertex));
    vbv.StrideInBytes = sizeof(TriVertex);

    auto wavePktsBuf   = dx.uploadBufferData(waveSet.pkts.data(), waveSet.pkts.size() * sizeof(WavePacketRaw), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto waveUvBuf     = dx.uploadBufferData(waveSet.uvs.data(),  waveSet.uvs.size()  * sizeof(WavePktUv),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto wavePkt32Buf  = dx.uploadBufferData(morton.pkts32.data(),  morton.pkts32.size()  * sizeof(WavePkt32),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto waveShade32Buf= dx.uploadBufferData(morton.shade32.data(), morton.shade32.size() * sizeof(WaveShade32), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Working buffers
    const uint32_t MAX_TILE_SLOTS = 65536u; // >= 120*68*8 (65280)
    const uint32_t MAX_TILES16 = 120u * 68u; // 8160 at 1080p
    const uint32_t MAX_TILE_REFS = 16000000u;

    auto waveEvalBuf    = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 48ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto waveClipBuf    = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 32ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto projBoundsBuf  = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileCountsBuf  = dx.createBuffer(static_cast<uint64_t>(MAX_TILE_SLOTS) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileOffsetsBuf = dx.createBuffer(static_cast<uint64_t>(MAX_TILE_SLOTS + 1u) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileCursorsBuf = dx.createBuffer(static_cast<uint64_t>(MAX_TILE_SLOTS) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tilePktsBuf    = dx.createBuffer(static_cast<uint64_t>(MAX_TILE_REFS) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto blockSumsBuf   = dx.createBuffer(512ull * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto visCountBuf    = dx.createBuffer(16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto statsBuf       = dx.createBuffer(64ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto tileBandBuf    = dx.createBuffer(static_cast<uint64_t>(MAX_TILES16) * sizeof(TileBandInfo), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileWaveMaskBuf= dx.createBuffer(static_cast<uint64_t>(MAX_TILES16) * 8ull * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto activeTilesBuf = dx.createBuffer(static_cast<uint64_t>(MAX_TILES16) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto largePktIdsBuf = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto largeBoundsBuf = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // 5. Shadow Map (2048^2 R32_TYPELESS / D32_FLOAT)
    ComPtr<ID3D12Resource> shadowMapTex;
    D3D12_RESOURCE_STATES shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    {
        D3D12_RESOURCE_DESC sd{};
        sd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        sd.Width = 2048; sd.Height = 2048;
        sd.DepthOrArraySize = 1; sd.MipLevels = 1;
        sd.Format = DXGI_FORMAT_R32_TYPELESS;
        sd.SampleDesc.Count = 1;
        sd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE cv{}; cv.Format = DXGI_FORMAT_D32_FLOAT; cv.DepthStencil.Depth = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &sd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv, IID_PPV_ARGS(&shadowMapTex)));
        D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT;
        dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dx.device->CreateDepthStencilView(shadowMapTex.Get(), &dsvd, dx.dsvCpu(0));
    }

    // 6. Per-Resolution Render Targets (1280x800 and 1920x1080)
    struct ResTargets {
        uint32_t W = 0, H = 0;
        UINT rtvIdx = 0, dsvIdx = 0;
        ComPtr<ID3D12Resource> outColor;
        ComPtr<ID3D12Resource> outDepth;
        ComPtr<ID3D12Resource> hwDepth;
        ComPtr<ID3D12Resource> visBuf;
    };
    auto createResTargets = [&](uint32_t W, uint32_t H, UINT rtvIdx, UINT dsvIdx) -> ResTargets {
        ResTargets rt{};
        rt.W = W; rt.H = H; rt.rtvIdx = rtvIdx; rt.dsvIdx = dsvIdx;
        {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = W; td.Height = H; td.DepthOrArraySize = 1; td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            D3D12_CLEAR_VALUE cv{}; cv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            cv.Color[0] = 0.25f; cv.Color[1] = 0.45f; cv.Color[2] = 0.78f; cv.Color[3] = 1.0f;
            HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &cv, IID_PPV_ARGS(&rt.outColor)));
            dx.device->CreateRenderTargetView(rt.outColor.Get(), nullptr, dx.rtvCpu(rtvIdx));
        }
        {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = W; td.Height = H; td.DepthOrArraySize = 1; td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R32_FLOAT; td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&rt.outDepth)));
        }
        {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = W; td.Height = H; td.DepthOrArraySize = 1; td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R32_TYPELESS; td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_CLEAR_VALUE cv{}; cv.Format = DXGI_FORMAT_D32_FLOAT; cv.DepthStencil.Depth = 1.0f;
            HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv, IID_PPV_ARGS(&rt.hwDepth)));
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvd{};
            dsvd.Format = DXGI_FORMAT_D32_FLOAT;
            dsvd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            dx.device->CreateDepthStencilView(rt.hwDepth.Get(), &dsvd, dx.dsvCpu(dsvIdx));
        }
        rt.visBuf = dx.createBuffer(static_cast<uint64_t>(W) * H * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        return rt;
    };

    ResTargets rt800  = createResTargets(1280, 800, 0, 1);
    ResTargets rt1080 = createResTargets(1920, 1080, 1, 2);

    // 7. Populate Descriptor Tables (800p: SRV 0..17, UAV 18..35; 1080p: SRV 36..53, UAV 54..71)
    auto bindResDescriptors = [&](const ResTargets& rt, UINT srvBase, UINT uavBase) {
        dx.createStructSRV(srvBase + 0,  wavePktsBuf.Get(),     nWavePkts, sizeof(WavePacketRaw));
        dx.createStructSRV(srvBase + 1,  waveUvBuf.Get(),       nWavePkts, sizeof(WavePktUv));
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2DArray.MipLevels = ATLAS_MIPS;
            d.Texture2DArray.ArraySize = numTex;
            dx.device->CreateShaderResourceView(atlasMipTex.Get(), &d, dx.srvCpu(srvBase + 2));
        }
        dx.createStructSRV(srvBase + 3,  waveEvalBuf.Get(),     nWavePkts, 48u);
        dx.createStructSRV(srvBase + 4,  waveClipBuf.Get(),     nWavePkts, 32u);
        dx.createStructSRV(srvBase + 5,  tileOffsetsBuf.Get(),  MAX_TILE_SLOTS + 1u, 4u);
        dx.createStructSRV(srvBase + 6,  tilePktsBuf.Get(),     MAX_TILE_REFS, 4u);
        dx.createStructSRV(srvBase + 7,  projBoundsBuf.Get(),   nWavePkts, 16u);
        dx.createStructSRV(srvBase + 8,  visCountBuf.Get(),     4u, 4u);
        dx.createStructSRV(srvBase + 9,  wavePkt32Buf.Get(),    nWavePkts, sizeof(WavePkt32));
        dx.createStructSRV(srvBase + 10, waveShade32Buf.Get(),  nWavePkts, sizeof(WaveShade32));
        dx.createStructSRV(srvBase + 11, rt.visBuf.Get(),       rt.W * rt.H, 8u);
        dx.createStructSRV(srvBase + 12, tileBandBuf.Get(),     MAX_TILES16, sizeof(TileBandInfo));
        dx.createStructSRV(srvBase + 13, largePktIdsBuf.Get(),  nWavePkts, 4u);
        dx.createStructSRV(srvBase + 14, tileWaveMaskBuf.Get(), MAX_TILES16 * 8u, 4u);
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R32_FLOAT;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2D.MipLevels = 1;
            dx.device->CreateShaderResourceView(shadowMapTex.Get(), &d, dx.srvCpu(srvBase + 15));
        }
        dx.createStructSRV(srvBase + 16, activeTilesBuf.Get(),  MAX_TILES16, 4u);
        dx.createStructSRV(srvBase + 17, largeBoundsBuf.Get(),  nWavePkts, 8u);

        dx.createStructUAV(uavBase + 0,  waveEvalBuf.Get(),     nWavePkts, 48u);
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dx.device->CreateUnorderedAccessView(rt.outColor.Get(), nullptr, &d, dx.srvCpu(uavBase + 1));
        }
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = DXGI_FORMAT_R32_FLOAT;
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dx.device->CreateUnorderedAccessView(rt.outDepth.Get(), nullptr, &d, dx.srvCpu(uavBase + 2));
        }
        dx.createStructUAV(uavBase + 3,  tileCountsBuf.Get(),   MAX_TILE_SLOTS, 4u);
        dx.createStructUAV(uavBase + 4,  tileOffsetsBuf.Get(),  MAX_TILE_SLOTS + 1u, 4u);
        dx.createStructUAV(uavBase + 5,  tileCursorsBuf.Get(),  MAX_TILE_SLOTS, 4u);
        dx.createStructUAV(uavBase + 6,  tilePktsBuf.Get(),     MAX_TILE_REFS, 4u);
        dx.createStructUAV(uavBase + 7,  blockSumsBuf.Get(),    512u, 4u);
        dx.createStructUAV(uavBase + 8,  projBoundsBuf.Get(),   nWavePkts, 16u);
        dx.createStructUAV(uavBase + 9,  visCountBuf.Get(),     4u, 4u);
        dx.createStructUAV(uavBase + 10, waveClipBuf.Get(),     nWavePkts, 32u);
        dx.createStructUAV(uavBase + 11, statsBuf.Get(),        16u, 4u);
        dx.createStructUAV(uavBase + 12, rt.visBuf.Get(),       rt.W * rt.H, 8u);
        dx.createStructUAV(uavBase + 13, tileBandBuf.Get(),     MAX_TILES16, sizeof(TileBandInfo));
        dx.createStructUAV(uavBase + 14, largePktIdsBuf.Get(),  nWavePkts, 4u);
        dx.createStructUAV(uavBase + 15, largeBoundsBuf.Get(),  nWavePkts, 8u);
        dx.createStructUAV(uavBase + 16, tileWaveMaskBuf.Get(), MAX_TILES16 * 8u, 4u);
        dx.createStructUAV(uavBase + 17, activeTilesBuf.Get(),  MAX_TILES16, 4u);
    };

    const UINT SRV_800 = 0, UAV_800 = 18, SRV_1080 = 36, UAV_1080 = 54;
    bindResDescriptors(rt800,  SRV_800,  UAV_800);
    bindResDescriptors(rt1080, SRV_1080, UAV_1080);

    // 8. Create Graphics & Compute PSOs
    D3D12_INPUT_ELEMENT_DESC triInput[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 40, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };

    auto makeGfxPso = [&](const std::string& vsFile, const std::string& psFile, bool hasInput, bool depthOnly, bool depthWrite, D3D12_COMPARISON_FUNC depthFunc) {
        auto vs = readBinaryFile(dxilDir + vsFile);
        std::vector<uint8_t> ps;
        if (!psFile.empty()) ps = readBinaryFile(dxilDir + psFile);
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vs.data(), vs.size() };
        if (!ps.empty()) d.PS = { ps.data(), ps.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        d.DepthStencilState.DepthFunc = depthFunc;
        if (hasInput) {
            d.InputLayout.pInputElementDescs = triInput;
            d.InputLayout.NumElements = _countof(triInput);
        }
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = depthOnly ? 0 : 1;
        if (!depthOnly) d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        ComPtr<ID3D12PipelineState> pso;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)));
        return pso;
    };

    auto psoTriShadowOpaque = makeGfxPso("vsTriShadow3.dxil", "",                       true,  true,  true,  D3D12_COMPARISON_FUNC_LESS);
    auto psoTriShadowAlpha  = makeGfxPso("vsTriShadow3.dxil", "psTriShadow3.dxil",      true,  true,  true,  D3D12_COMPARISON_FUNC_LESS);
    auto psoHwTriOpaque     = makeGfxPso("vsHwTriDirect.dxil","psHwTriDirectOpaque.dxil",true, false, true,  D3D12_COMPARISON_FUNC_LESS);
    auto psoHwTriAlpha      = makeGfxPso("vsHwTriDirect.dxil","psHwTriDirect.dxil",     true,  false, true,  D3D12_COMPARISON_FUNC_LESS);
    auto psoSkyDirect       = makeGfxPso("vsSkyDirect.dxil",  "psSkyDirect.dxil",       false, false, false, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    auto psoPktShadow       = makeGfxPso("vsPktShadow3.dxil",  "psPktShadow3.dxil",      false, true,  true,  D3D12_COMPARISON_FUNC_LESS);

    auto psoWaveClear           = dx.createComputePSO(dxilDir + "csWaveClear.dxil");
    auto psoWaveScanBlock       = dx.createComputePSO(dxilDir + "csWaveScanBlock.dxil");
    auto psoWaveScanTop         = dx.createComputePSO(dxilDir + "csWaveScanTop.dxil");
    auto psoWaveScanAdd         = dx.createComputePSO(dxilDir + "csWaveScanAdd.dxil");
    auto psoScan1Block          = dx.createComputePSO(dxilDir + "csScan1Block.dxil");
    auto psoScan1Top            = dx.createComputePSO(dxilDir + "csScan1Top.dxil");
    auto psoScan1Add            = dx.createComputePSO(dxilDir + "csScan1Add.dxil");
    auto psoWaveBin             = dx.createComputePSO(dxilDir + "csWaveBin.dxil");
    auto psoMorton32Bin         = dx.createComputePSO(dxilDir + "csMorton32Bin.dxil");
    auto psoWaveProject         = dx.createComputePSO(dxilDir + "csWaveProject.dxil");
    auto psoWaveResolve         = dx.createComputePSO(dxilDir + "csWaveResolve.dxil");
    auto psoMorton32Project     = dx.createComputePSO(dxilDir + "csMorton32Project.dxil");
    auto psoWaveResolveMorton32 = dx.createComputePSO(dxilDir + "csWaveResolveMorton32.dxil");
    auto psoPreClear            = dx.createComputePSO(dxilDir + "csPreClear.dxil");
    auto psoPreSplat            = dx.createComputePSO(dxilDir + "csPreSplat.dxil");
    auto psoPrePrepIndirect     = dx.createComputePSO(dxilDir + "csPrePrepIndirect.dxil");
    auto psoPreSplatLarge       = dx.createComputePSO(dxilDir + "csPreSplatLarge.dxil");
    auto psoTileDepthReduce     = dx.createComputePSO(dxilDir + "csTileDepthReduce.dxil");
    auto psoPlanarClassifyRed   = dx.createComputePSO(dxilDir + "csPlanarClassifyAndTileReduce.dxil");
    auto psoPrepActiveTilesInd  = dx.createComputePSO(dxilDir + "csPrepActiveTilesIndirect.dxil");
    auto psoPreBinCount         = dx.createComputePSO(dxilDir + "csPreBinCount.dxil");
    auto psoPreBinLargeCount    = dx.createComputePSO(dxilDir + "csPreBinLargeCount.dxil");
    auto psoPreBinScatter       = dx.createComputePSO(dxilDir + "csPreBinScatter.dxil");
    auto psoPreBinLargeScatter  = dx.createComputePSO(dxilDir + "csPreBinLargeScatter.dxil");
    auto psoWaveResolvePrebr    = dx.createComputePSO(dxilDir + "csWaveResolvePrebracket.dxil");

    // ============================================================ Frame Execution Lambdas (All 5 Rows)

    // Row 0: hw_tri_direct
    auto execHwTriDirect = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, int nFrames,
                               std::vector<double>* outSh, std::vector<double>* outRas, std::vector<double>* outTot) {
        const int CHUNK = 40;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            dx.transition(rt.outColor.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET);
            D3D12_VIEWPORT vpSh{ 0, 0, 2048, 2048, 0.0f, 1.0f };
            D3D12_RECT scSh{ 0, 0, 2048, 2048 };
            D3D12_VIEWPORT vpMain{ 0, 0, static_cast<float>(rt.W), static_cast<float>(rt.H), 0.0f, 1.0f };
            D3D12_RECT scMain{ 0, 0, static_cast<LONG>(rt.W), static_cast<LONG>(rt.H) };
            auto dsvSh = dx.dsvCpu(0);
            auto rtvMain = dx.rtvCpu(rt.rtvIdx);
            auto dsvMain = dx.dsvCpu(rt.dsvIdx);
            dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
            auto cbAddr = dx.allocCB(cb);
            dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
            dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            const float clearCol[4] = { 0.25f, 0.45f, 0.78f, 1.0f };

            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 3u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                dx.cmd->RSSetViewports(1, &vpSh);
                dx.cmd->RSSetScissorRects(1, &scSh);
                dx.cmd->ClearDepthStencilView(dsvSh, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                dx.cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvSh);
                dx.cmd->IASetVertexBuffers(0, 1, &vbv);
                dx.cmd->SetPipelineState(psoTriShadowOpaque.Get());
                dx.cmd->DrawInstanced(sc.nOpaque * 3u, 1, 0, 0);
                if (sc.nAlphaMask > 0u) {
                    dx.cmd->SetPipelineState(psoTriShadowAlpha.Get());
                    dx.cmd->DrawInstanced(sc.nAlphaMask * 3u, 1, sc.nOpaque * 3u, 0);
                }

                dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                dx.cmd->RSSetViewports(1, &vpMain);
                dx.cmd->RSSetScissorRects(1, &scMain);
                dx.cmd->OMSetRenderTargets(1, &rtvMain, FALSE, &dsvMain);
                dx.cmd->ClearRenderTargetView(rtvMain, clearCol, 0, nullptr);
                dx.cmd->ClearDepthStencilView(dsvMain, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                dx.cmd->IASetVertexBuffers(0, 1, &vbv);
                dx.cmd->SetPipelineState(psoHwTriOpaque.Get());
                dx.cmd->DrawInstanced(sc.nOpaque * 3u, 1, 0, 0);
                if (sc.nAlphaMask > 0u) {
                    dx.cmd->SetPipelineState(psoHwTriAlpha.Get());
                    dx.cmd->DrawInstanced(sc.nAlphaMask * 3u, 1, sc.nOpaque * 3u, 0);
                }
                dx.cmd->SetPipelineState(psoSkyDirect.Get());
                dx.cmd->DrawInstanced(3u, 1, 0, 0);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);
            }
            dx.transition(rt.outColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, curN * 3, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(curN * 3, ticks);
                for (int f = 0; f < curN; f++) {
                    double sh = dx.ticksToMs(ticks[f * 3 + 0], ticks[f * 3 + 1]);
                    double ra = dx.ticksToMs(ticks[f * 3 + 1], ticks[f * 3 + 2]);
                    outSh->push_back(sh); outRas->push_back(ra); outTot->push_back(sh + ra);
                }
            }
        }
    };

    // Helper: Shared 2048^2 Packet Shadow Map Pass (Identical on Rows 1, 2, 3, 4 for apples-to-apples primary+resolve comparison)
    auto recordPktShadowPass = [&](D3D12_GPU_VIRTUAL_ADDRESS cbAddr, UINT srvTbl) {
        D3D12_VIEWPORT vpSh{ 0, 0, 2048, 2048, 0.0f, 1.0f };
        D3D12_RECT scSh{ 0, 0, 2048, 2048 };
        auto dsvSh = dx.dsvCpu(0);
        dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
        dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
        dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->RSSetViewports(1, &vpSh);
        dx.cmd->RSSetScissorRects(1, &scSh);
        dx.cmd->ClearDepthStencilView(dsvSh, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        dx.cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvSh);
        dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        dx.cmd->SetPipelineState(psoPktShadow.Get());
        dx.cmd->DrawInstanced(6u, nWavePkts, 0, 0);
        dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    };

    // Row 1: wave_pkt_ref
    auto execWaveRef = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, UINT uavTbl, int nFrames,
                           std::vector<double>* outSh, std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
        const int CHUNK = 40;
        uint32_t totalSlots = cb.dims_u[2] * cb.dims_u[3] * 8u;
        uint32_t scanBlocks = (totalSlots + 1023u) / 1024u;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            auto cbAddr = dx.allocCB(cb);
            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 4u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                recordPktShadowPass(cbAddr, srvTbl);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));

                dx.cmd->SetPipelineState(psoWaveClear.Get());
                dx.cmd->Dispatch((totalSlots + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());

                dx.cmd->SetPipelineState(psoWaveProject.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(waveEvalBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(waveClipBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoWaveScanBlock.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());
                dx.uavBarrier(tileCursorsBuf.Get());

                dx.cmd->SetPipelineState(psoWaveScanTop.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());

                dx.cmd->SetPipelineState(psoWaveScanAdd.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(tileCursorsBuf.Get());
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoWaveBin.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);

                dx.cmd->SetPipelineState(psoWaveResolve.Get());
                dx.cmd->Dispatch(cb.dims_u[2], cb.dims_u[3], 1);
                dx.uavBarrier(rt.outColor.Get());
                dx.uavBarrier(rt.outDepth.Get());

                dx.transition(tilePktsBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(waveEvalBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(waveClipBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 3);
            }
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, curN * 4, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(curN * 4, ticks);
                for (int f = 0; f < curN; f++) {
                    double sh = dx.ticksToMs(ticks[f * 4 + 0], ticks[f * 4 + 1]);
                    double bn = dx.ticksToMs(ticks[f * 4 + 1], ticks[f * 4 + 2]);
                    double rs = dx.ticksToMs(ticks[f * 4 + 2], ticks[f * 4 + 3]);
                    outSh->push_back(sh); outBin->push_back(bn); outRes->push_back(rs); outTot->push_back(sh + bn + rs);
                }
            }
        }
    };

    // Row 2 (Cut 1): wave_pkt_morton32
    auto execMorton32 = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, UINT uavTbl, int nFrames,
                            std::vector<double>* outSh, std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
        const int CHUNK = 40;
        uint32_t totalSlots = cb.dims_u[2] * cb.dims_u[3] * 8u;
        uint32_t scanBlocks = (totalSlots + 1023u) / 1024u;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            auto cbAddr = dx.allocCB(cb);
            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 4u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                recordPktShadowPass(cbAddr, srvTbl);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));

                dx.cmd->SetPipelineState(psoWaveClear.Get());
                dx.cmd->Dispatch((totalSlots + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());

                dx.cmd->SetPipelineState(psoMorton32Project.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoWaveScanBlock.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());
                dx.uavBarrier(tileCursorsBuf.Get());

                dx.cmd->SetPipelineState(psoWaveScanTop.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());

                dx.cmd->SetPipelineState(psoWaveScanAdd.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(tileCursorsBuf.Get());
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoMorton32Bin.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);

                dx.cmd->SetPipelineState(psoWaveResolveMorton32.Get());
                dx.cmd->Dispatch(cb.dims_u[2], cb.dims_u[3], 1);
                dx.uavBarrier(rt.outColor.Get());
                dx.uavBarrier(rt.outDepth.Get());

                dx.transition(tilePktsBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 3);
            }
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, curN * 4, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(curN * 4, ticks);
                for (int f = 0; f < curN; f++) {
                    double sh = dx.ticksToMs(ticks[f * 4 + 0], ticks[f * 4 + 1]);
                    double bn = dx.ticksToMs(ticks[f * 4 + 1], ticks[f * 4 + 2]);
                    double rs = dx.ticksToMs(ticks[f * 4 + 2], ticks[f * 4 + 3]);
                    outSh->push_back(sh); outBin->push_back(bn); outRes->push_back(rs); outTot->push_back(sh + bn + rs);
                }
            }
        }
    };

    // Row 3 (Cut 1+2: planarFast=false) & Row 4 (Cut 1+2+3: planarFast=true)
    auto execPrebracketOrPlanar = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, UINT uavTbl, bool planarFast, int nFrames,
                                      std::vector<double>* outSh, std::vector<double>* outPre, std::vector<double>* outCls,
                                      std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
        const int CHUNK = 40;
        uint32_t totalPx = cb.dims_u[0] * cb.dims_u[1];
        uint32_t totalTiles16 = cb.counts_u[2] * cb.counts_u[3];
        uint32_t scanBlocks1 = (totalTiles16 + 1023u) / 1024u;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            auto cbAddr = dx.allocCB(cb);
            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 6u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                // Pass 0: Identical 2048^2 disc shadow map reading 32B Morton WavePkt32
                recordPktShadowPass(cbAddr, srvTbl);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));

                // Pass A: SM 6.6 64-bit InterlockedMin depth pre-bracket
                dx.cmd->SetPipelineState(psoPreClear.Get());
                dx.cmd->Dispatch((totalPx + 63u) / 64u, 1, 1);
                dx.uavBarrier(rt.visBuf.Get());
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());
                dx.uavBarrier(statsBuf.Get());

                dx.cmd->SetPipelineState(psoPreSplat.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(rt.visBuf.Get());
                dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largeBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoPrePrepIndirect.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                dx.cmd->SetPipelineState(psoPreSplatLarge.Get());
                dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 16, nullptr, 0);

                dx.transition(statsBuf.Get(),       D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(rt.visBuf.Get(),      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(largeBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);

                // Pass B: 8x8 Tile Depth-Band/Mask Reduction (+ Planar-Interior Fast Shade in Row 4)
                dx.cmd->SetPipelineState(planarFast ? psoPlanarClassifyRed.Get() : psoTileDepthReduce.Get());
                dx.cmd->Dispatch(cb.counts_u[2], cb.counts_u[3], 1);
                dx.uavBarrier(visCountBuf.Get());
                dx.uavBarrier(statsBuf.Get());
                dx.transition(tileBandBuf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(tileWaveMaskBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(activeTilesBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 3);

                // Pass C: Hi-Z Band+Mask Culled 1-Bucket Tile Binning (Small/Med + Cooperative 8x8 Large) + 1-Bucket Scan
                dx.cmd->SetPipelineState(psoPreBinCount.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(statsBuf.Get());
                dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largeBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoPrepActiveTilesInd.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                dx.cmd->SetPipelineState(psoPreBinLargeCount.Get());
                dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 48, nullptr, 0);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                dx.cmd->SetPipelineState(psoScan1Block.Get());
                dx.cmd->Dispatch(scanBlocks1, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());
                dx.uavBarrier(tileCursorsBuf.Get());

                dx.cmd->SetPipelineState(psoScan1Top.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());

                dx.cmd->SetPipelineState(psoScan1Add.Get());
                dx.cmd->Dispatch(scanBlocks1, 1, 1);
                dx.uavBarrier(tileCursorsBuf.Get());
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(statsBuf.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                dx.cmd->SetPipelineState(psoPreBinScatter.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);

                dx.cmd->SetPipelineState(psoPreBinLargeScatter.Get());
                dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 48, nullptr, 0);
                dx.transition(tilePktsBuf.Get(),    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(largeBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 4);

                // Pass D: Pre-Bracketed Wave Resolve (Direct 2D dispatch preserves hardware tile locality; empty/planar tiles early-out!)
                dx.cmd->SetPipelineState(psoWaveResolvePrebr.Get());
                dx.cmd->Dispatch(cb.counts_u[2], cb.counts_u[3], 1);
                dx.uavBarrier(rt.outColor.Get());
                dx.uavBarrier(rt.outDepth.Get());

                // Restore all resource states to UAV
                dx.transition(statsBuf.Get(),        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tilePktsBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileBandBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileWaveMaskBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(activeTilesBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(rt.visBuf.Get(),       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 5);
            }
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, curN * 6, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(curN * 6, ticks);
                for (int f = 0; f < curN; f++) {
                    double sh  = dx.ticksToMs(ticks[f * 6 + 0], ticks[f * 6 + 1]);
                    double pre = dx.ticksToMs(ticks[f * 6 + 1], ticks[f * 6 + 2]);
                    double cls = dx.ticksToMs(ticks[f * 6 + 2], ticks[f * 6 + 3]);
                    double bn  = dx.ticksToMs(ticks[f * 6 + 3], ticks[f * 6 + 4]);
                    double rs  = dx.ticksToMs(ticks[f * 6 + 4], ticks[f * 6 + 5]);
                    outSh->push_back(sh); outPre->push_back(pre); outCls->push_back(cls);
                    outBin->push_back(bn); outRes->push_back(rs); outTot->push_back(sh + pre + cls + bn + rs);
                }
            }
        }
    };

    // ============================================================ PART 1: FULL 5-VIEW PICTURE-QUALITY GATE (1280x800)
    const CameraPreset gateCams[5] = {
        { "courtyard",  { -7.8f, 1.85f, -0.25f },  0.00f,  0.10f },
        { "colonnade",  { -8.2f, 1.85f,  3.25f }, -0.04f,  0.04f },
        { "banners",    { -3.2f, 2.10f, -1.25f },  0.55f,  0.14f },
        { "gallery",    { -7.2f, 5.45f, -3.45f },  0.38f, -0.18f },
        { "bannerBack", {  3.2f, 2.10f,  2.60f }, -2.45f,  0.12f },
    };

    struct RowViewQuality {
        RefAgreement vsWaveRef;
        TriCompareScore vsHwTri;
        uint32_t rawTileRefs = 0;
        uint32_t survTileRefs = 0;
        double tileRefReductionPct = 0.0;
        double tileRefVsRefPct = 0.0;
        uint32_t planarFastPx = 0;
        uint32_t complexWavePx = 0;
        double planarFastPathPct = 0.0;
        uint32_t activeTiles = 0;
        uint32_t totalTiles8 = 0;
    };

    struct ViewQualityAll {
        std::string view;
        bool hasBrowserRef = false;
        double browserWithin1cmPct = 0.0;
        double browserWithin1mmPct = 0.0;
        double browserRmsMm = 0.0;
        RowViewQuality waveRef;
        RowViewQuality morton32;
        RowViewQuality prebracket;
        RowViewQuality planarFast;
    };

    std::vector<ViewQualityAll> viewScores;
    printf("\n--- [1/2] Full 5-View Picture-Quality Gate (1280x800, All 5 Rows) ---\n");
    for (int vi = 0; vi < 5; vi++) {
        const auto& cam = gateCams[vi];
        const uint32_t W = rt800.W, H = rt800.H;
        const size_t nPx = static_cast<size_t>(W) * H;
        ViewQualityAll vq{};
        vq.view = cam.name;

        WaveCB cbTri{}, cbWave{};
        fillWaveCB(cbTri,  cam, W, H, waveSet.hdr, MAX_TILE_REFS, 0.08f, morton.pkt32Cfg);
        fillWaveCB(cbWave, cam, W, H, waveSet.hdr, MAX_TILE_REFS, waveSet.hdr.nearP, morton.pkt32Cfg);

        std::vector<uint8_t> hwCol, hwDepRaw, refCol, refDepRaw, m32Col, m32DepRaw, preCol, preDepRaw, plnCol, plnDepRaw;
        uint32_t stats[12] = {}, vc[4] = {};

        // Row 0: hw_tri_direct
        execHwTriDirect(cbTri, rt800, SRV_800, 1, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hwCol);
        dx.readbackTexture2D(rt800.hwDepth.Get(),  DXGI_FORMAT_R32_FLOAT,      W, H, 4, D3D12_RESOURCE_STATE_DEPTH_WRITE,      hwDepRaw);

        // Linear ray distance for native hw_tri_direct
        const float* hwZ = reinterpret_cast<const float*>(hwDepRaw.data());
        std::vector<float> triT(nPx, 80.0f);
        std::vector<uint8_t> triHit(nPx, 0);
        const float nearTri = 0.08f, farTri = waveSet.hdr.farP;
        for (uint32_t y = 0; y < H; y++) {
            float ndcY = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f;
            for (uint32_t x = 0; x < W; x++) {
                float ndcX = (static_cast<float>(x) + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f;
                size_t idx = static_cast<size_t>(y) * W + x;
                float dz = hwZ[idx];
                if (dz < 0.99999f) {
                    triHit[idx] = 1;
                    float viewZ = (nearTri * farTri) / std::max(farTri - dz * (farTri - nearTri), 1e-5f);
                    float rx = ndcX * cbTri.camPos_tanX[3];
                    float ry = ndcY * cbTri.camRight_tanY[3];
                    float cosFwd = 1.0f / std::sqrt(1.0f + rx * rx + ry * ry);
                    triT[idx] = viewZ / cosFwd;
                }
            }
        }

        // Row 1: wave_pkt_ref
        execWaveRef(cbWave, rt800, SRV_800, UAV_800, 1, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refCol);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, refDepRaw);
        dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
        vq.waveRef.survTileRefs = stats[1];
        vq.waveRef.rawTileRefs  = stats[1];

        const float* refT = reinterpret_cast<const float*>(refDepRaw.data());

        // Verify Row 1 vs browser reference
        std::string brPath = dxrDir + "browser_ref/pkt_depth_" + cam.name + ".f32";
        std::ifstream brf(brPath, std::ios::binary);
        if (brf) {
            std::vector<float> brT(nPx);
            brf.read(reinterpret_cast<char*>(brT.data()), static_cast<std::streamsize>(nPx * sizeof(float)));
            if (brf) {
                vq.hasBrowserRef = true;
                auto ba = compareAgainstWaveRef(refT, refCol.data(), brT.data(), refCol.data(), nPx);
                vq.browserWithin1cmPct = ba.within1cmPct;
                vq.browserWithin1mmPct = ba.within1mmPct;
                vq.browserRmsMm = ba.depthRmsM * 1000.0;
            }
        }

        // Row 2: wave_pkt_morton32
        execMorton32(cbWave, rt800, SRV_800, UAV_800, 1, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, m32Col);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, m32DepRaw);
        dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
        vq.morton32.survTileRefs = stats[1];
        vq.morton32.rawTileRefs  = stats[1];

        // Row 3: wave_pkt_prebracket
        execPrebracketOrPlanar(cbWave, rt800, SRV_800, UAV_800, false, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, preCol);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, preDepRaw);
        dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
        dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, vc, sizeof(vc));
        vq.prebracket.rawTileRefs = stats[0];
        vq.prebracket.survTileRefs = stats[1];
        vq.prebracket.tileRefReductionPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(stats[0])));
        vq.prebracket.tileRefVsRefPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(vq.waveRef.survTileRefs)));
        vq.prebracket.activeTiles = vc[1];
        vq.prebracket.totalTiles8 = cbWave.counts_u[2] * cbWave.counts_u[3];

        // Row 4: wave_pkt_planar_fast
        execPrebracketOrPlanar(cbWave, rt800, SRV_800, UAV_800, true, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, plnCol);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, plnDepRaw);
        dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
        dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, vc, sizeof(vc));
        vq.planarFast.rawTileRefs = stats[0];
        vq.planarFast.survTileRefs = stats[1];
        vq.planarFast.tileRefReductionPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(stats[0])));
        vq.planarFast.tileRefVsRefPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(vq.waveRef.survTileRefs)));
        vq.planarFast.planarFastPx = stats[2];
        vq.planarFast.complexWavePx = stats[3];
        vq.planarFast.planarFastPathPct = 100.0 * static_cast<double>(stats[2]) / static_cast<double>(nPx);
        vq.planarFast.activeTiles = vc[1];
        vq.planarFast.totalTiles8 = cbWave.counts_u[2] * cbWave.counts_u[3];

        const float* m32T = reinterpret_cast<const float*>(m32DepRaw.data());
        const float* preT = reinterpret_cast<const float*>(preDepRaw.data());
        const float* plnT = reinterpret_cast<const float*>(plnDepRaw.data());

        vq.waveRef.vsWaveRef    = compareAgainstWaveRef(refT, refCol.data(), refT, refCol.data(), nPx);
        vq.waveRef.vsHwTri      = scoreSponzaCompare(refT, triT.data(), triHit.data(), nPx);
        vq.morton32.vsWaveRef   = compareAgainstWaveRef(m32T, m32Col.data(), refT, refCol.data(), nPx);
        vq.morton32.vsHwTri     = scoreSponzaCompare(m32T, triT.data(), triHit.data(), nPx);
        vq.prebracket.vsWaveRef = compareAgainstWaveRef(preT, preCol.data(), refT, refCol.data(), nPx);
        vq.prebracket.vsHwTri   = scoreSponzaCompare(preT, triT.data(), triHit.data(), nPx);
        vq.planarFast.vsWaveRef = compareAgainstWaveRef(plnT, plnCol.data(), refT, refCol.data(), nPx);
        vq.planarFast.vsHwTri   = scoreSponzaCompare(plnT, triT.data(), triHit.data(), nPx);

        if (vi == 0) {
            savePngWic(baseDir + "render_hw_tri_direct_courtyard.png", W, H, hwCol);
            savePngWic(baseDir + "render_wave_ref_courtyard.png",      W, H, refCol);
            savePngWic(baseDir + "render_wave_morton32_courtyard.png", W, H, m32Col);
            savePngWic(baseDir + "render_wave_prebracket_courtyard.png", W, H, preCol);
            savePngWic(baseDir + "render_wave_planar_courtyard.png",   W, H, plnCol);
        } else if (vi == 1) {
            savePngWic(baseDir + "render_wave_ref_colonnade.png",      W, H, refCol);
            savePngWic(baseDir + "render_wave_planar_colonnade.png",   W, H, plnCol);
        }

        printf("  [%-10s] refVsBrowser=%.4f%% <=1cm (%.3f mm)\n", cam.name, vq.browserWithin1cmPct, vq.browserRmsMm);
        printf("    wave_pkt_ref   : triMatch=%.2f%% hole=%.2f%% over=%.2f%% >10cm=%.2f%% rmsM=%.4fm | refs=%u\n",
               vq.waveRef.vsHwTri.matchPct, vq.waveRef.vsHwTri.holePct, vq.waveRef.vsHwTri.overhangPct,
               vq.waveRef.vsHwTri.gt10cmMutPct, vq.waveRef.vsHwTri.depthRmsMatchedM, vq.waveRef.survTileRefs);
        printf("    morton32       : vsRef=%.3f%% <=1cm dRms=%.4fm PSNR=%.2fdB | triMatch=%.2f%% hole=%.2f%% over=%.2f%% >10cm=%.2f%%\n",
               vq.morton32.vsWaveRef.within1cmPct, vq.morton32.vsWaveRef.depthRmsM, vq.morton32.vsWaveRef.psnrDb,
               vq.morton32.vsHwTri.matchPct, vq.morton32.vsHwTri.holePct, vq.morton32.vsHwTri.overhangPct, vq.morton32.vsHwTri.gt10cmMutPct);
        printf("    prebracket     : vsRef=%.3f%% <=1cm dRms=%.4fm PSNR=%.2fdB | triMatch=%.2f%% hole=%.2f%% over=%.2f%% >10cm=%.2f%% | refs=%u (cull=%.1f%%)\n",
               vq.prebracket.vsWaveRef.within1cmPct, vq.prebracket.vsWaveRef.depthRmsM, vq.prebracket.vsWaveRef.psnrDb,
               vq.prebracket.vsHwTri.matchPct, vq.prebracket.vsHwTri.holePct, vq.prebracket.vsHwTri.overhangPct, vq.prebracket.vsHwTri.gt10cmMutPct,
               vq.prebracket.survTileRefs, vq.prebracket.tileRefReductionPct);
        printf("    planar_fast    : vsRef=%.3f%% <=1cm dRms=%.4fm PSNR=%.2fdB | triMatch=%.2f%% hole=%.2f%% over=%.2f%% >10cm=%.2f%% | refs=%u (cull=%.1f%%) fast=%.1f%% actTiles=%u/%u\n",
               vq.planarFast.vsWaveRef.within1cmPct, vq.planarFast.vsWaveRef.depthRmsM, vq.planarFast.vsWaveRef.psnrDb,
               vq.planarFast.vsHwTri.matchPct, vq.planarFast.vsHwTri.holePct, vq.planarFast.vsHwTri.overhangPct, vq.planarFast.vsHwTri.gt10cmMutPct,
               vq.planarFast.survTileRefs, vq.planarFast.tileRefReductionPct, vq.planarFast.planarFastPathPct,
               vq.planarFast.activeTiles, vq.planarFast.totalTiles8);

        viewScores.push_back(vq);
    }

    // ============================================================ PART 2: P0-LOCKED GPU TIMINGS (3 Interleaved Rounds x 40 Frames)
    struct TimingCase {
        std::string cam;
        uint32_t W = 0, H = 0;
        uint32_t refTileRefs = 0;
        uint32_t m32TileRefs = 0;
        uint32_t preRawRefs = 0, preSurvRefs = 0, preActiveTiles = 0;
        uint32_t plnRawRefs = 0, plnSurvRefs = 0, plnActiveTiles = 0, totalTiles8 = 0;
        double preTileRefReductionPct = 0.0;
        double plnTileRefReductionPct = 0.0;
        double planarFastPathPct = 0.0;

        StatsSummary triSh, triRas, triTot;
        StatsSummary refSh, refBin, refRes, refPrim, refTot;
        StatsSummary m32Sh, m32Bin, m32Res, m32Prim, m32Tot;
        StatsSummary preSh, prePre, preCls, preBin, preRes, prePrim, preTot;
        StatsSummary plnSh, plnPre, plnCls, plnBin, plnRes, plnPrim, plnTot;
    };
    std::vector<TimingCase> timingCases;

    auto runTimingCase = [&](const CameraPreset& cam, ResTargets& rt, UINT srvTbl, UINT uavTbl) {
        TimingCase tc{};
        tc.cam = cam.name; tc.W = rt.W; tc.H = rt.H;
        const size_t nPx = static_cast<size_t>(rt.W) * rt.H;

        WaveCB cbTri{}, cbWave{};
        fillWaveCB(cbTri,  cam, rt.W, rt.H, waveSet.hdr, MAX_TILE_REFS, 0.08f, morton.pkt32Cfg);
        fillWaveCB(cbWave, cam, rt.W, rt.H, waveSet.hdr, MAX_TILE_REFS, waveSet.hdr.nearP, morton.pkt32Cfg);
        tc.totalTiles8 = cbWave.counts_u[2] * cbWave.counts_u[3];

        // Capture exact per-case ref & fast-path stats first (before final P0 lock!)
        {
            uint32_t stats[12] = {}, vc[4] = {};
            execWaveRef(cbWave, rt, srvTbl, uavTbl, 1, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
            tc.refTileRefs = stats[1];

            execMorton32(cbWave, rt, srvTbl, uavTbl, 1, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
            tc.m32TileRefs = stats[1];

            execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, false, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
            dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, vc, sizeof(vc));
            tc.preRawRefs = stats[0]; tc.preSurvRefs = stats[1]; tc.preActiveTiles = vc[1];
            tc.preTileRefReductionPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(stats[0])));

            execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, true, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stats, sizeof(stats));
            dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, vc, sizeof(vc));
            tc.plnRawRefs = stats[0]; tc.plnSurvRefs = stats[1]; tc.plnActiveTiles = vc[1];
            tc.plnTileRefReductionPct = 100.0 * (1.0 - static_cast<double>(stats[1]) / std::max(1.0, static_cast<double>(stats[0])));
            tc.planarFastPathPct = 100.0 * static_cast<double>(stats[2]) / static_cast<double>(nPx);
        }

        // Sustained P0 boost-clock lock AFTER all readbacks (100+ ms continuous GPU saturation with CHUNK=40)
        execWaveRef(cbWave, rt, srvTbl, uavTbl, 40, nullptr, nullptr, nullptr, nullptr);
        execMorton32(cbWave, rt, srvTbl, uavTbl, 20, nullptr, nullptr, nullptr, nullptr);
        execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, false, 20, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, true,  20, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        execHwTriDirect(cbTri, rt, srvTbl, 80, nullptr, nullptr, nullptr);

        const int N_FRAMES = enableDebug ? 10 : 40;
        std::vector<double> triShR[3], triRasR[3], triTotR[3];
        std::vector<double> refShR[3], refBinR[3], refResR[3], refPrimR[3], refTotR[3];
        std::vector<double> m32ShR[3], m32BinR[3], m32ResR[3], m32PrimR[3], m32TotR[3];
        std::vector<double> preShR[3], prePreR[3], preClsR[3], preBinR[3], preResR[3], prePrimR[3], preTotR[3];
        std::vector<double> plnShR[3], plnPreR[3], plnClsR[3], plnBinR[3], plnResR[3], plnPrimR[3], plnTotR[3];

        for (int round = 0; round < 3; round++) {
            execHwTriDirect(cbTri, rt, srvTbl, N_FRAMES, &triShR[round], &triRasR[round], &triTotR[round]);
            execWaveRef(cbWave, rt, srvTbl, uavTbl, N_FRAMES, &refShR[round], &refBinR[round], &refResR[round], &refTotR[round]);
            execMorton32(cbWave, rt, srvTbl, uavTbl, N_FRAMES, &m32ShR[round], &m32BinR[round], &m32ResR[round], &m32TotR[round]);
            execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, false, N_FRAMES,
                                   &preShR[round], &prePreR[round], &preClsR[round], &preBinR[round], &preResR[round], &preTotR[round]);
            execPrebracketOrPlanar(cbWave, rt, srvTbl, uavTbl, true, N_FRAMES,
                                   &plnShR[round], &plnPreR[round], &plnClsR[round], &plnBinR[round], &plnResR[round], &plnTotR[round]);

            for (size_t k = 0; k < refBinR[round].size(); k++) {
                refPrimR[round].push_back(refBinR[round][k] + refResR[round][k]);
                m32PrimR[round].push_back(m32BinR[round][k] + m32ResR[round][k]);
                prePrimR[round].push_back(prePreR[round][k] + preClsR[round][k] + preBinR[round][k] + preResR[round][k]);
                plnPrimR[round].push_back(plnPreR[round][k] + plnClsR[round][k] + plnBinR[round][k] + plnResR[round][k]);
            }
        }

        tc.triSh = summarizeRounds(triShR); tc.triRas = summarizeRounds(triRasR); tc.triTot = summarizeRounds(triTotR);
        tc.refSh = summarizeRounds(refShR); tc.refBin = summarizeRounds(refBinR); tc.refRes = summarizeRounds(refResR);
        tc.refPrim = summarizeRounds(refPrimR); tc.refTot = summarizeRounds(refTotR);
        tc.m32Sh = summarizeRounds(m32ShR); tc.m32Bin = summarizeRounds(m32BinR); tc.m32Res = summarizeRounds(m32ResR);
        tc.m32Prim = summarizeRounds(m32PrimR); tc.m32Tot = summarizeRounds(m32TotR);
        tc.preSh = summarizeRounds(preShR); tc.prePre = summarizeRounds(prePreR); tc.preCls = summarizeRounds(preClsR);
        tc.preBin = summarizeRounds(preBinR); tc.preRes = summarizeRounds(preResR); tc.prePrim = summarizeRounds(prePrimR); tc.preTot = summarizeRounds(preTotR);
        tc.plnSh = summarizeRounds(plnShR); tc.plnPre = summarizeRounds(plnPreR); tc.plnCls = summarizeRounds(plnClsR);
        tc.plnBin = summarizeRounds(plnBinR); tc.plnRes = summarizeRounds(plnResR); tc.plnPrim = summarizeRounds(plnPrimR); tc.plnTot = summarizeRounds(plnTotR);

        printf("\n  === [%s %ux%u] (3x%d frames, P0-locked) ===\n", cam.name, rt.W, rt.H, N_FRAMES);
        printf("    hw_tri_direct       : full=%.3f ms (sh=%.3f ras=%.3f) [spread=%.4f]\n",
               tc.triTot.median, tc.triSh.median, tc.triRas.median, tc.triTot.roundSpread);
        printf("    wave_pkt_ref        : full=%.3f ms prim=%.3f ms (sh=%.3f bin=%.3f res=%.3f) | vsTri=%.2fx (prim=%.2fx) | refs=%u\n",
               tc.refTot.median, tc.refPrim.median, tc.refSh.median, tc.refBin.median, tc.refRes.median,
               tc.refTot.median / tc.triTot.median, tc.refPrim.median / tc.triRas.median, tc.refTileRefs);
        printf("    wave_pkt_morton32   : full=%.3f ms prim=%.3f ms (sh=%.3f bin=%.3f res=%.3f) | vsTri=%.2fx (prim=%.2fx) | vsRef=%.2fx (prim=%.2fx)\n",
               tc.m32Tot.median, tc.m32Prim.median, tc.m32Sh.median, tc.m32Bin.median, tc.m32Res.median,
               tc.m32Tot.median / tc.triTot.median, tc.m32Prim.median / tc.triRas.median,
               tc.refTot.median / tc.m32Tot.median, tc.refPrim.median / tc.m32Prim.median);
        printf("    wave_pkt_prebracket : full=%.3f ms prim=%.3f ms (sh=%.3f pre=%.3f cls=%.3f bin=%.3f res=%.3f) | vsTri=%.2fx (prim=%.2fx) | vsRef=%.2fx (prim=%.2fx) | refs=%u (cull=%.1f%%)\n",
               tc.preTot.median, tc.prePrim.median, tc.preSh.median, tc.prePre.median, tc.preCls.median, tc.preBin.median, tc.preRes.median,
               tc.preTot.median / tc.triTot.median, tc.prePrim.median / tc.triRas.median,
               tc.refTot.median / tc.preTot.median, tc.refPrim.median / tc.prePrim.median,
               tc.preSurvRefs, tc.preTileRefReductionPct);
        printf("    wave_pkt_planar_fast: full=%.3f ms prim=%.3f ms (sh=%.3f pre=%.3f cls=%.3f bin=%.3f res=%.3f) | vsTri=%.2fx (prim=%.2fx) | vsRef=%.2fx (prim=%.2fx) | refs=%u (cull=%.1f%%) fast=%.1f%%\n",
               tc.plnTot.median, tc.plnPrim.median, tc.plnSh.median, tc.plnPre.median, tc.plnCls.median, tc.plnBin.median, tc.plnRes.median,
               tc.plnTot.median / tc.triTot.median, tc.plnPrim.median / tc.triRas.median,
               tc.refTot.median / tc.plnTot.median, tc.refPrim.median / tc.plnPrim.median,
               tc.plnSurvRefs, tc.plnTileRefReductionPct, tc.planarFastPathPct);

        timingCases.push_back(tc);
    };

    if (!skipTimings) {
        printf("\n--- [2/2] Running P0-Locked Interleaved GPU Benchmarks (courtyard & colonnade, 800p & 1080p) ---\n");
        // One-time ~500 ms continuous GPU burn to lock RTX 5080 solidly into P0 boost clocks before Case 0 Round 0!
        {
            WaveCB cbBurn{};
            fillWaveCB(cbBurn, gateCams[0], rt800.W, rt800.H, waveSet.hdr, MAX_TILE_REFS, waveSet.hdr.nearP, morton.pkt32Cfg);
            for (int w = 0; w < 10; w++) {
                execWaveRef(cbBurn, rt800, SRV_800, UAV_800, 40, nullptr, nullptr, nullptr, nullptr);
            }
        }
        runTimingCase(gateCams[0], rt800,  SRV_800,  UAV_800);
        runTimingCase(gateCams[1], rt800,  SRV_800,  UAV_800);
        runTimingCase(gateCams[0], rt1080, SRV_1080, UAV_1080);
        runTimingCase(gateCams[1], rt1080, SRV_1080, UAV_1080);
    }

    // ============================================================ Write Verbatim RESULTS.json
    if (!skipTimings && !enableDebug) {
        std::ofstream j(baseDir + "RESULTS.json");
        j << std::fixed << std::setprecision(5);
        j << "{\n";
        j << "  \"hardware\": {\n";
        j << "    \"gpu\": \"" << dx.gpuName << "\",\n";
        j << "    \"dedicatedVideoMemoryBytes\": " << dx.adapterDesc.DedicatedVideoMemory << ",\n";
        j << "    \"timestampFreqHz\": " << dx.tsFreq << ",\n";
        j << "    \"shaderModel66\": " << (dx.hasSM66 ? "true" : "false") << ",\n";
        j << "    \"int64Atomics\": " << (dx.hasAtomicInt64 ? "true" : "false") << ",\n";
        j << "    \"waveLaneCountMin\": " << dx.waveLaneMin << "\n";
        j << "  },\n";
        j << "  \"scene\": {\n";
        j << "    \"asset\": \"Khronos Sponza glTF + native/dxr_bench/sponza_default_packets.bin\",\n";
        j << "    \"triangles\": " << (sc.nOpaque + sc.nAlphaMask) << ",\n";
        j << "    \"opaqueTriangles\": " << sc.nOpaque << ",\n";
        j << "    \"alphaMaskTriangles\": " << sc.nAlphaMask << ",\n";
        j << "    \"textures512\": " << numTex << ",\n";
        j << "    \"packetCount\": " << nWavePkts << ",\n";
        j << "    \"mortonBuildMs\": " << morton.buildMs << ",\n";
        j << "    \"zeroClipPackets\": " << morton.nZeroClip << ",\n";
        j << "    \"planarInteriorPackets\": " << morton.nPlanarInterior << ",\n";
        j << "    \"planarInteriorPacketPct\": " << (100.0 * morton.nPlanarInterior / nWavePkts) << ",\n";
        j << "    \"alphaMaskedPackets\": " << morton.nAlphaMasked << ",\n";
        j << "    \"doubleSidedPackets\": " << morton.nDoubleSided << ",\n";
        j << "    \"quantPrecision\": {\n";
        j << "      \"maxNormErrDeg\": " << morton.maxNormErrDeg << ",\n";
        j << "      \"maxClipNormErrDeg\": " << morton.maxClipNormErrDeg << ",\n";
        j << "      \"maxClipDOffMm\": " << morton.maxClipDOffMm << ",\n";
        j << "      \"maxStErrMm\": " << morton.maxStErrMm << ",\n";
        j << "      \"maxSnErrMm\": " << morton.maxSnErrMm << ",\n";
        j << "      \"stScale\": " << morton.pkt32Cfg[0] << ",\n";
        j << "      \"snScale\": " << morton.pkt32Cfg[1] << ",\n";
        j << "      \"clipDMin\": " << morton.pkt32Cfg[2] << ",\n";
        j << "      \"clipDSpan\": " << morton.pkt32Cfg[3] << "\n";
        j << "    }\n";
        j << "  },\n";

        // VRAM Breakdown per row (including tile count/offset/cursor headers accurately!)
        uint64_t tileHdr8_1080 = static_cast<uint64_t>(120 * 68 * 8) * 12ull;
        uint64_t tileHdr1_800  = static_cast<uint64_t>(80 * 50) * 12ull;
        uint64_t tileHdr1_1080 = static_cast<uint64_t>(120 * 68) * 12ull;
        uint64_t refPersist = static_cast<uint64_t>(nWavePkts) * (112ull + 64ull);
        uint64_t refWork = static_cast<uint64_t>(nWavePkts) * (48ull + 32ull + 16ull) + tileHdr8_1080;
        uint64_t tileAlloc = static_cast<uint64_t>(MAX_TILE_REFS) * 4ull + static_cast<uint64_t>(MAX_TILE_SLOTS) * 12ull;
        uint64_t m32Persist = static_cast<uint64_t>(nWavePkts) * (32ull + 32ull);
        uint64_t m32HotOnly = static_cast<uint64_t>(nWavePkts) * 32ull;
        uint64_t m32Work = static_cast<uint64_t>(nWavePkts) * 16ull + tileHdr8_1080;
        uint64_t preWork800  = static_cast<uint64_t>(1280 * 800) * 8ull + static_cast<uint64_t>(nWavePkts) * (16ull + 4ull + 8ull) + static_cast<uint64_t>(80 * 50) * (16ull + 32ull + 4ull) + tileHdr1_800;
        uint64_t preWork1080 = static_cast<uint64_t>(1920 * 1080) * 8ull + static_cast<uint64_t>(nWavePkts) * (16ull + 4ull + 8ull) + static_cast<uint64_t>(120 * 68) * (16ull + 32ull + 4ull) + tileHdr1_1080;
        uint32_t peakRefRefs = 0, peakM32Refs = 0, peakPreRefs = 0, peakPlnRefs = 0;
        for (const auto& c : timingCases) {
            if (c.W == 1920 && c.H == 1080) {
                peakRefRefs = std::max(peakRefRefs, c.refTileRefs);
                peakM32Refs = std::max(peakM32Refs, c.m32TileRefs);
                peakPreRefs = std::max(peakPreRefs, c.preSurvRefs);
                peakPlnRefs = std::max(peakPlnRefs, c.plnSurvRefs);
            }
        }
        uint64_t refTilePeakUsed = static_cast<uint64_t>(peakRefRefs) * 4ull;
        uint64_t m32TilePeakUsed = static_cast<uint64_t>(peakM32Refs) * 4ull;
        uint64_t preTilePeakUsed = static_cast<uint64_t>(peakPreRefs) * 4ull;
        uint64_t plnTilePeakUsed = static_cast<uint64_t>(peakPlnRefs) * 4ull;
        const double MB = 1024.0 * 1024.0;

        j << "  \"vram\": {\n";
        j << "    \"wave_pkt_ref\": {\"persistentMB\":" << (refPersist / MB) << ",\"workingMB\":" << (refWork / MB)
          << ",\"tileListAllocatedMB\":" << (tileAlloc / MB) << ",\"tileListPeakUsed1080MB\":" << (refTilePeakUsed / MB)
          << ",\"totalWithPeakUsed1080MB\":" << ((refPersist + refWork + refTilePeakUsed) / MB) << "},\n";
        j << "    \"wave_pkt_morton32\": {\"hotGeom32B_MB\":" << (m32HotOnly / MB) << ",\"coldShade32B_MB\":" << (m32HotOnly / MB)
          << ",\"persistentMB\":" << (m32Persist / MB) << ",\"workingMB\":" << (m32Work / MB)
          << ",\"tileListPeakUsed1080MB\":" << (m32TilePeakUsed / MB)
          << ",\"totalWithPeakUsed1080MB\":" << ((m32Persist + m32Work + m32TilePeakUsed) / MB) << "},\n";
        j << "    \"wave_pkt_prebracket\": {\"persistentMB\":" << (m32Persist / MB)
          << ",\"working800pMB\":" << (preWork800 / MB) << ",\"working1080pMB\":" << (preWork1080 / MB)
          << ",\"tileListPeakUsed1080MB\":" << (preTilePeakUsed / MB)
          << ",\"totalWithPeakUsed1080MB\":" << ((m32Persist + preWork1080 + preTilePeakUsed) / MB) << "},\n";
        j << "    \"wave_pkt_planar_fast\": {\"persistentMB\":" << (m32Persist / MB)
          << ",\"working800pMB\":" << (preWork800 / MB) << ",\"working1080pMB\":" << (preWork1080 / MB)
          << ",\"tileListPeakUsed1080MB\":" << (plnTilePeakUsed / MB)
          << ",\"totalWithPeakUsed1080MB\":" << ((m32Persist + preWork1080 + plnTilePeakUsed) / MB) << "}\n";
        j << "  },\n";

        auto writeRowQual = [&](const RowViewQuality& rq, bool includePre) {
            j << "{\"vsWaveRef\":{\"within1cmPct\":" << rq.vsWaveRef.within1cmPct
              << ",\"within1mmPct\":" << rq.vsWaveRef.within1mmPct
              << ",\"hitDisagreePct\":" << rq.vsWaveRef.hitDisagreePct
              << ",\"depthRmsM\":" << rq.vsWaveRef.depthRmsM
              << ",\"rgbRmse\":" << rq.vsWaveRef.rgbRmse
              << ",\"psnrDb\":" << rq.vsWaveRef.psnrDb << "}"
              << ",\"vsHwTri\":{\"matchPct\":" << rq.vsHwTri.matchPct
              << ",\"holePct\":" << rq.vsHwTri.holePct
              << ",\"overhangPct\":" << rq.vsHwTri.overhangPct
              << ",\"skyPct\":" << rq.vsHwTri.skyPct
              << ",\"gt10cmMutPct\":" << rq.vsHwTri.gt10cmMutPct
              << ",\"gt10cmAllPct\":" << rq.vsHwTri.gt10cmAllPct
              << ",\"depthRmsMatchedM\":" << rq.vsHwTri.depthRmsMatchedM
              << ",\"depthRmsMutM\":" << rq.vsHwTri.depthRmsMutM << "}"
              << ",\"tileRefs\":" << rq.survTileRefs;
            if (includePre) {
                j << ",\"rawTileRefs\":" << rq.rawTileRefs
                  << ",\"tileRefReductionPct\":" << rq.tileRefReductionPct
                  << ",\"tileRefVsWaveRefPct\":" << rq.tileRefVsRefPct
                  << ",\"planarFastPathPct\":" << rq.planarFastPathPct
                  << ",\"activeTiles16x16\":" << rq.activeTiles
                  << ",\"totalTiles16x16\":" << rq.totalTiles8;
            }
            j << "}";
        };

        j << "  \"quality5Views1280x800\": [\n";
        for (size_t i = 0; i < viewScores.size(); i++) {
            const auto& v = viewScores[i];
            j << "    {\n";
            j << "      \"view\": \"" << v.view << "\",\n";
            j << "      \"waveRefVsBrowserRef\": {\"available\":" << (v.hasBrowserRef ? "true" : "false")
              << ",\"within1cmPct\":" << v.browserWithin1cmPct
              << ",\"within1mmPct\":" << v.browserWithin1mmPct
              << ",\"rmsMm\":" << v.browserRmsMm << "},\n";
            j << "      \"wave_pkt_ref\": ";        writeRowQual(v.waveRef,    false); j << ",\n";
            j << "      \"wave_pkt_morton32\": ";   writeRowQual(v.morton32,   false); j << ",\n";
            j << "      \"wave_pkt_prebracket\": "; writeRowQual(v.prebracket, true);  j << ",\n";
            j << "      \"wave_pkt_planar_fast\": ";writeRowQual(v.planarFast, true);  j << "\n";
            j << "    }" << (i + 1 < viewScores.size() ? "," : "") << "\n";
        }
        j << "  ],\n";

        j << "  \"timings\": [\n";
        for (size_t i = 0; i < timingCases.size(); i++) {
            const auto& c = timingCases[i];
            j << "    {\n";
            j << "      \"camera\": \"" << c.cam << "\",\n";
            j << "      \"width\": " << c.W << ",\n";
            j << "      \"height\": " << c.H << ",\n";
            j << "      \"stats\": {\"refTileRefs\":" << c.refTileRefs
              << ",\"preRawRefs\":" << c.preRawRefs << ",\"preSurvRefs\":" << c.preSurvRefs
              << ",\"preTileRefReductionPct\":" << c.preTileRefReductionPct << ",\"preActiveTiles16x16\":" << c.preActiveTiles
              << ",\"plnRawRefs\":" << c.plnRawRefs << ",\"plnSurvRefs\":" << c.plnSurvRefs
              << ",\"plnTileRefReductionPct\":" << c.plnTileRefReductionPct << ",\"plnActiveTiles16x16\":" << c.plnActiveTiles
              << ",\"totalTiles16x16\":" << c.totalTiles8 << ",\"planarFastPathPct\":" << c.planarFastPathPct << "},\n";

            j << "      \"hw_tri_direct\": {\"shadowMs\":"; writeStatsJson(j, c.triSh);
            j << ",\"rasterMs\":"; writeStatsJson(j, c.triRas);
            j << ",\"fullTotalMs\":"; writeStatsJson(j, c.triTot); j << "},\n";

            j << "      \"wave_pkt_ref\": {\"shadowMs\":"; writeStatsJson(j, c.refSh);
            j << ",\"binMs\":"; writeStatsJson(j, c.refBin);
            j << ",\"resolveMs\":"; writeStatsJson(j, c.refRes);
            j << ",\"primOnlyTotalMs\":"; writeStatsJson(j, c.refPrim);
            j << ",\"fullTotalMs\":"; writeStatsJson(j, c.refTot);
            j << ",\"ratioVsHwTriFull\":" << (c.refTot.median / c.triTot.median)
              << ",\"ratioVsHwTriPrimOnly\":" << (c.refPrim.median / c.triRas.median)
              << ",\"speedupVsWaveRefFull\":1.00000,\"speedupVsWaveRefPrimOnly\":1.00000},\n";

            j << "      \"wave_pkt_morton32\": {\"shadowMs\":"; writeStatsJson(j, c.m32Sh);
            j << ",\"binMs\":"; writeStatsJson(j, c.m32Bin);
            j << ",\"resolveMs\":"; writeStatsJson(j, c.m32Res);
            j << ",\"primOnlyTotalMs\":"; writeStatsJson(j, c.m32Prim);
            j << ",\"fullTotalMs\":"; writeStatsJson(j, c.m32Tot);
            j << ",\"ratioVsHwTriFull\":" << (c.m32Tot.median / c.triTot.median)
              << ",\"ratioVsHwTriPrimOnly\":" << (c.m32Prim.median / c.triRas.median)
              << ",\"speedupVsWaveRefFull\":" << (c.refTot.median / c.m32Tot.median)
              << ",\"speedupVsWaveRefPrimOnly\":" << (c.refPrim.median / c.m32Prim.median) << "},\n";

            j << "      \"wave_pkt_prebracket\": {\"shadowMs\":"; writeStatsJson(j, c.preSh);
            j << ",\"prepassMs\":"; writeStatsJson(j, c.prePre);
            j << ",\"classifyReduceMs\":"; writeStatsJson(j, c.preCls);
            j << ",\"binMs\":"; writeStatsJson(j, c.preBin);
            j << ",\"resolveMs\":"; writeStatsJson(j, c.preRes);
            j << ",\"primOnlyTotalMs\":"; writeStatsJson(j, c.prePrim);
            j << ",\"fullTotalMs\":"; writeStatsJson(j, c.preTot);
            j << ",\"ratioVsHwTriFull\":" << (c.preTot.median / c.triTot.median)
              << ",\"ratioVsHwTriPrimOnly\":" << (c.prePrim.median / c.triRas.median)
              << ",\"speedupVsWaveRefFull\":" << (c.refTot.median / c.preTot.median)
              << ",\"speedupVsWaveRefPrimOnly\":" << (c.refPrim.median / c.prePrim.median) << "},\n";

            j << "      \"wave_pkt_planar_fast\": {\"shadowMs\":"; writeStatsJson(j, c.plnSh);
            j << ",\"prepassMs\":"; writeStatsJson(j, c.plnPre);
            j << ",\"classifyAndPlanarShadeMs\":"; writeStatsJson(j, c.plnCls);
            j << ",\"binMs\":"; writeStatsJson(j, c.plnBin);
            j << ",\"resolveMs\":"; writeStatsJson(j, c.plnRes);
            j << ",\"primOnlyTotalMs\":"; writeStatsJson(j, c.plnPrim);
            j << ",\"fullTotalMs\":"; writeStatsJson(j, c.plnTot);
            j << ",\"ratioVsHwTriFull\":" << (c.plnTot.median / c.triTot.median)
              << ",\"ratioVsHwTriPrimOnly\":" << (c.plnPrim.median / c.triRas.median)
              << ",\"speedupVsWaveRefFull\":" << (c.refTot.median / c.plnTot.median)
              << ",\"speedupVsWaveRefPrimOnly\":" << (c.refPrim.median / c.plnPrim.median) << "}\n";

            j << "    }" << (i + 1 < timingCases.size() ? "," : "") << "\n";
        }
        j << "  ]\n";
        j << "}\n";
        printf("\nWrote verbatim %sRESULTS.json\n", baseDir.c_str());
    }

    if (enableDebug) {
        dx.flushDebugMessages();
        printf("\nDX12 Debug Layer Summary: %u errors, %u warnings.\n", dx.debugErrorCount, dx.debugWarnCount);
        if (dx.debugErrorCount > 0 || dx.debugWarnCount > 0) {
            CoUninitialize();
            return 2;
        }
    }

    CoUninitialize();
    return 0;
}
