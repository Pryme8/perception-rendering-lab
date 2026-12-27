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
#include <vector>

#include "sponza_loader.h"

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

// ============================================================ Exact Constant Buffer Layout (Matches shaders.hlsl b0)
struct alignas(256) BenchCB {
    float vp[16];
    float camPos_tanX[4];
    float camRight_tanY[4];
    float camUp_near[4];
    float camFwd_far[4];
    float sunDir_int[4];
    float sunCol_bias[4];
    float shOrigin_halfE[4];
    float shRight_dSpan[4];
    float shUp_shRes[4];
    float shFwd_skyB[4];
    float gridMin_giStr[4];
    float gridInv_expo[4];
    float probeInv_discMul[4];
    float fineInv_alpha[4];
    float breachSphere[4];
    uint32_t dims[4];
    uint32_t counts[4];
    uint32_t passCfg[4];
};
static_assert(sizeof(BenchCB) == 512, "BenchCB expected 512 bytes (256-byte aligned)");

// Exact Constant Buffer Layout for Benchmark 3 (Matches shaders.hlsl BENCH3 WaveCB b0)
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
};
static_assert(sizeof(WaveCB) == 512, "WaveCB expected 512 bytes (256-byte aligned)");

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

struct StatsSummary {
    double median = 0.0;
    double mean = 0.0;
    double p10 = 0.0;
    double p90 = 0.0;
    double roundSpread = 0.0; // max(roundMed) - min(roundMed)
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

// ============================================================ Camera & Lighting Helpers
struct CameraPreset {
    const char* name;
    float pos[3];
    float yaw, pitch;
};

static void fillCameraCB(BenchCB& cb, const CameraPreset& cam, uint32_t W, uint32_t H) {
    float cp = std::cos(cam.pitch), sp = std::sin(cam.pitch);
    float cy = std::cos(cam.yaw), sy = std::sin(cam.yaw);
    float fwd[3] = { cp * cy, sp, cp * sy };
    float right[3] = { -sy, 0.0f, cy };
    float up[3] = {
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0]
    };
    float fovY = 1.02f, nearP = 0.08f, farP = 90.0f;
    float aspect = static_cast<float>(W) / static_cast<float>(H);
    float tanY = std::tan(fovY * 0.5f);
    float tanX = tanY * aspect;
    float f = 1.0f / tanY;

    float rx = -(right[0] * cam.pos[0] + right[1] * cam.pos[1] + right[2] * cam.pos[2]);
    float uy = -(up[0] * cam.pos[0] + up[1] * cam.pos[1] + up[2] * cam.pos[2]);
    float zz = -(fwd[0] * cam.pos[0] + fwd[1] * cam.pos[1] + fwd[2] * cam.pos[2]);
    float a = farP / (farP - nearP), b = -(farP * nearP) / (farP - nearP);

    // Column-major matching HLSL mul(vp, float4(p, 1))
    float vpCol[16] = {
        right[0] * f / aspect, up[0] * f, fwd[0] * a, fwd[0],
        right[1] * f / aspect, up[1] * f, fwd[1] * a, fwd[1],
        right[2] * f / aspect, up[2] * f, fwd[2] * a, fwd[2],
        rx * f / aspect,       uy * f,    zz * a + b, zz
    };
    std::memcpy(cb.vp, vpCol, sizeof(vpCol));
    cb.camPos_tanX[0] = cam.pos[0]; cb.camPos_tanX[1] = cam.pos[1]; cb.camPos_tanX[2] = cam.pos[2]; cb.camPos_tanX[3] = tanX;
    cb.camRight_tanY[0] = right[0]; cb.camRight_tanY[1] = right[1]; cb.camRight_tanY[2] = right[2]; cb.camRight_tanY[3] = tanY;
    cb.camUp_near[0] = up[0]; cb.camUp_near[1] = up[1]; cb.camUp_near[2] = up[2]; cb.camUp_near[3] = nearP;
    cb.camFwd_far[0] = fwd[0]; cb.camFwd_far[1] = fwd[1]; cb.camFwd_far[2] = fwd[2]; cb.camFwd_far[3] = farP;
    cb.dims[0] = W; cb.dims[1] = H;
    cb.dims[2] = (W + 15u) / 16u; cb.dims[3] = (H + 15u) / 16u;
}

static void fillLightingAndGridCB(BenchCB& cb, const float gMin[3], const float gMax[3], uint32_t nEval, uint32_t nBitSurf, uint32_t nPackets, uint32_t maxRefs) {
    const float elev = 62.0f * 3.14159265f / 180.0f;
    const float azim = 28.0f * 3.14159265f / 180.0f;
    float sunDir[3] = { std::cos(elev) * std::sin(azim), std::sin(elev), std::cos(elev) * std::cos(azim) };
    float shFwd[3] = { -sunDir[0], -sunDir[1], -sunDir[2] };
    float upRef[3] = { 0.0f, 1.0f, 0.0f };
    float rx = upRef[1] * shFwd[2] - upRef[2] * shFwd[1];
    float ry = upRef[2] * shFwd[0] - upRef[0] * shFwd[2];
    float rz = upRef[0] * shFwd[1] - upRef[1] * shFwd[0];
    float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    float shRight[3] = { rx / rl, ry / rl, rz / rl };
    float shUp[3] = {
        shFwd[1] * shRight[2] - shFwd[2] * shRight[1],
        shFwd[2] * shRight[0] - shFwd[0] * shRight[2],
        shFwd[0] * shRight[1] - shFwd[1] * shRight[0]
    };

    cb.sunDir_int[0] = sunDir[0]; cb.sunDir_int[1] = sunDir[1]; cb.sunDir_int[2] = sunDir[2]; cb.sunDir_int[3] = 4.2f;
    cb.sunCol_bias[0] = 1.0f; cb.sunCol_bias[1] = 0.91f; cb.sunCol_bias[2] = 0.76f; cb.sunCol_bias[3] = 0.0022f;
    cb.shOrigin_halfE[0] = -0.5f; cb.shOrigin_halfE[1] = 5.2f; cb.shOrigin_halfE[2] = -0.3f; cb.shOrigin_halfE[3] = 18.5f;
    cb.shRight_dSpan[0] = shRight[0]; cb.shRight_dSpan[1] = shRight[1]; cb.shRight_dSpan[2] = shRight[2]; cb.shRight_dSpan[3] = 36.0f;
    cb.shUp_shRes[0] = shUp[0]; cb.shUp_shRes[1] = shUp[1]; cb.shUp_shRes[2] = shUp[2]; cb.shUp_shRes[3] = 2048.0f;
    cb.shFwd_skyB[0] = shFwd[0]; cb.shFwd_skyB[1] = shFwd[1]; cb.shFwd_skyB[2] = shFwd[2]; cb.shFwd_skyB[3] = 0.95f;

    float span[3] = { gMax[0] - gMin[0], gMax[1] - gMin[1], gMax[2] - gMin[2] };
    cb.gridMin_giStr[0] = gMin[0]; cb.gridMin_giStr[1] = gMin[1]; cb.gridMin_giStr[2] = gMin[2]; cb.gridMin_giStr[3] = 1.0f;
    cb.gridInv_expo[0] = 32.0f / span[0]; cb.gridInv_expo[1] = 16.0f / span[1]; cb.gridInv_expo[2] = 24.0f / span[2]; cb.gridInv_expo[3] = 2.0f;
    cb.probeInv_discMul[0] = 48.0f / span[0]; cb.probeInv_discMul[1] = 24.0f / span[1]; cb.probeInv_discMul[2] = 36.0f / span[2]; cb.probeInv_discMul[3] = 1.24f;
    cb.fineInv_alpha[0] = 128.0f / span[0]; cb.fineInv_alpha[1] = 64.0f / span[1]; cb.fineInv_alpha[2] = 96.0f / span[2]; cb.fineInv_alpha[3] = 0.14f;
    cb.breachSphere[0] = 0.0f; cb.breachSphere[1] = 0.0f; cb.breachSphere[2] = 0.0f; cb.breachSphere[3] = 0.0f;
    cb.counts[0] = nEval; cb.counts[1] = nBitSurf; cb.counts[2] = nPackets; cb.counts[3] = maxRefs;
    cb.passCfg[0] = 0; cb.passCfg[1] = 1; cb.passCfg[2] = 1; cb.passCfg[3] = 0;
}

static void fillWaveCB(WaveCB& cb, const CameraPreset& cam, uint32_t W, uint32_t H,
                       const WavePktFileHeader& hdr, uint32_t maxRefs, float nearOverride) {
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

    const uint32_t tx = (W + 15u) / 16u;
    const uint32_t ty = (H + 15u) / 16u;

    cb.camPos_tanX[0] = cam.pos[0]; cb.camPos_tanX[1] = cam.pos[1]; cb.camPos_tanX[2] = cam.pos[2]; cb.camPos_tanX[3] = tanX;
    cb.camRight_tanY[0] = right[0]; cb.camRight_tanY[1] = right[1]; cb.camRight_tanY[2] = right[2]; cb.camRight_tanY[3] = tanY;
    cb.camUp_near[0] = up[0]; cb.camUp_near[1] = up[1]; cb.camUp_near[2] = up[2]; cb.camUp_near[3] = nearOverride;
    cb.camFwd_far[0] = fwd[0]; cb.camFwd_far[1] = fwd[1]; cb.camFwd_far[2] = fwd[2]; cb.camFwd_far[3] = farP;

    cb.view_dims[0] = static_cast<float>(W); cb.view_dims[1] = static_cast<float>(H);
    cb.view_dims[2] = static_cast<float>(tx); cb.view_dims[3] = static_cast<float>(ty);
    cb.wave_cfg[0] = hdr.K; cb.wave_cfg[1] = 0.0f; cb.wave_cfg[2] = hdr.footMul; cb.wave_cfg[3] = hdr.discMul;
    cb.test_cfg[0] = hdr.thr; cb.test_cfg[1] = hdr.graze; cb.test_cfg[2] = hdr.agree; cb.test_cfg[3] = hdr.steep;
    cb.opt_cfg[0] = static_cast<float>(hdr.nPkts); cb.opt_cfg[1] = static_cast<float>(maxRefs);
    cb.opt_cfg[2] = hdr.gateCos; cb.opt_cfg[3] = 1.0f; // shadowOn = 1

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
    cb.env_cfg[0] = 1.15f; // exposure matching resonant/sponza.html default
    cb.env_cfg[1] = 1.0f;  // uvOn = 1
    cb.env_cfg[2] = 512.0f * 2.0f * tanY / static_cast<float>(H);
    cb.env_cfg[3] = 0.0f;

    cb.dims_u[0] = W; cb.dims_u[1] = H; cb.dims_u[2] = tx; cb.dims_u[3] = ty;
    cb.counts_u[0] = hdr.nPkts; cb.counts_u[1] = maxRefs; cb.counts_u[2] = 2u; cb.counts_u[3] = 0u;
}

// ============================================================ DX12 Context Wrapper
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

    bool hasRaytracing11 = false;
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
            } else {
                fprintf(stderr, "WARNING: D3D12GetDebugInterface failed (Graphics Tools not installed?).\n");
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
            fprintf(stderr, "FATAL: No DX12 Feature Level 12.1 hardware GPU found.\n");
            std::exit(1);
        }
        if (enableDebug) {
            device->QueryInterface(IID_PPV_ARGS(&infoQueue));
        }
        char nameBuf[256] = {};
        WideCharToMultiByte(CP_UTF8, 0, adapterDesc.Description, -1, nameBuf, sizeof(nameBuf), nullptr, nullptr);
        gpuName = nameBuf;

        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5{};
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)));
        hasRaytracing11 = (opt5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1);

        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)));
        hasSM66 = (sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6);

        D3D12_FEATURE_DATA_D3D12_OPTIONS9 opt9{};
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &opt9, sizeof(opt9)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
        HR_CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)));
        hasAtomicInt64 = (opt9.AtomicInt64OnTypedResourceSupported != FALSE) || (opt1.Int64ShaderOps != FALSE);
        waveLaneMin = opt1.WaveLaneCountMin;

        if (!hasRaytracing11 || !hasSM66) {
            fprintf(stderr, "FATAL: GPU lacks DXR 1.1 (%d) or SM 6.6 (%d)\n", hasRaytracing11, hasSM66);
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

        // Timestamp query heap + readback
        D3D12_QUERY_HEAP_DESC thd{};
        thd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        thd.Count = MAX_TS;
        HR_CHECK(device->CreateQueryHeap(&thd, IID_PPV_ARGS(&tsHeap)));
        tsReadback = createBuffer(MAX_TS * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        // Descriptor heaps
        D3D12_DESCRIPTOR_HEAP_DESC shd{};
        shd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        shd.NumDescriptors = 256;
        shd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        HR_CHECK(device->CreateDescriptorHeap(&shd, IID_PPV_ARGS(&srvHeap)));
        srvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        D3D12_DESCRIPTOR_HEAP_DESC rhd{};
        rhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        rhd.NumDescriptors = 16;
        HR_CHECK(device->CreateDescriptorHeap(&rhd, IID_PPV_ARGS(&rtvHeap)));
        rtvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

        D3D12_DESCRIPTOR_HEAP_DESC dhd{};
        dhd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        dhd.NumDescriptors = 16;
        HR_CHECK(device->CreateDescriptorHeap(&dhd, IID_PPV_ARGS(&dsvHeap)));
        dsvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

        // Shared Root Signature: b0 (inline CBV), SRV table t0..t16, UAV table u0..u11, static samplers s0, s1
        D3D12_DESCRIPTOR_RANGE srvRange{};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 17;
        srvRange.BaseShaderRegister = 0;
        srvRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 12;
        uavRange.BaseShaderRegister = 0;
        uavRange.OffsetInDescriptorsFromTableStart = 0;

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

        // Command signature for DispatchIndirect
        D3D12_INDIRECT_ARGUMENT_DESC argDesc{};
        argDesc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC csd{};
        csd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        csd.NumArgumentDescs = 1;
        csd.pArgumentDescs = &argDesc;
        HR_CHECK(device->CreateCommandSignature(&csd, nullptr, IID_PPV_ARGS(&dispatchIndirectSig)));

        // CB upload pool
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

        // DX12 spec: DEFAULT-heap buffers always start in COMMON (except RTAS); transition explicitly if a different initial state is requested.
        D3D12_RESOURCE_STATES createState = initState;
        bool needTransition = false;
        if (heap == D3D12_HEAP_TYPE_DEFAULT && initState != D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) {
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
            std::memcpy(outTight.data() + static_cast<size_t>(y) * W * bpp, p + y * rowPitch, static_cast<size_t>(W) * bpp);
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

    void createStructSRV(UINT slot, ID3D12Resource* buf, UINT count, UINT stride) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = count;
        d.Buffer.StructureByteStride = stride;
        device->CreateShaderResourceView(buf, &d, srvCpu(slot));
    }

    void createStructUAV(UINT slot, ID3D12Resource* buf, UINT count, UINT stride) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = count;
        d.Buffer.StructureByteStride = stride;
        device->CreateUnorderedAccessView(buf, nullptr, &d, srvCpu(slot));
    }

    void createTlasSRV(UINT slot, ID3D12Resource* tlas) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.RaytracingAccelerationStructure.Location = tlas->GetGPUVirtualAddress();
        device->CreateShaderResourceView(nullptr, &d, srvCpu(slot));
    }

    ComPtr<ID3D12PipelineState> createComputePSO(const std::string& dxilPath) {
        auto blob = readBinaryFile(dxilPath);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rootSig.Get();
        d.CS = { blob.data(), blob.size() };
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
        return static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(tsFreq);
    }
};

// ============================================================ DXR Acceleration Structure Bundle
struct DxrAsBundle {
    ComPtr<ID3D12Resource> blas;
    ComPtr<ID3D12Resource> blasScratch;
    ComPtr<ID3D12Resource> tlas;
    ComPtr<ID3D12Resource> tlasScratch;
    ComPtr<ID3D12Resource> instBuf;
    uint64_t blasBytes = 0;
    uint64_t blasScratchBytes = 0;
    uint64_t blasUpdateScratchBytes = 0;
    uint64_t tlasBytes = 0;
    uint64_t tlasScratchBytes = 0;
    uint32_t numGeoms = 0;
    D3D12_RAYTRACING_GEOMETRY_DESC geomDescs[2]{};
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS baseBlasFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasInputs{};

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS makeBlasInputs(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flagsOverride) const {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{};
        in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        in.Flags = flagsOverride;
        in.NumDescs = numGeoms;
        in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        in.pGeometryDescs = geomDescs;
        return in;
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS makeBlasInputs() const {
        return makeBlasInputs(baseBlasFlags);
    }
};

// Build 2-geometry BLAS: geom[0] = opaque triangles (OPAQUE flag unless allNonOpaque), geom[1] = alpha-masked triangles (NONE flag for inline alpha-test!)
static DxrAsBundle buildDxrAS(Dx12Ctx& dx, ID3D12Resource* vertBuf, uint32_t nOpaqueTris, uint32_t nAlphaMaskTris,
                              D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS blasFlags,
                              bool allNonOpaque = false) {
    DxrAsBundle as{};
    as.baseBlasFlags = blasFlags;
    D3D12_GPU_VIRTUAL_ADDRESS baseAddr = vertBuf->GetGPUVirtualAddress();

    as.numGeoms = 0;
    if (nOpaqueTris > 0) {
        auto& g = as.geomDescs[as.numGeoms++];
        g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        g.Flags = allNonOpaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_NONE : D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        g.Triangles.VertexBuffer.StartAddress = baseAddr;
        g.Triangles.VertexBuffer.StrideInBytes = 12;
        g.Triangles.VertexCount = nOpaqueTris * 3u;
        g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    }
    if (nAlphaMaskTris > 0) {
        auto& g = as.geomDescs[as.numGeoms++];
        g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        g.Triangles.VertexBuffer.StartAddress = baseAddr + static_cast<uint64_t>(nOpaqueTris) * 3ull * 12ull;
        g.Triangles.VertexBuffer.StrideInBytes = 12;
        g.Triangles.VertexCount = nAlphaMaskTris * 3u;
        g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    }

    auto bIn = as.makeBlasInputs();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bInfo{};
    dx.device->GetRaytracingAccelerationStructurePrebuildInfo(&bIn, &bInfo);
    as.blasBytes = alignUp(bInfo.ResultDataMaxSizeInBytes, 256);
    as.blasScratchBytes = alignUp(std::max(bInfo.ScratchDataSizeInBytes, bInfo.UpdateScratchDataSizeInBytes), 256);
    as.blasUpdateScratchBytes = alignUp(bInfo.UpdateScratchDataSizeInBytes, 256);

    as.blas = dx.createBuffer(as.blasBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    as.blasScratch = dx.createBuffer(as.blasScratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    D3D12_RAYTRACING_INSTANCE_DESC inst{};
    inst.Transform[0][0] = 1.0f; inst.Transform[1][1] = 1.0f; inst.Transform[2][2] = 1.0f;
    inst.InstanceMask = 0xFF;
    inst.AccelerationStructure = as.blas->GetGPUVirtualAddress();
    as.instBuf = dx.uploadBufferData(&inst, sizeof(inst), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    as.tlasInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    as.tlasInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    as.tlasInputs.NumDescs = 1;
    as.tlasInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    as.tlasInputs.InstanceDescs = as.instBuf->GetGPUVirtualAddress();

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tInfo{};
    dx.device->GetRaytracingAccelerationStructurePrebuildInfo(&as.tlasInputs, &tInfo);
    as.tlasBytes = alignUp(tInfo.ResultDataMaxSizeInBytes, 256);
    as.tlasScratchBytes = alignUp(std::max(tInfo.ScratchDataSizeInBytes, tInfo.UpdateScratchDataSizeInBytes), 256);

    as.tlas = dx.createBuffer(as.tlasBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    as.tlasScratch = dx.createBuffer(as.tlasScratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    dx.resetCmd();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bDesc{};
    bDesc.DestAccelerationStructureData = as.blas->GetGPUVirtualAddress();
    bDesc.Inputs = as.makeBlasInputs();
    bDesc.ScratchAccelerationStructureData = as.blasScratch->GetGPUVirtualAddress();
    dx.cmd->BuildRaytracingAccelerationStructure(&bDesc, 0, nullptr);
    dx.uavBarrier(as.blas.Get());

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tDesc{};
    tDesc.DestAccelerationStructureData = as.tlas->GetGPUVirtualAddress();
    tDesc.Inputs = as.tlasInputs;
    tDesc.ScratchAccelerationStructureData = as.tlasScratch->GetGPUVirtualAddress();
    dx.cmd->BuildRaytracingAccelerationStructure(&tDesc, 0, nullptr);
    dx.uavBarrier(as.tlas.Get());
    dx.execAndWait();

    return as;
}

static void writePPM(const std::string& path, uint32_t W, uint32_t H, const std::vector<uint8_t>& rgba) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
    for (size_t i = 0, n = static_cast<size_t>(W) * H; i < n; i++) {
        rgb[i * 3u] = rgba[i * 4u];
        rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
}

static std::string getExeDir() {
    char buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf, len);
    for (char& c : p) if (c == '\\') c = '/';
    size_t slash = p.find_last_of('/');
    return (slash != std::string::npos) ? p.substr(0, slash + 1) : "./";
}

// ============================================================ Main Benchmark Harness
int main(int argc, char** argv) {
    bool enableDebug = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--debug") == 0) enableDebug = true;
    }
    auto tStartAll = std::chrono::steady_clock::now();
    std::string baseDir = getExeDir();
    std::string dxilDir = baseDir + "dxil/";
    std::string sponzaDir = baseDir + "../../thread/external/sponza/";

    printf("=== Native RTX 5080 DirectX 12 DXR 1.1 + HLSL SM 6.6 Benchmark ===\n");

    Dx12Ctx dx;
    dx.init(enableDebug);
    printf("GPU: %s (VRAM: %.2f GB, tsFreq: %llu Hz, WaveMin: %u, DXR1.1: %d, SM6.6: %d, Int64Atomics: %d)\n",
           dx.gpuName.c_str(),
           static_cast<double>(dx.adapterDesc.DedicatedVideoMemory) / (1024.0 * 1024.0 * 1024.0),
           static_cast<unsigned long long>(dx.tsFreq),
           dx.waveLaneMin, dx.hasRaytracing11, dx.hasSM66, dx.hasAtomicInt64);

    // 1. Load Khronos Sponza glTF + 25 Textures
    SponzaScene sc;
    if (!loadSponzaGltf(sponzaDir, sc)) return 1;
    printf("Loaded Sponza: %u triangles (%u opaque, %u alpha-mask), %zu textures (512x512), bounds [%.2f,%.2f,%.2f]..[%.2f,%.2f,%.2f]\n",
           sc.nT, sc.nOpaque, sc.nAlphaMask, sc.texs.size(), sc.bMin[0], sc.bMin[1], sc.bMin[2], sc.bMax[0], sc.bMax[1], sc.bMax[2]);

    float gMin[3] = { sc.bMin[0] - 0.5f, sc.bMin[1] - 0.5f, sc.bMin[2] - 0.5f };
    float gMax[3] = { sc.bMax[0] + 0.5f, sc.bMax[1] + 0.5f, sc.bMax[2] + 0.5f };

    // 2. Scatter 7,340 Eval Surfels, Build 128x64x96 64-Bit Brick Grid, Scatter ~320k Wave Packets
    auto evalSet = scatterEvalSurfels(sc, gMin, gMax, 8192, 4.0f);
    uint32_t NK = static_cast<uint32_t>(evalSet.surfels.size());
    printf("Scattered %u eval surfels (discR=%.3f m)\n", NK, evalSet.discR);

    auto bitGrid = buildBitSurfelGrid(sc, gMin, gMax);
    printf("Built 128x64x96 Bit-Surfel Grid: %u occupied cells, %u oriented surfels\n", bitGrid.occCells, bitGrid.nSurfels);

    auto packets = scatterSponzaPackets(sc, 320000);
    uint32_t nPackets = static_cast<uint32_t>(packets.size());
    printf("Scattered %u anisotropic clipped point-splatting packets (Benchmark 2)\n", nPackets);

    // Load exact exported browser default wave packets (347,305 packets from resonant/sponza.html)
    WavePacketSet waveSet;
    const std::string waveBinPath = baseDir + "sponza_default_packets.bin";
    if (!loadWavePacketsBin(waveBinPath, waveSet)) {
        fprintf(stderr, "FATAL: missing %s — run `node native/dxr_bench/export_browser_ref.mjs` first.\n", waveBinPath.c_str());
        return 1;
    }
    uint32_t nWavePkts = waveSet.hdr.nPkts;
    auto waveBench2Pkts = wavePacketsToBench2Packets(waveSet);
    printf("Loaded exported browser default packets: %u wave packets (K=%.3f, discMul=%.2f, footMul=%.2f, near=%.2f, flags=%u)\n",
           nWavePkts, waveSet.hdr.K, waveSet.hdr.discMul, waveSet.hdr.footMul, waveSet.hdr.nearP, waveSet.hdr.flags);

    // 3. Upload Sponza Texture Array (512x512xN, 1 mip for exact graphics/compute parity)
    uint32_t numTex = static_cast<uint32_t>(sc.texs.size());
    D3D12_RESOURCE_DESC atlasDesc{};
    atlasDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    atlasDesc.Width = 512;
    atlasDesc.Height = 512;
    atlasDesc.DepthOrArraySize = static_cast<UINT16>(numTex);
    atlasDesc.MipLevels = 1;
    atlasDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    atlasDesc.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES defHeap{}; defHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> atlasTex;
    HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &atlasDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&atlasTex)));

    uint64_t texRowPitch = alignUp(512u * 4u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    uint64_t sliceBytes = texRowPitch * 512u;
    auto texUpload = dx.createBuffer(sliceBytes * numTex, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        uint8_t* dst = nullptr;
        D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(texUpload->Map(0, &rr, reinterpret_cast<void**>(&dst)));
        for (uint32_t i = 0; i < numTex; i++) {
            for (uint32_t y = 0; y < 512u; y++) {
                std::memcpy(dst + i * sliceBytes + y * texRowPitch, sc.texs[i].px.data() + y * 512u * 4u, 512u * 4u);
            }
        }
        texUpload->Unmap(0, nullptr);
    }
    dx.resetCmd();
    for (uint32_t i = 0; i < numTex; i++) {
        D3D12_TEXTURE_COPY_LOCATION dLoc{};
        dLoc.pResource = atlasTex.Get();
        dLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dLoc.SubresourceIndex = i;
        D3D12_TEXTURE_COPY_LOCATION sLoc{};
        sLoc.pResource = texUpload.Get();
        sLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        sLoc.PlacedFootprint.Offset = i * sliceBytes;
        sLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sLoc.PlacedFootprint.Footprint.Width = 512;
        sLoc.PlacedFootprint.Footprint.Height = 512;
        sLoc.PlacedFootprint.Footprint.Depth = 1;
        sLoc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(texRowPitch);
        dx.cmd->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, nullptr);
    }
    dx.transition(atlasTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    dx.execAndWait();

    // 3b. Upload Full 10-Mip Sponza Texture Array (512^2..1^2) for Benchmark 3 (exact parity with resonant/sponza.html!)
    // Keeps Benchmark 1 & 2's 1-mip atlasTex untouched so all existing RESULTS.json rows stay unchanged.
    const uint32_t ATLAS_MIPS = 10u; // log2(512) + 1
    ComPtr<ID3D12Resource> atlasMipTex;
    {
        D3D12_RESOURCE_DESC md = atlasDesc;
        md.MipLevels = static_cast<UINT16>(ATLAS_MIPS);
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &md, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&atlasMipTex)));

        // Compute total upload footprint for all slices x mips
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

    // 4. Upload Geometry, DXR BLAS/TLAS (Static FAST_TRACE, ALLOW_UPDATE, and Breached)
    auto vboBuf = dx.uploadBufferData(sc.vbo.data(), sc.vbo.size() * sizeof(TriVertex), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    auto blasPosStaticBuf = dx.uploadBufferData(sc.blasPos.data(), sc.blasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto triDataBuf = dx.uploadBufferData(sc.triData.data(), sc.triData.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Carve a 3.0 m diameter (radius = 1.50 m) wall/arch opening in Sponza's south upper arcade [-1.20, 4.80, 2.50]
    // so sunlight (elev 62 deg, azim 28 deg) floods into the shadowed south colonnade below.
    const float breachCenter[3] = { -1.20f, 4.80f, 2.50f };
    const float breachRad = 1.50f; // exact 3.0 m diameter wall opening
    uint32_t breachedTriCount = 0;
    for (uint32_t t = 0; t < sc.nT; t++) {
        size_t o = static_cast<size_t>(t) * 9u;
        bool inside = false;
        for (int k = 0; k < 3 && !inside; k++) {
            float dxB = sc.pos[o + k * 3] - breachCenter[0];
            float dyB = sc.pos[o + k * 3 + 1] - breachCenter[1];
            float dzB = sc.pos[o + k * 3 + 2] - breachCenter[2];
            if (dxB * dxB + dyB * dyB + dzB * dzB < breachRad * breachRad) inside = true;
        }
        if (inside) breachedTriCount++;
    }
    printf("Dynamic 3.0 m wall opening at [%.2f, %.2f, %.2f] r=%.2f m intersects %u triangles\n",
           breachCenter[0], breachCenter[1], breachCenter[2], breachRad, breachedTriCount);

    auto asStatic = buildDxrAS(dx, blasPosStaticBuf.Get(), sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, false);
    auto asUpdate = buildDxrAS(dx, blasPosStaticBuf.Get(), sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE, false);
    auto asFastBuild = buildDxrAS(dx, blasPosStaticBuf.Get(), sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
    auto asBreached = buildDxrAS(dx, blasPosStaticBuf.Get(), sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, true);

    printf("DXR BLAS (FAST_TRACE): %.2f MB | TLAS: %.3f MB | Verts+TriData: %.2f MB\n",
           asStatic.blasBytes / 1048576.0, asStatic.tlasBytes / 1048576.0,
           (sc.blasPos.size() * 4.0 + sc.triData.size() * sizeof(TriData)) / 1048576.0);

    // 5. Upload Benchmark 1 Buffers
    auto evalSurfelBuf = dx.uploadBufferData(evalSet.surfels.data(), evalSet.surfels.size() * sizeof(EvalSurfel), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    std::vector<uint32_t> giAuxData;
    giAuxData.insert(giAuxData.end(), evalSet.cellRanges.begin(), evalSet.cellRanges.end());
    giAuxData.insert(giAuxData.end(), evalSet.cellIdx.begin(), evalSet.cellIdx.end());
    auto giAuxBuf = dx.uploadBufferData(giAuxData.data(), giAuxData.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto bitFineLiveU32Buf = dx.uploadBufferData(bitGrid.fineMaskU32.data(), bitGrid.fineMaskU32.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bitFineStaticU32Buf = dx.uploadBufferData(bitGrid.fineMaskU32.data(), bitGrid.fineMaskU32.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitFineLive64Buf = dx.uploadBufferData(bitGrid.fineMaskU64.data(), bitGrid.fineMaskU64.size() * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bitFineStatic64Buf = dx.uploadBufferData(bitGrid.fineMaskU64.data(), bitGrid.fineMaskU64.size() * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitCoarse32Buf = dx.uploadBufferData(bitGrid.coarseMask32.data(), bitGrid.coarseMask32.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bitBrickBaseBuf = dx.uploadBufferData(bitGrid.brickBase.data(), bitGrid.brickBase.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto occCellRangeBuf = dx.uploadBufferData(bitGrid.occCellRange.data(), bitGrid.occCellRange.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfGeomBuf = dx.uploadBufferData(bitGrid.bitSurfGeom.data(), bitGrid.bitSurfGeom.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfCellBuf = dx.uploadBufferData(bitGrid.bitSurfCell.data(), bitGrid.bitSurfCell.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfRadBuf = dx.createBuffer(std::max<uint64_t>(bitGrid.nSurfels, 1u) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const uint32_t P_PROBES = 48u * 24u * 36u;
    auto probeGridBuf = dx.createBuffer(P_PROBES * 6ull * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto giIrradBuf = dx.createBuffer(NK * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto ptAccumBuf = dx.createBuffer(NK * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto directSunBuf = dx.createBuffer(NK * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // 6. Create 2048x2048 Sun Shadow Map (D32_FLOAT + R32_FLOAT SRV)
    ComPtr<ID3D12Resource> shadowMapTex;
    {
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = 2048; d.Height = 2048; d.DepthOrArraySize = 1; d.MipLevels = 1;
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.SampleDesc.Count = 1;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE cv{};
        cv.Format = DXGI_FORMAT_D32_FLOAT;
        cv.DepthStencil.Depth = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv, IID_PPV_ARGS(&shadowMapTex)));

        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
        dsv.Format = DXGI_FORMAT_D32_FLOAT;
        dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dx.device->CreateDepthStencilView(shadowMapTex.Get(), &dsv, dx.dsvCpu(0));
    }

    // 7. Upload Benchmark 2 + Benchmark 3 Buffers + Render Targets (1280x800 and 1920x1080)
    const uint32_t MAX_TILE_REFS = 16777216u;
    const uint32_t MAX_TILE_SLOTS = ((1920u + 15u) / 16u) * ((1080u + 15u) / 16u) * 8u; // 120 * 68 * 8 = 65,280
    const uint32_t MAX_LARGE_PKTS = std::max<uint32_t>(std::max<uint32_t>(nPackets, nWavePkts), 384000u);
    auto pktBuf = dx.uploadBufferData(packets.data(), packets.size() * sizeof(Packet), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto wavePktBuf = dx.uploadBufferData(waveSet.pkts.data(), waveSet.pkts.size() * sizeof(WavePacketRaw), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto waveUvBuf = dx.uploadBufferData(waveSet.uvs.data(), waveSet.uvs.size() * sizeof(WavePktUv), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto waveBench2PktBuf = dx.uploadBufferData(waveBench2Pkts.data(), waveBench2Pkts.size() * sizeof(Packet), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto waveEvalBuf = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 48ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto waveClipBuf = dx.createBuffer(static_cast<uint64_t>(nWavePkts) * 32ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileCountsBuf = dx.createBuffer(MAX_TILE_SLOTS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileOffsetsBuf = dx.createBuffer((MAX_TILE_SLOTS + 1ull) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileCursorsBuf = dx.createBuffer(MAX_TILE_SLOTS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tilePktsBuf = dx.createBuffer(MAX_TILE_REFS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto blockSumsBuf = dx.createBuffer(512ull * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto projBoundsBuf = dx.createBuffer(static_cast<uint64_t>(MAX_LARGE_PKTS) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto visCountBuf = dx.createBuffer(256ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto largePktIdsBuf = dx.createBuffer(static_cast<uint64_t>(MAX_LARGE_PKTS) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto statsBuf = dx.createBuffer(256ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    struct ResTargets {
        uint32_t W, H;
        ComPtr<ID3D12Resource> visBuf;       // W * H * 8 bytes (uint64_t)
        ComPtr<ID3D12Resource> outColor;     // RGBA8_UNORM (UAV + RTV)
        ComPtr<ID3D12Resource> outDepth;     // R32_FLOAT (UAV)
        ComPtr<ID3D12Resource> hwDepth;      // D32_FLOAT (DSV)
        UINT rtvIdx;
        UINT dsvIdx;
    };
    auto createResTargets = [&](uint32_t W, uint32_t H, UINT rtvIdx, UINT dsvIdx) -> ResTargets {
        ResTargets rt{ W, H, nullptr, nullptr, nullptr, nullptr, rtvIdx, dsvIdx };
        rt.visBuf = dx.createBuffer(static_cast<uint64_t>(W) * H * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        D3D12_RESOURCE_DESC cd{};
        cd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        cd.Width = W; cd.Height = H; cd.DepthOrArraySize = 1; cd.MipLevels = 1;
        cd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        cd.SampleDesc.Count = 1;
        cd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_CLEAR_VALUE ccv{};
        ccv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        ccv.Color[0] = 0.25f; ccv.Color[1] = 0.45f; ccv.Color[2] = 0.78f; ccv.Color[3] = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &cd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &ccv, IID_PPV_ARGS(&rt.outColor)));
        dx.device->CreateRenderTargetView(rt.outColor.Get(), nullptr, dx.rtvCpu(rtvIdx));

        D3D12_RESOURCE_DESC dd{};
        dd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        dd.Width = W; dd.Height = H; dd.DepthOrArraySize = 1; dd.MipLevels = 1;
        dd.Format = DXGI_FORMAT_R32_FLOAT;
        dd.SampleDesc.Count = 1;
        dd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &dd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&rt.outDepth)));

        D3D12_RESOURCE_DESC hd{};
        hd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        hd.Width = W; hd.Height = H; hd.DepthOrArraySize = 1; hd.MipLevels = 1;
        hd.Format = DXGI_FORMAT_R32_TYPELESS;
        hd.SampleDesc.Count = 1;
        hd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE hcv{};
        hcv.Format = DXGI_FORMAT_D32_FLOAT;
        hcv.DepthStencil.Depth = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &hd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &hcv, IID_PPV_ARGS(&rt.hwDepth)));
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
        dsv.Format = DXGI_FORMAT_D32_FLOAT;
        dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dx.device->CreateDepthStencilView(rt.hwDepth.Get(), &dsv, dx.dsvCpu(dsvIdx));

        return rt;
    };

    auto rt800 = createResTargets(1280, 800, 0, 1);
    auto rt1080 = createResTargets(1920, 1080, 1, 2);

    // 8. Populate Descriptor Tables
    auto writeAtlasSRV = [&](UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2DArray.MipLevels = 1;
        d.Texture2DArray.ArraySize = numTex;
        dx.device->CreateShaderResourceView(atlasTex.Get(), &d, dx.srvCpu(slot));
    };
    auto writeShadowSRV = [&](UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        dx.device->CreateShaderResourceView(shadowMapTex.Get(), &d, dx.srvCpu(slot));
    };

    auto fillB1SrvTable = [&](UINT base, ID3D12Resource* tlas) {
        dx.createTlasSRV(base + 0, tlas);
        dx.createStructSRV(base + 1, triDataBuf.Get(), sc.nT, sizeof(TriData));
        writeAtlasSRV(base + 2);
        dx.createStructSRV(base + 3, evalSurfelBuf.Get(), NK, sizeof(EvalSurfel));
        dx.createStructSRV(base + 4, bitFineLiveU32Buf.Get(), 24576, 4);
        dx.createStructSRV(base + 5, bitFineStaticU32Buf.Get(), 24576, 4);
        dx.createStructSRV(base + 6, bitFineLive64Buf.Get(), 12288, 8);
        dx.createStructSRV(base + 7, bitFineStatic64Buf.Get(), 12288, 8);
        dx.createStructSRV(base + 8, bitCoarse32Buf.Get(), 384, 4);
        dx.createStructSRV(base + 9, bitBrickBaseBuf.Get(), 12288, 4);
        dx.createStructSRV(base + 10, occCellRangeBuf.Get(), std::max(1u, bitGrid.occCells), 4);
        dx.createStructSRV(base + 11, bitSurfGeomBuf.Get(), std::max(1u, bitGrid.nSurfels), 8);
        dx.createStructSRV(base + 12, bitSurfCellBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
        dx.createStructSRV(base + 13, bitSurfRadBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
        dx.createStructSRV(base + 14, probeGridBuf.Get(), P_PROBES * 6u, 8);
        writeShadowSRV(base + 15);
        dx.createStructSRV(base + 16, giAuxBuf.Get(), static_cast<UINT>(giAuxData.size()), 4);
    };
    const UINT B1_SRV_STATIC = 0;
    const UINT B1_UAV = 17;
    const UINT B1_SRV_BREACHED = 32;
    fillB1SrvTable(B1_SRV_STATIC, asStatic.tlas.Get());
    fillB1SrvTable(B1_SRV_BREACHED, asBreached.tlas.Get());

    dx.createStructUAV(B1_UAV + 0, giIrradBuf.Get(), NK, 16);
    dx.createStructUAV(B1_UAV + 1, ptAccumBuf.Get(), NK, 16);
    dx.createStructUAV(B1_UAV + 2, bitSurfRadBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructUAV(B1_UAV + 3, probeGridBuf.Get(), P_PROBES * 6u, 8);
    dx.createStructUAV(B1_UAV + 4, bitFineLiveU32Buf.Get(), 24576, 4);
    dx.createStructUAV(B1_UAV + 5, bitFineLive64Buf.Get(), 12288, 8);
    dx.createStructUAV(B1_UAV + 6, bitCoarse32Buf.Get(), 384, 4);
    dx.createStructUAV(B1_UAV + 7, directSunBuf.Get(), NK, 16);

    auto fillB2Tables = [&](UINT srvBase, UINT uavBase, const ResTargets& rt) {
        dx.createStructSRV(srvBase + 0, pktBuf.Get(), nPackets, sizeof(Packet));
        dx.createStructSRV(srvBase + 1, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        writeAtlasSRV(srvBase + 2);
        dx.createStructSRV(srvBase + 3, tilePktsBuf.Get(), MAX_TILE_REFS, 4);
        dx.createStructSRV(srvBase + 4, rt.visBuf.Get(), rt.W * rt.H, 8);
        dx.createStructSRV(srvBase + 5, largePktIdsBuf.Get(), MAX_LARGE_PKTS, 4);
        dx.createStructSRV(srvBase + 6, projBoundsBuf.Get(), MAX_LARGE_PKTS, 16);
        dx.createStructSRV(srvBase + 7, visCountBuf.Get(), 64, 4);
        dx.createStructSRV(srvBase + 14, probeGridBuf.Get(), P_PROBES * 6u, 8);
        writeShadowSRV(srvBase + 15);

        dx.createStructUAV(uavBase + 0, rt.visBuf.Get(), rt.W * rt.H, 8);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uCol{};
        uCol.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        uCol.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outColor.Get(), nullptr, &uCol, dx.srvCpu(uavBase + 1));
        D3D12_UNORDERED_ACCESS_VIEW_DESC uDep{};
        uDep.Format = DXGI_FORMAT_R32_FLOAT;
        uDep.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outDepth.Get(), nullptr, &uDep, dx.srvCpu(uavBase + 2));
        dx.createStructUAV(uavBase + 3, tileCountsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 4, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        dx.createStructUAV(uavBase + 5, tileCursorsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 6, tilePktsBuf.Get(), MAX_TILE_REFS, 4);
        dx.createStructUAV(uavBase + 7, blockSumsBuf.Get(), 512, 4);
        dx.createStructUAV(uavBase + 8, projBoundsBuf.Get(), MAX_LARGE_PKTS, 16);
        dx.createStructUAV(uavBase + 9, visCountBuf.Get(), 64, 4);
        dx.createStructUAV(uavBase + 10, largePktIdsBuf.Get(), MAX_LARGE_PKTS, 4);
        dx.createStructUAV(uavBase + 11, statsBuf.Get(), 64, 4);
    };
    const UINT B2_800_SRV = 64, B2_800_UAV = 81;
    const UINT B2_1080_SRV = 96, B2_1080_UAV = 113;
    fillB2Tables(B2_800_SRV, B2_800_UAV, rt800);
    fillB2Tables(B2_1080_SRV, B2_1080_UAV, rt1080);

    auto writeAtlasMipSRV = [&](UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2DArray.MipLevels = ATLAS_MIPS;
        d.Texture2DArray.ArraySize = numTex;
        dx.device->CreateShaderResourceView(atlasMipTex.Get(), &d, dx.srvCpu(slot));
    };

    auto fillB3Tables = [&](UINT srvBase, UINT uavBase, const ResTargets& rt) {
        dx.createStructSRV(srvBase + 0, wavePktBuf.Get(), nWavePkts, sizeof(WavePacketRaw));
        dx.createStructSRV(srvBase + 1, waveUvBuf.Get(), nWavePkts, sizeof(WavePktUv));
        writeAtlasMipSRV(srvBase + 2);
        dx.createStructSRV(srvBase + 3, waveEvalBuf.Get(), nWavePkts, 48);
        dx.createStructSRV(srvBase + 4, waveClipBuf.Get(), nWavePkts, 32);
        dx.createStructSRV(srvBase + 5, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        dx.createStructSRV(srvBase + 6, tilePktsBuf.Get(), MAX_TILE_REFS, 4);
        dx.createStructSRV(srvBase + 7, projBoundsBuf.Get(), MAX_LARGE_PKTS, 16);
        dx.createStructSRV(srvBase + 8, visCountBuf.Get(), 64, 4);
        dx.createStructSRV(srvBase + 9, waveBench2PktBuf.Get(), nWavePkts, sizeof(Packet));
        writeShadowSRV(srvBase + 15);

        dx.createStructUAV(uavBase + 0, waveEvalBuf.Get(), nWavePkts, 48);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uCol{};
        uCol.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        uCol.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outColor.Get(), nullptr, &uCol, dx.srvCpu(uavBase + 1));
        D3D12_UNORDERED_ACCESS_VIEW_DESC uDep{};
        uDep.Format = DXGI_FORMAT_R32_FLOAT;
        uDep.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outDepth.Get(), nullptr, &uDep, dx.srvCpu(uavBase + 2));
        dx.createStructUAV(uavBase + 3, tileCountsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 4, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        dx.createStructUAV(uavBase + 5, tileCursorsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 6, tilePktsBuf.Get(), MAX_TILE_REFS, 4);
        dx.createStructUAV(uavBase + 7, blockSumsBuf.Get(), 512, 4);
        dx.createStructUAV(uavBase + 8, projBoundsBuf.Get(), MAX_LARGE_PKTS, 16);
        dx.createStructUAV(uavBase + 9, visCountBuf.Get(), 64, 4);
        dx.createStructUAV(uavBase + 10, waveClipBuf.Get(), nWavePkts, 32);
        dx.createStructUAV(uavBase + 11, statsBuf.Get(), 64, 4);
    };
    const UINT B3_800_SRV = 128, B3_800_UAV = 145;
    const UINT B3_1080_SRV = 160, B3_1080_UAV = 177;
    fillB3Tables(B3_800_SRV, B3_800_UAV, rt800);
    fillB3Tables(B3_1080_SRV, B3_1080_UAV, rt1080);

    // 9. Create All Compute & Graphics PSOs
    auto psoDirectSun = dx.createComputePSO(dxilDir + "csDirectSun.dxil");
    auto psoPtGt512 = dx.createComputePSO(dxilDir + "csPtGt512.dxil");
    auto psoProbeBake = dx.createComputePSO(dxilDir + "csProbeBake.dxil");
    auto psoBitRelight = dx.createComputePSO(dxilDir + "csBitRelight.dxil");
    auto psoBitUpdateDyn = dx.createComputePSO(dxilDir + "csBitUpdateDyn.dxil");
    auto psoDxrGi8 = dx.createComputePSO(dxilDir + "csDxrGi8.dxil");
    auto psoDxrGi32 = dx.createComputePSO(dxilDir + "csDxrGi32.dxil");
    auto psoDxrGi32Breached = dx.createComputePSO(dxilDir + "csDxrGi32Breached.dxil");
    auto psoBitGiU32_8 = dx.createComputePSO(dxilDir + "csBitGiU32_8.dxil");
    auto psoBitGiU32_32 = dx.createComputePSO(dxilDir + "csBitGiU32_32.dxil");
    auto psoBitGiU64_8 = dx.createComputePSO(dxilDir + "csBitGiU64_8.dxil");
    auto psoBitGiU64_32 = dx.createComputePSO(dxilDir + "csBitGiU64_32.dxil");

    auto psoAtomicClear = dx.createComputePSO(dxilDir + "csAtomic64Clear.dxil");
    auto psoAtomicSplat = dx.createComputePSO(dxilDir + "csAtomic64Splat.dxil");
    auto psoAtomicPrepInd = dx.createComputePSO(dxilDir + "csAtomic64PrepIndirect.dxil");
    auto psoAtomicSplatLrg = dx.createComputePSO(dxilDir + "csAtomic64SplatLarge.dxil");
    auto psoAtomicResolve = dx.createComputePSO(dxilDir + "csAtomic64Resolve.dxil");

    auto psoTileClear = dx.createComputePSO(dxilDir + "csTileClear.dxil");
    auto psoTileProject = dx.createComputePSO(dxilDir + "csTileProject.dxil");
    auto psoTileScanBlock = dx.createComputePSO(dxilDir + "csTileScanBlock.dxil");
    auto psoTileScanTop = dx.createComputePSO(dxilDir + "csTileScanTop.dxil");
    auto psoTileScanAdd = dx.createComputePSO(dxilDir + "csTileScanAdd.dxil");
    auto psoTileBin = dx.createComputePSO(dxilDir + "csTileBin.dxil");
    auto psoTileResolve = dx.createComputePSO(dxilDir + "csTileResolve.dxil");

    // Benchmark 3 PSOs (Real Wave-Blended Packet Renderer wave_pkt + Direct-Sun Baselines)
    auto psoWaveClear = dx.createComputePSO(dxilDir + "csWaveClear.dxil");
    auto psoWaveScanBlock = dx.createComputePSO(dxilDir + "csWaveScanBlock.dxil");
    auto psoWaveScanTop = dx.createComputePSO(dxilDir + "csWaveScanTop.dxil");
    auto psoWaveScanAdd = dx.createComputePSO(dxilDir + "csWaveScanAdd.dxil");
    auto psoWaveBin = dx.createComputePSO(dxilDir + "csWaveBin.dxil");
    auto psoTileProjDir = dx.createComputePSO(dxilDir + "csTileProjectDirect.dxil");
    auto psoTileBinDir = dx.createComputePSO(dxilDir + "csTileBinDirect.dxil");
    auto psoTileResDir = dx.createComputePSO(dxilDir + "csTileResolveDirect.dxil");
    auto psoWaveProject = dx.createComputePSO(dxilDir + "csWaveProject.dxil");
    auto psoWaveResolve = dx.createComputePSO(dxilDir + "csWaveResolve.dxil");

    D3D12_INPUT_ELEMENT_DESC triLayout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 40, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };

    ComPtr<ID3D12PipelineState> psoShadow, psoHwTri, psoSky;
    {
        auto vsB = readBinaryFile(dxilDir + "vsShadow.dxil");
        auto psB = readBinaryFile(dxilDir + "psShadow.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        d.InputLayout = { triLayout, _countof(triLayout) };
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 0;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoShadow)));
    }
    {
        auto vsB = readBinaryFile(dxilDir + "vsHwTri.dxil");
        auto psB = readBinaryFile(dxilDir + "psHwTri.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        d.InputLayout = { triLayout, _countof(triLayout) };
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoHwTri)));
    }
    {
        auto vsB = readBinaryFile(dxilDir + "vsSky.dxil");
        auto psB = readBinaryFile(dxilDir + "psSky.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoSky)));
    }

    ComPtr<ID3D12PipelineState> psoTriShadow3, psoTriShadow3Opaque, psoPktShadow3, psoHwTriDirect, psoHwTriDirectOpaque, psoSkyDirect;
    {
        auto vsB = readBinaryFile(dxilDir + "vsTriShadow3.dxil");
        auto psB = readBinaryFile(dxilDir + "psTriShadow3.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        d.InputLayout = { triLayout, _countof(triLayout) };
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 0;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoTriShadow3)));
        // Depth-only (NULL PS) variant for the 227,327 opaque triangles
        d.PS = { nullptr, 0 };
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoTriShadow3Opaque)));
    }
    {
        auto vsB = readBinaryFile(dxilDir + "vsPktShadow3.dxil");
        auto psB = readBinaryFile(dxilDir + "psPktShadow3.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 0;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoPktShadow3)));
    }
    {
        auto vsB = readBinaryFile(dxilDir + "vsHwTriDirect.dxil");
        auto psB = readBinaryFile(dxilDir + "psHwTriDirect.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        d.InputLayout = { triLayout, _countof(triLayout) };
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoHwTriDirect)));
        auto psOpqB = readBinaryFile(dxilDir + "psHwTriDirectOpaque.dxil");
        d.PS = { psOpqB.data(), psOpqB.size() };
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoHwTriDirectOpaque)));
    }
    {
        auto vsB = readBinaryFile(dxilDir + "vsSkyDirect.dxil");
        auto psB = readBinaryFile(dxilDir + "psSkyDirect.dxil");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psoSkyDirect)));
    }

    D3D12_VERTEX_BUFFER_VIEW vbv{};
    vbv.BufferLocation = vboBuf->GetGPUVirtualAddress();
    vbv.SizeInBytes = static_cast<UINT>(sc.vbo.size() * sizeof(TriVertex));
    vbv.StrideInBytes = sizeof(TriVertex);

    BenchCB baseCB{};
    fillLightingAndGridCB(baseCB, gMin, gMax, NK, bitGrid.nSurfels, nPackets, MAX_TILE_REFS);
    baseCB.passCfg[3] = sc.nOpaque; // Geometry 1 triangle offset for DXR 1.1 2-geometry BLAS!

    // Helper: Render 2048x2048 Sun Shadow Map (tracks state of shadowMapTex)
    D3D12_RESOURCE_STATES shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    auto renderShadowMap = [&](const BenchCB& cb) {
        dx.resetCmd();
        dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        D3D12_VIEWPORT vp{ 0, 0, 2048, 2048, 0.0f, 1.0f };
        D3D12_RECT scR{ 0, 0, 2048, 2048 };
        dx.cmd->RSSetViewports(1, &vp);
        dx.cmd->RSSetScissorRects(1, &scR);
        auto dsvH = dx.dsvCpu(0);
        dx.cmd->ClearDepthStencilView(dsvH, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        dx.cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvH);
        dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoShadow.Get());
        dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(cb));
        dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(B2_800_SRV));
        dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        dx.cmd->IASetVertexBuffers(0, 1, &vbv);
        dx.cmd->DrawInstanced(sc.nT * 3u, 1, 0, 0);
        dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        dx.execAndWait();
    };
    renderShadowMap(baseCB);

    // ============================================================ BENCHMARK 1: DXR 1.1 HARDWARE RT CORES VS 96 KB 64-BIT BRICK SURFEL GI
    printf("\n--- Running Benchmark 1: DXR 1.1 Hardware RT Cores vs 96 KB 64-Bit Brick Surfel GI ---\n");

    // 1.1 Direct sun on all 7,340 eval surfels via DXR
    {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoDirectSun.Get());
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
        dx.cmd->Dispatch((NK + 63u) / 64u, 1, 1);
        dx.execAndWait();
    }
    std::vector<float> directSunCpu(NK * 4u);
    dx.readbackBuffer(directSunBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, directSunCpu.data(), NK * 16ull);

    std::vector<uint8_t> isShadowedInterior(NK, 0);
    std::vector<uint8_t> isBreachZone(NK, 0);
    uint32_t nShadowedInterior = 0, nBreachZone = 0;
    for (uint32_t i = 0; i < NK; i++) {
        const auto& s = evalSet.surfels[i];
        bool shad = (directSunCpu[i * 4u + 3u] < 0.5f);
        bool intr = (std::fabs(s.p_r[0]) < 11.8f && std::fabs(s.p_r[2]) < 5.5f && s.p_r[1] < 6.0f);
        if (shad && intr) { isShadowedInterior[i] = 1; nShadowedInterior++; }
        float dxB = s.p_r[0] - breachCenter[0], dyB = s.p_r[1] - breachCenter[1], dzB = s.p_r[2] - breachCenter[2];
        float d = std::sqrt(dxB * dxB + dyB * dyB + dzB * dzB);
        if (shad && d >= breachRad + 0.1f && d <= 5.5f && s.p_r[1] < breachCenter[1]) {
            isBreachZone[i] = 1;
            nBreachZone++;
        }
    }
    printf("Eval surfels: %u total | %u shadowed interior/colonnade | %u shadowed near-breach colonnade\n",
           NK, nShadowedInterior, nBreachZone);

    // 1.2 Converged 512-spp 4-bounce DXR Hardware-RT Path-Traced Ground Truth
    double ptGt512Ms = 0.0;
    {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoPtGt512.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (uint32_t p = 0; p < 16; p++) {
            BenchCB cb = baseCB;
            cb.passCfg[0] = p;
            cb.passCfg[1] = 16;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(NK, 1, 1);
            dx.uavBarrier(ptAccumBuf.Get());
        }
        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks;
        dx.readTimestamps(2, ticks);
        ptGt512Ms = dx.ticksToMs(ticks[0], ticks[1]);
    }
    std::vector<float> gtIrrad(NK * 4u);
    dx.readbackBuffer(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, gtIrrad.data(), NK * 16ull);
    double gtMeanLum = 0.0, gtShadMeanLum = 0.0;
    for (uint32_t i = 0; i < NK; i++) {
        double lum = 0.299 * gtIrrad[i * 4] + 0.587 * gtIrrad[i * 4 + 1] + 0.114 * gtIrrad[i * 4 + 2];
        gtMeanLum += lum;
        if (isShadowedInterior[i]) gtShadMeanLum += lum;
    }
    gtMeanLum /= NK;
    gtShadMeanLum /= std::max(1u, nShadowedInterior);
    printf("512-spp 4-bounce DXR PT GT completed in %.2f ms (meanLum=%.4f, shadowedLum=%.4f)\n", ptGt512Ms, gtMeanLum, gtShadMeanLum);

    // Helper: Clear giIrradBuf to zero
    std::vector<float> zeroIrrad(NK * 4u, 0.0f);
    auto zeroBufUpload = dx.createBuffer(NK * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* p = nullptr; D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(zeroBufUpload->Map(0, &rr, &p));
        std::memset(p, 0, NK * 16ull);
        zeroBufUpload->Unmap(0, nullptr);
    }

    auto resetGiIrrad = [&]() {
        dx.resetCmd();
        dx.transition(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        dx.cmd->CopyBufferRegion(giIrradBuf.Get(), 0, zeroBufUpload.Get(), 0, NK * 16ull);
        dx.transition(giIrradBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.execAndWait();
    };

    // Helper: Run multi-bounce convergence (48 frames) for a given GI method and compute exact RMSE vs 512-spp PT GT
    struct GiQuality {
        double rmseAll = 0.0, relErrAllPct = 0.0;
        double rmseShad = 0.0, relErrShadPct = 0.0;
        double meanLum = 0.0;
    };

    auto evalGiConvergence = [&](ID3D12PipelineState* bouncePso, uint32_t raysPerSurfel, bool isBitMethod, UINT srvTable, const BenchCB& cbIn, std::vector<float>& outIrrad) -> GiQuality {
        resetGiIrrad();
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTable));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));

        // Initial direct-only bit-surfel relight before bounce 0
        if (isBitMethod) {
            BenchCB cb0 = cbIn;
            cb0.passCfg[1] = 0; // no indirect probe yet
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetPipelineState(psoBitRelight.Get());
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb0));
            dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }

        uint32_t bounceGroups = (raysPerSurfel == 8u) ? ((NK + 3u) / 4u) : NK;
        for (uint32_t f = 0; f < 48u; f++) {
            BenchCB cb = cbIn;
            cb.passCfg[0] = f;
            cb.passCfg[1] = (f == 0u) ? 0u : 1u;
            cb.fineInv_alpha[3] = (f < 4u) ? 1.0f : 0.14f;

            dx.cmd->SetPipelineState(bouncePso);
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(bounceGroups, 1, 1);
            dx.uavBarrier(giIrradBuf.Get());

            // Bake probe grid from updated surfels
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetPipelineState(psoProbeBake.Get());
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch((P_PROBES + 63u) / 64u, 1, 1);
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

            if (isBitMethod) {
                cb.passCfg[1] = 1u;
                dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.cmd->SetPipelineState(psoBitRelight.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
                dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
        }
        dx.execAndWait();

        outIrrad.resize(NK * 4u);
        dx.readbackBuffer(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outIrrad.data(), NK * 16ull);

        double sqAll = 0.0, gtSqAll = 0.0, sqShad = 0.0, gtSqShad = 0.0, lumSum = 0.0;
        uint32_t cntAll = 0, cntShad = 0;
        for (uint32_t i = 0; i < NK; i++) {
            if (gtIrrad[i * 4 + 3] < 0.0f || outIrrad[i * 4 + 3] < 0.0f) continue;
            for (int c = 0; c < 3; c++) {
                double d = outIrrad[i * 4 + c] - gtIrrad[i * 4 + c];
                double g = gtIrrad[i * 4 + c];
                sqAll += d * d;
                gtSqAll += g * g;
                if (isShadowedInterior[i]) {
                    sqShad += d * d;
                    gtSqShad += g * g;
                }
            }
            lumSum += 0.299 * outIrrad[i * 4] + 0.587 * outIrrad[i * 4 + 1] + 0.114 * outIrrad[i * 4 + 2];
            cntAll++;
            if (isShadowedInterior[i]) cntShad++;
        }
        GiQuality q{};
        q.rmseAll = std::sqrt(sqAll / std::max(1u, cntAll * 3u));
        q.relErrAllPct = 100.0 * std::sqrt(sqAll / std::max(1e-9, gtSqAll));
        q.rmseShad = std::sqrt(sqShad / std::max(1u, cntShad * 3u));
        q.relErrShadPct = 100.0 * std::sqrt(sqShad / std::max(1e-9, gtSqShad));
        q.meanLum = lumSum / std::max(1u, cntAll);
        return q;
    };

    struct B1Method {
        const char* name;
        ID3D12PipelineState* pso;
        uint32_t rays;
        bool isBit;
        GiQuality qual;
        std::vector<double> rounds[3];
        StatsSummary stats;
    };
    B1Method b1Methods[6] = {
        { "dxr_hw_rt_8",      psoDxrGi8.Get(),       8,  false, {}, {}, {} },
        { "bit_surfel_u32_8", psoBitGiU32_8.Get(),   8,  true,  {}, {}, {} },
        { "bit_surfel_u64_8", psoBitGiU64_8.Get(),   8,  true,  {}, {}, {} },
        { "dxr_hw_rt_32",     psoDxrGi32.Get(),      32, false, {}, {}, {} },
        { "bit_surfel_u32_32",psoBitGiU32_32.Get(),  32, true,  {}, {}, {} },
        { "bit_surfel_u64_32",psoBitGiU64_32.Get(),  32, true,  {}, {}, {} },
    };

    std::vector<float> staticDxr32Irrad, staticBit64Irrad;
    for (int m = 0; m < 6; m++) {
        std::vector<float> irrad;
        b1Methods[m].qual = evalGiConvergence(b1Methods[m].pso, b1Methods[m].rays, b1Methods[m].isBit, B1_SRV_STATIC, baseCB, irrad);
        if (m == 3) staticDxr32Irrad = irrad;
        if (m == 5) staticBit64Irrad = irrad;
        printf("  [Qual] %-18s | RMSE_all=%.4f (%.2f%%) | RMSE_shad=%.4f (%.2f%%) | meanLum=%.4f\n",
               b1Methods[m].name, b1Methods[m].qual.rmseAll, b1Methods[m].qual.relErrAllPct,
               b1Methods[m].qual.rmseShad, b1Methods[m].qual.relErrShadPct, b1Methods[m].qual.meanLum);
    }

    // Re-bake converged bit-surfel & probe state before timing
    {
        std::vector<float> tmp;
        evalGiConvergence(psoBitGiU64_32.Get(), 32, true, B1_SRV_STATIC, baseCB, tmp);
    }

    // Stabilize GPU P0 boost clocks (~30 ms sustained work) before Benchmark 1 timing so round 0 isn't distorted by idle P-state ramp!
    {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitGiU32_32.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
        for (uint32_t w = 0; w < 160u; w++) {
            BenchCB cb = baseCB; cb.passCfg[0] = w; cb.passCfg[1] = 1u;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(NK, 1, 1);
            dx.uavBarrier(giIrradBuf.Get());
        }
        dx.execAndWait();
    }

    // 1.3 Interleaved 3 rounds x 40 GPU dispatches for all 6 Benchmark 1 trace shaders + relight + probeBake + bitUpdateDyn
    std::vector<double> relightRounds[3], probeBakeRounds[3], bitUpdRounds[3];
    for (int round = 0; round < 3; round++) {
        // Time each of the 6 GI trace methods (40 dispatches each)
        for (int m = 0; m < 6; m++) {
            uint32_t groups = (b1Methods[m].rays == 8u) ? ((NK + 3u) / 4u) : NK;
            // Warmup 4 dispatches
            dx.resetCmd();
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(b1Methods[m].pso);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
            for (uint32_t w = 0; w < 4u; w++) {
                BenchCB cb = baseCB; cb.passCfg[0] = w; cb.passCfg[1] = 1u;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->Dispatch(groups, 1, 1);
                dx.uavBarrier(giIrradBuf.Get());
            }
            for (uint32_t k = 0; k < 40u; k++) {
                BenchCB cb = baseCB; cb.passCfg[0] = 10u + k; cb.passCfg[1] = 1u;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->Dispatch(groups, 1, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(giIrradBuf.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks;
            dx.readTimestamps(80, ticks);
            for (uint32_t k = 0; k < 40u; k++) {
                b1Methods[m].rounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
            }
        }

        // Time csBitRelight (40 dispatches)
        {
            dx.resetCmd();
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(psoBitRelight.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
            BenchCB cb = baseCB; cb.passCfg[1] = 1u; cb.passCfg[2] = 1u;
            auto cbAddr = dx.allocCB(cb);
            dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
            for (uint32_t k = 0; k < 40u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(bitSurfRadBuf.Get());
            }
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks;
            dx.readTimestamps(80, ticks);
            for (uint32_t k = 0; k < 40u; k++) relightRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }

        // Time csProbeBake (40 dispatches)
        {
            dx.resetCmd();
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(psoProbeBake.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
            for (uint32_t k = 0; k < 40u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->Dispatch((P_PROBES + 63u) / 64u, 1, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(probeGridBuf.Get());
            }
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks;
            dx.readTimestamps(80, ticks);
            for (uint32_t k = 0; k < 40u; k++) probeBakeRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }

        // Time csBitUpdateDyn (40 dispatches with active breach sphere!)
        {
            dx.resetCmd();
            dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(psoBitUpdateDyn.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
            BenchCB cbB = baseCB;
            cbB.breachSphere[0] = breachCenter[0]; cbB.breachSphere[1] = breachCenter[1];
            cbB.breachSphere[2] = breachCenter[2]; cbB.breachSphere[3] = breachRad;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbB));
            for (uint32_t k = 0; k < 40u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->Dispatch(384u, 1, 1); // 384 * 32 = 12,288 bricks
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(bitFineLive64Buf.Get());
            }
            // Restore static occupancy masks after timing
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
            dx.cmd->Dispatch(384u, 1, 1);
            dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks;
            dx.readTimestamps(80, ticks);
            for (uint32_t k = 0; k < 40u; k++) bitUpdRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }
    }

    // 1.4 Time DXR Dynamic Geometry Updates (BLAS Refit, BLAS FAST_BUILD Rebuild, BLAS FAST_TRACE Rebuild, TLAS Rebuild) across 3 rounds x 10 runs
    std::vector<double> blasRefitRounds[3], blasRebFBRounds[3], blasRebFTRounds[3], tlasRebRounds[3];
    for (int round = 0; round < 3; round++) {
        // BLAS Refit (PERFORM_UPDATE)
        {
            dx.resetCmd();
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = asUpdate.blas->GetGPUVirtualAddress();
            bd.SourceAccelerationStructureData = asUpdate.blas->GetGPUVirtualAddress();
            bd.Inputs = asUpdate.makeBlasInputs(
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE |
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
            bd.ScratchAccelerationStructureData = asUpdate.blasScratch->GetGPUVirtualAddress();
            for (uint32_t k = 0; k < 10u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(asUpdate.blas.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 20, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(20, ticks);
            for (uint32_t k = 0; k < 10u; k++) blasRefitRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }
        // BLAS Full Rebuild (PREFER_FAST_BUILD)
        {
            dx.resetCmd();
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = asFastBuild.blas->GetGPUVirtualAddress();
            bd.Inputs = asFastBuild.makeBlasInputs();
            bd.ScratchAccelerationStructureData = asFastBuild.blasScratch->GetGPUVirtualAddress();
            for (uint32_t k = 0; k < 10u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(asFastBuild.blas.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 20, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(20, ticks);
            for (uint32_t k = 0; k < 10u; k++) blasRebFBRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }
        // BLAS Full Rebuild (PREFER_FAST_TRACE)
        {
            dx.resetCmd();
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = asStatic.blas->GetGPUVirtualAddress();
            bd.Inputs = asStatic.makeBlasInputs();
            bd.ScratchAccelerationStructureData = asStatic.blasScratch->GetGPUVirtualAddress();
            for (uint32_t k = 0; k < 10u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(asStatic.blas.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 20, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(20, ticks);
            for (uint32_t k = 0; k < 10u; k++) blasRebFTRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }
        // TLAS Rebuild
        {
            dx.resetCmd();
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = asStatic.tlas->GetGPUVirtualAddress();
            td.Inputs = asStatic.tlasInputs;
            td.ScratchAccelerationStructureData = asStatic.tlasScratch->GetGPUVirtualAddress();
            for (uint32_t k = 0; k < 10u; k++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
                dx.uavBarrier(asStatic.tlas.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 20, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(20, ticks);
            for (uint32_t k = 0; k < 10u; k++) tlasRebRounds[round].push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
        }
    }

    auto relightStats = summarizeRounds(relightRounds);
    auto probeBakeStats = summarizeRounds(probeBakeRounds);
    auto bitUpdStats = summarizeRounds(bitUpdRounds);
    auto blasRefitStats = summarizeRounds(blasRefitRounds);
    auto blasRebFBStats = summarizeRounds(blasRebFBRounds);
    auto blasRebFTStats = summarizeRounds(blasRebFTRounds);
    auto tlasRebStats = summarizeRounds(tlasRebRounds);

    for (int m = 0; m < 6; m++) {
        b1Methods[m].stats = summarizeRounds(b1Methods[m].rounds);
        double mrays = (static_cast<double>(NK) * b1Methods[m].rays) / (b1Methods[m].stats.median * 1e3);
        printf("  [Time] %-18s | median=%.4f ms (spread=%.4f ms) | %.1f Mrays/s\n",
               b1Methods[m].name, b1Methods[m].stats.median, b1Methods[m].stats.roundSpread, mrays);
    }
    printf("  [Aux ] csBitRelight=%.4f ms | csProbeBake=%.4f ms | csBitUpdateDyn=%.4f ms\n",
           relightStats.median, probeBakeStats.median, bitUpdStats.median);
    printf("  [Dyn ] BLAS refit=%.4f ms | BLAS rebuild(FB)=%.4f ms | BLAS rebuild(FT)=%.4f ms | TLAS=%.4f ms\n",
           blasRefitStats.median, blasRebFBStats.median, blasRebFTStats.median, tlasRebStats.median);

    // 1.5 Dynamic Breach Physical Response Verification (DXR vs Bit-Surfel GI)
    double dxrBreachLiftPct = 0.0, bitBreachLiftPct = 0.0;
    {
        BenchCB cbB = baseCB;
        cbB.breachSphere[0] = breachCenter[0]; cbB.breachSphere[1] = breachCenter[1];
        cbB.breachSphere[2] = breachCenter[2]; cbB.breachSphere[3] = breachRad;
        renderShadowMap(cbB);

        // Apply bit-flip carve on GPU
        dx.resetCmd();
        dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdateDyn.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();

        std::vector<float> breachedDxr32, breachedBit64;
        evalGiConvergence(psoDxrGi32Breached.Get(), 32, false, B1_SRV_BREACHED, cbB, breachedDxr32);
        evalGiConvergence(psoBitGiU64_32.Get(), 32, true, B1_SRV_STATIC, cbB, breachedBit64);

        auto calcLift = [&](const std::vector<float>& before, const std::vector<float>& after) -> double {
            double s0 = 0.0, s1 = 0.0;
            for (uint32_t i = 0; i < NK; i++) {
                if (!isBreachZone[i]) continue;
                s0 += 0.299 * before[i * 4] + 0.587 * before[i * 4 + 1] + 0.114 * before[i * 4 + 2];
                s1 += 0.299 * after[i * 4] + 0.587 * after[i * 4 + 1] + 0.114 * after[i * 4 + 2];
            }
            return (s0 > 1e-6) ? (100.0 * (s1 - s0) / s0) : 0.0;
        };
        dxrBreachLiftPct = calcLift(staticDxr32Irrad, breachedDxr32);
        bitBreachLiftPct = calcLift(staticBit64Irrad, breachedBit64);
        printf("  [Breach] Near-breach shadowed colonnade lift (%u surfels): DXR=%.2f%% | Bit-Surfel=%.2f%%\n",
               nBreachZone, dxrBreachLiftPct, bitBreachLiftPct);

        // Restore static shadow map + static bit grid + static probe grid for Benchmark 2!
        renderShadowMap(baseCB);
        dx.resetCmd();
        dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdateDyn.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(B1_SRV_STATIC));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(B1_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLiveU32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();

        std::vector<float> tmp;
        evalGiConvergence(psoDxrGi32.Get(), 32, false, B1_SRV_STATIC, baseCB, tmp);
    }

    // ============================================================ BENCHMARK 2: SM 6.6 64-BIT ATOMIC SPLAT VS TILE-BINNED PACKETS VS HW TRI RASTER
    printf("\n--- Running Benchmark 2: SM 6.6 64-Bit InterlockedMin Splat vs 16x16 Tile-Binned vs HW Tri Raster ---\n");

    CameraPreset cams[2] = {
        { "courtyard", { -7.8f, 1.85f, -0.25f },  0.00f, 0.10f },
        { "colonnade", { -8.2f, 1.85f,  3.25f }, -0.04f, 0.04f },
    };

    struct B2Result {
        std::string cam;
        uint32_t W, H;
        StatsSummary hwTri;
        StatsSummary a64Clear, a64Splat, a64Resolve, a64Total;
        StatsSummary tileBin, tileResolve, tileTotal;
        uint32_t visPkts = 0, subPxPkts = 0, medPkts = 0, largePkts = 0, tileRefs = 0;
        bool hasAccuracy = false;
        double a64DepthRmsM = 0.0, a64DepthMedMm = 0.0, a64DepthP95M = 0.0, a64HolePct = 0.0, a64OverhangSkyPct = 0.0, a64OverhangAllPct = 0.0, a64RgbRmseGeom = 0.0, a64RgbRmseAll = 0.0, a64PsnrAll = 0.0;
        double tileDepthRmsM = 0.0, tileDepthMedMm = 0.0, tileDepthP95M = 0.0, tileHolePct = 0.0, tileOverhangSkyPct = 0.0, tileOverhangAllPct = 0.0, tileRgbRmseGeom = 0.0, tileRgbRmseAll = 0.0, tilePsnrAll = 0.0;
    };
    std::vector<B2Result> b2Results;

    auto runBench2Case = [&](const CameraPreset& cam, ResTargets& rt, UINT srvTbl, UINT uavTbl, bool doAccuracy, bool savePpm) {
        B2Result res{};
        res.cam = cam.name;
        res.W = rt.W; res.H = rt.H;

        BenchCB cb = baseCB;
        fillCameraCB(cb, cam, rt.W, rt.H);
        uint32_t totalPx = rt.W * rt.H;
        uint32_t totalTileSlots = cb.dims[2] * cb.dims[3] * 8u;
        uint32_t scanBlocks = (totalTileSlots + 1023u) / 1024u;

        std::vector<double> hwR[3], aClrR[3], aSplR[3], aResR[3], aTotR[3], tBinR[3], tResR[3], tTotR[3];

        // Track resource states cleanly across all B2 buffers
        // Initial states: outColor=UAV, visBuf=UAV, tileOffsets=UAV, tilePkts=UAV, projBounds=UAV, visCount=UAV, largePktIds=UAV, stats=UAV
        auto execHwTriFrames = [&](int nFrames, std::vector<double>* outMs) {
            dx.resetCmd();
            dx.transition(rt.outColor.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET);
            D3D12_VIEWPORT vp{ 0, 0, static_cast<float>(rt.W), static_cast<float>(rt.H), 0.0f, 1.0f };
            D3D12_RECT scR{ 0, 0, static_cast<LONG>(rt.W), static_cast<LONG>(rt.H) };
            dx.cmd->RSSetViewports(1, &vp);
            dx.cmd->RSSetScissorRects(1, &scR);
            auto rtvH = dx.rtvCpu(rt.rtvIdx);
            auto dsvH = dx.dsvCpu(rt.dsvIdx);
            dx.cmd->OMSetRenderTargets(1, &rtvH, FALSE, &dsvH);
            dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
            auto cbAddr = dx.allocCB(cb);
            dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
            dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            const float clearCol[4] = { 0.25f, 0.45f, 0.78f, 1.0f };

            for (int f = 0; f < nFrames; f++) {
                if (outMs) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, f * 2);
                dx.cmd->ClearRenderTargetView(rtvH, clearCol, 0, nullptr);
                dx.cmd->ClearDepthStencilView(dsvH, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                dx.cmd->SetPipelineState(psoHwTri.Get());
                dx.cmd->IASetVertexBuffers(0, 1, &vbv);
                dx.cmd->DrawInstanced(sc.nT * 3u, 1, 0, 0);
                // Exact sky parity pass (DepthFunc=EQUAL at z=1.0)
                dx.cmd->SetPipelineState(psoSky.Get());
                dx.cmd->DrawInstanced(3u, 1, 0, 0);
                if (outMs) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, f * 2 + 1);
            }
            dx.transition(rt.outColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (outMs) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nFrames * 2, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outMs) {
                std::vector<uint64_t> ticks; dx.readTimestamps(nFrames * 2, ticks);
                for (int f = 0; f < nFrames; f++) outMs->push_back(dx.ticksToMs(ticks[f * 2], ticks[f * 2 + 1]));
            }
        };

        auto execAtomic64Frames = [&](int nFrames, std::vector<double>* outClr, std::vector<double>* outSpl, std::vector<double>* outRes, std::vector<double>* outTot) {
            dx.resetCmd();
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
            auto cbAddr = dx.allocCB(cb);
            dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

            for (int f = 0; f < nFrames; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 4u;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                // Pass 0: Clear visBuf + counters
                dx.cmd->SetPipelineState(psoAtomicClear.Get());
                dx.cmd->Dispatch((totalPx + 63u) / 64u, 1, 1);
                dx.uavBarrier(rt.visBuf.Get());
                dx.uavBarrier(visCountBuf.Get());
                dx.uavBarrier(statsBuf.Get());
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                // Pass 1: Wave-aware SM 6.6 64-bit InterlockedMin splat (sub-pixel + medium + large queue)
                dx.cmd->SetPipelineState(psoAtomicSplat.Get());
                dx.cmd->Dispatch((nPackets + 63u) / 64u, 1, 1);
                dx.uavBarrier(statsBuf.Get());
                dx.uavBarrier(rt.visBuf.Get());
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                // Prep indirect dispatch args for large packets into statsBuf[5..7] (byte offset 20)
                dx.cmd->SetPipelineState(psoAtomicPrepInd.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                // Pass 1b: Cooperative 16x16 splat for large close-up packets
                dx.cmd->SetPipelineState(psoAtomicSplatLrg.Get());
                dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 20, nullptr, 0);

                dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(rt.visBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);

                // Pass 2: Fullscreen Resolve reading 8 B/px visBuf
                dx.cmd->SetPipelineState(psoAtomicResolve.Get());
                dx.cmd->Dispatch((rt.W + 7u) / 8u, (rt.H + 7u) / 8u, 1);
                dx.transition(rt.visBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.uavBarrier(rt.outColor.Get());
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 3);
            }
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nFrames * 4, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(nFrames * 4, ticks);
                for (int f = 0; f < nFrames; f++) {
                    double c = dx.ticksToMs(ticks[f * 4 + 0], ticks[f * 4 + 1]);
                    double s = dx.ticksToMs(ticks[f * 4 + 1], ticks[f * 4 + 2]);
                    double r = dx.ticksToMs(ticks[f * 4 + 2], ticks[f * 4 + 3]);
                    outClr->push_back(c); outSpl->push_back(s); outRes->push_back(r); outTot->push_back(c + s + r);
                }
            }
        };

        auto execTileBinnedFrames = [&](int nFrames, std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
            dx.resetCmd();
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
            auto cbAddr = dx.allocCB(cb);
            dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

            for (int f = 0; f < nFrames; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 3u;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                dx.cmd->SetPipelineState(psoTileClear.Get());
                dx.cmd->Dispatch((totalTileSlots + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());

                dx.cmd->SetPipelineState(psoTileProject.Get());
                dx.cmd->Dispatch((nPackets + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoTileScanBlock.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());

                dx.cmd->SetPipelineState(psoTileScanTop.Get());
                dx.cmd->Dispatch(1, 1, 1);
                dx.uavBarrier(blockSumsBuf.Get());
                dx.uavBarrier(tileOffsetsBuf.Get());

                dx.cmd->SetPipelineState(psoTileScanAdd.Get());
                dx.cmd->Dispatch(scanBlocks, 1, 1);
                dx.uavBarrier(tileCursorsBuf.Get());
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                dx.cmd->SetPipelineState(psoTileBin.Get());
                dx.cmd->Dispatch((nPackets + 63u) / 64u, 1, 1);
                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                // Resolve (16x16 tiles, 8 depth buckets front-to-back + WaveActiveAllTrue early exit)
                dx.cmd->SetPipelineState(psoTileResolve.Get());
                dx.cmd->Dispatch(cb.dims[2], cb.dims[3], 1);
                dx.uavBarrier(rt.outColor.Get());

                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);
            }
            if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nFrames * 3, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            if (outTot) {
                std::vector<uint64_t> ticks; dx.readTimestamps(nFrames * 3, ticks);
                for (int f = 0; f < nFrames; f++) {
                    double b = dx.ticksToMs(ticks[f * 3 + 0], ticks[f * 3 + 1]);
                    double r = dx.ticksToMs(ticks[f * 3 + 1], ticks[f * 3 + 2]);
                    outBin->push_back(b); outRes->push_back(r); outTot->push_back(b + r);
                }
            }
        };

        // Warmup
        execHwTriFrames(4, nullptr);
        execAtomic64Frames(4, nullptr, nullptr, nullptr, nullptr);
        execTileBinnedFrames(4, nullptr, nullptr, nullptr);

        // 3 interleaved rounds x 40 frames each
        for (int round = 0; round < 3; round++) {
            execHwTriFrames(40, &hwR[round]);
            execAtomic64Frames(40, &aClrR[round], &aSplR[round], &aResR[round], &aTotR[round]);
            execTileBinnedFrames(40, &tBinR[round], &tResR[round], &tTotR[round]);
        }

        // Read packet stats (statsBuf[0..4])
        uint32_t stCpu[8] = {};
        dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stCpu, sizeof(stCpu));
        res.visPkts = stCpu[0]; res.subPxPkts = stCpu[1]; res.medPkts = stCpu[2]; res.largePkts = stCpu[3]; res.tileRefs = stCpu[4];

        res.hwTri = summarizeRounds(hwR);
        res.a64Clear = summarizeRounds(aClrR);
        res.a64Splat = summarizeRounds(aSplR);
        res.a64Resolve = summarizeRounds(aResR);
        res.a64Total = summarizeRounds(aTotR);
        res.tileBin = summarizeRounds(tBinR);
        res.tileResolve = summarizeRounds(tResR);
        res.tileTotal = summarizeRounds(tTotR);

        printf("  [%s %ux%u] hw_tri=%.3f ms | sm66_atomic64=%.3f ms (clr=%.3f spl=%.3f res=%.3f | sub=%u med=%u lrg=%u) | tile_pkt=%.3f ms (bin=%.3f res=%.3f | refs=%u)\n",
               cam.name, rt.W, rt.H, res.hwTri.median,
               res.a64Total.median, res.a64Clear.median, res.a64Splat.median, res.a64Resolve.median,
               res.subPxPkts, res.medPkts, res.largePkts,
               res.tileTotal.median, res.tileBin.median, res.tileResolve.median, res.tileRefs);

        // Accuracy & Verification Renders at 1280x800
        if (doAccuracy) {
            res.hasAccuracy = true;
            std::vector<uint8_t> hwCol, hwDepRaw, a64Col, a64DepRaw, tileCol, tileDepRaw;

            execHwTriFrames(1, nullptr);
            dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hwCol);
            dx.readbackTexture2D(rt.hwDepth.Get(), DXGI_FORMAT_R32_FLOAT, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_DEPTH_WRITE, hwDepRaw);

            execAtomic64Frames(1, nullptr, nullptr, nullptr, nullptr);
            dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, a64Col);
            dx.readbackTexture2D(rt.outDepth.Get(), DXGI_FORMAT_R32_FLOAT, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, a64DepRaw);

            execTileBinnedFrames(1, nullptr, nullptr, nullptr);
            dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tileCol);
            dx.readbackTexture2D(rt.outDepth.Get(), DXGI_FORMAT_R32_FLOAT, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tileDepRaw);

            if (savePpm) {
                std::string pfx = (std::strcmp(cam.name, "courtyard") == 0) ? "render_" : (std::string("render_") + cam.name + "_");
                writePPM(baseDir + pfx + "hw_tri.ppm", rt.W, rt.H, hwCol);
                writePPM(baseDir + pfx + "atomic64.ppm", rt.W, rt.H, a64Col);
                writePPM(baseDir + pfx + "tile_pkt.ppm", rt.W, rt.H, tileCol);
            }

            // Convert hw D32_FLOAT depth to linear ray distance t; evaluate RGB RMSE across BOTH all pixels (including sky/overhangs) and geometry pixels
            const float* hwZ = reinterpret_cast<const float*>(hwDepRaw.data());
            const float* a64T = reinterpret_cast<const float*>(a64DepRaw.data());
            const float* tileT = reinterpret_cast<const float*>(tileDepRaw.data());
            float nearP = cb.camUp_near[3], farP = cb.camFwd_far[3];

            auto compareAgainstHw = [&](const std::vector<uint8_t>& col, const float* tArr,
                                        double& depthRms, double& depthMedMm, double& depthP95M,
                                        double& holePct, double& overSkyPct, double& overAllPct,
                                        double& rgbRmseGeom, double& rgbRmseAll, double& psnrAll) {
                uint64_t hwHits = 0, hwSky = 0, holes = 0, overhangs = 0, mutHits = 0;
                double dSq = 0.0, rgbSqGeom = 0.0, rgbSqAll = 0.0;
                std::vector<float> absErrs;
                absErrs.reserve(totalPx);
                for (uint32_t y = 0; y < rt.H; y++) {
                    float ndcY = 1.0f - (y + 0.5f) / rt.H * 2.0f;
                    for (uint32_t x = 0; x < rt.W; x++) {
                        float ndcX = (x + 0.5f) / rt.W * 2.0f - 1.0f;
                        size_t idx = static_cast<size_t>(y) * rt.W + x;
                        float dz = hwZ[idx];
                        bool hwHit = (dz < 0.99999f);
                        bool pktHit = (tArr[idx] < farP - 0.5f);

                        if (hwHit) {
                            hwHits++;
                            if (!pktHit) holes++;
                            else {
                                float viewZ = (nearP * farP) / std::max(farP - dz * (farP - nearP), 1e-5f);
                                float rx = ndcX * cb.camPos_tanX[3];
                                float ry = ndcY * cb.camRight_tanY[3];
                                float cosFwd = 1.0f / std::sqrt(1.0f + rx * rx + ry * ry);
                                float hwT = viewZ / cosFwd;
                                double diff = static_cast<double>(tArr[idx]) - static_cast<double>(hwT);
                                dSq += diff * diff;
                                absErrs.push_back(static_cast<float>(std::fabs(diff)));
                                mutHits++;
                            }
                        } else {
                            hwSky++;
                            if (pktHit) overhangs++;
                        }

                        for (int c = 0; c < 3; c++) {
                            double d = (col[idx * 4 + c] - hwCol[idx * 4 + c]) / 255.0;
                            rgbSqAll += d * d;
                            if (hwHit) rgbSqGeom += d * d;
                        }
                    }
                }
                depthRms = std::sqrt(dSq / std::max<uint64_t>(1, mutHits));
                if (!absErrs.empty()) {
                    std::sort(absErrs.begin(), absErrs.end());
                    depthMedMm = static_cast<double>(absErrs[absErrs.size() / 2]) * 1000.0;
                    depthP95M = static_cast<double>(absErrs[static_cast<size_t>(0.95 * (absErrs.size() - 1))]);
                }
                holePct = 100.0 * static_cast<double>(holes) / std::max<uint64_t>(1, hwHits);
                overSkyPct = hwSky > 0 ? (100.0 * static_cast<double>(overhangs) / static_cast<double>(hwSky)) : 0.0;
                overAllPct = 100.0 * static_cast<double>(overhangs) / static_cast<double>(totalPx);
                rgbRmseGeom = std::sqrt(rgbSqGeom / std::max<uint64_t>(1, hwHits * 3));
                rgbRmseAll = std::sqrt(rgbSqAll / std::max<uint64_t>(1, static_cast<uint64_t>(totalPx) * 3));
                psnrAll = (rgbRmseAll > 1e-9) ? (20.0 * std::log10(1.0 / rgbRmseAll)) : 99.0;
            };

            compareAgainstHw(a64Col, a64T, res.a64DepthRmsM, res.a64DepthMedMm, res.a64DepthP95M, res.a64HolePct, res.a64OverhangSkyPct, res.a64OverhangAllPct, res.a64RgbRmseGeom, res.a64RgbRmseAll, res.a64PsnrAll);
            compareAgainstHw(tileCol, tileT, res.tileDepthRmsM, res.tileDepthMedMm, res.tileDepthP95M, res.tileHolePct, res.tileOverhangSkyPct, res.tileOverhangAllPct, res.tileRgbRmseGeom, res.tileRgbRmseAll, res.tilePsnrAll);
            printf("    [Acc %s %ux%u] atomic64: depthRMS=%.4f m (med=%.2f mm, p95=%.4f m), hole=%.3f%%, over(all)=%.3f%% (sky=%.2f%%), rgbRMSE(all)=%.4f (geom=%.4f, %.2f dB)\n",
                   cam.name, rt.W, rt.H, res.a64DepthRmsM, res.a64DepthMedMm, res.a64DepthP95M, res.a64HolePct, res.a64OverhangAllPct, res.a64OverhangSkyPct, res.a64RgbRmseAll, res.a64RgbRmseGeom, res.a64PsnrAll);
            printf("    [Acc %s %ux%u] tile_pkt: depthRMS=%.4f m (med=%.2f mm, p95=%.4f m), hole=%.3f%%, over(all)=%.3f%% (sky=%.2f%%), rgbRMSE(all)=%.4f (geom=%.4f, %.2f dB)\n",
                   cam.name, rt.W, rt.H, res.tileDepthRmsM, res.tileDepthMedMm, res.tileDepthP95M, res.tileHolePct, res.tileOverhangAllPct, res.tileOverhangSkyPct, res.tileRgbRmseAll, res.tileRgbRmseGeom, res.tilePsnrAll);
        }

        b2Results.push_back(res);
    };

    runBench2Case(cams[0], rt800, B2_800_SRV, B2_800_UAV, true, true);
    runBench2Case(cams[1], rt800, B2_800_SRV, B2_800_UAV, true, true);
    runBench2Case(cams[0], rt1080, B2_1080_SRV, B2_1080_UAV, true, false);
    runBench2Case(cams[1], rt1080, B2_1080_SRV, B2_1080_UAV, true, false);

    // ============================================================ BENCHMARK 3: REAL WAVE-BLENDED PACKET RENDERER (wave_pkt)
    // Exact native DX12 port of resonant/sponza.html default pipeline (347,305 packets, csMainDB)
    // Direct sun + 2048^2 shadow map + 25 512^2 textures on BOTH sides (ZERO bounced light / ZERO GI).
    printf("\n--- Running Benchmark 3: Native Wave-Blended Packets (wave_pkt) vs Direct Triangles & Point Splatting ---\n");

    const CameraPreset gateCams[5] = {
        { "courtyard",  { -7.8f, 1.85f, -0.25f },  0.00f,  0.10f },
        { "colonnade",  { -8.2f, 1.85f,  3.25f }, -0.04f,  0.04f },
        { "banners",    { -3.2f, 2.10f, -1.25f },  0.55f,  0.14f },
        { "gallery",    { -7.2f, 5.45f, -3.45f },  0.38f, -0.18f },
        { "bannerBack", {  3.2f, 2.10f,  2.60f }, -2.45f,  0.12f },
    };

    auto execHwTriDirectFrames = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, int nFrames,
                                     std::vector<double>* outSh, std::vector<double>* outRas, std::vector<double>* outTot) {
        const int CHUNK = 5;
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
                dx.cmd->SetPipelineState(psoTriShadow3Opaque.Get());
                dx.cmd->DrawInstanced(sc.nOpaque * 3u, 1, 0, 0);
                if (sc.nAlphaMask > 0u) {
                    dx.cmd->SetPipelineState(psoTriShadow3.Get());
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
                dx.cmd->SetPipelineState(psoHwTriDirectOpaque.Get());
                dx.cmd->DrawInstanced(sc.nOpaque * 3u, 1, 0, 0);
                if (sc.nAlphaMask > 0u) {
                    dx.cmd->SetPipelineState(psoHwTriDirect.Get());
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

    auto execTileDirectFrames = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, UINT uavTbl, int nFrames,
                                    std::vector<double>* outSh, std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
        const int CHUNK = 5;
        uint32_t totalTileSlots = cb.dims_u[2] * cb.dims_u[3] * 8u;
        uint32_t scanBlocks = (totalTileSlots + 1023u) / 1024u;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            D3D12_VIEWPORT vpSh{ 0, 0, 2048, 2048, 0.0f, 1.0f };
            D3D12_RECT scSh{ 0, 0, 2048, 2048 };
            auto dsvSh = dx.dsvCpu(0);
            auto cbAddr = dx.allocCB(cb);

            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 4u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                // Pass 0: 2048^2 wave-packet disc shadow map
                dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
                dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
                dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->RSSetViewports(1, &vpSh);
                dx.cmd->RSSetScissorRects(1, &scSh);
                dx.cmd->ClearDepthStencilView(dsvSh, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                dx.cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvSh);
                dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                dx.cmd->SetPipelineState(psoPktShadow3.Get());
                dx.cmd->DrawInstanced(6u, nWavePkts, 0, 0);

                dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                // Pass 1: Project + 2-Pass Parallel Scan + Bin
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));

                dx.cmd->SetPipelineState(psoWaveClear.Get());
                dx.cmd->Dispatch((totalTileSlots + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());

                dx.cmd->SetPipelineState(psoTileProjDir.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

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

                dx.cmd->SetPipelineState(psoTileBinDir.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 2);

                // Pass 2: Nearest-disc tile resolve (direct sun only)
                dx.cmd->SetPipelineState(psoTileResDir.Get());
                dx.cmd->Dispatch(cb.dims_u[2], cb.dims_u[3], 1);
                dx.uavBarrier(rt.outColor.Get());
                dx.uavBarrier(rt.outDepth.Get());

                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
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

    auto execWavePktFrames = [&](const WaveCB& cb, ResTargets& rt, UINT srvTbl, UINT uavTbl, int nFrames,
                                 std::vector<double>* outSh, std::vector<double>* outBin, std::vector<double>* outRes, std::vector<double>* outTot) {
        const int CHUNK = 5;
        uint32_t totalTileSlots = cb.dims_u[2] * cb.dims_u[3] * 8u;
        uint32_t scanBlocks = (totalTileSlots + 1023u) / 1024u;
        for (int done = 0; done < nFrames; done += CHUNK) {
            int curN = std::min(CHUNK, nFrames - done);
            dx.resetCmd();
            D3D12_VIEWPORT vpSh{ 0, 0, 2048, 2048, 0.0f, 1.0f };
            D3D12_RECT scSh{ 0, 0, 2048, 2048 };
            auto dsvSh = dx.dsvCpu(0);
            auto cbAddr = dx.allocCB(cb);

            for (int f = 0; f < curN; f++) {
                uint32_t qBase = static_cast<uint32_t>(f) * 4u;
                dx.transition(shadowMapTex.Get(), shadowState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
                shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 0);

                // Pass 0: 2048^2 wave-packet disc shadow map
                dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
                dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
                dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->RSSetViewports(1, &vpSh);
                dx.cmd->RSSetScissorRects(1, &scSh);
                dx.cmd->ClearDepthStencilView(dsvSh, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                dx.cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvSh);
                dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                dx.cmd->SetPipelineState(psoPktShadow3.Get());
                dx.cmd->DrawInstanced(6u, nWavePkts, 0, 0);

                dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase + 1);

                // Pass 1: FP16 Project + 2-Pass Parallel Scan + Bin
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));

                dx.cmd->SetPipelineState(psoWaveClear.Get());
                dx.cmd->Dispatch((totalTileSlots + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.uavBarrier(visCountBuf.Get());

                dx.cmd->SetPipelineState(psoWaveProject.Get());
                dx.cmd->Dispatch((nWavePkts + 63u) / 64u, 1, 1);
                dx.uavBarrier(tileCountsBuf.Get());
                dx.transition(waveEvalBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(waveClipBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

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

                // Pass 2: Real wave-blended tile resolve (exact csMainDB port)
                dx.cmd->SetPipelineState(psoWaveResolve.Get());
                dx.cmd->Dispatch(cb.dims_u[2], cb.dims_u[3], 1);
                dx.uavBarrier(rt.outColor.Get());
                dx.uavBarrier(rt.outDepth.Get());

                dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(waveEvalBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(waveClipBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(visCountBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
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

    // 3.1 HARD GATE VERIFICATION ACROSS ALL 5 VIEWS (1280x800)
    struct GateViewScore {
        std::string view;
        // Gate 1: Native wave_pkt vs Browser resonant/sponza.html packet depth
        bool hasBrowserRef = false;
        double gate1Within1cmPct = 0.0;
        double gate1Within1mmPct = 0.0;
        double gate1HitDisagreePct = 0.0;
        double gate1RmsMm = 0.0;
        // Gate 2: Native wave_pkt vs Native hw_tri_direct (exact sponza.compare definitions)
        double waveMatchPct = 0.0, waveHolePct = 0.0, waveOverhangPct = 0.0, waveSkyPct = 0.0;
        double waveDepthRmsMatchedM = 0.0, waveDepthRmsMutM = 0.0, waveGt10cmMutPct = 0.0, waveGt10cmAllPct = 0.0;
        // Nearest-disc point splatting (tile_pkt_direct) vs Native hw_tri_direct (same definitions)
        double tileMatchPct = 0.0, tileHolePct = 0.0, tileOverhangPct = 0.0, tileSkyPct = 0.0;
        double tileDepthRmsMatchedM = 0.0, tileDepthRmsMutM = 0.0, tileGt10cmMutPct = 0.0, tileGt10cmAllPct = 0.0;
    };
    std::vector<GateViewScore> gateScores;
    bool allGate1Pass = true;

    printf("  [Gate] Verifying all 5 views (1280x800) against browser reference & native triangles...\n");
    for (int vi = 0; vi < 5; vi++) {
        const auto& cam = gateCams[vi];
        GateViewScore gs{};
        gs.view = cam.name;
        const uint32_t W = rt800.W, H = rt800.H;
        const size_t nPx = static_cast<size_t>(W) * H;

        WaveCB cbTri{}, cbWave{}, cbTile{};
        fillWaveCB(cbTri, cam, W, H, waveSet.hdr, MAX_TILE_REFS, 0.08f);
        fillWaveCB(cbWave, cam, W, H, waveSet.hdr, MAX_TILE_REFS, waveSet.hdr.nearP); // 0.15f exact browser camUbo.up_near.w!
        fillWaveCB(cbTile, cam, W, H, waveSet.hdr, MAX_TILE_REFS, 0.08f);

        std::vector<uint8_t> hwCol, hwDepRaw, waveCol, waveDepRaw, tileCol, tileDepRaw;
        execHwTriDirectFrames(cbTri, rt800, B3_800_SRV, 1, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hwCol);
        dx.readbackTexture2D(rt800.hwDepth.Get(), DXGI_FORMAT_R32_FLOAT, W, H, 4, D3D12_RESOURCE_STATE_DEPTH_WRITE, hwDepRaw);

        execWavePktFrames(cbWave, rt800, B3_800_SRV, B3_800_UAV, 1, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, waveCol);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, waveDepRaw);

        execTileDirectFrames(cbTile, rt800, B3_800_SRV, B3_800_UAV, 1, nullptr, nullptr, nullptr, nullptr);
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tileCol);
        dx.readbackTexture2D(rt800.outDepth.Get(), DXGI_FORMAT_R32_FLOAT, W, H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tileDepRaw);

        if (vi == 0 || vi == 1) {
            savePngWic(baseDir + "render_wave_pkt_" + cam.name + ".png", W, H, waveCol);
            savePngWic(baseDir + "render_hw_tri_direct_" + cam.name + ".png", W, H, hwCol);
            if (vi == 0) savePngWic(baseDir + "render_tile_pkt_direct_" + cam.name + ".png", W, H, tileCol);
        }

        const float* hwZ = reinterpret_cast<const float*>(hwDepRaw.data());
        const float* waveT = reinterpret_cast<const float*>(waveDepRaw.data());
        const float* tileT = reinterpret_cast<const float*>(tileDepRaw.data());

        // Compute exact linear ray distance for native hw_tri_direct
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

        // Gate 1: Compare native wave_pkt depth against browser_ref/pkt_depth_<view>.f32
        std::string brPath = baseDir + "browser_ref/pkt_depth_" + cam.name + ".f32";
        std::ifstream brf(brPath, std::ios::binary);
        if (brf) {
            std::vector<float> brT(nPx);
            brf.read(reinterpret_cast<char*>(brT.data()), static_cast<std::streamsize>(nPx * sizeof(float)));
            if (brf) {
                gs.hasBrowserRef = true;
                uint64_t nWithin1cm = 0, nWithin1mm = 0, nDisagree = 0, nBothHit = 0;
                double sqDiff = 0.0;
                for (size_t i = 0; i < nPx; i++) {
                    bool nHit = (waveT[i] < 79.5f);
                    bool bHit = (brT[i] < 79.5f);
                    if (!nHit && !bHit) {
                        nWithin1cm++;
                        nWithin1mm++;
                    } else if (nHit && bHit) {
                        double d = std::fabs(static_cast<double>(waveT[i]) - static_cast<double>(brT[i]));
                        if (d <= 0.01) nWithin1cm++;
                        if (d <= 0.001) nWithin1mm++;
                        sqDiff += d * d;
                        nBothHit++;
                    } else {
                        nDisagree++;
                    }
                }
                gs.gate1Within1cmPct = 100.0 * static_cast<double>(nWithin1cm) / static_cast<double>(nPx);
                gs.gate1Within1mmPct = 100.0 * static_cast<double>(nWithin1mm) / static_cast<double>(nPx);
                gs.gate1HitDisagreePct = 100.0 * static_cast<double>(nDisagree) / static_cast<double>(nPx);
                gs.gate1RmsMm = std::sqrt(sqDiff / std::max<uint64_t>(1, nBothHit)) * 1000.0;
                if (gs.gate1Within1cmPct < 99.0) allGate1Pass = false;
            }
        }
        if (!gs.hasBrowserRef) allGate1Pass = false;

        // Gate 2: Exact sponza.compare() definitions vs native hw_tri_direct
        auto scoreSponzaCompare = [&](const float* pT,
                                      double& matchPct, double& holePct, double& overPct, double& skyPct,
                                      double& rmsMatchM, double& rmsMutM, double& gt10MutPct, double& gt10AllPct) {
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
            matchPct = 100.0 * static_cast<double>(nMatch) / static_cast<double>(nPx);
            holePct = 100.0 * static_cast<double>(nHole) / static_cast<double>(nPx);
            overPct = 100.0 * static_cast<double>(nOver) / static_cast<double>(nPx);
            skyPct = 100.0 * static_cast<double>(nSky) / static_cast<double>(nPx);
            rmsMatchM = std::sqrt(d2Match / std::max<uint64_t>(1, nMatch));
            rmsMutM = std::sqrt(d2Mut / std::max<uint64_t>(1, nMut));
            gt10MutPct = 100.0 * static_cast<double>(nGt10) / static_cast<double>(std::max<uint64_t>(1, nMut));
            gt10AllPct = 100.0 * static_cast<double>(nGt10) / static_cast<double>(nPx);
        };

        scoreSponzaCompare(waveT, gs.waveMatchPct, gs.waveHolePct, gs.waveOverhangPct, gs.waveSkyPct,
                           gs.waveDepthRmsMatchedM, gs.waveDepthRmsMutM, gs.waveGt10cmMutPct, gs.waveGt10cmAllPct);
        scoreSponzaCompare(tileT, gs.tileMatchPct, gs.tileHolePct, gs.tileOverhangPct, gs.tileSkyPct,
                           gs.tileDepthRmsMatchedM, gs.tileDepthRmsMutM, gs.tileGt10cmMutPct, gs.tileGt10cmAllPct);

        printf("    [%-10s] Gate1(vsBrowser)=%.3f%% <=1cm (%.3f%% <=1mm, rms=%.3f mm) | wave_pkt: match=%.2f%% hole=%.2f%% over=%.2f%% rmsM=%.4fm (>10cm=%.2f%%) | tile_pkt: match=%.2f%% hole=%.2f%% over=%.2f%% (>10cm=%.2f%%)\n",
               cam.name, gs.gate1Within1cmPct, gs.gate1Within1mmPct, gs.gate1RmsMm,
               gs.waveMatchPct, gs.waveHolePct, gs.waveOverhangPct, gs.waveDepthRmsMatchedM, gs.waveGt10cmMutPct,
               gs.tileMatchPct, gs.tileHolePct, gs.tileOverhangPct, gs.tileGt10cmMutPct);
        gateScores.push_back(gs);
    }

    if (!allGate1Pass) {
        fprintf(stderr, "WARNING: Gate 1 (<99.0%% within 1cm vs browser) FAILED on one or more views!\n");
    }

    // 3.2 DIRECT-LIGHT GPU BENCHMARKS (courtyard & colonnade, 1280x800 & 1920x1080, 3 interleaved rounds x 40 frames)
    struct B3TimingCase {
        std::string cam;
        uint32_t W, H;
        uint32_t waveVisPkts = 0, waveTileRefs = 0;
        uint32_t tileVisPkts = 0, tileTileRefs = 0;
        StatsSummary triSh, triRas, triTot;
        StatsSummary tileSh, tileBin, tileRes, tilePrim, tileTot;
        StatsSummary waveSh, waveBin, waveRes, wavePrim, waveTot;
    };
    std::vector<B3TimingCase> b3Cases;

    auto runBench3Timing = [&](const CameraPreset& cam, ResTargets& rt, UINT srvTbl, UINT uavTbl) {
        B3TimingCase tc{};
        tc.cam = cam.name; tc.W = rt.W; tc.H = rt.H;

        WaveCB cbTri{}, cbWave{}, cbTile{};
        fillWaveCB(cbTri, cam, rt.W, rt.H, waveSet.hdr, MAX_TILE_REFS, 0.08f);
        fillWaveCB(cbWave, cam, rt.W, rt.H, waveSet.hdr, MAX_TILE_REFS, waveSet.hdr.nearP);
        fillWaveCB(cbTile, cam, rt.W, rt.H, waveSet.hdr, MAX_TILE_REFS, 0.08f);

        // Warmup P0 clocks
        execHwTriDirectFrames(cbTri, rt, srvTbl, 6, nullptr, nullptr, nullptr);
        execTileDirectFrames(cbTile, rt, srvTbl, uavTbl, 6, nullptr, nullptr, nullptr, nullptr);
        execWavePktFrames(cbWave, rt, srvTbl, uavTbl, 6, nullptr, nullptr, nullptr, nullptr);

        // Read packet visibility & binned ref counts
        {
            uint32_t vc = 0, st[4] = {};
            execTileDirectFrames(cbTile, rt, srvTbl, uavTbl, 1, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &vc, 4);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, st, sizeof(st));
            tc.tileVisPkts = vc; tc.tileTileRefs = st[1];

            execWavePktFrames(cbWave, rt, srvTbl, uavTbl, 1, nullptr, nullptr, nullptr, nullptr);
            dx.readbackBuffer(visCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &vc, 4);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, st, sizeof(st));
            tc.waveVisPkts = vc; tc.waveTileRefs = st[1];
        }

        std::vector<double> triShR[3], triRasR[3], triTotR[3];
        std::vector<double> tileShR[3], tileBinR[3], tileResR[3], tilePrimR[3], tileTotR[3];
        std::vector<double> waveShR[3], waveBinR[3], waveResR[3], wavePrimR[3], waveTotR[3];

        for (int round = 0; round < 3; round++) {
            execHwTriDirectFrames(cbTri, rt, srvTbl, 40, &triShR[round], &triRasR[round], &triTotR[round]);
            execTileDirectFrames(cbTile, rt, srvTbl, uavTbl, 40, &tileShR[round], &tileBinR[round], &tileResR[round], &tileTotR[round]);
            execWavePktFrames(cbWave, rt, srvTbl, uavTbl, 40, &waveShR[round], &waveBinR[round], &waveResR[round], &waveTotR[round]);
            for (size_t k = 0; k < tileBinR[round].size(); k++) tilePrimR[round].push_back(tileBinR[round][k] + tileResR[round][k]);
            for (size_t k = 0; k < waveBinR[round].size(); k++) wavePrimR[round].push_back(waveBinR[round][k] + waveResR[round][k]);
        }

        tc.triSh = summarizeRounds(triShR); tc.triRas = summarizeRounds(triRasR); tc.triTot = summarizeRounds(triTotR);
        tc.tileSh = summarizeRounds(tileShR); tc.tileBin = summarizeRounds(tileBinR); tc.tileRes = summarizeRounds(tileResR);
        tc.tilePrim = summarizeRounds(tilePrimR); tc.tileTot = summarizeRounds(tileTotR);
        tc.waveSh = summarizeRounds(waveShR); tc.waveBin = summarizeRounds(waveBinR); tc.waveRes = summarizeRounds(waveResR);
        tc.wavePrim = summarizeRounds(wavePrimR); tc.waveTot = summarizeRounds(waveTotR);

        double ratioTot = tc.waveTot.median / std::max(tc.triTot.median, 1e-6);
        double ratioPrim = tc.wavePrim.median / std::max(tc.triRas.median, 1e-6);
        printf("  [Direct %s %ux%u] hw_tri=%.3f ms (sh=%.3f ras=%.3f) | tile_splat=%.3f ms (sh=%.3f bin=%.3f res=%.3f) | wave_pkt=%.3f ms (sh=%.3f bin=%.3f res=%.3f | vis=%u refs=%u) | wave/tri=%.2fx (prim=%.2fx)\n",
               cam.name, rt.W, rt.H,
               tc.triTot.median, tc.triSh.median, tc.triRas.median,
               tc.tileTot.median, tc.tileSh.median, tc.tileBin.median, tc.tileRes.median,
               tc.waveTot.median, tc.waveSh.median, tc.waveBin.median, tc.waveRes.median,
               tc.waveVisPkts, tc.waveTileRefs, ratioTot, ratioPrim);
        b3Cases.push_back(tc);
    };

    runBench3Timing(gateCams[0], rt800, B3_800_SRV, B3_800_UAV);
    runBench3Timing(gateCams[1], rt800, B3_800_SRV, B3_800_UAV);
    runBench3Timing(gateCams[0], rt1080, B3_1080_SRV, B3_1080_UAV);
    runBench3Timing(gateCams[1], rt1080, B3_1080_SRV, B3_1080_UAV);

    // ============================================================ Write Verbatim RESULTS.json
    uint64_t dxrVertBytes = sc.blasPos.size() * sizeof(float);
    uint64_t dxrTriMetaBytes = sc.triData.size() * sizeof(TriData);
    uint64_t dxrTotalBytes = asStatic.blasBytes + asStatic.tlasBytes + dxrVertBytes + dxrTriMetaBytes;

    uint64_t bitFineLiveBytes = 12288ull * 8ull;   // 98,304 B (96 KB)
    uint64_t bitFineStaticBytes = 12288ull * 8ull; // 98,304 B (96 KB)
    uint64_t bitCoarseBytes = 384ull * 4ull;       // 1,536 B (1.5 KB)
    uint64_t bitBrickBaseBytes = 12288ull * 4ull;  // 49,152 B (48 KB)
    uint64_t bitOccRangeBytes = bitGrid.occCellRange.size() * 4ull;
    uint64_t bitSurfGeomBytes = bitGrid.nSurfels * 8ull;
    uint64_t bitSurfRadBytes = bitGrid.nSurfels * 4ull;
    uint64_t bitSurfCellBytes = bitGrid.nSurfels * 4ull;
    uint64_t bitTotalBytes = bitFineLiveBytes + bitFineStaticBytes + bitCoarseBytes + bitBrickBaseBytes +
                             bitOccRangeBytes + bitSurfGeomBytes + bitSurfRadBytes + bitSurfCellBytes;

    auto writeStatsJson = [](std::ofstream& j, const StatsSummary& s) {
        j << "{\"medianMs\":" << std::fixed << std::setprecision(5) << s.median
          << ",\"meanMs\":" << s.mean
          << ",\"p10Ms\":" << s.p10
          << ",\"p90Ms\":" << s.p90
          << ",\"roundSpreadMs\":" << s.roundSpread
          << ",\"roundMediansMs\":[" << s.roundMed[0] << "," << s.roundMed[1] << "," << s.roundMed[2] << "]}";
    };

    std::ofstream j(baseDir + "RESULTS.json");
    j << std::fixed << std::setprecision(5);
    j << "{\n";
    j << "  \"hardware\": {\n";
    j << "    \"gpu\": \"" << dx.gpuName << "\",\n";
    j << "    \"vendorId\": " << dx.adapterDesc.VendorId << ",\n";
    j << "    \"deviceId\": " << dx.adapterDesc.DeviceId << ",\n";
    j << "    \"revision\": " << dx.adapterDesc.Revision << ",\n";
    j << "    \"dedicatedVideoMemoryBytes\": " << dx.adapterDesc.DedicatedVideoMemory << ",\n";
    j << "    \"timestampFreqHz\": " << dx.tsFreq << ",\n";
    j << "    \"raytracingTier11\": " << (dx.hasRaytracing11 ? "true" : "false") << ",\n";
    j << "    \"shaderModel66\": " << (dx.hasSM66 ? "true" : "false") << ",\n";
    j << "    \"int64Atomics\": " << (dx.hasAtomicInt64 ? "true" : "false") << ",\n";
    j << "    \"waveLaneCountMin\": " << dx.waveLaneMin << "\n";
    j << "  },\n";
    j << "  \"scene\": {\n";
    j << "    \"asset\": \"Khronos Sponza glTF\",\n";
    j << "    \"triangles\": " << sc.nT << ",\n";
    j << "    \"opaqueTriangles\": " << sc.nOpaque << ",\n";
    j << "    \"alphaMaskTriangles\": " << sc.nAlphaMask << ",\n";
    j << "    \"textures512\": " << sc.texs.size() << ",\n";
    j << "    \"evalSurfels\": " << NK << ",\n";
    j << "    \"shadowedInteriorSurfels\": " << nShadowedInterior << ",\n";
    j << "    \"bitGridDim\": [128, 64, 96],\n";
    j << "    \"bitGridOccupiedCells\": " << bitGrid.occCells << ",\n";
    j << "    \"bitGridOrientedSurfels\": " << bitGrid.nSurfels << ",\n";
    j << "    \"wavePackets\": " << nPackets << ",\n";
    j << "    \"breachSphere\": [" << breachCenter[0] << "," << breachCenter[1] << "," << breachCenter[2] << "," << breachRad << "],\n";
    j << "    \"breachCarvedTriangles\": " << breachedTriCount << "\n";
    j << "  },\n";
    j << "  \"benchmark1_gi\": {\n";
    j << "    \"ptGt512SppMs\": " << ptGt512Ms << ",\n";
    j << "    \"ptGtMeanLum\": " << gtMeanLum << ",\n";
    j << "    \"ptGtShadowedMeanLum\": " << gtShadMeanLum << ",\n";
    j << "    \"vramBytes\": {\n";
    j << "      \"dxrBlasFastTrace\": " << asStatic.blasBytes << ",\n";
    j << "      \"dxrBlasAllowUpdate\": " << asUpdate.blasBytes << ",\n";
    j << "      \"dxrBlasFastBuild\": " << asFastBuild.blasBytes << ",\n";
    j << "      \"dxrBlasScratchFastBuild\": " << asFastBuild.blasScratchBytes << ",\n";
    j << "      \"dxrTlas\": " << asStatic.tlasBytes << ",\n";
    j << "      \"dxrVertexPositions\": " << dxrVertBytes << ",\n";
    j << "      \"dxrTriMetadata48B\": " << dxrTriMetaBytes << ",\n";
    j << "      \"dxrTotal\": " << dxrTotalBytes << ",\n";
    j << "      \"bitFineLive64\": " << bitFineLiveBytes << ",\n";
    j << "      \"bitFineStatic64\": " << bitFineStaticBytes << ",\n";
    j << "      \"bitCoarse32\": " << bitCoarseBytes << ",\n";
    j << "      \"bitBrickBase\": " << bitBrickBaseBytes << ",\n";
    j << "      \"bitOccCellRange\": " << bitOccRangeBytes << ",\n";
    j << "      \"bitSurfGeom8B\": " << bitSurfGeomBytes << ",\n";
    j << "      \"bitSurfRad4B\": " << bitSurfRadBytes << ",\n";
    j << "      \"bitSurfCell4B\": " << bitSurfCellBytes << ",\n";
    j << "      \"bitSurfelTotal\": " << bitTotalBytes << "\n";
    j << "    },\n";
    j << "    \"dynamicUpdates\": {\n";
    j << "      \"dxrBlasRefit\": "; writeStatsJson(j, blasRefitStats); j << ",\n";
    j << "      \"dxrBlasRebuildFastBuild\": "; writeStatsJson(j, blasRebFBStats); j << ",\n";
    j << "      \"dxrBlasRebuildFastTrace\": "; writeStatsJson(j, blasRebFTStats); j << ",\n";
    j << "      \"dxrTlasRebuild\": "; writeStatsJson(j, tlasRebStats); j << ",\n";
    j << "      \"bitSurfelUpdateDyn\": "; writeStatsJson(j, bitUpdStats); j << ",\n";
    j << "      \"bitSurfelRelight\": "; writeStatsJson(j, relightStats); j << ",\n";
    j << "      \"probeBake48x24x36\": "; writeStatsJson(j, probeBakeStats); j << "\n";
    j << "    },\n";
    j << "    \"dynamicBreach\": {\n";
    j << "      \"nearBreachShadowedSurfels\": " << nBreachZone << ",\n";
    j << "      \"dxrBreachLiftPct\": " << dxrBreachLiftPct << ",\n";
    j << "      \"bitSurfelBreachLiftPct\": " << bitBreachLiftPct << "\n";
    j << "    },\n";
    j << "    \"methods\": [\n";
    for (int m = 0; m < 6; m++) {
        const auto& bm = b1Methods[m];
        double mrays = (static_cast<double>(NK) * bm.rays) / (bm.stats.median * 1e3);
        double staticTotalMs = bm.isBit ? (bm.stats.median + relightStats.median + probeBakeStats.median)
                                        : (bm.stats.median + probeBakeStats.median);
        double dynRefitTotalMs = bm.isBit ? (staticTotalMs + bitUpdStats.median)
                                          : (staticTotalMs + blasRefitStats.median + tlasRebStats.median);
        double dynRebuildTotalMs = bm.isBit ? (staticTotalMs + bitUpdStats.median)
                                            : (staticTotalMs + blasRebFBStats.median + tlasRebStats.median);
        j << "      {\n";
        j << "        \"name\": \"" << bm.name << "\",\n";
        j << "        \"raysPerSurfel\": " << bm.rays << ",\n";
        j << "        \"totalRaysPerDispatch\": " << (NK * bm.rays) << ",\n";
        j << "        \"traceTiming\": "; writeStatsJson(j, bm.stats); j << ",\n";
        j << "        \"effectiveMraysPerSec\": " << mrays << ",\n";
        j << "        \"staticPerFrameTotalMs\": " << staticTotalMs << ",\n";
        j << "        \"dynamicRefitPerFrameTotalMs\": " << dynRefitTotalMs << ",\n";
        j << "        \"dynamicRebuildPerFrameTotalMs\": " << dynRebuildTotalMs << ",\n";
        j << "        \"rmseAllRgb\": " << bm.qual.rmseAll << ",\n";
        j << "        \"relErrAllPct\": " << bm.qual.relErrAllPct << ",\n";
        j << "        \"rmseShadowedRgb\": " << bm.qual.rmseShad << ",\n";
        j << "        \"relErrShadowedPct\": " << bm.qual.relErrShadPct << ",\n";
        j << "        \"meanLum\": " << bm.qual.meanLum << "\n";
        j << "      }" << (m + 1 < 6 ? "," : "") << "\n";
    }
    j << "    ]\n";
    j << "  },\n";

    j << "  \"benchmark2_visibility\": [\n";
    for (size_t i = 0; i < b2Results.size(); i++) {
        const auto& r = b2Results[i];
        j << "    {\n";
        j << "      \"camera\": \"" << r.cam << "\",\n";
        j << "      \"width\": " << r.W << ",\n";
        j << "      \"height\": " << r.H << ",\n";
        j << "      \"packetStats\": {\"visible\":" << r.visPkts << ",\"subPixel\":" << r.subPxPkts
          << ",\"medium\":" << r.medPkts << ",\"large\":" << r.largePkts << ",\"tileRefs\":" << r.tileRefs << "},\n";
        j << "      \"hw_tri_raster\": "; writeStatsJson(j, r.hwTri); j << ",\n";
        j << "      \"sm66_atomic64_splat\": {\n";
        j << "        \"clear\": "; writeStatsJson(j, r.a64Clear); j << ",\n";
        j << "        \"splat\": "; writeStatsJson(j, r.a64Splat); j << ",\n";
        j << "        \"resolve\": "; writeStatsJson(j, r.a64Resolve); j << ",\n";
        j << "        \"total\": "; writeStatsJson(j, r.a64Total); j << "\n";
        j << "      },\n";
        j << "      \"tile_binned_pkt\": {\n";
        j << "        \"bin\": "; writeStatsJson(j, r.tileBin); j << ",\n";
        j << "        \"resolve\": "; writeStatsJson(j, r.tileResolve); j << ",\n";
        j << "        \"total\": "; writeStatsJson(j, r.tileTotal); j << "\n";
        j << "      }";
        if (r.hasAccuracy) {
            j << ",\n      \"accuracyVsHwTri\": {\n";
            j << "        \"sm66_atomic64_splat\": {\"depthRmsM\":" << r.a64DepthRmsM
              << ",\"depthMedianMm\":" << r.a64DepthMedMm << ",\"depthP95M\":" << r.a64DepthP95M
              << ",\"holePct\":" << r.a64HolePct << ",\"overhangAllPxPct\":" << r.a64OverhangAllPct
              << ",\"overhangSkyPxPct\":" << r.a64OverhangSkyPct
              << ",\"rgbRmseAllPx\":" << r.a64RgbRmseAll << ",\"rgbRmseGeomPx\":" << r.a64RgbRmseGeom
              << ",\"psnrAllPxDb\":" << r.a64PsnrAll << "},\n";
            j << "        \"tile_binned_pkt\": {\"depthRmsM\":" << r.tileDepthRmsM
              << ",\"depthMedianMm\":" << r.tileDepthMedMm << ",\"depthP95M\":" << r.tileDepthP95M
              << ",\"holePct\":" << r.tileHolePct << ",\"overhangAllPxPct\":" << r.tileOverhangAllPct
              << ",\"overhangSkyPxPct\":" << r.tileOverhangSkyPct
              << ",\"rgbRmseAllPx\":" << r.tileRgbRmseAll << ",\"rgbRmseGeomPx\":" << r.tileRgbRmseGeom
              << ",\"psnrAllPxDb\":" << r.tilePsnrAll << "}\n";
            j << "      }\n";
        } else {
            j << "\n";
        }
        j << "    }" << (i + 1 < b2Results.size() ? "," : "") << "\n";
    }
    j << "  ],\n";

    // Benchmark 3: Real Wave-Blended Packets (wave_pkt) vs Direct Triangles & Nearest-Disc Point Splatting
    uint64_t wavePktBytes = static_cast<uint64_t>(nWavePkts) * sizeof(WavePacketRaw);
    uint64_t waveUvBytes = static_cast<uint64_t>(nWavePkts) * sizeof(WavePktUv);
    uint64_t waveEvalBytes = static_cast<uint64_t>(nWavePkts) * 48ull;
    uint64_t waveClipBytes = static_cast<uint64_t>(nWavePkts) * 32ull;
    uint64_t waveBoundsBytes = static_cast<uint64_t>(nWavePkts) * 16ull;
    uint64_t waveTileCountsBytes = static_cast<uint64_t>(MAX_TILE_SLOTS) * 4ull;
    uint64_t waveTileOffsetsBytes = static_cast<uint64_t>(MAX_TILE_SLOTS + 1u) * 4ull;
    uint64_t waveTileCursorsBytes = static_cast<uint64_t>(MAX_TILE_SLOTS) * 4ull;
    uint64_t waveTilePktsBytes = static_cast<uint64_t>(MAX_TILE_REFS) * 4ull;
    uint64_t wavePersistentBytes = wavePktBytes + waveUvBytes;
    uint64_t waveProjWorkingBytes = waveEvalBytes + waveClipBytes + waveBoundsBytes;
    uint64_t waveTileAllocBytes = waveTileCountsBytes + waveTileOffsetsBytes + waveTileCursorsBytes + waveTilePktsBytes + 2048ull;

    j << "  \"benchmark3_wave_pkt\": {\n";
    j << "    \"shaderVariant\": \"SHADER_SPONZA_PKT_SHADOW + SHADER_SPONZA_PROJECT + SHADER_SPONZA_SCAN + SHADER_SPONZA_BIN + SHADER_SPONZA_RESOLVE_DB (csMainDB)\",\n";
    j << "    \"switches\": {\"adaptive\":true,\"clipSeed\":true,\"depthBuckets\":true,\"dsFix\":false,\"tileSize\":16,\"discMul\":" << waveSet.hdr.discMul
      << ",\"footMul\":" << waveSet.hdr.footMul << ",\"nearP\":" << waveSet.hdr.nearP << ",\"K\":" << waveSet.hdr.K << ",\"directLightOnly\":true,\"giEnabled\":false,\"lanternsEnabled\":false},\n";
    j << "    \"packetCount\": " << nWavePkts << ",\n";
    j << "    \"gate1AllViewsPass99Pct\": " << (allGate1Pass ? "true" : "false") << ",\n";
    j << "    \"vramBytes\": {\n";
    j << "      \"wavePacketsRaw112B\": " << wavePktBytes << ",\n";
    j << "      \"wavePacketUv64B\": " << waveUvBytes << ",\n";
    j << "      \"wavePersistentTotal\": " << wavePersistentBytes << ",\n";
    j << "      \"waveProjEval16_48B\": " << waveEvalBytes << ",\n";
    j << "      \"waveProjClip16_32B\": " << waveClipBytes << ",\n";
    j << "      \"waveProjBounds_16B\": " << waveBoundsBytes << ",\n";
    j << "      \"waveProjWorkingTotal\": " << waveProjWorkingBytes << ",\n";
    j << "      \"tileListsAllocated\": " << waveTileAllocBytes << ",\n";
    j << "      \"wavePktGrandTotalAllocated\": " << (wavePersistentBytes + waveProjWorkingBytes + waveTileAllocBytes) << "\n";
    j << "    },\n";
    j << "    \"gate5Views1280x800\": [\n";
    for (size_t i = 0; i < gateScores.size(); i++) {
        const auto& g = gateScores[i];
        j << "      {\n";
        j << "        \"view\": \"" << g.view << "\",\n";
        j << "        \"gate1VsBrowserPktDepth\": {\"available\":" << (g.hasBrowserRef ? "true" : "false")
          << ",\"within1cmPct\":" << g.gate1Within1cmPct << ",\"within1mmPct\":" << g.gate1Within1mmPct
          << ",\"hitDisagreePct\":" << g.gate1HitDisagreePct << ",\"rmsMm\":" << g.gate1RmsMm << "},\n";
        j << "        \"wave_pkt_vs_hw_tri\": {\"matchPct\":" << g.waveMatchPct << ",\"holePct\":" << g.waveHolePct
          << ",\"overhangPct\":" << g.waveOverhangPct << ",\"skyPct\":" << g.waveSkyPct
          << ",\"depthRmsMatchedM\":" << g.waveDepthRmsMatchedM << ",\"depthRmsMutM\":" << g.waveDepthRmsMutM
          << ",\"gt10cmMutPct\":" << g.waveGt10cmMutPct << ",\"gt10cmAllPct\":" << g.waveGt10cmAllPct << "},\n";
        j << "        \"tile_point_splat_vs_hw_tri\": {\"matchPct\":" << g.tileMatchPct << ",\"holePct\":" << g.tileHolePct
          << ",\"overhangPct\":" << g.tileOverhangPct << ",\"skyPct\":" << g.tileSkyPct
          << ",\"depthRmsMatchedM\":" << g.tileDepthRmsMatchedM << ",\"depthRmsMutM\":" << g.tileDepthRmsMutM
          << ",\"gt10cmMutPct\":" << g.tileGt10cmMutPct << ",\"gt10cmAllPct\":" << g.tileGt10cmAllPct << "}\n";
        j << "      }" << (i + 1 < gateScores.size() ? "," : "") << "\n";
    }
    j << "    ],\n";
    j << "    \"directLightTimings\": [\n";
    for (size_t i = 0; i < b3Cases.size(); i++) {
        const auto& c = b3Cases[i];
        j << "      {\n";
        j << "        \"camera\": \"" << c.cam << "\",\n";
        j << "        \"width\": " << c.W << ",\n";
        j << "        \"height\": " << c.H << ",\n";
        j << "        \"wavePacketStats\": {\"visible\":" << c.waveVisPkts << ",\"tileRefs\":" << c.waveTileRefs
          << ",\"tileListUsedBytes\":" << (static_cast<uint64_t>(c.waveTileRefs) * 4ull) << "},\n";
        j << "        \"tilePointSplatStats\": {\"visible\":" << c.tileVisPkts << ",\"tileRefs\":" << c.tileTileRefs << "},\n";
        j << "        \"hw_tri_direct\": {\n";
        j << "          \"shadow\": "; writeStatsJson(j, c.triSh); j << ",\n";
        j << "          \"raster\": "; writeStatsJson(j, c.triRas); j << ",\n";
        j << "          \"total\": "; writeStatsJson(j, c.triTot); j << "\n";
        j << "        },\n";
        j << "        \"tile_point_splat_direct\": {\n";
        j << "          \"shadow\": "; writeStatsJson(j, c.tileSh); j << ",\n";
        j << "          \"bin\": "; writeStatsJson(j, c.tileBin); j << ",\n";
        j << "          \"resolve\": "; writeStatsJson(j, c.tileRes); j << ",\n";
        j << "          \"primaryOnly\": "; writeStatsJson(j, c.tilePrim); j << ",\n";
        j << "          \"total\": "; writeStatsJson(j, c.tileTot); j << "\n";
        j << "        },\n";
        j << "        \"wave_pkt\": {\n";
        j << "          \"shadow\": "; writeStatsJson(j, c.waveSh); j << ",\n";
        j << "          \"bin\": "; writeStatsJson(j, c.waveBin); j << ",\n";
        j << "          \"resolve\": "; writeStatsJson(j, c.waveRes); j << ",\n";
        j << "          \"primaryOnly\": "; writeStatsJson(j, c.wavePrim); j << ",\n";
        j << "          \"total\": "; writeStatsJson(j, c.waveTot); j << "\n";
        j << "        },\n";
        j << "        \"ratios\": {\"waveOverTriTotal\":" << (c.waveTot.median / std::max(c.triTot.median, 1e-6))
          << ",\"waveOverTriPrimaryOnly\":" << (c.wavePrim.median / std::max(c.triRas.median, 1e-6))
          << ",\"tilePointSplatOverTriTotal\":" << (c.tileTot.median / std::max(c.triTot.median, 1e-6)) << "}\n";
        j << "      }" << (i + 1 < b3Cases.size() ? "," : "") << "\n";
    }
    j << "    ]\n";
    j << "  }\n";
    j << "}\n";
    j.close();

    if (enableDebug) {
        dx.flushDebugMessages();
        printf("DX12 Debug Layer summary: %u errors, %u warnings.\n", dx.debugErrorCount, dx.debugWarnCount);
        if (dx.debugErrorCount > 0) return 2;
    }
    auto elapsedS = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStartAll).count();
    printf("\nAll benchmarks complete in %.2f s. Saved verbatim RESULTS.json + PPM renders.\n", elapsedS);
    return 0;
}
