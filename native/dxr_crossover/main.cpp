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
struct alignas(256) CrossoverCB {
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
    float misc0[4];
    uint32_t dims[4];
    uint32_t counts[4];
    uint32_t passCfg[4];
};
static_assert(sizeof(CrossoverCB) == 512, "CrossoverCB expected 512 bytes");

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

// ============================================================ Camera & Lighting Helpers
static void fillCameraLookAtCB(CrossoverCB& cb, const float eye[3], const float target[3], float fovY, float nearP, float farP, uint32_t W, uint32_t H) {
    float fwd[3] = { target[0] - eye[0], target[1] - eye[1], target[2] - eye[2] };
    float fl = std::sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    fwd[0] /= fl; fwd[1] /= fl; fwd[2] /= fl;

    // Right-handed lookAt basis with +X right, +Y up, +Z forward (clockwise front-face in DX12!)
    float worldUp[3] = { 0.0f, 1.0f, 0.0f };
    float right[3] = {
        worldUp[1] * fwd[2] - worldUp[2] * fwd[1],
        worldUp[2] * fwd[0] - worldUp[0] * fwd[2],
        worldUp[0] * fwd[1] - worldUp[1] * fwd[0]
    };
    float rl = std::sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2]);
    right[0] /= rl; right[1] /= rl; right[2] /= rl;

    float up[3] = {
        fwd[1] * right[2] - fwd[2] * right[1],
        fwd[2] * right[0] - fwd[0] * right[2],
        fwd[0] * right[1] - fwd[1] * right[0]
    };

    float aspect = static_cast<float>(W) / static_cast<float>(H);
    float tanY = std::tan(fovY * 0.5f);
    float tanX = tanY * aspect;
    float f = 1.0f / tanY;

    float rx = -(right[0]*eye[0] + right[1]*eye[1] + right[2]*eye[2]);
    float uy = -(up[0]*eye[0] + up[1]*eye[1] + up[2]*eye[2]);
    float zz = -(fwd[0]*eye[0] + fwd[1]*eye[1] + fwd[2]*eye[2]);
    float a = farP / (farP - nearP), b = -(farP * nearP) / (farP - nearP);

    float vpCol[16] = {
        right[0] * f / aspect, up[0] * f, fwd[0] * a, fwd[0],
        right[1] * f / aspect, up[1] * f, fwd[1] * a, fwd[1],
        right[2] * f / aspect, up[2] * f, fwd[2] * a, fwd[2],
        rx * f / aspect,       uy * f,    zz * a + b, zz
    };
    std::memcpy(cb.vp, vpCol, sizeof(vpCol));
    cb.camPos_tanX[0] = eye[0]; cb.camPos_tanX[1] = eye[1]; cb.camPos_tanX[2] = eye[2]; cb.camPos_tanX[3] = tanX;
    cb.camRight_tanY[0] = right[0]; cb.camRight_tanY[1] = right[1]; cb.camRight_tanY[2] = right[2]; cb.camRight_tanY[3] = tanY;
    cb.camUp_near[0] = up[0]; cb.camUp_near[1] = up[1]; cb.camUp_near[2] = up[2]; cb.camUp_near[3] = nearP;
    cb.camFwd_far[0] = fwd[0]; cb.camFwd_far[1] = fwd[1]; cb.camFwd_far[2] = fwd[2]; cb.camFwd_far[3] = farP;
    cb.dims[0] = W; cb.dims[1] = H;
    cb.dims[2] = (W + 15u) / 16u; cb.dims[3] = (H + 15u) / 16u;
}

static void fillSponzaLightingCB(CrossoverCB& cb, const float gMin[3], const float gMax[3], uint32_t nEval, uint32_t nBitSurf) {
    const float elev = 62.0f * 3.14159265f / 180.0f;
    const float azim = 28.0f * 3.14159265f / 180.0f;
    float sunDir[3] = { std::cos(elev) * std::sin(azim), std::sin(elev), std::cos(elev) * std::cos(azim) };
    float shFwd[3] = { -sunDir[0], -sunDir[1], -sunDir[2] };
    float upRef[3] = { 0.0f, 1.0f, 0.0f };
    float rx = upRef[1] * shFwd[2] - upRef[2] * shFwd[1];
    float ry = upRef[2] * shFwd[0] - upRef[0] * shFwd[2];
    float rz = upRef[0] * shFwd[1] - upRef[1] * shFwd[0];
    float rl = std::sqrt(rx*rx + ry*ry + rz*rz);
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
    cb.misc0[0] = 0.0f; cb.misc0[1] = 0.0f; cb.misc0[2] = 0.0f; cb.misc0[3] = 0.0f;
    cb.counts[0] = nEval; cb.counts[1] = nBitSurf; cb.counts[2] = 0; cb.counts[3] = 0;
    cb.passCfg[0] = 0; cb.passCfg[1] = 1; cb.passCfg[2] = 1; cb.passCfg[3] = 0;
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
    static constexpr uint64_t CB_POOL_SIZE = 8ull * 1024ull * 1024ull;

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
                fprintf(stderr, "WARNING: D3D12GetDebugInterface failed.\n");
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
        if (enableDebug) device->QueryInterface(IID_PPV_ARGS(&infoQueue));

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

        D3D12_QUERY_HEAP_DESC thd{};
        thd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        thd.Count = MAX_TS;
        HR_CHECK(device->CreateQueryHeap(&thd, IID_PPV_ARGS(&tsHeap)));
        tsReadback = createBuffer(MAX_TS * 8ull, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        D3D12_DESCRIPTOR_HEAP_DESC shd{};
        shd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        shd.NumDescriptors = 640;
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

        // Shared Root Signature: b0, SRV t0..t21 (22), UAV u0..u11 (12), static samplers s0, s1
        D3D12_DESCRIPTOR_RANGE srvRange{};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 22;
        srvRange.BaseShaderRegister = 0;

        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 12;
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

    D3D12_GPU_VIRTUAL_ADDRESS allocCB(const CrossoverCB& cb) {
        uint64_t off = alignUp(cbCursor, 256ull);
        if (off + sizeof(CrossoverCB) > CB_POOL_SIZE) {
            fprintf(stderr, "FATAL: CB upload pool overflow!\n");
            std::exit(1);
        }
        std::memcpy(cbMapped + off, &cb, sizeof(CrossoverCB));
        cbCursor = off + sizeof(CrossoverCB);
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

    D3D12_CPU_DESCRIPTOR_HANDLE srvCpu(UINT idx) { auto h = srvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += static_cast<SIZE_T>(idx) * srvInc; return h; }
    D3D12_GPU_DESCRIPTOR_HANDLE srvGpu(UINT idx) { auto h = srvHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += static_cast<UINT64>(idx) * srvInc; return h; }
    D3D12_CPU_DESCRIPTOR_HANDLE rtvCpu(UINT idx) { auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += static_cast<SIZE_T>(idx) * rtvInc; return h; }
    D3D12_CPU_DESCRIPTOR_HANDLE dsvCpu(UINT idx) { auto h = dsvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += static_cast<SIZE_T>(idx) * dsvInc; return h; }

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

// ============================================================ DXR Single-BLAS & Multi-BLAS Helpers
struct BlasObj {
    ComPtr<ID3D12Resource> blas;
    uint64_t blasBytes = 0;
    uint64_t scratchBytes = 0;
    uint64_t updateScratchBytes = 0;
    uint64_t scratchPoolOffset = 0;
    uint32_t numGeoms = 0;
    D3D12_RAYTRACING_GEOMETRY_DESC geomDescs[2]{};
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS baseFlags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS overrideFlags) const {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{};
        in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        in.Flags = overrideFlags;
        in.NumDescs = numGeoms;
        in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        in.pGeometryDescs = geomDescs;
        return in;
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs() const { return inputs(baseFlags); }
};

struct TlasObj {
    ComPtr<ID3D12Resource> tlas;
    ComPtr<ID3D12Resource> scratch;
    ComPtr<ID3D12Resource> instBuf;
    uint64_t tlasBytes = 0;
    uint64_t scratchBytes = 0;
    uint64_t instBufBytes = 0;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
};

static BlasObj prepareBlas(Dx12Ctx& dx, D3D12_GPU_VIRTUAL_ADDRESS vertBaseAddr, uint32_t triOffset, uint32_t nOpaque, uint32_t nAlphaMask,
                           D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags, bool allNonOpaque = false) {
    BlasObj b{};
    b.baseFlags = flags;
    b.numGeoms = 0;
    uint64_t byteOff = static_cast<uint64_t>(triOffset) * 3ull * 12ull;
    if (nOpaque > 0) {
        auto& g = b.geomDescs[b.numGeoms++];
        g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        g.Flags = allNonOpaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_NONE : D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        g.Triangles.VertexBuffer.StartAddress = vertBaseAddr + byteOff;
        g.Triangles.VertexBuffer.StrideInBytes = 12;
        g.Triangles.VertexCount = nOpaque * 3u;
        g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    }
    if (nAlphaMask > 0) {
        auto& g = b.geomDescs[b.numGeoms++];
        g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        g.Triangles.VertexBuffer.StartAddress = vertBaseAddr + byteOff + static_cast<uint64_t>(nOpaque) * 3ull * 12ull;
        g.Triangles.VertexBuffer.StrideInBytes = 12;
        g.Triangles.VertexCount = nAlphaMask * 3u;
        g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    }
    auto in = b.inputs();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
    dx.device->GetRaytracingAccelerationStructurePrebuildInfo(&in, &info);
    b.blasBytes = alignUp(info.ResultDataMaxSizeInBytes, 256);
    b.scratchBytes = alignUp(std::max(info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes), 256);
    b.updateScratchBytes = alignUp(info.UpdateScratchDataSizeInBytes, 256);
    b.blas = dx.createBuffer(b.blasBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    return b;
}

static TlasObj buildTlasCustom(Dx12Ctx& dx, const std::vector<D3D12_RAYTRACING_INSTANCE_DESC>& insts,
                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE) {
    TlasObj t{};
    t.instBufBytes = insts.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
    t.instBuf = dx.uploadBufferData(insts.data(), t.instBufBytes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    t.inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    t.inputs.Flags = flags;
    t.inputs.NumDescs = static_cast<UINT>(insts.size());
    t.inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    t.inputs.InstanceDescs = t.instBuf->GetGPUVirtualAddress();

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
    dx.device->GetRaytracingAccelerationStructurePrebuildInfo(&t.inputs, &info);
    t.tlasBytes = alignUp(info.ResultDataMaxSizeInBytes, 256);
    t.scratchBytes = alignUp(std::max(info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes), 256);
    t.tlas = dx.createBuffer(t.tlasBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    t.scratch = dx.createBuffer(t.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    dx.resetCmd();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
    td.DestAccelerationStructureData = t.tlas->GetGPUVirtualAddress();
    td.Inputs = t.inputs;
    td.ScratchAccelerationStructureData = t.scratch->GetGPUVirtualAddress();
    dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
    dx.uavBarrier(t.tlas.Get());
    dx.execAndWait();
    return t;
}

static TlasObj buildTlas(Dx12Ctx& dx, const std::vector<ID3D12Resource*>& blasPtrs) {
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> insts(blasPtrs.size());
    for (size_t i = 0; i < blasPtrs.size(); i++) {
        auto& d = insts[i];
        std::memset(&d, 0, sizeof(d));
        d.Transform[0][0] = 1.0f; d.Transform[1][1] = 1.0f; d.Transform[2][2] = 1.0f;
        d.InstanceID = static_cast<UINT>(i);
        d.InstanceMask = 0xFF;
        d.AccelerationStructure = blasPtrs[i]->GetGPUVirtualAddress();
    }
    return buildTlasCustom(dx, insts);
}

static std::string getExeDir() {
    char buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf, len);
    for (char& c : p) if (c == '\\') c = '/';
    size_t slash = p.find_last_of('/');
    return (slash != std::string::npos) ? p.substr(0, slash + 1) : "./";
}

// Compute linear-interpolated crossover x* where curveA(x) becomes <= curveB(x) (returns -1.0 if never crosses)
static double findCrossoverX(const std::vector<double>& xs, const std::vector<double>& curveA, const std::vector<double>& curveB, size_t startIdx = 0) {
    for (size_t i = startIdx; i < xs.size(); i++) {
        double diff = curveA[i] - curveB[i]; // want diff <= 0
        if (diff <= 0.0) {
            if (i == startIdx) return xs[i];
            double prevDiff = curveA[i - 1] - curveB[i - 1];
            if (prevDiff <= 0.0) return xs[i];
            double t = prevDiff / (prevDiff - diff);
            return xs[i - 1] + t * (xs[i] - xs[i - 1]);
        }
    }
    return -1.0;
}

// ============================================================ Main Crossover & Hybrid Suite
int main(int argc, char** argv) {
    bool enableDebug = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--debug") == 0) enableDebug = true;
    }
    auto tStartAll = std::chrono::steady_clock::now();
    std::string baseDir = getExeDir();
    std::string dxilDir = baseDir + "dxil/";
    std::string sponzaDir = baseDir + "../../thread/external/sponza/";

    printf("=== Native RTX 5080 DX12 Crossover & Hybrid Suite ===\n");

    Dx12Ctx dx;
    dx.init(enableDebug);
    printf("GPU: %s (VRAM: %.2f GB, tsFreq: %llu Hz, WaveMin: %u, DXR1.1: %d, SM6.6: %d, Int64Atomics: %d)\n",
           dx.gpuName.c_str(),
           static_cast<double>(dx.adapterDesc.DedicatedVideoMemory) / (1024.0 * 1024.0 * 1024.0),
           static_cast<unsigned long long>(dx.tsFreq),
           dx.waveLaneMin, dx.hasRaytracing11, dx.hasSM66, dx.hasAtomicInt64);

    // 1. Load Khronos Sponza glTF + Build Eval Surfels, Bit-Surfel Grid, 64-Chunk Spatial Partition, and Test 2 Dynamic Matter
    SponzaScene sc;
    if (!loadSponzaGltf(sponzaDir, sc)) return 1;
    printf("Loaded Sponza: %u triangles (%u opaque, %u alpha-mask), %zu textures (512x512)\n",
           sc.nT, sc.nOpaque, sc.nAlphaMask, sc.texs.size());

    float gMin[3] = { sc.bMin[0] - 0.5f, sc.bMin[1] - 0.5f, sc.bMin[2] - 0.5f };
    float gMax[3] = { sc.bMax[0] + 0.5f, sc.bMax[1] + 0.5f, sc.bMax[2] + 0.5f };

    auto evalSet = scatterEvalSurfels(sc, gMin, gMax, 8192, 4.0f);
    uint32_t NK = static_cast<uint32_t>(evalSet.surfels.size());
    auto chunked = buildChunkedSponza(sc);
    uint32_t N_CHUNKS = static_cast<uint32_t>(chunked.chunks.size());
    auto bitGrid = buildBitSurfelGrid(sc, gMin, gMax, &chunked);
    auto dyn32 = buildDynamicMatter32(chunked);
    printf("Eval surfels: %u | Bit-Surfel Grid: %u cells, %u surfels | Spatial Chunks (8x2x4): %u non-empty | Test2 breaches touch %zu chunks\n",
           NK, bitGrid.occCells, bitGrid.nSurfels, N_CHUNKS, dyn32.touchedChunks.size());

    // Map each eval surfel to its spatial chunk index (0..N_CHUNKS-1) and build flat touch-order triangle index table for Test 1.5
    std::vector<uint32_t> evalChunkId(NK, 0u);
    {
        int8_t cellToChunk[64];
        std::fill(std::begin(cellToChunk), std::end(cellToChunk), static_cast<int8_t>(0));
        for (uint32_t ci = 0; ci < N_CHUNKS; ci++) {
            uint32_t cellId = chunked.chunks[ci].cellId;
            if (cellId < 64u) cellToChunk[cellId] = static_cast<int8_t>(ci);
        }
        float scSpan[3] = {
            std::max(sc.bMax[0] - sc.bMin[0], 1e-4f),
            std::max(sc.bMax[1] - sc.bMin[1], 1e-4f),
            std::max(sc.bMax[2] - sc.bMin[2], 1e-4f)
        };
        for (uint32_t i = 0; i < NK; i++) {
            const auto& s = evalSet.surfels[i];
            uint32_t gx = static_cast<uint32_t>(std::max(0, std::min(7, static_cast<int>(std::floor((s.p_r[0] - sc.bMin[0]) / scSpan[0] * 8.0f)))));
            uint32_t gy = static_cast<uint32_t>(std::max(0, std::min(1, static_cast<int>(std::floor((s.p_r[1] - sc.bMin[1]) / scSpan[1] * 2.0f)))));
            uint32_t gz = static_cast<uint32_t>(std::max(0, std::min(3, static_cast<int>(std::floor((s.p_r[2] - sc.bMin[2]) / scSpan[2] * 4.0f)))));
            evalChunkId[i] = static_cast<uint32_t>(cellToChunk[(gz * 2u + gy) * 8u + gx]);
        }
    }
    std::vector<uint32_t> touchOrderTriIds;
    touchOrderTriIds.reserve(sc.nT);
    for (uint32_t j = 0; j < N_CHUNKS; j++) {
        const auto& ch = chunked.chunks[chunked.touchOrder[j]];
        uint32_t nChTris = ch.nOpaque + ch.nAlphaMask;
        for (uint32_t t = 0; t < nChTris; t++) {
            touchOrderTriIds.push_back(ch.triBase + t);
        }
    }

    // 2. Upload Sponza Texture Array
    uint32_t numTex = static_cast<uint32_t>(sc.texs.size());
    D3D12_HEAP_PROPERTIES defHeap{}; defHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> atlasTex;
    {
        D3D12_RESOURCE_DESC ad{};
        ad.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        ad.Width = 512; ad.Height = 512; ad.DepthOrArraySize = static_cast<UINT16>(numTex);
        ad.MipLevels = 1; ad.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ad.SampleDesc.Count = 1;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &ad, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&atlasTex)));
        uint64_t rowPitch = alignUp(512u * 4u, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        uint64_t sliceBytes = rowPitch * 512u;
        auto stg = dx.createBuffer(sliceBytes * numTex, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* dst = nullptr; D3D12_RANGE rr{ 0, 0 };
        HR_CHECK(stg->Map(0, &rr, reinterpret_cast<void**>(&dst)));
        for (uint32_t i = 0; i < numTex; i++) {
            for (uint32_t y = 0; y < 512u; y++) {
                std::memcpy(dst + i * sliceBytes + y * rowPitch, sc.texs[i].px.data() + y * 512u * 4u, 512u * 4u);
            }
        }
        stg->Unmap(0, nullptr);
        dx.resetCmd();
        for (uint32_t i = 0; i < numTex; i++) {
            D3D12_TEXTURE_COPY_LOCATION dl{}; dl.pResource = atlasTex.Get(); dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dl.SubresourceIndex = i;
            D3D12_TEXTURE_COPY_LOCATION sl{}; sl.pResource = stg.Get(); sl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            sl.PlacedFootprint.Offset = i * sliceBytes;
            sl.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            sl.PlacedFootprint.Footprint.Width = 512; sl.PlacedFootprint.Footprint.Height = 512; sl.PlacedFootprint.Footprint.Depth = 1;
            sl.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(rowPitch);
            dx.cmd->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
        }
        dx.transition(atlasTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    }

    // 3. Upload Geometry & Build DXR Acceleration Structures (Monolithic, Chunked 64-BLAS, Test 2 GT, Test 2 Carved OPAQUE)
    auto vboBuf = dx.uploadBufferData(sc.vbo.data(), sc.vbo.size() * sizeof(TriVertex), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    auto dynBoxVboBuf = dx.uploadBufferData(dyn32.boxVbo.data(), dyn32.boxVbo.size() * sizeof(TriVertex), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);

    auto monoBlasPosBuf = dx.uploadBufferData(sc.blasPos.data(), sc.blasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto monoTriDataBuf = dx.uploadBufferData(sc.triData.data(), sc.triData.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    uint32_t monoGeomBases[2] = { 0u, sc.nOpaque };
    auto monoGeomBaseBuf = dx.uploadBufferData(monoGeomBases, sizeof(monoGeomBases), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto chunkBlasPosBuf = dx.uploadBufferData(chunked.blasPos.data(), chunked.blasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto chunkTriDataBuf = dx.uploadBufferData(chunked.triData.data(), chunked.triData.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto chunkGeomBaseBuf = dx.uploadBufferData(chunked.geomBases.data(), chunked.geomBases.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Build Monolithic Static FAST_TRACE BLAS + TLAS AND Monolithic FAST_BUILD BLAS + TLAS (for Test 1 ray-budget sweep)
    BlasObj monoBlasFT = prepareBlas(dx, monoBlasPosBuf->GetGPUVirtualAddress(), 0, sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, false);
    {
        auto scBuf = dx.createBuffer(monoBlasFT.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.resetCmd();
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.DestAccelerationStructureData = monoBlasFT.blas->GetGPUVirtualAddress();
        bd.Inputs = monoBlasFT.inputs();
        bd.ScratchAccelerationStructureData = scBuf->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        dx.uavBarrier(monoBlasFT.blas.Get());
        dx.execAndWait();
    }
    TlasObj monoTlasFT = buildTlas(dx, { monoBlasFT.blas.Get() });

    BlasObj monoBlasFB = prepareBlas(dx, monoBlasPosBuf->GetGPUVirtualAddress(), 0, sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
    auto monoScratchFB = dx.createBuffer(monoBlasFB.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {
        dx.resetCmd();
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.DestAccelerationStructureData = monoBlasFB.blas->GetGPUVirtualAddress();
        bd.Inputs = monoBlasFB.inputs();
        bd.ScratchAccelerationStructureData = monoScratchFB->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        dx.uavBarrier(monoBlasFB.blas.Get());
        dx.execAndWait();
    }
    TlasObj monoTlasFB = buildTlas(dx, { monoBlasFB.blas.Get() });

    // Build Chunked Multi-BLAS pools: FAST_TRACE, FAST_BUILD, ALLOW_UPDATE (each with non-overlapping parallel scratch pool!)
    std::vector<BlasObj> chunkBlasFT(N_CHUNKS), chunkBlasFB(N_CHUNKS), chunkBlasUpd(N_CHUNKS);
    uint64_t totalChunkFTBytes = 0, totalChunkFBBytes = 0, totalChunkUpdBytes = 0;
    uint64_t scratchPoolFTBytes = 0, scratchPoolFBBytes = 0, scratchPoolUpdBytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS chunkVertAddr = chunkBlasPosBuf->GetGPUVirtualAddress();

    for (uint32_t c = 0; c < N_CHUNKS; c++) {
        const auto& ch = chunked.chunks[c];
        chunkBlasFT[c] = prepareBlas(dx, chunkVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, false);
        chunkBlasFT[c].scratchPoolOffset = scratchPoolFTBytes;
        scratchPoolFTBytes += chunkBlasFT[c].scratchBytes;
        totalChunkFTBytes += chunkBlasFT[c].blasBytes;

        chunkBlasFB[c] = prepareBlas(dx, chunkVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
        chunkBlasFB[c].scratchPoolOffset = scratchPoolFBBytes;
        scratchPoolFBBytes += chunkBlasFB[c].scratchBytes;
        totalChunkFBBytes += chunkBlasFB[c].blasBytes;

        chunkBlasUpd[c] = prepareBlas(dx, chunkVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask,
                                      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE, false);
        chunkBlasUpd[c].scratchPoolOffset = scratchPoolUpdBytes;
        scratchPoolUpdBytes += chunkBlasUpd[c].scratchBytes;
        totalChunkUpdBytes += chunkBlasUpd[c].blasBytes;
    }

    auto chunkScratchFT = dx.createBuffer(scratchPoolFTBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto chunkScratchFB = dx.createBuffer(scratchPoolFBBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto chunkScratchUpd = dx.createBuffer(scratchPoolUpdBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto initialBuildAllChunks = [&](std::vector<BlasObj>& vec, ID3D12Resource* scratchPool) {
        dx.resetCmd();
        D3D12_GPU_VIRTUAL_ADDRESS baseS = scratchPool->GetGPUVirtualAddress();
        for (uint32_t c = 0; c < N_CHUNKS; c++) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = vec[c].blas->GetGPUVirtualAddress();
            bd.Inputs = vec[c].inputs();
            bd.ScratchAccelerationStructureData = baseS + vec[c].scratchPoolOffset;
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        }
        dx.uavBarrier(nullptr);
        dx.execAndWait();
    };
    initialBuildAllChunks(chunkBlasFT, chunkScratchFT.Get());
    initialBuildAllChunks(chunkBlasFB, chunkScratchFB.Get());
    initialBuildAllChunks(chunkBlasUpd, chunkScratchUpd.Get());

    std::vector<ID3D12Resource*> ftPtrs(N_CHUNKS), fbPtrs(N_CHUNKS), updPtrs(N_CHUNKS);
    for (uint32_t c = 0; c < N_CHUNKS; c++) {
        ftPtrs[c] = chunkBlasFT[c].blas.Get();
        fbPtrs[c] = chunkBlasFB[c].blas.Get();
        updPtrs[c] = chunkBlasUpd[c].blas.Get();
    }
    TlasObj chunkTlasFT = buildTlas(dx, ftPtrs);
    TlasObj chunkTlasFB = buildTlas(dx, fbPtrs);
    TlasObj chunkTlasUpd = buildTlas(dx, updPtrs);

    printf("Monolithic BLAS(FT)=%.2f MB + TLAS=%.4f MB | Chunked(%u) BLAS(FT)=%.2f MB (FB=%.2f MB, Upd=%.2f MB) + TLAS=%.4f MB\n",
           monoBlasFT.blasBytes / 1048576.0, monoTlasFT.tlasBytes / 1048576.0, N_CHUNKS,
           totalChunkFTBytes / 1048576.0, totalChunkFBBytes / 1048576.0, totalChunkUpdBytes / 1048576.0, chunkTlasFT.tlasBytes / 1048576.0);

    // Build Test 2 Dynamic Acceleration Structures:
    //   (a) dynBoxBlas: 24 tumbling OBBs (288 OPAQUE tris, FAST_BUILD)
    //   (b) t2GtTlas: Instance 0 = allNonOpaque Sponza (exact continuous sphere breach check), Instance 1 = dynBoxBlas
    //   (c) t2CarvedTlas: Instance 0 = physically carved OPAQUE Sponza (omitting tris whose centroid is inside the 8 breaches -> full OPAQUE RT speed!), Instance 1 = dynBoxBlas
    auto dynBoxPosBuf = dx.uploadBufferData(dyn32.boxBlasPos.data(), dyn32.boxBlasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    uint32_t nDynBoxTris = static_cast<uint32_t>(dyn32.boxTriData.size());
    BlasObj dynBoxBlas = prepareBlas(dx, dynBoxPosBuf->GetGPUVirtualAddress(), 0, nDynBoxTris, 0, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
    auto dynBoxScratch = dx.createBuffer(dynBoxBlas.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {
        dx.resetCmd();
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.DestAccelerationStructureData = dynBoxBlas.blas->GetGPUVirtualAddress();
        bd.Inputs = dynBoxBlas.inputs();
        bd.ScratchAccelerationStructureData = dynBoxScratch->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        dx.uavBarrier(dynBoxBlas.blas.Get());
        dx.execAndWait();
    }

    BlasObj sponzaAllNonOpaqueBlas = prepareBlas(dx, monoBlasPosBuf->GetGPUVirtualAddress(), 0, sc.nOpaque, sc.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, true);
    {
        auto scBuf = dx.createBuffer(sponzaAllNonOpaqueBlas.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.resetCmd();
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.DestAccelerationStructureData = sponzaAllNonOpaqueBlas.blas->GetGPUVirtualAddress();
        bd.Inputs = sponzaAllNonOpaqueBlas.inputs();
        bd.ScratchAccelerationStructureData = scBuf->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        dx.uavBarrier(sponzaAllNonOpaqueBlas.blas.Get());
        dx.execAndWait();
    }
    TlasObj t2GtTlas = buildTlas(dx, { sponzaAllNonOpaqueBlas.blas.Get(), dynBoxBlas.blas.Get() });

    // Fixed-Building + Analytic Per-Hit Openings 1-instance FAST_BUILD TLAS for Test 1 (0.000 ms BLAS rebuild!)
    D3D12_RAYTRACING_INSTANCE_DESC fixedOpenInst{};
    fixedOpenInst.Transform[0][0] = 1.0f; fixedOpenInst.Transform[1][1] = 1.0f; fixedOpenInst.Transform[2][2] = 1.0f;
    fixedOpenInst.InstanceID = 0u;
    fixedOpenInst.InstanceMask = 0xFF;
    fixedOpenInst.AccelerationStructure = sponzaAllNonOpaqueBlas.blas->GetGPUVirtualAddress();
    TlasObj fixedOpeningsTlas = buildTlasCustom(dx, { fixedOpenInst }, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD);
    std::vector<TriData> t2GtTris = sc.triData;
    t2GtTris.insert(t2GtTris.end(), dyn32.boxTriData.begin(), dyn32.boxTriData.end());
    auto t2GtTriDataBuf = dx.uploadBufferData(t2GtTris.data(), t2GtTris.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    uint32_t t2GtGeomBases[4] = { 0u, sc.nOpaque, sc.nT, sc.nT };
    auto t2GtGeomBaseBuf = dx.uploadBufferData(t2GtGeomBases, sizeof(t2GtGeomBases), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // (d) Fair Fixed-Building Instanced-Box TLAS (dxr_fixed_bldg_instboxes):
    //     Frozen static Sponza FAST_TRACE BLAS (Instance 0) + 1 frozen unit-box [-1,+1]^3 BLAS instanced 24x via TLAS transforms (25 instances, 0 BLAS rebuilds!)
    std::vector<float> unitBoxPos;
    unitBoxPos.reserve(12 * 9);
    {
        static const int faceIdx[6][4] = {
            { 1, 5, 7, 3 }, { 4, 0, 2, 6 }, { 2, 3, 7, 6 },
            { 4, 5, 1, 0 }, { 5, 4, 6, 7 }, { 0, 1, 3, 2 },
        };
        float uc[8][3];
        for (int c = 0; c < 8; c++) {
            uc[c][0] = (c & 1) ? 1.0f : -1.0f;
            uc[c][1] = (c & 2) ? 1.0f : -1.0f;
            uc[c][2] = (c & 4) ? 1.0f : -1.0f;
        }
        for (int f = 0; f < 6; f++) {
            int tv[2][3] = { { faceIdx[f][0], faceIdx[f][1], faceIdx[f][2] }, { faceIdx[f][0], faceIdx[f][2], faceIdx[f][3] } };
            for (int t2 = 0; t2 < 2; t2++) {
                for (int k = 0; k < 3; k++) {
                    const float* vp = uc[tv[t2][k]];
                    unitBoxPos.push_back(vp[0]); unitBoxPos.push_back(vp[1]); unitBoxPos.push_back(vp[2]);
                }
            }
        }
    }
    auto unitBoxPosBuf = dx.uploadBufferData(unitBoxPos.data(), unitBoxPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    BlasObj unitBoxBlas = prepareBlas(dx, unitBoxPosBuf->GetGPUVirtualAddress(), 0, 12u, 0, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, false);
    {
        auto scBuf = dx.createBuffer(unitBoxBlas.scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.resetCmd();
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.DestAccelerationStructureData = unitBoxBlas.blas->GetGPUVirtualAddress();
        bd.Inputs = unitBoxBlas.inputs();
        bd.ScratchAccelerationStructureData = scBuf->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        dx.uavBarrier(unitBoxBlas.blas.Get());
        dx.execAndWait();
    }
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> t2InstBoxDescs(1u + DynamicMatterSet::N_BOXES);
    std::vector<uint32_t> t2InstBoxGeomBases((1u + DynamicMatterSet::N_BOXES) * 2u);
    {
        auto& d0 = t2InstBoxDescs[0];
        std::memset(&d0, 0, sizeof(d0));
        d0.Transform[0][0] = 1.0f; d0.Transform[1][1] = 1.0f; d0.Transform[2][2] = 1.0f;
        d0.InstanceID = 0u;
        d0.InstanceMask = 0xFF;
        d0.AccelerationStructure = sponzaAllNonOpaqueBlas.blas->GetGPUVirtualAddress();
        t2InstBoxGeomBases[0] = 0u;
        t2InstBoxGeomBases[1] = sc.nOpaque;

        for (uint32_t bi = 0; bi < DynamicMatterSet::N_BOXES; bi++) {
            const auto& b = dyn32.boxes[bi];
            float hx = b.ax_hx[3], hy = b.ay_hy[3], hz = b.az_hz[3];
            auto& db = t2InstBoxDescs[1u + bi];
            std::memset(&db, 0, sizeof(db));
            db.Transform[0][0] = b.ax_hx[0] * hx; db.Transform[0][1] = b.ay_hy[0] * hy; db.Transform[0][2] = b.az_hz[0] * hz; db.Transform[0][3] = b.center_pad[0];
            db.Transform[1][0] = b.ax_hx[1] * hx; db.Transform[1][1] = b.ay_hy[1] * hy; db.Transform[1][2] = b.az_hz[1] * hz; db.Transform[1][3] = b.center_pad[1];
            db.Transform[2][0] = b.ax_hx[2] * hx; db.Transform[2][1] = b.ay_hy[2] * hy; db.Transform[2][2] = b.az_hz[2] * hz; db.Transform[2][3] = b.center_pad[2];
            db.InstanceID = 1u + bi;
            db.InstanceMask = 0xFF;
            db.AccelerationStructure = unitBoxBlas.blas->GetGPUVirtualAddress();
            t2InstBoxGeomBases[(1u + bi) * 2u + 0u] = sc.nT + bi * 12u;
            t2InstBoxGeomBases[(1u + bi) * 2u + 1u] = sc.nT + bi * 12u;
        }
    }
    TlasObj t2InstBoxTlas = buildTlasCustom(dx, t2InstBoxDescs, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD);
    auto t2InstBoxGeomBaseBuf = dx.uploadBufferData(t2InstBoxGeomBases.data(), t2InstBoxGeomBases.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Carved 60-chunk FAST_BUILD Sponza + 24-box dynamic BLAS = 61-instance TLAS for Test 2 dxr_full_2bounce_dynamic
    // (Rebuild timing AND trace timing/accuracy use the EXACT SAME 61-instance chunked FAST_BUILD TLAS!)
    auto carvedChunked = buildCarvedChunkedScene(chunked, dyn32);
    uint32_t N_CARVED_CHUNKS = static_cast<uint32_t>(carvedChunked.chunks.size());
    auto carvedPosBuf = dx.uploadBufferData(carvedChunked.blasPos.data(), carvedChunked.blasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto carvedTriDataBuf = dx.uploadBufferData(carvedChunked.triData.data(), carvedChunked.triData.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto t2CarvedGeomBaseBuf = dx.uploadBufferData(carvedChunked.geomBases.data(), carvedChunked.geomBases.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    std::vector<BlasObj> t2CarvedChunkBlasFB(N_CARVED_CHUNKS);
    uint64_t t2CarvedBlasBytes = 0, t2CarvedScratchBytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS carvedVertAddr = carvedPosBuf->GetGPUVirtualAddress();
    for (uint32_t c = 0; c < N_CARVED_CHUNKS; c++) {
        const auto& ch = carvedChunked.chunks[c];
        t2CarvedChunkBlasFB[c] = prepareBlas(dx, carvedVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask,
                                             D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
        t2CarvedChunkBlasFB[c].scratchPoolOffset = t2CarvedScratchBytes;
        t2CarvedScratchBytes += t2CarvedChunkBlasFB[c].scratchBytes;
        t2CarvedBlasBytes += t2CarvedChunkBlasFB[c].blasBytes;
    }
    auto t2CarvedScratchFB = dx.createBuffer(t2CarvedScratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    {
        dx.resetCmd();
        D3D12_GPU_VIRTUAL_ADDRESS baseS = t2CarvedScratchFB->GetGPUVirtualAddress();
        for (uint32_t c = 0; c < N_CARVED_CHUNKS; c++) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = t2CarvedChunkBlasFB[c].blas->GetGPUVirtualAddress();
            bd.Inputs = t2CarvedChunkBlasFB[c].inputs();
            bd.ScratchAccelerationStructureData = baseS + t2CarvedChunkBlasFB[c].scratchPoolOffset;
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        }
        dx.uavBarrier(nullptr);
        dx.execAndWait();
    }
    std::vector<ID3D12Resource*> t2CarvedInstPtrs(N_CARVED_CHUNKS + 1u);
    for (uint32_t c = 0; c < N_CARVED_CHUNKS; c++) t2CarvedInstPtrs[c] = t2CarvedChunkBlasFB[c].blas.Get();
    t2CarvedInstPtrs[N_CARVED_CHUNKS] = dynBoxBlas.blas.Get();
    TlasObj t2CarvedTlas = buildTlas(dx, t2CarvedInstPtrs);

    // 4. Upload Test 1 & Test 2 Shared Buffers (Eval Surfels, Bit-Surfel Grid, Dynamic Bitfields, Edits)
    auto evalSurfelBuf = dx.uploadBufferData(evalSet.surfels.data(), evalSet.surfels.size() * sizeof(EvalSurfel), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    std::vector<uint32_t> giAuxData;
    giAuxData.insert(giAuxData.end(), evalSet.cellRanges.begin(), evalSet.cellRanges.end());
    giAuxData.insert(giAuxData.end(), evalSet.cellIdx.begin(), evalSet.cellIdx.end());
    auto giAuxBuf = dx.uploadBufferData(giAuxData.data(), giAuxData.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Test 1 edit list: 1.25 m carve sphere at each touched chunk center in touchOrder
    std::vector<float> t1Edits(N_CHUNKS * 4u);
    for (uint32_t i = 0; i < N_CHUNKS; i++) {
        const auto& ch = chunked.chunks[chunked.touchOrder[i]];
        t1Edits[i * 4 + 0] = ch.center[0];
        t1Edits[i * 4 + 1] = ch.center[1];
        t1Edits[i * 4 + 2] = ch.center[2];
        t1Edits[i * 4 + 3] = 1.25f;
    }
    auto t1EditsBuf = dx.uploadBufferData(t1Edits.data(), t1Edits.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto t2BreachesBuf = dx.uploadBufferData(dyn32.breachSpheres.data(), dyn32.breachSpheres.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto t2DynBoxesBuf = dx.uploadBufferData(dyn32.boxes.data(), dyn32.boxes.size() * sizeof(DynBoxGPU), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    auto bitFineLive64Buf = dx.uploadBufferData(bitGrid.fineMaskU64.data(), bitGrid.fineMaskU64.size() * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bitFineStatic64Buf = dx.uploadBufferData(bitGrid.fineMaskU64.data(), bitGrid.fineMaskU64.size() * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitCoarse32Buf = dx.uploadBufferData(bitGrid.coarseMask32.data(), bitGrid.coarseMask32.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bitBrickBaseBuf = dx.uploadBufferData(bitGrid.brickBase.data(), bitGrid.brickBase.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto occCellRangeBuf = dx.uploadBufferData(bitGrid.occCellRange.data(), bitGrid.occCellRange.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfGeomBuf = dx.uploadBufferData(bitGrid.bitSurfGeom.data(), bitGrid.bitSurfGeom.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfCellBuf = dx.uploadBufferData(bitGrid.bitSurfCell.data(), bitGrid.bitSurfCell.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto bitSurfRadBuf = dx.createBuffer(std::max<uint64_t>(bitGrid.nSurfels, 1u) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 96 KB dynamic-matter 64-bit brick bitfield + 1.5 KB coarse + 48 KB brickObjMask + 144 face radiances
    std::vector<uint64_t> zero96KB(12288, 0ull);
    std::vector<uint32_t> zero48KB(12288, 0u);
    auto dynFine64Buf = dx.uploadBufferData(zero96KB.data(), 12288ull * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto dynCoarse32Buf = dx.uploadBufferData(zero48KB.data(), 384ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto dynBrickObjMaskBuf = dx.uploadBufferData(zero48KB.data(), 12288ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto dynBoxRadBuf = dx.uploadBufferData(zero48KB.data(), 256ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // Test 1.5: Bent & Shattered Geometry Dynamic Geometry Buffers, Dedicated Chunk BLAS/TLAS Pools, and Real GPU Re-Voxelization Buffers
    auto touchOrderTriIdsBuf = dx.uploadBufferData(touchOrderTriIds.data(), touchOrderTriIds.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto defChunkPosBuf = dx.uploadBufferData(chunked.blasPos.data(), chunked.blasPos.size() * sizeof(float), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defChunkTriDataBuf = dx.uploadBufferData(chunked.triData.data(), chunked.triData.size() * sizeof(TriData), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto brickChunkMask64Buf = dx.uploadBufferData(bitGrid.brickChunkMask64.data(), bitGrid.brickChunkMask64.size() * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    std::vector<uint32_t> zeroDefFine32(24576, 0u);
    auto defFine32Buf = dx.uploadBufferData(zeroDefFine32.data(), 24576ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defCoarse32Buf = dx.uploadBufferData(zero48KB.data(), 384ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defActiveBricksBuf = dx.uploadBufferData(zero48KB.data(), 12288ull * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defActiveCountBuf = dx.uploadBufferData(zero48KB.data(), 64ull * 4ull, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const uint32_t F_VOXELS = BitSurfelGrid::F_CELLS; // 128 * 64 * 96 = 786,432
    const uint32_t F_VOX_FACES = F_VOXELS * 6u;       // 6-face oriented dynamic voxel slots (+X,-X,+Y,-Y,+Z,-Z)
    const uint32_t MAX_LARGE_TILES = 131072u;
    std::vector<uint64_t> zeroDefVox6(F_VOX_FACES, 0ull);
    std::vector<uint32_t> zeroDefVoxU32(F_VOX_FACES, 0u);
    auto defVoxGeomBuf     = dx.uploadBufferData(zeroDefVox6.data(),   static_cast<uint64_t>(F_VOX_FACES) * 8ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defVoxRadBuf      = dx.uploadBufferData(zeroDefVoxU32.data(), static_cast<uint64_t>(F_VOX_FACES) * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defVoxFaceMaskBuf = dx.uploadBufferData(zeroDefVoxU32.data(), static_cast<uint64_t>(F_VOXELS)    * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto defLargeTilesBuf  = dx.createBuffer(static_cast<uint64_t>(MAX_LARGE_TILES) * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    std::vector<BlasObj> defChunkBlasFB(N_CHUNKS), defChunkBlasUpd(N_CHUNKS);
    uint64_t defScratchFBBytes = 0, defScratchUpdBytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS defVertAddr = defChunkPosBuf->GetGPUVirtualAddress();
    for (uint32_t c = 0; c < N_CHUNKS; c++) {
        const auto& ch = chunked.chunks[c];
        defChunkBlasFB[c] = prepareBlas(dx, defVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, false);
        defChunkBlasFB[c].scratchPoolOffset = defScratchFBBytes;
        defScratchFBBytes += defChunkBlasFB[c].scratchBytes;

        defChunkBlasUpd[c] = prepareBlas(dx, defVertAddr, ch.triBase, ch.nOpaque, ch.nAlphaMask,
                                         D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE, false);
        defChunkBlasUpd[c].scratchPoolOffset = defScratchUpdBytes;
        defScratchUpdBytes += defChunkBlasUpd[c].scratchBytes;
    }
    auto defChunkScratchFB  = dx.createBuffer(defScratchFBBytes,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto defChunkScratchUpd = dx.createBuffer(defScratchUpdBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    initialBuildAllChunks(defChunkBlasFB,  defChunkScratchFB.Get());
    initialBuildAllChunks(defChunkBlasUpd, defChunkScratchUpd.Get());
    std::vector<ID3D12Resource*> defFbPtrs(N_CHUNKS), defUpdPtrs(N_CHUNKS);
    for (uint32_t c = 0; c < N_CHUNKS; c++) {
        defFbPtrs[c] = defChunkBlasFB[c].blas.Get();
        defUpdPtrs[c] = defChunkBlasUpd[c].blas.Get();
    }
    TlasObj defChunkTlasFB  = buildTlas(dx, defFbPtrs);
    TlasObj defChunkTlasUpd = buildTlas(dx, defUpdPtrs);

    const uint32_t P_PROBES = 48u * 24u * 36u;
    const uint32_t PT_ACCUM_ELEMS = std::max<uint32_t>(NK * 8u, 65536u);
    auto probeGridBuf = dx.createBuffer(P_PROBES * 6ull * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto giIrradBuf = dx.createBuffer(NK * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto ptAccumBuf = dx.createBuffer(static_cast<uint64_t>(PT_ACCUM_ELEMS) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto zeroIrradStg = dx.createBuffer(static_cast<uint64_t>(PT_ACCUM_ELEMS) * 16ull, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    { void* p = nullptr; D3D12_RANGE rr{ 0, 0 }; HR_CHECK(zeroIrradStg->Map(0, &rr, &p)); std::memset(p, 0, static_cast<uint64_t>(PT_ACCUM_ELEMS) * 16ull); zeroIrradStg->Unmap(0, nullptr); }

    // 5. Shadow Map & Render Targets (1280x800 and 1920x1080)
    ComPtr<ID3D12Resource> shadowMapTex;
    {
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = 2048; d.Height = 2048; d.DepthOrArraySize = 1; d.MipLevels = 1;
        d.Format = DXGI_FORMAT_R32_TYPELESS; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE cv{}; cv.Format = DXGI_FORMAT_D32_FLOAT; cv.DepthStencil.Depth = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv, IID_PPV_ARGS(&shadowMapTex)));
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{}; dsv.Format = DXGI_FORMAT_D32_FLOAT; dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dx.device->CreateDepthStencilView(shadowMapTex.Get(), &dsv, dx.dsvCpu(0));
    }

    struct ResTargets {
        uint32_t W, H;
        ComPtr<ID3D12Resource> visBuf;
        ComPtr<ID3D12Resource> outColor;
        ComPtr<ID3D12Resource> outDepth;
        ComPtr<ID3D12Resource> hwDepth;
        UINT rtvIdx, dsvIdx;
    };
    auto createResTargets = [&](uint32_t W, uint32_t H, UINT rtvIdx, UINT dsvIdx) -> ResTargets {
        ResTargets rt{ W, H, nullptr, nullptr, nullptr, nullptr, rtvIdx, dsvIdx };
        rt.visBuf = dx.createBuffer(static_cast<uint64_t>(W) * H * 8ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_RESOURCE_DESC cd{}; cd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; cd.Width = W; cd.Height = H; cd.DepthOrArraySize = 1; cd.MipLevels = 1;
        cd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; cd.SampleDesc.Count = 1; cd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_CLEAR_VALUE ccv{}; ccv.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ccv.Color[0] = 0.25f; ccv.Color[1] = 0.45f; ccv.Color[2] = 0.78f; ccv.Color[3] = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &cd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &ccv, IID_PPV_ARGS(&rt.outColor)));
        dx.device->CreateRenderTargetView(rt.outColor.Get(), nullptr, dx.rtvCpu(rtvIdx));

        D3D12_RESOURCE_DESC dd{}; dd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; dd.Width = W; dd.Height = H; dd.DepthOrArraySize = 1; dd.MipLevels = 1;
        dd.Format = DXGI_FORMAT_R32_FLOAT; dd.SampleDesc.Count = 1; dd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &dd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&rt.outDepth)));

        D3D12_RESOURCE_DESC hd{}; hd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; hd.Width = W; hd.Height = H; hd.DepthOrArraySize = 1; hd.MipLevels = 1;
        hd.Format = DXGI_FORMAT_R32_TYPELESS; hd.SampleDesc.Count = 1; hd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE hcv{}; hcv.Format = DXGI_FORMAT_D32_FLOAT; hcv.DepthStencil.Depth = 1.0f;
        HR_CHECK(dx.device->CreateCommittedResource(&defHeap, D3D12_HEAP_FLAG_NONE, &hd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &hcv, IID_PPV_ARGS(&rt.hwDepth)));
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{}; dsv.Format = DXGI_FORMAT_D32_FLOAT; dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dx.device->CreateDepthStencilView(rt.hwDepth.Get(), &dsv, dx.dsvCpu(dsvIdx));
        return rt;
    };
    auto rt800 = createResTargets(1280, 800, 0, 1);
    auto rt1080 = createResTargets(1920, 1080, 1, 2);

    // 6. Populate Test 1 & Test 2 Descriptor Tables
    auto writeAtlasSRV = [&](UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R8G8B8A8_UNORM; d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Texture2DArray.MipLevels = 1; d.Texture2DArray.ArraySize = numTex;
        dx.device->CreateShaderResourceView(atlasTex.Get(), &d, dx.srvCpu(slot));
    };
    auto writeShadowSRV = [&](UINT slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = DXGI_FORMAT_R32_FLOAT; d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; d.Texture2D.MipLevels = 1;
        dx.device->CreateShaderResourceView(shadowMapTex.Get(), &d, dx.srvCpu(slot));
    };
    auto fillT12Srv = [&](UINT base, ID3D12Resource* tlas, ID3D12Resource* trisBuf, UINT nTris, ID3D12Resource* geomBasesBuf, UINT nInsts, ID3D12Resource* editsBuf, UINT nEdits) {
        dx.createTlasSRV(base + 0, tlas);
        dx.createStructSRV(base + 1, trisBuf, nTris, sizeof(TriData));
        writeAtlasSRV(base + 2);
        dx.createStructSRV(base + 3, evalSurfelBuf.Get(), NK, sizeof(EvalSurfel));
        dx.createStructSRV(base + 4, geomBasesBuf, nInsts, 8);
        dx.createStructSRV(base + 5, editsBuf, std::max(1u, nEdits), 16);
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
        dx.createStructSRV(base + 17, t2DynBoxesBuf.Get(), DynamicMatterSet::N_BOXES, sizeof(DynBoxGPU));
        dx.createStructSRV(base + 18, dynFine64Buf.Get(), 12288, 8);
        dx.createStructSRV(base + 19, dynCoarse32Buf.Get(), 384, 4);
        dx.createStructSRV(base + 20, dynBrickObjMaskBuf.Get(), 12288, 4);
        dx.createStructSRV(base + 21, dynBoxRadBuf.Get(), 256, 4);
    };

    const UINT T12_SRV_MONO = 0;
    const UINT T12_SRV_CHUNKED = 24;
    const UINT T12_SRV_CHUNKED_FB = 48;
    const UINT T12_SRV_CHUNKED_UPD = 72;
    const UINT T12_SRV_T2_GT = 96;
    const UINT T12_SRV_T2_CARVED = 120;
    const UINT T12_SRV_T2_HYBRID = 144;
    const UINT T12_UAV = 168;
    const UINT T12_SRV_MONO_FB = 296;
    const UINT T12_SRV_T2_INSTBOX = 320;
    const UINT T12_SRV_FIXED_OPEN_T1 = 344;
    const UINT T12_SRV_DEF_FB = 368;
    const UINT T12_SRV_DEF_UPD = 392;
    const UINT T15_SRV_VOX = 416;
    const UINT T15_UAV_VOX = 440;
    const UINT T15_SRV_TRACE = 456;
    const UINT T15_UAV_TRACE = 480;

    fillT12Srv(T12_SRV_MONO,        monoTlasFT.tlas.Get(),   monoTriDataBuf.Get(),   sc.nT,                                            monoGeomBaseBuf.Get(),       1,                           t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_MONO_FB,     monoTlasFB.tlas.Get(),   monoTriDataBuf.Get(),   sc.nT,                                            monoGeomBaseBuf.Get(),       1,                           t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_FIXED_OPEN_T1, fixedOpeningsTlas.tlas.Get(), monoTriDataBuf.Get(), sc.nT,                                       monoGeomBaseBuf.Get(),       1,                           t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_CHUNKED,     chunkTlasFT.tlas.Get(),  chunkTriDataBuf.Get(),  sc.nT,                                            chunkGeomBaseBuf.Get(),      N_CHUNKS,                    t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_CHUNKED_FB,  chunkTlasFB.tlas.Get(),  chunkTriDataBuf.Get(),  sc.nT,                                            chunkGeomBaseBuf.Get(),      N_CHUNKS,                    t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_CHUNKED_UPD, chunkTlasUpd.tlas.Get(), chunkTriDataBuf.Get(),  sc.nT,                                            chunkGeomBaseBuf.Get(),      N_CHUNKS,                    t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_DEF_FB,      defChunkTlasFB.tlas.Get(),  defChunkTriDataBuf.Get(), sc.nT,                                       chunkGeomBaseBuf.Get(),      N_CHUNKS,                    t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_DEF_UPD,     defChunkTlasUpd.tlas.Get(), defChunkTriDataBuf.Get(), sc.nT,                                       chunkGeomBaseBuf.Get(),      N_CHUNKS,                    t1EditsBuf.Get(),    N_CHUNKS);
    fillT12Srv(T12_SRV_T2_GT,       t2GtTlas.tlas.Get(),     t2GtTriDataBuf.Get(),   static_cast<UINT>(t2GtTris.size()),               t2GtGeomBaseBuf.Get(),       2,                           t2BreachesBuf.Get(), DynamicMatterSet::N_BREACHES);
    fillT12Srv(T12_SRV_T2_INSTBOX,  t2InstBoxTlas.tlas.Get(), t2GtTriDataBuf.Get(),  static_cast<UINT>(t2GtTris.size()),               t2InstBoxGeomBaseBuf.Get(),  1u + DynamicMatterSet::N_BOXES, t2BreachesBuf.Get(), DynamicMatterSet::N_BREACHES);
    fillT12Srv(T12_SRV_T2_CARVED,   t2CarvedTlas.tlas.Get(), carvedTriDataBuf.Get(), static_cast<UINT>(carvedChunked.triData.size()),  t2CarvedGeomBaseBuf.Get(),   N_CARVED_CHUNKS + 1u,        t2BreachesBuf.Get(), DynamicMatterSet::N_BREACHES);
    fillT12Srv(T12_SRV_T2_HYBRID,   monoTlasFT.tlas.Get(),   monoTriDataBuf.Get(),   sc.nT,                                            monoGeomBaseBuf.Get(),       1,                           t2BreachesBuf.Get(), DynamicMatterSet::N_BREACHES);

    dx.createStructUAV(T12_UAV + 0, giIrradBuf.Get(), NK, 16);
    dx.createStructUAV(T12_UAV + 1, ptAccumBuf.Get(), PT_ACCUM_ELEMS, 16);
    dx.createStructUAV(T12_UAV + 2, bitSurfRadBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructUAV(T12_UAV + 3, probeGridBuf.Get(), P_PROBES * 6u, 8);
    dx.createStructUAV(T12_UAV + 4, bitFineLive64Buf.Get(), 12288, 8);
    dx.createStructUAV(T12_UAV + 5, bitCoarse32Buf.Get(), 384, 4);
    dx.createStructUAV(T12_UAV + 6, dynFine64Buf.Get(), 12288, 8);
    dx.createStructUAV(T12_UAV + 7, dynCoarse32Buf.Get(), 384, 4);
    dx.createStructUAV(T12_UAV + 8, dynBrickObjMaskBuf.Get(), 12288, 4);
    dx.createStructUAV(T12_UAV + 9, dynBoxRadBuf.Get(), 256, 4);

    // Test 1.5 VOX descriptor table (matches TEST15_VOX in shaders.hlsl)
    dx.createStructSRV(T15_SRV_VOX + 0, chunkBlasPosBuf.Get(), static_cast<UINT>(chunked.blasPos.size()), 4);
    dx.createStructSRV(T15_SRV_VOX + 1, chunkTriDataBuf.Get(), sc.nT, sizeof(TriData));
    writeAtlasSRV(T15_SRV_VOX + 2);
    dx.createStructSRV(T15_SRV_VOX + 3, touchOrderTriIdsBuf.Get(), sc.nT, 4);
    dx.createStructSRV(T15_SRV_VOX + 4, defChunkPosBuf.Get(), static_cast<UINT>(chunked.blasPos.size()), 4);
    dx.createStructSRV(T15_SRV_VOX + 5, defChunkTriDataBuf.Get(), sc.nT, sizeof(TriData));
    dx.createStructSRV(T15_SRV_VOX + 6, bitFineStatic64Buf.Get(), 12288, 8);
    dx.createStructSRV(T15_SRV_VOX + 7, bitBrickBaseBuf.Get(), 12288, 4);
    dx.createStructSRV(T15_SRV_VOX + 8, occCellRangeBuf.Get(), std::max(1u, bitGrid.occCells), 4);
    dx.createStructSRV(T15_SRV_VOX + 9, bitSurfCellBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructSRV(T15_SRV_VOX + 10, brickChunkMask64Buf.Get(), 12288, 8);

    dx.createStructUAV(T15_UAV_VOX + 0, defChunkPosBuf.Get(), static_cast<UINT>(chunked.blasPos.size()), 4);
    dx.createStructUAV(T15_UAV_VOX + 1, defChunkTriDataBuf.Get(), sc.nT, sizeof(TriData));
    dx.createStructUAV(T15_UAV_VOX + 2, bitFineLive64Buf.Get(), 12288, 8);
    dx.createStructUAV(T15_UAV_VOX + 3, bitCoarse32Buf.Get(), 384, 4);
    dx.createStructUAV(T15_UAV_VOX + 4, defFine32Buf.Get(), 24576, 4);
    dx.createStructUAV(T15_UAV_VOX + 5, defCoarse32Buf.Get(), 384, 4);
    dx.createStructUAV(T15_UAV_VOX + 6, defVoxGeomBuf.Get(), F_VOX_FACES, 8);
    dx.createStructUAV(T15_UAV_VOX + 7, defActiveBricksBuf.Get(), 12288, 4);
    dx.createStructUAV(T15_UAV_VOX + 8, defActiveCountBuf.Get(), 64, 4);
    dx.createStructUAV(T15_UAV_VOX + 9, defVoxFaceMaskBuf.Get(), F_VOXELS, 4);
    dx.createStructUAV(T15_UAV_VOX + 10, defLargeTilesBuf.Get(), MAX_LARGE_TILES, 8);

    // Test 1.5 TRACE descriptor table (matches TEST15_TRACE in shaders.hlsl)
    dx.createStructSRV(T15_SRV_TRACE + 0, defFine32Buf.Get(), 24576, 4);
    dx.createStructSRV(T15_SRV_TRACE + 1, defCoarse32Buf.Get(), 384, 4);
    dx.createStructSRV(T15_SRV_TRACE + 2, defVoxGeomBuf.Get(), F_VOX_FACES, 8);
    dx.createStructSRV(T15_SRV_TRACE + 3, evalSurfelBuf.Get(), NK, sizeof(EvalSurfel));
    dx.createStructSRV(T15_SRV_TRACE + 4, defVoxRadBuf.Get(), F_VOX_FACES, 4);
    dx.createStructSRV(T15_SRV_TRACE + 5, defActiveBricksBuf.Get(), 12288, 4);
    dx.createStructSRV(T15_SRV_TRACE + 6, bitFineLive64Buf.Get(), 12288, 8);
    dx.createStructSRV(T15_SRV_TRACE + 7, bitFineStatic64Buf.Get(), 12288, 8);
    dx.createStructSRV(T15_SRV_TRACE + 8, bitCoarse32Buf.Get(), 384, 4);
    dx.createStructSRV(T15_SRV_TRACE + 9, bitBrickBaseBuf.Get(), 12288, 4);
    dx.createStructSRV(T15_SRV_TRACE + 10, occCellRangeBuf.Get(), std::max(1u, bitGrid.occCells), 4);
    dx.createStructSRV(T15_SRV_TRACE + 11, bitSurfGeomBuf.Get(), std::max(1u, bitGrid.nSurfels), 8);
    dx.createStructSRV(T15_SRV_TRACE + 12, bitSurfCellBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructSRV(T15_SRV_TRACE + 13, bitSurfRadBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructSRV(T15_SRV_TRACE + 14, probeGridBuf.Get(), P_PROBES * 6u, 8);
    writeShadowSRV(T15_SRV_TRACE + 15);
    dx.createStructSRV(T15_SRV_TRACE + 16, brickChunkMask64Buf.Get(), 12288, 8);
    dx.createStructSRV(T15_SRV_TRACE + 17, defVoxFaceMaskBuf.Get(), F_VOXELS, 4);

    dx.createStructUAV(T15_UAV_TRACE + 0, giIrradBuf.Get(), NK, 16);
    dx.createStructUAV(T15_UAV_TRACE + 1, ptAccumBuf.Get(), PT_ACCUM_ELEMS, 16);
    dx.createStructUAV(T15_UAV_TRACE + 2, bitSurfRadBuf.Get(), std::max(1u, bitGrid.nSurfels), 4);
    dx.createStructUAV(T15_UAV_TRACE + 3, probeGridBuf.Get(), P_PROBES * 6u, 8);
    dx.createStructUAV(T15_UAV_TRACE + 4, defVoxRadBuf.Get(), F_VOX_FACES, 4);

    // 7. Create All Compute & Graphics PSOs
    auto psoDirectSun       = dx.createComputePSO(dxilDir + "csDirectSun.dxil");
    auto psoPtGt512         = dx.createComputePSO(dxilDir + "csPtGt512.dxil");
    auto psoProbeBake       = dx.createComputePSO(dxilDir + "csProbeBake.dxil");
    auto psoBitUpdMulti     = dx.createComputePSO(dxilDir + "csBitUpdateDynMulti.dxil");
    auto psoBitUpdDyn32     = dx.createComputePSO(dxilDir + "csBitUpdateDyn32.dxil");
    auto psoBitRelight      = dx.createComputePSO(dxilDir + "csBitRelight.dxil");
    auto psoDynObjRelight   = dx.createComputePSO(dxilDir + "csDynObjRelight.dxil");
    auto psoDxrGi8          = dx.createComputePSO(dxilDir + "csDxrGi8.dxil");
    auto psoDxrGi32         = dx.createComputePSO(dxilDir + "csDxrGi32.dxil");
    auto psoDxrGiSweep      = dx.createComputePSO(dxilDir + "csDxrGiSweep.dxil");
    auto psoDxrFixedOpen8   = dx.createComputePSO(dxilDir + "csDxrFixedOpenings8.dxil");
    auto psoDxrFixedOpen32  = dx.createComputePSO(dxilDir + "csDxrFixedOpenings32.dxil");
    auto psoDxrFixedOpenSw  = dx.createComputePSO(dxilDir + "csDxrFixedOpeningsSweep.dxil");
    auto psoDxrFull2B8      = dx.createComputePSO(dxilDir + "csDxrFull2Bounce8.dxil");
    auto psoDxrFull2B32     = dx.createComputePSO(dxilDir + "csDxrFull2Bounce32.dxil");
    auto psoBitGiU64_8      = dx.createComputePSO(dxilDir + "csBitGiU64_8.dxil");
    auto psoBitGiU64_32     = dx.createComputePSO(dxilDir + "csBitGiU64_32.dxil");
    auto psoBitGiU64Sweep   = dx.createComputePSO(dxilDir + "csBitGiU64Sweep.dxil");
    auto psoHybrid8         = dx.createComputePSO(dxilDir + "csHybridDxr1BitMb8.dxil");
    auto psoHybrid32        = dx.createComputePSO(dxilDir + "csHybridDxr1BitMb32.dxil");
    auto psoDeformChunkTris = dx.createComputePSO(dxilDir + "csDeformChunkTris.dxil");
    auto psoShatterChunkTris= dx.createComputePSO(dxilDir + "csShatterChunkTris.dxil");
    auto psoBitVoxClear     = dx.createComputePSO(dxilDir + "csBitVoxClear.dxil");
    auto psoBitVoxelizeDef  = dx.createComputePSO(dxilDir + "csBitVoxelizeDeformed.dxil");
    auto psoBitVoxPrepLarge = dx.createComputePSO(dxilDir + "csBitVoxPrepLarge.dxil");
    auto psoBitVoxelizeLrg  = dx.createComputePSO(dxilDir + "csBitVoxelizeLarge.dxil");
    auto psoBitVoxFinalize  = dx.createComputePSO(dxilDir + "csBitVoxFinalize.dxil");
    auto psoBitVoxPrepInd   = dx.createComputePSO(dxilDir + "csBitVoxPrepIndirect.dxil");
    auto psoDefVoxRelight   = dx.createComputePSO(dxilDir + "csDefVoxRelight.dxil");
    auto psoBitRelightDef   = dx.createComputePSO(dxilDir + "csBitRelightDef.dxil");
    auto psoBitGiU64Def_8   = dx.createComputePSO(dxilDir + "csBitGiU64Def_8.dxil");
    auto psoBitGiU64Def_32  = dx.createComputePSO(dxilDir + "csBitGiU64Def_32.dxil");
    auto psoBitGiU64DefSw   = dx.createComputePSO(dxilDir + "csBitGiU64DefSweep.dxil");

    auto psoMicroA64Clear   = dx.createComputePSO(dxilDir + "csMicroA64Clear.dxil");
    auto psoMicroA64Splat   = dx.createComputePSO(dxilDir + "csMicroA64Splat.dxil");
    auto psoMicroA64PrepInd = dx.createComputePSO(dxilDir + "csMicroA64PrepIndirect.dxil");
    auto psoMicroA64Large   = dx.createComputePSO(dxilDir + "csMicroA64SplatLarge.dxil");
    auto psoMicroA64Resolve = dx.createComputePSO(dxilDir + "csMicroA64Resolve.dxil");
    auto psoMicroHybClear   = dx.createComputePSO(dxilDir + "csMicroHybClear.dxil");
    auto psoMicroHybProjSpl = dx.createComputePSO(dxilDir + "csMicroHybProjectSplat.dxil");
    auto psoMicroTileClear  = dx.createComputePSO(dxilDir + "csMicroTileClear.dxil");
    auto psoMicroTileProj   = dx.createComputePSO(dxilDir + "csMicroTileProject.dxil");
    auto psoMicroPrepBinInd = dx.createComputePSO(dxilDir + "csMicroPrepBinIndirect.dxil");
    auto psoMicroScanBlock  = dx.createComputePSO(dxilDir + "csMicroTileScanBlock.dxil");
    auto psoMicroScanTop    = dx.createComputePSO(dxilDir + "csMicroTileScanTop.dxil");
    auto psoMicroScanAdd    = dx.createComputePSO(dxilDir + "csMicroTileScanAdd.dxil");
    auto psoMicroTileBin    = dx.createComputePSO(dxilDir + "csMicroTileBin.dxil");
    auto psoMicroTileRes    = dx.createComputePSO(dxilDir + "csMicroTileResolve.dxil");

    D3D12_INPUT_ELEMENT_DESC sponzaLayout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 40, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };
    D3D12_INPUT_ELEMENT_DESC microLayout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32_UINT,        0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };

    ComPtr<ID3D12PipelineState> psoShadow, psoVisSponza, psoSky, psoMicroTri, psoMicroTriUnshaded, psoMicroSky;
    auto makeGfxPso = [&](const std::string& vsFile, const std::string& psFile, const D3D12_INPUT_ELEMENT_DESC* il, UINT ilCnt,
                          D3D12_CULL_MODE cull, bool hasRtv, D3D12_COMPARISON_FUNC depthFunc, bool depthWrite) {
        auto vsB = readBinaryFile(dxilDir + vsFile);
        auto psB = readBinaryFile(dxilDir + psFile);
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.pRootSignature = dx.rootSig.Get();
        d.VS = { vsB.data(), vsB.size() };
        d.PS = { psB.data(), psB.size() };
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = hasRtv ? D3D12_COLOR_WRITE_ENABLE_ALL : 0;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = cull;
        d.RasterizerState.DepthClipEnable = TRUE;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        d.DepthStencilState.DepthFunc = depthFunc;
        if (ilCnt > 0) d.InputLayout = { il, ilCnt };
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = hasRtv ? 1 : 0;
        if (hasRtv) d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.SampleDesc.Count = 1;
        ComPtr<ID3D12PipelineState> pso;
        HR_CHECK(dx.device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)));
        return pso;
    };
    psoShadow    = makeGfxPso("vsShadow.dxil",    "psShadow.dxil",    sponzaLayout, 4, D3D12_CULL_MODE_NONE, false, D3D12_COMPARISON_FUNC_LESS,  true);
    psoVisSponza = makeGfxPso("vsVisSponza.dxil", "psVisSponza.dxil", sponzaLayout, 4, D3D12_CULL_MODE_NONE, true,  D3D12_COMPARISON_FUNC_LESS,  true);
    psoSky       = makeGfxPso("vsSky.dxil",       "psSky.dxil",       nullptr,      0, D3D12_CULL_MODE_NONE, true,  D3D12_COMPARISON_FUNC_EQUAL, false);
    psoMicroTri         = makeGfxPso("vsMicroTri.dxil",  "psMicroTri.dxil",         microLayout,  4, D3D12_CULL_MODE_BACK, true,  D3D12_COMPARISON_FUNC_LESS,  true);
    psoMicroTriUnshaded = makeGfxPso("vsMicroTri.dxil",  "psMicroTriUnshaded.dxil", microLayout,  4, D3D12_CULL_MODE_BACK, true,  D3D12_COMPARISON_FUNC_LESS,  true);
    psoMicroSky         = makeGfxPso("vsMicroSky.dxil",  "psMicroSky.dxil",         nullptr,      0, D3D12_CULL_MODE_NONE, true,  D3D12_COMPARISON_FUNC_EQUAL, false);

    D3D12_VERTEX_BUFFER_VIEW sponzaVbv{ vboBuf->GetGPUVirtualAddress(), static_cast<UINT>(sc.vbo.size() * sizeof(TriVertex)), sizeof(TriVertex) };
    D3D12_VERTEX_BUFFER_VIEW dynBoxVbv{ dynBoxVboBuf->GetGPUVirtualAddress(), static_cast<UINT>(dyn32.boxVbo.size() * sizeof(TriVertex)), sizeof(TriVertex) };

    CrossoverCB baseCB{};
    fillSponzaLightingCB(baseCB, gMin, gMax, NK, bitGrid.nSurfels);

    D3D12_RESOURCE_STATES shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    auto renderShadowMap = [&](const CrossoverCB& cb, UINT srvTbl, bool drawDynBoxes) {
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
        dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        CrossoverCB cbS = cb; cbS.passCfg[3] = 0u;
        dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(cbS));
        dx.cmd->IASetVertexBuffers(0, 1, &sponzaVbv);
        dx.cmd->DrawInstanced(sc.nT * 3u, 1, 0, 0);

        if (drawDynBoxes) {
            CrossoverCB cbD = cb; cbD.passCfg[3] = 1u; // don't breach-clip dynamic boxes
            dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(cbD));
            dx.cmd->IASetVertexBuffers(0, 1, &dynBoxVbv);
            dx.cmd->DrawInstanced(static_cast<UINT>(dyn32.boxVbo.size()), 1, 0, 0);
        }

        dx.transition(shadowMapTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        shadowState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        dx.execAndWait();
    };
    renderShadowMap(baseCB, T12_SRV_MONO, false);

    auto resetGiIrrad = [&]() {
        dx.resetCmd();
        dx.transition(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        dx.cmd->CopyBufferRegion(giIrradBuf.Get(), 0, zeroIrradStg.Get(), 0, NK * 16ull);
        dx.transition(giIrradBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.execAndWait();
    };

    // Stabilize GPU P0 boost clocks before timing
    {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitGiU64_32.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        for (uint32_t w = 0; w < 160u; w++) {
            CrossoverCB cb = baseCB; cb.passCfg[0] = w; cb.passCfg[1] = 1u;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(NK, 1, 1);
            dx.uavBarrier(giIrradBuf.Get());
        }
        dx.execAndWait();
    }

    // ============================================================ TEST 1: CHUNKED MULTI-BLAS DYNAMIC DXR CROSSOVER (1 -> 64) VS 96 KB BIT-SURFEL GI
    printf("\n==================== TEST 1: Chunked Multi-BLAS DXR Crossover (1 -> %u Chunks) vs 96 KB Bit-Surfel GI ====================\n", N_CHUNKS);

    // 1.1 Static 512-spp GT + verify Monolithic vs Chunked DXR static accuracy parity
    auto runPtGt512 = [&](UINT srvTbl, const CrossoverCB& cbIn, std::vector<float>& outGt) -> double {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoPtGt512.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (uint32_t p = 0; p < 16; p++) {
            CrossoverCB cb = cbIn; cb.passCfg[0] = p; cb.passCfg[1] = 16;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(NK, 1, 1);
            dx.uavBarrier(ptAccumBuf.Get());
        }
        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(2, ticks);
        outGt.resize(NK * 4u);
        dx.readbackBuffer(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outGt.data(), NK * 16ull);
        return dx.ticksToMs(ticks[0], ticks[1]);
    };

    std::vector<float> staticGtIrrad;
    double staticGtMs = runPtGt512(T12_SRV_MONO, baseCB, staticGtIrrad);

    // Run direct sun classification for static scene
    auto classifyShadowed = [&](UINT srvTbl, const CrossoverCB& cbIn, std::vector<uint8_t>& outMask) -> uint32_t {
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoDirectSun.Get());
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbIn));
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->Dispatch((NK + 63u) / 64u, 1, 1);
        dx.execAndWait();
        std::vector<float> sunCpu(NK * 4u);
        dx.readbackBuffer(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, sunCpu.data(), NK * 16ull);
        outMask.assign(NK, 0);
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < NK; i++) {
            const auto& s = evalSet.surfels[i];
            if (sunCpu[i * 4u + 3u] >= 0.0f && sunCpu[i * 4u + 3u] < 0.5f &&
                std::fabs(s.p_r[0]) < 11.8f && std::fabs(s.p_r[2]) < 5.5f && s.p_r[1] < 6.0f) {
                outMask[i] = 1; cnt++;
            }
        }
        return cnt;
    };
    std::vector<uint8_t> staticShadowMask;
    uint32_t nStaticShad = classifyShadowed(T12_SRV_MONO, baseCB, staticShadowMask);
    printf("Static 512-spp PT GT: %.2f ms (%u shadowed interior surfels)\n", staticGtMs, nStaticShad);

    struct GiQual { double rmseAll = 0, relAllPct = 0, rmseShad = 0, relShadPct = 0, meanLum = 0; };
    auto evalGiQual = [&](ID3D12PipelineState* bouncePso, uint32_t rays, bool needBitRelight, bool needDynObjRelight,
                          UINT srvTbl, const CrossoverCB& cbIn, const std::vector<float>& gt, const std::vector<uint8_t>& shadMask) -> GiQual {
        resetGiIrrad();
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));

        auto doRelight = [&](bool bounceOn) {
            CrossoverCB cbR = cbIn; cbR.passCfg[1] = bounceOn ? 1u : 0u; cbR.passCfg[2] = 1u;
            if (needBitRelight) {
                dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.cmd->SetPipelineState(psoBitRelight.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbR));
                dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
                dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            if (needDynObjRelight) {
                dx.transition(dynBoxRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.cmd->SetPipelineState(psoDynObjRelight.Get());
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbR));
                dx.cmd->Dispatch((DynamicMatterSet::N_BOXES * 24u + 63u) / 64u, 1, 1);
                dx.transition(dynBoxRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            }
        };
        doRelight(false);

        uint32_t groups = (rays == 8u) ? ((NK + 3u) / 4u) : NK;
        for (uint32_t f = 0; f < 48u; f++) {
            CrossoverCB cb = cbIn;
            cb.passCfg[0] = f; cb.passCfg[1] = (f == 0u) ? 0u : 1u;
            cb.fineInv_alpha[3] = (f < 4u) ? 1.0f : 0.14f;

            dx.cmd->SetPipelineState(bouncePso);
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(groups, 1, 1);
            dx.uavBarrier(giIrradBuf.Get());

            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetPipelineState(psoProbeBake.Get());
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch((P_PROBES + 63u) / 64u, 1, 1);
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

            doRelight(true);
        }
        dx.execAndWait();

        std::vector<float> outIrr(NK * 4u);
        dx.readbackBuffer(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outIrr.data(), NK * 16ull);
        double sqAll = 0, gtSqAll = 0, sqSh = 0, gtSqSh = 0, lumSum = 0;
        uint32_t cAll = 0, cSh = 0;
        for (uint32_t i = 0; i < NK; i++) {
            if (gt[i * 4 + 3] < 0.0f || outIrr[i * 4 + 3] < 0.0f) continue;
            for (int c = 0; c < 3; c++) {
                double d = outIrr[i * 4 + c] - gt[i * 4 + c];
                double g = gt[i * 4 + c];
                sqAll += d * d; gtSqAll += g * g;
                if (shadMask[i]) { sqSh += d * d; gtSqSh += g * g; }
            }
            lumSum += 0.299 * outIrr[i * 4] + 0.587 * outIrr[i * 4 + 1] + 0.114 * outIrr[i * 4 + 2];
            cAll++;
            if (shadMask[i]) cSh++;
        }
        GiQual q{};
        q.rmseAll = std::sqrt(sqAll / std::max(1u, cAll * 3u));
        q.relAllPct = 100.0 * std::sqrt(sqAll / std::max(1e-9, gtSqAll));
        q.rmseShad = std::sqrt(sqSh / std::max(1u, cSh * 3u));
        q.relShadPct = 100.0 * std::sqrt(sqSh / std::max(1e-9, gtSqSh));
        q.meanLum = lumSum / std::max(1u, cAll);
        return q;
    };

    // Perform one real refit pass on chunkBlasUpd before measuring post-refit ALLOW_UPDATE trace speed
    {
        dx.resetCmd();
        D3D12_GPU_VIRTUAL_ADDRESS sBase = chunkScratchUpd->GetGPUVirtualAddress();
        for (uint32_t c = 0; c < N_CHUNKS; c++) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = chunkBlasUpd[c].blas->GetGPUVirtualAddress();
            bd.SourceAccelerationStructureData = chunkBlasUpd[c].blas->GetGPUVirtualAddress();
            bd.ScratchAccelerationStructureData = sBase + chunkBlasUpd[c].scratchPoolOffset;
            bd.Inputs = chunkBlasUpd[c].inputs(chunkBlasUpd[c].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        }
        dx.uavBarrier(nullptr);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
        td.DestAccelerationStructureData = chunkTlasUpd.tlas->GetGPUVirtualAddress();
        td.Inputs = chunkTlasUpd.inputs;
        td.ScratchAccelerationStructureData = chunkTlasUpd.scratch->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
        dx.uavBarrier(chunkTlasUpd.tlas.Get());
        dx.execAndWait();
    }

    auto qMono32      = evalGiQual(psoDxrGi32.Get(), 32, false, false, T12_SRV_MONO,        baseCB, staticGtIrrad, staticShadowMask);
    auto qChunk32     = evalGiQual(psoDxrGi32.Get(), 32, false, false, T12_SRV_CHUNKED,     baseCB, staticGtIrrad, staticShadowMask);
    auto qChunkFb32   = evalGiQual(psoDxrGi32.Get(), 32, false, false, T12_SRV_CHUNKED_FB,  baseCB, staticGtIrrad, staticShadowMask);
    auto qChunkUpd32  = evalGiQual(psoDxrGi32.Get(), 32, false, false, T12_SRV_CHUNKED_UPD, baseCB, staticGtIrrad, staticShadowMask);
    auto qFixedOpen0  = evalGiQual(psoDxrFixedOpen32.Get(), 32, false, false, T12_SRV_FIXED_OPEN_T1, baseCB, staticGtIrrad, staticShadowMask);
    auto qBit32       = evalGiQual(psoBitGiU64_32.Get(), 32, true, false, T12_SRV_MONO,     baseCB, staticGtIrrad, staticShadowMask);
    printf("  Static Accuracy Parity (32 rps): Mono=%.5f | ChunkFT=%.5f | ChunkFB=%.5f | ChunkUpd=%.5f | FixedOpen0=%.5f | BitSurfel=%.5f\n",
           qMono32.rmseAll, qChunk32.rmseAll, qChunkFb32.rmseAll, qChunkUpd32.rmseAll, qFixedOpen0.rmseAll, qBit32.rmseAll);

    // Verify dynamic opening accuracy parity vs exact k-opening 512-spp PT GT (proves per-hit openings carve geometry, not a no-op!)
    struct T1OpenAccRow {
        uint32_t k = 0;
        uint32_t breachedSurfels = 0;
        double gtShiftRmseVsStatic = 0.0;
        double gtMeanLum = 0.0;
        GiQual fixedOpen8;
        GiQual fixedOpen32;
        GiQual bitSurfel8;
        GiQual bitSurfel32;
    };
    std::vector<T1OpenAccRow> t1OpenAccRows;
    for (uint32_t kAcc : { 1u, 8u, N_CHUNKS }) {
        CrossoverCB cbGtK = baseCB;
        cbGtK.misc0[0] = static_cast<float>(kAcc);
        cbGtK.misc0[2] = 1.0f; // enable breach carving in csPtGt512
        std::vector<float> gtK;
        runPtGt512(T12_SRV_FIXED_OPEN_T1, cbGtK, gtK);
        std::vector<uint8_t> shadMaskK;
        classifyShadowed(T12_SRV_FIXED_OPEN_T1, cbGtK, shadMaskK);

        uint32_t nBreached = 0, nSurv = 0;
        double shiftSq = 0.0, gtLumSum = 0.0;
        for (uint32_t i = 0; i < NK; i++) {
            if (gtK[i * 4u + 3u] < 0.0f) { nBreached++; continue; }
            for (int c = 0; c < 3; c++) {
                double d = gtK[i * 4u + c] - staticGtIrrad[i * 4u + c];
                shiftSq += d * d;
            }
            gtLumSum += 0.299 * gtK[i * 4u] + 0.587 * gtK[i * 4u + 1u] + 0.114 * gtK[i * 4u + 2u];
            nSurv++;
        }

        // Update 96 KB bitfield for kAcc openings before evaluating bit_surfel_u32
        CrossoverCB cbKAcc = baseCB;
        cbKAcc.misc0[0] = static_cast<float>(kAcc);
        {
            dx.resetCmd();
            dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbKAcc));
            dx.cmd->Dispatch(384u, 1, 1);
            dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.execAndWait();
        }

        T1OpenAccRow row{};
        row.k = kAcc;
        row.breachedSurfels = nBreached;
        row.gtShiftRmseVsStatic = std::sqrt(shiftSq / std::max(1u, nSurv * 3u));
        row.gtMeanLum = gtLumSum / std::max(1u, nSurv);
        row.fixedOpen8  = evalGiQual(psoDxrFixedOpen8.Get(),  8,  false, false, T12_SRV_FIXED_OPEN_T1, cbKAcc, gtK, shadMaskK);
        row.fixedOpen32 = evalGiQual(psoDxrFixedOpen32.Get(), 32, false, false, T12_SRV_FIXED_OPEN_T1, cbKAcc, gtK, shadMaskK);
        row.bitSurfel8  = evalGiQual(psoBitGiU64_8.Get(),     8,  true,  false, T12_SRV_MONO,          cbKAcc, gtK, shadMaskK);
        row.bitSurfel32 = evalGiQual(psoBitGiU64_32.Get(),    32, true,  false, T12_SRV_MONO,          cbKAcc, gtK, shadMaskK);
        t1OpenAccRows.push_back(row);
        printf("  [T1 OpenAcc k=%2u] breached=%4u | GT shift vs static=%.5f (gtLum=%.4f) | FixedOpen RMSE(8r/32r)=%.5f/%.5f | BitSurfel RMSE(8r/32r)=%.5f/%.5f\n",
               kAcc, nBreached, row.gtShiftRmseVsStatic, row.gtMeanLum,
               row.fixedOpen8.rmseAll, row.fixedOpen32.rmseAll,
               row.bitSurfel8.rmseAll, row.bitSurfel32.rmseAll);
    }

    // Restore static k=0 bitfield & probe grid before static trace timing
    {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
        evalGiQual(psoDxrGi32.Get(), 32, false, false, T12_SRV_MONO, baseCB, staticGtIrrad, staticShadowMask);
    }

    // 1.2 Measure Static Trace Speed: Monolithic 1-BLAS vs Chunked N_CHUNKS-BLAS + csProbeBake
    auto timeComputePass = [&](ID3D12PipelineState* pso, UINT srvTbl, const CrossoverCB& cbIn, uint32_t gx, uint32_t nIter,
                               ID3D12Resource* barrierRes, D3D12_RESOURCE_STATES preState, D3D12_RESOURCE_STATES workState, std::vector<double>& outMs) {
        dx.resetCmd();
        if (preState != workState && barrierRes) dx.transition(barrierRes, preState, workState);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(pso);
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        for (uint32_t w = 0; w < 4u; w++) {
            CrossoverCB cb = cbIn; cb.passCfg[0] = w;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(gx, 1, 1);
            dx.uavBarrier(barrierRes);
        }
        for (uint32_t k = 0; k < nIter; k++) {
            CrossoverCB cb = cbIn; cb.passCfg[0] = 10u + k;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
            dx.cmd->Dispatch(gx, 1, 1);
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
            dx.uavBarrier(barrierRes);
        }
        if (preState != workState && barrierRes) dx.transition(barrierRes, workState, preState);
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nIter * 2u, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(nIter * 2u, ticks);
        for (uint32_t k = 0; k < nIter; k++) outMs.push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
    };

    std::vector<double> mono8R[3], mono32R[3], chunk8R[3], chunk32R[3], chunkFb8R[3], chunkFb32R[3], chunkUpd8R[3], chunkUpd32R[3], probeBakeR[3];
    for (int r = 0; r < 3; r++) {
        timeComputePass(psoDxrGi8.Get(),  T12_SRV_MONO,        baseCB, (NK + 3u) / 4u, 40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, mono8R[r]);
        timeComputePass(psoDxrGi8.Get(),  T12_SRV_CHUNKED,     baseCB, (NK + 3u) / 4u, 40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunk8R[r]);
        timeComputePass(psoDxrGi8.Get(),  T12_SRV_CHUNKED_FB,  baseCB, (NK + 3u) / 4u, 40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunkFb8R[r]);
        timeComputePass(psoDxrGi8.Get(),  T12_SRV_CHUNKED_UPD, baseCB, (NK + 3u) / 4u, 40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunkUpd8R[r]);
        timeComputePass(psoDxrGi32.Get(), T12_SRV_MONO,        baseCB, NK,             40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, mono32R[r]);
        timeComputePass(psoDxrGi32.Get(), T12_SRV_CHUNKED,     baseCB, NK,             40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunk32R[r]);
        timeComputePass(psoDxrGi32.Get(), T12_SRV_CHUNKED_FB,  baseCB, NK,             40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunkFb32R[r]);
        timeComputePass(psoDxrGi32.Get(), T12_SRV_CHUNKED_UPD, baseCB, NK,             40, giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, chunkUpd32R[r]);
        timeComputePass(psoProbeBake.Get(), T12_SRV_MONO,      baseCB, (P_PROBES + 63u) / 64u, 40, probeGridBuf.Get(),
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, probeBakeR[r]);
    }
    auto mono8S = summarizeRounds(mono8R), mono32S = summarizeRounds(mono32R);
    auto chunk8S = summarizeRounds(chunk8R), chunk32S = summarizeRounds(chunk32R);
    auto chunkFb8S = summarizeRounds(chunkFb8R), chunkFb32S = summarizeRounds(chunkFb32R);
    auto chunkUpd8S = summarizeRounds(chunkUpd8R), chunkUpd32S = summarizeRounds(chunkUpd32R);
    auto probeBakeS = summarizeRounds(probeBakeR);

    printf("  Static Trace (8 rps):  MonoFT=%.4f | ChunkFT=%.4f (%.2fx) | ChunkFB=%.4f (%.2fx) | ChunkUpd=%.4f (%.2fx) ms\n",
           mono8S.median, chunk8S.median, chunk8S.median / mono8S.median,
           chunkFb8S.median, chunkFb8S.median / mono8S.median,
           chunkUpd8S.median, chunkUpd8S.median / mono8S.median);
    printf("  Static Trace (32 rps): MonoFT=%.4f | ChunkFT=%.4f (%.2fx) | ChunkFB=%.4f (%.2fx) | ChunkUpd=%.4f (%.2fx) ms | probeBake=%.4f ms\n",
           mono32S.median, chunk32S.median, chunk32S.median / mono32S.median,
           chunkFb32S.median, chunkFb32S.median / mono32S.median,
           chunkUpd32S.median, chunkUpd32S.median / mono32S.median, probeBakeS.median);

    // Measure TLAS-only rebuild cost for fixed-building + openings:
    //   (a) 1-instance FAST_BUILD TLAS (fixedOpeningsTlas, minimal single-building TLAS)
    //   (b) 25-instance FAST_BUILD TLAS (t2InstBoxTlas, 1 frozen building + 24 moving instances, matching Test 2's ~0.040 ms TLAS update)
    auto timeTlasOnlyRebuild = [&](TlasObj& tlasObj, std::vector<double>& outMs) {
        dx.resetCmd();
        for (uint32_t w = 0; w < 2u; w++) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = tlasObj.tlas->GetGPUVirtualAddress();
            td.Inputs = tlasObj.inputs;
            td.ScratchAccelerationStructureData = tlasObj.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(tlasObj.tlas.Get());
        }
        for (uint32_t it = 0; it < 40u; it++) {
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = tlasObj.tlas->GetGPUVirtualAddress();
            td.Inputs = tlasObj.inputs;
            td.ScratchAccelerationStructureData = tlasObj.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(tlasObj.tlas.Get());
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
        }
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
        for (uint32_t it = 0; it < 40u; it++) outMs.push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
    };
    std::vector<double> tlas1R[3], tlas25R[3];
    for (int r = 0; r < 3; r++) {
        timeTlasOnlyRebuild(fixedOpeningsTlas, tlas1R[r]);
        timeTlasOnlyRebuild(t2InstBoxTlas,     tlas25R[r]);
    }
    auto fixedOpenTlas1InstS  = summarizeRounds(tlas1R);
    auto fixedOpenTlas25InstS = summarizeRounds(tlas25R);
    printf("  Fixed-Bldg TLAS-Only Rebuild (FAST_BUILD): 1-inst=%.4f ms (spread=%.4f) | 25-inst=%.4f ms (spread=%.4f)\n",
           fixedOpenTlas1InstS.median, fixedOpenTlas1InstS.roundSpread,
           fixedOpenTlas25InstS.median, fixedOpenTlas25InstS.roundSpread);

    // 1.3 Sweep k in {0, 1, 2, 4, 8, 16, 32, N_CHUNKS}
    std::vector<uint32_t> kValues;
    for (uint32_t cand : { 0u, 1u, 2u, 4u, 8u, 16u, 32u, N_CHUNKS }) {
        if (cand <= N_CHUNKS && (kValues.empty() || kValues.back() != cand)) kValues.push_back(cand);
    }

    struct T1Point {
        uint32_t k = 0;
        uint32_t touchedTris = 0;
        StatsSummary dxrRebuildPlusTlas;
        StatsSummary dxrRefitPlusTlas;
        StatsSummary dxrFixedOpenTrace8;
        StatsSummary dxrFixedOpenTrace32;
        StatsSummary bitUpdDyn;
        StatsSummary bitRelight;
        StatsSummary bitTrace8;
        StatsSummary bitTrace32;
        double dxrRebuildTotal8 = 0, dxrRebuildTotal32 = 0;
        double dxrRefitTotal8 = 0,   dxrRefitTotal32 = 0;
        double dxrFixedOpenNoTlasTotal8 = 0,   dxrFixedOpenNoTlasTotal32 = 0;
        double dxrFixedOpenWithTlasTotal8 = 0, dxrFixedOpenWithTlasTotal32 = 0;
        double bitTotal8 = 0,        bitTotal32 = 0;
    };
    std::vector<T1Point> t1Curve(kValues.size());

    auto timeChunkedDxrUpdate = [&](uint32_t k, bool isRefit, std::vector<double>& outMs) {
        if (k == 0) { for (int i = 0; i < 40; i++) outMs.push_back(0.0); return; }
        auto& blasVec = isRefit ? chunkBlasUpd : chunkBlasFB;
        ID3D12Resource* scratchPool = isRefit ? chunkScratchUpd.Get() : chunkScratchFB.Get();
        TlasObj& tlasObj = isRefit ? chunkTlasUpd : chunkTlasFB;
        D3D12_GPU_VIRTUAL_ADDRESS sBase = scratchPool->GetGPUVirtualAddress();

        dx.resetCmd();
        // 2 warmup iterations
        for (uint32_t w = 0; w < 2u; w++) {
            for (uint32_t j = 0; j < k; j++) {
                uint32_t cid = chunked.touchOrder[j];
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                bd.DestAccelerationStructureData = blasVec[cid].blas->GetGPUVirtualAddress();
                bd.ScratchAccelerationStructureData = sBase + blasVec[cid].scratchPoolOffset;
                if (isRefit) {
                    bd.SourceAccelerationStructureData = blasVec[cid].blas->GetGPUVirtualAddress();
                    bd.Inputs = blasVec[cid].inputs(blasVec[cid].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
                } else {
                    bd.Inputs = blasVec[cid].inputs();
                }
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
            }
            dx.uavBarrier(nullptr);
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = tlasObj.tlas->GetGPUVirtualAddress();
            td.Inputs = tlasObj.inputs;
            td.ScratchAccelerationStructureData = tlasObj.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(tlasObj.tlas.Get());
        }
        // 40 timed iterations
        for (uint32_t it = 0; it < 40u; it++) {
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
            for (uint32_t j = 0; j < k; j++) {
                uint32_t cid = chunked.touchOrder[j];
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                bd.DestAccelerationStructureData = blasVec[cid].blas->GetGPUVirtualAddress();
                bd.ScratchAccelerationStructureData = sBase + blasVec[cid].scratchPoolOffset;
                if (isRefit) {
                    bd.SourceAccelerationStructureData = blasVec[cid].blas->GetGPUVirtualAddress();
                    bd.Inputs = blasVec[cid].inputs(blasVec[cid].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
                } else {
                    bd.Inputs = blasVec[cid].inputs();
                }
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
            }
            dx.uavBarrier(nullptr);
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = tlasObj.tlas->GetGPUVirtualAddress();
            td.Inputs = tlasObj.inputs;
            td.ScratchAccelerationStructureData = tlasObj.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(tlasObj.tlas.Get());
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
        }
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
        for (uint32_t it = 0; it < 40u; it++) outMs.push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
    };

    for (size_t idx = 0; idx < kValues.size(); idx++) {
        uint32_t k = kValues[idx];
        t1Curve[idx].k = k;
        uint32_t tTris = 0;
        for (uint32_t j = 0; j < k; j++) {
            const auto& ch = chunked.chunks[chunked.touchOrder[j]];
            tTris += ch.nOpaque + ch.nAlphaMask;
        }
        t1Curve[idx].touchedTris = tTris;

        CrossoverCB cbK = baseCB;
        cbK.misc0[0] = static_cast<float>(k);

        std::vector<double> rebR[3], refR[3], foT8R[3], foT32R[3], bUpdR[3], bRelR[3], bT8R[3], bT32R[3];
        for (int round = 0; round < 3; round++) {
            timeChunkedDxrUpdate(k, false, rebR[round]);
            timeChunkedDxrUpdate(k, true,  refR[round]);
            timeComputePass(psoDxrFixedOpen8.Get(),  T12_SRV_FIXED_OPEN_T1, cbK, (NK + 3u) / 4u, 40, giIrradBuf.Get(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, foT8R[round]);
            timeComputePass(psoDxrFixedOpen32.Get(), T12_SRV_FIXED_OPEN_T1, cbK, NK,             40, giIrradBuf.Get(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, foT32R[round]);

            // Time csBitUpdateDynMulti(k) (also leaves live64 & coarse32 updated for k!)
            {
                dx.resetCmd();
                dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbK));
                for (uint32_t it = 0; it < 40u; it++) {
                    dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                    dx.cmd->Dispatch(384u, 1, 1);
                    dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                    dx.uavBarrier(bitFineLive64Buf.Get());
                }
                dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                dx.execAndWait();
                std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                for (uint32_t it = 0; it < 40u; it++) bUpdR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
            }
            timeComputePass(psoBitRelight.Get(), T12_SRV_MONO, cbK, (bitGrid.nSurfels + 63u) / 64u, 40, bitSurfRadBuf.Get(),
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bRelR[round]);
            timeComputePass(psoBitGiU64_8.Get(),  T12_SRV_MONO, cbK, (NK + 3u) / 4u, 40, giIrradBuf.Get(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bT8R[round]);
            timeComputePass(psoBitGiU64_32.Get(), T12_SRV_MONO, cbK, NK,             40, giIrradBuf.Get(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bT32R[round]);
        }

        auto& pt = t1Curve[idx];
        pt.dxrRebuildPlusTlas  = summarizeRounds(rebR);
        pt.dxrRefitPlusTlas    = summarizeRounds(refR);
        pt.dxrFixedOpenTrace8  = summarizeRounds(foT8R);
        pt.dxrFixedOpenTrace32 = summarizeRounds(foT32R);
        pt.bitUpdDyn           = summarizeRounds(bUpdR);
        pt.bitRelight          = summarizeRounds(bRelR);
        pt.bitTrace8           = summarizeRounds(bT8R);
        pt.bitTrace32          = summarizeRounds(bT32R);

        double traceReb8  = (k > 0) ? chunkFb8S.median  : chunk8S.median;
        double traceReb32 = (k > 0) ? chunkFb32S.median : chunk32S.median;
        double traceRef8  = (k > 0) ? chunkUpd8S.median  : chunk8S.median;
        double traceRef32 = (k > 0) ? chunkUpd32S.median : chunk32S.median;
        pt.dxrRebuildTotal8  = pt.dxrRebuildPlusTlas.median + traceReb8  + probeBakeS.median;
        pt.dxrRebuildTotal32 = pt.dxrRebuildPlusTlas.median + traceReb32 + probeBakeS.median;
        pt.dxrRefitTotal8    = pt.dxrRefitPlusTlas.median   + traceRef8  + probeBakeS.median;
        pt.dxrRefitTotal32   = pt.dxrRefitPlusTlas.median   + traceRef32 + probeBakeS.median;
        pt.dxrFixedOpenNoTlasTotal8    = pt.dxrFixedOpenTrace8.median  + probeBakeS.median;
        pt.dxrFixedOpenNoTlasTotal32   = pt.dxrFixedOpenTrace32.median + probeBakeS.median;
        pt.dxrFixedOpenWithTlasTotal8  = (k > 0 ? fixedOpenTlas25InstS.median : 0.0) + pt.dxrFixedOpenTrace8.median  + probeBakeS.median;
        pt.dxrFixedOpenWithTlasTotal32 = (k > 0 ? fixedOpenTlas25InstS.median : 0.0) + pt.dxrFixedOpenTrace32.median + probeBakeS.median;
        pt.bitTotal8         = (k > 0 ? pt.bitUpdDyn.median : 0.0) + pt.bitRelight.median + pt.bitTrace8.median  + probeBakeS.median;
        pt.bitTotal32        = (k > 0 ? pt.bitUpdDyn.median : 0.0) + pt.bitRelight.median + pt.bitTrace32.median + probeBakeS.median;

        printf("  k=%2u (%6u tris) | FixedOpen tr(8/32)=%.4f/%.4f noTLAS=%.4f/%.4f +TLAS=%.4f/%.4f | DXR_Reb=%.4f/%.4f | DXR_Ref=%.4f/%.4f | Bit=%.4f/%.4f\n",
               k, tTris,
               pt.dxrFixedOpenTrace8.median, pt.dxrFixedOpenTrace32.median,
               pt.dxrFixedOpenNoTlasTotal8,  pt.dxrFixedOpenNoTlasTotal32,
               pt.dxrFixedOpenWithTlasTotal8, pt.dxrFixedOpenWithTlasTotal32,
               pt.dxrRebuildTotal8, pt.dxrRebuildTotal32,
               pt.dxrRefitTotal8,   pt.dxrRefitTotal32,
               pt.bitTotal8,        pt.bitTotal32);
    }

    // Compute exact crossover k* values (Bit-Surfel Total <= DXR Total, for k >= 1)
    std::vector<double> ksD, dxrReb8V, dxrReb32V, dxrRef8V, dxrRef32V, foNoT8V, foNoT32V, foWT8V, foWT32V, bit8V, bit32V;
    for (const auto& pt : t1Curve) {
        ksD.push_back(static_cast<double>(pt.k));
        dxrReb8V.push_back(pt.dxrRebuildTotal8);          dxrReb32V.push_back(pt.dxrRebuildTotal32);
        dxrRef8V.push_back(pt.dxrRefitTotal8);            dxrRef32V.push_back(pt.dxrRefitTotal32);
        foNoT8V.push_back(pt.dxrFixedOpenNoTlasTotal8);   foNoT32V.push_back(pt.dxrFixedOpenNoTlasTotal32);
        foWT8V.push_back(pt.dxrFixedOpenWithTlasTotal8);  foWT32V.push_back(pt.dxrFixedOpenWithTlasTotal32);
        bit8V.push_back(pt.bitTotal8);                    bit32V.push_back(pt.bitTotal32);
    }
    double kStarReb8         = findCrossoverX(ksD, bit8V,  dxrReb8V,  1);
    double kStarReb32        = findCrossoverX(ksD, bit32V, dxrReb32V, 1);
    double kStarRef8         = findCrossoverX(ksD, bit8V,  dxrRef8V,  1);
    double kStarRef32        = findCrossoverX(ksD, bit32V, dxrRef32V, 1);
    double kStarFixedNoT8    = findCrossoverX(ksD, bit8V,  foNoT8V,   1);
    double kStarFixedNoT32   = findCrossoverX(ksD, bit32V, foNoT32V,  1);
    double kStarFixedWithT8  = findCrossoverX(ksD, bit8V,  foWT8V,    1);
    double kStarFixedWithT32 = findCrossoverX(ksD, bit32V, foWT32V,   1);
    printf("  >> Crossovers k* (Bit-Surfel <= DXR): Reb@8r=%.2f | Reb@32r=%.2f | Ref@8r=%.2f | Ref@32r=%.2f | FixedOpen_noTLAS@8r=%.2f | FixedOpen_noTLAS@32r=%.2f | FixedOpen_withTLAS@8r=%.2f | FixedOpen_withTLAS@32r=%.2f\n",
           kStarReb8, kStarReb32, kStarRef8, kStarRef32,
           kStarFixedNoT8, kStarFixedNoT32, kStarFixedWithT8, kStarFixedWithT32);

    // 1.4 2D Ray-Budget Sweep (58k -> 1.87M rays/dispatch: raysPerSurfel in {8, 16, 32, 64, 128, 256})
    //     Uses 2D dispatch (min(groups, 65535), ceil(groups / 65535), 1) so DX12's 65,535-group limit is never exceeded!
    printf("\n  --- Test 1.4: 2D Ray-Budget Sweep (58k -> 1.87M rays/dispatch, k=1 dynamic vs monolithic rebuild) ---\n");

    // Time Monolithic FAST_BUILD BLAS + 1-instance TLAS rebuild (3 interleaved rounds x 40 iters)
    std::vector<double> monoFbRebR[3];
    for (int round = 0; round < 3; round++) {
        dx.resetCmd();
        for (uint32_t w = 0; w < 2u; w++) {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = monoBlasFB.blas->GetGPUVirtualAddress();
            bd.Inputs = monoBlasFB.inputs();
            bd.ScratchAccelerationStructureData = monoScratchFB->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
            dx.uavBarrier(monoBlasFB.blas.Get());
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = monoTlasFB.tlas->GetGPUVirtualAddress();
            td.Inputs = monoTlasFB.inputs;
            td.ScratchAccelerationStructureData = monoTlasFB.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(monoTlasFB.tlas.Get());
        }
        for (uint32_t it = 0; it < 40u; it++) {
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = monoBlasFB.blas->GetGPUVirtualAddress();
            bd.Inputs = monoBlasFB.inputs();
            bd.ScratchAccelerationStructureData = monoScratchFB->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
            dx.uavBarrier(monoBlasFB.blas.Get());
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
            td.DestAccelerationStructureData = monoTlasFB.tlas->GetGPUVirtualAddress();
            td.Inputs = monoTlasFB.inputs;
            td.ScratchAccelerationStructureData = monoTlasFB.scratch->GetGPUVirtualAddress();
            dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
            dx.uavBarrier(monoTlasFB.tlas.Get());
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
        }
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
        for (uint32_t it = 0; it < 40u; it++) monoFbRebR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
    }
    auto monoFbRebS = summarizeRounds(monoFbRebR);
    printf("  Monolithic FAST_BUILD BLAS + TLAS rebuild: %.4f ms (spread=%.4f ms)\n", monoFbRebS.median, monoFbRebS.roundSpread);

    // Restore k=1 dynamic bitfield state for honest bit_surfel_u32 tracing in the ray-budget sweep
    CrossoverCB cbSweepK1 = baseCB;
    cbSweepK1.misc0[0] = 1.0f;
    {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbSweepK1));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitSurfRadBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetPipelineState(psoBitRelight.Get());
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbSweepK1));
        dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
        dx.transition(bitSurfRadBuf.Get(),    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    }

    auto timeComputePass2D = [&](ID3D12PipelineState* pso, UINT srvTbl, const CrossoverCB& cbIn, uint32_t totalGroups, uint32_t nIter, std::vector<double>& outMs) {
        uint32_t gx = std::min<uint32_t>(totalGroups, 65535u);
        uint32_t gy = (totalGroups + 65534u) / 65535u;
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(pso);
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        for (uint32_t w = 0; w < 2u; w++) {
            CrossoverCB cb = cbIn; cb.passCfg[0] = w;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(gx, gy, 1);
            dx.uavBarrier(ptAccumBuf.Get());
            dx.uavBarrier(giIrradBuf.Get());
        }
        for (uint32_t k = 0; k < nIter; k++) {
            CrossoverCB cb = cbIn; cb.passCfg[0] = 10u + k;
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u);
            dx.cmd->Dispatch(gx, gy, 1);
            dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, k * 2u + 1u);
            dx.uavBarrier(ptAccumBuf.Get());
            dx.uavBarrier(giIrradBuf.Get());
        }
        dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nIter * 2u, dx.tsReadback.Get(), 0);
        dx.execAndWait();
        std::vector<uint64_t> ticks; dx.readTimestamps(nIter * 2u, ticks);
        for (uint32_t k = 0; k < nIter; k++) outMs.push_back(dx.ticksToMs(ticks[k * 2u], ticks[k * 2u + 1u]));
    };

    struct RayBudgetPoint {
        uint32_t raysPerSurfel = 0;
        uint32_t totalRays = 0;
        uint32_t totalGroups = 0;
        uint32_t dispatchX = 0, dispatchY = 0;
        StatsSummary dxrStaticTrace;
        StatsSummary dxrFixedOpen1Trace;
        StatsSummary dxrFixedOpen8Trace;
        StatsSummary dxrChunk1RebTrace;
        StatsSummary dxrChunk1RefTrace;
        StatsSummary dxrMonoRebTrace;
        StatsSummary bitSurfelTrace;
        double dxrStaticTotal = 0.0;
        double dxrFixedOpen1NoTlasTotal = 0.0;
        double dxrFixedOpen1WithTlasTotal = 0.0;
        double dxrFixedOpen8NoTlasTotal = 0.0;
        double dxrFixedOpen8WithTlasTotal = 0.0;
        double dxrChunk1RebTotal = 0.0;
        double dxrChunk1RefTotal = 0.0;
        double dxrMonoRebTotal = 0.0;
        double bitSurfelTotal = 0.0;
        double bitSurfelK8Total = 0.0;
    };
    const uint32_t rpsList[6] = { 8u, 16u, 32u, 64u, 128u, 256u };
    std::vector<RayBudgetPoint> raySweep(6);
    // k=1 and k=8 fixed dynamic update overheads from t1Curve
    double k1ChunkRebUpdMs = t1Curve[1].dxrRebuildPlusTlas.median;
    double k1ChunkRefUpdMs = t1Curve[1].dxrRefitPlusTlas.median;
    double k1BitUpdMs      = t1Curve[1].bitUpdDyn.median + t1Curve[1].bitRelight.median;
    double k8BitUpdMs      = k1BitUpdMs;
    for (const auto& pt : t1Curve) {
        if (pt.k == 8u) { k8BitUpdMs = pt.bitUpdDyn.median + pt.bitRelight.median; break; }
    }

    for (size_t ri = 0; ri < 6; ri++) {
        uint32_t rps = rpsList[ri];
        uint32_t totalRays = NK * rps;
        uint32_t totalGroups = (rps == 8u) ? ((NK + 3u) / 4u) : (rps == 16u ? ((NK + 1u) / 2u) : (NK * (rps / 32u)));
        auto& rp = raySweep[ri];
        rp.raysPerSurfel = rps;
        rp.totalRays = totalRays;
        rp.totalGroups = totalGroups;
        rp.dispatchX = std::min<uint32_t>(totalGroups, 65535u);
        rp.dispatchY = (totalGroups + 65534u) / 65535u;

        CrossoverCB cbR = cbSweepK1;
        cbR.passCfg[1] = 1u;
        cbR.passCfg[2] = rps;
        CrossoverCB cbR8 = cbR;
        cbR8.misc0[0] = 8.0f; // 8 analytic openings (matching Test 2's 8 wall breaches)
        uint32_t nIter = (rps >= 128u) ? 24u : 40u;

        std::vector<double> stR[3], fo1R[3], fo8R[3], c1FbR[3], c1UpdR[3], monoFbR[3], bitR[3];
        for (int round = 0; round < 3; round++) {
            timeComputePass2D(psoDxrGiSweep.Get(),    T12_SRV_MONO,          cbR,  totalGroups, nIter, stR[round]);
            timeComputePass2D(psoDxrFixedOpenSw.Get(),T12_SRV_FIXED_OPEN_T1, cbR,  totalGroups, nIter, fo1R[round]);
            timeComputePass2D(psoDxrFixedOpenSw.Get(),T12_SRV_FIXED_OPEN_T1, cbR8, totalGroups, nIter, fo8R[round]);
            timeComputePass2D(psoDxrGiSweep.Get(),    T12_SRV_CHUNKED_FB,    cbR,  totalGroups, nIter, c1FbR[round]);
            timeComputePass2D(psoDxrGiSweep.Get(),    T12_SRV_CHUNKED_UPD,   cbR,  totalGroups, nIter, c1UpdR[round]);
            timeComputePass2D(psoDxrGiSweep.Get(),    T12_SRV_MONO_FB,       cbR,  totalGroups, nIter, monoFbR[round]);
            timeComputePass2D(psoBitGiU64Sweep.Get(), T12_SRV_MONO,          cbR,  totalGroups, nIter, bitR[round]);
        }

        rp.dxrStaticTrace     = summarizeRounds(stR);
        rp.dxrFixedOpen1Trace = summarizeRounds(fo1R);
        rp.dxrFixedOpen8Trace = summarizeRounds(fo8R);
        rp.dxrChunk1RebTrace  = summarizeRounds(c1FbR);
        rp.dxrChunk1RefTrace  = summarizeRounds(c1UpdR);
        rp.dxrMonoRebTrace    = summarizeRounds(monoFbR);
        rp.bitSurfelTrace     = summarizeRounds(bitR);

        rp.dxrStaticTotal             = rp.dxrStaticTrace.median     + probeBakeS.median;
        rp.dxrFixedOpen1NoTlasTotal   = rp.dxrFixedOpen1Trace.median + probeBakeS.median;
        rp.dxrFixedOpen1WithTlasTotal = rp.dxrFixedOpen1Trace.median + fixedOpenTlas25InstS.median + probeBakeS.median;
        rp.dxrFixedOpen8NoTlasTotal   = rp.dxrFixedOpen8Trace.median + probeBakeS.median;
        rp.dxrFixedOpen8WithTlasTotal = rp.dxrFixedOpen8Trace.median + fixedOpenTlas25InstS.median + probeBakeS.median;
        rp.dxrChunk1RebTotal          = rp.dxrChunk1RebTrace.median  + k1ChunkRebUpdMs + probeBakeS.median;
        rp.dxrChunk1RefTotal          = rp.dxrChunk1RefTrace.median  + k1ChunkRefUpdMs + probeBakeS.median;
        rp.dxrMonoRebTotal            = rp.dxrMonoRebTrace.median    + monoFbRebS.median + probeBakeS.median;
        rp.bitSurfelTotal             = rp.bitSurfelTrace.median     + k1BitUpdMs + probeBakeS.median;
        rp.bitSurfelK8Total           = rp.bitSurfelTrace.median     + k8BitUpdMs + probeBakeS.median;

        printf("  rps=%3u (%7u rays) | fo1(noT/+T)=%.4f/%.4f (tr=%.4f) | fo8(noT/+T)=%.4f/%.4f (tr=%.4f) | c1_ref=%.4f | c1_reb=%.4f | mono=%.4f | bit=%.4f ms\n",
               rps, totalRays,
               rp.dxrFixedOpen1NoTlasTotal, rp.dxrFixedOpen1WithTlasTotal, rp.dxrFixedOpen1Trace.median,
               rp.dxrFixedOpen8NoTlasTotal, rp.dxrFixedOpen8WithTlasTotal, rp.dxrFixedOpen8Trace.median,
               rp.dxrChunk1RefTotal, rp.dxrChunk1RebTotal, rp.dxrMonoRebTotal, rp.bitSurfelTotal);
    }

    // Verify zero out-of-bounds / NaN / unwritten chunks at 1.87M rays (256 rps -> 58,344 chunks)
    uint32_t sweepVerifyBadDxr = 0, sweepVerifyBadBit = 0, sweepVerifyBadFo1 = 0, sweepVerifyBadFo8 = 0;
    double sweepVerifyMeanLumDxr = 0.0, sweepVerifyMeanLumBit = 0.0, sweepVerifyMeanLumFo1 = 0.0, sweepVerifyMeanLumFo8 = 0.0;
    {
        uint32_t totalGroups256 = NK * 8u;
        uint32_t gx = std::min<uint32_t>(totalGroups256, 65535u);
        uint32_t gy = (totalGroups256 + 65534u) / 65535u;
        CrossoverCB cbV = cbSweepK1; cbV.passCfg[0] = 7u; cbV.passCfg[1] = 1u; cbV.passCfg[2] = 256u;
        CrossoverCB cbV8 = cbV; cbV8.misc0[0] = 8.0f;
        auto verifySweepPass = [&](ID3D12PipelineState* pso, UINT srvTbl, const CrossoverCB& cbUse, uint32_t& badOut, double& meanLumOut) {
            dx.resetCmd();
            dx.transition(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            dx.cmd->CopyBufferRegion(ptAccumBuf.Get(), 0, zeroIrradStg.Get(), 0, static_cast<uint64_t>(totalGroups256) * 16ull);
            dx.transition(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(pso);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbUse));
            dx.cmd->Dispatch(gx, gy, 1);
            dx.uavBarrier(ptAccumBuf.Get());
            dx.execAndWait();
            std::vector<float> buf(totalGroups256 * 4u);
            dx.readbackBuffer(ptAccumBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, buf.data(), static_cast<uint64_t>(totalGroups256) * 16ull);
            uint32_t bad = 0; double lumSum = 0.0;
            for (uint32_t g = 0; g < totalGroups256; g++) {
                float r = buf[g * 4 + 0], gr = buf[g * 4 + 1], b = buf[g * 4 + 2], w = buf[g * 4 + 3];
                if (!std::isfinite(r) || !std::isfinite(gr) || !std::isfinite(b) || w < 0.5f) bad++;
                else lumSum += 0.299 * r + 0.587 * gr + 0.114 * b;
            }
            badOut = bad;
            meanLumOut = lumSum / std::max<uint32_t>(1u, totalGroups256 - bad);
        };
        verifySweepPass(psoDxrGiSweep.Get(),     T12_SRV_MONO,          cbV,  sweepVerifyBadDxr, sweepVerifyMeanLumDxr);
        verifySweepPass(psoDxrFixedOpenSw.Get(), T12_SRV_FIXED_OPEN_T1, cbV,  sweepVerifyBadFo1, sweepVerifyMeanLumFo1);
        verifySweepPass(psoDxrFixedOpenSw.Get(), T12_SRV_FIXED_OPEN_T1, cbV8, sweepVerifyBadFo8, sweepVerifyMeanLumFo8);
        verifySweepPass(psoBitGiU64Sweep.Get(),  T12_SRV_MONO,          cbV,  sweepVerifyBadBit, sweepVerifyMeanLumBit);
        printf("  [1.87M Ray Sanity Check] 58,344 chunks: DXR bad=%u (lum=%.4f) | FixedOpen1 bad=%u (lum=%.4f) | FixedOpen8 bad=%u (lum=%.4f) | Bit bad=%u (lum=%.4f)\n",
               sweepVerifyBadDxr, sweepVerifyMeanLumDxr,
               sweepVerifyBadFo1, sweepVerifyMeanLumFo1,
               sweepVerifyBadFo8, sweepVerifyMeanLumFo8,
               sweepVerifyBadBit, sweepVerifyMeanLumBit);
    }

    // Break-even ray counts R* where DXR total <= Bit-Surfel total (k=1 dynamic)
    // Note: if DXR is ALREADY faster at R_min = 58,344 rays (8 rps), Bit-Surfel NEVER wins at any tested ray budget -> R* = null (-1.0) + explicit status!
    auto findRayBudgetBreakEven = [&](const std::vector<double>& xs, const std::vector<double>& dxrV, const std::vector<double>& bitV, std::string& statusOut) -> double {
        if (dxrV[0] <= bitV[0]) {
            statusOut = "dxr_faster_at_all_tested_ray_budgets";
            return -1.0;
        }
        double rStar = findCrossoverX(xs, dxrV, bitV, 0);
        if (rStar < 0.0) {
            statusOut = "bit_surfel_faster_at_all_tested_ray_budgets";
            return -1.0;
        }
        statusOut = "crossover";
        return rStar;
    };
    std::vector<double> rayCountsD, rDxrC1RefV, rDxrC1RebV, rDxrMonoRebV, rFo1NoTV, rFo1WTV, rFo8NoTV, rFo8WTV, rBitV, rBitK8V;
    for (const auto& rp : raySweep) {
        rayCountsD.push_back(static_cast<double>(rp.totalRays));
        rDxrC1RefV.push_back(rp.dxrChunk1RefTotal);
        rDxrC1RebV.push_back(rp.dxrChunk1RebTotal);
        rDxrMonoRebV.push_back(rp.dxrMonoRebTotal);
        rFo1NoTV.push_back(rp.dxrFixedOpen1NoTlasTotal);
        rFo1WTV.push_back(rp.dxrFixedOpen1WithTlasTotal);
        rFo8NoTV.push_back(rp.dxrFixedOpen8NoTlasTotal);
        rFo8WTV.push_back(rp.dxrFixedOpen8WithTlasTotal);
        rBitV.push_back(rp.bitSurfelTotal);
        rBitK8V.push_back(rp.bitSurfelK8Total);
    }
    double rStarVsChunk1Refit   = findCrossoverX(rayCountsD, rDxrC1RefV,   rBitV, 0);
    double rStarVsChunk1Rebuild = findCrossoverX(rayCountsD, rDxrC1RebV,   rBitV, 0);
    double rStarVsMonoRebuild   = findCrossoverX(rayCountsD, rDxrMonoRebV, rBitV, 0);
    std::string stFo1NoT, stFo1WT, stFo8NoT, stFo8WT, stFo8NoTK8, stFo8WTK8;
    double rStarVsFo1NoT   = findRayBudgetBreakEven(rayCountsD, rFo1NoTV, rBitV,   stFo1NoT);
    double rStarVsFo1WT    = findRayBudgetBreakEven(rayCountsD, rFo1WTV,  rBitV,   stFo1WT);
    double rStarVsFo8NoT   = findRayBudgetBreakEven(rayCountsD, rFo8NoTV, rBitV,   stFo8NoT);
    double rStarVsFo8WT    = findRayBudgetBreakEven(rayCountsD, rFo8WTV,  rBitV,   stFo8WT);
    double rStarVsFo8NoTK8 = findRayBudgetBreakEven(rayCountsD, rFo8NoTV, rBitK8V, stFo8NoTK8);
    double rStarVsFo8WTK8  = findRayBudgetBreakEven(rayCountsD, rFo8WTV,  rBitK8V, stFo8WTK8);
    printf("  >> Measured Break-Even Ray Counts R* (DXR <= Bit-Surfel @ k=1): vsChunk1Refit=%.0f | vsChunk1Rebuild=%.0f | vsMonoRebuild=%.0f\n",
           rStarVsChunk1Refit, rStarVsChunk1Rebuild, rStarVsMonoRebuild);
    printf("  >> Fixed-Bldg Per-Hit Openings R*: open1_noTLAS=%.0f (%s) | open1_withTLAS=%.0f (%s) | open8_noTLAS=%.0f (%s) | open8_withTLAS=%.0f (%s)\n",
           rStarVsFo1NoT, stFo1NoT.c_str(), rStarVsFo1WT, stFo1WT.c_str(),
           rStarVsFo8NoT, stFo8NoT.c_str(), rStarVsFo8WT, stFo8WT.c_str());

    // ============================================================ TEST 1.5: BENT & SHATTERED GEOMETRY (NON-ANALYTIC DEFORMATION)
    printf("\n==================== TEST 1.5: Bent & Shattered Geometry (k = 1, 8, %u) — DXR Rebuild/Refit vs Real GPU Re-Voxelization ====================\n", N_CHUNKS);

    // Cache stale static k=0 Bit-Surfel GI irradiance (8r and 32r) once so we can prove GPU re-voxelization improves RMSE toward bent/shattered GT!
    std::vector<float> staleBitIrrad8(NK * 4u, 0.0f), staleBitIrrad32(NK * 4u, 0.0f);
    {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();

        evalGiQual(psoBitGiU64_8.Get(), 8, true, false, T12_SRV_MONO, baseCB, staticGtIrrad, staticShadowMask);
        dx.readbackBuffer(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, staleBitIrrad8.data(), NK * 16ull);
        evalGiQual(psoBitGiU64_32.Get(), 32, true, false, T12_SRV_MONO, baseCB, staticGtIrrad, staticShadowMask);
        dx.readbackBuffer(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, staleBitIrrad32.data(), NK * 16ull);
    }

    struct T15SweepPoint {
        uint32_t raysPerSurfel = 0;
        uint32_t totalRays = 0;
        uint32_t totalGroups = 0;
        uint32_t dispatchX = 0, dispatchY = 0;
        StatsSummary dxrRebTrace;
        StatsSummary dxrRefTrace;
        StatsSummary bitVoxTrace;
        double dxrRebTotalMs = 0.0;
        double dxrRefTotalMs = 0.0;
        double bitVoxTotalMs = 0.0;
    };
    struct T15RaySweep {
        std::string mode;
        uint32_t k = 0;
        uint32_t touchedTris = 0;
        double deformMs = 0.0;
        double dxrRebAsMs = 0.0;
        double dxrRefAsMs = 0.0;
        double bitVoxPlusRelightMs = 0.0;
        double probeBakeMs = 0.0;
        double rStarVsRefit = -1.0;
        std::string statusVsRefit;
        double rStarVsRebuild = -1.0;
        std::string statusVsRebuild;
        std::vector<T15SweepPoint> points;
    };
    struct T15Row {
        std::string mode;
        uint32_t k = 0;
        uint32_t touchedTris = 0;
        std::vector<uint32_t> chunkIds;
        uint32_t activeDynBricks = 0;
        uint32_t largeTiles = 0;
        uint32_t scoredEvalSurfels = 0;
        uint32_t untouchedEvalSurfels = 0;
        uint32_t scoredShadowedSurfels = 0;
        double gtShiftVsStaticRms = 0.0;
        double gtMeanLum = 0.0;
        StatsSummary deform;
        StatsSummary dxrRebAs;
        StatsSummary dxrRebTrace8;
        StatsSummary dxrRebTrace32;
        StatsSummary dxrRefAs;
        StatsSummary dxrRefTrace8;
        StatsSummary dxrRefTrace32;
        StatsSummary bitVoxelize;
        StatsSummary bitRelight;
        StatsSummary bitTrace8;
        StatsSummary bitTrace32;
        double dxrRebTotal8 = 0.0, dxrRebTotal32 = 0.0;
        double dxrRefTotal8 = 0.0, dxrRefTotal32 = 0.0;
        double bitTotal8 = 0.0,    bitTotal32 = 0.0;
        GiQual qDxrReb8, qDxrReb32;
        GiQual qDxrRef8, qDxrRef32;
        GiQual qBitVox8, qBitVox32;
        GiQual qBitStale8, qBitStale32;
    };
    std::vector<T15Row> t15Rows;
    std::vector<T15RaySweep> t15Sweeps;

    auto scoreIrradOnMask = [&](const std::vector<float>& irrad, const std::vector<float>& gt,
                                const std::vector<uint8_t>& scoreMask, const std::vector<uint8_t>& shadMask) -> GiQual {
        double sqAll = 0.0, gtSqAll = 0.0, sqSh = 0.0, gtSqSh = 0.0, lumSum = 0.0;
        uint32_t cAll = 0, cSh = 0;
        for (uint32_t i = 0; i < NK; i++) {
            if (!scoreMask[i] || gt[i * 4u + 3u] < 0.0f || irrad[i * 4u + 3u] < 0.0f) continue;
            for (int c = 0; c < 3; c++) {
                double d = irrad[i * 4u + c] - gt[i * 4u + c];
                double g = gt[i * 4u + c];
                sqAll += d * d; gtSqAll += g * g;
                if (shadMask[i]) { sqSh += d * d; gtSqSh += g * g; }
            }
            lumSum += 0.299 * irrad[i * 4u] + 0.587 * irrad[i * 4u + 1u] + 0.114 * irrad[i * 4u + 2u];
            cAll++;
            if (shadMask[i]) cSh++;
        }
        GiQual q{};
        q.rmseAll = std::sqrt(sqAll / std::max(1u, cAll * 3u));
        q.relAllPct = 100.0 * std::sqrt(sqAll / std::max(1e-9, gtSqAll));
        q.rmseShad = std::sqrt(sqSh / std::max(1u, cSh * 3u));
        q.relShadPct = 100.0 * std::sqrt(sqSh / std::max(1e-9, gtSqSh));
        q.meanLum = lumSum / std::max(1u, cAll);
        return q;
    };

    auto resetDeformedBuffersToStatic = [&]() {
        dx.resetCmd();
        dx.transition(chunkBlasPosBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        dx.transition(chunkTriDataBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        dx.cmd->CopyBufferRegion(defChunkPosBuf.Get(),     0, chunkBlasPosBuf.Get(), 0, chunked.blasPos.size() * sizeof(float));
        dx.cmd->CopyBufferRegion(defChunkTriDataBuf.Get(), 0, chunkTriDataBuf.Get(), 0, chunked.triData.size() * sizeof(TriData));
        dx.transition(chunkBlasPosBuf.Get(),    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(chunkTriDataBuf.Get(),    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_COPY_DEST,   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST,   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
        initialBuildAllChunks(defChunkBlasFB,  defChunkScratchFB.Get());
        initialBuildAllChunks(defChunkBlasUpd, defChunkScratchUpd.Get());
    };

    auto runDeformOnce = [&](ID3D12PipelineState* deformPso, const CrossoverCB& cbDef, uint32_t touchedTris) {
        dx.resetCmd();
        dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(deformPso);
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_VOX));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_VOX));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbDef));
        dx.cmd->Dispatch((touchedTris + 63u) / 64u, 1, 1);
        dx.uavBarrier(defChunkPosBuf.Get());
        dx.uavBarrier(defChunkTriDataBuf.Get());
        dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    };

    auto runDefDxrUpdateOnce = [&](uint32_t k, bool isRefit) {
        auto& blasVec = isRefit ? defChunkBlasUpd : defChunkBlasFB;
        ID3D12Resource* scratchPool = isRefit ? defChunkScratchUpd.Get() : defChunkScratchFB.Get();
        TlasObj& tlasObj = isRefit ? defChunkTlasUpd : defChunkTlasFB;
        D3D12_GPU_VIRTUAL_ADDRESS sBase = scratchPool->GetGPUVirtualAddress();
        dx.resetCmd();
        for (uint32_t j = 0; j < k; j++) {
            uint32_t cid = chunked.touchOrder[j];
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
            bd.DestAccelerationStructureData = blasVec[cid].blas->GetGPUVirtualAddress();
            bd.ScratchAccelerationStructureData = sBase + blasVec[cid].scratchPoolOffset;
            if (isRefit) {
                bd.SourceAccelerationStructureData = chunkBlasUpd[cid].blas->GetGPUVirtualAddress();
                bd.Inputs = blasVec[cid].inputs(blasVec[cid].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
            } else {
                bd.Inputs = blasVec[cid].inputs();
            }
            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        }
        dx.uavBarrier(nullptr);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
        td.DestAccelerationStructureData = tlasObj.tlas->GetGPUVirtualAddress();
        td.Inputs = tlasObj.inputs;
        td.ScratchAccelerationStructureData = tlasObj.scratch->GetGPUVirtualAddress();
        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
        dx.uavBarrier(tlasObj.tlas.Get());
        dx.execAndWait();
    };

    auto recordBitVoxPass = [&](uint32_t touchedTris) {
        dx.cmd->SetPipelineState(psoBitVoxClear.Get());     dx.cmd->Dispatch(384u, 1, 1); dx.uavBarrier(nullptr);
        dx.cmd->SetPipelineState(psoBitVoxelizeDef.Get());  dx.cmd->Dispatch((touchedTris + 63u) / 64u, 1, 1); dx.uavBarrier(nullptr);
        dx.cmd->SetPipelineState(psoBitVoxPrepLarge.Get()); dx.cmd->Dispatch(1, 1, 1); dx.uavBarrier(defActiveCountBuf.Get());
        dx.transition(defActiveCountBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        dx.cmd->SetPipelineState(psoBitVoxelizeLrg.Get());  dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, defActiveCountBuf.Get(), 32, nullptr, 0); dx.uavBarrier(nullptr);
        dx.transition(defActiveCountBuf.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetPipelineState(psoBitVoxFinalize.Get());  dx.cmd->Dispatch(384u, 1, 1); dx.uavBarrier(nullptr);
        dx.cmd->SetPipelineState(psoBitVoxPrepInd.Get());   dx.cmd->Dispatch(1, 1, 1); dx.uavBarrier(nullptr);
    };

    auto runBitVoxelizeOnce = [&](const CrossoverCB& cbDef, uint32_t touchedTris) {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defFine32Buf.Get(),       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defVoxGeomBuf.Get(),      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defVoxFaceMaskBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defActiveBricksBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(defActiveCountBuf.Get(),  D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_VOX));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_VOX));
        auto cbAddr = dx.allocCB(cbDef);
        dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

        recordBitVoxPass(touchedTris);

        dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defFine32Buf.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defVoxGeomBuf.Get(),      D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defVoxFaceMaskBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defActiveBricksBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(defActiveCountBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        dx.execAndWait();
    };

    auto evalDefGiQual = [&](bool isBitDef, ID3D12PipelineState* bouncePso, uint32_t rays, UINT srvTbl, UINT uavTbl,
                             const CrossoverCB& cbIn, const std::vector<float>& gt,
                             const std::vector<uint8_t>& scoreMask, const std::vector<uint8_t>& shadMask) -> GiQual {
        resetGiIrrad();
        dx.resetCmd();
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());

        auto doDefRelight = [&](bool bounceOn) {
            if (!isBitDef) return;
            CrossoverCB cbR = cbIn; cbR.passCfg[1] = bounceOn ? 1u : 0u; cbR.passCfg[2] = 1u;
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(defVoxRadBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_TRACE));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_TRACE));
            auto cbRAddr = dx.allocCB(cbR);
            dx.cmd->SetComputeRootConstantBufferView(0, cbRAddr);
            dx.cmd->SetPipelineState(psoBitRelightDef.Get());
            dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
            dx.cmd->SetPipelineState(psoDefVoxRelight.Get());
            dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, defActiveCountBuf.Get(), 16, nullptr, 0);
            dx.uavBarrier(bitSurfRadBuf.Get());
            dx.uavBarrier(defVoxRadBuf.Get());
            dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(defVoxRadBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        };
        doDefRelight(false);

        uint32_t groups = (rays == 8u) ? ((NK + 3u) / 4u) : NK;
        for (uint32_t f = 0; f < 48u; f++) {
            CrossoverCB cb = cbIn;
            cb.passCfg[0] = f; cb.passCfg[1] = (f == 0u) ? 0u : 1u;
            cb.fineInv_alpha[3] = (f < 4u) ? 1.0f : 0.14f;

            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
            dx.cmd->SetPipelineState(bouncePso);
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch(groups, 1, 1);
            dx.uavBarrier(giIrradBuf.Get());

            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
            dx.cmd->SetPipelineState(psoProbeBake.Get());
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
            dx.cmd->Dispatch((P_PROBES + 63u) / 64u, 1, 1);
            dx.transition(probeGridBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

            doDefRelight(true);
        }
        dx.execAndWait();

        std::vector<float> outIrr(NK * 4u);
        dx.readbackBuffer(giIrradBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outIrr.data(), NK * 16ull);
        return scoreIrradOnMask(outIrr, gt, scoreMask, shadMask);
    };

    auto timeComputePassUav = [&](ID3D12PipelineState* pso, UINT srvTbl, UINT uavTbl, const CrossoverCB& cbIn, uint32_t gx, uint32_t nIter,
                                  ID3D12Resource* barrierRes, std::vector<double>& outMs) {
        const uint32_t maxBatch = 20u; // contiguous batch keeps P0 clocks pinned while staying under WDDM preemption
        uint32_t done = 0u;
        while (done < nIter) {
            uint32_t batch = std::min<uint32_t>(maxBatch, nIter - done);
            dx.resetCmd();
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(pso);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
            for (uint32_t w = 0; w < 4u; w++) {
                CrossoverCB cb = cbIn; cb.passCfg[0] = w;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->Dispatch(gx, 1, 1);
                dx.uavBarrier(barrierRes);
            }
            for (uint32_t it = 0; it < batch; it++) {
                CrossoverCB cb = cbIn; cb.passCfg[0] = 10u + done + it;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                dx.cmd->Dispatch(gx, 1, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                dx.uavBarrier(barrierRes);
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, batch * 2u, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(batch * 2u, ticks);
            for (uint32_t it = 0; it < batch; it++) outMs.push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
            done += batch;
        }
    };

    auto timeComputePass2DUav = [&](ID3D12PipelineState* pso, UINT srvTbl, UINT uavTbl, const CrossoverCB& cbIn, uint32_t totalGroups, uint32_t nIter, std::vector<double>& outMs) {
        uint32_t gx = std::min<uint32_t>(totalGroups, 65535u);
        uint32_t gy = (totalGroups + 65534u) / 65535u;
        const uint32_t maxBatch = (totalGroups >= 50000u) ? 10u : ((totalGroups >= 25000u) ? 20u : 40u);
        uint32_t done = 0u;
        while (done < nIter) {
            uint32_t batch = std::min<uint32_t>(maxBatch, nIter - done);
            dx.resetCmd();
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(pso);
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
            for (uint32_t w = 0; w < 4u; w++) {
                CrossoverCB cb = cbIn; cb.passCfg[0] = w;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->Dispatch(gx, gy, 1);
                dx.uavBarrier(ptAccumBuf.Get());
                dx.uavBarrier(giIrradBuf.Get());
            }
            for (uint32_t it = 0; it < batch; it++) {
                CrossoverCB cb = cbIn; cb.passCfg[0] = 10u + done + it;
                dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cb));
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                dx.cmd->Dispatch(gx, gy, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                dx.uavBarrier(ptAccumBuf.Get());
                dx.uavBarrier(giIrradBuf.Get());
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, batch * 2u, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(batch * 2u, ticks);
            for (uint32_t it = 0; it < batch; it++) outMs.push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
            done += batch;
        }
    };

    const char* t15Modes[2] = { "bent", "shattered" };
    const uint32_t t15Ks[3] = { 1u, 8u, N_CHUNKS };

    for (int mi = 0; mi < 2; mi++) {
        const char* modeName = t15Modes[mi];
        ID3D12PipelineState* deformPso = (mi == 0) ? psoDeformChunkTris.Get() : psoShatterChunkTris.Get();

        for (uint32_t k : t15Ks) {
            T15Row row{};
            row.mode = modeName;
            row.k = k;

            uint64_t touchedMask64 = 0ull;
            uint32_t touchedTris = 0u;
            for (uint32_t j = 0; j < k; j++) {
                uint32_t cid = chunked.touchOrder[j];
                row.chunkIds.push_back(cid);
                touchedMask64 |= (1ull << cid);
                touchedTris += chunked.chunks[cid].nOpaque + chunked.chunks[cid].nAlphaMask;
            }
            row.touchedTris = touchedTris;

            CrossoverCB cbDef = baseCB;
            cbDef.counts[2] = touchedTris;
            cbDef.dims[2] = static_cast<uint32_t>(touchedMask64 & 0xFFFFFFFFull);
            cbDef.dims[3] = static_cast<uint32_t>(touchedMask64 >> 32);

            // Reset deformed buffers & BLASes to static, then deform ONLY the k touched chunks, rebuild FB, refit Upd from static, and GPU re-voxelize!
            resetDeformedBuffersToStatic();
            runDeformOnce(deformPso, cbDef, touchedTris);
            runDefDxrUpdateOnce(k, false); // exact rebuilt bent/shattered TLAS (defChunkTlasFB)
            runDefDxrUpdateOnce(k, true);  // exact post-refit bent/shattered TLAS (defChunkTlasUpd, refit from static chunkBlasUpd)
            runBitVoxelizeOnce(cbDef, touchedTris);
            uint32_t defCountsCpu[2] = { 0u, 0u };
            dx.readbackBuffer(defActiveCountBuf.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, defCountsCpu, sizeof(defCountsCpu));
            row.activeDynBricks = defCountsCpu[0];
            row.largeTiles = defCountsCpu[1];
            if (row.largeTiles > MAX_LARGE_TILES) {
                fprintf(stderr, "WARNING: Test 1.5 largeTiles (%u) exceeded MAX_LARGE_TILES (%u)!\n", row.largeTiles, MAX_LARGE_TILES);
            }

            // Exact 512-spp PT GT + shadowed interior classification on the rebuilt bent/shattered TLAS!
            std::vector<float> defGtIrrad;
            runPtGt512(T12_SRV_DEF_FB, cbDef, defGtIrrad);
            std::vector<uint8_t> defShadMask;
            classifyShadowed(T12_SRV_DEF_FB, cbDef, defShadMask);

            // Receiver scoring mask: for k < N_CHUNKS, untouched eval surfels strictly outside every touched chunk's
            // 8x2x4 spatial cell expanded by a seam clearance (prevents un-moved seam surfels from being buried inside
            // bent/shattered neighbor geometry while preserving untouched courtyard & shadowed interior receivers);
            // for k == N_CHUNKS (all 60 chunks move), score all 7,293 fixed eval probes room-wide.
            const float seamMargin = (mi == 0) ? 0.40f : 0.60f;
            const float cellStep[3] = {
                std::max(sc.bMax[0] - sc.bMin[0], 1e-4f) / 8.0f,
                std::max(sc.bMax[1] - sc.bMin[1], 1e-4f) / 2.0f,
                std::max(sc.bMax[2] - sc.bMin[2], 1e-4f) / 4.0f
            };
            std::vector<uint8_t> scoreMask(NK, 0);
            uint32_t nUntouched = 0, nScored = 0, nScoredShad = 0;
            double shiftSq = 0.0, gtLumSum = 0.0;
            for (uint32_t i = 0; i < NK; i++) {
                bool isUntouched = ((touchedMask64 >> evalChunkId[i]) & 1ull) == 0ull;
                if (isUntouched && k < N_CHUNKS) {
                    const float* sp = evalSet.surfels[i].p_r;
                    for (uint32_t cid : row.chunkIds) {
                        const auto& ch = chunked.chunks[cid];
                        float cMinX = sc.bMin[0] + ch.gx * cellStep[0] - seamMargin;
                        float cMaxX = sc.bMin[0] + (ch.gx + 1u) * cellStep[0] + seamMargin;
                        float cMinY = sc.bMin[1] + ch.gy * cellStep[1] - seamMargin;
                        float cMaxY = sc.bMin[1] + (ch.gy + 1u) * cellStep[1] + seamMargin;
                        float cMinZ = sc.bMin[2] + ch.gz * cellStep[2] - seamMargin;
                        float cMaxZ = sc.bMin[2] + (ch.gz + 1u) * cellStep[2] + seamMargin;
                        if (sp[0] >= cMinX && sp[0] <= cMaxX &&
                            sp[1] >= cMinY && sp[1] <= cMaxY &&
                            sp[2] >= cMinZ && sp[2] <= cMaxZ) {
                            isUntouched = false;
                            break;
                        }
                    }
                }
                if (isUntouched) nUntouched++;
                bool keep = (k < N_CHUNKS) ? isUntouched : true;
                if (keep && defGtIrrad[i * 4u + 3u] >= 0.0f) {
                    scoreMask[i] = 1;
                    nScored++;
                    if (defShadMask[i]) nScoredShad++;
                    for (int c = 0; c < 3; c++) {
                        double d = defGtIrrad[i * 4u + c] - staticGtIrrad[i * 4u + c];
                        shiftSq += d * d;
                    }
                    gtLumSum += 0.299 * defGtIrrad[i * 4u] + 0.587 * defGtIrrad[i * 4u + 1u] + 0.114 * defGtIrrad[i * 4u + 2u];
                }
            }
            row.untouchedEvalSurfels = nUntouched;
            row.scoredEvalSurfels = nScored;
            row.scoredShadowedSurfels = nScoredShad;
            row.gtShiftVsStaticRms = std::sqrt(shiftSq / std::max(1u, nScored * 3u));
            row.gtMeanLum = gtLumSum / std::max(1u, nScored);

            // Accuracy evaluation (48-frame converged GI vs bent/shattered 512-spp PT GT)
            row.qDxrReb8   = evalDefGiQual(false, psoDxrGi8.Get(),        8,  T12_SRV_DEF_FB,  T12_UAV,       cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qDxrReb32  = evalDefGiQual(false, psoDxrGi32.Get(),       32, T12_SRV_DEF_FB,  T12_UAV,       cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qDxrRef8   = evalDefGiQual(false, psoDxrGi8.Get(),        8,  T12_SRV_DEF_UPD, T12_UAV,       cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qDxrRef32  = evalDefGiQual(false, psoDxrGi32.Get(),       32, T12_SRV_DEF_UPD, T12_UAV,       cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qBitVox8   = evalDefGiQual(true,  psoBitGiU64Def_8.Get(), 8,  T15_SRV_TRACE,   T15_UAV_TRACE, cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qBitVox32  = evalDefGiQual(true,  psoBitGiU64Def_32.Get(),32, T15_SRV_TRACE,   T15_UAV_TRACE, cbDef, defGtIrrad, scoreMask, defShadMask);
            row.qBitStale8  = scoreIrradOnMask(staleBitIrrad8,  defGtIrrad, scoreMask, defShadMask);
            row.qBitStale32 = scoreIrradOnMask(staleBitIrrad32, defGtIrrad, scoreMask, defShadMask);

            // Re-lock GPU P0 boost clocks after CPU readback/scoring before timing this (mode, k)
            {
                dx.resetCmd();
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetPipelineState(psoBitGiU64Def_32.Get());
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_TRACE));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_TRACE));
                for (uint32_t w = 0; w < 60u; w++) {
                    CrossoverCB cbW = cbDef; cbW.passCfg[0] = w; cbW.passCfg[1] = 1u;
                    dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbW));
                    dx.cmd->Dispatch(NK, 1, 1);
                    dx.uavBarrier(giIrradBuf.Get());
                }
                dx.execAndWait();
            }

            // Interleaved 3-round x 40-iteration GPU timing for every sub-pass!
            std::vector<double> defR[3], rebAsR[3], rebT8R[3], rebT32R[3], refAsR[3], refT8R[3], refT32R[3];
            std::vector<double> voxR[3], relR[3], bitT8R[3], bitT32R[3];

            for (int round = 0; round < 3; round++) {
                // (a) Time csDeformChunkTris / csShatterChunkTris
                {
                    dx.resetCmd();
                    dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                    dx.cmd->SetPipelineState(deformPso);
                    dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_VOX));
                    dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_VOX));
                    auto cbAddr = dx.allocCB(cbDef);
                    dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                    for (uint32_t w = 0; w < 4u; w++) {
                        dx.cmd->Dispatch((touchedTris + 63u) / 64u, 1, 1);
                        dx.uavBarrier(defChunkPosBuf.Get());
                    }
                    for (uint32_t it = 0; it < 40u; it++) {
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                        dx.cmd->Dispatch((touchedTris + 63u) / 64u, 1, 1);
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                        dx.uavBarrier(defChunkPosBuf.Get());
                        dx.uavBarrier(defChunkTriDataBuf.Get());
                    }
                    dx.transition(defChunkPosBuf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defChunkTriDataBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                    dx.execAndWait();
                    std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                    for (uint32_t it = 0; it < 40u; it++) defR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
                }

                // (b) Time DXR chunk FAST_BUILD rebuild + TLAS rebuild
                {
                    D3D12_GPU_VIRTUAL_ADDRESS sBase = defChunkScratchFB->GetGPUVirtualAddress();
                    dx.resetCmd();
                    for (uint32_t w = 0; w < 2u; w++) {
                        for (uint32_t j = 0; j < k; j++) {
                            uint32_t cid = chunked.touchOrder[j];
                            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                            bd.DestAccelerationStructureData = defChunkBlasFB[cid].blas->GetGPUVirtualAddress();
                            bd.Inputs = defChunkBlasFB[cid].inputs();
                            bd.ScratchAccelerationStructureData = sBase + defChunkBlasFB[cid].scratchPoolOffset;
                            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                        }
                        dx.uavBarrier(nullptr);
                        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                        td.DestAccelerationStructureData = defChunkTlasFB.tlas->GetGPUVirtualAddress();
                        td.Inputs = defChunkTlasFB.inputs;
                        td.ScratchAccelerationStructureData = defChunkTlasFB.scratch->GetGPUVirtualAddress();
                        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                        dx.uavBarrier(defChunkTlasFB.tlas.Get());
                    }
                    for (uint32_t it = 0; it < 40u; it++) {
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                        for (uint32_t j = 0; j < k; j++) {
                            uint32_t cid = chunked.touchOrder[j];
                            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                            bd.DestAccelerationStructureData = defChunkBlasFB[cid].blas->GetGPUVirtualAddress();
                            bd.Inputs = defChunkBlasFB[cid].inputs();
                            bd.ScratchAccelerationStructureData = sBase + defChunkBlasFB[cid].scratchPoolOffset;
                            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                        }
                        dx.uavBarrier(nullptr);
                        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                        td.DestAccelerationStructureData = defChunkTlasFB.tlas->GetGPUVirtualAddress();
                        td.Inputs = defChunkTlasFB.inputs;
                        td.ScratchAccelerationStructureData = defChunkTlasFB.scratch->GetGPUVirtualAddress();
                        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                        dx.uavBarrier(defChunkTlasFB.tlas.Get());
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                    }
                    dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                    dx.execAndWait();
                    std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                    for (uint32_t it = 0; it < 40u; it++) rebAsR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
                }

                // (c) Time DXR chunk ALLOW_UPDATE refit (from static chunkBlasUpd -> deformed defChunkBlasUpd) + TLAS rebuild
                {
                    D3D12_GPU_VIRTUAL_ADDRESS sBase = defChunkScratchUpd->GetGPUVirtualAddress();
                    dx.resetCmd();
                    for (uint32_t w = 0; w < 2u; w++) {
                        for (uint32_t j = 0; j < k; j++) {
                            uint32_t cid = chunked.touchOrder[j];
                            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                            bd.DestAccelerationStructureData = defChunkBlasUpd[cid].blas->GetGPUVirtualAddress();
                            bd.SourceAccelerationStructureData = chunkBlasUpd[cid].blas->GetGPUVirtualAddress();
                            bd.Inputs = defChunkBlasUpd[cid].inputs(defChunkBlasUpd[cid].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
                            bd.ScratchAccelerationStructureData = sBase + defChunkBlasUpd[cid].scratchPoolOffset;
                            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                        }
                        dx.uavBarrier(nullptr);
                        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                        td.DestAccelerationStructureData = defChunkTlasUpd.tlas->GetGPUVirtualAddress();
                        td.Inputs = defChunkTlasUpd.inputs;
                        td.ScratchAccelerationStructureData = defChunkTlasUpd.scratch->GetGPUVirtualAddress();
                        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                        dx.uavBarrier(defChunkTlasUpd.tlas.Get());
                    }
                    for (uint32_t it = 0; it < 40u; it++) {
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                        for (uint32_t j = 0; j < k; j++) {
                            uint32_t cid = chunked.touchOrder[j];
                            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                            bd.DestAccelerationStructureData = defChunkBlasUpd[cid].blas->GetGPUVirtualAddress();
                            bd.SourceAccelerationStructureData = chunkBlasUpd[cid].blas->GetGPUVirtualAddress();
                            bd.Inputs = defChunkBlasUpd[cid].inputs(defChunkBlasUpd[cid].baseFlags | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE);
                            bd.ScratchAccelerationStructureData = sBase + defChunkBlasUpd[cid].scratchPoolOffset;
                            dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                        }
                        dx.uavBarrier(nullptr);
                        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                        td.DestAccelerationStructureData = defChunkTlasUpd.tlas->GetGPUVirtualAddress();
                        td.Inputs = defChunkTlasUpd.inputs;
                        td.ScratchAccelerationStructureData = defChunkTlasUpd.scratch->GetGPUVirtualAddress();
                        dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                        dx.uavBarrier(defChunkTlasUpd.tlas.Get());
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                    }
                    dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                    dx.execAndWait();
                    std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                    for (uint32_t it = 0; it < 40u; it++) refAsR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
                }

                // (d) Time ACTUAL DXR traces on rebuilt FB TLAS and post-refit Upd TLAS (8r & 32r)
                timeComputePassUav(psoDxrGi8.Get(),  T12_SRV_DEF_FB,  T12_UAV, cbDef, (NK + 3u) / 4u, 40, giIrradBuf.Get(), rebT8R[round]);
                timeComputePassUav(psoDxrGi32.Get(), T12_SRV_DEF_FB,  T12_UAV, cbDef, NK,             40, giIrradBuf.Get(), rebT32R[round]);
                timeComputePassUav(psoDxrGi8.Get(),  T12_SRV_DEF_UPD, T12_UAV, cbDef, (NK + 3u) / 4u, 40, giIrradBuf.Get(), refT8R[round]);
                timeComputePassUav(psoDxrGi32.Get(), T12_SRV_DEF_UPD, T12_UAV, cbDef, NK,             40, giIrradBuf.Get(), refT32R[round]);

                // (e) Time REAL GPU Bit-Surfel Re-Voxelization (Clear -> Small/Large Tiled Tri Voxelize -> Finalize -> PrepIndirect) in ONE contiguous bracket!
                {
                    dx.resetCmd();
                    dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defFine32Buf.Get(),       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defVoxGeomBuf.Get(),      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defVoxFaceMaskBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defActiveBricksBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defActiveCountBuf.Get(),  D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                    dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                    dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_VOX));
                    dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_VOX));
                    auto cbAddr = dx.allocCB(cbDef);
                    dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

                    for (uint32_t w = 0; w < 2u; w++) {
                        recordBitVoxPass(touchedTris);
                    }
                    for (uint32_t it = 0; it < 40u; it++) {
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                        recordBitVoxPass(touchedTris);
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                    }

                    dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defFine32Buf.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defVoxGeomBuf.Get(),      D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defVoxFaceMaskBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defActiveBricksBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defActiveCountBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                    dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                    dx.execAndWait();
                    std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                    for (uint32_t it = 0; it < 40u; it++) voxR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
                }

                // (f) Time Combined Relight (csBitRelightDef + csDefVoxRelight ExecuteIndirect) in ONE contiguous bracket!
                {
                    CrossoverCB cbRel = cbDef; cbRel.passCfg[1] = 1u; cbRel.passCfg[2] = 1u;
                    dx.resetCmd();
                    dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(defVoxRadBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                    dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_TRACE));
                    dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_TRACE));
                    auto cbAddr = dx.allocCB(cbRel);
                    dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);
                    for (uint32_t w = 0; w < 2u; w++) {
                        dx.cmd->SetPipelineState(psoBitRelightDef.Get()); dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
                        dx.cmd->SetPipelineState(psoDefVoxRelight.Get()); dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, defActiveCountBuf.Get(), 16, nullptr, 0);
                        dx.uavBarrier(bitSurfRadBuf.Get()); dx.uavBarrier(defVoxRadBuf.Get());
                    }
                    for (uint32_t it = 0; it < 40u; it++) {
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                        dx.cmd->SetPipelineState(psoBitRelightDef.Get()); dx.cmd->Dispatch((bitGrid.nSurfels + 63u) / 64u, 1, 1);
                        dx.cmd->SetPipelineState(psoDefVoxRelight.Get()); dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, defActiveCountBuf.Get(), 16, nullptr, 0);
                        dx.uavBarrier(bitSurfRadBuf.Get()); dx.uavBarrier(defVoxRadBuf.Get());
                        dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                    }
                    dx.transition(bitSurfRadBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(defVoxRadBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
                    dx.execAndWait();
                    std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
                    for (uint32_t it = 0; it < 40u; it++) relR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
                }

                // (g) Time Combined Static + Re-Voxelized Bit-Surfel GI Traces (8r & 32r)
                timeComputePassUav(psoBitGiU64Def_8.Get(),  T15_SRV_TRACE, T15_UAV_TRACE, cbDef, (NK + 3u) / 4u, 40, giIrradBuf.Get(), bitT8R[round]);
                timeComputePassUav(psoBitGiU64Def_32.Get(), T15_SRV_TRACE, T15_UAV_TRACE, cbDef, NK,             40, giIrradBuf.Get(), bitT32R[round]);
            }

            row.deform        = summarizeRounds(defR);
            row.dxrRebAs      = summarizeRounds(rebAsR);
            row.dxrRebTrace8  = summarizeRounds(rebT8R);
            row.dxrRebTrace32 = summarizeRounds(rebT32R);
            row.dxrRefAs      = summarizeRounds(refAsR);
            row.dxrRefTrace8  = summarizeRounds(refT8R);
            row.dxrRefTrace32 = summarizeRounds(refT32R);
            row.bitVoxelize   = summarizeRounds(voxR);
            row.bitRelight    = summarizeRounds(relR);
            row.bitTrace8     = summarizeRounds(bitT8R);
            row.bitTrace32    = summarizeRounds(bitT32R);

            row.dxrRebTotal8  = row.deform.median + row.dxrRebAs.median + row.dxrRebTrace8.median  + probeBakeS.median;
            row.dxrRebTotal32 = row.deform.median + row.dxrRebAs.median + row.dxrRebTrace32.median + probeBakeS.median;
            row.dxrRefTotal8  = row.deform.median + row.dxrRefAs.median + row.dxrRefTrace8.median  + probeBakeS.median;
            row.dxrRefTotal32 = row.deform.median + row.dxrRefAs.median + row.dxrRefTrace32.median + probeBakeS.median;
            row.bitTotal8     = row.deform.median + row.bitVoxelize.median + row.bitRelight.median + row.bitTrace8.median  + probeBakeS.median;
            row.bitTotal32    = row.deform.median + row.bitVoxelize.median + row.bitRelight.median + row.bitTrace32.median + probeBakeS.median;

            printf("  [T1.5 %-9s k=%2u (%6u tris, %4u dynBricks, %5u largeTiles, %4u scored, shift=%.5f)]\n",
                   modeName, k, touchedTris, row.activeDynBricks, row.largeTiles, row.scoredEvalSurfels, row.gtShiftVsStaticRms);
            printf("    Time(ms): def=%.4f | DXR_Reb(as=%.4f tr8/32=%.4f/%.4f tot=%.4f/%.4f) | DXR_Ref(as=%.4f tr8/32=%.4f/%.4f tot=%.4f/%.4f) | BitVox(vox=%.4f rel=%.4f tr8/32=%.4f/%.4f tot=%.4f/%.4f)\n",
                   row.deform.median,
                   row.dxrRebAs.median, row.dxrRebTrace8.median, row.dxrRebTrace32.median, row.dxrRebTotal8, row.dxrRebTotal32,
                   row.dxrRefAs.median, row.dxrRefTrace8.median, row.dxrRefTrace32.median, row.dxrRefTotal8, row.dxrRefTotal32,
                   row.bitVoxelize.median, row.bitRelight.median, row.bitTrace8.median, row.bitTrace32.median, row.bitTotal8, row.bitTotal32);
            printf("    RMSE(8r/32r): DXR_Reb=%.5f/%.5f | DXR_Ref=%.5f/%.5f | BitVox=%.5f/%.5f | StaleBit=%.5f/%.5f\n",
                   row.qDxrReb8.rmseAll, row.qDxrReb32.rmseAll,
                   row.qDxrRef8.rmseAll, row.qDxrRef32.rmseAll,
                   row.qBitVox8.rmseAll, row.qBitVox32.rmseAll,
                   row.qBitStale8.rmseAll, row.qBitStale32.rmseAll);

            t15Rows.push_back(row);

            // Ray-Budget Sweep (8, 16, 32, 64, 128, 256 rps = 58k -> 1.87M rays) on k = 1 and k = 8
            if (k == 1u || k == 8u) {
                T15RaySweep sw{};
                sw.mode = modeName;
                sw.k = k;
                sw.touchedTris = touchedTris;
                sw.deformMs = row.deform.median;
                sw.dxrRebAsMs = row.dxrRebAs.median;
                sw.dxrRefAsMs = row.dxrRefAs.median;
                sw.bitVoxPlusRelightMs = row.bitVoxelize.median + row.bitRelight.median;
                sw.probeBakeMs = probeBakeS.median;

                std::vector<double> swRaysD, swRebV, swRefV, swBitV;
                for (uint32_t rps : rpsList) {
                    T15SweepPoint sp{};
                    sp.raysPerSurfel = rps;
                    sp.totalRays = NK * rps;
                    sp.totalGroups = (rps == 8u) ? ((NK + 3u) / 4u) : (rps == 16u ? ((NK + 1u) / 2u) : (NK * (rps / 32u)));
                    sp.dispatchX = std::min<uint32_t>(sp.totalGroups, 65535u);
                    sp.dispatchY = (sp.totalGroups + 65534u) / 65535u;

                    CrossoverCB cbSw = cbDef;
                    cbSw.passCfg[1] = 1u;
                    cbSw.passCfg[2] = rps;
                    uint32_t nIter = (rps >= 128u) ? 20u : 40u;

                    // Brief P0 boost warmup before each sweep point so round 0 matches rounds 1-2
                    if (rps >= 64u) {
                        dx.resetCmd();
                        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                        dx.cmd->SetPipelineState(psoBitGiU64DefSw.Get());
                        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T15_SRV_TRACE));
                        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T15_UAV_TRACE));
                        uint32_t wCnt = (rps >= 256u) ? 8u : 12u;
                        for (uint32_t w = 0; w < wCnt; w++) {
                            CrossoverCB cbW = cbSw; cbW.passCfg[0] = w;
                            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(cbW));
                            dx.cmd->Dispatch(sp.dispatchX, sp.dispatchY, 1);
                            dx.uavBarrier(ptAccumBuf.Get());
                            dx.uavBarrier(giIrradBuf.Get());
                        }
                        dx.execAndWait();
                    }

                    std::vector<double> rebSR[3], refSR[3], bitSR[3];
                    for (int round = 0; round < 3; round++) {
                        timeComputePass2DUav(psoDxrGiSweep.Get(),    T12_SRV_DEF_FB,  T12_UAV,       cbSw, sp.totalGroups, nIter, rebSR[round]);
                        timeComputePass2DUav(psoDxrGiSweep.Get(),    T12_SRV_DEF_UPD, T12_UAV,       cbSw, sp.totalGroups, nIter, refSR[round]);
                        timeComputePass2DUav(psoBitGiU64DefSw.Get(), T15_SRV_TRACE,   T15_UAV_TRACE, cbSw, sp.totalGroups, nIter, bitSR[round]);
                    }
                    sp.dxrRebTrace = summarizeRounds(rebSR);
                    sp.dxrRefTrace = summarizeRounds(refSR);
                    sp.bitVoxTrace = summarizeRounds(bitSR);
                    sp.dxrRebTotalMs = sw.deformMs + sw.dxrRebAsMs + sp.dxrRebTrace.median + sw.probeBakeMs;
                    sp.dxrRefTotalMs = sw.deformMs + sw.dxrRefAsMs + sp.dxrRefTrace.median + sw.probeBakeMs;
                    sp.bitVoxTotalMs = sw.deformMs + sw.bitVoxPlusRelightMs + sp.bitVoxTrace.median + sw.probeBakeMs;

                    swRaysD.push_back(static_cast<double>(sp.totalRays));
                    swRebV.push_back(sp.dxrRebTotalMs);
                    swRefV.push_back(sp.dxrRefTotalMs);
                    swBitV.push_back(sp.bitVoxTotalMs);
                    sw.points.push_back(sp);
                }
                sw.rStarVsRefit   = findRayBudgetBreakEven(swRaysD, swRefV, swBitV, sw.statusVsRefit);
                sw.rStarVsRebuild = findRayBudgetBreakEven(swRaysD, swRebV, swBitV, sw.statusVsRebuild);
                printf("    >> [T1.5 Sweep %-9s k=%u] Break-even R* (DXR <= BitVox): vsRefit=%.0f (%s) | vsRebuild=%.0f (%s)\n",
                       modeName, k, sw.rStarVsRefit, sw.statusVsRefit.c_str(), sw.rStarVsRebuild, sw.statusVsRebuild.c_str());
                t15Sweeps.push_back(sw);
            }
        }
    }

    // Restore static k=0 live bitfield cleanly before Test 2
    {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdMulti.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_MONO));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(baseCB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLive64Buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    }

    // ============================================================ TEST 2: HYBRID DXR 1ST-BOUNCE + BIT-SURFEL MULTI-BOUNCE & DYNAMIC MATTER
    printf("\n==================== TEST 2: Hybrid DXR 1st-Bounce + Bit-Surfel Multi-Bounce & 32 Live Dynamic Objects ====================\n");

    CrossoverCB t2CB = baseCB;
    t2CB.misc0[0] = static_cast<float>(DynamicMatterSet::N_BREACHES); // 8 wall breaches
    t2CB.misc0[1] = static_cast<float>(DynamicMatterSet::N_BOXES);    // 24 tumbling OBBs
    t2CB.misc0[2] = 1.0f;                                             // exact continuous breach check for GT

    // Keep gShadowMap 100% STATIC (baked once at startup, 0.000 ms/frame in Test 2!).
    // Breach-aware sun shadow in csBitRelight/csDynObjRelight tests static shadow-map occluder against dynamic breaches
    // and dynamic OBBs against the 96 KB dynamic brick bitfield — ZERO hidden shadow-map re-render!

    // Update 96 KB bitfield for Test 2 (8 breaches carved + 24 OBBs injected into gDynFine64/gDynCoarse32/gDynBrickObjMask)
    auto runBitUpdDyn32 = [&]() {
        dx.resetCmd();
        dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(dynFine64Buf.Get(),       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(dynCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.transition(dynBrickObjMaskBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
        dx.cmd->SetPipelineState(psoBitUpdDyn32.Get());
        dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_T2_HYBRID));
        dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
        dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(t2CB));
        dx.cmd->Dispatch(384u, 1, 1);
        dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx.transition(dynFine64Buf.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx.transition(dynCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx.transition(dynBrickObjMaskBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx.execAndWait();
    };
    runBitUpdDyn32();

    // 2.1 Dynamic 512-spp 4-bounce DXR PT GT (INCLUDES all 24 tumbling blocks + 8 wall breaches!)
    std::vector<float> dynGtIrrad;
    double dynGtMs = runPtGt512(T12_SRV_T2_GT, t2CB, dynGtIrrad);
    std::vector<uint8_t> dynShadowMask;
    uint32_t nDynShad = classifyShadowed(T12_SRV_T2_GT, t2CB, dynShadowMask);
    printf("Dynamic 512-spp PT GT (Sponza + 24 OBBs + 8 breaches): %.2f ms (%u shadowed interior surfels)\n", dynGtMs, nDynShad);

    // 2.2 Measure Quality vs Dynamic 512-spp PT GT for all 5 architectures (at 8 & 32 rps)
    CrossoverCB t2CarvedCB = t2CB;
    t2CarvedCB.misc0[2] = 0.0f; // Carved OPAQUE BLAS -> full hardware OPAQUE RT speed, no per-hit breach check!

    enum T2DynKind { T2_DYN_CHUNKED_CARVED = 0, T2_DYN_FIXED_BOXBLAS = 1, T2_DYN_FIXED_INSTBOX = 2, T2_DYN_BITFIELD = 3 };
    struct T2Method {
        const char* name;
        ID3D12PipelineState* pso;
        uint32_t rays;
        UINT srvTbl;
        CrossoverCB cb;
        bool needBitRelight;
        bool needDynObjRelight;
        T2DynKind dynKind;
        GiQual qual;
        std::vector<double> traceR[3];
        StatsSummary traceStats;
        double totalPerFrameMs = 0.0;
    };
    const int N_T2_METHODS = 10;
    T2Method t2Methods[N_T2_METHODS] = {
        { "dxr_full_2bounce_dynamic_8",   psoDxrFull2B8.Get(),  8,  T12_SRV_T2_CARVED,  t2CarvedCB, false, false, T2_DYN_CHUNKED_CARVED, {}, {}, {}, 0.0 },
        { "dxr_fixed_bldg_boxblas_8",     psoDxrFull2B8.Get(),  8,  T12_SRV_T2_GT,      t2CB,       false, false, T2_DYN_FIXED_BOXBLAS,  {}, {}, {}, 0.0 },
        { "dxr_fixed_bldg_instboxes_8",   psoDxrFull2B8.Get(),  8,  T12_SRV_T2_INSTBOX, t2CB,       false, false, T2_DYN_FIXED_INSTBOX,  {}, {}, {}, 0.0 },
        { "bit_surfel_only_8",            psoBitGiU64_8.Get(),  8,  T12_SRV_T2_HYBRID,  t2CB,       true,  true,  T2_DYN_BITFIELD,       {}, {}, {}, 0.0 },
        { "hybrid_dxr1_bitmb_8",          psoHybrid8.Get(),     8,  T12_SRV_T2_HYBRID,  t2CB,       true,  true,  T2_DYN_BITFIELD,       {}, {}, {}, 0.0 },
        { "dxr_full_2bounce_dynamic_32",  psoDxrFull2B32.Get(), 32, T12_SRV_T2_CARVED,  t2CarvedCB, false, false, T2_DYN_CHUNKED_CARVED, {}, {}, {}, 0.0 },
        { "dxr_fixed_bldg_boxblas_32",    psoDxrFull2B32.Get(), 32, T12_SRV_T2_GT,      t2CB,       false, false, T2_DYN_FIXED_BOXBLAS,  {}, {}, {}, 0.0 },
        { "dxr_fixed_bldg_instboxes_32",  psoDxrFull2B32.Get(), 32, T12_SRV_T2_INSTBOX, t2CB,       false, false, T2_DYN_FIXED_INSTBOX,  {}, {}, {}, 0.0 },
        { "bit_surfel_only_32",           psoBitGiU64_32.Get(), 32, T12_SRV_T2_HYBRID,  t2CB,       true,  true,  T2_DYN_BITFIELD,       {}, {}, {}, 0.0 },
        { "hybrid_dxr1_bitmb_32",         psoHybrid32.Get(),    32, T12_SRV_T2_HYBRID,  t2CB,       true,  true,  T2_DYN_BITFIELD,       {}, {}, {}, 0.0 },
    };

    for (int m = 0; m < N_T2_METHODS; m++) {
        t2Methods[m].qual = evalGiQual(t2Methods[m].pso, t2Methods[m].rays, t2Methods[m].needBitRelight, t2Methods[m].needDynObjRelight,
                                       t2Methods[m].srvTbl, t2Methods[m].cb, dynGtIrrad, dynShadowMask);
        printf("  [T2 Qual] %-30s | RMSE_all=%.4f (%.2f%%) | RMSE_shad=%.4f (%.2f%%) | meanLum=%.4f\n",
               t2Methods[m].name, t2Methods[m].qual.rmseAll, t2Methods[m].qual.relAllPct,
               t2Methods[m].qual.rmseShad, t2Methods[m].qual.relShadPct, t2Methods[m].qual.meanLum);
    }

    // Re-converge hybrid_dxr1_bitmb_32 so probeGridBuf + bitSurfRadBuf + dynBoxRadBuf are primed for render_hybrid_gi.png & timing
    evalGiQual(psoHybrid32.Get(), 32, true, true, T12_SRV_T2_HYBRID, t2CB, dynGtIrrad, dynShadowMask);

    // Export render_hybrid_gi.png (1280x800 courtyard view showing 24 tumbling colored OBBs + 8 wall breaches + hybrid GI!)
    {
        CrossoverCB visCB = t2CB;
        float eye[3] = { -8.6f, 2.35f, -0.35f };
        float tgt[3] = {  1.5f, 2.65f,  0.10f };
        fillCameraLookAtCB(visCB, eye, tgt, 1.02f, 0.08f, 90.0f, 1280, 800);

        dx.resetCmd();
        dx.transition(rt800.outColor.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_VIEWPORT vp{ 0, 0, 1280.0f, 800.0f, 0.0f, 1.0f };
        D3D12_RECT scR{ 0, 0, 1280, 800 };
        dx.cmd->RSSetViewports(1, &vp); dx.cmd->RSSetScissorRects(1, &scR);
        auto rtvH = dx.rtvCpu(rt800.rtvIdx); auto dsvH = dx.dsvCpu(rt800.dsvIdx);
        const float clr[4] = { 0.25f, 0.45f, 0.78f, 1.0f };
        dx.cmd->ClearRenderTargetView(rtvH, clr, 0, nullptr);
        dx.cmd->ClearDepthStencilView(dsvH, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        dx.cmd->OMSetRenderTargets(1, &rtvH, FALSE, &dsvH);
        dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
        dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(T12_SRV_T2_HYBRID));
        dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        dx.cmd->SetPipelineState(psoVisSponza.Get());
        CrossoverCB cbS = visCB; cbS.passCfg[3] = 0u;
        dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(cbS));
        dx.cmd->IASetVertexBuffers(0, 1, &sponzaVbv);
        dx.cmd->DrawInstanced(sc.nT * 3u, 1, 0, 0);

        CrossoverCB cbD = visCB; cbD.passCfg[3] = 1u;
        dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(cbD));
        dx.cmd->IASetVertexBuffers(0, 1, &dynBoxVbv);
        dx.cmd->DrawInstanced(static_cast<UINT>(dyn32.boxVbo.size()), 1, 0, 0);

        dx.cmd->SetPipelineState(psoSky.Get());
        dx.cmd->SetGraphicsRootConstantBufferView(0, dx.allocCB(visCB));
        dx.cmd->DrawInstanced(3u, 1, 0, 0);

        dx.transition(rt800.outColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx.execAndWait();

        std::vector<uint8_t> rgba;
        dx.readbackTexture2D(rt800.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 1280, 800, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, rgba);
        writePngWic(baseDir + "render_hybrid_gi.png", 1280, 800, rgba);
        printf("  Saved render_hybrid_gi.png (1280x800)\n");
    }

    // 2.3 Interleaved Timing (3 rounds x 40 iterations) for all Test 2 passes + dynamic updates
    std::vector<double> t2DxrDynRebR[3], t2DxrBoxBlasR[3], t2DxrInstTlasR[3], t2BitUpd32R[3], t2BitRelR[3], t2DynObjRelR[3];
    for (int round = 0; round < 3; round++) {
        // Time DXR dynamic BLAS rebuild for Test 2: exact touched carved FAST_BUILD chunks + 24-box dynamic BLAS + 61-instance t2CarvedTlas!
        {
            dx.resetCmd();
            D3D12_GPU_VIRTUAL_ADDRESS sBase = t2CarvedScratchFB->GetGPUVirtualAddress();
            for (uint32_t it = 0; it < 40u; it++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                for (uint32_t cid : carvedChunked.touchedChunkIds) {
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                    bd.DestAccelerationStructureData = t2CarvedChunkBlasFB[cid].blas->GetGPUVirtualAddress();
                    bd.Inputs = t2CarvedChunkBlasFB[cid].inputs();
                    bd.ScratchAccelerationStructureData = sBase + t2CarvedChunkBlasFB[cid].scratchPoolOffset;
                    dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                }
                {
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                    bd.DestAccelerationStructureData = dynBoxBlas.blas->GetGPUVirtualAddress();
                    bd.Inputs = dynBoxBlas.inputs();
                    bd.ScratchAccelerationStructureData = dynBoxScratch->GetGPUVirtualAddress();
                    dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                }
                dx.uavBarrier(nullptr);
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                td.DestAccelerationStructureData = t2CarvedTlas.tlas->GetGPUVirtualAddress();
                td.Inputs = t2CarvedTlas.inputs;
                td.ScratchAccelerationStructureData = t2CarvedTlas.scratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.uavBarrier(t2CarvedTlas.tlas.Get());
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
            for (uint32_t it = 0; it < 40u; it++) t2DxrDynRebR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
        }

        // Time Fair Fixed-Building + 24-Box BLAS rebuild + 2-instance TLAS rebuild (dxr_fixed_bldg_boxblas)
        {
            dx.resetCmd();
            for (uint32_t w = 0; w < 2u; w++) {
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                bd.DestAccelerationStructureData = dynBoxBlas.blas->GetGPUVirtualAddress();
                bd.Inputs = dynBoxBlas.inputs();
                bd.ScratchAccelerationStructureData = dynBoxScratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                dx.uavBarrier(dynBoxBlas.blas.Get());
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                td.DestAccelerationStructureData = t2GtTlas.tlas->GetGPUVirtualAddress();
                td.Inputs = t2GtTlas.inputs;
                td.ScratchAccelerationStructureData = t2GtTlas.scratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.uavBarrier(t2GtTlas.tlas.Get());
            }
            for (uint32_t it = 0; it < 40u; it++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
                bd.DestAccelerationStructureData = dynBoxBlas.blas->GetGPUVirtualAddress();
                bd.Inputs = dynBoxBlas.inputs();
                bd.ScratchAccelerationStructureData = dynBoxScratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
                dx.uavBarrier(dynBoxBlas.blas.Get());
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                td.DestAccelerationStructureData = t2GtTlas.tlas->GetGPUVirtualAddress();
                td.Inputs = t2GtTlas.inputs;
                td.ScratchAccelerationStructureData = t2GtTlas.scratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.uavBarrier(t2GtTlas.tlas.Get());
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
            for (uint32_t it = 0; it < 40u; it++) t2DxrBoxBlasR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
        }

        // Time Fair Fixed-Building + 24 Instanced Unit Boxes = 25-instance TLAS-ONLY rebuild (dxr_fixed_bldg_instboxes)
        {
            dx.resetCmd();
            for (uint32_t w = 0; w < 2u; w++) {
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                td.DestAccelerationStructureData = t2InstBoxTlas.tlas->GetGPUVirtualAddress();
                td.Inputs = t2InstBoxTlas.inputs;
                td.ScratchAccelerationStructureData = t2InstBoxTlas.scratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.uavBarrier(t2InstBoxTlas.tlas.Get());
            }
            for (uint32_t it = 0; it < 40u; it++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC td{};
                td.DestAccelerationStructureData = t2InstBoxTlas.tlas->GetGPUVirtualAddress();
                td.Inputs = t2InstBoxTlas.inputs;
                td.ScratchAccelerationStructureData = t2InstBoxTlas.scratch->GetGPUVirtualAddress();
                dx.cmd->BuildRaytracingAccelerationStructure(&td, 0, nullptr);
                dx.uavBarrier(t2InstBoxTlas.tlas.Get());
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
            }
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
            for (uint32_t it = 0; it < 40u; it++) t2DxrInstTlasR[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
        }

        // Time csBitUpdateDyn32 (96 KB dynamic bitfield update for all 32 live objects!)
        {
            dx.resetCmd();
            dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(dynFine64Buf.Get(),       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(dynCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.transition(dynBrickObjMaskBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
            dx.cmd->SetPipelineState(psoBitUpdDyn32.Get());
            dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(T12_SRV_T2_HYBRID));
            dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(T12_UAV));
            dx.cmd->SetComputeRootConstantBufferView(0, dx.allocCB(t2CB));
            for (uint32_t it = 0; it < 40u; it++) {
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u);
                dx.cmd->Dispatch(384u, 1, 1);
                dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, it * 2u + 1u);
                dx.uavBarrier(dynFine64Buf.Get());
            }
            dx.transition(bitFineLive64Buf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(bitCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx.transition(dynFine64Buf.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            dx.transition(dynCoarse32Buf.Get(),     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            dx.transition(dynBrickObjMaskBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 80, dx.tsReadback.Get(), 0);
            dx.execAndWait();
            std::vector<uint64_t> ticks; dx.readTimestamps(80, ticks);
            for (uint32_t it = 0; it < 40u; it++) t2BitUpd32R[round].push_back(dx.ticksToMs(ticks[it * 2u], ticks[it * 2u + 1u]));
        }

        timeComputePass(psoBitRelight.Get(), T12_SRV_T2_HYBRID, t2CB, (bitGrid.nSurfels + 63u) / 64u, 40, bitSurfRadBuf.Get(),
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, t2BitRelR[round]);
        timeComputePass(psoDynObjRelight.Get(), T12_SRV_T2_HYBRID, t2CB, (DynamicMatterSet::N_BOXES * 24u + 63u) / 64u, 40, dynBoxRadBuf.Get(),
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, t2DynObjRelR[round]);

        for (int m = 0; m < N_T2_METHODS; m++) {
            uint32_t groups = (t2Methods[m].rays == 8u) ? ((NK + 3u) / 4u) : NK;
            timeComputePass(t2Methods[m].pso, t2Methods[m].srvTbl, t2Methods[m].cb, groups, 40, giIrradBuf.Get(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, t2Methods[m].traceR[round]);
        }
    }

    auto t2DxrDynRebS  = summarizeRounds(t2DxrDynRebR);
    auto t2DxrBoxBlasS = summarizeRounds(t2DxrBoxBlasR);
    auto t2DxrInstTlasS = summarizeRounds(t2DxrInstTlasR);
    auto t2BitUpd32S   = summarizeRounds(t2BitUpd32R);
    auto t2BitRelS     = summarizeRounds(t2BitRelR);
    auto t2DynObjRelS  = summarizeRounds(t2DynObjRelR);

    printf("  [T2 DynUpd] DXR_Chunk61=%.4f ms | DXR_FixedBoxBlas=%.4f ms | DXR_FixedInstTlas25=%.4f ms | BitUpd32=%.4f | BitRel=%.4f | DynObjRel=%.4f ms\n",
           t2DxrDynRebS.median, t2DxrBoxBlasS.median, t2DxrInstTlasS.median,
           t2BitUpd32S.median, t2BitRelS.median, t2DynObjRelS.median);

    for (int m = 0; m < N_T2_METHODS; m++) {
        t2Methods[m].traceStats = summarizeRounds(t2Methods[m].traceR);
        if (t2Methods[m].dynKind == T2_DYN_CHUNKED_CARVED) {
            t2Methods[m].totalPerFrameMs = t2DxrDynRebS.median + t2Methods[m].traceStats.median + probeBakeS.median;
        } else if (t2Methods[m].dynKind == T2_DYN_FIXED_BOXBLAS) {
            t2Methods[m].totalPerFrameMs = t2DxrBoxBlasS.median + t2Methods[m].traceStats.median + probeBakeS.median;
        } else if (t2Methods[m].dynKind == T2_DYN_FIXED_INSTBOX) {
            t2Methods[m].totalPerFrameMs = t2DxrInstTlasS.median + t2Methods[m].traceStats.median + probeBakeS.median;
        } else {
            t2Methods[m].totalPerFrameMs = t2BitUpd32S.median + t2BitRelS.median + t2DynObjRelS.median + t2Methods[m].traceStats.median + probeBakeS.median;
        }
        printf("  [T2 Time] %-30s | trace=%.4f ms (spread=%.4f) | total=%.4f ms | RMSE_all=%.4f (%.2f%%)\n",
               t2Methods[m].name, t2Methods[m].traceStats.median, t2Methods[m].traceStats.roundSpread,
               t2Methods[m].totalPerFrameMs, t2Methods[m].qual.rmseAll, t2Methods[m].qual.relAllPct);
    }

    // Transparent itemized VRAM accounting for all 5 Test 2 architectures
    // Separates incremental GI/AS+scratch structures from shared vertex/tri buffers!
    uint64_t t2DxrScratchBytes = t2CarvedScratchBytes + dynBoxBlas.scratchBytes + t2CarvedTlas.scratchBytes;
    uint64_t t2AtlasBytes = static_cast<uint64_t>(numTex) * 512ull * 512ull * 4ull;
    uint64_t t2ShadowMapBytes = 2048ull * 2048ull * 4ull;
    uint64_t t2ProbeGridBytes = static_cast<uint64_t>(P_PROBES) * 6ull * 8ull;
    uint64_t t2SharedSponzaGeomBytes = sc.blasPos.size() * 4ull + sc.triData.size() * sizeof(TriData);
    uint64_t t2CarvedGeomBytes = carvedChunked.blasPos.size() * 4ull + carvedChunked.triData.size() * sizeof(TriData) + dyn32.boxBlasPos.size() * 4ull;
    uint64_t t2DxrChunkedAsScratchBytes = t2CarvedBlasBytes + t2CarvedTlas.tlasBytes + dynBoxBlas.blasBytes + t2DxrScratchBytes + t2ProbeGridBytes;
    uint64_t t2DxrVramBytes = t2DxrChunkedAsScratchBytes + t2CarvedGeomBytes;

    uint64_t t2FixedBoxBlasAsScratchBytes = sponzaAllNonOpaqueBlas.blasBytes + dynBoxBlas.blasBytes + t2GtTlas.tlasBytes +
                                            dynBoxBlas.scratchBytes + t2GtTlas.scratchBytes + t2GtTlas.instBufBytes + t2ProbeGridBytes;
    uint64_t t2FixedBoxBlasGeomBytes = sc.blasPos.size() * 4ull + t2GtTris.size() * sizeof(TriData) + dyn32.boxBlasPos.size() * 4ull;
    uint64_t t2FixedBoxBlasVramBytes = t2FixedBoxBlasAsScratchBytes + t2FixedBoxBlasGeomBytes;

    uint64_t t2FixedInstBoxAsScratchBytes = sponzaAllNonOpaqueBlas.blasBytes + unitBoxBlas.blasBytes + t2InstBoxTlas.tlasBytes +
                                            t2InstBoxTlas.scratchBytes + t2InstBoxTlas.instBufBytes + t2ProbeGridBytes;
    uint64_t t2FixedInstBoxGeomBytes = sc.blasPos.size() * 4ull + t2GtTris.size() * sizeof(TriData) + unitBoxPos.size() * 4ull;
    uint64_t t2FixedInstBoxVramBytes = t2FixedInstBoxAsScratchBytes + t2FixedInstBoxGeomBytes;

    uint64_t bitBaseVramBytes = 12288ull * 8ull * 2ull + 384ull * 4ull + 12288ull * 4ull +
                                bitGrid.occCellRange.size() * 4ull + bitGrid.nSurfels * 16ull;
    uint64_t dynBitfieldVramBytes = 12288ull * 8ull + 384ull * 4ull + 12288ull * 4ull + DynamicMatterSet::N_BOXES * sizeof(DynBoxGPU) + 256ull * 4ull;
    uint64_t t2BitOnlyVramBytes = bitBaseVramBytes + dynBitfieldVramBytes + t2ProbeGridBytes;
    uint64_t t2HybridAsScratchBytes = monoBlasFT.blasBytes + monoTlasFT.tlasBytes + t2BitOnlyVramBytes;
    uint64_t t2HybridVramBytes = t2HybridAsScratchBytes + t2SharedSponzaGeomBytes;

    // ============================================================ TEST 3: DENSE SUB-PIXEL MICROPOLYGON CROSSOVER (250k -> 4M)
    printf("\n==================== TEST 3: Dense Sub-Pixel Micropolygon Crossover (250k -> 4M Primitives) ====================\n");

    const uint32_t MAX_MICRO_PKTS = 4200000u;
    const uint32_t MAX_MICRO_TILE_REFS = 24000000u;
    const uint32_t MAX_TILE_SLOTS = ((1920u + 15u) / 16u) * ((1080u + 15u) / 16u) * 8u; // 65,280

    auto tileCountsBuf  = dx.createBuffer(MAX_TILE_SLOTS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileOffsetsBuf = dx.createBuffer((MAX_TILE_SLOTS + 1ull) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tileCursorsBuf = dx.createBuffer(MAX_TILE_SLOTS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto tilePktsBuf    = dx.createBuffer(MAX_MICRO_TILE_REFS * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto blockSumsBuf   = dx.createBuffer(512ull * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto projBoundsBuf  = dx.createBuffer(static_cast<uint64_t>(MAX_MICRO_PKTS) * 16ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto visCountBuf    = dx.createBuffer(256ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto largePktIdsBuf = dx.createBuffer(static_cast<uint64_t>(MAX_MICRO_PKTS) * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto statsBuf       = dx.createBuffer(256ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const UINT T3_800_SRV = 200, T3_800_UAV = 224;
    const UINT T3_1080_SRV = 248, T3_1080_UAV = 272;

    auto bindT3Tables = [&](UINT srvBase, UINT uavBase, const ResTargets& rt, ID3D12Resource* pktBuf, uint32_t nPkts) {
        dx.createStructSRV(srvBase + 0, pktBuf, nPkts, sizeof(MicroPacket));
        dx.createStructSRV(srvBase + 1, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        dx.createStructSRV(srvBase + 2, tilePktsBuf.Get(), MAX_MICRO_TILE_REFS, 4);
        dx.createStructSRV(srvBase + 3, rt.visBuf.Get(), rt.W * rt.H, 8);
        dx.createStructSRV(srvBase + 4, largePktIdsBuf.Get(), MAX_MICRO_PKTS, 4);
        dx.createStructSRV(srvBase + 5, projBoundsBuf.Get(), MAX_MICRO_PKTS, 16);
        dx.createStructSRV(srvBase + 6, visCountBuf.Get(), 64, 4);

        dx.createStructUAV(uavBase + 0, rt.visBuf.Get(), rt.W * rt.H, 8);
        D3D12_UNORDERED_ACCESS_VIEW_DESC uCol{}; uCol.Format = DXGI_FORMAT_R8G8B8A8_UNORM; uCol.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outColor.Get(), nullptr, &uCol, dx.srvCpu(uavBase + 1));
        D3D12_UNORDERED_ACCESS_VIEW_DESC uDep{}; uDep.Format = DXGI_FORMAT_R32_FLOAT; uDep.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(rt.outDepth.Get(), nullptr, &uDep, dx.srvCpu(uavBase + 2));
        dx.createStructUAV(uavBase + 3, tileCountsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 4, tileOffsetsBuf.Get(), MAX_TILE_SLOTS + 1u, 4);
        dx.createStructUAV(uavBase + 5, tileCursorsBuf.Get(), MAX_TILE_SLOTS, 4);
        dx.createStructUAV(uavBase + 6, tilePktsBuf.Get(), MAX_MICRO_TILE_REFS, 4);
        dx.createStructUAV(uavBase + 7, blockSumsBuf.Get(), 512, 4);
        dx.createStructUAV(uavBase + 8, projBoundsBuf.Get(), MAX_MICRO_PKTS, 16);
        dx.createStructUAV(uavBase + 9, visCountBuf.Get(), 64, 4);
        dx.createStructUAV(uavBase + 10, largePktIdsBuf.Get(), MAX_MICRO_PKTS, 4);
        dx.createStructUAV(uavBase + 11, statsBuf.Get(), 64, 4);
    };

    struct T3Accuracy {
        bool valid = false;
        double depthRmsM = 0, depthMedMm = 0, holePct = 0, rgbRmseAll = 0, psnrAll = 0;
    };
    struct T3Row {
        uint32_t targetTris = 0;
        uint32_t actualTris = 0;
        uint32_t W = 0, H = 0;
        uint32_t visPkts = 0, subPx = 0, tiny2x2 = 0, medPkts = 0, largePkts = 0;
        uint32_t hybTileRefs = 0, pureTileRefs = 0;
        double subPxPct = 0, tiny2x2Pct = 0, medPct = 0, largePct = 0;
        StatsSummary hwTri;
        StatsSummary hwTriUnshaded;
        StatsSummary a64Clear, a64Splat, a64Resolve, a64Total;
        StatsSummary hybTotal, hybSplatBin, hybResolve;
        StatsSummary tileBin, tileResolve, tileTotal;
        T3Accuracy accA64, accHyb, accTile;
    };
    std::vector<T3Row> t3Rows;

    const uint32_t densities[5] = { 250000u, 500000u, 1000000u, 2000000u, 4000000u };
    for (uint32_t targetN : densities) {
        auto hall = buildMicroHallScene(targetN);
        uint32_t nTris = hall.nTris;
        uint32_t nPkts = static_cast<uint32_t>(hall.packets.size());
        printf("\n  --- MicroHall Density %u (actual tris=%u, verts=%u, pkts=%u) ---\n", targetN, nTris, hall.nVerts, nPkts);

        auto mVbo = dx.uploadBufferData(hall.verts.data(), hall.verts.size() * sizeof(MicroVert), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
        auto mIbo = dx.uploadBufferData(hall.indices.data(), hall.indices.size() * sizeof(uint32_t), D3D12_RESOURCE_STATE_INDEX_BUFFER);
        auto mPkt = dx.uploadBufferData(hall.packets.data(), hall.packets.size() * sizeof(MicroPacket), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        D3D12_VERTEX_BUFFER_VIEW mVbv{ mVbo->GetGPUVirtualAddress(), static_cast<UINT>(hall.verts.size() * sizeof(MicroVert)), sizeof(MicroVert) };
        D3D12_INDEX_BUFFER_VIEW  mIbv{ mIbo->GetGPUVirtualAddress(), static_cast<UINT>(hall.indices.size() * sizeof(uint32_t)), DXGI_FORMAT_R32_UINT };

        bindT3Tables(T3_800_SRV,  T3_800_UAV,  rt800,  mPkt.Get(), nPkts);
        bindT3Tables(T3_1080_SRV, T3_1080_UAV, rt1080, mPkt.Get(), nPkts);

        auto runMicroRes = [&](ResTargets& rt, UINT srvTbl, UINT uavTbl, bool doAcc, bool savePng4M) {
            T3Row row{};
            row.targetTris = targetN;
            row.actualTris = nTris;
            row.W = rt.W; row.H = rt.H;

            CrossoverCB cb{};
            float eye[3] = { 0.0f, 3.25f, -12.6f };
            float tgt[3] = { 0.0f, 2.75f,   0.0f };
            fillCameraLookAtCB(cb, eye, tgt, 1.02f, 0.10f, 60.0f, rt.W, rt.H);

            // Sun angled down the sculpted hall
            float sDir[3] = { 0.34f, 0.86f, 0.38f };
            float sl = std::sqrt(sDir[0]*sDir[0] + sDir[1]*sDir[1] + sDir[2]*sDir[2]);
            cb.sunDir_int[0] = sDir[0] / sl; cb.sunDir_int[1] = sDir[1] / sl; cb.sunDir_int[2] = sDir[2] / sl; cb.sunDir_int[3] = 3.8f;
            cb.sunCol_bias[0] = 1.0f; cb.sunCol_bias[1] = 0.92f; cb.sunCol_bias[2] = 0.78f; cb.sunCol_bias[3] = 0.002f;
            cb.shFwd_skyB[3] = 0.95f;
            cb.gridInv_expo[3] = 1.35f;
            cb.probeInv_discMul[3] = 1.00f;
            cb.counts[2] = nPkts;
            cb.counts[3] = MAX_MICRO_TILE_REFS;

            uint32_t totalPx = rt.W * rt.H;
            uint32_t totalTileSlots = cb.dims[2] * cb.dims[3] * 8u;
            uint32_t scanBlocks = (totalTileSlots + 1023u) / 1024u;
            uint32_t clearHybMax = std::max(totalPx, totalTileSlots);

            auto execHwTri = [&](int nFrames, std::vector<double>* outMs, bool unshaded = false) {
                dx.resetCmd();
                dx.transition(rt.outColor.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RENDER_TARGET);
                D3D12_VIEWPORT vp{ 0, 0, static_cast<float>(rt.W), static_cast<float>(rt.H), 0.0f, 1.0f };
                D3D12_RECT scR{ 0, 0, static_cast<LONG>(rt.W), static_cast<LONG>(rt.H) };
                dx.cmd->RSSetViewports(1, &vp); dx.cmd->RSSetScissorRects(1, &scR);
                auto rtvH = dx.rtvCpu(rt.rtvIdx); auto dsvH = dx.dsvCpu(rt.dsvIdx);
                dx.cmd->OMSetRenderTargets(1, &rtvH, FALSE, &dsvH);
                dx.cmd->SetGraphicsRootSignature(dx.rootSig.Get());
                auto cbAddr = dx.allocCB(cb);
                dx.cmd->SetGraphicsRootConstantBufferView(0, cbAddr);
                dx.cmd->SetGraphicsRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                const float clr[4] = { 0.25f, 0.45f, 0.78f, 1.0f };

                for (int f = 0; f < nFrames; f++) {
                    if (outMs) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, f * 2);
                    dx.cmd->ClearRenderTargetView(rtvH, clr, 0, nullptr);
                    dx.cmd->ClearDepthStencilView(dsvH, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                    dx.cmd->SetPipelineState(unshaded ? psoMicroTriUnshaded.Get() : psoMicroTri.Get());
                    dx.cmd->IASetVertexBuffers(0, 1, &mVbv);
                    dx.cmd->IASetIndexBuffer(&mIbv);
                    dx.cmd->DrawIndexedInstanced(nTris * 3u, 1, 0, 0, 0);
                    if (!unshaded) {
                        dx.cmd->SetPipelineState(psoMicroSky.Get());
                        dx.cmd->DrawInstanced(3u, 1, 0, 0);
                    }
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

            auto execAtomic64 = [&](int nFrames, bool recordStats, std::vector<double>* outClr, std::vector<double>* outSpl, std::vector<double>* outRes, std::vector<double>* outTot) {
                CrossoverCB cbA = cb;
                cbA.passCfg[2] = recordStats ? 1u : 0u;
                dx.resetCmd();
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
                auto cbAddr = dx.allocCB(cbA);
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

                for (int f = 0; f < nFrames; f++) {
                    uint32_t qb = static_cast<uint32_t>(f) * 4u;
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 0);

                    dx.cmd->SetPipelineState(psoMicroA64Clear.Get());
                    dx.cmd->Dispatch((totalPx + 63u) / 64u, 1, 1);
                    dx.uavBarrier(rt.visBuf.Get());
                    dx.uavBarrier(visCountBuf.Get());
                    dx.uavBarrier(statsBuf.Get());
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 1);

                    dx.cmd->SetPipelineState(psoMicroA64Splat.Get());
                    dx.cmd->Dispatch((nPkts + 63u) / 64u, 1, 1);
                    dx.uavBarrier(statsBuf.Get());
                    dx.uavBarrier(rt.visBuf.Get());
                    dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                    dx.cmd->SetPipelineState(psoMicroA64PrepInd.Get());
                    dx.cmd->Dispatch(1, 1, 1);
                    dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                    dx.cmd->SetPipelineState(psoMicroA64Large.Get());
                    dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 32, nullptr, 0);

                    dx.transition(statsBuf.Get(),       D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(largePktIdsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(rt.visBuf.Get(),      D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 2);

                    dx.cmd->SetPipelineState(psoMicroA64Resolve.Get());
                    dx.cmd->Dispatch((rt.W + 7u) / 8u, (rt.H + 7u) / 8u, 1);
                    dx.transition(rt.visBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.uavBarrier(rt.outColor.Get());
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 3);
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

            auto execTileOrHybrid = [&](int nFrames, bool isHybrid, std::vector<double>* outSB, std::vector<double>* outRes, std::vector<double>* outTot) {
                CrossoverCB cbT = cb;
                cbT.passCfg[3] = isHybrid ? 1u : 0u;
                dx.resetCmd();
                dx.cmd->SetComputeRootSignature(dx.rootSig.Get());
                dx.cmd->SetComputeRootDescriptorTable(1, dx.srvGpu(srvTbl));
                dx.cmd->SetComputeRootDescriptorTable(2, dx.srvGpu(uavTbl));
                auto cbAddr = dx.allocCB(cbT);
                dx.cmd->SetComputeRootConstantBufferView(0, cbAddr);

                for (int f = 0; f < nFrames; f++) {
                    uint32_t qb = static_cast<uint32_t>(f) * 3u;
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 0);

                    if (isHybrid) {
                        dx.cmd->SetPipelineState(psoMicroHybClear.Get());
                        dx.cmd->Dispatch((clearHybMax + 63u) / 64u, 1, 1);
                        dx.uavBarrier(rt.visBuf.Get());
                    } else {
                        dx.cmd->SetPipelineState(psoMicroTileClear.Get());
                        dx.cmd->Dispatch((totalTileSlots + 63u) / 64u, 1, 1);
                    }
                    dx.uavBarrier(tileCountsBuf.Get());
                    dx.uavBarrier(visCountBuf.Get());

                    dx.cmd->SetPipelineState(isHybrid ? psoMicroHybProjSpl.Get() : psoMicroTileProj.Get());
                    dx.cmd->Dispatch((nPkts + 63u) / 64u, 1, 1);
                    dx.uavBarrier(tileCountsBuf.Get());
                    dx.transition(projBoundsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(visCountBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                    dx.cmd->SetPipelineState(psoMicroPrepBinInd.Get());
                    dx.cmd->Dispatch(1, 1, 1);
                    dx.uavBarrier(statsBuf.Get());

                    dx.cmd->SetPipelineState(psoMicroScanBlock.Get());
                    dx.cmd->Dispatch(scanBlocks, 1, 1);
                    dx.uavBarrier(blockSumsBuf.Get());
                    dx.uavBarrier(tileOffsetsBuf.Get());
                    dx.uavBarrier(tileCursorsBuf.Get());

                    dx.cmd->SetPipelineState(psoMicroScanTop.Get());
                    dx.cmd->Dispatch(1, 1, 1);
                    dx.uavBarrier(blockSumsBuf.Get());
                    dx.uavBarrier(tileOffsetsBuf.Get());
                    dx.transition(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

                    dx.cmd->SetPipelineState(psoMicroScanAdd.Get());
                    dx.cmd->Dispatch(scanBlocks, 1, 1);
                    dx.uavBarrier(tileCursorsBuf.Get());
                    dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                    dx.cmd->SetPipelineState(psoMicroTileBin.Get());
                    dx.cmd->ExecuteIndirect(dx.dispatchIndirectSig.Get(), 1, statsBuf.Get(), 32, nullptr, 0);

                    dx.transition(statsBuf.Get(),    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(tilePktsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    dx.transition(rt.visBuf.Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 1);

                    dx.cmd->SetPipelineState(psoMicroTileRes.Get());
                    dx.cmd->Dispatch(cb.dims[2], cb.dims[3], 1);
                    dx.uavBarrier(rt.outColor.Get());

                    dx.transition(rt.visBuf.Get(),      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(tilePktsBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(tileOffsetsBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(projBoundsBuf.Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    dx.transition(visCountBuf.Get(),    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    if (outTot) dx.cmd->EndQuery(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qb + 2);
                }
                if (outTot) dx.cmd->ResolveQueryData(dx.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nFrames * 3, dx.tsReadback.Get(), 0);
                dx.execAndWait();
                if (outTot) {
                    std::vector<uint64_t> ticks; dx.readTimestamps(nFrames * 3, ticks);
                    for (int f = 0; f < nFrames; f++) {
                        double b = dx.ticksToMs(ticks[f * 3 + 0], ticks[f * 3 + 1]);
                        double r = dx.ticksToMs(ticks[f * 3 + 1], ticks[f * 3 + 2]);
                        outSB->push_back(b); outRes->push_back(r); outTot->push_back(b + r);
                    }
                }
            };

            // Read exact primitive-size histogram
            execAtomic64(1, true, nullptr, nullptr, nullptr, nullptr);
            uint32_t stCpu[12] = {};
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stCpu, sizeof(stCpu));
            row.visPkts = stCpu[0]; row.subPx = stCpu[1]; row.tiny2x2 = stCpu[2]; row.medPkts = stCpu[3]; row.largePkts = stCpu[4];
            double invVis = 100.0 / std::max<double>(1.0, static_cast<double>(row.visPkts));
            row.subPxPct   = row.subPx * invVis;
            row.tiny2x2Pct = row.tiny2x2 * invVis;
            row.medPct     = row.medPkts * invVis;
            row.largePct   = row.largePkts * invVis;

            execTileOrHybrid(1, true, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stCpu, sizeof(stCpu));
            row.hybTileRefs = stCpu[5];

            execTileOrHybrid(1, false, nullptr, nullptr, nullptr);
            dx.readbackBuffer(statsBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, stCpu, sizeof(stCpu));
            row.pureTileRefs = stCpu[5];
            if (row.pureTileRefs >= MAX_MICRO_TILE_REFS) {
                fprintf(stderr, "WARNING: pureTileRefs (%u) hit MAX_MICRO_TILE_REFS (%u)!\n", row.pureTileRefs, MAX_MICRO_TILE_REFS);
            }

            // Re-lock RTX 5080 to full P0 boost clock (>=260 ms sustained GPU load AFTER CPU mesh build & readbacks!)
            {
                auto tWarm0 = std::chrono::steady_clock::now();
                while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tWarm0).count() < 260.0) {
                    execHwTri(40, nullptr, false);
                    execAtomic64(40, false, nullptr, nullptr, nullptr, nullptr);
                    execTileOrHybrid(20, false, nullptr, nullptr, nullptr);
                }
            }

            // 3 interleaved rounds x 40 frames each (disable stats atomics during timing for clean zero-overhead measurement)
            std::vector<double> hwR[3], hwUnR[3], aClrR[3], aSplR[3], aResR[3], aTotR[3], hSBR[3], hResR[3], hTotR[3], tBinR[3], tResR[3], tTotR[3];
            for (int r = 0; r < 3; r++) {
                execHwTri(40, &hwR[r], false);
                execHwTri(40, &hwUnR[r], true);
                execAtomic64(40, false, &aClrR[r], &aSplR[r], &aResR[r], &aTotR[r]);
                execTileOrHybrid(40, true,  &hSBR[r], &hResR[r], &hTotR[r]);
                execTileOrHybrid(40, false, &tBinR[r], &tResR[r], &tTotR[r]);
            }

            row.hwTri         = summarizeRounds(hwR);
            row.hwTriUnshaded = summarizeRounds(hwUnR);
            row.a64Clear      = summarizeRounds(aClrR);
            row.a64Splat      = summarizeRounds(aSplR);
            row.a64Resolve    = summarizeRounds(aResR);
            row.a64Total      = summarizeRounds(aTotR);
            row.hybSplatBin   = summarizeRounds(hSBR);
            row.hybResolve    = summarizeRounds(hResR);
            row.hybTotal      = summarizeRounds(hTotR);
            row.tileBin       = summarizeRounds(tBinR);
            row.tileResolve   = summarizeRounds(tResR);
            row.tileTotal     = summarizeRounds(tTotR);

            printf("    [%ux%u] sub<=1px=%.1f%% tiny2x2=%.1f%% med=%.1f%% lrg=%.1f%% | hw_tri=%.3f (unsh=%.3f) | atomic64=%.3f (clr=%.3f spl=%.3f res=%.3f) | hybrid=%.3f | tile=%.3f ms\n",
                   rt.W, rt.H, row.subPxPct, row.tiny2x2Pct, row.medPct, row.largePct,
                   row.hwTri.median, row.hwTriUnshaded.median,
                   row.a64Total.median, row.a64Clear.median, row.a64Splat.median, row.a64Resolve.median,
                   row.hybTotal.median, row.tileTotal.median);

            if (doAcc) {
                std::vector<uint8_t> hwCol, hwDepRaw, aCol, aDepRaw, hCol, hDepRaw, tCol, tDepRaw;
                execHwTri(1, nullptr);
                dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hwCol);
                dx.readbackTexture2D(rt.hwDepth.Get(),  DXGI_FORMAT_R32_FLOAT,      rt.W, rt.H, 4, D3D12_RESOURCE_STATE_DEPTH_WRITE, hwDepRaw);

                execAtomic64(1, false, nullptr, nullptr, nullptr, nullptr);
                dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, aCol);
                dx.readbackTexture2D(rt.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, aDepRaw);

                execTileOrHybrid(1, true, nullptr, nullptr, nullptr);
                dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hCol);
                dx.readbackTexture2D(rt.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, hDepRaw);

                execTileOrHybrid(1, false, nullptr, nullptr, nullptr);
                dx.readbackTexture2D(rt.outColor.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tCol);
                dx.readbackTexture2D(rt.outDepth.Get(), DXGI_FORMAT_R32_FLOAT,      rt.W, rt.H, 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, tDepRaw);

                if (savePng4M) {
                    writePngWic(baseDir + "render_micro_4m_tri.png", rt.W, rt.H, hwCol);
                    writePngWic(baseDir + "render_micro_4m_atomic64.png", rt.W, rt.H, aCol);
                    printf("    Saved render_micro_4m_tri.png & render_micro_4m_atomic64.png (%ux%u)\n", rt.W, rt.H);
                }

                const float* hwZ = reinterpret_cast<const float*>(hwDepRaw.data());
                float nearP = cb.camUp_near[3], farP = cb.camFwd_far[3];
                auto evalAcc = [&](const std::vector<uint8_t>& col, const std::vector<uint8_t>& depRaw) -> T3Accuracy {
                    const float* tArr = reinterpret_cast<const float*>(depRaw.data());
                    uint64_t hwHits = 0, holes = 0, mutHits = 0;
                    double dSq = 0.0, rgbSq = 0.0;
                    std::vector<float> absE; absE.reserve(totalPx);
                    for (uint32_t y = 0; y < rt.H; y++) {
                        float ndcY = 1.0f - (y + 0.5f) / rt.H * 2.0f;
                        for (uint32_t x = 0; x < rt.W; x++) {
                            float ndcX = (x + 0.5f) / rt.W * 2.0f - 1.0f;
                            size_t idx = static_cast<size_t>(y) * rt.W + x;
                            float dz = hwZ[idx];
                            bool hwHit = (dz < 0.99999f);
                            bool pHit = (tArr[idx] < farP - 0.5f);
                            if (hwHit) {
                                hwHits++;
                                if (!pHit) holes++;
                                else {
                                    float vz = (nearP * farP) / std::max(farP - dz * (farP - nearP), 1e-5f);
                                    float rx = ndcX * cb.camPos_tanX[3];
                                    float ry = ndcY * cb.camRight_tanY[3];
                                    float hwT = vz * std::sqrt(1.0f + rx * rx + ry * ry);
                                    double diff = static_cast<double>(tArr[idx]) - static_cast<double>(hwT);
                                    dSq += diff * diff;
                                    absE.push_back(static_cast<float>(std::fabs(diff)));
                                    mutHits++;
                                }
                            }
                            for (int c = 0; c < 3; c++) {
                                double d = (col[idx * 4 + c] - hwCol[idx * 4 + c]) / 255.0;
                                rgbSq += d * d;
                            }
                        }
                    }
                    T3Accuracy a{};
                    a.valid = true;
                    a.depthRmsM = std::sqrt(dSq / std::max<uint64_t>(1, mutHits));
                    if (!absE.empty()) { std::sort(absE.begin(), absE.end()); a.depthMedMm = absE[absE.size() / 2] * 1000.0; }
                    a.holePct = 100.0 * static_cast<double>(holes) / std::max<uint64_t>(1, hwHits);
                    a.rgbRmseAll = std::sqrt(rgbSq / std::max<uint64_t>(1, static_cast<uint64_t>(totalPx) * 3u));
                    a.psnrAll = (a.rgbRmseAll > 1e-9) ? (20.0 * std::log10(1.0 / a.rgbRmseAll)) : 99.0;
                    return a;
                };
                row.accA64  = evalAcc(aCol, aDepRaw);
                row.accHyb  = evalAcc(hCol, hDepRaw);
                row.accTile = evalAcc(tCol, tDepRaw);
                printf("    [Acc %u %ux%u] atomic64: rgbRMSE=%.4f (%.2f dB) depthMed=%.2f mm hole=%.4f%% | hybrid: rgbRMSE=%.4f depthMed=%.2f mm hole=%.4f%%\n",
                       targetN, rt.W, rt.H, row.accA64.rgbRmseAll, row.accA64.psnrAll, row.accA64.depthMedMm, row.accA64.holePct,
                       row.accHyb.rgbRmseAll, row.accHyb.depthMedMm, row.accHyb.holePct);
            }

            t3Rows.push_back(row);
        };

        bool doAcc = (targetN == 1000000u || targetN == 4000000u);
        bool save4M = (targetN == 4000000u);
        runMicroRes(rt800,  T3_800_SRV,  T3_800_UAV,  doAcc, save4M);
        runMicroRes(rt1080, T3_1080_SRV, T3_1080_UAV, doAcc, false);
    }

    // Compute Test 3 crossovers N* for 1280x800 and 1920x1080
    auto calcT3Cross = [&](uint32_t W, double& nA64vsHw, double& nA64TotVsHwUnsh, double& nA64VisVsHwUnsh, double& nHybvsHw, double& nA64vsTile) {
        std::vector<double> ns, hwV, hwUnV, a64V, a64VisV, hybV, tileV;
        for (const auto& r : t3Rows) {
            if (r.W != W) continue;
            ns.push_back(static_cast<double>(r.actualTris));
            hwV.push_back(r.hwTri.median);
            hwUnV.push_back(r.hwTriUnshaded.median);
            a64V.push_back(r.a64Total.median);
            a64VisV.push_back(r.a64Clear.median + r.a64Splat.median);
            hybV.push_back(r.hybTotal.median);
            tileV.push_back(r.tileTotal.median);
        }
        nA64vsHw        = findCrossoverX(ns, a64V,    hwV);
        nA64TotVsHwUnsh = findCrossoverX(ns, a64V,    hwUnV);
        nA64VisVsHwUnsh = findCrossoverX(ns, a64VisV, hwUnV);
        nHybvsHw        = findCrossoverX(ns, hybV,    hwV);
        nA64vsTile      = findCrossoverX(ns, a64V,    tileV);
    };
    double n800A64Hw = -1, n800A64TotHwUn = -1, n800A64VisHwUn = -1, n800HybHw = -1, n800A64Tile = -1;
    double n1080A64Hw = -1, n1080A64TotHwUn = -1, n1080A64VisHwUn = -1, n1080HybHw = -1, n1080A64Tile = -1;
    calcT3Cross(1280, n800A64Hw,  n800A64TotHwUn,  n800A64VisHwUn,  n800HybHw,  n800A64Tile);
    calcT3Cross(1920, n1080A64Hw, n1080A64TotHwUn, n1080A64VisHwUn, n1080HybHw, n1080A64Tile);
    printf("\n  >> Test 3 Hard-Disc Splatting Crossovers N* (negative = no crossover up to 4M; neither side uses mesh shaders, cluster culling, or LoD):\n");
    printf("     1280x800:  atomic64<=hw_tri: %.0f | atomic64<=hw_unsh: %.0f (visOnly<=hw_unsh: %.0f) | hybrid<=hw_tri: %.0f | atomic64<=tile: %.0f\n",
           n800A64Hw, n800A64TotHwUn, n800A64VisHwUn, n800HybHw, n800A64Tile);
    printf("     1920x1080: atomic64<=hw_tri: %.0f | atomic64<=hw_unsh: %.0f (visOnly<=hw_unsh: %.0f) | hybrid<=hw_tri: %.0f | atomic64<=tile: %.0f\n",
           n1080A64Hw, n1080A64TotHwUn, n1080A64VisHwUn, n1080HybHw, n1080A64Tile);

    // ============================================================ Write Verbatim RESULTS.json
    auto writeStatsJson = [](std::ofstream& j, const StatsSummary& s) {
        j << "{\"medianMs\":" << std::fixed << std::setprecision(5) << s.median
          << ",\"meanMs\":" << s.mean
          << ",\"p10Ms\":" << s.p10
          << ",\"p90Ms\":" << s.p90
          << ",\"roundSpreadMs\":" << s.roundSpread
          << ",\"roundMediansMs\":[" << s.roundMed[0] << "," << s.roundMed[1] << "," << s.roundMed[2] << "]}";
    };
    auto writeNullableDouble = [](std::ofstream& j, double v) {
        if (v < 0.0) j << "null";
        else j << std::fixed << std::setprecision(3) << v;
    };

    std::ofstream j(baseDir + "RESULTS.json");
    j << std::fixed << std::setprecision(5);
    j << "{\n";
    j << "  \"hardware\": {\n";
    j << "    \"gpu\": \"" << dx.gpuName << "\",\n";
    j << "    \"dedicatedVideoMemoryBytes\": " << dx.adapterDesc.DedicatedVideoMemory << ",\n";
    j << "    \"timestampFreqHz\": " << dx.tsFreq << ",\n";
    j << "    \"raytracingTier11\": true,\n";
    j << "    \"shaderModel66\": true,\n";
    j << "    \"int64Atomics\": " << (dx.hasAtomicInt64 ? "true" : "false") << ",\n";
    j << "    \"waveLaneCountMin\": " << dx.waveLaneMin << "\n";
    j << "  },\n";

    // Test 1 JSON
    j << "  \"test1_chunked_dxr_crossover\": {\n";
    j << "    \"gridDim\": [8, 2, 4],\n";
    j << "    \"nonEmptyChunks\": " << N_CHUNKS << ",\n";
    j << "    \"totalTriangles\": " << sc.nT << ",\n";
    j << "    \"evalSurfels\": " << NK << ",\n";
    j << "    \"vramBytes\": {\n";
    j << "      \"monoBlasFastTrace\": " << monoBlasFT.blasBytes << ",\n";
    j << "      \"monoTlas\": " << monoTlasFT.tlasBytes << ",\n";
    j << "      \"fixedOpeningsBlasFastTraceAllNonOpaque\": " << sponzaAllNonOpaqueBlas.blasBytes << ",\n";
    j << "      \"fixedOpeningsTlas1Inst\": " << fixedOpeningsTlas.tlasBytes << ",\n";
    j << "      \"chunkedBlasFastTrace\": " << totalChunkFTBytes << ",\n";
    j << "      \"chunkedBlasFastBuild\": " << totalChunkFBBytes << ",\n";
    j << "      \"chunkedBlasAllowUpdate\": " << totalChunkUpdBytes << ",\n";
    j << "      \"chunkedTlas\": " << chunkTlasFT.tlasBytes << ",\n";
    j << "      \"chunkedScratchPoolFastBuild\": " << scratchPoolFBBytes << ",\n";
    j << "      \"bitSurfelTotal\": " << bitBaseVramBytes << "\n";
    j << "    },\n";
    j << "    \"staticComparison\": {\n";
    j << "      \"monoDxrTrace8\": "; writeStatsJson(j, mono8S); j << ",\n";
    j << "      \"chunkedDxrTrace8\": "; writeStatsJson(j, chunk8S); j << ",\n";
    j << "      \"chunkedDxrFbTrace8\": "; writeStatsJson(j, chunkFb8S); j << ",\n";
    j << "      \"chunkedDxrUpdTrace8\": "; writeStatsJson(j, chunkUpd8S); j << ",\n";
    j << "      \"chunkTraceSlowdown8x\": " << (chunk8S.median / mono8S.median) << ",\n";
    j << "      \"chunkFbTraceSlowdown8x\": " << (chunkFb8S.median / mono8S.median) << ",\n";
    j << "      \"monoDxrTrace32\": "; writeStatsJson(j, mono32S); j << ",\n";
    j << "      \"chunkedDxrTrace32\": "; writeStatsJson(j, chunk32S); j << ",\n";
    j << "      \"chunkedDxrFbTrace32\": "; writeStatsJson(j, chunkFb32S); j << ",\n";
    j << "      \"chunkedDxrUpdTrace32\": "; writeStatsJson(j, chunkUpd32S); j << ",\n";
    j << "      \"chunkTraceSlowdown32x\": " << (chunk32S.median / mono32S.median) << ",\n";
    j << "      \"chunkFbTraceSlowdown32x\": " << (chunkFb32S.median / mono32S.median) << ",\n";
    j << "      \"probeBake\": "; writeStatsJson(j, probeBakeS); j << ",\n";
    j << "      \"fixedOpenTlas1InstRebuild\": "; writeStatsJson(j, fixedOpenTlas1InstS); j << ",\n";
    j << "      \"fixedOpenTlas25InstRebuild\": "; writeStatsJson(j, fixedOpenTlas25InstS); j << ",\n";
    j << "      \"monoDxr32RmseAll\": " << qMono32.rmseAll << ",\n";
    j << "      \"chunkedDxr32RmseAll\": " << qChunk32.rmseAll << ",\n";
    j << "      \"chunkedDxrFb32RmseAll\": " << qChunkFb32.rmseAll << ",\n";
    j << "      \"chunkedDxrUpd32RmseAll\": " << qChunkUpd32.rmseAll << ",\n";
    j << "      \"fixedOpen0Dxr32RmseAll\": " << qFixedOpen0.rmseAll << ",\n";
    j << "      \"bitSurfel32RmseAll\": " << qBit32.rmseAll << "\n";
    j << "    },\n";
    j << "    \"openingAccuracyParity\": [\n";
    for (size_t i = 0; i < t1OpenAccRows.size(); i++) {
        const auto& a = t1OpenAccRows[i];
        j << "      {\n";
        j << "        \"k\": " << a.k << ",\n";
        j << "        \"breachedEvalSurfels\": " << a.breachedSurfels << ",\n";
        j << "        \"gtShiftRmseVsStatic\": " << a.gtShiftRmseVsStatic << ",\n";
        j << "        \"gtMeanLum\": " << a.gtMeanLum << ",\n";
        j << "        \"dxrFixedOpen8RmseAll\": " << a.fixedOpen8.rmseAll << ", \"dxrFixedOpen8RelErrPct\": " << a.fixedOpen8.relAllPct << ", \"dxrFixedOpen8RmseShad\": " << a.fixedOpen8.rmseShad << ",\n";
        j << "        \"dxrFixedOpen32RmseAll\": " << a.fixedOpen32.rmseAll << ", \"dxrFixedOpen32RelErrPct\": " << a.fixedOpen32.relAllPct << ", \"dxrFixedOpen32RmseShad\": " << a.fixedOpen32.rmseShad << ",\n";
        j << "        \"bitSurfel8RmseAll\": " << a.bitSurfel8.rmseAll << ", \"bitSurfel8RelErrPct\": " << a.bitSurfel8.relAllPct << ", \"bitSurfel8RmseShad\": " << a.bitSurfel8.rmseShad << ",\n";
        j << "        \"bitSurfel32RmseAll\": " << a.bitSurfel32.rmseAll << ", \"bitSurfel32RelErrPct\": " << a.bitSurfel32.relAllPct << ", \"bitSurfel32RmseShad\": " << a.bitSurfel32.rmseShad << "\n";
        j << "      }" << (i + 1 < t1OpenAccRows.size() ? "," : "") << "\n";
    }
    j << "    ],\n";
    j << "    \"crossoversKStar\": {\n";
    j << "      \"bitVsChunkedRebuild_8rps\": ";           writeNullableDouble(j, kStarReb8); j << ",\n";
    j << "      \"bitVsChunkedRebuild_32rps\": ";          writeNullableDouble(j, kStarReb32); j << ",\n";
    j << "      \"bitVsChunkedRefit_8rps\": ";             writeNullableDouble(j, kStarRef8); j << ",\n";
    j << "      \"bitVsChunkedRefit_32rps\": ";            writeNullableDouble(j, kStarRef32); j << ",\n";
    j << "      \"bitVsFixedOpenNoTlas_8rps\": ";          writeNullableDouble(j, kStarFixedNoT8); j << ",\n";
    j << "      \"bitVsFixedOpenNoTlas_32rps\": ";         writeNullableDouble(j, kStarFixedNoT32); j << ",\n";
    j << "      \"bitVsFixedOpenWithTlas_8rps\": ";        writeNullableDouble(j, kStarFixedWithT8); j << ",\n";
    j << "      \"bitVsFixedOpenWithTlas_32rps\": ";       writeNullableDouble(j, kStarFixedWithT32); j << "\n";
    j << "    },\n";
    j << "    \"curve\": [\n";
    for (size_t i = 0; i < t1Curve.size(); i++) {
        const auto& pt = t1Curve[i];
        j << "      {\n";
        j << "        \"k\": " << pt.k << ",\n";
        j << "        \"touchedTriangles\": " << pt.touchedTris << ",\n";
        j << "        \"dxrChunkedRebuildPlusTlas\": "; writeStatsJson(j, pt.dxrRebuildPlusTlas); j << ",\n";
        j << "        \"dxrChunkedRefitPlusTlas\": "; writeStatsJson(j, pt.dxrRefitPlusTlas); j << ",\n";
        j << "        \"dxrFixedOpenTrace8\": "; writeStatsJson(j, pt.dxrFixedOpenTrace8); j << ",\n";
        j << "        \"dxrFixedOpenTrace32\": "; writeStatsJson(j, pt.dxrFixedOpenTrace32); j << ",\n";
        j << "        \"bitUpdateDynMulti\": "; writeStatsJson(j, pt.bitUpdDyn); j << ",\n";
        j << "        \"bitRelight\": "; writeStatsJson(j, pt.bitRelight); j << ",\n";
        j << "        \"bitTrace8\": "; writeStatsJson(j, pt.bitTrace8); j << ",\n";
        j << "        \"bitTrace32\": "; writeStatsJson(j, pt.bitTrace32); j << ",\n";
        j << "        \"totalPerFrameMs\": {\n";
        j << "          \"dxrRebuild8\": " << pt.dxrRebuildTotal8 << ", \"dxrRebuild32\": " << pt.dxrRebuildTotal32 << ",\n";
        j << "          \"dxrRefit8\": "   << pt.dxrRefitTotal8   << ", \"dxrRefit32\": "   << pt.dxrRefitTotal32   << ",\n";
        j << "          \"dxrFixedOpenNoTlas8\": "   << pt.dxrFixedOpenNoTlasTotal8   << ", \"dxrFixedOpenNoTlas32\": "   << pt.dxrFixedOpenNoTlasTotal32   << ",\n";
        j << "          \"dxrFixedOpenWithTlas8\": " << pt.dxrFixedOpenWithTlasTotal8 << ", \"dxrFixedOpenWithTlas32\": " << pt.dxrFixedOpenWithTlasTotal32 << ",\n";
        j << "          \"bitSurfel8\": "  << pt.bitTotal8        << ", \"bitSurfel32\": "  << pt.bitTotal32        << "\n";
        j << "        }\n";
        j << "      }" << (i + 1 < t1Curve.size() ? "," : "") << "\n";
    }
    j << "    ],\n";
    j << "    \"rayBudgetSweep\": {\n";
    j << "      \"withTlasModel\": \"25-instance FAST_BUILD TLAS rebuild (t2InstBoxTlas, conservative vs 1-instance fixedOpeningsTlas)\",\n";
    j << "      \"fixedDynamicUpdateMs\": {\n";
    j << "        \"dxrChunk1RebuildPlusTlas\": " << k1ChunkRebUpdMs << ",\n";
    j << "        \"dxrChunk1RefitPlusTlas\": " << k1ChunkRefUpdMs << ",\n";
    j << "        \"dxrMonoRebuildPlusTlas\": "; writeStatsJson(j, monoFbRebS); j << ",\n";
    j << "        \"dxrFixedOpenNoTlas\": 0.00000,\n";
    j << "        \"dxrFixedOpenTlas1InstRebuild\": "; writeStatsJson(j, fixedOpenTlas1InstS); j << ",\n";
    j << "        \"dxrFixedOpenTlas25InstRebuild\": "; writeStatsJson(j, fixedOpenTlas25InstS); j << ",\n";
    j << "        \"bitSurfelK1UpdatePlusRelight\": " << k1BitUpdMs << ",\n";
    j << "        \"bitSurfelK8UpdatePlusRelight\": " << k8BitUpdMs << ",\n";
    j << "        \"probeBake\": " << probeBakeS.median << "\n";
    j << "      },\n";
    j << "      \"verificationAt1867kRays\": {\n";
    j << "        \"chunksChecked\": " << (NK * 8u) << ",\n";
    j << "        \"dxrBadChunks\": " << sweepVerifyBadDxr << ",\n";
    j << "        \"dxrMeanLum\": " << sweepVerifyMeanLumDxr << ",\n";
    j << "        \"dxrFixedOpen1BadChunks\": " << sweepVerifyBadFo1 << ",\n";
    j << "        \"dxrFixedOpen1MeanLum\": " << sweepVerifyMeanLumFo1 << ",\n";
    j << "        \"dxrFixedOpen8BadChunks\": " << sweepVerifyBadFo8 << ",\n";
    j << "        \"dxrFixedOpen8MeanLum\": " << sweepVerifyMeanLumFo8 << ",\n";
    j << "        \"bitSurfelBadChunks\": " << sweepVerifyBadBit << ",\n";
    j << "        \"bitSurfelMeanLum\": " << sweepVerifyMeanLumBit << "\n";
    j << "      },\n";
    j << "      \"breakEvenRayCountRStar\": {\n";
    j << "        \"dxrChunk1RefitVsBitSurfel\": "; writeNullableDouble(j, rStarVsChunk1Refit); j << ",\n";
    j << "        \"dxrChunk1RebuildVsBitSurfel\": "; writeNullableDouble(j, rStarVsChunk1Rebuild); j << ",\n";
    j << "        \"dxrMonoRebuildVsBitSurfel\": "; writeNullableDouble(j, rStarVsMonoRebuild); j << ",\n";
    j << "        \"dxrFixedOpen1NoTlasVsBitSurfel\": "; writeNullableDouble(j, rStarVsFo1NoT); j << ",\n";
    j << "        \"dxrFixedOpen1NoTlasStatus\": \"" << stFo1NoT << "\",\n";
    j << "        \"dxrFixedOpen1WithTlasVsBitSurfel\": "; writeNullableDouble(j, rStarVsFo1WT); j << ",\n";
    j << "        \"dxrFixedOpen1WithTlasStatus\": \"" << stFo1WT << "\",\n";
    j << "        \"dxrFixedOpen8NoTlasVsBitSurfel\": "; writeNullableDouble(j, rStarVsFo8NoT); j << ",\n";
    j << "        \"dxrFixedOpen8NoTlasStatus\": \"" << stFo8NoT << "\",\n";
    j << "        \"dxrFixedOpen8WithTlasVsBitSurfel\": "; writeNullableDouble(j, rStarVsFo8WT); j << ",\n";
    j << "        \"dxrFixedOpen8WithTlasStatus\": \"" << stFo8WT << "\",\n";
    j << "        \"dxrFixedOpen8NoTlasVsBitSurfelK8\": "; writeNullableDouble(j, rStarVsFo8NoTK8); j << ",\n";
    j << "        \"dxrFixedOpen8NoTlasK8Status\": \"" << stFo8NoTK8 << "\",\n";
    j << "        \"dxrFixedOpen8WithTlasVsBitSurfelK8\": "; writeNullableDouble(j, rStarVsFo8WTK8); j << ",\n";
    j << "        \"dxrFixedOpen8WithTlasK8Status\": \"" << stFo8WTK8 << "\"\n";
    j << "      },\n";
    j << "      \"points\": [\n";
    for (size_t ri = 0; ri < raySweep.size(); ri++) {
        const auto& rp = raySweep[ri];
        j << "        {\n";
        j << "          \"raysPerSurfel\": " << rp.raysPerSurfel << ",\n";
        j << "          \"totalRays\": " << rp.totalRays << ",\n";
        j << "          \"totalGroups\": " << rp.totalGroups << ",\n";
        j << "          \"dispatch2D\": [" << rp.dispatchX << "," << rp.dispatchY << "],\n";
        j << "          \"traceMs\": {\n";
        j << "            \"dxr_static\": "; writeStatsJson(j, rp.dxrStaticTrace); j << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_1\": "; writeStatsJson(j, rp.dxrFixedOpen1Trace); j << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_8\": "; writeStatsJson(j, rp.dxrFixedOpen8Trace); j << ",\n";
        j << "            \"dxr_chunk1_rebuild\": "; writeStatsJson(j, rp.dxrChunk1RebTrace); j << ",\n";
        j << "            \"dxr_chunk1_refit\": "; writeStatsJson(j, rp.dxrChunk1RefTrace); j << ",\n";
        j << "            \"dxr_mono_rebuild\": "; writeStatsJson(j, rp.dxrMonoRebTrace); j << ",\n";
        j << "            \"bit_surfel_u32\": "; writeStatsJson(j, rp.bitSurfelTrace); j << "\n";
        j << "          },\n";
        j << "          \"dynamicTotalMs\": {\n";
        j << "            \"dxr_static\": " << rp.dxrStaticTotal << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_1_noTlas\": " << rp.dxrFixedOpen1NoTlasTotal << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_1_withTlas\": " << rp.dxrFixedOpen1WithTlasTotal << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_8_noTlas\": " << rp.dxrFixedOpen8NoTlasTotal << ",\n";
        j << "            \"dxr_fixed_bldg_per_hit_openings_8_withTlas\": " << rp.dxrFixedOpen8WithTlasTotal << ",\n";
        j << "            \"dxr_chunk1_rebuild\": " << rp.dxrChunk1RebTotal << ",\n";
        j << "            \"dxr_chunk1_refit\": " << rp.dxrChunk1RefTotal << ",\n";
        j << "            \"dxr_mono_rebuild\": " << rp.dxrMonoRebTotal << ",\n";
        j << "            \"bit_surfel_u32\": " << rp.bitSurfelTotal << ",\n";
        j << "            \"bit_surfel_u32_k8\": " << rp.bitSurfelK8Total << "\n";
        j << "          }\n";
        j << "        }" << (ri + 1 < raySweep.size() ? "," : "") << "\n";
    }
    j << "      ]\n";
    j << "    }\n";
    j << "  },\n";

    // Test 1.5 JSON (Bent & Shattered Non-Analytic Geometry)
    j << "  \"test1_bent_shattered\": {\n";
    j << "    \"notes\": \"Real GPU non-rigid bend wave (topology-preserving, refit valid) and exploding/tumbling 4-tri shards (wild AABB inflation degrading refit / forcing FAST_BUILD rebuild), vs real GPU conservative dominant-axis triangle re-voxelization into the 96 KB 128x64x96 bitfield + dynamic voxel radiance cache (zero analytic shortcuts, zero shadow-map re-renders).\",\n";
    j << "    \"probeBakeMs\": " << probeBakeS.median << ",\n";
    j << "    \"rows\": [\n";
    for (size_t ri = 0; ri < t15Rows.size(); ri++) {
        const auto& r = t15Rows[ri];
        j << "      {\n";
        j << "        \"mode\": \"" << r.mode << "\",\n";
        j << "        \"k\": " << r.k << ",\n";
        j << "        \"touchedTriangles\": " << r.touchedTris << ",\n";
        j << "        \"chunkIds\": [";
        for (size_t ci = 0; ci < r.chunkIds.size(); ci++) {
            j << r.chunkIds[ci] << (ci + 1 < r.chunkIds.size() ? "," : "");
        }
        j << "],\n";
        j << "        \"activeDynBricks\": " << r.activeDynBricks << ",\n";
        j << "        \"largeTiles\": " << r.largeTiles << ",\n";
        j << "        \"maxLargeTiles\": " << MAX_LARGE_TILES << ",\n";
        j << "        \"untouchedEvalSurfels\": " << r.untouchedEvalSurfels << ",\n";
        j << "        \"scoredEvalSurfels\": " << r.scoredEvalSurfels << ",\n";
        j << "        \"scoredShadowedSurfels\": " << r.scoredShadowedSurfels << ",\n";
        j << "        \"gtShiftVsStaticRms\": " << r.gtShiftVsStaticRms << ",\n";
        j << "        \"gtMeanLum\": " << r.gtMeanLum << ",\n";
        j << "        \"timingsMs\": {\n";
        j << "          \"deform\": "; writeStatsJson(j, r.deform); j << ",\n";
        j << "          \"dxrRebuildAs\": "; writeStatsJson(j, r.dxrRebAs); j << ",\n";
        j << "          \"dxrRebuildTrace8\": "; writeStatsJson(j, r.dxrRebTrace8); j << ",\n";
        j << "          \"dxrRebuildTrace32\": "; writeStatsJson(j, r.dxrRebTrace32); j << ",\n";
        j << "          \"dxrRefitAs\": "; writeStatsJson(j, r.dxrRefAs); j << ",\n";
        j << "          \"dxrRefitTrace8\": "; writeStatsJson(j, r.dxrRefTrace8); j << ",\n";
        j << "          \"dxrRefitTrace32\": "; writeStatsJson(j, r.dxrRefTrace32); j << ",\n";
        j << "          \"bitVoxelize\": "; writeStatsJson(j, r.bitVoxelize); j << ",\n";
        j << "          \"bitRelight\": "; writeStatsJson(j, r.bitRelight); j << ",\n";
        j << "          \"bitTrace8\": "; writeStatsJson(j, r.bitTrace8); j << ",\n";
        j << "          \"bitTrace32\": "; writeStatsJson(j, r.bitTrace32); j << "\n";
        j << "        },\n";
        j << "        \"totalPerFrameMs\": {\n";
        j << "          \"dxrRebuild8\": " << r.dxrRebTotal8 << ", \"dxrRebuild32\": " << r.dxrRebTotal32 << ",\n";
        j << "          \"dxrRefit8\": "   << r.dxrRefTotal8 << ", \"dxrRefit32\": "   << r.dxrRefTotal32 << ",\n";
        j << "          \"bitSurfelVox8\": " << r.bitTotal8  << ", \"bitSurfelVox32\": " << r.bitTotal32 << "\n";
        j << "        },\n";
        j << "        \"accuracyVsBentShatteredPtGt512\": {\n";
        j << "          \"dxrRebuild8\":  {\"rmseAll\":" << r.qDxrReb8.rmseAll   << ",\"relAllPct\":" << r.qDxrReb8.relAllPct   << ",\"rmseShad\":" << r.qDxrReb8.rmseShad   << ",\"relShadPct\":" << r.qDxrReb8.relShadPct   << "},\n";
        j << "          \"dxrRebuild32\": {\"rmseAll\":" << r.qDxrReb32.rmseAll  << ",\"relAllPct\":" << r.qDxrReb32.relAllPct  << ",\"rmseShad\":" << r.qDxrReb32.rmseShad  << ",\"relShadPct\":" << r.qDxrReb32.relShadPct  << "},\n";
        j << "          \"dxrRefit8\":    {\"rmseAll\":" << r.qDxrRef8.rmseAll   << ",\"relAllPct\":" << r.qDxrRef8.relAllPct   << ",\"rmseShad\":" << r.qDxrRef8.rmseShad   << ",\"relShadPct\":" << r.qDxrRef8.relShadPct   << "},\n";
        j << "          \"dxrRefit32\":   {\"rmseAll\":" << r.qDxrRef32.rmseAll  << ",\"relAllPct\":" << r.qDxrRef32.relAllPct  << ",\"rmseShad\":" << r.qDxrRef32.rmseShad  << ",\"relShadPct\":" << r.qDxrRef32.relShadPct  << "},\n";
        j << "          \"bitSurfelVox8\":  {\"rmseAll\":" << r.qBitVox8.rmseAll   << ",\"relAllPct\":" << r.qBitVox8.relAllPct   << ",\"rmseShad\":" << r.qBitVox8.rmseShad   << ",\"relShadPct\":" << r.qBitVox8.relShadPct   << "},\n";
        j << "          \"bitSurfelVox32\": {\"rmseAll\":" << r.qBitVox32.rmseAll  << ",\"relAllPct\":" << r.qBitVox32.relAllPct  << ",\"rmseShad\":" << r.qBitVox32.rmseShad  << ",\"relShadPct\":" << r.qBitVox32.relShadPct  << "},\n";
        j << "          \"bitSurfelStaticStale8\":  {\"rmseAll\":" << r.qBitStale8.rmseAll  << ",\"relAllPct\":" << r.qBitStale8.relAllPct  << ",\"rmseShad\":" << r.qBitStale8.rmseShad  << ",\"relShadPct\":" << r.qBitStale8.relShadPct  << "},\n";
        j << "          \"bitSurfelStaticStale32\": {\"rmseAll\":" << r.qBitStale32.rmseAll << ",\"relAllPct\":" << r.qBitStale32.relAllPct << ",\"rmseShad\":" << r.qBitStale32.rmseShad << ",\"relShadPct\":" << r.qBitStale32.relShadPct << "}\n";
        j << "        }\n";
        j << "      }" << (ri + 1 < t15Rows.size() ? "," : "") << "\n";
    }
    j << "    ],\n";
    j << "    \"rayBudgetSweeps\": [\n";
    for (size_t si = 0; si < t15Sweeps.size(); si++) {
        const auto& sw = t15Sweeps[si];
        j << "      {\n";
        j << "        \"mode\": \"" << sw.mode << "\",\n";
        j << "        \"k\": " << sw.k << ",\n";
        j << "        \"touchedTriangles\": " << sw.touchedTris << ",\n";
        j << "        \"fixedFloorMs\": {\n";
        j << "          \"deform\": " << sw.deformMs << ",\n";
        j << "          \"dxrRebuildAs\": " << sw.dxrRebAsMs << ",\n";
        j << "          \"dxrRefitAs\": " << sw.dxrRefAsMs << ",\n";
        j << "          \"bitVoxelizePlusRelight\": " << sw.bitVoxPlusRelightMs << ",\n";
        j << "          \"probeBake\": " << sw.probeBakeMs << "\n";
        j << "        },\n";
        j << "        \"breakEvenRayCountRStar\": {\n";
        j << "          \"dxrRefitVsBitVox\": "; writeNullableDouble(j, sw.rStarVsRefit); j << ",\n";
        j << "          \"dxrRefitStatus\": \"" << sw.statusVsRefit << "\",\n";
        j << "          \"dxrRebuildVsBitVox\": "; writeNullableDouble(j, sw.rStarVsRebuild); j << ",\n";
        j << "          \"dxrRebuildStatus\": \"" << sw.statusVsRebuild << "\"\n";
        j << "        },\n";
        j << "        \"points\": [\n";
        for (size_t pi = 0; pi < sw.points.size(); pi++) {
            const auto& sp = sw.points[pi];
            j << "          {\n";
            j << "            \"raysPerSurfel\": " << sp.raysPerSurfel << ",\n";
            j << "            \"totalRays\": " << sp.totalRays << ",\n";
            j << "            \"dispatch2D\": [" << sp.dispatchX << "," << sp.dispatchY << "],\n";
            j << "            \"traceMs\": {\n";
            j << "              \"dxr_chunk_rebuild\": "; writeStatsJson(j, sp.dxrRebTrace); j << ",\n";
            j << "              \"dxr_chunk_refit\": "; writeStatsJson(j, sp.dxrRefTrace); j << ",\n";
            j << "              \"bit_surfel_vox_update\": "; writeStatsJson(j, sp.bitVoxTrace); j << "\n";
            j << "            },\n";
            j << "            \"dynamicTotalMs\": {\n";
            j << "              \"dxr_chunk_rebuild\": " << sp.dxrRebTotalMs << ",\n";
            j << "              \"dxr_chunk_refit\": " << sp.dxrRefTotalMs << ",\n";
            j << "              \"bit_surfel_vox_update\": " << sp.bitVoxTotalMs << "\n";
            j << "            }\n";
            j << "          }" << (pi + 1 < sw.points.size() ? "," : "") << "\n";
        }
        j << "        ]\n";
        j << "      }" << (si + 1 < t15Sweeps.size() ? "," : "") << "\n";
    }
    j << "    ]\n";
    j << "  },\n";

    // Test 2 JSON
    j << "  \"test2_hybrid_dxr1_bitmb\": {\n";
    j << "    \"dynamicObjectsTotal\": " << (DynamicMatterSet::N_BOXES + DynamicMatterSet::N_BREACHES) << ",\n";
    j << "    \"dynamicBoxes\": " << DynamicMatterSet::N_BOXES << ",\n";
    j << "    \"dynamicBreaches\": " << DynamicMatterSet::N_BREACHES << ",\n";
    j << "    \"breachTouchedChunks\": " << carvedChunked.touchedChunkIds.size() << ",\n";
    j << "    \"carvedTlasInstances\": " << (N_CARVED_CHUNKS + 1u) << ",\n";
    j << "    \"instancedBoxTlasInstances\": " << (1u + DynamicMatterSet::N_BOXES) << ",\n";
    j << "    \"ptGt512SppDynamicMs\": " << dynGtMs << ",\n";
    j << "    \"shadowedInteriorSurfels\": " << nDynShad << ",\n";
    j << "    \"vramBytes\": {\n";
    j << "      \"dxrFullDynamicIncrementalAsAndScratch\": " << t2DxrChunkedAsScratchBytes << ",\n";
    j << "      \"dxrFullDynamicSharedGeomAndTris\": " << t2CarvedGeomBytes << ",\n";
    j << "      \"dxrFullDynamicTotal\": " << t2DxrVramBytes << ",\n";
    j << "      \"dxrDynamicScratchPool\": " << t2DxrScratchBytes << ",\n";
    j << "      \"dxrFixedBldgBoxBlasIncrementalAsAndScratch\": " << t2FixedBoxBlasAsScratchBytes << ",\n";
    j << "      \"dxrFixedBldgBoxBlasSharedGeomAndTris\": " << t2FixedBoxBlasGeomBytes << ",\n";
    j << "      \"dxrFixedBldgBoxBlasTotal\": " << t2FixedBoxBlasVramBytes << ",\n";
    j << "      \"dxrFixedBldgInstBoxesIncrementalAsAndScratch\": " << t2FixedInstBoxAsScratchBytes << ",\n";
    j << "      \"dxrFixedBldgInstBoxesSharedGeomAndTris\": " << t2FixedInstBoxGeomBytes << ",\n";
    j << "      \"dxrFixedBldgInstBoxesTotal\": " << t2FixedInstBoxVramBytes << ",\n";
    j << "      \"bitSurfelOnlyIncrementalGiAndBitfield\": " << t2BitOnlyVramBytes << ",\n";
    j << "      \"bitSurfelOnlyTotal\": " << t2BitOnlyVramBytes << ",\n";
    j << "      \"dynBitfieldDelta\": " << dynBitfieldVramBytes << ",\n";
    j << "      \"hybridIncrementalAsAndBitfield\": " << t2HybridAsScratchBytes << ",\n";
    j << "      \"hybridSharedGeomAndTris\": " << t2SharedSponzaGeomBytes << ",\n";
    j << "      \"hybridTotal\": " << t2HybridVramBytes << ",\n";
    j << "      \"sharedProbeGrid\": " << t2ProbeGridBytes << ",\n";
    j << "      \"sharedStaticShadowMap2048\": " << t2ShadowMapBytes << ",\n";
    j << "      \"sharedTextureAtlas25x512\": " << t2AtlasBytes << "\n";
    j << "    },\n";
    j << "    \"dynamicUpdates\": {\n";
    j << "      \"dxrTouchedChunksPlusBoxesPlusTlas\": "; writeStatsJson(j, t2DxrDynRebS); j << ",\n";
    j << "      \"dxrFixedBldgBoxBlasPlusTlas\": "; writeStatsJson(j, t2DxrBoxBlasS); j << ",\n";
    j << "      \"dxrFixedBldgInstBoxesTlasOnly\": "; writeStatsJson(j, t2DxrInstTlasS); j << ",\n";
    j << "      \"bitUpdateDyn32\": "; writeStatsJson(j, t2BitUpd32S); j << ",\n";
    j << "      \"bitRelightWithDynShadow\": "; writeStatsJson(j, t2BitRelS); j << ",\n";
    j << "      \"dynObjRelight\": "; writeStatsJson(j, t2DynObjRelS); j << ",\n";
    j << "      \"probeBake\": "; writeStatsJson(j, probeBakeS); j << "\n";
    j << "    },\n";
    j << "    \"methods\": [\n";
    for (int m = 0; m < N_T2_METHODS; m++) {
        const auto& tm = t2Methods[m];
        j << "      {\n";
        j << "        \"name\": \"" << tm.name << "\",\n";
        j << "        \"raysPerSurfel\": " << tm.rays << ",\n";
        j << "        \"traceTiming\": "; writeStatsJson(j, tm.traceStats); j << ",\n";
        j << "        \"totalPerFrameMs\": " << tm.totalPerFrameMs << ",\n";
        j << "        \"rmseAllRgb\": " << tm.qual.rmseAll << ",\n";
        j << "        \"relErrAllPct\": " << tm.qual.relAllPct << ",\n";
        j << "        \"rmseShadowedRgb\": " << tm.qual.rmseShad << ",\n";
        j << "        \"relErrShadowedPct\": " << tm.qual.relShadPct << ",\n";
        j << "        \"meanLum\": " << tm.qual.meanLum << "\n";
        j << "      }" << (m + 1 < N_T2_METHODS ? "," : "") << "\n";
    }
    j << "    ]\n";
    j << "  },\n";

    // Test 3 JSON
    j << "  \"test3_micropolygon_crossover\": {\n";
    j << "    \"primitiveRepresentation\": \"hard_disc_splatting\",\n";
    j << "    \"notes\": \"24 B packed Steiner-ellipse hard-disc splatting (no blending or phase rule). Neither triangle rasterization nor hard-disc splatting uses mesh shaders, cluster culling, or LoD.\",\n";
    j << "    \"crossoversNStar\": {\n";
    j << "      \"1280x800_atomic64VsHwTri\": ";              writeNullableDouble(j, n800A64Hw); j << ",\n";
    j << "      \"1280x800_atomic64TotalVsHwTriUnshaded\": "; writeNullableDouble(j, n800A64TotHwUn); j << ",\n";
    j << "      \"1280x800_atomic64VisOnlyVsHwTriUnshaded\": "; writeNullableDouble(j, n800A64VisHwUn); j << ",\n";
    j << "      \"1280x800_hybridVsHwTri\": ";                writeNullableDouble(j, n800HybHw); j << ",\n";
    j << "      \"1280x800_atomic64VsTile\": ";               writeNullableDouble(j, n800A64Tile); j << ",\n";
    j << "      \"1920x1080_atomic64VsHwTri\": ";             writeNullableDouble(j, n1080A64Hw); j << ",\n";
    j << "      \"1920x1080_atomic64TotalVsHwTriUnshaded\": "; writeNullableDouble(j, n1080A64TotHwUn); j << ",\n";
    j << "      \"1920x1080_atomic64VisOnlyVsHwTriUnshaded\": "; writeNullableDouble(j, n1080A64VisHwUn); j << ",\n";
    j << "      \"1920x1080_hybridVsHwTri\": ";               writeNullableDouble(j, n1080HybHw); j << ",\n";
    j << "      \"1920x1080_atomic64VsTile\": ";              writeNullableDouble(j, n1080A64Tile); j << "\n";
    j << "    },\n";
    j << "    \"rows\": [\n";
    for (size_t i = 0; i < t3Rows.size(); i++) {
        const auto& r = t3Rows[i];
        j << "      {\n";
        j << "        \"targetPrimitives\": " << r.targetTris << ",\n";
        j << "        \"actualPrimitives\": " << r.actualTris << ",\n";
        j << "        \"width\": " << r.W << ", \"height\": " << r.H << ",\n";
        j << "        \"sizeBreakdown\": {\"visible\":" << r.visPkts << ",\"subPixel\":" << r.subPx
          << ",\"tiny2x2\":" << r.tiny2x2 << ",\"medium\":" << r.medPkts << ",\"large\":" << r.largePkts
          << ",\"subPixelPct\":" << r.subPxPct << ",\"tiny2x2Pct\":" << r.tiny2x2Pct
          << ",\"mediumPct\":" << r.medPct << ",\"largePct\":" << r.largePct
          << ",\"hybridTileRefs\":" << r.hybTileRefs << ",\"pureTileRefs\":" << r.pureTileRefs << "},\n";
        j << "        \"hw_tri_raster\": "; writeStatsJson(j, r.hwTri); j << ",\n";
        j << "        \"hw_tri_raster_unshaded\": "; writeStatsJson(j, r.hwTriUnshaded); j << ",\n";
        j << "        \"sm66_atomic64_splat\": {\"clear\":"; writeStatsJson(j, r.a64Clear);
        j << ",\"splat\":"; writeStatsJson(j, r.a64Splat);
        j << ",\"resolve\":"; writeStatsJson(j, r.a64Resolve);
        j << ",\"total\":"; writeStatsJson(j, r.a64Total); j << "},\n";
        j << "        \"hybrid_atomic64_small_tile_large\": {\"splatAndBin\":"; writeStatsJson(j, r.hybSplatBin);
        j << ",\"resolve\":"; writeStatsJson(j, r.hybResolve);
        j << ",\"total\":"; writeStatsJson(j, r.hybTotal); j << "},\n";
        j << "        \"tile_binned_hard_disc\": {\"bin\":"; writeStatsJson(j, r.tileBin);
        j << ",\"resolve\":"; writeStatsJson(j, r.tileResolve);
        j << ",\"total\":"; writeStatsJson(j, r.tileTotal); j << "}";
        if (r.accA64.valid) {
            j << ",\n        \"accuracyVsHwTri\": {\n";
            j << "          \"sm66_atomic64_splat\": {\"rgbRmseAllPx\":" << r.accA64.rgbRmseAll << ",\"psnrAllPxDb\":" << r.accA64.psnrAll
              << ",\"depthMedianMm\":" << r.accA64.depthMedMm << ",\"depthRmsM\":" << r.accA64.depthRmsM << ",\"holePct\":" << r.accA64.holePct << "},\n";
            j << "          \"hybrid_atomic64_small_tile_large\": {\"rgbRmseAllPx\":" << r.accHyb.rgbRmseAll << ",\"psnrAllPxDb\":" << r.accHyb.psnrAll
              << ",\"depthMedianMm\":" << r.accHyb.depthMedMm << ",\"depthRmsM\":" << r.accHyb.depthRmsM << ",\"holePct\":" << r.accHyb.holePct << "},\n";
            j << "          \"tile_binned_hard_disc\": {\"rgbRmseAllPx\":" << r.accTile.rgbRmseAll << ",\"psnrAllPxDb\":" << r.accTile.psnrAll
              << ",\"depthMedianMm\":" << r.accTile.depthMedMm << ",\"depthRmsM\":" << r.accTile.depthRmsM << ",\"holePct\":" << r.accTile.holePct << "}\n";
            j << "        }\n";
        } else {
            j << "\n";
        }
        j << "      }" << (i + 1 < t3Rows.size() ? "," : "") << "\n";
    }
    j << "    ]\n";
    j << "  }\n";
    j << "}\n";
    j.close();

    if (enableDebug) {
        dx.flushDebugMessages();
        printf("DX12 Debug Layer summary: %u errors, %u warnings.\n", dx.debugErrorCount, dx.debugWarnCount);
        if (dx.debugErrorCount > 0 || dx.debugWarnCount > 0) return 2;
    }
    auto elapsedS = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStartAll).count();
    printf("\nAll crossover & hybrid benchmarks complete in %.2f s. Saved RESULTS.json + PNG renders.\n", elapsedS);
    return 0;
}
