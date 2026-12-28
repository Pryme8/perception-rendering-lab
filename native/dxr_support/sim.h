// The physics of physics.hlsl as one object, shared by moving.cpp and physbench.cpp.
#pragma once
#include "common.h"
#include <numeric>

struct PK { float dt, t, H; UINT n, maxP, maxC, G; float stir; UINT stepId, cacheMask, pad[2]; };
static ComPtr<ID3D12RootSignature> prs; static ComPtr<ID3D12CommandSignature> sig;
static void loadP(const char* n) { std::string k = std::string("p_") + n; std::ifstream f(dir + "dxil/" + k + ".dxil", std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {}); if (b.empty()) { printf("missing %s\n", k.c_str()); exit(1); }
    if (!prs) HR(dev->CreateRootSignature(0, b.data(), b.size(), IID_PPV_ARGS(&prs))); D3D12_COMPUTE_PIPELINE_STATE_DESC d{}; d.CS = { b.data(), b.size() }; d.pRootSignature = prs.Get(); HR(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso[k]))); }

#ifndef CACHE
#define CACHE 16      // slots for contact directions per body
#endif
struct Sim {      // physics state and one step of it
    UINT n = 0, G = 0; float H = 0, t = .35f; Buf b[16]; PK k{}; bool fast = true, detectOnly = false; bool prof = false; int nts = 0; std::vector<std::string> names;      // prof: a timestamp after every pass
    void init(UINT count) {
        n = count; H = n <= 4096 ? 13.f : n <= 16384 ? 25.5f : 50.5f; G = n <= 4096 ? 32 : n <= 16384 ? 48 : 64; UINT seed = 20261227; auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return seed / 4294967296.0; };
        std::vector<float> B(n * 20ull), S(n * 16ull); int cols = std::max(8, (int)floor(H * 1.84 / .86)); double cell = H * 1.84 / cols;
        for (UINT i = 0; i < n; i++) { float* o = &B[i * 20ull]; float* s = &S[i * 16ull]; int x = i % cols, z = (i / cols) % cols, y = i / (cols * cols); double jx = rnd(), jz = rnd(), jy = rnd(), R = .35 + rnd() * .11, u1 = rnd(), u2 = rnd() * 6.283185, u3 = rnd() * 6.283185;
            o[0] = (float)(-H * .92 + (x + .5) * cell + (jx - .5) * cell * .22); o[2] = (float)(-H * .92 + (z + .5) * cell + (jz - .5) * cell * .22); o[1] = (float)(.52 + y * .86 + jy * .14); o[3] = (float)(R * 1.02);
            o[4] = (float)(sqrt(1 - u1) * sin(u2)); o[5] = (float)(sqrt(1 - u1) * cos(u2)); o[6] = (float)(sqrt(u1) * sin(u3)); o[7] = (float)(sqrt(u1) * cos(u3)); double m = std::max(.45, 4.18879 * R * R * R);
            s[0] = (float)((rnd() - .5) * .55); s[1] = (float)(-rnd() * .25); s[2] = (float)((rnd() - .5) * .55); s[3] = (float)(1 / m); for (int a = 4; a < 7; a++) s[a] = (float)((rnd() - .5) * 1.2); s[7] = (float)(1 / (.4 * m * R * R)); for (int a = 8; a < 12; a++) s[a] = (float)(rnd() * 6.283185); s[12] = (float)(.55 + rnd() * .65); s[13] = (float)(.5 + rnd() * .7); s[14] = (float)R; s[15] = 1; }
        UINT mp = std::min(524288u, std::max(262144u, n * 8)), mc = std::min(1048576u, std::max(262144u, n * 12)); u64 g3 = (u64)G * G * G;
        b[0] = upload(B.data(), B.size() * 4); b[1] = upload(S.data(), S.size() * 4); u64 sz[13] = { 0, 0, 64, g3 * 4, g3 * 8, n * 4ull, n * 16ull, mp * 8ull, mc * 48ull, n * 40ull, mp * 112ull, 64, g3 / 64 }; for (int i = 2; i < 13; i++) b[i] = mk(sz[i]); UINT cs = 1; while (cs < n * CACHE) cs *= 2; b[13] = mk(cs * 8ull); b[14] = mk(cs * 8ull); b[15] = mk(mp * 8ull);
        k = { 1 / 120.f, 0, H, n, mp, mc, G, 2.5f, 0, cs - 1 }; }
    void pass(const char* p, UINT groups, int indirect = -1) { cmd->SetPipelineState(pso[std::string("p_") + p].Get()); if (indirect >= 0) { use(b[11], D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT); cmd->ExecuteIndirect(sig.Get(), 1, b[11].r.Get(), indirect * 12ull, nullptr, 0); } else { use(b[11], UAV); cmd->Dispatch(groups, 1, 1); } uavAll(); if (prof) { ts(nts++); names.push_back(p); } }
    void step() {
        cmd->SetComputeRootSignature(prs.Get()); k.t = t; cmd->SetComputeRoot32BitConstants(0, 12, &k, 0); if (fast && k.stepId % 65535 == 0) k.stepId = 0; if (fast) { k.stepId++; cmd->SetComputeRoot32BitConstants(0, 12, &k, 0); std::swap(b[13], b[14]); } for (int i = 0; i < 16; i++) { use(b[i], UAV); cmd->SetComputeRootUnorderedAccessView(1 + i, b[i].va()); }
        if (fast && k.stepId == 1) pass("csCacheClear", (k.cacheMask + 256) / 256); UINT w = (n + 63) / 64, g = G * G * G / 256; pass("csBegin", 1); pass("csClear", g); pass("csPrep", w); pass("csCount", w); pass("csScanA", g); pass("csScanB", 1); pass("csScanC", g); pass("csFill", w); pass("csBroad", w); pass("csInd", 1);
        if (fast) { pass("csNarrow", 0, 0); pass("csInd", 1); pass("csGjkSlow", 0, 3); pass("csInd", 1); pass("csEpaSlow", 0, 1); } else { pass("csGjk", 0, 0); pass("csInd", 1); pass("csEpa", 0, 1); } pass("csInd", 1);
        if (detectOnly) { cmd->SetComputeRootSignature(rs.Get()); return; } for (int i = 0; i < 4; i++) { pass("csSolve", 0, 2); pass("csApply", w); } pass("csMove", w); t += k.dt; cmd->SetComputeRootSignature(rs.Get()); }
    UINT overlapping = 0, bad = 0; double meanMm = 0, maxMm = 0; float top = 0; u64 hash = 0;
    void report(bool print = true) {      // state of the pile after the last step
        auto cn = read<UINT>(b[2], 9); auto co = read<float>(b[8], std::min(cn[2], k.maxC) * 12ull); auto fin = read<float>(b[0], n * 20ull); double pen = 0, pmax = 0; overlapping = bad = 0; top = 0; hash = 1469598103934665603ull;
        for (size_t i = 0; i < co.size(); i += 12) if (co[i + 2] > 0) { overlapping++; pen += co[i + 2]; pmax = std::max<double>(pmax, co[i + 2]); } for (size_t i = 0; i < fin.size(); i++) { UINT u; memcpy(&u, &fin[i], 4); hash = (hash ^ u) * 1099511628211ull; if (!(fabsf(fin[i]) < 1e4f)) bad++; if (i % 20 == 1) top = std::max(top, fin[i]); } meanMm = pen / std::max(1u, overlapping) * 1e3; maxMm = pmax * 1e3;
        if (print) printf("       motion %016llx: pairs %u, epa %u, slow route %u, contacts %u (limits %u, %u), overlapping %u mean %.1f mm max %.1f mm, top %.1f m, bad values %u, fallbacks since start %u\n", hash, cn[0], cn[1], fast ? cn[5] : cn[0], cn[2], k.maxP, k.maxC, overlapping, meanMm, maxMm, top, bad, cn[8]); }
};
static void loadPhysics() { for (const char* n : { "csBegin", "csPrep", "csCount", "csScanA", "csScanB", "csScanC", "csFill", "csClear", "csBroad", "csInd", "csGjk", "csEpa", "csSolve", "csApply", "csMove", "csCacheClear", "csNarrow", "csGjkSlow", "csEpaSlow" }) loadP(n);
    D3D12_INDIRECT_ARGUMENT_DESC a{}; a.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH; D3D12_COMMAND_SIGNATURE_DESC s{}; s.ByteStride = 12; s.NumArgumentDescs = 1; s.pArgumentDescs = &a; HR(dev->CreateCommandSignature(&s, nullptr, IID_PPV_ARGS(&sig))); }
