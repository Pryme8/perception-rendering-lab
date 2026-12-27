// Unique morphing bodies under hardware ray tracing (DXR 1.1): support functions in boxes against triangle meshes that must be
// re-evaluated and refitted or rebuilt every frame. See README.md. Usage: dxr_support.exe [bodies ...] ; writes RESULTS.json.
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using Microsoft::WRL::ComPtr;
#define HR(e) do { HRESULT h_ = (e); if (FAILED(h_)) { printf("FAILED 0x%08X line %d: %s\n", (unsigned)h_, __LINE__, #e); exit(1); } } while (0)
typedef D3D12_RESOURCE_STATES St; typedef unsigned long long u64;
static const St UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, SRC = D3D12_RESOURCE_STATE_COPY_SOURCE, DST = D3D12_RESOURCE_STATE_COPY_DEST, COM = D3D12_RESOURCE_STATE_COMMON;

struct Buf { ComPtr<ID3D12Resource> r; St s = COM; u64 bytes = 0; bool as = false; u64 va() const { return r ? r->GetGPUVirtualAddress() : 0; } };
static ComPtr<ID3D12Device5> dev; static ComPtr<ID3D12CommandQueue> queue; static ComPtr<ID3D12CommandAllocator> alloc; static ComPtr<ID3D12GraphicsCommandList4> cmd;
static ComPtr<ID3D12Fence> fence; static HANDLE ev; static u64 fv = 0, tsFreq = 1; static ComPtr<ID3D12QueryHeap> qh; static ComPtr<ID3D12Resource> qrb; static std::vector<Buf*> touched; static ComPtr<ID3D12RootSignature> rs;

static Buf mk(u64 bytes, bool as = false, D3D12_HEAP_TYPE ht = D3D12_HEAP_TYPE_DEFAULT) {
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = ht; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = std::max<u64>(bytes, 256); d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; if (ht == D3D12_HEAP_TYPE_DEFAULT) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    St st = as ? D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE : ht == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : ht == D3D12_HEAP_TYPE_READBACK ? DST : COM;
    Buf b; b.bytes = bytes; b.as = as; b.s = st; HR(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&b.r))); return b;
}
static void begin() { HR(alloc->Reset()); HR(cmd->Reset(alloc.Get(), nullptr)); cmd->SetComputeRootSignature(rs.Get()); }
static void uavAll() { D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cmd->ResourceBarrier(1, &b); }
static void use(Buf& b, St s) { if (b.as) return; if (b.s == COM) { b.s = s; touched.push_back(&b); return; } if (b.s == s) return;
    D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION; x.Transition = { b.r.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, b.s, s }; cmd->ResourceBarrier(1, &x); b.s = s; }
static void run() { HR(cmd->Close()); ID3D12CommandList* l[] = { cmd.Get() }; queue->ExecuteCommandLists(1, l); HR(queue->Signal(fence.Get(), ++fv)); HR(fence->SetEventOnCompletion(fv, ev)); WaitForSingleObject(ev, INFINITE);
    for (Buf* b : touched) b->s = COM; touched.clear(); HR(dev->GetDeviceRemovedReason()); }
static void ts(int i) { cmd->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i); }
static Buf upload(const void* p, u64 n) { Buf u = mk(n, false, D3D12_HEAP_TYPE_UPLOAD), d = mk(n); void* m; HR(u.r->Map(0, nullptr, &m)); memcpy(m, p, n); u.r->Unmap(0, nullptr); begin(); cmd->CopyBufferRegion(d.r.Get(), 0, u.r.Get(), 0, n); run(); return d; }
template<class T> static std::vector<T> read(Buf& s, size_t n) { Buf rb = mk(n * sizeof(T), false, D3D12_HEAP_TYPE_READBACK); begin(); use(s, SRC); cmd->CopyBufferRegion(rb.r.Get(), 0, s.r.Get(), 0, n * sizeof(T)); run(); std::vector<T> o(n); void* m; HR(rb.r->Map(0, nullptr, &m)); memcpy(o.data(), m, n * sizeof(T)); rb.r->Unmap(0, nullptr); return o; }

struct K { float camP[3], tanX, camR[3], tanY, camU[3]; UINT nBodies; float camF[3], time; UINT nVerts, nTris, mode; int maxIter; float relTol; UINT nRays, gx, gy; };
static_assert(sizeof(K) == 96, "24 constants");
static std::string dir; static std::map<std::string, ComPtr<ID3D12PipelineState>> pso;
static void load(const char* n) { std::ifstream f(dir + "dxil/" + n + ".dxil", std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {}); if (b.empty()) { printf("missing %s.dxil\n", n); exit(1); }
    if (!rs) HR(dev->CreateRootSignature(0, b.data(), b.size(), IID_PPV_ARGS(&rs))); D3D12_COMPUTE_PIPELINE_STATE_DESC d{}; d.CS = { b.data(), b.size() }; d.pRootSignature = rs.Get(); HR(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso[n]))); }
// slots: 0 scene, 1 bodies, 2 dirs, 3 tris, 4 rays, 5 hits in | 6 bodies out, 7 raw out, 8 rays out, 9 hits out
static void disp(const char* p, const K& k, std::vector<std::pair<int, Buf*>> b, u64 items, UINT gyN = 0) {
    for (auto& x : b) use(*x.second, x.first < 6 ? SRV : UAV); cmd->SetPipelineState(pso[p].Get()); cmd->SetComputeRoot32BitConstants(0, 24, &k, 0);
    for (auto& x : b) if (x.first < 6) cmd->SetComputeRootShaderResourceView(1 + x.first, x.second->va()); else cmd->SetComputeRootUnorderedAccessView(1 + x.first, x.second->va());
    if (gyN) cmd->Dispatch((UINT)items, gyN, 1); else { UINT g = (UINT)((items + 63) / 64); if (g <= 65535) cmd->Dispatch(g, 1, 1); else cmd->Dispatch(65535, (g + 65534) / 65535, 1); } uavAll(); }

typedef D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS In; typedef D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS Fl;
static const Fl FASTB = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, FASTT = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE, UPD = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE, DOUPD = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
static D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizeOf(const In& i) { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO p{}; dev->GetRaytracingAccelerationStructurePrebuildInfo(&i, &p); return p; }
static void build(const In& in, u64 dst, u64 scratch, u64 src = 0) { D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d{}; d.Inputs = in; d.DestAccelerationStructureData = dst; d.ScratchAccelerationStructureData = scratch; d.SourceAccelerationStructureData = src; cmd->BuildRaytracingAccelerationStructure(&d, 0, nullptr); }
static In blasIn(const D3D12_RAYTRACING_GEOMETRY_DESC* g, Fl f) { In i{}; i.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL; i.Flags = f; i.NumDescs = 1; i.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; i.pGeometryDescs = g; return i; }
static In tlasIn(u64 inst, UINT n, Fl f) { In i{}; i.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; i.Flags = f; i.NumDescs = n; i.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; i.InstanceDescs = inst; return i; }
static D3D12_RAYTRACING_GEOMETRY_DESC boxGeo(u64 va, u64 n) { D3D12_RAYTRACING_GEOMETRY_DESC g{}; g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS; g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION; g.AABBs.AABBCount = n; g.AABBs.AABBs = { va, 24 }; return g; }
static D3D12_RAYTRACING_GEOMETRY_DESC triGeo(u64 v, UINT nv, u64 ix, UINT ni) { D3D12_RAYTRACING_GEOMETRY_DESC g{}; g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES; g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE; g.Triangles.VertexBuffer = { v, 12 }; g.Triangles.VertexCount = nv; g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT; g.Triangles.IndexBuffer = ix; g.Triangles.IndexCount = ni; g.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT; return g; }

struct F3 { float x, y, z; }; struct Hit { float t; F3 n; }; struct Ray { F3 o; float tmin; F3 d; float tmax; };
static void sphere(int level, std::vector<F3>& V, std::vector<UINT>& T) {
    float t = (1 + sqrtf(5.f)) / 2; auto nrm = [](F3 a) { float l = sqrtf(a.x*a.x + a.y*a.y + a.z*a.z); return F3{ a.x/l, a.y/l, a.z/l }; };
    F3 v0[] = { {-1,t,0},{1,t,0},{-1,-t,0},{1,-t,0},{0,-1,t},{0,1,t},{0,-1,-t},{0,1,-t},{t,0,-1},{t,0,1},{-t,0,-1},{-t,0,1} }; V.clear(); for (auto& a : v0) V.push_back(nrm(a));
    T = { 0,11,5,0,5,1,0,1,7,0,7,10,0,10,11,1,5,9,5,11,4,11,10,2,10,7,6,7,1,8,3,9,4,3,4,2,3,2,6,3,6,8,3,8,9,4,9,5,2,4,11,6,2,10,8,6,7,9,8,1 };
    for (int l = 0; l < level; l++) { std::map<u64, UINT> M; std::vector<UINT> N; auto mid = [&](UINT a, UINT b) { u64 k = ((u64)std::min(a, b) << 32) | std::max(a, b); auto it = M.find(k); if (it != M.end()) return it->second; F3 p = V[a], q = V[b]; V.push_back(nrm({ p.x+q.x, p.y+q.y, p.z+q.z })); return M[k] = (UINT)V.size() - 1; };
        for (size_t i = 0; i < T.size(); i += 3) { UINT a = T[i], b = T[i+1], c = T[i+2], x = mid(a, b), y = mid(b, c), z = mid(c, a); UINT n[] = { a,x,z, b,y,x, c,z,y, x,y,z }; N.insert(N.end(), n, n + 12); } T = N; } }
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    char pb[MAX_PATH]; GetModuleFileNameA(nullptr, pb, MAX_PATH); dir = pb; dir = dir.substr(0, dir.find_last_of("\\/") + 1);
    std::vector<UINT> counts; bool dbg = false; std::string only; for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--debug")) dbg = true; else if (!strncmp(argv[i], "--only=", 7)) only = argv[i] + 7; else counts.push_back(atoi(argv[i])); if (counts.empty()) counts = { 4096, 16384, 65536 };
    if (dbg) { ComPtr<ID3D12Debug> d; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&d)))) d->EnableDebugLayer(); }
    ComPtr<IDXGIFactory6> fac; HR(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))); ComPtr<IDXGIAdapter1> ad; HR(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))); HR(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev)));
    DXGI_ADAPTER_DESC1 ads; ad->GetDesc1(&ads); printf("GPU: %ls\n", ads.Description); D3D12_COMMAND_QUEUE_DESC qd{}; HR(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))); HR(queue->GetTimestampFrequency(&tsFreq));
    ComPtr<ID3D12InfoQueue> iq; if (dbg) dev.As(&iq);
    HR(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))); HR(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd))); HR(cmd->Close()); HR(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    D3D12_QUERY_HEAP_DESC hd{}; hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; hd.Count = 16; HR(dev->CreateQueryHeap(&hd, IID_PPV_ARGS(&qh))); qrb = mk(128, false, D3D12_HEAP_TYPE_READBACK).r;
    for (const char* n : { "csAnimate", "csBoxes", "csInstances", "csVerts", "csRays", "tSupBox", "tSupInst", "tTriBig", "tTriInst", "csVertsLod", "tTriLod" }) load(n);

    const UINT W = 1280, H = 800, NR = W * H; Buf rays[3], ref[3], hits = mk(NR * 16ull); for (int i = 0; i < 3; i++) { rays[i] = mk(NR * 32ull); ref[i] = mk(NR * 16ull); }
    std::ofstream js(dir + "RESULTS.json"); js << "{\n \"gpu\": \"RTX 5080\", \"rays\": [1280, 800], \"frames\": 24, \"rows\": [\n"; bool first = true;
    struct Cfg { const char* name; int kind; int level; bool refit; int it; float rel; };      // kind 0 boxes, 1 stretched instances, 2 one big mesh, 3 one mesh a body
    std::vector<Cfg> cfgs = { {"support, world boxes", 0, 0, false, 12, 1.5e-4f}, {"support, world boxes, loose", 0, 0, false, 5, 3e-3f}, {"support, fitted instances", 1, 0, false, 12, 1.5e-4f}, {"support, fitted instances, medium", 1, 0, false, 8, 1e-3f}, {"support, fitted instances, loose", 1, 0, false, 5, 3e-3f},
        {"triangles, one tree, rebuilt", 2, 1, false, 0, 0}, {"triangles, one tree, rebuilt", 2, 2, false, 0, 0}, {"triangles, one tree, rebuilt", 2, 3, false, 0, 0}, {"triangles, one tree, refitted", 2, 1, true, 0, 0}, {"triangles, one tree, refitted", 2, 2, true, 0, 0}, {"triangles, one tree, refitted", 2, 3, true, 0, 0},
        {"triangles, tree a body, refitted", 3, 1, true, 0, 0}, {"triangles, tree a body, refitted", 3, 2, true, 0, 0}, {"triangles, tree a body, refitted", 3, 3, true, 0, 0},
        {"triangles by size, half a pixel", 4, 0, true, 0, .5f}, {"triangles by size, one pixel", 4, 0, true, 0, 1.f}, {"triangles by size, two pixels", 4, 0, true, 0, 2.f} };

    for (UINT n : counts) for (int view = 0; view < 2; view++) {
        UINT gy = 8, gx = (UINT)lround(sqrt(n / 8.0)); while (n % (gx * gy)) gx++; UINT gz = n / (gx * gy); K k{}; k.nBodies = n;
        float pitch = view ? .35f : .6f, dist = view ? gz * .475f + 3.f : gz * .95f + 6.f, cp = cosf(pitch), sp = sinf(pitch);     // view 0: whole crowd, 1: from close
        float F[3] = { 0, -sp, -cp }, U[3] = { 0, cp, -sp }, R[3] = { 1, 0, 0 }, P[3] = { .3f, view ? 4.5f + 1.2f : dist * sp, view ? dist : dist * cp }; memcpy(k.camP, P, 12); memcpy(k.camR, R, 12); memcpy(k.camU, U, 12); memcpy(k.camF, F, 12); k.tanY = .42f; k.tanX = .42f * W / H;
        Buf bodies = mk(n * 80ull), refBox = mk(n * 24ull); auto rg = boxGeo(refBox.va(), n); In rin = blasIn(&rg, FASTT); auto rp = sizeOf(rin); Buf rBlas = mk(rp.ResultDataMaxSizeInBytes, true), rScr = mk(rp.ScratchDataSizeInBytes);
        D3D12_RAYTRACING_INSTANCE_DESC one{}; one.Transform[0][0] = one.Transform[1][1] = one.Transform[2][2] = 1; one.InstanceMask = 255; one.AccelerationStructure = rBlas.va(); Buf rInst = upload(&one, sizeof one); In rt = tlasIn(rInst.va(), 1, FASTT); auto rtp = sizeOf(rt); Buf rTlas = mk(rtp.ResultDataMaxSizeInBytes, true), rtScr = mk(rtp.ScratchDataSizeInBytes);
        for (auto& c : cfgs) {
            if (!only.empty() && !strstr(c.name, only.c_str())) continue; bool tri = c.kind >= 2; std::vector<F3> V; std::vector<UINT> T; if (tri && c.kind != 4) sphere(c.level, V, T); UINT nv = (UINT)V.size(), nt = (UINT)T.size() / 3; k.nVerts = nv; k.nTris = nt;
            Fl fl = c.refit ? (Fl)(UPD | FASTT) : FASTB; Buf dirs, idx, bigIdx, geo, inst, blas, scr, tlas, tscr; std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> g; UINT stride = 0, batch = 1; u64 upd = 0, bytes = 0;
            if (c.kind == 0) geo = mk(n * 24ull), g.push_back(boxGeo(geo.va(), n));
            if (c.kind == 1) { float u[6] = { 0,0,0,1,1,1 }; geo = upload(u, 24); g.push_back(boxGeo(geo.va(), 1)); }
            UINT ln[4] = {}, lo_[4] = {}, vo[4] = {}, dv[4] = { 0, 12, 54, 216 }, nvL[4] = { 12, 42, 162, 642 }, ntL[4] = { 20, 80, 320, 1280 }; u64 trisTotal = 0;
            if (c.kind == 4) {      // level by the size of its error on screen: average depth errors 90, 34, 14 and 6 mm (measured), camera still
                K a = k; a.gx = gx; a.gy = gy; a.time = 10.f; begin(); disp("csAnimate", a, { {6, &bodies} }, n); run(); auto bd = read<float>(bodies, n * 20ull); const float em[4] = { .090f, .034f, .014f, .006f }; std::vector<UINT> L[4], D, tl; V.clear(); T.clear();
                for (UINT b = 0; b < n; b++) { float x = bd[b*20] - P[0], y = bd[b*20+1] - P[1], z = bd[b*20+2] - P[2], d = sqrtf(x*x + y*y + z*z); int l = 0; while (l < 3 && em[l] * (H * .5f / k.tanY) / d > c.rel) l++; L[l].push_back(b); }
                for (int l = 0; l < 4; l++) { std::vector<F3> v; std::vector<UINT> q_; sphere(l, v, q_); for (UINT x : q_) T.push_back(x + dv[l]); V.insert(V.end(), v.begin(), v.end()); tl.insert(tl.end(), q_.begin(), q_.end()); }
                std::vector<UINT> B; UINT vs = 0, bs = 0; size_t io[4], at = 0; for (int l = 0; l < 4; l++) { ln[l] = (UINT)L[l].size(); lo_[l] = bs; vo[l] = vs; io[l] = B.size(); for (UINT b = 0; b < ln[l]; b++) for (UINT i = 0; i < ntL[l] * 3; i++) B.push_back(tl[at + i] + b * nvL[l]); at += ntL[l] * 3; vs += ln[l] * nvL[l]; bs += ln[l]; trisTotal += (u64)ln[l] * ntL[l]; T.insert(T.end(), L[l].begin(), L[l].end()); }
                dirs = upload(V.data(), V.size() * 12); idx = upload(T.data(), T.size() * 4); geo = mk((u64)vs * 12 + 256); B.resize(B.size() + 3); bigIdx = upload(B.data(), B.size() * 4);     // room for an empty level
                for (int l = 0; l < 4; l++) { auto d = triGeo(geo.va() + (u64)vo[l] * 12, std::max(1u, ln[l] * nvL[l]), bigIdx.va() + io[l] * 4, ln[l] * ntL[l] * 3); g.push_back(d); } nt = (UINT)(trisTotal / n); }
            else if (tri) { u64 est = (u64)n * nt * (c.refit ? 75 : 65); if (est > 5000000000ull) { printf("  %-34s %5u tri: skipped, tree would need about %.1f GB\n", c.name, nt, est / 1e9); continue; }
                dirs = upload(V.data(), nv * 12ull); idx = upload(T.data(), T.size() * 4); geo = mk((u64)n * nv * 12);
                if (c.kind == 2) { std::vector<UINT> B((size_t)n * T.size()); for (UINT b = 0; b < n; b++) for (size_t i = 0; i < T.size(); i++) B[b * T.size() + i] = T[i] + b * nv; bigIdx = upload(B.data(), B.size() * 4); g.push_back(triGeo(geo.va(), n * nv, bigIdx.va(), (UINT)B.size())); }
                else for (UINT b = 0; b < n; b++) g.push_back(triGeo(geo.va() + (u64)b * nv * 12, nv, idx.va(), (UINT)T.size())); }
            In bin = blasIn(&g[0], fl); if (c.kind == 4) bin.NumDescs = 4; auto bp = sizeOf(bin); u64 al = (bp.ResultDataMaxSizeInBytes + 255) / 256 * 256, sc = (std::max(bp.ScratchDataSizeInBytes, bp.UpdateScratchDataSizeInBytes) + 255) / 256 * 256; upd = sc;
            if (c.kind == 3) { stride = (UINT)(al / 256); batch = (UINT)std::min<u64>(n, std::max<u64>(1, 512000000ull / sc)); blas = mk(al * n, true); scr = mk(sc * batch); } else { blas = mk(al, true); scr = mk(sc); }
            UINT ni = c.kind == 1 || c.kind == 3 ? n : 1; if (ni == 1) { one.AccelerationStructure = blas.va(); inst = upload(&one, sizeof one); } else inst = mk(n * 64ull);
            In tin = tlasIn(inst.va(), ni, ni == 1 ? FASTT : c.kind == 1 ? FASTB : FASTB); auto tp = sizeOf(tin); tlas = mk(tp.ResultDataMaxSizeInBytes, true); tscr = mk(tp.ScratchDataSizeInBytes);
            bytes = blas.bytes + tlas.bytes + geo.bytes + bigIdx.bytes + idx.bytes + inst.bytes + n * 80ull; std::vector<double> tm[7]; const char* tr = c.kind == 0 ? "tSupBox" : c.kind == 1 ? "tSupInst" : c.kind == 2 ? "tTriBig" : c.kind == 3 ? "tTriInst" : "tTriLod";
            k.maxIter = c.it; k.relTol = c.rel; const int FR = 24; double q[8] = {};
            for (int f = -1; f < FR; f++) {
                // untimed: this frame's bodies, and the ray lists from an accurate trace of the function itself
                K a = k; a.gx = gx; a.gy = gy; a.time = 10.f + std::max(f, 0) / 60.f; begin(); disp("csAnimate", a, { {6, &bodies} }, n); disp("csBoxes", a, { {1, &bodies}, {7, &refBox} }, n); use(refBox, SRV); use(rScr, UAV); build(rin, rBlas.va(), rScr.va()); uavAll(); use(rInst, SRV); use(rtScr, UAV); build(rt, rTlas.va(), rtScr.va()); uavAll();
                K r = k; r.gx = W; r.gy = H; r.maxIter = 40; r.relTol = 1e-6f; r.mode = 0; disp("csRays", r, { {5, &ref[0]}, {8, &rays[0]} }, W / 8, H / 8); disp("tSupBox", r, { {0, &rTlas}, {1, &bodies}, {4, &rays[0]}, {9, &ref[0]} }, W / 8, H / 8);
                for (int m = 1; m < 3; m++) { r.mode = m; disp("csRays", r, { {5, &ref[0]}, {8, &rays[m]} }, W / 8, H / 8); if (f == FR - 1) disp("tSupBox", r, { {0, &rTlas}, {1, &bodies}, {4, &rays[m]}, {9, &ref[m]} }, W / 8, H / 8); } run();
                // timed: geometry for this frame, tree, three ray sets
                begin(); auto c0 = std::chrono::steady_clock::now(); K s = k; ts(0);
                if (c.kind == 0) disp("csBoxes", s, { {1, &bodies}, {7, &geo} }, n); if (c.kind == 4) for (int l = 0; l < 4; l++) { if (!ln[l]) continue; K v = k; v.nVerts = nvL[l]; v.nTris = dv[l]; v.nRays = ln[l]; v.gx = 5100 + lo_[l]; v.gy = vo[l]; disp("csVertsLod", v, { {1, &bodies}, {2, &dirs}, {3, &idx}, {7, &geo} }, (u64)ln[l] * nvL[l]); }
                else if (tri) { s.mode = c.kind == 2 ? 0 : 1; disp("csVerts", s, { {1, &bodies}, {2, &dirs}, {7, &geo} }, (u64)n * nv); }
                if (ni > 1) { K i = k; i.mode = c.kind == 1 ? 0 : 1; i.gx = (UINT)blas.va(); i.gy = (UINT)(blas.va() >> 32); i.nRays = stride; disp("csInstances", i, { {1, &bodies}, {7, &inst} }, n); }
                use(geo, SRV); use(inst, SRV); use(scr, UAV); use(tscr, UAV); if (tri) { use(idx, SRV); if (bigIdx.r) use(bigIdx, SRV); } ts(1);
                bool re = c.refit && f >= 0; if (c.kind == 4) { In x = bin; if (re) x.Flags = (Fl)(fl | DOUPD); build(x, blas.va(), scr.va(), re ? blas.va() : 0); uavAll(); } else if (c.kind != 1 || f < 0) { for (UINT b = 0; b < g.size(); b++) { u64 d = blas.va() + (u64)b * stride * 256; build(blasIn(&g[b], re ? (Fl)(fl | DOUPD) : fl), d, scr.va() + (b % batch) * upd, re ? d : 0); if ((b + 1) % batch == 0) uavAll(); } uavAll(); }
                build(tin, tlas.va(), tscr.va()); uavAll(); ts(2);
                for (int m = 0; m < 3; m++) { K t = k; t.gx = W; t.gy = H; t.mode = m; if (c.kind == 4) { t.nVerts = lo_[1]; t.nTris = lo_[2]; t.nRays = lo_[3]; } std::vector<std::pair<int, Buf*>> bd = { {0, &tlas}, {1, &bodies}, {4, &rays[m]}, {9, &hits} }; if (tri) { bd.push_back({ 2, &dirs }); bd.push_back({ 3, &idx }); } disp(tr, t, bd, W / 8, H / 8); ts(3 + m); }
                cmd->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 6, qrb.Get(), 0); double cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count(); run();
                if (f >= 0) { u64* t; HR(qrb->Map(0, nullptr, (void**)&t)); for (int i = 0; i < 5; i++) tm[i].push_back((t[i + 1] - t[i]) * 1000.0 / tsFreq); tm[5].push_back((t[5] - t[0]) * 1000.0 / tsFreq); tm[6].push_back(cpu); qrb->Unmap(0, nullptr); }
                if (f == FR - 1) for (int m = 0; m < 3; m++) {      // score the last frame against the accurate trace
                    begin(); K t = k; t.gx = W; t.gy = H; t.mode = m; if (c.kind == 4) { t.nVerts = lo_[1]; t.nTris = lo_[2]; t.nRays = lo_[3]; } std::vector<std::pair<int, Buf*>> bd = { {0, &tlas}, {1, &bodies}, {4, &rays[m]}, {9, &hits} }; if (tri) { bd.push_back({ 2, &dirs }); bd.push_back({ 3, &idx }); } disp(tr, t, bd, W / 8, H / 8); run();
                    auto A = read<Hit>(hits, NR), B = read<Hit>(ref[m], NR); auto Y = read<Ray>(rays[m], NR); u64 nn = 0, wrong = 0, both = 0; double e2 = 0, an = 0;
                    for (UINT i = 0; i < NR; i++) { if (Y[i].tmax <= 0) continue; nn++; bool x = A[i].t >= 0, y = B[i].t >= 0; if (x != y) { wrong++; continue; } if (!x || m == 1) continue; double d = (A[i].t - B[i].t) * 1000; if (m == 2 && fabs(d) > 20) { wrong++; continue; } if (fabs(d) > 200) { wrong++; continue; }
                        both++; e2 += d * d; an += acos(std::min(1.f, A[i].n.x * B[i].n.x + A[i].n.y * B[i].n.y + A[i].n.z * B[i].n.z)) * 57.29578; }
                    if (m == 0) { q[0] = sqrt(e2 / std::max<u64>(both, 1)); q[1] = an / std::max<u64>(both, 1); q[2] = 100.0 * wrong / nn; q[5] = 100.0 * both / nn; } if (m == 1) q[3] = 100.0 * wrong / nn; if (m == 2) q[4] = 100.0 * wrong / nn, q[6] = nn / 1e6; }
            }
            double T_[7]; for (int i = 0; i < 7; i++) T_[i] = med(tm[i]);
            printf("%6u v%d %-34s %5u tri | geo %.3f tree %.3f prim %.3f shadow %.3f bounce %.3f = %7.3f ms (cpu %.1f) | %7.1f MB | depth %.2f mm, normal %.2f deg, wrong %.3f%%, shadow %.3f%%, bounce %.3f%% | cover %.0f%%\n", n, view, c.name, nt, T_[0], T_[1], T_[2], T_[3], T_[4], T_[5], T_[6], bytes / 1e6, q[0], q[1], q[2], q[3], q[4], q[5]); fflush(stdout);
            js << (first ? "" : ",\n") << "  {\"bodies\":" << n << ",\"view\":\"" << (view ? "close" : "wide") << "\",\"method\":\"" << c.name << "\",\"triangles\":" << nt << ",\"geometryMs\":" << T_[0] << ",\"treeMs\":" << T_[1] << ",\"primaryMs\":" << T_[2] << ",\"shadowMs\":" << T_[3] << ",\"bounceMs\":" << T_[4] << ",\"totalMs\":" << T_[5] << ",\"cpuRecordMs\":" << T_[6] << ",\"megabytes\":" << bytes / 1e6 << ",\"depthRmsMm\":" << q[0] << ",\"normalMeanDeg\":" << q[1] << ",\"wrongPrimaryPct\":" << q[2] << ",\"wrongShadowPct\":" << q[3] << ",\"wrongBouncePct\":" << q[4] << "}"; first = false;
        }
    }
    js << "\n ]\n}\n";
    if (iq) { u64 m = iq->GetNumStoredMessages(); printf("debug messages: %llu\n", m); for (u64 i = 0; i < std::min<u64>(m, 12); i++) { SIZE_T l = 0; iq->GetMessage(i, nullptr, &l); std::vector<char> b(l); auto* x = (D3D12_MESSAGE*)b.data(); iq->GetMessage(i, x, &l); printf("%s\n", x->pDescription); } }
    return 0;
}
