// DirectX 12 helpers shared by main.cpp and moving.cpp.
#pragma once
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

