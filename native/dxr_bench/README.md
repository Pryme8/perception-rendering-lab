# Native RTX 5080 DirectX 12 DXR 1.1 + HLSL SM 6.6 Benchmark

Self-contained native DirectX 12 benchmark (`main.cpp`, `sponza_loader.h`, `shaders.hlsl`) comparing hardware ray tracing (`DXR 1.1 RayQuery`), 64-bit brick surfel GI (dual-`u32` and SM 6.6 `uint64_t` + `WaveActive`), SM 6.6 64-bit atomic visibility splatting, 16x16 tile-binned wave packets, and hardware triangle rasterization on the real 262,267-triangle Khronos Sponza scene with 25 512x512 textures.

## Hardware & Measurement Setup

- **GPU:** `NVIDIA GeForce RTX 5080` (`15.60 GB` dedicated VRAM, Vendor `0x10DE`, Device `0x2C02`, DXR Tier 1.1, Shader Model 6.6, 64-bit integer atomics, WaveMin `32`)
- **GPU Timestamps:** Native `ID3D12QueryHeap` (`D3D12_QUERY_HEAP_TYPE_TIMESTAMP`), calibrated via `ID3D12CommandQueue::GetTimestampFrequency` (`1,000,000,000 Hz`, 1 ns resolution), preceded by a GPU clock-stabilizing warmup.
- **Validation:** Verified with `dxr_bench.exe --debug` (`ID3D12Debug::EnableDebugLayer` + `ID3D12InfoQueue`): **0 errors, 0 warnings**.
- **Protocol:** 3 interleaved rounds x 40 GPU dispatches per method (3 rounds x 10 runs for BLAS/TLAS rebuilds), reporting overall median and cross-round median spread (`max(roundMed) - min(roundMed)`). All raw numbers are recorded verbatim in [`RESULTS.json`](./RESULTS.json).
- **Scene:** `thread/external/sponza/Sponza.gltf` + `Sponza.bin` (`262,267` triangles partitioned into `227,327` opaque + `34,940` alpha-masked foliage/chain triangles, `25` 512x512 RGBA8 textures loaded via Windows WIC, node scale `0.008`, sun elevation `62°`, azimuth `28°`, sun intensity `4.2`, sky brightness `0.95`, `7,293` Poisson-scattered eval surfels including `3,015` shadowed interior/colonnade surfels, `128x64x96` bit-surfel grid with `121,990` occupied cells / `232,952` oriented surfels, and `308,386` anisotropic edge-clipped wave packets).
- **Physical Parity:** All DXR traces (`csDirectSun`, `csPtGt512`, `csDxrGi8`, `csDxrGi32`) use `RayQuery<RAY_FLAG_NONE>` against a 2-geometry BLAS (`Geometry 0 = OPAQUE` for the 227,327 opaque triangles, `Geometry 1 = NONE` with inline `alpha >= 0.42` test for the 34,940 alpha-masked triangles), matching `bit_surfel` and `hw_tri_raster`. All Benchmark 1 tracers share `TMax = 45.0 m` and identical stratified hemisphere ray directions.

## Build & Run

Requires Visual Studio 2022 (`cl.exe` x64) and Windows SDK `10.0.22000.0` (`dxc.exe` with `dxil.dll`). Zero external downloads or third-party libraries.

```powershell
# Production run (no debug layer overhead)
pwsh -NoProfile -ExecutionPolicy Bypass -File native/dxr_bench/build_and_run.ps1

# DX12 Debug Layer validation run (verifies 0 errors, 0 warnings)
pwsh -NoProfile -ExecutionPolicy Bypass -File native/dxr_bench/build_and_run.ps1 -DebugLayer
```

This compiles all 30 HLSL SM 6.5 / SM 6.6 shaders with `-O3 -WX`, compiles `main.cpp` with `/O2 /EHsc /std:c++17 /W3 /WX`, runs `dxr_bench.exe`, and writes `RESULTS.json` plus 1280x800 verification renders (`render_hw_tri.ppm`, `render_atomic64.ppm`, `render_tile_pkt.ppm`, and `render_colonnade_*.ppm`).

---

## Benchmark 1: DXR 1.1 Hardware RT Cores (`RayQuery<RAY_FLAG_NONE>`) vs 96 KB 64-Bit Brick Surfel GI

Ground truth is a converged 512-spp 4-bounce cosine-hemisphere DXR `RayQuery<RAY_FLAG_NONE>` path trace across all 7,293 eval surfels (`1.652 ms` total GPU time, mean luminance `0.12036`, shadowed interior mean luminance `0.05020`). Each method ran 48 multi-bounce EMA frames (`alpha = 0.14`) using identical stratified hemisphere ray directions before computing RGB RMSE against the 512-spp reference.

### Trace Speed, Multi-Bounce Quality, and Per-Frame Totals

| Method | Rays / Surfel | Trace Median (ms) | Round Spread (ms) | Throughput (Mrays/s) | Static Total (ms) | Dynamic Refit Total (ms) | Dynamic Rebuild Total (ms) | RGB RMSE All (Rel %) | RGB RMSE Shadowed (Rel %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dxr_hw_rt_8` | 8 | 0.0249 | 0.0009 | 2,342.0 | 0.0550 | 0.1927 | 0.5912 | 0.0056 (2.00%) | 0.0049 (2.73%) |
| `bit_surfel_u32_8` | 8 | 0.0863 | 0.0004 | 675.9 | 0.1285 | 0.1320 | 0.1320 | 0.0189 (6.72%) | 0.0067 (3.74%) |
| `bit_surfel_u64_8` | 8 | 0.0904 | 0.0010 | 645.4 | 0.1326 | 0.1361 | 0.1361 | 0.0189 (6.72%) | 0.0067 (3.74%) |
| `dxr_hw_rt_32` | 32 | 0.0492 | 0.0005 | 4,743.4 | 0.0793 | 0.2170 | 0.6155 | 0.0035 (1.23%) | 0.0030 (1.68%) |
| `bit_surfel_u32_32` | 32 | 0.1882 | 0.0002 | 1,240.0 | 0.2304 | 0.2339 | 0.2339 | 0.0187 (6.65%) | 0.0058 (3.24%) |
| `bit_surfel_u64_32` | 32 | 0.1952 | 0.0017 | 1,195.7 | 0.2374 | 0.2408 | 0.2408 | 0.0187 (6.65%) | 0.0058 (3.24%) |

*Per-frame totals include `probeBake48x24x36` (`0.0301 ms`) for all methods, plus `bitSurfelRelight` (`0.0122 ms`) for Bit-Surfel methods. Dynamic totals add `dxrBlasRefit` (`0.1174 ms`) or `dxrBlasRebuildFastBuild` (`0.5159 ms`) + `dxrTlasRebuild` (`0.0203 ms`) for DXR, versus `bitSurfelUpdateDyn` (`0.0034 ms`) for Bit-Surfel.*

### Dynamic Geometry Update Cost & VRAM Footprint

| Metric | DXR 1.1 Hardware RT | 96 KB 64-Bit Brick Surfel GI | Ratio |
|---|---:|---:|---|
| Dynamic topology update (per frame) | `0.5159 ms` BLAS (`FAST_BUILD`) + `0.0203 ms` TLAS = **`0.5362 ms`** (`0.8090 ms` for `FAST_TRACE`) | **`0.0034 ms`** (`csBitUpdateDyn`, 12,288 64-bit bricks) | Bit-Surfel **157x** faster (vs `FAST_BUILD`) / **237x** (vs `FAST_TRACE`) |
| Dynamic deformation update (same topology) | `0.1174 ms` BLAS refit + `0.0203 ms` TLAS = **`0.1377 ms`** | **`0.0034 ms`** (`csBitUpdateDyn`) | Bit-Surfel **40.3x** faster |
| Total representation VRAM | **`36.48 MB`** (`15.47 MB` BLAS + `0.002 MB` TLAS + `9.00 MB` verts + `12.01 MB` 48B tri metadata; plus `11.14 MB` dynamic BLAS scratch) | **`4.26 MB`** (`96 KB` live + `96 KB` static + `1.5 KB` coarse + `48 KB` brickBase + `477 KB` occRange + `1.78 MB` 8B geom + `0.89 MB` 4B rad + `0.89 MB` 4B cell) | Bit-Surfel **8.6x** smaller (excluding scratch) |
| 3.0 m wall opening (`[-1.20, 4.80, 2.50]`, r=1.50 m, 3,843 tris) GI lift (395 shadowed south colonnade surfels) | **`+5.00%`** | **`+6.88%`** | Both respond physically |

### Findings (Benchmark 1)

1. **Static ray tracing:** Dedicated Blackwell RT Cores with proper alpha-masked foliage testing are **3.5x to 3.8x faster** than software 64-bit brick DDA on shader cores (`0.0249 ms` vs `0.0863 ms` at 8r; `0.0492 ms` vs `0.1882 ms` at 32r) and achieve **3.4x to 5.4x lower overall RGB RMSE** (`1.23%` vs `6.65%`, and `1.68%` vs `3.24%` on shadowed interior surfels).
2. **SM 6.6 `uint64_t` vs dual-`u32` Bit-Surfel:** Native `uint64_t` brick masks + `WaveActive` reductions (`0.0904 ms` at 8r, `0.1952 ms` at 32r) are slightly slower (~4–5%) than dual-`u32` + `groupshared` (`0.0863 ms`, `0.1882 ms`), because NVIDIA SMs execute 64-bit integer shifts/ops via paired 32-bit instructions while traversal is dominated by DDA control flow and surfel memory fetches. WebGPU's lack of native `uint64_t` was not the bottleneck.
3. **Dynamic topology & memory ceiling:** When scene topology changes per frame (requiring a monolithic BLAS rebuild rather than a same-topology refit), the 96 KB 64-bit brick occupancy update (`0.0034 ms`) keeps total per-frame Bit-Surfel GI **4.5x faster at 8r** (`0.1320 ms` vs `0.5912 ms`) and **2.6x faster at 32r** (`0.2339 ms` vs `0.6155 ms`) while using **8.6x less VRAM** (`4.26 MB` vs `36.48 MB`). Even under same-topology refit, 8-ray Bit-Surfel total (`0.1320 ms`) is faster than 8-ray DXR refit total (`0.1927 ms`), whereas at 32 rays DXR refit (`0.2170 ms`) slightly edges out Bit-Surfel (`0.2339 ms`). For static scenes or rigid-body TLAS-only transforms (`0.0203 ms`) on RT-core hardware, DXR `RayQuery` is faster and higher accuracy.

---

## Benchmark 2: SM 6.6 64-Bit `InterlockedMin` Visibility Splatting vs 16x16 Tile-Binned Wave Packets vs Native Hardware Triangle Rasterization

All three renderers share the identical 2048x2048 sun shadow map (9-tap PCF), 48x24x36 surfel GI probe grid, 512x512x25 texture array, ACES tonemap (`exposure = 2.0`), and procedural sky (`vsSky`/`psSky` on `hw_tri_raster` at `z = 1.0`). `sm66_atomic64_splat` and `tile_binned_pkt` render the exact same `308,386` anisotropic clipped wave packets; `hw_tri_raster` renders all `262,267` Sponza triangles through the DX12 graphics pipeline with hardware `D32_FLOAT` depth testing.

### Frame Time Comparison (Median ms, 3 Interleaved Rounds x 40 Frames)

| Camera & Resolution | `hw_tri_raster` (ms) | `sm66_atomic64_splat` Total (ms) | `sm66_atomic64` Breakdown (`clr / spl / res`) | `tile_binned_pkt` Total (ms) | `tile_binned_pkt` Breakdown (`bin / res`) | Visible Packets (`sub / med / lrg`) |
|---|---:|---:|---|---:|---|---|
| `courtyard` 1280x800 | **0.212** (±0.003) | **0.304** (±0.005) | `0.009 / 0.250 / 0.045` | 0.321 (±0.005) | `0.069 / 0.251` | `141,053` (`0 / 66,767 / 74,286`) |
| `colonnade` 1280x800 | **0.134** (±0.001) | 0.324 (±0.004) | `0.009 / 0.272 / 0.043` | **0.268** (±0.002) | `0.082 / 0.186` | `128,481` (`0 / 61,220 / 67,261`) |
| `courtyard` 1920x1080 | **0.359** (±0.005) | 0.518 (±0.011) | `0.019 / 0.408 / 0.090` | **0.435** (±0.002) | `0.104 / 0.331` | `141,857` (`0 / 45,793 / 96,064`) |
| `colonnade` 1920x1080 | **0.215** (±0.003) | 0.572 (±0.010) | `0.019 / 0.463 / 0.089` | **0.376** (±0.004) | `0.148 / 0.228` | `130,381` (`0 / 41,425 / 88,956`) |

### Pixel & Depth Accuracy vs `hw_tri_raster` (1280x800 & 1920x1080)

| Camera, Resolution & Renderer | Depth Median Err (mm) | Depth P95 (m) | Depth RMS (m) | Hole (%) | Overhang All Px (%) | Overhang Sky Px (%) | RGB RMSE All Px (Geom Px) | PSNR All Px (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `courtyard` 1280x800 — `sm66_atomic64_splat` | 1.62 | 0.107 | 0.468 | 0.004% | 0.024% | 2.27% | 0.0418 (0.0401) | 27.57 |
| `courtyard` 1280x800 — `tile_binned_pkt` | 1.62 | 0.107 | 0.468 | 0.004% | 0.024% | 2.27% | 0.0418 (0.0401) | 27.58 |
| `colonnade` 1280x800 — `sm66_atomic64_splat` | 1.57 | 0.107 | 0.539 | 0.000% | 0.000% | 0.00% | 0.0209 (0.0209) | 33.60 |
| `colonnade` 1280x800 — `tile_binned_pkt` | 1.57 | 0.107 | 0.539 | 0.000% | 0.000% | 0.00% | 0.0209 (0.0209) | 33.58 |
| `courtyard` 1920x1080 — `sm66_atomic64_splat` | 1.90 | 0.103 | 0.479 | 0.004% | 0.023% | 2.40% | 0.0395 (0.0378) | 28.06 |
| `courtyard` 1920x1080 — `tile_binned_pkt` | 1.90 | 0.103 | 0.479 | 0.004% | 0.023% | 2.40% | 0.0395 (0.0378) | 28.07 |
| `colonnade` 1920x1080 — `sm66_atomic64_splat` | 1.01 | 0.100 | 0.542 | 0.000% | 0.000% | 0.00% | 0.0212 (0.0212) | 33.49 |
| `colonnade` 1920x1080 — `tile_binned_pkt` | 1.02 | 0.100 | 0.542 | 0.000% | 0.000% | 0.00% | 0.0210 (0.0210) | 33.55 |

*Verification renders (`render_hw_tri.ppm`/`.png`, `render_atomic64.ppm`/`.png`, `render_tile_pkt.ppm`/`.png`, and `render_colonnade_*.ppm`/`.png`) confirm matching framing, sky gradient, textures, shadows, and GI across all three renderers. The depth RMS tail (~0.47–0.54 m vs 1.0–1.9 mm median) comes from depth discontinuities along curved foliage/silhouette edges.*

### Findings (Benchmark 2)

1. **Hardware triangle rasterization remains fastest in all 4 cases** (`0.134–0.359 ms`), while native DX12 packet paths close within `1.21x` to `2.00x` of hardware triangles on the faster packet path (`courtyard 1080p`: `0.435` vs `0.359 ms` = `1.21x`; `colonnade 800p`: `0.268` vs `0.134 ms` = `2.00x`).
2. **`sm66_atomic64_splat` vs `tile_binned_pkt` is workload- and resolution-dependent:**
   - At **1280x800 `courtyard`** (lower depth complexity), `sm66_atomic64_splat` (`0.304 ms`) is **5% faster** than `tile_binned_pkt` (`0.321 ms`) because it avoids tile binning, prefix scan, and shared-memory list traversal, with a `0.045 ms` deferred resolve.
   - At **1280x800 `colonnade`** (high pillar overdraw) and **both 1920x1080 views**, **`tile_binned_pkt` is 16% to 34% faster** (`0.268 vs 0.324 ms`, `0.435 vs 0.518 ms`, `0.376 vs 0.572 ms`).
   - **Root cause (measured directly):** On 308k macro-packets covering an interior courtyard, **0 packets are sub-pixel (`<= 1 px`)**, while **67k–96k packets exceed 64 px area** (`> 8x8` px). Macro-packets generate heavy global 64-bit atomic traffic across large overlapping footprints and cannot skip occluded depth layers (and adding a software read-before-atomic early-Z check regressed `colonnade 1080p` splat time from `0.463 ms` to `0.641 ms` by converting posted fire-and-forget L2 atomics into read-stalled warps). By contrast, `tile_binned_pkt`'s 8-bucket front-to-back `WaveActiveAllTrue` early exit skips occluded background pillars cleanly.
