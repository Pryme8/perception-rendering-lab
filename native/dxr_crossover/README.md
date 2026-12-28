# Native RTX 5080 DirectX 12 Crossover & Hybrid Suite (`native/dxr_crossover`)

Self-contained native DirectX 12 (`DXR 1.1` + `HLSL SM 6.6`) benchmark suite answering three hardware-ceiling questions left open by `native/dxr_bench/`:

1. **Test 1 — Chunked Multi-BLAS Dynamic DXR Crossover (`1 → 60` Touched Spatial Chunks/Frame) & 2D Ray-Budget Sweep (`58k → 1.87M` Rays/Dispatch) vs `96 KB` Bit-Surfel GI**
2. **Test 2 — Hybrid DXR 1st-Bounce + Bit-Surfel Multi-Bounce & Dynamic Matter** vs **Fair Fixed-Building DXR (`dxr_fixed_bldg_boxblas` & `dxr_fixed_bldg_instboxes`)**, Chunked Dynamic DXR, and Pure Bit-Surfel GI (32 live dynamic objects + wall breaches)
3. **Test 3 — Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives)**: `SM 6.6 64-Bit InterlockedMin` (`24 B` packed Steiner-ellipse **hard-disc splatting**, no blending or phase rule) vs Native Hardware Triangle Rasterization (**shaded** and **unshaded**) vs Hybrid vs `16×16` Tile-Binned Hard-Disc Splatting *(neither side uses mesh shaders, cluster culling, or LoD)*

## Environment & Build

- **GPU:** `NVIDIA GeForce RTX 5080` (`15.60 GB` dedicated VRAM, DXR Tier 1.1, SM 6.6, Int64 atomics, `1 GHz` GPU timestamp counter, WaveMin `32`)
- **Toolchains:** `dxc.exe` (`10.0.22000.0`, `-O3 -WX`, 43 HLSL shaders, `0` warnings), MSVC `cl.exe` (`/O2 /EHsc /std:c++17 /W3 /WX`, `0` warnings)
- **DX12 Debug Layer:** `dxr_crossover.exe --debug` passes with **`0` errors, `0` warnings**
- **Timing protocol:** Explicit GPU P0 boost warmup before each test/density (re-locking clocks after CPU mesh generation pauses) + 3 interleaved rounds × 40 GPU timestamped iterations (`24` iterations/round at `128`/`256` rps in the ray-budget sweep); medians and 3-round spreads reported verbatim in [`RESULTS.json`](./RESULTS.json). *(Desktop WDDM preemption occasionally elevates `mean`/`p90` on individual dispatches; 3-round medians stay tight to `< 0.009 ms` across almost every row.)*

```powershell
# Clean release benchmark run (writes RESULTS.json + PNG renders)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1

# Full DX12 Debug Layer validation run (asserts 0 errors, 0 warnings)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1 -DebugLayer
```

---

## Test 1: Chunked Multi-BLAS Dynamic DXR (`1 → 60` Chunks) & 2D Ray-Budget Sweep (`58k → 1.87M`) vs `96 KB` Bit-Surfel GI

Real Khronos Sponza (`262,267` triangles: `227,327` opaque + `34,940` alpha-masked; `7,293` eval surfels; `25` 512² textures) is partitioned across an `8 × 2 × 4` spatial grid into **`60` non-empty BLAS chunks**, each preserving exact 2-geometry opaque + alpha-masked separation and allocated its own non-overlapping scratch slice so all `k` touched BLAS rebuilds/refits execute in parallel before a single UAV barrier + TLAS rebuild.

- **Matched BVH quality:** `DXR Rebuild` totals use trace times measured directly on the **`FAST_BUILD`** 60-chunk TLAS (`chunkedDxrFbTrace`); `DXR Refit` totals use trace times measured directly on the post-refit **`ALLOW_UPDATE`** 60-chunk TLAS (`chunkedDxrUpdTrace`).
- **Zero hidden shadow-map re-renders:** `gShadowMap` stays 100% static (`0.000 ms/frame`); `csBitRelight` uses breach-aware sun shadow testing against the `k` live breaches + `96 KB` live bitfield.

### Static Chunking & Build-Flag Cost + VRAM
- **Trace Speed (`60` BLAS chunks vs `1` monolithic `FAST_TRACE` BLAS):**
  - `8` rays/surfel: `MonoFT = 0.0255 ms` | `ChunkFT = 0.0308 ms` (**`1.21×`**) | `ChunkUpd = 0.0315 ms` (**`1.24×`**) | `ChunkFB = 0.0330 ms` (**`1.30×`**)
  - `32` rays/surfel: `MonoFT = 0.0484 ms` | `ChunkFT = 0.0608 ms` (**`1.26×`**) | `ChunkUpd = 0.0660 ms` (**`1.36×`**) | `ChunkFB = 0.0688 ms` (**`1.42×`**) | `probeBake = 0.0304 ms`
  - Accuracy parity vs 512-spp DXR PT GT (`32` rps): `0.00346` RGB RMSE across all 4 DXR modes (`MonoFT == ChunkFT == ChunkFB == ChunkUpd`), vs `0.01872` for Bit-Surfel GI.
- **VRAM:** Monolithic BLAS(`FT`)+TLAS = `15.47 MB`; Chunked(60) BLAS(`FT`)+TLAS = `15.66 MB` (`FB` = `13.62 MB`, `ALLOW_UPDATE` = `15.36 MB`, parallel `FB` scratch pool = `8.75 MB`); Bit-Surfel core = **`4.26 MB`** (`96 KB` live 64-bit brick mask).

### Dynamic Crossover Curve (`k` Touched Spatial Chunks/Frame, Median `ms`)

| Touched Chunks `k` | Touched Tris | DXR Rebuild+TLAS (`FB`) | DXR Refit+TLAS | Bit `UpdateDyn` | Bit `Relight` (breach-aware) | DXR Reb Total (`8r` / `32r`) | DXR Refit Total (`8r` / `32r`) | Bit-Surfel Total (`8r` / `32r`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (static) | `0` | `0.0000` | `0.0000` | `0.0012` | `0.0126` | **`0.0612`** / **`0.0912`** | **`0.0612`** / **`0.0912`** | `0.1327` / `0.2365` |
| `1` | `4,371` | `0.2862` | `0.1264` | `0.0033` | `0.0178` | `0.3496` / `0.3854` | `0.1883` / **`0.2228`** | **`0.1417`** / `0.2453` |
| `2` | `8,607` | `0.2846` | `0.1264` | `0.0034` | `0.0179` | `0.3480` / `0.3838` | `0.1883` / **`0.2228`** | **`0.1418`** / `0.2458` |
| `4` | `32,102` | `0.3322` | `0.1420` | `0.0036` | `0.0289` | `0.3956` / `0.4314` | `0.2039` / **`0.2384`** | **`0.1530`** / `0.2570` |
| `8` | `61,460` | `0.3463` | `0.1479` | `0.0060` | `0.0294` | `0.4097` / `0.4455` | `0.2098` / **`0.2443`** | **`0.1564`** / `0.2613` |
| `16` | `104,280` | `0.3887` | `0.1518` | `0.0086` | `0.0307` | `0.4521` / `0.4879` | `0.2137` / **`0.2481`** | **`0.1616`** / `0.2673` |
| `32` | `115,011` | `0.3960` | `0.1538` | `0.0108` | `0.0327` | `0.4594` / `0.4952` | `0.2157` / **`0.2502`** | **`0.1670`** / `0.2761` |
| `60` (all) | `262,267` | `0.4737` | `0.1804` | `0.0157` | `0.0365` | `0.5370` / `0.5729` | `0.2423` / **`0.2768`** | **`0.1795`** / `0.2916` |

- **Crossovers `k*` (Bit-Surfel Total <= Chunked DXR Total):**
  - **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `8` rps:** **`k* = 1`** (`0.1417` vs `0.3496 ms`, **`2.47×` faster**; `2.99×` faster at `k = 60`).
  - **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `32` rps:** **`k* = 1`** (`0.2453` vs `0.3854 ms`, **`1.57×` faster**; `1.96×` faster at `k = 60`).
  - **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `8` rps:** **`k* = 1`** (`0.1417` vs `0.1883 ms`, **`1.33×` faster**; `1.35×` faster at `k = 60`).
  - **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `32` rps:** **No crossover up to `k = 60` (`k* = null`)** once breach-aware sun relighting is honestly included (`0.2768` vs `0.2916 ms` at `k = 60`), though DXR refit cannot handle topology changes such as wall breaches or destruction.

### 2D Ray-Budget Sweep (`58k → 1.87M` Rays/Dispatch, `k = 1` Dynamic vs Monolithic Rebuild)

Repeats the `7,293` surfels with stratified 2D hemisphere sampling (`raysPerSurfel ∈ {8, 16, 32, 64, 128, 256}` → `58,344` to `1,867,008` rays/dispatch) using DX12-safe 2D dispatch `(min(groups, 65535), ceil(groups / 65535), 1)` linearized in HLSL (`wid.y * 65535 + wid.x`). Full readback verification at `1,867,008` rays (`58,344` wave chunks) confirms **`0` NaN/Inf/unwritten chunks** for both DXR (`meanLum = 0.1207`) and Bit-Surfel (`meanLum = 0.1182`).

- **Fixed per-frame dynamic update floors (`k = 1`):** `dxr_chunk1_refit = 0.1257 ms` | `dxr_chunk1_rebuild = 0.2850 ms` | `dxr_mono_rebuild` (`FAST_BUILD` full Sponza + 1-inst TLAS) = **`0.5378 ms`** (`spread = 0.0034 ms`) | `bit_surfel_u32` (`k=1` bit update + breach-aware relight) = **`0.0213 ms`** | `probeBake = 0.0305 ms`.

| Rays / Surfel | Total Rays | `dxr_static` (trace / total) | `dxr_chunk1_refit` (trace / total) | `dxr_chunk1_rebuild` (trace / total) | `dxr_mono_rebuild` (trace / total) | `bit_surfel_u32` (trace / total) |
|---:|---:|---:|---:|---:|---:|---:|
| `8` | `58,344` | `0.0247` / `0.0552` | `0.0313` / `0.1875` | `0.0330` / `0.3485` | `0.0259` / `0.5942` | `0.0888` / **`0.1405`** |
| `16` | `116,688` | `0.0337` / `0.0642` | `0.0435` / `0.1997` | `0.0453` / `0.3608` | `0.0357` / `0.6040` | `0.1320` / **`0.1837`** |
| `32` | `233,376` | `0.0495` / `0.0800` | `0.0663` / **`0.2225`** | `0.0694` / `0.3850` | `0.0532` / `0.6215` | `0.2153` / `0.2670` |
| `64` | `466,752` | `0.0759` / `0.1064` | `0.1124` / **`0.2686`** | `0.1180` / `0.4335` | `0.0837` / `0.6519` | `0.3622` / `0.4140` |
| `128` | `933,504` | `0.1253` / `0.1558` | `0.2051` / **`0.3613`** | `0.2133` / **`0.5288`** | `0.1388` / `0.7071` | `0.6308` / `0.6825` |
| `256` | `1,867,008` | `0.2199` / `0.2504` | `0.3889` / **`0.5451`** | `0.4047` / **`0.7202`** | `0.2383` / **`0.8066`** | `1.1275` / `1.1792` |

### Measured Break-Even Ray Counts `R*` (Dynamic DXR Overtakes Bit-Surfel GI @ `k = 1`)
- **vs `dxr_chunk1_refit`:** **`R* = 147,449` rays/dispatch** (`~20.2` rps)
- **vs `dxr_chunk1_rebuild`:** **`R* = 519,303` rays/dispatch** (`~71.2` rps)
- **vs `dxr_mono_rebuild`:** **`R* = 991,150` rays/dispatch** (`~135.9` rps)

**Key Finding:** Bit-Surfel GI wins in the low-to-medium dynamic ray regime where BVH rebuild overhead dominates (`< 147k` rays vs 1-chunk refit, `< 519k` rays vs 1-chunk rebuild, `< 991k` rays vs monolithic rebuild). Above `~1M` rays/dispatch on RTX 5080, hardware RT cores amortize even a full monolithic Sponza rebuild (`0.8066 ms` vs `1.1792 ms` at `1.87M` rays).

---

## Test 2: Hybrid DXR 1st-Bounce + Fair Fixed-Building DXR Comparisons (`32` Live Dynamic Objects)

Evaluated on real Sponza + **32 live dynamic edits/objects** (`24` tumbling colored OBBs + `8` spherical wall/arch breaches overlapping `30` spatial chunks) against a **`512`-spp 4-bounce alpha-tested DXR PT ground truth that includes all 32 dynamic objects** (`2.57 ms`, `2,950` shadowed interior surfels).

Five architectures are compared at both `8` and `32` rays/surfel:
- **`dxr_fixed_bldg_instboxes` *(strongest fair DXR baseline)*:** Frozen static Sponza `FAST_TRACE` BLAS (`0.000 ms` rebuild) + inline `isInAnyBreach` per candidate + **1 frozen unit-box BLAS instanced `24×` via TLAS transforms (`25`-instance `FAST_BUILD` TLAS-only rebuild = `0.0404 ms`)**, tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`dxr_fixed_bldg_boxblas` *(fair fixed-building DXR baseline)*:** Frozen static Sponza `FAST_TRACE` BLAS (`0.000 ms` rebuild) + inline `isInAnyBreach` per candidate + `24`-box dynamic `FAST_BUILD` BLAS rebuild + `2`-instance TLAS rebuild (`0.1264 ms`), tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`dxr_full_2bounce_dynamic` *(chunked rebuild reference)*:** Rebuilds the `30` breach-touched carved `FAST_BUILD` chunk BLASes + `24`-box dynamic BLAS + `61`-instance chunked TLAS (`0.4521 ms`), tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`bit_surfel_only`:** `0` RT cores, `0.000 ms` shadow-map re-render; updates `96 KB` live + `96 KB` dynamic brick bitfields (`0.0156 ms`), breach-aware static surfel relight (`0.0238 ms`) + dynamic box relight (`0.0116 ms`) + `probeBake` (`0.0305 ms`).
- **`hybrid_dxr1_bitmb`:** Keeps static Sponza in a **100% static 2-geometry (opaque + alpha-masked) `FAST_TRACE` BLAS (`0.000 ms` rebuild)**, injects all 32 dynamic objects into the `96 KB` dynamic brick bitfield (`0.0156 ms`), runs **1st-bounce hardware DXR `RayQuery`** (re-advancing only the `< 2%` of hits inside a breach sphere, keeping `>98%` of opaque hits off the non-opaque slow path) + O(1) dynamic bitfield test + **O(1) `12 B` `RGB9E5` pre-lit multi-bounce radiance lookup** (zero secondary DXR bounces, zero RGB bounce texture fetches, zero BLAS/TLAS rebuilds).

| Method | Rays / Surfel | Trace (`ms`, 3-rd spread) | Dyn Update + Relight + Probe (`ms`) | **Total / Frame (`ms`)** | **RGB RMSE (All)** | **Rel Err (All)** | **RGB RMSE (Shad)** | Incremental AS / GI VRAM (`MB`) | Shared Geom/Tri VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dxr_full_2bounce_dynamic` *(ref)* | 8 | `0.0502` (`0.0004`) | `0.4826` | `0.5328` | `0.0082` | `2.91%` | `0.0082` | `23.04` *(incl. 8.27 MB scratch)* | `19.83` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_boxblas` *(fair)* | 8 | `0.0451` (`0.0004`) | `0.1569` | `0.2020` | **`0.0077`** | **`2.71%`** | **`0.0067`** | `17.39` | `21.03` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_instboxes` *(fair)* | 8 | `0.0440` (`0.0003`) | `0.0709` | `0.1149` | **`0.0077`** | **`2.71%`** | **`0.0067`** | `17.38` | `21.02` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 8 | `0.0931` (`0.0007`) | `0.0815` | `0.1746` | `0.0201` | `7.11%` | `0.0099` | **`6.30`** *(+16.0 MB shMap)* | **`0.00`** |
| **`hybrid_dxr1_bitmb`** | 8 | **`0.0268`** (`0.0004`) | `0.0815` | **`0.1082`** | `0.0093` | `3.28%` | `0.0100` | `21.77` *(0 dyn scratch; +16 MB shMap)* | `21.01` |
| `dxr_full_2bounce_dynamic` *(ref)* | 32 | `0.1255` (`0.0015`) | `0.4826` | `0.6081` | `0.0060` | `2.13%` | `0.0067` | `23.04` *(incl. 8.27 MB scratch)* | `19.83` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_boxblas` *(fair)* | 32 | `0.1072` (`0.0003`) | `0.1569` | `0.2640` | **`0.0050`** | **`1.76%`** | **`0.0046`** | `17.39` | `21.03` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_instboxes` *(fair)* | 32 | `0.1068` (`0.0006`) | `0.0709` | `0.1777` | **`0.0050`** | **`1.76%`** | **`0.0046`** | `17.38` | `21.02` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 32 | `0.2006` (`0.0004`) | `0.0815` | `0.2821` | `0.0199` | `7.00%` | `0.0094` | **`6.30`** *(+16.0 MB shMap)* | **`0.00`** |
| **`hybrid_dxr1_bitmb`** | 32 | **`0.0551`** (`0.0007`) | `0.0815` | **`0.1366`** | `0.0079` | `2.78%` | `0.0092` | `21.77` *(0 dyn scratch; +16 MB shMap)* | `21.01` |

*(Incremental AS/GI VRAM includes the `1.90 MB` shared probe grid; `Shared Geom/Tri VRAM` is reported separately since the scene's vertex/triangle buffers already exist for rasterization. `hybrid_dxr1_bitmb` eliminates all dynamic BVH scratch and all RGB bounce texture fetches, adding `149 KB` for the dynamic brick bitfield over static BLAS + bit-surfel grid.)*

**Key Finding:** Freezing the static building and instancing the 24 boxes via TLAS transforms (`dxr_fixed_bldg_instboxes`) cuts full 2-bounce DXR dynamic frame time dramatically — from `0.6081 ms` down to `0.1777 ms` at `32` rps (`0.1149 ms` at `8` rps) with `1.76%` rel err. Even against that strongest fair DXR baseline, **`hybrid_dxr1_bitmb` (`0.1366 ms` @ `32` rps, `0.1082 ms` @ `8` rps) stays `1.30×` faster at `32` rps (`1.06×` at `8` rps)** — and `1.93×` faster than `dxr_fixed_bldg_boxblas` (`0.2640 ms`), `4.45×` faster than chunked dynamic DXR (`0.6081 ms`), and `2.07×` faster + `2.52×` more accurate than pure bit-surfel GI (`0.2821 ms`, `7.00%` rel err) — at a modest accuracy trade-off (`2.78%` vs `1.76%` rel err). Visual render: [`render_hybrid_gi.png`](./render_hybrid_gi.png).

---

## Test 3: Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives) — Hard-Disc Splatting vs HW Triangles

Procedural high-frequency displaced sculpted hall (vaulted coffered ceiling, 8 fluted columns, back apse rosette, 3 twisted relief torus statues, side parapets) tessellated at `250k`, `500k`, `1M`, `2M`, and `4M` indexed triangles (`32 B/vert`, `112 MB` total at 4M) and matched 1:1 with **`24 B` packed Steiner-circumellipse hard-disc splats** (`96 MB` total at 4M: `float3` centroid, `22b` Oct11 normal + `10b` tangent angle, `fp16` semi-axes, `RGB9E5` averaged triangle color; strictly hard-edged opaque discs with no blending or phase rule) using identical per-pixel shading (procedural marble veining, analytic 8-column + clerestory soft shadows, multi-lobe analytic GI, ACES tonemap). To separate shading cost from raw rasterization overhead, we also report **`hw_tri_raster_unshaded`** (`psMicroTriUnshaded`, flat vertex color, zero shadow/marble/GI ALU). **Scope note:** neither triangle rasterization nor hard-disc splatting uses mesh shaders, cluster culling, or LoD.

### `1280 × 800` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` (shaded) | `hw_tri_raster_unshaded` (flat) | `sm66_atomic64_splat` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_hard_disc` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.3%` | `0.8%` | `71.2%` | `27.7%` | **`0.036`** | `0.022` | `0.105` (`0.008/0.080/0.017`) | `0.185` | `0.176` |
| `500k` | `1.2%` | `5.6%` | `79.9%` | `13.3%` | **`0.049`** | `0.033` | `0.112` (`0.008/0.087/0.017`) | `0.250` | `0.271` |
| `1M` | `3.4%` | `24.3%` | `66.5%` | `5.8%` | **`0.072`** | `0.050` | `0.114` (`0.009/0.089/0.017`) | `0.336` | `0.439` |
| `2M` | `11.6%` | `45.3%` | `42.4%` | `0.7%` | **`0.113`** | `0.087` | `0.117` (`0.009/0.092/0.017`) | `0.392` | `0.751` |
| `4M` | **`35.0%`** | **`40.1%`** | `24.9%` | `0.0%` | `0.199` | `0.172` | **`0.158`** (`0.009/0.129/0.021`) | `0.473` | `1.322` |

### `1920 × 1080` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` (shaded) | `hw_tri_raster_unshaded` (flat) | `sm66_atomic64_splat` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_hard_disc` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.1%` | `0.1%` | `54.9%` | `44.9%` | **`0.060`** | `0.033` | `0.182` (`0.016/0.133/0.033`) | `0.236` | `0.219` |
| `500k` | `0.3%` | `1.0%` | `71.4%` | `27.2%` | **`0.074`** | `0.045` | `0.199` (`0.016/0.150/0.033`) | `0.316` | `0.299` |
| `1M` | `1.1%` | `6.6%` | `78.0%` | `14.3%` | **`0.100`** | `0.067` | `0.216` (`0.017/0.167/0.033`) | `0.453` | `0.446` |
| `2M` | `3.4%` | `27.9%` | `62.6%` | `6.1%` | **`0.145`** | `0.102` | `0.228` (`0.017/0.178/0.033`) | `0.622` | `0.719` |
| `4M` | `13.4%` | `44.7%` | `41.1%` | `0.8%` | **`0.233`** | `0.184` | `0.256` (`0.017/0.202/0.037`) | `0.797` | `1.246` |

### Accuracy vs `hw_tri_raster` (`1280 × 800` and `1920 × 1080`)
All three hard-disc splatting renderers (`sm66_atomic64_splat`, `hybrid_atomic64_small_tile_large`, and `tile_binned_hard_disc`) agree to 4 decimal places thanks to exact Steiner circumellipses and race-free synchronization:
- **`1M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = `0.0167` (`35.54 dB`) / `0.0164` (`35.69 dB`), depth median = `1.27 mm` / `1.26 mm`, holes = **`0.0000%`** across all three renderers.
- **`4M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = **`0.0095` (`40.44 dB`)** / **`0.0094` (`40.54 dB`)**, depth median = **`0.30 mm`** / **`0.30 mm`**, depth RMS = `0.107 m` / `0.108 m`, holes = **`0.0000%`** (`1280×800`) and **`0.00005%`** (`1` grazing silhouette pixel out of `2.07M` at `1920×1080`) across all three renderers. Verification renders: [`render_micro_4m_tri.png`](./render_micro_4m_tri.png) vs [`render_micro_4m_atomic64.png`](./render_micro_4m_atomic64.png).

### Crossover Verdict (`N*`)
1. **`sm66_atomic64_splat` vs `hw_tri_raster` (shaded) & `hw_tri_raster_unshaded` (flat):**
   - **At `1280 × 800`:**
     - **Shaded crossover:** `sm66_atomic64_splat` overtakes RTX 5080 hardware triangle rasterization at **`N* ≈ 2.17M`** primitives (when `~57%–75%` of visible primitives shrink to `<= 2×2 px`), reaching **`0.158 ms` vs `0.199 ms` (`1.26×` faster)** at `4M` primitives (`3`-round spreads `<= 0.001 ms`).
     - **Unshaded crossover:** Even against flat-color `hw_tri_raster_unshaded` (`0.172 ms` at 4M), full shaded `sm66_atomic64_splat` (`0.158 ms`) still overtakes at **`N* ≈ 3.36M`** primitives, while visibility-only `clear + splat` (`0.138 ms` at 4M) overtakes at **`N* ≈ 2.54M`** primitives — confirming the crossover is driven by `2×2` hardware pixel-quad / rasterizer sub-pixel inefficiency, not pixel-shader ALU alone.
   - **At `1920 × 1080`:** **No crossover up to `4M` (`N* = null`)** for either shaded (`0.233` vs `0.256 ms`, `1.10×`) or unshaded (`0.184` vs `0.256 ms`, `1.39×`), because `4M` at 1080p reaches the same sub-pixel fraction (`58.1% <= 2×2 px`) as `2M` at 800p (`56.9% <= 2×2 px`).
2. **`sm66_atomic64_splat` vs `tile_binned_hard_disc`:** `sm66_atomic64_splat` wins across the entire `250k → 4M` sweep (`N* = 250k`), reaching **`8.36×` faster at `4M` (`1280×800`: `0.158 ms` vs `1.322 ms`)** and **`4.87×` faster at `4M` (`1920×1080`: `0.256 ms` vs `1.246 ms`)**.
