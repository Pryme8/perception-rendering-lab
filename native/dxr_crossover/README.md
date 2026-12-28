# Native RTX 5080 DirectX 12 Crossover & Hybrid Suite (`native/dxr_crossover`)

Self-contained native DirectX 12 (`DXR 1.1` + `HLSL SM 6.6`) benchmark suite answering three hardware-ceiling questions left open by `native/dxr_bench/`:

1. **Test 1 — Chunked Multi-BLAS Dynamic DXR Crossover (`1 → 60` Touched Spatial Chunks/Frame), Fixed-Building Per-Hit Openings, 2D Ray-Budget Sweep (`58k → 1.87M` Rays/Dispatch), & Test 1.5 Bent/Shattered Non-Analytic Geometry** vs `96 KB` Bit-Surfel GI (including real GPU triangle re-voxelization)
2. **Test 2 — Hybrid DXR 1st-Bounce + Bit-Surfel Multi-Bounce & Dynamic Matter** vs **Fair Fixed-Building DXR (`dxr_fixed_bldg_boxblas` & `dxr_fixed_bldg_instboxes`)**, Chunked Dynamic DXR, and Pure Bit-Surfel GI (32 live dynamic objects + wall breaches)
3. **Test 3 — Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives)**: `SM 6.6 64-Bit InterlockedMin` (`24 B` packed Steiner-ellipse **hard-disc splatting**, no blending or phase rule) vs Native Hardware Triangle Rasterization (**shaded** and **unshaded**) vs Hybrid vs `16×16` Tile-Binned Hard-Disc Splatting *(neither side uses mesh shaders, cluster culling, or LoD)*

## Environment & Build

- **GPU:** `NVIDIA GeForce RTX 5080` (`15.60 GB` dedicated VRAM, DXR Tier 1.1, SM 6.6, Int64 atomics, `1 GHz` GPU timestamp counter, WaveMin `32`)
- **Toolchains:** `dxc.exe` (`10.0.22000.0`, `-O3 -WX`, 59 HLSL shaders, `0` warnings), MSVC `cl.exe` (`/O2 /EHsc /std:c++17 /W3 /WX`, `0` warnings)
- **DX12 Debug Layer:** `dxr_crossover.exe --debug` passes with **`0` errors, `0` warnings**
- **Timing protocol:** Explicit GPU P0 boost warmup before each test/mode/density and before heavy sweep points (`>= 64` rps) + 3 interleaved rounds × 40 GPU timestamped iterations (`20` iterations/round at `128`/`256` rps in Test 1.5, `24` in Test 1.4); medians and 3-round spreads reported verbatim in [`RESULTS.json`](./RESULTS.json). *(Core `k = 1, 8, 60` Test 1.5 passes stay tight to `<= 0.0032 ms` everywhere except the degraded `0.41–0.77 ms` `shattered k=8/60` refit traces at `0.0065–0.0089 ms` [`1.1–2.2%`]; all `58k → 934k` ray-sweep BitVox traces stay `<= 0.0036 ms` and `1.87M`-ray `256` rps traces stay `0.0025–0.0167 ms` [`0.2–1.2%`].)*

```powershell
# Clean release benchmark run (writes RESULTS.json + PNG renders)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1

# Full DX12 Debug Layer validation run (asserts 0 errors, 0 warnings)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1 -DebugLayer
```

---

## Test 1: Chunked Multi-BLAS Dynamic DXR (`1 → 60` Chunks), Fixed-Building Per-Hit Openings & 2D Ray-Budget Sweep (`58k → 1.87M`) vs `96 KB` Bit-Surfel GI

Real Khronos Sponza (`262,267` triangles: `227,327` opaque + `34,940` alpha-masked; `7,293` eval surfels; `25` 512² textures) is partitioned across an `8 × 2 × 4` spatial grid into **`60` non-empty BLAS chunks**, each preserving exact 2-geometry opaque + alpha-masked separation and allocated its own non-overlapping scratch slice so all `k` touched BLAS rebuilds/refits execute in parallel before a single UAV barrier + TLAS rebuild.

**Headline Finding (Fixed Building + Analytic Per-Hit Openings):** Adding **`dxr_fixed_bldg_per_hit_openings`** — the frozen monolithic `FAST_TRACE` Sponza BLAS (`0.0000 ms` BLAS rebuild, `allNonOpaque` geometry matching Test 2's `dxr_fixed_bldg_*` baselines, with `geomIdx == 0` opaque fast-commit after passing the sphere test) with actual per-hit analytic sphere rejection inside the `RayQuery` candidate loop for all `k` openings on both primary GI and sun-shadow rays — **eliminates the Bit-Surfel crossover completely** across every tested opening count (`k = 1..60`) and every tested ray budget (`58,344 → 1,867,008` rays/dispatch), both with **`noTlas` (`0.0000 ms` AS update)** and with **`withTlas` (`+0.0396 ms` 25-instance `FAST_BUILD` TLAS rebuild for moving objects; a 1-instance TLAS rebuild is `0.0202 ms`)**. Bit-Surfel GI retains a crossover only against **chunked/monolithic BLAS rebuilds or refits** (when edits cannot be expressed as a short analytic opening list, e.g., arbitrary mesh deformation or voxel/CSG triangle edits).

- **Matched BVH quality:** `DXR Rebuild` totals use trace times measured directly on the **`FAST_BUILD`** 60-chunk TLAS (`chunkedDxrFbTrace`); `DXR Refit` totals use trace times measured directly on the post-refit **`ALLOW_UPDATE`** 60-chunk TLAS (`chunkedDxrUpdTrace`); `dxr_fixed_bldg_per_hit_openings` traces the frozen `FAST_TRACE` building BLAS with all `k` spheres tested per candidate triangle (equal ray count across all `7,293` eval surfels).
- **Zero hidden shadow-map re-renders:** `gShadowMap` stays 100% static (`0.000 ms/frame`); `csBitRelight` uses breach-aware sun shadow testing against the `k` live breaches + `96 KB` live bitfield.

### Static Chunking, Build-Flag & TLAS Overhead + Opening Accuracy Parity
- **Trace Speed (`60` BLAS chunks vs `1` monolithic `FAST_TRACE` BLAS, static `k = 0`):**
  - `8` rays/surfel: `MonoFT = 0.0244 ms` | `FixedOpen(k=0) = 0.0259 ms` | `ChunkFT = 0.0302 ms` (**`1.24×`**) | `ChunkUpd = 0.0318 ms` (**`1.31×`**) | `ChunkFB = 0.0325 ms` (**`1.33×`**)
  - `32` rays/surfel: `MonoFT = 0.0486 ms` | `FixedOpen(k=0) = 0.0536 ms` | `ChunkFT = 0.0606 ms` (**`1.25×`**) | `ChunkUpd = 0.0664 ms` (**`1.37×`**) | `ChunkFB = 0.0685 ms` (**`1.41×`**) | `probeBake = 0.0303 ms`
  - Fixed-building TLAS-only rebuild (`FAST_BUILD`): **`0.0202 ms`** (`1`-instance, spread `0.0000 ms`) | **`0.0396 ms`** (`25`-instance, spread `0.0003 ms`, used for `+TLAS` totals below).
- **Accuracy Parity vs Exact `k`-Opening 512-spp DXR PT GT (proving openings carve geometry, not a no-op):**
  - `k = 0` (static, `32` rps): `0.00346` RGB RMSE across all 5 DXR modes (`MonoFT == ChunkFT == ChunkFB == ChunkUpd == FixedOpen0`), vs `0.01872` for Bit-Surfel GI.
  - `k = 1` (`13` breached eval surfels, GT shift vs static = `0.00056`, `gtLum = 0.1205`): `FixedOpen` RMSE = **`0.00562`** (`8r`, `2.00%`; shad `0.00486`) / **`0.00347`** (`32r`, `1.23%`; shad `0.00299`) vs `BitSurfel` `0.01892` (`6.71%`; shad `0.00662`) / `0.01872` (`6.64%`; shad `0.00573`).
  - `k = 8` (`70` breached eval surfels, GT shift vs static = `0.00423`, `gtLum = 0.1217`): `FixedOpen` RMSE = **`0.00581`** (`8r`, `2.05%`; shad `0.00493`) / **`0.00359`** (`32r`, `1.27%`; shad `0.00303`) vs `BitSurfel` `0.01902` (`6.73%`; shad `0.00663`) / `0.01879` (`6.64%`; shad `0.00571`).
  - `k = 60` (`382` breached eval surfels, GT shift vs static = `0.01217`, `gtLum = 0.1277`): `FixedOpen` RMSE = **`0.00669`** (`8r`, `2.33%`; shad `0.00545`) / **`0.00410`** (`32r`, `1.43%`; shad `0.00335`) vs `BitSurfel` `0.01980` (`6.91%`; shad `0.00731`) / `0.01946` (`6.79%`; shad `0.00625`).
- **VRAM:** Monolithic BLAS(`FT`)+TLAS = `15.47 MB`; Fixed-Openings BLAS(`FT`, non-opaque)+1-inst TLAS = `15.47 MB`; Chunked(60) BLAS(`FT`)+TLAS = `15.66 MB` (`FB` = `13.62 MB`, `ALLOW_UPDATE` = `15.36 MB`, parallel `FB` scratch pool = `8.75 MB`); Bit-Surfel core = **`4.26 MB`** (`96 KB` live 64-bit brick mask).

### Dynamic Crossover Curve (`k` Touched Spatial Chunks / Analytic Openings per Frame, Median `ms`)

| Touched `k` | Touched Tris | FixedOpen Trace (`8r` / `32r`) | **FixedOpen `noTlas` Total (`8r` / `32r`)** | **FixedOpen `+TLAS` Total (`8r` / `32r`)** | DXR Reb Total (`8r` / `32r`) | DXR Refit Total (`8r` / `32r`) | Bit-Surfel Total (`8r` / `32r`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (static) | `0` | `0.0259` / `0.0536` | **`0.0562`** / **`0.0839`** | **`0.0562`** / **`0.0839`** | `0.0606` / `0.0910` | `0.0606` / `0.0910` | `0.1329` / `0.2375` |
| `1` | `4,371` | `0.0268` / `0.0542` | **`0.0572`** / **`0.0846`** | **`0.0968`** / **`0.1242`** | `0.3494` / `0.3854` | `0.1884` / `0.2229` | `0.1416` / `0.2462` |
| `2` | `8,607` | `0.0274` / `0.0544` | **`0.0578`** / **`0.0848`** | **`0.0974`** / **`0.1244`** | `0.3479` / `0.3839` | `0.1883` / `0.2228` | `0.1414` / `0.2464` |
| `4` | `32,102` | `0.0282` / `0.0554` | **`0.0585`** / **`0.0858`** | **`0.0981`** / **`0.1254`** | `0.3952` / `0.4313` | `0.2052` / `0.2397` | `0.1531` / `0.2578` |
| `8` | `61,460` | `0.0294` / `0.0574` | **`0.0598`** / **`0.0877`** | **`0.0993`** / **`0.1273`** | `0.4107` / `0.4467` | `0.2101` / `0.2446` | `0.1566` / `0.2618` |
| `16` | `104,280` | `0.0345` / `0.0679` | **`0.0649`** / **`0.0983`** | **`0.1045`** / **`0.1379`** | `0.4525` / `0.4886` | `0.2132` / `0.2477` | `0.1615` / `0.2673` |
| `32` | `115,011` | `0.0428` / `0.0904` | **`0.0732`** / **`0.1207`** | **`0.1128`** / **`0.1603`** | `0.4588` / `0.4949` | `0.2160` / `0.2505` | `0.1678` / `0.2773` |
| `60` (all) | `262,267` | `0.0659` / `0.1281` | **`0.0963`** / **`0.1585`** | **`0.1359`** / **`0.1981`** | `0.5388` / `0.5748` | `0.2416` / `0.2762` | `0.1798` / `0.2927` |

*(Update breakdown in [`RESULTS.json`](./RESULTS.json): `dxrChunkedRebuildPlusTlas` = `0.2866 → 0.4760 ms`, `dxrChunkedRefitPlusTlas` = `0.1262 → 0.1794 ms`, `bitUpdateDynMulti` = `0.0033 → 0.0157 ms`, `bitRelight` = `0.0179 → 0.0365 ms`, `probeBake` = `0.0303 ms`, `fixedOpenTlas25InstRebuild` = `0.0396 ms`.)*

- **Crossovers `k*` (Bit-Surfel Total <= DXR Total, `k >= 1`):**
  - **vs `dxr_fixed_bldg_per_hit_openings` (`noTlas` AND `+TLAS`, `8r` AND `32r`):** **No crossover up to `k = 60` (`k* = null`)** — Bit-Surfel loses completely. Even with `60` simultaneous spheres linearly scanned on every candidate triangle hit, `dxr_fixed_bldg_per_hit_openings` stays **`1.87×` (`noTlas`) / `1.32×` (`+TLAS`) faster at `8` rps** and **`1.85×` (`noTlas`) / `1.48×` (`+TLAS`) faster at `32` rps** than Bit-Surfel GI (while also achieving `~4.7×` lower GI RMSE at `32` rps).
  - **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `8` rps:** **`k* = 1`** (`0.1416` vs `0.3494 ms`, **`2.47×` faster**; `3.00×` faster at `k = 60`).
  - **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `32` rps:** **`k* = 1`** (`0.2462` vs `0.3854 ms`, **`1.57×` faster**; `1.96×` faster at `k = 60`).
  - **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `8` rps:** **`k* = 1`** (`0.1416` vs `0.1884 ms`, **`1.33×` faster**; `1.34×` faster at `k = 60`).
  - **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `32` rps:** **No crossover up to `k = 60` (`k* = null`)** (`0.2762` vs `0.2927 ms` at `k = 60`), though DXR refit cannot handle topology changes.

### 2D Ray-Budget Sweep (`58k → 1.87M` Rays/Dispatch, `k = 1` Dynamic, `8` Openings & Monolithic Rebuild)

Repeats the `7,293` surfels with stratified 2D hemisphere sampling (`raysPerSurfel ∈ {8, 16, 32, 64, 128, 256}` → `58,344` to `1,867,008` rays/dispatch) using DX12-safe 2D dispatch `(min(groups, 65535), ceil(groups / 65535), 1)` linearized in HLSL (`wid.y * 65535 + wid.x`). Full readback verification at `1,867,008` rays (`58,344` wave chunks) confirms **`0` NaN/Inf/unwritten chunks** across `dxr_static` (`meanLum = 0.1207`), `dxr_fixed_bldg_per_hit_openings` (`1` opening `0.1207`, `8` openings `0.1212`), and `bit_surfel_u32` (`0.1182`).

- **Fixed per-frame dynamic update floors:** `dxr_fixed_open` (`noTlas` = **`0.0000 ms`**, `1`-inst TLAS = `0.0202 ms`, `25`-inst TLAS = **`0.0396 ms`**) | `dxr_chunk1_refit = 0.1262 ms` | `dxr_chunk1_rebuild = 0.2866 ms` | `dxr_mono_rebuild` (`FAST_BUILD` full Sponza + 1-inst TLAS) = **`0.5364 ms`** | `bit_surfel_u32` (`k=1` bit update + breach-aware relight = **`0.0212 ms`**, `k=8` = **`0.0354 ms`**) | `probeBake = 0.0303 ms`.

| Rays / Surfel | Total Rays | `dxr_static` (tr / tot) | **`dxr_fixed_open1` (tr / `noTlas` / `+TLAS`)** | **`dxr_fixed_open8` (tr / `noTlas` / `+TLAS`)** | `dxr_chunk1_refit` (tot) | `dxr_chunk1_rebuild` (tot) | `dxr_mono_rebuild` (tot) | `bit_surfel_u32` (tr / `k1` / `k8`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8` | `58,344` | `0.0246` / `0.0549` | `0.0253` / **`0.0556`** / **`0.0952`** | `0.0271` / **`0.0575`** / **`0.0971`** | `0.1881` | `0.3504` | `0.5925` | `0.0888` / `0.1403` / `0.1546` |
| `16` | `116,688` | `0.0336` / `0.0640` | `0.0362` / **`0.0665`** / **`0.1061`** | `0.0387` / **`0.0691`** / **`0.1087`** | `0.1996` | `0.3626` | `0.6010` | `0.1328` / `0.1844` / `0.1986` |
| `32` | `233,376` | `0.0488` / `0.0791` | `0.0557` / **`0.0861`** / **`0.1257`** | `0.0581` / **`0.0885`** / **`0.1280`** | `0.2226` | `0.3863` | `0.6174` | `0.2162` / `0.2677` / `0.2820` |
| `64` | `466,752` | `0.0747` / `0.1050` | `0.0866` / **`0.1170`** / **`0.1566`** | `0.0918` / **`0.1222`** / **`0.1617`** | `0.2693` | `0.4347` | `0.6460` | `0.3627` / `0.4142` / `0.4284` |
| `128` | `933,504` | `0.1249` / `0.1553` | `0.1494` / **`0.1798`** / **`0.2194`** | `0.1603` / **`0.1907`** / **`0.2303`** | `0.3611` | `0.5301` | `0.7000` | `0.6319` / `0.6835` / `0.6977` |
| `256` | `1,867,008` | `0.2209` / `0.2512` | `0.2738` / **`0.3041`** / **`0.3437`** | `0.2933` / **`0.3237`** / **`0.3633`** | `0.5475` | `0.7218` | `0.8028` | `1.1291` / `1.1806` / `1.1948` |

### Measured Break-Even Ray Counts `R*` (Dynamic DXR Overtakes Bit-Surfel GI)
- **vs `dxr_fixed_bldg_per_hit_openings` (`1` & `8` openings, `noTlas` & `+TLAS`):** **`R* = null` — Bit-Surfel loses its crossover completely** across every tested ray budget (`58k → 1.87M`).
- **vs `dxr_chunk1_refit` (`k = 1`):** **`R* = 146,208` rays/dispatch** (`~20.0` rps)
- **vs `dxr_chunk1_rebuild` (`k = 1`):** **`R* = 521,750` rays/dispatch** (`~71.5` rps)
- **vs `dxr_mono_rebuild`:** **`R* = 972,744` rays/dispatch** (`~133.4` rps)

---

## Test 1.5: Bent & Shattered Geometry (`test1_bent_shattered`) — Non-Analytic Edits Where Per-Hit Openings Cannot Apply

Tests the exact case left to the grid after `dxr_fixed_bldg_per_hit_openings` eliminates analytic-opening crossovers: **two real GPU triangle deformations that a per-hit analytic test cannot express**, run on `k = 1` (`4,371` tris, chunk `25`), `k = 8` (`61,460` tris, chunks `[25, 42, 59, 16, 33, 50, 7, 24]`), and `k = 60` (all `262,267` tris):

- **Mode A — `bent` (topology-preserving continuous non-rigid bend wave; `ALLOW_UPDATE` refit is valid):** `csDeformChunkTris` displaces every vertex in the `k` touched chunks by `(0.55·sin(0.85y+0.7), 0.25·cos(0.55x+0.4), 0.55·sin(0.45x-0.50z+0.9))` and recomputes triangle normals on GPU.
- **Mode B — `shattered` (exploding/tumbling 4-tri shards; wild AABB inflation degrades refit / forces `FAST_BUILD` rebuild):** `csShatterChunkTris` detaches contiguous 4-triangle shards, rotates each by `[0.6, 1.4]` rad around its centroid, displaces it by `[0.6, 1.4]` m along normal + swirl (reflecting outer-shell shards inward if they would exit `[gMin, gMax]` so 100% of shattered geometry stays inside the room volume for both DXR and Bit-Surfel), and recomputes triangle normals on GPU.
- **Honest GPU Update Costs on BOTH Sides:**
  - `dxr_chunk_rebuild`: `csDeform/Shatter` + `k` parallel `FAST_BUILD` chunk BLAS rebuilds + 60-instance TLAS rebuild + `RayQuery` trace (`8r`/`32r`) + `probeBake` (`0.0303 ms`).
  - `dxr_chunk_refit`: `csDeform/Shatter` + `k` parallel `ALLOW_UPDATE` chunk BLAS refits (from static `chunkBlasUpd` topology onto deformed/shattered vertices) + 60-instance TLAS rebuild + **actual post-refit `RayQuery` trace (`8r`/`32r`)** + `probeBake`.
  - `bit_surfel_vox_update` *(ZERO analytic shortcuts, ZERO shadow-map re-renders)*: `csDeform/Shatter` + **real GPU conservative two-tier tiled triangle re-voxelization** (`csBitVoxClear` dirty-brick clear + touched-chunk static masking → `csBitVoxelizeDeformed` direct small/med tris + `csBitVoxPrepLarge` + `csBitVoxelizeLarge` 64-thread parallel tiles for giant tris, exact non-uniform dominant-axis conservative span and area-scaled surfel radii `0.06–0.18 m`, `max largeTiles = 14,036 / 131,072` with zero overflow → `csBitVoxFinalize` 2-level coarse refresh + active-brick compaction → `csBitVoxPrepIndirect`) into the `96 KB` `128×64×96` dynamic bitfield + 6-face oriented dynamic voxel surfels (`gDefVoxFaceMask` + `gDefVoxGeom` + `gDefVoxRad`) + combined dynamic/static relight (`csBitRelightDef` + `csDefVoxRelight` indirect, sharing static-shadow-map + fine-voxel moved-occluder + dynamic-bitfield sun visibility) + `csBitGiU64Def_8/32` + `probeBake`.
- **Accuracy Scoring:** Exact 512-spp 4-bounce DXR PT GT (`csPtGt512`) traced directly on the **rebuilt bent/shattered TLAS**, evaluated on untouched receiver eval surfels outside the touched chunks' expanded `8×2×4` spatial cells (`7,142` / `5,919` for `bent k=1/8`; `7,116` / `5,764` for `shattered k=1/8`, with `2,246–3,005` shadowed interior surfels) and on all `7,293` fixed eval probes at `k = 60` (where every chunk moves).

### Chunk-Sweep Timings (`ms`, Median) & Accuracy vs Exact Bent/Shattered 512-spp PT GT

| Mode & `k` | Touched Tris (`dynB` / `lrgT`) | Deform (`ms`) | DXR Reb (`as` / `tr8,32` / **`tot8,32`**) | DXR Refit (`as` / `tr8,32` / **`tot8,32`**) | Bit-Surfel Vox (`vox` / `rel` / `tr8,32` / **`tot8,32`**) | Scored (`gtShift`) | DXR Reb=Ref RMSE (`8r` / `32r`, `rel32`) | BitVox RMSE (`8r` / `32r`, `rel32`) | Stale-Grid RMSE (`8r` / `32r`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bent` `k=1`** | `4,371` (`231` / `255`) | `0.0016` | `0.2909` / `0.0331,0.0690` / **`0.3560,0.3919`** | `0.1305` / `0.0317,0.0662` / **`0.1942,0.2287`** | `0.0835` / `0.0632` / `0.0930,0.2383` / **`0.2717,0.4170`** | `7,142` (`0.00202`) | `0.00553` / **`0.00347`** (`1.23%`) | `0.01759` / `0.01719` (`6.07%`) | `0.01735` / `0.01701` |
| **`bent` `k=8`** | `61,460` (`1,438` / `1,032`) | `0.0099` | `0.3486` / `0.0319,0.0673` / **`0.4207,0.4561`** | `0.1527` / `0.0297,0.0646` / **`0.2227,0.2576`** | `0.0903` / `0.0996` / `0.0938,0.2365` / **`0.3240,0.4667`** | `5,919` (`0.00524`) | `0.00852` / **`0.00753`** (`2.59%`) | `0.01924` / `0.01893` (`6.52%`) | `0.01821` / `0.01792` |
| **`bent` `k=60`** | `262,267` (`6,710` / `8,298`) | `0.0409` | `0.4809` / `0.0307,0.0671` / **`0.5829,0.6193`** | `0.1988` / `0.0286,0.0648` / **`0.2987,0.3349`** | `0.1214` / `0.1549` / `0.0805,0.1832` / **`0.4281,0.5308`** | `7,293*` (`0.19472`) | `0.01110` / **`0.01024`** (`4.88%`) | `0.05672` / `0.05661` (`26.96%`) | `0.19252` / `0.19241` |
| **`shat` `k=1`** | `4,371` (`545` / `662`) | `0.0019` | `0.2802` / `0.0348,0.0716` / **`0.3473,0.3841`** | `0.1671` / `0.0452,0.0837` / **`0.2447,0.2832`** | `0.1193` / `0.0971` / `0.0948,0.2407` / **`0.3434,0.4893`** | `7,116` (`0.01677`) | `0.00530` / **`0.00341`** (`1.21%`) | `0.01662` / `0.01626` (`5.77%`) | `0.02113` / `0.02103` |
| **`shat` `k=8`** | `61,460` (`2,430` / `2,309`) | `0.0112` | `0.3378` / `0.0396,0.0860` / **`0.4189,0.4653`** | `0.1959` / `0.2899,0.4292` / **`0.5273,0.6666`** | `0.1459` / `0.1566` / `0.0980,0.2397` / **`0.4420,0.5837`** | `5,764` (`0.04142`) | `0.00618` / **`0.00403`** (`1.45%`) | `0.02699` / `0.02660` (`9.57%`) | `0.04184` / `0.04170` |
| **`shat` `k=60`** | `262,267` (`9,236` / `14,036`) | `0.0362` | `0.4886` / `0.0659,0.1744` / **`0.6211,0.7296`** | `0.2611` / `0.4073,0.7661` / **`0.7349,1.0938`** | `0.2202` / `0.2838` / `0.0670,0.1587` / **`0.6376,0.7293`** | `7,293*` (`0.17626`) | `0.01516` / **`0.01028`** (`4.75%`) | `0.10609` / `0.10528` (`48.68%`) | `0.17370` / `0.17367` |

*(\*At `k = 60`, all 60 chunks move, so all `7,293` fixed eval surfel positions are scored as room-wide receiver probes. `dxr_chunk_rebuild` and `dxr_chunk_refit` produce identical RMSE to 5 decimal places because both intersect the exact same deformed/shattered triangles; only BVH traversal speed differs. Shadowed-interior RMSEs in [`RESULTS.json`](./RESULTS.json).)*

### Bent & Shattered Ray-Budget Sweep (`58k → 1.87M` Rays/Dispatch) & Break-Even `R*` (`k = 1` & `k = 8`)

| Config | `58k` (`8r`) Reb / Ref / Bit | `117k` (`16r`) Reb / Ref / Bit | `233k` (`32r`) Reb / Ref / Bit | `467k` (`64r`) Reb / Ref / Bit | `934k` (`128r`) Reb / Ref / Bit | `1.87M` (`256r`) Reb / Ref / Bit | **`R*` vs DXR Refit** | **`R*` vs DXR Rebuild** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bent` `k=1`** | `0.3555` / **`0.1936`** / `0.2715` | `0.3677` / **`0.2054`** / `0.3298` | `0.3921` / **`0.2290`** / `0.4164` | `0.4402` / **`0.2755`** / `0.5675` | `0.5356` / **`0.3676`** / `0.8488` | `0.7242` / **`0.5496`** / `1.3615` | **`null`** *(DXR refit wins all)* | **`187,704`** (`~25.7` rps) |
| **`bent` `k=8`** | `0.4196` / **`0.2224`** / `0.3238` | `0.4324` / **`0.2341`** / `0.3799` | `0.4561` / **`0.2577`** / `0.4681` | `0.5034` / **`0.3029`** / `0.6157` | `0.5974` / **`0.3941`** / `0.8838` | `0.7849` / **`0.5762`** / `1.3953` | **`null`** *(DXR refit wins all)* | **`211,654`** (`~29.0` rps) |
| **`shat` `k=1`** | `0.3465` / **`0.2447`** / `0.3433` | `0.3593` / **`0.2569`** / `0.4033` | `0.3838` / **`0.2841`** / `0.4894` | `0.4335` / **`0.3346`** / `0.6425` | `0.5317` / **`0.4361`** / `0.9257` | `0.7268` / **`0.6323`** / `1.4468` | **`null`** *(DXR refit wins all)* | **`62,276`** (`~8.5` rps) |
| **`shat` `k=8`** | **`0.4185`** / `0.5271` / `0.4422` | **`0.4344`** / `0.5841` / `0.4972` | **`0.4650`** / `0.6691` / `0.5845` | **`0.5244`** / `0.7829` / `0.7399` | **`0.6403`** / `0.9964` / `1.0222` | **`0.8734`** / `1.4331` / `1.5435` | **`758,295`** (`~104.0` rps) | **`null`** *(DXR rebuild wins all)* |

> **Orchestrator's check, 2026-12-28.** Rebuilt from source: every error figure of Test 1.5 is identical and times agree within a few percent. "Everywhere" in the verdict below holds for bent geometry in every case tried, but not for shattered geometry. With other parts of the building damaged (temporary variant, not in this suite), one dense chunk of 26,051 triangles shattering costs the grid 0.282 ms against 0.388 (rebuild) and 0.413 (refit) at 58,000 rays, at 6.3 times the error (0.053 against 0.0085); the two are level by about 228,000 rays. With pieces flying 1.8 to 4.2 m instead of 0.6 to 1.4 m, a refitted tree traces up to 38 times slower than a rebuilt one, and the rebuilt tree stays ahead of the grid or level with it. Table in `PAPER_NOTES.md`.

**Test 1.5 Verdict (Non-Analytic Geometry — Bent & Shattered):**
1. **Smooth continuous deformation (`bent`, refit valid): DXR `ALLOW_UPDATE` refit beats Bit-Surfel + real GPU re-voxelization everywhere** (`R* = null` at both `k = 1` and `k = 8`, and `0.2987 / 0.3349 ms` vs `0.4281 / 0.5308 ms` even at `k = 60`), while delivering **`2.5×–5.5×` lower GI RMSE** (`0.00347` vs `0.01719` at `k = 1`, `0.00753` vs `0.01893` at `k = 8`, `0.01024` vs `0.05661` at `k = 60`). Once real conservative GPU triangle re-voxelization (`0.084–0.121 ms`) + dynamic-voxel relighting (`0.063–0.155 ms`) is paid honestly, the analytic-carve refit crossover disappears completely.
2. **Exploding/tumbling shards (`shattered`, refit BVH degrades wildly): once honest conservative GPU re-voxelization + area-scaled surfel radii are paid, DXR (`refit` at `k = 1`, `FAST_BUILD` rebuild at `k >= 8`) wins or ties everywhere:**
   - At `k = 1`, `dxr_chunk_refit` degrades only `1.17×–1.30×` in trace and beats `bit_surfel_vox_update` everywhere (`0.2447` vs `0.3433 ms` at `58k` rays; `R*_refit = null`; `bit_surfel_vox_update` barely edges `dxr_chunk_rebuild` at `58k` rays with `R*_rebuild = 62,276` rays / `~8.5` rps).
   - At `k = 8`, `dxr_chunk_refit` trace blows up **`7.3×` (`8r`) / `5.0×` (`32r`)** (`0.2899 / 0.4292 ms` vs `0.0396 / 0.0860 ms`), so `bit_surfel_vox_update` beats degraded refit up to **`R*_refit = 758,295` rays (`~104` rps)** — **but the forced `dxr_chunk_rebuild` (`FAST_BUILD`) beats BOTH refit AND `bit_surfel_vox_update` across the entire `58k → 1.87M` sweep (`R*_rebuild = null`: `0.4185` vs `0.4422 ms` at `58k` rays, `0.4650` vs `0.5845 ms` at `233k` rays), at `6.6×` lower 32r RMSE (`0.00403` vs `0.02660`)!**
   - At `k = 60` (whole-scene shatter, `262,267` tris), `dxr_chunk_rebuild` (`0.6211 / 0.7296 ms`) edges `bit_surfel_vox_update` at `8r` (`0.6376 ms`) and ties at `32r` (`0.7293 ms`) — both beating degraded `dxr_chunk_refit` (`0.7349 / 1.0938 ms`) — while `dxr_chunk_rebuild` delivers **`10.2×` lower 32r RMSE** (`0.01028` vs `0.10528`).
3. **Stale-grid RMSE proof:** Whenever geometry changes noticeably shift GT lighting (`gtShift >= 0.016`: all `shattered` cases and `bent k = 60`), real GPU re-voxelization slashes RMSE sharply below the un-updated static grid (`0.01626` vs `0.02103` at `shattered k = 1`, `0.02660` vs `0.04170` at `shattered k = 8`, `0.10528` vs `0.17367` at `shattered k = 60`, and `0.05661` vs `0.19241` at `bent k = 60`). On `bent k = 1` (`gtShift = 0.00202`) and `bent k = 8` (`gtShift = 0.00524`), the GT shift on untouched receivers is well below Bit-Surfel's `~0.017` voxel quantization floor (`+0.00018` / `+0.00101` over the pre-averaged static grid).

---

## Test 2: Hybrid DXR 1st-Bounce + Fair Fixed-Building DXR Comparisons (`32` Live Dynamic Objects)

Evaluated on real Sponza + **32 live dynamic edits/objects** (`24` tumbling colored OBBs + `8` spherical wall/arch breaches overlapping `30` spatial chunks) against a **`512`-spp 4-bounce alpha-tested DXR PT ground truth that includes all 32 dynamic objects** (`2.58 ms`, `2,950` shadowed interior surfels).

Five architectures are compared at both `8` and `32` rays/surfel:
- **`dxr_fixed_bldg_instboxes` *(strongest fair DXR baseline)*:** Frozen static Sponza `FAST_TRACE` BLAS (`0.000 ms` rebuild) + inline `isInAnyBreach` per candidate + **1 frozen unit-box BLAS instanced `24×` via TLAS transforms (`25`-instance `FAST_BUILD` TLAS-only rebuild = `0.0396 ms`)**, tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`dxr_fixed_bldg_boxblas` *(fair fixed-building DXR baseline)*:** Frozen static Sponza `FAST_TRACE` BLAS (`0.000 ms` rebuild) + inline `isInAnyBreach` per candidate + `24`-box dynamic `FAST_BUILD` BLAS rebuild + `2`-instance TLAS rebuild (`0.1261 ms`), tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`dxr_full_2bounce_dynamic` *(chunked rebuild reference)*:** Rebuilds the `30` breach-touched carved `FAST_BUILD` chunk BLASes + `24`-box dynamic BLAS + `61`-instance chunked TLAS (`0.4514 ms`), tracing full 2-bounce `csDxrFull2Bounce8/32`.
- **`bit_surfel_only`:** `0` RT cores, `0.000 ms` shadow-map re-render; updates `96 KB` live + `96 KB` dynamic brick bitfields (`0.0157 ms`), breach-aware static surfel relight (`0.0240 ms`) + dynamic box relight (`0.0115 ms`) + `probeBake` (`0.0303 ms`).
- **`hybrid_dxr1_bitmb`:** Keeps static Sponza in a **100% static 2-geometry (opaque + alpha-masked) `FAST_TRACE` BLAS (`0.000 ms` rebuild)**, injects all 32 dynamic objects into the `96 KB` dynamic brick bitfield (`0.0157 ms`), runs **1st-bounce hardware DXR `RayQuery`** (re-advancing only the `< 2%` of hits inside a breach sphere, keeping `>98%` of opaque hits off the non-opaque slow path) + O(1) dynamic bitfield test + **O(1) `12 B` `RGB9E5` pre-lit multi-bounce radiance lookup** (zero secondary DXR bounces, zero RGB bounce texture fetches, zero BLAS/TLAS rebuilds).

| Method | Rays / Surfel | Trace (`ms`, 3-rd spread) | Dyn Update + Relight + Probe (`ms`) | **Total / Frame (`ms`)** | **RGB RMSE (All)** | **Rel Err (All)** | **RGB RMSE (Shad)** | Incremental AS / GI VRAM (`MB`) | Shared Geom/Tri VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dxr_full_2bounce_dynamic` *(ref)* | 8 | `0.0505` (`0.0014`) | `0.4817` | `0.5322` | `0.0083` | `2.91%` | `0.0082` | `23.04` *(incl. 8.27 MB scratch)* | `19.83` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_boxblas` *(fair)* | 8 | `0.0451` (`0.0004`) | `0.1565` | `0.2015` | **`0.0077`** | **`2.71%`** | **`0.0067`** | `17.39` | `21.03` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_instboxes` *(fair)* | 8 | `0.0442` (`0.0001`) | `0.0700` | `0.1142` | **`0.0077`** | **`2.71%`** | **`0.0067`** | `17.38` | `21.02` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 8 | `0.0931` (`0.0004`) | `0.0815` | `0.1747` | `0.0202` | `7.11%` | `0.0099` | **`6.30`** *(+16.0 MB shMap)* | **`0.00`** |
| **`hybrid_dxr1_bitmb`** | 8 | **`0.0271`** (`0.0003`) | `0.0815` | **`0.1087`** | `0.0093` | `3.28%` | `0.0100` | `21.77` *(0 dyn scratch; +16 MB shMap)* | `21.01` |
| `dxr_full_2bounce_dynamic` *(ref)* | 32 | `0.1253` (`0.0005`) | `0.4817` | `0.6070` | `0.0060` | `2.13%` | `0.0067` | `23.04` *(incl. 8.27 MB scratch)* | `19.83` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_boxblas` *(fair)* | 32 | `0.1075` (`0.0004`) | `0.1565` | `0.2640` | **`0.0050`** | **`1.76%`** | **`0.0046`** | `17.39` | `21.03` *(+25.0 MB atlas)* |
| `dxr_fixed_bldg_instboxes` *(fair)* | 32 | `0.1067` (`0.0004`) | `0.0700` | `0.1767` | **`0.0050`** | **`1.76%`** | **`0.0046`** | `17.38` | `21.02` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 32 | `0.2000` (`0.0016`) | `0.0815` | `0.2815` | `0.0198` | `7.00%` | `0.0094` | **`6.30`** *(+16.0 MB shMap)* | **`0.00`** |
| **`hybrid_dxr1_bitmb`** | 32 | **`0.0556`** (`0.0008`) | `0.0815` | **`0.1372`** | `0.0079` | `2.78%` | `0.0092` | `21.77` *(0 dyn scratch; +16 MB shMap)* | `21.01` |

*(Incremental AS/GI VRAM includes the `1.90 MB` shared probe grid; `Shared Geom/Tri VRAM` is reported separately since the scene's vertex/triangle buffers already exist for rasterization. `hybrid_dxr1_bitmb` eliminates all dynamic BVH scratch and all RGB bounce texture fetches, adding `149 KB` for the dynamic brick bitfield over static BLAS + bit-surfel grid.)*

**Key Finding:** Freezing the static building and instancing the 24 boxes via TLAS transforms (`dxr_fixed_bldg_instboxes`) cuts full 2-bounce DXR dynamic frame time dramatically — from `0.6070 ms` down to `0.1767 ms` at `32` rps (`0.1142 ms` at `8` rps) with `1.76%` rel err. Even against that strongest fair DXR baseline, **`hybrid_dxr1_bitmb` (`0.1372 ms` @ `32` rps, `0.1087 ms` @ `8` rps) stays `1.29×` faster at `32` rps (`1.05×` at `8` rps)** — and `1.92×` faster than `dxr_fixed_bldg_boxblas` (`0.2640 ms`), `4.42×` faster than chunked dynamic DXR (`0.6070 ms`), and `2.05×` faster + `2.51×` more accurate than pure bit-surfel GI (`0.2815 ms`, `7.00%` rel err) — at a modest accuracy trade-off (`2.78%` vs `1.76%` rel err). Visual render: [`render_hybrid_gi.png`](./render_hybrid_gi.png).

---

## Test 3: Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives) — Hard-Disc Splatting vs HW Triangles

Procedural high-frequency displaced sculpted hall (vaulted coffered ceiling, 8 fluted columns, back apse rosette, 3 twisted relief torus statues, side parapets) tessellated at `250k`, `500k`, `1M`, `2M`, and `4M` indexed triangles (`32 B/vert`, `112 MB` total at 4M) and matched 1:1 with **`24 B` packed Steiner-circumellipse hard-disc splats** (`96 MB` total at 4M: `float3` centroid, `22b` Oct11 normal + `10b` tangent angle, `fp16` semi-axes, `RGB9E5` averaged triangle color; strictly hard-edged opaque discs with no blending or phase rule) using identical per-pixel shading (procedural marble veining, analytic 8-column + clerestory soft shadows, multi-lobe analytic GI, ACES tonemap). To separate shading cost from raw rasterization overhead, we also report **`hw_tri_raster_unshaded`** (`psMicroTriUnshaded`, flat vertex color, zero shadow/marble/GI ALU). **Scope note:** neither triangle rasterization nor hard-disc splatting uses mesh shaders, cluster culling, or LoD.

### `1280 × 800` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` (shaded) | `hw_tri_raster_unshaded` (flat) | `sm66_atomic64_splat` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_hard_disc` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.3%` | `0.8%` | `71.2%` | `27.7%` | **`0.037`** | `0.022` | `0.104` (`0.008/0.079/0.017`) | `0.184` | `0.177` |
| `500k` | `1.2%` | `5.6%` | `79.9%` | `13.3%` | **`0.050`** | `0.033` | `0.112` (`0.008/0.087/0.017`) | `0.254` | `0.275` |
| `1M` | `3.4%` | `24.3%` | `66.5%` | `5.8%` | **`0.072`** | `0.050` | `0.114` (`0.009/0.089/0.017`) | `0.340` | `0.442` |
| `2M` | `11.6%` | `45.3%` | `42.4%` | `0.7%` | **`0.114`** | `0.087` | `0.117` (`0.009/0.092/0.017`) | `0.391` | `0.755` |
| `4M` | **`35.0%`** | **`40.1%`** | `24.9%` | `0.0%` | `0.199` | `0.172` | **`0.158`** (`0.009/0.129/0.021`) | `0.476` | `1.316` |

### `1920 × 1080` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` (shaded) | `hw_tri_raster_unshaded` (flat) | `sm66_atomic64_splat` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_hard_disc` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.1%` | `0.1%` | `54.9%` | `44.9%` | **`0.061`** | `0.033` | `0.181` (`0.017/0.132/0.033`) | `0.237` | `0.220` |
| `500k` | `0.3%` | `1.0%` | `71.4%` | `27.2%` | **`0.074`** | `0.045` | `0.199` (`0.017/0.150/0.033`) | `0.317` | `0.301` |
| `1M` | `1.1%` | `6.6%` | `78.0%` | `14.3%` | **`0.101`** | `0.067` | `0.216` (`0.017/0.166/0.033`) | `0.455` | `0.448` |
| `2M` | `3.4%` | `27.9%` | `62.6%` | `6.1%` | **`0.146`** | `0.103` | `0.229` (`0.017/0.179/0.033`) | `0.622` | `0.718` |
| `4M` | `13.4%` | `44.7%` | `41.1%` | `0.8%` | **`0.234`** | `0.184` | `0.256` (`0.017/0.202/0.037`) | `0.792` | `1.241` |

### Accuracy vs `hw_tri_raster` (`1280 × 800` and `1920 × 1080`)
All three hard-disc splatting renderers (`sm66_atomic64_splat`, `hybrid_atomic64_small_tile_large`, and `tile_binned_hard_disc`) agree to 4 decimal places thanks to exact Steiner circumellipses and race-free synchronization:
- **`1M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = `0.0167` (`35.54 dB`) / `0.0164` (`35.69 dB`), depth median = `1.27 mm` / `1.26 mm`, holes = **`0.0000%`** across all three renderers.
- **`4M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = **`0.0095` (`40.44 dB`)** / **`0.0094` (`40.54 dB`)**, depth median = **`0.30 mm`** / **`0.30 mm`**, depth RMS = `0.107 m` / `0.108 m`, holes = **`0.0000%`** (`1280×800`) and **`0.00005%`** (`1` grazing silhouette pixel out of `2.07M` at `1920×1080`) across all three renderers. Verification renders: [`render_micro_4m_tri.png`](./render_micro_4m_tri.png) vs [`render_micro_4m_atomic64.png`](./render_micro_4m_atomic64.png).

### Crossover Verdict (`N*`)
1. **`sm66_atomic64_splat` vs `hw_tri_raster` (shaded) & `hw_tri_raster_unshaded` (flat):**
   - **At `1280 × 800`:**
     - **Shaded crossover:** `sm66_atomic64_splat` overtakes RTX 5080 hardware triangle rasterization at **`N* ≈ 2.14M`** primitives (when `~57%–75%` of visible primitives shrink to `<= 2×2 px`), reaching **`0.158 ms` vs `0.199 ms` (`1.26×` faster)** at `4M` primitives.
     - **Unshaded crossover:** Even against flat-color `hw_tri_raster_unshaded` (`0.172 ms` at 4M), full shaded `sm66_atomic64_splat` (`0.158 ms`) still overtakes at **`N* ≈ 3.35M`** primitives, while visibility-only `clear + splat` (`0.138 ms` at 4M) overtakes at **`N* ≈ 2.54M`** primitives — confirming the crossover is driven by `2×2` hardware pixel-quad / rasterizer sub-pixel inefficiency, not pixel-shader ALU alone.
   - **At `1920 × 1080`:** **No crossover up to `4M` (`N* = null`)** for either shaded (`0.234` vs `0.256 ms`, `1.09×`) or unshaded (`0.184` vs `0.256 ms`, `1.39×`), because `4M` at 1080p reaches the same sub-pixel fraction (`58.1% <= 2×2 px`) as `2M` at 800p (`56.9% <= 2×2 px`).
2. **`sm66_atomic64_splat` vs `tile_binned_hard_disc`:** `sm66_atomic64_splat` wins across the entire `250k → 4M` sweep (`N* = 250k`), reaching **`8.3×` faster at `4M` (`1280×800`: `0.158 ms` vs `1.316 ms`)** and **`4.8×` faster at `4M` (`1920×1080`: `0.256 ms` vs `1.241 ms`)**.
