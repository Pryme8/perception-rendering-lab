# Native RTX 5080 DirectX 12 Crossover & Hybrid Suite (`native/dxr_crossover`)

Self-contained native DirectX 12 (`DXR 1.1` + `HLSL SM 6.6`) benchmark suite answering three hardware-ceiling questions left open by `native/dxr_bench/`:

1. **Test 1 — Chunked Multi-BLAS Dynamic DXR Crossover (`1 → 60` Touched Spatial Chunks/Frame) vs `96 KB` Bit-Surfel GI**
2. **Test 2 — Hybrid DXR 1st-Bounce + Bit-Surfel Multi-Bounce & Dynamic Matter** (32 live dynamic objects + wall breaches)
3. **Test 3 — Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives)**: `SM 6.6 64-Bit InterlockedMin` (`24 B` packed Steiner-ellipse wave packets) vs Native Hardware Triangle Rasterization vs Nanite-Style Hybrid vs `16×16` Tile-Binned Wave Packets

## Environment & Build

- **GPU:** `NVIDIA GeForce RTX 5080` (`15.60 GB` dedicated VRAM, DXR Tier 1.1, SM 6.6, Int64 atomics, `1 GHz` GPU timestamp counter, WaveMin `32`)
- **Toolchains:** `dxc.exe` (`10.0.22000.0`, `-O3 -WX`, 40 HLSL shaders, `0` warnings), MSVC `cl.exe` (`/O2 /EHsc /std:c++17 /W3 /WX`, `0` warnings)
- **DX12 Debug Layer:** `dxr_crossover.exe --debug` passes with **`0` errors, `0` warnings**
- **Timing protocol:** Explicit GPU P0 boost warmup before each test/density (re-locking clocks after CPU mesh generation pauses) + 3 interleaved rounds × 40 GPU timestamped iterations; medians and 3-round spreads reported verbatim in [`RESULTS.json`](./RESULTS.json). *(Desktop WDDM preemption occasionally elevates `mean`/`p90` on individual dispatches; 3-round medians stay tight to `< 0.006 ms` across almost every row.)*

```powershell
# Clean release benchmark run (writes RESULTS.json + PNG renders)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1

# Full DX12 Debug Layer validation run (asserts 0 errors, 0 warnings)
pwsh -ExecutionPolicy Bypass -File native\dxr_crossover\build_and_run.ps1 -DebugLayer
```

---

## Test 1: Chunked Multi-BLAS Dynamic DXR (`1 → 60` Chunks) vs `96 KB` Bit-Surfel GI

Real Khronos Sponza (`262,267` triangles: `227,327` opaque + `34,940` alpha-masked; `7,293` eval surfels; `25` 512² textures) is partitioned across an `8 × 2 × 4` spatial grid into **`60` non-empty BLAS chunks**, each preserving exact 2-geometry opaque + alpha-masked separation and allocated its own non-overlapping scratch slice so all `k` touched BLAS rebuilds/refits execute in parallel before a single UAV barrier + TLAS rebuild.

- **Matched BVH quality:** `DXR Rebuild` totals use trace times measured directly on the **`FAST_BUILD`** 60-chunk TLAS (`chunkedDxrFbTrace`); `DXR Refit` totals use trace times measured directly on the post-refit **`ALLOW_UPDATE`** 60-chunk TLAS (`chunkedDxrUpdTrace`).
- **Zero hidden shadow-map re-renders:** `gShadowMap` stays 100% static (`0.000 ms/frame`); `csBitRelight` uses breach-aware sun shadow testing against the `k` live breaches + `96 KB` live bitfield.

### Static Chunking & Build-Flag Cost + VRAM
- **Trace Speed (`60` BLAS chunks vs `1` monolithic `FAST_TRACE` BLAS):**
  - `8` rays/surfel: `MonoFT = 0.0251 ms` | `ChunkFT = 0.0309 ms` (**`1.23×`**) | `ChunkUpd = 0.0320 ms` (**`1.28×`**) | `ChunkFB = 0.0330 ms` (**`1.32×`**)
  - `32` rays/surfel: `MonoFT = 0.0490 ms` | `ChunkFT = 0.0613 ms` (**`1.25×`**) | `ChunkUpd = 0.0665 ms` (**`1.36×`**) | `ChunkFB = 0.0701 ms` (**`1.43×`**)
  - Accuracy parity vs 512-spp DXR PT GT (`32` rps): `0.00346` RGB RMSE across all 4 DXR modes (`MonoFT == ChunkFT == ChunkFB == ChunkUpd`).
- **VRAM:** Monolithic BLAS(`FT`)+TLAS = `15.47 MB`; Chunked(60) BLAS(`FT`)+TLAS = `15.66 MB` (`FB` = `13.62 MB`, `ALLOW_UPDATE` = `15.36 MB`, parallel `FB` scratch pool = `8.75 MB`); Bit-Surfel core = **`4.26 MB`** (`96 KB` live 64-bit brick mask).

### Dynamic Crossover Curve (`k` Touched Spatial Chunks/Frame, Median `ms`)

| Touched Chunks `k` | Touched Tris | DXR Rebuild+TLAS (`FB`) | DXR Refit+TLAS | Bit `UpdateDyn` | Bit `Relight` (breach-aware) | DXR Reb Total (`8r` / `32r`) | DXR Refit Total (`8r` / `32r`) | Bit-Surfel Total (`8r` / `32r`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (static) | `0` | `0.0000` | `0.0000` | `0.0013` | `0.0128` | **`0.0618`** / **`0.0922`** | **`0.0618`** / **`0.0922`** | `0.1340` / `0.2380` |
| `1` | `4,371` | `0.2875` | `0.1275` | `0.0035` | `0.0183` | `0.3515` / `0.3886` | `0.1904` / **`0.2248`** | **`0.1430`** / `0.2478` |
| `2` | `8,607` | `0.2873` | `0.1279` | `0.0036` | `0.0184` | `0.3512` / `0.3883` | `0.1909` / **`0.2253`** | **`0.1442`** / `0.2501` |
| `4` | `32,102` | `0.3343` | `0.1441` | `0.0038` | `0.0293` | `0.3982` / `0.4353` | `0.2070` / **`0.2415`** | **`0.1546`** / `0.2608` |
| `8` | `61,460` | `0.3506` | `0.1505` | `0.0061` | `0.0299` | `0.4146` / `0.4517` | `0.2134` / **`0.2478`** | **`0.1582`** / `0.2644` |
| `16` | `104,280` | `0.3917` | `0.1530` | `0.0087` | `0.0310` | `0.4557` / `0.4927` | `0.2160` / **`0.2504`** | **`0.1634`** / `0.2695` |
| `32` | `115,011` | `0.3958` | `0.1553` | `0.0109` | `0.0331` | `0.4598` / `0.4969` | `0.2183` / **`0.2527`** | **`0.1691`** / `0.2784` |
| `60` (all) | `262,267` | `0.4767` | `0.1819` | `0.0158` | `0.0370` | `0.5407` / `0.5777` | `0.2449` / **`0.2793`** | **`0.1814`** / `0.2939` |

### Measured Crossovers `k*` (Bit-Surfel Total <= Chunked DXR Total)
- **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `8` rps:** **`k* = 1`** (Bit-Surfel wins at the very first chunk: `0.143 ms` vs `0.351 ms`, **`2.46×` faster**; `2.98×` faster at `k = 60`).
- **vs Chunked DXR Rebuild (`FAST_BUILD`) @ `32` rps:** **`k* = 1`** (`0.248 ms` vs `0.389 ms`, **`1.57×` faster**; `1.97×` faster at `k = 60`).
- **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `8` rps:** **`k* = 1`** (`0.143 ms` vs `0.190 ms`, **`1.33×` faster**; `1.35×` faster at `k = 60`).
- **vs Chunked DXR Refit (`ALLOW_UPDATE`) @ `32` rps:** **No crossover up to `k = 60` (`k* = null`)** once breach-aware sun relighting is honestly included (`0.279 ms` DXR refit vs `0.294 ms` Bit-Surfel at `k = 60`, `5%` margin), though DXR refit cannot handle topology changes such as wall breaches or destruction.

**Key Finding:** Splitting Sponza into 60 spatial BLAS chunks does **not** rescue DXR rebuild latency for local topology edits because fixed GPU BVH-build + TLAS launch floor on RTX 5080 is already **`0.288 ms`** at `k = 1` (`4,371` tris), plus chunked `FAST_BUILD` slows ray tracing by `1.32×–1.43×` vs monolithic `FAST_TRACE`.

---

## Test 2: Hybrid DXR 1st-Bounce + Bit-Surfel Multi-Bounce & Dynamic Matter

Evaluated on real Sponza + **32 live dynamic edits/objects** (`24` tumbling colored OBBs + `8` spherical wall/arch breaches overlapping `30` spatial chunks) against a **`512`-spp 4-bounce alpha-tested DXR PT ground truth that includes all 32 dynamic objects** (`2.60 ms`, `2,950` shadowed interior surfels).

- **`dxr_full_2bounce_dynamic`:** Rebuilds the `30` breach-touched carved `FAST_BUILD` chunk BLASes + `24`-box dynamic BLAS + **`61`-instance chunked TLAS** (`0.4532 ms`), then traces full 2-bounce hardware DXR rays against that **exact same `61`-instance chunked `FAST_BUILD` TLAS** (preserving alpha-masked foliage) with full texture/albedo shading and DXR shadow rays at both hits.
- **`bit_surfel_only`:** `0` RT cores, `0.000 ms` shadow-map re-render; updates the `96 KB` live + `96 KB` dynamic brick bitfields (`0.0157 ms`), relights static surfels with breach-aware static shadow map + dynamic-bitfield sun occlusion (`0.0238 ms`) and dynamic box faces (`0.0117 ms`), and traces purely through the bit-surfel grid.
- **`hybrid_dxr1_bitmb`:** Keeps static Sponza in a **100% static 2-geometry (opaque + alpha-masked) `FAST_TRACE` BLAS (`0.000 ms` rebuild forever)**, keeps `gShadowMap` 100% static (`0.000 ms` re-render), injects the 32 dynamic objects into the `96 KB` 64-bit dynamic brick bitfield (`0.0157 ms`), runs **1st-bounce hardware DXR `RayQuery`** (re-advancing only the `< 2%` of rays hitting a breach sphere) + O(1) 64-bit 3-axis bitmask intersection against the `96 KB` dynamic brick bitfield (`gDynFine64SRV`), and performs an **O(1) `12 B` `RGB9E5` pre-lit multi-bounce radiance lookup** at static hit points (zero secondary DXR bounces, zero bounce texture fetches, zero BLAS rebuilds).

| Method | Rays / Surfel | Trace (`ms`, 3-rd spread) | Dyn Update + Relight + Probe (`ms`) | **Total / Frame (`ms`)** | **RGB RMSE (All)** | **Rel Err (All)** | **RGB RMSE (Shad)** | GI Struct VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dxr_full_2bounce_dynamic` | 8 | `0.0497` (`0.0007`) | `0.4841` | `0.5338` | `0.0082` | `2.91%` | `0.0082` | `42.88` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 8 | `0.0934` (`0.0004`) | `0.0821` | `0.1755` | `0.0201` | `7.11%` | `0.0099` | **`6.30`** *(+16.0 MB shMap)* |
| **`hybrid_dxr1_bitmb`** | 8 | **`0.0268`** (`0.0005`) | `0.0821` | **`0.1089`** | `0.0093` | `3.28%` | `0.0100` | `42.78` *(0 dyn scratch)* |
| `dxr_full_2bounce_dynamic` | 32 | `0.1252` (`0.0015`) | `0.4841` | `0.6093` | **`0.0060`** | **`2.13%`** | **`0.0067`** | `42.88` *(+25.0 MB atlas)* |
| `bit_surfel_only` | 32 | `0.1994` (`0.0007`) | `0.0821` | `0.2815` | `0.0199` | `7.00%` | `0.0094` | **`6.30`** *(+16.0 MB shMap)* |
| **`hybrid_dxr1_bitmb`** | 32 | **`0.0549`** (`0.0002`) | `0.0821` | **`0.1371`** | `0.0079` | `2.78%` | `0.0092` | `42.78` *(0 dyn scratch)* |

*(GI Struct VRAM includes `1.90 MB` shared probe grid; `dxr_full_2bounce_dynamic` includes `8.27 MB` dynamic BLAS/TLAS scratch pool and requires the `25.0 MB` RGB+alpha texture atlas for bounce shading; `hybrid_dxr1_bitmb` eliminates all dynamic scratch and all RGB bounce texture fetches, adding only `149 KB` for the dynamic brick bitfield over static BLAS + bit-surfel grid.)*

**Key Finding:** At `32` rays/surfel, **`hybrid_dxr1_bitmb` (`0.1371 ms`) is `4.44×` faster than full 2-bounce dynamic DXR (`0.6093 ms`)** while staying within `0.0018` RGB RMSE (`2.78%` vs `2.13%`), and simultaneously **`2.05×` faster and `2.52×` more accurate than pure bit-surfel GI** (`0.2815 ms`, `7.00%` rel err) — at `8` rps it is **`4.90×` faster** than full DXR (`0.1089` vs `0.5338 ms`). Visual render: [`render_hybrid_gi.png`](./render_hybrid_gi.png).

---

## Test 3: Dense Sub-Pixel Micropolygon Crossover (`250k → 4M` Primitives)

Procedural high-frequency displaced sculpted hall (vaulted coffered ceiling, 8 fluted columns, back apse rosette, 3 twisted relief torus statues, side parapets) tessellated at `250k`, `500k`, `1M`, `2M`, and `4M` indexed triangles (`32 B/vert`, `112 MB` total at 4M) and matched 1:1 with **`24 B` packed Steiner-circumellipse wave-packet surfels** (`96 MB` total at 4M: `float3` centroid, `22b` Oct11 normal + `10b` tangent angle, `fp16` semi-axes, `RGB9E5` averaged triangle color) using identical per-pixel shading (procedural marble veining, analytic 8-column + clerestory soft shadows, multi-lobe analytic GI, ACES tonemap). `sm66_atomic64_splat` performs exact backface + ray-plane depth + Steiner ellipse testing on all `<= 1 px` primitives with bit-exact SM 6.6 warp-neighbor atomic coalescing.

### `1280 × 800` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` | `sm66_atomic64` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_pkt` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.3%` | `0.8%` | `71.2%` | `27.7%` | **`0.036`** | `0.105` (`0.009/0.080/0.017`) | `0.187` | `0.179` |
| `500k` | `1.2%` | `5.6%` | `79.9%` | `13.3%` | **`0.050`** | `0.112` (`0.009/0.086/0.017`) | `0.252` | `0.273` |
| `1M` | `3.4%` | `24.3%` | `66.5%` | `5.8%` | **`0.072`** | `0.115` (`0.009/0.089/0.017`) | `0.339` | `0.441` |
| `2M` | `11.6%` | `45.3%` | `42.4%` | `0.7%` | **`0.114`** | `0.118` (`0.009/0.092/0.017`) | `0.393` | `0.762` |
| `4M` | **`35.0%`** | **`40.1%`** | `24.9%` | `0.0%` | `0.199` | **`0.160`** (`0.009/0.130/0.021`) | `0.479` | `1.311` |

### `1920 × 1080` Results (Median `ms`, Locked P0 Clocks)

| Density | `sub <= 1px` | `tiny 2×2` | `med` | `lrg` | `hw_tri_raster` | `sm66_atomic64` (clr/spl/res) | `hybrid_a64_tile` | `tile_binned_pkt` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `250k` | `0.1%` | `0.1%` | `54.9%` | `44.9%` | **`0.060`** | `0.182` (`0.017/0.133/0.033`) | `0.237` | `0.220` |
| `500k` | `0.3%` | `1.0%` | `71.4%` | `27.2%` | **`0.075`** | `0.199` (`0.017/0.150/0.033`) | `0.317` | `0.301` |
| `1M` | `1.1%` | `6.6%` | `78.0%` | `14.3%` | **`0.101`** | `0.216` (`0.017/0.167/0.033`) | `0.455` | `0.448` |
| `2M` | `3.4%` | `27.9%` | `62.6%` | `6.1%` | **`0.146`** | `0.228` (`0.017/0.179/0.033`) | `0.627` | `0.728` |
| `4M` | `13.4%` | `44.7%` | `41.1%` | `0.8%` | **`0.233`** | `0.257` (`0.017/0.203/0.037`) | `0.765` | `1.244` |

### Accuracy vs `hw_tri_raster` (`1280 × 800` and `1920 × 1080`)
All three packet renderers (`sm66_atomic64_splat`, `hybrid_atomic64_small_tile_large`, and `tile_binned_pkt`) agree to 4 decimal places thanks to exact Steiner circumellipses and race-free synchronization:
- **`1M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = `0.0167` (`35.54 dB`) / `0.0164` (`35.69 dB`), depth median = `1.27 mm` / `1.26 mm`, holes = **`0.0000%`** across all three renderers.
- **`4M` primitives (`1280×800` / `1920×1080`):** RGB RMSE = **`0.0095` (`40.44 dB`)** / **`0.0094` (`40.54 dB`)**, depth median = **`0.30 mm`** / **`0.30 mm`**, depth RMS = `0.107 m` / `0.108 m`, holes = **`0.0000%`** (`1280×800`) and **`0.00005%`** (`1` grazing silhouette pixel out of `2.07M` at `1920×1080`) across all three renderers. Verification renders: [`render_micro_4m_tri.png`](./render_micro_4m_tri.png) vs [`render_micro_4m_atomic64.png`](./render_micro_4m_atomic64.png).

### Crossover Verdict (`N*`)
1. **`sm66_atomic64_splat` vs `hw_tri_raster`:**
   - **At `1280 × 800`:** **`sm66_atomic64_splat` overtakes RTX 5080 hardware triangle rasterization at `N* ≈ 2.19M` primitives** (when `~57%–75%` of visible primitives shrink to `<= 2×2 px`), reaching **`0.160 ms` vs `0.199 ms` (`1.25×` faster than native HW raster)** at `4M` primitives (`3`-round spreads `< 0.0034 ms`)!
   - **At `1920 × 1080`:** **No crossover up to `4M` (`N* = null`)**, though `hw_tri_raster`'s lead narrows from **`3.03×` at `250k`** (`0.182` vs `0.060 ms`) down to **`1.10×` at `4M`** (`0.257` vs `0.233 ms`). Because `1920×1080` has `2.025×` as many pixels as `1280×800`, `4M` at 1080p reaches the same sub-pixel fraction (`58.1% <= 2×2 px`) as `2M` at 800p (`56.9% <= 2×2 px`), putting the 1080p crossover right around `~4.5M–5M` primitives (or sooner under a heavier PBR G-buffer pixel shader).
2. **`sm66_atomic64_splat` vs `tile_binned_pkt`:** `sm66_atomic64_splat` wins across the entire `250k → 4M` sweep (`N* = 250k`), reaching **`8.22×` faster at `4M` (`1280×800`: `0.160 ms` vs `1.311 ms`)** and **`4.85×` faster at `4M` (`1920×1080`: `0.257 ms` vs `1.244 ms`)**. `hybrid_atomic64_small_tile_large` (`0.479 ms` / `0.765 ms` at 4M) cuts tile refs by `2.0×–3.0×` and beats pure tile-binning by `1.63×–2.74×`, but still loses to pure `sm66_atomic64_splat` because medium (`5..64 px`) packets still pay prefix-scan + `16×16` tile resolve overhead.
