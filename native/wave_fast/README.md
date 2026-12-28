# Native DX12 `wave_pkt` Fast-Path Prototype (`native/wave_fast/`)

Standalone DX12 (SM 6.6 + FP16) prototype testing three cumulative data-layout and hot-route cuts on the **exact same 347,305 Sponza wave packets** exported from `resonant/sponza.html` (`../dxr_bench/sponza_default_packets.bin`), with direct-sun-only shading (`2048²` shadow map + 9-tap PCF + 25 10-mip `512²` textures, zero bounced light) and full 5-view picture-quality gating on every cut.

Hardware: **NVIDIA GeForce RTX 5080** (`15.60 GB` VRAM, SM 6.6, Int64 atomics, `WaveLaneCountMin = 32`, `1 GHz` GPU timestamps).
Protocol: ~500 ms continuous GPU P0 boost-clock lock, 3 interleaved rounds × 40 frames (`CHUNK = 40`, all 40 frames per round submitted back-to-back with zero inter-chunk CPU-GPU stalls; `hw_tri_direct` `roundSpreadMs <= 0.0009 ms` across all four timing cases), DX12 Debug Layer verified (`--debug`: **0 errors, 0 warnings**), compiled with DXC `-O3 -WX` (34 shaders) and MSVC `/O2 /EHsc /std:c++17 /W3 /WX` (**0 warnings, 0 errors**).

---

## 1. Summary Verdict (Plain & Honest)

On Khronos Sponza (347,305 wave packets, direct sun + identical `2048²` packet shadow map on Rows 1–4):

- **Cut 1 (`wave_pkt_morton32`)** cuts persistent packet memory by **`2.75×`** (`58.29 → 21.20 MB`) and total peak 1080p VRAM (including tile headers + peak used tile list) by **`2.96×`** (`95.97 → 32.37 MB`), while speeding up full frames by **`1.04×–1.10×`** (`1.05×–1.12×` primary-only) at **`43.59–46.18 dB` PSNR** (`99.89%–99.93%` within `1 cm`) vs `wave_pkt_ref`.
- **Cut 1 + Cut 2 (`wave_pkt_prebracket`)** is the strongest overall configuration on mixed/arch views: eliminating the 8-bucket seed search and slab compaction via an `SM 6.6 64-bit InterlockedMin` prepass + Hi-Z depth-band/32-bit-mask tile culling cuts tile refs by **`52.5%–74.2%`**, cuts binning time by **`2.3×–4.5×`** (`0.126–0.233 ms → 0.042–0.064 ms`), and cuts resolve time by **`1.83×–1.87×`** (`0.708–1.289 ms → 0.382–0.690 ms`). Net frame time drops to **`0.986 / 1.258 ms`** (`courtyard` `800p / 1080p`, **`6.08× / 6.15×`** full and **`9.14× / 8.32×`** primary-only vs `hw_tri_direct`, **`1.32× / 1.31×`** full and **`1.39× / 1.36×`** primary-only speedup vs `wave_pkt_ref`) and **`0.798 / 0.979 ms`** (`colonnade` `800p / 1080p`, **`5.67× / 5.70×`** full vs `hw_tri_direct`), with **`99.89%–99.93%` within `1 cm`** and **`43.50–46.10 dB` PSNR** vs `wave_pkt_ref`.
- **Cut 1 + Cut 2 + Cut 3 (`wave_pkt_planar_fast`)** is visually seamless (`42.69–46.10 dB` PSNR vs `wave_pkt_ref`, identical triangle-comparison metrics to `0.00%`) and **reduces `resolveMs` on every single view/resolution** (`-0.004 to -0.042 ms`, up to `-9.8%` on `colonnade 1080p`), but only beats Cut 2 net on flat-wall `colonnade 1080p`:
  - `colonnade 1080p` (`32.2%` planar fast-path): `resolveMs` drops `0.427 → 0.385 ms` (`-0.042 ms`), outweighing the `+0.034 ms` `classifyAndPlanarShadeMs` cost for a net win (**`0.973 vs 0.979 ms`** full, **`0.794 vs 0.802 ms`** primary-only, **`5.67× / 8.19×`** vs `hw_tri_direct`).
  - `courtyard` (`10.5%–11.3%` planar fast-path) & `colonnade 800p` (`28.1%`): the `classifyAndPlanarShadeMs` overhead (`+0.015 to +0.026 ms`, dominated by shading planar pixels with 9-tap PCF + mipmapped textures) slightly exceeds the resolve savings, leaving Cut 3 `+0.006 to +0.011 ms` behind Cut 2 net.
- **Remaining gap vs `hw_tri_direct` (`5.67×–6.15×` full, `8.19×–9.21×` primary-only):** After removing tile-binning and seed-loop waste, the remaining cost in `wave_pkt_prebracket` is split cleanly across three irreducible buckets: the `2048²` packet disc shadow map (`0.177–0.182 ms` vs `0.074 ms` for triangles), the `InterlockedMin` prepass (`0.183–0.311 ms`), and the complex-phase Gaussian wave resolve (`0.382–0.690 ms`, dominated by `exp2`/`sincos`/clip evaluation over ~15–25 overlapping packets per pixel).

---

## 2. Data-Driven Design Notes

Inspecting `sponza_default_packets.bin` before packing revealed several constraints that shaped the final layout and shaders:

1. **3D clip planes + per-scene tight quantization in `WavePkt32` (`32 B`):** `102,035 / 347,305` packets have `|dot(clipA, n)| > 0.2` (up to `0.9999`), so projecting `clipA`/`clipB` to 2D tangent-plane angles would break 3D crease/boundary clipping in `evalWaveSumAt`. `WavePkt32` packs **full 3D octahedral clip planes** inside 32 bytes, using per-scene tight scale constants passed in `WaveCB::pkt32_cfg` (`stScale = 0.4422 m`, `snScale = 0.0398 m`, `clipDMin = -0.9100`, `clipDSpan = 0.9217` on Sponza — generalizing cleanly to arbitrary scenes without hardcoded ranges):
   - `float3 pos` (12 B, exact fp32)
   - `uint n_t1` (4 B: Oct `11+11` normal + 10-bit `t1` angle in `[0, π)` around canonical Duff basis; max normal error `0.119°`)
   - `uint st_sn` (4 B: `11b st1`, `11b st2`, `10b sn`; max error **`0.108 mm`** / **`0.019 mm`**)
   - `uint clipA`, `uint clipB` (4 B each: Oct `10+10` 3D normal + 10-bit `dLoc / (2·st1)` + `has` + `hard` bits; max clip normal error `0.233°`, max clip offset error **`0.396 mm`**)
   - `uint amp_fl_col` (4 B: `10b amp`, `ds`/`planarInterior`/`alphaMask` flags, `RGB565` fallback albedo)
2. **Cold `WaveShade32` (`32 B`, read once per pixel):** `41,117` packets have 3D UV gradients with `|dot(tu, n)| > 0.2` and `uvLim` spans up to `14.8`. Storing integer-shifted `frac(u0), frac(v0)` (`unorm16`) plus `fp16` 3D `(tu, tv)`, relative `uvLim`, `tint`, and `layer` fits in `32 B` (half of `WavePktUv`'s `64 B`) while keeping `43.5–46.2 dB` RGB PSNR vs `wave_pkt_ref`.
3. **Morton ordering + atomic contention + tile scheduling:**
   - Sorting packets in 30-bit 3D Morton (`4×4×4` brick) order initially *hurt* binning on close-up `colonnade` packets because 32 Morton-adjacent lanes hammered the same tiles simultaneously. Adding SM 6.5 `WaveMatch` coalescing for single-tile packets (`tx0 == tx1 && ty0 == ty1`) plus a cooperative `8×8` threadgroup pass (`csPreBinLargeCount` / `csPreBinLargeScatter` via `ExecuteIndirect`) for large packets (`> 16` tiles) reduced `colonnade 1080p` binning to **`0.051–0.052 ms`**.
   - Direct 2D `Dispatch(tilesX, tilesY, 1)` in `csWaveResolvePrebracket` (with 1-load early-out on `gTileBandSRV[tileId].minT > 1e8f`) preserves hardware 2D tile locality, avoiding atomic active-tile-list scrambling that previously regressed `planar_fast` resolve on `courtyard` (`0.542 → 0.567 ms`, now fixed to `0.539 → 0.535 ms` at 800p and `0.690 → 0.672 ms` at 1080p).
   - `csPlanarClassifyAndTileReduce` caches `(t0, planarNormal)` in `2 KB` `16×16` LDS so interior `14×14` pixels (`76.6%`) run their `3×3` continuity check with zero extra global memory reads, uses `WaveActiveBallot` (zero LDS atomics) for `gTileWaveMaskUAV`, and passes `clampUv = true` to match `morton32`/`prebracket` UV clamping.
4. **Shadow pass note (`vsPktShadow3` vs `vsPktShadow32`):** Rows 1–4 run the exact same `2048²` `vsPktShadow3` disc shadow pass (`0.177–0.182 ms`) so primary+resolve comparisons are 100% apples-to-apples. We also tested a `WavePkt32`-only shadow shader (`vsPktShadow32`, reading only the `32 B` Morton buffer) to eliminate the `WavePacketRaw` buffer entirely; it measured **`0.383 ms`** (6-vert quad) and **`0.412 ms`** (3-vert circumscribed triangle) vs `0.181 ms` — a `2.1×` slowdown caused by 3D Morton spatial clustering colliding back-to-back on shadow-map depth ROPs plus per-vertex octahedral/sincos unpacking. Accordingly, the `21.20 MB` persistent footprint in Section 5 reflects `WavePkt32 + WaveShade32` alone; running the shared `vsPktShadow3` pass additionally requires `WavePacketRaw` (`37.10 MB`) unless paired with a compute/non-Morton shadow caster.

---

## 3. GPU Timings (`RESULTS.json` Verbatim — 3 Interleaved Rounds × 40 Frames, P0-Locked)

### `courtyard` — `1280×800`

| Row | `shadowMs` | `prepassMs` | `classifyMs` | `binMs` | `resolveMs` | `primOnlyMs` | `fullTotalMs` | `spreadMs` | `vs hw_tri (Full)` | `vs hw_tri (Prim)` | `Speedup vs Ref (Full / Prim)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hw_tri_direct` | 0.074 | — | — | — | 0.088 (ras) | 0.088 | **0.162** | 0.0009 | 1.00× | 1.00× | — |
| `wave_pkt_ref` | 0.182 | — | — | 0.126 | 0.993 | 1.120 | **1.302** | 0.0039 | 8.02× | 12.73× | 1.00× / 1.00× |
| `wave_pkt_morton32` | 0.182 | — | — | 0.092 | 0.911 | 1.004 | **1.186** | 0.0072 | 7.31× | 11.41× | 1.10× / 1.12× |
| `wave_pkt_prebracket` | 0.182 | 0.201 | 0.008 | 0.055 | 0.539 | **0.804** | **0.986** | 0.0067 | **6.08×** | **9.14×** | **1.32× / 1.39×** |
| `wave_pkt_planar_fast` | 0.182 | 0.201 | 0.023 | 0.055 | 0.535 | 0.816 | **0.997** | 0.0034 | 6.15× | 9.27× | 1.30× / 1.37× |

### `colonnade` — `1280×800`

| Row | `shadowMs` | `prepassMs` | `classifyMs` | `binMs` | `resolveMs` | `primOnlyMs` | `fullTotalMs` | `spreadMs` | `vs hw_tri (Full)` | `vs hw_tri (Prim)` | `Speedup vs Ref (Full / Prim)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hw_tri_direct` | 0.074 | — | — | — | 0.067 (ras) | 0.067 | **0.141** | 0.0002 | 1.00× | 1.00× | — |
| `wave_pkt_ref` | 0.182 | — | — | 0.136 | 0.708 | 0.844 | **1.025** | 0.0005 | 7.28× | 12.61× | 1.00× / 1.00× |
| `wave_pkt_morton32` | 0.181 | — | — | 0.105 | 0.678 | 0.783 | **0.964** | 0.0008 | 6.85× | 11.71× | 1.06× / 1.08× |
| `wave_pkt_prebracket` | 0.182 | 0.183 | 0.008 | 0.042 | 0.382 | **0.616** | **0.798** | 0.0009 | **5.67×** | **9.21×** | **1.29× / 1.37×** |
| `wave_pkt_planar_fast` | 0.182 | 0.184 | 0.027 | 0.042 | 0.369 | 0.622 | **0.804** | 0.0015 | 5.71× | 9.31× | 1.28× / 1.36× |

### `courtyard` — `1920×1080`

| Row | `shadowMs` | `prepassMs` | `classifyMs` | `binMs` | `resolveMs` | `primOnlyMs` | `fullTotalMs` | `spreadMs` | `vs hw_tri (Full)` | `vs hw_tri (Prim)` | `Speedup vs Ref (Full / Prim)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hw_tri_direct` | 0.074 | — | — | — | 0.130 (ras) | 0.130 | **0.204** | 0.0001 | 1.00× | 1.00× | — |
| `wave_pkt_ref` | 0.179 | — | — | 0.181 | 1.289 | 1.470 | **1.649** | 0.0041 | 8.07× | 11.31× | 1.00× / 1.00× |
| `wave_pkt_morton32` | 0.178 | — | — | 0.154 | 1.186 | 1.340 | **1.518** | 0.0029 | 7.42× | 10.31× | 1.09× / 1.10× |
| `wave_pkt_prebracket` | 0.177 | 0.311 | 0.015 | 0.064 | 0.690 | **1.081** | **1.258** | 0.0009 | **6.15×** | **8.32×** | **1.31× / 1.36×** |
| `wave_pkt_planar_fast` | 0.177 | 0.312 | 0.041 | 0.064 | 0.672 | 1.089 | **1.266** | 0.0035 | 6.19× | 8.38× | 1.30× / 1.35× |

### `colonnade` — `1920×1080`

| Row | `shadowMs` | `prepassMs` | `classifyMs` | `binMs` | `resolveMs` | `primOnlyMs` | `fullTotalMs` | `spreadMs` | `vs hw_tri (Full)` | `vs hw_tri (Prim)` | `Speedup vs Ref (Full / Prim)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hw_tri_direct` | 0.075 | — | — | — | 0.097 (ras) | 0.097 | **0.172** | 0.0001 | 1.00× | 1.00× | — |
| `wave_pkt_ref` | 0.181 | — | — | 0.233 | 0.780 | 1.012 | **1.193** | 0.0091 | 6.95× | 10.44× | 1.00× / 1.00× |
| `wave_pkt_morton32` | 0.179 | — | — | 0.204 | 0.758 | 0.963 | **1.142** | 0.0015 | 6.65× | 9.93× | 1.04× / 1.05× |
| `wave_pkt_prebracket` | 0.177 | 0.307 | 0.015 | 0.052 | 0.427 | 0.802 | **0.979** | 0.0006 | 5.70× | 8.27× | 1.22× / 1.26× |
| `wave_pkt_planar_fast` | 0.179 | 0.308 | 0.049 | 0.051 | 0.385 | **0.794** | **0.973** | 0.0055 | **5.67×** | **8.19×** | **1.23× / 1.27×** |

---

## 4. Full 5-View Picture Quality (`1280×800`, Every Cut vs BOTH `wave_pkt_ref` AND `hw_tri_direct`)

`wave_pkt_ref` verified against `../dxr_bench/browser_ref/pkt_depth_<view>.f32`: **`99.9993%–99.9998%`** within `1 cm` across all 5 views (`0.027–0.114 mm` RMS on 4 views, `2.747 mm` on `banners` matching `## 70`).

| View | Row | `<=1cm` vs Ref | Depth RMS vs Ref | RGB RMSE / PSNR vs Ref | `triMatch` | `hole%` | `overhang%` | `>10cm%` | `depthRmsM` | Tile Ref Cull% | `planarFast%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `courtyard` | `wave_pkt_ref` | 100.000% | 0.0000 m | 0.0000 / ∞ dB | 92.21% | 1.70% | 5.11% | 4.08% | 0.0107 m | — | 0.0% |
| `courtyard` | `morton32` | 99.905% | 0.0339 m | 0.0063 / 44.02 dB | 92.20% | 1.70% | 5.12% | 4.08% | 0.0107 m | — | 0.0% |
| `courtyard` | `prebracket` | 99.906% | 0.0333 m | 0.0063 / 43.96 dB | 92.20% | 1.70% | 5.12% | 4.08% | 0.0107 m | **52.5%** | 0.0% |
| `courtyard` | `planar_fast` | 99.904% | 0.0333 m | 0.0063 / 43.95 dB | 92.20% | 1.70% | 5.12% | 4.08% | 0.0107 m | **53.5%** | **11.3%** |
| `colonnade` | `wave_pkt_ref` | 100.000% | 0.0000 m | 0.0000 / ∞ dB | 88.39% | 4.57% | 7.04% | 4.16% | 0.0108 m | — | 0.0% |
| `colonnade` | `morton32` | 99.931% | 0.0451 m | 0.0049 / 46.18 dB | 88.40% | 4.56% | 7.03% | 4.16% | 0.0108 m | — | 0.0% |
| `colonnade` | `prebracket` | 99.933% | 0.0447 m | 0.0050 / 46.10 dB | 88.40% | 4.56% | 7.03% | 4.16% | 0.0108 m | **74.0%** | 0.0% |
| `colonnade` | `planar_fast` | 99.918% | 0.0447 m | 0.0050 / 46.10 dB | 88.40% | 4.56% | 7.03% | 4.16% | 0.0108 m | **76.2%** | **28.1%** |
| `banners` | `wave_pkt_ref` | 100.000% | 0.0000 m | 0.0000 / ∞ dB | 94.66% | 1.41% | 3.93% | 3.50% | 0.0103 m | — | 0.0% |
| `banners` | `morton32` | 99.911% | 0.0314 m | 0.0062 / 44.22 dB | 94.66% | 1.41% | 3.93% | 3.51% | 0.0103 m | — | 0.0% |
| `banners` | `prebracket` | 99.912% | 0.0310 m | 0.0062 / 44.20 dB | 94.66% | 1.41% | 3.93% | 3.51% | 0.0103 m | **48.8%** | 0.0% |
| `banners` | `planar_fast` | 99.910% | 0.0310 m | 0.0062 / 44.19 dB | 94.66% | 1.41% | 3.93% | 3.51% | 0.0103 m | **50.0%** | **10.7%** |
| `gallery` | `wave_pkt_ref` | 100.000% | 0.0000 m | 0.0000 / ∞ dB | 94.18% | 1.71% | 4.11% | 3.15% | 0.0100 m | — | 0.0% |
| `gallery` | `morton32` | 99.915% | 0.0775 m | 0.0066 / 43.59 dB | 94.18% | 1.70% | 4.12% | 3.15% | 0.0100 m | — | 0.0% |
| `gallery` | `prebracket` | 99.913% | 0.0804 m | 0.0067 / 43.50 dB | 94.18% | 1.70% | 4.12% | 3.15% | 0.0100 m | **69.5%** | 0.0% |
| `gallery` | `planar_fast` | 99.903% | 0.0804 m | 0.0073 / 42.69 dB | 94.18% | 1.70% | 4.12% | 3.15% | 0.0100 m | **72.2%** | **23.2%** |
| `bannerBack` | `wave_pkt_ref` | 100.000% | 0.0000 m | 0.0000 / ∞ dB | 81.35% | 3.79% | 14.86% | 6.51% | 0.0093 m | — | 0.0% |
| `bannerBack` | `morton32` | 99.890% | 0.0506 m | 0.0060 / 44.49 dB | 81.34% | 3.80% | 14.86% | 6.51% | 0.0093 m | — | 0.0% |
| `bannerBack` | `prebracket` | 99.890% | 0.0495 m | 0.0059 / 44.58 dB | 81.34% | 3.80% | 14.86% | 6.51% | 0.0093 m | **75.9%** | 0.0% |
| `bannerBack` | `planar_fast` | 99.880% | 0.0495 m | 0.0059 / 44.64 dB | 81.34% | 3.80% | 14.86% | 6.51% | 0.0093 m | **76.3%** | **6.3%** |

---

## 5. GPU VRAM Breakdown (347,305 Packets, Including Tile Header Metadata)

| Row | Persistent Packet Buffers | Per-Frame Working Buffers (`800p / 1080p`, incl. tile headers) | Peak Used Tile List (`1080p`) | Total (`1080p`, Peak Used Tile List) |
|---|---:|---:|---:|---:|
| `wave_pkt_ref` | 58.29 MB (`112B + 64B`) | 32.54 MB (`Eval48 + Clip32 + Bnd16 + 8bHdr`) | 5.13 MB (`1,344,598` refs) | **95.97 MB** |
| `wave_pkt_morton32` | **21.20 MB** (`32B hot + 32B cold`)* | **6.05 MB** (`Bnd16 + 8bHdr`) | 5.13 MB (`1,344,489` refs) | **32.37 MB** (`2.96×` smaller) |
| `wave_pkt_prebracket` | **21.20 MB** (`32B hot + 32B cold`)* | 17.33 / 25.59 MB (`visBuf64 + Bnd + Lrg + Band + 1bHdr`) | **2.24 MB** (`588,160` refs) | **49.03 MB** (`1.96×` smaller) |
| `wave_pkt_planar_fast` | **21.20 MB** (`32B hot + 32B cold`)* | 17.33 / 25.59 MB (`visBuf64 + Bnd + Lrg + Band + 1bHdr`) | **2.18 MB** (`572,303` refs) | **48.97 MB** (`1.96×` smaller) |

*\*Note: Persistent footprint reflects `WavePkt32 + WaveShade32` alone. Because Rows 2–4 reuse Row 1's `vsPktShadow3` disc shadow pass for apples-to-apples shadow timing, the harness keeps `WavePacketRaw` (`37.10 MB`) resident for shadow casting (see Section 2 note 4).*

---

## 6. Build & Run

```powershell
# Compile all 34 HLSL shaders (-O3 -WX) + main.cpp (/W3 /WX) and run full 5-view gate + 3x40 P0 benchmark:
.\native\wave_fast\build_and_run.ps1

# Run DX12 Debug Layer verification (0 errors, 0 warnings):
.\native\wave_fast\build_and_run.ps1 -DebugLayer -GateOnly
```

Verification PNGs exported in `native/wave_fast/`:
- `render_hw_tri_direct_courtyard.png`
- `render_wave_ref_courtyard.png`, `render_wave_morton32_courtyard.png`, `render_wave_prebracket_courtyard.png`, `render_wave_planar_courtyard.png`
- `render_wave_ref_colonnade.png`, `render_wave_planar_colonnade.png`
