# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world.

**[Watch the 13-minute film](https://youtu.be/aAc3wzRM9cA)** · **[Try the live demos](https://pryme8.github.io/perception-rendering-lab/)** (needs WebGPU)

**[Read the technical report](paper/PAPER.md)** (definitions, propositions with proofs, measurements, limits,
prior work, and a plain statement of how AI was used).

![Six pictures from the three methods](paper/figures/fig-teaser.png)

None of the three beats triangles at drawing a static scene. Each makes something else cheap that triangles
need a separate system for.

All three are at an early stage of research and development: weeks of work, one machine, demos rather than
engines. The numbers here are working measurements, not a ceiling. Where effort went into speed it paid
quickly: support maps went from 6.6–57× slower than triangles to 2.5–9× (with Hill Valley, not re-measured after the last changes, dropping to
0.48 ms GPU / 0.3 ms CPU for 41,074 patches and 0.25 ms GPU / 0.2 ms CPU for 10,096 sealed solids, and
light-space tiled two-sided soft shadows running in 0.47 ms on the car vs 0.34 ms hard and 0.39 ms soft /
0.27 ms hard on 100 shapes at 1280×800, matching a 64-ray area-light reference to `r ≥ 0.9995`); the resonant
packet build for a 345,451-packet town went from 22.3 s to 0.24 s on the GPU and the moving multi-effect
showcase (`show`, shadows + GI + glass + mist + edge-AA) runs in 3.49 ms dynamic at 1080p (static scenes with
cached shadows + GI run in 0.55–2.19 ms); and One Thread's KD-tree walk sped up sparse point clouds by up
to 112× while beating both Morton and 3D Hilbert curves on unordered point clouds and real Gaussian splats.

| Method | Folder | Branch | Idea |
|---|---|---|---|
| Resonant surfaces | `resonant/` | `method/resonant-surfaces` | Wave packets; a surface is where their phases agree. Babylon.js + WebGPU (`index.html`) and a pure-WebGPU tile-compute + rigid-instancing engine (`engine.html`, 12 MB screen+shadow targets, compute GI, full-res glass, mist, Round-2 early-exit, front-slab tile compaction, adaptive backface cone culling, post-convergence triangle-clamped UV lookup on Hill Valley at `1.36–1.40 ms` static / `3.17 ms` dynamic at 1080p vs `2.60 / 5.63 ms` Babylon and `0.062 ms` textured triangles, `show` at `1.01 / 1.74 ms`, GPU frustum culling + progressive LoD + `shader-f16` 3 KB tile storage, progressive `RSI5` canonical subdivision codec with quantized crease clips at `0.197 B/logical pkt` / `17.5 KB` on 64 instanced buildings and `41.7 KB` on `show`). |
| One thread | `thread/` | `method/one-thread` | One framed curve / lossless compression order; KD-tree walk + 2nd-order parabolic osculating-surface geometry + 360° hierarchical parent-subdivision MLS + 30-bit CARC (`advanced_compress.mjs`, `progressive_compress.mjs`, `packet_carc.mjs`) cuts pre-scattered packets by `31–38%` vs Thread+Brotli and `39–47%` vs Google Draco KD-tree (`5.27 B/pt` whole / `5.00 B/pt` progressive on `sphere`); variable-bit-depth canonical tangent-frame Cubic Hermite subdivision with causal cross-channel RGB coding + optional `RSI5-Fast` mode (`rd_compare.mjs`, `subdiv_compress.mjs`, `rsi5_wasm.rs` → `185 KB` `#![no_std]` Rust SIMD128 Cholesky WASM vs Draco's `720.5 KB` bundle) beats properly-configured Draco Mesh Edgebreaker across 10–16 bits (`10k–12k` pts): at `16/10` (`0.001%` RMS) **`3.8×–4.0×` smaller on `sphere` (`8.8–9.2` vs `35.2 KB`)**, **`3.0×` on `knot` (`14.0` vs `42.4 KB`)**, **`1.75×` on `organic-mesh` (`23.3` vs `40.7 KB`)**, **`1.62×` on `organic-mesh` painted with real aerial RGB (`31.2` vs `50.6 KB`)**, and **`1.50×` on a real airborne LiDAR scan (`autzen_trim.laz`, irregular verts + real aerial RGB: `43.4` vs `65.1 KB`; regular grid `42.5` vs `40.2 KB`, where Draco wins by 5% at 14–16 bits and loses at 10–12 bits)**. `RSI5-Fast` (`fast: true`, quadratic 6-term Hermite/MLS, `k=10`) cuts WASM decode to **`26–34 ms`** (`1.6×–2.5×` faster vs `47–65 ms` full, against Draco Mesh `6.6–9.0 ms`) for `+0.2%–2.9%` size on real RGB/LiDAR scans and `+7.3%–9.8%` on smooth shapes. |
| Support maps | `wild/` | `method/support-maps` | Convex shapes stored as farthest-point images, drawn directly with tiled two-sided soft shadows (`index.html`, `0.194 ms` soft on car, cold startup `3.47 s`), collided and simulated in GPU compute up to 1,024 bodies with 3D spatial grid broad phase, hardware-filtered texture lookups, 1-call GJK separating-axis early-out, compact 24-vertex EPA, 2-pass deferred shading, 12-kind instanced proxies, `portalAhead()`, and light-depth Z-skipped `64×64` GPU shadow tiles (`collide.html`, **`1.235 ms` GPU physics**, **`0.939 ms` soft render**, **`2.229 ms` combined** at 1280×800), loaded from meshes with 2-pass deferred `64×64` Z-sorted tiled hard/soft shadows and a `2048²` triangle shadow-map reference (`scene.html`, 60-building sealed town `0.256 ms` hard / `0.360 ms` soft vs `0.046 / 0.049 ms` triangles), and compared against analytic SDF sphere tracing (`sdf-baseline.html`). |

> **Reading the `RSI5` figures.** `RSI5` is not a compressor for a point cloud it is handed. It builds its own packets on a
> lattice it defines over the source surface, so positions cost almost nothing, and "lossless" means its own packets decode
> exactly; against the source surface it is a re-sampling with the surface error quoted. Draco in the same table is storing
> arbitrary given points or vertices (plus triangle connectivity in mesh mode), so the ratios are not like for like. A full
> rate-against-error comparison (`thread/rd_compare.mjs`, 10–16 bit positions and 8–16 bit normals) against Draco's mesh mode
> run with its normal settings gives, at equal `0.001%` surface error (`16/10`): `3.8–4.0×` smaller on a sphere, `3.0×` on a
> knot, `1.75×` on a sculpted mesh with smooth colours, `1.62×` on the same sculpted mesh with real aerial RGB (`31.2 vs 50.6 KB`),
> and `1.50×` on a real airborne LiDAR scan (`autzen_trim.laz`, irregular vertices + real RGB: `43.4 vs 65.1 KB`); on a regular
> `(x, y)` LiDAR heightfield grid Draco's parallelogram predictor catches up at 14–16 bits (`40.2 vs 42.5 KB`, 5% smaller than
> `RSI5`), while `RSI5` still wins at 10–12 bits (`29.7–31.7 vs 33.5–34.1 KB`). At `12/8–10` (`0.015%` error), `RSI5` is
> `2.3–2.5×` smaller on sphere/knot and `1.46–1.82×` on sculpted meshes.
>
> **Do not read this as "better than Draco".** Draco keeps the vertices and connectivity it is given; `RSI5` chooses its own
> points, which is a known idea (normal meshes, 2000; progressive point set surfaces, 2003). Against our own minimal coders that
> also send one number per point (`thread/resample_baseline.mjs`: radius over a subdivided icosahedron, height over a grid),
> `RSI5` is larger at fine precision: `23.3 vs 13.7 KB` on the sculpted mesh, `31.2 vs 26.9 KB` with real colours and
> `42.5 vs 25.6 KB` on the LiDAR grid (16-bit positions, 10-bit normals); it is level or smaller at 10 to 12 bits with real
> colours (`22.5 vs 23.9 KB`). Those baselines only work when the surface is already laid out on their grid, which the test
> shapes are; `RSI5` needs no such layout. The figures above are for shapes of about 12,000 points that we generated ourselves.
>
> **On standard scans** (`RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`; Stanford bunny, 35,947 vertices, and Armadillo,
> 172,974 vertices; no colours; 10-bit normals): `RSI5` is `1.25–1.5×` smaller than Draco mesh on the bunny (`78.4 vs 117.0 KB`
> at 16-bit positions) and `1.4–1.46×` on the Armadillo (`357 vs 501 KB`). Against the MPEG G-PCC reference software (octree,
> positions only, same number of points) `RSI5`, which also carries normals, is smaller at 14 bits (`317 vs 385 KB` on the
> Armadillo) and larger at 12 bits (`291 vs 256 KB`). `RSI5` decodes about 6 to 8 times slower than Draco mesh there.

`main` holds the merged state of every method plus the shared notes. Results, limits and prior work for the
eventual article are logged in [PAPER_NOTES.md](PAPER_NOTES.md). Rules for anyone (human or AI agent) working
here are in [AGENTS.md](AGENTS.md).

## Run

```
npm install
npm start
```

Then open http://localhost:8123 in a browser with WebGPU (current Chrome or Edge). The demos must be served
from localhost; opening the files directly disables WebGPU.

## Credit and AI disclosure

Directed and architected by the repository owner, who set the aim, asked the questions that started each
method, chose what to keep and judged the results. The concepts, mathematics, code, measurements, literature
searches and text were produced by Claude (Anthropic) under that direction. Nothing here has been peer
reviewed; the report's "Threats to validity" section lists what to distrust first.
