# Support maps as collision shapes

Demo: `http://localhost:8123/wild/collide.html` (WebGPU). Method background: [CONCEPT.md](CONCEPT.md).

## Verdict

It works: the CPU collides against the same maps the GPU draws from, and the two agree to about 0.0001 units at the median, including while shapes morph and with rounded shapes made by adding two maps. It is **a modest reason for support maps to exist, not a decisive one**. The large mismatch belongs to stand-in collision shapes, not to triangles as such: a convex mesh collided by GJK against its own vertices also matches its drawing, and mesh support functions can be added and blended with no rebuild too. What the maps add is that one smooth curved shape, at one fixed size in memory, is both the picture and the collider, with no proxy to choose, author or keep in step. Drawing them stays much slower than triangles (CONCEPT.md: 14 to 25 times on its scenes).

## What was built

- 36 convex bodies dropped on a floor inside invisible walls: box, ellipsoid, cylinder, cone, tetrahedron, octahedron; rounded box, rounded tetrahedron and rounded disc (two maps added); two morphs (cube to ball, cone to cylinder) and a box whose rounding grows and shrinks. Bounding radii are roughly 0.4 to 0.65 units.
- Every body is `x(n) = wa·mapA(n) + wb·mapB(n)`. Changing shape is changing two numbers.
- 11 base shapes baked once into 128² maps (256 KB each). GPU and CPU do the same bilinear lookup (GPU in f32, CPU in f64).
- Drawing: the per-pixel search from `index.html`. Collision: GJK for distance, EPA for depth, all pairs behind a bounding-sphere test. Response: sequential impulses (see below). **The live demo collides on the CPU**; a GPU narrow phase was built and measured but is not wired into it.
- The panel can swap the collision shape for a box or a mesh hull (42 or 162 vertices) to see the mismatch.

## Shapes sticking together

The owner saw some shapes stick to others. In a headless run of the same code (10 seeds, 30 s each):

- **The narrow phase was not the cause.** No contact had a depth or normal that disagreed with a 600-direction check of the support functions.
- **Friction was.** It was limited per solver pass by the size of each normal correction, including corrections that took load away, and the passes added up. In 19.8% of frictional contact-steps the total friction exceeded 0.6 times the normal impulse; in one seed, 3% had friction with no normal load at all. That is glue.
- One contact point per pair let flat faces rock into each other, and the position push was weak.

Changes, following the usual Box2D-style recipe (from memory; Box3D's source was not consulted): accumulated normal and friction impulses with friction clamped to 0.6 of the normal; up to four contact points per pair, remembered between steps and warm started (dropped when a shape is morphing, since its surface moves); speculative contacts within 0.012 units; position correction once per pair at its deepest point, a little stronger; less angular damping. GJK also now requires a real separating plane before it reports "apart".

| 10 seeds, sampled 10 times a second after 4 s | Before | After |
|---|---|---|
| Friction beyond the friction cone | 19.8% of frictional contacts | 0% |
| Pair samples overlapping by more than 0.02 | 457 | 138 |
| Pair samples overlapping by more than 0.03 | 94 | 12 |
| Pairs overlapping by more than 0.03 for a full second | 3 | 0 |
| Slow bodies in mid-air with nothing under them | 0 | 0 |
| RMS speed after 30 s | 0.036 | 0.029 |

The last-but-one row means I did **not** reproduce "stuck" as a body hanging in the air. Whether the fix removes what the owner saw needs their eyes. The walls are invisible, so a body leaning on one can also look stuck.

## GPU narrow phase (first version)

The same GJK and EPA as the CPU, written as a compute shader in f32 (`NARROW` in `collide.html`), one thread per pair, reading the same map buffer. Run `col.gpuNarrow()`.

**Agreement with the CPU**, 4,096 random pairs at separations from −0.15 to +0.03:

| | Median | 99th | Worst |
|---|---|---|---|
| Separation difference | <0.00001 | 0.0004 | 0.027 |
| Normal angle, 3,352 overlapping pairs | 0.01° | 1.5° | 7° |

8 pairs differed by more than 0.01, none disagreed on touching or not (beyond 0.001), and EPA never failed to start. The contact point can differ by up to 0.32 where a whole face or edge is in contact.

**Speed** (GPU from timestamp queries; round trip is wall clock from upload to the results being readable on the CPU; medians of 20):

| Pairs in one dispatch | GPU pass | Round trip | CPU, same pairs | Pairs per ms: GPU pass / round trip / CPU |
|---|---|---|---|---|
| 64 | 0.46 ms | 3.0 ms | 0.81 ms | 139 / 21 / 80 |
| 128 | 1.6 ms | 3.3 ms | 1.7 ms | 81 / 39 / 73 |
| 512 | 1.6 ms | 5 to 67 ms (unsteady) | 7.5 ms | 313 / unreliable / 68 |
| 4,096 | 2.3 ms | 3.8 ms | 66 ms | 1786 / 1078 / 62 |
| 16,384 | 2.8 ms | 5.0 ms | 262 ms | 5951 / 3277 / 63 |

Other agents were using the same GPU, so round trips in particular are noisy (an earlier run gave 5 to 10 ms for the three large rows).

**What this means.** The demo asks about 80 pairs a step. At that size the GPU is no faster than the CPU and the round trip is several times slower, so the demo stays on the CPU. The GPU wins from a few hundred pairs, and by 50 to 100 times in raw throughput at thousands. To use it, the whole step has to live on the GPU so nothing is read back: (1) broad phase writing a pair list; (2) this pass, with bodies indexed instead of copied per pair; (3) contact points kept in a storage buffer for warm starting; (4) a solver that can run in parallel, either Jacobi with averaging (simple, softer stacks) or graph-coloured Gauss-Seidel (stiffer, more work); (5) integration, with the renderer reading the same body buffer. Steps 1, 3, 4 and 5 are not built. The cost of the narrow pass alone is about 1.5 to 2.5 ms a step at these sizes, so two steps a frame fit at 60 frames a second, but that is an estimate for a system that does not exist yet.

## Measured

NVIDIA ("blackwell"), Chromium browser pane, 1280×800, device pixel ratio 1, tab visible, 2026-12-24. Distances in scene units. CPU times are JavaScript with `performance.now`, timed in bulk.

### 1. Does the picture match the collision?

3,000 random pairs (random kinds, orientations and morph states) placed at a signed separation between −0.06 and +0.02. On the GPU, with the drawing shader's own search, one ray is fired at each body along the contact normal through the contact point. Error = gap between the two drawn surfaces minus the collision's separation.

| Pairs | Count | Median | 95th | 99th | Worst |
|---|---|---|---|---|---|
| All | 2,990 | 0.00012 | 0.0016 | 0.0050 | 0.063 |
| Both plain | 724 | 0.00005 | 0.0022 | 0.0070 | 0.063 |
| Includes a summed shape | 967 | 0.00016 | 0.0018 | 0.0054 | 0.030 |
| Includes a morphing shape | 1,299 | 0.00013 | 0.0013 | 0.0035 | 0.009 |

10 pairs had a ray miss and are excluded; 195 rays that started on a silhouette were moved 0.002 inward. 10 pairs were off by more than 0.01. Of the six worst, five were the renderer (a CPU ray against the same maps agreed with the collision; they involve cones or a tetrahedron, and raising the portal step limit to 96 did not remove them) and one (octahedron on octahedron) was a bad contact point from EPA (0.054 off sideways, while its depth was consistent).

**In the running scene** (1,200 steps, sampled every 20): 1,737 body contacts, drawn minus collision median 0.00011, 95th 0.0016, worst 0.014 (3 ray misses). Overlap at contacts, which is the solver's sinking and not a mismatch: median 0.004, worst 0.024.

### Against stand-in collision shapes

1,500 random pairs placed so that the collision shape says "just touching" (−0.001). Then: how far apart, or how deep, are the drawn shapes really? (Measured with GJK on the maps, which the table above checks against pixels.)

| Collide with | Median error | 95th | Worst | Visibly apart (>0.01) | Visibly overlapping (>0.01) |
|---|---|---|---|---|---|
| The drawn maps | <0.00001 | <0.00001 | 0.0014 | 0% | 0% |
| Box around each part | 0.19 | 0.55 | 0.91 | 96% | 0% |
| Mesh hull, 42 vertices | 0.0062 | 0.027 | 0.047 | 0% | 36% |
| Mesh hull, 162 vertices | 0.0011 | 0.0065 | 0.013 | 0% | 1.8% |
| Mesh hull, 642 vertices | 0.0003 | 0.0018 | 0.0049 | 0% | 0% |

The first row is the same function compared with itself, so it shows only solver tolerance. The same scene simulated with stand-ins gave, at body contacts, a median/95th drawn gap or overlap of 0.048/0.40 (box, 64% visibly apart), 0.011/0.040 (42 vertices) and 0.0050/0.012 (162 vertices). The maps' figures there are 0.004/0.012, all of it solver sinking.

Read the mesh rows fairly: they compare a low-polygon collider with the smooth shape drawn from the map. A triangle renderer that drew the 162-vertex mesh and collided with that same mesh would agree with itself.

### 2. Cost

Narrow phase, microseconds per pair query, 1,000 random pairs per row:

| Collide with | Apart (+0.03) | Touching (−0.01) | Deep (−0.15) |
|---|---|---|---|
| Support maps | 11.2 | 11.5 | 15.3 |
| Box | 4.9 | 5.2 | 6.1 |
| Hull, 42 vertices | 5.7 | 6.4 | 10.7 |
| Hull, 162 vertices | 11.8 | 13.4 | 20.0 |
| Hull, 642 vertices | 33 | 40 | 52 |

Pairs were placed by the map shapes, so for the stand-ins the column labels are approximate. Hull support is a plain scan over vertices; hill climbing would make the large hulls cheaper. So a map lookup costs about as much as a hull of 100 to 160 vertices, and does not grow with how curved the shape is.

Whole physics step (collision and response, 36 bodies), two steps per frame:

| Collide with | Falling, ms a frame | Settled, ms a frame | Pair queries a step, settled | Contacts, settled |
|---|---|---|---|---|
| Support maps | 1.2 | 1.9 | 82 | 145 |
| Hull, 162 vertices | 1.7 | 2.6 | 84 | 139 |
| Box | 0.6 | 0.9 | 52 | 154 |

Draw time, GPU timestamp queries, median of 25 samples of 10 passes each, 36 bodies, every pixel testing every body:

| Scene state | Shadows | No shadows |
|---|---|---|
| At the drop | 0.77 ms | 0.40 ms |
| Settled | 0.69 ms | 0.38 ms |

After porting the 42-plane proxy renderer, hardware-filtered `rgba32float` texture arrays, specialized shadowless proxy pipelines, and `32×32` light-space tile shadow binning (`buildShadowTiles` from `support-shaders.js`), GPU render time at 1280×800 (RTX 5080, 36 bodies after 60 steps) dropped to **0.081 ms** (no shadows), **0.288 ms** (hard shadows, vs `0.422 ms` untiled), and **0.446 ms** (two-sided soft shadows, lamp size 0.06, vs `0.635 ms` untiled), with **0 pixel difference** between tiled and untiled shadows and drawn-vs-collider median agreement `0.00018`.

No triangle renderer was timed for this scene.

### 3. Shapes that change

Morphs and sums collide correctly while changing, with nothing rebuilt: see the "morphing" and "summed" rows above (random morph states) and the running scene (895 contacts involving a morphing body, overlap median 0.005, worst 0.024, the same as the rest).

What a mesh collider would cost if it were rebuilt for a changed shape (one shape, per change):

| Directions | Resample the support | Resample and re-index triangles |
|---|---|---|
| 42 | 0.004 ms | 0.06 ms |
| 162 | 0.016 ms | 0.26 ms |
| 642 | 0.062 ms | 1.1 ms |

A true convex-hull rebuild or a mesh BVH refit was **not measured**. And it need not be paid: for a morph or sum of convex meshes, GJK can take the weighted sum of the two source meshes' support points directly, which is how the stand-in rows above handle changing shapes. A non-convex or concave-capable triangle collider would need the rebuild.

## Closest prior work

Colliding through support functions is standard: GJK (Gilbert, Johnson and Keerthi, 1988), EPA (van den Bergen, 2001), [Minkowski Portal Refinement](https://en.wikipedia.org/wiki/Minkowski_Portal_Refinement) (Snethen), and engines such as [Jolt](https://jrouwe.github.io/JoltPhysicsDocs/5.2.0/class_g_j_k_closest_point.html), which handle rounded shapes as a core plus a radius (a Minkowski sum). Precomputed support tables on the GPU exist for collision, for example the [Genesis support field](https://genesis-world.readthedocs.io/en/v1.2.1/_sources/user_guide/advanced_topics/support_field.md.txt). Ours differs only in that the renderer reads the same table. No new search was made for this study, so **no novelty is claimed**.

## Where it breaks

- Convex parts only. A concave object needs parts, and the splitter in `split.js` adds volume.
- The renderer's known weak spots (rims, apexes) show up as rare disagreements up to about 0.07, roughly a tenth of a body's radius, on single pixels.
- "Exact" means equal to the baked map, not to the ideal shape; the map makes shapes very slightly small (CONCEPT.md).
- Contact points are collected one per step, so a new flat contact takes a few steps to form a patch, and a morphing shape keeps only one. Tall stacks are still soft.
- The GPU narrow phase is measured on its own; nothing downstream of it runs on the GPU.
- Every pixel and every pair is tested directly; neither scales to thousands of bodies as written.

## Not verified

Other GPUs and CPUs; other browsers; a compiled (non-JavaScript) collision step; thin or very unequal shapes; fast bodies (no continuous collision); long-run stability. Pixel agreement was checked by rays along contact normals, not from the demo camera. The CPU cross-check covered only the six worst pairs.

## To reproduce

In the demo's console: `col.agreement()`, `col.diagnose()`, `col.proxies()`, `col.scene('map', 1200, 20)` (or `'box'`, `'h1'`, `'h2'`), `col.gpuNarrow()`, `col.pairCost()`, `col.frameCost('map')`, `col.rebuildCost()`, and `col.gpuTime()` after `col.reset()` and `col.run(960)`.


## Proxy renderer, separate hard-shadow path, and two-pass GPU narrow phase (2026-12-24)

Measured alone on RTX 5080 at 1280×800 against base commit `24f4c13` (`paper/video/footage/base/wild/collide.html`):

- **Drawing (`wild/collide.html`):** Ported the 42-plane proxy renderer, polish-free `refine()`, hardware-filtered `rgba32float` texture array, centered two-sided soft shadows (checking exact entry `t_in > 2e-3` so contact overlaps do not self-shadow), and the `amp <= 0` direct `partHit` hard-shadow path. GPU time (base → updated): no shadows `0.472 → 0.085–0.094 ms` (`5.0–5.5×`), hard shadows `0.714 → 0.322–0.328 ms` (`2.2×`), soft shadows `0.06` `0.859 → 0.433–0.439 ms` (`2.0×`). Fixed contact cache key overflow (`i * 65536 + j`).
- **Drawn vs collider agreement (2,990 random pairs):** median `0.00017` (base `0.00012`), p95 `0.00209` (base `0.00164`), p99 `0.00586`, max `0.0629` (base `0.0628`), `0` EPA failures.
- **Two-pass GPU narrow phase (`NARROW_GJK` + indirect `NARROW_EPA` with bit-packed faces):**
  - 4,096 pairs: `2.03–2.05 ms` GPU (`2,001–2,016 pairs/ms`, round trip `2.8–3.8 ms`, CPU `57.4–57.7 ms`; base `2.228 ms` GPU).
  - 16,384 pairs: `2.25–2.29 ms` GPU (`7,142–7,269 pairs/ms`, round trip `5.1–6.3 ms`, CPU `227.6–236.2 ms`; base `2.818 ms` GPU, `+23–25%` faster).
  - Agreement vs CPU (4,096 pairs): `0` touching disagreements, `0` EPA failures, separation difference median `0`, p95 `0.00002`, normal angle median `0.00987°` (identical to base).

## Full GPU-resident rigid-body physics, 3D spatial grid broad phase, and always-tiled GPU `64×64` shadow binning (`wild/gpu-physics.js`, 2026-12-24)

Closes the earlier "nothing downstream of it runs on the GPU" limitation. Checking **"Physics on GPU (zero readback)"** in `wild/collide.html` runs the entire physics step (`csPrep` → exact `16×16×16` 3D uniform spatial grid broad phase `csGridCount`/`csGridScan`/`csGridFill`/`csGridBroad` with 5 arena walls → `csPrepInd` → `csPhysGjk` → indirect `csPhysEpa` → 6 iterations of fixed-point `i32` atomic relaxed-Jacobi `csSolveContacts` + `csSolveApply` → `csIntegrate`) plus an always-active GPU `64×64` light-space shadow tile binner (`csShBounds`/`csShCount`/`csShScan`/`csShFill` with exact 2D circle-vs-tile-AABB culling, `MAX_SH_REFS = 2,097,152`, no untiled fallback in GPU-physics mode) plus `penBound` separating-plane early-exit and an O(1) circular linked-list 2D EPA directly on the renderer's shared `parts` (`pbo`) storage buffer with **zero CPU readback per frame** (morphing shapes update their weights live on GPU inside conservative static 42-plane proxies).

Measured alone on RTX 5080 at `1280×800` via `col.gpuWorldBench(n, 90, 25, 1280, 800)` (2 substeps/frame, `0` NaN, `0` out-of-bounds, `shTilesActive: true` across all runs; 36 & 128 rows from Pass 3 `32×32` tiles, 256–1,024 rows re-measured in Pass 5 with `64×64` circle-culled tiles):

| Bodies | GPU physics (2 substeps, 3D grid) | GPU sh bin | Render off | Render hard (GPU tiled) | Render soft 0.06 (GPU tiled) | Combined GPU (phys + bin + soft) | Pairs / EPA / contacts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 36 *(Pass 3)* | **0.846 ms** | 0.046 ms | 0.087 ms | 0.256 ms | 0.426 ms | **1.512 ms** | 68 / 38 / 187 |
| 128 *(Pass 3)* | **1.903 ms** | 0.044 ms | 0.233 ms | 0.961 ms | 1.714 ms | **4.064 ms** | 787 / 416 / 917 |
| 256 | **2.382 ms** | 0.149 ms | 0.432 ms | **2.467 ms** | **4.091 ms** (was 4.906) | **6.699 ms** (was 7.443) | 2,958 / 1,553 / 2,571 |
| 512 | **2.718 ms** | 0.110 ms | 0.519 ms | **3.064 ms** | **5.346 ms** (was 6.356) | **8.319 ms** (was 9.330) | 6,031 / 3,109 / 4,877 |
| 1,024 | **2.892 ms** | 0.077 ms | 0.676 ms | **4.339 ms** | **7.675 ms** (was 9.288, −17.4%) | **11.080 ms** (was 12.250, −9.6%) | 13,861 / 7,215 / 10,182 |

At 1,024 live-morphing support-map rigid bodies (`13,861` pairs, `7,215` EPA jobs, `10,182` contacts), upgrading to always-tiled `64×64` circle-culled GPU shadow binning + `penBound` early-exit + O(1) linked-list 2D EPA cuts soft-shadow render from `9.288 → 7.675 ms` (`−17.4%`) and combined physics+bin+soft-render from `12.250 → 11.080 ms` (`90 FPS`) with zero CPU readback. Limits: the fixed `16×16×16` grid is sized to the arena and uses a cell size of `max(2*maxR + MARGIN, 2*HALF/16)`; multi-scale scenes with extreme size ratios would need a hierarchical grid or LBVH.

## Pass 6: 2-pass deferred support-map renderer, `portalAhead()`, light-depth Z-skip, 12-kind instancing, and texture-cached GPU physics (2026-12-25)

Because `fsProxy` writes `@builtin(frag_depth)` (disabling hardware Early-Z), running `sunlight()` inline multiplied soft-shadow work by 3–6× pile overdraw on 1,024 stacked bodies, while `shadowPart()` still called full 24-iteration `enter()` on straddling parts, `shList` tested occluders behind the shaded point, GPU-physics mode issued 1,024 separate draw calls for 12 proxy shapes, and physics shaders ran manual 4-tap storage bilinear filtering.

Upgraded `wild/collide.html` and `wild/gpu-physics.js`:
- **2-pass Deferred Support-Map Renderer:** Pass 1 (`fsGeom`) rasterizes 42-plane proxies into `gbPos` (`rgba32float`: world `p`, `pi`) + `gbNorm` (`rgba16float`: `n`, hit) + `depth32float` with zero shadow work; Pass 2 (`fsLit`) executes a single fullscreen lighting + shadow pass so `sunlight()` runs at most once per visible screen pixel.
- **`portalAhead()` + fast hard shadows + world-space sphere-cone pre-cull:** Replaced 24-iter `enter()` inside `shadowPart()` with 8-iter early-exit `portalAhead()` reusing Step-1 `(A, B, C)`, routed hard shadows (`amp <= 0`) through `shadowPart(i, p, l, 0.)` (skipping 3D portal refinement whenever `bq < -rb - 2e-3`), and hoisted the orthogonal-invariant `bq`/`off2` sphere-cone rejection before local-space matrix transforms.
- **Light-depth Z-rejection in `shList`:** Packed `(zHiQ << 16) | bodyIdx` into `shList` (quantized conservative `dot(c, sunDir) + r + 1e-3`, with `[zMin, zScale, zMax, on]` in `shMeta[3]`), skipping occluders strictly behind `p` along the sun direction before loading the 96-byte `Part` struct. Verified **bit-for-bit identical PNG output** (`exactByteEqual: true`) against brute-force untiled shadows (`shTiles = false`) on 256 GPU bodies (`412,150` bytes), 1,024 GPU bodies (`452,150` soft / `447,344` hard), and 36 CPU-simulated bodies (`310,119` bytes; `0.190` vs `0.296 ms`).
- **12-kind instanced proxy drawing & texture-cached GPU physics:** Grouped the 1,024 GPU bodies by `KINDS` into 12 instanced `draw()` calls via `instIdsBuf`, switched `SHADER_PHYS_BROAD`/`SHADER_PHYS_GRID_BROAD`/`SHADER_PHYS_GJK`/`SHADER_PHYS_EPA` to hardware `textureSampleLevel` when `float32-filterable` is available (forced non-`float32-filterable` storage fallback also verified on 256 GPU bodies: `2.371 ms` phys, `1.009 ms` soft, `3.460 ms` combined, `0` NaN/OOB/errors), and cached coalesced `gridPosR` (`vec4f(pos, r)`) in `csGridFill` to avoid random 96-byte `parts[j]` loads in `csGridBroad`.

Measured alone on RTX 5080 at `1280×800` via `col.gpuWorldBench(n, 80, 25, 1280, 800)` (2 substeps/frame, `0` NaN, `0` OOB, `shTilesActive: true`, `0` WebGPU/JS errors; 500-pair drawn-vs-collider `agreement()`: median `0.00018`, p95 `0.00211`, 0 EPA failures):

| Bodies | GPU physics (2 substeps) | GPU sh bin | Render off | Render hard (deferred + tiled) | Render soft 0.06 (deferred + tiled) | Combined GPU (phys + bin + soft) | Speedup vs Pass 5 (soft / combined) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | **2.146 ms** (was 2.422) | 0.146 ms | 0.444 ms | **0.608 ms** (was 2.497) | **0.728 ms** (was 4.103) | **3.214 ms** (was 6.677) | **5.64× / 2.08×** |
| 512 | **2.320 ms** (was 2.653) | 0.111 ms | 0.524 ms | **0.666 ms** (was 3.061) | **0.808 ms** (was 5.302) | **3.539 ms** (was 8.294) | **6.56× / 2.34×** |
| 1,024 | **2.663 ms** (was 2.972) | 0.079 ms | 0.668 ms | **0.799 ms** (was 4.242) | **0.942 ms** (was 7.593) | **3.807 ms** (was 10.878) | **8.06× / 2.86×** |

At 1,024 live-morphing support-map rigid bodies (`13,767` pairs, `7,017` EPA jobs, `9,981` contacts), soft-shadow rendering drops **`8.06×`** (`7.593 → 0.942 ms`, only `+0.274 ms` over shadowless!) and combined physics + shadow binning + deferred soft-shadow rendering drops **`2.86×`** (`10.878 → 3.807 ms`, **`262 FPS`**) with zero CPU readback. Trade-off: adds `24 MB` of G-buffer targets (`rgba32float` pos/id + `rgba16float` normal) at `1280×800`.
