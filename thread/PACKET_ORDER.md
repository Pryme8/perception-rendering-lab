# Thread order as a packet-file order

> **Current status of the codec work (2026-12-25, orchestrator). Read this before the sections below.**
> The sections below are a running log; several ratios in them are superseded. In particular, every "times smaller
> than Draco mesh" figure from `subdiv_compress.mjs` (5.2, 3.1, 1.55) used a handicapped Draco setup, and the 2 to 4
> times figures from `rd_compare.mjs` are for smooth shapes we generated. What stands:
> - On the Stanford bunny and Armadillo `RSI5` is 1.2 to 1.4 times smaller than Draco mesh with stored normals at equal surface error (level, 0.87 to 1.17, against Draco rebuilding normals from its triangles), 1.25 to 1.5 times at the same bit setting
>   (Armadillo 357 against 501 KB at 16-bit positions, 10-bit normals) and decodes 4 to 8 times slower.
> - Against MPEG G-PCC (octree, positions only) it is smaller at 14 bits and larger at 12 bits on the Armadillo.
> - Simple re-sampling coders of our own (`resample_baseline.mjs`) beat it at fine precision on shapes laid out on
>   their grids; it needs no such layout.
> - The principle is that of normal meshes (2000) and progressive point set surfaces (2003).
> Tables and links: `PAPER_NOTES.md`, entries dated 2026-12-25. Next steps for the codec: `thread/NEON_BRIEF.md`.

Question: is the thread order a better order for the resonant `.rsp` packet file than the progressive order it has now?
Script: `node thread/packet_order.mjs` (plain Node, about 40 s; prints per-shape tables as well as the means below).

## Verdict

Yes, but only if the file also gets a delta and deflate step: then thread order gives **8.5 bytes a packet against
11.1** for the progressive order with the same codec (24% smaller) and 16 today, and prefixes stay about as good.
In the present fixed 16-byte record, order changes nothing that matters, so there is no reason to reorder without
the codec.

## What was measured

- Shapes: sphere (radius 1.15), cube (half-side 0.9, one flat colour per face), (2,3) torus knot tube. Sphere and
  knot have smoothly varying colour.
- Packet set: a copy of resonant's `progressive()` on 72,000 area-uniform random points, aiming at 12,000 packets
  (11,909 to 12,000 came out). The same set is used for every order. Three seeds each; delta + deflate differs by
  at most 0.04 bytes between seeds.
- Record: the quantisation of resonant's `encode()`: position 3 x 16 bits over ±1.5, octahedral normal 2 x 16 bits,
  colour 3 x 8 bits. That is 13 bytes of data in a 16-byte record. The codecs are lossless on those integers.
- **Thread order here** means resonant's nine levels, and inside each level a nearest-unvisited walk that starts
  where the last level ended (the rule in `thread/index.html`). The thread demo's own radii, twist-angle normals
  and tunnel marks are not used. The thread order is therefore already "levels + thread inside each level".
- Delta: each field minus the previous packet's, wrapped, zigzagged. Deflate: Node zlib level 9, byte planes split
  by field. "Widths per 128": fixed bit width per field in each block of 128, width bytes counted.
- Prefix gap: the largest distance from any packet of the full set to the nearest kept one, divided by the covering
  radius of a perfect hexagonal arrangement of that many points (1 = ideal). "Worst" is over 41 log-spaced prefix
  lengths from 1/32 to the whole file. "Thin" is the share of the full set farther than 0.75 x mean spacing
  (sqrt(area / count)) from any kept packet.

## Results (means over shapes and seeds; header excluded)

| Order | Widths per 128 | Delta + deflate | Same, cut in 9 level chunks | Gap at 1/16, 1/4, 1/2 | Worst gap | Thin, average / worst |
|---|---|---|---|---|---|---|
| Progressive (now) | 13.06 | 11.14 | 11.21 | 1.51, 1.55, 1.56 | 1.58 | 1.2 / 3.3% |
| Farthest point | 13.06 | 11.14 | 11.21 | 1.21, 1.12, 1.11 | 1.24 | 0.0 / 0.2% |
| Morton, whole file | 10.31 | 8.13 | 8.34 | 22.8, 34.3, 43.1 | 43.2 | 69 / 93% |
| Walk, whole file, no levels | 9.67 | 7.58 | 7.84 | 19.9, 22.3, 23.3 | 29.3 | 64 / 91% |
| **Thread (levels + walk)** | **11.20** | **8.52** | **8.61** | **1.59, 1.60, 1.60** | **1.73** | **2.5 / 5.4%** |
| Levels + Morton | 11.98 | 8.94 | 9.05 | 1.60, 1.60, 1.60 | 1.74 | 2.5 / 5.2% |
| Levels + walk, runs of 32 shuffled | 12.95 | 8.71 | 8.80 | 1.60, 1.60, 1.61 | 1.73 | 2.5 / 5.2% |
| Levels + walk, runs of 8 shuffled | 13.04 | 9.12 | 9.23 | 1.60, 1.60, 1.61 | 1.73 | 2.4 / 5.2% |

Other figures:

- One fixed width per field over the whole file saves nothing for any order (13.00; 12.92 to 13.00 by shape): a
  single long jump or normal wrap sets the width.
- Delta + deflate by shape, progressive against thread: sphere 13.00 / 10.56, cube 7.43 / 4.35, knot 12.98 / 10.65.
  On the smooth shapes the progressive deltas do not compress at all.
- Thread order, by part: position 4.6 bytes, normal 2.4, colour 1.4.
- Deflating the present 16-byte records with no delta: 11.64 progressive, 11.50 thread (14.3 to 14.4 on sphere and
  knot, so without delta deflate does not even reach the 13 bytes of data there, and order hardly matters.
- With a coarser record (position 14 bits, normal 2 x 8), delta + deflate: progressive 9.32, thread 6.24. This
  loses accuracy, and the effect on the picture was not measured.

## Where it breaks

- **Far from the thread demo's 4 bytes.** The record here has 16-bit positions, two 16-bit normal numbers and
  colour; the demo has 14-bit positions, one twist angle, no colour, and reports an entropy estimate. The low
  position bits of randomly placed packets are noise that no order removes.
- **Levels cost compression.** Dropping them would give 7.6, but the prefixes are then useless.
- **Mid-level prefixes are uneven.** A thread-order prefix that stops inside a level has one region at the new
  density and the rest at the old. The progressive order thins the new level everywhere. The largest gap is
  1.73 against 1.58 and the thin share is about double. Shuffling short runs did not improve either number.
- **The present order is not the best progressive order.** Farthest point has clearly better prefixes (1.1 to 1.2) and
  compresses as badly as the present order. It was not tried with levels plus a walk.
- **Truncated files.** One deflate stream per field plane cannot be cut at an arbitrary packet. Compressing each
  level separately keeps level-sized streaming at a cost of about 0.1 byte. Finer cuts were not measured.

## Not tested

- How any prefix looks when rendered; in particular whether thread order's mid-level unevenness shows as holes.
- GPU time with the new order (nearby packets drawn one after another may help or hurt).
- Real meshes, textured colour, noisy normals, other packet counts (only about 12,000).
- A real decoder in the browser and its load time. An arithmetic coder or a better predictor than "previous packet".
- Spacing-aware quantisation or a surface-aligned position code, which would likely save more than reordering.
- No prior-art search was made; nothing here is claimed as new. Point-cloud compression by ordering and delta
  coding is well established (see `CONCEPT.md`).

## Suggestion for resonant

A second file version: same header, packets in thread order, delta coded, deflated one level at a time
(the browser's `DecompressionStream` should be enough; not tried). Reordering can be done at save time on the output
of `progressive()`, because it only permutes packets inside a level. It needs the level boundaries, which
`progressive()` does not return at present, and it changes which packets a mid-level count setting shows.

## Against Draco and meshoptimizer (2026-12-24)

`node thread/codec_compare.mjs` (draco3d 1.5.9, meshoptimizer 1.3.0, both from npm). Every codec gets the same
points, already rounded to a cubic grid, and must return them exactly; order is free. Bytes a point, 200,000 random
points on the knot surface with RGB, and a SIMULATED one-turn laser scan (64 rings, 4,000 steps, 243,775 returns,
intensity, 1 cm range noise; a made-up street, not real LiDAR data).

| | Knot 16 bit, xyz | Knot 16 bit, xyz+RGB | Scan 16 bit, xyz | Scan 16 bit, xyz+I | Scan 12 bit, xyz+I |
|---|---|---|---|---|---|
| Raw | 6 | 9 | 6 | 7 | 7 |
| Draco kd-tree (orders points itself) | 3.44 | 6.97 | 1.98 | 2.82 | 1.23 |
| meshoptimizer + deflate, grid-curve (Morton) order | 3.90 | 5.02 | 2.00 | 2.80 | 1.36 |
| Our delta + deflate, grid-curve order | 3.84 | 4.99 | 1.93 | 2.58 | 1.16 |
| Our delta + deflate, scanner's firing order | n/a | n/a | 1.84 | 2.51 | 1.12 |
| Our delta + deflate, one thread | 3.52 | 4.41 | 1.62 | 2.26 | 0.98 |
| meshoptimizer + deflate, one thread | 3.60 | 4.56 | 1.63 | 2.42 | 1.16 |
| Draco sequential, one thread | 3.40 | 4.18 | 1.79 | 2.43 | 1.10 |

What this supports:
- Thread order beats the grid-curve order in every row, by 8 to 16% with our packing, and beats the scanner's own firing order by about 10%.
- The order works as a pre-pass for existing tools. Fed points in thread order, meshoptimizer's vertex codec gets 8 to 18% smaller than with
  the grid-curve order, and Draco's sequential mode goes from no gain at all (6.01 on the knot) to the smallest file on the knot. The files
  stay ordinary Draco and meshoptimizer files.
- Against Draco's kd-tree mode, positions alone on random surface points are a tie (within 3%). With colour the thread order is 37 to 40%
  smaller on the knot, because the kd-tree's order is poor for attributes. On the simulated scan it is 18 to 20% smaller.

What it does not support:
- No real scan was used. Real LiDAR has dropouts, several echoes and moving objects.
- Not compared with LAZ (the usual LiDAR codec), MPEG G-PCC, or the Gaussian-splat formats. Those are the real competition.
- Triangle meshes were not tested; Draco's mesh mode predicts from connectivity and should win there.
- Making the thread is slow as written: 0.3 s for 200,000 surface points but 17 s for the 243,775-point scan (nearest-unvisited search
  that crawls where the scan is sparse). Decoding costs nothing extra.
- One run each, one seed each. The Draco kd-tree round trip was checked on positions; our packing is checked on every run.

## A real scan and LAZ (2026-12-24)

Same script, with `thread/external/autzen_trim.laz` present (110,000 points, airborne, LAS 1.2 format 3, 1 cm grid, 603,353
bytes, fetched from the laz-perf project's test data; not kept in the repository). The npm LAZ package only decodes, so LAZ's
figure is the file's own point data, and ours packs the identical 34-byte records (every field, unpacked again to check).

| Bytes a point | positions (raw 12) | + intensity + RGB (raw 20) | whole record (raw 34) |
|---|---|---|---|
| LAZ, the file itself | | | 5.47 |
| Our delta + deflate, file (scanner) order | 2.97 | 5.59 | 6.36 |
| Our delta + deflate, one thread | 3.09 | 5.53 | 7.94 |
| Our delta + deflate, grid-curve order | 3.56 | 6.29 | 10.34 |
| Draco kd-tree, 17 bits | 3.19 | | |
| meshoptimizer + deflate, one thread / file order | 3.23 / 3.24 | | |

The simulated scan flattered the thread. On this real tile the scanner's own order is already as good as the thread for
positions (2.97 against 3.09), and LAZ beats our generic packing on whole records by 14% in file order and 31% with the thread,
because time stamps, return numbers and source ids follow the scanner, not space. The thread still beats the grid-curve order
(3.09 against 3.56). One tile. The claim that survives: thread order helps data that has no good order already.

## Triangle meshes (2026-12-24)

`node thread/mesh_compare.mjs`. Made meshes (bumpy sphere, knot tube; very regular, no UV seams, no hard edges), 14-bit
positions, byte normals, 32-bit indices. Bytes a vertex for the whole mesh after meshoptimizer's codecs and deflate, with the
vertex and triangle parts; all meshoptimizer rows are decoded again and checked.

| | Sphere 163,842 v: total (vertices + triangles) | Knot tube 76,800 v |
|---|---|---|
| No ordering | 14.95 (7.87 + 7.09) | 12.85 (7.82 + 5.02) |
| meshoptimizer as normally used | 4.42 (4.11 + 0.31) | 3.05 (2.97 + 0.08) |
| Vertices on one thread, triangles in meshoptimizer order | 5.16 (3.08 + 2.09) | 2.79 (1.43 + 1.36) |
| Vertices on one thread, triangles sorted along it | 5.40 (3.08 + 2.32) | 2.31 (1.43 + 0.88) |
| Triangles on one thread, vertices by first use | 4.77 (3.59 + 1.18) | 3.32 (2.45 + 0.88) |
| Draco mesh mode | 1.37 | 1.21 |

- The thread makes the vertex data 25% smaller on the sphere (13% on the 40,962-vertex one) and 52% smaller on the knot tube.
- It makes the triangle list several times larger, because meshoptimizer's index codec expects vertices in order of first use.
  Net: 17 to 21% worse than normal meshoptimizer on the spheres, 9 to 24% better on the knot tube (a regular grid, a kind case).
- Draco's mesh mode is 2.5 to 3.2 times smaller than any of these and orders everything itself, so the thread has nothing to add there.
- Not tested: real models. Open idea: a triangle-list coder that predicts indices from the thread, to keep the vertex gain.

## Gaussian splats (2026-12-24)

`node thread/splat_compare.mjs` on two real files from Babylon.js's public assets (not kept in the repository):
gs_Skull.splat (162,598 splats) and Halo_Believe.splat (345,217). Every row codes the same quantised 20-byte record
(position 3 x 16 bits, log scale 3 x 12 bits, colour and rotation bytes as in the file) and is unpacked and checked.
Bytes a splat; the .splat file itself is 32, and 30.8 when simply deflated.

| | Skull | Halo |
|---|---|---|
| Our delta + deflate, file order | 17.58 | 17.63 |
| Our delta + deflate, grid-curve (Morton) order | 15.35 | 15.01 |
| Draco kd-tree | 14.81 | 14.52 |
| Our delta + deflate, one thread (nearest in space) | 14.91 | 14.56 |
| Our delta + deflate, one thread (nearest in space and colour) | 14.51 | 14.21 |
| meshoptimizer + deflate, Morton / thread with colour | 15.62 / 15.09 | 15.43 / 14.89 |

By field, Halo, Morton against the space-only thread: position 3.69 to 3.37, scale 4.08 to 4.03, colour 3.85 to 3.80,
rotation 3.38 to 3.34. Letting the thread also prefer a like-coloured neighbour moves colour to 3.22 and position back to 3.67.

- The gain is real but small: 3% over Morton with the plain thread, 5% with the colour-aware one, 2% over Draco's kd-tree.
- Only position responds much to order. Scale, colour and rotation barely change between neighbouring splats, so about 11 of the
  14 bytes are close to noise for any ordering. The earlier 37 to 40% was on smooth made-up colours; real splats are not smooth.
- Not compared with the formats built for splats (SPZ, SOG, compressed PLY). They win by coding the attributes more coarsely
  or as images, which is a different lever from ordering. No spherical harmonics in these files.


## Balanced KD-tree walk and 3D Hilbert curve baseline (2026-12-24)

- **Exact KD-tree walk (`thread/fast_thread.mjs`):** Replaced the uniform spatial grid with a balanced median-split KD-tree (3-way partition + in-leaf swap-removal). Verified against brute-force nearest-unvisited on 6 cases (uniform, clustered, duplicates, colour-weighted, n=17, n=2) with 0 wrong steps. Walk time dropped from 28.96 s to 259 ms (112×) on the 243,775-point simulated scan, 846 → 87 ms on `autzen_trim.laz`, and 1,075 → 319 ms on `Halo_Believe.splat`.
- **3D Hilbert curve baseline (Skilling 2004, verified 512/512 unit steps):** Added alongside Morton order in `packet_order.mjs`, `codec_compare.mjs`, and `splat_compare.mjs`. Thread order remains smaller than 3D Hilbert across packets (`levels + Hilbert` 8.84 → `thread` 8.52 → `farthest levels + walk` 8.51 B/packet), 200k knot pos+RGB (Hilbert 4.89 → thread 4.41; Draco sequential + thread 4.18), and real splats (`gs_Skull`: Hilbert 15.21 → thread 14.91 / colour-weighted 14.51; `Halo_Believe`: Hilbert 14.90 → thread 14.56 / colour-weighted 14.22).
- **Second-order linear position prediction (`packet_order.mjs`):** Negative result (8.52 B/packet at `alpha = 0.5`, 8.60 at `alpha = 1.0`, vs 8.52 first-order delta).

## Relational anchors, branching MST, integer spectral lifting, and rigid-transform instancing (2026-12-24)

Measured losslessly (`node thread/relational_compare.mjs`; every codec decodes and verifies bit-exact multiset equality against the quantized input records, using the same byte-plane zigzag + zlib level 9 deflate backend):

| Dataset | Raw B | 1 Global Ref | 3D Hilbert | One Thread | Anchor Hub (C=32) | MST Tree (res+topo) | Anchor PCA+Haar | Anchor PCA+Chain | Rigid Dict (KD C=32) | Rigid Dict (Component) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `sphere` (12k pkts) | 13 | 12.80 | 10.01 | 9.48 | 10.58 | **9.32** (9.05+0.27) | 10.41 | 10.02 | 9.95 (2/512) | — |
| `cube` (12k pkts) | 13 | 6.59 | 3.85 | **3.64** | 4.09 | 3.77 (3.50+0.27) | 4.49 | 4.12 | 3.95 (153/512) | — |
| `knot` (12k pkts) | 13 | 12.71 | 10.18 | 9.63 | 10.79 | **9.54** (9.27+0.27) | 10.71 | 10.22 | 10.15 (0/512) | — |
| `arch` (8 rotated copies, 12k pkts) | 13 | 5.64 | 4.71 | 3.54 | 5.33 | 2.97 (2.93+0.04) | 6.41 | 5.38 | 4.73 (7/512) | **0.85** (7/8) |
| `gs_Skull.splat` (32,768 splats) | 20 | 17.19 | 15.90 | **15.58** | 16.61 | 15.66 (15.40+0.26) | 16.26 | 16.30 | 15.94 (2/1024) | — |

Takeaways:
- **Branching MST baseline (Merry et al. 2006):** Across `sphere`/`cube`/`knot`, MST averages **7.54 B/pt** vs **7.58 B/pt** for whole-file `One Thread` (0.5% difference): eliminating dead-end chain jumps trims residuals by 0.14–0.43 B/pt, while storing the tree branching degree costs ~0.26–0.27 B/pt. On disconnected multi-object scenes (`arch`), MST wins by 16% (2.97 vs 3.54 B/pt).
- **Single global reference, local hub-and-spoke anchors, and anchor PCA + integer Haar lifting:** All lose to `One Thread` on every tested dataset (full-object diameter entropy, $\sqrt{C/\pi}$ cluster-radius penalty, and 9-shear integer lifting rounding noise + chunk resets). Hub-and-spoke buys spatial random access, not compression ratio.
- **Rigid-transform dictionary:** World-axis KD-tree chunking destroys rotational symmetry (matching only 7/512 chunks on `arch`). When the precursor scan segments natural connected components, rigid instancing (`(anchor_id, R, t)` + exact ±1 LSB quantization residuals) drops `arch` from 3.54 B/pt (`One Thread`) to **0.85 B/pt** (4.16× smaller), but offers no gain on unique non-repeating shapes (`sphere`, `knot`, `gs_Skull`).

## Parabolic osculating-surface geometry, zero-topology causal k-NN MLS, CARC, and Context Octree (`thread/advanced_compress.mjs`, 2026-12-24)

Measured strictly losslessly (`node thread/advanced_compress.mjs`; every codec encodes and decodes the exact quantized integer records and verifies bit-exact multiset recovery; `CARC` = 30-bit Witten–Neal–Cleary adaptive binary range coder with magnitude-class & step-distance `|dp|` variance contexts, zero external dependencies):

| Dataset | Raw B | Hilbert+Def | Thread+Def | Thread+Brotli | Draco KD-tree | Draco Seq (thr) | **Pred+CARC** | Octree+Causal | vs Thr+Def | vs Thr+Brotli | vs Draco KD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sphere` (12k pkts) | 13 | 10.01 | 9.48 | 8.49 | 9.86 | 8.69 | **5.27** | 6.17 | **−44.5%** | **−38.0%** | **−46.6%** |
| `cube` (12k pkts) | 13 | 3.85 | 3.64 | 3.21 | **3.13** | 3.96 | 3.15 | 3.40 | −13.4% | −1.8% | +0.8% |
| `knot` (12k pkts) | 13 | 10.18 | 9.63 | 8.81 | 10.07 | 8.95 | **6.10** | 6.79 | **−36.7%** | **−30.8%** | **−39.4%** |
| `arch` (8 copies, 12k) | 13 | 4.71 | 3.54 | **2.95** | 3.72 | 4.24 | 3.42 (0.53 w/ `RSI3`) | 4.22 | −3.3% | +16.1% | −8.0% |
| `gs_Skull.splat` (50k) | 20 | 15.85 | 15.38 | 14.80 | 15.18 | 15.01 | 14.79 (`SO(3)`: 14.79) | **14.69** | −3.8% | 0.0% | −2.6% |
| `Halo_Believe.splat` (50k) | 20 | 16.00 | 15.75 | 15.12 | 15.34 | 15.21 | 15.06 (`SO(3)`: 15.06) | **14.98** | −4.4% | −0.4% | −1.8% |
| `autzen_trim.laz` (110k pos) | 6 | 3.23 | 2.85 | **2.47** | 2.83 | 3.05 | 2.66 | 2.88 | −6.7% | +7.5% | −6.1% |

Position-only geometry coding (bytes/point, 16-bit XYZ, 100% lossless; Draco KD-tree at `SetSpeedOptions(0,0)`):

| Dataset | Draco KD pos | Thread+CARC pos | Tangent-Plane+CARC pos | Parabolic Osculating+CARC pos | Context Octree (16-level) pos | Winner |
|---|---:|---:|---:|---:|---:|---|
| `sphere` (12k) | 4.16 | 4.12 | 3.45 | **3.07** | 4.08 | **Parabolic+CARC (−26.2% vs Draco, −24.8% vs Octree)** |
| `cube` (12k) | 3.00 | 3.04 | **2.94** | **2.94** | 3.22 | **Tangent+CARC (−2.0% vs Draco, −8.7% vs Octree)** |
| `knot` (12k) | 4.08 | 4.05 | 3.71 | **3.31** | 4.01 | **Parabolic+CARC (−18.9% vs Draco, −17.5% vs Octree)** |
| `arch` (12k) | 3.54 | 3.37 | **2.94** | **2.94** | 3.72 | **Tangent+CARC (−16.9% vs Draco, −21.0% vs Octree)** |
| `gs_Skull.splat` (50k) | 3.60 | 3.69 | 3.69 | 3.69 | **3.58** | Context Octree (−0.6% vs Draco) |
| `Halo_Believe.splat` (50k) | 3.80 | 3.86 | 3.86 | 3.86 | **3.78** | Context Octree (−0.5% vs Draco) |
| `autzen_trim.laz` (110k) | 2.83 | **2.66** | **2.66** | **2.66** | 2.88 | **Thread+CARC (−6.1% vs Draco; Thread+Brotli 2.47)** |

Key findings:
- **2nd-order parabolic osculating-surface geometry prediction (0 overhead bits):** Using the already-decoded previous normal `n_{k-1}` plus a regularized 2D second-fundamental-form fit `[k11, k12, k22]` from causal already-decoded neighbor normals predicts the dominant-axis step $\widehat{\Delta p_a} = \operatorname{round}(\Delta p_{a,\text{tan}} + \text{sagitta}/n_a)$ bit-exactly, dropping `sphere` position from `4.12 → 3.07 B/pt` and `knot` from `4.05 → 3.31 B/pt`, beating a 16-level 6-neighbor Context-Coded Octree by **17.5–24.8%** on smooth oriented surfaces.
- **Zero-topology causal spatial k-NN linear MLS attribute prediction (0 topology bits):** Once `p_k` is decoded, querying a causal spatial hash of already-decoded points `0..k-1` eliminates dead-end thread jump spikes for normals and colours without storing any tree topology, fitting a local 2D tangent-plane linear gradient to predict normals and RGB (`sphere` total drops `7.70 → 5.64`, and `5.27 B/pt` with parabolic positions; `knot` drops `8.36 → 6.50 → 6.10 B/pt`; encode/decode ~70 ms in pure JS).
- **Real Gaussian splats (honest negative result on attributes):** Replacing `deflate` with CARC + causal k-NN yields only `3.8–4.4%` (`15.38 → 14.79` on `gs_Skull`, `15.75 → 15.06` on `Halo_Believe`), and $SO(3)$-exact quaternion sign canonicalization (`q ≡ -q`) gives **0.00 B/pt** gain — confirming per-splat scale/color/rotation in real 3DGS files are near-white-noise locally and require lossy quantization/codebooks (SPZ/SOG) rather than lossless prediction. Context Octree edges out positions by `0.08–0.11 B/pt` on volumetric splats.
- **Live browser integration (`thread/packet_carc.mjs` → `RSI3` / `RSI4` in `resonant/engine.html`):** Non-progressive `RSI3` (per-part optimal `Parabolic+Causal+CARC` vs `deflate` + rigid instancing + sparse exact crease clips) shrinks live `show.rsi` from `213.0 KB` (`5.84 B/pkt`) to `174.3 KB` (`4.78 B/pkt`, `3.35×` vs `.rsp`) and `arch64.rsi` from `52.5 KB` (`0.579`) to `48.1 KB` (`0.529 B/logical pkt`, `30.23×` vs flat `.rsp`).

## Progressive hierarchical parent-subdivision with 360° interpolation (`thread/progressive_compress.mjs`, `RSI4`, 2026-12-24)

In `One Thread + deflate`, splitting packets into progressive levels paid a `+0.93 B/pt` penalty (`8.51` vs `7.58 B/pt`) because walking sparse levels lengthens steps. Anchoring each fine point in level $L$ to its nearest already-decoded coarse parent $c \in (0..L-1)$ (coding per-parent child count $m_c$ with CARC) turns 180° causal extrapolation into **360° coarse-to-fine interpolation** for both the 2nd-order osculating paraboloid and local linear MLS attributes, eliminating the progressive penalty (`node thread/progressive_compress.mjs`, 100% lossless bit-exact verified):

| Dataset | Prog Levels+Walk+Def (old `.rss`) | Whole-File Parabolic+CARC (non-prog) | Prog Walk + 360° MLS + CARC | **Hier Parent-Subdiv + 360° + CARC** | Breakdown (`cnt/pos/nor/col`) | Enc / Dec ms |
|---|---:|---:|---:|---:|---|---:|
| `sphere` (12k) | 10.55 | 5.27 | 5.23 | **5.00 (−52.6% vs `.rss`, −0.27 vs whole!)** | `0.24 / 3.11 / 1.06 / 0.59` | 101 / 78 ms |
| `cube` (12k) | 4.35 | 3.15 | 3.60 | **3.56 (−18.3% vs `.rss`, +0.40 vs whole)** | `0.24 / 2.99 / 0.19 / 0.13` | 90 / 63 ms |
| `knot` (12k) | 10.64 | 6.10 | 6.51 | **6.23 (−41.5% vs `.rss`, +0.13 vs whole)** | `0.24 / 3.36 / 2.04 / 0.60` | 98 / 76 ms |
| **Mean (3 shapes)** | **8.51** | **4.84** | **5.11** | **4.93 (−42.1% vs `.rss`, +0.09 vs whole)** | — | — |

- On `sphere`, 360° interpolation cuts normals from `1.61 → 1.06 B/pt` (−34%) so the **progressive** stream (`5.00 B/pt`, streaming `247 pts` in `2.5 KB` → `3,509 pts` in `21.1 KB` → `11,960 pts` in `58.3 KB`) actually **beats non-progressive whole-file coding (`5.27 B/pt`)**.
- Wired as default `RSI4` (`codec = 2`) in `resonant/engine.html`: preserves true Poisson-disc progressive order on disk so **GPU screen-space progressive prefix LoD (`progLod`) works natively after `.rsi` reload** (verified live on reloaded `arch64.rsi`: `activeBudget` drops `90,823 → 49,462` at `dist = 15`, `tileRefs 433k → 325k`, `0` errors). Live `RSI4` sizes (with sparse exact crease clips): `arch64.rsi` **`52.3 KB` (`0.575 B/logical pkt`, `27.8×` vs `.rsp`)**, `show.rsi` **`189.3 KB` (`5.19 B/pkt`, `3.08×` vs `.rsp`)**, `c60.rsi` `185.5 KB` (`6.56 B/pkt`, only `+0.08` over non-progressive `RSI3`), `figure.rsi` `60.2 KB` (`6.92`), `knot.rsi` `127.3 KB` (`8.22`), `cube.rsi` `28.9 KB` (`5.04`).

## Pass 6: `RSI5` Canonical Tangent-Frame Surface Subdivision Codec (`thread/packet_carc.mjs`, `thread/subdiv_compress.mjs`, 2026-12-25)

In `RSI4` (`sphere: 5.00 B/pt`), **`3.11 B/pt` (62% of the entire file)** is irreducible random 2D lateral Poisson-disc jitter (`db`, `dc`), even though Resonant Surfaces only need uniform surface spacing and exact surface positions—not random lateral offsets.

`RSI5` (`encodePacketsSubdivCARC` / `decodePacketsSubdivCARC`) replaces random lateral dart-throwing with **deterministic alternating-45° quincunx tangent-frame subdivision snapped onto the exact curved surface**:
1. Level 0 stores a coarse thread-walked base (`96–160` packets on single shapes; scaled for multi-component scenes).
2. At each progressive level `li`, every parent `c` constructs a deterministic tangent frame `(t1, t2)` from its decoded normal `n` and proposes 4 canonical tangent-plane child slots at radius `step_li = step_0 / √2^li` (alternating 0° / 45°).
3. Fixing the two non-dominant coordinates `(curP[bAx], curP[cAx])` deterministically from the 360° osculating paraboloid prediction eliminates **100% of lateral coordinate bits** (`0` bits for `db, dc`), while snapping along the dominant normal axis `ax` onto the exact analytical or raw triangle-mesh surface preserves exact curved geometry to 16-bit quantization precision (`< 0.001%` RMS).
4. **Zero-bit dead-slot skipping:** slots whose deterministic nearest-neighbor distance `dNear < 0.65 * minSep` are skipped on both encoder and decoder with `0` occupancy bits (`occ` drops to `0.00–0.02 B/pt` on smooth surfaces).
5. **Deferred Tangent-Frame Cubic Hermite height prediction + Parent-Anchored 3D-Cubic MLS + Warm-Started 14-bit CARC:** only on occupied slots (`occ = 1`), a 10-term cubic Hermite patch in the local tangent frame `(t1, t2, r)` uses both neighbor heights and slopes `(-n_u/n_w, -n_v/n_w)` with 3-step Newton ray intersection along axis `ax` (avoiding cardinal $1/\cos\theta$ slope blow-up); attributes are predicted by parent-normal-anchored 11-term 3D-cubic MLS (`[1, u, v, u², uv, v², u³, u²v, uv², v³, h]`, preventing cross-crease contamination across 90° edges and fast-pathing flat faces in $O(1)$); per-level contexts warm-start from the previous level in a 14-bit (`P_MAX = 16384`) adaptive binary range coder (`FastCausalHash` typed-array spatial hash).

Measured via `node thread/subdiv_compress.mjs` on analytic surfaces (`12k` & `48k`) AND **non-analytic triangle meshes** (`organic-mesh`: multi-octave bumpy/ridged sculpted mesh; `arch-tower`: creased multi-part building mesh, snapped via grid ray-triangle intersection with zero analytic formulas) — 100% bit-exact lossless decode verified across BOTH our standalone `#![no_std]` Rust WebAssembly core (`thread/rsi5_wasm.rs` → `thread/rsi5_wasm.wasm`, `169.7 KB` combined encoder+decoder, zero crates, vs Google Draco's `617.9 KB` WASM + `102.6 KB` JS glue) AND the pure-JS implementation (`thread/packet_carc.mjs`) on the exact same bitstreams, compared against **Google Draco Point Cloud (KD-tree)** AND **Google Draco Triangle Mesh (Edgebreaker)** at matched vertex count (same 16-bit XYZ + 16-bit oct normal + 8-bit RGB):

| Dataset | Draco KD (B/pt, dec ms) | Draco Mesh EB (B/v, KB, dec ms) | Thread+Brotli | **`RSI5` Subdiv (B/pt, KB)** | vs Draco KD | vs Draco Mesh | Surf RMS% | `RSI5` WASM Enc / Dec (JS Dec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sphere (12k)` | 9.87 (`9.2 ms`; on RSI5: 9.86) | 4.59 (`45.9 KB`, `22.6 ms`) | 8.50 | **`0.75` (`8.8 KB`)** | **`13.11×`** | **`5.20×`** (`6.10×`/pt) | `0.00097%` | **130 / 91 ms** (`247 ms`) |
| `cube (12k)` | 3.20 (`1.9 ms`; on RSI5: 3.02) | — *(8-vert box)* | 3.22 | **`0.12` (`1.4 KB`)** | **`27.75×`** | — | `0.00000%` | **50 / 29 ms** (`81 ms`) |
| `knot (12k)` | 10.08 (`2.5 ms`; on RSI5: 10.08) | 5.22 (`61.1 KB`, `10.0 ms`) | 8.80 | **`1.69` (`19.8 KB`)** | **`5.95×`** | **`3.08×`** (`3.08×`/pt) | `0.00095%` | **321 / 62 ms** (`200 ms`) |
| `organic-mesh (12k)` | 9.98 (`2.7 ms`; on RSI5: 9.94) | 6.27 (`62.7 KB`, `10.1 ms`) | 8.71 | **`3.45` (`40.5 KB`)** | **`2.89×`** | **`1.55×`** (`1.82×`/pt) | `0.00097%` | **116 / 68 ms** (`160 ms`) |
| `arch-tower (12k)` | 3.80 (`1.7 ms`; on RSI5: 3.67) | — *(176-vert box)* | 4.15 | **`0.72` (`8.4 KB`)** | **`5.28×`** | — | `0.00086%` | **49 / 40 ms** (`105 ms`) |
| `sphere (48k)` | 8.96 (`10.2 ms`; on RSI5: 8.96) | 3.12 (`124.8 KB`, `25.2 ms`) | 7.52 | **`0.63` (`29.5 KB`)** | **`14.22×`** | **`4.23×`** (`4.95×`/pt) | `0.00096%` | **322 / 263 ms** (`647 ms`) |
| `knot (48k)` | 9.16 (`8.8 ms`; on RSI5: 9.14) | 3.69 (`173.0 KB`, `31.5 ms`) | 7.77 | **`0.89` (`41.8 KB`)** | **`10.26×`** | **`4.13×`** (`4.13×`/pt) | `0.00096%` | **1180 / 257 ms** (`663 ms`) |
| `organic-mesh (48k)` | 9.09 (`9.6 ms`; on RSI5: 9.08) | 4.68 (`187.1 KB`, `24.9 ms`) | 7.75 | **`2.56` (`119.9 KB`)** | **`3.56×`** | **`1.56×`** (`1.83×`/pt) | `0.00097%` | **645 / 269 ms** (`715 ms`) |

- **Fair Rate–Distortion comparison against properly-configured Draco Mesh (`node thread/rd_compare.mjs`, 2026-12-24):** In `subdiv_compress.mjs` above, Draco Mesh was fed pre-quantized integers with normals as `GENERIC`, which disabled Draco's built-in normal predictor and inflated Draco Mesh sizes (`45.9 / 61.1 / 62.7 KB`). Running Draco Mesh as intended (float `POSITION` + `NORMAL` attributes with `SetAttributeQuantization`) and adding backward-compatible variable bit depth (`posBits = 10..16`, `norBits = 8..16`) to `RSI5` (both JS and Rust WASM, 100% bit-exact cross-decoded across all 27 settings) gives the full matched-error curve (`12k` pts vs `10.2k–12k` mesh verts):

| Shape (`12k`) | Setting (`pos, nor`) | Surf RMS% | Normal RMS° (`RSI5` / Draco Mesh) | **`RSI5` (KB, B/pt)** | Draco Mesh EB (KB, B/v) | Draco KD (KB) | **`RSI5` vs Draco Mesh (file / pt)** |
|---|---|---:|---|---:|---:|---:|---:|
| `sphere` | `10, 8` | `0.062%` | `0.370°` / `0.383°` | **`8.4`** (`0.72`) | `17.4` (`1.73`) | `76.9` | **`2.07×`** (`2.40×`/pt) |
| `sphere` | `12, 10` | `0.016%` | `0.092°` / `0.109°` | **`8.2`** (`0.70`) | `20.8` (`2.08`) | `95.2` | **`2.54×`** (`2.97×`/pt) |
| `sphere` | `16, 10` / `16, 16` | `0.001%` | `0.093°` / `0.109°` (`0.001°`) | **`9.2` / `8.8`** (`0.79`/`0.75`) | `35.2` (`3.52`) | `115.4` | **`3.83×`–`4.00×`** (`4.46×`/pt) |
| `knot` | `10, 8` | `0.061%` | `0.387°` / `0.428°` | **`10.2`** (`0.87`) | `20.5` (`1.75`) | `79.6` | **`2.01×`** (`2.01×`/pt) |
| `knot` | `12, 10` | `0.015%` | `0.097°` / `0.106°` | **`11.1`** (`0.94`) | `26.0` (`2.22`) | `97.9` | **`2.34×`** (`2.34×`/pt) |
| `knot` | `16, 10` / `16, 14` | `0.001%` | `0.093°` / `0.092°` (`0.006°`/`0.007°`) | **`14.0` / `16.7`** (`1.20`/`1.42`) | `42.4` / `49.8` | `118.7` / `133.1` | **`3.03×` / `2.98×`** |
| `organic-mesh` | `10, 8` | `0.062%` | `0.656°` / `0.668°` | **`12.9`** (`1.10`) | `20.1` (`2.01`) | `79.6` | **`1.56×`** (`1.83×`/pt) |
| `organic-mesh` | `12, 8` / `12, 10` | `0.016%` | `0.649°` / `0.657°` (`0.545°`/`0.555°`) | **`13.9` / `17.9`** (`1.19`/`1.53`) | `25.3` / `26.2` | `91.2` / `98.3` | **`1.82×` / `1.46×`** (`2.13×`/`1.71×`/pt) |
| `organic-mesh` | `14, 10` | `0.004%` | `0.544°` / `0.556°` | **`20.3`** (`1.73`) | `32.9` (`3.29`) | `108.8` | **`1.62×`** (`1.90×`/pt) |
| `organic-mesh` | `16, 10` / `16, 14` | `0.001%` | `0.546°` / `0.556°` (`0.539°`/`0.549°`) | **`23.3` / `34.5`** (`1.99`/`2.95`) | `40.7` / `41.9` | `117.8` / `133.6` | **`1.75×` / `1.21×`** (`2.05×`/`1.42×`/pt) |

  *(Quote these `rd_compare.mjs` ratios, not the handicapped `subdiv_compress.mjs` Draco Mesh column. Still owed: real scanned meshes with real textures/vertex colors.)*
- **Key caveats (honest scope):**
  1. `RSI5` compresses *generated* Resonant surface packet clouds (where the encoder controls packet placement on a mesh or analytic surface, e.g. converting a mesh to `.rsi`). For *arbitrary pre-existing* scattered point clouds (LiDAR, external `.splat` scans) whose exact lateral coordinates must be preserved verbatim, `RSI4`/`Pred+CARC` (`5.00–6.23 B/pt` on surfaces, `2.66 B/pt` on LiDAR) remains the applicable codec.
  2. For flat low-poly meshes (`cube`, `arch-tower`), a raw indexed triangle mesh needs only `8–176` vertices (`< 1 KB`), whereas `RSI5` compresses `12,000` oriented surface packets; the Draco Mesh (Edgebreaker) column compares curved/sculpted meshes at matched vertex density (`10k–48k` vertices). On `organic-mesh`, `nor` stays higher (`1.77–2.27 B/pt`) because piecewise-linear triangle normals have $C^0$ slope kinks across triangle edges and sharp ridges.
  3. **Speed vs size trade-off:** Our Rust WASM core speeds up `RSI5` decode **`2.4×–3.2×`** over V8 JS (`29–91 ms` at `12k`, `257–269 ms` at `48k`), but Draco Mesh Edgebreaker WASM still decodes **`4×–10×` faster** (`10–23 ms` at `12k`, `25–32 ms` at `48k`) because Edgebreaker traverses explicit triangle connectivity in $O(1)$ per vertex without spatial k-NN or `10×10`/`11×11` linear MLS solves.
- **Wired into `resonant/engine.html` as `RSI5` (`codec = 3`, WASM-accelerated via `thread/rsi5_wasm.wasm` with transparent JS fallback):** Pass 9 adds causal adaptive cross-channel RGB coding (`hdr0` bit 13, cutting real aerial/multi-material RGB color cost by `~24%` with zero regression on uncorrelated colors), SIMD128 Cholesky `solve_spd` + AABB cell-distance pruning (`12k` WASM decode `59–63 → 51.6–52.2 ms`; `48k` `234–269 → 208–227 ms`), compact quantized transposed crease/boundary clip planes (`clipFmt = 1`), saved camera pose in header bytes `60..63`, and `posBits = 14, norBits = 10` default `.rsi` precision. Verified across 5 live scenes at exact matched camera (`0` JS/WebGPU errors): `arch64.rsi` **`17.5 KB` (`0.197 B/logical pkt`, `81.1×` vs `.rsp`, WASM dec `45 ms`, `1.54%` holes, `0.086%` extra, `0.0592%` surfRms)**, `show.rsi` **`41.7 KB` (`1.171 B/pkt`, `13.7×`, WASM dec `150 ms`, `0%` holes, `0.082%` extra, `0.0889%` surfRms — matching original `0.0889%`)**, `knot.rsi` **`41.5 KB` (`2.742 B/pkt`, `5.8×`, `74 ms`, `0.0456%` surfRms — exact match)**, `figure.rsi` **`22.2 KB` (`2.145 B/pkt`, `7.5×`, `65 ms`, `0.0637%` surfRms)**, `cube.rsi` **`5.1 KB` (`4.7 KB` at `16/16`, `19.1×`, `16–18 ms`, `0%` surfRms at `16/16`)**. Real-scan RD results (`node thread/rd_compare.mjs` with `thread/external/autzen_trim.laz`, 54/54 settings bit-exact JS↔WASM): `organic-mesh + real aerial RGB` (`10.2k`) **`1.42×–1.62×`** smaller than Draco Mesh across `10/8–16/10` (`31.2 vs 50.6 KB` at `16/10`); `autzen-lidar` irregular scan vertices + real RGB (`11.9k`) **`1.37×–1.50×`** smaller (`43.4 vs 65.1 KB` at `16/10`, `32.4 vs 47.6 KB` at `12/8`); `autzen-lidar` regular `(x,y)` grid + real RGB (`11.9k`) **`1.06×–1.15×`** smaller at `10/8–12/8` and `5–6%` larger than Draco Mesh at `14/10–16/10` (`42.5 vs 40.2 KB`), where Draco's parallelogram predictor gets `(x, z)` for free and face-averaged normals match its geometric normal predictor.
- **Pass 10 `RSI5-Fast` fast-decode mode (`hdr0` bit 14 = `0x4000`, `thread/rsi5_wasm.wasm` = `189,798 B` / `185.3 KB`, 100% bit-exact JS↔WASM verified across all 72 `rd_compare.mjs` rows):** Setting `fast: true` uses tighter causal hash cells (`1.55× step`), skips curvature refits on fine levels (`li >= 3`), shrinks k-NN from `18 → 10`, and uses 6-term quadratic Hermite height patches + 6-term quadratic MLS (`solve_spd::<6, ...>`). At `16/10` (`0.001%` RMS): `sphere (12k)` **`10.1 KB` (`25.9 ms` vs `65.0 ms` full, `2.51×` faster, `+9.8%` size, still `3.49×` smaller than Draco Mesh `35.2 KB`)**, `knot (12k)` **`15.2 KB` (`27.4 vs 50.8 ms`, `1.85×`, `+8.6%`, `2.79×` smaller than Draco Mesh `42.4 KB`)**, `organic-mesh (12k)` **`25.0 KB` (`28.3 vs 56.6 ms`, `2.00×`, `+7.3%`, `1.63×` smaller than Draco Mesh `40.7 KB`)**, `organic-mesh + real aerial RGB (10.2k)` **`32.1 KB` (`25.8 vs 46.9 ms`, `1.82×`, `+2.9%` size, `1.58×` smaller than Draco Mesh `50.6 KB`)**, `autzen-lidar` irregular + real RGB (`11.9k`) **`43.5 KB` (`34.0 vs 54.8 ms`, `1.61×`, `+0.2%` size, `1.50×` smaller than Draco Mesh `65.1 KB`)**, `autzen-lidar` regular + real RGB (`11.9k`) **`42.7 KB` (`32.9 vs 54.7 ms`, `1.66×`, `+0.5%`)**. On 48k shapes (`bench_fast_rsi5.mjs`, 5-run median): `sphere` `34.4 KB` (`108.6 vs 213.2 ms`), `knot` `39.5 KB` (`108.5 vs 225.9 ms`), `organic-mesh` `65.9 KB` (`115.5 vs 219.0 ms`). Draco Mesh Edgebreaker WASM remains `3.1×–3.8×` faster (`6.6–9.0 ms` at `10k–12k`).
