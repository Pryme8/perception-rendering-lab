# Support-map rendering

A side experiment, separate from the wave-packet renderer. Demo: `http://localhost:8123/wild/` (needs WebGPU, so it must be opened from localhost, not as a file).

## The idea in plain words

Every renderer I know of stores *where the surface is*: triangles, distance fields, splats, voxels. This one stores **how far the shape reaches in each direction**.

For a convex shape, pick any direction and ask "which point of the shape is farthest that way?" Record the answer for every direction on a sphere, flatten the sphere into a square image, and that image is the whole shape. I call it a support map. There are no triangles, no distance field and no volume.

Two things fall out of storing shapes this way:

- **Shape arithmetic is pixel arithmetic.** Add two maps pixel by pixel and you get the Minkowski sum (a box plus a small ball is a rounded box). Blend two maps and you get a morph in which every in-between shape is a valid solid, with no matching of vertices between the two shapes. Take the per-pixel "farther" of two maps and you get the convex hull of both. Scaling, rotating and moving are equally direct.
- **The outline comes for free.** Looking along a ray, the shape's silhouette is exactly the support points for directions square to the ray. So "does this ray miss?" is answered exactly, before any surface search.

Objects that are not convex are built from convex parts, with parts added and subtracted along each ray. The demo's car is 19 parts: 17 drawn and 2 cylinders that cut the wheel wells.

## Where the idea came from

The brief suggested looking at how I seem to represent shapes myself. Treat this as a source of ideas only; it is not evidence about my internals. When I describe an object I do not produce coordinates. I produce extents and relations: "wider than it is tall", "bulges toward the front", "a box with the corners taken off". That is a description by reach in a direction, and by combining simpler shapes. The support function is the mathematical object that matches that kind of description, which is why I picked it.

Candidates I considered and dropped:

| Candidate | Why it lost |
|---|---|
| Pixels as queries, scene items as keys (attention-style blending) | This is soft rasterisation and transformer renderers; well published. |
| Whole scene superposed in one high-dimensional vector, decoded per ray | Amounts to a random-feature light field; noisy, and close to existing "spatial semantic pointer" work. |
| Scene stored as pairwise relations, laid out per view | No clear benefit and no obvious way to build it. |
| Fourier/Radon-space projection | Fourier volume rendering, 1993. |
| Winding numbers, walk-on-spheres, sphere envelopes | All established. |

## Core maths

A convex body K has a support function `h(n) = max over x in K of n·x`, and a support point `x(n)`, the point that achieves it. For a unit direction `n`, `h(n) = n·x(n)`.

Algebra (all per direction, so per texel):

- Minkowski sum: `x_A⊕B(n) = x_A(n) + x_B(n)`
- Minkowski blend: `x(n) = (1−s)·x_A(n) + s·x_B(n)`, convex for every `s`
- Convex hull of A ∪ B: whichever of `x_A(n)`, `x_B(n)` has the larger `n·x`
- Translation by `v`: `x(n) + v`. Linear map `M`: `M·x(Mᵀn)`

Ray `o + t·d` against K. The plane with normal `n` that just touches K meets the ray at

    F(n) = n·(x(n) − o) / (n·d)        for n·d < 0

and the entry distance is `t_in = max over n of F(n)`. The maximising `n` is the surface normal at the hit. On the slice `n = −d + u·e1 + v·e2` (e1, e2 square to d) `F` is a concave function of `(u, v)`, so it has one peak.

A consequence I had not seen stated: for parallel rays along `d`, **the depth image is the Legendre transform of the support function on that slice**:

    depth(a, b) = max over (u, v) of [ a·u + b·v − h(−d + u·e1 + v·e2) ]

I checked this numerically for an ellipsoid at five ray positions (worst difference 3.6e-6, the grid step of the brute-force search). Built on 2026-12-27: see "The Legendre transform, built" near the end.

## How the demo finds a hit

(As first built. The default now draws proxies and skips step 3: see "Closing the gap to triangles".)

Per pixel, per part, in three steps (`enter` in `index.html`):

1. **Outline test.** Using only support points for directions square to the ray, walk a 2D triangle until it surrounds the ray. If some direction shows the shape does not reach the ray, it is a proven miss.
2. **Portal refinement.** That triangle is a "portal" inside the shape which the ray passes through. Ask for the support point along the portal's normal, swap it in, repeat. The portal moves outward until it lies on the surface.
3. **Normal polish.** Up to three Newton steps on `F`, kept only if they tighten the bound.

The portal gives a distance at or just inside the true surface, and the touching plane gives one at or just outside, so every pixel has a bracket on its own error.

My first version used only the Newton search on `F`. It was accurate on curved shapes and badly wrong on flat ones (box depth error 15%), because a flat face is a kink in `h` and Newton cannot handle kinks. Steps 1 and 2 fixed that.

## What is and is not new

Not new:

- Support functions and their algebra are classical convex geometry (Minkowski).
- Ray casting a convex shape through its support mapping is standard in physics engines: [GJK ray cast, van den Bergen 2004](https://jrouwe.github.io/JoltPhysicsDocs/5.2.0/class_g_j_k_closest_point.html) (Jolt's implementation credits the paper).
- Step 2 is essentially [Minkowski Portal Refinement](https://en.wikipedia.org/wiki/Minkowski_Portal_Refinement) (Snethen, 2006), a collision-detection algorithm.
- Precomputed support lookup tables on the GPU exist for collision: [Genesis "support field"](https://genesis-world.readthedocs.io/en/v1.2.1/_sources/user_guide/advanced_topics/support_field.md.txt).
- Support functions for ray problems in robotics: [Thirugnanam and Sreenath, 2026](https://arxiv.org/abs/2604.10058).
- Rendering Minkowski sums per pixel by other means: [Woerl et al., WSCG 2020](https://dspace.zcu.cz/bitstream/11025/38456/1/G07.pdf); by conversion to CSG: Roerdink and Blaauwgeers, 1994.
- Convex shapes as rendering primitives: [3D Convex Splatting, CVPR 2025](https://arxiv.org/abs/2411.14974), which rasterises smooth convexes from point sets.
- Shapes as functions on the sphere of normals: the [extended Gaussian image](https://people.csail.mit.edu/bkph/papers/EGI.pdf) in computer vision.

Not found in 13 searches:

- A renderer whose stored geometry is a support map, drawn directly from it.
- Using the map's algebra (sum, blend, hull) as the modelling and animation system of a renderer.
- The statement that a depth image is the Legendre transform of a support-function slice.

Verdict on novelty: **a new combination and a new use, built from known parts.** The data structure and the algorithms are borrowed from collision detection; using them as the image-forming primitive appears to be undocumented, but 13 searches of summaries cannot prove absence. I read no full papers.

## Measured results

GPU: NVIDIA ("blackwell" architecture). Canvas 1280×800. Maps 128×128, 24 portal steps maximum, normal polish on.

Accuracy against exact ray intersection, about 100,000 to 140,000 rays per shape from 8 viewpoints. "Surface error" is the distance error measured square to the surface, as a percentage of a shape roughly 1 unit in radius.

| Shape | Surface error (RMS) | Worst | Normal error (median) | 95th percentile | Outline pixels wrong |
|---|---|---|---|---|---|
| Ellipsoid | 0.015% | 0.035% | 0.15° | 0.73° | 0.035% missing, 0 extra |
| Box | 0.002% | 0.21% | 0.02° | 0.02° | 0.023% missing, 0 extra |
| Cylinder | 0.055% | 3.6% | 0.42° | 2.5° | 0.09% missing, 0 extra |

Map size against accuracy (surface RMS):

| Map | Ellipsoid | Box | Cylinder | Memory per shape |
|---|---|---|---|---|
| 32² | 0.23% | 0.014% | 0.27% | 16 KB |
| 64² | 0.057% | 0.004% | 0.11% | 64 KB |
| 128² | 0.015% | 0.002% | 0.055% | 256 KB |
| 256² | 0.005% | 0.002% | 0.027% | 1 MB |

GPU time for the render pass, from GPU timestamp queries (median of 25 frames; the browser rounds these to 0.1 ms):

| Scene | Support maps | Exact ray tracing of the same shapes |
|---|---|---|
| Car, shadows on | 0.79 to 0.85 ms | no exact version exists |
| Car, shadows off | 0.52 ms | |
| Morph (one blended part), shadows on | 0.33 ms | no exact version exists |
| 3 large shapes, shadows off | 0.13 ms | 0.07 ms |
| 100 shapes, shadows off | 1.18 ms | 1.05 ms |
| 100 shapes, shadows on | 1.97 to 2.03 ms | 1.57 ms |

So on shapes that have a closed-form intersection, support maps cost about 1.1 to 2 times as much as the closed form. The point is that the same code and the same cost cover shapes with no closed form: sums, blends and hulls.

The fallback path for GPUs without filterable float textures gave identical accuracy and 0.85 ms on the car.

### Re-measurement, 2026-12-24

The numbers above were run again on the same machine, on the code as first committed, at 1280×800 (device pixel ratio 1) with timestamp queries. All accuracy figures (both tables, and the 8 and 16 step claims) reproduced. All GPU times reproduced: car 0.79 ms with shadows and 0.52 without, morph 0.33, three shapes 0.13 against 0.07, 100 shapes 1.18 to 1.25 against 0.98 to 1.05, with shadows 1.97 against 1.57. The fallback path without filterable float textures gave 0.85 to 0.92 ms (stated 0.85). The Legendre-transform identity was re-checked by brute force on the ellipsoid at five rays (difference about 2e-15 with a finer search than before).

## Against ordinary triangles

"Draw with: Triangle meshes" draws the same parts as instanced, indexed triangle meshes with a depth buffer, with the same ground, sky and lighting code. A mesh is the same support function sampled at the vertices of a subdivided icosahedron; coincident vertices are merged, so flat shapes get few triangles (box: 36).

Settings: 1280×800, no anti-aliasing, no shadows in either path (the triangle path has none), wheel-well cuts removed from both (the triangle path cannot subtract). GPU time per pass from timestamp queries, each sample timing 20 identical passes, median of 5 interleaved rounds of 9 samples. This is throughput per pass, since the GPU may overlap consecutive passes; single-pass samples gave similar figures for the two checked that are above the timer step (car and 100 shapes).

| Scene | Support maps | Triangles, coarse | middle | fine | Triangle count, coarse / middle / fine |
|---|---|---|---|---|---|
| Ground and sky only | 0.013 ms | 0.01 | 0.01 | 0.01 | 0 |
| Car | 0.33 ms | 0.01 | 0.013 | 0.02 | 21,760 / 87,040 / 348,160 |
| Morph (cube to ball, halfway) | 0.14 ms | 0.01 | 0.01 | 0.01 | 1,280 / 5,120 / 20,480 |
| 3 large shapes | 0.095 ms | 0.01 | 0.01 | 0.01 | 2,396 / 9,788 / 39,868 |
| 100 shapes | 1.19 ms | 0.013 | 0.023 | 0.056 | 80,348 / 328,124 / 1,336,124 |
| L-block (2 parts) | 0.062 ms | 0.01 | 0.01 | 0.01 | 24 |
| Torus (16 parts) | 0.31 ms | 0.01 | 0.01 | 0.01 | 3,697 / 5,965 / 6,212 |

Triangles are about 14 to 25 times faster on the car, morph and 100 shapes (corrected above, and much narrowed since). Values near 0.01 ms are close to the timer's resolution, so ratios involving them are rough. The morph figure for support maps once read 0.046 ms; it was 0.138 in the other rounds and in a separate run (cause not established; the morph blend being applied late is a guess).

Geometric accuracy of the meshes, as the shortfall of the mesh's support value against the true shape over 4,000 directions, percent of a unit (RMS / worst). This is not the same estimator as the ray test above, so compare only roughly.

| Shape | Coarse (level 3) | Middle (level 4) | Fine (level 5) | Support map 128² (ray test) |
|---|---|---|---|---|
| Ellipsoid | 0.13 / 0.54 | 0.033 / 0.13 | 0.0084 / 0.033 | 0.015 / 0.035 |
| Box | exact | exact | exact | 0.002 / 0.21 |
| Cylinder | 0.019 / 0.12 | 0.0032 / 0.029 | 0.0006 / 0.0069 | 0.055 / 3.6 |

So at matching accuracy the meshes are still far faster, and they cost less memory for flat shapes. Two claims above need narrowing:

- **Morphs are not unique to this method.** Meshes built by sampling support functions at the same directions can be blended vertex by vertex in the vertex shader, which is the same Minkowski blend. The demo does this. It only works for meshes built this way, and flat faces then need normals from screen derivatives.
- **Sums and hulls** can likewise be baked into a mesh by the same sampling. What the map path keeps is a fixed memory size per shape, no tessellation step when shapes are combined at run time, and smooth outlines at any zoom up to the map's own resolution (not measured here).

## A first convex splitter

`split.js` takes a solid as voxels and cuts it with axis-aligned planes, always cutting the part that has the most empty voxels inside its hull, at the plane that leaves the fewest. Hulls are never constructed: a part is just its support values, so the hull of two groups is a per-direction maximum. Each part's final points are found by bisecting from its voxel centres to the true surface.

Scored against the true solid with 100,000 random points:

| Solid | Parts | Volume added | Volume missed |
|---|---|---|---|
| L-block (voxel grid lined up with its faces) | 2 | 0.0% | 0.0% |
| Torus, 32³ voxels | 1 | 40% | 0.0% |
| Torus, 32³ | 8 | 39% | 0.0% |
| Torus, 32³ | 12 | 11% | 0.0% |
| Torus, 32³ (used in the demo) | 16 | 5.8% | 0.0% |
| Torus, 48³ | 16 | 4.5% | 0.0% |

Splitting took about 0.6 to 1.2 s on the CPU (node or the browser). Where it breaks:

- Cuts are axis-aligned only. A ring comes out as uneven slices, and a rotated L would need many parts.
- The greedy choice plateaus: a torus gains almost nothing until about 9 parts.
- Parts are visibly faceted, with small bumps near some seams (seen by eye, not measured).
- It stops by part count, and asking for 24 on the torus gave 19 because the voxel test sees no concavity left.
- The input must be an inside/outside function. There is no mesh input, and features thinner than a voxel are lost.

This is a basic version of approximate convex decomposition, a well studied problem (for example V-HACD and [CoACD](https://arxiv.org/abs/2205.02961)); no novelty is claimed and no comparison with those was made.

## Closing the gap to triangles (2026-12-24)

Same machine, 1280×800, device pixel ratio 1, map 128², 24 steps maximum, lit view, no shadows, wheel-well cuts removed, GPU timestamp queries, 20 identical passes per sample, median of 5 interleaved rounds of 9 samples. Another agent was using the same browser during some of this work; rounds agreed except for single outliers.

### Where the time went

The original renderer draws one full-screen triangle and, in every pixel, asks every part in turn. Work counted with atomics in a copy of that path:

| Scene | Part tests | Pass the bounding sphere | Hits | Pixels covered | Map reads per hit |
|---|---|---|---|---|---|
| Car | 17.4 million | 724,000 | 255,000 | 124,000 | 27 |
| 100 shapes | 102 million | 686,000 | 369,000 | 308,000 | 26 |

Map reads include those spent on misses; a blended part costs two per step. On the car, 45% of reads were the normal polish (nine finite-difference samples per Newton step), 32% the portal loop, 23% finding the first portal. One read is one bilinear sample of an `rgba32float` texture.

### What changed

1. **Proxies.** Each part is drawn as the solid bounded by the planes `x·n ≤ h(n)` for 42 directions (at most 156 triangles, `polytope` in `mesh.js`), and only the pixels it covers search that one part. A depth-only pass of the meshes inscribed in the shapes runs first, and a fragment farther than it stops at once. The hit depth is written from the shader, so the ordinary depth buffer resolves visibility. WebGPU has no conservative depth here, so the pre-pass is read by hand.
2. **No polish.** The gradient of the support function is the support point, so each portal step already gives a touching plane (a lower bound on distance) as well as a portal (an upper bound). The normal is the best plane's direction, or on curved parts a blend of the portal's three corner directions. Both are free.

| Scene | Before | 1: proxies | 1 + 2: and no polish | 1 + 2 + hidden-part pass | Triangles (5,120) | Ratio before → now |
|---|---|---|---|---|---|---|
| Ground and sky only | 0.013 ms | 0.016 | 0.016 | 0.016 | 0.010 | |
| Car | 0.334 | 0.141 | 0.105 | **0.085** | 0.013 | 26 → 6.5 |
| Morph (halfway) | 0.138 | 0.115 | 0.085 | **0.085** | 0.010 | 14 → 8.5 |
| 3 large shapes | 0.098 | 0.069 | 0.056 | **0.052** | 0.010 | 10 → 5 |
| 100 shapes | 1.321 | 0.220 | 0.170 | **0.161** | 0.023 | 57 → 7 |
| L-block | 0.066 | 0.043 | 0.029 | **0.029** | 0.010 | 6.6 → 3 |
| Torus (16 parts) | 0.324 | 0.134 | 0.098 | **0.088** | 0.010 | 32 → 9 |

Values near 0.01 ms are at the timer's resolution, so ratios against them are rough. The "14 to 25 times" stated below understated the 100-shape gap against the 5,120 mesh, which was about 50 times; 25 roughly matches the fine mesh.

The solver change alone, on the full-screen path, saved less: car 0.334 → 0.295, 100 shapes 1.32 → 1.26, because there the loop over parts dominates.

Map reads per hit on the proxy path fell from 24 to 12 (car), 23 to 12 (100 shapes), 25 to 13 (torus). On the car, 97% of the pixels that search now hit.

With shadows on (full-screen path → new): car with wheel wells 0.82 → 0.45 ms, 100 shapes 2.17 → 1.09 ms. Without shadows, car with wheel wells 0.53 → 0.17 ms. There is no shadowed triangle path to compare with.

While a morph is running, the CPU rebuilds its proxy and inscribed mesh each frame: the whole CPU side of a frame was 0.5 ms (`performance.now`, median of 40).

### Accuracy after the change

Same ray test as above (map 128²), before → after:

| Shape | Surface RMS | Surface worst | Normal median | Normal 95th percentile | Outline missing |
|---|---|---|---|---|---|
| Ellipsoid | 0.015 → 0.015% | 0.035 → **0.053%** | 0.15 → 0.03° | 0.73 → 0.59° | 0.035% → same |
| Box | 0.002 → 0.001% | 0.21 → 0.21% | 0.02 → 0.02° | 0.02 → 0.02° | 0.023% → same |
| Cylinder | 0.055 → **0.062%** | 3.6 → 3.45% | 0.42 → 0.40° | 2.5 → **2.9°** | 0.09% → same |

The cylinder is slightly worse, and so is the ellipsoid's worst distance. Proxy images were compared with full-screen images using the same solver (pixels differing by more than 48 of 255): 0 to 20 in a megapixel in the normal views of six scenes. With the camera low among the 100 shapes and zoomed right in, one of four views differed in 4,086 pixels (0.4%), a thin arc; **the cause was not found**.

### What did not help

- **A first guess from the proxy face.** In an offline model of the solver it saved under 7% of reads. Removed.
- **The Legendre transform as the answer.** A depth image is the transform of the support function, and drawing the proxy computes exactly that transform on 42 samples (the largest of the plane distances). It is a mesh, though: on a ball its corners stick out up to 7.1% of the radius with 42 directions, 1.8% with 162 and 0.45% with 642 (computed). It bounds the search and does not replace it.
- **Asking along blended or quasi-Newton directions** instead of the portal's normal (offline model, exact support functions): quicker on an ellipsoid, but it either used as many reads or failed to converge within 24 steps on parts with flat faces.
- **A looser stopping tolerance** (offline): about 10% fewer reads for about four times the distance error.
- **Smaller maps** do not speed it up: car 0.082 / 0.085 / 0.088 ms and 100 shapes 0.164 / 0.161 / 0.174 ms at 64² / 128² / 256² (one round each for 64² and 256²). Reading the texture is not the limit.

### What remains

About 3 to 9 times triangles on these scenes. The proxy is itself a small triangle mesh, and every hit pixel then takes about 12 map reads in a loop with branches, where a triangle pixel takes none. So this design cannot reach parity. Untried: coarser shading rate for the search, a compute pass that shares a portal between neighbouring pixels, and a hybrid that draws a mesh away from the outline and searches only at the rim.

## Where it breaks

- **Convex parts only.** A dented or hollow object must be split into convex parts or carved with cutters. The splitter above is a first attempt with clear limits; the car was assembled by hand in code. A human figure would need a few dozen parts.
- **No fine surface detail.** A map cannot hold a dent or an engraving. Detail would have to come from more parts or from ordinary texture and normal maps on top.
- **Curved surfaces converge slowly.** Portal refinement is fast on flat-faced shapes and needs about 16 steps on curved ones. Below that, errors grow quickly (ellipsoid at 8 steps: 0.7% depth error, 9° at the 95th percentile).
- **Thin curved features are the weak spot.** The cylinder's worst-case error (3.6%) is along its rim, where a flat cap meets the curved side.
- **Outlines lose a sliver.** Bilinear sampling makes each shape very slightly smaller than the true one. Pixels are only ever missing, never extra.
- **One draw per part.** The proxy path makes a draw call and builds a proxy per part; thousands would need batching and culling. Shadow rays, and the full-screen path, still test every part.
- **The near plane.** Proxies are clipped 0.1 units from the camera, unlike the full-screen path.
- **Texture coordinates.** The normal cannot be used as a texture coordinate on flat faces, because a whole face shares one normal. Hit position would have to be used.

## Not verified

- Any GPU other than this one. The timings are sub-millisecond on a very fast card and are quantised to 0.1 ms, so ratios are rough.
- The triangle comparison is on one very fast GPU; the gap on integrated or mobile GPUs is unknown. No shadowed or anti-aliased comparison.
- Morph accuracy is checked by eye only; there is no exact reference for blended shapes.
- Shadows ignore the wheel-well cutters.
- The proxy path on a GPU without filterable float textures, and with 32², 64² or 256² maps for accuracy.

## Is it worth pursuing?

As a general renderer, no: the convex-only limit is fundamental, and triangles still beat it by 3 to 9 times on the scenes measured.

As a specialised tool, plausibly yes. It is strongest where other methods are weakest: shapes defined by Minkowski sums and blends, which are awkward for meshes and inexact for distance fields. Candidate uses are stylised worlds built from rounded, morphing solids, tool-path and clearance visualisation (offsets and swept shapes are Minkowski sums), and drawing exactly what a physics engine collides against, since it would share the same support maps.

The loose end recorded here earlier, a depth image from a fast transform of the map in place of a per-pixel search, is now closed (next section): it works, and it is a triangle mesh.

## The Legendre transform, built (2026-12-27)

The maximum in the depth formula is reached where the gradient of `h` meets the ray, and the gradient of `h` is the support point, which each texel already stores. So the transform is computed by drawing the map's own texel grid as triangles ("Draw with: Support maps, as a mesh"). Surface error, RMS, percent (in brackets: outline pixels missing, percent):

| Shape, map size | Search (what the pages do) | Texel grid drawn as a mesh | Literal transform over all texels |
|---|---:|---:|---:|
| Ellipsoid, 64 | 0.057 (0.14) | 0.046 (0.09) | 0.028 (0.11 extra) |
| Ellipsoid, 128 | 0.015 (0.035) | 0.011 (0.028) | 0.007 (0.025 extra) |
| Ellipsoid, 256 | 0.005 (0.013) | 0.003 (0.008) | 0.002 (0.008 extra) |
| Box, 128 | 0.001 (0.023) | 0.0005 (0) | 0.35 (0.66 extra) |
| Cylinder, 64 | 0.131 (0.31) | 0.013 (0.012) | 0.57 (0.43 extra) |
| Cylinder, 128 | 0.062 (0.090) | 0.003 (0.005) | 0.28 (0.22 extra) |
| Cylinder, 256 | 0.030 (0.030) | 0.001 (0.001) | 0.14 (0.11 extra) |

GPU ms, 1280×800, no shadows, no cuts, map or triangle count as given:

| Scene (parts) | Search, 128 | Grid, 128 | Grid, 64 | Meshes, 5,120 / 20,480 |
|---|---:|---:|---:|---:|
| Car (17 drawn) | 0.072 | 0.026 | 0.013 | 0.013 / 0.023 |
| Blend of two shapes (1) | 0.072 | 0.010 | 0.010 | 0.010 / 0.010 |
| 3 large shapes | 0.046 | 0.013 | 0.010 | 0.010 / 0.010 |
| Torus (16) | 0.072 | 0.026 | 0.013 | 0.010 / 0.010 |
| 100 shapes | 0.128 | 0.128 | 0.036 | 0.023 / 0.056 |
| 100 shapes, camera twice as near | 0.164 | 0.128 | 0.033 | 0.020 / 0.052 |
| 100 shapes, camera 2.5 times as far | 0.056 | 0.131 | 0.036 | 0.020 / 0.062 |

At equal map size the grid is as accurate as the search or better, and 2.8 to 7 times faster on scenes of up to 17 parts; on 100 shapes at 128² it is level, and slower when they are small on screen. It is a mesh fed by the map, not a new kind of renderer, and ordinary meshes of similar accuracy are level or faster. It still blends shapes with nothing rebuilt. The search remains for soft shadows, reflections, cutters and single rays. Reproduce with `wild.dualAccuracy('tCyl')` and `wild.bench(7, 20)`; settings and limits in PAPER_NOTES.md.

## Soft shadows from the outline (2026-12-24)

In `index.html` and `collide.html` a "Lamp size" slider (0 = hard) gives shadows a soft edge with no extra rays.
Seen along the ray to the lamp, a part's outline is its support map read in directions square to the ray. For a ray
that misses the part, the clearance from that outline is the largest of dot(ray point - farthest point, direction)
over those directions; seven lookups find it (two farthest points are kept and the next direction is square to the
line between them, which settles on flat sides as well as curves). The lamp counts as hidden in proportion to
clearance / (lamp size x distance to the blocker). The ordinary hit test still decides the fully dark middle.

Measured (timestamp queries, 777x949, proxy renderer, lamp size 0.1 against 0): car 0.39 to 0.46 ms hard, 0.46 to
0.52 ms soft; 100 shapes 0.79 ms hard, 1.25 ms soft. Page start-up is unchanged (6.5 s against 6.6 s, one run each).

Limits:
- The soft edge lies wholly outside the hard shadow, so shadows grow with the lamp; a real lamp also eats into the dark middle.
- Parts are combined by taking the darkest, so two overlapping soft edges are too light.
- Judged by eye on the test shapes, the car and the falling pile. No reference (many-ray) picture was compared.
- An earlier version that also ramped inside the outline failed: the inside search climbed to the far side of the
  outline and left rings and arcs. That is why the edge is one-sided.
- `scene.html` has no shadows at all, so no soft ones either.

## Loading real scenes (2026-12-24)

`scene.html` (`http://localhost:8123/wild/scene.html`) loads a .glb, .gltf, .obj or .babylon file with the Babylon.js loaders, or the Hill Valley town from babylonjs.com at run time (nothing is saved), and draws it as support-map parts next to the same source triangles. `support-shaders.js` is a line-range copy of the shader in `index.html`; `scene.html` changes two functions at load: the map lookup reads tiles of one 2D atlas (rgba16float, so the part count is not held to the texture-array layer limit), and lighting is flat with no fog, the same for both renderers.

**Parts.** `split.js` is not used: the town is largely open shells with no inside to voxelise. Instead each surface is cut into patches by growing across shared edges while every patch vertex stays on the inner side of every patch face, and a flat side stays within 1.15 times the area of its triangles. A part is the convex hull of its patch; flat patches get a thickness of 0.004 units (scene scaled to 20 units across). Each part has one flat colour, sampled from its texture.

**Measured** on Chrome, an NVIDIA "blackwell" GPU, 1280×800, 32² maps, 24 portal steps, no shadows. Town cropped to x [-85,60], y [-2,30], z [-45,45]:

| | Town |
|---|---|
| Source triangles (drawn) | 351,341 (351,321) |
| Convex parts (of which flat) | 41,074 (17,549) |
| Map memory | 337 MB |
| Load, including fetch and split (split alone) | 51 s once (5 to 7 s) |
| GPU, support maps (timestamp queries, median) | 1.8 to 1.9 ms in three views; 0.9 ms in an earlier run |
| GPU, source triangles | 0.05 to 0.10 ms |
| CPU per support-map frame | 7 to 12 ms |

The triangle pass is flat-coloured, in one draw call: about the cheapest possible baseline. Support maps are roughly 20 to 40 times slower here (10 to 20 in the earlier run). Timings on this GPU moved by up to 2x between runs.

Error against the source triangles, from the two depth buffers, as a percentage of pixels the triangles cover:

| View (yaw, pitch, zoom) | extra | missing | depth off > 0.05 / 0.2 / 1 units |
|---|---|---|---|
| wide (0.7, 0.5, 1) | 0.47 | 3.40 | 5.7 / 3.6 / 1.6 |
| close (0.7, 0.55, 0.55) | 0.24 | 1.26 | 4.8 / 3.2 / 1.7 |
| low (2.3, 0.15, 0.45) | 0.09 | 5.86 | 13.6 / 8.0 / 1.3 |

One hull per connected piece instead: 11,671 parts, 0.7 to 0.8 ms, but 21 to 40% of pixels off in depth by more than 0.05 units and streets and facades visibly filled in. Patches are the usable choice.

Test models made in the page: an 8-vertex cube became 1 part (missing 0.01%, depth off 0.03%). A 6,144-triangle torus became 138 parts (OBJ) or 160 (GLB); depth off > 0.05 / 0.2 / 1 units was 36 / 4.6 / 0.03% at 32² and 25 / 3.1 / 0% at 64².

**Where it breaks**
- Part count. A part covers only about 9 triangles on average in the town, so one draw, one proxy and one 8 KB map per part is a poor trade against the triangles themselves. Detailed props (the DeLorean, foliage, ornaments) are the likely source of most parts (not counted).
- 3 to 6% of pixels are missing in the wide and low views. Not diagnosed; thin and tiny parts below the map's resolution are the likely cause (inferred).
- Curved parts are only as good as the map: interpolation between texels pulls the surface inwards (the torus numbers).
- Not drawn or not handled: see-through materials (alpha below 0.5, and untextured cut-outs such as the overhead wires; 5 submeshes), leaf cut-outs (drawn opaque), textures, shadows, animation, skinning, morph targets.
- 64² maps were not tried on the town; 41,000 tiles of 64² do not fit one atlas, so some parts would be dropped.
- Only the cube and torus (OBJ, GLB) and the town were tested; no third-party GLB file, no .gltf with external buffers (the picker takes one file), no OBJ materials.
- The town view was checked by eye at one close angle only, against the triangle view.

## Sealed solids (2026-12-25)

A third "Parts" choice in `scene.html` (`seal.js`) that makes fewer, bigger parts out of open shells.

**Method**
1. Objects: connected pieces (shared vertex positions, across meshes); two are merged when their boxes overlap by half of the smaller one and the union is under 2.5 units (of 20); anything longer is cut into 2.5-unit tiles. The town gives 1,008 objects.
2. Voxels: 32 or 64 on the object's long side (16 also selectable; voxel never under 0.006 units). Each voxel keeps the exact pieces of the triangles clipped to it.
3. Fill: flood from outside; whatever is not reached is solid. Option: also fill voxels from which 4 of the 6 axis directions hit surface.
4. Split: greedy axis cuts as in `split.js`, rewritten here because `split.js` wants a cubic inside() test and builds its hulls from voxel stair-steps. A part is cut while the empty voxels in its hull exceed 5% of its voxels, up to 24 parts an object.
5. A part is the hull of the clipped triangle pieces in its voxels, so faces lie on the real walls. One area-weighted colour a part. The same 5 see-through sub-meshes are skipped.

**Flood fill alone seals very little.** At 32 voxels it added 15,967 filled voxels to 484,832 surface voxels: a missing floor or back wall lets the flood straight in. The 4-of-6 rule added 352,598 more, and gave fewer parts but clearly worse depth error (probably by filling under eaves and between walls; not checked).

**Measured** 2026-12-24, Chrome, NVIDIA "blackwell" GPU, Hill Valley with the same crop, 1280×800, 32² maps, 24 portal steps, no shadows. Three views in the order wide / close / low (as above). GPU is the lowest of five timestamp-query medians; single medians rose to 1.8 ms (triangles to 2.5 ms) when the GPU was busy or clocked down. Errors are percentages of triangle-covered pixels, from the "Measure speed and error" code.

| Parts | Count | Maps | Build | GPU ms | CPU ms | extra | missing | depth off > 0.05 | > 0.2 | > 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Surface patches | 41,074 | 337 MB | 18 s | 0.82 / 1.13 / 0.88 | 3.1-3.3 | 0.47 / 0.24 / 0.09 | 3.40 / 1.26 / 5.86 | 5.7 / 4.8 / 13.6 | 3.6 / 3.2 / 8.0 | 1.6 / 1.7 / 1.3 |
| Sealed, 32, flood | 10,096 | 83 MB | 30 s | 0.29 / 0.33 / 0.34 | 1.9-2.1 | 0.13 / 0.08 / 0.17 | 2.03 / 0.88 / 0.87 | 11.4 / 11.6 / 13.2 | 2.3 / 2.7 / 3.9 | 0.7 / 1.0 / 0.9 |
| Sealed, 64, flood | 11,418 | 94 MB | 81 s | 0.28 / 0.41 / 0.38 | 2.2-2.6 | 0.09 / 0.04 / 0.18 | 2.97 / 1.21 / 1.07 | 8.4 / 8.7 / 11.1 | 2.0 / 2.3 / 3.5 | 0.6 / 0.8 / 0.7 |
| Sealed, 32, 4 of 6 | 7,313 | 61 MB | 25 s | 0.20 / 0.28 / 0.28 | 1.6-1.8 | 0.14 / 0.09 / 0.18 | 1.82 / 0.81 / 0.97 | 14.4 / 15.1 / 21.4 | 4.9 / 5.6 / 10.7 | 1.9 / 2.6 / 2.2 |
| Source triangles | 351,321 | | | 0.05-0.10 | | | | | | |

"Build" is rebuild time with the model already loaded (splitting plus baking). A first load with fetch, at 32 voxels with the 4-of-6 rule, took 30 s once. The 64-voxel build took 125 s in one other run.

Other settings tried: splitting threshold 1% instead of 5% (32, flood) gave 10,298 parts and nearly the same errors; 96 parts an object instead of 24 (32, 4 of 6) left the errors within 0.6 points; 16 voxels (4 of 6) used 37 MB but had 27 to 31% of pixels off by more than 0.05.

**Where it breaks**
- Small depth errors are about twice the patches' in the wide and close views (> 0.05 units): hulls bulge over recesses, window reveals and roof shapes up to the splitting tolerance.
- Trees become solid lumps (seen by eye at one close view).
- One colour a part now covers a whole wall or roof section, so window and trim colour is lost. Colour error was not measured.
- The building-sized grouping is a heuristic on boxes and tiles; it was not checked object by object.
- The missing pixels left (about 1 to 3%) were not diagnosed.
- Only the town was tried; the cube and torus test models were not run through this path.

**Verdict.** Better than surface patches on this town for speed and memory: a quarter of the parts and memory, GPU time down about 3 times, fewer missing and extra pixels, and fewer large depth errors; worse for small depth errors and colour detail. It is still 3 to 7 times slower than the triangles on the GPU. The gain comes from bigger hulls fitted to the real triangles more than from sealing, since the flood fill closes almost nothing on open shells.


## Centered two-sided soft shadows, hard-shadow fast path, and GPU scene bake (2026-12-24)

- **Shared WGSL (`wild/support-shaders.js`):** Unified the proxy and ray shaders across `wild/index.html` and `wild/scene.html`, guarded degenerate silhouette portals (`tp >= 1e8`) in `refine()`, and widened `insideProxy()` margin to `0.24 / min(s)` to prevent near-camera clip arcs.
- **Two-sided centered soft shadows + hard-shadow split:** Soft shadows (`amp > 0`) use a Step-1-only 2D outline test (skipping 3D portal refinement whenever `bq < -rb - 2e-3 * len`, and falling back to exact entry `enter(pi, ol, d, false).t > 2e-3 * len` otherwise so points inside CSG cutouts or overlapping sibling parts do not self-shadow — fixing `car` `soft=0.0005` vs `soft=0` from 1,299 false self-shadowed pixels down to 7 silhouette-edge pixels), 16-vertex 2D EPA with an inscribed-triangle umbra early-out inside the silhouette, and 10-step 2D GJK distance outside, with continuous edge-projected blocker distance `mix(t_i, t_j, u)`. Keeping the `amp <= 0` hard-shadow case inside `shadowPart` regressed 100-shape hard shadows from `1.137 ms` to `1.599 ms` at 1280×800 due to EPA array stack/register pressure; branching `if (amp <= 0.)` in `sunlight()` to the direct `partHit` loop eliminated the regression.
- **Measured alone on RTX 5080 (1280×800, 128² maps, proxy renderer, base `24f4c13` → updated):**
  - `car`: no shadow `0.170 → 0.176 ms`, hard `0.465 → 0.378 ms` (−19%), soft (`0.06`) `0.632 → 0.587 ms` (−7%), triangles `0.013 ms`.
  - `bench` (100 shapes): no shadow `0.161 → 0.167 ms`, hard `1.137 → 1.111 ms` (was `1.599 ms` before splitting), soft (`0.06`) `1.881 → 1.480 ms` (−21%), triangles `0.023 ms`.
- **Scene loader (`wild/scene.html`):** Added compute-shader GPU atlas bake (`BAKE_ATLAS`, with 256-byte aligned row stride verified at `S = 32` and non-power-of-two `S = 48`), single-draw batched `hide` and `shade` passes (`partId` per vertex), identity-matrix fast path, and frustum culling. Verified against base `24f4c13` on a local 400-box synthetic city (`1280×800`, `32²` maps): `sealed` (1,691 parts) GPU `0.443 → 0.140 ms` (`3.2×` faster, triangles `0.016 ms`), missing `1.28% → 1.29%`, depth off `0.24% → 0.26%`; `patch` (400 parts) `0.101 → 0.102 ms`. Hill Valley was not re-downloaded in this pass (earlier run: patches 0.48 ms GPU / 0.3 ms CPU; sealed 0.25 ms GPU / 0.2 ms CPU).

## Light-space 2D tile shadow binning, shadowless pipelines, and 64-ray area-light reference (2026-12-24)

- **Light-space `32×32` tile shadow binning (`buildShadowTiles` in `wild/support-shaders.js`):** Projects each occluder into the orthographic light plane with a conservatively inflated radius `rw + amp * maxT * 1.08 + 0.02` so every pixel's `sunlight()` checks only parts whose penumbra cone can reach it. Verified **0 pixel difference** (`maxD = 0`, `diffPx = 0 / 1,024,000`) against the full `O(N)` loop on `car` and `bench` (hard and soft).
- **Specialized shadowless proxy pipelines (`allowShadows = false`):** Strips `sunlight()` and the 16-vertex EPA arrays from the compiled shader when shadows are unchecked.
- **Measured alone on RTX 5080 (1280×800, 128² maps, proxy renderer, untiled → tiled):**
  - `car`: off `0.168 ms`, hard `0.419 → 0.337 ms` (**1.24×**), soft (`0.06`) `0.639 → 0.468 ms` (**1.37×**), triangles `0.013 ms`.
  - `bench` (100 shapes): off `0.160 ms`, hard `1.178 → 0.270 ms` (**4.36×**), soft (`0.06`) `1.581 → 0.394 ms` (**4.01×**), triangles `0.023 ms`.
  - `torus` (16 parts): off `0.089 ms`, hard `0.380 → 0.237 ms` (**1.60×**), soft (`0.06`) `0.592 → 0.376 ms` (**1.57×**).
  - `morph` (1 part): off `0.027 ms`, hard `0.100 → 0.117 ms`, soft `0.168 → 0.167 ms`.
- **64-ray Vogel-disc area-light ground truth (`wild.shadowAccuracy`, 256×256, 64 rays/px):**

| Scene (lamp `amp`) | Surface px / Penumbra px | All-px MAE / RMSE | Correlation $r$ | Penumbra MAE / RMSE | Penumbra Bias / P95 |
|---|---:|---:|---:|---:|---:|
| Car (`0.06`) | 62,754 / 389 | 0.0002 / 0.0029 | 0.9998 | 0.0314 / 0.0374 | +0.0020 / 0.0668 |
| Car (`0.12`) | 62,754 / 759 | 0.0004 / 0.0044 | 0.9995 | 0.0312 / 0.0397 | +0.0029 / 0.0722 |
| Test 3 shapes (`0.06`) | 62,071 / 1,073 | 0.0005 / 0.0047 | 0.9997 | 0.0292 / 0.0359 | −0.0060 / 0.0599 |
| 100 shapes (`0.06`) | 61,941 / 3,082 | 0.0015 / 0.0085 | 0.9995 | 0.0305 / 0.0382 | −0.0092 / 0.0680 |
| Morph (`0.06`) | 62,976 / 471 | 0.0002 / 0.0032 | 0.9997 | 0.0297 / 0.0366 | −0.0023 / 0.0622 |

## Non-triangle baseline: analytic SDF sphere tracing — linear scan & proxy-bounded (`wild/sdf-baseline.html`, 2026-12-24)

Measured alone on RTX 5080 (`Hart 1996` sphere tracing) in two modes on the exact same scenes and resolutions:
1. **Unaccelerated linear scan:** 96 primary steps, 48-step hard / IQ $k=16$ soft shadows over all primitives.
2. **Apples-to-apples proxy-bounded SDF:** single instanced draw of tight OBB proxies per primitive, slab-bounded per-primitive sphere tracing (up to 64 steps), 4-tap single-primitive normals, specialized shadowless pipelines, and the exact same `32×32` light-space shadow tile binner (`buildShadowTiles`).

| Scene (resolution) | Linear SDF (off / hard / soft) | **Proxy-bounded SDF + 32×32 tiles (off / hard / soft)** | **Support Maps (tiled) or Resonant Compute** | vs Proxy SDF |
|---|---:|---:|---:|---|
| `test` 3 shapes (1280×800) | 0.555 / 1.222 / 1.221 ms | **0.038 / 0.151 / 0.168 ms** | Support Maps: **0.053 / 0.109 / 0.147 ms** | Proxy SDF `1.39×` faster off; **SM `1.39×` / `1.14×` faster hard / soft** |
| `car` 19 parts + 4 CSG cuts (1280×800) | 3.742 / 8.423 / 8.435 ms | **0.142 / 0.868 / 1.075 ms** | Support Maps: **0.174 / 0.334 / 0.453 ms** | Proxy SDF `1.23×` faster off; **SM `2.60×` / `2.37×` faster hard / soft** |
| `bench` 100 shapes (1280×800) | 15.728 / 39.515 / 39.458 ms | **0.090 / 0.454 / 0.576 ms** | Support Maps: **0.161 / 0.269 / 0.389 ms** | Proxy SDF `1.79×` faster off; **SM `1.69×` / `1.48×` faster hard / soft** |
| `c60` 60 spheres (1920×1080) | 11.824 / 23.915 / 23.897 ms | **0.305 / 2.266 / 4.058 ms** | Resonant Compute (sh+GI): **0.869–0.879 / 1.752–1.794 ms** | Proxy SDF faster off; **Resonant `2.3–4.7×` faster than proxy SDF soft shadows (with GI)** |

Without shadows, closed-form analytic SDF primitives beat Support Maps by `1.2–1.8×` (though analytic SDFs cannot handle arbitrary convex hulls or exact Minkowski morphs). With shadows enabled, Support Maps beat even proxy-bounded + `32×32`-tiled analytic SDF by **`1.1–2.6×` across every scene** because Support Maps resolve both hard and physically centered two-sided soft shadows directly in 2D without stepping along the shadow ray.

## Negative ablation: WebGPU `subgroups` quad-portal sharing (`wild/support-shaders.js`, 2026-12-24, tested & reverted)

Tested two subgroup-cooperative primary-ray strategies using `quadBroadcast` in `fsProxy` on RTX 5080 (`1280×800`): (1) parallel 4-lane silhouette diamond (1 parallel `sup()` per lane instead of 3–5 serial Phase-1 reads) and (2) leader-quad flat-face zero-lookup broadcast. Both regressed speed across every scene (`car` off `0.174 → 0.188 / 0.222 ms`, `bench` off `0.161 → 0.208 / 0.266 ms`, `torus` `0.090 → 0.102 / 0.139 ms`, `test` `0.053 → 0.059 / 0.080 ms`), and leader-quad broadcast degraded cylinder rim accuracy (`tCyl` `surfRms 0.062% → 7.10%`). Tint's subgroup uniformity rules disallow `quadBroadcast` after per-fragment hidden-depth `discard` (hurting occlusion culling on `bench`), while Blackwell's L1 texture cache already serves coherent 2×2 quad fetches cheaply. Reverted cleanly.
