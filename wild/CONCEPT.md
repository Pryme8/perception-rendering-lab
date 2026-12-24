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

I checked this numerically for an ellipsoid at five ray positions (worst difference 3.6e-6, the grid step of the brute-force search). The demo does not use it to compute whole frames; that is an open direction.

## How the demo finds a hit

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

Triangles are about 14 to 25 times faster on the car, morph and 100 shapes. Values near 0.01 ms are close to the timer's resolution, so ratios involving them are rough. The morph figure for support maps once read 0.046 ms; it was 0.138 in the other rounds and in a separate run (cause not established; the morph blend being applied late is a guess).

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

## Where it breaks

- **Convex parts only.** A dented or hollow object must be split into convex parts or carved with cutters. The splitter above is a first attempt with clear limits; the car was assembled by hand in code. A human figure would need a few dozen parts.
- **No fine surface detail.** A map cannot hold a dent or an engraving. Detail would have to come from more parts or from ordinary texture and normal maps on top.
- **Curved surfaces converge slowly.** Portal refinement is fast on flat-faced shapes and needs about 16 steps on curved ones. Below that, errors grow quickly (ellipsoid at 8 steps: 0.7% depth error, 9° at the 95th percentile).
- **Thin curved features are the weak spot.** The cylinder's worst-case error (3.6%) is along its rim, where a flat cap meets the curved side.
- **Outlines lose a sliver.** Bilinear sampling makes each shape very slightly smaller than the true one. Pixels are only ever missing, never extra.
- **Every pixel tests every part.** There is no spatial index. 100 parts is fine; thousands would need one.
- **Texture coordinates.** The normal cannot be used as a texture coordinate on flat faces, because a whole face shares one normal. Hit position would have to be used.

## Not verified

- Any GPU other than this one. The timings are sub-millisecond on a very fast card and are quantised to 0.1 ms, so ratios are rough.
- The triangle comparison is on one very fast GPU; the gap on integrated or mobile GPUs is unknown. No shadowed or anti-aliased comparison.
- Morph accuracy is checked by eye only; there is no exact reference for blended shapes.
- Shadows ignore the wheel-well cutters.
- The whole-frame Legendre-transform idea is derived and spot-checked, not implemented.

## Is it worth pursuing?

As a general renderer, no: the convex-only limit is fundamental, and triangles beat it by more than ten times on the scenes measured.

As a specialised tool, plausibly yes. It is strongest where other methods are weakest: shapes defined by Minkowski sums and blends, which are awkward for meshes and inexact for distance fields. Candidate uses are stylised worlds built from rounded, morphing solids, tool-path and clearance visualisation (offsets and swept shapes are Minkowski sums), and drawing exactly what a physics engine collides against, since it would share the same support maps.

The most interesting loose end is the Legendre-transform view. If a whole depth image can be produced by a fast transform of the map instead of a per-pixel search, that would be a different rendering algorithm, not just a different shape format.
