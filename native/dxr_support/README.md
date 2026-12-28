# Support maps inside the ray-tracing hardware

Two tests. The second, with physics and a moving camera, is the fairer one and comes first.

    pwsh native/dxr_support/build.ps1                        (PowerShell 7)
    native/dxr_support/dxr_moving.exe                        (about 60 s; writes RESULTS_MOVING.json; --res=1920x1080, --only=text, --shots)

## With physics and a moving camera

Setting: RTX 5080, DirectX 12, 1280 by 800, about 2.4 million rays a frame (camera, sun shadow, one random bounce; a floor found without tracing).
Bodies collide and are stirred by the physics of `wild/unique-morph.html`, ported to `physics.hlsl` (two steps of 1/120 s a frame; pair and
contact counts within 1% of the page at 16,384 bodies). The camera flies from outside the arena down to the pile in 240 frames. Motion is
bit-identical for every row. Far, near: mean over the first and last third of the flight. Update and trace only; physics is separate.

| 1280 by 800 | 4,096: far / near / mean | 16,384: far / near / mean | 65,536: far / near / mean | Worst frame at 65,536 | Depth error at 65,536 | Peak memory at 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 0.95 / 0.81 / 0.91 | 1.10 / 1.01 / 1.08 | 1.33 / 1.29 / 1.35 | 1.7 | 2.6 mm | 21 MB |
| Support maps, fine search | 1.15 / 0.97 / 1.10 | 1.32 / 1.22 / 1.32 | 1.61 / 1.59 / 1.65 | 2.1 | 0.5 mm | 21 MB |
| Triangles, one pixel, coarse off screen, 32 trees | 0.79 / 0.89 / 0.89 | 0.93 / 1.38 / 1.21 | 1.17 / 2.39 / 1.87 | 2.9 | 40.9 mm | 494 MB |
| Triangles, one pixel, coarse off screen, 8 trees | 0.66 / 0.76 / 0.76 | 0.77 / 1.29 / 1.09 | 1.03 / 2.34 / 1.79 | 3.8 | 40.5 mm | 507 MB |
| Triangles, one pixel, coarse off screen, one tree | 0.68 / 0.74 / 0.76 | 0.83 / 1.31 / 1.13 | 1.15 / 2.57 / 1.99 | 11.2 | 40.4 mm | 555 MB |
| Triangles, one pixel, 32 trees | 0.81 / 1.52 / 1.21 | 0.94 / 2.75 / 1.91 | 1.16 / 4.29 / 2.78 | 6.0 | 40.9 mm | 938 MB |
| Triangles, half a pixel, coarse off screen, 32 trees | 1.33 / 1.05 / 1.28 | 1.80 / 2.13 / 2.12 | 2.27 / 4.10 / 3.38 | 6.4 | 20.6 mm | 978 MB |
| Triangles, two pixels, coarse off screen, 32 trees | 0.57 / 0.66 / 0.64 | 0.63 / 0.94 / 0.82 | 0.84 / 1.51 / 1.20 | 2.0 | 62.9 mm | 270 MB |
| Triangles, 80 a body, 32 trees | 0.56 / 0.54 / 0.55 | 0.84 / 0.83 / 0.84 | 1.93 / 1.83 / 1.88 | 2.6 | 33.0 mm | 356 MB |
| Triangles, 320 a body, 32 trees | 0.86 / 0.82 / 0.85 | 1.92 / 1.87 / 1.89 | 5.54 / 5.39 / 5.46 | 6.2 | 13.2 mm | 1403 MB |

"Coarse off screen": bodies outside the view, with a margin, get at most 80 triangles. "32 trees": the bodies are split into 32 groups in space, all
refitted each frame and one rebuilt each frame with fresh detail levels. "One tree": rebuilt every 30 frames.

What it says
- Against the best triangle layout at one pixel of error, support maps cost 1.2 times more on average at 4,096 bodies, are level at 16,384
  (1.08 against 1.09 ms) and cost 1.3 times less at 65,536 (1.35 against 1.79 ms). Near the pile they are 1.3 times ahead at 16,384 and 1.8
  times at 65,536; from far off triangles are ahead at every count.
- At 1920 by 1080 the mean is 1.87 against 1.76 ms at 16,384 bodies and 2.33 against 2.63 ms at 65,536: more pixels favour triangles.
- Coarse detail off screen, which the first test left out, cuts the triangles' time by 17% to 40%. **The 1.8 and 2.5 times leads of the first test were partly
  a weak baseline; quote this test in its place.**
- Physics, the same on both sides, costs 0.17, 0.34 and 1.03 ms (it was 0.9, 2.1 and 6.9). With it the whole frame takes 1.08 against 0.93,
  1.42 against 1.43 and 2.38 against 2.83 ms, so support maps cost 1.2 times less at 65,536 bodies.
- What stays in support maps' favour at every count: depth error of 2.6 mm against 11 to 41 mm, 1 to 21 MB against 133 to 555 MB, and no
  frame spikes (worst 1.7 ms at 65,536, against 2.9 to 11.2 ms for the triangle layouts).

What it does not say
- Choosing detail levels, sorting body lists and allocating trees for the triangles runs on the processor and is not charged.
- The reference is the support function at a tighter tolerance, so the error lead is by construction.
- The pile is squeezed hard: touching bodies overlap by 20 to 24 mm on average (radius about 400 mm), as on the page, which uses the same four solver passes.
- One flight, one GPU, one kind of shape, one run of the full table; the main rows were run two or three times and agree within 5% (8% at 1080p). One row (65,536,
  medium search) was re-timed alone because another program disturbed it.

## The physics step

    native/dxr_support/dxr_phys.exe                          (time per pass; --old for the first version, --check against the processor, --settle=900)

| Physics, one frame (two steps), ms | 4,096 | 16,384 | 65,536 bodies |
|---|---:|---:|---:|
| First version (GJK, then EPA for overlapping pairs) | 0.85 | 1.93 | 6.28 |
| Now | 0.16 | 0.31 | 0.93 |
| of which pair search / overlap step / contact solve / rest | 0.06 / 0.03 / 0.04 / 0.03 | 0.08 / 0.06 / 0.10 / 0.07 | 0.22 / 0.15 / 0.38 / 0.18 |

The overlap of two convex bodies is the smallest value of the support function of their difference over all directions. The old route built a
polytope to find it, three quarters of the time at 65,536 bodies. The new one starts each pair from its own direction of the step before, kept in a
hash table, and refines it with Newton steps on the sphere; pairs that do not settle in 16 steps fall back to the old route (15 fallbacks in 180 frames at
65,536 bodies). The contact sums are packed two to a 64-bit atomic. This kind of solver is established; no prior-art search was made.

Checks: against an independent double-precision search on the processor (about 6,000 pairs at each count) the new step misses no pair and
reports 1 to 3 extra ones (the old one 180 to 202); its overlap is above the true one by 0.02 to 0.03 mm at the 99th percentile and 0.4 mm at worst (old
0.45 to 0.77 mm, and up to 321 mm at worst). After 920 frames the piles agree with the old solver's: contacts within 0.8%, mean overlap within 4%, no bad values.
Two runs give identical bits. No DirectX debug messages.

## First test: choreographed motion, still camera

Thousands of unique convex bodies that change shape every frame. The support-map side gives the hardware one box a body and answers
each hit with the support-function search of `wild/unique-morph-shaders.js`; the triangle side samples the same function into a mesh,
rewrites every vertex and refits or rebuilds its tree.

    pwsh native/dxr_support/build.ps1
    native/dxr_support/dxr_support.exe                       (about 75 s; writes RESULTS.json)
    native/dxr_support/dxr_support.exe 16384 --only=size     (chosen rows; --debug turns the DirectX checks on)

Setting: RTX 5080, DirectX 12 with inline ray queries, 1280 by 800, three rays a pixel at most (camera, sun shadow, one random
bounce), all from the same ray lists; median of 24 moving frames; the timed frame holds the geometry update, the tree update and the
trace. Every body has its own eight-parameter shape that changes every frame. "Wide" sees the whole crowd, "close" stands in front of it.

| | 4,096 wide / close | 16,384 wide / close | 65,536 wide / close | Depth error at 16,384 | Normal error | Memory at 16,384 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 1.08 / 0.94 | 1.21 / 1.03 | 1.45 / 1.19 | 2.8 / 2.9 mm | 1.6 / 1.6 deg | 5 / 5 MB |
| Support maps, fine search | 1.32 / 1.15 | 1.49 / 1.26 | 1.76 / 1.43 | 0.5 / 0.6 mm | 0.2 / 0.2 deg | 5 / 5 MB |
| Triangles by size, one pixel | 0.70 / 1.07 | 0.87 / 1.89 | 1.48 / 2.91 | 24.1 / 9.0 mm | 4.8 / 1.3 deg | 152 / 437 MB |
| Triangles by size, half a pixel | 1.64 / 1.44 | 1.94 / 3.92 | 2.93 / 7.33 | 12.7 / 6.6 mm | 2.6 / 1.0 deg | 437 / 1015 MB |
| Triangles, 80 a body, refitted | 0.39 / 0.37 | 0.60 / 0.56 | 1.42 / 1.34 | 34.4 / 35.8 mm | 7.8 / 7.5 deg | 104 / 104 MB |
| Triangles, 320 a body, refitted | 0.63 / 0.59 | 1.49 / 1.40 | 4.78 / 4.58 | 13.8 / 14.6 mm | 3.0 / 2.9 deg | 411 / 411 MB |
| Triangles, 1,280 a body, refitted | 1.49 / 1.43 | 4.98 / 4.69 | not run (over 6 GB) | 5.8 / 6.0 mm | 0.9 / 0.9 deg | 1641 / 1641 MB |

Total ms unless stated. "By size" picks 20, 80, 320 or 1,280 triangles a body by the size of its error on screen.

What it says
- Updating is where support maps save: 0.12 to 0.22 ms against 0.39 to 2.56 ms for triangles by size at one pixel. Only a 64-byte
  record a body changes; the triangle side rewrites every vertex and refits its tree.
- Tracing is where they lose: 2.7 to 3.6 times slower for the same rays, since each hit runs a search in a shader.
- Against triangles by size at one pixel the totals are 1.4 to 1.5 times worse than triangles on the wide view at 4,096 and 16,384
  bodies and level at 65,536; on the close view 1.1, 1.8 and 2.5 times better. Doubling the rays removes the lead except on the close
  view at 16,384 bodies (tie at 2.5 times these rays) and 65,536 (3.8 times).
- Depth error is 3 to 15 times lower than one-pixel triangles and memory 30 to 80 times lower at 16,384 bodies (5 against 152 to 437 MB).

What it does not say
- Nothing about shapes that do not change, or that share a mesh: rigid instances of one mesh need no refit and triangles win those.
- The reference is the support function itself at a tighter tolerance, so the error lead is by construction. The triangles' corners lie
  on the surface; meshes pushed outward slightly would roughly halve their depth error.
- Meshes by size were chosen once for a still camera and are not charged for changing level. Refitting starts from a fresh tree and runs
  24 frames; a real scene also has to rebuild now and then (7 to 30 ms at 65,536 bodies). Both favour the triangles.
- The "tree a body" rows are not in the table: 27 to 34 ms at 65,536 bodies, most of it recording and building one tree at a time, and
  the GPU lowers its clocks while it waits, so those rows and the one after them need a second run.
- One GPU, one kind of shape, motion without physics. Newer cluster structures for triangles were not tried. No prior-art search yet:
  custom shapes in boxes are a standard feature of the hardware interface.
