# Support maps inside the ray-tracing hardware

Two tests. The second, with physics and a moving camera, is the fairer one and comes first.

    pwsh native/dxr_support/build.ps1                        (PowerShell 7)
    native/dxr_support/dxr_moving.exe                        (about 90 s; writes RESULTS_MOVING.json; --res=1920x1080, --only=text, --shots)

## With physics and a moving camera

Setting: RTX 5080, DirectX 12, 1280 by 800, about 2.4 million rays a frame (camera, sun shadow, one random bounce; a floor found without tracing).
Bodies collide and are stirred by the physics of `wild/unique-morph.html`, ported to `physics.hlsl` (two steps of 1/120 s a frame; pair and
contact counts within 1% of the page at 16,384 bodies). The camera flies from outside the arena down to the pile in 240 frames. Motion is
bit-identical for every row. Far, near: mean over the first and last third of the flight. Update and trace only; physics is separate.

| 1280 by 800 | 4,096: far / near / mean | 16,384: far / near / mean | 65,536: far / near / mean | Worst frame at 65,536 | Depth error at 65,536 | Peak memory at 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Support maps, medium search | 1.04 / 0.91 / 1.01 | 1.09 / 1.02 / 1.08 | 1.32 / 1.29 / 1.35 | 1.7 | 2.6 mm | 21 MB |
| Support maps, fine search | 1.27 / 1.07 / 1.21 | 1.32 / 1.22 / 1.32 | 1.61 / 1.56 / 1.63 | 2.0 | 0.5 mm | 21 MB |
| Triangles, one pixel, coarse off screen, 32 trees | 0.91 / 1.01 / 1.03 | 0.92 / 1.40 / 1.20 | 1.15 / 2.36 / 1.85 | 3.0 | 40.8 mm | 494 MB |
| Triangles, one pixel, coarse off screen, 8 trees | 0.66 / 0.79 / 0.77 | 0.78 / 1.37 / 1.12 | 1.02 / 2.30 / 1.77 | 3.8 | 40.4 mm | 507 MB |
| Triangles, one pixel, coarse off screen, one tree | 0.76 / 0.75 / 0.80 | 0.85 / 1.30 / 1.15 | 1.14 / 2.55 / 1.97 | 11.0 | 40.4 mm | 555 MB |
| Triangles, one pixel, 32 trees | 0.81 / 1.59 / 1.24 | 0.94 / 2.75 / 1.91 | 1.16 / 4.22 / 2.74 | 6.0 | 40.8 mm | 940 MB |
| Triangles, half a pixel, coarse off screen, 32 trees | 1.33 / 1.05 / 1.28 | 1.83 / 2.30 / 2.24 | 2.27 / 4.10 / 3.37 | 6.4 | 20.6 mm | 979 MB |
| Triangles, two pixels, coarse off screen, 32 trees | 0.58 / 0.68 / 0.65 | 0.64 / 0.96 / 0.87 | 0.84 / 1.51 / 1.20 | 1.9 | 62.9 mm | 269 MB |
| Triangles, 80 a body, 32 trees | 0.57 / 0.56 / 0.57 | 0.84 / 0.85 / 0.85 | 2.06 / 1.84 / 1.94 | 2.7 | 32.9 mm | 356 MB |
| Triangles, 320 a body, 32 trees | 0.84 / 0.84 / 0.85 | 1.90 / 1.84 / 1.87 | 5.67 / 5.55 / 5.60 | 6.4 | 13.2 mm | 1403 MB |

"Coarse off screen": bodies outside the view, with a margin, get at most 80 triangles. "32 trees": the bodies are split into 32 groups in space, all
refitted each frame and one rebuilt each frame with fresh detail levels. "One tree": rebuilt every 30 frames.

What it says
- Against the best triangle layout at one pixel of error, support maps cost 1.3 times more on average at 4,096 bodies, are level at 16,384
  (1.08 against 1.12 ms) and cost 1.3 times less at 65,536 (1.35 against 1.77 ms). Near the pile they are 1.3 times ahead at 16,384 and 1.8
  times at 65,536; from far off triangles are ahead at every count.
- At 1920 by 1080 the mean is 1.88 against 1.76 ms at 16,384 bodies and 2.33 against 2.81 ms at 65,536: more pixels favour triangles.
- Coarse detail off screen, which the first test left out, cuts the triangles' time by 17% to 40%. **The 1.8 and 2.5 times leads of the first test were partly
  a weak baseline; quote this test in its place.**
- Physics, the same on both sides, costs 0.9, 2.1 and 6.9 ms. With it the whole frame differs by 5% at 65,536 bodies.
- What stays in support maps' favour at every count: depth error of 2.6 mm against 11 to 41 mm, 1 to 21 MB against 134 to 555 MB, and no
  frame spikes (worst 1.7 ms at 65,536, against 3.0 to 11.0 ms for the triangle layouts).

What it does not say
- Choosing detail levels, sorting body lists and allocating trees for the triangles runs on the processor and is not charged.
- The reference is the support function at a tighter tolerance, so the error lead is by construction.
- The pile is squeezed hard: touching bodies overlap by 20 to 24 mm on average (radius about 400 mm), as on the page, which uses the same four solver passes.
- One flight, one GPU, one kind of shape, one run of the full table; the main rows were run two or three times and agree within 5%.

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
