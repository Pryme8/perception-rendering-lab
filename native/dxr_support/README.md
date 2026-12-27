# Support maps inside the ray-tracing hardware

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
