# Cut flat pieces in the light grid

`resonant/plane-cells.html` (button "Run the test", or `?run=1`; about 20 seconds). Files: `plane-cells-build.js`, `plane-cells-shaders.js`, `plane-cells-scene.js`. The Sponza files are git-ignored, so the page does not run on the public site.

**Idea.** The light grid stores small discs in each voxel. Discs overhang edges and stop rays that should pass. Here each voxel stores up to four flat pieces of surface instead. A piece fills its voxel, is cut off where it meets a neighbouring piece, and has a mask of the voxel's eight octants. 64 bits a piece: normal 14, offset 9, two-sided 1, octants 8, colour 24, cuts 6. It comes from the second agent's two-plane collision cells in `explore/`.

**Verdict.** At the same memory and about 1.1 to 1.2 times the tracing time, error falls from 0.044 to 0.025 (floor with exact triangle hits: 0.020). Two pieces a voxel, as in `explore/`, are not enough: floors and roofs with three layers leak. The cuts do the work: without them there is almost no gain.

Method: bounced light at 7,340 fixed points, 32 rays a point a frame, averaged over 96 frames after 24 to settle; reference 2,048 rays with 12 bounces, noise 0.0024. Same rays, light, probe grid and code on every row. Leaf and chain cards count as solid everywhere, because the reference treats them so. "Lit" are the 3,662 points where the reference is above 0.01; the rest are buried in walls and floors. Time is the tracing step alone, two runs.

| | All points | Lit points | Picture error, 4 views | MB | ms |
|---|---:|---:|---|---:|---:|
| Triangles, light worked out at the hit | 0.0199 | 0.0138 | 0.006 / 0.003 / 0.006 / 0.006 | - | 0.74 to 0.77 |
| Triangles, light read from the grid | 0.0216 | 0.0181 | 0.006 / 0.003 / 0.006 / 0.008 | - | - |
| Discs as published | 0.0437 | 0.0551 | 0.015 / 0.011 / 0.015 / 0.020 | 4.18 | 0.176 to 0.184 |
| Discs, best tuning found | 0.0379 | 0.0397 | 0.012 / 0.010 / 0.012 / 0.015 | 4.18 | 0.188 to 0.205 |
| At most 2 pieces, cut | 0.1170 | 0.0397 | 0.009 / 0.004 / 0.012 / 0.010 | 3.40 | 0.180 to 0.184 |
| **At most 4 pieces, cut** | **0.0247** | **0.0242** | 0.008 / 0.004 / 0.009 / 0.010 | 4.13 | 0.205 to 0.213 |
| At most 4 pieces, not cut | 0.0413 | 0.0521 | 0.015 / 0.008 / 0.021 / 0.014 | 4.13 | 0.184 |
| Discs, half resolution | 0.0693 | 0.0932 | 0.026 / 0.016 / 0.032 / 0.025 | 1.19 | 0.152 to 0.156 |
| At most 4 pieces, cut, half resolution | 0.0419 | 0.0494 | 0.015 / 0.007 / 0.018 / 0.013 | 1.02 | 0.160 to 0.168 |
| Discs, double resolution | 0.0265 | 0.0273 | 0.011 / 0.008 / 0.009 / 0.012 | 16.45 | 0.209 |
| At most 4 pieces, cut, double resolution | 0.0209 | 0.0163 | 0.009 / 0.007 / 0.006 / 0.011 | 16.91 | 0.242 to 0.254 |

- Where the disc grid's error comes from: exact hits with stored light give 0.0216, disc hits with light worked out at the hit 0.0430. So about half of it is wrong hits, and storing the light costs little.
- 5.0% of rays stop too early on discs, 1.4% on cut pieces.
- Equal accuracy: cut pieces need about a quarter of the memory (1.02 against 4.18 MB, 4.13 against 16.45 MB).

New points and new light, neither used for any choice (all / lit points):

| | Discs | Discs, tuned | 4 pieces, cut | Triangles |
|---|---:|---:|---:|---:|
| `?seed=4242` | 0.0409 / 0.0521 | 0.0344 / 0.0344 | 0.0255 / 0.0262 | 0.0186 / 0.0124 |
| `?seed=99&elev=38&azim=-70&lamps=6.5` | 0.0394 / 0.0505 | 0.0378 / 0.0411 | 0.0217 / 0.0213 | 0.0157 / 0.0094 |

In one of these eight pictures the tuned discs are better (0.0119 against 0.0137).

**Limits.** One scene, one graphics card. Pieces are fitted once on the CPU (about 3 s, discs 0.24 s); a GPU version that rebuilds all of Sponza in 2.9 ms scores 0.035 in place of 0.025 and is used for moving geometry in [SHARED_CELLS.md](SHARED_CELLS.md); the discs were traced from 32 bytes a piece and the cut pieces from 8. No comparison with ray-tracing hardware or in the kilometre world. Pictures use the coarse probe grid, whose own error blurs small differences.

**Prior work** (from abstracts): planes inside voxels for ray casting, Laine and Karras 2010; two planes a cell in flow simulation, Han, Chiodi and Desjardins 2024. No search was made for cut planes in voxel light transport, so no novelty is claimed.
