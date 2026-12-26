# Perception rendering lab

Three ways to represent and draw 3D shapes without triangles, each a working WebGPU demo with measurements
against a reference. The aim is rendering that borrows from how people and animals perceive the world; the
perception links are analogies, not tested claims.

**[Watch the 13-minute film](https://youtu.be/aAc3wzRM9cA)** · **[Try the live demos](https://pryme8.github.io/perception-rendering-lab/)** (needs WebGPU) · **[Read the technical report](paper/PAPER.md)**

![1,024 colliding, lit bodies drawn without triangles](paper/figures/sm-balls-1k.png)

*The ball scene at 1,024 bodies: collisions, soft shadows, glowing bodies, bounced colour and reflections, no triangles.*

![Six pictures from the three methods](paper/figures/fig-teaser.png)

## Where things stand

- **The strongest demonstration is a scene of colliding, lit bodies with no triangles**
  ([`wild/balls.html`](wild/balls.html)). Every body is one small shape function, and that one function is
  what gets drawn, collided, shadowed and reflected. At 1280 by 800 with 1,024 glowing lights, 16,384 bodies
  take 11.6 ms a frame, 131,072 take 24.4 ms and 262,144 take 35.6 ms, physics included.
  [Figures and limits below](#the-ball-scene).
- **No single technique in it is new.** Support functions, grid broad phases, clustered lights and form-factor
  bounce light are all published. What is unusual is the combination: one shape function and one grid serving
  physics and lighting together, at this scale, in a browser.
- **Compared at equal work, the picture is mixed, not one-sided.** On the one job the ball page also does
  with triangles (direct light and a sun shadow), triangles are 2.7 times faster at 16,384 bodies, the two
  cross near 100,000 bodies, and support maps are 1.7 times faster at 262,144. For the rest of the lighting
  (shadowed light from a thousand glowing bodies, bounced colour, reflections) no triangle version exists yet,
  so the totals cannot be compared; one is being built.
- **On Sponza with the same lighting on both sides, packets cost 0.9 to 1.8 times a triangle renderer, not
  12 times.** Both sides do a sun shadow, three moving shadowed lanterns and bounced light redone every frame.
  The triangle side traces its bounce rays through a software BVH (browsers have no hardware ray tracing).
  Triangles for visibility with packet-carried bounced light are the fastest of the stacks measured. The
  lighting pictures of the stacks do not match each other and there is no ground truth yet.
  [Details below](#packets-on-a-real-building).
- **Packets now draw a real building with clean outlines** ([`resonant/sponza.html`](resonant/sponza.html)).
  On Sponza, packet that covers pixels it should not fell from 25% to 41% of the frame to 4% to 7%, and 88% to
  95% of pixels now agree in depth with the triangle view on four camera positions of five. It costs 2.1 ms at
  1280 by 800 against 0.13 ms for the triangles with direct light. [Details below](#packets-on-a-real-building).
- **Packets that store how the surface bends need 4 to 8 times fewer packets** for the same accuracy on smooth
  test shapes with exact answers, and about half the GPU time. On scenes built from coarse meshes they give no
  accuracy gain. Storing curvature per point is a published idea; this is a measurement of it in this renderer.
- **With direct light only, these methods are slower than triangles.** On Sponza, packets are about 12
  times slower with direct light on both sides (the 2.1 ms figure above includes bounced light that the 0.13 ms
  triangle figure does not). On a real town (Hill Valley), support maps with shadows are about 3 to 12 times slower than the
  triangles with a shadow map (11 to 56 times before the shadow tiles were rebuilt on 2026-12-26), and packets
  with textures about 30 to 50 times.
- **The file format `RSI5` is a real mesh compressor, of a known family.** With no normals stored, its second
  version is 1.5 to 3 times smaller than Draco mesh without normals at coarse to medium accuracy on two
  standard scans, level or larger at fine accuracy, and cannot reach a mesh's finest accuracy.
  [Details below](#rsi5-what-was-measured).
- **Two perception experiments are done and neither is a result to claim.** Both match published work and were
  scored by vision models, not by viewers or an eye tracker. [Details below](#perception-experiments).
- Everything here is early: weeks of work, one machine, demos rather than engines, nothing peer reviewed.
  The film, forum posts and parts of the report predate these measurements.

## The three methods

| Method | Folder | Idea | What it gives | Cost today |
|---|---|---|---|---|
| Resonant surfaces | `resonant/` | A shape is a list of small oriented wave packets; the surface is where their phases agree. | Depth, normals, shadows, gathered light, glass, mist, a distance query and level of detail from one sum. | Moving showcase scene: 1.0 ms static, 1.7 ms dynamic at 1080p. Hill Valley with textures: 1.4 to 2.8 ms, or 0.5 to 2.1 ms with gaze-dependent detail, against 0.07 ms for triangles. Sponza: 2.1 ms at 1280 by 800 against 0.13 ms. |
| Support maps | `wild/` | A convex part is stored as an image of its farthest point in every direction. | The same image is drawn, casts soft shadows and is the collider. | 16,384 bodies with collisions, soft shadows, 1,024 glowing lights, bounced colour and reflections in 13.6 ms at 1280 by 800. Hill Valley as sealed solids with shadows: 0.33 to 0.56 ms against 0.1 ms for triangles. |
| One thread | `thread/` | One curve wound over the surface so any prefix is the whole shape at lower detail. | Not a renderer. A storage order and a family of packet codecs, ending in `RSI5`. | See below. |

Demos: `wild/balls.html` (the ball scene), `resonant/matter.html` (packets moved by a fluid simulation),
`resonant/index.html` (Babylon.js), `resonant/engine.html` (pure WebGPU tile engine), `wild/index.html`,
`wild/collide.html`, `wild/scene.html`, `wild/sdf-baseline.html` (sphere-tracing baseline), `thread/`.
Each method folder has a `CONCEPT.md` with the maths, the closest prior work, results and limits.

## The ball scene

[`wild/balls.html`](wild/balls.html): bodies stirred in an arena, mostly balls with boxes, pills, cylinders,
gems and cones, about 15% of them morphing between two shapes, about 16% mirror-like. Collisions, soft lamp
shadows, light from the glowing bodies, one bounce of colour and one to two bounces of reflection are all
redone every frame from the physics grid. URL options: `?n=` bodies, `?lights=` glowing bodies, `?grid=`.

GPU time for everything, median of 40 frames, one run on one machine (2026-12-25):

| Bodies | Glowing lights | 1280 by 800 | 1080p |
|---:|---:|---:|---:|
| 1,024 | 48 | 5.0 ms | 7.4 ms |
| 16,384 | 1,024 | 13.6 ms | 20.1 ms |
| 16,384 | 16,384 | 15.7 ms | 23.1 ms |
| 65,536 | 1,024 | 20.8 ms | 29.0 ms |
| 131,072 | 1,024 | 31.5 ms | 44.1 ms |
| 262,144 | 1,024 | 48.4 ms | 66.1 ms |

After the second agent's grid changes of 2026-12-26 (one run, 1,024 glowing lights, 1280 by 800; accuracy
0.0237, 600 frames stable at 16,384 bodies; 16,384 bodies at 1080p: 17.0 ms). The last two columns do the same
job two ways, direct light with a sun shadow and nothing else:

| Bodies | Everything, physics included | Physics alone | Support maps: direct light, soft sun shadow | Triangles: direct light, shadow map |
|---:|---:|---:|---:|---:|
| 4,096 | 10.2 ms | 1.3 ms | 0.72 ms | 0.20 ms |
| 16,384 | 11.6 ms | 1.9 ms | 1.25 ms | 0.46 ms |
| 65,536 | 19.5 ms | 5.0 ms | 2.29 ms | 1.84 ms |
| 131,072 | 24.4 ms | 11.5 ms | 3.21 ms | 3.67 ms |
| 262,144 | 35.6 ms | 18.0 ms | 4.39 ms | 7.41 ms |

The triangle column draws each body as a 320-triangle sphere, instanced, blended per vertex where a body
morphs, with one 1,024 by 1,024 shadow map filtered over 9 taps. It has no level of detail and no culling, so
at 262,144 bodies it submits 84 million triangles; a production engine would not. The support-map shadow is
soft; the triangle one is not. Read the crossover near 100,000 bodies with both of those in mind. Nothing on
the triangle side does the other jobs (light and shadows from the glowing bodies, bounced colour,
reflections), so "everything" has no triangle figure beside it yet.

- **Morphing costs physics nothing.** A morphing body is a weighted blend of two shape functions; no mesh is
  rebuilt. It does cost lighting time, because a morphing body cannot take the fast exact-sphere path.
- **Accuracy** against a slow 64-ray reference at 16,384 bodies: RGB RMS error 0.023 overall (matte 0.033,
  mirror 0.029), the same on two runs here and on the second agent's. The reference's own noise is about 0.008.
- **Stability:** 600 frames at 16,384 bodies with no invalid values and nothing leaving the arena.
- **What limits it:** reflections are the largest cost from 16,384 bodies up. Past 65,536 the grid is capped
  at 64 cells a side, so cells fill and physics slows faster than the count grows. At 262,144 the buffers
  reach 504 MB against a 512 MB cap.
- **What was traded away:** far lights are merged into coarse cells and cast no sharp shadows; in dense
  all-glowing piles only the nearest 8 to 12 lights are traced for shadow.
- **Not measured:** a triangle scene with the same lighting (being built); stability beyond 16,384 bodies on a second run;
  whether the drawn shape and the collider agree exactly on morphing bodies.

[`resonant/matter.html`](resonant/matter.html) is a second new page: 4,096 to 32,768 wave packets moved by a
particle fluid simulation on the GPU, so blobs fall, merge and split with no mesh built. 1.3 ms a frame at
16,384 packets at 1280 by 800 and 2.0 ms at 32,768 at 1080p. It has been looked at only briefly; disc-shaped
artefacts show where blobs meet, and no meshed-fluid comparison was built.

## Packets on a real building

[`resonant/sponza.html`](resonant/sponza.html) draws the Sponza atrium (262,267 triangles) from wave packets
alone. The first version failed visibly: discs hung over arches and banners. It was then scored pixel by pixel
against the triangle view from five camera positions and repaired. GPU time at 1280 by 800 / 1920 by 1080, one
run; stills in the [gallery](gallery.html).

| | Before | After (the page's default) |
|---|---|---|
| Packets | 210,000 | 347,305 |
| Packet where the triangle view has none (overhang), share of the frame | 25% to 41% | 4% to 7% |
| Holes | 3.8% to 6.3% | 1.4% to 4.6% |
| Pixels agreeing in depth with the triangle view | 53% to 70% | 88% to 95% on four views, 81% on banners seen from behind |
| Time with multi-bounce light | 1.77 / 2.56 ms | 2.10 / 2.69 to 2.75 ms |
| Packets, direct light only | | 1.57 / 2.23 ms |
| Triangles, direct light only | 0.13 / 0.20 ms | same |

**Like for like.** With direct light on both sides, packets cost about 12 times the triangles (1.57 against
0.13 ms). The 2.10 ms figure also carries multi-bounce light, which the triangle figure does not, so dividing
those two overstates the gap.

**The same lighting on both sides** (`resonant/sponza.html?triParity=1`, built by the second agent, re-run by
the orchestrator; three interleaved rounds of 30 frames, medians; the timer steps by 0.066 ms). Every row but
the first does a 2,048 by 2,048 sun shadow, three moving shadowed lanterns and bounced light redone each frame:

| Stack | Courtyard, 1280 by 800 / 1080p | Colonnade |
|---|---:|---:|
| Triangles, direct light only (the earlier comparison) | 0.13 / 0.20 ms | 0.13 / 0.13 ms |
| Triangles, bounce rays through a BVH (235,000 rays a frame), lantern shadow maps | 1.31 / 1.51 ms | 1.18 / 1.31 ms |
| The same with 470,000 rays a frame (the packet ray count) | 1.97 / 2.16 ms | 1.90 / 1.97 ms |
| Triangles, BVH bounce rays, lantern shadows ray traced per pixel | 4.85 / 7.34 ms | 2.95 / 4.13 ms |
| Triangles for visibility, packets for bounce and lantern shadows | 0.79 / 1.18 ms | 0.59 / 0.72 ms |
| Packets alone | 2.10 / 2.69 ms | 1.70 / 2.10 ms |

- Packets alone cost 1.4 to 1.8 times the triangle stack with 235,000 rays and 0.9 to 1.2 times the one with
  470,000. Both triangle rows have the same features; the second spends twice the rays to match our count.
- Triangles with packet-carried light are 1.3 to 2.0 times faster than the first triangle stack and 1.8 to
  3.2 times faster than the second. The bounce step itself is 0.20 ms against 0.79 and 1.44 ms.
- **What the triangle side is:** a binned-SAH BVH over all 262,267 triangles (22 MB, about 0.5 s to build),
  six 512 by 512 dual-paraboloid lantern shadow maps, and a 32 by 16 by 24 probe grid for the bounce lookup.
  Its bounce rays start from the same 7,340 surface points as ours. It is our lighting design with triangle
  rays, not a published engine's method.
- **What favours us:** the triangle bounce rays hit the full-detail mesh, where an engine would trace a
  simplified stand-in; our rays hit 7,340 coarse discs. A native engine with hardware ray tracing would trace
  far faster than any BVH written in a shader. The per-pixel ray-traced shadow row is not something an engine
  would do when shadow maps are available.
- **The pictures differ.** On the same triangle geometry, packet-carried light against BVH-traced light:
  RGB RMS difference 0.095 (courtyard) and 0.066 (colonnade) on a 0 to 1 scale, 15% and 9% of pixels off by
  more than 0.1, mean brightness 8% lower and 14% higher (frame-to-frame noise is 0.004 to 0.008). Packets
  alone against the triangle stack: 0.16 and 0.11, which includes the remaining holes and overhang. Neither
  lighting has been compared with a path-traced reference, so which is closer to correct is not known.

What changed: packet size and density follow the size of the feature; edges get cuts taken from the source
triangles; each screen tile keeps its packets in depth order so a pixel stops at the first surface (the
same picture to every score, with 48 to 118 packets tested per pixel in place of 156 to 220). Start-up fell from about 20 s to 4.4 s.

What is left, and what did not work:

- Of the remaining overhang, 31% to 72% is a disc running past an edge onto a different surface. The rest is a
  small offset on the same surface.
- Cut-out textures (leaves, chains) and glass work behind switches. Glass by peeling layers keeps the order of
  four panes where the usual weighted blend does not, at 30 to 50 times the cost of a triangle glass pass.
- **Wave phase against a plain average.** With the same packets and the same time, the phase rule gives fewer
  holes (1.4% to 4.6% against 2.0% to 5.9%) and lower depth error (9.3 to 10.8 mm against 10.1 to 12.2 mm) on
  all five views; the plain weighted average gives less overhang on all five. Agreement is higher for the
  phase on three views and lower on two. One scene, one run. On smooth test shapes the two rules agree within
  a few percent.
- **Curved packets** ([`resonant/engine.html?curved=1`](resonant/engine.html)). On a sphere, a torus and a
  bumpy sphere with exact answers, curved packets match flat ones with 4 times fewer packets (8 on the sphere)
  once the shape is resolved: for example 3,867 curved packets at 0.39 ms against 15,498 flat ones at 0.66 ms
  for the same error. Below about 1,000 packets on the torus there is no gain. On Sponza curvature raises
  agreement by 0.04 to 1.25 points, adds holes on four views and costs about 0.35 ms.
- **Slice-shaped edge cuts** (the owner's idea, [`?wedge=1`](resonant/engine.html)): built and tested on three
  notched shapes with exact answers. No change, to the pixel. Two straight cuts per packet already bring
  overhang from 5% to 38% of the shape down to 0.03% or less on flat plates.
- Tried and kept only as switches because they cost more than they save: occlusion culling from the previous
  frame, a rasterised occlusion pass, 8 by 8 pixel tiles, a compact seed record, solving and shading in two
  passes. Anisotropic packets cut the count by 32% for 0.7 to 2.1 points less agreement on four views.

Sponza is not in the repository (it sits in the git-ignored `thread/external/sponza/`), so the Sponza pages
run only where the model has been placed there.

## Perception experiments

Both run in the tile engine (`resonant/engine.html`). Both were scored by published models of peripheral
vision, with no viewers and no eye tracker, and both agree with earlier work. They are groundwork.

- **Detail follows the gaze.** Packets are thinned with distance from the gaze point. On the showcase scene at
  1080p, 3.2 times fewer packets gave 1.5 times less GPU time on a still scene (0.98 to 0.66 ms). Nested point
  subsets by eccentricity are prior work (RTGS / MetaSapiens, 2024).
- **Fewer shaded pixels in the periphery.** One pixel per block is shaded away from the gaze (4.6% of pixels at
  1080p) and the gaps are filled by filtering plus noise whose strength comes from each packet's own colour
  contrast. With thinning as well, a still frame of the town drops from 1.39 to 0.62 ms. Against plain
  filtering, the noise fill brings a pooled-statistics difference on the town from 4.9 / 32 / 17.5% to
  3.2 / 19.5 / 11.6% (contrast, fine edges, coarse edges). Consistent with Patney et al. 2016, Walton et al.
  2021 and Tariq et al. 2022.

## RSI5: what was measured

`RSI5` is the file format for resonant-surface packets. It does not store the points it is given. It places
its own points on the surface, at positions the decoder can work out for itself, and sends one predicted
height residual for each, level by level, plus normals and colour.

**Where it ended up (second version, 2026-12-25).** The second version can leave normals out and rebuild them
from the decoded positions. Scored on a two-sided error (reconstruction against the original mesh, both ways),
with no normals stored, against Draco mesh without normals:

| Scan | Coarse accuracy | Medium | Fine | Finest |
|---|---|---|---|---|
| Bunny | Draco about 1.9 times larger | about 1.5 times larger | Draco about 10% smaller | only Draco reaches it |
| Armadillo | Draco 2.5 to 3 times larger | about 2 times larger | about 1.2 times larger | only Draco reaches it |

Rebuilt normals are 2.1 to 2.9 degrees off on the bunny (Draco 1.6 to 2.3) and 3.4 to 4.3 on the Armadillo
(Draco 3.9 to 5.8). One run each; the scoring reconstruction for point files is our own and has not been
compared with a standard tool such as Metro. Tables in [PAPER_NOTES.md](PAPER_NOTES.md). The rest of this
section describes the first version, with normals stored.

**On standard scans** (Stanford bunny, 35,947 vertices; Armadillo, 172,974 vertices; 10-bit normals; no colour;
one run each; `RD_SCANS=bunny,armadillo node thread/rd_compare.mjs`):

| Scan | Position bits | RSI5 | Draco mesh | G-PCC octree, positions only |
|---|---|---:|---:|---:|
| Bunny | 12 | 61.6 KB | 77.1 KB | 70.0 KB |
| Bunny | 14 | 69.3 KB | 91.4 KB | 96.6 KB |
| Bunny | 16 | 78.4 KB | 117.0 KB | not run |
| Armadillo | 12 | 290.7 KB | 425.2 KB | 256.4 KB |
| Armadillo | 14 | 317.0 KB | 448.7 KB | 384.8 KB |
| Armadillo | 16 | 357.2 KB | 500.7 KB | not run |

- At the same bit setting RSI5 is 1.25 to 1.5 times smaller but its surface error is about 1.5 times Draco's.
  Interpolated to equal surface error (0.001% to 0.01% of model radius), Draco mesh is 1.21 to 1.40 times the
  size of RSI5 on the bunny and 1.36 to 1.43 times on the Armadillo. That holds only against Draco with stored
  normals and on a one-sided error; see the top of this page, and `PAPER_NOTES.md` (2026-12-25) for the later
  two-sided tables and the second version of the format, which this section does not cover.
- Decode: 151 ms against 26 ms on the bunny, 1.15 s against 0.16 s on the Armadillo. A fast mode halves
  RSI5's time for up to 10% more bytes.
- G-PCC is the MPEG point-cloud reference software. It codes positions only here, while RSI5 also carries
  normals; the result is mixed.

**What this does not show**

- **It is not the same job as Draco.** Draco returns the vertices and triangles it was given. RSI5 returns a
  different set of points on the same surface. Where the original mesh must be kept, RSI5 is no replacement.
- **The idea is old.** Sending one number per re-sampled point goes back to normal meshes (Guskov et al., 2000)
  and, for points without a mesh, progressive point set surfaces (Fleishman et al., 2003). The search and links
  are in [PAPER_NOTES.md](PAPER_NOTES.md).
- **A simple coder in that older style beat RSI5** on shapes laid out on its grid (`thread/resample_baseline.mjs`):
  13.7 against 23.3 KB on a sculpted mesh, 25.6 against 42.5 KB on a lidar height grid. Those coders need the
  surface to be a radial function or a height field; RSI5 needs no base mesh and no layout, which is what it adds.
- **Synthetic shapes flatter it.** On smooth shapes we generated, RSI5 is 2 to 4 times smaller than Draco mesh.
  Quote the scan figures, not these.
- **Not yet done:** scans with colour, settings coarser than 12 bits, a published re-sampling codec run on the
  same data, more than one run.

The scans and the G-PCC build are not in the repository (`thread/external/` is git-ignored); the header of
`thread/scan_cases.mjs` says where they come from.

## Other measured results

One run each on one machine unless the notes say otherwise; details and settings in [PAPER_NOTES.md](PAPER_NOTES.md).

- **Resonant surfaces, accuracy:** on the moving showcase scene, 0.08% to 0.17% of rays miss the surface and
  surface RMS error is 0.09% of model size, across five animation poses.
- **Resonant surfaces, files:** the showcase scene is 41.7 KB as a compact `.rsi` file (14-bit positions,
  10-bit normals) and decodes in about 135 ms.
- **Support maps, accuracy:** the drawn shape and the collider agree to about 0.0002 units at the median.
- **Support maps, soft shadows:** correlation with a 64-ray reference of 0.9987 on the car scene.
- **Start-up:** `wild/index.html` reaches its first frame in about 3.3 s with a warm shader cache.
- **Support maps, town shadows** (`wild/scene.html`, Hill Valley, 1280 by 800, compared in one session with
  the previous version): light-space tiles with oriented boxes make hard and soft shadows 3 to 6 times cheaper
  with an identical picture. Convex patches 4.73 to 0.84 ms hard and 5.55 to 1.13 ms soft; sealed solids 1.05
  to 0.33 ms and 1.28 to 0.56 ms; triangles with a shadow map about 0.10 ms.
- **RSI5 decoder:** with WebAssembly SIMD, 12,000 points decode in 22 to 49 ms (49 to 70 ms before), file
  sizes unchanged. Draco mesh decodes the same in 7 to 9 ms.
- **Hybrid Sponza** (`resonant/sponza-hybrid.html`): bounced light carried by 6,533 packets costs 0.092 ms a
  frame (32-repeat timing) and agrees with a 512-ray reference computed on the same packets (correlation
  0.995). Not compared with a path-traced picture or with a conventional bounced-light method.

- **Ball scene and perception experiments:** see the sections above.

## Run

```
npm install
npm start
```

Then open http://localhost:8123 in a browser with WebGPU (current Chrome or Edge). The demos must be served
from localhost; opening the files directly disables WebGPU.

Codec scripts (Node): `node thread/rd_compare.mjs` (RSI5 against Draco and the re-sampling baselines on
generated shapes), `node thread/subdiv_compress.mjs`, `node thread/advanced_compress.mjs`.

## Reproduce the numbers

You do not have to take the figures on this page on trust. Start the server as above, open the page in
Chrome or Edge, open the developer console (F12) and paste the call. Keep the tab visible and leave the page
alone while it runs; a hidden tab or a click during a run changes the result. Your GPU will give different
times; the accuracy and stability figures should match.

| Figure on this page | Page | Call |
|---|---|---|
| Ball scene timing, one row | `wild/balls.html` | `await balls.benchOne(16384, 1024, 'auto', [[1280,800],[1920,1080]], 40, null, {mix:'balls', morph:'some'})` (change the first two numbers for other rows) |
| Ball scene timing, whole table | `wild/balls.html?scalebench=1` | runs by itself and prints the table on the page; takes several minutes |
| Ball scene accuracy, 0.023 | `wild/balls.html` | `await balls.accuracy(16384, 1280, 800, 64, null, {mix:'balls', morph:'some', lights:1024})` then read `rms01` |
| Ball scene stability, 600 frames | `wild/balls.html` | `await balls.stability(16384, 600, 640, 400, null, {mix:'balls', morph:'some', lights:1024})` |
| Packet matter timing | `resonant/matter.html` | `await matter.benchSingle(16384, 1280, 800, 0)` |
| Gaze-dependent detail | `resonant/engine.html` | `await eng.fovCompare(1920, 1080)` and `await eng.statCompare(1920, 1080)` |
| Sponza packets, timing | `resonant/sponza.html?bench=1` | runs by itself and prints on the page; needs the Sponza model in `thread/external/sponza/` |
| Sponza packets against the triangle view | `resonant/sponza.html?auditfix=1` | runs by itself: overhang, holes and agreement on five views, depth-ordered and not |
| Sponza: phase, plain average, curvature | `resonant/sponza.html?opt4=1` | runs by itself |
| Curved against flat packets | `resonant/engine.html?scene=ctBumpy&target=4000&curved=1` (and without `&curved=1`, `target=16000`) | `await eng.measureAccuracy()` |
| Edge cuts on a notched plate | `resonant/engine.html?scene=ctCross&target=500` (add `&clips=0` for none, `&wedge=1` for slice cuts) | `await eng.measureAccuracy()` |
| Town shadows | `wild/scene.html` | load Hill Valley, tick Shadows, then `await sm.bench('proxy')` and `await sm.bench('tri')` |
| RSI5 against Draco | Node | `node thread/rd_compare.mjs` (the scan rows need the files named in `thread/scan_cases.mjs`) |

Times are GPU timestamp queries, medians of 40 frames, not frame rate. The 262,144-body row needs about
504 MB of GPU buffers and will fail on a GPU or browser that allows less. If you get a number that disagrees
with this page, please open an issue with your GPU, browser and the output: that is the most useful thing
anyone can send us.

## Repository

`main` holds the merged state of every method; each method also has a branch `method/<name>`. Measurements,
limits and prior work for the eventual article are logged in [PAPER_NOTES.md](PAPER_NOTES.md). Rules for
anyone, human or AI agent, working here are in [AGENTS.md](AGENTS.md).

## Credit and AI disclosure

Directed and architected by the repository owner, who set the aim, asked the questions that started each
method, chose what to keep and judged the results. The concepts, mathematics, code, measurements, literature
searches and text were produced by Claude (Anthropic) under that direction. From 2026-12-24 a second AI agent
built much of the engine, codec and showcase code and a third (Grok) reviewed claims; the Claude session re-ran
their results before recording them, and the notes say what was not re-run. Nothing here has been peer
reviewed; the report's "Threats to validity" section lists what to distrust first.
