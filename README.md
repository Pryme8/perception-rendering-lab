# Perception rendering lab

New ways to draw, light and simulate 3D scenes in real time, built as WebGPU demos you can open in a browser and
measured against references. It began with three ways to draw shapes without triangles and has grown to light,
smoke, water and whole scenes. This is rendering research: the methods start from ideas in perception research and
are judged as renderers, by error, time and memory. It is not a study of perception.

**[Try the live demos](https://pryme8.github.io/perception-rendering-lab/)** (needs WebGPU) · **[Watch the 13-minute film](https://youtu.be/aAc3wzRM9cA)** · **[Read the technical report](paper/PAPER.md)**

[![A jungle river at dusk with waterfalls, glowing mushrooms, fires and a temple in the mist](paper/figures/jungle-river.jpg)](https://pryme8.github.io/perception-rendering-lab/game/)

*[Jungle river at dusk](https://pryme8.github.io/perception-rendering-lab/game/): bounced light, smoke, fire, water and soft foliage from the experiments below in
one finished scene, with sound. Downloads about 37 MB and wants a strong graphics card.*

<table>
<tr>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/resonant/shared-room.html"><img src="paper/figures/res-shared-room.jpg" alt="A dark brick room flooding through a hole in its wall, lit by the sun coming through the same hole"></a><br><b>Break the wall</b><br>Sunlight, fog and water all find the same hole, because all three read one buffer rebuilt from the triangles every frame. 3.5 ms.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/resonant/living-world.html"><img src="paper/figures/res-living-world.png" alt="Jointed figures wading through simulated water under glass shapes"></a><br><b>Everything at once</b><br>Sixteen jointed figures, 32,768 water particles, glass, light patterns under water and bounced light in one frame.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/resonant/sparse-unified-world.html"><img src="paper/figures/res-one-pool.jpg" alt="A pool with glowing wax and jade figures, trees and a fire"></a><br><b>Fire, wax, jade and water</b><br>Simulated fire and fog, translucent solids, leaves and cloudy water share one light solution. 2.2 ms.</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/resonant/clipmap-world.html?preset=valley_overview&amp;fly=1"><img src="paper/figures/res-clipmap-world.png" alt="An aqueduct and towers in a mountain valley"></a><br><b>A kilometre of bounced light</b><br>Four nested grids follow the camera, with cells from 12.5 cm to 8 m. About 2.3 ms.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/resonant/bit-kit/index.html"><img src="paper/figures/res-bit-kit.jpg" alt="A courtyard with a burning brazier, black smoke and coloured crates"></a><br><b>Drop-in light and smoke</b><br>Modules for any WebGPU triangle renderer. Push a shape through the smoke and it parts.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/wild/atrium.html"><img src="paper/figures/gal-atrium-hall.jpg" alt="A mirrored hall filled with hundreds of coloured bodies"></a><br><b>Hall of mirrors, no triangles</b><br>1,024 moving bodies and three-bounce mirrors, drawn from shape functions alone. 5.1 ms.</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/flow/index.html"><img src="paper/figures/flow-tesla-water.jpg" alt="Red and blue dye running through two looped channels in opposite directions"></a><br><b>Tesla valve</b><br>Water or smoke that passes easily one way and is held back the other, with no moving parts.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/wild/soft-tear.html"><img src="paper/figures/sm-soft-tear.png" alt="Coloured banners and soft cubes torn open in a sunlit hall"></a><br><b>Tearing cloth</b><br>Banners and soft blocks that tear where they are cut and still collide.</td>
<td width="33%" valign="top"><a href="https://pryme8.github.io/perception-rendering-lab/wild/megacrowd-vct.html"><img src="paper/figures/gal-megacrowd.jpg" alt="A heap of glossy coloured bodies reflecting each other"></a><br><b>Glossy crowd</b><br>Tens of thousands of colliding bodies with soft reflections and shadows.</td>
</tr>
</table>

*Click a picture to open the demo. Times are GPU time a frame at 1280 by 800 on an RTX 5080. What each one was compared
with, and where it loses, is in [Where things stand](#where-things-stand) and [Other measured results](#other-measured-results).*

## Where things stand

- **The strongest demonstration is a scene of colliding, lit bodies with no triangles**
  ([`wild/balls.html`](wild/balls.html)). Every body is one small shape function, and that one function is
  what gets drawn, collided, shadowed and reflected. At 1280 by 800 with 1,024 glowing lights, 16,384 bodies
  take 11.6 ms a frame, 131,072 take 24.4 ms and 262,144 take 35.6 ms, physics included.
  [Figures and limits below](#the-ball-scene).
- **No single technique in it is new.** Support functions, grid broad phases, clustered lights and form-factor
  bounce light are all published. What is unusual is the combination: one shape function and one grid serving
  physics and lighting together, at this scale, in a browser.
- **Against a fair triangle version of the ball scene, support maps are level on speed and ahead on
  accuracy.** The triangle side has culling, three levels of detail, a two-level BVH rebuilt every frame and
  exact spheres for its rays. With all the lighting, it costs 0.8 to 1.04 times what support maps cost, and
  it wins direct light alone at every count by 2.4 to 3.8 times. Its picture is twice as far from the
  many-ray reference (0.048 against 0.024) and it needs 18 to 136 MB more memory. With no spheres in the mix
  triangles pull further ahead (0.7 to 0.96 times). So the earlier line "support maps win above 100,000
  bodies" held only against triangles with no level of detail. [Details below](#the-ball-scene).
- **On Sponza with the same lighting on both sides, packets cost about the same as a triangle renderer, not
  the 9 to 10.6 times of direct light alone, but their lighting is less accurate.** Both sides do a sun shadow, three moving shadowed lanterns
  and bounced light redone every frame; the triangle side traces bounce rays through a software BVH (browsers
  have no hardware ray tracing). Scored against a path-traced reference, the triangle bounce light is about
  2.7 times closer than packet-carried light. Triangles for visibility with packet-carried light are the
  fastest stack measured, 1.9 to 3.4 times faster than the accurate triangle stack, at that lower accuracy.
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
- **Two experiments with detail that follows the gaze are done and neither is a result to claim.** Both match
  published work and were scored by vision models. [Details below](#detail-that-follows-the-gaze).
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
at 262,144 bodies it submits 84 million triangles; a production engine would not. That is why it loses at the
largest counts in this table, and the next table replaces it.

**Against a triangle version that does everything** (`wild/balls.html?triParity=1`, built by the second
agent, re-run by the orchestrator; 1,024 lights, 1280 by 800, medians of three interleaved rounds of 20
frames). The triangle side culls to the view, draws 320, 80 or 20 triangles a body by size on screen, blends
morphing bodies' vertices each frame, rebuilds a two-level BVH each frame (0.2 to 0.66 ms), traces spheres
exactly, and does the same shadowed emitters, bounce and reflections through that BVH:

| Bodies | Direct light: support maps / triangles | All lighting, no physics: support maps / triangles | With physics |
|---:|---:|---:|---:|
| 4,096 | 0.72 / 0.20 ms | 9.4 / 9.5 ms | 10.4 / 10.2 ms |
| 16,384 | 1.25 / 0.33 ms | 10.6 / 11.0 ms | 12.5 / 12.8 ms |
| 65,536 | 2.29 / 0.72 ms | 13.1 / 11.5 ms | 17.0 / 15.6 ms |
| 131,072 | 3.08 / 1.18 ms | 14.4 / 11.7 ms | 22.0 / 19.1 ms |
| 262,144 | 4.59 / 1.90 ms | 17.7 / 13.9 ms | 32.5 / 28.8 ms |

- Speed is level: triangles cost 1.01 to 1.04 times support maps up to 16,384 bodies and 0.79 to 0.88 times
  from 65,536. For direct light alone triangles are 2.4 to 3.8 times faster at every count.
- Accuracy at 16,384 bodies against the 64-ray reference: support maps 0.024, triangles 0.048 (mirrors 0.029
  against 0.086; 1.1% of pixels show a different body outline). The triangle top level is 320 triangles
  whatever the size on screen; a finer top level would cost more and score better, and was not tried.
- Memory: triangles need 18 MB more at 4,096 bodies and 136 MB more at 262,144.
- With only convex solids and no spheres (orchestrator's variant, two rounds): triangles cost 0.96, 0.76 and
  0.68 times support maps at 16,384, 65,536 and 262,144 bodies; accuracy 0.027 against 0.051.
- What support maps keep: one description for drawing, colliding and ray casting, morphing with no mesh
  rebuilt, the lower error, the lower memory. What they do not have: a speed advantage.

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
- **Not measured:** stability beyond 16,384 bodies on a second run;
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

**Like for like.** With direct light on both sides, packets cost 9 to 10.6 times the triangles in the browser
(1.46 against 0.15 ms) and 5.7 to 6.2 times in native DirectX 12 (0.99 against 0.16 ms). The 2.10 ms figure also carries multi-bounce light, which the triangle figure does not, so dividing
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
- **Accuracy against a path-traced reference** (second agent's reference, re-run by the orchestrator: 512
  rays and 4 bounces from each of the 7,340 surface points, exact shadows, noise 0.005; the reference picture
  is that light pushed through the same probe grid onto the triangles):

| Bounce light | Bounce step | Error at the surface points (correlation) | Mean brightness | Picture error, courtyard / colonnade |
|---|---:|---:|---:|---:|
| Triangle BVH as handed off (lanterns unshadowed at bounce hits) | 0.85 ms | 0.113 (0.945) | 1.37 times | 0.104 / 0.061 |
| Triangle BVH, lanterns shadowed at bounce hits, no brightness boost (orchestrator's variant) | 1.57 to 1.64 ms | 0.051 (0.984) | 1.05 times | 0.030 / 0.015 |
| The same on a 16,174-triangle stand-in mesh | 1.25 ms | 0.057 (0.981) | 1.06 times | 0.032 / 0.016 |
| Packet-carried light on triangles | 0.20 ms | 0.137 (0.886) | 1.18 times | 0.082 / 0.039 |
| Packets alone | 0.52 ms | 0.137 (0.886) | 1.18 times | 0.145 / 0.100 |

- **Read together with the times.** The accurate triangle stack costs 2.10 / 2.29 ms (courtyard) and 2.03 /
  2.16 ms (colonnade); on the stand-in mesh 1.77 / 1.97 and 1.64 / 1.77 ms. Packets alone cost 0.84 to 1.2
  times the first and 1.0 to 1.4 times the second, with 5 to 7 times the picture error. Triangles with
  packet-carried light cost 1.9 to 3.4 times less than the first and 1.7 to 2.8 times less than the second,
  with about 2.6 times the picture error. The times in the table above are for the triangle stack as handed
  off, whose bounce light is cheaper and worse.
- **Limits of the reference.** It uses one colour per triangle and the same surface points and probe grid as
  every stack, so it favours the triangle rows and is not a per-pixel path-traced picture. Removing the
  brightness boost alone changes little on either side (0.113 to 0.103; 0.137 to 0.138).
- **A version with moving parts and holes blown in the walls** ([`resonant/sponza-destruct.html`](resonant/sponza-destruct.html))
  runs at 1.84 / 2.43 ms for packets alone and 1.18 / 1.77 ms for triangles with packet light. Its triangle
  rows (2.75 to 4.19 ms) rebuild a tree over all 262,555 triangles every frame although only 288 triangles
  move and the holes are cut per ray hit, which a fixed tree handles; so those rows overstate the triangle
  cost and are not a comparison to quote. Accuracy was not measured on that page.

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

## Detail that follows the gaze

Both run in the tile engine (`resonant/engine.html`). Both were scored by published models of peripheral
vision, with no viewers and no eye tracker, and both agree with earlier work. This line is not being pursued.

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

- **One set of cells for light, smoke and water** ([`resonant/shared-room.html`](resonant/shared-room.html),
  [write-up](resonant/SHARED_CELLS.md)): each 10 cm voxel holds up to eight flat pieces of surface, cut where they meet and
  rebuilt from the moving triangles on the GPU every frame (0.7 ms of 3.5). Light rays, fog and 166,608 water particles
  read the same buffer. Raced against a software triangle tree in the same room: 1.2 times cheaper at 574 triangles and
  1.6 to 1.8 times at 19,000 to 306,000, with bounced light error level to 3% higher (19% higher in the dark half of the plain
  room). Most of that lead is the fog; for light alone the triangles are cheaper. A 2 cm gap under a gate is seen at its true
  size, where solid voxels of half the size see nothing and have 1.6 times the light error. With the wall wrecked at random
  for 30 s, none of 166,608 drops ended up in a floor or wall, in the plain room or a rough one (three runs of the final code). One small room, our own tree, no
  ray-tracing hardware.

One run each on one machine unless the notes say otherwise; details and settings in [PAPER_NOTES.md](PAPER_NOTES.md).

- **Cones in place of rays, mostly a negative result** ([`wild/cone-gloss.html`](wild/cone-gloss.html), second
  agent, re-run by the orchestrator): one widening cone tested against each body by two support-map queries,
  for rough reflections and soft ambient occlusion, against 1 to 64 rays a pixel and a 256-ray reference. For
  ambient occlusion six short cones match about 13 rays a pixel at a third to a quarter of the cost (3.8 ms
  against 15.6 ms at 4,096 bodies), but one ray a pixel with a spatial denoiser is cheaper still (1.8 ms) at
  similar error. For reflections one cone matches 14 to 16 rays in error and is slower than them (29.6 against
  24.1 ms at 4,096 bodies, 53.2 against 36.3 ms at 16,384), and 12 to 18 times slower than the denoised single ray.
- **Packet matter through four states, a demonstration** ([`resonant/matter-gi.html`](resonant/matter-gi.html),
  second agent, audited): 65,536 simulated particles drawn as packets while they go from a solid to shards, a
  liquid and mist, with bounced light, 0.7 to 2.0 ms a frame. Against a marching-cubes mesh rebuilt every frame
  and given the same bounced light, the mesh costs the same on the solid and is 1.8 to 2.4 times faster and more
  accurate on the liquid. What the page shows is one buffer and one renderer for all four states, mist included.
- **Bounced light on Sponza, second version** ([`resonant/sponza-gi-v2.html`](resonant/sponza-gi-v2.html), second
  agent, audited): the light is traced through a fine grid of 232,945 small oriented surface elements built once
  from the triangle mesh, relit every frame. Lighting error against a path-traced reference falls from 0.137 to
  0.044, level with triangle rays through a 16,000-triangle proxy (0.040) and about twice that of triangle rays
  through the full mesh (0.019 to 0.025). With the same 32 rays a point, the frame costs 0.79 / 0.98 ms against
  1.11 / 1.38 ms and 1.44 / 1.64 ms for those two (1280 by 800 / 1080p, courtyard). The grid is static and is
  not made of packets; all ray tracing is in software.
- **Sub-pixel geometry** ([`resonant/subpixel-wall.html`](resonant/subpixel-wall.html), second agent, audited): a
  four-level tree of pre-filtered packets against 1 to 12 million triangles. At 12 million the packet tree
  costs 0.98 / 1.51 ms, all triangles 1.57 / 1.64 ms, and triangles with four levels of detail and 4x MSAA
  0.26 / 0.33 ms with a slightly lower still-picture error. Under sub-pixel camera motion the packet picture
  changes about 0.8 times as much as a supersampled reference, the triangle rows 1.4 to 3.8 times as much; no
  temporal antialiasing on the triangle side was tested.
- **Translucent and fuzzy matter** ([`resonant/fuzzy-matter.html`](resonant/fuzzy-matter.html), second agent,
  audited): 72,138 packets of stone, moss, spray and mist, up to 113 layers a pixel, resolved in order in one
  pass at 1.1 to 2.3 ms; more accurate than weighted blended transparency and 8-layer depth peeling on the same
  cards. Not a win over triangles: the same cards sorted back to front and blended (the orchestrator's variant,
  sort time not included) are more accurate on every measure and about three times cheaper to draw.
- **Unique morphing bodies** ([`wild/unique-morph.html`](wild/unique-morph.html), second agent, audited): 65,536
  colliding bodies, each with its own convex shape changing every frame, no spheres and no shared mesh. Support
  maps cost 3.6 / 4.2 ms a frame, 0.66 ms of it physics; unique triangle meshes re-made every frame cost 2.1 ms
  at 80 triangles for most bodies, 2.7 ms at 320 each and 9.0 ms at 1,280 each, with depth error 53, 19 and 8
  times higher. Shape memory is 4 MB against an 86 MB vertex arena. Below about 16,000 bodies the triangles are
  faster at every tier. The reference is the shapes' own mathematical definition.
- **Unique morphing bodies in ray-tracing hardware** ([`native/dxr_support/`](native/dxr_support/)): the hardware
  gets one box a body and the support function answers the hits. With colliding bodies that all change shape every
  frame and a camera flying into the pile, update and trace cost 1.35 ms at 65,536 bodies against 1.79 ms for
  triangles with changing detail held to one pixel of error, 1.08 against 1.09 ms at 16,384 and 0.91 against 0.76 ms
  at 4,096 (1280 by 800, about 2.4 million rays). Near the pile the lead at 65,536 is 1.8 times. Physics, the same on
  both sides, takes 1.03 ms there (6.9 ms before a faster overlap solver), so the whole frame is 2.38 against 2.83 ms. Memory is 21 against about 500 MB. Shapes that do
  not change, fewer bodies or more rays favour triangles.
- **A 32-byte wave packet** ([`native/packet_format/`](native/packet_format/)): Sponza's packets shrink from 176
  to 32 bytes each (61.1 to 11.4 MB) with unchanged scores against the triangle picture on five views, and the
  native renderer reads them directly at the same speed. The triangle mesh, quantised the same way, is still
  smaller: 4.65 MB.
- **Curved anisotropic packets** ([`resonant/curved-aniso.html`](resonant/curved-aniso.html), second agent,
  audited): on an exact curved scene, packets that store two curvatures and an elongated footprint match about
  4.5 times as many flat round packets, at more GPU time; triangles at the same memory are better on every
  measure and 12 to 53 times faster.
- **Eight further pages by the second agent, audited 2026-12-27** (tables and corrections in
  [`PAPER_NOTES.md`](PAPER_NOTES.md); one run each at 1280 by 800 and 1080p; every handed-off figure
  reproduces, several headlines do not survive a like-for-like row):
  - [`resonant/bit-radiance.html`](resonant/bit-radiance.html): bounced light on Sponza from a packed grid of
    surface elements, with holes and moving slabs updated each frame. At equal ray counts the frame costs 1.25
    to 1.6 times less than with triangle-tree light (0.79 / 0.98 ms against 0.98 to 1.38 in the courtyard), at an error between
    the proxy tree and the full tree. The static grid is still built once from the mesh. While the slabs move it
    flickers as little as triangle rays at the same ray count (8 a point) and 1.4 times more than 32 triangle
    rays; when a wall opens it takes 13 frames to settle against 5 for triangle rays.
  - [`wild/cone-gloss-v2.html`](wild/cone-gloss-v2.html): cone lighting, second version (support maps near, a
    voxel radiance pyramid far). About 1.9 times cheaper than one ray a pixel with a spatial denoiser at similar
    error on still frames (1.84 against 3.60 ms at 4,096 bodies). While bodies move, cones flicker 1.3 to 1.5
    times less than one ray blended over frames with a history clamp and a denoiser, at half the cost; when
    only the camera turns, the blended ray without a denoiser is more accurate (`?flicker=1`).
  - [`resonant/levelset-fast.html`](resonant/levelset-fast.html): a fluid of 65,536 particles drawn by
    ray-marching a density grid, 1.5 to 2.0 ms, about 1.3 to 1.5 times the cost of marching cubes with far fewer
    holes and lower normal error against the exact field. No packets are involved.
  - [`resonant/levelset-packets.html`](resonant/levelset-packets.html): finding the packets' surface along each
    ray, not blending discs, cuts outline error from 5.7% to 0.12% of pixels in a close-up at 1.6 to 3 times the
    time; 250,000 triangles are level on outline and 40 to 130 times faster.
  - [`resonant/unified-bitfield.html`](resonant/unified-bitfield.html): support maps, translucent packets and a
    voxel light field in one frame (about 5 to 6 ms with physics at 16,384 bodies). A demonstration: the same
    scene with triangles and the same light is faster (1.57 against 2.10 ms without physics).
  - [`wild/megacrowd-vct.html`](wild/megacrowd-vct.html): 65,536 morphing bodies with cone lighting. Triangles
    built in the vertex shader with the same lighting are 5% to 25% faster than support maps, with about ten
    times the depth error against the shapes' definition.
  - [`wild/support-skin-rig.html`](wild/support-skin-rig.html): 2,048 jointed figures of rigid support-map limbs
    that draw and collide from 1.8 MB, at about twice the cost of 1,280-triangle skinned figures. Its volume and
    collider figures are zero by construction and are not a comparison.
  - [`resonant/bit-caustics.html`](resonant/bit-caustics.html): photon caustics through six analytic lenses and
    a water surface at 1.2 to 1.8 ms. A demonstration: the triangle row ray-traces its primary view and the
    path-tracer row is a method known to fail on caustics; no rasterised caustic-map baseline.
- **Native test against hardware ray tracing** ([`native/dxr_bench/`](native/dxr_bench/), second agent, rebuilt
  and re-run by the orchestrator; RTX 5080, DirectX 12, Sponza): on a still scene hardware rays trace bounced
  light 2.4 to 3.8 times faster than our surfel grid at 58,000 to 233,000 rays a frame, and 4.2 to 4.6 times
  faster at 1.9 million, with 3 to 5 times lower error. The grid uses 4.3 MB against 36.5 MB and updates in
  0.0035 ms against 0.12 ms (refit) or 0.52 ms (rebuild), but that rarely makes its whole step cheaper once
  the hardware is used well (see the changing geometry test below). In the same program, packets drawn as nearest hard
  discs (no blending) cost 1.2 to 2.0 times native triangle rasterisation, with 5% of pixels more than 10 cm
  off in depth. The real wave-blended packets, which match the browser's picture to 1 cm on 99.999% of pixels,
  cost 5.7 to 6.2 times native triangles with direct light and a sun shadow on both sides
  ([`native/wave_fast/`](native/wave_fast/), second agent, audited; 7 to 8 times before its depth pass and packet order).
- **Clouds, smoke and fire** ([`resonant/bit-clouds.html`](resonant/bit-clouds.html), second agent, audited):
  cone scattering through a radiance pyramid at 1.7 / 2.6 ms, 4 to 5 times lower error than single scattering
  at 1.25 to 1.45 times its cost, and 2.2 to 2.4 times lower error than the usual octave multi-scatter
  approximation at the one standard setting tried. One procedural plume, scored at 320 by 200.
- **Clouds against game-style methods** ([`resonant/bit-clouds-game.html`](resonant/bit-clouds-game.html),
  second agent, audited): on three scenes the cone method has 1.6 to 2.0 times lower error than a multi-octave
  Beer-powder march and a froxel grid, both our own implementations, at 1.57 to 1.77 ms against 1.18 to 1.57
  and 0.92 to 1.05 ms (1280 by 800). It keeps the lead on six unseen views (1.2 to 2.6 times over the better
  one) and against a Beer-powder march fitted to the very picture it is scored on (1.5 to 1.8 times). Level with the Beer-powder row at 1080p; the froxel grid stays 1.5 to 1.7
  times faster. Scored at 320 by 200 on one volume.
- **Native test, changing geometry** ([`native/dxr_crossover/`](native/dxr_crossover/), second agent, rebuilt
  and re-run by the orchestrator): when geometry changes, ray-tracing hardware is cheaper than our surfel grid or
  level with it in all but one of the cases tried, with 2.5 to 10 times lower error. Holes: testing them per ray
  costs 0.06 to 0.10 ms against 0.14 at 58,000 rays a frame. Bent geometry: 0.16 to 0.30 ms against 0.20 to 0.45.
  Shattered geometry: 0.18 to 0.62 against 0.23 to 0.66. The exception is one dense part of 26,000 triangles
  shattering, where the grid costs 0.28 against 0.39 ms at 6 times the error, and is level by 233,000 rays. What
  the grid keeps is its small memory and that it needs no ray-tracing hardware. Hardware rays for the first bounce with the grid for the rest cost 0.11 to 0.14 ms at
  3.3% to 2.8% error. Hardware rays throughout, with the moving boxes as instances, cost 0.11 to 0.18 ms at 2.7%
  to 1.8%, so the mix has no advantage there; it is about 1.9 times cheaper only when the moving parts cannot be
  instanced. Discs written with an atomic minimum overtake hardware triangles only above 2.2 million primitives at
  1280 by 800 (four to a pixel), not at 1080p: a known effect, and nearest hard discs, not the packet method.
- **Support maps drawn as a mesh** ([`wild/`](wild/), "Draw with: Support maps, as a mesh"): depth is the Legendre transform of a support map, and that transform can be evaluated by drawing the map's own texels as triangles. As accurate as the per-pixel search or more so, 2.8 to 7 times faster on scenes of up to 17 parts at 1280 by 800 without shadows, level on 100 shapes and slower when they are small. It is a triangle mesh fed by the map; ordinary meshes are level or faster.
- **The light grid beside a game engine** (`native/godot_baseline/`, orchestrator): the same Sponza scene in Godot 4.8 on the same GPU. Godot's two real-time bounced-light methods add 0.31 to 0.46 ms a frame (SDFGI) and 0.06 to 0.38 ms (VoxelGI); our grid adds 0.20 ms in the browser and 0.13 ms natively, and whole frames are level (0.79 against 0.61 to 0.92 ms at 1280 by 800). No speed advantage. VoxelGI needs a 1.4 s re-bake when fixed geometry changes; the grid updates in under 0.02 ms. Accuracy is not compared.
- **Light grid over a kilometre** ([`resonant/clipmap-world.html`](resonant/clipmap-world.html), second agent,
  audited): four nested grids around the camera (cells from 12.5 cm to 8 m, 12 MB in all) give bounced light
  over a 1 km world of analytic shapes at 2.3 to 2.4 ms a frame at 1280 by 800 and 4.3 to 4.5 ms at 1080p. Over
  twelve views the error against a path-traced reference is 0.022, where no bounced light scores 0.24 and four
  nested probe grids score 0.030 at 4% to 11% less time a frame (on eight views chosen afterwards 0.026 against 0.043).
  Scores before 2026-12-28 used a faulty reference that was too dark indoors. Light is traced once per 4 by 4 pixels, blended over
  frames and spread along edges. Nested camera-centred grids and reduced-resolution tracing are established ideas.
- **Smoke in grids that follow it** ([`resonant/moving-smoke-grids.html`](resonant/moving-smoke-grids.html), second agent,
  audited): 32,768 smoke particles are lit in three small boxes that move with the plumes (20 cm cells) instead of one grid
  over the whole scene (50 cm cells). Error against a path-traced reference is 24% to 39% lower with 25% less memory, for about
  0.2 ms more a frame (1.70 against 1.51 ms at 1280 by 800). A soft edge that follows the smoke now hides the boxes' jumps.
- **Smoke in one pool of small bricks** ([`resonant/sparse-brick-smoke.html`](resonant/sparse-brick-smoke.html), second agent,
  audited): 16 cm cells exist only where there is smoke, found through a hash table. On three views the error against a
  path-traced reference is 1.5 to 1.7 times lower than our moving boxes at their best size and 1.7 to 2.4 times lower than nested
  grids round the camera, at 2.0 ms a frame against 1.7 to 1.9 and 1.5 (1280 by 800; bricks and boxes drawn at half size and
  sharpened along edges). Sparse brick grids are an established idea.
- **Wax, jade, leaves, cloudy water and mist lit in one volume** ([`resonant/unified-sss-media.html`](resonant/unified-sss-media.html),
  second agent, audited): 26.2 to 27.4 dB against a path-traced reference at 2.8 ms a frame, where our own versions of the usual
  screen-space blur with light through thin parts score 13.7 to 18.8 dB in about 1.0 ms. One scene. The light pattern
  under water is a drawn texture, not simulated.
- **Radiance cascades through the light grid** ([`resonant/rc3d-bitfield.html`](resonant/rc3d-bitfield.html), second agent,
  audited): bounced light settles in 2 to 4 frames after a wall opens or a lamp jumps, where methods that blend over frames
  take 16 or more (4 to 14 with fast, noisier blending). A probe grid with similar rays and time is more accurate once settled on three views
  of four (28.3 to 30.4 against 27.0 to 29.4 dB). The cascade method itself is established.
- **Tesla valve, water and smoke without a grid** ([`flow/index.html`](flow/index.html), [write-up](flow/CONCEPT.md)): the
  same channel shown twice with the same flow in opposite directions, as dyed water or smoke in air. The fluid is
  particles only, with no grid or box around it, and the walls are the shapes' own support functions. With real depth the
  hard way needs 1.10, 1.59, 2.12 and 2.29 times the pressure at Reynolds numbers 50, 150, 300 and 600; a published
  experiment on Tesla's own channel plan finds close to 1 up to 100 and about 2 from 300 to 1,500. The flat version the
  page opens with is finer and faster (4.5 ms a frame for both valves) but overstates the effect about twice. The
  particle method is an established one.
- **Water pouring through an empty Tesla valve** ([`flow/pour.html`](flow/pour.html), [write-up](flow/POUR.md)): two
  upright valves race to drain equal tanks, one the easy way down and one the hard way. Particles with a free surface and
  surface tension, no grid, walls from support functions. Half of the water needs 1.6 to 1.7 times as long the hard way, at
  four resolutions. Checked against still water, standing waves, swinging drops and a slot jet; the race itself has no
  experiment to compare with, and the flow is flat, which overstated the valve in the full pipe.
- **Drop-in light and smoke modules** ([`resonant/bit-kit/`](resonant/bit-kit/), second agent, audited): the
  light grid and the cloud method as JavaScript files for any WebGPU triangle renderer, lighting each other, at about
  1.8 ms together with a torch burning and 30 MB. Against a path-traced reference of the same courtyard (one scene,
  one instant) bounced light on surfaces has 97% of the right brightness and 12% to 14% relative error; clouds 95%.
  Smoke seen from inside the cloister is up to 37% too bright. A ball, cube or changing shape can be steered through
  the smoke and pushes it aside for about 0.1 ms; that part is a look, not a checked simulation.
- **A small game** ([play it](https://pryme8.github.io/perception-rendering-lab/temple/), source in [`game/deep/`](game/deep/)). The deep temple: six puzzles in first person, with moving water, fire, mist, sunbeams off mirrors and bounced light.
  About 88 MB, needs WebGPU, a mouse and a keyboard; tested on one graphics card. [Credits](temple/CREDITS.md).
- **A finished scene** ([open it](https://pryme8.github.io/perception-rendering-lab/game/), [`game/`](game/)). A jungle river at dusk puts the light grid, the smoke and fire, water over support maps and
  soft foliage into one frame, about 11 ms on an RTX 5080, the only card it was tested on. It downloads about 37 MB and needs a browser with
  WebGPU. The shapes were made with Hunyuan3D 2; [sound credits](game/audio/CREDITS.md). [What it uses and what it costs](paper/PAPER.md#311-a-finished-scene-added-2026-12-28).
- **Tearing cloth** ([`wild/soft-tear.html`](wild/soft-tear.html), second agent, audited): a tie on time with
  triangle cloth that splits its vertices (0.82 / 1.44 ms); triangles match the collider far better (0.04
  against 12 mm), the bit-mask version needs no vertex pool.
- **All systems in one scene** ([`resonant/living-world.html`](resonant/living-world.html), second agent,
  audited): jointed figures, fluid, caustics, bounced light, reflections and translucent packets together at
  1.9 / 2.8 ms, picture error 0.101 against a path-traced reference. A triangle renderer doing the same jobs
  (`?triParity=1`: screen-space reflections and refraction, a caustic map, marching cubes, sorted blending, a probe
  grid) takes 0.9 / 1.4 ms at error 0.104. So triangles draw it in about half the time at level error; ours flickers
  about a fifth less. Swapping our parts into the triangle renderer one at a time (`?swapStudy=1`), one clearly pays:
  screen-space reflections backed by our cones, 3% to 7% less error for 0.1 ms. Our bounced light and translucent
  packets do not, and the gains from our water and caustics depend on a reference built from our own formulas. The page now also smooths over time (calmer water, longer light and caustic memory, temporal anti-aliasing): frame-to-frame
  jitter falls 2 to 2.4 times for 0.26 ms more, and it now follows the water and the glass, which
  removes 70% to 80% of the lag it first added; some noise and lag remain. `?smooth=0` shows the page as compared above.
  `?view=15` adds the kit's smoke to the triangle mix (1.9 / 2.5 ms with a fire plume, 3.1 / 4.9 ms with mist): a demonstration,
  because the smoke does not yet shade the room and the fire does not yet light it.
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

- **Ball scene and gaze experiments:** see the sections above.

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
| Shared cells: light, gate, leaks, timing, race against triangles (`&edge=0.1` rough room, `&fine=2` finer voxels) | `resonant/shared-room.html?w=1280&h=800&test=1` | `await test.rivals('broken')`, `await test.speeds()`, `await test.gateArea()`, `await test.leaks({frames:1800})`, `await test.times(1280, 800)` |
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
