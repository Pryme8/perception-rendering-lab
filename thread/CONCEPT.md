# One thread

A side experiment: the whole scene is a single curve. Demo: `http://localhost:8123/thread/` (needs WebGPU; add `?n=400000` for a longer thread).

## The idea in plain words

One point travels through space and never lifts off for long. Its path is the scene. Surfaces are not stored;
they are where the path runs back and forth densely enough to close up. The path is wound in **passes**: the
first pass crosses the whole shape with about 80 widely spaced samples, and every later pass crosses it again with
twice as many, landing in the gaps the earlier passes left. So the scene is a one-dimensional signal, and cutting
it short anywhere gives the whole shape at lower detail.

The thread carries a frame, like a ribbon: at each sample it has a position and a facing direction. Drawn wide,
the ribbon's face is the surface. Drawn narrow, you see the yarn.

Where the next sample is too far away, on another sheet of surface, or on another object, the thread **tunnels**:
it reappears there and the connection is not drawn.

## How it works

- **Samples.** Points on the shape with normals. The demo takes them from a distance function; a mesh would do as well.
- **Passes.** Pass k keeps points at least r_k apart from each other and from all earlier passes, with
  r_k = r_final * 2^((K-k)/2). Each pass doubles the count, and the union after any pass is evenly spread.
- **Order inside a pass.** Walk to the nearest unvisited point, starting where the previous pass ended.
- **Picture.** Sample i and sample i+1 are joined by a flat ribbon segment with rounded ends, lying in the
  plane of the stored normal. Half-width is `fill * sqrt(area / N)`, where N counts samples in completed passes,
  so the thread gets finer as it gets longer. The GPU draws it as one instanced call, `draw(6, count)`;
  level of detail is literally the instance count. An ordinary depth buffer sorts out what is in front.
- **Size.** Positions are quantised to 14 bits and stored as the step from the previous sample. The normal is
  stored as one angle of twist about the step direction, measured from a frame carried along the thread.
  At a tunnel the normal is stored outright (16 bits).

## What the physics analogy gives, and what it does not

Wheeler's one-electron idea says every electron could be one particle whose world-line zigzags forward and
backward in time. What carries over is only the picture: one primitive, reused everywhere, sweeping back and
forth in passes. Nothing here is quantum. "Tunnelling" is a skipped segment, not barrier penetration, and
nothing is entangled. It is a naming device for a data layout.

## Measured (this machine, NVIDIA GPU, Chromium, 1280x800)

About 30,000 samples per shape unless stated. Errors are a percentage of the 1.3-unit half-size of the scene box.
"Holes" is the share of 6,000 independent reference points on the true surface not covered by any ribbon.

| | Sphere | Bunny | Rings (3 separate pieces) |
|---|---|---|---|
| Holes at every pass boundary, width 0.9 | 0.0% | 0.0% | 0.0% |
| Surface error at 80 / 1,300 / 9,200 / 30,000 samples | 2.5 / 0.47 / 0.14 / 0.06% | 9.2 / 0.82 / 0.15 / 0.06% | 17.6 / 0.83 / 0.17 / 0.08% |
| Steps that tunnel | 9.9% | 7.8% | 9.1% |
| Size, thread order | 4.11 bytes a sample | 4.06 | 4.22 |
| Size, same samples in random order | 7.13 | 7.00 | 7.00 |
| Normal error from the twist coding (RMS) | 1.7 deg | 3.9 deg | 4.6 deg |
| Holes at width 0.7: ribbon vs separate discs | 0.6% vs 3.9% | 0.7% vs 4.0% | 0.6% vs 4.2% |
| Holes at width 0.55: ribbon vs separate discs | 5.0% vs 19.2% | 4.2% vs 19.2% | 4.5% vs 19.6% |

- **Whole file.** Bunny at 30,167 samples: 120 KB as a thread, against 707 KB as raw floats and 236 KB with plain
  8-byte quantisation. At 302,916 samples: 1,074 KB (3.63 bytes a sample).
- **Frame time.** Best of five back-to-back runs: about 0.19 ms a frame at 30,000 samples and 0.37 ms at 303,000.
  These timings were taken in a background tab and individual runs spiked to 2 to 15 ms, so treat them as
  "well under a millisecond", not as precise figures.
- **Build time.** 0.9 to 2.5 s at 30,000 samples, 27 s at 303,000. The nearest-point walk is the slow part.

The size figures are entropy estimates (the floor an arithmetic coder could reach on those symbols), not the
size of a file actually written.

## What is and is not new

Almost every ingredient is published.

- **One curve as a shape.** [Optimizing 4D Wires for Sparse 3D Abstraction](https://arxiv.org/abs/2605.11977) (2026)
  asks exactly whether a single continuous curve with a width function can stand for a 3D shape, as wire art.
- **One curve covering a surface.** [Surface-Filling Curve Flows](https://dgp.toronto.edu/projects/surface-filling-curves/surface-filling-curves.pdf) (2024)
  and [Connected Fermat Spirals](https://haisenzhao.github.io/CFS) (2016, for 3D printing) both build a single continuous curve that fills a surface or region.
- **A whole mesh as one strip.** [Single-Strip Triangulation of Manifolds with Arbitrary Topology](https://arxiv.org/abs/cs/0405036) (2004)
  turns any closed mesh into one triangle strip, and notes it gives a space-filling curve on the surface.
- **Level of detail by drawing a prefix of a list.** [Sequential Point Trees](https://history.siggraph.org/?p=115911) (2003)
  flattens a point hierarchy into a list so the GPU draws a prefix. Progressive point streaming such as
  [QSplat](https://gfx.cs.princeton.edu/pubs/Rusinkiewicz_2001_SQA/sqsplat_paper.pdf) is older still.
- **Ordering points along a path and storing steps.** Standard in point-cloud compression, for example
  [Google's space-filling-curve patent](https://patents.google.com/patent/US9787321), which also warns that
  nearest-neighbour paths jump a lot. That matches the 8 to 12% tunnels measured here.

What I did not find in seven searches: a single curve wound in doubling passes so that every pass-length prefix
is a complete, evenly covered model; using the curve's own direction to store the normal as one twist angle; and
drawing the connecting ribbon so that continuity itself closes gaps. These are small combinations of known
parts, not a new principle, and seven searches cannot rule out that they exist.

## Where it breaks

- **It is point rendering underneath.** Flat ribbon pieces give a faceted, slightly scaly surface and visible
  seams where passes overlap. There is no blending between neighbours.
- **The thread jumps too often.** About one step in ten is a tunnel. A better tour (true travelling-salesman
  optimisation, or a designed spiral) would cut that, and would improve both the size and the yarn look.
- **Mid-pass prefixes waste samples.** Width is set by the last completed pass, so a half-finished pass adds
  cost without yet adding detail everywhere.
- **Stray ribbons near thin parts.** Where two sheets of surface come close (the bunny's ears against its
  head) a few segments still bridge the gap.
- **Twist coding loses accuracy on bumpy shapes.** 1.7 degrees on the sphere, 4.6 on the rings.
- **Not tested:** colour or texture, animation, real meshes, comparison against an octree coder (which I would
  expect to beat 4 bytes a sample on position alone), or any scene larger than one object.

## Verdict

Workable and fast, and the level-of-detail and streaming behaviour is real: one draw call, any prefix is a model,
about 4 bytes a sample. But the principle is not new. It is point-based rendering with a clever ordering, and the
closest published work covers each part. The measurable gains from "thread-ness" are modest: about 40% smaller
than the same samples unordered, and four to seven times fewer holes than discs at narrow widths. Worth keeping as
a **file and streaming order** for whatever primitive the main project settles on (its wave packets could be
wound the same way). Not worth pursuing as a renderer in its own right.


## KD-tree walk and 3D Hilbert baseline (2026-12-24)

The nearest-unvisited walk in `thread/index.html` and the comparison scripts now shares `thread/fast_thread.mjs` (a balanced median-split KD-tree verified against brute force with 0 wrong steps across 6 test cases), removing the O(N²) fallback and cutting walk time on sparse clouds by up to 112×. Against an exact 3D Hilbert curve baseline (Skilling 2004), thread order remains smaller on packet files, unordered point clouds, and real Gaussian splats (details in `thread/PACKET_ORDER.md`).

## What grew out of it: packet codecs and RSI5 (added 2026-12-25)

The thread did not become a renderer; it became a storage order, and then a line of packet codecs
(`PACKET_ORDER.md`). The last of them, `RSI5`, re-samples the surface and sends one height residual per point.
On the Stanford bunny and Armadillo it is 1.2 to 1.4 times smaller than Draco's mesh mode with stored normals (level with Draco when it rebuilds normals from its triangles) at equal
surface accuracy and decodes 4 to 8 times slower. It returns new points, not the original mesh, and its
principle is that of normal meshes (2000) and progressive point set surfaces (2003). The measurements, the
prior-art list and what is still missing are in `../PAPER_NOTES.md` (2026-12-25) and Section 5.1 of the report.
