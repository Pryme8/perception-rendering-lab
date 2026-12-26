# Brief: fix the overhanging discs on Sponza, then cut-outs and transparency

For the second agent. Owner's priority, 2026-12-26: this comes before the film's buffer views. Files: yours
(`resonant/sponza.html`, `resonant/sponza-shaders.js`). Written by the orchestrator from reading the code on disk
(including your uncommitted edits) and six web searches. Line numbers are from that read and will drift.

## What the code does today (read, not measured)

1. **No clip planes are built.** The converter writes packet floats 0 to 15 and leaves 16 to 23 (clipA, clipB) at
   zero (`sponza.html` 473-487).
2. **No clip test is ever run.** `clipReject16` is defined (`sponza-shaders.js` 696) and never called. The seed
   loop that finds the first surface (893-921) accepts any front-facing disc the ray crosses within
   `discMul * st`. So filling the planes alone would change nothing.
3. **Packet size ignores feature size.** `st` is clamped to 0.42 to 1.12 times the scene's mean spacing
   (`sponza.html` 477), so a chain link or leaf far smaller than that still gets a disc of at least 0.42 of it. The
   size hint is the square root of the triangle's area (330), which overstates the width of sliver triangles.
4. **Sampling density does not follow size.** Thinning uses one global radius per level (359-384), so regions that
   want small packets get no more of them, and it measures distance in 3D without looking at normals, so two close
   surfaces (banner and wall) compete for the same slot.
5. **Transparent texels are drawn solid.** At build time, samples on transparent texels are skipped (308), which is
   right. At draw time, when the looked-up texel has alpha below 0.42 the packet's own stored colour is used instead
   (1026-1028); nothing falls through to what is behind.
6. **The double-sided flag is carried and never read.** It reaches the shader as `st_ds.y`; the seed loop skips every
   back-facing disc (906).
7. **Any hit is drawn.** After the seed, the summed envelope only has to exceed 1e-5 (987, 1009), so the rim of a
   lone disc counts as surface.
8. **The shadow map has the same discs** (circle discard only, 180).

Which of these explains most of the bad pixels is not known. Step 1 exists to find out.

## Order of work

**1. A score, before any fix.** `sponza.compare(preset)`: render the packet picture (direct light only, view 2) and
the triangle picture (view 5) for the same camera, read back colour and distance for both (the packet path has
`tFinal`; add an r32float target). Report per preset: overhang pixels (packet surface nearer than the triangle
surface by more than 1% of distance), hole pixels (packet farther or sky where a triangle is nearer), depth RMS and
colour RMSE on the rest, and GPU time. Split overhang by material class if cheap (masked, double-sided, other).
Then three one-line probes, each scored: `discMul` at 1; the 0.42 floor lowered to 0.1; background shown where
`texel.a < 0.42`. That ranks the causes. Everything below reports these numbers before and after.

**1b. Work counters (owner's question, 2026-12-26: are we brute-forcing?).** In the same harness, count per
pixel and report the mean and 95th percentile per preset: packets in the tile list, packets the seed loop tested,
packets that passed the distance cut in the sum, and packets that contributed more than 1% of the final weight.
Also the share of binned packets that are hidden behind a nearer surface for the whole tile. If tested is many
times contributing, a depth-ordered or depth-bucketed tile list with early exit, cluster culling and
occlusion culling against last frame's depth are worth building; if not, they are not. Do not build them yet.

**2. Size from the feature, density from the size.** Hint from the triangle's shortest height (2 * area / longest
edge), capped by distance to the nearest boundary or crease edge once step 3 gives you edges. Lower the floor.
Make the thinning radius proportional to each candidate's own `st` (variable-radius Poisson disc), and only let a
kept packet block a candidate whose normal agrees (dot above about 0.5). State the new packet count; the budget may
need to rise.

**3. Clip planes, built and tested.** Reuse `applyFeatureClips` (`engine.html` 372) for boundary and crease edges
after welding positions, fill floats 16 to 23, and call the clip test **in the seed loop** as well as in the sum.
Two planes give a convex cut only; this is the known limit of clip lines (Pauly et al. 2003; Zwicker et al. 2004;
Botsch et al. 2005 note that clipped splats are always convex). Where a feature needs more than two, rely on
step 2's smaller packets, not more planes. Apply the same clips in the shadow pass.

**4. Double-sided surfaces.** Where `st_ds.y` is set, accept the disc from behind and flip the normal. Check a
banner from both sides.

**5. Cut-outs.** Two stages, scored separately.
  a. Build time, no draw cost: on masked materials cap `st` by the distance to the nearest transparent texel, so
     packets sit inside the leaf shape.
  b. Draw time: when the texel is transparent, search the tile list again for the nearest disc beyond the current
     hit and resolve that, up to two or three layers. The list is already in workgroup memory; gate the extra pass
     with a tile-level flag the way `shNeedR2` gates the second round, to keep control flow uniform. For edges that
     shimmer or thin out with distance, hashed alpha testing (Wyman and McGuire 2017) is the standard remedy.
  Per-primitive alpha maps that define a splat's silhouette are published (BBSplat; Textured Gaussians), so this is
  a known idea applied to our lookup, not a new one.

**6. Real transparency.** Only after 1 to 5. Recommended: composite the layers found in 5b front to back with their
alpha, exact up to the layer limit, no global sort. Sponza has no glass, so add a few coloured panes as a test.
Triangle baselines to compare with: sorted alpha blending as the reference and weighted blended order-independent
transparency (McGuire and Bavoil 2013) as the cheap common method. Report time and error against the sorted reference.

**7. Decide on one engine.** Tell me what stops Sponza loading in the main tile engine (file format, 25 textures,
packet count, memory). I did not check. If little, moving it there is better than fixing two renderers.

## Rules

- Default path and its timings unchanged until a fix is switched on; each fix behind its own switch so it can be
  scored alone.
- Report failures. If overhang drops and holes rise, say by how much.
- No novelty claims; every technique above is published. What we are testing is whether the packet picture can be
  brought close to the triangle one, and at what cost.
- Hand off after steps 1 to 3 with the before and after table; do not wait for 4 to 7.

## Sources (abstracts and summaries read, not the full papers)

- Botsch, Hornung, Zwicker, Kobbelt 2005, High-quality surface splatting on today's GPUs: https://www.graphics.rwth-aachen.de/publication/0391
- Zwicker, Räsänen, Botsch, Dachsbacher, Pauly 2004, Perspective accurate splatting: https://graphics.rwth-aachen.de/publication/03104
- Svitov et al. 2025, BBSplat: https://arxiv.org/abs/2411.08508
- Chao et al. 2024, Textured Gaussians: https://arxiv.org/pdf/2411.18625
- McGuire and Bavoil 2013, Weighted blended order-independent transparency: https://www.jcgt.org/published/0002/02/09/paper.pdf
- Münstermann, Krumpen, Klein, Peters 2018, Moment-based order-independent transparency: https://cg.ivd.kit.edu/publications/2018/mboit/Muenstermann2018-MBOIT.pdf
- Radl et al. 2024, StopThePop: https://arxiv.org/abs/2402.00525
- Wyman and McGuire 2017, Hashed alpha testing: cited from secondary sources only; the paper itself was not opened.
