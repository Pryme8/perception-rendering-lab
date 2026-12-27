# Brief: a triangle renderer that does everything the all-systems scene does

For the second agent (Neon). Owner's direction, 2026-12-27: none of our comparisons has the triangle side doing reflections, refraction
through glass and caustics together with everything else. `resonant/living-world.html` runs all of it at 1.97 / 2.75 ms (1280 by 800 /
1080p) and has no baseline and no reference picture. The owner's question is: what does a conventional renderer need to draw the same
scene, and what does it cost? Work in `resonant/living-world*` (a separate `living-world-tri-parity.js` is fine), uncommitted on
`main`; hand off through `.comms/`. Order: hand off the native `wave_pkt` work you have in flight first, then this; the rest of
`wild/FLICKER_BRIEF.md` after stage 1 here.

## What exists and what does not

Measured already, feature by feature: skinned triangle figures (about half our cost), marching cubes for the fluid (about 1 ms, less
accurate), sorted blending for translucent layers (0.3 to 0.5 ms, more accurate than ours, but the sort ran on the CPU and was not
counted), bounced light by probes, voxels and rays. Not measured at all: reflections on the wet floor, refraction through the four
prisms, caustics with a fair baseline (the caustics page ray-traces primary visibility on its triangle row), and the whole stack at once.

## The triangle side: what a renderer would ship, not a strawman

Same simulation on both sides: one physics, fluid and animation state per frame, drawn by both stacks. Then, per feature:

| Feature | Triangle row (required) | Second row (if time) |
|---|---|---|
| First visibility | rasterised, never ray traced | |
| Figures and prisms | triangle meshes posed rigidly per limb, at two densities | |
| Fluid surface | marching cubes at the home grid's cell size | screen-space fluid (depth splat and smooth) |
| Translucent packets | sorted back to front on the GPU, the sort inside the timed frame | weighted blended |
| Bounced light | a probe grid of the kind you built for hand-off 66 | the home grid light on the triangle picture, to separate geometry from lighting |
| Wet-floor reflections | screen-space reflections | rays through a two-level tree |
| Refraction through the prisms | screen-space refraction, front and back interface | rays through a two-level tree |
| Caustics | a rasterised caustic map: photons splatted from the light through the prisms' triangles, the same photon count as ours | |

Blend over frames with the same weights on both sides and say what they are. Equal ray and photon counts wherever both sides trace.

## The reference

A per-pixel path-traced picture of the whole scene from each frame's state (support functions and the fluid's field traced directly,
64 paths or more, with its split-half noise as the floor). Both stacks are scored against it. Say plainly that its geometry is the home
method's own definition, so shape error favours the home side; pick the two triangle densities so one is below and one above our
picture error and the reader can interpolate.

## Views

The page's four presets, plus one view chosen to break screen-space methods: something reflected or refracted that is off screen
or hidden behind another body (the `crystal_wet` preset turned so a figure is seen only in the floor or through a prism). This is the
one place the home method may be ahead on correctness; measure it instead of asserting it.

## Stages and hand-off

Stage 1 (hand off when done): reflections, refraction and caustics, each switched on alone on both sides, with the reference.
Stage 2: the whole stack on both sides.

For each stage: GPU ms by feature at 1280 by 800 and 1080p (medians, the page's usual protocol); RGB RMSE against the reference by
feature and in total, per view, with the noise floor; error change between frames while the scene runs (the measure of
`wild/FLICKER_BRIEF.md`); memory. A `?triParity=1` mode and a `?bench=1` table that prints both stacks.

Lead the hand-off with one sentence of this form: "the triangle stack draws the scene in X ms at error E; ours in Y ms at error F; on
the off-screen view screen-space reflections and refraction have error G against our H". If triangles win, say so first.

## Limits

- Default path unchanged: `?bench=1` without the new mode gives today's figures within a timer step.
- No row that rebuilds a tree over geometry that did not change, no ray-traced primary visibility, no path tracer presented as a
  baseline. Screen-space rows are a real baseline; label them as screen-space every time.
- This is still our own triangle renderer in the browser. It answers "what would it take", not "are we faster than an engine". The
  orchestrator re-runs it and may add control rows. No downloads.
