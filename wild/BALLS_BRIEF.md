# Brief: a thousand lit, colliding bodies (showcase for what the methods are good at)

For the second agent (Neon). Owner's direction, 2026-12-25: stop measuring ourselves on a town made of triangles; build a scene that plays
to our strengths. This replaces `wild/MORPH_BRIEF.md` as the current job. If morphing is part-built, either finish it in under an hour and
hand it off, or leave it behind a switch that is off; say which. Work in `wild/` only, uncommitted on `main`; hand off through `.comms/`.

## The scene

About 1,000 bodies in the GPU physics world (`wild/gpu-physics.js`): mostly balls, with other convex shapes mixed in because one support
map draws and collides any of them. Some bodies glow (start with 32 to 64, coloured), some are mirror-like, the rest are matte. They fall,
pile, roll and get stirred, so everything moves every frame.

## What it must show, all dynamic, no baking

1. Collisions and resting contact for all bodies (exists).
2. Soft shadows from a lamp (exists) and light from the glowing bodies falling on their neighbours, with those neighbours blocking it.
3. Bounced light: a body's colour tinting what sits next to it.
4. Reflections: mirror-like bodies showing the bodies around them, at least one bounce.

Use the 16x16x16 grid that the broad phase already builds as the acceleration structure for 2 to 4. How is yours to choose: per-pixel
gathering over nearby bodies with analytic form factors for bounding spheres and exact support-map tests where it matters, or rays walked
through the grid. Prefer the simplest thing that is correct for balls and acceptable for the other shapes, and say where it is approximate.

## Measure and report

- GPU ms at 1280 by 800 and 1920 by 1080 for 256, 1,024 and 4,096 bodies, split into physics, direct light and shadows, emitted light,
  bounced light, reflections. Average 40 frames (timestamps are quantised to 0.1 ms).
- Accuracy against a slow reference of your own on a frozen frame: many-ray gathering for 2 and 3, exact ray casting for 4. Report image
  RMS and where it is worst.
- One reference point, for scale only: the same frame as plain lit triangles with a shadow map (no bounce, no reflections). State what the
  triangle path would additionally need to match 2 to 4. Do not build that.
- Stability over 600 frames: NaN, bodies out of bounds, flicker in the lighting.
- What broke, and what is faked.

## Limits

No downloads, no new agents, no new server (port 8123). Under about 400k tokens. One-page hand-off. Many dynamic lights with shadows,
screen-space and grid-traced reflections and form-factor bounce light are all published techniques; the point of this scene is a
demonstration that our pieces work together at this scale, not a novelty claim. Say so in the hand-off.
