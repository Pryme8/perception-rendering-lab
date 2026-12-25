# Brief: how far does the ball scene go?

For the second agent (Neon). Owner's direction, 2026-12-25: push `wild/balls.html` to an absurd number of bodies and lights and find where
it stops. Work in `wild/` only, uncommitted on `main`; hand off through `.comms/`. Start from the commit that adds this file: it already
has morphing bodies in the scene (checkbox "Morphing shapes", about 15% of bodies, `?morph=0` to turn off). Keep that working.

## What limits it today

`MAX_BODIES = 4096`, `MAX_EMITS = 64`, a 16x16x16 grid (`GRID_CELLS = 4096`, `GRID_G = 16`), pair and contact buffers of 262,144, and
per-pixel loops over every glowing body. At 4,096 bodies and 1080p the frame is about 11 ms, of which glowing-body light is 3 to 4.5 ms
and reflections about 3 ms.

## Do

1. Make body count, light count and grid resolution parameters (`?n=`, `?lights=`, `?grid=`), with buffers sized from them. Try 16,384,
   65,536 and as far beyond as the device allows; lights 256, 1,024 and, if it holds, every body glowing.
2. Light from many glowing bodies cannot stay a loop over all of them per pixel. Use the grid: per-cell light lists with a cut-off radius,
   or a coarse level for far lights. Choose the simplest that scales and say what it loses.
3. Keep the frame honest: everything still moves, nothing baked.

## Report

- A table of GPU ms by feature for each (bodies, lights) pair at 1280 by 800 and 1920 by 1080, medians of 40 frames, and the largest
  scene that holds 60 and 30 frames a second on this machine.
- What breaks first as counts rise (buffer limits, grid occupancy, pair counts, solver stability, lighting error) and at what count.
- Accuracy against the slow reference at one large setting, or say why the reference cannot run there.
- 600-frame stability at the largest setting you would show.
- A screenshot-worthy default the page opens with.

## Limits

No downloads, no new agents, no new server (port 8123). Under about 400k tokens. One-page hand-off. Clustered lights and grid light lists
are published; this is a scaling measurement of our scene, not a novelty claim.
