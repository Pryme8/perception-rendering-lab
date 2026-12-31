# The temple machine, in plain blocks

`resonant/temple-machine.html`: a showcase for [shared cells](SHARED_CELLS.md), and a harder race for them. A chamber of 9 by 4.2 by 4.6 m
in which nearly everything moves, all the time. Light, mist and water find the moving stone in one buffer that is rebuilt from the triangles
every frame. Measured 2026-12-29 on one machine (RTX 5080, WebGPU), one run each unless stated. The art comes later; this version is
there to find out whether the idea holds.

## What moves, and what moves it

Water does the work. 91,728 drops start in a cistern under the roof.

| Part | Driven by |
|---|---|
| Bucket wheel, 2.4 m across | the water that lands in its buckets |
| Spinner, 1.1 m | the jet from the first tube |
| Tipping bucket | the water that fills it, until it falls over to the other side |
| Gears, two counter-turning roof discs, three doors (one rises, two revolve), three valves, three stone columns in the pool, drain | cams on a master gear that turns once for eight turns of the wheel |
| Five roof slats | a governor on the spinner |
| Pendulum | swings at the pace of its length, nudged by the wheel |
| Trapdoor in the hall, sluice | a float in the cistern |

Water that reaches a drain goes back to the cistern by a hidden pump. A turn takes about 65 to 70 s including the refill; three starts in 170 s without help.

New against the room of `shared-room.html` (the passes are the same, changed in `temple-shaders.js`):

- **Moving stone pushes air and water.** The speed of a wall enters the pressure solve through the closed share of each voxel face, and drops
  bounce off a surface that has a speed of its own.
- **Water pushes stone.** What the drops inside a part's circle lose in momentum, beyond free fall, turns that part. It reaches the processor one
  to three frames late; none is lost. This is a balance over a region, not a force on each surface.
- **Two fires** light surfaces and mist, one shadow ray each.
- **Daylight only through the roof.** A ray that gets away counts as sky only if it left by a roof opening. Without this, hair cracks between
  pieces fitted to rough walls made the dark chamber 39% too bright.

## Results

Whole frame, mean of 3,000 frames over 50 s of the cycle, 4,852 triangles, about 40,200 occupied voxels:

| ms a frame | rebuild | light | mist | water | picture | all |
|---|---|---|---|---|---|---|
| 1280 by 800 | 0.67 | 1.74 | 2.28 | 0.46 | 0.56 | 5.71 |
| 1920 by 1080 | 0.67 | 1.72 | 2.26 | 0.46 | 0.85 | 5.96 |

**The race.** GPU ms for upkeep and one run of every pass that asks what is in the way, mean over moments of one cycle:

| | cells | triangles, perfect tree | triangles, fitted tree |
|---|---|---|---|
| Plain blocks, 4,852 triangles, 4 moments | 4.5 | 8.6 (7.7 in an earlier run) | 11.6 |
| Rough stone, 136,530 triangles, 2 moments | 5.4 | 9.2 | 21.6 |

"Perfect tree" is built from scratch on the processor for that very moment (40 to 65 ms, or 1.7 s for rough stone) and that time is **not** counted.
"Fitted tree" is the tree of the resting machine stretched to the moving parts. The parts are rigid, so a good triangle renderer would keep one tree
a part and place them, which has not been built; expect it near the perfect tree. **So quote 1.7 to 1.9 times, not 2.6 or 4.**

Where the lead comes from: finding the open share of voxel faces for mist and water (1.5 to 1.8 against 5.1 to 6.6 ms).
**For light alone the triangles are cheaper** (with upkeep about 1.8 against 2.4 ms in plain blocks, 2.0 against 3.3 in rough stone), as in the room before.

**Light.** Bounced light at 2,048 points against paths traced among the exact triangles, no mist, RMS error (noise 0.007 to 0.013):

| | cells, while moving | cells, settled | triangles, settled |
|---|---|---|---|
| Plain blocks, mean of 5 moments | 0.024 | 0.020 | 0.019 |
| Rough stone, mean of 2 moments | 0.028 | 0.017 | 0.013 |

Level in plain blocks; 35% worse than triangles in rough stone. The worst points sit in the 10 cm gap between the two roof discs. While the machine moves the
light trails behind: 1.2 times the settled error in plain blocks, 1.6 in rough stone.

**Leaks**, all drops tested against the exact triangles, more than 5 mm inside a solid:

| Run | Drops inside a solid at each look |
|---|---|
| Plain, 170 s, every 10 s | 0 at 12 looks, 1 at four, 2 at one (one of those a false alarm of the test, since repaired) |
| Plain, 75 s, doors, valves, sluice and drain jammed at random every second | 0 at all five |
| Rough stone, 60 s, final code | 1, 0, 1, 0, 1, 0, at most 9 mm deep |

Every one of these was gone at the next look. No drop got outside the plain chamber. In rough stone drops were put back under the ceiling
or inside the walls 3,877 times in 60 s, nearly all at the ceiling over the pump's outlet. No bad numbers, full buffers or graphics errors.
The first two rows were taken before the daylight rule and the ceiling clamp, which do not change how drops meet walls.

The triangle version also runs the cycle by itself (40 s tested, fitted tree renewed every 10 s): nothing inside solids.

## Second look: steadier light and real water (2026-12-29)

The first version never settled: stored light wobbled, shafts came out in steps and water looked like dark balls. Changed since:

- **Light:** evenly spread rays; patches of one flat surface lend each other their light (`share`); a change is noticed by a whole patch of wall together.
- **Mist:** three rays a cell instead of one. Sunbeams are no longer kept in the 10 cm cells: one ray a centimetre through the roof openings makes a map (`sunmap`) that every view ray reads (`shaft`).
- **Picture:** blended over frames, held within the range of its neighbours.
- **Water:** a smoothed surface with refraction, reflection, depth colour and foam; small ripples are drawn on, not simulated.

Machine, water and mist stopped at 25 s, 960 by 600, RMS in steps of 0 to 255, one run each (`test.calm()`):

| View | Wobble before | after | Distance from the settled picture 32 frames after stopping, before | after |
|---|---|---|---|---|
| Cutaway | 2.83 | 0.83 | 3.86 | 1.97 |
| Chamber | 1.67 | 0.90 | 3.32 | 1.90 |
| Hall | 2.59 | 0.89 | 3.32 | 2.43 |

At the moment of stopping the picture is no closer to its settled state than before in two views of three (6.0 against 5.3, 4.4 against 6.0, 7.5 against 6.5): it settles faster but still trails moving parts.
Settled light error is 0.021 against 0.020 for triangles (five moments, plain) and 0.018 against 0.014 (two moments, rough); while moving 0.024 and 0.021.

**Cost:** 7.3 ms at 1280 by 800 before the sunbeam map was added, against 5.7 for the first version. The final version has **not** been timed, nor the race repeated:
the graphics card was busy with other work. So the frame times and the race above belong to the first version. Leaks were not measured again either; the passes that move water are unchanged.
`?old=1` was meant to show the first version and has not been checked since these changes.

## Limits

- One chamber, one graphics card, WebGPU. **No ray-tracing hardware in the race.**
- Up to 15 triangles a frame find no place in a crowded voxel; they lie among the gears and wheel.
- Water does not block or tint the light that reaches stone. Water in the tubes is lit for the cutaway view only, not physically.
- The turning push on the wheel has not been checked against a worked example.
- The gears turn at the right ratios but do not carry force; the cams simply follow the wheel. Columns, doors and pendulum do not feel the water.
- Particle-and-grid water, moving walls in a pressure solve and momentum balances are established methods; no search was made for this page.

Repeat with `temple-machine.html?w=1280&h=800&test=1` (`&edge=0.2` for rough stone), then `test.race()`, `test.light()`, `test.stress(170, 10)`,
`test.stress(75, 15, { wild: true, seed: 3 })` or `test.times(1280, 800)`; results appear in `window.log`.
